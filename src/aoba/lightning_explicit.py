"""Explicit Bulk Cloud Electrification & Lightning Discharge Model for AOBA (SCALE-LT Class).

Prognoses volumetric electric charge densities across five condensed hydrometeor species
(cloud water, rain, cloud ice, snow, and graupel) inside the embedded 2D/3D CRM, computes
non-inductive riming electrification with temperature–LWC polarity reversal (Takahashi, 1978;
Saunders & Peck, 1998; Sato et al., 2019), advects and sediments charges conservatively,
solves the exact 2D/3D periodic-horizontal / Dirichlet-vertical Poisson equation for electric
potential via batched 2D FFT + Thomas tridiagonal elimination, executes dielectric-breakdown
neutralization discharges (Fierro et al., 2013; Sato et al., 2019), classifies IC vs. CG
flashes, and outputs mass-conserving natural LNOx deposition (Schumann & Huntrieser, 2007).

Zero geographic or land/ocean lookup maps are used; all charging structures (dipoles, tripoles,
lower positive charge centers, and IC/CG ratios) emerge directly from CRM microphysics and
updraft dynamics. Fully batched on GPU (MPS / CUDA) and CPU with zero per-cell or per-layer
Python loops.

References
----------
- Takahashi, T. (1978): "Riming electrification as a charge generation mechanism in
  thunderstorms", J. Atmos. Sci., 35(8), 1536-1548.
- Chiu, C.-S. (1978): "Numerical study of cloud electrification in an axisymmetric,
  time-dependent cloud model", J. Geophys. Res., 83(C10), 5025-5049.
- Saunders, C. P. R., & Peck, S. L. (1998): "Laboratory studies of the influence of the rime
  accretion rate on charge transfer during crystal/graupel collisions", J. Geophys. Res.,
  103(D12), 13949-13956.
- Rakov, V. A., & Uman, M. A. (2003): *Lightning: Physics and Effects*, Cambridge Univ. Press.
- Dwyer, J. R. (2003): "A fundamental limit on electric fields in air", Geophys. Res. Lett.,
  30(20), 2055.
- Mansell, E. R., MacGorman, D. R., Ziegler, C. L., & Straka, J. M. (2005): "Charge structure
  and lightning sensitivity in a simulated multicell thunderstorm", J. Geophys. Res., 110, D12101.
- Schumann, U., & Huntrieser, H. (2007): "The global lightning-induced nitrogen oxides source",
  Atmos. Chem. Phys., 7, 3823-3907.
- Fierro, A. O., Mansell, E. R., MacGorman, D. R., & Ziegler, C. L. (2013): "The implementation
  of an explicit charging and discharge lightning scheme within the WRF-ARW model", Mon. Wea. Rev.,
  141(7), 2390-2409.
- Sato, Y., Hayashi, S., & Hashimoto, A. (2019): "Sensitivity of explicit bulk lightning model
  to cloud microphysics schemes in SCALE-RM", J. Geophys. Res. Atmospheres, 124(17-18), 10200-10218.

AOBA Formulation Reference: Sec. 5.6.2, Eqs. (5.19)-(5.23) (Explicit Bulk Cloud Electrification & Discharge).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from aoba import constants as C
from aoba import microphysics as _mp
from aoba.kernels import solve_tridiagonal_batched
from aoba.runtime import can_use_cuda_graph, get_obj_cuda_graph_uid, global_sum, run_cuda_graph_cached, step_optimizer_zero_sync
from aoba.lightning import (
    LNOX_KG_N_PER_FLASH,
    LNOX_LOCAL_DEP_FRAC,
    LightningDiagnostics,
)
from aoba.thermodynamics import diagnose_pressure_temperature


# Physical constants for explicit bulk electrification & discharge
EPSILON_0: float = 8.854187817e-12      # Vacuum permittivity [F m^-1]
RHO_AIR_REF: float = 1.225              # Reference sea-level air density [kg m^-3]
E_CRIT_SEA_LEVEL: float = 96000.0       # Marshall et al. (1995) / Fierro et al. (2013) km-scale initiation threshold at sea level [V m^-1]
E_DISCHARGE_EXTENT_FRAC: float = 0.30   # Channel propagation threshold fraction of E_crit (Fierro et al., 2013) [-]
DISCHARGE_NEUT_FRAC: float = 0.30       # Fraction of excess charge neutralized per discharge pass (Fierro et al., 2013) [-]
Q_CHARGE_PER_FLASH_C: float = 15.0      # Fleet-average IC+CG bipolar charge neutralized per lightning flash (15.0 C; Fierro et al., 2013; Rakov & Uman, 2003) [C flash^-1]
DQ_MAX_TAKAHASHI_C: float = 1.0e-13     # Peak charge separated per rebounding graupel-ice collision (100 fC; Takahashi, 1978; Mansell et al., 2005) [C]
RAR_HALF_G_M2S: float = 1.6             # Saunders & Peck (1998) rime accretion rate (LWC * v_tg) half-saturation scale [g m^-2 s^-1]
W_CHARGE_HALF_REF_MS: float = 2.55      # Reference convective updraft half-saturation scale at 2 km spacing (Deierling & Petersen, 2008) [m s^-1]
NC_CHARGE_HALF_M3: float = 2.05e8       # STP-normalized cloud-droplet concentration charging half-saturation scale (205 cm^-3) [m^-3]
REBOUND_FRAC_GI: float = 0.90           # Non-sticking rebound fraction for graupel-ice/snow collisions [-]
TAU_ION_RELAX_S: float = 600.0          # Fair-weather atmospheric ionic conductivity relaxation timescale (Chiu, 1978) [s]
Z_CG_CHANNEL_MAX_M: float = 8550.0      # Maximum AGL height of lower breakdown core to connect to ground (CG) [m]
RHO_CLOUD_ICE: float = 500.0            # Effective bulk crystal density for cloud ice diameter diagnostic [kg m^-3]
Q_BREAK_C_M3: float = 3.0e-9            # Quasi-steady bulk space-charge envelope per discharge cycle (3 nC m^-3; Stolzenburg et al., 1998) [C m^-3]
Q_CHG_SAFETY_VALVE_C_M3: float = 1.0e-3 # Last-resort numerical overflow safety valve on charge density (~0% hit rate) [C m^-3]
Q_CHG_CLAMP_C_M3: float = Q_BREAK_C_M3  # Backward-compatible alias for Q_BREAK_C_M3


@dataclass
class ExplicitLightningState:
    """Prognostic 3D hydrometeor charge densities and electric-field diagnostics on the CRM grid.

    Species axis (`dim=0`) order of `q_chg` (`[5, Nz, N_cells, Ny, Nx]` [C m^-3]):
      0: cloud water (`q_c`)
      1: rain (`q_r`)
      2: cloud ice (`q_i`)
      3: snow (`q_s`)
      4: graupel (`q_g`)
    """

    q_chg: torch.Tensor                  # [5, Nz, N_cells, Ny, Nx] volumetric charge density [C m^-3]
    phi_e: torch.Tensor                  # [Nz, N_cells, Ny, Nx] electric potential [V]
    e_mag: torch.Tensor                  # [Nz, N_cells, Ny, Nx] electric field magnitude |E| [V m^-1]
    e_z: torch.Tensor                    # [Nz, N_cells, Ny, Nx] vertical electric field E_z [V m^-1]
    last_flash_ic_s: float = 0.0         # Latest global IC flash rate [s^-1]
    last_flash_cg_s: float = 0.0         # Latest global CG flash rate [s^-1]
    last_e_max_kv_m: float = 0.0         # Latest global peak electric field [kV m^-1]


def init_explicit_lightning_state(
    nz: int,
    n_cells: int,
    ny: int,
    nx: int,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> ExplicitLightningState:
    """Allocate zero-initialized neutral `ExplicitLightningState` matching the CRM grid."""
    dev = torch.device(device)
    z4 = torch.zeros((nz, n_cells, ny, nx), device=dev, dtype=dtype)
    return ExplicitLightningState(
        q_chg=torch.zeros((5, nz, n_cells, ny, nx), device=dev, dtype=dtype),
        phi_e=z4.clone(),
        e_mag=z4.clone(),
        e_z=z4.clone(),
    )


# AOBA Formulation Eq. (5.19)
def takahashi_charge_per_collision(
    temp_k: torch.Tensor,
    lwc_g_m3: torch.Tensor,
) -> torch.Tensor:
    """Smooth differentiable Takahashi (1978) / Sato et al. (2019) charge transferred to graupel [C].

    Returns positive values (`graupel +`, `ice/snow -`) in warm/high-LWC wet-riming zones
    (forming lower positive charge centers) and negative values (`graupel -`, `ice/snow +`)
    in colder/moderate-LWC dry-riming zones (forming the main mid-level negative / upper-level
    positive thunderstorm dipole). Vanishes smoothly outside the supercooled mixed-phase zone
    (-40 C < T < 0 C, LWC > 0).
    """
    t_c = temp_k - C.T_FREEZE
    lwc_pos = torch.clamp(lwc_g_m3, min=0.0)
    # Charge-reversal temperature T_rev(LWC) [degC]: ~ -8 C at low LWC, dropping to ~ -19 C at high LWC
    t_rev_c = -10.0 - 10.0 * torch.tanh(0.65 * (lwc_pos - 0.55))
    polarity = torch.tanh((t_c - t_rev_c) / 4.0)
    lwc_fac = lwc_pos / (lwc_pos + 0.15)
    # Smooth mixed-phase envelope active strictly below 0 C and above -40 C
    t_gate = torch.sigmoid((t_c + 40.0) / 3.0) * torch.sigmoid(-t_c / 1.5) * (t_c < 0.0).to(temp_k.dtype)
    return DQ_MAX_TAKAHASHI_C * polarity * lwc_fac * t_gate


# AOBA Formulation Eq. (5.21)
def solve_electric_potential_poisson(
    rho_q_tot: torch.Tensor,
    dz_c: torch.Tensor,
    dx: float,
    dy: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Solve exact 2D/3D periodic-horizontal Dirichlet-vertical Poisson equation `nabla^2 Phi = -rho_q / eps_0`.

    Uses a single non-iterative batched 2D real FFT (`rfft2`) in `(y, x)` coupled to the exact
    stretched-grid 1D tridiagonal Thomas solver (`solve_tridiagonal_batched`) in `z` with
    grounded lower (`Phi(0) = 0`) and upper (`Phi(z_top) = 0`) Dirichlet boundaries.

    Returns
    -------
    phi_e : Tensor `[Nz, N_cells, Ny, Nx]` [V]
    e_x, e_y, e_z : Tensors `[Nz, N_cells, Ny, Nx]` [V m^-1]
    """
    nz, nc, ny, nx = rho_q_tot.shape
    dev = rho_q_tot.device
    dtype = rho_q_tot.dtype
    dx_m = max(float(dx), 1.0)
    dy_m = max(float(dx if dy is None else dy), 1.0)

    # Vertical layer thicknesses [Nz, N_cells_or_1] -> [Nz, nc]
    if dz_c.ndim == 2:
        dz2 = dz_c.to(device=dev, dtype=dtype)
    else:
        dz2 = dz_c.to(device=dev, dtype=dtype).view(nz, 1).expand(nz, nc)
    dz2 = torch.clamp(dz2, min=1.0)

    # Interface distances between adjacent layer centers (and half-layer to Dirichlet boundaries)
    dz_dn = torch.empty_like(dz2)
    dz_up = torch.empty_like(dz2)
    dz_dn[0] = 0.5 * dz2[0]
    if nz > 1:
        dz_mid = 0.5 * (dz2[:-1] + dz2[1:])
        dz_dn[1:] = dz_mid
        dz_up[:-1] = dz_mid
    dz_up[-1] = 0.5 * dz2[-1]

    c_dn = 1.0 / dz_dn  # [Nz, nc]
    c_up = 1.0 / dz_up  # [Nz, nc]

    # Exact discrete periodic Laplacian eigenvalues lambda_{m,n} on [Ny, Nx//2 + 1]
    n_kx = nx // 2 + 1
    kx_idx = torch.arange(n_kx, device=dev, dtype=dtype)
    ky_idx = torch.arange(ny, device=dev, dtype=dtype)
    lam_x = (4.0 / (dx_m * dx_m)) * torch.sin(math.pi * kx_idx / float(max(nx, 1))) ** 2
    lam_y = (4.0 / (dy_m * dy_m)) * torch.sin(math.pi * ky_idx / float(max(ny, 1))) ** 2 if ny > 1 else torch.zeros_like(ky_idx)
    lam_h = (lam_y.view(ny, 1) + lam_x.view(1, n_kx)).reshape(1, 1, ny * n_kx)  # [1, 1, M_k]
    m_k = ny * n_kx

    # 2D real FFT of charge density along (y, x): [Nz, nc, ny, n_kx]
    rhs_phys = rho_q_tot * (dz2.view(nz, nc, 1, 1) / EPSILON_0)
    lib = None
    if (
        rho_q_tot.device.type in ("mps", "cuda")
        and rho_q_tot.dtype == torch.float32
        and 0 < nz <= 128
        and not rho_q_tot.requires_grad
    ):
        from aoba.kernels import _get_gpu_lib
        from aoba.kernels_esm import run_explicit_lightning_poisson_metal

        lib = _get_gpu_lib(rho_q_tot.device)
        if lib is not None:
            phi_e = run_explicit_lightning_poisson_metal(lib, rhs_phys.contiguous(), dz2, dx_m, dy_m)

    if lib is None:
        if ny == 1:
            rhs_hat = torch.fft.rfft(rhs_phys, dim=-1)  # complex64 [nz, nc, 1, n_kx]
        else:
            rhs_hat = torch.fft.rfft2(rhs_phys, dim=(-2, -1))  # complex64

        # Pack real and imaginary parts into one batched real tridiagonal solve [Nz, 2 * nc * m_k]
        rhs_ri = torch.stack([rhs_hat.real, rhs_hat.imag], dim=1).reshape(nz, 2 * nc * m_k)

        # Build real tridiagonal coefficients: -c_dn*Phi_{k-1} + (c_dn + c_up + lam*dz)*Phi_k - c_up*Phi_{k+1} = rhs
        a_col = -c_dn.clone()
        a_col[0] = 0.0
        d_col = -c_up.clone()
        d_col[-1] = 0.0
        b_base = (c_dn + c_up).unsqueeze(-1) + dz2.unsqueeze(-1) * lam_h  # [Nz, nc, m_k]

        # Expand across real/imag pair (factor 2)
        a_tri = a_col.unsqueeze(-1).expand(nz, nc, m_k).unsqueeze(1).expand(nz, 2, nc, m_k).reshape(nz, 2 * nc * m_k).contiguous()
        b_tri = b_base.unsqueeze(1).expand(nz, 2, nc, m_k).reshape(nz, 2 * nc * m_k).contiguous()
        d_tri = d_col.unsqueeze(-1).expand(nz, nc, m_k).unsqueeze(1).expand(nz, 2, nc, m_k).reshape(nz, 2 * nc * m_k).contiguous()

        phi_ri = solve_tridiagonal_batched(a_tri, b_tri, d_tri, rhs_ri.contiguous()).view(nz, 2, nc, ny, n_kx)
        phi_hat = torch.complex(phi_ri[:, 0], phi_ri[:, 1])
        if ny == 1:
            phi_e = torch.fft.irfft(phi_hat, n=nx, dim=-1).to(dtype)
        else:
            phi_e = torch.fft.irfft2(phi_hat, s=(ny, nx), dim=(-2, -1)).to(dtype)

    # 3D Electric Field E = -nabla Phi
    if nx > 1:
        e_x = -(torch.roll(phi_e, shifts=-1, dims=-1) - torch.roll(phi_e, shifts=1, dims=-1)) / (2.0 * dx_m)
    else:
        e_x = torch.zeros_like(phi_e)
    if ny > 1:
        e_y = -(torch.roll(phi_e, shifts=-1, dims=-2) - torch.roll(phi_e, shifts=1, dims=-2)) / (2.0 * dy_m)
    else:
        e_y = torch.zeros_like(phi_e)

    # Vertical E_z = -dPhi/dz respecting Dirichlet Phi(0) = 0 and Phi(z_top) = 0
    e_z = torch.empty_like(phi_e)
    if nz == 1:
        e_z[0] = 0.0
    else:
        # Interior centered derivative via interface fluxes
        flux_up = (phi_e[1:] - phi_e[:-1]) / dz_up[:-1].view(nz - 1, nc, 1, 1)
        flux_bot = phi_e[0] / dz_dn[0].view(nc, 1, 1)      # (Phi_0 - 0) / (dz_0 / 2)
        flux_top = -phi_e[-1] / dz_up[-1].view(nc, 1, 1)   # (0 - Phi_{nz-1}) / (dz_{nz-1} / 2)
        e_z[0] = -0.5 * (flux_bot + flux_up[0])
        if nz > 2:
            e_z[1:-1] = -0.5 * (flux_up[:-1] + flux_up[1:])
        e_z[-1] = -0.5 * (flux_up[-1] + flux_top)

    return phi_e, e_x, e_y, e_z


def _advect_horizontal_charges(
    q_chg: torch.Tensor,          # [5, Nz, N_cells, Ny, Nx]
    u_stag: torch.Tensor | None,  # [Nz, N_cells, Ny, Nx]
    v_stag: torch.Tensor | None,  # [Nz, N_cells, Ny, Nx]
    dx: float,
    dy: float,
    dt: float,
) -> torch.Tensor:
    """Subcycled conservative periodic horizontal donor-cell advection of 5 hydrometeor charges."""
    import math as _math

    _, _, _, ny, nx = q_chg.shape
    has_u = u_stag is not None and nx > 1
    has_v = v_stag is not None and ny > 1
    if not (has_u or has_v):
        return q_chg.clone()
    cfl_lim = 0.225 if (has_u and has_v) else 0.45
    dx_min = min(dx, dy) if (has_u and has_v) else (dx if has_u else dy)
    n_sub = max(1, min(32, _math.ceil(dt * 45.0 / max(cfl_lim * dx_min, 1.0))))
    dt_sub = dt / float(n_sub)
    q_cur = q_chg.clone()
    c_max_x = cfl_lim * dx / max(dt_sub, 1.0e-3)
    c_max_y = cfl_lim * dy / max(dt_sub, 1.0e-3)
    u_eff = torch.clamp(u_stag.unsqueeze(0), -c_max_x, c_max_x) if has_u else None
    v_eff = torch.clamp(v_stag.unsqueeze(0), -c_max_y, c_max_y) if has_v else None
    for _ in range(n_sub):
        q_out = q_cur
        if has_u and u_eff is not None:
            q_xp1 = torch.roll(q_cur, shifts=-1, dims=-1)
            fx = torch.clamp(u_eff, min=0.0) * q_cur + torch.clamp(u_eff, max=0.0) * q_xp1
            q_out = q_out - (dt_sub / dx) * (fx - torch.roll(fx, shifts=1, dims=-1))
        if has_v and v_eff is not None:
            q_yp1 = torch.roll(q_cur, shifts=-1, dims=-2)
            fy = torch.clamp(v_eff, min=0.0) * q_cur + torch.clamp(v_eff, max=0.0) * q_yp1
            q_out = q_out - (dt_sub / dy) * (fy - torch.roll(fy, shifts=1, dims=-2))
        q_cur = q_out
    return q_cur


def _sediment_vertical_charges(
    q_chg: torch.Tensor,          # [5, Nz, N_cells, Ny, Nx]
    w_stag: torch.Tensor,         # [Nz+1, N_cells, Ny, Nx]
    vt_5: torch.Tensor,           # [5, Nz, N_cells, Ny, Nx] downward fall speeds >= 0 [m s^-1]
    dz_c: torch.Tensor,           # [Nz, N_cells] or [Nz]
    dt: float,
) -> torch.Tensor:
    """Unconditionally stable implicit vertical advection & gravitational sedimentation sweep."""
    ns, nz, nc, ny, nx = q_chg.shape
    dev = q_chg.device
    dtype = q_chg.dtype
    q_out = q_chg

    # Unconditionally stable implicit vertical advection + gravitational sedimentation
    # Net vertical velocity at interfaces k+1/2 (k = 0..nz-2): w_net = w_stag[1:-1] - 0.5*(vt[k] + vt[k+1])
    if dz_c.ndim == 2:
        dz_5 = dz_c.to(device=dev, dtype=dtype).view(1, nz, nc, 1, 1).expand(ns, nz, nc, ny, nx)
    else:
        dz_5 = dz_c.to(device=dev, dtype=dtype).view(1, nz, 1, 1, 1).expand(ns, nz, nc, ny, nx)
    dz_5 = torch.clamp(dz_5, min=1.0)

    if nz > 1:
        w_int = w_stag[1:-1].unsqueeze(0) - 0.5 * (vt_5[:, :-1] + vt_5[:, 1:])  # [5, nz-1, nc, ny, nx]
        w_pos = torch.clamp(w_int, min=0.0)
        w_neg = torch.clamp(w_int, max=0.0)  # <= 0 (downward)
        # Precipitation charge flux reaching ground at k = 0 (open bottom boundary for falling hydrometeors)
        v_bot = torch.clamp(vt_5[:, 0], min=0.0)  # [5, nc, ny, nx]

        z_top_row = torch.zeros_like(q_out[:, 0:1])
        # Continuity: dz_k * q_k^{n+1} + dt*(F_{k+1/2} - F_{k-1/2}) = dz_k * q_k^n
        # where F_{k+1/2} = w_pos * q_k + w_neg * q_{k+1}, F_{-1/2} = -v_bot * q_0, F_{nz-1/2} = 0
        dl = torch.cat([z_top_row, -dt * w_pos], dim=1)  # coefficient of q_{k-1}
        du = torch.cat([dt * w_neg, z_top_row], dim=1)   # coefficient of q_{k+1}
        out_up = torch.cat([dt * w_pos, z_top_row], dim=1)
        out_dn = torch.cat([dt * v_bot.unsqueeze(1), -dt * w_neg], dim=1)
        diag = dz_5 + out_up + out_dn
        rhs = dz_5 * q_out

        n_col_tot = ns * nc * ny * nx
        q_new = solve_tridiagonal_batched(
            dl.permute(1, 0, 2, 3, 4).reshape(nz, n_col_tot).contiguous(),
            diag.permute(1, 0, 2, 3, 4).reshape(nz, n_col_tot).contiguous(),
            du.permute(1, 0, 2, 3, 4).reshape(nz, n_col_tot).contiguous(),
            rhs.permute(1, 0, 2, 3, 4).reshape(nz, n_col_tot).contiguous(),
        ).view(nz, ns, nc, ny, nx).permute(1, 0, 2, 3, 4).contiguous()
        return q_new
    return q_out


# AOBA Formulation Eqs. (5.19)-(5.23)
def step_explicit_bulk_lightning_and_lnox(
    state: ExplicitLightningState,
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    q_p: torch.Tensor,
    w_stag: torch.Tensor,
    z_c: torch.Tensor,
    dz_c: torch.Tensor,
    area_cell: torch.Tensor,
    dx: float,
    dt: float,
    dy: float | None = None,
    u_stag: torch.Tensor | None = None,
    v_stag: torch.Tensor | None = None,
    q_r_prog: torch.Tensor | None = None,
    q_s_prog: torch.Tensor | None = None,
    q_g_prog: torch.Tensor | None = None,
    n_c_prog: torch.Tensor | None = None,
    n_i_prog: torch.Tensor | None = None,
    n_s_prog: torch.Tensor | None = None,
    n_g_prog: torch.Tensor | None = None,
) -> LightningDiagnostics:
    """Advance SCALE-LT-class explicit bulk hydrometeor electrification, Poisson field, & discharges.

    Works seamlessly with `six_class_2m` (using prognostic `q_r, q_s, q_g, n_i, n_s, n_g`),
    `two_moment`, and `one_moment` microphysics, on both 2D (`ny = 1`) and 3D (`ny > 1`) CRMs.
    Returns a standard `LightningDiagnostics` object compatible with AOBA wildfire, ozone, and
    biogeochemical nitrogen/iron coupling.
    """
    nz, nc, ny, nx = rho_d.shape
    dev = rho_d.device
    dtype = rho_d.dtype
    dx_m = max(float(dx), 1.0)
    dy_m = max(float(dx if dy is None else dy), 1.0)
    dt_s = max(float(dt), 1.0)

    # Resolution-aware subgrid convective core peaking (DX_CORE_REF = 500 m; Fierro 2013; Sato 2019):
    # horizontal grid spacing dx > 500 m dilutes peak convective core LWC, bilinear <n_g n_i> riming
    # co-location (c_clump = dx_eff / 500 m, exact analog of subgrid KK00 variance), and resolved |E|.
    is_3d = ny > 1 and nx > 1
    dx_eff = max(math.sqrt(dx_m * dy_m), 500.0)
    geom_3d_fac = 0.58 if is_3d else 1.0
    e_crit_sl_eff = E_CRIT_SEA_LEVEL * ((500.0 / dx_eff) ** 0.35) * geom_3d_fac
    lwc_scale = math.sqrt(dx_eff / 500.0)
    c_clump = dx_eff / 500.0

    # Fast fused Metal/CUDA 3-kernel path (MPS & CUDA, float32, 2 <= nz <= 64, zero mid-step sync)
    if (
        dev.type in ("mps", "cuda")
        and dtype == torch.float32
        and 2 <= nz <= 64
        and not rho_d.requires_grad
    ):
        from aoba.kernels import _get_gpu_lib
        from aoba.kernels_esm import run_explicit_bulk_lightning_metal

        lib = _get_gpu_lib(dev)
        if lib is not None:
            q_out, phi_e, e_mag, e_z, flash_tot_sub, flash_cg_sub, f_cg_sub, ccd_km = (
                run_explicit_bulk_lightning_metal(
                    lib,
                    state.q_chg,
                    rho_d,
                    theta_m,
                    q_v,
                    q_c,
                    q_i,
                    q_p,
                    w_stag,
                    z_c,
                    dz_c,
                    dx=dx_m,
                    dy=dy_m,
                    dt=dt_s,
                    u_stag=u_stag,
                    v_stag=v_stag,
                    q_r_prog=q_r_prog,
                    q_s_prog=q_s_prog,
                    q_g_prog=q_g_prog,
                    n_c_prog=n_c_prog,
                    n_i_prog=n_i_prog,
                    n_s_prog=n_s_prog,
                    n_g_prog=n_g_prog,
                    rho_rain=_mp.RHO_RAIN,
                    rho_snow=_mp.RHO_SNOW,
                    rho_graupel=_mp.RHO_GRAUPEL,
                    t0_precip=_mp.T0_PRECIP,
                    t00_precip=_mp.T00_PRECIP,
                    t0_graupel=_mp.T0_GRAUPEL,
                    t00_graupel=_mp.T00_GRAUPEL,
                    eps0=EPSILON_0,
                    e_crit_sl=e_crit_sl_eff,
                    extent_frac=E_DISCHARGE_EXTENT_FRAC,
                    neut_frac=DISCHARGE_NEUT_FRAC,
                    q_per_flash=Q_CHARGE_PER_FLASH_C,
                    z_cg_max=Z_CG_CHANNEL_MAX_M,
                    rar_half=RAR_HALF_G_M2S,
                    w_charge_half_ref=W_CHARGE_HALF_REF_MS,
                    nc_charge_half=NC_CHARGE_HALF_M3,
                    dq_max_c=DQ_MAX_TAKAHASHI_C,
                    rebound_frac=REBOUND_FRAC_GI,
                    tau_ion_s=TAU_ION_RELAX_S,
                    q_break_c_m3=Q_BREAK_C_M3,
                    q_safety_clamp=Q_CHG_SAFETY_VALVE_C_M3,
                )
            )
            state.q_chg = q_out
            state.phi_e = phi_e
            state.e_mag = e_mag
            state.e_z = e_z

            flash_tot_cell = flash_tot_sub.reshape(nc, -1).mean(dim=-1)
            flash_cg_cell = flash_cg_sub.reshape(nc, -1).mean(dim=-1)
            lnox_local_sub = LNOX_KG_N_PER_FLASH * flash_tot_sub
            lnox_cell = lnox_local_sub.reshape(nc, -1).mean(dim=-1)
            area_w = area_cell.to(device=dev, dtype=dtype)
            area_sum = torch.clamp(global_sum(area_w.sum()), min=1.0)
            lnox_global_mean = global_sum((lnox_cell * area_w).sum()) / area_sum
            n_dep_lnox_sub = (
                LNOX_LOCAL_DEP_FRAC * lnox_local_sub + (1.0 - LNOX_LOCAL_DEP_FRAC) * lnox_global_mean
            )
            n_dep_lnox_cell = n_dep_lnox_sub.reshape(nc, -1).mean(dim=-1)
            return LightningDiagnostics(
                flash_tot_sub=flash_tot_sub,
                flash_cg_sub=flash_cg_sub,
                f_cg_sub=f_cg_sub,
                cold_cloud_km_sub=ccd_km,
                flash_tot_cell=flash_tot_cell,
                flash_cg_cell=flash_cg_cell,
                n_dep_lnox_sub=n_dep_lnox_sub,
                n_dep_lnox_cell=n_dep_lnox_cell,
            )

    _, _, temp = diagnose_pressure_temperature(rho_d, theta_m, q_v)
    rho_pos = torch.clamp(rho_d, min=1.0e-4)

    # 1. Resolve 5 condensed hydrometeor mixing ratios (using true 6-class prognostic fields when active)
    q_c_pos = torch.clamp(q_c, min=0.0)
    q_i_pos = torch.clamp(q_i, min=0.0)
    if q_g_prog is not None:
        q_r = torch.clamp(q_r_prog, min=0.0) if q_r_prog is not None else torch.zeros_like(q_c_pos)
        q_s = torch.clamp(q_s_prog, min=0.0) if q_s_prog is not None else torch.zeros_like(q_c_pos)
        q_g = torch.clamp(q_g_prog, min=0.0)
    else:
        f_ice_p = torch.clamp((_mp.T0_PRECIP - temp) / max(_mp.T0_PRECIP - _mp.T00_PRECIP, 1.0), 0.0, 1.0)
        # Physical 6-class-consistent diagnostic rimed-graupel share (~15-20% of frozen q_p at -15 C)
        f_graup = 0.25 * torch.clamp((temp - _mp.T00_GRAUPEL) / max(_mp.T0_GRAUPEL - _mp.T00_GRAUPEL, 1.0), 0.0, 1.0)
        q_p_pos = torch.clamp(q_p, min=0.0)
        q_r = (1.0 - f_ice_p) * q_p_pos
        q_p_ice = f_ice_p * q_p_pos
        q_g = q_p_ice * f_graup
        q_s = q_p_ice * (1.0 - f_graup)

    # 2. Estimate bulk number concentrations [m^-3], mean diameters [m], and fall speeds [m s^-1]
    #    (using prognostic 2-moment number concentrations when available, else standard bulk relations)
    m_r = rho_pos * q_r
    m_i = rho_pos * q_i_pos
    m_s = rho_pos * q_s
    m_g = rho_pos * q_g

    rho_fac = torch.pow(RHO_AIR_REF / rho_pos, 0.5)

    # Cloud ice (with Hallett-Mossop secondary rime-splintering in -9..-2 C active riming cores
    # and subgrid convective-core Marshall-Palmer collision-spectrum floor when 2M n_i is coarse)
    lwc_g_m3 = 1.0e3 * rho_pos * q_c_pos * lwc_scale
    t_c = temp - C.T_FREEZE
    n_i_mp = torch.clamp(1.0e5 * torch.pow(torch.clamp(m_i * 1.0e3, min=0.0), 0.5), min=1.0)
    if n_i_prog is not None:
        n_i_v = torch.maximum(torch.clamp(rho_pos * n_i_prog, min=1.0), 0.65 * n_i_mp)
    else:
        n_i_v = n_i_mp
    w_hm = torch.clamp(1.0 - torch.abs(t_c + 5.5) / 3.5, min=0.0)
    n_i_hm = 4.0e4 * w_hm * (lwc_g_m3 / (lwc_g_m3 + 0.10)) * ((q_g > 1.0e-6) & (q_c_pos > 0.0) & (t_c < 0.0)).to(dtype)
    n_i_v = torch.maximum(n_i_v, n_i_hm)
    d_i = torch.clamp(torch.pow(6.0 * m_i / (math.pi * RHO_CLOUD_ICE * n_i_v) + 1.0e-20, 1.0 / 3.0), 2.0e-5, 5.0e-4)
    vt_i = torch.where(q_i_pos > 1.0e-7, torch.clamp(0.45 * rho_fac, 0.05, 1.5), torch.zeros_like(q_i_pos))

    # Snow
    n_s_mp = torch.clamp(3.0e6 * torch.pow(torch.clamp(m_s / (math.pi * _mp.RHO_SNOW * 3.0e6) + 1.0e-24, min=1.0e-24), 0.25), min=1.0)
    if n_s_prog is not None:
        n_s_v = torch.maximum(torch.clamp(rho_pos * n_s_prog, min=1.0), 0.65 * n_s_mp)
    else:
        n_s_v = n_s_mp
    d_s = torch.clamp(torch.pow(6.0 * m_s / (math.pi * _mp.RHO_SNOW * n_s_v) + 1.0e-20, 1.0 / 3.0), 1.0e-4, 6.0e-3)
    vt_s = torch.where(q_s > 1.0e-7, torch.clamp(4.84 * torch.pow(d_s, 0.25) * rho_fac, 0.2, 3.0), torch.zeros_like(q_s))

    # Graupel
    n_g_mp = torch.clamp(4.0e6 * torch.pow(torch.clamp(m_g / (math.pi * _mp.RHO_GRAUPEL * 4.0e6) + 1.0e-24, min=1.0e-24), 0.25), min=1.0)
    if n_g_prog is not None:
        n_g_v = torch.maximum(torch.clamp(rho_pos * n_g_prog, min=1.0), 0.65 * n_g_mp)
    else:
        n_g_v = n_g_mp
    d_g = torch.clamp(torch.pow(6.0 * m_g / (math.pi * _mp.RHO_GRAUPEL * n_g_v) + 1.0e-20, 1.0 / 3.0), 2.0e-4, 1.5e-2)
    vt_g = torch.where(q_g > 1.0e-7, torch.clamp(94.5 * torch.pow(d_g, 0.5) * rho_fac, 0.5, 12.0), torch.zeros_like(q_g))

    # Rain (mass-weighted fall speed with Gamma(4.8)/6 = 2.9888)
    d_r = torch.clamp(torch.pow(m_r / (math.pi * _mp.RHO_RAIN * 8.0e6) + 1.0e-24, 0.25), 1.0e-4, 5.0e-3)
    vt_r = torch.where(q_r > 1.0e-7, torch.clamp(842.0 * 2.9888 * torch.pow(d_r, 0.8) * rho_fac, 0.5, 10.0), torch.zeros_like(q_r))
    vt_c = torch.zeros_like(q_c_pos)

    # 3. Non-inductive riming electrification (Takahashi, 1978; Saunders & Peck, 1998; Deierling & Petersen, 2008)
    #    Strict zero-sum transfer: d(rho_q_g) + d(rho_q_i) + d(rho_q_s) == 0 identically!
    rar = lwc_g_m3 * vt_g
    rar_gate = (rar * rar) / (rar * rar + RAR_HALF_G_M2S * RAR_HALF_G_M2S)
    w_half_3d = 0.62 if is_3d else 1.0
    w_half = min(max(W_CHARGE_HALF_REF_MS * ((2000.0 / dx_eff) ** 0.35) * w_half_3d, 0.1), 6.5)
    w_up = torch.clamp(0.5 * (w_stag[:-1] + w_stag[1:]), min=0.0)
    w_up2 = w_up * w_up
    w_gate = w_up2 / (w_up2 + w_half * w_half)
    if n_c_prog is not None:
        nc_stp = torch.clamp(RHO_AIR_REF * n_c_prog, min=0.0)
        x_nc = nc_stp / NC_CHARGE_HALF_M3
        x_nc3 = x_nc * x_nc * x_nc
        f_drop = torch.clamp(0.003 + (3.347 * x_nc3) / (1.0 + x_nc3), 0.0, 3.35)
    else:
        f_drop = 1.0
    dq_coll = takahashi_charge_per_collision(temp, lwc_g_m3) * rar_gate * w_gate * f_drop  # [C per collision]

    active_g = (q_g > 1.0e-6).to(dtype)
    active_i = (q_i_pos > 1.0e-7).to(dtype)
    active_s = (q_s > 1.0e-6).to(dtype)

    # Exact continuous exponential source-decay integration over dt (eliminates large-dt split bias)
    decay_ion = math.exp(-dt_s / TAU_ION_RELAX_S)
    dt_chg = TAU_ION_RELAX_S * (-math.expm1(-dt_s / TAU_ION_RELAX_S))
    decay_dry = math.exp(-dt_s / 300.0)

    # Gravitational sweep-out collision kernels [collisions m^-3 s^-1] with scale-aware updraft-core co-location c_clump
    r_gi = c_clump * REBOUND_FRAC_GI * (0.25 * math.pi) * ((d_g + d_i) ** 2) * torch.abs(vt_g - vt_i) * n_g_v * n_i_v * active_g * active_i
    r_gs = c_clump * REBOUND_FRAC_GI * (0.25 * math.pi) * ((d_g + d_s) ** 2) * torch.abs(vt_g - vt_s) * n_g_v * n_s_v * active_g * active_s

    dq_i_raw = -dt_chg * r_gi * dq_coll
    dq_s_raw = -dt_chg * r_gs * dq_coll
    dq_g_raw = -(dq_i_raw + dq_s_raw)
    peak_q = torch.maximum(torch.abs(dq_i_raw), torch.maximum(torch.abs(dq_s_raw), torch.abs(dq_g_raw)))
    # Multi-flash breakdown cycle factor preserves exact dipole separation rate without clamp saturation
    n_cyc = torch.clamp(peak_q.amax(dim=0) / max(Q_BREAK_C_M3, 1.0e-12), min=1.0)
    inv_n_cyc = 1.0 / n_cyc.unsqueeze(0)
    dq_i_sep = dq_i_raw * inv_n_cyc
    dq_s_sep = dq_s_raw * inv_n_cyc
    dq_g_sep = -(dq_i_sep + dq_s_sep)  # exact conservation of zero net charge creation!

    # 3b. Simultaneous conservative periodic horizontal donor-cell advection before charging + vertical sweep
    q_chg = _advect_horizontal_charges(state.q_chg, u_stag, v_stag, dx_m, dy_m, dt_s) * decay_ion
    q_chg[2] = q_chg[2] + dq_i_sep
    q_chg[3] = q_chg[3] + dq_s_sep
    q_chg[4] = q_chg[4] + dq_g_sep

    # 4. Implicit vertical advection & gravitational sedimentation separating opposite charges
    vt_5 = torch.stack([vt_c, vt_r, vt_i, vt_s, vt_g], dim=0)
    q_chg = _sediment_vertical_charges(q_chg, w_stag, vt_5, dz_c, dt_s)

    # 5. Melting / complete-evaporation transfer & dry-air ionic leakage (Chiu, 1978)
    #    Melting graupel/snow above 0 C transfers charge into rain; absent hydrometeors neutralize
    melt_frac = torch.clamp((temp - C.T_FREEZE) / 3.0, 0.0, 1.0) * (1.0 - math.exp(-dt_s / 180.0))
    q_chg[1] = q_chg[1] + melt_frac * (q_chg[3] + q_chg[4])
    q_chg[3] = q_chg[3] * (1.0 - melt_frac)
    q_chg[4] = q_chg[4] * (1.0 - melt_frac)

    q_mass_5 = torch.stack([q_c_pos, q_r, q_i_pos, q_s, q_g], dim=0)
    has_hydro = (q_mass_5 > 1.0e-8).to(dtype)
    q_chg = torch.clamp(
        q_chg * (has_hydro + (1.0 - has_hydro) * decay_dry),
        -Q_CHG_SAFETY_VALVE_C_M3,
        Q_CHG_SAFETY_VALVE_C_M3,
    )

    # 6. Solve exact 2D/3D Poisson equation for electric potential & 3D electric field
    rho_q_tot = q_chg.sum(dim=0)
    phi_e, e_x, e_y, e_z = solve_electric_potential_poisson(rho_q_tot, dz_c, dx_m, dy_m)
    e_mag = torch.sqrt(e_x * e_x + e_y * e_y + e_z * e_z + 1.0e-12)

    # 7. Dielectric breakdown discharge & continuous electrostatic IC/CG partitioning (Fierro 2013; Sato 2019)
    e_crit = e_crit_sl_eff * torch.clamp(rho_pos / RHO_AIR_REF, min=0.05)
    e_ratio = e_mag / e_crit
    # Trigger per host CRM domain [N_cells]
    domain_max_ratio = e_ratio.amax(dim=(0, 2, 3))  # [nc]
    triggered = (domain_max_ratio >= 1.0).view(1, nc, 1, 1)

    # Discharge region within triggered domains where |E| >= E_DISCHARGE_EXTENT_FRAC * E_crit
    in_channel = triggered & (e_ratio >= E_DISCHARGE_EXTENT_FRAC)

    if z_c.ndim == 2:
        zc_4d = z_c.to(device=dev, dtype=dtype).view(nz, nc, 1, 1)
        dz_4d = dz_c.to(device=dev, dtype=dtype).view(nz, nc, 1, 1)
    else:
        zc_4d = z_c.to(device=dev, dtype=dtype).view(nz, 1, 1, 1)
        dz_4d = dz_c.to(device=dev, dtype=dtype).view(nz, 1, 1, 1)
    z_agl = zc_4d - zc_4d[0:1] + 0.5 * dz_4d[0:1]

    # CG discharge criterion: breakdown channel reaches below Z_CG_CHANNEL_MAX_M AGL or strong surface E_z
    low_channel = in_channel & (z_agl <= Z_CG_CHANNEL_MAX_M)
    sfc_ez_ratio = torch.abs(e_z[0]) / torch.clamp(e_crit[0], min=1.0)
    is_cg_sub = (low_channel.any(dim=0)) | (triggered.squeeze(0) & (sfc_ez_ratio >= 0.08))  # [nc, ny, nx]
    is_cg_dom = is_cg_sub.any(dim=(-2, -1)).view(1, nc, 1, 1)

    # Neutralize fraction f_neut inside discharge channel; for pure IC discharges (not grounded),
    # equalize positive and negative bipolar charge integrals (Q_pair = min(Q_+, Q_-)) so net
    # IC space-charge transfer is strictly zero-sum, polarity-preserving, and shrinkage-only.
    neut_eff = torch.clamp(DISCHARGE_NEUT_FRAC * torch.clamp(domain_max_ratio, min=1.0, max=6.0).view(1, nc, 1, 1), max=0.85)
    chan_f = in_channel.to(dtype)
    q_tot_vox = q_chg.sum(dim=0)  # [nz, nc, ny, nx]
    cell_vol = dz_4d * (dx_m * dy_m)
    q_pos_chan = (torch.clamp(q_tot_vox, min=0.0) * chan_f * cell_vol).sum(dim=(0, 2, 3), keepdim=True)
    q_neg_chan = (torch.clamp(-q_tot_vox, min=0.0) * chan_f * cell_vol).sum(dim=(0, 2, 3), keepdim=True)
    q_pair = torch.minimum(q_pos_chan, q_neg_chan)
    ic_only = triggered & (~is_cg_dom)
    f_pos_ic = torch.where(
        q_pos_chan > 1.0e-30,
        neut_eff * (q_pair / torch.clamp(q_pos_chan, min=1.0e-30)),
        torch.zeros_like(q_pos_chan),
    )
    f_neg_ic = torch.where(
        q_neg_chan > 1.0e-30,
        neut_eff * (q_pair / torch.clamp(q_neg_chan, min=1.0e-30)),
        torch.zeros_like(q_neg_chan),
    )
    f_ic_vox = torch.where(
        q_tot_vox > 0.0,
        f_pos_ic,
        torch.where(q_tot_vox < 0.0, f_neg_ic, torch.zeros_like(q_tot_vox)),
    )
    f_eff_vox = torch.where(ic_only, f_ic_vox, neut_eff)
    dq_neut_5 = -f_eff_vox.unsqueeze(0) * chan_f.unsqueeze(0) * q_chg  # [5, nz, nc, ny, nx]
    q_chg = q_chg + dq_neut_5

    # Diagnose subcolumn flash-rate density [flashes m^-2 s^-1] from neutralized charge dipole magnitude
    # Each bipolar flash neutralizes +Q_flash and -Q_flash -> integral |dq_neut| dV = 2 * Q_flash * N_flash
    dq_abs_col_c = 0.5 * (dq_neut_5.sum(dim=0).abs() * dz_4d).sum(dim=0) * (dx_m * dy_m)  # [nc, ny, nx] [C]
    n_flashes_sub = dq_abs_col_c / Q_CHARGE_PER_FLASH_C
    flash_tot_sub = (n_flashes_sub / (dx_m * dy_m * dt_s)) * n_cyc  # [flashes m^-2 s^-1]
    # Continuous first-principles CG fraction from resolved lower-column vs total electrostatic breakdown energy
    er_safe = e_mag / torch.clamp(e_crit, min=1.0)
    e2_dz = (er_safe * er_safe) * torch.clamp(dz_4d, min=1.0)
    w_tot_e = e2_dz.sum(dim=0)
    w_cg_e = (e2_dz * (z_agl <= Z_CG_CHANNEL_MAX_M).to(dtype)).sum(dim=0)
    f_cg_cont = torch.clamp(w_cg_e / torch.clamp(w_tot_e, min=1.0e-12), 0.05, 0.80)
    f_cg_sub = torch.where(
        (flash_tot_sub > 0.0) & is_cg_sub,
        f_cg_cont,
        torch.zeros_like(flash_tot_sub),
    )
    flash_cg_sub = flash_tot_sub * f_cg_sub

    # Cold-cloud depth diagnostic for LightningDiagnostics parity (tropospheric < 12 km freezing level)
    is_warm = (temp >= C.T_FREEZE) & (zc_4d < 12000.0)
    z_freeze = torch.where(is_warm, zc_4d, torch.zeros_like(temp)).amax(dim=0)
    has_ice = ((q_i_pos + q_s + q_g) >= 1.0e-5) & (zc_4d < 22000.0)
    z_ice_top = torch.where(has_ice, zc_4d, torch.zeros_like(temp)).amax(dim=0)
    ccd_km = torch.clamp((z_ice_top - z_freeze) * 1.0e-3, min=0.0)

    # Update prognostic state in place
    state.q_chg = q_chg
    state.phi_e = phi_e
    state.e_mag = e_mag
    state.e_z = e_z

    flash_tot_cell = flash_tot_sub.reshape(nc, -1).mean(dim=-1)
    flash_cg_cell = flash_cg_sub.reshape(nc, -1).mean(dim=-1)

    # 8. Schumann & Huntrieser (2007) natural LNOx production & mass-conserving N deposition
    lnox_local_sub = LNOX_KG_N_PER_FLASH * flash_tot_sub
    lnox_cell = lnox_local_sub.reshape(nc, -1).mean(dim=-1)
    area_w = area_cell.to(device=dev, dtype=dtype)
    area_sum = torch.clamp(global_sum(area_w.sum()), min=1.0)
    lnox_global_mean = global_sum((lnox_cell * area_w).sum()) / area_sum

    n_dep_lnox_sub = (
        LNOX_LOCAL_DEP_FRAC * lnox_local_sub + (1.0 - LNOX_LOCAL_DEP_FRAC) * lnox_global_mean
    )
    n_dep_lnox_cell = n_dep_lnox_sub.reshape(nc, -1).mean(dim=-1)

    return LightningDiagnostics(
        flash_tot_sub=flash_tot_sub,
        flash_cg_sub=flash_cg_sub,
        f_cg_sub=f_cg_sub,
        cold_cloud_km_sub=ccd_km,
        flash_tot_cell=flash_tot_cell,
        flash_cg_cell=flash_cg_cell,
        n_dep_lnox_sub=n_dep_lnox_sub,
        n_dep_lnox_cell=n_dep_lnox_cell,
    )


# =========================================================================
# Online Self-Distilling Superparameterization (OSSP) Lightning Head
# Runs full-resolution 2 km CRM lightning (`explicit_bulk` or `diagnostic`)
# strictly on active OSSP teacher columns and distills a universal,
# map-free two-part Hurdle MLP onto student columns at negligible cost.
# =========================================================================

LIGHTNING_DISTILL_N_FEAT: int = 15
LIGHTNING_DISTILL_FEAT_VERSION: int = 2
LIGHTNING_FLASH_LOG_SCALE: float = 1.0e-13  # Scale [flashes m^-2 s^-1] for log1p compression
LIGHTNING_DISTILL_VERSION: int = 36


class LightningSelfDistillNet(nn.Module):
    """Compact map-free Hurdle ResMLP mapping 15 atmospheric-column features to lightning statistics.

    Outputs 4 unconstrained logits per column:
      0: `logit_p`      -> conditional strike logit gated strictly by mixed-phase presence guard
      1: `raw_log_rate` -> conditional flash intensity in `log1p(flash_tot / F_SCALE)` units
      2: `logit_fcg`    -> E[f_cg | flash_tot > 0, x] via sigmoid (active-storm buffer)
      3: `logit_ccd`    -> cold-cloud depth / 15 km via sigmoid (all-sky buffer)
    """

    def __init__(self, n_feat: int = LIGHTNING_DISTILL_N_FEAT, hidden_dim: int = 64) -> None:
        super().__init__()
        self.fc_in = nn.Linear(n_feat, hidden_dim)
        self.ln1 = nn.LayerNorm(hidden_dim)
        self.fc_mid = nn.Linear(hidden_dim, hidden_dim)
        self.ln2 = nn.LayerNorm(hidden_dim)
        self.fc_mid2 = nn.Linear(hidden_dim, hidden_dim)
        self.ln3 = nn.LayerNorm(hidden_dim)
        self.fc_out = nn.Linear(hidden_dim, 4)
        # Initialize strike probability strongly negative so untrained warmup never hallucinates storms
        nn.init.zeros_(self.fc_out.weight)
        with torch.no_grad():
            self.fc_out.bias.copy_(torch.tensor([-6.0, 0.5, -1.2, -1.0]))

    def compute_mixed_phase_guard(
        self,
        x: torch.Tensor,
        phys_gate: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Return pure physical non-inductive mixed-phase presence guard (ice and supercooled liquid)."""
        xf = x.float()
        mix_iwp = 0.1 * torch.expm1(torch.clamp(xf[:, 4], min=0.0, max=10.0))
        mix_lwc = 0.1 * torch.expm1(torch.clamp(xf[:, 5], min=0.0, max=10.0))
        hard_guard = ((mix_iwp > 1.0e-5) & (mix_lwc > 1.0e-6)).to(torch.float32)
        if phys_gate is not None:
            hard_guard = hard_guard * (phys_gate.float() > 0.5).to(torch.float32)
        return hard_guard

    def predict_flash_components(
        self,
        x: torch.Tensor,
        phys_gate: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `(raw_flash_cell, f_cg, ccd_km)` with pure physical mixed-phase guard only."""
        out_s = self.forward(x)
        hard_guard = self.compute_mixed_phase_guard(x, phys_gate=phys_gate)
        p_strike = hard_guard * torch.sigmoid(out_s[:, 0].float())
        log_rate = torch.clamp(F.softplus(out_s[:, 1].float()), max=10.5)
        f_cg_s = torch.sigmoid(out_s[:, 2].float())
        ccd_s = 15.0 * torch.sigmoid(out_s[:, 3].float())
        raw_flash = p_strike * (LIGHTNING_FLASH_LOG_SCALE * torch.expm1(log_rate))
        return raw_flash.to(dtype=x.dtype), f_cg_s.to(dtype=x.dtype), ccd_s.to(dtype=x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.ln1(self.fc_in(x)))
        h = h + F.silu(self.ln2(self.fc_mid(h)))
        h = h + F.silu(self.ln3(self.fc_mid2(h)))
        return self.fc_out(h)


@dataclass
class LightningSelfDistillState:
    """State for teacher-CRM lightning online self-distillation (all-sky + active-storm Hurdle buffers)."""

    net: LightningSelfDistillNet
    opt: torch.optim.Optimizer
    # Unbiased all-sky dual-zone GPU buffer: ring [0, all_ring_cap) + Vitter reservoir [all_ring_cap, cap_all)
    all_x: torch.Tensor        # [cap_all, 15]
    all_hit: torch.Tensor      # [cap_all] float in {0, 1}
    all_ccd: torch.Tensor      # [cap_all] normalized cold-cloud depth in [0, 1]
    all_valid: torch.Tensor    # [cap_all] float unbiased base-cohort maturity mask in {0, 1}
    all_fl: torch.Tensor       # [cap_all] normalized linear flash rate fl_t / F_SCALE
    all_gate: torch.Tensor     # [cap_all] Host convective gate in [0, 1] for train/eval parity
    # Active-storm dual-zone GPU buffer: ring [0, act_ring_cap) + Vitter reservoir [act_ring_cap, cap_act)
    act_x: torch.Tensor        # [cap_act, 15]
    act_y: torch.Tensor        # [cap_act] log1p(flash_tot / F_SCALE)
    act_fcg: torch.Tensor      # [cap_act] f_cg in [0, 1]
    act_valid: torch.Tensor    # [cap_act] float active-storm mask in {0, 1}
    act_ccd: torch.Tensor | None = None  # [cap_act] normalized cold-cloud depth in [0, 1] for active storms
    act_gate: torch.Tensor | None = None # [cap_act] conv_gate factor used at inference for exact train/eval alignment
    all_ptr: int = 0
    all_size: int = 0
    all_ring_size: int = 0
    all_res_size: int = 0
    all_res_ptr: int = 0
    all_res_seen: int = 0
    all_res_stride: int = 1
    all_res_ptr_gpu: torch.Tensor | None = None
    all_res_size_gpu: torch.Tensor | None = None
    all_res_seen_gpu: torch.Tensor | None = None
    act_ptr: int = 0
    act_size: int = 0
    act_ptr_gpu: torch.Tensor | None = None
    act_size_gpu: torch.Tensor | None = None
    act_res_ptr_gpu: torch.Tensor | None = None
    act_res_size_gpu: torch.Tensor | None = None
    act_seen_gpu: torch.Tensor | None = None
    # Teacher slot tracking for clean neutral charge reset on cell rotation
    slot_cell_ids: torch.Tensor | None = None    # [n_t] int64
    slot_dwell_age: torch.Tensor | None = None   # [n_t] int32
    # EMA shadow network & adaptive continual-learning LR
    ema_net: LightningSelfDistillNet | None = None
    ema_decay: float = 0.985
    base_lr: float = 2.0e-3
    _last_lr: float = 2.0e-3
    # Online running diagnostics (CPU scalars synced on grad_updates cadence / checkpoint, never mid-step)
    steps_seen: int = 0
    grad_updates: int = 0
    warmup_steps: int = 20
    teacher_frac_last: float = 1.0
    ema_loss: float = 0.0
    ema_val_corr: float = 0.0
    ema_val_lrmse: float = 0.0
    # Zero-sync GPU scalar EMAs for live telemetry
    ema_loss_gpu: torch.Tensor | None = None
    ema_loss_valid_gpu: torch.Tensor | None = None
    ema_val_corr_gpu: torch.Tensor | None = None
    ema_val_corr_valid_gpu: torch.Tensor | None = None
    ema_val_lrmse_gpu: torch.Tensor | None = None

    def sync_cpu_metrics(self) -> None:
        """Pull GPU scalar EMAs into CPU diagnostics only at log/checkpoint boundaries."""
        if self.all_res_ptr_gpu is not None:
            self.all_res_ptr = int(self.all_res_ptr_gpu.detach().cpu().item())
        if self.all_res_size_gpu is not None:
            self.all_res_size = int(self.all_res_size_gpu.detach().cpu().item())
            self.all_size = int(self.all_ring_size) + int(self.all_res_size)
        if self.all_res_seen_gpu is not None:
            self.all_res_seen = int(self.all_res_seen_gpu.detach().cpu().item())
        if (
            self.ema_loss_gpu is not None
            and self.ema_loss_valid_gpu is not None
            and float(self.ema_loss_valid_gpu.detach().cpu().item()) > 0.5
        ):
            self.ema_loss = float(self.ema_loss_gpu.detach().cpu().item())
        if (
            self.ema_val_corr_gpu is not None
            and self.ema_val_corr_valid_gpu is not None
            and float(self.ema_val_corr_valid_gpu.detach().cpu().item()) > 0.5
        ):
            self.ema_val_corr = float(self.ema_val_corr_gpu.detach().cpu().item())
            if self.ema_val_lrmse_gpu is not None:
                self.ema_val_lrmse = float(self.ema_val_lrmse_gpu.detach().cpu().item())


def init_lightning_self_distill_state(
    device: torch.device | str = "cpu",
    *,
    hidden_dim: int = 64,
    cap_all: int = 16384,
    cap_act: int = 8192,
    lr: float = 2.0e-3,
) -> LightningSelfDistillState:
    """Allocate Hurdle lightning self-distillation MLP, EMA net, AdamW, and dual-zone GPU buffers."""
    import copy
    from aoba.crm_self_distill import _build_continual_adamw, _pick_coprime_stride

    dev = torch.device(device)
    net = LightningSelfDistillNet(n_feat=LIGHTNING_DISTILL_N_FEAT, hidden_dim=hidden_dim).to(dev)
    ema_net = copy.deepcopy(net).to(dev)
    for p in ema_net.parameters():
        p.requires_grad_(False)
    ema_net.eval()
    opt = _build_continual_adamw(net, lr=lr, device=dev, weight_decay=1.0e-4, betas=(0.9, 0.999))
    all_ring_cap = max(int(cap_all) // 2, 1)
    all_res_cap = max(int(cap_all) - all_ring_cap, 1)
    return LightningSelfDistillState(
        net=net,
        opt=opt,
        all_x=torch.zeros((cap_all, LIGHTNING_DISTILL_N_FEAT), device=dev, dtype=torch.float32),
        all_hit=torch.zeros((cap_all,), device=dev, dtype=torch.float32),
        all_ccd=torch.zeros((cap_all,), device=dev, dtype=torch.float32),
        all_valid=torch.zeros((cap_all,), device=dev, dtype=torch.float32),
        all_fl=torch.zeros((cap_all,), device=dev, dtype=torch.float32),
        all_gate=torch.zeros((cap_all,), device=dev, dtype=torch.float32),
        act_x=torch.zeros((cap_act, LIGHTNING_DISTILL_N_FEAT), device=dev, dtype=torch.float32),
        act_y=torch.zeros((cap_act,), device=dev, dtype=torch.float32),
        act_fcg=torch.zeros((cap_act,), device=dev, dtype=torch.float32),
        act_valid=torch.zeros((cap_act,), device=dev, dtype=torch.float32),
        act_ccd=torch.zeros((cap_act,), device=dev, dtype=torch.float32),
        act_gate=torch.ones((cap_act,), device=dev, dtype=torch.float32),
        all_res_stride=_pick_coprime_stride(all_res_cap),
        act_ptr_gpu=torch.zeros((), device=dev, dtype=torch.int64),
        act_size_gpu=torch.zeros((), device=dev, dtype=torch.int64),
        act_res_ptr_gpu=torch.zeros((), device=dev, dtype=torch.int64),
        act_res_size_gpu=torch.zeros((), device=dev, dtype=torch.int64),
        act_seen_gpu=torch.zeros((), device=dev, dtype=torch.int64),
        ema_net=ema_net,
        ema_decay=0.985,
        base_lr=float(lr),
        _last_lr=float(lr),
        ema_loss_gpu=torch.zeros((), device=dev, dtype=torch.float32),
        ema_loss_valid_gpu=torch.zeros((), device=dev, dtype=torch.float32),
        ema_val_corr_gpu=torch.zeros((), device=dev, dtype=torch.float32),
        ema_val_corr_valid_gpu=torch.zeros((), device=dev, dtype=torch.float32),
        ema_val_lrmse_gpu=torch.zeros((), device=dev, dtype=torch.float32),
    )


def extract_lightning_distill_features(
    rho_d: torch.Tensor,          # [nz, nc]
    theta_m: torch.Tensor,        # [nz, nc]
    q_v: torch.Tensor,            # [nz, nc]
    q_c: torch.Tensor,            # [nz, nc]
    q_i: torch.Tensor,            # [nz, nc]
    q_p: torch.Tensor,            # [nz, nc]
    z_c: torch.Tensor,            # [nz, nc]
    dz_c: torch.Tensor,           # [nz, nc]
    rain_3d: torch.Tensor,        # [nc, ny_t, nx_t] [kg m^-2 s^-1]
    snow_3d: torch.Tensor,        # [nc, ny_t, nx_t] [kg m^-2 s^-1]
    buoy_sfc: torch.Tensor,       # [nc] [m^2 s^-3]
    *,
    k_top_trop: int | None = None,
    ccn_cell: torch.Tensor | None = None,  # [nc] activated aerosol CCN concentration [m^-3]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 15 universal map-free physical column features `[nc, 15]` and convective gate `[nc]`."""
    from aoba.kernels import can_use_elem_metal, dispatch_lgt_extract_feat_metal

    nz_full, nc = rho_d.shape
    kt = nz_full if k_top_trop is None else max(min(int(k_top_trop), nz_full), 3)
    rho_s = rho_d[:kt]
    thm_s = theta_m[:kt]
    qv_s = q_v[:kt]
    qc_s = q_c[:kt]
    qi_s = q_i[:kt]
    qp_s = q_p[:kt]
    z_s = z_c[:kt]
    dz_s = dz_c[:kt]
    if can_use_elem_metal(rho_s):
        return dispatch_lgt_extract_feat_metal(
            rho_s=rho_s, thm_s=thm_s, qv_s=qv_s, qc_s=qc_s, qi_s=qi_s, qp_s=qp_s,
            z_s=z_s, dz_s=dz_s, rain_3d=rain_3d, snow_3d=snow_3d, buoy_sfc=buoy_sfc,
            ccn_cell=ccn_cell,
        )
    pres_c, _, temp = diagnose_pressure_temperature(rho_s, thm_s, qv_s)
    dm = torch.clamp(rho_s * dz_s, min=0.0)
    qv_pos = torch.clamp(qv_s, min=0.0)
    qc_pos = torch.clamp(qc_s, min=0.0)
    qi_pos = torch.clamp(qi_s, min=0.0)
    qp_pos = torch.clamp(qp_s, min=0.0)

    # Precipitation statistics in mm/day (cell-mean only: never use subgrid tile std, which differs
    # structurally between 2D CRM Teacher tiles and Student f_prec tiles and causes Teacher/Student bias!)
    rain_mm = torch.clamp(rain_3d.reshape(nc, -1).mean(dim=-1) * C.SECONDS_PER_DAY, min=0.0)
    snow_mm = torch.clamp(snow_3d.reshape(nc, -1).mean(dim=-1) * C.SECONDS_PER_DAY, min=0.0)

    # Column & mixed-phase (-40 C < T < 0 C) hydrometeor paths [kg m^-2]
    cwp = (dm * qc_pos).sum(dim=0)
    iwp = (dm * (qi_pos + qp_pos)).sum(dim=0)
    in_mix = ((temp < C.T_FREEZE) & (temp > C.T_FREEZE - 40.0)).to(rho_d.dtype)
    mix_iwp = (dm * (qi_pos + qp_pos) * in_mix).sum(dim=0)
    mix_lwc = (dm * qc_pos * in_mix).sum(dim=0)

    # Thermodynamic instability proxy (boundary-layer theta_e minus mid-tropospheric theta)
    t_sfc = temp[0]
    qv_low = qv_pos[0]
    th_e_low = thm_s[0] + (C.L_V0 / C.CP_D) * qv_low
    k_mid = min(max(kt // 3, 1), kt - 1)
    k_hi = min(max((2 * kt) // 3, k_mid + 1), kt)
    th_mid = thm_s[k_mid:k_hi].mean(dim=0)
    cape_proxy = torch.clamp((th_e_low - th_mid) / 30.0, 0.0, 4.0)

    # Freezing level and ice cloud-top heights AGL [km]
    z_agl_km = torch.clamp((z_s - z_s[0:1] + 0.5 * dz_s[0:1]) * 1.0e-3, min=0.0)
    z_frz_km = torch.where(temp >= C.T_FREEZE, z_agl_km, torch.zeros_like(z_agl_km)).amax(dim=0)
    has_ice = (qi_pos + qp_pos) >= 1.0e-5
    z_ctop_km = torch.where(has_ice, z_agl_km, torch.zeros_like(z_agl_km)).amax(dim=0)
    ccd_proxy_km = torch.clamp(z_ctop_km - z_frz_km, 0.0, 16.0)

    ccn_vec = (
        torch.clamp(ccn_cell.reshape(nc).to(device=rho_d.device, dtype=rho_d.dtype), min=0.0)
        if ccn_cell is not None
        else torch.full((nc,), 5.0e7, device=rho_d.device, dtype=rho_d.dtype)
    )
    p0_pa = torch.clamp(pres_c[0], min=1000.0)
    es0_pa = 611.2 * torch.exp(torch.clamp(17.67 * (t_sfc - C.T_FREEZE) / torch.clamp(t_sfc - 29.65, min=20.0), -25.0, 12.0))
    e0_pa = p0_pa * qv_low / (0.622 + 0.378 * qv_low)
    rh0_c = torch.clamp(e0_pa / torch.clamp(es0_pa, min=1.0), 0.05, 1.0)
    z_lcl_km = torch.clamp(0.125 * (t_sfc * t_sfc / 5420.0) * (-torch.log(rh0_c)), 0.0, 6.0)
    w_star_cbl = torch.pow(1000.0 * torch.clamp(buoy_sfc, min=0.0), 1.0 / 3.0)
    feats = torch.stack(
        [
            torch.log1p(rain_mm),
            torch.clamp(z_lcl_km / 3.0, 0.0, 2.5),
            torch.log1p(cwp * 10.0),
            torch.log1p(iwp * 10.0),
            torch.log1p(mix_iwp * 10.0),
            torch.log1p(mix_lwc * 10.0),
            torch.clamp((t_sfc - C.T_FREEZE) / 30.0, -3.0, 3.0),
            cape_proxy,
            torch.clamp(qv_low / 0.02, 0.0, 3.0),
            torch.clamp(z_frz_km / 6.0, 0.0, 3.0),
            torch.clamp(z_ctop_km / 16.0, 0.0, 2.0),
            torch.clamp(ccd_proxy_km / 12.0, 0.0, 2.0),
            torch.clamp(w_star_cbl / 2.5, 0.0, 3.0),
            # Symmetric riming-intensity proxy (total precip * mixed-phase ice path): identically defined
            # on both Teacher and Student host columns with zero subgrid-tiling feature leakage.
            torch.log1p(torch.clamp((rain_mm + snow_mm) * mix_iwp * 10.0, min=0.0)),
            # Aerosol CCN concentration proxy (Twomey/Avila riming contrast between clean ocean & continental plumes).
            torch.log1p(ccn_vec / 5.0e7),
        ],
        dim=-1,
    )
    feats = torch.nan_to_num(feats, nan=0.0, posinf=5.0, neginf=-5.0)
    # Pure physical non-inductive mixed-phase presence guard; all convective/aerosol
    # electrification relationships are learned directly by LightningSelfDistillNet(x).
    has_mixed_ice = (mix_iwp > 1.0e-5) & (mix_lwc > 1.0e-6)
    conv_gate = has_mixed_ice.to(rho_d.dtype)
    return feats, conv_gate


def _lt_loss_and_step(distill_state: LightningSelfDistillState, inp: list[torch.Tensor]) -> list[torch.Tensor]:
    """Shared end-to-end Hurdle + shifted Poisson-deviance optimization step (zero closure params)."""
    xa, ha, ca, wa, fa, ga = inp[0], inp[1], inp[2], inp[3], inp[4], inp[5]
    with torch.amp.autocast(xa.device.type, enabled=False):
        pred_a = distill_state.net(xa.float())
        hard_guard_a = distill_state.net.compute_mixed_phase_guard(xa.float(), phys_gate=ga.float())
        w_m_sum = torch.clamp(wa.float().sum(), min=1.0)
        # Mask unaligned zero-gradient rows (hard_guard_a == 0) out of strike/rate losses so
        # shadow-teacher vs. host phase mismatches cannot pin ema_loss > 1.2 or trigger OOD bursts.
        w_g = wa.float() * hard_guard_a
        w_g_sum = torch.clamp(w_g.sum(), min=1.0)
        has_g = (w_g.sum() > 0.5).to(torch.float32)
        p_raw_a = torch.sigmoid(pred_a[:, 0].float())
        loss_hit = has_g * (
            F.binary_cross_entropy_with_logits(pred_a[:, 0].float(), ha.float(), reduction="none") * w_g
        ).sum() / w_g_sum
        raw_rate_a = torch.clamp(F.softplus(pred_a[:, 1].float()), max=10.5)
        mu_a = p_raw_a * torch.expm1(raw_rate_a)
        y_a = torch.clamp(fa.float(), min=0.0, max=4.0e4)
        eps_a = 1.0e-2
        d_pois = (mu_a - y_a) - (y_a + eps_a) * torch.log((mu_a + eps_a) / (y_a + eps_a))
        y_a_mean = torch.clamp((y_a * w_g).sum() / w_g_sum, min=0.5).detach()
        loss_pois = has_g * (((torch.clamp(d_pois, min=0.0) * w_g).sum() / w_g_sum) / y_a_mean)
        loss_ccd = (
            ((torch.sigmoid(pred_a[:, 3].float()) - ca.float()) ** 2) * wa.float()
        ).sum() / w_m_sum
        loss = loss_hit + 0.5 * loss_pois + 0.25 * loss_ccd
        if len(inp) >= 12:
            xp, yp, fp, wp, cp = inp[6], inp[7], inp[8], inp[9], inp[10]
            pred_p = distill_state.net(xp.float())
            w_p_sum = torch.clamp(wp.float().sum(), min=1.0)
            has_p = (wp.float().sum() > 0.5).to(torch.float32)
            pred_y_p = torch.clamp(F.softplus(pred_p[:, 1].float()), max=10.5)
            mu_pos = torch.expm1(pred_y_p)
            y_pos = torch.clamp(torch.expm1(torch.clamp(yp.float(), min=0.0, max=10.5)), min=0.0, max=4.0e4)
            eps_pos = 1.0
            d_pos = (mu_pos - y_pos) - (y_pos + eps_pos) * torch.log((mu_pos + eps_pos) / (y_pos + eps_pos))
            y_pos_mean = torch.clamp((y_pos * wp.float()).sum() / w_p_sum, min=5.0).detach()
            loss_rate = ((torch.clamp(d_pos, min=0.0) * wp.float()).sum() / w_p_sum) / y_pos_mean
            loss_fcg = (
                F.binary_cross_entropy_with_logits(pred_p[:, 2].float(), fp.float(), reduction="none") * wp.float()
            ).sum() / w_p_sum
            loss_ccd_act = (
                ((torch.sigmoid(pred_p[:, 3].float()) - cp.float()) ** 2) * wp.float()
            ).sum() / w_p_sum
            loss = loss + has_p * (loss_rate + 0.35 * loss_fcg + 0.75 * loss_ccd_act)
    distill_state.opt.zero_grad(set_to_none=False)
    loss.backward()
    grads_lt = [p.grad for p in distill_state.net.parameters() if p.grad is not None]
    if grads_lt:
        for _g in grads_lt:
            torch.nan_to_num_(_g, nan=0.0, posinf=0.0, neginf=0.0)
        norms_lt = torch._foreach_norm(grads_lt)
        tot_norm_lt = torch.linalg.vector_norm(torch.stack(norms_lt))
        clip_coef_lt = torch.clamp(2.0 / (tot_norm_lt + 1.0e-6), max=1.0)
        torch._foreach_mul_(grads_lt, clip_coef_lt)
    step_optimizer_zero_sync(distill_state.opt)
    return [loss.detach()]


def _ring_push(buf: torch.Tensor, ptr: int, size: int, vals: torch.Tensor) -> tuple[int, int]:
    """Append `[n, ...]` tensor into circular GPU buffer without CPU-GPU synchronization."""
    n = int(vals.shape[0])
    cap = int(buf.shape[0])
    if n <= 0 or cap <= 0:
        return ptr, size
    if n >= cap:
        buf.copy_(vals[-cap:])
        return 0, cap
    end = ptr + n
    if end <= cap:
        buf[ptr:end].copy_(vals)
        new_ptr = end % cap
    else:
        first = cap - ptr
        buf[ptr:].copy_(vals[:first])
        buf[: n - first].copy_(vals[first:])
        new_ptr = n - first
    return new_ptr, min(size + n, cap)


def _push_all_lightning_dual(
    distill_state: LightningSelfDistillState,
    x_t: torch.Tensor,
    hit_t: torch.Tensor,
    ccd_norm_t: torch.Tensor,
    all_valid_t: torch.Tensor,
    fl_norm_t: torch.Tensor,
    gate_all_t: torch.Tensor,
) -> None:
    """Push all-sky lightning samples into dual-zone ring + Vitter reservoir with resolution-invariant cap."""
    from aoba.crm_self_distill import _pick_coprime_stride, _replay_stride_indices, _reservoir_blend

    b = int(x_t.shape[0])
    cap = int(distill_state.all_x.shape[0])
    if b <= 0 or cap <= 0:
        return
    dev = x_t.device
    ring_cap = max(cap // 2, 1)
    res_cap = max(cap - ring_cap, 0)
    if b > 128 and distill_state.all_ring_size >= 2048:
        sub_stride = _pick_coprime_stride(b)
        sub_off = int((distill_state.all_ptr + distill_state.steps_seen) % b)
        sub_idx = _replay_stride_indices(sub_off, sub_stride, 128, b, dev)
        x_t = x_t.index_select(0, sub_idx)
        hit_t = hit_t.index_select(0, sub_idx)
        ccd_norm_t = ccd_norm_t.index_select(0, sub_idx)
        all_valid_t = all_valid_t.index_select(0, sub_idx)
        fl_norm_t = fl_norm_t.index_select(0, sub_idx)
        gate_all_t = gate_all_t.index_select(0, sub_idx)
        b = 128
    if b > ring_cap:
        perm = torch.randperm(b, device=dev)[:ring_cap]
        x_t = x_t.index_select(0, perm)
        hit_t = hit_t.index_select(0, perm)
        ccd_norm_t = ccd_norm_t.index_select(0, perm)
        all_valid_t = all_valid_t.index_select(0, perm)
        fl_norm_t = fl_norm_t.index_select(0, perm)
        gate_all_t = gate_all_t.index_select(0, perm)
        b = ring_cap

    # Uniform random shuffle BEFORE splitting ring vs reservoir so OOD tail slots
    # placed after base_sel never concentrate in the long-horizon reservoir.
    perm_all = torch.randperm(b, device=dev)
    x_t = x_t.index_select(0, perm_all)
    hit_t = hit_t.index_select(0, perm_all)
    ccd_norm_t = ccd_norm_t.index_select(0, perm_all)
    all_valid_t = all_valid_t.index_select(0, perm_all)
    fl_norm_t = fl_norm_t.index_select(0, perm_all)
    gate_all_t = gate_all_t.index_select(0, perm_all)

    n_ring = max(1, (3 * b) // 4) if res_cap > 0 else b
    w0 = int(distill_state.all_ptr) % ring_cap
    first = min(n_ring, ring_cap - w0)
    rem = n_ring - first
    distill_state.all_x[w0 : w0 + first].copy_(x_t[:first])
    distill_state.all_hit[w0 : w0 + first].copy_(hit_t[:first])
    distill_state.all_ccd[w0 : w0 + first].copy_(ccd_norm_t[:first])
    distill_state.all_valid[w0 : w0 + first].copy_(all_valid_t[:first])
    distill_state.all_fl[w0 : w0 + first].copy_(fl_norm_t[:first])
    distill_state.all_gate[w0 : w0 + first].copy_(gate_all_t[:first])
    if rem > 0:
        distill_state.all_x[:rem].copy_(x_t[first:n_ring])
        distill_state.all_hit[:rem].copy_(hit_t[first:n_ring])
        distill_state.all_ccd[:rem].copy_(ccd_norm_t[first:n_ring])
        distill_state.all_valid[:rem].copy_(all_valid_t[first:n_ring])
        distill_state.all_fl[:rem].copy_(fl_norm_t[first:n_ring])
        distill_state.all_gate[:rem].copy_(gate_all_t[first:n_ring])
    distill_state.all_ptr = (w0 + n_ring) % ring_cap
    distill_state.all_ring_size = min(ring_cap, int(distill_state.all_ring_size) + n_ring)

    # Zero-sync dual-zone reservoir update (matches `_ring_push_masked_active` GPU-pointer pattern).
    n_cand = int(x_t.shape[0]) - n_ring
    if n_cand > 0 and res_cap > 0:
        if distill_state.all_res_ptr_gpu is None:
            distill_state.all_res_ptr_gpu = torch.tensor(int(distill_state.all_res_ptr) % res_cap, device=dev, dtype=torch.int64)
        if distill_state.all_res_size_gpu is None:
            distill_state.all_res_size_gpu = torch.tensor(
                min(max(int(distill_state.all_res_size), 0), res_cap), device=dev, dtype=torch.int64
            )
        if distill_state.all_res_seen_gpu is None:
            distill_state.all_res_seen_gpu = torch.tensor(max(int(distill_state.all_res_seen), 0), device=dev, dtype=torch.int64)

        vf_cand = (all_valid_t[n_ring:] > 0.5).to(torch.float32)
        _, perm_c = torch.sort(vf_cand, dim=0, descending=True)
        k_res = min(n_cand, res_cap)
        perm_c = perm_c[:k_res]
        v_s = vf_cand.index_select(0, perm_c)
        m_1d = v_s > 0.5
        m_2d = m_1d.unsqueeze(-1)
        xr_s = x_t[n_ring:].index_select(0, perm_c)
        hr_s = hit_t[n_ring:].index_select(0, perm_c)
        cr_s = ccd_norm_t[n_ring:].index_select(0, perm_c)
        fr_s = fl_norm_t[n_ring:].index_select(0, perm_c)
        gr_s = gate_all_t[n_ring:].index_select(0, perm_c)
        n_add = v_s.sum().to(torch.int64)

        stride = int(distill_state.all_res_stride)
        if stride <= 1 or math.gcd(stride, res_cap) != 1:
            stride = _pick_coprime_stride(res_cap)
            distill_state.all_res_stride = stride

        is_growing = distill_state.all_res_size_gpu < res_cap
        ar_k = torch.arange(k_res, device=dev, dtype=torch.int64)
        p_acc = torch.clamp(
            float(res_cap) / torch.clamp(distill_state.all_res_seen_gpu.float() + n_add.float(), min=1.0),
            min=0.02,
            max=1.0,
        )
        accept = torch.where(is_growing, m_1d, m_1d & (torch.rand((k_res,), device=dev) < p_acc))
        acc_2d = accept.unsqueeze(-1)
        dst_seq = ring_cap + ((distill_state.all_res_ptr_gpu + ar_k) % res_cap)
        dst_rand = ring_cap + ((distill_state.all_res_ptr_gpu + ar_k * stride) % res_cap)
        dst_r = torch.where(is_growing, dst_seq, dst_rand)

        distill_state.all_x.index_copy_(0, dst_r, torch.where(acc_2d, xr_s, distill_state.all_x.index_select(0, dst_r)))
        distill_state.all_hit.index_copy_(0, dst_r, torch.where(accept, hr_s, distill_state.all_hit.index_select(0, dst_r)))
        distill_state.all_ccd.index_copy_(0, dst_r, torch.where(accept, cr_s, distill_state.all_ccd.index_select(0, dst_r)))
        distill_state.all_valid.index_copy_(0, dst_r, torch.where(accept, v_s, distill_state.all_valid.index_select(0, dst_r)))
        distill_state.all_fl.index_copy_(0, dst_r, torch.where(accept, fr_s, distill_state.all_fl.index_select(0, dst_r)))
        distill_state.all_gate.index_copy_(0, dst_r, torch.where(accept, gr_s, distill_state.all_gate.index_select(0, dst_r)))

        n_res_add = torch.where(is_growing, n_add, torch.zeros((), device=dev, dtype=torch.int64))
        n_res_ptr_step = torch.where(
            is_growing,
            n_add,
            torch.full((), int(k_res) * int(stride), device=dev, dtype=torch.int64),
        )
        distill_state.all_res_ptr_gpu.copy_((distill_state.all_res_ptr_gpu + n_res_ptr_step) % res_cap)
        distill_state.all_res_size_gpu.copy_(torch.clamp(distill_state.all_res_size_gpu + n_res_add, max=res_cap))
        distill_state.all_res_seen_gpu.copy_(distill_state.all_res_seen_gpu + n_add)

        if dev.type == "cpu":
            distill_state.all_res_ptr = int(distill_state.all_res_ptr_gpu.item())
            distill_state.all_res_size = int(distill_state.all_res_size_gpu.item())
            distill_state.all_res_seen = int(distill_state.all_res_seen_gpu.item())
            distill_state.all_size = int(distill_state.all_ring_size) + int(distill_state.all_res_size)
        else:
            distill_state.all_size = int(distill_state.all_ring_size) + min(res_cap, max(int(distill_state.all_res_size), 0))
    else:
        distill_state.all_size = int(distill_state.all_ring_size) + int(distill_state.all_res_size)


def _sample_all_lightning_indices(
    distill_state: LightningSelfDistillState,
    b_all: int,
    dev: torch.device,
) -> torch.Tensor:
    """Sample 50% recency ring + 50% long-term reservoir indices for all-sky Hurdle training."""
    cap = int(distill_state.all_x.shape[0])
    ring_cap = max(cap // 2, 1)
    res_cap = max(cap - ring_cap, 0)
    r_sz = int(distill_state.all_ring_size)
    if dev.type != "cpu" and distill_state.all_res_size_gpu is not None and res_cap > 0 and r_sz > 0:
        n1 = b_all // 2
        n2 = b_all - n1
        i1 = torch.randint(0, r_sz, (n1,), device=dev)
        n_res = distill_state.all_res_size_gpu
        n_res_eff = torch.clamp(n_res, min=1).to(torch.float32)
        i2_raw = ring_cap + torch.clamp((torch.rand((n2,), device=dev, dtype=torch.float32) * n_res_eff).to(torch.int64), 0, res_cap - 1)
        i2_fb = torch.randint(0, r_sz, (n2,), device=dev)
        i2 = torch.where(n_res > 0, i2_raw, i2_fb)
        return torch.cat([i1, i2], dim=0)
    res_sz = int(distill_state.all_res_size)
    if r_sz > 0 and res_sz > 0:
        n1 = b_all // 2
        n2 = b_all - n1
        i1 = torch.randint(0, r_sz, (n1,), device=dev)
        i2 = torch.randint(ring_cap, ring_cap + res_sz, (n2,), device=dev)
        return torch.cat([i1, i2], dim=0)
    if r_sz > 0:
        return torch.randint(0, r_sz, (b_all,), device=dev)
    if res_sz > 0:
        return torch.randint(ring_cap, ring_cap + res_sz, (b_all,), device=dev)
    return torch.randint(0, max(int(distill_state.all_size), 1), (b_all,), device=dev)


def _ring_push_masked_active(
    distill_state: LightningSelfDistillState,
    top_x: torch.Tensor,
    top_y: torch.Tensor,
    top_fcg: torch.Tensor,
    top_valid: torch.Tensor,
    top_ccd: torch.Tensor,
    top_gate: torch.Tensor | None = None,
) -> None:
    """Append valid active storms into dual-zone ring + Vitter reservoir without CPU-GPU sync."""
    cap = int(distill_state.act_x.shape[0])
    ring_cap = max(cap // 2, 1)
    res_cap = max(cap - ring_cap, 0)
    k_top = int(top_x.shape[0])
    if k_top <= 0 or cap <= 0:
        return
    dev = top_x.device
    if distill_state.act_ptr_gpu is None:
        distill_state.act_ptr_gpu = torch.tensor(int(distill_state.act_ptr) % ring_cap, device=dev, dtype=torch.int64)
    if distill_state.act_size_gpu is None:
        distill_state.act_size_gpu = torch.tensor(
            min(max(int(distill_state.act_size), 0), ring_cap), device=dev, dtype=torch.int64
        )
    if distill_state.act_res_ptr_gpu is None:
        distill_state.act_res_ptr_gpu = torch.zeros((), device=dev, dtype=torch.int64)
    if distill_state.act_res_size_gpu is None:
        distill_state.act_res_size_gpu = torch.zeros((), device=dev, dtype=torch.int64)
    if distill_state.act_seen_gpu is None:
        distill_state.act_seen_gpu = torch.zeros((), device=dev, dtype=torch.int64)
    v_f = (top_valid > 0.5).to(torch.float32)
    _, perm = torch.sort(v_f, dim=0, descending=True)
    if k_top > ring_cap:
        perm = perm[:ring_cap]
        k_top = ring_cap
    v_s = v_f.index_select(0, perm)
    m_1d = v_s > 0.5
    m_2d = m_1d.unsqueeze(-1)
    tx_s = top_x.index_select(0, perm)
    ty_s = top_y.index_select(0, perm)
    tf_s = top_fcg.index_select(0, perm)
    tc_s = top_ccd.index_select(0, perm)
    tg_s = top_gate.index_select(0, perm) if (distill_state.act_gate is not None and top_gate is not None) else None

    ar_k = torch.arange(k_top, device=dev, dtype=torch.int64)
    dst_idx = (distill_state.act_ptr_gpu + ar_k) % ring_cap
    distill_state.act_x.index_copy_(0, dst_idx, torch.where(m_2d, tx_s, distill_state.act_x.index_select(0, dst_idx)))
    distill_state.act_y.index_copy_(0, dst_idx, torch.where(m_1d, ty_s, distill_state.act_y.index_select(0, dst_idx)))
    distill_state.act_fcg.index_copy_(0, dst_idx, torch.where(m_1d, tf_s, distill_state.act_fcg.index_select(0, dst_idx)))
    distill_state.act_valid.index_copy_(0, dst_idx, torch.where(m_1d, v_s, distill_state.act_valid.index_select(0, dst_idx)))
    if distill_state.act_ccd is not None:
        distill_state.act_ccd.index_copy_(0, dst_idx, torch.where(m_1d, tc_s, distill_state.act_ccd.index_select(0, dst_idx)))
    if distill_state.act_gate is not None and tg_s is not None:
        distill_state.act_gate.index_copy_(0, dst_idx, torch.where(m_1d, tg_s, distill_state.act_gate.index_select(0, dst_idx)))
    n_add = v_s.sum().to(torch.int64)
    distill_state.act_ptr_gpu.copy_((distill_state.act_ptr_gpu + n_add) % ring_cap)
    distill_state.act_size_gpu.copy_(torch.clamp(distill_state.act_size_gpu + n_add, max=ring_cap))

    if res_cap > 0:
        p_acc = torch.clamp(
            float(res_cap) / torch.clamp(distill_state.act_seen_gpu.float() + n_add.float(), min=1.0),
            min=0.02,
            max=1.0,
        )
        m_r_1d_raw = m_1d & (torch.rand((k_top,), device=dev) < p_acc)
        # Front-pack accepted storms during reservoir growth (eliminates empty holes when p_acc < 1)
        # and use coprime stride replacement once full (eliminates duplicate-index write races).
        _, perm_r = torch.sort(m_r_1d_raw.to(torch.float32), dim=0, descending=True)
        m_r_1d = m_r_1d_raw.index_select(0, perm_r)
        m_r_2d = m_r_1d.unsqueeze(-1)
        tx_r = tx_s.index_select(0, perm_r)
        ty_r = ty_s.index_select(0, perm_r)
        tf_r = tf_s.index_select(0, perm_r)
        tc_r = tc_s.index_select(0, perm_r)
        tg_r = tg_s.index_select(0, perm_r) if tg_s is not None else None
        from aoba.crm_self_distill import _pick_coprime_stride
        stride_a = _pick_coprime_stride(res_cap)
        dst_seq = ring_cap + ((distill_state.act_res_ptr_gpu + ar_k) % res_cap)
        dst_rand = ring_cap + ((distill_state.act_res_ptr_gpu + ar_k * stride_a) % res_cap)
        is_growing = distill_state.act_res_size_gpu < res_cap
        dst_r = torch.where(is_growing, dst_seq, dst_rand)
        distill_state.act_x.index_copy_(0, dst_r, torch.where(m_r_2d, tx_r, distill_state.act_x.index_select(0, dst_r)))
        distill_state.act_y.index_copy_(0, dst_r, torch.where(m_r_1d, ty_r, distill_state.act_y.index_select(0, dst_r)))
        distill_state.act_fcg.index_copy_(0, dst_r, torch.where(m_r_1d, tf_r, distill_state.act_fcg.index_select(0, dst_r)))
        distill_state.act_valid.index_copy_(0, dst_r, torch.where(m_r_1d, v_s.index_select(0, perm_r), distill_state.act_valid.index_select(0, dst_r)))
        if distill_state.act_ccd is not None:
            distill_state.act_ccd.index_copy_(0, dst_r, torch.where(m_r_1d, tc_r, distill_state.act_ccd.index_select(0, dst_r)))
        if distill_state.act_gate is not None and tg_r is not None:
            distill_state.act_gate.index_copy_(0, dst_r, torch.where(m_r_1d, tg_r, distill_state.act_gate.index_select(0, dst_r)))
        n_acc_r = m_r_1d.sum().to(torch.int64)
        n_res_add = torch.where(
            is_growing,
            n_acc_r,
            torch.zeros((), device=dev, dtype=torch.int64),
        )
        n_res_ptr_step = torch.where(
            is_growing,
            n_acc_r,
            torch.full((), int(k_top) * int(stride_a), device=dev, dtype=torch.int64),
        )
        distill_state.act_res_ptr_gpu.copy_((distill_state.act_res_ptr_gpu + n_res_ptr_step) % res_cap)
        distill_state.act_res_size_gpu.copy_(torch.clamp(distill_state.act_res_size_gpu + n_res_add, max=res_cap))
    distill_state.act_seen_gpu.copy_(distill_state.act_seen_gpu + n_add)


def _sample_active_lightning_indices(
    distill_state: LightningSelfDistillState,
    b_act: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Sample `[b_act]` 50/50 ring + reservoir indices from active storms without CPU-GPU sync."""
    cap = max(int(distill_state.act_x.shape[0]), 1)
    ring_cap = max(cap // 2, 1)
    res_cap = max(cap - ring_cap, 0)
    if distill_state.act_size_gpu is None:
        distill_state.act_size_gpu = torch.tensor(
            min(max(int(distill_state.act_size), 0), ring_cap), device=dev, dtype=torch.int64
        )
    n_ring = distill_state.act_size_gpu
    n_ring_eff = torch.clamp(n_ring, min=1).to(torch.float32)
    b_ring = b_act // 2 if res_cap > 0 else b_act
    b_res = b_act - b_ring
    idx_ring = torch.clamp((torch.rand((b_ring,), device=dev, dtype=torch.float32) * n_ring_eff).to(torch.int64), 0, ring_cap - 1)
    if b_res > 0 and distill_state.act_res_size_gpu is not None:
        n_res = distill_state.act_res_size_gpu
        n_res_eff = torch.clamp(n_res, min=1).to(torch.float32)
        idx_res_raw = ring_cap + torch.clamp((torch.rand((b_res,), device=dev, dtype=torch.float32) * n_res_eff).to(torch.int64), 0, res_cap - 1)
        idx_ring_fb = torch.clamp((torch.rand((b_res,), device=dev, dtype=torch.float32) * n_ring_eff).to(torch.int64), 0, ring_cap - 1)
        idx_res = torch.where(n_res > 0, idx_res_raw, idx_ring_fb)
        idx_p = torch.cat([idx_ring, idx_res], dim=0)
    else:
        idx_p = idx_ring if b_res == 0 else torch.clamp((torch.rand((b_act,), device=dev, dtype=torch.float32) * n_ring_eff).to(torch.int64), 0, ring_cap - 1)
    ready_p = (n_ring >= 4).to(torch.float32)
    wp_p = distill_state.act_valid.index_select(0, idx_p) * ready_p
    return idx_p, wp_p


def _has_seen_storm(distill_state: LightningSelfDistillState, dtype: torch.dtype) -> torch.Tensor:
    """True once active storm buffer holds >= 3 storms or persistent `act_seen_gpu >= 3`."""
    seen = distill_state.act_valid.sum() >= 3.0
    if distill_state.act_seen_gpu is not None:
        seen = seen | (distill_state.act_seen_gpu >= 3)
    return seen.to(dtype)


def sync_ossp_lightning_slots(
    *,
    lightning_scheme: str,
    explicit_state: ExplicitLightningState | None,
    distill_state: LightningSelfDistillState,
    teacher_crm: object,
    t_idx: torch.Tensor,
    nc: int,
    nz: int,
    any_slot_rotated: bool = True,
) -> ExplicitLightningState | None:
    """Update OSSP lightning cell-to-slot dwell counters & permute 5D charge state on rotation."""
    dev = t_idx.device
    dtype = teacher_crm.rho_d.dtype
    n_t = int(t_idx.numel())
    _, _, ny_full, nx_full = teacher_crm.rho_d.shape

    prev_ids = distill_state.slot_cell_ids
    _unrotated_fast = (
        not bool(any_slot_rotated)
        and prev_ids is not None
        and int(prev_ids.numel()) == n_t
        and distill_state.slot_dwell_age is not None
    )
    if _unrotated_fast:
        assert distill_state.slot_dwell_age is not None
        distill_state.slot_dwell_age.add_(1)
        kept = torch.ones((n_t,), device=dev, dtype=torch.bool)
        src_slot = torch.empty((0,), device=dev, dtype=torch.int64)
    elif prev_ids is None or int(prev_ids.numel()) != n_t or distill_state.slot_dwell_age is None:
        distill_state.slot_cell_ids = t_idx.detach().clone()
        distill_state.slot_dwell_age = torch.ones((n_t,), device=dev, dtype=torch.int32)
        kept = torch.zeros((n_t,), device=dev, dtype=torch.bool)
        src_slot = torch.arange(n_t, device=dev, dtype=torch.int64)
    else:
        cell_to_slot = torch.full((nc,), -1, device=dev, dtype=torch.int64)
        valid_prev = prev_ids >= 0
        slot_ar = torch.where(
            valid_prev,
            torch.arange(n_t, device=dev, dtype=torch.int64),
            torch.full((n_t,), -1, device=dev, dtype=torch.int64),
        )
        cell_to_slot.scatter_(0, torch.clamp(prev_ids, min=0, max=max(nc - 1, 0)), slot_ar)
        mapped_slot = cell_to_slot[torch.clamp(t_idx, min=0, max=max(nc - 1, 0))]
        kept = (mapped_slot >= 0) & (t_idx >= 0) & (t_idx < nc)
        src_slot = torch.clamp(mapped_slot, min=0)
        prev_age = distill_state.slot_dwell_age[src_slot]
        distill_state.slot_cell_ids = t_idx.detach().clone()
        distill_state.slot_dwell_age = torch.where(
            kept,
            prev_age + 1,
            torch.ones_like(distill_state.slot_dwell_age),
        )

    if distill_state.ema_loss_gpu is None or distill_state.ema_loss_valid_gpu is None:
        distill_state.ema_loss_gpu = torch.zeros((), device=dev, dtype=torch.float32)
        distill_state.ema_loss_valid_gpu = torch.zeros((), device=dev, dtype=torch.float32)
    if distill_state.ema_val_corr_gpu is None or distill_state.ema_val_corr_valid_gpu is None:
        distill_state.ema_val_corr_gpu = torch.zeros((), device=dev, dtype=torch.float32)
        distill_state.ema_val_corr_valid_gpu = torch.zeros((), device=dev, dtype=torch.float32)

    if str(lightning_scheme).strip().lower() == "explicit_bulk":
        if explicit_state is None or tuple(explicit_state.q_chg.shape) != (5, nz, n_t, ny_full, nx_full):
            explicit_state = init_explicit_lightning_state(
                nz=nz, n_cells=n_t, ny=ny_full, nx=nx_full, device=dev, dtype=dtype,
            )
        elif not _unrotated_fast:
            keep_mask = kept.to(dtype).view(1, 1, n_t, 1, 1)
            explicit_state.q_chg = explicit_state.q_chg.index_select(2, src_slot) * keep_mask
    return explicit_state


def run_ossp_teacher_3d_lightning_only(
    *,
    lightning_scheme: str,
    explicit_state: ExplicitLightningState | None,
    teacher_crm: object,
    t_idx: torch.Tensor,
    z_c_host: torch.Tensor,
    dz_c_host: torch.Tensor,
    area_cell: torch.Tensor,
    dx_crm: float,
    dt: float,
) -> tuple[LightningDiagnostics, ExplicitLightningState | None]:
    """Execute 3D CRM lightning strictly on `teacher_crm` without touching Hurdle MLP or ring buffers."""
    from aoba.lightning import LightningDiagnostics, compute_crm_lightning_and_lnox

    dev = z_c_host.device
    dtype = z_c_host.dtype
    nz, n_t, ny_full, nx_full = teacher_crm.rho_d.shape
    use_explicit = str(lightning_scheme).strip().lower() == "explicit_bulk"
    _is_dist = (
        hasattr(torch, "distributed")
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    if can_use_cuda_graph(dev) and (not _is_dist) and ((not use_explicit) or (explicit_state is not None)):
        _opt_attrs = ("u", "v", "q_r", "q_s", "q_g", "n_c", "n_i", "n_s", "n_g")
        _opt_flags = tuple(getattr(teacher_crm, a, None) is not None for a in _opt_attrs)
        _opt_vals = [getattr(teacher_crm, a) for a, has_a in zip(_opt_attrs, _opt_flags) if has_a]
        _in_t: list[torch.Tensor] = [
            z_c_host, dz_c_host, area_cell, t_idx,
            teacher_crm.rho_d, teacher_crm.theta_m, teacher_crm.q_v,
            teacher_crm.q_c, teacher_crm.q_i, teacher_crm.q_p, teacher_crm.w,
        ]
        if use_explicit:
            assert explicit_state is not None
            _in_t.append(explicit_state.q_chg)
        _in_t.extend(_opt_vals)

        def _tea_3d_lt_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            (zc_h_i, dzc_h_i, area_i, ti_i, cr_rho_i, cr_thm_i, cr_qv_i, cr_qc_i, cr_qi_i, cr_qp_i, cr_w_i) = inp[:11]
            idx_c = 11
            q_chg_i = inp[idx_c] if use_explicit else None
            if use_explicit:
                idx_c += 1
            opt_map_i: dict[str, torch.Tensor | None] = {}
            for a, has_a in zip(_opt_attrs, _opt_flags):
                if has_a:
                    opt_map_i[a] = inp[idx_c]
                    idx_c += 1
                else:
                    opt_map_i[a] = None
            zc_t_i = zc_h_i.index_select(1, ti_i)
            dzc_t_i = dzc_h_i.index_select(1, ti_i)
            area_t_i = area_i.index_select(0, ti_i)
            st_res: list[torch.Tensor] = []
            if use_explicit:
                assert q_chg_i is not None
                st_tmp = ExplicitLightningState(
                    q_chg=q_chg_i.clone(),
                    phi_e=torch.empty(0, device=dev, dtype=dtype),
                    e_mag=torch.empty(0, device=dev, dtype=dtype),
                    e_z=torch.empty(0, device=dev, dtype=dtype),
                )
                diag_i = step_explicit_bulk_lightning_and_lnox(
                    state=st_tmp,
                    rho_d=cr_rho_i, theta_m=cr_thm_i, q_v=cr_qv_i, q_c=cr_qc_i,
                    q_i=cr_qi_i, q_p=cr_qp_i, w_stag=cr_w_i,
                    z_c=zc_t_i, dz_c=dzc_t_i, area_cell=area_t_i,
                    dx=float(dx_crm), dt=float(dt), dy=float(dx_crm),
                    u_stag=opt_map_i["u"], v_stag=opt_map_i["v"],
                    q_r_prog=opt_map_i["q_r"], q_s_prog=opt_map_i["q_s"], q_g_prog=opt_map_i["q_g"],
                    n_c_prog=opt_map_i["n_c"], n_i_prog=opt_map_i["n_i"],
                    n_s_prog=opt_map_i["n_s"], n_g_prog=opt_map_i["n_g"],
                )
                st_res = [st_tmp.q_chg, st_tmp.phi_e, st_tmp.e_mag, st_tmp.e_z]
            else:
                diag_i = compute_crm_lightning_and_lnox(
                    rho_d=cr_rho_i, theta_m=cr_thm_i, q_v=cr_qv_i, q_i=cr_qi_i, q_p=cr_qp_i,
                    w_stag=cr_w_i, z_c=zc_t_i, dz_c=dzc_t_i, area_cell=area_t_i,
                    q_g_prog=opt_map_i["q_g"], q_s_prog=opt_map_i["q_s"],
                )
            return [
                diag_i.flash_tot_sub, diag_i.flash_cg_sub, diag_i.f_cg_sub, diag_i.cold_cloud_km_sub,
                diag_i.flash_tot_cell, diag_i.flash_cg_cell, diag_i.n_dep_lnox_sub, diag_i.n_dep_lnox_cell,
            ] + st_res

        _lt_uid = get_obj_cuda_graph_uid(explicit_state) if explicit_state is not None else get_obj_cuda_graph_uid(teacher_crm)
        _cg_key = (
            "ossp_teacher_3d_lt_only",
            _lt_uid,
            nz, int(z_c_host.shape[1]), n_t, ny_full, nx_full,
            use_explicit, _opt_flags, round(float(dx_crm), 4), round(float(dt), 6), dtype,
        )
        _out = run_cuda_graph_cached(
            _cg_key, _in_t, _tea_3d_lt_body,
            warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"ossp_teacher_lt_only_{_lt_uid}",
        )
        if use_explicit:
            assert explicit_state is not None
            explicit_state.q_chg.copy_(_out[8])
            explicit_state.phi_e = _out[9]
            explicit_state.e_mag = _out[10]
            explicit_state.e_z = _out[11]
        return LightningDiagnostics(*_out[:8]), explicit_state

    z_c_t = z_c_host.index_select(1, t_idx)
    dz_c_t = dz_c_host.index_select(1, t_idx)
    area_t = area_cell.index_select(0, t_idx)
    if use_explicit:
        diag_t = step_explicit_bulk_lightning_and_lnox(
            state=explicit_state,
            rho_d=teacher_crm.rho_d, theta_m=teacher_crm.theta_m, q_v=teacher_crm.q_v,
            q_c=teacher_crm.q_c, q_i=teacher_crm.q_i, q_p=teacher_crm.q_p, w_stag=teacher_crm.w,
            z_c=z_c_t, dz_c=dz_c_t, area_cell=area_t,
            dx=float(dx_crm), dt=float(dt), dy=float(dx_crm),
            u_stag=getattr(teacher_crm, "u", None), v_stag=getattr(teacher_crm, "v", None),
            q_r_prog=getattr(teacher_crm, "q_r", None), q_s_prog=getattr(teacher_crm, "q_s", None),
            q_g_prog=getattr(teacher_crm, "q_g", None), n_c_prog=getattr(teacher_crm, "n_c", None),
            n_i_prog=getattr(teacher_crm, "n_i", None), n_s_prog=getattr(teacher_crm, "n_s", None),
            n_g_prog=getattr(teacher_crm, "n_g", None),
        )
    else:
        diag_t = compute_crm_lightning_and_lnox(
            rho_d=teacher_crm.rho_d, theta_m=teacher_crm.theta_m, q_v=teacher_crm.q_v,
            q_i=teacher_crm.q_i, q_p=teacher_crm.q_p, w_stag=teacher_crm.w,
            z_c=z_c_t, dz_c=dz_c_t, area_cell=area_t,
            q_g_prog=getattr(teacher_crm, "q_g", None), q_s_prog=getattr(teacher_crm, "q_s", None),
        )
    return diag_t, explicit_state


def step_ossp_distilled_lightning(
    *,
    lightning_scheme: str,
    explicit_state: ExplicitLightningState | None,
    distill_state: LightningSelfDistillState,
    teacher_crm: object,
    t_idx: torch.Tensor,          # [n_t] int64
    s_idx: torch.Tensor,          # [n_s] int64
    rho_host: torch.Tensor,       # [nz, nc]
    theta_m_host: torch.Tensor,   # [nz, nc]
    q_v_host: torch.Tensor,       # [nz, nc]
    q_c_host: torch.Tensor,       # [nz, nc]
    q_i_host: torch.Tensor,       # [nz, nc]
    q_p_host: torch.Tensor,       # [nz, nc]
    z_c_host: torch.Tensor,       # [nz, nc]
    dz_c_host: torch.Tensor,      # [nz, nc]
    area_cell: torch.Tensor,      # [nc]
    rain_3d: torch.Tensor,        # [nc, ny_t, nx_t]
    snow_3d: torch.Tensor,        # [nc, ny_t, nx_t]
    buoy_sfc: torch.Tensor,       # [nc]
    ny_out: int,
    nx_out: int,
    dx_crm: float,
    dt: float,
    has_pool: bool,
    k_top_trop: int | None = None,
    rain_t_3d: torch.Tensor | None = None,  # [n_t, ny_t, nx_t] detached-dwell teacher precip
    snow_t_3d: torch.Tensor | None = None,  # [n_t, ny_t, nx_t] detached-dwell teacher snow
    ccn_cell: torch.Tensor | None = None,   # [nc] cell-level aerosol CCN concentration [m^-3]
    teacher_post_means: tuple[
        torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor
    ] | None = None,                        # optional precomputed (rho, thm, qv, qc, qi, qp) [nz, n_t]
    any_slot_rotated: bool = True,          # False skips 5D q_chg scatter/gather when pool did not rotate
    student_only: bool = False,
    teacher_only: bool = False,
    precomputed_teacher_out: tuple[LightningDiagnostics, ExplicitLightningState | None] | None = None,
    n_base_cohort: int | None = None,
    strat_mask: torch.Tensor | None = None,
) -> tuple[LightningDiagnostics, ExplicitLightningState | None]:
    """Run genuine full-res 2 km CRM lightning on OSSP teacher cells & distill onto student cells.

    Supports both `lightning_scheme = "explicit_bulk"` (SCALE-LT 5-species charge + FFT-Thomas
    Poisson + breakdown on teacher pool only, ~16-40 MB VRAM) and `lightning_scheme = "diagnostic"`.
    When `student_only=True` or `teacher_only=True`, decouples Student global Hurdle inference
    from Teacher 3D CRM harvest/online-training for asynchronous stream overlap.
    """
    from aoba.lightning import compute_crm_lightning_and_lnox

    dev = rho_host.device
    dtype = rho_host.dtype
    nz, nc = rho_host.shape
    n_t = int(t_idx.numel())
    if student_only:
        infer_net = distill_state.ema_net if (distill_state.ema_net is not None and distill_state.steps_seen >= 60) else distill_state.net
        infer_net.eval()
        feats_all, conv_gate = extract_lightning_distill_features(
            rho_host, theta_m_host, q_v_host, q_c_host, q_i_host, q_p_host,
            z_c_host, dz_c_host, rain_3d, snow_3d, buoy_sfc,
            k_top_trop=k_top_trop, ccn_cell=ccn_cell,
        )
        if int(s_idx.numel()) > 0:
            with torch.no_grad():
                use_contig_lt = bool(has_pool) or (n_t * 4 < nc)
                is_dist_lt = (
                    hasattr(torch, "distributed")
                    and torch.distributed.is_available()
                    and torch.distributed.is_initialized()
                )
                if can_use_cuda_graph(dev) and has_pool and use_contig_lt and (not is_dist_lt):
                    has_seen_storm_t = _has_seen_storm(distill_state, dtype)
                    is_post_wup = distill_state.grad_updates >= 20
                    warmup_alpha_val = (
                        min(max(float(distill_state.grad_updates - 19) / 40.0, 0.0), 1.0)
                        if is_post_wup
                        else 0.0
                    )
                    _wa_buf = getattr(distill_state, "_warmup_alpha_buf", None)
                    if (
                        not isinstance(_wa_buf, torch.Tensor)
                        or _wa_buf.device != dev
                        or _wa_buf.dtype != dtype
                    ):
                        _wa_buf = torch.tensor(warmup_alpha_val, device=dev, dtype=dtype)
                        distill_state._warmup_alpha_buf = _wa_buf  # type: ignore[attr-defined]
                        distill_state._warmup_alpha_val = warmup_alpha_val  # type: ignore[attr-defined]
                    elif getattr(distill_state, "_warmup_alpha_val", None) != warmup_alpha_val:
                        _wa_buf.fill_(warmup_alpha_val)
                        distill_state._warmup_alpha_val = warmup_alpha_val  # type: ignore[attr-defined]
                    warmup_alpha_t = _wa_buf
                    area_w = area_cell.to(device=dev, dtype=dtype)

                    def _ossp_stu_lt_only_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                        feats_i, gate_i, rain_i, snow_i, area_w_i, storm_i, warmup_a_i = inp
                        raw_flash_comp, f_cg_s, ccd_s = infer_net.predict_flash_components(
                            feats_i, phys_gate=gate_i
                        )
                        prec_s = torch.clamp(rain_i + snow_i, min=0.0)
                        raw_flash_s = storm_i * raw_flash_comp
                        flash_cell_s = raw_flash_s * warmup_a_i
                        cg_cell_s = flash_cell_s * f_cg_s
                        if prec_s.shape[-2] != ny_out or prec_s.shape[-1] != nx_out:
                            prec_s = F.interpolate(prec_s.unsqueeze(1), size=(ny_out, nx_out), mode="nearest").squeeze(1)
                        prec_mean = prec_s.mean(dim=(-2, -1), keepdim=True)
                        rel_w = torch.where(
                            prec_mean > 1.0e-10,
                            prec_s / torch.clamp(prec_mean, min=1.0e-10),
                            torch.ones_like(prec_s),
                        )
                        rel_w = rel_w / torch.clamp(rel_w.mean(dim=(-2, -1), keepdim=True), min=1.0e-6)
                        ft_sub = flash_cell_s.view(-1, 1, 1) * rel_w
                        fcg_sub = cg_cell_s.view(-1, 1, 1) * rel_w
                        fc_sub = f_cg_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous()
                        ck_sub = ccd_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous()
                        ft_cell = ft_sub.reshape(nc, -1).mean(dim=-1)
                        fc_cell = fcg_sub.reshape(nc, -1).mean(dim=-1)
                        lnox_local_sub = LNOX_KG_N_PER_FLASH * ft_sub
                        lnox_cell = lnox_local_sub.reshape(nc, -1).mean(dim=-1)
                        area_sum = torch.clamp(area_w_i.sum(), min=1.0)
                        lnox_global_mean = (lnox_cell * area_w_i).sum() / area_sum
                        ndep_sub = LNOX_LOCAL_DEP_FRAC * lnox_local_sub + (1.0 - LNOX_LOCAL_DEP_FRAC) * lnox_global_mean
                        ndep_cell = ndep_sub.reshape(nc, -1).mean(dim=-1)
                        return [ft_sub, fcg_sub, fc_sub, ck_sub, ft_cell, fc_cell, ndep_sub, ndep_cell]

                    lt_cg_only_key = (
                        "ossp_student_lightning_only",
                        get_obj_cuda_graph_uid(infer_net),
                        get_obj_cuda_graph_uid(distill_state),
                        nc, ny_out, nx_out, tuple(rain_3d.shape), dtype,
                    )
                    lt_cg_out = run_cuda_graph_cached(
                        lt_cg_only_key,
                        [feats_all, conv_gate, rain_3d, snow_3d, area_w, has_seen_storm_t, warmup_alpha_t],
                        _ossp_stu_lt_only_cg_body,
                        warmup_calls=0,
                        clone_outputs=False,
                        pool_tag="ossp_student_lt_only",
                    )
                    distill_state.steps_seen += 1
                    return LightningDiagnostics(*lt_cg_out), explicit_state

                if use_contig_lt:
                    raw_flash_comp, f_cg_s, ccd_s = infer_net.predict_flash_components(
                        feats_all, phys_gate=conv_gate
                    )
                    prec_s = torch.clamp(rain_3d + snow_3d, min=0.0)
                else:
                    raw_flash_comp, f_cg_s, ccd_s = infer_net.predict_flash_components(
                        feats_all[s_idx], phys_gate=conv_gate[s_idx]
                    )
                    prec_s = torch.clamp(rain_3d[s_idx] + snow_3d[s_idx], min=0.0)
                warmup_alpha = min(max(float(distill_state.grad_updates - 19) / 40.0, 0.0), 1.0)
                if distill_state.grad_updates >= 20:
                    has_seen_storm = _has_seen_storm(distill_state, dtype)
                    raw_flash_s = has_seen_storm * raw_flash_comp
                    flash_cell_s = raw_flash_s * warmup_alpha
                else:
                    flash_cell_s = torch.zeros_like(raw_flash_comp)
                cg_cell_s = flash_cell_s * f_cg_s
                if prec_s.shape[-2] != ny_out or prec_s.shape[-1] != nx_out:
                    prec_s = F.interpolate(prec_s.unsqueeze(1), size=(ny_out, nx_out), mode="nearest").squeeze(1)
                prec_mean = prec_s.mean(dim=(-2, -1), keepdim=True)
                rel_w = torch.where(
                    prec_mean > 1.0e-10,
                    prec_s / torch.clamp(prec_mean, min=1.0e-10),
                    torch.ones_like(prec_s),
                )
                rel_w = rel_w / torch.clamp(rel_w.mean(dim=(-2, -1), keepdim=True), min=1.0e-6)
                if use_contig_lt:
                    flash_tot_sub = flash_cell_s.view(-1, 1, 1) * rel_w
                    flash_cg_sub = cg_cell_s.view(-1, 1, 1) * rel_w
                    f_cg_sub = f_cg_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous()
                    ccd_km_sub = ccd_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous()
                else:
                    flash_tot_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
                    flash_cg_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
                    f_cg_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
                    ccd_km_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
                    flash_tot_sub.index_copy_(0, s_idx, flash_cell_s.view(-1, 1, 1) * rel_w)
                    flash_cg_sub.index_copy_(0, s_idx, cg_cell_s.view(-1, 1, 1) * rel_w)
                    f_cg_sub.index_copy_(0, s_idx, f_cg_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous())
                    ccd_km_sub.index_copy_(0, s_idx, ccd_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous())
        else:
            flash_tot_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
            flash_cg_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
            f_cg_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
            ccd_km_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)

        last_tea = getattr(distill_state, "_last_teacher_diag", None)
        if last_tea is not None and ((not has_pool) or distill_state.grad_updates < 20):
            from aoba.crm_self_distill import resample_tile_2d

            t_prev_idx, diag_prev = last_tea

            def _map_t_prev(arr: torch.Tensor) -> torch.Tensor:
                if arr.shape[-2] == ny_out and arr.shape[-1] == nx_out:
                    return arr
                return resample_tile_2d(arr, ny_out, nx_out)

            flash_tot_sub.index_copy_(0, t_prev_idx, _map_t_prev(diag_prev.flash_tot_sub))
            flash_cg_sub.index_copy_(0, t_prev_idx, _map_t_prev(diag_prev.flash_cg_sub))
            f_cg_sub.index_copy_(0, t_prev_idx, _map_t_prev(diag_prev.f_cg_sub))
            ccd_km_sub.index_copy_(0, t_prev_idx, _map_t_prev(diag_prev.cold_cloud_km_sub))

        distill_state.steps_seen += 1
        flash_tot_cell = flash_tot_sub.reshape(nc, -1).mean(dim=-1)
        flash_cg_cell = flash_cg_sub.reshape(nc, -1).mean(dim=-1)
        lnox_local_sub = LNOX_KG_N_PER_FLASH * flash_tot_sub
        lnox_cell = lnox_local_sub.reshape(nc, -1).mean(dim=-1)
        area_w = area_cell.to(device=dev, dtype=dtype)
        area_sum = torch.clamp(global_sum(area_w.sum()), min=1.0)
        lnox_global_mean = global_sum((lnox_cell * area_w).sum()) / area_sum
        n_dep_lnox_sub = LNOX_LOCAL_DEP_FRAC * lnox_local_sub + (1.0 - LNOX_LOCAL_DEP_FRAC) * lnox_global_mean
        n_dep_lnox_cell = n_dep_lnox_sub.reshape(nc, -1).mean(dim=-1)
        return (
            LightningDiagnostics(
                flash_tot_sub=flash_tot_sub,
                flash_cg_sub=flash_cg_sub,
                f_cg_sub=f_cg_sub,
                cold_cloud_km_sub=ccd_km_sub,
                flash_tot_cell=flash_tot_cell,
                flash_cg_cell=flash_cg_cell,
                n_dep_lnox_sub=n_dep_lnox_sub,
                n_dep_lnox_cell=n_dep_lnox_cell,
            ),
            explicit_state,
        )

    if teacher_only:
        if precomputed_teacher_out is None:
            explicit_state = sync_ossp_lightning_slots(
                lightning_scheme=lightning_scheme,
                explicit_state=explicit_state,
                distill_state=distill_state,
                teacher_crm=teacher_crm,
                t_idx=t_idx,
                nc=nc,
                nz=nz,
                any_slot_rotated=any_slot_rotated,
            )
            diag_t, explicit_state = run_ossp_teacher_3d_lightning_only(
                lightning_scheme=lightning_scheme,
                explicit_state=explicit_state,
                teacher_crm=teacher_crm,
                t_idx=t_idx,
                z_c_host=z_c_host,
                dz_c_host=dz_c_host,
                area_cell=area_cell,
                dx_crm=dx_crm,
                dt=dt,
            )
        else:
            diag_t, explicit_state = precomputed_teacher_out

        use_explicit = str(lightning_scheme).strip().lower() == "explicit_bulk"
        if distill_state.ema_loss_gpu is None or distill_state.ema_loss_valid_gpu is None:
            distill_state.ema_loss_gpu = torch.zeros((), device=dev, dtype=torch.float32)
            distill_state.ema_loss_valid_gpu = torch.zeros((), device=dev, dtype=torch.float32)
        if distill_state.ema_val_corr_gpu is None or distill_state.ema_val_corr_valid_gpu is None:
            distill_state.ema_val_corr_gpu = torch.zeros((), device=dev, dtype=torch.float32)
            distill_state.ema_val_corr_valid_gpu = torch.zeros((), device=dev, dtype=torch.float32)
        if distill_state.ema_val_lrmse_gpu is None:
            distill_state.ema_val_lrmse_gpu = torch.zeros((), device=dev, dtype=torch.float32)

        _pre_sliced_lt = (int(rho_host.shape[1]) == n_t and int(rain_3d.shape[0]) == n_t and n_t < int(area_cell.numel()))
        if _pre_sliced_lt:
            z_c_t = z_c_host
            dz_c_t = dz_c_host
            ccn_t = ccn_cell
            x_t_full, conv_gate_t = extract_lightning_distill_features(
                rho_host,
                theta_m_host,
                q_v_host,
                q_c_host,
                q_i_host,
                q_p_host,
                z_c_t,
                dz_c_t,
                rain_3d,
                snow_3d,
                buoy_sfc,
                k_top_trop=k_top_trop,
                ccn_cell=ccn_t,
            )
        else:
            z_c_t = z_c_host.index_select(1, t_idx)
            dz_c_t = dz_c_host.index_select(1, t_idx)
            # Always extract training features from Host columns so train/eval inputs match identically.
            ccn_t = ccn_cell.index_select(0, t_idx) if ccn_cell is not None else None
            x_t_full, conv_gate_t = extract_lightning_distill_features(
                rho_host.index_select(1, t_idx),
                theta_m_host.index_select(1, t_idx),
                q_v_host.index_select(1, t_idx),
                q_c_host.index_select(1, t_idx),
                q_i_host.index_select(1, t_idx),
                q_p_host.index_select(1, t_idx),
                z_c_t,
                dz_c_t,
                rain_3d.index_select(0, t_idx),
                snow_3d.index_select(0, t_idx),
                buoy_sfc.index_select(0, t_idx),
                k_top_trop=k_top_trop,
                ccn_cell=ccn_t,
            )
        x_t = x_t_full.detach()
        gate_all_t = conv_gate_t.detach().to(torch.float32)

        min_dwell = 2 if use_explicit else 1
        assert distill_state.slot_dwell_age is not None
        mature_f = (distill_state.slot_dwell_age >= min_dwell).to(torch.float32)
        if strat_mask is not None and int(strat_mask.numel()) == n_t:
            base_mask_f = strat_mask.to(device=dev, dtype=torch.float32)
            all_valid_t = mature_f * base_mask_f
            all_valid_t = torch.where(all_valid_t.sum() > 0.5, all_valid_t, mature_f)
        elif n_base_cohort is not None and 0 < int(n_base_cohort) < n_t:
            base_mask_f = (torch.arange(n_t, device=dev) < int(n_base_cohort)).to(torch.float32)
            all_valid_t = mature_f * base_mask_f
            all_valid_t = torch.where(all_valid_t.sum() > 0.5, all_valid_t, mature_f)
        else:
            all_valid_t = mature_f
        fl_t = diag_t.flash_tot_cell.detach()
        cg_t = diag_t.flash_cg_cell.detach()
        ccd_t = diag_t.cold_cloud_km_sub.reshape(n_t, -1).amax(dim=-1).detach()
        hit_t = (fl_t > 1.0e-14).to(torch.float32)
        fl_norm_t = torch.clamp(fl_t, min=0.0).to(torch.float32) / LIGHTNING_FLASH_LOG_SCALE
        ccd_norm_t = torch.clamp(ccd_t / 15.0, 0.0, 1.0)

        _push_all_lightning_dual(distill_state, x_t, hit_t, ccd_norm_t, all_valid_t, fl_norm_t, gate_all_t)

        is_act = (fl_t > 1.0e-14) & (all_valid_t > 0.5)
        k_top = min(max(32, n_t // 4), n_t)
        rand_key = torch.where(is_act, torch.rand_like(fl_t) + 1.0, torch.zeros_like(fl_t))
        top_key, top_idx = torch.topk(rand_key, k=k_top, dim=0)
        top_valid = (top_key > 0.5).to(torch.float32)
        top_fl = fl_t[top_idx]
        top_x = x_t[top_idx]
        top_y = torch.log1p(torch.clamp(top_fl, min=0.0) / LIGHTNING_FLASH_LOG_SCALE)
        top_fcg = torch.clamp(cg_t[top_idx] / torch.clamp(top_fl, min=1.0e-18), 0.0, 1.0)
        top_ccd = ccd_norm_t[top_idx]
        top_gate = gate_all_t[top_idx]

        if distill_state.act_ccd is None:
            distill_state.act_ccd = torch.zeros_like(distill_state.act_y)
        if distill_state.act_gate is None:
            distill_state.act_gate = torch.ones_like(distill_state.act_y)
        _ring_push_masked_active(distill_state, top_x, top_y, top_fcg, top_valid, top_ccd, top_gate)
        nc_global = int(area_cell.numel())
        distill_state.teacher_frac_last = float(n_t) / float(max(nc_global, 1))

        if distill_state.grad_updates >= 1:
            with torch.no_grad():
                distill_state.net.eval()
                stu_val_t, _, _ = distill_state.net.predict_flash_components(x_t, phys_gate=conv_gate_t)
                yt = torch.log1p(torch.clamp(fl_t, min=0.0) / LIGHTNING_FLASH_LOG_SCALE).to(torch.float32)
                ys = torch.log1p(torch.clamp(stu_val_t, min=0.0) / LIGHTNING_FLASH_LOG_SCALE).to(torch.float32)
                w_m = mature_f.to(torch.float32)
                w_tot = w_m.sum()
                w_sum = torch.clamp(w_tot, min=1.0)
                mt = (w_m * yt).sum() / w_sum
                ms = (w_m * ys).sum() / w_sum
                dt_v = yt - mt
                ds_v = ys - ms
                cov = (w_m * dt_v * ds_v).sum()
                vt = (w_m * dt_v * dt_v).sum()
                vs = (w_m * ds_v * ds_v).sum()
                has_var = ((w_tot >= 4.0) & (vt > 1.0e-10) & (vs > 1.0e-10)).to(torch.float32)
                r_cur = torch.clamp(cov / torch.sqrt(torch.clamp(vt * vs, min=1.0e-20)), -1.0, 1.0)
                lrmse_cur = torch.sqrt(torch.clamp((w_m * (yt - ys) ** 2).sum() / w_sum, min=0.0))
                has_lrmse = (w_tot >= 4.0).to(torch.float32)
                alpha_r = torch.where(distill_state.ema_val_corr_valid_gpu < 0.5, has_var, 0.05 * has_var)
                alpha_e = torch.where(distill_state.ema_val_corr_valid_gpu < 0.5, has_lrmse, 0.05 * has_lrmse)
                distill_state.ema_val_corr_gpu.mul_(1.0 - alpha_r).add_(alpha_r * r_cur)
                distill_state.ema_val_lrmse_gpu.mul_(1.0 - alpha_e).add_(alpha_e * lrmse_cur)
                distill_state.ema_val_corr_valid_gpu.copy_(torch.maximum(distill_state.ema_val_corr_valid_gpu, has_var))

        _min_all_lt = 1024 if (distill_state.steps_seen >= 60 and int(distill_state.all_x.shape[0]) >= 2048) else 32
        if distill_state.all_size >= _min_all_lt:
            from aoba.crm_self_distill import _set_optimizer_lr, _update_ema_weights
            from aoba.runtime import run_cuda_graph_train_step

            use_cg_lt = can_use_cuda_graph(dev)
            _ood_lt = distill_state.grad_updates >= 60 and (
                distill_state.ema_val_corr < 0.55
                or distill_state.ema_loss > 1.2
                or distill_state.ema_val_lrmse > 0.65
            )
            if distill_state.steps_seen < 240 and distill_state.all_size < 4096:
                n_lt_grad = 2
            elif distill_state.steps_seen < 1800 or _ood_lt:
                n_lt_grad = 1
            else:
                _lt_call_idx = int(getattr(distill_state, "_tea_call_idx", 0))
                n_lt_grad = 1 if (_lt_call_idx % 2 == 0) else 0
            distill_state._tea_call_idx = int(getattr(distill_state, "_tea_call_idx", 0)) + 1  # type: ignore[attr-defined]
            if n_lt_grad > 0:
                if distill_state.steps_seen < 240 or (
                    distill_state.grad_updates >= 60
                    and (
                        distill_state.ema_val_corr < 0.45
                        or distill_state.ema_loss > 1.2
                        or distill_state.ema_val_lrmse > 0.65
                    )
                ):
                    _tgt_lr_lt = distill_state.base_lr
                elif distill_state.steps_seen < 1800 or (distill_state.grad_updates >= 60 and distill_state.ema_val_corr < 0.65):
                    _tgt_lr_lt = 0.5 * distill_state.base_lr
                else:
                    _tgt_lr_lt = 0.2 * distill_state.base_lr
                distill_state._last_lr = _set_optimizer_lr(distill_state.opt, _tgt_lr_lt, distill_state._last_lr)
                b_all = 256 if use_cg_lt else min(256, distill_state.all_size)
                b_act = min(128, max(int(distill_state.act_x.shape[0]), 1))

                def _one_lt_grad_step_tea(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                    return _lt_loss_and_step(distill_state, inp)

                with torch.enable_grad():
                    distill_state.net.train()
                    for _ in range(n_lt_grad):
                        idx_a = _sample_all_lightning_indices(distill_state, b_all, dev)
                        step_in = [
                            distill_state.all_x.index_select(0, idx_a),
                            distill_state.all_hit.index_select(0, idx_a),
                            distill_state.all_ccd.index_select(0, idx_a),
                            distill_state.all_valid.index_select(0, idx_a),
                            distill_state.all_fl.index_select(0, idx_a),
                            distill_state.all_gate.index_select(0, idx_a),
                        ]
                        idx_p, wp_p = _sample_active_lightning_indices(distill_state, b_act, dev)
                        assert distill_state.act_ccd is not None
                        assert distill_state.act_gate is not None
                        step_in.extend([
                            distill_state.act_x.index_select(0, idx_p),
                            distill_state.act_y.index_select(0, idx_p),
                            distill_state.act_fcg.index_select(0, idx_p),
                            wp_p,
                            distill_state.act_ccd.index_select(0, idx_p),
                            distill_state.act_gate.index_select(0, idx_p),
                        ])
                        if use_cg_lt:
                            g_key = ("lt_ml_train", get_obj_cuda_graph_uid(distill_state.net), b_all, b_act)
                            loss_out = run_cuda_graph_train_step(
                                g_key, step_in, _one_lt_grad_step_tea, warmup_calls=0, optimizer=distill_state.opt,
                            )
                        else:
                            loss_out = _one_lt_grad_step_tea(step_in)
                        distill_state.grad_updates += 1
                        loss_val = loss_out[0].detach().to(torch.float32)
                        is_fin = torch.isfinite(loss_val).to(torch.float32)
                        loss_safe = torch.where(is_fin > 0.5, loss_val, torch.zeros_like(loss_val))
                        alpha_l = torch.where(distill_state.ema_loss_valid_gpu < 0.5, is_fin, 0.05 * is_fin)
                        distill_state.ema_loss_gpu.mul_(1.0 - alpha_l).add_(alpha_l * loss_safe)
                        distill_state.ema_loss_valid_gpu.copy_(torch.maximum(distill_state.ema_loss_valid_gpu, is_fin))
                        if distill_state.ema_net is not None:
                            _ema_d_lt = 0.0 if distill_state.steps_seen < 60 else (0.94 if (distill_state.grad_updates < 1500 or distill_state.ema_val_corr < 0.55 or distill_state.ema_val_lrmse > 0.65) else float(distill_state.ema_decay))
                            _update_ema_weights(distill_state.ema_net, distill_state.net, _ema_d_lt)
                        if distill_state.grad_updates % 16 == 0:
                            distill_state.sync_cpu_metrics()
        distill_state._last_teacher_diag = (t_idx.detach().clone(), diag_t)  # type: ignore[attr-defined]
        return diag_t, explicit_state

    _, _, ny_full, nx_full = teacher_crm.rho_d.shape

    # 1. Zero-sync GPU cell-to-slot continuity: preserve charge across slot reordering, reset new cells
    prev_ids = distill_state.slot_cell_ids
    _unrotated_fast = (
        not bool(any_slot_rotated)
        and prev_ids is not None
        and int(prev_ids.numel()) == n_t
        and distill_state.slot_dwell_age is not None
    )
    if _unrotated_fast:
        assert distill_state.slot_dwell_age is not None
        distill_state.slot_dwell_age.add_(1)
        kept = torch.ones((n_t,), device=dev, dtype=torch.bool)
        src_slot = torch.empty((0,), device=dev, dtype=torch.int64)
    elif prev_ids is None or int(prev_ids.numel()) != n_t or distill_state.slot_dwell_age is None:
        distill_state.slot_cell_ids = t_idx.detach().clone()
        distill_state.slot_dwell_age = torch.ones((n_t,), device=dev, dtype=torch.int32)
        kept = torch.zeros((n_t,), device=dev, dtype=torch.bool)
        src_slot = torch.arange(n_t, device=dev, dtype=torch.int64)
    else:
        cell_to_slot = torch.full((nc,), -1, device=dev, dtype=torch.int64)
        valid_prev = prev_ids >= 0
        slot_ar = torch.where(
            valid_prev,
            torch.arange(n_t, device=dev, dtype=torch.int64),
            torch.full((n_t,), -1, device=dev, dtype=torch.int64),
        )
        cell_to_slot.scatter_(0, torch.clamp(prev_ids, min=0, max=max(nc - 1, 0)), slot_ar)
        mapped_slot = cell_to_slot[torch.clamp(t_idx, min=0, max=max(nc - 1, 0))]
        kept = (mapped_slot >= 0) & (t_idx >= 0) & (t_idx < nc)
        src_slot = torch.clamp(mapped_slot, min=0)
        prev_age = distill_state.slot_dwell_age[src_slot]
        distill_state.slot_cell_ids = t_idx.detach().clone()
        distill_state.slot_dwell_age = torch.where(
            kept,
            prev_age + 1,
            torch.ones_like(distill_state.slot_dwell_age),
        )

    # 1b. Pre-initialize persistent EMA scalar buffers before CUDA Graph capture
    if distill_state.ema_loss_gpu is None or distill_state.ema_loss_valid_gpu is None:
        distill_state.ema_loss_gpu = torch.zeros((), device=dev, dtype=torch.float32)
        distill_state.ema_loss_valid_gpu = torch.zeros((), device=dev, dtype=torch.float32)
    if distill_state.ema_val_corr_gpu is None or distill_state.ema_val_corr_valid_gpu is None:
        distill_state.ema_val_corr_gpu = torch.zeros((), device=dev, dtype=torch.float32)
        distill_state.ema_val_corr_valid_gpu = torch.zeros((), device=dev, dtype=torch.float32)

    # 2. Execute 100% genuine 2 km CRM lightning strictly on active teacher columns (`[nz, n_t, ny_full, nx_full]`)
    use_explicit = str(lightning_scheme).strip().lower() == "explicit_bulk"
    if use_explicit:
        if explicit_state is None or tuple(explicit_state.q_chg.shape) != (5, nz, n_t, ny_full, nx_full):
            explicit_state = init_explicit_lightning_state(
                nz=nz, n_cells=n_t, ny=ny_full, nx=nx_full, device=dev, dtype=dtype,
            )
        elif not _unrotated_fast:
            # Zero-sync unconditional slot gather + mask: shifted dwelling cells follow their host cell ID
            keep_mask = kept.to(dtype).view(1, 1, n_t, 1, 1)
            explicit_state.q_chg = explicit_state.q_chg.index_select(2, src_slot) * keep_mask

    _is_dist_tea = (
        hasattr(torch, "distributed")
        and torch.distributed.is_available()
        and torch.distributed.is_initialized()
    )
    _can_cg_teacher_lt = (
        can_use_cuda_graph(dev)
        and has_pool
        and rain_t_3d is not None
        and snow_t_3d is not None
        and teacher_post_means is not None
        and (not _is_dist_tea)
        and ((not use_explicit) or (explicit_state is not None))
    )
    if _can_cg_teacher_lt:
        assert teacher_post_means is not None
        assert rain_t_3d is not None and snow_t_3d is not None
        _opt_tea_attrs = ("u", "v", "q_r", "q_s", "q_g", "n_c", "n_i", "n_s", "n_g")
        _opt_tea_flags = tuple(getattr(teacher_crm, a, None) is not None for a in _opt_tea_attrs)
        _opt_tea_vals = [getattr(teacher_crm, a) for a, has_a in zip(_opt_tea_attrs, _opt_tea_flags) if has_a]
        _has_ccn_lt = ccn_cell is not None
        _has_grad_val_lt = distill_state.grad_updates >= 1
        _k_top_lt = min(max(32, n_t // 4), n_t)
        _min_dwell_lt = 2 if use_explicit else 1
        _tea_cg_in: list[torch.Tensor] = [
            rho_host, theta_m_host, q_v_host, q_c_host, q_i_host, q_p_host,
            z_c_host, dz_c_host, rain_3d, snow_3d, buoy_sfc, area_cell,
            t_idx, distill_state.slot_dwell_age,
            teacher_crm.rho_d, teacher_crm.theta_m, teacher_crm.q_v,
            teacher_crm.q_c, teacher_crm.q_i, teacher_crm.q_p, teacher_crm.w,
        ]
        if _has_ccn_lt:
            assert ccn_cell is not None
            _tea_cg_in.append(ccn_cell)
        if use_explicit:
            assert explicit_state is not None
            _tea_cg_in.append(explicit_state.q_chg)
        _tea_cg_in.extend(_opt_tea_vals)

        if _has_grad_val_lt:
            distill_state.net.eval()

        def _ossp_teacher_lt_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            (
                rho_h_i, thm_h_i, qv_h_i, qc_h_i, qi_h_i, qp_h_i,
                zc_h_i, dzc_h_i, rn_3_i, sn_3_i, buoy_i, area_i,
                ti_i, dwell_i,
                cr_rho_i, cr_thm_i, cr_qv_i, cr_qc_i, cr_qi_i, cr_qp_i, cr_w_i,
            ) = inp[:21]
            idx_c = 21
            ccn_c_i = inp[idx_c] if _has_ccn_lt else None
            if _has_ccn_lt:
                idx_c += 1
            q_chg_i = inp[idx_c] if use_explicit else None
            if use_explicit:
                idx_c += 1
            opt_map_i: dict[str, torch.Tensor | None] = {}
            for a, has_a in zip(_opt_tea_attrs, _opt_tea_flags):
                if has_a:
                    opt_map_i[a] = inp[idx_c]
                    idx_c += 1
                else:
                    opt_map_i[a] = None

            zc_t_i = zc_h_i.index_select(1, ti_i)
            dzc_t_i = dzc_h_i.index_select(1, ti_i)
            area_t_i = area_i.index_select(0, ti_i)
            st_res_tensors: list[torch.Tensor] = []
            if use_explicit:
                assert q_chg_i is not None
                st_tmp = ExplicitLightningState(
                    q_chg=q_chg_i.clone(),
                    phi_e=torch.empty(0, device=dev, dtype=dtype),
                    e_mag=torch.empty(0, device=dev, dtype=dtype),
                    e_z=torch.empty(0, device=dev, dtype=dtype),
                )
                diag_i = step_explicit_bulk_lightning_and_lnox(
                    state=st_tmp,
                    rho_d=cr_rho_i,
                    theta_m=cr_thm_i,
                    q_v=cr_qv_i,
                    q_c=cr_qc_i,
                    q_i=cr_qi_i,
                    q_p=cr_qp_i,
                    w_stag=cr_w_i,
                    z_c=zc_t_i,
                    dz_c=dzc_t_i,
                    area_cell=area_t_i,
                    dx=float(dx_crm),
                    dt=float(dt),
                    dy=float(dx_crm),
                    u_stag=opt_map_i["u"],
                    v_stag=opt_map_i["v"],
                    q_r_prog=opt_map_i["q_r"],
                    q_s_prog=opt_map_i["q_s"],
                    q_g_prog=opt_map_i["q_g"],
                    n_c_prog=opt_map_i["n_c"],
                    n_i_prog=opt_map_i["n_i"],
                    n_s_prog=opt_map_i["n_s"],
                    n_g_prog=opt_map_i["n_g"],
                )
                st_res_tensors = [st_tmp.q_chg, st_tmp.phi_e, st_tmp.e_mag, st_tmp.e_z]
            else:
                diag_i = compute_crm_lightning_and_lnox(
                    rho_d=cr_rho_i,
                    theta_m=cr_thm_i,
                    q_v=cr_qv_i,
                    q_i=cr_qi_i,
                    q_p=cr_qp_i,
                    w_stag=cr_w_i,
                    z_c=zc_t_i,
                    dz_c=dzc_t_i,
                    area_cell=area_t_i,
                    q_g_prog=opt_map_i["q_g"],
                    q_s_prog=opt_map_i["q_s"],
                )

            feats_i, conv_gate_i = extract_lightning_distill_features(
                rho_h_i, thm_h_i, qv_h_i, qc_h_i, qi_h_i, qp_h_i,
                zc_h_i, dzc_h_i, rn_3_i, sn_3_i, buoy_i,
                k_top_trop=k_top_trop, ccn_cell=ccn_c_i,
            )
            # Train strictly on Host features so train/eval inputs match identically.
            x_t_i = feats_i.index_select(0, ti_i).detach()
            conv_gate_t_i = conv_gate_i.index_select(0, ti_i).detach()

            mature_i = (dwell_i >= _min_dwell_lt).to(torch.float32)
            fl_i = diag_i.flash_tot_cell.detach()
            cg_i = diag_i.flash_cg_cell.detach()
            ccd_i = diag_i.cold_cloud_km_sub.reshape(n_t, -1).amax(dim=-1).detach()
            hit_i = (fl_i > 1.0e-14).to(torch.float32)
            ccd_norm_i = torch.clamp(ccd_i / 15.0, 0.0, 1.0)

            if strat_mask is not None:
                _base_coh_m = strat_mask.to(device=dev, dtype=torch.bool).reshape(-1)[:n_t]
            elif n_base_cohort is not None and 0 < int(n_base_cohort) < n_t:
                _base_coh_m = torch.arange(n_t, device=dev) < int(n_base_cohort)
            else:
                _base_coh_m = torch.ones((n_t,), device=dev, dtype=torch.bool)
            is_act_i = (fl_i > 1.0e-14) & (mature_i > 0.5) & _base_coh_m
            rand_key_i = torch.where(is_act_i, torch.rand_like(fl_i) + 1.0, torch.zeros_like(fl_i))
            top_key_i, top_idx_i = torch.topk(rand_key_i, k=_k_top_lt, dim=0)
            top_valid_i = (top_key_i > 0.5).to(torch.float32)
            top_fl_i = fl_i[top_idx_i]
            top_x_i = x_t_i[top_idx_i]
            top_y_i = torch.log1p(torch.clamp(top_fl_i, min=0.0) / LIGHTNING_FLASH_LOG_SCALE)
            top_fcg_i = torch.clamp(cg_i[top_idx_i] / torch.clamp(top_fl_i, min=1.0e-18), 0.0, 1.0)
            top_ccd_i = ccd_norm_i[top_idx_i]
            top_gate_i = conv_gate_t_i[top_idx_i].to(torch.float32)

            if _has_grad_val_lt:
                with torch.no_grad():
                    stu_val_i, _, _ = distill_state.net.predict_flash_components(x_t_i, phys_gate=conv_gate_t_i)
                    yt_i = torch.log1p(torch.clamp(fl_i, min=0.0) / LIGHTNING_FLASH_LOG_SCALE).to(torch.float32)
                    ys_i = torch.log1p(torch.clamp(stu_val_i, min=0.0) / LIGHTNING_FLASH_LOG_SCALE).to(torch.float32)
                    w_m_i = mature_i.to(torch.float32)
                    w_tot_i = w_m_i.sum()
                    w_sum_i = torch.clamp(w_tot_i, min=1.0)
                    mt_i = (w_m_i * yt_i).sum() / w_sum_i
                    ms_i = (w_m_i * ys_i).sum() / w_sum_i
                    dt_v_i = yt_i - mt_i
                    ds_v_i = ys_i - ms_i
                    cov_i = (w_m_i * dt_v_i * ds_v_i).sum()
                    vt_i = (w_m_i * dt_v_i * dt_v_i).sum()
                    vs_i = (w_m_i * ds_v_i * ds_v_i).sum()
                    has_var_i = ((w_tot_i >= 4.0) & (vt_i > 1.0e-10) & (vs_i > 1.0e-10)).to(torch.float32)
                    r_cur_i = torch.clamp(cov_i / torch.sqrt(torch.clamp(vt_i * vs_i, min=1.0e-20)), -1.0, 1.0)
                    alpha_r_i = torch.where(distill_state.ema_val_corr_valid_gpu < 0.5, has_var_i, 0.05 * has_var_i)
                    distill_state.ema_val_corr_gpu.mul_(1.0 - alpha_r_i).add_(alpha_r_i * r_cur_i)
                    distill_state.ema_val_corr_valid_gpu.copy_(torch.maximum(distill_state.ema_val_corr_valid_gpu, has_var_i))

            return [
                feats_i, conv_gate_i, x_t_i, conv_gate_t_i, fl_i, hit_i, ccd_norm_i, mature_i,
                top_x_i, top_y_i, top_fcg_i, top_valid_i, top_ccd_i, top_gate_i,
                diag_i.flash_tot_sub, diag_i.flash_cg_sub, diag_i.f_cg_sub, diag_i.cold_cloud_km_sub,
            ] + st_res_tensors

        lt_tea_cg_key = (
            "ossp_teacher_lightning",
            get_obj_cuda_graph_uid(distill_state),
            get_obj_cuda_graph_uid(distill_state.net),
            nz, nc, n_t, ny_full, nx_full, tuple(rain_3d.shape),
            use_explicit, _has_ccn_lt, _has_grad_val_lt, _opt_tea_flags,
            round(float(dx_crm), 4), round(float(dt), 6), k_top_trop, dtype,
        )
        tea_cg_out = run_cuda_graph_cached(
            lt_tea_cg_key,
            _tea_cg_in,
            _ossp_teacher_lt_cg_body,
            warmup_calls=0,
            clone_outputs=False,
            suppress_inner_graphs=True,
            pool_tag="ossp_teacher_lt",
        )
        (
            feats_all, conv_gate, x_t, conv_gate_t, fl_t, hit_t, ccd_norm_t, mature_f,
            top_x, top_y, top_fcg, top_valid, top_ccd, top_gate,
            _dt_ft_sub, _dt_fcg_sub, _dt_fc_sub, _dt_ccd_sub,
        ) = tea_cg_out[:18]
        if use_explicit:
            assert explicit_state is not None
            explicit_state.q_chg.copy_(tea_cg_out[18])
            explicit_state.phi_e = tea_cg_out[19]
            explicit_state.e_mag = tea_cg_out[20]
            explicit_state.e_z = tea_cg_out[21]
        diag_t = LightningDiagnostics(
            flash_tot_sub=_dt_ft_sub,
            flash_cg_sub=_dt_fcg_sub,
            f_cg_sub=_dt_fc_sub,
            cold_cloud_km_sub=_dt_ccd_sub,
            flash_tot_cell=fl_t,
            flash_cg_cell=_dt_fcg_sub.reshape(n_t, -1).mean(dim=-1),
            n_dep_lnox_sub=_dt_ft_sub,
            n_dep_lnox_cell=fl_t,
        )

        if strat_mask is not None and int(strat_mask.numel()) == n_t:
            base_mask_f = strat_mask.to(device=dev, dtype=torch.float32)
            all_valid_t = mature_f * base_mask_f
            all_valid_t = torch.where(all_valid_t.sum() > 0.5, all_valid_t, mature_f)
        elif n_base_cohort is not None and 0 < int(n_base_cohort) < n_t:
            base_mask_f = (torch.arange(n_t, device=dev) < int(n_base_cohort)).to(torch.float32)
            all_valid_t = mature_f * base_mask_f
            all_valid_t = torch.where(all_valid_t.sum() > 0.5, all_valid_t, mature_f)
        else:
            all_valid_t = mature_f
        fl_norm_t = torch.clamp(fl_t, min=0.0).to(torch.float32) / LIGHTNING_FLASH_LOG_SCALE
        gate_all_t = conv_gate_t.detach().to(torch.float32)

        _push_all_lightning_dual(distill_state, x_t, hit_t, ccd_norm_t, all_valid_t, fl_norm_t, gate_all_t)
    else:
        if use_explicit:
            z_c_t = z_c_host.index_select(1, t_idx)
            dz_c_t = dz_c_host.index_select(1, t_idx)
            diag_t = step_explicit_bulk_lightning_and_lnox(
                state=explicit_state,
                rho_d=teacher_crm.rho_d,
                theta_m=teacher_crm.theta_m,
                q_v=teacher_crm.q_v,
                q_c=teacher_crm.q_c,
                q_i=teacher_crm.q_i,
                q_p=teacher_crm.q_p,
                w_stag=teacher_crm.w,
                z_c=z_c_t,
                dz_c=dz_c_t,
                area_cell=area_cell.index_select(0, t_idx),
                dx=float(dx_crm),
                dt=float(dt),
                dy=float(dx_crm),
                u_stag=getattr(teacher_crm, "u", None),
                v_stag=getattr(teacher_crm, "v", None),
                q_r_prog=getattr(teacher_crm, "q_r", None),
                q_s_prog=getattr(teacher_crm, "q_s", None),
                q_g_prog=getattr(teacher_crm, "q_g", None),
                n_c_prog=getattr(teacher_crm, "n_c", None),
                n_i_prog=getattr(teacher_crm, "n_i", None),
                n_s_prog=getattr(teacher_crm, "n_s", None),
                n_g_prog=getattr(teacher_crm, "n_g", None),
            )
        else:
            z_c_t = z_c_host.index_select(1, t_idx)
            dz_c_t = dz_c_host.index_select(1, t_idx)
            diag_t = compute_crm_lightning_and_lnox(
                rho_d=teacher_crm.rho_d,
                theta_m=teacher_crm.theta_m,
                q_v=teacher_crm.q_v,
                q_i=teacher_crm.q_i,
                q_p=teacher_crm.q_p,
                w_stag=teacher_crm.w,
                z_c=z_c_t,
                dz_c=dz_c_t,
                area_cell=area_cell.index_select(0, t_idx),
                q_g_prog=getattr(teacher_crm, "q_g", None),
                q_s_prog=getattr(teacher_crm, "q_s", None),
            )

        # 3. Extract 15 universal physical column features across all host cells.
        #    Always train on Host features so train/eval inputs match identically.
        feats_all, conv_gate = extract_lightning_distill_features(
            rho_host, theta_m_host, q_v_host, q_c_host, q_i_host, q_p_host,
            z_c_host, dz_c_host, rain_3d, snow_3d, buoy_sfc,
            k_top_trop=k_top_trop, ccn_cell=ccn_cell,
        )
        x_t = feats_all.index_select(0, t_idx).detach()
        conv_gate_t = conv_gate.index_select(0, t_idx).detach()

        # 4. Zero-sync fixed-shape push of teacher samples into all-sky & top-k active-storm Hurdle buffers
        min_dwell = 2 if use_explicit else 1
        mature_f = (distill_state.slot_dwell_age >= min_dwell).to(torch.float32)
        if strat_mask is not None and int(strat_mask.numel()) == n_t:
            base_mask_f = strat_mask.to(device=dev, dtype=torch.float32)
            all_valid_t = mature_f * base_mask_f
            all_valid_t = torch.where(all_valid_t.sum() > 0.5, all_valid_t, mature_f)
        elif n_base_cohort is not None and 0 < int(n_base_cohort) < n_t:
            base_mask_f = (torch.arange(n_t, device=dev) < int(n_base_cohort)).to(torch.float32)
            all_valid_t = mature_f * base_mask_f
            all_valid_t = torch.where(all_valid_t.sum() > 0.5, all_valid_t, mature_f)
        else:
            all_valid_t = mature_f
        fl_t = diag_t.flash_tot_cell.detach()
        cg_t = diag_t.flash_cg_cell.detach()
        ccd_t = diag_t.cold_cloud_km_sub.reshape(n_t, -1).amax(dim=-1).detach()
        hit_t = (fl_t > 1.0e-14).to(torch.float32)
        fl_norm_t = torch.clamp(fl_t, min=0.0).to(torch.float32) / LIGHTNING_FLASH_LOG_SCALE
        gate_all_t = conv_gate_t.to(torch.float32)
        ccd_norm_t = torch.clamp(ccd_t / 15.0, 0.0, 1.0)

        _push_all_lightning_dual(distill_state, x_t, hit_t, ccd_norm_t, all_valid_t, fl_norm_t, gate_all_t)

        # Fixed-shape UNBIASED active-storm extraction (zero `.item()` / `nonzero()` CPU-GPU sync!):
        # rank active flashing teacher cells by a uniform random key in [1, 2) rather than by `fl_t`,
        # eliminating upper-tail `topk` selection bias at high resolution (e.g. AG6 n_t=640 where 100+
        # cells flash per step and `topk(fl_t, 16)` would train only on the top-2% extreme supercells!).
        is_act = (fl_t > 1.0e-14) & (all_valid_t > 0.5)
        k_top = min(max(32, n_t // 4), n_t)
        rand_key = torch.where(is_act, torch.rand_like(fl_t) + 1.0, torch.zeros_like(fl_t))
        top_key, top_idx = torch.topk(rand_key, k=k_top, dim=0)
        top_valid = (top_key > 0.5).to(torch.float32)
        top_fl = fl_t[top_idx]
        top_x = x_t[top_idx]
        top_y = torch.log1p(torch.clamp(top_fl, min=0.0) / LIGHTNING_FLASH_LOG_SCALE)
        top_fcg = torch.clamp(cg_t[top_idx] / torch.clamp(top_fl, min=1.0e-18), 0.0, 1.0)
        top_ccd = ccd_norm_t[top_idx]
        top_gate = gate_all_t[top_idx]

    if distill_state.act_ccd is None:
        distill_state.act_ccd = torch.zeros_like(distill_state.act_y)
    if distill_state.act_gate is None:
        distill_state.act_gate = torch.ones_like(distill_state.act_y)
    _ring_push_masked_active(distill_state, top_x, top_y, top_fcg, top_valid, top_ccd, top_gate)

    nc_global = int(area_cell.numel())
    distill_state.teacher_frac_last = float(n_t) / float(max(nc_global, 1))
    if distill_state.ema_loss_gpu is None or distill_state.ema_loss_valid_gpu is None:
        distill_state.ema_loss_gpu = torch.zeros((), device=dev, dtype=torch.float32)
        distill_state.ema_loss_valid_gpu = torch.zeros((), device=dev, dtype=torch.float32)
    if distill_state.ema_val_corr_gpu is None or distill_state.ema_val_corr_valid_gpu is None:
        distill_state.ema_val_corr_gpu = torch.zeros((), device=dev, dtype=torch.float32)
        distill_state.ema_val_corr_valid_gpu = torch.zeros((), device=dev, dtype=torch.float32)

    # Pre-update shadow validation correlation (teacher vs. current student on mature teacher cells;
    # pure float32, zero mid-step CPU-GPU sync, safe on both NVIDIA CUDA and Apple Silicon MPS).
    if (not _can_cg_teacher_lt) and distill_state.grad_updates >= 1:
        with torch.no_grad():
            distill_state.net.eval()
            stu_val_t, _, _ = distill_state.net.predict_flash_components(x_t, phys_gate=conv_gate_t)
            yt = torch.log1p(torch.clamp(fl_t, min=0.0) / LIGHTNING_FLASH_LOG_SCALE).to(torch.float32)
            ys = torch.log1p(torch.clamp(stu_val_t, min=0.0) / LIGHTNING_FLASH_LOG_SCALE).to(torch.float32)
            w_m = mature_f.to(torch.float32)
            w_tot = w_m.sum()
            w_sum = torch.clamp(w_tot, min=1.0)
            mt = (w_m * yt).sum() / w_sum
            ms = (w_m * ys).sum() / w_sum
            dt_v = yt - mt
            ds_v = ys - ms
            cov = (w_m * dt_v * ds_v).sum()
            vt = (w_m * dt_v * dt_v).sum()
            vs = (w_m * ds_v * ds_v).sum()
            has_var = ((w_tot >= 4.0) & (vt > 1.0e-10) & (vs > 1.0e-10)).to(torch.float32)
            r_cur = torch.clamp(cov / torch.sqrt(torch.clamp(vt * vs, min=1.0e-20)), -1.0, 1.0)
            alpha_r = torch.where(distill_state.ema_val_corr_valid_gpu < 0.5, has_var, 0.05 * has_var)
            distill_state.ema_val_corr_gpu.mul_(1.0 - alpha_r).add_(alpha_r * r_cur)
            distill_state.ema_val_corr_valid_gpu.copy_(torch.maximum(distill_state.ema_val_corr_valid_gpu, has_var))

    # 5. Online Hurdle MLP training with dual-zone replay, restart refill guard, & adaptive OOD LR
    _min_all_lt = 1024 if (distill_state.steps_seen >= 60 and int(distill_state.all_x.shape[0]) >= 2048) else 32
    if distill_state.all_size >= _min_all_lt:
        from aoba.crm_self_distill import _set_optimizer_lr, _update_ema_weights
        from aoba.runtime import run_cuda_graph_train_step

        use_cg_lt = can_use_cuda_graph(dev)
        _ood_lt = distill_state.grad_updates >= 60 and (distill_state.ema_val_corr < 0.55 or distill_state.ema_loss > 1.2)
        if distill_state.steps_seen < 240 and distill_state.all_size < 4096:
            n_lt_grad = 2
        elif distill_state.steps_seen < 1800 or _ood_lt:
            n_lt_grad = 1
        else:
            n_lt_grad = 1 if (distill_state.steps_seen % 4 == 0) else 0
        if n_lt_grad > 0:
            if distill_state.steps_seen < 240 or (distill_state.grad_updates >= 60 and (distill_state.ema_val_corr < 0.45 or distill_state.ema_loss > 1.2)):
                _tgt_lr_lt = distill_state.base_lr
            elif distill_state.steps_seen < 1800 or (distill_state.grad_updates >= 60 and distill_state.ema_val_corr < 0.65):
                _tgt_lr_lt = 0.5 * distill_state.base_lr
            else:
                _tgt_lr_lt = 0.2 * distill_state.base_lr
            distill_state._last_lr = _set_optimizer_lr(distill_state.opt, _tgt_lr_lt, distill_state._last_lr)
            b_all = 256 if use_cg_lt else min(256, distill_state.all_size)
            b_act = min(128, max(int(distill_state.act_x.shape[0]), 1))

            def _one_lt_grad_step(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                return _lt_loss_and_step(distill_state, inp)

            with torch.enable_grad():
                distill_state.net.train()
                for _ in range(n_lt_grad):
                    idx_a = _sample_all_lightning_indices(distill_state, b_all, dev)
                    step_in = [
                        distill_state.all_x.index_select(0, idx_a),
                        distill_state.all_hit.index_select(0, idx_a),
                        distill_state.all_ccd.index_select(0, idx_a),
                        distill_state.all_valid.index_select(0, idx_a),
                        distill_state.all_fl.index_select(0, idx_a),
                        distill_state.all_gate.index_select(0, idx_a),
                    ]
                    idx_p, wp_p = _sample_active_lightning_indices(distill_state, b_act, dev)
                    assert distill_state.act_ccd is not None
                    assert distill_state.act_gate is not None
                    step_in.extend([
                        distill_state.act_x.index_select(0, idx_p),
                        distill_state.act_y.index_select(0, idx_p),
                        distill_state.act_fcg.index_select(0, idx_p),
                        wp_p,
                        distill_state.act_ccd.index_select(0, idx_p),
                        distill_state.act_gate.index_select(0, idx_p),
                    ])
                    if use_cg_lt:
                        g_key = ("lt_ml_train", get_obj_cuda_graph_uid(distill_state.net), b_all, b_act)
                        loss_out = run_cuda_graph_train_step(
                            g_key, step_in, _one_lt_grad_step, warmup_calls=0, optimizer=distill_state.opt,
                        )
                    else:
                        loss_out = _one_lt_grad_step(step_in)
                    distill_state.grad_updates += 1
                    loss_val = loss_out[0].detach().to(torch.float32)
                    is_fin = torch.isfinite(loss_val).to(torch.float32)
                    loss_safe = torch.where(is_fin > 0.5, loss_val, torch.zeros_like(loss_val))
                    alpha_l = torch.where(distill_state.ema_loss_valid_gpu < 0.5, is_fin, 0.05 * is_fin)
                    distill_state.ema_loss_gpu.mul_(1.0 - alpha_l).add_(alpha_l * loss_safe)
                    distill_state.ema_loss_valid_gpu.copy_(torch.maximum(distill_state.ema_loss_valid_gpu, is_fin))
                    if distill_state.ema_net is not None:
                        _ema_d_lt = 0.0 if distill_state.steps_seen < 60 else (0.94 if (distill_state.grad_updates < 1500 or distill_state.ema_val_corr < 0.55) else float(distill_state.ema_decay))
                        _update_ema_weights(distill_state.ema_net, distill_state.net, _ema_d_lt)
                    if distill_state.grad_updates % 16 == 0:
                        distill_state.sync_cpu_metrics()

    # 6. Predict student cells via Hurdle MLP (with physical zero-cloud gate & subgrid precip weighting)
    if int(s_idx.numel()) > 0:
        with torch.no_grad():
            infer_net = distill_state.ema_net if (distill_state.ema_net is not None and distill_state.steps_seen >= 60) else distill_state.net
            infer_net.eval()
            use_contig_lt = bool(has_pool) or (n_t * 4 < nc)
            is_dist_lt = (
                hasattr(torch, "distributed")
                and torch.distributed.is_available()
                and torch.distributed.is_initialized()
            )
            if (
                can_use_cuda_graph(dev)
                and has_pool
                and use_contig_lt
                and (not is_dist_lt)
            ):
                has_seen_storm_t = _has_seen_storm(distill_state, dtype)
                is_post_wup = distill_state.grad_updates >= 20
                warmup_alpha_val = (
                    min(max(float(distill_state.grad_updates - 19) / 40.0, 0.0), 1.0)
                    if is_post_wup
                    else 0.0
                )
                _wa_buf = getattr(distill_state, "_warmup_alpha_buf", None)
                if (
                    not isinstance(_wa_buf, torch.Tensor)
                    or _wa_buf.device != dev
                    or _wa_buf.dtype != dtype
                ):
                    _wa_buf = torch.tensor(warmup_alpha_val, device=dev, dtype=dtype)
                    distill_state._warmup_alpha_buf = _wa_buf  # type: ignore[attr-defined]
                    distill_state._warmup_alpha_val = warmup_alpha_val  # type: ignore[attr-defined]
                elif getattr(distill_state, "_warmup_alpha_val", None) != warmup_alpha_val:
                    _wa_buf.fill_(warmup_alpha_val)
                    distill_state._warmup_alpha_val = warmup_alpha_val  # type: ignore[attr-defined]
                warmup_alpha_t = _wa_buf
                area_w = area_cell.to(device=dev, dtype=dtype)

                def _ossp_stu_lt_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                    feats_i, gate_i, rain_i, snow_i, area_w_i, storm_i, warmup_a_i = inp
                    raw_flash_comp, f_cg_s, ccd_s = infer_net.predict_flash_components(
                        feats_i, phys_gate=gate_i
                    )
                    prec_s = torch.clamp(rain_i + snow_i, min=0.0)
                    raw_flash_s = storm_i * raw_flash_comp
                    flash_cell_s = raw_flash_s * warmup_a_i
                    cg_cell_s = flash_cell_s * f_cg_s

                    if prec_s.shape[-2] != ny_out or prec_s.shape[-1] != nx_out:
                        prec_s = F.interpolate(
                            prec_s.unsqueeze(1), size=(ny_out, nx_out), mode="nearest"
                        ).squeeze(1)
                    prec_mean = prec_s.mean(dim=(-2, -1), keepdim=True)
                    rel_w = torch.where(
                        prec_mean > 1.0e-10,
                        prec_s / torch.clamp(prec_mean, min=1.0e-10),
                        torch.ones_like(prec_s),
                    )
                    rel_w = rel_w / torch.clamp(rel_w.mean(dim=(-2, -1), keepdim=True), min=1.0e-6)

                    ft_sub = flash_cell_s.view(-1, 1, 1) * rel_w
                    fcg_sub = cg_cell_s.view(-1, 1, 1) * rel_w
                    fc_sub = f_cg_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous()
                    ck_sub = ccd_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous()

                    ft_cell = ft_sub.reshape(nc, -1).mean(dim=-1)
                    fc_cell = fcg_sub.reshape(nc, -1).mean(dim=-1)
                    lnox_local_sub = LNOX_KG_N_PER_FLASH * ft_sub
                    lnox_cell = lnox_local_sub.reshape(nc, -1).mean(dim=-1)
                    area_sum = torch.clamp(area_w_i.sum(), min=1.0)
                    lnox_global_mean = (lnox_cell * area_w_i).sum() / area_sum
                    ndep_sub = (
                        LNOX_LOCAL_DEP_FRAC * lnox_local_sub + (1.0 - LNOX_LOCAL_DEP_FRAC) * lnox_global_mean
                    )
                    ndep_cell = ndep_sub.reshape(nc, -1).mean(dim=-1)
                    return [ft_sub, fcg_sub, fc_sub, ck_sub, ft_cell, fc_cell, ndep_sub, ndep_cell]

                lt_cg_key = (
                    "ossp_student_lightning",
                    get_obj_cuda_graph_uid(infer_net),
                    get_obj_cuda_graph_uid(distill_state),
                    nc,
                    ny_out,
                    nx_out,
                    tuple(rain_3d.shape),
                    dtype,
                )
                lt_cg_out = run_cuda_graph_cached(
                    lt_cg_key,
                    [feats_all, conv_gate, rain_3d, snow_3d, area_w, has_seen_storm_t, warmup_alpha_t],
                    _ossp_stu_lt_cg_body,
                    warmup_calls=0,
                    clone_outputs=False,
                    pool_tag="ossp_student_lt",
                )
                distill_state.steps_seen += 1
                return (
                    LightningDiagnostics(
                        flash_tot_sub=lt_cg_out[0],
                        flash_cg_sub=lt_cg_out[1],
                        f_cg_sub=lt_cg_out[2],
                        cold_cloud_km_sub=lt_cg_out[3],
                        flash_tot_cell=lt_cg_out[4],
                        flash_cg_cell=lt_cg_out[5],
                        n_dep_lnox_sub=lt_cg_out[6],
                        n_dep_lnox_cell=lt_cg_out[7],
                    ),
                    explicit_state,
                )

            if use_contig_lt:
                raw_flash_comp, f_cg_s, ccd_s = infer_net.predict_flash_components(
                    feats_all, phys_gate=conv_gate
                )
                prec_s = torch.clamp(rain_3d + snow_3d, min=0.0)
            else:
                raw_flash_comp, f_cg_s, ccd_s = infer_net.predict_flash_components(
                    feats_all[s_idx], phys_gate=conv_gate[s_idx]
                )
                prec_s = torch.clamp(rain_3d[s_idx] + snow_3d[s_idx], min=0.0)
            warmup_alpha = min(max(float(distill_state.grad_updates - 19) / 40.0, 0.0), 1.0)
            if distill_state.grad_updates >= 20:
                has_seen_storm = _has_seen_storm(distill_state, dtype)
                raw_flash_s = has_seen_storm * raw_flash_comp
                flash_cell_s = raw_flash_s * warmup_alpha
            else:
                flash_cell_s = torch.zeros_like(raw_flash_comp)
            cg_cell_s = flash_cell_s * f_cg_s

            # Map cell-mean student lightning onto (ny_out, nx_out) preserving exact cell mean
            if prec_s.shape[-2] != ny_out or prec_s.shape[-1] != nx_out:
                prec_s = F.interpolate(
                    prec_s.unsqueeze(1), size=(ny_out, nx_out), mode="nearest"
                ).squeeze(1)
            prec_mean = prec_s.mean(dim=(-2, -1), keepdim=True)
            rel_w = torch.where(
                prec_mean > 1.0e-10,
                prec_s / torch.clamp(prec_mean, min=1.0e-10),
                torch.ones_like(prec_s),
            )
            rel_w = rel_w / torch.clamp(rel_w.mean(dim=(-2, -1), keepdim=True), min=1.0e-6)

            if use_contig_lt:
                flash_tot_sub = flash_cell_s.view(-1, 1, 1) * rel_w
                flash_cg_sub = cg_cell_s.view(-1, 1, 1) * rel_w
                f_cg_sub = f_cg_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous()
                ccd_km_sub = ccd_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous()
            else:
                flash_tot_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
                flash_cg_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
                f_cg_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
                ccd_km_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
                flash_tot_sub.index_copy_(0, s_idx, flash_cell_s.view(-1, 1, 1) * rel_w)
                flash_cg_sub.index_copy_(0, s_idx, cg_cell_s.view(-1, 1, 1) * rel_w)
                f_cg_sub.index_copy_(0, s_idx, f_cg_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous())
                ccd_km_sub.index_copy_(0, s_idx, ccd_s.view(-1, 1, 1).expand(-1, ny_out, nx_out).contiguous())
    else:
        flash_tot_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
        flash_cg_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
        f_cg_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)
        ccd_km_sub = torch.zeros((nc, ny_out, nx_out), device=dev, dtype=dtype)

    # 7. Insert exact 2 km teacher CRM fields onto t_idx only when NOT in shadow-coupled pool mode
    #    (in detached-dwell pool mode, student predictions cover all host cells seamlessly without 1-cell dots)
    if not has_pool or distill_state.grad_updates < 20:
        from aoba.crm_self_distill import resample_tile_2d

        def _map_teacher_3d(arr: torch.Tensor) -> torch.Tensor:
            if arr.shape[-2] == ny_out and arr.shape[-1] == nx_out:
                return arr
            return resample_tile_2d(arr, ny_out, nx_out)

        flash_tot_sub.index_copy_(0, t_idx, _map_teacher_3d(diag_t.flash_tot_sub))
        flash_cg_sub.index_copy_(0, t_idx, _map_teacher_3d(diag_t.flash_cg_sub))
        f_cg_sub.index_copy_(0, t_idx, _map_teacher_3d(diag_t.f_cg_sub))
        ccd_km_sub.index_copy_(0, t_idx, _map_teacher_3d(diag_t.cold_cloud_km_sub))

    distill_state.steps_seen += 1

    # 8. Exact global mass-conserving Schumann & Huntrieser (2007) LNOx deposition
    flash_tot_cell = flash_tot_sub.reshape(nc, -1).mean(dim=-1)
    flash_cg_cell = flash_cg_sub.reshape(nc, -1).mean(dim=-1)
    lnox_local_sub = LNOX_KG_N_PER_FLASH * flash_tot_sub
    lnox_cell = lnox_local_sub.reshape(nc, -1).mean(dim=-1)
    area_w = area_cell.to(device=dev, dtype=dtype)
    area_sum = torch.clamp(global_sum(area_w.sum()), min=1.0)
    lnox_global_mean = global_sum((lnox_cell * area_w).sum()) / area_sum

    n_dep_lnox_sub = (
        LNOX_LOCAL_DEP_FRAC * lnox_local_sub + (1.0 - LNOX_LOCAL_DEP_FRAC) * lnox_global_mean
    )
    n_dep_lnox_cell = n_dep_lnox_sub.reshape(nc, -1).mean(dim=-1)

    return (
        LightningDiagnostics(
            flash_tot_sub=flash_tot_sub,
            flash_cg_sub=flash_cg_sub,
            f_cg_sub=f_cg_sub,
            cold_cloud_km_sub=ccd_km_sub,
            flash_tot_cell=flash_tot_cell,
            flash_cg_cell=flash_cg_cell,
            n_dep_lnox_sub=n_dep_lnox_sub,
            n_dep_lnox_cell=n_dep_lnox_cell,
        ),
        explicit_state,
    )
