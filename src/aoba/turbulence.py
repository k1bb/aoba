"""Surface-layer Roughness Sublayer (RSL) similarity, MYNN Level 2.5 PBL, and 3D SGS turbulence.

Every parameterization cites its exact source equations:
1. Vegetation & Ocean Aerodynamic Roughness:
   - Raupach (1994, Boundary-Layer Meteorol., 71, 211-216, Eqs. 8 & 10-11):
     Zero-plane displacement `d(h_c, LAI)` and roughness length `z_0m(h_c, LAI)`.
   - Fairall et al. (2003, J. Climate, 16, 571-591, Eq. 28) &
     Edson et al. (2013, J. Phys. Oceanogr., 43, 1589-1610):
     COARE 3.5 wind-dependent Charnock momentum roughness `z_0m` and roughness-Reynolds-number
     scalar roughness lengths `z_0h, z_0q` over ocean.
2. Monin-Obukhov Similarity + Analytical Roughness Sublayer (RSL) Bulk Transfer:
   - Harman & Finnigan (2007, Boundary-Layer Meteorol., 123, 339-363).
   - De Ridder (2010, Boundary-Layer Meteorol., 134, 257-267, Eqs. 5-22):
     Closed-form exponential-integral RSL correction `psi_star_M,H(zeta, z / z_*)`.
   - Bonan et al. (2018, Geosci. Model Dev., 11, 1467-1496) & Lee et al. (2020, GMD, 13, 521-536):
     Stability bounds and regional/global LSM coupling.
3. Mellor-Yamada-Nakanishi-Niino (MYNN) Level 2.5 Boundary-Layer Closure:
   - Nakanishi & Niino (2009, J. Meteorol. Soc. Japan, 87, 895-912) &
     SCALE-RM (Nishizawa et al., 2025, Sec. 8.2.1 Eqs. 8.96-8.176):
     Prognostic doubled TKE `q^2 = 2 * e`, Gaussian subgrid condensation (`Q_1, R, Q_l,
     beta_theta, beta_q`), three-scale master length `L` (`L_S, L_T, L_B`), Level-2/2.5
     stability functions `S_M, S_H`, and unconditionally stable implicit batched Thomas diffusion.
4. Anisotropic 3D Smagorinsky-Lilly Subgrid-Scale (SGS) Closure:
   - Lilly (1962), Scotti, Meneveau, & Lilly (1993), &
     SCALE-RM (Nishizawa et al., 2025, Sec. 8.1.2 Eqs. 8.25-8.40):
     Richardson-dependent eddy viscosity `nu_SGS` and scalar diffusivity `D_SGS` with
     grid-aspect-ratio filter length correction `f(a)`.

AOBA Formulation Reference: Sec. 6.1-6.4, Eqs. (6.1)-(6.11) (Raupach/Ocean Roughness, De Ridder RSL, MYNN 2.5 & 3D SGS).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import torch

from aoba import constants as C
from aoba.kernels import (
    can_use_crm_metal,
    can_use_elem_metal,
    dispatch_conv_cmt_metal,
    dispatch_crm_mynn_metal,
    dispatch_surface_transfer_metal,
    solve_tridiagonal_batched,
)
from aoba.thermodynamics import diagnose_pressure_temperature, qsat_mixed, saturation_adjustment

# ---------------------------------------------------------------------------
# 1. MYNN Level 2.5 Closure Constants (Nakanishi & Niino, 2009; SCALE-RM Eqs. 8.150-8.162)
# ---------------------------------------------------------------------------
MYNN_B1: float = 24.0
MYNN_B2: float = 15.0
MYNN_C2: float = 0.75
MYNN_C3: float = 0.352
MYNN_C5: float = 0.20
MYNN_GAMMA1: float = 0.235
MYNN_PR_N: float = 0.74

MYNN_A1: float = MYNN_B1 * (1.0 - 3.0 * MYNN_GAMMA1) / 6.0
MYNN_A2: float = 1.0 / (3.0 * MYNN_GAMMA1 * (MYNN_B1 ** (1.0 / 3.0)) * MYNN_PR_N)
MYNN_C1: float = MYNN_GAMMA1 - 1.0 / (3.0 * MYNN_A1 * (MYNN_B1 ** (1.0 / 3.0)))
MYNN_GAMMA2: float = (2.0 * MYNN_A1 * (3.0 - 2.0 * MYNN_C2) + MYNN_B2 * (1.0 - MYNN_C3)) / MYNN_B1
MYNN_F1: float = (
    MYNN_B1 * (MYNN_GAMMA1 - MYNN_C1)
    + 2.0 * MYNN_A1 * (3.0 - 2.0 * MYNN_C2)
    + 3.0 * MYNN_A2 * (1.0 - MYNN_C2) * (1.0 - MYNN_C5)
)
MYNN_F2: float = MYNN_B1 * (MYNN_GAMMA1 + MYNN_GAMMA2) - 3.0 * MYNN_A1 * (1.0 - MYNN_C2)
MYNN_RF1: float = MYNN_B1 * (MYNN_GAMMA1 - MYNN_C1) / MYNN_F1
MYNN_RF2: float = MYNN_B1 * MYNN_GAMMA1 / MYNN_F2
MYNN_RFC: float = MYNN_GAMMA1 / (MYNN_GAMMA1 + MYNN_GAMMA2)

TKE_MIN: float = 1.0e-4  # Minimum prognostic TKE e_min [m^2 s^-2] (q^2_min = 2e-4)

_MYNN_METAL_CONSTS: list[float] = [
    C.P_REF, C.R_D, C.CP_D, C.CP_V, C.GAMMA_D, C.KAPPA_D,
    C.RV_OVER_RD, C.EPS_WATER, C.ZVIR, C.GRAVITY, C.VON_KARMAN,
    C.L_V0, C.L_S0, C.E_TRIPLE, C.T_FREEZE, C.T_ICE_ALL, C.T_LIQ_ALL,
    TKE_MIN, MYNN_B1, MYNN_B2, MYNN_C1, MYNN_C2, MYNN_C3, MYNN_C5,
    MYNN_A1, MYNN_A2, MYNN_GAMMA1, MYNN_GAMMA2,
    MYNN_F1, MYNN_F2, MYNN_RF1, MYNN_RF2, MYNN_RFC,
]


def recompute_derived_constants() -> None:
    """Refresh derived MYNN closure ratios and Metal constant buffer."""
    global MYNN_A1, MYNN_A2, MYNN_C1, MYNN_GAMMA2, MYNN_F1, MYNN_F2, MYNN_RF1, MYNN_RF2, MYNN_RFC
    MYNN_A1 = MYNN_B1 * (1.0 - 3.0 * MYNN_GAMMA1) / 6.0
    MYNN_A2 = 1.0 / (3.0 * MYNN_GAMMA1 * (MYNN_B1 ** (1.0 / 3.0)) * MYNN_PR_N)
    MYNN_C1 = MYNN_GAMMA1 - 1.0 / (3.0 * MYNN_A1 * (MYNN_B1 ** (1.0 / 3.0)))
    MYNN_GAMMA2 = (2.0 * MYNN_A1 * (3.0 - 2.0 * MYNN_C2) + MYNN_B2 * (1.0 - MYNN_C3)) / MYNN_B1
    MYNN_F1 = (
        MYNN_B1 * (MYNN_GAMMA1 - MYNN_C1)
        + 2.0 * MYNN_A1 * (3.0 - 2.0 * MYNN_C2)
        + 3.0 * MYNN_A2 * (1.0 - MYNN_C2) * (1.0 - MYNN_C5)
    )
    MYNN_F2 = MYNN_B1 * (MYNN_GAMMA1 + MYNN_GAMMA2) - 3.0 * MYNN_A1 * (1.0 - MYNN_C2)
    MYNN_RF1 = MYNN_B1 * (MYNN_GAMMA1 - MYNN_C1) / MYNN_F1
    MYNN_RF2 = MYNN_B1 * MYNN_GAMMA1 / MYNN_F2
    MYNN_RFC = MYNN_GAMMA1 / (MYNN_GAMMA1 + MYNN_GAMMA2)
    _MYNN_METAL_CONSTS[:] = [
        C.P_REF, C.R_D, C.CP_D, C.CP_V, C.GAMMA_D, C.KAPPA_D,
        C.RV_OVER_RD, C.EPS_WATER, C.ZVIR, C.GRAVITY, C.VON_KARMAN,
        C.L_V0, C.L_S0, C.E_TRIPLE, C.T_FREEZE, C.T_ICE_ALL, C.T_LIQ_ALL,
        TKE_MIN, MYNN_B1, MYNN_B2, MYNN_C1, MYNN_C2, MYNN_C3, MYNN_C5,
        MYNN_A1, MYNN_A2, MYNN_GAMMA1, MYNN_GAMMA2,
        MYNN_F1, MYNN_F2, MYNN_RF1, MYNN_RF2, MYNN_RFC,
    ]

# De Ridder (2010, Eq. 22) analytical RSL parameters
RSL_MU_M: float = 2.59
RSL_MU_H: float = 0.95
RSL_NU: float = 0.50
RSL_LAMBDA: float = 1.50

# Kinematic viscosity of air [m^2 s^-1] (Miller et al., 1992; SCALE-RM Eq. 8.360)
KINEMATIC_VISC_AIR: float = 1.5e-5


# ---------------------------------------------------------------------------
# 2. Canopy & Ocean Roughness Lengths
# ---------------------------------------------------------------------------
def canopy_roughness_raupach(
    h_canopy: torch.Tensor,
    lai: torch.Tensor,
    z0_soil: float = 0.01,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute zero-plane displacement `d`, momentum roughness `z_0m`, and scalar `z_0h`.

    Modified Raupach (1994, Boundary-Layer Meteorol., 71, 211-216, Eqs. 8, 10, 11):
        1 - d / h = (1 - exp(-sqrt(3.75 * LAI))) / sqrt(3.75 * LAI)
        u_* / U_h = min(sqrt(0.003 + 0.075 * LAI), 0.24)
        z_0m / h = (1 - d / h) * exp(-kappa * U_h / u_*)
    Smoothly blends to bare-ground `z0_soil` as `h_canopy -> 0` or `LAI -> 0`.
    """
    hc = torch.clamp(h_canopy, min=0.0)
    lai_pos = torch.clamp(lai, min=1.0e-4)

    x = torch.sqrt(3.75 * lai_pos)
    one_minus_d_over_h = (1.0 - torch.exp(-x)) / x
    d_disp = hc * (1.0 - one_minus_d_over_h)

    ustar_over_uh = torch.clamp(torch.sqrt(0.003 + 0.075 * lai_pos), max=0.24)
    z0m_veg = hc * one_minus_d_over_h * torch.exp(-C.VON_KARMAN / ustar_over_uh)
    z0m = torch.maximum(z0m_veg, torch.full_like(hc, z0_soil))
    # Scalar roughness length (Garratt, 1992; De Ridder, 2010): ln(z_0m / z_0h) ≈ 2.0 -> z_0h = z_0m / e^2
    z0h = 0.135335 * z0m
    return d_disp, z0m, z0h


def ocean_roughness_miller(
    u_star: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute COARE 3.5 sea-surface roughness lengths `z_0m, z_0h, z_0q` [m].

    References: Fairall et al. (2003, J. Climate, 16, 571-591, Eq. 28) &
    Edson et al. (2013, J. Phys. Oceanogr., 43, 1589-1610; AOBA Formulation Eq. 6.3):
        alpha_Ch = clamp(0.011 + 0.038 * max(u_* - 0.20, 0), 0.011, 0.028)
        z_0m     = 0.11 * nu / u_* + alpha_Ch * u_*^2 / g
        R_r      = u_* * z_0m / nu
        z_0h     = z_0q = clamp(min(1.1e-4, 5.5e-5 * R_r^-0.60), 1e-7, 1.1e-4).
    """
    us = torch.clamp(u_star, min=0.02)
    alpha_ch = torch.clamp(0.011 + 0.038 * torch.clamp(us - 0.20, min=0.0), 0.011, 0.028)
    z0m = torch.clamp(0.11 * KINEMATIC_VISC_AIR / us + alpha_ch * (us * us) / C.GRAVITY, 1.0e-6, 0.05)
    r_r = torch.clamp(us * z0m / KINEMATIC_VISC_AIR, min=1.0e-3)
    z0s = torch.clamp(
        torch.minimum(torch.full_like(r_r, 1.1e-4), 5.5e-5 * torch.pow(r_r, -0.60)),
        1.0e-7,
        1.1e-4,
    )
    return z0m, z0s, z0s


# ---------------------------------------------------------------------------
# 3. Monin-Obukhov + Analytical Roughness Sublayer (RSL) Similarity
# ---------------------------------------------------------------------------
def _dyer_phi_m(zeta: torch.Tensor) -> torch.Tensor:
    """Dyer (1974) gradient stability function Phi_M(zeta) (De Ridder, 2010, Eqs. 16-17)."""
    z_unst = torch.clamp(zeta, max=0.0)
    z_stab = torch.clamp(zeta, min=0.0, max=2.0)
    return torch.where(zeta < 0.0, torch.pow(1.0 - 16.0 * z_unst, -0.25), 1.0 + 5.0 * z_stab)


def _dyer_phi_h(zeta: torch.Tensor) -> torch.Tensor:
    """Dyer (1974) gradient stability function Phi_H(zeta) (De Ridder, 2010, Eqs. 16-17)."""
    z_unst = torch.clamp(zeta, max=0.0)
    z_stab = torch.clamp(zeta, min=0.0, max=2.0)
    return torch.where(zeta < 0.0, torch.pow(1.0 - 16.0 * z_unst, -0.50), 1.0 + 5.0 * z_stab)


def _paulson_psi_m(zeta: torch.Tensor) -> torch.Tensor:
    """Paulson (1970) integrated stability function Psi_M(zeta) (De Ridder, 2010, Eqs. 18 & 20)."""
    z_unst = torch.clamp(zeta, max=0.0)
    z_stab = torch.clamp(zeta, min=0.0, max=2.0)
    x = torch.pow(1.0 - 16.0 * z_unst, 0.25)
    psi_unst = (
        2.0 * torch.log(0.5 * (1.0 + x))
        + torch.log(0.5 * (1.0 + x * x))
        - 2.0 * torch.atan(x)
        + 0.5 * math.pi
    )
    return torch.where(zeta < 0.0, psi_unst, -5.0 * z_stab)


def _paulson_psi_h(zeta: torch.Tensor) -> torch.Tensor:
    """Paulson (1970) integrated stability function Psi_H(zeta) (De Ridder, 2010, Eqs. 19-20)."""
    z_unst = torch.clamp(zeta, max=0.0)
    z_stab = torch.clamp(zeta, min=0.0, max=2.0)
    x2 = torch.pow(1.0 - 16.0 * z_unst, 0.50)
    psi_unst = 2.0 * torch.log(0.5 * (1.0 + x2))
    return torch.where(zeta < 0.0, psi_unst, -5.0 * z_stab)


def _rsl_psi_star(
    zeta: torch.Tensor,
    chi: torch.Tensor,
    mu_i: float,
    is_momentum: bool,
) -> torch.Tensor:
    """Closed-form Roughness Sublayer integral `psi_i^*(zeta, chi)` of De Ridder (2010, Eq. 22):

        psi_i^*(zeta, chi) = Phi_i((1 + nu / (mu_i * chi)) * zeta)
                             * (1 / lambda) * ln(1 + lambda / (mu_i * chi)) * exp(-mu_i * chi).
    """
    mux = torch.clamp(mu_i * chi, min=0.05)
    zeta_eff = (1.0 + RSL_NU / mux) * zeta
    phi_val = _dyer_phi_m(zeta_eff) if is_momentum else _dyer_phi_h(zeta_eff)
    e1_approx = (1.0 / RSL_LAMBDA) * torch.log1p(RSL_LAMBDA / mux) * torch.exp(-torch.clamp(mux, max=40.0))
    return phi_val * e1_approx


@dataclass
class SurfaceTransferState:
    """Bulk surface transfer coefficients and scaling parameters."""

    c_m: torch.Tensor       # Momentum bulk transfer coefficient C_M [-]
    c_h: torch.Tensor       # Sensible-heat bulk transfer coefficient C_H [-]
    c_q: torch.Tensor       # Moisture bulk transfer coefficient C_Q [-]
    u_star: torch.Tensor    # Friction velocity u_* [m s^-1]
    zeta: torch.Tensor      # Monin-Obukhov stability z_ref / L_M [-]
    wind_eff: torch.Tensor  # Gustiness-floored effective wind speed U_eff [m s^-1]


def compute_surface_transfer(
    u_1: torch.Tensor,
    v_1: torch.Tensor,
    theta_v1: torch.Tensor,
    theta_vsfc: torch.Tensor,
    z_ref: torch.Tensor,
    z0m: torch.Tensor,
    z0h: torch.Tensor,
    z0q: torch.Tensor,
    rsl_depth: torch.Tensor | None = None,
    n_iter: int = 4,
) -> SurfaceTransferState:
    """Compute Monin-Obukhov + RSL bulk transfer coefficients `C_M, C_H, C_Q`.

    Parameters
    ----------
    u_1, v_1 : torch.Tensor
        Lowest full-level wind components [m s^-1].
    theta_v1, theta_vsfc : torch.Tensor
        Lowest full-level and surface virtual potential temperatures [K].
    z_ref : torch.Tensor
        Reference height above `z_datum = z_topo + d` (typically `tilde_z_1 = 30 m`) [m].
    z0m, z0h, z0q : torch.Tensor
        Roughness lengths for momentum, heat, and moisture [m].
    rsl_depth : torch.Tensor | None
        Roughness sublayer depth above `d`, `z_* = max(2 * h_c - d, 0)` (De Ridder, 2010, Sec. 3).
        When `None` or `<= 0` (ocean / bare soil / snow), RSL correction vanishes smoothly.

    References
    ----------
    - De Ridder (2010, Boundary-Layer Meteorol., 134, Eqs. 6-7 & 22).
    - Bonan et al. (2018, Geosci. Model Dev., 11, Sec. 2.2) & Lee et al. (2020, GMD, 13, Eqs. 6-11).
    """
    if (
        can_use_elem_metal(u_1)
        and u_1.shape == theta_v1.shape == theta_vsfc.shape == z_ref.shape == z0m.shape == z0h.shape == z0q.shape
        and (rsl_depth is None or (rsl_depth.shape == u_1.shape and not rsl_depth.requires_grad))
    ):
        out_6 = dispatch_surface_transfer_metal(
            u_1=u_1,
            v_1=v_1,
            theta_v1=theta_v1,
            theta_vsfc=theta_vsfc,
            z_ref=z_ref,
            z0m=z0m,
            z0h=z0h,
            z0q=z0q,
            rsl_depth=rsl_depth,
            n_iter=n_iter,
            consts=(C.GRAVITY, C.VON_KARMAN, RSL_MU_M, RSL_MU_H, RSL_NU, RSL_LAMBDA),
        )
        return SurfaceTransferState(
            c_m=out_6[0],
            c_h=out_6[1],
            c_q=out_6[2],
            u_star=out_6[3],
            zeta=out_6[4],
            wind_eff=out_6[5],
        )

    z_safe = torch.clamp(z_ref, min=2.0)
    z0m_s = torch.minimum(torch.clamp(z0m, min=1.0e-6), 0.45 * z_safe)
    z0h_s = torch.minimum(torch.clamp(z0h, min=1.0e-7), 0.45 * z_safe)
    z0q_s = torch.minimum(torch.clamp(z0q, min=1.0e-7), 0.45 * z_safe)

    # Include convective boundary-layer gustiness (Beljaars, 1995; Miller et al., 1992)
    wind_gust2 = 0.25 + torch.clamp(2.2 * (theta_vsfc - theta_v1), min=0.0, max=16.0)
    wind = torch.sqrt(u_1 * u_1 + v_1 * v_1 + wind_gust2)
    theta_bar = 0.5 * (theta_v1 + theta_vsfc)
    ri_b = torch.clamp(
        C.GRAVITY * z_safe * (theta_v1 - theta_vsfc) / (torch.clamp(theta_bar, min=200.0) * wind * wind),
        -5.0,
        1.5,
    )

    has_rsl = rsl_depth is not None
    if has_rsl:
        z_star = torch.clamp(rsl_depth, min=0.0)
        active_rsl = z_star > 0.05
        z_star_s = torch.clamp(z_star, min=0.05)
        chi = z_safe / z_star_s
        # Harman & Finnigan (2007) / Bonan et al. (2018, GMD 11, Eq. 6): bound lower RSL integral at canopy top
        chi_0m = torch.minimum(chi, torch.clamp(z0m_s / z_star_s, min=0.40))
        chi_0h = torch.minimum(chi, torch.clamp(z0h_s / z_star_s, min=0.40))
        chi_0q = torch.minimum(chi, torch.clamp(z0q_s / z_star_s, min=0.40))
    else:
        active_rsl = None

    ln_zm = torch.log(z_safe / z0m_s)
    ln_zh = torch.log(z_safe / z0h_s)
    ln_zq = torch.log(z_safe / z0q_s)

    # Initial guess for zeta = z / L_M from bulk Richardson number (Bonan et al., 2018)
    zeta = torch.clamp(ri_b * ln_zm, -5.0, 2.0)

    for _ in range(n_iter):
        zeta_0m = zeta * (z0m_s / z_safe)
        zeta_0h = zeta * (z0h_s / z_safe)

        fm = ln_zm - _paulson_psi_m(zeta) + _paulson_psi_m(zeta_0m)
        fh = ln_zh - _paulson_psi_h(zeta) + _paulson_psi_h(zeta_0h)

        if has_rsl:
            # De Ridder (2010, Eqs. 6-7): integral from z_0 to z = integral_z0^inf - integral_z^inf
            # Note: integral_z0^z [Phi*(1 - phi)/z'] dz' = psi_star(z0) - psi_star(z), reducing denominator!
            rsl_m = _rsl_psi_star(zeta_0m, chi_0m, RSL_MU_M, True) - _rsl_psi_star(zeta, chi, RSL_MU_M, True)
            rsl_h = _rsl_psi_star(zeta_0h, chi_0h, RSL_MU_H, False) - _rsl_psi_star(zeta, chi, RSL_MU_H, False)
            fm = fm - torch.where(active_rsl, rsl_m, torch.zeros_like(fm))
            fh = fh - torch.where(active_rsl, rsl_h, torch.zeros_like(fh))

        fm = torch.clamp(fm, min=0.8)
        fh = torch.clamp(fh, min=0.8)
        zeta = torch.clamp(ri_b * fm * fm / fh, -5.0, 2.0)

    zeta_0m = zeta * (z0m_s / z_safe)
    zeta_0h = zeta * (z0h_s / z_safe)
    zeta_0q = zeta * (z0q_s / z_safe)

    fm = ln_zm - _paulson_psi_m(zeta) + _paulson_psi_m(zeta_0m)
    fh = ln_zh - _paulson_psi_h(zeta) + _paulson_psi_h(zeta_0h)
    fq = ln_zq - _paulson_psi_h(zeta) + _paulson_psi_h(zeta_0q)

    if has_rsl:
        rsl_m = _rsl_psi_star(zeta_0m, chi_0m, RSL_MU_M, True) - _rsl_psi_star(zeta, chi, RSL_MU_M, True)
        rsl_h = _rsl_psi_star(zeta_0h, chi_0h, RSL_MU_H, False) - _rsl_psi_star(zeta, chi, RSL_MU_H, False)
        rsl_q = _rsl_psi_star(zeta_0q, chi_0q, RSL_MU_H, False) - _rsl_psi_star(zeta, chi, RSL_MU_H, False)
        fm = fm - torch.where(active_rsl, rsl_m, torch.zeros_like(fm))
        fh = fh - torch.where(active_rsl, rsl_h, torch.zeros_like(fh))
        fq = fq - torch.where(active_rsl, rsl_q, torch.zeros_like(fq))

    fm = torch.clamp(fm, min=0.8)
    fh = torch.clamp(fh, min=0.8)
    fq = torch.clamp(fq, min=0.8)

    vk2 = C.VON_KARMAN * C.VON_KARMAN
    c_m = vk2 / (fm * fm)
    c_h = vk2 / (fm * fh)
    c_q = vk2 / (fm * fq)
    u_star = torch.sqrt(c_m) * wind

    return SurfaceTransferState(
        c_m=c_m,
        c_h=c_h,
        c_q=c_q,
        u_star=u_star,
        zeta=zeta,
        wind_eff=wind,
    )


# ---------------------------------------------------------------------------
# 4. Implicit MYNN Level 2.5 Boundary-Layer Turbulence Closure
# ---------------------------------------------------------------------------
def step_mynn_level25(
    rho_d: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    theta_m_c: torch.Tensor,
    q_n: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    qke: torch.Tensor,
    z_c: torch.Tensor,
    z_w: torch.Tensor,
    dz_c: torch.Tensor,
    u_star: torch.Tensor,
    sfc_buoy_flux: torch.Tensor,
    tau_x_sfc: torch.Tensor,
    tau_y_sfc: torch.Tensor,
    shf_sfc: torch.Tensor,
    evap_sfc: torch.Tensor,
    dt: float,
    return_hydrometeors: bool = False,
    do_sat_adj: bool = True,
    return_km_kh: bool = True,
):
    """Advance vertical PBL mixing and prognostic doubled TKE `qke = q^2 = 2e` via MYNN Level 2.5.

    All 3D/column fields have leading dimension `nz` (`k = 0` lowest full level, `k = nz - 1` top),
    except `z_w` which has `[nz + 1, ...]`. Surface fluxes (`tau_x_sfc`, `tau_y_sfc`, `shf_sfc` [W m^-2],
    `evap_sfc` [kg m^-2 s^-1], `sfc_buoy_flux` `= (g/theta_0) * <w'theta_v'>_sfc` [m^2 s^-3])
    are defined positive upward from the surface into layer `k = 0`.
    Setting `do_sat_adj = False` performs pure conservative turbulent mixing of `(theta, q_v, q_c, q_i)`
    without grid-mean phase conversion (appropriate for 250 km host columns where clouds are subgrid).

    Returns `(u_new, v_new, theta_m_c_new, q_n_new, qke_new, k_m_int, k_h_int)`.

    References
    ----------
    - Nakanishi & Niino (2009, J. Meteorol. Soc. Japan, 87, 895-912).
    - Nishizawa et al. (2025, SCALE-RM v5.5.5, Sec. 8.2.1 Eqs. 8.96-8.176).
    """
    nz = rho_d.shape[0]
    if can_use_crm_metal(rho_d, max_nz=128) and rho_d.ndim == 2:
        res = dispatch_crm_mynn_metal(
            rho_d=rho_d, u=u, v=v, theta_m_c=theta_m_c,
            q_n=q_n, q_v=q_v, q_c=q_c, q_i=q_i, qke=qke,
            z_c=z_c, z_w=z_w, dz_c=dz_c,
            u_star=u_star, sfc_buoy_flux=sfc_buoy_flux,
            tau_x_sfc=tau_x_sfc, tau_y_sfc=tau_y_sfc,
            shf_sfc=shf_sfc, evap_sfc=evap_sfc,
            dt=dt, mynn_consts=_MYNN_METAL_CONSTS,
            do_sat_adj=do_sat_adj,
            return_km_kh=return_km_kh,
        )
        return res if return_hydrometeors else res[:7]
    q2 = torch.clamp(qke, min=2.0 * TKE_MIN)
    q_vel = torch.sqrt(q2)

    pres, exner, temp = diagnose_pressure_temperature(rho_d, theta_m_c, q_v)
    theta = theta_m_c / (1.0 + C.RV_OVER_RD * torch.clamp(q_v, min=0.0))
    # Liquid-ice water potential temperature theta_l (SCALE-RM Eq. 8.98) for moist N^2 buoyancy diagnosis
    theta_l = theta - (C.L_V0 * q_c + C.L_S0 * q_i) / (C.CP_D * exner)

    # Interior half-level interfaces k + 1/2 for k = 0 .. nz - 2 (shape [nz - 1, ...])
    dz_int = torch.clamp(z_c[1:] - z_c[:-1], min=1.0)
    z_int = z_w[1:-1] - z_w[0:1]  # Height above z_datum [nz - 1, ...]

    du_dz = (u[1:] - u[:-1]) / dz_int
    dv_dz = (v[1:] - v[:-1]) / dz_int
    dthl_dz = (theta_l[1:] - theta_l[:-1]) / dz_int
    dqn_dz = (q_n[1:] - q_n[:-1]) / dz_int
    shear2 = du_dz * du_dz + dv_dz * dv_dz + 1.0e-10

    q_int = 0.5 * (q_vel[1:] + q_vel[:-1])
    q2_int = q_int * q_int
    temp_int = 0.5 * (temp[1:] + temp[:-1])
    pres_int = 0.5 * (pres[1:] + pres[:-1])
    theta_int = 0.5 * (theta[1:] + theta[:-1])
    qn_int = 0.5 * (q_n[1:] + q_n[:-1])
    qc_int = 0.5 * (q_c[1:] + q_c[:-1]) + 0.5 * (q_i[1:] + q_i[:-1])

    # Partial condensation buoyancy coefficients beta_theta, beta_q (SCALE-RM Eqs. 8.112-8.113, 8.122-8.131)
    qsl, dqsl_dT = qsat_mixed(temp_int, pres_int)
    a_cond = 1.0 / (1.0 + (C.L_V0 / C.CP_D) * dqsl_dT)
    b_cond = (temp_int / theta_int) * dqsl_dT
    c_cond = (1.0 + C.ZVIR * qn_int - (1.0 + C.ZVIR) * qc_int) * (
        theta_int * C.L_V0 / (temp_int * C.CP_D)
    ) - (1.0 + C.ZVIR) * theta_int

    # Continuous Clausius-Clapeyron-invariant Sommeria-Deardorff / Smith (1990) moist buoyancy fraction R
    r_sub = torch.clamp((qn_int - 0.865 * qsl) / torch.clamp(0.270 * qsl, min=1.0e-7), min=0.0, max=1.0)
    r_qc = torch.clamp(qc_int / torch.clamp(0.02 * qsl, min=1.0e-5), min=0.0, max=1.0)
    r_grid = torch.maximum(r_qc, r_sub)
    beta_th0 = 1.0 + C.ZVIR * qn_int - (1.0 + C.ZVIR) * qc_int - r_grid * a_cond * b_cond * c_cond
    beta_q0 = C.ZVIR * theta_int + r_grid * a_cond * c_cond
    n2_init = (C.GRAVITY / theta_int) * (beta_th0 * dthl_dz + beta_q0 * dqn_dz)

    # Master turbulent length scale 1/L = 1/L_S + 1/L_T + 1/L_B (SCALE-RM Eqs. 8.143-8.149)
    # Include cloud-top LW radiative cooling buoyancy `b_rad` from PBL liquid water path so
    # subtropical stratocumulus and marine stratus decks sustain top-down mixing even when b_sfc >= 0.
    z_rel_c = z_c - z_w[0:1]
    lwp_pbl = (rho_d * torch.clamp(q_c, min=0.0) * dz_c * (z_rel_c <= 2500.0).to(rho_d.dtype)).sum(dim=0)
    b_rad = 1.6e-3 * (-torch.expm1(-40.0 * lwp_pbl))
    # Gate cloud-top LW radiative cooling buoyancy `b_rad` by ambient PBL-top inversion strength
    # so strong trade/midlatitude inversions are not eroded away by spurious top-down mixing.
    b_eff = sfc_buoy_flux + b_rad
    us_safe = torch.clamp(u_star, min=0.02)
    # Monin-Obukhov length L_M = -u_*^3 / (kappa * B_eff) where B_eff = B_sfc + B_rad
    b_sfc_nz = torch.where(
        torch.abs(b_eff) < 1.0e-9,
        torch.full_like(b_eff, 1.0e-9),
        b_eff,
    )
    l_mo = -(us_safe ** 3) / (C.VON_KARMAN * b_sfc_nz)
    zeta_int = torch.clamp(z_int / l_mo.unsqueeze(0), -10.0, 5.0)

    ls_unst = C.VON_KARMAN * z_int * torch.pow(torch.clamp(1.0 - 100.0 * zeta_int, min=1.0), 0.20)
    ls_weak = C.VON_KARMAN * z_int / (1.0 + 2.7 * torch.clamp(zeta_int, min=0.0, max=1.0))
    ls_strong = C.VON_KARMAN * z_int / 3.7
    l_surf = torch.where(
        zeta_int < 0.0,
        ls_unst,
        torch.where(zeta_int < 1.0, ls_weak, ls_strong),
    )

    # Boundary-layer integral scale L_T = 0.23 * int(q_exc * z dz) / int(q_exc dz) (Eq. 8.145)
    # Subtract background floor q_min and restrict to the PBL envelope (z <= 4 km) so high-top
    # stratospheric layers (z up to 65 km) do not bias L_T to its upper clamp.
    q_min_vel = math.sqrt(2.0 * TKE_MIN)
    q_exc = torch.clamp(q_vel - q_min_vel, min=0.0) * (z_rel_c <= 4000.0).to(q_vel.dtype)
    l_t_col = 0.23 * (q_exc * z_rel_c * dz_c).sum(dim=0) / torch.clamp((q_exc * dz_c).sum(dim=0), min=1.0e-4)
    l_t_col = torch.clamp(l_t_col, min=20.0, max=500.0)
    l_t = l_t_col.unsqueeze(0).expand_as(q_int)

    # Convective velocity scale q_c = (B_eff^+ * L_T)^(1/3) and buoyancy scale L_B (Eqs. 8.146, 8.149)
    n_bv = torch.sqrt(torch.clamp(n2_init, min=1.0e-8))
    b_rad_g = b_rad.unsqueeze(0) / (1.0 + torch.clamp(n2_init / 1.5e-4, min=0.0, max=10.0))
    b_eff_loc = torch.clamp(sfc_buoy_flux.unsqueeze(0) + b_rad_g, min=0.0)
    q_conv = torch.pow(b_eff_loc * l_t, 1.0 / 3.0)
    lb_base = q_int / n_bv
    lb_conv = (1.0 + 5.0 * torch.sqrt(q_conv / torch.clamp(l_t * n_bv, min=1.0e-6))) * lb_base
    inv_lb = torch.where(
        n2_init > 1.0e-8,
        1.0 / torch.clamp(torch.where(zeta_int < 0.0, lb_conv, lb_base), min=1.0),
        torch.zeros_like(q_int),
    )

    l_master = 1.0 / (1.0 / torch.clamp(l_surf, min=0.5) + 1.0 / l_t + inv_lb)
    # Taper maximum mixing length from 150 m inside the sub-cloud PBL (z <= 1 km) to 30 m in the
    # free troposphere aloft so 1D MYNN does not double-count explicit CRM shallow/deep convection.
    l_cap = 30.0 + 120.0 * torch.exp(-torch.clamp((z_int - 1000.0) / 800.0, min=0.0))
    l_master = torch.minimum(torch.clamp(l_master, min=0.5), l_cap)

    # Moist/virtual buoyancy frequency N^2 (unsaturated virtual loading + resolved cloud saturation factor)
    beta_th = beta_th0
    beta_q = beta_q0
    n2 = (C.GRAVITY / theta_int) * (beta_th * dthl_dz + beta_q * dqn_dz)

    # Level-2 diagnostic equilibrium q_2, S_M2, S_H2 (SCALE-RM Eqs. 8.134-8.142)
    ri = torch.clamp(n2 / shear2, -10.0, 5.0)
    af_ratio = (MYNN_A1 * MYNN_F1) / (MYNN_A2 * MYNN_F2)
    disc = torch.clamp(
        ri * ri + 2.0 * af_ratio * (MYNN_RF1 - 2.0 * MYNN_RF2) * ri + (af_ratio * MYNN_RF1) ** 2,
        min=0.0,
    )
    rf = 0.5 * (1.0 / af_ratio) * (ri + af_ratio * MYNN_RF1 - torch.sqrt(disc))
    rf = torch.clamp(rf, max=MYNN_RFC - 1.0e-4)

    sh2 = torch.clamp(3.0 * MYNN_A2 * (MYNN_GAMMA1 + MYNN_GAMMA2) * (MYNN_RFC - rf) / (1.0 - rf), min=0.0)
    sm2 = torch.clamp(af_ratio * ((MYNN_RF1 - rf) / torch.clamp(MYNN_RF2 - rf, min=1.0e-5)) * sh2, min=0.0)
    q2_lev2 = torch.clamp(MYNN_B1 * (l_master ** 2) * sm2 * (1.0 - rf) * shear2, min=0.0)

    # Level-2.5 correction factor alpha_c and stability functions S_M, S_H (SCALE-RM Eqs. 8.110-8.121)
    alpha_c = torch.where(
        q2_lev2 > q2_int,
        q_int / torch.sqrt(torch.clamp(q2_lev2, min=1.0e-8)),
        torch.ones_like(q_int),
    )
    alpha_c2 = alpha_c * alpha_c

    g_m = torch.clamp((l_master * l_master / q2_int) * shear2, max=1.0e4)
    # Realizability lower/upper bounds on G_H = -(L^2 / q^2) * N^2 (Nakanishi & Niino, 2009)
    g_h = torch.clamp(-(l_master * l_master / q2_int) * n2, min=-4.0, max=0.028)

    phi1 = 1.0 - 3.0 * alpha_c2 * MYNN_A2 * MYNN_B2 * (1.0 - MYNN_C3) * g_h
    phi2 = 1.0 - 9.0 * alpha_c2 * MYNN_A1 * MYNN_A2 * (1.0 - MYNN_C2) * g_h
    phi3 = phi1 + 9.0 * alpha_c2 * (MYNN_A2 ** 2) * (1.0 - MYNN_C2) * (1.0 - MYNN_C5) * g_h
    phi4 = phi1 - 12.0 * alpha_c2 * MYNN_A1 * MYNN_A2 * (1.0 - MYNN_C2) * g_h
    phi5 = 6.0 * alpha_c2 * (MYNN_A1 ** 2) * g_m

    denom_25 = torch.clamp(phi2 * phi4 + phi5 * phi3, min=1.0e-5)
    s_m = torch.clamp(alpha_c * MYNN_A1 * (phi3 - 3.0 * MYNN_C1 * phi4) / denom_25, 0.0, 2.5)
    s_h = torch.clamp(alpha_c * MYNN_A2 * (phi2 + 3.0 * MYNN_C1 * phi5) / denom_25, 0.0, 3.0)

    k_m_int = torch.clamp(l_master * q_int * s_m, 0.0, 500.0)  # Eddy viscosity at k+1/2 [m^2 s^-1]
    k_h_int = torch.clamp(l_master * q_int * s_h, 0.0, 500.0)  # Eddy diffusivity at k+1/2 [m^2 s^-1]
    # Vertical-spacing-aware shallow cloud-topped CTEI PBL inversion shield (AOBA Formulation Eq. 8.14c):
    # Clausius-Clapeyron-normalized moisture jump (dqn/qn < -0.15) and cloud-top presence prevent
    # clear-air or warm-climate trade inversions from spuriously trapping PBL moisture aloft.
    # Vanishes identically when dz_int <= 35 m (LES / fine CRM).
    z_int_rel = z_w[1:-1] - z_w[0:1]
    dthl_inv = theta_l[1:] - theta_l[:-1]
    dqn_inv = q_n[1:] - q_n[:-1]
    qci_below = q_c[:-1] + q_i[:-1]
    qn_below = torch.clamp(q_n[:-1], min=1.0e-4)
    dthvl_inv = dthl_inv + 0.61 * theta_int * dqn_inv
    is_sc_inv = (
        (z_int_rel >= 400.0)
        & (z_int_rel <= 1600.0)
        & (qci_below > 1.0e-5)
        & ((theta[1:] - theta[:-1]) > 1.0)
        & (dthvl_inv > 2.0)
        & (dqn_inv < -0.15 * qn_below)
    )
    dz_excess = torch.clamp(dz_int / 35.0 - 1.0, min=0.0)
    inv_str = torch.clamp((dthvl_inv - 2.0) / 4.0, min=0.0, max=1.0)
    f_inv = torch.where(is_sc_inv, 1.0 / (1.0 + 0.55 * dz_excess * inv_str), torch.ones_like(k_h_int))
    k_h_int = k_h_int * f_inv
    k_m_int = k_m_int * (0.5 + 0.5 * f_inv)
    rho_int = 0.5 * (rho_d[1:] + rho_d[:-1])

    # Interpolate shear production, buoyancy production, and L to full levels for q^2 update (Eq. 8.163)
    prod_int = 2.0 * (k_m_int * shear2 - k_h_int * n2)
    prod_c = torch.zeros_like(q2)
    prod_c[0] = 0.5 * prod_int[0] + 2.0 * torch.clamp(
        (u_star ** 3) / (C.VON_KARMAN * torch.clamp(z_rel_c[0], min=1.0)) + sfc_buoy_flux,
        min=0.0,
    )
    prod_c[1:-1] = 0.5 * (prod_int[1:] + prod_int[:-1])
    prod_c[-1] = 0.5 * prod_int[-1]

    l_c = torch.empty_like(q2)
    l_c[0] = l_master[0]
    l_c[1:-1] = 0.5 * (l_master[1:] + l_master[:-1])
    l_c[-1] = l_master[-1]

    # Separate positive production (explicit RHS) from negative buoyancy destruction (implicit diagonal).
    # Use equilibrium-consistent dissipation velocity q_diss = max(q_vel, (0.5 * B1 * L * P_+)^(1/3))
    # so large-dt implicit updates converge monotonically to the cubic steady state (0.5*B1*L*P_+)^(2/3).
    prod_pos = torch.clamp(prod_c, min=0.0)
    buoy_sink_rate = torch.clamp(-prod_c, min=0.0) / q2
    q_eq = torch.pow(torch.clamp(0.5 * MYNN_B1 * l_c * prod_pos, min=0.0), 1.0 / 3.0)
    q_diss = torch.maximum(q_vel, q_eq)

    # Implicit batched Thomas solve for q^2 (SCALE-RM Eqs. 8.163-8.168)
    mass_c = rho_d * dz_c
    flux_coeff_tke = dt * 3.0 * rho_int * k_m_int / dz_int

    dl_tke = torch.zeros_like(q2)
    du_tke = torch.zeros_like(q2)
    dl_tke[1:] = -flux_coeff_tke / mass_c[1:]
    du_tke[:-1] = -flux_coeff_tke / mass_c[:-1]
    d_tke = 1.0 - dl_tke - du_tke + dt * (2.0 * q_diss / (MYNN_B1 * l_c) + buoy_sink_rate)
    rhs_tke = q2 + dt * prod_pos
    qke_new = torch.clamp(solve_tridiagonal_batched(dl_tke, d_tke, du_tke, rhs_tke), min=2.0 * TKE_MIN, max=100.0)

    # Implicit batched Thomas solve for u, v, theta_l, q_n (SCALE-RM Eqs. 8.172-8.176)
    # Uses increment form (I + L) dq = -L q + F_sfc and telescoping flux reconstruction so tiny
    # diffusivities in float32 never violate column conservation when 1 + c == 1.
    def _diffuse_implicit(field: torch.Tensor, k_diff: torch.Tensor, sfc_flux: torch.Tensor) -> torch.Tensor:
        fc = dt * rho_int * k_diff / dz_int
        dl = torch.zeros_like(field)
        du = torch.zeros_like(field)
        dl[1:] = -fc / mass_c[1:]
        du[:-1] = -fc / mass_c[:-1]
        diag = 1.0 - dl - du
        flux_0 = fc * (field[1:] - field[:-1])
        rhs_num = torch.zeros_like(field)
        rhs_num[:-1] = rhs_num[:-1] + flux_0
        rhs_num[1:] = rhs_num[1:] - flux_0
        rhs_num[0] = rhs_num[0] + dt * sfc_flux
        dq = solve_tridiagonal_batched(dl, diag, du, rhs_num / mass_c)
        f_imp = fc * ((field[1:] - field[:-1]) + (dq[1:] - dq[:-1]))
        out = field.clone()
        out[:-1] = out[:-1] + f_imp / mass_c[:-1]
        out[1:] = out[1:] - f_imp / mass_c[1:]
        out[0] = out[0] + dt * sfc_flux / mass_c[0]
        return out

    def _diffuse_momentum_implicit(
        vel: torch.Tensor, k_diff: torch.Tensor, tau_sfc: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Implicit PBL momentum diffusion in increment form with implicit surface drag on diag[0]."""
        fc = dt * rho_int * k_diff / dz_int
        dl = torch.zeros_like(vel)
        du = torch.zeros_like(vel)
        dl[1:] = -fc / mass_c[1:]
        du[:-1] = -fc / mass_c[:-1]
        diag = 1.0 - dl - du

        # Decompose surface stress into implicit Rayleigh drag when opposing flow (tau_sfc * vel[0] < 0)
        opposing = (tau_sfc * vel[0]) < 0.0
        vel0_abs = torch.clamp(vel[0].abs(), min=0.10)
        r_drag = torch.where(opposing, tau_sfc.abs() / vel0_abs, torch.zeros_like(tau_sfc))
        explicit_rem = torch.where(
            opposing,
            tau_sfc + r_drag * vel[0],  # Zero whenever |vel[0]| >= 0.10 m/s
            torch.clamp(tau_sfc, -0.5 * mass_c[0] / max(dt, 1.0), 0.5 * mass_c[0] / max(dt, 1.0)),
        )
        diag[0] = diag[0] + dt * r_drag / mass_c[0]
        flux_0 = fc * (vel[1:] - vel[:-1])
        rhs_num = torch.zeros_like(vel)
        rhs_num[:-1] = rhs_num[:-1] + flux_0
        rhs_num[1:] = rhs_num[1:] - flux_0
        rhs_num[0] = rhs_num[0] + dt * (explicit_rem - r_drag * vel[0])
        dvel = solve_tridiagonal_batched(dl, diag, du, rhs_num / mass_c)
        tau_eff = explicit_rem - r_drag * (vel[0] + dvel[0])
        f_imp = fc * ((vel[1:] - vel[:-1]) + (dvel[1:] - dvel[:-1]))
        vel_new = vel.clone()
        vel_new[:-1] = vel_new[:-1] + f_imp / mass_c[:-1]
        vel_new[1:] = vel_new[1:] - f_imp / mass_c[1:]
        vel_new[0] = vel_new[0] + dt * tau_eff / mass_c[0]
        return vel_new, fc, tau_eff

    u_new, fc_m, tau_x_eff = _diffuse_momentum_implicit(u, k_m_int, tau_x_sfc)
    v_new, _, tau_y_eff = _diffuse_momentum_implicit(v, k_m_int, tau_y_sfc)

    # Exact discrete kinetic-energy frictional dissipation heating (Boville & Bretherton, 2003,
    # J. Climate, 16, 3877-3887, Eq. 5; Shaw & Shepherd, 2007): every term is locally non-negative
    # and sums across the column to the exact discrete KE loss 0.5 * sum(m_k * (|u_0|^2 - |u_1|^2)).
    du_step = u_new - u
    dv_step = v_new - v
    de_fric = 0.5 * mass_c * (du_step * du_step + dv_step * dv_step)
    de_sfc = torch.clamp(-dt * (tau_x_eff * u_new[0] + tau_y_eff * v_new[0]), min=0.0)
    de_fric[0] = de_fric[0] + de_sfc
    de_int = fc_m * ((u_new[1:] - u_new[:-1]) ** 2 + (v_new[1:] - v_new[:-1]) ** 2)
    de_fric[:-1] = de_fric[:-1] + 0.5 * de_int
    de_fric[1:] = de_fric[1:] + 0.5 * de_int
    dt_fric = torch.clamp(de_fric / (C.CP_D * mass_c), min=0.0, max=2.0)
    dth_fric = dt_fric / torch.clamp(exner, min=0.005)

    # Convert upward sensible heat flux [W m^-2] to kinematic rho_d * w'theta' flux [kg m^-2 K s^-1]
    cp_eff_0 = C.CP_D + C.CP_V * q_v[0]
    thl_flux_sfc = shf_sfc / (cp_eff_0 * exner[0])
    if do_sat_adj:
        theta_l_new = _diffuse_implicit(theta_l, k_h_int, thl_flux_sfc) + dth_fric
        q_n_new = torch.clamp(_diffuse_implicit(q_n, k_h_int, evap_sfc), min=0.0)
        # Reconstruct updated moist potential temperature theta_m_c from diffused (theta_l_new, q_n_new)
        t_li_new = theta_l_new * exner
        temp_new, qv_new, qc_new, qi_new = saturation_adjustment(t_li_new, pres, q_n_new)
        theta_m_new = (temp_new / exner) * (1.0 + C.RV_OVER_RD * qv_new)
    else:
        # Pure conservative turbulent mixing without grid-mean phase conversion (preserves subgrid clouds).
        # Enforce exact q_v + q_c + q_i == q_n partition before diffusing so total water is strictly conserved.
        zero_sfc = torch.zeros_like(evap_sfc)
        qn_pos = torch.clamp(q_n, min=0.0)
        qc_in = torch.clamp(q_c, min=0.0)
        qi_in = torch.clamp(q_i, min=0.0)
        qci_in = qc_in + qi_in
        sc_in = torch.where(qci_in > qn_pos, qn_pos / torch.clamp(qci_in, min=1.0e-12), torch.ones_like(qci_in))
        qc_in = qc_in * sc_in
        qi_in = qi_in * sc_in
        qv_in = torch.clamp(qn_pos - qc_in - qi_in, min=0.0)
        theta_new = _diffuse_implicit(theta, k_h_int, thl_flux_sfc) + dth_fric
        qv_new = torch.clamp(_diffuse_implicit(qv_in, k_h_int, evap_sfc), min=0.0)
        qc_new = torch.clamp(_diffuse_implicit(qc_in, k_h_int, zero_sfc), min=0.0)
        qi_new = torch.clamp(_diffuse_implicit(qi_in, k_h_int, zero_sfc), min=0.0)
        q_n_new = qv_new + qc_new + qi_new
        theta_m_new = theta_new * (1.0 + C.RV_OVER_RD * qv_new)

    if return_hydrometeors:
        return u_new, v_new, theta_m_new, q_n_new, qke_new, k_m_int, k_h_int, qv_new, qc_new, qi_new
    return u_new, v_new, theta_m_new, q_n_new, qke_new, k_m_int, k_h_int


# ---------------------------------------------------------------------------
# 4b. Unified Isotropic Convective Momentum Transport (CMT)
# ---------------------------------------------------------------------------
def compute_convective_momentum_transport(
    rho_d: torch.Tensor,
    u: torch.Tensor,
    v: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    q_conv_diag: torch.Tensor,
    precip_tot: torch.Tensor,
    z_c: torch.Tensor,
    z_w: torch.Tensor,
    dz_c: torch.Tensor,
    dt: float,
    *,
    c_pg: float = 0.55,
    l_cmt_max: float = 3500.0,
    km_max: float = 200.0,
    exner: torch.Tensor | None = None,
    return_km: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Advance isotropic downgradient convective momentum transport (CMT) on host columns.

    Applies an operator-split, column-momentum-conserving implicit tridiagonal eddy-viscosity
    solver driven by diagnosed deep convective heating `q_conv_diag` [K s^-1] and local static
    stability, including pressure-gradient attenuation `(1 - C_pg)` and a sub-cloud linear inflow
    ramp coupled identically across 2D CRM teacher columns, OSSP ML-student columns, and coarse
    standalone host columns. Returns `(u_new, v_new, dtheta_m_fric, km_cmt)`.

    References
    ----------
    - Gregory, D., Kershaw, R., & Inness, P. M. (1997, QJRMS, 123, 1153-1183).
    - Wu, X., & Yanai, M. (1994, JAS, 51, 1640-1660).
    - Boville, B. A., & Bretherton, C. S. (2003, J. Climate, 16, 3877-3887, Eq. 5).
    - AOBA Formulation Sec. 8.6, Eq. (8.13c).
    """
    nz = int(rho_d.shape[0])
    dtype = rho_d.dtype
    if nz < 3 or dt <= 0.0:
        zeros_th = torch.zeros_like(theta_m)
        zeros_km = (
            torch.zeros((max(nz - 1, 1), *rho_d.shape[1:]), device=rho_d.device, dtype=dtype)
            if return_km
            else None
        )
        return u, v, zeros_th, zeros_km

    if exner is None:
        _, exner, _ = diagnose_pressure_temperature(rho_d, theta_m, q_v)

    if can_use_crm_metal(rho_d, max_nz=128) and rho_d.ndim == 2:
        return dispatch_conv_cmt_metal(
            rho_d=rho_d,
            u=u,
            v=v,
            theta_m=theta_m,
            q_v=q_v,
            q_c=q_c,
            q_i=q_i,
            q_conv_diag=q_conv_diag,
            precip_tot=precip_tot,
            z_c=z_c,
            z_w=z_w,
            dz_c=dz_c,
            exner=exner,
            dt=dt,
            c_pg=c_pg,
            l_cmt_max=l_cmt_max,
            km_max=km_max,
            rv_over_rd=C.RV_OVER_RD,
            cp_d=C.CP_D,
            return_km=return_km,
        )

    theta = theta_m / (1.0 + C.RV_OVER_RD * q_v)

    col_cond = (rho_d * dz_c * torch.clamp(q_c + q_i, min=0.0)).sum(dim=0)
    g_moist = torch.clamp(
        torch.maximum(torch.clamp(precip_tot, min=0.0) / 1.0e-5, col_cond / 0.05),
        min=0.0,
        max=1.0,
    ).unsqueeze(0)
    w_alt = torch.clamp((z_c - 500.0) / 500.0, min=0.0, max=1.0) * torch.clamp(
        (18000.0 - z_c) / 2000.0, min=0.0, max=1.0
    )
    q_free = torch.clamp(q_conv_diag, min=0.0) * w_alt * g_moist

    dth_dz = torch.empty_like(theta)
    dth_dz[0] = (theta[1] - theta[0]) / torch.clamp(z_c[1] - z_c[0], min=1.0)
    dth_dz[1:-1] = (theta[2:] - theta[:-2]) / torch.clamp(z_c[2:] - z_c[:-2], min=1.0)
    dth_dz[-1] = (theta[-1] - theta[-2]) / torch.clamp(z_c[-1] - z_c[-2], min=1.0)
    stab = torch.clamp(exner * dth_dz, min=2.5e-3)

    m_c_raw = torch.clamp(rho_d * q_free / stab, min=0.0, max=0.25)
    m_c = m_c_raw.clone()
    m_c[1:-1] = 0.25 * m_c_raw[:-2] + 0.50 * m_c_raw[1:-1] + 0.25 * m_c_raw[2:]

    m_c_int = 0.5 * (m_c[:-1] + m_c[1:])
    z_int = z_w[1:-1]
    trunk_mask = ((z_c >= 1000.0) & (z_c <= 4500.0)).to(dtype)
    m_c_trunk = (m_c * trunk_mask).amax(dim=0, keepdim=True)
    m_c_sub = m_c_trunk * torch.clamp(z_int / 2000.0, min=0.0, max=1.0) * (z_int < 2000.0).to(dtype)
    m_c_int = torch.maximum(m_c_int, m_c_sub)

    h_active = (dz_c * (m_c_raw > 5.0e-4).to(dtype)).sum(dim=0, keepdim=True)
    l_cmt = torch.clamp(h_active, min=500.0, max=float(l_cmt_max))
    rho_int = 0.5 * (rho_d[:-1] + rho_d[1:])
    pg_att = max(0.0, min(1.0, 1.0 - float(c_pg)))
    km_cmt = torch.clamp(
        pg_att * (m_c_int / torch.clamp(rho_int, min=0.05)) * l_cmt,
        min=0.0,
        max=float(km_max),
    )

    mass_c = torch.clamp(rho_d * dz_c, min=1.0e-4)
    dz_int = torch.clamp(z_c[1:] - z_c[:-1], min=1.0)
    fc = dt * rho_int * km_cmt / dz_int

    dl = torch.zeros_like(u)
    du = torch.zeros_like(u)
    dl[1:] = -fc / mass_c[1:]
    du[:-1] = -fc / mass_c[:-1]
    diag = 1.0 - dl - du

    def _diffuse_zero_flux(vel: torch.Tensor) -> torch.Tensor:
        flux_0 = fc * (vel[1:] - vel[:-1])
        rhs_num = torch.zeros_like(vel)
        rhs_num[:-1] = rhs_num[:-1] + flux_0
        rhs_num[1:] = rhs_num[1:] - flux_0
        dvel = solve_tridiagonal_batched(dl, diag, du, rhs_num / mass_c)
        f_imp = fc * ((vel[1:] - vel[:-1]) + (dvel[1:] - dvel[:-1]))
        out = vel.clone()
        out[:-1] = out[:-1] + f_imp / mass_c[:-1]
        out[1:] = out[1:] - f_imp / mass_c[1:]
        return out

    u_new = _diffuse_zero_flux(u)
    v_new = _diffuse_zero_flux(v)

    du_step = u_new - u
    dv_step = v_new - v
    de_fric = 0.5 * mass_c * (du_step * du_step + dv_step * dv_step)
    de_int = fc * ((u_new[1:] - u_new[:-1]) ** 2 + (v_new[1:] - v_new[:-1]) ** 2)
    de_fric[:-1] = de_fric[:-1] + 0.5 * de_int
    de_fric[1:] = de_fric[1:] + 0.5 * de_int
    dt_fric = torch.clamp(de_fric / (C.CP_D * mass_c), min=0.0, max=1.0)
    dth_m_fric = (dt_fric / torch.clamp(exner, min=0.005)) * (1.0 + C.RV_OVER_RD * q_v)
    return u_new, v_new, dth_m_fric, (km_cmt if return_km else None)


# ---------------------------------------------------------------------------
# 5. Anisotropic 3D Smagorinsky-Lilly SGS Closure (CRM Horizontal/3D Eddy Mixing)
# ---------------------------------------------------------------------------
def scotti_aspect_factor(aspect: torch.Tensor) -> torch.Tensor:
    """Grid aspect-ratio correction `f(a)` of Scotti et al. (1993) (SCALE-RM Eqs. 8.35-8.39)."""
    a = torch.clamp(aspect, min=1.0)
    b1 = torch.atan(1.0 / a)
    b2 = 0.5 * math.pi - b1

    def _p2(z: torch.Tensor) -> torch.Tensor:
        return z * (0.98 + z * (0.073 + z * (-0.418 + 0.120 * z)))

    def _p3(z: torch.Tensor) -> torch.Tensor:
        return z * (0.976 + z * (0.188 + z * (1.169 + z * (0.755 - 0.151 * z))))

    def _p1(z: torch.Tensor) -> torch.Tensor:
        return 2.5 * _p2(z) - 1.5 * torch.pow(torch.clamp(torch.cos(z), min=0.0), 2.0 / 3.0) * torch.sin(z)

    bracket = (
        4.0 * _p1(b1) * torch.pow(a, 1.0 / 3.0)
        + 0.222 * _p2(b1) * torch.pow(a, -5.0 / 3.0)
        + 0.077 * _p3(b1) * torch.pow(a, -11.0 / 3.0)
        - 3.0 * b1
        + 4.0 * _p1(b2)
        + 0.222 * _p2(b2)
        + 0.077 * _p3(b2)
        - 3.0 * b2
    )
    return 1.736 * torch.pow(a, 1.0 / 3.0) * torch.pow(torch.clamp(bracket, min=0.1), -0.75)


def compute_smagorinsky_lilly_3d(
    strain_mag: torch.Tensor,
    n2: torch.Tensor,
    dx: float,
    dy: float,
    dz_c: torch.Tensor,
    c_s: float = 0.18,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute Smagorinsky-Lilly 3D SGS eddy viscosity `nu_SGS` and diffusivity `D_SGS` [m^2 s^-1].

    Reference: Nishizawa et al. (2025, SCALE-RM v5.5.5, Sec. 8.1.2 Eqs. 8.25-8.40):
        ri = N^2 / |S|^2,  Pr_N = 0.7,  c = 16,  b = 40,  Ri_c = 0.25,  g = (1 - Pr_N) / Ri_c.
    """
    pr_n = 0.70
    ri_c = 0.25
    g_coef = (1.0 - pr_n) / ri_c

    dh = math.sqrt(dx * dy)
    aspect = torch.maximum(dh / torch.clamp(dz_c, min=1.0), dz_c / dh)
    delta_filter = torch.pow(dx * dy * torch.clamp(dz_c, min=1.0), 1.0 / 3.0)
    lam = scotti_aspect_factor(aspect) * delta_filter
    cs_lam2_s = ((c_s * lam) ** 2) * strain_mag

    ri = torch.clamp(n2 / torch.clamp(strain_mag * strain_mag, min=1.0e-10), min=-50.0)
    ri_unst = torch.clamp(ri, max=0.0)
    ri_stab = torch.clamp(ri, min=0.0, max=ri_c)

    nu_unst = cs_lam2_s * torch.sqrt(1.0 - 16.0 * ri_unst)
    d_unst = (cs_lam2_s / pr_n) * torch.sqrt(1.0 - 40.0 * ri_unst)

    stab_fac = torch.pow(1.0 - ri_stab / ri_c, 4.0)
    nu_stab = cs_lam2_s * stab_fac
    d_stab = (cs_lam2_s / pr_n) * stab_fac * (1.0 - g_coef * ri_stab)

    zero = torch.zeros_like(strain_mag)
    nu_sgs = torch.where(ri < 0.0, nu_unst, torch.where(ri < ri_c, nu_stab, zero))
    d_sgs = torch.where(ri < 0.0, d_unst, torch.where(ri < ri_c, d_stab, zero))
    return nu_sgs, d_sgs
