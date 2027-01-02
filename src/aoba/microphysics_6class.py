"""Map-Free 6-Class 2-Moment Bulk Cloud Microphysics (Morrison et al., 2005; Seifert & Beheng, 2006).

Selectable via `microphysics_scheme = "six_class_2m"` (alongside `"two_moment"` and `"one_moment"`).
Separates total precipitation into three independent prognostic classes with both mass and
number mixing ratios on the embedded 3D CRM (`[Nz, N_cells, Ny, Nx]`):
- **Cloud liquid (`q_c, n_c`)** & **Cloud ice (`q_i, n_i`)** (coupled to prognostic aerosol CCN/INP)
- **Rain (`q_r, n_r`)**: Khairoutdinov & Kogan (2000) warm autoconversion & accretion, melting,
  sub-cloud evaporation with exact latent cooling, fast fall speed (`v_r ~ 3.5-8 m s^-1`).
- **Snow (`q_s, n_s`)**: Ice crystal aggregation, Wegener-Bergeron-Findeisen vapor deposition,
  moderate fall speed (`v_s ~ 0.6-1.5 m s^-1`).
- **Graupel (`q_g, n_g`)**: Supercooled droplet riming onto snow/ice (`q_c + q_s -> q_g`) and
  supercooled rain freezing (`q_r -> q_g`), fast fall speed (`v_g ~ 2.5-7 m s^-1`). Feeds true
  prognostic `q_g` directly into CRM non-inductive charging lightning (`lightning.py`)!

All phase conversions use bounded exponential/implicit rates (zero Forward Euler blowup) and
unconditionally stable implicit upwind vertical sedimentation. Total precipitation mass is
reconciled into `q_p = q_r + q_s + q_g` for seamless host SCVT coupling.

References
----------
- Morrison, H., Curry, J. A., & Khvorostyanov, V. I. (2005): *JAS*, 62, 1665-1691.
- Seifert, A., & Beheng, K. D. (2006): *Meteorol. Atmos. Phys.*, 92, 45-66.
- Khairoutdinov, M., & Kogan, Y. (2000): *Mon. Wea. Rev.*, 128, 229-243.

AOBA Formulation Reference: Sec. 5.5, Eqs. (5.13)-(5.15) (6-Class 2-Moment Rain/Snow/Graupel).
"""

from __future__ import annotations

import math
import torch

from aoba import constants as C
from aoba import microphysics as _mp
from aoba.kernels import can_use_crm_metal, dispatch_microphysics_6class_metal
from aoba.thermodynamics import (
    diagnose_pressure_temperature,
    esat_liquid,
    liquid_fraction_condensate,
    qsat_mixed,
    qsat_mixed_val,
    saturation_adjustment,
)

# Physical constants for 6-class 2-moment hydrometeors (Morrison et al., 2005, Table 1)
RHO_WATER: float = 1000.0
RHO_SNOW: float = 100.0
RHO_GRAUPEL: float = 400.0
Q_EPS: float = 1.0e-12
# Scale-aware Boutle et al. (2014) / Morrison & Gettelman (2008) subgrid LWC-variance enhancement
# for 6-class continuous exponential autoconversion: bridges 50 m LES (900) -> 1.25 km CRM (~95880).
KK00_6C_SCALE_EXP: float = 1.36
# Boutle et al. (2014, QJRMS, Eq. 11) / Morrison & Gettelman (2008) subgrid cloud-rain overlap
# enhancement for KK00 warm-rain accretion: 1.0 at <=50 m LES -> ~2.57x at 2 km CRM -> ~3.46x at 4 km CRM.
KK00_6C_ACCR_COEF: float = 1.65
KK00_6C_ACCR_EXP: float = 0.65
# Entrainment-buffered KK00 CDNC exponent at >=1 km CRM spacing (Wood, 2005; Gryspeerdt et al., 2019; Bellouin et al., 2020)
KK00_6C_NC_EXP_CRM: float = -0.85
SUBGRID_DRH_6C_BASE: float = 0.077
K_WBF_COEF: float = 4.2e-5
# Bigg (1953) / DeMott et al. (2010) heterogeneous immersion freezing rate [s^-1] and slope [K^-1]
IMM_FREEZE_RATE: float = 2.0e-6
IMM_FREEZE_SLOPE: float = 0.34


def compute_kk00_auto_coef_6c(dx_m: float = 4000.0) -> float:
    """Resolution-aware KK00 autoconversion prefactor for 6-class 2-moment microphysics.

    Scales smoothly from raw Khairoutdinov & Kogan (2000, Eq. 29) at 50 m LES (`900`) to
    Boutle et al. (2014) subgrid LWC-variance-enhanced cloud-resolving spacing (`~95880` at 1.25 km).
    AOBA Formulation Eq. (5.13).
    """
    dx_eff = max(float(dx_m), _mp.KK00_DX_LES_M)
    c_raw = _mp.KK00_AUTO_COEF_LES * ((dx_eff / _mp.KK00_DX_LES_M) ** KK00_6C_SCALE_EXP)
    return min(max(c_raw, _mp.KK00_AUTO_COEF_LES), 160000.0)


def compute_kk00_accr_enhance_6c(dx_m: float = 4000.0) -> float:
    """Scale-aware subgrid cloud-rain overlap enhancement for 6-class KK00 warm-rain accretion.

    Converges to exact Khairoutdinov & Kogan (2000, Eq. 33) (`1.0`) at <=50 m LES and
    increases smoothly with grid spacing (Boutle et al., 2014, Eq. 11; Morrison & Gettelman, 2008).
    AOBA Formulation Eq. (5.13).
    """
    excess_km = max((float(dx_m) - _mp.KK00_DX_LES_M) / 1000.0, 0.0)
    return min(1.0 + KK00_6C_ACCR_COEF * (excess_km ** KK00_6C_ACCR_EXP), 5.5)


def compute_kk00_nc_exp_6c(dx_m: float = 4000.0) -> float:
    """Scale-aware KK00 CDNC exponent bridging LES (-1.79 at <=50 m) to entrainment-buffered CRM (>=1 km).

    References: Khairoutdinov & Kogan (2000, Eq. 29); Wood (2005); Gryspeerdt et al. (2019); Bellouin et al. (2020).
    """
    f_gz = min(max((float(dx_m) - _mp.KK00_DX_LES_M) / 950.0, 0.0), 1.0)
    return -1.79 + f_gz * (float(KK00_6C_NC_EXP_CRM) - (-1.79))


def compute_subgrid_rh_halfwidth_6c(dx_m: float = 4000.0) -> float:
    """Scale-aware Smith (1990) triangular-PDF subgrid RH half-width (0 at <=100 m LES, base at >=2 km CRM)."""
    f_gz = min(max((float(dx_m) - 100.0) / 1900.0, 0.0), 1.0)
    return float(SUBGRID_DRH_6C_BASE) * f_gz


def _smith_qcond_and_deriv(
    q_n: torch.Tensor,
    q_sat: torch.Tensor,
    delta_rh: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Evaluate C^2-continuous Smith (1990, Eq. 2.13) triangular-PDF condensate and d(q_c)/d(q_sat)."""
    s = q_n - q_sat
    has_pdf = delta_rh > 1.0e-6
    ds = torch.clamp(delta_rh * q_sat, min=1.0e-12)
    u = s / ds

    a = 1.0 + u
    b = 1.0 - u
    qc_neg = (ds / 6.0) * (a * a * a)
    dqc_neg = (delta_rh / 6.0) * (a * a * a) - 0.5 * (a * a) * (1.0 + delta_rh * u)
    qc_pos = s + (ds / 6.0) * (b * b * b)
    dqc_pos = -1.0 + (delta_rh / 6.0) * (b * b * b) + 0.5 * (b * b) * (1.0 + delta_rh * u)

    qc_tri = torch.where(
        u <= -1.0,
        torch.zeros_like(s),
        torch.where(
            u <= 0.0,
            qc_neg,
            torch.where(u < 1.0, qc_pos, s),
        ),
    )
    dqc_tri = torch.where(
        u <= -1.0,
        torch.zeros_like(s),
        torch.where(
            u <= 0.0,
            dqc_neg,
            torch.where(u < 1.0, dqc_pos, -torch.ones_like(s)),
        ),
    )

    qc_aon = torch.clamp(s, min=0.0)
    dqc_aon = torch.where(s > 0.0, -torch.ones_like(s), torch.zeros_like(s))
    q_cond = torch.minimum(torch.clamp(torch.where(has_pdf, qc_tri, qc_aon), min=0.0), q_n)
    dq_dqs = torch.where(has_pdf, dqc_tri, dqc_aon)
    return q_cond, dq_dqs


def _qsat_liquid_only(temp: torch.Tensor, pres: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    ew = esat_liquid(temp)
    den_w = torch.clamp(pres - ew, min=0.05 * pres)
    qsw = C.EPS_WATER * ew / den_w
    t_w = torch.clamp(temp, min=160.0)
    dew_dT = ew * (17.67 * 243.50) / ((t_w - C.T_FREEZE + 243.50) ** 2)
    dqsw_dT = C.EPS_WATER * pres * dew_dT / (den_w ** 2)
    return qsw, dqsw_dT


def _saturation_adjustment_smith1990(
    temp_init: torch.Tensor,
    pres: torch.Tensor,
    q_n: torch.Tensor,
    delta_rh: torch.Tensor,
    *,
    liquid_only: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Scale-aware Smith (1990) subgrid saturation adjustment conserving T_li and q_n."""
    qn_pos = torch.clamp(q_n, min=0.0)
    drh = torch.clamp(delta_rh, min=0.0, max=0.35)
    t_li = temp_init

    if liquid_only:
        qsat0, _ = _qsat_liquid_only(t_li, pres)
    else:
        qsat0 = qsat_mixed_val(t_li, pres)
    is_sat = qn_pos > (1.0 - drh) * qsat0

    temp = t_li.clone()
    l_max = C.L_V0 if liquid_only else C.L_S0
    t_hi = t_li + (l_max / C.CP_D) * qn_pos
    for _ in range(4):
        if liquid_only:
            qsat, dqsat = _qsat_liquid_only(temp, pres)
            omega = torch.ones_like(temp)
            l_eff = C.L_V0
            dl_dT = torch.zeros_like(temp)
        else:
            qsat, dqsat = qsat_mixed(temp, pres)
            omega = liquid_fraction_condensate(temp)
            l_eff = omega * C.L_V0 + (1.0 - omega) * C.L_S0
            in_ramp = ((temp > C.T_ICE_ALL) & (temp < C.T_LIQ_ALL)).to(temp.dtype)
            dl_dT = in_ramp * (C.L_V0 - C.L_S0) / (C.T_LIQ_ALL - C.T_ICE_ALL)
        q_cond, dq_dqs = _smith_qcond_and_deriv(qn_pos, qsat, drh)
        res = temp - t_li - (l_eff / C.CP_D) * q_cond
        df = torch.clamp(1.0 - (l_eff / C.CP_D) * dq_dqs * dqsat - (dl_dT / C.CP_D) * q_cond, min=1.0)
        step = torch.clamp(res / df, min=-40.0, max=40.0)
        temp = torch.where(is_sat, torch.clamp(temp - step, min=t_li, max=t_hi), t_li)

    if liquid_only:
        qsat_f, _ = _qsat_liquid_only(temp, pres)
        omega_f = torch.ones_like(temp)
    else:
        qsat_f = qsat_mixed_val(temp, pres)
        omega_f = liquid_fraction_condensate(temp)
    q_cond_f, _ = _smith_qcond_and_deriv(qn_pos, qsat_f, drh)
    q_cond_f = torch.where(is_sat, q_cond_f, torch.zeros_like(qn_pos))
    q_v = qn_pos - q_cond_f
    q_c = omega_f * q_cond_f
    q_i = (1.0 - omega_f) * q_cond_f
    return temp, q_v, q_c, q_i


def init_six_class_hydrometeors(crm) -> None:
    """Lazily allocate 6-class 2-moment fields (`q_r, q_s, q_g, n_c, n_i, n_r, n_s, n_g`) on `CRMState`."""
    z = torch.zeros_like(crm.q_p)
    if crm.n_c is None:
        crm.n_c = z.clone()
    if crm.n_i is None:
        crm.n_i = z.clone()
    if getattr(crm, "q_r", None) is None:
        # Partition any pre-existing q_p cleanly into rain/snow on first step
        _, _, temp = diagnose_pressure_temperature(crm.rho_d, crm.theta_m, crm.q_v)
        f_liq = torch.clamp((temp - 268.15) / 8.0, 0.0, 1.0)
        q_pos = torch.clamp(crm.q_p, min=0.0)
        crm.q_r = q_pos * f_liq
        crm.q_s = q_pos * (1.0 - f_liq) * 0.75
        crm.q_g = q_pos * (1.0 - f_liq) * 0.25
        crm.n_r = torch.where(crm.q_r > 1.0e-9, crm.q_r / (4.0e-7), z.clone())
        crm.n_s = torch.where(crm.q_s > 1.0e-9, crm.q_s / (5.0e-8), z.clone())
        crm.n_g = torch.where(crm.q_g > 1.0e-9, crm.q_g / (2.0e-7), z.clone())


def _implicit_sediment_column(
    q: torch.Tensor,
    n_num: torch.Tensor,
    rho_d: torch.Tensor,
    dz_4d: torch.Tensor,
    v_fall: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Unconditionally stable top-down implicit upwind sedimentation for mass `q` and number `n`."""
    nz = q.shape[0]
    m_k = torch.clamp(rho_d * dz_4d, min=1.0e-4)
    q_out = torch.empty_like(q)
    n_out = torch.empty_like(n_num)
    flux_q = torch.zeros_like(q[0])
    flux_n = torch.zeros_like(n_num[0])
    for k in range(nz - 1, -1, -1):
        sink = dt * rho_d[k] * v_fall[k]
        denom = m_k[k] + sink
        qk = (m_k[k] * q[k] + dt * flux_q) / denom
        nk = (m_k[k] * n_num[k] + dt * flux_n) / denom
        q_out[k] = qk
        n_out[k] = nk
        flux_q = rho_d[k] * v_fall[k] * qk
        flux_n = rho_d[k] * v_fall[k] * nk
    return q_out, n_out, flux_q


def step_microphysics_six_class_2m(
    rho_d: torch.Tensor,
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    q_r: torch.Tensor,
    q_s: torch.Tensor,
    q_g: torch.Tensor,
    n_c: torch.Tensor,
    n_i: torch.Tensor,
    n_r: torch.Tensor,
    n_s: torch.Tensor,
    n_g: torch.Tensor,
    dz_c: torch.Tensor,
    dt: float,
    *,
    is_ocean_sub: torch.Tensor | None = None,
    u_sfc_sub: torch.Tensor | None = None,
    q_dust_sub: torch.Tensor | None = None,
    ccn_aero_sub: torch.Tensor | None = None,
    inp_bc_sub: torch.Tensor | None = None,
    w_eff: torch.Tensor | None = None,
    dx_m: float = 4000.0,
    inplace: bool = False,
    return_q_prod: bool = False,
    return_q_evap: bool = False,
) -> tuple[torch.Tensor, ...]:
    """Advance 6-class 2-moment bulk microphysics by `dt` [s].

    Returns `(theta_m, q_v, q_c, q_i, q_r, q_s, q_g, n_c, n_i, n_r, n_s, n_g, precip_rain, precip_snow)`
    and optionally appends cloud-to-precip conversion `q_prod` (`return_q_prod=True`) and
    precipitation evaporation/sublimation `q_evap` (`return_q_evap=True`), each `[nz, nc, ny, nx]` [kg kg^-1].
    """
    kk00_coef = compute_kk00_auto_coef_6c(dx_m)
    accr_enhance = compute_kk00_accr_enhance_6c(dx_m)
    kk00_nc_exp = compute_kk00_nc_exp_6c(dx_m)
    subgrid_drh = compute_subgrid_rh_halfwidth_6c(dx_m)
    f_scale_mp = min(max((float(dx_m) - 100.0) / 1150.0, 0.0), 1.0)
    if can_use_crm_metal(rho_d, max_nz=128) and rho_d.numel() > 0:
        return dispatch_microphysics_6class_metal(
            rho_d=rho_d,
            theta_m=theta_m,
            q_v=q_v,
            q_c=q_c,
            q_i=q_i,
            q_r=q_r,
            q_s=q_s,
            q_g=q_g,
            n_c=n_c,
            n_i=n_i,
            n_r=n_r,
            n_s=n_s,
            n_g=n_g,
            dz_c=dz_c,
            dt=dt,
            is_ocean_sub=is_ocean_sub,
            u_sfc_sub=u_sfc_sub,
            q_dust_sub=q_dust_sub,
            ccn_aero_sub=ccn_aero_sub,
            inp_bc_sub=inp_bc_sub,
            w_eff=w_eff,
            ccn_ocean_cm3=_mp.CCN_OCEAN_BASE_CM3,
            ccn_land_cm3=_mp.CCN_LAND_BASE_CM3,
            ccn_dust_scale_cm3=_mp.CCN_DUST_SCALE_CM3,
            inp_dust_enhance=_mp.INP_DUST_ENHANCE,
            kk00_auto_coef=kk00_coef,
            accr_enhance=accr_enhance,
            kk00_nc_exp=kk00_nc_exp,
            subgrid_rh_halfwidth=subgrid_drh,
            f_scale_mp=f_scale_mp,
            inp_min_het_m3=_mp.INP_MIN_HET_M3,
            k_wbf_coef=K_WBF_COEF,
            imm_freeze_rate=IMM_FREEZE_RATE,
            imm_freeze_slope=IMM_FREEZE_SLOPE,
            inplace=inplace,
            return_q_prod=return_q_prod,
            return_q_evap=return_q_evap,
        )

    nz, nc, ny, nx = rho_d.shape
    dtype = rho_d.dtype
    dz_4d = dz_c.view(nz, nc, 1, 1) if dz_c.ndim == 2 else dz_c.view(nz, 1, 1, 1)

    pres, pi_ex, temp = diagnose_pressure_temperature(rho_d, theta_m, q_v)
    qc = torch.clamp(q_c, min=0.0)
    qi = torch.clamp(q_i, min=0.0)
    qv_pos0 = torch.clamp(q_v, min=0.0)
    qn0_mp = qv_pos0[0:1] + qc[0:1] + qi[0:1]
    pi_ex0_init = torch.clamp(pi_ex[0:1], min=0.005)
    th_li0_mp = (temp[0:1] - (C.L_V0 * qc[0:1] + C.L_S0 * qi[0:1]) / C.CP_D) / pi_ex0_init
    if nz >= 2:
        pi_ex1_init = torch.clamp(pi_ex[1:2], min=0.005)
        th_li1_mp = (temp[1:2] - (C.L_V0 * qc[1:2] + C.L_S0 * qi[1:2]) / C.CP_D) / pi_ex1_init
        dz01_mp = torch.clamp(0.5 * (dz_4d[0:1] + dz_4d[1:2]), min=20.0)
        grad_pbl0_mp = torch.clamp((th_li1_mp - th_li0_mp) / dz01_mp, min=0.0055)
    else:
        grad_pbl0_mp = torch.full_like(th_li0_mp, 0.0055)
    qr = torch.clamp(q_r, min=0.0)
    qs = torch.clamp(q_s, min=0.0)
    qg = torch.clamp(q_g, min=0.0)
    qv = qv_pos0.clone()

    # 1. Aerosol-aware cloud droplet & ice crystal number activation (Morrison et al., 2005)
    if is_ocean_sub is not None:
        is_ocn = is_ocean_sub.view(1, nc, ny, nx).to(dtype)
    else:
        is_ocn = torch.full((1, nc, ny, nx), 0.7, device=rho_d.device, dtype=dtype)
    if w_eff is not None:
        w_t = torch.clamp(w_eff, min=0.05, max=20.0)
        while w_t.ndim < rho_d.ndim:
            w_t = w_t.unsqueeze(0)
        w_mod = torch.clamp(torch.pow(w_t / 0.4, 0.25), min=0.5, max=2.0)
    else:
        w_mod = 1.0
    if ccn_aero_sub is not None:
        ccn_v = ccn_aero_sub.view(nz, nc, ny, nx) if ccn_aero_sub.ndim == 4 else ccn_aero_sub.view(1, nc, ny, nx)
        p_rat = torch.clamp(pres / 101325.0, min=0.05, max=1.05)
        ccn_bg_cm3 = 0.65 * (is_ocn * 42.0 + (1.0 - is_ocn) * 105.0) * torch.pow(p_rat, 1.8)
        if q_dust_sub is not None:
            ccn_bg_cm3 = ccn_bg_cm3 + 0.35 * _mp.CCN_DUST_SCALE_CM3 * torch.clamp(q_dust_sub * 1.0e7, 0.0, 5.0)
        ccn_m3 = torch.clamp(torch.maximum(ccn_v * w_mod, ccn_bg_cm3 * w_mod * 1.0e6), min=1.5e7, max=6.0e8)
    else:
        ccn_base_cm3 = is_ocn * _mp.CCN_OCEAN_BASE_CM3 + (1.0 - is_ocn) * _mp.CCN_LAND_BASE_CM3
        if u_sfc_sub is not None:
            ccn_base_cm3 = ccn_base_cm3 + is_ocn * 18.0 * torch.clamp(u_sfc_sub.view(1, nc, ny, nx) / 10.0, 0.0, 2.5)
        if q_dust_sub is not None:
            ccn_base_cm3 = ccn_base_cm3 + _mp.CCN_DUST_SCALE_CM3 * torch.clamp(q_dust_sub * 1.0e7, 0.0, 5.0)
        ccn_m3 = torch.clamp(ccn_base_cm3 * w_mod * 1.0e6, min=3.2e7, max=6.0e8)
    rho_safe = torch.clamp(rho_d, min=0.05)
    inv_rho_safe = 1.0 / rho_safe
    nc_min = 5.0e6 * inv_rho_safe
    nc_max = 1.0e9 * inv_rho_safe
    ni_min = 1.0e2 * inv_rho_safe
    ni_max = 5.0e6 * inv_rho_safe
    nc_tgt_raw = ccn_m3 * inv_rho_safe
    a_num_relax = -math.expm1(-float(dt) / 1040.0)
    nc_target = torch.where(qc > 1.0e-7, nc_tgt_raw, torch.zeros_like(qc))
    nc_cur = torch.where(qc > 1.0e-7, torch.clamp((1.0 - a_num_relax) * torch.clamp(n_c, min=0.0) + a_num_relax * nc_target, min=nc_min, max=nc_max), torch.zeros_like(qc))

    t_sub = torch.clamp(C.T_FREEZE - temp, min=0.0, max=40.0)
    inp_fac = 1.0 + (_mp.INP_DUST_ENHANCE * torch.clamp(q_dust_sub * 1.0e7, 0.0, 5.0) if q_dust_sub is not None else 0.0)
    if inp_bc_sub is not None:
        inp_fac = inp_fac + torch.clamp(inp_bc_sub, 0.0, 2.0)
    f_hom = torch.sigmoid((235.15 - temp) / 3.0)
    f_w_hom = torch.sigmoid((w_t - 0.65) / 0.20) if w_eff is not None else 0.15
    ni_hom = 3.0e4 * f_hom * f_w_hom * w_mod
    ni_het = torch.clamp(5.0 * torch.exp(0.304 * t_sub) * inp_fac, min=float(_mp.INP_MIN_HET_M3), max=5.0e5)
    ni_tgt_raw = torch.clamp(ni_het + ni_hom, min=float(_mp.INP_MIN_HET_M3), max=5.0e6) * inv_rho_safe
    ni_target = torch.where(
        qi > 1.0e-8,
        torch.clamp(ni_tgt_raw, min=ni_min, max=ni_max),
        torch.zeros_like(qi),
    )
    ni_cur = torch.where(qi > 1.0e-8, torch.clamp((1.0 - a_num_relax) * torch.clamp(n_i, min=0.0) + a_num_relax * ni_target, min=ni_min, max=ni_max), torch.zeros_like(qi))

    nr_cur = torch.clamp(n_r, min=0.0)
    ns_cur = torch.clamp(n_s, min=0.0)
    ng_cur = torch.clamp(n_g, min=0.0)

    # 2. Scale-aware warm-rain KK00 autoconversion & accretion (Sc-regime-gated Liu-Daum & Boutle weak-updraft)
    nc_cm3 = torch.clamp(nc_cur * rho_d * 1.0e-6, min=10.0, max=800.0)
    rv_um = 620.35 * torch.pow(torch.clamp(rho_d * qc, min=1.0e-12) / nc_cm3, 1.0 / 3.0)
    t0_mp = temp[0:1]
    w_warm_sfc = torch.clamp((t0_mp - 284.15) / 6.0, min=0.0, max=1.0)
    w_cold_sfc = torch.clamp((284.15 - t0_mp) / 6.0, min=0.0, max=1.0)
    w_warm_kk = torch.maximum(
        torch.clamp((temp - 274.15) / 10.0, min=0.0, max=1.0),
        0.70 * w_warm_sfc * torch.clamp((temp - 258.15) / 15.0, min=0.0, max=1.0),
    )
    w_cold_kk = w_cold_sfc * torch.clamp((276.15 - temp) / 6.0, min=0.0, max=1.0)
    if nz >= 3 and f_scale_mp > 0.0:
        mk_pre = torch.clamp(rho_d * dz_4d, min=1.0e-4)
        qn_pre = qv_pos0 + qc + qi
        t_li_pre = temp - (C.L_V0 * qc + C.L_S0 * qi) / C.CP_D
        th_li_pre = t_li_pre / torch.clamp(pi_ex, min=0.005)
        p0_pre = pres[0:1]
        t0_pre = torch.clamp(th_li0_mp * pi_ex0_init, min=200.0, max=330.0)
        es0_pre = 611.2 * torch.exp(torch.clamp(17.67 * (temp[0:1] - C.T_FREEZE) / torch.clamp(temp[0:1] - 29.65, min=20.0), -30.0, 15.0))
        qs0_pre = torch.clamp(C.EPS_WATER * es0_pre / torch.clamp(p0_pre - es0_pre, min=0.05 * p0_pre), min=1.0e-7)
        rh0_pre = torch.clamp(qn0_mp / qs0_pre, min=0.05, max=1.0)
        ew_pre = 611.2 * torch.exp(torch.clamp(17.67 * (temp - C.T_FREEZE) / torch.clamp(temp - 29.65, min=20.0), -25.0, 12.0))
        qsl_pre = torch.clamp(C.EPS_WATER * ew_pre / torch.clamp(pres - ew_pre, min=0.05 * pres), min=1.0e-9, max=0.5)
        rh_pre = torch.clamp(qn_pre / torch.clamp(qsl_pre, min=1.0e-7), min=0.0, max=1.5)
        in_mft_pre = (pi_ex <= 0.905 * pi_ex0_init) & (pi_ex >= 0.815 * pi_ex0_init)
        w_mft_pre = torch.where(in_mft_pre, mk_pre, torch.zeros_like(mk_pre))
        mft_den_pre = w_mft_pre.sum(dim=0, keepdim=True)
        mft_num_pre = (w_mft_pre * rh_pre).sum(dim=0, keepdim=True)
        w_dry_pre = torch.where(
            mft_den_pre > 1.0e-5,
            torch.clamp((0.58 - (mft_num_pre / torch.clamp(mft_den_pre, min=1.0e-6))) / 0.24, min=0.0, max=1.0),
            torch.zeros_like(mft_den_pre),
        )
        in_700_pre = (pi_ex <= 0.915 * pi_ex0_init) & (pi_ex >= 0.885 * pi_ex0_init)
        w_700_pre = torch.where(in_700_pre, mk_pre, torch.zeros_like(mk_pre))
        th700_den_pre = w_700_pre.sum(dim=0, keepdim=True)
        inv_d700_pre = 1.0 / torch.clamp(th700_den_pre, min=1.0e-6)
        lts_pre = (w_700_pre * th_li_pre).sum(dim=0, keepdim=True) * inv_d700_pre - th_li0_mp
        t_700_pre = torch.clamp((w_700_pre * t_li_pre).sum(dim=0, keepdim=True) * inv_d700_pre, min=180.0, max=320.0)
        z_rel_pre = torch.cumsum(dz_4d.expand_as(pi_ex), dim=0) - 0.5 * dz_4d.expand_as(pi_ex)
        z_700_pre = (w_700_pre * z_rel_pre).sum(dim=0, keepdim=True) * inv_d700_pre
        q_700_pre = (w_700_pre * qn_pre).sum(dim=0, keepdim=True) * inv_d700_pre
        t_850_pre = 0.5 * (t0_pre + t_700_pre)
        p_850_pre = 0.85 * p0_pre
        es_850_pre = 611.2 * torch.exp(torch.clamp(17.67 * (t_850_pre - C.T_FREEZE) / torch.clamp(t_850_pre - 29.65, min=20.0), -25.0, 12.0))
        qs_850_pre = torch.clamp(C.EPS_WATER * es_850_pre / torch.clamp(p_850_pre - es_850_pre, min=100.0), min=1.0e-7, max=0.10)
        gamma_m_850_pre = (C.GRAVITY / C.CP_D) * (
            1.0
            - (1.0 + (C.L_V0 * qs_850_pre) / (C.R_D * t_850_pre))
            / (1.0 + (C.EPS_WATER * C.L_V0 * C.L_V0 * qs_850_pre) / (C.CP_D * C.R_D * t_850_pre * t_850_pre))
        )
        z_lcl_pre = 125.0 * torch.clamp(
            (t0_pre * t0_pre / 5420.0) * (-torch.log(rh0_pre)),
            min=0.0, max=4000.0,
        )
        eis_pre = lts_pre - gamma_m_850_pre * torch.clamp(z_700_pre - z_lcl_pre, min=0.0)
        ectei_pre = eis_pre - 0.23 * (C.L_V0 / C.CP_D) * torch.clamp(qn0_mp - q_700_pre, min=0.0)
        w_ectei_pre = torch.where(
            th700_den_pre > 1.0e-5,
            torch.clamp((ectei_pre + 4.5) / 5.2, min=0.0, max=1.0)
            * torch.clamp((eis_pre - 0.8) / 2.4, min=0.0, max=1.0)
            * torch.clamp((t0_pre - 267.15) / 3.5, min=0.0, max=1.0),
            torch.zeros_like(ectei_pre),
        )
        dth01_pre = (th_li1_mp - th_li0_mp) / dz01_mp
        w_coupled_pre = torch.clamp((0.025 - dth01_pre) / 0.015, min=0.0, max=1.0)
        w_dry_sc_pre = w_dry_pre * torch.sqrt(torch.clamp(w_dry_pre, min=0.0))
        w_sc_pre = is_ocn * float(f_scale_mp) * w_dry_sc_pre * w_ectei_pre * w_coupled_pre
        w_pbl_k = torch.clamp((pi_ex - 0.920 * pi_ex0_init) / (0.020 * pi_ex0_init), min=0.0, max=1.0)
        w_sc_pbl = torch.clamp(w_sc_pre * w_pbl_k, min=0.0, max=1.0)
    else:
        w_sc_pbl = torch.zeros_like(qc)
    # Liu & Daum (2004, JAS) droplet-radius collision threshold & Boutle et al. (2014) weak-updraft gate (overcast Sc PBL only)
    r6_thr = (5.5 - 1.2 * w_warm_kk) + 3.5 * w_sc_pbl
    s_r6 = 1.0 + 0.2 * w_sc_pbl
    f_r6_min = 0.50 - 0.38 * w_sc_pbl
    f_r6_gate = f_r6_min + (1.0 - f_r6_min) * torch.sigmoid((rv_um - r6_thr) / s_r6)
    w0_up = 0.35 + 0.07 * w_sc_pbl
    f_up_min = 0.42 - 0.34 * w_sc_pbl
    if w_eff is not None:
        w_t4 = torch.clamp(w_eff, min=0.05, max=20.0)
        while w_t4.ndim < rho_d.ndim:
            w_t4 = w_t4.unsqueeze(0)
        f_up_kk = f_up_min + (1.0 - f_up_min) * torch.sigmoid((w_t4 - w0_up) / 0.15)
    else:
        f_up_kk = 0.75 - 0.15 * w_sc_pbl
    kk_eff = _mp.KK00_AUTO_COEF_LES + (kk00_coef - _mp.KK00_AUTO_COEF_LES) * f_up_kk
    # Scale-aware Khairoutdinov & Kogan (2000, Eq. 29) CDNC exponent (LES -1.79 -> entrainment-buffered CRM)
    k_auto = kk_eff * f_r6_gate * torch.pow(torch.clamp(qc, min=1.0e-9), 1.47) * (4.9906e-4 * torch.pow(nc_cm3 / 70.0, float(kk00_nc_exp)))
    k_accr = (_mp.E_RC * accr_enhance * 67.0) * torch.pow(torch.clamp(qr, min=0.0), 1.15) * torch.pow(torch.clamp(qc, min=1.0e-9), 0.15)
    f_c2r = -torch.expm1(-torch.clamp((k_auto + k_accr) * dt, max=10.0))
    dq_c2r = torch.where(qc > 1.0e-6, f_c2r * qc, torch.zeros_like(qc))
    dq_auto_only = dq_c2r * (k_auto / torch.clamp(k_auto + k_accr, min=1.0e-12))
    nc_cur = torch.where(qc > 1.0e-9, nc_cur * torch.clamp(1.0 - dq_c2r / torch.clamp(qc, min=1.0e-12), 0.0, 1.0), torch.zeros_like(nc_cur))
    qc = qc - dq_c2r
    qr = qr + dq_c2r
    nr_cur = nr_cur + dq_auto_only / 2.5e-7

    # 3a. Ice crystal aggregation (q_i -> q_s) & snow/graupel accretion of cloud ice (AOBA Eq. 5.13c; Morrison et al., 2005; KR03 Eq. A29)
    ice_temp_fac = torch.exp(torch.clamp(0.025 * (temp - C.T_FREEZE), min=-3.0, max=0.0))
    k_agg = _mp.RATE_ICE_AGGREG * ice_temp_fac
    qi_exc = torch.clamp(qi - max(_mp.QI_AGGREG_THRESH, 1.0e-6), min=0.0)
    dq_i2s = (-torch.expm1(-torch.clamp(k_agg * dt, max=5.0))) * qi_exc
    ni_cur = torch.where(qi > 1.0e-9, ni_cur * torch.clamp(1.0 - dq_i2s / torch.clamp(qi, min=1.0e-12), 0.0, 1.0), torch.zeros_like(ni_cur))
    qi = qi - dq_i2s
    qs = qs + dq_i2s
    ns_cur = ns_cur + dq_i2s / 4.0e-8

    is_ice_accr = (temp < C.T_FREEZE) & (qi > 1.0e-8) & ((qs + qg) > 1.0e-6)
    k_accri_s = (_mp.E_SI * 1.0) * ice_temp_fac * torch.pow(torch.clamp(qs, min=0.0), 0.80)
    k_accri_g = (_mp.E_GI * 1.2) * ice_temp_fac * torch.pow(torch.clamp(qg, min=0.0), 0.80)
    k_accri_tot = k_accri_s + k_accri_g
    dq_accri = torch.where(
        is_ice_accr,
        (-torch.expm1(-torch.clamp(k_accri_tot * dt, max=8.0))) * qi,
        torch.zeros_like(qi),
    )
    dq_i2s_acc = dq_accri * (k_accri_s / torch.clamp(k_accri_tot, min=1.0e-12))
    dq_i2g_acc = dq_accri - dq_i2s_acc
    ni_cur = torch.where(qi > 1.0e-9, ni_cur * torch.clamp(1.0 - dq_accri / torch.clamp(qi, min=1.0e-12), 0.0, 1.0), torch.zeros_like(ni_cur))
    qi = qi - dq_accri
    qs = qs + dq_i2s_acc
    qg = qg + dq_i2g_acc

    # 3b. Riming of supercooled droplets onto snow/graupel -> GRAUPEL
    is_supercooled = (temp < C.T_FREEZE).to(dtype)
    k_rime_s = is_supercooled * (_mp.E_SC * 1.0) * torch.pow(torch.clamp(qs, min=0.0), 0.80)
    k_rime_g = is_supercooled * (_mp.E_GC * 1.2) * torch.pow(torch.clamp(qg, min=0.0), 0.80)
    dq_c2g = torch.where(
        (qc > 1.0e-5) & ((qs + qg) > 1.0e-6) & (temp < C.T_FREEZE),
        (-torch.expm1(-torch.clamp((k_rime_s + k_rime_g) * dt, max=8.0))) * qc,
        torch.zeros_like(qc),
    )
    dq_s2g = torch.where(
        (qc > 2.0e-4) & (qs > 1.0e-5) & (temp < C.T_FREEZE),
        (-torch.expm1(-torch.clamp(2.5 * qc * dt * 100.0, max=5.0))) * qs,
        torch.zeros_like(qs),
    )
    nc_cur = torch.where(qc > 1.0e-9, nc_cur * torch.clamp(1.0 - dq_c2g / torch.clamp(qc, min=1.0e-12), 0.0, 1.0), torch.zeros_like(nc_cur))
    ns_cur = torch.where(qs > 1.0e-9, ns_cur * torch.clamp(1.0 - dq_s2g / torch.clamp(qs, min=1.0e-12), 0.0, 1.0), torch.zeros_like(ns_cur))
    qc = qc - dq_c2g
    qs = qs - dq_s2g
    qg = qg + dq_c2g + dq_s2g
    ng_cur = ng_cur + (dq_c2g + dq_s2g) / 2.0e-7

    # 3c. Freezing of supercooled rain -> graupel (T < T00_PRECIP)
    t00_p = float(_mp.T00_PRECIP)
    f_frz_rate = torch.where(temp < t00_p, 0.015 * torch.exp(torch.clamp(0.25 * (t00_p - temp), max=6.0)), torch.zeros_like(temp))
    dq_r2g = (-torch.expm1(-torch.clamp(f_frz_rate * dt, max=10.0))) * qr
    nr_cur = torch.where(qr > 1.0e-9, nr_cur * torch.clamp(1.0 - dq_r2g / torch.clamp(qr, min=1.0e-12), 0.0, 1.0), torch.zeros_like(nr_cur))
    qr = qr - dq_r2g
    qg = qg + dq_r2g
    ng_cur = ng_cur + dq_r2g / 2.5e-7
    dtemp_lat = (C.L_F0 / C.CP_D) * (dq_c2g + dq_r2g)

    # 3d. Local melting of snow & graupel -> rain (T > 273.15 K)
    t_above = torch.clamp(temp - C.T_FREEZE, min=0.0)
    f_melt_s = -torch.expm1(-torch.clamp(0.008 * t_above * dt, max=10.0))
    f_melt_g = -torch.expm1(-torch.clamp(0.004 * t_above * dt, max=10.0))
    dq_s2r = f_melt_s * qs
    dq_g2r = f_melt_g * qg
    ns_mlt_loss = torch.where(qs > 1.0e-9, ns_cur * torch.clamp(dq_s2r / torch.clamp(qs, min=1.0e-12), 0.0, 1.0), torch.zeros_like(ns_cur))
    ng_mlt_loss = torch.where(qg > 1.0e-9, ng_cur * torch.clamp(dq_g2r / torch.clamp(qg, min=1.0e-12), 0.0, 1.0), torch.zeros_like(ng_cur))
    ns_cur = torch.clamp(ns_cur - ns_mlt_loss, min=0.0)
    ng_cur = torch.clamp(ng_cur - ng_mlt_loss, min=0.0)
    qs = qs - dq_s2r
    qg = qg - dq_g2r
    qr = qr + dq_s2r + dq_g2r
    nr_cur = nr_cur + ns_mlt_loss + ng_mlt_loss
    dtemp_lat = dtemp_lat - (C.L_F0 / C.CP_D) * (dq_s2r + dq_g2r)

    # 3e. Ice saturation parameters for Step 3f (WBF) and Step 5b (in-sedimentation sublimation)
    t_wb_safe = torch.clamp(temp, min=150.0)
    e_sat_i = C.E_TRIPLE * torch.exp(torch.clamp(21.875 * (temp - C.T_FREEZE) / torch.clamp(temp - 7.66, min=20.0), min=-35.0, max=15.0))
    q_sat_i = torch.clamp(C.EPS_WATER * e_sat_i / torch.clamp(pres - e_sat_i, min=100.0), min=1.0e-6, max=0.15)
    wb_dep_den = 1.0 + (C.L_S0 * C.L_S0 * q_sat_i) / (C.CP_D * C.R_V * (t_wb_safe * t_wb_safe))

    # 3e-imm. INP-aware Bigg (1953) / DeMott et al. (2010) heterogeneous immersion freezing (qc -> qi)
    t_imm = torch.clamp(268.15 - temp, min=0.0, max=33.0)
    inp_fac_c = (
        torch.clamp(inp_fac, min=0.05, max=5.0)
        if isinstance(inp_fac, torch.Tensor)
        else min(max(float(inp_fac), 0.05), 5.0)
    )
    k_imm = float(IMM_FREEZE_RATE) * inp_fac_c * torch.expm1(float(IMM_FREEZE_SLOPE) * t_imm)
    imm_mask = (temp < 268.15) & (qc > 1.0e-6)
    dq_imm = torch.where(
        imm_mask,
        (-torch.expm1(-torch.clamp(k_imm * dt, max=10.0))) * qc,
        torch.zeros_like(qc),
    )
    nc_cur = torch.where(
        imm_mask,
        nc_cur * torch.clamp(1.0 - dq_imm / torch.clamp(qc, min=1.0e-12), 0.0, 1.0),
        nc_cur,
    )
    qc = qc - dq_imm
    qi = qi + dq_imm
    ni_inp_cap = torch.clamp((5.0 * torch.exp(0.304 * t_sub) * inp_fac) * inv_rho_safe, min=ni_min, max=ni_max)
    ni_cur = torch.where(
        imm_mask,
        torch.clamp(torch.minimum(ni_cur + dq_imm * 1.0e10, torch.maximum(ni_cur, ni_inp_cap)), min=ni_min, max=ni_max),
        ni_cur,
    )
    dtemp_lat = dtemp_lat + (C.L_F0 / C.CP_D) * dq_imm

    # 3f. Capacitance-aware 2-moment WBF vapor deposition onto cloud ice (T < T_FREEZE, q_v > q_sat,i)
    sup_i = torch.clamp(qv - q_sat_i, min=0.0)
    ni_m3 = torch.clamp(ni_cur * rho_d, min=10.0, max=2.0e6)
    k_wbf = torch.where(
        (temp < C.T_FREEZE) & (qi > 1.0e-8) & (sup_i > 0.0),
        float(K_WBF_COEF) * torch.pow(ni_m3, 0.66666667) * torch.pow(torch.clamp(qi * rho_d, min=1.0e-9), 0.33333334),
        torch.zeros_like(qi),
    )
    dq_wbf = (-torch.expm1(-torch.clamp(k_wbf * dt, max=5.0))) * (sup_i / wb_dep_den)
    qv = qv - dq_wbf
    qi = qi + dq_wbf
    dtemp_lat = dtemp_lat + (C.L_S0 / C.CP_D) * dq_wbf

    temp_mid = torch.clamp(temp + dtemp_lat, min=120.0, max=500.0)

    # 4 & 5. Top-down implicit sedimentation with warm-layer (T > T_FREEZE) melting,
    # in-sedimentation flux-aware rain evaporation / sublimation, and enthalpy conservation
    # AOBA Formulation Eqs. (5.14)-(5.15a); Klemp & Wilhelmson (1978, Eq. 2.14a); Morrison et al. (2005)
    rho_fac = torch.sqrt(torch.clamp(1.2 / rho_safe, min=0.5, max=6.0))
    m_k = torch.clamp(rho_d * dz_4d, min=1.0e-4)
    qv_out = qv.clone()
    qi_out = torch.empty_like(qi)
    qr_out = torch.empty_like(qr)
    qs_out = torch.empty_like(qs)
    qg_out = torch.empty_like(qg)
    ni_out = torch.empty_like(ni_cur)
    nr_out = torch.empty_like(nr_cur)
    ns_out = torch.empty_like(ns_cur)
    ng_out = torch.empty_like(ng_cur)

    fq_i = torch.zeros_like(qi[0])
    fn_i = torch.zeros_like(ni_cur[0])
    fq_r = torch.zeros_like(qr[0])
    fn_r = torch.zeros_like(nr_cur[0])
    fq_s = torch.zeros_like(qs[0])
    fn_s = torch.zeros_like(ns_cur[0])
    fq_g = torch.zeros_like(qg[0])
    fn_g = torch.zeros_like(ng_cur[0])

    q_evap_out = torch.zeros_like(rho_d) if return_q_evap else None

    for k in range(nz - 1, -1, -1):
        rd_k = rho_d[k]
        rd_sk = rho_safe[k]
        dz_k = dz_4d[k]
        mk_k = m_k[k]
        rf_k = rho_fac[k]

        qi_k = qi[k]
        qr_k = qr[k]
        qs_k = qs[k]
        qg_k = qg[k]
        ni_k = ni_cur[k]
        nr_k = nr_cur[k]
        ns_k = ns_cur[k]
        ng_k = ng_cur[k]

        qi_eff = torch.maximum(qi_k, fq_i / (rd_sk * 0.2))
        qr_eff = torch.maximum(qr_k, fq_r / (rd_sk * 3.0))
        qs_eff = torch.maximum(qs_k, fq_s / (rd_sk * 1.0))
        qg_eff = torch.maximum(qg_k, fq_g / (rd_sk * 3.0))

        t_k = temp_mid[k]
        f_habit = 0.75 + 0.25 * torch.sigmoid((t_k - 243.15) / 7.0)
        vi_scale = max(float(_mp.VT_CLOUD_ICE) / 0.35, 0.20) * f_habit
        vr_scale = (float(_mp.A_FALL_RAIN) / 842.0) * ((1000.0 / max(float(_mp.RHO_RAIN), 100.0)) ** 0.14)
        vs_scale = (float(_mp.A_FALL_SNOW) / 4.84) * ((100.0 / max(float(_mp.RHO_SNOW), 20.0)) ** 0.10)
        vg_scale = (float(_mp.A_FALL_GRAUPEL) / 94.5) * ((400.0 / max(float(_mp.RHO_GRAUPEL), 50.0)) ** 0.18)
        vi_k = torch.clamp((0.08 + 0.24 * torch.pow(torch.clamp(qi_eff / 1.0e-4, min=0.0), 0.25)) * vi_scale, min=0.06 * vi_scale, max=0.45 * vi_scale)
        vr_k = torch.clamp(6.5 * vr_scale * torch.pow(torch.clamp(rd_k * qr_eff * 1.0e3, min=1.0e-6), 0.14) * rf_k, min=1.0 * vr_scale, max=9.5 * vr_scale)
        vs_k = torch.clamp(1.1 * vs_scale * torch.pow(torch.clamp(rd_k * qs_eff * 1.0e3, min=1.0e-6), 0.10) * rf_k, min=0.3 * vs_scale, max=2.2 * vs_scale)
        vg_k = torch.clamp(4.2 * vg_scale * torch.pow(torch.clamp(rd_k * qg_eff * 1.0e3, min=1.0e-6), 0.18) * rf_k, min=0.8 * vg_scale, max=8.5 * vg_scale)

        t_abv_k = torch.clamp(t_k - C.T_FREEZE, min=0.0)
        is_mlt_k = t_k > C.T_FREEZE
        tau_ms = torch.maximum(torch.full_like(vs_k, dt), dz_k / vs_k)
        tau_mg = torch.maximum(torch.full_like(vg_k, dt), dz_k / vg_k)
        tau_mi = torch.maximum(torch.full_like(vi_k, dt), dz_k / vi_k)
        f_ms = torch.where(is_mlt_k, -torch.expm1(-torch.clamp(0.025 * t_abv_k * tau_ms, max=10.0)), torch.zeros_like(t_k))
        f_mg = torch.where(is_mlt_k, -torch.expm1(-torch.clamp(0.012 * t_abv_k * tau_mg, max=10.0)), torch.zeros_like(t_k))
        f_mi = torch.where(is_mlt_k, -torch.expm1(-torch.clamp(0.050 * t_abv_k * tau_mi, max=10.0)), torch.zeros_like(t_k))

        dt_over_mk = dt / mk_k
        dq_mlt_raw = (
            f_ms * (qs_k + dt_over_mk * fq_s)
            + f_mg * (qg_k + dt_over_mk * fq_g)
            + f_mi * (qi_k + dt_over_mk * fq_i)
        )
        dq_mlt_cap = torch.clamp((t_k - C.T_FREEZE) * (C.CP_D / C.L_F0), min=0.0)
        m_scale = torch.clamp(dq_mlt_cap / torch.clamp(dq_mlt_raw, min=1.0e-18), max=1.0)
        f_ms = f_ms * m_scale
        f_mg = f_mg * m_scale
        f_mi = f_mi * m_scale

        dq_mlt_real = (
            f_ms * (qs_k + dt_over_mk * fq_s)
            + f_mg * (qg_k + dt_over_mk * fq_g)
            + f_mi * (qi_k + dt_over_mk * fq_i)
        )
        t_k = t_k - (C.L_F0 / C.CP_D) * dq_mlt_real

        # Transfer melted fraction from in-cell frozen + incoming frozen flux to rain/flux before implicit solve
        qr_in_k = qr_k + f_ms * qs_k + f_mg * qg_k + f_mi * qi_k
        nr_in_k = nr_k + f_ms * ns_k + f_mg * ng_k + f_mi * ni_k
        qi_in_k = qi_k * (1.0 - f_mi)
        ni_in_k = ni_k * (1.0 - f_mi)
        qs_in_k = qs_k * (1.0 - f_ms)
        ns_in_k = ns_k * (1.0 - f_ms)
        qg_in_k = qg_k * (1.0 - f_mg)
        ng_in_k = ng_k * (1.0 - f_mg)

        fq_r_in = fq_r + f_ms * fq_s + f_mg * fq_g + f_mi * fq_i
        fn_r_in = fn_r + f_ms * fn_s + f_mg * fn_g + f_mi * fn_i
        fq_i_in = fq_i * (1.0 - f_mi)
        fn_i_in = fn_i * (1.0 - f_mi)
        fq_s_in = fq_s * (1.0 - f_ms)
        fn_s_in = fn_s * (1.0 - f_ms)
        fq_g_in = fq_g * (1.0 - f_mg)
        fn_g_in = fn_g * (1.0 - f_mg)

        den_i = mk_k + dt * rd_k * vi_k
        qi_new = (mk_k * qi_in_k + dt * fq_i_in) / den_i
        ni_new = (mk_k * ni_in_k + dt * fn_i_in) / den_i
        fq_i = rd_k * vi_k * qi_new
        fn_i = rd_k * vi_k * ni_new

        den_r = mk_k + dt * rd_k * vr_k
        qr_star = (mk_k * qr_in_k + dt * fq_r_in) / den_r
        nr_star = (mk_k * nr_in_k + dt * fn_r_in) / den_r
        fq_r_star = rd_k * vr_k * qr_star
        fn_r_star = rd_k * vr_k * nr_star

        den_s = mk_k + dt * rd_k * vs_k
        qs_star = (mk_k * qs_in_k + dt * fq_s_in) / den_s
        ns_star = (mk_k * ns_in_k + dt * fn_s_in) / den_s
        fq_s_star = rd_k * vs_k * qs_star
        fn_s_star = rd_k * vs_k * ns_star

        den_g = mk_k + dt * rd_k * vg_k
        qg_star = (mk_k * qg_in_k + dt * fq_g_in) / den_g
        ng_star = (mk_k * ng_in_k + dt * fn_g_in) / den_g
        fq_g_star = rd_k * vg_k * qg_star
        fn_g_star = rd_k * vg_k * ng_star

        # 5b. Flux-aware sub-cloud rain evaporation & snow/graupel sublimation conserving (m_k q + dt F)
        # AOBA Formulation Eq. (5.15a); Klemp & Wilhelmson (1978, Eq. 2.14a)
        rho_cgs_k = 1.0e-3 * rd_sk
        p_k = pres[k]
        qv_k = qv_out[k]

        qr_avail = qr_in_k + dt_over_mk * fq_r_in
        t_wb_w = torch.clamp(t_k, min=150.0)
        e_sat_wk = C.E_TRIPLE * torch.exp(torch.clamp(17.67 * (t_k - C.T_FREEZE) / torch.clamp(t_k - 29.65, min=20.0), min=-30.0, max=15.0))
        q_sat_wk = torch.clamp(C.EPS_WATER * e_sat_wk / torch.clamp(p_k - e_sat_wk, min=100.0), min=1.0e-6, max=0.15)
        subsat_wk = torch.clamp(q_sat_wk - qv_k, min=0.0)
        dq_wb_wk = subsat_wk / (1.0 + (C.L_V0 * C.L_V0 * q_sat_wk) / (C.CP_D * C.R_V * (t_wb_w * t_wb_w)))
        rho_qr_cgs = torch.clamp(qr_star * (1.0e-3 * rd_k), min=0.0)
        c_vent_r = 1.6 + 124.9 * torch.pow(rho_qr_cgs, 0.2046)
        d_kw_wk = 5.4e5 + 2.55e8 / torch.clamp(p_k * q_sat_wk, min=100.0)
        evap_rate_r = ((subsat_wk / q_sat_wk) * c_vent_r * torch.pow(rho_qr_cgs, 0.525)) / (rho_cgs_k * d_kw_wk)
        k_evap_k = evap_rate_r / torch.clamp(qr_avail, min=1.0e-12)
        dq_ev = torch.minimum((-torch.expm1(-torch.clamp(k_evap_k * dt, max=5.0))) * qr_avail, dq_wb_wk)
        dq_ev = torch.where((qr_avail > 0.0) & (subsat_wk > 0.0), dq_ev, torch.zeros_like(dq_ev))
        f_keep_r = torch.where(
            qr_avail > 1.0e-12,
            torch.clamp(1.0 - dq_ev / torch.clamp(qr_avail, min=1.0e-12), 0.0, 1.0),
            torch.ones_like(qr_avail),
        )
        qr_new = qr_star * f_keep_r
        nr_new = nr_star * f_keep_r
        fq_r = fq_r_star * f_keep_r
        fn_r = fn_r_star * f_keep_r
        qv_k = qv_k + dq_ev
        t_k = torch.clamp(t_k - (C.L_V0 / C.CP_D) * dq_ev, min=120.0, max=500.0)

        t_wb_i = torch.clamp(t_k, min=150.0)
        e_sat_ik = C.E_TRIPLE * torch.exp(torch.clamp(21.875 * (t_k - C.T_FREEZE) / torch.clamp(t_k - 7.66, min=20.0), min=-35.0, max=15.0))
        q_sat_ik = torch.clamp(C.EPS_WATER * e_sat_ik / torch.clamp(p_k - e_sat_ik, min=100.0), min=1.0e-6, max=0.15)
        subsat_ik = torch.clamp(q_sat_ik - qv_k, min=0.0)
        sub_rem_ik = subsat_ik / (1.0 + (C.L_S0 * C.L_S0 * q_sat_ik) / (C.CP_D * C.R_V * (t_wb_i * t_wb_i)))
        d_kw_ik = 5.4e5 + 2.55e8 / torch.clamp(p_k * q_sat_ik, min=100.0)

        qs_avail = qs_in_k + dt_over_mk * fq_s_in
        rho_qs_cgs = torch.clamp(qs_star * (1.0e-3 * rd_k), min=0.0)
        c_vent_s = 1.6 + 124.9 * torch.pow(rho_qs_cgs, 0.2046)
        k_sub_sk = (0.65 * (subsat_ik / q_sat_ik) * c_vent_s * torch.pow(rho_qs_cgs, 0.525)) / (rho_cgs_k * d_kw_ik * torch.clamp(qs_avail, min=1.0e-12))
        dq_ss = torch.minimum((-torch.expm1(-torch.clamp(k_sub_sk * dt, max=5.0))) * qs_avail, sub_rem_ik)
        dq_ss = torch.where((qs_avail > 0.0) & (sub_rem_ik > 0.0), dq_ss, torch.zeros_like(dq_ss))
        f_keep_s = torch.where(
            qs_avail > 1.0e-12,
            torch.clamp(1.0 - dq_ss / torch.clamp(qs_avail, min=1.0e-12), 0.0, 1.0),
            torch.ones_like(qs_avail),
        )
        qs_new = qs_star * f_keep_s
        ns_new = ns_star * f_keep_s
        fq_s = fq_s_star * f_keep_s
        fn_s = fn_s_star * f_keep_s
        qv_k = qv_k + dq_ss
        t_k = torch.clamp(t_k - (C.L_S0 / C.CP_D) * dq_ss, min=120.0, max=500.0)
        sub_rem_ik = torch.clamp(sub_rem_ik - dq_ss, min=0.0)

        qg_avail = qg_in_k + dt_over_mk * fq_g_in
        rho_qg_cgs = torch.clamp(qg_star * (1.0e-3 * rd_k), min=0.0)
        c_vent_g = 1.6 + 124.9 * torch.pow(rho_qg_cgs, 0.2046)
        k_sub_gk = (0.45 * (subsat_ik / q_sat_ik) * c_vent_g * torch.pow(rho_qg_cgs, 0.525)) / (rho_cgs_k * d_kw_ik * torch.clamp(qg_avail, min=1.0e-12))
        dq_sg = torch.minimum((-torch.expm1(-torch.clamp(k_sub_gk * dt, max=5.0))) * qg_avail, sub_rem_ik)
        dq_sg = torch.where((qg_avail > 0.0) & (sub_rem_ik > 0.0), dq_sg, torch.zeros_like(dq_sg))
        f_keep_g = torch.where(
            qg_avail > 1.0e-12,
            torch.clamp(1.0 - dq_sg / torch.clamp(qg_avail, min=1.0e-12), 0.0, 1.0),
            torch.ones_like(qg_avail),
        )
        qg_new = qg_star * f_keep_g
        ng_new = ng_star * f_keep_g
        fq_g = fq_g_star * f_keep_g
        fn_g = fn_g_star * f_keep_g
        qv_k = qv_k + dq_sg
        t_k = torch.clamp(t_k - (C.L_S0 / C.CP_D) * dq_sg, min=120.0, max=500.0)
        if q_evap_out is not None:
            q_evap_out[k] = dq_ev + dq_ss + dq_sg

        qv_out[k] = qv_k
        temp_mid[k] = t_k
        qi_out[k] = qi_new
        qr_out[k] = qr_new
        qs_out[k] = qs_new
        qg_out[k] = qg_new
        ni_out[k] = ni_new
        nr_out[k] = nr_new
        ns_out[k] = ns_new
        ng_out[k] = ng_new

    qv = qv_out
    qi, qr, qs, qg = qi_out, qr_out, qs_out, qg_out
    ni_cur, nr_cur, ns_cur, ng_cur = ni_out, nr_out, ns_out, ng_out
    pr_rain = fq_r
    pr_snow_only = fq_s
    pr_graup = fq_g
    pr_ice = fq_i

    # 6. Final mixed-phase saturation adjustment (with scale-aware lower-tropospheric Smith 1990 subgrid condensation)
    t_li_final = temp_mid - (C.L_V0 * qc + C.L_S0 * qi) / C.CP_D
    qn_final = torch.clamp(qv + qc + qi, min=0.0)
    # Smooth C^0-continuous homogeneous-freezing transition over [233.15, 237.15] K:
    # preserves 100% prognostic supercooled liquid for T >= 237.15 K while removing the 235.15 K cliff.
    w_liq_sa = torch.clamp((temp_mid - 233.15) / 4.0, 0.0, 1.0)
    qsat_liq_chk, _ = _qsat_liquid_only(temp_mid, pres)
    qsat_mix_chk = qsat_mixed_val(temp_mid, pres)
    qsat_chk = w_liq_sa * qsat_liq_chk + (1.0 - w_liq_sa) * qsat_mix_chk
    pi_ex0 = torch.clamp(pi_ex[0:1], min=0.005)
    dex_mp = torch.clamp(pi_ex0 - pi_ex, min=0.0)
    f_lcl_mp = torch.clamp((dex_mp - 0.0025 * pi_ex0) / (0.0055 * pi_ex0), min=0.0, max=1.0)
    f_lcl_mp = f_lcl_mp.clone()
    f_lcl_mp[0] = 0.0
    f_p_sub = torch.clamp((pres - 55000.0) / 25000.0, 0.0, 1.0)
    th_li_final = t_li_final / torch.clamp(pi_ex, min=0.005)
    if nz > 1:
        dz_mid_abv = torch.clamp(0.5 * (dz_4d[1:] + dz_4d[:-1]), min=20.0)
        grad_th_abv = torch.cat(
            [torch.clamp(th_li_final[1:] - th_li_final[:-1], min=0.0) / dz_mid_abv, torch.zeros_like(th_li_final[-1:])],
            dim=0,
        )
    else:
        grad_th_abv = torch.zeros_like(th_li_final)
    f_inv_sub = 1.0 + 10.0 * torch.clamp(grad_th_abv - 0.015, min=0.0, max=0.030)
    f_cold_sub = torch.clamp((t_li_final - 250.15) / 20.0, 0.30, 1.0)
    f_th_sub = torch.clamp((300.0 - th_li_final) / 12.0, 0.04, 1.00) * f_cold_sub
    drh_base = torch.clamp(float(subgrid_drh) * f_lcl_mp * f_p_sub * f_th_sub * f_inv_sub, max=0.20)
    # Decouple Sc inversion grid-scale factor f_scale_mp from base subgrid RH half-width tuning.
    f_scale_mp = min(max((float(dx_m) - 100.0) / 1150.0, 0.0), 1.0)
    if nz >= 3 and f_scale_mp > 0.0:
        rh_chk = torch.clamp(qn_final / torch.clamp(qsat_chk, min=1.0e-7), min=0.0, max=1.5)
        in_mft_mp = (pi_ex <= 0.905 * pi_ex0) & (pi_ex >= 0.815 * pi_ex0)
        w_mft_mp = torch.where(in_mft_mp, m_k, torch.zeros_like(m_k))
        mft_num_s = torch.flip(torch.cumsum(torch.flip(w_mft_mp * rh_chk, dims=[0]), dim=0), dims=[0])
        mft_den_s = torch.flip(torch.cumsum(torch.flip(w_mft_mp, dims=[0]), dim=0), dims=[0])
        rh_mft_s = mft_num_s / torch.clamp(mft_den_s, min=1.0e-6)
        w_dry_mp = torch.where(
            mft_den_s > 1.0e-5,
            torch.clamp((0.58 - rh_mft_s) / 0.24, min=0.0, max=1.0),
            torch.zeros_like(rh_mft_s),
        )
        in_700_mp = (pi_ex <= 0.915 * pi_ex0) & (pi_ex >= 0.885 * pi_ex0)
        w_700_mp = torch.where(in_700_mp, m_k, torch.zeros_like(m_k))
        th700_num_s = torch.flip(torch.cumsum(torch.flip(w_700_mp * th_li_final, dims=[0]), dim=0), dims=[0])
        th700_den_s = torch.flip(torch.cumsum(torch.flip(w_700_mp, dims=[0]), dim=0), dims=[0])
        t700_num_s = torch.flip(torch.cumsum(torch.flip(w_700_mp * t_li_final, dims=[0]), dim=0), dims=[0])
        z_rel_mp = torch.cumsum(dz_4d.expand_as(dex_mp), dim=0) - 0.5 * dz_4d.expand_as(dex_mp)
        z700_num_s = torch.flip(torch.cumsum(torch.flip(w_700_mp * z_rel_mp, dims=[0]), dim=0), dims=[0])
        z_700_mp = z700_num_s / torch.clamp(th700_den_s, min=1.0e-6)
        t_700_mp = torch.clamp(t700_num_s / torch.clamp(th700_den_s, min=1.0e-6), min=180.0, max=320.0)
        t_0_mp = torch.clamp(t_li_final[0:1], min=200.0, max=330.0)
        t_850_mp = 0.5 * (t_0_mp + t_700_mp)
        p_850_mp = 0.85 * pres[0:1]
        es_850_mp = 611.2 * torch.exp(torch.clamp(17.67 * (t_850_mp - C.T_FREEZE) / torch.clamp(t_850_mp - 29.65, min=20.0), -25.0, 12.0))
        qs_850_mp = torch.clamp(C.EPS_WATER * es_850_mp / torch.clamp(p_850_mp - es_850_mp, min=100.0), min=1.0e-7, max=0.10)
        gamma_m_850_mp = (C.GRAVITY / C.CP_D) * (
            1.0
            - (1.0 + (C.L_V0 * qs_850_mp) / (C.R_D * t_850_mp))
            / (1.0 + (C.EPS_WATER * C.L_V0 * C.L_V0 * qs_850_mp) / (C.CP_D * C.R_D * t_850_mp * t_850_mp))
        )
        z_lcl_mp = 125.0 * torch.clamp(
            (t_0_mp * t_0_mp / 5420.0) * (-torch.log(torch.clamp(rh_chk[0:1], min=0.05, max=1.0))),
            min=0.0, max=4000.0,
        )
        q700_num_s = torch.flip(torch.cumsum(torch.flip(w_700_mp * qn_final, dims=[0]), dim=0), dims=[0])
        q_700_mp = q700_num_s / torch.clamp(th700_den_s, min=1.0e-6)
        lts_s = (th700_num_s / torch.clamp(th700_den_s, min=1.0e-6)) - th_li0_mp
        eis_s = lts_s - gamma_m_850_mp * torch.clamp(z_700_mp - z_lcl_mp, min=0.0)
        # Kawai, Koshiro & Webb (2017, J. Climate, 30, 9119-9131, Eq. 3 & Fig. 2b): ECTEI
        ectei_s = eis_s - 0.23 * (C.L_V0 / C.CP_D) * torch.clamp(qn0_mp - q_700_mp, min=0.0)
        w_eis_mp = torch.where(
            th700_den_s > 1.0e-5,
            torch.clamp((ectei_s + 4.5) / 5.2, min=0.0, max=1.0)
            * torch.clamp((eis_s - 0.8) / 2.4, min=0.0, max=1.0)
            * torch.clamp((t_0_mp - 267.15) / 3.5, min=0.0, max=1.0),
            torch.zeros_like(ectei_s),
        )
        dz01_mp = torch.clamp(0.5 * (dz_4d[1:2] + dz_4d[0:1]), min=20.0)
        w_coupled_mp = torch.clamp((0.025 - (th_li_final[1:2] - th_li_final[0:1]) / dz01_mp) / 0.015, min=0.0, max=1.0)
        w_dry_sc_mp = w_dry_mp * torch.sqrt(torch.clamp(w_dry_mp, min=0.0))
        w_sc_mp = is_ocn * f_scale_mp * w_dry_sc_mp * w_eis_mp * w_coupled_mp
        k_mp = torch.arange(nz, device=rho_d.device).view(nz, 1, 1, 1)
        valid_mp = (k_mp >= 1) & (k_mp < (nz - 1))
        wz_mp = torch.where(
            valid_mp,
            torch.clamp((dex_mp - 0.0035 * pi_ex0) / (0.0045 * pi_ex0), min=0.0, max=1.0)
            * torch.clamp((0.070 * pi_ex0 - dex_mp) / (0.016 * pi_ex0), min=0.0, max=1.0),
            torch.zeros_like(dex_mp),
        )
        dz_cap_mp = torch.where(
            dex_mp <= 0.074 * pi_ex0,
            torch.clamp(dz_4d.expand_as(dex_mp), min=0.0, max=2000.0),
            torch.zeros_like(dex_mp),
        )
        z_cap_mp = torch.clamp(torch.cumsum(dz_cap_mp, dim=0) - dz_cap_mp, min=0.0, max=14000.0)
        stab_abv_mp = torch.clamp(grad_th_abv - grad_pbl0_mp, min=0.0)
        suf_cap_mp = torch.flip(
            torch.cummax(torch.flip((wz_mp * stab_abv_mp) * torch.exp(-z_cap_mp / 450.0), dims=[0]), dim=0).values,
            dims=[0],
        )
        cap_here_mp = torch.where(valid_mp, suf_cap_mp * torch.exp(z_cap_mp / 450.0), torch.zeros_like(dex_mp))
        w_liq_top_mp = torch.clamp((t_li_final - 248.15) / 12.0, min=0.0, max=1.0)
        drh_sc = wz_mp * w_liq_top_mp * w_sc_mp * torch.clamp(68.0 * torch.clamp(cap_here_mp - 0.0018, min=0.0), max=0.30)
        drh_4d = torch.clamp(drh_base + drh_sc, max=0.34)
    else:
        drh_4d = drh_base
    need_adj = (
        (qc > 0.0)
        | (qi > 0.0)
        | (qv > (1.0 - drh_4d) * qsat_chk)
        | ((temp_mid - temp).abs() > 0.0)
        | ((qv - qv_pos0).abs() > 1.0e-12)
    )
    qc_pre_sa = qc
    qi_pre_sa = qi

    # Smooth C^0-continuous homogeneous-freezing blend over [233.15, 237.15] K:
    # - w_liq_sa == 1 (T >= 237.15 K): pure liquid Smith (1990) adjustment on qv + qc holding prognostic qi fixed.
    # - w_liq_sa == 0 (T <= 233.15 K): pure ice/mixed Smith (1990) adjustment on qn_final.
    # - 0 < w_liq_sa < 1: linear blend of (qv, qc, qi) conserving qn and reconstructing temp from conserved T_li.
    t_l_final = temp_mid - (C.L_V0 * qc) / C.CP_D
    qn_liq = torch.clamp(qv + qc, min=0.0)
    temp_sa_l, qv_sa_l, qc_sa_l, _ = _saturation_adjustment_smith1990(
        t_l_final, pres, qn_liq, drh_4d, liquid_only=True
    )
    t_wb_sa = torch.clamp(temp_sa_l, min=150.0)
    e_sat_i_sa = C.E_TRIPLE * torch.exp(torch.clamp(21.875 * (temp_sa_l - C.T_FREEZE) / torch.clamp(temp_sa_l - 7.66, min=20.0), min=-35.0, max=15.0))
    q_sat_i_sa = torch.clamp(C.EPS_WATER * e_sat_i_sa / torch.clamp(pres - e_sat_i_sa, min=100.0), min=1.0e-6, max=0.15)
    q_sub_tgt = (1.0 - drh_4d) * q_sat_i_sa
    wb_den_sa = 1.0 + (C.L_S0 * C.L_S0 * q_sat_i_sa) / (C.CP_D * C.R_V * (t_wb_sa * t_wb_sa))
    dq_sub_i = torch.where(
        (qc_sa_l <= 1.0e-12) & (qi > 0.0) & (qv_sa_l < q_sub_tgt),
        torch.minimum(qi, torch.clamp((q_sub_tgt - qv_sa_l) / wb_den_sa, min=0.0)),
        torch.zeros_like(qi),
    )
    qi_sa_l = qi - dq_sub_i
    qv_sa_l = qv_sa_l + dq_sub_i
    temp_sa_l = temp_sa_l - (C.L_S0 / C.CP_D) * dq_sub_i

    temp_sa_m, qv_sa_m, qc_sa_m, qi_sa_m = _saturation_adjustment_smith1990(
        t_li_final, pres, qn_final, drh_4d, liquid_only=False
    )

    qv_sa = torch.where(w_liq_sa >= 1.0, qv_sa_l, torch.where(w_liq_sa <= 0.0, qv_sa_m, w_liq_sa * qv_sa_l + (1.0 - w_liq_sa) * qv_sa_m))
    qc_sa = torch.where(w_liq_sa >= 1.0, qc_sa_l, torch.where(w_liq_sa <= 0.0, qc_sa_m, w_liq_sa * qc_sa_l + (1.0 - w_liq_sa) * qc_sa_m))
    qi_sa = torch.where(w_liq_sa >= 1.0, qi_sa_l, torch.where(w_liq_sa <= 0.0, qi_sa_m, w_liq_sa * qi_sa_l + (1.0 - w_liq_sa) * qi_sa_m))
    temp_sa = torch.where(
        w_liq_sa >= 1.0,
        temp_sa_l,
        torch.where(w_liq_sa <= 0.0, temp_sa_m, t_li_final + (C.L_V0 * qc_sa + C.L_S0 * qi_sa) / C.CP_D),
    )

    temp_new = torch.clamp(torch.where(need_adj, temp_sa, temp_mid), min=120.0, max=500.0)
    qv = torch.where(need_adj, qv_sa, qv)
    qc = torch.where(need_adj, qc_sa, qc)
    qi = torch.where(need_adj, qi_sa, qi)

    theta_upd = torch.clamp((temp_new / torch.clamp(pi_ex, min=0.005)) * (1.0 + C.RV_OVER_RD * qv), min=150.0, max=50000.0)
    theta_new = torch.where(need_adj, theta_upd, theta_m)

    # Activate newly condensed cloud droplets and ice crystals proportionally onto n_c, n_i
    # AOBA Formulation Eq. (5.15a); Morrison et al. (2005)
    f_new_c = torch.clamp((qc - qc_pre_sa) / torch.clamp(qc, min=1.0e-12), 0.0, 1.0)
    nc_act = nc_cur + f_new_c * torch.clamp(nc_tgt_raw - nc_cur, min=0.0)
    nc_cur = torch.where(
        qc > 1.0e-7,
        torch.clamp(torch.where(qc > qc_pre_sa + 1.0e-9, nc_act, nc_cur), min=nc_min, max=nc_max),
        torch.zeros_like(nc_cur),
    )
    f_new_i = torch.clamp((qi - qi_pre_sa) / torch.clamp(qi, min=1.0e-12), 0.0, 1.0)
    ni_act = ni_cur + f_new_i * torch.clamp(ni_tgt_raw - ni_cur, min=0.0)
    ni_cur = torch.where(
        qi > 1.0e-10,
        torch.clamp(torch.where(qi > qi_pre_sa + 1.0e-9, ni_act, ni_cur), min=ni_min, max=ni_max),
        torch.zeros_like(ni_cur),
    )
    nr_cur = torch.where(qr > 1.0e-10, torch.clamp(nr_cur, min=1.0, max=1.0e6), torch.zeros_like(nr_cur))
    ns_cur = torch.where(qs > 1.0e-10, torch.clamp(ns_cur, min=1.0, max=1.0e6), torch.zeros_like(ns_cur))
    ng_cur = torch.where(qg > 1.0e-10, torch.clamp(ng_cur, min=1.0, max=1.0e5), torch.zeros_like(ng_cur))

    out_mp: tuple[torch.Tensor, ...] = (
        theta_new, qv, qc, qi, qr, qs, qg,
        nc_cur, ni_cur, nr_cur, ns_cur, ng_cur,
        pr_rain, pr_snow_only + pr_graup + pr_ice,
    )
    if return_q_prod:
        # AOBA Formulation Eq. (8.14f); Siebesma & Cuijpers (1995): cloud-to-precip conversion only
        q_prod = dq_c2r + dq_i2s + dq_accri + dq_c2g
        out_mp = out_mp + (q_prod,)
    if q_evap_out is not None:
        # AOBA Formulation Eq. (8.14f): rain evaporation + snow/graupel sublimation
        out_mp = out_mp + (q_evap_out,)
    return out_mp
