"""GPU-native CFMIP/COSP2-equivalent satellite simulator for AOBA (`AOBA-COSP2`).

Implements fully vectorized PyTorch forward models for three flagship CFMIP observational
simulators with zero loops over grid columns, subcolumns, or histogram bins:
1. **CALIPSO-GOCCP 532 nm Lidar** (Chepfer et al., 2008; Cesana & Chepfer, 2013;
   Guzman et al., 2017): attenuated molecular + cloud backscatter, scattering ratio `SR`,
   lidar opacity attenuation masking (`tau_eff >= 3.0`), low/mid/high/total cloud cover,
   liquid/ice phase separation, and opaque/thin cloud cover + `zopaque`.
2. **ISCCP & MODIS 7x7 (`CTP x tau`) Joint Histograms & Retrievals** (Klein & Jakob, 1999;
   Pincus et al., 2012): vectorized 10.5 um Planck brightness-temperature cloud-top pressure
   (`CTP_isccp`), optical-depth-weighted top pressure (`CTP_modis`), `7 x 7` joint histograms
   (`clisccp`, `clmodis`), and liquid/ice-top retrievals (`lwp_modis`, `iwp_modis`, `tau_modis`).
3. **CloudSat 94 GHz Radar Simulator** (Haynes et al., 2007): Rayleigh + 94 GHz Mie roll-off
   reflectivity factor `Z_e` across cloud liquid/ice/rain/snow/graupel with two-way
   attenuation, global/domain `15 x 15` (`alt15 x dbze15`) CFAD (`cfadDbze94`), and
   radar cloud cover (`cltcloudsat`, `dBZ > -28`).

All functions run under `@torch.no_grad()` on `cuda`, `mps`, or `cpu`, chunked over host
columns (`col_chunk = 8192`) so peak temporary memory remains compact even at `AG6`/`AG8`.
"""

from __future__ import annotations

import math
from typing import Any

import torch

# Standard CFMIP/ISCCP/MODIS 7 pressure bins [hPa] (top to bottom)
COSP_CTP7_EDGES_HPA: tuple[float, ...] = (0.0, 180.0, 310.0, 440.0, 560.0, 680.0, 800.0, 1100.0)
COSP_CTP7_MID_HPA: tuple[float, ...] = (90.0, 245.0, 375.0, 500.0, 620.0, 740.0, 900.0)

# Standard CFMIP/ISCCP/MODIS 7 visible optical depth bins [-]
COSP_TAU7_EDGES: tuple[float, ...] = (0.0, 0.3, 1.3, 3.6, 9.4, 23.0, 60.0, 1.0e6)
COSP_TAU7_MID: tuple[float, ...] = (0.15, 0.8, 2.45, 6.5, 16.2, 41.5, 100.0)

# Standard CloudSat 94 GHz CFAD bins: 15 reflectivity bins [dBZ] & 15 altitude bins [m]
COSP_DBZE15_EDGES: tuple[float, ...] = (
    -50.0, -45.0, -40.0, -35.0, -30.0, -25.0, -20.0, -15.0,
    -10.0, -5.0, 0.0, 5.0, 10.0, 15.0, 20.0, 25.0,
)
COSP_DBZE15_MID: tuple[float, ...] = tuple(
    0.5 * (COSP_DBZE15_EDGES[i] + COSP_DBZE15_EDGES[i + 1]) for i in range(15)
)
COSP_ALT15_EDGES_M: tuple[float, ...] = (
    0.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 6000.0, 7000.0,
    8000.0, 9000.0, 10000.0, 12000.0, 14000.0, 16000.0, 18000.0, 20000.0,
)
COSP_ALT15_MID_M: tuple[float, ...] = tuple(
    0.5 * (COSP_ALT15_EDGES_M[i] + COSP_ALT15_EDGES_M[i + 1]) for i in range(15)
)

# Physical constants for 532 nm lidar, 10.5 um IR, and 94 GHz radar
_LIDAR_BETA_MOL_COEFF: float = 4.52e-9          # 532 nm Rayleigh: sigma_bs / k_B [m^-1 sr^-1 K Pa^-1] (~1.59e-6 at 1013 hPa, 288 K)
_LIDAR_LR_MOL: float = 8.0 * math.pi / 3.0       # Rayleigh lidar ratio [sr]
_LIDAR_LR_LIQ: float = 18.6                      # Liquid cloud lidar ratio [sr] (Chepfer et al., 2008)
_LIDAR_LR_ICE: float = 25.0                      # Ice cloud lidar ratio [sr] (Chepfer et al., 2008)
_LIDAR_ETA: float = 0.70                         # Multiple-scattering factor [-] (CALIPSO 532 nm)
_LIDAR_SR_THRESH: float = 5.0                    # GOCCP cloud detection scattering ratio threshold
_LIDAR_TAU_OPAQ: float = 3.0                     # Effective particulate OD attenuation / opacity threshold
_IR_C2_OVER_LAMBDA_K: float = 1370.26            # hc / (k_B * 10.5 um) [K]
_RHO_LIQ: float = 1000.0                         # [kg m^-3]
_RHO_ICE: float = 917.0                          # [kg m^-3]
_RADAR_DBZ_THRESH: float = -28.0                 # CloudSat detection threshold [dBZ]
_RADAR_D_MIE_M: float = 1.4e-3                   # 94 GHz Mie roll-off diameter scale [m]

COSP_2D_VARS: tuple[str, ...] = (
    "cllcalipso", "clmcalipso", "clhcalipso", "cltcalipso",
    "cllcalipso_liq", "cllcalipso_ice",
    "clmcalipso_liq", "clmcalipso_ice",
    "clhcalipso_liq", "clhcalipso_ice",
    "cltcalipso_liq", "cltcalipso_ice",
    "cltcalipso_opaque", "cltcalipso_thin", "zopaque",
    "cltmodis", "cllmodis", "clmmodis", "clhmodis",
    "lwp_modis", "iwp_modis", "tau_modis",
    "cltcloudsat",
)


def _layer_trans_factor(dtau: torch.Tensor) -> torch.Tensor:
    """Overflow-free `(1 - exp(-dtau)) / dtau` with exact Taylor limit `1 - 0.5*dtau`."""
    safe_d = torch.clamp(dtau, min=1.0e-4)
    exact = -torch.expm1(-safe_d) / safe_d
    taylor = 1.0 - 0.5 * dtau + (1.0 / 6.0) * dtau * dtau
    return torch.where(dtau < 1.0e-4, taylor, exact)


def _planck_10p5(temp_k: torch.Tensor) -> torch.Tensor:
    """Normalized Planck radiance at 10.5 um: `1 / (exp(1370.26 / T) - 1)`."""
    x = torch.clamp(_IR_C2_OVER_LAMBDA_K / torch.clamp(temp_k, min=120.0, max=400.0), min=1.0e-4, max=50.0)
    return 1.0 / torch.clamp(torch.expm1(x), min=1.0e-12)


def _inv_planck_10p5(rad: torch.Tensor) -> torch.Tensor:
    """Inverse normalized Planck function at 10.5 um returning brightness temperature [K]."""
    r_safe = torch.clamp(rad, min=1.0e-12)
    return torch.clamp(_IR_C2_OVER_LAMBDA_K / torch.log1p(1.0 / r_safe), min=120.0, max=400.0)


@torch.no_grad()
def build_cosp_subcolumns(
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    *,
    q_r: torch.Tensor | None = None,
    q_s: torch.Tensor | None = None,
    q_g: torch.Tensor | None = None,
    f_cld: torch.Tensor | None = None,
    n_sub: int = 20,
    cloud_sw_inhomog: float = 0.70,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build `[nz, n_sub, nc]` subcolumn hydrometeor arrays (zero loops over `n_sub`/`nc`).

    - When native 3D CRM columns exist (`q_c.shape == [nz, nc, ny, nx]` with `ny*nx > 1`),
      uniformly strides real CRM subcolumns without copying all 576 columns.
    - When running on student/host columns (`ny*nx == 1` or 2D `[nz, nc]`), runs fully
      vectorized deterministic quasi-Monte-Carlo maximum-random overlap SCOPS (Klein & Jakob,
      1999) in a single top-down `k` sweep across `[n_sub, nc]`.
    """
    dev = q_c.device
    dtype = q_c.dtype

    if q_c.ndim == 4:
        nz, nc, ny, nx = q_c.shape
        n_raw = ny * nx
    else:
        nz, nc = q_c.shape
        n_raw = 1

    def _flat(t: torch.Tensor | None) -> torch.Tensor:
        if t is None:
            return torch.zeros((nz, nc, n_raw), device=dev, dtype=dtype)
        return t.reshape(nz, nc, n_raw) if t.ndim == 4 else t.unsqueeze(-1).expand(nz, nc, n_raw)

    if n_raw > 1:
        n_use = min(int(n_sub), n_raw)
        if n_raw == n_use:
            idx = torch.arange(n_raw, device=dev)
        else:
            idx = torch.linspace(0, n_raw - 1, steps=n_use, device=dev).round().long()
        qc_s = _flat(q_c).index_select(2, idx).permute(0, 2, 1).contiguous()
        qi_s = _flat(q_i).index_select(2, idx).permute(0, 2, 1).contiguous()
        qr_s = _flat(q_r).index_select(2, idx).permute(0, 2, 1).contiguous()
        qs_s = _flat(q_s).index_select(2, idx).permute(0, 2, 1).contiguous()
        qg_s = _flat(q_g).index_select(2, idx).permute(0, 2, 1).contiguous()
        return qc_s, qi_s, qr_s, qs_s, qg_s

    # Student / host-column vectorized max-random SCOPS overlap [nz, n_sub, nc]
    qc_m = q_c.reshape(nz, nc)
    qi_m = q_i.reshape(nz, nc)
    qr_m = q_r.reshape(nz, nc) if q_r is not None else torch.zeros_like(qc_m)
    qs_m = q_s.reshape(nz, nc) if q_s is not None else torch.zeros_like(qc_m)
    qg_m = q_g.reshape(nz, nc) if q_g is not None else torch.zeros_like(qc_m)

    if f_cld is not None:
        fc = torch.clamp(f_cld[:nz, :nc], 0.0, 1.0)
    else:
        # Infer binary-smooth cloud fraction proxy if absent
        q_tot = qc_m + qi_m
        fc = torch.where(q_tot > 1.0e-7, torch.ones_like(q_tot), torch.zeros_like(q_tot))

    inv_fc = torch.where(fc > 1.0e-4, 1.0 / torch.clamp(fc, min=1.0e-4), torch.zeros_like(fc))
    ns = int(max(n_sub, 1))
    # Mean-preserving subcolumn condensate scaling tied to `cloud_sw_inhomog` (chi in (0, 1])
    s_idx = torch.arange(ns, device=dev, dtype=dtype)
    r_base = (s_idx + 0.5) / float(ns)  # [ns]
    chi = float(min(max(cloud_sw_inhomog, 0.25), 1.0))
    # Symmetric positive multiplicative factor with exact unit mean over subcolumns
    amp = math.sqrt(max(0.0, (1.0 / (chi * chi)) - 1.0)) * 0.45
    amp = min(amp, 0.85)
    inhom_w = 1.0 + amp * (2.0 * r_base - 1.0)  # mean == 1.0
    inhom_w = (inhom_w / inhom_w.mean()).view(ns, 1)

    mask_sub = torch.zeros((nz, ns, nc), device=dev, dtype=dtype)
    r_cur = r_base.view(ns, 1).expand(ns, nc).clone()
    f_prev = torch.zeros(nc, device=dev, dtype=dtype)
    # Single top-down k sweep (fully vectorized across [n_sub, nc])
    # Exact max-random SCOPS overlap: new cloud fraction draws uniformly inside [f_prev, 1)
    # so realized subcolumn cloud fraction matches f_k without colliding with existing cloud.
    for k in range(nz - 1, -1, -1):
        fk = fc[k]
        fp_u = f_prev.unsqueeze(0)
        u_norm = torch.clamp((r_cur - fp_u) / torch.clamp(1.0 - fp_u, min=1.0e-6), 0.0, 1.0 - 1.0e-7)
        u_ind = torch.frac(u_norm + 0.61803399 * float(k + 1))
        r_ind = fp_u + (1.0 - fp_u) * u_ind
        r_cur = torch.where(
            fk.unsqueeze(0) <= fp_u,
            r_cur,
            torch.where(r_cur <= fp_u, r_cur, r_ind),
        )
        mask_sub[k] = (r_cur < fk.unsqueeze(0)).to(dtype)
        f_prev = fk

    qc_in = (qc_m * inv_fc).unsqueeze(1) * inhom_w.unsqueeze(0)
    qi_in = (qi_m * inv_fc).unsqueeze(1) * inhom_w.unsqueeze(0)
    qc_s = qc_in * mask_sub
    qi_s = qi_in * mask_sub
    # Precipitation covers column where rain/snow exists (mild subcolumn concentration matching clouds)
    p_mask = torch.where(fc.unsqueeze(1) > 0.01, mask_sub, torch.ones_like(mask_sub))
    p_norm = torch.clamp(p_mask.mean(dim=1, keepdim=True), min=1.0 / float(ns))
    qr_s = (qr_m.unsqueeze(1) * p_mask) / p_norm
    qs_s = (qs_m.unsqueeze(1) * p_mask) / p_norm
    qg_s = (qg_m.unsqueeze(1) * p_mask) / p_norm
    return qc_s, qi_s, qr_s, qs_s, qg_s


@torch.no_grad()
def _compute_extinction_and_backscatter_td(
    pres_td: torch.Tensor,
    temp_td: torch.Tensor,
    rho_td: torch.Tensor,
    dz_td: torch.Tensor,
    qc_td: torch.Tensor,
    qi_td: torch.Tensor,
    qs_td: torch.Tensor,
    re_liq_m: float | torch.Tensor,
    re_ice_m: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute top-down optical extinction `[m^-1]` and molecular/cloud backscatter `[m^-1 sr^-1]`.

    Inputs:
      pres_td, temp_td, rho_td, dz_td: `[nz, nc]`
      qc_td, qi_td, qs_td: `[nz, n_sub, nc]`
    """
    beta_mol = _LIDAR_BETA_MOL_COEFF * (pres_td / torch.clamp(temp_td, min=120.0))  # [nz, nc]
    alpha_mol = _LIDAR_LR_MOL * beta_mol                                            # [nz, nc]

    rho_3 = rho_td.unsqueeze(1)
    dz_3 = dz_td.unsqueeze(1)
    from aoba import constants as C
    re_l_eff = torch.clamp(re_liq_m.unsqueeze(1), min=2.0e-6) if isinstance(re_liq_m, torch.Tensor) else max(re_liq_m, 2.0e-6)
    re_i_eff = torch.clamp(re_ice_m.unsqueeze(1), min=5.0e-6) if isinstance(re_ice_m, torch.Tensor) else max(re_ice_m, 5.0e-6)
    alpha_liq = 1.5 * (rho_3 * qc_td) / (_RHO_LIQ * re_l_eff)
    alpha_ice = 1.5 * (rho_3 * qi_td) / (_RHO_ICE * re_i_eff) + 6.5 * float(C.RAD_SNOW_OPT_FRAC) * (rho_3 * qs_td)
    beta_liq = alpha_liq / _LIDAR_LR_LIQ
    beta_ice = alpha_ice / _LIDAR_LR_ICE
    tau_liq = alpha_liq * dz_3
    tau_ice = alpha_ice * dz_3
    return alpha_mol, beta_mol, beta_liq, beta_ice, tau_liq, tau_ice


@torch.no_grad()
def simulate_calipso_goccp(
    pres_td: torch.Tensor,
    z_td: torch.Tensor,
    alpha_mol: torch.Tensor,
    beta_mol: torch.Tensor,
    beta_liq: torch.Tensor,
    beta_ice: torch.Tensor,
    tau_liq: torch.Tensor,
    tau_ice: torch.Tensor,
    dz_td: torch.Tensor,
) -> dict[str, torch.Tensor]:
    """CALIPSO-GOCCP 532 nm lidar simulator (Chepfer et al., 2008; Cesana & Chepfer, 2013; Guzman et al., 2017)."""
    nz, ns, nc = beta_liq.shape
    dtype = beta_liq.dtype

    dtau_mol = (alpha_mol * dz_td).unsqueeze(1)               # [nz, 1, nc]
    dtau_part = tau_liq + tau_ice                             # [nz, ns, nc]
    dtau_part_eff = _LIDAR_ETA * dtau_part
    dtau_tot_eff = dtau_mol + dtau_part_eff

    # Cumulative two-way optical depth strictly ABOVE each layer top
    tau_mol_abv = torch.cumsum(dtau_mol, dim=0) - dtau_mol
    tau_part_abv = torch.cumsum(dtau_part, dim=0) - dtau_part
    tau_part_eff_abv = _LIDAR_ETA * tau_part_abv
    tau_tot_eff_abv = tau_mol_abv + tau_part_eff_abv

    # Layer-mean attenuated backscatter using overflow-free `(1 - exp(-2*dtau)) / (2*dtau)`
    trans_mol = torch.exp(-2.0 * tau_mol_abv) * _layer_trans_factor(2.0 * dtau_mol)
    trans_tot = torch.exp(-2.0 * tau_tot_eff_abv) * _layer_trans_factor(2.0 * dtau_tot_eff)
    atb_mol = beta_mol.unsqueeze(1) * trans_mol
    atb_tot = (beta_mol.unsqueeze(1) + beta_liq + beta_ice) * trans_tot

    sr = atb_tot / torch.clamp(atb_mol, min=1.0e-18)
    # GOCCP detects cloud when SR > 5 and lidar signal is not fully attenuated above
    det = (sr > _LIDAR_SR_THRESH) & (tau_part_eff_abv < _LIDAR_TAU_OPAQ)
    det_liq = det & (beta_liq >= beta_ice)
    det_ice = det & (beta_ice > beta_liq)

    p3 = pres_td.unsqueeze(1)
    is_low = p3 > 68000.0
    is_mid = (p3 >= 44000.0) & (p3 <= 68000.0)
    is_high = p3 < 44000.0

    def _band_pct(m: torch.Tensor) -> torch.Tensor:
        return m.any(dim=0).to(dtype).mean(dim=0) * 100.0

    # Opacity diagnostics (Guzman et al., 2017): cumulative particulate OD >= 3.0
    tau_part_cum_bot = torch.cumsum(dtau_part, dim=0)
    is_opaq = tau_part_cum_bot[-1] >= _LIDAR_TAU_OPAQ  # [ns, nc]
    is_det_col = det.any(dim=0)
    is_thin = is_det_col & (~is_opaq)

    # First layer from TOA where cumulative particulate tau reaches 3.0
    ge_op = tau_part_cum_bot >= _LIDAR_TAU_OPAQ
    first_idx = torch.argmax(ge_op.to(torch.int64), dim=0)  # [ns, nc]
    z_op_sub = torch.gather(z_td.unsqueeze(1).expand(nz, ns, nc), 0, first_idx.unsqueeze(0)).squeeze(0)
    op_f = is_opaq.to(dtype)
    op_cnt = op_f.sum(dim=0)
    z_op_mean = torch.where(op_cnt > 0.0, (z_op_sub * op_f).sum(dim=0) / torch.clamp(op_cnt, min=1.0), torch.zeros(nc, device=beta_liq.device, dtype=dtype))

    return {
        "cllcalipso": _band_pct(det & is_low),
        "clmcalipso": _band_pct(det & is_mid),
        "clhcalipso": _band_pct(det & is_high),
        "cltcalipso": is_det_col.to(dtype).mean(dim=0) * 100.0,
        "cllcalipso_liq": _band_pct(det_liq & is_low),
        "cllcalipso_ice": _band_pct(det_ice & is_low),
        "clmcalipso_liq": _band_pct(det_liq & is_mid),
        "clmcalipso_ice": _band_pct(det_ice & is_mid),
        "clhcalipso_liq": _band_pct(det_liq & is_high),
        "clhcalipso_ice": _band_pct(det_ice & is_high),
        "cltcalipso_liq": det_liq.any(dim=0).to(dtype).mean(dim=0) * 100.0,
        "cltcalipso_ice": det_ice.any(dim=0).to(dtype).mean(dim=0) * 100.0,
        "cltcalipso_opaque": op_f.mean(dim=0) * 100.0,
        "cltcalipso_thin": is_thin.to(dtype).mean(dim=0) * 100.0,
        "zopaque": z_op_mean,
        "_zopaque_valid": (op_cnt > 0.0).to(dtype),
    }


@torch.no_grad()
def simulate_isccp_modis(
    pres_td: torch.Tensor,
    temp_td: torch.Tensor,
    t_sfc: torch.Tensor,
    rho_td: torch.Tensor,
    dz_td: torch.Tensor,
    qc_td: torch.Tensor,
    qi_td: torch.Tensor,
    tau_liq_td: torch.Tensor,
    tau_ice_td: torch.Tensor,
    *,
    qs_td: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Vectorized ISCCP & MODIS 7x7 (`CTP x tau`) joint histograms and cloud-top retrievals."""
    nz, ns, nc = tau_liq_td.shape
    dev = tau_liq_td.device
    dtype = tau_liq_td.dtype

    tau_vis_k = tau_liq_td + tau_ice_td                     # [nz, ns, nc]
    tau_vis_tot = tau_vis_k.sum(dim=0)                      # [ns, nc]
    tau_ir_k = 0.47 * tau_liq_td + 0.50 * tau_ice_td
    tau_ir_abv = torch.cumsum(tau_ir_k, dim=0) - tau_ir_k
    emiss_k = -torch.expm1(-tau_ir_k)
    trans_abv = torch.exp(-tau_ir_abv)
    b_k = _planck_10p5(temp_td).unsqueeze(1)                # [nz, 1, nc]
    b_sfc = _planck_10p5(t_sfc).unsqueeze(0)                # [1, nc]
    rad_toa = (trans_abv * emiss_k * b_k).sum(dim=0) + torch.exp(-tau_ir_k.sum(dim=0)) * b_sfc
    t_eq = _inv_planck_10p5(rad_toa)                        # [ns, nc]

    # ISCCP equivalent cloud-top pressure: first level from cold-point tropopause downward where T >= T_eq
    trop_mask = pres_td >= 5000.0
    has_trop = trop_mask.any(dim=0, keepdim=True)
    t_for_trop = torch.where(trop_mask | (~has_trop), temp_td, torch.full_like(temp_td, 1.0e9))
    k_trop = torch.argmin(t_for_trop, dim=0)  # [nc]
    k_idx = torch.arange(nz, device=dev, dtype=torch.int64).view(nz, 1, 1)
    in_trop = k_idx >= k_trop.view(1, 1, nc)
    t_ge = in_trop & (temp_td.unsqueeze(1) >= t_eq.unsqueeze(0))
    idx_isccp = torch.where(
        t_ge.any(dim=0),
        torch.argmax(t_ge.to(torch.int64), dim=0),
        torch.full((ns, nc), nz - 1, device=dev, dtype=torch.int64),
    )
    p3 = pres_td.unsqueeze(1).expand(nz, ns, nc)
    ctp_isccp_hpa = torch.gather(p3, 0, idx_isccp.unsqueeze(0)).squeeze(0) * 0.01  # [ns, nc]

    # MODIS optical-depth-weighted top pressure: level where tau_vis_cum >= 1.0 (or centroid if thin)
    tau_vis_cum = torch.cumsum(tau_vis_k, dim=0)
    ge1 = tau_vis_cum >= 1.0
    p_tau1 = torch.gather(p3, 0, torch.argmax(ge1.to(torch.int64), dim=0).unsqueeze(0)).squeeze(0)
    p_cent = (p3 * tau_vis_k).sum(dim=0) / torch.clamp(tau_vis_tot, min=1.0e-6)
    ctp_modis_hpa = torch.where(ge1.any(dim=0), p_tau1, p_cent) * 0.01

    # Cloud-top phase evaluated at MODIS sensing layer (tau_vis_cum >= 1.0 or optical centroid layer)
    idx_top = torch.where(
        ge1.any(dim=0),
        torch.argmax(ge1.to(torch.int64), dim=0),
        torch.argmax(tau_vis_k, dim=0),
    )
    tl_top = torch.gather(tau_liq_td, 0, idx_top.unsqueeze(0)).squeeze(0)
    ti_top = torch.gather(tau_ice_td, 0, idx_top.unsqueeze(0)).squeeze(0)
    is_liq_top = tl_top >= ti_top

    # Vectorized 7x7 histogram binning via single scatter_add_
    p_edges = torch.tensor(COSP_CTP7_EDGES_HPA, device=dev, dtype=dtype)
    t_edges = torch.tensor(COSP_TAU7_EDGES, device=dev, dtype=dtype)

    def _hist7x7(ctp_hpa: torch.Tensor, tau_tot: torch.Tensor, valid_mask: torch.Tensor) -> torch.Tensor:
        pb = torch.bucketize(torch.clamp(ctp_hpa, min=1.0, max=1099.0), p_edges[1:-1]).clamp(0, 6)
        tb = torch.bucketize(torch.clamp(tau_tot, min=0.0, max=9.9e5), t_edges[1:-1]).clamp(0, 6)
        bin_idx = pb * 7 + tb  # [ns, nc] in 0..48
        # Flatten as col * 49 + bin_idx so a single 1D scatter_add_ fills [nc, 49]
        col_off = torch.arange(nc, device=dev, dtype=torch.int64).unsqueeze(0) * 49
        flat_idx = (col_off + bin_idx).reshape(-1)
        weights = valid_mask.to(dtype).reshape(-1) * (100.0 / float(ns))
        hist = torch.zeros(nc * 49, device=dev, dtype=dtype)
        hist.scatter_add_(0, flat_idx, weights)
        return hist.view(nc, 7, 7).permute(1, 2, 0).contiguous()  # [7, 7, nc]

    is_isccp = tau_vis_tot > 0.0
    is_modis = tau_vis_tot > 0.30
    clisccp = _hist7x7(ctp_isccp_hpa, tau_vis_tot, is_isccp)
    clmodis = _hist7x7(ctp_modis_hpa, tau_vis_tot, is_modis)

    # MODIS summary covers & cloud-top-phase LWP / IWP retrievals (rain excluded)
    mod_f = is_modis.to(dtype)
    mod_cnt = mod_f.sum(dim=0)
    liq_m = is_modis & is_liq_top
    ice_m = is_modis & (~is_liq_top)
    from aoba import constants as C
    rho_dz = (rho_td * dz_td).unsqueeze(1)
    lwp_col = (rho_dz * qc_td).sum(dim=0)
    qi_opt = qi_td + (float(C.RAD_SNOW_OPT_FRAC) * qs_td if qs_td is not None else 0.0)
    iwp_col = (rho_dz * qi_opt).sum(dim=0)
    liq_cnt = liq_m.to(dtype).sum(dim=0)
    ice_cnt = ice_m.to(dtype).sum(dim=0)

    return {
        "clisccp": clisccp,
        "clmodis": clmodis,
        "cltmodis": mod_f.mean(dim=0) * 100.0,
        "clhmodis": (is_modis & (ctp_modis_hpa < 440.0)).to(dtype).mean(dim=0) * 100.0,
        "clmmodis": (is_modis & (ctp_modis_hpa >= 440.0) & (ctp_modis_hpa <= 680.0)).to(dtype).mean(dim=0) * 100.0,
        "cllmodis": (is_modis & (ctp_modis_hpa > 680.0)).to(dtype).mean(dim=0) * 100.0,
        "lwp_modis": torch.where(liq_cnt > 0.0, (lwp_col * liq_m.to(dtype)).sum(dim=0) / torch.clamp(liq_cnt, min=1.0), torch.zeros(nc, device=dev, dtype=dtype)),
        "iwp_modis": torch.where(ice_cnt > 0.0, (iwp_col * ice_m.to(dtype)).sum(dim=0) / torch.clamp(ice_cnt, min=1.0), torch.zeros(nc, device=dev, dtype=dtype)),
        "tau_modis": torch.where(mod_cnt > 0.0, (tau_vis_tot * mod_f).sum(dim=0) / torch.clamp(mod_cnt, min=1.0), torch.zeros(nc, device=dev, dtype=dtype)),
        "_lwp_modis_valid": (liq_cnt > 0.0).to(dtype),
        "_iwp_modis_valid": (ice_cnt > 0.0).to(dtype),
        "_tau_modis_valid": (mod_cnt > 0.0).to(dtype),
    }


@torch.no_grad()
def simulate_cloudsat_94ghz(
    z_td: torch.Tensor,
    rho_td: torch.Tensor,
    dz_td: torch.Tensor,
    qc_td: torch.Tensor,
    qi_td: torch.Tensor,
    qr_td: torch.Tensor,
    qs_td: torch.Tensor,
    qg_td: torch.Tensor,
    *,
    re_liq_m: float | torch.Tensor = 10.8e-6,
    re_ice_m: float | torch.Tensor = 44.0e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CloudSat 94 GHz radar reflectivity simulator with Mie roll-off and two-way attenuation.

    Returns `(cltcloudsat [nc] [%], cfad_counts [15, 15])` where `cfad_counts` accumulates
    fractional column occurrence across `(alt15, dbze15)`.
    """
    nz, ns, nc = qc_td.shape
    dev = qc_td.device
    dtype = qc_td.dtype
    rho_3 = rho_td.unsqueeze(1)
    dz_3 = dz_td.unsqueeze(1)

    # Convert mixing ratio to mass content [kg m^-3]
    lwc = torch.clamp(rho_3 * qc_td, min=0.0)
    iwc = torch.clamp(rho_3 * qi_td, min=0.0)
    rwc = torch.clamp(rho_3 * qr_td, min=0.0)
    swc = torch.clamp(rho_3 * qs_td, min=0.0)
    gwc = torch.clamp(rho_3 * qg_td, min=0.0)

    # Rayleigh Z [mm^6 m^-3] = 1e18 * (6 / (pi * rho_p)) * M_p * D_m^3 * (|K_p|^2 / |K_w|^2)
    # with 94 GHz Mie roll-off factor 1 / (1 + (D_m / D_mie)^2.5)
    d_c = 2.0 * (torch.clamp(re_liq_m.unsqueeze(1), min=2.0e-6) if isinstance(re_liq_m, torch.Tensor) else max(re_liq_m, 2.0e-6))
    d_i = 2.0 * (torch.clamp(re_ice_m.unsqueeze(1), min=5.0e-6) if isinstance(re_ice_m, torch.Tensor) else max(re_ice_m, 5.0e-6))
    d_r = 0.85e-3 * torch.pow(torch.clamp(rwc * 1.0e3, min=1.0e-6), 0.14)
    d_s = 0.70e-3 * torch.pow(torch.clamp(swc * 1.0e3, min=1.0e-6), 0.15)
    d_g = 1.60e-3 * torch.pow(torch.clamp(gwc * 1.0e3, min=1.0e-6), 0.15)

    def _mie(d_m: torch.Tensor | float) -> torch.Tensor | float:
        if isinstance(d_m, float):
            return 1.0 / (1.0 + (d_m / _RADAR_D_MIE_M) ** 2.5)
        return 1.0 / (1.0 + torch.pow(d_m / _RADAR_D_MIE_M, 2.5))

    z_lin = (
        1.0e18 * (6.0 / (math.pi * _RHO_LIQ)) * lwc * (d_c ** 3) * _mie(d_c)
        + 0.21 * 1.0e18 * (6.0 / (math.pi * _RHO_ICE)) * iwc * (d_i ** 3) * _mie(d_i)
        + 1.0e18 * (6.0 / (math.pi * _RHO_LIQ)) * rwc * (d_r ** 3) * _mie(d_r)
        + 0.21 * 1.0e18 * (6.0 / (math.pi * 100.0)) * swc * (d_s ** 3) * _mie(d_s)
        + 0.21 * 1.0e18 * (6.0 / (math.pi * 400.0)) * gwc * (d_g ** 3) * _mie(d_g)
    )
    # Two-way 94 GHz specific attenuation [dB m^-1] from cloud liquid + rain (Haynes et al., 2007)
    k_att_db_m = (4.5 * lwc + 12.0 * rwc)  # dB km^-1 * 1e-3 -> dB m^-1 (approx 4.5 dB/km per g/m^3 LWC)
    att_abv_db = 2.0 * (torch.cumsum(k_att_db_m * dz_3, dim=0) - k_att_db_m * dz_3)
    dbz = 10.0 * torch.log10(torch.clamp(z_lin, min=1.0e-6)) - att_abv_db

    clt_cs = (dbz.max(dim=0).values > _RADAR_DBZ_THRESH).to(dtype).mean(dim=0) * 100.0

    # Accumulate 15 x 15 (alt15 x dbze15) CFAD histogram across valid range
    a_edges = torch.tensor(COSP_ALT15_EDGES_M, device=dev, dtype=dtype)
    z_edges = torch.tensor(COSP_DBZE15_EDGES, device=dev, dtype=dtype)
    z3 = z_td.unsqueeze(1).expand(nz, ns, nc)
    in_rng = (z3 >= 0.0) & (z3 < 20000.0) & (dbz >= -50.0) & (dbz < 25.0)
    a_bin = torch.bucketize(torch.clamp(z3, 0.0, 19999.0), a_edges[1:-1]).clamp(0, 14)
    d_bin = torch.bucketize(torch.clamp(dbz, -50.0, 24.99), z_edges[1:-1]).clamp(0, 14)
    flat_bin = (a_bin * 15 + d_bin).reshape(-1)
    cfad = torch.zeros(225, device=dev, dtype=dtype)
    cfad.scatter_add_(0, flat_bin, in_rng.to(dtype).reshape(-1))
    # Normalize per altitude bin across all columns/subcolumns into %
    return clt_cs, cfad.view(15, 15)


@torch.no_grad()
def run_aoba_cosp2(
    pres_c: torch.Tensor,
    temp_c: torch.Tensor,
    z_c: torch.Tensor,
    rho_d: torch.Tensor,
    dz_c: torch.Tensor,
    t_skin: torch.Tensor,
    q_c: torch.Tensor,
    q_i: torch.Tensor,
    *,
    q_r: torch.Tensor | None = None,
    q_s: torch.Tensor | None = None,
    q_g: torch.Tensor | None = None,
    f_cld: torch.Tensor | None = None,
    n_sub: int = 20,
    re_liq_um: float | torch.Tensor = 10.8,
    re_ice_um: float | torch.Tensor = 44.0,
    cloud_sw_inhomog: float = 0.72,
    col_chunk: int = 8192,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Run unified vectorized AOBA-COSP2 satellite simulators chunked across host columns.

    Returns `(fields, valid_masks)` ready for direct insertion into `CMIP7MonthlyAccumulator`.
    """
    nz, nc = pres_c.shape
    dev = pres_c.device
    dtype = pres_c.dtype
    re_liq_is_t = isinstance(re_liq_um, torch.Tensor) and re_liq_um.ndim == 2
    re_ice_is_t = isinstance(re_ice_um, torch.Tensor) and re_ice_um.ndim == 2
    re_liq_m_sc = 10.8e-6 if re_liq_is_t else float(re_liq_um) * 1.0e-6
    re_ice_m_sc = 44.0e-6 if re_ice_is_t else float(re_ice_um) * 1.0e-6
    chunk = max(int(col_chunk), 1)

    out_fields: dict[str, torch.Tensor] = {
        k: torch.empty(nc, device=dev, dtype=dtype) for k in COSP_2D_VARS
    }
    out_fields["clisccp"] = torch.empty((7, 7, nc), device=dev, dtype=dtype)
    out_fields["clmodis"] = torch.empty((7, 7, nc), device=dev, dtype=dtype)
    valid_masks: dict[str, torch.Tensor] = {
        "zopaque": torch.empty(nc, device=dev, dtype=dtype),
        "lwp_modis": torch.empty(nc, device=dev, dtype=dtype),
        "iwp_modis": torch.empty(nc, device=dev, dtype=dtype),
        "tau_modis": torch.empty(nc, device=dev, dtype=dtype),
    }
    cfad_acc = torch.zeros((15, 15), device=dev, dtype=dtype)
    alt_acc = torch.zeros(15, device=dev, dtype=dtype)
    a_edges_alt = torch.tensor(COSP_ALT15_EDGES_M, device=dev, dtype=dtype)

    for c0 in range(0, nc, chunk):
        c1 = min(c0 + chunk, nc)
        sl = slice(c0, c1)
        p_td = torch.flip(pres_c[:, sl], dims=[0])
        t_td = torch.flip(temp_c[:, sl], dims=[0])
        z_td = torch.flip(z_c[:, sl], dims=[0])
        r_td = torch.flip(rho_d[:, sl], dims=[0])
        dz_td = torch.flip(dz_c[:, sl], dims=[0])
        ts_c = t_skin[sl]

        def _sl(t: torch.Tensor | None) -> torch.Tensor | None:
            if t is None:
                return None
            return torch.flip(t[:, sl], dims=[0])

        qc_s, qi_s, qr_s, qs_s, qg_s = build_cosp_subcolumns(
            _sl(q_c),  # type: ignore[arg-type]
            _sl(q_i),  # type: ignore[arg-type]
            q_r=_sl(q_r),
            q_s=_sl(q_s),
            q_g=_sl(q_g),
            f_cld=_sl(f_cld),
            n_sub=n_sub,
            cloud_sw_inhomog=cloud_sw_inhomog,
        )
        re_liq_m_ch: float | torch.Tensor = torch.flip(re_liq_um[:, sl], dims=[0]) * 1.0e-6 if re_liq_is_t else re_liq_m_sc  # type: ignore[index]
        re_ice_m_ch: float | torch.Tensor = torch.flip(re_ice_um[:, sl], dims=[0]) * 1.0e-6 if re_ice_is_t else re_ice_m_sc  # type: ignore[index]
        alpha_mol, beta_mol, beta_liq, beta_ice, tau_liq, tau_ice = _compute_extinction_and_backscatter_td(
            p_td, t_td, r_td, dz_td, qc_s, qi_s, qs_s, re_liq_m_ch, re_ice_m_ch
        )
        cal = simulate_calipso_goccp(
            p_td, z_td, alpha_mol, beta_mol, beta_liq, beta_ice, tau_liq, tau_ice, dz_td
        )
        isc = simulate_isccp_modis(p_td, t_td, ts_c, r_td, dz_td, qc_s, qi_s, tau_liq, tau_ice, qs_td=qs_s)
        clt_cs, cfad_ch = simulate_cloudsat_94ghz(
            z_td, r_td, dz_td, qc_s, qi_s, qr_s, qs_s, qg_s, re_liq_m=re_liq_m_ch, re_ice_m=re_ice_m_ch
        )

        for k in COSP_2D_VARS:
            if k == "cltcloudsat":
                out_fields[k][sl] = clt_cs
            elif k in cal:
                out_fields[k][sl] = cal[k]
            else:
                out_fields[k][sl] = isc[k]
        out_fields["clisccp"][:, :, sl] = isc["clisccp"]
        out_fields["clmodis"][:, :, sl] = isc["clmodis"]
        valid_masks["zopaque"][sl] = cal["_zopaque_valid"]
        valid_masks["lwp_modis"][sl] = isc["_lwp_modis_valid"]
        valid_masks["iwp_modis"][sl] = isc["_iwp_modis_valid"]
        valid_masks["tau_modis"][sl] = isc["_tau_modis_valid"]
        cfad_acc += cfad_ch
        in_alt = (z_td >= 0.0) & (z_td < 20000.0)
        a_bin_alt = torch.bucketize(torch.clamp(z_td, 0.0, 19999.0), a_edges_alt[1:-1]).clamp(0, 14)
        alt_acc.scatter_add_(0, a_bin_alt.reshape(-1), in_alt.to(dtype).reshape(-1) * float(max(int(n_sub), 1)))

    # Normalize CFAD into percentage of total subcolumn samples per altitude level (COSP2 convention)
    row_tot = torch.clamp(alt_acc.unsqueeze(1), min=1.0)
    out_fields["cfadDbze94"] = (cfad_acc / row_tot) * 100.0
    return out_fields, valid_masks
