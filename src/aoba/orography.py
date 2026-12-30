"""Subgrid Orographic Blocked-Flow Drag & Gravity-Wave Drag (Lott & Miller, 1997).

Driven exclusively by subgrid elevation statistics (`sigma_topo = mu`, `slope_topo = sigma`,
`aniso_topo = gamma`, `angle_topo = psi`) aggregated directly from 5-arc-min `Earth2014`
(`Hirt & Rexer, 2015`).

References
----------
- Lott & Miller (1997, Q. J. R. Meteorol. Soc., 123, 101-127, Sec. 2.2-2.3, Eqs. 7-22):
  Directional elliptic mountain drag + low-level blocked-flow wake drag below `Z_b` +
  upward wave-saturation gravity-wave drag above `Z_b`.
- Palmer, Shutts, & Swinbank (1986, Q. J. R. Meteorol. Soc., 112, 1001-1039) &
  MIROC6 AGCM Document Writing Team (2021, Sec. 3.5):
  Lindzen saturation criterion and upper-boundary momentum conservation.

AOBA Formulation Reference: Sec. 8.4, Eqs. (8.8)-(8.9) (Lott & Miller Subgrid Orographic Blocking & Mountain-Wave Drag).
"""

from __future__ import annotations

import torch

from aoba import constants as C
from aoba.kernels import can_use_crm_metal, dispatch_oro_gwd_metal


# Lott & Miller (1997, Sec. 2.4) standard dimensionless constants
HN_CRIT: float = 0.50   # Critical non-dimensional mountain height H_nc [-]
CD_BLOCK: float = 1.00  # Blocked-flow bluff-body drag coefficient C_d [-]
G_WAVE: float = 0.80    # Gravity-wave launch amplitude coefficient G [-]


def compute_orographic_drag_lott_miller(
    rho_d: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    theta_m: torch.Tensor,
    z_rel_c: torch.Tensor,
    dz_c: torch.Tensor,
    sigma_topo: torch.Tensor,
    slope_topo: torch.Tensor,
    aniso_topo: torch.Tensor,
    angle_topo: torch.Tensor,
    dt: float,
    q_v: torch.Tensor | None = None,
    q_c: torch.Tensor | None = None,
    q_i: torch.Tensor | None = None,
    dx_m: float | None = None,
    theta_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute cell-centered zonal & meridional accelerations `(du_oro_dt, dv_oro_dt)` `[Nz, N_cells]`.

    Uses implicit limiting on both low-level wake drag and wave-breaking tendencies so large
    host time steps (`dt <= 600 s`) remain unconditionally stable over steep mountain ranges.
    When `dx_m` is supplied, applies scale-aware gray-zone attenuation `(dx/L0)^2 / (1 + (dx/L0)^2)`
    (`L0 = 25 km`) to mountain-wave launch amplitude as grid spacing resolves orographic waves.
    """
    g_wave_eff = G_WAVE
    if dx_m is not None:
        r_og = max(float(dx_m), 1.0) / 25000.0
        g_wave_eff = G_WAVE * ((r_og * r_og) / (1.0 + r_og * r_og))
    if theta_v is None:
        theta_v = theta_m
        if q_v is not None:
            qc_t = q_c if q_c is not None else torch.zeros_like(q_v)
            qi_t = q_i if q_i is not None else torch.zeros_like(q_v)
            theta_v = theta_m * (1.0 + C.ZVIR * q_v - qc_t - qi_t) / torch.clamp(1.0 + C.RV_OVER_RD * q_v, min=1.0)
    if can_use_crm_metal(rho_d) and rho_d.ndim == 2:
        return dispatch_oro_gwd_metal(
            rho_d=rho_d,
            u_cell=u_cell,
            v_cell=v_cell,
            theta_m=theta_v,
            z_rel_c=z_rel_c,
            dz_c=dz_c,
            sigma_topo=sigma_topo,
            slope_topo=slope_topo,
            aniso_topo=aniso_topo,
            angle_topo=angle_topo,
            dt=dt,
            gravity=C.GRAVITY,
            g_wave=g_wave_eff,
            cd_block=CD_BLOCK,
            hn_crit=HN_CRIT,
        )
    nz, n_cells = rho_d.shape
    active = (sigma_topo > 10.0) & (slope_topo > 1.0e-4)

    mu = torch.clamp(sigma_topo, min=1.0)      # [N_cells]
    slope = torch.clamp(slope_topo, min=0.0)   # [N_cells]
    gamma = torch.clamp(aniso_topo, 0.0, 1.0)  # [N_cells]
    psi = angle_topo                           # [N_cells]
    h_eff_peak = 2.0 * mu                      # Effective peak height 2*mu [m]

    # 1. Brunt-Vaisala frequency N [s^-1] at cell centers & interfaces using virtual theta_v
    dz_int = torch.clamp(z_rel_c[1:] - z_rel_c[:-1], min=10.0)
    thv_int = torch.clamp(0.5 * (theta_v[1:] + theta_v[:-1]), min=200.0)
    n2_int = torch.clamp((C.GRAVITY / thv_int) * (theta_v[1:] - theta_v[:-1]) / dz_int, 2.5e-5, 1.0e-3)
    n_int = torch.sqrt(n2_int)  # [Nz - 1, N_cells]

    n_c = torch.empty_like(theta_m)
    n_c[0] = n_int[0]
    n_c[1:-1] = 0.5 * (n_int[:-1] + n_int[1:])
    n_c[-1] = n_int[-1]

    # 2. Low-level incident flow averaged over z_rel in [0.25*mu, 2*mu] (at least lowest 2 layers)
    in_env = (z_rel_c <= torch.clamp(h_eff_peak.unsqueeze(0), min=250.0)).to(rho_d.dtype)
    in_env[:2] = 1.0
    w_env = rho_d * dz_c * in_env
    w_sum = torch.clamp(w_env.sum(dim=0), min=1.0)

    u_low = (w_env * u_cell).sum(dim=0) / w_sum
    v_low = (w_env * v_cell).sum(dim=0) / w_sum
    n_low = (w_env * n_c).sum(dim=0) / w_sum
    rho_low = (w_env * rho_d).sum(dim=0) / w_sum

    speed_low = torch.sqrt(u_low * u_low + v_low * v_low + 1.0e-4)
    ux_hat = u_low / speed_low
    uy_hat = v_low / speed_low

    # Elliptic directional factor D_dir(phi, gamma) (Lott & Miller, 1997, Eqs. 7-8)
    theta_wind = torch.atan2(v_low, u_low + 1.0e-12)
    phi = theta_wind - psi
    cos2 = torch.cos(phi) ** 2
    sin2 = torch.sin(phi) ** 2
    b_fac = 1.0 - 0.18 * gamma - 0.04 * gamma * gamma
    c_fac = 0.48 * gamma + 0.30 * gamma * gamma
    d_dir = torch.clamp(
        torch.sqrt((b_fac * cos2 + c_fac * sin2) ** 2 + ((b_fac - c_fac) ** 2) * sin2 * cos2),
        0.05,
        1.5,
    )

    # 3. Blocked-flow depth Z_b & implicit low-level wake drag (Lott & Miller, 1997, Eqs. 9-13)
    hn = n_low * h_eff_peak / torch.clamp(speed_low, min=0.5)
    z_block = torch.where(
        active & (hn > HN_CRIT),
        torch.clamp(h_eff_peak * (1.0 - HN_CRIT / torch.clamp(hn, min=HN_CRIT)), min=0.0),
        torch.zeros_like(mu),
    )

    zb_col = z_block.unsqueeze(0)
    mu_col = mu.unsqueeze(0)
    below_zb = z_rel_c < zb_col
    geom_wake = torch.where(
        below_zb,
        torch.sqrt(torch.clamp(zb_col - z_rel_c, min=0.0) / (z_rel_c + mu_col)),
        torch.zeros_like(z_rel_c),
    )
    speed_z = torch.sqrt(u_cell * u_cell + v_cell * v_cell + 1.0e-6)
    # Implicit Rayleigh damping coefficient r_blk [s^-1]: du/dt = -u * r_blk / (1 + dt * r_blk)
    r_blk = (
        CD_BLOCK
        * (slope / (2.0 * mu)).unsqueeze(0)
        * d_dir.unsqueeze(0)
        * geom_wake
        * speed_z
        * active.to(rho_d.dtype).unsqueeze(0)
    )
    eff_rate_blk = r_blk / (1.0 + dt * r_blk)
    du_blk = -eff_rate_blk * u_cell
    dv_blk = -eff_rate_blk * v_cell

    # 4. Gravity-wave launch stress at z = Z_b & Lindzen upward wave saturation (Eqs. 14-18)
    h_wave = torch.clamp(h_eff_peak - z_block, min=0.0)
    k_wave = g_wave_eff * (slope / (4.0 * mu)) * d_dir * active.to(rho_d.dtype)  # [m^-1]
    tau_launch = rho_low * k_wave * n_low * speed_low * (h_wave * h_wave)     # [Pa] >= 0

    # Walk upward across interfaces m = 0..Nz (tau_gw >= 0 is stress magnitude opposing u_hat_low)
    tau_gw = torch.zeros((nz + 1, n_cells), device=rho_d.device, dtype=rho_d.dtype)
    tau_cur = tau_launch
    tau_gw[0] = tau_cur

    for k in range(1, nz):
        rho_w = 0.5 * (rho_d[k - 1] + rho_d[k])
        u_w = 0.5 * (u_cell[k - 1] + u_cell[k])
        v_w = 0.5 * (v_cell[k - 1] + v_cell[k])
        z_w_approx = 0.5 * (z_rel_c[k - 1] + z_rel_c[k])
        u_proj = torch.clamp(u_w * ux_hat + v_w * uy_hat, min=0.0)
        tau_sat = (HN_CRIT ** 2) * rho_w * k_wave * (u_proj ** 3) / n_int[k - 1]
        # Below Z_b keep launch stress; above Z_b apply Lindzen saturation min(tau_cur, tau_sat)
        tau_cur = torch.where(z_w_approx <= z_block, tau_cur, torch.minimum(tau_cur, tau_sat))
        tau_gw[k] = tau_cur
    # Open radiative top boundary condition: wave stress reaching z_top radiates freely out of the domain
    tau_gw[nz] = tau_cur

    # Stress vector is (-tau_gw * ux_hat, -tau_gw * uy_hat); acceleration = -d(stress)/dz / rho_d
    dtau_dz = (tau_gw[:-1] - tau_gw[1:]) / (rho_d * dz_c)  # >= 0 deceleration along u_hat_low
    # Bound wave deceleration so projected wind cannot overshoot past zero in one step
    u_proj_c = torch.clamp(u_cell * ux_hat.unsqueeze(0) + v_cell * uy_hat.unsqueeze(0), min=0.0)
    decel_mag = torch.minimum(dtau_dz, 0.8 * u_proj_c / max(dt, 1.0))

    du_gwd = -decel_mag * ux_hat.unsqueeze(0)
    dv_gwd = -decel_mag * uy_hat.unsqueeze(0)

    return du_blk + du_gwd, dv_blk + dv_gwd


def _get_cross_ridge_edge_cache(
    mesh: object,
    c_bar: float,
    tau_bar_s: float,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, object]:
    """Cache static cross-ridge edge geometry and active-ridge index subset on `mesh`."""
    sig_t = mesh.sigma_topo  # type: ignore[attr-defined]
    dc_t = mesh.dc_edge  # type: ignore[attr-defined]
    an_t = mesh.aniso_topo  # type: ignore[attr-defined]
    ang_t = mesh.angle_topo  # type: ignore[attr-defined]
    key = (
        id(sig_t), int(sig_t._version) if hasattr(sig_t, "_version") else 0,
        id(dc_t), int(dc_t._version) if hasattr(dc_t, "_version") else 0,
        id(an_t), int(an_t._version) if hasattr(an_t, "_version") else 0,
        id(ang_t), int(ang_t._version) if hasattr(ang_t, "_version") else 0,
        float(c_bar), float(tau_bar_s), dtype, device,
    )
    cache = getattr(mesh, "_cross_ridge_edge_cache", None)
    if isinstance(cache, dict) and cache.get("key") == key:
        return cache

    c0 = mesh.cells_on_edge[:, 0]  # type: ignore[attr-defined]
    c1 = mesh.cells_on_edge[:, 1]  # type: ignore[attr-defined]
    dc_e = torch.clamp(mesh.dc_edge, min=1.0)  # type: ignore[attr-defined]
    sigma_e = torch.maximum(sig_t[c0], sig_t[c1])
    h_bar_e = 2.0 * torch.clamp(sigma_e, min=0.0)
    active_idx = torch.nonzero(h_bar_e > 100.0, as_tuple=False).reshape(-1)
    n_act = int(active_idx.shape[0])

    if n_act > 0:
        c0_a = c0.index_select(0, active_idx)
        c1_a = c1.index_select(0, active_idx)
        dc_a = dc_e.index_select(0, active_idx)
        h_bar_a = h_bar_e.index_select(0, active_idx).to(dtype)
        # Gray-zone scale attenuation vanishing cleanly as dc_e -> 0
        r_og = dc_a / 25000.0
        f_gz = (r_og * r_og) / (1.0 + r_og * r_og)
        # Cross-ridge orientation alignment chi_perp in [1 - gamma, 1]
        # Note: in scvt_mesh.py (Lott & Miller App. A), angle_topo is the principal gradient axis psi_grad
        gamma_a = torch.clamp(0.5 * (mesh.aniso_topo[c0_a] + mesh.aniso_topo[c1_a]), 0.0, 1.0)  # type: ignore[attr-defined]
        s0_a = sig_t[c0_a]
        s1_a = sig_t[c1_a]
        psi_a = torch.where(s0_a >= s1_a, mesh.angle_topo[c0_a], mesh.angle_topo[c1_a])  # type: ignore[attr-defined]
        theta_n = torch.atan2(mesh.north_normal_edge.index_select(0, active_idx), mesh.east_normal_edge.index_select(0, active_idx))  # type: ignore[attr-defined]
        cos_ang = torch.cos(theta_n - psi_a)
        chi_perp = (1.0 - gamma_a) + gamma_a * (cos_ang * cos_ang)
        coef_a = ((float(c_bar) / max(float(tau_bar_s), 1.0)) * f_gz * chi_perp).to(dtype)
        h_env_a = torch.clamp(h_bar_a, min=250.0).unsqueeze(0)
        entry: dict[str, object] = {
            "key": key,
            "n_act": n_act,
            "active_idx": active_idx,
            "c0_a": c0_a,
            "c1_a": c1_a,
            "h_bar_a": h_bar_a,
            "h_env_a": h_env_a,
            "coef_a": coef_a,
        }
    else:
        entry = {"key": key, "n_act": 0}
    try:
        setattr(mesh, "_cross_ridge_edge_cache", entry)
    except Exception:
        pass
    return entry


# AOBA Formulation Eq. (8.9a)
def compute_cross_ridge_edge_barrier(
    mesh: object,
    rho_d: torch.Tensor,
    u_edge: torch.Tensor,
    theta_v: torch.Tensor,
    z_rel_c: torch.Tensor,
    dz_c: torch.Tensor,
    dt: float,
    *,
    c_bar: float = 1.5,
    tau_bar_s: float = 900.0,
) -> torch.Tensor:
    """Implicit cross-ridge subgrid blocked-layer edge braking `du_bar_edge [Nz, N_edges]` [m s^-2].

    Suppresses spurious cross-Andes/cross-Himalaya warm/dry air leakage across Voronoi cell faces
    below the Lott & Miller (1997) blocked-flow depth `Z_b,e` while vanishing automatically as
    gray-zone factor `r_og^2 / (1 + r_og^2)` (`r_og = dc_e / 25 km`) approaches kilometer scale.
    """
    cache = _get_cross_ridge_edge_cache(mesh, c_bar, tau_bar_s, u_edge.dtype, u_edge.device)
    out = torch.zeros_like(u_edge)
    if int(cache["n_act"]) == 0:  # type: ignore[arg-type]
        return out

    active_idx: torch.Tensor = cache["active_idx"]  # type: ignore[assignment]
    c0_a: torch.Tensor = cache["c0_a"]  # type: ignore[assignment]
    c1_a: torch.Tensor = cache["c1_a"]  # type: ignore[assignment]
    h_bar_a: torch.Tensor = cache["h_bar_a"]  # type: ignore[assignment]
    h_env_a: torch.Tensor = cache["h_env_a"]  # type: ignore[assignment]
    coef_a: torch.Tensor = cache["coef_a"]  # type: ignore[assignment]

    # Edge-averaged height, thickness, density, and Brunt-Vaisala frequency on active ridge edges only
    u_a = u_edge.index_select(1, active_idx)
    z_rel_e = 0.5 * (z_rel_c.index_select(1, c0_a) + z_rel_c.index_select(1, c1_a))
    dz_e = 0.5 * (dz_c.index_select(1, c0_a) + dz_c.index_select(1, c1_a))
    rho_e = 0.5 * (rho_d.index_select(1, c0_a) + rho_d.index_select(1, c1_a))
    thv_e = 0.5 * (theta_v.index_select(1, c0_a) + theta_v.index_select(1, c1_a))
    dz_int = torch.clamp(z_rel_e[1:] - z_rel_e[:-1], min=10.0)
    thv_int = torch.clamp(0.5 * (thv_e[1:] + thv_e[:-1]), min=200.0)
    n_int = torch.sqrt(torch.clamp((C.GRAVITY / thv_int) * (thv_e[1:] - thv_e[:-1]) / dz_int, 2.5e-5, 1.0e-3))
    n_e = torch.empty_like(thv_e)
    n_e[0] = n_int[0]
    n_e[1:-1] = 0.5 * (n_int[:-1] + n_int[1:])
    n_e[-1] = n_int[-1]

    # Low-level incident normal flow & blocked-layer depth Z_b,e
    in_env = (z_rel_e <= h_env_a).to(u_a.dtype)
    in_env[:2] = 1.0
    w_env = rho_e * dz_e * in_env
    w_sum = torch.clamp(w_env.sum(dim=0), min=1.0)
    u_low_abs = (w_env * torch.abs(u_a)).sum(dim=0) / w_sum
    n_low = (w_env * n_e).sum(dim=0) / w_sum
    hn_e = n_low * h_bar_a / torch.clamp(u_low_abs, min=0.5)
    zb_e = torch.where(
        hn_e > HN_CRIT,
        h_bar_a * torch.clamp(1.0 - HN_CRIT / torch.clamp(hn_e, min=HN_CRIT), min=0.0, max=1.0),
        torch.zeros_like(h_bar_a),
    )

    # Unconditionally contractive implicit braking below Z_b,e
    h_scale = torch.clamp(zb_e + 0.25 * h_bar_a, min=50.0).unsqueeze(0)
    z_frac = torch.clamp((zb_e.unsqueeze(0) - z_rel_e) / h_scale, min=0.0, max=1.0)
    r_bar = coef_a.unsqueeze(0) * z_frac
    eff_rate = r_bar / (1.0 + max(float(dt), 0.0) * r_bar)
    out.index_copy_(1, active_idx, -eff_rate * u_a)
    return out
