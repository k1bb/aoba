"""Map-free, flow-dependent non-orographic gravity wave drag (convective + frontal/jet sources).

Requires **zero prescribed geographic wave-source maps**. Both gravity-wave sources are diagnosed
autonomously from the instantaneous atmospheric state and embedded 1:1 CRM diabatic heating:
1. **Frontal / Jet-Exit Source** (Hoskins, 1982; Charron & Manzini, 2002; Richter et al., 2010):
   Evaluates the 2D horizontal frontogenesis function ``F = 0.5 * D/Dt |grad_h theta|^2`` on the
   SCVT Voronoi mesh near 600 hPa; cells exceeding ``NGWD_FRONT_THRESH`` launch a Gaussian phase-
   speed spectrum aligned with the steering wind.
2. **Convective Source** (Beres, Alexander, & Holton, 2004; Beres et al., 2005; Richter et al., 2010):
   Extracts convective heating depth ``h_d``, peak heating rate ``Q_0``, launch top, and heating-
   layer mean wind ``(u_h, v_h)`` directly from the 1:1 CRM latent-heating profile ``q_conv(z)``,
   launching an intrinsic double-peaked phase-speed spectrum (``sigma_c = N_h * h_d / pi``,
   flux proportional to ``Q_0^2``) along orthogonal zonal and meridional axes.
3. **Upward Spectral Propagation & Lindzen Saturation** (Lindzen, 1981; Alexander & Dunkerton, 1999;
   Richter et al., 2010, Sec. 2c, Eqs. 4-10):
   Propagates discrete phase-speed bins ``c_m in [-c_max, +c_max]`` upward with critical-level
   absorption and Lindzen saturation ``tau_sat = eff * rho * k_h * |c_m - u|^3 / (2 N)``, using an
   **open-top radiation boundary** (unbroken flux exits the model top cleanly, ensuring stability for
   both low-top 24 km and high-top 48-80 km stratospheric/mesospheric configurations).

References
----------
- Lindzen (1981, J. Geophys. Res., 86, 9707-9714): Gravity-wave saturation & breaking.
- Hoskins (1982, Annu. Rev. Fluid Mech., 14, 131-151): 2D kinematic frontogenesis function.
- Alexander & Dunkerton (1999, J. Atmos. Sci., 56, 4167-4181): Spectral gravity-wave propagation.
- Charron & Manzini (2002, J. Atmos. Sci., 59, 923-941, Eqs. 1-7): Frontal GWD parameterization.
- Beres, Alexander, & Holton (2004, J. Atmos. Sci., 61, 324-337, Eqs. 6-12) &
  Beres et al. (2005, J. Geophys. Res., 110, D10108): Convective GWD source spectrum.
- Richter, Sassi, & Garcia (2010, J. Atmos. Sci., 67, 136-156, Sec. 2, Eqs. 1-10):
  Unified flow-dependent frontal + convective non-orographic GWD in WACCM.

AOBA Formulation Reference: Sec. 8.5, Eqs. (8.10)-(8.12) (Map-Free Frontal & Convective Non-Orographic GWD).
"""

from __future__ import annotations

import math
import torch

from aoba import constants as C
from aoba.kernels import (
    can_use_crm_metal,
    dispatch_ngwd_front_extract_metal,
    dispatch_ngwd_full_metal,
    dispatch_ngwd_propagate_metal,
)
from aoba.runtime import can_use_cuda_graph, resolve_device_index, run_cuda_graph_cached
from aoba.scvt_mesh import SCVTMesh

_NGWD_EFF_CACHE: dict[tuple[str, int, torch.dtype, tuple[float, ...]], torch.Tensor] = {}


# Flow-dependent non-orographic GWD global parameters (synchronized via `[gravity_wave]` in TOML)
NGWD_FRONT_THRESH: float = 1.25e-15    # 0.045 K^2 (100 km)^-2 h^-1 [K^2 m^-2 s^-1] (Richter et al., 2010)
NGWD_FRONT_LAUNCH_HPA: float = 600.0   # Reference steering pressure for frontogenesis [hPa]
NGWD_FRONT_TAU0: float = 2.5e-3        # Baseline frontal launch stress tau_bgnd [Pa] (Richter et al., 2010)
NGWD_FRONT_CW: float = 34.0            # Frontal Gaussian phase-speed width c_w [m s^-1]
NGWD_FRONT_EFF: float = 0.70           # Frontal intermittency efficiency effgw_front [-]

NGWD_CONV_TAU0: float = 2.4e-3         # Reference convective peak launch stress [Pa] (Beres et al., 2005)
NGWD_CONV_QREF: float = 1.4e-4         # Reference peak convective heating rate (~12.1 K d^-1) [K s^-1]
NGWD_CONV_EFF: float = 0.30            # Convective intermittency efficiency effgw_beres [-]

NGWD_WAVELENGTH_M: float = 2.0e5       # Representative horizontal wavelength lambda_h [m] (200 km)
NGWD_CMAX: float = 100.0               # Maximum discrete phase speed |c_max| [m s^-1]
NGWD_TEND_MAX: float = 1.157e-3        # Max wind tendency cap (100 m s^-1 d^-1) [m s^-2]
NGWD_BG_EFF_FACTOR: float = 0.22       # Isotropic 4-azimuth background GW efficiency factor relative to NGWD_FRONT_EFF [-]
NGWD_DOPPLER_SPREAD_MS: float = 24.0   # Doppler saturation velocity smoothing scale [m s^-1]
NGWD_CONV_DEPTH_SCALE: float = 0.60    # Beres (2004) convective heating depth-to-phase-speed factor [-]


def compute_scvt_horizontal_gradient(
    mesh: SCVTMesh,
    field: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Discrete Gauss-Green horizontal gradient ``(df/dx, df/dy)`` on SCVT cells ``[..., N_cells]``.

    Uses ``(f_edge - f_cell)`` so any constant field has identically zero gradient on the sphere.
    """
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    f_edge = 0.5 * (field[..., c0] + field[..., c1])  # [..., N_edges]

    e_idx = mesh.edges_on_cell          # [N_cells, 6]
    grad_w = getattr(mesh, "_grad_w_xy", None)
    if grad_w is None:
        w_base = mesh.edge_sign_on_cell * mesh.dv_edge[e_idx]
        inv_a = 1.0 / torch.clamp(mesh.area_cell, min=1.0).unsqueeze(-1)
        wx = w_base * mesh.east_normal_edge[e_idx] * inv_a
        wy = w_base * mesh.north_normal_edge[e_idx] * inv_a
        grad_w = (wx, wy)
        setattr(mesh, "_grad_w_xy", grad_w)
    wx, wy = grad_w
    df_loc = f_edge[..., e_idx] - field.unsqueeze(-1)  # [..., N_cells, 6]

    df_dx = (df_loc * wx).sum(dim=-1)
    df_dy = (df_loc * wy).sum(dim=-1)
    return df_dx, df_dy


def _get_scvt_tangent_basis(mesh: SCVTMesh) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Cached local orthonormal tangent vectors ``(east_c, north_c)`` and Gauss-Green weights."""
    basis = getattr(mesh, "_fronto_tangent_basis", None)
    if basis is None:
        sin_lat = torch.sin(mesh.lat_cell)
        cos_lat = torch.cos(mesh.lat_cell)
        sin_lon = torch.sin(mesh.lon_cell)
        cos_lon = torch.cos(mesh.lon_cell)
        zero = torch.zeros_like(sin_lat)
        east_c = torch.stack((-sin_lon, cos_lon, zero), dim=-1)               # [N_cells, 3]
        north_c = torch.stack((-sin_lat * cos_lon, -sin_lat * sin_lon, cos_lat), dim=-1)
        e_idx = mesh.edges_on_cell
        w_base = mesh.edge_sign_on_cell * mesh.dv_edge[e_idx]
        inv_a = 1.0 / torch.clamp(mesh.area_cell, min=1.0).unsqueeze(-1)
        wx = w_base * mesh.east_normal_edge[e_idx] * inv_a
        wy = w_base * mesh.north_normal_edge[e_idx] * inv_a
        basis = (east_c, north_c, wx, wy)
        setattr(mesh, "_fronto_tangent_basis", basis)
    return basis


def compute_frontogenesis_2d(
    mesh: SCVTMesh,
    theta_lvl: torch.Tensor,
    u_lvl: torch.Tensor,
    v_lvl: torch.Tensor,
) -> torch.Tensor:
    """2D kinematic frontogenesis function ``F = 0.5 * D/Dt |grad_h theta|^2`` [K^2 m^-2 s^-1].

    Projects neighbor edge velocity vectors onto each cell's local tangent-plane basis
    ``(east_i, north_i)`` in 3D Cartesian space so metric twist near the poles introduces
    zero spurious deformation under solid-body rotation.

    Reference: Hoskins (1982); Charron & Manzini (2002, Eq. 1); Richter et al. (2010, Eq. 1):
        F = -(dtheta/dx)^2 * (du/dx) - (dtheta/dy)^2 * (dv/dy)
            - (dtheta/dx)*(dtheta/dy)*(dv/dx + du/dy)
    """
    dth_dx, dth_dy = compute_scvt_horizontal_gradient(mesh, theta_lvl)
    east_c, north_c, wx, wy = _get_scvt_tangent_basis(mesh)
    vel_3d = u_lvl.unsqueeze(-1) * east_c + v_lvl.unsqueeze(-1) * north_c  # [..., N_cells, 3]
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    vel_edge = 0.5 * (vel_3d[..., c0, :] + vel_3d[..., c1, :])             # [..., N_edges, 3]
    dvel_loc = vel_edge[..., mesh.edges_on_cell, :] - vel_3d.unsqueeze(-2) # [..., N_cells, 6, 3]
    du_loc = (dvel_loc * east_c.unsqueeze(-2)).sum(dim=-1)
    dv_loc = (dvel_loc * north_c.unsqueeze(-2)).sum(dim=-1)
    du_dx = (du_loc * wx).sum(dim=-1)
    du_dy = (du_loc * wy).sum(dim=-1)
    dv_dx = (dv_loc * wx).sum(dim=-1)
    dv_dy = (dv_loc * wy).sum(dim=-1)
    return -(dth_dx * dth_dx) * du_dx - (dth_dy * dth_dy) * dv_dy - (dth_dx * dth_dy) * (dv_dx + du_dy)


def _propagate_spectral_batched(
    rho_d: torch.Tensor,
    u_proj_b: torch.Tensor,
    n_int: torch.Tensor,
    dz_c: torch.Tensor,
    tau_launch_b: torch.Tensor,
    k_launch_b: torch.Tensor,
    c_bins: torch.Tensor,
    u_src_b: torch.Tensor,
    effgw_b: torch.Tensor,
    k_h: float,
    dt: float,
) -> torch.Tensor:
    """Batched multi-axis upward spectral gravity-wave propagation ``[A, Nz, N_cells]`` (sync-free).

    Simultaneously propagates all active wave axes (e.g., ``A=1`` frontal-only or ``A=3``
    frontal + zonal convective + meridional convective) across discrete phase-speed bins ``c_m``
    with critical-level absorption, Lindzen saturation, and an open-top radiation boundary.
    """
    n_axes, nz, n_cells = u_proj_b.shape
    dtype = rho_d.dtype
    device = rho_d.device
    if can_use_crm_metal(rho_d) and c_bins.numel() <= 32:
        return dispatch_ngwd_propagate_metal(
            u_proj_b=u_proj_b,
            rho_d=rho_d,
            dz_c=dz_c,
            n_int=n_int,
            tau_launch_b=tau_launch_b,
            u_src_b=u_src_b,
            k_launch_b=k_launch_b,
            effgw_b=effgw_b,
            c_bins=c_bins,
            k_h=k_h,
            dt=dt,
            tend_max=NGWD_TEND_MAX,
        )

    c_bins_b = c_bins.view(1, -1, 1)                 # [1, M, 1]
    c_rel_src = c_bins_b - u_src_b.unsqueeze(1)      # [A, M, N_cells]
    sgn_m = torch.where(c_rel_src >= 0.0, torch.ones_like(c_rel_src), -torch.ones_like(c_rel_src))
    tau_cur = torch.where(torch.abs(c_rel_src) > 2.0, torch.clamp(tau_launch_b, min=0.0), torch.zeros_like(tau_launch_b))

    # Precompute launch masks [A, Nz, 1, N_cells] outside the vertical loop (zero GPU->CPU sync)
    k_grid = torch.arange(nz, device=device).view(1, nz, 1)
    is_launch_all = (k_launch_b.unsqueeze(1) == k_grid).unsqueeze(2)     # [A, Nz, 1, N_cells]
    above_launch_all = (k_launch_b.unsqueeze(1) <= k_grid).unsqueeze(2)  # [A, Nz, 1, N_cells]

    # Precompute interface density [Nz, N_cells], interface stability [Nz, N_cells], and axis interface winds
    rho_w_all = torch.empty_like(rho_d)
    rho_w_all[:-1] = 0.5 * (rho_d[:-1] + rho_d[1:])
    rho_w_all[-1] = rho_d[-1]

    n_w_all = torch.empty_like(rho_d)
    n_w_all[:-1] = torch.clamp(n_int, min=5.0e-3)
    n_w_all[-1] = torch.clamp(n_int[-1], min=5.0e-3)

    u_w_all = torch.empty_like(u_proj_b)
    u_w_all[:, :-1] = 0.5 * (u_proj_b[:, :-1] + u_proj_b[:, 1:])
    u_w_all[:, -1] = u_proj_b[:, -1]

    inv_mass_dz = 1.0 / torch.clamp(rho_d * dz_c, min=1.0e-4)  # [Nz, N_cells]
    inv_nb = 1.0 / float(max(int(c_bins.numel()) - 1, 1))
    sat_prefac = 0.5 * k_h * inv_nb
    sat_base_all = sat_prefac * (rho_w_all / n_w_all).view(1, nz, 1, n_cells)  # [1, Nz, 1, N_cells]
    eff_view = effgw_b.view(n_axes, 1, 1)
    inv_cds = 1.0 / 24.0

    c_min_crit = 2.0
    inv_2dt = 0.5 / max(dt, 1.0)
    du_dt = torch.zeros((n_axes, nz, n_cells), device=device, dtype=dtype)
    tau_prev = torch.zeros_like(tau_cur)

    for k in range(nz):
        tau_in = torch.where(is_launch_all[:, k], tau_cur, tau_prev)
        tau_in = torch.where(above_launch_all[:, k], tau_in, torch.zeros_like(tau_in))

        c_hat = c_bins_b - u_w_all[:, k].unsqueeze(1)          # [A, M, N_cells]
        crit = (c_hat * sgn_m) <= c_min_crit
        ac = torch.abs(c_hat)
        # Hines (1997) / Scinocca (2003) Doppler-spread spectral-bin saturation (c_ds = 14 m/s)
        c_eff = ac / (1.0 + ac * inv_cds)
        tau_sat = sat_base_all[:, k] * (c_eff * c_eff * c_eff)
        tau_out = torch.where(crit, torch.zeros_like(tau_in), torch.minimum(tau_in, tau_sat))

        dtau_k = torch.clamp(tau_in - tau_out, min=0.0)
        c_diff_k = c_bins_b - u_proj_b[:, k].unsqueeze(1)
        raw_acc_m = eff_view * (sgn_m * dtau_k) * inv_mass_dz[k].view(1, 1, n_cells)
        max_acc_m = inv_2dt * torch.abs(c_diff_k)
        du_dt[:, k] = torch.clamp(raw_acc_m, min=-max_acc_m, max=max_acc_m).sum(dim=1)

        tau_prev = tau_out

    return torch.clamp(du_dt, min=-NGWD_TEND_MAX, max=NGWD_TEND_MAX)


def _deposit_sp_lid_gw_flux(
    rho_d: torch.Tensor,
    theta_v: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    z_rel_c: torch.Tensor,
    dz_c: torch.Tensor,
    sp_gw_tau_x: torch.Tensor,
    sp_gw_tau_y: torch.Tensor,
    k_lid: int,
    k_h: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Propagate resolved SP-CRM lid GW momentum flux (`k >= k_lid`) with Lindzen saturation."""
    nz = int(rho_d.shape[0])
    du_out = torch.zeros_like(u_cell)
    dv_out = torch.zeros_like(v_cell)
    kl = int(k_lid)
    if kl < 2 or kl >= nz - 1:
        return du_out, dv_out

    sp_gw_tau_x = torch.nan_to_num(sp_gw_tau_x, nan=0.0, posinf=0.0, neginf=0.0)
    sp_gw_tau_y = torch.nan_to_num(sp_gw_tau_y, nan=0.0, posinf=0.0, neginf=0.0)
    tau_0 = torch.clamp(torch.hypot(sp_gw_tau_x, sp_gw_tau_y), min=0.0, max=0.30)
    ex = torch.where(tau_0 > 1.0e-12, sp_gw_tau_x / torch.clamp(tau_0, min=1.0e-12), torch.zeros_like(tau_0))
    ey = torch.where(tau_0 > 1.0e-12, sp_gw_tau_y / torch.clamp(tau_0, min=1.0e-12), torch.zeros_like(tau_0))

    dz_int = torch.clamp(z_rel_c[1:] - z_rel_c[:-1], min=10.0)
    thv_int = torch.clamp(0.5 * (theta_v[1:] + theta_v[:-1]), min=180.0)
    n2_up = torch.clamp((C.GRAVITY / thv_int[kl - 1 :]) * (theta_v[kl:] - theta_v[kl - 1 : -1]) / dz_int[kl - 1 :], 2.5e-5, 1.6e-3)
    n_up = torch.sqrt(n2_up)

    u_proj = u_cell * ex.unsqueeze(0) + v_cell * ey.unsqueeze(0)
    u_lid = u_proj[kl : kl + 1]
    c_rel = torch.clamp(24.0 - (u_proj[kl:] - u_lid), min=0.0)
    # Lindzen (1981) saturation flux 0.5 * rho * k_h * c_rel^3 / N (AOBA Formulation Eq. 8.12b)
    tau_sat = 0.5 * max(float(k_h), 1.0e-6) * rho_d[kl:] * (c_rel ** 3) / n_up

    tau_env = torch.minimum(tau_0.unsqueeze(0).expand_as(tau_sat), tau_sat)
    tau_int = torch.cummin(tau_env, dim=0).values
    tau_bot = torch.cat([tau_0.unsqueeze(0), tau_int[:-1]], dim=0)
    d_tau = torch.clamp(tau_bot - tau_int, min=0.0)
    # Deposit residual unbroken top stress gently across upper sponge layers
    n_spg = min(3, int(d_tau.shape[0]))
    if n_spg > 0:
        d_tau[-n_spg:] = d_tau[-n_spg:] + tau_int[-1:] / float(n_spg)

    mass_up = torch.clamp(rho_d[kl:] * dz_c[kl:], min=1.0e-4)
    acc_mag = torch.clamp(NGWD_CONV_EFF * (d_tau / mass_up), max=NGWD_TEND_MAX)
    du_out[kl:] = acc_mag * ex.unsqueeze(0)
    dv_out[kl:] = acc_mag * ey.unsqueeze(0)
    return du_out, dv_out


# AOBA Formulation Eqs. (8.10)-(8.12)
def compute_nonorographic_gwd(
    mesh: SCVTMesh,
    rho_d: torch.Tensor,
    pres_c: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    theta_m: torch.Tensor,
    z_rel_c: torch.Tensor,
    dz_c: torch.Tensor,
    q_conv_c: torch.Tensor | None,
    dt: float,
    n_phase_bins: int = 23,
    q_v: torch.Tensor | None = None,
    q_c: torch.Tensor | None = None,
    q_i: torch.Tensor | None = None,
    sp_gw_tau_x: torch.Tensor | None = None,
    sp_gw_tau_y: torch.Tensor | None = None,
    k_sp_lid: int | None = None,
    sp_gw_mask: torch.Tensor | None = None,
    theta_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute total map-free non-orographic GWD acceleration ``(du_ngwd, dv_ngwd)`` ``[Nz, N_cells]``.

    Combines (in a single sync-free batched GPU pass):
    - Frontal/jet-exit gravity waves triggered by SCVT 2D frontogenesis near 600 hPa
      (Charron & Manzini, 2002; Richter et al., 2010).
    - Convectively generated gravity waves diagnosed from 1:1 CRM diabatic heating ``q_conv_c``
      (Beres et al., 2004, 2005; Richter et al., 2010), or resolved SP-CRM lid wave momentum
      flux ``(sp_gw_tau_x, sp_gw_tau_y)`` launched strictly above ``k_sp_lid``.
    """
    nz, n_cells = rho_d.shape
    dtype = rho_d.dtype
    device = rho_d.device

    if nz < 4:
        z = torch.zeros_like(u_cell)
        return z, z

    if can_use_cuda_graph(device):
        has_q = q_conv_c is not None
        has_qv = q_v is not None
        has_qci = has_qv and (q_c is not None) and (q_i is not None)
        has_sp_gw = (sp_gw_tau_x is not None) and (sp_gw_tau_y is not None) and (k_sp_lid is not None)
        has_sp_mask = has_sp_gw and (sp_gw_mask is not None)
        has_tv = theta_v is not None
        live_in = [rho_d, pres_c, u_cell, v_cell, theta_m, z_rel_c, dz_c]
        if has_q:
            assert q_conv_c is not None
            live_in.append(q_conv_c)
        if has_qv:
            assert q_v is not None
            live_in.append(q_v)
        if has_qci:
            assert q_c is not None and q_i is not None
            live_in.extend([q_c, q_i])
        if has_sp_gw:
            assert sp_gw_tau_x is not None and sp_gw_tau_y is not None
            live_in.extend([sp_gw_tau_x, sp_gw_tau_y])
            if has_sp_mask:
                assert sp_gw_mask is not None
                live_in.append(sp_gw_mask)
        if has_tv:
            assert theta_v is not None
            live_in.append(theta_v)
        g_key = (
            "nonoro_gwd",
            nz,
            n_cells,
            int(mesh.cells_on_edge.data_ptr()),
            str(device),
            str(dtype),
            bool(has_q),
            bool(has_qv),
            bool(has_qci),
            bool(has_sp_gw),
            bool(has_sp_mask),
            bool(has_tv),
            int(k_sp_lid) if k_sp_lid is not None else -1,
            int(n_phase_bins),
            round(float(dt), 6),
        )

        def _cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            idx = 7
            qc_in = inp[idx] if has_q else None
            if has_q:
                idx += 1
            qv_in = inp[idx] if has_qv else None
            if has_qv:
                idx += 1
            q_liq = inp[idx] if has_qci else None
            q_ice = inp[idx + 1] if has_qci else None
            if has_qci:
                idx += 2
            gw_tx = inp[idx] if has_sp_gw else None
            gw_ty = inp[idx + 1] if has_sp_gw else None
            if has_sp_gw:
                idx += 2
            gw_mask = inp[idx] if has_sp_mask else None
            if has_sp_mask:
                idx += 1
            tv_in = inp[idx] if has_tv else None
            du_o, dv_o = _compute_nonorographic_gwd_impl(
                mesh, inp[0], inp[1], inp[2], inp[3], inp[4], inp[5], inp[6],
                qc_in, dt, n_phase_bins, q_v=qv_in, q_c=q_liq, q_i=q_ice,
                sp_gw_tau_x=gw_tx, sp_gw_tau_y=gw_ty, k_sp_lid=k_sp_lid, sp_gw_mask=gw_mask,
                theta_v=tv_in,
            )
            return [du_o, dv_o]

        out = run_cuda_graph_cached(g_key, live_in, _cg_body, warmup_calls=0, clone_outputs=True)
        return out[0], out[1]

    return _compute_nonorographic_gwd_impl(
        mesh, rho_d, pres_c, u_cell, v_cell, theta_m, z_rel_c, dz_c, q_conv_c, dt, n_phase_bins,
        q_v=q_v, q_c=q_c, q_i=q_i,
        sp_gw_tau_x=sp_gw_tau_x, sp_gw_tau_y=sp_gw_tau_y, k_sp_lid=k_sp_lid, sp_gw_mask=sp_gw_mask,
        theta_v=theta_v,
    )


def _compute_nonorographic_gwd_impl(
    mesh: SCVTMesh,
    rho_d: torch.Tensor,
    pres_c: torch.Tensor,
    u_cell: torch.Tensor,
    v_cell: torch.Tensor,
    theta_m: torch.Tensor,
    z_rel_c: torch.Tensor,
    dz_c: torch.Tensor,
    q_conv_c: torch.Tensor | None,
    dt: float,
    n_phase_bins: int = 23,
    q_v: torch.Tensor | None = None,
    q_c: torch.Tensor | None = None,
    q_i: torch.Tensor | None = None,
    sp_gw_tau_x: torch.Tensor | None = None,
    sp_gw_tau_y: torch.Tensor | None = None,
    k_sp_lid: int | None = None,
    sp_gw_mask: torch.Tensor | None = None,
    theta_v: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    nz, n_cells = rho_d.shape
    dtype = rho_d.dtype
    device = rho_d.device

    if theta_v is None:
        theta_v = theta_m
        if q_v is not None:
            qc_t = q_c if q_c is not None else torch.zeros_like(q_v)
            qi_t = q_i if q_i is not None else torch.zeros_like(q_v)
            theta_v = theta_m * (1.0 + C.ZVIR * q_v - qc_t - qi_t) / torch.clamp(1.0 + C.RV_OVER_RD * q_v, min=1.0)

    # Discrete ground-based phase-speed spectrum [-c_max, ..., +c_max]
    n_bins = max(int(n_phase_bins), 5)
    c_bins = torch.linspace(-NGWD_CMAX, NGWD_CMAX, n_bins, device=device, dtype=dtype)
    dc = float((2.0 * NGWD_CMAX) / max(n_bins - 1, 1))
    k_h = 2.0 * math.pi / max(NGWD_WAVELENGTH_M, 1.0e4)
    use_front = NGWD_FRONT_TAU0 > 0.0 and NGWD_FRONT_EFF > 0.0
    use_conv_cfg = q_conv_c is not None and NGWD_CONV_TAU0 > 0.0 and NGWD_CONV_EFF > 0.0
    use_sp_lid = (sp_gw_tau_x is not None) and (sp_gw_tau_y is not None) and (k_sp_lid is not None)
    if use_sp_lid:
        if sp_gw_mask is None:
            use_conv = False
        else:
            use_conv = use_conv_cfg
            lid_active = sp_gw_mask > 0.5
            assert sp_gw_tau_x is not None and sp_gw_tau_y is not None
            sp_gw_tau_x = torch.where(lid_active, sp_gw_tau_x, torch.zeros_like(sp_gw_tau_x))
            sp_gw_tau_y = torch.where(lid_active, sp_gw_tau_y, torch.zeros_like(sp_gw_tau_y))
            if use_conv:
                assert q_conv_c is not None
                q_conv_c = torch.where(
                    lid_active.unsqueeze(0),
                    torch.zeros_like(q_conv_c),
                    q_conv_c,
                )
    else:
        use_conv = use_conv_cfg

    if not use_front and not use_conv and not use_sp_lid:
        z = torch.zeros_like(u_cell)
        return z, z

    # Scale-aware gray-zone attenuation as resolved mesh approaches 50 km
    dx_mean = getattr(mesh, "_dc_edge_mean_m", None)
    if dx_mean is None:
        dx_mean = float(mesh.dc_edge.mean().item())
        setattr(mesh, "_dc_edge_mean_m", dx_mean)
    r_ng = max(float(dx_mean), 1.0) / 25000.0
    f_gw_ng = (r_ng * r_ng) / (1.0 + r_ng * r_ng)
    front_tau0_eff = NGWD_FRONT_TAU0 * f_gw_ng
    conv_tau0_eff = NGWD_CONV_TAU0 * f_gw_ng

    if can_use_crm_metal(rho_d) and nz <= 64 and n_bins <= 32 and (use_front or use_conv):
        k_fr_idx = u_fr = v_fr = fr_active = None
        if use_front:
            k_fr_idx, th_fr, u_fr, v_fr = dispatch_ngwd_front_extract_metal(
                pres_c=pres_c, theta_m=theta_v, u_cell=u_cell, v_cell=v_cell,
                p_target_pa=NGWD_FRONT_LAUNCH_HPA * 100.0,
            )
            ff = compute_frontogenesis_2d(mesh, th_fr, u_fr, v_fr)
            ff_ratio = (ff - NGWD_FRONT_THRESH) / max(NGWD_FRONT_THRESH, 1.0e-18)
            fr_active = torch.sigmoid(2.5 * ff_ratio) * (ff > 0.5 * NGWD_FRONT_THRESH).to(dtype)
        du_m, dv_m = dispatch_ngwd_full_metal(
            rho_d=rho_d, pres_c=pres_c, u_cell=u_cell, v_cell=v_cell,
            theta_m=theta_v, z_rel_c=z_rel_c, dz_c=dz_c, q_conv_c=q_conv_c,
            fr_active=fr_active, k_fr_idx=k_fr_idx, u_fr=u_fr, v_fr=v_fr,
            c_bins=c_bins, use_front=use_front, use_conv=use_conv,
            k_h=k_h, dt=dt, tend_max=NGWD_TEND_MAX,
            front_tau0=front_tau0_eff, front_cw=NGWD_FRONT_CW, front_eff=NGWD_FRONT_EFF, dc=dc,
            conv_tau0=conv_tau0_eff, conv_qref=NGWD_CONV_QREF, conv_eff=NGWD_CONV_EFF,
            bg_eff_factor=NGWD_BG_EFF_FACTOR, doppler_spread_ms=NGWD_DOPPLER_SPREAD_MS,
            conv_depth_scale=NGWD_CONV_DEPTH_SCALE,
        )
        if use_sp_lid:
            assert sp_gw_tau_x is not None and sp_gw_tau_y is not None and k_sp_lid is not None
            from aoba.kernels import dispatch_sp_lid_gw_deposit_metal

            du_m, dv_m = dispatch_sp_lid_gw_deposit_metal(
                rho_d=rho_d, theta_v=theta_v, u_cell=u_cell, v_cell=v_cell,
                z_rel_c=z_rel_c, dz_c=dz_c,
                sp_gw_tau_x=sp_gw_tau_x, sp_gw_tau_y=sp_gw_tau_y,
                k_lid=int(k_sp_lid), k_h=k_h,
                gravity=C.GRAVITY, conv_eff=NGWD_CONV_EFF, tend_max=NGWD_TEND_MAX,
                du_io=du_m, dv_io=dv_m,
            )
        return du_m, dv_m

    # 1. Brunt-Vaisala frequency N at internal interfaces [Nz - 1, N_cells] using virtual theta_v
    dz_int = torch.clamp(z_rel_c[1:] - z_rel_c[:-1], min=10.0)
    thv_int = torch.clamp(0.5 * (theta_v[1:] + theta_v[:-1]), min=180.0)
    n2_int = torch.clamp((C.GRAVITY / thv_int) * (theta_v[1:] - theta_v[:-1]) / dz_int, 2.5e-5, 1.6e-3)
    n_int = torch.sqrt(n2_int)

    u_proj_list: list[torch.Tensor] = []
    tau_list: list[torch.Tensor] = []
    k_launch_list: list[torch.Tensor] = []
    u_src_list: list[torch.Tensor] = []
    eff_list: list[float] = []

    if use_front:
        p_target_pa = NGWD_FRONT_LAUNCH_HPA * 100.0
        k_fr_idx = torch.clamp(torch.argmin(torch.abs(pres_c - p_target_pa), dim=0), min=1, max=nz - 2)
        c_ar = torch.arange(n_cells, device=device)

        th_fr = theta_v[k_fr_idx, c_ar]
        u_fr = u_cell[k_fr_idx, c_ar]
        v_fr = v_cell[k_fr_idx, c_ar]

        ff = compute_frontogenesis_2d(mesh, th_fr, u_fr, v_fr)
        ff_ratio = (ff - NGWD_FRONT_THRESH) / max(NGWD_FRONT_THRESH, 1.0e-18)
        fr_active = torch.sigmoid(2.5 * ff_ratio) * (ff > 0.5 * NGWD_FRONT_THRESH).to(dtype)

        spd_fr = torch.sqrt(u_fr * u_fr + v_fr * v_fr + 1.0e-4)
        ux_fr = u_fr / spd_fr
        uy_fr = v_fr / spd_fr
        u_proj_fr = u_cell * ux_fr.unsqueeze(0) + v_cell * uy_fr.unsqueeze(0)

        cw = max(NGWD_FRONT_CW, 5.0)
        c_rel = c_bins.unsqueeze(1) - spd_fr.unsqueeze(0)
        gauss = torch.exp(-((c_rel / cw) ** 2))
        gauss = torch.where(torch.abs(c_rel) > 2.0, gauss, torch.zeros_like(gauss))
        norm_g = torch.clamp(gauss.sum(dim=0, keepdim=True), min=1.0e-6)
        tau_fr_m = (front_tau0_eff * fr_active).unsqueeze(0) * (gauss / norm_g)

        u_proj_list.append(u_proj_fr)
        tau_list.append(tau_fr_m)
        k_launch_list.append(k_fr_idx)
        u_src_list.append(spd_fr)
        eff_list.append(NGWD_FRONT_EFF)

        # Spatially uniform, map-free isotropic 4-azimuth background gravity-wave spectrum
        # (Scinocca, 2003; Orr et al., 2010): launched along zonal & meridional axes at 600 hPa
        # with zero latitude/geographic tables, closing the winter mesospheric polar-night jet.
        for axis_bg, u_bg_src in ((u_cell, u_fr), (v_cell, v_fr)):
            c_rel_bg = c_bins.unsqueeze(1) - u_bg_src.unsqueeze(0)
            g_bg = torch.exp(-((c_rel_bg / cw) ** 2))
            g_bg = torch.where(torch.abs(c_rel_bg) > 2.0, g_bg, torch.zeros_like(g_bg))
            norm_bg = torch.clamp(g_bg.sum(dim=0, keepdim=True), min=1.0e-6)
            tau_bg_m = front_tau0_eff * (g_bg / norm_bg)

            u_proj_list.append(axis_bg)
            tau_list.append(tau_bg_m)
            k_launch_list.append(k_fr_idx)
            u_src_list.append(u_bg_src)
            eff_list.append(NGWD_BG_EFF_FACTOR * NGWD_FRONT_EFF)

    if use_conv:
        assert q_conv_c is not None
        q_pos = torch.clamp(q_conv_c, min=0.0)
        q_trop = torch.where(pres_c > 8000.0, q_pos, torch.zeros_like(q_pos))

        q_max, _ = q_trop.max(dim=0)
        has_conv = q_max > (0.05 * NGWD_CONV_QREF)
        in_heat = (q_trop > (0.10 * q_max.unsqueeze(0))) & has_conv.unsqueeze(0)
        h_depth = torch.clamp((dz_c * in_heat.to(dtype)).sum(dim=0), min=1000.0, max=16000.0)

        k_grid = torch.arange(nz, device=device).unsqueeze(1).expand(nz, n_cells)
        k_top_conv = torch.clamp(torch.where(in_heat, k_grid, torch.zeros_like(k_grid)).max(dim=0).values, min=1, max=nz - 2)

        w_q = q_trop * dz_c
        w_q_sum = torch.clamp(w_q.sum(dim=0), min=1.0e-12)
        u_h = (w_q * u_cell).sum(dim=0) / w_q_sum
        v_h = (w_q * v_cell).sum(dim=0) / w_q_sum
        n_c_pad = torch.cat([n_int, n_int[-1:]], dim=0)
        n_h = torch.clamp((w_q * n_c_pad).sum(dim=0) / w_q_sum, min=8.0e-3, max=2.5e-2)

        sigma_c = torch.clamp(0.60 * n_h * h_depth / math.pi, min=10.0, max=36.0)
        q_amp = torch.clamp(q_max / max(NGWD_CONV_QREF, 1.0e-8), max=4.0) ** 2
        tau_scale = torch.where(has_conv, conv_tau0_eff * q_amp, torch.zeros_like(q_max))

        for axis_u, u_src_ax in ((u_cell, u_h), (v_cell, v_h)):
            c_rel_c = c_bins.unsqueeze(1) - u_src_ax.unsqueeze(0)
            x_m = torch.abs(c_rel_c) / sigma_c.unsqueeze(0)
            spec = x_m * torch.exp(-0.5 * x_m * x_m)
            spec = torch.where(torch.abs(c_rel_c) > 2.0, spec, torch.zeros_like(spec))
            norm_s = torch.clamp(spec.sum(dim=0, keepdim=True), min=1.0e-6)
            tau_conv_m = (0.5 * tau_scale).unsqueeze(0) * (spec / norm_s)

            u_proj_list.append(axis_u)
            tau_list.append(tau_conv_m)
            k_launch_list.append(k_top_conv)
            u_src_list.append(u_src_ax)
            eff_list.append(NGWD_CONV_EFF)

    if not u_proj_list:
        if use_sp_lid:
            assert sp_gw_tau_x is not None and sp_gw_tau_y is not None and k_sp_lid is not None
            if can_use_crm_metal(rho_d):
                from aoba.kernels import dispatch_sp_lid_gw_deposit_metal

                return dispatch_sp_lid_gw_deposit_metal(
                    rho_d=rho_d, theta_v=theta_v, u_cell=u_cell, v_cell=v_cell,
                    z_rel_c=z_rel_c, dz_c=dz_c,
                    sp_gw_tau_x=sp_gw_tau_x, sp_gw_tau_y=sp_gw_tau_y,
                    k_lid=int(k_sp_lid), k_h=k_h,
                    gravity=C.GRAVITY, conv_eff=NGWD_CONV_EFF, tend_max=NGWD_TEND_MAX,
                )
            return _deposit_sp_lid_gw_flux(
                rho_d, theta_v, u_cell, v_cell, z_rel_c, dz_c, sp_gw_tau_x, sp_gw_tau_y, int(k_sp_lid), k_h,
            )
        z = torch.zeros_like(u_cell)
        return z, z

    eff_key = (device.type, resolve_device_index(device), dtype, tuple(float(v) for v in eff_list))
    eff_t = _NGWD_EFF_CACHE.get(eff_key)
    if eff_t is None:
        eff_t = torch.tensor(eff_list, device=device, dtype=dtype)
        _NGWD_EFF_CACHE[eff_key] = eff_t
    acc_all = _propagate_spectral_batched(
        rho_d=rho_d,
        u_proj_b=torch.stack(u_proj_list, dim=0),
        n_int=n_int,
        dz_c=dz_c,
        tau_launch_b=torch.stack(tau_list, dim=0),
        k_launch_b=torch.stack(k_launch_list, dim=0),
        c_bins=c_bins,
        u_src_b=torch.stack(u_src_list, dim=0),
        effgw_b=eff_t,
        k_h=k_h,
        dt=dt,
    )

    du_tot = torch.zeros_like(u_cell)
    dv_tot = torch.zeros_like(v_cell)
    idx_ax = 0
    if use_front:
        du_tot = du_tot + acc_all[idx_ax] * ux_fr.unsqueeze(0)
        dv_tot = dv_tot + acc_all[idx_ax] * uy_fr.unsqueeze(0)
        du_tot = du_tot + acc_all[idx_ax + 1]
        dv_tot = dv_tot + acc_all[idx_ax + 2]
        idx_ax += 3
    if use_conv:
        du_tot = du_tot + acc_all[idx_ax]
        dv_tot = dv_tot + acc_all[idx_ax + 1]
    if use_sp_lid:
        assert sp_gw_tau_x is not None and sp_gw_tau_y is not None and k_sp_lid is not None
        du_lid, dv_lid = _deposit_sp_lid_gw_flux(
            rho_d, theta_v, u_cell, v_cell, z_rel_c, dz_c, sp_gw_tau_x, sp_gw_tau_y, int(k_sp_lid), k_h,
        )
        du_tot = torch.clamp(du_tot + du_lid, min=-NGWD_TEND_MAX, max=NGWD_TEND_MAX)
        dv_tot = torch.clamp(dv_tot + dv_lid, min=-NGWD_TEND_MAX, max=NGWD_TEND_MAX)

    return du_tot, dv_tot
