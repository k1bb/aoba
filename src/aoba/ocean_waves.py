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
from aoba.kernels import dispatch_ocean_wave_swell_metal, get_active_gpu_backend
from aoba.runtime import can_use_cuda_graph, maybe_cuda_compile, run_cuda_graph_cached

PI: float = math.pi
RHO_AIR_REF: float = 1.225               # Reference surface air density [kg m^-3]
SQRT_CD_WAVE: float = math.sqrt(1.3e-3)  # Reference sqrt(C_d) for ocean-wave friction velocity [-]
TAU_WAVE_GROW_S: float = 6.0 * 3600.0    # Wind-sea growth relaxation time [s]
TAU_WAVE_DECAY_S: float = 18.0 * 3600.0  # Short-wave decay relaxation time [s]
SWELL_MFP_M: float = 6.0e5               # Effective isotropic swell propagation length scale [m]
U10_SPRAY_THRESH: float = 18.0           # Wind threshold for spume droplet generation [m s^-1]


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


def _get_wave_swell_geom(mesh: Any, dev: torch.device, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (str(dev), str(dtype))
    geom_cache = getattr(mesh, "_wave_swell_geom_cache", None)
    if geom_cache is not None and key in geom_cache:
        return geom_cache[key]
    eoc = mesh.edges_on_cell.to(device=dev)
    c0 = mesh.cells_on_edge[:, 0].to(device=dev)
    c1 = mesh.cells_on_edge[:, 1].to(device=dev)
    eoc_l = eoc.to(torch.long)
    c_self = torch.arange(int(mesh.n_cells), device=dev, dtype=torch.long).unsqueeze(1)
    nb_c = torch.where(c0.to(torch.long)[eoc_l] == c_self, c1.to(torch.long)[eoc_l], c0.to(torch.long)[eoc_l])
    active_eoc = (mesh.edge_sign_on_cell.to(device=dev) != 0).to(dtype).contiguous()
    inv_area_c = (1.0 / torch.clamp(mesh.area_cell.to(device=dev, dtype=dtype), min=1.0)).contiguous()
    res = (eoc.to(torch.int32).contiguous(), nb_c.to(torch.int32).contiguous(), active_eoc, inv_area_c)
    if geom_cache is None:
        geom_cache = {}
        setattr(mesh, "_wave_swell_geom_cache", geom_cache)
    geom_cache[key] = res
    return res


def _get_wave_ocn_idx(mesh: Any, is_ocean: torch.Tensor, dev: torch.device) -> tuple[torch.Tensor, int]:
    st = getattr(mesh, "surf_type", None) if mesh is not None else None
    if isinstance(st, torch.Tensor) and int(st.numel()) == int(is_ocean.numel()):
        key = ("st", int(st.data_ptr()), int(getattr(st, "_version", 0)), int(st.numel()), dev.type, dev.index)
    else:
        key = ("io", int(is_ocean.data_ptr()), int(is_ocean.numel()), dev.type, dev.index)
    idx_cache = getattr(mesh, "_wave_ocn_idx_cache", None)
    if idx_cache is not None and key in idx_cache:
        return idx_cache[key]
    ocn_idx = torch.nonzero(is_ocean.to(device=dev) > 0.5, as_tuple=False).reshape(-1).to(torch.int32).contiguous()
    res = (ocn_idx, int(ocn_idx.numel()))
    if idx_cache is None:
        idx_cache = {}
        setattr(mesh, "_wave_ocn_idx_cache", idx_cache)
    elif len(idx_cache) >= 8:
        idx_cache.clear()
    idx_cache[key] = res
    return res


def _step_ocean_waves_core(
    hs_in: torch.Tensor,
    tp_in: torch.Tensor,
    u10_ocn: torch.Tensor,
    f_seaice: torch.Tensor,
    is_ocean: torch.Tensor,
    dt: float,
    mesh: Any | None,
    n_sub: int,
    use_gpu_swell: bool,
    ocn_c_idx: torch.Tensor | None = None,
    n_ocn_c: int = -1,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    dtype = hs_in.dtype
    dev = hs_in.device
    ocn_f = is_ocean.to(dtype)
    open_f = torch.clamp(1.0 - torch.clamp(f_seaice, 0.0, 1.0), 0.0, 1.0) * ocn_f
    u10 = torch.clamp(u10_ocn, min=0.0, max=65.0) * open_f

    hs_cur = hs_in
    tp_cur = tp_in
    if mesh is not None and int(mesh.n_edges) > 0:
        c0 = mesh.cells_on_edge[:, 0]
        c1 = mesh.cells_on_edge[:, 1]
        e_w = torch.clamp(hs_in, min=0.0, max=20.0) ** 2 * open_f
        tp_cl = torch.clamp(tp_in, min=2.5, max=22.0)
        p_w = e_w * tp_cl

        cg_cell = (C.GRAVITY * tp_cl) / (4.0 * PI)
        cg_e = 0.5 * (cg_cell[c0] + cg_cell[c1])
        w_open_e = open_f[c0] * open_f[c1]
        dc_e = torch.clamp(mesh.dc_edge.to(dtype), min=1.0)
        dv_e = mesh.dv_edge.to(dtype)
        area_c = torch.clamp(mesh.area_cell.to(dtype), min=1.0)

        k_sw_e = 0.5 * cg_e * torch.clamp(dc_e, min=SWELL_MFP_M)
        g_raw = w_open_e * k_sw_e * (dv_e / dc_e)

        dt_f = float(dt)
        dt_sub = dt_f / float(n_sub)
        s_cell = torch.zeros_like(e_w)
        s_cell.scatter_add_(0, c0, dt_sub * g_raw / area_c[c0])
        s_cell.scatter_add_(0, c1, dt_sub * g_raw / area_c[c1])
        s_edge_max = torch.maximum(s_cell[c0], s_cell[c1])
        g_eff = torch.where(s_edge_max > 0.42, g_raw * (0.42 / torch.clamp(s_edge_max, min=0.42)), g_raw)
        coeff_e = dt_sub * g_eff

        if use_gpu_swell:
            eoc_i32, nb_c_i32, active_eoc, inv_area_c = _get_wave_swell_geom(mesh, dev, dtype)
            e_cur, p_cur = dispatch_ocean_wave_swell_metal(
                e_init=e_w,
                p_init=p_w,
                open_f=open_f,
                coeff_e=coeff_e,
                is_ocn_f=ocn_f,
                eoc_i32=eoc_i32,
                nb_c_i32=nb_c_i32,
                active_eoc=active_eoc,
                inv_area_c=inv_area_c,
                n_sub=n_sub,
                ocn_c_idx=ocn_c_idx,
                n_ocn_c=n_ocn_c,
            )
        else:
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
        hs_cur = torch.sqrt(e_new)
        tp_cur = torch.where(
            e_new > 1.0e-4,
            torch.clamp(p_new / torch.clamp(e_new, min=1.0e-4), min=2.5, max=22.0),
            tp_cl,
        )

    hs_eq = torch.clamp(0.0246 * u10 * u10, min=0.0, max=18.0) * open_f
    tp_eq = torch.clamp(0.81 * u10, min=2.5, max=20.0) * open_f + 2.5 * (1.0 - open_f)

    r_grow = -math.expm1(-float(dt) / TAU_WAVE_GROW_S)
    tau_dec_cell = TAU_WAVE_DECAY_S * torch.clamp((tp_cur / 8.0) ** 1.5, min=1.0, max=4.0)
    r_dec = -torch.expm1(-float(dt) / tau_dec_cell)
    r_hs = torch.where(hs_eq >= hs_cur, torch.full_like(hs_eq, r_grow), r_dec)
    r_tp = torch.where(tp_eq >= tp_cur, torch.full_like(tp_eq, r_grow), r_dec)

    hs_out = torch.clamp(hs_cur + (hs_eq - hs_cur) * r_hs, min=0.0, max=20.0) * open_f
    tp_out = torch.clamp(tp_cur + (tp_eq - tp_cur) * r_tp, min=2.5, max=22.0)

    u_s = torch.clamp((PI ** 3) * (hs_out ** 2) / (C.GRAVITY * (tp_out ** 3)), min=0.0, max=1.2) * open_f
    u_star_a = SQRT_CD_WAVE * torch.clamp(u10, min=0.5)
    u_star_w = u_star_a * math.sqrt(RHO_AIR_REF / C.RHO_SEAWATER)
    la_t = torch.sqrt(torch.clamp(u_star_w / torch.clamp(u_s, min=1.0e-4), min=0.04, max=25.0))
    e_lang = torch.sqrt(1.0 + 0.08 / (la_t ** 4) + 0.04 / (la_t ** 2))
    lang_out = torch.where(open_f > 0.1, torch.clamp(e_lang, min=1.0, max=2.2), torch.ones_like(e_lang))

    c_p = (C.GRAVITY * tp_out) / (2.0 * PI)
    wave_age = torch.clamp(c_p / torch.clamp(u_star_a, min=0.05), min=5.0, max=60.0)
    drag_m = torch.clamp((25.0 / wave_age) ** 0.25, min=0.85, max=1.35)
    drag_out = torch.where(open_f > 0.1, drag_m, torch.ones_like(drag_m))
    return hs_out, tp_out, u_s, lang_out, drag_out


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
    dev = waves.hs_m.device
    n_sub = 1
    if mesh is not None and int(mesh.n_edges) > 0:
        s_rate_max = getattr(mesh, "_swell_cfl_rate_max", None)
        if s_rate_max is None:
            c0 = mesh.cells_on_edge[:, 0]
            c1 = mesh.cells_on_edge[:, 1]
            dc_e = torch.clamp(mesh.dc_edge.to(dtype), min=1.0)
            dv_e = mesh.dv_edge.to(dtype)
            area_c = torch.clamp(mesh.area_cell.to(dtype), min=1.0)
            cg_max = (C.GRAVITY * 22.0) / (4.0 * PI)
            g_bound = (0.5 * cg_max * torch.clamp(dc_e, min=SWELL_MFP_M)) * (dv_e / dc_e)
            s_bound = torch.zeros_like(waves.hs_m)
            s_bound.scatter_add_(0, c0, g_bound / area_c[c0])
            s_bound.scatter_add_(0, c1, g_bound / area_c[c1])
            s_rate_max = float(s_bound.max().item())
            setattr(mesh, "_swell_cfl_rate_max", s_rate_max)
        n_sub = min(max(int(math.ceil((float(dt) * s_rate_max) / 0.40)), 1), 32)

    use_gpu_swell = (
        mesh is not None
        and int(mesh.n_edges) > 0
        and dtype == torch.float32
        and get_active_gpu_backend(dev) in ("mps", "cuda")
    )
    ocn_c_idx: torch.Tensor | None = None
    n_ocn_c = -1
    if use_gpu_swell:
        ocn_c_idx, n_ocn_c = _get_wave_ocn_idx(mesh, is_ocean, dev)
    if can_use_cuda_graph(dev) and mesh is not None and int(mesh.n_edges) > 0:
        _get_wave_swell_geom(mesh, dev, dtype)
        g_key = (
            "ocean_waves",
            int(waves.hs_m.numel()),
            int(mesh.n_edges),
            int(mesh.cells_on_edge.data_ptr()),
            int(ocn_c_idx.data_ptr()) if ocn_c_idx is not None else 0,
            int(n_ocn_c),
            round(float(dt), 6),
            n_sub,
            bool(use_gpu_swell),
        )

        def _cg_wave(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            return list(
                _step_ocean_waves_core(
                    inp[0], inp[1], inp[2], inp[3], inp[4], dt, mesh, n_sub, use_gpu_swell, ocn_c_idx, n_ocn_c
                )
            )

        out = run_cuda_graph_cached(
            g_key,
            [waves.hs_m, waves.tp_s, u10_ocn, f_seaice, is_ocean],
            _cg_wave,
            warmup_calls=0,
            clone_outputs=False,
            pool_tag="ocean_waves",
        )
        waves.hs_m.copy_(out[0])
        waves.tp_s.copy_(out[1])
        waves.u_stokes_ms.copy_(out[2])
        waves.langmuir_fac.copy_(out[3])
        waves.drag_mod.copy_(out[4])
        return

    hs_out, tp_out, u_s, lang_out, drag_out = _step_ocean_waves_core(
        waves.hs_m, waves.tp_s, u10_ocn, f_seaice, is_ocean, dt, mesh, n_sub, use_gpu_swell, ocn_c_idx, n_ocn_c
    )
    waves.hs_m = hs_out
    waves.tp_s = tp_out
    waves.u_stokes_ms = u_s
    waves.langmuir_fac = lang_out
    waves.drag_mod = drag_out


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
    d_sh = torch.clamp(25.0 * spray_fac * (dt_sa / 2.0) - 0.10 * d_lh, min=-150.0, max=150.0)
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
