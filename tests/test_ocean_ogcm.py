"""Verification tests for AOBA's 3D multi-layer SCVT OGCM and dynamic sea-ice drift.

Validates:
1. Exact global enthalpy and salt conservation over wind-driven multi-step integration
   with GM bolus transport, Redi diffusion, barotropic free surface, and vertical mixing.
2. Exact constant-field preservation (uniform T & S remain constant under wind stress).
3. Nonlinear EOS (Roquet et al., 2015) cabbeling / haline contraction and convective
   adjustment mixing dense cold/salty polar surface water into deep layers.
4. Conservative dynamic sea-ice drift with zero coastline leakage.
5. Selectable `ocean_mode="ogcm_3d"` vs `ocean_mode="ekman_sw"` in `step_aoba_model`
   on both CPU and Apple Silicon `mps`.
"""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from aoba import constants as C
from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.ocean_ogcm import (
    S_REF_PSU,
    compute_seawater_density_anomaly,
    init_ogcm_state,
    step_ogcm_voronoi,
    step_seaice_drift_voronoi,
)
from aoba.scvt_mesh import build_scvt_mesh
from aoba.surface import SURF_LAND, SURF_OCEAN, init_surface_state


def _make_basin_mesh_and_sfc(device: str = "cpu"):
    mesh = build_scvt_mesh(glevel=2, device=device)
    # Create realistic continent + mid-ocean ridge bathymetry for zero-flux coastal checks
    lat = mesh.lat_cell
    lon = mesh.lon_cell
    is_land = (lat > -0.3) & (lat < 0.7) & (lon > -0.6) & (lon < 0.6)
    mesh.surf_type = torch.where(is_land, torch.full_like(mesh.surf_type, SURF_LAND), torch.full_like(mesh.surf_type, SURF_OCEAN))
    mesh.z_bed = torch.where(
        is_land,
        torch.full((mesh.n_cells,), 300.0, device=device),
        -3500.0 + 1500.0 * torch.cos(2.0 * lon),  # 2000..5000 m submarine ridges
    )
    sfc = init_surface_state(mesh.surf_type, t_init=290.0, h_ml_ocean=50.0)
    # Meridional SST gradient (300 K equator -> 274 K poles)
    sfc.t_ocean_ml = torch.clamp(274.0 + 26.0 * (torch.cos(lat) ** 2), min=C.T_FREEZE_OCEAN + 0.5)
    return mesh, sfc


def _total_heat_and_salt(ogcm, mesh) -> tuple[float, float]:
    h_eff = ogcm.h_c.clone()
    h_eff[0] = torch.where(ogcm.wet_c[0], torch.clamp(ogcm.h_c[0] + ogcm.eta, min=10.0), torch.zeros_like(ogcm.eta))
    vol = h_eff * mesh.area_cell.unsqueeze(0)
    heat = float((vol * ogcm.temp).sum().item())
    salt = float((vol * ogcm.sal).sum().item())
    return heat, salt


def test_ogcm_constant_preservation_and_global_conservation() -> None:
    mesh, sfc = _make_basin_mesh_and_sfc("cpu")
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=10)
    zeros = torch.zeros(mesh.n_cells)
    # Realistic zonal trade-wind & westerly stress profile
    lat = mesh.lat_cell
    tau_x = 0.12 * torch.cos(3.0 * lat)  # atmospheric upward stress -> -tau_x acts on ocean
    tau_y = 0.03 * torch.sin(2.0 * lat)

    # 1. Exact constant-field preservation under strong wind forcing
    ogcm_const = init_ogcm_state(sfc, mesh, nz_ocn=10)
    ogcm_const.temp = torch.where(ogcm_const.wet_c, torch.full_like(ogcm_const.temp, 286.0), ogcm_const.temp)
    ogcm_const.sal = torch.where(ogcm_const.wet_c, torch.full_like(ogcm_const.sal, 34.7), ogcm_const.sal)
    sfc_const = init_surface_state(mesh.surf_type, t_init=286.0, h_ml_ocean=50.0)
    for _ in range(10):
        step_ogcm_voronoi(
            ogcm_const, sfc_const, mesh, tau_x, tau_y, zeros,
            zeros, zeros, zeros, zeros, dt=720.0, enable_seaice_drift=False,
        )
    t_err = float((ogcm_const.temp[ogcm_const.wet_c] - 286.0).abs().max().item())
    s_err = float((ogcm_const.sal[ogcm_const.wet_c] - 34.7).abs().max().item())
    assert t_err < 1.0e-3, f"Constant T drift={t_err}"
    assert s_err < 1.0e-3, f"Constant S drift={s_err}"

    # 2. Exact global heat & salt conservation with 3D stratification, GM bolus, Redi & wind stress
    # Inject a salty tropical anomaly & cold polar anomaly (without surface freezing)
    ogcm.sal[0] = torch.where(ogcm.wet_c[0], 34.7 + 1.0 * torch.cos(lat), ogcm.sal[0])
    h0, s0 = _total_heat_and_salt(ogcm, mesh)
    for _ in range(15):
        step_ogcm_voronoi(
            ogcm, sfc, mesh, tau_x, tau_y, zeros,
            zeros, zeros, zeros, zeros, dt=720.0, enable_seaice_drift=False,
        )
    h1, s1 = _total_heat_and_salt(ogcm, mesh)
    rel_h = abs(h1 - h0) / abs(h0)
    rel_s = abs(s1 - s0) / abs(s0)
    assert rel_h < 2.0e-5, f"Heat conservation rel_err={rel_h:.3e}"
    assert rel_s < 2.0e-5, f"Salt conservation rel_err={rel_s:.3e}"
    assert float(ogcm.u_edge.abs().max().item()) > 1.0e-3
    assert torch.isfinite(ogcm.temp).all() and torch.isfinite(ogcm.sal).all()


def test_nonlinear_eos_and_polar_convective_adjustment() -> None:
    # Haline contraction > thermal expansion at freezing polar T (Roquet et al. 2015)
    t_cold = torch.tensor([272.0])
    t_warm = torch.tensor([295.0])
    s_lo = torch.tensor([34.0])
    s_hi = torch.tensor([35.0])
    z0 = torch.tensor([100.0])
    assert float(compute_seawater_density_anomaly(t_cold, s_hi, z0)) > float(compute_seawater_density_anomaly(t_cold, s_lo, z0))
    assert float(compute_seawater_density_anomaly(t_cold, s_lo, z0)) > float(compute_seawater_density_anomaly(t_warm, s_lo, z0))

    # Brine-driven surface densification triggers convective adjustment to deeper layers
    mesh, sfc = _make_basin_mesh_and_sfc("cpu")
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=10)
    # Create unstable heavy/salty surface cap at ocean cell 0
    ocn_idx = int(torch.nonzero(ogcm.wet_c[0], as_tuple=False)[0].item())
    ogcm.temp[:, ocn_idx] = 276.0
    ogcm.sal[:, ocn_idx] = S_REF_PSU
    sfc.t_ocean_ml[ocn_idx] = 273.0
    ogcm.sal[0, ocn_idx] = 36.5  # dense brine cap -> drho/dz < 0
    s_deep_before = float(ogcm.sal[1, ocn_idx].item())
    zeros = torch.zeros(mesh.n_cells)
    step_ogcm_voronoi(ogcm, sfc, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros, dt=720.0, enable_seaice_drift=False)
    s_deep_after = float(ogcm.sal[1, ocn_idx].item())
    assert s_deep_after > s_deep_before + 0.05, f"Convective adjustment failed: {s_deep_before} -> {s_deep_after}"


def test_dynamic_seaice_drift_conservation() -> None:
    mesh, sfc = _make_basin_mesh_and_sfc("cpu")
    is_ocean = sfc.surf_type == SURF_OCEAN
    # Place polar sea ice + snow pack on ocean cells with |lat| > 55 deg
    polar = is_ocean & (mesh.lat_cell.abs() > 0.95)
    sfc.m_seaice = torch.where(polar, torch.full_like(sfc.m_seaice, 1200.0), torch.zeros_like(sfc.m_seaice))
    sfc.swe_seaice = torch.where(polar, torch.full_like(sfc.swe_seaice, 150.0), torch.zeros_like(sfc.swe_seaice))

    m0 = float((sfc.m_seaice * mesh.area_cell).sum().item())
    s0 = float((sfc.swe_seaice * mesh.area_cell).sum().item())
    tau_x = torch.full((mesh.n_cells,), -0.15)
    tau_y = torch.full((mesh.n_cells,), 0.08)
    u_ocn = torch.full((mesh.n_edges,), 0.05)

    for _ in range(10):
        step_seaice_drift_voronoi(sfc, mesh, tau_x, tau_y, u_ocn, dt=720.0)

    m1 = float((sfc.m_seaice * mesh.area_cell).sum().item())
    s1 = float((sfc.swe_seaice * mesh.area_cell).sum().item())
    assert abs(m1 - m0) / m0 < 1.0e-5, f"Sea-ice mass drift: {m0} -> {m1}"
    assert abs(s1 - s0) / s0 < 1.0e-5, f"Sea-ice snow drift: {s0} -> {s1}"
    assert float(sfc.m_seaice[~is_ocean].abs().max().item()) == 0.0


def test_selectable_ocean_modes_cpu_and_mps() -> None:
    devs = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev in devs:
        for mode in ("ogcm_3d", "ekman_sw"):
            cfg = AOBAConfig(
                glevel=1, nz=12, z_top=24000.0, z_sponge_base=17500.0,
                crm_nx=4, crm_ny=1, crm_sfc_tiles=0,
                use_earth2014=False, ocean_mode=mode, ocean_glevel=0, ocean_nz=8,
                ocean_stride=1, ocean_bgc_stride=1,
                rad_scheme="ckd", microphysics_scheme="two_moment",
                enable_crm_self_distill=False, enable_rad_self_distill=False,
                enable_nonoro_gwd=False,
            )
            m = init_aoba_model(cfg, device=dev)
            if mode == "ogcm_3d":
                assert m.ogcm is not None and m.ogcm.nz_ocn == 8
            else:
                assert m.ogcm is None
            for _ in range(3):
                d = step_aoba_model(m)
            assert torch.isfinite(torch.tensor(d.global_mean_t_sfc_k))
            if mode == "ogcm_3d":
                assert torch.isfinite(m.ogcm.temp).all() and torch.isfinite(m.ogcm.sal).all()
                assert m.ogcm.h_bl is not None and torch.isfinite(m.ogcm.h_bl).all()
                assert m.ogcm.kv_last is not None and torch.isfinite(m.ogcm.kv_last).all()


def test_kpp_boundary_layer_and_nonlocal_convection_conservation() -> None:
    """Verify KPP boundary-layer deepening under cooling/wind and exact column heat conservation."""
    mesh, sfc = _make_basin_mesh_and_sfc("cpu")
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=12)
    is_ocn = ogcm.wet_c[0]
    zeros = torch.zeros(mesh.n_cells)

    # Set weak upper stratification (uniform salinity) so strong wind + cooling deepens KPP h_BL beyond Layer 0 (50 m)
    ogcm.temp = torch.where(
        ogcm.wet_c,
        286.0 - 0.002 * ogcm.z_c.unsqueeze(1),
        ogcm.temp,
    )
    ogcm.sal = torch.where(ogcm.wet_c, torch.full_like(ogcm.sal, 34.7), ogcm.sal)
    sfc.t_ocean_ml = ogcm.temp[0].clone() - 0.15  # Strong surface cooling (B_0 < 0 -> convective!)
    tau_x = torch.full((mesh.n_cells,), -0.25)
    tau_y = torch.zeros(mesh.n_cells)

    # Record heat after surface cooling is applied to Layer 0
    ogcm_check = init_ogcm_state(sfc, mesh, nz_ocn=12)
    ogcm_check.temp = ogcm.temp.clone()
    ogcm_check.temp[0] = torch.where(is_ocn, sfc.t_ocean_ml, ogcm_check.temp[0])
    h0, s0 = _total_heat_and_salt(ogcm_check, mesh)

    step_ogcm_voronoi(
        ogcm, sfc, mesh, tau_x, tau_y, zeros, zeros, zeros, zeros, zeros,
        dt=720.0, enable_seaice_drift=False,
    )
    h1, s1 = _total_heat_and_salt(ogcm, mesh)
    assert abs(h1 - h0) / abs(h0) < 2.0e-5
    assert abs(s1 - s0) / abs(s0) < 2.0e-5
    assert ogcm.h_bl is not None
    # Convective cooling + strong wind must deepen KPP boundary layer well beyond 50 m
    assert float(ogcm.h_bl[is_ocn].mean().item()) > 100.0
    assert ogcm.kv_last is not None
    assert float(ogcm.kv_last[0, is_ocn].mean().item()) > 5.0e-3


def test_richardson_shear_and_topographic_tidal_mixing() -> None:
    """Verify Ri-dependent interior shear mixing & Simmons (2004) topographic internal-tide mixing."""
    mesh, sfc = _make_basin_mesh_and_sfc("cpu")
    # Build two identical oceans: one with strong vertical shear, one at rest
    ogcm_rest = init_ogcm_state(sfc, mesh, nz_ocn=12)
    ogcm_shear = init_ogcm_state(sfc, mesh, nz_ocn=12)
    # Inject strong upper-thermocline zonal velocity shear (equatorial undercurrent style)
    ogcm_shear.u_edge[2] = 0.85 * mesh.east_normal_edge * ogcm_shear.wet_e[2].to(torch.float32)
    ogcm_shear.u_edge[3] = -0.85 * mesh.east_normal_edge * ogcm_shear.wet_e[3].to(torch.float32)

    zeros = torch.zeros(mesh.n_cells)
    sfc_rest = init_surface_state(mesh.surf_type, t_init=290.0)
    sfc_rest.t_ocean_ml = ogcm_rest.temp[0].clone()
    sfc_shear = init_surface_state(mesh.surf_type, t_init=290.0)
    sfc_shear.t_ocean_ml = ogcm_shear.temp[0].clone()
    step_ogcm_voronoi(ogcm_rest, sfc_rest, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros, dt=720.0, enable_seaice_drift=False)
    step_ogcm_voronoi(ogcm_shear, sfc_shear, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros, dt=720.0, enable_seaice_drift=False)

    assert ogcm_rest.kv_last is not None and ogcm_shear.kv_last is not None
    wet23 = ogcm_shear.wet_c[2] & ogcm_shear.wet_c[3]
    kv_rest_23 = float(ogcm_rest.kv_last[2, wet23].mean().item())
    kv_shear_23 = float(ogcm_shear.kv_last[2, wet23].mean().item())
    assert kv_shear_23 > kv_rest_23 * 10.0, f"Shear mixing too weak: rest={kv_rest_23:.2e}, shear={kv_shear_23:.2e}"

    # Topographic internal-tide mixing: steep ridge bathymetry >> flat abyssal plain near seafloor
    mesh_flat = build_scvt_mesh(glevel=2, device="cpu")
    mesh_flat.surf_type = torch.full((mesh_flat.n_cells,), SURF_OCEAN, dtype=torch.int8)
    mesh_flat.z_bed = torch.full((mesh_flat.n_cells,), -4000.0)
    sfc_flat = init_surface_state(mesh_flat.surf_type, t_init=290.0)
    ogcm_flat = init_ogcm_state(sfc_flat, mesh_flat, nz_ocn=12)

    mesh_ridge = build_scvt_mesh(glevel=2, device="cpu")
    mesh_ridge.surf_type = torch.full((mesh_ridge.n_cells,), SURF_OCEAN, dtype=torch.int8)
    mesh_ridge.z_bed = -3800.0 + 1600.0 * torch.sin(6.0 * mesh_ridge.lon_cell)  # Steep submarine ridges
    sfc_ridge = init_surface_state(mesh_ridge.surf_type, t_init=290.0)
    ogcm_ridge = init_ogcm_state(sfc_ridge, mesh_ridge, nz_ocn=12)
    # Give ridge mesh G5-scale bathymetric roughness (0.008) matching Earth2014 Mid-Atlantic Ridge p90
    ogcm_ridge.bathym_slope = torch.clamp(ogcm_ridge.bathym_slope * 8.0, max=0.012)

    z0 = torch.zeros(mesh_flat.n_cells)
    step_ogcm_voronoi(ogcm_flat, sfc_flat, mesh_flat, z0, z0, z0, z0, z0, z0, z0, dt=720.0, enable_seaice_drift=False)
    step_ogcm_voronoi(ogcm_ridge, sfc_ridge, mesh_ridge, z0, z0, z0, z0, z0, z0, z0, dt=720.0, enable_seaice_drift=False)

    assert ogcm_flat.kv_last is not None and ogcm_ridge.kv_last is not None
    wet_deep = ogcm_ridge.wet_c[7] & ogcm_ridge.wet_c[8]
    kv_flat_deep = float(ogcm_flat.kv_last[7, wet_deep].mean().item())
    kv_ridge_deep = float(ogcm_ridge.kv_last[7, wet_deep].mean().item())
    assert kv_ridge_deep > kv_flat_deep * 4.0, f"Tidal mixing failed: flat={kv_flat_deep:.2e}, ridge={kv_ridge_deep:.2e}"


def test_shortwave_penetration_subsurface_warming_and_conservation() -> None:
    """Verify Jerlov Type I SW penetration warms subsurface Layer 1 while strictly conserving column heat."""
    mesh, sfc = _make_basin_mesh_and_sfc("cpu")
    ogcm_dark = init_ogcm_state(sfc, mesh, nz_ocn=10)
    ogcm_sun = init_ogcm_state(sfc, mesh, nz_ocn=10)
    # Horizontally uniform stably stratified column well above freezing (279..295 K)
    t_prof = 295.0 - 0.003 * ogcm_sun.z_c.unsqueeze(1)
    ogcm_dark.temp = torch.where(ogcm_dark.wet_c, t_prof, ogcm_dark.temp)
    ogcm_sun.temp = ogcm_dark.temp.clone()
    sfc_dark = init_surface_state(mesh.surf_type, t_init=295.0, h_ml_ocean=50.0)
    sfc_dark.t_ocean_ml = ogcm_dark.temp[0].clone()
    sfc_sun = init_surface_state(mesh.surf_type, t_init=295.0, h_ml_ocean=50.0)
    sfc_sun.t_ocean_ml = ogcm_sun.temp[0].clone()
    h0, _ = _total_heat_and_salt(ogcm_sun, mesh)

    zeros = torch.zeros(mesh.n_cells)
    sw_net = torch.full((mesh.n_cells,), 300.0)  # 300 W/m^2 open-water solar absorption
    step_ogcm_voronoi(
        ogcm_dark, sfc_dark, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros,
        dt=3600.0, enable_seaice_drift=False, sw_net_ocn=None,
    )
    step_ogcm_voronoi(
        ogcm_sun, sfc_sun, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros,
        dt=3600.0, enable_seaice_drift=False, sw_net_ocn=sw_net,
    )
    h1, _ = _total_heat_and_salt(ogcm_sun, mesh)
    assert abs(h1 - h0) / abs(h0) < 1.0e-6, f"Penetrative SW broke enthalpy conservation: {h0} -> {h1}"
    # Layer 1 received transmitted solar radiation (> dark control) while Layer 0 transferred it (< dark control)
    wet1 = ogcm_sun.wet_c[1]
    is_ocn = ogcm_sun.wet_c[0]
    assert float((ogcm_sun.temp[1, wet1] - ogcm_dark.temp[1, wet1]).mean().item()) > 1.0e-4
    assert float((ogcm_sun.temp[0, is_ocn] - ogcm_dark.temp[0, is_ocn]).mean().item()) < -1.0e-4


def test_full_redi_suppresses_veronis_spurious_mixing() -> None:
    """Verify full rotated Redi tensor suppresses spurious cross-isopycnal drift vs z-level diffusion."""
    import aoba.ocean_ogcm as ogcm_mod

    mesh = build_scvt_mesh(glevel=2, device="cpu")
    mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int8)
    mesh.z_bed = torch.full((mesh.n_cells,), -4000.0)
    sfc = init_surface_state(mesh.surf_type, t_init=285.0)
    lat = mesh.lat_cell

    def _run_front(full_redi: bool) -> tuple[float, float]:
        old_flag = ogcm_mod.ENABLE_FULL_REDI
        old_gm = ogcm_mod.KAPPA_GM
        old_redi = ogcm_mod.KAPPA_REDI_HORIZ
        try:
            ogcm_mod.ENABLE_FULL_REDI = full_redi
            ogcm_mod.KAPPA_GM = 0.0  # Isolate pure Redi tensor from GM bolus
            ogcm_mod.KAPPA_REDI_HORIZ = 1.0e5  # Strong diffusivity to separate Redi from weak baroclinic advection
            ogcm = init_ogcm_state(sfc, mesh, nz_ocn=10)
            # Slanted isopycnal front: T(z, lat) with uniform slope well below GM_SLOPE_MAX
            ogcm.temp = 292.0 - 0.004 * ogcm.z_c.unsqueeze(1) + 4.0 * torch.cos(lat).unsqueeze(0)
            sfc_loc = init_surface_state(mesh.surf_type, t_init=285.0)
            sfc_loc.t_ocean_ml = ogcm.temp[0].clone()
            h_init, s_init = _total_heat_and_salt(ogcm, mesh)
            var0 = float(ogcm.temp[4].var().item())
            zeros = torch.zeros(mesh.n_cells)
            for _ in range(8):
                ogcm.u_edge.zero_()
                ogcm.u_baro.zero_()
                step_ogcm_voronoi(ogcm, sfc_loc, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros, dt=1800.0, enable_seaice_drift=False)
            h_end, s_end = _total_heat_and_salt(ogcm, mesh)
            assert abs(h_end - h_init) / abs(h_init) < 2.0e-5
            assert abs(s_end - s_init) / abs(s_init) < 2.0e-5
            var1 = float(ogcm.temp[4].var().item())
            return abs(var1 - var0), float(ogcm.kv_last[4].mean().item())
        finally:
            ogcm_mod.ENABLE_FULL_REDI = old_flag
            ogcm_mod.KAPPA_GM = old_gm
            ogcm_mod.KAPPA_REDI_HORIZ = old_redi

    drift_redi, kv_redi = _run_front(True)
    drift_zlev, kv_zlev = _run_front(False)
    # Full Redi cuts spurious Veronis smearing nearly in half even alongside baroclinic advection
    assert drift_redi < drift_zlev * 0.60, f"Full Redi did not suppress Veronis drift: redi={drift_redi:.4e}, zlev={drift_zlev:.4e}"
    assert kv_redi > kv_zlev  # Implicit vertical Redi S^2 diagonal term active


def test_ogcm_zero_forcing_float32_conservation() -> None:
    """Verify multi-step float32 abyssal vertical mixing + Jerlov SW cause < 1e-4 K/yr & < 1e-5 psu/yr drift."""
    mesh, sfc = _make_basin_mesh_and_sfc("cpu")
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=18)
    zeros = torch.zeros(mesh.n_cells)
    sw_const = torch.full((mesh.n_cells,), 200.0)

    def _mean_ts() -> tuple[float, float]:
        heff = ogcm.h_c.clone()
        heff[0] = torch.where(ogcm.wet_c[0], torch.clamp(ogcm.h_c[0] + ogcm.eta, min=10.0), torch.zeros_like(ogcm.eta))
        vol = (heff * mesh.area_cell.unsqueeze(0)).double()
        vsum = vol.sum().item()
        t_mean = (vol * (ogcm.temp.double() + ogcm.t_comp.double())).sum().item() / vsum
        s_mean = (vol * (ogcm.sal.double() + ogcm.s_comp.double())).sum().item() / vsum
        return t_mean, s_mean

    t0, s0 = _mean_ts()
    n_steps = 120  # 1 full simulated day at dt = 720 s
    for _ in range(n_steps):
        step_ogcm_voronoi(
            ogcm, sfc, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros,
            dt=720.0, enable_seaice_drift=False, sw_net_ocn=sw_const,
        )
    t1, s1 = _mean_ts()
    dt_per_yr = abs(t1 - t0) * 365.0
    ds_per_yr = abs(s1 - s0) * 365.0
    assert dt_per_yr < 1.0e-4, f"Float32 OGCM enthalpy drift too large: {dt_per_yr:.3e} K/yr"
    assert ds_per_yr < 1.0e-5, f"Float32 OGCM salinity drift too large: {ds_per_yr:.3e} psu/yr"


def test_ogcm_split_explicit_coriolis_acc_sign() -> None:
    """Verify split-explicit baroclinic RK3 includes -g grad(eta) so SH westerlies drive positive ACC."""
    from aoba.scvt_mesh import reconstruct_cell_winds

    mesh = build_scvt_mesh(glevel=3, device="cpu")
    mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int8)
    mesh.z_bed = torch.full((mesh.n_cells,), -4000.0)
    sfc = init_surface_state(mesh.surf_type, t_init=285.0, h_ml_ocean=50.0)
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=10)
    lat = mesh.lat_cell
    lat_deg = torch.rad2deg(lat)
    # Realistic meridional thermal gradient + exact bottom-compensated steric SSH (zero bottom PGF)
    t_sfc = 272.0 + 28.0 * torch.cos(lat).clamp(min=0.0).pow(1.4)
    ogcm.temp = 274.5 + (t_sfc.unsqueeze(0) - 274.5) * torch.exp(-ogcm.z_c.unsqueeze(1) / 500.0)
    drho = compute_seawater_density_anomaly(ogcm.temp, ogcm.sal, ogcm.z_c.unsqueeze(1))
    eta_steric = -(drho * ogcm.h_c).sum(dim=0) / 1025.0
    ogcm.eta = eta_steric - (eta_steric * mesh.area_cell).sum() / mesh.area_cell.sum()
    sfc.t_ocean_ml = ogcm.temp[0].clone()

    zeros = torch.zeros(mesh.n_cells)
    # Atmospheric surface drag tau_x_sfc < 0 for SH westerlies (ocean stress tx_ocn = -tau_x_sfc > 0)
    tau_x = -0.18 * torch.exp(-((lat_deg + 52.0) / 10.0) ** 2)
    for _ in range(120):  # 3 days at dt = 2160 s
        step_ogcm_voronoi(
            ogcm, sfc, mesh, tau_x, zeros, zeros, zeros, zeros, zeros, zeros,
            dt=2160.0, enable_seaice_drift=False,
        )

    u_zonal, _ = reconstruct_cell_winds(mesh, ogcm.u_baro.unsqueeze(0))
    u_sfc, _ = reconstruct_cell_winds(mesh, ogcm.u_edge[0:1])
    so_mask = (lat_deg >= -60.0) & (lat_deg <= -45.0)
    u_so = float(u_zonal[0, so_mask].mean().item())
    u_sfc_so = float(u_sfc[0, so_mask].mean().item())
    assert u_so > 0.001, f"Southern Ocean barotropic ACC failed to stay eastward (u_so={u_so:+.4f} m/s)"
    assert u_sfc_so > 0.01, f"Southern Ocean surface ACC too weak or reversed (u_sfc_so={u_sfc_so:+.4f} m/s)"


def test_ogcm_local_potential_density_stability_cpu_and_mps() -> None:
    """Verify local potential density removes thermobaric bias in warm tropical & cold polar columns."""
    devices = ["cpu"] + (["mps"] if torch.backends.mps.is_available() else [])
    for dev_str in devices:
        dev = torch.device(dev_str)
        mesh = build_scvt_mesh(glevel=2, device=dev)
        mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int8, device=dev)
        mesh.z_bed = torch.full((mesh.n_cells,), -4000.0, device=dev)
        sfc = init_surface_state(mesh.surf_type, t_init=298.0, h_ml_ocean=2.0)
        ogcm = init_ogcm_state(sfc, mesh, nz_ocn=64)
        # Weakly stably stratified warm tropical profile (T = 300 K at z=0, dT/dz = -0.005 K/m)
        ogcm.temp[:] = (300.0 - 0.005 * ogcm.z_c.unsqueeze(1)).clamp(min=275.0)
        ogcm.sal[:] = 35.0
        sfc.t_ocean_ml[:] = ogcm.temp[0]
        z0 = torch.zeros(mesh.n_cells, device=dev)
        step_ogcm_voronoi(
            ogcm, sfc, mesh, z0, z0, z0, z0, z0, z0, z0,
            dt=1800.0, enable_seaice_drift=False, enable_fct_zstar=True,
        )
        kv_max = float(ogcm.kv_last[:30].max().item())
        hbl_mean = float(ogcm.h_bl.mean().item())
        assert kv_max < 1.0e-3, f"Spurious tropical convective mixing on {dev_str}: kv_max={kv_max:.3e}"
        assert hbl_mean < 10.0, f"Spurious tropical HBL deepening on {dev_str}: hbl_mean={hbl_mean:.2f} m"

        # Cold polar column with mild surface cooling (271.5 K over 271.8 K at uniform salinity):
        # must trigger convective adjustment without spurious thermobaric stabilization.
        ogcm.temp[:] = 271.8
        ogcm.temp[0] = 271.5
        ogcm.sal[:] = 34.7
        sfc.t_ocean_ml[:] = ogcm.temp[0]
        step_ogcm_voronoi(
            ogcm, sfc, mesh, z0, z0, z0, z0, z0, z0, z0,
            dt=1800.0, enable_seaice_drift=False, enable_fct_zstar=True,
        )
        kv_top = float(ogcm.kv_last[0].mean().item())
        assert kv_top > 0.5, f"Polar convective adjustment suppressed on {dev_str}: kv_top={kv_top:.3e}"


def test_seaice_top_melt_and_coupler_enthalpy_closure() -> None:
    """Verify exact water+ice enthalpy conservation during thin sea-ice top melt and coupler relaxation."""
    from aoba import constants as C
    from aoba.coupled_model import AOBAConfig, init_aoba_model
    from aoba.ocean_coupler import apply_atm_surface_increments_to_ocn_sfc, ocn_to_atm_mean
    from aoba.surface import _ocean_seaice_post_core

    # 1. Sea-ice top melt exceeding remaining ice mass must transfer excess energy to mixed-layer T
    n = 4
    dt = 1800.0
    h_ml = torch.full((n,), 2.0)
    t_ml0 = torch.full((n,), C.T_FREEZE_OCEAN + 0.10)
    m_si0 = torch.full((n,), 0.5)  # Thin 0.5 kg/m^2 ice floe that melts out completely under top melt
    t_si0 = torch.full((n,), C.T_FREEZE)
    swe_si0 = torch.zeros(n)
    f_ice = torch.full((n,), 0.5)
    t_air = torch.full((n,), 278.0)
    qv_1 = torch.full((n,), 4.0e-3)
    rho_sfc = torch.full((n,), 1.25)
    cp_air = torch.full((n,), C.CP_D)
    ga = torch.full((n,), 1.0e-2)
    qsat_ow = torch.full((n,), 3.5e-3)
    qsat_si = torch.full((n,), 3.8e-3)
    sw1 = torch.full((n,), 250.0)
    sw2 = torch.full((n,), 200.0)
    lw_dn = torch.full((n,), 320.0)
    z0 = torch.zeros(n)
    mu0 = torch.full((n,), 0.6)
    t_ml1, _, m_si1, t_si1, _, shf_o, _, lhf_o, lw_emit_o, _t_si_layers1 = _ocean_seaice_post_core(
        t_ml0, z0, h_ml, m_si0, t_si0, swe_si0, f_ice,
        qsat_ow, qsat_si, ga, ga, rho_sfc, cp_air, t_air, qv_1,
        z0, sw1, z0, sw2, z0, lw_dn, z0, mu0, dt,
    )
    assert float(m_si1.max().item()) == 0.0, "Thin ice should melt out completely under strong insolation"
    assert float((t_ml1 - t_ml0).min().item()) > 0.0, "Excess top-melt energy must warm mixed layer"

    # 2. Ocean coupler subgrid SST relaxation must conserve global water+ice enthalpy
    cfg = AOBAConfig(
        glevel=3, nz=16, ocean_mode="ogcm_3d", ocean_glevel=4, ocean_nz=18,
        ocean_stride=1, enable_superparam=False, dt_host=1800.0,
        enable_crm_self_distill=False, enable_rad_self_distill=False,
    )
    m = init_aoba_model(cfg, device="cpu")
    c = m.ocn_coupler
    # Check exact zero-sum of the subgrid feedback term in float64
    is_wet = c.ocn_wet_mask
    parent_is_ocn = c.atm_ocn_mask.index_select(0, c.ocn_to_atm_idx) & is_wet
    c_ml_o = C.CP_SEAWATER * C.RHO_SEAWATER * m.ocn_sfc.h_ocean_ml.clamp(min=1.0)
    t_pmean = ocn_to_atm_mean(c, m.ocn_sfc.t_ocean_ml).index_select(0, c.ocn_to_atm_idx)
    r_fb = -torch.expm1(-(40.0 * 1800.0) / c_ml_o)
    de_raw = torch.where(parent_is_ocn, -c_ml_o * r_fb * (m.ocn_sfc.t_ocean_ml - t_pmean), torch.zeros_like(c_ml_o))
    de_mean = ocn_to_atm_mean(c, de_raw).index_select(0, c.ocn_to_atm_idx)
    de_fb = torch.where(parent_is_ocn, de_raw - de_mean, torch.zeros_like(c_ml_o))
    fb_global_wm2 = float((de_fb.double() * c.ocn_wet_area.double()).sum() / (1800.0 * m.mesh.area_cell.double().sum()))
    assert abs(fb_global_wm2) < 1.0e-5, f"Non-conservative coupler subgrid feedback: {fb_global_wm2:+.3e} W/m^2"
    # Also verify full call stays strictly conservative across mismatched Earth coastlines
    # with strongly latitudinal non-zero forcing (e.g. tropical warming + polar cooling)
    t0 = m.ocn_sfc.t_ocean_ml.double().clone()
    mi0 = m.ocn_sfc.m_seaice.double().clone()
    dt_atm_forcing = 0.02 * torch.cos(2.0 * m.mesh.lat_cell)
    c_ml_a = C.CP_SEAWATER * C.RHO_SEAWATER * m.sfc.h_ocean_ml.clamp(min=1.0)
    e_atm_in = float((c_ml_a.double() * dt_atm_forcing.double() * c.atm_area.double() * c.atm_ocn_mask.double()).sum())
    apply_atm_surface_increments_to_ocn_sfc(
        c, m.ocn_sfc, dt_atm_forcing, torch.zeros(c.n_atm), torch.zeros(c.n_atm),
        t_ml_atm_ref=ocn_to_atm_mean(c, m.ocn_sfc.t_ocean_ml), h_ml_atm=m.sfc.h_ocean_ml, dt=1800.0,
    )
    de_f32 = (c_ml_o.double() * (m.ocn_sfc.t_ocean_ml.double() - t0) - C.L_F0 * (m.ocn_sfc.m_seaice.double() - mi0)) * c.ocn_wet_area.double()
    leak_wm2 = float((e_atm_in - de_f32.sum().item()) / (1800.0 * m.mesh.area_cell.double().sum().item()))
    assert abs(leak_wm2) < 0.05, f"Coastal coupler global enthalpy leak too large: {leak_wm2:+.3f} W/m^2"


def test_scale_aware_redi_edge_fields_and_conservation() -> None:
    """Hallberg-scaled Redi: edge-field algebra, equatorial reduction, and heat/salt conservation."""
    from aoba.ocean_ogcm import redi_edge_fields

    # 1. Pure algebra of the edge fields (h_e and w_vor_edge carry K_Redi * R(L_d / dx))
    r_e = torch.tensor([1.0, 0.5, 0.25, 0.1, 0.07])
    cache = {"w_vor_edge": torch.arange(1.0, 6.0), "gm_scale_e": r_e, "redi_scale_on": False}
    h_e = torch.full((3, 5), 2.0)
    h_off, w_off = redi_edge_fields(cache, h_e)
    assert h_off is h_e and torch.equal(w_off, cache["w_vor_edge"])
    cache["redi_scale_on"] = True
    h_on, w_on = redi_edge_fields(cache, h_e)
    assert torch.allclose(h_on, h_e * r_e.unsqueeze(0)) and torch.allclose(w_on, cache["w_vor_edge"] * r_e)

    # 2. Equatorial edges shrink relative to mid-latitude edges on an eddy-permitting-like mesh
    mesh = build_scvt_mesh(glevel=4, device="cpu")
    mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int8)
    mesh.z_bed = torch.full((mesh.n_cells,), -4000.0)
    sfc = init_surface_state(mesh.surf_type, t_init=285.0)
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=10)
    zeros = torch.zeros(mesh.n_cells)
    h_init, s_init = _total_heat_and_salt(ogcm, mesh)
    for _ in range(4):
        step_ogcm_voronoi(ogcm, sfc, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros,
                          dt=1800.0, enable_seaice_drift=False, enable_scale_aware_redi=True)
    h_end, s_end = _total_heat_and_salt(ogcm, mesh)
    assert abs(h_end - h_init) / abs(h_init) < 2.0e-5 and abs(s_end - s_init) / abs(s_init) < 2.0e-5
    cache_live = ogcm._static_cache
    assert bool(cache_live["redi_scale_on"])
    lat_e = 0.5 * (mesh.lat_cell[mesh.cells_on_edge[:, 0]] + mesh.lat_cell[mesh.cells_on_edge[:, 1]])
    r_live = cache_live["gm_scale_e"]
    r_eq = float(r_live[lat_e.abs() < 0.10].mean())
    r_mid = float(r_live[(lat_e.abs() > 0.70) & (lat_e.abs() < 0.90)].mean())
    assert r_eq < r_mid - 0.05, f"Equatorial Redi factor not reduced: eq={r_eq:.3f}, mid={r_mid:.3f}"


def test_ocean_b_and_bc_grids_resting_pgf_coastal_hodge_and_conservation() -> None:
    """Verify Ocean 'b' and 'bc' grids: zero resting PGF over steep bathymetry, zero TRiSK,
    coastal-exact Hodge divergence neutrality, and multi-step heat/salt conservation.
    """
    import copy

    from aoba.ocean_bc_grid import (
        VALID_OCEAN_GRID_MODES,
        _prepare_bgrid_static_cache,
        couple_ogcm_bc_helmholtz,
        normalize_ocean_grid_mode,
        project_vert_tangent_xyz,
        project_vert_xyz_to_edges,
        reconstruct_vert_xyz_from_edges,
    )
    from aoba.params import build_configs_from_dict, default_config_dict, dump_aoba_toml
    from aoba.scvt_dynamics import compute_scvt_divergence

    assert VALID_OCEAN_GRID_MODES == ("c", "b", "bc")
    assert normalize_ocean_grid_mode("b") == "b"
    assert normalize_ocean_grid_mode("b-c") == "bc"
    assert normalize_ocean_grid_mode("ahm99") == "bc"

    d = default_config_dict()
    assert d["forcing"]["ocean_grid_mode"] == "bc"
    d["forcing"]["ocean_grid_mode"] = "c"
    cfg_c, _ = build_configs_from_dict(d, apply_modules=False)
    assert cfg_c.ocean_grid_mode == "c"
    assert 'ocean_grid_mode = "c"' in dump_aoba_toml(d)
    d["forcing"]["ocean_grid_mode"] = "bc"
    cfg_t, _ = build_configs_from_dict(d, apply_modules=False)
    assert cfg_t.ocean_grid_mode == "bc"
    assert 'ocean_grid_mode = "bc"' in dump_aoba_toml(d)

    mesh, sfc = _make_basin_mesh_and_sfc("cpu")
    zeros = torch.zeros(mesh.n_cells, dtype=mesh.area_cell.dtype)

    sfc_rest = copy.deepcopy(sfc)
    sfc_rest.t_ocean_ml = torch.full_like(sfc.t_ocean_ml, 288.0)
    sfc_rest.m_seaice.zero_()
    sfc_rest.swe_seaice.zero_()
    for gmode in ("b", "bc"):
        og_r = init_ogcm_state(sfc_rest, mesh, nz_ocn=8, grid_mode=gmode)
        for k in range(og_r.nz_ocn):
            t_k = 288.0 - 1.5 * k
            s_k = 34.5 + 0.05 * k
            og_r.temp[k] = torch.where(og_r.wet_c[k], torch.full_like(og_r.temp[k], t_k), og_r.temp[k])
            og_r.sal[k] = torch.where(og_r.wet_c[k], torch.full_like(og_r.sal[k], s_k), og_r.sal[k])
        step_ogcm_voronoi(
            og_r, sfc_rest, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros,
            dt=1800.0, enable_seaice_drift=False,
        )
        assert float(og_r.u_edge.abs().max().item()) < 1.0e-12, f"Spurious resting u_edge in {gmode}"
        assert og_r.u_vert_xyz is not None
        assert float(og_r.u_vert_xyz.abs().max().item()) < 1.0e-12, f"Spurious resting u_vert in {gmode}"

    og_bc = init_ogcm_state(sfc, mesh, nz_ocn=6, grid_mode="bc")
    step_ogcm_voronoi(og_bc, copy.deepcopy(sfc), mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros, dt=900.0)
    cache_bc = og_bc._static_cache
    wet_ef = og_bc.wet_e.to(og_bc.u_edge.dtype)
    wet_cf = og_bc.wet_c.to(og_bc.u_edge.dtype)
    bcs = _prepare_bgrid_static_cache(
        mesh, og_bc, cache_bc, wet_ef, cache_bc["wet_int_ef"], cache_bc["h_e_safe"], cache_bc["tau_w_over_h_e"], 2.5e-3
    )
    gen = torch.Generator(device="cpu").manual_seed(19)
    u_c_rand = torch.randn_like(og_bc.u_edge, generator=gen) * wet_ef
    u_v_rand = project_vert_tangent_xyz(mesh, torch.randn_like(og_bc.u_vert_xyz, generator=gen), wet_ef)
    div_before = compute_scvt_divergence(mesh, u_c_rand)
    u_c_cpl, u_v_cpl = couple_ogcm_bc_helmholtz(mesh, u_c_rand, u_v_rand, wet_cf, wet_ef, bcs)
    div_after = compute_scvt_divergence(mesh, u_c_cpl)
    assert float((div_after - div_before).abs().max().item()) < 1.0e-6
    assert torch.isfinite(u_v_cpl).all()
    _ = (project_vert_xyz_to_edges, reconstruct_vert_xyz_from_edges)

    tau_x = 0.12 * torch.cos(3.0 * mesh.lat_cell)
    tau_y = 0.03 * torch.sin(2.0 * mesh.lon_cell)
    for gmode in ("b", "bc"):
        sfc1 = copy.deepcopy(sfc)
        sfc2 = copy.deepcopy(sfc)
        og1 = init_ogcm_state(sfc1, mesh, nz_ocn=8, grid_mode=gmode)
        og2 = copy.deepcopy(og1)
        mesh_poison = copy.copy(mesh)
        mesh_poison.trisk_weights = torch.full_like(mesh.trisk_weights, 1.0e12)

        h0, s0 = _total_heat_and_salt(og1, mesh)
        for _ in range(4):
            step_ogcm_voronoi(og1, sfc1, mesh, tau_x, tau_y, zeros, zeros, zeros, zeros, zeros, dt=1800.0, enable_seaice_drift=False)
            step_ogcm_voronoi(og2, sfc2, mesh_poison, tau_x, tau_y, zeros, zeros, zeros, zeros, zeros, dt=1800.0, enable_seaice_drift=False)
        h1, s1 = _total_heat_and_salt(og1, mesh)
        assert abs(h1 - h0) / abs(h0) < 2.5e-5, f"Heat drift in {gmode}: {abs(h1-h0)/abs(h0)}"
        assert abs(s1 - s0) / abs(s0) < 2.5e-5, f"Salt drift in {gmode}: {abs(s1-s0)/abs(s0)}"
        assert torch.equal(og1.u_edge, og2.u_edge), f"{gmode} depended on TRiSK weights!"
        assert og1.u_vert_xyz is not None and og2.u_vert_xyz is not None
        assert torch.equal(og1.u_vert_xyz, og2.u_vert_xyz)


def test_ocean_bc_isolated_island_seamount_stability_and_restart_upgrade() -> None:
    """Verify Ocean 'b' and 'bc' remain bounded around 1-cell subtropical islands/seamounts
    (`n_wet == 1, 2` coastal vertices) under sustained trade winds, and `ensure_ogcm_grid_state`
    upgrades a C-grid checkpoint cleanly.
    """
    import copy
    from aoba.ocean_bc_grid import ensure_ogcm_grid_state

    mesh = build_scvt_mesh(glevel=2, device="cpu")
    lat_deg = torch.rad2deg(mesh.lat_cell)
    lon_deg = torch.rad2deg(mesh.lon_cell)
    dist_hi = (lat_deg - 21.0) ** 2 + (lon_deg + 157.0) ** 2
    hi_idx = int(torch.argmin(dist_hi).item())
    is_land = torch.zeros(mesh.n_cells, dtype=torch.bool)
    is_land[hi_idx] = True
    seamount = ((lat_deg > 22.0) & (lat_deg < 35.0) & (lon_deg > -175.0) & (lon_deg < -155.0)) & (~is_land)
    mesh.surf_type = torch.where(
        is_land,
        torch.full_like(mesh.surf_type, SURF_LAND),
        torch.full_like(mesh.surf_type, SURF_OCEAN),
    )
    mesh.z_bed = torch.where(
        is_land,
        torch.full((mesh.n_cells,), 400.0),
        torch.where(seamount, torch.full((mesh.n_cells,), -180.0), torch.full((mesh.n_cells,), -4200.0)),
    )
    sfc = init_surface_state(mesh.surf_type, t_init=296.0, h_ml_ocean=30.0)
    sfc.t_ocean_ml = torch.clamp(274.0 + 25.0 * (torch.cos(mesh.lat_cell) ** 2), min=C.T_FREEZE_OCEAN + 1.0)

    og_c = init_ogcm_state(copy.deepcopy(sfc), mesh, nz_ocn=8, grid_mode="c")
    og_c.u_edge = 0.25 * mesh.east_normal_edge.unsqueeze(0) * og_c.wet_e.to(og_c.u_edge.dtype)
    assert og_c.u_vert_xyz is None
    ensure_ogcm_grid_state(mesh, og_c, "bc")
    assert og_c.grid_mode == "bc"
    assert og_c.u_vert_xyz is not None and torch.isfinite(og_c.u_vert_xyz).all()
    assert float(og_c.u_vert_xyz.norm(dim=0).max().item()) > 0.05

    zeros = torch.zeros(mesh.n_cells)
    tau_x = 0.18 * torch.cos(2.5 * mesh.lat_cell)
    tau_y = -0.05 * torch.sin(2.0 * mesh.lat_cell)
    subtrop_wet = (mesh.surf_type == SURF_OCEAN) & (lat_deg > 15.0) & (lat_deg < 35.0)
    for gmode in ("b", "bc"):
        sfc_run = copy.deepcopy(sfc)
        og_run = init_ogcm_state(sfc_run, mesh, nz_ocn=8, grid_mode=gmode)
        for _ in range(25):
            step_ogcm_voronoi(
                og_run, sfc_run, mesh, tau_x, tau_y, zeros,
                zeros, zeros, zeros, zeros, dt=1800.0, enable_seaice_drift=False,
            )
        assert og_run.u_vert_xyz is not None and torch.isfinite(og_run.u_vert_xyz).all()
        assert torch.isfinite(og_run.u_edge).all() and torch.isfinite(og_run.temp).all()
        v_max = float(og_run.u_vert_xyz.norm(dim=0).max().item())
        e_max = float(og_run.u_edge.abs().max().item())
        assert v_max < 1.5, f"Coastal/island vertex velocity runaway in {gmode}: v_max={v_max:.3f} m/s"
        assert e_max < 1.5, f"Coastal/island edge velocity runaway in {gmode}: e_max={e_max:.3f} m/s"
        assert float(sfc_run.t_ocean_ml[subtrop_wet].min().item()) > 280.0


def test_ogcm_bc_helmholtz_checkerboard_contraction() -> None:
    """Verify couple_ogcm_bc_helmholtz strictly contracts grid-scale rotational & divergent modes."""
    from aoba.ocean_bc_grid import _prepare_bgrid_static_cache, couple_ogcm_bc_helmholtz

    mesh, sfc = _make_basin_mesh_and_sfc(device="cpu")
    ogcm = init_ogcm_state(sfc, mesh, nz_ocn=4, grid_mode="bc")
    nzo, ne, nv = int(ogcm.u_edge.shape[0]), mesh.n_edges, mesh.n_verts
    wet_cf = ogcm.wet_c.to(torch.float32)
    wet_ef = ogcm.wet_e.to(torch.float32)
    wet_int_ef = (ogcm.wet_e[:-1] & ogcm.wet_e[1:]).to(torch.float32)
    h_e_safe = torch.clamp(ogcm.h_e, min=1.0)
    dz_int_e = 0.5 * (h_e_safe[:-1] + h_e_safe[1:])
    tau_woh = torch.zeros_like(wet_ef)
    tau_woh[0] = wet_ef[0] / h_e_safe[0]
    cache = {"dz_int_e": dz_int_e}
    bcs = _prepare_bgrid_static_cache(mesh, ogcm, cache, wet_ef, wet_int_ef, h_e_safe, tau_woh, 2.5e-3)

    torch.manual_seed(42)
    u_c_in = (torch.randn(nzo, ne) * 0.5) * wet_ef
    u_v_in = torch.zeros(3, nzo, nv)
    u_c_out, u_v_out = couple_ogcm_bc_helmholtz(mesh, u_c_in, u_v_in, wet_cf, wet_ef, bcs)
    assert torch.isfinite(u_c_out).all() and torch.isfinite(u_v_out).all()
    assert float(u_c_out.norm().item()) < float(u_c_in.norm().item())


def test_ogcm_bc_vert_wet_cache_address_stability_and_noop_ensure() -> None:
    """Verify `ensure_ogcm_grid_state` is an O(1) no-op in steady state and
    `get_ogcm_bc_gpu_vert_wet_cache` preserves buffer pointers across `wet_ef` instances.
    """
    from aoba.kernels import _get_gpu_lib, _get_scvt_mesh_cache, get_active_gpu_backend
    from aoba.kernels_ac_grid import get_ogcm_bc_gpu_mesh_ext, get_ogcm_bc_gpu_vert_wet_cache
    from aoba.ocean_bc_grid import ensure_ogcm_grid_state

    mesh = build_scvt_mesh(glevel=2, device="cpu")
    sfc = init_surface_state(mesh.surf_type, t_init=290.0, h_ml_ocean=30.0)
    og_c = init_ogcm_state(sfc, mesh, nz_ocn=4, grid_mode="c")
    assert og_c.u_vert_xyz is None
    ensure_ogcm_grid_state(mesh, og_c, "bc")
    assert og_c.grid_mode == "bc" and og_c.u_vert_xyz is not None
    ptr_first = og_c.u_vert_xyz.data_ptr()
    ensure_ogcm_grid_state(mesh, og_c, "bc")
    assert og_c.u_vert_xyz.data_ptr() == ptr_first

    backend = get_active_gpu_backend("mps" if torch.backends.mps.is_available() else "cpu")
    if backend in ("mps", "cuda"):
        dev = torch.device(backend)
        mesh_g = build_scvt_mesh(glevel=2, device=dev)
        sfc_g = init_surface_state(mesh_g.surf_type, t_init=290.0, h_ml_ocean=30.0)
        og_g = init_ogcm_state(sfc_g, mesh_g, nz_ocn=4, grid_mode="bc")
        assert og_g.u_vert_xyz is not None
        g_ptr0 = og_g.u_vert_xyz.data_ptr()
        ensure_ogcm_grid_state(mesh_g, og_g, "bc")
        assert og_g.u_vert_xyz.data_ptr() == g_ptr0

        lib = _get_gpu_lib(dev)
        assert lib is not None
        mc = _get_scvt_mesh_cache(mesh_g)
        ext = get_ogcm_bc_gpu_mesh_ext(mesh_g, mc)
        wet_a = og_g.wet_e.to(torch.float32).contiguous()
        wet_b = wet_a.clone()
        assert wet_a.data_ptr() != wet_b.data_ptr()
        vw_a = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh_g, mc, ext, wet_a)
        vk_ptr, tc_ptr = vw_a["vert_kind"].data_ptr(), vw_a["t_coast_unit"].data_ptr()
        vw_b = get_ogcm_bc_gpu_vert_wet_cache(lib, mesh_g, mc, ext, wet_b)
        assert vw_b["vert_kind"].data_ptr() == vk_ptr
        assert vw_b["t_coast_unit"].data_ptr() == tc_ptr


def test_ogcm_bc_skew_coriolis_energy_neutrality_and_stability() -> None:
    """Verify exact W_e-adjoint skew-symmetry and multi-step KE stability of `"bc"` Coriolis."""
    from aoba.kernels import (
        dispatch_ogcm_bgrid_rk3_stage_metal,
        dispatch_ogcm_project_vert_metal,
        get_active_gpu_backend,
    )
    from aoba.ocean_bc_grid import _prepare_bgrid_static_cache, project_vert_xyz_to_edges
    from aoba.scvt_dynamics import compute_scvt_vorticity

    devs = ["cpu"]
    if get_active_gpu_backend("mps" if torch.backends.mps.is_available() else "cpu") == "mps":
        devs.append("mps")

    for dev_s in devs:
        mesh, sfc = _make_basin_mesh_and_sfc(device=dev_s)
        ogcm = init_ogcm_state(sfc, mesh, nz_ocn=6, grid_mode="bc")
        nzo, ne, nv = int(ogcm.u_edge.shape[0]), mesh.n_edges, mesh.n_verts
        wet_ef = ogcm.wet_e.to(torch.float32)
        wet_int_ef = (ogcm.wet_e[:-1] & ogcm.wet_e[1:]).to(torch.float32)
        h_e_safe = torch.clamp(ogcm.h_e, min=1.0)
        dz_int_e = 0.5 * (h_e_safe[:-1] + h_e_safe[1:])
        tau_woh = torch.zeros_like(wet_ef)
        tau_woh[0] = wet_ef[0] / h_e_safe[0]
        cache = {"dz_int_e": dz_int_e}
        bcs = _prepare_bgrid_static_cache(mesh, ogcm, cache, wet_ef, wet_int_ef, h_e_safe, tau_woh, 2.5e-3)

        torch.manual_seed(17)
        u_rand = torch.randn(nzo, ne, device=mesh.area_cell.device, dtype=torch.float32) * wet_ef
        if dev_s == "mps":
            u_v0 = torch.zeros(3, nzo, nv, device=mesh.area_cell.device, dtype=torch.float32)
            f_zero = torch.zeros_like(u_v0)
            _, lamb_v = dispatch_ogcm_bgrid_rk3_stage_metal(
                mesh,
                u_vert_0=u_v0,
                u_vert_s=u_v0,
                u_edge_s=u_rand,
                f_fixed_v=f_zero,
                is_bot_vf=bcs["is_bot_vf"],
                wet_ef=wet_ef,
                rk_dt=900.0,
                r_rayleigh=0.0,
                w_e_skew=bcs["w_e_skew"],
                inv_skew_v=bcs["inv_skew_v"],
                need_lamb=True,
            )
            assert lamb_v is not None
            cor_bc = dispatch_ogcm_project_vert_metal(mesh, u_vert_xyz=lamb_v, wet_ef=wet_ef)
        else:
            eov = mesh.edges_on_vert
            zeta_vc = compute_scvt_vorticity(mesh, u_rand) * bcs["wet_vf_int"]
            om_v = (zeta_vc + bcs["f_vert"].unsqueeze(0)).unsqueeze(0)
            r_v = bcs["vc"]["r_vert"].unsqueeze(1)
            fw = (bcs["w_e_skew"] * u_rand)[:, eov]
            f_v = (bcs["vc"]["n_xyz_e"][:, eov].unsqueeze(1) * fw.unsqueeze(0)).sum(dim=-1)
            lamb_v = -(om_v * bcs["inv_skew_v"].unsqueeze(0)) * torch.linalg.cross(r_v.expand(f_v.shape), f_v, dim=0)
            cor_bc = project_vert_xyz_to_edges(mesh, lamb_v, wet_ef)

        # Energy norm inner product <u, cor_bc>_{w_e_skew} must vanish to float32 precision
        w_skew = bcs["w_e_skew"]
        work = float((w_skew * u_rand * cor_bc).sum().item())
        norm = float((w_skew * u_rand.abs() * cor_bc.abs()).sum().item())
        assert norm > 0.0
        assert abs(work) / norm < 1.0e-5, f"Non-skew BC Coriolis work on {dev_s}: {abs(work)/norm:.3e}"

    # Verify multi-step stability on G3 basin comparing mode="bc" vs mode="c"
    for dev_s in devs:
        mesh, sfc = _make_basin_mesh_and_sfc(device=dev_s)
        tau_x = 0.10 * torch.cos(3.0 * mesh.lat_cell)
        tau_y = torch.zeros_like(tau_x)
        zeros = torch.zeros_like(tau_x)
        ke_res = {}
        for gmode in ("c", "bc"):
            import copy

            sfc_r = copy.deepcopy(sfc)
            og = init_ogcm_state(sfc_r, mesh, nz_ocn=10, grid_mode=gmode)
            for _ in range(80):
                step_ogcm_voronoi(
                    og, sfc_r, mesh, tau_x, tau_y, zeros,
                    zeros, zeros, zeros, zeros, dt=1800.0, enable_seaice_drift=False,
                )
            w_e = 0.5 * mesh.dc_edge * mesh.dv_edge
            u = og.u_edge * og.wet_e.to(torch.float32)
            ke_res[gmode] = float((og.h_e * u * u * w_e.unsqueeze(0)).sum().item())
            assert torch.isfinite(og.u_edge).all()
            if gmode == "bc":
                assert og.u_vert_xyz is not None and torch.isfinite(og.u_vert_xyz).all()
                u_p = project_vert_xyz_to_edges(mesh, og.u_vert_xyz, og.wet_e.to(torch.float32))
                du_rel = float((u - u_p).norm().item() / max(u.norm().item(), 1.0e-9))
                assert du_rel < 0.35, f"Large B-C split on {dev_s}: du_rel={du_rel:.3f}"
        assert ke_res["bc"] < 2.0 * max(ke_res["c"], 1.0e-6), f"BC KE exceeded 2x C on {dev_s}: {ke_res}"


def test_ocean_bc_coastal_exact_skew_symmetric_coriolis_and_gpu_parity() -> None:
    """Verify coastal-exact alpha_cor_e = 1/n_int_v weighting gives exact W_0 energy neutrality,
    full solid-body coastal Coriolis amplitude, and CPU/GPU parity in Ocean 'bc' mode.
    """
    import copy
    from aoba.ocean_bc_grid import _prepare_bgrid_static_cache
    from aoba.scvt_dynamics import compute_scvt_vorticity

    # 1. Exact float64 W_0 energy neutrality & solid-body coastal amplitude on basin mesh
    mesh64, sfc64 = _make_basin_mesh_and_sfc("cpu")
    mesh64 = mesh64.to("cpu", dtype=torch.float64)
    sfc64.t_ocean_ml = sfc64.t_ocean_ml.to(torch.float64)
    og64 = init_ogcm_state(sfc64, mesh64, nz_ocn=4, grid_mode="bc")
    nzo, ne = int(og64.u_edge.shape[0]), mesh64.n_edges
    wet_ef64 = og64.wet_e.to(torch.float64)
    wet_int_ef64 = (og64.wet_e[:-1] & og64.wet_e[1:]).to(torch.float64)
    h_e64 = torch.clamp(og64.h_e, min=1.0)
    cache64 = {"dz_int_e": 0.5 * (h_e64[:-1] + h_e64[1:])}
    bcs64 = _prepare_bgrid_static_cache(
        mesh64, og64, cache64, wet_ef64, wet_int_ef64, h_e64, torch.zeros_like(wet_ef64), 2.5e-3
    )

    alpha_e = bcs64["alpha_cor_e"]
    v0 = mesh64.verts_on_edge[:, 0]
    v1 = mesh64.verts_on_edge[:, 1]
    is_int_v = (bcs64["n_wet"] > 2.5).to(torch.float64)
    n_int_e = is_int_v[:, v0] + is_int_v[:, v1]
    assert bool((alpha_e[n_int_e == 2.0] == 0.5).all())
    assert bool((alpha_e[n_int_e == 1.0] == 1.0).all())
    assert bool((alpha_e[n_int_e == 0.0] == 0.0).all())

    # Check exact inner product <u, cor_bc>_{w_0} == 0 to float64 precision (< 1e-13)
    torch.manual_seed(23)
    u_rand64 = torch.randn(nzo, ne, dtype=torch.float64) * wet_ef64
    vc = bcs64["vc"]
    eov = mesh64.edges_on_vert
    zeta_vc = compute_scvt_vorticity(mesh64, u_rand64) * bcs64["wet_vf_int"]
    om_v = (zeta_vc + bcs64["f_vert"].unsqueeze(0)).unsqueeze(0)
    r_v = vc["r_vert"].unsqueeze(1)
    fw = (bcs64["w_e_skew"] * u_rand64)[:, eov]
    f_v = (vc["n_xyz_e"][:, eov].unsqueeze(1) * fw.unsqueeze(0)).sum(dim=-1)
    lamb_c = -(om_v * bcs64["inv_skew_v"].unsqueeze(0)) * torch.linalg.cross(r_v.expand(f_v.shape), f_v, dim=0)
    cor_bc64 = (
        (alpha_e.unsqueeze(0) * (lamb_c[:, :, v0] + lamb_c[:, :, v1]) * vc["n_xyz_e"].unsqueeze(1)).sum(dim=0)
        * wet_ef64
    )
    dc_mean = max(float(mesh64.dc_edge.mean().item()), 1.0)
    w_0 = 0.25 * h_e64 * ((mesh64.dc_edge / dc_mean) * (mesh64.dv_edge / dc_mean)).unsqueeze(0) * wet_ef64
    work64 = float((w_0 * u_rand64 * cor_bc64).sum().item())
    norm64 = float((w_0 * u_rand64.abs() * cor_bc64.abs()).sum().item())
    assert norm64 > 0.0
    assert abs(work64) / norm64 < 1.0e-13, f"Non-zero BC W_0 Coriolis work: {abs(work64)/norm64:.3e}"

    # 2. Check full Coriolis amplitude on coastal edges under smooth uniform flow
    u_sb = 0.5 * mesh64.east_normal_edge.to(torch.float64).unsqueeze(0) * wet_ef64
    zeta_sb = compute_scvt_vorticity(mesh64, u_sb) * bcs64["wet_vf_int"]
    om_sb = (zeta_sb + bcs64["f_vert"].unsqueeze(0)).unsqueeze(0)
    fw_sb = (bcs64["w_e_skew"] * u_sb)[:, eov]
    fv_sb = (vc["n_xyz_e"][:, eov].unsqueeze(1) * fw_sb.unsqueeze(0)).sum(dim=-1)
    lamb_sb = -(om_sb * bcs64["inv_skew_v"].unsqueeze(0)) * torch.linalg.cross(r_v.expand(fv_sb.shape), fv_sb, dim=0)
    cor_sb = (
        (alpha_e.unsqueeze(0) * (lamb_sb[:, :, v0] + lamb_sb[:, :, v1]) * vc["n_xyz_e"].unsqueeze(1)).sum(dim=0)
        * wet_ef64
    )
    midlat_e = (mesh64.lat_edge.abs() > 0.4).unsqueeze(0).expand_as(cor_sb)
    cst_m = (n_int_e == 1.0) & (wet_ef64 > 0.5) & midlat_e
    int_m = (n_int_e == 2.0) & (wet_ef64 > 0.5) & midlat_e
    if cst_m.any() and int_m.any():
        # Legacy unweighted 0.5*(lamb_v0 + lamb_v1) with uniform alpha=0.5 weights at S_v_old
        cor_sb_old = (
            (0.5 * (lamb_sb[:, :, v0] + lamb_sb[:, :, v1]) * vc["n_xyz_e"].unsqueeze(1)).sum(dim=0)
            * wet_ef64
        )
        cst_rms = float(cor_sb[cst_m].pow(2).mean().sqrt().item())
        cst_rms_old = float(cor_sb_old[cst_m].pow(2).mean().sqrt().item())
        int_rms = float(cor_sb[int_m].pow(2).mean().sqrt().item())
        assert cst_rms > 1.15 * cst_rms_old, (
            f"Coastal Coriolis did not increase over legacy weighting: new={cst_rms:.3e}, old={cst_rms_old:.3e}"
        )
        assert cst_rms > 0.55 * int_rms, f"Coastal Coriolis underestimated: cst={cst_rms:.3e} vs int={int_rms:.3e}"

    # 3. CPU vs GPU (MPS/CUDA) parity of 3-step Ocean 'bc' integration
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        dev = "cuda" if torch.cuda.is_available() else "mps"
        mesh_c, sfc_c = _make_basin_mesh_and_sfc("cpu")
        mesh_g = mesh_c.to(dev, dtype=torch.float32)
        sfc_g = copy.deepcopy(sfc_c)
        for k, v in vars(sfc_g).items():
            if isinstance(v, torch.Tensor):
                setattr(sfc_g, k, v.to(dev))
        og_c = init_ogcm_state(sfc_c, mesh_c, nz_ocn=6, grid_mode="bc")
        og_g = init_ogcm_state(sfc_g, mesh_g, nz_ocn=6, grid_mode="bc")
        tau_xc = 0.12 * torch.cos(3.0 * mesh_c.lat_cell)
        tau_yc = -0.04 * torch.sin(2.0 * mesh_c.lat_cell)
        zeros_c = torch.zeros_like(tau_xc)
        tau_xg, tau_yg, zeros_g = tau_xc.to(dev), tau_yc.to(dev), zeros_c.to(dev)
        for _ in range(3):
            step_ogcm_voronoi(
                og_c, sfc_c, mesh_c, tau_xc, tau_yc, zeros_c, zeros_c, zeros_c, zeros_c, zeros_c,
                dt=1800.0, enable_seaice_drift=False, step_bgc=False,
            )
            step_ogcm_voronoi(
                og_g, sfc_g, mesh_g, tau_xg, tau_yg, zeros_g, zeros_g, zeros_g, zeros_g, zeros_g,
                dt=1800.0, enable_seaice_drift=False, step_bgc=False,
            )
        assert float((og_g.u_edge.cpu() - og_c.u_edge).abs().max().item()) < 1.0e-4
        assert og_g.u_vert_xyz is not None and og_c.u_vert_xyz is not None
        assert float((og_g.u_vert_xyz.cpu() - og_c.u_vert_xyz).abs().max().item()) < 1.0e-4


def test_fairall_cool_skin_energy_conservation_and_gpu_parity() -> None:
    """Verify Fairall (1996) / COARE 3.5 cool-skin flux reduction, exact enthalpy closure, and GPU parity."""
    from aoba.kernels import can_use_elem_metal, dispatch_surface_ocean_seaice_post_metal
    from aoba.surface import (
        ALB_SEAICE_NIR,
        ALB_SEAICE_VIS,
        ALB_SNOW_NIR_NEW,
        ALB_SNOW_VIS_NEW,
        C_H_ICE_OCN,
        EMISSIVITY_OCEAN,
        RHO_SNOWPACK,
        _ocean_seaice_post_core,
        compute_ocean_albedo_briegleb,
    )

    dt = 720.0
    h_ml = torch.full((3,), 5.0)
    t_ml0 = torch.tensor([301.5, 301.5, 273.5])
    m_si0 = torch.zeros(3)
    t_si0 = torch.full((3,), float(C.T_FREEZE_OCEAN))
    swe0 = torch.zeros(3)
    f_ice = torch.zeros(3)
    tc = t_ml0 - 273.15
    es = 611.2 * torch.exp(17.67 * tc / (tc + 243.5))
    qsat_ow = 0.98 * C.EPS_WATER * es / (101325.0 - es)
    qsat_si = qsat_ow.clone()
    ga = torch.full((3,), 0.008)
    rho_sfc = torch.tensor([1.16, 1.16, 1.29])
    cp_air = torch.full((3,), float(C.CP_D))
    t_air = t_ml0 - 1.5
    qv_1 = qsat_ow * 0.78
    sw1_d = torch.tensor([350.0, 0.0, 40.0])
    sw1_f = torch.tensor([80.0, 0.0, 20.0])
    sw2_d = torch.tensor([300.0, 0.0, 30.0])
    sw2_f = torch.tensor([40.0, 0.0, 10.0])
    lw_dn = torch.tensor([410.0, 410.0, 260.0])
    p_sn = torch.zeros(3)
    mu0 = torch.tensor([0.9, 0.1, 0.4])
    ustar = torch.tensor([0.16, 0.16, 0.25])
    sal = torch.full((3,), 34.7)
    z0 = torch.zeros(3)

    sw_abs = (
        (sw1_d + sw2_d) * (1.0 - compute_ocean_albedo_briegleb(mu0)[0])
        + (sw1_f + sw2_f) * 0.94
    )
    res_bulk = _ocean_seaice_post_core(
        t_ml0, z0, h_ml, m_si0, t_si0, swe0, f_ice,
        qsat_ow, qsat_si, ga, ga, rho_sfc, cp_air, t_air, qv_1,
        sw_abs, sw1_d, sw1_f, sw2_d, sw2_f, lw_dn, p_sn, mu0, dt,
        s_ocean_ml=sal, u_star_ocean=None,
    )
    res_cs = _ocean_seaice_post_core(
        t_ml0, z0, h_ml, m_si0, t_si0, swe0, f_ice,
        qsat_ow, qsat_si, ga, ga, rho_sfc, cp_air, t_air, qv_1,
        sw_abs, sw1_d, sw1_f, sw2_d, sw2_f, lw_dn, p_sn, mu0, dt,
        s_ocean_ml=sal, u_star_ocean=ustar,
    )
    lhf_bulk, lhf_cs = res_bulk[7], res_cs[7]
    shf_bulk, shf_cs = res_bulk[5], res_cs[5]
    lw_bulk, lw_cs = res_bulk[8], res_cs[8]
    assert torch.all(lhf_cs < lhf_bulk)
    assert torch.all(shf_cs < shf_bulk)
    assert torch.all(lw_cs < lw_bulk)
    assert float((lhf_bulk[1] - lhf_cs[1]).item()) > float((lhf_bulk[0] - lhf_cs[0]).item()), (
        "Nighttime cool-skin latent flux reduction must exceed strong-insolation daytime reduction"
    )
    lw_up_cs = lw_cs.double() + (1.0 - EMISSIVITY_OCEAN) * lw_dn.double()
    rhs_flux = sw_abs.double() + lw_dn.double() - lw_up_cs - shf_cs.double() - lhf_cs.double()
    lhs_heat = C.RHO_SEAWATER * C.CP_SEAWATER * h_ml.double() * (
        (res_cs[0].double() + res_cs[1].double() - t_ml0.double()) / dt
    )
    assert float((rhs_flux - lhs_heat).abs().max().item()) < 1.0e-2

    if torch.cuda.is_available() or torch.backends.mps.is_available():
        dev = "cuda" if torch.cuda.is_available() else "mps"
        t_ml0_g = t_ml0.to(dev)
        if can_use_elem_metal(t_ml0_g):
            res_gpu = dispatch_surface_ocean_seaice_post_metal(
                t_ocean_ml=t_ml0_g, t_ocean_ml_comp=z0.to(dev), h_ocean_ml=h_ml.to(dev),
                m_seaice=m_si0.to(dev), t_seaice=t_si0.to(dev), swe_seaice=swe0.to(dev),
                f_ice=f_ice.to(dev), qsat_ow=qsat_ow.to(dev), qsat_si=qsat_si.to(dev),
                ga_h_o=ga.to(dev), ga_q_o=ga.to(dev), rho_sfc=rho_sfc.to(dev),
                cp_air=cp_air.to(dev), t_air_sfc=t_air.to(dev), qv_1=qv_1.to(dev),
                sw1_dir_down=sw1_d.to(dev), sw1_dif_down=sw1_f.to(dev),
                sw2_dir_down=sw2_d.to(dev), sw2_dif_down=sw2_f.to(dev),
                lw_down=lw_dn.to(dev), precip_snow=p_sn.to(dev), mu0=mu0.to(dev), dt=dt,
                emiss_ocn=EMISSIVITY_OCEAN, rho_snow=RHO_SNOWPACK,
                alb_si_v=ALB_SEAICE_VIS, alb_si_n=ALB_SEAICE_NIR,
                alb_sn_v=ALB_SNOW_VIS_NEW, alb_sn_n=ALB_SNOW_NIR_NEW,
                s_ocean_ml=sal.to(dev), u_star_ocean=ustar.to(dev), c_h_ice_ocn=C_H_ICE_OCN,
            )
            for idx in (0, 5, 6, 7, 8):
                diff = float((res_gpu[idx].cpu() - res_cs[idx]).abs().max().item())
                assert diff < 1.0e-4 or diff / max(float(res_cs[idx].abs().max().item()), 1.0e-6) < 1.0e-4


def test_ogcm_steric_balance_init_reduces_deep_pgf_and_preserves_zero_mean() -> None:
    """Verify steric-balanced eta init preserves zero wet-area mean and removes >20x deep PGF."""
    mesh = build_scvt_mesh(glevel=2, use_earth2014=True, device="cpu")
    sfc = init_surface_state(mesh.surf_type, z_topo=mesh.z_topo, sigma_topo=mesh.sigma_topo, h_ml_ocean=5.0)
    is_o = mesh.surf_type == SURF_OCEAN
    s2 = torch.sin(mesh.lat_cell) ** 2
    t_raw = 301.85 - 23.5 * s2 - 18.5 * (s2 * s2) / (0.23 + s2)
    sfc.t_ocean_ml = torch.where(is_o, torch.clamp(t_raw, min=C.T_FREEZE_OCEAN), sfc.t_ocean_ml)

    og_flat = init_ogcm_state(sfc, mesh, nz_ocn=18, grid_mode="bc", steric_balance_eta=False)
    og_ster = init_ogcm_state(sfc, mesh, nz_ocn=18, grid_mode="bc", steric_balance_eta=True)

    a64 = mesh.area_cell.double() * is_o.double()
    eta_mean = abs(float((og_ster.eta.double() * a64).sum().item() / a64.sum().item()))
    assert eta_mean < 1.0e-7, f"Wet-area mean steric eta non-zero: {eta_mean}"
    assert torch.all(og_ster.eta[~is_o] == 0.0)

    k2000 = int((og_ster.z_c - 2000.0).abs().argmin().item())
    wet_e = og_ster.wet_e[k2000]
    rho_a = compute_seawater_density_anomaly(og_ster.temp, og_ster.sal, og_ster.z_c.unsqueeze(1)) * og_ster.wet_c.float()
    g_rdz = C.GRAVITY * rho_a * og_ster.dz_nom.unsqueeze(1)
    p_baroc = torch.cumsum(g_rdz, dim=0) - 0.5 * g_rdz
    c0, c1 = mesh.cells_on_edge[:, 0], mesh.cells_on_edge[:, 1]
    p_tot_flat = p_baroc[k2000] + C.RHO_SEAWATER * C.GRAVITY * og_flat.eta
    p_tot_ster = p_baroc[k2000] + C.RHO_SEAWATER * C.GRAVITY * og_ster.eta
    rms_flat = float((((p_tot_flat[c1] - p_tot_flat[c0]) / (C.RHO_SEAWATER * mesh.dc_edge))[wet_e] ** 2).mean().sqrt().item())
    rms_ster = float((((p_tot_ster[c1] - p_tot_ster[c0]) / (C.RHO_SEAWATER * mesh.dc_edge))[wet_e] ** 2).mean().sqrt().item())
    assert rms_flat > 20.0 * max(rms_ster, 1.0e-12), f"Deep PGF reduction insufficient: flat={rms_flat:.3e}, ster={rms_ster:.3e}"


def test_round6_ogcm_bgc_packed_views_and_pure_helpers() -> None:
    """Verify persistent packed BGC buffers `(9, nzo, nc)` and pure SW/continuity helpers across devices."""
    from aoba.ocean_bgc import _ensure_bgc_packed_views, init_ocean_bgc_state
    from aoba.ocean_ogcm import _ogcm_chl_sw_atten_pure, _ogcm_continuity_eta_gauge_pure

    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    elif torch.backends.mps.is_available():
        devs.append("mps")

    for dev_str in devs:
        dev = torch.device(dev_str)
        mesh, sfc = _make_basin_mesh_and_sfc(device=dev_str)
        og = init_ogcm_state(sfc, mesh, nz_ocn=18, grid_mode="bc")
        og.bgc = init_ocean_bgc_state(og.wet_c, og.h_c, og.z_c, mesh.area_cell)

        qt, ct, is_p = _ensure_bgc_packed_views(og.bgc, use_o2=False, persistent_gpu=True)
        assert is_p and qt.shape == (9, og.nz_ocn, mesh.n_cells) and ct.shape == (4, og.nz_ocn, mesh.n_cells)
        assert og.bgc.no3.data_ptr() == qt[0].data_ptr()
        assert og.bgc.fe.data_ptr() == qt[8].data_ptr()
        assert og.bgc.fe_comp.data_ptr() == ct[3].data_ptr()

        # Run 2 OGCM+BGC steps (exercises CUDA Graph capture+replay + persistent packed BGC on CUDA)
        tau_x = torch.full((mesh.n_cells,), 0.05, device=dev)
        tau_y = torch.zeros((mesh.n_cells,), device=dev)
        sw_net = torch.full((mesh.n_cells,), 180.0, device=dev)
        zeros = torch.zeros((mesh.n_cells,), device=dev)
        for _ in range(2):
            step_ogcm_voronoi(
                og, sfc, mesh, tau_x, tau_y, zeros, zeros, zeros, zeros, zeros,
                dt=900.0, sw_net_ocn=sw_net, sw_par_ocn=0.45 * sw_net, enable_fct_zstar=True, step_bgc=True,
            )
        assert torch.all(torch.isfinite(og.temp)) and torch.all(torch.isfinite(og.bgc.dic))

    # Compare pure Chl-SW and float64-gauge continuity helpers against analytic expectations
    z_w_col = torch.linspace(0.0, 4000.0, 19).unsqueeze(1)
    is_deep = torch.zeros((18, 8), dtype=torch.bool)
    is_deep[-1] = True
    wet_cf = torch.ones((18, 8))
    chl0 = torch.full((8,), 0.4)
    f_sub, f_out0 = _ogcm_chl_sw_atten_pure(chl0, z_w_col, is_deep, wet_cf)
    assert torch.allclose(f_sub[1:].sum(dim=0), f_out0, atol=1.0e-6)
    div_hu = torch.zeros((18, 8))
    div_hu[0] = 1.0e-4
    a_w64 = torch.ones((8,), dtype=torch.float64)
    w_vel, eta_n, h0_n, dh0, d_eu = _ogcm_continuity_eta_gauge_pure(
        div_hu, wet_cf, torch.zeros(8), torch.full((8,), 20.0), torch.ones(8),
        a_w64, torch.tensor(8.0, dtype=torch.float64), torch.zeros(8), torch.zeros(8), torch.zeros(8), 900.0,
    )
    assert torch.allclose(eta_n, torch.zeros(8), atol=1.0e-6)
    assert torch.all(torch.isfinite(w_vel)) and torch.all(torch.isfinite(h0_n)) and torch.all(torch.isfinite(dh0)) and torch.all(torch.isfinite(d_eu))


def test_ocean_bc_4th_order_nullspace_filter_parity() -> None:
    """Verify ocean 'bc' 4th-order ker(P_v) nullspace filter (I - R_v P_v)^2 matches between CPU and GPU."""
    from aoba.ocean_bc_grid import _prepare_bgrid_static_cache, couple_ogcm_bc_helmholtz
    from aoba.ocean_ogcm import init_ogcm_state
    from aoba.surface import init_surface_state

    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "")
    mesh_c = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float32)
    sfc_c = init_surface_state(mesh_c.surf_type, z_topo=mesh_c.z_topo)
    og_c = init_ogcm_state(sfc_c, mesh_c, nz_ocn=4, grid_mode="bc")
    wet_cf = og_c.wet_c.float()
    wet_ef = og_c.wet_e.float()
    wet_int_ef = wet_ef[:-1] * wet_ef[1:]
    tau_w = torch.zeros_like(wet_ef)
    h_e_safe = torch.clamp(og_c.h_e.float(), min=1.0)
    cache_c: dict = {"dz_int_e": torch.ones_like(wet_int_ef)}
    bcs_c = _prepare_bgrid_static_cache(mesh_c, og_c, cache_c, wet_ef, wet_int_ef, h_e_safe, tau_w, 2.5e-3)

    torch.manual_seed(11)
    u_c_in = (torch.randn_like(wet_ef) * 0.2) * wet_ef
    u_v_in = torch.randn((3, 4, mesh_c.n_verts), dtype=torch.float32) * 0.2
    uc_cpu, uv_cpu = couple_ogcm_bc_helmholtz(mesh_c, u_c_in, u_v_in, wet_cf, wet_ef, bcs_c)
    assert torch.isfinite(uc_cpu).all() and torch.isfinite(uv_cpu).all()
    if dev:
        mesh_g = mesh_c.to(dev, dtype=torch.float32)
        sfc_g = init_surface_state(mesh_g.surf_type, z_topo=mesh_g.z_topo)
        og_g = init_ogcm_state(sfc_g, mesh_g, nz_ocn=4, grid_mode="bc")
        wet_cf_g = og_g.wet_c.float()
        wet_ef_g = og_g.wet_e.float()
        cache_g: dict = {"dz_int_e": torch.ones_like(wet_int_ef, device=dev)}
        bcs_g = _prepare_bgrid_static_cache(
            mesh_g, og_g, cache_g, wet_ef_g, wet_ef_g[:-1] * wet_ef_g[1:],
            torch.clamp(og_g.h_e.float(), min=1.0), tau_w.to(dev), 2.5e-3,
        )
        uc_gpu, uv_gpu = couple_ogcm_bc_helmholtz(mesh_g, u_c_in.to(dev), u_v_in.to(dev), wet_cf_g, wet_ef_g, bcs_g)
        assert float((uc_gpu.cpu() - uc_cpu).abs().max().item()) < 1.0e-5
        assert float((uv_gpu.cpu() - uv_cpu).abs().max().item()) < 1.0e-5


def test_redi_dm95_slope_taper_positive_definite_and_zero_diapycnal() -> None:
    """Verify DM95/Griffies neutral-slope taper zeroes steep slopes, preserves exact zero
    diapycnal flux along isopycnals, and matches between CPU and GPU (`ogcm_gm_slope_psi_edge`).
    """
    from aoba.kernels import dispatch_ogcm_gm_bolus_edge_metal, dispatch_scvt_weighted_edge_sum_metal, get_active_gpu_backend
    from aoba.ocean_ogcm import (
        EOS_ALPHA_Z,
        GM_SLOPE_MAX,
        GM_SLOPE_TAPER_C,
        GM_SLOPE_TAPER_D,
        KAPPA_GM,
        KAPPA_REDI_HORIZ,
        T_REF_EOS_K,
        _ogcm_gm_and_w_core,
        compute_seawater_density_anomaly,
    )

    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float32)
    mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int8)
    mesh.z_bed = torch.full((mesh.n_cells,), -4000.0)
    sfc = init_surface_state(mesh.surf_type, t_init=288.0, h_ml_ocean=20.0)
    og = init_ogcm_state(sfc, mesh, nz_ocn=6, grid_mode="bc")

    # 1. Exact algebraic check: steep |S_unc| >> S_c tapers sx_int and kv_redi -> 0,
    #    and moderate slope satisfies exact zero vertical flux along isopycnal:
    #    (t_redi * S) * (-S * dT/dz) + (t_redi * S^2) * dT/dz == 0 identically for all t_redi in [0, 1].
    nzo, nc, ne = og.nz_ocn, mesh.n_cells, mesh.n_edges
    wet_cf = og.wet_c.float()
    wet_ef = og.wet_e.float()
    wet_int_cf = wet_cf[:-1] * wet_cf[1:]
    wet_int_ef = wet_ef[:-1] * wet_ef[1:]
    z_c_2d = og.z_c.unsqueeze(1)
    dz_c_int = (z_c_2d[1:] - z_c_2d[:-1]).expand(nzo - 1, nc).contiguous()
    z_int_m = og.z_w[1:-1].unsqueeze(1)
    h_bl = torch.full((nc,), 20.0)
    h_e = og.h_e.float()
    h_e_safe = torch.clamp(h_e, min=1.0)
    h_c_safe = torch.clamp(og.h_c.float(), min=1.0)
    inv_dc = 1.0 / torch.clamp(mesh.dc_edge, min=1.0)
    is_ocn_f = torch.ones(nc)
    c0, c1 = mesh.cells_on_edge[:, 0], mesh.cells_on_edge[:, 1]
    eoc = mesh.edges_on_cell
    w_vor_edge = 0.5 * mesh.dc_edge * mesh.dv_edge
    active_eoc = (mesh.edge_sign_on_cell != 0.0).float()
    inv_area_c = 1.0 / torch.clamp(mesh.area_cell, min=1.0)
    div_w = (mesh.edge_sign_on_cell * mesh.dv_edge[eoc]) * inv_area_c.unsqueeze(-1)
    u_zero = torch.zeros((nzo, ne))
    ub_zero = torch.zeros(ne)
    eta_zero = torch.zeros(nc)

    # Weak vertical stratification + horizontal temperature jump => |S_unc| >> 0.01
    T_steep = torch.full((nzo, nc), 285.0)
    for k in range(nzo):
        T_steep[k] -= 0.01 * k
    T_steep[:, mesh.lat_cell > 0.0] += 3.0
    S_const = torch.full((nzo, nc), 34.7)
    rho_steep = compute_seawater_density_anomaly(T_steep, S_const, z_c_2d) * wet_cf

    _, sx_cpu, _, _, _, _, _, kv_cpu = _ogcm_gm_and_w_core(
        u_zero, ub_zero, ub_zero, rho_steep, T_steep, z_c_2d, h_bl, eta_zero,
        h_e, h_e_safe, h_c_safe, dz_c_int, z_int_m, inv_dc,
        wet_cf, wet_ef, wet_int_cf, wet_int_ef, is_ocn_f,
        c0, c1, eoc, div_w, w_vor_edge, active_eoc, inv_area_c,
        900.0, True,
    )
    drho_dx_st = ((rho_steep[:, c1] - rho_steep[:, c0]) * inv_dc.unsqueeze(0)) * wet_ef
    dz_z = z_c_2d[1:] - z_c_2d[:-1]
    drho_loc = (rho_steep[1:] - rho_steep[:-1]) + (C.RHO_SEAWATER * EOS_ALPHA_Z) * dz_z * (0.5 * (T_steep[:-1] + T_steep[1:]) - T_REF_EOS_K)
    drho_dz_e = 0.5 * (((drho_loc / dz_c_int) * wet_int_cf)[:, c0] + ((drho_loc / dz_c_int) * wet_int_cf)[:, c1])
    s_unc_abs = torch.abs(-0.5 * (drho_dx_st[:-1] + drho_dx_st[1:]) / torch.clamp(drho_dz_e, min=1.0e-5)) * wet_int_ef
    steep_mask = s_unc_abs > 0.015
    assert bool(steep_mask.any())
    assert float(sx_cpu[steep_mask].abs().max().item()) < 1.0e-6
    # On cells surrounded by steep edges, kv_redi must vanish (no hard-clamped S_max^2 leak)
    steep_ratio = ((steep_mask.float()[:, eoc] * active_eoc.unsqueeze(0)).sum(dim=-1) / torch.clamp(active_eoc.sum(dim=-1).unsqueeze(0), min=1.0))
    all_steep_c = (steep_ratio > 0.999) & (wet_int_cf > 0.5)
    if bool(all_steep_c.any()):
        assert float(kv_cpu[all_steep_c].max().item()) < 1.0e-6

    # Moderate slope exact cancellation check for Redi taper factor t_redi in (0, 1)
    T_mod = torch.full((nzo, nc), 288.0)
    for k in range(nzo):
        T_mod[k] -= 2.0 * k
    T_mod += (0.5 * torch.sin(mesh.lat_cell)).unsqueeze(0)
    rho_mod = compute_seawater_density_anomaly(T_mod, S_const, z_c_2d) * wet_cf
    _, sx_mod, _, _, _, _, _, kv_mod = _ogcm_gm_and_w_core(
        u_zero, ub_zero, ub_zero, rho_mod, T_mod, z_c_2d, torch.full((nc,), 120.0), eta_zero,
        h_e, h_e_safe, h_c_safe, dz_c_int, z_int_m, inv_dc,
        wet_cf, wet_ef, wet_int_cf, wet_int_ef, is_ocn_f,
        c0, c1, eoc, div_w, w_vor_edge, active_eoc, inv_area_c,
        900.0, True,
    )
    drho_dx_m = ((rho_mod[:, c1] - rho_mod[:, c0]) * inv_dc.unsqueeze(0)) * wet_ef
    drho_loc_m = (rho_mod[1:] - rho_mod[:-1]) + (C.RHO_SEAWATER * EOS_ALPHA_Z) * dz_z * (0.5 * (T_mod[:-1] + T_mod[1:]) - T_REF_EOS_K)
    drho_dz_em = 0.5 * (((drho_loc_m / dz_c_int) * wet_int_cf)[:, c0] + ((drho_loc_m / dz_c_int) * wet_int_cf)[:, c1])
    s_unc_m = torch.clamp(-0.5 * (drho_dx_m[:-1] + drho_dx_m[1:]) / torch.clamp(drho_dz_em, min=1.0e-5), -1.0, 1.0) * wet_int_ef
    t_dm_m = 0.5 * (1.0 + torch.tanh(torch.clamp((GM_SLOPE_TAPER_C - s_unc_m.abs()) / GM_SLOPE_TAPER_D, -15.0, 15.0)))
    t_bl_m = torch.clamp(z_int_m / 120.0, 0.0, 1.0)
    t_redi_m = (t_bl_m * t_bl_m) * t_dm_m
    # Along an isopycnal where dT/dx = -s_unc * dT/dz, (sx * dT/dx + s2_eff * dT/dz) == 0 exactly!
    s2_eff_m = t_redi_m * s_unc_m * s_unc_m
    dT_dz_test = torch.full_like(s_unc_m, -0.02)
    iso_res = (sx_mod * (-s_unc_m * dT_dz_test) + s2_eff_m * dT_dz_test).abs()
    assert float(iso_res.max().item()) < 1.0e-10
    assert float(kv_mod.max().item()) > 0.0 and torch.isfinite(kv_mod).all()

    # 2. CPU vs GPU parity for ogcm_gm_slope_psi_edge
    backend = get_active_gpu_backend("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if backend in ("mps", "cuda"):
        dev = torch.device(backend)
        mesh_g = mesh.to(dev, dtype=torch.float32)
        active_w_c = (active_eoc * inv_area_c.unsqueeze(-1)).to(dev)
        _, sx_gpu, _, s2_w_gpu = dispatch_ogcm_gm_bolus_edge_metal(
            mesh_g,
            w_vor_edge=w_vor_edge.to(dev), u_star=u_zero.to(dev), u_bt_mean=ub_zero.to(dev),
            u_star_baro=ub_zero.to(dev), rho_anom=rho_mod.to(dev), T=T_mod.to(dev),
            z_c=og.z_c.to(dev), dz_c_int=dz_c_int.to(dev), wet_int_cf=wet_int_cf.to(dev),
            h_bl=torch.full((nc,), 120.0, device=dev), h_e=h_e.to(dev), h_e_safe=h_e_safe.to(dev),
            z_int_m=og.z_w[1:-1].to(dev), wet_ef=wet_ef.to(dev), wet_int_ef=wet_int_ef.to(dev),
            gm_scale_e=None, fk_coef_e=None,
            kappa_gm=KAPPA_GM, gm_slope_max=GM_SLOPE_MAX,
            gm_slope_taper_c=GM_SLOPE_TAPER_C, gm_slope_taper_d=GM_SLOPE_TAPER_D,
            eos_az=EOS_ALPHA_Z, t_ref_eos=T_REF_EOS_K,
            enable_scale_aware_gm=False, enable_submeso=False, enable_full_redi=True,
        )
        s2_c_gpu = dispatch_scvt_weighted_edge_sum_metal(mesh_g, s2_w_gpu, active_w_c)
        kv_gpu = (KAPPA_REDI_HORIZ * s2_c_gpu) * wet_int_cf.to(dev)
        assert float((sx_gpu.cpu() - sx_mod).abs().max().item()) < 1.0e-6
        assert float((kv_gpu.cpu() - kv_mod).abs().max().item()) < 1.0e-6


def test_ogcm_s2_edge_cell_uniform_shear_exact() -> None:
    """Verify SCVT edge-to-cell vertical shear^2 equals |du/dz|^2 (not 2x) on CPU and GPU."""
    from aoba.kernels import dispatch_ogcm_s2_edge_cell_metal, get_active_gpu_backend

    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float32)
    nzo, nc, ne = 4, mesh.n_cells, mesh.n_edges
    # Uniform zonal vertical shear du/dz = 0.01 s^-1 -> |du/dz|^2 = 1.0e-4 s^-2
    shear_0 = 0.01
    dz_val = 50.0
    u_z = torch.arange(nzo, dtype=torch.float32).unsqueeze(1) * (shear_0 * dz_val)
    u = u_z * mesh.east_normal_edge.unsqueeze(0)
    w_vor_edge = 0.5 * mesh.dc_edge * mesh.dv_edge
    active_eoc = (mesh.edge_sign_on_cell != 0.0).float()
    inv_area_c = 1.0 / torch.clamp(mesh.area_cell, min=1.0)
    active_w_c = (active_eoc * inv_area_c.unsqueeze(-1)).contiguous()
    dz_int_e = torch.full((nzo - 1, ne), dz_val)
    wet_int_ef = torch.ones((nzo - 1, ne))
    wet_int_cf = torch.ones((nzo - 1, nc))

    du_int_e = (u[1:] - u[:-1]) / dz_int_e
    wv_du2 = w_vor_edge.unsqueeze(0) * (du_int_e * du_int_e)
    s2_cpu = ((wv_du2[:, mesh.edges_on_cell] * active_eoc.unsqueeze(0)).sum(dim=-1) * inv_area_c.unsqueeze(0)) * wet_int_cf
    # Exclude pentagons if any have slight anisotropy; median over hexagons is 1.0e-4 to < 2%
    target = shear_0 * shear_0
    rel_err_med = abs(float(s2_cpu.median().item()) - target) / target
    assert rel_err_med < 0.02, f"s2_edge_cell scaling mismatch: median={float(s2_cpu.median().item()):.4e} vs target={target:.4e}"

    backend = get_active_gpu_backend("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if backend in ("mps", "cuda"):
        dev = torch.device(backend)
        s2_gpu = dispatch_ogcm_s2_edge_cell_metal(
            u=u.to(dev),
            eoc_i32=mesh.edges_on_cell.to(device=dev, dtype=torch.int32).contiguous(),
            active_w_c=active_w_c.to(dev),
            w_vor_edge=w_vor_edge.to(dev),
            dz_int_e=dz_int_e.to(dev),
            wet_int_ef=wet_int_ef.to(dev),
            wet_int_cf=wet_int_cf.to(dev),
        )
        assert float((s2_gpu.cpu() - s2_cpu).abs().max().item()) < 1.0e-7


def test_ogcm_bc_divergence_damping_active() -> None:
    """Verify scale-aware divergence damping a_div is active in Ocean 'bc' mode on CPU and GPU."""
    import copy
    from aoba.kernels import get_active_gpu_backend
    from aoba.ocean_bc_grid import reconstruct_vert_xyz_from_edges
    from aoba.scvt_dynamics import compute_scvt_divergence

    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float32)
    mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int8)
    mesh.z_bed = torch.full((mesh.n_cells,), -4000.0)
    sfc_c = init_surface_state(mesh.surf_type, t_init=288.0, h_ml_ocean=30.0)
    og_c = init_ogcm_state(sfc_c, mesh, nz_ocn=4, grid_mode="bc")

    # Seed purely divergent baroclinic perturbation (grad of checkerboard-like potential phi)
    phi = torch.sin(4.0 * mesh.lat_cell) * torch.cos(4.0 * mesh.lon_cell)
    c0, c1 = mesh.cells_on_edge[:, 0], mesh.cells_on_edge[:, 1]
    u_div = 0.25 * (phi[c1] - phi[c0]) * torch.tensor([1.0, -1.0, 1.0, -1.0]).unsqueeze(1)
    og_c.u_edge = u_div * og_c.wet_e.float()
    og_c.u_vert_xyz = reconstruct_vert_xyz_from_edges(mesh, og_c.u_edge, og_c.wet_e.float())
    div0 = float(compute_scvt_divergence(mesh, og_c.u_edge).abs().mean().item())
    assert div0 > 0.0

    # Compare a_div active in 'bc' vs 'c' mode (should both damp strongly with tight CPU<->GPU parity)
    zeros = torch.zeros(mesh.n_cells)
    og_cpu_run = copy.deepcopy(og_c)
    sfc_cpu_run = copy.deepcopy(sfc_c)
    step_ogcm_voronoi(
        og_cpu_run, sfc_cpu_run, mesh, zeros, zeros, zeros, zeros, zeros, zeros, zeros,
        dt=1800.0, enable_seaice_drift=False, step_bgc=False,
    )
    div1 = float(compute_scvt_divergence(mesh, og_cpu_run.u_edge).abs().mean().item())
    assert div1 < div0, f"BC-grid did not damp divergent perturbation: {div0:.3e} -> {div1:.3e}"

    backend = get_active_gpu_backend("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if backend in ("mps", "cuda"):
        dev = torch.device(backend)
        mesh_g = mesh.to(dev, dtype=torch.float32)
        sfc_g = copy.deepcopy(sfc_c)
        for k, v in vars(sfc_g).items():
            if isinstance(v, torch.Tensor):
                setattr(sfc_g, k, v.to(dev))
        og_g = init_ogcm_state(sfc_g, mesh_g, nz_ocn=4, grid_mode="bc")
        og_g.u_edge = og_c.u_edge.to(dev).clone()
        og_g.u_vert_xyz = og_c.u_vert_xyz.to(dev).clone()
        step_ogcm_voronoi(
            og_g, sfc_g, mesh_g, zeros.to(dev), zeros.to(dev), zeros.to(dev),
            zeros.to(dev), zeros.to(dev), zeros.to(dev), zeros.to(dev),
            dt=1800.0, enable_seaice_drift=False, step_bgc=False,
        )
        assert float((og_g.u_edge.cpu() - og_cpu_run.u_edge).abs().max().item()) < 1.0e-4


def test_convective_adjustment_float32_roundoff_guard() -> None:
    """Tiny float32 residual inversions (~-2e-6 kg m^-4) must not lock KAPPA_V_CONV = 1.0 m^2 s^-1,
    while genuine cooling inversions (~-3e-4 kg m^-4) still trigger full convective adjustment."""
    from aoba.kernels import get_active_gpu_backend
    from aoba.ocean_ogcm import init_ogcm_state, step_ogcm_voronoi
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.surface import SURF_OCEAN, init_surface_state

    devs = ["cpu"]
    if torch.cuda.is_available():
        devs.append("cuda")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append("mps")

    for dev_str in devs:
        dev = torch.device(dev_str)
        if dev_str != "cpu" and get_active_gpu_backend(dev) not in ("mps", "cuda"):
            continue
        mesh = build_scvt_mesh(glevel=2, device=dev)
        mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int8, device=dev)
        mesh.z_bed = torch.full((mesh.n_cells,), -4000.0, device=dev)
        sfc = init_surface_state(mesh.surf_type, t_init=283.25, h_ml_ocean=10.0)
        ogcm = init_ogcm_state(sfc, mesh, nz_ocn=18)
        # Uniform salinity + tiny -2e-6 kg m^-4 residual inversion between k=1 and k=2
        ogcm.sal[:] = 34.7
        ogcm.temp[:] = 283.25
        ogcm.temp[0] = 286.0
        ogcm.temp[1] = 283.2500
        ogcm.temp[2] = 283.2505  # dT = +5e-4 K across 50 m -> drho_dz ~ -1.7e-6 kg m^-4 (inside -2e-5 guard)
        ogcm.temp[3:] = 280.0
        sfc.t_ocean_ml[:] = ogcm.temp[0]
        z0 = torch.zeros(mesh.n_cells, device=dev)
        step_ogcm_voronoi(
            ogcm, sfc, mesh, z0, z0, z0, z0, z0, z0, z0,
            dt=4320.0, enable_seaice_drift=False, enable_fct_zstar=True, step_bgc=False,
        )
        kv_mid = float(ogcm.kv_last[1].max().item())
        assert kv_mid < 0.05, f"Spurious convective lock on {dev_str} for -1.7e-6 kg/m4 residual: kv={kv_mid:.4f}"

        # Genuine unstable inversion (-0.05 K across 50 m -> drho_dz ~ -1.7e-4 kg m^-4 << -2e-5) must still mix
        ogcm.temp[1] = 283.20
        ogcm.temp[2] = 283.25
        step_ogcm_voronoi(
            ogcm, sfc, mesh, z0, z0, z0, z0, z0, z0, z0,
            dt=4320.0, enable_seaice_drift=False, enable_fct_zstar=True, step_bgc=False,
        )
        kv_conv = float(ogcm.kv_last[1].mean().item())
        assert kv_conv > 0.5, f"Genuine convective inversion suppressed on {dev_str}: kv={kv_conv:.4f}"


def test_ogcm_ws3_vertical_momentum_accuracy_and_parity() -> None:
    """Verify 3rd-order non-uniform RK3 vertical momentum advection across C and B-C grid modes."""
    from aoba.kernels import (
        dispatch_ogcm_vadv_ws3_edge_metal,
        dispatch_ogcm_vadv_ws3_vert_metal,
        get_active_gpu_backend,
    )
    from aoba.ocean_bc_grid import _ogcm_vadv_ws3_vert_pytorch, _prepare_bgrid_static_cache
    from aoba.ocean_ogcm import _ogcm_vadv_ws3_edge_pytorch, init_ogcm_state, step_ogcm_voronoi
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.surface import SURF_OCEAN, init_surface_state

    # 1. Exact constant, linear, and quadratic shear test on stretched z* grid with dry seabed cells
    mesh = build_scvt_mesh(glevel=2, device=torch.device("cpu"))
    mesh.surf_type = torch.full((mesh.n_cells,), SURF_OCEAN, dtype=torch.int8)
    mesh.z_bed = torch.full((mesh.n_cells,), -4000.0)
    sfc = init_surface_state(mesh.surf_type, t_init=285.0, h_ml_ocean=10.0)
    og = init_ogcm_state(sfc, mesh, nz_ocn=10, grid_mode="bc")

    h_1d = torch.tensor([10.0, 15.0, 22.0, 30.0, 45.0, 60.0, 80.0, 110.0, 150.0, 200.0])
    z_top = torch.zeros(11)
    z_top[1:] = -torch.cumsum(h_1d, dim=0)
    z_c = 0.5 * (z_top[:-1] + z_top[1:])
    h_e = h_1d.unsqueeze(1).expand(10, mesh.n_edges).contiguous()
    dz_int_e = (z_c[:-1] - z_c[1:]).unsqueeze(1).expand(9, mesh.n_edges).contiguous()
    wet_ef = torch.ones((10, mesh.n_edges))
    wet_int_ef = torch.ones((9, mesh.n_edges))
    # Mask bottom layer on half the edges to verify dry-seabed fallback
    wet_ef[9, ::2] = 0.0
    wet_int_ef[8, ::2] = 0.0
    c0, c1 = mesh.cells_on_edge[:, 0], mesh.cells_on_edge[:, 1]
    w_up = torch.full((11, mesh.n_cells), 2.0e-3)
    w_up[0] = 0.0
    w_up[-1] = 0.0
    f0 = torch.zeros((10, mesh.n_edges))

    # Constant profile -> vadv == 0
    u_const = torch.full((10, mesh.n_edges), 0.75)
    v_const = _ogcm_vadv_ws3_edge_pytorch(f0, u_const, w_up, h_e, dz_int_e, wet_ef, wet_int_ef, c0, c1, dt=1800.0)
    assert float(v_const.abs().max().item()) < 1.0e-7

    # Exact quadratic profile u(z) = a + b*(z/H) + c*(z/H)^2 -> -w * du/dz exact on interior 3-point layers
    z_s = z_c / 722.0
    u_quad = (0.3 + 0.5 * z_s - 0.8 * z_s * z_s).unsqueeze(1).expand(10, mesh.n_edges).contiguous()
    du_dz_exact = (0.5 - 1.6 * z_s) / 722.0
    v_exact = (-2.0e-3 * du_dz_exact).unsqueeze(1).expand(10, mesh.n_edges)
    v_quad = _ogcm_vadv_ws3_edge_pytorch(f0, u_quad, w_up, h_e, dz_int_e, wet_ef, wet_int_ef, c0, c1, dt=1800.0)
    # Interior layers k=2..6 have full 3-point wet stencils on both sides for every edge
    err_quad = float((v_quad[2:7] - v_exact[2:7]).abs().max().item())
    assert err_quad < 1.0e-8, f"Non-uniform quadratic vertical advection error: {err_quad:.3e}"

    # Downwelling check (w < 0)
    w_dn = -w_up
    v_quad_dn = _ogcm_vadv_ws3_edge_pytorch(f0, u_quad, w_dn, h_e, dz_int_e, wet_ef, wet_int_ef, c0, c1, dt=1800.0)
    err_quad_dn = float((v_quad_dn[2:7] + v_exact[2:7]).abs().max().item())
    assert err_quad_dn < 1.0e-8, f"Downwelling quadratic vertical advection error: {err_quad_dn:.3e}"

    # 1b. Non-positive 2*dz growth under all dw/dz (divergence, updraft-base, convergence)
    u_2dz = torch.tensor([(-1.0) ** k for k in range(10)], dtype=torch.float32).unsqueeze(1)
    h_2d = torch.full((10, 1), 30.0)
    dzi_2d = torch.full((9, 1), 30.0)
    we_2d = torch.ones((10, 1))
    wi_2d = torch.ones((9, 1))
    c0_0 = torch.tensor([0], dtype=torch.long)
    for w_lo, w_hi in ((1.0e-3, 0.0), (1.0e-3, -1.0e-3), (1.0e-3, 1.0e-3), (0.0, -1.0e-3), (-1.0e-3, 1.0e-3)):
        w_prof = torch.zeros((11, 1))
        w_prof[5] = w_lo
        w_prof[4] = w_hi
        va_2d = _ogcm_vadv_ws3_edge_pytorch(torch.zeros_like(u_2dz), u_2dz, w_prof, h_2d, dzi_2d, we_2d, wi_2d, c0_0, c0_0, dt=1800.0)
        assert float((va_2d[4] * u_2dz[4]).item()) <= 1.0e-12, (
            f"OGCM 2*dz growth under (w_lo={w_lo}, w_hi={w_hi}): {float((va_2d[4] * u_2dz[4]).item()):+.3e}"
        )

    # 2. EUC shear-preservation vs 1st-order upwind & RK3 stability at moderate CFL_w ~ 0.35
    u_jet = torch.exp(-((z_c + 120.0) / 55.0) ** 2)
    h_u = torch.full((10, 1), 30.0)
    dz_u = torch.full((9, 1), 30.0)
    we_u = torch.ones((10, 1))
    wi_u = torch.ones((9, 1))
    c0_1 = torch.tensor([0], dtype=torch.long)
    w_euc = torch.full((11, 1), 5.8e-3)  # CFL_w = 5.8e-3 * 1800 / 30 = 0.348
    w_euc[0] = 0.0
    w_euc[-1] = 0.0
    dt_euc = 1800.0
    u_upw_s = u_jet.unsqueeze(1).clone()
    u_ws3_s = u_jet.unsqueeze(1).clone()
    for _ in range(12):
        # 1st-order upwind
        du = (u_upw_s[1:] - u_upw_s[:-1]) / dz_u
        va_l = torch.cat([w_euc[1:-1] * du, torch.zeros((1, 1))], dim=0)
        u_upw_s = u_upw_s + dt_euc * va_l
        # 3-stage Wicker-Skamarock RK3 with WS3
        u_0 = u_ws3_s
        for rk_dt in (dt_euc / 3.0, 0.5 * dt_euc, dt_euc):
            va_w = _ogcm_vadv_ws3_edge_pytorch(torch.zeros_like(u_0), u_ws3_s, w_euc, h_u, dz_u, we_u, wi_u, c0_1, c0_1, dt_euc)
            u_ws3_s = u_0 + rk_dt * va_w
    assert torch.isfinite(u_ws3_s).all()
    assert float(u_ws3_s.max().item()) > float(u_upw_s.max().item()) + 0.03, (
        f"Expected WS3 jet peak ({float(u_ws3_s.max()):.3f}) > upwind ({float(u_upw_s.max()):.3f})"
    )

    # 3. CPU <-> GPU parity for both edge and vertex WS3 kernels, plus step_ogcm_voronoi smoke on "c" & "bc"
    gpu_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "")
    if gpu_str:
        dev_g = torch.device(gpu_str)
        if get_active_gpu_backend(dev_g) in ("mps", "cuda"):
            mesh_g = build_scvt_mesh(glevel=2, device=dev_g)
            mesh_g.surf_type = mesh.surf_type.to(dev_g)
            mesh_g.z_bed = mesh.z_bed.to(dev_g)
            f_edge_cpu = _ogcm_vadv_ws3_edge_pytorch(f0, u_quad, w_up, h_e, dz_int_e, wet_ef, wet_int_ef, c0, c1, dt=1800.0)
            f_edge_gpu = dispatch_ogcm_vadv_ws3_edge_metal(
                mesh_g, f_base=f0.to(dev_g), u_s=u_quad.to(dev_g), w_vel=w_up.to(dev_g),
                h_e_safe=h_e.to(dev_g), dz_int_e=dz_int_e.to(dev_g),
                wet_ef=wet_ef.to(dev_g), wet_int_ef=wet_int_ef.to(dev_g), dt=1800.0,
            )
            assert float((f_edge_gpu.cpu() - f_edge_cpu).abs().max().item()) < 1.0e-6

            # Vertex parity
            cache_c: dict = {"dz_int_e": dz_int_e}
            tau_woh = torch.zeros((10, mesh.n_edges))
            bcs_c = _prepare_bgrid_static_cache(mesh, og, cache_c, wet_ef, wet_int_ef, h_e, tau_woh, 2.5e-3)
            nv = int(mesh.n_verts)
            u_v_c = torch.randn((3, 10, nv))
            f_v0_c = torch.zeros_like(u_v_c)
            bcs_c["h_v_safe"] = h_1d.unsqueeze(1).expand(10, nv).contiguous()
            bcs_c["wet_int_vf"] = torch.ones((9, nv))
            f_v_cpu = _ogcm_vadv_ws3_vert_pytorch(mesh, f_v0_c, u_v_c, w_up, wet_ef, bcs_c, dt=1800.0)
            f_v_gpu = dispatch_ogcm_vadv_ws3_vert_metal(
                mesh_g, f_base_v=f_v0_c.to(dev_g), u_vert_s=u_v_c.to(dev_g), w_vel=w_up.to(dev_g),
                h_v_safe=bcs_c["h_v_safe"].to(dev_g), wet_ef=wet_ef.to(dev_g),
                wet_int_vf=bcs_c["wet_int_vf"].to(dev_g), dt=1800.0,
            )
            assert float((f_v_gpu.cpu() - f_v_cpu).abs().max().item()) < 1.0e-6

            # End-to-end 2-step step_ogcm_voronoi parity for both "c" and "bc" modes
            # (step 1 develops non-zero u_edge & w_vel; step 2 exercises non-zero WS3 vertical advection)
            for gm in ("c", "bc"):
                sfc_c = init_surface_state(mesh.surf_type, t_init=285.0, h_ml_ocean=10.0)
                og_c = init_ogcm_state(sfc_c, mesh, nz_ocn=10, grid_mode=gm)
                sfc_g = init_surface_state(mesh_g.surf_type, t_init=285.0, h_ml_ocean=10.0)
                og_g = init_ogcm_state(sfc_g, mesh_g, nz_ocn=10, grid_mode=gm)
                tx_c = torch.full((mesh.n_cells,), 0.15)
                z_c0 = torch.zeros(mesh.n_cells)
                for _ in range(2):
                    step_ogcm_voronoi(
                        og_c, sfc_c, mesh, tx_c, z_c0, z_c0, z_c0, z_c0, z_c0, z_c0,
                        dt=1800.0, enable_seaice_drift=False, step_bgc=False, enable_ws3_vertical_momentum=True,
                    )
                    step_ogcm_voronoi(
                        og_g, sfc_g, mesh_g, tx_c.to(dev_g), z_c0.to(dev_g), z_c0.to(dev_g), z_c0.to(dev_g),
                        z_c0.to(dev_g), z_c0.to(dev_g), z_c0.to(dev_g),
                        dt=1800.0, enable_seaice_drift=False, step_bgc=False, enable_ws3_vertical_momentum=True,
                    )
                assert torch.isfinite(og_g.u_edge).all()
                assert float((og_g.u_edge.cpu() - og_c.u_edge).abs().max().item()) < 5.0e-4, f"mode={gm} parity mismatch"



if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_") and callable(fn):
            fn()
            print(f"PASS: {name}")
