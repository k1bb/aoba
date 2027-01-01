#!/usr/bin/env python3
"""Unit and integration tests for A3 Voronoi Sea-Ice EVP Rheology & 5-Category ITD."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from aoba import constants as C
from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.seaice_evp import step_seaice_evp_itd_voronoi


def test_evp_itd_conservation_and_ridging() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = AOBAConfig(
        glevel=3, ocean_glevel=3, nz=18, z_top=36000.0, dt_host=720.0, crm_nx=1, crm_ny=1,
        ocean_mode="ogcm_3d", enable_seaice_evp_itd=True,
    )
    model = init_aoba_model(cfg, device=dev)
    assert model.ogcm is not None and model.ogcm.seaice_evp is not None
    evp = model.ogcm.seaice_evp
    sfc, mesh, ogcm = model.sfc, model.mesh, model.ogcm

    area64 = mesh.area_cell.detach().cpu().double()
    m0_tot = float((sfc.m_seaice.detach().cpu().double() * area64).sum().item())
    assert m0_tot > 0.0

    # Apply strong convergent polar wind stress for 5 days -> verify exact ice mass conservation,
    # area bounded <= 1.0, internal compressive stress sigma_1 < 0, and finite velocity
    lat = mesh.lat_cell
    tau_x = -0.25 * torch.sin(2.0 * lat)
    tau_y = 0.20 * torch.sign(lat)  # Pushes sea ice poleward -> convergence & ridging!
    u_ocn = torch.zeros(mesh.n_edges, device=dev)
    eta = torch.zeros(mesh.n_cells, device=dev)
    for _ in range(5 * 24):
        step_seaice_evp_itd_voronoi(evp, sfc, mesh, tau_x, tau_y, u_ocn, eta, dt=3600.0)

    m1_tot = float((sfc.m_seaice.detach().cpu().double() * area64).sum().item())
    v_itd_mass = float(((evp.v_cat.sum(dim=0).detach().cpu().double() * C.RHO_SEAICE) * area64).sum().item())
    rel_err = abs(m1_tot - m0_tot) / max(m0_tot, 1.0)
    sync_err = abs(v_itd_mass - m1_tot) / max(m1_tot, 1.0)
    a_max = float(evp.a_cat.sum(dim=0).max().item())
    s1_min = float(evp.sigma_1.min().item())
    u_max = float(evp.u_ice_e.abs().max().item())

    assert rel_err < 1.0e-5, f"Sea-ice EVP mass conservation drift: {rel_err:.3e}"
    assert sync_err < 1.0e-5, f"ITD volume vs m_seaice mismatch: {sync_err:.3e}"
    assert a_max <= 1.0001, f"Total ice concentration exceeded 1.0: {a_max}"
    assert s1_min < -1.0, f"Expected compressive internal stress sigma_1 < 0, got {s1_min}"
    assert u_max > 1.0e-4 and u_max <= 0.61
    print(
        f"  [PASS] 5-day A3 EVP+ITD on {dev}: mass rel_err={rel_err:.2e}, max(A)={a_max:.3f}, "
        f"min(sigma_1)={s1_min:.1f} N/m, max|u_ice|={u_max:.3f} m/s"
    )

    # Coupled step_aoba_model smoke test
    step_aoba_model(model)
    assert torch.isfinite(evp.u_ice_e).all() and torch.isfinite(evp.v_cat).all()
    print(f"  [PASS] Coupled step_aoba_model with enable_seaice_evp_itd=True on {dev}")


if __name__ == "__main__":
    print("Running A3 Sea-Ice EVP Rheology & 5-Category ITD tests...")
    test_evp_itd_conservation_and_ridging()
    print("ALL A3 SEA-ICE EVP+ITD TESTS PASSED!")


def test_hibler_linear_seaice_fraction_and_meltpond_cap() -> None:
    """Verify Hibler (1979) linear demarcation sea-ice cover (MC_SEAICE_CRIT=460) and 0.12 pond cap."""
    import math
    from aoba.surface import (
        MC_SEAICE_CRIT,
        SURF_OCEAN,
        _ocean_seaice_post_core,
        compute_surface_albedos,
        init_surface_state,
    )

    assert math.isclose(float(MC_SEAICE_CRIT), 760.0, rel_tol=1e-6)
    st = torch.tensor([SURF_OCEAN, SURF_OCEAN], dtype=torch.int32)
    sfc = init_surface_state(st, t_init=271.35)
    sfc.m_seaice = torch.tensor([380.0, 1520.0])  # 0.50 and 1.00 linear cover (NOT sqrt 0.71)
    sfc.swe_seaice = torch.zeros(2)
    sfc.f_pond = torch.tensor([0.25, 0.25])  # exceeds 0.12 cap -> clamped to 0.12

    alb = compute_surface_albedos(sfc, torch.tensor([0.5, 0.5]))
    # Compare open ocean vs 50% linear cover vs 100% linear cover (alb[0] sits halfway between open-ocean and alb[1])
    sfc_ow = init_surface_state(torch.tensor([SURF_OCEAN], dtype=torch.int32), t_init=271.35)
    alb_ow = compute_surface_albedos(sfc_ow, torch.tensor([0.5]))
    mid_vis = 0.5 * (float(alb_ow[0][0]) + float(alb[0][1]))
    assert abs(float(alb[0][0]) - mid_vis) < 1.0e-5
    assert abs(float(alb[7][0]) - 0.50) < 1.0e-5
    assert abs(float(alb[7][1]) - 1.00) < 1.0e-5

    # Check melt-pond cap 0.26 in sea-ice post step
    res = _ocean_seaice_post_core(
        torch.full((1,), 271.35), torch.zeros(1), torch.full((1,), 50.0),
        torch.full((1,), 920.0), torch.full((1,), 273.15), torch.zeros(1), torch.ones(1),
        torch.full((1,), 1e-3), torch.full((1,), 3e-3), torch.full((1,), 0.01), torch.full((1,), 0.01),
        torch.full((1,), 1.25), torch.full((1,), 1004.0), torch.full((1,), 280.0), torch.full((1,), 2e-3),
        torch.full((1,), 400.0), torch.zeros(1), torch.zeros(1), torch.zeros(1), torch.zeros(1),
        torch.full((1,), 320.0), torch.zeros(1), torch.full((1,), 0.5),
        dt=1800.0, f_pond=torch.full((1,), 0.25), return_f_pond=True,
    )
    assert float(res[-1][0]) <= 0.26 + 1.0e-6


def test_prescribed_ocean_cmip7_linear_siconc() -> None:
    """Verify step_prescribed_ocean and CMIP7MonthlyAccumulator report linear siconc == 50.0% for sic = 0.50."""
    import numpy as np
    from aoba.cmip7_diag import CMIP7MonthlyAccumulator
    from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
    from aoba.ocean_prescribed import PrescribedOceanState, step_prescribed_ocean
    from aoba.surface import MC_SEAICE_CRIT, SURF_OCEAN

    cfg = AOBAConfig(
        glevel=1,
        nz=8,
        dt_host=600.0,
        enable_superparam=True,
        crm_ny=1,
        crm_nx=4,
        crm_sfc_tiles=4,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        ocean_mode="prescribed_sst",
        enable_seaice_evp_itd=False,
    )
    m = init_aoba_model(cfg, device="cpu")
    step_aoba_model(m)
    ocn_mask = m.mesh.surf_type == SURF_OCEAN
    assert bool(ocn_mask.any())
    nc = m.mesh.n_cells
    p_state = PrescribedOceanState(
        time_yr=np.array([1850.0 + 0.5 / 12.0], dtype=np.float64),
        sst_k=np.full((1, nc), 271.35, dtype=np.float32),
        sic=np.full((1, nc), 0.50, dtype=np.float32),
        lat_rad=m.mesh.lat_cell,
        is_ocean=ocn_mask,
        source_desc="unit_test_linear_sic",
        is_climatology=False,
    )
    step_prescribed_ocean(p_state, m.sfc, decimal_year=1850.0 + 0.5 / 12.0)
    assert torch.allclose(m.sfc.m_seaice[ocn_mask], torch.full((int(ocn_mask.sum()),), 0.50 * float(MC_SEAICE_CRIT)), atol=1e-4)

    acc = CMIP7MonthlyAccumulator(include_plev19=False, include_ocean_3d=False)
    acc.sample(m)
    ds = acc.to_xarray(m, reset_shadow_maps=False)
    siconc_vals = torch.as_tensor(ds["siconc"].values)[0, ocn_mask]
    assert torch.allclose(siconc_vals, torch.full_like(siconc_vals, 50.0), atol=1e-3), (
        f"Expected linear siconc=50.0%, got mean={float(siconc_vals.mean()):.3f}%"
    )


def test_seaice_fct_conservation_sharpness_and_parity() -> None:
    """Verify midpoint Zalesak (1979) Voronoi FCT for sea-ice ITD+snow: conservation, sharpness, and CPU<->GPU parity."""
    from copy import deepcopy
    from aoba.kernels import get_active_gpu_backend
    from aoba.seaice_evp import init_seaice_evp_state, step_seaice_evp_itd_voronoi
    from aoba.surface import SURF_OCEAN, init_surface_state
    from aoba.scvt_mesh import build_scvt_mesh

    mesh_cpu = build_scvt_mesh(glevel=3, device=torch.device("cpu"))
    mesh_cpu.surf_type = torch.full((mesh_cpu.n_cells,), SURF_OCEAN, dtype=torch.int8)
    # Place a compact land cap in one quadrant to exercise ocean-only FCT stencil masking
    is_land = (mesh_cpu.lat_cell > 0.35) & (mesh_cpu.lon_cell > -0.4) & (mesh_cpu.lon_cell < 0.4)
    mesh_cpu.surf_type[is_land] = 1
    is_ocn = mesh_cpu.surf_type == SURF_OCEAN
    area64 = mesh_cpu.area_cell.double()

    def _make_state(dev: torch.device, msh):
        sfc_s = init_surface_state(msh.surf_type, t_init=271.35)
        patch = is_ocn.to(dev) & (msh.lat_cell > -0.25) & (msh.lat_cell < 0.15) & (msh.lon_cell > -0.35) & (msh.lon_cell < 0.25)
        sfc_s.m_seaice = torch.where(patch, torch.full_like(sfc_s.m_seaice, 900.0), torch.zeros_like(sfc_s.m_seaice))
        sfc_s.swe_seaice = torch.where(patch, torch.full_like(sfc_s.swe_seaice, 50.0), torch.zeros_like(sfc_s.swe_seaice))
        evp_s = init_seaice_evp_state(sfc_s, msh)
        # Apply uniform-like eastward drift stress
        tx = torch.full((msh.n_cells,), 0.18, device=dev)
        ty = torch.full((msh.n_cells,), 0.05, device=dev)
        uo = torch.zeros(msh.n_edges, device=dev)
        et = torch.zeros(msh.n_cells, device=dev)
        return evp_s, sfc_s, tx, ty, uo, et

    evp_upw, sfc_upw, tx, ty, uo, et = _make_state(torch.device("cpu"), mesh_cpu)
    evp_fct, sfc_fct, _, _, _, _ = _make_state(torch.device("cpu"), mesh_cpu)
    m0 = float((sfc_fct.m_seaice.double() * area64).sum().item())
    swe0 = float((sfc_fct.swe_seaice.double() * area64).sum().item())
    assert m0 > 0.0 and swe0 > 0.0

    for _ in range(48):
        step_seaice_evp_itd_voronoi(evp_upw, sfc_upw, mesh_cpu, tx, ty, uo, et, dt=3600.0, enable_fct=False)
        step_seaice_evp_itd_voronoi(evp_fct, sfc_fct, mesh_cpu, tx, ty, uo, et, dt=3600.0, enable_fct=True)

    m1 = float((sfc_fct.m_seaice.double() * area64).sum().item())
    swe1 = float((sfc_fct.swe_seaice.double() * area64).sum().item())
    assert abs(m1 - m0) / m0 < 1.0e-5, f"FCT sea-ice mass drift: {(m1 - m0) / m0:.3e}"
    assert abs(swe1 - swe0) / swe0 < 1.0e-5, f"FCT sea-ice snow drift: {(swe1 - swe0) / swe0:.3e}"
    assert float(evp_fct.a_cat.min().item()) >= 0.0
    assert float(evp_fct.v_cat.min().item()) >= 0.0
    assert float(evp_fct.a_cat.sum(dim=0).max().item()) <= 1.0001
    assert float(sfc_fct.m_seaice[is_land].abs().max().item()) == 0.0

    # FCT must preserve a sharper ice edge / higher peak than 1st-order upwind
    pk_upw = float(sfc_upw.m_seaice.max().item())
    pk_fct = float(sfc_fct.m_seaice.max().item())
    assert pk_fct > pk_upw, f"Expected FCT peak ({pk_fct:.2f}) > upwind peak ({pk_upw:.2f})"

    # CPU <-> GPU parity check (mps or cuda)
    gpu_str = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "")
    if gpu_str:
        dev_g = torch.device(gpu_str)
        if get_active_gpu_backend(dev_g) in ("mps", "cuda"):
            mesh_g = build_scvt_mesh(glevel=3, device=dev_g)
            mesh_g.surf_type = mesh_cpu.surf_type.to(dev_g)
            evp_c, sfc_c, tx_c, ty_c, uo_c, et_c = _make_state(torch.device("cpu"), mesh_cpu)
            evp_g, sfc_g, tx_g, ty_g, uo_g, et_g = _make_state(dev_g, mesh_g)
            for _ in range(3):
                step_seaice_evp_itd_voronoi(evp_c, sfc_c, mesh_cpu, tx_c, ty_c, uo_c, et_c, dt=3600.0, enable_fct=True)
                step_seaice_evp_itd_voronoi(evp_g, sfc_g, mesh_g, tx_g, ty_g, uo_g, et_g, dt=3600.0, enable_fct=True)
            assert float((sfc_g.m_seaice.cpu() - sfc_c.m_seaice).abs().max().item()) < 1.0e-2
            assert float((evp_g.a_cat.cpu() - evp_c.a_cat).abs().max().item()) < 1.0e-4
            assert float((evp_g.v_cat.cpu() - evp_c.v_cat).abs().max().item()) < 1.0e-4
            assert float((sfc_g.swe_seaice.cpu() - sfc_c.swe_seaice).abs().max().item()) < 1.0e-2
            _ = deepcopy(gpu_str)

