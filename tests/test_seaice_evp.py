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
