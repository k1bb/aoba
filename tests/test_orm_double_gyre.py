"""Unit and integration tests for AOBA-ORM planar hexagonal closed-basin beta-plane B-C OGCM."""

from __future__ import annotations

import numpy as np
import torch

from aoba import build_configs_from_dict, init_aoba_model, step_aoba_model
from aoba.params import MODE_CATALOG, compose_mode_and_experiment, is_mode_experiment_compatible
from aoba.scvt_mesh import build_planar_diamond_scvt_mesh
from aoba.surface import SURF_LAND, SURF_OCEAN


def test_aoba_orm_modes_and_experiments() -> None:
    assert "aoba_orm" in MODE_CATALOG
    assert is_mode_experiment_compatible("aoba_orm", "double_gyre")[0]
    assert is_mode_experiment_compatible("aoba_orm", "double_gyre_hr")[0]
    assert not is_mode_experiment_compatible("aoba_orm", "rce_tc_20n")[0]
    assert not is_mode_experiment_compatible("aoba_esm", "double_gyre")[0]

    d7 = compose_mode_and_experiment("aoba_orm", "double_gyre")
    d9 = compose_mode_and_experiment("aoba_orm", "double_gyre_hr")
    assert d7["grid"]["planar_nx"] == 64 and d7["grid"]["planar_beta_plane"] is True
    assert d7["forcing"]["ocean_mode"] == "ogcm_only" and d7["forcing"]["ocean_grid_mode"] == "bc"
    assert d9["grid"]["planar_nx"] == 256 and d9["grid"]["glevel"] == 9


def test_closed_basin_leak_free_and_beta_plane() -> None:
    mesh = build_planar_diamond_scvt_mesh(
        nx=24, ny=24, glevel=7, lat_deg=35.0, surface_mode="closed_basin",
        beta_plane=True, ocean_depth_m=4000.0, device="cpu",
    )
    is_ocn = mesh.surf_type == SURF_OCEAN
    assert is_ocn.any() and (mesh.surf_type == SURF_LAND).any()
    assert torch.allclose(mesh.z_bed[is_ocn], torch.full_like(mesh.z_bed[is_ocn], -4000.0))
    # Zero wet edges may wrap across the periodic diamond seam
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    wet_e = is_ocn[c0] & is_ocn[c1]
    dy_e = (mesh.planar_y_m[c1] - mesh.planar_y_m[c0]).abs()
    dx_e = (mesh.planar_x_m[c1] - mesh.planar_x_m[c0]).abs()
    assert torch.all(dy_e[wet_e] < 2.0 * mesh.planar_dx_m)
    assert torch.all(dx_e[wet_e] < 2.0 * mesh.planar_dx_m)
    # Monotonic beta-plane f_cell in y
    assert float(mesh.f_cell[is_ocn].max() - mesh.f_cell[is_ocn].min()) > 2.0e-5


def test_planar_bc_double_gyre_step_and_hallberg_gm_scaling() -> None:
    raw = compose_mode_and_experiment("aoba_orm", "double_gyre")
    raw["grid"]["planar_nx"] = 20
    raw["grid"]["planar_ny"] = 20
    raw["grid"]["planar_dx"] = 3837130.97 / 20.0
    raw["forcing"]["ocean_nz"] = 8
    cfg, _ = build_configs_from_dict(raw, apply_modules=True)
    m = init_aoba_model(cfg, device=torch.device("cpu"))
    assert m.ogcm is not None and m.ogcm.grid_mode == "bc"
    wet0 = m.ogcm.wet_c[0]
    h_eff0 = m.ogcm.h_c.clone()
    h_eff0[0] = torch.where(wet0, m.ogcm.h_c[0] + m.ogcm.eta, torch.zeros_like(m.ogcm.eta))
    vol0 = float((h_eff0 * m.mesh.area_cell.unsqueeze(0)).sum().item())
    salt0 = float((h_eff0 * m.mesh.area_cell.unsqueeze(0) * m.ogcm.sal).sum().item())

    for _ in range(12):
        step_aoba_model(m, compute_diagnostics=False)

    assert torch.isfinite(m.ogcm.eta).all() and torch.isfinite(m.ogcm.u_edge).all()
    assert torch.isfinite(m.ogcm.u_vert_xyz).all()
    h_eff1 = m.ogcm.h_c.clone()
    h_eff1[0] = torch.where(wet0, m.ogcm.h_c[0] + m.ogcm.eta, torch.zeros_like(m.ogcm.eta))
    vol1 = float((h_eff1 * m.mesh.area_cell.unsqueeze(0)).sum().item())
    salt1 = float((h_eff1 * m.mesh.area_cell.unsqueeze(0) * m.ogcm.sal).sum().item())
    assert abs(vol1 - vol0) / vol0 < 1.0e-5
    assert abs(salt1 - salt0) / salt0 < 1.0e-5

    # Verify Hallberg R_GM attenuation between OG7 (60 km) and OG9 (15 km)
    for g_lvl, nx, lo, hi in ((7, 64, 0.72, 1.0), (9, 256, 0.05, 0.40)):
        mg = build_planar_diamond_scvt_mesh(
            nx=nx, ny=nx, glevel=g_lvl, lat_deg=35.0, surface_mode="closed_basin",
            beta_plane=True, ocean_depth_m=4000.0, device="cpu",
        )
        f_e = 0.5 * (mg.f_cell[mg.cells_on_edge[:, 0]] + mg.f_cell[mg.cells_on_edge[:, 1]]).numpy()
        c1 = 2.2 * (0.60 + 0.40 / (1.0 + (np.abs(f_e) / 8.0e-5) ** 2))
        ld = c1 / np.maximum(np.abs(f_e), 1.0e-6)
        r_gm = 1.0 / (1.0 + (ld / mg.dc_edge.numpy()) ** 2)
        wet_e = ((mg.surf_type[mg.cells_on_edge[:, 0]] == SURF_OCEAN) & (mg.surf_type[mg.cells_on_edge[:, 1]] == SURF_OCEAN)).numpy()
        mean_rgm = float(r_gm[wet_e].mean())
        assert lo < mean_rgm < hi, f"glevel={g_lvl} mean R_GM={mean_rgm:.3f} outside ({lo}, {hi})"
