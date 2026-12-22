#!/usr/bin/env python3
"""Unit and integration tests for doubly-periodic planar hexagonal Voronoi SP-RM (`plane-AOBA`)."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import numpy as np
import pytest
import torch

from aoba import (
    AOBAConfig,
    constants as C,
    init_aoba_model,
    load_aoba_toml,
    build_configs_from_dict,
    step_aoba_model,
)
from aoba.crm_self_distill import select_teacher_indices
from aoba.scvt_dynamics import compute_scvt_divergence, compute_scvt_vorticity, step_scvt_rk3_hevi
from aoba.scvt_mesh import build_planar_diamond_scvt_mesh, resolve_planar_hex_dx


def test_resolve_planar_hex_dx_matches_glevel6() -> None:
    dx6 = resolve_planar_hex_dx(glevel=6, planar_dx=0.0)
    n6 = 10 * (4 ** 6) + 2
    area_g6 = 4.0 * math.pi * (C.EARTH_RADIUS ** 2) / n6
    area_hex = 0.5 * math.sqrt(3.0) * dx6 * dx6
    assert abs(area_hex - area_g6) / area_g6 < 1.0e-12
    assert abs(dx6 - 119910.34) < 0.5
    assert resolve_planar_hex_dx(glevel=6, planar_dx=50000.0) == 50000.0


def test_planar_hex_geometry_div_curl_and_trisk() -> None:
    mesh = build_planar_diamond_scvt_mesh(nx=16, ny=16, glevel=6, surface_mode="ocean", device="cpu", dtype=torch.float64)
    assert mesh.is_planar is True
    assert mesh.n_cells == 256
    assert mesh.n_edges == 768
    assert mesh.n_verts == 512
    assert (mesh.n_edges_on_cell == 6).all()

    # Verify Wigner-Seitz coordinates map all cells uniquely (zero duplicate centers)
    xy = torch.stack([mesh.planar_x_m, mesh.planar_y_m], dim=-1).numpy()
    dmat = np.linalg.norm(xy[:, None, :] - xy[None, :, :], axis=-1)
    np.fill_diagonal(dmat, np.inf)
    assert float(dmat.min()) > 0.99 * mesh.planar_dx_m

    # Outer regular hexagon check
    outer = mesh.planar_outer_hex_m.numpy()
    radii = np.linalg.norm(outer, axis=-1)
    assert np.allclose(radii, radii[0], rtol=1.0e-12)

    # curl(grad(phi)) == 0 to machine precision
    rng = torch.Generator(device="cpu").manual_seed(7)
    phi = torch.randn((mesh.n_cells,), generator=rng, dtype=torch.float64)
    c0, c1 = mesh.cells_on_edge[:, 0], mesh.cells_on_edge[:, 1]
    grad_phi = (phi[c1] - phi[c0]) / mesh.dc_edge
    curl_g = compute_scvt_vorticity(mesh, grad_phi)
    assert float(curl_g.abs().max().item()) < 1.0e-13

    # Exact TRiSK skew-symmetry: dv_e * w_{e,e'} + dv_{e'} * w_{e',e} == 0
    te = mesh.trisk_edges.numpy()
    tw = mesh.trisk_weights.numpy()
    dv = mesh.dv_edge.numpy()
    w_mat = np.zeros((mesh.n_edges, mesh.n_edges), dtype=np.float64)
    for e in range(mesh.n_edges):
        for s in range(10):
            ep = te[e, s]
            w_mat[e, ep] += dv[e] * tw[e, s]
    assert np.max(np.abs(w_mat + w_mat.T)) < 1.0e-10

    # Exact TRiSK tangential velocity reconstruction for uniform wind (3.0, -5.0)
    un_u = 3.0 * mesh.east_normal_edge - 5.0 * mesh.north_normal_edge
    ut_exact = 3.0 * (-mesh.north_normal_edge) - 5.0 * mesh.east_normal_edge
    ut_trisk = (mesh.trisk_weights * un_u[mesh.trisk_edges]).sum(dim=1)
    assert float((ut_trisk - ut_exact).abs().max().item()) < 1.0e-12

    # Divergence of uniform constant vector field is zero
    ux_const = torch.full((mesh.n_cells,), 7.5, dtype=torch.float64)
    uy_const = torch.full((mesh.n_cells,), -3.2, dtype=torch.float64)
    u_edge_const = ux_const[c0] * mesh.east_normal_edge + uy_const[c0] * mesh.north_normal_edge
    div_const = compute_scvt_divergence(mesh, u_edge_const)
    assert float(div_const.abs().max().item()) < 1.0e-14

    # Device transfer preserves planar metadata & tangent basis
    mesh32 = mesh.to("cpu", dtype=torch.float32)
    assert getattr(mesh32, "is_planar", False) is True
    assert hasattr(mesh32, "_agrid_basis_cpu64")
    assert mesh32.planar_hex_verts_m.shape == (256, 6, 2)


@pytest.mark.parametrize("grid_mode", ["c", "ac"])
def test_planar_hex_dynamics_mass_conservation(grid_mode: str) -> None:
    cfg = AOBAConfig(
        domain_mode="planar_hex",
        planar_nx=8,
        planar_ny=8,
        glevel=6,
        atmos_grid_mode=grid_mode,
        nz=16,
        z_top=24000.0,
        dz_min=60.0,
        z_sponge_base=18000.0,
        tau_sponge_min=600.0,
        crm_nx=4,
        crm_ny=4,
        crm_dx=2000.0,
        crm_sfc_tiles=0,
        enable_superparam=True,
        enable_crm_self_distill=False,
        enable_rad_self_distill=False,
        ocean_mode="fixed_sst",
        planar_sst_k=300.0,
        insolation_mode="rcemip_constant",
        use_earth2014=False,
        use_soil_texture=False,
        enable_dust=False,
        enable_ocean_bgc=False,
        enable_river_routing=False,
        enable_land_carbon=False,
        enable_land_nitrogen=False,
        enable_lightning=False,
        enable_natural_aerosols=False,
        enable_anthro_aerosols=False,
        enable_maml_subgrid_topo=False,
        enable_maml_wetlands_lakes=False,
        enable_dynamic_lakes=False,
        enable_wave_coupling=False,
        enable_water_isotopes=False,
        enable_oro_gwd=False,
        enable_nonoro_gwd=False,
        o3_mode="rcemip",
        dt_host=300.0,
        n_crm_dyn_substeps=4,
    )
    model = init_aoba_model(cfg, device="cpu")
    m0 = float((model.atmos.rho_d * model.atmos.dz_c * model.mesh.area_cell.unsqueeze(0)).sum().item())
    for _ in range(4):
        step_scvt_rk3_hevi(model.atmos, model.mesh, model.vgrid, dt_dyn=300.0, grid_mode=grid_mode)
    m1 = float((model.atmos.rho_d * model.atmos.dz_c * model.mesh.area_cell.unsqueeze(0)).sum().item())
    assert abs(m1 - m0) / m0 < 2.0e-5


def test_planar_sp_rm_coupled_ossp_pinned_and_explicit() -> None:
    # 1. OSSP mode with pinned landmark teacher cells
    cfg_ossp = AOBAConfig(
        domain_mode="planar_hex",
        planar_nx=8,
        planar_ny=8,
        glevel=6,
        atmos_grid_mode="ac",
        nz=16,
        z_top=24000.0,
        dz_min=60.0,
        z_sponge_base=18000.0,
        tau_sponge_min=600.0,
        crm_nx=4,
        crm_ny=4,
        crm_dx=2000.0,
        crm_sfc_tiles=4,
        enable_superparam=True,
        enable_crm_self_distill=True,
        enable_rad_self_distill=True,
        crm_distill_stride=16,
        crm_distill_warmup_steps=2,
        crm_distill_dwell_steps=4,
        crm_distill_hidden_dim=64,
        crm_distill_replay_size=256,
        ocean_mode="fixed_sst",
        planar_sst_k=300.0,
        insolation_mode="rcemip_constant",
        rcemip_cos_zenith=0.7426,
        solar_constant=551.58,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        o3_mode="rcemip",
        use_earth2014=False,
        use_soil_texture=False,
        enable_dust=False,
        enable_ocean_bgc=False,
        enable_river_routing=False,
        enable_land_carbon=False,
        enable_land_nitrogen=False,
        enable_lightning=False,
        enable_natural_aerosols=False,
        enable_anthro_aerosols=False,
        enable_maml_subgrid_topo=False,
        enable_maml_wetlands_lakes=False,
        enable_dynamic_lakes=False,
        enable_wave_coupling=False,
        enable_water_isotopes=False,
        enable_oro_gwd=False,
        enable_nonoro_gwd=False,
        enable_rad_3d_tica=False,
        dt_host=300.0,
        n_crm_dyn_substeps=4,
        rad_stride=1,
    )
    m_ossp = init_aoba_model(cfg_ossp, device="cpu")
    pin = torch.tensor([36, 12], dtype=torch.int64, device="cpu")
    m_ossp.crm_distill.pinned_teacher_ids = pin
    for _ in range(4):
        diag = step_aoba_model(m_ossp)
        assert math.isfinite(diag.global_mean_t_sfc_k)
        assert math.isfinite(diag.global_mean_olr_wm2)
        t_idx, s_idx = select_teacher_indices(m_ossp.crm_distill, allow_sparse_warmup=True)
        assert 36 in t_idx.tolist() and 12 in t_idx.tolist()
        assert t_idx.numel() + s_idx.numel() == 64

    # 2. Explicit SP-RM mode (no OSSP)
    cfg_exp = AOBAConfig(**{**cfg_ossp.__dict__, "enable_crm_self_distill": False, "enable_rad_self_distill": False, "crm_sfc_tiles": 0, "planar_nx": 4, "planar_ny": 4})
    m_exp = init_aoba_model(cfg_exp, device="cpu")
    for _ in range(2):
        diag = step_aoba_model(m_exp)
        assert math.isfinite(diag.global_mean_olr_wm2)
        assert torch.allclose(m_exp.sfc.t_ocean_ml, torch.full_like(m_exp.sfc.t_ocean_ml, 300.0))


def test_sp_rm_preset_loads_cleanly() -> None:
    preset_path = Path(__file__).resolve().parents[1] / "config" / "presets" / "sp_rm_rce_32x32.toml"
    assert preset_path.exists()
    raw = load_aoba_toml(preset_path)
    cfg, _ = build_configs_from_dict(raw, apply_modules=False)
    assert cfg.domain_mode == "planar_hex"
    assert cfg.planar_nx == 32 and cfg.planar_ny == 32
    assert cfg.ocean_mode == "fixed_sst"
    assert cfg.insolation_mode == "rcemip_constant"
    assert cfg.enable_crm_self_distill is True
    assert cfg.crm_distill_stride == 64
    assert cfg.atmos_grid_mode == "ac"
    assert cfg.nz == 64
    assert cfg.z_top == 90000.0
    assert cfg.enable_rad_3d_tica is True
    assert cfg.o3_mode == "rcemip"
    assert cfg.co2_ppmv == 348.0
    assert cfg.enable_natural_aerosols is False
    assert cfg.enable_water_isotopes is False

    tc_path = Path(__file__).resolve().parents[1] / "config" / "presets" / "sp_rm_tc_world_32x32.toml"
    assert tc_path.exists()
    raw_tc = load_aoba_toml(tc_path)
    cfg_tc, _ = build_configs_from_dict(raw_tc, apply_modules=False)
    assert cfg_tc.domain_mode == "planar_hex"
    assert cfg_tc.planar_lat_deg == 20.0
    assert cfg_tc.atmos_grid_mode == "ac"
    assert cfg_tc.nz == 64
    assert cfg_tc.o3_mode == "rcemip"

    g8_path = Path(__file__).resolve().parents[1] / "config" / "presets" / "sp_rm_tc_world_g8_128x128.toml"
    assert g8_path.exists()
    raw_g8 = load_aoba_toml(g8_path)
    cfg_g8, _ = build_configs_from_dict(raw_g8, apply_modules=False)
    assert cfg_g8.domain_mode == "planar_hex"
    assert cfg_g8.glevel == 8
    assert cfg_g8.planar_nx == 128 and cfg_g8.planar_ny == 128
    assert cfg_g8.planar_lat_deg == 20.0
    assert cfg_g8.dt_host == 360.0
    assert cfg_g8.n_crm_dyn_substeps == 8
    assert cfg_g8.rad_stride == 10
    assert cfg_g8.crm_distill_stride == 512
    assert cfg_g8.atmos_grid_mode == "ac"
    assert cfg_g8.nz == 64
    assert cfg_g8.o3_mode == "rcemip"
