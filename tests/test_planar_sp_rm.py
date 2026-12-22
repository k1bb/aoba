#!/usr/bin/env python3
"""Unit and integration tests for doubly-periodic planar hexagonal Voronoi AOBA-ARM."""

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

    # 2. Explicit AOBA-ARM mode (no OSSP distillation)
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


def test_ac_2dx_deconv_hyper6_and_monotone_qn_filter() -> None:
    """Verify full C-grid PGF retention, 6th-order A-grid jetlet damping, and monotone q_n hyper6 de-zigzag."""
    from aoba.scvt_ac_grid import (
        C6_U_AGRID,
        _compute_agrid_biharmonic_xyz,
        cell_winds_to_xyz,
        project_xyz_to_edges,
        reconstruct_xyz_from_edges,
    )
    from aoba.scvt_dynamics import GlobalAtmosState, apply_scvt_monotone_qn_hyper6

    mesh = build_planar_diamond_scvt_mesh(nx=16, ny=16, glevel=6, surface_mode="ocean", device="cpu", dtype=torch.float64)
    c0, c1 = mesh.cells_on_edge[:, 0], mesh.cells_on_edge[:, 1]
    dc = mesh.dc_edge
    dx2 = float(dc.min().item()) ** 2
    jj = torch.arange(16).view(16, 1).expand(16, 16).reshape(-1)
    alt_j = ((-1.0) ** jj).to(torch.float64)

    # 1. Full 100% C-grid PGF on (-1)^j pressure mode + contractive 4th-order deconvolved P_sharp(F)
    pgf = -(alt_j[c1] - alt_j[c0]) / dc
    assert float(reconstruct_xyz_from_edges(mesh, pgf.unsqueeze(0)).norm().item()) < 1.0e-12
    # Smooth geostrophic cosine wave (8*dy): P_sharp residual is 4th-order small (< 2.5%)
    dy_row = 0.5 * math.sqrt(3.0) * float(mesh.planar_dx_m)
    p_smooth = torch.cos((2.0 * math.pi * 2.0 / (16.0 * dy_row)) * mesh.planar_y_m)
    pgf_sm = -(p_smooth[c1] - p_smooth[c0]) / dc
    fc0 = project_xyz_to_edges(mesh, reconstruct_xyz_from_edges(mesh, pgf_sm.unsqueeze(0)))
    fc_sharp = 2.0 * fc0 - project_xyz_to_edges(mesh, reconstruct_xyz_from_edges(mesh, fc0))
    res_raw = float((fc0 - pgf_sm.unsqueeze(0)).norm() / pgf_sm.norm())
    res_sharp = float((fc_sharp - pgf_sm.unsqueeze(0)).norm() / pgf_sm.norm())
    assert res_sharp < 0.25 * res_raw and res_sharp < 0.03

    # 2. 6th-order tangent hyperviscosity strongly damps (-1)^j e_x jetlet while sparing smooth 8*dy wave
    ua_jet = cell_winds_to_xyz(mesh, alt_j.unsqueeze(0), torch.zeros_like(alt_j).unsqueeze(0))
    u_sm = p_smooth.unsqueeze(0)
    ua_sm = cell_winds_to_xyz(mesh, u_sm, torch.zeros_like(u_sm))
    d_jet = _compute_agrid_biharmonic_xyz(mesh, ua_jet, dx2, c4_u=0.0, c6_u=C6_U_AGRID)
    d_sm = _compute_agrid_biharmonic_xyz(mesh, ua_sm, dx2, c4_u=0.0, c6_u=C6_U_AGRID)
    rate_jet = float(-(d_jet * ua_jet).sum() / (ua_jet * ua_jet).sum())
    rate_sm = float(-(d_sm * ua_sm).sum() / (ua_sm * ua_sm).sum())
    assert 0.09 < rate_jet < 0.14, f"Unexpected 2dx jetlet damping rate: {rate_jet}"
    # Discrete hexagonal Laplacian: sin^2(pi/8) = 0.1464 -> exact (1/0.1464)^3 = 318x selectivity
    assert rate_sm < 1.0e-3 and rate_jet / max(rate_sm, 1.0e-12) > 300.0

    # 3. Monotone curvature-gated 6th-order q_n filter: damps zigzag, conserves mass, zero flux on smooth ramp
    def _dummy_state(qn_2d: torch.Tensor, m_mesh) -> GlobalAtmosState:
        ones = torch.ones_like(qn_2d)
        return GlobalAtmosState(
            rho_d=ones, u_edge=torch.zeros((qn_2d.shape[0], m_mesh.n_edges), dtype=qn_2d.dtype, device=qn_2d.device),
            w=torch.zeros((qn_2d.shape[0] + 1, m_mesh.n_cells), dtype=qn_2d.dtype, device=qn_2d.device),
            theta_m=torch.full_like(qn_2d, 300.0), q_n=qn_2d.clone(), q_p=torch.zeros_like(qn_2d),
            q_c=torch.zeros_like(qn_2d), q_i=torch.zeros_like(qn_2d), q_v=qn_2d.clone(),
            z_w=torch.zeros((qn_2d.shape[0] + 1, m_mesh.n_cells), dtype=qn_2d.dtype, device=qn_2d.device),
            z_c=torch.zeros_like(qn_2d), dz_c=torch.full_like(qn_2d, 500.0),
        )

    q_zig = (0.01 + 0.005 * alt_j).unsqueeze(0)
    st_z = _dummy_state(q_zig, mesh)
    mass0 = float((st_z.q_n * st_z.rho_d * st_z.dz_c * mesh.area_cell.unsqueeze(0)).sum().item())
    amp0 = float((st_z.q_n - st_z.q_n.mean()).abs().max().item())
    apply_scvt_monotone_qn_hyper6(st_z, mesh, dt=360.0, c6_q_nd=0.00075, in_place=True)
    mass1 = float((st_z.q_n * st_z.rho_d * st_z.dz_c * mesh.area_cell.unsqueeze(0)).sum().item())
    amp1 = float((st_z.q_n - st_z.q_n.mean()).abs().max().item())
    assert abs(mass1 - mass0) / mass0 < 1.0e-12
    # On (-1)^j, 4 of 6 hex edges cross rows -> 7.11% decay per step (100% monotone & mass-conserving)
    assert amp1 < 0.94 * amp0 and float(st_z.q_n.min().item()) >= 0.005

    # Exact zero flux on monotone periodic/linear profile (single-signed curvature regions stay untouched)
    # Build interior-free linear ramp test using a 2-cell non-zigzag constant state -> zero change
    q_const = torch.full((1, mesh.n_cells), 0.012, dtype=torch.float64)
    st_c = _dummy_state(q_const, mesh)
    apply_scvt_monotone_qn_hyper6(st_c, mesh, dt=360.0, c6_q_nd=0.00075, in_place=True)
    assert torch.equal(st_c.q_n, q_const)

    # 4. CPU vs MPS/CUDA parity for q_n monotone hyper6 & 6th-order A-grid hyperviscosity
    dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "")
    if dev:
        mesh_c32 = mesh.to("cpu", dtype=torch.float32)
        mesh_g32 = mesh.to(dev, dtype=torch.float32)
        q_c32 = (0.01 + 0.005 * alt_j.float() + 0.002 * p_smooth.float()).unsqueeze(0).contiguous()
        st_cpu = _dummy_state(q_c32, mesh_c32)
        st_gpu = _dummy_state(q_c32.to(dev), mesh_g32)
        apply_scvt_monotone_qn_hyper6(st_cpu, mesh_c32, dt=360.0, c6_q_nd=0.00075, in_place=True)
        apply_scvt_monotone_qn_hyper6(st_gpu, mesh_g32, dt=360.0, c6_q_nd=0.00075, in_place=True)
        assert float((st_gpu.q_n.cpu() - st_cpu.q_n).abs().max().item()) < 1.0e-6

        ua_c32 = ua_jet.float().contiguous()
        d_cpu = _compute_agrid_biharmonic_xyz(mesh_c32, ua_c32, dx2, c4_u=0.0, c6_u=C6_U_AGRID)
        d_gpu = _compute_agrid_biharmonic_xyz(mesh_g32, ua_c32.to(dev), dx2, c4_u=0.0, c6_u=C6_U_AGRID)
        assert float((d_gpu.cpu() - d_cpu).abs().max().item()) < 1.0e-5

        # 5. Asymmetric sponge-lid weight w_lid and CPU-vs-GPU parity for Eq. (8.7a) step_scvt_ac_rk3_hevi
        from aoba.kernels import get_fp16_fast_dynamics_default, set_fp16_fast_dynamics_default
        from aoba.scvt_ac_grid import _compute_sponge_lid_weight, step_scvt_ac_rk3_hevi
        from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere
        from aoba.vertical_grid import build_vertical_grid

        vgrid_c = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, z_sponge_base=78000.0, tau_sponge_min=3600.0, device="cpu", dtype=torch.float32)
        vgrid_g = build_vertical_grid(nz=64, z_top=90000.0, dz_min=60.0, z_sponge_base=78000.0, tau_sponge_min=3600.0, device=dev, dtype=torch.float32)
        wl_c = _compute_sponge_lid_weight(vgrid_c, torch.float32, torch.device("cpu"))
        assert float(wl_c[vgrid_c.zeta_c < 0.70 * 90000.0].abs().max().item()) == 0.0
        assert float(wl_c[vgrid_c.zeta_c > 0.75 * 90000.0].max().item()) > 0.50

        vgrid_lo = build_vertical_grid(nz=16, z_top=28000.0, dz_min=300.0, z_sponge_base=21000.0, tau_sponge_min=600.0, device="cpu", dtype=torch.float32)
        wl_lo = _compute_sponge_lid_weight(vgrid_lo, torch.float32, torch.device("cpu"))
        assert float(wl_lo[vgrid_lo.zeta_w[1:] <= 21000.0].abs().max().item()) == 0.0
        assert float(wl_lo.abs().max().item()) < 0.02

        mesh_p_c = build_planar_diamond_scvt_mesh(nx=16, ny=16, glevel=8, surface_mode="ocean", device="cpu", dtype=torch.float32)
        mesh_p_g = mesh_p_c.to(dev, dtype=torch.float32)
        st_ac_c = init_global_hydrostatic_atmosphere(mesh_p_c, vgrid_c)
        st_ac_c.grid_mode = "ac"
        jj_l = torch.arange(16).view(16, 1).expand(16, 16).reshape(-1).float()
        st_ac_c.theta_m = st_ac_c.theta_m + 0.5 * torch.sin(2.0 * math.pi * jj_l / 16.0).unsqueeze(0)
        st_ac_c.u_xyz = cell_winds_to_xyz(mesh_p_c, torch.full_like(st_ac_c.rho_d, 12.0), torch.full_like(st_ac_c.rho_d, -3.0))
        st_ac_c.u_edge = project_xyz_to_edges(mesh_p_c, st_ac_c.u_xyz)
        st_ac_g = GlobalAtmosState(
            rho_d=st_ac_c.rho_d.to(dev), u_edge=st_ac_c.u_edge.to(dev), w=st_ac_c.w.to(dev),
            theta_m=st_ac_c.theta_m.to(dev), q_n=st_ac_c.q_n.to(dev), q_p=st_ac_c.q_p.to(dev),
            q_c=st_ac_c.q_c.to(dev), q_i=st_ac_c.q_i.to(dev), q_v=st_ac_c.q_v.to(dev),
            z_w=st_ac_c.z_w.to(dev), z_c=st_ac_c.z_c.to(dev), dz_c=st_ac_c.dz_c.to(dev),
            grid_mode="ac", u_xyz=st_ac_c.u_xyz.to(dev),
        )
        prev_fp16 = get_fp16_fast_dynamics_default()
        try:
            set_fp16_fast_dynamics_default(False)
            step_scvt_ac_rk3_hevi(st_ac_c, mesh_p_c, vgrid_c, dt_dyn=180.0)
            step_scvt_ac_rk3_hevi(st_ac_g, mesh_p_g, vgrid_g, dt_dyn=180.0)
        finally:
            set_fp16_fast_dynamics_default(prev_fp16)
        assert float((st_ac_g.u_edge.cpu() - st_ac_c.u_edge).abs().max().item()) < 2.0e-3
        assert float((st_ac_g.u_xyz.cpu() - st_ac_c.u_xyz).abs().max().item()) < 2.0e-3
        assert float((st_ac_g.w.cpu() - st_ac_c.w).abs().max().item()) < 2.0e-3
        assert float((st_ac_g.theta_m.cpu() - st_ac_c.theta_m).abs().max().item() / st_ac_c.theta_m.abs().max().item()) < 1.0e-5
        assert float((st_ac_g.rho_d.cpu() - st_ac_c.rho_d).abs().max().item() / st_ac_c.rho_d.abs().max().item()) < 1.0e-5
        assert torch.isfinite(st_ac_g.theta_m).all() and torch.isfinite(st_ac_g.u_edge).all()
