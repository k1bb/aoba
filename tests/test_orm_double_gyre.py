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


def test_bc_dynamic_biharmonic_apvm_parity_and_2dx_suppression() -> None:
    """Verify CPU/GPU parity of dynamic Smagorinsky+Leith biharmonic + free-slip coastal mask + APVM,
    and verify selective damping of 2dx rotational modes while preserving smooth eddies and energy neutrality."""
    import copy
    from aoba.ocean_bc_grid import _compute_apvm_pv_vert, _ensure_scvt_bgrid_vert_cache, _prepare_bgrid_static_cache
    from aoba.ocean_ogcm import step_ogcm_voronoi
    from aoba.scvt_dynamics import compute_scvt_vorticity

    raw = compose_mode_and_experiment("aoba_orm", "double_gyre")
    raw["grid"]["planar_nx"] = 24
    raw["grid"]["planar_ny"] = 24
    raw["grid"]["planar_dx"] = 3837130.97 / 24.0
    raw["forcing"]["ocean_nz"] = 4
    cfg, _ = build_configs_from_dict(raw, apply_modules=True)

    # 1. Exact energy neutrality of APVM-anticipated BC Lamb vector <u, C_bc(u)>_{w_skew} == 0
    mc = init_aoba_model(cfg, device=torch.device("cpu"))
    mesh_c, og_c = mc.mesh, mc.ogcm
    assert og_c is not None
    wet_ef = og_c.wet_e.to(torch.float32)
    wet_int_ef = (og_c.wet_e[:-1] & og_c.wet_e[1:]).to(torch.float32)
    h_e_safe = torch.clamp(og_c.h_e, min=1.0)
    cache = {"dz_int_e": 0.5 * (h_e_safe[:-1] + h_e_safe[1:])}
    bcs = _prepare_bgrid_static_cache(mesh_c, og_c, cache, wet_ef, wet_int_ef, h_e_safe, torch.zeros_like(wet_ef), 2.5e-3)
    vc = _ensure_scvt_bgrid_vert_cache(mesh_c)
    torch.manual_seed(7)
    u_rand = torch.randn_like(og_c.u_edge) * wet_ef
    u_v_rand = torch.randn((3, int(u_rand.shape[0]), mesh_c.n_verts), dtype=torch.float32)
    zeta_vc = compute_scvt_vorticity(mesh_c, u_rand) * bcs["wet_vf_int"]
    q_v = (zeta_vc + bcs["f_vert"].unsqueeze(0)) * bcs["wet_vf_int"]
    om_ap = _compute_apvm_pv_vert(q_v, u_v_rand, bcs["wet_vf_int"], vc, 450.0).unsqueeze(0)
    eov = mesh_c.edges_on_vert
    v0, v1 = mesh_c.verts_on_edge[:, 0], mesh_c.verts_on_edge[:, 1]
    r_v = vc["r_vert"].unsqueeze(1)
    fw = (bcs["w_e_skew"] * u_rand)[:, eov]
    f_v = (vc["n_xyz_e"][:, eov].unsqueeze(1) * fw.unsqueeze(0)).sum(dim=-1)
    lamb_c = -(om_ap * bcs["inv_skew_v"].unsqueeze(0)) * torch.linalg.cross(r_v.expand(f_v.shape), f_v, dim=0)
    is_int = (bcs["n_wet"] > 2.5).unsqueeze(0)
    lamb_int = torch.where(is_int, lamb_c, torch.zeros_like(lamb_c))
    cor_e = (bcs["alpha_cor_e"].unsqueeze(0) * (lamb_int[:, :, v0] + lamb_int[:, :, v1]) * vc["n_xyz_e"].unsqueeze(1)).sum(dim=0) * wet_ef
    dc_mean = max(float(mesh_c.dc_edge.mean().item()), 1.0)
    w_0 = 0.25 * h_e_safe * ((mesh_c.dc_edge / dc_mean) * (mesh_c.dv_edge / dc_mean)).unsqueeze(0) * wet_ef
    work = float((w_0 * u_rand * cor_e).sum().item())
    norm = float((w_0 * u_rand.abs() * cor_e.abs()).sum().item())
    assert norm > 0.0 and abs(work) / norm < 1.0e-5, f"APVM BC Coriolis non-skew: {abs(work)/norm:.3e}"

    # 2. Selective damping: high-wavenumber 2dx rotational mode decays far faster than smooth 8dx vortex
    # Use a 40x40 closed basin at dx=15 km (W=600 km, hundreds of wet interior cells)
    raw_s = copy.deepcopy(raw)
    raw_s["grid"]["planar_nx"] = 40
    raw_s["grid"]["planar_ny"] = 40
    raw_s["grid"]["planar_dx"] = 15000.0
    raw_s["grid"]["dt_host"] = 900.0
    cfg_s, _ = build_configs_from_dict(raw_s, apply_modules=True)
    m_s = init_aoba_model(cfg_s, device=torch.device("cpu"))
    assert m_s.ogcm is not None
    we = m_s.ogcm.wet_e.to(torch.float32)
    wc = m_s.ogcm.wet_c.to(torch.float32)
    vc_s = _ensure_scvt_bgrid_vert_cache(m_s.mesh)
    px, py = m_s.mesh.planar_x_m, m_s.mesh.planar_y_m
    cov = vc_s["cells_on_vert"]
    vx, vy = px[cov].mean(dim=-1), py[cov].mean(dim=-1)
    L = 120.0e3  # 8 * dx smooth vortex
    psi_sm = torch.exp(-(vx * vx + vy * vy) / (2.0 * L * L))
    inv_dv = 1.0 / torch.clamp(m_s.mesh.dv_edge, min=100.0)
    u_sm = (-(psi_sm[m_s.mesh.verts_on_edge[:, 1]] - psi_sm[m_s.mesh.verts_on_edge[:, 0]]) * inv_dv).unsqueeze(0).expand_as(we) * we
    u_sm = u_sm * (0.8 / max(float(u_sm.abs().max().item()), 1.0e-6))
    torch.manual_seed(11)
    psi_hi = torch.randn(m_s.mesh.n_verts, dtype=torch.float32)
    u_hi = (-(psi_hi[m_s.mesh.verts_on_edge[:, 1]] - psi_hi[m_s.mesh.verts_on_edge[:, 0]]) * inv_dv).unsqueeze(0).expand_as(we) * we
    u_hi = u_hi * (0.8 / max(float(u_hi.abs().max().item()), 1.0e-6))

    from aoba.ocean_bc_grid import ensure_ogcm_grid_state
    from aoba.ocean_ogcm import C_LEITH_BIHARM_OGCM, C_SMAG_BIHARM_OGCM, NU4_MAX_CFL_OGCM
    from aoba.scvt_dynamics import compute_scvt_divergence

    c0_s, c1_s = m_s.mesh.cells_on_edge[:, 0], m_s.mesh.cells_on_edge[:, 1]
    v0_s, v1_s = m_s.mesh.verts_on_edge[:, 0], m_s.mesh.verts_on_edge[:, 1]
    dc_min_s = float(m_s.mesh.dc_edge.min().item())
    dc2_s = dc_min_s * dc_min_s
    wv_int_s = (we[:, m_s.mesh.edges_on_vert].sum(dim=-1) > 2.5).to(torch.float32)

    def _visc_damping_rate(u_in: torch.Tensor) -> float:
        d = compute_scvt_divergence(m_s.mesh, u_in) * wc
        z = compute_scvt_vorticity(m_s.mesh, u_in) * wv_int_s
        gd = (d[:, c1_s] - d[:, c0_s]) / m_s.mesh.dc_edge
        cz = (z[:, v1_s] - z[:, v0_s]) * inv_dv
        l2 = dc2_s * (gd - cz) * we
        s_vd = torch.sqrt(torch.clamp(0.5 * (z[:, v0_s] ** 2 + z[:, v1_s] ** 2 + d[:, c0_s] ** 2 + d[:, c1_s] ** 2), min=0.0))
        s_leith = m_s.mesh.dc_edge.unsqueeze(0) * torch.sqrt(torch.clamp(cz ** 2 + gd ** 2, min=0.0))
        nu4 = torch.clamp(C_SMAG_BIHARM_OGCM * s_vd + C_LEITH_BIHARM_OGCM * s_leith, min=0.0, max=NU4_MAX_CFL_OGCM / 900.0)
        l2n = nu4 * l2
        d4 = compute_scvt_divergence(m_s.mesh, l2n) * wc
        z4 = compute_scvt_vorticity(m_s.mesh, l2n) * wv_int_s
        l4 = dc2_s * ((d4[:, c1_s] - d4[:, c0_s]) / m_s.mesh.dc_edge - (z4[:, v1_s] - z4[:, v0_s]) * inv_dv) * we
        ke0 = float((u_in * u_in * we).sum().item())
        dke = float((u_in * (-l4) * we).sum().item())
        assert dke < 0.0, "Self-adjoint dynamic biharmonic must be strictly dissipative"
        return -dke / max(ke0, 1.0e-12)

    rate_hi = _visc_damping_rate(u_hi)
    rate_lo = _visc_damping_rate(u_sm)
    assert rate_hi / max(rate_lo, 1.0e-12) > 50.0, f"Weak scale selectivity: hi={rate_hi:.3e}, lo={rate_lo:.3e}"
    assert rate_hi * 900.0 > 0.25 and rate_hi * 900.0 < 1.0, f"2dx 1-step rate out of monotone range: {rate_hi*900:.3f}"

    # 3. CPU vs GPU (MPS/CUDA) parity of 3 steps with dynamic biharmonic + free-slip + APVM active
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
        m_c = init_aoba_model(cfg_s, device=torch.device("cpu"))
        m_g = init_aoba_model(cfg_s, device=dev)
        assert m_c.ogcm is not None and m_g.ogcm is not None
        m_c.ogcm.u_edge.copy_(u_sm)
        m_g.ogcm.u_edge.copy_(u_sm.to(dev))
        ensure_ogcm_grid_state(m_c.mesh, m_c.ogcm, "bc", force_project=True)
        ensure_ogcm_grid_state(m_g.mesh, m_g.ogcm, "bc", force_project=True)
        z0 = torch.zeros(m_s.mesh.n_cells, dtype=torch.float32)
        z0g = z0.to(dev)
        for _ in range(3):
            step_ogcm_voronoi(m_c.ogcm, m_c.sfc, m_c.mesh, z0, z0, z0, z0, z0, z0, z0, dt=900.0, enable_seaice_drift=False, step_bgc=False)
            step_ogcm_voronoi(m_g.ogcm, m_g.sfc, m_g.mesh, z0g, z0g, z0g, z0g, z0g, z0g, z0g, dt=900.0, enable_seaice_drift=False, step_bgc=False)
        du_e = float((m_g.ogcm.u_edge.cpu() - m_c.ogcm.u_edge).abs().max().item())
        du_v = float((m_g.ogcm.u_vert_xyz.cpu() - m_c.ogcm.u_vert_xyz).abs().max().item())
        assert du_e < 1.0e-4, f"CPU/GPU u_edge parity drift: {du_e:.3e}"
        assert du_v < 1.0e-4, f"CPU/GPU u_vert parity drift: {du_v:.3e}"
