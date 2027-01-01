"""Tests for selectable atmospheric host grid modes: C-grid ('c'), A-grid ('a'), and Helmholtz-coupled A-C grid ('ac')."""

from __future__ import annotations

import copy
import math

import pytest
import torch

from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.params import build_configs_from_dict, default_config_dict, dump_aoba_toml
from aoba.scvt_ac_grid import (
    VALID_ATMOS_GRID_MODES,
    cell_winds_to_xyz,
    couple_ac_helmholtz,
    get_atmos_cell_winds,
    normalize_atmos_grid_mode,
    project_tangent_xyz,
    project_xyz_to_edges,
    reconstruct_xyz_from_edges,
    xyz_to_cell_winds,
)
from aoba.scvt_dynamics import (
    compute_held_suarez_forcing,
    compute_scvt_divergence,
    compute_scvt_vorticity,
    init_global_hydrostatic_atmosphere,
    step_scvt_rk3_hevi,
)
from aoba.scvt_mesh import build_scvt_mesh, project_cell_vectors_to_edges
from aoba.vertical_grid import build_vertical_grid


def test_mode_normalization_and_toml_roundtrip() -> None:
    assert VALID_ATMOS_GRID_MODES == ("c", "a", "ac")
    assert normalize_atmos_grid_mode("c") == "c"
    assert normalize_atmos_grid_mode("c_grid") == "c"
    assert normalize_atmos_grid_mode("A") == "a"
    assert normalize_atmos_grid_mode("agrid") == "a"
    assert normalize_atmos_grid_mode("ac") == "ac"
    assert normalize_atmos_grid_mode("a-c") == "ac"
    assert normalize_atmos_grid_mode("a+c") == "ac"
    assert normalize_atmos_grid_mode("ac_grid") == "ac"
    assert normalize_atmos_grid_mode("ac_sm") == "ac"
    with pytest.raises(ValueError):
        normalize_atmos_grid_mode("b_grid")

    d = default_config_dict()
    assert d["grid"]["atmos_grid_mode"] == "ac"
    d["grid"]["atmos_grid_mode"] = "c"
    cfg_c, _ = build_configs_from_dict(d, apply_modules=False)
    assert cfg_c.atmos_grid_mode == "c"
    assert 'atmos_grid_mode = "c"' in dump_aoba_toml(d)
    d["grid"]["atmos_grid_mode"] = "ac"
    cfg, _ = build_configs_from_dict(d, apply_modules=False)
    assert cfg.atmos_grid_mode == "ac"
    toml_str = dump_aoba_toml(d)
    assert 'atmos_grid_mode = "ac"' in toml_str


def test_tangent_xyz_basis_and_metric_exact_solid_body_reconstruction() -> None:
    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float64)
    nz = 4
    nc = mesh.n_cells
    lat = mesh.lat_cell.unsqueeze(0).expand(nz, nc)
    lon = mesh.lon_cell.unsqueeze(0).expand(nz, nc)
    u_in = 15.0 * torch.cos(lat) + 3.0 * torch.sin(2.0 * lon) * torch.cos(lat)
    v_in = -4.0 * torch.cos(lon) * torch.cos(lat)

    u_xyz = cell_winds_to_xyz(mesh, u_in, v_in)
    assert u_xyz.shape == (3, nz, nc)

    r = mesh.xyz_cell.T.unsqueeze(1)
    radial_dot = (u_xyz * r).sum(dim=0).abs().max().item()
    assert radial_dot < 1.0e-13

    u_rec, v_rec = xyz_to_cell_winds(mesh, u_xyz)
    assert torch.allclose(u_rec, u_in, atol=1.0e-12, rtol=1.0e-12)
    assert torch.allclose(v_rec, v_in, atol=1.0e-12, rtol=1.0e-12)

    # Metric-exact 2x2 M_i^{-1} least-squares reconstruction reproduces any tilted 3D solid-body
    # rotation `u(r) = Omega x r` to machine precision across all 12 pentagons and all hexagons!
    rx, ry, rz = mesh.xyz_cell[:, 0], mesh.xyz_cell[:, 1], mesh.xyz_cell[:, 2]
    ox, oy, oz = 3.5, -7.2, 18.0
    u_xyz_sb = torch.stack([oy * rz - oz * ry, oz * rx - ox * rz, ox * ry - oy * rx], dim=0).unsqueeze(1)
    u_e_sb = project_xyz_to_edges(mesh, u_xyz_sb)
    u_xyz_from_e = reconstruct_xyz_from_edges(mesh, u_e_sb)
    rel_err = (u_xyz_from_e - u_xyz_sb).norm() / u_xyz_sb.norm()
    assert float(rel_err.item()) < 1.0e-13


def test_helmholtz_ac_coupling_hodge_orthogonality_and_trisk_independence() -> None:
    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float64)
    nz = 3
    nc = mesh.n_cells
    ne = mesh.n_edges
    gen = torch.Generator(device="cpu")
    gen.manual_seed(42)

    u_c_raw = torch.randn((nz, ne), generator=gen, dtype=torch.float64) * 5.0
    u_a_raw = project_tangent_xyz(
        mesh, torch.randn((3, nz, nc), generator=gen, dtype=torch.float64) * 8.0
    )

    div_c_before = compute_scvt_divergence(mesh, u_c_raw)
    vort_a_before = compute_scvt_vorticity(mesh, project_xyz_to_edges(mesh, u_a_raw))
    vort_c_before = compute_scvt_vorticity(mesh, u_c_raw)

    u_c_out, u_a_out, ac_rms = couple_ac_helmholtz(
        mesh,
        u_c_raw,
        u_a_raw,
        gamma_rot_a_to_c=0.04,
        gamma_div_c_to_a=0.12,
    )

    # Discrete Hodge identity: div_scvt(curl_dual(psi_v)) == 0 identically around every pentagon & hexagon
    div_c_after = compute_scvt_divergence(mesh, u_c_out)
    assert float((div_c_after - div_c_before).abs().max().item()) < 1.0e-12

    # Monotone non-oscillatory vorticity convergence
    vort_c_after = compute_scvt_vorticity(mesh, u_c_out)
    err_before = (vort_c_before - vort_a_before).norm().item()
    err_after = (vort_c_after - vort_a_before).norm().item()
    assert err_after < err_before
    dot_d = ((vort_c_before - vort_a_before) * (vort_c_after - vort_a_before) * mesh.area_vert.unsqueeze(0)).sum().item()
    assert dot_d > 0.0
    assert float(ac_rms.item()) > 0.0

    # Verify complete TRiSK elimination: corrupting `mesh.trisk_weights` has bit-for-bit ZERO effect on `'ac'`!
    vgrid = build_vertical_grid(nz=4, z_top=20000.0, dz_min=500.0, device="cpu", dtype=torch.float64)
    st1 = init_global_hydrostatic_atmosphere(mesh, vgrid, moist=False, baroclinic_pert=True, grid_mode="ac")
    st2 = copy.deepcopy(st1)
    mesh_poisoned = copy.copy(mesh)
    mesh_poisoned.trisk_weights = torch.full_like(mesh.trisk_weights, 1.0e12)
    step_scvt_rk3_hevi(st1, mesh, vgrid, 300.0, grid_mode="ac")
    step_scvt_rk3_hevi(st2, mesh_poisoned, vgrid, 300.0, grid_mode="ac")
    assert torch.equal(st1.u_edge, st2.u_edge)
    assert torch.equal(st1.u_xyz, st2.u_xyz)


@pytest.mark.parametrize("mode", ["c", "a", "ac"])
def test_rk3_hevi_mass_conservation_and_held_suarez_all_modes(mode: str) -> None:
    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float64)
    vgrid = build_vertical_grid(nz=8, z_top=24000.0, dz_min=400.0, device="cpu", dtype=torch.float64)
    state = init_global_hydrostatic_atmosphere(
        mesh, vgrid, moist=False, baroclinic_pert=True, grid_mode=mode
    )

    mass0 = float((state.rho_d * state.dz_c * mesh.area_cell.unsqueeze(0)).sum().item())
    dt_dyn = 300.0
    for _ in range(4):
        if mode == "c":
            du_hs, dth_hs = compute_held_suarez_forcing(state, mesh, return_xyz=False)
            uh_f, om_f = step_scvt_rk3_hevi(
                state, mesh, vgrid, dt_dyn, du_phys_edge=du_hs, dtheta_m_phys=dth_hs
            )
        else:
            du_hs_xyz, dth_hs = compute_held_suarez_forcing(state, mesh, return_xyz=True)
            uh_f, om_f = step_scvt_rk3_hevi(
                state, mesh, vgrid, dt_dyn, dtheta_m_phys=dth_hs, du_phys_xyz=du_hs_xyz, grid_mode=mode
            )
        assert torch.isfinite(uh_f).all()
        assert torch.isfinite(om_f).all()

    mass1 = float((state.rho_d * state.dz_c * mesh.area_cell.unsqueeze(0)).sum().item())
    rel_mass_err = abs(mass1 - mass0) / mass0
    assert rel_mass_err < 1.0e-12
    u_c, v_c = get_atmos_cell_winds(mesh, state)
    assert torch.isfinite(u_c).all() and torch.isfinite(v_c).all()
    if mode in ("a", "ac"):
        assert state.u_xyz is not None and torch.isfinite(state.u_xyz).all()
    if mode == "ac":
        assert state.ac_diff_rms_t is not None and math.isfinite(float(state.ac_diff_rms_t.item()))


def test_agrid_rhie_chow_damps_checkerboard_pressure_mode() -> None:
    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float64)
    vgrid = build_vertical_grid(nz=6, z_top=20000.0, dz_min=500.0, device="cpu", dtype=torch.float64)
    state = init_global_hydrostatic_atmosphere(
        mesh, vgrid, moist=False, baroclinic_pert=False, grid_mode="a"
    )
    checker = torch.sin(13.0 * mesh.lon_cell) * torch.cos(11.0 * mesh.lat_cell)
    state.theta_m = state.theta_m + 1.5 * checker.unsqueeze(0)

    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    rough0 = float((state.theta_m[:, c1] - state.theta_m[:, c0]).pow(2).mean().item())

    uh_f, _ = step_scvt_rk3_hevi(state, mesh, vgrid, dt_dyn=120.0, grid_mode="a")
    assert float(uh_f.abs().max().item()) > 1.0e-3
    for _ in range(5):
        step_scvt_rk3_hevi(state, mesh, vgrid, dt_dyn=120.0, grid_mode="a")
    rough1 = float((state.theta_m[:, c1] - state.theta_m[:, c0]).pow(2).mean().item())
    assert rough1 < rough0


def test_cgrid_bit_exact_backward_compatibility() -> None:
    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float64)
    vgrid = build_vertical_grid(nz=6, z_top=20000.0, dz_min=500.0, device="cpu", dtype=torch.float64)
    st_default = init_global_hydrostatic_atmosphere(mesh, vgrid, moist=True, baroclinic_pert=True, grid_mode="c")
    st_explicit_c = copy.deepcopy(st_default)
    st_explicit_c.grid_mode = "c"

    du_e = project_cell_vectors_to_edges(
        mesh,
        torch.ones_like(st_default.theta_m) * 1.0e-4,
        torch.zeros_like(st_default.theta_m),
    )
    uh0, om0 = step_scvt_rk3_hevi(st_default, mesh, vgrid, 180.0, du_phys_edge=du_e)
    uh1, om1 = step_scvt_rk3_hevi(st_explicit_c, mesh, vgrid, 180.0, du_phys_edge=du_e, grid_mode="c")
    assert torch.equal(st_default.rho_d, st_explicit_c.rho_d)
    assert torch.equal(st_default.u_edge, st_explicit_c.u_edge)
    assert torch.equal(st_default.w, st_explicit_c.w)
    assert torch.equal(st_default.theta_m, st_explicit_c.theta_m)
    assert torch.equal(uh0, uh1)
    assert torch.equal(om0, om1)


@pytest.mark.parametrize("mode", ["c", "a", "ac"])
@pytest.mark.parametrize("enable_sp", [False, True])
def test_coupled_aoba_step_all_modes(mode: str, enable_sp: bool) -> None:
    cfg = AOBAConfig(
        glevel=2,
        atmos_grid_mode=mode,
        nz=12,
        z_top=24000.0,
        dz_min=200.0,
        dt_host=600.0,
        n_host_dyn_substeps=2,
        enable_superparam=enable_sp,
        crm_nx=4 if enable_sp else 1,
        crm_ny=1,
        crm_sfc_tiles=0,
        n_crm_dyn_substeps=2 if enable_sp else 0,
        use_earth2014=False,
        ocean_mode="slab",
        ocean_glevel=0,
        rad_scheme="ckd",
        microphysics_scheme="two_moment",
        enable_crm_self_distill=False,
        enable_rad_self_distill=False,
    )
    model = init_aoba_model(cfg, device="cpu", dtype=torch.float32)
    assert model.atmos.grid_mode == mode
    diag = step_aoba_model(model)
    assert math.isfinite(diag.global_mean_t_sfc_k)
    assert math.isfinite(diag.global_mean_precip_mm_day)
    if mode in ("a", "ac"):
        assert model.atmos.u_xyz is not None and torch.isfinite(model.atmos.u_xyz).all()
    if mode == "ac":
        assert "_ac_diff_rms_ms" in model.rad_cache


def test_closed_form_ac_stage_u_xyz_exact_equivalence() -> None:
    from aoba.scvt_ac_grid import _closed_form_ac_stage_u_xyz, reconstruct_xyz_from_edges

    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float64)
    vgrid = build_vertical_grid(nz=6, z_top=36000.0, dz_min=300.0, device="cpu", dtype=torch.float64)
    nz = vgrid.nz
    nc = mesh.n_cells
    ne = mesh.n_edges
    gen = torch.Generator(device="cpu")
    gen.manual_seed(7)

    u0_xyz = project_tangent_xyz(mesh, torch.randn((3, nz, nc), generator=gen, dtype=torch.float64) * 12.0)
    tend_a = project_tangent_xyz(mesh, torch.randn((3, nz, nc), generator=gen, dtype=torch.float64) * 1.0e-3)
    dt_ac = 15.0
    n_ac = 5
    sponge_c = torch.linspace(0.0, 1.0 / 300.0, nz, dtype=torch.float64)

    u0_e = torch.randn((nz, ne), generator=gen, dtype=torch.float64) * 10.0
    tend_c_slow = torch.randn((nz, ne), generator=gen, dtype=torch.float64) * 1.0e-3
    inv_sp = (1.0 / (1.0 + dt_ac * sponge_c)).unsqueeze(1)

    u_e = u0_e.clone()
    u_xyz_loop = u0_xyz.clone()
    for _ in range(n_ac):
        pgf_e = torch.randn((nz, ne), generator=gen, dtype=torch.float64) * 2.0e-3
        u_e = (u_e + dt_ac * (tend_c_slow + pgf_e)) * inv_sp
        pgf_xyz = reconstruct_xyz_from_edges(mesh, pgf_e)
        u_xyz_loop = project_tangent_xyz(
            mesh, (u_xyz_loop + dt_ac * (tend_a + pgf_xyz)) * inv_sp.unsqueeze(0)
        )

    u_xyz_cf = _closed_form_ac_stage_u_xyz(
        mesh, u0_xyz, tend_a, u0_e, u_e, tend_c_slow, sponge_c, dt_ac, n_ac
    )
    assert float((u_xyz_cf - u_xyz_loop).abs().max().item()) < 1.0e-13
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        dev = "cuda" if torch.cuda.is_available() else "mps"
        mesh_g = mesh.to(dev, dtype=torch.float32)
        vgrid_g = build_vertical_grid(nz=6, z_top=36000.0, dz_min=300.0, device=dev, dtype=torch.float32)
        for gm in ("a", "ac"):
            st_g = init_global_hydrostatic_atmosphere(mesh_g, vgrid_g, moist=True, baroclinic_pert=True, grid_mode=gm)
            uh_g, om_g = step_scvt_rk3_hevi(st_g, mesh_g, vgrid_g, 120.0, grid_mode=gm)
            assert torch.isfinite(st_g.u_edge).all() and torch.isfinite(uh_g).all() and torch.isfinite(om_g).all()
            assert st_g.u_xyz is not None and torch.isfinite(st_g.u_xyz).all()


@pytest.mark.parametrize("mode", ["a", "ac"])
def test_high_top_mesosphere_smagorinsky_and_cpu64_mesh_helper(mode: str) -> None:
    """Verify A/AC stability with mesospheric molecular viscosity (z_top=75 km), Storm Smagorinsky,
    and two-step `_ensure_scvt_agrid_cpu64` conversion.
    """
    from aoba.scvt_ac_grid import _ensure_scvt_agrid_cpu64, apply_molecular_viscosity_u_xyz
    from aoba.scvt_dynamics import apply_scvt_storm_smagorinsky

    mesh_f32 = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float32)
    e_east64, e_north64, r64, n_xyz64, rw64 = _ensure_scvt_agrid_cpu64(mesh_f32)
    assert all(
        t.device.type == "cpu" and t.dtype == torch.float64
        for t in (e_east64, e_north64, r64, n_xyz64, rw64)
    )

    vgrid = build_vertical_grid(nz=16, z_top=75000.0, dz_min=250.0, device="cpu", dtype=torch.float32)
    state = init_global_hydrostatic_atmosphere(mesh_f32, vgrid, moist=True, baroclinic_pert=True, grid_mode=mode)
    assert state.u_xyz is not None
    state.u_xyz[:, -1, :] = state.u_xyz[:, -1, :] + 45.0 * e_east64.to(
        device=state.u_xyz.device, dtype=state.u_xyz.dtype
    )
    if mode == "a":
        state.u_edge.zero_()
    apply_scvt_storm_smagorinsky(state, mesh_f32, dt=300.0)
    assert torch.isfinite(state.u_xyz).all() and torch.isfinite(state.u_edge).all()

    t_diag = torch.full_like(state.theta_m, 240.0)
    u_mol = apply_molecular_viscosity_u_xyz(
        state.u_xyz, state.rho_d, state.z_c, state.dz_c, t_diag, 300.0, mesh_f32
    )
    state.u_xyz = u_mol
    assert torch.isfinite(state.u_xyz).all()

    uh_f, om_f = step_scvt_rk3_hevi(state, mesh_f32, vgrid, dt_dyn=300.0, grid_mode=mode)
    assert torch.isfinite(uh_f).all() and torch.isfinite(om_f).all()
    assert torch.isfinite(state.u_xyz).all() and torch.isfinite(state.theta_m).all()


def test_ac_grid_geostrophic_pgf_split_cpu_gpu_parity_and_baroclinic_growth() -> None:
    """Verify AC-grid CPU/GPU parity over non-flat terrain, resting hydrostatic balance,
    and baroclinic EKE preservation under Held-Suarez forcing.
    """
    mesh_cpu = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float32)
    lon = mesh_cpu.lon_cell
    lat = mesh_cpu.lat_cell
    vgrid_cpu = build_vertical_grid(nz=10, z_top=32000.0, dz_min=400.0, device="cpu", dtype=torch.float32)

    # 1. Exact flat resting hydrostatic balance (< 1e-5) + steep-terrain resting parity vs 'c'
    st_flat = init_global_hydrostatic_atmosphere(
        mesh_cpu, vgrid_cpu, dt_pole=0.0, moist=False, baroclinic_pert=False, grid_mode="ac"
    )
    for _ in range(2):
        step_scvt_rk3_hevi(st_flat, mesh_cpu, vgrid_cpu, dt_dyn=300.0, grid_mode="ac")
    assert float(st_flat.u_edge.abs().max().item()) < 1.0e-5

    z_mtn = 1500.0 * torch.exp(-((lat - 0.35) ** 2) / 0.12) * torch.cos(2.0 * lon).clamp(min=0.0)
    mesh_cpu.z_topo = z_mtn.clone()
    mesh_cpu.z_topo_smooth = z_mtn.clone()
    st_rest_c = init_global_hydrostatic_atmosphere(
        mesh_cpu, vgrid_cpu, dt_pole=0.0, moist=False, baroclinic_pert=False, grid_mode="c"
    )
    st_rest = init_global_hydrostatic_atmosphere(
        mesh_cpu, vgrid_cpu, dt_pole=0.0, moist=False, baroclinic_pert=False, grid_mode="ac"
    )
    for _ in range(2):
        step_scvt_rk3_hevi(st_rest_c, mesh_cpu, vgrid_cpu, dt_dyn=300.0, grid_mode="c")
        step_scvt_rk3_hevi(st_rest, mesh_cpu, vgrid_cpu, dt_dyn=300.0, grid_mode="ac")
    c_max = float(st_rest_c.u_edge.abs().max().item())
    ac_max = float(st_rest.u_edge.abs().max().item())
    assert ac_max <= c_max + 0.05 and ac_max < 0.25

    # 2. CPU vs MPS/CUDA parity of 1-step 'ac' & 'a' over non-flat terrain
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        dev = "cuda" if torch.cuda.is_available() else "mps"
        mesh_gpu = mesh_cpu.to(dev, dtype=torch.float32)
        vgrid_gpu = build_vertical_grid(nz=10, z_top=32000.0, dz_min=400.0, device=dev, dtype=torch.float32)
        for gm in ("a", "ac"):
            st_c = init_global_hydrostatic_atmosphere(
                mesh_cpu, vgrid_cpu, moist=True, baroclinic_pert=True, grid_mode=gm
            )
            st_g = copy.deepcopy(st_c)
            st_g.rho_d = st_c.rho_d.to(dev)
            st_g.u_edge = st_c.u_edge.to(dev)
            st_g.w = st_c.w.to(dev)
            st_g.theta_m = st_c.theta_m.to(dev)
            st_g.q_n = st_c.q_n.to(dev)
            st_g.q_p = st_c.q_p.to(dev)
            st_g.z_w = st_c.z_w.to(dev)
            st_g.z_c = st_c.z_c.to(dev)
            st_g.dz_c = st_c.dz_c.to(dev)
            assert st_c.u_xyz is not None
            st_g.u_xyz = st_c.u_xyz.to(dev)

            uh_c, om_c = step_scvt_rk3_hevi(st_c, mesh_cpu, vgrid_cpu, dt_dyn=240.0, grid_mode=gm)
            uh_g, om_g = step_scvt_rk3_hevi(st_g, mesh_gpu, vgrid_gpu, dt_dyn=240.0, grid_mode=gm)
            assert float((st_g.u_edge.cpu() - st_c.u_edge).abs().max().item()) < 1.0e-4
            assert st_g.u_xyz is not None and st_c.u_xyz is not None
            assert float((st_g.u_xyz.cpu() - st_c.u_xyz).abs().max().item()) < 1.0e-4
            c0_e = mesh_cpu.cells_on_edge[:, 0]
            c1_e = mesh_cpu.cells_on_edge[:, 1]
            m_cell_c = st_c.rho_d * st_c.dz_c
            m_edge_c = 0.5 * (m_cell_c[:, c0_e] + m_cell_c[:, c1_e])
            assert float(((uh_g.cpu() - uh_c).abs() / m_edge_c.clamp(min=1.0)).max().item()) < 1.0e-4
            assert float((uh_g.cpu() - uh_c).abs().max().item()) < 5.0e-5 * float(uh_c.abs().max().item())
            assert float((om_g.cpu() - om_c).abs().max().item()) < 1.0e-3

    # 3. Held-Suarez baroclinic wave & EKE preservation in 'ac' vs 'c' (prevents geostrophic collapse)
    run_dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu")
    mesh_hs = build_scvt_mesh(glevel=3, use_earth2014=False, device=run_dev, dtype=torch.float32)
    vgrid_hs = build_vertical_grid(nz=12, z_top=40000.0, dz_min=400.0, device=run_dev, dtype=torch.float32)
    lat_deg = torch.rad2deg(mesh_hs.lat_cell)
    sh = (lat_deg >= -60.0) & (lat_deg <= -30.0)
    dt_hs = 720.0
    nsteps_hs = int(15 * 86400 / dt_hs)
    eke_by_mode: dict[str, float] = {}
    u_jet_by_mode: dict[str, float] = {}
    for gm in ("c", "ac"):
        st = init_global_hydrostatic_atmosphere(
            mesh_hs, vgrid_hs, moist=False, baroclinic_pert=True, grid_mode=gm
        )
        for _ in range(nsteps_hs):
            if gm == "c":
                du_hs, dth_hs = compute_held_suarez_forcing(st, mesh_hs)
                step_scvt_rk3_hevi(
                    st, mesh_hs, vgrid_hs, dt_dyn=dt_hs, du_phys_edge=du_hs, dtheta_m_phys=dth_hs, grid_mode=gm
                )
            else:
                du_hs, dth_hs = compute_held_suarez_forcing(st, mesh_hs, return_xyz=True)
                step_scvt_rk3_hevi(
                    st, mesh_hs, vgrid_hs, dt_dyn=dt_hs, du_phys_xyz=du_hs, dtheta_m_phys=dth_hs, grid_mode=gm
                )
        uc, vc = get_atmos_cell_winds(mesh_hs, st)
        k_jet = 7
        uc_sh = uc[k_jet, sh]
        vc_sh = vc[k_jet, sh]
        eke_by_mode[gm] = float((0.5 * ((uc_sh - uc_sh.mean()) ** 2 + (vc_sh - vc_sh.mean()) ** 2)).mean().item())
        u_jet_by_mode[gm] = float(uc_sh.mean().item())

    assert u_jet_by_mode["ac"] > 0.75 * u_jet_by_mode["c"], f"AC jet collapsed: {u_jet_by_mode}"
    assert eke_by_mode["ac"] > 0.50 * eke_by_mode["c"], f"AC EKE collapsed: {eke_by_mode}"


def test_ac_high_top_pentagon_sponge_lid_stability() -> None:
    """Verify dimensionless timestep-aware w_lid (Eq. 8.7a) stabilizes spherical pentagons at 90 km."""
    from aoba.scvt_ac_grid import _compute_sponge_lid_weight

    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    vgrid = build_vertical_grid(
        nz=64, z_top=90000.0, dz_min=60.0, z_sponge_base=78000.0, tau_sponge_min=3600.0, device=dev, dtype=torch.float32
    )
    wl_720 = _compute_sponge_lid_weight(vgrid, torch.float32, dev, dt=720.0)
    assert float(wl_720[vgrid.zeta_c <= 30000.0].abs().max().item()) == 0.0
    assert float(wl_720[vgrid.zeta_c >= 45000.0].min().item()) > 0.97

    # Verify dt-scaling of w_sp on a 36 km high-top domain inside its asymmetric sponge layer
    vgrid_mid = build_vertical_grid(
        nz=32, z_top=36000.0, dz_min=150.0, z_sponge_base=28000.0, tau_sponge_min=600.0, device=dev, dtype=torch.float32
    )
    wl_mid_720 = _compute_sponge_lid_weight(vgrid_mid, torch.float32, dev, dt=720.0)
    wl_mid_60 = _compute_sponge_lid_weight(vgrid_mid, torch.float32, dev, dt=60.0)
    assert float(wl_mid_720[28].item()) > float(wl_mid_60[28].item())

    # Verify symmetric low-top sponge stays strictly zero
    vgrid_lo = build_vertical_grid(
        nz=16, z_top=28000.0, dz_min=300.0, z_sponge_base=21000.0, tau_sponge_min=600.0, device=dev, dtype=torch.float32
    )
    wl_lo = _compute_sponge_lid_weight(vgrid_lo, torch.float32, dev, dt=720.0)
    assert float(wl_lo.abs().max().item()) == 0.0

    # Spherical AG3 64-layer 90 km stability over 120 steps (24 h) with pentagon spike at k=60
    mesh = build_scvt_mesh(glevel=3, use_earth2014=False, device=dev, dtype=torch.float32)
    st = init_global_hydrostatic_atmosphere(mesh, vgrid, moist=False, baroclinic_pert=True, grid_mode="ac")
    pent_idx = torch.where(mesh.n_edges_on_cell == 5)[0]
    assert pent_idx.numel() == 12
    st.theta_m = st.theta_m.clone()
    st.theta_m[60, pent_idx] += 5.0
    for _ in range(120):
        step_scvt_rk3_hevi(st, mesh, vgrid, dt_dyn=720.0, grid_mode="ac")
    assert torch.isfinite(st.rho_d).all()
    assert torch.isfinite(st.theta_m).all()
    assert torch.isfinite(st.w).all()
    assert torch.isfinite(st.u_edge).all()
    assert float(st.w[58:].abs().max().item()) < 10.0, f"Mesospheric sponge w grew: {float(st.w[58:].abs().max().item())}"

    # Verify exact algebraic identity under A-grid geostrophic balance (cor_a = -R_exact(pgf_s)):
    # net edge residual == (1 - w_lid) * n2(pgf_s) to machine precision for all w_lid in [0, 1] (Eq. 8.7a).
    from aoba.scvt_ac_grid import project_xyz_to_edges, reconstruct_xyz_from_edges

    mesh64 = build_scvt_mesh(glevel=4, use_earth2014=False, device="cpu", dtype=torch.float64)
    p_an = (0.5 * 100.0 * 6371229.0 * 7.292115e-5 * torch.cos(mesh64.lat_cell).pow(4)).unsqueeze(0)
    g_an = -(p_an[:, mesh64.cells_on_edge[:, 1]] - p_an[:, mesh64.cells_on_edge[:, 0]]) / mesh64.dc_edge.unsqueeze(0)
    c_an = project_xyz_to_edges(mesh64, -reconstruct_xyz_from_edges(mesh64, g_an))
    n1_g = g_an - project_xyz_to_edges(mesh64, reconstruct_xyz_from_edges(mesh64, g_an))
    n2_g = n1_g - project_xyz_to_edges(mesh64, reconstruct_xyz_from_edges(mesh64, n1_g))
    for wl in (0.0, 0.5, 0.98):
        src_c = (1.0 - wl) * c_an - wl * g_an
        delta_c = src_c - project_xyz_to_edges(mesh64, reconstruct_xyz_from_edges(mesh64, src_c))
        net_c = c_an + g_an + delta_c
        exact_rhs = (1.0 - wl) * n2_g
        assert float((net_c - exact_rhs).abs().max().item()) < 1.0e-12
        if wl >= 0.98:
            assert float(net_c.pow(2).mean().sqrt().item()) < 1.0e-7


def test_scvt_ws3_vertical_momentum_accuracy_and_parity() -> None:
    """Verify non-uniform 3-pt Lagrange quadratic upwind vertical momentum advection (Eq. 8.7k)."""
    from aoba.kernels import set_scvt_ws3_vertical_momentum
    from aoba.scvt_dynamics import _compute_scvt_cell_vadv_ws3, _compute_scvt_w_vadv_ws3

    try:
        set_scvt_ws3_vertical_momentum(True)
        # 1. Exact constant preservation & stretched-grid quadratic accuracy (both signs of w)
        nz = 16
        dz_c = torch.tensor([120.0 * (1.10 ** k) for k in range(nz)], dtype=torch.float64).unsqueeze(1)
        zw = torch.zeros((nz + 1, 1), dtype=torch.float64)
        zw[1:] = torch.cumsum(dz_c, dim=0)
        zc = 0.5 * (zw[:-1] + zw[1:])
        dz_w = zc[1:] - zc[:-1]

        a, b, c0 = -2.0e-7, 1.5e-3, 12.0
        q_const = torch.full((nz, 1), 7.5, dtype=torch.float64)
        q_quad = a * zc * zc + b * zc + c0
        q_vec_quad = torch.stack([q_quad, -0.5 * q_quad, 0.25 * q_quad], dim=0)
        w_const_val = 1.2
        for sgn in (1.0, -1.0):
            wt_f = torch.full((nz - 1, 1), sgn * w_const_val, dtype=torch.float64)
            assert float(_compute_scvt_cell_vadv_ws3(q_const, wt_f, dz_w, 10.0).abs().max().item()) < 1.0e-12
            vadv_q = _compute_scvt_cell_vadv_ws3(q_quad, wt_f, dz_w, 10.0)
            vadv_v = _compute_scvt_cell_vadv_ws3(q_vec_quad, wt_f, dz_w, 10.0)
            z_mid = 0.5 * (0.5 * (zc[1:-1] + zc[2:]) + 0.5 * (zc[:-2] + zc[1:-1]))
            exact_q = -(sgn * w_const_val) * (2.0 * a * z_mid + b)
            sl = slice(2, nz - 2) if sgn > 0 else slice(1, nz - 3)
            # Align z_mid index (z_mid[i] corresponds to interior cell k = i + 1)
            idx_m = slice(1, nz - 3) if sgn > 0 else slice(0, nz - 4)
            assert float((vadv_q[sl] - exact_q[idx_m]).abs().max().item()) < 1.0e-12
            assert float((vadv_v[0, sl] - exact_q[idx_m]).abs().max().item()) < 1.0e-12
            assert float((vadv_v[1, sl] + 0.5 * exact_q[idx_m]).abs().max().item()) < 1.0e-12

            # Interface w advection exactness on stretched dz_c
            w_const_prof = torch.full((nz + 1, 1), 3.3, dtype=torch.float64)
            wt_w = torch.full((nz - 1, 1), sgn * w_const_val, dtype=torch.float64)
            assert float(_compute_scvt_w_vadv_ws3(w_const_prof, wt_w, dz_c, 10.0).abs().max().item()) < 1.0e-12
            w_quad = a * zw * zw + b * zw + c0
            vadv_w = _compute_scvt_w_vadv_ws3(w_quad, wt_w, dz_c, 10.0)
            z_wmid = 0.5 * (zc[:-1] + zc[1:])
            exact_w = -(sgn * w_const_val) * (2.0 * a * z_wmid + b)
            sl_w = slice(1, nz - 2) if sgn > 0 else slice(0, nz - 3)
            assert float((vadv_w[sl_w] - exact_w[sl_w]).abs().max().item()) < 1.0e-12

        # 1b. Non-positive 2*dz growth under all dw/dz (including updraft base & divergence)
        q_2dz = torch.tensor([(-1.0) ** k for k in range(10)], dtype=torch.float64).unsqueeze(1)
        dz_uni = torch.full((9, 1), 100.0, dtype=torch.float64)
        for wu, wd in ((1.0, 0.0), (1.0, -1.0), (1.0, 1.0), (0.0, -1.0), (-1.0, 1.0)):
            wt_2 = torch.zeros((9, 1), dtype=torch.float64)
            wt_2[4] = wu
            wt_2[3] = wd
            va_2 = _compute_scvt_cell_vadv_ws3(q_2dz, wt_2, dz_uni, 1.0)
            assert float((va_2[4] * q_2dz[4]).item()) <= 1.0e-15, (
                f"2*dz growth under (wu={wu}, wd={wd}): {float((va_2[4] * q_2dz[4]).item()):+.3e}"
            )

        # 2. End-to-end CPU (and GPU when available) parity for 'ac' and 'c' modes
        mesh_cpu = build_scvt_mesh(glevel=2, use_earth2014=False, device="cpu", dtype=torch.float32)
        vgrid_cpu = build_vertical_grid(nz=12, z_top=36000.0, dz_min=300.0, device="cpu", dtype=torch.float32)
        dev = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
        for gm in ("ac", "c"):
            st_c = init_global_hydrostatic_atmosphere(
                mesh_cpu, vgrid_cpu, moist=True, baroclinic_pert=True, grid_mode=gm
            )
            st_c.w = st_c.w.clone()
            st_c.w[1:-1] = 0.8 * torch.sin(torch.linspace(0.0, 3.14159, vgrid_cpu.nz - 1)).unsqueeze(1)
            st_ref = copy.deepcopy(st_c)
            uh_c, om_c = step_scvt_rk3_hevi(st_c, mesh_cpu, vgrid_cpu, dt_dyn=180.0, grid_mode=gm)
            assert torch.isfinite(st_c.u_edge).all() and torch.isfinite(st_c.w).all()
            assert torch.isfinite(uh_c).all() and torch.isfinite(om_c).all()
            if gm == "ac":
                assert st_c.u_xyz is not None and torch.isfinite(st_c.u_xyz).all()

            if dev is not None:
                mesh_g = mesh_cpu.to(dev, dtype=torch.float32)
                vgrid_g = build_vertical_grid(nz=12, z_top=36000.0, dz_min=300.0, device=dev, dtype=torch.float32)
                st_g = copy.deepcopy(st_ref)
                st_g.rho_d = st_ref.rho_d.to(dev)
                st_g.u_edge = st_ref.u_edge.to(dev)
                st_g.w = st_ref.w.to(dev)
                st_g.theta_m = st_ref.theta_m.to(dev)
                st_g.q_n = st_ref.q_n.to(dev)
                st_g.q_p = st_ref.q_p.to(dev)
                st_g.z_w = st_ref.z_w.to(dev)
                st_g.z_c = st_ref.z_c.to(dev)
                st_g.dz_c = st_ref.dz_c.to(dev)
                st_g.u_xyz = st_ref.u_xyz.to(dev) if st_ref.u_xyz is not None else None
                step_scvt_rk3_hevi(st_g, mesh_g, vgrid_g, dt_dyn=180.0, grid_mode=gm)
                assert float((st_g.u_edge.cpu() - st_c.u_edge).abs().max().item()) < 5.0e-4
                assert float((st_g.w.cpu() - st_c.w).abs().max().item()) < 5.0e-4
                if gm == "ac":
                    assert st_g.u_xyz is not None and st_c.u_xyz is not None
                    assert float((st_g.u_xyz.cpu() - st_c.u_xyz).abs().max().item()) < 5.0e-4
    finally:
        set_scvt_ws3_vertical_momentum(False)



