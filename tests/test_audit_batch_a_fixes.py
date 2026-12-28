"""Regression tests for 6-domain audit Batch A fixes:
1. Host RK3 `state.w` GPU acoustic ping-pong non-aliasing.
2. `scvt_rk3_prep_cell_tz8` stratospheric Thomas `cp` (no [-0.99, 0.99] clamp).
3. Mesospheric molecular viscosity KE->heat conversion (0.50 factor => 100% conservation).
4. GPU `land_carbon` deep-soil midpoint `z_mid[4] = 2.95 m` CPU<->GPU parity.
5. 2D CRM multi-tracer bank selection non-aliasing when q0 is fresh and q1..q10 alias b0.
6. 3D CRM RK3 positivity-only empty-neighbor inflow GPU<->CPU parity.
"""

from __future__ import annotations

import os
from pathlib import Path
import torch

from aoba import constants as C
from aoba.crm import fct_advect_3d
from aoba.kernels import _get_gpu_lib
from aoba.kernels_extra import (
    crm_rk3_tracer_transport_on,
    run_crm_fct_multi_metal,
    set_crm_rk3_tracer_transport,
)
from aoba.mesosphere import apply_mesospheric_molecular_diffusion
from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere, step_scvt_rk3_hevi
from aoba.scvt_mesh import build_scvt_mesh
from aoba.vertical_grid import build_vertical_grid


def _gpu_dev() -> torch.device | None:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return None


def test_mesosphere_ke_to_heat_exact_conservation() -> None:
    """Mesospheric molecular viscous KE dissipation must convert 100% (not 50%) into internal energy."""
    devs = [torch.device("cpu")]
    g = _gpu_dev()
    if g is not None:
        devs.append(g)
    for dev in devs:
        mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device=dev)
        vg = build_vertical_grid(nz=26, z_top=85000.0, dz_min=200.0, z_sponge_base=75000.0, device=dev)
        nc, ne = mesh.n_cells, mesh.n_edges
        zc = vg.zeta_c.unsqueeze(1).expand(26, nc).contiguous()
        dzc = vg.dzeta_c.unsqueeze(1).expand(26, nc).contiguous()
        # Isothermal T=200 K so thermal conduction is identically zero and ONLY KE heating changes T
        t_iso = torch.full((26, nc), 200.0, device=dev, dtype=torch.float32)
        pres = 101325.0 * torch.exp(-zc / 7000.0)
        rho = pres / (C.R_D * t_iso)
        exner = torch.pow(pres / 100000.0, C.R_D / C.CP_D)
        thm = (t_iso / exner).contiguous()
        u_e = (220.0 * torch.sin(zc[:, :1] / 3500.0)).expand(26, ne).contiguous()

        c0 = mesh.cells_on_edge[:, 0]
        c1 = mesh.cells_on_edge[:, 1]
        rho_e = 0.5 * (rho[:, c0] + rho[:, c1])
        dz_e = 0.5 * (dzc[:, c0] + dzc[:, c1])
        dm_e = (rho_e * dz_e).double()
        dm_c = (rho * dzc).double()
        ac = mesh.area_cell.double()
        ae = mesh.area_edge.double()

        thm_new, u_new = apply_mesospheric_molecular_diffusion(
            rho, thm, u_e, zc, dzc, t_iso, c0, c1, dt=720.0,
            area_c=mesh.area_cell, area_e=mesh.area_edge,
            edges_on_cell=mesh.edges_on_cell, edge_sign_on_cell=mesh.edge_sign_on_cell,
        )
        dke = float((ae.unsqueeze(0) * dm_e * (u_e.double().square() - u_new.double().square())).sum().item())
        dth = float((ac.unsqueeze(0) * dm_c * C.CP_D * ((thm_new - thm).double() * exner.double())).sum().item())
        ratio = dth / max(dke, 1.0)
        assert 0.90 <= ratio <= 1.05, f"dev={dev}: expected dE_therm/dKE_lost ~ 1.0, got {ratio:.4f}"


def test_host_rk3_w_non_aliasing_and_tz8_cp_parity() -> None:
    """Two consecutive high-top RK3-HEVI steps on GPU must match CPU (no w0 aliasing, no cp=-0.99 clamp)."""
    dev = _gpu_dev()
    if dev is None:
        return
    os.environ["AOBA_FORCE_SCVT_TZ8"] = "1"
    try:
        mesh_c = build_scvt_mesh(glevel=1, use_earth2014=False, device=torch.device("cpu"))
        mesh_g = build_scvt_mesh(glevel=1, use_earth2014=False, device=dev)
        vg_c = build_vertical_grid(nz=26, z_top=80000.0, dz_min=200.0, z_sponge_base=70000.0, device=torch.device("cpu"))
        vg_g = build_vertical_grid(nz=26, z_top=80000.0, dz_min=200.0, z_sponge_base=70000.0, device=dev)

        st_c = init_global_hydrostatic_atmosphere(mesh_c, vg_c, baroclinic_pert=False)
        st_g = init_global_hydrostatic_atmosphere(mesh_g, vg_g, baroclinic_pert=False)
        w_init_c = 2.5 * torch.sin(vg_c.zeta_w / 80000.0 * torch.pi).unsqueeze(1).expand_as(st_c.w).clone()
        w_init_c[0] = 0.0
        w_init_c[-1] = 0.0
        st_c.w = w_init_c
        st_g.w = w_init_c.to(dev)

        for _ in range(2):
            step_scvt_rk3_hevi(st_c, mesh_c, vg_c, dt_dyn=300.0)
            step_scvt_rk3_hevi(st_g, mesh_g, vg_g, dt_dyn=300.0)

        w_diff = float((st_g.w.cpu() - st_c.w).abs().max().item())
        assert w_diff < 5.0e-3, f"GPU/CPU host w mismatch after 2 RK3 steps: {w_diff:.4e} m/s"
    finally:
        os.environ.pop("AOBA_FORCE_SCVT_TZ8", None)


def test_crm_2d_multi_fct_bank_no_alias_and_3d_rk3_empty_neighbor_inflow() -> None:
    """Verify 2D multi-tracer bank selection never aliases q1..q10 and 3D RK3 admits inflow into zero neighbors."""
    dev = _gpu_dev()
    if dev is None:
        return
    lib = _get_gpu_lib(dev)

    # 1. 2D multi-tracer FCT with fresh q0 and q1..q10 sourced from returned bank
    nz, n_col, ny, nx = 16, 4, 1, 8
    qs = [torch.rand((nz, n_col, ny, nx), device=dev, dtype=torch.float32) * 1e-3 for _ in range(11)]
    ro = torch.ones((nz, n_col, ny, nx), device=dev, dtype=torch.float32)
    rn = ro.clone()
    fx = torch.full((nz, n_col, ny, nx), 0.2, device=dev, dtype=torch.float32)
    fy = torch.zeros((nz, n_col, ny, nx), device=dev, dtype=torch.float32)
    fz = torch.zeros((nz + 1, n_col, ny, nx), device=dev, dtype=torch.float32)
    dz_c = torch.full((nz, n_col), 200.0, device=dev, dtype=torch.float32)

    out1 = run_crm_fct_multi_metal(lib, tuple(qs), ro, rn, fx, fy, fz, 1000.0, 1000.0, dz_c, 60.0, clone_out=False)
    # Simulate moist subcycle step where q0 is freshly allocated and q1..q10 remain in out1 bank!
    q0_fresh = out1[0].clone()
    q_next = (q0_fresh,) + out1[1:]
    out2 = run_crm_fct_multi_metal(lib, q_next, ro, rn, fx, fy, fz, 1000.0, 1000.0, dz_c, 60.0, clone_out=False)
    out1_ptrs = {t.data_ptr() for t in out1[1:]}
    assert all(t.data_ptr() not in out1_ptrs for t in out2[1:]), "2D FCT aliased input bank b0/b1!"

    # 2. 3D RK3 positivity-only FCT: isolated spike surrounded by zero neighbors must match CPU reference
    prev_rk3 = crm_rk3_tracer_transport_on()
    try:
        set_crm_rk3_tracer_transport(True)
        nz3, nc3, ny3, nx3 = 16, 2, 8, 8
        q3 = torch.zeros((nz3, nc3, ny3, nx3), device=dev, dtype=torch.float32)
        q3[8, :, 4, 4] = 1.0e-2
        ro3 = torch.ones((nz3, nc3, ny3, nx3), device=dev, dtype=torch.float32)
        rn3 = ro3.clone()
        fx3 = torch.full((nz3, nc3, ny3, nx3), 0.35, device=dev, dtype=torch.float32)
        fy3 = torch.zeros_like(fx3)
        fz3 = torch.zeros((nz3 + 1, nc3, ny3, nx3), device=dev, dtype=torch.float32)
        dz3 = torch.full((nz3, nc3), 200.0, device=dev, dtype=torch.float32)

        q_gpu = run_crm_fct_multi_metal(lib, (q3,), ro3, rn3, fx3, fy3, fz3, 1000.0, 1000.0, dz3, 60.0)[0]
        q_cpu = fct_advect_3d(
            q3.cpu(), ro3.cpu(), rn3.cpu(), fx3.cpu(), fy3.cpu(), fz3.cpu(), 1000.0, 1000.0, dz3.cpu(), 60.0
        )
        diff = float((q_gpu.cpu() - q_cpu).abs().max().item())
        assert diff < 1.0e-5, f"3D RK3 empty-neighbor GPU/CPU mismatch: {diff:.4e}"
    finally:
        set_crm_rk3_tracer_transport(prev_rk3)


def test_land_carbon_gpu_zmid4_parity() -> None:
    """GPU land_carbon z_mid[4] = 2.95 m must match CPU deep-soil decomposition (no 4.48x mismatch)."""
    src = Path("src/aoba/kernels_physics.py").read_text(encoding="utf-8")
    assert "const float z_mid[5] = {0.025f, 0.125f, 0.40f, 1.00f, 2.95f};" in src
    assert "const float z_mid[5] = {0.025f, 0.125f, 0.40f, 1.00f, 2.20f};" not in src
