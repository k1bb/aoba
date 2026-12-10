"""Tests for universal cross-grid restart remapping in `scripts/run_aoba.py`."""
from __future__ import annotations

import importlib.util
import tempfile
from pathlib import Path

import torch

from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.thermodynamics import diagnose_pressure_temperature

_REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_runner_module():
    spec = importlib.util.spec_from_file_location("run_aoba", _REPO_ROOT / "scripts" / "run_aoba.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_universal_cross_grid_restart_remap_and_legacy_fallback(tmp_path: Path) -> None:
    """Simultaneously change glevel, nz, z_top, crm_nx, ocean_glevel, and ocean_nz across a restart."""
    runner = _load_runner_module()
    device = torch.device("cpu")

    # Source model: coarse G1, nz=12, z_top=36 km, crm_nx=2, unified G1 ocean nz=6
    cfg_src = AOBAConfig(
        glevel=1,
        nz=12,
        z_top=36000.0,
        dz_min=150.0,
        z_sponge_base=28000.0,
        crm_nx=2,
        crm_ny=1,
        dt_host=300.0,
        n_host_dyn_substeps=2,
        n_crm_dyn_substeps=4,
        rad_stride=1,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        o3_mode="prognostic",
        ocean_mode="ogcm_3d",
        ocean_glevel=1,
        ocean_nz=6,
        enable_ocean_bgc=True,
        enable_seaice_evp_itd=True,
        enable_river_routing=True,
        enable_dynamic_lakes=True,
        enable_land_carbon=True,
        enable_natural_aerosols=True,
        use_earth2014=False,
    )
    src = init_aoba_model(cfg_src, device=device)
    # Stamp distinct physical temperatures on land vs ocean to verify zero coastal contamination
    land_mask_src = src.sfc.surf_type == 1
    ocn_mask_src = src.sfc.surf_type == 0
    if land_mask_src.any():
        src.sfc.t_canopy[land_mask_src] = 295.0
    if ocn_mask_src.any():
        src.sfc.t_ocean_ml[ocn_mask_src] = 285.0
        if src.ogcm is not None:
            src.ogcm.temp[:, ocn_mask_src] = 282.0 * src.ogcm.wet_c[:, ocn_mask_src]
            src.ogcm.sal[:, ocn_mask_src] = 35.1 * src.ogcm.wet_c[:, ocn_mask_src]

    for _ in range(2):
        step_aoba_model(src)

    ckpt_path = tmp_path / "restart.pt"
    runner._save_restart_atomic(src, ckpt_path)

    # Target model: finer G2, nz=18, z_top=65 km, crm_nx=4, higher-res G3 ocean nz=10
    cfg_dst = AOBAConfig(
        glevel=2,
        nz=18,
        z_top=65000.0,
        dz_min=150.0,
        z_sponge_base=52000.0,
        crm_nx=4,
        crm_ny=1,
        dt_host=300.0,
        n_host_dyn_substeps=2,
        n_crm_dyn_substeps=4,
        rad_stride=1,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        o3_mode="prognostic",
        ocean_mode="ogcm_3d",
        ocean_glevel=3,
        ocean_nz=10,
        enable_ocean_bgc=True,
        enable_seaice_evp_itd=True,
        enable_river_routing=True,
        enable_dynamic_lakes=True,
        enable_land_carbon=True,
        enable_natural_aerosols=True,
        use_earth2014=False,
    )
    dst = init_aoba_model(cfg_dst, device=device)
    meta = runner._load_restart_into_model(dst, ckpt_path, device)
    assert meta.get("_vertical_remapped") is True
    assert meta.get("_horizontal_remapped") is True

    # Verify thermodynamic stratospheric extension (36 km -> 65 km)
    p_dst, _, t_dst = diagnose_pressure_temperature(dst.atmos.rho_d, dst.atmos.theta_m, dst.atmos.q_v)
    assert torch.isfinite(p_dst).all() and (p_dst > 0.0).all()
    assert torch.isfinite(t_dst).all() and float(t_dst.min()) >= 170.0 and float(t_dst.max()) <= 330.0
    assert dst.ozone is not None and torch.isfinite(dst.ozone.o3_vmr).all() and (dst.ozone.o3_vmr > 0.0).all()

    # Verify OGCM wet-cell remap & bathymetry masking (dry cells == 0, wet cells finite & physical)
    assert dst.ogcm is not None
    wet = dst.ogcm.wet_c > 0.5
    dry = ~wet
    assert torch.isfinite(dst.ogcm.temp).all() and torch.isfinite(dst.ogcm.sal).all()
    if wet.any():
        assert float(dst.ogcm.temp[wet].min()) >= 271.0
        assert float(dst.ogcm.sal[wet].min()) >= 5.0
    if dry.any():
        assert float(dst.ogcm.temp[dry].abs().max()) == 0.0
    assert dst.ogcm.bgc is not None and torch.isfinite(dst.ogcm.bgc.dic).all()
    assert dst.ogcm.seaice_evp is not None and torch.isfinite(dst.ogcm.seaice_evp.a_cat).all()

    # Verify dynamic lakes bounds & hypsometry
    assert dst.lakes is not None
    assert torch.isfinite(dst.lakes.v_lake_m3).all()
    assert bool((dst.lakes.v_lake_m3 <= dst.lakes.v_cap_m3 + 1.0e-3).all())

    # Advance 2 full coupled steps on the remapped target grid and check zero non-finite states
    for _ in range(2):
        diag = step_aoba_model(dst)
        assert torch.isfinite(torch.tensor(diag.global_mean_t_sfc_k))
    assert runner._inspect_nonfinite_state(dst) == []

    # Backward-compatibility: strip `mesh_coords` (legacy checkpoint) and verify remap still succeeds
    legacy_path = tmp_path / "restart_legacy.pt"
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    raw.pop("mesh_coords", None)
    torch.save(raw, legacy_path)

    dst_legacy = init_aoba_model(cfg_dst, device=device)
    runner._load_restart_into_model(dst_legacy, legacy_path, device)
    diag_leg = step_aoba_model(dst_legacy)
    assert torch.isfinite(torch.tensor(diag_leg.global_mean_t_sfc_k))
    assert runner._inspect_nonfinite_state(dst_legacy) == []


def test_same_res_v3_to_v4_lossless_velocity_and_zarr_alignment(tmp_path: Path) -> None:
    """Verify lossless edge velocity permutation and Zarr cell alignment across same-res v3 -> v4 Hilbert migration."""
    import numpy as np
    from scipy.spatial import ConvexHull, cKDTree
    from aoba.io_zarr import export_aoba_snapshot_xarray, export_scvt_mesh_xarray, save_zarr
    from aoba.scvt_mesh import _icosahedron_generators, _lloyd_relax_scvt

    runner = _load_runner_module()
    device = torch.device("cpu")
    cfg = AOBAConfig(
        glevel=2,
        nz=10,
        z_top=36000.0,
        dz_min=150.0,
        z_sponge_base=28000.0,
        crm_nx=2,
        crm_ny=1,
        dt_host=300.0,
        rad_stride=1,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        o3_mode="prognostic",
        ocean_mode="ogcm_3d",
        ocean_glevel=2,
        ocean_nz=6,
        enable_ocean_bgc=False,
        enable_seaice_evp_itd=True,
        enable_land_carbon=True,
        enable_lulcc=True,
        lulcc_scenario="constant_1850",
        enable_wave_coupling=True,
        use_earth2014=False,
    )
    model = init_aoba_model(cfg, device=device)
    # Build synthetic legacy v3 cell ordering (unpermuted Lloyd points) and v3 (c0 < c1) edge ordering
    xyz_v3 = _lloyd_relax_scvt(_icosahedron_generators(2), n_iter=12).astype(np.float32)
    xyz_v4 = model.mesh.xyz_cell.detach().cpu().numpy().astype(np.float64)
    _, nn_v3_of_v4 = cKDTree(xyz_v3.astype(np.float64)).query(xyz_v4, k=1)
    v3_of_v4 = torch.from_numpy(np.asarray(nn_v3_of_v4, dtype=np.int64))
    assert int(torch.unique(v3_of_v4).numel()) == model.mesh.n_cells
    v4_of_v3 = torch.empty_like(v3_of_v4)
    v4_of_v3[v3_of_v4] = torch.arange(model.mesh.n_cells, dtype=torch.int64)

    hull_v3 = ConvexHull(xyz_v3.astype(np.float64))
    tris_v3 = hull_v3.simplices
    ne = model.mesh.n_edges
    raw_a = tris_v3[:, [0, 1, 2]].ravel()
    raw_b = tris_v3[:, [1, 2, 0]].ravel()
    raw_v = np.repeat(np.arange(int(tris_v3.shape[0]), dtype=np.int64), 3)
    c_lo = np.minimum(raw_a, raw_b)
    c_hi = np.maximum(raw_a, raw_b)
    ord_e = np.lexsort((raw_v, c_hi, c_lo))
    c0_v3 = c_lo[ord_e].reshape(ne, 2)[:, 0]
    c1_v3 = c_hi[ord_e].reshape(ne, 2)[:, 0]
    key_v3 = c0_v3 * model.mesh.n_cells + c1_v3

    # Map v3 edge -> v4 edge + orientation sign
    ce_v4 = model.mesh.cells_on_edge.cpu().numpy()
    oa = v3_of_v4.numpy()[ce_v4[:, 0]]
    ob = v3_of_v4.numpy()[ce_v4[:, 1]]
    e_idx_np = np.searchsorted(key_v3, np.minimum(oa, ob) * model.mesh.n_cells + np.maximum(oa, ob))
    e_sgn_np = np.where(oa < ob, 1.0, -1.0).astype(np.float32)

    # Save baseline v4 checkpoint, then rewrite its mesh_coords + edge tensors into legacy v3 layout (without ocn_u_cell)
    for _ in range(2):
        step_aoba_model(model)
    u_atm_v4 = torch.sin(torch.arange(ne, dtype=torch.float32)).unsqueeze(0).expand_as(model.atmos.u_edge).clone()
    u_ocn_v4 = torch.cos(torch.arange(ne, dtype=torch.float32)).unsqueeze(0).expand_as(model.ogcm.u_edge).clone()
    u_baro_v4 = 0.25 * torch.sin(torch.arange(ne, dtype=torch.float32))
    u_ice_v4 = 0.10 * torch.cos(torch.arange(ne, dtype=torch.float32))
    model.atmos.u_edge.copy_(u_atm_v4)
    model.ogcm.u_edge.copy_(u_ocn_v4 * model.ogcm.wet_e.to(u_ocn_v4.dtype))
    model.ogcm.u_baro.copy_(u_baro_v4)
    model.ogcm.seaice_evp.u_ice_e.copy_(u_ice_v4)

    ckpt_path = tmp_path / "restart_v3.pt"
    runner._save_restart_atomic(model, ckpt_path)
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    # Build inverse v4<-v3 edge map so raw stores exact v3 edge order
    inv_e_np = np.empty(ne, dtype=np.int64)
    inv_e_np[e_idx_np] = np.arange(ne, dtype=np.int64)
    inv_sgn_t = torch.from_numpy(e_sgn_np[inv_e_np])
    inv_e_t = torch.from_numpy(inv_e_np)
    for fn in raw["atmos"].__dict__:
        val = getattr(raw["atmos"], fn)
        if isinstance(val, torch.Tensor) and val.ndim >= 2 and int(val.shape[-1]) == model.mesh.n_cells:
            setattr(raw["atmos"], fn, val.index_select(val.ndim - 1, v4_of_v3))
    raw["atmos"].u_edge = raw["atmos"].u_edge.index_select(1, inv_e_t) * inv_sgn_t.unsqueeze(0)
    raw["ogcm"]["u_edge"] = raw["ogcm"]["u_edge"].index_select(1, inv_e_t) * inv_sgn_t.unsqueeze(0)
    raw["ogcm"]["u_baro"] = raw["ogcm"]["u_baro"].index_select(0, inv_e_t) * inv_sgn_t
    raw["ogcm"]["seaice_evp"]["u_ice_e"] = raw["ogcm"]["seaice_evp"]["u_ice_e"].index_select(0, inv_e_t) * inv_sgn_t
    raw["mesh_coords"]["atm_xyz"] = torch.from_numpy(xyz_v3)
    raw["mesh_coords"]["ocn_xyz"] = torch.from_numpy(xyz_v3)
    raw["mesh_coords"].pop("ocn_u_cell", None)
    raw["mesh_coords"].pop("ocn_v_cell", None)
    if isinstance(raw.get("land_carbon"), dict):
        for _lk, _lv in list(raw["land_carbon"].items()):
            if isinstance(_lv, torch.Tensor) and _lv.ndim >= 1 and int(_lv.shape[-1]) == model.mesh.n_cells:
                raw["land_carbon"][_lk] = _lv.index_select(_lv.ndim - 1, v4_of_v3)
    if isinstance(raw.get("ocean_waves"), dict):
        for _wk, _wv in list(raw["ocean_waves"].items()):
            if isinstance(_wv, torch.Tensor) and _wv.ndim == 1 and int(_wv.shape[0]) == model.mesh.n_cells:
                raw["ocean_waves"][_wk] = _wv.index_select(0, v4_of_v3)
    torch.save(raw, ckpt_path)

    dst = init_aoba_model(cfg, device=device)
    dst.ogcm.u_edge.zero_()
    dst.ogcm.u_baro.zero_()
    dst.ogcm.seaice_evp.u_ice_e.zero_()
    meta = runner._load_restart_into_model(dst, ckpt_path, device)
    assert meta.get("_same_res_atm_perm") is not None
    assert dst.land_carbon is not None and dst.land_carbon.c_wood_prod_comp is not None
    diag_after = step_aoba_model(dst)
    assert torch.isfinite(torch.tensor(diag_after.global_mean_t_sfc_k))
    assert runner._inspect_nonfinite_state(dst) == []
    # Re-load cleanly for exact step-0 velocity comparison
    dst = init_aoba_model(cfg, device=device)
    dst.ogcm.u_edge.zero_()
    dst.ogcm.u_baro.zero_()
    dst.ogcm.seaice_evp.u_ice_e.zero_()
    meta = runner._load_restart_into_model(dst, ckpt_path, device)
    assert meta.get("_same_res_atm_perm") is not None
    assert float((dst.atmos.u_edge - u_atm_v4).abs().max().item()) < 1.0e-6
    assert float((dst.ogcm.u_edge - u_ocn_v4 * dst.ogcm.wet_e.to(u_ocn_v4.dtype)).abs().max().item()) < 1.0e-6
    assert float((dst.ogcm.u_baro - u_baro_v4).abs().max().item()) < 1.0e-6
    assert float((dst.ogcm.seaice_evp.u_ice_e - u_ice_v4).abs().max().item()) < 1.0e-6

    # Verify Zarr cell-index continuity helper aligns v4 output back onto an existing v3 mesh.zarr
    mesh_ds_v3 = export_scvt_mesh_xarray(dst).isel(n_cell=v4_of_v3.numpy())
    mesh_zarr_v3 = tmp_path / "mesh.zarr"
    save_zarr(mesh_ds_v3, mesh_zarr_v3, overwrite=True)
    atm_idx, ocn_idx = runner._compute_zarr_mesh_alignment(mesh_zarr_v3, dst)
    assert atm_idx is not None and ocn_idx is None
    snap_aligned = runner._align_ds_to_root_mesh(
        export_aoba_snapshot_xarray(dst, include_2d=True, include_3d=False), atm_idx, ocn_idx
    )
    assert float(np.max(np.abs(snap_aligned["lat_cell"].values - mesh_ds_v3["lat_cell"].values))) < 1.0e-4

    # Verify glevel=7 (nc=163842, nc^2 > 2^31 - 1) avoids int32 edge-key overflow in _build_same_res_edge_perm
    from aoba.scvt_mesh import build_scvt_mesh

    m_g7 = build_scvt_mesh(7, use_earth2014=False, device=device)
    inv_p7 = torch.from_numpy(np.random.default_rng(7).permutation(m_g7.n_cells))
    xyz_g7_v3 = m_g7.xyz_cell[inv_p7].clone()
    _, nn_g7 = cKDTree(xyz_g7_v3.numpy().astype(np.float64)).query(m_g7.xyz_cell.numpy().astype(np.float64), k=1)
    g7_e_idx, g7_e_sgn = runner._build_same_res_edge_perm(
        xyz_g7_v3, m_g7, torch.from_numpy(np.asarray(nn_g7, dtype=np.int64))
    )
    assert g7_e_idx is not None and g7_e_sgn is not None and tuple(g7_e_idx.shape) == (int(m_g7.n_edges),)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as _d:
        test_universal_cross_grid_restart_remap_and_legacy_fallback(Path(_d))
        test_same_res_v3_to_v4_lossless_velocity_and_zarr_alignment(Path(_d))
    print("PASS: test_universal_restart_remap")
