"""Tests for multi-device 3D OGCM split (`ocean_device`) and vectorized SCVT mesh generation."""

from __future__ import annotations

from pathlib import Path
import sys
import time

import pytest
import torch

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "src"))
if str(_REPO_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT / "scripts"))

from aoba.cmip7_diag import CMIP7MonthlyAccumulator
from aoba.coupled_model import AOBAConfig, init_aoba_model, resolve_ocean_device, step_aoba_model
from aoba.scvt_mesh import build_scvt_mesh
from run_aoba import _load_restart_into_model, _save_restart_atomic


def test_vectorized_scvt_mesh_invariants_and_speed(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify vectorized SCVT C-grid topology invariants and rapid build timing at glevel=5."""
    monkeypatch.setenv("AOBA_OUTPUT_DIR", str(tmp_path / "out_g5"))
    t0 = time.perf_counter()
    mesh = build_scvt_mesh(
        glevel=5,
        n_lloyd_iter=4,
        use_earth2014=False,
        device=torch.device("cpu"),
    )
    elapsed = time.perf_counter() - t0
    assert elapsed < 3.0, f"Expected vectorized g=5 build < 3.0 s, got {elapsed:.2f} s"

    from aoba import constants as C

    sphere_area = 4.0 * 3.141592653589793 * (float(C.EARTH_RADIUS) ** 2)
    rel_area_err = abs(float(mesh.area_cell.to(torch.float64).sum().item()) - sphere_area) / sphere_area
    assert rel_area_err < 1.0e-5

    # Verify TRiSK energy-conserving matrix M_{e,e'} = A_e w_{e,e'} = 0.5 * d_e * l_e * w_{e,e'} is skew-symmetric
    w_tr = mesh.trisk_weights.to(torch.float64)
    idx_tr = mesh.trisk_edges
    g_edge = (mesh.dv_edge.to(torch.float64) * mesh.dc_edge.to(torch.float64))
    m_mat = w_tr * g_edge.unsqueeze(-1)
    g_mean = float(g_edge.mean().item())
    e_cnt = torch.arange(mesh.n_edges).unsqueeze(-1).expand_as(idx_tr)
    valid = (idx_tr >= 0) & (w_tr != 0.0)
    src_e = e_cnt[valid]
    dst_e = idx_tr[valid]
    val = m_mat[valid] / g_mean
    edge_pair = dict(zip(zip(src_e.tolist(), dst_e.tolist()), val.tolist()))
    max_asym = max(abs(edge_pair[(s, d)] + edge_pair[(d, s)]) for (s, d) in edge_pair if (d, s) in edge_pair)
    assert max_asym < 1.0e-5


def test_resolve_ocean_device_modes() -> None:
    """Check resolution of `ocean_device` across modes and ocean configurations."""
    cfg_same = AOBAConfig(glevel=2, ocean_mode="ogcm_3d", ocean_device="same")
    assert resolve_ocean_device(cfg_same, torch.device("cpu")) == torch.device("cpu")

    cfg_cpu = AOBAConfig(glevel=2, ocean_mode="ogcm_3d", ocean_device="cpu")
    assert resolve_ocean_device(cfg_cpu, torch.device("mps")) == torch.device("cpu")

    cfg_ogcm_only = AOBAConfig(glevel=2, ocean_mode="ogcm_only", ocean_device="cpu")
    assert resolve_ocean_device(cfg_ogcm_only, torch.device("cuda:0")) == torch.device("cuda:0")

    cfg_auto_cpu = AOBAConfig(glevel=2, ocean_mode="ogcm_3d", ocean_device="auto")
    assert resolve_ocean_device(cfg_auto_cpu, torch.device("cpu")) == torch.device("cpu")


@pytest.mark.parametrize(
    ("atm_dev_str", "ocn_dev_str", "ocn_glevel"),
    [
        ("cpu", "cpu", 2),
        ("cpu", "cpu", 3),
        pytest.param(
            "mps",
            "cpu",
            3,
            marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="MPS unavailable"),
        ),
    ],
)
def test_coupled_ocean_device_step_cmip7_and_restart(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    atm_dev_str: str,
    ocn_dev_str: str,
    ocn_glevel: int,
) -> None:
    """Verify multi-step coupling, CMIP7 sampling, and restart round-trip with `ocean_device`."""
    monkeypatch.setenv("AOBA_OUTPUT_DIR", str(tmp_path / f"out_{atm_dev_str}_{ocn_glevel}"))
    cfg = AOBAConfig(
        glevel=2,
        nz=12,
        crm_ny=1,
        crm_nx=4,
        crm_sfc_tiles=1,
        ocean_mode="ogcm_3d",
        ocean_grid_mode="c",
        ocean_glevel=ocn_glevel,
        ocean_nz=8,
        ocean_stride=2,
        ocean_device=ocn_dev_str,
        enable_ocean_bgc=False,
        enable_seaice_evp_itd=False,
        enable_wave_coupling=True,
        enable_current_rel_wind=True,
        use_earth2014=False,
        rad_scheme="four_band",
        o3_mode="latitude_seasonal",
        rad_stride=1,
        dt_host=360.0,
    )
    model = init_aoba_model(cfg, device=atm_dev_str)
    atm_dev = model.mesh.area_cell.device
    expected_ocn_dev = torch.device(ocn_dev_str)
    assert model.ogcm is not None
    assert model.ogcm.temp.device.type == expected_ocn_dev.type
    if expected_ocn_dev != atm_dev:
        assert model.ocn_mesh is not None and model.ocn_mesh.area_cell.device.type == expected_ocn_dev.type
        assert model.ocn_sfc is not None and model.ocn_sfc.t_ocean_ml.device.type == expected_ocn_dev.type
        assert model.ocn_coupler is not None

    acc = CMIP7MonthlyAccumulator()
    for _ in range(3):
        step_aoba_model(model)
        acc.sample(model)
        assert torch.isfinite(model.atmos.theta_m).all()
        assert torch.isfinite(model.ogcm.temp).all()

    ds_month = acc.to_xarray(model)
    assert "tas" in ds_month and "tos" in ds_month and "zostoga" in ds_month

    ckpt_path = tmp_path / "restart_2dev.pt"
    _save_restart_atomic(model, ckpt_path)

    model2 = init_aoba_model(cfg, device=atm_dev_str)
    _load_restart_into_model(model2, ckpt_path, atm_dev)
    assert model2.step_count == 3
    assert model2.sim_time_sec == pytest.approx(3.0 * cfg.dt_host)
    assert model2.ogcm is not None
    assert model2.ogcm.temp.device.type == expected_ocn_dev.type
    if isinstance(model2.ocn_flux_accum.get("langmuir"), torch.Tensor):
        assert model2.ocn_flux_accum["langmuir"].device.type == expected_ocn_dev.type
    step_aoba_model(model2)
    assert model2.step_count == 4
    assert torch.isfinite(model2.ogcm.temp).all()


def test_coupled_ocean_device_with_bgc(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify cross-device coupling works cleanly when 3D Ocean BGC deposition is enabled."""
    atm_dev = "mps" if torch.backends.mps.is_available() else "cpu"
    monkeypatch.setenv("AOBA_OUTPUT_DIR", str(tmp_path / "out_bgc"))
    cfg = AOBAConfig(
        glevel=2,
        nz=12,
        crm_ny=1,
        crm_nx=4,
        crm_sfc_tiles=1,
        ocean_mode="ogcm_3d",
        ocean_grid_mode="c",
        ocean_glevel=3,
        ocean_nz=8,
        ocean_stride=2,
        ocean_device="cpu",
        enable_ocean_bgc=True,
        enable_seaice_evp_itd=False,
        use_earth2014=False,
        rad_scheme="four_band",
        o3_mode="latitude_seasonal",
        rad_stride=1,
        dt_host=360.0,
    )
    model = init_aoba_model(cfg, device=atm_dev)
    assert model.ogcm is not None and model.ogcm.bgc is not None
    assert model.ogcm.bgc.dic.device.type == "cpu"
    for _ in range(2):
        step_aoba_model(model)
    assert torch.isfinite(model.ogcm.bgc.dic).all()
    assert torch.isfinite(model.ogcm.temp).all()


def test_highres_cuda_chunk_caps() -> None:
    """Verify glevel>=8 chunk sizing caps radiation & CRM buffers safely on <=48 GiB CUDA GPUs."""
    from aoba.runtime import HardwareProfile, compute_optimal_chunks

    hw_a100_40 = HardwareProfile(
        chip_name="NVIDIA A100-SXM4-40GB",
        backend="cuda",
        gpu_cores=108,
        perf_cores=32,
        total_cores=32,
        total_ram_gb=256.0,
        device_mem_gb=40.0,
    )
    opt = compute_optimal_chunks(
        glevel=8,
        nz=48,
        crm_nx=16,
        crm_ny=1,
        hw=hw_a100_40,
        ocean_glevel=8,
        ocean_nz=48,
        ocean_mode="ogcm_3d",
        crm_sfc_tiles=1,
        ocean_on_same_device=False,
    )
    assert opt["rad_col_chunk"] <= 32768
    assert opt["crm_col_chunk"] <= 4096


def test_fct_advect_scvt_batch_chunking_equivalence(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify batched SCVT FCT chunking along batch dim B matches unchunked result to machine precision."""
    from aoba.scvt_dynamics import fct_advect_scvt_batch

    monkeypatch.setenv("AOBA_OUTPUT_DIR", str(tmp_path / "out_fct"))
    mesh = build_scvt_mesh(glevel=2, n_lloyd_iter=4, use_earth2014=False, device=torch.device("cpu"))
    nz, nc, ne, B = 6, mesh.n_cells, mesh.n_edges, 5
    torch.manual_seed(42)
    q_batch = torch.rand((B, nz, nc), dtype=torch.float32) * 0.02
    mass_old = torch.full((nz, nc), 1000.0, dtype=torch.float32)
    mass_new = torch.full((nz, nc), 1005.0, dtype=torch.float32)
    uh_edge = torch.randn((nz, ne), dtype=torch.float32) * 5.0
    omega_z = torch.randn((nz + 1, nc), dtype=torch.float32) * 0.2
    omega_z[0].zero_()
    omega_z[-1].zero_()

    ref = fct_advect_scvt_batch(mesh, q_batch, mass_old, mass_new, uh_edge, omega_z, 60.0, max_batch=100)
    chk = fct_advect_scvt_batch(mesh, q_batch, mass_old, mass_new, uh_edge, omega_z, 60.0, max_batch=2)
    assert torch.allclose(ref, chk, atol=1.0e-7, rtol=1.0e-6)


def test_ogcm_static_cache_helpers_match_direct_formulas() -> None:
    """Verify chunked `_get_wet_vf`, `_get_tau_w_over_h_e`, and `_get_is_bot_ef` match direct expressions."""
    from aoba.ocean_ogcm import C_DRAG_BOT, _get_is_bot_ef, _get_tau_w_over_h_e, _get_wet_vf

    torch.manual_seed(7)
    nzo, ne, nv = 10, 24, 18
    wet_ef = (torch.rand((nzo, ne)) > 0.35).to(torch.float32)
    edges_on_vert = torch.randint(0, ne, (nv, 3), dtype=torch.long)
    h_e_safe = torch.rand((nzo, ne), dtype=torch.float32) * 15.0 + 3.0
    is_bot_e = (torch.rand((nzo, ne)) > 0.7)

    cache: dict = {"is_bot_e": is_bot_e}
    wet_vf = _get_wet_vf(cache, wet_ef, edges_on_vert, torch.float32)
    wet_vf_ref = (wet_ef[:, edges_on_vert].sum(dim=-1) > 0.0).to(torch.float32).contiguous()
    assert torch.equal(wet_vf, wet_vf_ref)

    is_bot_f = _get_is_bot_ef(cache, h_e_safe, torch.float32)
    is_bot_ref = (is_bot_e.to(torch.float32) * (C_DRAG_BOT / h_e_safe)).contiguous()
    assert torch.equal(is_bot_f, is_bot_ref)

    tau_w = _get_tau_w_over_h_e(cache, h_e_safe, wet_ef)
    z_bot_e = torch.cumsum(h_e_safe, dim=0)
    z_top_e = z_bot_e - h_e_safe
    ov_tau = torch.clamp(torch.minimum(z_bot_e, torch.full_like(z_bot_e, 20.0)) - z_top_e, min=0.0) * wet_ef
    ov_sum = ov_tau.sum(dim=0, keepdim=True)
    tau_w_e = torch.where(ov_sum > 1.0e-6, ov_tau / torch.clamp(ov_sum, min=1.0e-6), torch.zeros_like(ov_tau))
    tau_w_e[0] = torch.where(ov_sum[0] <= 1.0e-6, wet_ef[0], tau_w_e[0])
    tau_ref = (tau_w_e / h_e_safe) * wet_ef
    assert torch.allclose(tau_w, tau_ref, atol=1.0e-7, rtol=1.0e-6)


def test_compact_gpu_bc_static_cache_matches_full_and_upgrades(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify chunked `compact_gpu_bc=True` matches `False` and upgrades cleanly when full keys are requested."""
    from types import SimpleNamespace

    from aoba.ocean_bc_grid import _ensure_scvt_bgrid_vert_cache, _prepare_bgrid_static_cache

    monkeypatch.setenv("AOBA_OUTPUT_DIR", str(tmp_path / "out_bc_compact"))
    mesh = build_scvt_mesh(glevel=2, n_lloyd_iter=4, use_earth2014=False, device=torch.device("cpu"))
    _ensure_scvt_bgrid_vert_cache(mesh, torch.device("cpu"), torch.float32)

    nzo, ne = 10, mesh.n_edges
    torch.manual_seed(11)
    h_e = torch.rand((nzo, ne), dtype=torch.float32) * 50.0 + 10.0
    wet_ef = (torch.rand((nzo, ne)) > 0.25).to(torch.float32)
    wet_int_ef = wet_ef[:-1] * wet_ef[1:]
    h_e_safe = torch.clamp(h_e, min=1.0)
    dz_int_e = 0.5 * (h_e_safe[:-1] + h_e_safe[1:])
    tau_w_over_h_e = wet_ef / h_e_safe

    ogcm = SimpleNamespace(h_e=h_e)
    cache_cmp: dict = {"dz_int_e": dz_int_e}
    cache_full: dict = {"dz_int_e": dz_int_e}

    bcs_cmp = _prepare_bgrid_static_cache(
        mesh, ogcm, cache_cmp, wet_ef, wet_int_ef, h_e_safe, tau_w_over_h_e, 2.5e-3, compact_gpu_bc=True
    )
    bcs_full = _prepare_bgrid_static_cache(
        mesh, ogcm, cache_full, wet_ef, wet_int_ef, h_e_safe, tau_w_over_h_e, 2.5e-3, compact_gpu_bc=False
    )
    assert bcs_cmp["compact_gpu_bc"] is True
    assert "n_wet" not in bcs_cmp and "alpha_cor_e" not in bcs_cmp and "wet_vf_any" not in bcs_cmp
    assert "n_wet" in bcs_full and "alpha_cor_e" in bcs_full and "wet_vf_any" in bcs_full
    for k in ("h_v_safe", "dz_int_v", "wet_int_vf", "is_bot_vf", "w_e_skew", "inv_skew_v"):
        assert torch.allclose(bcs_cmp[k], bcs_full[k], atol=1.0e-7, rtol=1.0e-6)

    bcs_upgraded = _prepare_bgrid_static_cache(
        mesh, ogcm, cache_cmp, wet_ef, wet_int_ef, h_e_safe, tau_w_over_h_e, 2.5e-3, compact_gpu_bc=False
    )
    assert bcs_upgraded["compact_gpu_bc"] is False
    assert torch.equal(bcs_upgraded["n_wet"], bcs_full["n_wet"])


def test_lazy_ogcm_bc_workspace_allocates_only_used_keys() -> None:
    """Verify `_LazyOGCMBCWorkspace` + `_pick_bc_buf` avoids allocating unused buffers and respects `avoid`."""
    from aoba.kernels_ac_grid import _LazyOGCMBCWorkspace, _pick_bc_buf

    ws = _LazyOGCMBCWorkspace(torch.device("cpu"), nzo=4, nc=8, ne=12, nv=6)
    assert len(ws) == 0

    b1 = _pick_bc_buf(ws, ("v0", "v1", "v4"))
    assert b1.shape == (3, 4, 6)
    assert set(ws.keys()) == {"v0"}

    # Reuses `v0` once caller drops no-longer-aliased tensor, or allocates `v1` while `b1` is in `avoid`.
    b2 = _pick_bc_buf(ws, ("v0", "v1", "v4"), b1)
    assert b2.data_ptr() != b1.data_ptr()
    assert set(ws.keys()) == {"v0", "v1"}

    b3 = _pick_bc_buf(ws, ("v0", "v1", "v4"), b2)
    assert b3.data_ptr() == b1.data_ptr()
    assert set(ws.keys()) == {"v0", "v1"}



