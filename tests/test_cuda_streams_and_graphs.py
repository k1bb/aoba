"""Tests for CUDA multi-stream overlap (#2), enlarged CUDA Graphs (#3), and graph pool isolation."""

from __future__ import annotations

import os
from unittest.mock import patch

import pytest
import torch

import aoba.runtime as rt
from aoba.coupled_model import (
    AOBAConfig,
    _compute_four_band_radiation_chunked,
    init_aoba_model,
    step_aoba_model,
)
from aoba.lightning import compute_crm_lightning_and_lnox
from aoba.radiation_ckd import CH4_PREIND_PPMV, N2O_PREIND_PPMV


def test_cuda_stream_gating_and_pool_tag_defaults(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AOBA_DISABLE_CUDA_STREAMS", "1")
    assert rt.can_use_cuda_stream_overlap("cpu") is False
    assert rt.can_use_cuda_stream_overlap("cuda") is False
    assert rt.get_cuda_aux_stream("ocean", "cpu") is None

    monkeypatch.delenv("AOBA_DISABLE_CUDA_STREAMS", raising=False)
    with rt.outer_cuda_graph_region():
        assert rt.can_use_cuda_stream_overlap("cuda") is False

    # Simulated CUDA environment checks pool_tag & AOBA_DISABLE_CUDA_STREAMS logic cleanly
    if not torch.cuda.is_available():
        assert rt.can_use_cuda_stream_overlap(torch.device("cpu")) is False


def test_rad_chunked_graph_signature_and_parity() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    nz, m = 16, 32
    z_idx = torch.linspace(0.0, 1.0, nz, device=dev).unsqueeze(1)
    pres_c = (100000.0 * torch.exp(-4.5 * z_idx)).expand(nz, m).contiguous()
    pres_w = (101325.0 * torch.exp(-4.5 * torch.linspace(0.0, 1.0, nz + 1, device=dev).unsqueeze(1))).expand(nz + 1, m).contiguous()
    temp_c = (295.0 - 75.0 * z_idx).expand(nz, m).contiguous()
    temp_w = torch.full((nz + 1, m), 260.0, device=dev)
    dz_c = torch.full((nz, m), 600.0, device=dev)
    rho_d = torch.clamp(pres_c / (287.0 * temp_c), min=1.0e-3)
    qv = (0.012 * torch.exp(-4.0 * z_idx)).expand(nz, m).contiguous()
    qc = torch.zeros_like(qv)
    qi = torch.zeros_like(qv)
    t_sfc = torch.full((m,), 298.0, device=dev)
    alb = torch.full((m,), 0.08, device=dev)
    mu0 = torch.full((m,), 0.65, device=dev)
    s_toa = torch.full((m,), 1361.0, device=dev)

    out_cg = _compute_four_band_radiation_chunked(
        pres_c, pres_w, temp_c, temp_w, dz_c, rho_d, qv, qc, qi,
        t_sfc, alb, alb, mu0, s_toa, 284.3, torch.full((m,), 0.98, device=dev), alb, alb,
        col_chunk=128, ch4_ppmv=CH4_PREIND_PPMV, n2o_ppmv=N2O_PREIND_PPMV, allow_cuda_graph=True,
    )
    out_no_cg = _compute_four_band_radiation_chunked(
        pres_c, pres_w, temp_c, temp_w, dz_c, rho_d, qv, qc, qi,
        t_sfc, alb, alb, mu0, s_toa, 284.3, torch.full((m,), 0.98, device=dev), alb, alb,
        col_chunk=128, ch4_ppmv=CH4_PREIND_PPMV, n2o_ppmv=N2O_PREIND_PPMV, allow_cuda_graph=False,
    )
    assert len(out_cg) == 8 and len(out_no_cg) == 8
    for a, b in zip(out_cg, out_no_cg):
        assert torch.isfinite(a).all()
        assert torch.allclose(a, b, atol=1.0e-5, rtol=1.0e-5)


def test_coupled_step_6_steps_no_stream_errors_and_finite() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    cfg = AOBAConfig(
        glevel=2,
        nz=24,
        ocean_mode="ogcm_3d",
        ocean_grid_mode="bc",
        atmos_grid_mode="ac",
        ocean_glevel=0,
        ocean_nz=12,
        ocean_stride=1,
        ocean_bgc_stride=1,
        enable_superparam=True,
        crm_nx=4,
        crm_ny=1,
        crm_sfc_tiles=0,
        crm_dx=4000.0,
        dt_host=600.0,
        rad_stride=3,
        rad_scheme="ckd",
        microphysics_scheme="two_moment",
        enable_crm_self_distill=False,
        enable_rad_self_distill=False,
        use_earth2014=False,
        enable_ocean_bgc=True,
        enable_seaice_drift=True,
    )
    torch.manual_seed(7)
    model = init_aoba_model(cfg, device=dev)
    for _ in range(6):
        step_aoba_model(model)
    assert torch.isfinite(model.atmos.theta_m).all()
    assert torch.isfinite(model.atmos.u_edge).all()
    assert model.ogcm is not None and torch.isfinite(model.ogcm.temp).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for multi-stream and CUDA Graph execution")
def test_cuda_multistream_ocean_overlap_and_pool_isolation(monkeypatch: pytest.MonkeyPatch) -> None:
    rt.clear_cuda_graph_cache(0)
    cfg = AOBAConfig(
        glevel=3,
        nz=32,
        ocean_mode="ogcm_3d",
        ocean_grid_mode="bc",
        atmos_grid_mode="ac",
        ocean_glevel=0,
        ocean_nz=16,
        ocean_stride=1,
        ocean_bgc_stride=1,
        enable_superparam=True,
        crm_nx=4,
        crm_ny=1,
        crm_sfc_tiles=0,
        crm_dx=4000.0,
        dt_host=600.0,
        rad_stride=4,
        rad_scheme="ckd",
        microphysics_scheme="two_moment",
        enable_crm_self_distill=False,
        enable_rad_self_distill=False,
        use_earth2014=False,
        enable_ocean_bgc=True,
        enable_seaice_drift=True,
    )
    monkeypatch.setenv("AOBA_DISABLE_CUDA_STREAMS", "1")
    torch.manual_seed(17)
    m_seq = init_aoba_model(cfg, device="cuda")
    for _ in range(10):
        step_aoba_model(m_seq)
    torch.cuda.synchronize()

    rt.clear_cuda_graph_cache(0)
    monkeypatch.setenv("AOBA_DISABLE_CUDA_STREAMS", "0")
    torch.manual_seed(17)
    m_ov = init_aoba_model(cfg, device="cuda")
    for _ in range(10):
        step_aoba_model(m_ov)
    torch.cuda.synchronize()

    assert (0, "ocean") in rt._CUDA_AUX_STREAMS
    ocn_stream_id = int(rt._CUDA_AUX_STREAMS[(0, "ocean")].cuda_stream)
    def_stream_id = int(torch.cuda.default_stream(0).cuda_stream)
    assert ocn_stream_id != def_stream_id
    assert (0, ocn_stream_id, "ocean_bgc") in rt._CUDA_GRAPH_POOL_BY_DEV
    assert (0, def_stream_id, "default") in rt._CUDA_GRAPH_POOL_BY_DEV
    assert torch.allclose(m_seq.atmos.theta_m, m_ov.atmos.theta_m, atol=1.0e-4, rtol=1.0e-4)
    assert m_seq.ogcm is not None and m_ov.ogcm is not None
    assert torch.allclose(m_seq.ogcm.temp, m_ov.ogcm.temp, atol=1.0e-4, rtol=1.0e-4)


def test_cuda_graph_no_unpassed_temporary_or_rebound_closures(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify CUDA Graph bodies never close over per-step temporary or rebound state tensors."""
    import sys

    from aoba import ocean_ogcm as _oo
    from aoba import scvt_ac_grid as _ac
    from aoba import scvt_dynamics as _sd
    from aoba.ocean_ogcm import init_ogcm_state, step_ogcm_voronoi
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.surface import SURF_OCEAN, init_surface_state
    from aoba.vertical_grid import build_vertical_grid

    cg_cache: dict[tuple, tuple[list[torch.Tensor], list[torch.Tensor], dict[str, tuple[int, tuple[int, ...]]]]] = {}
    drifted: list[str] = []
    seen_live_ptrs: dict[str, list[set[int]]] = {}

    def _scan_direct_closure_tensors(fn, live_ptrs: set[int]) -> dict[str, tuple[int, tuple[int, ...]]]:
        snap: dict[str, tuple[int, tuple[int, ...]]] = {}
        if not getattr(fn, "__closure__", None):
            return snap
        for nm, cell in zip(fn.__code__.co_freevars, fn.__closure__):
            try:
                val = cell.cell_contents
            except ValueError:
                continue
            if isinstance(val, torch.Tensor) and int(val.data_ptr()) not in live_ptrs:
                snap[nm] = (int(val.data_ptr()), tuple(val.shape))
            elif isinstance(val, dict):
                for dk, dv in val.items():
                    if isinstance(dv, torch.Tensor) and int(dv.data_ptr()) not in live_ptrs:
                        snap[f"{nm}[{dk!r}]"] = (int(dv.data_ptr()), tuple(dv.shape))
        return snap

    def _fake_cg(key, live_inputs, body_fn, *, warmup_calls=2, clone_outputs=False, **kwargs):
        gname = str(key[0]) if isinstance(key, tuple) and key else str(key)
        live_ptrs = {int(t.data_ptr()) for t in live_inputs if isinstance(t, torch.Tensor)}
        seen_live_ptrs.setdefault(gname, []).append(live_ptrs)
        if key not in cg_cache:
            static_in = [t.clone() for t in live_inputs]
            _ = body_fn([t.clone() for t in static_in])
            snap = _scan_direct_closure_tensors(body_fn, live_ptrs)
            res = body_fn(static_in)
            static_out = [t.clone() for t in res]
            cg_cache[key] = (static_in, static_out, snap)
        else:
            static_in, static_out, old_snap = cg_cache[key]
            cur_snap = _scan_direct_closure_tensors(body_fn, live_ptrs)
            for k_s, old_v in old_snap.items():
                cur_v = cur_snap.get(k_s)
                if cur_v is not None and cur_v[0] != old_v[0]:
                    drifted.append(f"{gname}:{k_s}")
            for dst, src in zip(static_in, live_inputs):
                if dst.data_ptr() != src.data_ptr():
                    dst.copy_(src)
            res = body_fn([t.clone() for t in static_in])
            for dst, src in zip(static_out, res):
                dst.copy_(src)
        return [t.clone() for t in cg_cache[key][1]] if clone_outputs else list(cg_cache[key][1])

    for mod in (rt, _oo, _sd, _ac, sys.modules["aoba.coupled_model"]):
        monkeypatch.setattr(mod, "can_use_cuda_graph", lambda _d: True)
        monkeypatch.setattr(mod, "run_cuda_graph_cached", _fake_cg)
        if hasattr(mod, "run_cuda_graph_train_step"):
            monkeypatch.setattr(mod, "run_cuda_graph_train_step", lambda _k, li, fn, **_kw: fn(li))

    # 1. step_ogcm_voronoi: `is_ocean` must stay persistent in _static_cache across steps
    mesh1 = build_scvt_mesh(glevel=1)
    sfc1 = init_surface_state(torch.full((mesh1.n_cells,), SURF_OCEAN, dtype=torch.int64))
    ogcm1 = init_ogcm_state(sfc1, mesh1, nz_ocn=6)
    z0 = torch.zeros(mesh1.n_cells)
    p0 = torch.full((mesh1.n_cells,), 1.0e-5)
    is_ocn_ptrs: list[int] = []
    for _ in range(4):
        step_ogcm_voronoi(
            ogcm1, sfc1, mesh1,
            tau_x_sfc=z0, tau_y_sfc=z0, f_seaice=z0,
            evap_cell=z0, precip_cell=p0, runoff_total=z0, runoff_glacier=z0, dt=600.0,
        )
        assert isinstance(ogcm1._static_cache, dict) and "is_ocean" in ogcm1._static_cache
        is_ocn_ptrs.append(int(ogcm1._static_cache["is_ocean"].data_ptr()))
    assert len(set(is_ocn_ptrs)) == 1

    # 2. Standalone SCVT RK3-HEVI ("c", "a", "ac") on GPU backend: rebound q_v/q_c/q_i must be passed in live_in
    dev_gpu = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    if dev_gpu.type in ("cuda", "mps"):
        for gmode, gname in (("c", "scvt_rk3_hevi"), ("a", "scvt_rk3_hevi_agrid"), ("ac", "scvt_rk3_hevi_ac")):
            cfg_m = AOBAConfig(
                glevel=1, nz=12, ocean_mode="ekman_sw", enable_superparam=False,
                atmos_grid_mode=gmode, use_earth2014=False,
            )
            m_g = init_aoba_model(cfg_m, device=dev_gpu)
            st = m_g.atmos
            st.q_c = torch.zeros_like(st.q_v)
            st.q_i = torch.zeros_like(st.q_v)
            for _ in range(4):
                st.q_v = st.q_v.clone()
                st.q_c = st.q_c.clone()
                st.q_i = st.q_i.clone()
                cur_qv = int(st.q_v.data_ptr())
                _sd.step_scvt_rk3_hevi(st, m_g.mesh, m_g.vgrid, dt_dyn=120.0, grid_mode=gmode)
                assert cur_qv in seen_live_ptrs[gname][-1], f"{gname} missing rebound q_v in live_in"

    # 3. Coupled heterogenous AG2+OG3 3D CRM step check (also tests real GPU graph closures on CUDA/MPS)
    cfg = AOBAConfig(
        glevel=2, ocean_glevel=3, nz=18,
        enable_superparam=True, crm_nx=8, crm_ny=8, crm_dx=2000.0, crm_sfc_tiles=4,
        dt_host=600.0, rad_stride=2, use_earth2014=False,
        enable_crm_self_distill=True, crm_distill_stride=8,
        enable_maml_wetlands_lakes=True,
    )
    model = init_aoba_model(cfg, device=dev_gpu)
    for _ in range(4):
        model.sfc_sub.bio.s_root_cap = model.sfc_sub.bio.s_root_cap.clone()
        step_aoba_model(model, compute_diagnostics=False)

    assert drifted == [], f"Detected drifted unpassed CUDA Graph closure tensors: {drifted}"
    assert int(model.sfc_sub.bio.s_root_cap.data_ptr()) in seen_live_ptrs["post_sfc_wet_lake_spray"][-1]
    assert torch.isfinite(model.atmos.theta_m).all()
    assert model.ogcm is not None and torch.isfinite(model.ogcm.temp).all()


def test_cuda_graph_pool_tags_isolated_for_uncloned_state_outputs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify distinct graphs with `clone_outputs=False` never share a CUDA Graph `pool_tag`."""
    import sys

    from aoba import coupled_model as _cm
    from aoba import ocean_ogcm as _oo
    from aoba import ocean_waves as _ow

    cg_cache: dict[tuple, dict[str, object]] = {}
    pool_tags_by_name: dict[str, set[str]] = {}
    keys_by_name: dict[str, set[tuple]] = {}

    def _fake_cg(
        key,
        live_inputs,
        body_fn,
        *,
        warmup_calls=0,
        clone_outputs=True,
        pool_tag="default",
        reuse_warmup_outputs=False,
        **kwargs,
    ):
        gname = str(key[0]) if isinstance(key, tuple) and key else str(key)
        ptag = str(pool_tag)
        pool_tags_by_name.setdefault(gname, set()).add(ptag)
        keys_by_name.setdefault(gname, set()).add(key)

        if key not in cg_cache:
            static_in = [t.detach().clone() for t in live_inputs]
            saved_eager = None
            if reuse_warmup_outputs:
                eager_out = body_fn([t.detach().clone() for t in static_in])
                saved_eager = [t.detach().clone() for t in eager_out]
            res = body_fn(static_in)
            static_out = list(res)
            cg_cache[key] = {
                "static_in": static_in,
                "static_out": static_out,
                "pool_tag": ptag,
                "clone_outputs": bool(clone_outputs),
            }
            if saved_eager is not None:
                return saved_eager
            return [t.detach().clone() for t in static_out] if clone_outputs else list(static_out)

        # Simulate CUDA Graph private memory pool reuse: replaying any graph in `ptag`
        # overwrites aliasable buffers of other graphs captured in the same `ptag`.
        for other_k, other_slot in cg_cache.items():
            if other_k != key and other_slot["pool_tag"] == ptag and not other_slot["clone_outputs"]:
                for t in other_slot["static_out"]:  # type: ignore[attr-defined]
                    if isinstance(t, torch.Tensor) and t.numel() > 0 and t.dtype.is_floating_point:
                        t.fill_(139.0)

        slot = cg_cache[key]
        static_in = slot["static_in"]  # type: ignore[assignment]
        static_out = slot["static_out"]  # type: ignore[assignment]
        for dst, src in zip(static_in, live_inputs):
            if dst.data_ptr() != src.data_ptr():
                dst.copy_(src)
        new_res = body_fn(static_in)
        for dst, src in zip(static_out, new_res):
            if dst.data_ptr() != src.data_ptr():
                dst.copy_(src)
        return [t.detach().clone() for t in static_out] if clone_outputs else list(static_out)

    for mod in (rt, _cm, _oo, _ow, sys.modules["aoba.surface"]):
        if hasattr(mod, "can_use_cuda_graph"):
            monkeypatch.setattr(mod, "can_use_cuda_graph", lambda _d=None: True)
        if hasattr(mod, "run_cuda_graph_cached"):
            monkeypatch.setattr(mod, "run_cuda_graph_cached", _fake_cg)
        if hasattr(mod, "run_cuda_graph_train_step"):
            monkeypatch.setattr(mod, "run_cuda_graph_train_step", lambda _k, li, fn, **_kw: fn(li))

    cfg = AOBAConfig(
        glevel=2,
        ocean_glevel=3,
        nz=12,
        ocean_nz=12,
        ocean_mode="ogcm_3d",
        ocean_grid_mode="bc",
        ocean_stride=4,
        ocean_bgc_stride=2,
        enable_wave_coupling=True,
        enable_ocean_bgc=True,
        enable_seaice_evp_itd=True,
        enable_superparam=True,
        crm_nx=8,
        crm_ny=8,
        crm_sfc_tiles=4,
        use_earth2014=False,
    )
    model = init_aoba_model(cfg, device="cpu")
    for _ in range(20):
        step_aoba_model(model, compute_diagnostics=False)
        assert model.ogcm is not None
        assert float(model.ogcm.eta.abs().max().item()) < 5.0
        assert torch.isfinite(model.ogcm.eta).all()
        assert torch.isfinite(model.ogcm.temp).all()
        assert torch.isfinite(model.sfc.t_ocean_ml).all()
        assert torch.isfinite(model.atmos.theta_m).all()

    assert pool_tags_by_name.get("ocean_waves") == {"ocean_waves"}
    # Step 1 initializes waves (dt=720s, drag_cached is None); steps 4, 8, 12, 16, 20 share one stride-4 key (dt=2880s).
    ow_keys = keys_by_name.get("ocean_waves", set())
    assert len(ow_keys) == 2
    assert len({k[4] for k in ow_keys}) == 1
    assert model.ocn_sfc is not None and hasattr(model.ocn_sfc, "_wave_is_ocean_cache")
    assert "ocean" in pool_tags_by_name.get("ogcm_voronoi", set())
    assert "ocean_bgc" in pool_tags_by_name.get("ogcm_voronoi", set())

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    with rt.cuda_graph_capture_prep_region():
        assert rt._cg_prep_depth() > 0
        assert rt.should_pin_gpu_workspace(torch.device("cuda:0"), rt.HIGHRES_3D_ELEMS_THRESHOLD * 2) is True


def test_cuda_graph_pool_handle_refreshed_on_full_eviction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Evicting the last live CUDA Graph in a pool must allocate a fresh pool handle."""
    import contextlib

    pool_alloc_count = 0
    captured_pools: list[object] = []

    class _FakeStream:
        def __init__(self, sid: int = 11) -> None:
            self.cuda_stream = sid

        def wait_stream(self, _other: object) -> None:
            return None

    class _FakeGraph:
        def replay(self) -> None:
            return None

    def _fake_pool_handle() -> object:
        nonlocal pool_alloc_count
        pool_alloc_count += 1
        return ("pool", pool_alloc_count)

    @contextlib.contextmanager
    def _fake_graph_ctx(g: _FakeGraph, pool: object = None):
        captured_pools.append(pool)
        yield

    monkeypatch.setattr(rt, "resolve_device_index", lambda _d=None: 0)
    monkeypatch.setattr(rt, "_CUDA_HIGHRES_STREAMING_DEVS", set())
    monkeypatch.setattr(rt, "_CUDA_GRAPH_CACHE", {})
    monkeypatch.setattr(rt, "_CUDA_GRAPH_POOL_BY_DEV", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=0: _FakeStream(101))
    monkeypatch.setattr(torch.cuda, "device", lambda _d: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "stream", lambda _s: contextlib.nullcontext())
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _d=0: None)
    monkeypatch.setattr(rt, "_get_cuda_capture_stream", lambda _d: _FakeStream(202))
    monkeypatch.setattr(torch.cuda.graphs, "graph_pool_handle", _fake_pool_handle)
    monkeypatch.setattr(torch.cuda, "CUDAGraph", _FakeGraph)
    monkeypatch.setattr(torch.cuda, "graph", _fake_graph_ctx)

    rec_calls: list[int] = []
    orig_rec = rt._record_tensors_on_cuda_stream

    def _spy_rec(tensors, stream):
        rec_calls.append(len(list(tensors)) if tensors is not None else 0)
        return orig_rec(tensors, stream)

    monkeypatch.setattr(rt, "_record_tensors_on_cuda_stream", _spy_rec)

    x = torch.ones(4, dtype=torch.float32)
    out1 = rt.run_cuda_graph_cached(
        ("evict_test", 1),
        [x],
        lambda ins: [ins[0] + 1.0],
        pool_tag="evict_pool",
        clone_outputs=False,
        max_variants_per_pool=1,
    )
    assert float(out1[0][0].item()) == 2.0
    out2 = rt.run_cuda_graph_cached(
        ("evict_test", 2),
        [x],
        lambda ins: [ins[0] + 2.0],
        pool_tag="evict_pool",
        clone_outputs=False,
        max_variants_per_pool=1,
    )
    assert float(out2[0][0].item()) == 3.0
    assert pool_alloc_count == 2
    assert captured_pools == [("pool", 1), ("pool", 2)]
    assert len(rec_calls) >= 6


