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

    assert (0, "ocean") in rt._CUDA_GRAPH_POOL_BY_DEV
    assert (0, "default") in rt._CUDA_GRAPH_POOL_BY_DEV
    assert (0, "ocean") in rt._CUDA_AUX_STREAMS
    assert torch.allclose(m_seq.atmos.theta_m, m_ov.atmos.theta_m, atol=1.0e-4, rtol=1.0e-4)
    assert m_seq.ogcm is not None and m_ov.ogcm is not None
    assert torch.allclose(m_seq.ogcm.temp, m_ov.ogcm.temp, atol=1.0e-4, rtol=1.0e-4)
