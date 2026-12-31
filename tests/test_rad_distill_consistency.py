"""Unit and integration checks for Radiation OSSP (`rad_distill`) teacher-student consistency."""

from __future__ import annotations

from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from aoba.coupled_model import (
    AOBAConfig,
    _scale_cloud_for_rad_distill,
    init_aoba_model,
    step_aoba_model,
)
from aoba.crm_self_distill import (
    RAD_FEATURE_VERSION,
    extract_rad_distill_features,
    init_rad_self_distill_state,
    pack_rad_teacher_context_and_targets,
    train_rad_student_online,
)


def test_scale_cloud_for_rad_distill_scalar_and_tensor() -> None:
    qc = torch.full((4, 6), 1.0e-4, dtype=torch.float32)
    qi_lw = torch.full((4, 6), 2.0e-4, dtype=torch.float32)

    qc_s, qi_s = _scale_cloud_for_rad_distill(qc, qi_lw, 10.0, 30.0)
    assert torch.allclose(qc_s, qc)
    assert torch.allclose(qi_s, qi_lw)

    re_l = torch.full((4, 6), 20.0, dtype=torch.float32)
    re_i = torch.full((4, 6), 60.0, dtype=torch.float32)
    qc_t, qi_t = _scale_cloud_for_rad_distill(qc, qi_lw, re_l, re_i)
    assert qc_t.dtype == torch.float32 and qi_t.dtype == torch.float32
    assert torch.allclose(qc_t, 0.5 * qc)
    assert torch.allclose(qi_t, 0.5 * qi_lw)


def test_train_rad_student_online_mature_lr_and_steps_cap() -> None:
    dev = torch.device("cpu")
    nz, b = 12, 128
    state = init_rad_self_distill_state(
        n_cells=32, nz=nz, device=dev, stride=4, warmup_steps=6, dwell_steps=4, hidden_dim=32, replay_size=1024, lr=2.0e-3
    )
    assert state.feature_version == RAD_FEATURE_VERSION

    pres = torch.linspace(1.0e5, 500.0, nz).unsqueeze(1).expand(nz, b).clone()
    temp = torch.linspace(290.0, 210.0, nz).unsqueeze(1).expand(nz, b).clone()
    dz = torch.full((nz, b), 1000.0)
    rho = pres / (287.0 * temp)
    qv = torch.full((nz, b), 5.0e-3)
    qc = torch.full((nz, b), 1.0e-5)
    qi = torch.full((nz, b), 1.0e-5)
    v1 = torch.ones((b,), dtype=torch.float32)
    x_f, cp_raw, s_inc = extract_rad_distill_features(
        pres, temp, dz, rho, qv, qc, qi,
        v1 * 288.0, v1 * 0.1, v1 * 0.1, v1 * 0.2, v1 * 0.2, v1 * 0.98, v1 * 0.7, v1 * 1361.0,
        co2_ppmv=284.3,
    )
    cp_b, cs_b, tqr_b, ts_b = pack_rad_teacher_context_and_targets(
        cp_raw, s_inc,
        v1 * 0.1, v1 * 0.1, v1 * 0.2, v1 * 0.2, v1 * 0.98, v1 * 288.0,
        torch.zeros((nz, b)), v1 * 200.0, v1 * 50.0, v1 * 180.0, v1 * 40.0,
        v1 * 320.0, v1 * 240.0, v1 * 300.0, mu0=v1 * 0.7,
    )

    # Pre-fill replay and test Phase 1 pre-convergence burst + Phase 4 mature cap
    for _ in range(18):
        state.replay.push(x_f, cp_b, cs_b, tqr_b, ts_b)
    state.steps_seen = state.warmup_steps + 5
    state.grad_updates = 100
    state.ema_val_rmse_olr = 25.0
    state.ema_val_rmse_asr = 30.0
    g0 = state.grad_updates
    train_rad_student_online(state, x_f, cp_b, cs_b, tqr_b, ts_b, n_grad_steps=4, batch_size=64)
    assert state.grad_updates - g0 == 12
    assert abs(state._last_lr - state.base_lr) < 1.0e-9

    state.steps_seen = state.warmup_steps + 60
    state.grad_updates = 2600
    state.ema_val_rmse_olr = 7.0
    state.ema_val_rmse_asr = 30.0
    g1 = state.grad_updates
    train_rad_student_online(state, x_f, cp_b, cs_b, tqr_b, ts_b, n_grad_steps=4, batch_size=64)
    assert state.grad_updates - g1 == 8
    assert abs(state._last_lr - 0.75 * state.base_lr) < 1.0e-9

    state.ema_val_rmse_olr = 7.0
    state.ema_val_rmse_asr = 10.0
    g2 = state.grad_updates
    train_rad_student_online(state, x_f, cp_b, cs_b, tqr_b, ts_b, n_grad_steps=4, batch_size=64)
    assert state.grad_updates - g2 == 4
    assert abs(state._last_lr - 0.35 * state.base_lr) < 1.0e-9

    state.ema_val_rmse_olr = 2.0
    state.ema_val_rmse_asr = 3.5
    g3 = state.grad_updates
    train_rad_student_online(state, x_f, cp_b, cs_b, tqr_b, ts_b, n_grad_steps=4, batch_size=64)
    assert state.grad_updates - g3 == 2
    assert abs(state._last_lr - 0.10 * state.base_lr) < 1.0e-9


def test_coupled_rad_distill_tica_six_class_2m_and_pool_warmup_frac() -> None:
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(11)
    # 1. Direct coupled TICA + six_class_2m + CKD radiation with rad_distill
    m1 = init_aoba_model(
        AOBAConfig(
            glevel=1,
            nz=16,
            z_top=36000.0,
            z_sponge_base=28000.0,
            crm_nx=4,
            crm_ny=1,
            dt_host=600.0,
            n_host_dyn_substeps=1,
            n_crm_dyn_substeps=2,
            rad_stride=2,
            rad_scheme="ckd",
            microphysics_scheme="six_class_2m",
            enable_rad_3d_tica=True,
            enable_crm_self_distill=True,
            enable_rad_self_distill=True,
            crm_distill_stride=8,
            crm_distill_warmup_steps=4,
            crm_distill_hidden_dim=32,
            crm_distill_replay_size=1024,
            ocean_mode="ekman_sw",
            use_earth2014=False,
            enable_dust=False,
            enable_natural_aerosols=False,
            enable_land_carbon=False,
            enable_ocean_bgc=False,
            enable_river_routing=False,
        ),
        device=dev,
    )
    for _ in range(6):
        d1 = step_aoba_model(m1)
    assert m1.rad_distill is not None
    assert m1.rad_distill.steps_seen == 3
    assert torch.isfinite(m1.atmos.theta_m).all()
    assert abs(d1.global_mean_olr_wm2) < 500.0

    # 2. SparseCRMPool warmup fallback must report teacher_frac_last == 1.0 when _r_ready is False
    torch.manual_seed(13)
    m2 = init_aoba_model(
        AOBAConfig(
            glevel=1,
            nz=16,
            z_top=36000.0,
            z_sponge_base=28000.0,
            crm_nx=8,
            crm_ny=1,
            crm_sfc_tiles=2,
            dt_host=600.0,
            n_host_dyn_substeps=1,
            n_crm_dyn_substeps=2,
            rad_stride=2,
            rad_scheme="ckd",
            microphysics_scheme="six_class_2m",
            enable_rad_3d_tica=True,
            enable_crm_self_distill=True,
            enable_rad_self_distill=True,
            crm_distill_stride=8,
            crm_distill_warmup_steps=12,
            crm_distill_hidden_dim=32,
            crm_distill_replay_size=1024,
            ocean_mode="ekman_sw",
            use_earth2014=False,
            enable_dust=False,
            enable_natural_aerosols=False,
            enable_land_carbon=False,
            enable_ocean_bgc=False,
            enable_river_routing=False,
        ),
        device=dev,
    )
    for _ in range(4):
        step_aoba_model(m2)
    assert m2.rad_distill is not None
    assert abs(m2.rad_distill.teacher_frac_last - 1.0) < 1.0e-6


def test_rad_distill_teacher_only_crm_preserves_subcolumn_heterogeneity() -> None:
    """When enable_crm_self_distill=False, enable_rad_self_distill=True, and n_crm > n_sub,
    verify student radiation runs per native CRM subcolumn without pre-averaging to surface tiles.
    """
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(17)
    m = init_aoba_model(
        AOBAConfig(
            glevel=1,
            nz=16,
            z_top=36000.0,
            z_sponge_base=28000.0,
            crm_nx=4,
            crm_ny=4,
            crm_sfc_tiles=4,  # n_crm=16 > n_sub=4
            dt_host=600.0,
            n_host_dyn_substeps=1,
            n_crm_dyn_substeps=2,
            rad_stride=1,
            rad_scheme="four_band",
            microphysics_scheme="two_moment",
            enable_crm_self_distill=False,
            enable_rad_self_distill=True,
            crm_distill_stride=8,
            crm_distill_warmup_steps=2,
            crm_distill_hidden_dim=32,
            crm_distill_replay_size=1024,
            ocean_mode="ekman_sw",
            use_earth2014=False,
            enable_dust=False,
            enable_natural_aerosols=False,
            enable_land_carbon=False,
            enable_ocean_bgc=False,
            enable_river_routing=False,
        ),
        device=dev,
    )
    # Warm up and force active rad_distill student path on non-teacher cells
    for _ in range(3):
        step_aoba_model(m)
    assert m.rad_distill is not None
    m.rad_distill.steps_seen = max(m.rad_distill.warmup_steps + 5, 10)
    m.rad_distill.ema_val_rmse_olr = 5.0
    m.rad_distill.ema_val_rmse_asr = 5.0

    # Inject strong intra-tile cloud heterogeneity (half clear, half thick cloud inside every 2x2 tile)
    with torch.no_grad():
        m.crm.q_c.zero_()
        m.crm.q_c[4:7, :, 0::2, 0::2] = 1.5e-3
        m.crm.q_n.copy_(torch.maximum(m.crm.q_n, m.crm.q_c + m.crm.q_i))

    step_aoba_model(m)
    q_rad = m.rad_cache["q_rad_sub"]  # [nz, nc * 16]
    nc = int(m.mesh.n_cells)
    qr_tile = q_rad[4:7].reshape(3, nc, 2, 2, 2, 2)  # [3, nc, tile_y=2, sub_y=2, tile_x=2, sub_x=2]
    # Intra-tile spread across the 4 CRM subcolumns sharing one coarse surface tile
    intra_std = qr_tile.permute(0, 1, 2, 4, 3, 5).reshape(3, nc, 4, 4).std(dim=-1)
    assert float(intra_std.max()) > 1.0e-7, (
        "Expected native n_crm subcolumn radiation heating spread inside coarse surface tiles"
    )
    assert torch.isfinite(q_rad).all()
