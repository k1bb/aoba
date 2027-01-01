"""Tests for online active-learning & self-distilling 2D CRM (`aoba.crm_self_distill`)."""
from __future__ import annotations

import torch

from aoba import constants as C
from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.crm_self_distill import (
    SubgridSpatialHead,
    apply_exact_conservation_closure,
    apply_exact_rad_conservation_closure,
    apply_subgrid_coldpool_outflow,
    apply_subgrid_surface_microclimate,
    compute_periodic_spatial_stats,
    compute_subgrid_structure_features,
    reconstruct_subgrid_heterogeneity,
)


def test_exact_column_conservation_closure() -> None:
    """Verify exact water-mass, moist-enthalpy, and horizontal-momentum closure to float32 precision."""
    torch.manual_seed(0)
    nz, n_col = 32, 64
    dt = 600.0

    raw_prof = torch.randn(n_col, 11, nz) * 2.0
    raw_scal = torch.randn(n_col, 3) * 2.0

    rho_d = torch.linspace(1.2, 0.05, nz).unsqueeze(1).expand(nz, n_col).clone()
    dz_c = torch.linspace(120.0, 2000.0, nz).unsqueeze(1).expand(nz, n_col).clone()
    exner = torch.linspace(1.0, 0.35, nz).unsqueeze(1).expand(nz, n_col).clone()
    temp_sfc = torch.linspace(265.0, 302.0, n_col)
    thm_post_ls = torch.linspace(290.0, 650.0, nz).unsqueeze(1).expand(nz, n_col).clone()
    qn_post_ls = torch.linspace(1.5e-2, 1.0e-5, nz).unsqueeze(1).expand(nz, n_col).clone()
    qp_pre = torch.full((nz, n_col), 2.0e-5)
    qc_pre = torch.minimum(torch.full((nz, n_col), 5.0e-5), 0.25 * qn_post_ls)
    qi_pre = torch.minimum(torch.full((nz, n_col), 2.0e-5), 0.15 * qn_post_ls)
    u_pre = torch.randn(nz, n_col) * 10.0
    v_pre = torch.randn(nz, n_col) * 5.0
    shf = torch.randn(n_col) * 80.0
    evap = torch.rand(n_col) * 1.0e-4
    tau_x = torch.randn(n_col) * 0.15
    tau_y = torch.randn(n_col) * 0.10

    out = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho_d, dz_c, exner, temp_sfc, thm_post_ls, qn_post_ls,
        qp_pre, qc_pre, qi_pre, u_pre, v_pre, shf, evap, tau_x, tau_y, dt,
    )
    dm = rho_d * dz_c

    # 1. Exact water mass conservation
    w_pre = (dm * (qn_post_ls + qp_pre)).sum(dim=0) + evap * dt
    w_post = (dm * (out["q_n"] + out["q_p"])).sum(dim=0) + (out["precip_rain"] + out["precip_snow"]) * dt
    rel_w_err = float(((w_post - w_pre).abs() / torch.clamp(w_pre, min=1.0)).max())
    assert rel_w_err < 1.0e-5, f"Water conservation error too large: {rel_w_err}"

    # 2. Exact moist sensible-enthalpy conservation in true temperature space T = theta_m*exner/(1 + RV/RD * qv)
    qv_pre = torch.clamp(qn_post_ls - qc_pre - qi_pre, min=0.0)
    t_post_ls = (thm_post_ls * exner) / (1.0 + C.RV_OVER_RD * qv_pre)
    t_new = (out["theta_m"] * exner) / (1.0 + C.RV_OVER_RD * out["q_v"])
    d_m_cond = (dm * ((out["q_c"] + out["q_i"] + out["q_p"]) - (qc_pre + qi_pre + qp_pre))).sum(dim=0)
    d_m_ice = (dm * (out["q_i"] - qi_pre)).sum(dim=0)
    dh_expected = (
        shf * dt
        + C.L_V0 * ((out["precip_rain"] + out["precip_snow"]) * dt + d_m_cond)
        + C.L_F0 * (out["precip_snow"] * dt + d_m_ice)
    )
    dh_actual = C.CP_D * (dm * (t_new - t_post_ls)).sum(dim=0)
    h_col = C.CP_D * (dm * t_post_ls).sum(dim=0)
    rel_h_col = float(((dh_actual - dh_expected).abs() / torch.clamp(h_col, min=1.0e8)).max())
    rel_h_err = float(((dh_actual - dh_expected).abs() / torch.clamp(dh_expected.abs(), min=1.0e6)).max())
    assert rel_h_col < 1.0e-6 and rel_h_err < 3.0e-4, f"Enthalpy conservation error too large: rel_col={rel_h_col}, rel_dh={rel_h_err}"

    # 2b. Check column-wide conservation of momentum impulse & non-negativity (no hardcoded exner<=0.50 mask)
    strat = exner <= 0.50
    assert bool(strat.any())
    assert torch.isfinite(out["q_n"][strat]).all() and bool((out["q_n"][strat] >= 0.0).all())

    # 3. Exact horizontal momentum impulse conservation (float32 ULP-relative to column momentum magnitude)
    du_imp = (dm * (out["u"] - u_pre)).sum(dim=0)
    dv_imp = (dm * (out["v"] - v_pre)).sum(dim=0)
    u_scale = torch.clamp((dm * u_pre.abs()).sum(dim=0), min=1.0e4)
    v_scale = torch.clamp((dm * v_pre.abs()).sum(dim=0), min=1.0e4)
    assert float(((du_imp - tau_x * dt).abs() / u_scale).max()) < 1.0e-6
    assert float(((dv_imp - tau_y * dt).abs() / v_scale).max()) < 1.0e-6

    # 4. Strict non-negativity & condensate partition consistency
    for k in ("q_n", "q_p", "q_v", "q_c", "q_i", "precip_rain", "precip_snow"):
        assert bool((out[k] >= 0.0).all()), f"Negative value in {k}"
    assert float((out["q_v"] + out["q_c"] + out["q_i"] - out["q_n"]).abs().max()) < 1.0e-6

    # 5. Exact mass-conserving subcolumn heterogeneity reconstruction (clear vs cloudy & dry vs rainy)
    f_cld_t = torch.full((nz, n_col), 0.25)
    f_prec_t = torch.full((n_col,), 0.25)
    cids = torch.arange(n_col, dtype=torch.int64)
    qn4, qp4, qv4, qc4, qi4, rain3, snow3 = reconstruct_subgrid_heterogeneity(
        out["q_v"], out["q_c"], out["q_i"], out["q_p"], f_cld_t,
        out["precip_rain"], out["precip_snow"], f_prec_t, cids, ny=1, nx=8, step_count=5,
    )
    assert float((qc4.mean(dim=(-2, -1)) - out["q_c"]).abs().max()) < 1.0e-6
    assert float((qi4.mean(dim=(-2, -1)) - out["q_i"]).abs().max()) < 1.0e-6
    assert float((qn4.mean(dim=(-2, -1)) - out["q_n"]).abs().max()) < 1.0e-6
    assert float((rain3.mean(dim=(-2, -1)) - out["precip_rain"]).abs().max()) < 1.0e-6
    # Verify 6 of 8 subcolumns are genuinely cloud-free whenever f_cld == 0.25 and below the 6 g/kg ceiling
    unclamped = (out["q_c"] + out["q_i"]) <= 0.25 * 0.006
    assert bool(unclamped.any())
    clear_frac = float((qc4 == 0.0).to(torch.float32)[unclamped].mean())
    assert clear_frac >= 0.74, f"Expected >=75% clear-sky subcolumns at f_cld=0.25, got {clear_frac:.3f}"


def test_2d_and_3d_spatial_clustering_descriptors() -> None:
    """Verify Moran's I, L_patch, and rho(SHF, LHF) distinguish clustered vs scattered 2D & 3D patches."""
    # 1. 2D (1 x 8) wildfire patch: 2 burned tiles out of 8, identical mean & std
    f_clump_2d = torch.tensor([[[1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]])
    f_scatt_2d = torch.tensor([[[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0]]])
    f_unif_2d = torch.ones((1, 1, 8)) * 0.25
    fields_2d = torch.cat([f_clump_2d, f_scatt_2d, f_unif_2d], dim=0)
    std2, mi2, lp2 = compute_periodic_spatial_stats(fields_2d, dx=4000.0)
    assert abs(float(std2[0] - std2[1])) < 1.0e-6, "Mean/std should match between clumped & scattered"
    assert float(mi2[0]) > 0.25, f"Expected positive Moran's I for clumped 2D patch, got {float(mi2[0])}"
    assert float(mi2[1]) < -0.25, f"Expected negative Moran's I for scattered 2D patch, got {float(mi2[1])}"
    assert float(mi2[2]) == 0.0 and float(lp2[2]) == 0.0
    assert float(lp2[0]) > float(lp2[1]) * 1.3, f"Expected larger L_patch for clumped 2D ({float(lp2[0]):.2f} vs {float(lp2[1]):.2f})"

    # 2. 3D (4 x 4) CRM domain: 2x2 contiguous forest block vs 4x4 checkerboard
    f_clump_3d = torch.zeros((1, 4, 4))
    f_clump_3d[0, :2, :2] = 1.0
    f_scatt_3d = torch.tensor([[[((r + c) % 2) for c in range(4)] for r in range(4)]], dtype=torch.float32)
    fields_3d = torch.cat([f_clump_3d, f_scatt_3d], dim=0)
    _, mi3, lp3 = compute_periodic_spatial_stats(fields_3d, dx=2000.0, dy=2000.0)
    assert float(mi3[0]) > 0.25, f"Expected positive Moran's I for 3D block, got {float(mi3[0])}"
    assert float(mi3[1]) < -0.95, f"Expected Moran's I ~ -1 for 3D checkerboard, got {float(mi3[1])}"
    assert float(lp3[0]) > float(lp3[1]) * 1.5

    # 3. Bowen-ratio (wildfire vs forest: rho=-1) vs cloud-shadowing (rho=+1)
    shf_bowen = torch.tensor([[[200.0, 200.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0]]])
    lhf_bowen = torch.tensor([[[10.0, 10.0, 150.0, 150.0, 150.0, 150.0, 150.0, 150.0]]])
    shf_shad = torch.tensor([[[120.0, 120.0, 120.0, 120.0, 30.0, 30.0, 30.0, 30.0]]])
    lhf_shad = torch.tensor([[[160.0, 160.0, 160.0, 160.0, 40.0, 40.0, 40.0, 40.0]]])
    shf_both = torch.cat([shf_bowen, shf_shad], dim=0)
    lhf_both = torch.cat([lhf_bowen, lhf_shad], dim=0)
    trad_both = torch.full_like(shf_both, 295.0)
    alb_both = torch.full_like(shf_both, 0.15)
    qn_both = torch.full((4, 2, 1, 8), 0.01)
    w_both = torch.zeros((5, 2, 1, 8))
    struct = compute_subgrid_structure_features(shf_both, lhf_both, trad_both, alb_both, qn_both, w_both, dx=4000.0)
    assert struct.shape == (2, 16)
    assert float(struct[0, 6]) < -0.99, f"Expected rho(SHF,LHF) ~ -1 for wildfire/forest, got {float(struct[0, 6])}"
    assert float(struct[1, 6]) > 0.99, f"Expected rho(SHF,LHF) ~ +1 for cloud shadow, got {float(struct[1, 6])}"


def test_learned_spatial_placement_forest_locking_and_microclimate() -> None:
    """Verify SubgridSpatialHead learns forest-locking rain placement & microclimate preserves conservation."""
    torch.manual_seed(42)
    head = SubgridSpatialHead(col_hidden_dim=32, c_hid=16)
    opt = torch.optim.Adam(head.parameters(), lr=1.0e-2)

    # Synthetic forest-locking dataset: 4x4 3D CRM with random moist-forest patches (+LHF', -SHF')
    # Teacher places rain strictly on the forest patch
    b = 32
    h_col = torch.zeros((b, 32))
    forest = (torch.rand((b, 4, 4)) > 0.65).float()
    # Ensure at least 1 forest pixel per sample
    forest[:, 0, 0] = 1.0
    shf_a = -(forest - forest.mean(dim=(-2, -1), keepdim=True)) * 1.5
    lhf_a = (forest - forest.mean(dim=(-2, -1), keepdim=True)) * 1.5
    z_a = torch.zeros_like(shf_a)
    sub_maps = torch.stack([shf_a, lhf_a, z_a, z_a, z_a, z_a], dim=1)  # [B, 6, 4, 4]
    p_tgt = forest / forest.sum(dim=(-2, -1), keepdim=True)

    for _ in range(80):
        sc, sp, dt_cp, dq_cp, ug_cp = head(h_col, sub_maps)
        loss = -(p_tgt.reshape(b, -1) * torch.log_softmax(sp.reshape(b, -1), dim=-1)).sum(dim=-1).mean()
        loss = loss - (p_tgt.reshape(b, -1) * torch.log_softmax(sc.reshape(b, -1), dim=-1)).sum(dim=-1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        sc_eval, sp_eval, dt_cp_eval, dq_cp_eval, ug_cp_eval = head(h_col, sub_maps)
        assert float(dt_cp_eval.mean(dim=(-2, -1)).abs().max()) < 1.0e-5
        assert float(dq_cp_eval.mean(dim=(-2, -1)).abs().max()) < 1.0e-7
        assert bool((ug_cp_eval >= 0.0).all())
        nz = 4
        qv = torch.full((nz, b), 0.01)
        qc = torch.full((nz, b), 2.0e-4)
        qi = torch.zeros((nz, b))
        qp = torch.zeros((nz, b))
        f_cld = forest.mean(dim=(-2, -1)).unsqueeze(0).expand(nz, b)
        f_prec = forest.mean(dim=(-2, -1))
        rain_col = torch.full((b,), 1.0e-4)
        snow_col = torch.zeros((b,))
        cids = torch.arange(b, dtype=torch.int64)
        _, _, _, qc4, _, rain3, _ = reconstruct_subgrid_heterogeneity(
            qv, qc, qi, qp, f_cld, rain_col, snow_col, f_prec, cids, ny=4, nx=4,
            score_cld=sc_eval, score_prec=sp_eval,
        )
        # Exact mass conservation AND >95% of rain lands directly on the moist forest tiles!
        assert float((rain3.mean(dim=(-2, -1)) - rain_col).abs().max()) < 1.0e-8
        assert float((qc4.mean(dim=(-2, -1)) - qc).abs().max()) < 1.0e-7
        rain_on_forest_frac = float((rain3 * forest).sum() / rain3.sum())
        assert rain_on_forest_frac > 0.95, f"Expected >95% rain locked onto forest, got {rain_on_forest_frac:.3f}"

        # Verify radial density-current outflow preserves exact cell-mean momentum and matches gust EKE
        u_mean0 = torch.full((b,), 2.0)
        v_mean0 = torch.full((b,), -1.5)
        dthm_test = -3.0 * (forest - forest.mean(dim=(-2, -1), keepdim=True))
        ug_test = 1.0 + 4.0 * forest
        u0_cp, v0_cp = apply_subgrid_coldpool_outflow(u_mean0, v_mean0, dthm_test, ug_test, cids, step_count=12)
        assert float((u0_cp.mean(dim=(-2, -1)) - u_mean0).abs().max()) < 1.0e-5
        assert float((v0_cp.mean(dim=(-2, -1)) - v_mean0).abs().max()) < 1.0e-5
        eke_out = ((u0_cp - u_mean0[:, None, None]) ** 2 + (v0_cp - v_mean0[:, None, None]) ** 2).mean(dim=(-2, -1))
        assert bool((eke_out > 1.0).all()), "Cold-pool outflow must inject non-zero gust kinetic energy"

    # Verify zero-mean surface microclimate warms burned tiles and moistens forest tiles
    thm0 = torch.full((2, 1, 8), 300.0)
    qv0 = torch.full((2, 1, 8), 0.012)
    rho0 = torch.full((2,), 1.18)
    dz0 = torch.full((2,), 120.0)
    ex0 = torch.full((2,), 1.0)
    shf3 = torch.tensor([[[250.0, 250.0, 40.0, 40.0, 40.0, 40.0, 40.0, 40.0]]] * 2)
    evap3 = torch.tensor([[[5.0e-6, 5.0e-6, 1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4, 1.0e-4]]] * 2)
    thm0_new, qv0_new = apply_subgrid_surface_microclimate(thm0, qv0, rho0, dz0, ex0, shf3, evap3, dt=1800.0)
    assert float((thm0_new.mean(dim=(-2, -1)) - 300.0).abs().max()) < 1.0e-5
    assert float((qv0_new.mean(dim=(-2, -1)) - 0.012).abs().max()) < 1.0e-7
    assert float(thm0_new[0, 0, 0] - thm0_new[0, 0, 4]) > 0.5, "Burned tile air must be warmer than forest tile air"
    assert float(qv0_new[0, 0, 4] - qv0_new[0, 0, 0]) > 1.0e-4, "Forest tile air must be moister than burned tile air"


def test_exact_radiation_conservation_closure() -> None:
    """Verify exact TOA-atmosphere-surface radiative energy closure, zero night SW, and wildfire albedo sensitivity."""
    torch.manual_seed(3)
    nz, m_col = 28, 64
    raw_qrad = torch.randn(m_col, nz) * 3.0
    raw_scal = torch.randn(m_col, 7) * 1.5
    cp_layer = torch.linspace(1.5e5, 8.0e3, nz).unsqueeze(1).expand(nz, m_col).clone()
    mu0 = torch.cat([torch.zeros(32), torch.linspace(0.05, 1.0, 32)])
    s_inc = mu0 * 1361.0
    alb_vd = torch.full((m_col,), 0.18)
    alb_vf = torch.full((m_col,), 0.18)
    alb_nd = torch.full((m_col,), 0.28)
    alb_nf = torch.full((m_col,), 0.28)
    emiss = torch.full((m_col,), 0.97)
    t_sfc = torch.linspace(240.0, 310.0, m_col)

    out = apply_exact_rad_conservation_closure(
        raw_qrad, raw_scal, cp_layer, s_inc, alb_vd, alb_vf, alb_nd, alb_nf, emiss, t_sfc
    )
    # 1. Exact zero night-side SW
    for k in ("sw1_dir", "sw1_dif", "sw2_dir", "sw2_dif", "asr"):
        assert float(out[k][:32].abs().max()) == 0.0, f"Night-side {k} must be identically 0.0"

    # 2. Physical SW bounds on day side (multiple reflection allows sw_dn <= 1.35 * s_inc)
    sw_dn_tot = out["sw1_dir"] + out["sw1_dif"] + out["sw2_dir"] + out["sw2_dif"]
    assert bool((sw_dn_tot <= 1.35 * s_inc + 1.0e-4).all())
    assert bool((out["asr"] <= s_inc + 1.0e-4).all())

    # 3. Exact TOA - sfc == column atmospheric radiative heating integral
    f_sw_sfc = (
        (1.0 - alb_vd) * out["sw1_dir"] + (1.0 - alb_vf) * out["sw1_dif"]
        + (1.0 - alb_nd) * out["sw2_dir"] + (1.0 - alb_nf) * out["sw2_dif"]
    )
    assert bool((f_sw_sfc <= s_inc + 1.0e-4).all())
    f_lw_sfc = emiss * (out["lw_dn"] - C.STEFAN_BOLTZMANN * (t_sfc ** 4))
    f_atm_expected = (out["asr"] - out["olr"]) - (f_sw_sfc + f_lw_sfc)
    f_atm_actual = (cp_layer * out["q_rad"]).sum(dim=0)
    rel_err = float(((f_atm_actual - f_atm_expected).abs() / torch.clamp(f_atm_expected.abs(), min=50.0)).max())
    assert rel_err < 1.0e-5, f"Radiative column energy conservation error: {rel_err}"

    # 4. Immediate wildfire albedo darkening sensitivity on day-side tile
    alb_vd_dark = alb_vd.clone()
    alb_vd_dark[48] = 0.05  # charred black soil
    out_dark = apply_exact_rad_conservation_closure(
        raw_qrad, raw_scal, cp_layer, s_inc, alb_vd_dark, alb_vf, alb_nd, alb_nf, emiss, t_sfc
    )
    assert float(out_dark["asr"][48] - out["asr"][48]) > 1.0, "Darkening surface albedo must immediately raise ASR"


def test_coupled_self_distill_vs_full_crm() -> None:
    """Compare coupled AOBA with paired 1/13 CRM + ICA-Radiation self-distillation against 100% genuine physics."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    base_kw = dict(
        glevel=2,
        nz=20,
        z_top=36000.0,
        z_sponge_base=28000.0,
        crm_nx=4,
        crm_ny=1,
        dt_host=600.0,
        n_host_dyn_substeps=1,
        n_crm_dyn_substeps=4,
        rad_stride=2,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        ocean_mode="ekman_sw",
        use_earth2014=False,
        enable_dust=False,
        enable_natural_aerosols=False,
        enable_land_carbon=False,
        enable_ocean_bgc=False,
        enable_river_routing=False,
    )
    import random
    import numpy as np

    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    if dev.type == "mps":
        torch.mps.manual_seed(7)
    m_ctrl = init_aoba_model(
        AOBAConfig(**base_kw, enable_crm_self_distill=False, enable_rad_self_distill=False), device=dev
    )
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    if dev.type == "mps":
        torch.mps.manual_seed(7)
    m_dist = init_aoba_model(
        AOBAConfig(
            **base_kw,
            enable_crm_self_distill=True,
            enable_rad_self_distill=True,
            crm_distill_stride=13,
            crm_distill_warmup_steps=12,
            crm_distill_hidden_dim=64,
            crm_distill_replay_size=4096,
        ),
        device=dev,
    )

    # Run 12 warmup steps (6 rad steps) + 16 active paired CRM+Rad self-distillation steps
    for _ in range(28):
        d_ctrl = step_aoba_model(m_ctrl)
        d_dist = step_aoba_model(m_dist)

    assert m_dist.crm_distill is not None
    assert m_dist.rad_distill is not None
    assert m_dist.crm_distill.steps_seen == 28
    assert m_dist.rad_distill.steps_seen == 14
    assert m_dist.crm_distill.grad_updates > 0
    assert m_dist.rad_distill.grad_updates > 0
    assert m_dist.crm_distill.teacher_frac_last < 0.15
    assert m_dist.rad_distill.teacher_frac_last < 0.15
    assert torch.isfinite(m_dist.atmos.theta_m).all()
    assert torch.isfinite(m_dist.atmos.q_n).all()
    assert abs(d_ctrl.global_mean_t_sfc_k - d_dist.global_mean_t_sfc_k) < 1.5
    assert abs(d_ctrl.global_mean_olr_wm2 - d_dist.global_mean_olr_wm2) < 15.0
    assert abs(d_ctrl.global_mean_asr_wm2 - d_dist.global_mean_asr_wm2) < 20.0
    print(
        f"  [PASS] Coupled G2 24-step paired CRM+Rad parity ({dev}): "
        f"Ctrl Ts={d_ctrl.global_mean_t_sfc_k:.2f}K OLR={d_ctrl.global_mean_olr_wm2:.1f} ASR={d_ctrl.global_mean_asr_wm2:.1f} | "
        f"Distill Ts={d_dist.global_mean_t_sfc_k:.2f}K OLR={d_dist.global_mean_olr_wm2:.1f} ASR={d_dist.global_mean_asr_wm2:.1f} | "
        f"crm_tf={m_dist.crm_distill.teacher_frac_last:.3f} rad_tf={m_dist.rad_distill.teacher_frac_last:.3f}"
    )


def test_rcelarge_decoupled_surface_tiles_and_persistent_anchor() -> None:
    """Verify RCE_large (nx=64, 256 km) with crm_sfc_tiles=8 and 50% persistent anchor cohort."""
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(13)
    cfg = AOBAConfig(
        glevel=2,
        nz=20,
        z_top=36000.0,
        z_sponge_base=28000.0,
        crm_nx=64,
        crm_ny=1,
        crm_dx=4000.0,
        crm_sfc_tiles=8,
        dt_host=600.0,
        n_host_dyn_substeps=1,
        n_crm_dyn_substeps=4,
        rad_stride=2,
        rad_scheme="four_band",
        microphysics_scheme="two_moment",
        ocean_mode="ekman_sw",
        use_earth2014=False,
        enable_dust=False,
        enable_natural_aerosols=False,
        enable_land_carbon=False,
        enable_ocean_bgc=False,
        enable_river_routing=False,
        enable_crm_self_distill=True,
        enable_rad_self_distill=True,
        crm_distill_stride=7,
        crm_distill_warmup_steps=4,
        crm_distill_dwell_steps=64,
        crm_distill_hidden_dim=48,
        crm_distill_replay_size=2048,
    )
    m = init_aoba_model(cfg, device=dev)
    assert m.sfc_sub is not None
    assert m.sfc_sub.t_canopy.shape == (m.mesh.n_cells * 8,)
    assert m.crm.theta_m.shape == (20, m.mesh.n_cells, 1, 64)

    # Verify persistent anchor cohort (cohort_id == 0) remains continuously in teacher_idx across dwell windows
    from aoba.crm_self_distill import select_teacher_indices

    for _ in range(10):
        d = step_aoba_model(m)

    assert m.crm_distill is not None and m.rad_distill is not None
    assert torch.isfinite(m.atmos.theta_m).all()
    assert torch.isfinite(m.crm.theta_m).all()
    m.crm_distill.steps_seen = 10
    t1, _ = select_teacher_indices(m.crm_distill)
    m.crm_distill.steps_seen = 10 + 64
    t2, _ = select_teacher_indices(m.crm_distill)
    anchor_all = set(torch.nonzero(m.crm_distill.cohort_id == 0, as_tuple=False).squeeze(-1).tolist())
    n_teach = max(1, (m.crm_distill.n_cells + m.crm_distill.stride - 1) // m.crm_distill.stride)
    n_anchor = min(len(anchor_all), max(n_teach // 2, 1))
    shared_anchors = anchor_all & set(t1.tolist()) & set(t2.tolist())
    assert n_anchor >= 1
    assert len(shared_anchors) >= n_anchor
    print(
        f"  [PASS] RCE_large (nx=64, sfc_tiles=8, dwell=64 persistent anchor) ({dev}): "
        f"Ts={d.global_mean_t_sfc_k:.2f}K OLR={d.global_mean_olr_wm2:.1f} ASR={d.global_mean_asr_wm2:.1f}"
    )


def test_2d_isotropic_surface_tile_grid_and_kronecker_ops() -> None:
    """Verify general 2D isotropic tile factorization and exact 2D Kronecker block avg/expand."""
    from aoba.coupled_model import resolve_crm_sfc_tile_grid
    from aoba.crm_self_distill import block_avg_2d, block_expand_2d

    cases = [
        (16, 64, 16, (2, 8)),
        (16, 16, 16, (4, 4)),
        (64, 64, 16, (4, 4)),
        (12, 36, 12, (2, 6)),
        (15, 45, 15, (3, 5)),
        (1, 64, 8, (1, 8)),
        (16, 64, 0, (16, 64)),
    ]
    for ny, nx, req, exp in cases:
        got = resolve_crm_sfc_tile_grid(ny, nx, req)
        assert got == exp, f"tile_grid({ny}, {nx}, {req}) -> {got}, expected {exp}"
        ny_t, nx_t = got
        x_tile = torch.randn(4, 3, ny_t, nx_t)
        x_full = block_expand_2d(x_tile, ny_t, nx_t, ny, nx)
        assert x_full.shape == (4, 3, ny, nx)
        x_back = block_avg_2d(x_full, ny, nx, ny_t, nx_t)
        assert torch.allclose(x_back, x_tile, atol=1.0e-6)
        # Verify exact cell-mean preservation on arbitrary 2D field
        f_full = torch.randn(4, 3, ny, nx)
        f_tile = block_avg_2d(f_full, ny, nx, ny_t, nx_t)
        assert torch.allclose(f_tile.mean(dim=(-2, -1)), f_full.mean(dim=(-2, -1)), atol=1.0e-6)


def test_sparse_3d_crm_pool_slot_preservation_and_coupled_tica() -> None:
    """Verify teacher-only SparseCRMPool across arbitrary 3D shapes, slot preservation, 3D TICA & O3."""
    from aoba.coupled_model import resolve_crm_sfc_tile_grid
    from aoba.crm_self_distill import sync_sparse_crm_pool

    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(19)
    for (ny, nx, dx, tiles, rad_sd) in [
        (16, 64, 4000.0, 16, True),
        (12, 36, 3000.0, 12, False),
    ]:
        cfg = AOBAConfig(
            glevel=1,
            nz=16,
            z_top=30000.0,
            z_sponge_base=24000.0,
            crm_ny=ny,
            crm_nx=nx,
            crm_dx=dx,
            crm_sfc_tiles=tiles,
            dt_host=360.0,
            n_host_dyn_substeps=1,
            n_crm_dyn_substeps=4,
            rad_stride=2,
            rad_scheme="four_band",
            enable_rad_3d_tica=True,
            o3_mode="prognostic",
            microphysics_scheme="two_moment",
            ocean_mode="ekman_sw",
            use_earth2014=False,
            enable_dust=False,
            enable_natural_aerosols=False,
            enable_land_carbon=False,
            enable_ocean_bgc=False,
            enable_river_routing=False,
            enable_crm_self_distill=True,
            enable_rad_self_distill=rad_sd,
            crm_distill_stride=8,
            crm_distill_warmup_steps=4,
            crm_distill_dwell_steps=48,
            crm_distill_hidden_dim=48,
            crm_distill_replay_size=2048,
        )
        m = init_aoba_model(cfg, device=dev)
        ny_t, nx_t = resolve_crm_sfc_tile_grid(ny, nx, tiles)
        assert m.sparse_crm_pool is not None
        assert m.crm.rho_d.shape == (16, m.mesh.n_cells, ny_t, nx_t)
        assert m.sparse_crm_pool.crm.rho_d.shape == (16, m.sparse_crm_pool.n_pool, ny, nx)

        for _ in range(6):
            d = step_aoba_model(m)

        assert torch.isfinite(m.atmos.theta_m).all()
        assert torch.isfinite(m.sparse_crm_pool.crm.theta_m).all()
        assert m.sparse_crm_pool.q_rad_valid

        # Verify slot preservation: cell staying in t_idx retains its exact slot & untouched 3D state
        pool = m.sparse_crm_pool
        cur_ids = pool.slot_cell_ids.clone()
        keep_cell = int(cur_ids[0].item())
        sentinel = pool.crm.theta_m[:, 0].clone()
        # Rotate only the last slot to a different host cell
        new_ids = cur_ids.clone()
        used = set(cur_ids.tolist())
        replacement = next(c for c in range(m.mesh.n_cells) if c not in used)
        new_ids[-1] = replacement
        ordered, n_act = sync_sparse_crm_pool(
            pool, new_ids, m.crm, m.atmos.rho_d, m.mesh.f_cell, step_seed=99
        )
        assert n_act == pool.n_pool
        assert int(ordered[0].item()) == keep_cell
        assert torch.equal(pool.crm.theta_m[:, 0], sentinel)
        assert int(ordered[-1].item()) == replacement
        print(
            f"  [PASS] SparseCRMPool 3D {ny}x{nx}@{dx:.0f}m (tiles={ny_t}x{nx_t}, rad_sd={rad_sd}, 3D-TICA+O3) ({dev}): "
            f"Ts={d.global_mean_t_sfc_k:.2f}K OLR={d.global_mean_olr_wm2:.1f}"
        )


def test_ogcm_gpu_fused_parity_and_async_ocean_stride() -> None:
    """Verify fused GPU 3D OGCM CPU-vs-GPU parity and conservative ocean_stride=3 with six_class_2m."""
    from aoba.ocean_ogcm import init_ogcm_state, step_ogcm_voronoi
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.surface import init_surface_state

    has_gpu = torch.backends.mps.is_available() or torch.cuda.is_available()
    gpu_dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))

    def _run_ogcm(dev: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        torch.manual_seed(42)
        mesh = build_scvt_mesh(glevel=2, n_lloyd_iter=4, use_earth2014=False, device=dev)
        is_land = (mesh.lat_cell > 0.2) & (mesh.lat_cell < 0.8) & (mesh.lon_cell > 0.0) & (mesh.lon_cell < 1.2)
        mesh.surf_type = torch.where(is_land, torch.ones_like(mesh.surf_type), torch.zeros_like(mesh.surf_type))
        mesh.z_topo = torch.where(is_land, torch.full_like(mesh.z_topo, 500.0), torch.full_like(mesh.z_topo, -4000.0))
        sfc = init_surface_state(mesh.surf_type, z_topo=mesh.z_topo, t_init=290.0, h_ml_ocean=15.0)
        sfc.t_ocean_ml = 295.0 - 20.0 * (torch.sin(mesh.lat_cell) ** 2)
        ogcm = init_ogcm_state(sfc, mesh, nz_ocn=12)
        ogcm.u_edge = 0.2 * torch.sin(mesh.lat_cell[mesh.cells_on_edge[:, 0]]).unsqueeze(0).expand_as(ogcm.u_edge).clone() * ogcm.wet_e.float()
        tau_x = 0.08 * torch.cos(3.0 * mesh.lat_cell)
        tau_y = 0.03 * torch.sin(2.0 * mesh.lon_cell)
        z0 = torch.zeros_like(tau_x)
        evap = torch.full_like(tau_x, 3.0e-5)
        precip = torch.full_like(tau_x, 3.0e-5)
        sw_net = torch.clamp(200.0 * torch.cos(mesh.lat_cell), min=0.0)
        for _ in range(3):
            step_ogcm_voronoi(
                ogcm=ogcm, sfc=sfc, mesh=mesh,
                tau_x_sfc=tau_x, tau_y_sfc=tau_y, f_seaice=z0,
                evap_cell=evap, precip_cell=precip, runoff_total=z0, runoff_glacier=z0,
                dt=1440.0, sw_net_ocn=sw_net,
                enable_fct_zstar=True, enable_scale_aware_gm=True,
                enable_submeso=True, enable_tidal_mixing=True,
            )
        return ogcm.temp.cpu(), ogcm.sal.cpu(), ogcm.u_edge.cpu()

    if has_gpu:
        t_c, s_c, u_c = _run_ogcm(torch.device("cpu"))
        t_g, s_g, u_g = _run_ogcm(gpu_dev)
        rel_t = float((t_c - t_g).abs().max() / t_c.abs().max())
        err_s = float((s_c - s_g).abs().max())
        err_u = float((u_c - u_g).abs().max())
        assert rel_t < 1.0e-5 and err_s < 1.0e-4 and err_u < 1.0e-4, (
            f"OGCM GPU parity failed: rel_T={rel_t:.2e}, dS={err_s:.2e}, du={err_u:.2e}"
        )

    # Coupled conservative ocean_stride=3 with 3D 8x8 + six_class_2m + SparseCRMPool
    cfg = AOBAConfig(
        glevel=1, nz=16, z_top=30000.0, z_sponge_base=24000.0,
        crm_ny=8, crm_nx=8, crm_dx=4000.0, crm_sfc_tiles=16,
        dt_host=720.0, n_host_dyn_substeps=1, n_crm_dyn_substeps=4,
        rad_stride=2, rad_scheme="four_band", enable_rad_3d_tica=True,
        o3_mode="prognostic", microphysics_scheme="six_class_2m",
        ocean_mode="ogcm_3d", ocean_glevel=0, ocean_nz=8, ocean_stride=3,
        use_earth2014=False, enable_dust=False, enable_natural_aerosols=False,
        enable_land_carbon=False, enable_ocean_bgc=False, enable_river_routing=False,
        enable_crm_self_distill=True, enable_rad_self_distill=True,
        crm_distill_stride=8, crm_distill_warmup_steps=3, crm_distill_dwell_steps=48,
        crm_distill_hidden_dim=48, crm_distill_replay_size=2048,
    )
    m = init_aoba_model(cfg, device=gpu_dev)
    for _ in range(6):
        d = step_aoba_model(m)
    assert int(m.ocn_flux_accum.get("count", 0)) == 0
    assert torch.isfinite(m.atmos.theta_m).all()
    assert m.ogcm is not None and torch.isfinite(m.ogcm.temp).all()
    assert m.sparse_crm_pool is not None and m.sparse_crm_pool.crm.q_r is not None
    print(
        f"  [PASS] Fused GPU OGCM parity + conservative ocean_stride=3 + 3D 8x8 six_class_2m ({gpu_dev}): "
        f"Ts={d.global_mean_t_sfc_k:.2f}K OLR={d.global_mean_olr_wm2:.1f}"
    )


def test_shadow_divergence_abrupt_4xco2_atmos_and_land() -> None:
    """Verify pre-update shadow evaluation detects an abrupt-4xCO2 spike and subsequent online
    relaxation for BOTH Host Atmosphere and Land Surface coupling fidelity, plus spatial maps,
    fine-ocean CMIP7/MOC/EEO outputs, and automatic tuning-history logging."""
    import json
    import math
    import tempfile
    from pathlib import Path

    from aoba.cmip7_diag import CMIP7MonthlyAccumulator, export_cmip7_fx_xarray
    from aoba.crm_self_distill import (
        CRM_SHADOW_KEYS,
        RAD_SHADOW_KEYS,
        consume_distill_shadow_maps,
        read_distill_shadow_metrics,
    )
    from aoba.surface import SURF_LAND

    torch.manual_seed(17)
    if torch.backends.mps.is_available():
        torch.mps.manual_seed(17)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(17)
    dev = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    cfg = AOBAConfig(
        glevel=2, nz=18, z_top=30000.0, z_sponge_base=24000.0,
        crm_ny=1, crm_nx=4, crm_dx=4000.0, crm_sfc_tiles=4,
        dt_host=720.0, n_host_dyn_substeps=1, n_crm_dyn_substeps=4,
        rad_stride=1, rad_scheme="ckd", o3_mode="rcemip",
        co2_mode="constant", co2_ppmv=284.3,
        ocean_mode="ekman_sw", use_earth2014=False,
        enable_dust=False, enable_natural_aerosols=False,
        enable_land_carbon=False, enable_ocean_bgc=False, enable_river_routing=False,
        enable_crm_self_distill=True, enable_rad_self_distill=True,
        enable_distill_shadow_diag=True,
        crm_distill_stride=2, crm_distill_warmup_steps=8, crm_distill_dwell_steps=64,
        crm_distill_hidden_dim=64, crm_distill_replay_size=2048,
    )
    model = init_aoba_model(cfg, device=dev)
    # Assign a deterministic ~40% continental landmass so land-tile shadow metrics are exercised
    is_land = (model.mesh.lat_cell.abs() < 0.85) & (model.mesh.lon_cell > -0.5) & (model.mesh.lon_cell < 2.2)
    model.mesh.surf_type = torch.where(is_land, torch.full_like(model.mesh.surf_type, SURF_LAND), model.mesh.surf_type)
    model.sfc.surf_type = model.mesh.surf_type.clone()
    if model.sfc_sub is not None:
        model.sfc_sub.surf_type = model.mesh.surf_type.unsqueeze(1).expand(-1, 4).reshape(-1).clone()

    # Phase 1: piControl (284.3 ppmv) spin-in so CRM & radiation students converge
    for _ in range(36):
        step_aoba_model(model)
    pre = read_distill_shadow_metrics(model.crm_distill, model.rad_distill)
    for k in (*CRM_SHADOW_KEYS, *RAD_SHADOW_KEYS):
        assert k in pre and math.isfinite(pre[k]), f"Missing/non-finite shadow metric {k}: {pre.get(k)}"
    assert pre["sfc_n_land_tiles"] > 0.0 and pre["sfc_rad_n_land"] > 0.0, (
        f"Expected active land tiles in shadow diagnostics, got {pre['sfc_n_land_tiles']} / {pre['sfc_rad_n_land']}"
    )

    # Phase 2: Abrupt 4xCO2 shock (284.3 -> 1137.27 ppmv) — measure pre-update OOD jump on the very next step
    model.cfg.co2_ppmv = 1137.27
    step_aoba_model(model)
    shock = read_distill_shadow_metrics(model.crm_distill, model.rad_distill)
    d_olr_bias = abs(shock["rad_bias_olr_wm2"] - pre["rad_bias_olr_wm2"])
    d_lwd_bias = abs(shock["sfc_rad_bias_lwd_wm2"] - pre["sfc_rad_bias_lwd_wm2"])
    assert shock["rad_rmse_olr_wm2"] > pre["rad_rmse_olr_wm2"] + 1.5 or d_olr_bias > 2.0, (
        f"Host Atmos OLR shadow did not react to abrupt 4xCO2: pre={pre['rad_rmse_olr_wm2']:.2f}({pre['rad_bias_olr_wm2']:+.2f}), "
        f"shock={shock['rad_rmse_olr_wm2']:.2f}({shock['rad_bias_olr_wm2']:+.2f})"
    )
    assert shock["sfc_rad_rmse_lwd_wm2"] > pre["sfc_rad_rmse_lwd_wm2"] + 0.8 or d_lwd_bias > 1.0, (
        f"Land Surface LW_dn shadow did not react to abrupt 4xCO2: pre={pre['sfc_rad_rmse_lwd_wm2']:.2f}({pre['sfc_rad_bias_lwd_wm2']:+.2f}), "
        f"shock={shock['sfc_rad_rmse_lwd_wm2']:.2f}({shock['sfc_rad_bias_lwd_wm2']:+.2f})"
    )

    # Phase 3: Online adaptation under 4xCO2 — verify both Host Atmosphere and Land Surface divergence settle
    post_hist: list[dict[str, float]] = []
    for _ in range(32):
        step_aoba_model(model)
        post_hist.append(read_distill_shadow_metrics(model.crm_distill, model.rad_distill))
    post = post_hist[-1]
    post_olr_avg = sum(h["rad_rmse_olr_wm2"] for h in post_hist[-4:]) / 4.0
    post_olr_bias_avg = sum(abs(h["rad_bias_olr_wm2"]) for h in post_hist[-4:]) / 4.0
    post_lwd_avg = sum(h["sfc_rad_rmse_lwd_wm2"] for h in post_hist[-4:]) / 4.0
    # Continental afternoon convection develops over steps 38..68; verify OLR RMSE stays <12 W/m^2 while 4xCO2 bias halves
    peak_olr_bias = max(abs(shock["rad_bias_olr_wm2"]), d_olr_bias, *(abs(h["rad_bias_olr_wm2"]) for h in post_hist[:16]))
    assert post_olr_avg < 12.0 and post_olr_bias_avg < abs(shock["rad_bias_olr_wm2"]) and post_olr_bias_avg < 0.55 * peak_olr_bias, (
        f"Host Atmos OLR shadow divergence did not relax after 4xCO2: shock={shock['rad_rmse_olr_wm2']:.2f}({shock['rad_bias_olr_wm2']:+.2f}), "
        f"peak|bias|={peak_olr_bias:.2f}, post_avg={post_olr_avg:.2f}(|bias|={post_olr_bias_avg:.2f})"
    )
    peak_lwd = max(shock["sfc_rad_rmse_lwd_wm2"], *(h["sfc_rad_rmse_lwd_wm2"] for h in post_hist[:16]))
    peak_lwd_bias = max(abs(shock["sfc_rad_bias_lwd_wm2"]), d_lwd_bias, *(abs(h["sfc_rad_bias_lwd_wm2"]) for h in post_hist[:16]))
    min_lwd_bias = min(abs(h["sfc_rad_bias_lwd_wm2"]) for h in post_hist)
    assert post_lwd_avg < peak_lwd and min_lwd_bias < 0.5 * peak_lwd_bias, (
        f"Land Surface LW_dn shadow did not settle after 4xCO2: shock={shock['sfc_rad_rmse_lwd_wm2']:.2f}({shock['sfc_rad_bias_lwd_wm2']:+.2f}), "
        f"peak={peak_lwd:.2f}, post_avg={post_lwd_avg:.2f}, min|bias|={min_lwd_bias:.2f}"
    )

    # Verify per-cell spatial shadow divergence maps
    s_maps = consume_distill_shadow_maps(model.crm_distill, model.rad_distill, reset=True)
    for req_k in (
        "shadow_atm_dthm_k", "shadow_atm_dprec_mmd", "shadow_atm_unc",
        "shadow_land_dthm0_k", "shadow_rad_dolr_wm2", "shadow_land_dlwd_wm2", "shadow_teacher_visits",
    ):
        assert req_k in s_maps and s_maps[req_k].shape == (model.mesh.n_cells,), f"Bad spatial shadow map {req_k}"
    assert int((s_maps["shadow_teacher_visits"] > 0).sum().item()) > 0
    assert torch.isfinite(s_maps["shadow_land_dlwd_wm2"]).any()

    # Verify CMIP7 + MOC/OHT + EEO + spatial shadow export with independent fine ocean (G1 atmos + G2 ocean)
    cfg_fo = AOBAConfig(
        glevel=1, ocean_glevel=2, nz=12, z_top=30000.0, z_sponge_base=24000.0,
        crm_ny=1, crm_nx=8, crm_dx=4000.0, crm_sfc_tiles=4,
        dt_host=720.0, n_host_dyn_substeps=1, n_crm_dyn_substeps=2,
        rad_stride=1, rad_scheme="four_band", o3_mode="rcemip",
        ocean_mode="ogcm_3d", ocean_nz=8, ocean_stride=1, use_earth2014=False,
        enable_dust=False, enable_natural_aerosols=False,
        enable_land_carbon=False, enable_ocean_bgc=False, enable_river_routing=False,
        enable_crm_self_distill=True, enable_rad_self_distill=True,
        enable_distill_shadow_diag=True,
        crm_distill_stride=4, crm_distill_warmup_steps=2, crm_distill_dwell_steps=4,
        crm_distill_hidden_dim=32, crm_distill_replay_size=512,
    )
    m_fo = init_aoba_model(cfg_fo, device=dev)
    acc = CMIP7MonthlyAccumulator(include_plev19=True, include_ocean_3d=True)
    for _ in range(3):
        step_aoba_model(m_fo)
        acc.update_step_extrema(m_fo, end_of_day=True)
        acc.sample(m_fo)
    ds_fx = export_cmip7_fx_xarray(m_fo)
    ds_mon = acc.to_xarray(m_fo)
    assert "areacello" in ds_fx and ds_fx["deptho"].dims == ("n_cell_ocn",)
    assert ds_mon["tos"].dims == ("time", "n_cell_ocn") and ds_mon["thetao"].dims == ("time", "lev", "n_cell_ocn")
    assert ds_mon["siconc"].dims == ("time", "n_cell_ocn")
    for req_v in ("msftmz_atl", "msftmz_glob", "oht_atl", "oht_glob", "hcanopy", "fevg", "fc4", "fapar", "chi_leaf", "shadow_atm_dthm_k", "shadow_rad_dolr_wm2"):
        assert req_v in ds_mon, f"Missing Letter-paper CMIP7 variable: {req_v}"

    # Verify automatic tuning-history logging (INIT -> CONFIG_CHANGE)
    import importlib.util

    run_script = Path(__file__).resolve().parents[1] / "scripts" / "run_aoba.py"
    spec = importlib.util.spec_from_file_location("_aoba_run_mod", str(run_script))
    assert spec is not None and spec.loader is not None
    run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_mod)
    from aoba.params import OutputConfig

    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        out_c = OutputConfig()
        run_mod._record_tuning_history(td_p, cfg_fo, out_c, sim_year=1, sim_date="2000-03-20", sim_days=0.0, step_count=0, note="initial spinup")
        cfg_fo2 = AOBAConfig(**{**cfg_fo.__dict__, "co2_ppmv": 1137.27, "glevel": 2})
        run_mod._record_tuning_history(td_p, cfg_fo2, out_c, sim_year=1001, sim_date="3000-03-20", sim_days=365250.0, step_count=43830000, note="abrupt 4xCO2")
        lines = [json.loads(l) for l in (td_p / "tuning_history.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
        assert len(lines) == 2 and lines[0]["event"] == "INIT" and lines[1]["event"] == "CONFIG_CHANGE"
        assert lines[1]["changes"]["co2_ppmv"] == {"old": 284.3, "new": 1137.27}
        assert lines[1]["changes"]["glevel"] == {"old": 1, "new": 2}
        assert "abrupt 4xCO2" in (td_p / "tuning_history.md").read_text(encoding="utf-8")

    print(
        f"  [PASS] Shadow divergence abrupt-4xCO2 + fine-ocean CMIP7/MOC/EEO + tuning log ({dev}): "
        f"Host OLR RMSE {pre['rad_rmse_olr_wm2']:.2f} -> {shock['rad_rmse_olr_wm2']:.2f} -> {post['rad_rmse_olr_wm2']:.2f} W/m2 "
        f"(bias {pre['rad_bias_olr_wm2']:+.2f} -> {shock['rad_bias_olr_wm2']:+.2f} -> {post['rad_bias_olr_wm2']:+.2f}) | "
        f"Land LWdn RMSE {pre['sfc_rad_rmse_lwd_wm2']:.2f} -> {shock['sfc_rad_rmse_lwd_wm2']:.2f} -> {post['sfc_rad_rmse_lwd_wm2']:.2f} W/m2 | "
        f"Host dTh={post['atm_rmse_thm_k']:.3f}K Land dTh0={post['sfc_rmse_thm0_k']:.3f}K"
    )


def test_restart_grid_remap_ossp_reset() -> None:
    """Verify `_load_restart_into_model` resets OSSP students & q_p on vertical-grid remap,
    resets warmup schedule on horizontal remap, and preserves OSSP verbatim on same-grid resume."""
    import importlib.util
    import tempfile
    from pathlib import Path

    dev = torch.device("cpu")
    run_script = Path(__file__).resolve().parents[1] / "scripts" / "run_aoba.py"
    spec = importlib.util.spec_from_file_location("_aoba_run_mod_remap", str(run_script))
    assert spec is not None and spec.loader is not None
    run_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_mod)

    base_kw = dict(
        glevel=1, nz=16, z_top=30000.0, z_sponge_base=24000.0,
        crm_ny=1, crm_nx=8, crm_dx=4000.0, dt_host=600.0,
        n_host_dyn_substeps=1, n_crm_dyn_substeps=2, rad_stride=2,
        rad_scheme="four_band", o3_mode="rcemip", microphysics_scheme="one_moment",
        ocean_mode="ekman_sw", use_earth2014=False,
        enable_dust=False, enable_natural_aerosols=False,
        enable_land_carbon=False, enable_ocean_bgc=False, enable_river_routing=False,
        enable_crm_self_distill=True, enable_rad_self_distill=True,
        crm_distill_stride=4, crm_distill_warmup_steps=4, crm_distill_dwell_steps=4,
        crm_distill_hidden_dim=32, crm_distill_replay_size=256,
    )
    m_src = init_aoba_model(AOBAConfig(**base_kw), device=dev)
    m_src.crm_distill.steps_seen = 12345
    m_src.crm_distill.ema_val_rmse_thm = 0.08
    m_src.rad_distill.steps_seen = 6789
    m_src.rad_distill.ema_val_rmse_olr = 1.5
    m_src.atmos.q_p.fill_(5.0e-4)
    m_src.crm.q_p.fill_(5.0e-4)
    with torch.no_grad():
        for p in m_src.crm_distill.net.parameters():
            p.fill_(0.123)
            break
    src_first_w = next(iter(m_src.crm_distill.net.parameters())).detach().clone()

    with tempfile.TemporaryDirectory() as td:
        ckpt_path = Path(td) / "src_restart.pt"
        run_mod._save_restart_atomic(m_src, ckpt_path)

        # 1. Exact same grid -> preserves weights & steps_seen verbatim
        m_same = init_aoba_model(AOBAConfig(**base_kw), device=dev)
        run_mod._load_restart_into_model(m_same, ckpt_path, dev)
        assert m_same.crm_distill.steps_seen == 12345
        assert m_same.rad_distill.steps_seen == 6789
        assert torch.allclose(next(iter(m_same.crm_distill.net.parameters())), src_first_w)
        assert float(m_same.atmos.q_p.max()) > 1.0e-4

        # 2. Horizontal-only remap (glevel 1 -> 2, same 30 km z_top) -> warm weights, reset warmup schedule
        m_h = init_aoba_model(AOBAConfig(**{**base_kw, "glevel": 2}), device=dev)
        run_mod._load_restart_into_model(m_h, ckpt_path, dev)
        assert m_h.crm_distill.steps_seen == 0
        assert m_h.crm_distill.ema_val_rmse_thm >= 1.9
        assert m_h.rad_distill.steps_seen == 0
        assert torch.allclose(next(iter(m_h.crm_distill.net.parameters())), src_first_w)

        # 3. Vertical-grid remap (30 km -> 45 km) -> fresh weights, steps_seen=0, zeroed q_p
        m_v = init_aoba_model(AOBAConfig(**{**base_kw, "z_top": 45000.0, "z_sponge_base": 36000.0}), device=dev)
        init_v_w = next(iter(m_v.crm_distill.net.parameters())).detach().clone()
        run_mod._load_restart_into_model(m_v, ckpt_path, dev)
        assert m_v.crm_distill.steps_seen == 0
        assert m_v.rad_distill.steps_seen == 0
        assert torch.allclose(next(iter(m_v.crm_distill.net.parameters())), init_v_w)
        assert float(m_v.atmos.q_p.abs().max()) == 0.0
        assert float(m_v.crm.q_p.abs().max()) == 0.0

    print("  [PASS] Restart grid-remap OSSP reset (same-grid preserve / h-remap re-warmup / v-remap full reset & q_p zero)")


def test_continual_learning_adaptive_lr_and_weight_decay() -> None:
    """Verify selective 2D weight decay and adaptive warmup/steady/OOD LR on CRM & Rad students."""
    from aoba.crm_self_distill import (
        init_crm_self_distill_state,
        init_rad_self_distill_state,
        _set_optimizer_lr,
    )

    devices = [torch.device("cpu")] + ([torch.device("mps")] if torch.backends.mps.is_available() else [])
    for dev in devices:
        crm_sd = init_crm_self_distill_state(n_cells=42, nz=16, device=dev, hidden_dim=32, replay_size=256)
        rad_sd = init_rad_self_distill_state(n_cells=42, nz=16, device=dev, hidden_dim=32, replay_size=256)
        for st in (crm_sd, rad_sd):
            pgs = st.optimizer.param_groups
            exp_n = 2
            assert len(pgs) == exp_n
            assert abs(pgs[0]["weight_decay"] - 1.0e-4) < 1.0e-9
            assert pgs[1]["weight_decay"] == 0.0
            assert all(p.ndim >= 2 for p in pgs[0]["params"])
            assert all(p.ndim < 2 for p in pgs[1]["params"])
            # Test in-place LR transition (warmup -> steady -> OOD boost)
            st._last_lr = _set_optimizer_lr(st.optimizer, 0.2 * st.base_lr, st._last_lr)
            cur0 = float(pgs[0]["lr"].item() if isinstance(pgs[0]["lr"], torch.Tensor) else pgs[0]["lr"])
            assert abs(cur0 - 0.2 * st.base_lr) < 1.0e-9
            st._last_lr = _set_optimizer_lr(st.optimizer, st.base_lr, st._last_lr)
            cur1 = float(pgs[0]["lr"].item() if isinstance(pgs[0]["lr"], torch.Tensor) else pgs[0]["lr"])
            assert abs(cur1 - st.base_lr) < 1.0e-9

        # Verify weight decay shrinks bloated 2D weights under zero-gradient continual steps
        with torch.no_grad():
            for p in crm_sd.optimizer.param_groups[0]["params"]:
                p.mul_(10.0)
        w0 = sum(float(p.float().pow(2).sum().item()) for p in crm_sd.optimizer.param_groups[0]["params"]) ** 0.5
        for _ in range(50):
            crm_sd.optimizer.zero_grad()
            for p in crm_sd.net.parameters():
                p.grad = torch.zeros_like(p)
            crm_sd.optimizer.step()
        w1 = sum(float(p.float().pow(2).sum().item()) for p in crm_sd.optimizer.param_groups[0]["params"]) ** 0.5
        assert w1 < w0 * 0.999995, f"2D weight decay failed to shrink bloated weights on {dev}: {w0:.6f} -> {w1:.6f}"
    print("  [PASS] Continual-learning selective 2D weight decay & adaptive LR (CPU & MPS)")


def test_scvt_convective_memory_advection_and_plume_anvil_parity() -> None:
    """Verify SCVT steering-wind advection of M_org and plume scan Metal autograd parity."""
    from aoba.crm_self_distill import (
        _EntrainingPlumeScanFn,
        advect_convective_memory_scvt,
        get_convective_memory_features,
        init_crm_self_distill_state,
        update_convective_memory,
    )
    from aoba.kernels import can_use_autograd_metal
    from aoba.scvt_mesh import build_scvt_mesh, project_cell_vectors_to_edges

    mesh = build_scvt_mesh(glevel=2, n_lloyd_iter=4, use_earth2014=False, device="cpu")
    nc = mesh.n_cells
    nz = 16
    st = init_crm_self_distill_state(n_cells=nc, nz=nz, device=torch.device("cpu"))
    z_w = torch.linspace(0.0, 16000.0, nz + 1).unsqueeze(-1).expand(nz + 1, nc)
    z_c = 0.5 * (z_w[:-1] + z_w[1:])
    dz_c = (z_w[1:] - z_w[:-1])

    u_cell = torch.full((nz, nc), 12.0)
    v_cell = torch.zeros((nz, nc))
    u_edge = project_cell_vectors_to_edges(mesh, u_cell, v_cell)

    # 1. Uniform field preservation & light-drizzle threshold
    buoy = torch.full((nc,), 1.0e-3)
    st.mem_prec_fast = torch.full((nc,), 5.0)
    st.mem_prec_slow = torch.full((nc,), 5.0)
    advect_convective_memory_scvt(st, mesh, u_edge, z_c, dz_c, dt=720.0)
    assert float((st.mem_prec_fast - 5.0).abs().max()) < 1.0e-6
    assert float((st.mem_prec_slow - 5.0).abs().max()) < 1.0e-6

    # Drizzle (2.0 mm/d <= 2.5 mm/d) produces zero source; 18 mm/d populates cols 0..1
    st.mem_prec_fast.zero_()
    st.mem_prec_slow.zero_()
    update_convective_memory(st, torch.full((nc,), 2.0), buoy, dt=720.0)
    f_driz = get_convective_memory_features(st, buoy)
    assert float(f_driz[:, :2].abs().max()) < 1.0e-7

    # 2. Equatorial Gaussian anomaly translates eastward with monotonic min/max bounds
    d_lat = mesh.lat_cell
    d_lon = ((mesh.lon_cell + torch.pi) % (2.0 * torch.pi)) - torch.pi
    pulse = 20.0 * torch.exp(-((d_lat / 0.35) ** 2 + (d_lon / 0.35) ** 2))
    st.mem_prec_fast.copy_(pulse)
    st.mem_prec_slow.copy_(pulse)
    lon_pre = float((st.mem_prec_slow * d_lon).sum() / torch.clamp(st.mem_prec_slow.sum(), min=1.0e-6))
    for _ in range(30):
        advect_convective_memory_scvt(st, mesh, u_edge, z_c, dz_c, dt=720.0)
    assert float(st.mem_prec_slow.min()) >= 0.0
    assert float(st.mem_prec_slow.max()) <= float(pulse.max()) + 1.0e-6
    lon_post = float((st.mem_prec_slow * d_lon).sum() / torch.clamp(st.mem_prec_slow.sum(), min=1.0e-6))
    assert lon_post > lon_pre + 0.03, f"Expected eastward shift: pre={lon_pre:.4f} post={lon_post:.4f}"
    f_org = get_convective_memory_features(st, buoy)
    assert float(f_org[:, 1].max()) > 0.1

    # 3. Finite-difference gradient check for parameter-free _EntrainingPlumeScanFn on MPS
    if torch.backends.mps.is_available():
        dev_m = torch.device("mps")
        nz_p, b_p = 12, 4
        m_up_c = torch.full((nz_p - 1, b_p), 50.0, device=dev_m, requires_grad=True)
        f_out_c = torch.full((nz_p - 1, b_p), 0.35, device=dev_m)
        f_sed_c = torch.full((b_p,), 0.60, device=dev_m)
        qn_c = torch.linspace(0.020, 0.002, nz_p, device=dev_m).unsqueeze(1).expand(nz_p, b_p).contiguous()
        th_l_c = torch.linspace(302.0, 340.0, nz_p, device=dev_m).unsqueeze(1).expand(nz_p, b_p).contiguous()
        ex_c = torch.linspace(1.0, 0.52, nz_p, device=dev_m).unsqueeze(1).expand(nz_p, b_p).contiguous()
        ex_i = (0.5 * (ex_c[:-1] + ex_c[1:])).contiguous()
        p_c = C.P_REF * torch.pow(ex_c, 3.5)
        dm_c = torch.full((nz_p, b_p), 600.0, device=dev_m)
        u_c = torch.linspace(-5.0, 12.0, nz_p, device=dev_m).unsqueeze(1).expand(nz_p, b_p).contiguous()
        v_c = torch.linspace(4.0, -8.0, nz_p, device=dev_m).unsqueeze(1).expand(nz_p, b_p).contiguous()
        if can_use_autograd_metal(m_up_c):
            fq_d, fq_u, hp, fup, fvp, qop, qip, dqd = _EntrainingPlumeScanFn.apply(
                m_up_c, f_out_c, f_sed_c, qn_c, th_l_c, ex_c, ex_i, p_c, dm_c, u_c, v_c,
            )
            loss = (
                fq_d.sum() + 0.5 * fq_u.sum() + 1e-3 * hp.sum()
                + 1e-2 * fup.sum() + 1e-2 * fvp.sum()
                + 1e3 * qop.sum() + 1e3 * qip.sum() + 1e2 * dqd.sum()
            )
            loss.backward()
            assert m_up_c.grad is not None and torch.isfinite(m_up_c.grad).all()
            # eps=5e-2 (0.1% of m_up=50) avoids float32 ULP quantization on loss ~ 1e4
            eps = 5.0e-2
            with torch.no_grad():
                m_p = m_up_c.detach().clone(); m_p[3, 1] += eps
                m_n = m_up_c.detach().clone(); m_n[3, 1] -= eps
                o_p = _EntrainingPlumeScanFn.apply(m_p, f_out_c, f_sed_c, qn_c, th_l_c, ex_c, ex_i, p_c, dm_c, u_c, v_c)
                o_n = _EntrainingPlumeScanFn.apply(m_n, f_out_c, f_sed_c, qn_c, th_l_c, ex_c, ex_i, p_c, dm_c, u_c, v_c)
                lp = (
                    o_p[0].sum() + 0.5 * o_p[1].sum() + 1e-3 * o_p[2].sum()
                    + 1e-2 * o_p[3].sum() + 1e-2 * o_p[4].sum()
                    + 1e3 * o_p[5].sum() + 1e3 * o_p[6].sum() + 1e2 * o_p[7].sum()
                )
                ln = (
                    o_n[0].sum() + 0.5 * o_n[1].sum() + 1e-3 * o_n[2].sum()
                    + 1e-2 * o_n[3].sum() + 1e-2 * o_n[4].sum()
                    + 1e3 * o_n[5].sum() + 1e3 * o_n[6].sum() + 1e2 * o_n[7].sum()
                )
                fd = float((lp - ln) / (2.0 * eps))
                ad = float(m_up_c.grad[3, 1])
                assert abs(fd - ad) / max(abs(fd), 1.0) < 5.0e-2, f"FD={fd} AD={ad}"


def test_reconstruct_student_crm_w_non_divisible_mps_and_cpu() -> None:
    from aoba.crm_self_distill import reconstruct_student_crm_w

    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    for dev in devs:
        nz, ns = 16, 4
        for (ny_t, nx_t), (ny_w, nx_w) in [((1, 8), (1, 32)), ((1, 6), (1, 16)), ((1, 32), (1, 8))]:
            w_cur = torch.zeros((nz + 1, ns, ny_w, nx_w), device=dev)
            qc = torch.full((nz, ns, ny_w, nx_w), 2.0e-4, device=dev)
            qi = torch.zeros((nz, ns, ny_w, nx_w), device=dev)
            qp = torch.zeros((nz, ns, ny_w, nx_w), device=dev)
            rain = torch.linspace(0.0, 2.0e-4, ns * ny_t * nx_t, device=dev).reshape(ns, ny_t, nx_t)
            snow = torch.zeros_like(rain)
            buoy = torch.full((ns,), 5.0e-4, device=dev)
            z_c = torch.linspace(50.0, 22000.0, nz, device=dev).unsqueeze(1).expand(nz, ns)
            out = reconstruct_student_crm_w(w_cur, qc, qi, qp, rain, snow, buoy, z_c, dt=600.0)
            assert out.shape == (nz + 1, ns, ny_w, nx_w)
            assert torch.isfinite(out).all()


def test_mps_monthly_accumulator_no_storage_aliasing() -> None:
    src_dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
    acc_dev = torch.device("cpu") if src_dev.type == "mps" else torch.device("cpu")
    live = torch.full((64, 1024), 33.88, device=src_dev, dtype=torch.float32)
    snapshot = live.detach().cpu().clone()

    acc = torch.empty(live.shape, dtype=live.dtype, device=acc_dev)
    acc.copy_(live.detach())
    for _ in range(5):
        acc += live.detach().to(acc_dev)

    assert torch.equal(live.detach().cpu(), snapshot)
    assert float((acc[0, 0] / 6.0 - snapshot[0, 0]).abs().item()) < 1.0e-4


def test_ema_head_inplace_update_no_stale_cache() -> None:
    """Verify in-place `_update_ema_weights` never leaves stale output-head predictions in CRM or Rad students."""
    import copy
    from aoba.crm_self_distill import (
        RadSelfDistillNet,
        _update_ema_weights,
        init_crm_self_distill_state,
        init_rad_self_distill_state,
        predict_rad_student_columns,
        predict_student_columns,
    )

    torch.manual_seed(42)
    nz, n_col = 16, 8
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))

    for dev in devs:
        # 1. Convective student: forward pass -> in-place EMA head update -> verify exact match with fresh copy
        crm_st = init_crm_self_distill_state(n_col, nz, dev, stride=2, warmup_steps=2, dwell_steps=2, hidden_dim=32)
        crm_st.steps_seen = 10
        x_c = torch.randn(n_col, crm_st.net.d_in, device=dev) * 0.2
        rho_d = torch.linspace(1.2, 0.1, nz, device=dev).unsqueeze(1).expand(nz, n_col).clone()
        dz_c = torch.full((nz, n_col), 500.0, device=dev)
        exner = torch.linspace(1.0, 0.4, nz, device=dev).unsqueeze(1).expand(nz, n_col).clone()
        temp_sfc = torch.full((n_col,), 295.0, device=dev)
        thm = torch.linspace(295.0, 500.0, nz, device=dev).unsqueeze(1).expand(nz, n_col).clone()
        qn = torch.full((nz, n_col), 5.0e-3, device=dev)
        qp = torch.zeros((nz, n_col), device=dev)
        qc = torch.full((nz, n_col), 1.0e-4, device=dev)
        qi = torch.zeros((nz, n_col), device=dev)
        u = torch.zeros((nz, n_col), device=dev)
        v = torch.zeros((nz, n_col), device=dev)
        z4 = torch.zeros(n_col, device=dev)

        _ = predict_student_columns(
            crm_st, x_c, rho_d, dz_c, exner, temp_sfc, thm, qn, qp, qc, qi, u, v, z4, z4, z4, z4, dt=600.0,
            use_cuda_graph=False,
        )
        with torch.no_grad():
            crm_st.net.head_a.weight.add_(0.25)
            crm_st.net.head_a.bias.add_(0.15)
            crm_st.net.head_b.weight.add_(-0.20)
            crm_st.net.head_b.bias.add_(-0.10)
        _update_ema_weights(crm_st.ema_net, crm_st.net, decay=0.0)
        out_crm_updated, _ = predict_student_columns(
            crm_st, x_c, rho_d, dz_c, exner, temp_sfc, thm, qn, qp, qc, qi, u, v, z4, z4, z4, z4, dt=600.0,
            use_cuda_graph=False,
        )
        crm_fresh = copy.deepcopy(crm_st)
        out_crm_fresh, _ = predict_student_columns(
            crm_fresh, x_c, rho_d, dz_c, exner, temp_sfc, thm, qn, qp, qc, qi, u, v, z4, z4, z4, z4, dt=600.0,
            use_cuda_graph=False,
        )
        diff_thm = float((out_crm_updated["theta_m"] - out_crm_fresh["theta_m"]).abs().max().item())
        assert diff_thm < 1.0e-5, f"CRM EMA head stale on {dev}: {diff_thm}"

        # 2. Radiation student: forward pass -> in-place EMA head update -> verify exact match with fresh copy
        rad_st = init_rad_self_distill_state(n_col, nz, dev, stride=2, warmup_steps=2, dwell_steps=2, hidden_dim=32)
        rad_st.steps_seen = 10
        assert isinstance(rad_st.net, RadSelfDistillNet)
        x_r = torch.randn(n_col, rad_st.net.d_in, device=dev) * 0.2
        cp_l = torch.full((nz, n_col), 5.0e5, device=dev)
        s_inc = torch.full((n_col,), 500.0, device=dev)
        alb = torch.full((n_col,), 0.15, device=dev)
        em = torch.ones(n_col, device=dev)
        mu0 = torch.full((n_col,), 0.5, device=dev)

        _ = predict_rad_student_columns(
            rad_st, x_r, cp_l, s_inc, alb, alb, alb, alb, em, temp_sfc, mu0=mu0, use_cuda_graph=False,
        )
        with torch.no_grad():
            rad_st.net.head_a.weight.add_(0.35)
            rad_st.net.head_a.bias.add_(0.25)
            rad_st.net.head_b.weight.add_(-0.30)
            rad_st.net.head_b.bias.add_(-0.20)
        _update_ema_weights(rad_st.ema_net, rad_st.net, decay=0.0)
        out_rad_updated, _ = predict_rad_student_columns(
            rad_st, x_r, cp_l, s_inc, alb, alb, alb, alb, em, temp_sfc, mu0=mu0, use_cuda_graph=False,
        )
        rad_fresh = copy.deepcopy(rad_st)
        out_rad_fresh, _ = predict_rad_student_columns(
            rad_fresh, x_r, cp_l, s_inc, alb, alb, alb, alb, em, temp_sfc, mu0=mu0, use_cuda_graph=False,
        )
        diff_olr = float((out_rad_updated["olr"] - out_rad_fresh["olr"]).abs().max().item())
        assert diff_olr < 1.0e-4, f"Rad EMA head stale on {dev}: {diff_olr}"


def test_ossp_learnable_closure_prior_grads_and_mps_parity() -> None:
    """Verify bounded ML-learned closure priors, gradients, scan adjoints, and CPU/MPS parity."""
    from aoba.crm_self_distill import (
        CRMSelfDistillNet,
        RadSelfDistillNet,
        _EntrainingPlumeScanFn,
        _SubcloudEvapScanFn,
        _build_continual_adamw,
        apply_exact_conservation_closure,
        apply_exact_rad_conservation_closure,
    )
    from aoba.vertical_grid import build_vertical_grid

    nz, n = 24, 4
    vgrid = build_vertical_grid(nz=nz, z_top=22000.0, device="cpu")
    z = vgrid.zeta_c.to(torch.float32)
    dz_c = vgrid.dzeta_c.to(torch.float32).unsqueeze(1).expand(nz, n).clone()
    t_env = torch.clamp(300.0 - 6.5e-3 * z, min=195.0)
    p_prof = C.P_REF * torch.pow(t_env / 300.0, C.GRAVITY / (C.R_D * 6.5e-3))
    exner = torch.pow(p_prof / C.P_REF, C.KAPPA_D).unsqueeze(1).expand(nz, n).clone()
    rho_d = (p_prof / (C.R_D * t_env)).unsqueeze(1).expand(nz, n).clone()
    qs = 0.622 * (611.2 * torch.exp(17.67 * (t_env - 273.15) / (t_env - 29.65))) / p_prof
    rh_prof = torch.where(torch.arange(nz) < 6, torch.full((nz,), 0.72), torch.full((nz,), 1.18))
    qn = (rh_prof * qs).clamp(min=1.0e-5, max=0.025).unsqueeze(1).expand(nz, n).clone()
    qc = torch.zeros_like(qn)
    qi = torch.zeros_like(qn)
    qp = torch.full_like(qn, 8.0e-5)
    thm = (t_env.unsqueeze(1).expand(nz, n) * (1.0 + C.RV_OVER_RD * qn)) / torch.clamp(exner, min=0.005)
    u = torch.full_like(qn, -4.0)
    v = torch.full_like(qn, 1.5)
    temp_sfc = torch.full((n,), 300.0)
    shf = torch.full((n,), 35.0)
    evap = torch.full((n,), 5.0e-5)
    tau_x = torch.full((n,), -0.05)
    tau_y = torch.full((n,), 0.01)
    buoy_sfc = torch.full((n,), 8.0e-4)
    m_org = torch.full((n,), 0.4)
    dt = 720.0

    # 1. All three OSSP surrogates are strictly closure-free (zero arbitrary closure params)
    torch.manual_seed(42)
    crm_net = CRMSelfDistillNet(nz=nz, hidden_dim=32)
    rad_net = RadSelfDistillNet(nz=nz, hidden_dim=32)
    assert not hasattr(crm_net, "closure_raw")
    assert not hasattr(crm_net, "closure_init_raw")
    assert not hasattr(crm_net, "clos_mod")
    assert not hasattr(rad_net, "closure_raw")
    assert not hasattr(rad_net, "closure_init_raw")

    # 2. Non-zero finite gradients through pure conservation-only CRM & Rad closures
    x_c = torch.randn(n, crm_net.d_in)
    pa, sa, _, _, _ = crm_net.forward_with_latent(x_c)
    out_g = apply_exact_conservation_closure(
        pa, sa, rho_d, dz_c, exner, temp_sfc, thm, qn, qp, qc, qi, u, v,
        shf, evap, tau_x, tau_y, dt, buoy_flux_sfc=buoy_sfc, m_org=m_org,
    )
    loss_c = (
        out_g["theta_m"].square().mean()
        + 1.0e4 * out_g["q_c"].square().mean()
        + 1.0e4 * out_g["q_i"].square().mean()
        + 1.0e6 * out_g["precip_rain"].square().mean()
        + out_g["f_cld"].square().mean()
    )
    loss_c.backward()
    assert crm_net.head_a.weight.grad is not None and torch.isfinite(crm_net.head_a.weight.grad).all()
    assert float(crm_net.head_a.weight.grad.abs().sum()) > 0.0

    cp_layer = C.CP_D * rho_d * dz_c
    s_inc = torch.full((n,), 600.0)
    alb = torch.full((n,), 0.45)
    em = torch.full((n,), 0.96)
    mu0 = torch.tensor([0.02, 0.25, 0.65, 0.95])
    x_r = torch.randn(n, rad_net.d_in)
    qa, sra, _, _ = rad_net(x_r)
    sra_act = sra.clone()
    sra_act[:, :4] = sra_act[:, :4] + 2.5
    out_rg = apply_exact_rad_conservation_closure(
        qa, sra_act, cp_layer, s_inc, alb, alb, alb, alb, em, temp_sfc,
        mu0=mu0,
    )
    loss_r = (
        1.0e8 * out_rg["q_rad"].square().mean()
        + out_rg["olr"].square().mean()
        + out_rg["lw_dn"].square().mean()
        + out_rg["sw1_dir"].square().mean()
        + out_rg["sw2_dir"].square().mean()
    )
    loss_r.backward()
    assert rad_net.head_a.weight.grad is not None and torch.isfinite(rad_net.head_a.weight.grad).all()
    assert float(rad_net.head_a.weight.grad.abs().sum()) > 0.0

    # 3. CPU vs MPS parity under random logits + exact conservation
    with torch.no_grad():
        rp_in = torch.randn(n, 10, nz) * 0.5
        rs_in = torch.randn(n, 3) * 0.5
        rq_in = torch.randn(n, nz) * 2.0
        rsc_in = torch.randn(n, 7) * 0.5

    out_cpu = apply_exact_conservation_closure(
        rp_in, rs_in, rho_d, dz_c, exner, temp_sfc, thm, qn, qp, qc, qi, u, v,
        shf, evap, tau_x, tau_y, dt, buoy_flux_sfc=buoy_sfc, m_org=m_org,
    )
    dm = rho_d * dz_c
    p_tot_m = (out_cpu["precip_rain"] + out_cpu["precip_snow"]) * dt
    assert torch.allclose(
        (dm * (out_cpu["q_n"] - qn)).sum(dim=0) + (dm * (out_cpu["q_p"] - qp)).sum(dim=0) + p_tot_m,
        evap * dt, rtol=1e-4, atol=1e-4,
    )
    out_rcpu = apply_exact_rad_conservation_closure(
        rq_in, rsc_in, cp_layer, s_inc, alb, alb, alb, alb, em, temp_sfc,
        mu0=mu0,
    )
    f_sw_net = (1.0 - alb) * (out_rcpu["sw1_dir"] + out_rcpu["sw1_dif"] + out_rcpu["sw2_dir"] + out_rcpu["sw2_dif"])
    eb_sfc = C.STEFAN_BOLTZMANN * (temp_sfc ** 4)
    f_lw_net = em * (out_rcpu["lw_dn"] - eb_sfc)
    assert torch.allclose(
        (cp_layer * out_rcpu["q_rad"]).sum(dim=0),
        (out_rcpu["asr"] - out_rcpu["olr"]) - (f_sw_net + f_lw_net),
        rtol=1e-4, atol=1e-2,
    )

    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        out_mps = apply_exact_conservation_closure(
            rp_in.to(dev), rs_in.to(dev), rho_d.to(dev), dz_c.to(dev), exner.to(dev),
            temp_sfc.to(dev), thm.to(dev), qn.to(dev), qp.to(dev), qc.to(dev), qi.to(dev),
            u.to(dev), v.to(dev), shf.to(dev), evap.to(dev), tau_x.to(dev), tau_y.to(dev),
            dt, buoy_flux_sfc=buoy_sfc.to(dev), m_org=m_org.to(dev),
        )
        for k in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "f_cld", "precip_rain", "precip_snow", "f_prec"):
            assert torch.allclose(out_mps[k].cpu(), out_cpu[k], rtol=1e-4, atol=1e-4), f"CRM MPS mismatch: {k}"

        out_rmps = apply_exact_rad_conservation_closure(
            rq_in.to(dev), rsc_in.to(dev), cp_layer.to(dev), s_inc.to(dev),
            alb.to(dev), alb.to(dev), alb.to(dev), alb.to(dev), em.to(dev), temp_sfc.to(dev),
            mu0=mu0.to(dev),
        )
        for k in ("q_rad", "sw1_dir", "sw1_dif", "sw2_dir", "sw2_dif", "lw_dn", "olr", "asr"):
            assert torch.allclose(out_rmps[k].cpu(), out_rcpu[k], rtol=1e-4, atol=1e-3), f"Rad MPS mismatch: {k}"

        # 4. Scan backward finite-difference checks on MPS
        K_s, B_s = 12, 3
        ex_s = torch.linspace(1.0, 0.62, K_s + 1, device=dev).unsqueeze(1).expand(K_s + 1, B_s).contiguous()
        ex_i = 0.5 * (ex_s[:-1] + ex_s[1:])
        p_s = C.P_REF * torch.pow(ex_s, 3.5)
        dm_s = torch.full((K_s + 1, B_s), 500.0, device=dev)
        m_up_s = torch.full((K_s, B_s), 55.0, device=dev, requires_grad=True)
        f_out_s = torch.full((K_s, B_s), 0.35, device=dev, requires_grad=True)
        f_sed_s = torch.full((B_s,), 0.55, device=dev, requires_grad=True)
        qn_s = torch.linspace(0.018, 0.002, K_s + 1, device=dev).unsqueeze(1).expand(K_s + 1, B_s).contiguous()
        th_l_s = torch.linspace(300.0, 322.0, K_s + 1, device=dev).unsqueeze(1).expand(K_s + 1, B_s).contiguous()
        u_s = torch.linspace(-6.0, 14.0, K_s + 1, device=dev).unsqueeze(1).expand(K_s + 1, B_s).contiguous()
        v_s = torch.linspace(5.0, -9.0, K_s + 1, device=dev).unsqueeze(1).expand(K_s + 1, B_s).contiguous()

        def _plume_obj(mu, fo, fs):
            o = _EntrainingPlumeScanFn.apply(mu, fo, fs, qn_s, th_l_s, ex_s, ex_i, p_s, dm_s, u_s, v_s)
            return (
                1e3 * o[5].sum() + 1e3 * o[6].sum() + 1e2 * o[7].sum()
                + 1e-4 * o[2].sum() + 1e-2 * o[3].sum() + 1e-2 * o[4].sum() + 1e1 * o[0].sum()
            )

        _plume_obj(m_up_s, f_out_s, f_sed_s).backward()
        for nm, ten, eps, slot, idx_t in (
            ("m_up", m_up_s, 1e-2, 0, (4, 0)),
            ("f_out", f_out_s, 1e-3, 1, (4, 0)),
            ("f_sed", f_sed_s, 1e-3, 2, (0,)),
        ):
            assert ten.grad is not None and torch.isfinite(ten.grad).all(), f"Non-finite grad for {nm}"
            p_p = ten.detach().clone(); p_p[idx_t] += eps
            p_m = ten.detach().clone(); p_m[idx_t] -= eps
            args_p = [m_up_s.detach(), f_out_s.detach(), f_sed_s.detach()]
            args_m = [m_up_s.detach(), f_out_s.detach(), f_sed_s.detach()]
            args_p[slot] = p_p; args_m[slot] = p_m
            with torch.no_grad():
                fd = float((_plume_obj(*args_p) - _plume_obj(*args_m)).item()) / (2.0 * eps)
            ana = float(ten.grad[idx_t].item())
            if abs(fd) > 1e-4 or abs(ana) > 1e-4:
                assert abs(ana - fd) <= 5e-3 * max(abs(fd), abs(ana), 1.0), f"Plume FD mismatch for {nm}: ana={ana}, fd={fd}"

        pf_e = torch.full((K_s, B_s), 0.15, device=dev, requires_grad=True)
        pfi_e = torch.full((K_s, B_s), 0.06, device=dev, requires_grad=True)
        we_e = torch.full((K_s, B_s), 0.25, device=dev, requires_grad=True)
        tb_e = torch.linspace(290.0, 250.0, K_s, device=dev).unsqueeze(1).expand(K_s, B_s).contiguous().requires_grad_(True)
        dm_e = torch.full((K_s, B_s), 400.0, device=dev)
        dq_e, dt_e, pt_e, mi_e = _SubcloudEvapScanFn.apply(pf_e, pfi_e, we_e, tb_e, dm_e)
        (1e4 * dq_e.sum() + 1e1 * dt_e.sum() + 1e1 * pt_e.sum() + 1e1 * mi_e.sum()).backward()
        for nm, ten, eps, slot in (("p_fall", pf_e, 1e-3, 0), ("p_fall_ice", pfi_e, 1e-3, 1), ("w_evap", we_e, 1e-3, 2), ("t_base", tb_e, 5e-2, 3)):
            assert ten.grad is not None and torch.isfinite(ten.grad).all(), f"Non-finite evap grad for {nm}"
            p_p = ten.detach().clone(); p_p[4, 0] += eps
            p_m = ten.detach().clone(); p_m[4, 0] -= eps
            args_p = [pf_e.detach(), pfi_e.detach(), we_e.detach(), tb_e.detach()]
            args_m = [pf_e.detach(), pfi_e.detach(), we_e.detach(), tb_e.detach()]
            args_p[slot] = p_p; args_m[slot] = p_m
            with torch.no_grad():
                dp, dtp, pt_p, mi_p = _SubcloudEvapScanFn.apply(*args_p, dm_e)
                dmv, dtm, pt_m, mi_m = _SubcloudEvapScanFn.apply(*args_m, dm_e)
                fd = float(((1e4 * dp.sum() + 1e1 * dtp.sum() + 1e1 * pt_p.sum() + 1e1 * mi_p.sum()) - (1e4 * dmv.sum() + 1e1 * dtm.sum() + 1e1 * pt_m.sum() + 1e1 * mi_m.sum())).item()) / (2.0 * eps)
            ana = float(ten.grad[4, 0].item())
            if abs(fd) > 1e-4 or abs(ana) > 1e-4:
                assert abs(ana - fd) <= 5e-3 * max(abs(fd), abs(ana), 1.0), f"Evap FD mismatch for {nm}: ana={ana}, fd={fd}"


def test_phase1_res_seen_ood_and_telemetry_unfreeze() -> None:
    """Verify exact Vitter res_seen round-trip, OOD teacher selection, and grad_updates telemetry sync."""
    from aoba.crm_self_distill import (
        GPUReplayBuffer,
        GPURadReplayBuffer,
        init_crm_self_distill_state,
        select_teacher_indices,
    )

    dev = torch.device("cpu")
    # 1. Exact res_seen counter & state_dict round-trip on CRM & Rad replay buffers
    crm_buf = GPUReplayBuffer(capacity=64, nz=8, device=dev)
    rad_buf = GPURadReplayBuffer(capacity=64, nz=8, device=dev)
    for _ in range(10):
        crm_buf.push(
            torch.randn(16, crm_buf.d_in),
            torch.randn(16, 10, 8),
            torch.randn(16, 7),
            torch.randn(16, 8, 8),
            torch.randn(16, 3),
        )
        rad_buf.push(
            torch.randn(16, rad_buf.d_in),
            torch.randn(16, 8),
            torch.randn(16, 8),
            torch.randn(16, 8),
            torch.randn(16, 7),
        )
    # 16 samples/step -> n_ring=12, n_res=4 -> res_seen = 40 (NOT total_seen = 160!)
    assert crm_buf.res_seen == 40 and crm_buf.total_seen == 160
    assert rad_buf.res_seen == 40 and rad_buf.total_seen == 160
    crm_buf2 = GPUReplayBuffer(capacity=64, nz=8, device=dev)
    assert crm_buf2.load_state_dict(crm_buf.state_dict())
    assert crm_buf2.res_seen == 40
    rad_buf2 = GPURadReplayBuffer(capacity=64, nz=8, device=dev)
    assert rad_buf2.load_state_dict(rad_buf.state_dict())
    assert rad_buf2.res_seen == 40

    # 2. OOD active-learning teacher selection is re-enabled and updates last_n_base consistently
    st = init_crm_self_distill_state(n_cells=240, nz=8, device=dev, stride=5, warmup_steps=10, dwell_steps=48, hidden_dim=32, replay_size=256)
    st.steps_seen = 200
    st.last_uncertainty = torch.arange(240, dtype=torch.float32)
    t_idx, s_idx = select_teacher_indices(st)
    assert t_idx is not None and s_idx is not None
    n_t = int(t_idx.numel())
    n_ood_exp = max(1, n_t // 6)
    assert st.last_n_base == n_t - n_ood_exp
    # Top uncertainty cells must appear in teacher_idx (minus any already in base cohorts)
    t_set = set(t_idx.tolist())
    assert len(t_set) == n_t
    assert max(t_set) >= 235
    # Verify ood_bucket triggers refresh before full dwell_steps
    st.last_uncertainty[5] = 1.0e6
    st.steps_seen = 200 + 12
    t_idx2, _ = select_teacher_indices(st)
    assert 5 in set(t_idx2.tolist())


def test_v58_subsaturated_stochastic_conditional_mean_unbiasedness() -> None:
    """Verify smooth logistic subgrid condensation + strictly proper MSE learns unbiased E[Y|X]."""
    from aoba.crm_self_distill import (
        CRM_DISTILL_CLOSURE_VERSION,
        _compute_distill_loss,
        apply_exact_conservation_closure,
    )

    assert CRM_DISTILL_CLOSURE_VERSION == 76
    torch.manual_seed(123)
    nz, b = 12, 256
    dt = 720.0
    z = torch.linspace(200.0, 11200.0, nz)
    dz = torch.full((nz, b), 1000.0)
    t_env = torch.clamp(298.0 - 6.5e-3 * z, min=215.0)
    p_prof = C.P_REF * torch.pow(t_env / 298.0, C.GRAVITY / (C.R_D * 6.5e-3))
    ex = torch.pow(p_prof / C.P_REF, C.KAPPA_D).unsqueeze(1).expand(nz, b).contiguous()
    rho = (p_prof / (C.R_D * t_env)).unsqueeze(1).expand(nz, b).contiguous()
    es = 611.2 * torch.exp(17.67 * (t_env - C.T_FREEZE) / (t_env - 29.65))
    qs = (C.EPS_WATER * es / (p_prof - es)).unsqueeze(1).expand(nz, b).contiguous()
    # Grid-mean RH = 0.78 everywhere (below dead-ReLU threshold of v57 symmetric box PDF)
    qn = 0.78 * qs
    qc = torch.zeros_like(qn)
    qi = torch.zeros_like(qn)
    qp = torch.zeros_like(qn)
    u = torch.zeros_like(qn)
    v = torch.zeros_like(qn)
    thm = (t_env.unsqueeze(1).expand(nz, b) * (1.0 + C.RV_OVER_RD * qn)) / ex
    z_b = torch.zeros((b,))
    tsfc = torch.full((b,), 298.0)

    # Bimodal water- and enthalpy-conserving stochastic teacher at RH = 0.78:
    # 25% of realizations convect & rain while 75% remain cloud-free.
    is_conv = torch.rand((b,)) < 0.25
    dm = rho * dz
    with torch.no_grad():
        rp_tea = torch.zeros((b, 10, nz))
        rp_tea[:, 0, :] = -10.0  # minimal subcloud evaporation in convecting cores
        rp_tea[:, 1, :] = -20.0
        rp_tea[:, 2, :] = -0.5
        rp_tea[:, 3, :] = -20.0
        rp_tea[:, 7, :] = -20.0
        rp_tea[is_conv, 1, :] = -1.5
        rp_tea[is_conv, 3, :] = 0.5
        rp_tea[is_conv, 7, :] = 1.0
        rs_tea = torch.zeros((b, 3))
        rs_tea[is_conv, 0] = 2.0   # brisk sedimentation
        rs_tea[is_conv, 2] = -0.8  # partial rainy area fraction
        out_tea = apply_exact_conservation_closure(
            rp_tea, rs_tea, rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, dt,
        )
        tgt_p = torch.stack(
            [
                out_tea["theta_m"], out_tea["q_n"], out_tea["q_p"], out_tea["q_c"],
                out_tea["q_i"], out_tea["u"], out_tea["v"], out_tea["f_cld"],
            ],
            dim=0,
        ).permute(2, 0, 1).contiguous()
        tgt_s = torch.stack([out_tea["precip_rain"], out_tea["precip_snow"], out_tea["f_prec"]], dim=1).contiguous()
    assert float((tgt_s[:, 0] * 86400.0).mean()) > 2.0
    assert float(((dm * tgt_p[:, 3, :].T).sum(dim=0) * 1.0e3).mean()) > 30.0

    # Optimize raw logits directly through v58 closure + strictly proper MSE loss
    rp = torch.zeros((1, 10, nz), requires_grad=False)
    rp_p = rp.clone()
    rp_p[:, 1, :] = -6.0
    rp_p[:, 3, :] = -1.5
    rp_p = rp_p.requires_grad_(True)
    rs_p = torch.zeros((1, 3), requires_grad=True)
    opt = torch.optim.Adam([rp_p, rs_p], lr=0.15)
    for _ in range(180):
        out = apply_exact_conservation_closure(
            rp_p.expand(b, -1, -1), rs_p.expand(b, -1),
            rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, dt,
        )
        loss, _, _ = _compute_distill_loss(
            None, None, tgt_p, tgt_s, ex, dt, dm=dm, pred_both={k: (torch.cat([val, val], dim=1) if val.ndim == 2 else torch.cat([val, val], dim=0)) for k, val in out.items()},
        )
        opt.zero_grad()
        loss.backward()
        opt.step()

    with torch.no_grad():
        out_f = apply_exact_conservation_closure(
            rp_p.expand(b, -1, -1), rs_p.expand(b, -1),
            rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, dt,
        )
        p_pred = float((out_f["precip_rain"] * 86400.0).mean())
        p_true = float((tgt_s[:, 0] * 86400.0).mean())
        lwp_pred = float(((dm * out_f["q_c"]).sum(dim=0) * 1.0e3).mean())
        lwp_true = float(((dm * tgt_p[:, 3, :].T).sum(dim=0) * 1.0e3).mean())
        assert abs(p_pred - p_true) < 0.6, f"Unbiased mean rain mismatch: pred={p_pred:.2f} true={p_true:.2f}"
        assert abs(lwp_pred - lwp_true) < 15.0, f"Unbiased mean LWP mismatch: pred={lwp_pred:.1f} true={lwp_true:.1f}"


def test_v58_high_top_k_top_crm_lid_and_galilean_momentum_stability() -> None:
    """Verify exact rigid-lid identity above k_top_crm, Galilean invariance, and 240-step stability."""
    from aoba.crm_self_distill import (
        CRM_DISTILL_CLOSURE_VERSION,
        apply_exact_conservation_closure,
    )

    assert CRM_DISTILL_CLOSURE_VERSION == 76
    nz, b, kl = 64, 4, 44
    z = torch.linspace(100.0, 82000.0, nz)
    dz = torch.full((nz, b), 82000.0 / nz)
    t_env = torch.where(z < 12000.0, 295.0 - 6.5e-3 * z, torch.full_like(z, 215.0))
    t_env = torch.where(z > 30000.0, torch.clamp(215.0 + 1.8e-3 * (z - 30000.0), max=270.0), t_env)
    ex = torch.clamp(torch.exp(-z / 24000.0), min=0.05).unsqueeze(1).expand(nz, b).contiguous()
    rho = (torch.exp(-z / 7500.0) * 1.2).unsqueeze(1).expand(nz, b).contiguous()
    qn = (torch.exp(-z / 3000.0) * 0.012).unsqueeze(1).expand(nz, b).contiguous()
    qc = torch.zeros_like(qn)
    qi = torch.zeros_like(qn)
    qp = torch.zeros_like(qn)
    thm = (t_env.unsqueeze(1).expand(nz, b) * (1.0 + C.RV_OVER_RD * qn)) / ex
    u0 = torch.linspace(-15.0, 15.0, nz).unsqueeze(1).expand(nz, b).clone()
    v0 = torch.linspace(10.0, -10.0, nz).unsqueeze(1).expand(nz, b).clone()
    z_b = torch.zeros((b,))
    tsfc = torch.full((b,), 295.0)
    torch.manual_seed(99)
    rp = torch.randn((b, 10, nz)) * 4.0
    rs = torch.randn((b, 3)) * 2.0

    # 1. Exact Galilean invariance on interior wind increments
    out_a = apply_exact_conservation_closure(
        rp, rs, rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u0, v0, z_b, z_b, z_b, z_b, 720.0, k_top_crm=kl,
    )
    out_b = apply_exact_conservation_closure(
        rp, rs, rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u0 + 40.0, v0 - 25.0, z_b, z_b, z_b, z_b, 720.0, k_top_crm=kl,
    )
    assert torch.allclose(out_b["u"] - (u0 + 40.0), out_a["u"] - u0, atol=1.0e-4)
    assert torch.allclose(out_b["v"] - (v0 - 25.0), out_a["v"] - v0, atol=1.0e-4)

    # 2. Exact rigid-lid identity for k >= k_top_crm (both CPU and MPS)
    for k_name, ref_t in (
        ("theta_m", thm), ("q_n", qn), ("q_p", qp), ("q_c", qc), ("q_i", qi), ("u", u0), ("v", v0),
    ):
        assert torch.equal(out_a[k_name][kl:], ref_t[kl:]), f"Lid identity broken for {k_name}"
    assert torch.equal(out_a["f_cld"][kl:], torch.zeros_like(qn[kl:]))

    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        out_m = apply_exact_conservation_closure(
            rp.to(dev), rs.to(dev), rho.to(dev), dz.to(dev), ex.to(dev), tsfc.to(dev),
            thm.to(dev), qn.to(dev), qp.to(dev), qc.to(dev), qi.to(dev),
            u0.to(dev), v0.to(dev), z_b.to(dev), z_b.to(dev), z_b.to(dev), z_b.to(dev),
            720.0, k_top_crm=kl,
        )
        for key in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "f_cld", "precip_rain", "precip_snow", "f_prec"):
            assert torch.allclose(out_m[key].cpu(), out_a[key], rtol=1.0e-4, atol=1.0e-4), f"MPS lid parity failed for {key}"

    # 3. 240-step autoregressive rollout under extreme logits: Discrete Maximum Principle bounds |u|, |v| <= 15
    u_cur, v_cur, thm_cur, qn_cur, qp_cur, qc_cur, qi_cur = u0.clone(), v0.clone(), thm.clone(), qn.clone(), qp.clone(), qc.clone(), qi.clone()
    for _ in range(240):
        o = apply_exact_conservation_closure(
            rp, rs, rho, dz, ex, tsfc, thm_cur, qn_cur, qp_cur, qc_cur, qi_cur,
            u_cur, v_cur, z_b, z_b, z_b, z_b, 720.0, k_top_crm=kl,
        )
        u_cur, v_cur = o["u"], o["v"]
        thm_cur, qn_cur, qp_cur, qc_cur, qi_cur = o["theta_m"], o["q_n"], o["q_p"], o["q_c"], o["q_i"]
    assert torch.isfinite(u_cur).all() and torch.isfinite(thm_cur).all()
    assert float(u_cur.abs().max()) <= 15.0 + 1.0e-4, f"Wind DMP violated: {float(u_cur.abs().max())}"
    assert float(v_cur.abs().max()) <= 10.0 + 1.0e-4, f"Meridional wind DMP violated: {float(v_cur.abs().max())}"
    assert torch.equal(thm_cur[kl:], thm[kl:])


def test_v59_stratospheric_no_cooling_and_theta_e_ceiling_parity() -> None:
    """Verify exact 0.0 K stratospheric drift below k_top_crm and active tropical troposphere ascent."""
    from aoba.crm_self_distill import (
        CRM_DISTILL_CLOSURE_VERSION,
        CRMSelfDistillNet,
        apply_exact_conservation_closure,
    )
    from aoba.vertical_grid import build_vertical_grid

    assert CRM_DISTILL_CLOSURE_VERSION == 76
    nz, b, kl = 64, 2, 44
    vg = build_vertical_grid(nz=nz, z_top=82000.0, device="cpu")
    z = vg.zeta_c.to(torch.float32)
    dz = vg.dzeta_c.to(torch.float32).unsqueeze(1).expand(nz, b).contiguous()

    # Col 0: Antarctica (cold, dry stratosphere), Col 1: Tropics (warm, humid PBL)
    t_env = torch.stack([
        torch.where(z <= 8500.0, torch.clamp(245.0 - 6.5e-3 * z, min=190.0), 195.0 + 2.2e-3 * (z - 8500.0)),
        torch.where(z <= 16500.0, torch.clamp(301.0 - 6.5e-3 * z, min=190.0), 195.0 + 2.2e-3 * (z - 16500.0)),
    ], dim=1)
    p_prof = C.P_REF * torch.exp(-z / 7400.0).unsqueeze(1).expand(nz, b).contiguous()
    ex = torch.pow(p_prof / C.P_REF, C.KAPPA_D)
    rho = p_prof / (C.R_D * t_env)
    es = C.E_TRIPLE * torch.exp(torch.clamp(17.67 * (t_env - C.T_FREEZE) / torch.clamp(t_env - 29.65, min=20.0), -25.0, 12.0))
    qs = torch.clamp(C.EPS_WATER * es / torch.clamp(p_prof - es, min=100.0), min=1.0e-7, max=0.04)
    rh = torch.stack([
        torch.where(z <= 8500.0, 0.70 * torch.exp(-z / 12000.0), torch.full_like(z, 0.02)),
        torch.where(z <= 16500.0, 0.82 * torch.exp(-z / 12000.0), torch.full_like(z, 0.02)),
    ], dim=1)
    qn0 = rh * qs
    qc0 = torch.zeros_like(qn0)
    qi0 = torch.zeros_like(qn0)
    qp0 = torch.zeros_like(qn0)
    thm0 = (t_env * (1.0 + C.RV_OVER_RD * qn0)) / ex
    u0 = torch.zeros_like(qn0)
    v0 = torch.zeros_like(qn0)
    z_b = torch.zeros((b,))
    tsfc = t_env[0].clone()

    torch.manual_seed(7)
    net = CRMSelfDistillNet(nz=nz, hidden_dim=64)
    with torch.no_grad():
        rp, rs, _, _ = net(torch.zeros((b, net.d_in)))
    # Also test extreme enthalpy/mass-flux logits across stratosphere
    rp_ext = rp.clone()
    rp_ext[:, 0, :] = 6.0
    rp_ext[:, 1, :] = 6.0

    # 1. CPU vs MPS parity
    out_c = apply_exact_conservation_closure(
        rp_ext, rs, rho, dz, ex, tsfc, thm0, qn0, qp0, qc0, qi0, u0, v0,
        z_b, z_b, z_b, z_b, 720.0, k_top_crm=kl,
    )
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        out_m = apply_exact_conservation_closure(
            rp_ext.to(dev), rs.to(dev), rho.to(dev), dz.to(dev), ex.to(dev), tsfc.to(dev),
            thm0.to(dev), qn0.to(dev), qp0.to(dev), qc0.to(dev), qi0.to(dev),
            u0.to(dev), v0.to(dev), z_b.to(dev), z_b.to(dev), z_b.to(dev), z_b.to(dev),
            720.0, k_top_crm=kl,
        )
        for key in ("theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v", "f_cld", "precip_rain", "precip_snow", "f_prec"):
            assert torch.allclose(out_m[key].cpu(), out_c[key], rtol=1.0e-4, atol=1.0e-4), f"MPS mismatch {key}"

    # 2. 120-step rollout with initialized CRMSelfDistillNet: exact 0.0 K stratospheric drift at k=36..43
    thm_c, qn_c, qp_c, qc_c, qi_c, u_c, v_c = thm0.clone(), qn0.clone(), qp0.clone(), qc0.clone(), qi0.clone(), u0.clone(), v0.clone()
    for _ in range(120):
        o = apply_exact_conservation_closure(
            rp_ext, rs, rho, dz, ex, tsfc, thm_c, qn_c, qp_c, qc_c, qi_c, u_c, v_c,
            z_b, z_b, z_b, z_b, 720.0, k_top_crm=kl,
        )
        thm_c, qn_c, qp_c, qc_c, qi_c, u_c, v_c = o["theta_m"], o["q_n"], o["q_p"], o["q_c"], o["q_i"], o["u"], o["v"]
    t_fin = (thm_c * ex) / (1.0 + C.RV_OVER_RD * torch.clamp(qn_c - qc_c - qi_c, min=0.0))
    dt_strat = (t_fin[36:kl] - t_env[36:kl]).abs()
    assert torch.equal(thm_c[36:kl], thm0[36:kl]), "Stratospheric theta_m drifted below lid"
    assert float(dt_strat.max()) < 1.0e-4, f"Stratospheric drift detected below lid: {float(dt_strat.max()):.4e} K"
    # Verify tropical troposphere remains convectively active
    assert float((qn_c[2:20, 1] - qn0[2:20, 1]).abs().max()) > 1.0e-4


def test_rad_v5_second_law_blackbody_bounds_and_ood_stability() -> None:
    """Verify Rad v5 Second-Law blackbody bounds, clamped features, energy closure, and CPU/MPS parity."""
    from aoba.crm_self_distill import (
        RAD_CLOSURE_VERSION,
        apply_exact_rad_conservation_closure,
        extract_rad_distill_features,
    )

    assert RAD_CLOSURE_VERSION == 6
    nz, m = 24, 6
    pres = torch.logspace(5.0, 0.5, nz).unsqueeze(1).expand(nz, m).contiguous()
    # Include extreme OOD temperatures (80 K cold tropopause -> 450 K hot layer)
    temp = torch.linspace(290.0, 190.0, nz).unsqueeze(1).expand(nz, m).clone()
    temp[5, 0] = 80.0
    temp[18, 1] = 450.0
    temp[:, 2] = 120.0
    dz = torch.full((nz, m), 1500.0)
    rho = pres / (C.R_D * torch.clamp(temp, min=50.0))
    qv = torch.full((nz, m), 2.0e-3)
    qc = torch.full((nz, m), 1.0e-5)
    qi = torch.full((nz, m), 5.0e-6)
    t_sfc = torch.tensor([295.0, 290.0, 130.0, 310.0, 250.0, 280.0])
    alb = torch.full((m,), 0.20)
    emiss = torch.full((m,), 0.96)
    mu0 = torch.tensor([0.0, 0.5, 0.8, 0.9, 0.0, 0.4])
    s_toa = torch.full((m,), 1361.0)

    x_cpu, cp_cpu, s_inc_cpu = extract_rad_distill_features(
        pres, temp, dz, rho, qv, qc, qi, t_sfc, alb, alb, alb, alb, emiss, mu0, s_toa, co2_ppmv=284.3,
    )
    assert float(x_cpu[:, : 2 * nz].abs().max()) <= 5.0 + 1.0e-6

    t_col_max = torch.maximum(t_sfc, temp.amax(dim=0))
    eb_max = C.STEFAN_BOLTZMANN * (t_col_max ** 4)
    raw_qr = torch.tensor([[-1000.0 if j % 2 == 0 else 1000.0 for j in range(nz)] for _ in range(m)])
    raw_sc = torch.full((m, 7), 1000.0)
    raw_sc[2, 5:7] = -1000.0
    out_c = apply_exact_rad_conservation_closure(
        raw_qr, raw_sc, cp_cpu, s_inc_cpu, alb, alb, alb, alb, emiss, t_sfc, mu0=mu0, t_col_max=t_col_max,
    )
    for key in ("q_rad", "sw1_dir", "sw1_dif", "sw2_dir", "sw2_dif", "lw_dn", "olr", "asr"):
        assert torch.isfinite(out_c[key]).all(), f"Non-finite Rad v5 output {key}"
    assert bool((out_c["olr"] >= 0.0).all() and (out_c["olr"] <= eb_max + 1.0e-2).all())
    assert bool((out_c["lw_dn"] >= 0.0).all() and (out_c["lw_dn"] <= eb_max + 1.0e-2).all())
    assert float(out_c["asr"][0]) == 0.0 and float(out_c["asr"][4]) == 0.0

    # Exact column radiative energy conservation
    f_sw_sfc = (1.0 - alb) * (out_c["sw1_dir"] + out_c["sw1_dif"] + out_c["sw2_dir"] + out_c["sw2_dif"])
    f_lw_sfc = emiss * (out_c["lw_dn"] - C.STEFAN_BOLTZMANN * (t_sfc ** 4))
    f_atm_exp = (out_c["asr"] - out_c["olr"]) - (f_sw_sfc + f_lw_sfc)
    f_atm_act = (cp_cpu * out_c["q_rad"]).sum(dim=0)
    assert torch.allclose(f_atm_act, f_atm_exp, rtol=1.0e-4, atol=1.0e-1)

    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        x_m, cp_m, si_m = extract_rad_distill_features(
            pres.to(dev), temp.to(dev), dz.to(dev), rho.to(dev), qv.to(dev), qc.to(dev), qi.to(dev),
            t_sfc.to(dev), alb.to(dev), alb.to(dev), alb.to(dev), alb.to(dev),
            emiss.to(dev), mu0.to(dev), s_toa.to(dev), co2_ppmv=284.3,
        )
        assert torch.allclose(x_m.cpu(), x_cpu, rtol=1.0e-4, atol=1.0e-4)
        out_m = apply_exact_rad_conservation_closure(
            raw_qr.to(dev), raw_sc.to(dev), cp_m, si_m,
            alb.to(dev), alb.to(dev), alb.to(dev), alb.to(dev),
            emiss.to(dev), t_sfc.to(dev), mu0=mu0.to(dev), t_col_max=t_col_max.to(dev),
        )
        for key in ("q_rad", "sw1_dir", "sw1_dif", "sw2_dir", "sw2_dif", "lw_dn", "olr", "asr"):
            assert torch.allclose(out_m[key].cpu(), out_c[key], rtol=1.0e-4, atol=1.0e-3), f"Rad MPS mismatch {key}"


def test_v60_bounded_dispersion_detached_fcld_and_rad_v6_convergence() -> None:
    """Verify CRM v60 CV<=1 dispersion bound, detached f_cld presence guard, and Rad v6 flux convergence."""
    import math
    from aoba.crm_self_distill import (
        CRM_DISTILL_CLOSURE_VERSION,
        RAD_CLOSURE_VERSION,
        _compute_rad_distill_loss,
        apply_exact_conservation_closure,
        apply_exact_rad_conservation_closure,
    )

    assert CRM_DISTILL_CLOSURE_VERSION == 76
    assert RAD_CLOSURE_VERSION == 6

    nz, b = 16, 4
    z = torch.linspace(200.0, 14000.0, nz)
    dz = torch.full((nz, b), 900.0)
    t_env = torch.clamp(295.0 - 6.5e-3 * z, min=205.0)
    p_prof = C.P_REF * torch.pow(t_env / 295.0, C.GRAVITY / (C.R_D * 6.5e-3))
    ex = torch.pow(p_prof / C.P_REF, C.KAPPA_D).unsqueeze(1).expand(nz, b).contiguous()
    rho = (p_prof / (C.R_D * t_env)).unsqueeze(1).expand(nz, b).contiguous()
    es = 611.2 * torch.exp(17.67 * (t_env - C.T_FREEZE) / (t_env - 29.65))
    qs = (C.EPS_WATER * es / (p_prof - es)).unsqueeze(1).expand(nz, b).contiguous()
    # Very dry RH = 30% everywhere
    qn_dry = 0.30 * qs
    z_col = torch.zeros_like(qn_dry)
    thm_dry = (t_env.unsqueeze(1).expand(nz, b) * (1.0 + C.RV_OVER_RD * qn_dry)) / ex
    z_b = torch.zeros((b,))
    tsfc = torch.full((b,), 295.0)

    # 1. Extreme rp[3] = +20.0 at RH=30% MUST stay bounded by CV <= 1 logistic tail (no LWP runaway)
    rp_ext = torch.zeros((b, 10, nz))
    rp_ext[:, 0, :] = -10.0
    rp_ext[:, 1, :] = -10.0
    rp_ext[:, 2, :] = -10.0
    rp_ext[:, 3, :] = 20.0
    rp_ext[:, 7, :] = 1.5
    rs_ext = torch.zeros((b, 3))
    out_dry = apply_exact_conservation_closure(
        rp_ext, rs_ext, rho, dz, ex, tsfc, thm_dry, qn_dry, z_col, z_col, z_col, z_col, z_col,
        z_b, z_b, z_b, z_b, 720.0,
    )
    lwp_dry = float(((rho * dz * out_dry["q_c"]).sum(dim=0) * 1.0e3).max())
    iwp_dry = float(((rho * dz * out_dry["q_i"]).sum(dim=0) * 1.0e3).max())
    assert lwp_dry < 250.0 and iwp_dry < 150.0, f"Dry RH=30% runaway: LWP={lwp_dry:.1f}, IWP={iwp_dry:.1f} g/m2"
    # Verify logistic tail at z = (0.30 - 1.0) / (sqrt(3)/pi * 0.30) = -4.23 matches analytical bound
    cv_max = math.sqrt(3.0) / math.pi
    z_0 = (0.30 - 1.0) / (cv_max * 0.30)
    assert math.isclose(cv_max, 0.5513288954, rel_tol=1e-7)
    assert z_0 < -4.0

    # 2. Zero f_cld -> q_cld gradient leakage AND un-attenuated thin-cloud f_cld at 1e-9 < q_cld < 1e-7
    rp_thin = torch.zeros((1, 10, 1))
    rp_thin[0, 1, 0] = -20.0
    rp_thin[0, 2, 0] = -20.0
    rp_thin[0, 3, 0] = -20.0
    rp_thin[0, 7, 0] = 0.7  # sigmoid(0.7) ~ 0.668
    rp_thin.requires_grad_(True)
    rs_thin = torch.zeros((1, 3))
    ex_1 = torch.ones((1, 1))
    rho_1 = torch.ones((1, 1))
    dz_1 = torch.full((1, 1), 1000.0)
    t_1 = torch.full((1, 1), 285.0)
    es_1 = C.E_TRIPLE * math.exp(17.67 * (285.0 - C.T_FREEZE) / (285.0 - 29.65))
    qs_1 = C.EPS_WATER * es_1 / (C.P_REF - es_1)
    # Slight supersaturation yields q_cld ~ 2.5e-8 kg/kg (1e-9 < q_cld < 1e-7)
    qn_thin = torch.full((1, 1), qs_1 + 5.0e-8)
    qc_thin = torch.full((1, 1), 2.5e-8)
    thm_1 = (t_1 * (1.0 + C.RV_OVER_RD * (qn_thin - qc_thin))) / ex_1
    o_thin = apply_exact_conservation_closure(
        rp_thin, rs_thin, rho_1, dz_1, ex_1, torch.full((1,), 285.0),
        thm_1, qn_thin, torch.zeros((1, 1)), qc_thin, torch.zeros((1, 1)),
        torch.zeros((1, 1)), torch.zeros((1, 1)),
        torch.zeros((1,)), torch.zeros((1,)), torch.zeros((1,)), torch.zeros((1,)), 720.0,
    )
    assert float(o_thin["q_c"].item()) > 1.0e-9 and float(o_thin["q_c"].item()) < 1.0e-7
    exp_fcld_cap = float(torch.clamp(o_thin["q_c"].detach() / 3.0e-6, 0.0, 1.0).item())
    assert torch.allclose(o_thin["f_cld"], exp_fcld_cap * torch.sigmoid(rp_thin[:, 7, :]).T, rtol=1e-5, atol=1e-5)
    assert float(o_thin["f_cld"].item()) < 0.05  # sub-visible haze never produces 67% cloud cover
    # Loss purely on f_cld yields negligible gradient into rp[3] at clear-sky logit -20
    o_thin["f_cld"].sum().backward()
    assert float(rp_thin.grad[:, 3, :].abs().max()) < 1.0e-18
    exp_grad_7 = exp_fcld_cap * float(torch.sigmoid(rp_thin[:, 7, :]).item()) * (1.0 - float(torch.sigmoid(rp_thin[:, 7, :]).item()))
    assert abs(float(rp_thin.grad[:, 7, :].item()) - exp_grad_7) < 1.0e-5

    # Exact zero f_cld when q_cld == 0 (sub-saturated)
    qn_sub = torch.full((1, 1), 0.5 * qs_1)
    thm_sub = (t_1 * (1.0 + C.RV_OVER_RD * qn_sub)) / ex_1
    o_clr = apply_exact_conservation_closure(
        rp_thin.detach(), rs_thin, rho_1, dz_1, ex_1, torch.full((1,), 285.0),
        thm_sub, qn_sub, torch.zeros((1, 1)), torch.zeros((1, 1)), torch.zeros((1, 1)),
        torch.zeros((1, 1)), torch.zeros((1, 1)),
        torch.zeros((1,)), torch.zeros((1,)), torch.zeros((1,)), torch.zeros((1,)), 720.0,
    )
    assert float(o_clr["f_cld"].abs().max()) == 0.0

    # CPU vs MPS parity on dry extreme dispersion
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        out_m = apply_exact_conservation_closure(
            rp_ext.to(dev), rs_ext.to(dev), rho.to(dev), dz.to(dev), ex.to(dev), tsfc.to(dev),
            thm_dry.to(dev), qn_dry.to(dev), z_col.to(dev), z_col.to(dev), z_col.to(dev),
            z_col.to(dev), z_col.to(dev), z_b.to(dev), z_b.to(dev), z_b.to(dev), z_b.to(dev), 720.0,
        )
        for key in ("q_c", "q_i", "f_cld", "theta_m", "q_n"):
            assert torch.allclose(out_m[key].cpu(), out_dry[key], rtol=1e-4, atol=1e-4), f"v60 MPS mismatch {key}"

    # 3. Rad v6 convergence with extreme 50 K/day top-layer heating spike (OLR RMSE < 2 W/m2)
    nz_r, m_r = 16, 16
    cp_r = torch.linspace(1.0e7, 1.0e4, nz_r).unsqueeze(1).expand(nz_r, m_r).contiguous()
    s_inc_r = torch.full((m_r,), 800.0)
    alb_r = torch.full((m_r,), 0.15)
    em_r = torch.full((m_r,), 0.96)
    ts_r = torch.full((m_r,), 288.0)
    tgt_qr = torch.full((nz_r, m_r), -1.0 / 86400.0)
    tgt_qr[-1, :] = 50.0 / 86400.0
    tgt_s = torch.tensor([350.0, 120.0, 200.0, 50.0, 320.0, 240.0, 620.0]).unsqueeze(0).expand(m_r, 7).contiguous()
    raw_qr = torch.zeros((m_r, nz_r), requires_grad=True)
    raw_sc = torch.zeros((m_r, 7), requires_grad=True)
    opt_r = torch.optim.Adam([raw_qr, raw_sc], lr=0.12)
    for _ in range(120):
        pred = apply_exact_rad_conservation_closure(
            raw_qr, raw_sc, cp_r, s_inc_r, alb_r, alb_r, alb_r, alb_r, em_r, ts_r,
            mu0=torch.full((m_r,), 0.6), t_col_max=ts_r,
        )
        pb = {k: (torch.cat([v, v], dim=1) if v.ndim == 2 else torch.cat([v, v], dim=0)) for k, v in pred.items()}
        loss_r, r_olr, r_asr = _compute_rad_distill_loss(None, None, tgt_qr, tgt_s, cp_r, pred_both=pb)
        opt_r.zero_grad()
        loss_r.backward()
        opt_r.step()
    assert float(r_olr) < 2.0, f"Rad v6 OLR RMSE too large under 50 K/day spike: {float(r_olr):.2f}"
    assert float(r_asr) < 2.0, f"Rad v6 ASR RMSE too large under 50 K/day spike: {float(r_asr):.2f}"


def test_v61_straight_through_condensation_and_replay_outlier_filter() -> None:
    """Verify CRM v61 straight-through sub-ULP condensation gradients and zero-sync replay outlier filtering."""
    from aoba.crm_self_distill import (
        CRM_DISTILL_CLOSURE_VERSION,
        GPUReplayBuffer,
        apply_exact_conservation_closure,
    )

    assert CRM_DISTILL_CLOSURE_VERSION >= 61

    # 1. Sub-threshold initial q_cond_raw < 1e-9 outputs exact 0.0 forward but non-zero backward gradient into rp[3]
    rho_1 = torch.full((4, 1), 1.0)
    dz_1 = torch.full((4, 1), 500.0)
    ex_1 = torch.tensor([[0.99], [0.97], [0.95], [0.93]])
    t_1 = torch.full((4, 1), 285.0)
    p_1 = C.P_REF * torch.pow(ex_1, 3.5)
    es_1 = C.E_TRIPLE * torch.exp(17.67 * (t_1 - C.T_FREEZE) / (t_1 - 29.65))
    qs_1 = C.EPS_WATER * es_1 / (p_1 - es_1)
    qn_sub = 0.85 * qs_1
    thm_sub = (t_1 * (1.0 + C.RV_OVER_RD * qn_sub)) / ex_1
    rp_st = torch.zeros((1, 10, 4), requires_grad=True)
    with torch.no_grad():
        rp_st[:, 1, :] = -20.0  # isolate subgrid PDF condensation from plume ascent/detrainment
        rp_st[:, 3, :] = -5.5   # low initial dispersion so q_cond_raw < 1e-9 under v67 cubic closure
        rp_st[:, 8, :] = -20.0
    rs_st = torch.zeros((1, 3))
    z_col = torch.zeros((4, 1))
    z_b = torch.zeros((1,))
    o_st = apply_exact_conservation_closure(
        rp_st, rs_st, rho_1, dz_1, ex_1, torch.full((1,), 285.0),
        thm_sub, qn_sub, z_col, z_col, z_col, z_col, z_col,
        z_b, z_b, z_b, z_b, 720.0,
    )
    assert float(o_st["q_c"].abs().max().item()) == 0.0
    o_st["q_c"].sum().backward()
    assert rp_st.grad is not None and torch.isfinite(rp_st.grad[:, 3, :]).all()
    assert float(rp_st.grad[:, 3, :].abs().min().item()) > 0.0, "Sub-ULP cutoff killed dispersion gradient"

    # 2. GPUReplayBuffer.push filters unphysical/non-conservative outliers (q>=0.95, P>=0.95, |dW|>max(5, 0.5*W_pre))
    nz = 8
    buf = GPUReplayBuffer(capacity=1024, nz=nz, device=torch.device("cpu"))
    b = 8
    x_ok = torch.zeros((b, buf.d_in))
    cp_ok = torch.zeros((b, 10, nz))
    cp_ok[:, 0, :] = 1.0      # rho = 1 kg/m3
    cp_ok[:, 1, :] = 500.0    # dz = 500 m
    cp_ok[:, 4, :] = 0.005    # qn_pre
    cs_ok = torch.zeros((b, 7))
    tp_ok = torch.zeros((b, 8, nz))
    tp_ok[:, 1, :] = 0.005    # qn_post == qn_pre (conserved)
    ts_ok = torch.full((b, 3), 1.0e-5)

    # Inject catastrophic CFL blowups on half the batch
    tp_bad = tp_ok.clone()
    ts_bad = ts_ok.clone()
    tp_bad[0, 1, 0] = 0.98    # unphysical q_n >= 0.95 kg/kg
    tp_bad[1, 2, 0] = 0.97    # unphysical q_p >= 0.95 kg/kg
    ts_bad[2, 0] = 0.98       # unphysical precipitation >= 0.95 kg/m2/s
    tp_bad[3, 1, :] = 0.015   # +40 kg/m2 (+200%) non-conservative jump

    buf.push(x_ok, cp_ok, cs_ok, tp_bad, ts_bad)
    _, _, _, tp_s, ts_s, _, _, _ = buf.sample(256)
    assert float(tp_s[:, 1].amax().item()) < 0.01

    # 3. Upper-tropospheric dry air (RH = 25%) produces exact zero zombie condensate even if pre-step qi_a > 0
    rho_a = torch.full((2, 1), 0.35)
    dz_a = torch.full((2, 1), 500.0)
    ex_a = torch.tensor([[0.72], [0.70]])
    t_a = torch.full((2, 1), 228.0)
    p_a = C.P_REF * torch.pow(ex_a, 3.5)
    es_a = C.E_TRIPLE * torch.exp(21.875 * (t_a - C.T_FREEZE) / (t_a - 7.66))
    qs_a = C.EPS_WATER * es_a / (p_a - es_a)
    qi_a = torch.full((2, 1), 2.8e-6)
    qn_a = 0.25 * qs_a + qi_a
    thm_a = (t_a * (1.0 + C.RV_OVER_RD * (0.25 * qs_a))) / ex_a
    rp_a = torch.zeros((1, 10, 2))
    rp_a[:, 0, :] = -6.0
    rp_a[:, 1, :] = -8.0
    rp_a[:, 2, :] = -8.0
    rp_a[:, 3, :] = 4.0    # even large dispersion logit must yield zero cloud at RH <= 50%
    rp_a[:, 4, :] = 6.0
    rp_a[:, 8, :] = 6.0    # channel 8 unused in pure-thermodynamic v66 closure
    o_a = apply_exact_conservation_closure(
        rp_a, torch.tensor([[-8.0, 0.0, 0.0]]), rho_a, dz_a, ex_a, torch.full((1,), 285.0),
        thm_a, qn_a, torch.zeros_like(qn_a), torch.zeros_like(qn_a), qi_a,
        torch.zeros_like(qn_a), torch.zeros_like(qn_a), z_b, z_b, z_b, z_b, 720.0,
    )
    assert float(o_a["q_c"].abs().max().item()) == 0.0, f"Dry-air zombie liquid cloud detected: {o_a['q_c']}"
    assert float(o_a["q_i"].abs().max().item()) == 0.0, f"Dry-air zombie ice cloud detected: {o_a['q_i']}"

    # 4. Dense lowest-layer fog (q_c=80 g/kg, q_v=0.2 g/kg, T=306 K) must not block convective ascent
    rho_f = torch.tensor([[1.1], [1.0]])
    dz_f = torch.tensor([[50.0], [100.0]])
    ex_f = torch.tensor([[0.995], [0.98]])
    qv_f = torch.tensor([[0.0002], [0.008]])
    qc_f = torch.tensor([[0.080], [0.0]])
    qi_f = torch.zeros_like(qv_f)
    qn_f = qv_f + qc_f
    t_f = torch.tensor([[306.0], [295.0]])
    thm_f = (t_f * (1.0 + C.RV_OVER_RD * qv_f)) / ex_f
    rp_f = torch.zeros((1, 10, 2))
    rs_f = torch.zeros((1, 3))
    z_f = torch.zeros((2, 1))
    o_f_cpu = apply_exact_conservation_closure(
        rp_f, rs_f, rho_f, dz_f, ex_f, torch.full((1,), 306.0),
        thm_f, qn_f, z_f, qc_f, qi_f, z_f, z_f,
        z_b, z_b, z_b, z_b, 720.0, want_flux=True,
    )
    assert float(o_f_cpu["water_flux"][1, 0, 0].item()) > 0.0, "Dense lowest-layer fog blocked convective ascent (CPU)"
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        o_f_mps = apply_exact_conservation_closure(
            rp_f.to(dev), rs_f.to(dev), rho_f.to(dev), dz_f.to(dev), ex_f.to(dev),
            torch.full((1,), 306.0, device=dev), thm_f.to(dev), qn_f.to(dev),
            z_f.to(dev), qc_f.to(dev), qi_f.to(dev), z_f.to(dev), z_f.to(dev),
            z_b.to(dev), z_b.to(dev), z_b.to(dev), z_b.to(dev), 720.0, want_flux=True,
        )
        assert float(o_f_mps["water_flux"][1, 0, 0].cpu().item()) > 0.0, "Dense lowest-layer fog blocked convective ascent (MPS)"
    assert float(tp_s[:, 2].amax().item()) < 0.01
    assert float((ts_s[:, 0] + ts_s[:, 1]).amax().item()) < 1.0e-3

    # All-invalid push leaves existing clean buffer completely unpoisoned
    tp_allbad = tp_ok.clone()
    tp_allbad[:, 1, 0] = float("nan")
    buf.push(x_ok, cp_ok, cs_ok, tp_allbad, ts_ok)
    _, _, _, tp_s2, ts_s2, _, _, _ = buf.sample(256)
    assert torch.isfinite(tp_s2).all() and torch.isfinite(ts_s2).all()
    assert float(tp_s2[:, 1].amax().item()) < 0.01


def test_v63_no_condensate_double_count_and_decoupled_plume_fallout() -> None:
    """Verify v69 pure-thermodynamic invariance (channel 8 unused, zero qc_in/qi_in shortcut) and decoupled plume fallout rp[9]."""
    from aoba.crm_self_distill import (
        CRM_DISTILL_CLOSURE_VERSION,
        apply_exact_conservation_closure,
        extract_crm_distill_features,
    )

    assert CRM_DISTILL_CLOSURE_VERSION == 76

    # 1. Channel 8 unused (o_ret == o_noret) and exact invariance to swapping (q_v, q_c) at fixed (T_li, q_n)
    rho_1 = torch.full((4, 1), 0.9)
    dz_1 = torch.full((4, 1), 400.0)
    ex_1 = torch.tensor([[0.95], [0.92], [0.89], [0.86]])
    t_1 = torch.full((4, 1), 282.0)
    p_1 = C.P_REF * torch.pow(ex_1, 3.5)
    es_1 = C.E_TRIPLE * torch.exp(17.67 * (t_1 - C.T_FREEZE) / (t_1 - 29.65))
    qs_1 = C.EPS_WATER * es_1 / (p_1 - es_1)
    qc_pre = torch.full((4, 1), 1.5e-3)
    qn_1 = qs_1 + qc_pre
    thm_1 = (t_1 * (1.0 + C.RV_OVER_RD * qs_1)) / ex_1
    z_col = torch.zeros((4, 1))
    z_b = torch.zeros((1,))
    rp_dc = torch.zeros((1, 10, 4))
    rp_dc[:, 1, :] = -20.0  # disable plume ascent
    rp_dc[:, 2, :] = -20.0  # disable stratiform autoconversion
    rp_dc[:, 3, :] = -3.0   # moderate subgrid PDF variance
    rp_dc[:, 8, :] = -20.0  # unused channel 8 low
    rs_dc = torch.tensor([[0.0, 0.0, 0.0]])
    o_noret = apply_exact_conservation_closure(
        rp_dc, rs_dc, rho_1, dz_1, ex_1, torch.full((1,), 282.0),
        thm_1, qn_1, z_col, qc_pre, z_col, z_col, z_col,
        z_b, z_b, z_b, z_b, 720.0,
    )
    rp_ret = rp_dc.clone()
    rp_ret[:, 8, :] = 6.0   # unused channel 8 high
    o_ret = apply_exact_conservation_closure(
        rp_ret, rs_dc, rho_1, dz_1, ex_1, torch.full((1,), 282.0),
        thm_1, qn_1, z_col, qc_pre, z_col, z_col, z_col,
        z_b, z_b, z_b, z_b, 720.0,
    )
    diff_qc = float((o_ret["q_c"] - o_noret["q_c"]).abs().max().item())
    assert diff_qc == 0.0, f"Unused channel 8 perturbed closure output: diff={diff_qc:.3e}"

    # Swap (q_v, q_c) while keeping conserved (T_li, q_n) identical -> zero feature & closure sensitivity
    t_li_1 = t_1 - (C.L_V0 / C.CP_D) * qc_pre
    qc_swap = 0.5 * qc_pre
    qv_swap = qn_1 - qc_swap
    t_swap = t_li_1 + (C.L_V0 / C.CP_D) * qc_swap
    pres_swap = rho_1 * C.R_D * t_swap * (1.0 + C.RV_OVER_RD * qv_swap)
    ex_swap = torch.pow(pres_swap / C.P_REF, C.KAPPA_D)
    thm_swap = (t_swap * (1.0 + C.RV_OVER_RD * qv_swap)) / ex_swap
    pres_orig = rho_1 * C.R_D * t_1 * (1.0 + C.RV_OVER_RD * qs_1)
    ex_orig = torch.pow(pres_orig / C.P_REF, C.KAPPA_D)
    thm_orig = (t_1 * (1.0 + C.RV_OVER_RD * qs_1)) / ex_orig
    x_orig, _, _ = extract_crm_distill_features(
        rho_1, thm_orig, qs_1, qc_pre, z_col, z_col, z_col, z_col, dz_1,
        z_col, z_col, z_col, z_b, z_b, z_b, z_b, z_b, z_b, z_b, 720.0,
    )
    x_swap, _, _ = extract_crm_distill_features(
        rho_1, thm_swap, qv_swap, qc_swap, z_col, z_col, z_col, z_col, dz_1,
        z_col, z_col, z_col, z_b, z_b, z_b, z_b, z_b, z_b, z_b, 720.0,
    )
    for ch in (0, 3, 5):
        s_ch = slice(ch * 4, (ch + 1) * 4)
        assert float((x_orig[:, s_ch] - x_swap[:, s_ch]).abs().max().item()) < 5.0e-3
    o_swap = apply_exact_conservation_closure(
        rp_dc, rs_dc, rho_1, dz_1, ex_1, torch.full((1,), 282.0),
        (t_swap * (1.0 + C.RV_OVER_RD * qv_swap)) / ex_1, qn_1, z_col, qc_swap, z_col, z_col, z_col,
        z_b, z_b, z_b, z_b, 720.0,
    )
    assert float((o_swap["q_c"] - o_noret["q_c"]).abs().max().item()) < 1.0e-6

    # 2. Decoupled plume fallout rp[9] vs stratiform retention rp[2] (CPU + GPU parity if available)
    nz_p = 6
    rho_p = torch.tensor([[1.1], [1.0], [0.9], [0.8], [0.7], [0.6]])
    dz_p = torch.full((nz_p, 1), 500.0)
    ex_p = torch.tensor([[0.99], [0.95], [0.90], [0.85], [0.80], [0.75]])
    qv_p = torch.tensor([[0.018], [0.015], [0.012], [0.009], [0.006], [0.004]])
    qc_p = torch.tensor([[0.0], [0.0], [2.0e-4], [2.0e-4], [1.0e-4], [0.0]])
    qi_p = torch.zeros_like(qc_p)
    qn_p = qv_p + qc_p
    t_p = torch.tensor([[300.0], [295.0], [289.0], [282.0], [275.0], [268.0]])
    thm_p = (t_p * (1.0 + C.RV_OVER_RD * qv_p)) / ex_p
    zp = torch.zeros((nz_p, 1))
    rs_p = torch.tensor([[4.0, -5.0, 0.0]])  # fast sedimentation

    def _run_plume(dev: torch.device, rp9_val: float) -> dict[str, torch.Tensor]:
        rp_i = torch.zeros((1, 10, nz_p), device=dev)
        rp_i[:, 0, :] = -6.0       # low evaporation
        rp_i[:, 1, :] = 2.0        # active convective plume
        rp_i[:, 2, :] = -6.0       # low stratiform autoconversion (retain stratiform cloud!)
        rp_i[:, 3, :] = -1.0       # active subgrid PDF sustains stratiform cloud thermodynamically
        rp_i[:, 9, :] = rp9_val    # decoupled plume fallout logit
        return apply_exact_conservation_closure(
            rp_i, rs_p.to(dev), rho_p.to(dev), dz_p.to(dev), ex_p.to(dev),
            torch.full((1,), 300.0, device=dev), thm_p.to(dev), qn_p.to(dev),
            zp.to(dev), qc_p.to(dev), qi_p.to(dev), zp.to(dev), zp.to(dev),
            z_b.to(dev), z_b.to(dev), z_b.to(dev), z_b.to(dev), 720.0,
        )

    o_lo_cpu = _run_plume(torch.device("cpu"), -6.0)
    o_hi_cpu = _run_plume(torch.device("cpu"), 6.0)
    pr_lo = float((o_lo_cpu["precip_rain"] + o_lo_cpu["precip_snow"]).item())
    pr_hi = float((o_hi_cpu["precip_rain"] + o_hi_cpu["precip_snow"]).item())
    assert pr_hi > 10.0 * max(pr_lo, 1.0e-12), f"Plume fallout rp[9] failed to drive rain: lo={pr_lo:.3e}, hi={pr_hi:.3e}"
    lwp_lo = float((rho_p * dz_p * o_lo_cpu["q_c"]).sum().item())
    lwp_hi = float((rho_p * dz_p * o_hi_cpu["q_c"]).sum().item())
    assert lwp_hi > 0.0, f"High rp[9] extinguished stratiform cloud: hi={lwp_hi:.4e}"
    assert lwp_hi < lwp_lo, f"High rp[9] should detrain less plume condensate than low rp[9]: lo={lwp_lo:.4e}, hi={lwp_hi:.4e}"

    if torch.backends.mps.is_available() or torch.cuda.is_available():
        gdev = torch.device("cuda" if torch.cuda.is_available() else "mps")
        o_hi_gpu = _run_plume(gdev, 6.0)
        assert abs(float((o_hi_gpu["precip_rain"] + o_hi_gpu["precip_snow"]).cpu().item()) - pr_hi) <= 1.0e-5 * max(pr_hi, 1.0)
        assert float((o_hi_gpu["q_c"].cpu() - o_hi_cpu["q_c"]).abs().max().item()) < 1.0e-5


def test_v64_residual_vapor_low_cloud_growth_and_zero_fog_double_count() -> None:
    """Verify v66 pure-thermodynamic PDF low-cloud growth, zero fog double-counting, and CPU/GPU extract+closure parity."""
    from aoba.crm_self_distill import (
        CRM_DISTILL_CLOSURE_VERSION,
        apply_exact_conservation_closure,
        extract_crm_distill_features,
    )

    assert CRM_DISTILL_CLOSURE_VERSION == 76

    # (a) Subsaturated low cloud (RH = 96%, rp[3] = -2.0) grows monotonically with d(q_c)/d(rp[3]) > 0
    rho_l = torch.full((4, 1), 1.0)
    dz_l = torch.full((4, 1), 300.0)
    ex_l = torch.tensor([[0.98], [0.95], [0.92], [0.89]])
    t_l = torch.full((4, 1), 285.0)
    p_l = C.P_REF * torch.pow(ex_l, 3.5)
    es_l = C.E_TRIPLE * torch.exp(17.67 * (t_l - C.T_FREEZE) / (t_l - 29.65))
    qs_l = C.EPS_WATER * es_l / (p_l - es_l)
    qv_l = 0.96 * qs_l
    qc_l = torch.full((4, 1), 1.5e-4)
    qn_l = qv_l + qc_l
    thm_l = (t_l * (1.0 + C.RV_OVER_RD * qv_l)) / ex_l
    z_col = torch.zeros((4, 1))
    z_b = torch.zeros((1,))
    rp_l = torch.zeros((1, 10, 4))
    rp_l[:, 1, :] = -20.0  # disable plume
    rp_l[:, 2, :] = -20.0  # disable stratiform autoconversion
    rp_l[:, 3, :] = -2.0   # moderate subgrid dispersion on conserved qn_trans
    rp_l = rp_l.requires_grad_(True)
    rs_l = torch.zeros((1, 3))
    o_low = apply_exact_conservation_closure(
        rp_l, rs_l, rho_l, dz_l, ex_l, torch.full((1,), 285.0),
        thm_l, qn_l, z_col, qc_l, z_col, z_col, z_col,
        z_b, z_b, z_b, z_b, 720.0,
    )
    assert bool((o_low["q_c"] > 0.0).all()), f"Low cloud failed to form under pure PDF: q_c={o_low['q_c'].T}"
    o_low["q_c"].sum().backward()
    assert rp_l.grad is not None and bool((rp_l.grad[:, 3, :] > 0.0).all()), f"Expected positive grad w.r.t. rp[3], got {rp_l.grad[:, 3, :]}"

    # (b) Thick fog (qc_pre = 0.08, qv = 0) produces zero extra condensation (q_c <= qc_pre)
    qc_fog = torch.full((4, 1), 0.08)
    qv_fog = torch.zeros((4, 1))
    qn_fog = qc_fog + qv_fog
    t_fog = torch.full((4, 1), 285.0)
    thm_fog = (t_fog * (1.0 + C.RV_OVER_RD * qv_fog)) / ex_l
    rp_fog = rp_l.detach().clone()
    rp_fog[:, 3, :] = 2.0
    o_fog = apply_exact_conservation_closure(
        rp_fog, rs_l, rho_l, dz_l, ex_l, torch.full((1,), 285.0),
        thm_fog, qn_fog, z_col, qc_fog, z_col, z_col, z_col,
        z_b, z_b, z_b, z_b, 720.0,
    )
    assert bool((o_fog["q_c"] <= qc_fog + 1.0e-7).all()), f"Fog double-counting detected: q_c={o_fog['q_c'].T}"

    # (c) CPU vs Metal/CUDA kernel parity for BOTH extract_crm_distill_features and apply_exact_conservation_closure
    if torch.backends.mps.is_available() or torch.cuda.is_available():
        gdev = torch.device("cuda" if torch.cuda.is_available() else "mps")
        x_cpu, ex_cpu, t_cpu = extract_crm_distill_features(
            rho_l, thm_l, qv_l, qc_l, z_col, z_col, z_col, z_col, dz_l,
            z_col, z_col, z_col, z_b, z_b, z_b, z_b, z_b, z_b, z_b, 720.0,
        )
        x_gpu, ex_gpu, t_gpu = extract_crm_distill_features(
            rho_l.to(gdev), thm_l.to(gdev), qv_l.to(gdev), qc_l.to(gdev),
            z_col.to(gdev), z_col.to(gdev), z_col.to(gdev), z_col.to(gdev), dz_l.to(gdev),
            z_col.to(gdev), z_col.to(gdev), z_col.to(gdev),
            z_b.to(gdev), z_b.to(gdev), z_b.to(gdev), z_b.to(gdev), z_b.to(gdev), z_b.to(gdev), z_b.to(gdev), 720.0,
        )
        assert float((x_gpu.cpu() - x_cpu).abs().max().item()) < 1.0e-4
        assert float((ex_gpu.cpu() - ex_cpu).abs().max().item()) < 1.0e-5
        assert float((t_gpu.cpu() - t_cpu).abs().max().item()) < 1.0e-3
        o_low_gpu = apply_exact_conservation_closure(
            rp_l.detach().to(gdev), rs_l.to(gdev), rho_l.to(gdev), dz_l.to(gdev), ex_l.to(gdev),
            torch.full((1,), 285.0, device=gdev), thm_l.to(gdev), qn_l.to(gdev),
            z_col.to(gdev), qc_l.to(gdev), z_col.to(gdev), z_col.to(gdev), z_col.to(gdev),
            z_b.to(gdev), z_b.to(gdev), z_b.to(gdev), z_b.to(gdev), 720.0,
        )
        assert float((o_low_gpu["q_c"].cpu() - o_low["q_c"].detach()).abs().max().item()) < 1.0e-5
        o_fog_gpu = apply_exact_conservation_closure(
            rp_fog.to(gdev), rs_l.to(gdev), rho_l.to(gdev), dz_l.to(gdev), ex_l.to(gdev),
            torch.full((1,), 285.0, device=gdev), thm_fog.to(gdev), qn_fog.to(gdev),
            z_col.to(gdev), qc_fog.to(gdev), z_col.to(gdev), z_col.to(gdev), z_col.to(gdev),
            z_b.to(gdev), z_b.to(gdev), z_b.to(gdev), z_b.to(gdev), 720.0,
        )
        assert float((o_fog_gpu["q_c"].cpu() - o_fog["q_c"]).abs().max().item()) < 1.0e-5


def test_replay_push_unbiased_stratified_reservoir_and_shuffle() -> None:
    """Verify shuffle-before-split eliminates OOD tail concentration and reservoir stays 100% stratified."""
    from aoba.crm_self_distill import GPUReplayBuffer

    torch.manual_seed(21)
    nz, b, n_base = 8, 33, 28
    buf = GPUReplayBuffer(capacity=1024, nz=nz, device=torch.device("cpu"))
    assert buf.ring_cap == 512 and buf.res_cap == 512

    def _make_batch() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        x = torch.zeros((b, buf.d_in))
        ctx_p = torch.zeros((b, 10, nz))
        ctx_p[:, 0] = 1.0      # rho
        ctx_p[:, 1] = 1000.0   # dz
        ctx_p[:, 2] = 0.9      # exner
        ctx_p[:, 3] = 290.0    # thm
        ctx_p[:, 4] = 0.01     # qn_pre
        ctx_s = torch.zeros((b, 7))
        tgt_p = torch.zeros((b, 8, nz))
        tgt_p[:, 0] = 290.0
        tgt_p[:, 1] = 0.01
        tgt_s = torch.zeros((b, 3))
        # Stratified base rows: LWP ~ 50 g/m2 (q_c = 5e-5 * 1000 = 0.05 kg/m2)
        tgt_p[:n_base, 3] = 5.0e-6
        ctx_p[:n_base, 6] = 5.0e-6
        # Tail OOD rows (last 5 columns): LWP ~ 5000 g/m2
        tgt_p[n_base:, 3] = 5.0e-4
        ctx_p[n_base:, 6] = 5.0e-4
        strat = torch.arange(b) < n_base
        return x, ctx_p, ctx_s, tgt_p, tgt_s, strat

    # Fill past reservoir capacity so both initial-fill and Vitter steady-state run
    for _ in range(80):
        x, cp, cs, tp, ts, st = _make_batch()
        buf.push(x, cp, cs, tp, ts, strat_mask=st)

    rc = buf.ring_cap
    res_strat = buf.is_strat[rc : rc + buf.res_size]
    assert bool(res_strat.all()), "Reservoir admitted non-stratified OOD rows"
    res_qc_max = float(buf.tgt_p[rc : rc + buf.res_size, 3].max().item())
    assert res_qc_max < 1.0e-5, f"Reservoir contaminated by OOD tail: max q_c={res_qc_max}"

    # Ring must contain a uniformly shuffled mix (~5/33 = 15% OOD), never 0% or 100%
    ring_ood_frac = float((~buf.is_strat[: buf.ring_size]).float().mean().item())
    assert 0.06 < ring_ood_frac < 0.25, f"Ring OOD fraction skewed (not shuffled): {ring_ood_frac:.3f}"

    # state_dict / load_state_dict must preserve is_strat exactly
    sd = buf.state_dict()
    buf2 = GPUReplayBuffer(capacity=1024, nz=nz, device=torch.device("cpu"))
    assert buf2.load_state_dict(sd)
    assert torch.equal(buf2.is_strat[: buf.ring_size], buf.is_strat[: buf.ring_size])
    assert torch.equal(buf2.is_strat[rc : rc + buf.res_size], buf.is_strat[rc : rc + buf.res_size])

    # sample(return_strat=True) returns 9-tuple with matching bool strat flags
    out_s = buf2.sample(64, return_strat=True)
    assert len(out_s) == 9 and out_s[8].dtype == torch.bool and out_s[8].shape == (64,)
    assert len(buf2.sample(64)) == 8


def test_replay_push_excludes_invalid_and_rolled_back_teachers() -> None:
    """Verify rolled-back/monster-IWP rows never enter ring or reservoir and online updates stay finite."""
    from aoba.crm_self_distill import (
        GPUReplayBuffer,
        init_crm_self_distill_state,
        train_student_online,
    )

    torch.manual_seed(22)
    nz, b = 8, 32
    state = init_crm_self_distill_state(
        n_cells=64, nz=nz, device=torch.device("cpu"), stride=4, warmup_steps=2, dwell_steps=4, replay_size=1024,
    )
    x = torch.randn((b, state.net.d_in)) * 0.1
    ctx_p = torch.zeros((b, 10, nz))
    ctx_p[:, 0] = 1.0
    ctx_p[:, 1] = 1000.0
    ctx_p[:, 2] = torch.linspace(0.95, 0.30, nz).unsqueeze(0)
    ctx_p[:, 3] = 290.0
    ctx_p[:, 4] = 0.008
    ctx_s = torch.zeros((b, 7))
    ctx_s[:, 0] = 285.0
    tgt_p = torch.zeros((b, 8, nz))
    tgt_p[:, 0] = 290.0
    tgt_p[:, 1] = 0.008
    tgt_p[:, 4] = 2.0e-6   # clean IWP ~ 16 g/m2
    tgt_s = torch.zeros((b, 3))
    tgt_s[:, 0] = 2.0e-5

    # Corrupt 6 rows: 3 rolled-back (valid_mask=False, post==pre, monster IWP=200,000 g/m2)
    # and 3 passing valid_mask=True but exceeding catastrophe qi ceiling (>0.10 kg/kg)
    valid_mask = torch.ones((b,), dtype=torch.bool)
    valid_mask[2:5] = False
    ctx_p[2:5, 7, 4] = 0.05
    tgt_p[2:5, 4, 4] = 0.05
    tgt_s[2:5, :] = 0.0
    ctx_p[5:8, 7, 4] = 0.115
    tgt_p[5:8, 4, 4] = 0.115

    # Warm up replay & run online step
    for _ in range(10):
        train_student_online(
            state, x, ctx_p, ctx_s, tgt_p, tgt_s, 720.0,
            n_grad_steps=1, batch_size=32, valid_mask=valid_mask,
        )

    rc = state.replay.ring_cap
    ring_qi_max = float(state.replay.tgt_p[: state.replay.ring_size, 4].max().item())
    res_qi_max = float(state.replay.tgt_p[rc : rc + state.replay.res_size, 4].max().item())
    assert ring_qi_max < 1.0e-4, f"Invalid/rolled-back qi leaked into ring: {ring_qi_max}"
    assert res_qi_max < 1.0e-4, f"Invalid/rolled-back qi leaked into res: {res_qi_max}"
    for p in state.net.parameters():
        assert torch.isfinite(p).all()

    # Also verify all-invalid batch leaves replay buffer completely intact (zero-sync fallback)
    buf = GPUReplayBuffer(capacity=1024, nz=nz, device=torch.device("cpu"))
    buf.push(x, ctx_p, ctx_s, tgt_p, tgt_s, valid_mask=valid_mask)
    snap_ring = buf.tgt_p[: buf.ring_size].clone()
    buf.push(x, ctx_p, ctx_s, tgt_p, tgt_s, valid_mask=torch.zeros((b,), dtype=torch.bool))
    assert torch.equal(buf.tgt_p[: snap_ring.shape[0]], snap_ring)
    assert float(buf.tgt_p[: buf.ring_size, 4].max().item()) < 1.0e-4


def test_distill_loss_strat_mask_unbiased_global_mean() -> None:
    """Verify strat_mask restricts global-mean penalties to stratified rows while keeping OOD pointwise grads."""
    from aoba.crm_self_distill import _compute_distill_loss

    torch.manual_seed(23)
    nz, b = 6, 8
    ex = torch.linspace(0.95, 0.40, nz).unsqueeze(1).expand(nz, b).contiguous()
    dm = torch.full((nz, b), 1000.0)
    thm_t = torch.full((nz, b), 290.0)
    qn_t = torch.full((nz, b), 0.008)
    qp_t = torch.zeros((nz, b))
    qc_t = torch.full((nz, b), 1.0e-5)
    qi_t = torch.full((nz, b), 5.0e-6)
    u_t = torch.zeros((nz, b))
    v_t = torch.zeros((nz, b))
    fcld_t = torch.full((nz, b), 0.3)
    tgt_p = torch.stack([thm_t, qn_t, qp_t, qc_t, qi_t, u_t, v_t, fcld_t], dim=0).permute(2, 0, 1).contiguous()
    tgt_s = torch.zeros((b, 3))
    tgt_s[:, 0] = 1.0e-5
    # Make rows 6, 7 extreme OOD outliers
    tgt_p[6:, 3] = 5.0e-3
    tgt_s[6:, 0] = 5.0e-3
    strat = torch.tensor([True] * 6 + [False] * 2)

    # Prediction matches stratified rows EXACTLY, differs only on OOD rows
    qc_p = torch.cat([qc_t, qc_t], dim=1).clone().detach().requires_grad_(True)
    pred_both = {
        "theta_m": torch.cat([thm_t, thm_t], dim=1),
        "q_n": torch.cat([qn_t, qn_t], dim=1),
        "q_p": torch.cat([qp_t, qp_t], dim=1),
        "q_v": torch.cat([qn_t - qc_t - qi_t, qn_t - qc_t - qi_t], dim=1),
        "q_c": qc_p,
        "q_i": torch.cat([qi_t, qi_t], dim=1),
        "u": torch.cat([u_t, u_t], dim=1),
        "v": torch.cat([v_t, v_t], dim=1),
        "f_cld": torch.cat([fcld_t, fcld_t], dim=1),
        "precip_rain": torch.cat([tgt_s[:, 0], tgt_s[:, 0]], dim=0),
        "precip_snow": torch.zeros((2 * b,)),
        "f_prec": torch.zeros((2 * b,)),
    }
    loss_m, _, _ = _compute_distill_loss(
        None, None, tgt_p, tgt_s, ex, 720.0, dm=dm, pred_both=pred_both, strat_mask=strat,
    )
    loss_m.backward()
    assert qc_p.grad is not None
    # Stratified rows have zero mean bias and zero pointwise error -> zero gradient on stratified qc
    assert float(qc_p.grad[:, :6].abs().max().item()) == 0.0, (
        f"OOD mean-bias leaked gradient into stratified rows: {float(qc_p.grad[:, :6].abs().max().item())}"
    )
    # OOD rows still receive non-zero pointwise MSE gradients for active learning
    assert float(qc_p.grad[:, 6:8].abs().max().item()) > 0.0
    assert float(qc_p.grad[:, 8:14].abs().max().item()) == 0.0
    assert float(qc_p.grad[:, 14:16].abs().max().item()) > 0.0


def test_rad_replay_push_shuffles_ring_res_split() -> None:
    """Verify GPURadReplayBuffer.push shuffles before splitting ring and reservoir."""
    from aoba.crm_self_distill import GPURadReplayBuffer

    torch.manual_seed(24)
    nz, b = 8, 33
    buf = GPURadReplayBuffer(capacity=1024, nz=nz, device=torch.device("cpu"))
    x = torch.zeros((b, buf.d_in))
    cp = torch.ones((b, nz))
    cs = torch.zeros((b, 8))
    tgt_qr = torch.zeros((b, nz))
    tgt_s = torch.zeros((b, 7))
    # Tag tail 5 columns with OLR = 999.0 vs base OLR = 240.0
    tgt_s[:28, 5] = 240.0
    tgt_s[28:, 5] = 999.0
    for _ in range(40):
        buf.push(x, cp, cs, tgt_qr, tgt_s)
    rc = buf.ring_cap
    ring_tail_frac = float((buf.tgt_s[: buf.ring_size, 5] > 500.0).float().mean().item())
    res_tail_frac = float((buf.tgt_s[rc : rc + buf.res_size, 5] > 500.0).float().mean().item())
    assert 0.06 < ring_tail_frac < 0.25, f"Rad ring tail fraction skewed: {ring_tail_frac:.3f}"
    assert 0.06 < res_tail_frac < 0.25, f"Rad res tail fraction skewed: {res_tail_frac:.3f}"


def test_apply_exact_conservation_closure_multihead_no_grad() -> None:
    """Verify no-grad multi-head (`n_heads=2`) dispatch returns `[nz, 2*B]` matching single-head outputs."""
    from aoba.crm_self_distill import apply_exact_conservation_closure

    devices = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devices.append(torch.device("mps"))
    nz, b = 12, 3
    for dev in devices:
        torch.manual_seed(11)
        rho = torch.linspace(1.2, 0.2, nz, device=dev).unsqueeze(1).expand(nz, b).contiguous()
        dz = torch.full((nz, b), 800.0, device=dev)
        ex = torch.linspace(1.0, 0.55, nz, device=dev).unsqueeze(1).expand(nz, b).contiguous()
        tsfc = torch.full((b,), 295.0, device=dev)
        thm = torch.full((nz, b), 305.0, device=dev)
        qn = torch.full((nz, b), 0.008, device=dev)
        qp = torch.zeros((nz, b), device=dev)
        qc = torch.full((nz, b), 1.0e-4, device=dev)
        qi = torch.zeros((nz, b), device=dev)
        u = torch.full((nz, b), 5.0, device=dev)
        v = torch.full((nz, b), -2.0, device=dev)
        z_b = torch.zeros((b,), device=dev)
        rp = torch.randn((2 * b, 10, nz), device=dev)
        rs = torch.randn((2 * b, 3), device=dev)
        with torch.no_grad():
            both = apply_exact_conservation_closure(
                rp, rs, rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, 720.0,
            )
            h0 = apply_exact_conservation_closure(
                rp[:b], rs[:b], rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, 720.0,
            )
            h1 = apply_exact_conservation_closure(
                rp[b:], rs[b:], rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, 720.0,
            )
        assert both["q_c"].shape == (nz, 2 * b)
        assert torch.allclose(both["q_c"], torch.cat([h0["q_c"], h1["q_c"]], dim=1), atol=1.0e-6)
        assert torch.allclose(both["precip_rain"], torch.cat([h0["precip_rain"], h1["precip_rain"]], dim=0), atol=1.0e-6)


def test_crm_17ch_and_rad_14ch_feature_parity() -> None:
    """Verify 17-ch CRM and 14-ch Rad feature extraction CPU/GPU parity with aerosol and radius inputs."""
    from aoba.crm_self_distill import (
        RAD_FEATURE_VERSION,
        extract_crm_distill_features,
        extract_rad_distill_features,
    )

    assert RAD_FEATURE_VERSION == 4
    torch.manual_seed(7)
    nz, n_col, cs = 10, 35, 2
    m_col = n_col * cs

    rho_d = torch.full((nz, n_col), 0.9)
    theta_m = torch.linspace(298.0, 340.0, nz).unsqueeze(1).expand(nz, n_col).clone()
    q_v = torch.full((nz, n_col), 0.006)
    q_c = torch.full((nz, n_col), 2.0e-5)
    q_i = torch.full((nz, n_col), 1.0e-5)
    q_p = torch.full((nz, n_col), 1.0e-6)
    u = torch.randn((nz, n_col)) * 5.0
    v = torch.randn((nz, n_col)) * 5.0
    dz = torch.full((nz, n_col), 1000.0)
    dthm_ls = torch.randn((nz, n_col)) * 1.0e-4
    dqn_ls = torch.randn((nz, n_col)) * 1.0e-7
    q_rad = torch.randn((nz, n_col)) * 1.0e-5
    z1 = torch.zeros(n_col)
    f_cor = torch.full((n_col,), 1.0e-4)
    ccn_3d = torch.rand((nz, n_col)) * 5.0e8
    ccn_1d = torch.rand((n_col,)) * 4.0e8
    q_dust = torch.rand((nz, n_col)) * 2.0e-6
    inp_bc = torch.rand((nz, n_col)) * 1.5

    x_c3, ex_c3, t_c3 = extract_crm_distill_features(
        rho_d, theta_m, q_v, q_c, q_i, q_p, u, v, dz, dthm_ls, dqn_ls, q_rad,
        z1, z1, z1, z1, z1, z1, f_cor, 720.0,
        ccn_aero_m3=ccn_3d, q_dust=q_dust, inp_bc=inp_bc,
    )
    assert x_c3.shape == (n_col, 17 * nz + 23)
    x_c1, _, _ = extract_crm_distill_features(
        rho_d, theta_m, q_v, q_c, q_i, q_p, u, v, dz, dthm_ls, dqn_ls, q_rad,
        z1, z1, z1, z1, z1, z1, f_cor, 720.0,
        ccn_aero_m3=ccn_1d, q_dust=None, inp_bc=None,
    )
    assert x_c1.shape == (n_col, 17 * nz + 23)
    assert torch.allclose(x_c1[:, 15 * nz : 17 * nz], torch.zeros((n_col, 2 * nz)))

    # Radiation 14-ch inputs (cell-level aerosols + subcol radii)
    pres_r = torch.linspace(98000.0, 12000.0, nz).unsqueeze(1).expand(nz, m_col).clone()
    temp_r = torch.linspace(292.0, 215.0, nz).unsqueeze(1).expand(nz, m_col).clone()
    dz_r = torch.full((nz, n_col), 1000.0)
    rho_r = pres_r / (C.R_D * temp_r)
    qv_r = torch.full((nz, m_col), 0.004)
    qc_r = torch.full((nz, m_col), 3.0e-5)
    qi_r = torch.full((nz, m_col), 1.0e-5)
    t_sfc = torch.full((m_col,), 294.0)
    alb = torch.full((m_col,), 0.18)
    emiss = torch.full((m_col,), 0.98)
    mu0 = torch.linspace(0.0, 0.9, m_col)
    s_toa = torch.full((m_col,), 1361.0)
    tau_sw = torch.rand((nz, n_col)) * 0.05
    tau_sw[0, 0] = 0.0  # verify asym zero-gating when tau_sw <= 1e-9
    tau_abs = torch.rand((nz, n_col)) * 0.01
    asym = torch.rand((nz, n_col)) * 0.9
    tau_lw = torch.rand((nz, n_col)) * 0.008
    re_l = torch.linspace(6.0, 24.0, nz).unsqueeze(1).expand(nz, m_col).clone()
    re_i = torch.linspace(20.0, 80.0, nz).unsqueeze(1).expand(nz, m_col).clone()

    xr_cpu, cpr_cpu, sir_cpu = extract_rad_distill_features(
        pres_r, temp_r, dz_r, rho_r, qv_r, qc_r, qi_r, t_sfc, alb, alb, alb, alb, emiss, mu0, s_toa,
        co2_ppmv=284.317, tau_aero_sw_c=tau_sw, tau_aero_abs_sw_c=tau_abs,
        asym_aero_sw_c=asym, tau_aero_lw_c=tau_lw, re_liq_c=re_l, re_ice_c=re_i, cell_sub=cs,
    )
    assert xr_cpu.shape == (m_col, 14 * nz + 16)
    assert float(xr_cpu[0, 10 * nz].item()) == 0.0
    assert float(xr_cpu[0, 12 * nz : 13 * nz].abs().max().item()) > 0.0

    if torch.backends.mps.is_available() or torch.cuda.is_available():
        gdev = torch.device("cuda" if torch.cuda.is_available() else "mps")
        x_g3, ex_g3, t_g3 = extract_crm_distill_features(
            rho_d.to(gdev), theta_m.to(gdev), q_v.to(gdev), q_c.to(gdev), q_i.to(gdev), q_p.to(gdev),
            u.to(gdev), v.to(gdev), dz.to(gdev), dthm_ls.to(gdev), dqn_ls.to(gdev), q_rad.to(gdev),
            z1.to(gdev), z1.to(gdev), z1.to(gdev), z1.to(gdev), z1.to(gdev), z1.to(gdev),
            f_cor.to(gdev), 720.0,
            ccn_aero_m3=ccn_3d.to(gdev), q_dust=q_dust.to(gdev), inp_bc=inp_bc.to(gdev),
        )
        assert torch.allclose(x_g3.cpu(), x_c3, atol=1.0e-4)
        assert torch.allclose(ex_g3.cpu(), ex_c3, atol=1.0e-5)
        assert torch.allclose(t_g3.cpu(), t_c3, atol=1.0e-4)

        x_g1, _, _ = extract_crm_distill_features(
            rho_d.to(gdev), theta_m.to(gdev), q_v.to(gdev), q_c.to(gdev), q_i.to(gdev), q_p.to(gdev),
            u.to(gdev), v.to(gdev), dz.to(gdev), dthm_ls.to(gdev), dqn_ls.to(gdev), q_rad.to(gdev),
            z1.to(gdev), z1.to(gdev), z1.to(gdev), z1.to(gdev), z1.to(gdev), z1.to(gdev),
            f_cor.to(gdev), 720.0,
            ccn_aero_m3=ccn_1d.to(gdev), q_dust=None, inp_bc=None,
        )
        assert torch.allclose(x_g1.cpu(), x_c1, atol=1.0e-4)

        xr_g, cpr_g, sir_g = extract_rad_distill_features(
            pres_r.to(gdev), temp_r.to(gdev), dz_r.to(gdev), rho_r.to(gdev),
            qv_r.to(gdev), qc_r.to(gdev), qi_r.to(gdev), t_sfc.to(gdev),
            alb.to(gdev), alb.to(gdev), alb.to(gdev), alb.to(gdev),
            emiss.to(gdev), mu0.to(gdev), s_toa.to(gdev),
            co2_ppmv=284.317,
            tau_aero_sw_c=tau_sw.to(gdev), tau_aero_abs_sw_c=tau_abs.to(gdev),
            asym_aero_sw_c=asym.to(gdev), tau_aero_lw_c=tau_lw.to(gdev),
            re_liq_c=re_l.to(gdev), re_ice_c=re_i.to(gdev), cell_sub=cs,
        )
        assert torch.allclose(xr_g.cpu(), xr_cpu, atol=1.0e-4)
        assert torch.allclose(cpr_g.cpu(), cpr_cpu, atol=1.0e-3)
        assert torch.allclose(sir_g.cpu(), sir_cpu, atol=1.0e-3)

        # Scalar re_liq / re_ice parity
        xr_sc_cpu, _, _ = extract_rad_distill_features(
            pres_r, temp_r, dz_r, rho_r, qv_r, qc_r, qi_r, t_sfc, alb, alb, alb, alb, emiss, mu0, s_toa,
            co2_ppmv=284.317, re_liq_c=14.0, re_ice_c=45.0, cell_sub=cs,
        )
        xr_sc_g, _, _ = extract_rad_distill_features(
            pres_r.to(gdev), temp_r.to(gdev), dz_r.to(gdev), rho_r.to(gdev),
            qv_r.to(gdev), qc_r.to(gdev), qi_r.to(gdev), t_sfc.to(gdev),
            alb.to(gdev), alb.to(gdev), alb.to(gdev), alb.to(gdev),
            emiss.to(gdev), mu0.to(gdev), s_toa.to(gdev),
            co2_ppmv=284.317, re_liq_c=14.0, re_ice_c=45.0, cell_sub=cs,
        )
        assert torch.allclose(xr_sc_g.cpu(), xr_sc_cpu, atol=1.0e-4)


def test_rad_online_post2400_high_err_lr_boost() -> None:
    """Verify post-2400 high OLR/ASR error triggers high-LR rapid adaptation instead of steady mode."""
    from aoba.crm_self_distill import init_rad_self_distill_state, train_rad_student_online

    nz, b = 8, 96
    dev = torch.device("cpu")
    st = init_rad_self_distill_state(n_cells=b, nz=nz, device=dev, replay_size=1024, lr=2.0e-3)
    st.steps_seen = 100
    st.grad_updates = 2600
    st.ema_val_rmse_olr = 15.0
    st.ema_val_rmse_asr = 22.0
    st.replay.ring_size = 512
    d_in = st.net.d_in
    x = torch.zeros((b, d_in))
    cp = torch.full((b, nz), 1.0e6)
    cs = torch.zeros((b, 8))
    cs[:, 5] = 0.98
    cs[:, 6] = 290.0
    tq = torch.zeros((b, nz))
    ts = torch.zeros((b, 7))
    ts[:, 5] = 240.0
    train_rad_student_online(st, x, cp, cs, tq, ts, n_grad_steps=2, batch_size=32)
    assert abs(float(st._last_lr) - 0.75 * float(st.base_lr)) < 1.0e-7
    assert int(st.grad_updates) == 2608


def test_ossp_heada_inference_parity_and_nonzero_epistemic_unc() -> None:
    """Verify CRM and Radiation student inference use head_a (not raw logit mean) while keeping |A-B| unc."""
    from aoba.crm_self_distill import (
        _get_ossp_amp_dtype,
        apply_exact_conservation_closure,
        apply_exact_rad_conservation_closure,
        init_crm_self_distill_state,
        init_rad_self_distill_state,
        predict_rad_student_columns,
        predict_student_columns,
    )

    nz, n_s = 8, 6
    devs = [torch.device("cpu")]
    if torch.backends.mps.is_available():
        devs.append(torch.device("mps"))
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))

    for dev in devs:
        # --- CRM ---
        st = init_crm_self_distill_state(n_cells=n_s, nz=nz, device=dev, replay_size=1024)
        st.steps_seen = st.warmup_steps + 10
        with torch.no_grad():
            st.net.head_a.bias.fill_(-1.5)
            st.net.head_b.bias.fill_(+1.5)
            st.ema_net.load_state_dict(st.net.state_dict())
        x = torch.randn((n_s, st.net.d_in), device=dev) * 0.1
        rho = torch.linspace(1.1, 0.3, nz, device=dev).unsqueeze(1).expand(nz, n_s).contiguous()
        dz = torch.full((nz, n_s), 1000.0, device=dev)
        ex = torch.linspace(0.99, 0.60, nz, device=dev).unsqueeze(1).expand(nz, n_s).contiguous()
        tsfc = torch.full((n_s,), 290.0, device=dev)
        thm = torch.linspace(292.0, 340.0, nz, device=dev).unsqueeze(1).expand(nz, n_s).contiguous()
        qn = torch.linspace(0.012, 0.001, nz, device=dev).unsqueeze(1).expand(nz, n_s).contiguous()
        z2 = torch.zeros((nz, n_s), device=dev)
        z1 = torch.zeros((n_s,), device=dev)
        pred, unc = predict_student_columns(
            st, x, rho, dz, ex, tsfc, thm, qn, z2, z2, z2, z2, z2, z1, z1, z1, z1, 720.0,
            use_cuda_graph=False,
        )
        amp_dtype = _get_ossp_amp_dtype(dev, for_training=False)
        with torch.no_grad():
            if amp_dtype is not None:
                with torch.amp.autocast(dev.type, dtype=amp_dtype):
                    pa, sa, pb, sb = st.ema_net(x)
                pa, sa, pb, sb = pa.float(), sa.float(), pb.float(), sb.float()
            else:
                pa, sa, pb, sb = st.ema_net(x)
            ref_a = apply_exact_conservation_closure(
                pa, sa, rho, dz, ex, tsfc, thm, qn, z2, z2, z2, z2, z2, z1, z1, z1, z1, 720.0,
            )
            ref_m = apply_exact_conservation_closure(
                0.5 * (pa + pb), 0.5 * (sa + sb), rho, dz, ex, tsfc, thm, qn, z2, z2, z2, z2, z2, z1, z1, z1, z1, 720.0,
            )
        assert float((pred["q_c"] - ref_a["q_c"]).abs().max().item()) < 1.0e-5
        assert float((pred["f_cld"] - ref_a["f_cld"]).abs().max().item()) < 1.0e-5
        assert float((pred["q_c"] - ref_m["q_c"]).abs().max().item()) > 1.0e-5
        assert float(unc.min().item()) > 0.5

        # --- Radiation ---
        rst = init_rad_self_distill_state(n_cells=n_s, nz=nz, device=dev, replay_size=1024)
        rst.steps_seen = rst.warmup_steps + 10
        with torch.no_grad():
            rst.net.head_a.bias.fill_(-1.5)
            rst.net.head_b.bias.fill_(+1.5)
            rst.ema_net.load_state_dict(rst.net.state_dict())
        rx = torch.randn((n_s, rst.net.d_in), device=dev) * 0.1
        cp = torch.full((nz, n_s), 1.0e6, device=dev)
        s_inc = torch.full((n_s,), 800.0, device=dev)
        alb = torch.full((n_s,), 0.2, device=dev)
        em = torch.full((n_s,), 0.98, device=dev)
        t_sfc = torch.full((n_s,), 290.0, device=dev)
        mu0 = torch.full((n_s,), 0.6, device=dev)
        rpred, runc = predict_rad_student_columns(
            rst, rx, cp, s_inc, alb, alb, alb, alb, em, t_sfc, mu0=mu0, use_cuda_graph=False,
        )
        t_max = torch.maximum(t_sfc, 250.0 + 50.0 * rx[:, :nz].float().amax(dim=1))
        with torch.no_grad():
            if amp_dtype is not None:
                with torch.amp.autocast(dev.type, dtype=amp_dtype):
                    qa, sa_r, qb, sb_r = rst.ema_net(rx)
                qa, sa_r, qb, sb_r = qa.float(), sa_r.float(), qb.float(), sb_r.float()
            else:
                qa, sa_r, qb, sb_r = rst.ema_net(rx)
            rref_a = apply_exact_rad_conservation_closure(
                qa, sa_r, cp, s_inc, alb, alb, alb, alb, em, t_sfc, mu0=mu0, t_col_max=t_max,
            )
            rref_m = apply_exact_rad_conservation_closure(
                0.5 * (qa + qb), 0.5 * (sa_r + sb_r), cp, s_inc, alb, alb, alb, alb, em, t_sfc, mu0=mu0, t_col_max=t_max,
            )
        assert float((rpred["olr"] - rref_a["olr"]).abs().max().item()) < 1.0e-3
        assert float((rpred["asr"] - rref_a["asr"]).abs().max().item()) < 1.0e-3
        assert float((rpred["olr"] - rref_m["olr"]).abs().max().item()) > 10.0
        assert float(runc.min().item()) > 0.5


def test_fcld_cap_straight_through_grad_and_zero_dry_guard() -> None:
    """Verify straight-through f_cld_cap flows grad to disp_k on thin clouds while zeroing dry air."""
    from aoba.crm_self_distill import apply_exact_conservation_closure

    nz = 4
    rho = torch.tensor([[1.1], [0.9], [0.7], [0.5]])
    dz = torch.full((nz, 1), 500.0)
    ex = torch.tensor([[0.99], [0.92], [0.85], [0.78]])
    t_col = torch.full((nz, 1), 280.0)
    # Layer 0: dry; Layers 1..3: near-saturated thin cloud (0 < q_cld < 3e-6)
    rh_col = torch.tensor([[0.30], [0.985], [0.985], [0.985]])
    p_col = C.P_REF * torch.pow(ex, 3.5)
    es = C.E_TRIPLE * torch.exp(17.67 * (t_col - C.T_FREEZE) / (t_col - 29.65))
    qs = C.EPS_WATER * es / (p_col - es)
    qn = rh_col * qs
    thm = (t_col * (1.0 + C.RV_OVER_RD * qn)) / ex
    z2 = torch.zeros((nz, 1))
    z1 = torch.zeros((1,))
    rp = torch.zeros((1, 10, nz))
    rp[:, 1, :] = -20.0
    rp[:, 2, :] = -20.0
    rp[:, 3, :] = -3.5  # thin cloud condensate 0 < q_cld < 3e-6
    rp[:, 7, :] = 0.0
    rp.requires_grad_(True)
    rs = torch.zeros((1, 3))
    out = apply_exact_conservation_closure(
        rp, rs, rho, dz, ex, torch.full((1,), 280.0), thm, qn,
        z2, z2, z2, z2, z2, z1, z1, z1, z1, 720.0,
    )
    q_cld = out["q_c"] + out["q_i"]
    assert float(q_cld[0, 0].item()) == 0.0 and float(out["f_cld"][0, 0].item()) == 0.0
    thin = (q_cld[1:, 0] > (2.0e-7 / 32.0)) & (q_cld[1:, 0] < 3.0e-6)
    assert bool(thin.any()), f"Expected thin cloud in layers 1..3, got q_cld={q_cld.T}"
    out["f_cld"].sum().backward()
    assert rp.grad is not None and torch.isfinite(rp.grad).all()
    assert float(rp.grad[0, 3, 1:][thin].min().item()) > 0.0


def test_perhead_mean_and_dqn_band_loss() -> None:
    """Verify per-head mean losses penalize anti-correlated heads and vertical dQn dipole errors."""
    from aoba.crm_self_distill import _compute_distill_loss

    nz, b = 12, 4
    ex = torch.linspace(0.98, 0.45, nz).unsqueeze(1).expand(nz, b).contiguous()
    dm = torch.full((nz, b), 600.0)
    thm_t = torch.linspace(295.0, 345.0, nz).unsqueeze(1).expand(nz, b).contiguous()
    qn_t = torch.linspace(0.014, 0.001, nz).unsqueeze(1).expand(nz, b).contiguous()
    z2 = torch.zeros((nz, b))
    z1 = torch.zeros((b,))
    tgt_p = torch.stack([thm_t, qn_t, z2, z2, z2, z2, z2, z2], dim=0).permute(2, 0, 1).contiguous()
    tgt_s = torch.zeros((b, 3))

    def _mk_pred(d_qn_a: torch.Tensor, d_qn_b: torch.Tensor, dp_a: float = 0.0, dp_b: float = 0.0) -> dict[str, torch.Tensor]:
        qn_a = qn_t + d_qn_a
        qn_b = qn_t + d_qn_b
        p_a = torch.full((b,), dp_a / 86400.0)
        p_b = torch.full((b,), dp_b / 86400.0)
        return {
            "theta_m": torch.cat([thm_t, thm_t], dim=1),
            "q_n": torch.cat([qn_a, qn_b], dim=1),
            "q_p": torch.zeros((nz, 2 * b)),
            "q_v": torch.cat([qn_a, qn_b], dim=1),
            "q_c": torch.zeros((nz, 2 * b)),
            "q_i": torch.zeros((nz, 2 * b)),
            "u": torch.zeros((nz, 2 * b)),
            "v": torch.zeros((nz, 2 * b)),
            "f_cld": torch.zeros((nz, 2 * b)),
            "precip_rain": torch.cat([p_a, p_b], dim=0),
            "precip_snow": torch.zeros((2 * b,)),
            "f_prec": torch.zeros((2 * b,)),
        }

    # Anti-correlated head precipitation bias (+4 vs -4 mm/d) must exceed zero-bias baseline
    l0, _, _ = _compute_distill_loss(None, None, tgt_p, tgt_s, ex, 720.0, dm=dm, pred_both=_mk_pred(z2, z2, 0.0, 0.0))
    la, _, _ = _compute_distill_loss(None, None, tgt_p, tgt_s, ex, 720.0, dm=dm, pred_both=_mk_pred(z2, z2, 4.0, -4.0))
    assert float(la.item()) > float(l0.item()) + 1.0

    # Vertical moisture dipole (-1e-4 low, +1e-4 high) must be strongly penalized by band dQn loss
    dip = torch.zeros((nz, b))
    dip[: nz // 2] = -1.0e-4
    dip[nz // 2 :] = +1.0e-4
    ld, _, _ = _compute_distill_loss(None, None, tgt_p, tgt_s, ex, 720.0, dm=dm, pred_both=_mk_pred(dip, dip))
    assert float(ld.item()) > float(l0.item()) + 50.0


def test_closure_warmstart_newton_and_centered_subgrid_pdf() -> None:
    """Verify warm-started 3-step Newton accuracy at qc=60 g/kg, (qc0,qi0) invariance, zero disp limit, and MPS parity."""
    from aoba import constants as C
    from aoba.crm_self_distill import apply_exact_conservation_closure
    from aoba.thermodynamics import saturation_adjustment

    nz, b = 16, 4
    dz = torch.full((nz, b), 100.0)
    ex = torch.linspace(0.995, 0.85, nz).unsqueeze(1).expand(nz, b).contiguous()
    pres = C.P_REF * (ex ** (C.CP_D / C.R_D))
    t_pre = torch.full((nz, b), 290.0)
    rho_d = pres / (C.R_D * t_pre)

    # Construct extreme foggy lowest layer (qc0 = 60 g/kg, qv0 = 10 g/kg)
    qv_a = torch.full((nz, b), 0.004)
    qc_a = torch.zeros((nz, b))
    qi_a = torch.zeros((nz, b))
    qv_a[0] = 0.010
    qc_a[0] = 0.060
    qn_a = qv_a + qc_a + qi_a
    thm_a = (t_pre / ex) * (1.0 + C.RV_OVER_RD * qv_a)

    # Same conserved (t_li*, qn_trans) represented with qc0 = 55 g/kg (12.5 K cooler t_pre, still warm liquid)
    t_li_0 = t_pre - (C.L_V0 * qc_a) / C.CP_D
    qc_b = torch.zeros_like(qc_a)
    qc_b[0] = 0.055
    qv_b = qn_a - qc_b
    qi_b = torch.zeros_like(qi_a)
    t_pre_b = t_li_0 + (C.L_V0 * qc_b) / C.CP_D
    thm_b = (t_pre_b / ex) * (1.0 + C.RV_OVER_RD * qv_b)

    # Zero mass flux (rp[1]=-30), zero fallout (rp[2]=-30), near-zero dispersion (rp[3]=-20)
    raw_prof = torch.full((b, 11, nz), -20.0)
    raw_prof[:, 0, :] = -20.0
    raw_prof[:, 1, :] = -30.0
    raw_prof[:, 2, :] = -30.0
    raw_prof[:, 3, :] = -20.0
    raw_prof[:, 4, :] = -20.0
    raw_prof[:, 7, :] = 0.0
    raw_scal = torch.full((b, 3), -20.0)
    z1 = torch.zeros((b,))

    out_a_cpu = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho_d, dz, ex, t_pre[0], thm_a, qn_a,
        torch.zeros_like(qn_a), qc_a, qi_a,
        torch.zeros_like(qn_a), torch.zeros_like(qn_a),
        z1, z1, z1, z1, 720.0,
    )
    out_b_cpu = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho_d, dz, ex, t_pre_b[0], thm_b, qn_a,
        torch.zeros_like(qn_a), qc_b, qi_b,
        torch.zeros_like(qn_a), torch.zeros_like(qn_a),
        z1, z1, z1, z1, 720.0,
    )

    t_ref, qv_ref, qc_ref, qi_ref = saturation_adjustment(t_li_0[0], pres[0], qn_a[0])
    t_out_a = (out_a_cpu["theta_m"][0] * ex[0]) / (1.0 + C.RV_OVER_RD * out_a_cpu["q_v"][0])
    assert float((t_out_a - t_ref).abs().max().item()) < 0.1, (
        f"Warm-started Newton error too large at qc=60 g/kg: t_out={t_out_a[0]:.3f} vs t_ref={t_ref[0]:.3f}"
    )
    assert float((out_a_cpu["q_c"][0] - qc_ref).abs().max().item()) < 1.0e-4
    # Invariance to (qc0, qi0) at fixed (t_li*, qn_trans)
    assert float((out_a_cpu["q_c"] - out_b_cpu["q_c"]).abs().max().item()) < 1.0e-4
    t_out_b = (out_b_cpu["theta_m"][0] * ex[0]) / (1.0 + C.RV_OVER_RD * out_b_cpu["q_v"][0])
    assert float((t_out_a - t_out_b).abs().max().item()) < 0.1

    # Check zero over-condensation when disp_k -> 0 at moderate qc = 5 g/kg
    qc_m = torch.zeros_like(qc_a)
    qc_m[0] = 0.005
    qn_m = qv_a + qc_m
    thm_m = (t_pre / ex) * (1.0 + C.RV_OVER_RD * qv_a)
    out_m = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho_d, dz, ex, t_pre[0], thm_m, qn_m,
        torch.zeros_like(qn_m), qc_m, qi_a,
        torch.zeros_like(qn_m), torch.zeros_like(qn_m),
        z1, z1, z1, z1, 720.0,
    )
    _, _, qc_m_ref, _ = saturation_adjustment(
        t_pre[0] - (C.L_V0 * qc_m[0]) / C.CP_D, pres[0], qn_m[0]
    )
    assert float((out_m["q_c"][0] - qc_m_ref).abs().max().item()) < 5.0e-5

    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        out_a_mps = apply_exact_conservation_closure(
            raw_prof.to(dev), raw_scal.to(dev), rho_d.to(dev), dz.to(dev), ex.to(dev),
            t_pre[0].to(dev), thm_a.to(dev), qn_a.to(dev),
            torch.zeros_like(qn_a, device=dev), qc_a.to(dev), qi_a.to(dev),
            torch.zeros_like(qn_a, device=dev), torch.zeros_like(qn_a, device=dev),
            z1.to(dev), z1.to(dev), z1.to(dev), z1.to(dev), 720.0,
        )
        for key in ("theta_m", "q_v", "q_c", "q_i", "q_p", "f_cld"):
            d_k = float((out_a_cpu[key] - out_a_mps[key].cpu()).abs().max().item())
            assert d_k < 5.0e-3 if key == "theta_m" else d_k < 2.0e-5, f"Closure MPS parity failed for {key}: {d_k:.3e}"


def test_crm_distill_mixed_phase_bce_and_pressure_bands() -> None:
    """Verify mixed-phase ice-fraction BCE prevents vanishing gradients at T=-35C and pressure bands work on 64 levels."""
    from aoba import constants as C
    from aoba.crm_self_distill import _compute_distill_loss

    nz, b = 64, 4
    # Pressure profile spanning 1000 hPa (surface) to ~1 hPa (90 km high-top)
    p_1d = torch.logspace(5.0, 2.0, nz)
    ex_1d = (p_1d / C.P_REF) ** (C.R_D / C.CP_D)
    ex = ex_1d.unsqueeze(1).expand(nz, b).contiguous()
    dm = torch.full((nz, b), 150.0)
    # Place thin supercooled ice cloud (q_cld = 1e-5 kg/kg, f_ice_tgt = 1.0) at T = -35 C (~300 hPa)
    k_ice = int(torch.argmin((p_1d - 30000.0).abs()).item())
    t_prof = torch.full((nz, b), 260.0)
    t_prof[k_ice] = C.T_FREEZE - 35.0
    qi_t = torch.zeros((nz, b))
    qc_t = torch.zeros((nz, b))
    qi_t[k_ice] = 1.0e-5
    qn_t = torch.full((nz, b), 1.0e-4)
    thm_t = (t_prof / ex) * (1.0 + C.RV_OVER_RD * (qn_t - qi_t))
    tgt_p = torch.stack([thm_t, qn_t, torch.zeros_like(qn_t), qc_t, qi_t,
                         torch.zeros_like(qn_t), torch.zeros_like(qn_t), torch.zeros_like(qn_t)], dim=0).permute(2, 0, 1).contiguous()
    tgt_s = torch.zeros((b, 3))

    # Optimize single learnable logit initialized at sigmoid = 0.85 (logit ~ +1.7346)
    fi_logit = torch.nn.Parameter(torch.full((nz, 2 * b), 1.7346))
    opt = torch.optim.Adam([fi_logit], lr=0.25)
    for _ in range(40):
        opt.zero_grad()
        fi_sig = torch.sigmoid(fi_logit)
        q_cld2 = torch.cat([qc_t + qi_t, qc_t + qi_t], dim=1)
        pred_both = {
            "theta_m": torch.cat([thm_t, thm_t], dim=1),
            "q_n": torch.cat([qn_t, qn_t], dim=1),
            "q_p": torch.zeros((nz, 2 * b)),
            "q_v": torch.cat([qn_t - q_cld2[:, :b], qn_t - q_cld2[:, :b]], dim=1),
            "q_c": q_cld2 * (1.0 - fi_sig),
            "q_i": q_cld2 * fi_sig,
            "u": torch.zeros((nz, 2 * b)),
            "v": torch.zeros((nz, 2 * b)),
            "f_cld": torch.zeros((nz, 2 * b)),
            "precip_rain": torch.zeros((2 * b,)),
            "precip_snow": torch.zeros((2 * b,)),
            "f_prec": torch.zeros((2 * b,)),
        }
        loss, _, _ = _compute_distill_loss(
            None, None, tgt_p, tgt_s, ex, 720.0, dm=dm, pred_both=pred_both, f_ice_logit_both=fi_logit
        )
        assert torch.isfinite(loss)
        loss.backward()
        assert fi_logit.grad is not None and float(fi_logit.grad[k_ice].abs().mean().item()) > 0.0
        opt.step()

    fi_final = float(torch.sigmoid(fi_logit[k_ice]).mean().item())
    assert fi_final > 0.99, f"Expected mixed-phase BCE to drive f_ice > 0.99 at -35C, got {fi_final:.4f}"


def test_v67_sc_subgrid_condensation_no_gradient_death() -> None:
    """Verify convex-hull cubic subgrid condensation avoids exp(-1/x) gradient death and guards RH <= 50%."""
    import math
    import os

    from aoba.crm_self_distill import (
        CRM_DISTILL_CLOSURE_VERSION,
        apply_exact_conservation_closure,
    )

    assert CRM_DISTILL_CLOSURE_VERSION == 76
    nz, b = 8, 2
    dt = 720.0
    p_val = 97500.0
    t_val = 289.0
    ex_val = (p_val / C.P_REF) ** C.KAPPA_D
    rho_val = p_val / (C.R_D * t_val)
    es_val = 611.2 * math.exp(17.67 * (t_val - C.T_FREEZE) / (t_val - 29.65))
    qs_val = C.EPS_WATER * es_val / (p_val - es_val)

    rho = torch.full((nz, b), rho_val, dtype=torch.float32)
    dz = torch.full((nz, b), 120.0, dtype=torch.float32)
    ex = torch.full((nz, b), ex_val, dtype=torch.float32)
    # Use a single target Sc level at k=3 with RH = 75.6% (column 0) and RH = 45% (column 1)
    qn = torch.full((nz, b), 0.40 * qs_val, dtype=torch.float32)
    qn[3, 0] = 0.756 * qs_val
    qn[3, 1] = 0.45 * qs_val
    qc = torch.zeros_like(qn)
    qi = torch.zeros_like(qn)
    qp = torch.zeros_like(qn)
    u = torch.zeros_like(qn)
    v = torch.zeros_like(qn)
    thm = (t_val * (1.0 + C.RV_OVER_RD * qn)) / ex
    tsfc = torch.full((b,), 291.0, dtype=torch.float32)
    z_b = torch.zeros((b,), dtype=torch.float32)

    # 1. Non-zero gradient at clear-sky logit rp[3] = -5.0 and convergence to target Sc cloud
    rp = torch.full((1, 10, nz), -12.0, dtype=torch.float32)
    rp[:, 0, :] = -10.0  # minimal subcloud evaporation
    rp[:, 1, :] = -20.0  # no convective plume
    rp[:, 2, :] = -12.0  # no autoconversion fallout
    rp[:, 3, :] = -5.0   # clear-sky initial logit (would hit softplus(-40) ~ 0 in v66)
    rp[:, 4, :] = -12.0  # liquid phase
    rp[:, 7, :] = -2.0
    rp_p = rp.clone().requires_grad_(True)
    rs_p = torch.zeros((1, 3), dtype=torch.float32)

    qc_tgt = 2.32e-5
    fc_tgt = 0.90
    opt = torch.optim.Adam([rp_p, rs_p], lr=0.25)
    grad0 = 0.0
    for step in range(150):
        opt.zero_grad()
        out = apply_exact_conservation_closure(
            rp_p.expand(b, -1, -1), rs_p.expand(b, -1),
            rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, dt,
        )
        loss = (
            ((out["q_c"][3, 0] - qc_tgt) * 5.0e4).square()
            + ((out["f_cld"][3, 0] - fc_tgt) * 2.0).square()
        )
        loss.backward()
        if step == 0:
            assert rp_p.grad is not None
            grad0 = float(rp_p.grad[0, 3, 3].abs().item())
            assert grad0 > 1.0e-7, f"Expected non-vanishing gradient at rp[3]=-5.0, got {grad0:.3e}"
        opt.step()

    with torch.no_grad():
        out_fin = apply_exact_conservation_closure(
            rp_p.expand(b, -1, -1), rs_p.expand(b, -1),
            rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, dt,
        )
        qc_fin = float(out_fin["q_c"][3, 0].item())
        fc_fin = float(out_fin["f_cld"][3, 0].item())
        assert abs(qc_fin - qc_tgt) / qc_tgt < 0.05, f"Expected q_c ~ {qc_tgt:.3e}, got {qc_fin:.3e}"
        assert abs(fc_fin - fc_tgt) / fc_tgt < 0.05, f"Expected f_cld ~ {fc_tgt:.3f}, got {fc_fin:.3f}"

        # 2. Exact Sahara zero-veil guard: RH = 45% (qn <= 0.5 * qs) gives q_c == 0 even at rp[3] = +10
        rp_max = rp_p.detach().clone()
        rp_max[:, 3, :] = 10.0
        rp_max[:, 7, :] = 10.0
        out_dry = apply_exact_conservation_closure(
            rp_max.expand(b, -1, -1), rs_p.expand(b, -1),
            rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, dt,
        )
        assert float(out_dry["q_c"][3, 1].item()) == 0.0
        assert float(out_dry["f_cld"][3, 1].item()) == 0.0

        # 3. CPU <-> MPS parity when MPS tests are enabled
        if torch.backends.mps.is_available() and os.environ.get("AOBA_ALLOW_MPS_TESTS") == "1":
            dev = torch.device("mps")
            out_cpu = apply_exact_conservation_closure(
                rp_p.detach().expand(b, -1, -1), rs_p.detach().expand(b, -1),
                rho, dz, ex, tsfc, thm, qn, qp, qc, qi, u, v, z_b, z_b, z_b, z_b, dt,
            )
            out_mps = apply_exact_conservation_closure(
                rp_p.detach().expand(b, -1, -1).to(dev), rs_p.detach().expand(b, -1).to(dev),
                rho.to(dev), dz.to(dev), ex.to(dev), tsfc.to(dev), thm.to(dev), qn.to(dev),
                qp.to(dev), qc.to(dev), qi.to(dev), u.to(dev), v.to(dev),
                z_b.to(dev), z_b.to(dev), z_b.to(dev), z_b.to(dev), dt,
            )
            for key in ("q_c", "q_i", "q_v", "f_cld", "theta_m"):
                max_diff = float((out_cpu[key] - out_mps[key].cpu()).abs().max().item())
                assert max_diff < 1.0e-5, f"CPU/MPS mismatch on {key}: {max_diff:.3e}"


def test_rad_and_crm_grad_updates_sync_no_modulo_deadlock() -> None:
    """Verify bucket-crossing telemetry sync updates EMA RMSE when grad_updates % n_steps != 0."""
    from aoba.crm_self_distill import (
        init_crm_self_distill_state,
        init_rad_self_distill_state,
        train_rad_student_online,
        train_student_online,
    )

    torch.manual_seed(42)
    nz, b = 8, 96
    dev = torch.device("cpu")

    # 1. Radiation: grad_updates = 5058 (== 2 mod 4), high_err forces n_steps = 8 (== 0 mod 4)
    rd = init_rad_self_distill_state(n_cells=64, nz=nz, device=dev, stride=4, warmup_steps=6, hidden_dim=32, replay_size=2048)
    rd.steps_seen = 100
    rd.grad_updates = 5058
    rd.ema_val_rmse_olr = 15.0
    rd.ema_val_rmse_asr = 20.0
    xr = torch.randn((b, rd.net.d_in)) * 0.1
    cpr = torch.full((b, nz), 500.0)
    csr = torch.zeros((b, 8))
    csr[:, 0] = 300.0
    csr[:, 6] = 285.0
    csr[:, 7] = 0.5
    tqr = torch.zeros((b, nz))
    tsr = torch.zeros((b, 7))
    tsr[:, 5] = 240.0
    tsr[:, 6] = 250.0
    rd.replay.push(xr.repeat(8, 1), cpr.repeat(8, 1), csr.repeat(8, 1), tqr.repeat(8, 1), tsr.repeat(8, 1))
    assert rd.replay.ring_size >= 512
    train_rad_student_online(rd, xr, cpr, csr, tqr, tsr, n_grad_steps=4, batch_size=32)
    assert rd.grad_updates == 5066
    assert rd.ema_val_rmse_olr != 15.0, "RAD ema_val_rmse_olr deadlocked on grad_updates % 4"
    assert rd.ema_val_rmse_asr != 20.0, "RAD ema_val_rmse_asr deadlocked on grad_updates % 4"

    # 2. CRM: odd grad_updates = 5055 with n_steps = 2 (sync_every_g = 16 -> crosses 5056 boundary)
    cd = init_crm_self_distill_state(n_cells=64, nz=nz, device=dev, stride=4, warmup_steps=10, hidden_dim=32, replay_size=512)
    cd.steps_seen = 100
    cd.grad_updates = 5055
    cd.ema_val_rmse_thm = 0.55
    cd.ema_val_rmse_qn = 5.0e-4
    xc = torch.randn((b, cd.net.d_in)) * 0.1
    cpc = torch.zeros((b, 10, nz))
    cpc[:, 0, :] = 1.0      # rho_d
    cpc[:, 1, :] = 500.0    # dz_c
    cpc[:, 2, :] = 0.95     # exner
    cpc[:, 3, :] = 300.0    # theta_m
    cpc[:, 4, :] = 5.0e-3   # q_n
    csc = torch.zeros((b, 7))
    csc[:, 0] = 288.0       # t_sfc
    tpc = torch.zeros((b, 8, nz))
    tpc[:, 0, :] = 300.0
    tpc[:, 1, :] = 5.0e-3
    tpc[:, 2, :] = 5.0e-3
    tsc = torch.zeros((b, 3))
    train_student_online(cd, xc, cpc, csc, tpc, tsc, 720.0, n_grad_steps=2, batch_size=32)
    assert cd.grad_updates == 5057
    assert cd.ema_val_rmse_thm != 0.55, "CRM ema_val_rmse_thm deadlocked on grad_updates % 16"


def test_rad_extract_features_v4_clear_air_re_zero_masked_cpu_mps_parity() -> None:
    """Verify RAD v4 zero-masks r_e,liq (q_c <= 1e-7) and r_e,ice (q_i <= 1e-8) in both Python and Metal kernels."""
    import math
    import os

    from aoba.crm_self_distill import RAD_FEATURE_VERSION, extract_rad_distill_features

    assert RAD_FEATURE_VERSION == 4
    nz, nc, cs = 10, 16, 2
    m = nc * cs
    pres = torch.linspace(98000.0, 10000.0, nz).unsqueeze(1).expand(nz, m).contiguous()
    temp = torch.linspace(290.0, 215.0, nz).unsqueeze(1).expand(nz, m).contiguous()
    dz = torch.full((nz, nc), 1000.0)
    rho = (pres / (C.R_D * temp)).contiguous()
    qv = torch.full((nz, m), 0.004)
    qc = torch.zeros((nz, m))
    qi = torch.zeros((nz, m))
    qc[2, :] = 3.0e-5
    qc[3, :] = 1.0e-7  # exactly at threshold -> masked to 0
    qi[6, :] = 2.0e-5
    qi[7, :] = 1.0e-8  # exactly at threshold -> masked to 0
    t_sfc = torch.full((m,), 290.0)
    alb = torch.full((m,), 0.15)
    emiss = torch.full((m,), 0.98)
    mu0 = torch.full((m,), 0.6)
    s_toa = torch.full((m,), 1361.0)
    re_l_arr = torch.full((nz, m), 16.0)
    re_i_arr = torch.full((nz, m), 60.0)

    x_arr_c, _, _ = extract_rad_distill_features(
        pres, temp, dz, rho, qv, qc, qi, t_sfc, alb, alb, alb, alb, emiss, mu0, s_toa,
        co2_ppmv=284.317, re_liq_c=re_l_arr, re_ice_c=re_i_arr, cell_sub=cs,
    )
    x_sca_c, _, _ = extract_rad_distill_features(
        pres, temp, dz, rho, qv, qc, qi, t_sfc, alb, alb, alb, alb, emiss, mu0, s_toa,
        co2_ppmv=284.317, re_liq_c=16.0, re_ice_c=60.0, cell_sub=cs,
    )
    assert torch.allclose(x_arr_c, x_sca_c, atol=1.0e-6)
    exp_rel = math.log(16.0 / 10.0)
    exp_rei = math.log(60.0 / 30.0)
    for k in range(nz):
        assert abs(float(x_arr_c[0, 12 * nz + k].item()) - (exp_rel if k == 2 else 0.0)) < 1.0e-5
        assert abs(float(x_arr_c[0, 13 * nz + k].item()) - (exp_rei if k == 6 else 0.0)) < 1.0e-5

    if torch.backends.mps.is_available() and os.environ.get("AOBA_ALLOW_MPS_TESTS") == "1":
        dev = torch.device("mps")
        x_arr_m, _, _ = extract_rad_distill_features(
            pres.to(dev), temp.to(dev), dz.to(dev), rho.to(dev), qv.to(dev), qc.to(dev), qi.to(dev),
            t_sfc.to(dev), alb.to(dev), alb.to(dev), alb.to(dev), alb.to(dev), emiss.to(dev),
            mu0.to(dev), s_toa.to(dev), co2_ppmv=284.317,
            re_liq_c=re_l_arr.to(dev), re_ice_c=re_i_arr.to(dev), cell_sub=cs,
        )
        x_sca_m, _, _ = extract_rad_distill_features(
            pres.to(dev), temp.to(dev), dz.to(dev), rho.to(dev), qv.to(dev), qc.to(dev), qi.to(dev),
            t_sfc.to(dev), alb.to(dev), alb.to(dev), alb.to(dev), alb.to(dev), emiss.to(dev),
            mu0.to(dev), s_toa.to(dev), co2_ppmv=284.317,
            re_liq_c=16.0, re_ice_c=60.0, cell_sub=cs,
        )
        assert float((x_arr_m.cpu() - x_arr_c).abs().max().item()) < 1.0e-5
        assert float((x_sca_m.cpu() - x_sca_c).abs().max().item()) < 1.0e-5


def test_estimate_student_re_liq_incloud_fcld_and_wmod() -> None:
    """Verify student r_e,liq in-cloud reconstruction prevents 4 um collapse and preserves Twomey sensitivity."""
    from aoba.coupled_model import _estimate_student_re_liq

    nz, nc, n_sub = 4, 2, 4
    m = nc * n_sub
    rho_c = torch.full((nz, m), 1.0)
    qc_c = torch.full((nz, m), 2.0e-5)
    f_cld = torch.full((nz, nc), 0.05)  # f_tile=0.25 -> f_sub=0.20 -> q_c,in = 1.0e-4 kg/kg
    ccn_low = torch.full((nz, nc), 4.0e7)
    ccn_high = torch.full((nz, nc), 8.0e7)
    is_ocn = torch.ones((m,), dtype=torch.bool)
    qke = torch.full((nz, m), 0.24)  # w_eff = 0.4 m/s -> w_mod = 1.0

    re_no_fcld = _estimate_student_re_liq(
        rho_c, qc_c, ccn_low, None, is_ocn, None, slice(0, nc), n_sub, 10.8,
    )
    re_low = _estimate_student_re_liq(
        rho_c, qc_c, ccn_low, None, is_ocn, None, slice(0, nc), n_sub, 10.8,
        f_cld_cell=f_cld, qke_sub=qke, f_sub_min=1.0 / 576.0,
    )
    re_high = _estimate_student_re_liq(
        rho_c, qc_c, ccn_high, None, is_ocn, None, slice(0, nc), n_sub, 10.8,
        f_cld_cell=f_cld, qke_sub=qke, f_sub_min=1.0 / 576.0,
    )
    assert float(re_no_fcld.mean().item()) < 7.0
    assert 9.0 <= float(re_low.mean().item()) <= 13.0, f"Expected ~9-13 um, got {float(re_low.mean().item()):.2f}"
    assert float(re_high.mean().item()) < float(re_low.mean().item()), "Expected monotonic Twomey response"


def test_distill_loss_ood_reweighting_and_high_lwp_regime_bias() -> None:
    """Verify OOD importance reweighting (0.02 vs 1.0) and LWP >= 100 regime mean-bias term."""
    from aoba.crm_self_distill import _compute_distill_loss

    nz, b = 4, 4
    exner = torch.full((nz, b), 0.9)
    dm = torch.full((nz, b), 100.0)
    # Build identical base predictions/targets with one extreme OOD outlier (col 3)
    def _mk_pred(qc_err: torch.Tensor) -> dict[str, torch.Tensor]:
        qc = torch.full((nz, b), 5.0e-5) + qc_err
        qn = torch.full((nz, b), 5.0e-3)
        qi = torch.zeros((nz, b))
        qp = torch.zeros((nz, b))
        return {
            "theta_m": torch.full((nz, b), 300.0),
            "q_v": qn - qc - qi,
            "q_n": qn,
            "q_p": qp,
            "q_c": qc,
            "q_i": qi,
            "u": torch.zeros((nz, b)),
            "v": torch.zeros((nz, b)),
            "f_cld": torch.full((nz, b), 0.2),
            "precip_rain": torch.zeros((b,)),
            "precip_snow": torch.zeros((b,)),
            "f_prec": torch.zeros((b,)),
        }

    tgt_p = torch.zeros((b, 8, nz))
    tgt_p[:, 0, :] = 300.0
    tgt_p[:, 1, :] = 5.0e-3
    tgt_p[:, 3, :] = 5.0e-5
    tgt_p[:, 7, :] = 0.2
    tgt_s = torch.zeros((b, 3))

    # Outlier in col 3 only (huge qc error); verify strat_mask=[T,T,T,F] gives 0.15 relative weight
    qc_err_ood = torch.zeros((nz, b))
    qc_err_ood[:, 3] = 2.0e-3
    pred_ood = _mk_pred(qc_err_ood)
    pred_zero = _mk_pred(torch.zeros((nz, b)))
    loss_all_strat, _, _ = _compute_distill_loss(
        pred_ood, pred_ood, tgt_p, tgt_s, exner, 720.0, dm=dm,
        strat_mask=torch.ones((b,), dtype=torch.bool),
    )
    loss_col3_ood, _, _ = _compute_distill_loss(
        pred_ood, pred_ood, tgt_p, tgt_s, exner, 720.0, dm=dm,
        strat_mask=torch.tensor([True, True, True, False]),
    )
    loss_base, _, _ = _compute_distill_loss(
        pred_zero, pred_zero, tgt_p, tgt_s, exner, 720.0, dm=dm,
        strat_mask=torch.tensor([True, True, True, False]),
    )
    assert float(loss_all_strat.item()) > 4.0 * float(loss_col3_ood.item()), (
        f"Expected OOD reweighting to sharply suppress col-3 outlier loss "
        f"(all_strat={loss_all_strat.item():.2f}, ood={loss_col3_ood.item():.2f})"
    )
    assert float(loss_col3_ood.item()) > float(loss_base.item())

    # Verify high-LWP (>= 100 g/m^2) regime bias term strictly activates with qc_in
    qc_in_hi = torch.full((nz, b), 4.0e-4)  # LWP_in = 4 * 100 * 4e-4 * 1000 = 160 g/m^2 >= 100
    qc_err_bias = torch.full((nz, b), -2.0e-5)  # -8 g/m^2 uniform bias
    pred_bias = _mk_pred(qc_err_bias)
    loss_no_qcin, _, _ = _compute_distill_loss(
        pred_bias, pred_bias, tgt_p, tgt_s, exner, 720.0, dm=dm,
        strat_mask=torch.ones((b,), dtype=torch.bool),
    )
    loss_with_qcin, _, _ = _compute_distill_loss(
        pred_bias, pred_bias, tgt_p, tgt_s, exner, 720.0, dm=dm,
        strat_mask=torch.ones((b,), dtype=torch.bool),
        qc_in=qc_in_hi,
    )
    assert float(loss_with_qcin.item()) > float(loss_no_qcin.item()) + 0.1, (
        f"Expected m_l_hi bias term to increase loss (no_qcin={loss_no_qcin.item():.4f}, "
        f"with_qcin={loss_with_qcin.item():.4f})"
    )


def test_train_student_online_honors_min_replay_override() -> None:
    """Verify min_replay_override defers AdamW updates until replay fills and resets to 0 once triggered."""
    from aoba.crm_self_distill import init_crm_self_distill_state, train_student_online

    nz, n_cells = 8, 64
    dev = torch.device("cpu")
    st = init_crm_self_distill_state(
        n_cells=n_cells, nz=nz, device=dev,
        stride=4, warmup_steps=4, dwell_steps=4, hidden_dim=32, replay_size=512,
    )
    st.steps_seen = st.warmup_steps + 1200
    st.grad_updates = 10
    st.min_replay_override = 128
    d_in = int(st.replay.d_in)

    def _push_step(b: int = 64) -> None:
        x = torch.zeros((b, d_in), device=dev)
        cp = torch.zeros((b, 10, nz), device=dev)
        cp[:, 0, :] = 1.0     # rho_d
        cp[:, 1, :] = 200.0   # dz_c
        cp[:, 2, :] = 0.95    # exner
        cp[:, 3, :] = 300.0   # thm_post_ls
        cp[:, 4, :] = 5.0e-3  # qn_post_ls
        cs = torch.zeros((b, 7), device=dev)
        cs[:, 0] = 290.0
        tp = torch.zeros((b, 8, nz), device=dev)
        tp[:, 0, :] = 300.0
        tp[:, 1, :] = 5.0e-3
        ts = torch.zeros((b, 3), device=dev)
        train_student_online(st, x, cp, cs, tp, ts, dt=720.0, n_grad_steps=1, batch_size=32)

    _push_step(64)
    assert st.replay.size == 64
    assert st.grad_updates == 10, "Should defer AdamW while replay.size < min_replay_override"
    assert st.min_replay_override == 128

    _push_step(64)
    assert st.replay.size == 128
    assert st.grad_updates == 11, "Should run AdamW once replay.size reaches min_replay_override"
    assert st.min_replay_override == 0, "Should reset min_replay_override to 0 after triggering"


def test_train_student_online_small_pool_and_lower_override() -> None:
    """Verify throughput-scaled override can lower min_replay and b_fresh<=8 unlocks at 1024."""
    from aoba.crm_self_distill import init_crm_self_distill_state, train_student_online

    nz, n_cells = 8, 64
    dev = torch.device("cpu")

    def _make_batch(st_obj, b: int):
        d_in = int(st_obj.replay.d_in)
        x = torch.zeros((b, d_in), device=dev)
        cp = torch.zeros((b, 10, nz), device=dev)
        cp[:, 0, :] = 1.0
        cp[:, 1, :] = 200.0
        cp[:, 2, :] = 0.95
        cp[:, 3, :] = 300.0
        cp[:, 4, :] = 5.0e-3
        cs = torch.zeros((b, 7), device=dev)
        cs[:, 0] = 290.0
        tp = torch.zeros((b, 8, nz), device=dev)
        tp[:, 0, :] = 300.0
        tp[:, 1, :] = 5.0e-3
        ts = torch.zeros((b, 3), device=dev)
        return x, cp, cs, tp, ts

    # Case 1: explicit override=1024 lowers post-warmup gate from 2048 to 1024 (b_fresh > 8)
    st1 = init_crm_self_distill_state(
        n_cells=n_cells, nz=nz, device=dev,
        stride=4, warmup_steps=4, dwell_steps=4, hidden_dim=32, replay_size=4096,
    )
    st1.steps_seen = st1.warmup_steps + 1200
    st1.grad_updates = 10
    st1.ema_val_rmse_thm = 0.55
    st1.min_replay_override = 1024
    train_student_online(st1, *_make_batch(st1, 1008), dt=720.0, n_grad_steps=1, batch_size=32)
    assert st1.replay.size == 1008
    assert st1.grad_updates == 10
    assert st1.min_replay_override == 1024
    train_student_online(st1, *_make_batch(st1, 16), dt=720.0, n_grad_steps=1, batch_size=32)
    assert st1.replay.size == 1024
    assert st1.grad_updates == 11
    assert st1.min_replay_override == 0

    # Case 2: sparse pool (b_fresh=4 <= 8) with min_replay_override=0 unlocks at 1024
    st2 = init_crm_self_distill_state(
        n_cells=n_cells, nz=nz, device=dev,
        stride=4, warmup_steps=4, dwell_steps=4, hidden_dim=32, replay_size=4096,
    )
    st2.steps_seen = st2.warmup_steps + 1200
    st2.grad_updates = 10
    st2.ema_val_rmse_thm = 0.55
    st2.min_replay_override = 0
    # Pre-fill 1020 rows directly in replay to test b_fresh=4 boundary cheaply
    st2.replay.push(*_make_batch(st2, 1020))
    assert st2.replay.size == 1020
    # Pushing b_fresh=4 reaches 1024 and unlocks AdamW immediately
    train_student_online(st2, *_make_batch(st2, 4), dt=720.0, n_grad_steps=1, batch_size=32)
    assert st2.replay.size == 1024
    assert st2.grad_updates == 11


def test_pack_teacher_targets_density_consistent_water() -> None:
    """Verify rho_post/rho_pre rescaling preserves exact column water and q_c + q_i <= q_n."""
    from aoba.crm_self_distill import pack_teacher_context_and_targets

    nz, nc = 8, 4
    dz = torch.linspace(100.0, 500.0, nz).view(nz, 1).expand(nz, nc).clone()
    rho_pre = torch.linspace(1.2, 0.3, nz).view(nz, 1).expand(nz, nc).clone()
    # +/-5% vertical dry-air density redistribution resembling RK3-HEVI hydrostatic rebound
    redist = torch.linspace(0.95, 1.05, nz).view(nz, 1).expand(nz, nc)
    rho_post = rho_pre * redist
    ex = torch.full((nz, nc), 0.9)
    z0 = torch.zeros((nc,))
    thm = torch.full((nz, nc), 300.0)
    qv_po = torch.full((nz, nc), 4.0e-3)
    qc_po = torch.full((nz, nc), 3.0e-4)
    qi_po = torch.full((nz, nc), 2.0e-4)
    qn_po = qv_po + qc_po + qi_po
    qp_po = torch.full((nz, nc), 1.0e-4)
    u = torch.zeros((nz, nc))

    _, _, tgt_p, _ = pack_teacher_context_and_targets(
        rho_pre, dz, ex, torch.full((nc,), 290.0),
        thm, qn_po, qp_po, qc_po, qi_po, u, u,
        z0, z0, z0, z0,
        thm, qn_po, qp_po, qc_po, qi_po, u, u,
        z0, z0, torch.full((nz, nc), 0.3), z0,
        rho_post=rho_post,
    )
    qn_t = tgt_p[:, 1, :].T
    qp_t = tgt_p[:, 2, :].T
    qc_t = tgt_p[:, 3, :].T
    qi_t = tgt_p[:, 4, :].T
    w_post_true = (rho_post * dz * (qn_po + qp_po)).sum(dim=0)
    w_tgt_static = (rho_pre * dz * (qn_t + qp_t)).sum(dim=0)
    assert torch.allclose(w_tgt_static, w_post_true, rtol=1.0e-5, atol=1.0e-5)
    assert bool((qc_t + qi_t <= qn_t + 1.0e-12).all())
    assert torch.allclose(tgt_p[:, 0, :].T, thm, atol=1.0e-6)


def test_blelloch_ice_sedimentation_scan_fwd_and_bwd_parity() -> None:
    """Blelloch O(log Nz) ice-sedimentation scan matches sequential recurrence in fwd & bwd (<1e-5)."""
    import math
    from aoba import constants as C
    from aoba.crm_self_distill import _solve_ice_sedimentation_blelloch

    torch.manual_seed(42)
    nz_c, batch = 44, 16
    dm = torch.rand((nz_c, batch), dtype=torch.float64) * 500.0 + 50.0
    qi = (torch.rand((nz_c, batch), dtype=torch.float64) * 2.0e-4).requires_grad_(True)
    qc = (torch.rand((nz_c, batch), dtype=torch.float64) * 1.0e-4).requires_grad_(True)
    qv = (torch.rand((nz_c, batch), dtype=torch.float64) * 5.0e-3).requires_grad_(True)
    t_base = (torch.linspace(295.0, 210.0, nz_c, dtype=torch.float64).unsqueeze(1).expand(nz_c, batch)
              + torch.randn((nz_c, batch), dtype=torch.float64) * 3.0).requires_grad_(True)
    f_cld = torch.rand((nz_c, batch), dtype=torch.float64)
    w_wb = torch.rand((nz_c, batch), dtype=torch.float64) * 2.0e-2
    # Span c_sed_i across 1e-4 to 100.0 (extreme stiff settling)
    c_sed = torch.exp(torch.linspace(math.log(1.0e-4), math.log(100.0), nz_c, dtype=torch.float64)).unsqueeze(1).expand(nz_c, batch).clone().requires_grad_(True)

    # Sequential reference recurrence
    def _ref_seq(dm_, qi_, qc_, qv_, tb_, fc_, wb_, cs_):
        f_dn = torch.zeros_like(qi_[0])
        qi_l, qc_l, qv_l, tb_l, wb_l, ms_l = [], [], [], [], [], []
        for k_s in range(nz_c - 1, -1, -1):
            m_loc = dm_[k_s] * qi_[k_s]
            m_av = m_loc + f_dn
            if k_s > 0:
                m_st = m_av / (1.0 + cs_[k_s])
                f_out = m_av - m_st
            else:
                m_st = m_av
                f_out = torch.zeros_like(m_av)
            f_dn = f_out
            m_gain = torch.clamp(m_st - m_loc, min=0.0)
            w_sub = (1.0 - fc_[k_s].detach()) * wb_[k_s]
            dm_sub = torch.where(
                (m_gain > 1.0e-12) & (w_sub > 1.0e-12),
                (m_gain * w_sub) / torch.clamp(m_gain + w_sub, min=1.0e-12),
                torch.zeros_like(m_gain),
            )
            m_af = torch.clamp(m_st - dm_sub, min=0.0)
            inv = 1.0 / (float(C.CP_D) * dm_[k_s])
            t_af = tb_[k_s] - ((float(C.L_V0) + float(C.L_F0)) * dm_sub) * inv
            m_cap = (float(C.CP_D) * dm_[k_s] / float(C.L_F0)) * torch.clamp(t_af - float(C.T_FREEZE), min=0.0)
            dm_m = torch.minimum(m_af, m_cap)
            qi_l.append(torch.clamp(m_af - dm_m, min=0.0) / dm_[k_s])
            qc_l.append(qc_[k_s] + dm_m / dm_[k_s])
            qv_l.append(qv_[k_s] + dm_sub / dm_[k_s])
            tb_l.append(t_af - (float(C.L_F0) * dm_m) * inv)
            wb_l.append(torch.clamp(wb_[k_s] - dm_sub, min=0.0))
            ms_l.append(f_out)
        return (
            torch.stack(qi_l[::-1], dim=0),
            torch.stack(qc_l[::-1], dim=0),
            torch.stack(qv_l[::-1], dim=0),
            torch.stack(tb_l[::-1], dim=0),
            torch.stack(wb_l[::-1], dim=0),
            torch.stack(ms_l[::-1], dim=0),
        )

    out_ref = _ref_seq(dm, qi, qc, qv, t_base, f_cld, w_wb, c_sed)
    qi2, qc2, qv2, tb2, cs2 = [x.detach().clone().requires_grad_(True) for x in (qi, qc, qv, t_base, c_sed)]
    out_bl = _solve_ice_sedimentation_blelloch(
        dm, qi2, qc2, qv2, tb2, f_cld, w_wb, cs2,
        l_v0=float(C.L_V0), l_f0=float(C.L_F0), cp_d=float(C.CP_D), t_freeze=float(C.T_FREEZE),
    )

    for a, b in zip(out_ref, out_bl):
        assert torch.allclose(a, b, rtol=1.0e-5, atol=1.0e-10), f"fwd diff={float((a - b).abs().max()):.3e}"

    weights = [torch.randn_like(x) for x in out_ref]
    loss_ref = sum((o * w).sum() for o, w in zip(out_ref, weights))
    loss_bl = sum((o * w).sum() for o, w in zip(out_bl, weights))
    loss_ref.backward()
    loss_bl.backward()

    for g_ref, g_bl, nm in (
        (qi.grad, qi2.grad, "qi"),
        (qc.grad, qc2.grad, "qc"),
        (qv.grad, qv2.grad, "qv"),
        (t_base.grad, tb2.grad, "t_base"),
        (c_sed.grad, cs2.grad, "c_sed"),
    ):
        assert torch.allclose(g_ref, g_bl, rtol=1.0e-5, atol=1.0e-9), (
            f"bwd diff {nm}={float((g_ref - g_bl).abs().max()):.3e}"
        )


def test_select_teacher_indices_teacher_stride_scaling() -> None:
    from aoba.crm_self_distill import init_crm_self_distill_state, select_teacher_indices

    dev = torch.device("cpu")
    st1 = init_crm_self_distill_state(
        n_cells=64, nz=8, device=dev, stride=8, warmup_steps=4, dwell_steps=4, hidden_dim=16,
    )
    st3 = init_crm_self_distill_state(
        n_cells=64, nz=8, device=dev, stride=8, warmup_steps=4, dwell_steps=4, hidden_dim=16,
    )
    st1_ref = init_crm_self_distill_state(
        n_cells=64, nz=8, device=dev, stride=8, warmup_steps=4, dwell_steps=4, hidden_dim=16,
    )
    for st in (st1, st3, st1_ref):
        st.ema_val_rmse_thm = 0.2
        st.last_uncertainty = torch.linspace(0.0, 1.0, 64, device=dev)

    # Bit-identical match between default and explicit teacher_stride=1
    st1.steps_seen = 10
    st1_ref.steps_seen = 10
    t_def, s_def = select_teacher_indices(st1_ref, allow_sparse_warmup=True)
    t_one, s_one = select_teacher_indices(st1, allow_sparse_warmup=True, teacher_stride=1)
    assert torch.equal(t_def, t_one)
    assert torch.equal(s_def, s_one)

    # Cohort dwell scales by 3x when teacher_stride=3 (dwell_steps=4 -> eff_dwell=12)
    st3.steps_seen = 4
    t3_0, _ = select_teacher_indices(st3, allow_sparse_warmup=True, teacher_stride=3)
    st3.steps_seen = 15
    t3_11, _ = select_teacher_indices(st3, allow_sparse_warmup=True, teacher_stride=3)
    assert torch.equal(t3_0, t3_11)
    st3.steps_seen = 16
    t3_12, _ = select_teacher_indices(st3, allow_sparse_warmup=True, teacher_stride=3)
    assert not torch.equal(t3_0, t3_12)


def test_crm_steady_state_lr_decay_and_ood_recovery() -> None:
    """Verify LR decay is gated on grad_updates (not steps_seen) and recovers to 1.0*base_lr on OOD spike."""
    from aoba.crm_self_distill import init_crm_self_distill_state, train_student_online

    nz, n_cells = 8, 64
    dev = torch.device("cpu")
    st = init_crm_self_distill_state(
        n_cells=n_cells, nz=nz, device=dev,
        stride=4, warmup_steps=4, dwell_steps=4, hidden_dim=32, replay_size=1024,
    )
    d_in = int(st.replay.d_in)
    x = torch.zeros((64, d_in), device=dev)
    cp = torch.zeros((64, 10, nz), device=dev)
    cp[:, 0, :] = 1.0
    cp[:, 1, :] = 200.0
    cp[:, 2, :] = 0.95
    cp[:, 3, :] = 300.0
    cp[:, 4, :] = 5.0e-3
    cs = torch.zeros((64, 7), device=dev)
    cs[:, 0] = 290.0
    tp = torch.zeros((64, 8, nz), device=dev)
    tp[:, 0, :] = 300.0
    tp[:, 1, :] = 5.0e-3
    ts = torch.zeros((64, 3), device=dev)
    st.replay.push(x.repeat(10, 1)[:600], cp.repeat(10, 1, 1)[:600], cs.repeat(10, 1)[:600], tp.repeat(10, 1, 1)[:600], ts.repeat(10, 1)[:600])

    # High steps_seen with low grad_updates (sparse cold-start) must keep full base_lr
    st.steps_seen = 5000
    st.grad_updates = 250
    st.ema_val_rmse_thm = 0.20
    train_student_online(st, x, cp, cs, tp, ts, dt=720.0, n_grad_steps=1, batch_size=32)
    assert abs(float(st._last_lr) - float(st.base_lr)) < 1.0e-9

    st.grad_updates = 5000
    st.ema_val_rmse_thm = 0.20
    train_student_online(st, x, cp, cs, tp, ts, dt=720.0, n_grad_steps=1, batch_size=32)
    assert abs(float(st._last_lr) - 0.25 * float(st.base_lr)) < 1.0e-9

    st.ema_val_rmse_thm = 0.45
    train_student_online(st, x, cp, cs, tp, ts, dt=720.0, n_grad_steps=1, batch_size=32)
    assert abs(float(st._last_lr) - 0.50 * float(st.base_lr)) < 1.0e-9

    st.ema_val_rmse_thm = 0.80
    train_student_online(st, x, cp, cs, tp, ts, dt=720.0, n_grad_steps=1, batch_size=32)
    assert abs(float(st._last_lr) - float(st.base_lr)) < 1.0e-9


def test_cohort_id_stride_mismatch_self_heals_crm_and_rad() -> None:
    """Stale checkpoint cohort_id (stride=1280) loaded into stride=3414 must self-heal with zero empty cohorts."""
    from aoba.crm_self_distill import (
        init_crm_self_distill_state,
        init_rad_self_distill_state,
        select_rad_teacher_indices,
        select_teacher_indices,
    )

    dev = torch.device("cpu")
    n_cells = 40962
    old_stride = 1280
    new_stride = 3414
    stale_cid = ((torch.arange(n_cells, dtype=torch.int64) * 2654435761) % old_stride).to(device=dev)

    crm_st = init_crm_self_distill_state(
        n_cells=n_cells, nz=4, device=dev, stride=new_stride, warmup_steps=24, dwell_steps=15, replay_size=128,
    )
    crm_st.cohort_id = stale_cid.clone()
    crm_st.steps_seen = 24 + 1280 * 45  # exact step where active_cohort hits 1280
    crm_st.ema_val_rmse_thm = 0.20
    res_c = select_teacher_indices(crm_st, teacher_stride=3)
    assert res_c is not None
    t_idx, s_idx = res_c
    assert int(t_idx.numel()) == 12
    assert int(s_idx.numel()) == n_cells - 12
    assert int(crm_st.last_n_base) == 10  # type: ignore[attr-defined]
    assert int(crm_st.cohort_id.min().item()) == 0
    assert int(crm_st.cohort_id.max().item()) == new_stride - 1
    assert int(crm_st.cohort_id.unique().numel()) == new_stride

    rad_st = init_rad_self_distill_state(
        n_cells=n_cells, nz=4, device=dev, stride=new_stride, warmup_steps=24, dwell_steps=15, replay_size=128,
    )
    rad_st.cohort_id = stale_cid.clone()
    rad_st.steps_seen = 5000
    rad_st.ema_val_rmse_asr = 5.0
    rad_st.ema_val_rmse_olr = 3.0
    res_r = select_rad_teacher_indices(rad_st)
    assert res_r is not None
    rt_idx, rs_idx = res_r
    assert int(rt_idx.numel()) == 12
    assert int(rs_idx.numel()) == n_cells - 12
    assert int(rad_st.cohort_id.min().item()) == 0
    assert int(rad_st.cohort_id.max().item()) == new_stride - 1
    assert int(rad_st.cohort_id.unique().numel()) == new_stride


def test_async_teacher_coldstart_stride_gating() -> None:
    """Verify cold-start gating holds shadow teacher stride=1 until grad_updates reaches threshold."""
    from types import SimpleNamespace
    from aoba.coupled_model import AOBAConfig, _resolve_effective_async_teacher_stride

    cfg = AOBAConfig(async_teacher_stride=3, async_teacher_coldstart_updates=1200)
    assert _resolve_effective_async_teacher_stride(cfg, None) == 1
    assert _resolve_effective_async_teacher_stride(
        cfg, SimpleNamespace(steps_seen=10, warmup_steps=24, grad_updates=5000)
    ) == 1
    assert _resolve_effective_async_teacher_stride(
        cfg, SimpleNamespace(steps_seen=24, warmup_steps=24, grad_updates=0)
    ) == 1
    assert _resolve_effective_async_teacher_stride(
        cfg, SimpleNamespace(steps_seen=100, warmup_steps=24, grad_updates=1199)
    ) == 1
    assert _resolve_effective_async_teacher_stride(
        cfg, SimpleNamespace(steps_seen=100, warmup_steps=24, grad_updates=1200)
    ) == 3

    cfg_off = AOBAConfig(async_teacher_stride=3, async_teacher_coldstart_updates=0)
    assert _resolve_effective_async_teacher_stride(
        cfg_off, SimpleNamespace(steps_seen=24, warmup_steps=24, grad_updates=0)
    ) == 3
    assert _resolve_effective_async_teacher_stride(
        cfg_off, SimpleNamespace(steps_seen=23, warmup_steps=24, grad_updates=0)
    ) == 1


def test_implicit_momentum_mixing_conservation_inversion_and_gpu_parity() -> None:
    """Verify unconstrained implicit momentum mixing across stable inversions, conservation, and CPU/MPS parity."""
    nz, n_col = 24, 8
    dt = 720.0
    # Strongly stable column (increasing theta_l with height -> can_ascend == False across inversion)
    rho_d = torch.linspace(1.18, 0.25, nz).unsqueeze(1).expand(nz, n_col).clone()
    dz_c = torch.full((nz, n_col), 60.0)
    exner = torch.linspace(1.0, 0.72, nz).unsqueeze(1).expand(nz, n_col).clone()
    temp_sfc = torch.full((n_col,), 295.0)
    thm_post_ls = torch.linspace(296.0, 345.0, nz).unsqueeze(1).expand(nz, n_col).clone()
    qn_post_ls = torch.full((nz, n_col), 1.0e-4)  # Very dry so theta_e_ceil never crosses inversion
    qp_pre = torch.zeros((nz, n_col))
    qc_pre = torch.zeros((nz, n_col))
    qi_pre = torch.zeros((nz, n_col))
    # Strong vertical wind shear (trade wind jet aloft vs surface)
    u_pre = torch.linspace(-2.0, -14.0, nz).unsqueeze(1).expand(nz, n_col).clone()
    v_pre = torch.linspace(1.0, 7.0, nz).unsqueeze(1).expand(nz, n_col).clone()
    shf = torch.zeros(n_col)
    evap = torch.zeros(n_col)
    tau_x = torch.linspace(-0.08, 0.08, n_col)
    tau_y = torch.linspace(0.05, -0.05, n_col)

    raw_prof = torch.zeros((n_col, 11, nz))
    raw_prof[:, 1, :] = -10.0  # suppress plume so mixing is purely implicit down-gradient
    raw_prof[:, 5, :] = 5.0    # softplus(5) ~ 5.0 >> 0.49 explicit CFL limit
    raw_prof[:, 6, :] = 5.0
    raw_scal = torch.zeros((n_col, 3))

    out_cpu = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho_d, dz_c, exner, temp_sfc, thm_post_ls, qn_post_ls,
        qp_pre, qc_pre, qi_pre, u_pre, v_pre, shf, evap, tau_x, tau_y, dt,
    )
    dm = rho_d * dz_c
    # 1. Active mixing across stable inversion (shear reduces far beyond explicit 0.49 cap)
    shear_pre = (u_pre[-1] - u_pre[0]).abs().mean()
    shear_post = (out_cpu["u"][-1] - out_cpu["u"][0]).abs().mean()
    assert float(shear_post) < 0.85 * float(shear_pre), (
        f"Expected strong implicit momentum mixing across stable inversion, shear {shear_pre:.2f} -> {shear_post:.2f}"
    )
    # Also confirm strict monotonicity against interior overshoot (zero-stress test on col with tau=0)
    u_zero = apply_exact_conservation_closure(
        raw_prof, raw_scal, rho_d, dz_c, exner, temp_sfc, thm_post_ls, qn_post_ls,
        qp_pre, qc_pre, qi_pre, u_pre, v_pre, shf, evap, torch.zeros_like(tau_x), torch.zeros_like(tau_y), dt,
    )["u"]
    assert float(u_zero.min()) >= float(u_pre.min()) - 1.0e-5
    assert float(u_zero.max()) <= float(u_pre.max()) + 1.0e-5

    # 2. Exact column horizontal momentum conservation
    du_imp = (dm * (out_cpu["u"] - u_pre)).sum(dim=0)
    dv_imp = (dm * (out_cpu["v"] - v_pre)).sum(dim=0)
    u_scale = torch.clamp((dm * u_pre.abs()).sum(dim=0), min=1.0e4)
    v_scale = torch.clamp((dm * v_pre.abs()).sum(dim=0), min=1.0e4)
    assert float(((du_imp - tau_x * dt).abs() / u_scale).max()) < 1.0e-6
    assert float(((dv_imp - tau_y * dt).abs() / v_scale).max()) < 1.0e-6

    # 3. CPU vs MPS/Metal kernel parity
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        out_gpu = apply_exact_conservation_closure(
            raw_prof.to(dev), raw_scal.to(dev), rho_d.to(dev), dz_c.to(dev), exner.to(dev),
            temp_sfc.to(dev), thm_post_ls.to(dev), qn_post_ls.to(dev), qp_pre.to(dev),
            qc_pre.to(dev), qi_pre.to(dev), u_pre.to(dev), v_pre.to(dev),
            shf.to(dev), evap.to(dev), tau_x.to(dev), tau_y.to(dev), dt,
        )
        du_diff = float((out_gpu["u"].cpu() - out_cpu["u"]).abs().max())
        dv_diff = float((out_gpu["v"].cpu() - out_cpu["v"]).abs().max())
        assert du_diff < 1.0e-5, f"MPS vs CPU u mismatch: {du_diff}"
        assert dv_diff < 1.0e-5, f"MPS vs CPU v mismatch: {dv_diff}"


def test_utls_wind_shear_preserved_at_init_and_zero_mixing_training() -> None:
    """Verify softplus^2 conductance and -5 bias preserve UT/LS shear offline and learn zero mixing aloft."""
    from aoba.crm_self_distill import (
        CRMSelfDistillNet,
        CRM_DISTILL_CLOSURE_VERSION,
        apply_exact_conservation_closure,
    )
    import torch.nn.functional as F

    assert CRM_DISTILL_CLOSURE_VERSION == 76
    nz, b = 32, 4
    dt = 720.0
    net = CRMSelfDistillNet(nz=nz, hidden_dim=64)
    # Initial bias check: raw ~ -5.0 -> softplus(-5)^2 ~ 4.5e-5
    with torch.no_grad():
        b_u = net.head_a.bias[5 * nz : 6 * nz]
        b_v = net.head_a.bias[6 * nz : 7 * nz]
        assert abs(float(b_u.mean()) - (-5.0)) < 1e-5
        assert abs(float(b_v.mean()) - (-5.0)) < 1e-5
        g_init_frac = float((F.softplus(b_u) ** 2).mean())
        assert g_init_frac < 1.0e-4, f"Expected g_init < 1e-4 * dm_min, got {g_init_frac:.3e}"

    # 1. 240-step offline UT/LS shear retention test (matching Issue #20: 4.33 m/s adjacent-level shear)
    rho_d = torch.linspace(1.18, 0.04, nz).unsqueeze(1).expand(nz, b).clone()
    dz_c = torch.linspace(60.0, 900.0, nz).unsqueeze(1).expand(nz, b).clone()
    exner = torch.linspace(1.0, 0.42, nz).unsqueeze(1).expand(nz, b).clone()
    temp_sfc = torch.full((b,), 290.0)
    thm_post_ls = torch.linspace(290.0, 520.0, nz).unsqueeze(1).expand(nz, b).clone()
    qn_post_ls = torch.full((nz, b), 1.0e-5)
    z_2d = torch.zeros((nz, b))
    z_1d = torch.zeros(b)
    # Construct sawtooth/alternating-shear UT/LS profile with 4.33 m/s step between adjacent levels aloft
    u0 = torch.zeros((nz, b))
    v0 = torch.zeros((nz, b))
    for k in range(nz):
        u0[k] = 20.0 + (4.33 if (k % 2 == 1) else 0.0)
        v0[k] = 5.0 + (2.0 if (k % 2 == 1) else 0.0)
    shear_in = float((u0[16:28].diff(dim=0)).abs().mean())
    assert abs(shear_in - 4.33) < 1e-4

    u_cur = u0.clone()
    v_cur = v0.clone()
    raw_prof_init = torch.zeros((b, 11, nz))
    raw_prof_init[:, 1, :] = -10.0
    raw_prof_init[:, 5, :] = -5.0
    raw_prof_init[:, 6, :] = -5.0
    raw_scal = torch.zeros((b, 3))
    with torch.no_grad():
        for _ in range(240):
            out = apply_exact_conservation_closure(
                raw_prof_init, raw_scal, rho_d, dz_c, exner, temp_sfc, thm_post_ls, qn_post_ls,
                z_2d, z_2d, z_2d, u_cur, v_cur, z_1d, z_1d, z_1d, z_1d, dt,
            )
            u_cur = out["u"]
            v_cur = out["v"]
    shear_out = float((u_cur[16:28].diff(dim=0)).abs().mean())
    assert shear_out > 0.95 * shear_in, (
        f"Expected >95% UT/LS Nyquist-sawtooth shear retention over 240 steps, got {shear_in:.3f} -> {shear_out:.3f} m/s"
    )
    dm = rho_d * dz_c
    mom_err_u = float(((dm * (u_cur - u0)).sum(dim=0).abs() / torch.clamp((dm * u0.abs()).sum(dim=0), min=1e4)).max())
    assert mom_err_u < 1.0e-5, f"Momentum drift over 240 steps too large: {mom_err_u:.3e}"

    # 2. Training 120 steps on mixed PBL (strong mixing) + UT/LS (zero mixing) keeps g_UTLS < 1e-3 * dm_min
    u_tr = u0.clone()
    u_tr[0:4] = torch.tensor([-12.0, -4.0, 0.0, 2.0]).unsqueeze(1).expand(4, b)
    u_tgt = u_tr.clone()
    # Apply strong mixing strictly in lowest 4 levels (k=0..3) while keeping k>=12 completely unmixed
    dm_lo = dm[0:4]
    u_mix = (dm_lo * u_tr[0:4]).sum(dim=0, keepdim=True) / dm_lo.sum(dim=0, keepdim=True)
    u_tgt[0:4] = 0.25 * u_tr[0:4] + 0.75 * u_mix
    rp_p = raw_prof_init.clone().requires_grad_(True)
    opt = torch.optim.Adam([rp_p], lr=0.25)
    for _ in range(120):
        opt.zero_grad()
        out = apply_exact_conservation_closure(
            rp_p, raw_scal, rho_d, dz_c, exner, temp_sfc, thm_post_ls, qn_post_ls,
            z_2d, z_2d, z_2d, u_tr, v0, z_1d, z_1d, z_1d, z_1d, dt,
        )
        l_u = (out["u"] - u_tgt).square().mean()
        l_s = ((out["u"][1:] - out["u"][:-1]) - (u_tgt[1:] - u_tgt[:-1])).square().mean()
        (l_u + 4.0 * l_s).backward()
        opt.step()
    with torch.no_grad():
        g_frac = F.softplus(rp_p[:, 5, :-1]) ** 2
        g_utls = float(g_frac[:, 12:].mean())
        g_pbl = float(g_frac[:, :3].mean())
        assert g_utls < 1.0e-3, f"Expected UT/LS conductance < 1e-3 * dm_min, got {g_utls:.3e}"
        assert g_pbl > 1.0, f"Expected strong PBL conductance > 1.0 * dm_min, got {g_pbl:.3e}"

    # 3. CPU <-> MPS parity on softplus^2 closure with mixed -5 (UT/LS) and +5 (PBL) logits
    if torch.backends.mps.is_available():
        dev = torch.device("mps")
        out_c = apply_exact_conservation_closure(
            rp_p.detach(), raw_scal, rho_d, dz_c, exner, temp_sfc, thm_post_ls, qn_post_ls,
            z_2d, z_2d, z_2d, u_tr, v0, z_1d, z_1d, z_1d, z_1d, dt,
        )
        out_m = apply_exact_conservation_closure(
            rp_p.detach().to(dev), raw_scal.to(dev), rho_d.to(dev), dz_c.to(dev), exner.to(dev),
            temp_sfc.to(dev), thm_post_ls.to(dev), qn_post_ls.to(dev),
            z_2d.to(dev), z_2d.to(dev), z_2d.to(dev), u_tr.to(dev), v0.to(dev),
            z_1d.to(dev), z_1d.to(dev), z_1d.to(dev), z_1d.to(dev), dt,
        )
        assert float((out_c["u"] - out_m["u"].cpu()).abs().max()) < 1.0e-5
        assert float((out_c["v"] - out_m["v"].cpu()).abs().max()) < 1.0e-5


def test_select_teacher_indices_async_stride_no_accidental_anchor() -> None:
    """Async teacher_stride multiplication on dwell_steps=30 must NOT lock 50% anchor slots."""
    from aoba.crm_self_distill import init_crm_self_distill_state, select_teacher_indices

    dev = torch.device("cpu")
    nc, nz, st = 1200, 8, 100  # 12 teachers, 10 base + 2 OOD
    state_30 = init_crm_self_distill_state(
        n_cells=nc, nz=nz, device=dev, stride=st, warmup_steps=24, dwell_steps=30,
        hidden_dim=32, replay_size=1024,
    )
    state_30.ema_val_rmse_thm = 0.2
    state_30.steps_seen = 24
    t0, _ = select_teacher_indices(state_30, allow_sparse_warmup=True, teacher_stride=3)
    state_30.steps_seen = 24 + 90  # next rotation bucket at eff_dwell=30*3=90
    t1, _ = select_teacher_indices(state_30, allow_sparse_warmup=True, teacher_stride=3)
    # Without accidental anchor lock, all 10 base slots rotate cleanly to a disjoint cohort.
    n_base = int(state_30.last_n_base)
    assert n_base == 10
    overlap_30 = set(t0[:n_base].tolist()) & set(t1[:n_base].tolist())
    assert len(overlap_30) == 0, f"Unexpected anchor overlap at dwell=30, stride=3: {overlap_30}"

    # With dwell_override=12 during cold-start, rotation advances every 12 steps without anchoring.
    state_30.steps_seen = 24
    tc0, _ = select_teacher_indices(state_30, allow_sparse_warmup=True, teacher_stride=1, dwell_override=12)
    state_30.steps_seen = 24 + 12
    tc1, _ = select_teacher_indices(state_30, allow_sparse_warmup=True, teacher_stride=1, dwell_override=12)
    assert len(set(tc0[:n_base].tolist()) & set(tc1[:n_base].tolist())) == 0

    # Base configured dwell_steps=48 retains 50% persistent multi-day anchor backbone.
    state_48 = init_crm_self_distill_state(
        n_cells=nc, nz=nz, device=dev, stride=st, warmup_steps=24, dwell_steps=48,
        hidden_dim=32, replay_size=1024,
    )
    state_48.ema_val_rmse_thm = 0.2
    state_48.steps_seen = 24
    a0, _ = select_teacher_indices(state_48, allow_sparse_warmup=True, teacher_stride=1)
    state_48.steps_seen = 24 + 48
    a1, _ = select_teacher_indices(state_48, allow_sparse_warmup=True, teacher_stride=1)
    overlap_48 = set(a0[:n_base].tolist()) & set(a1[:n_base].tolist())
    assert len(overlap_48) == 6, f"Expected 6 persistent anchor slots (n_free//2) at dwell=48, got {len(overlap_48)}"


def test_replay_coldstart_gating_rate_aware_ring_and_smooth_ramp() -> None:
    """Verify rate-aware ~14-day ring_cap, cold-start reservoir gating, smooth ramp, and prompt cold-start training."""
    from aoba.crm_self_distill import (
        GPUReplayBuffer,
        init_crm_self_distill_state,
        train_student_online,
    )

    dev = torch.device("cpu")
    nz = 8

    # (a) Rate-aware ring_cap across stride=3414/async=3 vs stride=1280/async=1
    st_sparse = init_crm_self_distill_state(
        n_cells=40962, nz=nz, device=dev, stride=3414, warmup_steps=24, dwell_steps=30,
        hidden_dim=32, replay_size=65536, dt_host=720.0, async_teacher_stride=3,
    )
    assert st_sparse.replay.ring_cap == 5040, f"Expected ring_cap=5040, got {st_sparse.replay.ring_cap}"
    assert st_sparse.replay.res_cap == 65536 - 5040

    st_dense = init_crm_self_distill_state(
        n_cells=40962, nz=nz, device=dev, stride=1280, warmup_steps=24, dwell_steps=12,
        hidden_dim=32, replay_size=65536, dt_host=720.0, async_teacher_stride=1,
    )
    assert st_dense.replay.ring_cap == 32768

    # (b) allow_reservoir=False keeps res_size == 0 while populating FIFO ring
    buf = GPUReplayBuffer(capacity=8192, nz=nz, device=dev, ring_cap=2048)
    d_in = int(buf.d_in)

    def _make_batch(b: int):
        x = torch.zeros((b, d_in), device=dev)
        cp = torch.zeros((b, 10, nz), device=dev)
        cp[:, 0, :] = 1.0
        cp[:, 1, :] = 200.0
        cp[:, 2, :] = 0.95
        cp[:, 3, :] = 300.0
        cp[:, 4, :] = 5.0e-3
        cs = torch.zeros((b, 7), device=dev)
        cs[:, 0] = 290.0
        tp = torch.zeros((b, 8, nz), device=dev)
        tp[:, 0, :] = 300.0
        tp[:, 1, :] = 5.0e-3
        ts = torch.zeros((b, 3), device=dev)
        return x, cp, cs, tp, ts

    buf.push(*_make_batch(12), allow_reservoir=False)
    assert buf.ring_size == 12
    assert buf.res_size == 0
    buf.push(*_make_batch(12), allow_reservoir=True)
    assert buf.ring_size == 21
    assert buf.res_size == 3

    # (c) Smooth reservoir sampling ramp: 512/8192 = 6.25% at res_size=512; 50% at res_size>=4096
    buf_r = GPUReplayBuffer(capacity=16384, nz=nz, device=dev, ring_cap=4096)
    buf_r.ring_size = 4096
    buf_r.res_size = 512
    buf_r.x[:4096].fill_(1.0)
    buf_r.x[buf_r.ring_cap : buf_r.ring_cap + 512].fill_(2.0)
    n_res_small = int((buf_r.sample(256)[0][:, 0] == 2.0).sum().item())
    assert 12 <= n_res_small <= 20, f"Expected ~16 (6.25%) reservoir samples, got {n_res_small}"

    buf_r.res_size = 4096
    buf_r.x[buf_r.ring_cap : buf_r.ring_cap + 4096].fill_(2.0)
    n_res_full = int((buf_r.sample(256)[0][:, 0] == 2.0).sum().item())
    assert n_res_full == 128, f"Expected 128 (50%) reservoir samples, got {n_res_full}"

    # (d) Cold-start starts AdamW promptly at replay.size=192 and keeps training after warmup_steps=24
    st_sparse.steps_seen = 16
    st_sparse.grad_updates = 0
    for _ in range(15):
        train_student_online(
            st_sparse, *_make_batch(12), dt=720.0, n_grad_steps=1, batch_size=32, allow_reservoir=False
        )
    assert st_sparse.replay.size == 180
    assert st_sparse.grad_updates == 0
    train_student_online(
        st_sparse, *_make_batch(12), dt=720.0, n_grad_steps=1, batch_size=32, allow_reservoir=False
    )
    assert st_sparse.replay.size == 192
    assert st_sparse.replay.res_size == 0
    assert st_sparse.grad_updates >= 1, "Cold-start must unlock AdamW at replay.size=192"
    g_prev = st_sparse.grad_updates
    st_sparse.steps_seen = 24
    train_student_online(
        st_sparse, *_make_batch(12), dt=720.0, n_grad_steps=1, batch_size=32, allow_reservoir=False
    )
    assert st_sparse.grad_updates > g_prev, "Cold-start must keep training past warmup_steps without stalling until 2048"


if __name__ == "__main__":
    test_utls_wind_shear_preserved_at_init_and_zero_mixing_training()
    test_implicit_momentum_mixing_conservation_inversion_and_gpu_parity()
    test_async_teacher_coldstart_stride_gating()
    test_cohort_id_stride_mismatch_self_heals_crm_and_rad()
    test_ossp_learnable_closure_prior_grads_and_mps_parity()
    test_ema_head_inplace_update_no_stale_cache()
    test_reconstruct_student_crm_w_non_divisible_mps_and_cpu()
    test_mps_monthly_accumulator_no_storage_aliasing()
    test_continual_learning_adaptive_lr_and_weight_decay()
    test_scvt_convective_memory_advection_and_plume_anvil_parity()
    test_exact_column_conservation_closure()
    print("  [PASS] Exact column conservation closure (water, enthalpy, momentum, non-negativity)")
    test_2d_and_3d_spatial_clustering_descriptors()
    print("  [PASS] 2D & 3D periodic spatial clustering descriptors (Moran's I, L_patch, rho(SHF, LHF))")
    test_learned_spatial_placement_forest_locking_and_microclimate()
    print("  [PASS] Learned SubgridSpatialHead forest-locking placement & zero-mean microclimate")
    test_exact_radiation_conservation_closure()
    print("  [PASS] Exact per-subcolumn radiative energy closure, zero night SW, wildfire albedo response")
    test_coupled_self_distill_vs_full_crm()
    test_rcelarge_decoupled_surface_tiles_and_persistent_anchor()
    test_2d_isotropic_surface_tile_grid_and_kronecker_ops()
    print("  [PASS] General 2D isotropic surface-tile grid & exact Kronecker block avg/expand")
    test_sparse_3d_crm_pool_slot_preservation_and_coupled_tica()
    test_ogcm_gpu_fused_parity_and_async_ocean_stride()
    test_shadow_divergence_abrupt_4xco2_atmos_and_land()
    test_restart_grid_remap_ossp_reset()
    print("ALL CRM + RADIATION SELF-DISTILLATION TESTS PASSED!")
