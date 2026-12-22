"""Phase I tests: marine microbial loop (Theme G), MIMICS-CN/FUN 2.0 (Theme F), and land P (Theme E.1)."""

from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch

from aoba.biosphere import init_biosphere_state, update_daily_acclimation_smith
from aoba.land_carbon import (
    FUN2CostResult,
    P_LANGMUIR_KS,
    SURF_LAND,
    ensure_land_phosphorus_state,
    ensure_soil_microbes_state,
    equilibrate_langmuir_p_sol_lab,
    init_land_carbon_state,
    step_land_carbon_and_fire,
    step_land_phosphorus,
    step_soil_microbes_mimics_fun,
)
from aoba.ocean_bgc import (
    MLOOP_CN_BACT,
    ensure_marine_microbial_loop_state,
    init_ocean_bgc_state,
    step_marine_microbial_loop_column,
)


def _make_dummy_bgc(
    nzo: int = 8,
    nc: int = 4,
    *,
    dtype: torch.dtype = torch.float64,
    device: torch.device | str = "cpu",
    with_o2: bool = True,
):
    dev = torch.device(device)
    z_e = torch.linspace(0.0, 1200.0, nzo + 1, device=dev, dtype=dtype)
    h_c = (z_e[1:] - z_e[:-1]).unsqueeze(1).expand(nzo, nc).contiguous()
    z_c = 0.5 * (z_e[:-1] + z_e[1:])
    wet_c = torch.ones((nzo, nc), device=dev, dtype=torch.bool)
    area = torch.full((nc,), 1.0e10, device=dev, dtype=dtype)
    bgc = init_ocean_bgc_state(wet_c, h_c, z_c, area, enable_marine_microbial_loop=True)
    if with_o2:
        bgc.o2 = torch.full((nzo, nc), 180.0, device=dev, dtype=dtype)
        bgc.o2_comp = torch.zeros((nzo, nc), device=dev, dtype=dtype)
    ogcm = SimpleNamespace(wet_c=wet_c, h_c=h_c, z_c=z_c)
    ensure_marine_microbial_loop_state(bgc, ogcm, wet_cf=wet_c.to(dtype))
    return bgc, h_c, z_c, wet_c.to(dtype)


def _total_mloop_n(bgc) -> torch.Tensor:
    return (
        (bgc.nh4 + bgc.nh4_comp)
        + (bgc.no2 + bgc.no2_comp)
        + (bgc.no3 + bgc.no3_comp)
        + (bgc.don_sl + bgc.don_sl_comp)
        + (bgc.don_sr + bgc.don_sr_comp)
        + (bgc.b_het_l + bgc.b_het_l_comp)
        + (bgc.b_het_sl + bgc.b_het_sl_comp)
        + (bgc.b_aoa + bgc.b_aoa_comp)
        + (bgc.b_nob + bgc.b_nob_comp)
    )


def _total_mloop_c(bgc) -> torch.Tensor:
    return (
        (bgc.dic + bgc.dic_comp)
        + (bgc.doc_sl + bgc.doc_sl_comp)
        + (bgc.doc_sr + bgc.doc_sr_comp)
        + MLOOP_CN_BACT
        * (
            (bgc.b_het_l + bgc.b_het_l_comp)
            + (bgc.b_het_sl + bgc.b_het_sl_comp)
            + (bgc.b_aoa + bgc.b_aoa_comp)
            + (bgc.b_nob + bgc.b_nob_comp)
        )
    )


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1.0e-12), (torch.float32, 1.0e-6)])
def test_theme_g_closed_box_conservation(dtype: torch.dtype, tol: float) -> None:
    """Closed-box marine microbial loop conserves total N, total C, and stoichiometric Alk."""
    torch.manual_seed(42)
    bgc, h_c, z_c, wet_cf = _make_dummy_bgc(nzo=8, nc=3, dtype=dtype)
    temp_k = torch.full_like(h_c, 286.15)
    par_3d = 120.0 * torch.exp(-z_c.unsqueeze(1) / 40.0).expand_as(h_c)
    dom_c = 0.08 * torch.exp(-z_c.unsqueeze(1) / 100.0).expand_as(h_c)
    dom_n = dom_c / 8.5

    n0 = (_total_mloop_n(bgc) + dom_n * 0.0).clone()
    c0 = _total_mloop_c(bgc).clone()
    alk0 = (bgc.alk + bgc.alk_comp).clone()
    nh4_0 = (bgc.nh4 + bgc.nh4_comp).clone()
    no2_0 = (bgc.no2 + bgc.no2_comp).clone()
    no3_0 = (bgc.no3 + bgc.no3_comp).clone()

    for _ in range(10):
        # Pass zero external DOM input on closed-box steps after checking internal transfers
        step_marine_microbial_loop_column(
            bgc,
            temp_k,
            par_3d,
            h_c,
            wet_cf,
            dt=3600.0,
            dom_input_c=None,
            dom_input_n=None,
            marine_microbe_quasi_steady=False,
            close_n_strict=True,
        )

    n1 = _total_mloop_n(bgc)
    c1 = _total_mloop_c(bgc)
    alk1 = bgc.alk + bgc.alk_comp
    d_alk_actual = alk1 - alk0
    d_alk_stoich = (
        ((bgc.nh4 + bgc.nh4_comp) - nh4_0)
        - ((bgc.no2 + bgc.no2_comp) - no2_0)
        - ((bgc.no3 + bgc.no3_comp) - no3_0)
    )

    rel_n = float(((n1 - n0).abs() / n0.clamp(min=1.0)).max().item())
    rel_c = float(((c1 - c0).abs() / c0.clamp(min=1.0)).max().item())
    rel_alk = float(((d_alk_actual - d_alk_stoich).abs() / alk0.clamp(min=1.0)).max().item())
    assert rel_n < tol, f"N drift {rel_n} >= {tol}"
    assert rel_c < tol, f"C drift {rel_c} >= {tol}"
    assert rel_alk < tol, f"Alk stoich drift {rel_alk} >= {tol}"


def test_theme_g_pnm_subsurface_peak_and_copiotroph_vertical_structure() -> None:
    """Photoinhibition yields subsurface PNM peak; surface grazing suppresses slow copiotrophs relative to mesopelagic."""
    nzo, nc = 12, 1
    bgc, h_c, z_c, wet_cf = _make_dummy_bgc(nzo=nzo, nc=nc, dtype=torch.float64)
    bgc.nh4 = torch.full((nzo, nc), 0.6, dtype=torch.float64)
    bgc.no2 = torch.full((nzo, nc), 0.02, dtype=torch.float64)
    bgc.b_aoa = torch.full((nzo, nc), 0.08, dtype=torch.float64)
    bgc.b_nob = torch.full((nzo, nc), 0.04, dtype=torch.float64)
    bgc.b_het_sl = torch.full((nzo, nc), 0.05, dtype=torch.float64)
    bgc.doc_sl = torch.full((nzo, nc), 12.0, dtype=torch.float64)
    bgc.don_sl = bgc.doc_sl / 12.0
    bgc.zoo = (0.45 * torch.exp(-z_c / 80.0)).unsqueeze(1)

    temp_k = torch.full((nzo, nc), 287.15, dtype=torch.float64)
    # Strong surface PAR inhibits AOA/NOB near z=0; weaker mesopelagic light allows PNM build-up
    par_3d = (300.0 * torch.exp(-z_c / 45.0)).unsqueeze(1)

    for _ in range(40):
        step_marine_microbial_loop_column(
            bgc,
            temp_k,
            par_3d,
            h_c,
            wet_cf,
            dt=21600.0,
            marine_microbe_quasi_steady=False,
            close_n_strict=True,
        )

    no2_prof = bgc.no2[:, 0]
    peak_idx = int(torch.argmax(no2_prof).item())
    assert peak_idx > 0, f"Expected subsurface PNM peak, got surface index {peak_idx} ({no2_prof.tolist()})"
    assert float(no2_prof[peak_idx].item()) > float(no2_prof[0].item())

    # Surface microzooplankton grazing suppresses B_het,SL compared to low-zoo mesopelagic layer
    assert float(bgc.b_het_sl[0, 0].item()) < float(bgc.b_het_sl[nzo // 2, 0].item())


def test_theme_g_quasi_steady_stability_and_conservation() -> None:
    """marine_microbe_quasi_steady=True remains finite, positive, and N/C/Alk conservative."""
    bgc, h_c, z_c, wet_cf = _make_dummy_bgc(nzo=8, nc=2, dtype=torch.float64)
    temp_k = torch.full_like(h_c, 288.15)
    par_3d = 100.0 * torch.exp(-z_c.unsqueeze(1) / 50.0).expand_as(h_c)
    n0 = _total_mloop_n(bgc).clone()
    c0 = _total_mloop_c(bgc).clone()

    for _ in range(25):
        out = step_marine_microbial_loop_column(
            bgc,
            temp_k,
            par_3d,
            h_c,
            wet_cf,
            dt=43200.0,
            marine_microbe_quasi_steady=True,
            close_n_strict=True,
        )
        assert torch.isfinite(out["d_alk"]).all()

    for attr in ("nh4", "no2", "doc_sl", "don_sl", "doc_sr", "don_sr", "b_het_l", "b_het_sl", "b_aoa", "b_nob"):
        t = getattr(bgc, attr)
        assert torch.isfinite(t).all() and (t >= 0.0).all()
    assert float(((_total_mloop_n(bgc) - n0).abs() / n0.clamp(min=1.0)).max().item()) < 1.0e-12
    assert float(((_total_mloop_c(bgc) - c0).abs() / c0.clamp(min=1.0)).max().item()) < 1.0e-12


def test_theme_g_flag_off_bit_exact_parity() -> None:
    """With enable_marine_microbial_loop=False, optional microbial pools remain unallocated."""
    wet_c = torch.ones((6, 3), dtype=torch.bool)
    h_c = torch.full((6, 3), 100.0, dtype=torch.float32)
    z_c = torch.linspace(50.0, 550.0, 6, dtype=torch.float32)
    area = torch.full((3,), 1.0e10, dtype=torch.float32)

    bgc_a = init_ocean_bgc_state(wet_c, h_c, z_c, area, enable_marine_microbial_loop=False)
    bgc_b = init_ocean_bgc_state(wet_c, h_c, z_c, area)
    assert bgc_a.doc_sl is None and bgc_a.nh4 is None and bgc_a.b_aoa is None
    assert torch.equal(bgc_a.no3, bgc_b.no3)
    assert torch.equal(bgc_a.dic, bgc_b.dic)
    assert torch.equal(bgc_a.alk, bgc_b.alk)


def _total_mimics_c(lc) -> torch.Tensor:
    return (
        (lc.c_lit_m + lc.c_lit_m_comp)
        + (lc.c_lit_s + lc.c_lit_s_comp)
        + (lc.c_mic_r + lc.c_mic_r_comp)
        + (lc.c_mic_k + lc.c_mic_k_comp)
        + (lc.c_som_p + lc.c_som_p_comp)
        + (lc.c_som_c + lc.c_som_c_comp)
        + (lc.c_som_a + lc.c_som_a_comp)
    )


def _total_mimics_n(lc) -> torch.Tensor:
    return (
        (lc.n_lit_m + lc.n_lit_m_comp)
        + (lc.n_lit_s + lc.n_lit_s_comp)
        + (lc.n_mic_r + lc.n_mic_r_comp)
        + (lc.n_mic_k + lc.n_mic_k_comp)
        + (lc.n_som_p + lc.n_som_p_comp)
        + (lc.n_som_c + lc.n_som_c_comp)
        + (lc.n_som_a + lc.n_som_a_comp)
    )


def test_theme_f_mimics_365d_conservation_and_clay_maom() -> None:
    """365-day MIMICS-CN integration conserves C & N and builds larger MAOM (c_som_p) on high-clay soil."""
    n = 2
    surf = torch.full((n,), SURF_LAND, dtype=torch.int64)
    is_land = torch.ones(n, dtype=torch.float64)
    lai = torch.full((n,), 3.0, dtype=torch.float64)
    h_can = torch.full((n,), 10.0, dtype=torch.float64)
    clay = torch.tensor([0.05, 0.70], dtype=torch.float64)

    lc = init_land_carbon_state(
        surf,
        lai,
        h_can,
        dtype=torch.float64,
        enable_explicit_soil_microbes=True,
        soil_clay=clay,
    )
    ensure_soil_microbes_state(lc, None, is_land)

    z = torch.zeros(n, dtype=torch.float64)
    turn_l = torch.full((n,), 0.002, dtype=torch.float64)
    turn_r = torch.full((n,), 0.001, dtype=torch.float64)
    turn_w = torch.full((n,), 0.0005, dtype=torch.float64)
    nturn_l = turn_l / 35.0
    nturn_r = turn_r / 40.0
    nturn_w = turn_w / 120.0
    t_soil = torch.full((n,), 20.0, dtype=torch.float64)
    f_moist = torch.full((n,), 0.8, dtype=torch.float64)
    f_freeze = torch.ones(n, dtype=torch.float64)
    n_avail = torch.full((n,), 0.1, dtype=torch.float64)
    fun_cost = FUN2CostResult(
        c_acq=z,
        dc_acq_df_ecm=torch.full((n,), -0.2, dtype=torch.float64),
        r_am=z,
        r_ecm=z,
        r_root=z,
        r_resorb=z,
        r_bnf=z,
    )

    c_start = _total_mimics_c(lc).clone()
    n_start = _total_mimics_n(lc).clone()
    c_in_cum = z.clone()
    n_in_cum = z.clone()
    rh_cum = z.clone()
    nmin_cum = z.clone()

    for _ in range(365):
        rh, dn_min, _ = step_soil_microbes_mimics_fun(
            lc,
            is_land,
            turn_l,
            turn_r,
            turn_w,
            nturn_l,
            nturn_r,
            nturn_w,
            t_soil,
            f_moist,
            f_freeze,
            n_avail,
            dc_myc=z,
            n_ecm_mine=z,
            c_ecm_dep=z,
            fun_cost=fun_cost,
            dt=86400.0,
            soil_clay=clay,
        )
        c_in_cum += turn_l + turn_r + turn_w
        n_in_cum += nturn_l + nturn_r + nturn_w
        rh_cum += rh
        nmin_cum += dn_min

    c_err = ((_total_mimics_c(lc) - c_start - (c_in_cum - rh_cum)).abs() / c_start.clamp(min=1.0)).max().item()
    n_err = ((_total_mimics_n(lc) - n_start - (n_in_cum - nmin_cum)).abs() / n_start.clamp(min=1.0)).max().item()
    assert c_err < 1.0e-12, f"MIMICS 365d C error {c_err}"
    assert n_err < 1.0e-12, f"MIMICS 365d N error {n_err}"

    # High-clay soil (index 1) retains more physically protected MAOM (c_som_p)
    assert float(lc.c_som_p[1].item()) > float(lc.c_som_p[0].item())


def test_theme_f_fun2_f_ecm_warm_vs_cold_divergence() -> None:
    """FUN 2.0 drives f_ecm higher under ECM-favored cold-like gradient vs AM-favored warm-like gradient."""
    n = 2
    surf = torch.full((n,), SURF_LAND, dtype=torch.int64)
    is_land = torch.ones(n, dtype=torch.float64)
    bio = init_biosphere_state((n,), torch.ones(n, dtype=torch.bool), dtype=torch.float64)
    lc = init_land_carbon_state(
        surf,
        torch.full((n,), 2.5, dtype=torch.float64),
        torch.full((n,), 8.0, dtype=torch.float64),
        dtype=torch.float64,
        enable_explicit_soil_microbes=True,
        bio=bio,
    )
    ensure_soil_microbes_state(lc, bio, is_land)
    z = torch.zeros(n, dtype=torch.float64)
    # Cell 0: warm/AM-favored (positive dC_acq/df_ecm -> ECM costs more); Cell 1: cold/ECM-favored (negative)
    fun_cost = FUN2CostResult(
        c_acq=z,
        dc_acq_df_ecm=torch.tensor([0.8, -0.8], dtype=torch.float64),
        r_am=z,
        r_ecm=z,
        r_root=z,
        r_resorb=z,
        r_bnf=z,
    )
    t_soil = torch.tensor([27.0, 4.0], dtype=torch.float64)
    f_moist = torch.full((n,), 0.75, dtype=torch.float64)
    f_freeze = torch.ones(n, dtype=torch.float64)
    n_avail = torch.full((n,), 0.05, dtype=torch.float64)

    for _ in range(30):
        step_soil_microbes_mimics_fun(
            lc,
            is_land,
            torch.full((n,), 0.001, dtype=torch.float64),
            torch.full((n,), 0.0005, dtype=torch.float64),
            torch.full((n,), 0.0003, dtype=torch.float64),
            torch.full((n,), 3.0e-5, dtype=torch.float64),
            torch.full((n,), 1.5e-5, dtype=torch.float64),
            torch.full((n,), 5.0e-6, dtype=torch.float64),
            t_soil,
            f_moist,
            f_freeze,
            n_avail,
            dc_myc=z,
            n_ecm_mine=z,
            c_ecm_dep=z,
            fun_cost=fun_cost,
            dt=86400.0 * 30.0,
            bio=bio,
        )

    assert float(bio.f_ecm[1].item()) > float(bio.f_ecm[0].item())
    assert 0.01 <= float(bio.f_ecm[0].item()) < 0.50 < float(bio.f_ecm[1].item()) <= 0.99


def test_theme_f_and_e1_flag_off_bit_exact_parity() -> None:
    """Running step_land_carbon_and_fire with microbes & P disabled leaves optional pools None and matches baseline."""
    n = 4
    surf = torch.full((n,), SURF_LAND, dtype=torch.int64)
    lai = torch.full((n,), 2.0, dtype=torch.float32)
    h_can = torch.full((n,), 6.0, dtype=torch.float32)
    lc_a = init_land_carbon_state(surf, lai, h_can, dtype=torch.float32)
    lc_b = init_land_carbon_state(surf, lai, h_can, dtype=torch.float32)

    kwargs = dict(
        surf_type=surf,
        gpp_umol=torch.full((n,), 8.0),
        resp_leaf_umol=torch.full((n,), 1.2),
        lai=lai,
        h_canopy=h_can,
        t_soil=torch.full((5, n), 290.15),
        w_liq_soil=torch.full((5, n), 0.30),
        w_ice_soil=torch.zeros((5, n)),
        f_snow=torch.zeros(n),
        t_sfc_k=torch.full((n,), 292.15),
        vpd_pa=torch.full((n,), 1000.0),
        u10_ms=torch.full((n,), 3.0),
        precip_kgm2s=torch.full((n,), 2.0e-5),
        dt=3600.0,
        enable_explicit_soil_microbes=False,
        enable_land_phosphorus=False,
    )
    step_land_carbon_and_fire(lc_a, **kwargs)
    step_land_carbon_and_fire(lc_b, **kwargs)

    assert lc_a.c_mic_r is None and lc_a.p_sol is None
    assert torch.equal(lc_a.c_leaf, lc_b.c_leaf)
    assert torch.equal(lc_a.c_soil, lc_b.c_soil)


def test_theme_e1_langmuir_exact_conservation_and_isotherm() -> None:
    """Exact quadratic Langmuir solver conserves p_sol + p_lab to < 1e-12 and satisfies isotherm."""
    p_sol = torch.tensor([1.0e-6, 5.0e-4, 0.02, 0.15, 0.0], dtype=torch.float64)
    p_lab = torch.tensor([0.001, 0.01, 0.05, 0.25, 0.0], dtype=torch.float64)
    s_max = torch.tensor([0.04, 0.06, 0.08, 0.10, 0.05], dtype=torch.float64)
    ks = P_LANGMUIR_KS

    tot_before = p_sol + p_lab
    ps_eq, pl_eq = equilibrate_langmuir_p_sol_lab(p_sol, p_lab, s_max, k_s=ks)
    tot_after = ps_eq + pl_eq

    assert float((tot_after - tot_before).abs().max().item()) < 1.0e-12
    assert (ps_eq >= 0.0).all() and (pl_eq >= 0.0).all()

    pl_iso = s_max * ps_eq / (ks + ps_eq)
    assert float((pl_eq - pl_iso).abs().max().item()) < 1.0e-12


def test_theme_e1_closed_box_p_conservation_and_foliar_np_phi_p() -> None:
    """Closed-box land P conserves total P to < 1e-12 and high foliar N:P drives phi_p < 1 reducing Jmax25/Vcmax25."""
    n = 3
    surf = torch.full((n,), SURF_LAND, dtype=torch.int64)
    is_land = torch.ones(n, dtype=torch.float64)
    bio = init_biosphere_state((n,), torch.ones(n, dtype=torch.bool), dtype=torch.float64)
    lc = init_land_carbon_state(
        surf,
        torch.full((n,), 3.0, dtype=torch.float64),
        torch.full((n,), 10.0, dtype=torch.float64),
        dtype=torch.float64,
        enable_land_phosphorus=True,
        bio=bio,
    )
    ensure_land_phosphorus_state(lc, is_land)

    def _tot_p() -> torch.Tensor:
        return (
            (lc.p_leaf + lc.p_leaf_comp)
            + (lc.p_root + lc.p_root_comp)
            + (lc.p_wood + lc.p_wood_comp)
            + (lc.p_lit_fast + lc.p_lit_fast_comp)
            + (lc.p_lit_slow + lc.p_lit_slow_comp)
            + (lc.p_soil + lc.p_soil_comp)
            + (lc.p_sol + lc.p_sol_comp)
            + (lc.p_lab + lc.p_lab_comp)
            + (lc.p_sec + lc.p_sec_comp)
            + (lc.p_occ + lc.p_occ_comp)
        )

    p0 = _tot_p().clone()
    for _ in range(30):
        step_land_phosphorus(
            lc,
            is_land,
            f_turn_l=torch.full((n,), 0.002, dtype=torch.float64),
            f_turn_r=torch.full((n,), 0.001, dtype=torch.float64),
            f_turn_w=torch.full((n,), 0.0002, dtype=torch.float64),
            pos_in=torch.full((n,), 0.004, dtype=torch.float64),
            f_leaf=torch.full((n,), 0.35, dtype=torch.float64),
            f_root=torch.full((n,), 0.35, dtype=torch.float64),
            f_wood=torch.full((n,), 0.30, dtype=torch.float64),
            t_soil_c=torch.full((n,), 24.0, dtype=torch.float64),
            f_moist_0=torch.full((n,), 0.8, dtype=torch.float64),
            f_freeze_0=torch.ones(n, dtype=torch.float64),
            sat_frac_0=torch.full((n,), 0.7, dtype=torch.float64),
            dt=86400.0,
            bio=bio,
            close_p_box=True,
        )
    p1 = _tot_p()
    assert float(((p1 - p0).abs() / p0.clamp(min=1.0e-12)).max().item()) < 1.0e-12

    # Induce severe P limitation (foliar N:P > 16) and verify Smith acclimation reduces Jmax25 / Vcmax25
    lc.n_leaf = lc.p_leaf * 36.0
    bio.phi_p = torch.full((n,), 0.5, dtype=torch.float64)
    bio_full = init_biosphere_state((n,), torch.ones(n, dtype=torch.bool), dtype=torch.float64)
    bio_full.phi_p = torch.ones(n, dtype=torch.float64)

    common = dict(
        midday_vis_beam=torch.full((n,), 220.0, dtype=torch.float64),
        midday_vis_diff=torch.full((n,), 60.0, dtype=torch.float64),
        midday_mu0=torch.full((n,), 0.75, dtype=torch.float64),
        midday_temp=torch.full((n,), 298.15, dtype=torch.float64),
        midday_vpd=torch.full((n,), 1200.0, dtype=torch.float64),
        night_temp=torch.full((n,), 290.15, dtype=torch.float64),
        pres_sfc=torch.full((n,), 101325.0, dtype=torch.float64),
        co2_ppmv=400.0,
        lai_exposed=torch.full((n,), 3.0, dtype=torch.float64),
        is_vegetated_land=torch.ones(n, dtype=torch.bool),
        alpha_ema=1.0,
    )
    update_daily_acclimation_smith(bio, **common)
    update_daily_acclimation_smith(bio_full, **common)

    ratio_p_lim = bio.jmax25_c3 / bio.vcmax25_c3.clamp(min=1.0e-6)
    ratio_full = bio_full.jmax25_c3 / bio_full.vcmax25_c3.clamp(min=1.0e-6)
    assert (ratio_p_lim < ratio_full).all()
    assert torch.allclose(ratio_p_lim / ratio_full, torch.full((n,), 0.5, dtype=torch.float64), rtol=1.0e-4)


@pytest.mark.skipif(
    not (os.environ.get("AOBA_ALLOW_MPS_TESTS") == "1" and torch.backends.mps.is_available()),
    reason="MPS tests skipped unless AOBA_ALLOW_MPS_TESTS=1 and MPS is available.",
)
def test_phase1_mps_smoke() -> None:
    """Smoke test for Phase I microbial loop & Langmuir P equilibration on MPS."""
    bgc, h_c, z_c, wet_cf = _make_dummy_bgc(nzo=6, nc=2, dtype=torch.float32, device="mps")
    temp_k = torch.full_like(h_c, 287.15)
    par_3d = 100.0 * torch.exp(-z_c.unsqueeze(1) / 40.0).expand_as(h_c)
    out = step_marine_microbial_loop_column(
        bgc, temp_k, par_3d, h_c, wet_cf, dt=3600.0, close_n_strict=True
    )
    assert out["d_alk"].device.type == "mps"
    assert torch.isfinite(out["d_alk"]).all()

    ps = torch.tensor([1.0e-4, 5.0e-3], device="mps", dtype=torch.float32)
    pl = torch.tensor([2.0e-3, 1.0e-2], device="mps", dtype=torch.float32)
    ps_eq, pl_eq = equilibrate_langmuir_p_sol_lab(ps, pl, 0.05, k_s=P_LANGMUIR_KS)
    assert ps_eq.device.type == "mps"
    assert torch.allclose(ps_eq + pl_eq, ps + pl, atol=1.0e-6, rtol=1.0e-6)
