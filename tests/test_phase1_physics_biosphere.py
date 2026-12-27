"""Unit and physical verification tests for microphysics, turbulence, biosphere, and surface."""

from __future__ import annotations

import math
from pathlib import Path
import sys

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from aoba import constants as C
from aoba.biosphere import (
    COST_C_SMITH,
    THETA_NRH,
    allocate_two_leaf_capacity,
    canopy_light_absorption_depury,
    compute_two_leaf_gas_exchange,
    init_biosphere_state,
    lambert_w0,
    non_rectangular_hyperbola,
    phi_psii_temperature,
    smith_omega,
    update_daily_acclimation_smith,
    update_daily_lai_root_height,
)
from aoba.microphysics import step_microphysics
from aoba.surface import (
    SURF_ICESHEET,
    SURF_LAND,
    SURF_OCEAN,
    SOIL_LAYER_DEPTHS,
    compute_ocean_albedo_briegleb,
    compute_surface_albedos,
    init_surface_state,
    step_multilayer_soil_hydrology,
    step_multilayer_soil_thermodynamics,
    step_surface,
)
from aoba.thermodynamics import diagnose_pressure_temperature, rcemip_analytic_sounding
from aoba.turbulence import (
    canopy_roughness_raupach,
    compute_convective_momentum_transport,
    compute_smagorinsky_lilly_3d,
    compute_surface_transfer,
    ocean_roughness_miller,
    step_mynn_level25,
)
from aoba.vertical_grid import build_vertical_grid, compute_stf_heights


def _available_devices() -> list[str]:
    devs = ["cpu"]
    if torch.backends.mps.is_available():
        devs.append("mps")
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


def test_microphysics_water_conservation_and_phase_partition(device: str) -> None:
    """Verify total column water conservation and warm-rain vs cold-snow fallout."""
    vgrid = build_vertical_grid(nz=32, device=device)
    z_datum = torch.zeros(2, device=device)
    z_w, z_c, dz_c = compute_stf_heights(vgrid, z_datum)
    snd = rcemip_analytic_sounding(z_c, z_w, sst=300.0)

    rho_d = snd["rho_d_c"].clone()
    theta_m = snd["theta_m_c"].clone()
    qv0 = snd["qv_c"].clone()
    qn = qv0.clone()
    qp = torch.zeros_like(qn)

    # Column 0: inject warm low-level supersaturation (z ~ 1.5 km, T > 285 K) -> liquid rain
    qn[5:9, 0] = qn[5:9, 0] + 4.0e-3
    # Column 1: inject cold upper-tropospheric supersaturation (z ~ 9-11 km, T < 245 K) -> snow
    qn[20:24, 1] = qn[20:24, 1] + 1.5e-3

    dt = 15.0
    init_col_water = (rho_d * (qn + qp) * dz_c).sum(dim=0)
    total_precip = torch.zeros(2, device=device)

    qv_cur = qv0.clone()
    for _ in range(20):
        res = step_microphysics(rho_d, theta_m, qn, qp, qv_cur, dz_c, dt=dt)
        theta_m, qn, qp, qv_cur = res.theta_m_c, res.q_n, res.q_p, res.q_v
        total_precip = total_precip + (res.precip_rain + res.precip_snow) * dt

    final_col_water = (rho_d * (qn + qp) * dz_c).sum(dim=0) + total_precip
    rel_err = torch.abs(final_col_water - init_col_water) / init_col_water
    assert float(rel_err.max().item()) < 1.0e-5
    assert float(res.precip_rain[0].item()) > 0.0
    assert float(res.precip_snow[0].item()) == 0.0


def test_rsl_and_mynn25_conservation(device: str) -> None:
    """Verify De Ridder (2010) RSL enhancement and MYNN Level 2.5 exact flux conservation."""
    # 1. RSL vs non-RSL transfer over a 25 m forest canopy (LAI = 5)
    hc = torch.tensor([25.0], device=device)
    lai = torch.tensor([5.0], device=device)
    d, z0m, z0h = canopy_roughness_raupach(hc, lai)
    z_ref = torch.tensor([30.0], device=device)
    u1 = torch.tensor([4.0], device=device)
    v1 = torch.tensor([0.0], device=device)
    thv1 = torch.tensor([299.0], device=device)
    thvs = torch.tensor([301.0], device=device)

    tr_no_rsl = compute_surface_transfer(u1, v1, thv1, thvs, z_ref, z0m, z0h, z0h, rsl_depth=None)
    tr_rsl = compute_surface_transfer(u1, v1, thv1, thvs, z_ref, z0m, z0h, z0h, rsl_depth=2.0 * hc - d)
    assert float(tr_rsl.c_m.item()) > float(tr_no_rsl.c_m.item())
    assert float(tr_rsl.c_h.item()) > float(tr_no_rsl.c_h.item())
    # Realistic friction velocity over tall tropical canopy (h_c=35m, U=8 m/s at z_1=30m -> u* < 1.8 m/s)
    d35, z0m35, z0h35 = canopy_roughness_raupach(
        torch.tensor([35.0], device=device), torch.tensor([4.5], device=device)
    )
    tr35 = compute_surface_transfer(
        torch.tensor([8.0], device=device), torch.tensor([0.0], device=device),
        torch.tensor([297.5], device=device), torch.tensor([297.5], device=device),
        torch.tensor([30.0], device=device), z0m35, z0h35, z0h35,
        rsl_depth=70.0 - d35,
    )
    assert float(tr35.u_star.item()) < 1.8

    # 2. Ocean smooth-viscous + Charnock roughness minimum at moderate u_*
    z0m_weak, _, _ = ocean_roughness_miller(torch.tensor([0.03], device=device))
    z0m_mod, _, _ = ocean_roughness_miller(torch.tensor([0.12], device=device))
    z0m_gale, _, _ = ocean_roughness_miller(torch.tensor([1.00], device=device))
    assert float(z0m_weak.item()) > float(z0m_mod.item())
    assert float(z0m_gale.item()) > float(z0m_mod.item())

    # 3. MYNN Level 2.5 column moisture & momentum conservation on batch of 16 columns
    vgrid = build_vertical_grid(nz=32, device=device)
    z_w, z_c, dz_c = compute_stf_heights(vgrid, torch.zeros(16, device=device))
    snd = rcemip_analytic_sounding(z_c, z_w, sst=300.0)

    rho_d = snd["rho_d_c"]
    u = torch.full_like(rho_d, 6.0)
    v = torch.full_like(rho_d, -2.0)
    thm = snd["theta_m_c"]
    qn = snd["qv_c"]
    qc = torch.zeros_like(qn)
    qi = torch.zeros_like(qn)
    qke = torch.full_like(qn, 0.10)

    ustar = torch.full((16,), 0.35, device=device)
    b_flux = torch.full((16,), 2.0e-3, device=device)
    taux = torch.full((16,), -0.12, device=device)
    tauy = torch.full((16,), 0.04, device=device)
    shf = torch.full((16,), 60.0, device=device)
    evap = torch.full((16,), 5.0e-5, device=device)
    dt = 15.0

    m0_u = (rho_d * u * dz_c).sum(dim=0)
    m0_q = (rho_d * qn * dz_c).sum(dim=0)

    u_n, v_n, thm_n, qn_n, qke_n, km, kh = step_mynn_level25(
        rho_d, u, v, thm, qn, qn, qc, qi, qke, z_c, z_w, dz_c,
        ustar, b_flux, taux, tauy, shf, evap, dt=dt,
    )
    m1_u = (rho_d * u_n * dz_c).sum(dim=0)
    m1_q = (rho_d * qn_n * dz_c).sum(dim=0)

    assert torch.allclose(m1_u, m0_u + taux * dt, rtol=1e-5, atol=1e-4)
    assert torch.allclose(m1_q, m0_q + evap * dt, rtol=1e-5, atol=1e-5)
    assert float(qke_n[0].mean().item()) > float(qke[0].mean().item())
    assert not torch.isnan(thm_n).any()

    # 4. 3D Smagorinsky-Lilly non-negativity and critical Richardson cutoff
    strain = torch.tensor([0.02, 0.02, 0.02], device=device)
    n2_vals = torch.tensor([-1.0e-4, 4.0e-5, 5.0e-4], device=device)  # Ri < 0, 0 < Ri < 0.25, Ri > 0.25
    nu_sgs, d_sgs = compute_smagorinsky_lilly_3d(strain, n2_vals, 4000.0, 4000.0, torch.full_like(strain, 200.0))
    assert float(nu_sgs[0].item()) > float(nu_sgs[1].item()) > 0.0
    assert float(nu_sgs[2].item()) == 0.0
    assert float(d_sgs[2].item()) == 0.0


def test_smith_nrh_pmodel_and_two_leaf_allocation(device: str) -> None:
    """Verify Smith et al. (2019) non-rectangular-hyperbola optimality and Two-Leaf allocation."""
    # 1. Exact first-order optimality condition d(A_j)/d(J_max) == c across m in (4c, 0.95)
    m_vals = torch.tensor([0.23, 0.30, 0.3629, 0.55, 0.78, 0.92], device=device)
    omega, omega_star = smith_omega(m_vals)
    assert (omega > 0.0).all()
    assert not torch.isnan(omega).any()

    # Finite-difference check of d(A_j)/d(J_max) at J_max = phi * I * omega
    phi_i = torch.full_like(m_vals, 200.0)
    jmax_opt = phi_i * omega
    eps = 0.2
    aj_plus = 0.25 * m_vals * non_rectangular_hyperbola(phi_i, jmax_opt + eps, THETA_NRH)
    aj_minus = 0.25 * m_vals * non_rectangular_hyperbola(phi_i, jmax_opt - eps, THETA_NRH)
    daj_djmax = (aj_plus - aj_minus) / (2.0 * eps)
    assert torch.allclose(daj_djmax, torch.full_like(m_vals, COST_C_SMITH), atol=1.0e-4)

    # Below m <= 4c, investment ceases cleanly
    om_zero, _ = smith_omega(torch.tensor([0.10, 4.0 * COST_C_SMITH], device=device))
    assert (om_zero == 0.0).all()

    # 2. Exact Two-Leaf conservation X_sun + X_sh == X and higher sunlit specific capacity
    vis_b = torch.tensor([260.0, 180.0], device=device)
    vis_d = torch.tensor([60.0, 90.0], device=device)
    mu0_mid = torch.tensor([0.85, 0.70], device=device)
    lai = torch.tensor([4.5, 2.0], device=device)
    acclim_rad = canopy_light_absorption_depury(vis_b, vis_d, mu0_mid, lai)
    inst_rad = canopy_light_absorption_depury(vis_b, vis_d, torch.tensor([0.60, 0.45], device=device), lai)

    x_tot = torch.tensor([120.0, 75.0], device=device)
    x_sun, x_sh = allocate_two_leaf_capacity(x_tot, acclim_rad, inst_rad.k_db, inst_rad.l_sun, lai)
    assert torch.allclose(x_sun + x_sh, x_tot, atol=1.0e-4)
    # Specific capacity per unit leaf area must be higher in sunlit leaves than shaded leaves!
    assert ((x_sun / inst_rad.l_sun) > (x_sh / inst_rad.l_sh)).all()

    # 3. Elevated CO2 acclimation down-regulates C3 V_cmax25 & C4 V_pmax25 and lowers F_4
    is_veg = torch.tensor([True, True], device=device)
    bio_400 = init_biosphere_state((2,), is_veg, device=device)
    bio_800 = init_biosphere_state((2,), is_veg, device=device)
    t_mid = torch.tensor([301.15, 293.15], device=device)
    t_ngt = torch.tensor([294.15, 285.15], device=device)
    vpd = torch.tensor([1600.0, 1000.0], device=device)
    p_s = torch.tensor([101325.0, 101325.0], device=device)

    for _ in range(60):
        update_daily_acclimation_smith(
            bio_400, vis_b, vis_d, mu0_mid, t_mid, vpd, t_ngt, p_s, 400.0, lai, is_veg, alpha_ema=0.20
        )
        update_daily_acclimation_smith(
            bio_800, vis_b, vis_d, mu0_mid, t_mid, vpd, t_ngt, p_s, 800.0, lai, is_veg, alpha_ema=0.20
        )

    assert (bio_800.vcmax25_c3 < bio_400.vcmax25_c3).all()
    assert (bio_800.vpmax25_c4 < bio_400.vpmax25_c4).all()
    assert (bio_800.f_c4 < bio_400.f_c4).all()

    # 4. Lambert W_0 accuracy and climate-driven prognostic LAI contrast (Tropical Wet vs Desert)
    z_test = torch.tensor([-0.36, -0.20, -0.05, 0.0, 1.5], device=device)
    w_val = lambert_w0(z_test)
    assert torch.allclose(w_val * torch.exp(w_val), z_test, atol=2.0e-6)

    bio_clim = init_biosphere_state((2,), is_veg, device=device)
    for _ in range(730):
        update_daily_lai_root_height(
            bio_clim,
            daily_precip_mm=torch.tensor([8.0, 0.05], device=device),   # Wet tropics vs hyper-arid desert
            daily_pet_mm=torch.tensor([4.5, 7.0], device=device),
            daily_ppfd_mol_m2=torch.tensor([42.0, 50.0], device=device),
            daily_temp_k=torch.tensor([299.15, 303.15], device=device),
            daily_vpd_pa=torch.tensor([900.0, 3500.0], device=device),
            pres_sfc=p_s,
            co2_ppmv=400.0,
            water_stress_beta=torch.tensor([1.0, 0.08], device=device),
            is_vegetated_land=is_veg,
        )
    assert float(bio_clim.lai[0].item()) > 3.0
    assert float(bio_clim.lai[1].item()) < 0.3
    assert float(bio_clim.h_canopy[0].item()) > 15.0
    assert float(bio_clim.h_canopy[1].item()) < 2.0

    # 5. Autonomous evergreen vs. deciduous leaf-habit emergence across 5 seasonal climate regimes
    #    (Kikuzawa, 1991; Sakai & Larcher, 1987; Givnish, 2002; Wang et al., 2023):
    #    [0: Humid Tropics, 1: Tropical Dry/Savanna, 2: Cool Temperate, 3: Boreal Taiga, 4: East Siberia Larix]
    veg5 = torch.ones(5, dtype=torch.bool, device=device)
    p5 = torch.full((5,), 101325.0, device=device)
    bio_evg = init_biosphere_state((5,), veg5, device=device)
    t_mean_c = torch.tensor([25.0, 26.0, 9.0, -4.0, -14.0], device=device)
    t_amp_c = torch.tensor([1.5, 4.0, 14.0, 19.0, 31.0], device=device)
    ppfd_mean = torch.tensor([42.0, 44.0, 26.0, 18.0, 17.0], device=device)
    ppfd_amp = torch.tensor([4.0, 8.0, 16.0, 16.0, 16.0], device=device)
    p_ann_mm = torch.tensor([2200.0, 950.0, 900.0, 520.0, 380.0], device=device)
    pet_ann_mm = torch.tensor([1350.0, 1450.0, 720.0, 420.0, 360.0], device=device)
    lai_winter = None
    lai_summer = None
    for day in range(5 * 365):
        doy = day % 365
        # Peak summer at doy=182, mid-winter at doy=0
        c_seas = -math.cos(2.0 * math.pi * doy / 365.0)
        t_day = C.T_FREEZE + t_mean_c + t_amp_c * c_seas
        t_min_day = t_day - torch.tensor([3.0, 5.0, 6.0, 6.0, 6.0], device=device)
        ppfd_day = torch.clamp(ppfd_mean + ppfd_amp * c_seas, min=0.5)
        # Tropical dry savanna (col 1) has a 5-month warm dry season when c_seas < -0.1
        is_dry_sav = (c_seas < -0.1)
        p_day = p_ann_mm / 365.0
        p_day = p_day.clone()
        p_day[1] = 0.2 if is_dry_sav else (p_ann_mm[1] / 210.0)
        pet_day = torch.clamp((pet_ann_mm / 365.0) * (1.0 + 0.6 * c_seas), min=0.05)
        vpd_day = torch.tensor([700.0, 2400.0 if is_dry_sav else 900.0, 800.0, 500.0, 500.0], device=device)
        beta_day = torch.tensor([1.0, 0.12 if is_dry_sav else 0.95, 0.90, 0.90, 0.85], device=device)
        update_daily_lai_root_height(
            bio_evg, p_day, pet_day, ppfd_day, t_day, vpd_day, p5, 400.0,
            water_stress_beta=beta_day, is_vegetated_land=veg5, daily_t_min_k=t_min_day,
        )
        if day == 4 * 365 + 15:
            lai_winter = bio_evg.lai.clone()
        elif day == 4 * 365 + 185:
            lai_summer = bio_evg.lai.clone()

    fe = bio_evg.f_evg
    assert fe is not None and lai_winter is not None and lai_summer is not None
    # Humid Tropics -> evergreen broadleaf; Boreal Taiga -> evergreen needleleaf with winter needles retained!
    assert float(fe[0].item()) > 0.70 and float(lai_winter[0].item()) > 3.0
    assert float(fe[3].item()) > 0.55 and float(lai_winter[3].item()) > 1.2
    # Tropical Dry Savanna & Cool Temperate -> lower evergreen share than Humid Tropics & Boreal Taiga
    assert float(fe[1].item()) < float(fe[0].item()) - 0.03
    assert float(fe[2].item()) < float(fe[3].item()) - 0.10
    # Extreme East Siberia (-51 C winter min < -40 C frost threshold) -> deciduous larch sheds needles in winter
    assert float(fe[4].item()) < 0.20 and float(lai_winter[4].item()) < 0.50
    assert float(lai_summer[4].item()) > float(lai_winter[4].item()) + 0.50


def test_surface_soil_permafrost_snow_burial_and_seaice(device: str) -> None:
    """Verify 5-layer soil freeze-thaw enthalpy conservation, snow burial, and fractional sea ice."""
    # 1. Exact enthalpy conservation across 0 degC soil freezing (zero-curtain test)
    t_soil = torch.full((5, 2), 273.65, device=device)  # +0.5 degC initial soil
    w_liq = torch.full((5, 2), 0.30, device=device)
    w_ice = torch.zeros((5, 2), device=device)
    dz = torch.tensor([0.05, 0.15, 0.40, 0.80, 1.60], device=device).unsqueeze(1)

    def _enthalpy(ts: torch.Tensor, wl: torch.Tensor, wi: torch.Tensor) -> torch.Tensor:
        mw = 1000.0 * wl
        mi = 917.0 * wi
        c_v = 1.26e6 + 4186.0 * mw + 2106.0 * mi
        return ((c_v * (ts - C.T_FREEZE) - C.L_F0 * mi) * dz).sum(dim=0)

    h_init = _enthalpy(t_soil, w_liq, w_ice)
    g_cool = torch.tensor([-80.0, 40.0], device=device)  # Strong cooling on col 0, warming on col 1
    dt = 600.0
    for _ in range(30):
        t_soil, w_liq, w_ice = step_multilayer_soil_thermodynamics(t_soil, w_liq, w_ice, g_cool, dt=dt)

    h_final = _enthalpy(t_soil, w_liq, w_ice)
    expected_dh = g_cool * (30.0 * dt)
    assert torch.allclose(h_final - h_init, expected_dh, rtol=5.0e-4, atol=250.0)
    # Column 0 must have formed soil ice and remain pinned near 273.15 K (zero-curtain!)
    assert float(w_ice[0, 0].item()) > 0.01
    assert abs(float(t_soil[0, 0].item()) - C.T_FREEZE) < 0.5

    # 2. Snow-burial masking: tall taiga vs short tundra under 120 kg/m^2 snow (~0.48 m depth)
    stypes = torch.tensor([SURF_LAND, SURF_LAND, SURF_OCEAN, SURF_ICESHEET], device=device)
    sfc = init_surface_state(stypes, t_init=268.0)
    sfc.bio.lai = torch.tensor([4.0, 1.5, 0.0, 0.0], device=device)
    sfc.bio.h_canopy = torch.tensor([18.0, 0.25, 0.0, 0.0], device=device)  # Taiga vs Tundra
    sfc.swe_land = torch.tensor([120.0, 120.0, 0.0, 1000.0], device=device)
    sfc.swe_max_season = sfc.swe_land.clone()

    mu0 = torch.tensor([0.5, 0.5, 0.15, 0.5], device=device)
    alb_vd, _, _, _, h_exp, lai_exp, a_sn, _ = compute_surface_albedos(sfc, mu0)
    # Short tundra (col 1) is buried within snow-covered fraction -> tiny exposed LAI & high snow albedo
    assert float(lai_exp[1].item()) < 0.05
    assert float(lai_exp[0].item()) > 3.5
    assert float(alb_vd[1].item()) > 0.75
    assert float(alb_vd[0].item()) < 0.25

    # 3. Ocean zenith albedo & sea-ice growth under polar winter cooling
    ocn_low_sun, _ = compute_ocean_albedo_briegleb(torch.tensor([0.10], device=device))
    ocn_high_sun, _ = compute_ocean_albedo_briegleb(torch.tensor([0.95], device=device))
    assert float(ocn_low_sun.item()) > 0.20
    assert float(ocn_high_sun.item()) < 0.04

    t_frz_2 = C.T_FREEZE - 0.054 * float(sfc.s_ocean_ml[2].item())
    sfc.t_ocean_ml[2] = t_frz_2 + 0.02
    u1 = torch.full((4,), 5.0, device=device)
    v1 = torch.zeros(4, device=device)
    t1 = torch.tensor([265.0, 265.0, 250.0, 245.0], device=device)  # Cold polar air over ocean col 2
    qv1 = torch.full((4,), 5.0e-4, device=device)
    p1 = torch.full((4,), 100500.0, device=device)
    ps = torch.full((4,), 101325.0, device=device)
    zref = torch.full((4,), 30.0, device=device)
    zeros = torch.zeros(4, device=device)
    lw_dn = torch.full((4,), 160.0, device=device)

    for _ in range(30):
        diag = step_surface(
            sfc, u1, v1, t1, qv1, p1, ps, zref,
            zeros, zeros, zeros, zeros, lw_dn, zeros, zeros, zeros, 400.0, dt=900.0,
        )
    assert float(sfc.m_seaice[2].item()) > 0.0
    assert 0.0 < float(diag.f_seaice[2].item()) < 1.0
    assert not torch.isnan(diag.shf).any()


def test_coare35_ocean_roughness_and_gpu_parity(device: str) -> None:
    """Verify COARE 3.5 neutral transfer scaling and Python-vs-GPU ocean pre-transfer parity."""
    # Evaluate neutral 10 m equivalent transfer coefficients across trade to gale winds
    u10_vals = torch.tensor([5.0, 8.0, 12.0, 15.0], device=device)
    thv1 = torch.full_like(u10_vals, 298.0)
    thvs = torch.full_like(u10_vals, 298.0)
    z10 = torch.full_like(u10_vals, 10.0)
    u_star = 0.035 * u10_vals
    for _ in range(8):
        z0m, z0h, z0q = ocean_roughness_miller(u_star)
        tr = compute_surface_transfer(u10_vals, torch.zeros_like(u10_vals), thv1, thvs, z10, z0m, z0h, z0q)
        u_star = tr.u_star

    assert (tr.c_q >= 1.05e-3).all() and (tr.c_q <= 1.25e-3).all()
    # Above moderate winds (U >= 8 m/s), momentum roughness exceeds scalar roughness so C_Q < C_M
    assert (tr.c_q[1:] < tr.c_m[1:]).all()

    # Compare full step_surface ocean fluxes against CPU reference when running on GPU
    if device != "cpu":
        st_ocn = torch.full((4,), SURF_OCEAN, dtype=torch.int32)
        sfc_cpu = init_surface_state(st_ocn, t_init=299.0)
        sfc_dev = init_surface_state(st_ocn.to(device), t_init=299.0)
        p_args = (
            torch.tensor([3.0, 7.0, 11.0, 15.0]),
            torch.zeros(4),
            torch.full((4,), 297.5),
            torch.full((4,), 0.014),
            torch.full((4,), 100900.0),
            torch.full((4,), 101325.0),
            torch.full((4,), 30.0),
            torch.full((4,), 300.0),
            torch.full((4,), 80.0),
            torch.full((4,), 260.0),
            torch.full((4,), 50.0),
            torch.full((4,), 390.0),
            torch.zeros(4),
            torch.zeros(4),
            torch.full((4,), 0.7),
            284.7,
        )
        d_cpu = step_surface(sfc_cpu, *p_args, dt=720.0)
        p_args_dev = tuple(v.to(device) if isinstance(v, torch.Tensor) else v for v in p_args)
        d_dev = step_surface(sfc_dev, *p_args_dev, dt=720.0)
        assert float((d_dev.lhf.cpu() - d_cpu.lhf).abs().max().item()) < 5.0e-2
        assert float((d_dev.u_star.cpu() - d_cpu.u_star).abs().max().item()) < 1.0e-4


def test_unified_cmt_conservation_clear_sky_and_shear(device: str) -> None:
    """Verify CMT zero-flux momentum conservation, clear-sky gating, shear damping, and KE heating."""
    vgrid = build_vertical_grid(nz=32, device=device)
    z_w, z_c, dz_c = compute_stf_heights(vgrid, torch.zeros(3, device=device))
    snd = rcemip_analytic_sounding(z_c, z_w, sst=300.0)
    rho_d = snd["rho_d_c"]
    thm = snd["theta_m_c"]
    qv = snd["qv_c"]
    qc = torch.zeros_like(rho_d)
    qi = torch.zeros_like(rho_d)
    # Col 0: deep moist convection; Col 1: dry clear sky (PBL heating only, P=0, qc=qi=0); Col 2: quiescent
    qc[:, 0] = torch.where((z_c[:, 0] > 1500.0) & (z_c[:, 0] < 9000.0), 3.0e-4, 0.0)
    precip = torch.tensor([1.5e-4, 0.0, 0.0], device=device)
    q_conv = torch.zeros_like(rho_d)
    q_conv[:, 0] = torch.where((z_c[:, 0] > 1200.0) & (z_c[:, 0] < 12000.0), 1.5e-4, 0.0)
    q_conv[0:2, 1] = 2.0e-4  # Dry near-surface heating must not trigger CMT

    u0 = -8.0 + 28.0 * torch.clamp(z_c / 12000.0, 0.0, 1.0)
    v0 = 4.0 - 10.0 * torch.clamp(z_c / 12000.0, 0.0, 1.0)
    dt = 720.0
    mass_c = rho_d * dz_c
    u_n, v_n, dth_fric, km_cmt = compute_convective_momentum_transport(
        rho_d, u0, v0, thm, qv, qc, qi, q_conv, precip, z_c, z_w, dz_c, dt, c_pg=0.55,
    )

    # 1. Exact column horizontal momentum conservation
    assert torch.allclose((mass_c * u_n).sum(dim=0), (mass_c * u0).sum(dim=0), rtol=1.0e-5, atol=1.0e-3)
    assert torch.allclose((mass_c * v_n).sum(dim=0), (mass_c * v0).sum(dim=0), rtol=1.0e-5, atol=1.0e-3)

    # 2. Dry clear-sky & quiescent columns have zero CMT eddy viscosity and zero wind/heating change
    assert float(km_cmt[:, 1:].abs().max().item()) == 0.0
    assert float((u_n[:, 1:] - u0[:, 1:]).abs().max().item()) == 0.0
    assert float(dth_fric[:, 1:].abs().max().item()) == 0.0

    # 3. Convective column damps vertical shear (1-step & multi-step)
    shear0 = abs(float((u0[16, 0] - u0[2, 0]).item()))
    shear1 = abs(float((u_n[16, 0] - u_n[2, 0]).item()))
    assert shear1 < shear0 - 0.03
    u_ms, v_ms = u0.clone(), v0.clone()
    for _ in range(12):
        u_ms, v_ms, _, _ = compute_convective_momentum_transport(
            rho_d, u_ms, v_ms, thm, qv, qc, qi, q_conv, precip, z_c, z_w, dz_c, dt, c_pg=0.55,
        )
    assert abs(float((u_ms[16, 0] - u_ms[2, 0]).item())) < shear0 - 0.5

    # 3b. CPU-vs-GPU (fused conv_cmt_col) parity check
    if device != "cpu":
        u_c, v_c, dth_c, km_c = compute_convective_momentum_transport(
            rho_d.cpu(), u0.cpu(), v0.cpu(), thm.cpu(), qv.cpu(), qc.cpu(), qi.cpu(),
            q_conv.cpu(), precip.cpu(), z_c.cpu(), z_w.cpu(), dz_c.cpu(), dt, c_pg=0.55,
        )
        assert float((u_n.cpu() - u_c).abs().max().item()) < 1.0e-5
        assert float((v_n.cpu() - v_c).abs().max().item()) < 1.0e-5
        assert float((dth_fric.cpu() - dth_c).abs().max().item()) < 1.0e-5
        assert km_cmt is not None and km_c is not None
        assert float((km_cmt.cpu() - km_c).abs().max().item()) < 1.0e-4

    # 4. Exact Boville & Bretherton (2003) discrete KE dissipation heating
    _, exner, _ = diagnose_pressure_temperature(rho_d[:, :1], thm[:, :1], qv[:, :1])
    ke0 = 0.5 * (mass_c[:, 0] * (u0[:, 0] ** 2 + v0[:, 0] ** 2)).sum()
    ke1 = 0.5 * (mass_c[:, 0] * (u_n[:, 0] ** 2 + v_n[:, 0] ** 2)).sum()
    heat_j = (mass_c[:, 0] * C.CP_D * (dth_fric[:, 0] * exner[:, 0] / (1.0 + C.RV_OVER_RD * qv[:, 0]))).sum()
    assert torch.allclose(heat_j, ke0 - ke1, rtol=1.0e-4, atol=5.0)


def test_crm_curtain_orientation_modes_and_rotational_invariance(device: str) -> None:
    """Verify random/shear 2D CRM orientation helpers and exact SO(2) rotational invariance."""
    from aoba.crm import CRMState, compute_crm_curtain_azimuth, step_crm_physics_and_dynamics
    from aoba.surface import SurfaceFluxDiagnostics

    vgrid = build_vertical_grid(nz=28, z_top=28000.0, device=device)
    z_w, z_c, dz_c = compute_stf_heights(vgrid, torch.zeros(4, device=device))
    snd = rcemip_analytic_sounding(z_c, z_w, sst=300.0)
    cell_ids = torch.tensor([0, 1, 2, 3], device=device)
    u_host = torch.zeros_like(z_c)
    v_host = torch.zeros_like(z_c)
    u_host[z_c > 7000.0] = 12.0
    v_host[:, 1] = torch.where(z_c[:, 1] > 7000.0, 10.0, 0.0)

    assert compute_crm_curtain_azimuth(cell_ids, u_host, v_host, z_c, mode="fixed") is None
    az_rand = compute_crm_curtain_azimuth(cell_ids, u_host, v_host, z_c, mode="random")
    assert az_rand is not None and (az_rand >= 0.0).all() and (az_rand < math.pi).all()
    az_shear = compute_crm_curtain_azimuth(cell_ids, u_host, v_host, z_c, mode="shear")
    assert az_shear is not None
    # Cell 0 has eastward shear (~0 rad), Cell 1 has NE shear (~atan2(10, 12))
    assert abs(float(az_shear[0].item())) < 0.1
    assert abs(float(az_shear[1].item()) - math.atan2(10.0, 12.0)) < 0.1

    # Verify SO(2) rotational invariance on 2D CRM with Coriolis & surface stress (pi/2 rotation)
    def _make_crm(u_val: float, v_val: float) -> CRMState:
        nz, nc, nx = 28, 1, 8
        thm4 = snd["theta_m_c"][:, :1].unsqueeze(-1).unsqueeze(-1).expand(nz, nc, 1, nx).clone()
        rho4 = snd["rho_d_c"][:, :1].unsqueeze(-1).unsqueeze(-1).expand(nz, nc, 1, nx).clone()
        qv4 = snd["qv_c"][:, :1].unsqueeze(-1).unsqueeze(-1).expand(nz, nc, 1, nx).clone()
        z4 = torch.zeros_like(thm4)
        return CRMState(
            rho_d=rho4, u=torch.full_like(thm4, u_val), v=torch.full_like(thm4, v_val),
            w=torch.zeros((nz + 1, nc, 1, nx), device=device), theta_m=thm4,
            q_n=qv4.clone(), q_p=z4.clone(), q_v=qv4, q_c=z4.clone(), q_i=z4.clone(),
            qke=torch.full_like(thm4, 1.0e-3), dx=4000.0, dy=4000.0,
            f_coriolis=torch.tensor([5.0e-5], device=device),
        )

    def _make_sfc(tx: float, ty: float) -> SurfaceFluxDiagnostics:
        o = torch.ones((1,), device=device)
        z = torch.zeros((1,), device=device)
        return SurfaceFluxDiagnostics(
            shf=30.0 * o, lhf=80.0 * o, evap=3.0e-5 * o, buoy_flux=1.0e-3 * o, u_star=0.3 * o,
            tau_x=tx * o, tau_y=ty * o, alb_vis_dir=z, alb_vis_dif=z, alb_nir_dir=z, alb_nir_dif=z,
            t_rad_sfc=300.0 * o, emiss_sfc=o, d_disp=z, z0m=z, runoff_total=z, runoff_ice=z,
            gpp=z, f_seaice=z, f_snow_land=z,
        )

    crm_base = _make_crm(8.0, 2.0)
    sfc_base = _make_sfc(-0.15, 0.04)
    torch.manual_seed(42)
    sp_base = step_crm_physics_and_dynamics(
        crm_base, vgrid, dt_crm=120.0, n_dyn_substeps=2,
        sfc_fluxes=sfc_base, crm_azimuth_rad=None,
    )

    # Rotate state counterclockwise by +pi/2: (u, v) = (-2, +8), and run with curtain azimuth = +pi/2
    crm_rot = _make_crm(-2.0, 8.0)
    sfc_rot = _make_sfc(-0.04, -0.15)
    tx_in_orig = sfc_rot.tau_x.clone()
    torch.manual_seed(42)
    sp_rot = step_crm_physics_and_dynamics(
        crm_rot, vgrid, dt_crm=120.0, n_dyn_substeps=2,
        sfc_fluxes=sfc_rot, crm_azimuth_rad=torch.tensor([0.5 * math.pi], device=device),
    )
    # Caller's sfc_fluxes must remain unmutated
    assert torch.allclose(sfc_rot.tau_x, tx_in_orig)
    # Rotated tendencies back in geo frame match 90-deg CCW rotation of base: du_rot = -dv_base, dv_rot = +du_base
    assert torch.allclose(sp_rot.du_dt, -sp_base.dv_dt, atol=1.0e-4, rtol=1.0e-3)
    assert torch.allclose(sp_rot.dv_dt, sp_base.du_dt, atol=1.0e-4, rtol=1.0e-3)
    assert torch.allclose(crm_rot.u, -crm_base.v, atol=1.0e-3, rtol=1.0e-3)
    assert torch.allclose(crm_rot.v, crm_base.u, atol=1.0e-3, rtol=1.0e-3)


def test_c4_offseason_dormancy_retention(device: str = "cpu") -> None:
    """Established C4 savannas retain C4 abundance through dry/cold dormancy while cool C3 forests stay C3."""
    dev = torch.device(device)
    veg = torch.tensor([True, True], device=dev)
    bio = init_biosphere_state((2,), veg, device=dev)
    bio.h_canopy = torch.tensor([2.5, 22.0], device=dev)
    bio.f_evg = torch.tensor([0.02, 0.30], device=dev)
    bio.lai = torch.tensor([1.8, 3.5], device=dev)

    vis_b = torch.tensor([360.0, 220.0], device=dev)
    vis_d = torch.tensor([90.0, 80.0], device=dev)
    mu0 = torch.tensor([0.85, 0.65], device=dev)
    t_mid = torch.tensor([273.15 + 32.0, 273.15 + 16.0], device=dev)
    vpd = torch.tensor([2200.0, 800.0], device=dev)
    t_night = torch.tensor([273.15 + 24.0, 273.15 + 10.0], device=dev)
    pres = torch.tensor([100500.0, 101000.0], device=dev)

    # 1. Active growing season: warm savanna converges to high C4, cool forest stays C3
    for _ in range(180):
        update_daily_acclimation_smith(
            bio, vis_b, vis_d, mu0, t_mid, vpd, t_night, pres, 284.7, bio.lai, veg,
        )
    assert float(bio.f_c4[0]) > 0.60, f"Savanna active f_c4={float(bio.f_c4[0]):.3f} too low"
    assert float(bio.f_c4[1]) < 0.15, f"Cool forest f_c4={float(bio.f_c4[1]):.3f} too high"

    # 2. 120-day dry-season dormancy (LAI=0.04, high T/dry or cool): established savanna f_c4 must be preserved
    lai_dorm = torch.tensor([0.04, 3.0], device=dev)
    t_dorm = torch.tensor([273.15 + 20.0, 273.15 + 14.0], device=dev)
    for _ in range(120):
        update_daily_acclimation_smith(
            bio, vis_b, vis_d, mu0, t_dorm, vpd, t_night, pres, 284.7, lai_dorm, veg,
        )
    assert float(bio.f_c4[0]) > 0.50, f"Savanna f_c4 decayed excessively during dormancy: {float(bio.f_c4[0]):.3f}"


def test_soil_recharge_macropore_parity_and_mass(device: str = "cpu") -> None:
    """Verify upstream wetting-front + root macropore recharge, mass conservation, and GPU kernel parity."""
    dev = torch.device(device)
    w_liq = torch.tensor(
        [[0.36, 0.34], [0.33, 0.31], [0.28, 0.27], [0.16, 0.16], [0.14, 0.14]],
        device=dev, dtype=torch.float32,
    )
    w_ice = torch.zeros_like(w_liq)
    rain = torch.tensor([6.0e-4, 6.0e-4], device=dev)
    z0 = torch.zeros(2, device=dev)
    s_root = torch.tensor([360.0, 260.0], device=dev)
    is_ice = torch.zeros(2, dtype=torch.bool, device=dev)
    w_aq = torch.tensor([25.0, 10.0], device=dev)
    f_org = torch.tensor(
        [[0.25, 0.0], [0.15, 0.0], [0.05, 0.0], [0.0, 0.0], [0.0, 0.0]],
        device=dev, dtype=torch.float32,
    )
    dz = torch.tensor(SOIL_LAYER_DEPTHS, device=dev).unsqueeze(1)
    dt = 1800.0

    wl_n, sfc_r, sub_r, aq_n = step_multilayer_soil_hydrology(
        w_liq, w_ice, rain, z0, z0, z0, z0, s_root, is_ice, dt,
        w_aquifer_mm=w_aq, f_org_soil=f_org, return_aquifer=True,
    )
    m0 = (1000.0 * dz * w_liq).sum(dim=0) + w_aq
    m1 = (1000.0 * dz * wl_n).sum(dim=0) + aq_n
    net_in = (rain - sfc_r - sub_r) * dt
    assert torch.allclose(m1 - m0, net_in, atol=2.0e-3, rtol=1.0e-4)
    assert (wl_n[3] > w_liq[3]).all(), "Layer 3 did not recharge from wet top layers"

    if device != "cpu":
        wl_cpu, sfc_cpu, sub_cpu, aq_cpu = step_multilayer_soil_hydrology(
            w_liq.cpu(), w_ice.cpu(), rain.cpu(), z0.cpu(), z0.cpu(), z0.cpu(), z0.cpu(),
            s_root.cpu(), is_ice.cpu(), dt, w_aquifer_mm=w_aq.cpu(), f_org_soil=f_org.cpu(), return_aquifer=True,
        )
        assert torch.allclose(wl_n.cpu(), wl_cpu, atol=2.0e-5, rtol=1.0e-4)
        assert torch.allclose(sfc_r.cpu(), sfc_cpu, atol=1.0e-8, rtol=1.0e-4)
        assert torch.allclose(sub_r.cpu(), sub_cpu, atol=1.0e-8, rtol=1.0e-4)
        assert torch.allclose(aq_n.cpu(), aq_cpu, atol=2.0e-4, rtol=1.0e-4)


def test_amazon_hysteresis_escape_and_boreal_lai_bounds(device: str = "cpu") -> None:
    """Verify seasonal humid Amazonia escapes C4-deciduous hysteresis and boreal/tundra LAI stay bounded."""
    dev = torch.device(device)
    veg3 = torch.ones(3, dtype=torch.bool, device=dev)
    p3 = torch.full((3,), 101325.0, device=dev)
    bio = init_biosphere_state((3,), veg3, device=dev)
    # Index 0: Southern Amazonia seeded in degraded deciduous/C4 state; 1: Boreal Taiga seeded high; 2: High Tundra
    bio.f_evg = torch.tensor([0.10, 0.80, 0.80], device=dev)
    bio.f_c4 = torch.tensor([0.58, 0.02, 0.01], device=dev)
    bio.lai_evg = torch.tensor([0.35, 3.80, 3.60], device=dev)
    bio.lai = torch.tensor([2.50, 3.90, 3.70], device=dev)
    bio.h_canopy = torch.tensor([20.0, 14.0, 12.0], device=dev)

    t_mean = torch.tensor([27.0, -3.5, -10.5], device=dev)
    t_amp = torch.tensor([1.8, 18.5, 18.0], device=dev)
    p_ann = torch.tensor([2250.0, 550.0, 400.0], device=dev)
    pet_ann = torch.tensor([1990.0, 520.0, 360.0], device=dev)
    ppfd_m = torch.tensor([41.0, 18.0, 15.0], device=dev)
    ppfd_a = torch.tensor([4.5, 17.5, 14.5], device=dev)
    vpd_base = torch.tensor([1350.0, 400.0, 280.0], device=dev)
    lai_sum = torch.zeros(3, device=dev)
    n_sum = 0
    for yr in range(7):
        for doy in range(365):
            c_s = -math.cos(2.0 * math.pi * doy / 365.0)
            t_d = C.T_FREEZE + t_mean + t_amp * c_s
            tmin_d = t_d - torch.tensor([4.5, 6.5, 6.0], device=dev)
            in_dry = c_s < -math.cos(math.pi * 2.5 / 12.0)
            p_d = p_ann / 365.0
            p_d = p_d.clone()
            if in_dry:
                p_d[0] = (p_ann[0] / 365.0) * 0.20
            else:
                p_d[0] = (p_ann[0] / 365.0) * (1.0 - (2.5 / 12.0) * 0.20) / (9.5 / 12.0)
            pet_d = torch.clamp((pet_ann / 365.0) * (1.0 + 0.55 * c_s * torch.clamp(t_amp / 15.0, max=1.2)), min=0.05)
            ppfd_d = torch.clamp(ppfd_m + ppfd_a * c_s, min=0.2)
            vpd_d = vpd_base * (1.25 if in_dry else 0.90)
            ws_b = torch.tensor([0.72 if in_dry else 0.95, 0.92, 0.90], device=dev)
            vis_b = ppfd_d * 1000.0 / (86400.0 * 0.45 * 4.57) * 1.6
            update_daily_acclimation_smith(
                bio, vis_b, vis_b * 0.35, torch.tensor([0.85, 0.45, 0.35], device=dev),
                t_d + 3.0, vpd_d, t_d - 3.0, p3, 284.3, bio.lai, veg3,
            )
            update_daily_lai_root_height(
                bio, p_d, pet_d, ppfd_d, t_d, vpd_d, p3, 284.3,
                water_stress_beta=ws_b, is_vegetated_land=veg3, daily_t_min_k=tmin_d,
            )
            if yr == 6:
                lai_sum = lai_sum + bio.lai
                n_sum += 1

    lai_ann = lai_sum / float(n_sum)
    assert float(bio.f_evg[0]) > 0.75, f"Southern Amazon failed evergreen recovery: f_evg={float(bio.f_evg[0]):.3f}"
    assert float(bio.f_c4[0]) < 0.15, f"Southern Amazon remained C4-locked: f_c4={float(bio.f_c4[0]):.3f}"
    assert float(lai_ann[0]) > 3.9, f"Southern Amazon LAI too low: {float(lai_ann[0]):.2f}"
    assert 1.0 < float(lai_ann[1]) < 2.8, f"Boreal Taiga LAI out of bounds: {float(lai_ann[1]):.2f}"
    assert float(lai_ann[2]) < 1.0 and float(bio.h_canopy[2]) < 4.0, (
        f"High Tundra overgrown: LAI={float(lai_ann[2]):.2f}, hc={float(bio.h_canopy[2]):.2f}"
    )


def test_mynn_surface_fog_buoyancy_and_inv_shield_parity() -> None:
    """Verify MYNN 1.0*r_grid moist buoyancy, elevated thermal is_sc_inv guard, and CPU/MPS parity."""
    from aoba import constants as C
    from aoba.thermodynamics import qsat_mixed

    for nz in (42, 72):
        nc = 8
        dz = torch.full((nz,), 100.0)
        dz[0] = 60.0
        dz[1] = 80.0
        z_w = torch.cat([torch.zeros(1), torch.cumsum(dz, dim=0)], dim=0)
        z_c = 0.5 * (z_w[:-1] + z_w[1:])
        z_c2 = z_c.unsqueeze(1).expand(nz, nc).contiguous()
        z_w2 = z_w.unsqueeze(1).expand(nz + 1, nc).contiguous()
        dz2 = dz.unsqueeze(1).expand(nz, nc).contiguous()

        # Construct convective/neutral surface-foggy column (qc[0]=5 g/kg, dtheta=0, dthl>2.5 K, dqn<-1 g/kg)
        theta = torch.full((nz, nc), 290.0)
        theta[1:] = 290.0 + 0.003 * (z_c2[1:] - z_c2[0:1])
        theta[1] = 289.95  # slightly unstable across k=0->1
        pres = 101325.0 * torch.exp(-z_c2 / 8400.0)
        exner = (pres / C.P_REF) ** (C.R_D / C.CP_D)
        temp = theta * exner
        rho_d = pres / (C.R_D * temp)
        qsat0, _ = qsat_mixed(temp, pres)
        qv = 0.70 * qsat0
        qv[0] = qsat0[0]
        qc = torch.zeros_like(qv)
        qc[0] = 5.0e-3
        qi = torch.zeros_like(qv)
        qn = qv + qc + qi
        thm = theta * (1.0 + C.RV_OVER_RD * qv)
        u = torch.full_like(qv, 8.0)
        v = torch.zeros_like(qv)
        qke = torch.full_like(qv, 0.8)
        ustar = torch.full((nc,), 0.35)
        b_flux = torch.full((nc,), 1.0e-3)
        taux = torch.full((nc,), -0.10)
        tauy = torch.zeros((nc,))
        shf = torch.full((nc,), 20.0)
        evap = torch.full((nc,), 5.0e-5)

        out_cpu = step_mynn_level25(
            rho_d, u, v, thm, qn, qv, qc, qi, qke, z_c2, z_w2, dz2,
            ustar, b_flux, taux, tauy, shf, evap, dt=720.0, do_sat_adj=False,
        )
        kh0_cpu = float(out_cpu[6][0].mean().item())
        assert kh0_cpu > 5.0, f"Surface fog collapsed Kh[0] to {kh0_cpu:.3f} m^2/s (nz={nz})"

        if torch.backends.mps.is_available():
            dev = torch.device("mps")
            out_mps = step_mynn_level25(
                rho_d.to(dev), u.to(dev), v.to(dev), thm.to(dev), qn.to(dev),
                qv.to(dev), qc.to(dev), qi.to(dev), qke.to(dev),
                z_c2.to(dev), z_w2.to(dev), dz2.to(dev),
                ustar.to(dev), b_flux.to(dev), taux.to(dev), tauy.to(dev),
                shf.to(dev), evap.to(dev), dt=720.0, do_sat_adj=False,
            )
            for idx_t in (0, 1, 2, 3, 4, 5, 6):
                diff = float((out_cpu[idx_t] - out_mps[idx_t].cpu()).abs().max().item())
                scale = max(float(out_cpu[idx_t].abs().max().item()), 1.0)
                assert diff / scale < 1.0e-4, f"MYNN nz={nz} out[{idx_t}] CPU/MPS diff={diff:.3e}"


if __name__ == "__main__":
    for dev in _available_devices():
        print(f"Running Phase 1 Physics/Turbulence/Biosphere/Surface tests on device={dev}...")
        test_microphysics_water_conservation_and_phase_partition(dev)
        test_rsl_and_mynn25_conservation(dev)
        test_smith_nrh_pmodel_and_two_leaf_allocation(dev)
        test_surface_soil_permafrost_snow_burial_and_seaice(dev)
        test_coare35_ocean_roughness_and_gpu_parity(dev)
        test_unified_cmt_conservation_clear_sky_and_shear(dev)
        test_crm_curtain_orientation_modes_and_rotational_invariance(dev)
        test_c4_offseason_dormancy_retention(dev)
        test_soil_recharge_macropore_parity_and_mass(dev)
        test_amazon_hysteresis_escape_and_boreal_lai_bounds(dev)
    print("ALL PHASE 1 PHYSICS, TURBULENCE, BIOSPHERE & SURFACE TESTS PASSED!")

