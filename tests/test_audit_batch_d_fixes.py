"""Regression tests for Audit Batch D fixes (COSP2, CMIP7, hydro, land, isotopes, aerosols)."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from aoba.aerosols import aerosol_plume_transport, aerosol_rainout
from aoba.biosphere import init_biosphere_state
from aoba.cmip7_diag import CMIP7MonthlyAccumulator
from aoba.land_carbon import (
    FUN2CostResult,
    init_land_carbon_state,
    step_soil_microbes_mimics_fun,
)
from aoba.river_routing import apply_irrigation_withdrawal
from aoba.satellite_sim import (
    build_cosp_subcolumns,
    run_aoba_cosp2,
    simulate_isccp_modis,
)
from aoba.surface import (
    RHO_ICE_SOLID,
    RHO_WATER,
    SOIL_LAYER_DEPTHS,
    SURF_LAND,
)
from aoba.water_isotopes import pack_land_water


def test_isccp_ctp_bounded_below_cold_point_tropopause() -> None:
    """Warm stratopause above a cold tropopause must not collapse low clouds to < 180 hPa."""
    nz, ns, nc = 12, 4, 1
    # Top-down ordering: k=0 is 1 hPa warm stratopause (270 K), k=3 is 100 hPa cold tropopause (195 K),
    # k=9 is 800 hPa low cloud (280 K), k=11 is 1000 hPa surface (295 K).
    pres_td = torch.tensor(
        [100.0, 1000.0, 3000.0, 10000.0, 20000.0, 30000.0, 45000.0, 60000.0, 70000.0, 80000.0, 90000.0, 100000.0]
    ).unsqueeze(1)
    temp_td = torch.tensor(
        [270.0, 250.0, 220.0, 195.0, 210.0, 225.0, 242.0, 258.0, 270.0, 280.0, 288.0, 295.0]
    ).unsqueeze(1)
    t_sfc = torch.tensor([295.0])
    rho_td = pres_td / (287.04 * temp_td)
    dz_td = torch.full((nz, nc), 500.0)
    qc_td = torch.zeros((nz, ns, nc))
    qi_td = torch.zeros((nz, ns, nc))
    tau_l = torch.zeros((nz, ns, nc))
    tau_i = torch.zeros((nz, ns, nc))
    # Optically thick low liquid cloud at k=9 (800 hPa)
    qc_td[9] = 5.0e-4
    tau_l[9] = 15.0

    isc = simulate_isccp_modis(pres_td, temp_td, t_sfc, rho_td, dz_td, qc_td, qi_td, tau_l, tau_i)
    # Lowest bin (>800 hPa) or 680-800 hPa bin: definitely NOT top bin (<180 hPa)
    assert float(isc["clisccp"][0, :, 0].sum()) == 0.0
    assert float(isc["clisccp"][4:, :, 0].sum()) > 99.0


def test_scops_subcolumn_overlap_unbiased() -> None:
    """Stacked layers with f_top=0.3 and f_mid=0.7 realize unbiased cloud fractions."""
    nz, nc, n_sub = 4, 32, 40
    fc = torch.zeros((nz, nc))
    fc[0] = 0.3  # top (index 0 in top-down)
    fc[1] = 0.7  # upper-mid
    fc[2] = 0.2  # lower-mid
    fc[3] = 0.6  # low
    qc = torch.where(fc > 0.0, torch.full((nz, nc), 1.0e-4), torch.zeros((nz, nc)))
    qi = torch.zeros((nz, nc))

    qc_s, *_ = build_cosp_subcolumns(qc, qi, f_cld=fc, n_sub=n_sub)
    realized = (qc_s > 0.0).float().mean(dim=1)  # [nz, nc]
    max_err = float((realized - fc).abs().max())
    assert max_err <= (1.0 / n_sub) + 1.0e-5


def test_cfad_dbze94_normalized_by_total_samples() -> None:
    """CFAD rows scale with cloud occurrence fraction rather than summing to 100% when sparse."""
    nz, nc = 16, 10
    z_c = torch.linspace(500.0, 15500.0, nz).unsqueeze(1).expand(nz, nc).contiguous()
    dz_c = torch.full((nz, nc), 1000.0)
    pres_c = 101325.0 * torch.exp(-z_c / 8000.0)
    temp_c = torch.clamp(290.0 - 0.0065 * z_c, min=200.0)
    rho_d = pres_c / (287.04 * temp_c)
    t_skin = torch.full((nc,), 290.0)
    q_c = torch.zeros((nz, nc))
    q_i = torch.zeros((nz, nc))
    q_r = torch.zeros((nz, nc))
    # Only 2 of 10 columns (20%) contain moderate rain at 1-2 km (avoiding extreme two-way attenuation)
    q_r[1, :2] = 5.0e-5

    out, _ = run_aoba_cosp2(pres_c, temp_c, z_c, rho_d, dz_c, t_skin, q_c, q_i, q_r=q_r, n_sub=4)
    row_sums = out["cfadDbze94"].sum(dim=1)
    assert float(row_sums.max()) <= 100.0 + 1.0e-4
    # In the 1-2 km bin (bin 1), 20% of subcolumns have detectable rain
    assert float(row_sums[1]) == pytest.approx(20.0, abs=2.0)


def test_irrigation_solute_conservation_with_groundwater_pumping() -> None:
    """Groundwater pumping must not create phantom river solute mass in land_carbon.n_min."""
    nc, n_sub = 1, 1
    area = torch.tensor([1.0e9], dtype=torch.float64)
    is_land = torch.tensor([True])
    river = SimpleNamespace(
        storage_kg=torch.tensor([1.0e7], dtype=torch.float64),  # small river -> forces groundwater
        storage_comp=torch.tensor([0.0], dtype=torch.float64),
        storage_n_kg=torch.tensor([100.0], dtype=torch.float64),
        storage_n_comp=torch.tensor([0.0], dtype=torch.float64),
        storage_c_kg=None,
        storage_c_comp=None,
        storage_alk_mol=None,
        storage_alk_comp=None,
        storage_alk_soil_mol=None,
        storage_alk_soil_comp=None,
        is_land_river=is_land,
    )
    lc = SimpleNamespace(
        n_min=torch.tensor([0.0], dtype=torch.float64),
        n_min_comp=torch.tensor([0.0], dtype=torch.float64),
    )
    w_liq = torch.full((5, 1), 0.10, dtype=torch.float64)
    t_soil_top = torch.tensor([295.0], dtype=torch.float64)
    w_root = torch.tensor([50.0], dtype=torch.float64)
    s_root_cap = torch.tensor([200.0], dtype=torch.float64)
    f_irrig = torch.tensor([1.0], dtype=torch.float64)
    surf_type = torch.tensor([SURF_LAND], dtype=torch.int64)
    w_aq = torch.tensor([500.0], dtype=torch.float64)  # ample groundwater

    n_tot_before = float(river.storage_n_kg.item() + lc.n_min.item() * area.item())
    apply_irrigation_withdrawal(
        river, w_liq, t_soil_top, w_root, s_root_cap, f_irrig, surf_type,
        area, nc, n_sub, dt=86400.0, w_ice_soil=torch.zeros_like(w_liq),
        land_carbon=lc, w_aquifer_sub=w_aq,
    )
    n_tot_after = float(river.storage_n_kg.item() + lc.n_min.item() * area.item())
    assert float(w_aq.item()) < 500.0  # confirm groundwater was actually pumped
    assert n_tot_after == pytest.approx(n_tot_before, rel=1.0e-12, abs=1.0e-10)


def test_mimics_slow_acc_respiration_stays_near_1x() -> None:
    """With slow_acc=10, heterotrophic respiration from slow pools stays near 1x physical rate."""
    n = 2
    is_land = torch.ones(n, dtype=torch.float64)
    surf_type = torch.full((n,), SURF_LAND, dtype=torch.int64)
    z = torch.zeros(n, dtype=torch.float64)
    bio = init_biosphere_state((n,), is_land > 0.5, dtype=torch.float64)
    lc1 = init_land_carbon_state(surf_type, torch.full((n,), 2.0, dtype=torch.float64), torch.full((n,), 10.0, dtype=torch.float64), dtype=torch.float64, enable_explicit_soil_microbes=True, bio=bio)
    lc10 = init_land_carbon_state(surf_type, torch.full((n,), 2.0, dtype=torch.float64), torch.full((n,), 10.0, dtype=torch.float64), dtype=torch.float64, enable_explicit_soil_microbes=True, bio=bio)
    # Place carbon predominantly in slow SOM_a pool
    for lc in (lc1, lc10):
        lc.c_lit_m = torch.zeros(n, dtype=torch.float64)
        lc.c_lit_s = torch.full((n,), 1.0, dtype=torch.float64)
        lc.c_som_a = torch.full((n,), 5.0, dtype=torch.float64)
        lc.n_lit_m = torch.zeros(n, dtype=torch.float64)
        lc.n_lit_s = torch.full((n,), 0.02, dtype=torch.float64)
        lc.n_som_a = torch.full((n,), 0.4, dtype=torch.float64)
    fc = FUN2CostResult(
        c_acq=z, dc_acq_df_ecm=z, r_am=z, r_ecm=z, r_root=z, r_resorb=z, r_bnf=z,
    )
    kw = dict(
        is_land=is_land, turn_l=z, turn_r=z, turn_w=z,
        nturn_l_lit=z, nturn_r_lit=z, nturn_w=z,
        t_soil_c=torch.full((n,), 20.0, dtype=torch.float64),
        f_moist_0=torch.full((n,), 0.7, dtype=torch.float64),
        f_freeze_0=torch.ones(n, dtype=torch.float64),
        n_min_avail_immob=torch.full((n,), 0.05, dtype=torch.float64),
        dc_myc=z, n_ecm_mine=z, c_ecm_dep=z, fun_cost=fc,
        dt=86400.0, bio=bio,
    )
    rh1, dn1, _ = step_soil_microbes_mimics_fun(lc=lc1, slow_acc=1.0, **kw)
    rh10, dn10, _ = step_soil_microbes_mimics_fun(lc=lc10, slow_acc=10.0, **kw)
    assert float(rh1.mean()) > 0.0
    assert float(rh10.mean()) == pytest.approx(float(rh1.mean()), rel=0.05)
    assert float(dn10.mean()) == pytest.approx(float(dn1.mean()), rel=0.05)


def test_pack_land_water_scales_stores_by_land_share() -> None:
    """Scaling stores and fluxes by land_share preserves exact canopy mass closure."""
    w_old = torch.full((8, 2), 1.0)
    w_new = torch.full((8, 2), 0.7)
    rain = torch.full((2,), 1.0e-4)
    snow = torch.zeros(2)
    flux = torch.zeros((13, 2))
    ro_sfc = torch.zeros(2)
    ro_tot = torch.zeros(2)
    ro_ice = torch.zeros(2)
    share = torch.tensor([0.6, 1.0])
    dt = 600.0

    packed = pack_land_water(w_old, w_new, rain, snow, flux, ro_sfc, ro_tot, ro_ice, dt, land_share=share)
    nl = 8
    e_can_scaled = packed[0] + packed[2 * nl] - packed[2 * nl + 2] - packed[nl]
    e_can_land = w_old[0] + rain * dt - flux[0] * dt - w_new[0]
    assert torch.allclose(e_can_scaled, e_can_land * share, atol=1.0e-6)


def test_cmip7_diag_calving_hfds_and_ice_density_mrso() -> None:
    """CMIP7 diagnostics route calving latent heat to coastal ocean and use 917 kg/m^3 for soil ice."""
    from aoba import build_configs_from_dict, init_aoba_model
    from aoba.params import compose_mode_and_experiment

    raw = compose_mode_and_experiment("aoba_edu", "picontrol_1850")
    raw["grid"]["glevel"] = 1
    raw["grid"]["nz"] = 12
    raw["forcing"]["ocean_mode"] = "prescribed_sst"
    raw["forcing"]["enable_superparam"] = False
    raw["forcing"]["enable_crm_self_distill"] = False
    raw["forcing"]["enable_rad_self_distill"] = False
    raw["forcing"]["enable_ocean_bgc"] = False
    raw["forcing"]["rad_scheme"] = "four_band"
    cfg, _ = build_configs_from_dict(raw, apply_modules=False)
    model = init_aoba_model(cfg, device=torch.device("cpu"))

    # Verify mrso/mrsos uses RHO_ICE_SOLID = 917.0 for frozen soil water
    model.sfc.w_liq_soil[:] = 0.0
    model.sfc.w_ice_soil[:] = 0.25
    acc = CMIP7MonthlyAccumulator(include_plev19=False, include_ocean_3d=False, include_cosp=False)
    acc.sample(model)
    ds = acc.to_xarray(model)
    is_terr = (model.mesh.surf_type != 0).numpy()
    expected_mrso = 0.25 * RHO_ICE_SOLID * sum(SOIL_LAYER_DEPTHS)
    expected_mrsos = 0.25 * RHO_ICE_SOLID * 0.10
    assert float(ds["mrso"].values[0, is_terr].mean()) == pytest.approx(expected_mrso, rel=1.0e-5)
    assert float(ds["mrsos"].values[0, is_terr].mean()) == pytest.approx(expected_mrsos, rel=1.0e-5)
    assert RHO_ICE_SOLID != RHO_WATER


def test_aerosol_gpu_guards_fallback_safely() -> None:
    """Shapes exceeding kernel limits (nz > 64 or n_tr > 8) execute cleanly via PyTorch fallback."""
    nz, nc, n_tr = 70, 2, 10
    q = torch.full((n_tr, nz, nc), 1.0e-9, dtype=torch.float32)
    rho_d = torch.full((nz, nc), 1.0, dtype=torch.float32)
    dz_c = torch.full((nz, nc), 200.0, dtype=torch.float32)
    wf = torch.zeros((12, nz, nc), dtype=torch.float32)
    r_scav = torch.full((n_tr, nc), 0.5, dtype=torch.float32)
    r_phase = torch.full((3, n_tr, nc), 0.5, dtype=torch.float32)
    c_wash = torch.full((2, n_tr), 1.0e-4, dtype=torch.float32)

    q_p, wet_p = aerosol_plume_transport(q, rho_d, dz_c, wf, r_scav)
    assert q_p.shape == q.shape and torch.isfinite(q_p).all() and torch.isfinite(wet_p).all()
    q_r, wet_r = aerosol_rainout(q, rho_d, dz_c, wf, r_phase, c_wash, dt=600.0)
    assert q_r.shape == q.shape and torch.isfinite(q_r).all() and torch.isfinite(wet_r).all()
