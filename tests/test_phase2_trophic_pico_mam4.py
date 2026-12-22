"""Phase II tests: marine fish (Theme A-eco), terrestrial fauna (Theme B-wild), PICO/icebergs (Theme E.2), and MAM4 (Theme E.3)."""

from __future__ import annotations

import math

import pytest
import torch

from aoba import constants as C
from aoba.aerosols import (
    MAM4_ALPHA_WET,
    MAM4_IDX_BC,
    MAM4_IDX_DUST,
    MAM4_IDX_POA,
    MAM4_IDX_SO4,
    MAM4_IDX_SOA,
    MAM4_IDX_SS,
    MAM4_MODE_ACCUM,
    MAM4_MODE_PRIMARY_C,
    init_natural_aerosol_state,
    step_mam4_microphysics_column,
    step_natural_aerosols_column,
)
from aoba.icebergs import add_calving_flux_to_icebergs, init_iceberg_state, step_icebergs
from aoba.icesheet import compute_pico_basal_melt, init_icesheet_state, step_sia_icesheet_scvt
from aoba.marine_fish import (
    FISH_CN_RATIO,
    M_CARBON_KG_MOL,
    R_O2_TO_C,
    build_map_free_eez_map,
    compute_metabolic_o2_index,
    init_marine_fish_state,
    sink_fish_fecal_pellets_column,
    step_marine_fish_and_fisheries,
)
from aoba.scvt_mesh import build_scvt_mesh
from aoba.microphysics import compute_sulfate_aged_dust_inp_factor
from aoba.terrestrial_fauna import (
    FAUNA_CN_RATIO,
    SURF_LAND,
    init_terrestrial_fauna_state,
    step_terrestrial_fauna,
)


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1.0e-12), (torch.float32, 1.0e-6)])
def test_theme_a_eco_25bin_fish_closure_and_metabolic_o2(dtype: torch.dtype, tol: float) -> None:
    """25-bin fish ecosystem closes C, N, O2, and Alk budgets and responds to hypoxia via Phi."""
    n_o = 3
    wet = torch.ones(n_o, dtype=torch.bool)
    st = init_marine_fish_state(n_o, wet, dtype=dtype)
    assert st.fish_spec.shape[2] == 25

    t_pel = torch.full((n_o,), 285.15, dtype=dtype)
    t_bot = torch.full((n_o,), 278.15, dtype=dtype)
    o2_pel = torch.tensor([240.0, 120.0, 12.0], dtype=dtype)
    o2_bot = torch.tensor([200.0, 100.0, 10.0], dtype=dtype)
    sal = torch.full((n_o,), 35.0, dtype=dtype)
    npp_c = torch.full((n_o,), 1.0e-6, dtype=dtype)
    det_c = torch.full((n_o,), 2.0e-7, dtype=dtype)
    det_n = det_c / FISH_CN_RATIO
    fe = torch.full((n_o,), 0.8, dtype=dtype)
    depth = torch.full((n_o,), 1500.0, dtype=dtype)
    dt = 86400.0

    # Metabolic index Phi drops sharply in hypoxic water (cell 2 vs normoxic cell 0)
    phi_norm = compute_metabolic_o2_index(o2_pel[0], t_pel[0], sal[0], mass_kg=1.0)
    phi_hyp = compute_metabolic_o2_index(o2_pel[2], t_pel[2], sal[2], mass_kg=1.0)
    assert float(phi_norm.item()) > 2.0
    assert float(phi_hyp.item()) < 0.5

    def _tot_c() -> torch.Tensor:
        return (st.fish_spec + st.fish_spec_comp).sum(dim=(1, 2)) + (st.benthic_det_c + st.benthic_det_c_comp)

    def _tot_n() -> torch.Tensor:
        return (st.fish_spec + st.fish_spec_comp).sum(dim=(1, 2)) / FISH_CN_RATIO + (
            st.benthic_det_n + st.benthic_det_n_comp
        )

    c0 = _tot_c().clone()
    n0 = _tot_n().clone()

    out = step_marine_fish_and_fisheries(
        st,
        wet_sfc=wet,
        t_pel_k=t_pel,
        t_bot_k=t_bot,
        o2_pel_mmol_m3=o2_pel,
        o2_bot_mmol_m3=o2_bot,
        sal_pel_psu=sal,
        sal_bot_psu=sal,
        npp_int_molc_m2s=npp_c,
        det_rain_c_mol_m2s=det_c,
        det_rain_n_mol_m2s=det_n,
        fe_sfc_nm=fe,
        depth_m=depth,
        dt=dt,
        enable_fisheries=False,
        close_cn_strict=True,
    )

    c_in = (out["d_npp_used_molc_m2s"] + det_c) * 1.0e3 * dt
    c_out = (out["d_dic_molc_m2s"] + out["pellet_c_mol_m2s"] + out["harvest_c_kgc_m2s"] / M_CARBON_KG_MOL) * 1.0e3 * dt
    c_err = ((_tot_c() - c0 - (c_in - c_out)).abs() / c0.clamp(min=1.0e-6)).max().item()

    n_in = (out["d_npp_used_moln_m2s"] + det_n) * 1.0e3 * dt
    n_out = (out["d_nh4_moln_m2s"] + out["pellet_n_mol_m2s"] + out["harvest_n_kgn_m2s"] / 0.014007) * 1.0e3 * dt
    n_err = ((_tot_n() - n0 - (n_in - n_out)).abs() / n0.clamp(min=1.0e-6)).max().item()

    o2_err = (out["d_o2_molo2_m2s"] + R_O2_TO_C * out["d_dic_molc_m2s"]).abs().max().item()
    alk_err = (out["d_alk_moleq_m2s"] - out["d_nh4_moln_m2s"]).abs().max().item()

    assert c_err < tol, f"Fish C err {c_err} >= {tol}"
    assert n_err < tol, f"Fish N err {n_err} >= {tol}"
    assert o2_err < tol, f"Fish O2 stoich err {o2_err} >= {tol}"
    assert alk_err < tol, f"Fish Alk stoich err {alk_err} >= {tol}"
    assert float(st.metabolic_o2_phi[2].item()) < float(st.metabolic_o2_phi[0].item())


def test_theme_a_eco_fecal_pellet_column_closure() -> None:
    """Fast-sinking (200 m/d) fecal pellets conserve C and N identically across variable bathymetry."""
    nzo, n_o = 8, 3
    h_c = torch.full((nzo, n_o), 250.0, dtype=torch.float64)
    wet_cf = torch.ones((nzo, n_o), dtype=torch.float64)
    wet_cf[5:, 1] = 0.0  # shallow shelf cell
    temp_k = torch.full((nzo, n_o), 282.15, dtype=torch.float64)
    pellet_c = torch.tensor([1.0e-6, 5.0e-7, 2.0e-7], dtype=torch.float64)
    pellet_n = pellet_c / FISH_CN_RATIO
    dt = 86400.0

    remin_c, remin_n, benth_c = sink_fish_fecal_pellets_column(
        pellet_c, pellet_n, h_c, wet_cf, temp_k, dt, w_pellet_m_d=200.0
    )
    tot_c = (remin_c * h_c * wet_cf).sum(dim=0) + benth_c
    expect_c = pellet_c * dt
    assert float(((tot_c - expect_c).abs() / expect_c).max().item()) < 1.0e-12
    assert torch.allclose(remin_n, remin_c / FISH_CN_RATIO, rtol=1.0e-12, atol=1.0e-18)


def test_theme_b_wild_4guild_cn_closure_starvation_and_fire_reduction() -> None:
    """4-guild terrestrial fauna closes C/N, depletes fat before structural mass under starvation, and cuts fire fuel."""
    n = 2
    surf = torch.full((n,), SURF_LAND, dtype=torch.int64)
    st = init_terrestrial_fauna_state(surf, dtype=torch.float64)
    assert st.fauna_mass.shape == (n, 4)

    def _tot_c() -> torch.Tensor:
        return (st.fauna_mass + st.fauna_mass_comp + st.fauna_fat + st.fauna_fat_comp).sum(dim=-1)

    c0 = _tot_c().clone()
    fire_acc = torch.tensor([1.0, 1.0], dtype=torch.float64)
    dt = 86400.0
    out = step_terrestrial_fauna(
        st,
        surf_type=surf,
        t_sfc_k=torch.full((n,), 295.15, dtype=torch.float64),
        dt=dt,
        c_leaf=torch.tensor([0.8, 0.8], dtype=torch.float64),
        c_lit_fast=torch.tensor([0.5, 0.5], dtype=torch.float64),
        f_evg=torch.tensor([0.1, 0.9], dtype=torch.float64),
        fire_accum=fire_acc,
        close_strict=True,
    )
    c_in = out["d_c_leaf_consumed"] + out["d_c_lit_consumed"]
    c_out = (out["fauna_resp_kgc_m2s"] + out["dung_c_kgc_m2s"] + out["carcass_c_kgc_m2s"]) * dt
    c_err = ((_tot_c() - c0 - (c_in - c_out)).abs() / c0.clamp(min=1.0e-12)).max().item()
    assert c_err < 1.0e-12

    n_in = c_in / FAUNA_CN_RATIO
    n_out = (out["dung_n_kgn_m2s"] + out["carcass_n_kgn_m2s"]) * dt
    dn_bio = (_tot_c() - c0) / FAUNA_CN_RATIO
    assert float(((dn_bio - (n_in - n_out)).abs() / c0.clamp(min=1.0e-12)).max().item()) < 1.0e-12
    assert (out["fire_fuel_removed_frac"] > 0.0).any()
    assert (out["d_fire_accum"] <= 0.0).all()

    # Starvation draws down fat depot fractionally faster than structural mass
    st_s = init_terrestrial_fauna_state(surf, dtype=torch.float64)
    m_before = st_s.fauna_mass.clone()
    f_before = st_s.fauna_fat.clone()
    step_terrestrial_fauna(
        st_s,
        surf_type=surf,
        t_sfc_k=torch.full((n,), 290.15, dtype=torch.float64),
        dt=86400.0 * 10.0,
        c_leaf=torch.zeros(n, dtype=torch.float64),
        c_lit_fast=torch.zeros(n, dtype=torch.float64),
        close_strict=True,
    )
    f_rel_loss = ((f_before - st_s.fauna_fat) / f_before.clamp(min=1.0e-12)).mean().item()
    m_rel_loss = ((m_before - st_s.fauna_mass) / m_before.clamp(min=1.0e-12)).mean().item()
    assert f_rel_loss > m_rel_loss


def test_theme_b_wild_scvt_migration_mass_conservation() -> None:
    """SCVT edge migration conserves total area-integrated fauna biomass."""
    mesh = build_scvt_mesh(glevel=0, n_lloyd_iter=2, use_earth2014=False, device=torch.device("cpu"))
    n = int(mesh.n_cells)
    surf = torch.full((n,), SURF_LAND, dtype=torch.int64)
    st = init_terrestrial_fauna_state(surf, dtype=torch.float64)
    st.fauna_mass[0] *= 8.0
    st.fauna_fat[0] *= 8.0
    area = mesh.area_cell.to(torch.float64)
    tot_before = ((st.fauna_mass + st.fauna_fat).sum(dim=-1) * area).sum().item()

    out = step_terrestrial_fauna(
        st,
        surf_type=surf,
        t_sfc_k=torch.full((n,), 292.15, dtype=torch.float64),
        dt=86400.0,
        c_leaf=torch.full((n,), 1.0, dtype=torch.float64),
        c_lit_fast=torch.full((n,), 0.6, dtype=torch.float64),
        mesh=mesh,
        area_cell=area,
        close_strict=True,
    )
    mig_net = (out["migration_delta_c"] * area).sum().item()
    assert abs(mig_net) / max(tot_before, 1.0) < 1.0e-12


def test_theme_e2_pico_melt_refreeze_and_energy_balance() -> None:
    """PICO produces warm-CDW melt vs cold-cavity refreezing and obeys Q + L_f * M == 0."""
    n = 5
    h_ice = torch.linspace(900.0, 250.0, n, dtype=torch.float64)
    z_bed = torch.full((n,), -1200.0, dtype=torch.float64)
    area = torch.full((n,), 1.0e10, dtype=torch.float64)
    shelf = torch.ones(n, dtype=torch.bool)
    sal = torch.full((n,), 34.6, dtype=torch.float64)

    warm = compute_pico_basal_melt(h_ice, z_bed, area, shelf, torch.full((n,), 274.65, dtype=torch.float64), sal)
    cold = compute_pico_basal_melt(h_ice, z_bed, area, shelf, torch.full((n,), 270.65, dtype=torch.float64), sal)

    assert float(warm.basal_melt_m_yr[0].item()) > 0.0
    assert float(cold.basal_melt_m_yr[0].item()) < 0.0
    assert torch.allclose(warm.heat_flux_ocn_wm2 + C.L_F0 * warm.basal_melt_kgm2s, torch.zeros(n, dtype=torch.float64), atol=1.0e-10)
    assert torch.allclose(cold.heat_flux_ocn_wm2 + C.L_F0 * cold.basal_melt_kgm2s, torch.zeros(n, dtype=torch.float64), atol=1.0e-10)


def test_theme_e2_iceberg_10class_mass_and_enthalpy_conservation() -> None:
    """10-class drifting icebergs conserve mass + melt and satisfy Q_melt + L_f * M_melt == 0."""
    mesh = build_scvt_mesh(glevel=0, n_lloyd_iter=2, use_earth2014=False, device=torch.device("cpu"))
    n_o = int(mesh.n_cells)
    is_ocean = torch.ones(n_o, dtype=torch.bool)
    st = init_iceberg_state(n_o, device="cpu", dtype=torch.float64)
    calved = torch.zeros(n_o, dtype=torch.float64)
    calved[0] = 500.0
    add_calving_flux_to_icebergs(st, calved, is_ocean)

    area = mesh.area_cell.to(torch.float64)
    m_init = (st.berg_mass_10.sum(dim=1) * area).sum().item()
    dt = 3600.0
    out = step_icebergs(
        st,
        mesh,
        is_ocean,
        t_ocn_sfc_k=torch.full((n_o,), 278.15, dtype=torch.float64),
        s_ocn_sfc_psu=torch.full((n_o,), 34.0, dtype=torch.float64),
        u_ocn_x=torch.full((n_o,), 0.15, dtype=torch.float64),
        u_ocn_y=torch.full((n_o,), -0.05, dtype=torch.float64),
        u_air_x=torch.full((n_o,), 4.0, dtype=torch.float64),
        u_air_y=torch.zeros(n_o, dtype=torch.float64),
        f_seaice=torch.zeros(n_o, dtype=torch.float64),
        dt=dt,
    )
    m_end = (st.berg_mass_10.sum(dim=1) * area).sum().item()
    m_melt = (out["fw_melt_kgm2s"] * dt * area).sum().item()
    assert abs((m_end + m_melt) - m_init) / m_init < 1.0e-12
    assert torch.allclose(out["heat_melt_wm2"] + C.L_F0 * out["fw_melt_kgm2s"], torch.zeros(n_o, dtype=torch.float64), atol=1.0e-10)
    assert float(out["fw_melt_kgm2s"].sum().item()) > 0.0


def test_theme_e2_pico_flag_off_bit_exact() -> None:
    """enable_pico=False produces bit-exact output matching a baseline SIA step."""
    mesh = build_scvt_mesh(glevel=0, n_lloyd_iter=2, use_earth2014=False, device=torch.device("cpu"))
    ice_a = init_icesheet_state(mesh)
    ice_b = init_icesheet_state(mesh)
    ice_a.h_ice.fill_(100.0)
    ice_b.h_ice.fill_(100.0)
    smb = torch.full((mesh.n_cells,), 1.0e-6, dtype=torch.float32)

    out_a = step_sia_icesheet_scvt(ice_a, mesh, smb_override_kgm2_s=smb, enable_pico=False)
    out_b = step_sia_icesheet_scvt(ice_b, mesh, smb_override_kgm2_s=smb)
    assert torch.equal(ice_a.h_ice, ice_b.h_ice)
    assert out_a.get("pico_melt_m_yr") is None or float(out_a["pico_melt_m_yr"].abs().max().item()) == 0.0


@pytest.mark.parametrize("dtype,tol", [(torch.float64, 1.0e-12), (torch.float32, 1.0e-6)])
def test_theme_e3_mam4_column_mass_conservation(dtype: torch.dtype, tol: float) -> None:
    """MAM4 column microphysics conserves species mass (column + dry + wet deposition)."""
    nz, nc = 8, 2
    st = init_natural_aerosol_state(nz, nc, torch.device("cpu"), dtype=dtype, enable_mam4_aerosols=True)
    assert st.mam4_q_spec is not None and st.mam4_h2so4_gas is not None
    st.mam4_q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_BC] = 1.0e-9
    st.mam4_q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_POA] = 2.0e-9
    st.mam4_q_spec[MAM4_MODE_ACCUM, MAM4_IDX_SO4] = 3.0e-9
    st.mam4_q_spec[MAM4_MODE_ACCUM, MAM4_IDX_DUST] = 4.0e-9
    st.mam4_q_spec[MAM4_MODE_ACCUM, MAM4_IDX_SS] = 5.0e-9
    st.mam4_h2so4_gas.fill_(5.0e-10)
    st.mam4_num.fill_(1.0e8)

    rho_d = torch.full((nz, nc), 1.0, dtype=dtype)
    dz_c = torch.full((nz, nc), 500.0, dtype=dtype)
    m_k = rho_d * dz_c
    dt = 1800.0

    m0_so4 = ((st.mam4_q_spec[:, MAM4_IDX_SO4].sum(dim=0) + st.mam4_h2so4_gas) * m_k).sum(dim=0)
    m0_bc = (st.mam4_q_spec[:, MAM4_IDX_BC].sum(dim=0) * m_k).sum(dim=0)
    m0_dust = (st.mam4_q_spec[:, MAM4_IDX_DUST].sum(dim=0) * m_k).sum(dim=0)

    out = step_mam4_microphysics_column(
        st,
        rho_d=rho_d,
        dz_c=dz_c,
        temp_k=torch.full((nz, nc), 260.0, dtype=dtype),
        pres_pa=torch.full((nz, nc), 70000.0, dtype=dtype),
        q_v=torch.full((nz, nc), 0.003, dtype=dtype),
        rh=torch.full((nz, nc), 0.70, dtype=dtype),
        precip_rate_kgm2s=torch.tensor([0.0, 2.0e-4], dtype=dtype),
        u10_sfc=torch.zeros(nc, dtype=dtype),
        f_ocean=torch.zeros(nc, dtype=dtype),
        f_ice=torch.zeros(nc, dtype=dtype),
        dt=dt,
        enable_settling=True,
        enable_wet_scavenging=True,
        close_mass_strict=True,
    )

    m1_so4 = ((st.mam4_q_spec[:, MAM4_IDX_SO4].sum(dim=0) + st.mam4_h2so4_gas) * m_k).sum(dim=0) + out["dep_so4_kgm2s"] * dt
    m1_bc = (st.mam4_q_spec[:, MAM4_IDX_BC].sum(dim=0) * m_k).sum(dim=0) + out["dep_bc_kgm2s"] * dt
    m1_dust = (st.mam4_q_spec[:, MAM4_IDX_DUST].sum(dim=0) * m_k).sum(dim=0) + out["dep_dust_kgm2s"] * dt

    assert float(((m1_so4 - m0_so4).abs() / m0_so4).max().item()) < tol
    assert float(((m1_bc - m0_bc).abs() / m0_bc).max().item()) < tol
    assert float(((m1_dust - m0_dust).abs() / m0_dust).max().item()) < tol


def test_theme_e3_mam4_coating_aging_scavenging_selectivity_and_inp() -> None:
    """8-monolayer coating accelerates Mode-3->Mode-0 aging, wet scavenging favors Mode 0 over Mode 3, and aged dust INP drops."""
    nz, nc = 4, 2
    st = init_natural_aerosol_state(nz, nc, torch.device("cpu"), dtype=torch.float64, enable_mam4_aerosols=True)
    st.mam4_num.fill_(1.0e8)
    st.mam4_q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_BC] = 1.0e-9
    # Cell 0: uncoated Mode 3; Cell 1: heavily sulfate-coated Mode 3 (>= 8 monolayers)
    st.mam4_q_spec[MAM4_MODE_PRIMARY_C, MAM4_IDX_SO4, :, 1] = 2.0e-8

    step_mam4_microphysics_column(
        st,
        rho_d=torch.ones((nz, nc), dtype=torch.float64),
        dz_c=torch.full((nz, nc), 500.0, dtype=torch.float64),
        temp_k=torch.full((nz, nc), 285.0, dtype=torch.float64),
        pres_pa=torch.full((nz, nc), 95000.0, dtype=torch.float64),
        q_v=torch.full((nz, nc), 0.008, dtype=torch.float64),
        rh=torch.full((nz, nc), 0.65, dtype=torch.float64),
        precip_rate_kgm2s=torch.zeros(nc, dtype=torch.float64),
        u10_sfc=torch.zeros(nc, dtype=torch.float64),
        f_ocean=torch.zeros(nc, dtype=torch.float64),
        f_ice=torch.zeros(nc, dtype=torch.float64),
        dt=3600.0 * 6.0,
        enable_settling=False,
        enable_wet_scavenging=False,
    )
    assert float(st.mam4_q_spec[MAM4_MODE_ACCUM, MAM4_IDX_BC, 0, 1].item()) > float(
        st.mam4_q_spec[MAM4_MODE_ACCUM, MAM4_IDX_BC, 0, 0].item()
    )
    # Wet scavenging coefficient selectivity: Mode 0 >> Mode 3
    assert MAM4_ALPHA_WET[MAM4_MODE_ACCUM] > 4.0 * MAM4_ALPHA_WET[MAM4_MODE_PRIMARY_C]

    # Sulfate-aged dust INP helper
    qd = torch.tensor([1.0e-9, 1.0e-9, 0.0], dtype=torch.float64)
    qs = torch.tensor([0.0, 2.0e-9, 0.0], dtype=torch.float64)
    fac_warm = compute_sulfate_aged_dust_inp_factor(qd, qs, torch.full((3,), 258.0, dtype=torch.float64))
    fac_cold = compute_sulfate_aged_dust_inp_factor(qd, qs, torch.full((3,), 235.0, dtype=torch.float64))
    assert math.isclose(float(fac_warm[0].item()), 1.0)
    assert math.isclose(float(fac_warm[2].item()), 1.0)
    assert float(fac_warm[1].item()) < 0.70
    assert math.isclose(float(fac_cold[1].item()), 1.0)


def test_theme_e3_flag_off_bit_exact() -> None:
    """enable_mam4_aerosols=False leaves modal arrays unallocated and matches bulk aerosol step identically."""
    nz, nc = 6, 3
    a = init_natural_aerosol_state(nz, nc, torch.device("cpu"), dtype=torch.float32, enable_mam4_aerosols=False)
    b = init_natural_aerosol_state(nz, nc, torch.device("cpu"), dtype=torch.float32)
    assert a.mam4_q_spec is None and a.mam4_num is None

    kwargs = dict(
        rho_d=torch.ones((nz, nc)),
        dz_c=torch.full((nz, nc), 500.0),
        surf_type=torch.zeros(nc, dtype=torch.int64),
        sst_k=torch.full((nc,), 290.0),
        u10_ms=torch.full((nc,), 8.0),
        f_seaice=torch.zeros(nc),
        precip_rate=torch.full((nc,), 1.0e-5),
        dt=600.0,
        enable_mam4_aerosols=False,
    )
    step_natural_aerosols_column(a, **kwargs)
    step_natural_aerosols_column(b, **kwargs)
    assert torch.equal(a.q_ss, b.q_ss)
    assert torch.equal(a.q_so4, b.q_so4)
    assert torch.equal(a.ccn_aero_m3, b.ccn_aero_m3)
