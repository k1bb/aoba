"""Unit tests for Stage 2 CMIP7 boundary, forcing, prescribed SST, and daily diagnostic extensions."""

from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest
import torch

from aoba import build_configs_from_dict, init_aoba_model
from aoba.anthro_aerosols import (
    _regular_grid_cell_area_m2,
    eval_anthro_aerosol_fluxes,
    init_anthro_aerosol_inventory,
)
from aoba.cmip7_diag import CMIP7DailyAccumulator, CMIP7_META
from aoba.cmip7_scenarios import (
    CMIP6_FUTURE_KEYS,
    CMIP7_FUTURE_KEYS,
    merge_historical_and_future_rows,
    normalize_forcing_scenario,
    sync_cmip_scenario_dict,
)
from aoba.co2_forcing import resolve_co2_series
from aoba.ghg_forcing import init_wmghg_series
from aoba.lulcc_forcing import eval_lulcc_fields, init_lulcc_inventory
from aoba.ocean_prescribed import (
    _enhance_midmonth_control_points,
    _resolve_aoba_data_dir,
    init_prescribed_ocean_state,
)
from aoba.params import compose_mode_and_experiment
from aoba.scvt_mesh import build_scvt_mesh


def test_cmip7_scenario_normalization_and_constant_years() -> None:
    n_1850 = normalize_forcing_scenario("constant_1850")
    assert n_1850.key == "constant_1850"
    assert n_1850.fixed_year == 1850.0

    n_2014 = normalize_forcing_scenario("const_2014")
    assert n_2014.key == "constant_2014"
    assert n_2014.fixed_year == 2014.0

    n_esm_h = normalize_forcing_scenario("esm-historical")
    assert n_esm_h.key == "historical"
    assert n_esm_h.is_emissions_driven is True

    d_sync = sync_cmip_scenario_dict({"forcing": {"cmip_scenario": "esm-historical"}})
    assert d_sync["forcing"]["co2_mode"] == "prognostic"
    assert d_sync["forcing"]["co2_emissions_csv_path"] == "bundled:esm_hist"

    with pytest.raises(ValueError, match="out of supported range"):
        normalize_forcing_scenario("constant_1700")

    n_vl = normalize_forcing_scenario("vl")
    with pytest.raises(ValueError, match="Missing future forcing rows"):
        merge_historical_and_future_rows({1850.0: 1.0, 2024.0: 2.0}, {}, n_vl)


def test_all_cmip6_and_cmip7_scenarios_load_and_constant_2014_pins_year() -> None:
    from aoba.surface import SURF_LAND

    mesh = build_scvt_mesh(1, use_earth2014=False, device=torch.device("cpu"))
    mesh.surf_type[::2] = SURF_LAND
    all_fut = sorted(CMIP6_FUTURE_KEYS | CMIP7_FUTURE_KEYS)
    for sc in all_fut:
        w = init_wmghg_series(mode="scenario", scenario=sc)
        ch4_2050, _, _, _ = w.evaluate(2050.0)
        assert ch4_2050 > 0.5
        a_inv = init_anthro_aerosol_inventory(mesh, scenario=sc)
        s4, bc, oc = eval_anthro_aerosol_fluxes(a_inv, 2050.0, torch.device("cpu"))
        assert float(s4.sum()) > 0.0 and float(bc.sum()) > 0.0 and float(oc.sum()) > 0.0
        l_inv = init_lulcc_inventory(mesh, scenario=sc)
        fc, fp, fi, nf = eval_lulcc_fields(l_inv, 2050.0, torch.device("cpu"))
        assert float(fc.sum()) > 0.0 and float(fp.sum()) >= 0.0 and float(nf.sum()) >= 0.0

    # Verify constant_2014 evaluates identically at 1850 and 2050
    c_s = resolve_co2_series(co2_mode="scenario", co2_scenario="constant_2014")
    assert c_s.evaluate(1850.0) == pytest.approx(c_s.evaluate(2050.0))
    assert 390.0 < c_s.evaluate(2050.0) < 405.0

    w_14 = init_wmghg_series(mode="scenario", scenario="constant_2014")
    assert w_14.evaluate(1850.0) == pytest.approx(w_14.evaluate(2050.0))

    a_14 = init_anthro_aerosol_inventory(mesh, scenario="constant_2014")
    s4_a, _, _ = eval_anthro_aerosol_fluxes(a_14, 1850.0, torch.device("cpu"))
    s4_b, _, _ = eval_anthro_aerosol_fluxes(a_14, 2050.0, torch.device("cpu"))
    assert torch.allclose(s4_a, s4_b)

    l_14 = init_lulcc_inventory(mesh, scenario="constant_2014")
    fc_a, _, _, _ = eval_lulcc_fields(l_14, 1850.0, torch.device("cpu"))
    fc_b, _, _, _ = eval_lulcc_fields(l_14, 2050.0, torch.device("cpu"))
    assert torch.allclose(fc_a, fc_b)


def test_anthro_aerosol_gridded_npz_voronoi_conservation(tmp_path: Path) -> None:
    mesh = build_scvt_mesh(2, use_earth2014=False, device=torch.device("cpu"))
    lat = np.linspace(-89.0, 89.0, 90)
    lon = np.linspace(0.5, 359.5, 180)
    carea = _regular_grid_cell_area_m2(lat, lon)
    # Place localized industrial + shipping plumes
    la2, lo2 = np.meshgrid(lat, lon, indexing="ij")
    so4 = 1.0e-10 * np.exp(-0.5 * ((la2 - 35.0) / 8.0) ** 2 - 0.5 * ((lo2 - 115.0) / 10.0) ** 2)
    so4 += 5.0e-11 * np.exp(-0.5 * ((la2 - 42.0) / 8.0) ** 2 - 0.5 * ((lo2 - 320.0) / 15.0) ** 2)
    so4_3 = np.stack([so4, 0.5 * so4], axis=0).astype(np.float32)
    npz_p = tmp_path / "ceds_test.npz"
    np.savez_compressed(
        npz_p,
        years=np.array([1850.0, 2014.0]),
        lat_deg=lat,
        lon_deg=lon,
        carea=carea,
        so4=so4_3,
        bc=0.1 * so4_3,
        oc=0.2 * so4_3,
    )
    inv = init_anthro_aerosol_inventory(mesh, scenario="historical", custom_path=str(npz_p))
    s4_c, bc_c, oc_c = eval_anthro_aerosol_fluxes(inv, 1850.0, torch.device("cpu"))
    # eval_anthro_aerosol_fluxes evaluates at monthly bin midpoint (1850 + 0.5/12)
    w_mid = (0.5 / 12.0) / (2014.0 - 1850.0)
    src_tot = float(((1.0 - 0.5 * w_mid) * so4_3[0].astype(np.float64) * carea).sum())
    dst_tot = float((s4_c.double() * mesh.area_cell.double()).sum().item())
    assert dst_tot == pytest.approx(src_tot, rel=1.0e-5)
    assert float((bc_c.double() * mesh.area_cell.double()).sum().item()) == pytest.approx(0.1 * src_tot, rel=1.0e-5)
    assert float((oc_c.double() * mesh.area_cell.double()).sum().item()) == pytest.approx(0.2 * src_tot, rel=1.0e-5)


def test_prescribed_sst_midmonth_enhancement_and_tokens() -> None:
    # Pure seasonal sinusoid monthly means should be preserved/amplified slightly, never damped
    t = np.arange(12, dtype=np.float64)
    base = 288.0 + 10.0 * np.sin(2.0 * np.pi * t / 12.0)
    arr = base[:, None].astype(np.float32)
    enh = _enhance_midmonth_control_points(arr, vmin=271.35, vmax=315.0, periodic=True)
    # Peak must strictly increase under [-1/24, 26/24, -1/24]
    assert float(enh[:, 0].max()) > float(arr[:, 0].max())
    # Linear midpoint mean recovers exact annual mean
    assert float(enh.mean()) == pytest.approx(float(arr.mean()), abs=1.0e-4)

    mesh = build_scvt_mesh(1, use_earth2014=False, device=torch.device("cpu"))
    st_amip = init_prescribed_ocean_state(mesh, amip_sst_path="auto_amip", start_year=2000)
    st_pi = init_prescribed_ocean_state(mesh, amip_sst_path="auto_piclim_1850")
    assert st_amip.source_desc
    assert st_pi.source_desc


def test_cmip7_daily_accumulator_and_new_experiment_tomls() -> None:
    for k in ("rsutcs", "rlutcs", "rsdscs", "rldscs", "sfcWindmax", "ua850", "ua200", "zg500"):
        assert k in CMIP7_META

    for exp in (
        "cmip7_amip",
        "cmip7_esm_hist",
        "cmip7_piclim_control",
        "cmip7_piclim_4xco2",
        "cmip7_piclim_aer",
        "cmip7_piclim_ghg",
        "cmip7_piclim_anthro",
    ):
        raw = compose_mode_and_experiment("aoba_esm", exp)
        assert "forcing" in raw and raw["forcing"].get("cmip_experiment_id")

    raw_s = compose_mode_and_experiment("aoba_edu", "picontrol_1850")
    raw_s["grid"]["glevel"] = 1
    raw_s["grid"]["nz"] = 16
    raw_s["forcing"]["ocean_mode"] = "prescribed_sst"
    raw_s["forcing"]["enable_superparam"] = False
    raw_s["forcing"]["enable_crm_self_distill"] = False
    raw_s["forcing"]["enable_rad_self_distill"] = False
    raw_s["forcing"]["enable_ocean_bgc"] = False
    raw_s["forcing"]["rad_scheme"] = "four_band"
    cfg, _ = build_configs_from_dict(raw_s, apply_modules=False)
    model = init_aoba_model(cfg, device=torch.device("cpu"))

    acc = CMIP7DailyAccumulator()
    acc.update_step_extrema(model)
    acc.sample(model)
    acc.finalize_day(1.0)
    assert acc.has_records()
    # Restart round-trip
    st = acc.state_dict_cpu()
    acc2 = CMIP7DailyAccumulator()
    acc2.load_state_dict(st, torch.device("cpu"))
    ds = acc2.to_xarray(model)
    for var in ("tas", "tasmax", "tasmin", "sfcWind", "sfcWindmax", "ua850", "ua200", "zg500", "pr"):
        assert var in ds.data_vars
    assert np.all(ds["tasmax"].values >= ds["tasmin"].values)
    assert np.all(ds["sfcWindmax"].values >= ds["sfcWind"].values - 1e-5)


def test_resolve_aoba_data_dir_prefers_sst_archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    rrtmgp_only = tmp_path / "aoba_data_rrtmgp"
    rrtmgp_only.mkdir()
    fake_home = tmp_path / "home"
    sst_dir = fake_home / "aoba_data"
    (sst_dir / "hadisst1").mkdir(parents=True)
    monkeypatch.setenv("AOBA_DATA_DIR", str(rrtmgp_only))
    monkeypatch.setenv("HOME", str(fake_home))
    assert _resolve_aoba_data_dir() == sst_dir
    # When no candidate contains hadisst1/ersst, fall back to the first existing dir
    (sst_dir / "hadisst1").rmdir()
    assert _resolve_aoba_data_dir() == rrtmgp_only
