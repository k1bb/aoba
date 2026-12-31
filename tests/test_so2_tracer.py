#!/usr/bin/env python3
"""Optional SO2 tracer: sulfur budget, chemistry limits, dry deposition and the unchanged default."""

from __future__ import annotations

import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import pytest
import torch

from aoba import so2_chemistry as S
from aoba.aerosols import BUDGET_FIELDS, init_aerosol_budget, init_natural_aerosol_state, read_budget_means, step_natural_aerosols_column
from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.surface import SURF_ICESHEET, SURF_LAND, SURF_OCEAN
from aoba.water_isotopes import WATER_FLUX_PLANES

_DEVS = [torch.device("cpu")] + ([torch.device("cuda")] if torch.cuda.is_available() else [])
NZ, NC = 40, 6


def _column(dev: torch.device, cloud: bool = True):
    dz = torch.full((NZ, NC), 300.0, device=dev)
    z = torch.cumsum(dz, dim=0) - 0.5 * dz
    rho = 1.2 * torch.exp(-z / 8500.0)
    temp = torch.clamp(290.0 - 6.5e-3 * z, min=210.0)
    pres = rho * 287.05 * temp
    wf = torch.zeros((len(WATER_FLUX_PLANES), NZ, NC), device=dev)
    ix = {n: i for i, n in enumerate(WATER_FLUX_PLANES)}
    wf[ix["t_up"]], wf[ix["t_cond"]] = temp, temp
    if cloud:
        low = (z > 600.0) & (z < 2500.0)
        wf[ix["f_cld"]] = 0.4 * low
        wf[ix["q_cond"]] = 1.5e-4 * low
        wf[ix["q_out"]] = 1.0e-5 * low
        wf[ix["p_fall"]] = 1.0e-5 * low * rho * dz
        wf[ix["m_up"], :20, 3:] = 30.0
        wf[ix["w_keep"], 1:20, 3:] = 0.8
        wf[ix["dq_cond_u"], 5:20, 3:] = 1.0e-3
        wf[ix["dq_out_u"], 5:20, 3:] = 3.0e-4
    return dz, rho, temp, pres, wf


def _run(dev: torch.device, n: int = 48, dt: float = 720.0, mu0: float = 0.5, cloud: bool = True, emit: bool = True, so2: bool = True):
    dz, rho, temp, pres, wf = _column(dev, cloud)
    st = torch.tensor([SURF_OCEAN, SURF_LAND, SURF_ICESHEET] * 2, device=dev)
    one = torch.ones(NC, device=dev)
    aero = init_natural_aerosol_state(NZ, NC, dev)
    init_aerosol_budget(aero)
    if so2:
        S.init_so2_tracers(aero, pres)
        aero.q_so2 = 1.0e-9 * torch.exp(-torch.cumsum(dz, 0) / 3000.0)
    m = rho * dz
    s0 = (m * (aero.q_so4 / S.SO2_TO_SO4 + (aero.q_so2 if so2 else 0.0))).sum(0)
    for _ in range(n):
        step_natural_aerosols_column(
            aero, rho, dz, st, 295.0 * one, 8.0 * one, 0.0 * one, 2.0e-5 * one, dt=dt, u_star_cell=0.3 * one,
            rh_3d=torch.full((NZ, NC), 0.7, device=dev), anthro_so4_kg_m2s=3.0e-11 * one * float(emit),
            enable_natural_sources=emit, temp_3d=temp, pres_3d=pres, water_flux=wf, rainout_flux=wf,
            mu0=mu0 * one, lai=2.0 * one, f_snow=0.0 * one, o3_vmr=torch.full((NZ, NC), 4.0e-8, device=dev),
        )
    s1 = (m * (aero.q_so4 / S.SO2_TO_SO4 + (aero.q_so2 if so2 else 0.0))).sum(0)
    return aero, s0, s1, read_budget_means(aero), n * dt


@pytest.mark.parametrize("dev", _DEVS, ids=str)
def test_sulfur_is_conserved(dev: torch.device) -> None:
    aero, s0, s1, b, t = _run(dev)
    src = b["emis_so2"] + b["emis_so4"] / S.SO2_TO_SO4
    dep = b["drydep_so2"] + b["wetdep_so2"] + (b["drydep_so4"] + b["wetdep_so4"]) / S.SO2_TO_SO4
    want = s0 + t * (src - dep)
    assert float(((s1 - want).abs() / (s0 + t * src)).max()) < 1.0e-3
    for f in ("emis", "drydep", "wetdep", "oxgas", "oxaq"):
        assert float(b[f"{f}_so2"].min()) > 0.0, f
    assert float(aero.q_so2.min()) >= 0.0 and float(aero.q_h2o2.min()) >= 0.0


def test_emission_is_not_reduced_twice() -> None:
    _, _, _, b, _ = _run(torch.device("cpu"), n=2)
    land = 1
    full = 3.0e-11 / 0.65  # Sulfate equivalent of the whole anthropogenic flux
    got = b["emis_so2"][land] * S.SO2_TO_SO4 + b["emis_so4"][land]
    assert float(got) == pytest.approx(full, rel=1.0e-3)
    assert float(b["emis_so4"][land]) == pytest.approx(0.025 * full, rel=1.0e-3)


def test_no_oxidation_without_sun_or_cloud() -> None:
    _, _, _, b, _ = _run(torch.device("cpu"), n=4, mu0=0.0, cloud=False)
    assert float(b["oxgas_so2"].abs().max()) == 0.0 and float(b["oxaq_so2"].abs().max()) == 0.0
    _, _, _, b, _ = _run(torch.device("cpu"), n=4, mu0=0.0, cloud=True)
    assert float(b["oxgas_so2"].abs().max()) == 0.0 and float(b["oxaq_so2"].min()) > 0.0


def test_h2o2_limits_the_cloud_reaction(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without ozone and light, SO2 lost in cloud equals the H2O2 used, and stops when H2O2 is gone."""
    monkeypatch.setattr(S, "KR_O3_0", (0.0, 0.0)); monkeypatch.setattr(S, "KR_O3_1", (0.0, 0.0)); monkeypatch.setattr(S, "KR_O3_2", (0.0, 0.0))
    dev = torch.device("cpu")
    dz, rho, temp, pres, wf = _column(dev)
    wf[1:6] = 0.0
    aero = init_natural_aerosol_state(NZ, NC, dev, torch.float64)
    dz, rho, temp, pres, wf = (x.double() for x in (dz, rho, temp, pres, wf))
    S.init_so2_tracers(aero, pres)
    aero.q_so2 = torch.full_like(rho, 5.0e-8)
    h0, one = aero.q_h2o2.clone(), torch.ones(NC, dtype=torch.float64)
    st = torch.full((NC,), SURF_OCEAN)
    tot = torch.zeros(NC, dtype=torch.float64)
    for _ in range(200):
        r = S.step_so2_column(aero, rho, dz, temp, pres, 0.0 * one, st, 0.0 * one, 0.0 * one, 0.0 * one, 0.7 * one,
                              0.0 * one, 0.0 * one, 5.0 * one, 0.2 * one, 720.0, rainout_flux=wf)
        tot += r[4] * 720.0
    m = rho * dz
    used = (m * (h0 - aero.q_h2o2)).sum(0) / S.M_H2O2
    assert torch.allclose(tot / S.M_SO2, used, rtol=1.0e-6)
    cloudy = wf[11, :, 0] > 0
    assert float((aero.q_h2o2 / h0)[cloudy].max()) < 1.0e-2


def test_rates_match_the_literature() -> None:
    t = torch.tensor([298.0], dtype=torch.float64)
    n = 101325.0 / (1.380649e-23 * t) * 1.0e-6
    assert float(S.so2_oh_rate(t, n)) == pytest.approx(1.0e-12, rel=0.1)  # Sun et al. (2022), about 1e-12 at 1 atm
    # H2O2 oxidation depends little on pH, ozone oxidation strongly
    p, w, o3 = torch.tensor([9.0e4], dtype=torch.float64), torch.tensor([3.0e-4], dtype=torch.float64), torch.tensor([4.0e-8], dtype=torch.float64)
    old = S.CLOUD_PH
    try:
        S.CLOUD_PH = 4.0; o4, h4 = S.aqueous_so2_rates(t, p, w, o3)
        S.CLOUD_PH = 5.0; o5, h5 = S.aqueous_so2_rates(t, p, w, o3)
    finally:
        S.CLOUD_PH = old
    assert 0.5 < float(h5 / h4) < 2.0 and float(o5 / o4) > 30.0


def test_dry_deposition_by_surface() -> None:
    n = 5
    st = torch.tensor([SURF_OCEAN, SURF_LAND, SURF_LAND, SURF_LAND, SURF_ICESHEET])
    lai = torch.tensor([0.0, 0.0, 4.0, 4.0, 0.0])
    rain = torch.tensor([0.0, 0.0, 0.0, 1.0e-4, 0.0])
    t = torch.tensor([290.0, 290.0, 290.0, 290.0, 250.0])
    v = S.so2_dry_deposition_velocity(st, torch.zeros(n), torch.zeros(n), lai, t, torch.full((n,), 0.6), torch.full((n,), 0.5),
                                      rain, torch.full((n,), 6.0), torch.full((n,), 0.3), torch.full((n,), 30.0))
    ocean, desert, forest, wet, ice = v.tolist()
    assert all(1.0e-4 < x < 2.0e-2 for x in v.tolist())
    assert ocean > desert and wet > forest > desert and ocean > ice


@pytest.mark.skipif(len(_DEVS) < 2, reason="needs CUDA")
def test_cpu_and_cuda_agree() -> None:
    a, b = _run(torch.device("cpu"), n=12)[0], _run(torch.device("cuda"), n=12)[0]
    for k in ("q_so2", "q_h2o2", "q_so4"):
        x, y = getattr(a, k), getattr(b, k).cpu()
        assert float((x - y).abs().max() / x.abs().max()) < 2.0e-3, k


def test_default_has_no_so2_and_coupled_run_conserves_it() -> None:
    dev = _DEVS[-1]

    def make(on: bool):
        model = init_aoba_model(AOBAConfig(
            glevel=3, nz=18, z_top=48000.0, z_sponge_base=36000.0, dt_host=720.0, crm_nx=1, crm_ny=1,
            enable_natural_aerosols=True, enable_anthro_aerosols=True, enable_so2_tracer=on, enable_aerosol_budget=True,
        ), device=dev)
        for _ in range(6):
            step_aoba_model(model)
        return model

    assert AOBAConfig().enable_so2_tracer is False
    off, on = make(False).aerosols, make(True)
    assert off.q_so2 is None and off.q_h2o2 is None
    ae, area = on.aerosols, on.mesh.area_cell
    assert bool(torch.isfinite(ae.q_so2).all()) and float(ae.q_so2.min()) >= 0.0
    b = {k: float((ae.budget_acc[BUDGET_FIELDS.index(k)] * area).sum()) for k in BUDGET_FIELDS}
    m = on.atmos.rho_d * on.atmos.dz_c
    so2, so4 = (float(((m * q).sum(0) * area).sum()) for q in (ae.q_so2, ae.q_so4))
    lost = b["drydep_so2"] + b["wetdep_so2"] + b["oxgas_so2"] + b["oxaq_so2"]
    made = S.SO2_TO_SO4 * (b["oxgas_so2"] + b["oxaq_so2"]) + b["emis_so4"]
    assert b["emis_so2"] > 0.0 and b["oxgas_so2"] > 0.0
    assert abs(so2 - (b["emis_so2"] - lost)) < 0.02 * b["emis_so2"]
    assert abs(so4 - (made - b["drydep_so4"] - b["wetdep_so4"])) < 0.02 * made
