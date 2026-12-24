#!/usr/bin/env python3
"""222Rn / 210Pb tracers and the aerosol, dust and 210Pb budget accumulators."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import torch

from aoba.aerosols import (
    BUDGET_FIELDS,
    PB210_LAMBDA_S,
    RN222_EMIS_LAND,
    RN222_EMIS_LOW,
    RN222_LAMBDA_S,
    init_aerosol_budget,
    init_natural_aerosol_state,
    init_radionuclide_tracers,
    read_budget_means,
    step_natural_aerosols_column,
)
from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model
from aoba.dust import dust_two_mode_budget, step_dust_two_mode_column
from aoba.surface import SURF_ICESHEET, SURF_LAND, SURF_OCEAN

_SP = ("ss", "so4", "bc", "oc")
_DEVS = (
    [torch.device("cpu")]
    + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    + ([torch.device("mps")] if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() else [])
)


def _column(nz: int = 40, nc: int = 6, dev: torch.device = torch.device("cpu")):
    dz = torch.full((nz, nc), 300.0, device=dev)
    z_c = torch.cumsum(dz, dim=0) - 0.5 * dz
    rho = 1.2 * torch.exp(-z_c / 8500.0)
    return dz, z_c, rho


def _ix(name: str) -> int:
    return BUDGET_FIELDS.index(name)


def _run_aerosols(dev: torch.device, n_steps: int = 24, dt: float = 900.0):
    """Six columns: ocean/land, with and without rain; returns state, start and end burdens, mean budget fluxes."""
    nz, nc = 40, 6
    dz, _, rho = _column(nz, nc, dev)
    st = torch.tensor([SURF_OCEAN, SURF_OCEAN, SURF_LAND, SURF_LAND, SURF_LAND, SURF_OCEAN], device=dev)
    pr = torch.tensor([0.0, 3.0e-4, 0.0, 2.0e-4, 1.0e-3, 5.0e-5], device=dev)  # [kg m-2 s-1]
    one = torch.ones(nc, device=dev)
    aero = init_natural_aerosol_state(nz, nc, dev)
    init_aerosol_budget(aero)
    gen = torch.Generator().manual_seed(3)
    for name in ("q_ss", "q_so4", "q_bc", "q_oc"):
        setattr(aero, name, (1.0e-9 * torch.rand((nz, nc), generator=gen)).to(dev))
    m = rho * dz
    b0 = torch.stack([(m * getattr(aero, f"q_{s}")).sum(0) for s in ("ss", "so4", "bc", "oc")])
    for _ in range(n_steps):
        step_natural_aerosols_column(
            aero, rho, dz, st, 295.0 * one, 9.0 * one, torch.zeros(nc, device=dev), pr, dt=dt,
            fire_bc_kg_m2s=2.0e-11 * one, fire_oc_kg_m2s=1.0e-10 * one, u_star_cell=0.4 * one,
            anthro_so4_kg_m2s=3.0e-11 * one, rh_3d=torch.full((nz, nc), 0.7, device=dev),
        )
    b1 = torch.stack([(m * getattr(aero, f"q_{s}")).sum(0) for s in ("ss", "so4", "bc", "oc")])
    assert abs(float(aero.budget_acc_s) - n_steps * dt) < 1.0
    return aero, b0, b1, read_budget_means(aero), n_steps * dt, pr


def test_aerosol_budget_closes_and_splits_dry_and_wet() -> None:
    """Burden change equals emission minus dry and wet deposition; no rain means no wet removal."""
    out = {}
    for dev in _DEVS:
        aero, b0, b1, mean, t_tot, pr = _run_aerosols(dev)
        for i, sp in enumerate(("ss", "so4", "bc", "oc")):
            e, d, w = mean[f"emis_{sp}"], mean[f"drydep_{sp}"], mean[f"wetdep_{sp}"]
            resid = (b1[i] - b0[i]) - t_tot * (e - d - w)
            scale = b0[i] + t_tot * (e + d + w)
            assert float((resid.abs() / scale).max()) < 2.0e-3, (dev, sp, resid, scale)
            dry_cols = pr == 0.0
            assert float(w[dry_cols].max()) <= 1.0e-4 * float(d[dry_cols].max()), (dev, sp, w, d)  # float32 round-off
            assert float(w[4]) > float(w[3]) > 0.0, (dev, sp, w)  # Heavier rain washes out more
        assert torch.isfinite(aero.budget_acc).all() and float(aero.budget_acc_s) == 0.0  # Reset by the read
        out[dev.type] = mean
    if "cuda" in out:
        for k, v in out["cpu"].items():
            if k.endswith("_dust") or k.endswith("rn222") or k.endswith("pb210"):
                continue
            ref = float(v.abs().max())
            if ref > 0.0:
                assert float((v - out["cuda"][k].cpu()).abs().max()) < 2.0e-3 * ref, k


def test_dust_budget_closes() -> None:
    for dev in _DEVS:
        nz, nc = 40, 3
        dz, z_c, rho = _column(nz, nc, dev)
        m = rho * dz
        qf = torch.zeros((nz, nc), device=dev)
        qc = torch.zeros((nz, nc), device=dev)
        pr = torch.tensor([0.0, 2.0e-4, 1.0e-3], device=dev)
        emit = torch.full((nc,), 2.0e-9, device=dev)
        acc = torch.zeros((3, nc), device=dev)
        dt = 900.0
        for _ in range(48):
            qf1, qc1, _ = step_dust_two_mode_column(qf, qc, rho, dz, z_c, emit, pr, torch.full((nc,), 0.5, device=dev), dt)
            acc += dt * dust_two_mode_budget(qf, qc, qf1, qc1, rho, dz, emit, pr, dt)
            qf, qc = qf1, qc1
        burden = (m * (qf + qc)).sum(0)
        resid = burden - (acc[0] - acc[1] - acc[2])
        assert float((resid.abs() / acc[0]).max()) < 2.0e-3, (dev, resid, acc)
        assert float(acc[2, 0]) < 1.0e-4 * float(acc[1, 0])  # No rain, no wet deposition (float32 round-off)
        assert float(acc[2, 2]) > float(acc[2, 1]) > 0.0


def _rn_aero(dev: torch.device, lat_deg: list[float]):
    nz, nc = 40, len(lat_deg)
    aero = init_natural_aerosol_state(nz, nc, dev)
    init_aerosol_budget(aero)
    init_radionuclide_tracers(aero, torch.deg2rad(torch.tensor(lat_deg, device=dev)))
    return aero


def test_radon_source_follows_jacob_1997() -> None:
    lat = [10.0, 10.0, 65.0, 75.0, 10.0, 10.0, -80.0]
    st = torch.tensor([SURF_LAND, SURF_LAND, SURF_LAND, SURF_LAND, SURF_OCEAN, SURF_OCEAN, SURF_ICESHEET])
    t_air = torch.tensor([290.0, 260.0, 280.0, 280.0, 290.0, 290.0, 240.0])
    f_ice = torch.tensor([0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0])
    aero = _rn_aero(torch.device("cpu"), lat)
    dz, _, rho = _column(40, len(lat))
    from aoba.aerosols import step_radionuclides_column

    emis, _, _ = step_radionuclides_column(
        aero, rho, dz, st, f_ice, t_air, torch.zeros(len(lat)), torch.full((len(lat),), 0.3), 600.0
    )
    want = [RN222_EMIS_LAND, RN222_EMIS_LAND / 3.0, RN222_EMIS_LOW, 0.0, RN222_EMIS_LOW, 0.5 * RN222_EMIS_LOW, 0.0]
    assert torch.allclose(emis, torch.tensor(want), rtol=1.0e-6), emis


def test_radon_and_lead_conserve_atoms() -> None:
    """Without advection, 222Rn + 210Pb atoms = emitted - deposited; 222Rn approaches E / lambda."""
    for dev in _DEVS:
        nc = 3
        aero = _rn_aero(dev, [20.0] * nc)
        dz, _, rho = _column(40, nc, dev)
        m = rho * dz
        st = torch.full((nc,), SURF_LAND, device=dev)
        one = torch.ones(nc, device=dev)
        pr = torch.tensor([0.0, 1.0e-5, 1.0e-4], device=dev)
        dt, n = 3600.0, 24 * 30
        for _ in range(n):
            step_natural_aerosols_column(
                aero, rho, dz, st, 295.0 * one, 5.0 * one, 0.0 * one, pr, dt=dt, u_star_cell=0.4 * one,
                temp_3d=torch.full((40, nc), 290.0, device=dev), enable_natural_sources=False,
            )
        acc = aero.budget_acc
        emitted, dep = acc[_ix("emis_rn222")], acc[_ix("drydep_pb210")] + acc[_ix("wetdep_pb210")]
        rn, pb = (m * aero.q_rn222).sum(0), (m * aero.q_pb210).sum(0)
        # 222Rn that decayed is 210Pb; 210Pb decay over a month is 6e-5 of it
        resid = (rn + pb) - (emitted - dep)
        assert float((resid.abs() / emitted).max()) < 2.0e-3, (dev, resid / emitted)
        e_rn = RN222_EMIS_LAND / RN222_LAMBDA_S * (1.0 - math.exp(-RN222_LAMBDA_S * n * dt))
        assert float(((rn - e_rn).abs() / e_rn).max()) < 5.0e-3, (dev, rn, e_rn)
        assert float(pb[2]) < float(pb[1]) < float(pb[0])  # Rain removes 210Pb
        assert PB210_LAMBDA_S < 1.0e-9


def test_coupled_radionuclides_are_advected_and_conserved() -> None:
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = AOBAConfig(
        glevel=3, nz=18, z_top=48000.0, z_sponge_base=36000.0, dt_host=720.0, crm_nx=1, crm_ny=1,
        enable_natural_aerosols=True, enable_radionuclide_tracers=True, enable_aerosol_budget=True,
    )
    model = init_aoba_model(cfg, device=dev)
    for _ in range(6):
        step_aoba_model(model)
    ae = model.aerosols
    assert ae is not None and ae.q_rn222 is not None and ae.q_pb210 is not None
    assert torch.isfinite(ae.q_rn222).all() and torch.isfinite(ae.q_pb210).all()
    area = model.mesh.area_cell
    m = model.atmos.rho_d * model.atmos.dz_c
    inv = float(((m * (ae.q_rn222 + ae.q_pb210)).sum(0) * area).sum())
    acc = ae.budget_acc
    emitted = float((acc[_ix("emis_rn222")] * area).sum())
    dep = float(((acc[_ix("drydep_pb210")] + acc[_ix("wetdep_pb210")]) * area).sum())
    assert emitted > 0.0
    assert abs(inv - (emitted - dep)) < 0.02 * emitted, (inv, emitted, dep)
    land = model.sfc.surf_type == SURF_LAND
    assert float(ae.q_rn222[0][land].mean()) > 20.0 * float(ae.q_rn222[0][~land].mean())
    assert float(ae.q_rn222[3:].max()) > 0.0  # Mixed and advected above the surface layers


def _closure_flux(dz: torch.Tensor, z_c: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """Synthetic closure fluxes: a plume to ~9 km and layer cloud from 0.9 to 6 km; the first column is dry."""
    from aoba.water_isotopes import WATER_FLUX_PLANES

    nz, nc = dz.shape
    z_top = torch.cumsum(dz, dim=0)
    wf = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dz.device)
    wf[1] = 4.0 * torch.clamp(1.0 - z_top / 9000.0, min=0.0) * torch.clamp(z_top / 600.0, max=1.0)
    wf[1, -1] = 0.0
    wf[2] = torch.where(z_top > 600.0, 0.9, 0.3)
    wf[3] = torch.where(z_top > 2000.0, 1.0e-3, 0.0)
    wf[4] = torch.where(z_top > 3000.0, 0.4e-3, 0.0)
    wf[7] = torch.where((z_c > 900.0) & (z_c < 6000.0), 2.0e-6, 0.0)
    wf[8] = wf[7] * rho * dz
    wf[8, 1:] += wf[1, :-1] * wf[4, :-1]
    wf[9] = torch.where(z_top < 2000.0, 2.0e-7, 0.0)
    wf[10] = 295.0 - 6.5e-3 * z_c
    wf[1, :, 0] = wf[7, :, 0] = wf[8, :, 0] = 0.0
    return wf


def test_budget_closes_with_the_closure_fluxes() -> None:
    """With the plume and rainout options, burdens change by emission minus deposition, 222Rn and 210Pb included."""
    nz, nc, dt, n = 40, 4, 720.0, 30
    out = {}
    for dev in _DEVS:
        dz, z_c, rho = _column(nz, nc, dev)
        m, one = rho * dz, torch.ones(nc, device=dev)
        wf = _closure_flux(dz, z_c, rho)
        aero = _rn_aero(dev, [20.0] * nc)
        for sp in _SP:
            setattr(aero, f"q_{sp}", torch.full((nz, nc), 1.0e-9, device=dev))
        b0 = {sp: (m * getattr(aero, f"q_{sp}")).sum(0) for sp in _SP}
        for _ in range(n):
            step_natural_aerosols_column(
                aero, rho, dz, torch.full((nc,), SURF_LAND, device=dev), 295.0 * one, 5.0 * one, 0.0 * one, 1.0e-3 * one,
                dt=dt, u_star_cell=0.4 * one, anthro_so4_kg_m2s=3.0e-11 * one, anthro_bc_kg_m2s=3.0e-12 * one,
                temp_3d=torch.full((nz, nc), 290.0, device=dev), water_flux=wf, rainout_flux=wf,
            )
        acc = aero.budget_acc
        for sp in _SP:
            e, d, w = (acc[_ix(f"{k}_{sp}")] for k in ("emis", "drydep", "wetdep"))
            b1 = (m * getattr(aero, f"q_{sp}")).sum(0)
            assert float((((b1 - b0[sp]) - (e - d - w)).abs() / (b0[sp] + e)).max()) < 2.0e-3, (dev, sp)
            assert float(w[0]) < 1.0e-3 * float(w[1]) and float(w[1]) > 0.0, (dev, sp, w)  # No closure rain, no removal
        inv = (m * (aero.q_rn222 + aero.q_pb210)).sum(0)
        emitted, dep = acc[_ix("emis_rn222")], acc[_ix("drydep_pb210")] + acc[_ix("wetdep_pb210")]
        assert float(((inv + dep - emitted).abs() / emitted).max()) < 2.0e-3
        assert float(acc[_ix("wetdep_pb210")][1]) > 0.0
        aloft = z_c[:, 0] > 3000.0
        rn_aloft = (m * aero.q_rn222)[aloft].sum(0)
        assert float(rn_aloft[1]) > 10.0 * float(rn_aloft[0])  # The plume lifts 222Rn
        out[dev.type] = acc.cpu()
    if "cuda" in out:
        ref = out["cpu"].abs().amax(dim=1).clamp(min=1.0e-30)
        rel = (out["cuda"] - out["cpu"]).abs().amax(dim=1) / ref
        assert float(rel.max()) < 2.0e-3, dict(zip(BUDGET_FIELDS, rel.tolist()))


def test_options_do_not_change_the_aerosols() -> None:
    """The diagnostics are passive: the four species evolve the same with and without them."""
    nz, nc = 40, 3
    for dev in _DEVS:
        dz, _, rho = _column(nz, nc, dev)
        one = torch.ones(nc, device=dev)
        res = []
        for on in (False, True):
            aero = _rn_aero(dev, [20.0] * nc) if on else init_natural_aerosol_state(nz, nc, dev)
            for _ in range(5):
                step_natural_aerosols_column(
                    aero, rho, dz, torch.full((nc,), SURF_OCEAN, device=dev), 295.0 * one, 9.0 * one, 0.0 * one, 1.0e-4 * one,
                    dt=720.0, u_star_cell=0.4 * one,
                )
            assert (aero.budget_acc is not None) == on
            res.append(torch.stack([getattr(aero, f"q_{sp}") for sp in _SP]))
        assert torch.equal(res[0], res[1]), dev


def test_restart_follows_the_active_config(tmp_path) -> None:
    """222Rn/210Pb come back when enabled, start from zero without them in the file, and are dropped when disabled."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("run_aoba_rn", Path(__file__).resolve().parents[1] / "scripts" / "run_aoba.py")
    run_aoba = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_aoba)
    dev = _DEVS[-1]

    def build(on: bool):
        return init_aoba_model(AOBAConfig(
            glevel=2, nz=18, z_top=48000.0, z_sponge_base=36000.0, dt_host=720.0, crm_nx=1, crm_ny=1,
            enable_natural_aerosols=True, enable_radionuclide_tracers=on, enable_aerosol_budget=on,
        ), device=dev)

    paths = {}
    for on in (False, True):
        model = build(on)
        if on:
            model.aerosols.q_rn222.fill_(3.0)
            model.aerosols.budget_acc.fill_(1.0)
        paths[on] = tmp_path / f"restart_{on}.pt"
        run_aoba._save_restart_atomic(model, paths[on])
    for on_file in (False, True):
        for on in (False, True):
            model = build(on)
            run_aoba._load_restart_into_model(model, paths[on_file], dev)
            ae = model.aerosols
            assert (ae.q_rn222 is not None) == (ae.budget_acc is not None) == on
            if on:
                assert float(ae.q_rn222.max()) == (3.0 if on_file else 0.0)
                assert float(ae.budget_acc.abs().max()) == 0.0
            step_aoba_model(model)
