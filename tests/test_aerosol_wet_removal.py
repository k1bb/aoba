#!/usr/bin/env python3
"""Aerosol transport in the closure's convective plume, and separate in-cloud and below-cloud scavenging."""

from __future__ import annotations

import math
import sys
from pathlib import Path

_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
if _SRC_DIR not in sys.path:
    sys.path.insert(0, _SRC_DIR)

import pytest
import torch

from aoba.aerosols import (
    PLUME_R_SOLUBLE,
    RAINOUT_K_MIN_S,
    _aerosol_plume_transport_core,
    _aerosol_rainout_core,
    aerosol_plume_transport,
    aerosol_rainout,
    init_natural_aerosol_state,
    rainout_cloud_water,
    step_natural_aerosols_column,
)
from aoba.surface import SURF_LAND
from aoba.water_isotopes import WATER_FLUX_PLANES

_DEVS = (
    [torch.device("cpu")]
    + ([torch.device("cuda")] if torch.cuda.is_available() else [])
    + ([torch.device("mps")] if (not torch.cuda.is_available() and torch.backends.mps.is_available()) else [])
)
_SPECIES = ("q_ss", "q_so4", "q_bc", "q_oc")


def _column(nz: int, nc: int, dev: torch.device):
    dz = torch.full((nz, nc), 300.0, device=dev)
    z_c = torch.cumsum(dz, dim=0) - 0.5 * dz
    return dz, z_c, 1.2 * torch.exp(-z_c / 8500.0)


def _closure_flux(dz: torch.Tensor, rho: torch.Tensor, scale: float = 1.0) -> torch.Tensor:
    """Synthetic closure fluxes: a plume from the surface to ~9 km raining out above 3 km, rain evaporating below 2 km."""
    nz, nc = dz.shape
    z_top = torch.cumsum(dz, dim=0)
    wf = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dz.device)
    prof = torch.clamp(1.0 - z_top / 9000.0, min=0.0) * torch.clamp(z_top / 600.0, max=1.0)
    wf[1] = scale * 4.0 * prof * torch.linspace(0.2, 1.0, nc, device=dz.device)  # weak to strong convection [kg m^-2]
    wf[1, -1] = 0.0
    wf[2] = torch.where(z_top > 600.0, 0.9, 0.3)
    wf[3] = torch.where(z_top > 2000.0, 1.0e-3, 0.0)
    wf[4] = torch.where(z_top > 3000.0, 0.4e-3, 0.0)
    p_plume = (wf[1] * wf[4]).roll(1, dims=0)  # plume rain released in the layer above each face
    p_plume[0] = 0.0
    wf[8] = p_plume + torch.where(z_top > 3000.0, 2.0e-3, 0.0)
    wf[9] = torch.where(z_top < 2000.0, 1.0e-6, 0.0)
    return wf


def _add_layer_cloud(wf: torch.Tensor, z_c: torch.Tensor, dm: torch.Tensor) -> torch.Tensor:
    """Layer-cloud precipitation from 1.5 to 11 km through liquid, mixed-phase and ice cloud; none in the first column."""
    wf[7] = torch.where((z_c > 1500.0) & (z_c < 11000.0), 2.0e-6, 0.0)
    wf[8] = wf[7] * dm
    wf[7, :, 0] = wf[8, :, 0] = 0.0
    wf[10] = 295.0 - 6.5e-3 * z_c
    return wf


def test_plume_conserves_lifts_and_matches_on_gpu() -> None:
    nz, nc = 40, 6
    for dev in _DEVS:
        dz, z_c, rho = _column(nz, nc, dev)
        dm = rho * dz
        for scale in (1.0, 40.0):  # 40x needs several sub-steps
            wf = _closure_flux(dz, rho, scale)
            q = torch.zeros((3, nz, nc), device=dev)
            q[:, :3] = 1.0e-9  # tracer in the lowest 900 m
            r = torch.tensor([0.0, PLUME_R_SOLUBLE, 0.4], device=dev).unsqueeze(1).expand(3, nc)
            q_new, wet = aerosol_plume_transport(q, rho, dz, wf, r)
            assert torch.all(q_new >= 0.0)
            # Column mass closes; the insoluble gas is not scavenged
            assert torch.allclose((q_new * dm).sum(1) + wet, (q * dm).sum(1), rtol=2.0e-5, atol=1.0e-18)
            assert float(wet[0].abs().max()) == 0.0
            assert torch.all(wet[1] > wet[2]) and torch.all(wet[2] > 0.0)
            above = (q_new[0] * dm)[z_c[:, 0] > 3000.0].sum(0)
            assert torch.all(above > 0.0) and torch.all(above[1:] > above[:-1])  # More lofting in stronger convection
            q_ref, wet_ref = _aerosol_plume_transport_core(q, rho, dz, wf, r)
            assert torch.allclose(q_new, q_ref, rtol=1.0e-4, atol=1.0e-16)
            assert torch.allclose(wet, wet_ref, rtol=1.0e-4, atol=1.0e-16)
        no_evap = wf.clone()
        no_evap[9] = 0.0
        assert torch.all(aerosol_plume_transport(q, rho, dz, no_evap, r)[1][1:] > wet[1:])


def test_rainout_conserves_and_matches_on_gpu() -> None:
    """Column mass closes, CPU and GPU agree, dry columns keep their tracer, and evaporation returns part of it."""
    nz, nc, dt = 40, 6, 720.0
    for dev in _DEVS:
        dz, z_c, rho = _column(nz, nc, dev)
        dm = rho * dz
        wf = _add_layer_cloud(_closure_flux(dz, rho), z_c, dm)
        q = 1.0e-9 * torch.ones((3, nz, nc), device=dev)
        r = torch.stack([torch.full((3, nc), x, device=dev) for x in (0.85, 0.75, 0.10)], dim=0)
        r[:, 2] = 0.0  # third tracer: below-cloud only
        c = torch.tensor([[1.0e-3, 1.0e-1, 1.0e-3], [5.0e-3, 5.0e-3, 5.0e-3]], device=dev)
        q_new, wet = aerosol_rainout(q, rho, dz, wf, r, c, dt)
        assert torch.all(q_new >= 0.0)
        assert torch.allclose((q_new * dm).sum(1) + wet, (q * dm).sum(1), rtol=2.0e-5)
        assert float(wet[:, 0].abs().max()) == 0.0 and torch.allclose(q_new[:, :, 0], q[:, :, 0], rtol=1.0e-6)
        assert torch.all(wet[1, 1:] > wet[0, 1:]) and torch.all(wet[0, 1:] > wet[2, 1:]) and torch.all(wet[2, 1:] > 0.0)
        no_evap = wf.clone()
        no_evap[9] = 0.0
        assert torch.all(aerosol_rainout(q, rho, dz, no_evap, r, c, dt)[1][:, 1:] > wet[:, 1:])
        q_ref, wet_ref = _aerosol_rainout_core(q, rho, dz, wf, r, c, dt)
        assert torch.allclose(q_new, q_ref, rtol=1.0e-5) and torch.allclose(wet, wet_ref, rtol=1.0e-3, atol=1.0e-16)


def test_rainout_in_cloud_rate() -> None:
    """One precipitating layer loses R(T) f (1 - exp(-k dt)), with continuous WBF R(T) and L(T) fallback."""
    nz, nc, dt = 40, 1, 720.0
    dz, _, rho = _column(nz, nc, _DEVS[0])
    # Cloud water L [g m^-3] at 16.85, 0, -10, -20, -35 and -50 C
    for t_cond, l_want in ((290.0, 1.5), (273.15, 1.5), (263.15, 0.979), (253.15, 0.556), (238.15, 0.106), (223.15, 0.106)):
        l_cloud = float(rainout_cloud_water(torch.tensor(t_cond, dtype=torch.float64)))
        assert abs(1.0e3 * l_cloud - l_want) < 1.0e-3, t_cond
        wf = torch.zeros((11, nz, nc))  # 11-plane fallback: uses L(T) and unclipped f_in
        wf[7, 5], wf[10] = 1.0e-5, t_cond
        wf[8] = wf[7] * rho * dz
        q_new, _ = _aerosol_rainout_core(
            torch.ones((1, nz, nc)), rho, dz, wf, torch.stack([
                torch.full((1, nc), 0.85), torch.full((1, nc), 0.75), torch.full((1, nc), 0.10),
            ], dim=0), torch.zeros((2, 1)), dt
        )
        rate = 1.0e-5 * float(rho[5, 0]) / dt
        k = RAINOUT_K_MIN_S + rate / l_cloud
        f_ice = max(0.0, min(1.0, (273.15 - t_cond) / 35.0))
        r_eff = (1.0 - f_ice) * 0.85 + f_ice * 0.10
        want = 1.0 - r_eff * rate / (k * l_cloud) * (1.0 - math.exp(-k * dt))
        assert abs(float(q_new[0, 5, 0]) - want) < 2.0e-6, t_cond
        assert float((q_new[0, :5] - 1.0).abs().max()) == 0.0  # No below-cloud coefficient, no loss below


def test_rainout_prognostic_l_and_fcld_cap_and_plume_wbf() -> None:
    """Prognostic (q_cond, f_cld) bounds precipitating area by f_cld; plume WBF reduces ice-anvil loss."""
    from aoba.aerosols import PLUME_R_ICE, RAINOUT_FCLD_MIN, RAINOUT_L_MAX, RAINOUT_L_MIN

    nz, nc, dt = 40, 4, 720.0
    for dev in _DEVS:
        dz, z_c, rho = _column(nz, nc, dev)
        dm = rho * dz
        wf = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
        assert wf.shape[0] == 15
        wf[6, 5] = 2.0e-4   # prognostic q_cond [kg/kg]
        wf[7, 5] = 5.0e-5   # strong q_out so q_l / k_r >> f_cld
        wf[8, 5] = wf[7, 5] * dm[5]
        wf[10] = 285.0
        wf[11, 5] = torch.tensor([0.10, 0.25, 0.50, 1.0], device=dev)
        r_ph = torch.stack([torch.full((1, nc), x, device=dev) for x in (0.85, 0.75, 0.10)], dim=0)
        q_new, wet = aerosol_rainout(torch.ones((1, nz, nc), device=dev), rho, dz, wf, r_ph, torch.zeros((2, 1), device=dev), dt)
        q_ref, wet_ref = _aerosol_rainout_core(torch.ones((1, nz, nc), device=dev), rho, dz, wf, r_ph, torch.zeros((2, 1), device=dev), dt)
        assert torch.allclose(q_new, q_ref, rtol=1.0e-5, atol=1.0e-6)
        assert torch.allclose(wet, wet_ref, rtol=1.0e-4, atol=1.0e-6)
        for j, fc in enumerate((0.10, 0.25, 0.50, 1.0)):
            l_p = max(RAINOUT_L_MIN, min(RAINOUT_L_MAX, float(rho[5, j]) * 2.0e-4 / max(fc, RAINOUT_FCLD_MIN)))
            q_l = 5.0e-5 * float(rho[5, j]) / dt / l_p
            k_r = RAINOUT_K_MIN_S + q_l
            want = 1.0 - 0.85 * min(q_l / k_r, fc) * (-math.expm1(-k_r * dt))
            assert abs(float(q_new[0, 5, j]) - want) < 2.0e-5, (dev, fc, q_new[0, 5, j], want)

        # Convective plume WBF: cold anvil (T_up = 225 K <= -35 C) scavenges far less than warm updraft (T_up = 290 K)
        wf_warm = _closure_flux(dz, rho, 1.0)
        wf_warm[5] = 290.0
        wf_cold = wf_warm.clone()
        wf_cold[5] = 225.0
        q_in = torch.zeros((1, nz, nc), device=dev)
        q_in[:, :4] = 1.0e-9
        r_s = torch.full((1, nc), PLUME_R_SOLUBLE, device=dev)
        qw, wet_w = aerosol_plume_transport(q_in, rho, dz, wf_warm, r_s)
        qc, wet_c = aerosol_plume_transport(q_in, rho, dz, wf_cold, r_s)
        qw_ref, _ = _aerosol_plume_transport_core(q_in, rho, dz, wf_warm, r_s)
        qc_ref, _ = _aerosol_plume_transport_core(q_in, rho, dz, wf_cold, r_s)
        assert torch.allclose(qw, qw_ref, rtol=1.0e-4, atol=1.0e-16)
        assert torch.allclose(qc, qc_ref, rtol=1.0e-4, atol=1.0e-16)
        assert float(wet_c.sum()) < 0.25 * float(wet_w.sum())
        assert PLUME_R_ICE == 0.10


def test_rainout_l_cloud_mode_temperature_vs_prognostic(monkeypatch: pytest.MonkeyPatch) -> None:
    """`RAINOUT_L_CLOUD_MODE='temperature'` uses L(T) without `f_cld` cap on 12-plane fluxes across CPU and GPU."""
    import aoba.aerosols as aer

    nz, nc, dt = 40, 4, 720.0
    for dev in _DEVS:
        dz, _, rho = _column(nz, nc, dev)
        dm = rho * dz
        wf = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
        wf[6, 5] = 2.0e-4
        wf[7, 5] = 5.0e-5
        wf[8, 5] = wf[7, 5] * dm[5]
        wf[10] = 263.15  # -10 C so L(T) differs cleanly from prognostic L
        wf[11, 5] = torch.tensor([0.10, 0.25, 0.50, 1.0], device=dev)
        r_ph = torch.stack([torch.full((1, nc), x, device=dev) for x in (0.85, 0.75, 0.10)], dim=0)
        q_in = torch.ones((1, nz, nc), device=dev)
        c_zero = torch.zeros((2, 1), device=dev)

        monkeypatch.setattr(aer, "RAINOUT_L_CLOUD_MODE", "prognostic")
        q_prog, _ = aerosol_rainout(q_in, rho, dz, wf, r_ph, c_zero, dt)

        monkeypatch.setattr(aer, "RAINOUT_L_CLOUD_MODE", "temperature")
        q_temp, wet_temp = aerosol_rainout(q_in, rho, dz, wf, r_ph, c_zero, dt)
        q_ref, wet_ref = _aerosol_rainout_core(q_in, rho, dz, wf, r_ph, c_zero, dt)
        assert torch.allclose(q_temp, q_ref, rtol=1.0e-5, atol=1.0e-6)
        assert torch.allclose(wet_temp, wet_ref, rtol=1.0e-4, atol=1.0e-6)
        # Without f_cld cap, all 4 columns have identical scavenging regardless of f_cld
        assert float((q_temp[0, 5] - q_temp[0, 5, 0]).abs().max()) < 1.0e-6
        # And column 0 (f_cld=0.10) scavenges substantially more under 'temperature' than 'prognostic'
        assert float(q_temp[0, 5, 0]) < float(q_prog[0, 5, 0]) - 0.02


def test_plume_runs_before_rainout_ordering(monkeypatch: pytest.MonkeyPatch) -> None:
    """`step_natural_aerosols_column` executes convective plume transport before layer rainout."""
    import aoba.aerosols as aer

    order: list[str] = []
    for name in ("_plume_four_species", "_rainout_four_species"):
        orig = getattr(aer, name)

        def _wrap(*args, _o=orig, _n=name):
            order.append(_n)
            return _o(*args)

        monkeypatch.setattr(aer, name, _wrap)
    dev = _DEVS[0]
    nz, nc = 16, 2
    dz, _, rho = _column(nz, nc, dev)
    wf = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
    aero = init_natural_aerosol_state(nz, nc, dev)
    one = torch.ones(nc, device=dev)
    step_natural_aerosols_column(
        aero, rho, dz, torch.full((nc,), SURF_LAND, device=dev), 295.0 * one, 5.0 * one, 0.0 * one, 0.0 * one,
        dt=720.0, u_star_cell=0.4 * one, enable_natural_sources=False, water_flux=wf, rainout_flux=wf,
    )
    assert order == ["_plume_four_species", "_rainout_four_species"]


def test_column_step_with_closure_fluxes() -> None:
    """The closure's layer precipitation, not the surface rain rate, removes aerosol; the BC deposition flux closes."""
    nz, nc, dt = 40, 4, 720.0
    out = {}
    for dev in _DEVS:
        dz, z_c, rho = _column(nz, nc, dev)
        dm, one = rho * dz, torch.ones(nc, device=dev)
        wf = _add_layer_cloud(_closure_flux(dz, rho), z_c, dm)
        wf[1, :, 0] = 0.0  # No plume in the first column either

        def run(rain: float, **kw):
            aero = init_natural_aerosol_state(nz, nc, dev)
            for name in _SPECIES:
                setattr(aero, name, torch.full((nz, nc), 1.0e-9, device=dev))
            dep = torch.zeros(nc, device=dev)
            for _ in range(20):
                step_natural_aerosols_column(
                    aero, rho, dz, torch.full((nc,), SURF_LAND, device=dev), 295.0 * one, 5.0 * one, 0.0 * one, rain * one,
                    dt=dt, u_star_cell=0.4 * one, anthro_bc_kg_m2s=3.0e-12 * one, enable_natural_sources=False, **kw,
                )
                dep = dep + dt * aero.dep_bc_kgm2s
            return aero, dep

        dry, _ = run(0.0)
        new, dep = run(1.0e-3, water_flux=wf, rainout_flux=wf)
        for name in _SPECIES:
            b_dry, b_new = ((dm * getattr(a, name)).sum(0) for a in (dry, new))
            assert torch.allclose(b_new[0], b_dry[0], rtol=1.0e-5), (dev, name)
            assert torch.all(b_new[1:] < 0.998 * b_dry[1:]), (dev, name)
        gain = (dm * (new.q_bc - 1.0e-9)).sum(0)
        assert torch.allclose(gain + dep, 20 * dt * 3.0e-12 * one, rtol=5.0e-3), (dev, gain, dep)
        out[dev.type] = torch.stack([getattr(new, n) for n in _SPECIES]).cpu()
    if "cuda" in out:
        assert float((out["cuda"] - out["cpu"]).abs().max() / out["cpu"].abs().max()) < 1.0e-3
    if "mps" in out:
        assert float((out["mps"] - out["cpu"]).abs().max() / out["cpu"].abs().max()) < 1.0e-3


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="needs a GPU")
def test_coupled_step_uses_the_closure_fluxes_without_isotopes(monkeypatch) -> None:
    import aoba.aerosols as aer
    from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model

    gpu_dev = torch.device("cuda" if torch.cuda.is_available() else "mps")
    wet: dict[str, torch.Tensor] = {}
    for fn in ("_plume_four_species", "_rainout_four_species"):
        orig = getattr(aer, fn)

        def spy(*args, _orig=orig, _name=fn):
            wet[_name] = _orig(*args)
            return wet[_name]

        monkeypatch.setattr(aer, fn, spy)
    for on in (False, True):
        cfg = AOBAConfig(
            glevel=3, nz=18, z_top=48000.0, z_sponge_base=36000.0, dt_host=720.0,
            # A distilled 3D CRM, so that the OSSP closure and its water fluxes are active
            crm_ny=8, crm_nx=8, crm_dx=4000.0, crm_sfc_tiles=4, enable_crm_self_distill=True,
            crm_distill_stride=4, crm_distill_warmup_steps=2,
            enable_natural_aerosols=True, enable_water_isotopes=False,
            enable_aerosol_convective_transport=on, enable_aerosol_rainout=on,
        )
        model = init_aoba_model(cfg, device=gpu_dev)
        for name in _SPECIES:
            getattr(model.aerosols, name).fill_(1.0e-9)
        wet.clear()  # Once the step is a CUDA graph, replays update the last recorded outputs in place
        for _ in range(36):  # Precipitation needs about 24 steps to start
            step_aoba_model(model)
        for name in _SPECIES:
            q = getattr(model.aerosols, name)
            assert torch.isfinite(q).all() and float(q.min()) >= 0.0, name
        assert set(wet) == ({"_plume_four_species", "_rainout_four_species"} if on else set())
    assert all(float(w.sum()) > 0.0 for w in wet.values()), wet


def test_use_ccn_loft_false_preserves_aloft_depletion_cpu_gpu_parity() -> None:
    """`use_ccn_loft=False` leaves aloft rainout depletion intact rather than overwriting with PBL exp."""
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    elif torch.backends.mps.is_available():
        devs.append(torch.device("mps"))

    nz, nc, dt = 8, 4, 600.0
    out_true: dict[str, torch.Tensor] = {}
    out_false: dict[str, torch.Tensor] = {}
    for dev in devs:
        rho = torch.linspace(1.2, 0.2, nz, device=dev).unsqueeze(1).expand(nz, nc).contiguous()
        dz = torch.full((nz, nc), 1000.0, device=dev)
        one = torch.ones((nc,), device=dev)
        surf = torch.full((nc,), SURF_LAND, device=dev)
        for flag, store in ((True, out_true), (False, out_false)):
            aero = init_natural_aerosol_state(nz, nc, device=dev)
            # High PBL sulfate + depleted aloft sulfate (simulating active convective rainout aloft)
            aero.q_so4[:] = 1.0e-11
            aero.q_so4[0] = 5.0e-9
            aero.q_oc[:] = 1.0e-11
            aero.q_oc[0] = 5.0e-9
            aero.q_ss[:] = 0.0
            aero.q_bc[:] = 0.0
            step_natural_aerosols_column(
                aero, rho, dz, surf, 295.0 * one, 4.0 * one, 0.0 * one, 0.0 * one,
                dt=dt, u_star_cell=0.3 * one, enable_natural_sources=False,
                use_ccn_loft=flag,
            )
            store[dev.type] = aero.ccn_aero_3d_m3.detach().cpu()

        # Aloft (k=5, ~5.5 km) must be far lower when `use_ccn_loft=False`
        assert float(out_false[dev.type][5].mean().item()) < 0.25 * float(out_true[dev.type][5].mean().item()), dev
    if "cuda" in out_false:
        assert torch.allclose(out_false["cuda"], out_false["cpu"], rtol=1.0e-3, atol=1.0e5)
    if "mps" in out_false:
        assert torch.allclose(out_false["mps"], out_false["cpu"], rtol=1.0e-3, atol=1.0e5)


def test_lightning_student_act_gate_aligns_train_and_eval() -> None:
    """Training `log1p(act_gate * expm1(softplus(pred)))` matches teacher target across gate regimes."""
    import torch.nn.functional as F
    from aoba.lightning_explicit import _ring_push_masked_active, init_lightning_self_distill_state

    torch.manual_seed(0)
    ds = init_lightning_self_distill_state(device="cpu", hidden_dim=16, cap_all=32, cap_act=32, lr=1.0e-2)
    # Two identical storm environments with different conv_gate factors (0.15 vs 0.85)
    x = torch.zeros((2, 15), dtype=torch.float32)
    x[0, 14] = 0.5
    x[1, 14] = 2.0
    y = torch.tensor([3.0, 3.0], dtype=torch.float32)
    fcg = torch.tensor([0.3, 0.3], dtype=torch.float32)
    valid = torch.ones((2,), dtype=torch.float32)
    ccd = torch.tensor([0.5, 0.5], dtype=torch.float32)
    gate = torch.tensor([0.15, 0.85], dtype=torch.float32)
    _ring_push_masked_active(ds, x, y, fcg, valid, ccd, gate)

    for _ in range(250):
        pred = ds.net(ds.act_x[:2])
        raw_r = torch.clamp(F.softplus(pred[:, 1]), max=9.0)
        pred_y = torch.log1p(torch.clamp(ds.act_gate[:2], min=0.065, max=1.0) * torch.expm1(raw_r))
        loss = F.smooth_l1_loss(pred_y, ds.act_y[:2])
        ds.opt.zero_grad()
        loss.backward()
        ds.opt.step()

    with torch.no_grad():
        pred = ds.net(x)
        eff = torch.log1p(gate * torch.expm1(torch.clamp(F.softplus(pred[:, 1]), max=9.0)))
    assert float((eff - y).abs().max().item()) < 0.15, eff


def test_plume_transport_preserves_f_bc_phil_in_clean_air() -> None:
    """Verify aged hydrophilic BC lifted by the convective plume retains f_bc_phil > 0.5 into clean air."""
    from aoba.aerosols import _plume_four_species

    dev = _DEVS[0]
    nz, nc = 12, 2
    dz, _, rho = _column(nz, nc, dev)
    wf = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
    wf[1, 0, :] = 0.25 * rho[0] * dz[0]
    wf[1, 1, :] = 0.25 * rho[1] * dz[1]
    aero = init_natural_aerosol_state(nz, nc, dev)
    aero.q_bc = torch.zeros((nz, nc), device=dev)
    aero.q_bc[0, :] = 1.0e-9
    aero.f_bc_phil = torch.zeros((nz, nc), device=dev)
    aero.f_bc_phil[0, :] = 0.90
    bc_phil_mean = torch.full((nc,), 0.90, device=dev)
    _plume_four_species(aero, rho, dz, wf, bc_phil_mean)
    assert float(aero.q_bc[1, 0].item()) > 1.0e-11
    assert float(aero.f_bc_phil[1, 0].item()) > 0.85


def test_wet_removal_edge_case_fixes_cpu_and_gpu() -> None:
    """Verify trace plume dq_cond guard, full-evaporation release, and continuous f_cld cap across 1e-4."""
    nz, nc, dt = 12, 3, 720.0
    for dev in _DEVS:
        dz, _, rho = _column(nz, nc, dev)
        dm = rho * dz

        # 1. Trace plume condensation (dq_cond_u = 1e-8 < 1e-6) yields zero scavenging
        wf_tr = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
        wf_tr[1, :4] = 0.5 * dm[:4]
        wf_tr[2, :4] = 0.5
        wf_tr[3, :4] = 1.0e-8  # numerical trace condensation
        wf_tr[4, :4] = 1.0e-8
        q_in = torch.full((1, nz, nc), 1.0e-9, device=dev)
        r_s = torch.full((1, nc), PLUME_R_SOLUBLE, device=dev)
        q_p, wet_p = aerosol_plume_transport(q_in, rho, dz, wf_tr, r_s)
        q_pr, wet_pr = _aerosol_plume_transport_core(q_in, rho, dz, wf_tr, r_s)
        assert float(wet_p.abs().max().item()) == 0.0
        assert torch.allclose(q_p, q_pr, rtol=1.0e-5, atol=1.0e-16)
        assert torch.allclose(wet_p, wet_pr, rtol=1.0e-5, atol=1.0e-16)

        # 2. Full evaporation (including tiny p_in = 1e-13) releases 100% of scavenged tracer in plume and rainout
        wf_ev = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
        wf_ev[1, 3] = 0.5 * dm[3]
        wf_ev[3, 3] = 1.0e-3
        wf_ev[4, 3] = 5.0e-4
        wf_ev[8, 4] = 1.0e-13  # tiny precip mass below 1e-12
        wf_ev[9, 2] = 1.0e-2   # full evaporation below
        q_ev, wet_ev = aerosol_plume_transport(q_in, rho, dz, wf_ev, r_s)
        q_evr, wet_evr = _aerosol_plume_transport_core(q_in, rho, dz, wf_ev, r_s)
        assert float(wet_ev.abs().max().item()) == 0.0
        assert torch.allclose((q_ev * dm).sum(1), (q_in * dm).sum(1), rtol=2.0e-5, atol=1.0e-18)
        assert torch.allclose(q_ev, q_evr, rtol=1.0e-5, atol=1.0e-16)
        assert torch.allclose(wet_ev, wet_evr, rtol=1.0e-5, atol=1.0e-16)

        wf_re = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
        wf_re[6, 5] = 2.0e-4
        wf_re[7, 5] = 1.0e-5
        wf_re[8, 5] = 1.0e-13  # tiny precip mass entering layer
        wf_re[9, 5] = 1.0e-2   # full evaporation in same layer
        wf_re[10] = 285.0
        wf_re[11, 5] = 0.5
        r_ph = torch.stack([torch.full((1, nc), x, device=dev) for x in (0.85, 0.75, 0.10)], dim=0)
        c_zero = torch.zeros((2, 1), device=dev)
        q_re, wet_re = aerosol_rainout(q_in, rho, dz, wf_re, r_ph, c_zero, dt)
        q_rer, wet_rer = _aerosol_rainout_core(q_in, rho, dz, wf_re, r_ph, c_zero, dt)
        assert float(wet_re.abs().max().item()) == 0.0
        assert torch.allclose((q_re * dm).sum(1), (q_in * dm).sum(1), rtol=2.0e-5, atol=1.0e-18)
        assert torch.allclose(q_re, q_rer, rtol=1.0e-5, atol=1.0e-16)
        assert torch.allclose(wet_re, wet_rer, rtol=1.0e-5, atol=1.0e-16)

        # 3. Continuous f_cld cap across 1e-4 threshold (no cliff jump)
        wf_fc = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
        wf_fc[6, 5] = 2.0e-4
        wf_fc[7, 5] = 5.0e-5
        wf_fc[8, 5] = wf_fc[7, 5] * dm[5]
        wf_fc[10] = 285.0
        wf_fc[11, 5] = torch.tensor([1.1e-4, 0.9e-4, 1.0e-5], device=dev)
        q_fc, wet_fc = aerosol_rainout(torch.ones((1, nz, nc), device=dev), rho, dz, wf_fc, r_ph, c_zero, dt)
        q_fcr, wet_fcr = _aerosol_rainout_core(torch.ones((1, nz, nc), device=dev), rho, dz, wf_fc, r_ph, c_zero, dt)
        assert torch.allclose(q_fc, q_fcr, rtol=1.0e-5, atol=1.0e-6)
        assert torch.allclose(wet_fc, wet_fcr, rtol=1.0e-4, atol=1.0e-6)
        # Strictly decreasing wet removal as f_cld crosses 1.1e-4 -> 0.9e-4 -> 1e-5
        assert float(wet_fc[0, 0]) > float(wet_fc[0, 1]) > float(wet_fc[0, 2]) > 0.0
        # No cliff jump at 1e-4: ratio wet(0.9e-4)/wet(1.1e-4) stays well below 1.0 (not jumping to ~10000x)
        assert float(wet_fc[0, 1]) < float(wet_fc[0, 0]) * 1.05




def test_wet_removal_follows_suspended_precipitation_and_melted_ice() -> None:
    """Planes 13/14 (`m_sed_p`, `dm_melt_i`): settling precipitation washes out and carries tracer, melted ice is rain."""
    nz, nc, dt = 12, 3, 720.0
    i_sed, i_melt = WATER_FLUX_PLANES.index("m_sed_p"), WATER_FLUX_PLANES.index("dm_melt_i")
    for dev in _DEVS:
        dz, _, rho = _column(nz, nc, dev)
        dm = rho * dz
        q = torch.full((1, nz, nc), 1.0e-9, device=dev)
        r_ph = torch.stack([torch.full((1, nc), x, device=dev) for x in (0.85, 0.75, 0.10)], dim=0)
        c = torch.full((2, 1), 1.0e-1, device=dev)
        r_s = torch.full((1, nc), PLUME_R_SOLUBLE, device=dev)

        def rain(wf: torch.Tensor, c_w: torch.Tensor = c) -> tuple[torch.Tensor, torch.Tensor]:
            q_new, wet = aerosol_rainout(q, rho, dz, wf, r_ph, c_w, dt)
            q_ref, wet_ref = _aerosol_rainout_core(q, rho, dz, wf, r_ph, c_w, dt)
            assert torch.allclose((q_new * dm).sum(1) + wet, (q * dm).sum(1), rtol=2.0e-5)
            assert torch.allclose(q_new, q_ref, rtol=1.0e-5) and torch.allclose(wet, wet_ref, rtol=1.0e-4, atol=1.0e-17)
            return q_new, wet

        def plume(wf: torch.Tensor) -> torch.Tensor:
            q_new, wet = aerosol_plume_transport(q, rho, dz, wf, r_s)
            q_ref, wet_ref = _aerosol_plume_transport_core(q, rho, dz, wf, r_s)
            assert torch.allclose((q_new * dm).sum(1) + wet, (q * dm).sum(1), rtol=2.0e-5)
            assert torch.allclose(q_new, q_ref, rtol=1.0e-5) and torch.allclose(wet, wet_ref, rtol=1.0e-4, atol=1.0e-17)
            return wet

        wf = torch.zeros((len(WATER_FLUX_PLANES), nz, nc), device=dev)
        wf[10] = 285.0
        wf[7, 8] = 1.0e-5  # layer cloud in layer 8
        wf[1, 7], wf[3, 7], wf[4, 7] = 0.3 * dm[7], 1.0e-3, 5.0e-4  # plume rain released into layer 8
        wf[8, 8] = 1.0e-2
        wf[9, 3] = 2.5e-3 / dm[3]  # a quarter of it evaporates in layer 3

        # The same rain as melted ice instead of through-falling precipitation gives the same removal
        as_melt = wf.clone()
        as_melt[i_melt, 8], as_melt[8, 8] = wf[8, 8], 0.0
        for a, b in zip(rain(wf), rain(as_melt)):
            assert torch.allclose(a, b, rtol=1.0e-6)
        assert torch.allclose(plume(wf), plume(as_melt), rtol=1.0e-6)

        # Evaporation releases its share of all the precipitation in the layer (2.5 of 10 + 15 units), not of the rain alone
        c_zero = torch.zeros((2, 1), device=dev)
        settling = wf.clone()
        settling[i_sed, 1:9] = 1.5e-2
        no_evap = wf.clone()
        no_evap[9] = 0.0
        assert torch.allclose(rain(wf, c_zero)[1], 0.75 * rain(no_evap, c_zero)[1], rtol=1.0e-4)
        assert torch.allclose(rain(settling, c_zero)[1], 0.90 * rain(no_evap, c_zero)[1], rtol=1.0e-4)
        assert torch.allclose(plume(settling), plume(no_evap) * 0.90, rtol=1.0e-4)

        # Settling precipitation alone washes out the layers it crosses, with the mean of its two face fluxes
        only_sed = torch.zeros_like(wf)
        only_sed[10] = 285.0
        only_sed[i_sed, 4:7] = 2.0e-2
        q_sed, _ = rain(only_sed)
        keep = torch.exp(-1.0e-1 * 2.0e-2 * torch.tensor([0.5, 1.0, 1.0, 0.5], device=dev))
        assert torch.allclose(q_sed[0, 3:7, 0], q[0, 3:7, 0] * keep, rtol=1.0e-5)
        assert torch.equal(q_sed[0, :3], q[0, :3]) and torch.equal(q_sed[0, 7:], q[0, 7:])

        # A closure without the two planes behaves as if both were zero
        for a, b in zip(rain(wf), rain(wf[:12])):
            assert torch.equal(a, b)
        assert torch.equal(plume(wf), plume(wf[:12]))
