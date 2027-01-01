"""RK3 high-order fluxes with a positivity-only limit for the 3-D CRM tracers (`enable_crm_rk3_tracer_transport`)."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch

from aoba.crm import fct_advect_3d
from aoba.kernels import dispatch_crm_fct_multi_metal
from aoba.kernels_extra import crm_rk3_tracer_transport_on, set_crm_rk3_tracer_transport

DEVS = [
    "cpu",
    pytest.param("cuda", marks=pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")),
    pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs an Apple Silicon MPS GPU")),
]


@pytest.fixture(autouse=True)
def _restore_option() -> Iterator[None]:
    prev = crm_rk3_tracer_transport_on()
    yield
    set_crm_rk3_tracer_transport(prev)


def _advect(q: torch.Tensor, ro: torch.Tensor, rn: torch.Tensor, fx: torch.Tensor, fy: torch.Tensor, fz: torch.Tensor,
            dz: torch.Tensor, dx: float = 1250.0, dt: float = 15.0) -> torch.Tensor:
    if q.device.type == "cpu":
        return fct_advect_3d(q, ro, rn, fx, fy, fz, dx, dx, dz, dt)
    return dispatch_crm_fct_multi_metal((q,), ro, rn, fx, fy, fz, dx, dx, dz, dt)[0]


@pytest.mark.parametrize("dev", DEVS)
@pytest.mark.parametrize("m", [1, 3])
def test_moving_wave_keeps_its_amplitude(dev: str, m: int) -> None:
    """One hour at 15 m/s: 30 km (m = 1) and 10 km (m = 3) waves keep their size; the default amplifies the first."""
    n = 24
    one = torch.ones((8, 1, n, n), device=dev)
    zero_w = torch.zeros((9, 1, n, n), device=dev)
    dz = torch.full((8, 1, 1, 1), 100.0, device=dev)
    wave = one * (5.0 + torch.sin(2 * torch.pi * m * (torch.arange(n, device=dev) + 0.5) / n))
    amp = {}
    for on in (False, True):
        set_crm_rk3_tracer_transport(on)
        q = wave
        for _ in range(240):
            q = _advect(q, one, one, 15.0 * one, 0.0 * one, zero_w, dz)
        amp[on] = float(torch.fft.rfft(q[4, 0, 0])[m].abs() / torch.fft.rfft(wave[4, 0, 0])[m].abs())
    assert 0.98 < amp[True] < 1.001, amp
    if m == 1:
        assert amp[False] > 1.05, amp


@pytest.mark.parametrize("dev", DEVS)
def test_conserves_mass_and_stays_non_negative(dev: str) -> None:
    """Random divergent flow: column mass, constants and non-negativity hold, and the GPU equals the CPU reference."""
    torch.manual_seed(1)
    nz, nc, n, dx, dt = 40, 7, 24, 1250.0, 15.0
    dz = torch.linspace(60.0, 600.0, nz).view(nz, 1, 1, 1) * torch.linspace(0.95, 1.05, nc).view(1, nc, 1, 1)
    ro = torch.linspace(1.2, 0.3, nz).view(nz, 1, 1, 1).expand(nz, nc, n, n).clone()
    fx, fy = ro * (15.0 + 2.0 * torch.randn(nz, nc, n, n)), ro * (-8.0 + 2.0 * torch.randn(nz, nc, n, n))
    fz = torch.zeros(nz + 1, nc, n, n)
    fz[1:-1] = 0.3 * ro[1:] * torch.randn(nz - 1, nc, n, n)
    rn = ro - dt * ((fx - fx.roll(1, -1)) / dx + (fy - fy.roll(1, -2)) / dx + (fz[1:] - fz[:-1]) / dz)
    assert float((rn / ro).min()) > 0.3
    sparse = 1e-2 * torch.rand(nz, nc, n, n) * (torch.rand(nz, nc, n, n) > 0.8)
    qs = [1e-2 * torch.rand(nz, nc, n, n), sparse, torch.zeros(nz, nc, n, n), torch.full((nz, nc, n, n), 3e-3)] * 2
    set_crm_rk3_tracer_transport(True)
    ref = [fct_advect_3d(q, ro, rn, fx, fy, fz, dx, dx, dz, dt) for q in qs]
    out = ref
    if dev != "cpu":
        g = [t.to(dev) for t in (ro, rn, fx, fy, fz)]
        out = [o.cpu() for o in dispatch_crm_fct_multi_metal(tuple(q.to(dev) for q in qs), *g, dx, dx, dz.to(dev), dt)]
    for q, r, o in zip(qs, ref, out):
        assert float((o - r).abs().max()) < 2e-7
        m0, m1 = (ro * dz * q).double().sum((0, 2, 3)), (rn * dz * o).double().sum((0, 2, 3))
        assert float(((m1 - m0).abs() / (m0 + 1e-12)).max()) < 1e-5
        assert float(o.min()) >= 0.0
    assert float((out[3] - 3e-3).abs().max()) < 1e-8
    set_crm_rk3_tracer_transport(False)
    assert float((fct_advect_3d(qs[0], ro, rn, fx, fy, fz, dx, dx, dz, dt) - ref[0]).abs().max()) > 1e-5


def test_two_dimensional_crm_is_unchanged() -> None:
    """The option only affects a 3-D CRM."""
    torch.manual_seed(2)
    q, one = torch.rand(8, 2, 1, 32), torch.ones(8, 2, 1, 32)
    dz = torch.full((8, 1, 1, 1), 100.0)
    out = []
    for on in (False, True):
        set_crm_rk3_tracer_transport(on)
        out.append(fct_advect_3d(q, one, one, 10.0 * one, 0.0 * one, torch.zeros(9, 2, 1, 32), 1250.0, 1250.0, dz, 15.0))
    assert torch.equal(*out)


def test_setting_reaches_the_coupled_model() -> None:
    """The configuration selects the transport of the embedded 3-D CRM and falls back cleanly for a 2-D CRM."""
    from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model

    small = dict(
        glevel=1, nz=16, z_top=24000.0, z_sponge_base=17500.0, crm_nx=8, crm_sfc_tiles=0, ocean_glevel=0, ocean_nz=8,
        rad_scheme="ckd", enable_crm_self_distill=False, enable_rad_self_distill=False, use_earth2014=False,
        dt_host=600.0, n_crm_dyn_substeps=10,
    )
    q_n = {}
    for on in (False, True):
        torch.manual_seed(0)
        model = init_aoba_model(AOBAConfig(crm_ny=8, enable_crm_rk3_tracer_transport=on, **small), device="cpu")
        step_aoba_model(model)
        assert crm_rk3_tracer_transport_on() is on
        assert model.crm is not None and torch.isfinite(model.crm.q_n).all()
        q_n[on] = model.crm.q_n.clone()
    assert not torch.equal(q_n[False], q_n[True])
    model = init_aoba_model(AOBAConfig(crm_ny=1, enable_crm_rk3_tracer_transport=True, **small), device="cpu")
    step_aoba_model(model)
    assert crm_rk3_tracer_transport_on() is False
    assert model.crm is not None and torch.isfinite(model.crm.q_n).all()


def test_vertical_momentum_advection_does_not_mix_the_mean_wind() -> None:
    """`_ws3_vertical_advect`: uniform wind, linear shear, and a mean profile under w with zero horizontal mean."""
    from aoba.crm import _ws3_vertical_advect

    nz, n = 40, 16
    dz_c = (100.0 * 1.05 ** torch.arange(nz, dtype=torch.float64)).view(nz, 1, 1, 1)
    dz_w = 0.5 * (dz_c[1:] + dz_c[:-1])
    z = torch.cumsum(dz_c, 0) - 0.5 * dz_c
    torch.manual_seed(3)
    w = torch.randn(nz - 1, 1, n, n, dtype=torch.float64)
    w = w - w.mean(dim=(2, 3), keepdim=True)

    uniform = torch.full((nz, 1, n, n), 7.0, dtype=torch.float64)
    assert _ws3_vertical_advect(uniform, w, dz_c, dz_w, dtau=5.0).abs().max() == 0.0

    # Linear shear and uniform w: -w du/dz, also on the stretched grid
    shear = (2.0e-3 * z).expand(nz, 1, n, n)
    for w0 in (1.0, -1.0):
        tend = _ws3_vertical_advect(shear, torch.full_like(w, w0), dz_c, dz_w)
        assert torch.allclose(tend[2:-2], torch.full_like(tend[2:-2], -w0 * 2.0e-3), rtol=5.0e-3, atol=0.0)

    # <w> = 0: first-order upwind differences diffuse the mean wind with <|w|> dz / 2
    mean_wind = (20.0 * torch.sin(z / 2500.0)).expand(nz, 1, n, n)
    du_dz = (mean_wind[1:] - mean_wind[:-1]) / dz_w
    upwind = torch.zeros_like(mean_wind)
    upwind[1:] -= w.clamp(min=0.0) * du_dz
    upwind[:-1] -= w.clamp(max=0.0) * du_dz
    mid = slice(3, -3)
    mix_new = _ws3_vertical_advect(mean_wind, w, dz_c, dz_w).mean(dim=(1, 2, 3))[mid]
    mix_upwind = upwind.mean(dim=(1, 2, 3))[mid]
    assert mix_new.pow(2).mean().sqrt() < 0.2 * mix_upwind.pow(2).mean().sqrt()
