"""Time-stepping stability of the host's explicit vertical theta_m advection (Eq. 8.6)."""

from __future__ import annotations

import pytest
import torch

from aoba.scvt_dynamics import init_global_hydrostatic_atmosphere, step_scvt_rk3_hevi
from aoba.scvt_mesh import build_scvt_mesh
from aoba.vertical_grid import build_vertical_grid

DT = 80.0
N_STEPS = 15
_DEVS = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", _DEVS)
@pytest.mark.parametrize("mode", ["c", "a", "ac"])
@pytest.mark.parametrize("w0", [2.0, -2.0])
def test_sustained_updraft_does_not_amplify_a_vertical_zigzag(device: str, mode: str, w0: float) -> None:
    """A 4-level theta_m wave carried by a held updraft must not grow.

    Two states that differ only by the wave are stepped side by side, and density and winds are put back
    before every step, so their difference can only grow through the advection of theta_m.
    """
    dtype = torch.float64 if device == "cpu" else torch.float32
    mesh = build_scvt_mesh(glevel=2, use_earth2014=False, device=device, dtype=dtype)
    nz = 40
    vgrid = build_vertical_grid(nz=nz, z_top=20000.0, dz_min=500.0, device=device, dtype=dtype)
    k = torch.arange(nz, device=device, dtype=dtype)
    wave = 0.5 * torch.exp(-(((k - 20.0) / 5.0) ** 2)) * torch.cos(0.5 * torch.pi * k)

    def run(amp: float) -> tuple[torch.Tensor, torch.Tensor]:
        state = init_global_hydrostatic_atmosphere(mesh, vgrid, moist=False, baroclinic_pert=False, grid_mode=mode)
        state.theta_m = state.theta_m + (amp * wave).unsqueeze(1)
        state.w = torch.zeros_like(state.w)
        state.w[1:-1] = w0
        held = {n: getattr(state, n).clone() for n in ("rho_d", "w", "u_edge", "u_xyz") if getattr(state, n) is not None}
        first = state.theta_m.clone()
        for _ in range(N_STEPS):
            for n, v in held.items():
                setattr(state, n, v.clone())
            step_scvt_rk3_hevi(state, mesh, vgrid, DT, grid_mode=mode)
        return first, state.theta_m

    (a0, a1), (b0, b1) = run(1.0), run(0.0)
    ratio = float((a1 - b1).norm() / (a0 - b0).norm())
    print(f"{device} {mode} w={w0}: ratio {ratio:.3f}")
    assert ratio < 1.05
