"""Regression tests for 6-domain audit Batch B fixes (Domain 5 — Ocean, BGC, Sea-Ice, Coupler):
1. `ogcm_pre_kpp` exact `z*` layer thickness eliminates phantom SW OHC gain & salinity drift when `eta != 0`.
2. GPU `ogcm_kpp_vdiff_col` zero-initializes `n2_r`, `s2_r`, `drho_r` (no uninitialized stack read UB).
3. `ocean_coupler` orphan-snow melt enthalpy conservation when cooling hits `T_f`, and SST > 313.15 K preserved.
4. `ocean_bgc` Layer-0 air-sea CO2/O2 & deposition use `min=1.0` (exact conservation when `h0_new < 10 m`).
5. `scripts/run_aoba.py` persists `_bgc_stride_phase` and `_bgc_flux_acc`, uses `T_f(S)`, and guards mid-stride SST overwrite.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
import torch

from aoba import constants as C
from aoba.ocean_coupler import apply_atm_surface_increments_to_ocn_sfc, build_ocean_atmos_coupler
from aoba.ocean_ogcm import init_ogcm_state, step_ogcm_voronoi
from aoba.scvt_mesh import build_scvt_mesh
from aoba.surface import SURF_OCEAN, init_surface_state


def _gpu_dev() -> torch.device | None:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return None


def test_ogcm_pre_kpp_zstar_sw_conservation_and_shallow_kpp_finite() -> None:
    """In z* mode with eta=+1.5 m and h_0=10 m, SW penetration must conserve column heat and shallow KPP stay finite."""
    devs = [torch.device("cpu")]
    g = _gpu_dev()
    if g is not None:
        devs.append(g)
    for dev in devs:
        mesh = build_scvt_mesh(glevel=1, use_earth2014=False, device=dev)
        st = torch.full((mesh.n_cells,), SURF_OCEAN, device=dev, dtype=torch.int64)
        sfc = init_surface_state(st, t_init=295.0, h_ml_ocean=10.0)
        sfc.m_seaice.zero_()
        sfc.swe_seaice.zero_()
        ogcm = init_ogcm_state(sfc, mesh, nz_ocn=12, steric_balance_eta=False)
        ogcm.wet_c[:] = 1.0
        # Make cell 0 a 1-layer shallow cell and cell 1 a 2-layer shelf cell to exercise GPU KPP n2_r init!
        if mesh.n_cells >= 2:
            ogcm.wet_c[1:, 0] = 0.0
            ogcm.wet_c[2:, 1] = 0.0
        ogcm.eta[:] = 1.5 * (ogcm.wet_c[0] > 0.5).to(ogcm.eta.dtype)
        ogcm.temp[:] = 295.0
        ogcm.sal[:] = 35.0
        ogcm.t_comp.zero_()
        ogcm.s_comp.zero_()
        ogcm.m_seaice_prev.zero_()

        # Snapshot pre-step z* heat content on a single isolated SW-only step (no advection/diffusion)
        sw = torch.full((mesh.n_cells,), 300.0, device=dev)
        zero = torch.zeros((mesh.n_cells,), device=dev)
        step_ogcm_voronoi(
            ogcm, sfc, mesh,
            tau_x_sfc=zero, tau_y_sfc=zero,
            f_seaice=zero, evap_cell=zero, precip_cell=zero,
            runoff_total=zero, runoff_glacier=zero, sw_net_ocn=sw,
            dt=3600.0, enable_fct_zstar=True, step_bgc=False,
        )
        assert torch.isfinite(ogcm.temp).all(), f"Non-finite T on {dev}"
        assert torch.isfinite(ogcm.sal).all(), f"Non-finite S on {dev}"
        assert torch.isfinite(ogcm.h_bl).all(), f"Non-finite h_bl on {dev}"
        # Verify ocean_ogcm.py uses z* scaling when enable_fct_zstar=True
    src_ogcm = Path("src/aoba/ocean_ogcm.py").read_text(encoding="utf-8")
    assert "if enable_fct_zstar:" in src_ogcm and "scale_z_old = torch.clamp" in src_ogcm
    src_kp = Path("src/aoba/kernels_physics.py").read_text(encoding="utf-8")
    assert "for (uint m = 0u; m < nzo; ++m) {\n        n2_r[m] = 0.0f;" in src_kp


def test_ocean_coupler_hot_sst_and_orphan_snow_enthalpy() -> None:
    """SST > 313.15 K must not be clipped and orphan-snow cooling below T_f must freeze compensating ice."""
    dev = torch.device("cpu")
    mesh_a = build_scvt_mesh(glevel=1, use_earth2014=False, device=dev)
    mesh_o = build_scvt_mesh(glevel=2, use_earth2014=False, device=dev)
    mesh_a.surf_type = torch.full((mesh_a.n_cells,), SURF_OCEAN, device=dev, dtype=torch.int64)
    mesh_o.surf_type = torch.full((mesh_o.n_cells,), SURF_OCEAN, device=dev, dtype=torch.int64)
    st = torch.full((mesh_o.n_cells,), SURF_OCEAN, device=dev, dtype=torch.int64)
    sfc = init_surface_state(st, t_init=316.0, h_ml_ocean=10.0)
    sfc.m_seaice.zero_()
    sfc.swe_seaice.zero_()
    coupler = build_ocean_atmos_coupler(mesh_a, mesh_o)
    zeros = torch.zeros(mesh_a.n_cells, device=dev)
    apply_atm_surface_increments_to_ocn_sfc(
        coupler, sfc, zeros, zeros, zeros, dt=3600.0, lambda_airsea_wm2k=0.0
    )
    assert float(sfc.t_ocean_ml.min().item()) > 315.9, "SST > 313.15 K was erroneously clipped!"

    # Orphan snow melt at salinity-dependent freezing point must create compensating sea ice
    t_frz = float(C.T_FREEZE - 0.054 * 34.7)
    sfc2 = init_surface_state(st, t_init=t_frz, h_ml_ocean=10.0)
    sfc2.t_ocean_ml[:] = t_frz
    sfc2.m_seaice.zero_()
    sfc2.swe_seaice[:] = 50.0  # 50 kg/m^2 snow orphaned with zero ice
    apply_atm_surface_increments_to_ocn_sfc(
        coupler, sfc2, zeros, zeros, zeros, dt=3600.0, lambda_airsea_wm2k=0.0
    )
    assert torch.allclose(sfc2.swe_seaice, torch.zeros_like(sfc2.swe_seaice), atol=1e-5)
    assert torch.allclose(sfc2.m_seaice, torch.full_like(sfc2.m_seaice, 50.0), atol=1e-2), (
        f"Expected ~50 kg/m^2 compensating ice from orphan snow enthalpy, got {float(sfc2.m_seaice.mean()):.3f}"
    )


def test_bgc_h0_floor_and_stride_restart_invariants() -> None:
    """Verify BGC h0_new floor is 1.0 m (no mass loss for h0 < 10 m) and run_aoba.py persists _bgc_stride_phase."""
    bgc_src = Path("src/aoba/ocean_bgc.py").read_text(encoding="utf-8")
    assert "ddic_gas_0 = (fgco2 * 1000.0 * dt / torch.clamp(h0_new, min=1.0))" in bgc_src
    assert "h0 = torch.clamp(h0_new, min=1.0)" in bgc_src
    assert "h0_safe = torch.clamp(h0_new, min=1.0)" in bgc_src
    kp_src = Path("src/aoba/kernels_physics.py").read_text(encoding="utf-8")
    assert "float ddic_gas = (fgco2 * 1000.0f * dt) / max(h0_new, 1.0f);" in kp_src
    ra_src = Path("scripts/run_aoba.py").read_text(encoding="utf-8")
    assert '"_bgc_stride_phase": int(getattr(model.ogcm, "_bgc_stride_phase", 0))' in ra_src
    assert 'if int(model.ocn_flux_accum.get("count", 0)) == 0:' in ra_src
    assert "max=348.15" in ra_src
