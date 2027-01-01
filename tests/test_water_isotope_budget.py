"""Column mass-budget closure of the stable water isotope step (aoba/water_isotopes.py)."""

from __future__ import annotations

import pytest
import torch

import aoba.water_isotopes as wi
from aoba.surface import SURF_LAND, SURF_OCEAN

NZ = 24


def _columns(nc: int, dtype: torch.dtype = torch.float64, seed: int = 0, cold: float = 0.0) -> dict[str, torch.Tensor]:
    """Random but physically plausible columns; evaporation, rain, snow and vapor changes are independent."""
    g = torch.Generator().manual_seed(seed)
    u = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)  # noqa: E731
    dz = torch.full((NZ, nc), 700.0, dtype=torch.float64)
    z = torch.cumsum(dz, 0) - 350.0
    temp = 300.0 - cold - 60.0 * u(nc) - 6.0e-3 * z
    qn_old = 0.02 * torch.exp(0.065 * (temp[0] - 300.0)) * torch.exp(-z / 2300.0) * (0.4 + 0.6 * u(NZ, nc))
    r18 = 0.985 - 0.03 * u(NZ, nc)
    f = dict(
        qn_old=qn_old, q_n=qn_old * (0.97 + 0.06 * u(NZ, nc)), q_n_18o=qn_old * r18,
        q_n_hdo=qn_old * (1.01 + 8.0 * (r18 - 1.0)), temp_c=temp, rho_d=1.15 * torch.exp(-z / 8500.0), dz_c=dz,
        t_sfc=temp[0] + 2.0 * u(nc), evap=1.0e-4 * u(nc), rain=6.0e-4 * u(nc) ** 3, snow=1.0e-4 * u(nc) ** 3,
        rh=0.3 + 0.68 * u(nc), u10=14.0 * u(nc), lai=5.0 * u(nc),
    )
    return {k: v.to(dtype) for k, v in f.items()}


def _run(c: dict[str, torch.Tensor], surf: int = SURF_OCEAN, dt: float = 720.0) -> wi.WaterIsotopeState:
    iso = wi.init_water_isotope_state(c["qn_old"])
    iso.q_n_18o, iso.q_n_hdo = c["q_n_18o"].clone(), c["q_n_hdo"].clone()
    nc = c["q_n"].shape[1]
    wi.step_water_isotopes(
        iso, c["q_n"], c["temp_c"], c["rho_d"], c["dz_c"],
        torch.full((nc,), surf, dtype=torch.int32, device=c["q_n"].device), c["t_sfc"],
        c["evap"], c["rain"], c["snow"], dt, rh_sfc=c["rh"], u10_cell=c["u10"], lai_cell=c["lai"], qn_old=c["qn_old"],
        h_ocn=c.get("h_ocn"), mix_m=c.get("mix_m"),
    )
    return iso


def _close_water(c: dict[str, torch.Tensor], dt: float = 720.0) -> None:
    """Scale `q_n` so that the column water change is exactly E - P (no storage of suspended precipitation)."""
    dm = c["rho_d"] * c["dz_c"]
    target = (c["qn_old"] * dm).sum(0) + (c["evap"] - c["rain"] - c["snow"]) * dt
    assert (target > 0.0).all()
    c["q_n"] = c["q_n"] * target / (c["q_n"] * dm).sum(0)


def _exchange(c: dict[str, torch.Tensor], seed: int = 21) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    k_h = 10.0 ** (3.0 * torch.rand(NZ - 1, c["q_n"].shape[1], generator=g, dtype=torch.float64) - 0.5)
    z = torch.cumsum(c["dz_c"], 0) - 0.5 * c["dz_c"]
    return wi.turbulent_exchange_mass(k_h.to(z), c["q_n"], c["rho_d"], z, 720.0)


@pytest.mark.parametrize("mixed", [False, True])
@pytest.mark.parametrize("surf", [SURF_OCEAN, SURF_LAND])
def test_precipitation_removes_exactly_what_vapor_loses(surf: int, mixed: bool) -> None:
    c = _columns(256, cold=10.0)
    if mixed:
        c["mix_m"] = _exchange(c)
    c["evap"] = torch.zeros_like(c["evap"])
    c["rain"], c["snow"] = 0.1 * c["rain"], 0.1 * c["snow"]
    _close_water(c)
    iso = _run(c, surf)
    dm = c["rho_d"] * c["dz_c"]
    p = (c["rain"] + c["snow"]) * 720.0
    wet = (c["rain"] + c["snow"]) > 1.0e-8
    for q0, q1, dp in (
        (c["q_n_18o"], iso.q_n_18o, iso.d18o_precip_permil), (c["q_n_hdo"], iso.q_n_hdo, iso.dd_precip_permil)
    ):
        lost = ((q0 - q1) * dm).sum(0)
        assert (lost - p * (1.0 + dp * 1.0e-3))[wet].abs().max() < 1.0e-9  # [kg m^-2]


@pytest.mark.parametrize("sst_based", [False, True])
def test_evaporation_mixed_aloft_is_fully_credited(sst_based: bool) -> None:
    """Ocean evaporation carried above the lowest layer must add R_evap * E (this used to leak heavy isotopes)."""
    c = _columns(128)
    c["rain"], c["snow"] = torch.zeros_like(c["rain"]), torch.zeros_like(c["snow"])
    dt, dm = 720.0, c["rho_d"] * c["dz_c"]
    q = c["qn_old"].clone()
    q[:4] += c["evap"] * dt / dm[:4].sum(0)
    c["q_n"] = q
    if sst_based:
        c["h_ocn"] = 0.55 * c["rh"]
    iso = _run(c)
    _, _, a18, ad = wi.equilibrium_fractionation_factors(c["t_sfc"])
    h = c["h_ocn"].clamp(0.05, 0.94) if sst_based else c["rh"].clamp(0.25, 0.94)
    u10 = c["u10"]
    k18 = torch.where(u10 < 7.0, torch.full_like(u10, wi.K_KIN_18O_SMOOTH), (0.000285 * u10 + 0.00082).clamp(0.0028, 0.012))
    for q0, q1, a, k in ((c["q_n_18o"], iso.q_n_18o, a18, k18), (c["q_n_hdo"], iso.q_n_hdo, ad, 0.88 * k18)):
        r_evap = (1.0 / a - h * q1[0] / q[0]) / (1.0 - h).clamp(min=0.06) * (1.0 - k)
        gained = ((q1 - q0) * dm).sum(0)
        assert (gained - r_evap * c["evap"] * dt).abs().max() < 1.0e-9  # [kg m^-2]


def test_ocean_humidity_is_the_ratio_that_drives_bulk_evaporation() -> None:
    from aoba import constants as C
    from aoba.thermodynamics import esat_liquid

    t_ocn = torch.tensor([300.0, 271.35], dtype=torch.float64)
    t_air = torch.tensor([300.0, 253.15], dtype=torch.float64)  # the second column is a cold-air outbreak
    p0, rho = torch.full((2,), 9.95e4, dtype=torch.float64), torch.full((2,), 1.2, dtype=torch.float64)
    dz = torch.full((2,), 80.0, dtype=torch.float64)
    ps = p0 + 0.5 * C.GRAVITY * rho * dz
    q_s = 0.98 * C.EPS_WATER * esat_liquid(t_ocn) / (ps - esat_liquid(t_ocn))
    q_air = 0.7 * C.EPS_WATER * esat_liquid(t_air) / (p0 - esat_liquid(t_air))
    h = wi.ocean_surface_humidity(q_air, t_ocn, p0, rho, dz)
    assert torch.allclose(h, q_air / q_s, rtol=1.0e-3)
    assert 0.68 < float(h[0]) < 0.75 and float(h[1]) < 0.25  # air RH is 0.7 in both columns


def test_ocean_humidity_leaves_land_unchanged_and_raises_dexcess() -> None:
    c = _columns(128, seed=11)
    c["rain"], c["snow"] = torch.zeros_like(c["rain"]), torch.zeros_like(c["snow"])
    c["rh"] = torch.full_like(c["rh"], 0.7)
    land, ocean = _run(c, SURF_LAND), _run(c)
    c["h_ocn"] = torch.full_like(c["rh"], 0.35)
    land_h, ocean_h = _run(c, SURF_LAND), _run(c)
    assert torch.equal(land.q_n_18o, land_h.q_n_18o) and torch.equal(land.q_n_hdo, land_h.q_n_hdo)
    dex = lambda s: 1000.0 * (s.q_n_hdo[0] / c["q_n"][0] - 8.0 * s.q_n_18o[0] / c["q_n"][0] + 7.0)  # noqa: E731
    assert float((dex(ocean_h) - dex(ocean)).mean()) > 0.0


def test_unit_ratio_is_preserved_without_fractionation(monkeypatch: pytest.MonkeyPatch) -> None:
    def ones(t: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return (torch.ones_like(t),) * 4

    monkeypatch.setattr(wi, "equilibrium_fractionation_factors", ones)
    for name in ("K_KIN_18O_SMOOTH", "K_KIN_18O_SOIL", "K_KIN_D_OVER_18"):
        monkeypatch.setattr(wi, name, 0.0)
    for name in ("KAPPA_DROP_18O", "KAPPA_DROP_HDO"):
        monkeypatch.setattr(wi, name, 1.0)
    c = _columns(256, seed=3)
    c["u10"] = torch.full_like(c["u10"], 5.0)
    c["q_n_18o"], c["q_n_hdo"] = c["qn_old"].clone(), c["qn_old"].clone()
    c["mix_m"] = _exchange(c)
    iso = _run(c)
    assert (iso.q_n_18o / c["q_n"] - 1.0).abs().max() < 1.0e-9
    assert (iso.q_n_hdo / c["q_n"] - 1.0).abs().max() < 1.0e-9


def test_turbulent_exchange_reproduces_mynn_mixing_of_a_tracer(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without sources or phase change, isotopes must follow exactly the tracer that MYNN itself would diffuse."""
    import aoba.turbulence as tb

    monkeypatch.setattr(tb, "can_use_crm_metal", lambda *a, **k: False)
    c = _columns(64, seed=13)
    nc, zero = 64, torch.zeros(64, dtype=torch.float64)
    dz = c["dz_c"] * 0.1  # 70 m layers so that the boundary layer mixes strongly
    z_w = torch.cat([torch.zeros(1, nc, dtype=torch.float64), torch.cumsum(dz, 0)], 0)
    z_c = 0.5 * (z_w[1:] + z_w[:-1])
    q0, q18 = c["qn_old"], c["q_n_18o"]
    theta_m = (300.0 + 2.0e-3 * z_c) * (1.0 + 1.6078 * q0)
    wind = 4.0 * torch.log1p(z_c / 0.1)
    kw = dict(
        rho_d=c["rho_d"], u=wind, v=0.2 * wind, theta_m_c=theta_m, q_c=0.0 * q0, q_i=0.0 * q0,
        qke=torch.full_like(q0, 2.0), z_c=z_c, z_w=z_w, dz_c=dz, u_star=zero + 0.4, sfc_buoy_flux=zero + 3.0e-3,
        tau_x_sfc=zero - 0.1, tau_y_sfc=zero, shf_sfc=zero + 50.0, evap_sfc=zero, dt=720.0,
        return_hydrometeors=True, do_sat_adj=False,
    )
    res = tb.step_mynn_level25(q_n=q0, q_v=q0, **kw)
    k_h, q1 = res[6], res[7]
    assert float(k_h.max()) > 10.0 and float((q1 / q0 - 1.0).abs().max()) > 0.05

    # Reference: diffuse the heavy vapor with the same K_h and discretization (dense backward Euler)
    cf = 720.0 * 0.5 * (c["rho_d"][1:] + c["rho_d"][:-1]) * k_h / (z_c[1:] - z_c[:-1])
    m = c["rho_d"] * dz
    a = torch.diag_embed(m.T.clone())
    for k in range(NZ - 1):
        a[:, k, k] += cf[k]; a[:, k + 1, k + 1] += cf[k]
        a[:, k, k + 1] -= cf[k]; a[:, k + 1, k] -= cf[k]
    ref = torch.linalg.solve(a, (m * q18).T.unsqueeze(-1)).squeeze(-1).T
    assert (torch.linalg.solve(a, (m * q0).T.unsqueeze(-1)).squeeze(-1).T / q1 - 1.0).abs().max() < 1.0e-9

    iso = wi.init_water_isotope_state(q0)
    iso.q_n_18o = q18.clone()
    wi.step_water_isotopes(
        iso, q1, c["temp_c"], c["rho_d"], dz, torch.full((nc,), SURF_OCEAN), c["t_sfc"], zero, zero, zero, 720.0,
        qn_old=q0, mix_m=wi.turbulent_exchange_mass(k_h, q1, c["rho_d"], z_c, 720.0),
    )
    assert (iso.q_n_18o / ref - 1.0).abs().max() < 1.0e-6


def test_ratios_stay_positive_and_moderate_for_random_columns() -> None:
    c = _columns(2048, seed=5)
    c["evap"] = c["evap"] - 2.0e-5  # includes dew
    for surf in (SURF_OCEAN, SURF_LAND):
        iso = _run(c, surf)
        r18, rd = iso.q_n_18o / c["q_n"], iso.q_n_hdo / c["q_n"]
        assert 0.85 < float(r18.min()) and float(r18.max()) < 1.03
        assert 0.3 < float(rd.min()) and float(rd.max()) < 1.2


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="needs a GPU")
@pytest.mark.parametrize("surf", [SURF_OCEAN, SURF_LAND])
@pytest.mark.parametrize("with_old", [True, False])
@pytest.mark.parametrize("with_new", [True, False])
def test_gpu_kernel_matches_pytorch(surf: int, with_old: bool, with_new: bool) -> None:
    from aoba.kernels import can_use_crm_metal

    dev = "cuda" if torch.cuda.is_available() else "mps"
    c = _columns(512, dtype=torch.float32, seed=7)
    c["evap"] = c["evap"] - 2.0e-5
    if not can_use_crm_metal(c["q_n"].to(dev)):
        pytest.skip("GPU kernels unavailable")
    if not with_old:
        c["q_n"] = c["qn_old"].clone()
    mix = _exchange(c)
    ref, gpu = wi.init_water_isotope_state(c["q_n"]), wi.init_water_isotope_state(c["q_n"].to(dev))
    for iso, d in ((ref, "cpu"), (gpu, dev)):
        x = {k: v.to(d) for k, v in c.items()}
        iso.q_n_18o, iso.q_n_hdo = x["q_n_18o"].clone(), x["q_n_hdo"].clone()
        wi.step_water_isotopes(
            iso, x["q_n"], x["temp_c"], x["rho_d"], x["dz_c"], torch.full((512,), surf, dtype=torch.int32, device=d),
            x["t_sfc"], x["evap"], x["rain"], x["snow"], 720.0, rh_sfc=x["rh"], u10_cell=x["u10"], lai_cell=x["lai"],
            qn_old=x["qn_old"] if with_old else None, h_ocn=0.55 * x["rh"] if with_new else None,
            mix_m=mix.to(x["rh"]) if with_new else None,
        )
    assert (1000.0 * (gpu.q_n_18o.cpu() - ref.q_n_18o) / c["q_n"]).abs().max() < 0.01
    assert (1000.0 * (gpu.q_n_hdo.cpu() - ref.q_n_hdo) / c["q_n"]).abs().max() < 0.02
    assert (gpu.d18o_precip_permil.cpu() - ref.d18o_precip_permil).abs().max() < 0.01
    assert (gpu.dd_precip_permil.cpu() - ref.dd_precip_permil).abs().max() < 0.05
    assert (gpu.d18o_snow_permil.cpu() - ref.d18o_snow_permil).abs().max() < 0.01


def test_raindrop_exchange_cannot_drive_a_depleted_layer_negative() -> None:
    nc, f64 = 20000, torch.float64
    g = torch.Generator().manual_seed(4)
    u = lambda *s: torch.rand(*s, generator=g, dtype=f64)  # noqa: E731
    dz = torch.full((12, nc), 250.0, dtype=f64)
    q = 10.0 ** (-5.0 + 3.0 * u(nc)) * torch.exp(-(torch.cumsum(dz, 0) - 125.0) / 2000.0)
    ratio, rho, zero = 0.02 + 0.88 * u(12, nc), torch.full_like(q, 1.2), torch.zeros(nc, dtype=f64)
    iso = wi.init_water_isotope_state(q)
    iso.q_n_hdo, iso.q_n_18o = q * ratio, q * ratio**0.125
    rain = 60.0 / 86400.0 * u(nc)
    wi.step_water_isotopes(
        iso, q, (268.0 + 15.0 * u(nc)).expand(12, nc).clone(), rho, dz, torch.full((nc,), SURF_OCEAN), zero + 275.0,
        zero, rain, zero, 720.0, rh_sfc=0.2 + 0.7 * u(nc), u10_cell=10.0 * u(nc), qn_old=q,
    )
    assert float((iso.q_n_hdo / q).min()) > 0.0 and float((iso.q_n_18o / q).min()) > 0.0


def test_ratio_limiter_is_bounded_and_conserves_every_column() -> None:
    from aoba.scvt_dynamics import limit_tracer_ratio_caas
    from aoba.scvt_mesh import build_scvt_mesh

    mesh = build_scvt_mesh(2, device="cpu", use_earth2014=False)
    nc = int(mesh.area_cell.shape[0])
    g = torch.Generator().manual_seed(1)
    u = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)  # noqa: E731
    ref_prev = 10.0 ** (-2.0 - 3.0 * u(NZ, nc))
    r_prev = 0.97 + 0.02 * u(2, NZ, nc)
    ref = ref_prev * (0.9 + 0.2 * u(NZ, nc))
    mass = 100.0 + 700.0 * u(NZ, nc)

    # A uniform ratio passes through untouched
    out = limit_tracer_ratio_caas(mesh, 0.98 * ref.expand(2, -1, -1), ref, 0.98 * ref_prev.expand(2, -1, -1), ref_prev, mass)
    assert (out / ref - 0.98).abs().max() < 1.0e-12

    # Limiter noise in the driest cells is removed without changing any column inventory
    noise = torch.where(ref < 1.0e-4, 0.3 * (u(2, NZ, nc) - 0.5), torch.zeros(2, NZ, nc, dtype=torch.float64))
    raw = (r_prev + noise) * ref
    out = limit_tracer_ratio_caas(mesh, raw, ref, r_prev * ref_prev, ref_prev, mass)
    ratio = out / ref
    assert 0.97 - 1.0e-9 < float(ratio.min()) and float(ratio.max()) < 0.99 + 1.0e-9
    col_raw, col_out = (raw * mass).sum(1), (out * mass).sum(1)
    assert ((col_out - col_raw) / col_raw).abs().max() < 1.0e-12

    # Columns that lost more than the limiter can return stay positive and still conserve mass
    r_low = torch.full((2, NZ, nc), 0.9, dtype=torch.float64)
    r_low[:, :2] = 0.02  # only the layers next to these have any room left to give mass back
    raw = 0.5 * r_low * ref
    out = limit_tracer_ratio_caas(mesh, raw, ref, r_low * ref_prev, ref_prev, mass)
    col_raw, col_out = (raw * mass).sum(1), (out * mass).sum(1)
    assert float(out.min()) > 0.0 and ((col_out - col_raw) / col_raw).abs().max() < 1.0e-12


    # A sparse carrier (precipitation): bounds stay strict everywhere, and what does not fit is handed back
    ref_prev = torch.where(u(NZ, nc) < 0.1, 1.0e-6 * u(NZ, nc), torch.zeros(NZ, nc, dtype=torch.float64))
    ref = ref_prev + torch.where(u(NZ, nc) < 0.3, 1.0e-8 * u(NZ, nc), torch.zeros(NZ, nc, dtype=torch.float64))
    raw = r_prev * ref * (4.0 * u(2, NZ, nc))
    fill = torch.full((2, NZ, nc), 0.975, dtype=torch.float64)
    out, left = limit_tracer_ratio_caas(mesh, raw, ref, r_prev * ref_prev, ref_prev, mass, r_fill=fill)
    wet = (ref > 0.0).expand(2, -1, -1)
    ratio = (out / ref.clamp(min=1.0e-30))[wet]
    assert 0.97 - 1.0e-9 < float(ratio.min()) and float(ratio.max()) < 0.99 + 1.0e-9 and float(left.abs().max()) > 0.0
    assert (out[~wet] == 0.0).all()
    assert ((out * mass).sum(1) + left - (raw * mass).sum(1)).abs().max() < 1.0e-15


@pytest.mark.parametrize("dev", ["mps", "cuda"])
def test_caas_ratio_limit_gpu_parity(dev: str) -> None:
    """Verify fused GPU `scvt_caas_ratio_limit` matches CPU reference for both `r_fill=None` and `r_fill!=None`."""
    from aoba.scvt_dynamics import limit_tracer_ratio_caas
    from aoba.scvt_mesh import build_scvt_mesh

    if dev == "mps" and not (hasattr(torch.backends, "mps") and torch.backends.mps.is_available()):
        pytest.skip("needs MPS")
    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    mesh_cpu = build_scvt_mesh(2, device="cpu", use_earth2014=False).to("cpu", dtype=torch.float32)
    mesh_gpu = mesh_cpu.to(dev, dtype=torch.float32)
    nc = int(mesh_cpu.area_cell.shape[0])
    g = torch.Generator().manual_seed(7)
    u = lambda *s: torch.rand(*s, generator=g, dtype=torch.float32)  # noqa: E731
    ref_prev = 10.0 ** (-2.0 - 3.0 * u(NZ, nc))
    r_prev = 0.95 + 0.05 * u(2, NZ, nc)
    ref = ref_prev * (0.85 + 0.3 * u(NZ, nc))
    mass = 100.0 + 700.0 * u(NZ, nc)
    noise = torch.where(ref < 5.0e-4, 0.3 * (u(2, NZ, nc) - 0.5), torch.zeros(2, NZ, nc))
    raw = (r_prev + noise) * ref
    q_ip = r_prev * ref_prev

    out_c = limit_tracer_ratio_caas(mesh_cpu, raw, ref, q_ip, ref_prev, mass)
    out_g = limit_tracer_ratio_caas(mesh_gpu, raw.to(dev), ref.to(dev), q_ip.to(dev), ref_prev.to(dev), mass.to(dev)).cpu()
    torch.testing.assert_close(out_g, out_c, atol=1.0e-5, rtol=1.0e-4)
    col_raw, col_g = (raw * mass).double().sum(1), (out_g * mass).double().sum(1)
    assert float(((col_g - col_raw) / col_raw).abs().max()) < 1.0e-5

    fill = torch.full((2, NZ, nc), 0.975, dtype=torch.float32)
    ref_sp_p = torch.where(u(NZ, nc) < 0.15, 1.0e-6 * u(NZ, nc), torch.zeros(NZ, nc))
    ref_sp = ref_sp_p + torch.where(u(NZ, nc) < 0.3, 1.0e-8 * u(NZ, nc), torch.zeros(NZ, nc))
    raw_sp = r_prev * ref_sp * (4.0 * u(2, NZ, nc))
    q_ip_sp = r_prev * ref_sp_p
    oc, lc = limit_tracer_ratio_caas(mesh_cpu, raw_sp, ref_sp, q_ip_sp, ref_sp_p, mass, r_fill=fill)
    og, lg = limit_tracer_ratio_caas(
        mesh_gpu, raw_sp.to(dev), ref_sp.to(dev), q_ip_sp.to(dev), ref_sp_p.to(dev), mass.to(dev), r_fill=fill.to(dev)
    )
    torch.testing.assert_close(og.cpu(), oc, atol=1.0e-5, rtol=1.0e-4)
    torch.testing.assert_close(lg.cpu(), lc, atol=1.0e-5, rtol=1.0e-4)


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_water_moved_by_the_horizontal_filter_takes_its_isotopes_along(dev: str) -> None:
    """Global isotope mass is conserved, ratios stay within those of the neighbors, and the companion follows `q_n`."""
    from types import SimpleNamespace

    from aoba.scvt_dynamics import _neighbor_cells, apply_scvt_monotone_qn_hyper6
    from aoba.scvt_mesh import build_scvt_mesh

    if dev == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs a GPU")
    dtype = torch.float64 if dev == "cpu" else torch.float32
    mesh = build_scvt_mesh(3, device="cpu", use_earth2014=False).to("cpu", dtype=dtype)
    nc = int(mesh.area_cell.shape[0])
    g = torch.Generator().manual_seed(3)
    u = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64).to(dtype)  # noqa: E731
    q = 10.0 ** (-6.0 + 4.0 * u(NZ, nc))  # two-grid noise over four decades: the filter acts on most cells
    r18, rd = 0.95 + 0.05 * u(NZ, nc), 0.3 + 0.8 * u(NZ, nc)
    rho, dz = 0.2 + u(NZ, nc), 200.0 + 600.0 * u(NZ, nc)
    before = [r18 * q, rd * q, q.clone(), 0.9 * q]
    mesh_d = mesh.to(dev, dtype=dtype)
    tr = [t.to(dev).contiguous() for t in before]
    st = SimpleNamespace(q_n=q.to(dev).clone(), rho_d=rho.to(dev), dz_c=dz.to(dev))
    for _ in range(3):
        apply_scvt_monotone_qn_hyper6(st, mesh_d, dt=720.0, tracers=tr)
    q_1, tr = st.q_n.cpu(), [t.cpu() for t in tr]
    tol = 1.0e-12 if dev == "cpu" else 3.0e-6
    m = (rho * dz * mesh.area_cell).double()
    assert float((((q_1 - q) * rho * dz).sum(0) / (q * rho * dz).sum(0)).abs().median()) > 1.0e-3  # water did change columns
    for t0, t1 in zip(before, tr):
        assert abs(float((t1.double() * m).sum() / (t0.double() * m).sum()) - 1.0) < tol
    assert float((tr[2] / q_1 - 1.0).abs().max()) < 10.0 * tol and float((tr[3] / q_1 - 0.9).abs().max()) < 10.0 * tol
    nbr = _neighbor_cells(mesh)
    for r0, t1 in ((r18, tr[0]), (rd, tr[1])):
        lo, hi = r0, r0
        for _ in range(3):
            lo, hi = torch.minimum(lo, lo[:, nbr].amin(-1)), torch.maximum(hi, hi[:, nbr].amax(-1))
        r1 = t1 / q_1
        assert float((lo - r1).max()) < 10.0 * tol and float((r1 - hi).max()) < 10.0 * tol


def test_precip_weighted_monthly_means() -> None:
    """Summed steps give sum(P delta)/sum(P): wet steps dominate, dry-step values are ignored, dry cells are NaN."""
    iso = wi.init_water_isotope_state(torch.ones((2, 3), dtype=torch.float64))
    d18 = torch.tensor([[-4.0, -30.0, -5.0], [-20.0, -10.0, -5.0], [99.0, 99.0, 99.0]], dtype=torch.float64)
    dd = 8.0 * d18 + torch.tensor([[10.0], [20.0], [0.0]], dtype=torch.float64)
    p = torch.tensor([[3.0e-4, 1.0e-5, 0.0], [1.0e-4, 1.0e-5, 0.0], [0.0, 1.0e-9, 0.0]], dtype=torch.float64)
    sums: dict[str, torch.Tensor] = {}
    for k in range(3):
        iso.d18o_precip_permil, iso.dd_precip_permil = d18[k], dd[k]
        for name, v in wi.precip_isotope_step_terms(iso, p[k]).items():
            sums[name] = sums.get(name, 0.0) + v
    out = wi.precip_weighted_isotope_means(sums, 3)
    f64 = lambda *v: torch.tensor(v, dtype=torch.float64)  # noqa: E731
    torch.testing.assert_close(out["d18o_precip_pw_permil"][:2], f64(-8.0, -20.0))
    torch.testing.assert_close(out["dexcess_precip_pw_permil"][:2], f64(12.5, 15.0))
    torch.testing.assert_close(out["precip_iso_mm_day"], f64(4.0e-4, 2.0e-5, 0.0) * 86400.0 / 3.0)
    assert torch.isnan(out["d18o_precip_pw_permil"][2]) and torch.isnan(out["dd_precip_pw_permil"][2])


# --- Isotopes carried by the host closure's own convection, condensation and rain (`water_flux`) ---


def _closure(nc: int, dtype: torch.dtype = torch.float64, dev: str = "cpu", seed: int = 0, want_flux: bool = True, q_p: float = 2.0e-4):
    """Run the real host closure on random moist columns; returns its inputs and outputs."""
    from aoba import constants as C
    from aoba.crm_self_distill import apply_exact_conservation_closure

    g = torch.Generator().manual_seed(seed)
    u = lambda *s: torch.rand(*s, generator=g, dtype=torch.float64)  # noqa: E731
    nz = 40
    dz = (60.0 * 1.075 ** torch.arange(nz, dtype=torch.float64)).clamp(max=900.0).unsqueeze(1).expand(nz, nc).clone()
    z = torch.cumsum(dz, 0) - 0.5 * dz
    t0 = 303.0 - 35.0 * u(nc) ** 2
    temp = torch.clamp(t0 - (5.5 + 3.0 * u(nc)) * 1.0e-3 * z, min=195.0)
    pres = 1.0e5 * torch.exp(-z / 7900.0)
    qs = 0.622 * 611.2 * torch.exp(17.67 * (temp - 273.15) / (temp - 29.65)) / pres
    qv = qs * (0.95 - 0.5 * u(nc) * (z / 12000.0).clamp(max=1.0)) * (0.9 + 0.12 * u(nz, nc))
    qc, qi = 2.0e-4 * (u(nz, nc) - 0.7).clamp(min=0.0) * (temp > 255.0), 5.0e-5 * (u(nz, nc) - 0.6).clamp(min=0.0) * (temp < 265.0)
    exner = (pres / C.P_REF) ** C.KAPPA_D
    f = dict(
        raw_prof=3.0 * torch.randn(nc, 11, nz, generator=g, dtype=torch.float64), raw_scal=torch.randn(nc, 3, generator=g, dtype=torch.float64),
        rho_d=pres / (287.05 * temp), dz_c=dz, exner=exner, temp_sfc=temp[0], thm_post_ls=temp / exner * (1.0 + C.RV_OVER_RD * qv),
        qn_post_ls=qv + qc + qi, qp_pre=q_p * u(nz, nc) ** 4, qc_pre=qc, qi_pre=qi, u_pre=0.0 * qv, v_pre=0.0 * qv,
    )
    f["raw_prof"][:, 1] += 3.0
    for k in ("shf", "evap", "tau_x", "tau_y"):
        f[k] = torch.zeros(nc, dtype=torch.float64)
    f = {k: v.to(dtype=dtype, device=dev) for k, v in f.items()}
    return f, apply_exact_conservation_closure(**f, dt=720.0, want_flux=want_flux)


def _conv_args(f: dict[str, torch.Tensor], out: dict[str, torch.Tensor], r18=0.985, rd=0.89, seed: int = 1) -> list:
    g = torch.Generator().manual_seed(seed)
    qn0 = out["water_flux"][0]
    noise = (0.03 * (torch.rand(qn0.shape, generator=g, dtype=torch.float64) - 0.5)).to(qn0)
    z0 = torch.zeros_like(qn0[0])
    return [
        qn0 * (r18 + noise), qn0 * (rd + 7.0 * noise), z0, z0, z0, z0, z0,
        out["q_n"], f["rho_d"], f["dz_c"], out["precip_rain"], out["precip_snow"], out["water_flux"], 720.0,
    ]


def test_closure_water_fluxes_rebuild_the_host_water() -> None:
    """The exported fluxes must give the host's own vapor and precipitation, otherwise isotopes follow other water."""
    f, out = _closure(512)
    q_tot, m, w, _, dqo, _, q_cond, q_out, p_fall, ev, _, _, m_sed_i, m_sed_p, dm_melt_i = out["water_flux"].unbind(0)
    dm = f["rho_d"] * f["dz_c"]
    assert float(m.max()) > 10.0 and float((m * dqo).sum(0).max()) > 1.0e-3  # the plume is active [kg m^-2]
    q, qu = q_tot.clone(), torch.zeros_like(q_tot[0])
    for k in range(q.shape[0] - 1):
        mix = w[k] * qu + (1.0 - w[k]) * q_tot[k]
        qu = mix - dqo[k]
        q[k] -= m[k] * (mix - q_tot[k + 1]) / dm[k]
        q[k + 1] += m[k] * (qu - q_tot[k + 1]) / dm[k + 1]
    m_sed_in = torch.cat([m_sed_i[1:], torch.zeros_like(m_sed_i[:1])], dim=0)
    # Exact column water balance across settling, sublimation, melting-ice-to-rain, and precipitation evaporation:
    cld_stay = (q_cond - q_out) * dm + m_sed_in - m_sed_i - dm_melt_i
    v_plus_cld = (q - q_cond) * dm + cld_stay + ev * dm
    assert (v_plus_cld - out["q_n"] * dm).abs().max() < 1.0e-10
    precip = ((p_fall + dm_melt_i - ev * dm).sum(0) + m_sed_i[0]) / 720.0
    assert (precip - out["precip_rain"] - out["precip_snow"]).abs().max() < 1.0e-12
    assert float(m_sed_i[0].min()) >= 0.0
    assert float(m_sed_p[0].abs().max()) == 0.0
    assert ((out["q_c"] + out["q_i"]) * dm - cld_stay).max() < 1.0e-12


def test_convective_step_closes_the_isotope_budget() -> None:
    """Vapor and cloud together lose exactly what precipitation carries to the ground."""
    f, out = _closure(512, seed=2, q_p=0.0)
    wf = out["water_flux"]
    dm = f["rho_d"] * f["dz_c"]
    # Nothing stays in suspended precipitation (see `test_suspended_precipitation_closes_the_isotope_budget`)
    wf[8] = wf[7] * dm
    wf[8, 1:] += wf[1, :-1] * wf[4, :-1]
    fall = torch.flip(torch.cumsum(torch.flip(wf[8], [0]), 0), [0])
    assert (fall - torch.flip(torch.cumsum(torch.flip(wf[9] * dm, [0]), 0), [0]) > -1.0e-9).all()
    a = _conv_args(f, out)
    q18, qd, d18, dd, *_ = wi._step_convective_isotopes_core(*a)
    p = (wf[8] + wf[14] - wf[9] * dm).sum(0) + wf[12, 0]
    wet = (out["precip_rain"] + out["precip_snow"]) > 1.0e-8
    assert int(wet.sum()) > 100
    assert float(((out["q_c"] + out["q_i"]) * dm).sum(0).max()) > 0.05
    for q0, q1, d in ((a[0], q18, d18), (a[1], qd, dd)):
        lost = ((q0 - q1) * dm).sum(0)
        assert (lost - p * (1.0 + 1.0e-3 * d))[wet].abs().max() < 1.0e-9  # [kg m^-2]


def test_convective_step_preserves_unit_ratio_without_fractionation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wi, "equilibrium_fractionation_factors", lambda t: (torch.ones_like(t),) * 4)
    for name in ("KAPPA_DROP_18O", "KAPPA_DROP_HDO"):
        monkeypatch.setattr(wi, name, 1.0)
    f, out = _closure(512, seed=3)
    a = _conv_args(f, out)
    a[0] = a[1] = out["water_flux"][0]
    q18, _, d18, *_ = wi._step_convective_isotopes_core(*a)
    assert (q18 - out["q_n"]).abs().max() < 1.0e-12 and d18.abs().max() < 1.0e-8


def test_phase_changes_inside_a_layer_do_not_enrich_it() -> None:
    """All vapor condenses and subliming snow refills it, step after step: the layer's water must keep its ratio."""
    nz, dm, t = 3, 300.0, 208.0
    one = torch.ones(nz, 1, dtype=torch.float64)
    z0 = torch.zeros(1, dtype=torch.float64)
    qn = 1.48e-5 * one
    iso = wi.init_water_isotope_state(qn)
    wf = torch.zeros(11, nz, 1, dtype=torch.float64)
    wf[0], wf[5], wf[10] = qn, t, t
    wf[6], wf[7], wf[8], wf[9] = qn, 9.0e-7, 9.0e-7 * dm, 9.0e-7
    for _ in range(200):
        wi.step_water_isotopes(
            iso, qn, t * one, 0.3 * one, dm / 0.3 * one, torch.ones(1, dtype=torch.long), t + z0, z0, z0, z0, 720.0,
            qn_old=qn, water_flux=wf,
        )
    assert (iso.q_n_18o / qn - 0.988).abs().max() < 1.0e-8 and (iso.q_n_hdo / qn - 0.914).abs().max() < 1.0e-8


def test_convective_ratios_stay_positive_and_moderate() -> None:
    f, out = _closure(4096, seed=4, q_p=0.0)
    a = _conv_args(f, out)
    q18, qd, d18, *_ = wi._step_convective_isotopes_core(*a)
    wet = out["q_n"] > 1.0e-9
    r18, rd = (q18 / out["q_n"])[wet], (qd / out["q_n"])[wet]
    # Nothing can be heavier than condensate formed from the heaviest vapor (snow may sublimate entirely in a dry layer)
    a18, ad, _, _ = wi.equilibrium_fractionation_factors(out["water_flux"][10])
    qn0 = out["water_flux"][0]
    assert 0.80 < float(r18.min()) and float(r18.max()) < float(a18.max() * (a[0] / qn0).max())
    assert 0.1 < float(rd.min()) and float(rd.max()) < float(ad.max() * (a[1] / qn0).max())


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="needs a GPU")
def test_gpu_closure_fluxes_and_convective_kernel_match_pytorch(monkeypatch: pytest.MonkeyPatch) -> None:
    from aoba.kernels import can_use_crm_metal, dispatch_water_isotopes_conv_metal

    dev = "cuda" if torch.cuda.is_available() else "mps"
    if not can_use_crm_metal(torch.ones(40, 8, device=dev)):
        pytest.skip("GPU kernels unavailable")
    f, ref = _closure(1024, torch.float32, seed=5)
    fg, gpu = _closure(1024, torch.float32, dev, seed=5)
    _, off = _closure(1024, torch.float32, dev, seed=5, want_flux=False)
    for k, v in off.items():
        assert torch.equal(v, gpu[k]), k  # exporting fluxes changes nothing in the host
    for i, name in enumerate(wi.WATER_FLUX_PLANES):
        x, y = ref["water_flux"][i], gpu["water_flux"][i].cpu()
        assert (x - y).abs().max() < 2.0e-3 * max(float(x.abs().max()), 1.0e-9), name
    # Same fluxes into both versions of the isotope step
    a = _conv_args(f, ref)
    out_c = wi._step_convective_isotopes_core(*a)
    out_g = [x.cpu() for x in dispatch_water_isotopes_conv_metal(*[x.to(dev) if torch.is_tensor(x) else x for x in a])]
    wet = ref["q_n"] > 1.0e-7
    for i, tol in ((0, 0.02), (1, 0.05)):
        assert (1000.0 * (out_g[i] - out_c[i]) / ref["q_n"])[wet].abs().max() < tol
    for i, tol in ((2, 0.02), (3, 0.1), (5, 0.02), (6, 0.1)):
        assert (out_g[i] - out_c[i]).abs().max() < tol


# --- Temperature of evaporating raindrops ---


def _rho_sat(t: torch.Tensor) -> torch.Tensor:
    from aoba import constants as C
    from aoba.thermodynamics import esat_liquid

    return esat_liquid(t) / (C.R_V * t)


def _rain_layer(rh: float, evap_frac: float, t: float = 298.15, p: float = 1.0, rho: float = 1.0, dz: float = 500.0):
    """Arguments of one convective step in which rain `p` [kg m^-2] falls through one layer of humidity `rh`."""
    one = torch.ones(2, 1, dtype=torch.float64)
    z0 = torch.zeros(1, dtype=torch.float64)
    qv = float(rh * _rho_sat(torch.tensor(t, dtype=torch.float64))) / rho
    e = evap_frac * p / (rho * dz)
    wf = torch.zeros(11, 2, 1, dtype=torch.float64)
    wf[0], wf[5], wf[10] = qv, t, t
    wf[0, 1] += p / (rho * dz)  # the cloud of the upper layer falls out completely
    wf[6, 1] = wf[7, 1] = p / (rho * dz)
    wf[8, 1], wf[9, 0] = p, e
    q_n = qv * one
    q_n[0] += e
    rain = z0 + p * (1.0 - evap_frac) / 720.0
    return wf, q_n, rho * one, dz * one, rain, z0


def test_drop_surface_is_in_heat_balance_and_as_warm_as_saturated_air() -> None:
    from aoba import constants as C

    t = torch.linspace(240.0, 315.0, 76, dtype=torch.float64).unsqueeze(1)
    rh = torch.linspace(0.0, 1.2, 121, dtype=torch.float64).unsqueeze(0)
    rs = _rho_sat(t)
    ts, omh = wi.evaporating_drop_surface(t.expand(76, 121), rs * rh, torch.full((76, 121), 1.1, dtype=torch.float64))
    rv = torch.minimum(rs * rh, rs)
    pres = (1.1 * C.R_D + rv * C.R_V) * t
    heat = (0.024 + 7.5e-5 * (t - C.T_FREEZE)) * (t - ts)
    vapor = C.L_V0 * 2.11e-5 * (t / C.T_FREEZE) ** 1.94 * (101325.0 / pres) * (_rho_sat(ts) - rv)
    assert (heat - vapor).abs().max() < 2.0e-4 * heat.max()  # about 1 mK, in dry air of 42 degC
    wet = rh.squeeze(0) >= 1.0
    assert torch.equal(ts[:, wet], t.expand(76, 121)[:, wet]) and (omh[:, wet] == wi.ONE_MINUS_H_DROP_MIN).all()
    assert (ts[:, ~wet] < t).all() and (ts[:, 1:] >= ts[:, :-1]).all()
    assert (omh <= 1.0 - rh.clamp(max=1.0) + wi.ONE_MINUS_H_DROP_MIN).all()  # more humid than the air seen at T
    t32, o32 = wi.evaporating_drop_surface(t.float().expand(76, 121), (rs * rh).float(), torch.full((76, 121), 1.1))
    assert (t32 - ts).abs().max() < 2.0e-3 and (o32 - omh).abs().max() < 1.0e-4


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_saturated_air_keeps_rain_and_vapor_in_equilibrium(dev: str) -> None:
    """No drop cooling in saturated air: rain formed in equilibrium with the vapor below falls through it unchanged."""
    from aoba.kernels import can_use_crm_metal, dispatch_water_isotopes_conv_metal

    if dev == "cuda" and not (torch.cuda.is_available() and can_use_crm_metal(torch.ones(2, 8, device=dev))):
        pytest.skip("GPU kernels unavailable")
    wf, q_n, rho, dz, rain, z0 = _rain_layer(1.0, 0.0)
    a18, ad, _, _ = wi.equilibrium_fractionation_factors(wf[10, 1])
    iso = []
    for a, rv in ((a18, 0.988), (ad, 0.914)):
        w = wf[0] * rv
        w[1] += wf[7, 1] * rv * (a - 1.0)
        iso.append(w)
    a = [*iso, z0, z0, z0, z0, z0, q_n, rho, dz, rain, z0, wf]
    if dev == "cpu":
        out = wi._step_convective_isotopes_core(*a, 720.0)
    else:
        out = dispatch_water_isotopes_conv_metal(*[x.float().to(dev) for x in a], 720.0)
    tol = 1.0e-9 if dev == "cpu" else 2.0e-3
    for i, (al, rv) in enumerate(((a18, 0.988), (ad, 0.914))):
        assert abs(float(out[2 + i]) - 1000.0 * (float(al) * rv - 1.0)) < tol
        assert abs(1000.0 * (float(out[i][0] / q_n[0, 0]) - rv)) < tol


@pytest.mark.parametrize("rh", [0.5, 0.8, 0.97])
def test_rain_evaporation_matches_the_drop_diffusion_equations(rh: float, monkeypatch: pytest.MonkeyPatch) -> None:
    """Integrate the diffusive loss of light and heavy water from one drop in air that the rain does not change."""
    monkeypatch.setattr(wi, "RAIN_REEVAP_PREF_KGM2S", 1.0e12)  # without the empirical equilibration
    wf, q_n, rho, dz, rain, z0 = _rain_layer(rh, 0.2, p=1.0e-5)
    rv = (0.988, 0.914)
    r0 = (0.995, 0.96)  # rain leaving the upper layer
    _, _, a18, ad = wi.equilibrium_fractionation_factors(wf[10, 1])
    iso = []
    for a, v, r in zip((a18, ad), rv, r0):
        w = wf[0] * v
        w[1] = (wf[0, 1] - wf[7, 1]) * r / a + wf[7, 1] * r
        iso.append(w)
    out = wi._step_convective_isotopes_core(*iso, z0, z0, z0, z0, z0, q_n, rho, dz, rain, z0, wf, 720.0)
    t = wf[10, 0]
    ts, _ = wi.evaporating_drop_surface(t, rh * _rho_sat(t), rho[0])
    rs, rva = float(_rho_sat(ts)), float(rh * _rho_sat(t))
    _, _, b18, bd = wi.equilibrium_fractionation_factors(ts)
    for i, (al, k) in enumerate(((float(b18), wi.KAPPA_DROP_18O), (float(bd), wi.KAPPA_DROP_HDO))):
        m, mi, n = 1.0, r0[i], 20000
        for _ in range(n):
            dm = 0.2 / n
            mi -= dm * (rs * (mi / m) / al - rva * rv[i]) / (k * (rs - rva))
            m -= dm
        assert abs(float(out[2 + i]) - 1000.0 * (mi / m - 1.0)) < 0.02


# --- Land water stores -------------------------------------------------------------------------------------------------

def _land_host(n_steps: int = 12, nc: int = 240, dev: str = "cpu", seed: int = 3):
    """Run the host surface step over varied land and ice tiles; yield `(LAND_WATER_PLANES, evap, surf_type)` per step."""
    from aoba.surface import SURF_ICESHEET, init_surface_state, land_water_stores, step_surface

    g = torch.Generator().manual_seed(seed)
    u = lambda: torch.rand(nc, generator=g)  # noqa: E731
    surf = torch.full((nc,), SURF_LAND, dtype=torch.int64)
    surf[::8], surf[1::8] = SURF_ICESHEET, SURF_OCEAN
    sfc = init_surface_state(surf.to(dev), t_init=285.0)
    t_air = 250.0 + 55.0 * u()
    sfc.t_soil = (t_air.to(dev) + 2.0).unsqueeze(0).repeat(5, 1)
    sfc.w_liq_soil = (0.03 + 0.40 * torch.rand(5, nc, generator=g)).to(dev)
    sfc.w_ice_soil = torch.zeros_like(sfc.w_liq_soil)
    sfc.swe_land = torch.where(t_air < 275.0, 30.0 * u(), torch.zeros(nc)).to(dev)
    sfc.w_snow_canopy, sfc.w_canopy = torch.zeros(nc, device=dev), torch.zeros(nc, device=dev)
    sfc.w_aquifer_mm = torch.where(surf == SURF_LAND, 4900.0 * u(), torch.zeros(nc)).to(dev)
    sfc.f_org_soil = torch.zeros_like(sfc.w_liq_soil)
    rh = 0.2 + 0.9 * u()
    from aoba.thermodynamics import qsat_mixed

    p1, ps, z = torch.full((nc,), 9.96e4), torch.full((nc,), 1.0e5), torch.full((nc,), 30.0)
    qv = rh * qsat_mixed(t_air, p1)[0]
    wind, sw, mu = 1.0 + 8.0 * u(), 350.0 * u(), torch.full((nc,), 0.5)
    for i in range(n_steps + 1):
        pr = torch.where(u() < 0.4, 3.0e-3 * u() ** 3, torch.zeros(nc))
        warm = (t_air > 273.0).float()
        x = [v.to(dev) for v in (pr * warm, pr * (1.0 - warm))]
        old = land_water_stores(sfc)
        d = step_surface(
            sfc, *[v.to(dev) for v in (wind, 0.3 * wind, t_air, qv, p1, ps, z, 0.3 * sw, 0.2 * sw, 0.3 * sw, 0.2 * sw,
                                       5.67e-8 * 0.8 * t_air**4)], *x, mu.to(dev), 300.0, 720.0, want_land_water=True,
        )
        if i == 0:
            continue  # the random soil profile adjusts and the host clips a few layers at their minimum water
        lw = wi.pack_land_water(
            old, land_water_stores(sfc), *x, d.land_water, d.runoff_sfc, d.runoff_total, d.runoff_ice, 720.0,
        )
        yield lw, d.evap, surf.to(dev), t_air.to(dev), rh.to(dev)


def _land_step(x, lw, evap, surf, t, h, x_p, x_0, kappa=True):
    from aoba.surface import SURF_ICESHEET

    ice = surf == SURF_ICESHEET
    _, _, a, _ = wi.equilibrium_fractionation_factors(t)
    a_e = wi.equilibrium_fractionation_factors(t)[0]
    one = torch.ones_like(a)
    src = wi._land_isotope_sources(
        x, lw, x_p, a if kappa else one, a_e if kappa else one, wi.K_KIN_18O_SOIL if kappa else 0.0, h, evap * 720.0, ice
    )
    x_new, ro, ro_ice = wi._land_isotope_update(x, lw, src, x_0, ice)
    return src, x_new, ro + ro_ice


def test_host_land_budget_is_fully_attributed() -> None:
    """Canopy, snow, soil and transpiration add up to the host's evaporation, and the soil fluxes end in the aquifer."""
    nl = wi.N_LAND_STORES
    for lw, evap, surf, t, h in _land_host():
        lw, evap = lw.double(), evap.double()
        land = surf == SURF_LAND
        w0, w1, f = lw[:nl], lw[nl:2 * nl], lw[2 * nl:]
        src, _, _ = _land_step(torch.zeros_like(w0), lw, evap, surf, t.double(), h.double(), evap * 0.0, evap * 0.0)
        e_known = src["e_can"] + src["e_snw"] + f[4] + f[6:11].sum(0) - f[5]
        assert (e_known - evap * 720.0)[land].abs().max() < 2.0e-3  # [kg m^-2], single-precision host stores
        storage = (w1 - w0).sum(0) - (f[0] + f[1] - evap * 720.0 - f[11] - f[12] - f[13])
        assert storage[land].abs().max() < 3.0e-3


def test_land_stores_close_the_isotope_budget() -> None:
    g = torch.Generator().manual_seed(9)
    nl = wi.N_LAND_STORES
    x = None
    for lw, evap, surf, t, h in _land_host(40):
        lw, evap, t, h = lw.double(), evap.double(), t.double(), h.double()
        nc = evap.shape[0]
        land = surf == SURF_LAND
        # Remove the rounding of the host budget so that isotopes can be checked to double precision
        w0, w1, f = lw[:nl], lw[nl:2 * nl], lw[2 * nl:]
        miss = (w1 - w0).sum(0) - (f[0] + f[1] - evap * 720.0 - f[11] - f[12] - f[13])
        evap = evap - torch.where(land, miss, torch.zeros_like(miss)) / 720.0
        if x is None:
            x = -0.012 - 0.01 * torch.rand(nl, nc, generator=g, dtype=torch.float64)
        x_p = -0.02 + 0.015 * torch.rand(nc, generator=g, dtype=torch.float64)
        x_0 = -0.03 + 0.015 * torch.rand(nc, generator=g, dtype=torch.float64)
        src, x_new, ro = _land_step(x, lw, evap, surf, t, h, x_p, x_0)
        gain = (w1 * x_new - w0 * x).sum(0)
        flux = (f[0] + f[1]) * x_p - (src["s"] - src["b"] * x_0) - ro
        # Water the host evaporates beyond its stores carries the aquifer ratio without being drawn from it
        spare = (evap * 720.0 - (src["e_can"] + src["e_snw"] + f[4] + f[6:11].sum(0) - f[5])) * x[-1]
        assert (gain - flux - spare)[land].abs().max() < 1.0e-4, (gain - flux - spare)[land].abs().max()
        x = x_new
    d18 = 1000.0 * x[:, land]
    assert torch.isfinite(x).all() and d18.max() < 40.0 and d18.min() > -45.0


def test_land_preserves_a_uniform_ratio_without_fractionation() -> None:
    for lw, evap, surf, t, h in _land_host(6):
        one = torch.full_like(evap, -0.015)
        x = one.unsqueeze(0).repeat(wi.N_LAND_STORES, 1)
        src, x_new, _ = _land_step(x, lw, evap, surf, t, h, one, one, kappa=False)
        assert (x_new - x).abs().max() < 1.0e-6
        assert (src["s"] - src["b"] * one - one * evap * 720.0).abs().max() < 1.0e-6


def test_water_that_evaporates_completely_takes_all_its_isotopes() -> None:
    """The last water of a drying top layer leaves with exactly the isotopes it held, whatever the humidity."""
    nl = wi.N_LAND_STORES
    lw = torch.zeros(2 * nl + 14, 3, dtype=torch.float64)
    lw[2], lw[2 * nl + 4] = 2.0, torch.tensor([2.0, 1.0, 0.0], dtype=torch.float64)  # old top layer, soil evaporation
    lw[nl + 2] = lw[2] - lw[2 * nl + 4]
    surf, x = torch.full((3,), SURF_LAND), torch.full((nl, 3), -0.01, dtype=torch.float64)
    t, h, x_0 = (torch.full((3,), v, dtype=torch.float64) for v in (295.0, 0.5, -0.02))
    src, x_new, _ = _land_step(x, lw, lw[2 * nl + 4] / 720.0, surf, t, h, x_0, x_0)
    flux = src["s"] - src["b"] * x_0
    assert flux[0].item() == pytest.approx(2.0 * -0.01, abs=1.0e-12)
    assert flux[1] < 1.0 * -0.01 and x_new[2, 1] > -0.01  # partial evaporation leaves heavier water behind
    assert flux[2] == 0.0 and x_new[2, 2].item() == pytest.approx(-0.01, abs=1.0e-10)


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_land_and_atmosphere_exchange_the_same_isotopes(dtype: torch.dtype) -> None:
    """What the land stores lose by evaporation and dew is exactly what the column gains."""
    nl = wi.N_LAND_STORES
    for lw, evap, surf, t, h in _land_host(4):
        nc = evap.shape[0]
        lw, evap = lw.to(dtype), evap.to(dtype)
        c = _columns(nc, dtype)
        dm = c["rho_d"] * c["dz_c"]
        c["q_n"] = c["qn_old"].clone()
        c["q_n"][0] += evap * 720.0 / dm[0]
        keep = c["q_n"][0] > 0.3 * c["qn_old"][0]
        iso = wi.init_water_isotope_state(c["qn_old"])
        iso.q_n_18o, iso.q_n_hdo = c["q_n_18o"].clone(), c["q_n_hdo"].clone()
        wi.init_land_isotopes(iso, t.to(dtype))
        x0 = iso.x_land_18o.clone()
        zero = torch.zeros_like(evap)
        wi.step_water_isotopes(
            iso, c["q_n"], c["temp_c"], c["rho_d"], c["dz_c"], surf.int(), t.to(dtype), evap, zero, zero, 720.0,
            rh_sfc=c["rh"], u10_cell=c["u10"], lai_cell=c["lai"], qn_old=c["qn_old"], land_water=lw, h_land=h.to(dtype),
        )
        gained = ((iso.q_n_18o - c["q_n_18o"]) * dm).sum(0) - evap * 720.0  # anomaly flux into the column
        x_low = iso.q_n_18o[0] / c["q_n"][0] - 1.0
        _, _, ro = _land_step(x0, lw, evap, surf, t.to(dtype), h.to(dtype), 1.0e-3 * -5.0 + zero, x_low)
        f = lw[2 * nl:]
        lost = -(lw[nl:2 * nl] * iso.x_land_18o - lw[:nl] * x0).sum(0) + (f[0] + f[1]) * -5.0e-3 - ro
        ok = keep & (surf == SURF_LAND)
        assert ok.sum() > 50
        tol = 1.0e-4  # rounding of the host's single-precision stores times the ratio anomaly
        assert (gained - lost)[ok].abs().max() < tol, (gained - lost)[ok].abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_land_isotopes_match_between_gpu_and_cpu() -> None:
    lw, evap, surf, t, h = next(iter(_land_host(1)))
    nc = evap.shape[0]
    c = _columns(nc, torch.float32, seed=2)
    c["q_n"] = c["qn_old"].clone()
    dm0 = (c["rho_d"] * c["dz_c"])[0]
    evap = torch.maximum(evap, -0.2 * c["q_n"][0] * dm0 / 720.0)
    c["q_n"][0] += evap * 720.0 / dm0
    res = []
    for dev in ("cpu", "cuda"):
        x = {k: v.to(dev) for k, v in c.items()}
        iso = wi.init_water_isotope_state(x["qn_old"])
        iso.q_n_18o, iso.q_n_hdo = x["q_n_18o"].clone(), x["q_n_hdo"].clone()
        wi.init_land_isotopes(iso, t.to(dev))
        wi.step_water_isotopes(
            iso, x["q_n"], x["temp_c"], x["rho_d"], x["dz_c"], surf.int().to(dev), t.to(dev), evap.to(dev), x["rain"],
            x["snow"], 720.0, rh_sfc=x["rh"], u10_cell=x["u10"], lai_cell=x["lai"], qn_old=x["qn_old"],
            land_water=lw.to(dev), h_land=h.to(dev),
        )
        res.append(iso)
    a, b = res
    assert (1000.0 * (b.q_n_18o.cpu() - a.q_n_18o) / c["q_n"]).abs().max() < 0.01
    assert (1000.0 * (b.q_n_hdo.cpu() - a.q_n_hdo) / c["q_n"]).abs().max() < 0.05
    assert (1000.0 * (b.x_land_18o.cpu() - a.x_land_18o)).abs().max() < 0.01
    assert (1000.0 * (b.x_land_hdo.cpu() - a.x_land_hdo)).abs().max() < 0.05


# ---------------------------------------------------------------------------
# Lakes, rivers and irrigation
# ---------------------------------------------------------------------------
def _inland_host(n_steps: int = 60, nc: int = 200, dtype: torch.dtype = torch.float64, lakes: bool = True, seed: int = 5):
    """Route runoff through the host's rivers and lakes; yield the land and inland water planes of every step.

    Cells drain to the next one, every tenth cell is sea. A third of the land cells are basins, some of them closed.
    """
    from types import SimpleNamespace

    from aoba.lakes import H_LAKE_MIN_ACTIVE
    from aoba.river_routing import RiverRoutingState, step_river_routing_voronoi

    assert H_LAKE_MIN_ACTIVE > 0.0
    g = torch.Generator().manual_seed(seed)
    u = lambda: torch.rand(nc, generator=g, dtype=dtype)  # noqa: E731
    z = torch.zeros(nc, dtype=dtype)
    sea = torch.arange(nc) % 10 == 9
    area = 1.0e10 * (1.0 + u())
    river = RiverRoutingState(
        downstream_idx=torch.where(sea, torch.arange(nc), torch.arange(nc) + 1), reach_len_m=z + 1.0e5,
        channel_slope=z + 1.0e-3, flow_vel_ms=0.3 + u(), drain_area_m2=area, is_land_river=~sea, storage_kg=z.clone(),
        storage_comp=z.clone(), discharge_m3s=z.clone(), mouth_flux_kgm2s=z.clone(),
    )
    basin = (~sea) & (u() < 0.33) if lakes else torch.zeros(nc, dtype=torch.bool)
    f = torch.where(basin, 0.05 + 0.3 * u(), z)
    cap = torch.where(basin, f * area * (2.0 + 30.0 * u()), z)
    lake = SimpleNamespace(
        f_lake=f, v_cap_m3=cap, v_lake_m3=cap * torch.where(u() < 0.5, 1.0 + z, 0.2 + z), v_lake_comp=z.clone(),
        evap=z.clone(), swe_ice=z.clone(), t_ice=z + 268.0, t_ml=275.0 + 25.0 * u(),
    )
    frozen = ((u() < 0.2) & basin).to(dtype)
    nl = wi.N_LAND_STORES
    for _ in range(n_steps):
        rec: dict[str, torch.Tensor] = {}
        p, lake.evap = 2.0e-4 * u() ** 4, 2.0e-4 * (u() - 0.2)
        w_before = 1000.0 * lake.v_lake_m3 / area
        s_before = river.storage_kg.clone()
        lake.v_lake_m3 = lake.v_lake_m3 + f * (p - lake.evap) * 720.0 * area / 1000.0
        rec.update(wi.lake_water_record(lake, p, f, frozen, area, 720.0))
        run = torch.where(sea, z, 3.0e-4 * u() ** 3)
        mouth = step_river_routing_voronoi(river, run, area, 720.0, lake_state=lake if lakes else None, record=rec)
        rec["irrig_0"], rec["irrig_1"] = (torch.minimum(0.2 * u(), 0.1 * river.storage_kg / area) for _ in range(2))
        river.storage_kg = river.storage_kg - (rec["irrig_0"] + rec["irrig_1"]) * area
        lw = torch.zeros(2 * nl + 14, nc, dtype=dtype)
        lw[nl + 2], lw[nl + 3] = 5.0 + 10.0 * u(), 20.0 + 30.0 * u()
        lw[2 * nl + 11], lw[2 * nl + 12] = 0.6 * run * 720.0, 0.4 * run * 720.0
        yield dict(
            lw=lw, inland=wi.pack_inland_water(rec, area), ds=river.downstream_idx, area=area, sea=sea, mouth=mouth * 720.0,
            lake=(w_before, 1000.0 * lake.v_lake_m3 / area), river=(s_before / area, river.storage_kg / area), f=f,
        )


def _inland_step(h, x_lake, x_river, x_land, x_p, x_ro, x_0, hum, kappa: bool = True):
    inland, lw, nl = h["inland"], h["lw"], wi.N_LAND_STORES
    a_i, _, a_l, _ = wi.equilibrium_fractionation_factors(inland[3])
    one = torch.ones_like(a_l)
    src = wi._lake_isotope_sources(
        x_lake, inland, x_p, a_l if kappa else one, a_i if kappa else one, wi.K_KIN_18O_SMOOTH * kappa * one, hum
    )
    ro = (lw[2 * nl + 11] + lw[2 * nl + 12]) * x_ro
    return src, *wi._inland_isotope_update(x_lake, x_river, x_land, lw, inland, src, x_0, ro, h["ds"])


@pytest.mark.parametrize("lakes", [True, False])
def test_lakes_and_rivers_close_the_isotope_budget(lakes: bool) -> None:
    """Global isotopes of lakes, channels and soil change by rain, evaporation, runoff and what reaches the sea."""
    g = torch.Generator().manual_seed(1)
    x_lake = x_river = x_land = None
    nl = wi.N_LAND_STORES
    for h in _inland_host(lakes=lakes):
        nc = h["area"].shape[0]
        u = lambda: torch.rand(nc, generator=g, dtype=torch.float64)  # noqa: E731
        if x_lake is None:
            x_lake, x_river = torch.stack([-0.02 * u(), 0.0 * u()]), -0.02 * u()
            x_land = -0.02 * torch.rand(nl, nc, generator=g, dtype=torch.float64)
        x_p, x_ro, x_0 = -0.02 * u(), -0.02 * u(), -0.03 + 0.01 * u()
        src, xl, xr, xs = _inland_step(h, x_lake, x_river, x_land, x_p, x_ro, x_0, 0.2 + 0.6 * u())
        inl, a, w_top = h["inland"], h["area"], h["lw"][nl + 2: nl + 4]
        tot = lambda x: (x * a).sum().item()  # noqa: E731
        irr = inl[10:12]
        before = tot(h["lake"][0] * x_lake.sum(0)) + tot(h["river"][0] * x_river) + tot((w_top * x_land[2:4]).sum(0))
        after = tot(h["lake"][1] * xl.sum(0)) + tot(h["river"][1] * xr) + tot(((w_top + irr) * xs[2:4]).sum(0))
        flux = tot(inl[1] * x_p) - tot(src["s"] - src["b"] * x_0) + tot(inl[7] / a * x_ro) - tot(h["mouth"] * xr)
        assert abs(after - before - flux) < 1.0e-10 * a.sum().item()
        x_lake, x_river, x_land = xl, xr, xs
    for x in (x_lake, x_river, x_land):
        assert torch.isfinite(x).all() and x.max() < 0.05 and x.min() > -0.06


def test_lakes_and_rivers_preserve_a_uniform_ratio_without_fractionation() -> None:
    for h in _inland_host(8):
        one = torch.full_like(h["area"], -0.015)
        x_lake, x_land = torch.stack([one, 0.0 * one]), one.unsqueeze(0).repeat(wi.N_LAND_STORES, 1)
        src, xl, xr, xs = _inland_step(h, x_lake, one, x_land, one, one, one, 0.5 + 0.0 * one, kappa=False)
        for x in (xl[0], xr, xs):
            assert (x - one).abs().max() < 1.0e-12
        assert (src["s"] - src["b"] * one - one * h["inland"][2]).abs().max() < 1.0e-12


def test_closed_lake_reaches_the_craig_gordon_steady_state() -> None:
    """A lake fed by rivers that loses water only by evaporation ends where evaporation returns the ratio of the inflow."""
    inland = torch.zeros(len(wi.INLAND_WATER_PLANES), 2, dtype=torch.float64)
    inland[0], inland[2], inland[3] = 500.0 - 2.0, 2.0, 295.0                  # lake water after evaporation [kg m^-2]
    inland[5], inland[12] = torch.tensor([1.0, 0.0]), 1.0
    inland[7] = torch.tensor([2.0, 0.0], dtype=torch.float64)                  # cell 0 is the lake, cell 1 the sea
    lw = torch.zeros(2 * wi.N_LAND_STORES + 14, 2, dtype=torch.float64)
    lw[2 * wi.N_LAND_STORES + 11] = inland[7]
    h = dict(inland=inland, lw=lw, ds=torch.tensor([1, 1]))
    x_in, x_0, hum = (torch.full((2,), v, dtype=torch.float64) for v in (-0.008, -0.018, 0.6))
    x_lake, x_river = torch.zeros(2, 2, dtype=torch.float64), torch.zeros(2, dtype=torch.float64)
    x_land = torch.zeros(wi.N_LAND_STORES, 2, dtype=torch.float64)
    for _ in range(4000):
        _, x_lake, x_river, x_land = _inland_step(h, x_lake, x_river, x_land, x_in, x_in, x_0, hum)
    alpha = wi.equilibrium_fractionation_factors(inland[3])[2][0]
    k = wi.K_KIN_18O_SMOOTH
    r = alpha * ((1.0 - 0.6) * (1.0 + x_in[0]) / (1.0 - k) + 0.6 * (1.0 + x_0[0]))
    # One step replaces 2 of 500 kg m^-2, which shifts the discrete state by up to 2 / 500 of the inflow-lake contrast
    assert (1.0 + x_lake[0, 0]).item() == pytest.approx(r.item(), abs=4.0e-5)
    assert x_lake[0, 0] > x_in[0] + 0.005


def test_deep_lake_keeps_small_changes_in_single_precision() -> None:
    """One step changes a deep lake by less than the spacing of its single-precision ratio; the changes must add up."""
    end = []
    for dtype in (torch.float32, torch.float64):
        inland = torch.zeros(len(wi.INLAND_WATER_PLANES), 1, dtype=dtype)
        inland[0], inland[1], inland[3], inland[12] = 1.0e5, 0.03, 285.0, 1.0e10  # 100 m deep, 3.6 mm per day
        h = dict(inland=inland, lw=torch.zeros(2 * wi.N_LAND_STORES + 14, 1, dtype=dtype), ds=torch.tensor([0]))
        c = lambda v: torch.full((1,), v, dtype=dtype)  # noqa: E731
        x_lake, x_land = torch.stack([c(-0.010), c(0.0)]), torch.zeros(wi.N_LAND_STORES, 1, dtype=dtype)
        for _ in range(5000):
            _, x_lake, _, _ = _inland_step(h, x_lake, c(0.0), x_land, c(-0.012), c(0.0), c(-0.02), c(0.6))
        end.append(x_lake.double().sum().item())
    assert end[1] + 0.010 < -2.0e-6
    assert end[0] + 0.010 == pytest.approx(end[1] + 0.010, rel=0.01)


def test_land_lakes_and_atmosphere_exchange_the_same_isotopes() -> None:
    """With a lake in the cell the column gains what land and lake lose, and the states of lake and river advance."""
    nl = wi.N_LAND_STORES
    h = next(iter(_inland_host(1)))
    nc = h["area"].shape[0]
    c = _columns(nc, torch.float64)
    evap = h["inland"][2] / 720.0
    dm = c["rho_d"] * c["dz_c"]
    c["q_n"] = c["qn_old"].clone()
    c["q_n"][0] += evap * 720.0 / dm[0]
    iso = wi.init_water_isotope_state(c["qn_old"])
    iso.q_n_18o, iso.q_n_hdo = c["q_n_18o"].clone(), c["q_n_hdo"].clone()
    t = torch.full_like(evap, 288.0)
    wi.init_land_isotopes(iso, t)
    x0, zero, hum = iso.x_lake_18o.clone(), torch.zeros_like(evap), torch.full_like(evap, 0.6)
    lw = h["lw"].clone()
    lw[:nl] = lw[nl:2 * nl]
    lw[3 - 1] += lw[2 * nl + 11] + lw[2 * nl + 12]
    wi.step_water_isotopes(
        iso, c["q_n"], c["temp_c"], c["rho_d"], c["dz_c"], torch.where(h["sea"], SURF_OCEAN, SURF_LAND).int(), t, evap, zero,
        zero, 720.0, rh_sfc=c["rh"], u10_cell=c["u10"], lai_cell=c["lai"], qn_old=c["qn_old"], land_water=lw, h_land=hum,
        inland_water=h["inland"], h_lake=hum, downstream_idx=h["ds"],
    )
    gained = ((iso.q_n_18o - c["q_n_18o"]) * dm).sum(0) - evap * 720.0
    alpha_e, _, alpha_l, _ = wi.equilibrium_fractionation_factors(h["inland"][3])
    src = wi._lake_isotope_sources(
        x0, h["inland"], 1.0e-3 * iso.d18o_precip_permil, alpha_l, alpha_e, wi._k18_open_water(c["u10"], t), hum
    )
    lost = src["s"] - src["b"] * (iso.q_n_18o[0] / c["q_n"][0] - 1.0)
    ok = h["f"] > 0.0
    assert ok.sum() > 40
    assert (gained - lost)[ok].abs().max() < 1.0e-6, (gained - lost)[ok].abs().max()
    assert (iso.x_lake_18o != x0).any() and torch.isfinite(iso.x_lake_hdo).all() and torch.isfinite(iso.x_river_hdo).all()


def test_monthly_means_of_rivers_and_lakes() -> None:
    iso = wi.init_water_isotope_state(torch.ones(2, 3))
    wi.init_land_isotopes(iso, torch.full((3,), 285.0))
    f, sums = torch.tensor([0.2, 0.0, 0.1]), {}
    for x, q in ((-0.010, [1.0, 2.0, 0.0]), (-0.004, [3.0, 2.0, 0.0])):
        iso.x_river_18o, iso.x_lake_18o = torch.full((3,), x), torch.full((2, 3), 2.0 * x)
        for k, v in wi.inland_isotope_step_terms(iso, torch.tensor(q), f).items():
            sums[k] = sums.get(k, 0.0) + v
    out = wi.inland_isotope_means(sums, 2)
    assert out["river_discharge_m3s"].tolist() == [2.0, 2.0, 0.0]
    assert out["d18o_river_permil"][:2].tolist() == pytest.approx([-5.5, -7.0]) and out["d18o_river_permil"][2].isnan()
    assert out["d18o_lake_permil"][::2].tolist() == pytest.approx([-14.0, -14.0]) and out["d18o_lake_permil"][1].isnan()
    assert wi.inland_isotope_step_terms(iso, None, None) == {}


def test_chemistry_removes_water_at_the_layer_ratio_and_adds_methane_water() -> None:
    """Repeated photolysis leaves ratios alone; CH4 oxidation adds water of its own ratio; nothing else changes."""
    g = torch.Generator().manual_seed(9)
    q0 = 3.0e-6 * (0.5 + torch.rand(NZ, 64, generator=g, dtype=torch.float64))
    r0 = 0.9 - 0.4 * torch.rand(NZ, 64, generator=g, dtype=torch.float64)
    q, qi = q0.clone(), q0 * r0
    for _ in range(1000):  # 1 % of the water lost each step
        q_new = 0.99 * q
        qi, q = wi._chemical_water_isotopes(qi, q, q_new, 1.0e-3 * wi.D18O_CH4_WATER), q_new
    assert (qi / q - r0).abs().max() < 1.0e-12
    gain = 1.0e-6 * torch.rand(NZ, 64, generator=g, dtype=torch.float64)
    qi1 = wi._chemical_water_isotopes(qi, q, q + gain, 1.0e-3 * wi.DD_CH4_WATER)
    assert ((qi1 - qi) - gain * (1.0 + 1.0e-3 * wi.DD_CH4_WATER)).abs().max() < 1.0e-20
    # Single precision: the ratio of a layer that loses a little keeps all its digits
    q32, r32 = q0.float(), r0.float()
    out = wi._chemical_water_isotopes(q32 * r32, q32, 0.999 * q32, 0.0235)
    assert ((out / (0.999 * q32)) - r32).abs().max() < 1.0e-6


@pytest.mark.parametrize("surf", [SURF_OCEAN, SURF_LAND])
def test_step_applies_chemistry_after_the_water_fluxes(surf: int) -> None:
    """With `dq_chem`, the step equals a step on the water before chemistry followed by the chemistry alone."""
    c = _columns(128, seed=4)
    g = torch.Generator().manual_seed(5)
    dq = c["q_n"] * (0.2 * torch.rand(NZ, 128, generator=g, dtype=torch.float64) - 0.1)
    dq[: NZ // 2] = 0.0
    base = _run(c, surf)
    c2 = dict(c, q_n=c["q_n"] + dq)
    iso = wi.init_water_isotope_state(c2["qn_old"])
    iso.q_n_18o, iso.q_n_hdo = c["q_n_18o"].clone(), c["q_n_hdo"].clone()
    nc = c["q_n"].shape[1]
    wi.step_water_isotopes(
        iso, c2["q_n"], c["temp_c"], c["rho_d"], c["dz_c"], torch.full((nc,), surf, dtype=torch.int32), c["t_sfc"],
        c["evap"], c["rain"], c["snow"], 720.0, rh_sfc=c["rh"], u10_cell=c["u10"], lai_cell=c["lai"],
        qn_old=c["qn_old"], dq_chem=dq,
    )
    for q_b, q_c, d in ((base.q_n_18o, iso.q_n_18o, wi.D18O_CH4_WATER), (base.q_n_hdo, iso.q_n_hdo, wi.DD_CH4_WATER)):
        ref = wi._chemical_water_isotopes(q_b, c["q_n"], c2["q_n"], 1.0e-3 * d)
        assert (q_c - ref).abs().max() < 1.0e-15
    assert (iso.d18o_precip_permil - base.d18o_precip_permil).abs().max() == 0.0


# ---------------------------------------------------------------------------
# Sea ice
# ---------------------------------------------------------------------------
def _seaice_host(dev: str = "cpu", nc: int = 96, seed: int = 7):
    """One host surface step over sea ice of varied snow cover; returns the planes and the host's own snow budget."""
    from aoba.surface import init_surface_state, land_water_stores, step_surface
    from aoba.thermodynamics import qsat_mixed

    g = torch.Generator().manual_seed(seed)
    u = lambda: torch.rand(nc, generator=g)  # noqa: E731
    surf = torch.full((nc,), SURF_OCEAN, dtype=torch.int64)
    sfc = init_surface_state(surf.to(dev), t_init=271.3)
    sfc.m_seaice = (900.0 * (0.5 + u())).to(dev)
    sfc.swe_seaice = torch.where(u() < 0.35, 1.0e-3 * u(), 40.0 * u()).to(dev)  # some ice is almost bare
    sfc.t_seaice = (248.0 + 15.0 * u()).to(dev)
    if sfc.t_seaice_layers is not None:
        sfc.t_seaice_layers = sfc.t_seaice.unsqueeze(0).repeat(3, 1)
    t_air = 245.0 + 20.0 * u()
    p1, ps, z = torch.full((nc,), 9.96e4), torch.full((nc,), 1.0e5), torch.full((nc,), 30.0)
    qv = (0.4 + 0.75 * u()) * qsat_mixed(t_air, p1)[0]  # sublimation and frost
    wind, mu = 1.0 + 12.0 * u(), torch.full((nc,), 0.3)
    snow = torch.where(u() < 0.5, 4.0e-4 * u(), torch.zeros(nc))
    swe_old, old = sfc.swe_seaice.clone(), land_water_stores(sfc)
    d = step_surface(
        sfc, *[v.to(dev) for v in (wind, 0.2 * wind, t_air, qv, p1, ps, z, 20.0 + 0 * u(), 10.0 + 0 * u(), 20.0 + 0 * u(),
                                   10.0 + 0 * u(), 5.67e-8 * 0.75 * t_air**4, torch.zeros(nc), snow)], mu.to(dev), 300.0,
        720.0, want_land_water=True,
    )
    lw = wi.pack_land_water(
        old, land_water_stores(sfc), torch.zeros(nc, device=dev), snow.to(dev), d.land_water, d.runoff_sfc,
        d.runoff_total, d.runoff_ice, 720.0,
    )
    return lw, d, swe_old, sfc.swe_seaice.clone(), snow.to(dev), t_air.to(dev)


def test_seaice_sublimation_split_matches_the_host_snow_budget() -> None:
    """Snow on sea ice changes by snowfall, frost and the sublimation attributed to it, and by nothing else here."""
    lw, d, swe_old, swe_new, snow, _ = _seaice_host()
    f = lw[2 * wi.N_LAND_STORES:]
    ns = wi.N_SOIL_LAYERS
    e_snow, e_bare, frost = f[9 + ns], f[10 + ns], f[11 + ns]
    f_ice = d.f_seaice
    assert int((e_snow > 0).sum()) > 10 and int((e_bare > 0).sum()) > 3 and int((frost > 0).sum()) > 3
    budget = swe_new - swe_old - (f_ice * snow * 720.0 - e_snow + frost)
    assert budget.abs().max() < 2.0e-4  # [kg m^-2], single-precision host stores
    assert (swe_new[e_bare > 0] < 1.0e-6).all()  # bare ice sublimates only where the snow is gone
    assert ((e_snow + e_bare - frost) - d.evap * 720.0 <= 1.0e-5 + 1.0e-3 * (1.0 - f_ice)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_seaice_water_planes_match_between_gpu_and_cpu() -> None:
    a, b = _seaice_host("cpu")[0], _seaice_host("cuda")[0].cpu()
    n0 = 2 * wi.N_LAND_STORES + 9 + wi.N_SOIL_LAYERS
    assert (a[n0:n0 + 3] - b[n0:n0 + 3]).abs().max() < 1.0e-5  # [kg m^-2]


def test_sublimating_sea_ice_gives_up_the_ratio_it_holds() -> None:
    """Over full ice cover the column gains exactly snow and ice at their own ratios, frost at equilibrium."""
    nc = 64
    c = _columns(nc, seed=8, cold=40.0)
    dm = c["rho_d"] * c["dz_c"]
    g = torch.Generator().manual_seed(9)
    u = lambda: torch.rand(nc, generator=g, dtype=torch.float64)  # noqa: E731
    lw = torch.zeros(len(wi.LAND_WATER_PLANES), nc, dtype=torch.float64)
    n0 = 2 * wi.N_LAND_STORES + 9 + wi.N_SOIL_LAYERS
    e_snow, e_bare = 0.05 * u() * (u() < 0.7), 0.02 * u() * (u() < 0.3)
    frost = torch.where((e_snow + e_bare) == 0.0, 0.01 * u(), torch.zeros(nc))
    t_ice = 240.0 + 20.0 * u()
    lw[n0], lw[n0 + 1], lw[n0 + 2], lw[n0 + 3] = e_snow, e_bare, frost, frost * t_ice
    evap = (e_snow + e_bare - frost) / 720.0  # no open water
    c["q_n"] = c["qn_old"].clone()
    c["q_n"][0] += evap * 720.0 / dm[0]
    iso = wi.init_water_isotope_state(c["qn_old"])
    iso.q_n_18o, iso.q_n_hdo = c["q_n_18o"].clone(), c["q_n_hdo"].clone()
    wi.init_land_isotopes(iso, c["t_sfc"])
    iso.d18o_snow_permil = -30.0 + 20.0 * u()
    zero = torch.zeros(nc, dtype=torch.float64)
    wi.step_water_isotopes(
        iso, c["q_n"], c["temp_c"], c["rho_d"], c["dz_c"], torch.full((nc,), SURF_OCEAN, dtype=torch.int32), c["t_sfc"],
        evap, zero, zero, 720.0, rh_sfc=c["rh"], u10_cell=c["u10"], lai_cell=c["lai"], qn_old=c["qn_old"],
        land_water=lw, h_land=c["rh"], t_ocean=torch.full((nc,), 271.3, dtype=torch.float64),
    )
    gained = ((iso.q_n_18o - c["q_n_18o"]) * dm).sum(0) - evap * 720.0
    x0 = iso.q_n_18o[0] / c["q_n"][0] - 1.0
    a_fr = wi.equilibrium_fractionation_factors(t_ice)[0]
    expect = e_snow * 1.0e-3 * iso.d18o_snow_permil + e_bare * wi.EPS_SEAICE_18O - frost * (a_fr * (1.0 + x0) - 1.0)
    assert (e_snow > 0).sum() > 20 and (frost > 0).sum() > 5
    assert (gained - expect).abs().max() < 1.0e-12


def test_sea_ice_preserves_a_uniform_ratio_without_fractionation(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wi, "equilibrium_fractionation_factors", lambda t: (torch.ones_like(t),) * 4)
    for name in ("KAPPA_DROP_18O", "KAPPA_DROP_HDO", "K_KIN_18O_SOIL", "EPS_SEAICE_18O", "EPS_SEAICE_HDO"):
        monkeypatch.setattr(wi, name, 0.0 if name.startswith(("K_KIN", "EPS")) else 1.0)
    monkeypatch.setattr(wi, "_k18_open_water", lambda u10, like: torch.zeros_like(like))
    lw, d, *_ = _seaice_host()
    nc = lw.shape[1]
    c = _columns(nc, seed=10, cold=40.0)
    dm = c["rho_d"] * c["dz_c"]
    evap = torch.maximum(d.evap.double(), -0.2 * c["qn_old"][0] * dm[0] / 720.0)
    c["q_n"] = c["qn_old"].clone()
    c["q_n"][0] += evap * 720.0 / dm[0]
    iso = wi.init_water_isotope_state(c["qn_old"])
    iso.q_n_18o, iso.q_n_hdo = c["qn_old"].clone(), c["qn_old"].clone()
    wi.init_land_isotopes(iso, c["t_sfc"])
    iso.x_land_18o.zero_()
    iso.d18o_snow_permil = torch.zeros(nc, dtype=torch.float64)
    zero = torch.zeros(nc, dtype=torch.float64)
    wi.step_water_isotopes(
        iso, c["q_n"], c["temp_c"], c["rho_d"], c["dz_c"], torch.full((nc,), SURF_OCEAN, dtype=torch.int32), c["t_sfc"],
        evap, zero, zero, 720.0, rh_sfc=c["rh"], u10_cell=c["u10"], lai_cell=c["lai"], qn_old=c["qn_old"],
        land_water=lw.double(), h_land=c["rh"], t_ocean=torch.full((nc,), 271.3, dtype=torch.float64),
    )
    assert (iso.q_n_18o / c["q_n"] - 1.0).abs().max() < 1.0e-12


def test_ephemeral_lake_nocturnal_dew_stays_bounded() -> None:
    """Shallow/draining lake exposed to heavy nocturnal frost/dew must stay finite and convex."""
    nc = 16
    w1 = torch.full((nc,), 1.0e-6, dtype=torch.float64)
    p = torch.full((nc,), 1.0e-4, dtype=torch.float64)
    e = torch.full((nc,), -0.05, dtype=torch.float64)
    inland = torch.zeros((len(wi.INLAND_WATER_PLANES), nc), dtype=torch.float64)
    inland[0], inland[1], inland[2], inland[3], inland[12] = w1, p, e, 275.0, 1.0e8
    land_w = torch.zeros((len(wi.LAND_WATER_PLANES), nc), dtype=torch.float64)
    land_w[wi.N_LAND_STORES + 2:wi.N_LAND_STORES + 4] = 10.0
    x_lake = torch.stack([torch.full((nc,), -0.015, dtype=torch.float64), torch.zeros(nc, dtype=torch.float64)], dim=0)
    x_riv = torch.full((nc,), -0.012, dtype=torch.float64)
    x_land = torch.full((wi.N_LAND_STORES, nc), -0.010, dtype=torch.float64)
    x_0 = torch.full((nc,), -0.020, dtype=torch.float64)
    x_p = torch.full((nc,), -0.010, dtype=torch.float64)
    a18_e, ad_e, a18_l, ad_l = wi.equilibrium_fractionation_factors(inland[3])
    alpha_dew = a18_e
    x_dew = alpha_dew * (1.0 + x_0) - 1.0
    lo = torch.minimum(torch.minimum(x_lake[0], x_p), x_dew) - 1.0e-6
    hi = torch.maximum(torch.maximum(x_lake[0], x_p), x_dew) + 1.0e-6
    ds = torch.arange(nc, dtype=torch.int64)
    for _ in range(200):
        lk = wi._lake_isotope_sources(x_lake, inland, x_p, a18_l, alpha_dew, torch.full((nc,), 0.006, dtype=torch.float64), torch.full((nc,), 0.85, dtype=torch.float64))
        x_lake, x_riv, x_land = wi._inland_isotope_update(x_lake, x_riv, x_land, land_w, inland, lk, x_0, torch.zeros(nc, dtype=torch.float64), ds)
        assert torch.isfinite(x_lake).all() and torch.isfinite(x_riv).all()
        assert (x_lake[0] >= lo).all() and (x_lake[0] <= hi).all()


def test_dry_top_soil_dew_conserves_isotopes() -> None:
    """Negative e_soil (dew/frost condensing onto dry top soil) must conserve atmosphere + soil isotopes."""
    nc = 32
    nl, ns = wi.N_LAND_STORES, wi.N_SOIL_LAYERS
    g = torch.Generator().manual_seed(17)
    u = lambda: torch.rand(nc, generator=g, dtype=torch.float64)  # noqa: E731
    lw = torch.zeros((len(wi.LAND_WATER_PLANES), nc), dtype=torch.float64)
    lw[2] = 1.0e-4 + 1.0e-3 * u()
    lw[3:2 + ns] = 20.0
    lw[nl - 1] = 100.0
    e_soil = -0.02 * (0.2 + 0.8 * u())
    lw[2 * nl + 4] = e_soil
    # Set post-step soil moisture consistent with w0 - e_soil
    lw[nl + 2] = lw[2] - e_soil
    lw[nl + 3:nl + 2 + ns] = lw[3:2 + ns]
    lw[2 * nl - 1] = lw[nl - 1]
    evap_m = e_soil
    x_land = torch.full((nl, nc), -0.015, dtype=torch.float64)
    x_0 = torch.full((nc,), -0.025, dtype=torch.float64)
    x_p = torch.full((nc,), -0.010, dtype=torch.float64)
    t_sfc = torch.full((nc,), 275.0, dtype=torch.float64)
    a18_e, _, a18_l, _ = wi.equilibrium_fractionation_factors(t_sfc)
    is_ice = torch.zeros(nc, dtype=torch.bool)
    src = wi._land_isotope_sources(x_land, lw, x_p, a18_l, a18_e, wi.K_KIN_18O_SOIL, torch.full((nc,), 0.8, dtype=torch.float64), evap_m, is_ice)
    x_new, _, _ = wi._land_isotope_update(x_land, lw, src, x_0, is_ice)
    atm_gain = src["s"] - src["b"] * x_0
    soil_gain = lw[nl + 2] * x_new[2] - lw[2] * x_land[2]
    assert torch.isfinite(x_new).all()
    assert (atm_gain + soil_gain).abs().max() < 1.0e-11
    x_dew = a18_e * (1.0 + x_0) - 1.0
    assert (x_new[2] >= torch.minimum(x_land[2], x_dew) - 1.0e-12).all()
    assert (x_new[2] <= torch.maximum(x_land[2], x_dew) + 1.0e-12).all()


def test_closure_water_fluxes_and_convective_isotopes_with_strong_cbl_heating_float32() -> None:
    """Strong CBL surface heating must keep plume water fluxes exact and float32 isotopes bounded."""
    from aoba.crm_self_distill import apply_exact_conservation_closure

    f64, _ = _closure(512, torch.float64, seed=19, q_p=0.0)
    f64["shf"] = torch.full_like(f64["shf"], 350.0)
    f64["evap"] = torch.full_like(f64["evap"], 1.5e-4)
    out64 = apply_exact_conservation_closure(**f64, dt=720.0, want_flux=True)
    q_tot, m, w, _, dqo, _, q_cond, q_out, p_fall, ev, _, _, m_sed_i, m_sed_p, dm_melt_i = out64["water_flux"].unbind(0)
    dm = f64["rho_d"] * f64["dz_c"]
    q, qu = q_tot.clone(), torch.zeros_like(q_tot[0])
    for k in range(q.shape[0] - 1):
        mix = w[k] * qu + (1.0 - w[k]) * q_tot[k]
        qu = mix - dqo[k]
        q[k] -= m[k] * (mix - q_tot[k + 1]) / dm[k]
        q[k + 1] += m[k] * (qu - q_tot[k + 1]) / dm[k + 1]
    m_sed_in = torch.cat([m_sed_i[1:], torch.zeros_like(m_sed_i[:1])], dim=0)
    cld_stay = (q_cond - q_out) * dm + m_sed_in - m_sed_i - dm_melt_i
    v_plus_cld = (q - q_cond) * dm + cld_stay + ev * dm
    assert (v_plus_cld - out64["q_n"] * dm).abs().max() < 1.0e-10
    assert (q_tot + (q - q_tot)).min() >= 0.0

    f32 = {k: v.float() for k, v in f64.items()}
    out32 = apply_exact_conservation_closure(**f32, dt=720.0, want_flux=True)
    wf = out32["water_flux"]
    qn0 = wf[0]
    q18, qd = qn0 * 0.988, qn0 * 0.914
    d18p = torch.full_like(qn0[0], -5.0)
    ddp = torch.full_like(qn0[0], -30.0)
    d18s = torch.full_like(qn0[0], -20.0)
    dds = torch.full_like(qn0[0], -150.0)
    sw = torch.zeros_like(qn0[0])
    for step_i in range(100):
        q18, qd, d18p, ddp, _, d18s, dds, sw = wi._step_convective_isotopes_core(
            q18, qd, d18p, ddp, d18s, dds, sw,
            out32["q_n"], f32["rho_d"], f32["dz_c"], out32["precip_rain"], out32["precip_snow"], wf, 720.0,
        )
        wet = out32["q_n"] > 1.0e-7
        assert torch.isfinite(q18).all() and torch.isfinite(d18p).all()
        r18 = (q18 / out32["q_n"])[wet]
        rd = (qd / out32["q_n"])[wet]
        lo = 0.90 if step_i == 0 else 0.15  # 100 unreplenished cold-cloud rainout steps drive deep Rayleigh depletion
        assert float(r18.min()) > lo and float(r18.max()) < 1.05
        assert float(rd.min()) >= 0.0 and float(rd.max()) < 1.20
        # Reset atmospheric water back to pre-step qn0 scaled to current ratio to repeat closure stress
        q18 = q18 / torch.clamp(out32["q_n"], min=1.0e-15) * qn0
        qd = qd / torch.clamp(out32["q_n"], min=1.0e-15) * qn0


def test_dry_top_soil_and_desiccating_lake_float32_long_stability() -> None:
    """Repeated float32 drying of top soil (m_rem=0) and shallow lake (w1=1.1e-6) must stay finite and convex."""
    nc = 16
    nl, ns = wi.N_LAND_STORES, wi.N_SOIL_LAYERS
    t_sfc = torch.full((nc,), 298.0, dtype=torch.float32)
    a18_e, _, a18_l, _ = wi.equilibrium_fractionation_factors(t_sfc)
    h_l = torch.linspace(0.28, 0.90, nc, dtype=torch.float32)
    x_p = torch.full((nc,), -0.010, dtype=torch.float32)
    x_0 = torch.full((nc,), -0.020, dtype=torch.float32)
    is_ice = torch.zeros(nc, dtype=torch.bool)

    lw = torch.zeros((len(wi.LAND_WATER_PLANES), nc), dtype=torch.float32)
    lw[2] = torch.linspace(0.0, 0.25, nc, dtype=torch.float32)
    lw[2 * nl + 4] = 0.25  # e_soil >= w0[2] -> m_rem == 0
    lw[3:2 + ns] = 40.0
    lw[nl - 1] = 200.0
    lw[nl + 3:nl + 2 + ns] = 40.0
    lw[2 * nl - 1] = 200.0
    evap_m = lw[2 * nl + 4].clone()
    x_land = torch.full((nl, nc), -0.015, dtype=torch.float32)

    iw = torch.zeros((len(wi.INLAND_WATER_PLANES), nc), dtype=torch.float32)
    iw[0] = 1.1e-6
    iw[2] = 0.08
    iw[3] = 298.0
    iw[12] = 1.0e10
    k_lk = torch.full((nc,), wi.K_KIN_18O_SMOOTH, dtype=torch.float32)
    x_lake = torch.stack([torch.full((nc,), -0.015, dtype=torch.float32), torch.zeros(nc, dtype=torch.float32)], dim=0)
    x_riv = torch.full((nc,), -0.015, dtype=torch.float32)
    ds = torch.arange(nc, dtype=torch.int64)
    z0 = torch.zeros(nc, dtype=torch.float32)

    for _ in range(500):
        src = wi._land_isotope_sources(x_land, lw, x_p, a18_l, a18_e, wi.K_KIN_18O_SOIL, h_l, evap_m, is_ice)
        x_land, _, _ = wi._land_isotope_update(x_land, lw, src, x_0, is_ice)
        lk = wi._lake_isotope_sources(x_lake, iw, x_p, a18_l, a18_e, k_lk, h_l)
        x_lake, x_riv, x_land = wi._inland_isotope_update(x_lake, x_riv, x_land, lw, iw, lk, x_0, z0, ds)
        assert torch.isfinite(x_land).all() and torch.isfinite(x_lake).all() and torch.isfinite(x_riv).all()
        assert x_land.abs().max() < 0.15 and x_lake[0].abs().max() < 0.15


def test_suspended_precip_sublimation_cannot_pump_cold_hdo() -> None:
    """Releasing pre-existing q_p (p_fall > w_o) in cold air must not pump HDO/18O via unfractionated sublimation."""
    from aoba.kernels import can_use_crm_metal, dispatch_water_isotopes_conv_metal

    nz, nc = 16, 2  # col 0: pure q_p (q_out=0); col 1: tiny q_out=1e-10 + huge q_p
    devs = [torch.device("cpu")]
    if torch.cuda.is_available():
        devs.append(torch.device("cuda"))
    elif torch.backends.mps.is_available():
        devs.append(torch.device("mps"))

    for dev in devs:
        rho = torch.full((nz, nc), 0.15, device=dev, dtype=torch.float32)
        dz = torch.full((nz, nc), 1000.0, device=dev, dtype=torch.float32)
        qt = torch.full((nz, nc), 4.6e-7, device=dev, dtype=torch.float32)
        t_c = torch.full((nz, nc), 192.8, device=dev, dtype=torch.float32)
        wf = torch.zeros((len(wi.WATER_FLUX_PLANES), nz, nc), device=dev, dtype=torch.float32)
        wf[0] = qt
        wf[5] = t_c
        wf[6, 8, 1] = 1.0e-10
        wf[7, 8, 1] = 1.0e-10
        wf[8, 8, :] = 4.0e-5  # p_fall released from pre-existing q_p
        wf[9, 8, :] = 1.0e-7  # partial sublimation in the same cold layer
        wf[10] = t_c
        q_n = qt + wf[9]
        q18 = qt * 0.988
        qd = qt * 0.914
        z0 = torch.zeros(nc, device=dev, dtype=torch.float32)
        d18p, ddp, d18s, dds, sw = z0 - 5.0, z0 - 30.0, z0 - 20.0, z0 - 150.0, z0.clone()

        use_gpu = dev.type in ("cuda", "mps") and can_use_crm_metal(q_n)
        fn = dispatch_water_isotopes_conv_metal if use_gpu else wi._step_convective_isotopes_core
        for _ in range(100):
            q18, qd, d18p, ddp, _, d18s, dds, sw = fn(
                q18, qd, d18p, ddp, d18s, dds, sw, q_n, rho, dz, z0, z0, wf, 720.0,
            )
            r18 = q18 / q_n
            rd = qd / q_n
            assert torch.isfinite(r18).all() and torch.isfinite(rd).all()
            assert float(r18.max()) < 1.00 and float(r18.min()) > 0.97
            assert float(rd.max()) < 0.93 and float(rd.min()) > 0.90
            # Re-scale back to qt for the next step so the cold-layer ratio repeats identically
            q18 = r18 * qt
            qd = rd * qt


def test_negative_ctot_no_exponential_hdo_amplification() -> None:
    """Repeated c_tot < 0 (moistening/evaporation) steps in cold columns must never amplify HDO as alpha^N."""
    nz, nc = 12, 4
    dt = 720.0
    rho = torch.full((nz, nc), 0.30, dtype=torch.float64)
    dz = torch.full((nz, nc), 800.0, dtype=torch.float64)
    dm = rho * dz
    temp = torch.full((nz, nc), 190.0, dtype=torch.float64)
    qn_old = torch.full((nz, nc), 1.0e-4, dtype=torch.float64)
    q_n = torch.full((nz, nc), 1.05e-4, dtype=torch.float64)  # c_tot < 0 every step
    z0 = torch.zeros(nc, dtype=torch.float64)
    t_sfc = torch.full((nc,), 190.0, dtype=torch.float64)
    st = torch.full((nc,), SURF_OCEAN, dtype=torch.int32)
    q18_init = qn_old * 0.988
    qd_init = qn_old * 0.914
    d18_0 = (0.988 - 1.0) * 1000.0
    dd_0 = (0.914 - 1.0) * 1000.0

    # Single-step exact conservation check on PyTorch core: I_new - I_old == -r_src * c_tot
    out1 = wi._step_water_isotopes_core(
        q18_init, qd_init, z0 - 5.0, z0 - 30.0, z0 - 20.0, z0 - 150.0, z0,
        q_n, temp, rho, dz, st, t_sfc, z0, z0, z0, dt,
        rh_sfc=torch.full((nc,), 0.8, dtype=torch.float64),
        u10_cell=None, lai_cell=None, qn_old=qn_old,
    )
    m_old = (qn_old * dm).sum(dim=0)
    m_new = (q_n * dm).sum(dim=0)
    c_tot = -(m_new - m_old)
    i18_old = (q18_init * dm).sum(dim=0)
    i18_new = (out1[0] * dm).sum(dim=0)
    id_old = (qd_init * dm).sum(dim=0)
    id_new = (out1[1] * dm).sum(dim=0)
    assert ((i18_new - i18_old + 0.988 * c_tot).abs() / i18_old).max() < 1.0e-5
    assert ((id_new - id_old + 0.914 * c_tot).abs() / id_old).max() < 1.0e-5

    # 200 repeated c_tot < 0 steps at 190 K (PyTorch CPU core + GPU kernel when available)
    backends: list[tuple[torch.device, torch.dtype, bool]] = [(torch.device("cpu"), torch.float64, False)]
    from aoba.kernels import can_use_crm_metal, dispatch_water_isotopes_metal

    for cand in ("cuda", "mps"):
        if cand == "cuda" and torch.cuda.is_available():
            backends.append((torch.device("cuda"), torch.float32, True))
        elif cand == "mps" and torch.backends.mps.is_available():
            backends.append((torch.device("mps"), torch.float32, True))

    for dev, dt_t, want_gpu in backends:
        rho_b = rho.to(dev, dt_t)
        dz_b = dz.to(dev, dt_t)
        temp_b = temp.to(dev, dt_t)
        qn_old_b = qn_old.to(dev, dt_t)
        q_n_b = q_n.to(dev, dt_t)
        z0_b = z0.to(dev, dt_t)
        ts_b = t_sfc.to(dev, dt_t)
        st_b = st.to(dev)
        rh_b = torch.full((nc,), 0.8, device=dev, dtype=dt_t)
        q18_b = qn_old_b * 0.988
        qd_b = qn_old_b * 0.914
        d18p, ddp, d18s, dds, sw = z0_b - 5.0, z0_b - 30.0, z0_b - 20.0, z0_b - 150.0, z0_b.clone()
        use_gpu = want_gpu and can_use_crm_metal(q_n_b)
        for _ in range(200):
            if use_gpu:
                out_b = dispatch_water_isotopes_metal(
                    q_n_18o=q18_b, q_n_hdo=qd_b,
                    d18o_precip=d18p, dd_precip=ddp,
                    d18o_snow=d18s, dd_snow=dds, snow_iso_weight=sw,
                    q_n=q_n_b, temp_c=temp_b, rho_d=rho_b, dz_c=dz_b,
                    surf_type=st_b, t_sfc=ts_b, evap_cell=z0_b,
                    rain_cell=z0_b, snow_cell=z0_b, dt=dt,
                    rh_sfc=rh_b, u10_cell=None, lai_cell=None,
                    kappa_drop_18o=float(wi.KAPPA_DROP_18O),
                    kappa_drop_hdo=float(wi.KAPPA_DROP_HDO),
                    surf_ocean_id=int(SURF_OCEAN), qn_old=qn_old_b,
                )
            else:
                out_b = wi._step_water_isotopes_core(
                    q18_b, qd_b, d18p, ddp, d18s, dds, sw,
                    q_n_b, temp_b, rho_b, dz_b, st_b, ts_b, z0_b, z0_b, z0_b, dt,
                    rh_sfc=rh_b, u10_cell=None, lai_cell=None, qn_old=qn_old_b,
                )
            r18 = out_b[0] / q_n_b
            rd = out_b[1] / q_n_b
            d18_max = float(((r18 - 1.0) * 1000.0).max().item())
            dd_max = float(((rd - 1.0) * 1000.0).max().item())
            assert d18_max <= d18_0 + 1.0e-2, f"{dev}: d18 exploded to {d18_max}"
            assert dd_max <= dd_0 + 1.0e-2, f"{dev}: dD exploded to {dd_max}"
            q18_b = r18 * qn_old_b
            qd_b = rd * qn_old_b
            d18p, ddp, d18s, dds, sw = out_b[2], out_b[3], out_b[5], out_b[6], out_b[7]


# --- Isotopes of suspended precipitation `q_p`, carried between steps ---


def _qp_args(f: dict[str, torch.Tensor], out: dict[str, torch.Tensor], r18: float = 0.97, rd: float = 0.80) -> list:
    qp0 = torch.clamp(f["qp_pre"], min=0.0)
    return [qp0, out["q_p"], qp0 * r18, qp0 * rd]


@pytest.mark.parametrize("dev", ["cpu", "gpu"])
def test_suspended_precipitation_closes_the_isotope_budget(dev: str) -> None:
    """Vapor, cloud and suspended precipitation together lose exactly what reaches the ground."""
    fn, dtype, tol = wi._step_convective_isotopes_core, torch.float64, 1.0e-12
    if dev == "gpu":
        from aoba.kernels import can_use_crm_metal, dispatch_water_isotopes_conv_metal

        dev = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        if dev == "cpu" or not can_use_crm_metal(torch.ones(40, 8, device=dev)):
            pytest.skip("needs a GPU")
        fn, dtype, tol = dispatch_water_isotopes_conv_metal, torch.float32, 2.0e-5
    f, out = _closure(512, dtype, dev, seed=2)
    a, qa = _conv_args(f, out), _qp_args(f, out)
    dm = f["rho_d"] * f["dz_c"]
    old = torch.clamp(out["water_flux"][8] - out["water_flux"][7] * dm, min=0.0)
    assert float(old.sum()) > 0.0 and float((out["q_p"] * dm).sum(0).max()) > 1.0e-3
    res = fn(*a, *qa)
    assert len(res) == 10
    p = (out["precip_rain"] + out["precip_snow"]) * 720.0
    wet = p > 1.0e-8 * 720.0
    for q0, q1, d, s0, s1 in ((a[0], res[0], res[2], qa[2], res[8]), (a[1], res[1], res[3], qa[3], res[9])):
        lost = ((q0 - q1 + s0 - s1) * dm).sum(0)
        assert (lost - p * (1.0 + 1.0e-3 * d))[wet].abs().max() < tol  # [kg m^-2]
    # Where no precipitation is left, no isotopes are left either
    qa[1] = out["q_p"].clone()
    qa[1][::2] = 0.0
    res = fn(*a, *qa)
    assert (res[8][::2] == 0.0).all() and (res[9][::2] == 0.0).all() and float(res[8][1::2].max()) > 0.0


def test_suspended_precipitation_preserves_a_uniform_ratio(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(wi, "equilibrium_fractionation_factors", lambda t: (torch.ones_like(t),) * 4)
    for name in ("KAPPA_DROP_18O", "KAPPA_DROP_HDO"):
        monkeypatch.setattr(wi, name, 1.0)
    f, out = _closure(512, seed=3)
    a = _conv_args(f, out)
    a[0] = a[1] = 0.95 * out["water_flux"][0]
    res = wi._step_convective_isotopes_core(*a, *_qp_args(f, out, 0.95, 0.95))
    assert (res[0] - 0.95 * out["q_n"]).abs().max() < 1.0e-12
    assert (res[8] - 0.95 * out["q_p"]).abs().max() < 1.0e-12 and (res[2] + 50.0)[res[2] != 0.0].abs().max() < 1.0e-8


@pytest.mark.parametrize("dev", ["cpu", "cuda"])
def test_layers_above_the_crm_top_keep_their_isotopes(dev: str) -> None:
    """The closure leaves the layers above `k_top_crm` alone; their isotope ratios must not change either."""
    from aoba.crm_self_distill import apply_exact_conservation_closure
    from aoba.kernels import can_use_crm_metal, dispatch_crm_distill_closure_metal

    if dev == "cuda" and not (torch.cuda.is_available() and can_use_crm_metal(torch.ones(40, 8, device=dev))):
        pytest.skip("GPU kernels unavailable")
    f, _ = _closure(256, torch.float32, dev, seed=3)
    kt, nc = 30, 256
    run = apply_exact_conservation_closure if dev == "cpu" else dispatch_crm_distill_closure_metal
    out = run(**f, dt=720.0, want_flux=True, k_top_crm=kt)
    wf, qn = out["water_flux"], out["q_n"]
    assert torch.equal(wf[0][kt:], qn[kt:]) and float(wf[10][kt:].min()) > 150.0 and float(wf[1:5][:, kt:].abs().max()) == 0.0
    iso = wi.init_water_isotope_state(f["qn_post_ls"])
    iso.q_n_18o, iso.q_n_hdo = 0.95 * f["qn_post_ls"], 0.60 * f["qn_post_ls"]
    iso.q_p_18o, iso.q_p_hdo = 0.95 * f["qp_pre"], 0.60 * f["qp_pre"]
    z0 = torch.zeros(nc, device=dev)
    wi.step_water_isotopes(
        iso, qn, f["thm_post_ls"] * f["exner"], f["rho_d"], f["dz_c"], torch.ones(nc, dtype=torch.long, device=dev),
        f["temp_sfc"], z0, out["precip_rain"] * 0.0, z0, 720.0, qn_old=f["qn_post_ls"], water_flux=wf,
        q_p_old=f["qp_pre"], q_p_new=out["q_p"],
    )
    for x, q, r in ((iso.q_n_18o, qn, 0.95), (iso.q_n_hdo, qn, 0.60), (iso.q_p_18o, out["q_p"], 0.95), (iso.q_p_hdo, out["q_p"], 0.60)):
        assert (x - r * q)[kt:].abs().max() < 1.0e-5 * q[kt:].max()


@pytest.mark.parametrize("t", [192.8, 250.0])
def test_ice_that_forms_and_sublimates_in_one_layer_returns_its_isotopes(t: float) -> None:
    """Ice forms in one step and sublimates completely in the next: the closed layer must neither gain nor lose HDO."""
    nz, k, dm, qv, c = 6, 3, 150.0, 1.0e-5, 1.0e-7
    one = torch.ones(nz, 1, dtype=torch.float64)
    z0 = torch.zeros(1, dtype=torch.float64)
    less, ice = qv * one, 0.0 * one
    less[k] -= c
    ice[k] = c
    iso = wi.init_water_isotope_state(qv * one)
    iso.q_p_18o, iso.q_p_hdo = 0.0 * one, 0.0 * one
    wf = torch.zeros(2, len(wi.WATER_FLUX_PLANES), nz, 1, dtype=torch.float64)
    wf[:, 5], wf[:, 10] = t, t
    wf[0, 0], wf[0, 6, k], wf[0, 7, k] = qv, c, c  # forms and stays suspended
    wf[1, 0], wf[1, 8, k], wf[1, 9, k] = less, c * dm, c  # falls and sublimates
    for n in range(200):
        j = n % 2
        wi.step_water_isotopes(
            iso, (less, qv * one)[j], t * one, 0.15 * one, dm / 0.15 * one, torch.ones(1, dtype=torch.long), t + z0,
            z0, z0, z0, 720.0, qn_old=(qv * one, less)[j], water_flux=wf[j],
            q_p_old=(0.0 * one, ice)[j], q_p_new=(ice, 0.0 * one)[j],
        )
    assert (iso.q_n_18o / qv - 0.988).abs().max() < 1.0e-8 and (iso.q_n_hdo / qv - 0.914).abs().max() < 1.0e-8


@pytest.mark.skipif(not (torch.cuda.is_available() or torch.backends.mps.is_available()), reason="needs a GPU")
def test_suspended_precipitation_matches_between_gpu_and_cpu() -> None:
    from aoba.kernels import can_use_crm_metal, dispatch_water_isotopes_conv_metal

    dev = "cuda" if torch.cuda.is_available() else "mps"
    if not can_use_crm_metal(torch.ones(40, 8, device=dev)):
        pytest.skip("GPU kernels unavailable")
    f, out = _closure(1024, torch.float32, seed=5)
    a = _conv_args(f, out) + _qp_args(f, out)
    ref = wi._step_convective_isotopes_core(*a)
    gpu = [x.cpu() for x in dispatch_water_isotopes_conv_metal(*[x.to(dev) if torch.is_tensor(x) else x for x in a])]
    for i, q, tol in ((0, out["q_n"], 0.02), (1, out["q_n"], 0.05), (8, out["q_p"], 0.05), (9, out["q_p"], 0.2)):
        wet = q > 1.0e-7
        assert int(wet.sum()) > 1000 and (1000.0 * (gpu[i] - ref[i]) / q)[wet].abs().max() < tol
    assert (gpu[3] - ref[3]).abs().max() < 0.1


def test_suspended_precipitation_isotopes_are_transported_with_q_p(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    """In the coupled model they start with the closure, keep a uniform ratio through transport, and survive a restart."""
    import importlib.util
    from pathlib import Path

    from aoba.coupled_model import AOBAConfig, init_aoba_model, step_aoba_model

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def build():
        return init_aoba_model(AOBAConfig(
            glevel=2, nz=18, z_top=48000.0, z_sponge_base=36000.0, dt_host=720.0, crm_nx=8, crm_ny=8, crm_sfc_tiles=4,
            enable_crm_self_distill=True, crm_distill_warmup_steps=4, enable_water_isotopes=True,
        ), device=dev)

    model = build()
    for _ in range(30):
        step_aoba_model(model)
    iso = model.water_isotopes
    assert iso.q_p_18o is not None and iso.q_p_hdo is not None
    qp = model.atmos.q_p
    wet = qp > 1.0e-9
    assert int(wet.sum()) > 100
    for q, lo, hi in ((iso.q_p_18o, 0.85, 1.03), (iso.q_p_hdo, 0.2, 1.10)):
        assert torch.isfinite(q).all() and lo < float((q / qp)[wet].min()) and float((q / qp)[wet].max()) < hi

    spec = importlib.util.spec_from_file_location("run_aoba_qp", Path(__file__).resolve().parents[1] / "scripts" / "run_aoba.py")
    run_aoba = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_aoba)
    run_aoba._save_restart_atomic(model, tmp_path / "r.pt")
    again = build()
    run_aoba._load_restart_into_model(again, tmp_path / "r.pt", dev)
    assert torch.equal(again.water_isotopes.q_p_18o, iso.q_p_18o)

    # A moved terrain-following grid averages them as it averages `q_p`
    from aoba.icesheet import remap_atmosphere_and_crm_vertical

    at, iso_2 = again.atmos, again.water_isotopes
    iso_2.q_p_18o, iso_2.q_p_hdo = 0.97 * at.q_p, 0.80 * at.q_p
    before = at.q_p.clone()
    z_new = again.mesh.z_topo_smooth + 80.0
    assert remap_atmosphere_and_crm_vertical(
        at, again.crm, again.mesh, again.vgrid, z_new, sparse_crm_pool=again.sparse_crm_pool, water_isotopes=iso_2,
    )
    assert not torch.equal(at.q_p, before)
    assert float((iso_2.q_p_18o - 0.97 * at.q_p).abs().max()) < 1.0e-6 * float(before.max())

    iso.q_p_18o, iso.q_p_hdo = 0.97 * model.atmos.q_p, 0.80 * model.atmos.q_p
    seen, unexplained = [], []

    def spy(iso, *args, q_p_old=None, **kw) -> None:
        seen.append((iso.q_p_18o.clone(), iso.q_p_hdo.clone(), q_p_old.clone()))
        # Between transport and closure only evaporation changes the water of a column: nothing moved without isotopes
        dm = (kw["rho_d"] * kw["dz_c"]).double()
        gain = ((kw["water_flux"][0].double() - kw["qn_old"].double()) * dm).sum(0) - kw["evap_cell"].double() * kw["dt"]
        unexplained.append(float((gain.abs() / (kw["qn_old"].double() * dm).sum(0)).max()))

    monkeypatch.setattr(wi, "step_water_isotopes", spy)
    monkeypatch.setattr("aoba.coupled_model.can_use_cuda_graph", lambda *a, **k: False)
    step_aoba_model(model)
    q18, qd, qp0 = seen[0]
    assert float((qp0 - qp).abs().max()) > 0.0
    tol = 2.0e-5 * float(qp0.max())
    assert float((q18 - 0.97 * qp0).abs().max()) < tol and float((qd - 0.80 * qp0).abs().max()) < tol
    assert unexplained[0] < 1.0e-5


def test_iso_ice_supersat_slope_and_qp_no_flux_growth(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify equilibrium_fractionation_factors reads ISO_ICE_SUPERSAT_SLOPE and no-flux q_p growth uses live R_n."""
    t = torch.tensor([240.0], dtype=torch.float64)
    a18_base, _, _, _ = wi.equilibrium_fractionation_factors(t)
    monkeypatch.setattr(wi, "ISO_ICE_SUPERSAT_SLOPE", 0.0)
    a18_nosup, _, _, _ = wi.equilibrium_fractionation_factors(t)
    assert float((a18_base - a18_nosup).abs().item()) > 1.0e-4

    nz, nc = 4, 1
    qn = torch.full((nz, nc), 5.0e-3, dtype=torch.float64)
    iso = wi.init_water_isotope_state(qn)
    qp0 = torch.full((nz, nc), 1.0e-5, dtype=torch.float64)
    qp1 = torch.full((nz, nc), 5.0e-5, dtype=torch.float64)
    iso.q_p_18o = 0.50 * qp0  # stale depleted suspended precip
    iso.q_p_hdo = 0.50 * qp0
    z0 = torch.zeros((nc,), dtype=torch.float64)
    wi.step_water_isotopes(
        iso, qn, torch.full((nz, nc), 285.0, dtype=torch.float64),
        torch.ones((nz, nc), dtype=torch.float64), torch.full((nz, nc), 500.0, dtype=torch.float64),
        torch.ones((nc,), dtype=torch.long), torch.full((nc,), 285.0, dtype=torch.float64),
        z0, z0, z0, 720.0, qn_old=qn, q_p_old=qp0, q_p_new=qp1,
    )
    r_n18 = float((iso.q_n_18o[0, 0] / qn[0, 0]).item())
    expected_qp18 = float(0.50 * qp0[0, 0] + (qp1[0, 0] - qp0[0, 0]) * r_n18)
    assert abs(float(iso.q_p_18o[0, 0].item()) - expected_qp18) < 1.0e-10

