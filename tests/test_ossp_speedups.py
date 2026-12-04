"""Regression, gradient-parity, CUDA transpilation, and stability tests for OSSP & GPU speedups."""

from __future__ import annotations

import copy
import torch
import pytest

from aoba import constants as C
from aoba.coupled_model import init_aoba_model, step_aoba_model
from aoba.crm_self_distill import (
    _EntrainingPlumeScanFn,
    _SubcloudEvapScanFn,
    apply_exact_conservation_closure,
)
from aoba.kernels_cuda import transpile_metal_to_cuda
from aoba.params import build_configs_from_dict, default_config_dict
from aoba.runtime import apply_runtime_tuning
from aoba.surface import SURF_ICESHEET, SURF_LAND, init_surface_state, step_surface


def _gpu_device() -> torch.device | None:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return None


def _ref_plume_scan(
    m_raw_all: torch.Tensor,
    m_max: torch.Tensor,
    alpha_ent: torch.Tensor,
    pbl_gate: torch.Tensor,
    qn_base: torch.Tensor,
    th_l: torch.Tensor,
    ex_int: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    m_prev = torch.zeros_like(qn_base[0])
    q_u = torch.zeros_like(qn_base[0])
    th_u = torch.zeros_like(th_l[0])
    fq_list: list[torch.Tensor] = []
    hp_list: list[torch.Tensor] = []
    for k in range(int(m_raw_all.shape[0])):
        m_cap = m_prev * (1.0 + alpha_ent[k]) + pbl_gate[k] * m_max[k]
        m_up = torch.minimum(m_raw_all[k], m_cap)
        m_ret = (1.0 - alpha_ent[k]) * torch.minimum(m_prev, m_up)
        w_keep = torch.where(
            m_up > 1.0e-12,
            torch.clamp(m_ret / torch.clamp(m_up, min=1.0e-12), min=0.0, max=1.0),
            torch.zeros_like(m_up),
        )
        q_u = w_keep * q_u + (1.0 - w_keep) * qn_base[k]
        th_u = w_keep * th_u + (1.0 - w_keep) * th_l[k]
        fq_k = m_up * (q_u - qn_base[k + 1])
        hp_k = C.CP_D * ex_int[k] * m_up * torch.clamp(th_u - th_l[k + 1], min=-15.0, max=15.0)
        fq_list.append(fq_k)
        hp_list.append(hp_k)
        m_prev = m_up
    return torch.stack(fq_list, dim=0), torch.stack(hp_list, dim=0)


def _ref_evap_scan(
    p_fall: torch.Tensor,
    qs_eq: torch.Tensor,
    qv_new: torch.Tensor,
    gamma_eq: torch.Tensor,
    f_cld_pred: torch.Tensor,
    om_eq: torch.Tensor,
    dm: torch.Tensor,
    conv_f: torch.Tensor,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    p_down = torch.zeros_like(p_fall[0])
    dq_list: list[torch.Tensor] = []
    for k in range(int(p_fall.shape[0]) - 1, -1, -1):
        p_down = p_down + p_fall[k]
        subsat = torch.clamp(qs_eq[k] - qv_new[k], min=0.0)
        dq_wb = subsat / gamma_eq[k]
        rh_def = torch.clamp(subsat / torch.clamp(qs_eq[k], min=1.0e-7), min=0.0, max=1.0)
        k_ev = 5.0e-6 * (1.0 - f_cld_pred[k]) * (om_eq[k] + 0.5 * (1.0 - om_eq[k]))
        r_prec = torch.clamp(p_down / dt, min=0.0)
        dq_raw = k_ev * rh_def * torch.sqrt(r_prec) * dt
        dq_k = conv_f[k] * torch.minimum(torch.minimum(p_down / dm[k], 0.5 * dq_wb), dq_raw)
        p_down = torch.clamp(p_down - dm[k] * dq_k, min=0.0)
        dq_list.append(dq_k)
    return torch.stack(dq_list[::-1], dim=0), p_down


def test_cuda_transpile_all_shaders_including_closure_scans() -> None:
    """Verify all 4 shader modules transpile cleanly to CUDA including new scan fwd/bwd kernels."""
    from aoba import kernels_ac_grid, kernels_esm, kernels_extra, kernels_physics

    expected = [
        ("kernels_physics", kernels_physics.PHYSICS_METAL_SHADER_SRC, 64),
        ("kernels_extra", kernels_extra.EXTRA_METAL_SHADER_SRC, 45),
        ("kernels_esm", kernels_esm.ESM_METAL_SHADER_SRC, 15),
        ("kernels_ac_grid", kernels_ac_grid.AC_GRID_METAL_SHADER_SRC, 22),
    ]
    for name, src, count in expected:
        cu_src, specs = transpile_metal_to_cuda(src)
        assert "AOBA_GLOBAL" in cu_src, f"{name} missing CUDA globals"
        assert len(specs) == count, f"{name}: expected {count} kernels, got {len(specs)}"
    esm_names = {s.name for s in transpile_metal_to_cuda(kernels_esm.ESM_METAL_SHADER_SRC)[1]}
    assert {
        "crm_plume_scan_fwd",
        "crm_plume_scan_bwd",
        "crm_evap_scan_fwd",
        "crm_evap_scan_bwd",
    } <= esm_names


def test_plume_and_evap_scan_fwd_bwd_parity() -> None:
    """Verify exact forward and adjoint parity on active, zero-flux, clamped, and masked columns."""
    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required for Metal/CUDA kernel parity test")

    torch.manual_seed(77)
    nz, b_cnt = 48, 32
    k_cnt = nz - 1

    # Plume scan inputs with zero-mass (col 0) and capped (col 1) edge cases
    m_raw_cpu = torch.rand((k_cnt, b_cnt), dtype=torch.float32) * 0.25
    m_raw_cpu[:, 0] = 0.0
    m_raw_cpu[:, 1] = 10.0
    m_raw_cpu.requires_grad_(True)
    m_max = torch.full((k_cnt, b_cnt), 0.12)
    alpha_ent = torch.full((nz, b_cnt), 0.12)
    pbl_gate = torch.linspace(1.0, 0.0, nz).unsqueeze(1).expand(nz, b_cnt).contiguous()
    qn_base = torch.linspace(0.018, 2.0e-5, nz).unsqueeze(1).expand(nz, b_cnt) + 1.0e-3 * torch.rand(nz, b_cnt)
    th_l = torch.linspace(295.0, 420.0, nz).unsqueeze(1).expand(nz, b_cnt) + 2.0 * torch.randn(nz, b_cnt)
    ex_int = torch.linspace(0.98, 0.45, k_cnt).unsqueeze(1).expand(k_cnt, b_cnt).contiguous()

    fq_ref, hp_ref = _ref_plume_scan(m_raw_cpu, m_max, alpha_ent, pbl_gate, qn_base, th_l, ex_int)
    w_fq = torch.randn_like(fq_ref) * 100.0
    w_hp = torch.randn_like(hp_ref) * 0.01
    (fq_ref * w_fq + hp_ref * w_hp).sum().backward()

    m_raw_gpu = m_raw_cpu.detach().to(dev).requires_grad_(True)
    fq_gpu, hp_gpu = _EntrainingPlumeScanFn.apply(
        m_raw_gpu,
        m_max.to(dev),
        alpha_ent.to(dev),
        pbl_gate.to(dev),
        qn_base.to(dev),
        th_l.to(dev),
        ex_int.to(dev),
    )
    ((fq_gpu * w_fq.to(dev) + hp_gpu * w_hp.to(dev)).sum()).backward()

    assert torch.isfinite(fq_gpu).all() and torch.isfinite(hp_gpu).all()
    assert m_raw_gpu.grad is not None and torch.isfinite(m_raw_gpu.grad).all()
    assert float((fq_gpu.cpu() - fq_ref).abs().max().item()) < 1.0e-5
    rel_hp = float((hp_gpu.cpu() - hp_ref).abs().max().item()) / max(float(hp_ref.abs().max().item()), 1.0)
    assert rel_hp < 1.0e-4
    rel_pl = float((m_raw_gpu.grad.cpu() - m_raw_cpu.grad).abs().max().item()) / max(
        float(m_raw_cpu.grad.abs().max().item()), 1.0e-8
    )
    assert rel_pl < 1.0e-4

    # Evaporation scan inputs with zero-precip (col 0), supersaturated (col 1), conv_f==0 top levels
    dt = 720.0
    pf_c = (torch.rand((nz, b_cnt)) * 0.08).clamp(min=0.0)
    pf_c[:, 0] = 0.0
    qs_c = torch.linspace(0.018, 1.0e-4, nz).unsqueeze(1).expand(nz, b_cnt).clone()
    qv_c = qs_c * (0.4 + 0.7 * torch.rand(nz, b_cnt))
    qv_c[:, 1] = qs_c[:, 1] * 1.15
    gam_c = 1.0 + 0.8 * torch.rand(nz, b_cnt)
    fcld_c = torch.rand(nz, b_cnt) * 0.7
    om_c = torch.linspace(1.0, 0.0, nz).unsqueeze(1).expand(nz, b_cnt).contiguous()
    dm_c = torch.full((nz, b_cnt), 250.0)
    conv_c = torch.ones((nz, b_cnt))
    conv_c[-10:, :] = 0.0

    in_cpu = [t.clone().requires_grad_(True) for t in (pf_c, qs_c, qv_c, gam_c, fcld_c, om_c)]
    dq_ref, pt_ref = _ref_evap_scan(*in_cpu, dm_c, conv_c, dt)
    w_dq = torch.randn_like(dq_ref) * 1.0e4
    w_pt = torch.randn_like(pt_ref) * 5.0
    (dq_ref * w_dq + pt_ref * w_pt).sum().backward()

    in_gpu = [t.detach().to(dev).requires_grad_(True) for t in (pf_c, qs_c, qv_c, gam_c, fcld_c, om_c)]
    dq_gpu, pt_gpu = _SubcloudEvapScanFn.apply(*in_gpu, dm_c.to(dev), conv_c.to(dev), dt)
    (dq_gpu * w_dq.to(dev) + pt_gpu * w_pt.to(dev)).sum().backward()

    assert torch.isfinite(dq_gpu).all() and torch.isfinite(pt_gpu).all()
    assert float((dq_gpu.cpu() - dq_ref).abs().max().item()) < 1.0e-5
    assert float((pt_gpu.cpu() - pt_ref).abs().max().item()) < 1.0e-5
    for idx, (tg, tc) in enumerate(zip(in_gpu, in_cpu)):
        assert tg.grad is not None and torch.isfinite(tg.grad).all(), f"NaN/None grad idx={idx}"
        denom = max(float(tc.grad.abs().max().item()), 1.0e-6)
        diff = float((tg.grad.cpu() - tc.grad).abs().max().item())
        assert diff / denom < 1.0e-4, f"Evap grad mismatch idx={idx}: abs={diff}, rel={diff / denom}"


def test_full_closure_gpu_vs_cpu_gradient_parity(monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify full apply_exact_conservation_closure fires fused scan kernels and matches CPU autograd."""
    import aoba.crm_self_distill as csd

    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required")

    counts = {"pl_fwd": 0, "pl_bwd": 0, "ev_fwd": 0, "ev_bwd": 0}
    orig_pl_f = csd.dispatch_crm_plume_scan_fwd_metal
    orig_pl_b = csd.dispatch_crm_plume_scan_bwd_metal
    orig_ev_f = csd.dispatch_crm_evap_scan_fwd_metal
    orig_ev_b = csd.dispatch_crm_evap_scan_bwd_metal

    def _wrap(name: str, fn):
        def _inner(**kwargs):
            counts[name] += 1
            return fn(**kwargs)
        return _inner

    monkeypatch.setattr(csd, "dispatch_crm_plume_scan_fwd_metal", _wrap("pl_fwd", orig_pl_f))
    monkeypatch.setattr(csd, "dispatch_crm_plume_scan_bwd_metal", _wrap("pl_bwd", orig_pl_b))
    monkeypatch.setattr(csd, "dispatch_crm_evap_scan_fwd_metal", _wrap("ev_fwd", orig_ev_f))
    monkeypatch.setattr(csd, "dispatch_crm_evap_scan_bwd_metal", _wrap("ev_bwd", orig_ev_b))

    torch.manual_seed(9)
    b_cnt, nz = 64, 64
    rp_cpu = torch.randn(b_cnt, 8, nz, requires_grad=True)
    rs_cpu = torch.randn(b_cnt, 3, requires_grad=True)
    ctx_cpu = [
        torch.full((nz, b_cnt), 1.0),
        torch.full((nz, b_cnt), 300.0),
        torch.linspace(1.0, 0.2, nz).unsqueeze(1).expand(nz, b_cnt).contiguous(),
        torch.full((b_cnt,), 296.0),
        torch.linspace(300.0, 580.0, nz).unsqueeze(1).expand(nz, b_cnt).contiguous(),
        torch.linspace(0.015, 1.0e-5, nz).unsqueeze(1).expand(nz, b_cnt).contiguous(),
        torch.full((nz, b_cnt), 1.0e-5),
        torch.full((nz, b_cnt), 1.0e-4),
        torch.full((nz, b_cnt), 1.0e-5),
        torch.zeros((nz, b_cnt)),
        torch.zeros((nz, b_cnt)),
        torch.full((b_cnt,), 25.0),
        torch.full((b_cnt,), 1.0e-4),
        torch.zeros((b_cnt,)),
        torch.zeros((b_cnt,)),
    ]
    out_c = apply_exact_conservation_closure(rp_cpu, rs_cpu, *ctx_cpu, 720.0)
    (out_c["theta_m"].sum() + 1.0e3 * out_c["q_n"].sum() + 5.0e3 * out_c["precip_rain"].sum()).backward()
    assert counts == {"pl_fwd": 0, "pl_bwd": 0, "ev_fwd": 0, "ev_bwd": 0}

    rp_gpu = rp_cpu.detach().to(dev).requires_grad_(True)
    rs_gpu = rs_cpu.detach().to(dev).requires_grad_(True)
    ctx_gpu = [t.to(dev) for t in ctx_cpu]
    out_g = apply_exact_conservation_closure(rp_gpu, rs_gpu, *ctx_gpu, 720.0)
    (out_g["theta_m"].sum() + 1.0e3 * out_g["q_n"].sum() + 5.0e3 * out_g["precip_rain"].sum()).backward()
    assert counts == {"pl_fwd": 1, "pl_bwd": 1, "ev_fwd": 1, "ev_bwd": 1}

    assert max(float((out_g[k].cpu() - out_c[k]).abs().max().item()) for k in out_c) < 1.0e-4
    rel_rp = float((rp_gpu.grad.cpu() - rp_cpu.grad).abs().max().item()) / max(float(rp_cpu.grad.abs().max().item()), 1.0e-8)
    rel_rs = float((rs_gpu.grad.cpu() - rs_cpu.grad).abs().max().item()) / max(float(rs_cpu.grad.abs().max().item()), 1.0e-8)
    assert rel_rp < 1.0e-4
    assert rel_rs < 1.0e-4


def test_untiled_step_surface_metal_cpu_parity() -> None:
    """Verify untiled step_surface fused GPU land kernels match CPU PyTorch fallback."""
    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required")

    torch.manual_seed(11)
    n = 128
    stype = torch.full((n,), SURF_LAND, dtype=torch.int64)
    stype[:16] = SURF_ICESHEET
    sfc_c = init_surface_state(stype, t_init=292.0, h_ml_ocean=50.0)
    sfc_c.bio.lai = torch.where(stype == SURF_LAND, torch.full((n,), 3.5), torch.zeros(n))
    sfc_g = copy.deepcopy(sfc_c)
    for k, v in vars(sfc_g).items():
        if isinstance(v, torch.Tensor):
            setattr(sfc_g, k, v.to(dev))
    for k, v in vars(sfc_g.bio).items():
        if isinstance(v, torch.Tensor):
            setattr(sfc_g.bio, k, v.to(dev))

    u1 = torch.full((n,), 4.0)
    v1 = torch.full((n,), 1.5)
    t1 = torch.full((n,), 291.0)
    q1 = torch.full((n,), 0.011)
    p1 = torch.full((n,), 99500.0)
    ps = torch.full((n,), 101000.0)
    zr = torch.full((n,), 30.0)
    sw1d = torch.full((n,), 220.0)
    sw1f = torch.full((n,), 80.0)
    sw2d = torch.full((n,), 240.0)
    sw2f = torch.full((n,), 60.0)
    lwd = torch.full((n,), 340.0)
    pr = torch.full((n,), 1.0e-5)
    psn = torch.zeros((n,))
    mu0 = torch.full((n,), 0.7)

    args_c = (u1, v1, t1, q1, p1, ps, zr, sw1d, sw1f, sw2d, sw2f, lwd, pr, psn, mu0, 284.7, 720.0)
    args_g = tuple(t.to(dev) if isinstance(t, torch.Tensor) else t for t in args_c)
    d_c = step_surface(sfc_c, *args_c)
    d_g = step_surface(sfc_g, *args_g)

    assert float((d_g.shf.cpu() - d_c.shf).abs().max().item()) < 0.05
    assert float((d_g.lhf.cpu() - d_c.lhf).abs().max().item()) < 0.05
    assert float((sfc_g.t_canopy.cpu() - sfc_c.t_canopy).abs().max().item()) < 1.0e-3
    assert float((sfc_g.t_gnd_skin.cpu() - sfc_c.t_gnd_skin).abs().max().item()) < 1.0e-3


def test_coupled_ac_bc_10_steps_stability_and_tf32() -> None:
    """Verify 10 coupled AC/BC steps run finite and stable after sync/closure optimizations."""
    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required")

    hw = apply_runtime_tuning(dev)
    assert hw.backend == dev.type
    if dev.type == "cuda":
        assert torch.backends.cuda.matmul.allow_tf32 is True

    d = default_config_dict()
    d["grid"]["glevel"] = 3
    d["grid"]["nz"] = 32
    d["grid"]["use_earth2014"] = False
    d["grid"]["enable_ogcm"] = True
    d["grid"]["ocean_glevel"] = 3
    d["grid"]["ocean_nz"] = 12
    d["grid"]["atmos_grid_mode"] = "ac"
    d["grid"]["ocean_grid_mode"] = "bc"
    cfg, _ = build_configs_from_dict(d)
    model = init_aoba_model(cfg, device=dev, dtype=torch.float32)

    for _ in range(10):
        diag = step_aoba_model(model, compute_diagnostics=True)
    assert torch.isfinite(model.atmos.u_edge).all()
    assert model.atmos.u_xyz is not None and torch.isfinite(model.atmos.u_xyz).all()
    assert model.ogcm is not None and torch.isfinite(model.ogcm.temp).all()
    assert abs(float(diag.global_mean_olr_wm2)) < 500.0


def test_explicit_lightning_hadv_simd_parity() -> None:
    """Verify fused 2D SIMD lightning horizontal advection matches per-substep ping-pong kernel."""
    from aoba.kernels import _get_gpu_lib

    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required")
    lib = _get_gpu_lib(dev)
    if lib is None or not hasattr(lib, "explicit_lightning_hadv_simd_2d"):
        pytest.skip("Compiled GPU library with explicit_lightning_hadv_simd_2d required")

    torch.manual_seed(17)
    nz, nc, ny, nx, n_sub = 32, 24, 1, 16, 32
    dt, dx, dy, cfl_lim = 720.0, 2000.0, 2000.0, 0.4
    dt_sub = dt / float(n_sub)
    c_max_x = cfl_lim * dx / dt_sub
    c_max_y = cfl_lim * dy / dt_sub

    q_in = torch.rand((5, nz, nc, ny, nx), device=dev, dtype=torch.float32) * 1.0e-3
    u_b = (torch.randn((nz, nc, ny, nx), device=dev, dtype=torch.float32) * 8.0).contiguous()
    v_b = torch.zeros_like(u_b)

    q_ping = q_in.clone()
    q_pong = torch.empty_like(q_in)
    tot_h = 5 * nz * nc * ny * nx
    for _ in range(n_sub):
        lib.explicit_lightning_hadv_step(
            q_ping,
            q_pong,
            u_b,
            v_b,
            [nz, nc, ny, nx],
            [1, 0, 0, 0],
            [dt_sub, c_max_x, c_max_y, 1.0 / dx],
            [1.0 / dy, 0.0, 0.0, 0.0],
            threads=tot_h,
        )
        q_ping, q_pong = q_pong, q_ping

    q_simd_out = torch.empty_like(q_in)
    rows_per_tg = 32 // nx
    n_tg = (5 * nz * nc + rows_per_tg - 1) // rows_per_tg
    lib.explicit_lightning_hadv_simd_2d(
        q_in,
        q_simd_out,
        u_b,
        [nz, nc, nx, n_sub],
        [dt_sub / dx, c_max_x, 0.0, 0.0],
        threads=(n_tg * 32,),
        group_size=(32,),
    )

    assert torch.isfinite(q_simd_out).all()
    assert float((q_simd_out - q_ping).abs().max().item()) < 1.0e-5


def test_crm_fct_multi_11_parity() -> None:
    """Verify fused 11-tracer FCT kernel matches quad+quad+pair+advect across compact and large nz and cache reuse."""
    from aoba.kernels import (
        dispatch_crm_fct_advect_metal,
        dispatch_crm_fct_multi_metal,
        dispatch_crm_fct_pair_metal,
        dispatch_crm_fct_quad_metal,
    )

    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required")

    torch.manual_seed(23)
    nc, ny, nx = 8, 1, 16
    dx, dy, dt = 2000.0, 2000.0, 4.0
    for nz in (44, 56):
        rho_old = torch.linspace(1.2, 0.1, nz, device=dev).view(nz, 1, 1, 1).expand(nz, nc, ny, nx).contiguous()
        rho_new = (rho_old * (1.0 + 1.0e-3 * torch.randn_like(rho_old))).contiguous()
        fx = (torch.randn(nz, nc, ny, nx, device=dev) * 2.0).contiguous()
        fy = torch.zeros_like(fx)
        fz = (torch.randn(nz + 1, nc, ny, nx, device=dev) * 0.5).contiguous()
        fz[0].zero_()
        fz[-1].zero_()
        dz_c = torch.full((nz,), 300.0, device=dev)

        qs = tuple((torch.rand(nz, nc, ny, nx, device=dev) * 1.0e-2).contiguous() for _ in range(11))
        q0_r, q1_r, q2_r, q3_r = dispatch_crm_fct_quad_metal(
            qs[0], qs[1], qs[2], qs[3], rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=True
        )
        q4_r, q5_r, q6_r, q7_r = dispatch_crm_fct_quad_metal(
            qs[4], qs[5], qs[6], qs[7], rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=True
        )
        q8_r, q9_r = dispatch_crm_fct_pair_metal(
            qs[8], qs[9], rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt
        )
        q10_r = dispatch_crm_fct_advect_metal(
            qs[10].unsqueeze(0), rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt
        ).squeeze(0)
        ref = (q0_r, q1_r, q2_r, q3_r, q4_r, q5_r, q6_r, q7_r, q8_r, q9_r, q10_r)

        # Check numerical parity first, then verify chained calls with clone_out=False
        # alternate banks (b0 -> b1 -> b0) in _FCT_MULTI_WS_CACHE so output never aliases input.
        out = dispatch_crm_fct_multi_metal(
            qs, rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=False
        )
        assert len(out) == 11
        for a, b in zip(out, ref):
            assert float((a - b).abs().max().item()) < 1.0e-5
        out2 = dispatch_crm_fct_multi_metal(
            out, rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=False
        )
        assert out2[0].data_ptr() != out[0].data_ptr()
        out3 = dispatch_crm_fct_multi_metal(
            out2, rho_old, rho_new, fx, fy, fz, dx, dy, dz_c, dt, clone_out=False
        )
        assert out3[0].data_ptr() == out[0].data_ptr()
        assert out3[0].data_ptr() != out2[0].data_ptr()


def test_closure_2head_shared_ctx_parity() -> None:
    """Verify dual-head [2*B] closure output with [nz, B] shared context matches explicit .repeat() parity."""
    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required")

    torch.manual_seed(31)
    b_cnt, nz = 48, 64
    rp_1 = torch.randn(2 * b_cnt, 8, nz, device=dev, requires_grad=True)
    rs_1 = torch.randn(2 * b_cnt, 3, device=dev, requires_grad=True)
    rp_2 = rp_1.detach().clone().requires_grad_(True)
    rs_2 = rs_1.detach().clone().requires_grad_(True)

    ctx_shared = [
        torch.full((nz, b_cnt), 1.0, device=dev),
        torch.full((nz, b_cnt), 300.0, device=dev),
        torch.linspace(1.0, 0.2, nz, device=dev).unsqueeze(1).expand(nz, b_cnt).contiguous(),
        torch.full((b_cnt,), 296.0, device=dev),
        torch.linspace(300.0, 580.0, nz, device=dev).unsqueeze(1).expand(nz, b_cnt).contiguous(),
        torch.linspace(0.015, 1.0e-5, nz, device=dev).unsqueeze(1).expand(nz, b_cnt).contiguous(),
        torch.full((nz, b_cnt), 1.0e-5, device=dev),
        torch.full((nz, b_cnt), 1.0e-4, device=dev),
        torch.full((nz, b_cnt), 1.0e-5, device=dev),
        torch.zeros((nz, b_cnt), device=dev),
        torch.zeros((nz, b_cnt), device=dev),
        torch.full((b_cnt,), 25.0, device=dev),
        torch.full((b_cnt,), 1.0e-4, device=dev),
        torch.zeros((b_cnt,), device=dev),
        torch.zeros((b_cnt,), device=dev),
    ]
    ctx_repeated = [t.repeat(1, 2) if t.ndim == 2 else t.repeat(2) for t in ctx_shared]

    out_shared = apply_exact_conservation_closure(rp_1, rs_1, *ctx_shared, 720.0)
    (out_shared["theta_m"].sum() + 1.0e3 * out_shared["q_n"].sum() + 5.0e3 * out_shared["precip_rain"].sum()).backward()

    out_rep = apply_exact_conservation_closure(rp_2, rs_2, *ctx_repeated, 720.0)
    (out_rep["theta_m"].sum() + 1.0e3 * out_rep["q_n"].sum() + 5.0e3 * out_rep["precip_rain"].sum()).backward()

    for k in out_rep:
        assert float((out_shared[k] - out_rep[k]).abs().max().item()) < 1.0e-5
    assert rp_1.grad is not None and rp_2.grad is not None
    assert rs_1.grad is not None and rs_2.grad is not None
    assert float((rp_1.grad - rp_2.grad).abs().max().item()) < 1.0e-5
    assert float((rs_1.grad - rs_2.grad).abs().max().item()) < 1.0e-5
