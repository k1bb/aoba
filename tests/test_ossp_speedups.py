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


def _ref_qsat_cc(
    t_in: torch.Tensor, p_ref_t: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    t_c = torch.clamp(t_in, min=180.0, max=340.0)
    es_w = C.E_TRIPLE * torch.exp(
        torch.clamp(17.67 * (t_c - C.T_FREEZE) / torch.clamp(t_c - 29.65, min=20.0), -25.0, 12.0)
    )
    es_i = C.E_TRIPLE * torch.exp(
        torch.clamp(21.875 * (t_c - C.T_FREEZE) / torch.clamp(t_c - 7.66, min=20.0), -25.0, 12.0)
    )
    inv_t_span = 1.0 / max(float(C.T_FREEZE - C.T_ICE_ALL), 1.0)
    om = torch.clamp((t_c - C.T_ICE_ALL) * inv_t_span, min=0.0, max=1.0)
    es = om * es_w + (1.0 - om) * es_i
    qs = torch.clamp(C.EPS_WATER * es / torch.clamp(p_ref_t - es, min=100.0), min=1.0e-7, max=0.10)
    l_eff = C.L_V0 + (1.0 - om) * C.L_F0
    gamma = 1.0 + (l_eff / C.CP_D) * ((l_eff * qs) / (C.R_V * t_c * t_c))
    return qs, om, l_eff, gamma


def _ref_plume_scan(
    m_up_all: torch.Tensor,
    f_out_all: torch.Tensor,
    f_sed_col: torch.Tensor,
    qn_base: torch.Tensor,
    th_l: torch.Tensor,
    ex_safe: torch.Tensor,
    ex_int: torch.Tensor,
    p_env: torch.Tensor,
    dm: torch.Tensor,
    u_pre: torch.Tensor,
    v_pre: torch.Tensor,
) -> tuple[torch.Tensor, ...]:
    m_prev = torch.zeros_like(qn_base[0])
    q_u = torch.zeros_like(qn_base[0])
    th_u = torch.zeros_like(th_l[0])
    u_u = torch.zeros_like(u_pre[0])
    v_u = torch.zeros_like(v_pre[0])
    fq_dn_l: list[torch.Tensor] = []
    fq_up_l: list[torch.Tensor] = []
    h_pl_l: list[torch.Tensor] = []
    fu_pl_l: list[torch.Tensor] = []
    fv_pl_l: list[torch.Tensor] = []
    qout_l: list[torch.Tensor] = []
    qice_l: list[torch.Tensor] = []
    dqdet_l: list[torch.Tensor] = []
    for k in range(int(m_up_all.shape[0])):
        m_up = torch.clamp(m_up_all[k], min=0.0)
        f_out = torch.clamp(f_out_all[k], min=0.0, max=1.0)
        fsed = torch.clamp(f_sed_col, min=0.0, max=1.0)
        m_ret = torch.minimum(m_prev, m_up)
        w_keep = torch.where(
            m_up > 1.0e-12,
            torch.clamp(m_ret / torch.clamp(m_up, min=1.0e-12), min=0.0, max=1.0),
            torch.zeros_like(m_up),
        )
        q_u_mix = w_keep * q_u + (1.0 - w_keep) * qn_base[k]
        th_u_mix = w_keep * th_u + (1.0 - w_keep) * th_l[k]
        u_u_mix = w_keep * u_u + (1.0 - w_keep) * u_pre[k]
        v_u_mix = w_keep * v_u + (1.0 - w_keep) * v_pre[k]

        t_u_dry = torch.clamp(th_u_mix * ex_safe[k + 1], min=180.0, max=340.0)
        qs_0, _, leff_0, gam_0 = _ref_qsat_cc(t_u_dry, p_env[k + 1])
        dq_1 = torch.clamp((q_u_mix - qs_0) / gam_0, min=torch.zeros_like(q_u_mix), max=q_u_mix)
        t_u1 = torch.clamp(t_u_dry + (leff_0 / C.CP_D) * dq_1, min=180.0, max=340.0)
        qs_1, om_1, _, gam_1 = _ref_qsat_cc(t_u1, p_env[k + 1])
        dq_cond_u = torch.clamp(
            dq_1 + ((q_u_mix - dq_1) - qs_1) / gam_1, min=torch.zeros_like(q_u_mix), max=q_u_mix,
        )
        dq_out_u = f_out * dq_cond_u
        dq_det_u = (1.0 - f_out) * dq_cond_u
        q_u_next = torch.clamp(q_u_mix - dq_out_u, min=0.0)
        l_out_u = C.L_V0 + fsed * (1.0 - om_1) * C.L_F0
        th_u_next = th_u_mix + (l_out_u / (C.CP_D * ex_safe[k + 1])) * dq_out_u

        fq_dn_l.append(m_up * (q_u_mix - qn_base[k + 1]))
        fq_up_l.append(m_up * (q_u_next - qn_base[k + 1]))
        h_pl_l.append(m_up * C.CP_D * (th_u_mix - th_l[k + 1]) * ex_int[k])
        fu_pl_l.append(m_up * (u_u_mix - u_pre[k + 1]))
        fv_pl_l.append(m_up * (v_u_mix - v_pre[k + 1]))
        qout_l.append((m_up * dq_out_u) / dm[k + 1])
        qice_l.append((m_up * dq_out_u * (1.0 - om_1)) / dm[k + 1])
        dqdet_l.append(dq_det_u)
        q_u = q_u_next
        th_u = th_u_next
        u_u = u_u_mix
        v_u = v_u_mix
        m_prev = m_up
    return (
        torch.stack(fq_dn_l, dim=0),
        torch.stack(fq_up_l, dim=0),
        torch.stack(h_pl_l, dim=0),
        torch.stack(fu_pl_l, dim=0),
        torch.stack(fv_pl_l, dim=0),
        torch.stack(qout_l, dim=0),
        torch.stack(qice_l, dim=0),
        torch.stack(dqdet_l, dim=0),
    )


def _ref_evap_scan(
    p_fall: torch.Tensor,
    p_fall_ice: torch.Tensor,
    w_evap: torch.Tensor,
    t_base: torch.Tensor,
    dm: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    p_down = torch.zeros_like(p_fall[0])
    pi_down = torch.zeros_like(p_fall[0])
    dq_list: list[torch.Tensor] = []
    dt_list: list[torch.Tensor] = []
    for k in range(int(p_fall.shape[0]) - 1, -1, -1):
        pb = p_down + p_fall[k]
        pib = pi_down + p_fall_ice[k]
        we = w_evap[k]
        dm_evap = torch.where(
            (pb > 1.0e-12) & (we > 1.0e-12),
            (pb * we) / torch.clamp(pb + we, min=1.0e-12),
            torch.zeros_like(pb),
        )
        f_ice_p = torch.where(pb > 1.0e-12, torch.clamp(pib / torch.clamp(pb, min=1.0e-12), 0.0, 1.0), torch.zeros_like(pb))
        dm_sub_ice = dm_evap * f_ice_p
        p_after = torch.clamp(pb - dm_evap, min=0.0)
        pi_after = torch.clamp(pib - dm_sub_ice, min=0.0)
        inv_cp_dm = 1.0 / (C.CP_D * dm[k])
        t_after = t_base[k] - (C.L_V0 * dm_evap + C.L_F0 * dm_sub_ice) * inv_cp_dm
        m_melt_cap = (C.CP_D * dm[k] / C.L_F0) * torch.clamp(t_after - C.T_FREEZE, min=0.0)
        dm_melt = torch.minimum(pi_after, m_melt_cap)
        dq_list.append(dm_evap / dm[k])
        dt_list.append(-(C.L_V0 * dm_evap + C.L_F0 * (dm_sub_ice + dm_melt)) * inv_cp_dm)
        p_down = p_after
        pi_down = torch.clamp(pi_after - dm_melt, min=0.0)
    return torch.stack(dq_list[::-1], dim=0), torch.stack(dt_list[::-1], dim=0), p_down, pi_down


def test_cuda_transpile_all_shaders_including_closure_scans() -> None:
    """Verify all 4 shader modules transpile cleanly to CUDA including new scan fwd/bwd kernels."""
    from aoba import kernels, kernels_ac_grid, kernels_esm, kernels_extra, kernels_physics
    from aoba.kernels_cuda import _CONVERTER_BY_KIND

    expected = [
        ("kernels_physics", kernels_physics.PHYSICS_METAL_SHADER_SRC, 95),
        ("kernels_extra", kernels_extra.EXTRA_METAL_SHADER_SRC, 81),
        ("kernels_esm", kernels_esm.ESM_METAL_SHADER_SRC, 18),
        ("kernels_ac_grid", kernels_ac_grid.AC_GRID_METAL_SHADER_SRC, 39),
    ]
    spec_names_by_mod: dict[str, set[str]] = {}
    all_specs = []
    for name, src, count in expected:
        cu_src, specs = transpile_metal_to_cuda(src)
        assert "AOBA_GLOBAL" in cu_src, f"{name} missing CUDA globals"
        assert len(specs) == count, f"{name}: expected {count} kernels, got {len(specs)}"
        spec_names_by_mod[name] = {s.name for s in specs}
        all_specs.extend(specs)
    _, main_specs = transpile_metal_to_cuda(kernels._METAL_THOMAS_SRC)
    all_specs.extend(main_specs)
    missing_kinds = {p.kind for s in all_specs for p in s.params} - set(_CONVERTER_BY_KIND)
    assert not missing_kinds, f"Missing parameter converters in _CONVERTER_BY_KIND: {missing_kinds}"
    assert "scvt_storm_smag_ex_cell" in spec_names_by_mod["kernels_extra"]
    assert "scvt_fast_cell_hevi_tz12" in spec_names_by_mod["kernels_extra"]
    assert "scvt_fast_edge_k8" in spec_names_by_mod["kernels_extra"]
    assert "crm_2d_fct_simd_11_48_shared" in spec_names_by_mod["kernels_extra"]
    assert "conv_cmt_col" in spec_names_by_mod["kernels_extra"]
    assert {"crm_3d_fct_rk3_delta", "crm_3d_fct_rk3_flux_add"} <= set(spec_names_by_mod["kernels_extra"])
    assert "ogcm_fct_prep_qp" in spec_names_by_mod["kernels_physics"]
    assert "scvt_rk3_prep_cell_tz8" in spec_names_by_mod["kernels_physics"]
    assert "meso_mol_ke_heat_cell" in spec_names_by_mod["kernels_physics"]
    assert "ogcm_bc_build_vert_wet_cache" in spec_names_by_mod["kernels_ac_grid"]
    assert {
        "crm_plume_scan_fwd",
        "crm_plume_scan_bwd",
        "crm_evap_scan_fwd",
        "crm_evap_scan_bwd",
    } <= spec_names_by_mod["kernels_esm"]


def test_plume_and_evap_scan_fwd_bwd_parity() -> None:
    """Verify exact forward and adjoint parity on parameter-free conserved streamtube & evap/melt scans."""
    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required for Metal/CUDA kernel parity test")

    torch.manual_seed(77)
    nz, b_cnt = 48, 32
    k_cnt = nz - 1

    m_up_cpu = (torch.rand((k_cnt, b_cnt), dtype=torch.float32) * 0.25)
    m_up_cpu[:, 0] = 0.0
    m_up_cpu.requires_grad_(True)
    f_out_cpu = torch.sigmoid(torch.randn((k_cnt, b_cnt), dtype=torch.float32)).requires_grad_(True)
    f_sed_cpu = torch.sigmoid(torch.randn((b_cnt,), dtype=torch.float32)).requires_grad_(True)
    qn_base = torch.linspace(0.018, 2.0e-5, nz).unsqueeze(1).expand(nz, b_cnt) + 1.0e-3 * torch.rand(nz, b_cnt)
    th_l = torch.linspace(295.0, 420.0, nz).unsqueeze(1).expand(nz, b_cnt) + 2.0 * torch.randn(nz, b_cnt)
    ex_safe = torch.linspace(0.99, 0.44, nz).unsqueeze(1).expand(nz, b_cnt).contiguous()
    ex_int = (0.5 * (ex_safe[:-1] + ex_safe[1:])).contiguous()
    p_env = (C.P_REF * torch.pow(ex_safe, 3.5)).contiguous()
    dm_p = torch.full((nz, b_cnt), 250.0)
    u_pre = torch.linspace(-10.0, 20.0, nz).unsqueeze(1).expand(nz, b_cnt) + 2.0 * torch.randn(nz, b_cnt)
    v_pre = torch.linspace(5.0, -12.0, nz).unsqueeze(1).expand(nz, b_cnt) + 1.5 * torch.randn(nz, b_cnt)

    fq_dn_r, fq_up_r, hp_r, fu_r, fv_r, qout_r, qice_r, dqdet_r = _ref_plume_scan(
        m_up_cpu, f_out_cpu, f_sed_cpu, qn_base, th_l, ex_safe, ex_int, p_env, dm_p, u_pre, v_pre,
    )
    w_fq = torch.randn_like(fq_dn_r) * 100.0
    w_fu = torch.randn_like(fq_up_r) * 80.0
    w_hp = torch.randn_like(hp_r) * 0.01
    w_fup = torch.randn_like(fu_r) * 0.5
    w_fvp = torch.randn_like(fv_r) * 0.5
    w_qo = torch.randn_like(qout_r) * 500.0
    w_qi = torch.randn_like(qice_r) * 500.0
    w_qd = torch.randn_like(dqdet_r) * 200.0
    (
        fq_dn_r * w_fq + fq_up_r * w_fu + hp_r * w_hp + fu_r * w_fup + fv_r * w_fvp
        + qout_r * w_qo + qice_r * w_qi + dqdet_r * w_qd
    ).sum().backward()

    m_up_gpu = m_up_cpu.detach().to(dev).requires_grad_(True)
    f_out_gpu = f_out_cpu.detach().to(dev).requires_grad_(True)
    f_sed_gpu = f_sed_cpu.detach().to(dev).requires_grad_(True)
    fq_dn_g, fq_up_g, hp_g, fu_g, fv_g, qout_g, qice_g, dqdet_g = _EntrainingPlumeScanFn.apply(
        m_up_gpu, f_out_gpu, f_sed_gpu, qn_base.to(dev), th_l.to(dev),
        ex_safe.to(dev), ex_int.to(dev), p_env.to(dev), dm_p.to(dev),
        u_pre.to(dev), v_pre.to(dev),
    )
    (
        fq_dn_g * w_fq.to(dev) + fq_up_g * w_fu.to(dev) + hp_g * w_hp.to(dev)
        + fu_g * w_fup.to(dev) + fv_g * w_fvp.to(dev)
        + qout_g * w_qo.to(dev) + qice_g * w_qi.to(dev) + dqdet_g * w_qd.to(dev)
    ).sum().backward()

    for tg, tr in (
        (fq_dn_g, fq_dn_r), (fq_up_g, fq_up_r), (fu_g, fu_r), (fv_g, fv_r),
        (qout_g, qout_r), (qice_g, qice_r), (dqdet_g, dqdet_r),
    ):
        assert torch.isfinite(tg).all()
        assert float((tg.cpu() - tr).abs().max().item()) < 1.0e-4
    assert torch.isfinite(hp_g).all()
    assert float((hp_g.cpu() - hp_r).abs().max().item()) / max(float(hp_r.abs().max().item()), 1.0) < 1.0e-4
    for nm, tg, tc in (("m_up", m_up_gpu, m_up_cpu), ("f_out", f_out_gpu, f_out_cpu), ("f_sed", f_sed_gpu, f_sed_cpu)):
        assert tg.grad is not None and torch.isfinite(tg.grad).all(), f"Non-finite plume grad {nm}"
        denom = max(float(tc.grad.abs().max().item()), 1.0e-6)
        assert float((tg.grad.cpu() - tc.grad).abs().max().item()) / denom < 5.0e-4

    # Evaporation & Stefan melting scan inputs
    pf_c = (torch.rand((nz, b_cnt)) * 0.25).clamp(min=0.0)
    pf_c[:, 0] = 0.0
    pfi_c = pf_c * torch.linspace(0.0, 1.0, nz).unsqueeze(1)
    we_c = (torch.rand((nz, b_cnt)) * 0.15).clamp(min=0.0)
    tb_c = torch.linspace(298.0, 220.0, nz).unsqueeze(1).expand(nz, b_cnt).contiguous()
    dm_c = torch.full((nz, b_cnt), 250.0)

    in_cpu = [t.clone().requires_grad_(True) for t in (pf_c, pfi_c, we_c, tb_c)]
    dq_r, dt_r, pt_r, mi_r = _ref_evap_scan(*in_cpu, dm_c)
    w_dq = torch.randn_like(dq_r) * 1.0e4
    w_dt = torch.randn_like(dt_r) * 10.0
    w_pt = torch.randn_like(pt_r) * 5.0
    w_mi = torch.randn_like(mi_r) * 5.0
    (dq_r * w_dq + dt_r * w_dt + pt_r * w_pt + mi_r * w_mi).sum().backward()

    in_gpu = [t.detach().to(dev).requires_grad_(True) for t in (pf_c, pfi_c, we_c, tb_c)]
    dq_g, dt_g, pt_g, mi_g = _SubcloudEvapScanFn.apply(*in_gpu, dm_c.to(dev))
    (dq_g * w_dq.to(dev) + dt_g * w_dt.to(dev) + pt_g * w_pt.to(dev) + mi_g * w_mi.to(dev)).sum().backward()

    for tg, tr in ((dq_g, dq_r), (dt_g, dt_r), (pt_g, pt_r), (mi_g, mi_r)):
        assert torch.isfinite(tg).all()
        assert float((tg.cpu() - tr).abs().max().item()) < 1.0e-4
    for idx, (tg, tc) in enumerate(zip(in_gpu, in_cpu)):
        assert tg.grad is not None and torch.isfinite(tg.grad).all(), f"NaN/None grad idx={idx}"
        denom = max(float(tc.grad.abs().max().item()), 1.0e-6)
        assert float((tg.grad.cpu() - tc.grad).abs().max().item()) / denom < 5.0e-4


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
    rp_cpu = torch.randn(b_cnt, 10, nz, requires_grad=True)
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

    assert max(float((out_g[k].cpu() - out_c[k]).abs().max().item()) for k in out_c) < 2.0e-4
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
    rp_1 = torch.randn(2 * b_cnt, 10, nz, device=dev, requires_grad=True)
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


def test_ocean_bc_grid_vert_kind_gpu_vs_cpu_parity() -> None:
    """Verify ocean bc vert_kind cache and fused kernels match CPU reference."""
    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required for ocean bc parity test")

    from aoba import constants as C
    from aoba.kernels import _get_gpu_lib, _get_scvt_mesh_cache
    from aoba.kernels_ac_grid import (
        get_ogcm_bc_gpu_mesh_ext,
        get_ogcm_bc_gpu_vert_wet_cache,
    )
    from aoba.ocean_bc_grid import (
        _prepare_bgrid_static_cache,
        compute_bgrid_vert_biharmonic,
        couple_ogcm_bc_helmholtz,
        sync_ogcm_post_barotropic_vert_velocity,
    )
    from aoba.ocean_ogcm import init_ogcm_state
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.surface import SURF_LAND, SURF_OCEAN, init_surface_state

    def _build_state(target_dev):
        mesh = build_scvt_mesh(glevel=2, device=target_dev)
        lat = mesh.lat_cell
        lon = mesh.lon_cell
        is_land = (lat > -0.3) & (lat < 0.7) & (lon > -0.6) & (lon < 0.6)
        mesh.surf_type = torch.where(
            is_land,
            torch.full_like(mesh.surf_type, SURF_LAND),
            torch.full_like(mesh.surf_type, SURF_OCEAN),
        )
        mesh.z_bed = torch.where(
            is_land,
            torch.full((mesh.n_cells,), 300.0, device=target_dev),
            -3500.0 + 1500.0 * torch.cos(2.0 * lon),
        )
        sfc = init_surface_state(mesh.surf_type, t_init=290.0, h_ml_ocean=50.0)
        sfc.t_ocean_ml = torch.clamp(
            274.0 + 26.0 * (torch.cos(lat) ** 2), min=C.T_FREEZE_OCEAN + 0.5
        )
        ogcm = init_ogcm_state(sfc, mesh, nz_ocn=4, grid_mode="bc")
        wet_cf = ogcm.wet_c.to(torch.float32)
        wet_ef = ogcm.wet_e.to(torch.float32)
        wet_int_ef = (ogcm.wet_e[:-1] & ogcm.wet_e[1:]).to(torch.float32)
        h_e_safe = torch.clamp(ogcm.h_e, min=1.0)
        dz_int_e = 0.5 * (h_e_safe[:-1] + h_e_safe[1:])
        tau_woh = torch.zeros_like(wet_ef)
        tau_woh[0] = wet_ef[0] / h_e_safe[0]
        cache = {"dz_int_e": dz_int_e}
        bcs = _prepare_bgrid_static_cache(
            mesh, ogcm, cache, wet_ef, wet_int_ef, h_e_safe, tau_woh, 2.5e-3
        )
        return mesh, ogcm, wet_cf, wet_ef, bcs

    mesh_c, ogcm_c, wet_cf_c, wet_ef_c, bcs_c = _build_state("cpu")
    mesh_g, ogcm_g, wet_cf_g, wet_ef_g, bcs_g = _build_state(dev)
    nzo, ne, nv = int(ogcm_c.u_edge.shape[0]), mesh_c.n_edges, mesh_c.n_verts

    lib_g = _get_gpu_lib(dev)
    mc_g = _get_scvt_mesh_cache(mesh_g)
    ext_g = get_ogcm_bc_gpu_mesh_ext(mesh_g, mc_g)
    vw = get_ogcm_bc_gpu_vert_wet_cache(lib_g, mesh_g, mc_g, ext_g, wet_ef_g)
    vk_vals = set(vw["vert_kind"].detach().cpu().reshape(-1).tolist())
    assert {0, 1, 2} <= vk_vals, f"Expected dry(0), coast(1), and interior(2) in vert_kind, got {vk_vals}"

    torch.manual_seed(101)
    u_v_cpu = torch.randn(3, nzo, nv, dtype=torch.float32) * 0.4
    u_c_cpu = torch.randn(nzo, ne, dtype=torch.float32) * 0.4 * wet_ef_c
    u_new_cpu = u_c_cpu + torch.randn(nzo, ne, dtype=torch.float32) * 0.08 * wet_ef_c
    u_v_gpu = u_v_cpu.to(dev)
    u_c_gpu = u_c_cpu.to(dev)
    u_new_gpu = u_new_cpu.to(dev)

    visc_c = compute_bgrid_vert_biharmonic(mesh_c, u_v_cpu, wet_ef_c, 1.0, 2.0e-2, 5.0e-3)
    visc_g = compute_bgrid_vert_biharmonic(mesh_g, u_v_gpu, wet_ef_g, 1.0, 2.0e-2, 5.0e-3).cpu()
    assert float((visc_c - visc_g).abs().max().item()) < 1.0e-4

    uc_c, uv_c = couple_ogcm_bc_helmholtz(mesh_c, u_c_cpu, u_v_cpu, wet_cf_c, wet_ef_c, bcs_c)
    uc_g, uv_g = couple_ogcm_bc_helmholtz(mesh_g, u_c_gpu, u_v_gpu, wet_cf_g, wet_ef_g, bcs_g)
    assert float((uc_c - uc_g.cpu()).abs().max().item()) < 1.0e-4
    assert float((uv_c - uv_g.cpu()).abs().max().item()) < 1.0e-4

    uv_sync_c = sync_ogcm_post_barotropic_vert_velocity(mesh_c, u_v_cpu, u_new_cpu, u_c_cpu, wet_ef_c)
    uv_sync_g = sync_ogcm_post_barotropic_vert_velocity(mesh_g, u_v_gpu, u_new_gpu, u_c_gpu, wet_ef_g).cpu()
    assert float((uv_sync_c - uv_sync_g).abs().max().item()) < 1.0e-4


def test_ogcm_fct_prep_qp_gpu_vs_cpu_parity() -> None:
    """Verify GPU ogcm_fct_prep_qp + dispatch_ogcm_fct_zstar_metal matches CPU FCT+z*."""
    dev = _gpu_device()
    if dev is None:
        pytest.skip("GPU backend (MPS or CUDA) required for OGCM FCT parity test")

    from aoba.kernels import _get_gpu_lib, dispatch_ogcm_fct_zstar_metal
    from aoba.kernels_physics import _launch_1d_256
    from aoba.ocean_ogcm import _ogcm_advect_fct_zstar_batch, init_ogcm_state
    from aoba.scvt_mesh import build_scvt_mesh
    from aoba.surface import SURF_LAND, SURF_OCEAN, init_surface_state

    def _build(target_dev):
        mesh = build_scvt_mesh(glevel=2, device=target_dev)
        is_land = (mesh.lat_cell > -0.2) & (mesh.lat_cell < 0.6) & (mesh.lon_cell > -0.5) & (mesh.lon_cell < 0.5)
        mesh.surf_type = torch.where(
            is_land,
            torch.full_like(mesh.surf_type, SURF_LAND),
            torch.full_like(mesh.surf_type, SURF_OCEAN),
        )
        mesh.z_bed = torch.where(
            is_land,
            torch.full((mesh.n_cells,), 200.0, device=target_dev),
            torch.full((mesh.n_cells,), -3000.0, device=target_dev),
        )
        sfc = init_surface_state(mesh.surf_type, t_init=285.0, h_ml_ocean=50.0)
        ogcm = init_ogcm_state(sfc, mesh, nz_ocn=6, grid_mode="bc")
        return mesh, ogcm

    mesh_c, ogcm_c = _build("cpu")
    mesh_g, ogcm_g = _build(dev)
    nzo, nc, ne = int(ogcm_c.h_c.shape[0]), mesh_c.n_cells, mesh_c.n_edges

    torch.manual_seed(202)
    wet_cf_c = ogcm_c.wet_c.to(torch.float32)
    wet_ef_c = ogcm_c.wet_e.to(torch.float32)
    wet_int_cf_c = (ogcm_c.wet_c[:-1] & ogcm_c.wet_c[1:]).to(torch.float32)
    wet_int_ef_c = (ogcm_c.wet_e[:-1] & ogcm_c.wet_e[1:]).to(torch.float32)

    q_c = torch.stack([
        (285.0 + 5.0 * torch.randn(nzo, nc)) * wet_cf_c,
        (34.7 + 0.5 * torch.randn(nzo, nc)) * wet_cf_c,
    ], dim=0)
    q_comp_c = torch.randn(2, nzo, nc) * 1.0e-3 * wet_cf_c
    f_nl_c = torch.randn(2, nzo - 1, nc) * 1.0e-6 * wet_int_cf_c
    h_u_edge_c = torch.randn(nzo, ne) * 2.0 * wet_ef_c
    sx_int_c = torch.randn(nzo - 1, ne) * 1.0e-3 * wet_int_ef_c
    w_star_c = torch.zeros(nzo + 1, nc)
    w_star_c[1:-1] = torch.randn(nzo - 1, nc) * 1.0e-4 * wet_int_cf_c
    h_e_c = torch.clamp(ogcm_c.h_e, min=1.0)
    h_old_z_c = torch.clamp(ogcm_c.h_c, min=1.0)
    h_new_z_c = h_old_z_c + 0.02 * torch.randn(nzo, nc) * wet_cf_c
    dz_c_int_c = 0.5 * (h_old_z_c[:-1] + h_old_z_c[1:])
    inv_dc_edge_c = (1.0 / torch.clamp(mesh_c.dc_edge, min=1.0)).to(torch.float32)
    q_ref_c = torch.tensor([278.0, 34.7], dtype=torch.float32).view(2, 1, 1)
    inv_area_c = (1.0 / torch.clamp(mesh_c.area_cell.to(torch.float32), min=1.0))
    c0_c = mesh_c.cells_on_edge[:, 0].to(torch.int32)
    c1_c = mesh_c.cells_on_edge[:, 1].to(torch.int32)
    eoc_c = mesh_c.edges_on_cell.to(torch.int32)
    active_eoc_c = (mesh_c.edge_sign_on_cell != 0.0)
    div_w_c = (
        mesh_c.edge_sign_on_cell.to(torch.float32)
        * mesh_c.dv_edge.to(torch.float32)[mesh_c.edges_on_cell]
        * inv_area_c.unsqueeze(-1)
    )
    w_vor_edge_c = 0.5 * mesh_c.dc_edge.to(torch.float32) * mesh_c.dv_edge.to(torch.float32)

    out_q_c, out_comp_c = _ogcm_advect_fct_zstar_batch(
        q_c.clone(), q_comp_c.clone(), f_nl_c, h_u_edge_c, sx_int_c, w_star_c,
        h_e_c, h_old_z_c, h_new_z_c, dz_c_int_c, inv_dc_edge_c,
        wet_cf_c, wet_ef_c, wet_int_cf_c, wet_int_ef_c,
        c0_c.long(), c1_c.long(), eoc_c.long(), div_w_c, w_vor_edge_c, active_eoc_c.to(torch.float32), inv_area_c,
        q_ref_c, 1800.0, False,
    )

    out_q_g, out_comp_g = dispatch_ogcm_fct_zstar_metal(
        q=q_c.to(dev),
        q_comp=q_comp_c.to(dev),
        f_nl_q=f_nl_c.to(dev),
        h_u_edge=h_u_edge_c.to(dev),
        sx_int=sx_int_c.to(dev),
        w_star=w_star_c.to(dev),
        h_e=h_e_c.to(dev),
        h_old_z=h_old_z_c.to(dev),
        h_new_z=h_new_z_c.to(dev),
        dz_c_int=dz_c_int_c.to(dev),
        inv_dc_edge=inv_dc_edge_c.to(dev),
        wet_cf=wet_cf_c.to(dev),
        wet_ef=wet_ef_c.to(dev),
        wet_int_cf=wet_int_cf_c.to(dev),
        wet_int_ef=wet_int_ef_c.to(dev),
        c0_i32=c0_c.to(dev),
        c1_i32=c1_c.to(dev),
        eoc_i32=eoc_c.to(dev),
        div_w=div_w_c.to(dev),
        w_vor_edge=w_vor_edge_c.to(dev),
        active_w=active_eoc_c.to(dev, dtype=torch.float32),
        q_ref=q_ref_c.to(dev),
        dt=1800.0,
        kappa_redi=1000.0,
        enable_full_redi=False,
        in_place=True,
    )
    # Verify ogcm_fct_prep_qp matches CPU (q - q_ref) * wet_cf to 0.0 ULPs
    lib_g = _get_gpu_lib(dev)
    qp_gpu = torch.zeros_like(q_c, device=dev)
    wet_c_idx = torch.nonzero(wet_cf_c.reshape(-1) > 0.5, as_tuple=False).reshape(-1).to(torch.int32).to(dev).contiguous()
    n_wet_c = int(wet_c_idx.numel())
    t_prep, gs_prep = _launch_1d_256(2 * n_wet_c)
    lib_g.ogcm_fct_prep_qp(
        q_c.to(dev), q_ref_c.to(dev).reshape(-1), wet_c_idx, qp_gpu,
        [2, nzo, nc, 1], [n_wet_c, 0, 0, 0], threads=t_prep, group_size=gs_prep,
    )
    qp_cpu = (q_c - q_ref_c) * wet_cf_c
    assert float((qp_cpu - qp_gpu.cpu()).abs().max().item()) == 0.0

    # Hexagon cells have no inactive padded edge slot (pentagons mask padded slot 5 in GPU FCT)
    is_hex = (mesh_c.n_edges_on_cell == 6)
    assert float((out_q_c[:, :, is_hex] - out_q_g.cpu()[:, :, is_hex]).abs().max().item()) < 1.0e-4
    assert float((out_comp_c[:, :, is_hex] - out_comp_g.cpu()[:, :, is_hex]).abs().max().item()) < 1.0e-4
    assert torch.isfinite(out_q_g).all() and torch.isfinite(out_comp_g).all()


def test_distill_loss_pred_both_and_gauge_parity() -> None:
    """Verify pred_both avoids cat overhead identically and vectorized loss_gauge matches explicit channels."""
    from aoba.crm_self_distill import _cached_loss_weights, _compute_distill_loss

    dev = _gpu_device() or torch.device("cpu")
    torch.manual_seed(303)
    b_cnt, nz = 12, 16
    keys_2d = ("theta_m", "q_n", "q_p", "q_c", "q_i", "q_v", "u", "v", "f_cld")
    keys_1d = ("precip_rain", "precip_snow", "f_prec")

    pred_both: dict[str, torch.Tensor] = {}
    for k in keys_2d:
        base = torch.randn(nz, 2 * b_cnt, device=dev) * 0.05
        if k == "theta_m":
            base = 300.0 + base * 20.0
        elif k.startswith("q_") or k == "f_cld":
            base = torch.clamp(base.abs(), min=0.0, max=0.02 if k != "f_cld" else 1.0)
        pred_both[k] = base.detach().clone().requires_grad_(True)
    for k in keys_1d:
        base = torch.rand(2 * b_cnt, device=dev) * (1.0e-4 if k != "f_prec" else 1.0)
        pred_both[k] = base.detach().clone().requires_grad_(True)

    pred_a = {k: v[:, :b_cnt].detach().clone().requires_grad_(True) if v.ndim == 2 else v[:b_cnt].detach().clone().requires_grad_(True) for k, v in pred_both.items()}
    pred_b = {k: v[:, b_cnt:].detach().clone().requires_grad_(True) if v.ndim == 2 else v[b_cnt:].detach().clone().requires_grad_(True) for k, v in pred_both.items()}

    tgt_p = torch.zeros(b_cnt, 8, nz, device=dev)
    tgt_p[:, 0] = 300.0 + torch.randn(b_cnt, nz, device=dev) * 3.0
    tgt_p[:, 1] = torch.rand(b_cnt, nz, device=dev) * 0.015
    tgt_p[:, 2] = torch.rand(b_cnt, nz, device=dev) * 0.002
    tgt_p[:, 3] = torch.rand(b_cnt, nz, device=dev) * 0.001
    tgt_p[:, 4] = torch.rand(b_cnt, nz, device=dev) * 0.001
    tgt_p[:, 5:7] = torch.randn(b_cnt, 2, nz, device=dev) * 5.0
    tgt_p[:, 7] = torch.rand(b_cnt, nz, device=dev)
    tgt_s = torch.rand(b_cnt, 3, device=dev) * torch.tensor([1e-4, 1e-4, 1.0], device=dev)
    exner = torch.linspace(1.0, 0.3, nz, device=dev).unsqueeze(1).expand(nz, b_cnt).contiguous()
    dm = torch.full((nz, b_cnt), 250.0, device=dev)
    qn_in = torch.rand(nz, b_cnt, device=dev) * 0.015
    t_in = 290.0 + torch.randn(nz, b_cnt, device=dev) * 5.0
    qsat_in = torch.full((nz, b_cnt), 0.02, device=dev)

    l_both, rt_both, rq_both = _compute_distill_loss(
        None, None, tgt_p, tgt_s, exner, 720.0, dm=dm, qn_in=qn_in, t_in=t_in, qsat_in=qsat_in, pred_both=pred_both
    )
    l_split, rt_split, rq_split = _compute_distill_loss(
        pred_a, pred_b, tgt_p, tgt_s, exner, 720.0, dm=dm, qn_in=qn_in, t_in=t_in, qsat_in=qsat_in
    )
    assert float((l_both - l_split).abs().item()) < 1.0e-5
    assert float((rt_both - rt_split).abs().item()) < 1.0e-6
    assert float((rq_both - rq_split).abs().item()) < 1.0e-6

    l_both.backward()
    l_split.backward()
    for k in pred_both:
        g_split = torch.cat([pred_a[k].grad, pred_b[k].grad], dim=1 if pred_a[k].ndim == 2 else 0)
        assert float((pred_both[k].grad - g_split).abs().max().item()) < 1.0e-5

    # Vectorized loss_gauge vs explicit channel sum parity
    p_both = torch.randn(2 * b_cnt, 8, nz, device=dev)
    s_conv_b = torch.clamp((exner - 0.50) / 0.14, min=0.0, max=1.0).square().transpose(0, 1).repeat(2, 1)
    weights = (1.0e-4, 3.0e-4, 1.0e-3, 1.0e-3, 5.0e-4, 0.0, 0.0, 5.0e-4)
    w_gw = _cached_loss_weights("crm_gauge_w", weights, (8,), p_both.device, p_both.dtype)
    vec_term = ((p_both * s_conv_b.unsqueeze(1)).square().mean(dim=(0, 2)) * w_gw).sum()
    explicit_term = sum(
        w * (p_both[:, ch, :] * s_conv_b).square().mean()
        for ch, w in enumerate(weights)
        if w > 0.0
    )
    assert float((vec_term - explicit_term).abs().item()) < 1.0e-6


def test_cuda_graph_cache_never_evicts_live_graphs_and_shadow_disables_cg(monkeypatch) -> None:
    """Verify live captured CUDA Graphs are never evicted and OSSP shadow eval disables graph capture."""
    import inspect
    from aoba import crm_self_distill as csd
    from aoba import runtime as rt

    orig_cache = dict(rt._CUDA_GRAPH_CACHE)
    orig_max = rt._CUDA_GRAPH_MAX_ENTRIES
    try:
        rt._CUDA_GRAPH_CACHE.clear()
        rt._CUDA_GRAPH_MAX_ENTRIES = 2

        live_slot_1 = {"seen": 2, "graph": object(), "failed": False, "dev_idx": 0}
        uncap_slot = {"seen": 1, "graph": None, "failed": False, "dev_idx": 0}
        assert rt._cg_cache_put((0, "live1"), live_slot_1) is True
        assert rt._cg_cache_put((0, "uncap"), uncap_slot) is True
        # When full with an uncaptured slot present, it evicts the uncaptured slot rather than the live graph
        live_slot_2 = {"seen": 2, "graph": object(), "failed": False, "dev_idx": 0}
        assert rt._cg_cache_put((0, "live2"), live_slot_2) is True
        assert (0, "live1") in rt._CUDA_GRAPH_CACHE
        assert (0, "live2") in rt._CUDA_GRAPH_CACHE
        assert (0, "uncap") not in rt._CUDA_GRAPH_CACHE

        # When full exclusively with live captured graphs, insertion is rejected cleanly (caller falls back to eager)
        extra_slot = {"seen": 0, "graph": None, "failed": False, "dev_idx": 0}
        assert rt._cg_cache_put((0, "overflow"), extra_slot) is False
        assert (0, "live1") in rt._CUDA_GRAPH_CACHE
        assert (0, "live2") in rt._CUDA_GRAPH_CACHE
        assert (0, "overflow") not in rt._CUDA_GRAPH_CACHE
    finally:
        rt._CUDA_GRAPH_CACHE.clear()
        rt._CUDA_GRAPH_CACHE.update(orig_cache)
        rt._CUDA_GRAPH_MAX_ENTRIES = orig_max

    assert "use_cuda_graph" in inspect.signature(csd.predict_student_columns).parameters
    assert "use_cuda_graph" in inspect.signature(csd.predict_rad_student_columns).parameters

    seen_crm_cg: list[bool] = []
    seen_rad_cg: list[bool] = []

    def _fake_pred_crm(*args, **kwargs):
        seen_crm_cg.append(bool(kwargs.get("use_cuda_graph", True)))
        raise RuntimeError("_stop_after_crm_check")

    def _fake_pred_rad(*args, **kwargs):
        seen_rad_cg.append(bool(kwargs.get("use_cuda_graph", True)))
        raise RuntimeError("_stop_after_rad_check")

    monkeypatch.setattr(csd, "predict_student_columns", _fake_pred_crm)
    monkeypatch.setattr(csd, "predict_rad_student_columns", _fake_pred_rad)

    z1 = torch.zeros(4, 2)
    z2 = torch.zeros(2)
    with pytest.raises(RuntimeError, match="_stop_after_crm_check"):
        csd.evaluate_crm_shadow_on_teachers(
            None, z1.T, z1, z1, z1, z2, z1, z1, z1, z1, z1, z1, z1, z2, z2, z2, z2, 720.0,
            thm_t_post=z1, qn_t_post=z1, qc_t_post=z1, qi_t_post=z1, u_t_post=z1, v_t_post=z1,
            rain_t_cell=z2, snow_t_cell=z2, f_cld_t=z1,
        )
    with pytest.raises(RuntimeError, match="_stop_after_rad_check"):
        csd.evaluate_rad_shadow_on_teachers(
            None, z1.T, z1, z2, z2, z2, z2, z2, z2, z2,
            q_rad_t=z1, sw1d_t=z2, sw1f_t=z2, sw2d_t=z2, sw2f_t=z2, lwd_t=z2, olr_t=z2, asr_t=z2,
        )
    assert seen_crm_cg == [False]
    assert seen_rad_cg == [False]


def test_ossp_closure_init_anchor_and_slow_lr_group() -> None:
    """Verify all three OSSP surrogates (CRM, Rad, Lightning) are closure-free with 2 AdamW param groups."""
    from aoba import crm_self_distill as csd
    from aoba.lightning_explicit import LightningSelfDistillNet

    crm_net = csd.CRMSelfDistillNet(nz=8, hidden_dim=32)
    rad_net = csd.RadSelfDistillNet(nz=8, hidden_dim=32)
    lgt_net = LightningSelfDistillNet(hidden_dim=32)

    for net in (crm_net, rad_net, lgt_net):
        assert not hasattr(net, "closure_raw")
        assert not hasattr(net, "closure_init_raw")
        assert not hasattr(net, "clos_mod")
        opt = csd._build_continual_adamw(net, lr=3.0e-4, device=torch.device("cpu"))
        assert len(opt.param_groups) == 2
        assert opt.param_groups[0]["weight_decay"] > 0.0
        assert opt.param_groups[1]["weight_decay"] == 0.0
        last_lr = csd._set_optimizer_lr(opt, 1.5e-4, 3.0e-4)
        assert last_lr == pytest.approx(1.5e-4)
        assert opt.param_groups[0]["lr"] == pytest.approx(1.5e-4)


def test_replay_buffer_sample_caps_small_ring_and_guards_low_ring_ood_burst() -> None:
    """Prevent oversampling tiny recency rings and block post-warmup high-LR bursts when ring_size < 512."""
    from aoba import crm_self_distill as csd

    dev = torch.device("cpu")
    nz = 8
    # 1. GPUReplayBuffer occupancy-aware sampling when ring_size=30, res_size=4096
    buf = csd.GPUReplayBuffer(capacity=8192, nz=nz, device=dev)
    buf.ring_size = 30
    buf.res_size = 4096
    buf.x[:30].fill_(1.0)
    buf.x[buf.ring_cap : buf.ring_cap + 4096].fill_(2.0)
    xb = buf.sample(256)[0]
    n_from_ring = int((xb[:, 0] == 1.0).sum().item())
    assert n_from_ring == 30, f"Expected ring sample capped at 30, got {n_from_ring}"

    # 2. GPURadReplayBuffer occupancy-aware sampling when ring_size=30, res_size=4096
    rbuf = csd.GPURadReplayBuffer(capacity=8192, nz=nz, device=dev)
    rbuf.ring_size = 30
    rbuf.res_size = 4096
    rbuf.x[:30].fill_(1.0)
    rbuf.x[rbuf.ring_cap : rbuf.ring_cap + 4096].fill_(2.0)
    rxb = rbuf.sample(256)[0]
    rn_from_ring = int((rxb[:, 0] == 1.0).sum().item())
    assert rn_from_ring == 30, f"Expected rad ring sample capped at 30, got {rn_from_ring}"

    # 3. Post-warmup CRM high-LR burst blocked when ring_size < 512
    crm_state = csd.init_crm_self_distill_state(
        n_cells=16, nz=nz, device=dev, hidden_dim=32, replay_size=8192, warmup_steps=10,
    )
    crm_state.steps_seen = 2000
    crm_state.grad_updates = 3000
    crm_state.ema_val_rmse_thm = 0.80  # > 0.65 burst trigger
    crm_state.replay.ring_size = 30
    crm_state.replay.res_size = 4096
    crm_state.replay.x[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096].zero_()
    crm_state.replay.ctx_p[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096, 0, :].fill_(1.0)
    crm_state.replay.ctx_p[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096, 1, :].fill_(500.0)
    crm_state.replay.ctx_p[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096, 2, :].fill_(0.9)
    crm_state.replay.ctx_p[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096, 3, :].fill_(290.0)
    crm_state.replay.ctx_p[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096, 4, :].fill_(0.005)
    crm_state.replay.ctx_s[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096].zero_()
    crm_state.replay.ctx_s[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096, 0].fill_(288.0)
    crm_state.replay.tgt_p[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096].zero_()
    crm_state.replay.tgt_s[crm_state.replay.ring_cap : crm_state.replay.ring_cap + 4096].zero_()
    # Physically valid fresh columns (non-zero rho, dz, exner, realistic T_sfc & moisture)
    x_f = torch.zeros(4, 17 * nz + 23)
    cp_f = torch.zeros(4, 10, nz)
    cp_f[:, 0, :] = 1.0      # rho_d
    cp_f[:, 1, :] = 500.0    # dz
    cp_f[:, 2, :] = 0.9      # exner
    cp_f[:, 3, :] = 290.0    # thm_ls
    cp_f[:, 4, :] = 0.005    # qn_ls
    cs_f = torch.zeros(4, 7)
    cs_f[:, 0] = 288.0
    g_before = crm_state.grad_updates
    csd.train_student_online(
        crm_state,
        x_f,
        cp_f,
        cs_f,
        torch.zeros(4, 8, nz),
        torch.zeros(4, 3),
        720.0,
        n_grad_steps=1,
        batch_size=32,
    )
    assert crm_state.optimizer.param_groups[0]["lr"] == pytest.approx(0.5 * crm_state.base_lr)
    assert crm_state.grad_updates - g_before == 1

    # 4. Post-warmup Rad high_err burst blocked when ring_size < 512
    rad_state = csd.init_rad_self_distill_state(
        n_cells=16, nz=nz, device=dev, hidden_dim=32, replay_size=8192, warmup_steps=10,
    )
    rad_state.steps_seen = 2000
    rad_state.grad_updates = 3000
    rad_state.ema_val_rmse_olr = 15.0  # > 12.0 high_err trigger
    rad_state.ema_val_rmse_asr = 20.0  # > 18.0 high_err trigger
    rad_state.replay.ring_size = 30
    rad_state.replay.res_size = 4096
    rad_state.replay.x[rad_state.replay.ring_cap : rad_state.replay.ring_cap + 4096].zero_()
    rad_state.replay.cp_layer[rad_state.replay.ring_cap : rad_state.replay.ring_cap + 4096].fill_(100.0)
    rad_state.replay.ctx_s[rad_state.replay.ring_cap : rad_state.replay.ring_cap + 4096].fill_(1.0)
    rad_state.replay.ctx_s[rad_state.replay.ring_cap : rad_state.replay.ring_cap + 4096, 6].fill_(288.0)
    rad_state.replay.tgt_qrad[rad_state.replay.ring_cap : rad_state.replay.ring_cap + 4096].zero_()
    rad_state.replay.tgt_s[rad_state.replay.ring_cap : rad_state.replay.ring_cap + 4096].zero_()
    rcs_f = torch.ones(4, 8)
    rcs_f[:, 6] = 288.0
    rg_before = rad_state.grad_updates
    csd.train_rad_student_online(
        rad_state,
        torch.zeros(4, 14 * nz + 16),
        torch.full((4, nz), 100.0),
        rcs_f,
        torch.zeros(4, nz),
        torch.zeros(4, 7),
        n_grad_steps=2,
        batch_size=32,
    )
    assert rad_state.optimizer.param_groups[0]["lr"] == pytest.approx(0.35 * rad_state.base_lr)
    assert rad_state.grad_updates - rg_before == 2

