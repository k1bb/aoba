"""SCVT Ocean 3D Dual-Vertex B-Grid & Helmholtz-Coupled B-C Grid Baroclinic Momentum Cores.

Extends AOBA's 3D Voronoi Boussinesq OGCM (`ocean_ogcm.py`) with three selectable horizontal
velocity staggerings sharing the identical conservative partial-step / `z*` finite volumes
(`temp`, `sal`, `eta`, `w_vel`, `bgc`), split-explicit barotropic subcycler, KPP/tidal mixing,
GM90/Redi/submeso closures, and Zalesak FCT tracer transport, with full single-source Metal
(`mps`) and CUDA (`cuda` + outer `step_ogcm_voronoi` CUDA Graph) GPU acceleration:

1. ``"c"`` — Baseline MPAS-Ocean Voronoi C-grid with TRiSK Coriolis (`Ringler et al., 2010, 2013`).
   Bit-for-bit identical to baseline AOBA.
2. ``"b"`` — Dual-vertex 3D Earth-centered tangent Cartesian B-grid ``u_vert_xyz [3, N_zo, N_verts]``
   (`u_v . r_v == 0`, pole-singularity-free) co-located at Voronoi vertices (circumcenters of dual
   Delaunay triangles) with:
   - Exact `2x2` metric least-squares edge-to-vertex reconstruction (`vert_recon_w_xyz`) at interior
     ocean vertices (`n_wet == 3`),
   - Unit-normalized 1D coastal projection along wet boundary edges (`0.5 < n_wet <= 2.5`) with
     physical lateral Munk boundary friction preventing Coriolis-free along-island runaway,
   - Strictly zero resting-ocean pressure-gradient error over arbitrarily steep `Earth2014` partial-step
     bathymetry via wet-masked edge PGF (`pgf_e * wet_ef`) prior to vertex reconstruction,
   - Pointwise orthogonal spherical Coriolis & relative-vorticity Lamb vector
     ``-(zeta_v + f_v) * (r_v x u_v)`` (exact kinetic-energy neutrality ``u_v . C_v == 0`` with zero TRiSK),
   - Compact `Rhie & Chow (1983)` / `Danilov (2012)` baroclinic edge pressure-gradient stabilization.
3. ``"bc"`` — **Helmholtz-Coupled B–C Grid Scheme** (`Adcroft, Hill, & Marshall, 1999`; `Randall, 1994`;
   `Danilov, 2012`; `Maass et al., 2026`) combining prognostic C-grid ``u_edge [N_zo, N_edges]`` and
   dual-vertex B-grid ``u_vert_xyz [3, N_zo, N_verts]`` with **zero TRiSK**:
   - **Energy-Neutral Dual-Vertex Co-Location (Zero TRiSK)**: Discrete Stokes relative vorticity ``zeta_v^C``
     and planetary vorticity ``f_v`` reside natively at the exact same dual vertices ``v`` as ``u_v^B``.
     On the C-grid side, evaluating the dual-vertex Lamb + Coriolis vector via the exact finite-volume
     ``W_e``-adjoint transpose scaled by the inverse spectral norm ``S_v^{-1}`` of the local 2x2 vertex
     metric tensor (zero at coastal/island vertices ``n_wet <= 2.5``) guarantees skew-symmetry
     ``<u_C, C_skew(u_C)>_W == 0`` to machine precision over arbitrary partial-step bathymetry without TRiSK.
   - **Coastal-Exact Two-Way Hodge-Helmholtz Coupling**:
     * B -> C rotational filter constructs an interior streamfunction circulation anomaly ``psi_v``
       supported strictly on interior ocean vertices (`n_wet == 3`, vanishing identically on all
       coastal, island, and seamount vertices `n_wet < 3`), so its dual skew-gradient ``du_c_rot``
       vanishes on all coastlines AND satisfies ``div_scvt(du_c_rot) == 0`` in every wet cell.
     * C -> B divergent filter applies a curl-free divergence-potential gradient ``du_b_div``
       locking B-grid divergence to C-grid's checkerboard-free divergence, combined with weak `ker(P_v)`
       dual-vertex nullspace damping on interior vertices and exact `R_v(u_e^C)` consistency on
       coastal/island/seamount vertices.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any
import torch

from aoba import constants as C
from aoba.kernels import (
    dispatch_ogcm_bc_helmholtz_metal,
    dispatch_ogcm_bc_sync_post_barotropic_metal,
    dispatch_ogcm_bgrid_biharm_metal,
    dispatch_ogcm_bgrid_f_fixed_metal,
    dispatch_ogcm_bgrid_mom_vdiff_metal,
    dispatch_ogcm_bgrid_rk3_stage_metal,
    dispatch_ogcm_mom_vdiff_metal,
    dispatch_ogcm_project_vert_metal,
    dispatch_ogcm_project_vert_tangent_metal,
    dispatch_ogcm_reconstruct_vert_metal,
    dispatch_ogcm_vadv_ws3_vert_metal,
    get_active_gpu_backend,
    solve_tridiagonal_batched,
)
from aoba.scvt_dynamics import compute_scvt_divergence, compute_scvt_vorticity
from aoba.scvt_mesh import SCVTMesh, reconstruct_cell_winds

if TYPE_CHECKING:
    from aoba.ocean_ogcm import OceanOGCMState


VALID_OCEAN_GRID_MODES: tuple[str, ...] = ("c", "b", "bc")

GAMMA_ROT_BC: float = 0.08
GAMMA_DIV_BC: float = 0.06
ALPHA_RC_BGRID: float = 0.25
ALPHA_NULL_BC: float = 0.04
C_SMAG_BGRID: float = 0.015
NU4_B_MAX_CFL: float = 0.00080
C_APVM_BC: float = 0.50
OGCM_U_VERT_MAX: float = 3.0


def normalize_ocean_grid_mode(mode: str | None) -> str:
    """Normalize user/TOML ocean horizontal grid mode string to ``'c'``, ``'b'``, or ``'bc'``."""
    if mode is None:
        return "c"
    key = str(mode).strip().lower().replace("-", "_").replace(" ", "_")
    if key in ("c", "c_grid", "cgrid", "trisk"):
        return "c"
    if key in ("b", "b_grid", "bgrid", "zm", "zm_grid"):
        return "b"
    if key in (
        "bc",
        "b_c",
        "b+c",
        "bc_grid",
        "b_c_grid",
        "b+c_grid",
        "bc_dual",
        "bc_helmholtz",
        "ahm99",
    ):
        return "bc"
    raise ValueError(
        f"Invalid ocean_grid_mode={mode!r}; expected one of 'c' (C-grid), 'b' (dual-vertex B-grid), or 'bc' (Helmholtz-coupled B-C grid)."
    )


def _can_use_ogcm_vert_gpu(t: torch.Tensor) -> bool:
    return t.dtype == torch.float32 and get_active_gpu_backend(t.device) in ("mps", "cuda")


def _clamp_vert_speed(u_vert_xyz: torch.Tensor, u_max: float = OGCM_U_VERT_MAX) -> torch.Tensor:
    """Isotropically bound dual-vertex 3D velocity magnitude `||u_vert_xyz|| <= u_max`."""
    u_safe = torch.nan_to_num(u_vert_xyz, nan=0.0, posinf=0.0, neginf=0.0)
    spd = torch.sqrt(torch.clamp((u_safe * u_safe).sum(dim=0, keepdim=True), min=0.0))
    scale = torch.where(spd > float(u_max), float(u_max) / torch.clamp(spd, min=1.0e-12), torch.ones_like(spd))
    return u_safe * scale


def _ensure_scvt_bgrid_vert_cache(
    mesh: SCVTMesh,
    device: torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> dict[str, torch.Tensor]:
    """Compute and cache dual-vertex 3D tangent geometry, `vert_recon_w_xyz`, and honeycomb Laplacian."""
    dev = mesh.area_cell.device if device is None else device
    dt = mesh.area_cell.dtype if dtype is None else dtype
    cache_attr = "_bgrid_vert_cache_dict"
    cdict: dict[tuple[str, int, torch.dtype], dict[str, torch.Tensor]] | None = getattr(mesh, cache_attr, None)
    if cdict is None:
        cdict = {}
        setattr(mesh, cache_attr, cdict)
    ckey = (dev.type, dev.index or 0, dt)
    cached = cdict.get(ckey)
    if cached is not None:
        return cached

    cpu64_attr = "_bgrid_vert_cpu64_v3"
    g64 = getattr(mesh, cpu64_attr, None)
    if g64 is None:
        coe = mesh.cells_on_edge.detach().cpu()  # [ne, 2]
        voe = mesh.verts_on_edge.detach().cpu()  # [ne, 2]
        eov = mesh.edges_on_vert.detach().cpu()  # [nv, 3]
        esv = mesh.edge_sign_on_vert.detach().cpu().to(torch.float64)  # [nv, 3]
        nv = int(mesh.n_verts)

        e0 = eov[:, 0]
        e1 = eov[:, 1]
        ca = coe[e0, 0]
        cb = coe[e0, 1]
        c1_0 = coe[e1, 0]
        c1_1 = coe[e1, 1]
        cc = torch.where((c1_0 != ca) & (c1_0 != cb), c1_0, c1_1)

        if bool(getattr(mesh, "is_planar", False)):
            en64 = mesh.east_normal_edge.detach().cpu().to(torch.float64)
            nn64 = mesh.north_normal_edge.detach().cpu().to(torch.float64)
            n_xyz_e = torch.stack([en64, nn64, torch.zeros_like(en64)], dim=0)
            r_vert = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).view(3, 1).expand(3, nv).clone()
            b1 = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).view(3, 1).expand(3, nv).clone()
            b2 = torch.tensor([0.0, 1.0, 0.0], dtype=torch.float64).view(3, 1).expand(3, nv).clone()
        else:
            lat_c = mesh.lat_cell.detach().cpu().to(torch.float64)
            lon_c = mesh.lon_cell.detach().cpu().to(torch.float64)
            cos_lat = torch.cos(lat_c)
            p_c = torch.stack(
                [cos_lat * torch.cos(lon_c), cos_lat * torch.sin(lon_c), torch.sin(lat_c)],
                dim=0,
            )  # [3, nc]

            # Unit geodesic edge normal n_xyz_e [3, ne] pointing c0 -> c1
            p0_e = p_c[:, coe[:, 0]]
            p1_e = p_c[:, coe[:, 1]]
            pmid = p0_e + p1_e
            pmid = pmid / torch.clamp(torch.linalg.norm(pmid, dim=0, keepdim=True), min=1.0e-15)
            diff_e = p1_e - p0_e
            tang_e = diff_e - (diff_e * pmid).sum(dim=0, keepdim=True) * pmid
            n_xyz_e = tang_e / torch.clamp(torch.linalg.norm(tang_e, dim=0, keepdim=True), min=1.0e-15)

            # Recover exact unit spherical circumcenter r_vert [3, nv] from the 3 cells around each vertex
            pa = p_c[:, ca]
            pb = p_c[:, cb]
            pc = p_c[:, cc]
            nrm = torch.linalg.cross(pb - pa, pc - pa, dim=0)
            p_sum = pa + pb + pc
            orient = torch.where((nrm * p_sum).sum(dim=0, keepdim=True) >= 0.0, 1.0, -1.0)
            r_vert = (orient * nrm) / torch.clamp(torch.linalg.norm(nrm, dim=0, keepdim=True), min=1.0e-15)

            # Local orthonormal basis (b1, b2) of T_v S^2 for exact 2x2 Moore-Penrose reconstruction
            z_hat = torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64).view(3, 1).expand(3, nv)
            x_hat = torch.tensor([1.0, 0.0, 0.0], dtype=torch.float64).view(3, 1).expand(3, nv)
            ref = torch.where(torch.abs(r_vert[2:3]) < 0.9, z_hat, x_hat)
            b1 = torch.linalg.cross(ref, r_vert, dim=0)
            b1 = b1 / torch.clamp(torch.linalg.norm(b1, dim=0, keepdim=True), min=1.0e-15)
            b2 = torch.linalg.cross(r_vert, b1, dim=0)

        n_ve_raw = n_xyz_e[:, eov]  # [3, nv, 3]
        rad_proj = (n_ve_raw * r_vert.unsqueeze(-1)).sum(dim=0, keepdim=True)
        n_tan_ve = n_ve_raw - rad_proj * r_vert.unsqueeze(-1)
        n_tan_ve = n_tan_ve / torch.clamp(torch.linalg.norm(n_tan_ve, dim=0, keepdim=True), min=1.0e-15)

        a1 = (n_ve_raw * b1.unsqueeze(-1)).sum(dim=0)
        a2 = (n_ve_raw * b2.unsqueeze(-1)).sum(dim=0)
        m11 = (a1 * a1).sum(dim=-1)
        m12 = (a1 * a2).sum(dim=-1)
        m22 = (a2 * a2).sum(dim=-1)
        det = torch.clamp(m11 * m22 - m12 * m12, min=1.0e-15)
        inv11 = m22 / det
        inv12 = -m12 / det
        inv22 = m11 / det
        c_b1 = inv11.unsqueeze(-1) * a1 + inv12.unsqueeze(-1) * a2
        c_b2 = inv12.unsqueeze(-1) * a1 + inv22.unsqueeze(-1) * a2
        vert_recon_w_xyz = b1.unsqueeze(-1) * c_b1.unsqueeze(0) + b2.unsqueeze(-1) * c_b2.unsqueeze(0)

        v_idx = torch.arange(nv, dtype=torch.int64).unsqueeze(1).expand(nv, 3)
        v0_ve = voe[eov, 0]
        v1_ve = voe[eov, 1]
        nb_v = torch.where(v0_ve == v_idx, v1_ve, v0_ve)

        dc64 = torch.clamp(mesh.dc_edge.detach().cpu().to(torch.float64), min=1.0)
        dv64 = torch.clamp(mesh.dv_edge.detach().cpu().to(torch.float64), min=100.0)
        av64 = torch.clamp(mesh.area_vert.detach().cpu().to(torch.float64), min=1.0).unsqueeze(-1)
        dc_ve = dc64[eov]
        dv_lap = torch.maximum(dv64[eov], 0.40 * dc_ve)
        av_lap = torch.maximum(av64, 0.25 * (dc_ve.mean(dim=-1, keepdim=True) ** 2))
        lap_v_w = dc_ve / (av_lap * dv_lap)

        dv_min_v = dv64[eov].min(dim=-1).values
        dc_max_v = torch.clamp(dc_ve.max(dim=-1).values, min=1.0)
        # Exact 1-step Jacobi inverse of (-Delta_v psi = zeta): max checkerboard eigenvalue <= 1.0
        psi_scale_v = torch.clamp(dv_min_v / (6.0 * dc_max_v), min=0.0, max=1.0 / 6.0)
        cells_on_vert = torch.stack([ca, cb, cc], dim=-1)
        # Dual-edge PV gradient weights for APVM (Ringler et al., 2010, Eq. 60):
        # exact 2x2 metric weights along v -> nb_v (s_voe = -esv)
        dv_ve = torch.clamp(dv64[eov], min=100.0)
        r_cross_w = torch.linalg.cross(r_vert.unsqueeze(-1).expand_as(vert_recon_w_xyz), vert_recon_w_xyz, dim=0)
        grad_q_w_xyz = (-esv.unsqueeze(0) * r_cross_w) / dv_ve.unsqueeze(0)

        g64 = {
            "r_vert": r_vert,
            "n_xyz_e": n_xyz_e,
            "n_tan_ve": n_tan_ve,
            "vert_recon_w_xyz": vert_recon_w_xyz,
            "nb_v": nb_v,
            "lap_v_w": lap_v_w,
            "psi_scale_v": psi_scale_v,
            "grad_q_w_xyz": grad_q_w_xyz,
            "dv_min_v": dv_min_v,
            "cells_on_vert": cells_on_vert,
            "esv_dc": esv * dc64[eov],
        }
        setattr(mesh, cpu64_attr, g64)

    out = {
        "r_vert": g64["r_vert"].to(dtype=dt).to(device=dev).contiguous(),
        "n_xyz_e": g64["n_xyz_e"].to(dtype=dt).to(device=dev).contiguous(),
        "n_tan_ve": g64["n_tan_ve"].to(dtype=dt).to(device=dev).contiguous(),
        "vert_recon_w_xyz": g64["vert_recon_w_xyz"].to(dtype=dt).to(device=dev).contiguous(),
        "nb_v": g64["nb_v"].to(device=dev).contiguous(),
        "lap_v_w": g64["lap_v_w"].to(dtype=dt).to(device=dev).contiguous(),
        "psi_scale_v": g64["psi_scale_v"].to(dtype=dt).to(device=dev).contiguous(),
        "grad_q_w_xyz": g64["grad_q_w_xyz"].to(dtype=dt).to(device=dev).contiguous(),
        "dv_min_v": g64["dv_min_v"].to(dtype=dt).to(device=dev).contiguous(),
        "cells_on_vert": g64["cells_on_vert"].to(device=dev).contiguous(),
        "esv_dc": g64["esv_dc"].to(dtype=dt).to(device=dev).contiguous(),
    }
    cdict[ckey] = out
    return out


def project_vert_tangent_xyz(
    mesh: SCVTMesh,
    u_vert_xyz: torch.Tensor,
    wet_ef: torch.Tensor,
) -> torch.Tensor:
    """Enforce spherical tangent constraint at interior ocean vertices (`n_wet == 3`) and
    unit-normalized 1D free-slip coastal alignment at coastal vertices (`0.5 < n_wet <= 2.5`),
    zeroing dry vertices (`n_wet <= 0.5`).
    """
    if _can_use_ogcm_vert_gpu(u_vert_xyz):
        return dispatch_ogcm_project_vert_tangent_metal(
            mesh, u_vert_xyz=u_vert_xyz, wet_ef=wet_ef, u_max=OGCM_U_VERT_MAX
        )
    vc = _ensure_scvt_bgrid_vert_cache(mesh, u_vert_xyz.device, u_vert_xyz.dtype)
    r_v = vc["r_vert"].unsqueeze(1)
    n_tan = vc["n_tan_ve"]
    w_ve = wet_ef[:, mesh.edges_on_vert]
    n_wet = w_ve.sum(dim=-1)

    rad = (u_vert_xyz * r_v).sum(dim=0, keepdim=True)
    u_tan2 = u_vert_xyz - rad * r_v

    t_coast = (n_tan.unsqueeze(1) * w_ve.unsqueeze(0)).sum(dim=-1)
    t_norm = torch.clamp(torch.sqrt((t_coast * t_coast).sum(dim=0, keepdim=True)), min=1.0e-6)
    t_unit = t_coast / t_norm
    u_par = (u_vert_xyz * t_unit).sum(dim=0, keepdim=True) * t_unit

    is_int = (n_wet > 2.5).unsqueeze(0)
    is_coast = ((n_wet > 0.5) & (n_wet <= 2.5)).unsqueeze(0)
    return torch.where(is_int, u_tan2, torch.where(is_coast, u_par, torch.zeros_like(u_vert_xyz)))


def project_vert_xyz_to_edges(
    mesh: SCVTMesh,
    u_vert_xyz: torch.Tensor,
    wet_ef: torch.Tensor,
) -> torch.Tensor:
    """Project dual-vertex 3D velocity `[3, N_zo, N_verts]` onto wet C-grid edges `[N_zo, N_edges]`."""
    if _can_use_ogcm_vert_gpu(u_vert_xyz):
        return dispatch_ogcm_project_vert_metal(mesh, u_vert_xyz=u_vert_xyz, wet_ef=wet_ef)
    vc = _ensure_scvt_bgrid_vert_cache(mesh, u_vert_xyz.device, u_vert_xyz.dtype)
    v0 = mesh.verts_on_edge[:, 0]
    v1 = mesh.verts_on_edge[:, 1]
    u_mid = 0.5 * (u_vert_xyz[:, :, v0] + u_vert_xyz[:, :, v1])
    return (u_mid * vc["n_xyz_e"].unsqueeze(1)).sum(dim=0) * wet_ef


def reconstruct_vert_xyz_from_edges(
    mesh: SCVTMesh,
    u_edge: torch.Tensor,
    wet_ef: torch.Tensor,
) -> torch.Tensor:
    """Reconstruct dual-vertex 3D velocity `[3, N_zo, N_verts]` from wet edge normal components."""
    if _can_use_ogcm_vert_gpu(u_edge):
        return dispatch_ogcm_reconstruct_vert_metal(mesh, u_edge=u_edge, wet_ef=wet_ef)
    u_w = u_edge * wet_ef
    vc = _ensure_scvt_bgrid_vert_cache(mesh, u_edge.device, u_edge.dtype)
    u_ve = u_w[:, mesh.edges_on_vert]
    w_ve = wet_ef[:, mesh.edges_on_vert]
    n_wet = w_ve.sum(dim=-1)

    u_int = (vc["vert_recon_w_xyz"].unsqueeze(1) * u_ve.unsqueeze(0)).sum(dim=-1)
    u_coast = (vc["n_tan_ve"].unsqueeze(1) * u_ve.unsqueeze(0)).sum(dim=-1)

    is_int = (n_wet > 2.5).unsqueeze(0)
    is_coast = ((n_wet > 0.5) & (n_wet <= 2.5)).unsqueeze(0)
    return torch.where(is_int, u_int, torch.where(is_coast, u_coast, torch.zeros_like(u_int)))


def ensure_ogcm_grid_state(
    mesh: SCVTMesh,
    ogcm: "OceanOGCMState",
    mode: str | None = None,
    *,
    force_project: bool = False,
) -> str:
    """Ensure `ogcm.grid_mode` and `ogcm.u_vert_xyz` match the active mode (`'c'`, `'b'`, `'bc'`)."""
    prev_mode = getattr(ogcm, "grid_mode", None)
    eff_mode = normalize_ocean_grid_mode(mode if mode is not None else getattr(ogcm, "grid_mode", "c"))
    ogcm.grid_mode = eff_mode
    if eff_mode in ("b", "bc"):
        u_v = getattr(ogcm, "u_vert_xyz", None)
        expected_shape = (3, int(ogcm.u_edge.shape[0]), int(mesh.n_verts))
        valid_u_v = (
            u_v is not None
            and tuple(u_v.shape) == expected_shape
            and u_v.device == ogcm.u_edge.device
            and u_v.dtype == ogcm.u_edge.dtype
        )
        if valid_u_v and prev_mode == eff_mode and not force_project:
            return eff_mode
        sc = getattr(ogcm, "_static_cache", None)
        cached_wet = sc.get("wet_ef") if isinstance(sc, dict) else None
        if (
            isinstance(cached_wet, torch.Tensor)
            and cached_wet.device == ogcm.u_edge.device
            and cached_wet.dtype == ogcm.u_edge.dtype
        ):
            wet_ef = cached_wet
        else:
            wet_ef = ogcm.wet_e.to(ogcm.u_edge.dtype)
        if not valid_u_v:
            ogcm.u_vert_xyz = reconstruct_vert_xyz_from_edges(mesh, ogcm.u_edge, wet_ef)
        else:
            assert u_v is not None
            ogcm.u_vert_xyz = _clamp_vert_speed(project_vert_tangent_xyz(mesh, u_v, wet_ef))
    else:
        ogcm.u_vert_xyz = None
    return eff_mode


def _bgrid_tan_lap2_pytorch(
    mesh: SCVTMesh,
    v_in: torch.Tensor,
    wet_ef: torch.Tensor,
    dc2: float,
) -> torch.Tensor:
    vc = _ensure_scvt_bgrid_vert_cache(mesh, v_in.device, v_in.dtype)
    nb_v = vc["nb_v"]
    w_lap = vc["lap_v_w"].unsqueeze(0) * wet_ef[:, mesh.edges_on_vert]
    diff = v_in[:, :, nb_v] - v_in.unsqueeze(-1)
    lap = float(dc2) * (diff * w_lap.unsqueeze(0)).sum(dim=-1)
    return project_vert_tangent_xyz(mesh, lap, wet_ef)


def _compute_apvm_pv_vert(
    q_v: torch.Tensor,
    u_v: torch.Tensor,
    wet_vf_int: torch.Tensor,
    vc: dict[str, torch.Tensor],
    c_apvm_dt: float,
) -> torch.Tensor:
    """Energy-neutral APVM anticipated potential vorticity on interior dual vertices."""
    if float(c_apvm_dt) <= 0.0:
        return q_v
    nb_v = vc["nb_v"]
    u_mag = torch.sqrt(torch.clamp((u_v * u_v).sum(dim=0), min=0.0))
    tau_a = torch.minimum(
        torch.full_like(u_mag, float(c_apvm_dt)),
        0.25 * vc["dv_min_v"].unsqueeze(0) / torch.clamp(u_mag, min=0.05),
    )
    dq = q_v[:, nb_v] - q_v.unsqueeze(-1)
    ug = (u_v.unsqueeze(-1) * vc["grad_q_w_xyz"].unsqueeze(1)).sum(dim=0)
    is_nb_int = (wet_vf_int[:, nb_v] > 0.5).to(q_v.dtype)
    adv_q = (ug * dq * is_nb_int).sum(dim=-1)
    return torch.where(wet_vf_int > 0.5, q_v - tau_a * adv_q, torch.zeros_like(q_v))


def compute_bgrid_vert_biharmonic(
    mesh: SCVTMesh,
    u_vert_xyz: torch.Tensor,
    wet_ef: torch.Tensor,
    dc2: float,
    a_h_b_nd: float,
    nu_4_b_nd: float,
    dt: float = 0.0,
) -> torch.Tensor:
    """Compute wet-masked tangent-projected harmonic + self-adjoint dynamic Smagorinsky biharmonic viscosity."""
    use_dyn = float(dt) > 0.0
    nu4_b_max_nd = (NU4_B_MAX_CFL / max(float(dt), 1.0)) if use_dyn else 0.0
    if _can_use_ogcm_vert_gpu(u_vert_xyz):
        return dispatch_ogcm_bgrid_biharm_metal(
            mesh,
            u_vert_xyz=u_vert_xyz,
            wet_ef=wet_ef,
            dc2=dc2,
            a_h_b_nd=a_h_b_nd,
            nu_4_b_nd=nu_4_b_nd,
            c_smag_b=C_SMAG_BGRID if use_dyn else 0.0,
            nu4_b_max_nd=nu4_b_max_nd,
        )
    lap2 = _bgrid_tan_lap2_pytorch(mesh, u_vert_xyz, wet_ef, dc2)
    if use_dyn:
        vc = _ensure_scvt_bgrid_vert_cache(mesh, u_vert_xyz.device, u_vert_xyz.dtype)
        nb_v = vc["nb_v"]
        w_ve = wet_ef[:, mesh.edges_on_vert]
        is_int = (w_ve.sum(dim=-1) > 2.5).unsqueeze(-1)
        w_m = torch.where(is_int, torch.ones_like(w_ve), w_ve)
        diff = u_vert_xyz[:, :, nb_v] - u_vert_xyz.unsqueeze(-1)
        s_sq = ((diff * diff).sum(dim=0) * w_m).sum(dim=-1)
        s_b = torch.sqrt(torch.clamp(s_sq / max(float(dc2), 1.0), min=0.0))
        nu4_b_eff = torch.clamp(
            torch.maximum(torch.full_like(s_b, float(nu_4_b_nd)), C_SMAG_BGRID * s_b),
            min=0.0,
            max=nu4_b_max_nd,
        )
        lap4 = _bgrid_tan_lap2_pytorch(mesh, lap2 * nu4_b_eff.unsqueeze(0), wet_ef, dc2)
        return float(a_h_b_nd) * lap2 - lap4
    lap4 = _bgrid_tan_lap2_pytorch(mesh, lap2, wet_ef, dc2)
    return float(a_h_b_nd) * lap2 - float(nu_4_b_nd) * lap4


def _prepare_bgrid_static_cache(
    mesh: SCVTMesh,
    ogcm: "OceanOGCMState",
    cache: dict[str, Any],
    wet_ef: torch.Tensor,
    wet_int_ef: torch.Tensor,
    h_e_safe: torch.Tensor,
    tau_w_over_h_e: torch.Tensor,
    c_drag_bot: float,
    *,
    compact_gpu_bc: bool = False,
) -> dict[str, Any]:
    _ = h_e_safe
    bc_static = cache.get("bc_static")
    if (
        bc_static is not None
        and bc_static["h_v_safe"].device == wet_ef.device
        and (compact_gpu_bc or not bc_static.get("compact_gpu_bc", False))
    ):
        return bc_static

    vc = _ensure_scvt_bgrid_vert_cache(mesh, wet_ef.device, wet_ef.dtype)
    eov = mesh.edges_on_vert
    nzo = int(wet_ef.shape[0])
    nv = int(eov.shape[0])
    dev = wet_ef.device
    dt = wet_ef.dtype
    h_e_dt = ogcm.h_e.to(dt)
    dz_int_e = cache["dz_int_e"]

    h_v_safe = torch.empty((nzo, nv), device=dev, dtype=dt)
    n_wet: torch.Tensor | None = torch.empty((nzo, nv), device=dev, dtype=dt) if not compact_gpu_bc else None
    wet_vf_any: torch.Tensor | None = torch.empty((nzo, nv), device=dev, dtype=dt) if not compact_gpu_bc else None
    wet_vf_int: torch.Tensor | None = torch.empty((nzo, nv), device=dev, dtype=dt) if not compact_gpu_bc else None
    wet_vf_coast: torch.Tensor | None = torch.empty((nzo, nv), device=dev, dtype=dt) if not compact_gpu_bc else None
    is_bot_v = torch.zeros((nzo, nv), device=dev, dtype=dt)

    for k0 in range(0, nzo, 4):
        k1 = min(k0 + 4, nzo)
        w_ve_c = wet_ef[k0:k1, eov]
        nw_c = w_ve_c.sum(dim=-1)
        nw_safe_c = torch.clamp(nw_c, min=1.0)
        h_v_safe[k0:k1] = torch.clamp((h_e_dt[k0:k1, eov] * w_ve_c).sum(dim=-1) / nw_safe_c, min=1.0)
        is_bot_c = (nw_c > 0.5).to(dt)
        is_bot_v[k0:k1] = is_bot_c
        if not compact_gpu_bc:
            assert n_wet is not None and wet_vf_any is not None and wet_vf_int is not None and wet_vf_coast is not None
            n_wet[k0:k1] = nw_c
            wet_vf_any[k0:k1] = is_bot_c
            wet_vf_int[k0:k1] = (nw_c > 2.5).to(dt)
            wet_vf_coast[k0:k1] = ((nw_c > 0.5) & (nw_c <= 2.5)).to(dt)

    if nzo > 1:
        is_bot_v[:-1] = is_bot_v[:-1] * (1.0 - is_bot_v[1:])
    is_bot_vf = (is_bot_v * (float(c_drag_bot) / h_v_safe)).contiguous()
    del is_bot_v

    n_int = max(nzo - 1, 0)
    wet_int_vf = torch.empty((n_int, nv), device=dev, dtype=dt)
    dz_int_v = torch.empty((n_int, nv), device=dev, dtype=dt)
    for k0 in range(0, n_int, 4):
        k1 = min(k0 + 4, n_int)
        w_int_c = wet_int_ef[k0:k1, eov]
        ni_c = w_int_c.sum(dim=-1)
        wet_int_vf[k0:k1] = (ni_c > 0.5).to(dt)
        dz_int_v[k0:k1] = torch.where(
            ni_c > 0.5,
            (dz_int_e[k0:k1, eov] * w_int_c).sum(dim=-1) / torch.clamp(ni_c, min=1.0),
            torch.ones_like(ni_c),
        )

    # Exact W_e-adjoint dual-vertex skew-symmetric Coriolis weights (`Float64` setup; AOBA Formulation Eq. (9.6a))
    g64 = getattr(mesh, "_bgrid_vert_cpu64_v3")
    eov_cpu = eov.detach().cpu()
    v0_cpu = mesh.verts_on_edge[:, 0].detach().cpu()
    v1_cpu = mesh.verts_on_edge[:, 1].detach().cpu()
    dc64 = torch.clamp(mesh.dc_edge.detach().cpu().to(torch.float64), min=1.0)
    dv64 = torch.clamp(mesh.dv_edge.detach().cpu().to(torch.float64), min=1.0)
    dc_mean = max(float(dc64.mean().item()), 1.0)
    h_e64 = h_e_safe.detach().cpu().to(torch.float64)
    wet_e64 = wet_ef.detach().cpu().to(torch.float64)
    ge_norm64 = ((dc64 / dc_mean) * (dv64 / dc_mean)).unsqueeze(0)
    r_v64 = g64["r_vert"]
    n_ve64 = g64["n_xyz_e"][:, eov_cpu]
    n_proj64 = n_ve64 - (n_ve64 * r_v64.unsqueeze(-1)).sum(dim=0, keepdim=True) * r_v64.unsqueeze(-1)
    np_sq64 = (n_proj64 * n_proj64).sum(dim=0)
    s01 = (torch.linalg.cross(n_proj64[:, :, 0], n_proj64[:, :, 1], dim=0) * r_v64).sum(dim=0).pow(2)
    s12 = (torch.linalg.cross(n_proj64[:, :, 1], n_proj64[:, :, 2], dim=0) * r_v64).sum(dim=0).pow(2)
    s20 = (torch.linalg.cross(n_proj64[:, :, 2], n_proj64[:, :, 0], dim=0) * r_v64).sum(dim=0).pow(2)
    del n_ve64, n_proj64

    w_e_skew = torch.empty((nzo, int(dc64.shape[0])), device=dev, dtype=dt)
    inv_skew_v = torch.empty((nzo, nv), device=dev, dtype=dt)
    alpha_cor_e_out: torch.Tensor | None = (
        torch.empty((nzo, int(dc64.shape[0])), device=dev, dtype=dt) if not compact_gpu_bc else None
    )
    # Chunk over vertical slabs of 4 levels to cut peak host RAM by 16x at Glevel 7-9 (~8 GB -> ~0.5 GB)
    for k0 in range(0, nzo, 4):
        k1 = min(k0 + 4, nzo)
        we_sl = wet_e64[k0:k1]
        nw_sl = we_sl[:, eov_cpu].sum(dim=-1)
        is_int_sl = (nw_sl > 2.5).to(torch.float64)
        n_int_ve_sl = is_int_sl[:, v0_cpu] + is_int_sl[:, v1_cpu]
        alpha_sl = torch.where(
            n_int_ve_sl > 0.5,
            1.0 / torch.clamp(n_int_ve_sl, min=1.0),
            torch.zeros_like(n_int_ve_sl),
        )
        w_skew_sl = 0.25 * h_e64[k0:k1] * ge_norm64 * we_sl * alpha_sl
        w_ve_sl = w_skew_sl[:, eov_cpu]
        tr_g_sl = (w_ve_sl * np_sq64.unsqueeze(0)).sum(dim=-1)
        det_g_sl = (
            w_ve_sl[:, :, 0] * w_ve_sl[:, :, 1] * s01.unsqueeze(0)
            + w_ve_sl[:, :, 1] * w_ve_sl[:, :, 2] * s12.unsqueeze(0)
            + w_ve_sl[:, :, 2] * w_ve_sl[:, :, 0] * s20.unsqueeze(0)
        )
        s_v_sl = 0.5 * (tr_g_sl + torch.sqrt(torch.clamp(tr_g_sl * tr_g_sl - 4.0 * det_g_sl, min=0.0)))
        valid_sl = (nw_sl > 2.5) & (det_g_sl > 1.0e-12 * tr_g_sl * tr_g_sl) & (s_v_sl > 1.0e-15)
        inv_s_sl = torch.where(valid_sl, 1.0 / torch.clamp(s_v_sl, min=1.0e-15), torch.zeros_like(s_v_sl))
        w_e_skew[k0:k1] = w_skew_sl.to(device=dev, dtype=dt)
        inv_skew_v[k0:k1] = inv_s_sl.to(device=dev, dtype=dt)
        if alpha_cor_e_out is not None:
            alpha_cor_e_out[k0:k1] = alpha_sl.to(device=dev, dtype=dt)

    bc_static: dict[str, Any] = {
        "wet_int_vf": wet_int_vf,
        "h_v_safe": h_v_safe,
        "dz_int_v": dz_int_v,
        "is_bot_vf": is_bot_vf,
        "w_e_skew": w_e_skew,
        "inv_skew_v": inv_skew_v,
        "f_vert": mesh.f_vert.to(device=dev, dtype=dt).contiguous(),
        "inv_area_v": (1.0 / torch.clamp(mesh.area_vert.to(device=dev, dtype=dt), min=1.0)).contiguous(),
        "inv_dv_e": (1.0 / torch.clamp(mesh.dv_edge.to(device=dev, dtype=dt), min=1.0)).contiguous(),
        "area_c": mesh.area_cell.to(device=dev, dtype=dt).contiguous(),
        "inv_dc_e": (1.0 / torch.clamp(mesh.dc_edge.to(device=dev, dtype=dt), min=1.0)).contiguous(),
        "tau_w_over_h_e": tau_w_over_h_e.contiguous(),
        "vc": vc,
        "compact_gpu_bc": bool(compact_gpu_bc),
    }
    if not compact_gpu_bc:
        assert alpha_cor_e_out is not None
        bc_static["n_wet"] = n_wet
        bc_static["wet_vf_any"] = wet_vf_any
        bc_static["wet_vf_int"] = wet_vf_int
        bc_static["wet_vf_coast"] = wet_vf_coast
        bc_static["alpha_cor_e"] = alpha_cor_e_out.contiguous()
    cache["bc_static"] = bc_static
    return bc_static


def _solve_bgrid_vert_vdiff(
    mesh: SCVTMesh,
    u_vert_star: torch.Tensor,
    av_diag: torch.Tensor,
    wet_ef: torch.Tensor,
    bcs: dict[str, Any],
    dt: float,
) -> torch.Tensor:
    nzo = int(u_vert_star.shape[1])
    if 1 <= nzo <= 64 and _can_use_ogcm_vert_gpu(u_vert_star):
        return dispatch_ogcm_bgrid_mom_vdiff_metal(
            mesh,
            u_vert_star=u_vert_star,
            av_diag=av_diag,
            h_v_safe=bcs["h_v_safe"],
            dz_int_v=bcs["dz_int_v"],
            wet_ef=wet_ef,
            wet_int_vf=bcs["wet_int_vf"],
            cells_on_vert=bcs["vc"]["cells_on_vert"],
            dt=dt,
        )
    cov = bcs["vc"]["cells_on_vert"]
    av_v = av_diag[:, cov].mean(dim=-1)
    c_mom = (float(dt) * av_v / bcs["dz_int_v"]) * bcs["wet_int_vf"]
    h_v_safe = bcs["h_v_safe"]
    z_row = torch.zeros_like(h_v_safe[0:1])
    a_m = torch.cat([z_row, -c_mom / h_v_safe[1:]], dim=0)
    d_m = torch.cat([-c_mom / h_v_safe[:-1], z_row], dim=0)
    b_m = 1.0 - a_m - d_m
    nv = int(u_vert_star.shape[2])
    rhs = u_vert_star.permute(1, 0, 2).reshape(nzo, 3 * nv)
    sol = solve_tridiagonal_batched(a_m.repeat(1, 3), b_m.repeat(1, 3), d_m.repeat(1, 3), rhs)
    u_out = sol.reshape(nzo, 3, nv).permute(1, 0, 2).contiguous()
    return _clamp_vert_speed(project_vert_tangent_xyz(mesh, u_out, wet_ef))


def _ogcm_vadv_ws3_vert_pytorch(
    mesh: SCVTMesh,
    f_base_v: torch.Tensor,
    u_vert_s: torch.Tensor,
    w_vel: torch.Tensor,
    wet_ef: torch.Tensor,
    bcs: dict[str, Any],
    dt: float,
) -> torch.Tensor:
    """Add 3rd-order non-uniform upwind-biased vertical advection of vertex 3D velocity.

    AOBA Formulation Eq. (9.8b); Leonard (1979); Wicker & Skamarock (2002).
    """
    nzo = int(u_vert_s.shape[1])
    if nzo <= 1:
        return f_base_v
    h_v = torch.clamp(bcs["h_v_safe"], min=0.5)
    wet_int_vf = bcs["wet_int_vf"]
    cov = bcs["vc"]["cells_on_vert"]
    dt_s = max(float(dt), 1.0)
    w_int_raw = w_vel[1:-1, cov].mean(dim=-1)
    w_cap = (0.80 / dt_s) * 0.5 * (h_v[:-1] + h_v[1:])
    w_int = torch.clamp(w_int_raw, -w_cap, w_cap) * wet_int_vf

    # Default 2nd-order linear interface interpolation on stretched z* grid
    h_m = h_v[:-1].unsqueeze(0)
    h_mp1 = h_v[1:].unsqueeze(0)
    u_lin = (h_mp1 * u_vert_s[:, :-1] + h_m * u_vert_s[:, 1:]) / (h_m + h_mp1)
    u_upw = u_lin
    u_dnw = u_lin
    if nzo >= 3:
        # Upwelling (w_m >= 0): (d, u, u2) = (m, m+1, m+2)
        d1 = 0.5 * h_v[:-2]
        d2 = 0.5 * h_v[1:-1]
        d3 = h_v[1:-1] + 0.5 * h_v[2:]
        ld = ((d2 * d3) / ((d1 + d2) * (d1 + d3))).unsqueeze(0)
        lu = ((d1 * d3) / ((d1 + d2) * (d3 - d2))).unsqueeze(0)
        lu2 = 1.0 - ld - lu
        u3_up = ld * u_vert_s[:, :-2] + lu * u_vert_s[:, 1:-1] + lu2 * u_vert_s[:, 2:]
        ok_up = (wet_int_vf[1:] > 0.5).unsqueeze(0)
        u_upw = torch.cat([torch.where(ok_up, u3_up, u_lin[:, :-1]), u_lin[:, -1:]], dim=1)

        # Downwelling (w_m < 0): (d, u, u2) = (m+1, m, m-1)
        d1 = 0.5 * h_v[2:]
        d2 = 0.5 * h_v[1:-1]
        d3 = h_v[1:-1] + 0.5 * h_v[:-2]
        ld = ((d2 * d3) / ((d1 + d2) * (d1 + d3))).unsqueeze(0)
        lu = ((d1 * d3) / ((d1 + d2) * (d3 - d2))).unsqueeze(0)
        lu2 = 1.0 - ld - lu
        u3_dn = ld * u_vert_s[:, 2:] + lu * u_vert_s[:, 1:-1] + lu2 * u_vert_s[:, :-2]
        ok_dn = (wet_int_vf[:-1] > 0.5).unsqueeze(0)
        u_dnw = torch.cat([u_lin[:, :1], torch.where(ok_dn, u3_dn, u_lin[:, 1:])], dim=1)

    # Cell-centered w_dir upwinds BOTH interfaces identically at interior wet cells
    # so 2*dz growth is non-positive under all dw/dz; one-sided wet boundary cells are inflow-only.
    nv = int(u_vert_s.shape[2])
    w_dn = torch.zeros((nzo, nv), device=u_vert_s.device, dtype=u_vert_s.dtype)
    w_up = torch.zeros((nzo, nv), device=u_vert_s.device, dtype=u_vert_s.dtype)
    has_dn = torch.zeros((nzo, nv), device=u_vert_s.device, dtype=u_vert_s.dtype)
    has_up = torch.zeros((nzo, nv), device=u_vert_s.device, dtype=u_vert_s.dtype)
    w_dn[:-1] = w_int
    w_up[1:] = w_int
    has_dn[:-1] = wet_int_vf
    has_up[1:] = wet_int_vf
    both = (has_dn > 0.5) & (has_up > 0.5)
    only_dn = (has_dn > 0.5) & (~both)
    only_up = (has_up > 0.5) & (~both)
    w_dir = torch.where(both, 0.5 * (w_dn + w_up), torch.where(only_dn, w_dn, w_up))

    u_dn = u_vert_s.clone()
    u_dn[:, :-1] = torch.where((w_dir[:-1] >= 0.0).unsqueeze(0), u_upw, u_dnw)
    u_up = u_vert_s.clone()
    u_up[:, 1:] = torch.where((w_dir[1:] >= 0.0).unsqueeze(0), u_upw, u_dnw)
    h_v3 = h_v.unsqueeze(0)
    adv_v = torch.where(
        both.unsqueeze(0),
        w_dir.unsqueeze(0) * ((u_dn - u_up) / h_v3),
        torch.where(
            only_dn.unsqueeze(0),
            torch.clamp(w_dn, min=0.0).unsqueeze(0) * ((u_dn - u_vert_s) / h_v3),
            torch.where(
                only_up.unsqueeze(0),
                -torch.clamp(w_up, max=0.0).unsqueeze(0) * ((u_up - u_vert_s) / h_v3),
                torch.zeros_like(u_vert_s),
            ),
        ),
    )
    return f_base_v + project_vert_tangent_xyz(mesh, adv_v, wet_ef)


def _compute_bgrid_fixed_forcing_pytorch(
    mesh: SCVTMesh,
    u_vert_0: torch.Tensor,
    p_bern_b: torch.Tensor,
    visc_v: torch.Tensor,
    tau_n_e: torch.Tensor,
    w_vel: torch.Tensor,
    wet_ef: torch.Tensor,
    bcs: dict[str, Any],
    dt: float,
    include_vadv: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    inv_rho = 1.0 / float(C.RHO_SEAWATER)
    pgf_e = (-inv_rho * (p_bern_b[:, c1] - p_bern_b[:, c0]) * bcs["inv_dc_e"].unsqueeze(0)) * wet_ef
    force_e = pgf_e + (inv_rho * tau_n_e.unsqueeze(0) * bcs["tau_w_over_h_e"]) * wet_ef
    f_vert = reconstruct_vert_xyz_from_edges(mesh, force_e, wet_ef) + visc_v

    if include_vadv:
        cov = bcs["vc"]["cells_on_vert"]
        w_int_v = w_vel[1:-1, cov].mean(dim=-1) * bcs["wet_int_vf"]
        cfl_lim = 0.45 / max(float(dt), 1.0)
        w_pos = torch.clamp(w_int_v, min=0.0)
        w_neg = torch.clamp(w_int_v, max=0.0)
        adv_v = torch.zeros_like(u_vert_0)
        fac_up = torch.clamp(w_pos / bcs["h_v_safe"][:-1], max=cfl_lim).unsqueeze(0)
        fac_dn = torch.clamp((-w_neg) / bcs["h_v_safe"][1:], max=cfl_lim).unsqueeze(0)
        adv_v[:, :-1] = adv_v[:, :-1] - fac_up * (u_vert_0[:, :-1] - u_vert_0[:, 1:]) * bcs["wet_int_vf"].unsqueeze(0)
        adv_v[:, 1:] = adv_v[:, 1:] + fac_dn * (u_vert_0[:, :-1] - u_vert_0[:, 1:]) * bcs["wet_int_vf"].unsqueeze(0)
        f_vert = f_vert + adv_v
    f_vert = project_vert_tangent_xyz(mesh, f_vert, wet_ef)
    return f_vert, pgf_e


def step_ogcm_bgrid_baroclinic_momentum(
    mesh: SCVTMesh,
    ogcm: "OceanOGCMState",
    cache: dict[str, Any],
    u_edge_cur: torch.Tensor,
    p_baroc: torch.Tensor,
    p_bt0: torch.Tensor,
    tau_n_e: torch.Tensor,
    av_diag: torch.Tensor,
    h_e_safe: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_ef: torch.Tensor,
    tau_w_over_h_e: torch.Tensor,
    dc2: float,
    a_h_nd: float,
    nu_4_nd: float,
    a_div: float,
    c_drag_bot: float,
    r_rayleigh: float,
    dt: float,
    enable_ws3_vertical_momentum: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance dual-vertex B-grid (`"b"`) 3D baroclinic velocity + Rhie-Chow edge stabilization."""
    bcs = _prepare_bgrid_static_cache(
        mesh, ogcm, cache, wet_ef, wet_int_ef, h_e_safe, tau_w_over_h_e, c_drag_bot
    )
    vc = bcs["vc"]
    if ogcm.u_vert_xyz is None:
        ogcm.u_vert_xyz = reconstruct_vert_xyz_from_edges(mesh, u_edge_cur, wet_ef)
    u_v0 = _clamp_vert_speed(project_vert_tangent_xyz(mesh, ogcm.u_vert_xyz, wet_ef))

    a_h_b_nd = min(float(a_h_nd), 0.012 / max(float(dt), 1.0))
    nu_4_b_nd = min(float(nu_4_nd), 0.00025 / max(float(dt), 1.0))
    visc_v = compute_bgrid_vert_biharmonic(mesh, u_v0, wet_ef, dc2, a_h_b_nd, nu_4_b_nd, dt=dt)

    u_e_proj0 = project_vert_xyz_to_edges(mesh, u_v0, wet_ef)
    div_u0 = compute_scvt_divergence(mesh, u_e_proj0) * wet_cf
    ke_v = 0.5 * (u_v0 * u_v0).sum(dim=0) * bcs["wet_vf_any"]
    v0 = mesh.verts_on_edge[:, 0]
    v1 = mesh.verts_on_edge[:, 1]
    ke_e = 0.5 * (ke_v[:, v0] + ke_v[:, v1]) * wet_ef
    w_vor_ke = cache["w_vor_edge"].unsqueeze(0) * ke_e
    ke_c = (
        (w_vor_ke[:, mesh.edges_on_cell] * cache["active_eoc"].unsqueeze(0)).sum(dim=-1)
        * cache["inv_area_c"].unsqueeze(0)
        * wet_cf
    )
    p_bern_b = (p_baroc + p_bt0 + C.RHO_SEAWATER * (ke_c - float(a_div) * div_u0)) * wet_cf

    use_gpu = _can_use_ogcm_vert_gpu(u_v0)
    use_ws3 = bool(enable_ws3_vertical_momentum and ogcm.w_vel is not None and int(u_v0.shape[1]) > 1)
    if use_gpu:
        f_vert, pgf_e = dispatch_ogcm_bgrid_f_fixed_metal(
            mesh,
            u_vert_0=u_v0,
            p_bern=p_bern_b,
            visc_v=visc_v,
            tau_n_e=tau_n_e,
            tau_w_over_h_e=tau_w_over_h_e,
            w_vel=ogcm.w_vel,
            h_v_safe=bcs["h_v_safe"],
            dz_int_v=bcs["dz_int_v"],
            wet_ef=wet_ef,
            wet_int_vf=bcs["wet_int_vf"],
            cells_on_vert=vc["cells_on_vert"],
            dt=dt,
            include_vadv=not use_ws3,
        )
    else:
        f_vert, pgf_e = _compute_bgrid_fixed_forcing_pytorch(
            mesh, u_v0, p_bern_b, visc_v, tau_n_e, ogcm.w_vel, wet_ef, bcs, dt,
            include_vadv=not use_ws3,
        )

    u_vs = u_v0
    f_stage_v = torch.zeros_like(f_vert) if (use_gpu and use_ws3) else None
    is_coast_f = bcs["wet_vf_coast"]
    for rk_dt in (dt / 3.0, 0.5 * dt, dt):
        u_es = project_vert_xyz_to_edges(mesh, u_vs, wet_ef)
        if use_ws3:
            if use_gpu:
                assert f_stage_v is not None
                f_use_v = dispatch_ogcm_vadv_ws3_vert_metal(
                    mesh,
                    f_base_v=f_vert,
                    u_vert_s=u_vs,
                    w_vel=ogcm.w_vel,
                    h_v_safe=bcs["h_v_safe"],
                    wet_ef=wet_ef,
                    wet_int_vf=bcs["wet_int_vf"],
                    dt=dt,
                    out=f_stage_v,
                )
            else:
                f_use_v = _ogcm_vadv_ws3_vert_pytorch(mesh, f_vert, u_vs, ogcm.w_vel, wet_ef, bcs, dt)
        else:
            f_use_v = f_vert
        if use_gpu:
            u_vs, _ = dispatch_ogcm_bgrid_rk3_stage_metal(
                mesh,
                u_vert_0=u_v0,
                u_vert_s=u_vs,
                u_edge_s=u_es,
                f_fixed_v=f_use_v,
                is_bot_vf=bcs["is_bot_vf"],
                wet_ef=wet_ef,
                rk_dt=rk_dt,
                r_rayleigh=r_rayleigh,
                w_e_skew=bcs["w_e_skew"],
                inv_skew_v=bcs["inv_skew_v"],
                need_lamb=False,
                c_apvm_dt=C_APVM_BC * float(dt),
            )
        else:
            zeta_v = compute_scvt_vorticity(mesh, u_es) * bcs["wet_vf_int"]
            q_v = (zeta_v + bcs["f_vert"].unsqueeze(0)) * bcs["wet_vf_int"]
            om_v = _compute_apvm_pv_vert(q_v, u_vs, bcs["wet_vf_int"], vc, C_APVM_BC * float(dt)).unsqueeze(0)
            r_v = vc["r_vert"].unsqueeze(1)
            lamb_v = -om_v * torch.linalg.cross(r_v.expand(u_vs.shape), u_vs, dim=0)
            u_mag = torch.sqrt(torch.clamp((u_vs * u_vs).sum(dim=0), min=0.0))
            inv_dx_v = torch.sqrt(torch.clamp(bcs["inv_area_v"], min=0.0)).unsqueeze(0)
            r_coast = is_coast_f * (2.5e-2 * inv_dx_v * torch.clamp(u_mag, min=0.10))
            r_tot = float(r_rayleigh) + r_coast + bcs["is_bot_vf"] * torch.clamp(u_mag, min=0.05)
            inv_d = (1.0 / (1.0 + float(rk_dt) * r_tot)).unsqueeze(0)
            u_raw = (u_v0 + float(rk_dt) * (f_use_v + lamb_v)) * inv_d
            u_vs = _clamp_vert_speed(project_vert_tangent_xyz(mesh, u_raw, wet_ef))

    u_v_star = _solve_bgrid_vert_vdiff(mesh, u_vs, av_diag, wet_ef, bcs, dt)

    pgf_v = reconstruct_vert_xyz_from_edges(mesh, pgf_e, wet_ef)
    pgf_bar_e = project_vert_xyz_to_edges(mesh, pgf_v, wet_ef)
    u_star_raw = torch.clamp(
        (
            project_vert_xyz_to_edges(mesh, u_v_star, wet_ef)
            + (ALPHA_RC_BGRID * float(dt)) * (pgf_e - pgf_bar_e)
        )
        * wet_ef,
        -OGCM_U_VERT_MAX,
        OGCM_U_VERT_MAX,
    )
    return u_star_raw, u_v_star


def couple_ogcm_bc_helmholtz(
    mesh: SCVTMesh,
    u_c_star: torch.Tensor,
    u_v_star: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    bcs: dict[str, Any],
    gamma_rot: float = GAMMA_ROT_BC,
    gamma_div: float = GAMMA_DIV_BC,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Coastal-exact Hodge-Helmholtz coupling between B-grid `u_v_star` and C-grid `u_c_star`."""
    u_b2c = project_vert_xyz_to_edges(mesh, u_v_star, wet_ef)
    if _can_use_ogcm_vert_gpu(u_c_star):
        return dispatch_ogcm_bc_helmholtz_metal(
            mesh,
            u_c_star=u_c_star,
            u_v_star=u_v_star,
            u_b2c=u_b2c,
            wet_cf=wet_cf,
            wet_ef=wet_ef,
            psi_scale_v=bcs["vc"]["psi_scale_v"],
            gamma_rot=gamma_rot,
            gamma_div=gamma_div,
            alpha_null=ALPHA_NULL_BC,
        )

    vc = bcs["vc"]
    du_e = (u_c_star - u_b2c) * wet_ef
    psi_v = (
        (du_e[:, mesh.edges_on_vert] * vc["esv_dc"].unsqueeze(0)).sum(dim=-1)
        * bcs["wet_vf_int"]
        * vc["psi_scale_v"].unsqueeze(0)
    )
    v0 = mesh.verts_on_edge[:, 0]
    v1 = mesh.verts_on_edge[:, 1]
    du_c_rot = (-float(gamma_rot) * (psi_v[:, v1] - psi_v[:, v0]) * bcs["inv_dv_e"].unsqueeze(0)) * wet_ef
    u_c_out = (u_c_star + du_c_rot) * wet_ef

    d_div_c = compute_scvt_divergence(mesh, du_e) * wet_cf
    c0 = mesh.cells_on_edge[:, 0]
    c1 = mesh.cells_on_edge[:, 1]
    a_edge = 0.5 * (bcs["area_c"][c0] + bcs["area_c"][c1])
    w_pair = (wet_cf[:, c0] * wet_cf[:, c1]) * wet_ef
    du_b_div_e = (
        -float(gamma_div) * 0.125 * a_edge.unsqueeze(0) * (d_div_c[:, c1] - d_div_c[:, c0]) * bcs["inv_dc_e"].unsqueeze(0)
    ) * w_pair
    du_v_div = reconstruct_vert_xyz_from_edges(mesh, du_b_div_e, wet_ef)

    u_cand_v = u_v_star + du_v_div
    u_cand_e = project_vert_xyz_to_edges(mesh, u_cand_v, wet_ef)
    u_cand_rec = reconstruct_vert_xyz_from_edges(mesh, u_cand_e, wet_ef)
    n_wet = bcs["n_wet"]
    is_int = (n_wet > 2.5).unsqueeze(0)
    is_coast = ((n_wet > 0.5) & (n_wet <= 2.5)).unsqueeze(0)
    # 4th-order dual-vertex ker(P_v) nullspace filter: (I - R_v P_v)^2 on interior vertices only
    n1_v = torch.where(
        is_int,
        project_vert_tangent_xyz(mesh, u_cand_v - u_cand_rec, wet_ef),
        torch.zeros_like(u_cand_v),
    )
    n1_e = project_vert_xyz_to_edges(mesh, n1_v, wet_ef)
    n1_rec = reconstruct_vert_xyz_from_edges(mesh, n1_e, wet_ef)
    n2_v = n1_v - n1_rec
    u_int_v = project_vert_tangent_xyz(
        mesh,
        u_cand_v - float(ALPHA_NULL_BC) * n2_v,
        wet_ef,
    )
    u_c_rec = reconstruct_vert_xyz_from_edges(mesh, u_c_out, wet_ef)

    u_v_raw = torch.where(is_int, u_int_v, torch.where(is_coast, u_c_rec, torch.zeros_like(u_int_v)))
    return u_c_out, _clamp_vert_speed(u_v_raw)


def step_ogcm_bc_baroclinic_momentum(
    mesh: SCVTMesh,
    ogcm: "OceanOGCMState",
    cache: dict[str, Any],
    u_edge_cur: torch.Tensor,
    p_baroc: torch.Tensor,
    p_bt0: torch.Tensor,
    tau_n_e: torch.Tensor,
    av_diag: torch.Tensor,
    h_e_safe: torch.Tensor,
    wet_cf: torch.Tensor,
    wet_ef: torch.Tensor,
    wet_int_ef: torch.Tensor,
    tau_w_over_h_e: torch.Tensor,
    dc2: float,
    a_h_nd: float,
    nu_4_nd: float,
    a_div: float,
    c_drag_bot: float,
    r_rayleigh: float,
    dt: float,
    f_fixed_c_fn: Any,
    rk3_update_c_fn: Any,
    rk3_update_c_lamb_fn: Any = None,
    release_c_ws_fn: Any = None,
    u_edge_masked: bool = False,
    release_stale_u_vert: bool = False,
    enable_ws3_vertical_momentum: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Advance Helmholtz-coupled B-C grid (`"bc"`) 3D baroclinic momentum with ZERO TRiSK."""
    _ = a_div
    use_gpu = _can_use_ogcm_vert_gpu(u_edge_cur)
    bcs = _prepare_bgrid_static_cache(
        mesh, ogcm, cache, wet_ef, wet_int_ef, h_e_safe, tau_w_over_h_e, c_drag_bot,
        compact_gpu_bc=bool(use_gpu and rk3_update_c_lamb_fn is not None),
    )
    vc = bcs["vc"]
    if ogcm.u_vert_xyz is None:
        ogcm.u_vert_xyz = reconstruct_vert_xyz_from_edges(mesh, u_edge_cur, wet_ef)
    if use_gpu:
        u_v0 = project_vert_tangent_xyz(mesh, ogcm.u_vert_xyz, wet_ef)
    else:
        u_v0 = _clamp_vert_speed(project_vert_tangent_xyz(mesh, ogcm.u_vert_xyz, wet_ef))
    if release_stale_u_vert:
        ogcm.u_vert_xyz = u_v0
    u_c0 = u_edge_cur if u_edge_masked else (u_edge_cur * wet_ef)

    a_h_b_nd = min(float(a_h_nd), 0.012 / max(float(dt), 1.0))
    nu_4_b_nd = min(float(nu_4_nd), 0.00025 / max(float(dt), 1.0))
    visc_v = compute_bgrid_vert_biharmonic(mesh, u_v0, wet_ef, dc2, a_h_b_nd, nu_4_b_nd, dt=dt)

    _, p_bern_c = f_fixed_c_fn()
    use_ws3 = bool(enable_ws3_vertical_momentum and ogcm.w_vel is not None and int(u_v0.shape[1]) > 1)
    if use_gpu:
        f_fixed_v, _ = dispatch_ogcm_bgrid_f_fixed_metal(
            mesh,
            u_vert_0=u_v0,
            p_bern=p_bern_c,
            visc_v=visc_v,
            tau_n_e=tau_n_e,
            tau_w_over_h_e=tau_w_over_h_e,
            w_vel=ogcm.w_vel,
            h_v_safe=bcs["h_v_safe"],
            dz_int_v=bcs["dz_int_v"],
            wet_ef=wet_ef,
            wet_int_vf=bcs["wet_int_vf"],
            cells_on_vert=vc["cells_on_vert"],
            dt=dt,
            need_pgf_e=False,
            include_vadv=not use_ws3,
        )
    else:
        f_fixed_v, _ = _compute_bgrid_fixed_forcing_pytorch(
            mesh, u_v0, p_bern_c, visc_v, tau_n_e, ogcm.w_vel, wet_ef, bcs, dt,
            include_vadv=not use_ws3,
        )
    visc_v = p_bern_c = None  # type: ignore[assignment]

    u_cs = u_c0
    u_vs = u_v0
    f_stage_v = torch.zeros_like(f_fixed_v) if (use_gpu and use_ws3) else None
    if not use_gpu:
        n_wet = bcs["n_wet"]
        is_int = (n_wet > 2.5).unsqueeze(0)
        is_coast = ((n_wet > 0.5) & (n_wet <= 2.5)).unsqueeze(0)
    for stage_i, rk_dt in enumerate((dt / 3.0, 0.5 * dt, dt)):
        if use_ws3:
            if use_gpu:
                assert f_stage_v is not None
                f_use_v = dispatch_ogcm_vadv_ws3_vert_metal(
                    mesh,
                    f_base_v=f_fixed_v,
                    u_vert_s=u_vs,
                    w_vel=ogcm.w_vel,
                    h_v_safe=bcs["h_v_safe"],
                    wet_ef=wet_ef,
                    wet_int_vf=bcs["wet_int_vf"],
                    dt=dt,
                    out=f_stage_v,
                )
            else:
                f_use_v = _ogcm_vadv_ws3_vert_pytorch(mesh, f_fixed_v, u_vs, ogcm.w_vel, wet_ef, bcs, dt)
        else:
            f_use_v = f_fixed_v
        if use_gpu:
            u_vs_next, lamb_v = dispatch_ogcm_bgrid_rk3_stage_metal(
                mesh,
                u_vert_0=u_v0,
                u_vert_s=u_vs,
                u_edge_s=u_cs,
                f_fixed_v=f_use_v,
                is_bot_vf=bcs["is_bot_vf"],
                wet_ef=wet_ef,
                rk_dt=rk_dt,
                r_rayleigh=r_rayleigh,
                w_e_skew=bcs["w_e_skew"],
                inv_skew_v=bcs["inv_skew_v"],
                need_lamb=True,
                c_apvm_dt=C_APVM_BC * float(dt),
            )
            assert lamb_v is not None
            if rk3_update_c_lamb_fn is not None:
                u_cs_next = rk3_update_c_lamb_fn(u_cs, lamb_v, rk_dt, stage_i)
            else:
                cor_3d_bc = (
                    dispatch_ogcm_project_vert_metal(mesh, u_vert_xyz=lamb_v, wet_ef=wet_ef)
                    * (2.0 * bcs["alpha_cor_e"])
                )
                u_cs_next = rk3_update_c_fn(u_cs, cor_3d_bc, rk_dt, stage_i)
            lamb_v = None  # type: ignore[assignment]
        else:
            eov = mesh.edges_on_vert
            v0 = mesh.verts_on_edge[:, 0]
            v1 = mesh.verts_on_edge[:, 1]
            u_c_rec = reconstruct_vert_xyz_from_edges(mesh, u_cs, wet_ef)
            u_vs_safe = torch.where(torch.isfinite(u_vs), u_vs, u_c_rec)
            zeta_vc = compute_scvt_vorticity(mesh, u_cs) * bcs["wet_vf_int"]
            q_v = (zeta_vc + bcs["f_vert"].unsqueeze(0)) * bcs["wet_vf_int"]
            om_v = _compute_apvm_pv_vert(q_v, u_vs_safe, bcs["wet_vf_int"], vc, C_APVM_BC * float(dt)).unsqueeze(0)
            r_v = vc["r_vert"].unsqueeze(1)

            fw = (bcs["w_e_skew"] * u_cs)[:, eov]
            f_v = (vc["n_xyz_e"][:, eov].unsqueeze(1) * fw.unsqueeze(0)).sum(dim=-1)
            lamb_c = -(om_v * bcs["inv_skew_v"].unsqueeze(0)) * torch.linalg.cross(r_v.expand(f_v.shape), f_v, dim=0)
            # Coastal planetary Coriolis fallback on strait/bight edges touching two coastal vertices (n_int == 0)
            u_c_rec_cl = _clamp_vert_speed(u_c_rec)
            lamb_int_only = torch.where(is_int, lamb_c, torch.zeros_like(lamb_c))
            lamb_coast_v = -(bcs["f_vert"].view(1, 1, -1)) * torch.linalg.cross(r_v.expand(u_c_rec_cl.shape), u_c_rec_cl, dim=0)
            is_coast_only_e = (n_wet[:, v0] <= 2.5) & (n_wet[:, v1] <= 2.5) & (n_wet[:, v0] > 0.5) & (n_wet[:, v1] > 0.5)
            cor_int_e = bcs["alpha_cor_e"].unsqueeze(0) * (lamb_int_only[:, :, v0] + lamb_int_only[:, :, v1])
            cor_cst_e = 0.5 * (lamb_coast_v[:, :, v0] + lamb_coast_v[:, :, v1])
            cor_vec_e = torch.where(is_coast_only_e.unsqueeze(0), cor_cst_e, cor_int_e)
            cor_3d_bc = (cor_vec_e * vc["n_xyz_e"].unsqueeze(1)).sum(dim=0) * wet_ef
            u_cs_next = rk3_update_c_fn(u_cs, cor_3d_bc, rk_dt, stage_i)

            lamb_b = -om_v * torch.linalg.cross(r_v.expand(u_vs_safe.shape), u_vs_safe, dim=0)
            u_mag_v = torch.sqrt(torch.clamp((u_vs_safe * u_vs_safe).sum(dim=0), min=0.0))
            r_tot_v = float(r_rayleigh) + bcs["is_bot_vf"] * torch.clamp(u_mag_v, min=0.05)
            inv_dv = (1.0 / (1.0 + float(rk_dt) * r_tot_v)).unsqueeze(0)
            u_v_int = project_vert_tangent_xyz(
                mesh,
                (u_v0 + float(rk_dt) * (f_use_v + lamb_b)) * inv_dv,
                wet_ef,
            )
            u_vs_next = _clamp_vert_speed(
                torch.where(is_int, u_v_int, torch.where(is_coast, u_c_rec, torch.zeros_like(u_v_int)))
            )

        u_cs = u_cs_next
        u_vs = u_vs_next
    if release_stale_u_vert:
        ogcm.u_vert_xyz = u_vs
    f_fixed_v = u_v0 = u_c0 = u_cs_next = u_vs_next = None  # type: ignore[assignment]
    if release_c_ws_fn is not None:
        release_c_ws_fn()

    nzo = int(u_cs.shape[0])
    if 1 <= nzo <= 64 and use_gpu:
        u_c_vdiff = dispatch_ogcm_mom_vdiff_metal(
            mesh,
            u_star=u_cs,
            av_diag=av_diag,
            h_e_safe=h_e_safe,
            dz_int_e=cache["dz_int_e"],
            wet_ef=wet_ef,
            wet_int_ef=wet_int_ef,
            dt=dt,
        )
    else:
        c0 = mesh.cells_on_edge[:, 0]
        c1 = mesh.cells_on_edge[:, 1]
        av_e = 0.5 * (av_diag[:, c0] + av_diag[:, c1])
        c_mom = (float(dt) * av_e / cache["dz_int_e"]) * wet_int_ef
        z_row = torch.zeros_like(u_cs[0:1])
        a_m = torch.cat([z_row, -c_mom / h_e_safe[1:]], dim=0)
        d_m = torch.cat([-c_mom / h_e_safe[:-1], z_row], dim=0)
        b_m = 1.0 - a_m - d_m
        u_c_vdiff = solve_tridiagonal_batched(a_m, b_m, d_m, u_cs)
    u_cs = None  # type: ignore[assignment]

    u_v_vdiff = _solve_bgrid_vert_vdiff(mesh, u_vs, av_diag, wet_ef, bcs, dt)
    if release_stale_u_vert:
        ogcm.u_vert_xyz = u_v_vdiff
    u_vs = None  # type: ignore[assignment]

    u_c_coupled, u_v_coupled = couple_ogcm_bc_helmholtz(
        mesh, u_c_vdiff.mul_(wet_ef), u_v_vdiff, wet_cf, wet_ef, bcs
    )
    if release_stale_u_vert:
        ogcm.u_vert_xyz = u_v_coupled
    u_c_vdiff = u_v_vdiff = None  # type: ignore[assignment]
    return u_c_coupled, u_v_coupled


def sync_ogcm_post_barotropic_vert_velocity(
    mesh: SCVTMesh,
    u_vert_star: torch.Tensor,
    u_new: torch.Tensor,
    u_star: torch.Tensor,
    wet_ef: torch.Tensor,
) -> torch.Tensor:
    """Lift post-barotropic depth-mean velocity increment `(u_new - u_star)` onto `u_vert_xyz`."""
    if _can_use_ogcm_vert_gpu(u_new):
        return dispatch_ogcm_bc_sync_post_barotropic_metal(
            mesh,
            u_vert_star=u_vert_star,
            u_new=u_new,
            u_star=u_star,
            wet_ef=wet_ef,
            u_max=OGCM_U_VERT_MAX,
        )
    du_bt_e = (u_new - u_star) * wet_ef
    du_bt_v = reconstruct_vert_xyz_from_edges(mesh, du_bt_e, wet_ef)
    u_cand_v = u_vert_star + du_bt_v
    u_lifted = project_vert_tangent_xyz(mesh, u_cand_v, wet_ef)
    n_wet = wet_ef[:, mesh.edges_on_vert].sum(dim=-1)
    is_coast = ((n_wet > 0.5) & (n_wet <= 2.5)).unsqueeze(0)
    if bool(is_coast.any()):
        u_new_rec = reconstruct_vert_xyz_from_edges(mesh, u_new, wet_ef)
        u_lifted = torch.where(is_coast, u_new_rec, u_lifted)
    return _clamp_vert_speed(u_lifted)


def get_ogcm_cell_winds(
    mesh: SCVTMesh,
    ogcm: "OceanOGCMState",
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(u_east, v_north)` `[N_zo, N_cells]` for OGCM diagnostics across `'c'`, `'b'`, `'bc'`."""
    mode = normalize_ocean_grid_mode(getattr(ogcm, "grid_mode", "c"))
    wet_ef = ogcm.wet_e.to(ogcm.u_edge.dtype)
    if mode == "b" and getattr(ogcm, "u_vert_xyz", None) is not None and ogcm.u_vert_xyz is not None:
        u_e_diag = project_vert_xyz_to_edges(mesh, ogcm.u_vert_xyz, wet_ef)
        return reconstruct_cell_winds(mesh, u_e_diag)
    return reconstruct_cell_winds(mesh, ogcm.u_edge * wet_ef)
