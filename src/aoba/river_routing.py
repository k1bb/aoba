"""Map-Free SCVT Voronoi River Routing (Priority-Flood Network + Kinematic Storage Delay).

Autonomously derives a globally acyclic river drainage network directly from `Earth2014`
surface topography on AOBA's SCVT Voronoi mesh using the optimal Priority-Flood algorithm
(Barnes, Lehman, & Mulla, 2014, *Computers & Geosciences*, 62, 117-127) — requiring ZERO
prescribed river-direction lookup maps so continental/paleoclimate/ice-sheet topography
changes automatically reorganize drainage basins.

Routes terrestrial surface/subsurface runoff (`runoff_total - runoff_ice`) down the
emergent Voronoi river network with slope-dependent kinematic wave velocity and exact
exponential-reservoir time integration (Mizukami et al., 2016, *Geosci. Model Dev.*, 9,
2223-2238; Miller et al., 1994, *J. Climate*, 7, 914-928), delivering focused freshwater
plumes (Amazon, Congo, Yangtze, Siberian Arctic rivers) to coastal ocean Voronoi cells
with exact float32 + Kahan mass conservation.

AOBA Formulation Reference: Sec. 7.9, Eq. (7.46) (Priority-Flood SCVT Voronoi River Routing & Dynamic Lake Spill).
"""

from __future__ import annotations

from dataclasses import dataclass
import heapq
import math
import numpy as np
import torch

from aoba import constants as C
from aoba.runtime import can_use_cuda_graph, get_obj_cuda_graph_uid, run_cuda_graph_cached
from aoba.surface import SURF_OCEAN, _kahan_add

# Kinematic river velocity parameters (Miller et al., 1994; Mizukami et al., 2016)
RIVER_V_REF_MS: float = 0.50       # Reference river flow velocity at S_ref [m s^-1]
RIVER_SLOPE_REF: float = 1.0e-3    # Reference topographic slope S_ref [-]
RIVER_V_MIN_MS: float = 0.15       # Minimum lowland/floodplain flow velocity [m s^-1]
RIVER_V_MAX_MS: float = 2.00       # Maximum steep mountain river velocity [m s^-1]
RIVER_SLOPE_MIN: float = 1.0e-4    # Minimum effective slope across filled flats [-]
RIVER_SLOPE_MAX: float = 1.0e-1    # Maximum effective slope cap [-]


@dataclass
class RiverRoutingState:
    """SCVT Voronoi river network topology (from Priority-Flood) and channel water storage."""

    downstream_idx: torch.Tensor   # [N_cells] int64 downstream neighbor index (self for ocean)
    reach_len_m: torch.Tensor      # [N_cells] float32 Voronoi reach length dc_edge [m]
    channel_slope: torch.Tensor    # [N_cells] float32 filled-DEM channel slope [-]
    flow_vel_ms: torch.Tensor      # [N_cells] float32 kinematic flow velocity [m s^-1]
    drain_area_m2: torch.Tensor    # [N_cells] float32 upstream catchment drainage area [m^2]
    is_land_river: torch.Tensor    # [N_cells] bool (True on non-ocean cells)
    storage_kg: torch.Tensor       # [N_cells] float32 prognostic liquid river water storage [kg]
    storage_comp: torch.Tensor     # [N_cells] float32 Kahan compensation for storage_kg [kg]
    discharge_m3s: torch.Tensor    # [N_cells] float32 instantaneous river discharge [m^3 s^-1]
    mouth_flux_kgm2s: torch.Tensor # [N_cells] float32 freshwater discharge into ocean cells [kg m^-2 s^-1]
    # Optional Kahan-compensated riverine biogeochemical solute transport (Land -> River -> Coastal Ocean)
    storage_n_kg: torch.Tensor | None = None      # [N_cells] river channel dissolved N storage [kg N]
    storage_n_comp: torch.Tensor | None = None    # [N_cells] Kahan compensation [kg N]
    storage_c_kg: torch.Tensor | None = None      # [N_cells] river channel fluvial C (DIC+DOC) storage [kg C]
    storage_c_comp: torch.Tensor | None = None    # [N_cells] Kahan compensation [kg C]
    storage_alk_mol: torch.Tensor | None = None   # [N_cells] river channel weathering alkalinity storage [mol eq]
    storage_alk_comp: torch.Tensor | None = None  # [N_cells] Kahan compensation [mol eq]
    storage_alk_soil_mol: torch.Tensor | None = None   # [N_cells] irrigated soil return-flow alkalinity storage [mol eq]
    storage_alk_soil_comp: torch.Tensor | None = None  # [N_cells] Kahan compensation [mol eq]
    mouth_n_kgn_m2s: torch.Tensor | None = None   # [N_cells] coastal ocean N delivery [kg N m^-2 s^-1]
    mouth_c_kgc_m2s: torch.Tensor | None = None   # [N_cells] coastal ocean C delivery [kg C m^-2 s^-1]
    mouth_alk_mol_m2s: torch.Tensor | None = None # [N_cells] coastal ocean Alk delivery [mol eq m^-2 s^-1]
    mouth_fe_mol_m2s: torch.Tensor | None = None  # [N_cells] coastal ocean bioavailable Fe delivery [mol Fe m^-2 s^-1]
    outgas_c_kgc_m2s: torch.Tensor | None = None  # [N_cells] in-stream CO2 evasion to atmosphere [kg C m^-2 s^-1]


def _analyze_priority_flood_depressions(
    z_np: np.ndarray,
    st_np: np.ndarray,
    adj: list[list[tuple[int, float]]],
    median_dc: float,
    area_np: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, list[tuple[int, float, list[int], np.ndarray]]]:
    """Run outer Priority-Flood and extract connected closed-depression floor chains.

    For each connected depression component `(st_np == 1) & (z_filled - z_np > 0.5)`, identifies its
    spill sill (`c_entry`, `u_sill = outer_ds[c_entry]`), lowest pit cell `m_pit`, and a connected
    floor chain `F` grown upward from `m_pit` up to `z_pit + min(95 m, 0.55 * d_comp)`.
    """
    from collections import deque

    nc = z_np.shape[0]
    visited = np.zeros(nc, dtype=bool)
    outer_ds = np.arange(nc, dtype=np.int64)
    outer_len = np.full(nc, median_dc, dtype=np.float64)
    z_filled = z_np.copy()
    pop_rank = np.full(nc, nc, dtype=np.int64)

    heap: list[tuple[float, int]] = []
    ocean_cells = np.nonzero(st_np == SURF_OCEAN)[0]
    if ocean_cells.size == 0:
        ocean_cells = np.array([int(np.argmin(z_np))], dtype=np.int64)

    for c in ocean_cells:
        ci = int(c)
        visited[ci] = True
        z_filled[ci] = 0.0
        heapq.heappush(heap, (0.0, ci))

    eps_z = 1.0e-3
    rank_ctr = 0
    while heap:
        elev_u, u = heapq.heappop(heap)
        pop_rank[u] = rank_ctr
        rank_ctr += 1
        for v, d_uv in adj[u]:
            if not visited[v]:
                visited[v] = True
                outer_ds[v] = u
                outer_len[v] = max(d_uv, 1.0)
                elev_v = max(float(z_np[v]), elev_u + eps_z)
                z_filled[v] = elev_v
                heapq.heappush(heap, (elev_v, v))

    in_dep = (st_np == 1) & ((z_filled - z_np) > 0.5)
    comp_id = np.full(nc, -1, dtype=np.int64)
    med_area = float(np.median(area_np)) if (area_np is not None and area_np.size > 0) else 1.245e10
    max_floor_cells = max(1, int(round(4.0e11 / max(med_area, 1.0))))
    dep_specs: list[tuple[int, float, list[int], np.ndarray]] = []

    cid = 0
    for seed in np.nonzero(in_dep)[0]:
        s_i = int(seed)
        if comp_id[s_i] >= 0:
            continue
        q: deque[int] = deque([s_i])
        comp_id[s_i] = cid
        comp_cells: list[int] = [s_i]
        while q:
            u = q.popleft()
            for v, _ in adj[u]:
                if in_dep[v] and comp_id[v] < 0:
                    comp_id[v] = cid
                    comp_cells.append(v)
                    q.append(v)

        c_entry = min(comp_cells, key=lambda c: int(pop_rank[c]))
        u_sill = int(outer_ds[c_entry])
        z_sill = float(z_filled[c_entry])
        m_pit = min(comp_cells, key=lambda c: (float(z_np[c]), c))
        z_pit = float(z_np[m_pit])
        d_comp = max(z_sill - z_pit, 0.0)
        z_floor_max = z_pit + d_comp if d_comp < 15.0 else (z_pit + min(95.0, 0.55 * d_comp))

        # Grow connected floor chain F from deepest pit cell m_pit
        floor_seen = {m_pit}
        f_heap: list[tuple[float, int]] = [(z_pit, m_pit)]
        floor_chain: list[int] = []
        while f_heap and len(floor_chain) < max_floor_cells:
            _, fu = heapq.heappop(f_heap)
            floor_chain.append(fu)
            for fv, _ in adj[fu]:
                if comp_id[fv] == cid and fv not in floor_seen and float(z_np[fv]) <= z_floor_max:
                    floor_seen.add(fv)
                    heapq.heappush(f_heap, (float(z_np[fv]), fv))

        comp_arr = np.asarray(comp_cells, dtype=np.int64)
        dep_specs.append((u_sill, z_sill, floor_chain, comp_arr))
        cid += 1

    return z_filled, outer_ds, outer_len, comp_id, pop_rank, dep_specs


def build_priority_flood_network(
    z_topo: torch.Tensor,
    surf_type: torch.Tensor,
    cells_on_edge: torch.Tensor,
    dc_edge: torch.Tensor,
    area_cell: torch.Tensor,
    z_topo_mean: torch.Tensor | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build globally acyclic Voronoi river network with inward endorheic basin routing.

    Floods inward from ocean cells (`surf_type == SURF_OCEAN`) via Priority-Flood
    (Barnes et al., 2014), then re-orients interior cells of closed Priority-Flood
    depressions inward into their connected lake-floor chain ending at the basin spill sill.
    """
    from collections import deque

    z_np = z_topo.detach().cpu().numpy().astype(np.float64)
    st_np = surf_type.detach().cpu().numpy().astype(np.int64)
    coe_np = cells_on_edge.detach().cpu().numpy().astype(np.int64)
    dc_np = dc_edge.detach().cpu().numpy().astype(np.float64)
    area_np = area_cell.detach().cpu().numpy().astype(np.float64)
    nc = z_np.shape[0]
    median_dc = float(np.median(dc_np)) if dc_np.size > 0 else 100000.0

    adj: list[list[tuple[int, float]]] = [[] for _ in range(nc)]
    for e in range(coe_np.shape[0]):
        u, v = int(coe_np[e, 0]), int(coe_np[e, 1])
        d = float(dc_np[e])
        adj[u].append((v, d))
        adj[v].append((u, d))

    z_filled, outer_ds, outer_len, comp_id, _, dep_specs = _analyze_priority_flood_depressions(
        z_np, st_np, adj, median_dc, area_np=area_np
    )
    downstream = outer_ds.copy()
    reach_len = outer_len.copy()
    z_slope_ref = z_filled.copy()

    # Re-orient closed-depression tributaries inward into the basin floor chain
    for cid, (u_sill, z_sill, floor_chain, comp_arr) in enumerate(dep_specs):
        in_floor = np.zeros(nc, dtype=bool)
        for j, fv in enumerate(floor_chain):
            in_floor[fv] = True
            z_slope_ref[fv] = float(z_np[fv])
            if j + 1 < len(floor_chain):
                nxt = floor_chain[j + 1]
                d_edge = median_dc
                for nb, d_uv in adj[fv]:
                    if nb == nxt:
                        d_edge = max(d_uv, 1.0)
                        break
                downstream[fv] = nxt
                reach_len[fv] = d_edge
            else:
                downstream[fv] = u_sill
                reach_len[fv] = outer_len[comp_arr[0]]
                # Prefer direct edge length from last floor cell to u_sill when adjacent
                d_exit = outer_len[fv] if outer_ds[fv] == u_sill else median_dc
                for nb, d_uv in adj[fv]:
                    if nb == u_sill:
                        d_exit = max(d_uv, 1.0)
                        break
                reach_len[fv] = d_exit

        inward_vis = np.zeros(nc, dtype=bool)
        inward_heap: list[tuple[float, int]] = []
        for fv in floor_chain:
            inward_vis[fv] = True
            heapq.heappush(inward_heap, (float(z_np[fv]), fv))

        while inward_heap:
            elev_u, u = heapq.heappop(inward_heap)
            for v, d_uv in adj[u]:
                if comp_id[v] == cid and not inward_vis[v]:
                    inward_vis[v] = True
                    downstream[v] = u
                    reach_len[v] = max(d_uv, 1.0)
                    elev_v = max(float(z_np[v]), elev_u + 1.0e-3)
                    z_slope_ref[v] = elev_v
                    heapq.heappush(inward_heap, (elev_v, v))

        # Preserve true exit slope from terminal floor cell to sill cell
        z_slope_ref[floor_chain[-1]] = max(float(z_np[floor_chain[-1]]), float(z_sill))

    # Channel slope along oriented DEM (falling back to catchment-mean elevation relief on coarse cells)
    dz = np.maximum(z_slope_ref - z_slope_ref[downstream], 0.0)
    if z_topo_mean is not None:
        zm_np = z_topo_mean.detach().cpu().numpy().astype(np.float64)
        dz = np.maximum(dz, np.maximum(zm_np - zm_np[downstream], 0.0))
    slope = np.clip(dz / np.maximum(reach_len, 1.0), RIVER_SLOPE_MIN, RIVER_SLOPE_MAX)
    slope[st_np == SURF_OCEAN] = RIVER_SLOPE_MIN

    # Verify global DAG via Kahn topological sort and accumulate drainage area upstream -> mouth
    in_deg = np.zeros(nc, dtype=np.int64)
    is_land_mask = st_np != SURF_OCEAN
    for u in range(nc):
        if is_land_mask[u]:
            ds = int(downstream[u])
            if ds != u:
                in_deg[ds] += 1

    q_topo: deque[int] = deque(int(u) for u in range(nc) if in_deg[u] == 0)
    topo_order: list[int] = []
    drain_area = area_np.copy()
    while q_topo:
        u = q_topo.popleft()
        topo_order.append(u)
        if is_land_mask[u]:
            ds = int(downstream[u])
            if ds != u:
                drain_area[ds] += drain_area[u]
                in_deg[ds] -= 1
                if in_deg[ds] == 0:
                    q_topo.append(ds)
    assert len(topo_order) == nc, f"River DAG cycle detected: sorted {len(topo_order)}/{nc}"

    return downstream, reach_len, slope, drain_area


def init_river_routing_state(mesh, device: torch.device | None = None, dtype: torch.dtype = torch.float32) -> RiverRoutingState:
    """Initialize Priority-Flood Voronoi river routing state from `mesh` geometry."""
    dev = device if device is not None else mesh.z_topo.device
    z_dem = getattr(mesh, "z_min_land", None)
    if z_dem is None:
        z_dem = mesh.z_topo
    ds_np, len_np, slp_np, area_np = build_priority_flood_network(
        z_dem, mesh.surf_type, mesh.cells_on_edge, mesh.dc_edge, mesh.area_cell,
        z_topo_mean=mesh.z_topo,
    )
    ds = torch.as_tensor(ds_np, device=dev, dtype=torch.int64)
    rlen = torch.as_tensor(len_np, device=dev, dtype=dtype)
    slp = torch.as_tensor(slp_np, device=dev, dtype=dtype)
    darea = torch.as_tensor(area_np, device=dev, dtype=dtype)
    is_land = (mesh.surf_type.to(dev) != SURF_OCEAN)

    # Slope-dependent kinematic wave velocity (Miller et al., 1994; Mizukami et al., 2016)
    vel = torch.clamp(RIVER_V_REF_MS * torch.sqrt(slp / RIVER_SLOPE_REF), RIVER_V_MIN_MS, RIVER_V_MAX_MS)
    nc = mesh.n_cells
    z0 = torch.zeros(nc, device=dev, dtype=dtype)
    return RiverRoutingState(
        downstream_idx=ds,
        reach_len_m=rlen,
        channel_slope=slp,
        flow_vel_ms=vel,
        drain_area_m2=darea,
        is_land_river=is_land,
        storage_kg=z0.clone(),
        storage_comp=z0.clone(),
        discharge_m3s=z0.clone(),
        mouth_flux_kgm2s=z0.clone(),
    )


def compute_priority_flood_depressions(
    z_valley: torch.Tensor,
    surf_type: torch.Tensor,
    cells_on_edge: torch.Tensor,
    area_cell: torch.Tensor | None = None,
) -> np.ndarray:
    """Compute Priority-Flood closed-depression storage depth `d_pf` [m] concentrated on basin floors.

    Uses Barnes, Lehman, & Mulla (2014) Priority-Flood seeded at ocean cells (`surf_type == SURF_OCEAN`)
    on valley-floor elevation `z_valley` (`Earth2014` subgrid `z_min_land` when available), isolating
    connected depression floors so upland catchment cells route tributaries cleanly into terminal
    endorheic lake beds (Caspian, Aral, Chad/Bodele, Eyre, Turpan, Qattara) instead of local ponding.
    """
    z_np = z_valley.detach().cpu().numpy().astype(np.float64)
    st_np = surf_type.detach().cpu().numpy().astype(np.int64)
    coe_np = cells_on_edge.detach().cpu().numpy().astype(np.int64)
    area_np = area_cell.detach().cpu().numpy().astype(np.float64) if area_cell is not None else None
    nc = z_np.shape[0]

    adj: list[list[tuple[int, float]]] = [[] for _ in range(nc)]
    for e in range(coe_np.shape[0]):
        u, v = int(coe_np[e, 0]), int(coe_np[e, 1])
        adj[u].append((v, 1.0))
        adj[v].append((u, 1.0))

    z_filled, _, _, _, _, dep_specs = _analyze_priority_flood_depressions(
        z_np, st_np, adj, 1.0, area_np=area_np
    )
    d_pf = np.zeros(nc, dtype=np.float64)
    for _, z_sill, floor_chain, _ in dep_specs:
        z_pit = float(z_np[floor_chain[0]])
        d_comp = max(float(z_sill) - z_pit, 0.0)
        m = len(floor_chain)
        for j, fv in enumerate(floor_chain):
            d_raw = max(float(z_filled[fv] - z_np[fv]), 0.0)
            if d_comp >= 15.0:
                z_next = float(z_np[floor_chain[j + 1]]) if (j + 1 < m) else float(z_sill)
                d_step = np.clip(max(z_next - float(z_np[fv]), 18.0), 12.0, 45.0)
                d_pf[fv] = min(d_raw, float(d_step))
            else:
                d_pf[fv] = d_raw
    return np.where(st_np == 1, d_pf, 0.0)


def step_river_routing_voronoi(
    river: RiverRoutingState,
    runoff_liquid_kgm2s: torch.Tensor,
    area_cell: torch.Tensor,
    dt: float,
    *,
    lake_state: object | None = None,
    record: dict[str, torch.Tensor] | None = None,
) -> torch.Tensor:
    """Advance Voronoi river channel storage by `dt` [s] and return ocean mouth flux [kg m^-2 s^-1].

    Uses exact exponential linear-reservoir outflow `f = -expm1(-v/L * dt)` per Voronoi cell,
    which is unconditionally positive and strictly conserves total liquid water mass
    (channel storage + dynamic lake storage + ocean river-mouth delivery == cumulative terrestrial runoff).

    When `lake_state` (`DynamicLakeState`) is provided, local terrestrial runoff (scaled by
    `1 - f_lake`) and upstream river inflow enter topographic lake basins (`v_cap_m3 > 0`) first
    via Kahan compensated summation. Endorheic basins (`v_lake < v_cap`) retain all inflow with
    zero downstream spill, whereas filled exorheic basins (`v_lake > v_cap`) spill the exact excess
    mass into the local river channel to drain downstream.

    `record`, if given, receives the water [kg] moved in this step for tracers that follow it: channel storage before the
    step `river_old`, local runoff `river_runoff`, channel outflow `river_out`, lake overflow `river_spill`, and `is_basin`.
    """
    storage_old = river.storage_kg
    is_land_f = river.is_land_river.to(runoff_liquid_kgm2s.dtype)
    is_ocn_f = 1.0 - is_land_f

    if lake_state is None:
        # 1. Add local terrestrial liquid runoff [kg] into river channel storage
        inflow_local_kg = torch.clamp(runoff_liquid_kgm2s, min=0.0) * area_cell * dt * is_land_f
        stor_mid, comp_mid = _kahan_add(river.storage_kg, inflow_local_kg, river.storage_comp)
        stor_pos = torch.clamp(stor_mid, min=0.0) * is_land_f

        # 2. Exact unconditional exponential outflow fraction f_out = 1 - exp(-(v / L) * dt)
        k_rate = river.flow_vel_ms / torch.clamp(river.reach_len_m, min=1.0)
        f_out = -torch.expm1(-torch.clamp(k_rate * dt, min=0.0, max=40.0))
        outflow_kg = (stor_pos * f_out) * is_land_f

        # 3. Scatter outflow to downstream Voronoi cell (land -> channel storage; ocean -> river mouth)
        inflow_up_kg = torch.zeros_like(outflow_kg)
        inflow_up_kg.scatter_add_(0, river.downstream_idx, outflow_kg)

        net_land_delta_kg = (inflow_up_kg * is_land_f) - outflow_kg
        stor_new, comp_new = _kahan_add(stor_mid, net_land_delta_kg, comp_mid)
        river.storage_kg = torch.clamp(stor_new, min=0.0) * is_land_f
        river.storage_comp = comp_new * is_land_f
        runoff_land_kg, spill_kg, has_basin_f = inflow_local_kg, torch.zeros_like(outflow_kg), torch.zeros_like(outflow_kg)
    else:
        # Coupled dynamic lake <-> river sill-overflow routing (exact Kahan water conservation)
        f_lake = getattr(lake_state, "f_lake")
        v_cap_m3 = getattr(lake_state, "v_cap_m3")
        v_lake_m3 = getattr(lake_state, "v_lake_m3")
        v_lake_comp = getattr(lake_state, "v_lake_comp")
        has_basin_f = (v_cap_m3 > 0.0).to(runoff_liquid_kgm2s.dtype) * is_land_f
        no_basin_f = (1.0 - has_basin_f) * is_land_f

        # Terrestrial runoff strictly from the non-lake fraction (1 - f_lake) of each land cell
        runoff_land_kg = torch.clamp(runoff_liquid_kgm2s, min=0.0) * torch.clamp(1.0 - f_lake, min=0.0, max=1.0) * area_cell * dt * is_land_f

        # 1. Existing channel water + non-basin local runoff drains via exact exponential reservoir
        stor_pre, comp_pre = _kahan_add(river.storage_kg, runoff_land_kg * no_basin_f, river.storage_comp)
        stor_pos = torch.clamp(stor_pre, min=0.0) * is_land_f
        k_rate = river.flow_vel_ms / torch.clamp(river.reach_len_m, min=1.0)
        f_out = -torch.expm1(-torch.clamp(k_rate * dt, min=0.0, max=40.0))
        outflow_kg = (stor_pos * f_out) * is_land_f

        # 2. Scatter channel outflow to downstream cells
        inflow_up_kg = torch.zeros_like(outflow_kg)
        inflow_up_kg.scatter_add_(0, river.downstream_idx, outflow_kg)

        # 3. Basin cells intercept local terrestrial runoff + upstream river inflow into lake volume
        lake_inflow_kg = (runoff_land_kg + inflow_up_kg) * has_basin_f
        dv_in_m3 = lake_inflow_kg * 1.0e-3  # rho_w = 1000 kg m^-3
        v_mid, v_comp_mid = _kahan_add(v_lake_m3, dv_in_m3, v_lake_comp)
        # Sill overflow: exact excess above topographic capacity v_cap_m3 spills into river channel
        dv_spill_m3 = torch.clamp(v_mid - v_cap_m3, min=0.0) * has_basin_f
        v_new, v_comp_new = _kahan_add(v_mid, -dv_spill_m3, v_comp_mid)
        lake_state.v_lake_m3 = torch.minimum(torch.clamp(v_new, min=0.0), v_cap_m3) * has_basin_f
        lake_state.v_lake_comp = v_comp_new * has_basin_f
        spill_kg = dv_spill_m3 * 1000.0

        inv_dt_l = 1.0 / max(dt, 1.0)
        lake_state.q_inflow_m3s = dv_in_m3 * inv_dt_l
        lake_state.q_spill_m3s = dv_spill_m3 * inv_dt_l

        # 4. Update river channel storage: non-basin cells receive inflow_up; basin cells receive spill_kg
        net_land_delta_kg = (inflow_up_kg * no_basin_f) + spill_kg - outflow_kg
        stor_new, comp_new = _kahan_add(stor_pre, net_land_delta_kg, comp_pre)
        river.storage_kg = torch.clamp(stor_new, min=0.0) * is_land_f
        river.storage_comp = comp_new * is_land_f

    if record is not None:
        record.update(
            river_old=storage_old, river_runoff=runoff_land_kg, river_out=outflow_kg, river_spill=spill_kg,
            is_basin=has_basin_f,
        )
    inv_dt = 1.0 / max(dt, 1.0)
    river.discharge_m3s = (outflow_kg * inv_dt) * 1.0e-3  # rho_w = 1000 kg m^-3 -> m^3 s^-1
    mouth_flux = (inflow_up_kg * is_ocn_f) / torch.clamp(area_cell * dt, min=1.0)
    river.mouth_flux_kgm2s = mouth_flux
    return mouth_flux


# Riverine biogeochemical solute parameters (Seitzinger et al., 2002; Regnier et al., 2013; Raymond et al., 2013)
RIVER_DENIT_K20_S: float = 0.03 / 86400.0    # In-stream / riparian denitrification rate at 20 degC [s^-1]
RIVER_CO2_EVAS_K20_S: float = 0.16 / 86400.0 # In-stream fluvial CO2 evasion rate at 20 degC (Q10 = 1.5) [s^-1]
RIVER_FE_ESTUARINE_MOL_KG: float = 1.0e-7    # Bioavailable riverine Fe surviving estuarine flocculation [mol kg^-1]


def step_river_solute_routing(
    river: RiverRoutingState,
    area_cell: torch.Tensor,
    dt: float,
    *,
    n_leach_kgn_m2s: torch.Tensor | None = None,
    c_export_kgc_m2s: torch.Tensor | None = None,
    alk_src_mol_m2s: torch.Tensor | None = None,
    t_sfc_k: torch.Tensor | None = None,
    lake_state: object | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Route terrestrial leached N, fluvial C, weathering Alk, and coastal Fe down the Voronoi river graph.

    Uses the exact same exponential linear-reservoir outflow `f_out = -expm1(-(v/L)*dt)` and
    Kahan compensated summation as water routing, retaining solutes inside closed endorheic
    sinks and non-spilling lake basins along the land -> river -> coastal ocean continuum.
    """
    dev = river.storage_kg.device
    dtype = river.storage_kg.dtype
    nc = int(river.storage_kg.shape[0])

    nss_cache = getattr(river, "_not_self_sink_cache", None)
    nss_key = (nc, dev, dtype)
    if nss_cache is None or nss_cache[0] != nss_key:
        is_land_f = river.is_land_river.to(dtype)
        is_ocn_f = 1.0 - is_land_f
        cell_idx = torch.arange(nc, device=dev, dtype=river.downstream_idx.dtype)
        not_self_sink = (river.downstream_idx != cell_idx).to(dtype)
        ds_idx_3 = river.downstream_idx.unsqueeze(0).expand(3, -1).contiguous()
        nss_cache = (nss_key, is_land_f, is_ocn_f, not_self_sink, ds_idx_3)
        setattr(river, "_not_self_sink_cache", nss_cache)
    _, is_land_f, is_ocn_f, not_self_sink, ds_idx_3 = nss_cache

    z: torch.Tensor | None = None
    for _sol_attr in (
        "storage_n_kg",
        "storage_n_comp",
        "storage_c_kg",
        "storage_c_comp",
        "storage_alk_mol",
        "storage_alk_comp",
        "storage_alk_soil_mol",
        "storage_alk_soil_comp",
    ):
        if getattr(river, _sol_attr) is None:
            if z is None:
                z = torch.zeros((nc,), device=dev, dtype=dtype)
            setattr(river, _sol_attr, z.clone())
    assert river.storage_n_kg is not None and river.storage_n_comp is not None
    assert river.storage_c_kg is not None and river.storage_c_comp is not None
    assert river.storage_alk_mol is not None and river.storage_alk_comp is not None
    assert river.storage_alk_soil_mol is not None and river.storage_alk_soil_comp is not None

    has_lake = lake_state is not None
    v_cap_lk = getattr(lake_state, "v_cap_m3") if has_lake else None
    q_spill_lk = getattr(lake_state, "q_spill_m3s") if has_lake else None
    q_inflow_lk = getattr(lake_state, "q_inflow_m3s", None) if has_lake else None
    has_q_inflow_lk = q_inflow_lk is not None

    f_denit_const = -math.expm1(-RIVER_DENIT_K20_S * dt)
    f_evas_const = -math.expm1(-RIVER_CO2_EVAS_K20_S * dt)
    f_alk_ret = -math.expm1(-min(max(float(dt), 0.0) / (30.0 * 86400.0), 40.0))

    def _solute_core(
        stor_n: torch.Tensor,
        comp_n: torch.Tensor,
        stor_c: torch.Tensor,
        comp_c: torch.Tensor,
        stor_alk: torch.Tensor,
        comp_alk: torch.Tensor,
        stor_alk_soil: torch.Tensor,
        comp_alk_soil: torch.Tensor,
        mouth_w_flux: torch.Tensor,
        area_c: torch.Tensor,
        n_leach: torch.Tensor | None,
        c_export: torch.Tensor | None,
        alk_src: torch.Tensor | None,
        t_sfc: torch.Tensor | None,
        v_cap_m3: torch.Tensor | None,
        q_spill: torch.Tensor | None,
        q_inflow: torch.Tensor | None,
    ) -> list[torch.Tensor]:
        if v_cap_m3 is not None and q_spill is not None:
            has_basin = v_cap_m3 > 0.0
            if q_inflow is not None:
                spill_frac = torch.where(
                    has_basin,
                    torch.clamp(q_spill / torch.clamp(q_inflow, min=1.0e-12), 0.0, 1.0),
                    torch.ones_like(q_spill),
                )
            else:
                spill_frac = torch.where(has_basin & (q_spill <= 0.0), torch.zeros_like(q_spill), torch.ones_like(q_spill))
            can_flush = not_self_sink * spill_frac.to(dtype)
        else:
            can_flush = not_self_sink

        k_rate = river.flow_vel_ms / torch.clamp(river.reach_len_m, min=1.0)
        f_out = -torch.expm1(-torch.clamp(k_rate * dt, min=0.0, max=40.0))
        inv_area_dt = 1.0 / torch.clamp(area_c * dt, min=1.0)

        # Return-flow leaching of irrigation-applied soil alkalinity back to river channels (tau = 30 d)
        dalk_ret = torch.clamp(stor_alk_soil, min=0.0) * f_alk_ret * is_land_f
        as_new, as_cmp = _kahan_add(stor_alk_soil, -dalk_ret, comp_alk_soil)
        z_as = as_new <= 0.0
        as_out = torch.clamp(as_new, min=0.0) * is_land_f
        acmp_out = torch.where(z_as, torch.zeros_like(as_cmp), as_cmp) * is_land_f
        dalk_ret_act = torch.clamp(stor_alk_soil - as_out, min=0.0) * is_land_f
        alk_ret_flux = dalk_ret_act * inv_area_dt
        alk_src_tot = (alk_src + alk_ret_flux) if alk_src is not None else alk_ret_flux

        # Temperature-dependent in-stream denitrification (Q10 = 2.0) and CO2 evasion (Q10 = 1.5)
        if t_sfc is not None:
            tc_r = torch.clamp(t_sfc - 273.15, min=0.0, max=40.0)
            f_denit_riv = -torch.expm1(-torch.clamp(RIVER_DENIT_K20_S * torch.exp(0.0693 * (tc_r - 20.0)) * dt, min=0.0, max=10.0))
            f_evas_riv = -torch.expm1(-torch.clamp(RIVER_CO2_EVAS_K20_S * torch.exp(0.0405 * (tc_r - 20.0)) * dt, min=0.0, max=10.0))
        else:
            f_denit_riv = torch.full((nc,), f_denit_const, device=dev, dtype=dtype)
            f_evas_riv = torch.full((nc,), f_evas_const, device=dev, dtype=dtype)

        z_zero = torch.zeros_like(area_c) if (n_leach is None or c_export is None) else None
        src_n = n_leach if n_leach is not None else z_zero
        src_c = c_export if c_export is not None else z_zero
        assert src_n is not None and src_c is not None
        src_3 = torch.stack([src_n, src_c, alk_src_tot], dim=0)
        floss_3 = torch.stack([f_denit_riv, f_evas_riv, torch.zeros_like(f_denit_riv)], dim=0)
        stor_3 = torch.stack([stor_n, stor_c, stor_alk], dim=0)
        comp_3 = torch.stack([comp_n, comp_c, comp_alk], dim=0)

        in_loc_3 = torch.clamp(src_3, min=0.0) * (area_c * dt * is_land_f).unsqueeze(0)
        s_mid_3, c_mid_3 = _kahan_add(stor_3, in_loc_3, comp_3)
        if n_leach is None or c_export is None:
            has_src_3 = torch.tensor(
                [n_leach is not None, c_export is not None, True],
                device=dev,
                dtype=torch.bool,
            ).unsqueeze(1)
            s_mid_3 = torch.where(has_src_3, s_mid_3, stor_3)
            c_mid_3 = torch.where(has_src_3, c_mid_3, comp_3)

        s_pos_3 = torch.clamp(s_mid_3, min=0.0) * is_land_f.unsqueeze(0)
        loss_3 = s_pos_3 * floss_3
        s_avail_3 = torch.clamp(s_pos_3 - loss_3, min=0.0)
        out_m_3 = s_avail_3 * (f_out * is_land_f * can_flush).unsqueeze(0)
        in_up_3 = torch.zeros_like(out_m_3)
        in_up_3.scatter_add_(1, ds_idx_3, out_m_3)
        net_d_3 = (in_up_3 * is_land_f.unsqueeze(0)) - out_m_3 - loss_3
        s_new_3, c_new_3 = _kahan_add(s_mid_3, net_d_3, c_mid_3)
        s_new_3 = torch.clamp(s_new_3, min=0.0) * is_land_f.unsqueeze(0)
        c_new_3 = c_new_3 * is_land_f.unsqueeze(0)
        mouth_3 = (in_up_3 * is_ocn_f.unsqueeze(0)) * inv_area_dt.unsqueeze(0)
        outgas_c = (loss_3[1] * is_land_f) * inv_area_dt
        mouth_fe = torch.clamp(mouth_w_flux, min=0.0) * RIVER_FE_ESTUARINE_MOL_KG * is_ocn_f

        s_n_out, s_c_out, s_a_out = s_new_3.unbind(dim=0)
        c_n_out, c_c_out, c_a_out = c_new_3.unbind(dim=0)
        m_n_out, m_c_out, m_a_out = mouth_3.unbind(dim=0)
        return [
            s_n_out, c_n_out,
            s_c_out, c_c_out,
            s_a_out, c_a_out,
            as_out, acmp_out,
            m_n_out, m_c_out, m_a_out, mouth_fe, outgas_c,
        ]

    if can_use_cuda_graph(dev):
        live_in: list[torch.Tensor] = [
            river.storage_n_kg, river.storage_n_comp,
            river.storage_c_kg, river.storage_c_comp,
            river.storage_alk_mol, river.storage_alk_comp,
            river.storage_alk_soil_mol, river.storage_alk_soil_comp,
            river.mouth_flux_kgm2s, area_cell,
        ]
        if n_leach_kgn_m2s is not None:
            live_in.append(n_leach_kgn_m2s)
        if c_export_kgc_m2s is not None:
            live_in.append(c_export_kgc_m2s)
        if alk_src_mol_m2s is not None:
            live_in.append(alk_src_mol_m2s)
        if t_sfc_k is not None:
            live_in.append(t_sfc_k)
        if has_lake:
            assert v_cap_lk is not None and q_spill_lk is not None
            live_in.extend([v_cap_lk, q_spill_lk])
            if has_q_inflow_lk:
                assert q_inflow_lk is not None
                live_in.append(q_inflow_lk)

        g_key = (
            "river_solute_routing",
            get_obj_cuda_graph_uid(river),
            nc,
            round(float(dt), 6),
            n_leach_kgn_m2s is not None,
            c_export_kgc_m2s is not None,
            alk_src_mol_m2s is not None,
            t_sfc_k is not None,
            has_lake,
            has_q_inflow_lk,
        )

        def _cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            p = 10
            nl_i = inp[p] if n_leach_kgn_m2s is not None else None
            if n_leach_kgn_m2s is not None: p += 1
            ce_i = inp[p] if c_export_kgc_m2s is not None else None
            if c_export_kgc_m2s is not None: p += 1
            al_i = inp[p] if alk_src_mol_m2s is not None else None
            if alk_src_mol_m2s is not None: p += 1
            ts_i = inp[p] if t_sfc_k is not None else None
            if t_sfc_k is not None: p += 1
            vc_i = qs_i = qi_i = None
            if has_lake:
                vc_i = inp[p]; qs_i = inp[p + 1]; p += 2
                if has_q_inflow_lk:
                    qi_i = inp[p]; p += 1
            return _solute_core(
                inp[0], inp[1], inp[2], inp[3], inp[4], inp[5], inp[6], inp[7], inp[8], inp[9],
                nl_i, ce_i, al_i, ts_i, vc_i, qs_i, qi_i,
            )

        res = run_cuda_graph_cached(
            g_key, live_in, _cg_body, warmup_calls=0, clone_outputs=False, pool_tag="river_solute_routing",
        )
    else:
        res = _solute_core(
            river.storage_n_kg, river.storage_n_comp,
            river.storage_c_kg, river.storage_c_comp,
            river.storage_alk_mol, river.storage_alk_comp,
            river.storage_alk_soil_mol, river.storage_alk_soil_comp,
            river.mouth_flux_kgm2s, area_cell,
            n_leach_kgn_m2s, c_export_kgc_m2s, alk_src_mol_m2s, t_sfc_k,
            v_cap_lk, q_spill_lk, q_inflow_lk,
        )

    (
        river.storage_n_kg, river.storage_n_comp,
        river.storage_c_kg, river.storage_c_comp,
        river.storage_alk_mol, river.storage_alk_comp,
        river.storage_alk_soil_mol, river.storage_alk_soil_comp,
        mouth_n, mouth_c, mouth_alk, mouth_fe, outgas_c,
    ) = res
    river.mouth_n_kgn_m2s = mouth_n
    river.mouth_c_kgc_m2s = mouth_c
    river.mouth_alk_mol_m2s = mouth_alk
    river.mouth_fe_mol_m2s = mouth_fe
    river.outgas_c_kgc_m2s = outgas_c
    return mouth_n, mouth_c, mouth_alk, mouth_fe


# Irrigation withdrawal constants (Ozdogan et al., 2010; Thiery et al., 2017)
IRRIG_TARGET_SAT_FRAC: float = 0.72    # Target top-soil saturation fraction on irrigated cropland [-]
IRRIG_MAX_RATE_MM_DAY: float = 12.0    # Maximum irrigation application rate [mm d^-1]
IRRIG_MAX_RIVER_FRAC: float = 0.50     # Max fraction of local river channel storage withdrawable per step [-]
IRRIG_MIN_SOIL_TEMP_K: float = 278.15  # Minimum growing-season top-soil temperature for irrigation (+5 C) [K]


def apply_irrigation_withdrawal(
    river: RiverRoutingState,
    w_liq_soil: torch.Tensor,
    t_soil_top: torch.Tensor,
    w_root: torch.Tensor,
    s_root_cap: torch.Tensor,
    f_irrig_sub: torch.Tensor,
    surf_type_sub: torch.Tensor,
    area_cell: torch.Tensor,
    nc: int,
    n_sub: int,
    dt: float,
    w_ice_soil: torch.Tensor | None = None,
    t_soil: torch.Tensor | None = None,
    t_irrig_k: torch.Tensor | None = None,
    land_carbon: object | None = None,
    record: dict[str, torch.Tensor] | None = None,
    w_aquifer_sub: torch.Tensor | None = None,
    w_aquifer_comp_sub: torch.Tensor | None = None,
    soil_sand: torch.Tensor | None = None,
    soil_clay: torch.Tensor | None = None,
) -> torch.Tensor:
    """Withdraw irrigation water from local river channel storage (with aquifer pumping fallback).

    Strictly conserves total liquid water mass via Kahan-compensated subtraction of actual
    infiltrated mass from `river.storage_kg` (and `w_aquifer_sub` when river storage cannot meet
    demand, preserving a 15 mm dead-storage floor), volumetric addition to top-2 soil layers
    (`dz = 0.05, 0.15 m`, accounting for pore space occupied by frozen soil ice) and `w_root`,
    and conservative thermal enthalpy mixing into `t_soil[0:2]` when `t_soil` is provided.
    Returns cell-mean applied irrigation flux `[N_cells]` `[kg m^-2 s^-1]`. `record`, if given, receives the cell-mean
    water added to soil layers 0 and 1 as `irrig_0` and `irrig_1` [kg m^-2].
    """
    from aoba.surface import CS_DRY_SOIL, RHO_WATER, SOIL_LAYER_DEPTHS, SOIL_POROSITY, SURF_LAND

    dtype = w_liq_soil.dtype
    is_land = (surf_type_sub == SURF_LAND).to(dtype)
    fi = torch.clamp(f_irrig_sub, 0.0, 1.0) * is_land
    grow_mask = (t_soil_top > IRRIG_MIN_SOIL_TEMP_K).to(dtype)

    # Pore space available for liquid water after subtracting solid soil ice volume fraction
    dz0 = float(SOIL_LAYER_DEPTHS[0])
    dz1 = float(SOIL_LAYER_DEPTHS[1])
    if soil_sand is not None and soil_clay is not None:
        from aoba.soil_texture import pedotransfer_mineral_properties

        por_2l, _, _, _, cs_dry_2l, _ = pedotransfer_mineral_properties(soil_sand[:2], soil_clay[:2])
        por_cap0: float | torch.Tensor = por_2l[0]
        por_cap1: float | torch.Tensor = por_2l[1]
        cs_dry0: float | torch.Tensor = cs_dry_2l[0]
        cs_dry1: float | torch.Tensor = cs_dry_2l[1]
    else:
        por_cap0 = float(SOIL_POROSITY)
        por_cap1 = float(SOIL_POROSITY)
        cs_dry0 = float(CS_DRY_SOIL)
        cs_dry1 = float(CS_DRY_SOIL)
    por0 = torch.clamp(por_cap0 - (w_ice_soil[0] if w_ice_soil is not None else 0.0), min=0.0)
    por1 = torch.clamp(por_cap1 - (w_ice_soil[1] if w_ice_soil is not None else 0.0), min=0.0)
    w_tgt0 = IRRIG_TARGET_SAT_FRAC * por0
    w_tgt1 = IRRIG_TARGET_SAT_FRAC * por1
    def0_kgm2 = torch.clamp(w_tgt0 - w_liq_soil[0], min=0.0) * float(RHO_WATER) * dz0
    def1_kgm2 = torch.clamp(w_tgt1 - w_liq_soil[1], min=0.0) * float(RHO_WATER) * dz1
    max_step_kgm2 = IRRIG_MAX_RATE_MM_DAY * (float(dt) / 86400.0)
    dem_sub_kgm2 = torch.clamp(def0_kgm2 + def1_kgm2, min=0.0, max=max_step_kgm2) * fi * grow_mask

    # Aggregate tile demand to host cells [kg] and cap by available river channel storage
    a_tile = (area_cell / float(max(n_sub, 1))).unsqueeze(1).expand(nc, n_sub).reshape(-1)
    dem_cell_kg = (dem_sub_kgm2 * a_tile).reshape(nc, n_sub).sum(dim=1)
    avail_cell_kg = torch.clamp(river.storage_kg, min=0.0) * IRRIG_MAX_RIVER_FRAC * river.is_land_river.to(dtype)
    scale_cell = torch.where(
        dem_cell_kg > 1.0e-6,
        torch.clamp(avail_cell_kg / torch.clamp(dem_cell_kg, min=1.0e-6), 0.0, 1.0),
        torch.zeros_like(dem_cell_kg),
    )

    applied_river_sub_kgm2 = dem_sub_kgm2 * scale_cell.unsqueeze(1).expand(nc, n_sub).reshape(-1)

    # Apply water into soil layers 0 and 1 (respecting remaining pore capacity) and update w_root
    cap0_kgm2 = torch.clamp(por0 - w_liq_soil[0], min=0.0) * float(RHO_WATER) * dz0
    cap1_kgm2 = torch.clamp(por1 - w_liq_soil[1], min=0.0) * float(RHO_WATER) * dz1

    if w_aquifer_sub is not None:
        unmet_sub_kgm2 = torch.clamp(dem_sub_kgm2 - applied_river_sub_kgm2, min=0.0)
        avail_gw_sub_kgm2 = 0.06 * torch.clamp(w_aquifer_sub - 15.0, min=0.0) * is_land
        rem_pore_sub_kgm2 = torch.clamp((cap0_kgm2 + cap1_kgm2) - applied_river_sub_kgm2, min=0.0)
        gw_pump_sub_kgm2 = torch.minimum(torch.minimum(unmet_sub_kgm2, avail_gw_sub_kgm2), rem_pore_sub_kgm2)
        applied_sub_kgm2 = applied_river_sub_kgm2 + gw_pump_sub_kgm2
    else:
        applied_sub_kgm2 = applied_river_sub_kgm2

    add0_kgm2 = torch.minimum(applied_sub_kgm2, cap0_kgm2)
    rem_kgm2 = torch.clamp(applied_sub_kgm2 - add0_kgm2, min=0.0)
    add1_kgm2 = torch.minimum(rem_kgm2, cap1_kgm2)
    actual_sub_kgm2 = add0_kgm2 + add1_kgm2
    river_used_sub_kgm2 = torch.minimum(actual_sub_kgm2, applied_river_sub_kgm2)
    withdrawn_cell_kg = (river_used_sub_kgm2 * a_tile).reshape(nc, n_sub).sum(dim=1)
    if w_aquifer_sub is not None:
        gw_used_sub_kgm2 = torch.clamp(actual_sub_kgm2 - river_used_sub_kgm2, min=0.0)
        if w_aquifer_comp_sub is not None:
            aq_new, aq_cmp = _kahan_add(w_aquifer_sub, -gw_used_sub_kgm2, w_aquifer_comp_sub)
            w_aquifer_sub.copy_(torch.clamp(aq_new, min=0.0))
            w_aquifer_comp_sub.copy_(torch.where(aq_new <= 0.0, torch.zeros_like(aq_cmp), aq_cmp))
        else:
            w_aquifer_sub.copy_(torch.clamp(w_aquifer_sub - gw_used_sub_kgm2, min=0.0))
    if record is not None:
        record.update(
            irrig_0=add0_kgm2.reshape(nc, n_sub).mean(dim=1), irrig_1=add1_kgm2.reshape(nc, n_sub).mean(dim=1)
        )

    # Exact Kahan-compensated deduction of actually applied irrigation mass + proportional solutes from river storage
    stor_pre_w = torch.clamp(river.storage_kg, min=1.0)
    frac_sol_w = torch.clamp(withdrawn_cell_kg / stor_pre_w, 0.0, 1.0) * river.is_land_river.to(dtype)
    river.storage_kg, river.storage_comp = _kahan_add(river.storage_kg, -withdrawn_cell_kg, river.storage_comp)
    zero_r = river.storage_kg <= 0.0
    river.storage_kg = torch.clamp(river.storage_kg, min=0.0) * river.is_land_river.to(dtype)
    river.storage_comp = torch.where(zero_r, torch.zeros_like(river.storage_comp), river.storage_comp) * river.is_land_river.to(dtype)

    dn_irr_cell: torch.Tensor | None = None
    dc_irr_cell: torch.Tensor | None = None
    dalk_irr_cell: torch.Tensor | None = None
    if river.storage_n_kg is not None and river.storage_n_comp is not None:
        dn_irr = torch.clamp(river.storage_n_kg, min=0.0) * frac_sol_w
        rn_pre = river.storage_n_kg
        rn_new, rn_cmp = _kahan_add(rn_pre, -dn_irr, river.storage_n_comp)
        z_rn = rn_new <= 0.0
        river.storage_n_kg = torch.clamp(rn_new, min=0.0) * river.is_land_river.to(dtype)
        river.storage_n_comp = torch.where(z_rn, torch.zeros_like(rn_cmp), rn_cmp) * river.is_land_river.to(dtype)
        dn_irr_cell = torch.clamp(rn_pre - river.storage_n_kg, min=0.0) * river.is_land_river.to(dtype)
    if river.storage_c_kg is not None and river.storage_c_comp is not None:
        dc_irr = torch.clamp(river.storage_c_kg, min=0.0) * frac_sol_w
        rc_pre = river.storage_c_kg
        rc_new, rc_cmp = _kahan_add(rc_pre, -dc_irr, river.storage_c_comp)
        z_rc = rc_new <= 0.0
        river.storage_c_kg = torch.clamp(rc_new, min=0.0) * river.is_land_river.to(dtype)
        river.storage_c_comp = torch.where(z_rc, torch.zeros_like(rc_cmp), rc_cmp) * river.is_land_river.to(dtype)
        dc_irr_cell = torch.clamp(rc_pre - river.storage_c_kg, min=0.0) * river.is_land_river.to(dtype)
    if river.storage_alk_mol is not None and river.storage_alk_comp is not None:
        dalk_irr = torch.clamp(river.storage_alk_mol, min=0.0) * frac_sol_w
        ra_pre = river.storage_alk_mol
        ra_new, ra_cmp = _kahan_add(ra_pre, -dalk_irr, river.storage_alk_comp)
        z_ra = ra_new <= 0.0
        river.storage_alk_mol = torch.clamp(ra_new, min=0.0) * river.is_land_river.to(dtype)
        river.storage_alk_comp = torch.where(z_ra, torch.zeros_like(ra_cmp), ra_cmp) * river.is_land_river.to(dtype)
        dalk_irr_cell = torch.clamp(ra_pre - river.storage_alk_mol, min=0.0) * river.is_land_river.to(dtype)

    if dalk_irr_cell is not None:
        if river.storage_alk_soil_mol is None:
            river.storage_alk_soil_mol = torch.zeros_like(river.storage_kg)
        if river.storage_alk_soil_comp is None:
            river.storage_alk_soil_comp = torch.zeros_like(river.storage_kg)
        as_n, as_c = _kahan_add(river.storage_alk_soil_mol, dalk_irr_cell, river.storage_alk_soil_comp)
        river.storage_alk_soil_mol = torch.clamp(as_n, min=0.0) * river.is_land_river.to(dtype)
        river.storage_alk_soil_comp = as_c * river.is_land_river.to(dtype)

    def _deposit_solute_to_land(field: str, comp_field: str, amount_cell: torch.Tensor | None) -> None:
        if amount_cell is None or land_carbon is None:
            return
        tgt = getattr(land_carbon, field, None)
        cmp_t = getattr(land_carbon, comp_field, None)
        if not isinstance(tgt, torch.Tensor):
            return
        if int(tgt.shape[0]) == nc * n_sub:
            conc = torch.where(
                withdrawn_cell_kg > 1.0e-6,
                amount_cell / torch.clamp(withdrawn_cell_kg, min=1.0e-6),
                torch.zeros_like(amount_cell),
            )
            add_v = conc.unsqueeze(1).expand(nc, n_sub).reshape(-1) * actual_sub_kgm2 * is_land
        elif int(tgt.shape[0]) == nc:
            add_v = amount_cell / torch.clamp(area_cell, min=1.0)
        else:
            return
        if isinstance(cmp_t, torch.Tensor):
            v_new, v_cmp = _kahan_add(tgt, add_v, cmp_t)
            setattr(land_carbon, field, v_new)
            setattr(land_carbon, comp_field, v_cmp)
        else:
            setattr(land_carbon, field, tgt + add_v)

    _deposit_solute_to_land("n_min", "n_min_comp", dn_irr_cell)
    _deposit_solute_to_land("c_lit_fast", "c_lit_fast_comp", dc_irr_cell)

    # Mix irrigation water enthalpy conservatively with top-2 soil layers before updating liquid moisture
    if t_soil is not None:
        cp_liq = 4186.0
        cp_ice = 2108.0
        rho_ice = 917.0
        t_irr = torch.clamp(t_irrig_k if t_irrig_k is not None else t_soil_top, min=float(C.T_FREEZE), max=303.15)
        for k_s, dz_s, add_s, cs_s in ((0, dz0, add0_kgm2, cs_dry0), (1, dz1, add1_kgm2, cs_dry1)):
            wi_k = w_ice_soil[k_s] if w_ice_soil is not None else 0.0
            c_old_k = (cs_s + cp_liq * float(RHO_WATER) * torch.clamp(w_liq_soil[k_s], min=0.0) + cp_ice * rho_ice * torch.clamp(wi_k, min=0.0)) * dz_s
            c_add_k = cp_liq * add_s
            t_soil[k_s] = (c_old_k * t_soil[k_s] + c_add_k * t_irr) / torch.clamp(c_old_k + c_add_k, min=1.0)

    w_liq_soil[0] = w_liq_soil[0] + add0_kgm2 / (float(RHO_WATER) * dz0)
    w_liq_soil[1] = w_liq_soil[1] + add1_kgm2 / (float(RHO_WATER) * dz1)
    w_root.copy_(torch.minimum(w_root + actual_sub_kgm2, torch.clamp(s_root_cap, min=20.0)))

    return withdrawn_cell_kg / torch.clamp(area_cell * float(dt), min=1.0)
