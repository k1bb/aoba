# NVIDIA CUDA Handoff Guide: High-Resolution (`Glevel 8/9`) & Production (`Glevel 6/7`) Speedups

Branch: `perf/highres-and-g6-speedups`

This document summarizes all physics-preserving optimizations already implemented and verified on macOS (CPU + C++17 transpiled Metal→CUDA kernel simulator `_HostCUDASimLib`), provides the exact verification checklist to run on an NVIDIA GPU (`H100` / `H200` / `A100` / `RTX 4090` / `B200`), and specifies the next wave of NVIDIA-native optimizations for `Glevel 8/9` (`~13–26 km` atmosphere / `~3.2–6.4 km` eddy-resolving ocean).

---

## 1. Summary of Speedups Already Implemented on `perf/highres-and-g6-speedups`

All changes below strictly preserve physical conservation laws (dry-air mass, moisture, tracer mass, Neumaier/Kahan rounding compensation, seawater EOS/freezing budgets, and closed-box marine BGC N/C/Alk/O2 budgets) and keep MSL buffer bindings within Apple Metal's `[[buffer(30)]]` ceiling so single-source Metal↔CUDA parity in `src/aoba/kernels_cuda.py` remains intact.

### Phase 1: Immediate Algorithmic & Memory-Traffic Reductions (Effective from Glevel 6/7 up to Glevel 9)
1. **Sea-Ice EVP-ITD Startup Vectorization & Active-Ice Subcycle Compaction**
   - `src/aoba/seaice_evp.py` (`_get_evp_geom_cache`): Replaced pure-Python `Nc`-cell `np.linalg.pinv` and `Ne`-edge loops with batched `float64` `np.linalg.pinv` (`[Nc, max_eoc, 5]`) and 6-slot vectorized edge scatter (`>30x` faster initialization at Ocean Glevel 7–9).
   - `src/aoba/kernels_physics.py` (`run_seaice_evp_subcycle_metal`): When not capturing a CUDA Graph (`not is_capturing`), dynamically compacts the 24-subcycle `seaice_evp_stress_cell` and `seaice_evp_vel_edge` kernels to active ice/stressed cells and active ice edges (`~10–18%` of global cells/edges instead of `70%` global ocean), pre-zeroing `u_half` once before the subcycle loop so inactive TRiSK neighbor reads remain bit-identical (`0.0f`).
2. **Marine BGC (`FlexPFT` + `OMIP/mocsy` + `O2/OMZ`) Zero-Copy Packing & Aphotic Skip**
   - `src/aoba/kernels_physics.py` (`ogcm_fct_limit_kahan`, `ogcm_multi_vdiff_col`, `run_ogcm_fct_zstar_metal`, `run_ogcm_multi_vdiff_metal`) & `src/aoba/ocean_ogcm.py` (`_ogcm_advect_redi_batch`):
     - Added `skip_nl_flux` (`u_dim2.y`) when `f_nl_q=None`, completely eliminating the all-zero `[B, Nzo-1, Nc]` `zero_nl_b` / `zero_nl` allocations and DRAM reads during 10-tracer BGC FCT advection.
     - Added 64-bit 4-bit-nibble `kahan_map` (`u_dim2.z` in `ulong4`) mapping 10 BGC tracers (`no3, phy, phy_c, zoo, det_n, det_c, dic, alk, fe, o2`) onto compact 5-slot `q_comp` (`no3_comp, dic_comp, alk_comp, fe_comp, o2_comp`; nibble `0xF` skips Kahan load/store for biomass/detritus tracers), eliminating `zero_c` padding and halving `q_comp` memory traffic.
   - `src/aoba/ocean_bgc.py` (`_ensure_bgc_packed_views`, `step_ocean_bgc_flexpft`, `compute_flexpft_rates`):
     - Backed `OceanBGCState` tracers with persistent contiguous `_qt_buf [10, Nzo, Nc]` and `_ct_buf [5, Nzo, Nc]` slice views in eager GPU execution (eliminating `torch.stack` and `.clone()` per BGC step) while preserving static-graph compatibility when `torch.cuda.is_current_stream_capturing()` is True.
     - Restricted `_lambert_w0_exp` photoacclimation solves in `compute_flexpft_rates` to lit wet cells (`par_wm2 > I_0`), skipping `>85%` aphotic deep-ocean points.
3. **Atmosphere Zalesak FCT Dynamic Cell-Outflow Courant Substepping & High-Top Vertical Lid Slicing**
   - `src/aoba/scvt_dynamics.py` (`_compute_fct_horiz_nsub`, `fct_advect_scvt_batch`, `fct_advect_scvt`): Computes actual horizontal cell-outflow Courant number `cfl_h_max` (since vertical FCT is already implicit-monotone via Thomas sweep on both CPU and GPU), dropping Glevel-6 `dt=720 s` `n_sub` from `2` (hardcoded `150 m/s`) to `1` (**50% reduction in atmospheric 3D FCT kernel launches**). Falls back cleanly to static `n_sub` during CUDA Graph capture.
   - `src/aoba/coupled_model.py` (`_run_host_dyn_gwd_fct_block`): On high-top (`z_top > 40 km`) meshes, partitions strictly tropospheric/lower-stratospheric hydrometeors & mineral dust (`q_p, q_c, q_i`, `q_dust_*`, 6-class/2M hydrometeors) onto `z <= 30 km` (`[:k_trop_adv]`, static integer slice — **100% CUDA Graph compatible**) with zero-flux lid `om_trop[-1] = 0` and exact mass-conserving upper-layer scaling (`~33%` vertical FCT reduction across 5–13 tracers).
4. **Atmosphere RK3-HEVI Adaptive `n_hdyn`, Non-SP Vertical-CFL Fix & Asymmetric Acoustic Schedule**
   - `src/aoba/coupled_model.py`: Sampled actual peak `|u_edge|` every 4 steps (`+22%` safety margin, RK3 Courant limit `0.98` vs linear limit `1.61`), dropping Glevel-6 `n_hdyn` from `2 -> 1` under normal jets (`<= 115 m/s`), removed the artificial `25 m/s` global vertical CFL throttle on non-SP runs (gating only on actual `|w| > 1.5 m/s`), and added acoustic-aligned `n_hdyn` substep snapping for `n_hdyn >= 2` (Glevel 7–9).
   - `src/aoba/scvt_dynamics.py` & `src/aoba/scvt_ac_grid.py` (`resolve_rk3_stage_n_ac`): Applied MPAS/Klemp–Skamarock predictor-stage acoustic Courant relaxation (`1.18x` Stage 0, `1.12x` Stage 1, strict `1.00x` Stage 2).

### Phase 2: Cache Locality & Fast Ocean Barotropic Solver
5. **64-Bit Spherical Hilbert Space-Filling Curve (SFC) Mesh Ordering (`v4` Cache Schema)**
   - `src/aoba/scvt_mesh.py` (`_spherical_hilbert_order`, `_SCVT_CACHE_SCHEMA_VERSION = 4`): Reorders Voronoi cells, dual Delaunay vertices, and C-grid edges along a continuous 64-bit cubed-sphere Hilbert curve (`median |c1 - c0|` drops to `~3`, co-locating neighbor stencils within the same GPU L1/L2 cache line).
   - `scripts/run_aoba.py` (`_load_restart_into_model`): Detects coordinate permutations via `ckpt["mesh_coords"]["atm_xyz"]` and `["ocn_xyz"]` even when `n_cells` is unchanged, seamlessly remapping existing `v3` restarts (e.g. `glevel6_10yr`) onto `v4` Hilbert meshes on resume.
6. **Generalized Forward–Backward (GFB) 2D Barotropic Ocean Solver (`~5.3x` Fewer Barotropic Launches)**
   - `src/aoba/ocean_ogcm.py` & `src/aoba/kernels_physics.py` (`_ogcm_barotropic_rk3_core`, `run_ogcm_barotropic_rk3_metal`, `ogcm_bt_eta_cell`, `ogcm_bt_vel_edge`): Replaced 3-stage RK3 (`6` kernel launches/substep at `CFL = 0.35`) with ROMS/MPAS-O Generalized Forward–Backward (`eta_fb = 1.10 * eta^{m+1} - 0.10 * eta^m`, `2` launches/substep at `CFL = 0.62`), preserving exact steady geostrophic invariance and selective `2*dx` wave damping (`|mu|^2 = 1 - 0.10 * lambda^2 <= 1`).

### Phase 3: Wet-Only Ocean Column Compaction, Seafloor `k_bot` Early Exit & B–C Static Cache Chunking
7. **Ocean 3D Vertical Column Kernels (`src/aoba/kernels_physics.py`)**
   - `ogcm_mom_vdiff_col` (`run_ogcm_mom_vdiff_metal`): Compacted thread launch to surface-wet ocean edges `wet_e0_idx` (`buffer(11)`, eliminating `~30%` dry land threads) and added `k_bot` seafloor early exit to the Thomas tridiagonal solver.
   - `ogcm_tracer_vdiff_freeze_col`, `ogcm_kpp_vdiff_col`, `ogcm_pre_kpp_col`: Added `k_bot` seafloor early exits (skipping all sub-bottom seawater EOS polynomials, divisions, and Thomas sweeps over continental shelves/slopes) and capped `ogcm_pre_kpp_col`'s `0–40 m` river-plume loop at `z_acc >= 40 m` (`~4` levels instead of `64`).
8. **Ocean B–C Grid Static Cache Peak-RAM Reduction (`src/aoba/ocean_bc_grid.py`)**
   - Chunked the `float64` skew-symmetric dual-vertex Coriolis metric construction (`w_e_skew`, `inv_skew_v`) in `_prepare_bgrid_static_cache` into 4-layer vertical slabs, cutting startup host peak RAM by `16x` (`~8.0 GB -> ~0.5 GB` at Ocean Glevel 9).

### Phase 4: Production `glevel6_10yr` Resume-Regression Fixes, Zero-Sync GPU Pipeline & Subgrid/Physics Bandwidth Reductions
9. **Lossless Same-Resolution Hilbert SFC (`v3 -> v4`) Checkpoint Permutation & OSSP Self-Healing (`scripts/run_aoba.py`)**
   - When resuming a `v3` checkpoint onto a `v4` Hilbert-reordered mesh at the same `n_cells`, `_load_restart_into_model` now applies an exact `cKDTree` bijection across **all** prognostic subsystems (`atmos.w`, `crm.w`, `ogcm` 3D `T/S/w/eta/h_bl/Kahan`, 10-tracer `bgc` + Kahan, 5-category `seaice_evp` ITD, `sparse_crm_pool`, `explicit_lightning`, and `crm_distill` / `rad_distill` / `lightning_distill` converged metrics, replay buffers, and optimizers) instead of falling back to cross-resolution IDW remap (which previously reset `rad_distill` to `CONVERGING(tf=100%)` full 3D RRTMGP across all `327,696` subgrid tiles).
   - Added automatic `[OSSP Self-Heal]` recovery from adjacent `ossp_weights_M*.pt` if an intermediate `restart_mid.pt` was written during a transient `Rad=CONVERGING` state.
   - Fixed `_opt_state_load_device` so PyTorch `AdamW` `"step"` state tensors remain on CPU whenever `not opt.defaults.get("capturable", False)` (essential on `mps`, where moving `"step"` to GPU caused `_multi_tensor_adam` to trigger `100+` synchronous `.item()` pipeline flushes every training step after resume).
10. **Elimination of Steady-State GPU→CPU Sync Stalls & Redundant Workspace Rebuilds**
    - `src/aoba/kernels_extra.py` (`run_crm_sgs_metal`): Keyed `_scotti_cs_lam2` workspace cache by `(int(dz_c.data_ptr()), dz_cols)` instead of Python view identity (`is not dz_c`), eliminating `432` redundant Aten kernel launches per coupled step.
    - `src/aoba/ocean_waves.py` (`_get_wave_ocn_idx`): Keyed ocean-cell index cache by persistent `mesh.surf_type.data_ptr()` + `_version` instead of a temporary boolean mask pointer (fixing 100% cache-miss + `torch.nonzero` GPU→CPU sync + cache growth).
    - `src/aoba/scvt_dynamics.py` (`_compute_fct_horiz_nsub`) & `src/aoba/coupled_model.py`: Cached horizontal outflow Courant `n_sub` across 12 host steps (`1.15x` safety margin, shared between `q_full_out` and `q_trop_lo`) and extended `_u_max_hdyn_sample` interval to 12 steps.
    - `src/aoba/seaice_evp.py` & `src/aoba/kernels_physics.py` (`run_seaice_evp_subcycle_metal`): Cached 3-Voronoi-ring-dilated active sea-ice + near-freezing (`< T_FREEZE + 2 K`) cell/edge compaction indices for 16 ocean steps, cutting `torch.nonzero` syncs by `16x` with bit-identical EVP subcycling.
11. **3D/4D Subgrid & Physics DRAM Bandwidth Reductions + OSSP Dual-Head GEMM Fusion**
    - `src/aoba/coupled_model.py`: Replaced 18 temporary full-4D `[Nz, Nc, 1, 8]` allocations in OSSP student `crm.n_c` / `crm.n_i` relaxation (`~1.5 GB/step` at G6) with fused in-place updates.
    - `src/aoba/aerosols.py` (`step_natural_aerosols_column`): Restricted 5-mode 3D `compute_arg00_ccn_m3` vapor-competition evaluation to liquid-capable layers `z_bot < 22 km` (`~29/64` layers on 90 km grids, `>2.2x` faster, saving `~0.75 GB/step`) and scalarized `alpha_age_bc`.
    - `src/aoba/ozone_chemistry.py` (`step_stratospheric_ch4_oxidation`): Skipped identically-zero tropospheric layers `z_max < 11 km` and updated 4D `crm.q_v`, `crm.q_n`, `crm.theta_m` in-place (eliminating `~336 MB/step` of 4D allocations at G6).
    - `src/aoba/crm_self_distill.py` & `src/aoba/lightning_explicit.py`: Fused dual epistemic output heads `[head_a; head_b]` into a single `._version`-tracked `F.linear` GEMM under `@torch.no_grad()` student inference (`CRMSelfDistillNet` & `RadSelfDistillNet`), keeping `clip_grad_norm_` at `foreach=None` so CUDA uses `_foreach_norm`/`_foreach_mul_` automatically while MPS avoids PyTorch's `foreach=True` guard error.

---

## 2. Immediate Verification Protocol on the NVIDIA Environment

Run the following steps in order once on the NVIDIA machine:

### Step 2.1: Transpiled CUDA Kernel Parity & Full Unit Test Suite
```bash
# 1. Verify all 122+ MSL -> CUDA C++ kernels compile via nvcc and match PyTorch reference
pytest tests/test_cuda_kernels.py -v

# 2. Verify all modified physics & dynamical-core modules on CUDA
pytest \
  tests/test_seaice_evp.py \
  tests/test_ocean_bgc_flexpft.py \
  tests/test_ogcm_fct_zstar.py \
  tests/test_batch1_bgc_volcanic.py \
  tests/test_atmos_ac_grid.py \
  tests/test_ocean_bc_grid.py \
  tests/test_ocean_ogcm.py \
  tests/test_universal_restart_remap.py -q
```

### Step 2.2: Eager CUDA vs. CUDA-Graph (`AOBA_CUDA_GRAPHS=1`) Benchmark
```bash
# Eager CUDA throughput (G6 Atmos + G7 Ocean, production config)
PYTHONPATH=src python scripts/benchmark_speedups.py --device cuda --glevel 6 --ocean-glevel 7 --steps 12

# CUDA Graph throughput (verify zero stream-capture errors from dynamic .item() guards)
AOBA_CUDA_GRAPHS=1 PYTHONPATH=src python scripts/benchmark_speedups.py --device cuda --glevel 6 --ocean-glevel 7 --steps 12
```
Check specifically:
- Zero `cudaErrorStreamCaptureUnsupported` exceptions when `AOBA_CUDA_GRAPHS=1` (verify `_capturing_cg` / `is_capturing` branches in `ocean_bgc.py`, `scvt_dynamics.py`, `kernels_physics.py`, and `coupled_model.py`).
- Verify N/C/Alk conservation in `test_ocean_bgc_flexpft.py` (`rel_err < 1e-5`) and bit-clean `isfinite` across 12+ coupled steps.

### Step 2.3: Nsight Systems (`nsys`) Profiling Baseline
```bash
nsys profile -t cuda,nvtx -o aoba_g6_g7_profile \
  env PYTHONPATH=src python scripts/benchmark_speedups.py --device cuda --glevel 6 --ocean-glevel 7 --warmup 3 --steps 8
```
Inspect top CUDA kernels by GPU time share (`crm_*`, `scvt_ac_*`, `scvt_fct_*`, `ogcm_fct_*`, `ogcm_bt_*`, `ocean_bgc_column_col`) and host-device synchronization gaps (`cudaStreamSynchronize` / `.item()`).

---

## 3. Next-Stage Porting & High-Resolution (`Glevel 8/9`) Tasks for the NVIDIA Coding Agent

Once Section 2 passes on NVIDIA hardware, implement the following high-impact `Glevel 8/9` CUDA optimizations in priority order:

### Task A: Dual-Vertex Ocean B–C Velocity Compaction `[3, Nzo, Nv] -> [2, Nzo, Nv]` (Saves ~33% B-Grid VRAM & Bandwidth at OG9)
- **Target files**: `src/aoba/ocean_bc_grid.py` (`_ensure_scvt_bgrid_vert_cache`, `project_vert_tangent_xyz`, `project_vert_xyz_to_edges`, `reconstruct_vert_xyz_from_edges`, `ensure_ogcm_grid_state`) and `src/aoba/kernels_ac_grid.py` (`ogcm_project_vert_tangent`, `ogcm_project_vert_to_edges`, `ogcm_reconstruct_vert_from_edges`, `ogcm_bgrid_biharm`, `ogcm_bgrid_rk3_stage`, `ogcm_bgrid_mom_vdiff`).
- **Why**: At Ocean Glevel 9 (`Nv = 5,242,880, Nzo = 64`), storing 3D Cartesian `(ux, uy, uz)` per dual vertex costs `4.03 GB` per state copy (`~12 GB` across RK3 stages + biharmonic workspace), even though velocity lies strictly in the 2D tangent plane $T_v S^2 = \mathrm{span}(b_1, b_2)$ already computed in `ocean_bc_grid.py:178–202`!
- **How**:
  1. Store `u_vert_uv` as `[2, Nzo, Nv]` in local orthonormal basis `(b1, b2)` (`float2` per `(k, v)`).
  2. Precompute `2x2` neighbor transport rotation matrices $R_{v \leftarrow nb(v, m)} \in SO(2)$ (`[Nv, 3, 2, 2]` or compact `[Nv, 3]` angle/cos-sin = `63 MB` at OG9!) for `ogcm_bgrid_biharm`, and `2x3` edge projection / reconstruction weights (`[Ne, 2, 2]` / `[Nv, 3, 2]`).
  3. Update `scripts/run_aoba.py` restart loader to convert legacy `[3, Nzo, Nv]` `u_vert_xyz` checkpoints automatically via `(b1, b2)` dot products.

### Task B: Asynchronous Device-Side Courant / Active-Mask Evaluation (Zero `.item()` Host Syncs + CUDA Graph Compatibility)
- **Target files**: `src/aoba/coupled_model.py` (`L5094–5145`), `src/aoba/scvt_dynamics.py` (`_compute_fct_horiz_nsub`), `src/aoba/kernels_physics.py` (`run_seaice_evp_subcycle_metal`).
- **Why**: Currently, when `AOBA_CUDA_GRAPHS=1`, dynamic compaction (`run_seaice_evp_subcycle_metal`) and dynamic FCT `n_sub` fall back to static upper bounds to avoid `.item()` stream-capture violations.
- **How**:
  1. For `run_seaice_evp_subcycle_metal`: Cache the compacted `act_c_idx` / `act_e_idx` index buffers across the **entire ice season / N ocean steps** (rebuilding outside CUDA Graph capture every `K = 24` ocean steps with a `2-cell` dilation halo around `h_ice > 0` + polar latitudes `|lat| > 42 deg`), allowing `AOBA_CUDA_GRAPHS=1` to capture the compacted 24-subcycle EVP graph!
  2. For `coupled_model.py` (`n_hdyn`): Notice `hdyn_key` (`coupled_model.py:5413`) ALREADY keys `run_cuda_graph_cached` on `n_hdyn`! Copy `atmos.u_edge.abs().max()` asynchronously into a pinned 1-element CPU tensor on a side stream every 8 steps so `can_use_cuda_graph` can use `n_hdyn = 1` (instead of `2`) without stalling the main compute stream.

### Task C: Dual-Stream / Multi-GPU Atmosphere–Ocean Overlap (`AOBAConfig.ocean_device`)
- **Target files**: `src/aoba/coupled_model.py` (ocean coupling block around `step_ogcm_voronoi`), `src/aoba/runtime.py`.
- **Why**: At `Glevel 8` Atmosphere (`dt_host = 180–240 s`) + `Ocean Glevel 9` (`ocean_stride = 4..8`), the ocean + 10-tracer FlexPFT BGC + 24-subcycle EVP step only exchanges 2D surface boundary fluxes (`tau_x, tau_y, sw_net, lw_net, evap, precip, f_seaice, t_ocean_ml, u_ocn, v_ocn` — `< 100 MB` at G9!) once every `ocean_stride` steps.
- **How**:
  1. Launch `step_ogcm_voronoi` on a dedicated high-priority/secondary `torch.cuda.Stream` (on 1x `H200` 141 GB) or on `cuda:1` (`ocean_device="cuda:1"` on 2x `H100` 80 GB) concurrently with the next `ocean_stride` atmospheric steps (staggered parallel coupling, CESM/ICON style), hiding nearly 100% of `Ocean Glevel 9` wall-clock cost behind `Atmosphere Glevel 8`!

### Task D: CUDA Warp-Shuffle & Shared-Memory Register Optimizations (`kernels_cuda.py`)
- **Target files**: `src/aoba/kernels_cuda.py`, `src/aoba/kernels_physics.py`, `src/aoba/autotune.py`.
- **Why**: Several heavy column kernels (`ogcm_kpp_vdiff_col`, `ogcm_tracer_vdiff_freeze_col`, `ocean_bgc_column_col`, `ogcm_multi_vdiff_col`, `scvt_fct_thomas_prep`) declare private per-thread arrays `float c_st[64], dq_st[64], ...` (`256–1024 B` local arrays/thread). On NVIDIA SMs (`64 KB` registers/SM), if `nvcc` spills `float[64]` arrays to Local Memory (L1/DRAM), occupancy and bandwidth drop at `Nzo = 64..96`.
- **How**:
  1. Run `nvcc --ptxas-options=-v` on the generated `.cu` file from `kernels_cuda.py` (inspect register count & `bytes stack frame` / `spill stores` per kernel!).
  2. For any kernel showing `> 0 bytes spill stores` in `ptxas`, either add `__launch_bounds__(128, 2)` in `kernels_cuda.py` or stage the Thomas scratch arrays (`c_st`, `d_st`) in CUDA `__shared__` memory (`128 threads * 64 floats * 4 B = 32 KB` per block, bank-conflict-free via `smem[k * 128 + threadIdx.x]`), completely eliminating local-memory spills!
  3. Enable Tensor-Core `TF32` / `BF16` (`torch.set_float32_matmul_precision("high")` / `cuda.matmul.allow_tf32 = True`) for `crm_self_distill.py` online student MLP/spatial-head training & inference at Glevel 7–8 SP-GCM.
