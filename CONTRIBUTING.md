# Contributing to AOBA

This guide documents AOBA's scientific invariants, GPU performance rules, numerical safeguards, documentation requirements, and test suite so external contributors and reviewers can safely modify and verify the model. For the Japanese version, see [CONTRIBUTING_ja.md](CONTRIBUTING_ja.md).

Before starting a large change, check pinned tracking Issues on GitHub for active development branches and overlapping files.

## 1. Scientific & Architectural Invariants

All changes to `src/aoba/` must uphold the core model principles:

- **Minimal geographic boundary prescription**: Aside from surface topography, bathymetry, and ice-sheet geometry (`Earth2014`) and optional ozone climatology, do not introduce spatially prescribed geographic maps (PFT distributions, soil/albedo lookup maps, ocean $Q$-fluxes, regional dust/aerosol inventories, or latitude-tuned non-orographic GWD tables). Climate zones, circulation, clouds, and ecosystems must emerge from physical equations and global parameters.
- **Cumulus-free explicit convection & unified parent–child formulation**: Do not add conventional cumulus parameterizations. Both the global host and embedded CRM share the same compressible nonhydrostatic discretization (orthogonal Arakawa C-grid / A–C hybrid, Charney–Phillips vertical staggering, RK3-HEVI, Zalesak FCT, and shared physics).
- **Automatic resolution-aware parameter scaling**: Derive any parameter that depends on horizontal/vertical spacing ($\Delta x$, $\Delta x_{\mathrm{CRM}}$, $\Delta z$) or timestep ($\Delta t$) automatically from the active mesh geometry and timestep via scale-aware laws (e.g., hyperviscosity $\nu_4$, Hallberg GM90 attenuation, Smagorinsky mixing, subgrid autoconversion variance, and CFL-based substep counts). Do not hardcode constants tuned for a single `glevel` or `crm_dx`.
- **Single-codebase hardware portability**: Keep automatic backend selection (`cuda` → `mps` → `cpu`) intact without HPC-only lock-in.
- **Native I/O format**: Model history streams, restart checkpoints, and preprocessed mesh/boundary caches use CF/UGRID-compliant Zarr v3 (`.zarr`). NetCDF4 conversion belongs in standalone post-processing utilities.
- **Protect local datasets**: Never commit large datasets, PDFs, or scratch outputs (e.g., `data/`, `references/`, `scratch/`).
- **OSSP machine-learning surrogate invariants**: Online self-distilling surrogates (CRM, radiation, lightning, and any future ML components) must follow four rules:
  1. **Zero post-hoc correction factors**: Do not add bias multipliers, EMA gain rescaling, or shadow-map nudges to surrogate outputs. Achieve unbiased predictions through unbiased sampling (e.g., uniform base-cohort masking), identical train/inference features, and strictly proper scoring losses.
  2. **Multi-week adaptation with persistent long-term memory**: Adapt to new climates, forcings, or seasonal regimes within roughly two to four weeks using adaptive learning rates and OOD-triggered updates, while retaining persistent stratified/reservoir replay across seasons and restarts so revisited regimes exhibit zero re-adaptation lag.
  3. **Conservation-only closures**: Do not shift subgrid physics into analytical closure formulas. Limit closures to exact physical conservation laws and feasibility bounds (mass, water, enthalpy/MSE, momentum, radiative energy bounds, non-negativity, and exact physical absence guards), letting the neural network learn nonlinear subgrid behavior from the 3D Teacher CRM.
  4. **Zero arbitrary parameters in closures**: Do not embed heuristic or conventional-parameterization-like tuning parameters (e.g., entrainment rates, RH thresholds, autoconversion exponents, subcloud evaporation rates, or riming thresholds) inside ML closures; retain only universal physical constants and exact conservation identities.

## 2. GPU Performance & CUDA Graph Rules

AOBA runs high-resolution climate integrations on GPUs (CUDA and Apple Silicon MPS). Regressions in host-CPU overhead or CUDA Graph stability directly slow down production integrations.

- **Zero GPU-starving Python loops in hot paths**: Inside `step_aoba_model` and every per-timestep operator, do not iterate in Python over grid cells, vertical levels (`for k in range(nz)`), tracer/aerosol species, ITD categories, Newton iterations, or tight dynamical subcycles (`for _ in range(n_sub)`). Use:
  1. batched/vectorized tensor operations across layers, species, or categories, or
  2. fused single-source Metal/CUDA kernels in `src/aoba/kernels*.py` (automatically transpiled via `src/aoba/kernels_cuda.py`).
- **Zero mid-step CPU–GPU synchronizations**: Do not call `.item()`, `.cpu()`, `.tolist()`, `.numpy()`, or Python `if` branches on GPU tensors inside hot stepping loops. Accumulate diagnostics on GPU tensors and synchronize only at logging, diagnostic, or checkpoint boundaries.
- **CUDA Graph compatibility**: Keep tensor shapes static and state buffer addresses fixed across timesteps. Update cached forcing, restart, or online-distillation buffers in place with `.copy_()` rather than rebinding tensor attributes so CUDA Graph captures remain valid without recapture.
- **Single-source Metal → CUDA kernel verification**: Whenever editing MSL shader source in `src/aoba/kernels*.py`, verify that `transpile_metal_to_cuda` succeeds and produces valid C++/CUDA bindings (see Section 5). Avoid MSL constructs unsupported by the transpiler.
- **Backward-compatible interfaces**: Keep shared arrays and diagnostic layouts backward-compatible where practical (for example, append new planes at the end of `WATER_FLUX_PLANES` rather than renumbering existing planes, and keep optional new physics behind clean configuration switches).

## 3. Numerical Precision & Time-Integration Safeguards

Core time-stepping runs in `float32` for memory-bandwidth efficiency across consumer, cloud, and HPC GPUs. Every solver and parameterization must avoid cancellation, truncation, and instability:

- **`float32` precision safeguards**:
  - Use increment / flux-difference form (`(I + L) dq = -L q` with telescoping flux reconstruction) for implicit tridiagonal vertical diffusion so tiny coefficients do not lose conservation when `1.0f + c/h == 1.0f`.
  - Use Neumaier/Kahan compensated summation (`_kahan_add`) for slow tendencies on large reservoirs (ocean `T`/`S`, mixed-layer heat, terrestrial and marine carbon/nutrient pools).
  - Use anomaly-form advection (`q - q_ref`) and `float64`-scaled equilibrium solves (e.g., carbonate chemistry) where subtraction cancellation can occur.
  - Perform hydrostatic/reference initialization and global diagnostic reductions in `float64`.
  - Use exact analytic/Taylor forms such as `expm1` / `-torch.expm1(-k * dt)` and `log1p` for small optical depths or exponential decay.
- **No prohibited explicit Forward Euler**: Do not use first-order explicit Forward Euler (`x += dt * f(x)`) for oscillatory, advective, dispersive, Coriolis, wave, or stiff tendencies. Use:
  - 3-stage Wicker–Skamarock RK3 / RK3-HEVI for advection, waves, and Coriolis,
  - Zalesak FCT flux-form transport for tracers,
  - semi-implicit or implicit solves (`(I + dt * L)`) for stiff drag, diffusion, and settling, and
  - exact exponential integration (`-expm1(-k * dt)`) for linear relaxation, decay, and scavenging.
- **No clamp-driven physics (formulation bounds vs. emergency safety valves)**: Use `max`, `min`, `clamp`/`clip`, and bounded activation ceilings inside tendencies or ML closures only when they represent a genuine governing physical, chemical, ecological, or exact conservation law (such as Farquhar co-limitation $\min(A_c, A_j, A_p)$, exact mass/energy partition fractions in $[0, 1]$, non-negativity $q \ge 0$, Second-Law radiative bounds, or FCT Courant emptying bounds). Numerical safety valves (overflow/underflow `exp` guards, `isfinite` checks, extreme Mach breakdown limits) must sit far outside physically reachable states—including intense convection and warm/paleo/planetary climates—and operate with near-zero hit rate during normal runs. Do not add arbitrary magic caps (e.g., fixed upper limits on $q_v$, hydrometeors, or $|w|$) that clip extremes or break conservation, and do not allow state variables, tendencies, or ML outputs to steadily saturate a guard; treat recurring hits as a missing physical pathway, formulation error, or stability (e.g., CFL) bug and fix the root cause.

## 4. Parameter Registry, Literature Registry & Bilingual Documentation

- **No hardcoded tunable parameters (TOML single source of truth)**: Do not hardcode tunable physical, chemical, ecological, socioeconomic, or numerical scheme parameters as literals in `src/aoba/*.py` or `src/aoba/kernels*.py`. Only universal mathematical/physical constants ($\pi$, $R^*$, $\sigma_{\mathrm{SB}}$, $N_A$, etc.), array dimensions/structural indices, and pure numerical safety floors (e.g., `1e-12`) may remain literals. Pass tunable parameters explicitly into Python operators and fused Metal/CUDA kernels, and avoid leaving dead TOML keys unreferenced by active schemes (document scheme-scoped parameters in `param_docs.py`).
- **Centralized parameter registry**: Every new global tunable parameter must be registered in all three places:
  1. `config/aoba_default.toml`
  2. `src/aoba/params.py` (`AOBAConfig`)
  3. `src/aoba/param_docs.py` (bilingual `en` and `ja` physical description: meaning, units, effect of raising/lowering, and valid options; enumerated string modes must expose valid choices as `<select>` dropdowns in AOBA Studio).
  `tests/test_params_and_gui.py` enforces 100% documentation coverage.
- **Scientific provenance & literature registry (`docs/references.csv`, Model + Textbook SSOT)**: Do not introduce ungrounded ad-hoc formulas or code. Every physical, chemical, ecological, socioeconomic, or numerical scheme or parameterization must either:
  1. cite its peer-reviewed literature source explicitly in source comments, formulation docs, and `docs/references.csv` (never fabricate unverified DOIs or bibliographic metadata; run `python scripts/sync_references.py` to regenerate `## 参考文献` in `docs/textbook/ESM_Textbook_AOBA.md`), or
  2. when introducing a novel first-principles implementation, explicitly document its physical/mathematical derivation, assumptions, and verification/validity in source comments, formulation docs, and the PR description.
  `docs/references.csv` is shared across model schemes and the ESM textbook; `tests/test_references.py` checks CSV integrity and textbook sync.
- **Synchronized EN/JA documentation**: Keep English and Japanese documentation synchronized (e.g., `docs/formulation.md` and `docs/formulation_ja.md`, `docs/architecture.md` and `docs/architecture_ja.md`, `README.md` and `README_ja.md`).
- **Equation numbering & cross-references**: Assign matching section-scoped equation numbers (`\tag{S.N}`) in both EN and JA formulation docs, and cite both the peer-reviewed reference and the AOBA equation number in source comments (e.g., `# AOBA Formulation Eq. (10.4h); Author (Year)`).
- **Direct technical prose**: Keep docs and code comments strictly self-contained scientific and technical descriptions without meta-commentary or development-history chatter.

## 5. Test Suite & Verification Guide

### Installation

```bash
python -m pip install -e .
python -m pip install pytest
```

### Fast CPU Checks (Same Suite as GitHub Actions CI)

Run these before opening any PR (completes in well under a minute on CPU):

```bash
pytest -q \
  tests/test_provenance.py \
  tests/test_params_and_gui.py \
  tests/test_references.py \
  tests/test_mps_co2_safeguards.py \
  tests/test_aerosol_wet_removal.py \
  tests/test_radionuclides_and_aerosol_budget.py

pytest -q tests/test_cuda_kernels.py -k "test_transpiler_and_pytorch_cpp_binding_syntax"
```

### Domain-Specific Tests

Run the tests covering the components you modified:

| Area | Test files |
| --- | --- |
| Version provenance & metadata | `tests/test_provenance.py` |
| Parameters, TOML registry & AOBA Studio | `tests/test_params_and_gui.py`, `tests/test_gui_modes_and_graceful_stop.py` |
| Literature registry & textbook sync | `tests/test_references.py` |
| Metal → CUDA transpiler & CUDA Graphs | `tests/test_cuda_kernels.py`, `tests/test_cuda_streams_and_graphs.py`, `tests/test_esm_kernels.py` |
| Aerosols, wet removal & radionuclides | `tests/test_aerosol_wet_removal.py`, `tests/test_radionuclides_and_aerosol_budget.py`, `tests/test_natural_aerosols.py`, `tests/test_phase2_trophic_pico_mam4.py` |
| Water isotopes | `tests/test_water_isotope_budget.py` |
| Atmosphere dycore, 3D CRM & microphysics | `tests/test_atmos_ac_grid.py`, `tests/test_3dcrm_fast.py`, `tests/test_microphysics_2m.py`, `tests/test_phase1_crm_rce.py` |
| OSSP online self-distillation | `tests/test_ossp_speedups.py`, `tests/test_crm_self_distill.py`, `tests/test_rad_distill_consistency.py` |
| Ocean OGCM, sea ice & marine BGC | `tests/test_ocean_ogcm.py`, `tests/test_ogcm_fct_zstar.py`, `tests/test_seaice_evp.py`, `tests/test_ocean_bgc_flexpft.py`, `tests/test_orm_double_gyre.py` |
| Radiation, ozone, lightning & COSP | `tests/test_radiation_ckd.py`, `tests/test_rrtmgp_radiation.py`, `tests/test_explicit_lightning.py`, `tests/test_satellite_sim.py`, `tests/test_mesosphere_sprites_o3.py` |
| Land biosphere, urban canopy, rivers & HESM | `tests/test_land_carbon.py`, `tests/test_theme_h_urban.py`, `tests/test_river_routing.py`, `tests/test_socioecon_hesm.py` |
| Regional & planar configurations | `tests/test_planar_sp_rm.py`, `tests/test_iter08_km_teleconnection.py` |
| End-to-end conservation & integration | `tests/test_universal_esm_suite.py`, `tests/test_universal_restart_remap.py` |

Note: `tests/test_crm_self_distill.py` includes heavy CPU tests; when verifying on GPU, select targeted GPU tests with `-k` rather than running the full file blindly inside a short debug queue.

### Performance & Parity Checks for Hot-Path Changes

When modifying any operator executed inside `step_aoba_model`:

1. Verify CPU vs. GPU (`mps` or `cuda`) numerical parity for the modified operator (confirming zero uninitialized buffers or aliasing).
2. Confirm steady-state integration throughput (`s/d` in `run_aoba.py` logs) does not regress and zero unexpected CUDA Graph recaptures occur.
3. For long-reservoir or tracer changes, verify non-negativity, finiteness, and zero-forcing conservation over multiple steps.

## 6. Pull Request Workflow

1. Fork the repository and create a topic branch off `main` (`feat/<topic>`, `fix/<topic>`, `perf/<topic>`, or `docs/<topic>`).
2. Keep changes focused and note any interaction with active pinned tracking Issues.
3. Fill out the PR checklist (`.github/PULL_REQUEST_TEMPLATE.md`) with the exact tests and hardware backend (`cpu`, `mps`, or `cuda`) you ran.
4. For bug fixes or physics updates that alter default behavior, note expected quantitative impacts and backward-compatibility details for existing restarts and diagnostics.
