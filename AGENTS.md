# AGENTS.md

Instructions for AI coding agents and automated contributors working in this repository. For full bilingual engineering documentation, see [CONTRIBUTING.md](CONTRIBUTING.md) and [CONTRIBUTING_ja.md](CONTRIBUTING_ja.md).

## Core Scientific & Architectural Invariants

- **No prescribed geographic maps**: Never add spatially prescribed PFT, soil/albedo, ocean $Q$-flux, regional aerosol/dust, or latitude-tuned GWD lookup maps (only `Earth2014` topography/bathymetry/ice-sheet geometry and optional ozone climatology are allowed).
- **Cumulus-free explicit convection**: Do not introduce cumulus parameterizations. Parent (global host) and child (embedded CRM) share the same nonhydrostatic discretization.
- **Resolution-aware scaling**: Derive grid- and timestep-dependent parameters ($\Delta x$, $\Delta x_{\mathrm{CRM}}$, $\Delta z$, $\Delta t$) automatically from active mesh geometry. Never hardcode single-resolution tuning constants.
- **Hardware portability & Zarr v3 I/O**: Preserve `cuda` → `mps` → `cpu` backend dispatch and CF/UGRID Zarr v3 (`.zarr`) native I/O. Never commit `data/`, `references/`, or scratch files.
- **OSSP ML surrogate invariants**: All online self-distilling surrogates (CRM, radiation, lightning, etc.) must (1) use **zero post-hoc correction factors** (no bias multipliers, EMA gain rescaling, or shadow-map nudges; enforce unbiasedness via unbiased sampling, train/eval feature parity, and proper scoring losses), (2) **adapt within ~2–4 weeks with persistent long-term memory** (adaptive LR / OOD triggers plus persistent stratified/reservoir replay across seasons and restarts so revisited regimes incur zero lag), (3) **restrict closures strictly to exact conservation and feasibility laws** (mass, water, enthalpy/MSE, momentum, radiative bounds, non-negativity, exact physical absence guards) rather than analytical subgrid physics, and (4) **include zero arbitrary tuning parameters inside closures** (no conventional-parameterization-like thresholds, exponents, or empirical rates).

## Hot-Path GPU Performance & CUDA Graph Rules

- **Zero Python loops in hot stepping paths**: Inside `step_aoba_model`, never iterate in Python over grid cells, vertical levels (`for k in range(nz)`), tracer/aerosol species, ITD categories, Newton iterations, or tight subcycles. Use batched tensor ops or fused single-source Metal/CUDA kernels in `src/aoba/kernels*.py`.
- **Zero mid-step CPU–GPU syncs**: Never call `.item()`, `.cpu()`, `.tolist()`, `.numpy()`, or GPU-tensor Python control flow inside hot stepping loops.
- **CUDA Graph stability**: Keep tensor shapes static and state buffer addresses fixed across steps; update buffers in place with `.copy_()`.
- **Metal → CUDA transpilation**: After editing MSL kernels in `src/aoba/kernels*.py`, verify `transpile_metal_to_cuda` succeeds via `tests/test_cuda_kernels.py`.
- **Backward compatibility**: Preserve existing diagnostic layouts (e.g., append only to `WATER_FLUX_PLANES`) and gate breaking physics behind safe config switches where appropriate.

## Numerical Precision & Stability

- **`float32` safeguards**: Use increment/flux-difference tridiagonal diffusion, Neumaier/Kahan summation (`_kahan_add`) for slow tendencies on large reservoirs, anomaly-form advection, `float64` hydrostatic initialization and global reductions, and exact `-torch.expm1(-k * dt)` / `log1p`.
- **No explicit Forward Euler**: Never use `x += dt * f(x)` for oscillatory, advective, dispersive, Coriolis, wave, or stiff tendencies. Use RK3-HEVI, Zalesak FCT, semi-implicit/implicit solves, or exact exponential integration.
- **No clamp-driven physics**: Use `max`/`min`/`clamp` or bounded activation ceilings as active tendency operators **only** when part of the governing physical/mathematical formulation (e.g., Farquhar `min(A_c, A_j, A_p)`, exact `[0, 1]` mass/energy partitions, `q >= 0` non-negativity, FCT Courant bounds). Numerical overflow/NaN safety valves must sit far outside reachable physical regimes (including extreme storms and warm/paleo/planetary climates) with ~0% hit rate in operation. Never add arbitrary magic caps or let tendencies/ML outputs steadily saturate a guard—treat recurring guard hits as formulation or CFL bugs and fix the root cause.

## Parameters, References & Bilingual Docs

- **No hardcoded tunable parameters (TOML SSOT)**: Never hardcode tunable physical, chemical, ecological, socioeconomic, or numerical scheme parameters in `src/aoba/*.py` or `src/aoba/kernels*.py`. Only universal constants ($\pi$, $R^*$, $\sigma_{\mathrm{SB}}$, $N_A$), array dimensions/indices, and pure numerical floors (e.g., `1e-12`) may remain literals. Register every tunable parameter in `config/aoba_default.toml`, `src/aoba/params.py`, and bilingual (`en`/`ja`) `src/aoba/param_docs.py`, and leave no dead unreferenced TOML keys.
- **Scientific provenance & literature registry (`docs/references.csv`, Model + Textbook SSOT)**: Never introduce ungrounded ad-hoc formulas or code. Every scheme or parameterization must either (i) cite its peer-reviewed literature source explicitly in code comments, formulation docs, and `docs/references.csv` (never fabricate unverified DOIs or bibliographic metadata; run `python scripts/sync_references.py` to regenerate `## 参考文献` in `docs/textbook/ESM_Textbook_AOBA.md`), or (ii) for a novel first-principles implementation, explicitly document its physical/mathematical derivation, assumptions, and validation in code comments, formulation docs, and the PR description.
- Keep English and Japanese documentation synchronized with matching equation numbers (`\tag{S.N}`) and bidirectional source comments (`# AOBA Formulation Eq. (S.N); Author (Year)`).
- Write direct, self-contained technical prose and code comments without meta-commentary.

## Pre-PR Verification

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

Also run the domain-specific test files listed in [CONTRIBUTING.md](CONTRIBUTING.md#5-test-suite--verification-guide) for every module modified, and verify steady-state `s/d` and CUDA Graph pointer invariance if touching hot paths.
