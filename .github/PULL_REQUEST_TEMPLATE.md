## Summary & Motivation

<!-- Describe what this PR changes, why it is needed, and link any related Issue or PR (e.g., Fixes #...). -->

## Engineering, Physics & Performance Checklist

- [ ] No prescribed geographic lookup maps introduced (only `Earth2014` topo/bathy/ice geometry and optional ozone climatology)
- [ ] Grid/timestep-dependent parameters scale automatically from $\Delta x$, $\Delta x_{\mathrm{CRM}}$, $\Delta z$, $\Delta t$
- [ ] No per-timestep Python loops over cells, vertical levels, species, or subcycles in `step_aoba_model` hot paths
- [ ] No mid-step CPU–GPU synchronizations (`.item()`, `.cpu()`, `.tolist()`, Python branches on GPU tensors)
- [ ] CUDA Graph compatibility preserved (static shapes, fixed buffer addresses updated via `.copy_()`)
- [ ] `float32` precision safeguards applied and no prohibited explicit Forward Euler updates introduced
- [ ] Metal → CUDA transpiler verified if `src/aoba/kernels*.py` was edited
- [ ] No hardcoded tunable parameters in `src/aoba/*.py` or `src/aoba/kernels*.py` (all tunable parameters registered in `config/aoba_default.toml`, `src/aoba/params.py`, and bilingual `src/aoba/param_docs.py`; no dead TOML keys)
- [ ] Scientific provenance documented (no ungrounded ad-hoc code): source comments + `docs/references.csv` updated and synced via `python scripts/sync_references.py` (`tests/test_references.py` passing), **or** novel first-principles derivation, assumptions, and validity explicitly explained in comments, docs, and this PR description
- [ ] English and Japanese documentation updated in sync (if equations, architecture, or behavior changed)
- [ ] No large/local files staged (`data/`, `references/`, `scratch/`)

## Tests & Benchmarks Run

<!-- List exact pytest commands executed, pass/skip counts, and hardware backend (cpu / mps / cuda). -->

- Backend: `cpu` / `mps` / `cuda`
- Commands:
  ```bash
  ```
- Performance / conservation note (if hot paths or tracers changed):
