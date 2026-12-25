# AOBA v3.0.0 Quick-Start Tutorial for Interactive Trial

This five-minute tutorial reproduces a coupled Earth system simulation inside **AOBA Studio** from a fresh clone on a personal computer (an Apple Silicon Mac with ≥ 16 GB unified memory, a Linux/Windows workstation with an NVIDIA CUDA GPU of ≥ 12 GB VRAM, or a CPU fallback for low-resolution demonstration), including the optional endogenous socioeconomics and local-Gemma national governance module (HESM).

> **Description Paper Preprint**: Keiichi Hashimoto (2026), *An Earth system model built in a week by a graduate student using AI*, Research Square, [https://doi.org/10.21203/rs.3.rs-12146859/v1](https://doi.org/10.21203/rs.3.rs-12146859/v1).

---

## Video Walkthrough (~2 min)

This walkthrough covers installation, launching AOBA Studio, previewing spherical Voronoi meshes, configuring boundary conditions and global parameters, monitoring live coupled simulations across seven 3D globes, and saving restart snapshots ([Watch on YouTube](https://www.youtube.com/watch?v=xin2xVSsBVE)).

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/xin2xVSsBVE?rel=0" title="AOBA Quick-Start Tutorial | Running a Coupled Earth System Model on a Personal GPU" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

| Timestamp | Topic |
| --- | --- |
| 00:00 | Introduction |
| 00:10 | Prerequisite (`uv` Package Manager) |
| 00:21 | Cloning and Automated Setup (`setup_aoba.py`) |
| 00:52 | Launching AOBA Studio |
| 01:11 | Grid Configuration and Voronoi Mesh Preview |
| 01:21 | Boundary Conditions, Outputs, and Global Parameters |
| 01:39 | Live Simulation and 7-Globe Monitoring |
| 01:55 | Clean Stop and Automatic Restart Snapshot |

---

## Prerequisites

- **Python ≥ 3.11** (or [`uv`](https://docs.astral.sh/uv/getting-started/installation/) for zero-external-environment setup)
- Internet access during first-time setup to download public `Earth2014` 5-arc-minute global elevation/bathymetry grids (~74 MB total) and install pure-wheel dependencies (`torch`, `numpy`, `scipy`, `xarray`, `zarr`, `netcdf4`, `matplotlib`, `transformers`, `safetensors`, `huggingface-hub`; optional `cartopy`).

---

## Step 1: Zero-Setup Bootstrap via `uv`, GPU Detection & Earth2014 Data (~2 min)

Clone the `v3.0.0` release and synchronize the environment with `uv` (or your existing Python environment):

```bash
git clone --branch v3.0.0 https://github.com/k1bb/aoba.git
cd aoba
uv sync
uv run python setup_aoba.py --install-deps --skip-autotune --skip-tests
```

*(If running in an existing Python environment, replace `uv run python` with `python`.)*

This command automatically:
1. Installs any missing Python dependencies and detects GPU acceleration (`mps` on Apple Silicon, `cuda` on NVIDIA GPUs, or `cpu`).
2. Downloads the four required 5-arc-minute `Earth2014` global binaries (`SUR2014`, `ICE2014`, `TBI2014`, `BED2014`) into `data/boundary/earth2014_5min/`.
3. Precomputes the interactive SCVT G0–G6 preview archive (`scvt_preview_meshes.npz`).
4. Runs a 6-hour coupled global `Glevel-3` smoke simulation and verifies CF-1.11 / UGRID-1.0 **Zarr v3** output.

To also run per-device fused Metal/CUDA kernel autotuning and all verification test suites (~3–5 min total), omit the skip flags:

```bash
python setup_aoba.py
```

---

## Step 2: Launch AOBA Studio (< 10 s)

Start the interactive Web workbench against the centralized 447-parameter configuration registry:

```bash
uv run python scripts/aoba_config_gui.py --toml config/aoba_default.toml
```

Open the printed local URL (`http://127.0.0.1:8765`) in a web browser. AOBA Studio automatically selects English or Japanese from your browser locale (or force an initial language via `--lang en` / `--lang ja` or `?lang=en` / `?lang=ja`), and you can use the top-right **EN / JA** toggle at any time to switch all controls, tooltips, 447 unique parameter descriptions (448 entries across 25 sections), and documentation in real time.

---

## Step 3: Explore Live Coupled Simulations Interactively (~2 min)

### A. Interactive Education Mode (Immediate Multi-Day/Minute Laptop Experience)
1. Click **Education Mode** in the top bar (or launch directly with `python scripts/aoba_config_gui.py --education`).
2. Education Mode configures a lightweight coupled setup (`Glevel-4`, 16 layers, 6-tile MAML + 3D ocean + BGC + lightning).
3. Drag control points on the decadal future $\mathrm{CO}_2$ emissions curve and click **Start**: the coupled Earth system advances at multiple simulated days per minute while updating the synthetic geostationary True-Color RGB Earth globe (clouds, lightning flashes, land greenness, snow/sea-ice cover, and city/biome contrasts) and the six synchronized orthographic 3D globes.

### B. Full 17-Subsystem Laptop Coupled Run (`glevel = 4`, ~20–30 s / sim-day on Apple Silicon)
1. In the top configuration bar (or tab **1. Mode, Mesh & Land Sharing**), select **Educational (AG4 OG4)** or set `glevel = 4` (~450 km atmosphere, 64 layers to 90 km).
2. Open tab **5. Monitor & 7 Globes** and click **▶ Launch & Monitor** in the top bar. Rotate the True-Color RGB geostationary globe and switch the sixth diagnostic globe across emergent EEO leaf area index (LAI), canopy height ($h_c$), evergreen vs. deciduous fraction, $\mathrm{C}_4$ grass fraction, column $\mathrm{O}_3$, lightning flash rate, TLE sprites, surface chlorophyll-a, and significant wave height alongside live observational benchmark cards and OSSP prequential shadow RMSE charts.

### C. Coupled Pre-Industrial, Paleoclimate & Planetary Presets
In the top configuration preset selector, choose **AG6 OG7 OSSP (Standard)** (or load a TOML file under **6. TOML & CLI**), combine with any **Scenario** preset and the standalone **Biogeochemistry** toggle box, and click **Start** (or run headless via CLI below):
- **Pre-industrial Control (`cmip7_deck_picontrol`)**: `config/presets/cmip7_deck_picontrol.toml`
- **Mid-Holocene Green Sahara (`paleo_g6z64_g7z64_all_esm_green_sahara_6ka`)**: `config/presets/paleo_g6z64_g7z64_all_esm_green_sahara_6ka.toml`
- **250 Ma Permo-Triassic Pangaea (`pangaea_g6z64_g7z64_all_esm`)**: `config/presets/pangaea_g6z64_g7z64_all_esm.toml` (auto-fetches/uses Scotese & Wright 2018 6-arc-min PaleoDEM or fallback)
- **Idealized Planetary Regimes**: Select **Aquaplanet** (`planet_preset = "aquaplanet"`) or **Snowball Earth** (`planet_preset = "snowball_earth"`) in the **Paleoclimate & Planetary** scenario group.

### D. Human–Earth System Model (HESM) & Local Gemma 3 National Governance
AOBA v3.0.0 couples a mass-conserving GPU socioeconomics & demography module (`src/aoba/socioecon.py`) with myopic national agents (`src/aoba/llm_governance.py`, running `unsloth/gemma-3-1b-it` natively on CUDA / MPS / CPU via `transformers` with deterministic fallback and zero external API calls):
1. Open tab **2. Radiation, Microphysics & Coupled Bio/Chem** and scroll to the **Human–Earth System & Socioeconomics (`[socioecon]`)** card. Toggle `enable_socioecon = true`, choose `governance_mode = "local_gemma"` (or `"heuristic"` for pure deterministic rules), select `socioecon_init_mode = "historical_1850"` or `"emergent_niche"`, and click **Check / Download Local Gemma Weights** if pre-caching weights offline.
2. Switch to tab **5. Monitor & 7 Globes** and run the simulation: toggle the **National Borders & Urban Lights** overlay on the True-Color RGB geostationary globe to view geodesic nation boundaries and emergent population-density city lights, and inspect the two-pane **Domestic Policy & 2-Round COP Summit** console for annual carbon-tax/energy-investment decisions, voter approval ratings, quadrennial Climate Club (CBAM) pledges, and unilateral SAI monitoring.

---

## Step 4: Optional Headless CLI Execution & NetCDF4 Export

Any preset or Studio-exported TOML file can be run directly without a browser:

```bash
# Fast G4 64-layer coupled Earth spin-up (~20–30 s per simulated day on Apple Silicon)
python -u scripts/run_aoba.py --config config/presets/earth_g4z64_g7z64_all_esm_spinup.toml

# Standard CMIP7 DECK piControl (G6 atmosphere + G7 ocean + OSSP)
python -u scripts/run_aoba.py --config config/presets/cmip7_deck_picontrol.toml

# 250 Ma Permo-Triassic Pangaea
python -u scripts/run_aoba.py --config config/presets/pangaea_g6z64_g7z64_all_esm.toml
```

All history streams (`monthly.zarr`, `cmip7_monthly.zarr`, `highfreq.zarr`), spin-up monitors (`spinup_monitor.csv`), OSSP shadow logs (`distill_shadow.csv`), and atomic restart checkpoints (`restart.pt`) are written into `~/aoba_outputs/<run_name>/` (override via `AOBA_OUTPUT_DIR` or `--out-dir`). Standalone conversion from Zarr v3 to CF-NetCDF4 is available via:

```bash
python scripts/zarr_to_netcdf.py --zarr ~/aoba_outputs/<run_name>/year_0001/cmip7_monthly.zarr
```
