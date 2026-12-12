# AOBA v1.1.5 Quick-Start Tutorial for Interactive Trial

This five-minute tutorial reproduces a coupled Earth system simulation inside **AOBA Studio** from a fresh clone on a personal computer (an Apple Silicon Mac with ≥ 16 GB unified memory, a Linux/Windows workstation with an NVIDIA CUDA GPU of ≥ 12 GB VRAM, or a CPU fallback for low-resolution demonstration).

---

## Prerequisites

- **Python ≥ 3.11** (or [`uv`](https://docs.astral.sh/uv/getting-started/installation/))
- Internet access during first-time setup to download public `Earth2014` 5-arc-minute global elevation/bathymetry grids (~74 MB total) and inspect packages (`torch`, `numpy`, `scipy`, `xarray`, `zarr`, `netcdf4`, `matplotlib`; optional `cartopy`).

---

## Step 1: Bootstrap, GPU Detection & Earth2014 Data (~2 min)

Clone the `v1.1.5` release and run the single-command bootstrap script from the repository root:

```bash
git clone --branch v1.1.5 https://github.com/k1bb/aoba.git
cd aoba
python setup_aoba.py --install-deps --skip-autotune --skip-tests
```

*(If running via `uv` without a pre-configured environment, replace `python` with `uv run --python 3.12`.)*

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

Start the zero-dependency interactive Web workbench against the centralized 433-parameter configuration registry:

```bash
python scripts/aoba_config_gui.py --toml config/aoba_default.toml
```

Open the printed local URL (`http://127.0.0.1:8765`) in a web browser. AOBA Studio automatically selects English or Japanese from your browser locale (or force an initial language via `--lang en` / `--lang ja` or `?lang=en` / `?lang=ja`), and you can use the top-right **EN / JA** toggle at any time to switch all controls, tooltips, 433 parameter descriptions, and documentation in real time.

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
