# AOBA Experiment Configuration Guide (Spin-Up & Production Presets)

From a single codebase and centralized 447-parameter (448-entry, 25-section) registry (`config/aoba_default.toml`), AOBA integrates the unified high-resolution V3 concentration-driven Earth System Model (`AG6z64 + OG7z64`, 90 km, `24×24` `1.25 km` 3D CRM with `FP16` fast acoustics, `ocean_stride = 6`, `chem_fct_stride = 2`, asynchronous OSSP teacher stream, `RRTMGP + 3D-TICA`, 6-class 2M microphysics, prognostic $\mathrm{O}_3$, explicit bulk lightning + sprites, FlexPFT BGC + $\mathrm{O}_2$/OMZ, MAML topo/lakes, waves, conservative `H2^18O`/`HDO` water isotopes, and optional HESM `[socioecon]`) alongside dedicated spin-up and paper experiment presets under `config/presets/`. Every configuration can be launched directly via `python scripts/run_aoba.py --config <file>.toml` (or `config/aoba_default.toml` by default) or loaded in AOBA Studio.

---

## 1. Quick Comparison Matrix

| Configuration | TOML File | Atmosphere (`glevel` / `nz` / CRM) | Ocean (`ocean_glevel` / `ocean_nz`) | Radiation / Ozone | BGC & Additional Physics | Target Hardware (1 GPU) | Typical Speed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. Default High-Res Concentration-Driven ALL-ESM (`AG6z64 + OG7z64`, `piControl`)** | `config/aoba_default.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16` fast acoustics) | `7` (28–55 km) / `64` (`10 m` top, `ocean_stride=6`) | `rrtmgp` + 3D TICA / `prognostic` (`OSSP` `stride=5121` + async teacher `stride=2` + shadow diag) | Full ALL-ESM + conservative `H2^18O`/`HDO` (`enable_water_isotopes=true`) + CMIP 1850 `piControl` forcing (`1850-01-01` orbit, $S_0 = 1360.75\ \mathrm{W\ m^{-2}}$, `constant_1850` anthro aerosols, N-dep & LULCC, `cmip7_background` volcanic `SAOD=0.0135`, `cmip7_output_enabled=true`) | NVIDIA A100 (40/80 GB) / H100 | **16.1 SYPD on A100** (`21.0 SYPD` at `stride=10241`; `2.75–4.30 SYPD` on M4 Pro) |
| **2. Concentration-Driven ALL-ESM Spin-Up (`AG4z64 + OG7z64`, `piControl`)** | `config/presets/earth_g4z64_g7z64_all_esm_spinup.toml` | `4` (220 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`10 m` top, `ocean_stride=6`) | `rrtmgp` + 3D TICA / `prognostic` (`OSSP` `stride=321` + shadow diag) | Identical ALL-ESM + conservative isotopes + CMIP 1850 `piControl` forcing (`30 yr`, `cmip7_output_enabled=false`, `snapshots_enabled=false`; pair with `scripts/run_offline_ogcm_spinup.py`) | NVIDIA A100 (40 GB) / M4 Pro | **>22 SYPD on A100** |
| **3. Mid-Holocene 6 ka Green Sahara ALL-ESM Spin-Up (`AG4z64 + OG7z64`)** | `config/presets/paleo_g4z64_g7z64_all_esm_green_sahara_6ka_spinup.toml` | `4` (220 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`10 m` top, `ocean_stride=6`) | `rrtmgp` + 3D TICA / `prognostic` (`OSSP` `stride=321` + shadow diag) | 6 ka orbital/GHG (`co2_ppmv=264.4`, `ch4_ppmv=0.597`, `n2o_ppmv=0.262`, 6 ka obliquity/eccentricity/perihelion) | NVIDIA A100 (40 GB) / M4 Pro | >22 SYPD on A100 |
| **4. Mid-Holocene 6 ka Green Sahara ALL-ESM Production (`AG6z64 + OG7z64`)** | `config/presets/paleo_g6z64_g7z64_all_esm_green_sahara_6ka.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`10 m` top, `ocean_stride=6`) | `rrtmgp` + 3D TICA / `prognostic` (`OSSP` `stride=5121` + shadow diag) | Same 6 ka orbital/GHG forcing at full production resolution (`AG4 → AG6` remap + `cmip7_output_enabled=true`) | NVIDIA A100 (40/80 GB) / H100 | ~16 SYPD on A100 |
| **5. 250 Ma Permo-Triassic Pangaea ALL-ESM Spin-Up (`AG4z64 + OG7z64`)** | `config/presets/pangaea_g4z64_g7z64_all_esm_spinup.toml` | `4` (220 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`10 m` top, `ocean_stride=6`) | `rrtmgp` + 3D TICA / `prognostic` (`OSSP` `stride=321` + shadow diag) | 250 Ma Pangaea PaleoDEM (`planet_preset="pangaea"`, `co2_ppmv=1137.2`, `solar_constant=1333.0`) | NVIDIA A100 (40 GB) / M4 Pro | >22 SYPD on A100 |
| **6. 250 Ma Permo-Triassic Pangaea ALL-ESM Production (`AG6z64 + OG7z64`)** | `config/presets/pangaea_g6z64_g7z64_all_esm.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`10 m` top, `ocean_stride=6`) | `rrtmgp` + 3D TICA / `prognostic` (`OSSP` `stride=5121` + shadow diag) | Same 250 Ma Pangaea forcing at full production resolution (`AG4 → AG6` remap + `cmip7_output_enabled=true`) | NVIDIA A100 (40/80 GB) / H100 | ~16 SYPD on A100 |
| **7. CMIP7 DECK `1pctCO2` (`AG6z64 + OG7z64`)** | `config/presets/cmip7_deck_1pctco2.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`ocean_stride=6`) | `rrtmgp` / `prognostic` | `co2_mode = "1pct_co2"` from `284.3 ppmv` + `six_class_2m` + `cmip7_output_enabled = true` | NVIDIA A100 (40/80 GB) / H100 | ~16 SYPD on A100 |
| **8. CMIP7 DECK `abrupt-4×CO2` (`AG6z64 + OG7z64`)** | `config/presets/cmip7_deck_abrupt4xco2.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`ocean_stride=6`) | `rrtmgp` / `prognostic` | `co2_mode = "constant"` (`1137.2 ppmv`) + `six_class_2m` + `cmip7_output_enabled = true` | NVIDIA A100 (40/80 GB) / H100 | ~16 SYPD on A100 |
| **9. CMIP7 DECK `amip` (`AG6z64`, Prescribed SST)** | `config/presets/cmip7_deck_amip.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `ocean_mode = "prescribed_sst"` (`ocean_stride=4`) | `rrtmgp` / `prognostic` | `co2_mode = "scenario"`, `ghg_mode = "scenario"`, `solar_mode = "cmip7_historical"`, `volcanic_mode = "cmip7_historical"`, `enable_anthro_aerosols`, `enable_anthro_ndep`, `enable_lulcc`, `enable_lulcc_irrigation`, `cmip7_output_enabled = true` | NVIDIA A100 (40/80 GB) / H100 | >18 SYPD on A100 |
| **10. CMIP7 Historical 1850–2023 (`AG6z64 + OG7z64`)** | `config/presets/cmip7_historical.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`ocean_stride=6`) | `rrtmgp` / `prognostic` | `co2_mode = "scenario"`, `ghg_mode = "scenario"` (`historical`), `solar_mode = "cmip7_historical"`, `volcanic_mode = "cmip7_historical"`, `enable_anthro_aerosols`, `enable_anthro_ndep`, `enable_lulcc`, `enable_lulcc_irrigation`, `cmip7_output_enabled = true` | NVIDIA A100 (40/80 GB) / H100 | ~16 SYPD on A100 |

> **Always-On Biogeophysics**: Two-leaf $\mathrm{C}_3/\mathrm{C}_4$ P-Model photosynthesis, thermal acclimation $T_{\mathrm{home}}$, Lambert-$W_0$ prognostic LAI, evergreen/deciduous habit $f_{\mathrm{evg}}$, canopy height $h_c$, root capacity $S_R$, discrete-crown clumping $\Omega(\mu_0, L)$, and non-iterative optimal leaf orientation $\chi_L$ reside directly in the land-surface physics core (`surface.py` + `biosphere.py`). Turning off terrestrial carbon/nitrogen, marine BGC, aerosols, dust, and lightning leaves all vegetation–albedo–transpiration–roughness feedbacks fully active.

---

## 2. Configuration 1: Mac / Laptop Exploratory Preset (Lightweight Glevel-5 Core)

Designed for interactive testing of global clouds, precipitation bands, seasonal cycles, autonomous vegetation (LAI, canopy height, leaf angle), and sea ice on Apple Silicon Macs (MPS, 16–32 GB unified memory) or consumer GPUs.

- **Design rationale**: Retains `glevel = 5` (~110 km) to resolve synoptic eddies while reducing vertical layers (`nz = 32`), CRM columns (`4×1`), radiation (`ckd` or `four_band`), and ocean (`ekman_sw`, or `ogcm_3d` with 18 levels when testing 3D ocean circulation).

```toml
[grid]
glevel = 5
nz = 32
z_top = 42000.0
crm_nx = 4
crm_ny = 1
crm_dx = 4000.0
dt_host = 720.0
n_host_dyn_substeps = 1
n_crm_dyn_substeps = 10
rad_stride = 5
crm_col_chunk = 12288
rad_col_chunk = 16384

[forcing]
rad_scheme = "ckd"                # Switch to "four_band" for fastest laptop runs
o3_mode = "latitude_seasonal"
enable_superparam = true
microphysics_scheme = "two_moment"
enable_nonoro_gwd = true
use_earth2014 = true
earth2014_stride = 2
ocean_mode = "ekman_sw"           # Or "ogcm_3d", ocean_nz = 18 for 3D ocean tests
h_ml_ocean = 50.0
enable_river_routing = true
# BGC off (P-model, LAI, habit, h_c, clumping, and optimal chi_L remain ON)
enable_dust = false
enable_natural_aerosols = false
enable_land_carbon = false
enable_land_nitrogen = false
enable_ocean_bgc = false
enable_lightning = false
enable_dynamic_lakes = false

[output]
years = 1
monthly_mean_include_subgrid_2d = false
snapshots_include_subgrid_2d = false
```

---

## 3. Configuration 2: Spontaneous General-Circulation & Jet-Latitude Emergence (Idealized Aquaplanet)

Isolates the spontaneous emergence of the Hadley cell edge, subtropical jet, eddy-driven polar-front jet, multiple jets under altered rotation rate $\Omega$, and poleward jet shifts under $\mathrm{CO}_2$ warming on a symmetric water-covered sphere free of land–sea contrast, topographic stationary waves, and prescribed latitude-fixed ozone maps.

- **Key physical requirements**:
  1. **Baroclinic eddy resolution**: Resolving the midlatitude Rossby deformation radius $L_d \approx 800\text{–}1000\ \mathrm{km}$ with effective resolution $\sim 6\Delta x$ requires `glevel = 5` (minimum) or `glevel = 6` (~55 km, ideal for clean double-jet separation).
  2. **Zero latitudinally prescribed forcing**: Use `o3_mode = "prognostic"` (3D photochemistry + Brewer–Dobson transport) or uniform `"rcemip"` rather than present-day climatological ozone tables. AOBA's non-orographic GWD (`enable_nonoro_gwd = true`) is strictly map-free (excited from fronts and CRM convection) and safe to keep enabled.
  3. **Rapid equilibration**: A thin mixed layer (`ocean_mode = "ekman_sw"`, `h_ml_ocean = 30.0`) equilibrates in 1–2 years, yielding converged zonal-mean jets and eddy momentum-flux convergence within a 5-year run.

```toml
[grid]
glevel = 6                        # Or glevel = 5 (dt_host = 720, n_host_dyn_substeps = 1)
nz = 56
z_top = 65000.0
crm_nx = 8
crm_ny = 1
dt_host = 600.0
n_host_dyn_substeps = 2
rad_stride = 6

[forcing]
use_earth2014 = false             # Flat symmetric aquaplanet
insolation_mode = "annual_mean"   # Or "seasonal" for seasonal jet migration
rad_scheme = "ckd"                # Or "rrtmgp" for reference spectroscopy
o3_mode = "prognostic"            # Or "rcemip" for idealized uniform ozone
o3_lw_coupling = true
enable_superparam = true
enable_nonoro_gwd = true
ocean_mode = "ekman_sw"
h_ml_ocean = 30.0
# Sweep rotation rate omega (e.g., 0.5x, 1x, 2x, 4x) or co2_ppmv (284 -> 1136)
omega = 7.292115e-05
co2_ppmv = 284.3
enable_dust = false
enable_natural_aerosols = false
enable_land_carbon = false
enable_land_nitrogen = false
enable_ocean_bgc = false
enable_lightning = false

[output]
years = 5
monthly_mean_include_subgrid_2d = false
snapshots_include_subgrid_2d = false
```

---

## 4. Configuration 3: General-Circulation & Ocean-Front Coupling (High-Res Earth Physics Core)

HighResMIP-class realistic-Earth physical configuration coupling a 55 km superparameterized atmosphere (`glevel = 6`), an eddy-permitting 28 km / 36-level 3D ocean (`ocean_glevel = 7`, sharp Kuroshio, Gulf Stream, and ACC SST fronts), official 240 $g$-point HITRAN / MT\_CKD 4.1 radiation (`rrtmgp`), 3D prognostic ozone, and map-free land biogeophysics.

- **Key features**:
  - Independent conservative Voronoi ocean coupling (`ocean_glevel = 7`, `ocean_nz = 36`, 15 m top layer stretched to 5500 m, `earth2014_stride = 1` for full 5-arc-min bathymetry and straits).
  - Lightning (high parametric uncertainty) and non-$\mathrm{O}_3$ BGC/aerosols/dust are disabled to focus compute on fluid dynamics, radiation, ozone–circulation coupling, and biogeophysics. Because `o3_mode = "prognostic"` self-consistently solves Chapman photochemistry, $\mathrm{NO}_x/\mathrm{HO}_x/\mathrm{PSC}$ loss, and Brewer–Dobson 3D advection from model meteorology and scalar $\mathrm{N}_2\mathrm{O}/\mathrm{CH}_4/\mathrm{ECl}$, realistic stratospheric and tropopause ozone emerges autonomously even with other BGC modules off.
  - **Iterative 1-year workflow**: Run in 1-year chunks (`years = 1`, `restart_monthly = true`) to inspect TOA radiation balance, jet latitudes, SST fronts, and sea ice before extending.
  - **Faster variant**: Stepping the ocean down to `ocean_glevel = 6` (~55 km), `ocean_nz = 32` cuts OGCM cost by ~6× and speeds up the full coupled model by ~1.5–1.7×.

```toml
[grid]
glevel = 6
nz = 56
z_top = 65000.0
z_sponge_base = 52000.0
crm_nx = 8
crm_ny = 1
crm_dx = 4000.0
dt_host = 600.0
n_host_dyn_substeps = 2
n_crm_dyn_substeps = 10
rad_stride = 6
crm_col_chunk = 49152
rad_col_chunk = 32768

[forcing]
rad_scheme = "rrtmgp"             # Official HITRAN / MT_CKD 4.1 240 g-pt (128 LW + 112 SW)
o3_mode = "prognostic"            # Autonomous 3D O3 photochemistry + Brewer-Dobson transport
o3_lw_coupling = true
enable_nonoro_gwd = true
use_earth2014 = true
earth2014_stride = 1              # Full 5-arc-min topography/bathymetry for 28 km G7 ocean
enable_superparam = true
microphysics_scheme = "two_moment"
re_liq_um = 10.0
re_ice_um = 48.0
cloud_sw_inhomog = 0.82

ocean_mode = "ogcm_3d"
ocean_glevel = 7                  # Or 6 (55 km), ocean_nz = 32 for faster runs
ocean_nz = 36                     # 15 m top layer stretched geometrically to 5500 m
h_ml_ocean = 15.0
enable_seaice_drift = true
enable_seaice_evp_itd = true
enable_ogcm_fct_zstar = true
enable_ogcm_scale_aware_gm = true
enable_ogcm_submeso = true
enable_ogcm_tidal_mixing = true
enable_current_rel_wind = true
enable_river_routing = true

# Lightning, aerosols, dust, and non-O3 BGC off (biogeophysics stays 100% ON)
enable_lightning = false
enable_dust = false
enable_natural_aerosols = false
enable_aerosol_rad_forcing = false
enable_snow_bc_darkening = false
enable_land_carbon = false
enable_land_nitrogen = false
enable_fire_veg_feedback = false
enable_ocean_bgc = false
enable_bgc_fe_lnox_coupling = false
enable_bvoc_soa = false
enable_prognostic_ch4_n2o = false
enable_silicate_weathering = false
enable_dynamic_lakes = false

[output]
years = 1
restart_interval_years = 1
restart_monthly = true
monthly_mean_include_subgrid_2d = false
snapshots_include_subgrid_2d = false
```

---

## 5. Configuration 4: Balanced Multi-Decadal Spinup (Phase-1 PI-Control)

Primary workhorse configuration for 30–100 year coupled spinup, drift verification, and abrupt $4\times\mathrm{CO}_2$ equilibrium climate sensitivity (ECS) experiments. Runs at `~22 s/model-day` (`~2.2 h/year`) on a single NVIDIA A100 (~66 GPU-h for 30 years).

- `glevel = 5`, `nz = 44`, `crm_nx = 8, crm_ny = 1`, `dt_host = 720.0`, `rad_stride = 5`
- `rad_scheme = "ckd"`, `o3_mode = "latitude_seasonal"` (or `"prognostic"`)
- `ocean_mode = "ogcm_3d"`, `ocean_glevel = 0` (110 km), `ocean_nz = 18`, `h_ml_ocean = 50.0`, with EVP-ITD sea ice, FCT-$z^*$, scale-aware GM90/submesoscale, tidal mixing, and Priority-Flood river routing enabled
- Mineral dust (`enable_dust = true`) and natural aerosols (`enable_natural_aerosols = true`) enabled; terrestrial C/N and marine BGC can be turned on in Phase-2 after physical spinup.

---

## 6. Configuration 5: Full Earth System Model (All Coupled Components)

Activates AOBA's full suite of universal Earth-system components: nonhydrostatic dynamics, 2D CRM, `rrtmgp` with 3D TICA, 6-class 2-moment microphysics, prognostic 3D ozone, fine 3D OGCM, EVP-ITD sea ice, surface waves, FlexPFT marine BGC/OMZ, coupled terrestrial C/N + 5-layer permafrost + SPITFIRE wildfire, MAML subgrid orography/wetlands, map-free dynamic lakes (`enable_dynamic_lakes`), dust & natural aerosols, SNICAR snow darkening, water isotopes, prognostic greenhouse-gas cycles, silicate weathering, and dynamic SIA ice sheets.

```toml
[grid]
glevel = 5                        # Or glevel = 6, dt_host = 600, n_host_dyn_substeps = 2
nz = 56
z_top = 65000.0
crm_nx = 8
crm_ny = 1
dt_host = 720.0
rad_stride = 5

[forcing]
rad_scheme = "rrtmgp"
enable_rad_3d_tica = true
microphysics_scheme = "six_class_2m"
o3_mode = "prognostic"
o3_lw_coupling = true
co2_mode = "prognostic"           # Or "constant" / "scenario"
enable_co2_3d_transport = true
enable_prognostic_ch4_n2o = true
enable_silicate_weathering = true

ocean_mode = "ogcm_3d"
ocean_glevel = 6                  # Or 7 for 28 km eddy-permitting ocean
ocean_nz = 32
h_ml_ocean = 20.0
enable_seaice_drift = true
enable_seaice_evp_itd = true
enable_ocean_bgc = true
enable_ocean_o2_omz = true
enable_wave_coupling = true
enable_current_rel_wind = true

enable_river_routing = true
enable_dynamic_lakes = true       # Map-free dynamic lakes (Earth2014/Priority-Flood + 2-layer FLake)
lake_init_fill_frac = 0.5
enable_maml_subgrid_topo = true
enable_maml_wetlands_lakes = true
enable_land_carbon = true
enable_land_nitrogen = true
enable_fire_veg_feedback = true
enable_lightning = true
enable_dust = true
enable_natural_aerosols = true
enable_aerosol_rad_forcing = true
enable_snow_bc_darkening = true
enable_bgc_fe_lnox_coupling = true
enable_bvoc_soa = true
enable_water_isotopes = true

[icesheet]
enable_dynamic_icesheet = true
icesheet_ema_years = 5.0
icesheet_accel_factor = 100.0
icesheet_accel_spinup_years = 20.0
```

---

## 7. Configuration 6: Paleoclimate, Glacial Cycles & Exoplanets

- **Mid-Holocene Green Sahara / Glacial–Interglacial**:
  - `enable_milankovitch_orbit = true`, `milankovitch_start_kyr = -6.0` (6 ka) or `-21.0` (LGM)
  - `enable_dynamic_lakes = true`, `lake_init_fill_frac = 0.0` (autonomous emergence of Mega-Lake Chad or proglacial Lake Agassiz purely from precipitation, runoff, and bedrock/isostatic depressions)
  - `enable_dynamic_icesheet = true`, `icesheet_accel_factor = 100.0` (automatic drainage and lake-basin reorganization as ice sheets advance/retreat)
- **Tidally Locked Exoplanets & Deep-Time Worlds (e.g., TRAPPIST-1e, Mars-like, Pangaea)**:
  - `planet_preset = "trappist1e"` (or `"tidally_locked"`, `"mars_like"`, `"snowball_earth"`, `"pangaea"`, `"aquaplanet"`), `enable_tidal_lock = true` (for tidally locked presets), `use_earth2014 = false`, `rad_scheme = "ckd"` or `"rrtmgp"`, `o3_mode = "prognostic"` or `"rcemip"`.

---

## 8. GPU Resource & Memory Guidelines

1. **One Simulation = One GPU**: AOBA saturates single-GPU memory bandwidth via fused Metal/CUDA kernels without multi-GPU domain decomposition. Allocating 2+ GPUs to a single job yields no speedup; instead, run independent ensemble members or sensitivity cases (e.g., $1\times\mathrm{CO}_2$ vs. $4\times\mathrm{CO}_2$, or `G5` multi-decadal alongside `G6+G7` high-res) concurrently as separate 1-GPU jobs.
2. **VRAM Chunking**: Setting `crm_col_chunk = 0` (the default) automatically selects the fastest VRAM-safe batch size on both NVIDIA CUDA (e.g., running G6 teachers in a single pass on A100/H100) and Apple Silicon MPS. On memory-constrained GPUs, specifying explicit positive caps such as `crm_col_chunk = 8192` and `rad_col_chunk = 16384` bounds peak VRAM with zero numerical change.
3. **Zarr v3 Mesh Cache & Universal Cross-Grid Restart Remapping**: `build_scvt_mesh` automatically caches `glevel >= 4` SCVT grids and Earth2014 boundary fields as CF/UGRID-compliant Zarr v3 stores under `~/aoba_outputs/_mesh_cache/` (`AOBA_OUTPUT_DIR/_mesh_cache/`), cutting repeat G6+G7 initialization from ~5 minutes to **~1 second**. Moreover, `scripts/run_aoba.py` supports universal cross-grid restarts across any change in `(glevel, nz, z_top, crm_nx/ny, ocean_glevel, ocean_nz)` using surface-class-aware / wet-ocean spherical `cKDTree` remapping and hydrostatic stratospheric/mesospheric extension (e.g., extending a `48 km / 44-layer` Year-1 checkpoint to `90 km / 64 layers` or up-scaling a G4/G5 spinup to G6/G7), and accepts `--reset-ossp` to clear stored CRM/Rad OSSP student weights for clean re-warmup after closure updates.
4. **Online Self-Distilling 2D/3D CRM, Teacher-Only `SparseCRMPool`, & Paired ICA Radiation (`enable_crm_self_distill`, `enable_rad_self_distill`)**: Setting `enable_crm_self_distill = true` under `[forcing]` executes AOBA's genuine CRM only on a rotating spatially stratified + high-epistemic-uncertainty subset (`1 / crm_distill_stride`, default `1/5121` in `AG6z64` V3), while a pure-GEMM residual column MLP (`CRMSelfDistillNet`) equipped with exact algebraic conservation layers (column water mass, moist enthalpy, and horizontal momentum), periodic 2D/3D surface-heterogeneity clustering descriptors (Moran's $I$, patch length scale $L_{\mathrm{patch}}$, and $\rho(\mathrm{SHF}, \mathrm{LHF})$), a FiLM-modulated periodic 2D spatial placement head (`SubgridSpatialHead`), zero-mean near-surface microclimate feedback, and teacher-supervised convective cold-pool / downdraft–surface coupling predicts subgrid tendencies and spatial distributions on the remaining columns and updates online from a GPU-resident dual-zone replay buffer. Enabling `enable_rad_self_distill = true` pairs this with online per-subcolumn ICA radiation self-distillation (`RadSelfDistillNet`) synchronized with the teacher cohort, enforcing exact per-subcolumn TOA–atmosphere–surface radiative energy closure, zero night-side shortwave flux, and exact per-tile surface albedo/emissivity response while keeping land biogeophysics, host dynamics, and the 3D OGCM 100% first-principles. For arbitrary 3D CRMs with decoupled surface tiles (`crm_ny > 1`, `crm_nx > 1`, `0 < crm_sfc_tiles < crm_ny * crm_nx`), AOBA activates a teacher-only slot-preserving `SparseCRMPool` that allocates full-3D dynamics and 3D-TICA radiation state strictly on the active teachers. Across AOBA's **252 single-source fused Metal/CUDA kernels** (447 unique TOML parameters / 448 section entries across 25 sections), automatic Super-Block CUDA Graph capture/replay, `enable_fp16_fast_dynamics = true` (FP16 CRM acoustic substeps), `chem_fct_stride = 2`, asynchronous OSSP teacher execution (`enable_async_teacher_crm = true`, `async_teacher_stride = 2`), and conservative ocean coupling (`ocean_stride = 6`), the default V3 `AG6z64 + OG7z64` `24×24` configuration with `enable_water_isotopes = true` achieves **`16.1 SYPD`** (`122.4 ms/step`, `stride = 5121`) and **`21.0 SYPD`** (`94.0 ms/step`, `stride = 10241`) on a single NVIDIA A100-40GB GPU, and **`2.75 SYPD`** (`718.7 ms/step`) / **`4.30 SYPD`** (`459.0 ms/step`) on Apple M4 Pro.
5. **Output Volume Control**: For high-resolution experiments, set `monthly_mean_include_subgrid_2d = false` and `snapshots_include_subgrid_2d = false` while keeping `restart_monthly = true` to relay 1-year jobs cleanly.

---

## 9. HESM (`[socioecon]`) & Conservative Water Isotopes (`[water_isotopes]`)

### 9.1 Endogenous Socioeconomics & Local-Gemma Governance (`[socioecon]`)

Full governing equations, 29-reference correspondence, and the explicit exclusion of retracted growth-drift regressions reside in [docs/formulation_hesm.md](docs/formulation_hesm.md) ([日本語](docs/formulation_hesm_ja.md)). Enabling `enable_socioecon = true` partitions land cells into $K$ contiguous nations via terrain- and carrying-capacity-weighted spherical $k$-means and steps annual domestic policies alongside 4-year two-round COP negotiations:

```toml
[socioecon]
enable_socioecon = false
socioecon_n_nations = 12             # Number of contiguous sovereign nations (1-32)
socioecon_init_mode = "historical_1850" # Or "emergent_niche"
governance_mode = "heuristic"        # Or "local_gemma" (offline unsloth/gemma-3-1b-it via uv sync)
domestic_period_yr = 1               # Domestic policy & approval cadence (yr)
cop_period_yr = 4                    # Two-round COP summit cadence (yr)
power_weights = [0.5, 0.35, 0.15]    # Bargaining power W_b weights (Pop, GDP, Energy)
socioecon_recluster_period_yr = 0    # 0 = fixed initial borders; >0 = periodic re-clustering
gemma_model_path = ""                # Auto-resolves local HF cache / unsloth/gemma-3-1b-it GGUF when ""
gemma_seed = 42                      # Fixed deterministic inference seed
```

### 9.2 Host-Water-Cycle-Coupled Stable Water Isotopes (`[water_isotopes]`)

Enabled by default in V3 (`enable_water_isotopes = true` under `[forcing]`), conservative $\mathrm{H}_2^{18}\mathrm{O}$ and $\mathrm{HDO}$ fractionation and transport are governed by six isotopic kinetic and diffusivity parameters:

```toml
[water_isotopes]
k_kin_18o_smooth = 0.006             # Smooth-regime ocean evaporation kinetic factor (18O)
k_kin_hdo = 0.00528                  # Ocean evaporation kinetic factor (HDO)
u10_rough_switch_ms = 7.0            # Smooth-to-rough ocean regime wind-speed switch (m/s)
k_kin_18o_soil = 0.012               # Bare-soil evaporation kinetic factor (18O)
diff_ratio_18o = 1.0285              # Molecular diffusivity ratio D(H2O)/D(H2^18O)
diff_ratio_hdo = 1.0251              # Molecular diffusivity ratio D(H2O)/D(HDO)
```
