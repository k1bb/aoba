<img src="docs/assets/aoba_icon.png" width="96" align="right" alt="AOBA Icon" />

# AOBA (Ab initio Ocean–Biosphere–Atmosphere Human–Earth System Model)

> **Language**: English | [日本語 (README_ja.md)](README_ja.md)

**AOBA** (**A**b initio **O**cean–**B**iosphere–**A**tmosphere Human–Earth System Model) is a lightweight, GPU-native **Human–Earth System Model (HESM)** uniting **zero-pretraining online self-distilling machine learning acceleration (OSSP)**, an eco-evolutionary optimality (EEO) terrestrial biosphere, a superparameterized global nonhydrostatic atmosphere on SCVT grids, an independent-grid 3D SCVT Voronoi OGCM, and a conservation-exact endogenous socioeconomic and local-LLM national governance system (`enable_socioecon = false` runs as a bit-exact physical and biogeochemical ESM). Its acronym echoes the Japanese word *aoba* (**青葉**, "fresh green leaves"), symbolizing the autonomous emergence of living vegetation and climate zones on a coupled planet. Given only minimal external boundary conditions — **land–sea/ice-sheet geometry, surface topography and bathymetry (`Earth2014`), optional mineral soil texture (`SoilGrids`, `use_soil_texture = true` by default; uniform medium loam fallback when `false`), planetary rotation period, solar insolation, and initial atmospheric gas concentrations** (plus geological hydrocarbon basins when socioeconomics is active) — AOBA investigates how Earth's climate zones, ocean circulation, clouds, aerosols, ecosystems, and human societies emerge from universal physical and economic laws without cumulus parameterizations, ocean *Q*-fluxes, prescribed albedo lookup maps, or plant-functional-type (PFT) tables.

## Scientific Motivation & Design Philosophy

### Structural Limitations in Conventional Climate Models
- **Implicit Prescription of Present-Day Climate Geography**: Geographically mapped land-surface parameters (PFTs, soil-texture and albedo tables), prescribed ocean *Q*-fluxes, and regionally tuned gravity-wave or dust-erodibility maps embed present-day circulation and biogeographic patterns into external boundary conditions. Such constraints hinder ab initio tests of climate-zone emergence and can damp large-scale reorganizations (tropical widening, greening deserts, deep-time paleoclimate shifts) under altered radiative or orbital forcing.
- **Regime Dependence of Cumulus Parameterizations**: Simulated precipitation, cloud–radiative feedbacks, and teleconnections remain sensitive to cumulus closures designed primarily around oceanic deep convection, often degrading over land or in shallow-convective and stratocumulus regimes.
- **Computational Barrier of Explicit Superparameterization & Out-of-Distribution Fragility of Offline ML Emulators**: Running an explicit cloud-resolving model (CRM) and independent-column radiation in every global column is prohibitively expensive for multi-decadal coupled ESM runs, whereas conventional offline-trained neural emulators freeze weights to a single training climate and can drift or violate conservation laws under abrupt 4×CO<sub>2</sub>, paleoclimate, or exoplanet regimes.
- **Structural Discontinuity & Barriers to Access**: Legacy models often couple dissimilar host and subgrid dynamical cores, rely on institution-gated boundary archives, fixed-format Fortran, HPC-only architectures, dispersed namelists, and monolingual documentation.

### The AOBA Philosophy
- **Zero-Pretraining Online ML Acceleration with Exact Physical Conservation (OSSP)**: AOBA accelerates both 2D/3D superparameterization, subcolumn ICA/3D-TICA radiative transfer, and bulk lightning via **Online Surrogate Superparameterization (`OSSP`)**. A rotating, spatially stratified + epistemic-uncertainty-guided subset of columns runs the genuine nonhydrostatic CRM, radiation, and explicit lightning teacher while lightweight residual neural surrogates (`CRMSelfDistillNet`, `RadSelfDistillNet`, `LightningSelfDistillNet`) — equipped with exact algebraic water, moist-enthalpy, momentum, and radiative flux-divergence conservation layers — advance the remaining columns and train continuously online on GPU. Because no present-day climate weights or geographic coordinates are prescribed, the surrogates adapt automatically across abrupt 4×CO<sub>2</sub>, glacial, and exoplanet regimes, while continuous **prequential shadow diagnostics** quantify surrogate-versus-physics divergence in real time.
- **Emergence from Minimal Geographic Constraints**: Aside from surface topography/bathymetry (`Earth2014`), optional mineral soil texture (`SoilGrids`, selectable via `use_soil_texture`, uniform-loam fallback when `false`), and optional climatological ozone (plus geological hydrocarbon basins when socioeconomics is active), AOBA uses no spatially mapped biome or albedo lookup tables; climate zones, terrestrial ecosystems, wildfires, mineral dust, marine ecosystems, cloud regimes, ocean circulation, and gravity-wave spectra emerge from universal equations and global parameters.
- **Unified Multi-Scale Framework & Identical Host–Child Dynamics**: Both superparameterized multi-decadal climate runs (`enable_superparam = true`) and direct cloud-resolving simulations (`enable_superparam = false`) execute within one codebase. The global host (parent) and embedded CRM (child) solve the exact same flux-form compressible nonhydrostatic Euler equations with selectable horizontal grids (`atmos_grid_mode = "ac"` Helmholtz-coupled A–C default, `"c"`, `"a"`), Charney–Phillips vertical staggering, RK3-HEVI integration, Zalesak FCT transport, and shared physics.
- **Automatic Resolution-Aware Scaling & Hardware Portability (Laptop to HPC)**: Resolution-dependent physical and numerical operators (subgrid LWC-variance microphysics, biharmonic hyperviscosity, divergence damping, Hallberg scale-aware GM90, Smagorinsky mixing, CFL substeps) scale automatically from active mesh geometry. Automatic accelerator dispatch (`cuda` → `mps` → `cpu`), **252 single-source fused Metal/CUDA kernels**, and Super-Block CUDA Graphs enable high throughput across Apple Silicon laptops, cloud GPUs, and supercomputing clusters (such as JAMSTEC ES4 A100s).
- **Open, Readable, Bilingual Scientific Software & Interactive Workbench**: Written in clean, type-annotated, literature-cited Python with zero gated datasets (including un-gated local `unsloth/gemma-4-E4B-it` auto-caching via `uv`), a single centralized 451-parameter (452-entry, 25-section) TOML registry, synchronized English/Japanese textbook documentation, and the interactive `AOBA Studio` Web GUI.

> **Official AOBA Portal, KaTeX Documentation Reader & Online ESM Textbook**: The official bilingual AOBA homepage at **[https://aoba-esm.dev](https://aoba-esm.dev)** hosts both the KaTeX-rendered Model Documentation Reader (**[https://aoba-esm.dev/docs/](https://aoba-esm.dev/docs/)** for `formulation` and technical specs in EN/JA) and the 15-chapter first-principles Japanese ESM textbook (*地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装*) at **[https://aoba-esm.dev/textbook/](https://aoba-esm.dev/textbook/)** (source: [docs/textbook/ESM_Textbook_AOBA.md](docs/textbook/ESM_Textbook_AOBA.md)).
> **Model Description Preprint**: A comprehensive technical description of AOBA is available as a preprint at **[https://doi.org/10.21203/rs.3.rs-12146859/v1](https://doi.org/10.21203/rs.3.rs-12146859/v1)**.
> **🤖 AI-Generated Disclosure & Feedback Welcome**: The **AOBA model itself** (entire Python codebase, all 252 fused Metal/CUDA GPU kernels, and mathematical formulation specifications), the **official website ([https://aoba-esm.dev](https://aoba-esm.dev))**, and the **15-chapter online ESM textbook** are **100% AI-generated**. Bug reports, equation or physics corrections, figure/documentation improvements, and feature requests are warmly welcomed via **[GitHub Issues](https://github.com/k1bb/aoba/issues)** and **[Pull Requests](https://github.com/k1bb/aoba/pulls)**.

## Core Design Principles

1. **Online Self-Distilling ML Acceleration (`OSSP`: CRM + Paired ICA Radiation + `SparseCRMPool` + Shadow Diagnostics)**:
   - **Teacher–Student Online Distillation (`src/aoba/crm_self_distill.py`)**: Executes the genuine 2D/3D nonhydrostatic CRM and full ICA/3D-TICA radiative transfer on a rotating stratified + high-epistemic-uncertainty cohort (`1 / crm_distill_stride`, with continuous convective-memory dwell and a 50% persistent anchor cohort) while two-head epistemic residual MLPs (`CRMSelfDistillNet`, `RadSelfDistillNet`, plus hurdle `LightningSelfDistillNet`) predict tendencies on the remaining columns and train continuously online from GPU-resident dual-zone replay buffers (50%/50% recency-ring and long-horizon Vitter reservoir capacity, with 75%/25% batch insertion).
   - **Exact Conservation & Subgrid Organization Coupling**: Uses strictly local, map-free thermodynamic profiles, SCVT-advected scalar convective organization memory *M*<sub>org</sub>, prognostic diurnal surface-buoyancy memory *M*<sub>B,slow</sub> (Mapes & Neale, 2011; Colin et al., 2019), and 16 periodic 2D/3D surface-heterogeneity and memory descriptors (Moran's *I*, patch length scale *L*<sub>patch</sub>, ρ(SHF, LHF); Patton et al., 2005). Continual-learning AdamW with selective 2D weight decay and adaptive LR prevents multi-year weight-norm drift, while fused GPU closure kernels enforce exact algebraic column water-mass, sensible/latent enthalpy, horizontal momentum, and per-subcolumn TOA–atmosphere–surface radiative energy closure to machine precision (Beucler et al., 2021), paired with a periodic `SubgridSpatialHead` for zero-mean cold-pool microclimate and gust-outflow coupling to MAML surface tiles.
   - **Teacher-Only `SparseCRMPool` & Prequential Shadow Diagnostics**: For large 3D CRMs with decoupled surface tiles (e.g., `64 × 16` `RCE_large`), `SparseCRMPool` allocates full 3D CRM state strictly on active teacher slots (`~0.15 GB` instead of `~37 GB`). Enabling `enable_distill_shadow_diag = true` evaluates both surrogates on active teacher columns strictly prior to each online gradient update, producing unbiased out-of-sample host-atmosphere and land-tile divergence metrics across abrupt forcing transitions.
   - **Measured Accelerator Throughput**: In the V3 production configuration (`AG6z64 + OG7z64`, Helmholtz A–C atmosphere to 90 km + embedded `24 × 24` `1.25 km` 3D CRM with 4-tile `2 × 2` MAML EEO land + Helmholtz B–C ocean at `ocean_stride = 6`, `FP16` fast acoustics, `chem_fct_stride = 2`, asynchronous OSSP teacher stream, `RRTMGP + 3D-TICA`, `six_class_2m`, prognostic O<sub>3</sub>/NO<sub>x</sub>, FlexPFT BGC/Fe/O<sub>2</sub>, EVP-ITD sea ice, C/N/fire, aerosols, and conservative water isotopes `enable_water_isotopes = true`; see [docs/performance.md](docs/performance.md)), AOBA achieves **`16.1 SYPD`** (`122.4 ms/step`) at `crm_distill_stride = 5121` and **`21.0 SYPD`** (`94.0 ms/step`) in fast mode (`stride = 10241`) on a single NVIDIA A100-40GB GPU, and **`2.75 SYPD`** (`718.7 ms/step`) / **`4.30 SYPD`** (`459.0 ms/step`) on an Apple M4 Pro Mac mini (48 GB). With the larger `40 × 40` 3D CRM, A100 delivers **`12.8 SYPD`** (`154.2 ms/step`); at eddy-resolving `AG8 + OG9` via asynchronous 2-GPU atmosphere–ocean splitting, throughput reaches **`~0.5 SYPD`** (`~0.3 SYPD` at 90 km 48L).

2. **Unified Compressible Nonhydrostatic Dynamics on Helmholtz A–C / C-Grids (SCVT Host + 2D/3D CRM)**:
   - **Global Host Core (`src/aoba/scvt_dynamics.py`)**: Solves 3D flux-form compressible nonhydrostatic Euler equations on a **Spherical Centroidal Voronoi Tessellation (SCVT)** mesh (`Glevel-4` to `Glevel-8+`) with selectable **Helmholtz-coupled A–C** (`atmos_grid_mode = "ac"`, suppressing pentagon vorticity noise while keeping C-grid dispersion), TRiSK C-grid, or collocated A-grid modes, **Charney–Phillips** vertical staggering (`nz = 32` to `64`, up to mesosphere-resolving `z_top = 90 km`), height-smoothed terrain-following coordinates (Klemp, 2011), RK3-HEVI implicit vertical acoustics, positive-definite Zalesak FCT advection, Lott & Miller (1997) subgrid orographic blocking/GWD, and map-free flow-dependent frontal/convective non-orographic GWD (`src/aoba/gravity_wave.py`; Ringler et al., 2008, 2010; Thuburn et al., 2009; Skamarock et al., 2012; Gassmann, 2013; Nishizawa et al., 2025).
   - **Embedded 3D/2D CRM & Turbulence Hierarchy (`src/aoba/crm.py`, `src/aoba/turbulence.py`)**: Embeds a periodic compressible C-grid/Charney–Phillips CRM in each host column (V3 default isotropic 3D **`24 × 24`** at `1.25 km`, configurable up to `40 × 40`, `64 × 16` `RCE_large`, or down to 2D curtains), coupled with implicit **MYNN Level 2.5** PBL turbulence (Nakanishi & Niino, 2009) and isotropic **Smagorinsky–Lilly** 3D SGS diffusion.

3. **Selectable Radiation (`four_band` / `ckd` / `ckd_hd` / `rrtmgp` + 3D-TICA) & Cloud Microphysics (`one_moment` / `two_moment` / `six_class_2m`)**:
   - **Radiative Transfer**: Four unified schemes under `rad_scheme`: analytical 4-band (`four_band`), 16-band 50 *g*-point Correlated-*k* (`ckd`), 111 *g*-point high-detail CKD (`ckd_hd`), and official 240 *g*-point HITRAN / MT\_CKD 4.1 **RRTMGP** (`rrtmgp`, 128 LW + 112 SW; Pincus et al., 2019), with optional 3D Tilted Independent Column Approximation (`enable_rad_3d_tica`; Várnai & Davies, 1999) and interactive aerosol/dust/cloud/O<sub>3</sub> radiative coupling.
   - **Cloud Microphysics & Selectable Lightning**: Three selectable schemes under `microphysics_scheme` — 1-moment mixed-phase (`one_moment`; Khairoutdinov & Randall, 2003), 2-moment cloud liquid/ice (`two_moment`), and full 6-class 2-moment (`six_class_2m`: vapor, cloud liquid/ice, rain, snow, graupel; Morrison et al., 2005; Seifert & Beheng, 2006) — with map-free natural sea-salt/sulfate/dust CCN & INP activation and selectable non-inductive lightning & LNO<sub>x</sub> (`lightning_scheme = "diagnostic"` in `src/aoba/lightning.py` or SCALE-LT-class `"explicit_bulk"` 5-species charge/Poisson/discharge in `src/aoba/lightning_explicit.py`; McCaul et al., 2009; Takahashi, 1978; Sato et al., 2019).

4. **PFT-Free Two-Leaf C<sub>3</sub>/C<sub>4</sub> EEO Biosphere, MAML Subgrid Land/Lakes, C/N Permafrost, Wildfire, & River Routing**:
   - **Autonomous EEO Vegetation & Thermal Acclimation (`src/aoba/biosphere.py`)**: Non-rectangular-hyperbola optimality photosynthesis (*V*<sub>cmax25</sub>, *J*<sub>max25</sub>, *V*<sub>pmax25</sub>, *R*<sub>25</sub>), three-pillar thermal acclimation (*T*<sub>growth</sub>, *T*<sub>home</sub>), closed-form sunlit/shaded two-leaf partitioning, discrete-crown clumping and optimal leaf orientation, climate-adapted soil-moisture optimality τ(*D*<sub>max</sub>), drought-bridging root-zone capacity *S*<sub>R</sub>, autonomous evergreen/deciduous habit *f*<sub>evg</sub> with winter frost damage, Lambert-*W*<sub>0</sub> prognostic LAI, and vascular canopy height *h*<sub>c</sub> coupled to analytical Roughness Sublayer (RSL) similarity (de Pury & Farquhar, 1997; Prentice et al., 2014; Smith et al., 2019; Scott & Smith, 2022; Wang et al., 2023; Schneider et al., 2025; Zhou et al., 2025).
   - **MAML Subgrid Orography, Dynamic Lakes, C/N Cycle, Wildfire, & Rivers**: Subgrid topographic microclimate downscaling and TOPMODEL wetlands (`src/aoba/maml_land_subgrid.py`), map-free dynamic lakes using `Earth2014` depression volume + 2-layer FLake thermodynamics (`src/aoba/lakes.py`), 5-layer freeze–thaw soil heat/Richards hydrology and snow aging/BC darkening (`src/aoba/surface.py`), coupled terrestrial C–N pools with 5-layer permafrost C/N and discrete MAML SPITFIRE wildfire (`src/aoba/land_carbon.py`), and Priority-Flood Voronoi river & solute routing (`src/aoba/river_routing.py`).

5. **Independent-Grid 3D z<sup>*</sup> FCT Voronoi OGCM, EVP-ITD Sea Ice, FlexPFT Marine BGC + O<sub>2</sub>/OMZ, Waves, & Offline Deep-Ocean Acceleration**:
   - **Selectable Ocean Core (`ocean_mode = "ogcm_3d"` / `"ekman_sw"` / `"prescribed_sst"` / `"ogcm_only"`)**: Supports independent fine Voronoi ocean grids (`ocean_glevel = 7` ~56 km, `ocean_nz = 64` stretched from 10 m top layer to 5,500 m over Earth2014 partial bottom steps) with selectable coastal-exact **Helmholtz-coupled B–C** momentum (`ocean_grid_mode = "bc"`, *W*<sub>e</sub>-adjoint dual-vertex Coriolis), exact z<sup>*</sup> free surface with 512-substep GFB barotropic solver, Zalesak FCT tracer advection, Roquet (2015) EOS, Hallberg (2013) scale-aware GM90 + rotated Redi isoneutral diffusion, Fox-Kemper submesoscale restratification, direct edge/vertex-shear KPP + internal-tide deep mixing, current-relative wind stress, surface wave coupling (`src/aoba/ocean_waves.py`), and C-grid Hollingsworth–Bernoulli divergence damping (`src/aoba/ocean_ogcm.py`), alongside the fast 1.5-layer Ekman–shallow-water core (`src/aoba/ocean_ekman.py`) and AMIP prescribed SST/sea-ice mode (`src/aoba/ocean_prescribed.py`).
   - **EVP-ITD Sea Ice, Enthalpy-Conserving Coupler, & 10-Tracer FlexPFT BGC**: 5-category ice thickness distribution (ITD) with Voronoi 24-subcycle elastic–viscous–plastic (EVP) rheology, Bitz–Lipscomb enthalpy thermodynamics, SNICAR snow, and melt ponds (`src/aoba/seaice_evp.py`), exact total water+ice enthalpy surface coupling (`src/aoba/ocean_coupler.py`), and 10-tracer FlexPFT marine biogeochemistry (including prognostic 3D dissolved Fe with ligand complexation and benthic supply) with OMIP/mocsy 2.0 carbonate chemistry, O<sub>2</sub>/OMZ and shelf benthic denitrification, and atmospheric dust-Fe / LNO<sub>x</sub> / riverine solute coupling (`src/aoba/ocean_bgc.py`).
   - **Self-Forced Offline OGCM Deep-Ocean Acceleration (`scripts/run_offline_ogcm_spinup.py`)**: Accelerates millennial deep-ocean thermohaline and BGC spin-up by cycling multi-year Phase-1 coupled atmospheric fluxes into the standalone 3D OGCM + FlexPFT BGC + EVP-ITD ice core (auto-stopping at `< 0.01 K/century` deep drift) before seamless Phase-3 coupled re-equilibration.

6. **Atmospheric Chemistry, High-Top Mesosphere, Natural Aerosols, Water Isotopes, Dynamic Ice Sheets, & Planetary Extensions**:
   - **Prognostic 3D Ozone, High-Top Mesosphere, & Natural Aerosols**: Four ozone modes (`rcemip`, `latitude_seasonal`, `climatology`, `prognostic` 3D Chapman + HO<sub>x</sub>/NO<sub>x</sub>/ClO<sub>x</sub>/PSC photochemistry + Brewer–Dobson transport; `src/aoba/ozone_chemistry.py`), automatic high-top mesosphere physics above 68 km (non-LTE CO<sub>2</sub>/UV radiation, molecular viscosity/diffusion, prognostic 3D NO<sub>x</sub> ↔ O<sub>3</sub> coupling, and noctilucent clouds; `src/aoba/mesosphere.py`), 4-species natural aerosols (sea salt, FlexPFT-coupled DMS/SO<sub>4</sub>, wildfire BC/OC, BVOC-SOA; `src/aoba/aerosols.py`), map-free mineral dust (`src/aoba/dust.py`), snow BC/dust darkening, and host-water-cycle-conservative stable water isotopes (H<sub>2</sub><sup>18</sup>O, HDO enabled by default via `enable_water_isotopes = true`; `src/aoba/water_isotopes.py`).
   - **Optional Emission-Driven, CMIP7 Forcing, Paleoclimate, & Exoplanet Switches**: Selectable CO<sub>2</sub> modes (`constant` / `scenario` / `1pct_co2` / `csv` / `prognostic` 3D transport), non-CO<sub>2</sub> WMGHG/EESC (`ghg_mode`), LUH2/LUH3 land use & irrigation (`enable_lulcc`), CEDS/CMIP7 anthropogenic aerosols & N deposition (`enable_anthro_aerosols`, `enable_anthro_ndep`), prognostic CH<sub>4</sub>/N<sub>2</sub>O (`src/aoba/trace_gas_cycle.py`), volcanic/solar forcing (`volcanic_mode`, `solar_mode`, including `cmip7_historical`; `src/aoba/volcanic_solar.py`), silicate weathering & Milankovitch orbital evolution (`src/aoba/planetary_geochem.py`), accelerated Glen-law SIA dynamic ice sheets (`src/aoba/icesheet.py`), and planetary presets (`earth`, `aquaplanet`, `snowball_earth`, `tidally_locked`, `trappist1e`, `mars_like`, `pangaea`; `src/aoba/planetary_presets.py`).

7. **Endogenous Socioeconomics & Local-Gemma National Governance (HESM)**:
   - **Conservation-Exact GPU Socioeconomic & Demographic Core (`src/aoba/socioecon.py`)**: Enabled via `enable_socioecon = true` (`false` preserves bit-exact physical ESM behavior), partitioning land cells into 1–32 contiguous nations via terrain- and carrying-capacity-weighted geodesic spherical *k*-means (Du et al., 1999). Couples three-cohort demographics and mass-conserving gravity migration, non-monotonic temperature and daily rainfall TFP level damages (Kalkuhl & Wenz, 2020; Kotz et al., 2022), wet-bulb labor supply limits (Sherwood & Huber, 2010), a five-channel public health index, river and unconfined-aquifer irrigation with MAML food-versus-biofuel cropland allocation, USGS geological hydrocarbon reserves with zero-sum fuel trade balances, Wright learning-curve six-source power capital (`coal`, `oil_gas`, `solar_pv` with desert albedo coupling, `wind`, `hydro`, `nuclear_firm`; Way et al., 2022), population/GDP/energy-weighted bargaining power *W*<sub>b</sub>(*t*) with continuous bilateral alignment and CBAM/tariff/spillover dynamics (Nordhaus, 2015), and machine-precision Π<sub>U</sub> simplex and C/N conservation projection (see [docs/formulation_hesm.md](docs/formulation_hesm.md)).
   - **Local-Gemma 4 National Governance (`src/aoba/llm_governance.py`)**: Offline local Gemma 4 (`unsloth/gemma-4-E4B-it`, auto-cached without external API keys, or deterministic `heuristic` rules) drives annual national policy decisions (`domestic_period_yr = 1` across 15 fiscal, tariff, welfare, environmental, six-source power, and land-use levers). Each cabinet carries continuous three-dimensional mandate weights (planning horizon, external openness, social redistribution), persistent multi-year policy journals and verified diagnostic archives, and voter approval feedback responding to inflation, employment, taxation, health, and disaster losses (Healy & Malhotra, 2009). Starting from unprimed macroeconomic and livelihood briefings, cabinets optionally invoke nine read-only domestic longitudinal, sectoral/physical, and foreign trade observatory tools and convene multi-round international summits (up to `cop_max_rounds` rounds with major-power priority ordering) on demand via `call_international_summit`, monitored live with national borders, urban lights, cabinet memos, and summit transcripts in `AOBA Studio`.

8. **252 Single-Source Fused Metal / CUDA Kernels, Planar AOBA-ARM / AOBA-ORM Modes, & Centralized 493-Parameter `AOBA Studio`**:
   - **Single-Source GPU Backend**: All **252 fused GPU kernels** across `kernels.py`, `kernels_ac_grid.py`, `kernels_extra.py`, `kernels_physics.py`, and `kernels_esm.py` execute natively on Apple Silicon (`mps` Metal shaders, retaining 0B-threadgroup `stage_fused_simd` CRM kernels) and NVIDIA GPUs (`cuda` via deterministic Metal→CUDA C++17 transpilation in `src/aoba/kernels_cuda.py`, 24 KB 1-wave SMEM CRM kernels, and Triton fusion), with automatic Super-Block CUDA Graph capture/replay (`src/aoba/runtime.py`), optional 2-GPU atmosphere–ocean split, and zero mid-step CPU–GPU synchronizations.
   - **Planar Hexagonal Voronoi `AOBA-ARM` Mode**: Setting `domain_mode = "planar_hex"` provides the doubly-periodic regional counterpart of AOBA's standard configuration on a degree-6 regular hexagonal Voronoi host (Wigner–Seitz equivalent of a 60°/120° diamond, with `planar_dx <= 0` automatically matched to the active `glevel` mean cell area, e.g., `dx_host = 119.91 km` and `3,837 km` width at `32 × 32`, `glevel = 6`, or `dx_host = 29.98 km` across `128 × 128 = 16,384` cells at `glevel = 8`). It runs AOBA's standard TRiSK-free Helmholtz-coupled A–C hybrid core (`atmos_grid_mode = "ac"`), 64-level 90 km column, `24 × 24` (`28 km` lid) 3D CRM with 3D TICA RRTMGP and 6-class 2M microphysics, non-orographic GWD, and OSSP with permanently pinned landmark hexagons (`pinned_teacher_ids`), packaged with prescribed RCE forcing (`o3_mode = "rcemip"`, `CO2 = 348 ppmv`, `SST = 300 K`) in [`config/presets/sp_rm_rce_32x32.toml`](config/presets/sp_rm_rce_32x32.toml) (`f = 0`), [`config/presets/sp_rm_tc_world_32x32.toml`](config/presets/sp_rm_tc_world_32x32.toml) (`20°N` rotating TC-world, `glevel = 6`), and [`config/presets/sp_rm_tc_world_g8_128x128.toml`](config/presets/sp_rm_tc_world_g8_128x128.toml) (`20°N` rotating TC-world, `glevel = 8`) with runner `scripts/run_sp_rm_rce.py`, plus the orthogonal two-layer `config/modes/` × `config/experiments/` catalog covering `AOBA-ESM`, `AOBA-HESM`, `AOBA-AESM`, `AOBA-HR`, `AOBA-EDU`, `AOBA-AGCRM`, `AOBA-ARM`, `AOBA-RCRM` (explicit regional cloud-resolving mode without OSSP; including `urban_island`), and `AOBA-ORM` (standalone B–C hybrid 3D ocean regional model with closed-basin beta-plane `double_gyre` and `double_gyre_hr` experiments), ScenarioMIP-CMIP7 (`vl`, `ln`, `l`, `ml`, `m`, `hl`, `h`, `*-ext`, `esm-*`), LUH3 urban land state, and optional MAML urban canopy / SLUCM-BEM (`enable_maml_urban`, `enable_hesm_urban`).
   - **Centralized Registry, Presets, & Diagnostics**: All **476 unique global parameters (477 TOML section entries across 25 sections)** live in [`config/aoba_default.toml`](config/aoba_default.toml) with 100% bilingual documentation (`src/aoba/param_docs.py`), **13 ready-to-run presets** in `config/presets/`, universal cross-grid restart remapping (`AG4 → AG6`, arbitrary `nz`/`ocean_glevel`, plus `--reset-ossp` for clean student re-warmup), optional mesospheric five-class TLE diagnostics (`src/aoba/red_sprites.py`), 30-class Köppen–Geiger diagnostics (`src/aoba/koppen.py`), CMIP7 Data Request v1.2 output (`src/aoba/cmip7_diag.py`), and the bilingual `AOBA Studio` Web workbench (`scripts/aoba_config_gui.py`).

9. **Single-Precision (`float32`) Design Rationale & Numerical Safeguards**:
   - **Why `float32`?**: Consumer/laptop GPUs (Apple Silicon `mps`, lacking native `float64`) and mainstream cloud GPUs severely restrict FP64 throughput; native `float32` doubles effective memory bandwidth across PDE solvers.
   - **Precision & Stability Safeguards**: (i) Increment/telescoping flux-difference implicit tridiagonal solvers for 3D ocean mixing and 5-layer soil heat/Richards hydrology; (ii) Neumaier–Kahan compensated summation (`_kahan_add`) for all large thermal, salinity, and terrestrial/marine carbon–nitrogen reservoirs; (iii) anomaly-form 3D ocean advection and `float64`-scaled carbonate/hydrostatic solves; (iv) exact total water+ice enthalpy surface–ocean coupling; (v) *C*<sup>∞</sup>-smooth Kalnay–Kanamitsu implicit surface–atmosphere conductance limiter (`src/aoba/surface.py`) preventing 2Δ*t* tall-canopy sensible-heat oscillations; (vi) resolution-aware C-grid Hollingsworth–Bernoulli divergence damping (`src/aoba/ocean_ogcm.py`); and (vii) exact `expm1`/`log1p`, Δτ → 0 Taylor forms, and overflow-free Lambert *W*<sub>0</sub>.

## Repository Structure

```text
aoba/
├── README.md                 # Project overview (English)
├── README_ja.md              # Project overview (Japanese)
├── config/
│   ├── aoba_default.toml     # Centralized 476-parameter (477-entry) TOML registry (25 sections)
│   └── presets/              # 13 ready-to-run experiment presets (CMIP7 DECK, AOBA-ARM, spin-up & paleoclimate)
├── docs/
│   ├── architecture.md       # System architecture & literature traceability (EN/JA)
│   ├── configurations.md     # Experiment presets, OSSP & GPU guidelines (EN/JA)
│   ├── development_history.md # Development history & human-agent workflow (EN)
│   ├── formulation.md        # Complete physical mathematical model description (EN/JA)
│   ├── formulation_hesm.md   # HESM socioeconomic & LLM governance formulation (EN/JA)
│   ├── performance.md        # 3D CRM RCE regime & coupled A100/M4 Pro throughput (EN/JA)
│   ├── roadmap.md            # Development roadmap (EN/JA)
│   ├── textbook/             # 15-chapter Japanese ESM textbook (https://aoba-esm.dev/textbook/) & 66 vector SVGs
│   └── assets/               # Icon & 9 schematic SVG diagrams
├── data/                     # Local Earth2014 topography/bathymetry & validation caches
├── src/
│   └── aoba/                 # PyTorch + 252 single-source Metal/CUDA kernels (71 Python modules)
├── tests/                    # 46 unit, conservation, kernel, HESM & OSSP test suites (CPU/MPS/CUDA)
├── scripts/                  # Coupled runners, offline OGCM accelerator, GUI & plotting tools
├── notebooks/                # Colab A100/H100 auto-resume notebook
└── pyproject.toml
```

## Quick Start

> For a 5-minute interactive walkthrough covering bootstrap, **AOBA Studio** (**EN / JA** toggle), laptop **Education Mode**, fast `glevel = 4` runs, and paper/paleoclimate presets, see **[TUTORIAL.md](TUTORIAL.md)** ([日本語版](TUTORIAL_ja.md)).

### Zero-Python Quick Launch with `uv` (macOS / Linux Recommended)

Even on machines without Python or PyTorch preinstalled, installing [`uv`](https://docs.astral.sh/uv/getting-started/installation/) (`brew install uv` or standalone binary) automatically provisions Python (3.11–3.14; e.g. `--python 3.12`), an isolated `.venv`, PyTorch, all dependencies, `Earth2014` topography/bathymetry, GPU autotuning, and verification tests before launching `AOBA Studio`.

```bash
# 1. All-in-one bootstrap (Python 3.12 + dependencies, Earth2014 grids, GPU autotune, verification & smoke tests)
uv run --python 3.12 setup_aoba.py

# 2. Launch interactive bilingual Web workbench (AOBA Studio; auto-detects browser language, or pass --lang en / --lang ja)
uv run --python 3.12 scripts/aoba_config_gui.py
```

### Running from an Existing Python (>= 3.11) Environment

```bash
# 1. All-in-one bootstrap (verifies dependencies, downloads Earth2014 grids, GPU autotune, core tests & smoke run)
python setup_aoba.py

# 2. Launch interactive bilingual Web workbench (AOBA Studio; pass --education for Education Mode)
python scripts/aoba_config_gui.py

# 3. Run coupled simulations via CLI (defaults to standard AG6+OG7 piControl in config/aoba_default.toml)
python -u scripts/run_aoba.py
python -u scripts/run_aoba.py --config config/presets/earth_g4z64_g7z64_all_esm_spinup.toml
python -u scripts/run_aoba.py --config config/presets/cmip7_deck_abrupt4xco2.toml
python -u scripts/run_aoba.py --config config/presets/paleo_g6z64_g7z64_all_esm_green_sahara_6ka.toml
# Optional: pass --reset-ossp when resuming from a checkpoint to clear OSSP student weights for clean re-warmup

# (Optional) Self-forced offline 3D OGCM + FlexPFT BGC + EVP-ITD deep-ocean spin-up acceleration
python -u scripts/run_offline_ogcm_spinup.py \
  --coupled-dir ~/aoba_outputs/<phase1_run> \
  --out-dir ~/aoba_outputs/<phase2_offline> \
  --years 1000 --stop-deep-drift 0.01

# (Optional) Editable package install or full 46-suite developer test run
pip install --no-build-isolation --no-deps -e .
pytest tests/
```

## Simulation Output Format

- **Native `Zarr v3` I/O**: All model history streams, CMIP7 diagnostics, restart checkpoints, and preprocessed mesh caches use **CF-1.11 / UGRID-1.0 Zarr v3 (`.zarr`)** (defaulting to `~/aoba_outputs`, configurable via `AOBA_OUTPUT_DIR`). NetCDF4 (`.nc`) conversion for external post-processing tools (`cdo`, Panoply) is provided by `scripts/zarr_to_netcdf.py`.

## Validation Benchmarks and Model Hierarchy

- **Single-Column RCE Testbed (`scripts/run_rce.py`)**: Single host column coupling an embedded 3D C-grid/Charney–Phillips HEVI CRM, MYNN 2.5 / RSL turbulence, selectable radiation, and Two-Leaf C<sub>3</sub>/C<sub>4</sub> EEO land / slab ocean (Wing et al., 2018).
- **Global Dynamical Core Benchmark (`scripts/run_held_suarez.py`)**: Global SCVT Voronoi C-grid (TRiSK) + Charney–Phillips HEVI nonhydrostatic host core with smoothed `Earth2014` topography and Held–Suarez verification (Held & Suarez, 1994).
- **OSSP Online Self-Distillation & Regime-Shift Shadow Benchmark**: Coupled `piControl` (284.3 ppmv) to `abrupt-4×CO2` (1137.2 ppmv) integrations tracking prequential host-atmosphere and land-tile shadow divergence (`enable_distill_shadow_diag = true`) alongside 30-class Köppen–Geiger climate-zone emergence (Beck et al., 2018, 2023).
- **Multi-Scale & Planetary Experiments**: Aquaplanet jet emergence, HighResMIP-class `AG6z64 + OG7z64` full-ESM coupled runs, Mid-Holocene Green Sahara / glacial cycles, and tidally locked exoplanet regimes.

## Official Portal, KaTeX Documentation Reader, Online ESM Textbook & Preprint

- **Official AOBA Model Homepage**: **[https://aoba-esm.dev](https://aoba-esm.dev)** (Bilingual EN/JA)
- **KaTeX Model Documentation Reader**: Browse `formulation`, `formulation_hesm`, `architecture`, `configurations`, `performance`, and tutorials with full math rendering at **[https://aoba-esm.dev/docs/](https://aoba-esm.dev/docs/)**.
- **Online ESM Textbook**: The 15-chapter first-principles Japanese textbook *地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装* is hosted at **[https://aoba-esm.dev/textbook/](https://aoba-esm.dev/textbook/)** (source: [docs/textbook/ESM_Textbook_AOBA.md](docs/textbook/ESM_Textbook_AOBA.md)).
- **Model Description Preprint**: Technical formulation and validation benchmarks for AOBA are described in the preprint: **[https://doi.org/10.21203/rs.3.rs-12146859/v1](https://doi.org/10.21203/rs.3.rs-12146859/v1)**.

```bibtex
@article{Hashimoto2026AOBA,
  title   = {AOBA: Ab initio Ocean--Biosphere--Atmosphere Earth System Model},
  author  = {Hashimoto, Keiichi},
  year    = {2026},
  doi     = {10.21203/rs.3.rs-12146859/v1},
  url     = {https://doi.org/10.21203/rs.3.rs-12146859/v1}
}
```

## AI-Generated Provenance & Feedback via GitHub

The **AOBA model** (Python codebase, fused Metal/CUDA GPU kernels, and mathematical formulation documents), the **official website ([https://aoba-esm.dev](https://aoba-esm.dev))**, and the **online ESM textbook ([https://aoba-esm.dev/textbook/](https://aoba-esm.dev/textbook/))** are entirely AI-generated.

Community feedback—including bug reports, equation or physics corrections, figure/documentation improvements, and feature requests—is warmly welcomed through **[GitHub Issues](https://github.com/k1bb/aoba/issues)** and **[Pull Requests](https://github.com/k1bb/aoba/pulls)** (as well as the built-in feedback tray inside the online textbook).

For architectural invariants, GPU performance and CUDA Graph guidelines, numerical safeguards, and the test suite guide, see **[CONTRIBUTING.md](CONTRIBUTING.md)** ([日本語](CONTRIBUTING_ja.md)) and **[AGENTS.md](AGENTS.md)**.

## License

MIT License. Copyright (c) 2026 Keiichi Hashimoto.
