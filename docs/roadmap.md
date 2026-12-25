# AOBA Development Roadmap

> **Language**: English | [日本語 (roadmap_ja.md)](roadmap_ja.md)

This document summarizes the architecture and verification gates of **AOBA** (**A**b initio **O**cean–**B**iosphere–**A**tmosphere Human–Earth System Model) across `v3.2.0` and `v3.3+` (Sections 1–5), defines the flagship physical ESM experimental program for post-bias-correction science integrations (Section 6), and specifies the AOBA-driven offline moist LES / `1.25 km` CRM twin evaluation of MYNN Level-4 closure approximations and the master length scale $L_M$ (Section 7).

### Implemented Baseline (`v3.2.0` Core & `v3.3+` Themes A–H Modules)

The `v3.2.0` physical–biogeochemical and baseline `HESM` components—including `AG6z64 + OG7z64` production coupling, hydraulic canopy/xylem physiology with `SoilGrids` 5-layer soil texture, 2-GPU asynchronous `AG8 + OG9` atmosphere–ocean splitting, and the two-layer Human–Earth System Model (`HESM`)—are implemented (see [docs/formulation.md](formulation.md), [docs/formulation_hesm.md](formulation_hesm.md), and [docs/performance.md](performance.md)). In `v3.3+`, the eight extension suites (**Themes A–H**, Phases I–IV) across `ocean_bgc.py`, `land_carbon.py`, `biosphere.py`, `marine_fish.py`, `terrestrial_fauna.py`, `icesheet.py`, `icebergs.py`, `aerosols.py`, `urban_canopy.py`, `maml_land_subgrid.py`, `lulcc_forcing.py`, `river_routing.py`, `socioecon.py`, and `llm_governance.py` are implemented behind opt-in TOML flags (default `false`), preserving bit-exact baseline parity when disabled while awaiting full coupled calibration and observational benchmarking under Section 5:
- **Coupled Physical–Biogeochemical ESM Core**: Unified SCVT Helmholtz A–C nonhydrostatic atmosphere up to 90 km (`AG6z64` default) with embedded `24 × 24` / `40 × 40` (`1.25 km`) 3D CRM and zero-pretraining Online Surrogate Superparameterization (`OSSP`), 252 single-source fused Metal/CUDA kernels (`16.1–21.0 SYPD` on 1 NVIDIA A100-40GB; `2.75–4.30 SYPD` on Apple M4 Pro 48 GB), `RRTMGP + 3D-TICA`, 6-class 2-moment microphysics + explicit 3D lightning, prognostic $\mathrm{O}_3$/$\mathrm{NO}_x$, 64-layer $z^*$ FCT `OG7z64` B–C ocean, EVP-ITD sea ice, dynamic SIA ice sheets, `FlexPFT` marine BGC (`Fe`, $\mathrm{O}_2$/OMZ, `MOCSY` carbonate), PFT-free `EEO` land biosphere (Darcy-pipe hydraulics, xylem cavitation, C/N/`SPITFIRE` fire, 4-tile `MAML` land/lakes, Priority-Flood Voronoi rivers), natural/anthropogenic mass aerosols, dust, conservative water isotopes, and CMIP7 Zarr v3 output.
- **Two-Layer `HESM v3.2.0` Core (`src/aoba/socioecon.py`, `src/aoba/llm_governance.py`)**: Conservation-exact PyTorch socioeconomic core (map-free geodesic barrier $k$-means nations with `K = 12` default, 3-cohort aging & gravity migration, 4 non-retracted physical/TFP-level/capital-depreciation climate damage channels, 6-source power grid with Wright learning curves & finite fossil reserves, KKT bounded-simplex projection $\Pi_{\mathcal{U}}$) coupled to pre-discovery de-primed local `Gemma 4` national cabinets (`9` read-only `ESM_OBSERVATORY_TOOLS`, annual domestic policy cycle, voter-approval turnover $V_b < 0.42$, and on-demand asymmetric-power `CBAM` / `SAI` summits).

---

## 1. Architectural Invariants & Four-Phase Implementation Schedule (Themes A–H)

Building directly on the `v3.2.0` foundation, eight next-generation extension suites (**Themes A–H**, synthesized from 62 primary reference formulations) close the remaining structural gaps across marine and terrestrial microbial ecology, upper-trophic fauna, cryosphere–ocean cavities, modal aerosol aging, MAML urban canopy physics and endogenous urbanization, human water resources, and bilateral resource/trade geopolitics.

All eight themes enforce four architectural invariants across `src/aoba/`:
1. **Bit-Exact Feature-Flag Parity**: Every extension is gated by an independent `[aoba]` TOML switch (defaulting to `false` until validated) so baseline `v3.2.0` physical ESM and HESM trajectories remain bit-identical when disabled.
2. **Machine-Precision Multi-Element Closure**: Every biological, hydrological, urban-energetic, or economic flux conserves total carbon ($\mathrm{C}$), nitrogen ($\mathrm{N}$), phosphorus ($\mathrm{P}$, when `enable_land_phosphorus = true`), dissolved oxygen ($\mathrm{O}_2$), total alkalinity ($\mathrm{Alk}$), freshwater mass ($\mathrm{H}_2\mathrm{O}$), and enthalpy (including anthropogenic waste heat $Q_F$) via Kahan-compensated `float32` GPU accumulators (`*_comp` fields) audited by `CPU float64` step reductions (`.detach().cpu().to(torch.float64)` on Apple Silicon MPS).
3. **Map-Free Ab Initio Emergence**: Preserving AOBA's EEO philosophy, no static species range maps, prescribed PFT polygons, urban boundary shapefiles, or country polygons are required in endogenous mode; microbial functional guilds, `AM`/`ECM` mycorrhizal forest boundaries, pelagic/demersal fish size spectra, wild herbivore densities, valley-floor metropolitan settlements, and `200 nm` geodesic Exclusive Economic Zones (`EEZ`s) emerge autonomously from climate, substrate stoichiometry, ocean hydrography, bathymetry, and SCVT geometry.
4. **Bottom-Up Dependency Execution (Phases I → IV)**: Because upper-trophic consumers, urban-canopy feedbacks, resource extraction, and diplomatic negotiations depend on lower-trophic substrate stoichiometry and physical boundary fluxes, development proceeds across four sequential phases:

| Phase | Themes | Target Modules (`src/aoba/`) | New Prognostic State Tensors | Est. GPU Cost (`AG6+OG7`) |
|---|---|---|---|---:|
| **Phase I**<br>*(Microbial & Stoichiometric Foundations)* | **Theme G** (Marine DOM & Microbes)<br>**Theme F** (Soil Microbes & `AM`/`ECM`)<br>**Theme E.1** (Terrestrial `C–N–P`) | `ocean_bgc.py`<br>`land_carbon.py`<br>`biosphere.py` | `doc_sl`, `don_sl`, `dop_sl`, `doc_sr`, `don_sr`, `nh4`, `no2`, `b_het_l`, `b_het_sl`, `b_aoa`, `b_nob` (`(N_o, N_z)`); `c/n_mic_r`, `c/n_mic_k`, `c/n_som_p/c/a`, `f_ecm`, `p_leaf/wood/root`, `p_sol/lab/sec/occ` (`(N_c,)`) | `+5–8%` *(3D ocean FCT tracers)* |
| **Phase II**<br>*(Upper Trophic, Ice Cavities, Modal Aerosols & MAML Urban Physics)* | **Theme A-eco** (Fish & Pellets)<br>**Theme B-wild** (Wild Fauna–Fire)<br>**Theme E.2** (`PICO` + Icebergs)<br>**Theme E.3** (`MAM4` Aerosols)<br>**Theme H-phys / H-bc** (MAML Urban Canopy & Boundary Mode) | `marine_fish.py` *(new)*<br>`terrestrial_fauna.py` *(new)*<br>`icesheet.py`, `icebergs.py` *(new)*<br>`aerosols.py`, `microphysics.py`<br>`maml_land_subgrid.py`, `lulcc_forcing.py`, `surface.py`, `turbulence.py` | `fish_spec` (`(N_o, 3, N_m)`), `benthic_det` (`(N_o,)`); `fauna_mass`, `fauna_fat` (`(N_c, 4)`); `berg_mass_10` (`(N_o, 10)`); 4-mode aerosol `num_m`, `q_spec_m` (`(N_c, N_z, 4)`); `f_urban_cell`, `f_urban_prev`, `c_bldg_wood`, `w_urb_puddle` (`(N_c,)`), sparse `t_roof/wall/road` (`(N_urb,)`) | `+9.5–14%` *(4-mode 3D atmos FCT + `<1.1%` sparse urban)* |
| **Phase III**<br>*(Endogenous Urbanization, Extraction, Water & Trade Core)* | **Theme A-econ** (Fleet Effort)<br>**Theme B-live** (Livestock $\mathrm{CH}_4$)<br>**Theme C** (Aquifers & Dams)<br>**Theme D** (Gravity Trade & Minerals)<br>**Theme H-econ** (HESM Urbanization, $Q_F$ & Urban Heat/Flood) | `marine_fish.py`, `socioecon.py`<br>`trace_gas_cycle.py`<br>`river_routing.py`, `surface.py` | `fish_effort` (`(N_o, 3)`); `livestock_rum`, `livestock_mono` (`(N_c,)`); `w_gw_ren`, `w_gw_nonren`, `res_storage` (`(N_c,)`); `trade_share_ks` (`(4, K, K)`), `mineral_res/stock` (`(K, 5)`); `f_urban_target`, `q_anthro_cell`, `twb_urban_max` (`(N_c,)`) | `< 1.7%` *(2D / $\mathcal{O}(K^2)$ tensors)* |
| **Phase IV**<br>*(Multilateral Resource/Urban Governance & OSSP)* | **Themes A, B, C, D, H** coupled to Layer-2 `Gemma 4` + `OSSP` online student tracking | `llm_governance.py`<br>`crm_self_distill.py`<br>`cmip7_diag.py` | Extended `NationalPolicyLevers` (+11 resource/trade/urban levers) & +6 read-only `ESM_OBSERVATORY_TOOLS` | `~0%` *(annual / summit cadence)* |

---

## 2. Phase I — Microbial Loops & Stoichiometric Nutrient Foundations (Themes G, F, E.1)

### 2.1 Theme G — Marine Microbial Loop Expansion: Non-Redfield DOM, Heterotrophic Prokaryotes & Two-Step Nitrification (`src/aoba/ocean_bgc.py`)

#### Literature Critique & Structural Motivation
`OceanBGCState` currently tracks `no3`, `phy`, `zoo`, `det_n`, `det_c`, `dic`, `alk`, `fe`, and `o2`, routing non-sinking exudation and sloppy feeding directly back to inorganic nutrients and treating nitrification implicitly. Primary literature synthesis identifies three essential upgrades:
1. **Advective Non-Redfield DOM Export**: Marine DOM holds `~662 PgC` (`>200×` marine biomass; Hansell, 2013), and subduction of semi-labile (`SLDOM`, $\tau \approx 0.5\text{--}1.5\text{ yr}$) and semi-refractory (`SRDOM`, $\tau \approx 15\text{--}20\text{ yr}$) fractions drives `~20–25%` of total organic carbon export below `100 m` (Letscher et al., 2015). Because microbial exoenzymes and euphotic photobleaching cleave $\mathrm{P}$ and $\mathrm{N}$ preferentially over $\mathrm{C}$ ($\tau_{\mathrm{DOP}} < \tau_{\mathrm{DON}} < \tau_{\mathrm{DOC}}$; Letscher & Moore, 2015), carbon-enriched DOM exports carbon to the interior without stripping euphotic nitrogen—requiring separate `DOC` and `DON` (`DOP`) tracers.
2. **Ecological Control of Surface DOC Storage ("Slow Copiotrophs")**: First-order abiotic decay cannot explain why semi-labile/recalcitrant DOC accumulates in warm stratified surface waters yet remineralizes in the upper mesopelagic. Combining global amplicon transects (`P16N/S`) with trait-based modeling, Zakem et al. (2025) demonstrated that intense microzooplankton grazing excludes slow-growing recalcitrant-DOC consumers from the sunlit surface; these **"slow copiotrophs"** (`SAR324` and `SAR202` functional guilds) persist in the mesopelagic once total community grazing subsides, whereas surface waters transition poleward from high-affinity labile-DOM oligotrophs (`SAR11`) to fast copiotrophs (`Flavobacteriales`).
3. **Two-Step Nitrification (`AOA`/`NOB`), Primary Nitrite Maximum (`PNM`) & $\mathrm{N}_2\mathrm{O}$**: Splitting dissolved inorganic N into $\mathrm{NH}_4^+$, $\mathrm{NO}_2^-$, and $\mathrm{NO}_3^-$ with explicit Ammonia-Oxidizing Archaea (`AOA`: $\mathrm{NH}_4^+ \to \mathrm{NO}_2^-$) and Nitrite-Oxidizing Bacteria (`NOB`: $\mathrm{NO}_2^- \to \mathrm{NO}_3^-$) reproduces the ubiquitous Primary Nitrite Maximum (`10–1000 nmol L⁻¹` at the base of the euphotic zone) via differential subsistence concentrations $R^*_{ij} = K_{ij} L_i / (y_{ij} V^{\max}_{ij} - L_i)$ and light/iron constraints (Zakem et al., 2018), while mechanistically closing hypoxic nitrifier $\mathrm{N}_2\mathrm{O}$ yield (Azam et al., 1983; Aumont et al., 2015).

#### Implementation Specification
- **Prognostic 3D FCT Tensors (`(N_o, N_z)` + Kahan `*_comp`)**: Add `nh4`, `no2` (alongside `no3`), decoupled `doc_sl`, `don_sl` (`dop_sl`), and `doc_sr`, `don_sr` (keeping `~40 µmol C kg⁻¹` ultra-refractory `RDOC` diagnostic to avoid 40,000-yr spin-up drift; Hansell, 2013), plus four prokaryotic guilds (with an analytical quasi-steady sub-step mode for accelerated offline `OG7` spin-up): surface labile-DOM heterotrophs $B_{\mathrm{het,L}}$, mesopelagic `SLDOM`/`SRDOM` slow copiotrophs $B_{\mathrm{het,SL}}$ subject to shared microzooplankton grazing exclusion (Zakem et al., 2025), and chemoautotrophic $B_{\mathrm{AOA}}$, $B_{\mathrm{NOB}}$ (Zakem et al., 2018).
- **Kinetics & Alkalinity/$\mathrm{O}_2$ Closure**: Partition phytoplankton exudation and zooplankton sloppy feeding (Azam et al., 1983; Aumont et al., 2015) into labile uptake + `SLDOM` + high-$\mathrm{C:N}$ (`~15–22`) `SRDOM` with PAR-driven UV photobleaching (`Letscher et al., 2015`). Assimilated DOC builds bacterial biomass ($\mathrm{C:N}_B \approx 5.5$) with temperature-dependent efficiency $\mathrm{BGE}(T) = \mathrm{BGE}_0 / [1 + \gamma_B \exp(E_r/k_B T_0 - E_r/k_B T)]$, respiring $1-\mathrm{BGE}$ to `dic` (consuming `o2`), exchanging net N with `nh4`, enforcing exact alkalinity balance ($\Delta\mathrm{Alk} = +\Delta\mathrm{NH}_4^+ - \Delta\mathrm{NO}_2^- - \Delta\mathrm{NO}_3^-$), and coupling low-$\mathrm{O}_2$ `AOA` $\mathrm{N}_2\mathrm{O}$ yield to `TraceGasCycleState.n2o_emis_ocean_tgn_yr`.

---

### 2.2 Theme F — Trait-Based Soil Microbial Communities (`MIMICS-CN`) & Autonomous `AM`/`ECM` Mycorrhizal Economy (`FUN 2.0`) (`src/aoba/land_carbon.py`, `biosphere.py`)

#### Literature Critique & Synergy with AOBA's EEO Land Surface
`LandCarbonState` currently uses three linear first-order SOM pools (`c_lit_fast`, `c_lit_slow`, `c_soil`) with implicit microbes and zero carbon cost for plant N uptake. Integrating eight soil-ecology papers aligns belowground biogeochemistry with AOBA's PFT-free EEO design:
1. **Necromass Mineral Stabilization (`MEMS`) & $r/K$ Microbial Stoichiometry (`MIMICS-CN`)**: High-`CUE` microbial processing of labile litter produces necromass that binds onto clay/silt surfaces as stable Mineral-Associated Organic Matter (`MAOM`; Cotrufo et al., 2013). `MIMICS-CN v1.0` (Wieder et al., 2014, 2015; Kyker-Snowman et al., 2020) resolves fast bacterial copiotrophs ($\mathrm{MIC}_r$, $\mathrm{C:N}_r = 6$, high $V_{\max}$, lower `CUE`) and slow fungal oligotrophs ($\mathrm{MIC}_K$, $\mathrm{C:N}_K = 10$, lignocellulose affinity, higher `CUE`) via temperature-sensitive reverse Michaelis–Menten kinetics, density-dependent mortality ($\tau_{\mathrm{mic}} \propto \mathrm{MIC}^{\beta}$ preventing unrealistic oscillations), $\mathrm{NUE} = 0.85$, and overflow respiration.
2. **Rhizosphere Priming vs. `SoilGrids` Clay Protection (`CORPSE`)**: Elevated-$\mathrm{CO}_2$ root exudation accelerates unprotected SOM decay ("priming", offsetting `40–50%` of naive SOC gains in some forests) while building necromass `MAOM` (Sulman et al., 2014)—directly leveraging AOBA's existing 5-layer `SurfaceState.soil_clay` and `soil_sand` fields with zero new external datasets.
3. **Autonomous `AM` vs. `ECM` Mycorrhizal Economy (`MANE` & `FUN 2.0`)**: Mycorrhizae consume `5–20%` of NPP and supply up to `50%` of plant N (Phillips et al., 2013; Brzostek et al., 2014), driving a sharp climate-controlled global bifurcation between inorganic-cycling Arbuscular Mycorrhizal (`AM`) forests and organic-mining Ectomycorrhizal (`ECM`) forests (Steidinger et al., 2019).

#### Implementation Specification
- **Prognostic Pools in `LandCarbonState` (`(N_c,)` + Kahan `*_comp`)**: Under `enable_explicit_soil_microbes = true`, replace passive first-order pools with paired C & N pools for metabolic/structural litter (`LIT_m`, `LIT_s`), bacterial/fungal guilds (`MIC_r`, `MIC_K`), `soil_clay`-protected physical SOM (`SOM_p` / `MAOM`), chemically recalcitrant SOM (`SOM_c`), and available SOM (`SOM_a`), closed stoichiometrically with `n_min` and overflow `rh_kgc_m2s` (`Kyker-Snowman et al., 2020`).
- **PFT-Free `FUN 2.0` Parallel-Resistance Allocation in `biosphere.py`**: Introduce prognostic local `ECM` symbiosis share $f_{\mathrm{ECM}} \in [0, 1]$ (`BiosphereState.f_ecm`) and compute integrated plant N-acquisition carbon cost $\mathcal{C}_{\mathrm{acq}}$ ($\mathrm{kg\,C\,kg\,N^{-1}}$; Brzostek et al., 2014):
  $$\frac{1}{\mathcal{C}_{\mathrm{acq}}} = \frac{1 - f_{\mathrm{ECM}}}{R_{\mathrm{AM}}(N_{\mathrm{min}})} + \frac{f_{\mathrm{ECM}}}{R_{\mathrm{ECM}}(N_{\mathrm{SOM}_c}, N_{\mathrm{min}})} + \frac{1}{R_{\mathrm{root}}(N_{\mathrm{min}}, C_{\mathrm{root}})} + \frac{1}{R_{\mathrm{resorb}}(N_{\mathrm{leaf}})} + \frac{1}{R_{\mathrm{BNF}}(T_{\mathrm{soil}})}$$
  Deduct $\Delta C_{\mathrm{myc}} = \mathcal{C}_{\mathrm{acq}} F_{\mathrm{N,uptake}}$ from `npp_kgc_m2s` into rhizosphere exudation / `SOM_a` priming (`Sulman et al., 2014`) while `ECM` exoenzymes mine organic N directly from `SOM_c`, and evolve $f_{\mathrm{ECM}}$ down $-\partial \mathcal{C}_{\mathrm{acq}} / \partial f_{\mathrm{ECM}}$ ($\tau_{\mathrm{sym}} \approx 5\text{ yr}$) so `AM`–`ECM` forest biogeography emerges *ab initio* (`Steidinger et al., 2019`).

---

### 2.3 Theme E.1 — Terrestrial Phosphorus (`C–N–P`) Cycle & Tropical Foliar Co-Limitation (`src/aoba/land_carbon.py`, `biosphere.py`)

- **Literature Basis (`Wang et al., 2010`; `Yang et al., 2014`)**: On deeply weathered tropical Oxisols/Ultisols, rock-derived phosphorus rather than nitrogen constrains primary productivity and $4\times\mathrm{CO}_2$ carbon storage. `CASA-CNP` (Wang et al., 2010) and `CLM-CNP` (Yang et al., 2014) show that tropical $\mathrm{CO}_2$ fertilization critically depends on **phosphatase biochemical mineralization** of organic P and **desorption of secondary mineral P**.
- **Implementation**: Add vegetation P (`p_leaf`, `p_wood`, `p_root`), litter/microbial/SOM organic P, and four geochemical P pools (`p_sol` in fast Langmuir equilibrium $P_{\mathrm{lab}} = S_{\max}(\text{clay})\,P_{\mathrm{sol}} / (K_s + P_{\mathrm{sol}})$ with `p_lab`, secondary Fe/Al-oxide `p_sec`, occluded `p_occ`, plus lithologic weathering from `planetary_geochem.py` and mineral dust P deposition). Add a parallel P-acquisition resistance branch and phosphatase mineralization flux inside `FUN 2.0`, and constrain EEO photosynthetic electron transport ($J_{\max,25} / V_{c\max,25}$) by foliar $\mathrm{N:P}$ stoichiometry in `biosphere.py`.

---

## 3. Phase II — Upper-Trophic Ecosystems, Sub-Ice-Shelf Cavities, Modal Aerosols & MAML Urban Canopy Physics (Themes A-eco, B-wild, E.2, E.3, H-phys, H-bc)

### 3.1 Theme A (Ecological & BGC Core) — Hybrid `BOATSv2 × FEISTY` Fish Size Spectra, Metabolic $\mathrm{O}_2$ Index & Fecal-Pellet Pump (`src/aoba/marine_fish.py`, `ocean_bgc.py`)

- **Pelagic vs. Demersal Pathways (`Carozza et al., 2016, 2017`; `Petrik et al., 2019, 2020`; `Guiet et al., 2024`)**: Construct `src/aoba/marine_fish.py` integrating three McKendrick–von Foerster continuous size spectra $f_k(m, t)$ ($k \in \{\text{forage pelagic}, \text{large pelagic}, \text{demersal}\}$, $N_m = 25$ log-mass bins spanning $10\text{ g}\text{--}100\text{ kg}$):
  $$\frac{\partial f_k}{\partial t} = -\frac{\partial (\gamma_k f_k)}{\partial m} + \frac{\gamma_k f_k}{m} - \Lambda_k f_k - h_k(m, t)$$
  Following `FEISTY` (Petrik et al., 2019, 2020) and `BOATSv2` (Guiet et al., 2024), drive pelagic guilds from euphotic `OceanBGCState` plankton production (including `fe_sfc` HNLC iron-scope limitation) and drive demersal fish from bottom-reaching `det_c`/`det_n` feeding a prognostic 2D benthic invertebrate reservoir $B_{\mathrm{benth}}$ (`(N_o,)`), adopting Monte-Carlo-constrained allometry ($b \approx 0.65$, trophic efficiency $\alpha \approx 0.15$, $\beta \approx 5000$) and asymmetric van 't Hoff–Arrhenius activation energies where natural mortality warms faster than growth ($\omega_{a,\lambda} \approx 0.47\text{ eV} > \omega_{a,A} \approx 0.41\text{ eV}$; Carozza et al., 2017).
- **Aerobic Habitat Compression (`Deutsch et al., 2015`)**: Modulate growth scope and recruitment directly with 3D `OceanBGCState.o2` partial pressure and temperature via the Metabolic Index $\Phi = A_o m^{-\epsilon} p\mathrm{O}_2 / \exp(-E_o / k_B T)$, capturing synergistic warming + `OMZ` habitat loss.
- **Fast-Sinking Fish Fecal Pellets (`Bianchi et al., 2021`)**: Route unassimilated fish consumption into a rapidly sinking pellet channel ($w_{\mathrm{pellet}} \approx 200\text{ m d}^{-1}$, driving `~10%` of pre-industrial biological carbon export and deep $\mathrm{O}_2$ consumption; Bianchi et al., 2021) while returning fish respiration stoichiometrically to `dic`/`nh4` and consuming `o2`.

---

### 3.2 Theme B (Wild Fauna Core) — Eulerian Allometric Animal Guilds & Grazer–`SPITFIRE` Pyrome Competition (`src/aoba/terrestrial_fauna.py`, `land_carbon.py`)

- **Deterministic GPU Guild Formulation (`Harfoot et al., 2014`; `Brown et al., 2004`; `Pachzelt et al., 2013, 2015`)**: Rather than stochastic individual-agent Monte Carlo (`Madingley`; Harfoot et al., 2014), which breaks CUDA-Graph determinism, combine Metabolic Theory of Ecology ($I = i_0 M^{3/4} e^{-E/k_B T}$; Brown et al., 2004) with the deterministic Illius–O'Connor fat-depot physiology of `Pachzelt et al. (2013, 2015)`. Track structural biomass $B_g$ and fat reserve $F_g$ (`(N_c, 4)`) on `f_nat_cell` across four functional guilds (`endotherm grazer`, `endotherm browser`, `endotherm carnivore`, `ectotherm consumer`) with seasonal forage digestibility, fat-conditioned recruitment/starvation, Holling Type-II carnivore predation, and SCVT neighbor diffusive migration.
- **Grazer–Fire Consumer Crossover (`Archibald & Hempson, 2016`; `Pachzelt et al., 2015`)**: Herbivore consumption of live grass (`c_leaf`) and surface litter directly depletes `SPITFIRE` herbaceous fuel (`LandCarbonState.fire_accum`), reproducing the continental rainfall/fertility transition between grazer-dominated arid/fertile savannas and fire-dominated mesic/infertile pyromes while recycling dung, urine, and carcasses stoichiometrically into `LIT_m`, `SOM_a`, and `n_min`.

---

### 3.3 Themes E.2 & E.3 — `PICO` Sub-Ice-Shelf Cavities + Interactive Icebergs & `MAM4` Modal Aerosols

- **`PICO` Cavity Overturning & 10-Class Icebergs (`Reese et al., 2018`; `Martin & Adcroft, 2010`; `src/aoba/icesheet.py`, `icebergs.py`, `ocean_ogcm.py`)**:
  - Couple `IceSheetState` floating shelf margins to a 5-box `PICO` overturning solver (`Reese et al., 2018`) driven by bottom-layer `OG7` density contrast $q = C(\rho_{\star} - \rho_1)$ ($C \approx 10^6\text{ m}^6\text{ s}^{-1}\text{ kg}^{-1}$) and pressure-dependent freezing temperature $T_f(S_k, p_k) = a S_k + b - c p_k$, capturing cold-cavity refreezing (`~0.1 m yr⁻¹`) and warm Circumpolar Deep Water grounding-line melt (`~16 m yr⁻¹`) without 3D vertical cavity remeshing.
  - Route SIA calving fluxes into 10 size classes of interactive drifting icebergs (`Martin & Adcroft, 2010`) advected under ocean, wind, `SeaIceEVPState`, and `OceanWaveState` forces, exchanging latent heat and freshwater via basal turbulent melt $M_b$, buoyant sidewall convection $M_v$, and wave erosion $M_e$.
- **Four-Mode Two-Moment Aerosols (`MAM4`; `Liu et al., 2012, 2016`; `src/aoba/aerosols.py`, `microphysics.py`)**:
  - Upgrade externally mixed mass aerosols to 4 fixed-$\sigma_g$ lognormal modes predicting number $N_m$ and internal species masses $q_{m,s}$: **Accumulation** ($\sigma_g=1.8$), **Aitken** ($\sigma_g=1.6$), **Coarse dust/sea-salt** ($\sigma_g=1.8$), and **Hydrophobic Primary Carbon** (`BC`/`POA`, $\sigma_g=1.8$). Include $\mathrm{H}_2\mathrm{SO}_4$ nucleation, condensation, Brownian coagulation, **8-monolayer sulfate/SOA coating aging** of Mode-4 `BC`/`POA` into hydrophilic Mode 1 (`Liu et al., 2016`), Köhler CCN activation, sulfate-aged dust `INP` ice nucleation, and snow `bc_snow`/`dust_snow` deposition.

---

### 3.4 Theme H (Physical MAML Subgrid & Boundary-Condition Core) — Cropland-Analogous 5-Component MAML Urban Canopy, Exogenous `LUH2`/`LCZ` Forcing & `plane-AOBA` Urban Island (`src/aoba/maml_land_subgrid.py`, `lulcc_forcing.py`, `surface.py`, `turbulence.py`, `land_carbon.py`, `river_routing.py`, `crm.py`)

- **Cropland-Analogous 5-Component Land Simplex & Rank-1 Valley-Floor Water-Filling (`Lin et al., 2023`; `Lawrence et al., 2019`)**:
  - Extend `project_maml_land_simplex_np` from 4 components (`crop, pasture, nat, lake`) to the exact 5-component simplex $f_{\mathrm{urban}} + f_{\mathrm{crop}} + f_{\mathrm{pasture}} + f_{\mathrm{nat}} + f_{\mathrm{lake}} = 1$ gated by `enable_maml_urban`. Generalize AOBA's deterministic elevation-ranked water-filling partition from the lowest subgrid elevation (`Rank 1`: alluvial plains, river deltas, coastal basins) upward in the sequence `Wetland` $\to$ **`Urban`** $\to$ `Irrigated Crop` $\to$ `Rainfed Crop` $\to$ `Pasture` $\to$ `Natural EEO`, preserving the cropland invariant of **at most one mixed frontier sub-tile per transition** while keeping interior urban sub-tiles pure ($f_{\mathrm{urb},m} = 1$).
  - Map `crm_sfc_tiles` concentrically from the embedded 3D CRM (`24 × 24` / `40 × 40`, `1.25 km`) domain center outward so periodic lateral CRM boundaries do not split urban heat-island plumes, and concentrate cell-mean anthropogenic heat $Q_{F,i}$ (`Flanner, 2009`) and `MAM4` Mode-4 urban primary carbon emissions onto urban CRM columns via $w_{\mathrm{urb},m} = f_{\mathrm{urb},m} / \max(f_{\mathrm{urban},i}, 10^{-6})$.
- **Two-Tier Canyon/SLUCM Energetics, Bluff-Body RSL Roughness, Impervious Runoff & Structural Timber Carbon (`Masson, 2000`; `Kusaka et al., 2001`; `Macdonald et al., 1998`; `Kanda et al., 2007`; `De Ridder, 2010`; `Salamanca et al., 2010`; `Oleson & Feddema, 2020`; `Churkina et al., 2020`)**:
  - *Tier 1 (Default Continuous Canyon Trait Blending)*: Partition each urban sub-tile into built impervious canyon fraction $f_{\mathrm{built},m} = \gamma_{\mathrm{imp}} f_{\mathrm{urb},m}$ and urban green-space fraction $(1-\gamma_{\mathrm{imp}})f_{\mathrm{urb},m}$ (where existing EEO park/street-tree transpiration operates natively). Evaluate analytical multi-reflection street-canyon shortwave albedo $\alpha_{\mathrm{canyon}}$ and effective longwave emissivity $\varepsilon_{\mathrm{canyon}}$ from canyon aspect ratio $H/W$ and sky-view factor $\psi_{\mathrm{sky}} = \sqrt{1 + (H/W)^2} - H/W$ (`Masson, 2000`; `Kusaka et al., 2001`), and blend concrete/asphalt thermal conductivity and volumetric heat capacity ($\kappa_{\mathrm{urb}}, C_{\mathrm{urb}}$) into the 5-layer Thomas ground heat solver to reproduce nocturnal storage-heat hysteresis.
  - *Tier 2 (`urban_canopy_mode = "slucm_bem"`)*: Extract active urban sub-tiles ($f_{\mathrm{urb},m} > 0$) via `torch.index_select` ($\mathcal{O}(N_{\mathrm{urb}})$ sparse execution with zero overhead on rural/ocean cells) to solve explicit 3-facet (`roof`, `wall`, `road`) radiative/turbulent energy balances (`Kusaka et al., 2001`; `Oleson et al., 2013`; `Oleson & Feddema, 2020`) coupled to an indoor Building Energy Model (`BEM`; `Salamanca et al., 2010`).
  - *Morphometric/Thermal Roughness, Impervious Hydrology & Timber Sink*: Diagnose morphometric momentum roughness $z_{0m}$ and zero-plane displacement $d$ from building height $H_{\mathrm{bld}}$, plan-area index $\lambda_p$, and frontal-area index $\lambda_f$ (`Macdonald et al., 1998`), coupled to bluff-body Reynolds-dependent thermal roughness $\ln(z_{0m}/z_{0h}) = 1.29\,\mathrm{Re}_*^{0.25} - 2.0$ (`Kanda et al., 2007`) and `De Ridder (2010)` RSL stability functions. Bypass soil infiltration on impervious fraction $f_{\mathrm{imp},m}$ directly into `q_overland` while maintaining a thin pavement puddle reservoir ($W_{\mathrm{puddle}} \le 1.5\text{ mm}$; `Kusaka et al., 2001`) for post-storm evaporative cooling. Mirror `f_crop_prev` clearing carbon accounting in `lulcc_clearing_flux` (`LandCarbonState.f_urban_prev`), routing a structural timber fraction of cleared/harvested wood into a long-lived urban building carbon pool `c_bldg_wood` ($\tau_{\mathrm{bldg}} \approx 50\text{ yr}$; `Churkina et al., 2020`).
- **Exogenous Boundary-Condition Mode (`lulcc_forcing.py`) & Standalone `plane-AOBA` Urban Island (`domain_mode = "planar_hex"`)**:
  - *Global Historical/SSP & Gridded `LCZ` Boundary Forcing*: Replicate the dual cropland boundary pipeline for urban land: (i) `"cmip7"` regional aggregate `urban_mkm2` in `assets/lulcc_cmip7.csv` (`HYDE 3.2`, `Klein Goldewijk et al., 2017`; `LUH2`, `Hurtt et al., 2020`; SSP projections, `Gao & O'Neill, 2020`) downscaled map-free via topographic flatness $\times$ coastal/major-river-confluence suitability weights, and (ii) `"custom"` 2D gridded `.npz` prescribing `f_urban` plus optional `WUDAPT` Local Climate Zone (`LCZ 1–10`; `Stewart & Oke, 2012`; `Demuzere et al., 2022`) morphology (`h_bld_m`, `h_over_w`, `lambda_p`) and prescribed `Flanner (2009)` $Q_F(t)$.
  - *Standalone `plane-AOBA` Regional Urban Mode (`planar_surface = "urban_island"`)*: Extend `domain_mode = "planar_hex"` (`1.25 km` hexagonal C-grid) with radially or custom-zoned metropolitan `LCZ` cores surrounded by rural vegetation/coastlines and peripheral lateral relaxation sponge nudging to prevent periodic wrap-around self-heating. *(Explicit Non-Goal: building-resolving Urban LES at $\Delta x \sim 2\text{--}10\text{ m}$ with immersed-boundary buildings and turbulent inflow recycling is excluded by design.)*

---

## 4. Phase III & Phase IV — Endogenous Urbanization, Resource Extraction, Water, Trade & `Gemma 4` Diplomacy (Themes A-econ, B-live, C, D, H-econ, H-gov)

### 4.1 EEZ / High-Seas Bioeconomic Fisheries & Transboundary Stock Diplomacy (`src/aoba/marine_fish.py`, `socioecon.py`, `llm_governance.py`)

- **Fleet Bioeconomics (`Carozza et al., 2017`; `Galbraith et al., 2017`; `Guiet et al., 2024`)**: Map `OG7` ocean cells within `200 nm` geodesic distance of coastal SCVT land cells to nation $b$'s `EEZ_b` and the remainder to the High Seas commons, evolving local fishing effort $E_k(\mathbf{x}, t)$ (`W m⁻²`) via profit-driven fleet entry/exit with distance-from-coast and depth-dependent effort costs $c_k(\mathbf{x})$ (`Guiet et al., 2024`; open-access critical biomass threshold $F^{\mathrm{crit}}_k = c_k / (p_k q_k)$). Transfer harvested fish $\mathrm{C}$ and $\mathrm{N}$ into `SocioEconState` national food supply and return post-consumption wastewater $\mathrm{N}$ via `river_routing.py`.
- **`MSY` Management vs. Subsidies & Moving Stocks (`Scherrer & Galbraith, 2020`; `Pinsky et al., 2018`)**: Add `fishery_msy_reg_strength` (enforcing MSY TAC/effort caps), `fishery_subsidy_rate`, and multilateral `high_seas_moratorium_vote` to `NationalPolicyLevers`, confronting `Gemma 4` cabinets with poleward cross-`EEZ` stock redistributions under ocean warming (`Pinsky et al., 2018`).

### 4.2 Endogenous HESM Livestock Sector, Feed Conversion & $\mathrm{CH}_4$ Closure (`src/aoba/terrestrial_fauna.py`, `socioecon.py`, `trace_gas_cycle.py`)

- **Dietary Transition & Exact Feed-to-Manure Closure (`Wolf et al., 2017`; `Chang et al., 2021`)**: Drive national animal-protein demand from per-capita income (`gdp_cell / population`), split across **ruminants** (grazing `f_pasture_cell` + roughage) and **monogastrics** (grain/soy concentrates deducted from `ag_yield_cell`). Enforce strict carbon/nitrogen balance across Dry Matter Intake (`Wolf et al., 2017`: $F_{\mathrm{DMI,C}} = F_{\mathrm{product,C}} + F_{\mathrm{resp,CO_2}} + F_{\mathrm{enteric,CH_4}} + F_{\mathrm{manure,CH_4}} + F_{\mathrm{manure\to soil,C}}$), coupling income/R&D-driven feed-conversion efficiency improvements (`Chang et al., 2021`) and `livestock_methane_abate_rate` directly to prognostic `TraceGasCycleState.ch4_ppmv` and `n2o_emis_land_tgn_yr`.

### 4.3 Deep Groundwater Aquifers, Environmental Flow Limits, Reservoir Operations & Hydropolitics (`src/aoba/river_routing.py`, `surface.py`, `socioecon.py`, `llm_governance.py`)

- **Renewable vs. Fossil Aquifers & Environmental Flow Limits (`Hanasaki et al., 2018`; `Wada et al., 2014`; `de Graaf et al., 2019`)**: Split subsurface water into baseflow-coupled renewable groundwater $W_{\mathrm{gw,ren}}$ and isolated non-renewable deep fossil aquifers $W_{\mathrm{gw,nonren}}$ (`Hanasaki et al., 2018`), separating irrigation, industrial/cooling, and municipal withdrawals into consumptive evapotranspiration vs. return flows (`Wada et al., 2014`). Enforce the **`de Graaf et al. (2019)` environmental flow threshold** $Q_{\mathrm{base}} = k_{\mathrm{bf}} \max(0, W_{\mathrm{gw,ren}} - W_{\mathrm{crit,stream}})$ where water-table drawdown flips gaining streams into losing streams and escalates pumping electricity cost long before physical aquifer exhaustion.
- **Purpose-Specific Dams & Transboundary Scarcity Regimes (`Hanasaki et al., 2006`; `Munia et al., 2018`)**: Implement `Hanasaki et al. (2006)` storage/inflow ($c_i = C_{\mathrm{res},i}/I_{\mathrm{ann},i}$) monthly release rules for irrigation vs. hydropower/flood dams on major Voronoi river nodes (dynamically feeding `SocioEconState` `hydro` capacity factors), and classify cross-border edges (`nation_id[i] != nation_id[downstream_idx[i]]`) into the **`Munia et al. (2018)` `NNN / SNN / SNS / SSS` upstream-dependency typology** for `Gemma 4` upstream–downstream water negotiations.

### 4.4 Multi-Sector General-Equilibrium Bilateral Trade & Critical Mineral Bottlenecks (`src/aoba/socioecon.py`, `llm_governance.py`)

- **$\mathcal{O}(K^2)$ Ricardian / Structural Gravity Core (`Eaton & Kortum, 2002`; `Anderson & van Wincoop, 2003`)**: Resolve four traded sectors $s \in \{\text{food}, \text{fossil\_fuels}, \text{clean\_ind}, \text{crit\_minerals}\}$ across all $K \times K$ nation pairs (`< 0.1 ms/yr` at `K = 12`):
  $$\pi_{ni}^{(s)} = \frac{T_i^{(s)}\,\left[c_i^{(s)}\,d_{ni}^{(s)}\,\left(1 + \tau_{ni}^{(s)}\right)\right]^{-\theta_s}}{\sum_{m=1}^{K} T_m^{(s)}\,\left[c_m^{(s)}\,d_{nm}^{(s)}\,\left(1 + \tau_{nm}^{(s)}\right)\right]^{-\theta_s}}, \qquad P_n^{(s)} = \gamma_s \left(\sum_{m=1}^{K} T_m^{(s)}\,\left[c_m^{(s)}\,d_{nm}^{(s)}\,\left(1 + \tau_{nm}^{(s)}\right)\right]^{-\theta_s}\right)^{-1/\theta_s}$$
  with fixed-point inward/outward **Multilateral Resistance** normalization (`Anderson & van Wincoop, 2003`) across geodesic transport costs $d_{ni}^{(s)}$ and bilateral/bloc/`CBAM` tariffs $\tau_{ni}^{(s)}$.
- **Food-Shock Trade Buffer vs. Export Bans (`Janssens et al., 2020`)**: Couple regional EEO crop, livestock, and fishery shocks into $T_i^{(\mathrm{food})} \to P_n^{(\mathrm{food})} \to \text{nation\_food\_inflation}$, capturing open-trade hunger buffering versus panic-driven `food_export_ban_rate` famine amplification and voter turnover ($V_b < 0.42$).
- **Critical Mineral Reserve, Trade & Recycling Bottlenecks (`Shi et al., 2025`)**: Track reserves, annual mining capacity, in-use urban-mine stocks, and end-of-life recycling recovery ($\rho_{\mathrm{recyc},b}$) for five critical mineral classes (`Cu`, `Li`, `Ni`, `Co`, `REE`). Enforce stoichiometric mineral requirements $\sum_g \mu_{m,g}\,\Delta K_{b,g}$ on new `solar_pv`, `wind`, and grid-storage deployments (`Shi et al., 2025`), generating endogenous mineral scarcity cost premiums above Wright learning curves and incentivizing `mineral_recycling_invest_rate` and resource-alliance diplomacy in `llm_governance.py`.

### 4.5 Theme H (Endogenous Socioeconomic & Governance Core) — Urban Scaling, Peri-Urban Cropland Displacement, HVAC Waste-Heat Closure & Urban Wet-Bulb Governance (`src/aoba/socioecon.py`, `llm_governance.py`)

- **Population–Capital Urban Scaling & Infrastructure Persistence Hysteresis (`Bettencourt, 2013`; `Gao & O'Neill, 2020`; `Krugman, 1991`; `Jones & O'Neill, 2016`)**: Under `lulcc_forcing = "hesm"`, diagnose target urban built-up area $A_{\mathrm{urb},i}^*$ in cell $i$ from sublinear urban agglomeration scaling ($\beta_P \approx 0.75\text{--}0.85$; `Bettencourt, 2013`), per-capita physical capital intensity $K_i/P_i$ (`Gao & O'Neill, 2020`), and national compactness zoning $u_{\mathrm{compact},b} \in [0, 1]$:
  $$A_{\mathrm{urb},i}^* = a_0 \, P_i^{\beta_P} \left[1 + \eta_K \left(\frac{K_i / P_i}{k_0}\right)^{\beta_K}\right] \left(1 - \xi_{\mathrm{zone}}\, u_{\mathrm{compact},b}\right)$$
  Evolve prognostic $f_{\mathrm{urban},i}$ toward $A_{\mathrm{urb},i}^* / A_{\mathrm{land},i}$ with asymmetric relaxation ($\tau_{\mathrm{urb}} \approx 10\text{ yr}$ expansion vs. $\tau_{\mathrm{deurb}} \approx 80\text{ yr}$ abandonment decay) capturing physical lock-in of paved/built infrastructure, then project jointly with endogenous cropland and pasture allocations onto the 5-component simplex `project_maml_land_simplex_np`.
- **Peri-Urban Prime Cropland Displacement, Endogenous $Q_F$ & Urban Wet-Bulb/Flood Damages (`Bren d'Amour et al., 2017`; `Flanner, 2009`; `Salamanca et al., 2010`; `Sherwood & Huber, 2010`; `Tuholske et al., 2021`; `Zhao et al., 2021`)**:
  - *Rank-1 Valley-Floor Cropland Squeeze*: Because both `Urban` and `Irrigated/Rainfed Cropland` occupy Rank-1 alluvial plains, urban expansion preferentially displaces high-productivity cropland (`Bren d'Amour et al., 2017`), tightening `ag_yield_cell` and propagating endogenously into Theme D food-trade prices $P_n^{(\mathrm{food})}$.
  - *Thermodynamic Closure of Power-Grid & HVAC Waste Heat $Q_F$*: Route local primary energy dissipation from HESM's 6-source power grid plus `BEM` space-cooling/heating electricity and outdoor-condenser waste heat ($\mathrm{COP}(T_{\mathrm{can}})$-coupled; `Salamanca et al., 2010`) into cell anthropogenic heat flux $Q_{F,i}(t)$ concentrated onto `f_urban` MAML sub-tiles (`Flanner, 2009`).
  - *Urban-Tile Wet-Bulb Stress & Flash-Flood Capital Depreciation*: Drive urban labor-productivity loss and heat-mortality risk from **urban-tile-specific canopy wet-bulb temperature** $T_{\mathrm{wb,urb}}$ and `WBGT > 30 °C` person-day exposure (`Tuholske et al., 2021`; `Zhao et al., 2021`; `Sherwood & Huber, 2010`) rather than grid-mean temperature, while coupling impervious `f_imp` flash-flood peak runoff into capital depreciation $\delta_{\mathrm{clim},i}(t)$ and municipal water withdrawals into Theme C (`river_routing.py`).
- **Layer-2 `Gemma 4` Urban Policy Levers & `OSSP` Student Tracking (`llm_governance.py`, `crm_self_distill.py`)**: Add `urban_compactness_zoning` (prime-cropland preservation vs. urban congestion cost), `urban_cool_roof_frac` (high-albedo roofs + rooftop `solar_pv` co-deployment cutting $T_{\mathrm{wb,urb}}$ and peak AC demand), and `timber_construction_mandate` (diverting construction into the `c_bldg_wood` structural carbon sink; `Churkina et al., 2020`) to `NationalPolicyLevers`, add `query_urban_heat_and_flood_risk` to `ESM_OBSERVATORY_TOOLS`, and verify `OSSP` online student tracking of urban-breeze convergence and downwind convective rainfall anomalies.

---

## 5. Verification Gates & Coupled HESM Benchmark Experiments

Each phase must clear three quantitative verification gates before promotion to `config/aoba_default.toml`:
1. **Multi-Element Conservation & Flag-Off Bit-Parity Gate (`tests/`)**: Extend AOBA's 46 automated test suites on CPU, Apple Silicon MPS, and NVIDIA CUDA to verify `< 10⁻¹²` relative drift in global $\mathrm{C}$ (including `c_bldg_wood` urban clearing transfers), $\mathrm{N}$, $\mathrm{P}$, $\mathrm{O}_2$, $\mathrm{Alk}$, $\mathrm{H}_2\mathrm{O}$ (including impervious `w_urb_puddle` and overland runoff), and surface-to-atmosphere enthalpy (including `SLUCM`/`BEM` storage heat and $Q_F$) across coupled trophic/harvest/urban/trade transfers, plus bit-exact parity when extension flags (`enable_maml_urban`, etc.) are `false`.
2. **Observational Biogeography, Urban Climate & Historical Resource Benchmarks**: Validate `SLDOM`/`SRDOM` and `PNM` vertical sections against `Hansell`/`GLODAP`/`WOA23`; autonomous `AM`–`ECM` forest boundaries and soil `MAOM` fractions against `Steidinger (2019)` and `LIDET`; diurnal urban heat-island hysteresis, canyon storage heat, and extreme-heat exposure against `WUDAPT` (`Demuzere et al., 2022`), `Tuholske et al. (2021)`, and `plane-AOBA` `urban_island` sea-breeze/downwind-precipitation benchmarks; LME peak fish catches and high-seas effort against `SAUP` / `RAM Legacy`; regulated river seasonal hydrographs against `GRDC`; and historical livestock $\mathrm{CH}_4$ and mineral extraction intensities.
3. **Single-GPU Coupled Geopolitical Counterfactuals (`AG6z64 + OG7z64 + HESM`)**: Run paired ensemble experiments (`Gemma 4` vs. deterministic `"heuristic"` governance) contrasting (a) free agricultural/mineral trade vs. fragmented tariff/export-ban blocs under regional drought shocks, (b) `MSY`-regulated vs. subsidy-driven fisheries under ocean warming and `OMZ` expansion, (c) primary-mining-bottlenecked vs. circular-recycling clean-energy transitions, and (d) sprawled fossil-AC urbanization vs. compact cool-roof and mass-timber city transitions under compound urban wet-bulb heatwaves and peri-urban cropland competition.

---

## 6. Flagship Physical ESM Experiment Plan: Tropical Pacific Warming Pattern Controversy and the Mid-Pliocene Puzzle (PlioMIP2 Factor Separation)

### 6.1 Motivation and Research Questions

#### 6.1.1 The Pattern Effect and Eastern Pacific Trend Discrepancy

As demonstrated by Roe and Baker (2007), bounding the upper tail of equilibrium climate sensitivity (ECS) from bottom-up combinations of individual process feedbacks is mathematically difficult. IPCC AR6 narrowed the assessed uncertainty range by combining historical observations with paleoclimate constraints, relying on the pattern-effect assumption that recent observed cooling or delayed warming in the eastern equatorial Pacific and Southern Ocean (a La Niña-like trend) is transient and will eventually transition toward an El Niño-like pattern that increases effective climate sensitivity.

However, the true tropical Pacific response to greenhouse warming remains contested between two competing hypotheses:

- **Transient Shift Hypothesis (Watanabe et al., 2024)**: On multi-decadal timescales, the ocean thermostat and remote cooling from the Southern Ocean yield a La Niña-like pattern, but as upwelled waters warm toward quasi-equilibrium, thermodynamic and low-cloud feedbacks dominate and shift the Pacific toward an El Niño-like state.
- **Intrinsic La Niña-like Hypothesis (Kohyama et al., 2017; Kang et al., 2026)**: The El Niño-like response in coarse-resolution CMIP models stems from systematic biases in convection, stratocumulus decks, and the equatorial cold tongue. With realistic nonlinear ENSO rectification (the nonlinear ENSO warming suppression, or NEWS, mechanism) and coupled mesoscale/boundary-layer processes, a La Niña-like pattern can persist into quasi-equilibrium.

#### 6.1.2 The Mid-Pliocene Puzzle

The strongest paleoclimate challenge to the intrinsic La Niña-like hypothesis is the Mid-Pliocene (approximately $3.2\ \mathrm{Ma}$), when atmospheric $\mathrm{CO}_2$ was comparable to modern levels (about $400\ \mathrm{ppmv}$) and climate had equilibrated over tens of millennia, yet marine proxy records indicate a substantially reduced zonal sea-surface temperature (SST) gradient (a more El Niño-like mean state).

If a single Earth system model—with fixed physical equations and parameters—can simultaneously demonstrate that:

1. pure $\mathrm{CO}_2$ forcing ($280 \to 400\ \mathrm{ppmv}$) produces a La Niña-like response (or preserves the zonal SST gradient), and
2. applying Mid-Pliocene paleogeography and ice-sheet retreat shifts the response into an El Niño-like reduced zonal gradient,

then the apparent contradiction between a La Niña-like modern greenhouse response and an El Niño-like Mid-Pliocene climate can be resolved within a unified physical framework.

### 6.2 Structural Advantages of AOBA-ESM

Conventional CMIP-class models applied to PlioMIP2 typically depend on empirical parameterizations calibrated to present-day climate and prescribed paleo-vegetation (PFT) maps, introducing extrapolation bias and circularity. AOBA-ESM executes all experiments solely by replacing physical boundary conditions, without modifying code or tuning constants:

- **Autonomous Vegetation Response (EEO)**: Without prescribed paleo-PFT maps, photosynthesis, stomatal conductance, leaf area index, and canopy height respond from first principles to $\mathrm{CO}_2$ and deglaciation-induced high-latitude warming, generating endogenous boreal-forest expansion with associated albedo and evapotranspiration feedbacks.
- **Regime-Adaptive Online Convection (OSSP)**: Unlike offline machine-learning surrogates frozen to modern climate, Online Surrogate Superparameterization adapts continuously via online self-distillation to warmer, moister atmospheric regimes and altered land–sea distributions.
- **Asymmetric Resolution for Throughput and Gateway Fidelity**: Pairing a `glevel-6` atmosphere ($\Delta x \approx 120\ \mathrm{km}$) with a `glevel-7` ocean ($\Delta x \approx 60\ \mathrm{km}$) enables multi-century quasi-equilibrium spin-ups while resolving equatorial Kelvin and Rossby waves, equatorial upwelling, and edge-level opening and closure of the Bering Strait and Canadian Arctic Archipelago (CAA).

### 6.3 Experimental Design (PlioMIP2 Factor Separation)

Following the PlioMIP2 protocol (Haywood et al., 2016) for MIS KM5c ($3.205\ \mathrm{Ma}$), three core experiments and one optional linearity test are planned. Orbital parameters and non-$\mathrm{CO}_2$ trace gases ($\mathrm{CH}_4$, $\mathrm{N}_2\mathrm{O}$) are held identical to `E280` (piControl) across all integrations, consistent with the near-modern orbital configuration of MIS KM5c:

```mermaid
flowchart LR
    E280["E280 (280 ppmv, Modern Geo/Ice)"] -->|"Pure CO2: 280 -> 400 ppmv"| E400["E400 (400 ppmv, Modern Geo/Ice)"]
    E400 -->|"PRISM4 Geo/Ice + EEO shift"| EoI400["EoI400 (400 ppmv, PRISM4 Geo/Ice)"]
    E280 -.->|"Optional linearity check (PRISM4 Geo/Ice)"| EoI280["EoI280 (280 ppmv, PRISM4 Geo/Ice)"]
    EoI280 -.->|"CO2 under Pliocene Geo"| EoI400
```

| Experiment ID | Role | $\mathrm{CO}_2$ | Topography and Land–Sea Mask (Gateways) | Ice Sheets | Vegetation | Integration Length |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `E280` | Pre-industrial control (`piControl`) | $280\ \mathrm{ppmv}$ | Modern (Bering Strait and CAA open) | Modern | Autonomous EEO | $300\text{--}500\ \mathrm{yr}$ post-spinup |
| `E400` | Pure $\mathrm{CO}_2$ increase | $400\ \mathrm{ppmv}$ | Modern (identical to `E280`) | Modern | Autonomous EEO | $300\text{--}500\ \mathrm{yr}$ branched from `E280` |
| `EoI400` | Mid-Pliocene full (`midPliocene-eoi400`) | $400\ \mathrm{ppmv}$ | PRISM4 (Bering Strait and CAA closed; subaerial Hudson Bay) | PRISM4 (most of Greenland and WAIS removed) | Autonomous EEO | $500\text{--}1000\ \mathrm{yr}$ incl. spinup |
| `EoI280` *(optional)* | Paleogeography and ice-sheet isolation | $280\ \mathrm{ppmv}$ | PRISM4 | PRISM4 | Autonomous EEO | $300\ \mathrm{yr}$ |

For any climate diagnostic $X$, the factor separation decomposes the pure radiative, paleogeographic, total Mid-Pliocene, and nonlinear interaction responses as:

$$
\begin{aligned}
\Delta X_{\mathrm{CO_2}} &= X(\mathrm{E400}) - X(\mathrm{E280}), \\
\Delta X_{\mathrm{OG+IS}} &= X(\mathrm{EoI400}) - X(\mathrm{E400}), \\
\Delta X_{\mathrm{Plio}} &= X(\mathrm{EoI400}) - X(\mathrm{E280}), \\
\Delta X_{\mathrm{nonlin}} &= \left[X(\mathrm{EoI400}) - X(\mathrm{E400})\right] - \left[X(\mathrm{EoI280}) - X(\mathrm{E280})\right],
\end{aligned}
$$

where $\Delta X_{\mathrm{CO_2}}$ isolates the pure $\mathrm{CO}_2$ forcing under modern geography, $\Delta X_{\mathrm{OG+IS}}$ measures the combined effect of PRISM4 paleogeography, ice-sheet retreat, and endogenous EEO vegetation shifts, $\Delta X_{\mathrm{Plio}}$ is the total Mid-Pliocene anomaly evaluated against proxy syntheses, and $\Delta X_{\mathrm{nonlin}}$ tests additivity when `EoI280` is executed.

### 6.4 Boundary-Condition Generation and Verification Checklist

When remapping the USGS PRISM4 dataset ($1^\circ \times 1^\circ$) onto the AOBA SCVT meshes (`glevel-6` atmosphere, `glevel-7` ocean), four pre-flight checks are required:

1. **Velocity-Point Strait Connectivity and Closure**: Verify on `glevel-7` that in `E280` and `E400` the Bering Strait remains open at both scalar cell centers and edge/vertex velocity points so Pacific–Arctic throughflow is unobstructed; in `EoI400`, verify that both the Bering Strait and CAA channels are fully land-masked with zero leakage transport. Confirm that the Isthmus of Panama is closed in all runs and that the Indonesian Throughflow and Sunda Shelf bathymetry match protocol geometry.
2. **Deglaciated Land Initialization (`EoI400`)**: Assign physically consistent bare-soil texture, depth, and initial albedo to newly exposed Greenland and West Antarctic Ice Sheet (WAIS) land cells so EEO vegetation can colonize naturally. Apply hydrostatic initial surface-pressure adjustment to `glevel-6` atmospheric columns experiencing multi-kilometer surface elevation drops to prevent startup shock.
3. **Asymmetric `AG6`–`OG7` Coastal Flux Conservation**: Confirm conservative air–sea flux remapping and consistent fractional coastal tile (`24x24` microsurface) handling over modified land–sea masks such as Hudson Bay and closed Arctic gateways.
4. **Ocean Initialization and Equilibrium Monitoring**: Because stronger North Atlantic Deep Water formation and AMOC intensification commonly occur in `EoI400`, monitor global-mean TOA radiation imbalance ($N_{\mathrm{TOA}}$) drift and upper-$500\ \mathrm{m}$ equatorial Pacific thermocline temperature until quasi-steady state is achieved.

### 6.5 Primary Diagnostics and Metrics

Diagnostics are evaluated separately over a transient window (Years $1\text{--}50$ after branching) and a quasi-equilibrium window (final $100\ \mathrm{yr}$ mean).

#### 6.5.1 Tropical Pacific Zonal Gradient and Coupled Dynamics

The zonal SST contrast between the western Pacific warm pool ($\mathrm{WP}$: $5^\circ\mathrm{S}\text{--}5^\circ\mathrm{N},\ 140^\circ\mathrm{E}\text{--}170^\circ\mathrm{E}$) and the eastern equatorial Pacific cold tongue ($\mathrm{EP}$: $5^\circ\mathrm{S}\text{--}5^\circ\mathrm{N},\ 150^\circ\mathrm{W}\text{--}90^\circ\mathrm{W}$) is defined as:

$$
\Delta\mathrm{SST}_{\mathrm{W-E}} = \overline{\mathrm{SST}}_{\mathrm{WP}} - \overline{\mathrm{SST}}_{\mathrm{EP}},
$$

where overbars denote area-weighted spatial means; positive anomalies $\delta(\Delta\mathrm{SST}_{\mathrm{W-E}}) > 0$ indicate a La Niña-like strengthening and negative anomalies $\delta(\Delta\mathrm{SST}_{\mathrm{W-E}}) < 0$ indicate an El Niño-like weakening. Supporting coupled diagnostics include equatorial zonal wind stress $\tau_x$, east–west sea-level pressure gradient $\Delta\mathrm{SLP}_{\mathrm{EP-WP}}$, $500\ \mathrm{hPa}$ vertical pressure velocity $\omega_{500}$, and equatorial ($2^\circ\mathrm{S}\text{--}2^\circ\mathrm{N}$) $20\ ^\circ\mathrm{C}$ isotherm depth $Z_{20}$ and upwelling velocity $w$.

#### 6.5.2 ENSO Nonlinearity and Rectification (NEWS Mechanism)

Standard deviation, extreme El Niño event frequency, nonlinear rectification contributions to the mean zonal SST gradient, and third-moment skewness are evaluated on monthly Niño 3 and Niño 3.4 SST anomalies $T'$:

$$
S_{\mathrm{ENSO}} = \frac{\left\langle (T')^3 \right\rangle}{\left\langle (T')^2 \right\rangle^{3/2}},
$$

where angle brackets denote temporal averaging over the analysis window and positive $S_{\mathrm{ENSO}}$ reflects stronger warm-phase extremes relative to cold phases.

#### 6.5.3 Global Radiative Feedback and Pattern Effect (Gregory Analysis)

Global-mean net TOA radiation $N(t)$ is regressed against global-mean surface air temperature change $\Delta T_s(t)$ following the Gregory linear energy-balance relation:

$$
N(t) = F - \lambda\,\Delta T_s(t),
$$

where $F$ is effective radiative forcing and $\lambda$ is the net radiative feedback parameter. Curvature is quantified by comparing the transient slope $\lambda_{1\text{--}50}$ against the late-stage slope $\lambda_{150+}$, alongside eastern Pacific marine stratocumulus shortwave cloud radiative effect ($\Delta\mathrm{SWCRE}$) and estimated inversion strength ($\Delta\mathrm{EIS}$).

#### 6.5.4 High-Latitude Teleconnections and Proxy Synthesis

To trace the mechanisms driving `EoI400`, diagnostics track the AMOC overturning streamfunction (linking North Atlantic deep-water changes to meridional ITCZ shifts and Pacific trade-wind modulation), boreal-forest albedo changes and polar amplification driven by EEO, inter-basin oceanic heat transport, and direct site-level comparison against the PlioVAR SST proxy synthesis (McClymont et al., 2020).

### 6.6 Outcome Matrix and Scientific Framing

Every quadrant of the factor-separation matrix supports a distinct, scientifically decisive conclusion:

| Case | `E400 - E280` (Pure $\mathrm{CO}_2$) | `EoI400 - E280` (Full Mid-Pliocene) | Conclusion and Scientific Impact |
| :--- | :--- | :--- | :--- |
| **Case A (Target)** | La Niña-like (persists to quasi-equilibrium) | El Niño-like (weakened zonal gradient) | Resolves the contradiction between a La Niña-like modern greenhouse response and El Niño-like Mid-Pliocene proxies by attributing the Pliocene gradient reduction to ice-sheet retreat, gateway closure, and endogenous high-latitude vegetation expansion. |
| **Case B** | Transient La Niña to long-term El Niño | Strongly El Niño-like throughout | Directly demonstrates the transient-to-equilibrium regime shift (Watanabe et al., 2024) and Gregory-plot curvature inside a single unadjusted model without flux corrections. |
| **Case C** | La Niña-like | La Niña-like (gradient fails to weaken) | Shows strong robustness of east Pacific cooling feedbacks (stratocumulus coupling and ENSO rectification) against paleogeographic forcing, motivating evaluation of resolution thresholds (e.g., `glevel-7+` atmosphere and coastal upwelling). |
| **Case D** | El Niño-like | Stronger El Niño-like | Establishes a first-principles PlioMIP2 benchmark (zero prescribed paleo-PFT maps, EEO + OSSP) consistent with the mainstream CMIP6/PlioMIP2 ensemble representation of Pliocene warmth and polar amplification. |

### 6.7 Execution Schedule

1. **Phase 1 — Boundary Generation and Mask Verification (~1 week)**: Acquire USGS PRISM4 data, generate `glevel-6` atmosphere and `glevel-7` ocean `EoI400` topography, ice-sheet, and land–sea mask fields, and verify edge-velocity opening (`E280`/`E400`) and zero-leakage closure (`EoI400`) of the Bering Strait and CAA.
2. **Phase 2 — Short Pilot Runs (10–20 yr)**: Verify hydrostatic surface-pressure initialization over deglaciated regions, EEO vegetation colonization, and conservative air–sea flux exchange around closed Arctic gateways.
3. **Phase 3 — Production Integrations (300–500+ yr each)**: Branch `E400` from the equilibrated `E280` state while executing the `EoI400` spin-up and production integration (plus optional `EoI280` if nonlinearity exceeds threshold).
4. **Phase 4 — Synthesis and Evaluation**: Produce transient versus quasi-equilibrium $\Delta\mathrm{SST}_{\mathrm{W-E}}$ time series, $S_{\mathrm{ENSO}}$ distributions, Gregory curvature diagnostics, and PlioVAR SST proxy comparisons to classify the model regime in Section 6.6.

---

## 7. Moist LES Mode Implementation and Research Plan: AOBA-Driven Offline Twin Evaluation of MYNN Level-4 Approximations and Master Length Scale ($L_M$)

### 7.1 Motivation and Research Questions

The goal of this research program is to build a moist, universally robust MYNN turbulence closure that remains free of numerical or physical failure across the full range of atmospheric regimes encountered by an Earth system model (and to identify cleanly where the existing MYNN Level 2.5/3 formulation is already sufficient without modification). The standard MYNN closure (Nakanishi & Niino, 2004, 2009) applies sequential simplifications to the Mellor (1973) full second-moment equations (Level 4), with constants and length scales calibrated primarily against dry boundary-layer LES. Its master turbulent length scale $L_M$ is diagnosed as the harmonic combination of the surface-layer scale $L_S$, the turbulent boundary-layer depth scale $L_T$, and the buoyancy stability scale $L_B$:

$$
\frac{1}{L_M} = \frac{1}{L_S} + \frac{1}{L_T} + \frac{1}{L_B}.
$$

Using an identical dynamical core (RK3-HEVI), 6-class 2-moment microphysics, and radiation scheme, three distinct physical questions are isolated:

1. **Validity of Approximations from Mellor (1973) Level 4 to Level 3 / Level 2.5**: Evaluate term by term the Rotta pressure–strain and pressure–scalar redistribution closures, the omission of third-moment turbulent transport and realizability boundaries in the algebraic Level 2.5 stability functions ($S_M, S_H$), partial-condensation conversion from conserved-variable covariances ($\overline{w'\theta_l'}, \overline{w'q_t'}, \overline{\theta_l'^2}, \overline{q_t'^2}, \overline{\theta_l'q_t'}$) to the moist buoyancy flux $(g/\theta_0)\overline{w'\theta_v'}$, and gray-zone ($\Delta x = 1.25\ \mathrm{km}$) double counting against partially resolved 3D convection.
2. **Validity of the Master Length-Scale Law $L_M$**: Test independently whether the harmonic length-scale diagnostic holds without systematic breakdown inside saturated cloudy updrafts, evaporative cold pools, radiatively cooled stratocumulus inversions, sea-ice leads, and heterogeneous land surfaces.
3. **Physical Sufficiency of Moist LES over DNS**: Atmospheric boundary layers and convective clouds operate at Reynolds numbers $\mathrm{Re} = U L / \nu \sim 10^8\text{--}10^9$ with Kolmogorov microscales $\eta \sim 0.5\text{--}1\ \mathrm{mm}$, requiring $\mathcal{O}(\mathrm{Re}^{9/4}) \sim 10^{18}\text{--}10^{20}$ grid points for full-domain Direct Numerical Simulation (DNS)—physically infeasible on any foreseeable hardware. Because the energy dissipation rate $\varepsilon$ in high-$\mathrm{Re}$ turbulence is governed by the inertial cascade from energy-containing eddies rather than molecular viscosity $\nu$ (the dissipation anomaly / zeroth law of turbulence), LES with grid spacing $\Delta$ firmly inside the inertial subrange resolving $> 80\%$ of total TKE (Pope, 2000; $z_i / \Delta \gtrsim 15\text{--}25$) provides a physically complete reference for $\varepsilon$ and second-moment budgets required to evaluate Level 4 approximations and $L_M$. (Microscale centimeter-to-meter cloud-edge molecular mixing and droplet collision physics remain a separate local-DNS problem; Mellado, 2017.)

### 7.2 Moist LES Mode and Child-Domain Environmental Forcing Recorder

- **Selectable 3D Subgrid Turbulence Closure (`crm_sgs_scheme`)**:
  - Alongside existing 1D/2.5D MYNN (`"mynn"`), add two TOML-configurable 3D LES closures: (i) buoyancy-stratified Smagorinsky–Lilly (`"smagorinsky_lilly"`; Lilly, 1962) and (ii) prognostic 1.5-order subgrid TKE (`"deardorff_tke"`; Deardorff, 1980).
  - Define the anisotropic filter width $\Delta = (\Delta x\,\Delta y\,\Delta z)^{1/3}$ with the Deardorff (1980) stable-stratification length limiter $l_{\mathrm{SGS}} = \min(\Delta,\, 0.76\,\sqrt{e_{\mathrm{SGS}}} / N_m)$ using the moist Brunt–Väisälä frequency $N_m$.
  - Implement the full 3D symmetric stress tensor $\tau_{ij} = -2 K_m (S_{ij} - \frac{1}{3}\delta_{ij} S_{kk})$ and 3D scalar flux divergence inside single-source fused Metal/CUDA kernels (`src/aoba/kernels_crm.py`) with zero hot-path Python loops or CPU–GPU synchronizations.
- **Global Child-Domain Forcing Recorder and Offline Twin Driver**:
  - During standard global coupled AOBA (`AG6z64 + OG7z64`) integrations, archive in Zarr v3 the full set of large-scale environmental conditions supplied to every child domain: initial and background vertical profiles $(\rho_d, \theta_m, q_v, q_c, q_i, q_p, u, v)$, parent-grid advective and radiative tendencies, 2D MAML surface sensible/latent heat and momentum flux heterogeneity, roughness and albedo fields, and Coriolis parameter $f$.
  - Feed identical archived forcing snapshots offline into both the moist LES configuration and the standard `1.25 km` (`24 × 24`) CRM+MYNN configuration via a unified standalone driver supporting vertical grid stretching, large-scale subsidence $w_{\mathrm{LS}}$, online spatial coarse-graining second-moment diagnostics, and 2D horizontal MPI/NCCL halo-exchange domain decomposition so moist LES scales across multi-GPU nodes and future high-memory accelerators alongside single-GPU runs.
  - Register all SGS parameters ($C_s$, $C_k$, $C_\varepsilon$, $\mathrm{Pr}_t$) in `config/aoba_default.toml` and `src/aoba/params.py` with zero hardcoded literals.

### 7.3 Three-Stage Offline Twin Experiment Design Driven by Global AOBA Forcings

Relying solely on idealized canonical cases risks missing transitional and extreme atmospheric states where MYNN fails in global climate simulations. Archiving all child-domain forcings from a standard AOBA run and replaying them offline in paired moist LES and `1.25 km` CRM integrations closes that gap:

```mermaid
flowchart LR
    A["Stage 1: Global AOBA Run (AG6z64+OG7z64)"] -->|"Archive all child-domain forcings"| B["Environmental Forcing Archive (Representative + Extreme Cases)"]
    B -->|"Replay identical forcing offline"| C["Moist LES (Full 30x30km Child Box, dx=10-50m, Multi-GPU)"]
    B -->|"Replay identical forcing offline"| D["Child CRM (24x24, dx=1.25km + MYNN)"]
    C -->|"1.25km coarse-graining & 2nd-moment budgets"| E["Level 4->2.5/3 & L_M Validation"]
    D --> E
    E -->|"Minimal revision where broken (retain where valid)"| F["Robust Moist MYNN -> Global AOBA"]
```

- **Stage 1 (Global Child-Domain Forcing Archive and Regime Selection)**: Record child-domain forcings across the seasonal cycle of a standard AOBA integration and select via stratified clustering a representative ensemble spanning trade-wind shallow cumulus, marine stratocumulus, tropical deep convection and squall lines, cold-air outbreaks, sea-ice leads, dry convective boundary layers, nocturnal stable boundary layers, and heterogeneous MAML land/coastal surfaces. Augment the ensemble with targeted **edge/failure-candidate cases** exhibiting strong wind shear, sharp inversions, rapid phase changes, or active MYNN realizability clamps.
- **Stage 2 (Paired Offline Moist LES vs. `1.25 km` CRM Twin Runs)**: Under identical environmental forcing, RK3-HEVI dynamics, 6-class 2-moment microphysics, and radiation—and without restricting runs to a single GPU or A100-class VRAM—use multi-GPU 2D horizontal domain decomposition (or future high-memory accelerator nodes) to integrate (i) moist LES spanning the **exact same $30 \times 30\ \mathrm{km}$ ($24 \times 1.25\ \mathrm{km}$) periodic horizontal domain and 2D MAML surface heterogeneity** as AOBA's operational child CRM at $\Delta x \approx 10\text{--}50\ \mathrm{m}$ (e.g., $600^2\text{--}3000^2 \times 128\text{--}256$ stretched vertical levels), eliminating domain-truncation mismatch, alongside (ii) the standard `24 × 24` ($\Delta x = 1.25\ \mathrm{km}$) CRM+MYNN child configuration. Four canonical community benchmarks serve as external validation anchors:

| Case | Target Regime (Canonical Protocol) | Domain Size ($L_x \times L_y \times L_z$) | Resolution ($\Delta x, \Delta z$) | MYNN Aspect Under Evaluation |
| :--- | :--- | :--- | :--- | :--- |
| **LES-DC** | Deep convection and cold pools (RCE / GATE; Bryan et al., 2003) | $32 \times 32 \times 20\ \mathrm{km}$ | $\Delta x \approx 62.5\ \mathrm{m}$<br>$\Delta z = 40\text{--}250\ \mathrm{m}$ | Deep convective core and cold-pool Level 4 closures, $L_T, L_B$, and double counting |
| **LES-Cu** | Trade-wind shallow cumulus (BOMEX / RICO; Siebesma et al., 2003) | $12.8 \times 12.8 \times 4\ \mathrm{km}$ | $\Delta x = 25\ \mathrm{m}$<br>$\Delta z \approx 25\ \mathrm{m}$ | Cloud-base transition layer, lateral entrainment, moist $L_T$, and partial condensation |
| **LES-Sc** | Marine stratocumulus (DYCOMS-II; Stevens et al., 2005) | $6.4 \times 6.4 \times 1.5\ \mathrm{km}$ | $\Delta x = 12.5\ \mathrm{m}$<br>$\Delta z = 5\ \mathrm{m}$ near cloud top | Cloud-top radiative cooling, inversion entrainment $L_B$, and buoyancy-flux closure |
| **LES-SBL** | Nocturnal stable boundary layer (GABLS1; Beare et al., 2006) | $1.0 \times 1.0 \times 0.4\ \mathrm{km}$ | $\Delta x = 2.0\ \mathrm{m}$<br>$\Delta z = 2\text{--}3\ \mathrm{m}$ | Strong-stability $L_B$ ceiling, critical Richardson behavior, and low-level jet |

### 7.4 Decoupled Evaluation Protocol for Level-4 Approximations and $L_M$

1. **Term-by-Term Audit of Level 4 to Level 3 / Level 2.5 Approximations**:
   Spatially box-filter 3D moist LES fields onto the AOBA child-domain spacing $\Delta_{\mathrm{CRM}} = 1.25\ \mathrm{km}$ (and comparison scales $\{0.25, 0.5, 1.0, 2.0, 4.0\}\ \mathrm{km}$, denoted $\widetilde{\phi}$) to compute exact subfilter Reynolds stresses $\tau_{ij} = \widetilde{u_i u_j} - \widetilde{u}_i\widetilde{u}_j$, conserved-scalar fluxes and variances ($\theta_l, q_t$), pressure–strain and pressure–scalar correlations, third-moment transport, and moist buoyancy flux $\widetilde{w\theta_v} - \widetilde{w}\widetilde{\theta}_v$. Substituting the LES-diagnosed effective length scale $L_{\mathrm{eff}}$ directly into the Level 2.5/3 algebraic stability functions ($S_M, S_H$) and partial-condensation conversion isolates **structural Level-4 approximation errors and realizability violations free of length-scale error**.
2. **Independent Evaluation of Effective Length Scale $L_{\mathrm{eff}}$ vs. MYNN $L_M$**:
   From subfilter TKE $e_{\mathrm{sub}} = \frac{1}{2}(\widetilde{u_i u_i} - \widetilde{u}_i \widetilde{u}_i) + \widetilde{e}_{\mathrm{SGS}}$ and total dissipation rate $\varepsilon_{\mathrm{tot}} = \varepsilon_{\mathrm{res}} + \widetilde{\varepsilon}_{\mathrm{SGS}}$, compute the exact effective MYNN length scale:

   $$
   L_{\mathrm{eff}}(z; \Delta_{\mathrm{CRM}}) = \frac{\left(2 e_{\mathrm{sub}}\right)^{3/2}}{B_1\,\varepsilon_{\mathrm{tot}}},
   $$

   where $B_1 = 24.0$ is the MYNN dissipation closure constant (Nakanishi & Niino, 2009). Compare $L_{\mathrm{eff}}(z; \Delta_{\mathrm{CRM}})$ against MYNN $L_M$ (and individual components $L_S, L_T, L_B$) across every archived regime, edge case, and filter scale to quantify moist-buoyancy and gray-zone biases.
3. **Minimal-Revision *a posteriori* Verification and Global Integration**:
   Retain existing MYNN formulations unaltered wherever they agree with LES within uncertainty, and introduce realizability-preserving moist or scale-aware revisions strictly where Level-4 approximations or $L_M$ exhibit systematic breakdown. Verify *a posteriori* error reduction and stability (cloud water, cloud fraction, vertical mass flux, entrainment rate) across the full offline `1.25 km` ensemble before promoting the updated closure to the global coupled `AG6z64 + OG7z64` OSSP teacher CRM.

### 7.5 Implementation and Execution Schedule

1. **Phase 1 — 3D LES SGS Kernels, Forcing Recorder, and Offline Replay Driver (~2 weeks)**: Implement fused Metal/CUDA kernels for `crm_sgs_scheme` (`"deardorff_tke"`, `"smagorinsky_lilly"`), the Zarr v3 global child-domain forcing recorder, and the 2D MPI/NCCL halo-exchange offline twin replay driver; verify dry convective boundary-layer and `LES-SBL` (GABLS1) statistics against published LES ensembles (Beare et al., 2006).
2. **Phase 2 — Global AOBA Forcing Archive and Regime Extraction (~1 week)**: Archive child-domain environmental forcings across a standard global AOBA seasonal cycle and extract the stratified representative and edge/failure-candidate ensemble.
3. **Phase 3 — Offline Moist LES vs. `1.25 km` CRM Twin Database (~1 month)**: On a multi-GPU cluster, integrate the extracted ensemble (full $30 \times 30\ \mathrm{km}$ moist LES paired with `24 × 24` [`1.25 km`] CRM) and the four canonical anchor cases (`LES-DC`, `LES-Cu`, `LES-Sc`, `LES-SBL`), confirming $-5/3$ inertial-subrange spectra and $> 80\%$ resolved TKE fractions.
4. **Phase 4 — Decoupled Level-4 / $L_M$ Audit, Minimal Revision, and Global Validation (~2 weeks)**: Separate Level-4 approximation errors from $L_M$ errors via coarse-grained second-moment budgets, implement targeted updates only where breakdowns occur (or confirm adequacy of existing formulations), and validate *a posteriori* across the offline ensemble and coupled global AOBA.
