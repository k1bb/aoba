# AOBA Earth System Model — Physical & Numerical Formulation

## Contents

1. [System Architecture, Physical Constants, Calendar & Orbital Solar Geometry](#1-system-architecture-physical-constants-calendar--orbital-solar-geometry)
2. [Spatial Discretization: SCVT Voronoi Host, Embedded CRM & Vertical STF Coordinate](#2-spatial-discretization-scvt-voronoi-host-embedded-crm--vertical-stf-coordinate)
3. [Moist Compressible Thermodynamics & Mixed-Phase Saturation Adjustment](#3-moist-compressible-thermodynamics--mixed-phase-saturation-adjustment)
4. [Atmospheric Radiative Transfer: Selectable Schemes (`rad_scheme`), 3D TICA & Subcolumn Cloud Overlap](#4-atmospheric-radiative-transfer-selectable-schemes-rad_scheme-3d-tica--subcolumn-cloud-overlap)
5. [Cloud Microphysics: Selectable Schemes (`microphysics_scheme`), Non-Inductive Lightning / $\mathrm{LNO}_x$ & Upper-Atmospheric TLEs](#5-cloud-microphysics-selectable-schemes-microphysics_scheme-non-inductive-lightning--lno_x--upper-atmospheric-tles)
6. [Boundary-Layer Turbulence, Roughness Sublayer (RSL), MYNN 2.5 & 3D Smagorinsky–Lilly SGS](#6-boundary-layer-turbulence-roughness-sublayer-rsl-mynn-25--3d-smagorinskylilly-sgs)
7. [Land Surface, Autonomous Two-Leaf $\mathrm{C}_3/\mathrm{C}_4$ EEO Biosphere, Soil Hydrology, Terrestrial C/N, Wildfire, Lakes, Rivers & LULCC](#7-land-surface-autonomous-two-leaf-c_3c_4-eeo-biosphere-soil-hydrology-terrestrial-cn-wildfire-lakes-rivers--lulcc)
8. [Global Nonhydrostatic SCVT Dynamics, Embedded CRM, Gravity-Wave Drag & SP Coupling](#8-global-nonhydrostatic-scvt-dynamics-embedded-crm-gravity-wave-drag--sp-coupling)
9. [Ocean Circulation (`ocean_mode`), Independent Fine Ocean, Surface Waves, EVP–ITD Sea Ice & FlexPFT Marine BGC](#9-ocean-circulation-ocean_mode-independent-fine-ocean-surface-waves-evpitd-sea-ice--flexpft-marine-bgc)
10. [Atmospheric Chemistry (`o3_mode`), Natural/Volcanic/Anthropogenic Aerosols, Carbon & Trace-Gas Cycles (`co2_mode`) & Water Isotopes](#10-atmospheric-chemistry-o3_mode-naturalvolcanicanthropogenic-aerosols-carbon--trace-gas-cycles-co2_mode--water-isotopes)
11. [Dynamic Ice-Sheet Model, Milankovitch Orbital Evolution & General Planetary Presets](#11-dynamic-ice-sheet-model-milankovitch-orbital-evolution--general-planetary-presets)
12. [Centralized 580-Parameter TOML Registry (581 Entries), Diagnostics (Köppen–Geiger / CMIP7 / COSP2), Zarr v3 & AOBA Studio](#12-centralized-580-parameter-toml-registry-581-entries-diagnostics-köppengeiger--cmip7--cosp2-zarr-v3--aoba-studio)

---

## 1. System Architecture, Physical Constants, Calendar & Orbital Solar Geometry

### 1.1 System Architecture, Design Principles & Coupled Time-Stepping Sequence (`src/aoba/coupled_model.py`)

AOBA is a coupled Earth System Model (ESM) uniting compressible nonhydrostatic atmospheric dynamics, broadband radiative transfer, selectable cloud microphysics, boundary-layer turbulence and roughness-sublayer (RSL) similarity, multi-layer freeze–thaw Richards soil hydrology, an autonomous two-leaf $\mathrm{C}_3/\mathrm{C}_4$ Eco-Evolutionary Optimality (EEO) terrestrial biosphere, coupled terrestrial carbon–nitrogen–permafrost–SPITFIRE wildfire dynamics, Priority-Flood river routing, selectable ocean circulation (1.5-layer or 3D SCVT OGCM), prognostic surface waves, five-category EVP–ITD dynamic sea ice, FlexPFT marine biogeochemistry and dissolved $\mathrm{O}_2$/OMZ denitrification, 3D ozone photochemistry, natural and stratospheric volcanic aerosols, closed-loop $\mathrm{CO}_2/\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$ and silicate weathering, 3D stable water isotopologues ($\mathrm{H}_2^{18}\mathrm{O}$, $\mathrm{HDO}$), and dynamic SIA ice sheets within a single codebase.

Spatially fixed present-day Earth maps (PFT vegetation maps, regional dust-erodibility maps, ocean heat-flux corrections, latitude-tuned non-orographic gravity-wave source tables) and empirical cumulus parameterizations are eliminated. External geographic boundary fields are restricted to surface elevation, ocean bathymetry, initial ice-sheet geometry (`Earth2014`), and optional ozone climatology. Both the global host grid (default `glevel = 6` with $N_c = 40{,}962$ cells, `atmos_grid_mode = "ac"`, $N_z = 64$ layers spanning $z_{\mathrm{top}} = 90{,}000\ \mathrm{m}$ from $\Delta z_{\min} = 60\ \mathrm{m}$ with sponge base `z_sponge_base = 64000 m` and minimum timescale `tau_sponge_min = 900 s`) and the embedded Cloud-Resolving Model (CRM; default `crm_nx = 32`, `crm_ny = 1`, horizontal spacing `crm_dx = 2000 m`, coupled to `crm_sfc_tiles = 8` MAML surface tiles) integrate the same flux-form compressible nonhydrostatic Euler equations, switching seamlessly between superparameterization (`enable_superparam = true`) and standalone global cloud-resolving integration (`enable_superparam = false`). The independent 3D ocean defaults to `ocean_glevel = 7` ($163{,}842$ cells) and `ocean_nz = 64` vertical layers. All major physical scheme selectors (`rad_scheme`, `microphysics_scheme`, `ocean_mode`, `o3_mode`, `co2_mode`, `planet_preset`) and physical constants are centralized in [`config/aoba_default.toml`](../config/aoba_default.toml), which contains 581 TOML registry entries representing 580 unique parameter keys across 25 configuration sections.

![Figure 1.1: AOBA Unified Earth System Architecture and Multi-Scale Coupling](assets/fig_01_aoba_overview.svg)

Before entering the atmospheric coupling loop, `step_aoba_model` checks `ocean_mode`: when `ocean_mode = "ogcm_only"`, execution dispatches directly to `_step_aoba_ogcm_only`, advancing the standalone 3D SCVT OGCM, EVP–ITD sea ice, surface waves, and marine biogeochemistry under prescribed or analytic atmospheric boundary forcing (`ogcm_forcing_path`). For coupled atmospheric runs, if a sparse online teacher pool (`SparseCRMPool`) is active, `sync_sparse_crm_pool` pre-synchronizes the slot-preserving teacher cohort once per step so that both independent-column radiation and RK3–HEVI CRM dynamics operate on the exact same teacher columns. Each coupled host time step $\Delta t_{\mathrm{host}}$ (default $720\ \mathrm{s}$) then executes the following operator-splitting sequence:
1. Orbital timing, insolation, and solar-noon check: `AobaCalendar` advances seasonal time $t_{\mathrm{seas}}$ and diurnal time $t_{\mathrm{diur}}$, applying optional Milankovitch orbital evolution, 11-year Schwabe solar-cycle modulation, and tidal-lock or Keplerian insolation.
2. Subcolumn meteorology extraction: lowest-level winds, temperature, humidity, and column profiles are assembled over $M_{\mathrm{sub}} = N_c N_y N_x$ subcolumns, diagnosing surface pressure $p_{\mathrm{sfc}}$ and reference height $z_{\mathrm{ref,rel}}$.
3. Surface albedos and strided independent-column radiation (every `rad_stride` steps, default $5 \times 720\ \mathrm{s} = 3600\ \mathrm{s}$): evaluates two-band direct/diffuse albedos, composite ocean/ice radiative temperature $T_{\mathrm{rad,ocn}}$, 2M/6C cloud effective radii with optical cross-section-conserving ice-plus-snow radiative combination (`_combine_ice_snow_for_radiation`, detailed in Section 4), area-equivalent scale-aware shortwave cloud optical inhomogeneity $\chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}})$, optional 3D TICA cloud shift, aerosol/volcanic optics, ozone VMR, and the active radiation scheme. When $z_{\mathrm{top}} \ge 68\ \mathrm{km}$, Fomichev non-LTE $\mathrm{CO}_2$ $15\ \mu\mathrm{m}$ cooling and $\mathrm{O}_2/\mathrm{O}_3$ UV plus chemical recombination heating are applied above $25\ \mathrm{km}$ on host columns (Section 10) and propagated into subcolumn radiative tendencies, TOA/surface fluxes, and active `SparseCRMPool` slots.
4. Subgrid MAML surface and ocean/sea-ice step: applies optional MAML terrain downscaling and current-relative air–sea winds, advances `step_surface`, applies wetland evaporation enhancement and wave/sea-spray enthalpy and drag feedbacks, integrates `step_ogcm_voronoi` (with optional independent fine ocean coupler and river routing) or `step_ekman_ocean_voronoi`, and transfers ocean increments $(\Delta T_{\mathrm{ml}}, \Delta m_{\mathrm{ice}}, \Delta\mathrm{SWE}_{\mathrm{ice}})$ back to subcolumns with exact freezing-enthalpy conservation.
5. Orographic and non-orographic gravity-wave drag with frictional heating: reconstructs host cell winds, evaluates Lott–Miller orographic drag and optional frontogenesis/convection non-orographic GWD (forced by previous-step $Q_{\mathrm{conv}}$ and SP-CRM lid wave stress), projects tendencies onto SCVT edges and 3D tangent vectors, and deposits the exact discrete kinetic-energy dissipation from OGWD and NGWD into $\theta_m$ prior to host dynamics.
6. Host SCVT RK3–HEVI dynamics, split FCT transport, mesospheric diffusion, and stress re-projection: integrates $n_{\mathrm{hdyn}}$ CFL-determined calls to `step_scvt_rk3_hevi` and averages mass fluxes. When $z_{\mathrm{top}} > 40\ \mathrm{km}$, batched Zalesak FCT advection (`fct_advect_scvt_batch`) splits full-column tracers ($q_n$, aerosols, $\mathrm{O}_3$, $\mathrm{NO}_x$, $\mathrm{CO}_2$, water isotopes) from strictly tropospheric/lower-stratospheric hydrometeors and mineral dust advected below the $30\ \mathrm{km}$ lid $k_{\mathrm{trop,adv}}$, renormalizing upper layers ($k \ge k_{\mathrm{trop,adv}}$) to conserve dry-air mass. After storm Smagorinsky mixing, high-top runs ($z_{\mathrm{top}} \ge 68\ \mathrm{km}$) apply implicit Sutherland molecular viscosity and thermal conduction above $40\ \mathrm{km}$ (activated smoothly around $62\ \mathrm{km}$). Finally, large-scale tendencies $(\partial\theta_m/\partial t)_{\mathrm{LS}}, (\partial q_n/\partial t)_{\mathrm{LS}}$ are diagnosed and surface wind stress is re-projected onto the post-dynamics lowest-layer relative wind.
7. Superparameterization coupling (when `enable_superparam = true`): synchronizes CRM mean density with the host while preserving perturbations, runs `step_crm_physics_and_dynamics` (RK3–HEVI + 3D SGS + MYNN 2.5 + microphysics, truncated at the $28\ \mathrm{km}$ CRM lid in high-top domains), synchronizes back to the host via exact mass-weighted averaging, projects mean momentum feedback onto SCVT edges, and diagnoses convective heating $Q_{\mathrm{conv}}$. When `enable_superparam = false`, host column physics advances directly in standalone GCRM mode.
8. Chemistry, biogeochemistry, and phenology: evaluates CRM lightning/$\mathrm{LNO}_x$, mineral dust, Priestley–Taylor potential evapotranspiration $\mathrm{PET}$, solar-noon EEO enzyme acclimation, terrestrial C/N and SPITFIRE wildfire, natural and anthropogenic aerosols and BVOC SOA, SNICAR snow darkening, silicate weathering, marine BGC atmospheric deposition, prognostic $\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$, volcanic aerosols, prognostic $\mathrm{CO}_2$, prognostic 3D $\mathrm{O}_3$, 3D water isotopologues, daily LAI/root/height update, and monthly Köppen–Geiger / CMIP7 accumulators.
9. Annual dynamic ice sheet and vertical remapping: updates Glen SIA ice thickness and isostasy at annual boundaries and executes hydrostatic barometric STF vertical remapping whenever smoothed terrain changes by $\ge 0.05\ \mathrm{m}$.

The hydrostatically extrapolated surface pressure $p_{\mathrm{sfc}}$ evaluated in Step 2 is defined as:

$$
p_{\mathrm{sfc}} = p_0 + g\,\rho_{d,0}(1 + q_{v,0})(z_{c,0} - z_{w,0}) \tag{1.1}
$$

The canopy-displaced aerodynamic reference height $z_{\mathrm{ref,rel}}$ evaluated in Step 2 is given by:

$$
z_{\mathrm{ref,rel}} = \max\!\big(z_{\mathrm{rel},0} - 0.65\,h_c,\ 5.0\ \mathrm{m}\big) \tag{1.2}
$$

The radiatively balanced composite ocean and sea-ice skin temperature $T_{\mathrm{rad,ocn}}$ evaluated in Step 3 is:

$$
T_{\mathrm{rad,ocn}} = \Big[(1 - f_{\mathrm{ice}})T_{\mathrm{ml}}^4 + f_{\mathrm{ice}}T_{\mathrm{ice}}^4\Big]^{1/4} \tag{1.3}
$$

The Priestley–Taylor (1972) potential evapotranspiration $\mathrm{PET}$ evaluated in Step 8 is:

$$
\mathrm{PET} = 1.26\,\frac{s}{s + \gamma_{\mathrm{psy}}}\,\frac{R_n^+}{L_{v0}} \tag{1.4}
$$

where $p_0, \rho_{d,0}, q_{v,0}$ are lowest-layer pressure, dry-air density, and water-vapor mixing ratio (centered at $z_{c,0}$ above surface $z_{w,0}$, height $z_{\mathrm{rel},0} = z_{c,0} - z_{w,0}$), $h_c$ is canopy height, $f_{\mathrm{ice}}, T_{\mathrm{ml}}, T_{\mathrm{ice}}$ are sea-ice fraction, mixed-layer temperature, and sea-ice surface temperature, $s = de_{sw}/dT$ is the saturation vapor-pressure slope, $\gamma_{\mathrm{psy}} = c_{pd} p_{\mathrm{sfc}}/(\varepsilon_w L_{v0})$ is the psychrometric constant, and $R_n^+ = \max(R_n, 0)$ is positive surface net radiation. Eq. (1.1) accounts for the lowest half-layer hydrostatic mass, and Eq. (1.3) preserves exact total upward longwave emission from mixed ocean/sea-ice cells under the Stefan–Boltzmann law.

In Step 3, radiative cloud optics combine prognostic cloud ice ($q_i, r_{e,i}$) and snow ($q_s, r_{e,\mathrm{snow}} = 135\ \mu\mathrm{m}$, subgrid scaling $s_{\mathrm{snow}} = 0.14$) while conserving total optical cross-section, and scale shortwave cloud optical inhomogeneity $\chi_{\mathrm{SW}}$ with the area-equivalent radiation column spacing $\Delta x_{\mathrm{rad}}$:

$$
\begin{aligned}
q_{i,\mathrm{rad}} &= q_i^+ + s_{\mathrm{snow}}\,q_s^+, \qquad \frac{1}{r_{e,\mathrm{eff}}} = \frac{q_i^+/\max(r_{e,i}, 10\ \mu\mathrm{m}) + s_{\mathrm{snow}}\,q_s^+/r_{e,\mathrm{snow}}}{\max(q_{i,\mathrm{rad}}, 10^{-12})}, \\
\chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}}) &= \min\!\left(0.96,\ \chi_0 + (1 - \chi_0)\exp\!\left(-\frac{\max(10^{-3}\Delta x_{\mathrm{rad}},\ 0.05)}{0.50}\right)\right)
\end{aligned} \tag{1.4a}
$$

where $q_i^+ = \max(q_i, 0)$, $q_s^+ = \max(q_s, 0)$, $r_{e,\mathrm{eff}}$ is clamped to $[10, 135]\ \mu\mathrm{m}$ whenever $q_{i,\mathrm{rad}} > 10^{-9}\ \mathrm{kg\ kg^{-1}}$ (falling back to $r_{e,i}$ otherwise), $\chi_0 =$ `cloud_sw_inhomog` (default $0.80$), $\Delta x_{\mathrm{rad,full}} = \sqrt{\max(\Delta x_{\mathrm{CRM}}, 1)\max(\overline{d}_e, \Delta x_{\mathrm{CRM}})}$ for 2D curtains ($N_y = 1$) or $\Delta x_{\mathrm{CRM}}$ for 3D CRMs ($N_y > 1$), and $\Delta x_{\mathrm{rad,sub}} = \overline{d}_e / \sqrt{n_{\mathrm{sub}}}$ on MAML tiles ($n_{\mathrm{sub}} > 1$).

In Step 5, kinetic energy lost to combined OGWD and NGWD tendencies $\dot{\mathbf{u}}_{\mathrm{GWD}}$ over $\Delta t_{\mathrm{host}}$ is converted into a nonnegative frictional heating increment $\Delta\theta_{m,\mathrm{GWD}}$ before host dynamics:

$$
\Delta e_{\mathrm{GWD}} = \max\!\left(\frac{1}{2}\Big(|\mathbf{u}_c|^2 - |\mathbf{u}_c + \Delta t_{\mathrm{host}}\,\dot{\mathbf{u}}_{\mathrm{GWD}}|^2\Big),\ 0\right), \qquad \Delta\theta_{m,\mathrm{GWD}} = \min\!\left(\frac{\Delta e_{\mathrm{GWD}}}{c_{pd}},\ 2.0\right)\frac{1 + (R_v/R_d)q_v}{\max(\Pi,\ 0.005)} \tag{1.4b}
$$

where $\mathbf{u}_c$ is the reconstructed cell-center horizontal wind and $\Pi$ is the Exner function.

In Step 6, when $k_{\mathrm{trop,adv}} < N_z$ (high-top domains with $z_{\mathrm{top}} > 40\ \mathrm{km}$, placing $k_{\mathrm{trop,adv}}$ at the first interface $\zeta_{w,k} \ge 30\ \mathrm{km}$), tropospheric/lower-stratospheric hydrometeors and dust are advected by `fct_advect_scvt_batch` over $k < k_{\mathrm{trop,adv}}$ with zero vertical flux at $k_{\mathrm{trop,adv}}$, while levels $k \ge k_{\mathrm{trop,adv}}$ undergo exact dry-mass renormalization to conserve total mass:

$$
q_k^{\mathrm{new}} = q_k^{\mathrm{old}}\,\frac{m_k^{\mathrm{old}}}{\max(m_k^{\mathrm{new}},\ 10^{-5})} \qquad (k \ge k_{\mathrm{trop,adv}}) \tag{1.4c}
$$

where $m_k^{\mathrm{old}}$ and $m_k^{\mathrm{new}}$ are the layer dry-air masses ($\rho_d\Delta z_c$) before and after the RK3–HEVI dynamical advance.

At the end of Step 6, surface wind stress $\boldsymbol{\tau}_{\mathrm{sfc}} = (\tau_x, \tau_y)$ is re-projected onto the post-dynamics lowest-layer ocean-relative wind $\mathbf{u}_{\mathrm{rel}}^{\mathrm{post}}$ while preserving the drag magnitude from Step 4:

$$
\mathbf{u}_{\mathrm{rel}}^{\mathrm{post}} = (\mathbf{u}_{\mathrm{sub},0} - \mathbf{u}_{\mathrm{ocn,sub}}) + (\mathbf{u}_{\mathrm{host},0}^{n+1} - \mathbf{u}_{\mathrm{host},0}^n), \qquad \boldsymbol{\tau}_{\mathrm{sfc}}^{\mathrm{post}} = -\frac{|\boldsymbol{\tau}_{\mathrm{sfc}}|}{\sqrt{|\mathbf{u}_{\mathrm{sub},0} - \mathbf{u}_{\mathrm{ocn,sub}}|^2 + 10^{-4}}}\,\mathbf{u}_{\mathrm{rel}}^{\mathrm{post}} \tag{1.4d}
$$

where $\mathbf{u}_{\mathrm{sub},0}$ and $\mathbf{u}_{\mathrm{ocn,sub}}$ are the pre-dynamics subcolumn lowest-layer wind and ocean surface current, and $\mathbf{u}_{\mathrm{host},0}^{n+1} - \mathbf{u}_{\mathrm{host},0}^n$ is the lowest-layer host wind increment.

### 1.2 Fundamental Physical Constants (`src/aoba/constants.py`)

All fundamental constants reside in `src/aoba/constants.py` and the `[constants]` TOML section; `recompute_derived_constants()` updates derived quantities ($c_{vd}, \kappa_d, \gamma_d, \varepsilon_w, R_v/R_d, \delta_v, L_{s0}$) automatically when planetary parameters are modified.

| Symbol | Default Value | Unit | Physical Definition |
| :--- | :--- | :--- | :--- |
| $R_E$ | $6.371 \times 10^6$ | $\mathrm{m}$ | Mean planetary radius (`earth_radius`) |
| $g$ | $9.80665$ | $\mathrm{m\ s^{-2}}$ | Standard surface gravitational acceleration (`gravity`) |
| $\Omega_E$ | $7.292115 \times 10^{-5}$ | $\mathrm{rad\ s^{-1}}$ | Reference sidereal rotation rate (`omega_earth`) |
| $T_{\mathrm{day}}, N_{\mathrm{yr}}$ | $86400.0,\ 365.2425$ | $\mathrm{s},\ \mathrm{d}$ | Solar day length and tropical year duration |
| $S_0, \varepsilon, e, \varpi$ | $1361.0,\ 23.44^\circ,\ 0.0167,\ 283.0^\circ$ | $\mathrm{W\ m^{-2}}, ^\circ, -, ^\circ$ | Solar constant, obliquity, eccentricity, longitude of perihelion |
| $R_d, c_{pd}, c_{vd}$ | $287.04,\ 1004.64,\ 717.60$ | $\mathrm{J\ kg^{-1}\ K^{-1}}$ | Dry-air gas constant and isobaric/isochoric specific heats |
| $R_v, c_{pv}$ | $461.50,\ 1846.0$ | $\mathrm{J\ kg^{-1}\ K^{-1}}$ | Water-vapor gas constant and isobaric specific heat |
| $\varepsilon_w, \delta_v$ | $0.62197,\ 0.60779$ | $-$ | $R_d/R_v$ and virtual temperature coefficient $R_v/R_d - 1$ |
| $p_0, T_{\mathrm{freeze}}, T_0, e_0$ | $10^5,\ 273.15,\ 273.16,\ 611.2$ | $\mathrm{Pa},\ \mathrm{K},\ \mathrm{K},\ \mathrm{Pa}$ | Reference pressure, freezing point, triple point temperature and vapor pressure |
| $L_{v0}, L_{f0}, L_{s0}$ | $2.501\times 10^6,\ 3.337\times 10^5,\ 2.8347\times 10^6$ | $\mathrm{J\ kg^{-1}}$ | Latent heats of vaporization, fusion, and sublimation |
| $\sigma_{\mathrm{SB}}, R^*$ | $5.670374419\times 10^{-8},\ 8.314462618$ | $\mathrm{W\ m^{-2}\ K^{-4}},\ \mathrm{J\ mol^{-1}\ K^{-1}}$ | Stefan–Boltzmann constant and universal gas constant |
| $\kappa, X_{\mathrm{O}_2}$ | $0.40,\ 0.20946$ | $-,\ \mathrm{mol\ mol^{-1}}$ | von Kármán constant and atmospheric $\mathrm{O}_2$ volume mixing ratio |
| $\rho_{\mathrm{sw}}, c_{p,\mathrm{sw}}, T_{f,\mathrm{ocn}}$ | $1025.0,\ 3990.0,\ 271.35$ | $\mathrm{kg\ m^{-3}},\ \mathrm{J\ kg^{-1}\ K^{-1}},\ \mathrm{K}$ | Seawater reference density, specific heat, and freezing point |
| $\rho_{\mathrm{ice}}, k_{\mathrm{ice}}, k_{\mathrm{snow}}$ | $917.0,\ 2.034,\ 0.3096$ | $\mathrm{kg\ m^{-3}},\ \mathrm{W\ m^{-1}\ K^{-1}}$ | Ice density and sea-ice/snow thermal conductivities |

### 1.3 Calendar Systems and Orbital Time Mapping (`src/aoba/calendar.py`)

Three calendar systems are supported: `gregorian` (proleptic Gregorian including negative BCE years, with leap years divisible by 4 except centuries not divisible by 400), `noleap` (365 days/year), and `360_day` ($12 \times 30 = 360$ days/year). For elapsed time $t\ [\mathrm{s}]$, day fraction $f_{\mathrm{day}}$, decimal calendar year $Y_{\mathrm{dec}}$, and vernal-equinox-referenced orbital year fraction $f_{\mathrm{yr}}$ are:

$$
\begin{aligned}
f_{\mathrm{day}} &= \frac{t \bmod T_{\mathrm{day}}}{T_{\mathrm{day}}}, \\
Y_{\mathrm{dec}} &= Y + \frac{(\mathrm{doy} - 1) + f_{\mathrm{day}}}{N_{\mathrm{days}}(Y)}, \\
f_{\mathrm{yr}} &= \frac{(\mathrm{doy} - 1 + f_{\mathrm{day}} - d_{\mathrm{VE}}) \bmod N_{\mathrm{days}}(Y)}{N_{\mathrm{days}}(Y)}
\end{aligned} \tag{1.5}
$$

where $Y$ is calendar year, $\mathrm{doy}$ is 1-based day of year, $N_{\mathrm{days}}(Y)$ is year length, and $d_{\mathrm{VE}}$ is the 0-based vernal-equinox (March 20) day offset: `79` for `360_day` ($2 \times 30 + 19 = 79$) and leap Gregorian years, and `78` for non-leap Gregorian and `noleap` years. Orbital seasonal and diurnal clocks follow $t_{\mathrm{seas}} = f_{\mathrm{yr}} N_{\mathrm{yr}} T_{\mathrm{day}}$ and $t_{\mathrm{diur}} = f_{\mathrm{day}} T_{\mathrm{day}}$. In `insolation_mode = "perpetual_date"`, seasonal orbital phase is frozen at noon ($f_{\mathrm{day}} = 0.5$) of the specified date.

When resuming a checkpoint whose `start_date` differs from the target run configuration (such as rebasing a `2000-03-20` spin-up onto `1850-01-01`), `_rebase_calendar_start_date_on_resume` (`scripts/run_aoba.py`) remaps the elapsed clock `sim_time_sec` so that both the seasonal calendar month/day $(m_{\mathrm{old}}, d_{\mathrm{old}})$ and the diurnal time-of-day $t_{\mathrm{tod}} = t_{\mathrm{old}} \bmod T_{\mathrm{day}}$ remain continuous, preserving vernal-equinox orbital phase $f_{\mathrm{yr}}$ and local solar hour angle $H$ without radiative shock:

$$
\begin{aligned}
d_{\mathrm{tgt}} &= \min\!\big(d_{\mathrm{old}},\ N_{\mathrm{month}}(Y_{\mathrm{tgt}}, m_{\mathrm{old}})\big), \\
N_{\mathrm{origin}} &= \sum_{y = Y_0^{\mathrm{new}}}^{Y_{\mathrm{tgt}} - 1} N_{\mathrm{days}}(y) + \mathrm{doy}_0(Y_{\mathrm{tgt}}, m_{\mathrm{old}}, d_{\mathrm{tgt}}) - \mathrm{doy}_0(Y_0^{\mathrm{new}}, m_0^{\mathrm{new}}, d_0^{\mathrm{new}}), \\
t_{\mathrm{new}} &= N_{\mathrm{origin}}\,T_{\mathrm{day}} + t_{\mathrm{tod}}, \qquad \Delta t_{\mathrm{rebase}} = t_{\mathrm{new}} - t_{\mathrm{old}}
\end{aligned} \tag{1.5a}
$$

where $(Y_0^{\mathrm{new}}, m_0^{\mathrm{new}}, d_0^{\mathrm{new}})$ is the new calendar origin (`start_date`), $Y_{\mathrm{tgt}} = Y_0^{\mathrm{new}} + \max(Y_{\mathrm{run}} - 1, 0)$ (incremented by 1 if $(Y_{\mathrm{tgt}}, m_{\mathrm{old}}, d_{\mathrm{tgt}}) < (Y_0^{\mathrm{new}}, m_0^{\mathrm{new}}, d_0^{\mathrm{new}})$ so $N_{\mathrm{origin}} \ge 0$), $N_{\mathrm{month}}(Y, m)$ is month length, and $\mathrm{doy}_0$ is 0-based day of year. Existing in-year Zarr `time` coordinates are shifted by $\Delta t_{\mathrm{rebase}} / T_{\mathrm{day}}$ and updated to `"days since <start_date> 00:00:00"`.

### 1.4 Orbital Solar Geometry and Zenith Angle (`src/aoba/radiation.py`, `src/aoba/coupled_model.py`)

Following Berger (1978) and Davis et al. (2017), starting from the eccentric anomaly $E_0$ at vernal equinox ($\nu_0 = -\varpi$), the mean anomaly $M$ is evaluated as:

$$
\begin{aligned}
E_0 &= 2\arctan\!\left(\sqrt{\frac{1-e}{1+e}}\tan\frac{-\varpi}{2}\right), \\
M &= E_0 - e\sin E_0 + 2\pi f_{\mathrm{yr}}
\end{aligned} \tag{1.6}
$$

Solving Kepler's equation $E - e\sin E = M$ via three Newton–Raphson iterations yields the eccentric anomaly $E$, true anomaly $\nu$, and true solar longitude $\lambda_s$:

$$
\begin{aligned}
E_{n+1} &= E_n - \frac{E_n - e\sin E_n - M}{1 - e\cos E_n}, \\
\nu &= 2\operatorname{atan2}\!\left(\sqrt{1 + e}\sin\frac{E}{2},\ \sqrt{1 - e}\cos\frac{E}{2}\right), \qquad \lambda_s = \nu + \varpi
\end{aligned} \tag{1.7}
$$

The Keplerian inverse-square Earth–Sun distance factor $(a/r)^2$, top-of-atmosphere solar flux $S_{\mathrm{TOA}}$, and solar declination $\delta$ follow directly:

$$
\begin{aligned}
\left(\frac{a}{r}\right)^2 &= \left[\frac{1 + e\cos\nu}{1 - e^2}\right]^2, \\
S_{\mathrm{TOA}} &= S_0\left(\frac{a}{r}\right)^2, \\
\sin\delta &= \sin\varepsilon\sin\lambda_s
\end{aligned} \tag{1.8}
$$

At latitude $\phi$ and longitude $\lambda$, local solar hour angle $H \in [-\pi, \pi]$ (zero at local noon) and instantaneous solar zenith cosine $\mu_0$ (`diurnal_cycle = true`) are:

$$
\begin{aligned}
H &= \operatorname{atan2}\!\Big(\sin(2\pi f_{\mathrm{day}} + \lambda - \pi),\ \cos(2\pi f_{\mathrm{day}} + \lambda - \pi)\Big), \\
\mu_0(\phi, \lambda, t) &= \max\!\big(0,\ \sin\phi\sin\delta + \cos\phi\cos\delta\cos H\big)
\end{aligned} \tag{1.9}
$$

When diurnal cycling is disabled (`diurnal_cycle = false`), the exact 24-hour mean cosine $\bar{\mu}_0$ is computed from the half-daylight hour angle $h_0$ ($\pi$ in polar day, $0$ in polar night):

$$
\begin{aligned}
h_0 &= \arccos\!\big(\operatorname{clamp}(-\tan\phi\tan\delta, -1, 1)\big), \\
\bar{\mu}_0(\phi, t) &= \max\!\left(0,\ \frac{h_0\sin\phi\sin\delta + \cos\phi\cos\delta\sin h_0}{\pi}\right)
\end{aligned} \tag{1.10}
$$

---

## 2. Spatial Discretization: SCVT Voronoi Host, Embedded CRM & Vertical STF Coordinate

### 2.1 Icosahedral SCVT Voronoi Mesh and Arakawa C-Grid Geometry (`src/aoba/scvt_mesh.py`)

The horizontal host uses a quasi-uniform pole-singularity-free Spherical Centroidal Voronoi Tessellation (SCVT; Ringler et al., 2008, 2010). An icosahedron on the unit sphere is recursively subdivided `glevel` $= g$ times and relaxed via a scale-dependent Lloyd iteration schedule (`_default_lloyd_iters`: $N_{\mathrm{Lloyd}}(g) = 10$ for $g \le 7$, $4$ for $g = 8$, and $2$ for $g \ge 9$; standalone `build_scvt_mesh` defaults to `12`) so generator points coincide with spherical Voronoi centroids. Total cell count $N_c$ (12 pentagons and $N_c - 12$ hexagons), dual triangle count $N_v$, edge count $N_e$, and exact spherical triangle area $A_\triangle$ (Eriksson's formula) are:

$$
\begin{aligned}
N_c &= 10\cdot 4^g + 2, \qquad N_v = 2N_c - 4, \qquad N_e = 3N_c - 6, \\
A_\triangle(\mathbf{a},\mathbf{b},\mathbf{c}) &= 2\operatorname{atan2}\!\Big(|\mathbf{a}\cdot(\mathbf{b}\times\mathbf{c})|,\ \max\big(1 + \mathbf{a}\cdot\mathbf{b} + \mathbf{b}\cdot\mathbf{c} + \mathbf{c}\cdot\mathbf{a},\ 10^{-15}\big)\Big)
\end{aligned} \tag{2.1}
$$

Each Voronoi polygon cell $c$ is decomposed around its generator $\mathbf{r}_c$ into $2\deg(c)$ spherical sub-triangles $(\mathbf{r}_c, \mathbf{v}_{\mathrm{start},e}, \mathbf{r}_e)$ and $(\mathbf{r}_c, \mathbf{r}_e, \mathbf{v}_{\mathrm{end},e})$ bounded by dual vertices and edge midpoints $\mathbf{r}_e$, yielding the exact spherical-excess Voronoi cell area $A_c$ that closes the discrete global surface area and Gauss divergence theorem to `float64` machine precision:

$$
N_{\mathrm{Lloyd}}(g) = \begin{cases} 10, & g \le 7, \\ 4, & g = 8, \\ 2, & g \ge 9, \end{cases} \qquad A_c = R_E^2 \sum_{e \in E(c)} \Big[A_\triangle(\mathbf{r}_c, \mathbf{v}_{\mathrm{start},e}, \mathbf{r}_e) + A_\triangle(\mathbf{r}_c, \mathbf{r}_e, \mathbf{v}_{\mathrm{end},e})\Big], \qquad \sum_{c=1}^{N_c} A_c = 4\pi R_E^2 \tag{2.1a}
$$

Each edge $e$ connects adjacent cells $(c_0, c_1)$ and dual vertices $(v_0, v_1)$ with mutually orthogonal unit normal $\mathbf{n}_e$ ($c_0\to c_1$) and unit tangent $\mathbf{t}_e = \mathbf{r}_e\times\mathbf{n}_e$. Primal great-circle center distance $d_e$, dual Voronoi edge length $l_e$, and diamond area $A_e$ (partitioned into equal dual-primal kite overlap weights $w_{c,e} = \frac{1}{4}d_e l_e$ on each side of edge $e$) are:

$$
\begin{aligned}
d_e &= R_E\arccos(\mathbf{r}_{c_0}\cdot\mathbf{r}_{c_1}), \\
l_e &= R_E\arccos(\mathbf{v}_0\cdot\mathbf{v}_1), \\
A_e &= \frac{1}{2}\,d_e l_e
\end{aligned} \tag{2.2}
$$

Mass and thermodynamic scalars are stored at Voronoi cell centers and normal velocity $u_e$ at edge midpoints (orthogonal Arakawa C-grid; see Section 8 for selectable `"a"` and `"ac"` horizontal discretizations). In superparameterized runs, each host cell embeds a periodic 2D/3D CRM with configurable horizontal spacing $\Delta x = \Delta y$ (`crm_dx`, default $2\ \mathrm{km}$) and column array (`crm_nx` $\times$ `crm_ny`, default $32 \times 1$), coupled to independent subgrid land tiles (MAML, default `crm_sfc_tiles = 8` tiles per host cell, or 1:1 with CRM columns when `crm_sfc_tiles = 0`).

The SCVT Voronoi Arakawa C-grid exhibits the following structural advantages and numerical limitations, together with AOBA's stabilization measures:
- Advantages:
  1. Absence of polar singularities and quasi-uniform resolution: unlike latitude–longitude grids, meridian convergence at the poles does not occur, eliminating polar filters and maintaining a uniform global advective/acoustic CFL time step.
  2. Exact primal–dual orthogonality and global conservation: Voronoi edges are orthogonal to primal segments joining cell centers, permitting concise second-order finite-volume divergence and horizontal pressure-gradient operators that satisfy the discrete Gauss divergence theorem ($\sum_i A_i (\nabla\cdot F)_i \equiv 0$) to machine precision.
  3. Isotropic wave dispersion and exact energy conservation: the Arakawa C-grid provides accurate inertia–gravity wave dispersion relative to the Rossby deformation radius, and skew-symmetric TRiSK Coriolis weights (Eq. 2.5) preserve steady geostrophic modes and kinetic energy (Thuburn et al., 2009; Ringler et al., 2010).
  4. Smooth variable-resolution extensibility: centroidal Voronoi tessellations generalize naturally to regionally refined meshes via a spatial density function without hanging nodes.
- Limitations and mitigations in AOBA:
  1. Computational modes from the 2:1 vorticity-to-mass DOF mismatch (Thuburn, 2008; Gassmann, 2011): hexagonal meshes possess $N_e \approx 3N_c$ edge velocities and $N_v \approx 2N_c$ dual-triangle vorticity DOFs per $N_c$ mass DOFs, admitting spurious grid-scale inertia–gravity and stationary Rossby modes (Hollingsworth-type instability). AOBA combines exact skew-symmetric TRiSK weights (and the metric-exact `"ac"` A/C hybrid mode) with scale-selective fourth-order hyperviscosity and horizontal divergence damping (Section 8.2) to suppress grid-scale noise without damping synoptic waves.
  2. Local first-order tangential reconstruction accuracy and pentagon imprinting (Peixoto, 2016; Gassmann, 2018): near the 12 pentagonal cells or where primal and dual edge midpoints are offset, TRiSK tangential velocity reconstruction degrades locally to first order. AOBA applies Lloyd SCVT relaxation (Eq. 2.1a) so generators match Voronoi centroids, minimizing geometric distortion and pentagon imprinting.
  3. Indirect memory access overhead: unstructured cell–edge gather/scatter and 10-edge TRiSK stencils incur higher memory-indexing overhead than structured grids; `_spherical_hilbert_order` maps unit-sphere coordinates onto the six cubed-sphere faces via an equiangular projection $\xi = \frac{1}{2}(1 + \frac{4}{\pi}\arctan u)$, $\eta = \frac{1}{2}(1 + \frac{4}{\pi}\arctan v)$ onto a $2^{16} \times 2^{16}$ grid, encodes a 32-bit 2D Hilbert curve index $h_{32}$, and sorts Voronoi cells, dual vertices, and edge midpoints by the 64-bit key `(face << 32) | h32` (`median |c_1 - c_0| ≈ 3`) to maximize GPU L1/L2 cache locality alongside batched tensor gathers and fused Metal/CUDA kernels.

![Figure 2.1: Horizontal SCVT-CRM Multi-Scale Mesh and Vertical Charney-Phillips Staggering](assets/fig_02_grid_staggering.svg)

### 2.2 Discrete SCVT Operators, Skew-Symmetric TRiSK Weights & Wind Reconstruction

Cell-centered divergence $(\nabla\cdot F)_i$ and dual-vertex relative vorticity $\zeta_v$ follow Ringler et al. (2010):

$$
\begin{aligned}
(\nabla\cdot F)_i &= \frac{1}{A_i}\sum_{e\in E(i)} s_{i,e}\,l_e F_e, \\
\zeta_v &= \frac{1}{A_v}\sum_{e\in E(v)} s_{v,e}\,d_e u_e
\end{aligned} \tag{2.3}
$$

The corresponding edge vector Laplacian $(\nabla^2 u)_e$ and cell scalar Laplacian $(\nabla^2\phi)_i$ are given by:

$$
\begin{aligned}
(\nabla^2 u)_e &= \frac{(\nabla\cdot u)_{c_1} - (\nabla\cdot u)_{c_0}}{d_e} - \frac{\zeta_{v_1} - \zeta_{v_0}}{\max(l_e, 100)}, \\
(\nabla^2 \phi)_i &= \nabla\cdot\!\left(\frac{\phi_{c_1}-\phi_{c_0}}{d_e}\right)
\end{aligned} \tag{2.4}
$$

where $A_i, A_v$ are cell and dual-triangle areas, and $s_{i,e}, s_{v,e} \in \{+1, -1\}$ are outward normal and counterclockwise circulation signs. Tangential velocity reconstruction weights $w_{e,e'}$ (Thuburn et al., 2009; Ringler et al., 2010, Eq. 23) are built from cumulative kite-area fractions $t_{e,e'}$ around each cell $i \in \{c_0, c_1\}$ and explicitly skew-symmetrized so Coriolis work vanishes to floating-point precision:

$$
\begin{aligned}
w_{e,e'}^{\mathrm{raw}} &= s_{i,e}\,s_{i,e'}\,t_{e,e'}\,\frac{l_{e'}}{d_e}, \\
w_{e_1,e_2} &= \frac{g_{e_1} w_{e_1,e_2}^{\mathrm{raw}} - g_{e_2} w_{e_2,e_1}^{\mathrm{raw}}}{2 g_{e_1}}, \qquad g_e = l_e d_e \implies l_{e_1}d_{e_1}w_{e_1,e_2} + l_{e_2}d_{e_2}w_{e_2,e_1} = 0
\end{aligned} \tag{2.5}
$$

Cell-centered zonal/meridional wind reconstruction $(u_i, v_i)$ (Perot, 2000; Ringler et al., 2010, Eq. 29) and edge-normal tendency projection $v_e$ are:

$$
\begin{aligned}
(u_i, v_i) &= \frac{1}{A_i}\sum_{e\in E(i)} \frac{1}{2}\,d_e l_e u_e \big(\mathbf{n}_e\cdot\hat{\mathbf{e}}_\lambda,\ \mathbf{n}_e\cdot\hat{\mathbf{e}}_\phi\big), \\
v_e &= \frac{1}{2}\Big[(u_{c_0}+u_{c_1})(\mathbf{n}_e\cdot\hat{\mathbf{e}}_\lambda) + (v_{c_0}+v_{c_1})(\mathbf{n}_e\cdot\hat{\mathbf{e}}_\phi)\Big]
\end{aligned} \tag{2.6}
$$

### 2.3 `Earth2014` Surface Aggregation and Lott–Miller Subgrid Orographic Tensor

5-arc-minute ($2160\times 4320$) `Earth2014` datasets (`SUR2014`, `ICE2014`, `TBI2014`, `BED2014`; Hirt & Rexer, 2015) are aggregated with $\cos\phi$ area weights onto nearest Voronoi cells. Cells with ocean fraction $f_{\mathrm{ocn}} \ge 0.5$ are classified as ocean (`SURF_OCEAN=0`), remaining cells with ice-sheet fraction $f_{\mathrm{ice}} \ge f_{\mathrm{land}}$ as ice sheets (`SURF_ICESHEET=2`), and the remainder as land (`SURF_LAND=1`). Along with mean elevation $z_{\mathrm{topo}}$ and bedrock elevation $z_{\mathrm{bed}}$, the minimum non-ocean pixel elevation $z_{\min,\mathrm{land}}$ within each cell (falling back to $z_{\mathrm{topo}}$ over ocean or empty cells) is recorded to represent valley-floor elevation for Priority-Flood river routing and closed-depression floodplain/lake inundation analysis (Section 7). From high-resolution topographic gradient second moments $(K, M, L)$, the Lott & Miller (1997, App. A) subgrid standard deviation $\mu$, principal ridge orientation $\psi$, anisotropy ratio $\gamma$ ($\gamma=1$ isotropic, $\gamma\to 0$ linear ridge), and RMS slope $\sigma$ are computed:

$$
\begin{aligned}
K &= \frac{1}{2}\big(\overline{h_x^2} + \overline{h_y^2}\big), \qquad M = \frac{1}{2}\big(\overline{h_x^2} - \overline{h_y^2}\big), \qquad L = \overline{h_x h_y}, \\
\mu &= \sqrt{\max(\overline{h^2} - \bar{h}^2, 0)}, \qquad \psi = \frac{1}{2}\operatorname{atan2}(L, M), \\
\gamma &= \sqrt{\frac{\max(K - \sqrt{M^2+L^2},\ 0)}{\max(K + \sqrt{M^2+L^2},\ 10^{-12})}}, \qquad \sigma = \sqrt{\overline{h_x^2} + \overline{h_y^2}}
\end{aligned} \tag{2.7}
$$

Resolved land topography $z_{\mathrm{topo}}$ undergoes two passes of weighted Laplacian smoothing to eliminate grid-scale pressure-gradient noise:

$$
z_i^{(m+1)} = 0.75\,z_i^{(m)} + \frac{0.25}{\deg(i)}\sum_{j\in N(i)} z_j^{(m)} \qquad (m = 0, 1) \tag{2.8}
$$

where $N(i)$ is the neighbor set of cell $i$ and $\deg(i) \in \{5, 6\}$ is its degree.

### 2.4 Charney–Phillips Vertical Grid, Hybrid Stretching, Klemp STF Coordinate & Sponge (`src/aoba/vertical_grid.py`)

Both host and CRM share a Charney–Phillips staggered vertical grid placing vertical velocity $w$ and interface heights $z_w$ on $N_z + 1$ half-levels, and density, pressure, horizontal winds, moist potential temperature, and tracers at $N_z$ full-level centers $z_{c,k} = \frac{1}{2}(z_{w,k}+z_{w,k+1})$. Reference computational layer thicknesses $\Delta\zeta_k$ (initialized in `float64`; default $N_z = 64$, $z_{\mathrm{top}} = 90\ \mathrm{km}$, $\Delta z_{\min} = 60\ \mathrm{m}$) follow a hybrid power-law stretching (gentle $s^{1.35}$ in the boundary layer and steep $s^{4.2}$ aloft):

$$
\begin{aligned}
s_k &= \frac{k}{\max(N_z - 1, 1)}, \qquad S_k = 0.38\,s_k^{1.35} + 0.62\,s_k^{4.2}, \\
\Delta\zeta_k &= \Delta z_{\min} + \frac{z_{\mathrm{top}} - N_z \Delta z_{\min}}{\sum_{j=0}^{N_z-1} S_j}\,S_k
\end{aligned} \tag{2.9}
$$

To minimize horizontal pressure-gradient errors over steep orography while keeping high-top stratospheric and mesospheric coordinate surfaces above $24\ \mathrm{km}$ flat, the Smoothed Terrain-Following (STF) coordinate applies the Klemp (2011, Eqs. 4 & 7) cosine-power decay $A(\zeta_w)$ over $z_{\mathrm{atten}} = \min(z_{\mathrm{top}}, 24\ \mathrm{km})$ (default $p =$ `terrain_scale_exp` $= 1.5$) with minimum-thickness compression protection ($\gamma_{\min} = 0.20$):

$$
\begin{aligned}
z_{\mathrm{atten}} &= \min(z_{\mathrm{top}},\ 24000\ \mathrm{m}), \qquad A(\zeta_w) = \left[\cos\!\left(\frac{\pi}{2}\,\min\!\left(\frac{\zeta_w}{z_{\mathrm{atten}}},\ 1\right)\right)\right]^{2p}, \\
z_{w,k} &= \max\!\Big(\zeta_{w,k} + A(\zeta_{w,k})h_s,\ z_{w,k-1} + \gamma_{\min}\Delta\zeta_{c,k-1}\Big)
\end{aligned} \tag{2.10}
$$

To damp upward-propagating internal gravity waves below the rigid lid, a $\sin^2$ Rayleigh sponge layer ($\tau_{\mathrm{sp,min}} = 900\ \mathrm{s}$) acts above the capped effective base $z_{\mathrm{sp,eff}} = \min(z_{\mathrm{sponge\_base}}, 0.86\,z_{\mathrm{top}})$ (default `z_sponge_base = 64 km`). In high-top configurations ($z_{\mathrm{top}} > 32\ \mathrm{km}$), an implicit vertical-velocity wave-absorbing profile ($\tau_{w,\min} = 10\ \mathrm{s}$ above $z_{\mathrm{sp},w} = \min(z_{\mathrm{sponge\_base}}, 0.72\,z_{\mathrm{top}})$; Klemp et al., 2008, Eq. 12) additionally suppresses rigid-lid reflections without braking mean horizontal flow:

$$
\begin{aligned}
z_{\mathrm{sp,eff}} &= \min(z_{\mathrm{sponge\_base}},\ 0.86\,z_{\mathrm{top}}), \\
\gamma_r(\zeta) &= \frac{1}{\tau_{\mathrm{sp,min}}}\sin^2\!\left(\frac{\pi}{2}\,\operatorname{clamp}\!\left(\frac{\zeta - z_{\mathrm{sp,eff}}}{\max(z_{\mathrm{top}} - z_{\mathrm{sp,eff}}, 1)},\ 0,\ 1\right)\right), \\
\gamma_{r,w}(\zeta_w) &= \max\!\left(\gamma_r(\zeta_w),\ \frac{\mathbb{I}[z_{\mathrm{top}} > 32\ \mathrm{km}]}{\tau_{w,\min}}\sin^2\!\left(\frac{\pi}{2}\,\operatorname{clamp}\!\left(\frac{\zeta_w - z_{\mathrm{sp},w}}{\max(z_{\mathrm{top}} - z_{\mathrm{sp},w}, 1)},\ 0,\ 1\right)\right)\right)
\end{aligned} \tag{2.11}
$$

For embedded periodic CRMs in high-top configurations ($z_{\mathrm{top}} > 32\ \mathrm{km}$), separate perturbation-only upper gravity-wave sponge profiles `crm_sponge_w` ($\tau_{\mathrm{crm},w} = 20\ \mathrm{s}$) and `crm_sponge_c` ($\tau_{\mathrm{crm},c} = 90\ \mathrm{s}$) activate above $z_{\mathrm{crm,sp}} = \min(z_{\mathrm{sponge\_base}}, 26{,}000\ \mathrm{m})$ to absorb trapped convective gravity waves before $1/\sqrt{\rho}$ amplification while leaving host-mean fields unattenuated:

$$
\begin{aligned}
z_{\mathrm{crm,sp}} &= \min(z_{\mathrm{sponge\_base}},\ 26000\ \mathrm{m}), \\
\gamma_{\mathrm{crm},w}(\zeta_w) &= \max\!\left(\gamma_{r,w}(\zeta_w),\ \frac{\mathbb{I}[z_{\mathrm{top}} > 32\ \mathrm{km}]}{20\ \mathrm{s}}\sin^2\!\left(\frac{\pi}{2}\,\operatorname{clamp}\!\left(\frac{\zeta_w - z_{\mathrm{crm,sp}}}{\max(z_{\mathrm{top}} - z_{\mathrm{crm,sp}}, 1)},\ 0,\ 1\right)\right)\right), \\
\gamma_{\mathrm{crm},c}(\zeta_c) &= \max\!\left(\gamma_r(\zeta_c),\ \frac{\mathbb{I}[z_{\mathrm{top}} > 32\ \mathrm{km}]}{90\ \mathrm{s}}\sin^2\!\left(\frac{\pi}{2}\,\operatorname{clamp}\!\left(\frac{\zeta_c - z_{\mathrm{crm,sp}}}{\max(z_{\mathrm{top}} - z_{\mathrm{crm,sp}}, 1)},\ 0,\ 1\right)\right)\right)
\end{aligned} \tag{2.11a}
$$

---

## 3. Moist Compressible Thermodynamics & Mixed-Phase Saturation Adjustment

### 3.1 Compressible Equation of State and Condensate Loading (`src/aoba/thermodynamics.py`)

The compressible nonhydrostatic dynamical core prognoses dry-air density $\rho_d$ and moist potential temperature $\theta_m$ (Skamarock et al., 2012, Eqs. 5–6), from which the dimensionless density-potential-temperature ratio $\xi$ and Exner pressure $\Pi$ are diagnosed as:

$$
\theta_m = \theta\left(1 + \frac{R_v}{R_d} q_v\right), \qquad \xi = \max\!\left(\frac{R_d\rho_d\theta_m}{p_0},\ 10^{-8}\right), \qquad \Pi = \xi^{R_d / c_{vd}} \tag{3.1}
$$

Total pressure $p$ and absolute temperature $T$ then follow directly:

$$
p = p_0\,\xi^{\gamma_d} = p_0\,\xi\,\Pi, \qquad T = \frac{\Pi\,\theta_m}{1 + (R_v / R_d)\max(q_v, 0)}, \qquad \gamma_d = \frac{c_{pd}}{c_{vd}} \approx 1.400 \tag{3.2}
$$

Total moist air density $\rho_{\mathrm{tot}}$ entering buoyancy and pressure-gradient forces includes water vapor and all condensate loading (cloud liquid $q_c$, cloud ice $q_i$, and precipitation $q_p$):

$$
\rho_{\mathrm{tot}} = \rho_d\left(1 + q_v + q_c + q_i + q_p\right) \tag{3.3}
$$

### 3.2 Saturation Vapor Pressure and Mixed-Phase Partitioning

Saturation vapor pressures over liquid water $e_{sw}(T)$ (Bolton, 1980, Eq. 10) and over ice $e_{si}(T)$ (Murray, 1967) are evaluated as:

$$
e_{sw}(T) = 611.2\exp\!\left(\frac{17.67(T - 273.15)}{T - 29.65}\right), \qquad e_{si}(T) = 611.2\exp\!\left(\frac{21.8745584(T - 273.15)}{T - 7.66}\right) \tag{3.4}
$$

Across the mixed-phase transition zone ($T_{00n} = 240.15\ \mathrm{K}$ to $T_{0n} = 273.16\ \mathrm{K}$), a piecewise-linear liquid fraction $\omega_n(T)$ defines the mixed-phase saturation mixing ratio $q_{\mathrm{sat}}(T, p)$ and exact derivative $\partial q_{\mathrm{sat}}/\partial T$ (Khairoutdinov & Randall, 2003, Eqs. A8–A14):

$$
\omega_n(T) = \operatorname{clamp}\!\left(\frac{T - T_{00n}}{T_{0n} - T_{00n}},\ 0,\ 1\right), \qquad q_{sx}(T, p) = \frac{\varepsilon_w e_{sx}(T)}{\max(p - e_{sx}(T),\ 0.05 p)}, \qquad q_{\mathrm{sat}} = \omega_n q_{sw} + (1 - \omega_n) q_{si} \tag{3.5}
$$

### 3.3 Enthalpy-Conserving Newton–Raphson Saturation Adjustment and RCEMIP Sounding

Conserving liquid–ice temperature $T_{li}$ and total non-precipitating moisture $q_n = q_v + q_c + q_i$, equilibrium saturation temperature $T$ in supersaturated cells ($q_n > q_{\mathrm{sat}}(T_{li}, p)$) satisfies the enthalpy residual equation:

$$
\begin{aligned}
T_{li} &= T - \frac{L_{v0} q_c + L_{s0} q_i}{c_{pd}}, \\
L_{\mathrm{eff}}(T) &= \omega_n(T) L_{v0} + \big(1 - \omega_n(T)\big) L_{s0}, \\
f(T) &= T - T_{li} - \frac{L_{\mathrm{eff}}(T)}{c_{pd}}\max\!\big(q_n - q_{\mathrm{sat}}(T, p),\ 0\big) = 0
\end{aligned} \tag{3.6}
$$

Six damped vectorized Newton–Raphson iterations (`n_steps = max(n_iter, 6)`) solve $f(T) = 0$ while explicitly including the mixed-phase latent-heat transition slope inside the Jacobian $f'(T)$, clamping each step to $\Delta T \in [-40, +40]\ \mathrm{K}$, and confining iterates within the physical enthalpy root bracket $[T_{li},\ T_{li} + (L_{s0}/c_{pd})q_n]$:

$$
\begin{aligned}
f'(T) &= 1 + \frac{L_{\mathrm{eff}}(T)}{c_{pd}}\frac{\partial q_{\mathrm{sat}}}{\partial T} - \frac{\mathbf{1}_{(T_{00n}, T_{0n})}(L_{v0} - L_{s0})}{c_{pd}(T_{0n} - T_{00n})}\,q_{\mathrm{cond}}, \\
\Delta T^{(m)} &= \operatorname{clamp}\!\left(\frac{f(T^{(m)})}{\max(f'(T^{(m)}), 1)},\ -40,\ 40\right), \qquad T^{(m+1)} = \operatorname{clamp}\!\left(T^{(m)} - \Delta T^{(m)},\ T_{li},\ T_{li} + \frac{L_{s0}}{c_{pd}}q_n\right)
\end{aligned} \tag{3.7}
$$

Upon convergence, total condensate $q_{\mathrm{cond}}$ and phase mixing ratios $(q_v, q_c, q_i)$ are determined as:

$$
\begin{aligned}
q_{\mathrm{cond}} &= \max\!\big(q_n - q_{\mathrm{sat}}(T, p),\ 0\big), \\
q_v &= q_n - q_{\mathrm{cond}}, \qquad q_c = \omega_n(T)\,q_{\mathrm{cond}}, \qquad q_i = \big(1 - \omega_n(T)\big)\,q_{\mathrm{cond}}
\end{aligned} \tag{3.8}
$$

For idealized radiative–convective equilibrium benchmarks, `rcemip_analytic_sounding` implements the exact Wing et al. (2018, Sec. 3.2.3, Eqs. 2–5 & Table 2) analytical tropical moist hydrostatic sounding ($z_t = 15\ \mathrm{km}$, virtual temperature lapse rate $\Gamma = 6.7 \times 10^{-3}\ \mathrm{K\ m^{-1}}$, $z_{q1} = 4\ \mathrm{km}$, $z_{q2} = 7.5\ \mathrm{km}$, $q_t = 10^{-14}\ \mathrm{kg\ kg^{-1}}$, $p_{\mathrm{sfc}} = 1014.8\ \mathrm{hPa}$):

$$
\begin{aligned}
q_{\mathrm{spec}}(z) &= \begin{cases} q_0\exp\!\left(-\dfrac{z}{z_{q1}}\right)\exp\!\left[-\left(\dfrac{z}{z_{q2}}\right)^2\right], & z \le z_t, \\ q_t, & z > z_t, \end{cases} \\
T_v(z) &= \begin{cases} T_{v0} - \Gamma z, & z \le z_t, \\ T_{vt}, & z > z_t, \end{cases} \qquad T(z) = \frac{T_v(z)}{1 + 0.608\,q_{\mathrm{spec}}(z)}, \\
p(z) &= \begin{cases} p_{\mathrm{sfc}}\left[\max\!\left(\dfrac{T_{v0} - \Gamma z}{T_{v0}},\ 10^{-4}\right)\right]^{g/(R_d \Gamma)}, & z \le z_t, \\ p_t\exp\!\left(-\dfrac{g(z - z_t)}{R_d T_{vt}}\right), & z > z_t, \end{cases} \qquad q_v(z) = \frac{q_{\mathrm{spec}}(z)}{\max(1 - q_{\mathrm{spec}}(z),\ 0.5)}
\end{aligned} \tag{3.9}
$$

where $q_0 = 0.01200$, $0.01865$, or $0.02400\ \mathrm{kg\ kg^{-1}}$ at $\mathrm{SST} = 295, 300, 305\ \mathrm{K}$ respectively (or $q_0 = 0.80\,\varepsilon_w e_{sw}(\mathrm{SST})/(p_{\mathrm{sfc}} - e_{sw}(\mathrm{SST}))$ otherwise), $T_{v0} = \mathrm{SST}(1 + 0.608\,q_0)$, $T_{vt} = T_{v0} - \Gamma z_t$, and $p_t = p_{\mathrm{sfc}}(T_{vt}/T_{v0})^{g/(R_d\Gamma)}$. From $(p, T, q_v)$, moist potential temperature $\theta_m = (T/\Pi)(1 + (R_v/R_d)q_v)$ and dry-air density $\rho_d = p/[R_d T(1 + (R_v/R_d)q_v)]$ are initialized in exact hydrostatic balance at both full and half levels.

### 3.4 Universal Cross-Grid Surface-Aware Horizontal & Hydrostatic Vertical Restart Remapping (`scripts/run_aoba.py`)

Restart checkpoints support arbitrary cross-grid transitions across horizontal resolution (`glevel`), vertical levels (`nz`, `z_top`), CRM subgrid dimensions (`crm_nx`, `crm_ny`), and ocean resolution (`ocean_glevel`, `ocean_nz`), complementing the annual dynamic ice-sheet STF vertical remapping described in Section 11 (Eq. 11.3).

For horizontal atmospheric remapping, `_build_surface_aware_remap_idx` partitions source and target Voronoi cells by surface class $s \in \{0\ (\text{ocean}), 1\ (\text{land}), 2\ (\text{ice sheet})\}$ and performs `float64` 3D unit-sphere `cKDTree` nearest-neighbor queries strictly within matching surface classes (falling back to land class $1$ for ice-sheet targets if the source mesh lacked ice sheets, or global nearest-neighbor otherwise), preventing thermodynamic leakage across coastlines and ice margins. When `nc_old == nc_new` under space-filling-curve reordering (a 1-to-1 cell bijection $\pi$), `_build_same_res_edge_perm` reconstructs the source Delaunay dual topology via `ConvexHull` (`c0_old < c1_old`), matches unordered cell pairs $(\min(\pi(c_0), \pi(c_1)), \max(\pi(c_0), \pi(c_1)))$ to recover the exact edge permutation, and multiplies normal edge velocities $u_e$ by the orientation sign $s_e = +1$ if $\pi(c_{0,\mathrm{new}}) < \pi(c_{1,\mathrm{new}})$ else $-1$ (while cell-centered winds are interpolated and projected onto target edges when horizontal resolution changes).

In the vertical, `_remap_thermo_columns` diagnoses $(p_{\mathrm{old}}, T_{\mathrm{old}})$ in `float64` and piecewise-linearly interpolates $(\ln p, T, q_v, q_c, q_i, q_p)$ in geometric altitude $z_c$. Below coarse source terrain ($z < z_{\mathrm{bot,old}}$), temperature extrapolates downward along the standard $0.0065\ \mathrm{K\ m^{-1}}$ tropospheric lapse rate with zero condensate and downward hydrostatic pressure integration. Above the source model top ($z > z_{\mathrm{top,old}}$), `_stratosphere_temp_extension` applies a continuous piecewise U.S. Standard Atmosphere (1976) temperature offset $\Delta T_{\mathrm{US76}}(z) - \Delta T_{\mathrm{US76}}(z_{\mathrm{top,old}})$ with dry stratospheric moisture $q_v \in [10^{-7}, 4 \times 10^{-6}]\ \mathrm{kg\ kg^{-1}}$ and zero condensate. On horizontal resolution changes (`rebalance_hydrostatic = True`), the column enforces the exact discrete trapezoidal hydrostatic balance of the HEVI dynamical core to eliminate top-layer acoustic shocks, and horizontal winds above $z_{\mathrm{top,old}}$ decay exponentially with a $12\ \mathrm{km}$ scale height:

$$
\begin{aligned}
\Delta T_{\mathrm{US76}}(z) &= \begin{cases}
0, & z \le 20\ \mathrm{km}, \\
0.0010\,(z - 20000), & 20 < z \le 32\ \mathrm{km}, \\
12.0 + 0.0028\,(z - 32000), & 32 < z \le 47\ \mathrm{km}, \\
54.0, & 47 < z \le 51\ \mathrm{km}, \\
54.0 - 0.0028\,(z - 51000), & 51 < z \le 71\ \mathrm{km}, \\
\max\!\big(-2.0 - 0.0020\,(z - 71000),\ -32.0\big), & z > 71\ \mathrm{km},
\end{cases} \\
T_{\mathrm{below}}(z) &= \operatorname{clamp}\!\big(T_{\mathrm{old},0} + 0.0065\,(z_{\mathrm{bot,old}} - z),\ 180,\ 330\big), \\
T_{\mathrm{above}}(z) &= \operatorname{clamp}\!\big(T_{\mathrm{old,top}} + \Delta T_{\mathrm{US76}}(z) - \Delta T_{\mathrm{US76}}(z_{\mathrm{top,old}}),\ 180,\ 285\big), \\
p_k^{\mathrm{dn}} &= p_{k+1}\exp\!\left(\frac{g(z_{k+1} - z_k)}{R_d\,\overline{T}_{v,k+1/2}}\right), \qquad p_k^{\mathrm{rebal}} = \frac{p_{k-1} - \frac{1}{2}g\,\Delta z_k\,\rho_{\mathrm{tot},k-1}}{1 + \frac{1}{2}g\,\Delta z_k\,\dfrac{1 + q_{\mathrm{tot},k}}{R_d T_k\big(1 + (R_v/R_d)q_{v,k}\big)}}, \\
\rho_{d,k} &= \frac{p_k}{R_d T_k\big(1 + (R_v/R_d)q_{v,k}\big)}, \qquad \theta_{m,k} = \frac{p_0}{R_d \rho_{d,k}}\left(\frac{p_k}{p_0}\right)^{1/\gamma_d}, \qquad \mathbf{u}_{\mathrm{remap}}(z) = \mathbf{u}_{\mathrm{interp}}(z)\exp\!\left(-\frac{\max(z - z_{\mathrm{top,old}},\ 0)}{12000}\right)
\end{aligned} \tag{3.10}
$$

where $q_{\mathrm{tot},k} = q_{v,k} + q_{c,k} + q_{i,k} + q_{p,k}$, $\Delta z_k = z_k - z_{k-1}$, and $p_k^{\mathrm{rebal}}$ falls back to the exponential hydrostatic update $p_{k-1}\exp[-g\Delta z_k / (R_d \overline{T}_{v,k-1/2})]$ whenever $p_k^{\mathrm{rebal}} \le 0.1\,p_{k-1}$.

For 3D OGCM state fields (`_build_wet_ocean_remap_idx`, `_forward_fill_wet_downward`, `_remap_ocean_3d_field`), each target ocean column is mapped horizontally to its nearest surface-wet source column $i_{\mathrm{wet}}(i)$ ($M_{\mathrm{wet},0}^{\mathrm{old}} > 0.5$), deepest wet source values are propagated downward into dry bathymetry cells ($k = 1, \dots, N_z^{\mathrm{old}} - 1$) prior to piecewise-linear vertical interpolation $\mathcal{I}_z$, and the remapped 3D field is masked by the target bathymetry mask $M_{\mathrm{wet},k,i}^{\mathrm{new}}$:

$$
\tilde{\psi}_{k,i} = \begin{cases} \psi_{k,i_{\mathrm{wet}}(i)}^{\mathrm{old}}, & M_{\mathrm{wet},k,i_{\mathrm{wet}}(i)}^{\mathrm{old}} > 0.5, \\ \tilde{\psi}_{k-1,i}, & M_{\mathrm{wet},k,i_{\mathrm{wet}}(i)}^{\mathrm{old}} \le 0.5, \end{cases} \qquad \psi_{k,i}^{\mathrm{new}} = \mathbb{I}\!\big[M_{\mathrm{wet},k,i}^{\mathrm{new}} > 0.5\big]\,\mathcal{I}_z\!\big(\tilde{\psi}_{\cdot,i};\, z^{\mathrm{old}} \to z^{\mathrm{new}}\big)_k \tag{3.11}
$$

---

---

## 4. Atmospheric Radiative Transfer: Selectable Schemes (`rad_scheme`), 3D TICA & Subcolumn Cloud Overlap

### 4.1 Selectable Radiation Scheme Hierarchy (`rad_scheme`)

`[forcing] rad_scheme` selects among four radiative transfer schemes sharing an identical interface for surface VIS/NIR direct and diffuse shortwave fluxes, PAR, downward longwave flux, TOA energy balance (ASR/OLR), and atmospheric heating rates. Instantaneous orbital insolation and diurnal-mean solar zenith cosine $\bar{\mu}_0$ follow Section 1.4 Eqs. (1.6)–(1.10) (where `compute_orbital_insolation` in `src/aoba/coupled_model.py` solves Kepler's equation to three Newton iterations, whereas standalone `compute_solar_zenith` in `src/aoba/radiation.py` uses the first-order eccentricity expansion $\lambda_s \approx M + 2e\sin M + \varpi$).

| `rad_scheme` | Spectral Resolution | Gas Absorption & Optics | Advantages | Limitations & Considerations |
| :--- | :--- | :--- | :--- | :--- |
| `"four_band"` | 4 bands (2 SW + 2 LW) | Lacis–Hansen $\mathrm{O}_3/\mathrm{H}_2\mathrm{O}$, analytic $\mathrm{CO}_2/\mathrm{H}_2\mathrm{O}$ LW, clouds, snow, dust | Lowest compute cost; zero external files; suited for idealized aquaplanets and rapid prototyping. | Omits $\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$ and 4 non-dust natural aerosols; band-overlap accuracy degrades under extreme $\mathrm{CO}_2$. |
| `"ckd"` | 16 bands / 50 $g$-pts | 6 SW (18 $g$) + 10 LW (32 $g$); $\mathrm{H}_2\mathrm{O}, \mathrm{CO}_2, \mathrm{CH}_4, \mathrm{N}_2\mathrm{O}, \mathrm{O}_3, \mathrm{O}_2$, clouds, snow, dust | Zero external tables; treats five major GHGs and water-vapor continua with balanced speed and accuracy for multi-decadal integrations. | Neglects LW cloud scattering and uses additive binary-gas overlap, leaving small forcing biases at extreme concentrations relative to RRTMGP. |
| `"ckd_hd"` | 16 base / 111 $g$-pts | 39 SW + 72 LW $g$-pts, Chou LW cloud backscatter enhancement, 5 natural + volcanic aerosols, snow | Self-contained (no external files) while integrating LW cloud scattering enhancement and band-resolved natural/volcanic aerosol optics in fused GPU kernels. | Roughly $2\times$ the radiative cost of `ckd`; absorption coefficients rely on $g$-point splitting rather than line-by-line HITRAN lookup tables. |
| `"rrtmgp"` *(default)* | 30 bands / 240 $g$-pts | Official HITRAN + MT\_CKD 4.1 (128 LW + 112 SW), 10 gases $(T, \ln p, \eta)$ including $\text{CFC-12}_{\mathrm{eq}}$ | Highest CMIP-grade accuracy with official HITRAN spectroscopy and exact binary-species $\eta$ overlap interpolation (GPU-accelerated). | Requires initial auto-download of BSD-3 coefficient files; highest compute cost among the four schemes; extrapolates Planck flux as $T^4$ below $160\ \mathrm{K}$ down to $100\ \mathrm{K}$ and clamps table lookups above $355\ \mathrm{K}$. |

![Figure 4.1: Atmospheric Radiative Transfer Physics and Selectable 4-Scheme Hierarchy](assets/fig_03_radiation_schemes.svg)

### 4.2 Shared Two-Stream Solvers (Toon et al., 1989) (`src/aoba/radiation.py`)

All four schemes solve shortwave transfer with the Toon et al. (1989) $\delta$-Quadrature $2N\times 2N$ tridiagonal two-stream solver (`toon_two_stream_sw`) and longwave transfer with the uncoupled pure-absorption ($\omega_0 = 0$) linear-in-$\tau$ two-stream sweep (`toon_two_stream_lw`), using top-down indexing ($n=0$ at TOA to $n=N-1$ at the surface).

For shortwave transfer, Joseph, Wiscombe & Weinman (1976) $\delta$-scaling ($f = g_0^2$) and Quadrature coefficients ($\mu_1 = 1/\sqrt{3}$; Toon et al., 1989, Table 1) are applied to layer optical depth $\tau$, single-scattering albedo $\omega_0$, and asymmetry factor $g_0$:

$$
\begin{aligned}
\tau' &= \max\!\big(\tau(1 - \omega_0 g_0^2),\ 10^{-7}\big), \\
\omega' &= \operatorname{clamp}\!\left(\frac{\omega_0(1 - g_0^2)}{1 - \omega_0 g_0^2},\ 0,\ 0.999999\right), \\
g' &= \frac{g_0 - g_0^2}{1 - g_0^2}
\end{aligned} \tag{4.1}
$$

Using these $\delta$-scaled optical properties, the Quadrature two-stream coefficients $(\gamma_1, \gamma_2, \gamma_3, \gamma_4)$ are given by:

$$
\begin{aligned}
\gamma_1 &= \frac{\sqrt{3}}{2}\big[2 - \omega'(1 + g')\big], \qquad \gamma_2 = \frac{\sqrt{3}}{2}\omega'(1 - g'), \\
\gamma_3 &= \frac{1}{2}\big(1 - \sqrt{3}\,g'\mu_0\big), \qquad \gamma_4 = 1 - \gamma_3
\end{aligned} \tag{4.2}
$$

Near secular resonance ($\lambda_{\mathrm{raw},n} \approx \mu_0^{-1}$), the raw eigenvalue $\lambda_{\mathrm{raw},n}$ is shifted outside a band of half-width $\varepsilon_{\mathrm{res}} = 2\times 10^{-3}\max(\mu_0^{-1}, 1)$ and $\gamma_{1,s,n} = \sqrt{\lambda_n^2 + \gamma_{2,n}^2}$ is recomputed so $\gamma_{1,s,n}^2 - \gamma_{2,n}^2 \equiv \lambda_n^2$ holds without cancellation. Semi-infinite reflectance $\Gamma_n$, cumulative optical depth $\tau_{c,n}$, homogeneous basis factors $(e_{1,n}, e_{2,n}, e_{3,n}, e_{4,n})$, and direct-beam particular solutions $C_n^\pm(\tau)$ are then formed as:

$$
\begin{aligned}
\lambda_{\mathrm{raw},n} &= \sqrt{\max(\gamma_{1,n}^2 - \gamma_{2,n}^2,\ 10^{-12})}, \qquad \varepsilon_{\mathrm{res}} = 2\times 10^{-3}\max(\mu_0^{-1},\ 1), \\
\lambda_n &= \begin{cases} \mu_0^{-1} + \operatorname{sgn}(\lambda_{\mathrm{raw},n} - \mu_0^{-1})\,\varepsilon_{\mathrm{res}}, & |\lambda_{\mathrm{raw},n} - \mu_0^{-1}| < \varepsilon_{\mathrm{res}}, \\ \lambda_{\mathrm{raw},n}, & \text{otherwise}, \end{cases} \qquad \gamma_{1,s,n} = \sqrt{\lambda_n^2 + \gamma_{2,n}^2}, \\
\Gamma_n &= \frac{\gamma_{2,n}}{\gamma_{1,s,n} + \lambda_n}, \qquad \tau_{c,n} = \sum_{j=0}^{n-1}\tau'_j, \\
e_{1,n} &= 1 + \Gamma_n e^{-\lambda_n\tau'_n}, \qquad e_{2,n} = 1 - \Gamma_n e^{-\lambda_n\tau'_n}, \qquad e_{3,n} = \Gamma_n + e^{-\lambda_n\tau'_n}, \qquad e_{4,n} = \Gamma_n - e^{-\lambda_n\tau'_n}
\end{aligned} \tag{4.3}
$$

The corresponding direct-beam particular solutions $C_n^\pm(\tau)$ are:

$$
C_n^\pm(\tau) = \frac{\omega'_n F_s\big[(\gamma_{1,s,n} \mp \mu_0^{-1})\gamma_{3/4,n} + \gamma_{4/3,n}\gamma_{2,n}\big]}{\lambda_n^2 - \mu_0^{-2}}\,e^{-(\tau_{c,n}+\tau)/\mu_0} \tag{4.4}
$$

Combining zero downward diffuse flux at TOA ($F_0^-(0) = 0$), interlayer continuity (Toon et al., 1989, Eqs. 39–43), and surface direct/diffuse reflection $(r_{\mathrm{dir}}, r_{\mathrm{dif}})$ yields a $2N\times 2N$ tridiagonal system solved by `solve_tridiagonal_batched`:

$$
F^\uparrow_N = r_{\mathrm{dir}}\,\mu_0 F_s\,e^{-\tau_{c,N}/\mu_0} + r_{\mathrm{dif}}\,F^\downarrow_{\mathrm{dif},N} \tag{4.5}
$$

For longwave transfer with diffusivity factor $D$ ($D=2$ in `four_band`, $D=1.66$ in `ckd`/`ckd_hd`, band-optimal secant angle in `rrtmgp`), the uncoupled linear-in-$\tau$ Planck sweep uses cancellation-free Taylor switching for small $\Delta\tau_{\mathrm{eff}}$:

$$
\begin{aligned}
\Delta\tau_{\mathrm{eff}} &= \operatorname{clamp}(D\tau,\ 10^{-6},\ 50), \qquad E = e^{-\Delta\tau_{\mathrm{eff}}}, \\
\alpha &= \begin{cases} -\operatorname{expm1}(-\Delta\tau_{\mathrm{eff}})/\Delta\tau_{\mathrm{eff}}, & \Delta\tau_{\mathrm{eff}} > 10^{-3}, \\ 1 - \frac{1}{2}\Delta\tau_{\mathrm{eff}} + \frac{1}{6}\Delta\tau_{\mathrm{eff}}^2, & \Delta\tau_{\mathrm{eff}} \le 10^{-3}, \end{cases} \\
w_1 &= 1 - \alpha, \qquad w_2 = \max(\alpha - E,\ 0)
\end{aligned} \tag{4.6}
$$

The resulting downward and upward longwave Planck fluxes satisfy:

$$
\begin{aligned}
F^\downarrow_{n+1} &= F^\downarrow_n E_n + w_{2,n} B_{\mathrm{top},n} + w_{1,n} B_{\mathrm{bot},n}, \\
F^\uparrow_N &= \epsilon_s B_s + (1 - \epsilon_s) F^\downarrow_N, \\
F^\uparrow_n &= F^\uparrow_{n+1} E_n + w_{1,n} B_{\mathrm{top},n} + w_{2,n} B_{\mathrm{bot},n}
\end{aligned} \tag{4.7}
$$

`ckd_hd` and `rrtmgp` employ the algebraically equivalent Fu & Liou (1992) linear-in-$\tau$ weight $w_{\mathrm{lin}}$:

$$
w_{\mathrm{lin}} = \begin{cases} \Delta\tau_{\mathrm{eff}}^{-1} - \dfrac{E}{1 - E}, & \Delta\tau_{\mathrm{eff}} > 10^{-3}, \\ \dfrac{1}{2} - \dfrac{\Delta\tau_{\mathrm{eff}}}{12}, & \Delta\tau_{\mathrm{eff}} \le 10^{-3} \end{cases} \tag{4.8}
$$

Layer radiative heating rates $Q_{\mathrm{rad},k}$ follow from vertical convergence of net upward flux $F^{\mathrm{net}} = F^\uparrow - F^\downarrow$:

$$
\begin{aligned}
Q_{\mathrm{rad},k} &= -\frac{F^{\mathrm{net}}_{k+1} - F^{\mathrm{net}}_k}{C_{\mathrm{layer},k}}, \\
C_{\mathrm{layer},k} &= c_{pd}\rho_{d,k}\Delta z_k
\end{aligned} \tag{4.9}
$$

### 4.3 Option 1: `rad_scheme = "four_band"` (4-Band Analytical Radiation, `src/aoba/radiation.py`)

Partitions shortwave radiation into SW1 ($0.25\text{–}0.69\ \mu\mathrm{m}$, solar weight $f_{\mathrm{SW1}} = 0.459760$) and SW2 ($0.69\text{–}4.00\ \mu\mathrm{m}$, $f_{\mathrm{SW2}} = 0.540240$), and longwave radiation into non-window LW1 ($1-\beta = 0.680$) and the $8\text{–}12.5\ \mu\mathrm{m}$ atmospheric window LW2 ($\beta = 0.320$).

SW1 evaluates the spherical-shell air-mass factor $M(\mu_0)$ (Rodgers, 1967), Lacis & Hansen (1974, Eqs. 8–10) ozone UV+Chappuis absorptance $A_{\mathrm{oz}}(x)$ over cumulative slant path $x = M(\mu_0)\big(u_{\mathrm{O_3,above}} + \sum \Delta u_{\mathrm{O_3}}\big)$ (including the analytic overhead ozone column $u_{\mathrm{O_3,above}}\ [\mathrm{cm\text{-}NTP}]$ above model top $p_{\mathrm{top}}$ derived from the Wing et al. 2018 profile $p_{\mathrm{hPa}}^{g_2} e^{-p_{\mathrm{hPa}}/g_3}$ with $g_2 = 0.83209, g_3 = 11.3515\ \mathrm{hPa}$ to prevent spurious top-layer Hartley heating spikes), and Rayleigh scattering $\Delta\tau_{\mathrm{ray}}$; SW2 converts Lacis & Hansen (1974, Eq. 21) water-vapor absorptance $A_{\mathrm{wv}}(y)$ over slant pressure/temperature-scaled vapor path $y = \mu_0^{-1}\sum \Delta y_{\mathrm{wv}}$ into layer optical depths:

$$
\begin{aligned}
M(\mu_0) &= \frac{35}{\sqrt{1224\mu_0^2 + 1}}, \qquad \Delta\tau_{\mathrm{ray}} = 0.095\,\frac{\Delta p}{p_0}, \\
A_{\mathrm{wv}}(y) &= \frac{2.9\,y}{(1 + 141.5\,y)^{0.635} + 5.925\,y}
\end{aligned} \tag{4.10}
$$

The ozone absorptance $A_{\mathrm{oz}}(x)$, analytic overhead ozone column $u_{\mathrm{O_3,above}}$, and pressure/temperature-scaled water-vapor path increment $\Delta y_{\mathrm{wv}}$ are:

$$
\begin{aligned}
A_{\mathrm{oz}}(x) &= \frac{1.082\,x}{(1 + 138.6\,x)^{0.805}} + \frac{0.0658\,x}{1 + (103.6\,x)^3} + \frac{0.02118\,x}{1 + 0.042\,x + 3.23\times 10^{-4} x^2}, \\
u_{\mathrm{O_3,above}} &= \frac{\chi_{\mathrm{O_3,top}}\,(48.0 / 28.964)\,(p_{\mathrm{top}} / g)}{(g_2 + 1)\cdot 2.1415\times 10^{-2}}\left[1 + \min\!\left(\frac{p_{\mathrm{top,hPa}}}{g_3(g_2 + 2)},\ 0.8\right)\right]\ [\mathrm{cm\text{-}NTP}], \\
\Delta y_{\mathrm{wv}} &= 0.1\,q_v\,\Delta m_d\,\left(\frac{p}{p_0}\right)\sqrt{\frac{T_0}{\max(T,\ 180)}}\ [\mathrm{cm}]
\end{aligned} \tag{4.10a}
$$

Cloud shortwave optics combine Slingo (1989) liquid and Ebert & Curry (1992) ice parameterizations with the scale-aware Cahalan et al. (1994) subgrid cloud inhomogeneity factor $\chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}})$ ($W$ is $\mathrm{LWP}$ or $\mathrm{IWP}\ [\mathrm{g\ m^{-2}}]$, $r_e$ is effective radius $[\mu\mathrm{m}]$, $\chi_0 = \operatorname{clamp}(\chi_{\mathrm{base}}, 0.1, 1.0)$ with default `cloud_sw_inhomog = 0.72`, and longwave cloud inhomogeneity $\chi_{\mathrm{LW}} = r_{\mathrm{LW/SW}}\operatorname{clamp}(\chi_{\mathrm{SW}}, 0.1, 1.0)$ with `cloud_lw_inhomog_ratio` $= 0.88$):

$$
\begin{aligned}
\chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}}) &= \min\!\left(0.96,\ \chi_0 + (1 - \chi_0)\exp\!\left(-\frac{\max(\Delta x_{\mathrm{rad}},\ 50\ \mathrm{m})}{500\ \mathrm{m}}\right)\right), \\
\tau_{\mathrm{cld}} &= \chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}})\,W\left(a + \frac{b}{r_e}\right), \\
\omega_0 &= \operatorname{clamp}\big(1 - (c + d\,r_e),\ 0,\ 0.999999\big), \\
g &= e + f\,r_e
\end{aligned} \tag{4.11}
$$

Shared across all four radiation schemes (`src/aoba/coupled_model.py`), the radiative column spacing $\Delta x_{\mathrm{rad}}$ uses the area-equivalent CRM scale $\Delta x_{\mathrm{CRM,eff}}$ for full CRM columns and $\Delta x_{\mathrm{rad,sub}}$ for subgrid tiles ($N_{\mathrm{sub}} = N_{x,\mathrm{sub}} N_{y,\mathrm{sub}}$). When `six_class_2m` microphysics is active, precipitating snow ($q_s$) is coupled into cloud ice optics via `_combine_ice_snow_for_radiation` with subgrid inhomogeneity factor $f_{\mathrm{snow,rad}} = 0.14$ and snow effective radius $r_{e,s} = 135.0\ \mu\mathrm{m}$, conserving total optical cross-section:

$$
\begin{aligned}
\Delta x_{\mathrm{CRM,eff}} &= \begin{cases} \Delta x_{\mathrm{CRM}}, & N_{y,\mathrm{CRM}} > 1\ \text{(3D CRM)}, \\ \sqrt{\Delta x_{\mathrm{CRM}}\,\Delta x_{\mathrm{host}}}, & N_{y,\mathrm{CRM}} = 1\ \text{(2D curtain CRM)}, \end{cases} \\
\Delta x_{\mathrm{rad,full}} &= \begin{cases} \Delta x_{\mathrm{CRM,eff}}, & N_{\mathrm{CRM}} > 1, \\ \Delta x_{\mathrm{host}}, & N_{\mathrm{CRM}} = 1, \end{cases} \qquad
\Delta x_{\mathrm{rad,sub}} = \begin{cases} \dfrac{\Delta x_{\mathrm{host}}}{\sqrt{N_{\mathrm{sub}}}}, & N_{\mathrm{sub}} > 1, \\ \Delta x_{\mathrm{rad,full}}, & N_{\mathrm{sub}} = 1, \end{cases} \\
q_{i,\mathrm{rad}} &= q_i + f_{\mathrm{snow,rad}}\,q_s, \qquad r_{e,i,\mathrm{rad}} = \operatorname{clamp}\!\left(\frac{q_{i,\mathrm{rad}}}{\dfrac{q_i}{\max(r_{e,i},\ 10)} + \dfrac{f_{\mathrm{snow,rad}}\,q_s}{r_{e,s}}},\ 10.0,\ 135.0\right)\ [\mu\mathrm{m}]
\end{aligned} \tag{4.11a}
$$

Cloud LW absorption uses Stephens (1978) ($\kappa_{\mathrm{liq}} = 0.090\ \mathrm{m^2\ g^{-1}}$) and Ebert & Curry (1992) scaled by the diffusivity ratio $1.66/2.0 = 0.83$, and mineral dust uses Balkanski et al. (2007) ($k_{\mathrm{ext}} = 600/400$, $k_{\mathrm{abs}} = 100/150\ \mathrm{m^2\ kg^{-1}}$).

LW1 and LW2 gas optical depths include logarithmic $\mathrm{CO}_2$ ratio $r_{\mathrm{CO_2}}$, stratospheric $15\ \mu\mathrm{m}$ cooling $c_{\mathrm{strat}}$, LW2 $\mathrm{CO}_2$ wing overlap $\Delta\tau_{\mathrm{CO_2,LW2}}$, Roberts et al. (1976) water-vapor self-continuum absorption, and optional $9.6\ \mu\mathrm{m}$ ozone ($4.5\,m_{\mathrm{O_3}}$):

$$
\begin{aligned}
r_{\mathrm{CO_2}} &= \frac{\max(C_{\mathrm{CO_2}}, 1)}{284.3}, \\
\Delta\tau_{\mathrm{CO_2,LW1}} &= \max(0.02,\ 0.85 + 0.22\ln r_{\mathrm{CO_2}})\,\frac{\Delta(p^2)}{p_0^2} + (0.020 + c_{\mathrm{strat}})\,\frac{\Delta p}{p_0}, \\
\Delta\tau_{\mathrm{wv,LW1}} &= 0.30\left(\frac{p}{p_0}\right)^{0.55} q_v\,\Delta m_d
\end{aligned} \tag{4.12}
$$

The stratospheric $15\ \mu\mathrm{m}$ $\mathrm{CO}_2$ cooling term $c_{\mathrm{strat}}$ and LW2 window-wing $\mathrm{CO}_2$ overlap optical depth $\Delta\tau_{\mathrm{CO_2,LW2}}$ are given by:

$$
\begin{aligned}
c_{\mathrm{strat}} &= 0.22\max(0.20,\ 1 + 0.35\ln r_{\mathrm{CO_2}})\,e^{-p / 10000}\left[\max\!\left(\frac{10000}{\max(p,\ 50)},\ 1\right)\right]^{0.50}, \\
\Delta\tau_{\mathrm{CO_2,LW2}} &= \max(0,\ 0.015 + 0.024\ln r_{\mathrm{CO_2}})\,\frac{\Delta(p^2)}{p_0^2}
\end{aligned} \tag{4.12a}
$$

The LW2 $8\text{–}12.5\ \mu\mathrm{m}$ atmospheric window water-vapor self and foreign continuum optical depth is:

$$
\Delta\tau_{\mathrm{wv,LW2}} = \left(0.45\,\frac{e_v}{p_0}\exp\!\left[1800\left(\frac{1}{T} - \frac{1}{296}\right)\right] + 0.0025\,\frac{p}{p_0}\right)q_v\,\Delta m_d \tag{4.13}
$$

Surface photosynthetically active radiation $\mathrm{PAR}$ and photon flux density $\mathrm{PPFD}$ passed to terrestrial photosynthesis are:

$$
\mathrm{PAR} = 0.88\,F^\downarrow_{\mathrm{SW1,sfc}}, \qquad \mathrm{PPFD} = 4.57\,\mathrm{PAR} \quad [\mu\mathrm{mol\ m^{-2}\ s^{-1}}] \tag{4.14}
$$

### 4.4 Option 2: `rad_scheme = "ckd"` (16-Band / 50 $g$-Point Correlated-$k$, `src/aoba/radiation_ckd.py`)

Resolves 6 SW bands ($0.20\text{–}4.00\ \mu\mathrm{m}$, 18 $g$-points; $\mathrm{PAR} = 0.94\,F^\downarrow_{\mathrm{SW1,sfc}}$) and 10 LW bands (wavenumber edges $0, 350, 500, 630, 700, 820, 980, 1080, 1180, 1400, \infty\ \mathrm{cm^{-1}}$, 32 $g$-points) for $\mathrm{H}_2\mathrm{O}, \mathrm{CO}_2, \mathrm{CH}_4, \mathrm{N}_2\mathrm{O}, \mathrm{O}_3, \mathrm{O}_2$. Band Planck integrals use the 6-term Widger & Woodall (1976) series $F_{\mathrm{tail}}(\nu, T)$ so band emissions sum identically to $\sigma_{\mathrm{SB}} T^4$:

$$
\begin{aligned}
F_{\mathrm{tail}}(\nu, T) &= \frac{15}{\pi^4}\sum_{n=1}^{6}\frac{e^{-nx}}{n^4}\Big[(nx)^3 + 3(nx)^2 + 6(nx) + 6\Big], \\
x &= \frac{c_2 \nu}{\max(T, 100)}, \qquad c_2 = 1.438776877\ \mathrm{cm\ K}, \\
B_b(T) &= \sigma_{\mathrm{SB}} T^4\big[F_{\mathrm{tail}}(\nu_{b,\mathrm{low}}, T) - F_{\mathrm{tail}}(\nu_{b,\mathrm{high}}, T)\big]
\end{aligned} \tag{4.15}
$$

Stratospheric photolytic roll-off $s_{\mathrm{strat}}(p)$ scales $\mathrm{CH}_4$ and $\mathrm{N}_2\mathrm{O}$. Each LW $g$-point gas optical depth includes Voigt pressure floors and $\mathrm{CO}_2$ hot-band Boltzmann scaling; each SW $g$-point adds five-gas absorption ($\mathrm{O}_3, \mathrm{H}_2\mathrm{O}, \mathrm{CO}_2, \mathrm{CH}_4, \mathrm{O}_2$) with overhead ozone attenuation above $p_{\mathrm{top}}$, combined with band-specific water-vapor self and foreign continua $\tau_{b,\mathrm{cont}}$, clouds (Hu & Stamnes, 1993; Ebert & Curry, 1992), and dust, and summed over quadrature weights $w_{b,g}$:

$$
\begin{aligned}
s_{\mathrm{strat}}(p) &= \min\!\left(\frac{p}{8000},\ 1\right)^{0.38}, \\
\tau_{g,\mathrm{line}} &= k_{\mathrm{H_2O}}\!\left(\frac{p+80}{p_0}\right)^{\gamma_h}\!u_{\mathrm{H_2O}} + k_{\mathrm{CO_2}}\!\left(\frac{p+p_{\mathrm{vc}}}{p_0}\right)^{\gamma_c}\!e^{b_{T,c}(260^{-1}-T^{-1})} u_{\mathrm{CO_2}} \\
&\quad + k_{\mathrm{O_3}}\!\left(\frac{p+120}{p_0}\right)^{\gamma_o}\!u_{\mathrm{O_3}} + k_{\mathrm{CH_4}}\!\left(\frac{p+100}{p_0}\right)^{\gamma_m}\!s_{\mathrm{strat}} u_{\mathrm{CH_4}} + k_{\mathrm{N_2O}}\!\left(\frac{p+100}{p_0}\right)^{\gamma_n}\!s_{\mathrm{strat}} u_{\mathrm{N_2O}}
\end{aligned} \tag{4.16}
$$

Each shortwave $g$-point evaluates five-gas optical depth $\tau_{\mathrm{SW},b,g}$ and overhead ozone-attenuated TOA irradiance $F_{\mathrm{TOA},b,g}$ as:

$$
\begin{aligned}
\tau_{\mathrm{SW},b,g} &= \tau_{\mathrm{base},b} + k_{\mathrm{O_3},b,g}\,u_{\mathrm{O_3}} + k_{\mathrm{H_2O},b,g}\!\left(\frac{p+80}{p_0}\right)^{\gamma_h} u_{\mathrm{H_2O}} + k_{\mathrm{CO_2},b,g}\!\left(\frac{p+150}{p_0}\right)^{\gamma_c} u_{\mathrm{CO_2}} \\
&\quad + k_{\mathrm{CH_4},b,g}\!\left(\frac{p+100}{p_0}\right)^{\gamma_m} u_{\mathrm{CH_4}} + k_{\mathrm{O_2},b,g}\!\left(\frac{p}{p_0}\right)^{0.85} u_{\mathrm{O_2}}, \\
F_{\mathrm{TOA},b,g} &= w_{b,g}\,f_{\mathrm{SW},b}\,S_{\mathrm{TOA}}\,\exp\!\left(-\min\!\left(\frac{k_{\mathrm{O_3},b,g}\,u_{\mathrm{O_3,above}}}{\mu_0},\ 40\right)\right)
\end{aligned} \tag{4.16a}
$$

Combining the band water-vapor continuum $\tau_{b,\mathrm{cont}}$ and summing over quadrature weights $w_{b,g}$ yields the broadband fluxes:

$$
\begin{aligned}
\tau_{b,\mathrm{cont}} &= \Big[C_{\mathrm{self},b}\,e_{\mathrm{atm}}\,e^{1800(T^{-1}-296^{-1})} + C_{\mathrm{for},b}\,p_{\mathrm{atm}}\Big]\,u_{\mathrm{H_2O}}, \\
F^\pm(z) &= \sum_{b}\sum_{g=1}^{N_{g,b}} w_{b,g}\,F_{b,g}^\pm(z)
\end{aligned} \tag{4.17}
$$

### 4.5 Option 3: `rad_scheme = "ckd_hd"` (111 $g$-Point CKD-HD & Aerosol Direct Delta, `src/aoba/radiation_hd.py`)

Subdivides each base 16-band $g$-point via mean-preserving splits $(0.52w, 0.72k)$ and $(0.48w, 1.30k)$ with additional refinement in strongly absorbing LW $\mathrm{CO}_2$/$\mathrm{O}_3$ and SW UV bands to yield 111 $g$-points (39 SW + 72 LW; MSTRN11-class, Sekiguchi & Nakajima, 2008). Incorporates Chou et al. (1999) LW cloud backscatter absorption enhancement factors $\Lambda_{\mathrm{LW}} = (1.03, 1.04, 1.05, 1.05, 1.06, 1.08, 1.08, 1.07, 1.05, 1.04)$ (> 1.0 across the 10 LW bands) and band-scaled optical properties (Ångström $\alpha \approx 1.1$) for all five natural aerosols plus volcanic $\mathrm{H}_2\mathrm{SO}_4$.

For fast radiative coupling onto `four_band` and `ckd`, `apply_aerosol_rad_delta` (`src/aoba/radiation_hd.py`) evaluates aerosol direct radiative forcing via two clear-sky SW two-stream pairs (clean Rayleigh reference $\tau_{\mathrm{ref}} = 10^{-4}, \omega_{\mathrm{ref}} = 0.999$ vs Rayleigh + aerosol in VIS $f_{\mathrm{SW1}}$ and NIR $0.45\tau_a, f_{\mathrm{SW2}}$) that preserve flux positivity under thick clouds using downward transmittance ratios $T_{\mathrm{dn}}$ and above-cloud upward absorption $\Delta F_{\mathrm{up,cld},k}$, together with two full `toon_two_stream_lw` sweeps across the $f_{\mathrm{win}} = 0.32$ atmospheric window Planck fraction:

$$
\begin{aligned}
T_{\mathrm{dn},k} &= \operatorname{clamp}\!\left(\frac{F_{\mathrm{dn,aer},k}^{\mathrm{clr}}}{F_{\mathrm{dn,clean},k}^{\mathrm{clr}}},\ 0,\ 1.5\right), \qquad F_{\mathrm{dn,SW},k}^{\mathrm{new}} = F_{\mathrm{dn,SW},k}^{\mathrm{base}}\,T_{\mathrm{dn},k}, \\
w_{\mathrm{dn},k} &= \operatorname{clamp}\!\left(\frac{F_{\mathrm{dn,SW},k}^{\mathrm{base}}}{F_{\mathrm{dn,clean},k}^{\mathrm{clr}}},\ 0,\ 1.2\right), \qquad \tau_{\mathrm{abs,SW},j} = \big[f_{\mathrm{SW1}}(1 - \omega_V) + 0.45 f_{\mathrm{SW2}}(1 - \omega_N)\big]\tau_{a,\mathrm{SW},j}, \\
\Delta F_{\mathrm{up,cld},k} &= \max\!\big(F_{\mathrm{up,SW},k}^{\mathrm{base}} - F_{\mathrm{up,clean},k}^{\mathrm{clr}},\ 0\big)\operatorname{expm1}\!\left(-1.66\sum_{j \ge k}\tau_{\mathrm{abs,SW},j}\right), \\
F_{\mathrm{up,SW},k}^{\mathrm{new}} &= F_{\mathrm{up,SW},k}^{\mathrm{base}} + w_{\mathrm{dn},k}\big(F_{\mathrm{up,aer},k}^{\mathrm{clr}} - F_{\mathrm{up,clean},k}^{\mathrm{clr}}\big) + \Delta F_{\mathrm{up,cld},k}, \\
B_{\mathrm{win}}(T) &= 0.32\,\sigma_{\mathrm{SB}}\max(T, 100)^4, \qquad \Delta F_{\mathrm{LW}}^\pm = \mathcal{L}_{\mathrm{2s}}\!\left(\frac{1.66}{2}\tau_{a,\mathrm{LW}},\, B_{\mathrm{win}},\, \epsilon_s\right) - \mathcal{L}_{\mathrm{2s}}\big(0,\, B_{\mathrm{win}},\, \epsilon_s\big)
\end{aligned} \tag{4.18}
$$

The broadband 5-species natural aerosol + volcanic $\mathrm{H}_2\mathrm{SO}_4$ optical mixture $(\tau_{a,\mathrm{SW}}, \mathcal{S}_{a,\mathrm{SW}}, \mathcal{G}_{a,\mathrm{SW}}, \tau_{a,\mathrm{LW}})$ supplied to radiation combines hygroscopic water uptake $f_i(\mathrm{RH})$ (pure water scattering $\omega_w = 1, g_w = 0.78$ added to invariant dry absorption $\tau_{\mathrm{dry},i}(1 - \omega_{\mathrm{dry},i})$ across sea salt, sulfate, and OC; `src/aoba/aerosols.py`), dry black carbon, Balkanski et al. (2007) fine/coarse mineral dust ($\mathrm{MEE}_{550} = 1100, 450\ \mathrm{m^2\ kg^{-1}}$; bulk $\omega_{\mathrm{SW}} = 0.92, 0.95$; $g_{\mathrm{SW}} = 0.70, 0.65$; $k_{\mathrm{LW}} = 100, 150\ \mathrm{m^2\ kg^{-1}}$), and 15–100 hPa stratospheric volcanic $\mathrm{H}_2\mathrm{SO}_4$ ($k_{\mathrm{ext,SW}} = 3400\ \mathrm{m^2\ kg^{-1}}, \omega = 0.998, g = 0.72, k_{\mathrm{abs,LW}} = 135\ \mathrm{m^2\ kg^{-1}}$; `src/aoba/volcanic_solar.py`):

$$
\begin{aligned}
\tau_{\mathrm{dry},i} &= \mathrm{MEE}_{550,i}\,q_i\,\Delta m_d, \qquad \tau_{\mathrm{ext},i} = \tau_{\mathrm{dry},i}\,f_i(\mathrm{RH}), \\
\tau_{\mathrm{sca},i} &= \tau_{\mathrm{ext},i} - (1 - \omega_{\mathrm{dry},i})\tau_{\mathrm{dry},i}, \\
\tau_{a,\mathrm{SW}} &= \sum_i \tau_{\mathrm{ext},i} + \tau_{\mathrm{volc,SW}}, \qquad \mathcal{S}_{a,\mathrm{SW}} = \sum_i \tau_{\mathrm{sca},i} + \omega_{\mathrm{volc}}\tau_{\mathrm{volc,SW}}, \\
\mathcal{G}_{a,\mathrm{SW}} &= \sum_i \Big[g_{\mathrm{dry},i}\omega_{\mathrm{dry},i}\tau_{\mathrm{dry},i} + g_w(\tau_{\mathrm{ext},i} - \tau_{\mathrm{dry},i})\Big] + g_{\mathrm{volc}}\omega_{\mathrm{volc}}\tau_{\mathrm{volc,SW}}, \\
\tau_{a,\mathrm{LW}} &= \Delta m_d\sum_i k_{\mathrm{LW},i}\,q_i + k_{\mathrm{LW,volc}}\,\Delta m_{\mathrm{H_2SO_4}}
\end{aligned} \tag{4.18a}
$$

### 4.6 Option 4: `rad_scheme = "rrtmgp"` (Official HITRAN / MT\_CKD 4.1 240 $g$-Point, `src/aoba/radiation_rrtmgp.py`)

Auto-downloads official BSD-3 RTE+RRTMGP gas-optics coefficient files (`rrtmgp-gas-lw-g128.nc`: 16 bands / 128 LW $g$-points; `rrtmgp-gas-sw-g112.nc`: 14 bands / 112 SW $g$-points; Pincus et al., 2019) covering 10 gaseous absorbers ($\mathrm{H}_2\mathrm{O}, \mathrm{CO}_2, \mathrm{O}_3, \mathrm{N}_2\mathrm{O}, \mathrm{CO}, \mathrm{CH}_4, \mathrm{O}_2, \mathrm{N}_2, \text{CFC-12}_{\mathrm{eq}}$ halocarbons via `cfc12eq_ppbv`, plus MT\_CKD 4.1 continua; non-RRTMGP schemes apply the energy-conserving CFC window trapping parameterization in Section 10.6). Dry-air molecular column density $N_{\mathrm{dry}}$ is scaled by $10^{-20}$ to prevent `float32` underflow, with trilinear $(T, \ln p, \eta)$ interpolation across the binary major-species mixing ratio $\eta$ above and below tropopause pressure $p_{\mathrm{ref,trop}}$:

$$
\begin{aligned}
f_{\mathrm{ref}}(j_T) &= \frac{\mathrm{VMR}_{\mathrm{ref}}(j_T, s_1)}{\mathrm{VMR}_{\mathrm{ref}}(j_T, s_2)}, \\
\eta &= \frac{v_{s_1}}{v_{s_1} + f_{\mathrm{ref}} v_{s_2}}, \\
\tau_{\mathrm{maj}} &= N_{\mathrm{dry}}\big(v_{s_1} + f_{\mathrm{ref}} v_{s_2}\big)\,k_{\mathrm{maj}}(T, \ln p, \eta)
\end{aligned} \tag{4.19}
$$

Minor gases and MT\_CKD 4.1 water-vapor continua apply bilinear $(T, \eta)$ interpolation scaled by total-pressure density factor $0.01\,p/T$ and binary dilution/complement factors relative to moist air ($1 + v_{\mathrm{H}_2\mathrm{O}}$), while shortwave Rayleigh optical depths scale by $N_{\mathrm{dry}}(1 + v_{\mathrm{H}_2\mathrm{O}})$ (Pincus et al., 2019). Liquid ($r_{e,\ell}\in[2.5,21.5]\ \mu\mathrm{m}$; Hu & Stamnes, 1993) and medium-roughness ice ($D_e = 2 r_{e,i}\in[10,180]\ \mu\mathrm{m}$; Yi et al., 2013) cloud radiative properties are linearly interpolated per band from the official RTE+RRTMGP lookup tables (`src/aoba/rrtmgp_cloud_lut.py`), with Chou et al. (1999) forward-scattering effective longwave absorption:

$$
\begin{aligned}
N_{\mathrm{min}} &= N_{\mathrm{dry}} v_{\mathrm{gas}} \left[\frac{0.01\,p}{T}\right]^{\delta_{\mathrm{dens}}} \times \begin{cases} 1 - \dfrac{v_{\mathrm{scl}}}{1 + v_{\mathrm{H}_2\mathrm{O}}}, & \text{complement scaling}, \\[6pt] \dfrac{v_{\mathrm{scl}}}{1 + v_{\mathrm{H}_2\mathrm{O}}}, & \text{direct scaling}, \end{cases} \\
\tau_{\mathrm{Rayl}} &= N_{\mathrm{dry}}(1 + v_{\mathrm{H}_2\mathrm{O}})\,k_{\mathrm{Rayl}}(T, \eta), \\
k_{\mathrm{abs,eff}}^{\mathrm{LW}}(r) &= k_{\mathrm{ext}}^{\mathrm{LW}}(r)\!\left[1 - \omega_0^{\mathrm{LW}}(r)\,\frac{1 + g^{\mathrm{LW}}(r)}{2}\right]
\end{aligned} \tag{4.19b}
$$

The additional `rrtmgp` parameterizations comprise stratospheric photolytic decay of `cfc12eq_ppbv`, $T^4$ mesospheric Planck extrapolation below the $160\ \mathrm{K}$ `totplnk` table floor (down to $100\ \mathrm{K}$), quiet/facular/sunspot solar spectral irradiance (SSI) decomposition with exact wavenumber-interval VIS ($\tilde{\nu} \ge 14285.714\ \mathrm{cm^{-1}}$) and PAR ($\tilde{\nu} \in [14285.714, 25000]\ \mathrm{cm^{-1}}$) overlap weights, and piecewise-linear cloud optical LUT interpolation across 20 liquid radii ($\Delta r_\ell = 1.0\ \mu\mathrm{m}$) and 18 ice diameters ($\Delta D_i = 10.0\ \mu\mathrm{m}$):

$$
\begin{aligned}
\chi_{\mathrm{CFC12}}(p) &= 10^{-9}[\mathrm{CFC\text{-}12}_{\mathrm{eq}}]\left[\min\!\left(\frac{p}{8000\ \mathrm{Pa}},\ 1\right)\right]^{0.65}, \\
B_b(T) &= \pi\,\mathrm{totplnk}_b\!\big(\operatorname{clamp}(T, 160, 355)\big)\left[\min\!\left(\frac{\max(T, 100)}{160},\ 1\right)\right]^4, \\
S_g &= \frac{\max(S_{\mathrm{quiet},g} + m_g S_{\mathrm{fac},g} + s_b S_{\mathrm{spot},g},\ 0)}{\sum_{g'} \max(S_{\mathrm{quiet},g'} + m_g S_{\mathrm{fac},g'} + s_b S_{\mathrm{spot},g'},\ 0)}, \\
u_\ell &= \operatorname{clamp}\!\left(\frac{r_{e,\ell} - 2.5}{1.0},\ 0,\ 18.9999\right), \quad j_\ell = \lfloor u_\ell \rfloor, \quad \alpha_\ell = u_\ell - j_\ell, \\
u_i &= \operatorname{clamp}\!\left(\frac{2 r_{e,i} - 10.0}{10.0},\ 0,\ 16.9999\right), \quad j_i = \lfloor u_i \rfloor, \quad \alpha_i = u_i - j_i, \\
\psi_{x,b}(u_x) &= (1 - \alpha_x)\,\Psi_{x,b}[j_x] + \alpha_x\,\Psi_{x,b}[j_x + 1], \qquad \psi \in \{k_{\mathrm{ext}}, \omega_0, g, k_{\mathrm{abs,eff}}^{\mathrm{LW}}\},\ x\in\{\ell, i\}
\end{aligned} \tag{4.19c}
$$

Longwave Planck emission multiplies `totplnk` by trilinear `plank_fraction` with band-optimal secant diffusivity angles $\operatorname{clamp}(\sec\theta_{\mathrm{opt}}, 1.45, 2.05)$, while Balkanski et al. (2007) dust and 5-species aerosol optics vary smoothly with band center wavenumber $\tilde{\nu}_b$ ($\lambda_{\mathrm{SW},b} = 10^4/\tilde{\nu}_b$, scaling SW aerosol optics by $(0.55/\lambda_{\mathrm{SW},b})^{1.05}$).

### 4.7 3D Tilted Independent Column Approximation (`enable_rad_3d_tica`) & ISCCP Subcolumn Cloud Overlap

When `enable_rad_3d_tica = true`, **shortwave** cloud condensate and number arrays $(q_c, q_i, n_c, n_i, q_s)$ are shifted bijectively along **both** periodic horizontal axes $(x, y)$ of the CRM along the 2D unit shadow vector $(u_x, u_y)$ opposite the Sun (derived from solar declination $\delta$, latitude $\phi$, and hour angle $H$; Várnai & Davies, 1999), while **longwave** radiative transfer remains vertically unshifted (`_prepare_tica_sw_rad_args`, `src/aoba/coupled_model.py`, `src/aoba/radiation_hd.py`):

$$
\begin{aligned}
s_x &= \cos\delta\sin H, \qquad s_y = \sin\phi\cos\delta\cos H - \cos\phi\sin\delta, \qquad (u_x, u_y) = \frac{(s_x, s_y)}{\max\!\big(\sqrt{s_x^2 + s_y^2},\ 10^{-5}\big)}, \\
\mu_{\mathrm{safe}} &= \operatorname{clamp}(\mu_0,\ 0.15,\ 1.0), \qquad \tan\theta_{\mathrm{eff}} = \mathbf{1}_{\mu_0 > 0.08}\min\!\left(\frac{\sqrt{1 - \mu_{\mathrm{safe}}^2}}{\mu_{\mathrm{safe}}},\ 2.5\right), \\
k_{\mathrm{amp}}(z_k) &= \operatorname{clamp}\!\left(\frac{(z_k - z_{\mathrm{sfc}})\tan\theta_{\mathrm{eff}}}{\max(\Delta x_{\mathrm{CRM}},\ 100)},\ 0,\ 3\right), \\
\Delta i_x &= \operatorname{round}(k_{\mathrm{amp}} u_x), \qquad \Delta i_y = \operatorname{round}(k_{\mathrm{amp}} u_y), \\
i_x^{\mathrm{src}} &= (i_x - \Delta i_x) \bmod N_x, \qquad i_y^{\mathrm{src}} &= (i_y - \Delta i_y) \bmod N_y
\end{aligned} \tag{4.20}
$$

After computing daytime shortwave heating $Q_{\mathrm{rad,SW}}$, `apply_3d_tica_sw_heating_inverse` maps $Q_{\mathrm{rad,SW}}$ back onto the physical cloud parcel using $(-\Delta i_x, -\Delta i_y)$ so solar absorption heats the cloud itself rather than clear air along the tilted beam while conserving layer-mean enthalpy identically:

$$
Q_{\mathrm{rad,SW}}^{\mathrm{phys}}(z_k, i_y, i_x) = Q_{\mathrm{rad,SW}}^{\mathrm{shifted}}\!\big(z_k,\ (i_y + \Delta i_y)\bmod N_y,\ (i_x + \Delta i_x)\bmod N_x\big) \tag{4.20a}
$$

In subgrid column generation (`src/aoba/crm_self_distill.py`) and CMIP7 cloud diagnostics (`src/aoba/cmip7_diag.py`), vertical cloud overlap uses **ISCCP 3-regime vertical decorrelation** (Hogan & Illingworth, 2000; Barker, 2008) partitioned by density-potential-temperature proxy $\rho_d\theta_m$ ($\mathrm{kg\ K\ m^{-3}}$; corresponding to ISCCP $680\ \mathrm{hPa}$ and $440\ \mathrm{hPa}$ boundaries). Low clouds ($b_k = 0$) enforce zero rank shift $\Delta r_k = 0$ (maximum boundary-layer overlap), mid/high regimes ($b_k \in \{1, 2\}$) apply deterministic 32-bit hashed circular rank shifts $\Delta r_k \in \{0, \dots, N_{\mathrm{sub}}-1\}$ refreshed every 12 steps, and total cloud cover `clt` is diagnosed at the COSP ISCCP/MODIS optical-depth threshold ($\tau \approx 0.30$, $\mathrm{LWP}_s + \mathrm{IWP}_s > 2\times 10^{-3}\ \mathrm{kg\ m^{-2}}$):

$$
\begin{aligned}
b_k &= \begin{cases} 0\ \text{(low: } p \gtrsim 680\ \mathrm{hPa}\text{)}, & \rho_{d,k}\theta_{m,k} > 264.4, \\ 1\ \text{(mid: } 440 \lesssim p \lesssim 680\ \mathrm{hPa}\text{)}, & 193.8 \le \rho_{d,k}\theta_{m,k} \le 264.4, \\ 2\ \text{(high: } p \lesssim 440\ \mathrm{hPa}\text{)}, & \rho_{d,k}\theta_{m,k} < 193.8, \end{cases} \\
f_{c,\mathrm{eff},k} &= \operatorname{clamp}\!\left(\max\!\left(f_{\mathrm{cld},k},\ \frac{q_{c,k} + q_{i,k}}{0.006}\right),\ \frac{1}{N_{\mathrm{sub}}},\ 1\right), \\
r_{k,s} &= (\operatorname{round}(r_{0,s}) + \Delta r_k) \bmod N_{\mathrm{sub}}, \qquad w_{k,s} = \operatorname{clamp}(N_{\mathrm{sub}} f_{c,\mathrm{eff},k} - r_{k,s},\ 0,\ 1), \\
m_{k,s} &= \frac{w_{k,s}}{\frac{1}{N_{\mathrm{sub}}}\sum_{s'=1}^{N_{\mathrm{sub}}} w_{k,s'}}, \qquad \mathrm{clt} = \frac{100}{N_{\mathrm{sub}}}\sum_{s=1}^{N_{\mathrm{sub}}} \mathbf{1}_{\mathrm{LWP}_s + \mathrm{IWP}_s > 2\times 10^{-3}\ \mathrm{kg\ m^{-2}}}
\end{aligned} \tag{4.21}
$$

---

## 5. Cloud Microphysics: Selectable Schemes (`microphysics_scheme`), Non-Inductive Lightning / $\mathrm{LNO}_x$ & Upper-Atmospheric TLEs

### 5.1 Selectable Microphysics Scheme Hierarchy (`microphysics_scheme`)

`[forcing] microphysics_scheme` selects among three bulk cloud microphysics schemes.

| `microphysics_scheme` | Prognostic Hydrometeors | Advantages | Limitations & Considerations |
| :--- | :--- | :--- | :--- |
| `"one_moment"` | $q_n, q_p$ (fixed effective radii) | Minimum prognostic variables, memory footprint, and compute cost; ideal for RCE and dynamical-core benchmarks. | Fixed droplet/crystal sizes preclude aerosol indirect effects (Twomey/lifetime); rain, snow, and graupel rely on temperature partitioning. |
| `"two_moment"` | $q_n, q_p, n_c, n_i$ | Couples with bimodal sea-salt/sulfate/OC/BC/dust CCN and Cooper–DeMott INP for aerosol indirect effects, prognostic $r_e$, and size-dependent ice fall speeds at low cost. | Precipitating species (rain, snow, graupel) share a single bulk $q_p$ partitioned by temperature rather than tracking independent riming histories. |
| `"six_class_2m"` *(default)* | $(q_c,n_c),(q_i,n_i),(q_r,n_r),(q_s,n_s),(q_g,n_g)$ | Explicitly prognoses rain, snow, and graupel mass/number, riming, supercooled liquid retention ($>235.15\ \mathrm{K}$), melting, and species-specific sedimentation for highest deep-convection and lightning fidelity. | Expands prognostic moisture to 11 variables, increasing CRM memory usage and advection/microphysics cost. |

![Figure 5.1: Selectable Cloud Microphysics Schemes, Hydrometeor Pathways & Non-Inductive Charging](assets/fig_04_microphysics_convection.svg)

### 5.2 Shared Hydrometeor Constants and Temperature Partitioning (`src/aoba/microphysics.py`)

Following Khairoutdinov & Randall (2003, App. A–B), rain ($r$), snow ($s$), and graupel ($g$) assume exponential Marshall–Palmer size distributions $n_m(D)$ and density-scaled power-law terminal fall speeds $v_m(D)$ (reference density $\rho_0 = 1.29\ \mathrm{kg\ m^{-3}}$):

$$
\begin{aligned}
n_m(D) &= N_{0m}\,\exp(-\lambda_m D), \\
v_m(D) &= a_m D^{b_m}\left(\frac{\rho_0}{\rho_d}\right)^{1/2}
\end{aligned} \tag{5.1}
$$

where $D$ is particle diameter $[\mathrm{m}]$, $N_{0m}$ is the intercept parameter $[\mathrm{m^{-4}}]$, $\lambda_m = (\pi\rho_m N_{0m}/(\rho_d q_m))^{1/4}$ is the slope parameter, and $(a_m, b_m)$ are fall-speed coefficients.

| Species $m$ | $\rho_m\ [\mathrm{kg\ m^{-3}}]$ | $N_{0m}\ [\mathrm{m^{-4}}]$ | $a_m$ | $b_m$ | $a_{fm}$ | $b_{fm}$ | $C_m$ | $E_{mc}$ | $E_{mi}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Rain ($r$) | $1000$ | $8.0\times 10^6$ | $842.0$ | $0.80$ | $0.78$ | $0.31$ | $1.0$ | $1.0$ | $1.0$ |
| Snow ($s$) | $100$ | $3.0\times 10^6$ | $4.84$ | $0.25$ | $0.65$ | $0.44$ | $2/\pi$ | $1.0$ | $0.1$ |
| Graupel ($g$) | $400$ | $4.0\times 10^6$ | $94.5$ | $0.50$ | $0.78$ | $0.31$ | $1.0$ | $1.0$ | $0.1$ |

In `one_moment` and `two_moment`, total precipitation $q_p$ is partitioned diagnostically via temperature ramps $\omega_p(T)$ ($T_{00p}=268.16\ \mathrm{K}$ to $T_{0p}=283.16\ \mathrm{K}$) and $\omega_g(T)$ ($T_{00g}=223.16\ \mathrm{K}$ to $T_{0g}=283.16\ \mathrm{K}$):

$$
\begin{aligned}
\omega_p(T) &= \operatorname{clamp}\!\left(\frac{T - T_{00p}}{T_{0p} - T_{00p}},\ 0,\ 1\right), \\
\omega_g(T) &= \operatorname{clamp}\!\left(\frac{T - T_{00g}}{T_{0g} - T_{00g}},\ 0,\ 1\right)
\end{aligned} \tag{5.2}
$$

Total precipitating mixing ratio $q_p$ splits diagnostically into rain, snow, and graupel as:

$$
q_r = \omega_p q_p, \qquad q_s = (1 - \omega_p)(1 - \omega_g)q_p, \qquad q_g = (1 - \omega_p)\omega_g q_p \tag{5.3}
$$

### 5.3 Option 1: `microphysics_scheme = "one_moment"` (SAM 1-Moment)

1. Performs an initial $T_{li}$-conserving mixed-phase saturation adjustment for $(T, q_v, q_c, q_i)$ using the lowered homogeneous freezing bound $T_{00n} = 240.15\ \mathrm{K}$ (retaining supercooled liquid water relative to KR03 $253.15\ \mathrm{K}$).
2. Warm-rain autoconversion uses Berry (1968) / Tomita (2008; SCALE-RM Eqs. 8.221–8.222) when $N_d > 0$ (default $60\ \mathrm{cm^{-3}}$; falling back to the KR03 threshold $\alpha\max(q_c - q_{co}, 0)$ if $N_d = 0$), and ice aggregation follows KR03 Eq. A31 ($\beta = 2.0\times 10^{-3}\ \mathrm{s^{-1}}$, $q_{io} = 1.6\times 10^{-5}\ \mathrm{kg\ kg^{-1}}$):

$$
\begin{aligned}
D_d &= \max\!\left(0.146 - 5.964\times 10^{-2}\ln\frac{\max(N_d, 1)}{2000},\ 0.05\right), \\
\left(\frac{\partial q_p}{\partial t}\right)_{\mathrm{auto}} &= \frac{16.7\,D_d(\rho_d q_c)^2 q_c}{5.0\,D_d\rho_d q_c + 3.6\times 10^{-5} N_d}
\end{aligned} \tag{5.4}
$$

Cloud-ice aggregation to snow follows KR03 Eq. A31:

$$
\left(\frac{\partial q_p}{\partial t}\right)_{\mathrm{aggr}} = \beta\,e^{0.025(T - T_0)}\max(q_i - q_{io},\ 0) \tag{5.5}
$$

3. Continuous Marshall–Palmer accretion (KR03 Eqs. A27–A29; $l\in\{c, i\}$) and ventilated evaporation/sublimation in subsaturated air $S_{\mathrm{sub}}$ (KR03 Eqs. A21–A26) are computed as:

$$
\begin{aligned}
A_{\mathrm{pref},ml} &= \frac{\pi}{4}\,a_m N_{0m} E_{ml}\,\Gamma(3 + b_m)\,\rho_0^{1/2}\big(\pi\rho_m N_{0m}\big)^{-(3+b_m)/4}, \\
\left(\frac{\partial q_p}{\partial t}\right)_{\mathrm{accr}} &= \rho_d^{-1/2}\sum_{m\in\{r,s,g\}}\Big[A_{\mathrm{pref},mc}\,q_c + e^{0.025(T-T_0)} A_{\mathrm{pref},mi}\,q_i\Big](\rho_d q_m)^{(3+b_m)/4}
\end{aligned} \tag{5.6}
$$

Subsaturated ventilated precipitation evaporation and sublimation follow KR03 Eqs. A21–A26:

$$
\begin{aligned}
S_{\mathrm{sub}} &= \max\!\left(1 - \frac{q_v}{q_{\mathrm{sat}}},\ 0\right), \\
E_m &= \frac{2\pi C_m N_{0m}}{\rho_d (A+B)_{l/i}}\Big[a_{em}(\rho_d q_m)^{1/2} + b_{em}\rho_d^{-1/4}(\rho_d q_m)^{(5+b_m)/8}\Big]S_{\mathrm{sub}}
\end{aligned} \tag{5.7}
$$

In both `one_moment` and `two_moment`, mixed-phase saturation adjustment partitions liquid and ice over $T \in [240.15, 273.16]\ \mathrm{K}$ via $\omega_n(T)$, sub-cloud evaporation/sublimation is capped at the wet-bulb thermodynamic equilibrium deficit $\Delta q_{\mathrm{wb}}$, and frozen precipitation sedimenting across the $0\,^\circ\mathrm{C}$ boundary applies latent fusion cooling $\Delta T_{\mathrm{melt,sed}}$:

$$
\begin{aligned}
\omega_n(T) &= \operatorname{clamp}\!\left(\frac{T - T_{00n}}{T_{0n} - T_{00n}},\ 0,\ 1\right), \qquad T_{00n} = 240.15\ \mathrm{K}, \quad T_{0n} = 273.16\ \mathrm{K}, \\
q_{\mathrm{sat,mix}} &= \omega_n q_{\mathrm{sat},w} + (1 - \omega_n) q_{\mathrm{sat},i}, \qquad L_{\mathrm{eff}} = \omega_p L_{v0} + (1 - \omega_p) L_{s0}, \\
\Delta q_{\mathrm{wb}} &= \frac{\max(q_{\mathrm{sat,mix}} - q_v,\ 0)}{1 + \dfrac{L_{\mathrm{eff}}^2\,q_{\mathrm{sat,mix}}}{c_{pd}\,R_v\,T^2}}, \qquad \Delta q_{\mathrm{evap}} = \min\!\big((E_r + E_s + E_g)\Delta t,\ \min(q_{p,\mathrm{mid}}, \Delta q_{\mathrm{wb}})\big), \\
\Delta T_{\mathrm{melt,sed},k} &= -\frac{L_{f0}}{c_{pd}}(\omega_{p,k} - \omega_{p,k+1})\,\frac{\Delta t\,F_{p,k+1}}{m_k}
\end{aligned} \tag{5.7a}
$$

4. After updating $T_{li}$ conservatively for phase-change latent heat, precipitation $q_p$ (fall flux $P_0$, effective fall rate $r_{p,k}$) and cloud ice $q_i$ ($V_{TI} = 0.40\ \mathrm{m\ s^{-1}}$) sediment via an unconditionally stable implicit donor-cell upper-bidiagonal Thomas sweep:

$$
\begin{aligned}
P_0 &= \rho_d^{-1/2}\sum_{m\in\{r,s,g\}} F_{\mathrm{pref},m}(\rho_d q_m)^{1 + b_m/4}, \\
r_{p,k} &= \min\!\left(\frac{P_{0,k}}{q_{p,k}},\ 15\,\rho_{d,k}\right), \\
\left(1 + \frac{\Delta t\,r_k}{m_k}\right) q_k^{n+1} - \frac{\Delta t\,r_{k+1}}{m_k} q_{k+1}^{n+1} &= q_k^n, \qquad m_k = \rho_{d,k}\Delta z_k
\end{aligned} \tag{5.8}
$$

A final saturation adjustment updates $(T, q_v, q_c, q_i)$ and $\theta_m$.

### 5.4 Option 2: `microphysics_scheme = "two_moment"` (Aerosol-Aware 2-Moment KK00)

Adds prognostic cloud-droplet and cloud-ice number mixing ratios $(n_c, n_i)\ [\mathrm{kg^{-1}}]$. Shared across both `two_moment` and `six_class_2m`, local 3D CCN activation $N_{\mathrm{act}}(z)$ uses multimodal Köhler supersaturation competition following Abdul-Razzak & Ghan (2000) across $M \in \{5, 6\}$ prognostic modes: bimodal sea spray partitioned into $0.6\%$ film-drop accumulation mass ($r_g = 95\ \mathrm{nm}, \sigma_g = 1.6, \kappa = 1.10, \rho_p = 2165\ \mathrm{kg\ m^{-3}}$) and $99.4\%$ coarse jet-drop mass ($r_g = 0.75\ \mu\mathrm{m}, \sigma_g = 2.0, \kappa = 1.10, \rho_p = 2165\ \mathrm{kg\ m^{-3}}$), sulfate ($r_g = 70\ \mathrm{nm}, \sigma_g = 1.8, \kappa = 0.65, \rho_p = 1770\ \mathrm{kg\ m^{-3}}$), organic carbon ($r_g = 85\ \mathrm{nm}, \sigma_g = 1.8, \kappa = 0.10, \rho_p = 1400\ \mathrm{kg\ m^{-3}}$; Petters & Kreidenweis, 2007; Liu et al., 2016), aged hydrophilic black carbon ($q_{\mathrm{BC,eff}} = f_{\mathrm{BC,phil}} q_{\mathrm{BC}}$, $r_g = 40\ \mathrm{nm}, \sigma_g = 1.8, \kappa = 0.10, \rho_p = 1800\ \mathrm{kg\ m^{-3}}$), and optional mineral dust ($r_g = 0.35\ \mu\mathrm{m}, \sigma_g = 2.0, \kappa = 0.03, \rho_p = 2650\ \mathrm{kg\ m^{-3}}$) evaluated at reference updraft $w_{\mathrm{ref}} = 0.4\ \mathrm{m\ s^{-1}}$, then modulated by the resolved local updraft velocity $w_+$:

$$
\begin{aligned}
\frac{1}{S_{\max}^2} &= \sum_{m=1}^{M}\frac{1}{S_{\mathrm{crit},m}^2}\left[f_{1,m}\left(\frac{\zeta}{\eta_m}\right)^{3/2} + f_{2,m}\left(\frac{S_{\mathrm{crit},m}^2}{\eta_m + 3\zeta}\right)^{3/4}\right], \qquad f_{\mathrm{act},m} = \frac{1}{2}\operatorname{erfc}\!\left(\frac{2\ln(S_{\mathrm{crit},m}/S_{\max})}{3\sqrt{2}\ln\sigma_m}\right), \\
N_{\mathrm{CCN,aero}}(z) &= \sum_{m=1}^{M} N_m(z)\,f_{\mathrm{act},m}(S_{\max}), \qquad \phi_w = \operatorname{clamp}\!\left(\left(\frac{w_+}{0.4\ \mathrm{m\ s^{-1}}}\right)^{0.25},\ 0.5,\ 2.0\right), \\
N_{\mathrm{act}} &= 10^6\,\operatorname{clamp}\!\Big(10^{-6}N_{\mathrm{CCN,aero}}(z)\,\phi_w,\ 15,\ 600\Big)\ [\mathrm{m^{-3}}]
\end{aligned} \tag{5.9}
$$

When prognostic 3D aerosol tracers are inactive, wind-driven marine sea salt, continental background ($140\ \mathrm{cm^{-3}}$ in `two_moment` or $380\ \mathrm{cm^{-3}}$ exponential vertical profile in `six_class_2m` fallback), and mineral dust concentration $D_{\mu\mathrm{g}} = 10^9\rho_d q_{\mathrm{dust}}\ [\mu\mathrm{g\ m^{-3}}]$ provide a fallback Twomey (1959) CCN activation closure:

$$
\begin{aligned}
N_{\mathrm{CCN,base}} &= f_{\mathrm{ocn}}\,\operatorname{clamp}\!\big(45\,e^{0.055\,U_{10}},\ 30,\ 140\big) + (1 - f_{\mathrm{ocn}})\cdot 140 + 120\sqrt{\frac{D_{\mu\mathrm{g}}}{10} + 10^{-6}}\ [\mathrm{cm^{-3}}], \\
N_{\mathrm{act,fb}} &= 10^6\,\operatorname{clamp}\!\left(N_{\mathrm{CCN,base}}\left(\frac{w_+}{w_+ + 0.35}\right)^{0.45},\ 15,\ 450\right)\ [\mathrm{m^{-3}}]
\end{aligned} \tag{5.9a}
$$

Ice-nucleating particle concentration $N_{\mathrm{INP}}(z)$ combines Cooper (1986) supercooling, DeMott et al. (2010) mineral dust enhancement, and local 3D black-carbon INP enhancement $f_{\mathrm{BC,INP}} = \operatorname{clamp}(s_{\mathrm{BC,INP}} q_{\mathrm{BC}}, 0, 2)$ ($s_{\mathrm{BC,INP}} = 5.0\times 10^6$ via `bc_inp_scale`; Schill et al., 2020) in $N_{\mathrm{het}}$, blended smoothly with homogeneous freezing $f_{\mathrm{hom}}$ below $238\ \mathrm{K}$:

$$
\begin{aligned}
f_{\mathrm{hom}} &= \operatorname{clamp}\!\left(\frac{238 - T}{6},\ 0,\ 1\right), \qquad f_{\mathrm{BC,INP}} = \operatorname{clamp}\!\big(s_{\mathrm{BC,INP}}\,q_{\mathrm{BC}},\ 0,\ 2\big), \\
N_{\mathrm{het}} &= \operatorname{clamp}\!\left(5.0\,e^{0.304\,\mathrm{clamp}(273.15 - T,\,0,\,40)}\left[1 + 4.0\left(\frac{D_{\mu\mathrm{g}}}{10}\right)^{0.4} + f_{\mathrm{BC,INP}}\right],\ 3\times 10^3,\ 5\times 10^5\right), \\
N_{\mathrm{INP}} &= (1 - f_{\mathrm{hom}})N_{\mathrm{het}} + 2\times 10^5\,f_{\mathrm{hom}}
\end{aligned} \tag{5.10}
$$

In `six_class_2m`, heterogeneous Cooper INP baseline is additionally reduced over ocean by $(1 - 0.80 f_{\mathrm{ocn}})$ before dust/BC enhancement (DeMott et al., 2016) and blended with cold-cirrus homogeneous freezing $N_{i,\mathrm{hom}} = 2.5\times 10^5\,\phi_w\,\sigma((235.15 - T)/3.0)\ [\mathrm{m^{-3}}]$, while pre-step number concentrations $(n_c, n_i)$ relax toward target concentrations with $\Delta t$-invariant exponential factor $\alpha_{\mathrm{num}}$ ($\tau_{\mathrm{num}} = 1040\ \mathrm{s}$):

$$
\begin{aligned}
N_{i,\mathrm{tgt,6c}} &= \rho_d^{-1}\Big[5.0\,e^{0.304\,\mathrm{clamp}(273.15 - T,\ 0,\ 40)}\big[(1 - 0.80 f_{\mathrm{ocn}}) + 4.0\operatorname{clamp}(10^7 q_{\mathrm{dust}},\ 0,\ 5) + f_{\mathrm{BC,INP}}\big] + 2.5\times 10^5\,\phi_w\,\sigma\!\left(\frac{235.15 - T}{3.0}\right)\Big], \\
\alpha_{\mathrm{num}} &= -\operatorname{expm1}\!\left(-\frac{\Delta t}{1040}\right), \qquad n_y \leftarrow (1 - \alpha_{\mathrm{num}})n_y + \alpha_{\mathrm{num}}\,n_{y,\mathrm{tgt}}, \qquad y \in \{c, i\}
\end{aligned} \tag{5.10a}
$$

Warm-rain autoconversion adopts scale-aware Khairoutdinov & Kogan (2000) with resolution-dependent subgrid LWC variance enhancement $C_{\mathrm{KK00}}(\Delta x)$ bridging 50 m LES ($900$) to cloud-resolving grids (Morrison & Gettelman, 2008; Boutle et al., 2014; $42000$ at $\Delta x = 4\ \mathrm{km}$), while prognostic effective radii $(r_{e,l}, r_{e,i})$ ($\kappa_{\mathrm{disp}} = 0.72$, $\rho_{i,\mathrm{cld}} = 500\ \mathrm{kg\ m^{-3}}$) couple into radiation (Eq. 4.11) and size-aware cloud-ice sedimentation velocity $V_{TI,\mathrm{eff}}$:

$$
\begin{aligned}
C_{\mathrm{KK00}}(\Delta x) &= \operatorname{clamp}\!\left(900\left(\frac{\max(\Delta x,\,50)}{50}\right)^{0.7845},\ 900,\ 1.2\times 10^5\right), \\
\left(\frac{\partial q_p}{\partial t}\right)_{\mathrm{auto,KK00}} &= C_{\mathrm{KK00}}(\Delta x)\,q_c^{2.47}\,N_{c,\mathrm{cm^{-3}}}^{-1.79}
\end{aligned} \tag{5.11}
$$

Prognostic cloud-droplet and ice-crystal effective radii $(r_{e,l}, r_{e,i})$ and size-aware cloud-ice fall speed $V_{TI,\mathrm{eff}}$ are diagnosed as:

$$
\begin{aligned}
r_{e,l} &= \operatorname{clamp}\!\left(10^6\left(\frac{3 q_c}{4\pi\rho_r\kappa_{\mathrm{disp}} n_c}\right)^{1/3},\ 4,\ 25\right)\ [\mu\mathrm{m}], \\
r_{e,i} &= \operatorname{clamp}\!\left(1.15\times 10^6\left(\frac{3 q_i}{4\pi\rho_{i,\mathrm{cld}} n_i}\right)^{1/3},\ 24,\ 120\right)\ [\mu\mathrm{m}], \\
V_{TI,\mathrm{eff}} &= \operatorname{clamp}\!\left(1.12\,\frac{r_{e,i}}{48},\ 0.04,\ 0.35\right)\ [\mathrm{m\ s^{-1}}]
\end{aligned} \tag{5.12}
$$

### 5.5 Option 3: `microphysics_scheme = "six_class_2m"` (6-Class 2-Moment, `src/aoba/microphysics_6class.py`)

Independently prognoses all 6 classes (11 variables) including rain $(q_r, n_r)$, snow $(q_s, n_s)$, and graupel $(q_g, n_g)$ inside the fused GPU kernel `microphysics_6class_col`, integrating all conversions via bounded exponential factors $1 - e^{-k\Delta t} = -\operatorname{expm1}(-k\Delta t)$ (Morrison et al., 2005; Seifert & Beheng, 2006). Scale-aware warm autoconversion $k_{\mathrm{auto}}$ blends smoothly via the pre-step shallow marine stratocumulus PBL weight $w_{\mathrm{sc,pbl}}$ between scattered cumulus and overcast marine stratocumulus for the Liu & Daum (2004) mean-volume droplet-radius collision threshold gate $f_{r6}$ and the Boutle et al. (2014) weak-updraft variance gate $f_{\mathrm{up,KK}}$ on top of the scale exponent $1.27$, while accretion enhancement $E_{\mathrm{accr}}(\Delta x)$ uses overlap coefficient $1.00$, alongside snow/graupel riming below $273.15\ \mathrm{K}$ ($k_{\mathrm{rime}}$), heavy-riming snow-to-graupel conversion $k_{s\to g}$, and supercooled rain freezing below $T_{00p} = 268.16\ \mathrm{K}$ ($k_{\mathrm{frz}}$):

$$
\begin{aligned}
C_{\mathrm{KK00,6c}}(\Delta x) &= \operatorname{clamp}\!\left(1100\left(\frac{\max(\Delta x,\,50)}{50}\right)^{1.27},\ 1100,\ 1.6\times 10^5\right), \\
w_{\mathrm{sc,pbl}} &= \operatorname{clamp}\!\left(w_{\mathrm{sc}}^{\mathrm{pre}}\operatorname{clamp}\!\left(\frac{\Pi - 0.920\,\Pi_0}{0.020\,\Pi_0},\ 0,\ 1\right),\ 0,\ 1\right), \\
w_{0,\mathrm{up}} &= 0.35 + 0.07\,w_{\mathrm{sc,pbl}}, \qquad f_{\mathrm{up,min}} = 0.42 - 0.34\,w_{\mathrm{sc,pbl}}, \\
f_{\mathrm{up,KK}} &= \begin{cases} f_{\mathrm{up,min}} + (1 - f_{\mathrm{up,min}})\,\sigma\!\left(\dfrac{w_{\mathrm{eff}} - w_{0,\mathrm{up}}}{0.15}\right), & w_{\mathrm{eff}}\ \text{provided}, \\ 0.75 - 0.15\,w_{\mathrm{sc,pbl}}, & \text{otherwise}, \end{cases} \qquad C_{\mathrm{KK,eff}} = 1100 + \big(C_{\mathrm{KK00,6c}}(\Delta x) - 1100\big)f_{\mathrm{up,KK}}, \\
r_v &= 620.35\left(\frac{\rho_d q_c}{N_{c,\mathrm{cm^{-3}}}}\right)^{1/3}\ [\mu\mathrm{m}], \qquad r_{6,\mathrm{thr}} = (5.5 - 1.2\,w_{\mathrm{warm,kk}}) + 3.5\,w_{\mathrm{sc,pbl}}, \\
f_{r6,\min} &= 0.50 - 0.38\,w_{\mathrm{sc,pbl}}, \qquad f_{r6} = f_{r6,\min} + (1 - f_{r6,\min})\,\sigma\!\left(\frac{r_v - r_{6,\mathrm{thr}}}{1.0 + 0.2\,w_{\mathrm{sc,pbl}}}\right), \\
E_{\mathrm{accr}}(\Delta x) &= \min\!\left(1 + 1.00\left[\frac{\max(\Delta x - 50,\,0)}{1000}\right]^{0.65},\ 5.5\right), \\
k_{\mathrm{auto}} &= C_{\mathrm{KK,eff}}\,f_{r6}\,q_c^{1.47}\,N_{c,\mathrm{cm^{-3}}}^{-1.79}, \qquad k_{\mathrm{accr}} = 67\,E_{\mathrm{rc}}\,E_{\mathrm{accr}}(\Delta x)\,q_r^{1.15}\,q_c^{0.15}, \\
k_{\mathrm{rime}} &= 1.0\,q_s^{0.80} + 1.2\,q_g^{0.80}, \qquad k_{s\to g} = 250\,q_c, \qquad k_{\mathrm{frz}} = 0.015\,\exp\!\big(0.25(268.16 - T)\big)
\end{aligned} \tag{5.13}
$$

Above the homogeneous freezing threshold ($T_{\mathrm{mid}} > 235.15\ \mathrm{K}$), `six_class_2m` holds prognostic cloud ice $q_i$ fixed during pure-liquid Smith (1990) saturation adjustment of $q_v + q_c$ relative to liquid saturation $q_{\mathrm{sat},w}$ so supercooled liquid boundary-layer droplets persist rather than glaciating diagnostically; whenever cloud liquid vanishes ($q_{c,\mathrm{sa}} \le 10^{-12}$) and air remains subsaturated relative to $(1 - \delta_{\mathrm{RH}})q_{\mathrm{sat},i}$, cloud ice sublimates directly at the wet-bulb limit:

$$
\begin{aligned}
\Delta q_{\mathrm{sub},i} &= \min\!\left(q_i,\ \frac{\max\!\big((1 - \delta_{\mathrm{RH}})q_{\mathrm{sat},i}(T_{\mathrm{sa},\ell}, p) - q_{v,\mathrm{sa},\ell},\ 0\big)}{1 + \dfrac{L_{s0}^2\,q_{\mathrm{sat},i}(T_{\mathrm{sa},\ell}, p)}{c_{pd}\,R_v\,T_{\mathrm{sa},\ell}^2}}\right), \\
q_i &\leftarrow q_i - \Delta q_{\mathrm{sub},i}, \qquad q_v \leftarrow q_{v,\mathrm{sa},\ell} + \Delta q_{\mathrm{sub},i}, \qquad T \leftarrow T_{\mathrm{sa},\ell} - \frac{L_{s0}}{c_{pd}}\Delta q_{\mathrm{sub},i}
\end{aligned} \tag{5.13a}
$$

Following ice aggregation ($q_i\to q_s$ above threshold $q_{i,\mathrm{th,6c}} = \max(q_{io}, 1.0\times 10^{-6})\ \mathrm{kg\ kg^{-1}}$ with default $q_{io} = 2.0\times 10^{-6}\ \mathrm{kg\ kg^{-1}}$ at base rate $\beta = 5.0\times 10^{-3}\ \mathrm{s^{-1}}$), INP-aware Bigg (1953) / DeMott et al. (2010) heterogeneous immersion freezing transfers supercooled cloud liquid ($T < 268.15\ \mathrm{K}$) to cloud ice using rate $r_{\mathrm{imm}} = 8.5\times 10^{-7}\ \mathrm{s^{-1}}$ (`mp6_imm_freeze_rate`) and supercooling slope $s_{\mathrm{imm}} = 0.40\ \mathrm{K^{-1}}$ (`mp6_imm_freeze_slope`), followed by capacitance-aware two-moment Wegener–Bergeron–Findeisen (WBF) vapor deposition onto cloud ice crystals ($n_{i,\mathrm{m^{-3}}} = \operatorname{clamp}(N_i\rho_d, 10, 2\times 10^6)$, with wet-bulb denominator $D_{\mathrm{wb},i} = 1 + L_{s0}^2 q_{\mathrm{sat},i}/(c_{pd} R_v T^2)$):

$$
\begin{aligned}
k_{\mathrm{imm}} &= r_{\mathrm{imm}}\,\operatorname{clamp}(f_{\mathrm{INP}},\ 0.05,\ 5.0)\,\operatorname{expm1}\!\big(s_{\mathrm{imm}}\,\operatorname{clamp}(268.15 - T,\ 0,\ 33)\big), \\
\Delta q_{\mathrm{imm}} &= \big[-\operatorname{expm1}\!\big(-\min(k_{\mathrm{imm}}\Delta t,\ 10)\big)\big]\,q_c, \\
k_{\mathrm{WBF}} &= 2.2\times 10^{-5}\,n_{i,\mathrm{m^{-3}}}^{2/3}\,(q_i\rho_d)^{1/3}\,\frac{\max(q_v - q_{\mathrm{sat},i},\ 0)}{q_{\mathrm{sat},i}}, \\
\Delta q_{\mathrm{WBF}} &= \big[1 - \exp(-k_{\mathrm{WBF}}\Delta t)\big]\,\frac{\max(q_v - q_{\mathrm{sat},i},\ 0)}{D_{\mathrm{wb},i}}
\end{aligned} \tag{5.13b}
$$

Immediately following ice aggregation for $T < T_0$, falling snow and graupel accrete cloud ice crystals ($q_i \to q_s$ with collection efficiency $E_{si} = 0.35$ and $q_i \to q_g$ with $E_{gi} = 0.10$) using bounded exponential integration with proportional cloud-ice number depletion, conserving total solid condensate mass identically without latent-heat release (Morrison et al., 2005; KR03 Eq. A29):

$$
\begin{aligned}
f_T &= \exp\!\big(\operatorname{clamp}(0.025(T - T_0),\ -3.0,\ 0.0)\big), \\
k_{\mathrm{acc},si} &= E_{si}\,f_T\,q_s^{0.80}, \qquad k_{\mathrm{acc},gi} = 1.2\,E_{gi}\,f_T\,q_g^{0.80}, \qquad k_{\mathrm{acc},i} = k_{\mathrm{acc},si} + k_{\mathrm{acc},gi}, \\
\Delta q_{\mathrm{acc},i} &= \big[-\operatorname{expm1}\!\big(-\min(k_{\mathrm{acc},i}\Delta t,\ 8)\big)\big]\,q_i, \qquad (q_i > 10^{-8},\ q_s + q_g > 10^{-6}), \\
\Delta q_{i\to s,\mathrm{acc}} &= \Delta q_{\mathrm{acc},i}\,\frac{k_{\mathrm{acc},si}}{\max(k_{\mathrm{acc},i},\ 10^{-12})}, \qquad \Delta q_{i\to g,\mathrm{acc}} = \Delta q_{\mathrm{acc},i} - \Delta q_{i\to s,\mathrm{acc}}, \\
n_i &\leftarrow n_i\,\operatorname{clamp}\!\left(1 - \frac{\Delta q_{\mathrm{acc},i}}{\max(q_i,\ 10^{-12})},\ 0,\ 1\right)
\end{aligned} \tag{5.13c}
$$

Species-specific terminal fall speeds $(v_i, v_r, v_s, v_g)$ evaluate incoming-flux-supported effective mixing ratios $q_{x,\mathrm{eff},k}$ with reference cloud-ice fall speed $V_{TI} = 1.10\ \mathrm{m\ s^{-1}}$, air-density scaling $f_\rho$, crystal-habit scaling $f_{\mathrm{habit}}(T)$ representing smaller pristine crystals in cold upper-tropospheric anvils relative to larger warm-cloud aggregates (Heymsfield & Iaquinta, 2000; Hong et al., 2004), and species fall-speed scale factors $(s_r, s_s, s_g)$ derived from $(a_m, \rho_m)$:

$$
\begin{aligned}
q_{i,\mathrm{eff},k} &= \max\!\left(q_{i,k},\ \frac{F_{i,k+1}}{0.2\,\rho_{d,k}}\right), \quad q_{r,\mathrm{eff},k} = \max\!\left(q_{r,k},\ \frac{F_{r,k+1}}{3.0\,\rho_{d,k}}\right), \\
q_{s,\mathrm{eff},k} &= \max\!\left(q_{s,k},\ \frac{F_{s,k+1}}{1.0\,\rho_{d,k}}\right), \quad q_{g,\mathrm{eff},k} = \max\!\left(q_{g,k},\ \frac{F_{g,k+1}}{3.0\,\rho_{d,k}}\right), \\
f_\rho &= \sqrt{\operatorname{clamp}\!\left(\frac{1.2}{\rho_d},\ 0.5,\ 6.0\right)}, \qquad f_{\mathrm{habit}}(T) = 0.75 + 0.25\,\sigma\!\left(\frac{T - 243.15}{7.0}\right), \\
v_{i,\mathrm{sc}} &= \max\!\left(\frac{V_{TI}}{0.35},\ 0.20\right)f_{\mathrm{habit}}(T), \qquad v_i = \operatorname{clamp}\!\left(\left[0.08 + 0.24\left(\frac{q_{i,\mathrm{eff}}}{10^{-4}}\right)^{0.25}\right]v_{i,\mathrm{sc}},\ 0.06\,v_{i,\mathrm{sc}},\ 0.45\,v_{i,\mathrm{sc}}\right), \\
v_r &= \operatorname{clamp}\!\big(6.5\,s_r\,(10^3\rho_d q_{r,\mathrm{eff}})^{0.14} f_\rho,\ 1.0\,s_r,\ 9.5\,s_r\big), \\
v_s &= \operatorname{clamp}\!\big(1.1\,s_s\,(10^3\rho_d q_{s,\mathrm{eff}})^{0.10} f_\rho,\ 0.3\,s_s,\ 2.2\,s_s\big), \qquad v_g = \operatorname{clamp}\!\big(4.2\,s_g\,(10^3\rho_d q_{g,\mathrm{eff}})^{0.18} f_\rho,\ 0.8\,s_g,\ 8.5\,s_g\big)
\end{aligned} \tag{5.14}
$$

Number-conserving transfers accompany snow-to-graupel riming and Biggs rain freezing, and warm layers ($T_k > 273.15\ \mathrm{K}$) melt both local snow/graupel and falling snow, graupel, and cloud ice over layer residence time $\tau_{m,x} = \max(\Delta t, \Delta z_k / v_{x,k})$ prior to implicit upwind sedimentation, thermally capped by $(T_k - T_0)c_{pd}/L_{f0}$:

$$
\begin{aligned}
\Delta n_{s\to g} &= n_s\frac{\Delta q_{s\to g}}{\max(q_s,\ 10^{-12})}, \qquad \Delta n_{r,\mathrm{frz}} = n_r\frac{\Delta q_{r,\mathrm{frz}}}{\max(q_r,\ 10^{-12})}, \qquad n_g \leftarrow n_g + \frac{\Delta q_{c\to g} + \Delta q_{s\to g}}{2.0\times 10^{-7}} + \frac{\Delta q_{r,\mathrm{frz}}}{2.5\times 10^{-7}}, \\
f_{m,x,\mathrm{loc}} &= -\operatorname{expm1}\!\big(-c_{\mathrm{loc},x}(T - T_0)\Delta t\big), \qquad (c_{\mathrm{loc},s}, c_{\mathrm{loc},g}) = (0.008,\ 0.004)\ \mathrm{K^{-1}\ s^{-1}}, \\
\tau_{m,x} &= \max\!\left(\Delta t,\ \frac{\Delta z_k}{v_{x,k}}\right), \qquad f_{m,x,\mathrm{sed}} = s_{\mathrm{mlt}}\!\big[-\operatorname{expm1}\!\big(-c_{m,x}(T_k - T_0)\tau_{m,x}\big)\big], \qquad (c_{m,s}, c_{m,g}, c_{m,i}) = (0.025,\ 0.012,\ 0.050)\ \mathrm{K^{-1}\ s^{-1}}, \\
s_{\mathrm{mlt}} &= \min\!\left(1,\ \frac{\max(T_k - T_0,\ 0)\,c_{pd}/L_{f0}}{\max(\sum_{x\in\{s,g,i\}} f_{m,x,\mathrm{raw}}(q_{x,k} + \frac{\Delta t}{m_k}F_{x,k+1}),\ 10^{-18})}\right)
\end{aligned} \tag{5.14a}
$$

Top-down implicit upwind sedimentation from layer $k$ to $k-1$ yields intermediate grid-cell concentrations and downward fluxes $(q_{x,k}^*, F_{x,k}^*)$:

$$
q_{x,k}^* = \frac{m_k q_{x,k}^{\mathrm{in}} + \Delta t\,F_{x,k+1}^{\mathrm{in}}}{m_k + \Delta t\,\rho_{d,k} v_{x,k}}, \qquad F_{x,k}^* = \rho_{d,k} v_{x,k} q_{x,k}^*, \qquad x\in\{i, r, s, g\} \tag{5.15}
$$

Within each layer $k$ of the same top-down sweep, rain evaporation relative to liquid saturation $q_{\mathrm{sat,w}}$ and snow/graupel sublimation relative to ice saturation $q_{\mathrm{sat,i}}$ act on the combined in-cell and incoming sedimentation budget $q_{x,\mathrm{avail}} = q_{x,k}^{\mathrm{in}} + (\Delta t / m_k) F_{x,k+1}^{\mathrm{in}}$ using the Klemp & Wilhelmson (1978, Eq. 2.14a) ventilation and vapor-diffusivity formulation evaluated in **CGS air density** $\rho_{\mathrm{cgs}} = 10^{-3}\rho_d\ [\mathrm{g\ cm^{-3}}]$ at $q_{x,k}^*$ (scaled by $0.65$ for snow and $0.45$ for graupel, sharing sequential wet-bulb ice subsaturation budget `sub_rem`), conserving column water mass and moist enthalpy identically. Post-adjustment cloud-droplet activation updates $n_c$ proportionally toward $n_{c,\mathrm{tgt}}$ without re-applying $\alpha_{\mathrm{num}}$:

$$
\begin{aligned}
\rho_{\mathrm{cgs}} &= 10^{-3}\rho_d, \qquad c_{\mathrm{vent},x} = 1.6 + 124.9\,(\rho_{\mathrm{cgs}} q_{x,k}^*)^{0.2046}, \qquad D_{\mathrm{KW},p} = 5.4\times 10^5 + \frac{2.55\times 10^8}{p\,q_{\mathrm{sat},p}}, \\
E_x &= \frac{\alpha_x\,(1 - q_v/q_{\mathrm{sat},p})\,c_{\mathrm{vent},x}\,(\rho_{\mathrm{cgs}} q_{x,k}^*)^{0.525}}{\rho_{\mathrm{cgs}} D_{\mathrm{KW},p}}, \qquad \alpha_r = 1,\ \alpha_s = 0.65,\ \alpha_g = 0.45, \\
\Delta q_{\mathrm{ev},x} &= \min\!\left(\big(1 - e^{-(E_x / q_{x,\mathrm{avail}})\Delta t}\big) q_{x,\mathrm{avail}},\ \frac{\max(q_{\mathrm{sat},p} - q_v,\, 0)}{1 + \frac{L_p^2 q_{\mathrm{sat},p}}{c_{pd} R_v T^2}}\right), \\
\big(q_{x,k}^{n+1},\, F_{x,k}\big) &= \left(1 - \frac{\Delta q_{\mathrm{ev},x}}{q_{x,\mathrm{avail}}}\right)\big(q_{x,k}^*,\, F_{x,k}^*\big), \\
n_{c,\mathrm{act}} &= n_c + \operatorname{clamp}\!\left(\frac{q_c - q_c^{\mathrm{pre}}}{\max(q_c,\ 10^{-12})},\ 0,\ 1\right)\max(n_{c,\mathrm{tgt}} - n_c,\, 0)
\end{aligned} \tag{5.15a}
$$

Following vertical sedimentation and evaporation, final saturation adjustment branches across $T_{\mathrm{hom}} = 235.15\ \mathrm{K}$ using the scale-aware Smith (1990) symmetric triangular total-water PDF of half-width $\delta_{\mathrm{RH}} = \min(\delta_{\mathrm{RH,base}} + \delta_{\mathrm{RH,sc}}, 0.34)$. The base half-width scales $\delta_{\mathrm{RH},0}(\Delta x) = \delta_{\mathrm{RH,b}}\,\operatorname{clamp}((\Delta x_{\mathrm{CRM}} - 100)/1900, 0, 1)$ (with default $\delta_{\mathrm{RH,b}} = 0.070$ via `mp6_subgrid_drh_base`) by Exner LCL height $f_{\mathrm{LCL}}$ ($f_{\mathrm{LCL},0} = 0$), pressure ramp $f_p(p)$ (enforcing $\delta_{\mathrm{RH}} \equiv 0$, i.e. a strict $\mathrm{RH}_{\mathrm{mix/ice}} \ge 100\%$ cirrus nucleation gate for $p \le 550\ \mathrm{hPa}$), cold-cloud taper $f_{\mathrm{cold}}$ ($250.15\ \mathrm{K}$), and local inversion stability $f_{\mathrm{inv}}$. Over marine boundary layers ($\Pi_0 - \Pi \in [0.0035\Pi_0, 0.070\Pi_0]$, $T_{li} > 248.15\ \mathrm{K}$), the Kawai, Koshiro & Webb (2017, Eq. 3) Estimated Cloud-Top Entrainment Index ($\mathrm{ECTEI}$) derived from Wood & Bretherton (2006) Estimated Inversion Strength ($\mathrm{EIS}$) and the downward-propagating nonlocal capping-inversion closure $\delta_{\mathrm{RH,sc}}$ govern subtropical stratocumulus partial condensation and its thermodynamic warming response:

$$
\begin{aligned}
\delta_{\mathrm{RH,base}} &= \min\!\left(0.20,\ \delta_{\mathrm{RH},0}(\Delta x)\,f_{\mathrm{LCL}}\,\operatorname{clamp}\!\left(\frac{p - 55000}{25000},\ 0,\ 1\right)\operatorname{clamp}\!\left(\frac{300 - \theta_{li}}{12},\ 0.04,\ 1\right)\operatorname{clamp}\!\left(\frac{T_{li} - 250.15}{20},\ 0.30,\ 1\right)f_{\mathrm{inv}}\right), \\
\mathrm{EIS} &= (\theta_{li,700} - \theta_{li,0}) - \Gamma_{m,850}\max(z_{700} - z_{\mathrm{LCL}},\ 0), \qquad \mathrm{ECTEI} = \mathrm{EIS} - 0.23\,\frac{L_{v0}}{c_{pd}}\max(q_{n,0} - q_{n,700},\ 0), \\
S_{\mathrm{sc},k} &= \max_{j \ge k}\!\big(w_{z,\mathrm{sc},j}\,S_j\,e^{-(z_j - z_k)/450\ \mathrm{m}}\big), \\
w_{\mathrm{sc}} &= f_{\mathrm{ocn}}\,f_{\mathrm{scale}}\,w_{\mathrm{dry}}^{3/2}\,\operatorname{clamp}\!\left(\frac{\mathrm{ECTEI} + 4.5}{5.2},\ 0,\ 1\right)\operatorname{clamp}\!\left(\frac{\mathrm{EIS} - 0.8}{2.4},\ 0,\ 1\right)\operatorname{clamp}\!\left(\frac{T_{li,0} - 267.15}{3.5},\ 0,\ 1\right)w_{\mathrm{coupled}}, \\
\delta_{\mathrm{RH,sc},k} &= w_{z,\mathrm{sc},k}\,\operatorname{clamp}\!\left(\frac{T_{li,k} - 248.15}{12.0},\ 0,\ 1\right)w_{\mathrm{sc}}\,\min\!\big(68.0\max(S_{\mathrm{sc},k} - 0.0018,\ 0),\ 0.30\big), \\
\delta_{\mathrm{RH}} &= \min(\delta_{\mathrm{RH,base}} + \delta_{\mathrm{RH,sc}},\ 0.34), \qquad d_s = \delta_{\mathrm{RH}}\,q_{\mathrm{sat}}(T, p), \qquad u = \frac{q_n - q_{\mathrm{sat}}(T, p)}{d_s}, \\
q_{\mathrm{cond}} &= \begin{cases}
0, & u \le -1, \\
\frac{d_s}{6}(1 + u)^3, & -1 < u \le 0, \\
q_n - q_{\mathrm{sat}} + \frac{d_s}{6}(1 - u)^3, & 0 < u < 1, \\
q_n - q_{\mathrm{sat}}, & u \ge 1
\end{cases}
\end{aligned} \tag{5.15b}
$$

where $f_{\mathrm{LCL}} = \operatorname{clamp}((\Pi_0 - \Pi - 0.0025\Pi_0)/(0.0055\Pi_0), 0, 1)$, $f_{\mathrm{inv}} = 1 + 10\operatorname{clamp}(\partial_z\theta_{li}^+ - 0.015, 0, 0.030)$, $w_{\mathrm{dry}} = \operatorname{clamp}((0.58 - \mathrm{RH}_{\mathrm{MFT}})/0.24, 0, 1)$ over $\Pi/\Pi_0 \in [0.815, 0.905]$, $w_{\mathrm{coupled}} = \operatorname{clamp}((0.025 - \partial_z\theta_{li,01})/0.015, 0, 1)$, $f_{\mathrm{scale}} = \operatorname{clamp}((\Delta x_{\mathrm{CRM}} - 100)/1150, 0, 1)$, and damped Newton iterations conserve $T_{li}$ and $\theta_{li}$ identically. In the OSSP student closure (`src/aoba/crm_self_distill.py`, Section 8.7), saturation adjustment instead uses a parameter-free Clausius–Clapeyron solve plus a convex-hull cubic subgrid condensation interpolation on the exact symmetric non-negative PDF interval $[q_{\mathrm{eq}}, q_{\mathrm{cap}}]$ (Eq. 8.14b), and all layers above the CRM lid ($k \ge k_{\mathrm{top,crm}}$) obey the exact rigid-lid identity.

### 5.6 Selectable CRM Non-Inductive Lightning, $\mathrm{LNO}_x$ & Upper-Atmospheric TLEs (`lightning_scheme`)

Both lightning schemes operate on the embedded CRM hydrometeor and vertical-velocity fields without geographic lookup tables and supply identical `LightningDiagnostics` fields (subcolumn total/CG flash rates and mass-conserving $\mathrm{LNO}_x$ deposition) to SPITFIRE wildfire, prognostic ozone chemistry, and terrestrial/marine nitrogen budgets.

| `lightning_scheme` | Prognostic Charge Variables | Physics Scope & Discharge Treatment | Relative Cost & Recommended Use |
| :--- | :--- | :--- | :--- |
| `"diagnostic"` | None (diagnostic) | McCaul et al. (2009) mixed-phase graupel-updraft flux & IWP proxy with Price & Rind (1993) cold-cloud-depth IC/CG ratio. | Negligible overhead; default `lightning_scheme` is `"explicit_bulk"`. |
| `"explicit_bulk"` *(default)* | 5-species charge densities $\rho_{q,s}\ (s\in\{c,r,i,s,g\})$ | SCALE-LT-class explicit Takahashi (1978) / Sato et al. (2019) $T$–LWC polarity-reversal riming electrification, conservative 3D transport & gravitational sedimentation, exact FFT + Thomas Poisson electric-field solve, and Dwyer (2003) / Fierro et al. (2013) dielectric-breakdown IC/CG discharges. | Moderate CRM overhead (5 extra charge arrays + 1 non-iterative FFT-Thomas solve per host step); suited for 3D CRM deep-convection and thunderstorm-electrification studies. |

#### 5.6.1 Diagnostic Non-Inductive Charging Scheme (`lightning_scheme = "diagnostic"`, `src/aoba/lightning.py`)

From CRM-resolved updrafts $w_+ = \max(\bar{w}_k, 0)$ and graupel mixing ratio $q_g$ (using prognostic $q_g$ in `six_class_2m` or the $0.25$ rimed-graupel fallback $q_{g,\mathrm{diag}} = 0.25\,\operatorname{clamp}((T_0 - T)/(T_0 - T_{00p}), 0, 1)\operatorname{clamp}((T - T_{00g})/(T_{0g} - T_{00g}), 0, 1)\,q_p$ otherwise), a mixed-phase Gaussian weight $W_T(T)$ centered on the $-15^\circ\mathrm{C}$ ice–graupel charge-separation zone determines the McCaul et al. (2009) / Saunders et al. (1991) non-inductive charging metrics $(G_{\max}, G_{\mathrm{chg}})$ and total flash rate $\mathcal{F}_{\mathrm{tot}}$ (global calibration $c_{\mathrm{cal}} = 2.1$):

$$
\begin{aligned}
W_T(T) &= \exp\!\left(-\left(\frac{T - 258.15}{7.0}\right)^2\right), \\
G_{\max} &= \max_k\!\big[W_T(T_k)\,\rho_{d,k}\,w_{+,k}\,(10^3 q_{g,k})\big], \\
G_{\mathrm{chg}} &= \max_k\!\big[W_T(T_k)\,\rho_{d,k}\,w_{+,k}^{1.65}\,(10^3 q_{g,k})\big]
\end{aligned} \tag{5.16}
$$

From $(G_{\max}, G_{\mathrm{chg}})$ and total ice water path $\mathrm{IWP}_{\mathrm{tot}}$, the McCaul et al. (2009) flux terms $(F_1, F_2)$ and total flash-rate density $\mathcal{F}_{\mathrm{tot}}$ follow as:

$$
\begin{aligned}
F_1 &= 0.042\,G_{\mathrm{chg}}, \qquad F_2 = 0.20\,\mathrm{IWP}_{\mathrm{tot}}\left(\frac{G_{\max}}{G_{\max} + 1.8}\right)^2, \\
\mathcal{F}_{\mathrm{tot}} &= \frac{c_{\mathrm{cal}}(0.95 F_1 + 0.05 F_2)}{300\times 10^6}\ [\mathrm{flashes\ m^{-2}\ s^{-1}}]
\end{aligned} \tag{5.17}
$$

The intracloud-to-cloud-to-ground ratio $Z$ and CG fraction $f_{\mathrm{CG}}$ follow the Price & Rind (1993, Eq. 1) quartic polynomial in cold-cloud thickness $H\in[5.5, 14.0]\ \mathrm{km}$ between the $0^\circ\mathrm{C}$ freezing level (restricted to $z < 12\ \mathrm{km}$) and ice cloud top ($q_i + q_{p,\mathrm{ice}} \ge 10^{-5}$, restricted to $z < 22\ \mathrm{km}$ so high-top stratopause warming at $\sim 50\ \mathrm{km}$ never corrupts $H$). Using Schumann & Huntrieser (2007) yield $Y_{\mathrm{N}} = 3.5\ \mathrm{kg\ N\ flash^{-1}}$ ($S_{\mathrm{N,loc}} = Y_{\mathrm{N}}\mathcal{F}_{\mathrm{tot}}$), conservative $\mathrm{LNO}_x$ deposition blends 50% local and 50% global-mean production:

$$
\begin{aligned}
Z &= \operatorname{clamp}\!\big(0.021 H^4 - 0.648 H^3 + 7.493 H^2 - 36.54 H + 63.09,\ 1,\ 19\big), \\
f_{\mathrm{CG}} &= \frac{1}{1 + Z}, \qquad D_{\mathrm{N,LNOx}} = 0.50\,S_{\mathrm{N,loc}} + 0.50\,\overline{S}_{\mathrm{N,glob}}
\end{aligned} \tag{5.18}
$$

#### 5.6.2 Explicit Bulk Cloud Electrification & Discharge Scheme (`lightning_scheme = "explicit_bulk"`, `src/aoba/lightning_explicit.py`)

In `explicit_bulk` mode, volumetric electric charge densities $\rho_{q,s}\ [\mathrm{C\ m^{-3}}]$ are prognosed across five condensed hydrometeor species $s \in \{c, r, i, s_{\mathrm{nw}}, g\}$ on the 2D/3D CRM mesh (with the same $0.25$ diagnostic graupel fallback when `six_class_2m` is off). Because horizontal grid spacing $\Delta x_{\mathrm{eff}} = \max(\sqrt{\Delta x\,\Delta y}, \Delta x_{\mathrm{ref}})$ above the convective-core reference scale $\Delta x_{\mathrm{ref}} = 500\ \mathrm{m}$ dilutes subgrid updraft liquid water, riming collisions evaluate the core liquid water content $\mathrm{LWC}_{\mathrm{core}} = 10^3\rho_d q_c \sqrt{\Delta x_{\mathrm{eff}}/\Delta x_{\mathrm{ref}}}\ [\mathrm{g\ m^{-3}}]$. Rebounding graupel–ice and graupel–snow collisions transfer charge $\delta q_{\mathrm{coll}}(T, \mathrm{LWC}_{\mathrm{core}}, \mathrm{RAR}, w_+)$ to graupel following a smooth Takahashi (1978) / Saunders & Peck (1998) / Deierling & Petersen (2008) / Sato et al. (2019) polarity-reversal, rime-accretion-rate, convective updraft-speed, and cloud-droplet concentration law active within $-40^\circ\mathrm{C} < T_C < 0^\circ\mathrm{C}$ ($\delta q_{\max} = 1.0\times 10^{-13}\ \mathrm{C}$ = $100\ \mathrm{fC}$, Mansell et al., 2005; $\mathrm{RAR} = \mathrm{LWC}_{\mathrm{core}} v_{t,g}$ with half-saturation $\mathrm{RAR}_0 = 1.6\ \mathrm{g\ m^{-2}\ s^{-1}}$, upward vertical velocity $w_+ = \max(w, 0)$ with resolution-aware half-saturation $w_0 = \operatorname{clamp}(w_{0,\mathrm{ref}}\,(2000\ \mathrm{m} / \Delta x_{\mathrm{eff}})^{0.35}\,c_{w,\mathrm{3D}},\ 0.1,\ 6.5)\ [\mathrm{m\ s^{-1}}]$ where $w_{0,\mathrm{ref}} = 2.5\ \mathrm{m\ s^{-1}}$ and $c_{w,\mathrm{3D}} = 0.62$ in 3D or $1.0$ in 2D, and droplet-concentration factor $f_{\mathrm{drop}}\in[0.003, 3.35]$ at half-saturation $N_{c,0} = 1.25\times 10^8\ \mathrm{m^{-3}}$), supplemented by Hallett–Mossop secondary rime-splintering ice concentration $N_{i,\mathrm{HM}}$ inside $-9^\circ\mathrm{C} < T_C < -2^\circ\mathrm{C}$ active riming zones:

$$
\begin{aligned}
T_{\mathrm{rev}}(\mathrm{LWC}_{\mathrm{core}}) &= -10.0 - 10.0\,\tanh\!\big(0.65(\mathrm{LWC}_{\mathrm{core}} - 0.55)\big), \\
f_{\mathrm{drop}} &= \operatorname{clamp}\!\left(0.003 + \frac{3.347\,(N_{c,\mathrm{STP}} / N_{c,0})^3}{1 + (N_{c,\mathrm{STP}} / N_{c,0})^3},\ 0.0,\ 3.35\right), \\
\delta q_{\mathrm{coll}} &= \delta q_{\max}\,\tanh\!\left(\frac{T_C - T_{\mathrm{rev}}}{4.0}\right)\frac{\mathrm{LWC}_{\mathrm{core}}}{\mathrm{LWC}_{\mathrm{core}} + 0.15}\,\frac{\mathrm{RAR}^2}{\mathrm{RAR}^2 + \mathrm{RAR}_0^2}\,\frac{w_+^2}{w_+^2 + w_0^2}\,f_{\mathrm{drop}}\,\sigma\!\left(\frac{T_C + 40}{3.0}\right)\sigma\!\left(-\frac{T_C}{1.5}\right)\,\mathbf{1}_{T_C < 0}, \\
N_{i,\mathrm{eff}} &= \max\!\left(N_i,\ 0.65\,N_{i,\mathrm{MP}},\ 4.0\times 10^4\,\max\!\left(1 - \frac{|T_C + 5.5|}{3.5},\ 0\right)\frac{\mathrm{LWC}_{\mathrm{core}}}{\mathrm{LWC}_{\mathrm{core}} + 0.10}\right), \\
N_{x,\mathrm{eff}} &= \max\!\left(N_x,\ 0.65\,N_{x,\mathrm{MP}}\right), \qquad x\in\{s, g\}
\end{aligned} \tag{5.19}
$$

where $\sigma(x) = (1 + e^{-x})^{-1}$ is the logistic gate and $N_{c,\mathrm{STP}} = \rho_0 n_c$ is the STP-normalized cloud-droplet number concentration ($\rho_0 = 1.225\ \mathrm{kg\ m^{-3}}$, $N_{c,0} = 1.25\times 10^8\ \mathrm{m^{-3}} = 125\ \mathrm{cm^{-3}}$; Avila et al., 1998; Mansell & Ziegler, 2013; Thornton et al., 2017). Gravitational sweep-out collision rates $R_{gi}, R_{gs}$ incorporate the scale-aware subgrid updraft-core co-location factor $C_{\mathrm{clump}} = \Delta x_{\mathrm{eff}} / \Delta x_{\mathrm{ref}}$ with rebound fraction $\alpha_{\mathrm{reb}} = 0.90$, generating strict zero-sum charge separation ($\Delta\rho_{q,g} = -(\Delta\rho_{q,i} + \Delta\rho_{q,s})$) integrated with exact continuous exponential source–decay duration $\Delta t_{\mathrm{chg}} = \tau_{\mathrm{ion}}(1 - e^{-\Delta t / \tau_{\mathrm{ion}}})$ ($\tau_{\mathrm{ion}} = 600\ \mathrm{s}$; Chiu, 1978). Rather than clamping excess charging, each column converts charge separation exceeding the quasi-steady dielectric-breakdown storage scale $Q_{\mathrm{break}} = 3.0\ \mathrm{nC\ m^{-3}}$ (Stolzenburg et al., 1998) into an unbounded multi-flash cycle factor $M_{\mathrm{cyc}}$ that preserves the vertical dipole profile and linear response to collision rate and droplet concentration, coupled to conservative periodic horizontal donor-cell advection, unconditionally stable implicit vertical advection–sedimentation with terminal fall speeds $v_{t,s}$, melting transfer from graupel/snow to rain above $0^\circ\mathrm{C}$, and dry-air leakage ($\tau_{\mathrm{dry}} = 300\ \mathrm{s}$):

$$
\begin{aligned}
R_{gx} &= C_{\mathrm{clump}}\,\alpha_{\mathrm{reb}}\,\frac{\pi}{4}(D_g + D_x)^2\,|v_{t,g} - v_{t,x}|\,N_g N_x, \qquad x\in\{i, s\}, \\
M_{\mathrm{cyc}} &= \max\!\left(1,\ \frac{\max_k \max(|\Delta\rho_{q,i}^{\mathrm{raw}}|,\ |\Delta\rho_{q,s}^{\mathrm{raw}}|,\ |\Delta\rho_{q,g}^{\mathrm{raw}}|)}{Q_{\mathrm{break}}}\right), \qquad \Delta\rho_{q,x} = \frac{\Delta\rho_{q,x}^{\mathrm{raw}}}{M_{\mathrm{cyc}}}, \quad \Delta\rho_{q,g} = -(\Delta\rho_{q,i} + \Delta\rho_{q,s}), \\
\frac{\partial \rho_{q,s}}{\partial t} &= -\nabla_h\cdot(\mathbf{u}_h \rho_{q,s}) - \frac{\partial}{\partial z}\big[(w - v_{t,s})\rho_{q,s}\big] + S_{\mathrm{ni},s} + S_{\mathrm{melt},s} - \frac{\rho_{q,s}}{\tau_{\mathrm{rel},s}}
\end{aligned} \tag{5.20}
$$

Above $T_0 = 273.15\ \mathrm{K}$, melting snow and graupel transfer their charge conservatively onto rain over a $180\ \mathrm{s}$ exponential relaxation timescale:

$$
\begin{aligned}
f_{\mathrm{melt},q} &= \operatorname{clamp}\!\left(\frac{T - T_0}{3.0},\ 0,\ 1\right)\big(1 - e^{-\Delta t / 180}\big), \\
\rho_{q,r} &\leftarrow \rho_{q,r} + f_{\mathrm{melt},q}(\rho_{q,s} + \rho_{q,g}), \qquad \rho_{q,s} \leftarrow (1 - f_{\mathrm{melt},q})\rho_{q,s}, \qquad \rho_{q,g} \leftarrow (1 - f_{\mathrm{melt},q})\rho_{q,g}
\end{aligned} \tag{5.20a}
$$

From total space charge $\rho_q = \sum_s \rho_{q,s}$, the 2D/3D electrostatic potential $\Phi_e$ and electric field $\mathbf{E} = -\nabla \Phi_e$ satisfy Poisson's equation with periodic horizontal boundaries and grounded half-cell Dirichlet boundaries $\Phi_e(0) = \Phi_e(z_{\mathrm{top}}) = 0$. Each horizontal Fourier mode $(m, n)$ with discrete eigenvalue $\lambda_{m,n}$ solves a stretched-grid vertical finite-volume tridiagonal system ($\Delta z_{\mathrm{dn},0} = \frac{1}{2}\Delta z_0$, $\Delta z_{\mathrm{dn},k} = \Delta z_{\mathrm{up},k-1} = \frac{1}{2}(\Delta z_{k-1} + \Delta z_k)$, $\Delta z_{\mathrm{up},N_z-1} = \frac{1}{2}\Delta z_{N_z-1}$, $c_{\mathrm{dn},k} = 1/\Delta z_{\mathrm{dn},k}$, $c_{\mathrm{up},k} = 1/\Delta z_{\mathrm{up},k}$), followed by centered electric-field reconstruction:

$$
\begin{aligned}
\nabla^2 \Phi_e &= -\frac{\rho_q}{\varepsilon_0}, \qquad \lambda_{m,n} = \frac{4}{\Delta x^2}\sin^2\!\left(\frac{\pi m}{N_x}\right) + \frac{4}{\Delta y^2}\sin^2\!\left(\frac{\pi n}{N_y}\right), \\
-c_{\mathrm{dn},k}\,\hat{\Phi}_{k-1} &+ \big(c_{\mathrm{dn},k} + c_{\mathrm{up},k} + \Delta z_k\,\lambda_{m,n}\big)\hat{\Phi}_k - c_{\mathrm{up},k}\,\hat{\Phi}_{k+1} = \frac{\Delta z_k}{\varepsilon_0}\hat{\rho}_{q,k}, \\
E_{x,i} &= -\frac{\Phi_{i+1} - \Phi_{i-1}}{2\Delta x}, \qquad E_{y,j} = -\frac{\Phi_{j+1} - \Phi_{j-1}}{2\Delta y}, \qquad E_{z,k} = -\frac{1}{2}\left(\frac{\Phi_{k+1} - \Phi_k}{\Delta z_{\mathrm{up},k}} + \frac{\Phi_k - \Phi_{k-1}}{\Delta z_{\mathrm{dn},k}}\right)
\end{aligned} \tag{5.21}
$$

Per-species volumetric space-charge density is guarded solely by a last-resort numerical overflow bound ($|\rho_{q,s}| \le 1.0\ \mathrm{mC\ m^{-3}}$, ~0% hit rate in operation), while physical space-charge magnitude is regulated continuously by dielectric breakdown. Whenever peak $|\mathbf{E}|$ in a CRM column exceeds the density- and resolution-scaled runaway-breakdown threshold $E_{\mathrm{crit}}$ ($E_{\mathrm{crit},0} = 110\ \mathrm{kV\ m^{-1}}$ at $\Delta x_{\mathrm{ref}} = 500\ \mathrm{m}$; Marshall et al., 1995; Fierro et al., 2013; Sato et al., 2019), a discharge channel spans all connected grid volumes with $|\mathbf{E}| \ge 0.30\,E_{\mathrm{crit}}$ (Fierro et al., 2013), neutralizing fraction $f_{\mathrm{neut}} = \min\big(0.30\operatorname{clamp}(\max(|\mathbf{E}|/E_{\mathrm{crit}}), 1.0, 6.0),\ 0.85\big)$ of local charge. Pure intracloud (IC) discharges equalize the channel positive and negative bipolar integrals ($Q_+ = \int_{\mathrm{chan}} \rho_q^+\,dV$, $Q_- = \int_{\mathrm{chan}} (-\rho_q)^+\,dV$, $Q_{\mathrm{pair}} = \min(Q_+, Q_-)$) so net space charge transfer vanishes identically without inverting polarity:

$$
\begin{aligned}
E_{\mathrm{crit}} &= E_{\mathrm{crit},0}\left(\frac{\Delta x_{\mathrm{ref}}}{\Delta x_{\mathrm{eff}}}\right)^{0.35}\max\!\left(\frac{\rho_d}{\rho_0},\ 0.05\right), \\
f_{\mathrm{neut}} &= \min\!\left(0.30\,\operatorname{clamp}\!\left(\max\frac{|\mathbf{E}|}{E_{\mathrm{crit}}},\ 1.0,\ 6.0\right),\ 0.85\right), \\
\Delta\rho_{q,s}^{\mathrm{neut}} &= -f_{\mathrm{vox}}\,\rho_{q,s}, \qquad f_{\mathrm{vox}} = \begin{cases}
f_{\mathrm{neut}}, & \text{CG discharge}, \\
f_{\mathrm{neut}}\,\frac{Q_{\mathrm{pair}}}{Q_+}, & \text{IC and }\rho_q > 0, \\
f_{\mathrm{neut}}\,\frac{Q_{\mathrm{pair}}}{Q_-}, & \text{IC and }\rho_q < 0
\end{cases}
\end{aligned} \tag{5.22}
$$

When a triggered discharge channel extends below $z_{\mathrm{cg,max}} = 7.5\ \mathrm{km}$ AGL or induces surface vertical field $|E_z(z_0)| \ge 0.08\,E_{\mathrm{crit}}(z_0)$, its cloud-to-ground (CG) fraction $f_{\mathrm{CG}}$ is determined continuously from the ratio of lower-column ($z \le z_{\mathrm{cg,max}}$) to full-column breakdown-normalized electrostatic field energy. Subcolumn total flash-rate density $\mathcal{F}_{\mathrm{tot}}$ follows from the neutralized bipolar charge magnitude ($Q_{\mathrm{flash}} = 15.0\ \mathrm{C\ flash^{-1}}$; Fierro et al., 2013; Rakov & Uman, 2003), feeding the same Schumann & Huntrieser (2007) mass-conserving $\mathrm{LNO}_x$ deposition flux:

$$
\begin{aligned}
\mathcal{F}_{\mathrm{tot}} &= \frac{1}{2\,Q_{\mathrm{flash}}\,\Delta t}\int_0^{z_{\mathrm{top}}} \left|\sum_s \Delta\rho_{q,s}^{\mathrm{neut}}\right|\,dz\ [\mathrm{flashes\ m^{-2}\ s^{-1}}], \\
f_{\mathrm{CG}} &= \mathbf{1}_{\mathrm{ground\text{-}link}}\,\operatorname{clamp}\!\left(\frac{\int_0^{z_{\mathrm{cg,max}}}(|\mathbf{E}|/E_{\mathrm{crit}})^2\,dz}{\int_0^{z_{\mathrm{top}}}(|\mathbf{E}|/E_{\mathrm{crit}})^2\,dz},\ 0.05,\ 0.80\right), \\
D_{\mathrm{N,LNOx}} &= 0.50\,Y_{\mathrm{N}}\mathcal{F}_{\mathrm{tot}} + 0.50\,\overline{Y_{\mathrm{N}}\mathcal{F}_{\mathrm{tot}}}_{\mathrm{glob}}
\end{aligned} \tag{5.23}
$$

In prognostic ozone chemistry (`src/aoba/ozone_chemistry.py`), column $\mathrm{LNO}_x$ production $D_{\mathrm{N,LNOx}}\ [\mathrm{kg\ N\ m^{-2}\ s^{-1}}]$ is injected across the upper-tropospheric convective anvil via a $350\ \mathrm{hPa}$ Gaussian weight profile $w_{\mathrm{LNOx},k}$ (Pickering et al., 1998) within the troposphere ($f_{\mathrm{trop}}$):

$$
w_{\mathrm{LNOx},k} = \exp\!\left[-\left(\frac{p_k/100 - 350}{180}\right)^2\right] f_{\mathrm{trop}}(p_k), \qquad \left.\frac{\partial\chi_{\mathrm{NOx},k}}{\partial t}\right|_{\mathrm{LNOx}} = \frac{M_d}{M_{\mathrm{N}}}\,\frac{D_{\mathrm{N,LNOx}}\,w_{\mathrm{LNOx},k}\,m_k}{\rho_{d,k}\Delta z_k\sum_m w_{\mathrm{LNOx},m}\,m_m} \tag{5.23a}
$$

When Online Surrogate Superparameterization (`enable_crm_self_distill = true`) is active, full-resolution 2 km CRM lightning executes on the active teacher subset (`1 / stride` host cells), and the map-free two-part Hurdle MLP `LightningSelfDistillNet` (mapping 15 universal column thermodynamic, mixed-phase hydrometeor, CAPE-proxy, convective-velocity, precipitation, and aerosol CCN features $\mathbf{x}$) predicts strike probability $p_{\mathrm{strike}}$, conditional log-compressed flash intensity $\ln(1 + \mathcal{F}_{\mathrm{tot}}/\mathcal{F}_0)$ ($\mathcal{F}_0 = 10^{-13}\ \mathrm{flashes\ m^{-2}\ s^{-1}}$), CG fraction $f_{\mathrm{CG}}$, and normalized cold-cloud depth $H_{\mathrm{cold}}/15\ \mathrm{km}$. Student inference enforces only the pure non-inductive mixed-phase presence guard $g_{\mathrm{mix}}$ (requiring both ice and supercooled liquid inside $-40\,^\circ\mathrm{C} < T < 0\,^\circ\mathrm{C}$) with no empirical thresholds or post-hoc gain rescaling, trained on dual-zone ring-and-reservoir GPU buffers via binary cross-entropy and shifted Poisson-deviance losses (Section 8.7, Eq. 8.16b):

$$
\begin{aligned}
g_{\mathrm{mix}} &= \mathbb{I}\!\left[\mathrm{IWP}_{\mathrm{mix}} > 10^{-5}\ \mathrm{kg\ m^{-2}}\ \land\ \mathrm{LWC}_{\mathrm{mix}} > 10^{-6}\ \mathrm{kg\ m^{-2}}\right], \\
p_{\mathrm{strike}} &= g_{\mathrm{mix}}\,\sigma(z_{\mathrm{act}}), \qquad \hat{\mathcal{F}}_{\mathrm{student}} = p_{\mathrm{strike}}\,\mathcal{F}_0\,\operatorname{expm1}\!\Big(\min\!\big(\operatorname{softplus}(z_{\mathrm{rate}}),\ 14.0\big)\Big)
\end{aligned} \tag{5.23b}
$$

#### 5.6.3 Optional Upper-Atmospheric TLEs: Sprite Halos, Red Sprites, ELVES, Blue Jets & Gigantic Jets (`enable_red_sprites = true`, `src/aoba/red_sprites.py`)

When `enable_red_sprites = true` (default `true`), a map-free quasi-electrostatic (QE) and electromagnetic-pulse (EMP) Transient Luminous Event (TLE) module resolves all five upper-atmospheric TLE classes (Sprite Halos, prompt and delayed Red Sprites, ELVES, Blue Jets, and Gigantic Jets) together with $\mathrm{N}_2$ optical emissions and mesospheric $\mathrm{NO}_x$ production across a 26-level mesospheric grid ($z \in [38, 88]\ \mathrm{km}$, $\Delta z = 2\ \mathrm{km}$) anchored hydrostatically to AOBA's upper-atmosphere $(\rho, T)$ (interpolating resolved $\rho(z)$ directly inside the model domain when `z_top >= 70 km`, and continuing hydrostatically above the lid using $T_{\mathrm{eff}}(z)$). Smooth twilight transition $f_{\mathrm{day}}(\mu_0)$ modulates the Wait & Spies (1964) / Pasko et al. (1997) D-region ionospheric electron density $N_e(z)$ ($h'_{\mathrm{night}} = 85\ \mathrm{km}, \beta_{\mathrm{night}} = 0.50\ \mathrm{km}^{-1}$; $h'_{\mathrm{day}} = 70\ \mathrm{km}, \beta_{\mathrm{day}} = 0.30\ \mathrm{km}^{-1}$) and total conductivity $\sigma(z)$ (combining electron mobility and cosmic-ray ion conductivity with the $>55\ \mathrm{km}$ scale-height roll-over from $6\ \mathrm{km}$ to $16\ \mathrm{km}$; Pasko et al., 1997, Fig. 6b), yielding dielectric relaxation time $\tau_\sigma(z) = \varepsilon_0/\sigma(z)$:

$$
\begin{aligned}
f_{\mathrm{day}} &= \operatorname{clamp}\!\left(\frac{\mu_0 + 0.10}{0.20},\ 0,\ 1\right), \qquad h' = 85(1 - f_{\mathrm{day}}) + 70 f_{\mathrm{day}}, \qquad \beta = 0.50(1 - f_{\mathrm{day}}) + 0.30 f_{\mathrm{day}}, \\
T_{\mathrm{eff}}(z) &= \operatorname{clamp}\!\big(T_{\mathrm{top}} - 1.8\,\operatorname{clamp}(z_{\mathrm{km}} - 50,\ 0,\ 35),\ 185,\ 265\big), \qquad \rho(z) = \rho_{\mathrm{top}}\exp\!\left(-\frac{z_{\mathrm{km}} - z_{\mathrm{top,km}}}{R_d\bar{T}/(10^3 g)}\right), \\
N_e(z) &= 1.43\times 10^{13}\exp\!\big(-0.15\,h' + (\beta - 0.15)(z_{\mathrm{km}} - h')\big)\ [\mathrm{m^{-3}}], \\
\sigma(z) &= q_e N_e(z)\,\mu_{e0}\frac{N_0}{N(z)} + 5\times 10^{-14}\exp\!\left(\frac{\min(z_{\mathrm{km}}, 55)}{6.0} + \frac{\max(z_{\mathrm{km}} - 55,\ 0)}{16.0}\right), \qquad \tau_\sigma(z) = \frac{\varepsilon_0}{\sigma(z)}
\end{aligned} \tag{5.24}
$$

Above a CG flash removing vertical charge moment change $\Delta M_Q = Q_{\mathrm{CG}} z_Q\ [\mathrm{C\ km}]$ over impulse timescale $\tau_f = 1\ \mathrm{ms}$, the conducting-ground image dipole QE field $E_{\mathrm{QE}}(z)$ is screened analytically by dielectric relaxation ($r = \tau_\sigma/\tau_f$, $u = \ln r$) and compared against the Townsend density-scaled conventional breakdown field $E_k(z) = E_{k0}(N/N_0)$ ($E_{k0} = 3.2\times 10^6\ \mathrm{V\ m^{-1}} \approx 120\ \mathrm{Td}$; Pasko et al., 1997):

$$
\begin{aligned}
E_{\mathrm{QE}}(z) &= \frac{\Delta M_Q}{\pi\varepsilon_0}\frac{z}{(z^2 - z_Q^2)^2}, \\
E_{\mathrm{peak}}(z) &= E_{\mathrm{QE}}(z)\,\exp\!\left(-\frac{u}{e^u - 1}\right), \qquad E_k(z) = E_{k0}\frac{N(z)}{N_0}
\end{aligned} \tag{5.25}
$$

Sprite halos occur above $E_{\mathrm{peak}} \ge 0.50\,E_k$ (Qin et al., 2014), prompt downward streamers above $E_{\mathrm{peak}} \ge E_k$ (Luque & Ebert, 2009), and delayed sprites via $\mathrm{O}^- + \mathrm{N}_2 \to \mathrm{N}_2\mathrm{O} + e^-$ associative electron detachment across $0.70\,E_k \le E_{\mathrm{peak}} < E_k$ whenever $\tau_\sigma \ge 1.5\ \mathrm{ms}$ (Luque & Gordillo-Vázquez, 2012). Integrating analytically over a stratiform-anvil-conditioned log-normal CG charge-moment distribution ($\sigma_{\ln} = 1.15$) yields exact exceedance probabilities via $\operatorname{erfc}$, while downward streamer propagation halts at stopping altitude $z_{\mathrm{stop}}$ where $E_{\mathrm{peak}}(z)$ falls below Ebert et al. (2010) positive/negative stability fields ($E_{\mathrm{st},0}^+ = 4.4\times 10^5$, $E_{\mathrm{st},0}^- = 1.25\times 10^6\ \mathrm{V\ m^{-1}}$):

$$
\begin{aligned}
P(\Delta M_Q \ge \Delta M_{Q,\mathrm{crit}}) &= \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln(\Delta M_{Q,\mathrm{crit}} / \Delta M_{Q,\mathrm{med}})}{\sqrt{2}\,\sigma_{\ln}}\right), \\
z_{\mathrm{stop}} &= \min\!\big\{z \le z_{\mathrm{init}} : E_{\mathrm{peak}}(z) \ge E_{\mathrm{st}}^\pm(z)\big\}
\end{aligned} \tag{5.26}
$$

Optical intensities of the crimson $\mathrm{N}_2$ 1st Positive band ($1\mathrm{PN}_2$, 650–750 nm; $A_{1P} = 1.7\times 10^5\ \mathrm{s^{-1}}$, $\mathrm{N}_2$ quenching below $\sim 53\ \mathrm{km}$) and violet/blue $\mathrm{N}_2$ 2nd Positive band ($2\mathrm{PN}_2$, 337 nm; $A_{2P} = 2.0\times 10^7\ \mathrm{s^{-1}}$, $\mathrm{O}_2$ quenching below $\sim 30\ \mathrm{km}$) reproduce the red-head to blue-tendril altitude transition (Pasko et al., 1997), and column mesospheric $\mathrm{NO}_x$ production follows Sentman et al. (2008; $Y_{\mathrm{NOx,sp}} = 5\times 10^{22}\ \mathrm{molecules\ sprite^{-1}}$):

$$
\begin{aligned}
Q_{1P}(z) &= \frac{A_{1P}}{A_{1P} + k_{q,1P} f_{\mathrm{N}_2} N(z)}, \qquad Q_{2P}(z) = \frac{A_{2P}}{A_{2P} + k_{q,2P} f_{\mathrm{O}_2} N(z)}, \\
S_{\mathrm{NOx,TLE}} &= \mathcal{F}_{\mathrm{sprite}}\,Y_{\mathrm{NOx,sp}}\,\operatorname{clamp}\!\left(\frac{z_{\mathrm{init}} - z_{\mathrm{stop}}}{25\ \mathrm{km}},\ 0.3,\ 2.0\right) + \mathcal{F}_{\mathrm{GJ}}\,Y_{\mathrm{NOx,GJ}}
\end{aligned} \tag{5.27}
$$

When `lightning_scheme = "explicit_bulk"` resolves 3D hydrometeor space charge, $z_Q$ and upper-charge positive-CG fraction $f_{+\mathrm{CG}}$ are diagnosed from the resolved 3D charge distribution (blended 50/50 with the stratiform-anvil factor $f_{\mathrm{anvil}}$), weighting sprite generation by $w_{\mathrm{pol}} = f_{+\mathrm{CG}} + 0.12(1 - f_{+\mathrm{CG}})$ and driving 99th-percentile reduced-field $1\mathrm{PN}_2$/$2\mathrm{PN}_2$ brightnesses $I_{1P}, I_{2P}\ [\mathrm{kR}]$:

$$
\begin{aligned}
f_{\mathrm{anvil}} &= \operatorname{clamp}\!\left(0.5\frac{\mathrm{IWP}}{\mathrm{IWP} + 0.25} + 0.5\operatorname{clamp}\!\left(\frac{H_{\mathrm{cold}} - 6.0}{7.0},\ 0,\ 1\right),\ 0,\ 1\right), \\
\Delta M_{Q,\mathrm{med}} &= 22.0 + 48.0\,f_{\mathrm{anvil}}\ [\mathrm{C\ km}], \qquad w_{\mathrm{pol}} = f_{+\mathrm{CG}} + 0.12(1 - f_{+\mathrm{CG}}), \\
\mathcal{F}_{\mathrm{sprite}} &= \mathcal{F}_{\mathrm{CG}}\,w_{\mathrm{pol}}\,\big(P_{\mathrm{prompt}} + P_{\mathrm{delay}}\big), \qquad \mathcal{F}_{\mathrm{halo}} = \mathcal{F}_{\mathrm{CG}}\,P_{\mathrm{halo}}, \\
I_{1P} &= \max_z\!\big[4500\,B_{\mathrm{str}}(z)\,\mathbf{1}_{x_E > 0.20}\,e^{-2.8/\max(x_E, 0.20)}\,Q_{1P}(z)\big]\ [\mathrm{kR}], \\
I_{2P} &= \max_z\!\big[1800\,B_{\mathrm{str}}(z)\,\mathbf{1}_{x_E > 0.25}\,e^{-4.2/\max(x_E, 0.25)}\,Q_{2P}(z)\big]\ [\mathrm{kR}]
\end{aligned} \tag{5.27a}
$$

where $x_E = \operatorname{clamp}(E_{\mathrm{peak},99}/E_k, 0, 4.0)$ and $B_{\mathrm{str}}(z) = 12$ inside active downward streamer channels ($z \le z_{\mathrm{init}}, E_{\mathrm{peak},99} \ge E_{\mathrm{st}}^\pm$) and $1$ elsewhere.

In addition to sprites and halos, the same TLE module evaluates EMP-driven ELVES at the nighttime D-region base (Inan et al., 1991; Barrington-Leigh & Inan, 1999; threshold $E_{\mathrm{EMP}} \ge 0.45\,E_k(z_{\mathrm{ion}})$ over return-stroke velocity $v_{\mathrm{rs}} = 1.5\times 10^8\ \mathrm{m\ s^{-1}}$, slant ring distance $R = 150\ \mathrm{km}$, median peak current $I_{\mathrm{med}} = 24.0 + 18.0\,f_{\mathrm{anvil}}\ [\mathrm{kA}]$, and log-normal spread $\sigma_{\ln,I} = 0.72$), stratospheric Blue Jets escaping overshooting cloud tops ($z_{\mathrm{cld}} \gtrsim 11.5\ \mathrm{km}$), and cloud-to-ionosphere Gigantic Jets (Pasko et al., 2002; Krehbiel et al., 2008; $Y_{\mathrm{NOx,GJ}} = 5\times 10^{23}\ \mathrm{molecules\ GJ^{-1}}$) bridging tall nocturnal convective tops ($z_{\mathrm{cld}} \gtrsim 14.2\ \mathrm{km}$) to the lower ionosphere:

$$
\begin{aligned}
E_{\mathrm{EMP}} &= \frac{\mu_0 v_{\mathrm{rs}} I_{\mathrm{peak}}}{2\pi R}\sin\theta\,\exp(-3.2\,f_{\mathrm{day}}), \\
\mathcal{F}_{\mathrm{ELVES}} &= \mathcal{F}_{\mathrm{CG}}\,\frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln(I_{\mathrm{crit}} / I_{\mathrm{med}})}{\sqrt{2}\,\sigma_{\ln,I}}\right), \qquad \mathcal{F}_{\mathrm{GJ}} = \mathcal{F}_{\mathrm{BJ}}\cdot 0.14\,\sigma\!\left(\frac{z_{\mathrm{cld}} - 14.2}{0.85}\right)(1 - 0.85\,f_{\mathrm{day}})\,\min\!\left(\frac{P_{\mathrm{halo}}}{0.05}, 1.5\right)
\end{aligned} \tag{5.28}
$$

Blue Jet initiation rate $\mathcal{F}_{\mathrm{BJ}}$ and terminal altitude $z_{\mathrm{BJ,top}}$ are determined from overshooting cloud-top height $z_{\mathrm{cld}}$, anvil electric field $E_{\mathrm{cld,eff}}$, and positive streamer stability field $E_{\mathrm{st}}^+(z_{\mathrm{cld}})$:

$$
\begin{aligned}
z_{\mathrm{cld}} &= \operatorname{clamp}\!\big(4.8 + \operatorname{clamp}(H_{\mathrm{cold}},\ 0,\ 14),\ 4.8,\ 18.0\big)\ [\mathrm{km}], \qquad g_{\mathrm{ov}} = \sigma\!\left(\frac{z_{\mathrm{cld}} - 11.5}{1.2}\right)f_{\mathrm{anvil}}, \\
E_{\mathrm{cld,eff}} &= \frac{10^3\,\Delta M_{Q,\mathrm{med}}}{2\pi\varepsilon_0\,(3500\ \mathrm{m})^3}\,g_{\mathrm{ov}}, \qquad r_{\mathrm{BJ}} = \frac{E_{\mathrm{cld,eff}}}{E_{\mathrm{st},0}^+\exp(-z_{\mathrm{cld}} / 7.2\ \mathrm{km})}, \\
\mathcal{F}_{\mathrm{BJ}} &= \mathcal{F}_{\mathrm{CG}}\cdot 0.008\,g_{\mathrm{ov}}\cdot\frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln(1.8 / \max(r_{\mathrm{BJ}},\ 10^{-4}))}{\sqrt{2}\,\sigma_{\ln}}\right), \qquad z_{\mathrm{BJ,top}} = \operatorname{clamp}\!\big(z_{\mathrm{cld}} + 14.0 + 10.0\tanh r_{\mathrm{BJ}},\ 24.0,\ 44.0\big)\ [\mathrm{km}]
\end{aligned} \tag{5.28b}
$$

---

## 6. Boundary-Layer Turbulence, Roughness Sublayer (RSL), MYNN 2.5 & 3D Smagorinsky–Lilly SGS

### 6.1 Canopy and Ocean Aerodynamic Roughness (`src/aoba/turbulence.py`)

Vegetated zero-plane displacement $d_0$ and roughness lengths $(z_{0m}, z_{0h})$ are derived analytically from prognostic canopy height $h_c$ and exposed $\mathrm{LAI}$ following a modified Raupach (1994, Eqs. 8, 10–11) formulation ($z_{0,\mathrm{soil}} = 0.01\ \mathrm{m}$):

$$
x = \sqrt{3.75\,\max(\mathrm{LAI}, 10^{-4})}, \qquad 1 - \frac{d_0}{h_c} = \frac{1 - e^{-x}}{x}, \qquad \frac{u_*}{U_h} = \min\!\left(\sqrt{0.003 + 0.075\,\mathrm{LAI}},\ 0.24\right) \tag{6.1}
$$

The resulting vegetated momentum and scalar aerodynamic roughness lengths are:

$$
z_{0m,\mathrm{land}} = \max\!\left(h_c\left(1 - \frac{d_0}{h_c}\right)\exp\!\left(-\frac{\kappa}{u_*/U_h}\right),\ z_{0,\mathrm{soil}}\right), \qquad z_{0h,\mathrm{land}} = e^{-2} z_{0m,\mathrm{land}} \tag{6.2}
$$

Ocean surface roughness follows the COARE 3.5 bulk parameterization (Fairall et al., 2003, Eq. 28; Edson et al., 2013; $\nu_a = 1.5\times 10^{-5}\ \mathrm{m^2\ s^{-1}}$) driven by ocean-current-relative wind $\mathbf{u}_{\mathrm{rel}} = \mathbf{u}_1 - \mathbf{u}_{\mathrm{ocn}}$, combining smooth viscous sublayer scaling, a wind-dependent Charnock wave-drag parameter $\alpha_{\mathrm{Ch}}(u_*)$ saturating in high winds, and roughness-Reynolds-number ($R_r = u_* z_{0m,\mathrm{ocn}}/\nu_a$) scalar interfacial transfer decay; when prognostic ocean waves are active (`src/aoba/ocean_waves.py`), Janssen (1991) wave-age stress modulation scales open-ocean momentum stress via $\chi_{\mathrm{drag}}(A_w)$ (Section 9.3 Eq. 9.9):

$$
\begin{aligned}
\alpha_{\mathrm{Ch}}(u_*) &= \operatorname{clamp}\!\big(0.011 + 0.038\,\max(u_* - 0.20,\ 0),\ 0.011,\ 0.028\big), \\
z_{0m,\mathrm{ocn}} &= \operatorname{clamp}\!\left(\frac{0.11\,\nu_a}{u_*} + \frac{\alpha_{\mathrm{Ch}}(u_*)\,u_*^2}{g},\ 10^{-6},\ 0.05\right), \\
R_r &= \max\!\left(\frac{u_* z_{0m,\mathrm{ocn}}}{\nu_a},\ 10^{-3}\right), \\
z_{0h,\mathrm{ocn}} = z_{0q,\mathrm{ocn}} &= \operatorname{clamp}\!\big(\min(1.1\times 10^{-4},\ 5.5\times 10^{-5}\,R_r^{-0.60}),\ 10^{-7},\ 1.1\times 10^{-4}\big)
\end{aligned} \tag{6.3}
$$

### 6.2 Monin–Obukhov Similarity and De Ridder (2010) Analytical RSL Correction

Enhanced turbulent mixing by coherent eddies within the canopy roughness sublayer ($z \le z_* = \max(2h_c - d_0, 0)$, dimensionless height $\chi = z/z_*$) is incorporated into Dyer (1974) and Paulson (1970) stability functions $(\Phi_i, \Psi_i)$ via the analytical RSL correction $\psi_i^*(\zeta, \chi)$ (De Ridder, 2010, Eqs. 16–22; $\mu_M = 2.59$, $\mu_H = 0.95$, $\nu_{\mathrm{RSL}} = 0.50$, $\lambda_{\mathrm{RSL}} = 1.50$):

$$
\psi_i^*(\zeta, \chi) = \Phi_i\!\left(\left(1 + \frac{\nu_{\mathrm{RSL}}}{\mu_i\chi}\right)\zeta\right)\frac{1}{\lambda_{\mathrm{RSL}}}\ln\!\left(1 + \frac{\lambda_{\mathrm{RSL}}}{\mu_i\chi}\right)e^{-\mu_i\chi}, \qquad i\in\{M, H\} \tag{6.4}
$$

The Businger–Dyer ($\zeta < 0$) and stable log-linear ($\zeta \in [0, 2]$) gradient and integrated stability functions $(\Phi_i, \Psi_i)$ evaluated in Eqs. (6.4)–(6.5) are:

$$
\begin{aligned}
\Phi_M(\zeta) &= \begin{cases} (1 - 16\zeta)^{-1/4}, & \zeta < 0, \\ 1 + 5\zeta, & \zeta \ge 0, \end{cases} \qquad
\Phi_H(\zeta) = \begin{cases} (1 - 16\zeta)^{-1/2}, & \zeta < 0, \\ 1 + 5\zeta, & \zeta \ge 0, \end{cases} \\
\Psi_M(\zeta) &= \begin{cases} 2\ln\!\left(\frac{1 + x}{2}\right) + \ln\!\left(\frac{1 + x^2}{2}\right) - 2\arctan x + \frac{\pi}{2}, & x = (1 - 16\zeta)^{1/4},\ \zeta < 0, \\ -5\zeta, & \zeta \ge 0, \end{cases} \\
\Psi_H(\zeta) &= \begin{cases} 2\ln\!\left(\frac{1 + (1 - 16\zeta)^{1/2}}{2}\right), & \zeta < 0, \\ -5\zeta, & \zeta \ge 0 \end{cases}
\end{aligned} \tag{6.4a}
$$

Given effective wind $U_{\mathrm{eff}}$ incorporating Beljaars (1995) convective boundary-layer buoyancy gustiness $w_{\mathrm{gust}}^2$ (supplemented in CRM and OSSP student subcolumns by Deardorff free-convection velocity $w_* = (z_i \max(B_{\mathrm{sfc}}, 0))^{1/3}$ with $z_i = 1000\ \mathrm{m}$ and cold-pool radial density-current outflow $\mathbf{u}'_{\mathrm{cp}}$, Section 8.7), canopy-top bounded dimensionless roughness coordinates $\chi = z / z_*$ and $\chi_{0i} = \min(\chi, \max(z_{0i} / z_*, 0.40))$ (Harman & Finnigan, 2007; Bonan et al., 2018, Eq. 6), and bulk Richardson number $\mathrm{Ri}_b$ (clamped to $[-5.0, 1.5]$), four fixed-point iterations converge stability $\zeta$ and profile functions $f_i$, yielding bulk transfer coefficients $(C_M, C_H, C_Q)$ and friction velocity $u_*$:

$$
\begin{aligned}
w_{\mathrm{gust}}^2 &= 0.25 + \operatorname{clamp}\!\big(2.2(\theta_{v,\mathrm{sfc}} - \theta_{v,1}),\ 0.0,\ 16.0\big), \qquad U_{\mathrm{eff}} = \sqrt{u_1^2 + v_1^2 + w_{\mathrm{gust}}^2}, \\
f_i &= \max\!\left(\ln\frac{z}{z_{0i}} - \Psi_i(\zeta) + \Psi_i(\zeta_{0i}) - \big[\psi_i^*(\zeta_{0i}, \chi_{0i}) - \psi_i^*(\zeta, \chi)\big],\ 0.8\right), \\
\zeta &\leftarrow \operatorname{clamp}\!\left(\operatorname{clamp}(\mathrm{Ri}_b,\ -5.0,\ 1.5)\frac{f_M^2}{f_H},\ -5,\ 2\right)
\end{aligned} \tag{6.5}
$$

From the converged profile functions $(f_M, f_H, f_Q)$, bulk surface transfer coefficients and friction velocity follow as:

$$
C_M = \frac{\kappa^2}{f_M^2}, \qquad C_H = \frac{\kappa^2}{f_M f_H}, \qquad C_Q = \frac{\kappa^2}{f_M f_Q}, \qquad u_* = \sqrt{C_M}\,U_{\mathrm{eff}} \tag{6.6}
$$

To eliminate $2\Delta t$ surface-atmosphere oscillations over tall rough canopies on thin lowest model layers ($\Delta z_0 = 2\max(z_{\mathrm{ref,rel}}, 5\ \mathrm{m})$), surface exchange applies the $C^\infty$-smooth Kalnay & Kanamitsu (1988) implicit lowest-layer conductance limiter (`_implicit_coupled_transfer`, `src/aoba/surface.py`; Section 7.6 Eq. 7.35b) with $\alpha_{\max} = 1.50$:

$$
\alpha_X = \frac{C_X U_{\mathrm{eff}}\Delta t}{2\max(z_{\mathrm{ref,rel}},\ 5\ \mathrm{m})}, \qquad C_{X,\mathrm{eff}} = \frac{C_X}{\sqrt{1 + (\alpha_X / 1.50)^2}}, \qquad X \in \{M, H, Q\} \tag{6.6a}
$$

### 6.3 Implicit MYNN Level 2.5 PBL Closure (`step_mynn_level25`)

Implements Nakanishi & Niino (2009) and SCALE-RM v5.5.5 (Sec. 8.2.1, Eqs. 8.96–8.176) with closure constants $B_1 = 24.0, B_2 = 15.0, C_2 = 0.75, C_3 = 0.352, C_5 = 0.20, \gamma_1 = 0.235, \mathrm{Pr}_N = 0.74$ (derived $A_1 = 1.180, A_2 = 0.6645, C_1 = 0.1371, \gamma_2 = 0.5525, R_{f1} = 0.3737, R_{f2} = 0.3131, R_{fc} = 0.2984$). Liquid–ice potential temperature $\theta_l$ serves as the conserved thermodynamic variable. The turbulent integral scale $L_T$ weights excess turbulent velocity $q_{\mathrm{exc}} = \max(q - \sqrt{2\,\mathrm{TKE}_{\min}}, 0)$ over the boundary-layer depth envelope ($z_{\mathrm{rel}} \le 4\ \mathrm{km}$, bounded to $[20, 500]\ \mathrm{m}$), and the master mixing length $L$ harmonically combines surface-layer ($L_S$), integral ($L_T$), and buoyancy ($L_B$) length scales subject to an altitude-tapered upper envelope $L_{\max}(z) = 30 + 120\exp(-\max(z - 1\ \mathrm{km}, 0)/800\ \mathrm{m})\ \mathrm{m}$:

$$
\begin{aligned}
\theta_l &= \theta - \frac{L_{v0} q_c + L_{s0} q_i}{c_{pd}\Pi}, \\
L_T &= \operatorname{clamp}\!\left(0.23\,\frac{\int_{0}^{4\ \mathrm{km}} q_{\mathrm{exc}}\,z_{\mathrm{rel}}\,dz}{\max\!\left(\int_{0}^{4\ \mathrm{km}} q_{\mathrm{exc}}\,dz,\ 10^{-4}\right)},\ 20,\ 500\right), \\
L &= \min\!\Big(\max\!\big[\big(L_S^{-1} + L_T^{-1} + L_B^{-1}\big)^{-1},\ 0.5\big],\ L_{\max}(z)\Big)
\end{aligned} \tag{6.7}
$$

Buoyancy frequency $N^2$ incorporates virtual potential temperature with condensate loading in unsaturated layers and moist conservative liquid potential temperature $\theta_l$ together with the continuous linear/triangular subgrid partial-condensation buoyancy fraction $r_{\mathrm{grid}} = \max(\mathbb{I}(q_c + q_i > 10^{-6}), r_{\mathrm{sub}})$ (linearly spanning $[0.865\,q_{sl}, 1.135\,q_{sl}]$) and thermodynamic coefficients $(a_{\mathrm{cond}}, b_{\mathrm{cond}}, c_{\mathrm{cond}})$ under both explicit condensation (`do_sat_adj = true`) and conservative subgrid-cloud preservation (`do_sat_adj = false`), while Level-2 equilibrium $q_2^2$ and ratio $\alpha_c$ determine Level-2.5 eddy diffusivities $(K_M, K_H)$ (bounded to $[0, 500]\ \mathrm{m^2\ s^{-1}}$):

$$
\begin{aligned}
a_{\mathrm{cond}} &= \frac{1}{1 + \dfrac{L_{v0}}{c_{pd}}\dfrac{\partial q_{sl}}{\partial T}}, \qquad b_{\mathrm{cond}} = \frac{T}{\theta}\frac{\partial q_{sl}}{\partial T}, \qquad c_{\mathrm{cond}} = \big[1 + \delta_v q_n - (1 + \delta_v)(q_c + q_i)\big]\frac{\theta L_{v0}}{T c_{pd}} - (1 + \delta_v)\theta, \\
r_{\mathrm{sub}} &= \operatorname{clamp}\!\left(\frac{q_n - 0.865\,q_{sl}}{\max(0.270\,q_{sl},\ 10^{-7})},\ 0,\ 1\right), \qquad r_{\mathrm{grid}} = \max\!\big(\mathbf{1}_{q_c + q_i > 10^{-6}},\ r_{\mathrm{sub}}\big), \\
\beta_\theta &= 1 + \delta_v q_n - (1 + \delta_v)(q_c + q_i) - r_{\mathrm{grid}}\, a_{\mathrm{cond}}\, b_{\mathrm{cond}}\, c_{\mathrm{cond}}, \qquad \beta_q = \delta_v\theta + r_{\mathrm{grid}}\, a_{\mathrm{cond}}\, c_{\mathrm{cond}}, \\
N^2 &= \frac{g}{\theta}\left(\beta_\theta\frac{\partial \theta_l}{\partial z} + \beta_q\frac{\partial q_n}{\partial z}\right), \\
q_2^2 &= B_1 L^2 S_{M2}(1 - R_f) S^2, \qquad \alpha_c = \min\!\left(\frac{q}{q_2},\ 1\right), \\
K_M &= \min(L q S_M,\ 500), \qquad K_H = \min(L q S_H,\ 500)
\end{aligned} \tag{6.8}
$$

Over boundary-layer liquid water path $\mathrm{LWP}_{\mathrm{PBL}} = \sum_{z_{\mathrm{rel}} \le 2500\ \mathrm{m}} \rho_d\max(q_c, 0)\Delta z$, cloud-top longwave radiative cooling generates top-down convective buoyancy flux $B_{\mathrm{rad}}$ that adds to surface buoyancy flux $B_{\mathrm{sfc}}$ to drive both Monin–Obukhov length $L_{\mathrm{MO}}$ (hence $L_S(\zeta)$) and convective velocity scale $q_c$ in buoyancy mixing length $L_B$, sustaining subtropical stratocumulus mixing and entrainment even when $B_{\mathrm{sfc}} \le 0$. Together with the Level-2 flux Richardson number $R_f$ and stability functions $(S_{H2}, S_{M2})$ and Level-2.5 stability polynomials $(\Phi_{1\dots 5}, S_M, S_H)$, the complete length-scale and stability-function closure is:

$$
\begin{aligned}
B_{\mathrm{rad}} &= 1.6\times 10^{-3}\big(1 - e^{-40.0\,\mathrm{LWP}_{\mathrm{PBL}}}\big)\ [\mathrm{m^2\ s^{-3}}], \qquad B_{\mathrm{eff}} = B_{\mathrm{sfc}} + B_{\mathrm{rad}}, \qquad L_{\mathrm{MO}} = -\frac{u_*^3}{\kappa\,B_{\mathrm{eff}}}, \\
L_S(\zeta) &= \begin{cases} \kappa z(1 - 100\zeta)^{0.20}, & \zeta < 0, \\ \dfrac{\kappa z}{1 + 2.7\zeta}, & 0 \le \zeta < 1, \\ \dfrac{\kappa z}{3.7}, & \zeta \ge 1, \end{cases} \qquad q_c = \big(\max(B_{\mathrm{eff}}, 0)\,L_T\big)^{1/3}, \qquad L_B = \begin{cases} \left(1 + 5\sqrt{\dfrac{q_c}{L_T N}}\right)\dfrac{q}{N}, & \zeta < 0, \\ \dfrac{q}{N}, & \zeta \ge 0, \end{cases} \\
R_f &= \frac{1}{2\alpha_f}\left[\mathrm{Ri} + \alpha_f R_{f1} - \sqrt{\mathrm{Ri}^2 + 2\alpha_f(R_{f1} - 2R_{f2})\mathrm{Ri} + (\alpha_f R_{f1})^2}\right], \qquad \alpha_f = \frac{A_1 F_1}{A_2 F_2}, \\
S_{H2} &= 3 A_2(\gamma_1 + \gamma_2)\frac{R_{fc} - R_f}{1 - R_f}, \qquad S_{M2} = \alpha_f\,\frac{R_{f1} - R_f}{R_{f2} - R_f}\,S_{H2}, \\
G_M &= \frac{L^2}{q^2}S^2, \qquad G_H = \operatorname{clamp}\!\left(-\frac{L^2}{q^2}N^2,\ -4.0,\ 0.028\right), \\
\Phi_1 &= 1 - 3\alpha_c^2 A_2 B_2(1 - C_3)G_H, \qquad \Phi_2 = 1 - 9\alpha_c^2 A_1 A_2(1 - C_2)G_H, \\
\Phi_3 &= \Phi_1 + 9\alpha_c^2 A_2^2(1 - C_2)(1 - C_5)G_H, \qquad \Phi_4 = \Phi_1 - 12\alpha_c^2 A_1 A_2(1 - C_2)G_H, \qquad \Phi_5 = 6\alpha_c^2 A_1^2 G_M, \\
S_M &= \operatorname{clamp}\!\left(\alpha_c A_1\frac{\Phi_3 - 3 C_1 \Phi_4}{\Phi_2 \Phi_4 + \Phi_5 \Phi_3},\ 0,\ 2.5\right), \qquad S_H = \operatorname{clamp}\!\left(\alpha_c A_2\frac{\Phi_2 + 3 C_1 \Phi_5}{\Phi_2 \Phi_4 + \Phi_5 \Phi_3},\ 0,\ 3.0\right)
\end{aligned} \tag{6.8a}
$$

Twice turbulent kinetic energy ($q^2 = 2e$, bounded to $[2\,\mathrm{TKE}_{\min}, 100]\ \mathrm{m^2\ s^{-2}}$) advances with explicit positive production $P_+ = \max(P, 0)$ and implicit tridiagonal Thomas diffusion ($3 K_M$), negative buoyancy sink, and equilibrium-consistent viscous dissipation $2 q_{\mathrm{diss}}/(B_1 L)$ where $q_{\mathrm{diss}} = \max\!\big(q,\ (B_1 L P_+ / 2)^{1/3}\big)$ guarantees monotonic convergence to the local cubic balance at large host time steps:

$$
\frac{\partial q^2}{\partial t} = 2\left(K_M S^2 - K_H N^2\right) + \frac{1}{\rho_d}\frac{\partial}{\partial z}\left(3\rho_d K_M \frac{\partial q^2}{\partial z}\right) - \frac{2 q^3}{B_1 L} \tag{6.9}
$$

At the lowest model layer ($k = 0$), total TKE production combines half the first interior interface production with the surface shear and buoyancy TKE source:

$$
P_{\mathrm{sfc},0} = \frac{1}{2}P_{1/2} + 2\max\!\left(\frac{u_*^3}{\kappa\max(z_{\mathrm{rel},0},\ 1.0)} + B_{\mathrm{sfc}},\ 0\right) \tag{6.9a}
$$

Implicit horizontal momentum diffusion folds opposing surface drag ($\tau_{\mathrm{sfc}}\cdot u_0 < 0$) into the lowest-layer diagonal coefficient $r_{\mathrm{drag}}$ to prevent large-step overshoot, and converts the exact discrete kinetic-energy dissipation from surface drag, interior vertical shear, and implicit momentum damping (Boville & Bretherton, 2003, Eq. 5; Shaw & Shepherd, 2007) into locally non-negative frictional heating $\Delta T_{\mathrm{fric},k}$ added to $\theta_l$ (or $\theta$ when `do_sat_adj = false`), while an analogous discrete KE dissipation heating $\Delta T_{\mathrm{gwd},k} = \max(\frac{1}{2}(|\mathbf{u}_0|^2 - |\mathbf{u}_1|^2), 0)/c_{pd}$ is applied for orographic and non-orographic gravity-wave drag:

$$
\begin{aligned}
r_{\mathrm{drag}} &= \frac{|\tau_{\mathrm{sfc}}|}{\max(|u_0|,\ 0.10)}, \\
\Delta E_{\mathrm{fric},k} &= \frac{m_k}{2}|\mathbf{u}^{n+1}_k - \mathbf{u}^n_k|^2 + \delta_{k,0}\max\!\big(-\Delta t\,\boldsymbol{\tau}_{\mathrm{eff}}\cdot\mathbf{u}^{n+1}_0,\ 0\big) + \frac{1}{2}\big(D_{k-1/2} + D_{k+1/2}\big), \qquad \Delta T_{\mathrm{fric},k} = \frac{\Delta E_{\mathrm{fric},k}}{c_{pd}\,m_k}
\end{aligned} \tag{6.10}
$$

### 6.4 Anisotropic 3D Smagorinsky–Lilly SGS Closure (`compute_smagorinsky_lilly_3d`)

Horizontal subgrid-scale mixing in the CRM applies Lilly (1962) with the Scotti, Meneveau & Lilly (1993) anisotropic filter aspect-ratio correction (SCALE-RM Eqs. 8.25–8.40; $C_S = 0.18$, $\mathrm{Pr}_N = 0.70$, $\mathrm{Ri}_c = 0.25$, $g_c = (1 - \mathrm{Pr}_N)/\mathrm{Ri}_c = 1.2$). The general triaxial filter factor $f(a_1, a_2)$ in aspect ratios $a_1 = \Delta_{\min}/\Delta_{\max}, a_2 = \Delta_{\mathrm{mid}}/\Delta_{\max}$ reduces for $\Delta_h = \sqrt{\Delta x \Delta y}$ and $a = \max(\Delta_h/\Delta z, \Delta z/\Delta_h)$ to the closed-form trigonometric/polynomial fit `scotti_aspect_factor` ($\beta_1 = \arctan(1/a), \beta_2 = \pi/2 - \beta_1$). Both `src/aoba/crm.py` and the fused GPU kernel `crm_sgs_eddy_uv` (`src/aoba/kernels_extra.py`) add a light background numerical viscosity $\nu_{\mathrm{bg}} = 0.001\,\Delta x\Delta y / 10$ and enforce the explicit horizontal diffusive stability ceiling $\nu_{\max}$:

$$
\begin{aligned}
f(a_1, a_2) &\approx \cosh\sqrt{\frac{4}{27}\Big[(\ln a_1)^2 - \ln a_1\ln a_2 + (\ln a_2)^2\Big]}, \qquad a_1 = \frac{\Delta_{\min}}{\Delta_{\max}},\quad a_2 = \frac{\Delta_{\mathrm{mid}}}{\Delta_{\max}}, \\
f(a) &= 1.736\,a^{1/3}\Big[4 P_1(\beta_1)a^{1/3} + 0.222 P_2(\beta_1)a^{-5/3} + 0.077 P_3(\beta_1)a^{-11/3} - 3\beta_1 + 4 P_1(\beta_2) + 0.222 P_2(\beta_2) + 0.077 P_3(\beta_2) - 3\beta_2\Big]^{-3/4}, \\
\lambda &= f(a)(\Delta x\Delta y\Delta z)^{1/3}, \qquad \nu_{\mathrm{bg}} = 0.001\,\frac{\Delta x\Delta y}{10.0}, \qquad \nu_{\max} = \frac{0.12}{\Delta t_{\mathrm{sub}}(\Delta x^{-2} + \mathbf{1}_{N_y > 1}\Delta y^{-2})}, \\
\nu_{\mathrm{SGS}} &= \min\!\left(\max(\nu_{\max} - \nu_{\mathrm{bg}},\ 0),\ \begin{cases} (C_S\lambda)^2 |S|\sqrt{1 - 16\,\mathrm{Ri}}, & \mathrm{Ri} < 0, \\ (C_S\lambda)^2 |S|(1 - \mathrm{Ri}/\mathrm{Ri}_c)^4, & 0 \le \mathrm{Ri} < \mathrm{Ri}_c, \\ 0, & \mathrm{Ri} \ge \mathrm{Ri}_c \end{cases}\right), \\
D_{\mathrm{SGS}} &= \min\!\left(\nu_{\max},\ \begin{cases} \dfrac{(C_S\lambda)^2 |S|}{\mathrm{Pr}_N}\sqrt{1 - 40\,\mathrm{Ri}}, & \mathrm{Ri} < 0, \\ \dfrac{(C_S\lambda)^2 |S|}{\mathrm{Pr}_N}(1 - \mathrm{Ri}/\mathrm{Ri}_c)^4(1 - g_c\mathrm{Ri}), & 0 \le \mathrm{Ri} < \mathrm{Ri}_c, \\ 0, & \mathrm{Ri} \ge \mathrm{Ri}_c \end{cases}\right)
\end{aligned} \tag{6.11}
$$

---

---

## 7. Land Surface, Autonomous Two-Leaf $\mathrm{C}_3/\mathrm{C}_4$ EEO Biosphere, Soil Hydrology, Terrestrial C/N, Wildfire, Lakes, Rivers & LULCC

### 7.1 Land-Surface, Biosphere, and Biogeochemical Coupling Overview

AOBA's land system eliminates prescribed PFT and soil-texture maps, solving two-leaf canopy radiative transfer, autonomous $\mathrm{C}_3/\mathrm{C}_4$ Eco-Evolutionary Optimality (EEO) photosynthetic and respiratory acclimation, prognostic optimal LAI, leaf-habit, root-zone storage, and canopy-height traits, three-source energy balance, hysteretic snow cover and SNICAR darkening, five-layer freeze-thaw Richards hydrology and thermal conduction, MAML subgrid terrain microclimate and dynamic wetlands, Stocker-Prentice terrestrial C/N and five-layer permafrost C/N, MAML discrete-patch SPITFIRE wildfire, Priority-Flood Voronoi river routing, dynamic topographic lakes, and anthropogenic land-use and irrigation coupling over each independent CRM subgrid tile.

![Figure 7.1: MAML Subgrid Land Surface, Autonomous EEO Biosphere, Soil Hydrology & Terrestrial C/N](assets/fig_05_land_maml_eeo.svg)

### 7.2 Canopy Radiative Transfer, Discrete-Crown Clumping, Optimal Leaf Angle & Two-Leaf Allocation (`src/aoba/biosphere.py`)

Rather than imposing a fixed spherical leaf-angle distribution, leaf projection $G(\mu_0; \chi_L)$ and inverse diffuse optical depth $\bar{\mu}(\chi_L)$ follow Ross (1975), Goudriaan (1977), and Dai et al. (2004, Eq. A4c; evaluated via a three-term Taylor expansion as $\phi_2 \to 0$ so $\bar{\mu} \to (2\phi_1)^{-1} = 1$) as functions of the leaf orientation index $\chi_L \in [-0.40, +0.50]$ ($0$: spherical, $<0$: erectophile, $>0$: planophile). A non-iterative closed-form optimality target $\chi_L^*$ balances high-LAI light penetration (Monsi & Saeki, 1953; Hikosaka & Hirose, 1997) against aridity, VPD, and high-insolation heat and transpiration avoidance (Ehleringer & Werk, 1986; Falster & Westoby, 2003; Pisek et al., 2013), acclimating daily on a 30-day timescale:

$$
\begin{aligned}
\phi_1 &= 0.5 - 0.633\,\chi_L - 0.330\,\chi_L^2, \qquad \phi_2 = 0.877(1 - 2\phi_1), \qquad G(\mu_0;\chi_L) = \phi_1 + \phi_2\,\mu_0, \\
\bar{\mu}(\chi_L) &= \frac{1}{\phi_2}\left[1 - \frac{\phi_1}{\phi_2}\ln\!\left(1 + \frac{\phi_2}{\phi_1}\right)\right], \\
\chi_{\mathrm{light}} &= 0.25\tanh\!\left(\frac{2.5 - L}{2.0}\right), \qquad S_{\mathrm{dry}} = \operatorname{clamp}\!\left(\frac{1.2 - \mathrm{MI}}{1.2},\ 0,\ 1\right), \\
S_{\mathrm{vpd}} &= \frac{D_{\mathrm{mid}}}{D_{\mathrm{mid}} + 1500\ \mathrm{Pa}}, \qquad S_{\mathrm{sun}} = \operatorname{clamp}\!\left(\frac{\bar{\mu}_{0,\mathrm{mid}} - 0.35}{0.55},\ 0,\ 1\right), \\
\chi_L^* &= \operatorname{clamp}\!\Big(\chi_{\mathrm{light}} - 0.55(0.60 S_{\mathrm{dry}} + 0.40 S_{\mathrm{vpd}})(0.40 + 0.60 S_{\mathrm{sun}}),\ -0.40,\ +0.50\Big)
\end{aligned} \tag{7.1}
$$

where $\mathrm{MI} = P_{\mathrm{ann}}/\mathrm{PET}_{\mathrm{ann}}$ is the annual moisture index and $D_{\mathrm{mid}}, \bar{\mu}_{0,\mathrm{mid}}$ are EMA midday VPD and solar zenith cosine. To eliminate the sparse-canopy over-absorption bias of horizontally uniform infinite turbid-medium canopies (de Pury & Farquhar, 1997) without PFT lookup tables, Poisson-distributed discrete spherical crowns of minimum internal foliage density $L_{c,0} = 1.50\ \mathrm{m^2\ m^{-2}}$ yield a zenith-angle-dependent analytical clumping index $\Omega(\mu, L_c) \in [0.35, 1.0]$ (Li & Strahler, 1992; Nilson, 1999; Ni-Meister et al., 2010; Braghiere et al., 2019):

$$
\begin{aligned}
f_c(\mu) &= 1 - \exp\!\left(-\frac{L_c}{L_{c,0}\max(\mu,\ 0.15)}\right), \qquad k_0(\mu) = \frac{G(\mu;\chi_L)}{\mu}, \\
P_{\mathrm{gap}}(\mu) &= \big(1 - f_c(\mu)\big) + f_c(\mu)\exp\!\left(-\frac{k_0(\mu)\,L_c}{f_c(\mu)}\right), \\
\Omega(\mu, L_c) &= \frac{-\ln P_{\mathrm{gap}}(\mu)}{k_0(\mu)\,L_c}, \qquad \lim_{L_c\to 0}\Omega(\mu, L_c) = \frac{1 - e^{-G(\mu;\chi_L) L_{c,0}}}{G(\mu;\chi_L) L_{c,0}}
\end{aligned} \tag{7.2}
$$

In sparse savannas and shrublands, inter-crown bare gaps and intra-crown self-shading reduce $\Omega < 1$, whereas oblique low-sun angles increase shadow overlap and closed canopies ($L_c \gg L_{c,0}$) converge to $\Omega \to 1$. Using McCree (1972) photon conversions ($4.57$ direct, $4.24\ \mu\mathrm{mol\ J^{-1}}$ diffuse) and leaf scattering coefficients ($\sigma_{\mathrm{vis}} = 0.15$, flux-weighted whole-SW2 $0.7$ to $5.0\ \mu\mathrm{m}$ leaf and stem scattering $\sigma_{\mathrm{nir}} = 0.66$), clumped direct extinction $k_{db}$, scattering-adjusted extinction $k'_b$, diffuse extinction $k'_d$ (using diffuse clumping $\Omega_d = \Omega(\mu_d, L_c)$ at $\mu_d = \operatorname{clamp}(0.55\bar{\mu}, 0.25, 0.90)$), and canopy top reflectances $(\rho_{cb}, \rho_{cd})$ are:

$$
\begin{aligned}
k_{db} &= \Omega(\mu_0, L_c)\,\frac{G(\mu_0;\chi_L)}{\max(\mu_0,\ 0.01)}, \qquad k'_b = k_{db}\sqrt{1 - \sigma_{\mathrm{vis}}}, \qquad k'_d = \frac{0.719\,\Omega_d}{\bar{\mu}(\chi_L)}, \\
\rho_h &= \frac{1 - \sqrt{1 - \sigma_{\mathrm{vis}}}}{1 + \sqrt{1 - \sigma_{\mathrm{vis}}}}, \qquad \rho_{cb} = \frac{2\rho_h k_{db}}{1 + k_{db}}, \qquad \rho_{cd} = 0.036
\end{aligned} \tag{7.3}
$$

Total, sunlit, and shaded absorbed PAR $(I_c, I_{\mathrm{sun}}, I_{\mathrm{sh}})$ and sunlit and shaded leaf area indices $(L_{\mathrm{sun}}, L_{\mathrm{sh}})$ are evaluated analytically:

$$
\begin{aligned}
I_c &= (1 - \rho_{cb}) I_{b0}\big(1 - e^{-k'_b L_c}\big) + (1 - \rho_{cd}) I_{d0}\big(1 - e^{-k'_d L_c}\big), \\
L_{\mathrm{sun}} &= \frac{1 - e^{-k_{db} L_c}}{k_{db}}, \qquad L_{\mathrm{sh}} = L_c - L_{\mathrm{sun}}
\end{aligned} \tag{7.4}
$$

The corresponding sunlit and shaded absorbed PAR fractions $(I_{\mathrm{sun}}, I_{\mathrm{sh}})$ integrate direct, scattered-beam, and diffuse contributions over the sunlit leaf fraction:

$$
\begin{aligned}
I_{\mathrm{sun}} &= I_{b0}(1 - \sigma_{\mathrm{vis}})\big(1 - e^{-k_{db} L_c}\big) + I_{b0}\!\left[\frac{(1-\rho_{cb})k'_b\big(1 - e^{-(k'_b+k_{db})L_c}\big)}{k'_b+k_{db}} - \frac{1-\sigma_{\mathrm{vis}}}{2}\big(1 - e^{-2k_{db} L_c}\big)\right] \\
&\quad + I_{d0}\,\frac{(1-\rho_{cd})k'_d\big(1 - e^{-(k'_d+k_{db})L_c}\big)}{k'_d+k_{db}}, \\
I_{\mathrm{sh}} &= \max(I_c - I_{\mathrm{sun}},\ 0)
\end{aligned} \tag{7.5}
$$

Assuming optimal vertical enzyme allocation proportional to the EMA-smoothed midday absorbed irradiance profile $(\tilde{I}_{b0}, \tilde{I}_{d0}, \tilde{k}'_b, \tilde{\rho}_{cb}, \tilde{I}_c)$ (Field, 1983; Farquhar, 1989; de Pury & Farquhar, 1997), integrating against the instantaneous sunlit probability $f_{\mathrm{sun}}(L) = e^{-k_{db} L}$ partitions every whole-canopy capacity $X_{\mathrm{tot}}\in\{V_{c\max 25}, J_{\max 25}, V_{p\max 25}, R_{25}\}$ in closed form:

$$
\begin{aligned}
X_{\mathrm{sun}} &= \frac{X_{\mathrm{tot}}}{\tilde{I}_c}\left[\frac{(1-\tilde{\rho}_{cb})\tilde{k}'_b\tilde{I}_{b0}}{\tilde{k}'_b + k_{db}}\big(1 - e^{-(\tilde{k}'_b+k_{db})L_c}\big) + \frac{(1-\rho_{cd})k'_d\tilde{I}_{d0}}{k'_d + k_{db}}\big(1 - e^{-(k'_d+k_{db})L_c}\big)\right], \\
X_{\mathrm{sh}} &= \max(X_{\mathrm{tot}} - X_{\mathrm{sun}},\ 10^{-6})
\end{aligned} \tag{7.6}
$$

For broadband VIS ($\omega = \sigma_{\mathrm{vis}} = 0.15$) and NIR ($\omega = \sigma_{\mathrm{nir}} = 0.66$), direct and diffuse canopy albedos $(\alpha_{\mathrm{dir}}, \alpha_{\mathrm{dif}})$ and effective forest-floor transmittance $\tau_{\mathrm{eff}}$ solve the general Ross-Goudriaan ($G(\mu_0;\chi_L), \bar{\mu}(\chi_L)$) Sellers (1985, Eq. 15) and Dai, Dickinson & Wang (2004, App. A) two-stream equations in overflow-free $s_1$-scaled $2\times 2$ Cramer form at clumped optical depths ($L_{\mathrm{dir}} = \Omega(\mu_0, L_c)L_c$, $L_{\mathrm{dif}} = \Omega_d L_c$, $\mu_s = \max(\mu_0, 0.02)$, $k_{\mathrm{opt}} = G(\mu_s;\chi_L)/\mu_s$, $\beta = 0.5$), regularizing $k_{\mathrm{reg}}$ where $|(\bar{\mu} k_{\mathrm{opt}})^2 - (b^2 - c^2)| < 10^{-4}$:

$$
\begin{aligned}
b_{\mathrm{ss}} &= \max(G + \mu_s\phi_2,\ 10^{-4}), \qquad a_{\mathrm{ss}} = \max(\mu_s\phi_1,\ 10^{-5}), \qquad a_s = \frac{\omega G}{2 b_{\mathrm{ss}}}\left[1 - \frac{a_{\mathrm{ss}}}{b_{\mathrm{ss}}}\ln\!\left(1 + \frac{b_{\mathrm{ss}}}{a_{\mathrm{ss}}}\right)\right], \\
\beta_0 &= \operatorname{clamp}\!\left(\frac{(1 + \bar{\mu} k_{\mathrm{opt}})a_s}{\max(\omega\bar{\mu} k_{\mathrm{opt}},\ 10^{-5})},\ 0.05,\ 0.95\right), \qquad b = 1 - \frac{\omega}{2}, \qquad c = \frac{\omega}{2}, \qquad h = \frac{\sqrt{b^2 - c^2}}{\bar{\mu}}, \\
p_{1,2} &= b \pm \bar{\mu} h, \qquad q_{1,2} = 1 - \alpha_{\mathrm{gnd}}\frac{p_{1,2}}{c}, \qquad s_{1,d} = e^{-h L_{\mathrm{dif}}}, \qquad s_1 = e^{-h L_{\mathrm{dir}}}, \qquad s_2 = e^{-k_{\mathrm{opt}} L_{\mathrm{dir}}}, \\
\alpha_{\mathrm{dif}} &= \frac{c\,(q_2 - q_1 s_{1,d}^2)}{p_1 q_2 - p_2 q_1 s_{1,d}^2}, \qquad \tau_{\mathrm{dif}} = \frac{s_{1,d}(p_1 q_2 - p_2 q_1)}{p_1 q_2 - p_2 q_1 s_{1,d}^2}, \qquad \sigma_{\mathrm{2s}} = (\bar{\mu} k_{\mathrm{reg}})^2 - (b^2 - c^2), \\
d_{\mathrm{2s}} &= \omega\bar{\mu} k_{\mathrm{reg}}\beta_0, \qquad f_{\mathrm{2s}} = \omega\bar{\mu} k_{\mathrm{reg}}(1 - \beta_0), \qquad h_1 = -d_{\mathrm{2s}}(b - \bar{\mu} k_{\mathrm{reg}}) - c f_{\mathrm{2s}}, \qquad h_4 = -f_{\mathrm{2s}}(b + \bar{\mu} k_{\mathrm{reg}}) - c d_{\mathrm{2s}}, \\
r_1 &= -\frac{c h_4}{\sigma_{\mathrm{2s}}}, \qquad r_2 = \left[\alpha_{\mathrm{gnd}}\!\left(1 + \frac{h_4}{\sigma_{\mathrm{2s}}}\right) - \frac{h_1}{\sigma_{\mathrm{2s}}}\right]s_2, \qquad h_2 = \frac{r_1 q_2 - p_2 r_2 s_1}{p_1 q_2 - p_2 q_1 s_1^2}, \qquad \tilde{h}_3 = \frac{p_1 r_2 - r_1 q_1 s_1}{p_1 q_2 - p_2 q_1 s_1^2}, \\
\alpha_{\mathrm{dir}} &= \frac{h_1}{\sigma_{\mathrm{2s}}} + h_2 + s_1\tilde{h}_3, \qquad \tau_{\mathrm{dir}} = s_2\!\left(1 + \frac{h_4}{\sigma_{\mathrm{2s}}}\right) + \frac{h_2 p_1 s_1 + \tilde{h}_3 p_2}{c}, \qquad \tau_{\mathrm{eff}} = \frac{1}{2}(\tau_{\mathrm{dir}} + \tau_{\mathrm{dif}})
\end{aligned} \tag{7.6a}
$$

To partition broadband absorbed canopy shortwave $Q_c(\omega)$ (in $\mathrm{W\ m^{-2}}$) between sunlit and shaded leaves in each band ($\omega \in \{\sigma_{\mathrm{vis}}, \sigma_{\mathrm{nir}}\}$), the analytical clumped two-stream sunlit fraction $f_{\mathrm{sun,SW}}(\omega)$ uses $k'_{b,\omega} = k_{db}\sqrt{1 - \omega}$, $k'_{d,\omega} = \Omega_d(0.719/\bar{\mu})\sqrt{(1 - \omega)/(1 - \sigma_{\mathrm{vis}})}$, $\rho_{h,\omega} = (1 - \sqrt{1 - \omega})/(1 + \sqrt{1 - \omega})$, $\rho_{cb,\omega} = 2\rho_{h,\omega} k_{db}/(1 + k_{db})$, and $\rho_{cd,\omega} = 2\rho_{h,\omega}(0.78/1.78)$:

$$
\begin{aligned}
Q_c(\omega) &= (1 - \rho_{cb,\omega})I_{b,\mathrm{sw}}\big(1 - e^{-k'_{b,\omega} L_c}\big) + (1 - \rho_{cd,\omega})I_{d,\mathrm{sw}}\big(1 - e^{-k'_{d,\omega} L_c}\big), \\
Q_{\mathrm{sun}}(\omega) &= I_{b,\mathrm{sw}}(1 - \omega)\big(1 - e^{-k_{db} L_c}\big) + I_{b,\mathrm{sw}}\max\!\left[\frac{(1 - \rho_{cb,\omega})k'_{b,\omega}\big(1 - e^{-(k'_{b,\omega} + k_{db})L_c}\big)}{k'_{b,\omega} + k_{db}} - \frac{1 - \omega}{2}\big(1 - e^{-2k_{db} L_c}\big),\ 0\right] \\
&\quad + I_{d,\mathrm{sw}}\frac{(1 - \rho_{cd,\omega})k'_{d,\omega}\big(1 - e^{-(k'_{d,\omega} + k_{db})L_c}\big)}{k'_{d,\omega} + k_{db}}, \qquad f_{\mathrm{sun,SW}}(\omega) = \operatorname{clamp}\!\left(\frac{Q_{\mathrm{sun}}(\omega)}{Q_c(\omega)},\ 0,\ 1\right)
\end{aligned} \tag{7.6b}
$$

### 7.3 Daily EEO Acclimation ($\mathrm{C}_3$ and $\mathrm{C}_4$ P-Model) and Leaf Respiration (`src/aoba/biosphere.py`)

Midday incident visible radiation, zenith cosine, leaf temperature $T_g$, VPD $D$, and nighttime temperature $T_{\mathrm{night}}$ are smoothed with a 15-day EMA ($\alpha_{\mathrm{EMA}} = 0.067$; Mengoli et al., 2022), alongside a thermal-home adaptation temperature $T_{\mathrm{home}}$ that updates with a 1.5-year e-folding timescale ($\alpha_{\mathrm{home}} = (1.5 \times 365.2425)^{-1}$) on warm growing days ($T_{\mathrm{day}} = \frac{1}{2}(T_{\mathrm{mid}} + T_{\mathrm{night}}) > 273.15\ \mathrm{K}$). Relative water viscosity $\eta^*(T)$ (Vogel equation; Prentice et al., 2014), canopy-scale PSII quantum yield $\phi_{\mathrm{PSII}}(T)$ (Stocker et al., 2020; Bernacchi et al., 2003; Smith et al., 2019), and MMRT dark-respiration scaling $f_r(T)$ (Heskel et al., 2016; Ren et al., 2024, 2025) are defined as ($T_C = T - 273.15$):

$$
\begin{aligned}
\eta^*(T) &= \frac{\exp\!\left(-3.719 + \dfrac{580}{T - 138}\right)}{\exp\!\left(-3.719 + \dfrac{580}{298.15 - 138}\right)}, \\
\phi_{\mathrm{PSII}}(T) &= 0.222\,\frac{\max(0.352 + 0.022 T_C - 3.4\times 10^{-4} T_C^2,\ 0.02)}{0.656}, \\
f_r(T) &= \exp\!\big(0.1012\,T_C - 0.0005\,T_C^2 - 2.2175\big)
\end{aligned} \tag{7.7}
$$

Peaked Arrhenius enzyme kinetics (Kumarathunge et al., 2019; Schneider, Gessler & Stocker, 2025; deactivation energy $H_d = 200\ \mathrm{kJ\ mol^{-1}}$, reference $T_0 = 298.15\ \mathrm{K}$) incorporate acclimated activation energy $H_a$ and entropy $\Delta S$:

$$
\begin{aligned}
f_{\mathrm{enz}}(T; T_g, T_{\mathrm{home}}) &= \exp\!\left[\frac{H_a(T - T_0)}{R^* T_0 T}\right]\frac{1 + \exp\!\left(\dfrac{T_0\Delta S - H_d}{R^* T_0}\right)}{1 + \exp\!\left(\dfrac{T\Delta S - H_d}{R^* T}\right)}, \\
H_{a,V}(T_g) &= 42600 + 1140\,T_{g,C}, \qquad \Delta S_V(T_g) = 645.13 - 0.38\,T_{g,C}, \\
H_{a,J} &= 40710, \qquad \Delta S_J(T_g, T_{\mathrm{home}}) = 658.77 - 0.84\,T_{\mathrm{home},C} - 0.52(T_{g,C} - T_{\mathrm{home},C}), \\
H_{a,P} &= 55000, \qquad \Delta S_P(T_g) = \Delta S_V(T_g)
\end{aligned} \tag{7.8}
$$

**$\mathrm{C}_3$ P-Model (Smith et al., 2019, Eqs. 1–20)**: Solving the non-rectangular hyperbola $\theta J^2 - (\phi_{\mathrm{PSII}} I_{\mathrm{abs}} + J_{\max})J + \phi_{\mathrm{PSII}} I_{\mathrm{abs}} J_{\max} = 0$ ($\theta = 0.85$, marginal electron-transport cost $c = 0.05336251$, water-to-carboxylation cost ratio $\beta_{\mathrm{C3}} = 146.0$) under the least-cost hypothesis yields stomatal sensitivity $\xi_{\mathrm{C3}}$, optimal $\chi_{\mathrm{C3}}$, electron-transport factor $m_{\mathrm{C3}}$, and closed-form optimality coefficients $(\omega, \omega^*)$:

$$
\begin{aligned}
\xi_{\mathrm{C3}} &= \sqrt{\frac{\beta_{\mathrm{C3}}(K_{m,\mathrm{C3}} + \Gamma^*_{\mathrm{C3}})}{1.6\,\eta^*}}, \\
\chi_{\mathrm{C3}} &= \operatorname{clamp}\!\left(\frac{\Gamma^*_{\mathrm{C3}}}{c_a} + \left(1 - \frac{\Gamma^*_{\mathrm{C3}}}{c_a}\right)\frac{\xi_{\mathrm{C3}}}{\xi_{\mathrm{C3}} + \sqrt{D}},\ 0.05,\ 0.95\right), \\
m_{\mathrm{C3}} &= \frac{c_{i,\mathrm{C3}} - \Gamma^*_{\mathrm{C3}}}{c_{i,\mathrm{C3}} + 2\Gamma^*_{\mathrm{C3}}}, \qquad c_{i,\mathrm{C3}} = \chi_{\mathrm{C3}} c_a
\end{aligned} \tag{7.9}
$$

From $m_{\mathrm{C3}}$, the non-rectangular hyperbola optimality factors $(\omega, \omega^*)$ follow in closed form:

$$
\begin{aligned}
\omega &= -(1 - 2\theta) + \operatorname{sgn}\!\left(1 - 2\theta\frac{4c}{m}\right)\sqrt{(1 - \theta)\left[\frac{1}{\dfrac{4c}{m}\left(1 - \theta\dfrac{4c}{m}\right)} - 4\theta\right]}, \\
\omega^* &= 1 + \omega - \sqrt{(1 + \omega)^2 - 4\theta\omega}
\end{aligned} \tag{7.10}
$$

Under the coordination hypothesis ($A_c = A_j$), optimal acclimated capacities $(J_{\max,\mathrm{opt}}^{\mathrm{C3}}, V_{c\max,\mathrm{opt}}^{\mathrm{C3}})$ and $25^\circ\mathrm{C}$ dark-respiration capacity $R_{25}$ ($b_{\mathrm{resp}} = 0.0115$; Wang et al., 2020, Eq. 3; Ren et al., 2025, Eq. 13), referenced to growth temperature $T_g$, are (zero when $m \le 4c$):

$$
\begin{aligned}
J_{\max,\mathrm{opt}}^{\mathrm{C3}} &= \phi_{\mathrm{PSII}} I_{\mathrm{abs}}\,\omega_{\mathrm{C3}}, \\
A_{j,\mathrm{opt}}^{\mathrm{C3}} &= \frac{\phi_{\mathrm{PSII}} I_{\mathrm{abs}}\,m_{\mathrm{C3}}\,\omega^*_{\mathrm{C3}}}{8\theta}, \\
V_{c\max,\mathrm{opt}}^{\mathrm{C3}} &= A_{j,\mathrm{opt}}^{\mathrm{C3}}\,\frac{c_{i,\mathrm{C3}} + K_{m,\mathrm{C3}}}{c_{i,\mathrm{C3}} - \Gamma^*_{\mathrm{C3}}}, \\
R_{25} &= \frac{b_{\mathrm{resp}}\,V_{c\max,\mathrm{opt}}}{f_r(T_g)}
\end{aligned} \tag{7.11}
$$

Optimal daily capacities are projected to $25^\circ\mathrm{C}$ reference pools via peaked Arrhenius and MMRT temperature factors, capped proportionally to exposed foliage $L_{\mathrm{sc}} = \max(L_{\mathrm{exp}}, 1)$, scaled by CN-model photosynthetic nitrogen availability $s_{N,\mathrm{photo}}$ (Section 7.8), and relaxed daily on the 15-day EMA timescale alongside the warm-day update of $T_{\mathrm{home}}$:

$$
\begin{aligned}
T_{\mathrm{home}}^{n+1} &= T_{\mathrm{home}}^n + \alpha_{\mathrm{home}}\mathbb{I}_{T_{\mathrm{day}} > 273.15}(T_{\mathrm{day}} - T_{\mathrm{home}}^n), \qquad s_{N,\mathrm{photo}} = 0.48 + 0.52\operatorname{clamp}(\phi_N,\ 0.15,\ 1.0), \\
V_{c\max 25,\mathrm{tgt}}^k &= s_{N,\mathrm{photo}}\,\min\!\left(\frac{V_{c\max,\mathrm{opt}}^k}{\max(f_V(T_g), 0.05)},\ 300\,L_{\mathrm{sc}}\right), \qquad J_{\max 25,\mathrm{tgt}}^k = s_{N,\mathrm{photo}}\,\min\!\left(\frac{J_{\max,\mathrm{opt}}^k}{\max(f_J(T_g), 0.05)},\ 700\,L_{\mathrm{sc}}\right), \\
V_{p\max 25,\mathrm{tgt}}^{\mathrm{C4}} &= s_{N,\mathrm{photo}}\,\min\!\left(\frac{V_{p\max,\mathrm{opt}}^{\mathrm{C4}}}{\max(f_P(T_g), 0.05)},\ 400\,L_{\mathrm{sc}}\right), \qquad R_{25,\mathrm{tgt}}^k = s_{N,\mathrm{photo}}\,\min\!\left(\frac{b_{\mathrm{resp}}V_{c\max,\mathrm{opt}}^k}{\max(f_r(T_g), 0.05)},\ 10\,L_{\mathrm{sc}}\right)
\end{aligned} \tag{7.11b}
$$

**$\mathrm{C}_4$ P-Model (Scott & Smith, 2022, JAMES, Eqs. 1–26; von Caemmerer, 2000)**: Represents mesophyll PEPC carboxylation ($K_{p25} = 60.5\ \mu\mathrm{mol\ mol^{-1}}$, $\Delta H_{a,K_p} = 27.2\ \mathrm{kJ\ mol^{-1}}$, $\beta_{\mathrm{C4}} = 166.0$) pumping $\mathrm{CO}_2$ into bundle-sheath cells (leakiness $\phi_L = 0.20$, bundle-sheath conductance $g_{bs} = 0.003\ \mathrm{mol\ m^{-2}\ s^{-1}}$, $\Gamma^*_{25,\mathrm{C4}} = 2.60\ \mathrm{Pa}$, $K_{c25,\mathrm{C4}} = 121.0\ \mathrm{Pa}$, $K_{o25,\mathrm{C4}} = 29200\ \mathrm{Pa}$). Optimal mesophyll ratio $\chi_{m,\mathrm{C4}}$ and $c_m = \chi_{m,\mathrm{C4}} c_a$ are:

$$
\begin{aligned}
\xi_{\mathrm{C4}} &= \sqrt{\frac{\beta_{\mathrm{C4}} K_p}{1.6\,\eta^*}}, \\
\chi_{m,\mathrm{C4}} &= \operatorname{clamp}\!\left(\frac{\xi_{\mathrm{C4}}}{\xi_{\mathrm{C4}} + \sqrt{D}},\ 0.05,\ 0.92\right)
\end{aligned} \tag{7.12}
$$

Incorporating the $5\ \mathrm{mol\ e^- / mol\ CO_2}$ RuBP/PEP stoichiometry ($4/5 = 0.80$), bundle-sheath leakage ATP overhead $(1 - \phi_L)$ (effective ratio $0.64$), and chilling sensitivity gate $g_{\mathrm{chill}}(T_g)$, two fixed-point iterations initialized at $c_{bs}^{(0)} = c_m + 250\ \mathrm{Pa}$ couple bundle-sheath $\mathrm{CO}_2$ partial pressure $c_{bs}$ and light-limited assimilation $A_{l,\mathrm{opt}}^{\mathrm{C4}}$:

$$
\begin{aligned}
g_{\mathrm{chill}}(T_g) &= \frac{1}{1 + \exp\!\big(-0.35(T_{g,C} - 12.0)\big)}, \\
m_{\mathrm{C4}} &= 0.80(1 - \phi_L)\,g_{\mathrm{chill}}(T_g)\,\frac{c_{bs} - \Gamma^*_{\mathrm{C4}}}{c_{bs} + 2\Gamma^*_{\mathrm{C4}}}, \\
A_{l,\mathrm{opt}}^{\mathrm{C4}} &= \frac{\phi_{\mathrm{PSII}} I_{\mathrm{abs}}\,m_{\mathrm{C4}}\,\omega^*_{\mathrm{C4}}}{8\theta}
\end{aligned} \tag{7.13}
$$

Within each fixed-point iteration, bundle-sheath $\mathrm{CO}_2$ leakage $L_{\mathrm{leak}}$ updates $c_{bs}$ over the exposed canopy conductance:

$$
\begin{aligned}
L_{\mathrm{leak}} &= \frac{\phi_L}{1 - \phi_L}\,A_{l,\mathrm{opt}}^{\mathrm{C4}}, \\
c_{bs} &= c_m + \frac{L_{\mathrm{leak}}\times 10^{-6}}{g_{bs}\,\max(L_{\mathrm{exp}}, 0.02)}\,p_{\mathrm{sfc}}
\end{aligned} \tag{7.14}
$$

The resulting three-enzyme coordinated capacities ($J_{\max}$, $V_{p\max}$, $V_{c\max}$) acclimate into $25^\circ\mathrm{C}$ pools via Eq. (7.11b) on the same 15-day EMA timescale:

$$
\begin{aligned}
J_{\max,\mathrm{opt}}^{\mathrm{C4}} &= \phi_{\mathrm{PSII}} I_{\mathrm{abs}}\,\omega_{\mathrm{C4}}, \\
V_{p\max,\mathrm{opt}}^{\mathrm{C4}} &= \big(A_{l,\mathrm{opt}}^{\mathrm{C4}} + L_{\mathrm{leak}}\big)\frac{K_p + c_m}{c_m}, \\
V_{c\max,\mathrm{opt}}^{\mathrm{C4}} &= A_{l,\mathrm{opt}}^{\mathrm{C4}}\,\frac{c_{bs} + K_{m,\mathrm{C4}}}{c_{bs} - \Gamma^*_{\mathrm{C4}}}
\end{aligned} \tag{7.15}
$$

Autonomous $\mathrm{C}_4$ dominance $F_4$ (Scott & Smith, 2022, Eq. 26; Luo et al., 2024; Lavergne et al., 2026) relaxes toward $F_{4,\mathrm{tgt}}$ using midday net assimilation $A_{n,k}^{\mathrm{mid}}$ (including daytime Kok inhibition), the growing-season chilling factor $f_{\mathrm{chill,C4}}$, woody-overstory Beer-Lambert shading $\exp(-k L\, f_{\mathrm{woody}})$, a $0.01$ relative advantage threshold, and productivity and foliage-establishment gates. To retain established $\mathrm{C}_3/\mathrm{C}_4$ composition during cold winters or dry-season dormancy, the ecological turnover rate $\alpha_{F_4}$ scales with active-season assimilation and exposed foliage (approximately 43-day active turnover slowing by a factor of 50 during dormancy):

$$
\begin{aligned}
A_{n,k}^{\mathrm{mid}} &= A_{\mathrm{opt},k} - (1 - 0.30)b_{\mathrm{resp}}V_{c\max,\mathrm{opt}}^k, \qquad \Delta A_{\mathrm{rel}} = \frac{A_{n,\mathrm{C4}}^{\mathrm{mid}} - A_{n,\mathrm{C3}}^{\mathrm{mid}}}{|A_{n,\mathrm{C3}}^{\mathrm{mid}}| + 1.0}, \\
f_{\mathrm{sav,gap}} &= \sigma\big(4.0(\mathrm{AI} - 1.05)\big), \qquad f_{\mathrm{crown}} = (1 - f_{\mathrm{sav,gap}})(0.78 + 0.22\,f_{\mathrm{evg}}) + f_{\mathrm{sav,gap}}(0.30 + 0.70\,f_{\mathrm{evg}}), \\
f_{\mathrm{woody}} &= \sigma\!\left(\frac{h_c - 5.5}{2.5}\right) f_{\mathrm{crown}}, \qquad f_{\mathrm{chill,C4}} = \sigma\!\big(0.35(T_g - 285.15)\big), \\
F_{4,\mathrm{tgt}} &= \exp(-k L\,f_{\mathrm{woody}})\,f_{\mathrm{chill,C4}}\,\sigma\!\big(8(\Delta A_{\mathrm{rel}} - 0.01)\big)\,\sigma\!\left(\frac{\max(A_{n,\mathrm{C3}}^{\mathrm{mid}}, A_{n,\mathrm{C4}}^{\mathrm{mid}}) - 0.35}{0.20}\right)\big(1 - e^{-L/0.08}\big), \\
f_{\mathrm{act,C4}} &= \sigma\!\left(\frac{\max(A_{n,\mathrm{C3}}^{\mathrm{mid}}, A_{n,\mathrm{C4}}^{\mathrm{mid}}) - 1.0}{0.5}\right)\big(1 - e^{-L_{\mathrm{exp}}/0.25}\big), \qquad \alpha_{F_4} = 0.35\,\alpha_{\mathrm{EMA}}\,(0.02 + 0.98\,f_{\mathrm{act,C4}})
\end{aligned} \tag{7.16}
$$

### 7.4 Sub-Daily Two-Leaf Gas Exchange, Liebig $\mathrm{C}_3/\mathrm{C}_4$ Co-Limitation & Weighted Mixing, Leaf Boundary Layer & Soil Water Stress $\beta_{\mathrm{opt}}$

At sub-daily time steps, acclimated stomatal sensitivity $\xi(T_g)$ and quantum yield $\phi_{\mathrm{PSII}}(T_g)$ remain constant over the diurnal cycle (Schneider et al., 2025). On each leaf class $f\in\{\mathrm{sun}, \mathrm{sh}\}$, active capacities $(V_c, J_{\max}, V_p)$ scale with soil water stress $\beta_{\mathrm{opt}}$ and peaked Arrhenius temperature responses, and electron transport rates $(J_{\mathrm{C3}}, J_{\mathrm{C4}})$ solve the non-rectangular hyperbola ($\theta = 0.85$).

Because two-leaf sunlit/shaded partitioning and MAML subgrid heterogeneity produce canopy-scale transitions between light- and carboxylation-limited regimes, AOBA avoids the coordination-point attenuation introduced by single-leaf empirical hyperbolic smoothing (approximately $-12\%$ for $\mathrm{C}_3$ and $-29\%$ to $-41\%$ for two-stage $\mathrm{C}_4$) and applies exact Liebig minimum co-limitation (Farquhar et al., 1980; von Caemmerer, 2000) to both $\mathrm{C}_3$ and $\mathrm{C}_4$ assimilation:

$$
\begin{aligned}
A_{c,\mathrm{C3}} &= V_{c,\mathrm{C3}}\,\max\!\left(\frac{c_{i,\mathrm{C3}} - \Gamma^*_{\mathrm{C3}}}{c_{i,\mathrm{C3}} + K_{m,\mathrm{C3}}},\ 0\right), \qquad A_{j,\mathrm{C3}} = \frac{J_{\mathrm{C3}}}{4}\,\max\!\left(\frac{c_{i,\mathrm{C3}} - \Gamma^*_{\mathrm{C3}}}{c_{i,\mathrm{C3}} + 2\Gamma^*_{\mathrm{C3}}},\ 0\right), \\
A_{\mathrm{C3}} &= \min\!\big(A_{c,\mathrm{C3}},\ A_{j,\mathrm{C3}}\big)
\end{aligned} \tag{7.17}
$$

For $\mathrm{C}_4$ photosynthesis, instantaneous Rubisco-limited, electron-transport-limited, and PEPC-limited assimilation rates evaluate at concentrated bundle-sheath pressure $c_{bs,4} = 10\,c_{m,\mathrm{C4}}$ and $\Gamma^*_{4,\mathrm{inst}} = 0.1\,\Gamma^*_{\mathrm{C3}}(T_l)$:

$$
\begin{aligned}
c_{bs,4} &= 10\,c_{m,\mathrm{C4}}, \qquad \Gamma^*_{4,\mathrm{inst}} = 0.1\,\Gamma^*_{\mathrm{C3}}(T_l), \qquad A_{c,\mathrm{C4}} = V_{c,\mathrm{C4}}\,\max\!\left(\frac{c_{bs,4} - \Gamma^*_{4,\mathrm{inst}}}{\max(c_{bs,4} + K_{m,\mathrm{C3}}(T_l),\ 1.0)},\ 0\right), \\
A_{l,\mathrm{C4}} &= 0.20(1 - \phi_L)\,J_{\mathrm{C4}}\,g_{\mathrm{chill}}(T_l), \qquad A_{p,\mathrm{C4}} = (1 - \phi_L)\,V_{p,\mathrm{C4}}\,\frac{c_{m,\mathrm{C4}}}{\max(c_{m,\mathrm{C4}} + K_p,\ 0.5)}, \\
A_{\mathrm{C4}} &= \min\!\big(A_{c,\mathrm{C4}},\ A_{l,\mathrm{C4}},\ A_{p,\mathrm{C4}}\big)
\end{aligned} \tag{7.18}
$$

where $T_l$ is sunlit or shaded leaf temperature. Equations (7.17)–(7.18) recover a $1.000$ ratio between midday instantaneous assimilation and the acclimation coordination targets of Eqs. (7.11) and (7.13). Leaf dark respiration incorporates daytime Kok light inhibition $f_{\mathrm{Kok}}(I_{\mathrm{PAR}})$ (up to $30\%$ suppression in daylight, half-saturation $20\ \mu\mathrm{mol\ m^{-2}\ s^{-1}}$; Heskel et al., 2013; Tcherkez et al., 2017; Mercado et al., 2018) and soil-moisture down-regulation $f_{\mathrm{ws}}(\beta_{\mathrm{opt}}) = 0.35 + 0.65\,\beta_{\mathrm{opt}}$. Pathway-specific molar stomatal conductances, low-LAI-scaled minimum cuticular conductance $g_0$, and $F_4$-weighted mixing of gross assimilation $A_{\mathrm{mix}}$, leaf dark respiration $R_{d,\mathrm{mix}}$, and stomatal conductance $g_{sw,\mathrm{mol}}$ are:

$$
\begin{aligned}
f_{\mathrm{Kok}}(I_{\mathrm{PAR}}) &= 1 - 0.30\,\operatorname{clamp}\!\left(\frac{I_{\mathrm{PAR}}}{I_{\mathrm{PAR}} + 20},\ 0,\ 1\right), \qquad f_{\mathrm{ws}}(\beta_{\mathrm{opt}}) = 0.35 + 0.65\,\beta_{\mathrm{opt}}, \\
R_{d,k} &= R_{25,k}\,f_r(T_l)\,f_{\mathrm{Kok}}(I_{\mathrm{PAR}})\,f_{\mathrm{ws}}(\beta_{\mathrm{opt}}) \quad (k\in\{\mathrm{C3},\mathrm{C4}\}), \\
g_{sw,3} &= \frac{1.6\,\max(A_{\mathrm{C3}} - R_{d,\mathrm{C3}},\ 0)\times 10^{-6}}{\max\!\big((c_s/p_{\mathrm{sfc}})(1 - \chi_{\mathrm{C3}}),\ 10^{-6}\big)}, \\
g_{sw,4} &= \frac{1.6\,\max(A_{\mathrm{C4}} - R_{d,\mathrm{C4}},\ 0)\times 10^{-6}}{\max\!\big((c_s/p_{\mathrm{sfc}})(1 - \chi_{m,\mathrm{C4}}),\ 10^{-6}\big)}, \\
g_0 &= 0.002\,\beta_{\mathrm{opt}}\operatorname{clamp}(L_{\mathrm{exp}}, 0, 1)\,\mathbb{I}_{L_{\mathrm{sun}} + L_{\mathrm{sh}} > 0.01}, \\
A_{\mathrm{mix}} &= (1 - F_4) A_{\mathrm{C3}} + F_4 A_{\mathrm{C4}}, \qquad R_{d,\mathrm{mix}} = (1 - F_4) R_{d,\mathrm{C3}} + F_4 R_{d,\mathrm{C4}}, \\
g_{sw,\mathrm{mol}} &= (1 - F_4) g_{sw,3} + F_4 g_{sw,4} + g_0
\end{aligned} \tag{7.19}
$$

Two fixed-point passes couple the leaf-surface microclimate $(c_s, D_s)$ to finite leaf boundary-layer conductance $g_{bw}$ ($g_{bc} = g_{bw}/1.37$; Dai et al., 2004, Eqs. 11, 45; Bonan et al., 2018) and convert molar conductance to kinematic units $g_{sw,\mathrm{ms}}$:

$$
\begin{aligned}
c_s &= \operatorname{clamp}\!\left(c_a - \frac{\max(A_{\mathrm{mix}} - R_{d,\mathrm{mix}},\ 0)\times 10^{-6}}{g_{bc}}\,p_{\mathrm{sfc}},\ 0.35\,c_a,\ c_a\right), \\
D_s &= \max\!\left(\frac{g_{bw}}{g_{bw} + g_{sw,\mathrm{mol}}}\,D_{\mathrm{af}},\ 20.0\right), \\
g_{sw,\mathrm{ms}} &= g_{sw,\mathrm{mol}}\,\frac{R^* T_l}{p_{\mathrm{sfc}}}
\end{aligned} \tag{7.20}
$$

Stomatal soil-water stress $\beta_{\mathrm{opt}}\in[0,1]$ follows time-integrated optimal stomatal theory (Holtzman et al., 2024, Eqs. 2, 7; Lu, Duursma & Medlyn, 2016) from climatological maximum growing-season dry-spell duration $D_{\max}$, 15-day mean potential ET $E_{\mathrm{pot}}$, root-zone capacity $S_R$, and available root-zone water $W_{\mathrm{avail}}$ ($w_c = 0.05 S_R$):

$$
\begin{aligned}
\tau &= 0.85\,D_{\max} + 6.59\ [\mathrm{days}], \\
\beta_{\mathrm{opt}} &= \operatorname{clamp}\!\left(\sqrt{\frac{\max(W_{\mathrm{avail}} - w_c,\ 0)}{\operatorname{clamp}(\tau E_{\mathrm{pot}},\ 0.10 S_R,\ 0.85 S_R)}},\ 0,\ 1\right)
\end{aligned} \tag{7.21}
$$

### 7.5 Prognostic EEO LAI (Lambert-$W_0$ Derivation), Evergreen–Deciduous Habit, $S_R$ & Canopy Height $h_c$

Daily `update_daily_lai_root_height` evaluates $\mathrm{C}_3$ and $\mathrm{C}_4$ daily light-use efficiencies ($\mathrm{LUE}_{\mathrm{C3}}, \mathrm{LUE}_{\mathrm{C4}}$), full-canopy ($\mathrm{fAPAR} = 1$) potential daily GPP $A_{0,\mathrm{day}}$ (with Körner, 2012 $5^\circ\mathrm{C}$ cambial growth gate), and moisture-gated $A_{0,\mathrm{fav}}$:

$$
\begin{aligned}
\mathrm{LUE}_{\mathrm{C3}} &= \phi_{\mathrm{PSII}}(T)\,m_{\mathrm{C3}}\,\frac{\omega^*_{\mathrm{C3}}}{8\theta}, \qquad m_{\mathrm{C4,day}} = 0.92\,\frac{c_{i4}}{c_{i4} + K_p}, \\
\mathrm{LUE}_{\mathrm{C4}} &= 0.68\,\phi_{\mathrm{PSII}}(T)\,m_{\mathrm{C4,day}}\,\frac{\omega^*_{\mathrm{C4}}}{8\theta}\,\sigma\!\big(0.35(T_C - 13)\big), \qquad \mathrm{LUE}_{\mathrm{eff}} = (1 - f_{\mathrm{C4}})\mathrm{LUE}_{\mathrm{C3}} + f_{\mathrm{C4}}\max(\mathrm{LUE}_{\mathrm{C4}}, \mathrm{LUE}_{\mathrm{C3}}), \\
A_{0,\mathrm{day}} &= \mathrm{LUE}_{\mathrm{eff}}\,\mathrm{PPFD}_{\mathrm{day}}\,\frac{1}{1 + \exp\!\big(-0.5(T_C - 5.0)\big)}, \qquad A_{0,\mathrm{fav}} = A_{0,\mathrm{day}}\,\beta_{\mathrm{opt}}\,\sigma\!\big(14(\beta_{\mathrm{opt}} - 0.25)\big)
\end{aligned} \tag{7.22}
$$

A PET-referenced dry-spell tracker ($P_{\mathrm{dry,th}}$) prevents minor drizzle from falsely resetting tropical dry spells, while asymmetric annual hydroclimatic EMAs ($\alpha_{\mathrm{yr}} = 1/365.2425$, $\alpha_{\mathrm{hydro}} = 1.50\,\alpha_{\mathrm{yr}}$ during wetting vs. $\alpha_{\mathrm{yr}}$ drying, $\alpha_{\mathrm{PET}} = 1.25\,\alpha_{\mathrm{yr}}$), a peak-season envelope $A_{0,\mathrm{day,max}}$ (symmetric 1-yr EEO memory $\alpha_{\mathrm{yr}}$), and warm-drought occupancy $f_{\mathrm{dr,yr}}$ ($T > 278.15\ \mathrm{K}$ and $\beta_{\mathrm{opt}} < 0.42$) characterize seasonal water availability:

$$
\begin{aligned}
P_{\mathrm{dry,th}} &= \operatorname{clamp}(0.35\,\mathrm{PET}_{\mathrm{day}},\ 0.5,\ 2.5)\ [\mathrm{mm}], \qquad w_{\mathrm{erode}} = \frac{P_{\mathrm{day}}}{\max(0.50\,\mathrm{PET}_{\mathrm{day}},\ 2.5)}, \\
D_{\mathrm{spell}}^{n+1} &= \begin{cases} D_{\mathrm{spell}}^n + 1, & P_{\mathrm{day}} < P_{\mathrm{dry,th}}\ \text{and}\ T > 273.15\ \mathrm{K}, \\ \max(D_{\mathrm{spell}}^n - w_{\mathrm{erode}},\ 0), & \text{otherwise}, \end{cases} \\
D_{\max,\mathrm{ann}}^{n+1} &= \max\!\big((1 - \alpha_{\mathrm{yr}})D_{\max,\mathrm{ann}}^n,\ D_{\mathrm{spell}}^{n+1}\big), \qquad D_{\max}^{n+1} = (1 - \alpha_{\mathrm{yr}})D_{\max}^n + \alpha_{\mathrm{yr}}\operatorname{clamp}(D_{\max,\mathrm{ann}}^{n+1},\ 1,\ 200), \\
P_{\mathrm{yr}}^{n+1} &= (1 - \alpha_{\mathrm{hydro}})P_{\mathrm{yr}}^n + \alpha_{\mathrm{hydro}}(365.2425\,P_{\mathrm{day}}), \qquad \mathrm{PET}_{\mathrm{yr}}^{n+1} = (1 - \alpha_{\mathrm{PET}})\mathrm{PET}_{\mathrm{yr}}^n + \alpha_{\mathrm{PET}}(365.2425\,\mathrm{PET}_{\mathrm{day}}), \\
A_{0,\mathrm{day,max}}^{n+1} &= (1 - \alpha_{\mathrm{env}})A_{0,\mathrm{day,max}}^n + \alpha_{\mathrm{env}} A_{0,\mathrm{fav}}, \qquad f_{\mathrm{dr,yr}}^{n+1} = (1 - \alpha_{\mathrm{yr}})f_{\mathrm{dr,yr}}^n + \alpha_{\mathrm{yr}}\mathbb{I}_{T > 278.15}\,\mathbb{I}_{\beta_{\mathrm{opt}} < 0.42}
\end{aligned} \tag{7.22b}
$$

**1. Annual Ceiling $\mathrm{fAPAR}_{\max}$ and $L_{\max}$ (Cai et al., 2025, Eqs. 1–2, 12; Zhou et al., 2025, Eq. 6)**: From aridity index $\mathrm{AI} = \mathrm{PET}_{\mathrm{yr}}/P_{\mathrm{yr}}$, effective seasonal drought duration $d_{\mathrm{eff}} = \max(D_{\max}, \operatorname{clamp}(D_{\mathrm{cum}}/E_{\mathrm{pot}}, 0, 200))$, growing-season-weighted VPD $D_{\mathrm{grow}} = D_{\mathrm{ann}}(0.65 + 0.35 f_{\mathrm{gsl}})$ (with $D_{\mathrm{ann}}$ updating at $\alpha_{\mathrm{EMA}}$ when $T > 278.15\ \mathrm{K}$ and either $\beta_{\mathrm{opt}} > 0.22$ or $P_{\mathrm{day}} > 1.0\ \mathrm{mm}$, and at $0.25\,\alpha_{\mathrm{yr}}$ during dormancy), and usable precipitation fraction $f_0(\mathrm{AI}, d_{\mathrm{eff}})$, water-limited $\mathrm{fAPAR}_w$ and a preliminary energy-limited $\mathrm{fAPAR}_{c0}$ (used to diagnose baseline leaf assimilation $a_{\mathrm{leaf}}$) are given by:

$$
\begin{aligned}
\mathrm{AI} &= \frac{\mathrm{PET}_{\mathrm{yr}}}{\max(P_{\mathrm{yr}},\ 1.0)}, \qquad f_{\mathrm{hyper}} = \sigma\!\left(\frac{P_{\mathrm{yr}} - 62.0}{20.0}\right), \qquad f_{\mathrm{seas}} = 1 - 0.16\,\sigma\!\big(3.5(\mathrm{AI} - 1.15)\big)\,\sigma\!\left(\frac{d_{\mathrm{eff}} - 60.0}{20.0}\right), \\
f_0(\mathrm{AI}, d_{\mathrm{eff}}) &= \frac{0.80\,f_{\mathrm{hyper}}\,f_{\mathrm{seas}}}{1 + 0.11\,\max(\mathrm{AI} - 1.10,\ 0)^{1.05}}, \qquad f_{\mathrm{wh}} = \sigma\big(4.0(1.05 - \mathrm{AI})\big)\,\sigma\!\left(\frac{T_{\mathrm{hom}} - 295.15}{2.5}\right), \\
D_{\mathrm{leaf,eff}} &= \frac{D_{\mathrm{grow}}}{1 + 0.45\,f_{\mathrm{wh}}\,\max(D_{\mathrm{grow}} - 900.0,\ 0)/1000.0}, \\
A_{0,\mathrm{can,yr}} &= \max\!\big[f_{\mathrm{evg}} A_{0,\mathrm{yr}} + (1 - f_{\mathrm{evg}}) A_{0,\mathrm{fav,yr}},\ \operatorname{clamp}(0.75 f_{\mathrm{gsl}},\ 0.05,\ 0.22)\,A_{0,\mathrm{yr}}\big], \\
\mathrm{fAPAR}_w &= \frac{f_0(\mathrm{AI}, d_{\mathrm{eff}})\,P_{\mathrm{mol,yr}}\,c_a(1 - \chi_{\mathrm{eff,yr}})}{1.6\,D_{\mathrm{leaf,eff}}\,A_{0,\mathrm{can,yr}}}, \qquad \mathrm{fAPAR}_{c0} = 1 - \frac{z_{\mathrm{dec}} z_{\mathrm{herb}}}{k \max(A_{0,\mathrm{fav,yr}}, 0.35 A_{0,\mathrm{yr}})}
\end{aligned} \tag{7.23}
$$

Once $f_{\mathrm{evg}}$ and the effective amortized foliage cost $z_{\mathrm{eff}}$ are updated in Eqs. (7.28)–(7.29), stand-level cold-climate clumped-crown and slant-path light extinction $k_{\mathrm{eff}}$ (Stenberg, 1996; Chen et al., 1997; parameterized via cold off-season regime $f_{\mathrm{cold,reg}} = \sigma((279.15 - T_{\mathrm{off}})/4.5)$) replaces bare leaf extinction $k$, and the final energy-limited ceiling $\mathrm{fAPAR}_c$ (solving marginal profit $\partial[A_{0,\mathrm{can,c}}(1 - e^{-k_{\mathrm{eff}} L}) - z_{\mathrm{eff}} L]/\partial L = 0$) replaces $\mathrm{fAPAR}_{c0}$:

$$
\begin{aligned}
f_{\mathrm{cold,reg}} &= \sigma\!\left(\frac{279.15 - T_{\mathrm{off}}}{4.5}\right), \qquad k_{\mathrm{eff}} = k\big[1 + 0.90\,f_{\mathrm{cold,reg}}\big(0.35 + 0.95(1 - f_{\mathrm{gsl}})\big)\big], \\
A_{0,\mathrm{can,c}} &= \max\!\big[f_{\mathrm{evg}} A_{0,\mathrm{yr}} + (1 - f_{\mathrm{evg}}) A_{0,\mathrm{fav,yr}},\ \operatorname{clamp}(0.85 f_{\mathrm{gsl}},\ 0.08,\ 0.30)\,A_{0,\mathrm{yr}}\big], \\
\mathrm{fAPAR}_c &= 1 - \frac{z_{\mathrm{eff}}}{k_{\mathrm{eff}}\,A_{0,\mathrm{can,c}}}
\end{aligned} \tag{7.23b}
$$

Water-limited and energy-limited ceilings combine via smooth log-sum-exp minimum ($K_{\mathrm{lse}} = 35$):

$$
\begin{aligned}
\mathrm{fAPAR}_{\max} &= \operatorname{clamp}\!\Big(\operatorname{lsemin}_{K=35}(\mathrm{fAPAR}_w,\ \mathrm{fAPAR}_c),\ 0,\ 0.96\Big), \\
L_{\max} &= -\frac{1}{k_{\mathrm{eff}}}\ln(1 - \mathrm{fAPAR}_{\max})
\end{aligned} \tag{7.24}
$$

**2. Seasonal Steady-State Deciduous LAI $L_s$ & Lambert-$W_0$ Derivation (Zhou et al., 2025, Eqs. 15–20)**: Seasonal leaf-area carbon balance equates daily leaf production (daily assimilation $A_{0,\mathrm{fav}}(1 - e^{-k_{\mathrm{eff}} L_s})$ times allocation efficiency $m_{\mathrm{alloc}}$ with $\sigma_{\mathrm{Zhou}} = 1.0$) to foliage turnover:

$$
\begin{aligned}
m_{\mathrm{alloc}} &= \frac{\sigma_{\mathrm{Zhou}}\,\mathrm{GSL}\,L_{\max}}{\max\big(A_{0,\mathrm{fav,yr}},\ 0.60\,A_{0,\mathrm{day,max}}\,\mathrm{GSL}\big)\,\mathrm{fAPAR}_{\max}}, \qquad \mu = m_{\mathrm{alloc}}\max\!\big(A_{0,\mathrm{day}}\beta_{\mathrm{opt}},\ 0.25\,\mathbb{I}_{\mathrm{fav}} A_{0,\mathrm{day,max}}\big), \\
L_s &= \mu\left(1 - e^{-k_{\mathrm{eff}} L_s}\right)
\end{aligned} \tag{7.25}
$$

Rewriting Eq. (7.25) as $k_{\mathrm{eff}}(L_s - \mu) = -k_{\mathrm{eff}}\mu e^{-k_{\mathrm{eff}} L_s} = -k_{\mathrm{eff}}\mu e^{-k_{\mathrm{eff}}\mu} e^{-k_{\mathrm{eff}}(L_s - \mu)}$, i.e., $[-k_{\mathrm{eff}}(L_s - \mu)]e^{-k_{\mathrm{eff}}(L_s - \mu)} = -k_{\mathrm{eff}}\mu e^{-k_{\mathrm{eff}}\mu}$, yields the closed-form solution via the principal Lambert-$W$ branch $W_0$ ($W_0(x)e^{W_0(x)} = x$, evaluated by five cubic Halley iterations):

$$
L_s = \min\!\left(\mu + \frac{1}{k_{\mathrm{eff}}} W_0\!\left(-k_{\mathrm{eff}}\mu e^{-k_{\mathrm{eff}}\mu}\right),\ L_{\max}\right) \tag{7.26}
$$

For $u = k_{\mathrm{eff}}\mu \le 1$, $W_0(-u e^{-u}) = -u$ gives $L_s \equiv 0$ (dormancy or arid threshold), whereas for $u > 1$, $W_0(-u e^{-u}) \in (-1, 0) > -u$ produces a positive leaf area $L_s > 0$.

**3. Autonomous Evergreen–Deciduous Habit $f_{\mathrm{evg}}$ & Nitrogen/Cold-Coupled Cost $z_{\mathrm{eff}}$ (Kikuzawa, 1991; Givnish, 2002; Sakai & Larcher, 1987; Wang et al., 2023)**: Relative to deciduous cost $c_{\mathrm{dec}} = 4.45\ \mathrm{mol\ C\ m^{-2}\ yr^{-1}}$, climatological minimum annual temperature $T_{\min,\mathrm{yr}}$ sets cold-hardening factor $f_{\mathrm{cold}}$, evergreen leaf cost $c_{\mathrm{evg}}$, needle efficiency $\eta_{\mathrm{evg}}$, and severe continental frost damage $\mathrm{frost}_{\mathrm{pen}}$ below $-39^\circ\mathrm{C}$ ($234.15\ \mathrm{K}$):

$$
\begin{aligned}
f_{\mathrm{cold}} &= \sigma\!\left(\frac{273.15 - T_{\min,\mathrm{yr}}}{5.0}\right), \qquad \tau_{\mathrm{evg}} = \operatorname{clamp}\!\left(\sqrt{\frac{2 b\, c_{\mathrm{evg}}}{\eta_{\mathrm{evg}} a_{\mathrm{leaf}}}},\ 1,\ 8\right), \\
S_{\mathrm{drought}} &= \max\!\left(\sigma\!\big(5.0(\mathrm{AI} - 1.35)\big)(1 - f_{\mathrm{gsl}}),\ 1.25(1 - f_{\mathrm{gsl}})\,\sigma\!\left(\frac{d_{\mathrm{eff}} - 55.0}{12.0}\right)\sigma\!\left(\frac{T_{\mathrm{hom}} - 285.0}{4.0}\right)\sigma\!\big(4.0(\mathrm{AI} - 1.08)\big),\ 0.88\,\sigma\!\left(\frac{D_{\mathrm{cum}} - 290}{45}\right)\sigma\!\left(\frac{\mathrm{AI} - 1.04}{0.12}\right)\sigma\!\left(\frac{T_{\mathrm{hom}} - 292.15}{3.0}\right)\right), \\
c_{\mathrm{dec,eff}} &= c_{\mathrm{dec}}\big[1 + 0.80(1 - \phi_N)(1 - S_{\mathrm{drought}})\big], \qquad c_{\mathrm{evg}} = \big[1.31 + 0.18\,f_{\mathrm{cold}} + 0.15(1 - \phi_N)\big]\,c_{\mathrm{dec}}, \qquad \eta_{\mathrm{evg}} = 1 - 0.11\,f_{\mathrm{cold}}, \\
\mathrm{frost}_{\mathrm{pen}} &= 8.5\,\sigma\!\left(\frac{234.15 - T_{\min,\mathrm{yr}}}{2.5}\right)
\end{aligned} \tag{7.27}
$$

Kikuzawa (1991, Eq. 5) optimal evergreen leaf lifespan $\tau_{\mathrm{evg}}$ ($b = 15\ \mathrm{yr}$), off-season maintenance respiration $f_{\mathrm{resp,off}}$ ($Q_{10}\approx 2$), dry-season hydraulic-embolism maintenance stress $S_{\mathrm{drought}}$ combining annual aridity above $\mathrm{AI} = 1.35$, warm-climate effective dry-season duration $d_{\mathrm{eff}}$ exceeding 55 days ($\mathrm{AI} > 1.08$), and cumulative dry-season water deficit $D_{\mathrm{cum}}$ above $290\ \mathrm{mm}$ ($\mathrm{AI} > 1.04, T_{\mathrm{hom}} > 292.15\ \mathrm{K}$, with $C_{\mathrm{drought}} = 14.5\ \mathrm{mol\ C\ m^{-2}\ yr^{-1}}$; Malhi et al., 2009; Choat et al., 2012; Hirota et al., 2011), subarctic tundra exclusion below the Paulsen & Körner (2014) 90-day growing-season treeline ($f_{\mathrm{gsl}} < 0.24$), and a 27-day deciduous leaf-out lag determine annual net carbon gains $(g_{\mathrm{evg}}, g_{\mathrm{dec}})$ and target evergreen fraction $f_{\mathrm{evg,tgt}}$ (the herbaceous $\mathrm{C}_4$ penalty acts solely through non-woody canopy gaps $(1 - f_{\mathrm{wood,st}})$ so tall closed rainforests do not experience artificial savanna-state hysteresis):

$$
\begin{aligned}
g_{\mathrm{evg}} &= \eta_{\mathrm{evg}}\!\left(1 - \frac{\tau_{\mathrm{evg}}}{2b}\right)a_{\mathrm{leaf}} - \frac{c_{\mathrm{evg}}}{\tau_{\mathrm{evg}}} - 13.8\,f_{\mathrm{resp,off}}(1 - f_{\mathrm{gsl}}) - \mathrm{frost}_{\mathrm{pen}} - 11\,\sigma\!\big(22(0.24 - f_{\mathrm{gsl}})\big)\sigma\!\left(\frac{261.15 - T_{\mathrm{off}}}{3.5}\right) - C_{\mathrm{drought}}\,S_{\mathrm{drought}}, \\
g_{\mathrm{dec}} &= \left(1 - \frac{27}{365.2425 f_{\mathrm{gsl}}}\right)\!\left(1 - \frac{f_{\mathrm{gsl}}}{2 b_{\mathrm{dec}}}\right)a_{\mathrm{leaf}} - c_{\mathrm{dec,eff}}, \\
f_{\mathrm{evg,tgt}} &= \sigma\!\left(\frac{6(g_{\mathrm{evg}} - g_{\mathrm{dec}})}{c_{\mathrm{dec}}}\right)\big[1 - 0.75\,f_{\mathrm{C4}}(1 - f_{\mathrm{wood,st}})\big]
\end{aligned} \tag{7.28}
$$

Here baseline leaf assimilation $a_{\mathrm{leaf}}$, deciduous aging constant $b_{\mathrm{dec}}$, off-season respiration factor $f_{\mathrm{resp,off}}$, and adaptive evergreen relaxation rate $\alpha_{\mathrm{evg,nat}}$ are evaluated as:

$$
\begin{aligned}
a_{\mathrm{leaf}} &= \max\!\left(\frac{A_{0,\mathrm{fav,yr}}\,\mathrm{fAPAR}_{\max,0}}{\max(L_{\max,0},\ 0.50)},\ 1.0\right), \qquad b_{\mathrm{dec}} = \frac{b}{2.5} = 6.0\ \mathrm{yr}, \\
f_{\mathrm{resp,off}} &= \exp\!\Big(\operatorname{clamp}\big(0.0693(T_{\mathrm{off}} - 298.15),\ -6,\ 3\big)\Big), \qquad \alpha_{\mathrm{evg,nat}} = \begin{cases} 3.5\,\alpha_{\mathrm{yr}}, & |f_{\mathrm{evg,tgt}} - f_{\mathrm{evg}}| > 0.18, \\ 1.5\,\alpha_{\mathrm{yr}}, & \text{otherwise} \end{cases}
\end{aligned} \tag{7.28b}
$$

Amortized evergreen cost, woody-stem fraction $f_{\mathrm{wood,st}} = h_c / (h_c + 2.5)$, higher-SLA herbaceous $\mathrm{C}_4$ foliage construction scaling $z_{\mathrm{herb}} = 1 - 0.50\,f_{\mathrm{C4}}(1 - f_{\mathrm{wood,st}})\sigma((\mathrm{AI}-1.35)/0.5)$, cold-soil fine-root and mycorrhizal maintenance support penalty $c_{\mathrm{cold,soil}}$ (Reich et al., 2014; Wang et al., 2023), warm-season drought fraction penalty ($f_{\mathrm{dr,yr}}$), and nitrogen sufficiency $\phi_N \in [0.25, 1.0]$ from the terrestrial CN model (Section 7.8; Stocker & Prentice, 2024) form the effective leaf cost $z_{\mathrm{eff}}$, prognosing total $L = L_{\mathrm{evg}} + L_{\mathrm{dec}}$ across dual timescales (thermal- and moisture-gated growth with drought dieback and acute frost-kill below $T_{\mathrm{frost}} = 234.15\ \mathrm{K}$ for $L_{\mathrm{evg}}$; 15-day EMA for $L_{\mathrm{dec}}$):

$$
\begin{aligned}
f_{\mathrm{wood,st}} &= \frac{h_c}{h_c + 2.5}, \qquad z_{\mathrm{herb}} = 1 - 0.50\,f_{\mathrm{C4}}(1 - f_{\mathrm{wood,st}})\sigma\!\left(\frac{\mathrm{AI} - 1.35}{0.5}\right), \\
c_{\mathrm{cold,soil}} &= 1 + 3.5\,f_{\mathrm{cold,reg}}\big(0.25 + 1.20(1 - f_{\mathrm{gsl}})\big), \qquad c_{\mathrm{sav,dr}} = 1 + 0.45\,f_{\mathrm{dr,yr}}\,\sigma\!\left(\frac{T_{\mathrm{home}} - 288.15}{3.0}\right)(0.4 + 0.6\,f_{\mathrm{C4}})f_{\mathrm{wood,st}}, \\
z_{\mathrm{eff}} &= \max\!\left((1 - f_{\mathrm{evg}})c_{\mathrm{dec}}z_{\mathrm{herb}} + f_{\mathrm{evg}}\frac{c_{\mathrm{evg}}}{\tau_{\mathrm{evg}}},\ 0.45\,c_{\mathrm{dec}}\right)c_{\mathrm{cold,soil}}\,c_{\mathrm{sav,dr}}\big[1 + 0.30(1 - \phi_N)\big], \\
\alpha_{\mathrm{evg,up}} &= \min\!\left(\frac{8}{\tau_{\mathrm{evg}} \cdot 365.2425},\ \alpha_{\mathrm{EMA}}\right)\sigma\big(0.5(T_C - 5)\big)\beta_{\mathrm{opt}}, \\
\alpha_{\mathrm{evg,dn}} &= \max\!\left(\frac{3}{\tau_{\mathrm{evg}}\cdot 365.2425},\ 0.025\,\sigma\!\left(\frac{T_{\mathrm{frost}} - T_{\min}}{2.5}\right),\ 0.020\,\operatorname{clamp}\!\left(\frac{0.25 - \beta_{\mathrm{opt}}}{0.25},\ 0,\ 1\right)\right)
\end{aligned} \tag{7.29}
$$

**4. Optimal Drought-Bridging Root-Zone Storage $S_R$ (Gao et al., 2014; Davis et al., 2017)**: Accumulates seasonal cumulative water deficit $D_{\mathrm{cum}}$ whenever canopy evaporative demand exceeds precipitation and weights expansion by deep-vadose storm recharge efficiency $f_{\mathrm{rech}}$, updating $S_R$ toward $S_{R,\mathrm{tgt}} \in [50, 450]\ \mathrm{kg\ m^{-2}}$ (equivalent to $\mathrm{mm}$) with a $3.3\times$ faster asymmetric expansion ratchet under drying ($10\alpha_{\mathrm{yr}}$ vs. $3\alpha_{\mathrm{yr}}$):

$$
\begin{aligned}
D_{\mathrm{cum}}^{n+1} &= \operatorname{clamp}\!\big((1 - 0.5\alpha_{\mathrm{yr}})D_{\mathrm{cum}}^n + \mathrm{fAPAR}_{\max}\mathrm{PET}_{\mathrm{day}} - P_{\mathrm{day}},\ 0,\ 450\big)\ [\mathrm{mm}], \\
f_{\mathrm{rech}} &= \frac{1}{1 + \big[\max(\mathrm{AI} - 1.25,\ 0) / 3.5\big]^{2.4}}, \qquad S_{R,\mathrm{tgt}} = \operatorname{clamp}\!\big(50 + 0.85\,D_{\mathrm{cum}}\,f_{\mathrm{rech}},\ 50,\ 450\big)\ [\mathrm{kg\ m^{-2}}]
\end{aligned} \tag{7.30}
$$

**5. Limiter-Free Cohesion–Tension & Darcy–Pipe-Model Steady-State Canopy Height $h_c$ (Koch et al., 2004; Choat et al., 2012; Hacke et al., 2001; Shinozaki et al., 1964; Kempes et al., 2011; Paulsen & Körner, 2014)**: Stand potential woody height $h_w^*$ is determined without an upper ceiling limiter as the self-limiting equilibrium of per-crown stem carbon supply $S_{\mathrm{crown}}(h)$ and maintenance plus structural stem turnover loss $L_{\mathrm{crown}}(h)$. Wet-season root-zone aridity $\mathrm{AI}_{\mathrm{wet}}$ sets soil matric tension $\Psi_{\mathrm{soil}}\ [\mathrm{MPa}]$ against the xylem cavitation threshold $\Delta\Psi_{\mathrm{crit}} = 2.4 + 0.85\,s_{\mathrm{seas}}\ [\mathrm{MPa}]$ where $s_{\mathrm{seas}} = \sigma(4(\mathrm{AI} - 1.05))$ (up to $3.25\ \mathrm{MPa}$ in seasonal dry-woodland and savanna species; Choat et al., 2012), yielding cavitation margin $\Delta\Psi_0 = \max(\Delta\Psi_{\mathrm{crit}} - \Psi_{\mathrm{soil}}, 0)$ and hydrostatic gravity ceiling $h_{\mathrm{grav}} = \Delta\Psi_0 / (\rho_w g)$ ($\rho_w g = 9.80665\times 10^{-3}\ \mathrm{MPa\ m^{-1}}$). Xylem safety-efficiency hydraulic resistance ($k_v$), favorable-season cambial xylogenesis ($\phi_{\mathrm{xylog}}$), nitrogen supply scaling ($n_{\mathrm{sc},h}$), Shinozaki pipe-model sapwood maintenance ($c_{\mathrm{pipe}}$), and seasonal embolism-accelerated Niklas-Euler stem turnover ($c_{\mathrm{turn}}$, $a_w = 0.16\ \mathrm{kg\ C\ m^{-2}\ m^{-1.30}}$, $\tau_w = 40\ \mathrm{yr}$) define $h_w^*$, blended with herbaceous stature $h_{\mathrm{herb}}$ and relaxed asymmetrically ($\alpha_{h_c} = 5.0\,\alpha_{\mathrm{yr}}$ growth, $6.0\,\alpha_{\mathrm{yr}}$ drought or overshoot dieback when $\beta_{\mathrm{opt}} < 0.35$ or $h_c > h_{c,\mathrm{tgt}} + 3\ \mathrm{m}$, and $2.5\,\alpha_{\mathrm{yr}}$ normal senescence):

$$
\begin{aligned}
\mathrm{AI}_{\mathrm{wet}} &= \mathrm{AI}\,\operatorname{clamp}(0.32 + 0.68 f_{\mathrm{gsl}},\ 0.32,\ 1.0), \qquad s_{\mathrm{seas}} = \sigma\big(4(\mathrm{AI} - 1.05)\big), \qquad \Delta\Psi_{\mathrm{crit}} = 2.4 + 0.85\,s_{\mathrm{seas}}, \\
\Psi_{\mathrm{soil}} &= 0.30\,\mathrm{AI}_{\mathrm{wet}}^{1.20}\left(1 + \frac{d_{\mathrm{eff}}\,s_{\mathrm{seas}}}{140}\right), \qquad \Delta\Psi_0 = \max(\Delta\Psi_{\mathrm{crit}} - \Psi_{\mathrm{soil}},\ 0), \qquad h_{\mathrm{grav}} = \frac{\Delta\Psi_0}{\rho_w g}, \\
\phi_{\mathrm{xylog}} &= \sigma\!\left(\frac{T_{\mathrm{home}} - 278.15}{2.2}\right)\sigma\!\left(\frac{A_{0,\mathrm{fav,yr}} - 22}{8}\right)\sigma\!\left(\frac{f_{\mathrm{gsl}} - 0.24}{0.035}\right)\sigma\!\left(\frac{T_{\mathrm{off}} - 258.15}{4.0}\right), \qquad n_{\mathrm{sc},h} = 0.35 + 0.65\operatorname{clamp}(\phi_N,\ 0.15,\ 1.0), \\
S_{\mathrm{crown},0} &= 0.42\,\left[1 - 0.42\,f_{\mathrm{C4}}\,\sigma\!\left(\frac{\mathrm{AI} - 1.8}{0.9}\right)\right]\phi_{\mathrm{xylog}}\,n_{\mathrm{sc},h}\,(0.012011\,A_{0,\mathrm{fav,yr}})\,\mathrm{fAPAR}_{\max}^{1.35}\,\frac{\Delta\Psi_0}{\Delta\Psi_{\mathrm{crit}}}, \\
k_v &= \frac{\eta_w(T_{\mathrm{home}})(1 + 2\,s_{\mathrm{seas}})}{50}\sqrt{\frac{D_{\mathrm{ann}} + 150}{1000}}, \qquad c_{\mathrm{pipe}} = 0.55\,r_{\mathrm{sap}}\,Q_{10}\,(0.045)\,\frac{L_{\max}}{\max(\mathrm{fAPAR}_{\max}, 0.10)}, \qquad c_{\mathrm{turn}} = \frac{a_w}{\tau_w}\!\left[1 + 1.6\,s_{\mathrm{seas}}\,\sigma\!\left(\frac{d_{\mathrm{eff}} - 25}{15}\right)\right], \\
S_{\mathrm{crown},0}&\frac{\max(1 - h_w^* / h_{\mathrm{grav}}, 0)}{1 + k_v h_w^*} = c_{\mathrm{pipe}}\,h_w^* + c_{\mathrm{turn}}\,(h_w^*)^{1.30}, \qquad h_{\mathrm{herb}} = 0.05 + 0.35\,\frac{L_{\max}}{L_{\max} + 1.5}, \qquad h_{c,\mathrm{tgt}} = \max(h_w^*, h_{\mathrm{herb}})\ [\mathrm{m}], \\
\alpha_{h_c,\mathrm{base}} &= \begin{cases} 5.0\,\alpha_{\mathrm{yr}}, & h_{c,\mathrm{tgt}} > h_c, \\ 6.0\,\alpha_{\mathrm{yr}}, & h_{c,\mathrm{tgt}} \le h_c\ \text{and}\ (\beta_{\mathrm{opt}} < 0.35\ \text{or}\ h_c > h_{c,\mathrm{tgt}} + 3\ \mathrm{m}), \\ 2.5\,\alpha_{\mathrm{yr}}, & \text{otherwise} \end{cases}
\end{aligned} \tag{7.31}
$$

When land-use and land-cover change (`enable_lulcc = true`) assigns cropland fraction $f_{\mathrm{crop}}$ and pasture fraction $f_{\mathrm{past}}$ ($f_{\mathrm{nat}} = \max(1 - f_{\mathrm{crop}} - f_{\mathrm{past}}, 0)$), biophysical cultivation limits cap the annual LAI ceiling $L_{\max}$ directly ($\mathrm{LAI}_{\mathrm{crop}} \le 4.5$, $\mathrm{LAI}_{\mathrm{past}} \le 3.5$), bound aerodynamic momentum roughness length ($z_{0m,\mathrm{crop}} \le 0.12\ \mathrm{m}$, $z_{0m,\mathrm{past}} \le 0.06\ \mathrm{m}$), and blend canopy VIS/NIR albedos ($f_v = 1 - e^{-L_{\mathrm{exp}}}$) with $(\alpha_{c,\mathrm{ref}}, \alpha_{p,\mathrm{ref}}) = (0.14, 0.12)$ in VIS and $(0.42, 0.38)$ in NIR (additional trait caps on $f_{\mathrm{evg}}, S_R, h_c$ appear in Section 7.11):

$$
\begin{aligned}
L_{\max,\mathrm{man}} &= f_{\mathrm{nat}}\,L_{\max} + f_{\mathrm{crop}}\,\min(L_{\max},\ 4.5) + f_{\mathrm{past}}\,\min(L_{\max},\ 3.5), \\
z_{0m,\mathrm{eff}} &= f_{\mathrm{nat}}\,z_{0m} + f_{\mathrm{crop}}\,\min(z_{0m},\ 0.12) + f_{\mathrm{past}}\,\min(z_{0m},\ 0.06), \\
\alpha_{\mathrm{crop}} &= (1 - f_v)\,\alpha_{\mathrm{gnd}} + f_v\,\alpha_{c,\mathrm{ref}}, \qquad \alpha_{\mathrm{past}} = (1 - f_v)\,\alpha_{\mathrm{gnd}} + f_v\,\alpha_{p,\mathrm{ref}}
\end{aligned} \tag{7.31b}
$$

### 7.6 Three-Source Energy Balance, Hysteretic Snow/SNICAR & 5-Layer Freeze–Thaw Richards Soil (`src/aoba/surface.py`)

**Snow Cover, Canopy Burial, Snow/Soil Albedos & SNICAR Darkening**: Following Swenson & Lawrence (2012, Eqs. 4–6), seasonal peak SWE $S_{n,\max}$ and subgrid topographic roughness $\sigma_{\mathrm{topo}}$ define melt-shape factor $N_{\mathrm{melt}}$ and hysteretic snow cover $A_{\mathrm{sn}}$, while MATSIRO6 (2021, Eqs. 2.1–2.3) determines snow-buried exposed canopy height $h_{\mathrm{exp}}$ and exposed LAI $L_{\mathrm{exp}}$ ($d_{\mathrm{sn}} = S_n/\rho_{\mathrm{sn}}$, $\rho_{\mathrm{sn}} = 250\ \mathrm{kg\ m^{-3}}$):

$$
\begin{aligned}
N_{\mathrm{melt}} &= \frac{200}{\operatorname{clamp}(\sigma_{\mathrm{topo}},\ 10,\ 1000)}, \\
A_{\mathrm{sn}} &= \min\!\left(\tanh\frac{S_n}{25},\ 1 - \left[\frac{\arccos(2 S_n/S_{n,\max} - 1)}{\pi}\right]^{N_{\mathrm{melt}}}\right), \\
h_{\mathrm{exp}} &= (1 - A_{\mathrm{sn}})h_c + A_{\mathrm{sn}}\max(h_c - d_{\mathrm{sn}},\ 0), \qquad L_{\mathrm{exp}} = L\frac{h_{\mathrm{exp}}}{\max(h_c,\ 0.05)}
\end{aligned} \tag{7.32}
$$

When `enable_snow_bc_darkening = true`, SNICAR visible darkening $d_{\mathrm{frac}}$ (Flanner et al., 2007, smooth Michaelis–Menten attenuation with default absorption coefficients $k_{\mathrm{BC}} = 2.0\times 10^5\ \mathrm{m^2\ kg^{-1}}$ and $k_{\mathrm{dust}} = 2.0\times 10^2\ \mathrm{m^2\ kg^{-1}}$) attenuates snow visible albedo based on top-2-cm BC and dust loadings $(C_{\mathrm{BC}}, C_{\mathrm{dust}})$, while mineral-regolith bare-soil albedo transitions continuously from dry regolith ($0.20$ VIS, $0.36$ NIR) to saturated soil ($0.10$ VIS, $0.20$ NIR) with topsoil saturation $s_0$ (CLM4.5 Sec. 3.2):

$$
\begin{aligned}
\tau_{\mathrm{imp}} &= k_{\mathrm{BC}} C_{\mathrm{BC}} + k_{\mathrm{dust}} C_{\mathrm{dust}}, \qquad d_{\mathrm{frac}} = 0.45\,\frac{\tau_{\mathrm{imp}}}{1 + \tau_{\mathrm{imp}}}, \\
\alpha_{\mathrm{soil,vis}} &= 0.10 + 0.10(1 - s_0)^{1.5}, \qquad \alpha_{\mathrm{soil,nir}} = 0.20 + 0.16(1 - s_0)^{1.5}
\end{aligned} \tag{7.33}
$$

Snowpack albedo evolves with Yang et al. (1997) and MATSIRO6 dimensionless snow age $A_g$ ($\tau_{\mathrm{age}} = 10^6\ \mathrm{s}$, $T_{\mathrm{sn}} = \min(T_{\mathrm{skin}}, T_f)$, $r_{\mathrm{dirt}} = 0$ on ice sheets where SNICAR explicitly accounts for impurities and $0.30$ on land, refreshed by throughfall snowfall $P_{\mathrm{snow,thru}}$), transitioning from clean fresh snow ($\alpha_{\mathrm{vis,new}} = 0.95$, $\alpha_{\mathrm{nir,new}} = 0.73$; Flanner et al., 2007) to aged snow ($\alpha_{\mathrm{vis,old}} = 0.74$, $\alpha_{\mathrm{nir,old}} = 0.48$) with zenith-angle scattering ($\mu = \mu_0$ for direct beam, $\mu = \cos 50^\circ$ for diffuse sky), bare ice-sheet albedo transitioning with ground temperature $w_{\mathrm{abl}} = \operatorname{clamp}((T_{s,0} - (T_f - 3))/3, 0, 1)$ from cold dry polar firn ($0.85$ VIS, $0.60$ NIR; Cuffey & Paterson, 2010) to warm melting ablation ice ($0.55$ VIS, $0.35$ NIR) when $S_n \le 0.01\ \mathrm{kg\ m^{-2}}$, and canopy-snow albedo blending ($W_{\mathrm{sn,cap}} = 4.0\,L_{\mathrm{exp}}$):

$$
\begin{aligned}
f_{\mathrm{age}} &= \exp\!\left[5000\left(\frac{1}{T_f} - \frac{1}{\max(T_{\mathrm{sn}}, 200)}\right)\right], \qquad \Delta A_g = \big(f_{\mathrm{age}} + f_{\mathrm{age}}^{10} + r_{\mathrm{dirt}}\big)\frac{\Delta t}{\tau_{\mathrm{age}}}, \\
A_g^{n+1} &= \left[1 - \operatorname{clamp}\!\left(\frac{P_{\mathrm{snow,thru}}\Delta t}{10},\ 0,\ 1\right)\right](A_g^n + \Delta A_g), \qquad f_{\mathrm{alb}} = \frac{A_g}{1 + A_g}, \\
\hat{\alpha}_b &= \alpha_{b,\mathrm{new}} + f_{\mathrm{alb}}(\alpha_{b,\mathrm{old}} - \alpha_{b,\mathrm{new}}), \qquad \alpha_{\mathrm{sn},b}(\mu) = \hat{\alpha}_b + (1 - \hat{\alpha}_b)\,0.4(1 - \mu)^5 \quad (b\in\{\mathrm{vis},\mathrm{nir}\}), \\
f_{\mathrm{sn,can}} &= \operatorname{clamp}\!\left(\frac{W_{\mathrm{sn,can}}}{\max(4.0\,L_{\mathrm{exp}},\ 0.1)},\ 0,\ 1\right), \qquad \alpha_{\mathrm{can},b} = (1 - f_{\mathrm{sn,can}})\alpha_{\mathrm{can},b}^{(0)} + f_{\mathrm{sn,can}}\alpha_{\mathrm{sn},b}(1 - d_{\mathrm{frac}}\delta_{b,\mathrm{vis}})
\end{aligned} \tag{7.33a}
$$

Top-2-cm snow and sea-ice impurity masses $C_X$ ($X\in\{\mathrm{BC}, \mathrm{dust}\}$, capped at $5\times 10^{-5}\ \mathrm{kg\ m^{-2}}$ for BC and $5\times 10^{-2}\ \mathrm{kg\ m^{-2}}$ for dust) evolve by exact exponential integration under snowfall burial ($15.0\ \mathrm{kg\ m^{-2}}$ scale) and 45-day meltwater washout:

$$
\begin{aligned}
k_{\mathrm{bury}} &= \frac{\max(P_{\mathrm{snow}},\ 0)}{15.0} + \frac{1}{45\ \mathrm{d}}, \\
C_X^{n+1} &= C_X^n e^{-k_{\mathrm{bury}}\Delta t} + F_{\mathrm{dep},X}\frac{1 - e^{-k_{\mathrm{bury}}\Delta t}}{k_{\mathrm{bury}}} \qquad (X\in\{\mathrm{BC},\ \mathrm{dust}\})
\end{aligned} \tag{7.33b}
$$

**CLM5 Canopy Interception, Canopy Snow, Dry Surface Layer (DSL) Resistance & $3\times 3$ Newton Energy Balance**: Canopy liquid interception $f_{\mathrm{int}}$ ($\alpha_{\mathrm{liq}} = 0.45$; Lawrence et al., 2020, Eq. 7.4), maximum canopy water storage $W_{c,\max}$, bounded wetted leaf fraction $f_{\mathrm{wet}} \le 0.25$ (Lawrence et al., 2007, Eq. 5; CLM4.5 Eq. 7.3), reference height $z_{\mathrm{ref}} = z_1$ above zero-plane displacement $d_0$ (CLM5 Eq. 5.1), Kelvin soil-pore humidity $h_{\mathrm{soil}}$, and Swenson & Lawrence (2014; CLM5 Eqs. 5.72–5.81) DSL soil resistance $r_{\mathrm{soil}}$ are:

$$
\begin{aligned}
f_{\mathrm{int}} &= 0.45\,\tanh(L_{\mathrm{exp}}), \qquad W_{c,\max} = 0.10\,L_{\mathrm{exp}}, \qquad f_{\mathrm{wet}} = \operatorname{clamp}\!\left[\left(\frac{W_c}{W_{c,\max}}\right)^{2/3},\ 0,\ 0.25\right], \\
h_{\mathrm{soil}} &= \exp\!\left(\frac{\psi_0 g}{R_v T_{s,0}}\right), \qquad r_{\mathrm{soil}} = \frac{d_{\mathrm{sl}}}{D_{\mathrm{vap}}(T_{s,0})\,\tau_{\mathrm{soil}}}
\end{aligned} \tag{7.34}
$$

Canopy snow storage $W_{\mathrm{sn,can}}$ intercepts snowfall ($W_{\mathrm{sn,cap}} = 4.0\,L_{\mathrm{exp}}\ [\mathrm{kg\ m^{-2}}]$; Niu & Yang, 2004) and unloads to the ground snowpack at timescale $\tau_{\mathrm{unl}} = 2\ \mathrm{d}$ above $271.15\ \mathrm{K}$ ($14\ \mathrm{d}$ below):

$$
W_{\mathrm{sn,mid}} = W_{\mathrm{sn,can}}^n + f_{\mathrm{int,sn}} P_{\mathrm{snow}}\Delta t, \qquad U_{\mathrm{sn}} = \max(W_{\mathrm{sn,mid}} - W_{\mathrm{sn,cap}}, 0) + \min(W_{\mathrm{sn,mid}}, W_{\mathrm{sn,cap}})\big(1 - e^{-\Delta t/\tau_{\mathrm{unl}}}\big) \tag{7.34b}
$$

The Swenson & Lawrence (2014) dry-surface-layer thickness $d_{\mathrm{sl}} \le 15\ \mathrm{mm}$, air-filled pore tortuosity $\tau_{\mathrm{soil}}$, and water-vapor molecular diffusivity $D_{\mathrm{vap}}$ closing $r_{\mathrm{soil}}$ in Eq. (7.34) are defined as:

$$
\begin{aligned}
\theta_{\mathrm{init}} &= 0.80\,w_{\mathrm{sat}}, \qquad \theta_{\mathrm{air}} = w_{\mathrm{sat}}\left(\frac{|\psi_s|\times 10^3}{10^7}\right)^{1/b}, \qquad d_{\mathrm{sl}} = 0.015\operatorname{clamp}\!\left(\frac{\theta_{\mathrm{init}} - w_{\ell,0}}{\theta_{\mathrm{init}} - \theta_{\mathrm{air}}},\ 0,\ 1\right)\ [\mathrm{m}], \\
\phi_{\mathrm{air}} &= w_{\mathrm{sat}} - \theta_{\mathrm{air}}, \qquad \tau_{\mathrm{soil}} = \phi_{\mathrm{air}}^2\left(\frac{\phi_{\mathrm{air}}}{w_{\mathrm{sat}}}\right)^{3/b}, \qquad D_{\mathrm{vap}}(T_{s,0}) = 2.12\times 10^{-5}\left(\frac{T_{s,0}}{T_f}\right)^{1.75}\ [\mathrm{m^2\ s^{-1}}]
\end{aligned} \tag{7.34c}
$$

Under-canopy aerodynamic resistance $r_{d,\mathrm{uc}}$ and leaf boundary-layer conductances $(g_{b,\mathrm{sun}}, g_{b,\mathrm{sh}})$ couple sunlit leaf ($T_{\mathrm{sun}}$), shaded leaf ($T_{\mathrm{sh}}$), and ground ($T_{\mathrm{gnd}}$) temperatures with canopy air $(T_{\mathrm{af}}, q_{\mathrm{af}})$, stomatal conductance, and emergent canopy biomass plus canopy-airspace heat capacity $C_{\mathrm{can}}(L_{\mathrm{exp}}, h_{\mathrm{exp}})$ (Swenson et al., 2019; Bonan, 2019) via a $3\times 3$ cofactor-Jacobian implicit Newton solver (`LAND_EB_ITERATIONS = 3`):

$$
\begin{aligned}
C_{\mathrm{can}} &= 4200\,L_{\mathrm{exp}} + 5500\,h_{\mathrm{exp}}, \qquad c_i = \frac{f_i\,C_{\mathrm{can}}}{\Delta t} \quad (i \in \{\mathrm{sun}, \mathrm{sh}\}), \quad c_{\mathrm{gnd}} = 0, \\
R_{n,i} &- H_i(T_i, T_{\mathrm{af}}) - \lambda_i E_i(T_i, q_{\mathrm{af}}) - c_i(T_i - T_i^n) - \delta_{i,2} G_0(T_{\mathrm{gnd}}, T_{s,0}) = 0, \qquad i \in \{\mathrm{sun}, \mathrm{sh}, \mathrm{gnd}\}
\end{aligned} \tag{7.35}
$$

To eliminate $2\Delta t$ surface-atmosphere sensible-heat oscillations over tall forest canopies coupled to a thin lowest atmospheric layer ($\Delta z_1 = 60\ \mathrm{m}$), the aerodynamic bulk transfer coefficient $C_x$ ($x \in \{h, m\}$) passes through a $C^\infty$ quadratic Kalnay–Kanamitsu (1988) implicit lowest-layer conductance limiter (`_implicit_coupled_transfer`, $\alpha_{\max} = 1.50$):

$$
\alpha = \frac{C_x\,U_{\mathrm{eff}}\,\Delta t}{2\max(z_{\mathrm{ref,rel}},\ 5\ \mathrm{m})}, \qquad C_{x,\mathrm{eff}} = \frac{C_x}{\sqrt{1 + (\alpha / \alpha_{\max})^2}} \tag{7.35b}
$$

The canopy heat storage $S_{\mathrm{can}} = c_{\mathrm{sun}}(T_{\mathrm{sun}}^{n+1} - T_{\mathrm{sun}}^n) + c_{\mathrm{sh}}(T_{\mathrm{sh}}^{n+1} - T_{\mathrm{sh}}^n)$ is subtracted from the net surface energy residual when forming the soil heat flux $G_{\mathrm{soil}} = \mathrm{SW}_{\mathrm{abs}} + \mathrm{LW}_\downarrow - \mathrm{LW}_\uparrow - \mathrm{SHF} - \mathrm{LHF} - Q_{\mathrm{melt}} - S_{\mathrm{can}}$. Whenever moisture caps limit canopy liquid interception evaporation ($E_{\mathrm{int}} < E_{\mathrm{int}}^+$), root transpiration ($E_{\mathrm{tr}} < E_{\mathrm{tr}}^+$), soil evaporation ($E_{\mathrm{soil}} < E_{\mathrm{soil}}^+$), or ground snow sublimation ($E_{\mathrm{sn}} < E_{\mathrm{sn}}^+$), the clamped latent enthalpy deficit is redirected conservatively into sensible heat flux $\mathrm{SHF}$, while any residual interception demand met by canopy snow sublimation ($E_{\mathrm{sn,can}}$) accounts for the latent heat of sublimation ($-L_{s0} E_{\mathrm{sn,can}}$ when transitioning from liquid/vapor interception enthalpy $\lambda_{\mathrm{int}} \in \{L_{v0}, L_{s0}\}$):

$$
\Delta \mathrm{SHF} = \lambda_{\mathrm{int}}\big(E_{\mathrm{int}}^+ - E_{\mathrm{int}}\big) - L_{s0} E_{\mathrm{sn,can}} + L_{v0}\big(E_{\mathrm{tr}}^+ - E_{\mathrm{tr}} + E_{\mathrm{soil}}^+ - E_{\mathrm{soil}}\big) + L_{s0}\big(E_{\mathrm{sn}}^+ - E_{\mathrm{sn}}\big) \tag{7.35c}
$$

Raupach (1994) canopy zero-plane displacement $d$, momentum roughness $z_{0m}$, scalar roughness $z_{0h}$, roughness sublayer (RSL) depth $z_{\mathrm{RSL}}$, RSL leaf boundary-layer conductances $(g_{b,\mathrm{sun}}, g_{b,\mathrm{sh}})$, under-canopy aerodynamic resistance $r_{d,\mathrm{uc}}$, and canopy-airspace state $(T_{\mathrm{af}}, q_{\mathrm{af}})$ closing Eq. (7.35) are:

$$
\begin{aligned}
x_R &= \sqrt{7.5\,L_{\mathrm{exp}}}, \qquad d = h_{\mathrm{exp}}\!\left(1 - \frac{1 - e^{-x_R}}{x_R}\right), \qquad \frac{u_*}{U_h} = \min\!\left(\sqrt{0.003 + 0.15\,L_{\mathrm{exp}}},\ 0.30\right), \\
z_{0m} &= \max\!\left[h_{\mathrm{exp}}\frac{1 - e^{-x_R}}{x_R}\exp\!\left(-\frac{\kappa U_h}{u_*} + 0.193\right),\ z_{0,\mathrm{soil}}\right], \qquad z_{0h} = e^{-2} z_{0m}, \qquad z_{\mathrm{RSL}} = \max(2h_{\mathrm{exp}} - d,\ 0), \\
\beta_{\mathrm{RSL}} &= \operatorname{clamp}\!\left(\frac{u_*}{U_h},\ 0.12,\ 0.30\right), \qquad \alpha_{u/2} = \frac{1}{2}\operatorname{clamp}\!\left(\frac{0.20}{2\beta_{\mathrm{RSL}}^2},\ 0.30,\ 1.20\right), \qquad u_{\mathrm{top}} = \min\!\big(\max(u_*/\beta_{\mathrm{RSL}},\ 0.10),\ U_{\mathrm{eff}}\big), \\
g_{b,\mathrm{top}} &= 0.01\sqrt{\frac{u_{\mathrm{top}}}{0.04}}, \qquad g_{b,\mathrm{sun}} = g_{b,\mathrm{top}}\frac{1 - e^{-(k_{db}+\alpha_{u/2})L_{\mathrm{exp}}}}{k_{db} + \alpha_{u/2}}, \qquad g_{b,\mathrm{sh}} = g_{b,\mathrm{top}}\frac{1 - e^{-\alpha_{u/2} L_{\mathrm{exp}}}}{\alpha_{u/2}} - g_{b,\mathrm{sun}}, \\
r_{d,\mathrm{uc}} &= \left[\big((1 - f_v)c_{\mathrm{bare}} + f_v c_{\mathrm{dense}}\big)u_*\right]^{-1}, \qquad T_{\mathrm{af}} = \frac{g_a T_a + g_{h,0}T_{\mathrm{sun}} + g_{h,1}T_{\mathrm{sh}} + g_{h,2}T_{\mathrm{gnd}}}{g_a + g_{h,0} + g_{h,1} + g_{h,2}}, \\
q_{\mathrm{af}} &= \frac{g_a q_v + g_{w,0}q_{\mathrm{sat}}(T_{\mathrm{sun}}) + g_{w,1}q_{\mathrm{sat}}(T_{\mathrm{sh}}) + g_{w,2}h_{\mathrm{gnd}}q_{\mathrm{sat}}(T_{\mathrm{gnd}})}{g_a + g_{w,0} + g_{w,1} + g_{w,2}}
\end{aligned} \tag{7.35d}
$$

Vascular water-transport physiology imposes a root-to-leaf transpiration supply cap $E_{\mathrm{tr},\max}$ on $E_{\mathrm{tr}}$ ($f_{\mathrm{veg}} = 1 - e^{-L_{\mathrm{exp}}}$). During snowmelt, $T_{\mathrm{gnd}}$ is clamped at $273.15\ \mathrm{K}$ with excess energy routed to melt; snowpack exceeding $S_{\max} = 200\ \mathrm{kg\ m^{-2}}$ calves exponentially over $\tau_{\mathrm{calve}} = 60\ \mathrm{d}$ as glacial runoff $R_{\mathrm{glac}}$ (disabled on `SURF_ICESHEET` when `enable_dynamic_icesheet = true`, where ice-sheet dynamics handle marine calving). Coastal river discharge plus glacial calving $R_{\mathrm{coast}}$ and calving latent fusion cooling $Q_{\mathrm{calve}} = L_{f0} R_{\mathrm{glac}}$ routed via `coastal_ocean_idx` diffuse across three wet-cell Voronoi rings ($a_{e,\mathrm{pl}} = 0.10\min(A_{c_0}, A_{c_1})$) and distribute vertically over the upper $0$ to $40\ \mathrm{m}$ ocean column:

$$
\begin{aligned}
E_{\mathrm{tr},\max} &= \frac{1.05}{3600}\,\beta_{\mathrm{opt}}\big[0.60 + 0.35\operatorname{clamp}\!\big(-\ln\max(1 - f_{\mathrm{veg}}, 0.002),\ 0,\ 6.2\big)\big]\ [\mathrm{kg\ m^{-2}\ s^{-1}}], \\
R_{\mathrm{glac}} &= \frac{\max(S'_n - 200,\ 0)\big(1 - e^{-\Delta t / (60\ \mathrm{d})}\big)}{\Delta t}, \qquad Q_{\mathrm{calve},i} = \frac{1}{A_i}\sum_{j \to i} L_{f0} R_{\mathrm{glac},j} A_j, \\
F_{\mathrm{pl},e} &= 0.10\min(A_{c_0}, A_{c_1})(X_{c_0} - X_{c_1}) \quad (3\ \text{rings}), \qquad w_{\mathrm{riv},k} \propto \max\big(\min(z_{\mathrm{bot},k},\ 40\ \mathrm{m}) - z_{\mathrm{top},k},\ 0\big)
\end{aligned} \tag{7.35e}
$$

**Dynamic Root Depth, Organic Peat, 5-Layer Implicit Richards Hydrology, Unconfined Aquifer & Deep Bedrock Conduction**: Across five vertical soil layers ($0.05, 0.15, 0.40, 0.80, 1.60\ \mathrm{m}$), organic peat fraction $f_{\mathrm{org},k} = \operatorname{clamp}(C_{s,k}/(130\,\Delta z_k), 0, 0.85)$ blends mineral loam ($w_{\mathrm{sat}} = 0.43, b = 5.39, K_{\mathrm{sat}} = 7.0\times 10^{-6}\ \mathrm{m\ s^{-1}}$) with organic matter ($w_{\mathrm{sat,org}} = 0.90, b_{\mathrm{org}} = 2.7, K_{\mathrm{sat,org}} = 10^{-4}\ \mathrm{m\ s^{-1}}$; Lawrence & Slater, 2008). Dynamic rooting depth $z_{\mathrm{root}}$, ice-impedance factor $f_{\mathrm{ice}}$ (Swenson et al., 2012; CLM5 Eq. 7.89), top-$0.60\ \mathrm{m}$ soil wetness $S_{\mathrm{top3}}$ combined with aquifer storage to form TOPMODEL saturated-area runoff fraction $f_{\mathrm{sat}}$, and root-channel macropore conductivity enhancement $f_{\mathrm{macro}}$ are:

$$
\begin{aligned}
z_{\mathrm{root}} &= \operatorname{clamp}\!\left(\frac{S_R}{\rho_w(\theta_{\mathrm{fc}} - \theta_{\mathrm{wp}})},\ 0.15,\ 3.0\right)\ [\mathrm{m}], \qquad f_{\mathrm{ice}} = 10^{-6\,w_i/w_{\mathrm{sat},k}}, \\
S_{\mathrm{top3}} &= \frac{\sum_{k=0}^{2}\Delta z_k(w_{\ell,k}+w_{i,k})}{\sum_{k=0}^{2}\Delta z_k w_{\mathrm{sat},k}}, \qquad f_{\mathrm{sat}} = (1 - f_{\mathrm{ice},0}) + f_{\mathrm{ice},0}\!\left[0.70\,S_{\mathrm{top3}}^4 + 0.30\!\left(\frac{W_{\mathrm{aq}}}{W_{\mathrm{aq},\max}}\right)^2\right], \\
f_{\mathrm{macro}} &= \left[1 + 3.5\,\operatorname{clamp}\!\left(\frac{z_{\mathrm{root}} - 0.18}{1.8},\ 0,\ 1\right)\right]\big(1 + 0.60\,f_{\mathrm{org},0}\big), \qquad q_{\mathrm{infil,cap}} = \rho_w f_{\mathrm{ice},0} K_{\mathrm{sat},0} f_{\mathrm{macro}} \left(1 + \frac{\psi_s - \psi_0}{0.5\Delta z_0}\right)
\end{aligned} \tag{7.36}
$$

The organic-peat hydraulic parameter blending and vertically integrated root-zone plant-available water $W_{\mathrm{avail}}$ ($\alpha_{\mathrm{root},k} = \operatorname{clamp}((z_{\mathrm{root}} - z_{\mathrm{top},k})/\Delta z_k, 0, 1)$, wilting point $\theta_{\mathrm{wp},k} = w_{\mathrm{sat},k}(|\psi_s|/150)^{1/b_k}$) follow:

$$
\begin{aligned}
f_{\mathrm{org},k} &= \operatorname{clamp}\!\left(\frac{C_{s,k}}{130\,\Delta z_k},\ 0,\ 0.85\right), \qquad w_{\mathrm{sat},k} = (1 - f_{\mathrm{org},k})\,0.43 + 0.90\,f_{\mathrm{org},k}, \\
b_k &= (1 - f_{\mathrm{org},k})\,5.39 + 2.7\,f_{\mathrm{org},k}, \qquad K_{\mathrm{sat},k} = 7.0\times 10^{-6}\exp\!\left[f_{\mathrm{org},k}\ln\!\left(\frac{10^{-4}}{7.0\times 10^{-6}}\right)\right], \\
W_{\mathrm{avail}} &= \sum_{k=0}^{4}\rho_w\Delta z_k\alpha_{\mathrm{root},k}\max(w_{\ell,k} - \theta_{\mathrm{wp},k},\ 0)
\end{aligned} \tag{7.36b}
$$

Linearized implicit tridiagonal Richards transport uses coarse-grid upstream wetting-front saturation weighting ($s_{\mathrm{int},k} = 0.75\,s_k + 0.25\,s_{k+1}$ for downward flow $s_k > s_{k+1}$) and root-channel preferential macropore percolation $f_{\mathrm{macro},k}$ (Beven & Germann, 1982; Fan et al., 2017) so intense tropical storms recharge deep soil layers, feeding bottom gravitational drainage ($q_{\mathrm{drain}} = K_{\mathrm{bot}}$) into a bounded unconfined groundwater aquifer reservoir $W_{\mathrm{aq}} \in [0, 5000]\ \mathrm{mm}$ (Niu et al., 2007) that releases subsurface baseflow $q_{\mathrm{sub}}$ exponentially at $\tau_{\mathrm{bf}} = 90\ \mathrm{d}$ and returns deep-root capillary moisture $m_{\mathrm{cap}}$ into unsaturated deep soil Layer 4 ($\Delta z_4 = 1.60\ \mathrm{m}$, scaled by unfrozen bottom impedance $f_{\mathrm{ice},4}$, deep-root overlap $\alpha_{\mathrm{root},4}$, and timescale $\tau_{\mathrm{cap}} = 15\ \mathrm{d}$; Nepstad et al., 1994) without creating or destroying mass:

$$
\begin{aligned}
s_{\mathrm{int},k} &= \begin{cases} 0.75\,s_k + 0.25\,s_{k+1}, & s_k > s_{k+1}, \\ 0.50\,(s_k + s_{k+1}), & \text{otherwise}, \end{cases} \qquad f_{\mathrm{macro},k} = 1 + 3.5\,\alpha_{\mathrm{root},k+1}\operatorname{clamp}\!\left(\frac{s_k - s_{\mathrm{fc},k}}{\max(1 - s_{\mathrm{fc},k},\ 0.05)},\ 0,\ 1\right), \\
\frac{\partial \theta_\ell}{\partial t} &= \frac{\partial}{\partial z}\left[f_{\mathrm{ice}} K_{\mathrm{sat},k} f_{\mathrm{macro},k}\, s_{\mathrm{int},k}^{2b_k+3}\left(\frac{\partial \psi(\theta_\ell)}{\partial z} + 1\right)\right] - S_{\mathrm{root}}, \qquad \psi(\theta_\ell) = \psi_s\left(\frac{\theta_\ell}{w_{\mathrm{sat},k}}\right)^{-b_k}, \\
W_{\mathrm{aq,mid}} &= W_{\mathrm{aq}}^n + q_{\mathrm{drain}}\Delta t, \qquad q_{\mathrm{sub}} = \frac{\max(W_{\mathrm{aq,mid}} - W_{\mathrm{aq},\max}, 0) + \min(W_{\mathrm{aq,mid}}, W_{\mathrm{aq},\max})(1 - e^{-f_{\mathrm{ice},4}\Delta t/\tau_{\mathrm{bf}}})}{\Delta t}, \\
W_{\mathrm{aq}}^* &= W_{\mathrm{aq,cap}} - B_{\mathrm{bf}}, \qquad x_{\mathrm{cap}} = f_{\mathrm{ice},4}(0.15 + 0.85\,\alpha_{\mathrm{root},4})\operatorname{clamp}\!\left(\frac{W_{\mathrm{aq}}^*}{400},\ 0,\ 1\right)\frac{\Delta t}{\tau_{\mathrm{cap}}}, \\
m_{\mathrm{cap}} &= \min\!\Big(\rho_w\Delta z_4\max\!\big(\min(\theta_{\mathrm{fc},4}, w_{\mathrm{max},4}) - \theta_{\ell,4}^*,\,0\big)(1 - e^{-x_{\mathrm{cap}}}),\ W_{\mathrm{aq}}^*\Big), \qquad W_{\mathrm{aq}}^{n+1} = W_{\mathrm{aq}}^* - m_{\mathrm{cap}}
\end{aligned} \tag{7.37}
$$

Soil heat conduction conserves layer internal energy $U_k$ across the $0^\circ\mathrm{C}$ zero-curtain phase transition (SCALE-RM Sec. 8.7.1; MATSIRO6 Ch. 10) with peat-blended dry heat capacity $C_{\mathrm{vol},k}$ ($\mathrm{J\ m^{-3}\ K^{-1}}$) and thermal conductivity $\kappa_{s,k}$ ($\mathrm{W\ m^{-1}\ K^{-1}}$), coupled implicitly at the bottom boundary to a $5\ \mathrm{m}$ deep bedrock thermal slab ($C_{\mathrm{deep}} = 1.0\times 10^7\ \mathrm{J\ m^{-2}\ K^{-1}}$, $\kappa_{\mathrm{deep}} = 2.5\ \mathrm{W\ m^{-1}\ K^{-1}}$):

$$
\begin{aligned}
C_{\mathrm{vol},k} &= (1 - f_{\mathrm{org},k})\,1.26\times 10^6 + f_{\mathrm{org},k}\,0.58\times 10^6 + c_\ell\rho_w w_{\ell,k} + c_i\rho_i w_{i,k}, \\
\kappa_{s,k} &= \big[(1 - f_{\mathrm{org},k})\,0.30 + f_{\mathrm{org},k}\,0.05\big]\left[1 + 5.5\tanh\!\left(\frac{w_{\ell,k} + w_{i,k}}{0.25}\right)\right] + 0.8\,w_{i,k}, \\
T_{\mathrm{deep}}^{n+1} &= T_{\mathrm{deep}}^n + \frac{\kappa_{\mathrm{bot}}\,\Delta t / \Delta z_{\mathrm{bot}}}{C_{\mathrm{deep}} + \kappa_{\mathrm{bot}}\,\Delta t / \Delta z_{\mathrm{bot}}}\big(T_{s,4}^{n+1} - T_{\mathrm{deep}}^n\big)
\end{aligned} \tag{7.38}
$$

Prior to the implicit tridiagonal Fourier conduction step, enthalpy-conserving $0^\circ\mathrm{C}$ phase change updates layer liquid and ice water masses $(m_{w,k} = \rho_w w_{\ell,k}, m_{i,k} = \rho_i w_{i,k}, m_{\mathrm{tot},k} = m_{w,k} + m_{i,k})$ from layer internal energy $U_k$ relative to $T_f$:

$$
\begin{aligned}
U_k^n &= C_{\mathrm{vol},k}(T_{s,k}^n - T_f) - L_{f0} m_{i,k}^n, \qquad U_k^* = U_k^n + \delta_{k,0}\frac{\Delta t}{\Delta z_0}G_{\mathrm{soil}}, \\
m_{i,k}^* &= \operatorname{clamp}\!\left(-\frac{U_k^*}{L_{f0}},\ 0,\ m_{\mathrm{tot},k}\right), \qquad m_{w,k}^* = m_{\mathrm{tot},k} - m_{i,k}^*, \qquad T_{s,k}^* = T_f + \frac{U_k^* + L_{f0} m_{i,k}^*}{C_{\mathrm{vol},k}^*}
\end{aligned} \tag{7.38b}
$$

### 7.7 MAML Subgrid Orography & Dynamic Wetlands/Lakes (`src/aoba/maml_land_subgrid.py`)

When `enable_maml_subgrid_topo = true`, `Earth2014` standard deviation $\sigma_{\mathrm{topo}}$ assigns zero-mean elevation offsets $\Delta z_m \in [-1800, 1800]\ \mathrm{m}$ and alternating aspect solar multipliers $s_{\mathrm{sw},m}$ across the $N_{\mathrm{sub}} = N_y N_x$ MAML tiles, applying lapse-rate ($\Gamma_m = 6.5\ \mathrm{K\ km^{-1}}$) and barometric microclimate downscaling (Fiddes & Gruber, 2014):

$$
\begin{aligned}
T_{\mathrm{air},m} &= T_{\mathrm{air}} - \Gamma_m\Delta z_m, \qquad p_{\mathrm{sfc},m} = p_{\mathrm{sfc}}\exp\!\left(-\frac{g\Delta z_m}{R_d T_{\mathrm{air}}}\right), \\
s_{\mathrm{sw},m} &= 1 \pm 0.12\min\!\left(\frac{\sigma_{\mathrm{topo}}}{400},\ 1\right), \qquad \sum_{m=1}^{N_{\mathrm{sub}}}\Delta z_m = 0
\end{aligned} \tag{7.39}
$$

Subgrid microclimate downscaling conserves relative humidity across elevation quantiles, scales lowest atmospheric model level pressure $p_{1,m}$ by the exact surface barometric ratio to preserve the hydrostatic Exner ratio on steep slopes, renormalizes direct shortwave radiation to preserve the exact host-cell mean, and assigns valley-to-ridge TOPMODEL pooling weights $w_{\mathrm{val},m}$ from normalized tile quantile $q_m$:

$$
\begin{aligned}
q_{v,m} &= \operatorname{clamp}\!\left(\frac{q_v}{q_{\mathrm{sat}}(T_{\mathrm{air}}, p_{\mathrm{sfc}})},\ 0,\ 1\right)q_{\mathrm{sat}}(T_{\mathrm{air},m}, p_{\mathrm{sfc},m}), \qquad p_{1,m} = p_1\frac{p_{\mathrm{sfc},m}}{p_{\mathrm{sfc}}}, \\
I_{\mathrm{dir},m} &= I_{\mathrm{dir}}\,s_{\mathrm{sw},m}\,\frac{\sum_{j=1}^{N_{\mathrm{sub}}} I_{\mathrm{dir},j}}{\sum_{j=1}^{N_{\mathrm{sub}}} I_{\mathrm{dir},j}\,s_{\mathrm{sw},j}}, \qquad w_{\mathrm{val},m} = \operatorname{clamp}(1 - 0.55\,q_m,\ 0.4,\ 1.8)
\end{aligned} \tag{7.39b}
$$

When `enable_maml_wetlands_lakes = true`, dynamic inundated fraction $f_{\mathrm{wet}} \in [0, 0.85]$ relaxes exponentially ($\tau_{\mathrm{wet}} = 10\ \mathrm{d}$) toward a TOPMODEL (Beven & Kirkby, 1979) target combining topographic flatness $f_{\mathrm{flat}}$, valley weight $w_{\mathrm{val}}$, thaw factor $f_{\mathrm{thaw}}$, soil saturation excess, river overbank flooding $f_{\mathrm{flood}}$, and non-cropland exclusion $(1 - f_{\mathrm{crop},m})$:

$$
\begin{aligned}
f_{\mathrm{flat}} &= \left(1 + \frac{\sigma_{\mathrm{topo}}}{80}\right)^{-1}, \qquad f_{\mathrm{flood}} = 0.35\,\frac{Q_{\mathrm{riv}}}{Q_{\mathrm{riv}} + 4000}, \\
f_{\mathrm{thaw}} &= \operatorname{clamp}\!\left(\frac{T_{s,0} - 270.15}{5.0},\ 0.15,\ 1.0\right), \\
f_{\mathrm{wet,tgt}} &= \operatorname{clamp}\!\left(f_{\mathrm{flat}}\,w_{\mathrm{val}}\,f_{\mathrm{thaw}}\,(1 - f_{\mathrm{crop},m})\left(\left[\frac{\max(s_0 - 0.58,\ 0)}{0.42}\right]^{1.6} + f_{\mathrm{flood}}\right),\ 0,\ 0.85\right)
\end{aligned} \tag{7.40}
$$

Over inundated land wetland tiles when surface evaporation is positive ($E > 0$), open-water evaporation enhancement $\Delta E_{\mathrm{wet}}$ augments surface evaporation and latent heat flux while conserving mass and latent enthalpy by deducting the water and cooling from topsoil Layer 0 ($w_{\ell,0}, W_{\mathrm{root}}, T_{s,0}$):

$$
\begin{aligned}
\Delta E_{\mathrm{wet}} &= \min\!\left(0.35\,f_{\mathrm{wet}}\max(E, 0),\ \frac{\rho_w\Delta z_0}{\Delta t}\max(w_{\ell,0} - 0.02,\ 0)\right), \\
E' &= E + \Delta E_{\mathrm{wet}}, \qquad \mathrm{LHF}' = \mathrm{LHF} + L_{v0}\Delta E_{\mathrm{wet}}, \qquad \Delta T_{s,0} = -\frac{L_{v0}\Delta E_{\mathrm{wet}}\Delta t}{C_{\mathrm{vol},0}\Delta z_0}
\end{aligned} \tag{7.40b}
$$

### 7.8 Coupled Terrestrial Carbon–Nitrogen Cycle, 5-Layer Permafrost C/N & MAML SPITFIRE Wildfire (`src/aoba/land_carbon.py`)

Six carbon pools (leaf $C_l$, wood $C_w$, fine root $C_r$, fast litter $C_{lf}$, slow litter $C_{ls}$, five-layer soil $C_{s,0..4}$, plus harvested wood products $C_{\mathrm{wp}}$ under LULCC) and seven nitrogen pools (organic $N_l, N_w, N_r, N_{lf}, N_{ls}, N_{s,0..4}$ plus mineral $N_{\min}$) advance conservatively with Neumaier/Kahan summation. When Priority-Flood fluvial carbon transport to marine biogeochemistry is active ($f_{\mathrm{fluv}} = 0.02$), heterotrophic respiration $R_h$ partitions into atmospheric CO<sub>2</sub> emission $R_{h,\mathrm{atm}} = (1 - f_{\mathrm{fluv}})R_h$ and fluvial lateral export $F_{C,\mathrm{riv}} = f_{\mathrm{fluv}} R_h$, while LULCC clearing, wood-product decay, and crop harvest flux $F_{\mathrm{LULCC,C}}$ and synthetic fertilizer plus anthropogenic N deposition $(F_{\mathrm{fert}} + D_{N,\mathrm{anthro}})$ enter the coupled budgets without double counting:

$$
\begin{aligned}
R_{h,\mathrm{atm}} &= (1 - f_{\mathrm{fluv}})R_h, \qquad F_{C,\mathrm{riv}} = f_{\mathrm{fluv}} R_h, \qquad \mathrm{NBP}_{\mathrm{atm}} = \mathrm{GPP} - R_{a,\mathrm{eff}} - R_{h,\mathrm{atm}} - F_{\mathrm{fire,C}} - F_{\mathrm{LULCC,C}}, \\
\frac{dC_{\mathrm{tot}}}{dt} &= \mathrm{NBP}_{\mathrm{atm}} - F_{C,\mathrm{riv}} = \mathrm{GPP} - R_{a,\mathrm{eff}} - R_h - F_{\mathrm{fire,C}} - F_{\mathrm{LULCC,C}}, \\
\frac{dN_{\mathrm{tot}}}{dt} &= F_{\mathrm{dep}} + D_{N,\mathrm{anthro}} + F_{\mathrm{fert}} + F_{\mathrm{BNF}} - F_{\mathrm{leach}} - F_{\mathrm{denit}} - F_{\mathrm{fire,N}}
\end{aligned} \tag{7.41}
$$

1. **Autotrophic respiration & functional-balance dynamic allocation**: Combines leaf respiration, $Q_{10}=2.0$ maintenance respiration over active sapwood biomass ($C_{\mathrm{sap}} = \min[C_w,\ (0.045\,L_{\mathrm{eff}} + 0.015)\max(h_c,\ 0.5)]$, $r_{\mathrm{sap}} = 0.022\ \mathrm{yr^{-1}}$) and fine roots ($0.14\ \mathrm{yr^{-1}}$), and $20\%$ growth respiration (Clark et al., 2011). Height- and xylogenesis-dependent baseline wood allocation $f_{w0}$, structural allometric wood thinning cap ($1.12 \times 0.16$, 45-day relaxation into slow woody litter), and nitrogen-responsive fine-root functional balance (Stocker & Prentice, 2024) shift carbon into roots under N scarcity ($\phi_N < 1$):

$$
\begin{aligned}
f_{w0} &= f_{\mathrm{xylo}}(T_{s,0})\left(0.08 + 0.30\,\frac{h_c}{h_c + 3.5}\right), \qquad f_{\mathrm{xylo}}(T_{s,0}) = \sigma\!\left(\frac{T_{s,0} - 278.15}{2.0}\right), \\
C_{\mathrm{sap}} &= \min\!\big[C_w,\ (0.045\,L_{\mathrm{eff}} + 0.015)\max(h_c,\ 0.5)\big], \qquad C_{w,\mathrm{cap}} = (1.12 \times 0.16)\,\frac{h_c}{h_c + 1.5}\,h_c^{1.30}, \\
f_{\mathrm{root}} &= \operatorname{clamp}\!\big(0.45(1 - f_{w0}) + 0.35(1 - \phi_N) + 0.24(1 - f_{\mathrm{moist,root}}),\ 0.15,\ 0.72\big)
\end{aligned} \tag{7.42}
$$

Allocation closure across wood and foliage, drought-modulated wood turnover $\tau_{w,\mathrm{eff}}$, and post-uptake physiological C:N overflow ceilings ($75$ leaf, $80$ fine root, $375$ wood) routing carbon exceeding tissue N capacity into autotrophic respiration $R_{a,\mathrm{eff}}$ are given by:

$$
\begin{aligned}
f_{\mathrm{wood}} &= (1 - f_{\mathrm{root}})\,\frac{f_{w0}}{\max(1 - 0.45(1 - f_{w0}),\ 0.10)}, \qquad f_{\mathrm{leaf}} = 1 - f_{\mathrm{root}} - f_{\mathrm{wood}}, \\
\tau_{w,\mathrm{eff}} &= 40\,(0.55 + 0.45\,f_{\mathrm{moist,root}})\ [\mathrm{yr}], \qquad \tau_{\mathrm{leaf,eff}} = \tau_{\mathrm{leaf},0}\big[1 + 0.80(1 - \phi_N)\big], \\
\Delta C_{\mathrm{ovf},k} &= \max\!\big(f_k\,\mathrm{NPP}_+\Delta t - \max(\mathrm{CN}_{\max,k}(N_k + \Delta N_k) - C_k,\ 0),\ 0\big) \quad (k\in\{l, r, w\}), \qquad R_{a,\mathrm{eff}}' = R_{a,\mathrm{eff}} + \frac{1}{\Delta t}\sum_{k\in\{l,r,w\}}\Delta C_{\mathrm{ovf},k}
\end{aligned} \tag{7.42b}
$$

2. **Stocker & Prentice (2024) CN-Model & FUN/Houlton BNF**: Optimal foliar N demand follows Dong et al. (2022) from per-leaf-area $v_{c25,\mathrm{leaf}} = \operatorname{clamp}(V_{c\max 25,\mathrm{tot}} / \max(L, 0.25),\ 5,\ 200)$ and emergent leaf mass per area $\mathrm{LMA}$ ($\mathrm{CN}_{l,\mathrm{opt}} = \operatorname{clamp}(\mathrm{LMA}/N_{\mathrm{area,opt}}, 15, 65)$; target root $45$, wood $250$, soil $15$). After internal resorption ($50\%$ leaf, $25\%$ root), soil $N_{\min}$ uptake combines transpiration mass flow $u_{\mathrm{mass}}$ and fine-root diffusion $u_{\mathrm{diff}}$:

$$
\begin{aligned}
\mathrm{LMA} &= 0.045 + 0.055\,f_{\mathrm{evg}} + 0.025\,f_{\mathrm{cold}} + 0.035(1 - \phi_N) + 0.018\,f_{\mathrm{C4}}(1 - f_{\mathrm{moist,root}})\ [\mathrm{kg\ C\ m^{-2}}], \\
v_{c25,\mathrm{leaf}} &= \operatorname{clamp}\!\left(\frac{V_{c\max 25,\mathrm{tot}}}{\max(L,\ 0.25)},\ 5,\ 200\right), \qquad N_{\mathrm{area,opt}} = 1.76\times 10^{-5}\,v_{c25,\mathrm{leaf}} + 0.016\,\mathrm{LMA}, \\
u_{\mathrm{mass}} &= \Big[1 - \exp\!\left(-\frac{E_{\mathrm{tr}}\Delta t}{W_{\mathrm{root,col}}}\right)\Big]N_{\min}, \\
k_{\mathrm{diff}} &= 180.0\,f_{\mathrm{moist}}\,f_{\mathrm{freeze}}\,\frac{C_r}{C_r + 0.25}, \qquad u_{\mathrm{diff}} = \big(1 - e^{-k_{\mathrm{diff}}\Delta t_{\mathrm{yr}}}\big)(N_{\min} - u_{\mathrm{mass}})
\end{aligned} \tag{7.43}
$$

Gross nitrogen demand $D_{N,\mathrm{gross}}$ sums daytime new-growth demand $D_{N,\mathrm{new}}$ and continuous 24 h stoichiometric organ-deficit refill over $\tau_{\mathrm{def}} = 60\ \mathrm{d}$, yielding net soil and fixation demand $D_{N,\mathrm{net}} = \max(D_{N,\mathrm{gross}} - N_{\mathrm{retrans}}, 0)$ and soil uptake $u_{\mathrm{soil}} = \min(D_{N,\mathrm{net}}, u_{\mathrm{mass}} + u_{\mathrm{diff}})$:

$$
\begin{aligned}
f_{\mathrm{upt}} &= 1 - e^{-\Delta t / (60\ \mathrm{d})}, \\
w_{N,l} &= \mathrm{NPP}_+\frac{f_{\mathrm{leaf}}}{\mathrm{CN}_{l,\mathrm{opt}}} + f_{\mathrm{upt}}\max\!\left(\frac{C_l}{\mathrm{CN}_{l,\mathrm{opt}}} - N_l,\ 0\right), \qquad w_{N,r} = \mathrm{NPP}_+\frac{f_{\mathrm{root}}}{45} + f_{\mathrm{upt}}\max\!\left(\frac{C_r}{45} - N_r,\ 0\right), \\
w_{N,w} &= \mathrm{NPP}_+\frac{f_{\mathrm{wood}}}{250} + f_{\mathrm{upt}}\max\!\left(\frac{C_w}{250} - N_w,\ 0\right), \qquad D_{N,\mathrm{gross}} = w_{N,l} + w_{N,r} + w_{N,w}, \\
D_{N,\mathrm{new}} &= \mathrm{NPP}_+\!\left(\frac{f_{\mathrm{leaf}}}{\mathrm{CN}_{l,\mathrm{opt}}} + \frac{f_{\mathrm{root}}}{45} + \frac{f_{\mathrm{wood}}}{250}\right), \qquad u_{\mathrm{soil}} = \min\!\big(\max(D_{N,\mathrm{gross}} - N_{\mathrm{retrans}}, 0),\ u_{\mathrm{mass}} + u_{\mathrm{diff}}\big)
\end{aligned} \tag{7.43b}
$$

Remaining demand invests up to $8.5\%$ of positive NPP, attenuated by available mineral nitrogen ($K_{\mathrm{BNF}} = 0.005\ \mathrm{kg\ N\ m^{-2}}$), into symbiotic BNF at the Houlton et al. (2008) and Fisher et al. (2010, FUN Eq. 6) temperature-dependent carbon cost ($\mathrm{BNF\_COST\_S} = 10.0$, minimum cost floor $6.2\ \mathrm{kg\ C / kg\ N}$ around $25.15^\circ\mathrm{C}$, added to $R_{a,\mathrm{eff}}$). Both $\phi_N^{\mathrm{inst}}$ and the 15-day EMA $\phi_N$ update only during active daytime growth ($\mathrm{pos\_in} = \max(\mathrm{NPP}\cdot\Delta t, 0) > 10^{-8}\ \mathrm{kg\ C\ m^{-2}}$ and $D_{N,\mathrm{new}} > 10^{-12}\ \mathrm{kg\ N\ m^{-2}}$), holding $\phi_N$ frozen at night and during winter dormancy so evergreen conifers are not penalized by zero-growth steps:

$$
\begin{aligned}
\mathrm{cost}_{\mathrm{BNF}}(T_C) &= \max\!\left(6.2,\ 10.0\,\exp\!\left(-\left[-3.62 + 0.27\,T_C\left(1 - \frac{T_C}{50.30}\right)\right]\right)\right), \\
C_{\mathrm{BNF,cap}} &= \frac{0.085\,\mathrm{pos\_in}}{1 + N_{\min,\mathrm{avail}} / 0.005}, \qquad \mathrm{BNF}_{\mathrm{sym}} = \min\!\big(D_{N,\mathrm{rem}},\ C_{\mathrm{BNF,cap}} / \mathrm{cost}_{\mathrm{BNF}}(T_C)\big), \\
\phi_{\mathrm{CN}} &= \operatorname{clamp}\!\left(\frac{\mathrm{CN}_{l,\mathrm{opt}}}{\max(C_l / N_l,\ 15.0)},\ 0.20,\ 1.0\right), \qquad \phi_N^{\mathrm{inst}} = \operatorname{clamp}\!\left(0.70\operatorname{clamp}\!\left(\frac{N_{\mathrm{retrans}} + u_{\mathrm{soil}} + \mathrm{BNF}_{\mathrm{sym}}}{D_{N,\mathrm{new}}},\ 0,\ 1\right) + 0.30\,\phi_{\mathrm{CN}},\ 0.15,\ 1.0\right), \\
\phi_N^{n+1} &= \begin{cases} (1 - \alpha_\phi)\phi_N^n + \alpha_\phi\phi_N^{\mathrm{inst}}, & \mathrm{pos\_in} > 10^{-8}\ \mathrm{kg\ C\ m^{-2}}\ \text{and}\ D_{N,\mathrm{new}} > 10^{-12}\ \mathrm{kg\ N\ m^{-2}}, \\ \phi_N^n, & \text{otherwise} \end{cases}
\end{aligned} \tag{7.44}
$$

The 15-day EMA nitrogen sufficiency $\phi_N$ scales daily acclimated photosynthetic and respiratory capacities $(V_{c\max 25}, J_{\max 25}, V_{p\max 25}, R_{d 25})$ by $0.48 + 0.52\operatorname{clamp}(\phi_N, 0.15, 1.0)$ (Eq. 7.11b) and feeds back into Eqs. (7.29), (7.31), and (7.42). During spring or wet-season leaf flush ($C_l < \mathrm{LMA}_{\mathrm{eff}}\,L$, with $\mathrm{LMA}_{\mathrm{eff}} = 0.045 + 0.055\,f_{\mathrm{evg}}$), non-structural carbohydrates and nitrogen remobilize conservatively from fine-root storage ($C_r \to C_l$, $N_r \to N_l$) at daily rate bounded by $0.045(1 - e^{-\Delta t / 1\ \mathrm{d}})C_r$. Conversely, when phenological senescence lowers $L$ such that $C_l' > 1.10\,\mathrm{LMA}_{\mathrm{eff}}\,L$, excess leaf carbon sheds into fast litter $C_{lf}$ over $\tau_{\mathrm{shed}} = 15\ \mathrm{d}$ with proportional foliar nitrogen resorption ($f_{\mathrm{ret},l} = 0.50$ into $N_r$ and $1 - f_{\mathrm{ret},l}$ into $N_{lf}$), while sapling wood support ($0.024\,f_{\mathrm{crown},h}$) and leaf carbon impose downward-only caps on $h_c$ and $L$ with seedling establishment floor $\min(L, 0.22)$:

$$
\begin{aligned}
\Delta C_{\mathrm{flush}} &= \min\!\Big[\big(1 - e^{-\Delta t / \tau_{\mathrm{shed}}}\big)\max\!\big(\mathrm{LMA}_{\mathrm{eff}}\,L - C_l,\ 0\big),\ 0.045\big(1 - e^{-\Delta t / 1\ \mathrm{d}}\big)C_r\Big], \\
\Delta N_{\mathrm{flush}} &= \min\!\left(\frac{\Delta C_{\mathrm{flush}}}{30.0},\ 0.50\,N_r\right), \qquad C_l' = C_l + \Delta C_{\mathrm{flush}}, \\
\Delta C_{\mathrm{shed}} &= \big(1 - e^{-\Delta t / \tau_{\mathrm{shed}}}\big)\max\!\big(C_l' - 1.10\,\mathrm{LMA}_{\mathrm{eff}}\,L,\ 0\big), \qquad f_{\mathrm{crown},h} = \frac{h_c}{h_c + 1.5}, \qquad C_{w,\mathrm{cap}} = 1.12\times 0.16\,f_{\mathrm{crown},h}\,h_c^{1.30}, \\
\Delta C_{w,\mathrm{die}} &= \big(1 - e^{-\Delta t / 45\ \mathrm{d}}\big)\max\!\big(C_w - C_{w,\mathrm{cap}},\ 0\big), \qquad h_{\mathrm{tgt}} = \min\!\left(h_c,\ h_{\mathrm{herb}}(L) + \left[\frac{C_w - \Delta C_{w,\mathrm{die}}}{0.024\,f_{\mathrm{crown},h}}\right]^{1/1.30}\right), \\
\Delta N_{\mathrm{shed}} &= \frac{\Delta C_{\mathrm{shed}}}{C_l'}N_l', \qquad C_l'' = C_l' - \Delta C_{\mathrm{shed}}, \qquad L_{\mathrm{tgt}} = \min\!\left(L,\ \max\!\left[\operatorname{clamp}\!\left(\frac{C_l''}{\mathrm{LMA}_{\mathrm{eff}}},\ 0,\ 8\right),\ \min(L,\ 0.22)\right]\right)
\end{aligned} \tag{7.44b}
$$

Whenever fine-root reserves are depleted ($C_r < 8\times 10^{-3}\ \mathrm{kg\ C\ m^{-2}}$) while $L > 10^{-3}$, pioneer seedling germination unlocks $\Delta C_{\mathrm{germ}}$ from fast litter $C_{lf}$ (if $C_{lf} > 2\times 10^{-3}$) or topsoil $C_{s,0}$ (otherwise, if $C_{s,0} > 2\times 10^{-3}$), splitting carbon and proportional nitrogen evenly ($50\%/50\%$) into $(C_l, C_r)$ and $(N_l, N_r)$:

$$
\begin{aligned}
\Delta C_{lf,\mathrm{germ}} &= \mathbb{I}_{C_r < 8\times 10^{-3}}\mathbb{I}_{L > 10^{-3}}\mathbb{I}_{C_{lf} > 2\times 10^{-3}}\min(10^{-3},\ 0.25\,C_{lf}), \\
\Delta C_{s0,\mathrm{germ}} &= \mathbb{I}_{C_r < 8\times 10^{-3}}\mathbb{I}_{L > 10^{-3}}\mathbb{I}_{C_{lf} \le 2\times 10^{-3}}\mathbb{I}_{C_{s,0} > 2\times 10^{-3}}\min(10^{-3},\ 0.25\,C_{s,0}), \\
\Delta C_{\mathrm{germ}} &= \Delta C_{lf,\mathrm{germ}} + \Delta C_{s0,\mathrm{germ}}, \qquad \Delta N_{\mathrm{germ}} = \frac{\Delta C_{lf,\mathrm{germ}}}{C_{lf}}N_{lf} + \frac{\Delta C_{s0,\mathrm{germ}}}{C_{s,0}}N_{s,0}
\end{aligned} \tag{7.44c}
$$

3. **Five-layer permafrost soil C/N (Koven et al., 2013)**: Soil organic pools across layers $k\in\{0..4\}$ receive humified litter ($70\%$ into Layer 0, $30\%$ into Layer 1; humification fractions $0.14$ fast, $0.18$ slow) and decay exponentially with $Q_{10}=2.0$ temperature response ($\tau_{s,0} = 35\ \mathrm{yr}$), depth attenuation $\exp(-z_{\mathrm{mid},k}/0.50\ \mathrm{m})$, moisture sine factor $f_{\mathrm{moist},k}$, frozen-soil permafrost suppression ($0.05$), and conservative vertical cryoturbation ($D_{\mathrm{cryo}} = 5.0\times 10^{-4}\ \mathrm{m^2\ yr^{-1}}$, capped at $25\%$ of adjacent layer stock per step):

$$
\begin{aligned}
f_{\mathrm{moist},k} &= \operatorname{clamp}\!\big(0.15 + 0.85\sin(\pi\operatorname{clamp}(s_k, 0, 0.95)),\ 0.10,\ 1.0\big), \qquad f_{\mathrm{frz},k} = 1 - 0.95\,\frac{w_{i,k}}{w_{\ell,k} + w_{i,k}}, \\
E_{\mathrm{soil},k} &= 2^{(T_{s,k} - 298.15)/10}\,f_{\mathrm{moist},k}\,f_{\mathrm{frz},k}, \qquad k_{\mathrm{dec},k} = -\operatorname{expm1}\!\left(-\frac{\Delta t_{\mathrm{yr}}}{35\ \mathrm{yr}}\,e^{-z_{\mathrm{mid},k}/0.50\ \mathrm{m}}\,E_{\mathrm{soil},k}\right), \\
F_{\mathrm{cryo},k+\frac{1}{2}} &= \operatorname{clamp}\!\left(-D_{\mathrm{cryo}}\Delta t_{\mathrm{yr}}\frac{(X_{s,k+1}/\Delta z_{k+1}) - (X_{s,k}/\Delta z_k)}{\frac{1}{2}(\Delta z_k + \Delta z_{k+1})},\ -0.25\min(X_{s,k}, X_{s,k+1}),\ 0.25\min(X_{s,k}, X_{s,k+1})\right)
\end{aligned} \tag{7.44d}
$$

Asymbiotic free-living BNF ($4.5\times 10^{-4}\ \mathrm{kg\ N\ m^{-2}\ yr^{-1}}$ at $25^\circ\mathrm{C}$), litter mineralization and immobilization (targeting $\mathrm{CN}_{\mathrm{soil}} = 15$), wet leaching ($k_{\mathrm{leach},0} = 0.22\ \mathrm{yr^{-1}}$ when $s_0 > 0.35$), and anaerobic denitrification ($k_{\mathrm{denit},0} = 0.28\ \mathrm{yr^{-1}}$ when $s_0 > 0.65$) close the $N_{\min}$ budget:

$$
\begin{aligned}
\mathrm{BNF}_{\mathrm{asym}} &= 4.5\times 10^{-4}\,\Delta t_{\mathrm{yr}}\,\min\!\left(\frac{10.0}{\mathrm{cost}_{\mathrm{BNF}}(T_C)},\ 1.0\right)f_{\mathrm{moist},0} f_{\mathrm{frz},0}, \\
N_{\mathrm{immob}} &= \min\!\left(\max\!\left(\frac{C_{\mathrm{humif}}}{15} - N_{\mathrm{lit,rel}},\ 0\right),\ 0.5\,N_{\min,\mathrm{post}}\right), \qquad N_{\min,\mathrm{lit}} = N_{\mathrm{lit,rel}} - \min\!\left(\frac{C_{\mathrm{humif}}}{15},\ N_{\mathrm{lit,rel}} + N_{\mathrm{immob}}\right), \\
k_{\mathrm{leach}} &= 0.22\,\operatorname{clamp}\!\left(\frac{s_0 - 0.35}{0.65},\ 0,\ 1\right)f_{\mathrm{frz},0}, \qquad k_{\mathrm{denit}} = 0.28\,\operatorname{clamp}\!\left(\frac{s_0 - 0.65}{0.35},\ 0,\ 1\right)2^{(T_{s,0}-298.15)/10} f_{\mathrm{frz},0}
\end{aligned} \tag{7.44e}
$$

4. **Process-based MAML SPITFIRE wildfire (Thonicke et al., 2010; Pfeiffer et al., 2013; Rothermel, 1972; Byram, 1959; Van Wagner, 1973)**: Accumulates Nesterov dryness index $\mathrm{DI}$ with $\Delta t$-invariant exponential rainfall damping into fire danger index $\mathrm{FDI}$, partitions the fuel bed into 1-hour fine litter plus dry-cured $\mathrm{C}_4$ herbaceous fuel ($c_{1\mathrm{h}} = c_{\mathrm{lit,fast}} + f_{\mathrm{cure}} f_{\mathrm{C4}} c_{\mathrm{leaf}}$, $f_{\mathrm{cure}} = \operatorname{clamp}(0.25 + 0.75\,\mathrm{FDI},\ 0.25,\ 1.0)$) versus 100-hour coarse woody litter ($c_{100\mathrm{h}} = c_{\mathrm{lit,slow}}$), applies cropland fire-suppression attenuation $f_{\mathrm{supp}} = 1 - 0.80\,f_{\mathrm{crop}}$, and evaluates forward spread rate $R_f$, elliptical area $A_{\mathrm{fire}}$, Byram fireline intensity $I_B$ ($50\ \mathrm{kW\ m^{-1}}$ self-extinction), Van Wagner scorch height $\mathrm{SH}$, and allometric bark thickness $d_{\mathrm{bark}}$:

$$
\begin{aligned}
\mathrm{FDI} &= 1 - \exp(-3\times 10^{-4}\,\mathrm{DI}), \qquad f_{\mathrm{supp}} = 1 - 0.80\,f_{\mathrm{crop}}, \qquad R_f = f_{\mathrm{supp}}\,\operatorname{clamp}\!\big(R_{\mathrm{base}}\,\eta_M\,(1 + \phi_w + \phi_s)\,f_{\mathrm{fuel}},\ 0,\ 60\big), \\
A_{\mathrm{fire}} &= \frac{\pi}{4 L_B}\big[(R_f + R_b)\,t_{\mathrm{fire}}\big]^2, \qquad F_c = 2.0\big(0.80\,c_{1\mathrm{h}} + 0.35\,\eta_{M,100\mathrm{h}}\,c_{100\mathrm{h}}\big), \\
I_B &= 18000\,F_c\,\frac{R_f}{60}\ [\mathrm{kW\ m^{-1}}], \qquad \mathrm{SH} = 0.11\,I_B^{2/3}\ [\mathrm{m}], \qquad d_{\mathrm{bark}} = 0.8 + 1.8\left(\frac{h_c}{10}\right)^{0.6}\ [\mathrm{cm}]
\end{aligned} \tag{7.45}
$$

The underlying Nesterov dryness update, Rothermel cubic fuel-moisture damping $(\eta_M, \eta_{M,100\mathrm{h}})$, canopy-sheltered wind $u_{\mathrm{fwd}}$, wind-ellipse length-to-breadth ratio $L_B$, fire duration $t_{\mathrm{fire}}$, and combined crown-scorch and cambial-heating tree mortality $p_{\mathrm{mort}}$ are given by:

$$
\begin{aligned}
\mathrm{DI}^{n+1} &= \mathbb{I}_{f_{\mathrm{snow}} \le 0.20}\,\operatorname{clamp}\!\left(\mathrm{DI}^n e^{-P_{\mathrm{step}}/1.5} + \mathbb{I}_{P_{\mathrm{day}} \le 3.0}\max(T_C, 0)\operatorname{clamp}\!\left(\frac{D}{160}, 0, 35\right)\frac{\Delta t}{86400},\ 0,\ 5000\right), \\
s_{\mathrm{sub}} &= 0.40\,s_1 + 0.35\,s_2 + 0.25\,s_3, \qquad f_{\mathrm{can,hum}} = \operatorname{clamp}(f_{\mathrm{evg}}, 0, 1)\big(1 - \operatorname{clamp}(f_{\mathrm{C4}}, 0, 1)\big)\operatorname{clamp}\!\left(\frac{h_c - 9}{9},\ 0,\ 1\right), \\
s_{\mathrm{eff,1h}} &= \operatorname{clamp}(0.30\,s_0 + 0.55\,s_{\mathrm{sub}}\,f_{\mathrm{can,hum}},\ 0,\ 0.95), \qquad s_{\mathrm{eff,100h}} = \operatorname{clamp}(0.55\,s_0 + 0.40\,s_{\mathrm{sub}}\,f_{\mathrm{can,hum}},\ 0,\ 0.95), \\
r_{M,1\mathrm{h}} &= \operatorname{clamp}\!\big(1 - \mathrm{FDI}(1 - s_{\mathrm{eff,1h}}),\ 0.04,\ 1\big), \qquad r_{M,100\mathrm{h}} = \operatorname{clamp}\!\big(1 - 0.72\,\mathrm{FDI}(1 - s_{\mathrm{eff,100h}}),\ 0.08,\ 1\big), \\
\eta_M(r_M) &= \operatorname{clamp}\!\big(1 - 2.59 r_M + 5.11 r_M^2 - 3.52 r_M^3,\ 0,\ 1\big), \qquad u_{\mathrm{fwd}} = u_{10}\big[1 - 0.45\tanh(h_c / 8)\big], \\
L_B &= 1 + 8.729\big(1 - e^{-0.03 u_{\mathrm{fwd}}}\big)^{2.155}, \qquad t_{\mathrm{fire}} = \frac{720}{1 + 240\,e^{-11.06\,\mathrm{FDI}}}\ [\mathrm{min}], \\
f_{ck} &= \operatorname{clamp}\!\left(\frac{\mathrm{SH} - 0.35 h_c}{\max(0.65 h_c, 0.5)},\ 0,\ 1\right), \qquad p_{\mathrm{crown}} = 0.85 f_{ck}^3, \qquad p_{\mathrm{camb}} = \operatorname{clamp}\!\left(\frac{(1.5 + 0.002 I_B)/(2.9 d_{\mathrm{bark}}^2) - 0.22}{1.78},\ 0,\ 1\right), \\
p_{\mathrm{mort}} &= 1 - (1 - p_{\mathrm{crown}})(1 - p_{\mathrm{camb}})
\end{aligned} \tag{7.45c}
$$

Cloud-to-ground lightning $F_{\mathrm{CG}}$ (blended 50/50 with the parent-cell mean and a 7-day dry-lightning holdover EMA, attenuated by $1 - 0.85\,f_{\mathrm{crop}}$ under LULCC, with ignition efficiency $\eta_{\mathrm{ig}} = 0.008$ and peak rate cap $0.45\ \mathrm{yr^{-1}}$) advances Kahan-compensated discrete MAML patch burn-hazard accumulators $H_{\mathrm{fire},m}$, triggers $+0.25$ 2D neighbor ember spotting when $d_{\mathrm{major}} = (R_f + R_b)t_{\mathrm{fire}} \ge 0.40\,\Delta x_{\mathrm{CRM}}$ and $\mathrm{FDI} > 0.25$, emits pyrogenic C, BC/OC smoke, and volatilized N ($55\%$ volatilized, $45\%$ returned to $N_{\min}$ as ash), and resets burnt-patch EEO $\mathrm{LAI}$ and $h_c$:

$$
\begin{aligned}
r_{\mathrm{burn}} &= \min\!\Big(\eta_{\mathrm{ig}} F_{\mathrm{CG,eff}}\,\mathrm{FDI}\,A_{\mathrm{fire}} f_{\mathrm{supp}},\ \frac{0.45}{\mathrm{yr}}\Big)\mathbb{I}_{I_B \ge 50}, \qquad p_{\mathrm{burn}} = -\operatorname{expm1}(-r_{\mathrm{burn}}\Delta t), \\
H_{\mathrm{fire},m}^* &= H_{\mathrm{fire},m}^n + p_{\mathrm{burn},m} + 0.25\,\mathbb{I}_{\mathrm{unburnt},m}\,\mathbb{I}_{\mathrm{nb,reach},m}\,\mathbb{I}_{\mathrm{FDI} > 0.25}, \\
L_{\mathrm{burnt}} &= L\Big[1 - \operatorname{clamp}\!\big(f_{\mathrm{burn}}(0.35 + 0.55\,p_{\mathrm{mort}}),\ 0,\ 0.92\big)\Big], \qquad h_{c,\mathrm{burnt}} = \max\!\Big(h_c\big[1 - \operatorname{clamp}(0.65\,f_{\mathrm{burn}}\,p_{\mathrm{mort}},\ 0,\ 0.85)\big],\ 0.10\Big)
\end{aligned} \tag{7.45d}
$$

When anthropogenic land-use and land-cover change (`enable_lulcc = true`) is active, deforestation clears woody biomass $C_w$ on the newly converted fraction $f_{\mathrm{clear}}$ and above the managed wood ceiling $C_{\mathrm{cap}}$ into immediate atmospheric emission ($35\%$), a wood-product pool ($45\%$, $\tau_{\mathrm{wp}} = 15\ \mathrm{yr}$), and slow litter ($20\%$), while conserving woody and harvested nitrogen without artificial loss and adding anthropogenic reactive N deposition $D_{N,\mathrm{anthro}}$ (`enable_anthro_ndep = true`) plus synthetic fertilizer $F_{\mathrm{fert}}$ to $N_{\min}$ (Section 7.11):

$$
\begin{aligned}
f_{\mathrm{man}} &= \operatorname{clamp}(f_{\mathrm{crop}} + f_{\mathrm{past}},\ 0,\ 0.95), \qquad f_{\mathrm{clear}} = \operatorname{clamp}\!\left(\frac{\max(f_{\mathrm{man}} - f_{\mathrm{man}}^{n-1},\ 0)}{\max(1 - f_{\mathrm{man}}^{n-1},\ 0.05)},\ 0,\ 1\right), \\
C_{\mathrm{cap}} &= (1 - f_{\mathrm{man}})\max(2.5\times 0.45\,h_c^{1.3},\ 2.0) + 0.5\,f_{\mathrm{man}}, \\
\Delta C_{\mathrm{clear}} &= C_w\,f_{\mathrm{clear}} + \max(C_w(1 - f_{\mathrm{clear}}) - C_{\mathrm{cap}},\ 0)\big[-\operatorname{expm1}(-\Delta t_{\mathrm{yr}} / 2)\big], \\
\Delta C_{\mathrm{wp}} &= 0.45\,\Delta C_{\mathrm{clear}} - \big(C_{\mathrm{wp}} + 0.45\,\Delta C_{\mathrm{clear}}\big)\big[-\operatorname{expm1}(-\Delta t_{\mathrm{yr}} / \tau_{\mathrm{wp}})\big], \\
C_{\mathrm{harv}} &= C_l\big[-\operatorname{expm1}(-r_{\mathrm{harv}}\,f_{\mathrm{crop}}\,\Delta t_{\mathrm{yr}})\big], \qquad D_{N,\mathrm{anthro}} = 0.55\,E_{\mathrm{SO_4}} + 1.40\,E_{\mathrm{OC}}
\end{aligned} \tag{7.45b}
$$

where $E_{\mathrm{SO_4}}$ and $E_{\mathrm{OC}}$ are anthropogenic sulfate and organic carbon emission fluxes in $\mathrm{kg\ m^{-2}\ s^{-1}}$. Irrigation water, solute, and thermal couplings are detailed in Section 7.11. Optional extended terrestrial biogeochemical and ecological modules—trait-based soil microbes (`MIMICS-CN`/`CORPSE`) with `FUN 2.0` mycorrhizal economy, terrestrial phosphorus (`C–N–P`) foliar co-limitation, and deterministic allometric wild fauna with endogenous livestock—are documented in [`docs/formulation_hesm.md`](formulation_hesm.md) Sections H.11, H.12, and H.14, respectively.

### 7.9 Priority-Flood SCVT Voronoi River Routing (`src/aoba/river_routing.py`)

A globally acyclic Voronoi river network is derived from `Earth2014` elevations via the Barnes, Lehman & Mulla (2014) Priority-Flood algorithm without prescribed river-direction maps. Non-ocean endorheic interior depressions route inward along descending slopes to connected depression-floor terminal chains on valley-floor elevation $z_{\mathrm{valley},i}$ (`z_min_land`), verified by Kahn topological sorting across all grid cells. Slope-dependent kinematic velocity $v_{\mathrm{riv},i}$ (Miller et al., 1994; Mizukami et al., 2016) routes terrestrial runoff conservatively to coastal ocean cells and closed-basin terminal lakes via exact exponential linear-reservoir outflow and Kahan accumulation:

$$
\begin{aligned}
v_{\mathrm{riv},i} &= \operatorname{clamp}\!\left(0.50\sqrt{\frac{S_i}{10^{-3}}},\ 0.15,\ 2.00\right)\ [\mathrm{m\ s^{-1}}], \\
f_{\mathrm{out},i} &= -\operatorname{expm1}\!\left(-\frac{v_{\mathrm{riv},i}}{L_i}\Delta t\right), \qquad Q_{\mathrm{out},i} = f_{\mathrm{out},i}\,S_{\mathrm{riv},i}, \\
\Delta S_{\mathrm{riv},i} &= R_{\mathrm{liq},i} A_i \Delta t + \sum_{j\in\mathrm{up}(i)} Q_{\mathrm{out},j} - Q_{\mathrm{out},i}
\end{aligned} \tag{7.46}
$$

When terrestrial carbon-nitrogen cycling and marine biogeochemistry are active, the same Priority-Flood graph routes leached dissolved nitrogen $F_{\mathrm{leach},i}$, fluvial carbon export $F_{C,\mathrm{riv},i} = 0.02\,R_{h,i}$ (Regnier et al., 2013), and weathering alkalinity $F_{\mathrm{Alk,tot},i}$ down to coastal ocean cells with Kahan-compensated channel storage $S_{X,i}$. Inside topographic lake basins ($V_{\mathrm{cap},i} > 0$), downstream solute flushing is gated by the lake spill fraction $\chi_{\mathrm{flush},i}$ (zero in non-spilling endorheic basins), and in-stream losses apply prior to downstream outflow. Dissolved nitrogen undergoes temperature-dependent in-stream denitrification ($k_{\mathrm{denit},20} = 0.03\ \mathrm{d^{-1}}$, $Q_{10} = 2$; Seitzinger et al., 2002), dissolved fluvial carbon undergoes temperature-dependent in-stream $\mathrm{CO}_2$ evasion ($k_{\mathrm{evas},20} = 0.16\ \mathrm{d^{-1}}$, $Q_{10} = 1.5$) closing the prognostic atmospheric $\mathrm{CO}_2$ budget (Eq. 10.6), and bioavailable estuarine iron surviving flocculation ($c_{\mathrm{Fe,est}} = 10^{-7}\ \mathrm{mol\ kg^{-1}}$; Raiswell & Canfield, 2012) scales with coastal freshwater inflow $F_{\mathrm{mouth},i}$:

$$
\begin{aligned}
\chi_{\mathrm{flush},i} &= \begin{cases} \operatorname{clamp}\!\left(\dfrac{Q_{\mathrm{spill},i}}{\max(Q_{\mathrm{inflow},i},\ 10^{-12})},\ 0,\ 1\right), & V_{\mathrm{cap},i} > 0, \\ 1, & V_{\mathrm{cap},i} = 0, \end{cases} \\
f_{\mathrm{denit},i} &= -\operatorname{expm1}\!\left(-k_{\mathrm{denit},20}\,2^{(T_{\mathrm{sfc},i}-293.15)/10}\Delta t\right), \qquad f_{\mathrm{evas},i} = -\operatorname{expm1}\!\left(-k_{\mathrm{evas},20}\,e^{0.0405(T_{\mathrm{sfc},i}-293.15)}\Delta t\right), \\
\Delta S_{X,i} &= F_{X,i} A_i \Delta t + \sum_{j\in\mathrm{up}(i)} \chi_{\mathrm{flush},j} f_{\mathrm{out},j}(1 - f_{\mathrm{loss},j})S_{X,j} - \big[f_{\mathrm{loss},i} + (1 - f_{\mathrm{loss},i})\chi_{\mathrm{flush},i} f_{\mathrm{out},i}\big]S_{X,i}, \\
F_{\mathrm{Fe,mouth},i} &= c_{\mathrm{Fe,est}}\,F_{\mathrm{mouth},i}
\end{aligned} \tag{7.46b}
$$

where $f_{\mathrm{loss},i} = f_{\mathrm{denit},i}$ for nitrogen, $f_{\mathrm{loss},i} = f_{\mathrm{evas},i}$ for fluvial carbon (directly emitting evaded $\mathrm{CO}_2$ to the atmosphere), and $f_{\mathrm{loss},i} = 0$ for alkalinity. Total riverine alkalinity source $F_{\mathrm{Alk,tot},i}$ combines silicate weathering $F_{\mathrm{Alk,weath},i}$ (falling back to $10^{-3} R_{\mathrm{liq},i}$ when `enable_silicate_weathering = false`) with the 30-day return-flow leaching of irrigation-applied soil alkalinity $S_{\mathrm{Alk,soil},i}$ (Section 7.11). Upon ocean entry (Section 9.8), riverine DIN undergoes $0.28\times$ estuarine survival filtration ($72\%$ estuarine and shelf retention or denitrification; Seitzinger et al., 2006) with zero surface alkalinity change because runoff DIN is cation-balanced by terrestrial weathering (whereas atmospheric $\mathrm{HNO}_3$ deposition deducts $-\Delta\mathrm{NO}_3$ from surface $\mathrm{Alk}$):

$$
\begin{aligned}
F_{\mathrm{Alk,tot},i} &= F_{\mathrm{Alk,weath},i} + \frac{S_{\mathrm{Alk,soil},i}\big[1 - e^{-\Delta t / (30\ \mathrm{d})}\big]}{A_i\Delta t}, \qquad F_{\mathrm{Alk,weath},i}^{\mathrm{off}} = 10^{-3}\,R_{\mathrm{liq},i}\ [\mathrm{mol\ eq\ m^{-2}\ s^{-1}}], \\
\Delta\mathrm{NO}_{3,\mathrm{riv}} &= \frac{0.28\,F_{\mathrm{N,mouth}}\Delta t}{0.014007\,h_0}\times 10^3\ [\mathrm{mmol\ m^{-3}}], \qquad \Delta\mathrm{Alk}_{\mathrm{riv,DIN}} = 0
\end{aligned} \tag{7.46c}
$$

### 7.10 Map-Free Autonomous Dynamic Lake Model (Topographic Depressions & 2-Layer FLake Thermodynamics, `src/aoba/lakes.py`, `enable_dynamic_lakes`)

Inland lakes expand, contract, freeze, overflow, or desiccate completely in response to climate and topographic evolution (e.g., Green Sahara Mega-Lake Chad, Aral Sea desiccation, proglacial Lake Agassiz) without prescribed lake-mask or depth lookup maps. Maximum geometric basin capacities $(f_{\mathrm{cap},i}, h_{\mathrm{cap},i}, V_{\mathrm{cap},i})$ emerge solely from solid-Earth `Earth2014` bedrock depressions ($z_{\mathrm{SUR}} - z_{\mathrm{BED}} > 0.5\ \mathrm{m}$ on non-ocean, non-ice pixels yielding $f_{\mathrm{bed},i}, V_{\mathrm{bed},i}$) combined with Barnes et al. (2014) Priority-Flood closed-depression sill depth $d_{\mathrm{pf},i} = \max(z_{\mathrm{filled},i} - z_{\mathrm{valley},i}, 0)$ concentrated onto depression-floor cells over valley-floor elevation $z_{\mathrm{valley},i}$ (`z_min_land`, eliminating coarse-mesh river-canyon aliasing along the Amazon and Congo while preventing upland ponding on sloped catchment cells and updating dynamically under glacial isostasy):

$$
\begin{aligned}
f_{\mathrm{pf},i} &= f_{\max}\,\frac{d_{\mathrm{pf},i}}{d_{\mathrm{pf},i} + \max(\sigma_{\mathrm{topo},i},\ 50\ \mathrm{m})}, \qquad V_{\mathrm{pf},i} = \frac{1}{1.5}\,(f_{\mathrm{pf},i} A_i)\,\min(d_{\mathrm{pf},i},\ d_{\max}), \\
f_{\mathrm{cap},i} &= \min\!\big(f_{\max},\ \max(f_{\mathrm{bed},i},\ f_{\mathrm{pf},i})\big), \qquad h_{\mathrm{cap},i} = \operatorname{clamp}\!\left(\frac{\max(V_{\mathrm{bed},i}, V_{\mathrm{pf},i})}{f_{\mathrm{cap},i} A_i},\ 1.0,\ d_{\max}\right), \\
V_{\mathrm{cap},i} &= f_{\mathrm{cap},i} A_i h_{\mathrm{cap},i}
\end{aligned} \tag{7.47}
$$

with $f_{\max} = 0.85$ (`lake_max_frac`) and $d_{\max} = 400\ \mathrm{m}$ (`lake_max_depth_m`). Within each closed Priority-Flood depression component (sill elevation $z_{\mathrm{sill}}$, deepest pit $z_{\mathrm{pit}}$, total relief $d_{\mathrm{comp}} = \max(z_{\mathrm{sill}} - z_{\mathrm{pit}}, 0)$), depression-floor chain selection restricts lake storage to low-lying floor cells below $z_{\mathrm{floor},\max}$ and bounds deep-basin sill steps via $d_{\mathrm{step}}$:

$$
\begin{aligned}
z_{\mathrm{floor},\max} &= \begin{cases} z_{\mathrm{pit}} + d_{\mathrm{comp}}, & d_{\mathrm{comp}} < 15\ \mathrm{m}, \\ z_{\mathrm{pit}} + \min(95\ \mathrm{m},\ 0.55\,d_{\mathrm{comp}}), & d_{\mathrm{comp}} \ge 15\ \mathrm{m}, \end{cases} \\
d_{\mathrm{pf},i} &= \min\!\big(\max(z_{\mathrm{filled},i} - z_{\mathrm{valley},i},\ 0),\ d_{\mathrm{step},i}\big), \qquad d_{\mathrm{step},i} = \operatorname{clamp}\!\big(\max(z_{\mathrm{next},i} - z_{\mathrm{valley},i},\ 18),\ 12,\ 45\big)\ [\mathrm{m}] \quad (d_{\mathrm{comp}} \ge 15\ \mathrm{m})
\end{aligned} \tag{7.47b}
$$

Prognostic liquid-plus-ice water-equivalent basin volume $V_i \in [0, V_{\mathrm{cap},i}]$ (updated with Kahan compensation) maps via exact parabolic-bowl hypsometry to lake area fraction $f_{\mathrm{lake},i}$ and mean depth $h_{\mathrm{lake},i}$ ($f_{\mathrm{lake},i} = 0$ when $h_{\mathrm{lake},i} < 0.05\ \mathrm{m}$), coupled conservatively to Priority-Flood river routing (Eq. 7.46):

$$
\begin{aligned}
\phi_i &= \operatorname{clamp}\!\left(\frac{V_i}{V_{\mathrm{cap},i}},\ 0,\ 1\right), \qquad f_{\mathrm{lake},i} = f_{\mathrm{cap},i}\,\phi_i^{2/3}, \qquad h_{\mathrm{lake},i} = h_{\mathrm{cap},i}\,\phi_i^{1/3}, \\
M_{\mathrm{in},i} &= (1 - f_{\mathrm{lake},i}) R_{\mathrm{liq},i} A_i \Delta t + \sum_{j\in\mathrm{up}(i)} Q_{\mathrm{out},j}, \qquad M_{\mathrm{spill},i} = \rho_w\max\!\left(V_i + \frac{M_{\mathrm{in},i}}{\rho_w} - V_{\mathrm{cap},i},\ 0\right)
\end{aligned} \tag{7.48}
$$

satisfying $f_{\mathrm{lake},i} A_i h_{\mathrm{lake},i} \equiv V_i$ identically so both endorheic closed basins ($V_i < V_{\mathrm{cap},i} \Rightarrow M_{\mathrm{spill},i} = 0$; Caspian, Chad, Eyre) and exorheic through-flow lakes ($V_i = V_{\mathrm{cap},i} \Rightarrow M_{\mathrm{spill},i} > 0$; Great Lakes, Baikal) emerge from a single governing balance. When lake area changes from $f_{\mathrm{lake}}^{\mathrm{old}}$ to $f_{\mathrm{lake}}^{\mathrm{new}}$, overlying lake ice thickness and snow mass rescale by $f_{\mathrm{lake}}^{\mathrm{old}} / f_{\mathrm{lake}}^{\mathrm{new}}$ to conserve total ice and snow mass, while frozen lake-ice albedo transitions smoothly with snow water equivalent $\mathrm{SWE}_{\mathrm{ice}}$:

$$
\begin{aligned}
h_{\mathrm{ice}}^{\mathrm{new}} &= \min\!\left(h_{\mathrm{ice}}^{\mathrm{old}}\frac{f_{\mathrm{lake}}^{\mathrm{old}}}{f_{\mathrm{lake}}^{\mathrm{new}}},\ \frac{\rho_w}{\rho_{\mathrm{ice}}}h_{\mathrm{lake}}^{\mathrm{new}}\right), \qquad \mathrm{SWE}_{\mathrm{ice}}^{\mathrm{new}} = \mathrm{SWE}_{\mathrm{ice}}^{\mathrm{old}}\frac{f_{\mathrm{lake}}^{\mathrm{old}}}{f_{\mathrm{lake}}^{\mathrm{new}}}, \\
f_{\mathrm{snow,ice}} &= \frac{\mathrm{SWE}_{\mathrm{ice}}}{\mathrm{SWE}_{\mathrm{ice}} + 20.0}, \qquad \alpha_{\mathrm{ice,vis}} = 0.55 + 0.27\,f_{\mathrm{snow,ice}}, \qquad \alpha_{\mathrm{ice,nir}} = 0.30 + 0.22\,f_{\mathrm{snow,ice}}
\end{aligned} \tag{7.48b}
$$

Lake thermodynamics follows Mironov (2008, FLake) and Hostetler & Bartlein (1990) with a two-layer liquid column (epilimnion $T_{\mathrm{ml}}, h_{\mathrm{ml}}$; hypolimnion $T_{\mathrm{bot}}, h_{\mathrm{bot}} = h_{\mathrm{liq}} - h_{\mathrm{ml}}$) and prognostic lake-ice and snow cover $(h_{\mathrm{ice}}, \mathrm{SWE}_{\mathrm{ice}}, T_{\mathrm{ice}})$. Over open water, Beer-Lambert solar penetration ($f_{\mathrm{sw,ml}} = 1 - e^{-k_{\mathrm{ext}} h_{\mathrm{ml}}}$, default $k_{\mathrm{ext}} = 0.5\ \mathrm{m^{-1}}$) and an unconditionally stable implicit backward-Euler surface heat balance (including snowfall melting $-L_f P_{\mathrm{snow}}$) advance $T_{\mathrm{ml}}$ and initiate surface ice whenever $T_{\mathrm{ml}}^* < T_f$:

$$
\begin{aligned}
F_{\mathrm{net},0} &= f_{\mathrm{sw,ml}} F_{\mathrm{sw}} + \epsilon_l F_{\mathrm{lw}\downarrow} - \epsilon_l \sigma T_{\mathrm{ml}}^4 - c_p g_a (T_{\mathrm{ml}} - T_a) - L_v g_a\big(q_{\mathrm{sat}}(T_{\mathrm{ml}}) - q_v\big) - L_f P_{\mathrm{snow}}, \\
\Delta T_{\mathrm{ml}} &= \frac{F_{\mathrm{net},0}\,\Delta t}{\rho_w c_{pw} h_{\mathrm{ml}} + \Delta t\left(4\epsilon_l\sigma T_{\mathrm{ml}}^3 + c_p g_a + L_v g_a \frac{\partial q_{\mathrm{sat}}}{\partial T}\right)}, \qquad \Delta h_{\mathrm{ice}} = \frac{\rho_w c_{pw} h_{\mathrm{ml}}\max(T_f - T_{\mathrm{ml}}^*,\ 0)}{\rho_{\mathrm{ice}} L_f}
\end{aligned} \tag{7.49}
$$

On ice-covered lakes ($h_{\mathrm{ice}} > 10^{-4}\ \mathrm{m}$), an implicit skin balance with series snow-plus-ice conductivity $k_{\mathrm{eff}}$ determines $T_{\mathrm{ice}} \le T_f$, surface snow and ice melt, basal conductive freezing, and exponential under-ice water melt, transitioning from Fresnel open-water albedo (Eq. 9.1) to bare ice and snow-covered ice via Eq. (7.48b):

$$
\begin{aligned}
k_{\mathrm{eff}} &= \left(\frac{h_{\mathrm{ice}}}{k_{\mathrm{ice}}} + \frac{\mathrm{SWE}_{\mathrm{ice}}}{\rho_{\mathrm{snow}} k_{\mathrm{snow}}}\right)^{-1}, \qquad F_{\mathrm{cond}} = k_{\mathrm{eff}}(T_f - T_{\mathrm{ice}}), \\
\Delta h_{\mathrm{ice,base}} &= \frac{F_{\mathrm{cond}}\,\Delta t - \rho_w c_{pw} h_{\mathrm{ml}}(T_{\mathrm{ml}} - T_f)\big(1 - e^{-\gamma_w \Delta t / h_{\mathrm{ml}}}\big)}{\rho_{\mathrm{ice}} L_f}
\end{aligned} \tag{7.50}
$$

Using the quadratic freshwater equation of state $\rho_f(T)$ with maximum density at $T_{\mathrm{md}} = 277.13\ \mathrm{K}$ ($3.98^\circ\mathrm{C}$), instantaneous enthalpy-conserving convective overturning mixes the column whenever $\rho_f(T_{\mathrm{ml}}) \ge \rho_f(T_{\mathrm{bot}})$; under stable stratification, wind-buoyancy mixed-layer entrainment and detrainment toward $h_{\mathrm{eq}}$ and analytical two-layer exponential thermocline diffusion ($K_z = 2\times 10^{-5}\ \mathrm{m^2\ s^{-1}}$) conserve total column heat identically:

$$
\begin{aligned}
\rho_f(T) &= \rho_w\Big[1 - 6.8\times 10^{-6}\,(T - 277.13)^2\Big], \qquad T_{\mathrm{mix}} = \frac{h_{\mathrm{ml}} T_{\mathrm{ml}} + h_{\mathrm{bot}} T_{\mathrm{bot}}}{h_{\mathrm{ml}} + h_{\mathrm{bot}}}, \\
h_{\mathrm{eq}} &= \operatorname{clamp}\!\left(\frac{0.25\,u_{*w}}{|f| + 0.15\,N + 10^{-4}},\ \min(1.0, h_{\mathrm{liq}}),\ h_{\mathrm{liq}}\right), \qquad d_{\mathrm{fac}} = -\operatorname{expm1}\!\left(-\frac{K_z\,\Delta t}{0.5\,h_{\mathrm{ml}} h_{\mathrm{bot}}}\right)
\end{aligned} \tag{7.51}
$$

Complementing Eq. (7.51), Beer-Lambert shortwave heating of the hypolimnion, 1-day exponential relaxation of $h_{\mathrm{ml}}$ toward $h_{\mathrm{eq}}$ with enthalpy-conserving entrainment ($\Delta h_{\mathrm{ml}} > 0$) and detrainment ($\Delta h_{\mathrm{ml}} < 0$), layer-weighted thermocline diffusion increments, and four-way water-budget rescaling of land water-store increments ($X_{\mathrm{land}} \in \{w_{\ell,k}, w_{i,k}, S_n, W_c, W_{\mathrm{sn,can}}, W_{\mathrm{root}}, W_{\mathrm{aq}}\}$) by $(1 - f_{\mathrm{lake}})$ preserve global water and energy conservation:

$$
\begin{aligned}
\Delta T_{\mathrm{bot,sw}} &= \frac{(1 - f_{\mathrm{sw,ml}})F_{\mathrm{sw}}\Delta t}{\rho_w c_{pw} h_{\mathrm{bot}}}, \qquad h_{\mathrm{ml}}^{\mathrm{new}} = h_{\mathrm{ml}} + (h_{\mathrm{eq}} - h_{\mathrm{ml}})\big(1 - e^{-\Delta t / (1\ \mathrm{d})}\big), \\
T_{\mathrm{ml}}^{\mathrm{ent}} &= \frac{h_{\mathrm{ml}} T_{\mathrm{ml}} + \max(\Delta h_{\mathrm{ml}}, 0)\,T_{\mathrm{bot}}}{h_{\mathrm{ml}}^{\mathrm{new}}}, \qquad T_{\mathrm{bot}}^{\mathrm{det}} = \frac{h_{\mathrm{bot}} T_{\mathrm{bot}} + \max(-\Delta h_{\mathrm{ml}}, 0)\,T_{\mathrm{ml}}}{h_{\mathrm{bot}}^{\mathrm{new}}}, \\
\Delta T_{\mathrm{ml,diff}} &= -(T_{\mathrm{ml}} - T_{\mathrm{bot}})d_{\mathrm{fac}}\frac{h_{\mathrm{bot}}}{h_{\mathrm{liq}}}, \qquad \Delta T_{\mathrm{bot,diff}} = +(T_{\mathrm{ml}} - T_{\mathrm{bot}})d_{\mathrm{fac}}\frac{h_{\mathrm{ml}}}{h_{\mathrm{liq}}}, \\
X_{\mathrm{land}}^{n+1} &= X_{\mathrm{land}}^n + (1 - f_{\mathrm{lake}})\,\Delta X_{\mathrm{land}}
\end{aligned} \tag{7.51b}
$$

Finally, cell albedos, thermal emission, turbulent fluxes, and mineral dust emission are conservatively tiled between land $(1 - f_{\mathrm{lake},i})$ and lake $f_{\mathrm{lake},i}$ (so desiccated basins expose dust sources), executed on GPUs in one fused launch via `dynamic_lake_step_col` (`src/aoba/kernels_esm.py`):

$$
\begin{aligned}
\alpha_{\mathrm{cell}} &= (1 - f_{\mathrm{lake}})\,\alpha_{\mathrm{land}} + f_{\mathrm{lake}}\,\alpha_{\mathrm{lake}}, \qquad T_{\mathrm{rad,cell}}^4 = (1 - f_{\mathrm{lake}})\,T_{\mathrm{rad,land}}^4 + f_{\mathrm{lake}}\,T_{\mathrm{rad,lake}}^4, \\
(H, \mathrm{LHF}, E, \boldsymbol{\tau})_{\mathrm{cell}} &= (1 - f_{\mathrm{lake}})\,(H, \mathrm{LHF}, E, \boldsymbol{\tau})_{\mathrm{land}} + f_{\mathrm{lake}}\,(H, \mathrm{LHF}, E, \boldsymbol{\tau})_{\mathrm{lake}}, \qquad F_{\mathrm{dust,eff}} = (1 - f_{\mathrm{lake}})\,F_{\mathrm{dust,land}}
\end{aligned} \tag{7.52}
$$

### 7.11 Anthropogenic LULCC Spatial Projection, MAML Greedy Tile Allocation & River Irrigation (`src/aoba/lulcc_forcing.py`, `src/aoba/maml_land_subgrid.py`, `src/aoba/river_routing.py`)

When `enable_lulcc = true`, `init_lulcc_inventory` and `eval_lulcc_fields` project anthropogenic land management from the bundled CMIP7 inventory (`assets/lulcc_cmip7.csv`, covering eight agricultural regions: Europe, North America, East Asia, South Asia, Southeast Asia, Africa and the Middle East, South America, and Central Asia across scenarios `historical`, `ssp119`, `ssp245`, `ssp585`, `constant_1850`, and `constant_2020`, cached monthly) or custom `.csv` and 2D `.npz` LUH2/LUH3 files onto the SCVT mesh. Each region $r$ distributes time-interpolated regional areas $(A_{\mathrm{crop},r}, A_{\mathrm{past},r}, A_{\mathrm{irrig},r})$ and synthetic N fertilizer flux $\dot{M}_{\mathrm{fert},r}$ via multi-lobe Gaussian agricultural suitability kernels $\mathcal{L}_r$ weighted by `Earth2014` topographic flatness and polar exclusion ($\sum_i W_{r,i} A_i = 1$), guaranteeing resolution-independent regional area and fertilizer conservation:

$$
\begin{aligned}
S_{\mathrm{suit},i} &= \mathbb{I}_{\mathrm{land},i}\,\left(1 + \frac{\sigma_{\mathrm{topo},i}}{250\ \mathrm{m}}\right)^{-1}\left[1 + \exp\!\left(\frac{|\phi_i| - 62^\circ}{3^\circ}\right)\right]^{-1}, \\
w_{r,i} &= S_{\mathrm{suit},i}\sum_{\ell \in \mathcal{L}_r} \omega_{r,\ell}\exp\!\left[-\frac{1}{2}\left(\frac{\phi_i - \phi_{r,\ell}}{\sigma_{\phi,r,\ell}}\right)^2 - \frac{1}{2}\left(\frac{\Delta\lambda_{i,r,\ell}}{\sigma_{\lambda,r,\ell}}\right)^2\right], \qquad W_{r,i} = \frac{w_{r,i}}{\sum_j w_{r,j} A_j}, \\
f_{\mathrm{crop},i} &= \operatorname{clamp}\!\left(\sum_r A_{\mathrm{crop},r}(t_{\mathrm{eff}})\,W_{r,i},\ 0,\ 0.95\right)\mathbb{I}_{\mathrm{land},i}, \\
f_{\mathrm{past},i} &= \min\!\left[\max\!\left(\sum_r A_{\mathrm{past},r}(t_{\mathrm{eff}})\,W_{r,i},\ 0\right),\ \max(0.95 - f_{\mathrm{crop},i},\ 0)\right]\mathbb{I}_{\mathrm{land},i}, \\
f_{\mathrm{irrig},i} &= \min\!\left[\max\!\left(\sum_r A_{\mathrm{irrig},r}(t_{\mathrm{eff}})\,W_{r,i},\ 0\right),\ f_{\mathrm{crop},i}\right]\mathbb{I}_{\mathrm{land},i}, \qquad F_{\mathrm{fert},i} = \max\!\left(\sum_r \dot{M}_{\mathrm{fert},r}(t_{\mathrm{eff}})\,W_{r,i},\ 0\right)\mathbb{I}_{\mathrm{land},i}
\end{aligned} \tag{7.53}
$$

Within each host cell, `distribute_lulcc_to_maml_tiles` partitions $(f_{\mathrm{crop,cell}}, f_{\mathrm{past,cell}}, f_{\mathrm{irrig,cell}}, F_{\mathrm{fert,cell}})$ across elevation-ordered MAML tiles $m \in \{0, \dots, N_{\mathrm{sub}} - 1\}$ (from lowest valley $\Delta z_0 < 0$ to highest ridge $\Delta z_{N_{\mathrm{sub}}-1} > 0$) by greedy low-elevation water-filling over non-inundated land capacity $c_m = \operatorname{clamp}(1 - f_{\mathrm{wet},m}, 0, 1)$ with cumulative lower-elevation capacity $C_m = \sum_{j=0}^{m-1} c_j$. This preserves exact host-cell averages while concentrating agriculture on low valley tiles and creating at most one mixed frontier tile per host cell:

$$
\begin{aligned}
f_{\mathrm{crop},m} &= \min\!\big(\max(N_{\mathrm{sub}} f_{\mathrm{crop,cell}} - C_m,\ 0),\ c_m\big), \\
f_{\mathrm{tot},m} &= \min\!\big(\max(N_{\mathrm{sub}}(f_{\mathrm{crop,cell}} + f_{\mathrm{past,cell}}) - C_m,\ 0),\ c_m\big), \qquad f_{\mathrm{past},m} = \operatorname{clamp}(f_{\mathrm{tot},m} - f_{\mathrm{crop},m},\ 0,\ 1), \\
f_{\mathrm{irrig},m} &= \min\!\big(\max(N_{\mathrm{sub}} f_{\mathrm{irrig,cell}} - C_m,\ 0),\ f_{\mathrm{crop},m}\big), \qquad F_{\mathrm{fert},m} = F_{\mathrm{fert,cell}}\,\frac{N_{\mathrm{sub}}\,f_{\mathrm{crop},m}}{\sum_{j=0}^{N_{\mathrm{sub}}-1} f_{\mathrm{crop},j}}
\end{aligned} \tag{7.54}
$$

Complementing Eq. (7.31b), managed land use suppresses evergreen dominance ($f_{\mathrm{evg,tgt}} \to (1 - f_{\mathrm{man}})f_{\mathrm{evg,tgt}}$), caps root-zone storage capacity ($120\ \mathrm{kg\ m^{-2}}$ crop, $100\ \mathrm{kg\ m^{-2}}$ pasture) and canopy height ($1.2\ \mathrm{m}$ crop, $0.5\ \mathrm{m}$ pasture) with accelerated clearing rates ($\alpha_{\mathrm{evg,lulcc}}, \alpha_{h_c}$ when $f_{\mathrm{man}} > 10^{-3}$), excludes inundated wetlands on cropland in Eq. (7.40), and attenuates cloud-to-ground lightning ignition entering SPITFIRE in addition to $f_{\mathrm{supp}}$ in Eq. (7.45):

$$
\begin{aligned}
f_{\mathrm{evg,tgt}}^{\mathrm{man}} &= (1 - f_{\mathrm{man}})\,f_{\mathrm{evg,tgt}}, \qquad \alpha_{\mathrm{evg,lulcc}} = \max(\alpha_{\mathrm{evg,nat}},\ 0.05)\ \text{for}\ f_{\mathrm{man}} > 10^{-3}, \\
S_{R,\mathrm{tgt,man}} &= f_{\mathrm{nat}}\,S_{R,\mathrm{tgt}} + f_{\mathrm{crop}}\,\min(S_{R,\mathrm{tgt}},\ 120) + f_{\mathrm{past}}\,\min(S_{R,\mathrm{tgt}},\ 100)\ [\mathrm{kg\ m^{-2}}], \\
h_{c,\mathrm{tgt,man}} &= f_{\mathrm{nat}}\,h_{c,\mathrm{tgt}} + f_{\mathrm{crop}}\,\min(h_{c,\mathrm{tgt}},\ 1.2) + f_{\mathrm{past}}\,\min(h_{c,\mathrm{tgt}},\ 0.5)\ [\mathrm{m}], \\
\alpha_{h_c} &= \max(\alpha_{h_c,\mathrm{base}},\ 0.05)\ \text{for}\ f_{\mathrm{man}} > 10^{-3}\ \text{and}\ h_{c,\mathrm{tgt,man}} < h_c, \qquad F_{\mathrm{CG,lulcc}} = (1 - 0.85\,f_{\mathrm{crop}})\,F_{\mathrm{CG}}
\end{aligned} \tag{7.55}
$$

To close terrestrial carbon and nitrogen conservation under Eq. (7.45b), cleared woody nitrogen $\Delta N_{\mathrm{clear}}$ splits equally ($50\%$ into slow litter $N_{ls}$ and $50\%$ into mineral $N_{\min}$), harvested foliar nitrogen $N_{\mathrm{harv}}$ splits equally ($50\%$ into fast litter $N_{lf}$ and $50\%$ into $N_{\min}$) with zero artificial nitrogen loss, and net LULCC carbon emission $F_{\mathrm{LULCC,C}}$ deducts directly from $\mathrm{NBP}_{\mathrm{atm}}$ in Eq. (7.41):

$$
\begin{aligned}
\Delta N_{\mathrm{clear}} &= N_w\,\operatorname{clamp}\!\left(\frac{\Delta C_{\mathrm{clear}}}{C_w},\ 0,\ 1\right), \qquad \Delta N_{ls,\mathrm{clear}} = 0.50\,\Delta N_{\mathrm{clear}}, \qquad \Delta N_{\min,\mathrm{clear}} = 0.50\,\Delta N_{\mathrm{clear}}, \\
N_{\mathrm{harv}} &= N_l\big[-\operatorname{expm1}(-r_{\mathrm{harv}}\,f_{\mathrm{crop}}\,\Delta t_{\mathrm{yr}})\big], \qquad \Delta N_{lf,\mathrm{harv}} = 0.50\,N_{\mathrm{harv}}, \qquad \Delta N_{\min,\mathrm{harv}} = 0.50\,N_{\mathrm{harv}}, \\
F_{\mathrm{LULCC,C}} &= \frac{0.35\,\Delta C_{\mathrm{clear}} + C_{\mathrm{wp,decay}} + C_{\mathrm{harv}}}{\Delta t}, \qquad C_{\mathrm{wp,decay}} = (C_{\mathrm{wp}} + 0.45\,\Delta C_{\mathrm{clear}})\big[-\operatorname{expm1}(-\Delta t_{\mathrm{yr}} / \tau_{\mathrm{wp}})\big]
\end{aligned} \tag{7.56}
$$

When `enable_lulcc_irrigation = true` alongside river routing, `apply_irrigation_withdrawal` irrigates MAML tiles during the growing season ($T_{s,0} > 278.15\ \mathrm{K}$). Irrigation demand $D_{\mathrm{irr},m}$ replenishes both top-two soil layers ($k \in \{0, 1\}$, $\Delta z_0 = 0.05\ \mathrm{m}$, $\Delta z_1 = 0.15\ \mathrm{m}$) toward $72\%$ of unfrozen porosity, capped at $12.0\ \mathrm{mm\ d^{-1}}$ on fraction $f_{\mathrm{irrig},m}$ and scaled at the host-cell level so total withdrawal never exceeds $50\%$ of local river channel storage $S_{\mathrm{riv},i}$. Applied water $W_{\mathrm{app},m}$ infiltrates sequentially into remaining unfrozen pore capacity ($\Delta W_0, \Delta W_1$), deducts $M_{\mathrm{irr},i} = \sum_{m\in i} W_{\mathrm{act},m} A_m$ from $S_{\mathrm{riv},i}$ via Kahan summation, and updates root-zone storage $W_{\mathrm{root}}$:

$$
\begin{aligned}
D_{\mathrm{irr},m} &= f_{\mathrm{irrig},m}\,\mathbb{I}_{T_{s,0} > 278.15}\,\min\!\left[\sum_{k=0}^{1}\rho_w\Delta z_k\max\big(0.72(w_{\mathrm{sat}} - w_{i,k}) - w_{\ell,k},\ 0\big),\ 12.0\,\frac{\Delta t}{86400}\right], \\
\gamma_{\mathrm{riv},i} &= \operatorname{clamp}\!\left(\frac{0.50\,S_{\mathrm{riv},i}}{\sum_{m\in i} D_{\mathrm{irr},m} A_m},\ 0,\ 1\right), \qquad W_{\mathrm{app},m} = \gamma_{\mathrm{riv},i}\,D_{\mathrm{irr},m}, \\
\Delta W_0 &= \min\!\big(W_{\mathrm{app},m},\ \rho_w\Delta z_0\max(w_{\mathrm{sat}} - w_{i,0} - w_{\ell,0}, 0)\big), \qquad \Delta W_1 = \min\!\big(W_{\mathrm{app},m} - \Delta W_0,\ \rho_w\Delta z_1\max(w_{\mathrm{sat}} - w_{i,1} - w_{\ell,1}, 0)\big), \\
W_{\mathrm{act},m} &= \Delta W_0 + \Delta W_1, \qquad W_{\mathrm{root}}' = \min\!\big(W_{\mathrm{root}} + W_{\mathrm{act},m},\ \max(S_R,\ 20)\big)
\end{aligned} \tag{7.57}
$$

Before updating soil liquid moisture, irrigation water at $T_{\mathrm{irr}} = \operatorname{clamp}(T_{\mathrm{air},m}, 273.15, 303.15)\ \mathrm{K}$ mixes thermal enthalpy conservatively into soil layers $0$ and $1$. Simultaneously, proportional riverine dissolved solutes $f_{\mathrm{sol},i} = \operatorname{clamp}(M_{\mathrm{irr},i} / S_{\mathrm{riv},i}, 0, 1)$ are removed from river storage: withdrawn dissolved nitrogen deposits onto tile $N_{\min}$, withdrawn fluvial carbon deposits onto tile fast litter $C_{lf}$, and withdrawn alkalinity accumulates in a Kahan-compensated irrigated-soil alkalinity buffer $S_{\mathrm{Alk,soil},i}$ that returns exponentially to the river channel on a 30-day timescale (Eq. 7.46c):

$$
\begin{aligned}
T_{s,k}^{n+1} &= \frac{C_{\mathrm{old},k}\Delta z_k T_{s,k}^n + c_\ell\Delta W_k T_{\mathrm{irr}}}{C_{\mathrm{old},k}\Delta z_k + c_\ell\Delta W_k} \quad (k\in\{0, 1\}), \qquad f_{\mathrm{sol},i} = \operatorname{clamp}\!\left(\frac{M_{\mathrm{irr},i}}{\max(S_{\mathrm{riv},i},\ 1.0)},\ 0,\ 1\right), \\
\Delta N_{\mathrm{irr},m} &= f_{\mathrm{sol},i} S_{N,\mathrm{riv},i}\frac{W_{\mathrm{act},m}}{M_{\mathrm{irr},i}}, \qquad \Delta C_{\mathrm{irr},m} = f_{\mathrm{sol},i} S_{C,\mathrm{riv},i}\frac{W_{\mathrm{act},m}}{M_{\mathrm{irr},i}}, \qquad \Delta S_{\mathrm{Alk,soil},i} = +f_{\mathrm{sol},i} S_{\mathrm{Alk,riv},i}
\end{aligned} \tag{7.58}
$$

---

---

### 7.12 MAML Urban Canopy, Street-Canyon Radiative Transfer & SLUCM–BEM (`urban_canopy.py`)

When `enable_maml_urban = true`, AOBA extends its land surface simplex to five mutually exclusive components ($f_{\mathrm{urban}} + f_{\mathrm{crop}} + f_{\mathrm{pasture}} + f_{\mathrm{nat}} + f_{\mathrm{lake}} = 1$) mapped onto WUDAPT Local Climate Zone morphology classes `1–10` (Stewart & Oke, 2012; Demuzere et al., 2022). Each urban sub-tile separates into an impervious built fraction $f_{\mathrm{built}} = \gamma_{\mathrm{imp}} f_{\mathrm{urban}}$ and an urban green fraction $(1 - \gamma_{\mathrm{imp}}) f_{\mathrm{urban}}$ hosting natural EEO foliage transpiration. Deep groundwater aquifers, environmental flow limits, Hanasaki reservoir operations, Munia transboundary typology, and endogenous urbanization with 5-component simplex policy levers are documented in [`docs/formulation_hesm.md`](formulation_hesm.md) Sections H.16 and H.18.

The analytical street-canyon sky-view factor $\psi_{\mathrm{sky}}$ and wall view factor $\psi_{\mathrm{wall}}$ follow Masson (2000) and Kusaka et al. (2001):

$$
\psi_{\mathrm{sky}} = \operatorname{clamp}\!\left(\sqrt{1 + (H/W)^2} - H/W,\ 0.05,\ 1\right), \qquad \psi_{\mathrm{wall}} = \operatorname{clamp}\!\left(\frac{1 - \psi_{\mathrm{sky}}}{2(H/W)},\ 0.02,\ 0.5\right) \tag{7.59}
$$

With cool-roof fraction $f_{\mathrm{cr}}$, rooftop solar PV fraction $f_{\mathrm{pv}}$, and building plan-area index $\lambda_p$, the infinite-reflection effective shortwave albedo and cavity-enhanced longwave emissivity blend roof and canyon contributions:

$$
\begin{aligned}
\alpha_{\mathrm{roof}}^{\mathrm{eff}} &= (1 - f_{\mathrm{pv}})\bigl(\alpha_{\mathrm{roof}} + 0.45 f_{\mathrm{cr}}(0.72 - \alpha_{\mathrm{roof}})\bigr) + 0.11 f_{\mathrm{pv}}, \\
\alpha_{\mathrm{can}} &= \psi_{\mathrm{sky}}\alpha_{\mathrm{road}} + \frac{(1 - \psi_{\mathrm{sky}})\alpha_{\mathrm{wall}}(1 - \alpha_{\mathrm{road}})\psi_{\mathrm{wall}}}{1 - r_{\mathrm{eff}}}, \qquad \alpha_{\mathrm{urb}} = \lambda_p \alpha_{\mathrm{roof}}^{\mathrm{eff}} + (1 - \lambda_p)\alpha_{\mathrm{can}}
\end{aligned} \tag{7.60}
$$

In Tier-1 mode (`"canyon_blend"`), concrete and asphalt thermal properties blend linearly by $f_{\mathrm{built}}$ into the five-layer implicit Thomas ground heat solver:

$$
C_{\mathrm{dry}}^{\mathrm{eff}} = (1 - f_{\mathrm{built}}) C_{\mathrm{dry}}^{\mathrm{nat}} + f_{\mathrm{built}} C_{\mathrm{urb}}, \qquad \kappa_{\mathrm{dry}}^{\mathrm{eff}} = (1 - f_{\mathrm{built}}) \kappa_{\mathrm{dry}}^{\mathrm{nat}} + f_{\mathrm{built}} \kappa_{\mathrm{urb}} \tag{7.61}
$$

Aerodynamic displacement height $d$, momentum roughness $z_{0m}$, and bluff-body thermal roughness $z_{0h}$ follow Macdonald et al. (1998) and Kanda et al. (2007):

$$
\begin{aligned}
d &= H_{\mathrm{bld}}\bigl(1 + \alpha_{\mathrm{M}}^{-\lambda_p}(\lambda_p - 1)\bigr), \qquad z_{0m} = H_{\mathrm{bld}}(1 - d/H_{\mathrm{bld}})\exp\!\left(-\left[\frac{\beta_{\mathrm{M}} C_d}{2\kappa^2}(1 - d/H_{\mathrm{bld}})\lambda_f\right]^{-1/2}\right), \\
\ln\!\left(\frac{z_{0m}}{z_{0h}}\right) &= \operatorname{clamp}\!\left(1.29\,Re_*^{0.25} - 2.0,\ -2.0,\ 12.0\right), \qquad Re_* = \frac{u_* z_{0m}}{\nu_{\mathrm{air}}}
\end{aligned} \tag{7.62}
$$

In Tier-2 mode (`"slucm_bem"`), active urban sub-tiles advance implicit increment three-facet (`roof`, `wall`, `road`) energy balances coupled to an indoor Building Energy Model (Salamanca et al., 2010) with temperature-degraded cooling coefficient of performance $\mathrm{COP}(T_{\mathrm{can}})$ and First-Law condenser waste-heat rejection, while pavement rain/snowmelt fills a bounded evaporating puddle store $w_{\mathrm{pud}} \le w_{\max}$ with excess routed to overland runoff:

$$
\mathrm{COP}(T_{\mathrm{can}}) = \operatorname{clamp}\!\bigl(4.2 - 0.08(T_{\mathrm{can}} - 298.15),\ 1.8,\ 5.0\bigr), \qquad Q_{F,\mathrm{HVAC}} = Q_{\mathrm{cool}}\!\left(1 + \frac{1}{\mathrm{COP}(T_{\mathrm{can}})}\right) + (P_{\mathrm{heat}} - Q_{\mathrm{heat}}) \tag{7.63}
$$

## 8. Global Nonhydrostatic SCVT Dynamics, Embedded CRM, Gravity-Wave Drag & SP Coupling

AOBA unifies global large-scale circulation and cloud-scale convective overturning within a single compressible nonhydrostatic equation set on a Spherical Centroidal Voronoi Tessellation (SCVT) host mesh coupled to embedded Cloud-Resolving Models (CRMs), scale-aware gravity-wave drag, and Online Surrogate Superparameterization (OSSP). Figure 8.1 summarizes the dual A–C hybrid host velocity layout, scale-aware coupling between the global host and embedded CRMs, and the detached-dwell OSSP teacher–student architecture.

![Figure 8.1: Hybrid SCVT A-C Atmospheric Dycore & Online Surrogate Superparameterization (OSSP) Architecture](assets/fig_8b_atmos_ac_ossp.svg)

### 8.1 Unified Compressible Euler Equations, Hydrostatic Initialization & Held–Suarez Benchmark (`src/aoba/scvt_dynamics.py`)

Both the global SCVT host and the embedded CRM solve the identical flux-form compressible nonhydrostatic Euler equations for coupled dry mass $m = \rho_d\Delta z_c$, coupled moist potential temperature $\Theta_m = m\theta_m$, horizontal wind $\mathbf{u}_h$, and vertical velocity $w$:

$$
\begin{aligned}
\frac{\partial m}{\partial t} + \nabla_h\cdot(m\mathbf{u}_h) + \frac{\partial \Omega}{\partial \zeta} &= 0, \\
\frac{\partial \Theta_m}{\partial t} + \nabla_h\cdot(m\mathbf{u}_h\theta_m) + \frac{\partial (\Omega\theta_m)}{\partial \zeta} &= m S_{\theta_m}
\end{aligned} \tag{8.1}
$$

Horizontal momentum evolves in vector-invariant form under absolute vorticity $(\zeta + f)$, kinetic-energy gradient, vertical advection, pressure-gradient acceleration, turbulence, gravity-wave drag, superparameterized forcing, and scale-selective dissipation:

$$
\frac{\partial \mathbf{u}_h}{\partial t} + (\zeta + f)\hat{\mathbf{k}}\times\mathbf{u}_h + \nabla_h K + \tilde{w}\frac{\partial \mathbf{u}_h}{\partial z} = -\frac{1}{\rho_{\mathrm{tot}}}\nabla_h p + \mathbf{F}_{\mathrm{turb}} + \mathbf{F}_{\mathrm{GWD}} + \mathbf{F}_{\mathrm{sp}} + \mathcal{D}_u \tag{8.2}
$$

Vertical velocity evolves on Charney–Phillips interfaces subject to nonhydrostatic perturbation pressure gradient, condensate-loaded buoyancy, turbulent and superparameterized tendencies, and upper-boundary Rayleigh sponge damping:

$$
\frac{\partial w}{\partial t} + (\mathbf{u}\cdot\nabla)w = -\frac{1}{\rho_{\mathrm{tot}}}\frac{\partial p'}{\partial z} - g\frac{\rho_{\mathrm{tot}}'}{\rho_{\mathrm{tot}}} + F_{w,\mathrm{turb}} + F_{w,\mathrm{sp}} - \gamma_r w \tag{8.3}
$$

where the terrain-following contravariant vertical mass flux $\Omega$ (with rigid boundary conditions $\Omega_0 = \Omega_{N_z} = 0$) and cell-centered kinetic energy $K_i$ are:

$$
\Omega = \rho_{dw}\big(w - \mathbf{u}_h\cdot\nabla z_w\big), \qquad K_i = \frac{1}{2 A_i}\sum_{e\in E(i)} A_e u_e^2 \tag{8.4}
$$

The initial atmosphere is constructed by discrete trapezoidal hydrostatic integration in `float64` (equatorial surface temperature $300\ \mathrm{K}$ with $35\ \mathrm{K}$ equator-to-pole contrast, $6.5\ \mathrm{K\ km^{-1}}$ tropospheric lapse rate, U.S. Standard Atmosphere 1976 stratospheric inversion, optional baroclinic wave perturbation, and exponentially decaying relative humidity). The Held and Suarez (1994, Eqs. 1–4) dry dynamical-core benchmark forcing is also built in.

### 8.2 SCVT Host RK3–HEVI Acoustic-Split Solver, Selectable Grid Modes & Batched Zalesak FCT (`src/aoba/scvt_dynamics.py`, `src/aoba/scvt_ac_grid.py`)

At each dynamical step $\Delta t_{\mathrm{dyn}}$ (automatically sub-stepped to $\Delta t_{\mathrm{adv,host}} = \min(900, 0.40 d_{\min}/100)$ and aligned with acoustic substeps), scale-selective horizontal divergence damping $\nu_{\mathrm{div}}$, eigenvalue-matched fourth-order hyperdiffusion $(\nu_4, \nu_{4,\mathrm{div}}, \nu_{4,s})$, and threshold-free monotone 2D Smagorinsky eddy mixing $K_h$ (Skamarock et al., 2012, Sec. 3d; Zängl et al., 2015, Sec. 2.5) suppress grid-scale noise and single-cell convective grid-point storms while preserving effective horizontal resolution on synoptic fronts, jets, and cloud bands. In superparameterized mode, first-baroclinic moist gravity-wave adjustment occurs over length scale $L_{\mathrm{gw}} = \min(c_1 \tau_{\mathrm{conv}}, 0.03 R_p)$ with $c_1 = 50\ \mathrm{m\ s^{-1}}$ and convective adjustment time $\tau_{\mathrm{conv}} = 3600\ \mathrm{s}$ (Mapes, 1993; Bretherton & Smolarkiewicz, 1989). A Hallberg-style gray-zone factor $f_{\mathrm{SP}}(\bar{d}_e) = [1 + (\bar{d}_e / (2 L_{\mathrm{gw}}))^2]^{-1}$ activates a purely divergent momentum damping floor $\nu_{\mathrm{div,SP}} = f_{\mathrm{SP}} L_{\mathrm{gw}}^2 / (4 \tau_{\mathrm{conv}})$ (capped at $0.015\,d_{\min}^2/\Delta t_{\mathrm{dyn}}$ to satisfy the frozen-stage explicit stability limit on Voronoi pentagon edges) together with a divergent Smagorinsky length scale $\ell_{\mathrm{div,SP}} = 2 L_{\mathrm{gw}} f_{\mathrm{SP}}$ and automatic monotone sub-stepping $n_{\mathrm{sub}} = \operatorname{clamp}(\lceil 0.7\ell_{\mathrm{div,SP}} / (0.75\,d_{\min})\rceil, 1, 6)$ whenever the host mesh resolves sub-adjustment scales ($\bar{d}_e \lesssim 2 L_{\mathrm{gw}}$), while keeping thermodynamic scalars $(q_n, \theta_m)$, cloud condensate $(q_c, q_i, q_p)$, and vertical velocity $w$ at native mesh spacing $(0.25\,d_{c,e})^2$ to preserve tropical moisture convergence, cloud-top structure, and frontal sharpness ($f_{\mathrm{SP}} = 0$ in global CRM mode):

$$
\begin{aligned}
L_{\mathrm{gw}} &= \min(c_1 \tau_{\mathrm{conv}}, 0.03 R_p), \qquad f_{\mathrm{SP}} = \left[1 + \left(\frac{\bar{d}_e}{2 L_{\mathrm{gw}}}\right)^2\right]^{-1}, \\
\nu_{\mathrm{div,SP}} &= f_{\mathrm{SP}}\frac{L_{\mathrm{gw}}^2}{4\tau_{\mathrm{conv}}}, \qquad \nu_{\mathrm{div}} = \min\!\left(0.015\,\frac{d_{\min}^2}{\Delta t_{\mathrm{dyn}}},\ \max\!\left(0.002\,\frac{d_{\min}^2}{\Delta t_{\mathrm{dyn}}},\ \nu_{\mathrm{div,SP}}\right)\right), \\
\nu_4 &= 0.0002\,\frac{d_{\min}^4}{\Delta t_{\mathrm{dyn}}}, \qquad \nu_{4,\mathrm{div}} = \begin{cases} 0.0028\,\dfrac{d_{\min}^4}{\Delta t_{\mathrm{dyn}}}, & \nu_{\mathrm{div,floor}} > 0\ (\text{SP mode}), \\[6pt] 0.0022\,\dfrac{d_{\min}^4}{\Delta t_{\mathrm{dyn}}}, & \nu_{\mathrm{div,floor}} = 0\ (\text{GCRM mode}), \end{cases} \qquad \nu_{4,s} = 0.0010\,\frac{d_{\min}^4}{\Delta t_{\mathrm{dyn}}}, \\
\mathcal{D}_u &= \nu_{\mathrm{div}}\nabla(\nabla\cdot\mathbf{u}) - \nu_4\nabla^4\mathbf{u} - \nu_{4,\mathrm{div}}\nabla\!\big(\nabla^2(\nabla\cdot\mathbf{u})\big), \\
\mathcal{D}_{\Theta_m} &= -\nabla\cdot\!\big(\nu_{4,s}\,\bar{m}_e\,\nabla(\nabla^2\theta_m)\big), \qquad \Delta w_{\mathrm{diff}} = -\nu_{4,s}\Delta t_{\mathrm{dyn}}\,\nabla^4 w, \\
c_{s,\mathrm{div,eff}} &= \sqrt{0.35^2 + \left(\frac{2 L_{\mathrm{gw}} f_{\mathrm{SP}}}{\bar{d}_e}\right)^2}, \qquad c_{s,\mathrm{sc}} = 0.25, \\
\chi_e &= \max\!\big(-(\nabla\cdot\mathbf{u})_{c_0},\ -(\nabla\cdot\mathbf{u})_{c_1},\ 0\big), \qquad K_{h,\phi} = \min\!\left((c_{s,\phi}\,d_{c,e})^2\,\chi_e,\ 0.12\,\frac{d_{\min}^2}{\Delta t / n_{\mathrm{sub}}}\right) \quad (\phi \in \{\mathrm{sc}, \mathrm{div}\})
\end{aligned} \tag{8.5}
$$

On horizontally converging storm edges ($\chi_e > 0$), the threshold-free monotone flux-divergence operator $\nabla\cdot(\bar{m}_e K_{h,\mathrm{sc}}\nabla\phi)$ mixes all thermodynamic and cloud scalars $(q_n, \theta_m, q_c, q_i, q_p)$ and vertical velocity $w$ at native mesh scale ($c_{s,\mathrm{sc}} = 0.25$), while $K_{h,\mathrm{div}}\nabla(\nabla\cdot\mathbf{u})$ damps purely divergent storm inflow. Upper-tropospheric divergent anvils ($\nabla\cdot\mathbf{u} \ge 0$) and rotational jets experience zero Smagorinsky mixing ($K_h = 0$), preserving cloud-top sharpness, exact spherical conservation, and the discrete maximum principle without Gibbs ringing.

Within each of the three Wicker–Skamarock RK3 stages ($\Delta\tau \in \{\Delta t_{\mathrm{dyn}}/3, \Delta t_{\mathrm{dyn}}/2, \Delta t_{\mathrm{dyn}}\}$), slow tendencies comprising Coriolis/vorticity, kinetic-energy gradient $-\nabla K$, vertical momentum advection, and dissipation are frozen while fast acoustic sub-steps ($\Delta t_{\mathrm{ac,max}} = \min(\max(c_{\mathrm{ac}}\,d_{\min}/350, 1), 300)\ \mathrm{s}$ with terrain-slope scaling $c_{\mathrm{ac}} = 0.50/\sqrt{1 + (3 s_{\max})^2}$, vertical implicit weight $\beta_{\mathrm{HEVI}} = 0.60$) are integrated using asymmetric RK3 stage Courant multipliers $(1.18, 1.24, 1.00)$ across stages $0, 1, 2$ (`resolve_rk3_stage_n_ac`). Over steep terrain, horizontal pressure gradients apply a cancellation-free `expm1` symmetric-difference formulation $(f_{z,\mathrm{avg}}, f_{z,\mathrm{dif}})$ derived from Klemp (2011) hydrostatic exponential weights alongside a $0.15$ upwind-biased $\theta_m$ edge reconstruction, horizontal mass flux uses forward off-centering $U_h^{(k)}$, and explicit vertical advection of $\theta_m$ at interior interfaces $k + \tfrac{1}{2}$ uses the conservative MPAS-A third-order upwind-biased flux reconstruction ($\beta_v = 0.25$; Skamarock & Gassmann, 2011, Eq. 5; Skamarock et al., 2012, Eq. 20) to damp grid-scale $2\Delta z$ vertical computational modes without static vertical diffusion. Because this flux is stepped forward once per acoustic sub-step, it carries the second-order time correction of Lax & Wendroff (1960), which has no free coefficient; without it, waves of about four layers grow in strong updrafts:

$$
\begin{aligned}
a_0 &= -\frac{\rho_{\mathrm{tot},c_0} g}{2 p_{c_0}}\Delta z_{10}, \qquad a_1 = +\frac{\rho_{\mathrm{tot},c_1} g}{2 p_{c_1}}\Delta z_{10}, \\
f_{z,\mathrm{avg}} &= 1 + \frac{\operatorname{expm1}(a_1) + \operatorname{expm1}(a_0)}{2}, \qquad f_{z,\mathrm{dif}} = \operatorname{expm1}(a_1) - \operatorname{expm1}(a_0), \\
\mathrm{pgf}_e^{(k)} &= -\frac{f_{z,\mathrm{avg}}\big(p_{c_1}^{(k)} - p_{c_0}^{(k)}\big) + f_{z,\mathrm{dif}}\,\frac{1}{2}\big(p_{c_1}^{(k)} + p_{c_0}^{(k)}\big)}{\bar{\rho}_{\mathrm{tot},e}\,d_e}, \\
U_h^{(k)} &= \bar{m}_e\big(1.10\,u^{(k+1)} - 0.10\,u^{(k)}\big), \qquad p^{(k)} = p_s + \frac{\gamma_d p_s}{\Theta_{m,s}}\big(\Theta_m^{(k)} - \Theta_{m,s}\big), \\
\theta_{m,k+1/2}^{\mathrm{up}} &= \frac{7(\theta_{m,k} + \theta_{m,k+1}) - (\theta_{m,k-1} + \theta_{m,k+2})}{12} - \frac{\beta_v\,\operatorname{sgn}(\Omega_{k+1/2})}{12}\Big[3(\theta_{m,k+1} - \theta_{m,k}) - (\theta_{m,k+2} - \theta_{m,k-1})\Big] - \frac{\Delta t_{\mathrm{ac}}\,\Omega_{k+1/2}}{m_k + m_{k+1}}(\theta_{m,k+1} - \theta_{m,k}), \\
n_{\mathrm{ac},s} &= \max\!\left(1,\ \left\lceil\frac{\Delta\tau_s}{\lambda_{\mathrm{CFL},s}\,\Delta t_{\mathrm{ac,max}}}\right\rceil\right), \qquad \lambda_{\mathrm{CFL}} = (1.18,\ 1.24,\ 1.00)
\end{aligned} \tag{8.6}
$$

Vertical acoustic waves reduce via the linearized equation of state to an $(N_z - 1)$-layer tridiagonal Helmholtz system for $\delta\Omega_k$. Using the third-stage time-averaged mass fluxes $(\bar{U}_h, \bar{\Omega})$, all moisture, aerosol, chemistry, $\mathrm{CO}_2$, and water-isotope tracers are advected in a single batched Zalesak (1979) Flux-Corrected Transport pass (`fct_advect_scvt_batch`) combining an unconditionally monotone implicit-vertical Thomas donor-cell predictor with adaptive horizontal donor-cell substepping $n_{\mathrm{sub,FCT}}$ bounded by the horizontal outflow Courant limit $C_h \le 0.85$ (`_compute_fct_horiz_nsub`) and second-order horizontal / fourth-order vertical high-order fluxes with local-extremum limiters $C_h, C_z \in [0, 1]$, ensuring strict non-negativity and mass conservation:

$$
\begin{aligned}
a_k\,\delta\Omega_{k-1} + b_k\,\delta\Omega_k + c_k\,\delta\Omega_{k+1} &= r_{\Omega,k}, \qquad m^{(k+1)} = m^\dagger - \beta_{\mathrm{HEVI}}\Delta t_{\mathrm{ac}}\Delta\delta\Omega, \\
C_{h,\max} &= \max_{c,k}\left(\frac{\Delta t_{\mathrm{adv}}}{m_{c,k}^{\mathrm{old}} A_c}\sum_{e\in E(c)}\max\big(s_{c,e} l_e \bar{U}_{h,e,k},\ 0\big)\right), \qquad n_{\mathrm{sub,FCT}} = \max\!\left(1,\ \left\lceil\frac{s_{\mathrm{safe}}\,C_{h,\max}}{0.85}\right\rceil\right)
\end{aligned} \tag{8.7}
$$

where $s_{\mathrm{safe}} = 1.15$ on GPU backends (sampled periodically to avoid pipeline flushes) and $1.0$ on CPU.

Horizontal velocity staggering is selectable via `[grid] atmos_grid_mode` (`src/aoba/scvt_ac_grid.py`, `src/aoba/kernels_ac_grid.py`):

| `atmos_grid_mode` | Horizontal Velocity Layout | Coriolis / Pressure Coupling | Primary Properties |
| :--- | :--- | :--- | :--- |
| `"c"` | Voronoi normal `u_edge` | Skew-symmetric TRiSK weights $w_{e,e'}$ | Energy-conserving Ringler et al. (2010) C-grid formulation preserving baroclinic storm-track variance |
| `"ac"` *(default)* | Dual C-grid normal `u_edge` + cell-centered 3D tangent $\mathbf{u}_{\mathrm{xyz}}$ | Exact $\mathbf{f}\times\mathbf{u}_{\mathrm{xyz}}$ + full compact C-grid PGF + blended fourth-order Coriolis deconvolution and upper-atmosphere $\ker(\mathcal{R}_{\mathrm{exact}})$ PGF damping + discrete Helmholtz coupling | Zero TRiSK weights; sixth-order A-grid tangent hyperviscosity ($c_{6,u} = 7.5\times 10^{-4}$); end-of-step fourth-order A-grid nullspace filtering ($\alpha_{\mathrm{null}} = 0.06$) |
| `"a"` | Cell-centered 3D tangent Cartesian $\mathbf{u}_{\mathrm{xyz}}$ | Local Cartesian Coriolis + Rhie–Chow edge flux stabilization | Adaptive upwind momentum advection; zero TRiSK; fourth-order biharmonic checkerboard damping |

In the `"ac"` formulation, C-grid edges retain the full compact two-point pressure gradient $\mathrm{pgf}_e$ throughout the troposphere ($w_{\mathrm{lid},k} = 0$, $z \le 30\ \mathrm{km}$) and blend fourth-order Coriolis deconvolution $(1 - w_{\mathrm{lid},k})\,\mathcal{P}(\mathbf{F}_{\mathrm{cor},A,k})$ with upper-atmosphere $\ker(\mathcal{R}_{\mathrm{exact}})$ pressure-gradient damping $-w_{\mathrm{lid},k}\,\mathrm{pgf}_{s,k}$ across high-top domains ($z_{\mathrm{top}} > 32\ \mathrm{km}$), where $w_{\mathrm{lid},k}$ combines the asymmetric vertical-velocity sponge saturation ($w_{\mathrm{sp},k}$) and the $30\text{--}45\ \mathrm{km}$ rarefaction ramp ($w_{\mathrm{hi},k}$). Under exact A-grid geostrophic balance ($\mathbf{F}_{\mathrm{cor},A} = -\mathcal{R}_{\mathrm{exact}}(\mathrm{pgf}_s)$), the net edge residual equals $(1 - w_{\mathrm{lid},k})\,\mathbf{n}_2(\mathrm{pgf}_{s,k})$ identically (fourth-order small below $30\ \mathrm{km}$, and $0.02\,\mathbf{n}_2$ aloft for $w_{\mathrm{lid}} = 0.98$):

$$
\begin{aligned}
\gamma_{\mathrm{asym},k} &= \max\!\big(\tfrac{1}{2}(\gamma_{w,k-1/2} + \gamma_{w,k+1/2}) - 1.25\,\max(\gamma_{c,k}, \gamma_{c,k+1}),\ 0\big), \\
w_{\mathrm{sp},k} &= 0.98\,\big(1 - \exp(-2\,\Delta t_{\mathrm{dyn}}\,\gamma_{\mathrm{asym},k})\big), \\
w_{\mathrm{hi},k} &= \begin{cases} 0.98\,\mathrm{clip}\!\left(\dfrac{z_k - 30\ \mathrm{km}}{15\ \mathrm{km}},\, 0,\, 1\right)^2, & z_{\mathrm{top}} > 32\ \mathrm{km}, \\ 0, & z_{\mathrm{top}} \le 32\ \mathrm{km}, \end{cases} \qquad w_{\mathrm{lid},k} = \max(w_{\mathrm{sp},k}, w_{\mathrm{hi},k}), \\
\mathbf{s}_{C,k} &= (1 - w_{\mathrm{lid},k})\,\mathcal{P}(\mathbf{F}_{\mathrm{cor},A,k}) - w_{\mathrm{lid},k}\,\mathrm{pgf}_{s,k}, \\
\big(\partial_t u_C\big)_{\mathrm{slow,ac},k} &= \mathcal{P}(\mathbf{F}_{A,\mathrm{slow,inv},k}) + \big(\mathbf{s}_{C,k} - \mathcal{P}(\mathcal{R}_{\mathrm{exact}}(\mathbf{s}_{C,k}))\big) + D_{u,C,k} + F_{\mathrm{phys},C,k}
\end{aligned} \tag{8.7a}
$$

where $\mathcal{R}_{\mathrm{exact}}$ is metric-exact cell reconstruction, $\mathcal{P}$ is cell-to-edge normal projection, $\gamma_{w,k\pm 1/2}$ and $\gamma_{c,k}$ are the vertical-velocity and horizontal-momentum Rayleigh sponge rates, $\mathrm{pgf}_{s,k}$ is the linearized stage initial edge pressure gradient, $D_{u,C,k}$ is C-grid viscous and divergence damping, and $F_{\mathrm{phys},C,k}$ is external physical forcing.

Both `"a"` and `"ac"` represent cell-centered horizontal velocity $\mathbf{u}_{A,c} \in \mathbb{R}^3$ in global 3D Earth-centered Cartesian coordinates constrained to the local spherical tangent plane at $(\lambda_c, \phi_c)$, eliminating polar coordinate singularities via tangent projection $\mathcal{T}_c$, cell-to-edge normal projection $\mathcal{P}$, and the Peixoto and Barros (2013) metric-exact $2\times 2$ least-squares edge-to-cell reconstruction $\mathcal{R}_{\mathrm{exact}}$ precomputed in CPU `float64` (reproducing arbitrary uniform tangent vector fields to machine precision on irregular pentagon/hexagon Voronoi cells):

$$
\begin{aligned}
\hat{\mathbf{e}}_{\lambda,c} &= (-\sin\lambda_c,\ \cos\lambda_c,\ 0), \qquad \hat{\mathbf{e}}_{\phi,c} = (-\sin\phi_c\cos\lambda_c,\ -\sin\phi_c\sin\lambda_c,\ \cos\phi_c), \\
\hat{\mathbf{r}}_c &= (\cos\phi_c\cos\lambda_c,\ \cos\phi_c\sin\lambda_c,\ \sin\phi_c), \qquad \mathcal{T}_c(\mathbf{v}) = \mathbf{v} - (\mathbf{v}\cdot\hat{\mathbf{r}}_c)\hat{\mathbf{r}}_c, \\
\mathcal{P}(\mathbf{u}_A)_e &= \frac{1}{2}\big(\mathbf{u}_{A,c_0(e)} + \mathbf{u}_{A,c_1(e)}\big)\cdot\hat{\mathbf{n}}_e, \\
\mathbf{M}_c &= \sum_{e\in E(c)}\frac{A_e}{A_c}\begin{pmatrix}\alpha_{c,e}^2 & \alpha_{c,e}\beta_{c,e} \\ \alpha_{c,e}\beta_{c,e} & \beta_{c,e}^2\end{pmatrix}, \qquad \alpha_{c,e} = \hat{\mathbf{n}}_e\cdot\hat{\mathbf{e}}_{\lambda,c}, \qquad \beta_{c,e} = \hat{\mathbf{n}}_e\cdot\hat{\mathbf{e}}_{\phi,c}, \\
\mathbf{w}_{c,e}^{\mathrm{rec}} &= \frac{A_e}{A_c}\Big[\big(M_{c,\lambda\lambda}^{-1}\alpha_{c,e} + M_{c,\lambda\phi}^{-1}\beta_{c,e}\big)\hat{\mathbf{e}}_{\lambda,c} + \big(M_{c,\phi\lambda}^{-1}\alpha_{c,e} + M_{c,\phi\phi}^{-1}\beta_{c,e}\big)\hat{\mathbf{e}}_{\phi,c}\Big], \qquad \mathcal{R}_{\mathrm{exact}}(u_e)_c = \sum_{e\in E(c)}\mathbf{w}_{c,e}^{\mathrm{rec}}\,u_e
\end{aligned} \tag{8.7c}
$$

where $\hat{\mathbf{n}}_e$ is the unit 3D geodesic tangent vector at edge $e$ pointing from $c_0(e)$ to $c_1(e)$. On this collocated A-grid, the inviscid slow tendency combines exact point-local spherical Coriolis acceleration (zero nonlocal TRiSK stencil and zero Rossby deformation distortion), CFL-clamped covariant 3D horizontal advection with adaptive upwind weight $w_{\mathrm{upw},e}$ ($w_{\mathrm{upw},0} = 0.0$), and locally CFL-bounded upwind-biased vertical momentum advection:

$$
\begin{aligned}
\left(\frac{\partial\mathbf{u}_{A,c}}{\partial t}\right)_{\mathrm{Cor}} &= -f_c\,\big(\hat{\mathbf{r}}_c \times \mathbf{u}_{A,c}\big), \\
u_{f,\mathrm{eff},e} &= \frac{u_{\mathrm{face},e}}{\max\!\big(|u_{\mathrm{face},e}|\Delta\tau / (0.60\,d_e),\ 1\big)}, \qquad w_{\mathrm{upw},e} = \operatorname{clamp}\!\left(0.50\max\!\left(\frac{|u_{f,\mathrm{eff},e}|\Delta\tau}{d_e} - 0.35,\ 0\right),\ w_{\mathrm{upw},0},\ 0.50\right), \\
\mathbf{u}_{A,e}^{\mathrm{upw}} &= \frac{1}{2}\big(\mathbf{u}_{A,c_0} + \mathbf{u}_{A,c_1}\big) - w_{\mathrm{upw},e}\operatorname{sgn}(u_{f,\mathrm{eff},e})\big(\mathbf{u}_{A,c_1} - \mathbf{u}_{A,c_0}\big), \\
\left(\frac{\partial\mathbf{u}_{A,c}}{\partial t}\right)_{\mathrm{adv},h} &= -\mathcal{T}_c\!\Big(\nabla_{\mathrm{SCVT}}\cdot\big(u_{f,\mathrm{eff}}\,\mathbf{u}_{A,e}^{\mathrm{upw}}\big) - \mathbf{u}_{A,c}\,\nabla_{\mathrm{SCVT}}\cdot u_{f,\mathrm{eff}}\Big), \\
\tilde{w}_k &= \frac{\Omega_k}{\rho_{d,\mathrm{int},k}}, \qquad \mathrm{CFL}_{z,k} = \frac{|\tilde{w}_k|\Delta\tau}{\Delta z_{w,k}}, \qquad \tilde{w}_{\mathrm{eff},k} = \frac{\tilde{w}_k}{\max(\mathrm{CFL}_{z,k}/0.40,\ 1)}, \qquad \beta_{\mathrm{upw},k} = \min(0.35 + 1.5\,\mathrm{CFL}_{z,k},\ 1), \\
F_{z,k} &= \frac{1}{2}\Big[(1 - \beta_{\mathrm{upw},k})\tilde{w}_{\mathrm{eff},k}\big(\mathbf{u}_{A,k} + \mathbf{u}_{A,k-1}\big) + \beta_{\mathrm{upw},k}\big(\tilde{w}_{\mathrm{eff},k}^+\mathbf{u}_{A,k-1} + \tilde{w}_{\mathrm{eff},k}^-\mathbf{u}_{A,k}\big)\Big], \qquad \left(\frac{\partial\mathbf{u}_{A,k}}{\partial t}\right)_{\mathrm{adv},z} = -\mathcal{T}_c\!\left(\frac{F_{z,k+1} - F_{z,k}}{\Delta z_{c,k}}\right)
\end{aligned} \tag{8.7d}
$$

When `enable_scvt_ws3_vertical_momentum = true` (default false), vertical momentum advection for host SCVT horizontal velocity ($\mathbf{u}_A$ in modes a and ac, edge velocity $u_C$ in mode c) and interface vertical velocity $w$ replaces the upwind-biased first-order difference above with non-uniform three-point Lagrange quadratic upwind reconstruction at the midpoint faces (following Wicker & Skamarock, 2002; Skamarock et al., 2012), reducing numerical vertical diffusion of shear, upper-tropospheric jets, and stratospheric waves. At interior levels ($0 < k < N_z - 1$), both faces are upwinded using the cell-centered CFL-bounded velocity $\tilde{w}_{\mathrm{eff},c} = 0.5(\tilde{w}_{\mathrm{eff},u} + \tilde{w}_{\mathrm{eff},d})$ so two-grid-interval ($2\Delta z$) mode growth remains non-positive under arbitrary $\partial w/\partial z$:

$$
\begin{aligned}
L_d &= \frac{0.5\,s_1 + s_2}{2(s_1 + s_2)}, \qquad L_u = \frac{0.5\,s_1 + s_2}{2\,s_2}, \qquad L_{u2} = 1 - L_d - L_u, \\
q_f &= L_d\,q_d + L_u\,q_u + L_{u2}\,q_{u2}, \\
\left(\frac{\partial q}{\partial t}\right)_{\mathrm{adv},z} &= -\frac{\tilde{w}_{\mathrm{eff},c}\,(q_{f,u} - q_{f,d})}{0.5(s_u + s_d)}
\end{aligned} \tag{8.7k}
$$

where $s_1$ is the vertical spacing across the target face between the first upwind node $q_u$ and downwind node $q_d$, $s_2$ is the spacing between $q_u$ and the second upwind node $q_{u2}$, and $q_f$ falls back to the two-point midpoint average $0.5(q_d + q_u)$ at boundary faces lacking a second upwind level. On uniform grids, $(L_d, L_u, L_{u2}) = (3/8, 6/8, -1/8)$; on arbitrary stretched vertical grids, $q_f$ reproduces quadratic profiles identically. Interface vertical velocity $w$ applies the same stencil across cell-center faces with directional Courant cap $0.45$, while horizontal velocity uses $0.40$ and one-sided inflow advection at the bottom ($k = 0$) and top ($k = N_z - 1$) boundaries.

In pure collocated `"a"` mode (`step_scvt_agrid_rk3_hevi`), mass and potential-temperature fluxes during each of the $n_{\mathrm{ac}}$ acoustic substeps are driven by a Rhie and Chow (1983) fourth-order pressure-stabilized edge velocity ($\alpha_{\mathrm{RC}} = 1.0$) that eliminates checkerboard pressure–velocity decoupling:

$$
u_{\mathrm{RC},e}^{(m+1)} = \mathcal{P}\big(\mathbf{u}_A^{(m+1)}\big)_e + \frac{\alpha_{\mathrm{RC}}\Delta t_{\mathrm{ac}}}{1 + \Delta t_{\mathrm{ac}}\gamma_{r,c}}\Big[\mathrm{pgf}_e^{(m)} - \mathcal{P}\big(\mathcal{R}_{\mathrm{exact}}(\mathrm{pgf}^{(m)})\big)_e\Big] \tag{8.7e}
$$

In hybrid `"ac"` mode (`step_scvt_ac_rk3_hevi`), linearity of $\mathcal{R}_{\mathrm{exact}}$ allows advancing only the scalar normal velocity $u_{C,e}$ inside the $n_{\mathrm{ac}}$-substep acoustic loop (using Eq. 8.7a) and telescoping the exact $n_{\mathrm{ac}}$-substep acoustic and Rayleigh sponge increment onto $\mathbf{u}_A$ once per RK3 stage (`_closed_form_ac_stage_u_xyz`), together with scale-selective sixth-order tangent hyperviscosity ($c_{6,u} = 7.5\times 10^{-4}/\Delta t_{\mathrm{dyn}}$) and reconstructed C-grid second- and fourth-order divergence damping ($D_C = \nabla_{\mathrm{SCVT}}\cdot u_C$):

$$
\begin{aligned}
\alpha_k &= (1 + \Delta t_{\mathrm{ac}}\gamma_{r,c,k})^{-1}, \qquad S_{\Delta t,k} = \Delta t_{\mathrm{ac}}\sum_{m=1}^{n_{\mathrm{ac}}}\alpha_k^m, \\
\mathbf{u}_{A,k}^{\mathrm{stage}} &= \mathcal{T}_c\!\Big[\alpha_k^{n_{\mathrm{ac}}}\mathbf{u}_{A,k}^0 + S_{\Delta t,k}\mathbf{F}_{A,\mathrm{slow},k} + \mathcal{R}_{\mathrm{exact}}\big(u_{C,k}^{\mathrm{new}} - \alpha_k^{n_{\mathrm{ac}}}u_{C,k}^0 - S_{\Delta t,k}F_{C,\mathrm{slow},k}\big)\Big], \\
\mathcal{D}_{\mathbf{u}_A} &= c_{6,u}\,\Delta c_{\min}^6\,\big(\mathcal{T}_c\nabla_{\mathrm{SCVT}}^2\big)^3\mathbf{u}_A + \mathcal{R}_{\mathrm{exact}}\!\big(\nu_{\mathrm{div}}\nabla_e D_C - \nu_{4,\mathrm{div}}\nabla_e\nabla_{\mathrm{SCVT}}^2 D_C\big)
\end{aligned} \tag{8.7f}
$$

Following horizontal Smagorinsky mixing, total water $q_n$ passes through a monotone, mass-conserving, curvature-gated sixth-order filter (`apply_scvt_monotone_qn_hyper6`, $c_{6,q} = 7.5\times 10^{-4}$, active only on edges where the discrete Laplacian reverses sign, $L_1(q)_{c_0} L_1(q)_{c_1} < 0$, and downgradient flux satisfies $F_e\,\Delta q_e < 0$, following Xue, 2000) to remove $2\Delta x$ moisture zigzags in divergent or subsiding regions without damping monotone fronts or cloud boundaries. Once at the end of each complete three-stage RK3 host dynamical step $\Delta t_{\mathrm{dyn}}$, `"ac"` mode executes (i) a fourth-order $\ker(\mathcal{P})$ nullspace filter (`_damp_agrid_checkerboard_nullspace`, $\alpha_{\mathrm{null}} = 0.06$) removing subgrid modes invisible to C-grid divergence while leaving smooth geostrophic flow ($\mathcal{N}(\mathbf{u}_A) \approx \mathbf{0}$) untouched, and (ii) sequential two-way Hodge–Helmholtz rotational and divergent coupling (`couple_ac_helmholtz`, $\gamma_{\mathrm{rot}} = 0.04$, $\gamma_{\mathrm{div}} = 0.12$), where $\Delta\zeta_v$ corrects $u_C$ along primal Voronoi edges without altering cell divergence and the updated $u_C^{\mathrm{out}}$ synchronizes $\mathbf{u}_A$ divergence:

$$
\begin{aligned}
\mathcal{N}(\mathbf{u}_A) &= \mathbf{u}_A - \mathcal{R}_{\mathrm{exact}}\!\big(\mathcal{P}(\mathbf{u}_A)\big), \qquad \mathbf{u}_A \leftarrow \mathcal{T}_c\!\big(\mathbf{u}_A - \alpha_{\mathrm{null}}\,\mathcal{N}(\mathcal{N}(\mathbf{u}_A))\big), \\
\Delta\zeta_v &= \zeta_v\!\big(u_C - \mathcal{P}(\mathbf{u}_A)\big), \qquad u_{C,e}^{\mathrm{out}} = u_{C,e} - \gamma_{\mathrm{rot}}\,d_{\min}^2\,\frac{\Delta\zeta_{v_1(e)} - \Delta\zeta_{v_0(e)}}{\max(l_e,\ 100\ \mathrm{m})}, \\
\Delta D_c &= \nabla_{\mathrm{SCVT}}\cdot\big(\mathcal{P}(\mathbf{u}_A) - u_C^{\mathrm{out}}\big)_c, \qquad \mathbf{u}_{A,c}^{\mathrm{out}} = \mathcal{T}_c\!\Big(\mathbf{u}_{A,c} + \gamma_{\mathrm{div}}\,d_{\min}^2\,\mathcal{R}_{\mathrm{exact}}(\nabla_e \Delta D)_c\Big)
\end{aligned} \tag{8.7g}
$$

When $z_{\mathrm{top}} \ge 68\ \mathrm{km}$, upper-mesospheric molecular viscosity on $\mathbf{u}_A$ is evaluated from Sutherland's law activated smoothly above $62\ \mathrm{km}$ (capped at $40.0\ \mathrm{m^2\ s^{-1}}$) and integrated implicitly in conservation-preserving increment tridiagonal form $(I + L)\Delta\mathbf{u}_A = -L\mathbf{u}_A$ followed by tangent projection $\mathcal{T}_c$:

$$
\mu_{\mathrm{dyn}}(T) = \frac{1.458\times 10^{-6}\,T^{3/2}}{T + 110.4}, \qquad w_{\mathrm{mol}}(z) = \sigma\!\left(\frac{z\ [\mathrm{km}] - 62.0}{4.0}\right), \qquad \nu_{\mathrm{mol}} = \min\!\left(\frac{\mu_{\mathrm{dyn}}(T)}{\max(\rho_d,\ 10^{-7})},\ 40.0\right)w_{\mathrm{mol}}(z) \tag{8.7h}
$$

### 8.3 Embedded CRM RK3–HEVI Core, High-Top Lid & Standalone RCE Driver (`src/aoba/crm.py`)

The embedded CRM (doubly periodic 2D/3D Arakawa C-grid / Charney–Phillips, configurable horizontal spacing $\Delta x = \Delta y$ via `[grid] crm_dx`, default $2\ \mathrm{km}$) integrates the same RK3–HEVI compressible Euler equations as the host. Horizontal momentum advection uses the third-order Wicker–Skamarock upwind-biased flux difference. Vertical momentum advection uses first-order upwind differences with a Courant limit of $0.45$; for $u$ and $v$ these mix the horizontal-mean wind with a numerical diffusivity $\langle|w|\rangle\,\Delta z/2$ even where $\langle w\rangle = 0$. With `enable_crm_ws3_vertical_momentum = true` (default false), $u$ and $v$ use the third-order flux difference in the vertical as well, with centered face values at the lowest and highest interior interfaces and the same Courant limit. $\theta_m$ uses fourth-order centered plus $0.25$ upwind dissipation, and all scalar tracers use 3D Zalesak FCT (fourth-order horizontal and vertical high-order fluxes). Horizontal subgrid turbulence uses the 3D Smagorinsky–Lilly SGS scheme of Section 6.4 with light background numerical viscosity $\nu_{\mathrm{bg}} = 0.001\,\Delta x\Delta y/10$ subject to the explicit CFL diffusivity cap $\nu_{\max} = 0.12 / [\Delta t_{\mathrm{sub}}(\Delta x^{-2} + \mathbb{I}_{N_y > 1}\Delta y^{-2})]$, and vertical turbulence uses the MYNN 2.5 scheme of Section 6.3.

With `enable_crm_rk3_tracer_transport = false`, the high-order tracer fluxes $\mathbf{F}_H$ use the field at the start of the step, $q^n$, with the monotone limit of Zalesak (1979). One forward step with centered fluxes has a negative diffusivity of about $U^2\Delta t/2$, where $U$ is the wind relative to the moving CRM frame, so it amplifies waves carried through the grid. With `enable_crm_rk3_tracer_transport = true` (default true for 3D CRMs; 2D CRMs with `crm_ny = 1` fall back automatically to single-stage Zalesak FCT), $\mathbf{F}_H$ is instead evaluated at the third stage of the Wicker and Skamarock (2002) RK3 scheme, and the limiter only prevents negative values:

$$
\begin{aligned}
\rho^{(s)} q^{(s)} &= \rho_d^{n} q^{n} - \frac{\Delta t}{4 - s}\,\nabla\!\cdot\mathbf{F}_H\big(q^{(s-1)}\big), \qquad \rho^{(s)} = \rho_d^{n} + \frac{\rho_d^{n+1} - \rho_d^{n}}{4 - s}, \qquad s = 1, 2, \quad q^{(0)} = q^{n}, \\
\rho_d^{n+1} q^{n+1} &= \rho_d^{n+1} q^{\mathrm{td}} - \Delta t\,\nabla\!\cdot\Big[C\,\Big(\mathbf{F}_H\big(q^{(2)}\big) - \mathbf{F}_L\big(q^{n}\big)\Big)\Big], \qquad q^{\max} = \infty, \quad q^{\min} = 0
\end{aligned} \tag{8.7j}
$$

where $\mathbf{F}_L$ is the upwind flux limited by the exact conservative horizontal Courant emptying factor $c_{\mathrm{out}} = \min\!\big(1,\ \rho_d^n / [\Delta t\,\dot{m}_{\mathrm{out}}]\big)$ (preventing negative donor undershoots and non-conservative clamping whenever the 2D horizontal Courant number exceeds unity under strong vertical wind shear, while reducing identically to $1$ for $\mathrm{CFL}_h \le 1$), $q^{\mathrm{td}}$ the upwind solution, and $C$ the Zalesak correction factor. Column mass is conserved to round-off.

To relax the horizontal advective CFL constraint under strong mean winds, an exact Galilean column-mean translation $(\bar{u}_k, \bar{v}_k)$ is subtracted per host column prior to sub-cycling (so horizontal CFL depends solely on eddy velocity $\mathbf{u}'_h = \mathbf{u}_h - \overline{\mathbf{u}}_h$) and restored afterward. Dimensionally consistent Coriolis forcing acts on horizontal perturbation winds $(u', v')$ in 3D (disabled in 1D/2D). When running in superparameterized mode under a high model top ($z_{\mathrm{top}} > 36\ \mathrm{km}$), CRM dynamics, MYNN turbulence, and microphysics execute strictly over `[0 : k_top_crm]` where $k_{\mathrm{top,crm}} = \min\{k : \zeta_{w,k} \ge 28\ \mathrm{km}\}$ ($k_{\mathrm{top,crm}} = 44$, $\zeta_{w,44} = 28.011\ \mathrm{km}$ on the 64-layer $90\ \mathrm{km}$ grid) with a rigid lid $w_{k_{\mathrm{lid}}} = 0$, a $7\ \mathrm{km}$ quadratic perturbation-only Rayleigh sponge ($\tau_{\mathrm{lid}} = 600\ \mathrm{s}$) above $z_{\mathrm{sb}} = \max(z_{\mathrm{lid}} - 7000\ \mathrm{m}, 0.72 z_{\mathrm{lid}})$, quiescent host-plus-radiation advance above $k_{\mathrm{lid}}$, and resolved upward gravity-wave stress extraction $\boldsymbol{\tau}_{\mathrm{lid}}$ beneath the sponge base:

$$
\begin{aligned}
\gamma_{\mathrm{lid}}(\zeta) &= \frac{1}{\tau_{\mathrm{lid}}}\sin^2\!\left(\frac{\pi}{2}\operatorname{clamp}\!\left(\frac{\zeta - z_{\mathrm{sb}}}{z_{\mathrm{lid}} - z_{\mathrm{sb}}},\ 0,\ 1\right)\right), \\
\boldsymbol{\tau}_{\mathrm{lid}} &= \operatorname{clamp}\!\left(+\overline{\rho_d\,\mathbf{u}'_h w'}_{[k_{\mathrm{lid}}-4 : k_{\mathrm{lid}}-1]},\ -0.25,\ +0.25\right)\ [\mathrm{Pa}]
\end{aligned} \tag{8.7i}
$$

In the convective gray zone ($N_x > 1$ or $N_y > 1$), whenever surface buoyancy flux $B_{\mathrm{sfc}} > 0$ or surface evaporation $E_{\mathrm{sfc}} > 0$ produces unresolved subgrid boundary-layer thermals, self-extinguishing Deardorff (1970) thermal and synchronous water-vapor perturbations are seeded across the lowest eight model layers ($w_z = (1.0, 0.90, 0.80, 0.68, 0.55, 0.42, 0.30, 0.18)$) using a shared zero-mean, unit-variance Gaussian spatial field $\eta_{i,j}$ (with exact mass-weighted zero horizontal mean $\overline{\rho_d\,\delta\theta'_m} = 0$, $\overline{\rho_d\,\delta q'_v} = 0$, and $q_n = q_v + q_c + q_i$) so warm thermals are coherently moist updrafts:

$$
\begin{aligned}
w_* &= \big(\max(B_{\mathrm{sfc}}, 0)\,z_{\mathrm{ref}}\big)^{1/3}, \qquad \theta_* = \frac{\max(B_{\mathrm{sfc}}, 0)\,\theta_0 / g}{\max(w_*, 0.10)}, \qquad q_{v*} = \frac{\max(E_{\mathrm{sfc}}, 0)/\rho_{d,0}}{\max(w_*, 0.10)}, \\
f_{\mathrm{gz}} &= \frac{\Delta x_{\mathrm{eff}}^2}{\Delta x_{\mathrm{eff}}^2 + L_{\mathrm{th}}^2}, \qquad \Delta x_{\mathrm{eff}} = \max(\Delta x_{\mathrm{CRM}}, \Delta y_{\mathrm{CRM}}), \\
\sigma_{\theta} &= \max\!\Big(\min(1.6\,f_{\mathrm{gz}}\,\theta_*,\ 1.10\ \mathrm{K}) - \operatorname{std}_{2\times 2}(\theta'_{m,0}),\ 0\Big), \\
\sigma_{q_v} &= \max\!\Big(\min(1.2\,f_{\mathrm{gz}}\,q_{v*},\ 2.0\times 10^{-3}) - \operatorname{std}_{2\times 2}(q'_{v,0}),\ 0\Big)
\end{aligned} \tag{8.7b}
$$

where $z_{\mathrm{ref}} = 1000\ \mathrm{m}$, $\theta_0 = 300\ \mathrm{K}$, $L_{\mathrm{th}} = 1000\ \mathrm{m}$, $\eta_{i,j}$ is smoothed by a periodic $3\times 3$ box filter prior to standardization, and $\operatorname{std}_{2\times 2}$ measures the horizontal standard deviation after $2\times 2$ local averaging. Seeding vanishes identically in stable nocturnal boundary layers ($B_{\mathrm{sfc}} \le 0$), at fine LES spacing ($\Delta x_{\mathrm{CRM}} \to 0$), and once resolved CRM thermal and moisture variance reaches the Deardorff target. A standalone periodic 3D CRM radiative–convective equilibrium driver (`step_coupled_crm_rce`; Wing et al., 2018; default $S_0 = 551.58\ \mathrm{W\ m^{-2}}$, $\mathrm{CO}_2 = 400\ \mathrm{ppmv}$) shares the same core.

### 8.4 Subgrid Orographic Blocking & Mountain Gravity-Wave Drag (`src/aoba/orography.py`)

Using the `Earth2014` subgrid orographic tensor $(\mu, \psi, \gamma, \sigma)$ from Eq. (2.7) wherever active topography satisfies $\mu > 10\ \mathrm{m}$ and $\sigma > 10^{-4}$, Lott and Miller (1997, Eqs. 7–22) low-level flow blocking and internal mountain gravity-wave drag are computed ($H_{nc} = 0.50$, $C_d = 1.00$, $G = 0.80$). Condensate-loaded moist virtual potential temperature $\theta_v$ yields the clamped squared buoyancy frequency $N_k^2 \in [2.5\times 10^{-5}, 10^{-3}]\ \mathrm{s^{-2}}$. From the angle $\Delta\psi = \theta_{\mathrm{wind}} - \psi$ between the low-level mean wind $(u_{\mathrm{low}}, v_{\mathrm{low}})$ and the major ridge axis, the elliptical directional factor $D_{\mathrm{dir}}$ is formed from the Lott–Miller anisotropy polynomials $(B(\gamma), C(\gamma))$; whenever nondimensional mountain height $H_n > H_{nc}$, implicit wake blocking acts below blocked depth $Z_b$:

$$
\begin{aligned}
\theta_v &= \theta_m\,\frac{1 + \delta_v q_v - q_c - q_i}{\max\big(1 + (R_v/R_d)q_v,\ 1\big)}, \qquad N_k^2 = \operatorname{clamp}\!\left(\frac{g}{\theta_{v,k}}\frac{\partial\theta_v}{\partial z},\ 2.5\times 10^{-5},\ 10^{-3}\right)\ [\mathrm{s^{-2}}], \\
B(\gamma) &= 1 - 0.18\gamma - 0.04\gamma^2, \qquad C(\gamma) = 0.48\gamma + 0.30\gamma^2, \\
D_{\mathrm{dir}} &= \operatorname{clamp}\!\left(\sqrt{(B\cos^2\Delta\psi + C\sin^2\Delta\psi)^2 + (B - C)^2\sin^2\Delta\psi\cos^2\Delta\psi},\ 0.05,\ 1.5\right), \\
H_n &= \frac{2\mu N_{\mathrm{low}}}{U_{\mathrm{low}}}, \qquad Z_b = 2\mu\,\max\!\left(1 - \frac{H_{nc}}{H_n},\ 0\right), \\
r_{\mathrm{blk}} &= C_d\frac{\sigma}{2\mu}D_{\mathrm{dir}}\sqrt{\frac{Z_b - z_{\mathrm{rel}}}{z_{\mathrm{rel}} + \mu}}\,|\mathbf{u}|, \qquad \left(\frac{\partial\mathbf{u}}{\partial t}\right)_{\mathrm{blk}} = -\frac{r_{\mathrm{blk}}}{1 + \Delta t\,r_{\mathrm{blk}}}\,\mathbf{u}
\end{aligned} \tag{8.8}
$$

The residual effective ridge height $h_{\mathrm{wave}} = \max(2\mu - Z_b, 0)$ launches mountain-wave momentum flux $\tau_{\mathrm{launch}}$ attenuated in the orographic gray zone by $f_{\mathrm{gz,og}}(\Delta x) = (\Delta x / L_{0,\mathrm{og}})^2 / [1 + (\Delta x / L_{0,\mathrm{og}})^2]$ ($L_{0,\mathrm{og}} = 25\ \mathrm{km}$, scaling $G_{\mathrm{eff}} = f_{\mathrm{gz,og}}(\Delta x)\,G$ across $k_{\mathrm{wave}}$, $\tau_{\mathrm{launch}}$, and $\tau_{\mathrm{sat}}$; controlled by `enable_oro_gwd`) upward subject to Lindzen saturation $\tau_{\mathrm{sat},k}$, an **open radiative upper boundary condition** ($\tau_{N_z} = \tau_{N_z - 1}$) allowing surviving waves to exit the model top without spurious top-layer deceleration, and a one-step projected-wind overshoot cap $|\Delta\mathbf{u}_{\mathrm{wave}}| \le 0.8\,u_{\mathrm{proj},c}/\Delta t$. Combined kinetic-energy frictional dissipation heating from both orographic and non-orographic gravity-wave drag ($\dot{\mathbf{u}}_{\mathrm{GWD}}$) is deposited into $\theta_m$ prior to host RK3–HEVI integration (Boville & Bretherton, 2003, Eq. 5; Shaw & Shepherd, 2007):

$$
\begin{aligned}
k_{\mathrm{wave}} &= G\,\frac{\sigma}{4\mu}\,D_{\mathrm{dir}}, \qquad \tau_{\mathrm{launch}} = f_{\mathrm{gz,og}}(\Delta x)\,\rho_{\mathrm{low}}\,k_{\mathrm{wave}}\,N_{\mathrm{low}}\,U_{\mathrm{low}}\,h_{\mathrm{wave}}^2, \\
\tau_{\mathrm{sat},k} &= H_{nc}^2\,\frac{\bar{\rho}_k\,k_{\mathrm{wave}}\,u_{\mathrm{proj}}^3}{N_k}, \qquad \tau_{N_z} = \tau_{N_z - 1}, \qquad \left(\frac{\partial\mathbf{u}}{\partial t}\right)_{\mathrm{wave},k} = -\min\!\left(\frac{\tau_k - \tau_{k+1}}{\rho_{d,k}\Delta z_k},\ \frac{0.8\,u_{\mathrm{proj},c}}{\Delta t}\right)\hat{\mathbf{u}}, \\
\Delta e_{\mathrm{GWD}} &= \max\!\Big(\frac{1}{2}\big(|\mathbf{u}_c|^2 - |\mathbf{u}_c + \Delta t\,\dot{\mathbf{u}}_{\mathrm{GWD}}|^2\big),\ 0\Big), \qquad \Delta\theta_{m,\mathrm{GWD}} = \min\!\left(\frac{\Delta e_{\mathrm{GWD}}}{c_{pd}},\ 2.0\right)\frac{1 + (R_v/R_d)q_v}{\max(\Pi,\ 0.005)}
\end{aligned} \tag{8.9}
$$

When subgrid elevation variance crosses an anisotropic ridge axis on the SCVT edge network (`compute_cross_ridge_edge_barrier`, `src/aoba/orography.py`), an unconditionally contractive implicit blocked-layer cross-ridge form drag acts on the normal edge wind $u_e$ below the dividing-streamline height $Z_{b,e}$ whenever $\bar{h}_e = 2\max(\sigma_{c_0}, \sigma_{c_1}) > 100\ \mathrm{m}$ ($c_{\mathrm{bar}} = 1.5$, $\tau_{\mathrm{bar}} = 900\ \mathrm{s}$), with gray-zone scaling $f_{\mathrm{gz,og}}(d_{c,e})$ and directional projection $\chi_{\perp,e}$ aligned with the principal terrain gradient axis $\psi_e$:

$$
\begin{aligned}
f_{\mathrm{gz,og}}(d_{c,e}) &= \frac{(d_{c,e}/L_{0,\mathrm{og}})^2}{1 + (d_{c,e}/L_{0,\mathrm{og}})^2}, \qquad \chi_{\perp,e} = (1 - \gamma_e) + \gamma_e\cos^2(\theta_{n,e} - \psi_e), \\
\sigma_e &= \max(\sigma_{c_0}, \sigma_{c_1}), \qquad \bar{h}_e = 2\sigma_e, \qquad z_{\mathrm{frac},k,e} = \operatorname{clamp}\!\left(\frac{Z_{b,e} - z_{\mathrm{rel},k,e}}{\max(Z_{b,e} + 0.25\,\bar{h}_e,\,50\ \mathrm{m})},\ 0,\ 1\right), \\
r_{\mathrm{bar},k,e} &= \mathbb{I}[\bar{h}_e > 100\ \mathrm{m}]\,\frac{c_{\mathrm{bar}}}{\tau_{\mathrm{bar}}}\,f_{\mathrm{gz,og}}(d_{c,e})\,\chi_{\perp,e}\,z_{\mathrm{frac},k,e}, \\
\left(\frac{\partial u}{\partial t}\right)_{\mathrm{bar},k,e} &= -\frac{r_{\mathrm{bar},k,e}}{1 + \Delta t\,r_{\mathrm{bar},k,e}}\,u_{k,e}
\end{aligned} \tag{8.9a}
$$

where $\gamma_e$ is the edge-averaged subgrid topographic anisotropy, $\theta_{n,e}$ is the unit normal azimuth across edge $e$, $\psi_e$ is the gradient axis of the rougher adjacent cell, and $Z_{b,e}$ is the edge blocked-layer depth.

### 8.5 Map-Free Non-Orographic Gravity-Wave Drag (`src/aoba/gravity_wave.py`)

When `enable_nonoro_gwd = true`, a $N_{\mathrm{bins}} = 17$ phase-speed spectrum ($c_m \in [-60, +60]\ \mathrm{m\ s^{-1}}$, spacing $\Delta c = 7.5\ \mathrm{m\ s^{-1}}$, characteristic horizontal wavenumber $k_h = 1.8\times 10^{-5}\ \mathrm{m^{-1}}$) is launched with gray-zone scaling $f_{\mathrm{gz,ng}}(\Delta x) = (\Delta x / L_{0,\mathrm{ng}})^2 / [1 + (\Delta x / L_{0,\mathrm{ng}})^2]$ ($L_{0,\mathrm{ng}} = 50\ \mathrm{km}$) from two purely physical sources without latitude-tuned source tables (Charron & Manzini, 2002; Beres et al., 2004, 2005; Richter et al., 2010):

1. **Frontal and isotropic background source (near $650\ \mathrm{hPa}$)**: Neighboring cell winds are first rotated into the local pole-twist-free 3D Cartesian tangent plane (`_compute_scvt_frontogenesis`) before evaluating Gauss–Green horizontal gradients for the 2D Hoskins (1982) frontogenesis function $F$. Where $F > 0.5 F_{\mathrm{th}}$ ($F_{\mathrm{th}} = 1.0\times 10^{-12}\ \mathrm{K^2\ m^{-2}\ s^{-1}}$), a directional frontal Gaussian spectrum ($\tau_{0,\mathrm{front}} = 2.2\times 10^{-3}\ \mathrm{Pa}$, width $\sigma_{\mathrm{fr}} = 30\ \mathrm{m\ s^{-1}}$, intermittency factor $c_{\mathrm{sat}} = 0.68$) is launched alongside a spatially uniform, map-free isotropic four-azimuth background spectrum ($\tau_{0,\mathrm{bg}} = 0.35\times 10^{-3}\ \mathrm{Pa}$; Scinocca, 2003; Orr et al., 2010). Bins with $|c_m - u_{\mathrm{src}}| \le 2\ \mathrm{m\ s^{-1}}$ are zeroed at launch and normalized so each orthogonal axis sums to its exact directional stress:

$$
\begin{aligned}
F &= -\theta_x^2 u_x - \theta_y^2 v_y - \theta_x\theta_y(v_x + u_y), \qquad A_{\mathrm{fr}} = \mathbb{I}[F > 0.5 F_{\mathrm{th}}]\,\sigma\!\left(2.5\,\frac{F - F_{\mathrm{th}}}{F_{\mathrm{th}}}\right), \\
G_m^{\mathrm{axis}} &= \mathbb{I}[|c_m - u_{\mathrm{src}}| > 2]\,\exp\!\left(-\frac{(c_m - u_{\mathrm{src}})^2}{2\sigma_{\mathrm{fr}}^2}\right), \\
\tau_{0,\mathrm{ew}}(c_m) &= \big(\tau_{0,\mathrm{bg}} + \tau_{0,\mathrm{front}} A_{\mathrm{fr}}\cos^2\Delta\varphi\big)\frac{G_m^{\mathrm{ew}}}{\sum_{m'}G_{m'}^{\mathrm{ew}}}, \qquad \tau_{0,\mathrm{ns}}(c_m) = \big(\tau_{0,\mathrm{bg}} + \tau_{0,\mathrm{front}} A_{\mathrm{fr}}\sin^2\Delta\varphi\big)\frac{G_m^{\mathrm{ns}}}{\sum_{m'}G_{m'}^{\mathrm{ns}}}
\end{aligned} \tag{8.10}
$$

2. **Convective source (CRM convective heating $Q_{\mathrm{conv}}$)**: From heating depth $h_d \in [1, 16]\ \mathrm{km}$ and layer-mean buoyancy frequency $N_h$, sets phase-speed width $\sigma_c$ and flux amplitude $\tau_{\mathrm{scale}}$ ($\tau_{0,\mathrm{conv}} = 2.0\times 10^{-3}\ \mathrm{Pa}$, $Q_{\mathrm{ref}} = 2.0\times 10^{-4}\ \mathrm{K\ s^{-1}}$, convective wave-generation efficiency $\epsilon_{\mathrm{conv}} = 0.25$), launching normalized Rayleigh spectra $S_m$ along both zonal and meridional axes from the heating top $k_{\mathrm{top}}$:

$$
\begin{aligned}
\sigma_c &= \operatorname{clamp}\!\left(\frac{N_h h_d}{\pi},\ 10,\ 60\right)\ [\mathrm{m\ s^{-1}}], \qquad \tau_{\mathrm{scale}} = \tau_{0,\mathrm{conv}}\,\min\!\left(\frac{Q_{\max}}{Q_{\mathrm{ref}}},\ 4\right)^2, \\
x_m &= \frac{|c_m - u_{\mathrm{src}}|}{\sigma_c}, \qquad S_m = x_m\,\exp\!\left(-\frac{x_m^2}{2}\right), \qquad \tau_{0,\mathrm{conv}}^{\mathrm{axis}}(c_m) = \frac{1}{2}\epsilon_{\mathrm{conv}}\tau_{\mathrm{scale}}\,\frac{S_m}{\sum_{m'} S_{m'}}
\end{aligned} \tag{8.11}
$$

Each bin propagates upward with complete absorption at critical levels ($(c_m - u_{w,k}) s_m \le 2\ \mathrm{m\ s^{-1}}$), spectral-bin-normalized broadband Doppler-spread saturation $\tau_{\mathrm{sat},k}(c_m)$ ($c_{\mathrm{ds}} = 26\ \mathrm{m\ s^{-1}}$; Hines, 1997; Scinocca, 2003), intermittency scaling $\mathrm{eff}_{\mathrm{gw}}$, an open radiating upper boundary, per-bin critical-level deceleration cap $|a_{m,k}| \le |c_m - u_k| / (2\Delta t)$, and total tendency ceiling $a_{\max,\mathrm{NGWD}} = 1.157\times 10^{-3}\ \mathrm{m\ s^{-2}}$ ($100\ \mathrm{m\ s^{-1}\ d^{-1}}$):

$$
\begin{aligned}
\hat{c}_{\mathrm{eff}} &= \frac{|c_m - u_{w,k}|}{1 + |c_m - u_{w,k}| / c_{\mathrm{ds}}}, \qquad \tau_{\mathrm{sat},k}(c_m) = \frac{k_h}{2(N_{\mathrm{bins}} - 1)}\,\frac{\rho_{w,k}}{N_{w,k}}\,\hat{c}_{\mathrm{eff}}^3, \\
\left(\frac{\partial u}{\partial t}\right)_{\mathrm{GWD},k} &= \operatorname{clamp}\!\left(\mathrm{eff}_{\mathrm{gw}}\sum_{m=1}^{N_{\mathrm{bins}}}\operatorname{clamp}\!\left(\frac{s_m\max(\tau_{\mathrm{in},m} - \tau_{\mathrm{out},m},\ 0)}{\rho_{d,k}\Delta z_{c,k}},\ -\frac{|c_m - u_k|}{2\Delta t},\ \frac{|c_m - u_k|}{2\Delta t}\right),\ -a_{\max,\mathrm{NGWD}},\ +a_{\max,\mathrm{NGWD}}\right)
\end{aligned} \tag{8.12}
$$

3. **Resolved SP-CRM lid wave-flux handoff (`k > k_top,CRM`)**: When an embedded CRM runs with a truncated lid (`crm_z_top < z_top`), resolved nonhydrostatic upward pseudomomentum fluxes $(\tau_{x,\mathrm{lid}}, \tau_{y,\mathrm{lid}}) = +\overline{\rho_d(\mathbf{u}' w')}$ beneath the sponge base propagate conservatively upward above $k_{\mathrm{top,CRM}}$ ($\partial_t\bar{\mathbf{u}} = -\rho_d^{-1}\partial_z\boldsymbol{\tau}$) using efficiency $\epsilon_{\mathrm{conv}} = 0.25$ and Lindzen wave-breaking saturation:

$$
(\tau_{x,\mathrm{lid}}, \tau_{y,\mathrm{lid}}) = +\overline{\rho_d(\mathbf{u}' w')}\big|_{k_{\mathrm{lid}}}, \qquad \tau_{\mathrm{sat,lid},k} = \frac{k_h}{2}\,\frac{\rho_{w,k}}{N_{w,k}}\,\hat{c}_{\mathrm{rel},k}^3 \tag{8.12b}
$$

with fixed intrinsic phase-speed envelope $\hat{c}_{\mathrm{rel},k} = \max(24.0 - (u_{\mathrm{proj},k} - u_{\mathrm{lid}}), 0)$, complete top-three-layer sponge deposition of surviving upward flux so top momentum flux vanishes cleanly, and automatic `sp_gw_mask` muting of parametric Beres convective GWD on columns that supply resolved SP-lid wave flux (`_deposit_sp_lid_gw_flux`):

$$
\hat{c}_{\mathrm{rel},k} = \max\!\big(24.0 - (u_{\mathrm{proj},k} - u_{\mathrm{lid}}),\ 0\big), \qquad \tau_{\mathrm{lid},k}^{\mathrm{eff}} = \epsilon_{\mathrm{conv}}\,|\boldsymbol{\tau}_{\mathrm{lid}}|, \qquad Q_{\mathrm{conv,Beres}} = (1 - \mathrm{sp\_gw\_mask})\,Q_{\mathrm{conv}} \tag{8.12c}
$$

### 8.6 Superparameterization Coupling, Convective Momentum Transport & Standalone Global CRM Mode (`src/aoba/coupled_model.py`, `src/aoba/turbulence.py`)

When `enable_superparam = true`, the embedded CRM integrates `n_crm_dyn_substeps` steps (default $12\times 60\ \mathrm{s}$) forced by host large-scale tendencies $(\partial\theta_m/\partial t)_{\mathrm{LS}}$ and $(\partial q_n/\partial t)_{\mathrm{LS}}$, then synchronizes back to the host via **exact mass-weighted averaging** that eliminates thermodynamic ratcheting drift, projects domain-mean CRM wind increments onto host edges via Eq. (2.6), and diagnoses convective heating $Q_{\mathrm{conv}}$ for the next Beres gravity-wave step. In 2D curtain mode (`crm_ny = 1`, `crm_nx > 1`), horizontal confinement and Coriolis projection can produce spurious anisotropic domain-mean convective momentum transport (CMT); when `enable_2d_crm_cmt = false` *(default)*, domain-mean CRM wind drifts during the nonhydrostatic substeps are restored cleanly back to the pre-step MYNN boundary-layer-relaxed profile $(\bar{u}_{\mathrm{mynn}}, \bar{v}_{\mathrm{mynn}})$ so resolved eddy perturbations $(\mathbf{u}', w')$, surface stress drag $(\tau_x, \tau_y)$, lid gravity-wave momentum fluxes, and full 3D CRM CMT (`crm_ny > 1`) remain intact:

$$
\begin{aligned}
\rho_{d,\mathrm{host}} &= \overline{\rho_{d,\mathrm{crm}}}, \qquad \phi_{\mathrm{host}} = \frac{\overline{\rho_{d,\mathrm{crm}}\phi_{\mathrm{crm}}}}{\max(\overline{\rho_{d,\mathrm{crm}}},\ 10^{-5})}, \qquad \phi \in \{\theta_m, q_n, q_p, q_v, q_c, q_i\}, \\
Q_{\mathrm{conv}} &= \max\!\left(\frac{\theta_m^{\mathrm{post}} - \theta_m^{\mathrm{pre}}}{\Delta t}\,\Pi - \overline{Q_{\mathrm{rad}}},\ 0\right)
\end{aligned} \tag{8.13}
$$

To eliminate global directional anisotropy in 2D curtain mode (`crm_ny = 1`, `crm_nx > 1`), `crm_orientation_mode` specifies a per-column horizontal curtain azimuth $\phi_i$ counterclockwise from East (`"fixed"`: $\phi_i = 0$; `"random"`: spatially uniform deterministic golden-ratio angle $\phi_{\mathrm{rand},i} \in [0, \pi)$ following Hannah et al., 2020; `"shear"` *(default)*: local $1\text{–}6\ \mathrm{km}$ AGL vertical wind shear $(\Delta\bar{u}, \Delta\bar{v}) = (\bar{u}_{4.5\text{–}6.5\ \mathrm{km}} - \bar{u}_{0.3\text{–}1.5\ \mathrm{km}},\ \bar{v}_{4.5\text{–}6.5\ \mathrm{km}} - \bar{v}_{0.3\text{–}1.5\ \mathrm{km}})$ following Grabowski, 2004 and Tulich, 2015, stabilized under weak shear by a $0.5\ \mathrm{m\ s^{-1}}$ golden-ratio quasi-random tie-breaker). Horizontal winds $(\mathbf{u}_{\mathrm{crm}}, \mathbf{u}_{\mathrm{host}})$ and surface stresses $\boldsymbol{\tau}_{\mathrm{sfc}}$ enter the 2D curtain under the orthogonal rotation $\mathbf{R}(\phi_i)$, preserving exact 2D Coriolis invariance $f\hat{\mathbf{k}}\times\mathbf{u}$, and returned CRM tendencies and lid gravity-wave momentum fluxes rotate back via $\mathbf{R}(-\phi_i)$:

$$
\begin{aligned}
\phi_{\mathrm{rand},i} &= \pi\big((i + 1)\varphi_g \bmod 1\big), \qquad \phi_{\mathrm{shear},i} = \operatorname{atan2}\!\big(\Delta\bar{v}_i + 0.5\sin\phi_{\mathrm{rand},i},\ \Delta\bar{u}_i + 0.5\cos\phi_{\mathrm{rand},i}\big), \\
\mathbf{u}_{\mathrm{curt}} &= \begin{pmatrix}\cos\phi_i & \sin\phi_i \\ -\sin\phi_i & \cos\phi_i\end{pmatrix}\begin{pmatrix}u_E \\ v_N\end{pmatrix}
\end{aligned} \tag{8.13b}
$$

where $\varphi_g = (\sqrt{5} - 1)/2$. When `enable_conv_cmt = true` and anisotropic 2D CRM CMT is suppressed (`enable_2d_crm_cmt = false`), an isotropic downgradient convective momentum transport (CMT) solver (`compute_convective_momentum_transport`; Gregory, Kershaw & Inness, 1997; Wu & Yanai, 1994) acts uniformly across both 2D CRM teacher columns and OSSP surrogate student columns after they merge on the host grid. Using diagnosed free-tropospheric convective heating $Q_{\mathrm{conv}}$ ($w_{\mathrm{alt}}(z_{\mathrm{rel}})$ tapering smoothly across $0.3\text{–}17\ \mathrm{km}$) gated by active precipitation or column condensate ($g_{\mathrm{moist}}$), smoothed vertically with `[0.25, 0.50, 0.25]` and capped at $0.25\ \mathrm{kg\ m^{-2}\ s^{-1}}$, compensating convective mass flux $M_c(z)$ extends into the boundary layer via a linear sub-cloud inflow ramp below $2\ \mathrm{km}$ governed by trunk static stability ($1\text{–}4.5\ \mathrm{km}$ AGL, $\Gamma_{\mathrm{eff}} \ge 1.5\times 10^{-3}\ \mathrm{K\ m^{-1}}$), drives a conservation-preserving zero-flux increment tridiagonal momentum solve (`K_{m,\mathrm{CMT}} \le 200\ \mathrm{m^2\ s^{-1}}`), and deposits exact discrete kinetic-energy dissipation heating (Boville & Bretherton, 2003, Eq. 5) into $\theta_m$:

$$
\begin{aligned}
g_{\mathrm{moist}} &= \operatorname{clamp}\!\left(\max\!\left(\frac{P_{\mathrm{tot}}}{10^{-5}},\ \frac{\mathrm{CWP}}{0.05}\right),\ 0,\ 1\right), \qquad w_{\mathrm{alt}}(z_{\mathrm{rel}}) = \operatorname{clamp}\!\left(\frac{z_{\mathrm{rel}} - 300}{500},\ 0,\ 1\right)\operatorname{clamp}\!\left(\frac{17000 - z_{\mathrm{rel}}}{3000},\ 0,\ 1\right), \\
M_c(z) &= \min\!\left(\frac{\rho_d Q_{\mathrm{conv}} w_{\mathrm{alt}} g_{\mathrm{moist}}}{\max(\Pi\,\partial_z\theta,\ 2.5\times 10^{-3})},\ 0.25\right), \qquad M_{c,\mathrm{int}} = \max\!\left(\overline{M}_c,\ M_{c,\mathrm{trunk}}\min\!\left(\frac{z}{2000},\ 1\right)\mathbf{1}_{z<2000}\right), \\
L_{\mathrm{CMT}} &= \operatorname{clamp}\!\left(\sum_{M_c > 5\times 10^{-4}}\Delta z_c,\ 500,\ 3500\right)\ [\mathrm{m}], \qquad K_{m,\mathrm{CMT}} = \min\!\left((1 - C_{\mathrm{pg}})\,\frac{M_{c,\mathrm{int}}}{\rho_d}\,L_{\mathrm{CMT}},\ 200\right), \\
\frac{\partial \mathbf{u}_h}{\partial t}\Big|_{\mathrm{CMT}} &= \frac{1}{\rho_d}\frac{\partial}{\partial z}\!\left(\rho_d K_{m,\mathrm{CMT}}\frac{\partial \mathbf{u}_h}{\partial z}\right), \\
\Delta E_{\mathrm{fric},k} &= \frac{1}{2}m_k\big((\Delta u_k)^2 + (\Delta v_k)^2\big) + \frac{1}{2}f_{c,k-1/2}\big|\Delta_z\mathbf{u}_{k-1/2}^{n+1}\big|^2 + \frac{1}{2}f_{c,k+1/2}\big|\Delta_z\mathbf{u}_{k+1/2}^{n+1}\big|^2, \\
\Delta\theta_{m,\mathrm{CMT},k} &= \operatorname{clamp}\!\left(\frac{\Delta E_{\mathrm{fric},k}}{c_{pd} m_k},\ 0,\ 1\right)\frac{1 + (R_v/R_d)q_{v,k}}{\max(\Pi_k,\ 0.005)}
\end{aligned} \tag{8.13c}
$$

where $C_{\mathrm{pg}} = 0.40$ (`cmt_pg_factor`) represents in-cloud horizontal pressure-gradient attenuation and $f_{c,k\pm 1/2}$ are the discrete tridiagonal diffusive interface conductances.

Setting `enable_superparam = false` collapses the embedded CRM subgrid to $1\times 1$ and executes a unified standalone global cloud-resolving model (GCRM) on the SCVT nonhydrostatic mesh, disabling SP gray-zone divergence damping ($\nu_{\mathrm{div,SP}} = 0$, $\nu_{4,\mathrm{div}} = 0.0022\,d_{\min}^4/\Delta t_{\mathrm{dyn}}$), activating storm-resolving vertical-CFL host substep throttling whenever $1.30\max|w| > 1.5\ \mathrm{m\ s^{-1}}$, advecting all two-moment / six-class hydrometeors (`q_r, q_s, q_g, n_r, n_s, n_g, n_c, n_i`) directly on the 3D SCVT host mesh via batched Zalesak FCT plus storm Smagorinsky mixing, advancing host-column MYNN Level 2.5 and microphysics with subgrid TKE-augmented vertical velocity $w_{\mathrm{eff}} = \max(w_c, 0) + 0.7\sqrt{\frac{1}{2}\mathrm{QKE}}$, and applying isotropic CMT only when $\overline{d}_e > 10\ \mathrm{km}$.

| Coupling Mode (`enable_superparam`) | Architecture | Advantages | Limitations & Considerations |
| :--- | :--- | :--- | :--- |
| `true` *(default: Superparameterization SP)* | Global SCVT host (G3–G6 default; production G6) + embedded CRM (configurable `crm_dx`, default $2\ \mathrm{km}$) + MAML per cell | Enables multi-decadal to multi-century climate integrations on a single GPU while explicitly representing deep convection, MJO, diurnal convection, and subgrid land heterogeneity without cumulus parameterization. | A 2D curtain (`crm_ny=1`) simplifies 3D rotational mesoscale dynamics inside the CRM, and direct subgrid propagation between neighboring host columns occurs only through host-mean fields. |
| `false` (Standalone Global CRM / GCRM) | No embedded CRM; single global SCVT nonhydrostatic mesh | Eliminates scale separation and periodic CRM boundary assumptions entirely; resolves continuous 3D global convection, fronts, and orographic flows at high grid levels (G8–G10). | Explicit convection requires horizontal grid spacing $\le 4\text{–}10\ \mathrm{km}$; running standalone on coarse meshes (G3–G6) yields excessive or delayed grid-scale convection. |

### 8.7 Online Surrogate Superparameterization (OSSP; `src/aoba/crm_self_distill.py`, `src/aoba/lightning_explicit.py`)

When `enable_crm_self_distill = true` and `enable_rad_self_distill = true`, AOBA activates Online Surrogate Superparameterization (OSSP), executing the full 2D/3D CRM, ICA / 3D-TICA radiative transfer, and explicit/diagnostic lightning on a rotating, spatially stratified subset of teacher host columns (`1 / crm_distill_stride`, default stride `1280`, dwell `dwell_steps = 60`, augmented by high-epistemic-uncertainty out-of-distribution columns) inside a detached-dwell `SparseCRMPool` while advancing all host columns homogeneously through online-trained two-head epistemic residual MLPs (`CRMSelfDistillNet`, `RadSelfDistillNet`, and `LightningSelfDistillNet`) backed by GPU ring-and-reservoir replay buffers (`float16` storage clamped to `[-100, 100]` with `bfloat16` AMP where supported). All OSSP surrogates enforce four architectural invariants: (1) zero post-hoc multiplicative or additive bias/gain correction factors, (2) two-to-four-week adaptation to novel climates or forcing shifts with persistent stratified/reservoir long-term memory across restarts, (3) closures restricted strictly to exact conservation and thermodynamic feasibility laws, and (4) zero arbitrary parameterization thresholds or tuning exponents inside closures. The `[ossp]` section configures `enable_async_teacher_crm`, `async_teacher_stride = 1`, and `crm_distill_closure_version = 80`; checkpoints track a forcing signature (`forcing_sig`, clearing only the recency ring while keeping reservoir and weights and raising RMSE triggers on $\mathrm{CO}_2$, $\mathrm{CH}_4$, or aerosol forcing shifts) and support warm transfer for `ck_ver >= 59`. Teacher selection does not mask out cloud-free cells: clear-sky columns participate in the uniform stratified rotation (and run the full CRM whenever `enable_crm_self_distill = false`), preserving dry boundary-layer thermals and cloud initiation, while the epistemic-uncertainty subset concentrates additional CRM evaluations on convectively active regimes. No pre-trained climate weights are prescribed, so planetary, paleoclimate, and radiative regime shifts are tracked on the fly.

#### 8.7.1 Neural Architectures, Feature Normalization & MAML Spatial Head

1. **Convective Surrogate (`CRMSelfDistillNet` and `SubgridSpatialHead`)**:
   `CRMSelfDistillNet` ingests $D_{\mathrm{in}}^{\mathrm{conv}} = 17 N_z + 23$ dimensionless map-free features ($1111$ at $N_z = 64$), comprising $17$ vertical profiles (`extract_crm_distill_features`: $(T_{li}-250)/50$, $0.4(\ln p - 10)$, $(\theta_l - 320)/80$, $\ln(1 + 10^3 q_n)$, grid-mean supersaturation excess $\ln(1 + 10^3 \max(q_n - q_{\mathrm{sat}}(T_{li}), 0))$, mixed-phase liquid fraction $\omega(T_{li}) = \operatorname{clamp}((T_{li} - T_{\mathrm{ice,all}})/(T_{\mathrm{liq,all}} - T_{\mathrm{ice,all}}), 0, 1)$, $\ln(1 + 10^3 q_p)$, $q_n / q_{\mathrm{sat}}(T_{li})$, $u/30$, $v/30$, $\Delta t\,\dot{\theta}_{m,\mathrm{LS}}$, $\Delta t\,\dot{q}_{n,\mathrm{LS}}\cdot 10^3$, $0.1\cdot 86400\,Q_{\mathrm{rad}}$, $\ln(2\times 10^{-3}\Delta z_c)$, aerosol CCN concentration $N_{\mathrm{CCN,aero}}$, mineral dust $q_{\mathrm{dust}}$, and black-carbon INP enhancement $f_{\mathrm{BC,INP}}$), $7$ base host/surface scalars ($\mathrm{SHF}/200$, $\mathrm{LHF}/200$, $2 u_*$, $5 \tau_x$, $5 \tau_y$, $\mathbb{I}_{\mathrm{ocean}}$, $|f_{\mathrm{cor}}|\cdot 10^4$), and $16$ subgrid spatial-structure and convective-memory scalars (`compute_subgrid_structure_features`). Columns `0..11` of the structure block encode rotation- and translation-invariant 2D periodic tile heterogeneity statistics (standard deviation, periodic nearest-neighbor Moran's $I \in [-1, 1]$, and $\ln(1 + L_{\mathrm{patch,km}})$ where $L_{\mathrm{patch}} = \sqrt{2\,\mathrm{Var}(\phi)/\langle|\nabla\phi'|^2\rangle_{\mathrm{iso}}}$ for $\mathrm{SHF}$, $\mathrm{LHF}$, and $T_{\mathrm{rad}}$, plus $\rho(\mathrm{SHF}, \mathrm{LHF})$ and standard deviation and Moran's $I$ of $\alpha_{\mathrm{vis}}$), while columns `12..15` carry the four train–test-invariant prognostic convective memory features $(0.15 M_{p,\mathrm{fast}}, 0.15 M_{p,\mathrm{slow}}, 200 M_{B,\mathrm{slow}}, 200(B_{\mathrm{sfc}}^+ - M_{B,\mathrm{slow}}))$ shared identically by teacher and student columns. A dense input projection `Linear(17 N_z + 23, H) -> SiLU` ($H = 256$ default via `crm_distill_hidden_dim`) feeds two pre-activation residual blocks $h \leftarrow h + W_2\,\mathrm{SiLU}(W_1\,\mathrm{LN}(h))$, branching into two near-zero-initialized independent linear heads `head_a`, `head_b` of output dimension $10 N_z + 3$ ($643$ at $N_z = 64$: ten profile logits $r_0\text{–}r_9$ plus three scalar logits for sedimentation $\beta_{\mathrm{sed}}$, surface snow fraction $f_{\mathrm{snow}}$, and rainy area fraction $f_{\mathrm{prec}}$). Inference evaluates the nonlinear conservation closure on `head_a` for exact train–inference parity (avoiding convex Jensen contraction from raw logit averaging before `sigmoid`/`softplus`) and diagnoses epistemic disagreement from `|head_a - head_b|`.
   The coupled `SubgridSpatialHead` is a size-invariant FiLM-modulated periodic 2D convolutional network (`c_hid = 16`) combining `film(h)` ($\gamma, \beta \in \mathbb{R}^{16}$) with eight zero-mean normalized local MAML tile anomaly maps (`extract_subgrid_spatial_maps`: $0.01\,\mathrm{SHF}'$, $0.01\,\mathrm{LHF}'$, $0.2\,T'_{\mathrm{rad}}$, $5.0\,\alpha'_{\mathrm{vis}}$, $10^3 q'_n$, $w_{\mathrm{col}}$, $0.5\,\theta'_{m,0}$, $500\,q'_{v,0}$) through two periodic $3\times 3$ convolutions (`conv1`, FiLM modulation $s\cdot(1 + 0.25\tanh\gamma) + 0.25\beta$, residual `conv2`, and $1\times 1$ `conv_out`) to predict five per-tile spatial channels: cloud placement score $s_{\mathrm{cld}}$, precipitation placement score $s_{\mathrm{prec}}$, zero-mean cold-pool $\Delta\theta'_{m,\mathrm{cp}} = 8\tanh(0.25 z_2) - \overline{\Delta\theta'_{m,\mathrm{cp}}}\ [\mathrm{K}]$, zero-mean cold-pool $\Delta q'_{v,\mathrm{cp}} = 6\times 10^{-3}\tanh(0.25 z_3) - \overline{\Delta q'_{v,\mathrm{cp}}}\ [\mathrm{kg\ kg^{-1}}]$, and gust speed $u_{\mathrm{gust}} = \operatorname{clamp}(2\,\mathrm{softplus}(z_4 - 2.0), 0, 15)\ \mathrm{m\ s^{-1}}$.

2. **Radiative Surrogate (`RadSelfDistillNet`, `RAD_FEATURE_VERSION = 4`, `RAD_CLOSURE_VERSION = 6`)**:
   `RadSelfDistillNet` ingests $D_{\mathrm{in}}^{\mathrm{rad}} = 14 N_z + 16$ features ($912$ at $N_z = 64$), comprising $14$ vertical profiles (`extract_rad_distill_features`: $\operatorname{clamp}(0.02(T-250),-5,5)$, $\operatorname{clamp}(0.4(\ln p - 10),-5,5)$, $\ln(1 + 10^3 q_v)$, raw unscaled $\ln(1 + 10^4 q_c)$, raw unscaled $\ln(1 + 10^4 q_i)$, $\ln(1 + 10^{-3}\Delta m_{\mathrm{dry}})$, $\ln(1 + 10^6 \mathrm{O}_3)$, $\ln(1 + 10^6 q_{\mathrm{dust}})$, $\ln(1 + 10\tau_{\mathrm{aero,SW}})$, $\tau_{\mathrm{aero,abs,SW}}$, $g_{\mathrm{aero,SW}}$, $\tau_{\mathrm{aero,LW}}$, $\mathbb{I}[q_c > 10^{-7}]\ln(r_{e,\mathrm{liq}}/10)$, $\mathbb{I}[q_i > 10^{-8}]\ln(r_{e,\mathrm{ice}}/30)$) and $16$ column scalars ($\mu_0$, $S_{\mathrm{inc}}/1361$, daytime mask $\mathbb{I}[\mu_0 > 10^{-4}]$, $\alpha_{\mathrm{vd}}$, $\alpha_{\mathrm{vf}}$, $\alpha_{\mathrm{nd}}$, $\alpha_{\mathrm{nf}}$, $\varepsilon_{\mathrm{sfc}}$, $\operatorname{clamp}(0.03(T_{\mathrm{sfc}} - 280),-6,6)$, $\ln(\mathrm{CO}_2/284.317)$, $\ln(\mathrm{CH}_4/0.80825)$, $\ln(\mathrm{N}_2\mathrm{O}/0.27302)$, $\ln(1 + 10\,\mathrm{CWP})$, $\ln(1 + \mathrm{CFC12}_{\mathrm{eq}}/0.5)$, $0.1/\mu_{0,\mathrm{eff}}$, and slant path $\ln(1 + 10\,\mathrm{CWP}/\mu_{0,\mathrm{eff}})$). A dense projection `Linear(14 N_z + 16, H) -> SiLU` ($H = 128$ default) followed by two pre-activation residual blocks feeds dual linear heads `head_a`, `head_b` of dimension $N_z + 7$ ($71$ at $N_z = 64$: $N_z$ heating-rate logits plus seven flux logits mapped onto the shortwave simplex and blackbody longwave bounds in Eq. 8.16). Student radiation inference activates once validation RMSE drops below `RAD_READY_RMSE_ASR` $= 15.0\ \mathrm{W\ m^{-2}}$ and `RAD_READY_RMSE_OLR` $= 10.0\ \mathrm{W\ m^{-2}}$ from initial `99.0` priors. When `enable_rad_3d_tica = true`, teacher CRM subcolumns receive full 3D-TICA slant-beam heating while `RadSelfDistillNet` computes matched 1D-ICA targets on training subcolumns so neighbor slant shadows never corrupt the single-column surrogate.

3. **Two-Part Hurdle Lightning Surrogate (`LightningSelfDistillNet`)**:
   Maps $15$ map-free physical column scalars (`extract_lightning_distill_features`: $\ln(1+P_{\mathrm{rain}})$, $\operatorname{clamp}(z_{\mathrm{LCL}}/3, 0, 2.5)$, $\ln(1+10\,\mathrm{CWP})$, $\ln(1+10\,\mathrm{IWP})$, $\ln(1+10\,\mathrm{IWP}_{\mathrm{mix}})$, $\ln(1+10\,\mathrm{LWC}_{\mathrm{mix}})$, $(T_{\mathrm{sfc}} - 273.15)/30$, $\mathrm{CAPE}_{\mathrm{proxy}}$, $q_{v,0}/0.02$, $z_{\mathrm{frz}}/6$, $z_{\mathrm{ctop}}/16$, $\mathrm{CCD}/12$, $w_{*,\mathrm{CBL}}/2.5$, $\ln(1+10(P_{\mathrm{rain}}+P_{\mathrm{snow}})\mathrm{IWP}_{\mathrm{mix}})$, and $\ln(1 + N_{\mathrm{CCN}}/5\times 10^7)$) through `Linear(15, 64) -> LayerNorm -> SiLU`, two pre-activation residual blocks of width $64$, and `Linear(64, 4)` outputting $(\ell_p, r_{\ln F}, \ell_{\mathrm{CG}}, \ell_{\mathrm{CCD}})$ trained on dual-zone GPU buffers (`cap_all = 16384` unbiased all-sky and `cap_act = 8192` active-storm entries, each partitioned `50% / 50%` into a circular recency ring and a Vitter reservoir with zero CPU–GPU synchronization).

#### 8.7.2 Detached-Dwell `SparseCRMPool`, Cohort Rotation, Replay & Continual Optimization

Full-resolution $N_y\times N_x$ CRM and TICA radiation states are allocated strictly for $N_{\mathrm{pool}} = \lceil N_c / S\rceil$ active teachers inside `SparseCRMPool`, while `model.crm` stores lightweight tile-resolution state. Active teachers run shadow-coupled to the live host via convex synoptic nudging at timescale $\tau_{\mathrm{nudg}} = 3\ \mathrm{h} = 10{,}800\ \mathrm{s}$ ($\alpha_{\mathrm{nudg}} = 1 - e^{-\Delta t / 10800}$, scaling large-scale forcing by $1 - \alpha_{\mathrm{nudg}}$), preserving 100% of teacher 6-class 2M condensate $(q_c, q_i, q_r, q_s, q_g, n_c, n_i)$ untouched below $k_{\mathrm{top,crm}}$ and nudging only water vapor toward host synoptic vapor $q_{v,\mathrm{tgt}} = \max(q_{v,\mathrm{host}}, 0)$ (so host condensate bias never injects spurious vapor supersaturation into the teacher), while all $N_c$ host columns evolve homogeneously through the distilled student closure (`shadow_pool = True`, eliminating single-cell CISK chimneys and donut halos).

Teacher selection (`select_teacher_indices`) uses a deterministic Knuth multiplicative hash across Voronoi cells (`(cell_id * 2654435761) mod stride`), allocating $50\%$ of base slots to a slowly rotating multi-day anchor backbone only when the configured base `crm_distill_dwell_steps >= 48` (independent of `async_teacher_stride` multiplication; preventing permanent surface-flux imprinting), rotating stratified cohorts every $K_{\mathrm{dwell}}$ steps (capped at $\min(K_{\mathrm{dwell}}, 12)$ during cold-start while `grad_updates < async_teacher_coldstart_updates` for broader initial global coverage), and assigning non-stratified active-learning slots ($n_{\mathrm{OOD}} = \max(1, N_{\mathrm{free}} // 6)$) every $\min(K_{\mathrm{dwell}}, 6)$ steps evenly across the highest epistemic-disagreement columns and the highest column condensate path ($\mathrm{CWP}$) columns. Newly rotated stratified slots (`slot_age < 4`, the first $48\ \mathrm{min}$ of spin-up) are excluded from online training and shadow evaluation, whereas non-stratified active-learning slots are admitted from `slot_age = 0` into online pointwise training (`w_pt = 0.25`, excluded from global mean-bias terms, reservoir memory, and prequential shadow diagnostics) so the student observes teacher restoring tendencies directly on host-occupied condensate states. When a student column enters the 6-class pool with zero `(q_r, q_s, q_g)` and non-zero `q_p`, `sync_sparse_crm_pool` partitions `q_p` into rain ($T \ge T_{\mathrm{freeze}}$) and snow ($T < T_{\mathrm{freeze}}$) with consistent number concentrations before reanchoring. Prequential shadow diagnostics evaluate strictly on mature stratified slots (`slot_is_strat == True`, `slot_age >= 4`) to remove OOD sampling bias.

(and lightning uses unbiased random-key `topk` with `strat_mask` weighting). In shadow-pool mode, large-scale tendencies above the CRM lid are zeroed, student `n_c` and `n_i` convert to specific number mixing ratio (`# kg_air^-1`, floor `32 cm^-3`), and the backward plume scan `crm_plume_scan_bwd` evaluates the symmetric half-subgradient at `m_prev == m_up`.

Teacher–student pairs populate a dual-zone `GPUReplayBuffer` (default capacity $65{,}536$, `min_replay = 192` during initial cold-start within the first three days of warmup and `1024/2048` on pretrained restart resume) or `GPURadReplayBuffer` partitioned into a rolling recency FIFO ring and a long-horizon Vitter reservoir. For `GPUReplayBuffer`, the recency ring capacity scales with the active teacher push rate to maintain a $\approx 14$-day FIFO window (bounded within $[\min(2048, C/2),\ C/2]$) across grid resolution, teacher stride, asynchronous teacher cadence, and host timestep; `allow_reservoir = False` routes $100\%$ of samples to the FIFO ring during cold-start (`grad_updates < async_teacher_coldstart_updates`) before resuming the `75% / 25%` ring-to-reservoir split (capped at $128$ columns per step once warmed up; unbiased pre-split shuffle with `is_strat` reservoir admission and `strat_mask` loss weighting), and reservoir sampling ramps smoothly as $\min(0.5,\ n_{\mathrm{res}}/8192)$ while $n_{\mathrm{res}} < 4096$. `GPURadReplayBuffer` uses an equal `50% / 50%` ring-to-reservoir partition. Fresh-to-replay training mixes keep `50/50 -> 25/75` for CRM and `25/75` for radiation across all phases. Full reservoir slots are overwritten using a duplicate-free coprime modulo stride (`_pick_coprime_stride`) with acceptance probability $p_{\mathrm{acc}} = \max(\min(1, C_{\mathrm{res}} / (n_{\mathrm{res,seen}} + n_{\mathrm{res}})),\ 0.02)$. Continual optimization uses selective 2D weight-decay AdamW (`weight_decay = 1.0e-4` on `ndim >= 2` matrices, `0.0` on biases and LayerNorm, $\beta = (0.5, 0.99)$, gradient clip norm $2.0$) with three-stage adaptive learning rate ($1.0\times \to 0.5\times \to 0.2\times$ for CRM; phased `grad_updates`-gated schedule for radiation with `high_err` OOD boost `n_steps = 8, lr = 0.75 * base_lr` ordered ahead of `is_rad_steady` `OLR < 6.0, ASR < 8.0` at `lr = 0.10 * base_lr`, and moderate `n_steps = 4, lr = 0.35 * base_lr`), minimizing strictly proper MSE losses (Eqs. 8.15d and 8.16) plus dead-zone logit penalties and spatial placement loss (`_compute_spatial_placement_loss`). Inference weights track live weights via regime-adaptive Polyak EMA ($\mathrm{ema\_decay} = 0.988$ for CRM, $0.94$ for `grad_updates < 3000`, accelerated to $0.50$ whenever $\mathrm{RMSE}(\theta_m) > 0.6\ \mathrm{K}$; $\mathrm{ema\_decay} = 0.990$ for radiation). Scalar training and out-of-sample shadow telemetry synchronize strictly on a `grad_updates` cadence (immune to asynchronous stride parity deadlock) and feed the adaptive learning-rate and readiness gates directly from prequential `shadow_metrics_gpu` once warmup completes.

#### 8.7.3 Conservation-Only Closure Equations & SCVT Convective Memory

Prior to invoking `CRMSelfDistillNet`, an operator-split pre-step advances radiative heating $\theta_m^* = \theta_m^n + \Delta t\,Q_{\mathrm{rad}}(1 + (R_v/R_d)q_v^n)/\Pi^n$ and implicit 1D MYNN Level 2.5 vertical turbulent diffusion (`do_sat_adj = false`, consuming true $\mathrm{SHF}, E_{\mathrm{sfc}}, \tau_x, \tau_y$ while passing zero surface fluxes into the closure to prevent double PBL mixing).

The fused GPU column closure (`apply_exact_conservation_closure`, `crm_distill_closure_col`) enforces strictly conservation laws and thermodynamic feasibility bounds with zero analytical parameterization constants. Given neural profile logits $r_0,\dots,r_9$ and scalar logits $s_0, s_1, s_2$ over active layers $k \in \{0,\dots,k_{\mathrm{top,crm}}-1\}$, dry-air layer mass $\Delta m_k = \max(\rho_{d,k}\Delta z_k, 10^{-6})$, Exner function $\Pi_k$, pre-closure total non-precipitating water $q_{n,k}^0$, ice-liquid temperature $T_{li,k}^0$, and ice-liquid potential temperature $\theta_{l,k}^0 = T_{li,k}^0 / \Pi_k$, upward streamtube transport is gated strictly by the thermodynamic ice-liquid equivalent potential temperature ascent ceiling $\theta_{e,\mathrm{ceil},k}$ so that both upward plume mass flux $m_{\mathrm{up},k+1/2}$ and residual eddy mass flux $m_{\mathrm{rem},k+1/2}$ vanish identically whenever no parcel at or below level $k$ can buoyantly ascend past level $k+1$:

$$
\begin{aligned}
\theta_{e,\mathrm{ceil},k} &= \max\!\left(\theta_{l,k}^0\exp\!\left(\min\!\left(\frac{(L_{v0} + L_{f0})q_{\mathrm{tot},k}}{\max(c_{pd}T_k^{\mathrm{pre}}, 100)},\ 4\right)\right),\ \frac{T_{li,k}^0 + (L_{v0} + L_{f0})q_{\mathrm{tot},k}/c_{pd}}{\Pi_k}\right), \qquad \mathbb{I}_{\mathrm{asc},k} = \mathbb{I}\!\left[\max_{j \le k}\theta_{e,\mathrm{ceil},j} > \theta_{l,k+1}^0\right], \\
m_{\max,k+1/2} &= 0.49\,\min(\Delta m_k, \Delta m_{k+1}), \qquad m_{\mathrm{up},k+1/2} = \mathbb{I}_{\mathrm{asc},k}\,m_{\max,k+1/2}\,\sigma(r_{1,k}), \\
m_{\mathrm{rem},k+1/2} &= \mathbb{I}_{\mathrm{asc},k}\,\max(m_{\max,k+1/2} - m_{\mathrm{up},k+1/2},\ 0), \\
w_{\mathrm{keep},k} &= \operatorname{clamp}\!\left(\frac{\min(m_{\mathrm{up},k-1/2}, m_{\mathrm{up},k+1/2})}{\max(m_{\mathrm{up},k+1/2}, 10^{-12})},\ 0,\ 1\right), \\
\phi_{u,\mathrm{mix},k} &= w_{\mathrm{keep},k}\,\phi_{u,k-1} + (1 - w_{\mathrm{keep},k})\,\phi_k^0 \qquad (\phi \in \{q_n, \theta_l, u, v\}), \\
F_{q,\mathrm{dn},k+1/2} &= m_{\mathrm{up},k+1/2}(q_{u,\mathrm{mix},k} - q_{\mathrm{tot},k+1}), \qquad F_{q,\mathrm{up},k+1/2} = m_{\mathrm{up},k+1/2}(q_{u,\mathrm{next},k} - q_{\mathrm{tot},k+1}), \\
H_{\mathrm{eddy},k+1/2} &= m_{\mathrm{rem},k+1/2}\,\sigma(r_{0,k})\,c_{pd}\max(\theta_{l,k}^0 - \theta_{l,k+1}^0,\ 0)\,\Pi_{k+1/2}, \\
F_{u,\mathrm{pl},k+1/2} &= m_{\mathrm{up},k+1/2}(u_{u,\mathrm{mix},k} - u_{k+1}^0), \qquad F_{v,\mathrm{pl},k+1/2} = m_{\mathrm{up},k+1/2}(v_{u,\mathrm{mix},k} - v_{k+1}^0), \\
g_{u,k+1/2} &= \min(\Delta m_k, \Delta m_{k+1})\operatorname{softplus}(r_{5,k})^2, \qquad g_{v,k+1/2} = \min(\Delta m_k, \Delta m_{k+1})\operatorname{softplus}(r_{6,k})^2
\end{aligned} \tag{8.14}
$$

where $H_{\mathrm{eddy},k+1/2}$ defines Galilean-invariant convex down-gradient thermal eddy transport acting strictly on statically unstable interfaces ($\theta_{l,k}^0 > \theta_{l,k+1}^0$). Telescoping interface differences update $q_{n,\mathrm{tr}}$, $\Delta T_{\mathrm{trans}}$, and intermediate winds $u^*, v^*$ (incorporating surface stress impulse $(\tau_x\Delta t, \tau_y\Delta t)$ and plume momentum fluxes $F_{u,\mathrm{pl}}, F_{v,\mathrm{pl}}$). Unconstrained implicit down-gradient momentum diffusion (independent of $\mathbb{I}_{\mathrm{asc},k}$ and free of explicit CFL caps) then solves the symmetric diagonally dominant tridiagonal increment system $(I + L_\phi)\Delta\phi = -L_\phi\phi^*$ for $\phi \in \{u, v\}$ with interface conductance $g_{\phi,k+1/2}$ and updates $\phi^{n+1}$ via telescoping fluxes $F_{\phi,k+1/2} = g_{\phi,k+1/2}[(\phi_k^* + \Delta\phi_k) - (\phi_{k+1}^* + \Delta\phi_{k+1})]$, conserving column water, dry-air enthalpy, and horizontal momentum to machine precision. Within the ascending streamtube, a two-iteration Clausius–Clapeyron adjustment yields condensation $\Delta q_{\mathrm{cond},u,k+1}$, partitioned by $f_{\mathrm{out},u,k+1} = \sigma(r_{9,k+1})$ into fallout $q_{\mathrm{out,plume},k+1}$ and detrained cloud water $q_{\mathrm{cld,det},k+1}$, with column sedimentation fraction $f_{\mathrm{sed}} = \sigma(s_0)$.

Following vertical transport, a three-iteration Clausius–Clapeyron grid-mean saturation adjustment over the 4 K homogeneous-freezing transition ($\omega_{\mathrm{hom}} = \operatorname{clamp}((T - T_{\mathrm{ice,all}})/4,\ 0,\ 1)$, matching the 3D teacher microphysics so pure liquid saturation applies above $T_{\mathrm{ice,all}} + 4\ \mathrm{K}$ and mixed-phase saturation never forces phantom supercooled liquid condensate in water-subsaturated air) warm-started from $T_{g0} = \operatorname{clamp}(T^{\mathrm{pre}} + \Delta T_{\mathrm{trans}}, 180, 340)\ \mathrm{K}$ yields equilibrium condensate $q_{\mathrm{eq},k}$ and temperature $T_{\mathrm{eq},k}$. Subgrid condensation interpolates over the exact convex-hull feasible condensate interval $[q_{\mathrm{eq},k}, q_{\mathrm{cap},k}]$ compatible with any non-negative symmetric PDF on $[0, 2q_{n,\mathrm{tr},k}]$ (vanishing identically for $q_{n,\mathrm{tr},k} \le 0.5\,q_{\mathrm{sat,eq},k}$) via the Smith (1990) cubic small-cloud scaling $\alpha_{\mathrm{sub},k} = \sigma(r_{3,k})^3$, which avoids the $\exp(-1/x)$ gradient-vanishing singularity of unbounded logistic tails. Phase partitioning enforces exact thermodynamic bounds at $[T_{\mathrm{ice,all}}, T_{\mathrm{freeze}}]$, and cloud fraction $f_{\mathrm{cld},k}$ is decoupled from condensate mass with a straight-through Markov upper bound (preserving the exact forward zero guard while propagating gradient into subgrid condensation on thin clouds):

$$
\begin{aligned}
q_{\mathrm{cap},k} &= \min\!\left(q_{n,\mathrm{tr},k},\ \max\!\left(q_{\mathrm{eq},k},\ \frac{\max(q_{n,\mathrm{tr},k} - 0.5\,q_{\mathrm{sat,eq},k},\ 0)}{\gamma_{\mathrm{eq},k}}\right)\right), \\
q_{\mathrm{cond,raw},k} &= q_{\mathrm{eq},k} + \sigma(r_{3,k})^3\,\max\!\big(q_{\mathrm{cap},k} - q_{\mathrm{eq},k},\ 0\big), \\
q_{\mathrm{cond},k} &= q_{\mathrm{cond,raw},k} + \operatorname{sg}\!\left(q_{\mathrm{cond,raw},k}\,\mathbb{I}[q_{\mathrm{cond,raw},k} > 10^{-9}] - q_{\mathrm{cond,raw},k}\right), \\
f_{\mathrm{ice},k} &= \begin{cases} 1, & T_{\mathrm{eq},k} \le T_{\mathrm{ice,all}}, \\ \sigma(r_{4,k}), & T_{\mathrm{ice,all}} < T_{\mathrm{eq},k} < T_{\mathrm{freeze}}, \\ 0, & T_{\mathrm{eq},k} \ge T_{\mathrm{freeze}}, \end{cases} \\
q_{\mathrm{out,strat},k} &= \sigma(r_{2,k})\,q_{\mathrm{cond},k}, \qquad q_{\mathrm{cld},k} = q_{\mathrm{cond},k} - q_{\mathrm{out,strat},k}, \\
q_{c,k}^{n+1} &= q_{\mathrm{cld},k}(1 - f_{\mathrm{ice},k}), \qquad q_{i,k}^{n+1} = q_{\mathrm{cld},k}\,f_{\mathrm{ice},k}, \\
f_{\mathrm{cld,cap},k}^{\mathrm{soft}} &= \operatorname{clamp}\!\left(\dfrac{q_{\mathrm{cld},k}}{3.0 \times 10^{-6}},\ 0,\ 1\right), \qquad f_{\mathrm{cld,cap},k}^{\mathrm{hard}} = f_{\mathrm{cld,cap},k}^{\mathrm{soft}}\,\mathbb{I}\!\left[q_{\mathrm{cld},k} > \dfrac{2.0 \times 10^{-7}}{32}\right], \\
f_{\mathrm{cld,cap},k} &= f_{\mathrm{cld,cap},k}^{\mathrm{soft}} + \operatorname{sg}\!\left(f_{\mathrm{cld,cap},k}^{\mathrm{hard}} - f_{\mathrm{cld,cap},k}^{\mathrm{soft}}\right), \\
f_{\mathrm{cld},k} &= f_{\mathrm{cld,cap},k}\,\sigma(r_{7,k})
\end{aligned} \tag{8.14b}
$$

where $\gamma_{\mathrm{eq},k} = 1 + (L_{\mathrm{eff,eq},k}/c_{pd})(L_{\mathrm{eff,eq},k} q_{\mathrm{sat,eq},k} / (R_v T_{\mathrm{eq},k}^{2}))$, $\omega_{\mathrm{hom},k} = \operatorname{clamp}((T_{\mathrm{eq},k} - T_{\mathrm{ice,all}})/4,\ 0,\ 1)$, $L_{\mathrm{eff,eq},k} = L_{v0} + (1 - \omega_{\mathrm{hom},k})L_{f0}$, and $q_{\mathrm{sat,eq},k}$ are evaluated at $T_{\mathrm{eq},k}$ using the 4 K homogeneous-freezing blend.

On the host and teacher MYNN Level 2.5 vertical mixing solver (`step_mynn_level25`, `src/aoba/turbulence.py`), the moist buoyancy fraction uses a continuous Clausius–Clapeyron-scaled cloud-condensate ramp $R = \max\!\big(\operatorname{clamp}(q_{ci}/\max(0.02\,q_{\mathrm{sat}},\ 10^{-5}),\ 0,\ 1),\ R_{\mathrm{sub}}\big)$ and interface eddy diffusivity $K_h$ (and momentum diffusivity $K_m$ with weight $0.5 + 0.5 f_{\mathrm{inv}}$) is attenuated whenever a shallow, cloud-topped, CTEI-aware capping inversion sits between $400$ and $1600\ \mathrm{m}$ AGL ($\Delta\theta_{k+1/2} > 1.0\ \mathrm{K}$), vanishing identically when $\Delta z_{k+1/2} \le 35\ \mathrm{m}$:

$$
\begin{aligned}
\Delta\theta_{vl,k+1/2} &= \Delta\theta_{l,k+1/2} + 0.61\,\theta_{k+1/2}\,\Delta q_{n,k+1/2}, \\
f_{\mathrm{inv},k+1/2} &= \begin{cases}
\left[1 + 0.55\,\max\!\left(\dfrac{\Delta z_{k+1/2}}{35} - 1,\ 0\right)\operatorname{clamp}\!\left(\dfrac{\Delta\theta_{vl,k+1/2} - 2.0}{4.0},\ 0,\ 1\right)\right]^{-1}, & \begin{aligned}[t]&400 \le z_{w,k+1/2} \le 1600\ \mathrm{m},\ q_{ci,k} > 10^{-5}, \\ &\Delta\theta > 1.0\ \mathrm{K},\ \Delta\theta_{vl} > 2.0\ \mathrm{K},\ \Delta q_n < -0.15\max(q_{n,k}, 10^{-4}),\end{aligned} \\
1, & \text{otherwise},
\end{cases} \\
K_{h,k+1/2}^{\mathrm{eff}} &= f_{\mathrm{inv},k+1/2}\,K_{h,k+1/2}, \qquad K_{m,k+1/2}^{\mathrm{eff}} = \big(0.5 + 0.5\,f_{\mathrm{inv},k+1/2}\big)\,K_{m,k+1/2}
\end{aligned} \tag{8.14c}
$$

where $\Delta z_{k+1/2}$ is the local cell-center spacing across interface $k+1/2$, $q_{ci,k} = q_{c,k} + q_{i,k}$ is the total cloud condensate immediately below the interface, and $\Delta\theta_{l,k+1/2}$, $\Delta\theta_{vl,k+1/2}$, and $\Delta q_{n,k+1/2}$ are the vertical jumps in liquid-water potential temperature, virtual liquid-water potential temperature, and total water across the interface.

Immediately after phase partitioning, cloud ice undergoes an implicit top-down sedimentation sweep (open at the surface, $k = 0$, routing falling surface ice into snow or Stefan-melted rain) driven by a column-base terminal fall speed with bounded vertical log-ratio modulation $v_{\mathrm{fall},i,k} = \max(\operatorname{softplus}(\bar{r}_8),\ 10^{-4})^2 \exp(\tanh(r_{8,k} - \bar{r}_8))\ [\mathrm{m\ s^{-1}}]$ (where $\bar{r}_8 = \frac{1}{k_{\mathrm{top,crm}}}\sum_{j=0}^{k_{\mathrm{top,crm}}-1} r_{8,j}$), converted to the dimensionless Courant number $c_{\mathrm{sed},i,k} = v_{\mathrm{fall},i,k}\,\Delta t / \max(\Delta z_k,\ 1.0)$. Settled ice entering subsaturated layers below sublimates harmoniously against the grid-mean ice-saturation wet-bulb deficit (which already embeds the clear-sky fraction) and melts via Stefan melting into liquid precipitation when $T > T_{\mathrm{freeze}}$. Vertical first- and second-difference smoothness penalties (weights $0.5$ and $1.0$) are applied to $\tanh(r_{8,k} - \bar{r}_8)$, and weight $1.5$ is applied to the second difference of the plume mass-flux gate $\sigma(r_{1,k})$:

$$
\begin{aligned}
\bar{r}_8 &= \frac{1}{k_{\mathrm{top,crm}}}\sum_{j=0}^{k_{\mathrm{top,crm}}-1} r_{8,j}, \\
v_{\mathrm{fall},i,k} &= \max\!\big(\operatorname{softplus}(\bar{r}_8),\ 10^{-4}\big)^2 \exp\!\big(\tanh(r_{8,k} - \bar{r}_8)\big), \qquad c_{\mathrm{sed},i,k} = \frac{v_{\mathrm{fall},i,k}\,\Delta t}{\max(\Delta z_k,\ 1.0)}, \\
M_{i,\mathrm{avail},k} &= \Delta m_k\,q_{i,k}^{\mathrm{pre}} + F_{i,\mathrm{sed},k+1}, \qquad M_{i,\mathrm{stay},k} = \frac{M_{i,\mathrm{avail},k}}{1 + c_{\mathrm{sed},i,k}}, \qquad F_{i,\mathrm{sed},k} = M_{i,\mathrm{avail},k} - M_{i,\mathrm{stay},k}, \qquad M_{i,\mathrm{gain},k} = \max(M_{i,\mathrm{stay},k} - \Delta m_k q_{i,k}^{\mathrm{pre}},\ 0), \\
W_{\mathrm{sub},i,k} &= W_{\mathrm{wb},i,k}, \qquad \Delta m_{\mathrm{sub},i,k} = \frac{M_{i,\mathrm{gain},k}\,W_{\mathrm{sub},i,k}}{\max(M_{i,\mathrm{gain},k} + W_{\mathrm{sub},i,k},\ 10^{-12})}, \\
\Delta m_{\mathrm{melt},i,k} &= \min\!\left(M_{i,\mathrm{stay},k} - \Delta m_{\mathrm{sub},i,k},\ \frac{c_{pd}\Delta m_k}{L_{f0}}\max(T_{\mathrm{after,sub},k} - T_{\mathrm{freeze}},\ 0)\right), \\
q_{i,k}^{n+1} &= \frac{M_{i,\mathrm{stay},k} - \Delta m_{\mathrm{sub},i,k} - \Delta m_{\mathrm{melt},i,k}}{\Delta m_k}, \qquad q_{c,k}^{n+1} = q_{c,k}^{\mathrm{pre}}, \qquad P_{\mathrm{fall},k}^{\mathrm{eff}} = P_{\mathrm{fall},k} + \Delta m_{\mathrm{melt},i,k}, \\
q_{v,k}^{\mathrm{sed}} &= q_{v,k}^{\mathrm{pre}} + \frac{\Delta m_{\mathrm{sub},i,k}}{\Delta m_k}, \qquad T_{\mathrm{base},k}^{\mathrm{sed}} = T_{\mathrm{after,sub},k} - \frac{L_{f0}\Delta m_{\mathrm{melt},i,k}}{c_{pd}\Delta m_k}
\end{aligned} \tag{8.14d}
$$

where $T_{\mathrm{after,sub},k} = T_{\mathrm{base},k} - (L_{v0} + L_{f0})\Delta m_{\mathrm{sub},i,k} / (c_{pd}\Delta m_k)$, $W_{\mathrm{wb},i,k} = \Delta m_k\max(q_{\mathrm{sat},i,\mathrm{eq},k} - q_{v,k}^{\mathrm{pre}}, 0)/\gamma_{i,\mathrm{eq},k}$ is the ice-saturation wet-bulb deficit used strictly for falling cloud-ice sublimation (preventing spurious sublimation inside ice-supersaturated air), $W_{\mathrm{wb,rain},k} = \Delta m_k\max(q_{\mathrm{sat,eq},k} - q_{v,k}^{\mathrm{pre}}, 0)/\gamma_{\mathrm{eq},k}$ is the liquid/homogeneous-freezing wet-bulb deficit (leaving $W_{\mathrm{wb},k}^{\mathrm{rem}} = \max(W_{\mathrm{wb,rain},k} - \Delta m_{\mathrm{sub},i,k}, 0)$ for subsequent precipitation evaporation), $F_{i,\mathrm{sed},k}$ is exported as plane `12` (`"m_sed_i"`), and $\Delta m_{\mathrm{melt},i,k}$ is exported as plane `14` (`"dm_melt_i"`) of `WATER_FLUX_PLANES`. At $k = 0$, the surface cloud-ice fallout $F_{i,\mathrm{sed},0}$ enters surface precipitation and melts via Stefan melting $\Delta m_{\mathrm{melt},i,0} = \min(F_{i,\mathrm{sed},0},\ (c_{pd}\Delta m_0 / L_{f0})\max(T_0^{\mathrm{pre}} - T_{\mathrm{freeze}},\ 0))$ before surface wet-bulb freezing partitioning. The final diagnostic cloud fraction $f_{\mathrm{cld},k}$ is evaluated from post-settling condensate $q_{c,k}^{n+1} + q_{i,k}^{n+1}$ via the same straight-through Markov upper bound as Eq. (8.14b).

Suspended precipitation $q_p$ undergoes an implicit top-down sedimentation sweep (open at the surface, $k = 0$) driven by a column-base terminal fall speed with bounded vertical log-ratio modulation $v_{\mathrm{fall},k} = \max(\operatorname{softplus}(s_0),\ 10^{-4})^2 \exp(\tanh(r_{10,k}))\ [\mathrm{m\ s^{-1}}]$ predicted from base scalar logit $s_0$ and the 11th profile channel $r_{10,k}$, converted to the dimensionless Courant number $c_{\mathrm{sed},p,k} = v_{\mathrm{fall},k}\,\Delta t / \max(\Delta z_k,\ 1.0)$ with vertical first- and second-difference smoothness penalties (weights $0.5$ and $1.0$) on $\tanh(r_{10,k})$:

$$
\begin{aligned}
c_{\mathrm{sed},p,k} &= \frac{v_{\mathrm{fall},k}\,\Delta t}{\max(\Delta z_k,\ 1.0)}, \qquad a_{p,k} = \frac{c_{\mathrm{sed},p,k}}{1 + c_{\mathrm{sed},p,k}}, \qquad s_{p,k} = \prod_{j=0}^{k} a_{p,j} = \exp\!\left(\sum_{j=0}^{k}\left[\ln\max(c_{\mathrm{sed},p,j},\ 10^{-12}) - \ln(1 + c_{\mathrm{sed},p,j})\right]\right), \\
M_{p,\mathrm{loc},k} &= \Delta m_k\,q_{p,k}^{\mathrm{avail}}, \qquad M_{p,\mathrm{avail},k} = M_{p,\mathrm{loc},k} + F_{p,\mathrm{sed},k+1}, \\
M_{p,\mathrm{stay},k} &= \frac{M_{p,\mathrm{avail},k}}{1 + c_{\mathrm{sed},p,k}}, \qquad F_{p,\mathrm{sed},k} = M_{p,\mathrm{avail},k} - M_{p,\mathrm{stay},k}, \qquad q_{p,k}^{n+1} = \frac{M_{p,\mathrm{stay},k}}{\Delta m_k}, \\
P_{\mathrm{fall},k} &= s_{p,k}\,M_{p,\mathrm{loc},k}, \qquad F_{p,\mathrm{sed},k}^{\mathrm{susp}} = (1 - s_{p,k-1})\,F_{p,\mathrm{sed},k}
\end{aligned} \tag{8.14e}
$$

with $s_{p,-1} = 1$, so that $\sum_k P_{\mathrm{fall},k} = F_{p,\mathrm{sed},0}$ enters the top-down raindrop evaporation and Stefan melting scan while $F_{p,\mathrm{sed},k}^{\mathrm{susp}}$ (identically zero at $k = 0$) is exported as plane `13` (`"m_sed_p"`) of `WATER_FLUX_PLANES` for exact top-down suspended-precipitation water-isotope transport. To constrain the division between convective plume fallout ($q_{\mathrm{out,plume}}$, driven by $\sigma(r_{9,k})$) and layer-cloud fallout ($q_{\mathrm{out,strat}}$, driven by $\sigma(r_{2,k})$) directly from the resolved 3D CRM teacher rather than leaving it weakly identified under unified prognostic precipitation, each teacher step records the buoyant-updraft core mask $\mathcal{U}$ following Siebesma and Cuijpers (1995), the total cloud-to-precipitation conversion $Q_{\mathrm{prod}}$ (excluding precipitation-to-precipitation conversions such as $q_s \to q_g$ and $q_r \to q_g$), and the buoyant-updraft mass flux $M_{\mathrm{up}}^{\mathrm{T}}$ per host step:

$$
\begin{aligned}
Q_{\mathrm{prod},k} &= \Delta q_{c\to r,k} + \Delta q_{i\to s,k} + \Delta q_{\mathrm{accr},i,k} + \Delta q_{c\to g,k}, \\
Q_{\mathrm{evap},k} &= \Delta q_{\mathrm{ev},k} + \Delta q_{\mathrm{ss},k} + \Delta q_{\mathrm{sg},k}, \\
\mathcal{U}_k &= \mathbf{1}\!\left(\frac{w_k + w_{k+1}}{2} > 0 \;\land\; \theta_{m,k} > \overline{\theta_{m,k}}\right), \\
q_{\mathrm{out,tot},k}^{\mathrm{T}} &= \frac{\overline{\rho_{d,k}\,Q_{\mathrm{prod},k}}}{\max(\overline{\rho_{d,k}},\ 10^{-8})}, \qquad q_{\mathrm{out,plume},k}^{\mathrm{T}} = \frac{\overline{\rho_{d,k}\,Q_{\mathrm{prod},k}\,\mathcal{U}_k}}{\max(\overline{\rho_{d,k}},\ 10^{-8})}, \\
s_{\mathrm{net},k}^{\mathrm{T}} &= \sum_{m=1}^{N_{\mathrm{moist}}} \frac{\overline{\rho_{d,k}^{(m)}\big(Q_{\mathrm{prod},k}^{(m)} - Q_{\mathrm{evap},k}^{(m)}\big)}}{\max(\overline{\rho_{d,k}^{(m)}},\ 10^{-8})}, \\
M_{\mathrm{up},k+1/2}^{\mathrm{T}} &= \Delta t_{\mathrm{CRM}}\,\overline{\rho_{d,k+1/2}\,\max(w_{k+1},\ 0)\,\mathbf{1}(\theta_{m,k+1/2} > \overline{\theta_{m,k+1/2}})}
\end{aligned} \tag{8.14f}
$$

where overbars denote CRM horizontal means, $Q_{\mathrm{evap},k}$ sums rain evaporation ($\Delta q_{\mathrm{ev},k}$) and snow and graupel sublimation ($\Delta q_{\mathrm{ss},k}$, $\Delta q_{\mathrm{sg},k}$), $s_{\mathrm{net},k}^{\mathrm{T}}$ is summed as a signed quantity across the $N_{\mathrm{moist}}$ moist substeps of the host step before taking positive or negative parts, and `q_out_tot` minus `q_out_plume` yields the layer-cloud target $q_{\mathrm{out,strat}}^{\mathrm{T}}$. When present in the 12-channel teacher target buffer (tracked per sample via boolean masks so legacy eight- and 11-channel buffers remain compatible), online distillation supervises $q_{\mathrm{out,plume}}$ (per-level and column-integrated mass path), $q_{\mathrm{out,strat}}$, $M_{\mathrm{up}}$ normalized by $m_{\max} = 0.49\,\min(\Delta m_k, \Delta m_{k+1})$, and the positive and negative parts of the layer-net precipitation source $s_{\mathrm{net}} = (q_{\mathrm{out,plume}} + q_{\mathrm{out,strat}}) - \Delta q_{\mathrm{evap}}$:

$$
s_{\mathrm{form},k} = \max(s_{\mathrm{net},k},\ 0), \qquad s_{\mathrm{evap},k} = \max(-s_{\mathrm{net},k},\ 0) \tag{8.14g}
$$

Supervising both $s_{\mathrm{form},k}$ and $s_{\mathrm{evap},k}$ as resolution- and timestep-invariant per-level mass rates ($\mathrm{mm\ d^{-1}}$), column integrals (alongside both $q_{\mathrm{out,plume}}$ and $q_{\mathrm{out,strat}}$ column integrals), lower-tropospheric ($p \ge 680\ \mathrm{hPa}$) totals, and six tropospheric pressure bands ($>900$, $800\text{–}900$, $680\text{–}800$, $560\text{–}680$, $440\text{–}560$, and $<440\ \mathrm{hPa}$) for $q_{\mathrm{out,plume}}$, $q_{\mathrm{out,strat}}$, $s_{\mathrm{form}}$, and $s_{\mathrm{evap}}$ constrains sub-cloud evaporation efficiency $\eta_{\mathrm{evap}}$ and prevents compensating vertical redistribution biases. Because an undiluted closure plume core cannot exceed the total entraining CRM buoyant updraft mass flux ($0 \le M_{\mathrm{up}} \le M_{\mathrm{up}}^{\mathrm{T}}$), $M_{\mathrm{up}}$ is supervised via the one-sided physical upper-bound penalty $\max(M_{\mathrm{up}} - M_{\mathrm{up}}^{\mathrm{T}}, 0)$ in mass-flux units ($\mathrm{kg\ m^{-2}}$ per step), avoiding spurious vertical moisture pumping in clear or shallow-eddy columns. Input-conditioned vertical moisture redistribution ($\Delta q_{n,k}$ zero-sum mass deviation) is additionally constrained on low-condensate ($\mathrm{LWP}_{\mathrm{in}} < 10\ \mathrm{g\ m^{-2}}$) and warm-low-cloud ($\mathrm{LWP}_{\mathrm{in}} \ge 10$, $\mathrm{IWP}_{\mathrm{in}} < 10\ \mathrm{g\ m^{-2}}$) regimes, together with lower-tropospheric ($p \ge 680\ \mathrm{hPa}$) cloud fraction bias on the warm-low-cloud regime. Saturation-normalized moisture errors $\Delta q_{n,k}/\max(q_{\mathrm{sat},k}, 2 \times 10^{-5}\ \mathrm{kg\ kg^{-1}})$ carry full-depth per-level mean-bias supervision (weight $0.10$ at scale $0.005^{-1}$), upper-tropospheric ($p < 440\ \mathrm{hPa}$) band-mean bias supervision (weight $4.0$ at scale $0.005^{-1}$), and rainy-column ($\mathrm{RWP}_{\mathrm{in}} \ge 20\ \mathrm{g\ m^{-2}}$) per-level mean-bias supervision (weight $0.10$ at scale $0.02^{-1}$) so small-mixing-ratio upper-tropospheric and tropical tropopause layer drying biases remain strongly constrained alongside raw mass-unit losses. Vertical second-difference curvature smoothing on $\sigma(r_{9,k})$ (weight $1.0$) sits alongside $\sigma(r_{2,k})$ (weight $1.0$) and $\sigma(r_{3,k})$ (weight $1.5$) to suppress two-grid-level vertical checkerboards. Online distillation strengthens high-condensate input-conditioned regime biases ($\mathrm{IWP}_{\mathrm{in}} \ge 100$, $\mathrm{RWP}_{\mathrm{in}} \ge 20$, $\mathrm{LWP}_{\mathrm{in}} \ge 100\ \mathrm{g\ m^{-2}}$), per-level mass-integrated conditional biases, warm-low-cloud ($\mathrm{LWP}_{\mathrm{in}} \ge 10$, $\mathrm{IWP}_{\mathrm{in}} < 10\ \mathrm{g\ m^{-2}}$), and global mean-closure terms strictly on mature unbiased stratified samples ($\mathrm{age} \ge 4$, `is_strat=True`). Newly rotated stratified slots ($\mathrm{age} < 4$) and OOD tail samples (`is_strat=False`) enter the recency ring only (`strat_mask=False`) to provide corrective pointwise and high-condensate supervision without entering the long-horizon reservoir or global mean-bias terms.

Sensible enthalpy closes in true temperature space via a top-down scan applying harmonic wet-bulb sub-cloud precipitation evaporation $\Delta m_{\mathrm{evap},k}$ (using efficiency $\eta_{\mathrm{evap}} = \sigma(r_{0,k_{\mathrm{top,crm}}-1})$ applied to the residual grid-mean wet-bulb deficit $W_{\mathrm{wb},k}^{\mathrm{rem}}$) and Stefan melting $\Delta m_{\mathrm{melt},k}$ capped strictly by layer sensible heat above $T_{\mathrm{freeze}}$, with surface wet-bulb freezing fraction $\sigma(s_1)$ when $T_{w,0} \le T_{\mathrm{freeze}}$ and precipitation fraction $f_{\mathrm{prec}} = \sigma(s_2)$ when surface precipitation is non-zero. All layers at or above the CRM lid ($k \ge k_{\mathrm{top,crm}}$) obey the exact rigid-lid identity (and when `want_flux = true`, `water_flux` planes `0, 5, 10` carry unchanged $(q_n, T, T)$ above $k_{\mathrm{top,crm}}$ so tracer and isotope ratios remain exact):

$$
\begin{aligned}
W_{\mathrm{evap},k} &= \eta_{\mathrm{evap}}\,W_{\mathrm{wb},k}^{\mathrm{rem}}, \\
\Delta m_{\mathrm{evap},k} &= \frac{P_{b,k}\,W_{\mathrm{evap},k}}{\max(P_{b,k} + W_{\mathrm{evap},k},\ 10^{-12})}, \qquad \Delta m_{\mathrm{sub},k} = \Delta m_{\mathrm{evap},k}\,\operatorname{clamp}\!\left(\frac{P_{i,b,k}}{\max(P_{b,k}, 10^{-12})},\ 0,\ 1\right), \\
\Delta m_{\mathrm{melt},k} &= \min\!\left(P_{i,b,k} - \Delta m_{\mathrm{sub},k},\ \frac{c_{pd}\Delta m_k}{L_{f0}}\max(T_{\mathrm{after},k} - T_{\mathrm{freeze}},\ 0)\right), \\
\Delta T_{\mathrm{em},k} &= -\frac{L_{v0}\Delta m_{\mathrm{evap},k} + L_{f0}(\Delta m_{\mathrm{sub},k} + \Delta m_{\mathrm{melt},k})}{c_{pd}\Delta m_k}, \\
\theta_{m,k}^{n+1} &= \begin{cases}
\theta_{m,k}^{\mathrm{post,ls}} + \dfrac{\Delta T_{\mathrm{tot},k}\big(1 + \frac{R_v}{R_d} q_{v,k}^{n+1}\big) + T_k^{\mathrm{pre}}\frac{R_v}{R_d}\big(q_{v,k}^{n+1} - q_{v,k}^0\big)}{\max(\Pi_k, 0.005)}, & k < k_{\mathrm{top,crm}}, \\
\theta_{m,k}^{\mathrm{post,ls}}, & k \ge k_{\mathrm{top,crm}},
\end{cases} \\
(q_n, q_p, q_v, q_c, q_i, u, v, f_{\mathrm{cld}})_k^{n+1} &= (q_n^0, q_p^0, q_v^0, q_c^0, q_i^0, u^0, v^0, 0)_k, \qquad k \ge k_{\mathrm{top,crm}}
\end{aligned} \tag{8.15}
$$

where $P_{b,k}$ and $P_{i,b,k}$ are the cumulative downward total and ice precipitation masses entering layer $k$, and $T_{\mathrm{after},k} = T_{\mathrm{base},k} - (L_{v0}\Delta m_{\mathrm{evap},k} + L_{f0}\Delta m_{\mathrm{sub},k})/(c_{pd}\Delta m_k)$. Because the grid-mean deficit $q_{\mathrm{sat,eq},k} - \bar{q}_{v,k} = (1 - f_{\mathrm{cld},k})(q_{\mathrm{sat,eq},k} - q_{v,\mathrm{clr},k})$ already incorporates the clear-sky fraction (and analogously for $W_{\mathrm{wb},i,k}$ in Eq. 8.14d), neither $W_{\mathrm{sub},i,k}$ nor $W_{\mathrm{evap},k}$ applies a second $(1 - f_{\mathrm{cld},k})$ factor.

To represent multi-hour convective self-aggregation, propagating mesoscale convective systems, and diurnal surface-buoyancy phase lag without Eulerian cell locking (Mapes & Neale, 2011; Colin et al., 2019), two prognostic convective organization scalars $M_{p,\mathrm{fast}}$ ($\tau_{\mathrm{fast}} = 3\ \mathrm{h}$) and $M_{p,\mathrm{slow}}$ ($\tau_{\mathrm{slow}} = 10\ \mathrm{h}$) are advected across SCVT Voronoi cells by the $0.8\text{–}5.2\ \mathrm{km}$ AGL steering wind (`advect_convective_memory_scvt`, CFL $\le 0.85$ in exact anomaly form) and forced by drizzle-thresholded organized precipitation ($P_{\mathrm{tot}} > 2.5\ \mathrm{mm\ d^{-1}}$), alongside diurnal surface-buoyancy memory $M_{B,\mathrm{slow}}$ ($\tau_B = 3\ \mathrm{h}$):

$$
\begin{aligned}
M_{p,c}^{*} &= \operatorname{clamp}\!\left(M_{p,c}^n - \frac{\Delta t}{A_c}\sum_{e\in E(c)}\min\!\left(1,\ \frac{0.85}{\mathrm{CFL}_c}\right)\Delta t\,\max\big(-s_{c,e}l_e\bar{u}_{\mathrm{steer},e},\ 0\big)\big(M_{p,c}^n - M_{p,\mathrm{nb}(e)}^n\big),\ 0,\ 500\right), \\
P_{\mathrm{org}} &= \max\!\big(P_{\mathrm{tot}}\ [\mathrm{mm\ d^{-1}}] - 2.5,\ 0\big), \qquad M_{p,\{\mathrm{fast,slow}\}}^{n+1} = M_{p,\{\mathrm{fast,slow}\}}^{*} + \alpha_{\{\mathrm{fast,slow}\}}\big(P_{\mathrm{org}} - M_{p,\{\mathrm{fast,slow}\}}^{*}\big), \\
M_{B,\mathrm{slow}}^{n+1} &= M_{B,\mathrm{slow}}^n + \alpha_{3\mathrm{h}}\big(\max(B_{\mathrm{sfc}}, 0) - M_{B,\mathrm{slow}}^n\big), \qquad M_{\mathrm{org}} = \operatorname{clamp}\!\left(\frac{0.15\,M_{p,\mathrm{slow}}}{2.5},\ 0,\ 1\right)
\end{aligned} \tag{8.15b}
$$

Subgrid student condensate $(q_c, q_i, q_p)$ and boundary-layer anomalies $(\theta_{m,0}', q_{v,0}', u_0', v_0')$ are reconstructed across MAML tiles (`reconstruct_subgrid_heterogeneity`, `apply_subgrid_surface_microclimate`, `apply_subgrid_coldpool_outflow`, `reconstruct_student_crm_w`) with exact zero-mean and column-mean conservation rather than accumulating onto previous-step anomalies. Vertical cloud overlap uses an ISCCP three-regime pressure partition based on $\rho_{d,k}\theta_{m,k}$ (keeping low stratocumulus sheets horizontally coherent at $\mathrm{reg\_shift}_k = 0$ while decorrelating mid and high convective bands via deterministic cell/band hashing; Barker, 2008) subject to a $6\ \mathrm{g\ kg^{-1}}$ physical in-cloud condensate ceiling. Cold-pool outflow directs the predicted gust speed $u_{\mathrm{gust}}$ down the subgrid temperature gradient $\nabla_{x,y}\Delta\theta'_{m,\mathrm{cp}}$, subtracts the tile mean to conserve host momentum, rescales eddy kinetic energy to $\overline{u_{\mathrm{gust}}^2}$ (capped at $2\times$), relaxes student vertical velocity $w$ over $900\ \mathrm{s}$, and relaxes two-moment $(N_c, N_i)$ over $1800\ \mathrm{s}$ toward activated CCN and Cooper/DeMott INP equilibria:

$$
\begin{aligned}
\mathrm{band}_k &= \begin{cases} 0\ (\text{low cloud, }\mathrm{reg\_shift}_k = 0), & \rho_{d,k}\theta_{m,k} > 264.4, \\ 1\ (\text{mid cloud}), & 193.8 \le \rho_{d,k}\theta_{m,k} \le 264.4, \\ 2\ (\text{high cloud}), & \rho_{d,k}\theta_{m,k} < 193.8, \end{cases} \qquad f_{c,\mathrm{eff},k} = \operatorname{clamp}\!\left(\max\!\left(f_{\mathrm{cld},k},\ \frac{q_{c,k}+q_{i,k}}{0.006}\right),\ \frac{1}{n_{\mathrm{sub}}},\ 1\right), \\
\mathbf{u}_{\mathrm{raw},s} &= u_{\mathrm{gust},s}\,\frac{\nabla_{x,y}\Delta\theta'_{m,\mathrm{cp},s}}{\max(|\nabla_{x,y}\Delta\theta'_{m,\mathrm{cp},s}|,\ 10^{-4})}, \qquad \mathbf{u}_{0,s} = \overline{\mathbf{u}}_0 + s_{\mathrm{EKE}}\big(\mathbf{u}_{\mathrm{raw},s} - \overline{\mathbf{u}}_{\mathrm{raw}}\big)
\end{aligned} \tag{8.15c}
$$

To yield unbiased conditional expectations across heavy-tailed cloud condensate and precipitation distributions, the CRM surrogate optimizes a strictly proper MSE loss across both epistemic heads $h \in \{a, b\}$ (with per-head batch-mean-squared-bias terms preventing head anti-correlation, covering scaled profiles, PBL-weighted temperature, vertical differences $\Delta_z T, \Delta_z q_n, \Delta_z q_c, \Delta_z q_i, \Delta_z f_{\mathrm{cld}}$, scalar precipitation and $f_{\mathrm{prec}}$, column-mean $\overline{T}$ and $\overline{q_n}$, ISCCP/CALIPSO pressure-band mean cloud fraction and water paths across $p \ge 680\ \mathrm{hPa}$, $440\text{–}680\ \mathrm{hPa}$, and $p < 440\ \mathrm{hPa}$, step tendencies $\Delta q_n$ and $\Delta T$, RH-normalized tropospheric and full-depth tropical tropopause layer water, linear LWP/IWP/RWP paths, pointwise mass-integrated per-layer water and ice errors, per-level and four-band mass-integrated $\Delta q_n$ and $\Delta T$ mean biases, input-conditioned three-bin IWP, two-bin RWP, and clear-sky/low-LWP regime mean biases (plus clear-sky lower-troposphere $\Delta T$ bias), and column-integrated heating rate), a mass-weighted mixed-phase ice-fraction binary cross-entropy loss plus four temperature-bin mean-bias terms ($[-10,0)$, $[-20,-10)$, $[-30,-20)$, $[-40,-30)\ ^\circ\mathrm{C}$) on raw logit $r_{4,k}$ so supercooled phase gradients do not vanish as $q_{\mathrm{cld}}^2 f_{\mathrm{ice}}(1-f_{\mathrm{ice}})$, a vertical second-difference smoothness penalty on the plume mass-flux gate $\sigma(r_{1,k})$, and a dead-zone logit penalty that applies zero pull inside $[-10, 10]$:

$$
\begin{aligned}
\mathcal{L}_{\mathrm{CRM}} &= \sum_{m=0}^{7} w_m\,\mathrm{MSE}\big(\hat{P}_m, P_m^{\mathrm{tgt}}\big) + 2\,\mathrm{MSE}_w(\hat{T}, T^{\mathrm{tgt}}) + 1.2\,\mathrm{MSE}(\Delta_z\hat{T}, \Delta_z T^{\mathrm{tgt}}) + \mathcal{L}_{\Delta_z q} + \mathcal{L}_{\mathrm{scal}} + \mathcal{L}_{\mathrm{mean}} + \mathcal{L}_{\mathrm{band},p} + \mathcal{L}_{\Delta} \\
&\quad + \mathcal{L}_{\mathrm{RH}} + 0.8\,\mathcal{L}_{\mathrm{RH,TTL}} + \mathcal{L}_{\mathrm{path}} + 1.0\,\mathcal{L}_{\Delta m,q_n} + 1.0\,\mathcal{L}_{\Delta m,q_i} + \mathcal{L}_{\mathrm{reg,in}} + 2.5\,\mathcal{L}_{\mathrm{BCE},f_{\mathrm{ice}}} + 4.0\,\mathcal{L}_{\mathrm{bin},f_{\mathrm{ice}}} \\
&\quad + 1.5\,\mathcal{L}_{\mathrm{smooth},m_{\mathrm{up}}} + 0.5\,\mathcal{L}_{\mathrm{smooth},f_{\mathrm{sed},i}} + 0.6\,\mathcal{L}_{\mathrm{spatial}} + 10^{-4}\Big(\overline{\max(|p_{\mathrm{both}}| - 10,\ 0)^2} + \overline{\max(|s_{\mathrm{both}}| - 10,\ 0)^2}\Big)
\end{aligned} \tag{8.15d}
$$

where $w = (2.0, 2.5, 0.8, 1.5, 1.5, 0.5, 0.5, 1.8)$ weights the eight profile channels, $\mathcal{L}_{\mathrm{RH,TTL}} = \overline{\big((\hat{q}_n - q_n^{\mathrm{tgt}})/\max(q_{\mathrm{sat,in}}, 2\times 10^{-5})\big)^2}$ supervises relative humidity across all active CRM layers including the tropical tropopause layer, $\mathcal{L}_{\Delta m,q_n} = \overline{\big(\Delta m(\hat{q}_n - q_n^{\mathrm{tgt}})\times 10^3 / 15\big)^2}$ and $\mathcal{L}_{\Delta m,q_i} = \overline{\big(\Delta m(\hat{q}_i - q_i^{\mathrm{tgt}})\times 10^3 / 4\big)^2}$ penalize pointwise mass-integrated per-layer water and ice errors, $\mathcal{L}_{\mathrm{reg,in}}$ aggregates per-head mean-squared biases conditioned on pre-step IWP ($< 10$, $[10, 100)$, $\ge 100\ \mathrm{g\ m^{-2}}$; scales $1/5, 1/8, 1/12\ \mathrm{g\ m^{-2}}$ for IWP and $1/0.4, 1/0.8, 1/1.5\ \mathrm{mm\ d^{-1}}$ for precipitation, weight $2.0$) and pre-step RWP ($< 20$, $\ge 20\ \mathrm{g\ m^{-2}}$; scales $1/10, 1/30\ \mathrm{g\ m^{-2}}$ for RWP and $1/0.4, 1/2.0\ \mathrm{mm\ d^{-1}}$ for precipitation, weight $1.5$), plus clear-sky, low-LWP, and high-LWP regime terms conditioned on pre-step LWP ($< 10$, $[10, 100)$, and $\ge 100\ \mathrm{g\ m^{-2}}$; scales $1/3, 1/8, 1/25\ \mathrm{g\ m^{-2}}$ for LWP and $1/0.015, 1/0.025\ \mathrm{K}$ for the $k < 10$ mass-weighted $\Delta T$ bias on the first two bins, weight $1.5$; linear mean LWP term scale $1/10\ \mathrm{g\ m^{-2}}$, weight $2.5$; pointwise sample weight $w_{\mathrm{pt}} = 0.15 + 0.85\,\mathbb{I}_{\mathrm{strat}}$ for OOD active-learning slots, with teacher water-mass targets mapped onto static $\rho_{\mathrm{pre}}$ via $\rho_{\mathrm{post}}/\rho_{\mathrm{pre}}$ to match the static-density closure), $\mathcal{L}_{\mathrm{smooth},m_{\mathrm{up}}} = \overline{\big(\sigma(r_{1,k+1}) - 2\sigma(r_{1,k}) + \sigma(r_{1,k-1})\big)^2}$ suppresses $2\Delta z$ plume mass-flux oscillations, $p_{\mathrm{both}}$ and $s_{\mathrm{both}}$ are the concatenated raw profile and scalar logits from both heads, and $\mathcal{L}_{\mathrm{spatial}}$ is the cloud/precipitation cross-entropy and cold-pool Smooth-$L_1$ loss (`_compute_spatial_placement_loss`).

The radiation ICA conservation-only closure (`apply_exact_rad_conservation_closure`, `rad_distill_closure_col`) carries zero tunable parameters or analytical radiative-transfer formulas. Shortwave fluxes are parameterized on a 6-way `softmax` energy simplex over $[0, S_{\mathrm{inc}}]$ (with implicit zero reference logit for TOA reflection), guaranteeing $0 \le F_{\mathrm{SW,sfc,net}} \le \mathrm{ASR} \le S_{\mathrm{inc}}$ algebraically everywhere. Longwave fluxes obey Second-Law Schwarzschild blackbody bounds using $T_{\mathrm{max,eff}} = \max(T_{\mathrm{sfc}}, T_{\mathrm{col,max}})$ and Kirchhoff surface balance, while per-layer radiative heating rates apply a slab flux-divergence `tanh` bound and exact column energy closure. Training optimizes a strictly proper MSE loss (evaluating per-head mean-squared-bias terms and evaluating inference on `head_a`) plus constant-shift gauge fixing and a dead-zone logit penalty:

$$
\begin{aligned}
\mathbf{p}_{\mathrm{SW}} &= \operatorname{softmax}\!\big(s_0, s_1, s_2, s_3, s_4, 0\big), \qquad F_{\mathrm{SW},j} = p_{\mathrm{SW},j}\,S_{\mathrm{inc}}\quad (j \in \{1\mathrm{dir}, 1\mathrm{dif}, 2\mathrm{dir}, 2\mathrm{dif}\}), \\
F_{\mathrm{SW,sfc}}^{\mathrm{net}} &= \sum_{j=0}^{3}(1 - \alpha_j)F_{\mathrm{SW},j}, \qquad \mathrm{ASR} = F_{\mathrm{SW,sfc}}^{\mathrm{net}} + p_{\mathrm{SW},4}\,S_{\mathrm{inc}}, \\
E_{b,\mathrm{sfc}} &= \sigma_{\mathrm{SB}} T_{\mathrm{sfc}}^4, \qquad E_{b,\max} = \sigma_{\mathrm{SB}} T_{\mathrm{max,eff}}^4, \qquad T_{\mathrm{max,eff}} = \max(T_{\mathrm{sfc}}, T_{\mathrm{col,max}}), \\
F_{\mathrm{LW},\downarrow} &= \sigma(s_5)\,E_{b,\max}, \qquad \mathrm{OLR} = \sigma(s_6)\,E_{b,\max}, \qquad F_{\mathrm{LW,sfc}}^{\mathrm{net}} = \varepsilon_{\mathrm{sfc}}(F_{\mathrm{LW},\downarrow} - E_{b,\mathrm{sfc}}), \\
Q_{\mathrm{bound},k} &= \frac{S_{\mathrm{inc}} + 2 E_{b,\max}}{\max(c_{p,\mathrm{moist},k}\Delta m_k, 1)}, \qquad Q_{\mathrm{rad},k}^{\mathrm{raw}} = Q_{\mathrm{bound},k}\tanh\!\left(\frac{\hat{q}_{\mathrm{rad},k} / 86400}{Q_{\mathrm{bound},k}}\right), \\
Q_{\mathrm{rad},k} &= Q_{\mathrm{rad},k}^{\mathrm{raw}} + \frac{(\mathrm{ASR} - \mathrm{OLR}) - (F_{\mathrm{SW,sfc}}^{\mathrm{net}} + F_{\mathrm{LW,sfc}}^{\mathrm{net}}) - \sum_j c_{p,\mathrm{moist},j}\Delta m_j Q_{\mathrm{rad},j}^{\mathrm{raw}}}{\max(\sum_j c_{p,\mathrm{moist},j}\Delta m_j, 1)}, \\
\mathcal{L}_{\mathrm{rad}} &= 0.05\,\mathcal{L}_{Q,\mathrm{unif}} + 2.0\,\mathcal{L}_{Q,\mathrm{mass}} + \mathcal{L}_{Q,\mathrm{mean}} + \mathcal{L}_{\mathrm{flux}} + \mathcal{L}_{\mathrm{flux,mean}} + 5\times 10^{-3}\big(\overline{\bar{q}_a^2} + \overline{\bar{q}_b^2}\big) + 10^{-4}\mathcal{R}_{\mathrm{dz}}(q, s)
\end{aligned} \tag{8.16}
$$

where $\mathcal{L}_{Q,\mathrm{unif}}, \mathcal{L}_{Q,\mathrm{mass}}, \mathcal{L}_{Q,\mathrm{mean}}$, $\mathcal{L}_{\mathrm{flux}}$, and $\mathcal{L}_{\mathrm{flux,mean}}$ are strictly proper MSE terms weighted by $(2, 2, 2, 2, 16, 6, 6)\times 100$ (per-sample) and $\times 200$ (batch-mean) across the seven flux outputs scaled by $0.01\ (\mathrm{W\ m^{-2}})^{-1}$, and $\mathcal{R}_{\mathrm{dz}}$ applies quadratic penalties strictly outside $|q| > 25$ and $|s| > 12$.

For lightning distillation (`step_ossp_distilled_lightning`, `src/aoba/lightning_explicit.py`), `LightningSelfDistillNet` applies a pure physical mixed-phase presence guard ($g_{\mathrm{mix}} = \mathbb{I}[\mathrm{IWP}_{\mathrm{mix}} > 10^{-5}\ \mathrm{kg\ m^{-2}} \land \mathrm{LWC}_{\mathrm{mix}} > 10^{-6}\ \mathrm{kg\ m^{-2}}]$) with zero heuristic closure thresholds, trained end-to-end via binary cross-entropy, all-sky shifted Poisson deviance ($\epsilon_a = 10^{-2}$), conditional active-storm shifted Poisson deviance ($\epsilon_+ = 1.0$, eliminating log-median Jensen bias with batch-mean scalar normalization), IC/CG logit BCE, and cold-cloud-depth MSE across both dual-zone GPU buffers:

$$
\begin{aligned}
p_{\mathrm{strike}} &= g_{\mathrm{mix}}\,\sigma(\ell_p), \qquad F_{\mathrm{cell}} = p_{\mathrm{strike}}\,F_{\mathrm{scale}}\operatorname{expm1}\!\big(\min(\operatorname{softplus}(r_{\ln F}),\ 14.0)\big), \qquad F_{\mathrm{scale}} = 10^{-13}\ \mathrm{flashes\ m^{-2}\ s^{-1}}, \\
D_{\mathrm{Pois}}(\mu, y;\,\epsilon) &= \max\!\left((\mu - y) - (y + \epsilon)\ln\!\frac{\mu + \epsilon}{y + \epsilon},\ 0\right), \\
\mathcal{L}_{\mathrm{lt}} &= \mathcal{L}_{\mathrm{BCE}}(p_{\mathrm{strike}}, h) + 0.5\,\frac{\overline{D_{\mathrm{Pois}}(\mu, y;\,\epsilon_a)}}{\max(\bar{y},\,0.5)} + 0.25\,\mathcal{L}_{\mathrm{CCD,all}} + \mathbb{I}_{\mathrm{act}}\!\left(\frac{\overline{D_{\mathrm{Pois}}(\mu_+, y_+;\,\epsilon_+)}}{\max(\bar{y}_+,\,5.0)} + 0.35\,\mathcal{L}_{\mathrm{BCE}}(\ell_{\mathrm{CG}}, f_{\mathrm{CG}}) + 0.75\,\mathcal{L}_{\mathrm{CCD,act}}\right)
\end{aligned} \tag{8.16b}
$$

where $\mu_+ = \operatorname{expm1}(\min(\operatorname{softplus}(r_{\ln F}), 14.0))$, $\mu = p_{\mathrm{strike}}\mu_+$, $y = F^{\mathrm{tgt}} / F_{\mathrm{scale}}$, and $\bar{y}, \bar{y}_+$ are detached batch-mean scalars that preserve the unique linear-expectation minimizer $\mu^* = \mathbb{E}[Y \mid \mathbf{x}]$, while $\mathbb{I}_{\mathrm{act}}$ masks the active-storm buffer once populated.

#### 8.7.4 Prequential Out-of-Sample Shadow Validation Metrics

When `enable_distill_shadow_diag` is active, each surrogate is evaluated in shadow mode on mature spatially stratified teacher columns (`slot_age >= 4`) strictly prior to the online gradient update (`evaluate_crm_shadow_on_teachers`, `evaluate_rad_shadow_on_teachers`), yielding an unbiased prequential out-of-sample measure of physical-versus-surrogate divergence across regime shifts such as abrupt $\mathrm{CO}_2$ quadrupling without perturbing model state or training trajectories. Host-atmosphere coupling fidelity weights vertical profiles by dry-air column mass $\Delta m_{k,i} = \rho_{d,k,i}\Delta z_{k,i}$ (for $\theta_m, q_n, q_c + q_i, u, v$) and by moist heat capacity $c_{p,\mathrm{moist},k,i}\Delta m_{k,i}$ (for radiative heating $Q_{\mathrm{rad}}$) alongside cell-mean precipitation $P$ and top-of-atmosphere fluxes $(\mathrm{OLR}, \mathrm{ASR})$:

$$
\begin{aligned}
\mathrm{RMSE}_{\mathrm{atm}}(\psi) &= \sqrt{\frac{\sum_{i\in\mathcal{T}}\sum_{k=0}^{N_z-1} \Delta m_{k,i}\big(\hat{\psi}_{k,i} - \psi_{k,i}^{\mathrm{phys}}\big)^2}{\sum_{i\in\mathcal{T}}\sum_{k=0}^{N_z-1} \Delta m_{k,i}}}, \\
\mathrm{RMSE}_{\mathrm{rad}}(Q_{\mathrm{rad}}) &= \sqrt{\frac{\sum_{m\in\mathcal{T}_{\mathrm{rad}}}\sum_{k=0}^{N_z-1} c_{p,\mathrm{moist},k,m}\Delta m_{k,m}\big(\hat{Q}_{\mathrm{rad},k,m} - Q_{\mathrm{rad},k,m}^{\mathrm{phys}}\big)^2}{\sum_{m\in\mathcal{T}_{\mathrm{rad}}}\sum_{k=0}^{N_z-1} c_{p,\mathrm{moist},k,m}\Delta m_{k,m}}}
\end{aligned} \tag{8.17}
$$

where $\mathcal{T}$ denotes the evaluated mature stratified teacher host columns, $\mathcal{T}_{\mathrm{rad}}$ the evaluated teacher radiation subcolumns, $\hat{\psi}$ the pre-update surrogate prediction, and $\psi^{\mathrm{phys}}$ the physical CRM or radiative transfer output. Land-surface coupling fidelity restricts the comparison to land surface tiles ($\mathbb{I}_{\mathrm{land},i,j} = 1$) at MAML tile resolution $(N_{y,\mathrm{tile}}, N_{x,\mathrm{tile}})$, applying the identical rank-weighted tile precipitation, zero-mean cold-pool microclimate $(\theta_{m,0}, q_{v,0})$, and gust-augmented surface wind speed $|\mathbf{u}_0|$ reconstruction used by student cells together with tile-level downward shortwave ($\mathrm{SW}_\downarrow$), photosynthetically active radiation ($\mathrm{PAR}$), and downward longwave ($\mathrm{LW}_\downarrow$) fluxes:

$$
\begin{aligned}
\mathrm{RMSE}_{\mathrm{land}}(\phi) &= \sqrt{\frac{\sum_{i\in\mathcal{T}}\sum_{j=1}^{N_{\mathrm{tile}}} \mathbb{I}_{\mathrm{land},i,j}\big(\hat{\phi}_{i,j} - \phi_{i,j}^{\mathrm{phys}}\big)^2}{\sum_{i\in\mathcal{T}}\sum_{j=1}^{N_{\mathrm{tile}}} \mathbb{I}_{\mathrm{land},i,j}}}, \\
r_{\mathrm{land,anom}}(P) &= \operatorname{corr}_{\mathbb{I}_{\mathrm{land}}=1}\!\left(\hat{P}_{i,j} - \overline{\hat{P}}_i,\ P_{i,j}^{\mathrm{phys}} - \overline{P}_i^{\mathrm{phys}}\right)
\end{aligned} \tag{8.18}
$$

where $\phi \in \{\theta_{m,0}, q_{v,0}, |\mathbf{u}_0|, P_{\mathrm{tile}}, \mathrm{SW}_\downarrow, \mathrm{PAR}, \mathrm{LW}_\downarrow\}$ and overbars denote host-cell tile means.

### 8.8 Unified $24\times 24$ Land–Topography–Coastline–Ocean Microsurface & Fourier Periodic Coupling (`src/aoba/microsurface_24.py`, `src/aoba/ocean_coupler.py`)

When `enable_microsurface_24 = true`, each host SCVT cell carries a static $24\times 24$ tangent-plane microsurface encoding Earth2014 subgrid elevation, local terrain slopes, coastlines, and offshore normals while preserving the $(n_{y,t}, n_{x,t})$ student CRM subgrid tile layout so clear-sky fractions and subgrid cloud/precipitation heterogeneity remain active for MAML land and radiation. To couple a $24\times 24$ host patch of width $W_i = \sqrt{A_i}$ onto a doubly-periodic $24\times 24$ teacher CRM of domain length $L_{\mathrm{CRM}}$ without Gibbs ringing across steep coastal escarpments, each field $X$ is decomposed into its exact cell mean $\bar{X}$, a non-periodic linear planar ramp $(g_x\xi + g_y\eta)$ mapped smoothly onto the $C^\infty$ periodic fundamental cosine modes, and a periodic residual $X_{\mathrm{per}}$ filtered isotropically in 2D real Fourier space via the scale-ratio parameter $\alpha_i = \operatorname{clamp}(L_{\mathrm{CRM}}/W_i, 0.05, 1.0)$:

$$
\begin{aligned}
\hat{X}_{\mathrm{per}}(\mathbf{k}) &= \mathcal{F}_{2\mathrm{D}}\big(X - \bar{X} - g_x\xi - g_y\eta\big), \qquad H(|\mathbf{k}|; \alpha_i) = \alpha_i + (1 - \alpha_i)\,\frac{1}{2}\left[1 + \cos\!\left(\pi\operatorname{clamp}\!\left(\frac{|\mathbf{k}| - 6}{6},\,0,\,1\right)\right)\right], \\
\widetilde{X}_{\mathrm{CRM}} &= \bar{X} - \frac{\alpha_i}{2\sqrt{2}}\big(g_x\cos(2\pi u) + g_y\cos(2\pi v)\big) + \mathcal{F}_{2\mathrm{D}}^{-1}\!\Big(H(|\mathbf{k}|; \alpha_i)\,\hat{X}_{\mathrm{per}}(\mathbf{k})\Big)
\end{aligned} \tag{8.19}
$$

where $(\xi, \eta) \in (-0.5, 0.5)^2$ are centered tangent coordinates, $(u, v) = (\xi + 0.5, \eta + 0.5)$, and linear detrending activates smoothly only when the wrap-around boundary jump exceeds $1.5\times$ the maximum interior step, yielding the exact identity mapping as $\alpha_i \to 1$.

Over wet sub-pixels, subgrid sea-surface temperature anomaly $\Delta T_{24}$ combines the host SST gradient, unresolved Rossby-radius coastal Ekman upwelling cold filaments (with ocean wind stress $\boldsymbol{\tau}_{\mathrm{ocn}} = -\boldsymbol{\tau}_{\mathrm{sfc}}$ and unresolved ocean eddy fraction $1 - R_{\mathrm{Hallberg}}$), and zero-mean mesoscale eddy SST variance scaled by $\sqrt{E_{\mathrm{eddy}}}$, paired with a coastal lower-tropospheric stability boost $\Delta\mathrm{EIS}$ and zero-sum child ocean heat-flux differentiation across fine ocean cells $j\in\mathcal{V}_p$ sharing parent atmosphere cell $p$:

$$
\begin{aligned}
\mathbf{M}_{\mathrm{Ek}} &= \frac{\boldsymbol{\tau}_{\mathrm{ocn}} \times \hat{\mathbf{z}}}{\rho_0 f}, \qquad \Delta T_{\mathrm{up}} = -1.65\,(1 - R_{\mathrm{GM}})\,\max(\mathbf{M}_{\mathrm{Ek}}\cdot\hat{\mathbf{n}}_{\mathrm{off}},\,0)\,\exp\!\left(-\frac{d_{\mathrm{coast}}}{28\ \mathrm{km}}\right), \\
\Delta T_{24}' &= \Delta T_{\mathrm{grad}} + \Delta T_{\mathrm{up}} + \min\!\left(2.2\sqrt{E_{\mathrm{eddy}}}\,(1 - R_{\mathrm{GM}}),\,1.5\right)\eta_{\mathrm{eddy}}, \qquad \Delta T_{24} = \Delta T_{24}' - \overline{\Delta T_{24}'}^{\,\mathrm{wet}}, \\
\Delta\mathrm{EIS} &= \operatorname{clamp}\!\big(0.55\max(-\Delta T_{\mathrm{up}}),\,0,\,2.2\big), \qquad \Delta Q_j = \lambda_{QT}(T_j - \bar{T}_p) - \overline{\lambda_{QT}(T - \bar{T}_p)}^{\,\mathcal{V}_p}
\end{aligned} \tag{8.20}
$$

where $\hat{\mathbf{n}}_{\mathrm{off}}$ is the offshore unit normal, $d_{\mathrm{coast}}$ is the distance from the coastline, $\eta_{\mathrm{eddy}}$ is a deterministic zero-mean unit-variance pattern, and $\lambda_{QT} = -35\ \mathrm{W\ m^{-2}\ K^{-1}}$.

On land sub-pixels, windward ascent over the periodic-projected terrain height anomaly $h_{\mathrm{per}}$ generates zero-horizontal-mean vertical velocity forcing $w_{\mathrm{oro}}$ decaying exponentially with height AGL ($H_{\mathrm{oro}} = 1500\ \mathrm{m}$), while terrain slopes $(\partial_x h, \partial_y h)$ modulate direct shortwave irradiance while conserving the cell-mean horizontal-beam flux:

$$
\begin{aligned}
w_{\mathrm{sfc}} &= \mathbf{u}_{\mathrm{low}}\cdot\nabla_h h_{\mathrm{per}} - \overline{\mathbf{u}_{\mathrm{low}}\cdot\nabla_h h_{\mathrm{per}}}, \qquad w_{\mathrm{oro}}(z_{\mathrm{rel}}) = w_{\mathrm{sfc}}\exp\!\left(-\frac{\max(z_{\mathrm{rel}},\,0)}{H_{\mathrm{oro}}}\right), \\
f_{\mathrm{SW},24} &= \frac{\max(\mu_0 - s_E\partial_x h - s_N\partial_y h,\,0)}{\overline{\max(\mu_0 - s_E\partial_x h - s_N\partial_y h,\,0)}}
\end{aligned} \tag{8.21}
$$

where $\mathbf{u}_{\mathrm{low}}$ is the lowest-layer host wind, $\mu_0$ is the cosine of the solar zenith angle, and $(s_E, s_N)$ are the east and north components of the local solar unit vector.

---

---

## 9. Ocean Circulation (`ocean_mode`), Independent Fine Ocean, Surface Waves, EVP–ITD Sea Ice & FlexPFT Marine BGC

The ocean regulates planetary climate on timescales ranging from diurnal skin-layer heating to millennial abyssal overturning and carbonate buffering. AOBA couples surface radiative and turbulent fluxes, a multi-layer thermodynamic and dynamic sea-ice cover, surface gravity waves, a selectable-complexity ocean solver, and a ten-tracer marine biogeochemical cycle on spherical centroidal Voronoi tessellation (SCVT) meshes. Because ocean mesoscale eddies and boundary currents have Rossby deformation radii much smaller than atmospheric synoptic weather systems, AOBA supports running the dynamical 3D ocean, sea ice, waves, and marine biogeochemistry on an independent, finer Voronoi mesh (`ocean_glevel > glevel`) linked to the atmosphere through a mass- and enthalpy-conserving coupler.

### 9.1 Selectable Ocean Dynamical Modes (`ocean_mode`) & Standalone OMIP Atmospheric Forcing (`src/aoba/ocean_atmos_forcing.py`)

Different scientific problems require different trade-offs between physical completeness and integration speed. Selecting `[forcing] ocean_mode` chooses among four ocean execution modes that share identical surface flux, sea-ice, and coupling interfaces:

| `ocean_mode` | Vertical Structure & Scope | Advantages | Limitations & Considerations |
| :--- | :--- | :--- | :--- |
| `"ekman_sw"` | 1.5-layer (mixed layer + reduced-gravity thermocline) | Reproduces equatorial upwelling, Rossby/Kelvin waves, and subtropical gyres without prescribed $Q$-fluxes at minimal cost, equilibrating within a few years. | Cannot represent salinity, deep-water formation, thermohaline circulation (AMOC), deep-ocean heat uptake, or 3D marine biogeochemistry. |
| `"ogcm_3d"` *(default)* | 3D multi-layer (default 64 stretched layers / $10\ \mathrm{m}$ surface to $5500\ \mathrm{m}$) | Self-consistently simulates temperature, salinity, sea-surface height, AMOC/ACC, KPP/tidal mixing, GM90/submesoscale eddies, and 3D marine BGC over real bathymetry, with optional `ocean_glevel > glevel` refinement. | Deep-ocean thermohaline equilibrium requires centuries to millennia of spin-up, and barotropic sub-cycling plus 3D advection–diffusion increases computational cost. |
| `"prescribed_sst"` | AGCM standalone (HadISST1, AOBA Zarr output, gridded NPZ, or analytic climatology + uniform `amip_sst_offset_k`) | Isolates atmospheric, cloud, radiation, aerosol, and land-surface responses under observed SST and sea-ice evolution (CMIP7 DECK AMIP and AMIP+4K). | Ocean heat uptake and ocean–atmosphere dynamical feedbacks are suppressed by prescribed surface boundary conditions. |
| `"ogcm_only"` | Standalone 3D OGCM + EVP–ITD sea ice + waves + FlexPFT marine BGC (OMIP-style atmospheric forcing) | Advances the 3D ocean, sea ice, and marine biogeochemistry at minimal cost using prescribed surface air temperature, humidity, 10 m winds, radiation, precipitation, runoff, and optional surface salinity restoring (`ogcm_sss_restore_days`), bypassing 3D atmospheric dynamics, CRM/OSSP, radiation, and land biosphere. | Atmospheric temperature, storm-track variability, and hydrological feedbacks are fixed by the prescribed boundary state (`ogcm_forcing_path` or analytic seasonal forcing). |

In standalone ocean mode (`"ogcm_only"`), external OMIP-style NetCDF/Zarr atmospheric datasets can be supplied via `ogcm_forcing_path`; when no external dataset is specified, AOBA generates a map-free analytic seasonal atmospheric boundary state on the ocean mesh from cell latitude $\phi$, solar zenith cosine $\mu_0$, top-of-atmosphere irradiance $S_{\mathrm{TOA}}$, and fractional year $f_{\mathrm{yr}} = t_{\mathrm{yr}} - \lfloor t_{\mathrm{yr}} \rfloor$. With seasonal phase $s_{\mathrm{yr}} = \sin[2\pi(f_{\mathrm{yr}} - 0.30)]$, absolute latitude in degrees $|\phi_{\mathrm{deg}}| = (180/\pi)|\phi|$, and standard surface pressure $p_s = 101325\ \mathrm{Pa}$, the near-surface air temperature $T_a$ (replaced by $238.0 + 12.0\cos^2\phi$ in Snowball Earth runs), specific humidity $q_a$ at $80\%$ relative humidity, and three-cell zonal and meridional $10\ \mathrm{m}$ winds $(u_{10}, v_{10})$ are prescribed analytically as:

$$
\begin{aligned}
T_a(\phi, t) &= \operatorname{clamp}\!\big(271.5 + 28.0\cos^2\phi + 7.5\sin(2\phi)\,s_{\mathrm{yr}},\ 242.0,\ 305.0\big), \\
q_a(\phi, t) &= \operatorname{clamp}\!\left(\frac{0.80 \cdot 0.622\,e_{\mathrm{sat}}(T_a)}{\max(p_s - 0.378\,e_{\mathrm{sat}}(T_a),\ 1000.0)},\ 10^{-5},\ 0.03\right), \\
u_{10}(\phi, t) &= -6.5\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 14}{14}\right)^2\right] + 9.5\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 48}{13}\right)^2\right] - 4.0\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 72}{12}\right)^2\right] + 2.0\,s_{\mathrm{yr}}\sin\phi, \\
v_{10}(\phi, t) &= -2.0\sin\phi\,\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 12}{15}\right)^2\right]
\end{aligned} \tag{9.1e}
$$

where $e_{\mathrm{sat}}(T_a) = 611.2\exp[17.67(T_a - 273.15)/\max(T_a - 29.65, 50.0)]\ \mathrm{Pa}$ is liquid saturation vapor pressure. Downward shortwave radiation $\mathrm{SW}_{\downarrow}$ (partitioned $52\%$ visible and $48\%$ near-infrared with direct fraction $f_{\mathrm{dir}} = 0.65\mu_0$ for $\mu_0 > 0.1$), downward longwave radiation $\mathrm{LW}_{\downarrow}$, precipitation $(P_{\mathrm{rain}}, P_{\mathrm{snow}})$ with seasonal ITCZ migration $\phi_{\mathrm{ITCZ}} = 5^\circ s_{\mathrm{yr}}$, and the map-free analytic reference sea-surface salinity $S_{\mathrm{ref}}(\phi)$ (with zero river runoff $R_{\mathrm{runoff}} = 0$ in the analytic fallback) follow:

$$
\begin{aligned}
\mathcal{T}_{\mathrm{SW}}(\phi) &= 0.62\,\operatorname{clamp}\!\left(1 - 0.25\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 50}{18}\right)^2\right],\ 0.38,\ 0.75\right), \qquad \mathrm{SW}_{\downarrow} = \operatorname{clamp}\!\big(S_{\mathrm{TOA}}\mu_0\mathcal{T}_{\mathrm{SW}},\ 0,\ 1200\big), \\
\varepsilon_{\mathrm{sky}} &= \operatorname{clamp}\!\left(0.72 + 0.055\sqrt{e_{\mathrm{hPa}}} + 0.06\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 52}{16}\right)^2\right],\ 0.65,\ 0.96\right), \qquad \mathrm{LW}_{\downarrow} = \varepsilon_{\mathrm{sky}}\sigma T_a^4, \\
P_{\mathrm{tot}}(\phi, t) &= \frac{1}{86400}\left(6.8\exp\!\left[-\left(\frac{\phi_{\mathrm{deg}} - \phi_{\mathrm{ITCZ}}}{8.5}\right)^2\right] + 3.6\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 48}{14}\right)^2\right] + 0.7\right), \\
P_{\mathrm{snow}} &= P_{\mathrm{tot}}\,\mathbb{I}(T_a < 273.15), \qquad P_{\mathrm{rain}} = P_{\mathrm{tot}} - P_{\mathrm{snow}}, \\
S_{\mathrm{ref}}(\phi) &= \operatorname{clamp}\!\big(35.0 + 1.05\sin(2.5|\phi|) - 1.55\sin^4\phi,\ 31.5,\ 37.5\big)
\end{aligned} \tag{9.1f}
$$

where $e_{\mathrm{hPa}} = \operatorname{clamp}(0.80\,e_{\mathrm{sat}}(T_a)\cdot 0.01, 0.2, 45.0)\ \mathrm{hPa}$ is surface vapor pressure. Surface turbulent and radiative fluxes are evaluated by `step_surface` relative to the prognostic surface ocean current $\mathbf{u}_o$, and when `ogcm_sss_restore_days` ($\tau_{\mathrm{SSS}} > 0$) is active, top-layer salinity $S_1$ is relaxed toward $S_{\mathrm{ref}}$ by exact exponential integration clamped to $[5.0, 45.0]\ \mathrm{psu}$ on wet ocean cells:

$$
S_1^{n+1} = \operatorname{clamp}\!\left(S_1^* + \Big[1 - \exp\!\Big(-\frac{\Delta t_{\mathrm{ocn}}}{\tau_{\mathrm{SSS}}}\Big)\Big]\,\big(S_{\mathrm{ref}} - S_1^*\big),\ 5.0,\ 45.0\right) \tag{9.1d}
$$

where $S_1^*$ is the top-layer salinity after precipitation–evaporation–runoff freshwater forcing, 3D advection, and KPP/GM90 mixing over ocean step $\Delta t_{\mathrm{ocn}}$, and $\tau_{\mathrm{SSS}} = 86400\ \text{ogcm\_sss\_restore\_days}\ [\mathrm{s}]$.

![Figure 9.1: Selectable Ocean Modes, Surface Waves, EVP-ITD Sea Ice & FlexPFT Marine Biogeochemistry](assets/fig_06_ocean_ice_bgc.svg)

### 9.2 Sea-Surface Albedo, Cool Skin, Mixed-Layer Heat Budget & Bitz–Lipscomb Thermodynamic Sea Ice with Leads (`src/aoba/surface.py`)

Every ocean cell exchanges heat, moisture, momentum, and radiation with the atmosphere across a composite open-water and sea-ice surface. Open-water direct solar reflection rises steeply at grazing solar zenith angles $\mu_0$ (Briegleb et al., 1986, Eq. 11; diffuse albedo $0.06$), whereas sea-ice reflection depends on fractional ice cover $f_i$, snow cover $f_{\mathrm{sn,ice}}$, surface melt ponds $f_{\mathrm{pond}}$, warm wet-snow metamorphism, and light-absorbing snow impurities (SNICAR black carbon and mineral dust). When prognostic five-category ITD ice area `f_ice_prog` is active, $f_i$ comes directly from the ITD sum $\sum_n a_n$ (for $m_{\mathrm{ice}} > 10^{-6}\ \mathrm{kg\ m^{-2}}$); otherwise, it falls back to the linear mass-demarcation fraction $f_{i,\mathrm{lin}} = \operatorname{clamp}(m_{\mathrm{ice}}/460, 0, 1)$ ($M_{\mathrm{crit}} = 460\ \mathrm{kg\ m^{-2}} \approx 0.50\ \mathrm{m}$). Bare sea-ice albedo transitions with ice surface temperature $w_{\mathrm{melt,si}} = \operatorname{clamp}((T_i - (T_0 - 2.0))/2.0, 0, 1)$ between cold dry frozen bare sea ice ($\alpha_{\mathrm{si,cold,V}} = 0.86$, $\alpha_{\mathrm{si,cold,N}} = 0.60$; Ebert & Curry, 1993) and melting bare sea ice ($\alpha_{\mathrm{si,V}} = 0.78$, $\alpha_{\mathrm{si,N}} = 0.43$; Perovich et al., 2002), while open melt ponds ($0.27$ VIS, $0.08$ NIR) are scaled by $w_{\mathrm{melt,si}}$ to represent refrozen pond lids below freezing ($f_{p,\mathrm{eff}} = w_{\mathrm{melt,si}}\operatorname{clamp}(f_{\mathrm{pond}}, 0, 0.12)$), with the prognostic pond fraction evolving under lead-drainage cap $f_{\mathrm{pond,cap}}(f_i) = 0.12\big[0.15 + 0.85\operatorname{clamp}((f_i - 0.35)/0.50, 0, 1)\big]$ ($\tau_{\mathrm{drain}} = 3\ \mathrm{d}$ below $271.65\ \mathrm{K}$, $6\ \mathrm{d}$ above), and snow-over-ice albedo experiences wet-snow depression $w_{\mathrm{wet}} = \operatorname{clamp}((T_i - 271.65)/1.5, 0, 1)$ alongside SNICAR visible darkening $d_{\mathrm{imp}}$:

$$
\begin{aligned}
\alpha_{\mathrm{dir}}(\mu_0) &= \frac{0.026}{\mu_0^{1.7} + 0.065} + 0.15(\mu_0 - 0.1)(\mu_0 - 0.5)(\mu_0 - 1.0), \\
f_i &= \begin{cases} \operatorname{clamp}(f_{\mathrm{ice,prog}},\ 0,\ 1), & \text{ITD active and } m_{\mathrm{ice}} > 10^{-6}\ \mathrm{kg\ m^{-2}} \\ \operatorname{clamp}(m_{\mathrm{ice}}/760,\ 0,\ 1), & \text{otherwise} \end{cases}, \qquad f_{\mathrm{sn,ice}} = \tanh\!\left(\frac{\mathrm{SWE}_{\mathrm{ice}}}{15\max(f_i, 10^{-3})}\right), \\
\tau_{\mathrm{imp}} &= k_{\mathrm{BC}}\,m_{\mathrm{BC}} + k_{\mathrm{dust}}\,m_{\mathrm{dust}}, \qquad d_{\mathrm{imp}} = 0.45\,\frac{\tau_{\mathrm{imp}}}{1 + \tau_{\mathrm{imp}}}, \qquad \alpha_{\mathrm{sn,V}} = \alpha_{\mathrm{sn,V0}} - 0.12\,w_{\mathrm{wet}}, \qquad \alpha_{\mathrm{sn,N}} = \alpha_{\mathrm{sn,N0}} - 0.15\,w_{\mathrm{wet}}, \\
w_{\mathrm{melt,si}} &= \operatorname{clamp}\!\left(\frac{T_i - (T_0 - 2.0)}{2.0},\ 0,\ 1\right), \qquad f_{p,\mathrm{eff}} = w_{\mathrm{melt,si}}\operatorname{clamp}(f_{\mathrm{pond}},\ 0,\ 0.12), \\
\alpha_{\mathrm{si},b,\mathrm{eff}} &= \alpha_{\mathrm{si,cold},b} + w_{\mathrm{melt,si}}(\alpha_{\mathrm{si},b} - \alpha_{\mathrm{si,cold},b}) \quad (b\in\{\mathrm{V},\mathrm{N}\}), \\
\alpha_{\mathrm{ice,V}} &= \Big[(1 - f_{\mathrm{sn,ice}})\big((1 - f_{p,\mathrm{eff}})\alpha_{\mathrm{si,V,eff}} + 0.27\,f_{p,\mathrm{eff}}\big) + f_{\mathrm{sn,ice}}\alpha_{\mathrm{sn,V}}\Big](1 - d_{\mathrm{imp}}), \\
f_{\mathrm{pond}}^{n+1} &= \operatorname{clamp}\!\left(f_{\mathrm{pond}}^n\,e^{-\Delta t/\tau_{\mathrm{drain}}} + \frac{\Delta m_{\mathrm{melt}}}{600},\ 0,\ f_{\mathrm{pond,cap}}(f_i)\right), \qquad T_{f,\mathrm{ocn}}(S) = \operatorname{clamp}\!\big(T_0 - 0.054\,S,\ 268.0,\ T_0\big)
\end{aligned} \tag{9.1}
$$

where $T_0 = 273.15\ \mathrm{K}$ and the near-infrared sea-ice albedo $\alpha_{\mathrm{ice,N}}$ uses the corresponding NIR bare-ice ($0.33$), pond ($0.08$), and wet-snow values (with post-flux wet-snow slopes $-0.16$ VIS and $-0.24$ NIR in the surface energy solver). Open-water roughness uses COARE 3.5 / Miller Charnock scaling modulated by wave-age factor $\chi_{\mathrm{drag}}$, blended linearly by $f_i$ with sea-ice roughness ($z_{0m,\mathrm{ice}} = 10^{-3}\ \mathrm{m}$, $z_{0h,\mathrm{ice}} = z_{0q,\mathrm{ice}} = 2\times 10^{-4}\ \mathrm{m}$).

Sea ice conducts heat internally across three uniform layers of thickness $h_{\mathrm{lay}} = h_{i,\mathrm{eff}}/3$ ($h_{i,\mathrm{eff}} = \max(m_{\mathrm{ice}}/(\rho_i\max(f_i, 0.05)), 0.05\ \mathrm{m})$, $\rho_i = 917\ \mathrm{kg\ m^{-3}}$) and bulk salinity $S_i = 4\ \mathrm{psu}$ following Bitz & Lipscomb (1999, Eqs. 1–12). Internal brine pockets absorb and release latent heat as temperature varies, augmenting the solid ice specific heat $c_{p,\mathrm{ice}} = 2106\ \mathrm{J\ kg^{-1}\ K^{-1}}$ into an effective heat capacity $c_{\mathrm{eff}}(T_l, S_i)$. Snowpack thermal resistance $h_{\mathrm{sn}}/k_{\mathrm{snow}}$ ($h_{\mathrm{sn}} = \mathrm{SWE}_{\mathrm{ice}}/(\rho_{\mathrm{sn}}\max(f_i, 10^{-3}))$, $\rho_{\mathrm{sn}} = 300\ \mathrm{kg\ m^{-3}}$, $k_{\mathrm{snow}} = 0.30\ \mathrm{W\ m^{-1}\ K^{-1}}$) acts in series with the top half-layer of sea ice ($k_{\mathrm{ice}} = 2.03\ \mathrm{W\ m^{-1}\ K^{-1}}$), coupled to linearized atmospheric flux sensitivity $\lambda_{\mathrm{atm}} = \rho_s c_p g_{a,h} + L_{s0}\rho_s g_{a,q}(\partial q_{\mathrm{sat},i}/\partial T) + 4\varepsilon_o\sigma T_i^3$ and basal freezing temperature $T_{f,\mathrm{ocn}}$ via an implicit tridiagonal system for layer temperatures $(T_{l,0}^{\mathrm{new}}, T_{l,1}^{\mathrm{new}}, T_{l,2}^{\mathrm{new}})$. When snow weight depresses the ice surface below sea level, Archimedes snow-ice flooding (Leppäranta, 1983) converts excess snow ($\rho_{s,\mathrm{fl}} = 330\ \mathrm{kg\ m^{-3}}$) and infiltrating seawater ($\Delta m_{\mathrm{sw,fl}}$) into meteoric sea ice while crediting freezing latent heat $L_{f0}\Delta m_{\mathrm{sw,fl}}$ to the mixed layer:

$$
\begin{aligned}
c_{\mathrm{eff},l} &= \frac{h_{\mathrm{lay}}}{\Delta t}\,\rho_i\!\left[c_{p,\mathrm{ice}} + \frac{\mu S_i L_{f0}}{\max(T_0 - \min(T_{l}, T_0 - 0.5),\ 0.5)^2}\right], \qquad k_{\mathrm{top}} = \left(\frac{0.5\,h_{\mathrm{lay}}}{k_{\mathrm{ice}}} + \frac{h_{\mathrm{sn}}}{k_{\mathrm{snow}}}\right)^{-1}, \\
k_{\mathrm{int}} &= \frac{k_{\mathrm{ice}}}{h_{\mathrm{lay}}}, \qquad k_{\mathrm{bot}} = \frac{k_{\mathrm{ice}}}{0.5\,h_{\mathrm{lay}}}, \qquad k_{\mathrm{sfc},0} = \frac{\lambda_{\mathrm{atm}} k_{\mathrm{top}}}{\lambda_{\mathrm{atm}} + k_{\mathrm{top}}}, \qquad T_{\mathrm{eq},0} = T_i + \operatorname{clamp}\!\left(\frac{R_{\mathrm{atm},i}}{\lambda_{\mathrm{atm}}},\ -30,\ 30\right), \\
(c_{\mathrm{eff},0} + k_{\mathrm{sfc},0} + k_{\mathrm{int}})\,T_{l,0}^{\mathrm{new}} - k_{\mathrm{int}}\,T_{l,1}^{\mathrm{new}} &= c_{\mathrm{eff},0} T_{l,0} + k_{\mathrm{sfc},0} T_{\mathrm{eq},0}, \\
-k_{\mathrm{int}}\,T_{l,0}^{\mathrm{new}} + (c_{\mathrm{eff},1} + 2 k_{\mathrm{int}})\,T_{l,1}^{\mathrm{new}} - k_{\mathrm{int}}\,T_{l,2}^{\mathrm{new}} &= c_{\mathrm{eff},1} T_{l,1}, \\
-k_{\mathrm{int}}\,T_{l,1}^{\mathrm{new}} + (c_{\mathrm{eff},2} + k_{\mathrm{int}} + k_{\mathrm{bot}})\,T_{l,2}^{\mathrm{new}} &= c_{\mathrm{eff},2} T_{l,2} + k_{\mathrm{bot}} T_{f,\mathrm{ocn}}, \\
T_i^{\mathrm{raw}} &= \frac{R_{\mathrm{atm},i} + \lambda_{\mathrm{atm}} T_i + k_{\mathrm{top}} T_{l,0}^{\mathrm{new}}}{\lambda_{\mathrm{atm}} + k_{\mathrm{top}}}, \qquad G_{oi} = k_{\mathrm{bot}}\big(T_{f,\mathrm{ocn}} - T_{l,2}^{\mathrm{new}}\big), \\
\Delta m_{\mathrm{sn,fl}} &= \frac{\rho_{s,\mathrm{fl}}}{\rho_{\mathrm{sw}} - \rho_i + \rho_{s,\mathrm{fl}}}\max\!\left(\mathrm{SWE}_{\mathrm{ice}} - \frac{\rho_{\mathrm{sw}} - \rho_i}{\rho_i}\,m_{\mathrm{ice}},\ 0\right), \qquad \Delta m_{\mathrm{sw,fl}} = \frac{\rho_i - \rho_{s,\mathrm{fl}}}{\rho_{s,\mathrm{fl}}}\,\Delta m_{\mathrm{sn,fl}}
\end{aligned} \tag{9.1a}
$$

where $\mu = 0.054\ \mathrm{K\ psu^{-1}}$, $R_{\mathrm{atm},i} = \mathrm{SW}_{\mathrm{abs,ice}} + \mathrm{LW}_\downarrow - \mathrm{LW}_{\uparrow,\mathrm{ice}}^0 - H_{\mathrm{ice}}^0 - L_{s0} E_{\mathrm{ice}}^0$ is the level-$n$ surface energy residual over ice, skin temperature is clamped to $T_i^{\mathrm{new}} = \min(T_i^{\mathrm{raw}}, T_0)$ with excess $f_i\max(T_i^{\mathrm{raw}} - T_0, 0)(\lambda_{\mathrm{atm}} + k_{\mathrm{top}})$ melting snow and ice downward, and $G_{oi}$ is the upward ocean-to-ice basal conductive flux.

Over open water, snowfall imparts latent melt cooling $-L_{f0} P_{\mathrm{snow}}$, and saturation specific humidity accounts for seawater salinity depression via the $0.98$ water-activity factor ($q_{\mathrm{sat,ow}} = 0.98\,\epsilon_w e_{\mathrm{sat}}(T_{\mathrm{ml}})/\max(p_s - e_{\mathrm{sat}}, 0.1 p_s)$) with Bolton (1980, Eq. 10) derivative $\partial q_{\mathrm{sat,ow}}/\partial T$. Upward turbulent and longwave fluxes couple semi-implicitly to the mixed-layer heat capacity $C_w = \rho_{\mathrm{sw}} c_{p,\mathrm{sw}} h_{\mathrm{ml}}$ (Polcher et al., 1998; Best et al., 2004), eliminating explicit $2\Delta t$ oscillations on thin surface layers while conserving energy identically. When open leads lose heat to cold winter air ($1 - f_i > 0.01$, $G_{\mathrm{ow}}^0 < 0$) while bulk $T_{\mathrm{ml}}^*$ remains slightly above freezing ($0 < \Delta T_+ = T_{\mathrm{ml}}^* - T_{f,\mathrm{ocn}} < 0.90\ \mathrm{K}$), $55\%$ of lead cooling forms subgrid frazil ice ($E_{\mathrm{frazil}}$) directly; conversely, positive mixed-layer enthalpy above freezing drives McPhee (1992) turbulent basal melt $E_{\mathrm{basal}}$ ($C_{H,oi} = 0.0012$, shielded by $1 - 0.65 f_i$):

$$
\begin{aligned}
\frac{\partial q_{\mathrm{sat,ow}}}{\partial T} &= q_{\mathrm{sat,ow}}(T_{\mathrm{ml}})\frac{4302.645}{\big(\max(T_{\mathrm{ml}}, 200.0) - 29.65\big)^2}, \qquad \lambda_{\mathrm{ow}} = \rho_s c_p g_{a,h} + L_{v0}\rho_s g_{a,q}\frac{\partial q_{\mathrm{sat,ow}}}{\partial T} + 4\varepsilon_o\sigma T_{\mathrm{ml}}^3, \\
\Delta T_{\mathrm{ml}} &= \frac{\Delta t\big[(1 - f_i) G_{\mathrm{ow}}^0 - f_i G_{oi}\big]}{C_w + \Delta t(1 - f_i)\lambda_{\mathrm{ow}}}, \qquad H_{\mathrm{ow}} = H_{\mathrm{ow}}^0 + \rho_s c_p g_{a,h}\,\Delta T_{\mathrm{ml}}, \\
E_{\mathrm{ow}} &= E_{\mathrm{ow}}^0 + \rho_s g_{a,q}\frac{\partial q_{\mathrm{sat,ow}}}{\partial T}\,\Delta T_{\mathrm{ml}}, \qquad \mathrm{LW}_{\mathrm{emit,ow}} = \max\!\big(\mathrm{LW}_{\mathrm{emit,ow}}^0 + 4\varepsilon_o\sigma T_{\mathrm{ml}}^3\,\Delta T_{\mathrm{ml}},\ 0\big), \\
E_{\mathrm{frazil}} &= \mathbb{I}\big(1 - f_i > 0.01,\ G_{\mathrm{ow}}^0 < 0,\ 0 < \Delta T_+ < 0.90\big)\min\!\left(C_w(0.90 - \Delta T_+),\ -0.55\,\Delta t(1 - f_i) G_{\mathrm{ow}}^0\Big(1 - \frac{\Delta T_+}{0.90}\Big)\right), \\
u_{*,o} &= \max\!\left((1 - 0.65 f_i) u_{*,a}\sqrt{\frac{\rho_s}{\rho_{\mathrm{sw}}}},\ 0.003\right), \qquad E_{\mathrm{basal}} = \min\!\big(C_w\Delta T_+,\ \Delta t\,f_i\,\rho_{\mathrm{sw}} c_{p,\mathrm{sw}} C_{H,oi}\,u_{*,o}\,\Delta T_+\big)
\end{aligned} \tag{9.1b}
$$

where $G_{\mathrm{ow}}^0 = \mathrm{SW}_{\mathrm{abs,ow}} + \mathrm{LW}_\downarrow - \mathrm{LW}_{\uparrow,\mathrm{ow}}^0 - H_{\mathrm{ow}}^0 - L_{v0} E_{\mathrm{ow}}^0 - L_{f0} P_{\mathrm{snow}}$, provisional $T_{\mathrm{ml}}^* = T_{\mathrm{ml}}^n + \Delta T_{\mathrm{ml}}$ and final latent-adjusted $T_{\mathrm{ml}}^{n+1}$ accumulate via Neumaier/Kahan summation, and in fine-ocean coupling (`ocean_coupler.py`) basal melt is additionally rate-limited over $\tau_{\mathrm{basal}} = \max(h_{\mathrm{ml}}, 5.0)/(0.0012\times 0.004)$ ($\sim 6\ \mathrm{h}$ for deep slabs) and damped by $\operatorname{clamp}(\Delta T_+/1.20, 0.15, 1.0)$ whenever net surface enthalpy flux is cooling.

Before evaluating $G_{\mathrm{ow}}^0$, the interfacial fluxes $H_{\mathrm{ow}}^0$, $E_{\mathrm{ow}}^0$, and $\mathrm{LW}_{\mathrm{emit,ow}}^0$ include the Fairall et al. (1996, Eqs. 11–17) and Zeng & Beljaars (2005, Eqs. 3–6) aqueous molecular cool-skin depression $\Delta T_{\mathrm{cool}} = T_{\mathrm{ml}} - T_{\mathrm{ow,skin}}$ between bulk upper-layer temperature $T_{\mathrm{ml}}$ and air–sea interface skin temperature $T_{\mathrm{ow,skin}}$:

$$
\begin{aligned}
Q_{\mathrm{ns}} &= \varepsilon_o(\sigma T_{\mathrm{ml}}^4 - \mathrm{LW}_\downarrow) + H_{\mathrm{ow,bulk}} + L_{v0} E_{\mathrm{ow,bulk}} + L_{f0} P_{\mathrm{snow}}, \qquad u_{*,w} = u_{*,a}\sqrt{\frac{\rho_s}{\rho_{\mathrm{sw}}}}, \\
\delta_{\mathrm{cs}} &= \lambda_s\nu_w\left(u_{*,w}^4 + \frac{16 g \alpha_w \nu_w^3 \max(Q_{\mathrm{ns}}, 0)}{\rho_{\mathrm{sw}} c_{p,\mathrm{sw}} \kappa_w^2}\right)^{-1/4}, \\
f_{c,\mathrm{sw}}(\delta_{\mathrm{cs}}) &= \operatorname{clamp}\!\left(0.065 + 11\,\delta_{\mathrm{cs}} - \frac{6.6\times 10^{-5}}{\max(\delta_{\mathrm{cs}}, 10^{-5})}\left(1 - e^{-\delta_{\mathrm{cs}}/8\times 10^{-4}}\right),\ 0.02,\ 0.20\right), \\
\Delta T_{\mathrm{cool}} &= \min\!\left(\operatorname{clamp}\!\left(\frac{\max(Q_{\mathrm{ns}} - f_{c,\mathrm{sw}}\mathrm{SW}_{\mathrm{abs,ow}},\ 0)\,\delta_{\mathrm{cs}}}{\kappa_w},\ 0,\ 0.60\right),\ \max(T_{\mathrm{ml}} - T_{f,\mathrm{ocn}},\ 0)\right)
\end{aligned} \tag{9.1c}
$$

where $\nu_w = 1.0\times 10^{-6}\ \mathrm{m^2\ s^{-1}}$ is seawater kinematic viscosity, $\kappa_w = 0.60\ \mathrm{W\ m^{-1}\ K^{-1}}$ is thermal conductivity, $\lambda_s = 6$ is the Saunders constant, $\alpha_w(T_{\mathrm{ml}}) = \max(1.67\times 10^{-4} + 1.0\times 10^{-5}(T_{\mathrm{ml}} - 283.15), 2\times 10^{-5})\ \mathrm{K^{-1}}$ is thermal expansion coefficient, $\delta_{\mathrm{cs}}$ is molecular sublayer thickness, $f_{c,\mathrm{sw}}$ is shortwave absorption within $\delta_{\mathrm{cs}}$, and $H_{\mathrm{ow}}^0 = H_{\mathrm{ow,bulk}} - \rho_s c_p g_{a,h}\Delta T_{\mathrm{cool}}$, $E_{\mathrm{ow}}^0 = E_{\mathrm{ow,bulk}} - \rho_s g_{a,q}(\partial q_{\mathrm{sat,ow}}/\partial T)\Delta T_{\mathrm{cool}}$, and $\mathrm{LW}_{\mathrm{emit,ow}}^0 = \max(\varepsilon_o\sigma T_{\mathrm{ml}}^4 - 4\varepsilon_o\sigma T_{\mathrm{ml}}^3\Delta T_{\mathrm{cool}}, 0)$ preserve atmosphere–ocean enthalpy conservation identically.

### 9.3 Option 1: `ocean_mode = "ekman_sw"` (1.5-Layer Ekman + Shallow-Water Ocean, `src/aoba/ocean_ekman.py`)

When rapid multi-year equilibration of tropical upwelling, El Niño–Southern Oscillation waveguides, and subtropical gyres is desired without full 3D thermohaline spin-up, `"ekman_sw"` couples an edge-centered regularized Ekman drift layer ($\tau_{\mathrm{Ek}} = 2\ \mathrm{d}$, $r_E = \tau_{\mathrm{Ek}}^{-1}$, zero coastal flux) to a 1.5-layer reduced-gravity ($g' = 0.03\ \mathrm{m\ s^{-2}}$) shallow-water thermocline of thickness $H_{\mathrm{sw}} \in [h_1 + 20, 800]\ \mathrm{m}$. Subtracting the Ekman transport from the total shallow-water transport yields the geostrophic velocity $u_{g,e}$ without double-counting wind-driven surface drift:

$$
\begin{aligned}
\mathbf{M}_{\mathrm{Ek},e} &= \frac{r_E\boldsymbol{\tau}_e - f_e\hat{\mathbf{k}}\times\boldsymbol{\tau}_e}{f_e^2 + r_E^2}, \qquad \frac{\partial H_{\mathrm{sw}}}{\partial t} = -\nabla_{\mathrm{SCVT}}\cdot(H_{\mathrm{sw},\mathrm{up}} u_{\mathrm{sw}}), \\
u_{g,e} &= u_{\mathrm{sw},e} - \frac{M_{n,\mathrm{Ek},e}}{\rho_w\bar{H}_{\mathrm{sw},e}}
\end{aligned} \tag{9.2}
$$

The shallow-water velocity $u_{\mathrm{sw},e}$ advances via Wicker–Skamarock 3-stage RK3 (CFL $\le 0.40$ at gravity-wave speed $\sqrt{g' \cdot 600\ \mathrm{m}}$) under TRiSK vorticity advection, reduced-gravity plus kinetic-energy Bernoulli pressure gradient, wind-stress acceleration, scale-aware Munk Laplacian viscosity $A_{h,\mathrm{sw}}$, and Rayleigh drag ($\tau_{\mathrm{sw}} = 180\ \mathrm{d}$):

$$
\begin{aligned}
\frac{\partial u_{\mathrm{sw},e}}{\partial t} &= \sum_{e'\in\mathcal{S}(e)} w_{e,e'}\,\frac{\eta_{a,e} + \eta_{a,e'}}{2}\,u_{\mathrm{sw},e'} - \frac{1}{d_{c,e}}\Big(g'(H_{\mathrm{sw},c_1} - H_{\mathrm{sw},c_0}) + K_{\mathrm{sw},c_1} - K_{\mathrm{sw},c_0}\Big) \\
&\quad + \frac{\tau_{n,e}}{\rho_w\max(\bar{H}_{\mathrm{sw},e}, 20)} + A_{h,\mathrm{sw}}(\nabla^2_w u_{\mathrm{sw}})_e - \frac{u_{\mathrm{sw},e}}{\tau_{\mathrm{sw}}}, \\
A_{h,\mathrm{sw}} &= \min\!\left(\beta_0(1.6\,\Delta c_{\min})^3,\ \frac{0.08\,\Delta c_{\min}^2}{\Delta t_{\mathrm{sw}}}\right), \qquad \beta_0 = 2.28\times 10^{-11}\ \mathrm{m^{-1}\ s^{-1}}
\end{aligned} \tag{9.2a}
$$

Heat is transported conservatively across two layers—the mixed layer ($h_1$, $T_1$) and lower thermocline ($h_2 = \max(H_{\mathrm{sw}} - h_1, 20\ \mathrm{m})$, $T_2$)—using anomaly-form upwind advection relative to $T_0 = 273.15\ \mathrm{K}$ ($T'_l = T_l - T_0$), horizontal eddy diffusivity $\kappa_h = 2000\ \mathrm{m^2\ s^{-1}}$, vertical Ekman pumping/entrainment flux $W_E = \nabla_{\mathrm{SCVT}}\cdot M_1$ ($M_{1,e} = M_{\mathrm{Ek},n,e} + \rho_w\bar{h}_{1,e} u_{g,e}$, $M_{2,e} = \rho_w \bar{v}_{\mathrm{sw},e} - M_{1,e}$), diapycnal exchange ($\kappa_v = 2\times 10^{-5}\ \mathrm{m\ s^{-1}}$), coastal glacier-calving latent cooling $Q_{\mathrm{calve}}$ routed to `coastal_ocean_idx`, Kahan compensated summation, and conservative sea-ice freezing whenever $T_1$ or $T_2$ drops below $T_{f,\mathrm{ocn}}$:

$$
\begin{aligned}
\Delta T_1 &= \frac{\Delta t}{\rho_w c_{p,\mathrm{sw}} h_1}\Big[-c_{p,\mathrm{sw}}\big(\nabla_{\mathrm{SCVT}}\cdot(F_{1,\mathrm{adv}} + F_{1,\mathrm{diff}}) - W_E T'_{\mathrm{up}}\big) + c_{p,\mathrm{sw}}\rho_w\kappa_v(T_2 - T_1) - Q_{\mathrm{calve}}\Big], \\
\Delta T_2 &= \frac{h_2^{\mathrm{old}} - h_2^{\mathrm{new}}}{h_2^{\mathrm{new}}}\,T'_2 + \frac{\Delta t}{\rho_w c_{p,\mathrm{sw}} h_2^{\mathrm{new}}}\Big[-c_{p,\mathrm{sw}}\big(\nabla_{\mathrm{SCVT}}\cdot(F_{2,\mathrm{adv}} + F_{2,\mathrm{diff}}) + W_E T'_{\mathrm{up}}\big) - c_{p,\mathrm{sw}}\rho_w\kappa_v(T_2 - T_1)\Big], \\
\Delta m_{\mathrm{ice}} &= \frac{\rho_w c_{p,\mathrm{sw}}}{L_{f0}}\Big[h_1\max(T_{f,\mathrm{ocn}} - T_1^*, 0) + h_2^{\mathrm{new}}\max(T_{f,\mathrm{ocn}} - T_2^*, 0)\Big]
\end{aligned} \tag{9.2b}
$$

where $T'_{\mathrm{up}} = T'_2$ for upwelling ($W_E \ge 0$) and $T'_1$ for downwelling ($W_E < 0$), and $T_1^*, T_2^*$ denote temperatures after Kahan-compensated application of $\Delta T_1, \Delta T_2$ (subsequently clamped upward to $T_{f,\mathrm{ocn}}$).

### 9.4 Option 2: `ocean_mode = "ogcm_3d"` (3D Multi-Layer SCVT OGCM, `src/aoba/ocean_ogcm.py`, `src/aoba/ocean_bc_grid.py`)

For full global thermohaline circulation, deep ocean heat uptake, sea-ice–ocean dynamics, and marine biogeochemistry, `"ogcm_3d"` integrates the 3D hydrostatic Boussinesq primitive equations on a stretched $z^*$ partial-step vertical grid over real bathymetry. Figure 9.2 summarizes the vertical level geometry, partial bottom steps, and hybrid B–C horizontal discretization.

![Figure 9.2: 3D OGCM Vertical Geometry (z*, Partial Bottom Steps) & Hybrid B-C Horizontal Grid](assets/fig_9b_ocean_3d_dynamics.svg)

#### 9.4.1 Stretched Vertical Grid, Earth2014 Bathymetry Mapping, Partial Bottom Steps, $z^*$ Coordinate & Multi-Step Telescoping Strides

To resolve the diurnal mixed layer, pycnocline, and abyssal bathymetry simultaneously without manually tuning per-resolution layer tables, `build_ogcm_dz_levels` constructs $N_{zo} = 64$ (default `[forcing] ocean_nz = 64`) nominal layers spanning from surface thickness $h_{\mathrm{ml},0} = 10.0\ \mathrm{m}$ (`h_ml_ocean = 10.0`) to abyssal depth $H_{\max} = 5500.0\ \mathrm{m}$ via 40 iterations of geometric bisection on stretching ratio $r \in [1.001, 2.0]$ (reverting to the legacy 18-level $6000\ \mathrm{m}$ tuple only when $N_{zo} = 18$ and $h_{\mathrm{ml},0} = 50\ \mathrm{m}$, or uniform spacing if $N_{zo} h_{\mathrm{ml},0} \ge H_{\max}$). Bathymetry and land/ocean masks are mapped without geographic tuning tables directly from `Earth2014` (`SUR`, `BED`, `ICE`, `TBI`) pixels $p$ weighted by $\cos\phi_p$ onto nearest SCVT cell centers $\mathcal{P}_i$:

$$
\begin{aligned}
\sum_{k=0}^{N_{zo}-1} h_{\mathrm{ml},0}\,r^k &= h_{\mathrm{ml},0}\frac{r^{N_{zo}} - 1}{r - 1} = H_{\max}, \qquad \Delta z_{\mathrm{nom},k} = h_{\mathrm{ml},0}\,r^k, \qquad z_{w,k+1} = \sum_{m=0}^k \Delta z_{\mathrm{nom},m}, \qquad z_{c,k} = \frac{z_{w,k} + z_{w,k+1}}{2}, \\
\mathbb{I}_{\mathrm{ocn},p} &= \mathbb{I}(\mathrm{SUR}_p = 0)\,\mathbb{I}(\mathrm{TBI}_p < 0 \lor \mathrm{BED}_p < 0)\,\mathbb{I}(\mathrm{ICE}_p = 0), \\
f_{\mathrm{ocn},i} &= \frac{\sum_{p\in\mathcal{P}_i} w_p \mathbb{I}_{\mathrm{ocn},p}}{\sum_{p\in\mathcal{P}_i} w_p}, \qquad \mathbb{I}_{\mathrm{ocn},i} = \mathbb{I}(f_{\mathrm{ocn},i} \ge 0.5), \qquad z_{\mathrm{bed},i} = \frac{\sum_{p\in\mathcal{P}_i} w_p \mathrm{BED}_p}{\sum_{p\in\mathcal{P}_i} w_p}
\end{aligned} \tag{9.16}
$$

where $w_p = \max(\cos\phi_p, 10^{-4})$ and subgrid topographic roughness $\sigma_{\mathrm{topo},i} = \sqrt{\max(\overline{\mathrm{SUR}^2}_i - \overline{\mathrm{SUR}}_i^2, 0)}$ feeds abyssal tidal mixing in Section 9.4.5.

Full-cell $z$-level models distort continental slopes into coarse staircases. AOBA adopts partial bottom steps (`MIN_PARTIAL_FRAC = 0.35`, `MIN_PARTIAL_DZ_M = 20.0`) with minimum partial-cell thickness $h_{\min,k} = \min(20.0\ \mathrm{m}, 0.35\,\Delta z_{\mathrm{nom},k})$ and strictly monotonic vertical wet masks (`wet_c`) so resting column depths $H_i$ match real bathymetry smoothly without creating vanishingly thin bottom cells:

$$
\begin{aligned}
H_{\mathrm{tgt},i} &= \mathbb{I}_{\mathrm{ocn},i}\operatorname{clamp}\!\big(-z_{\mathrm{bed},i},\ h_{\mathrm{ml},0},\ z_{w,N_{zo}}\big), \qquad h_{c,0,i} = \Delta z_{\mathrm{nom},0}\,\mathbb{I}_{\mathrm{ocn},i}, \\
\mathrm{rem}_{k,i} &= \operatorname{clamp}\!\big(H_{\mathrm{tgt},i} - z_{w,k},\ 0,\ \Delta z_{\mathrm{nom},k}\big), \qquad h_{c,k,i} = \mathrm{rem}_{k,i}\,\mathbb{I}(\mathrm{rem}_{k,i} \ge h_{\min,k})\,\mathbb{I}(h_{c,k-1,i} > 0) \quad (k \ge 1), \\
\mathrm{wet}_{c,k,i} &= \mathbb{I}(h_{c,k,i} > 0), \qquad \mathrm{wet}_{e,k,e} = \mathrm{wet}_{c,k,c_0(e)}\,\mathrm{wet}_{c,k,c_1(e)}, \qquad h_{e,k,e} = \min(h_{c,k,c_0(e)}, h_{c,k,c_1(e)})\,\mathrm{wet}_{e,k,e}, \\
H_i &= \sum_{k=0}^{N_{zo}-1} h_{c,k,i}, \qquad H_e = \sum_{k=0}^{N_{zo}-1} h_{e,k,e}
\end{aligned} \tag{9.17}
$$

To allow large free-surface excursions $\eta_i$ even over shallow shelves without exposing Layer 0, vertical coordinates follow the linear $z^*$ stretching of Adcroft & Campin (2004) and Danilov et al. (2017). Given horizontal volume-flux divergence $\mathcal{D}_{k,i} = \nabla_{\mathrm{SCVT}}\cdot(h_{e,k}(u_k + u_{\mathrm{GM},k}))_i$, upward Eulerian vertical velocity $w_{k-1/2,i}$ and contravariant $z^*$ vertical velocity $w^*_{k+1/2,i}$ satisfy discrete $z^*$ volume conservation identically in every layer:

$$
\begin{aligned}
s_i(\eta_i) &= \operatorname{clamp}\!\left(1 + \frac{\eta_i}{\max(H_i, 1.0)},\ 0.5,\ 1.5\right), \qquad h^*_{k,i}(\eta_i) = h_{c,k,i}\,s_i(\eta_i), \\
w_{k-1/2,i} &= -\sum_{m=k}^{N_{zo}-1} \mathcal{D}_{m,i}, \qquad w^*_{k+1/2,i} = w_{k+1/2,i} - \frac{\sum_{m=k+1}^{N_{zo}-1} h_{c,m,i}}{\max(H_i, 1.0)}\frac{\eta_i^{n+1} - \eta_i^n}{\Delta t}
\end{aligned} \tag{9.18}
$$

With multi-step coupling (`ocean_stride = 6`, `ocean_bgc_stride = 2`), the OGCM advances every $K_{\mathrm{ocn}}$ atmospheric steps with time-averaged surface fluxes over $\Delta t_{\mathrm{ocn}} = K_{\mathrm{ocn}}\Delta t_{\mathrm{atm}}$, while BGC passive tracers advance every $K_{\mathrm{BGC}}$ ocean steps using the exact step-averaged horizontal mass flux $\overline{h_e u_{\mathrm{tot}}} = K_{\mathrm{BGC}}^{-1}\sum_{m=1}^{K_{\mathrm{BGC}}}(h_e u_{\mathrm{tot}})^{(m)}$, mean contravariant vertical flux $\overline{w^*}$, and telescoping bookend free-surface states $(\eta^{(0)}, \eta^{(K_{\mathrm{BGC}})})$ so $z^*$ tracer mass is strictly conserved across stride boundaries.

#### 9.4.2 Nonlinear TEOS-10 Equation of State, Nominal-Level Hydrostatic PGF & Cold-Start 3D $T, S, \eta$ Initialization

Because cabbeling, thermobaricity, and haline contraction govern polar dense-water formation and abyssal stratification, density anomaly $\rho'(T, S, z) = \rho - \rho_0$ ($\rho_0 = 1026.0\ \mathrm{kg\ m^{-3}}$) is evaluated via the Roquet et al. (2015, Table 1) simplified nonlinear TEOS-10 polynomial relative to $T_{\mathrm{ref}} = 283.15\ \mathrm{K}$ and $S_{\mathrm{ref}} = 34.7\ \mathrm{psu}$ ($\Delta T = T - T_{\mathrm{ref}}$, $\Delta S = S - S_{\mathrm{ref}}$), with $\alpha_0 = 1.67\times 10^{-4}\ \mathrm{K^{-1}}$, $\alpha_T = 5.45\times 10^{-6}\ \mathrm{K^{-2}}$, $\alpha_{T2} = 4.50\times 10^{-8}\ \mathrm{K^{-3}}$, $\alpha_z = 1.60\times 10^{-8}\ \mathrm{m^{-1}\ K^{-1}}$, $\beta_0 = 7.80\times 10^{-4}\ \mathrm{psu^{-1}}$, and $\alpha_S = 2.00\times 10^{-6}\ \mathrm{K^{-1}\ psu^{-1}}$. Hydrostatic baroclinic pressure $p_{\mathrm{baroc},k,i}$ integrates in-situ $\rho'$ over fixed nominal thicknesses $\Delta z_{\mathrm{nom},m}$ (Pacanowski & Gnanadesikan, 1998) so a resting horizontally uniform stratified ocean produces identically zero spurious pressure-gradient error over steep partial steps:

$$
\begin{aligned}
\rho'(T, S, z) &= \rho_0\Big[-\big(\alpha_0 + (\alpha_T - \alpha_{T2}\Delta T)\Delta T + \alpha_z z + \alpha_S\Delta S\big)\Delta T + \beta_0\Delta S\Big], \\
p_{\mathrm{baroc},k,i} &= \sum_{m=0}^{k-1} g\,\rho'(T_{m,i}, S_{m,i}, z_{c,m})\,\Delta z_{\mathrm{nom},m} + \frac{1}{2}\,g\,\rho'(T_{k,i}, S_{k,i}, z_{c,k})\,\Delta z_{\mathrm{nom},k}
\end{aligned} \tag{9.3}
$$

Vertical static stability ($N^2$, convective adjustment, shear mixing, tidal mixing, and GM90/Redi neutral slopes) removes compressibility by referencing both adjacent layers to their common interface midpoint $z_{k+1/2} = \frac{1}{2}(z_{c,k} + z_{c,k+1})$ (McDougall, 1987), whereas KPP bulk buoyancy jump $\Delta b_k$ uses surface-referenced potential density at $z_{c,0}$:

$$
\left.\frac{\partial\rho}{\partial z}\right|_{\mathrm{local},\,k+1/2} = \frac{\rho'(T_{k+1}, S_{k+1}, z_{k+1/2}) - \rho'(T_k, S_k, z_{k+1/2})}{\Delta z_{c,k+1/2}}, \qquad \Delta b_k = \frac{g}{\rho_0}\Big[\rho'(T_k, S_k, z_{c,0}) - \rho'(T_0, S_0, z_{c,0})\Big] \tag{9.3b}
$$

where $\Delta z_{c,k+1/2} = \max(\frac{1}{2}(h_{c,k} + h_{c,k+1}), 1.0\ \mathrm{m})$.

For map-free Earth cold-start initialization, ocean temperature $T_{\mathrm{init}}(z,\phi)$ and salinity $S_{\mathrm{init}}(z,\phi)$ are constructed analytically from latitude $\phi$ and relative depth $z_{\mathrm{rel}} = \max(z_{c,k} - \frac{1}{2}\Delta z_{\mathrm{nom},0}, 0)$ with global volume-mean salinity shifted exactly to $S_{\mathrm{ref}} = 34.7\ \mathrm{psu}$, and initial free-surface height $\eta_{\mathrm{init}}$ balances the upper-$2000\ \mathrm{m}$ steric pressure gradient (clamped to $[-3.0, 3.0]\ \mathrm{m}$) to suppress initial abyssal slumping gravity waves:

$$
\begin{aligned}
T_{\mathrm{ocn,raw}}(\phi) &= 301.85 - 23.5\sin^2\phi - \frac{18.5\sin^4\phi}{0.23 + \sin^2\phi}, \qquad d_1(\phi) = 185 + 420\sin^2\phi\cos^2\phi, \qquad d_2(\phi) = 300 + 850\cos^2\phi, \\
D(z_{\mathrm{rel}}, \phi) &= 0.75\exp\!\left[-\left(\frac{z_{\mathrm{rel}}}{d_1(\phi)}\right)^{1.35}\right] + 0.25\exp\!\left(-\frac{z_{\mathrm{rel}}}{d_2(\phi)}\right), \\
T_{\mathrm{prof}}(z, \phi) &= \max\!\big(T_{\mathrm{abyss}} + (T_{\mathrm{ml}}(\phi) - T_{\mathrm{abyss}})D(z_{\mathrm{rel}}, \phi),\ T_{f,\mathrm{ocn}}\big), \qquad A_{\mathrm{sub}} = 0.25\operatorname{clamp}\!\left(\frac{\Delta\mathrm{SST}_{\mathrm{eq-pole}}}{20},\ 0,\ 1\right), \\
\Delta S_{\mathrm{lat}}(\phi) &= \begin{cases} 2.0\sin^8\phi, & \phi \ge 0 \\ 1.60\sin^6|\phi|, & \phi < 0 \end{cases}, \qquad S_{\mathrm{raw}}(z, \phi) = S_{\mathrm{ref}} + A_{\mathrm{sub}}\sin^2(2\phi)\,e^{-z_{\mathrm{rel}}/350} - \Delta S_{\mathrm{lat}}(\phi)\,e^{-z_{\mathrm{rel}}/200}, \\
S_{\mathrm{init}} &= S_{\mathrm{raw}} + S_{\mathrm{ref}} - \frac{\sum_{k,i} V_{k,i} S_{\mathrm{raw},k,i}}{\sum_{k,i} V_{k,i}}, \qquad \eta_{\mathrm{raw}} = -\frac{1}{\rho_0}\int_0^{2000} \rho'(T_{\mathrm{prof}}, S_{\mathrm{init}}, z)\,dz, \qquad \eta_{\mathrm{init}} = \operatorname{clamp}\!\big(\eta_{\mathrm{raw}} - \overline{\eta}_{\mathrm{raw,ocn}},\ -3.0,\ 3.0\big)
\end{aligned} \tag{9.3c}
$$

where $T_{\mathrm{abyss}} = 274.5\ \mathrm{K}$ and $\Delta\mathrm{SST}_{\mathrm{eq-pole}}$ is the global span of initial surface temperature.

#### 9.4.3 Freshwater Plumes, Virtual Salinity Flux & Manizza Bio-Optical Shortwave Penetration

In Boussinesq coordinates, surface evaporation $E$, precipitation $P$, sea-ice formation/melting $\Delta m_{\mathrm{ice}} = m_{\mathrm{ice}}^{n+1} - m_{\mathrm{ice}}^n$ ($S_{\mathrm{ice}} = 4\ \mathrm{psu}$), sea-ice snow change $\Delta\mathrm{SWE}_{\mathrm{ice}}$, coastal river runoff $R_{\mathrm{coast}}$, and glacier calving $Q_{\mathrm{calve}}$ alter salinity via virtual freshwater fluxes. To avoid unphysical freshwater trapping at single coastal grid cells, coastal runoff and calving first undergo 3-ring area-conserving Voronoi smoothing $q^{(r+1)}_i = 0.5\,q^{(r)}_i + 0.5\,A_i^{-1}\sum_{\text{wet } j\sim i} A_j q^{(r)}_j / \max(n_{\mathrm{wet,nb},j}, 1)$ ($r = 0, 1, 2$; unassigned self-fraction retains $\sum_i A_i q^{(3)}_i \equiv \sum_i A_i q^{(0)}_i$). Local air–sea and ice-freezing fluxes ($\Delta m_{\mathrm{ice,frz}} = \max(\Delta m_{\mathrm{ice}}, 0)$) enter Layer 0, whereas sea-ice meltwater ($\Delta m_{\mathrm{ice,mlt}} = \min(\Delta m_{\mathrm{ice}}, 0)$) is distributed over $0\text{--}25\ \mathrm{m}$ (weights $w_{\mathrm{melt},k,i} = \Delta z_{\mathrm{ov}}(k, 25\ \mathrm{m})/\min(H_i, 25\ \mathrm{m})$) and smoothed river/calving inflow over $0\text{--}40\ \mathrm{m}$ (weights $w_{\mathrm{riv},k,i} = \Delta z_{\mathrm{ov}}(k, 40\ \mathrm{m})/\min(H_i, 40\ \mathrm{m})$). Simultaneously, penetrative shortwave radiation is redistributed below Layer 0 via Paulson & Simpson (1977) Jerlov Type IA two-band attenuation modulated dynamically by Manizza et al. (2005) surface chlorophyll $\mathrm{Chl}_0$, with any remaining transmission reaching the seafloor absorbed in the deepest wet cell $k_{\mathrm{bot}}(i)$:

$$
\begin{aligned}
F_{\mathrm{fw,loc},i} &= E_i - P_i + \frac{(1 - S_{\mathrm{ice}}/S^n_{0,i})\,\Delta m_{\mathrm{ice,frz},i} + \Delta\mathrm{SWE}_{\mathrm{ice},i}}{\Delta t}, \\
\Delta S_{k,i} &= S^n_{k,i}\,\frac{\Delta t}{\rho_0\,h_{c,\mathrm{pre},k,i}}\left[\delta_{k,0} F_{\mathrm{fw,loc},i} + w_{\mathrm{melt},k,i}\frac{(1 - S_{\mathrm{ice}}/S^n_{0,i})\,\Delta m_{\mathrm{ice,mlt},i}}{\Delta t} - w_{\mathrm{riv},k,i}(R_{\mathrm{coast},i} + Q_{\mathrm{calve},i})\right]\mathrm{wet}_{c,k,i}, \\
k_{\mathrm{vis},i} &= \frac{1}{23.0} + 0.052\,\big[\operatorname{clamp}(\mathrm{Chl}_{0,i},\ 0.01,\ 10.0)\big]^{0.658}, \qquad I_i(z) = 0.58\,e^{-z/0.35} + 0.42\,e^{-k_{\mathrm{vis},i}\,z}, \\
\Delta T_{\mathrm{SW},k,i} &= \frac{\Delta t\,(1 - f_{\mathrm{ice},i})\,\mathrm{SW}_{\mathrm{net},i}}{\rho_0 c_{p,\mathrm{sw}} h_{c,\mathrm{pre},k,i}}\Big[-\delta_{k,0}\,I_i(z_{w,1}) + (1 - \delta_{k,0})\big(I_i(z_{w,k}) - I_i(z_{w,k+1})\big) + \delta_{k,k_{\mathrm{bot}}(i)}\,I_i(z_{w,k+1})\Big]
\end{aligned} \tag{9.4}
$$

where $h_{c,\mathrm{pre},0,i} = \max(h_{c,0,i} + \eta^n_i, 0.5 h_{c,0,i})$ is pre-step Layer-0 thickness, $\Delta S_{k,i}$ is applied via `_kahan_add` and clamped to $[2.0, 44.0]\ \mathrm{psu}$, and $I_i(z)$ defaults to $k_{\mathrm{vis},i} = 1/23.0\ \mathrm{m^{-1}}$ when marine BGC is inactive.

#### 9.4.4 Selectable Horizontal Dynamical Grids (`ocean_grid_mode`: `"c"`, `"b"`, `"bc"`), Viscosity, $0\text{--}20\ \mathrm{m}$ Wind Stress & 512-Substep GFB Barotropic Solver

Horizontal velocity staggering is selected via `[forcing] ocean_grid_mode` (`src/aoba/ocean_bc_grid.py`, `src/aoba/kernels_ac_grid.py`) to compare or eliminate grid-scale dispersion and coastal Coriolis artifacts:

| `ocean_grid_mode` | Prognostic Velocity Variables | Coriolis & Pressure Discretization | Advantages & Considerations |
| :--- | :--- | :--- | :--- |
| `"bc"` *(default)* | C-grid edge normal `u_edge` + dual-vertex 3D tangent $\mathbf{u}_{\mathrm{vert,xyz}}$ | Coastal-exact $W_e$-adjoint $S_v$-normalized Lamb–Coriolis (`Cor_BC`), coastal-strait planetary fallback, scale-aware divergence damping $a_{\mathrm{div}}$, Hodge–Helmholtz coupling, zero TRiSK weights | Exact energy neutrality at coasts and interiors; suppresses C-grid checkerboard and B-grid divergence noise while preserving coastal boundary currents. |
| `"c"` | Edge-normal velocity `u_edge` | Energy-conserving thickness-weighted Ringler et al. (2010) TRiSK vorticity flux + divergence damping | Minimal memory footprint and exact mass/scalar alignment, but TRiSK stencil requires divergence damping to control Hollingsworth–Bernoulli modes. |
| `"b"` | Dual-vertex 3D tangent $\mathbf{u}_{\mathrm{vert,xyz}}$ | Pointwise vertex Lamb–Coriolis + Moore–Penrose $\mathcal{R}_v$ PGF + Rhie–Chow edge stabilization + coastal drag | Clean geostrophic dispersion on coarse meshes; relies on Rhie–Chow pressure stabilization to suppress checkerboard modes. |

In all modes, total surface stress on edge $e$ combines wind stress (attenuated by $1 - 0.85 f_i$ under free-drift sea ice or $1 - a_{\mathrm{ice}}$ under EVP–ITD) and ice–ocean drag $\boldsymbol{\tau}_{io}$, distributed conservatively over the upper $H_\tau = 20.0\ \mathrm{m}$ so thin surface layers ($h_{c,0} = 10\ \mathrm{m}$) do not experience excessive equatorial stress concentration. In `"c"` mode, 3D baroclinic momentum advances in vector-invariant form via 3-stage WS-RK3 ($\Delta t_s \in \{\Delta t/3, \Delta t/2, \Delta t\}$) with thickness-weighted TRiSK vorticity flux $\mathrm{Rot}_{C,k,e}$, wet-masked Laplacian/biharmonic viscosity ($\delta_{M4} = 0.65\,\Delta c_{\min}$, $\delta_{M2} = 0.16\,\Delta c_{\min}$), CFL-capped upwind vertical momentum advection ($\min(|w_{e,k+1/2}|, 0.40\min(h_{e,k}, h_{e,k+1})/\Delta t)$), divergence damping folded into Bernoulli head ($p_{\mathrm{Bern},k,i} = p_{\mathrm{baroc},k,i} + \rho_0 g\eta^n_i + \rho_0 K_{k,i} - \rho_0 a_{\mathrm{div}} D_{k,i}$), semi-implicit Rayleigh ($r_{\mathrm{Ray}} = (1800\ \mathrm{d})^{-1}$) and quadratic bottom drag ($C_{d,\mathrm{bot}} = 2.5\times 10^{-3}$), and float32-safe increment-form implicit vertical viscosity ($A_{v,\mathrm{tot}} = A_{v,\mathrm{bg}} + K_{v,\mathrm{KPP}} + K_{v,\mathrm{shear}}$):

$$
\begin{aligned}
\left(\frac{\tau_w}{\rho_0 h_e}\right)_{k,e} &= \frac{\tau_{n,e}}{\rho_0}\frac{\max\big(\min(z_{\mathrm{bot},k,e}, 20.0) - z_{\mathrm{top},k,e},\ 0\big)}{\max(h_{e,k,e}, 1.0)\,\max(\min(H_e, 20.0),\ 1.0)}, \qquad K_{k,i} = \frac{1}{4 A_i}\sum_{e\in\mathcal{E}(i)} d_{c,e} d_{v,e}\,u_{k,e}^2, \\
\mathrm{Rot}_{C,k,e} &= \frac{1}{\max(h_{e,k,e}, 1.0)}\sum_{e'\in\mathcal{S}(e)} w_{e,e'}\,\frac{\eta_{a,k,e} + \eta_{a,k,e'}}{2}\,h_{e,k,e'} u_{k,e'}\,\mathrm{wet}_{e,k,e'}, \qquad a_{\mathrm{div}} = 0.030\,\frac{\Delta c_{\min}^2}{\Delta t}, \\
\nu_4 &= \min\!\left(\beta_0(0.65\,\Delta c_{\min})^5,\ 10^{-3}\frac{\Delta c_{\min}^4}{\Delta t}\right), \qquad \nu_{4,\mathrm{eff},k,e} = \operatorname{clamp}\!\left(\max\!\Big(\nu_4,\ \big(c_S S_{\mathrm{vd},k,e} + c_L \Delta c_e \|\nabla\zeta,\nabla D\|_{k,e}\big)\min(\Delta c_e/\Delta c_{\min}, 2)^4\Delta c_{\min}^4\Big),\ 0,\ 0.00135\frac{\Delta c_{\min}^4}{\Delta t}\right), \\
A_h &= \min\!\left(\beta_0(0.16\,\Delta c_{\min})^3,\ 0.04\frac{\Delta c_{\min}^2}{\Delta t}\right), \qquad \frac{\partial \mathbf{u}_o}{\partial t} + (\zeta + f)\hat{\mathbf{k}}\times\mathbf{u}_o = -g\nabla\eta - \nabla\!\left(\frac{p_{\mathrm{baroc}}}{\rho_0} + K - a_{\mathrm{div}}\nabla\cdot\mathbf{u}_o\right) + \frac{\partial}{\partial z}\left(A_{v,\mathrm{tot}}\frac{\partial \mathbf{u}_o}{\partial z}\right) + A_h\nabla_w^2\mathbf{u}_o - \nabla_w^2\big(\nu_{4,\mathrm{eff}}\nabla_w^2\mathbf{u}_o\big) - r_{\mathrm{drag}}\mathbf{u}_o
\end{aligned} \tag{9.6}
$$

where $\nabla^2_w u_{k,e} = \big[(D_{k,c_1} - D_{k,c_0})/d_{c,e} - (\zeta_{k,v_1} - \zeta_{k,v_0})/d_{v,e}\big]\mathrm{wet}_{e,k,e}$ enforces free-slip coastal vorticity $\zeta_{k,v} = 0$ on all vertices with $n_{\mathrm{wet}}(k,v) < 3$, the dynamic Smagorinsky–Leith biharmonic coefficients are $c_S = 0.015$ (Griffies & Hallberg, 2000) and $c_L = 0.035$ (Fox-Kemper & Menemenlis, 2008) with local shear rate $S_{\mathrm{vd},k,e} = \sqrt{\tfrac{1}{2}(\zeta_{k,v_0}^2 + \zeta_{k,v_1}^2 + D_{k,c_0}^2 + D_{k,c_1}^2)}$ and gradient rate $\|\nabla\zeta,\nabla D\|_{k,e} = \sqrt{[( \zeta_{k,v_1} - \zeta_{k,v_0})/d_{v,e}]^2 + [(D_{k,c_1} - D_{k,c_0})/d_{c,e}]^2}$ folded inside the self-adjoint operator $-\nabla_w^2(\nu_{4,\mathrm{eff}}\nabla_w^2\mathbf{u}_o)$, and $(I + \Delta t\,\mathcal{L}_v)\Delta u = -\Delta t\,\mathcal{L}_v u_{\mathrm{rk3}}$ updates vertical momentum shear in increment form.

In `"b"` mode, dual vertices $\hat{\mathbf{r}}_v \in \mathbb{S}^2$ are classified by incident wet edges $n_{\mathrm{wet}}(k,v) = \sum_{e\in\mathcal{E}(v)} \mathrm{wet}_{e,k,e}$ into interior ($n_{\mathrm{wet}} = 3$), coastal/seamount ($1 \le n_{\mathrm{wet}} \le 2$), and dry ($n_{\mathrm{wet}} = 0$). Exact $2\times 2$ Moore–Penrose reconstruction $\mathcal{R}_v$ maps edge scalars to 3D tangent vectors $\mathbf{u}_{k,v}$ (with free-slip 1D coastal tangent projection $\mathcal{P}_{\mathrm{tan},v}$ onto unit coastal tangent $\hat{\mathbf{t}}_{\mathrm{coast},k,v}$), regularized honeycomb Laplacian $\nabla^2_v$ dissipates grid-scale noise, resolution-scaled coastal drag ($0.025 A_v^{-1/2}$) stabilizes boundary layers, and Rhie–Chow stabilization ($\alpha_{\mathrm{RC}} = 0.25$) recovers divergence-free edge velocities $\mathcal{P}_{v\to e}$ without checkerboard pressure modes:

$$
\begin{aligned}
\mathcal{R}_v(u_e)_{k,v} &= \begin{cases} \sum_{m=1}^3 \mathbf{W}_{\mathrm{rec},v,m}\,u_{k,e_m}, & n_{\mathrm{wet}}(k,v) = 3 \\ \sum_{m=1}^3 \mathrm{wet}_{e,k,e_m}\,u_{k,e_m}\,\hat{\mathbf{n}}_{\mathrm{tan},v,e_m}, & 1 \le n_{\mathrm{wet}}(k,v) \le 2 \\ \mathbf{0}, & n_{\mathrm{wet}}(k,v) = 0 \end{cases}, \qquad \mathcal{P}_{v\to e}(\mathbf{u}_v)_{k,e} = \frac{\mathbf{u}_{k,v_0} + \mathbf{u}_{k,v_1}}{2}\cdot\hat{\mathbf{n}}_e\,\mathrm{wet}_{e,k,e}, \\
(\nabla^2_v\mathbf{u})_{k,v} &= \mathcal{P}_{\mathrm{tan},v}\!\left(\sum_{m=1}^3 \frac{d_{c,e_m}\mathrm{wet}_{e,k,e_m}}{\max(A_v, 0.25\bar{d}_{c,v}^2)\max(d_{v,e_m}, 0.40 d_{c,e_m})}\big(\mathbf{u}_{k,\mathrm{nb}(v,m)} - \mathbf{u}_{k,v}\big)\right), \\
r_{\mathrm{coast},k,v} &= \mathbb{I}(1 \le n_{\mathrm{wet}} \le 2)\,0.025\,A_v^{-1/2}\max\big(\|\mathbf{u}_{k,v}\|,\ 0.10\big), \\
u^*_{k,e} &= \mathcal{P}_{v\to e}(\mathbf{u}^*_{k,v}) + 0.25\,\Delta t\left(-\frac{1}{\rho_0}\nabla_e p_{\mathrm{Bern},B} - \mathcal{P}_{v\to e}\mathcal{R}_v\!\left(-\frac{1}{\rho_0}\nabla_e p_{\mathrm{Bern},B}\right)\right)_{k,e}
\end{aligned} \tag{9.19}
$$

with B-grid harmonic cap $A_{h,B} = \min(A_h, 0.012\,\Delta c_{\min}^2/\Delta t)$ and self-adjoint dynamic Smagorinsky biharmonic coefficient $\nu_{4,B,\mathrm{eff},k,v} = \operatorname{clamp}(\max(\min(\nu_4, 2.5\times 10^{-4}\Delta c_{\min}^4/\Delta t),\,0.015\,\Delta c_{\min}^4 S_{B,k,v}),\,0,\,8.0\times 10^{-4}\Delta c_{\min}^4/\Delta t)$ where $S_{B,k,v} = \Delta c_{\min}^{-1}\sqrt{\sum_m w_m \|\mathbf{u}_{k,\mathrm{nb}(v,m)} - \mathbf{u}_{k,v}\|^2}$.

In the default `"bc"` mode, C-grid edges and B-grid dual vertices co-evolve without TRiSK weights. Each wet edge weights its endpoint interior vertices ($I_{\mathrm{int},k,v} = \mathbb{I}(n_{\mathrm{wet}}(k,v) = 3)$) by $\alpha_{k,e} = 1/n_{\mathrm{int},v}(k,e)$ when $n_{\mathrm{int},v} \ge 1$ ($1/2$ in the open ocean, $1$ adjacent to a coastal vertex), and the dual-vertex Lamb vector is normalized by the **exact largest eigenvalue** $S_{k,v} = \lambda_{\max}(\mathbf{G}_{k,v})$ of the local $2\times 2$ tangent-plane Gram matrix $\mathbf{G}_{k,v} = \sum_{m=0}^2 w_{\mathrm{skew},k,e_m}\mathbf{n}_{\mathrm{proj},v,m}\mathbf{n}_{\mathrm{proj},v,m}^\top$ ($\mathbf{n}_{\mathrm{proj},v,m} = \hat{\mathbf{n}}_{e_m} - (\hat{\mathbf{n}}_{e_m}\cdot\hat{\mathbf{r}}_v)\hat{\mathbf{r}}_v$), yielding exact $W_e$-adjoint energy neutrality $\sum_e W_{k,e} u_{C,k,e}\mathrm{Cor}_{\mathrm{BC},k,e} \equiv 0$ ($W_{k,e} = d_{c,e} d_{v,e} h_{e,k,e}$). On narrow coastal-strait edges where both endpoints are coastal ($n_{\mathrm{int},v}(k,e) = 0$), a planetary Coriolis fallback $\boldsymbol{\Lambda}_{\mathrm{coast},k,v} = -f_v(\hat{\mathbf{r}}_v\times\mathcal{R}_v(u_{C,k})_v)$ maintains geostrophic balance across straits:

$$
\begin{aligned}
n_{\mathrm{int},v}(k,e) &= I_{\mathrm{int},k,v_0} + I_{\mathrm{int},k,v_1}, \qquad \alpha_{k,e} = \frac{\mathbb{I}(n_{\mathrm{int},v} \ge 1)}{\max(n_{\mathrm{int},v}, 1)}, \qquad w_{\mathrm{skew},k,e} = \frac{1}{4}\,h_{e,k,e}\,\frac{d_{c,e} d_{v,e}}{\bar{d}_c^2}\,\mathrm{wet}_{e,k,e}\,\alpha_{k,e}, \\
S_{k,v} &= \lambda_{\max}(\mathbf{G}_{k,v}) = \frac{1}{2}\left(\operatorname{tr}\mathbf{G}_{k,v} + \sqrt{\max\!\big((\operatorname{tr}\mathbf{G}_{k,v})^2 - 4\det\mathbf{G}_{k,v},\ 0\big)}\right), \\
\boldsymbol{\Lambda}_{\mathrm{int},k,v} &= -\frac{q^*_{k,v}}{S_{k,v}}\,\hat{\mathbf{r}}_v \times \sum_{m=0}^2 w_{\mathrm{skew},k,e_m}\,u_{C,k,e_m}\,\hat{\mathbf{n}}_{e_m}, \qquad q^*_{k,v} = q_{k,v} - \min\!\left(0.5\,\Delta t,\ \frac{0.25\,d_{v,\min,v}}{\max(\|\mathbf{u}_{B,k,v}\|, 0.05)}\right)\mathbf{u}_{B,k,v}\cdot\nabla_v q_{k,v}, \qquad q_{k,v} = \zeta_{C,k,v} + f_v, \\
\boldsymbol{\Lambda}_{\mathrm{coast},k,v} &= -f_v\big(\hat{\mathbf{r}}_v \times \mathcal{R}_v(u_{C,k})_v\big), \qquad \mathrm{Cor}_{\mathrm{BC},k,e} = \begin{cases} \alpha_{k,e}\big(\boldsymbol{\Lambda}_{\mathrm{int},k,v_0} I_{\mathrm{int},k,v_0} + \boldsymbol{\Lambda}_{\mathrm{int},k,v_1} I_{\mathrm{int},k,v_1}\big)\cdot\hat{\mathbf{n}}_e\,\mathrm{wet}_{e,k,e}, & n_{\mathrm{int},v}(k,e) \ge 1 \\ \frac{1}{2}\big(\boldsymbol{\Lambda}_{\mathrm{coast},k,v_0} + \boldsymbol{\Lambda}_{\mathrm{coast},k,v_1}\big)\cdot\hat{\mathbf{n}}_e\,\mathrm{wet}_{e,k,e}, & n_{\mathrm{int},v}(k,e) = 0 \ \text{(coastal strait)} \end{cases}
\end{aligned} \tag{9.6a}
$$

Following vertical viscosity, `"bc"` applies coastal-exact Hodge–Helmholtz coupling ($\gamma_{\mathrm{rot}} = 0.08$, $\gamma_{\mathrm{div}} = 0.06$, $\alpha_{\mathrm{null}} = 0.04$) to the discrepancy $\delta u_{k,e} = (u^*_{C,k,e} - \mathcal{P}_{v\to e}(\mathbf{u}^*_{B,k})_e)\mathrm{wet}_{e,k,e}$: a purely non-divergent streamfunction update adjusts $u^*_C$ (preserving discrete divergence identically since $\psi_{k,v} \equiv 0$ on coastal/dry vertices), an irrotational gradient update plus fourth-order $\ker(\mathcal{P}_{v\to e})$ nullspace damping $(\mathcal{I} - \mathcal{R}_v\mathcal{P}_{v\to e})^2$ adjusts interior $\mathbf{u}^*_B$, coastal vertices lock to $\mathcal{R}_v(u^{\mathrm{coupled}}_C)$, and post-barotropic velocity increments lift cleanly onto interior vertices:

$$
\begin{aligned}
\psi_{k,v} &= I_{\mathrm{int},k,v}\operatorname{clamp}\!\left(\frac{\min_{e\in\mathcal{E}(v)} d_{v,e}}{6\max_{e\in\mathcal{E}(v)} d_{c,e}},\ 0,\ \frac{1}{6}\right)\sum_{e\in\mathcal{E}(v)} s_{v,e}\,d_{c,e}\,\delta u_{k,e}, \\
u^{\mathrm{coupled}}_{C,k,e} &= \left(u^*_{C,k,e} + \gamma_{\mathrm{rot}}\frac{\psi_{k,v_1} - \psi_{k,v_0}}{d_{v,e}}\right)\mathrm{wet}_{e,k,e}, \\
\Delta D_{k,i} &= (\nabla_{\mathrm{SCVT}}\cdot\delta u_k)_i\,\mathrm{wet}_{c,k,i}, \qquad \Delta u^{\mathrm{div}}_{B,k,e} = -\frac{\gamma_{\mathrm{div}}}{8}\frac{A_{c_0} + A_{c_1}}{2}\frac{\Delta D_{k,c_1} - \Delta D_{k,c_0}}{d_{c,e}}\mathrm{wet}_{c,k,c_0}\mathrm{wet}_{c,k,c_1}, \\
\tilde{\mathbf{u}}_{B,k,v} &= \mathbf{u}^*_{B,k,v} + \mathcal{R}_v(\Delta u^{\mathrm{div}}_{B,k})_v, \qquad \mathbf{n}^{(1)}_{B,k,v} = I_{\mathrm{int},k,v}\,\mathcal{P}_{\mathrm{tan},v}\!\big(\tilde{\mathbf{u}}_{B,k,v} - \mathcal{R}_v\mathcal{P}_{v\to e}(\tilde{\mathbf{u}}_{B,k})_v\big), \\
\mathbf{u}^{\mathrm{coupled}}_{B,k,v} &= \mathcal{P}_{\mathrm{tan},v}\!\Big(\tilde{\mathbf{u}}_{B,k,v} - \alpha_{\mathrm{null}}\big(\mathbf{n}^{(1)}_{B,k,v} - \mathcal{R}_v\mathcal{P}_{v\to e}(\mathbf{n}^{(1)}_{B,k})_v\big)\Big) \quad (n_{\mathrm{wet}} = 3), \\
\mathbf{u}^{n+1}_{B,k,v} &= \mathcal{P}_{\mathrm{tan},v}\!\Big(\mathbf{u}^{\mathrm{coupled}}_{B,k,v} + \mathcal{R}_v\big(u^{n+1}_{C,k} - u^{\mathrm{coupled}}_{C,k}\big)_v\Big) \quad (n_{\mathrm{wet}} = 3)
\end{aligned} \tag{9.20}
$$

Because external gravity waves travel at $c_{\mathrm{bt}} = \sqrt{g\max(H_{\max}, 50\ \mathrm{m})} \approx 232\ \mathrm{m\ s^{-1}}$, the 2D barotropic free-surface mode $(u_{\mathrm{bt}}, \eta)$ is split and sub-cycled up to `MAX_BT_SUBSTEPS = 512` times ($N_{\mathrm{bt}} = \operatorname{clamp}(\lceil\Delta t / (0.62\,\Delta c_{\min}/c_{\mathrm{bt}})\rceil, 1, 512)$, $\Delta t_{\mathrm{bt}} = \Delta t/N_{\mathrm{bt}}$) in a fused GPU kernel using the Generalized Forward–Backward (GFB) scheme (Shchepetkin & McWilliams, 2005; $\gamma_{\mathrm{fb}} = 0.10$) and zero-steady-drag perturbation damping $r_{\mathrm{bt,pert}} = 1/\Delta t$ anchored to pre-step depth-mean velocity $\bar{u}^n_e$, followed by time-averaged barotropic–baroclinic reconciliation:

$$
\begin{aligned}
F_{\mathrm{baro},e} &= \frac{\bar{u}^*_e - \bar{u}^n_e}{\Delta t} + g\frac{\eta^n_{c_1} - \eta^n_{c_0}}{d_{c,e}}\mathrm{wet}_{e,0,e} + r_{\mathrm{bt,pert}}\,\bar{u}^n_e, \\
\eta^{(m+1)}_i &= \operatorname{clamp}\!\Big(\eta^{(m)}_i - \Delta t_{\mathrm{bt}}\,\nabla_{\mathrm{SCVT}}\cdot(H_e u_{\mathrm{bt}}^{(m)})_i,\ -5.0,\ 5.0\Big)\mathbb{I}_{\mathrm{ocn},i}, \qquad \eta_{\mathrm{fb}}^{(m+1)} = (1 + \gamma_{\mathrm{fb}})\eta^{(m+1)} - \gamma_{\mathrm{fb}}\eta^{(m)}, \\
u_{\mathrm{bt},e}^{(m+1)} &= \operatorname{clamp}\!\left(\frac{u_{\mathrm{bt},e}^{(m)} + \Delta t_{\mathrm{bt}}\Big({-g}\dfrac{\eta_{\mathrm{fb},c_1}^{(m+1)} - \eta_{\mathrm{fb},c_0}^{(m+1)}}{d_{c,e}} + F_{\mathrm{baro},e}\Big)}{1 + \Delta t_{\mathrm{bt}}\,r_{\mathrm{bt,pert}}},\ -2.5,\ 2.5\right)\mathrm{wet}_{e,0,e}, \\
\bar{u}_{\mathrm{bt},e} &= \frac{1}{N_{\mathrm{bt}}}\sum_{m=1}^{N_{\mathrm{bt}}} u_{\mathrm{bt},e}^{(m)}, \qquad u^{n+1}_{k,e} = \operatorname{clamp}\!\big(u^*_{k,e} + (\bar{u}_{\mathrm{bt},e} - \bar{u}^*_e),\ -4.0,\ 4.0\big)\mathrm{wet}_{e,k,e}
\end{aligned} \tag{9.21}
$$

To prevent `float32` global mean drift from contaminating dynamic sea-surface height, the wet-ocean area-weighted mean $\overline{\eta}_{\mathrm{ocn}}$ is subtracted from $\eta$ at every step while net surface freshwater and coastal runoff/calving fluxes integrate into a Kahan-compensated global eustatic sea-level state $\eta_{\mathrm{eust}}$, complemented by the global thermosteric sea-level anomaly diagnostic `zostoga` evaluated at fixed initial 3D salinity $S_{\mathrm{init}}$ (`sal_init`):

$$
\eta \leftarrow \eta - \overline{\eta}_{\mathrm{ocn}}, \qquad \Delta\eta_{\mathrm{eust}} = \frac{\overline{(R_{\mathrm{coast}} + P - E)}_{\mathrm{ocn}}\,\Delta t}{\rho_{\mathrm{sw}}}, \qquad \mathrm{zostoga} = \frac{\sum_{k,i}\mathrm{wet}_{c,k,i}\,h_{c,k,i}\,A_i\big(\overline{\rho'_{\mathrm{thermo},0}} - \rho'(T_{k,i}, S_{\mathrm{init},k,i}, z_{c,k})\big)}{\big(\rho_0 + \overline{\rho'_{\mathrm{thermo},0}}\big)\sum_i \mathrm{wet}_{c,0,i}\,A_i} \tag{9.7b}
$$

where $\overline{\rho'_{\mathrm{thermo},0}}$ is the initial `float64` global volume-mean density anomaly.

When `enable_ogcm_ws3_vertical_momentum = true` (default false), first-order upwind vertical momentum advection is omitted from `f_fixed` and replaced by a non-uniform three-point upwind-biased quadratic reconstruction on the stretched $z^*$ grid, evaluated at each stage of the three-stage Wicker and Skamarock (2002) RK3 loop across B-C, C, and B staggering modes (falling back to two-point linear interpolation next to the surface, seafloor, or partial-step wet boundaries). At a wet interior interface $m + 1/2$ separating upper thickness $h_m$ and lower thickness $h_{m+1}$ with clamped upward velocity $w_m = \operatorname{clamp}(\bar{w}_{m+1/2},\,-0.80\,\Delta z_m/\Delta t,\,0.80\,\Delta z_m/\Delta t)$, interior wet cells with wet interfaces on both sides upwind both faces using the cell-centered velocity $w_{c,k} = 0.5(w_k + w_{k-1})$ so two-grid-interval ($2\Delta z$) mode growth remains non-positive under arbitrary $\partial w/\partial z$, while one-sided wet boundary cells apply inflow-only advection. Defining interface-to-center distances $(d_1, d_2, d_3) = (h_d/2,\,h_u/2,\,h_u + h_{u_2}/2)$ from the downwind cell $d$, upwind cell $u$, and second upwind cell $u_2$ yields:

$$
\begin{aligned}
L_d &= \frac{d_2 d_3}{(d_1 + d_2)(d_1 + d_3)}, \qquad L_u = \frac{d_1 d_3}{(d_1 + d_2)(d_3 - d_2)}, \qquad L_{u_2} = 1 - L_d - L_u, \\
u_{m+1/2} &= L_d\,u_d + L_u\,u_u + L_{u_2}\,u_{u_2}, \qquad \left(\frac{\partial u_k}{\partial t}\right)_{\mathrm{vadv}} = \frac{w_{c,k}\,(u_{k+1/2} - u_{k-1/2})}{h_k}
\end{aligned} \tag{9.8b}
$$

For B-grid vertex velocities in `"bc"` and `"b"` modes, the same scalar weights $(L_d, L_u, L_{u_2})$ apply to all three Cartesian components before tangent-plane projection onto the sphere or coastal tangent vector.

#### 9.4.5 KPP Boundary Layer, Direct Voronoi Edge Shear, Bryan–Lewis & Internal Tidal Mixing

Vertical turbulent mixing closes the ocean boundary layer, interior shear instabilities, background diapycnal diffusion, and abyssal internal tides. Under surface wave coupling, surface ocean friction velocity $u_{*,o} = \sqrt{[(1 - A)\tau_a + \tau_{io}]/\rho_0}$ is pre-scaled once by the Langmuir factor $u_{*,o}^{\mathrm{KPP}} = \operatorname{clamp}(E_L, 1.0, 2.2)\,u_{*,o}$ prior to KPP evaluation (the resulting diffusivity $K_{v,\mathrm{tot}}$ is not multiplied a second time by $E_L$). Following Large, McWilliams & Doney (1994, Eq. 24), boundary-layer depth $h_{\mathrm{BL}}$ is determined by linear interpolation of bulk Richardson number $\mathrm{Ri}_{b,k}$ crossing the critical threshold `kpp_ri_crit` $= \mathbf{0.45}$ (bounded under stabilizing forcing $B_0 > 0$ by $\max(0.7 u_{*,o}^{\mathrm{KPP}}/\max(|f_i|, 10^{-5}),\ h_{\mathrm{MLD},0.03})$ and supported above a stratification-damped wind floor $h_{\mathrm{wind,floor}}$ so shallow equatorial thermoclines are never eroded), giving cubic shape $G(\sigma) = \sigma(1 - \sigma)^2$ ($\sigma = z_{w,k+1}/h_{\mathrm{BL}}$), KPP diffusivity $K_{v,\mathrm{KPP}}$, and unstable countergradient flux $F_{\mathrm{NL},\psi}$ ($C_s = 6.33$). Interior shear mixing $K_{v,\mathrm{shear}}$ combines the Large et al. (1994) resolved-shear law ($\nu_0 = 5.0\times 10^{-3}\ \mathrm{m^2\ s^{-1}}$, $\mathrm{Ri}_0 = 0.70$) with a Pacanowski & Philander (1981) shear tail driven by direct C-grid Perot/Voronoi edge shear squared $S^2_{\mathrm{edge},c}$ and accumulated bulk shear $\Delta V^2_k$:

$$
\begin{aligned}
S^2_{\mathrm{edge},c,k+1/2,i} &= \frac{1}{A_i}\sum_{e\in\mathcal{E}(i)} \frac{1}{2}d_{c,e} d_{v,e}\left(\frac{u_{k,e} - u_{k+1,e}}{\Delta z_{e,k+1/2}}\right)^2\mathrm{wet}_{e,k,e}\mathrm{wet}_{e,k+1,e}, \\
\Delta V^2_{k,i} &= \max\!\left((u_{\mathrm{cell},k,i} - u_{\mathrm{cell},0,i})^2 + (v_{\mathrm{cell},k,i} - v_{\mathrm{cell},0,i})^2,\ \frac{1}{2}\left(\sum_{m=0}^{k-1}\sqrt{S^2_{m+1/2,i}}\,\Delta z_{c,m+1/2,i}\right)^2\right), \\
\mathrm{Ri}_{b,k} &= \frac{\Delta b_k\,(z_{c,k} - z_{c,0})}{\Delta V^2_k + 2.1\sqrt{\max(N^2_{\mathrm{lvl},k}, 0)}\,z_{c,k}\,w_{s0,k} + 14.0\,(u_{*,o}^{\mathrm{KPP}})^2 + 10^{-10}}, \qquad \mathrm{Ri}_b(h_{\mathrm{BL}}) = 0.45, \\
\zeta_{10} &= \operatorname{clamp}\!\left(\frac{5 h_{c,0}\kappa\max(B_0, 0)}{(u_{*,o}^{\mathrm{KPP}})^3 + 10^{-12}},\ 0,\ 6\right), \qquad f_{\mathrm{strat}} = \big(1 + 400\max(N^2_{1+1/2}, 0)\big)^{-1/2}, \\
h_{\mathrm{wind,floor}} &= h_{c,0} + \mathbb{I}(u_{*,o}^{\mathrm{KPP}} > 1.5\times 10^{-3})\operatorname{clamp}\!\left(\frac{0.50\,u_{*,o}^{\mathrm{KPP}}}{\max(|f_i|, 2.5\times 10^{-5})}(1 + 1.5\zeta_{10})^{-1/2} f_{\mathrm{strat}},\ 0,\ 15.0\right)
\end{aligned} \tag{9.5a}
$$

where $w_{s0,k} = \kappa\big((u_{*,o}^{\mathrm{KPP}})^3 + 2\max(-B_0, 0)z_{c,k}\big)^{1/3}$ ($\kappa = 0.40$) and $S^2_{k+1/2,i} = \max\big(S^2_{\mathrm{edge},c,k+1/2,i},\ (\partial_z u_{\mathrm{cell}})^2 + (\partial_z v_{\mathrm{cell}})^2\big)$.

Combined with the depth-dependent Bryan–Lewis background diffusivity $K_{v,\mathrm{bg}}(z)$ ($\kappa_{v,\mathrm{bg}} = 1.5\times 10^{-5}$, $\kappa_{v,\mathrm{abyss}} = 3.0\times 10^{-5}\ \mathrm{m^2\ s^{-1}}$) and Simmons et al. (2004) / St. Laurent et al. (2002) internal tidal mixing driven by seafloor slope $|\nabla H|_i$ and subgrid topographic roughness $\sigma_{\mathrm{topo},i}$ ($E_0 = 2.8\times 10^{-3}\ \mathrm{W\ m^{-2}}$, $\Gamma_{\mathrm{tide}} = 0.20$, $q_{\mathrm{tide}} = 0.33$, $\zeta_{\mathrm{tide}} = 500\ \mathrm{m}$), total tracer diffusivity $K_{v,\mathrm{tot}}$ (elevated to $\kappa_{v,\mathrm{conv}} = 1.0\ \mathrm{m^2\ s^{-1}}$ on static density inversions $\partial_z\rho_{\mathrm{local}} < 0$) and momentum viscosity $A_{v,\mathrm{tot}}$ follow:

$$
\begin{aligned}
w_s(\sigma) &= \begin{cases} \kappa\big((u_{*,o}^{\mathrm{KPP}})^3 + 16\kappa\sigma\max(-B_0, 0)h_{\mathrm{BL}}\big)^{1/3}, & B_0 \le 10^{-11} \\ \dfrac{\kappa\,u_{*,o}^{\mathrm{KPP}}}{1 + \operatorname{clamp}\!\big(5 z_{w,k+1}\kappa B_0 / ((u_{*,o}^{\mathrm{KPP}})^3 + 10^{-12}),\ 0,\ 4\big)}, & B_0 > 10^{-11} \end{cases}, \qquad G(\sigma) = \sigma(1 - \sigma)^2, \\
K_{v,\mathrm{KPP}} &= \operatorname{clamp}\!\big(h_{\mathrm{BL}}\,w_s(\sigma)\,G(\sigma),\ 0,\ 0.10\big)\mathbb{I}(0 < \sigma < 1), \qquad F_{\mathrm{NL},\psi} = -6.33\,G(\sigma)\,\overline{w'\psi'}_0\,\mathbb{I}(B_0 < -10^{-11})\mathbb{I}(0 < \sigma < 1), \\
K_{v,\mathrm{shear}}(\mathrm{Ri}_g) &= \nu_0\left[1 - \min\!\left(\frac{\max(\mathrm{Ri}_g, 0)}{0.70},\ 1\right)^2\right]^3 + \frac{\nu_{\mathrm{PP}}}{\big(1 + 5\operatorname{clamp}(\mathrm{Ri}_g, 0, 10)\big)^2}, \\
K_{v,\mathrm{bg}}(z) &= 1.5\times 10^{-5} + 0.75\times 10^{-5}\left[1 + \tanh\!\left(\frac{z - 2000}{800}\right)\right], \\
E_{\mathrm{tide},i} &= E_0\operatorname{clamp}\!\left(\frac{|\nabla H|_i}{4\times 10^{-3}},\ 0,\ 4\right)^2\left[1 + 0.5\operatorname{clamp}\!\left(\frac{\sigma_{\mathrm{topo},i}}{250},\ 0,\ 4\right)\right]\operatorname{clamp}\!\left(\frac{H_i - 80}{220},\ 0.05,\ 1.0\right), \\
K_{v,\mathrm{tide},i}(z) &= \operatorname{clamp}\!\left(\frac{\Gamma_{\mathrm{tide}} q_{\mathrm{tide}} E_{\mathrm{tide},i}}{\rho_0\max(N^2_i(z), 10^{-7})}\frac{e^{-\max(H_i - z, 0)/500}}{500\max(1 - e^{-H_i/500}, 10^{-2})},\ 0,\ 5\times 10^{-3}\right), \\
K_{v,\mathrm{tot}}(z) &= \max\!\big(K_{v,\mathrm{bg}}(z) + K_{v,\mathrm{tide}}(z) + K_{v,\mathrm{KPP}}(z) + K_{v,\mathrm{shear}}(\mathrm{Ri}_g),\ \kappa_{v,\mathrm{conv}}\mathbb{I}(\partial_z\rho_{\mathrm{local}} < 0)\big)
\end{aligned} \tag{9.5}
$$

where $\mathrm{Ri}_g = N^2/(S^2 + 10^{-10})$, $\nu_{\mathrm{PP}}$ (`kpp_pp_tail_nu0`, default $0.0\ \mathrm{m^2\ s^{-1}}$ recovering pure Large et al., 1994 without the Pacanowski & Philander, 1981 interior shear tail), and $\overline{w'\psi'}_0 = (\psi_0^{\mathrm{post}} - \psi_0^{\mathrm{prev}})h_{0,\mathrm{eff}}/\Delta t$ are kinematic surface fluxes of temperature and salinity.

#### 9.4.6 Eddy Parameterizations, Rotated Redi, 2-Substep $z^*$ Zalesak FCT, Deep Acceleration & Voronoi Edge-Cut AMOC/OHT

Unresolved baroclinic instability flattens isopycnals via the Gent–McWilliams (1990) bolus overturning streamfunction $\Psi_{\mathrm{GM}}$ (`kappa_gm`), scaled simultaneously by the Visbeck et al. (1997) slope boost $f_{\mathrm{slope,GM}}$, Hallberg (2013) Rossby-radius attenuation $R_{\mathrm{GM},e}$ (with shallow-shelf taper), the smooth positive-definite Danabasoglu & McWilliams (1995, Eq. A.7) and Griffies (2004, Eq. 16.51) neutral-slope taper $t_{\mathrm{DM95}}$ (`gm_slope_taper_c` $= S_c = 0.004$, `gm_slope_taper_d` $= S_d = 0.001$), and the Ferrari et al. (2008, Eq. 29) quadratic boundary-layer taper on unclamped neutral slope $S_{\mathrm{unc},k+1/2,e}$. Tapering the Redi cross and diagonal components linearly by $t_{\mathrm{Redi}}$ and $t_{\mathrm{Redi}} S_{\mathrm{unc}}^2$ respectively keeps the rotated diffusion tensor positive semi-definite across steep fronts without triggering anti-diffusive vertical inversions. Within the boundary layer, Fox-Kemper et al. (2008, 2011) submesoscale mixed-layer eddies ($\Psi_{\mathrm{MLE}}$) add rapid restratification across surface density fronts, yielding total non-divergent bolus velocity $u_{\mathrm{GM},k,e}$ ($\Psi_{\mathrm{tot}}$ capped by $0.15\min(h_{e,k}, h_{e,k+1})$):

$$
\begin{aligned}
c_{1,e} &= 2.2\sqrt{\operatorname{clamp}\!\left(\frac{H_e}{1500},\ 0.01,\ 1.0\right)}\left[0.65 + \frac{0.35}{1 + (|f_e|/8\times 10^{-5})^2}\right], \qquad L_{d,e} = \frac{c_{1,e}}{\max(|f_e|,\ \sqrt{2\beta_e c_{1,e}},\ 10^{-6})}, \\
S_{\mathrm{unc},k+1/2,e} &= \operatorname{clamp}\!\left(\frac{-\overline{\partial_x\rho'}_e}{\max(\overline{\partial_z\rho_{\mathrm{local}}}_e,\,10^{-5})},\ -1,\ 1\right)\mathrm{wet}_{\mathrm{int},e}, \qquad t_{\mathrm{DM95},k+1/2,e} = \frac{1}{2}\left[1 + \tanh\!\left(\operatorname{clamp}\!\left(\frac{S_c - |S_{\mathrm{unc}}|}{S_d},\ -15,\ 15\right)\right)\right], \\
t_{\mathrm{Redi},k+1/2,e} &= \operatorname{clamp}\!\left(\frac{z_{w,k+1}}{\max(h_{\mathrm{BL},e}, 35)},\ 0,\ 1\right)^2 t_{\mathrm{DM95},k+1/2,e}, \qquad S_{x,k+1/2,e} = t_{\mathrm{Redi},k+1/2,e}\,S_{\mathrm{unc},k+1/2,e}, \\
S_{\mathrm{GM},k+1/2,e} &= \operatorname{clamp}\!\big(t_{\mathrm{DM95},k+1/2,e}\,S_{\mathrm{unc},k+1/2,e},\ -S_{\max},\ S_{\max}\big), \qquad R_{\mathrm{GM},e} = \frac{L_{d,e}^2}{L_{d,e}^2 + d_{c,e}^2}\operatorname{clamp}\!\left(\frac{H_e - 50}{200},\ 0.10,\ 1.0\right), \\
\Psi_{\mathrm{GM},k+1/2,e} &= \kappa_{\mathrm{GM}}\,R_{\mathrm{GM},e}\,f_{\mathrm{slope,GM}}(S_{\mathrm{GM}})\,S_{\mathrm{GM},k+1/2,e}\,\operatorname{clamp}\!\left(\frac{z_{w,k+1}}{\operatorname{clamp}(0.5 h_{\mathrm{BL},e}, 30, 75)},\ 0,\ 1\right), \qquad f_{\mathrm{slope,GM}}(S_{\mathrm{GM}}) = 0.65 + 0.80\operatorname{clamp}\!\left(\frac{|S_{\mathrm{GM}}|}{0.0020},\ 0,\ 1\right), \\
L_{f,e} &= \operatorname{clamp}\!\left(\frac{0.25}{\max(|f_e|, 10^{-6})},\ 1000,\ 15000\right), \qquad C_{\mathrm{FK},e} = 0.06\operatorname{clamp}\!\left(\frac{d_{c,e}}{L_{f,e}},\ 1.0,\ 8.0\right)\frac{|f_e|}{f_e^2 + (5\times 86400)^{-2}}, \\
\Psi_{\mathrm{MLE},k+1/2,e} &= \operatorname{clamp}\!\left(C_{\mathrm{FK},e}\,h_{\mathrm{BL},e}^2\Big({-\frac{g}{\rho_0}}\frac{\rho'_{0,c_1} - \rho'_{0,c_0}}{d_{c,e}}\Big)(1 - \xi^2)\Big(1 + \frac{5}{21}\xi^2\Big),\ -2.5,\ 2.5\right)\mathbb{I}(|\xi| < 1), \\
u_{\mathrm{GM},k,e} &= -\frac{\Psi_{\mathrm{tot},k+1/2,e} - \Psi_{\mathrm{tot},k-1/2,e}}{h_{e,k,e}}, \qquad K_{\mathrm{Redi},e} = \kappa_{\mathrm{Redi}}\big(0.15 + 0.85\,R_{\mathrm{GM},e}\big), \qquad (I + \Delta t\,\mathcal{L}_v)\Delta q = -\Delta t\,\mathcal{L}_v q'
\end{aligned} \tag{9.7}
$$

where $\xi = 2 z_{w,k+1}/\max(h_{\mathrm{BL},e}, 10) - 1$, $\kappa_{\mathrm{Redi}} = 900\ \mathrm{m^2\ s^{-1}}$, and $(I + \Delta t\,\mathcal{L}_v)\Delta q = -\Delta t\,\mathcal{L}_v q'$ is the float32-safe increment-form implicit vertical diffusion operator (with telescoping flux reconstruction ensuring exact column conservation even when $\Delta t K_v/(h^*\Delta z) < 10^{-7}$).

To capture the lagged spin-up of Southern Ocean mesoscale eddy energy and cross-jet eddy suppression under intensifying westerlies (`update_dynamic_gm_eddy_suppression`, `src/aoba/ocean_ogcm.py`; Ferrari & Nikurashin, 2010), each wet ocean cell tracks a prognostic eddy kinetic energy reservoir $E_{\mathrm{eddy}}$ integrated with exact exponential relaxation toward equilibrium energy $E_{\mathrm{eq}}$ over timescale $\tau_{\mathrm{eddy}}$ (`gm_eddy_tau_days`, default $540\ \mathrm{d}$), modulating both GM and Redi edge diffusivities by the factor $f_{\mathrm{FN10},e}$ controlled by `gm_fn10_gamma`:

$$
\begin{aligned}
E_{\mathrm{eddy}}^{n+1} &= E_{\mathrm{eddy}}^n + \big(1 - e^{-\Delta t / \tau_{\mathrm{eddy}}}\big)\big(E_{\mathrm{eq}} - E_{\mathrm{eddy}}^n\big), \\
f_{\mathrm{FN10},e} &= \operatorname{clamp}\!\left(\frac{\sqrt{E_{\mathrm{eddy},e} / \max(E_{\mathrm{eq},e},\,10^{-4})}}{1 + \gamma_{\mathrm{FN10}}\,R_{\mathrm{GM},e}\left(\frac{\max(|\bar{u}_e| - c_{w,e},\,0)}{u_{\mathrm{rms},e}}\right)^2},\,0.18,\,1.40\right), \\
R_{\mathrm{GM},e}^{\mathrm{eff}} &= R_{\mathrm{GM},e}\,f_{\mathrm{FN10},e}, \qquad K_{\mathrm{Redi},e}^{\mathrm{eff}} = K_{\mathrm{Redi},e}\,f_{\mathrm{FN10},e}
\end{aligned} \tag{9.7a}
$$

where $c_{w,e}$ is the baroclinic Rossby wave phase speed, $\bar{u}_e$ is the upper-$1000\ \mathrm{m}$ depth-weighted mean edge flow speed, $u_{\mathrm{rms},e} = \sqrt{\max(E_{\mathrm{eddy},e},\,10^{-3})}$, and $\gamma_{\mathrm{FN10}}$ is the Ferrari–Nikurashin cross-jet suppression parameter.

Isopycnal mixing applies the full 3D rotated Redi (1982) tensor on tracer anomalies $q' = q - q_{\mathrm{ref}}$, decomposed into horizontal edge fluxes $F_{\mathrm{Redi},h}$ (with vertical cross-derivative), CFL-capped explicit vertical cross-fluxes $F_{\mathrm{Redi},v}^{\mathrm{cross}}$ (using Voronoi edge partition weights $w_{\mathrm{vor},e} = \frac{1}{2} d_{c,e} d_{v,e}$), and an implicit diagonal vertical diffusivity $K_{v,\mathrm{Redi}}$ folded directly into $K_{v,\mathrm{eff}} = K_{v,\mathrm{tot}} + K_{v,\mathrm{Redi}}$:

$$
\begin{aligned}
F_{\mathrm{Redi},h,k,e} &= -K_{\mathrm{Redi},e}\,h_{e,k,e}\left(\partial_{x,e} q'_k + \overline{S_{x,e}\,\partial_z q'_e}^{\,z}_k\right)\mathrm{wet}_{e,k,e}, \\
F_{v,\mathrm{cap},k+1/2,i} &= \frac{0.35\min(h^*_{k,i}, h^*_{k+1,i})\big(|q'_{k+1,i} - q'_{k,i}| + 0.5\big)}{\Delta t}, \\
F_{\mathrm{Redi},v,k+1/2,i}^{\mathrm{cross}} &= \operatorname{clamp}\!\left(\frac{\kappa_{\mathrm{Redi}}}{A_i}\sum_{e\in\mathcal{E}(i)} w_{\mathrm{vor},e}\,S_{x,k+1/2,e}\,\frac{\partial_{x,e} q'_k + \partial_{x,e} q'_{k+1}}{2},\ -F_{v,\mathrm{cap}},\ F_{v,\mathrm{cap}}\right), \\
K_{v,\mathrm{Redi},k+1/2,i} &= \frac{\kappa_{\mathrm{Redi}}}{A_i}\sum_{e\in\mathcal{E}(i)} w_{\mathrm{vor},e}\,t_{\mathrm{Redi},k+1/2,e}\,S_{\mathrm{unc},k+1/2,e}^2
\end{aligned} \tag{9.22}
$$

Three-dimensional tracer transport advances in anomaly form $q' = q - q_{\mathrm{ref}}$ via Zalesak (1979) multidimensional flux-corrected transport (FCT) in $z^*$ coordinates, automatically split into two $\Delta t/2$ substeps ($\eta^n \to \eta^{n+1/2} \to \eta^{n+1}$) whenever $\Delta t > 1800\ \mathrm{s}$. With total edge volume flux $U_{k,e} = h_{e,k,e}(u_{k,e} + u_{\mathrm{GM},k,e})$, low-order monotone upwind fluxes $(F^L_h, F^L_v)$ produce predictor $q'_{\mathrm{td}}$, high-order centered fluxes $(F^H_h, F^H_v)$ incorporating $F_{\mathrm{Redi},h}$, $F_{\mathrm{Redi},v}^{\mathrm{cross}}$, and $F_{\mathrm{NL}}$ are limited to local wet-neighbor extrema $(q^{\min}, q^{\max})$ via $R^\pm_{k,i} = \min(1, Q^\pm_{k,i}/P^\pm_{k,i})$, and post-diffusion supercooling in Layer 0 forms sea ice with brine rejection. For accelerated millennial deep spin-up (`ocean_deep_accel` $= \alpha_{\mathrm{deep}} > 1$), slow $T/S$ vertical-diffusion and Redi tendencies below $300\ \mathrm{m}$ scale smoothly via Bryan (1984) depth acceleration $\alpha_{\mathrm{Bryan}}(z_c)$:

$$
\begin{aligned}
q'_{\mathrm{td},k,i} &= q'_{k,i} + \frac{\Delta t\big(-\nabla_{\mathrm{SCVT}}\cdot F^L_{h,k,i} + F^L_{v,k+1/2,i} - F^L_{v,k-1/2,i}\big) - (h^{*,n+1}_{k,i} - h^{*,n}_{k,i})q'_{k,i}}{h^{*,n+1}_{k,i}}, \\
Q^+_{k,i} &= \frac{h^{*,n+1}_{k,i}}{\Delta t}\big(q^{\max}_{k,i} - q'_{\mathrm{td},k,i}\big), \qquad Q^-_{k,i} = \frac{h^{*,n+1}_{k,i}}{\Delta t}\big(q'_{\mathrm{td},k,i} - q^{\min}_{k,i}\big), \\
E_{\mathrm{frz},i} &= \rho_0 c_{p,\mathrm{sw}} h^{*,n+1}_{0,i}\max(T_{f,\mathrm{ocn},i} - T_{0,i},\ 0), \qquad \Delta m_{\mathrm{ice,frz},i} = \frac{E_{\mathrm{frz},i}}{L_{f0}}, \qquad \Delta S_{0,\mathrm{frz},i} = \frac{S_{0,i}\Delta m_{\mathrm{ice,frz},i}}{\rho_0 h^{*,n+1}_{0,i}}, \\
\alpha_{\mathrm{Bryan}}(z_c) &= 1 + (\alpha_{\mathrm{deep}} - 1)\,\frac{1}{2}\left[1 - \cos\!\left(\pi\operatorname{clamp}\!\left(\frac{z_c - 300}{1200},\ 0,\ 1\right)\right)\right]
\end{aligned} \tag{9.23}
$$

Online overturning and heat-transport diagnostics (`msftmz`, `hfbasin`, `mlotst`) integrate directly across exact closed topological Voronoi latitude cuts $\Gamma(\phi_m)$ selecting every wet edge crossing target latitude $\phi_m$ ($\sigma_{m,e} = \pm 1$ for northward crossing, weighted by basin mask $b_{m,e} \in \{0, \frac{1}{2}, 1\}$ for `global`, `atl_arc`, and `indopac`):

$$
\begin{aligned}
V_{\mathrm{north},b}(k, \phi_m) &= \sum_{e\in\Gamma(\phi_m)} b_{m,e}\,\sigma_{m,e}\,d_{v,e}\,h_{e,k,e}\big(u_{k,e} + u_{\mathrm{GM},k,e}\big)\mathrm{wet}_{e,k,e}, \qquad \Psi_{\mathrm{MOC},b}(z_{w,k}, \phi_m) = 10^{-6}\,\rho_0\sum_{l=0}^{k-1} V_{\mathrm{north},b}(l, \phi_m), \\
\mathrm{OHT}_b(\phi_m) &= \rho_0 c_{p,\mathrm{sw}}\sum_{k=0}^{N_{zo}-1}\sum_{e\in\Gamma(\phi_m)} b_{m,e}\,\sigma_{m,e}\,d_{v,e}\,h_{e,k,e}\left[\big(u_{k,e} + u_{\mathrm{GM},k,e}\big)\left(\frac{\theta_{k,c_0} + \theta_{k,c_1}}{2} - 273.15\right) - K_{\mathrm{Redi},e}\frac{\theta_{k,c_1} - \theta_{k,c_0}}{d_{c,e}}\right]\mathrm{wet}_{e,k,e}
\end{aligned} \tag{9.24}
$$

where mixed-layer depth `mlotst` is diagnosed by linear vertical interpolation where surface-referenced potential density $\sigma_0(T_k, S_k, 0)$ exceeds $\sigma_0(10\ \mathrm{m})$ by $0.03\ \mathrm{kg\ m^{-3}}$.

#### 9.4.7 Option 3: `ocean_mode = "prescribed_sst"` (AMIP Sea-Surface Boundary, `src/aoba/ocean_prescribed.py`)

When `ocean_mode = "prescribed_sst"` is selected for AMIP atmosphere-only experiments, mixed-layer ocean temperature $T_{\mathrm{ml}}$, sea-ice mass $m_{\mathrm{ice}}$, and sea-ice snowpack $\mathrm{SWE}_{\mathrm{ice}}$ are updated at each step from daily-binned linear time interpolation of HadISST1 monthly $1^\circ\times 1^\circ$ ASCII archives, custom gridded NPZ files, AOBA Zarr stores, or an analytic seasonal SST climatology fallback ($T_{c,\mathrm{clim}} = -1.8 + 29.8\cos^2\phi + 4.5\sin(2\phi)\sin[2\pi(f_{\mathrm{yr}} - 0.30)]$), with `amip_sst_offset_k` ($\Delta T_{\mathrm{AMIP}}$) applied strictly over open water ($\mathrm{SIC}(t) < 0.15$ and $T_{\mathrm{SST}}(t) > T_{f,\mathrm{ocn}} + 0.15\ \mathrm{K}$). Matching the linear demarcation rule in Eq. (9.1), prescribed sea-ice mass scales **linearly** with $M_{\mathrm{crit}} = 460.0\ \mathrm{kg\ m^{-2}}$ while retaining existing snowpack proportionally:

$$
\begin{aligned}
f_i(t) &= \operatorname{clamp}\big(\mathrm{SIC}(t),\ 0,\ 1\big), \qquad m_{\mathrm{ice}}(t) = 460.0\,f_i(t), \qquad T_{\mathrm{ml}}(t) = \operatorname{clamp}\!\big(T_{\mathrm{SST,eff}}(t),\ T_{f,\mathrm{ocn}},\ 315\ \mathrm{K}\big), \\
\mathrm{SWE}_{\mathrm{ice}}(t) &= \begin{cases} \mathrm{SWE}_{\mathrm{ice}}(t^-)\,\min\!\left(\dfrac{f_i(t)}{\max(f_i(t^-), 0.05)},\ 1.0\right), & f_i(t) > 0.05 \land f_i(t^-) > 0.05 \\ 20.0\,\mathbb{I}\big(f_i(t) > 0.15\big), & f_i(t) > 0.05 \land f_i(t^-) \le 0.05 \\ 0, & f_i(t) \le 0.05 \end{cases}
\end{aligned} \tag{9.7c}
$$

where $T_{\mathrm{SST,eff}}(t)$ is the interpolated (and optionally offset) sea-surface temperature and $\mathrm{SIC}(t)$ is the prescribed sea-ice area fraction; existing sea-ice skin and internal three-layer temperatures $T_i, T_{l}$ are retained across persistent ice cells and reset to $T_{f,\mathrm{ocn}}$ only over newly frozen cells while disabling subgrid oceanic freezing accumulation.

### 9.5 Independent Fine Ocean Grid Coupling (`ocean_glevel > glevel`) & Current-Relative Wind (`src/aoba/ocean_coupler.py`)

When the ocean mesh is finer than the atmospheric mesh (`ocean_glevel > glevel`), coastlines differ between the two grids. Each fine wet ocean cell $j$ maps to its containing parent atmospheric cell $p(j) = \arg\max_i(\mathbf{x}_{\mathrm{ocn},j}\cdot\mathbf{x}_{\mathrm{atm},i})$; if that coarse cell is classified as land ($f_{\mathrm{ocn,coarse}} < 0.5$), `ocn_to_atm_ocn_idx` gathers intensive atmospheric surface properties ($T_a, q_a, z_{0m}, g_a$) from the **nearest coarse ocean cell** so terrestrial skin temperatures and roughness never contaminate coastal fjords. Coarse atmospheric cells containing zero wet fine ocean children route extensive runoff and calving fluxes to the nearest wet fine ocean cell (`orphan_dst`). Ocean-to-atmosphere fields average conservatively by wet area, while extensive atmosphere-to-ocean fluxes apply Barth–Jespersen linear tangent-plane reconstruction with per-parent slope limiter $\alpha_i \in [0, 1]$ ensuring non-negativity, followed by proportional closure of any global residual $\Delta M = \sum_i A_{\mathrm{atm},i} F_i - \sum_j A_{\mathrm{ocn},j} \tilde{F}_j$. When `enable_current_rel_wind = true` in 3D OGCM runs, air–sea momentum and turbulent fluxes use current-relative wind $\mathbf{U}_{\mathrm{rel}}$ (Renault et al., 2016):

$$
\begin{aligned}
\bar{\psi}_{\mathrm{atm},i} &= \frac{\sum_{j:\,p(j)=i} A_{\mathrm{ocn},j}\,w_{\mathrm{wet},j}\,\psi_{\mathrm{ocn},j}}{\sum_{j:\,p(j)=i} A_{\mathrm{ocn},j}\,w_{\mathrm{wet},j}}, \qquad \alpha_i = \min_{j:\,p(j)=i}\,\operatorname{clamp}\!\left(\frac{\max(F_i, 0)}{\max(-\delta c_j,\,10^{-30})},\ 0,\ 1\right), \\
\Delta E_{\mathrm{ocn},j} &= \Delta E_{\mathrm{atm},q(j)} + \delta E_{\mathrm{coast}}, \qquad \delta E_{\mathrm{coast}} = \frac{\sum_{i\in\Omega_{\mathrm{atm}}} A_{\mathrm{atm},i}\,\Delta E_{\mathrm{atm},i} - \sum_{j\in\Omega_{\mathrm{ocn}}} A_{\mathrm{ocn},j}\,\Delta E_{\mathrm{atm},q(j)}}{\sum_{j\in\Omega_{\mathrm{ocn}}} A_{\mathrm{ocn},j}}, \\
\Delta E_{\mathrm{fb},j} &= -\rho_{\mathrm{sw}} c_{p,\mathrm{sw}} h_{\mathrm{ml},j}\left[1 - \exp\!\left(-\frac{\lambda_{\mathrm{as}}\,\Delta t}{\rho_{\mathrm{sw}} c_{p,\mathrm{sw}} h_{\mathrm{ml},j}}\right)\right]\big(T_{\mathrm{ocn},j}^n - \bar{T}_{\mathrm{ocn},p(j)}^n\big), \qquad \Delta E_{\mathrm{tot},j} = \Delta E_{\mathrm{ocn},j} + \big(\Delta E_{\mathrm{fb},j} - \overline{\Delta E}_{\mathrm{fb},p(j)}\big), \\
\mathbf{U}_{\mathrm{rel}} &= \mathbf{u}_a(z_1) - \mathbf{u}_o(z=0)
\end{aligned} \tag{9.8}
$$

where $\lambda_{\mathrm{as}} = \operatorname{clamp}(\rho_a c_p g_{a,h} + \rho_a L_v g_{a,q}\partial_T q_{\mathrm{sat}} + 4\varepsilon_o\sigma T_{\mathrm{ml}}^3,\ 5.0,\ 250.0)\ \mathrm{W\ m^{-2}\ K^{-1}}$ provides a zero-sum sub-cell Haney (1971) / Barnier et al. (1995) / Ma et al. (2016) air–sea feedback relative to each parent cell's area-weighted mean SST $\bar{T}_{\mathrm{ocn},p(j)}^n$.

Because a single coarse atmospheric cell may straddle open water and sea ice on the fine ocean mesh, `apply_atm_surface_increments_to_ocn_sfc` separates total atmospheric enthalpy increment $\Delta E_{\mathrm{atm},p} = \rho_{\mathrm{sw}} c_{p,\mathrm{sw}} h_{\mathrm{ml,atm}}\Delta T_{\mathrm{ml,atm}} - L_{f0}\Delta m_{\mathrm{ice,atm}}$ into two stages before updating fine-grid sea-ice snow $\Delta\mathrm{SWE}_{\mathrm{ice}}$. First, top-melt enthalpy $E_{\mathrm{top,atm},p}$ is distributed strictly onto fine cells weighted by their existing ice mass $m_{\mathrm{ice},j}$ so warm open-water sub-cells cannot steal pack-ice melt; second, the remaining enthalpy $\Delta E_{\mathrm{rem},p}$ is remapped via Eq. (9.8) and partitioned on each fine cell $j$ at its local salinity-dependent freezing point $T_f(S_j)$ into mixed-layer warming/cooling, open-lead winter frazil formation ($0 < \Delta T_{\mathrm{eff},j} = (T_{\mathrm{prov},j} - T_f(S_j)) + c_{\mathrm{comp},j} < 0.90\ \mathrm{K}$ when $\Delta E_{\mathrm{tot},j} < 0$), supercooling freezing, and cooling-shielded McPhee basal melt:

$$
\begin{aligned}
E_{\mathrm{top,atm},p} &= \min\!\big(f_{\mathrm{ice},p}\max(\Delta E_{\mathrm{atm},p}, 0),\ L_{f0}\max(-\Delta m_{\mathrm{ice,atm},p}, 0)\big), \qquad \Delta E_{\mathrm{rem},p} = \Delta E_{\mathrm{atm},p} - E_{\mathrm{top,atm},p}, \\
\tau_{\mathrm{basal},j} &= \frac{\max(h_{\mathrm{ml},j}, 5.0)}{0.0012\times 0.004}, \qquad s_{\mathrm{shield},j} = \begin{cases} \operatorname{clamp}(\Delta T_{\mathrm{eff},j}/1.20,\ 0.15,\ 1.0), & \Delta E_{\mathrm{tot},j} < 0 \\ 1.0, & \Delta E_{\mathrm{tot},j} \ge 0 \end{cases}, \\
f_{\mathrm{basal},j} &= f_{\mathrm{ice},j}\left[1 - \exp\!\left(-\frac{\Delta t}{\tau_{\mathrm{basal},j}}\right)\right] s_{\mathrm{shield},j}, \qquad E_{\mathrm{basal},j} = C_{w,j}\max(\Delta T_{\mathrm{eff},j}, 0)\,f_{\mathrm{basal},j}, \\
E_{\mathrm{frazil},j} &= \mathbb{I}\big(1 - f_{\mathrm{ice},j} > 0.01,\ \Delta E_{\mathrm{tot},j} < 0,\ 0 < \Delta T_{\mathrm{eff},j} < 0.90\big)\min\!\left(C_{w,j}(0.90 - \Delta T_{\mathrm{eff},j}),\ -0.55\,\Delta E_{\mathrm{tot},j}(1 - f_{\mathrm{ice},j})\left(1 - \frac{\Delta T_{\mathrm{eff},j}}{0.90}\right)\right)
\end{aligned} \tag{9.8a}
$$

with physical seawater temperature $T_{\mathrm{next},j}$ clamped strictly to $[T_f(S_j), 313.15\ \mathrm{K}]$ and positive/negative snow-on-ice increments distributed conservatively over ice-covered fine cells.

### 9.6 Prognostic Surface Waves, Voronoi Swell Propagation, Stokes/Langmuir Mixing, Wave-Age Drag & Sea Spray (`src/aoba/ocean_waves.py`)

When `enable_wave_coupling = true`, surface gravity waves are tracked via prognostic significant wave height $H_s$ and peak wave period $T_p$. Wave energy proxy $E_w = \operatorname{clamp}(H_s, 0, 20)^2 f_{\mathrm{open}}$ and energy-weighted period $P_w = E_w T_p$ ($f_{\mathrm{open}} = \mathbb{I}_{\mathrm{ocn}}\operatorname{clamp}(1 - f_{\mathrm{ice}}, 0, 1)$) propagate horizontally across open-ocean edges ($f_{\mathrm{open},c_0} > 0.05 \land f_{\mathrm{open},c_1} > 0.05$) at deep-water group speed $c_g = g T_p / (4\pi)$ using isotropic swell mean-free-path scale $L_{\mathrm{sw}} = 6\times 10^5\ \mathrm{m}$. To ensure strict positivity and unconditional stability across arbitrary Voronoi resolutions, propagation is sub-cycled $N_{\mathrm{sub}} = \operatorname{clamp}(\lceil \Delta t\max_i R_i/0.40\rceil, 1, 32)$ times ($\Delta t_{\mathrm{sub}} = \Delta t/N_{\mathrm{sub}}$) with a hard cell-wise $0.42$-Courant clamp on edge conductance $G_e^{\mathrm{eff}}$:

$$
\begin{aligned}
c_g &= \frac{g T_p}{4\pi}\,f_{\mathrm{open}}, \qquad K_{\mathrm{swell},e} = 0.5\,\bar{c}_{g,e}\,\max(d_{c,e},\ L_{\mathrm{sw}}), \qquad G_e = w_{\mathrm{open},e}\,K_{\mathrm{swell},e}\,\frac{d_{v,e}}{d_{c,e}}, \\
S_i &= \frac{\Delta t_{\mathrm{sub}}}{A_i}\sum_{e\ni i} G_e, \qquad G_e^{\mathrm{eff}} = G_e\,\min\!\left(1.0,\ \frac{0.42}{\max(S_{c_0(e)},\ S_{c_1(e)},\ 10^{-12})}\right), \\
E_w^{(m+1)} &= f_{\mathrm{open},i}\left(E_{w,i}^{(m)} - \frac{\Delta t_{\mathrm{sub}}}{A_i}\sum_{e\ni i} G_e^{\mathrm{eff}}\big(E_{w,i}^{(m)} - E_{w,\mathrm{nb}}^{(m)}\big)\right)
\end{aligned} \tag{9.9a}
$$

and identically for $P_w^{(m+1)}$, recovering $H_s^* = \sqrt{\operatorname{clamp}(E_w^{(N_{\mathrm{sub}})}, 0, 400)} f_{\mathrm{open}}$ and $T_p^* = \operatorname{clamp}(P_w/\max(E_w, 10^{-4}), 2.5, 22.0\ \mathrm{s})$.

Following swell advection, $(H_s, T_p)$ relax toward Pierson–Moskowitz wind-sea equilibrium $(H_{s,\mathrm{eq}}, T_{p,\mathrm{eq}})$ by exact asymmetric exponential integration ($\tau_{\mathrm{grow}} = 6\ \mathrm{h}$ during wind growth $H_{s,\mathrm{eq}} \ge H_s^*$, $\tau_{\mathrm{decay}}(T_p) = 18\ \mathrm{h}\cdot\operatorname{clamp}((T_p/8)^{1.5}, 1, 4)$ during swell decay; Ardhuin et al., 2009). Surface Stokes drift $u_s$ and turbulent Langmuir number $\mathrm{La}_t$ then determine KPP turbulence enhancement $E_L$ (McWilliams & Sullivan, 2000; Takaya et al., 2010) and wave-age drag multiplier $\chi_{\mathrm{drag}}$ (Janssen, 1991):

$$
\begin{aligned}
H_{s,\mathrm{eq}} &= \operatorname{clamp}(0.0246\,U_{10}^2,\ 0,\ 18.0)\,f_{\mathrm{open}}, \qquad T_{p,\mathrm{eq}} = \operatorname{clamp}(0.81\,U_{10},\ 2.5,\ 20.0)\,f_{\mathrm{open}} + 2.5(1 - f_{\mathrm{open}}), \\
H_s^{n+1} &= \operatorname{clamp}\!\Big(H_s^* + \big(1 - e^{-\Delta t/\tau_H}\big)(H_{s,\mathrm{eq}} - H_s^*),\ 0,\ 20.0\Big)\,f_{\mathrm{open}}, \qquad T_p^{n+1} = \operatorname{clamp}\!\Big(T_p^* + \big(1 - e^{-\Delta t/\tau_T}\big)(T_{p,\mathrm{eq}} - T_p^*),\ 2.5,\ 22.0\Big), \\
u_s &= \operatorname{clamp}\!\left(\frac{\pi^3 H_s^2}{g T_p^3},\ 0,\ 1.2\right)\,f_{\mathrm{open}}, \qquad \mathrm{La}_t = \sqrt{\operatorname{clamp}\!\left(\frac{u_{*w}}{\max(u_s, 10^{-4})},\ 0.04,\ 25.0\right)}, \\
E_L &= \operatorname{clamp}\!\left(\sqrt{1 + \frac{0.08}{\mathrm{La}_t^4} + \frac{0.04}{\mathrm{La}_t^2}},\ 1.0,\ 2.2\right), \qquad \chi_{\mathrm{drag}} = \operatorname{clamp}\!\left(\left(\frac{25.0}{\operatorname{clamp}(c_p/u_{*a}, 5, 60)}\right)^{0.25},\ 0.85,\ 1.35\right)
\end{aligned} \tag{9.9}
$$

where $u_{*a} = \sqrt{1.3\times 10^{-3}}\max(U_{10}, 0.5)$ and $c_p = g T_p/(2\pi)$ is peak wave phase speed.

Under storm winds ($U_{10} > 12\ \mathrm{m\ s^{-1}}$), breaking-wave sea spray ($F_{\mathrm{spray}}$) injects additional spume-droplet latent and sensible enthalpy fluxes into the marine boundary layer (Fairall et al., 2009; Andreas et al., 2015), balanced conservatively by compensating mixed-layer cooling $\Delta T_{\mathrm{spray}}$ via Kahan summation:

$$
\begin{aligned}
F_{\mathrm{spray}} &= \operatorname{clamp}\!\left(\left(\frac{\max(U_{10} - 12,\ 0)}{20}\right)^{2.6},\ 0,\ 4.0\right) f_{\mathrm{open}}, \qquad \Delta\mathrm{LH}_{\mathrm{spray}} = \operatorname{clamp}\!\left(120\,F_{\mathrm{spray}}\,\frac{\Delta q}{0.006},\ 0,\ 450\right), \\
\Delta\mathrm{SH}_{\mathrm{spray}} &= \operatorname{clamp}\!\left(25\,F_{\mathrm{spray}}\,\frac{\Delta T_{sa}}{2} - 0.25\,\Delta\mathrm{LH}_{\mathrm{spray}},\ -150,\ 150\right), \qquad \Delta T_{\mathrm{spray}} = -\frac{\Delta t\,(\Delta\mathrm{LH}_{\mathrm{spray}} + \Delta\mathrm{SH}_{\mathrm{spray}})}{\rho_0 c_{p,\mathrm{sw}} h_{\mathrm{ml}}}
\end{aligned} \tag{9.10}
$$

### 9.7 Five-Category ITD & EVP Dynamical Sea Ice (`src/aoba/seaice_evp.py`)

When `enable_seaice_evp_itd = true`, subgrid sea-ice thickness heterogeneity and anisotropic internal ice stress are resolved across five thickness categories ($n \in \{0,\dots,4\}$, lower bounds $0.0, 0.60, 1.40, 2.40, 3.60\ \mathrm{m}$) storing category area fraction $a_n \ge 0$ ($\sum_n a_n = A \le 1$) and grid-mean ice volume $v_n \ge 0$ ($\sum_n v_n = m_{\mathrm{ice}}/\rho_{\mathrm{si}}$). At the start of each dynamical step, thermodynamic mass changes $\Delta v = m_{\mathrm{ice}}^{\mathrm{sfc}}/\rho_{\mathrm{si}} - \sum_n v_n$ from `step_surface` are reconciled conservatively: open-water lateral growth $\Delta v_{\mathrm{lat}} = \Delta v(1 - A)$ expands Category 0 area at pancake-frazil demarcation thickness $h_0 = 0.12\ \mathrm{m}$ while congelation growth $\Delta v_{\mathrm{cong}} = \Delta v\,A$ thickens existing categories in proportion to $a_n/A$, melt ($\Delta v < 0$) shrinks category area via $(v_n^{\mathrm{new}}/v_n)^{0.12}$, category rebinning transfers $(a_n, v_n)$ whenever $h_n = v_n/a_n$ crosses category bounds, and mechanical ridging folds excess area $A_{\mathrm{ex}} = \max(\sum_n a_n - 1, 0)$ into thicker categories while doubling ice thickness ($a_{n+1} \mathrel{+}= 0.5\Delta a_n$). After momentum integration, all 11 sea-ice fields $(a_{0..4}, v_{0..4}, \mathrm{SWE}_{\mathrm{ice}})$ advect conservatively via 2-stage SSP-RK2 (Heun) with horizontal diffusivity $K_{\mathrm{ice}} = 40\ \mathrm{m^2\ s^{-1}}$ (preserving sharp marginal ice zones) and Kahan volume summation, followed by post-advection rebinning and ridging:

$$
\begin{aligned}
\Delta v_{\mathrm{lat}} &= \Delta v\,(1 - A), \qquad \Delta a_{0,\mathrm{lat}} = \min\!\left(\frac{\Delta v_{\mathrm{lat}}}{0.12},\ 1 - A\right), \qquad \Delta v_n = \delta_{n,0}\Delta v_{\mathrm{lat}} + \Delta v_{\mathrm{cong}}\frac{a_n}{\max(A, 10^{-6})} \quad (\Delta v > 0), \\
a_n^{\mathrm{new}} &= a_n\left(\frac{v_n^{\mathrm{new}}}{\max(v_n, 10^{-7})}\right)^{0.12} \quad (\Delta v < 0), \qquad \left(\frac{\partial \mathbf{q}}{\partial t}\right)_{\mathrm{adv}} = -\nabla_{\mathrm{SCVT}}\cdot\big(\mathbf{u}_{\mathrm{ice}}\mathbf{q}_{\mathrm{up}} - K_{\mathrm{ice}}\nabla_e\mathbf{q}\big), \qquad \mathbf{q} = (a_{0..4}, v_{0..4}, \mathrm{SWE}_{\mathrm{ice}})
\end{aligned} \tag{9.25}
$$

Internal sea-ice rheology follows the Elastic–Viscous–Plastic (EVP) formulation of Hunke & Dukowicz (1997, Eqs. 16–17) with Hibler (1979) compressive strength $P$ ($P^* = 2.75\times 10^4\ \mathrm{N\ m^{-2}}$, $C^* = 20$, elliptical aspect ratio $e = 2$) and Kreyscher et al. (2000) linear strain-rate floor $\Delta = \Delta_{\mathrm{kin}} + \Delta_{\min}$ ($\Delta_{\min} = 2.0\times 10^{-9}\ \mathrm{s^{-1}}$). Galilean-invariant weighted least-squares (WLS) cell weights $(w_{11}, w_{22}, w_{12})$ reconstruct the full symmetric strain-rate tensor $(\dot{\varepsilon}_{11}, \dot{\varepsilon}_{22}, \dot{\varepsilon}_{12})$ ($\dot{\varepsilon}_I = \dot{\varepsilon}_{11} + \dot{\varepsilon}_{22}$, $\dot{\varepsilon}_D = \dot{\varepsilon}_{11} - \dot{\varepsilon}_{22}$, $\dot{\varepsilon}_{II} = \sqrt{\dot{\varepsilon}_D^2 + 4\dot{\varepsilon}_{12}^2}$), and a fused GPU kernel runs $N_{\mathrm{EVP}} = 24$ elastic sub-cycles ($\Delta t_e = \Delta t / 24$, $T_{\mathrm{damp}} = 0.36\Delta t$, $\alpha_e = \Delta t_e/T_{\mathrm{damp}}$) advancing all three stress tensor components $(\sigma_1, \sigma_2, \sigma_{12})$ ($\sigma_{11} = \frac{1}{2}(\sigma_1 + \sigma_2)$, $\sigma_{22} = \frac{1}{2}(\sigma_1 - \sigma_2)$) subject to elliptical yield-curve clamping:

$$
\begin{aligned}
P &= P^* V\,\exp\!\big(-C^*(1 - A)\big), \qquad \Delta_{\mathrm{kin}} = \sqrt{\dot{\varepsilon}_I^2 + e^{-2}\dot{\varepsilon}_{II}^2}, \qquad \Delta = \Delta_{\mathrm{kin}} + \Delta_{\min}, \qquad \zeta = \frac{P}{2\Delta}, \qquad \eta = \frac{\zeta}{e^2}, \\
\sigma_1^{\mathrm{new}} &= \operatorname{clamp}\!\left(\frac{\sigma_1 + 2\alpha_e\zeta(\dot{\varepsilon}_I - \Delta_{\mathrm{kin}})}{1 + \alpha_e},\ -2P - 1,\ 0\right), \\
\tilde{\sigma}_2 &= \frac{\sigma_2 + 2\alpha_e\eta\dot{\varepsilon}_D}{1 + \alpha_e}, \qquad \tilde{\sigma}_{12} = \frac{\sigma_{12} + 2\alpha_e\eta\dot{\varepsilon}_{12}}{1 + \alpha_e}, \qquad (\sigma_2^{\mathrm{new}}, \sigma_{12}^{\mathrm{new}}) = \min\!\left(1,\ \frac{P + 1}{\max(\sqrt{\tilde{\sigma}_2^2 + 4\tilde{\sigma}_{12}^2},\ 10^{-12})}\right)(\tilde{\sigma}_2, \tilde{\sigma}_{12})
\end{aligned} \tag{9.11}
$$

By discrete virtual work $-\sum_i A_i(\sigma_{11}\dot{\varepsilon}_{11} + \sigma_{22}\dot{\varepsilon}_{22} + 2\sigma_{12}\dot{\varepsilon}_{12}) = \sum_e d_{c,e} d_{v,e} u_{\mathrm{ice},e} (\nabla\cdot\boldsymbol{\sigma})_e$, the WLS strain-rate operator defines an exact skew-adjoint internal stress divergence $(\nabla\cdot\boldsymbol{\sigma})_e$ on every Voronoi edge. Each EVP sub-cycle solves the momentum equation via a 2-stage semi-implicit midpoint scheme with implicit quadratic ocean drag ($C_w = 5.5\times 10^{-3}$, $m_{\mathrm{safe},e} = \max(m_{\mathrm{ice},e}, 10\ \mathrm{kg\ m^{-2}})$, speed cap $u_{\mathrm{cap}} = \min(0.60, 0.25\,\Delta c_{\min}/\Delta t)$), and passes ice–ocean stress $\tau_{io,e} = a_{\mathrm{ice},e}\rho_0 C_w|u_{\mathrm{ice},e} - u_{o,0,e}|(u_{\mathrm{ice},e} - u_{o,0,e})$ directly to the OGCM:

$$
\begin{aligned}
(\nabla\cdot\boldsymbol{\sigma})_e &= -\frac{1}{d_{c,e} d_{v,e}}\sum_{i\in\{c_0(e), c_1(e)\}} A_i\big(\sigma_{11,i} w_{11,i,e} + \sigma_{22,i} w_{22,i,e} + 2\sigma_{12,i} w_{12,i,e}\big), \\
m_{\mathrm{ice}}\frac{\partial\mathbf{u}_{\mathrm{ice}}}{\partial t} &= -m_{\mathrm{ice}} f\hat{\mathbf{k}}\times\mathbf{u}_{\mathrm{ice}} + A\boldsymbol{\tau}_a + A\rho_0 C_w\big(|\mathbf{u}_o - \mathbf{u}_{\mathrm{ice}}| + 0.05\big)(\mathbf{u}_o - \mathbf{u}_{\mathrm{ice}}) - m_{\mathrm{ice}} g\nabla\eta + \nabla\cdot\boldsymbol{\sigma}
\end{aligned} \tag{9.12}
$$

When `enable_seaice_evp_itd = false`, `step_seaice_drift_voronoi` provides an analytical regularized $f$–$r_{\mathrm{ice}}$ ($r_{\mathrm{ice}} = 5.5\times 10^{-5}\ \mathrm{s^{-1}}$) free-drift fallback with plastic ridging taper $\operatorname{clamp}((1500 - m_{\mathrm{ice}})/600, 0, 1)$.

When `enable_seaice_fct_advection = true` (default false), the SSP-RK2 upwind advection step in Eq. (9.25) is replaced by a midpoint second-order Zalesak (1979) Flux-Corrected Transport (FCT) step on the ocean-only Voronoi stencil ($\mathrm{mask}_e = 1$). Using the low-order upwind-plus-diffusion tendency $t_L$, the predictor $q_{\mathrm{td}} = \max(q + \Delta t\,t_L, 0)$, and the midpoint state $q_{1/2} = \max(q + 0.5\Delta t\,t_L, 0)$, the anti-diffusive outward edge flux $a_{c\to n}$ and cellwise limiter ratios $(R_c^+, R_c^-)$ are:

$$
\begin{aligned}
F_{L,c\to n} &= \max(u_{\mathrm{out}}, 0)\,q_c + \min(u_{\mathrm{out}}, 0)\,q_n - K_{\mathrm{ice}}\,d_{c,e}^{-1}(q_n - q_c), \\
F_{H,c\to n} &= \tfrac{1}{2}u_{\mathrm{out}}\big(q_{1/2,c} + q_{1/2,n}\big) - K_{\mathrm{ice}}\,d_{c,e}^{-1}(q_{1/2,n} - q_{1/2,c}), \qquad a_{c\to n} = F_{H,c\to n} - F_{L,c\to n}, \\
R_c^+ &= \operatorname{clamp}\!\left(\frac{q_c^{\max} - q_{\mathrm{td},c}}{\Delta t\sum_{n\in\mathcal{N}_{\mathrm{ocn}}(c)}\max(-w_e a_{c\to n}, 0) + \varepsilon},\ 0,\ 1\right), \qquad R_c^- = \operatorname{clamp}\!\left(\frac{q_{\mathrm{td},c} - q_c^{\min}}{\Delta t\sum_{n\in\mathcal{N}_{\mathrm{ocn}}(c)}\max(w_e a_{c\to n}, 0) + \varepsilon},\ 0,\ 1\right), \\
\Delta q_{\mathrm{FCT},c} &= \Delta t\left(t_{L,c} - \sum_{n\in\mathcal{N}_{\mathrm{ocn}}(c)} w_e\,C_{c,n}\,a_{c\to n}\right)
\end{aligned} \tag{9.12b}
$$

where $w_e = d_{v,e}/A_c$, $\varepsilon = 10^{-12}$, the local extrema $(q_c^{\min}, q_c^{\max})$ span $q$ and $q_{\mathrm{td}}$ over cell $c$ and its wet ocean neighbors (excluding land), and $C_{c,n} = \min(R_c^-, R_n^+)$ for $a_{c\to n} \ge 0$ or $\min(R_c^+, R_n^-)$ for $a_{c\to n} < 0$.

### 9.8 Ten-Tracer 3D FlexPFT Marine Biogeochemistry, OMIP/mocsy 2.0 Carbonate System & $\mathrm{O}_2$ / OMZ / Benthic Denitrification (`src/aoba/ocean_bgc.py`)

When `enable_ocean_bgc = true`, ten 3D prognostic tracers—nitrate $\mathrm{NO}_3$ (`no3`), phytoplankton nitrogen $P$ (`phy`), phytoplankton carbon $P_C$ (`phy_c`), zooplankton nitrogen $Z$ (`zoo`), detrital nitrogen $D_N$ (`det_n`), detrital carbon $D_C$ (`det_c`), dissolved inorganic carbon $\mathrm{DIC}$ (`dic`), total alkalinity $\mathrm{Alk}$ (`alk`), dissolved iron $\mathrm{Fe}$ (`fe`), and (when `enable_ocean_o2_omz = true`) dissolved oxygen $\mathrm{O}_2$ (`o2`)—alongside a prognostic chlorophyll-to-nitrogen ratio state `chl_to_n` ($[\mathrm{g\ Chl\ (mol\ N)^{-1}}]$) are advected and diffused by the OGCM's batched 2-substep $z^*$ Zalesak FCT, rotated Redi tensor, and increment-form implicit vertical diffusion solvers. Map-free cold-start profiles initialize global volume means at $\overline{\mathrm{NO}_3} = 30.5$, $\overline{\mathrm{DIC}} = 2250$, $\overline{\mathrm{Alk}} = 2424\ \mathrm{mmol\ m^{-3}}$, $\mathrm{Fe}(z) = 0.25 + 0.45(1 - e^{-z/500})\ \mathrm{nM}$, and an AOU-consistent vertical oxygen profile $\mathrm{O}_2(z) = \operatorname{clamp}(250 - 135\exp[-((z - 650)/380)^2] - 45(1 - e^{-z/1200}),\ 25,\ 340)\ \mathrm{mmol\ m^{-3}}$.

Prognostic 3D dissolved iron $\mathrm{Fe}\ [\mathrm{nM} = \mu\mathrm{mol\ Fe\ m^{-3}}]$ balances surface mineral dust deposition ($3.5\%$ Fe, $2\%$ solubility), pyrogenic wildfire black-carbon deposition ($4\%$ Fe/BC mass, $15\%$ solubility; Ito et al., 2019), and riverine bioavailable iron $F_{\mathrm{Fe,riv}}$ against biological uptake/remineralization ($R_{\mathrm{Fe:C}} = 4.5\times 10^{-3}\ \mu\mathrm{mol\ Fe\ (mmol\ C)^{-1}}$) and Parekh quadratic Fe–ligand speciation ($L_{\mathrm{tot}} = 0.55\ \mathrm{nM}$, $K_{\mathrm{FeL}} = 100\ \mathrm{nM^{-1}}$) where free inorganic iron $\mathrm{Fe}'$ undergoes detritus-modulated scavenging ($k_{\mathrm{scav,ex}} = 0.045\ \mathrm{d^{-1}}$, background $k_{\mathrm{scav,bg}} = 10^{-4}\ \mathrm{d^{-1}}$):

$$
\begin{aligned}
S_{\mathrm{Fe}} &= \frac{1.253\times 10^4\,F_{\mathrm{dust,dep}} + 1.07\times 10^5\,F_{\mathrm{BC,dep}} + 10^6\,F_{\mathrm{Fe,riv}}}{h_0}, \qquad b_{\mathrm{lig}} = \mathrm{Fe} - L_{\mathrm{tot}} - K_{\mathrm{FeL}}^{-1}, \\
\mathrm{Fe}' &= \frac{1}{2}\left(b_{\mathrm{lig}} + \sqrt{b_{\mathrm{lig}}^2 + 4 K_{\mathrm{FeL}}^{-1}\mathrm{Fe}}\right), \\
\Delta\mathrm{Fe}_{\mathrm{scav}} &= -\mathrm{Fe}'\Big[-\operatorname{expm1}\!\left(-k_{\mathrm{scav,ex}}\big(0.35 + 0.65\operatorname{clamp}(D_C/2,\ 0,\ 3)\big)\Delta t_{\mathrm{d}}\right)\Big] - \mathrm{Fe}\Big[-\operatorname{expm1}\!\big(-k_{\mathrm{scav,bg}}\Delta t_{\mathrm{d}}\big)\Big]
\end{aligned} \tag{9.12b}
$$

In addition to seafloor benthic iron release ($\mathbb{I}_{\mathrm{bot},k,i}$, combining deep hydrothermal background $0.08$ and reducing shelf-sediment flux $1.75\,e^{-z_{\mathrm{bot}}/600}\ \mu\mathrm{mol\ Fe\ m^{-2}\ d^{-1}}$), subgrid continental-margin slopes release dissolved iron across lateral wet–dry cell walls ($f_{\mathrm{wall},k,i} = n_{\mathrm{dry,nb}}(k,i)/n_{\mathrm{nb}}(i)$ on non-bottom wet layers) alongside biological Fe uptake and regeneration:

$$
\Delta\mathrm{Fe}_{\mathrm{sed},k,i} = \frac{\Delta t_d}{h^*_{k,i}}\Big[\mathbb{I}_{\mathrm{bot},k,i}\big(0.08 + 1.75\,e^{-z_{\mathrm{bot},k,i}/600}\big) + (1 - \mathbb{I}_{\mathrm{bot},k,i})\cdot 0.35\times 1.75\,f_{\mathrm{wall},k,i}\,e^{-z_{c,k}/600}\Big], \qquad \Delta\mathrm{Fe}_{\mathrm{bio}} = R_{\mathrm{Fe:C}}\big(-\Delta C_{\mathrm{up}} + \Delta C_{Z,\mathrm{resp}} + \Delta C_{\mathrm{remin}} + \Delta C_{\mathrm{DOM}} + \Delta C_{\mathrm{benth}}\big) \tag{9.26}
$$

Phytoplankton growth, C:N stoichiometry, and chlorophyll photoacclimation follow the optimality-based FlexPFT framework (Pahlow et al., 2013; Smith et al., 2016; Sasai et al., 2022, Eqs. 2–7). Under chlorophyll self-shading ($k_d = 0.04 + 0.03\,\mathrm{Chl}$) and Arrhenius temperature scaling $F(T) = \exp[-(E_a/R)(T^{-1} - T_{\mathrm{ref}}^{-1})]$ ($E_a = 32\ \mathrm{kJ\ mol^{-1}}$, $T_{\mathrm{ref}} = 293.15\ \mathrm{K}$), optimal chloroplast $\mathrm{Chl:C}$ ratio $\hat{\theta}$ ($\alpha_I = 0.48$, $\zeta^{\mathrm{Chl}} = 0.60$, $R_M^{\mathrm{Chl}} = 0.05\ \mathrm{d^{-1}}$) uses weakly temperature-buffered photoacclimation potential $V_{0,\mathrm{Chl}} = \mu_{\max}\sqrt{\max(F(T), 0.04)}$ ($\mu_{\max} = 2.15\ \mathrm{d^{-1}}$) above threshold irradiance $I_0 = \zeta^{\mathrm{Chl}} R_M^{\mathrm{Chl}}/\alpha_I$. Potential nitrogen uptake $\hat{V}^N$ ($\hat{V}_0 = 1.7\ \mathrm{d^{-1}}$, $\hat{A}_0 = 3.8$), optimal cellular N:C quota $Q$ ($Q_s = 0.0195$, $Q \in [1.05\,Q_s, 0.25]$), size-aware 3D iron co-limitation $f_{\mathrm{Fe}}$ ($K_{\mathrm{Fe}}(P)$ scaling from $0.044\ \mathrm{nM}$ in oligotrophic picophytoplankton to $0.22\ \mathrm{nM}$ in high-biomass blooms), uptake carbon-to-nitrogen ratio $\mathrm{CN}_{\mathrm{up}}$, and time-relaxed cellular $\mathrm{Chl:N}$ with chloroplast allocation $f_C$ and nocturnal retention ($\exp(-0.05 F(T)\Delta t_d)$ for $I \le I_0$) follow analytically:

$$
\begin{aligned}
\hat{\theta} &= \mathbb{I}(I > I_0)\left[\frac{1}{\zeta^{\mathrm{Chl}}} + \frac{V_{0,\mathrm{Chl}}}{\alpha_I I}\Big(1 - W_0(e^y)\Big)\right], \qquad y = \ln\!\left(1 + \frac{R_M^{\mathrm{Chl}}}{\mu_{\max}}\right) + 1 + \frac{\alpha_I I}{\zeta^{\mathrm{Chl}} V_{0,\mathrm{Chl}}}, \qquad V_L = V_0\left(1 - e^{-\alpha_I\hat{\theta} I / V_0}\right), \\
\hat{V}^N &= \frac{V_{0,N}\,\mathrm{NO}_3}{\mathrm{NO}_3 + \dfrac{V_{0,N}}{A_{0,N}} + 2\sqrt{\dfrac{V_{0,N}}{A_{0,N}}\,\mathrm{NO}_3}}, \qquad Q = Q_s\left(1 + \sqrt{1 + \frac{1}{Q_s(V_L/\hat{V}^N + \zeta^N)}}\right), \qquad f_V = \frac{1 - Q_s/Q}{1 + (\hat{V}^N/V_L)(\zeta^N + Q^{-1})}, \\
K_{\mathrm{Fe}}(P) &= 0.22\left(0.20 + 0.80\,\frac{P}{P + 0.25}\right), \qquad f_{\mathrm{Fe}} = \frac{\mathrm{Fe}}{\mathrm{Fe} + K_{\mathrm{Fe}}(P)}, \qquad \mu_{\mathrm{fl}} = \frac{f_V\hat{V}^N}{Q}\,f_{\mathrm{Fe}}, \qquad \mathrm{CN}_{\mathrm{up}} = \min\!\left(\frac{1}{Q},\ 12.0\right), \\
f_C &= \operatorname{clamp}\!\left(1 - \frac{Q_s}{Q} - f_V,\ 0.08,\ 0.95\right), \qquad (\mathrm{Chl:N})^{n+1} = \begin{cases} (\mathrm{Chl:N})^n + \big(1 - e^{-\max(\mu_{\mathrm{fl}}, 0.35)\Delta t_d}\big)\big(\frac{f_C\hat{\theta}}{Q} - (\mathrm{Chl:N})^n\big), & I > I_0 \\ (\mathrm{Chl:N})^n\,e^{-0.05 F(T)\Delta t_d}, & I \le I_0 \end{cases}
\end{aligned} \tag{9.13}
$$

where $V_0 = \mu_{\max} F(T)$, $V_{0,N} = \hat{V}_0 F(T)$, $A_{0,N} = \hat{A}_0 F(T)$, $\zeta^N = 0.60$, $(\mathrm{Chl:N})^{n+1} \in [0.03, 3.5]\ \mathrm{g\ Chl\ (mol\ N)^{-1}}$, and diagnostic chlorophyll is $\mathrm{Chl} = P\cdot(\mathrm{Chl:N})^{n+1}$.

Nutrient- and iron-bounded uptake ($\Delta N_{\mathrm{up}} = \min(\mu_{\mathrm{fl}} P\Delta t_d,\ 0.5\mathrm{NO}_3,\ 0.5\mathrm{Fe}/(R_{\mathrm{Fe:C}}\mathrm{CN}_{\mathrm{up}}))$, $\Delta C_{\mathrm{up}} = \mathrm{CN}_{\mathrm{up}}\Delta N_{\mathrm{up}}$) feeds a conservative NPZD + $P_C$ + $\mathrm{CaCO}_3$ food web with dynamic algal cell ratio $q_{\mathrm{C:N}} = \operatorname{clamp}(P_C/\max(P, 10^{-6}), 4, 40)$, Holling Type III grazing ($g_{\max} = 1.0\ \mathrm{d^{-1}}$, $K_G = 0.65\ \mathrm{mmol\ N\ m^{-3}}$, $\gamma_Z = 0.70$), phytoplankton mortality ($m_P = 0.015\ \mathrm{d^{-1}}$, $m_{P2} = 0.05$), zooplankton excretion ($r_Z = 0.07\ \mathrm{d^{-1}}$) and quadratic mortality ($m_{Z2} = 0.28$), homeostatic Redfield zooplankton excess-carbon respiration ($R_{\mathrm{C:N}} = 106/16 = 6.625$), phytoplankton-biomass-dependent detrital export vs rapid microbial DOM recycling ($f_{\mathrm{det}}(P) = 0.16 + 0.36\,P/(P + 0.25)$), $\mathrm{CaCO}_3$ rain ratio $r_{\mathrm{CaCO_3}} = 0.07$ ($-2\ \mathrm{eq/mol\ CaCO}_3$), exponential detritus decay ($r_{D0} = 0.105\ \mathrm{d^{-1}}$), and unconditionally stable backward-Euler Martin-curve vertical sinking ($w_{s,0} = 22.0\ \mathrm{m\ d^{-1}}$, $b = 0.858$, Kriest & Oschlies, 2008) with instantaneous seafloor remineralization (`benth_n`, `benth_c`, `benth_caco3`):

$$
\begin{aligned}
\Delta N_{\mathrm{graz}} &= g_{\max} F(T)\frac{P^2}{K_G^2 + P^2} Z\,\Delta t_d, \qquad \Delta N_{\mathrm{pmort}} = \big(m_P F(T) P + m_{P2} P^2\big)\Delta t_d, \\
\Delta C_{Z,\mathrm{resp}} &= \gamma_Z\Delta N_{\mathrm{graz}}\big(q_{\mathrm{C:N}} - R_{\mathrm{C:N}}\big) + \Delta N_{Z,\mathrm{excr}}\,R_{\mathrm{C:N}}, \qquad f_{\mathrm{remin}} = -\operatorname{expm1}\big(-r_{D0} F(T)\Delta t_d\big), \\
\Delta D_N &= f_{\mathrm{det}}(P)\big(\Delta N_{\mathrm{pmort}} + (1 - \gamma_Z)\Delta N_{\mathrm{graz}}\big) + \Delta N_{Z,\mathrm{mort}} - f_{\mathrm{remin}} D_N, \\
\Delta\mathrm{Alk} &= -\Delta\mathrm{NO}_3 - 2\,r_{\mathrm{CaCO_3}}\big(\Delta C_{P\to D} + \Delta C_{\mathrm{fecal},D} + \Delta C_{Z,\mathrm{mort}} - f_{\mathrm{remin}} D_C\big), \\
w_s(z) &= \operatorname{clamp}\!\left(22.0 + \frac{r_{D0} F(T)}{0.858}\,z_{\mathrm{bot}},\ 22.0,\ 180.0\right), \qquad D_k^{n+1} = \frac{h^*_k D_k^* + F_{\mathrm{in},k}}{h^*_k + w_s(z_k)\Delta t_d}
\end{aligned} \tag{9.27}
$$

When silicate weathering is inactive (`balance_caco3_burial = true`), riverine weathering alkalinity $\Delta\mathrm{Alk}_{\mathrm{riv}}$ (carrying $+0.5\,\Delta\mathrm{Alk}_{\mathrm{riv}}$ into Layer 0 $\mathrm{DIC}$) is balanced to zero global integral by lysocline-weighted seafloor $\mathrm{CaCO}_3$ burial $\Delta\mathrm{Alk}_{\mathrm{bur}}$ using Mucci (1983) / Millero (1995) pressure-corrected benthic calcite saturation $\Omega_{\mathrm{calc,bot}} = [\mathrm{Ca}^{2+}][\mathrm{CO}_3^{2-}]_{\mathrm{bot}}/K_{\mathrm{sp,calc}}(T, S, p_{\mathrm{bar}})$ ($p_{\mathrm{bar}} = 0.1 z_{\mathrm{bot}}$, $[\mathrm{Ca}^{2+}] = 0.01028\,S/35$):

$$
\begin{aligned}
f_{\mathrm{pres},i} &= \operatorname{clamp}\!\left(\frac{\Omega_{\mathrm{calc,bot},i} - 0.8}{0.6},\ 0.05,\ 1.0\right), \qquad w_{\mathrm{bur},i} = \big(\mathrm{epc100}_i\,f_{\mathrm{pres},i} + 10^{-12}\big)A_i\,\mathrm{wet}_{c,0,i}, \\
\Delta\mathrm{Alk}_{\mathrm{net}} &= \Delta\mathrm{Alk}_{\mathrm{riv}} - \Delta\mathrm{Alk}_{\mathrm{bur}}, \qquad \Delta\mathrm{DIC}_{\mathrm{bur}} = 0.5\,\Delta\mathrm{Alk}_{\mathrm{net}}
\end{aligned} \tag{9.13b}
$$

Surface carbonate equilibrium follows OMIP / mocsy 2.0 (Orr & Epitalon, 2015; Orr et al., 2017) using Lueker et al. (2000) $K_1, K_2$, Dickson (1990) $K_B$, Uppström (1974) $B_T$, and Millero (1995) $K_W$. **Twelve** bracketed, damped Newton–Raphson iterations solve $A_T(x) = A_{\mathrm{obs}}$ for the scaled proton concentration $x = [\mathrm{H}^+]\times 10^8$ to avoid `float32` underflow, paired with zero-global-integral OMIP virtual freshwater dilution ($\mathrm{DIC}_0 \mathrel{+}= 2070\,\Delta m'_{\mathrm{fw}}/(\rho_0 h^*_0)$, $\mathrm{Alk}_0 \mathrel{+}= 2363\,\Delta m'_{\mathrm{fw}}/(\rho_0 h^*_0)$), Weiss & Price (1980) $\mathrm{CO}_2$ solubility scaled by surface pressure $P_{\mathrm{sfc}}/10^5\ \mathrm{Pa}$, and Wanninkhof (2014) gas exchange $k_w$ enforcing a **3% polar winter open-lead ventilation floor**:

$$
\begin{aligned}
A_T(x) &= C_T\frac{K_{1s} x + 2 K_{1s} K_{2s}}{x^2 + K_{1s} x + K_{1s} K_{2s}} + B_T\frac{K_{Bs}}{x + K_{Bs}} + \left(\frac{K_{Ws}}{x} - x\right)\times 10^{-8}, \qquad \mathrm{pH}_T = 8 - \log_{10} x, \\
f_{\mathrm{open,gas}} &= \operatorname{clamp}\big(1.0 - 0.97\,f_{\mathrm{ice}},\ 0.03,\ 1.0\big), \qquad k_w = f_{\mathrm{open,gas}}\cdot 6.97\times 10^{-7}\,U_{10}^2\sqrt{\frac{660}{\mathrm{Sc}_{\mathrm{CO_2}}}}, \\
[\mathrm{CO}_2]_{\mathrm{sat}} &= \phi_{\mathrm{CO_2}}^0\,X_{\mathrm{CO_2}}\,\frac{P_{\mathrm{sfc}}}{10^5}, \qquad f_{g\mathrm{CO_2}} = k_w\big([\mathrm{CO}_2]_{\mathrm{sat}} - [\mathrm{CO}_2^*]\big)
\end{aligned} \tag{9.14}
$$

Dissolved oxygen $\mathrm{O}_2$ (`enable_ocean_o2_omz = true`) uses Garcia & Gordon (1992) saturation $\mathrm{O}_{2,\mathrm{sat}}$, Anderson & Sarmiento (1994) stoichiometry $R_{\mathrm{O_2:C}} = 138/106$, and Wanninkhof (2014) air–sea gas exchange with the same **3% open-lead floor** $f_{\mathrm{open,gas}}$. As $\mathrm{O}_2$ declines into oxygen minimum zones ($\mathrm{O}_2 < 20\ \mathrm{mmol\ m^{-3}}$), aerobic respiration transitions via the **linear Monod** fraction $f_{\mathrm{ox}} = \mathrm{O}_2/(\mathrm{O}_2 + 5.0)$ and OMZ gate $g_{\mathrm{OMZ}} = \operatorname{clamp}((20.0 - \mathrm{O}_2)/20.0, 0, 1)$ to water-column denitrification ($R_{\mathrm{denit}} = 0.8\ \mathrm{mol\ N\ (mol\ O_2)^{-1}}$), augmented on the seafloor ($\mathbb{I}_{\mathrm{bot}}$) by depth-attenuated **Middelburg et al. (1996) shallow-shelf organic-flux and eutrophic ($\mathrm{NO}_3 > 32\ \mathrm{mmol\ m^{-3}}$) benthic sediment denitrification** ($f_{\mathrm{shelf}}(z_{\mathrm{bot}}) = \exp(-z_{\mathrm{bot}}/350\ \mathrm{m})$), restoring $+1\ \mathrm{eq\ Alk}$ per $\mathrm{mol\ NO_3}$ denitrified and coupling to marine $\mathrm{N}_2\mathrm{O}$ emissions (Section 10.6):

$$
\begin{aligned}
\frac{\partial\mathrm{O}_2}{\partial t} &= \mathcal{T}(\mathrm{O}_2) + R_{\mathrm{O_2:C}}\big(\mathrm{NPP} - f_{\mathrm{ox}} R_{\mathrm{remin}}\big) + \frac{k_w^{\mathrm{O_2}} f_{\mathrm{open,gas}}}{h^*_0}\big(\mathrm{O}_{2,\mathrm{sat}} - \mathrm{O}_2\big)\delta_{k,0}, \\
f_{\mathrm{ox}} &= \frac{\mathrm{O}_2}{\mathrm{O}_2 + 5.0}, \qquad g_{\mathrm{OMZ}} = \operatorname{clamp}\!\left(\frac{20.0 - \mathrm{O}_2}{20.0},\ 0,\ 1\right), \qquad R_{\mathrm{denit,OMZ}} = 0.8\,R_{\mathrm{O_2,dem}}(1 - f_{\mathrm{ox}})\,g_{\mathrm{OMZ}}, \\
R_{\mathrm{denit,sed}} &= \mathbb{I}_{\mathrm{bot}}\cdot 0.32\times 0.8\,R_{\mathrm{O_2,dem}}\big(0.25 + 0.75\,f_{\mathrm{shelf}}(z_{\mathrm{bot}})\big)\frac{\mathrm{NO}_3}{\mathrm{NO}_3 + 12.0}, \\
k_{\mathrm{eutro}} &= \mathbb{I}_{\mathrm{bot}}\cdot 3.5\times 10^{-7}\,f_{\mathrm{shelf}}(z_{\mathrm{bot}})\operatorname{clamp}\!\left(\frac{\mathrm{NO}_3 - 32.0}{32.0},\ 0,\ 4.0\right), \\
\Delta\mathrm{NO}_{3,\mathrm{denit}} &= \mathrm{NO}_3\left[1 - \exp\!\left(-\left(\frac{R_{\mathrm{denit,OMZ}} + R_{\mathrm{denit,sed}}}{\max(\mathrm{NO}_3, 10^{-4})} + k_{\mathrm{eutro}}\right)\Delta t\right)\right]
\end{aligned} \tag{9.15}
$$

To balance fixed-nitrogen losses on centennial-to-millennial timescales, warm ($T_c > 18\ ^\circ\mathrm{C}$), nitrate-depleted, iron-modulated surface marine diazotrophic $\mathrm{N}_2$ fixation (Monteiro et al., 2011; Landolfi et al., 2017) adds $\Delta\mathrm{NO}_{3,\mathrm{fix}}$ to Layer 0 with $-1:1$ nitrification alkalinity change, while external nitrogen and carbon inputs distinguish unbuffered atmospheric $\mathrm{HNO}_3$ deposition ($-\Delta\mathrm{NO}_{3,\mathrm{atm}}$ alkalinity change) from estuarine-filtered ($0.28\times$; Seitzinger et al., 2006) charge-balanced riverine DIN ($0$ alkalinity change) and fluvial carbon $F_{C,\mathrm{riv}}$:

$$
\begin{aligned}
\Delta\mathrm{NO}_{3,\mathrm{fix}} &= r_{\mathrm{fix},\max}\,\frac{\Delta t}{86400}\left[\operatorname{clamp}\!\left(\frac{T_{c,0} - 18}{10},\ 0,\ 1\right)\right]^2 \frac{K_{N,\mathrm{inh}}}{K_{N,\mathrm{inh}} + \mathrm{NO}_{3,0}}\,\frac{\mathrm{Fe}_{\mathrm{sfc}}}{\mathrm{Fe}_{\mathrm{sfc}} + 0.08}\,(1 - f_{\mathrm{ice}}), \\
\Delta\mathrm{NO}_{3,\mathrm{atm}} &= \frac{(F_{\mathrm{N,light}} + F_{\mathrm{N,fire}})\Delta t}{0.014007\,h^*_0}\times 10^3, \qquad \Delta\mathrm{NO}_{3,\mathrm{riv}} = \frac{0.28\,F_{\mathrm{N,riv}}\Delta t}{0.014007\,h^*_0}\times 10^3, \\
\Delta\mathrm{DIC}_{\mathrm{riv}} &= \frac{F_{C,\mathrm{riv}}\Delta t}{0.012011\,h^*_0}\times 10^3, \qquad \Delta\mathrm{Alk}_{0,\mathrm{ext}} = -\Delta\mathrm{NO}_{3,\mathrm{fix}} - \Delta\mathrm{NO}_{3,\mathrm{atm}}
\end{aligned} \tag{9.15b}
$$

with $r_{\mathrm{fix},\max} = 0.038\ \mathrm{mmol\ N\ m^{-3}\ d^{-1}}$ and $K_{N,\mathrm{inh}} = 1.5\ \mathrm{mmol\ N\ m^{-3}}$. Optional extended marine and cryosphere–ocean couplings—the marine microbial loop with non-Redfield DOM and two-step nitrification, hybrid `BOATSv2 × FEISTY` fish size spectra with metabolic $\mathrm{O}_2$ index and EEZ fisheries, and `PICO` sub-ice-shelf cavities with 10-class icebergs—are documented in [`docs/formulation_hesm.md`](formulation_hesm.md) Sections H.10, H.13, and H.15, respectively.

---

---

## 10. Atmospheric Chemistry (`o3_mode`), Natural/Volcanic/Anthropogenic Aerosols, Carbon & Trace-Gas Cycles (`co2_mode`) & Water Isotopes

### 10.1 Overview of Material Cycles, Trace Gases & Isotope Coupling

Atmospheric ozone, mineral dust, natural and anthropogenic aerosols, stratospheric volcanic sulfate, closed-loop carbon, methane, and nitrous-oxide cycles, and 3D stable water isotopes ($\mathrm{H}_2^{18}\mathrm{O}$, $\mathrm{HDO}$) couple bidirectionally with Spherical Centroidal Voronoi Tessellation (SCVT) flux-corrected transport (FCT), radiative transfer, cloud microphysics, and terrestrial/marine biogeochemistry (Fig. 10.1).

![Figure 10.1: Closed-Loop Material Cycles, Water Isotopes, Dynamic Ice Sheet & Planetary Presets](assets/fig_07_biogeochem_planetary.svg)

### 10.2 Atmospheric Ozone (`o3_mode`), 3D Photochemistry & Stratospheric Water Vapor (`src/aoba/ozone_forcing.py`, `src/aoba/ozone_chemistry.py`)

The `[forcing] o3_mode` selector chooses among four ozone representations spanning prescribed 1D profiles to fully interactive 3D photochemistry (Table 10.1).

| `o3_mode` | Dimensionality | Physics / Data Source | Advantages | Limitations & Considerations |
| :--- | :--- | :--- | :--- | :--- |
| `"rcemip"` | 1D ($p$) | Wing et al. (2018) gamma analytic profile | Zero computational overhead; exact compliance with RCEMIP intercomparison specifications. | Omits latitudinal gradients, seasonality, and polar-vortex ozone variability. |
| `"latitude_seasonal"` *(default)* | 2D ($\phi, p, t$) | Map-free latitude–season Brewer–Dobson analytic profile | Requires no external files, incurs near-zero cost, reproduces mid-/high-latitude springtime ozone maxima, and generalizes to paleoclimate or idealized experiments. | Lacks interactive feedbacks with dynamical transport, volcanic aerosols, PSCs, and $\mathrm{CH}_4/\mathrm{LNO}_x$ precursors. |
| `"climatology"` | 2D zonal monthly mean | External CMIP6 / CMIP7 input4MIPs NetCDF | Matches standard historical and CMIP forcing protocols. | Requires external datasets and remains fixed under non-modern orbits or climate reorganizations. |
| `"prognostic"` | 3D ($\mathbf{x}, z, t$) | 3D FCT + Chapman UV + $\mathrm{NO}_x/\mathrm{HO}_x$ + PSC + tropospheric precursors + dry deposition + volcanic/solar response | Self-consistently predicts Brewer–Dobson transport, polar ozone depletion, volcanic/solar responses, and planetary atmospheres. | Adds 3D tracer transport and photochemical compute overhead; stratospheric temperature biases affect PSC activation. |

In `o3_mode = "rcemip"`, the ozone volume mixing ratio $\chi_{\mathrm{O_3}}^{\mathrm{rcemip}}(p)$ follows the horizontally uniform Wing et al. (2018) gamma distribution in pressure $p_{\mathrm{hPa}} = 0.01\,p\ [\mathrm{hPa}]$. In `o3_mode = "latitude_seasonal"`, poleward Brewer–Dobson descent shifts the peak-pressure altitude $g_3(\phi)$ downward toward high latitudes, while the seasonal modulation $f_{\mathrm{seas}}(\phi, \mathrm{DOY})$ and poleward amplitude scaling $g_1(\phi, \mathrm{DOY})$ reproduce observed extratropical springtime column maxima ($\sim 260\ \mathrm{DU}$ tropics to $360\text{–}400\ \mathrm{DU}$ at high latitudes; Fortuin & Kelder, 1998):

$$
\begin{aligned}
\chi_{\mathrm{O_3}}^{\mathrm{rcemip}}(p) &= 10^{-6}\,g_1\,p_{\mathrm{hPa}}^{g_2}\exp\!\left(-\frac{p_{\mathrm{hPa}}}{g_3}\right), \qquad (g_1, g_2, g_3) = (3.6478,\ 0.83209,\ 11.3515), \\
g_3(\phi) &= 9.5 + 6.5\sin^2\phi, \qquad f_{\mathrm{seas}}(\phi, \mathrm{DOY}) = 1 + 0.16\sin\phi\cos\!\left(\frac{2\pi(\mathrm{DOY} - 85)}{365.2425}\right), \\
g_1(\phi, \mathrm{DOY}) &= g_1\big(0.86 + 0.34\sin^2\phi\big)f_{\mathrm{seas}}(\phi,\mathrm{DOY})\left(\frac{g_3}{g_3(\phi)}\right)^{g_2 + 1}, \\
\chi_{\mathrm{O_3}}(\phi, p, \mathrm{DOY}) &= 10^{-6}\,g_1(\phi,\mathrm{DOY})\,p_{\mathrm{hPa}}^{g_2}\exp\!\left(-\frac{p_{\mathrm{hPa}}}{g_3(\phi)}\right)
\end{aligned} \tag{10.1}
$$

In `o3_mode = "climatology"`, monthly zonal-mean fields $\chi_{\mathrm{O_3}}^{\mathrm{clim}}(m, \phi, \ln p_{\mathrm{hPa}})$ are evaluated at continuous cyclic month index $m_{\mathrm{float}}$ via bilinear interpolation in $(\phi, \ln p_{\mathrm{hPa}})$ and power-law extrapolation above the top climatology pressure level $p_{\mathrm{top}}$ (falling back to `"latitude_seasonal"` if external files are unavailable):

$$
m_{\mathrm{float}} = \left(\frac{\mathrm{DOY} - 15.2}{365.2425}\right)\cdot 12 \pmod{12}, \qquad \chi_{\mathrm{O_3}}(p) = \chi_{\mathrm{O_3}}(p_{\mathrm{top}})\left(\frac{p_{\mathrm{hPa}}}{p_{\mathrm{top}}}\right)^{g_2} \quad (p_{\mathrm{hPa}} < p_{\mathrm{top}}) \tag{10.1a}
$$

In `o3_mode = "prognostic"` (executed via the fused GPU kernel `ozone_chem_col`), 3D ozone $\chi_{\mathrm{O_3}}$ is advected conservatively by SCVT Zalesak FCT and updated chemically through the odd-oxygen Riccati equation. Using the cancellation-free positive equilibrium root $\chi_{\mathrm{eq}}$ and exact exponential relaxation guarantees positivity and unconditional stability across arbitrary timesteps without Forward Euler truncation error:

$$
\begin{aligned}
\frac{d\chi_{\mathrm{O_3}}}{dt} &= P - L_1\chi_{\mathrm{O_3}} - L_2\chi_{\mathrm{O_3}}^2, \qquad \chi_{\mathrm{eq}} = \frac{2P}{L_1 + \sqrt{L_1^2 + 4 P L_2}}, \\
\chi_{\mathrm{O_3}}^{n+1} &= \chi_{\mathrm{O_3}}^n + (\chi_{\mathrm{eq}} - \chi_{\mathrm{O_3}}^n)\Big[-\operatorname{expm1}\!\Big(-\big(L_1 + L_2(\chi_{\mathrm{O_3}}^n + \chi_{\mathrm{eq}})\big)\Delta t\Big)\Big]
\end{aligned} \tag{10.2}
$$

where total production $P = P_{\mathrm{Chap}} + P_{\mathrm{trop}}$ and total first-order loss $L_1 = L_{1,\mathrm{NOx}} + L_{1,\mathrm{HOx}} + L_{1,\mathrm{PSC}} + L_{1,\mathrm{trop}} + \delta_{k,0} k_{\mathrm{dep},0}$ combine stratospheric, tropospheric, and surface processes, while quadratic odd-oxygen loss is $L_2 = L_{2,\mathrm{Chap}}$. Overhead vertical column densities $N_{\mathrm{O_2}}^{\uparrow}$ and $N_{\mathrm{O_3},k}^{\uparrow}$ ($\mathrm{molec\ cm^{-2}}$) are integrated top-down and scaled by the spherical-shell air-mass factor $\mathrm{AMF}$ ($\mu_0$ is solar zenith cosine, $m_{\mathrm{air}} = 28.9647\times 10^{-3}/N_A\ \mathrm{kg\ molec^{-1}}$) to obtain six-band photolysis rates (Herzberg, Schumann–Runge, Hartley, Chappuis, and UV-B) and JPL Evaluation 19 Chapman kinetics (Burkholder et al., 2019; Brasseur & Solomon, 2005):

$$
\begin{aligned}
N_{\mathrm{O_2}}^{\uparrow} &= X_{\mathrm{O_2}}\frac{p}{m_{\mathrm{air}} g}\cdot 10^{-4}, \qquad N_{\mathrm{O_3},k}^{\uparrow} = N_{\mathrm{O_3,top}} + \sum_{m>k}\Delta N_{\mathrm{O_3},m} + \frac{1}{2}\Delta N_{\mathrm{O_3},k}, \\
\mathrm{AMF} &= \frac{35}{\sqrt{1224\mu_0^2 + 1}}, \qquad S_X = \mathrm{AMF}\cdot N_X^{\uparrow} \quad (X \in \{\mathrm{O_2, O_3}\}), \\
J_{\mathrm{O_2}} &= s_{\mathrm{UV}}\,\mathbf{1}_{\mu_0 > 10^{-4}}\Big[8.2\times 10^{-10} e^{-(6.2\times 10^{-24} S_{\mathrm{O_2}} + 9.0\times 10^{-19} S_{\mathrm{O_3}})} + 4.2\times 10^{-10} e^{-(2.5\times 10^{-22} S_{\mathrm{O_2}} + 4.5\times 10^{-19} S_{\mathrm{O_3}})}\Big], \\
J_{\mathrm{O_3}} &= \mathbf{1}_{\mu_0 > 10^{-4}}\Big[8.5\times 10^{-3} e^{-2.6\times 10^{-18} S_{\mathrm{O_3}}} + 4.5\times 10^{-4} e^{-1.0\times 10^{-20} S_{\mathrm{O_3}}}\Big], \\
J_{\mathrm{O(^1D)}} &= \mathbf{1}_{\mu_0 > 10^{-4}}\Big[3.0\times 10^{-4} e^{-1.8\times 10^{-18} S_{\mathrm{O_3}}} + 4.5\times 10^{-5} e^{-2.8\times 10^{-19} S_{\mathrm{O_3}}}\sqrt{\mu_0 + 10^{-6}}\Big], \\
k_2(T) &= 6.0\times 10^{-34}\left(\frac{300}{T}\right)^{2.4}, \qquad k_3(T) = 8.0\times 10^{-12} e^{-2060/T}, \\
\frac{[\mathrm{O}]}{[\mathrm{O}_3]} &= \frac{J_{\mathrm{O_3}}}{k_2 X_{\mathrm{O_2}} M^2}, \qquad P_{\mathrm{Chap}} = 2 J_{\mathrm{O_2}} X_{\mathrm{O_2}}, \qquad L_{2,\mathrm{Chap}} = 2 k_3 \frac{[\mathrm{O}]}{[\mathrm{O}_3]} M
\end{aligned} \tag{10.2e}
$$

where $s_{\mathrm{UV}}$ is the solar UV photolysis scale factor, $M = 10^{-6} p/(k_B T)\ [\mathrm{molec\ cm^{-3}}]$ is air number density, and $X_{\mathrm{O_2}}$ is the dry-air $\mathrm{O}_2$ volume mixing ratio. Because $k_3(T)$ increases strongly with temperature, $\mathrm{CO}_2$-induced stratospheric cooling shifts odd-oxygen partitioning toward ozone recovery.

Stratospheric catalytic loss couples to global nitrous oxide $[\mathrm{N}_2\mathrm{O}]\ [\mathrm{ppmv}]$, prognostic water vapor $\chi_{\mathrm{H_2O}} = q_v(28.9647/18.015)$, and equivalent effective stratospheric chlorine $\mathrm{eCl}\ [\mathrm{ppbv}]$ (`o3_ecl_ppbv`, default `0.55`, or dynamic EESC when `ghg_mode` is active) across the stratosphere ($f_{\mathrm{strat}} = \sigma((130 - p_{\mathrm{hPa}})/25)$, $f_{\mathrm{trop}} = 1 - f_{\mathrm{strat}}$, where $\sigma(x) = (1 + e^{-x})^{-1}$). Polar stratospheric cloud (PSC) heterogeneous halogen activation initiates whenever sunlit polar air ($|\phi_{\mathrm{deg}}| > 48^\circ$, $8 \le p_{\mathrm{hPa}} \le 90$) cools below $T_{\mathrm{PSC}} = 195.0\ \mathrm{K}$ (Cariolle & Teyssèdre, 2007):

$$
\begin{aligned}
\chi_{\mathrm{NO_y}} &= 10.2\times 10^{-9}\frac{[\mathrm{N_2O}]}{0.273}\exp\!\left[-\left(\frac{\ln(\max(p_{\mathrm{hPa}},0.3)/6.0)}{1.65}\right)^2\right] f_{\mathrm{strat}}, \\
f_{\mathrm{NO_2}} &= 0.55\operatorname{clamp}\!\left(\frac{k_{\mathrm{NO+O_3}}\chi_{\mathrm{O_3}} M}{k_{\mathrm{NO+O_3}}\chi_{\mathrm{O_3}} M + J_{\mathrm{NO_2}} + 10^{-12}},\ 0.08,\ 0.65\right), \qquad L_{1,\mathrm{NOx}} = 2 k_{\mathrm{NO_2+O}}(f_{\mathrm{NO_2}}\chi_{\mathrm{NO_y}} M)\frac{[\mathrm{O}]}{[\mathrm{O}_3]}, \\
\chi_{\mathrm{HO_2}} &= 2.5\times 10^{-10}\sqrt{\frac{\max(\chi_{\mathrm{H_2O}}, 4.5\times 10^{-6})}{5\times 10^{-6}}\frac{J_{\mathrm{O(^1D),HT}}}{10^{-4}}}\,f_{\mathrm{strat}}, \qquad L_{1,\mathrm{HOx}} = \left(2 k_{\mathrm{HO_2+O}}\frac{[\mathrm{O}]}{[\mathrm{O}_3]} + 2 k_{\mathrm{HO_2+O_3}}\right)\chi_{\mathrm{HO_2}} M, \\
L_{1,\mathrm{PSC}} &= \frac{1}{12\,T_{\mathrm{day}}}\left(\frac{\mathrm{eCl}}{3.5}\right)^2 \mathbf{1}_{\mu_0 > 10^{-4}}\,\sigma\!\left(\frac{90 - p_{\mathrm{hPa}}}{10}\right)\sigma\!\left(\frac{p_{\mathrm{hPa}} - 8}{3}\right)\sigma\!\left(\frac{T_{\mathrm{PSC}} - T}{2}\right)\sigma\!\left(\frac{|\phi_{\mathrm{deg}}| - 48}{4}\right)
\end{aligned} \tag{10.2f}
$$

with rate coefficients $k_{\mathrm{NO+O_3}} = 3.0\times 10^{-12}e^{-1500/T}$, $J_{\mathrm{NO_2}} = \mathbf{1}_{\mu_0 > 10^{-4}}\,8.5\times 10^{-3}e^{-0.06\,\mathrm{AMF}}$, $k_{\mathrm{NO_2+O}} = 5.1\times 10^{-12}e^{210/T}$, $k_{\mathrm{HO_2+O}} = 3.0\times 10^{-11}e^{200/T}$, and $k_{\mathrm{HO_2+O_3}} = 1.1\times 10^{-14}e^{-490/T}\ [\mathrm{cm^3\ s^{-1}}]$.

In the troposphere, ozone production combines clean methane background oxidation ($P_{\mathrm{bg}} = 1.85\times 10^{-14}\ \mathrm{mol\ mol^{-1}\ s^{-1}}$), convective lightning $\mathrm{NO}_x$ injection ($F_{\mathrm{LNOx}}\ [\mathrm{kg\ N\ m^{-2}\ s^{-1}}]$, yield $10.0\ \mathrm{mol\ O_3\ (mol\ N)^{-1}}$ across mid-tropospheric anvil profile $w_{\mathrm{LNOx}} = \exp[-((p_{\mathrm{hPa}}-350)/180)^2] f_{\mathrm{trop}}$), and wildfire plus biogenic VOC precursor plumes ($F_{\mathrm{fire,C}} + 0.5\,F_{\mathrm{SOA}}\ [\mathrm{kg\ C\ m^{-2}\ s^{-1}}]$, yield $0.04\ \mathrm{mol\ O_3\ (mol\ C)^{-1}}$ across lower-tropospheric profile $w_{\mathrm{fire}} = \sigma((p_{\mathrm{hPa}}-650)/80) f_{\mathrm{trop}}$). Tropospheric destruction combines wet $\mathrm{O}(^1\mathrm{D})+\mathrm{H}_2\mathrm{O}$ reaction and Arrhenius-scaled $\mathrm{HO}_2 + \mathrm{O}_3$ loss ($k_{\mathrm{HO_2,trop}} = 2.2\times 10^{-7}\ \mathrm{s^{-1}}$), coupled at $k=0$ to Wesely (1989) surface dry deposition ($v_{d,\mathrm{ocean}} = 0.0005\ \mathrm{m\ s^{-1}}$ over ocean/sea ice) and pair-conservative implicit turbulent mixing across the lowest six layers ($h_{\mathrm{PBL}} = 1500\ \mathrm{m}$):

$$
\begin{aligned}
P_{\mathrm{trop}} &= f_{\mathrm{trop}}\,P_{\mathrm{bg}}\sqrt{\frac{[\mathrm{CH}_4]}{0.808}}\,\mu_0 + 10.0\,\frac{(F_{\mathrm{LNOx}}/0.014007)\,\hat{w}_{\mathrm{LNOx}}}{\Delta m / 0.0289647}(0.25 + 0.75\,\mathbf{1}_{\mu_0 > 10^{-4}}) \\
&\quad + 0.04\,\frac{((F_{\mathrm{fire,C}} + 0.5\,F_{\mathrm{SOA}})/0.012011)\,\hat{w}_{\mathrm{fire}}}{\Delta m / 0.0289647}\mathbf{1}_{\mu_0 > 10^{-4}}, \\
L_{1,\mathrm{trop}} &= f_{\mathrm{trop}}\left[J_{\mathrm{O(^1D)}}\frac{7\chi_{\mathrm{H_2O}}}{1 + 7\chi_{\mathrm{H_2O}}} + k_{\mathrm{HO_2,trop}}\exp\!\left(-600\left(\frac{1}{T} - \frac{1}{298.15}\right)\right)(0.3 + 0.7\mu_0)\right], \\
f_{\mathrm{veg}} &= 1 - e^{-0.5\,\mathrm{LAI}}, \qquad v_{d,\mathrm{land}} = f_{\mathrm{snow}}\cdot 0.0008 + (1-f_{\mathrm{snow}})\big[(1-f_{\mathrm{veg}})\cdot 0.0008 + f_{\mathrm{veg}}(0.0018 + 0.0042\,\mu_0)\big], \\
k_{\mathrm{dep},0} &= \frac{v_{d,\mathrm{sfc}}}{\max(\Delta z_0, 10)}, \qquad K_z(z) = \begin{cases} 12\left(\dfrac{z}{1500}\right)\left(1 - \dfrac{z}{1500}\right)^2 + 2.0, & z < 1500\ \mathrm{m}, \\ 0.5, & z \ge 1500\ \mathrm{m} \end{cases}
\end{aligned} \tag{10.2g}
$$

where $\hat{w}_k = w_k\Delta m_k / \sum_m w_m\Delta m_m$ normalizes vertical injection weights by layer dry-air mass $\Delta m_k = \rho_{d,k}\Delta z_k$.

Following the primary chemistry and PBL mixing step, three additional ozone tendency operators execute via exact exponential relaxation (`ozone_pert_col`): heterogeneous halogen activation on cold volcanic sulfate aerosol surface-area density $\mathrm{SAD}\ [\mathrm{\mu m^2\ cm^{-3}}]$ (Solomon et al., 1996), daytime catalytic and nighttime $\mathrm{NO}+\mathrm{O}_3$ titration destruction from excess prognostic $\chi_{\mathrm{NOx}}^{\mathrm{ex}} = \max(\chi_{\mathrm{NOx}} - \chi_{\mathrm{NOx,bg}}, 0)$, and mesospheric secondary ozone maximum relaxation ($72\text{–}90\ \mathrm{km}$, $\tau_{\mathrm{meso}} = 1200\ \mathrm{s}$ day / $2400\ \mathrm{s}$ night):

$$
\begin{aligned}
k_{\mathrm{volc}} &= \frac{1}{60\,T_{\mathrm{day}}}\left(\frac{\mathrm{eCl}}{3.5}\right)^2\operatorname{clamp}\!\left(\frac{\mathrm{SAD}}{20},\ 0,\ 6\right)\mathbf{1}_{\mu_0 > 10^{-4}}\,\sigma\!\left(\frac{180-p_{\mathrm{hPa}}}{20}\right)\sigma\!\left(\frac{p_{\mathrm{hPa}}-8}{3}\right)\sigma\!\left(\frac{215-T}{6}\right), \\
L_{\mathrm{NOx,cat}} &= f_{\mathrm{strat}}\left[2 k_{\mathrm{NO_2+O}}(0.45\,\chi_{\mathrm{NOx}}^{\mathrm{ex}} M)\left(\frac{[\mathrm{O}]}{[\mathrm{O}_3]}\right)_{\mathrm{eff}} + 3.0\times 10^{-12} e^{-1500/T}(1-\mathbf{1}_{\mu_0 > 10^{-4}})\sigma\!\left(\frac{0.6 - p_{\mathrm{hPa}}}{0.2}\right)\chi_{\mathrm{NOx}}^{\mathrm{ex}} M\right], \\
\chi_{\mathrm{O_3,meso}}^{\mathrm{tgt}} &= \frac{X_{\mathrm{O_2}}}{0.20946}\left[0.25\times 10^{-6}\,\mathbf{1}_{\mu_0 > 10^{-4}} + \frac{3.5\times 10^{-6}(1-\mathbf{1}_{\mu_0 > 10^{-4}})}{1 + \operatorname{clamp}(\chi_{\mathrm{NOx}}\cdot 10^9/25,\ 0,\ 4)}\right], \quad w_{\mathrm{sec}} = \sigma\!\left(\frac{z_{\mathrm{km}}-72}{3}\right)\sigma\!\left(\frac{90-z_{\mathrm{km}}}{3}\right)
\end{aligned} \tag{10.2h}
$$

where $\chi_{\mathrm{O_3}}$ relaxes toward $\chi_{\mathrm{O_3,meso}}^{\mathrm{tgt}}$ with factor $-\operatorname{expm1}(-w_{\mathrm{sec}}\Delta t / \tau_{\mathrm{meso}})$.

When `enable_strat_ch4_h2o = true`, sunlit stratospheric methane oxidation ($\mathrm{CH}_4 + 2\,\mathrm{O}_2 \to \mathrm{CO}_2 + 2\,\mathrm{H}_2\mathrm{O}$ restricted above the tropical cold-point to $p < 65\ \mathrm{hPa}$, weighted by daytime zenith gate $f_{\mathrm{sun}}(\mu_0) = \operatorname{clamp}(2\mu_0, 0, 1)$, and applied solely as a production-only hydration source $\max(q_{v,\mathrm{eq}}^{\mathrm{strat}} - q_v, 0)$ with $\tau_{\mathrm{ox}} = 180\ \mathrm{d}$ and effective yield $1.6$ so the tropical tape-recorder amplitude is preserved) and upper-mesospheric Lyman-$\alpha$ $\mathrm{H}_2\mathrm{O}$ photolysis ($p < 20\ \mathrm{Pa}$, $\tau_{\mathrm{phot}} = 30\ \mathrm{d}$; Brasseur & Solomon, 2005; Remsberg et al., 2018) update $q_v$ and $q_n$ in both the host atmosphere and embedded CRMs via isothermal constant-$\rho_d$ moist potential temperature scaling ($M_v/M_d = 18.01528/28.9647$):

$$
\begin{aligned}
q_{v,\mathrm{eq}}^{\mathrm{strat}} &= \frac{M_v}{M_d}\!\left[3.5\times 10^{-6} + 1.6\,\chi_{\mathrm{CH_4}}\!\left(1 - \operatorname{clamp}\!\left(\frac{p}{7000\ \mathrm{Pa}},\ 0,\ 1\right)^{0.70}\right)\right], \qquad q_{v,\mathrm{eq}}^{\mathrm{meso}} = \frac{M_v}{M_d}\cdot 10^{-6}, \\
w_{\mathrm{strat}} &= \sigma\!\left(\frac{6000 - p}{1000}\right)f_{\mathrm{sun}}, \qquad w_{\mathrm{meso}} = \sigma\!\left(\frac{20 - p}{5}\right)f_{\mathrm{sun}}, \\
\Delta q_v^{\mathrm{strat}} &= \big[-\operatorname{expm1}(-w_{\mathrm{strat}}\Delta t / \tau_{\mathrm{ox}})\big]\max(q_{v,\mathrm{eq}}^{\mathrm{strat}} - q_v^n, 0), \\
\Delta q_v^{\mathrm{meso}} &= \big[-\operatorname{expm1}(-w_{\mathrm{meso}}\Delta t / \tau_{\mathrm{phot}})\big]\big(q_{v,\mathrm{eq}}^{\mathrm{meso}} - (q_v^n + \Delta q_v^{\mathrm{strat}})\big), \\
\theta_m^{n+1} &= \theta_m^n\,\exp\!\left(\frac{1}{\gamma_d}\ln\!\frac{1 + (R_v/R_d)\,q_v^{n+1}}{1 + (R_v/R_d)\,q_v^n}\right)
\end{aligned} \tag{10.2i}
$$

#### 10.2.1 High-Top Mesosphere, Non-LTE Radiation, Prognostic $\mathrm{NO}_x \leftrightarrow \mathrm{O}_3$ Coupling & Noctilucent Clouds (`src/aoba/mesosphere.py`)

When `z_top >= 68 km` (default `90 km` in high-top configurations, resolving 10 mesospheric layers above $50\ \mathrm{km}$ within $N_z = 64$), four mesospheric processes activate alongside non-orographic gravity-wave drag (Sec. 8.5) so the summer-to-winter mesospheric residual circulation, cold summer polar mesopause ($T < 150\ \mathrm{K}$), and bidirectional TLE–$\mathrm{NO}_x$–$\mathrm{O}_3$ coupling emerge without prescribed geographic maps.

Above $\sim 57\ \mathrm{km}$ ($p < 0.35\ \mathrm{hPa}$), local thermodynamic equilibrium (LTE) breaks down in the $\mathrm{CO}_2$ $15\ \mathrm{\mu m}$ band. Using a smooth log-pressure blend $w_{\mathrm{nLTE}}$ (below $10^{-4}$ below $40\ \mathrm{km}$), LTE radiative heating blends into Fomichev et al. (1998) non-LTE $\mathrm{CO}_2$ $15\ \mathrm{\mu m}$ cooling (collisional quenching by air and atomic oxygen $\mathrm{O}(^3\mathrm{P})$ against Einstein emission $A_{15} = 1.35\ \mathrm{s^{-1}}$) and Strobel (1978) / Mlynczak & Solomon (1993) UV + exothermic chemical recombination heating:

$$
\begin{aligned}
w_{\mathrm{nLTE}} &= \sigma\!\left(\frac{-0.32 - \log_{10} p_{\mathrm{hPa}}}{0.20}\right)\sigma\!\left(\frac{2.5 - p_{\mathrm{hPa}}}{0.35}\right), \qquad \Lambda_{\mathrm{nLTE}} = \frac{k_{\mathrm{CO_2\text{-}M}} M + k_{\mathrm{CO_2\text{-}O}} \chi_{\mathrm{O}} M}{k_{\mathrm{CO_2\text{-}M}} M + k_{\mathrm{CO_2\text{-}O}} \chi_{\mathrm{O}} M + A_{15}\phi_{\mathrm{esc}}}, \\
Q_{\mathrm{rad,eff}} &= (1 - w_{\mathrm{nLTE}})\,Q_{\mathrm{rad,LTE}} + w_{\mathrm{nLTE}}\,\operatorname{clamp}\!\big(Q_{\mathrm{CO_2,nLTE}} + Q_{\mathrm{UV,O_3}} + Q_{\mathrm{UV,O_2}},\ -6\times 10^{-4},\ +6\times 10^{-4}\big)
\end{aligned} \tag{10.2a}
$$

Here atomic oxygen VMR $\chi_{\mathrm{O}}$ grows rapidly above $70\ \mathrm{km}$, enhancing collisional excitation via $k_{\mathrm{CO_2\text{-}O}} = 3.0\times 10^{-12}\ \mathrm{cm^3\ s^{-1}}$ ($k_{\mathrm{CO_2\text{-}M}} = 2.5\times 10^{-15}\ \mathrm{cm^3\ s^{-1}}$). Non-LTE $\mathrm{CO}_2$ cooling ($Q_{\mathrm{CO_2,0}} = 4.2\times 10^{-3}\ \mathrm{K\ s^{-1}}$, vibrational temperature $T_{\mathrm{vib}} = 960\ \mathrm{K}$, upward stratopause exchange term $0.62\,e^{-960/230}$) is paired with daytime odd-oxygen photolysis depletion $\chi_{\mathrm{O_3,day}}$, Mlynczak & Solomon (1993) chemical heating efficiency $\varepsilon_{\mathrm{chem}}(p)$, $\mathrm{O}_3$ Hartley–Huggins UV heating ($Q_{\mathrm{UV,O_3,0}} = 1.3\times 10^{-4}\ \mathrm{K\ s^{-1}}$), and $\mathrm{O}_2$ Schumann–Runge UV plus exothermic $\mathrm{O}+\mathrm{O}+\mathrm{M}$ and $\mathrm{O}+\mathrm{O}_2+\mathrm{M}$ recombination heating ($Q_{\mathrm{UV,O_2,0}} = 8.5\times 10^{-5}\ \mathrm{K\ s^{-1}}$ across $68\text{–}90\ \mathrm{km}$):

$$
\begin{aligned}
\chi_{\mathrm{O}} &= \min\!\Big(1.5\times 10^{-5}\,\operatorname{clamp}\!\left(\frac{0.03}{p_{\mathrm{hPa}}},\ 10^{-3},\ 100\right)^{1.65},\ 0.04\Big), \qquad \phi_{\mathrm{esc}} = \operatorname{clamp}\!\left(0.12 + 0.85\,\sigma\!\left(\frac{-1.30 - \log_{10} p_{\mathrm{hPa}}}{0.45}\right),\ 0.10,\ 0.98\right), \\
f_{\mathrm{CO_2}} &= \left(\frac{[\mathrm{CO}_2]}{284.3}\right)^{0.35 + 0.55\,\sigma((-1.10 - \log_{10} p_{\mathrm{hPa}})/0.40)}, \\
Q_{\mathrm{CO_2,nLTE}} &= -Q_{\mathrm{CO_2,0}}\,f_{\mathrm{CO_2}}\,\phi_{\mathrm{esc}}\,\Lambda_{\mathrm{nLTE}}\left[e^{-960/T} - 0.62\,e^{-960/230}\,\sigma\!\left(\frac{-1.05 - \log_{10} p_{\mathrm{hPa}}}{0.45}\right)\right], \\
\chi_{\mathrm{O_3,day}} &= \frac{\chi_{\mathrm{O_3}}}{1 + 8.5\times 10^{-3}/(k_2 X_{\mathrm{O_2}} M^2)}, \qquad \varepsilon_{\mathrm{chem}} = 0.68 + 0.32\,\sigma\!\left(\frac{\log_{10} p_{\mathrm{hPa}} + 1.40}{0.45}\right), \\
Q_{\mathrm{UV,O_3}} &= \mathbf{1}_{\mu_0 > 10^{-4}}\,s_{\mathrm{UV}}\,\varepsilon_{\mathrm{chem}}\,Q_{\mathrm{UV,O_3,0}}\,\frac{\chi_{\mathrm{O_3,day}}}{2\times 10^{-6}}\,e^{-2.4\times 10^{-18} S_{\mathrm{O_3,day}}}, \\
Q_{\mathrm{UV,O_2}} &= \mathbf{1}_{\mu_0 > 10^{-4}}\,s_{\mathrm{UV}}\cdot 0.65\,Q_{\mathrm{UV,O_2,0}}\,e^{-2.0\times 10^{-21} S_{\mathrm{O_2}}}\,\sigma\!\left(\frac{-1.15 - \log_{10} p_{\mathrm{hPa}}}{0.45}\right)
\end{aligned} \tag{10.2j}
$$

with TOA shortwave and longwave flux increments $(\Delta F_{\mathrm{SW}}, \Delta F_{\mathrm{LW}})$ tracked consistently with column enthalpy changes.

Above $60\ \mathrm{km}$, Sutherland-law kinematic molecular viscosity $\nu_{\mathrm{mol}} = \mu(T)/\rho$ and Fourier-law thermal diffusivity $\kappa_{\mathrm{mol}} = \nu_{\mathrm{mol}}/\mathrm{Pr}$ ($\mathrm{Pr} = 0.71$; Banks & Kockarts, 1973) are integrated on sensible temperature $T$ (mapped conservatively via $\Delta\theta_m = \Delta T\,\theta_m/T$, ensuring zero spurious downward heat pumping in an isothermal stratified mesosphere), edge velocity `u_edge`, and A–C cell-tangent velocity `u_xyz` via unconditionally stable increment-form implicit tridiagonal diffusion:

$$
(\mathbf{I} + \mathbf{L}_{\mathrm{mol}})\,\Delta q = -\mathbf{L}_{\mathrm{mol}}\,q^n, \qquad \nu_{\mathrm{mol}} = \min\!\left(\frac{1.458\times 10^{-6}\,T^{3/2}}{\rho(T + 110.4)},\ 40\ \mathrm{m^2\ s^{-1}}\right)\sigma\!\left(\frac{z - 62\ \mathrm{km}}{4\ \mathrm{km}}\right) \tag{10.2b}
$$

Dissipated edge kinetic energy across all neighboring edges $e \in E(c)$ of each Voronoi cell $c$ is converted conservatively into sensible heating (preserving total kinetic plus thermal energy; `meso_mol_diff_xyz_col`):

$$
\Delta\mathrm{KE}_{\mathrm{cell},c} = \sum_{e \in E(c)} \frac{1}{4}\frac{A_e}{A_c}\Delta m_e\big(u_{e,\mathrm{old}}^2 - u_{e,\mathrm{new}}^2\big), \qquad \Delta T_{\mathrm{KE},c} = \frac{\Delta\mathrm{KE}_{\mathrm{cell},c}}{\Delta m_c c_{pd}} \tag{10.2k}
$$

When `enable_red_sprites = true` or `z_top >= 68 km`, a prognostic 3D reactive nitrogen tracer $\chi_{\mathrm{NOx}}$ (`q_nox`) is advected by the batched SCVT Zalesak FCT solver (`fct_advect_scvt_batch`) and integrated via exact exponential relaxation before coupling its stratospheric/mesospheric excess into catalytic ozone destruction (Eq. 10.2h):

$$
\chi_{\mathrm{NOx}}^{n+1} = \chi_{\mathrm{NOx}}^n + \left(\frac{P_{\mathrm{NOx}}}{L_{\mathrm{NOx}}} - \chi_{\mathrm{NOx}}^n\right)\big[-\operatorname{expm1}(-L_{\mathrm{NOx}}\Delta t)\big], \qquad \chi_{\mathrm{O_3}} \leftarrow \chi_{\mathrm{O_3}}\exp\!\big(-L_{\mathrm{NOx,cat}}(\chi_{\mathrm{NOx}}^{\mathrm{excess}})\,\Delta t\big) \tag{10.2c}
$$

Sources $P_{\mathrm{NOx}}$ and sinks $L_{\mathrm{NOx}}$ sum stratospheric $\mathrm{N}_2\mathrm{O}$-derived background relaxation ($\tau = 20\ \mathrm{d}$ below $52\ \mathrm{km}$), streamer plasma chemistry across all five transient luminous event (TLE) discharge classes (`red_sprites.py`: $5\times 10^{22}$ molecules per sprite event and $5\times 10^{23}$ molecules per gigantic jet distributed over stopping-to-initiation height $[z_{\mathrm{stop}}, z_{\mathrm{init}}]$), tropospheric lightning $\mathrm{LNO}_x$ ($200\text{–}700\ \mathrm{hPa}$), and dipole polar-cap energetic particle precipitation ($\dot{N}_{\mathrm{EPP},0} = 1.2\times 10^{12}\ \mathrm{molec\ m^{-2}\ s^{-1}}$ above $74\ \mathrm{km}$), balanced against sunlit mesospheric $\mathrm{NO}$ photolysis ($J_{\mathrm{NO,max}} = 4.5\times 10^{-6}\ \mathrm{s^{-1}}$, vanishing in polar night so polar-vortex subsidence transports $\mathrm{NO}_x$ downward) and tropospheric rainout:

$$
\begin{aligned}
k_{\mathrm{strat,rel}} &= \frac{1}{20\,T_{\mathrm{day}}} f_{\mathrm{strat}}\!\left(1 - \sigma\!\left(\frac{z_{\mathrm{km}} - 52}{5}\right)\right), \\
P_{\mathrm{NOx}} &= k_{\mathrm{strat,rel}}\chi_{\mathrm{NOx,bg}} + \frac{\dot{N}_{\mathrm{sprite}}}{N_A}\frac{\hat{w}_{\mathrm{sp}}}{\Delta n_{\mathrm{air}}} + \frac{F_{\mathrm{LNOx}}}{0.014007}\frac{\hat{w}_{\mathrm{LNOx}}}{\Delta n_{\mathrm{air}}} + \frac{1.2\times 10^{12}}{N_A}s_{\mathrm{UV}}(0.05 + 0.95\sin^4\phi)\frac{\hat{w}_{\mathrm{EPP}}}{\Delta n_{\mathrm{air}}}, \\
w_{\mathrm{sp}} &= \sigma\!\left(\frac{z_{\mathrm{km}}-z_{\mathrm{lo}}}{2.5}\right)\sigma\!\left(\frac{z_{\mathrm{hi}}-z_{\mathrm{km}}}{2.5}\right), \qquad w_{\mathrm{EPP}} = \sigma\!\left(\frac{z_{\mathrm{km}}-74}{3}\right), \\
L_{\mathrm{NOx}} &= k_{\mathrm{strat,rel}} + J_{\mathrm{NO,\max}}\mathbf{1}_{\mu_0 > 10^{-4}}\sqrt{\mu_0 + 10^{-6}}\,\sigma\!\left(\frac{z_{\mathrm{km}}-60}{5}\right) + f_{\mathrm{trop}}\!\left[\frac{1}{2.5\,T_{\mathrm{day}}} + 2.5\times 10^{-4}\operatorname{clamp}(10^3 P_{\mathrm{sfc}}, 0, 5)\right]
\end{aligned} \tag{10.2l}
$$

where $\Delta n_{\mathrm{air}} = \rho_d\Delta z / 0.0289647\ [\mathrm{mol\ air\ m^{-2}}]$ and $\hat{w}$ denotes column molar-mass normalization.

In the upper mesosphere ($72\text{–}92\ \mathrm{km}$), Noctilucent / Polar Mesospheric Clouds (NLC / PMC) and peak ice water content $\mathrm{IWC}_{\mathrm{NLC}}\ [\mathrm{mg\ m^{-3}}]$ are diagnosed from resolved mesospheric water vapor and temperature via the Murphy & Koop (2005, Eq. 7) hexagonal-ice saturation ratio $S_{\mathrm{ice}} = e_{\mathrm{H_2O}} / e_{\mathrm{sat,ice}}(T)$:

$$
\begin{aligned}
S_{\mathrm{ice}} &= \frac{\chi_{\mathrm{H_2O}}\,p}{\exp\!\left(9.550426 - \frac{5723.265}{T} + 3.53068\ln T - 0.00728332\,T\right)}, \\
f_{\mathrm{NLC}} &= \mathbf{1}_{S_{\mathrm{ice,max}} > 1}\,\sigma\!\left(\frac{S_{\mathrm{ice,max}} - 1.15}{0.25}\right), \qquad \mathrm{IWC}_{\mathrm{NLC}} = \max_{72 \le z_{\mathrm{km}} \le 92}\!\left[10^6 \rho_d \frac{M_v}{M_d}\chi_{\mathrm{H_2O}}\max(1 - S_{\mathrm{ice}}^{-1},\ 0)\right]
\end{aligned} \tag{10.2d}
$$

### 10.3 Map-Free Mineral Dust (`src/aoba/dust.py`)

Without any prescribed dust-erodibility map ($S \equiv 1$), DEAD / CLM5 Ch. 31 physical emission (Zender et al., 2003; Lawrence et al., 2020) is evaluated on each MAML land tile. The mobilizable bare fraction $f_m$ excludes snow cover $f_{\mathrm{snow}}$, standing vegetation and litter ($\mathrm{VAI} = \mathrm{LAI} + 0.35(1 - e^{-\mathrm{LAI}/0.35})$), dynamic wetlands and lakes $f_{\mathrm{water}}$, and frozen topsoil ice $w_{\mathrm{ice},0}$. The Iversen & White (1982) dry threshold friction velocity $u_{*,t,\mathrm{dry}}$ is scaled by the Fécan et al. (1999) soil-moisture inhibition factor $f_w$ and soil-texture factor $f_{u,\mathrm{tex}}$ (`pedotransfer_mineral_properties`, `src/aoba/soil_texture.py`) using gravimetric water content $w_g$ and clay-fraction threshold $w_t = 0.17\,f_{\mathrm{clay}} + 0.14\,f_{\mathrm{clay}}^2$ ($w_t = 0.0396\ \mathrm{kg\ kg^{-1}}$ at $f_{\mathrm{clay}} = 0.20$, porosity $\phi_{\mathrm{por}}$). Dry convective boundary-layer gustiness supplements friction velocity via Deardorff velocity scale $w_{*,\mathrm{CBL}} = (1200\,B_{\mathrm{sfc}}^+)^{1/3}$ ($u_{*,s} = \sqrt{u_*^2 + (0.14\,w_{*,\mathrm{CBL}})^2}$). Together with Owen (1964) saltation-enhanced friction velocity, White (1979) horizontal saltation flux $Q_s$, Marticorena & Bergametti (1995) sandblasting efficiency $\alpha = 0.04786\ \mathrm{m^{-1}}$, three-lognormal transported mass fraction $\sum M_{i,j} = 0.8712$, and global tuning coefficient $T_{\mathrm{emis}}$ (default `dust_emis_factor = 4.5e-6`), vertical dust emission is:

$$
\begin{aligned}
f_m &= \mathbf{1}_{\mathrm{land}}(1 - f_{\mathrm{snow}})\left(1 - \operatorname{clamp}\!\left(\frac{\mathrm{VAI}}{0.30},\ 0,\ 1\right)\right)(1 - f_{\mathrm{water}})\frac{w_{\mathrm{liq},0}}{w_{\mathrm{liq},0} + w_{\mathrm{ice},0}}, \\
w_g &= \frac{1000(w_{\mathrm{liq},0} + 0.917\,w_{\mathrm{ice},0})}{(1 - \phi_{\mathrm{por}})\cdot 2700}, \qquad f_w = \begin{cases} 1, & w_g \le w_t, \\ \sqrt{1 + 1.21\big[100(w_g - w_t)\big]^{0.68}}, & w_g > w_t, \end{cases} \\
u_{*,t,\mathrm{dry}} &= \frac{0.22655}{\sqrt{\rho}}, \qquad u_{*,t} = u_{*,t,\mathrm{dry}}\,f_w, \qquad u_{*,s} = u_* + 0.003\big(\max(u_{10} - u_{10,t},\ 0)\big)^2, \\
Q_s &= 2.61\frac{\rho u_{*,s}^3}{g}\left(1 - \frac{u_{*,t}}{u_{*,s}}\right)\left(1 + \frac{u_{*,t}}{u_{*,s}}\right)^2, \qquad F_{\mathrm{dust}} = T_{\mathrm{emis}}\,f_m\,\alpha\,Q_s\sum M_{i,j}
\end{aligned} \tag{10.3}
$$

In the atmospheric column, total mobilized dust $F_{\mathrm{dust}}$ is partitioned using the CLM5 three-lognormal source distribution (Table 31.1) into two independently advected SCVT FCT size modes: a long-range fine mode $q_{\mathrm{dust,fine}}$ ($0.1\text{–}2.5\ \mathrm{\mu m}$, emission share $f_{\mathrm{fine}} = 0.208$) and a rapidly settling coarse mode $q_{\mathrm{dust,coarse}}$ ($2.5\text{–}10\ \mathrm{\mu m}$, emission share $f_{\mathrm{coarse}} = 0.792$), summarized in Table 10.2. Each mode is integrated by the fused column GPU kernel `dust_column_col` for lowest-layer injection, implicit (tridiagonal) convective-gusty dry-PBL turbulent mixing across every interface below $h_{\mathrm{PBL}}$ ($h_{\mathrm{PBL}} = 1200(1 + g_{\mathrm{dry}})$, deepening from $1.2\ \mathrm{km}$ to $2.4\ \mathrm{km}$ under high friction velocity $u_*$ and dry conditions), top-down implicit gravitational settling plus surface dry deposition, and troposphere-restricted ($z < 14\ \mathrm{km}$) exponential wet scavenging:

$$
\begin{aligned}
F_{\mathrm{dust,fine}} &= f_{\mathrm{fine}}\,F_{\mathrm{dust}}, \qquad F_{\mathrm{dust,coarse}} = f_{\mathrm{coarse}}\,F_{\mathrm{dust}}, \\
q_{\mathrm{dust}} &= q_{\mathrm{dust,fine}} + q_{\mathrm{dust,coarse}}, \qquad \mathrm{AOD}_{\mathrm{dust}} = \sum_k \rho_{d,k}\Delta z_k \left(1100\,q_{\mathrm{dust,fine},k} + 450\,q_{\mathrm{dust,coarse},k}\right), \\
g_{\mathrm{dry}} &= \operatorname{clamp}\!\left(\frac{u_* - 0.20}{0.35},\ 0,\ 1\right)\big(1 - \operatorname{clamp}(10^5 P_{\mathrm{sfc}}, 0, 1)\big), \\
h_{\mathrm{PBL}} &= 1200(1 + g_{\mathrm{dry}}), \qquad K_z(z) = 0.4\,u_* z\left(1 - \frac{z}{h_{\mathrm{PBL}}}\right)^2 (1 + 1.5\,g_{\mathrm{dry}}) \quad (z < h_{\mathrm{PBL}})
\end{aligned} \tag{10.3a}
$$

Turbulent mixing is one backward-Euler step of vertical diffusion, solved as a tridiagonal system over every interface below $h_{\mathrm{PBL}}$ (`mix_column_implicit_`), so the mixing depth is set by $h_{\mathrm{PBL}}$ rather than by a number of layers:

$$
\begin{aligned}
\Delta m_k\big(q_k^{n+1} - q_k^{*}\big) &= E_{k+1/2}\big(q_{k+1}^{n+1} - q_k^{n+1}\big) - E_{k-1/2}\big(q_k^{n+1} - q_{k-1}^{n+1}\big), \\
E_{k+1/2} &= \begin{cases} \dfrac{\Delta t\,\rho_{d,k+1/2}\,K_z(z_{k+1/2})}{\max(z_{k+1} - z_k,\ 10\ \mathrm{m})}, & z_{k+1/2} < h_{\mathrm{PBL}}, \\ 0, & z_{k+1/2} \ge h_{\mathrm{PBL}} \end{cases}
\end{aligned} \tag{10.3b}
$$

where $q_k^{*}$ is the mixing ratio after emission, $\Delta m_k = \rho_{d,k}\Delta z_k$ is the layer mass $[\mathrm{kg\ m^{-2}}]$, and $E_{k+1/2}$ is the exchange mass between layers $k$ and $k+1$. The step conserves column mass and keeps $q \ge 0$.

| Mode | Diameter Range | Emission Share | $v_{\mathrm{settle}}\ [\mathrm{m\ s^{-1}}]$ | $v_{\mathrm{dep}}\ [\mathrm{m\ s^{-1}}]$ | $\alpha_{\mathrm{wet}}\ [\mathrm{m^2\ kg^{-1}}]$ | $\mathrm{MEE}_{550}\ [\mathrm{m^2\ kg^{-1}}]$ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| Fine ($q_{\mathrm{dust,fine}}$) | $0.1\text{–}2.5\ \mathrm{\mu m}$ | $0.208$ | $1.4\times 10^{-3}$ | $3.5\times 10^{-3}$ | $0.40$ | $1100$ |
| Coarse ($q_{\mathrm{dust,coarse}}$) | $2.5\text{–}10.0\ \mathrm{\mu m}$ | $0.792$ | $8.0\times 10^{-3}$ | $1.2\times 10^{-2}$ | $0.65$ | $450$ |

### 10.4 Natural & Anthropogenic Aerosols, Aerosol Optics & Reactive-N Deposition (`src/aoba/aerosols.py`, `src/aoba/anthro_aerosols.py`)

Four 3D aerosol tracers ($q_{\mathrm{ss}}, q_{\mathrm{so4}}, q_{\mathrm{bc}}, q_{\mathrm{oc}}$) advance via SCVT FCT transport and the fused four-species column GPU kernel `natural_aerosol_4sp_col`. Boundary-layer mixing solves Eq. (10.3b) with

$$
K_z(z) = 0.4\,\max(u_*,\ 0.05)\,z\left(1 - \frac{z}{h_{\mathrm{PBL}}}\right)^2 \quad (z < h_{\mathrm{PBL}}), \qquad h_{\mathrm{PBL}} = 1200\ \mathrm{m} \tag{10.4g}
$$

Sea-salt emission $F_{\mathrm{ss}}$ (Jaeglé et al., 2011; Gong, 2003), marine DMS-derived non-sea-salt sulfate $F_{\mathrm{SO_4}}$ (Kloster et al., 2006; Wanninkhof, 2014; Quinn et al., 2017; diagnosing seawater $[\mathrm{DMS}]_w$ from FlexPFT chlorophyll $\mathrm{Chl}_0$ when active plus a polar/subpolar biogenic enhancement with particle yield $Y_{\mathrm{SO_4}} = 0.42$, effective wind $U_{\mathrm{eff}} = \sqrt{u_{10}^2 + 1.2^2}$, and $M_{\mathrm{SO_4}} = 0.09606\ \mathrm{kg\ mol^{-1}}$), and forest BVOC-derived secondary organic aerosol $F_{\mathrm{SOA}}$ (Guenther et al., 2012; Hallquist et al., 2009; added to OC) are evaluated as:

$$
\begin{aligned}
f_{\mathrm{SST}}(T_c) &= 0.3 + 0.1\,T_c - 0.0076\,T_c^2 + 0.00021\,T_c^3, \qquad F_{\mathrm{ss}} = f_{\mathrm{open}}\cdot 2.0\times 10^{-13}\,f_{\mathrm{SST}}(T_c)\,u_{10}^{3.41}, \\
[\mathrm{DMS}]_w &= \begin{cases} \operatorname{clamp}\!\big(1.2 + 2.8\ln(1 + \mathrm{Chl}_0) + 3.2\,e^{-((T_c - 2)/8)^2},\ 0.5,\ 12.0\big), & \text{FlexPFT active}, \\ 2.0 + 1.5\,e^{-((T_c - 10)/12)^2} + 3.2\,e^{-((T_c - 2)/8)^2}, & \text{otherwise}, \end{cases} \\
\mathrm{Sc}_{\mathrm{DMS}} &= 2855.7 - 177.63\,T_c + 6.0438\,T_c^2 - 0.11645\,T_c^3 + 0.00094743\,T_c^4, \\
F_{\mathrm{SO_4}} &= f_{\mathrm{open}}\big(10^{-6}[\mathrm{DMS}]_w\big)\cdot 6.97\times 10^{-7}\,U_{\mathrm{eff}}^2\sqrt{\frac{660}{\max(\mathrm{Sc}_{\mathrm{DMS}}, 50)}}\,Y_{\mathrm{SO_4}} M_{\mathrm{SO_4}}, \\
F_{\mathrm{SOA}} &= \mathbf{1}_{\mathrm{land}}\cdot 1.2\times 10^{-10}\big(1 - e^{-0.5\mathrm{LAI}}\big)\,f_T^{\mathrm{MEGAN}}(T_c)\left(0.35 + 0.65\,\frac{\mathrm{PAR}}{\mathrm{PAR} + 120}\,\frac{\gamma_{\mathrm{CO}_2}(C_a)}{\gamma_{\mathrm{CO}_2}(284.3)}\right), \\
f_T^{\mathrm{MEGAN}}(T_c) &= \max\!\left(\frac{1}{f_{T,\mathrm{ref}}}\,\frac{C_{T2}\exp(C_{T1} x_T)}{C_{T2} - C_{T1}[1 - \exp(C_{T2} x_T)]},\ 0.18\,\sigma\!\left(\frac{T_c - 2}{4}\right)\right), \\
\gamma_{\mathrm{CO}_2}(C_a) &= I_{S,\max} - \frac{I_{S,\max}\,C_i^{h}}{C^{*h} + C_i^{h}}, \qquad C_i = 0.7\,\max(C_a, 10)
\end{aligned} \tag{10.4}
$$

where $x_T = (T_{\mathrm{opt}}^{-1} - T_c^{-1})/R^*$ with $T_{\mathrm{opt}} = 312.5\ \mathrm{K}$, $C_{T1} = 95\ \mathrm{kJ\ mol^{-1}}$, $C_{T2} = 230\ \mathrm{kJ\ mol^{-1}}$, normalized by $f_{T,\mathrm{ref}}$ at $303.15\ \mathrm{K}$ (MEGAN2.1; Guenther et al., 2012, Eqs. 8–9), and $I_{S,\max} = 1.344$, $h = 1.4614$, and $C^* = 585.0\ \mathrm{ppmv}$ parameterize $\mathrm{CO}_2$ inhibition of light-dependent isoprene emission (Guenther et al., 2012, Eqs. 12–13) normalized to unity at pre-industrial $C_a = 284.3\ \mathrm{ppmv}$, while the light-independent monoterpene fraction ($0.35$) remains insensitive to $\mathrm{CO}_2$. Jaeglé et al. (2011, Eq. 4) sea-salt $f_{\mathrm{SST}}(T_c)$ evaluates $T_c$ clamped to $[-2, 30]\ ^\circ\mathrm{C}$ (the empirical validity range). Wildfire BC and OC fluxes are coupled from SPITFIRE. Removal and optical coefficients for all four species are listed in Table 10.3.

| Species | $v_{\mathrm{settle}}\ [\mathrm{m\ s^{-1}}]$ | $v_{\mathrm{dry}}\ [\mathrm{m\ s^{-1}}]$ | $\alpha_{\mathrm{wet}}\ [\mathrm{m^2\ kg^{-1}}]$ | $\mathrm{MEE}_{550,\mathrm{dry}}\ [\mathrm{m^2\ kg^{-1}}]$ | $\gamma_{\mathrm{RH}}$ | $f_{\max}$ | $\omega_{\mathrm{SW,dry}}$ | $g_{\mathrm{SW,dry}}$ | $k_{\mathrm{abs,LW}}\ [\mathrm{m^2\ kg^{-1}}]$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Sea Salt (SS) | $4\times 10^{-3}$ | $5\times 10^{-3}$ | $0.42$ | $1350$ | $0.52$ | $4.2$ | $0.99$ | $0.76$ | $80$ |
| Sulfate ($\mathrm{SO}_4$) | $2\times 10^{-5}$ | $4\times 10^{-4}$ | $0.21$ | $3800$ | $0.40$ | $3.2$ | $0.99$ | $0.70$ | $120$ |
| Black Carbon (BC) | $2\times 10^{-5}$ | $1.0\times 10^{-3}$ | $0.30$ | $10000$ | $0.00$ | $1.0$ | $0.25$ | $0.35$ | $75$ |
| Organic Carbon (OC/SOA) | $2\times 10^{-5}$ | $5.0\times 10^{-4}$ | $0.29$ | $3200$ | $0.20$ | $1.9$ | $0.92$ | $0.70$ | $180$ |

Hygroscopic water uptake scales shortwave extinction for sea salt, sulfate, and organic carbon via $f_i(\mathrm{RH})$ (Chin et al., 2002; Tang & Munkelwitz, 1994), adding pure scattering while holding dry absorption constant. Tropospheric wet scavenging weights local precipitation flux $P_{\mathrm{col}}(z)$ vertically by the convective-cloud scavenging profile $\exp(-4 u_z^2)(1 - u_z)$ with $u_z = \operatorname{clamp}(z / 14\ \mathrm{km}, 0, 1)$. Freshly emitted BC is diluted in hydrophilic fraction $f_{\mathrm{BC,phil}}$ by ground-level anthropogenic BC (initial hydrophilic fraction $0.15$) and ground or plume-lofted wildfire BC (initial hydrophilic fraction $0.20$), then ages exponentially toward hydrophilic aerosol ($\tau_{\mathrm{age}} = 1.5\ \mathrm{d}$), while wet scavenging scales linearly with the column-mass-mean hydrophilic fraction $\bar{f}_{\mathrm{BC,phil}}$:

$$
\begin{aligned}
f_i(\mathrm{RH}) &= \operatorname{clamp}\!\left(\big(1 - \operatorname{clamp}(\mathrm{RH},\ 0,\ 0.95)\big)^{-\gamma_i},\ 1.0,\ f_{\max,i}\right), \qquad \tau_{\mathrm{ext},i} = \rho_d\Delta z\,q_i\,\mathrm{MEE}_{550,\mathrm{dry},i}\,f_i(\mathrm{RH}), \\
f_{\mathrm{BC,dil},k} &= \frac{q_{\mathrm{BC},k}^n f_{\mathrm{BC,phil},k}^n + 0.20\,\Delta q_{\mathrm{BC,plume},k} + \delta_{k,0}\big(0.20\,\Delta q_{\mathrm{BC,fire,grd},0} + 0.15\,\Delta q_{\mathrm{BC,anthro},0}\big)}{q_{\mathrm{BC},k}^n + \Delta q_{\mathrm{BC,plume},k} + \delta_{k,0}\Delta q_{\mathrm{BC,grd},0}}, \\
f_{\mathrm{BC,phil},k}^{n+1} &= f_{\mathrm{BC,dil},k} + (1 - f_{\mathrm{BC,dil},k})\big[-\operatorname{expm1}(-\Delta t/\tau_{\mathrm{age}})\big], \\
\alpha_{\mathrm{wet,BC,eff}} &= \alpha_{\mathrm{wet,BC}}\big(0.35 + 1.30\,\operatorname{clamp}(\bar{f}_{\mathrm{BC,phil}}, 0, 1)\big), \qquad \bar{f}_{\mathrm{BC,phil}} = \frac{\sum_k \Delta m_k q_{\mathrm{BC},k} f_{\mathrm{BC,phil},k}}{\sum_k \Delta m_k q_{\mathrm{BC},k}}
\end{aligned} \tag{10.4a}
$$

When `enable_aerosol_convective_transport = true`, hydrophilic BC ($q_{\mathrm{BC,phil}} = q_{\mathrm{BC}} f_{\mathrm{BC,phil}}$) rides as a fifth plume tracer alongside the four bulk aerosol species through the OSSP convective plume, i.e. the updraft and compensating subsidence that water isotopes follow (`WATER_FLUX_PLANES`; a layer that exchanges more than $90\%$ of its air is sub-stepped), updating $f_{\mathrm{BC,phil}}$ after transport before layer-cloud rainout acts. When convective transport and `flux_iso` are active, parametric free-tropospheric CCN lofting (`use_ccn_loft`) is disabled to avoid double counting. In the updraft the share $R_{u,i}(T_{\mathrm{up}})\,\Delta q_{\mathrm{out},u}/\Delta q_{\mathrm{cond},u}$ of the tracer goes into precipitation, with continuous mixed-phase Wegener–Bergeron–Findeisen (WBF) interpolation across ice fraction $f_{\mathrm{ice}}(T) = \operatorname{clamp}((273.15 - T)/35,\,0,\,1)$ from liquid values ($0.99$ for sea salt and sulfate, $0.40$ for fresh BC, and $0.40 + 0.59\,f_{\mathrm{OC,phil}}$ for aging OC where $f_{\mathrm{OC,phil}} = 0.50 + 0.50\,f_{\mathrm{BC,phil}}$) down to $0.10$ in glaciated clouds ($T \le -35\ {}^\circ\mathrm{C}$; Stier et al., 2005). When `enable_aerosol_rainout = true`, separate in-cloud and below-cloud scavenging replaces the bulk coefficient $\alpha_{\mathrm{wet}}$ after plume transport. With $Q_k$ the precipitation formed in layer $k$ outside the plume, in-cloud condensed water $L_k$ controlled by the selector `aerosols.rainout_l_cloud_mode = "prognostic" | "temperature"` (default `"prognostic"`, drawing `q_cond` and cloud fraction `f_cld` from plane 11 of `WATER_FLUX_PLANES` with bounds `rainout_l_min_kgm3 = 5.0e-4`, `rainout_l_max_kgm3 = 2.0e-3` $\mathrm{kg\ m^{-3}}$, and denominator floor `rainout_fcld_min = 0.05`, falling back to the aircraft temperature curve $L_{\mathrm{fit}}(T_k)$ when absent or when `"temperature"` is selected), minimum conversion rate `rainout_k_min_s = 1.0e-4` $\mathrm{s^{-1}}$, and $P_k$ the layer-mean precipitation flux (Giorgi & Chameides, 1986; Jacob et al., 2000; Liu et al., 2001; Gultepe et al., 2002; Luo et al., 2019):

$$
\begin{aligned}
L_k &= \begin{cases}
\operatorname{clamp}\!\left(\dfrac{\rho_{d,k}\,q_{\mathrm{cond},k}}{\max(f_{\mathrm{cld},k},\,f_{\mathrm{cld,min}})},\ L_{\min},\ L_{\max}\right), & \text{mode}=\text{"prognostic"},\ q_{\mathrm{cond},k} > 10^{-12},\ f_{\mathrm{cld},k} > 10^{-4}, \\
L_{\mathrm{fit}}(T_k) = 1.5\times 10^{-3}\ \mathrm{kg\ m^{-3}}\,\dfrac{0.1525 + 0.0058\,T_c + 5\times10^{-5}\,T_c^2}{0.1525}, & \text{otherwise},
\end{cases} \\
k_k &= k_{\min} + \frac{Q_k}{L_k}, \qquad f_k = \min\!\left(\frac{Q_k}{k_k L_k},\ f_{\mathrm{prec,cap},k}\right), \qquad f_{\mathrm{ice}}(T_k) = \operatorname{clamp}\!\left(\frac{273.15 - T_k}{35},\ 0,\ 1\right), \\
R_i(T_k) &= \big(1 - f_{\mathrm{ice}}(T_k)\big)\,R_{i,\mathrm{liq}} + f_{\mathrm{ice}}(T_k)\,R_{i,\mathrm{ice}}, \\
q_{i,k}^{n+1} &= q_{i,k}\Big[1 - R_i(T_k)\,f_k\big(1 - e^{-k_k\Delta t}\big)\Big]\,e^{-c_i(T_k)\,P_k\Delta t} + \frac{A_{i,k}}{\Delta m_k}\,\frac{E_k}{P_k^{\mathrm{in}} + F_{p,\mathrm{sed},k}^{\mathrm{susp}}}
\end{aligned} \tag{10.4h}
$$

Here $T_c = \min(\max(T_k - 273.15\ \mathrm{K},\,-35),\,0)$, $k_{\min}$ is `rainout_k_min_s`, $L_{\min}$ and $L_{\max}$ are `rainout_l_min_kgm3` and `rainout_l_max_kgm3`, $f_{\mathrm{cld,min}}$ is `rainout_fcld_min`, and $f_{\mathrm{prec,cap},k} = f_{\mathrm{cld},k}$ whenever prognostic cloud water is active ($1$ in the `"temperature"` or fallback branch), preventing clear-sky air from being scavenged. The liquid-to-ice scavenging endpoints are $R_{i,\mathrm{liq}}/R_{i,\mathrm{ice}} = 0.85/0.10$ for sulfate and aged BC/OC, $0.99/0.10$ for sea salt, and $0.40/0.10$ for fresh BC (Stier et al., 2005, Table 3), with aging OC interpolated via $f_{\mathrm{OC,phil}} = 0.50 + 0.50\,f_{\mathrm{BC,phil}}$; fine-mode gravitational settling uses $2\times10^{-5}\ \mathrm{m\ s^{-1}}$ for sulfate, BC, and OC, and OC dry deposition uses $5\times10^{-4}\ \mathrm{m\ s^{-1}}$. Below-cloud scavenging uses $c_i = 10^{-3}$ (rain) and $5\times10^{-3}\ \mathrm{m^2\ kg^{-1}}$ (snow), and $10^{-1}$ for sea salt in rain (Croft et al., 2009, Table 1). $P_k^{\mathrm{in}}$ is the precipitation from above that reaches the ground within the step plus $P_{\mathrm{fall},k}$ and melted cloud ice $\Delta m_{\mathrm{melt},i,k}$ (`dm_melt_i`, plane 14), and $P_k$ adds the suspended precipitation that settles through the layer, $\tfrac12(F_{p,\mathrm{sed},k}^{\mathrm{susp}} + F_{p,\mathrm{sed},k+1}^{\mathrm{susp}})$ per step (`m_sed_p`, plane 13). The scavenged tracer $A_{i,k}$ falls with all of this precipitation, and the share $E_k/(P_k^{\mathrm{in}} + F_{p,\mathrm{sed},k}^{\mathrm{susp}})$ that evaporates in a layer is released there, so the column closes to round-off; tracer picked up by suspended precipitation is not stored between steps but deposited in the same step. The release from plume precipitation uses the same share. Both options are enabled by default, act where the OSSP closure runs, and are not used by the modal scheme (`enable_mam4_aerosols`).

When `enable_radionuclide_tracers = true`, two passive tracers test vertical transport and wet removal: $^{222}\mathrm{Rn}$, a gas from soils, and its decay product $^{210}\mathrm{Pb}$, which rides on submicron aerosol (number mixing ratios $n$ $[\mathrm{atoms\ kg^{-1}}]$; Jacob et al., 1997):

$$
\begin{aligned}
\frac{\partial n_{\mathrm{Rn}}}{\partial t} &= \mathcal{T}(n_{\mathrm{Rn}}) + \frac{\delta_{k,0}\,F_{\mathrm{Rn}}}{\Delta m_0} - \lambda_{\mathrm{Rn}} n_{\mathrm{Rn}}, \qquad
\frac{\partial n_{\mathrm{Pb}}}{\partial t} = \mathcal{T}(n_{\mathrm{Pb}}) + \lambda_{\mathrm{Rn}} n_{\mathrm{Rn}} - \lambda_{\mathrm{Pb}} n_{\mathrm{Pb}} - \mathcal{D}_{\mathrm{SO_4}}(n_{\mathrm{Pb}})
\end{aligned} \tag{10.4i}
$$

$\mathcal{T}$ is the transport of the aerosols (SCVT FCT, Eq. 10.4g mixing and, when enabled, the convective plume, where $R_u = 0$ for $^{222}\mathrm{Rn}$ and $0.99$ for $^{210}\mathrm{Pb}$), $\mathcal{D}_{\mathrm{SO_4}}$ the settling, dry deposition, and wet removal of sulfate, and the half-lives are $3.8235\ \mathrm{d}$ and $22.2\ \mathrm{yr}$. $F_{\mathrm{Rn}}$ is $10^4\ \mathrm{atoms\ m^{-2}\ s^{-1}}$ on land within $60^\circ$ of the equator, $50$ on land at $60$–$70^\circ$ and over open ocean within $70^\circ$, and zero poleward and over ice sheets; below $0\ {}^\circ\mathrm{C}$ land emits one third.

When `enable_so2_tracer = true` (default `false`), sulfur enters as $\mathrm{SO_2}$ and becomes sulfate on the way (`src/aoba/so2_chemistry.py`):

$$
\begin{aligned}
\frac{\partial q_{\mathrm{SO_2}}}{\partial t} &= \mathcal{T}(q_{\mathrm{SO_2}}) + \frac{\delta_{k,0}\,(E_{\mathrm{SO_2}} - \rho v_d q_{\mathrm{SO_2}})}{\Delta m_0} - \left(k_{\mathrm{OH}}[\mathrm{OH}] + f_c\,(k_{\mathrm{O_3}} + k_{\mathrm{H_2O_2}} x_{\mathrm{H_2O_2}})\right) q_{\mathrm{SO_2}} - \mathcal{W}, \\
\frac{\partial q_{\mathrm{SO_4}}}{\partial t} &= \cdots + \frac{M_{\mathrm{SO_4}}}{M_{\mathrm{SO_2}}}\left(k_{\mathrm{OH}}[\mathrm{OH}] + f_c\,(k_{\mathrm{O_3}} + k_{\mathrm{H_2O_2}} x_{\mathrm{H_2O_2}})\right) q_{\mathrm{SO_2}}, \qquad [\mathrm{OH}] = 4.35\times 10^{6}\,\mu_0\ \mathrm{cm^{-3}}
\end{aligned} \tag{10.4j}
$$

Anthropogenic emissions are taken in full, 2.5% of them as sulfate (Stier et al., 2005); the fixed 35% loss that the direct sulfate source assumes is replaced by explicit dry deposition. DMS sulfur enters as $\mathrm{SO_2}$. $k_{\mathrm{OH}}$ follows Sun et al. (2022), and $[\mathrm{OH}]$, zero above 200 hPa, has the global tropospheric mean of Lelieveld et al. (2016). The in-cloud rates use Henry's law, the dissociation of $\mathrm{S(IV)}$ at pH 4.5, and the constants tabulated in Jaruga and Pawlowska (2018), in the liquid water of the cloudy share $f_c$ of a layer (`enable_aerosol_rainout`); clouds inside the convective plume do not react. $x_{\mathrm{H_2O_2}}$ is a transported tracer: in-cloud oxidation uses it mole by mole, and it returns to an observed profile (Hamryszczak et al., 2023), scaled by $\mu_0$, at its photochemical loss rate. $v_d$ combines the resistances of Zhang et al. (2003) for water, snow and ice, soil, and vegetation. $\mathcal{W}$ is the removal of the dissolved share (about 3%) by the plume and by rainout. All sulfur that leaves $\mathrm{SO_2}$ is deposited or becomes sulfate. With `enable_aerosol_budget`, `monthly.zarr` also holds `emis_so2`, `drydep_so2`, `wetdep_so2`, `oxgas_so2`, and `oxaq_so2`.

When `enable_aerosol_budget = true`, the emission, dry deposition, and wet deposition of the four species, dust, and $^{210}\mathrm{Pb}$ are integrated every step, and `monthly.zarr` holds their exact time means (`emis_*`, `drydep_*`, `wetdep_*`) and the column loads (`load_*`). Dry deposition is the implicit surface flux; wet deposition is the rest of the column loss, layer by layer, plus what Eq. (10.4h) and the plume deposit.

Wildfire BC and OC emissions are lofted uniformly across $[0, z_{\mathrm{plume}}]$ according to Byram fireline intensity $I_B\ [\mathrm{kW\ m^{-1}}]$ (Freitas et al., 2007; Val Martin et al., 2012), while biogenic SOA enters the lowest layer:

$$
z_{\mathrm{plume}} = \begin{cases} 0, & I_B \le 10\ \mathrm{kW\ m^{-1}}, \\ \operatorname{clamp}\!\left(300 + 220\sqrt{I_B / 100},\ 300,\ 3500\right)\ \mathrm{m}, & I_B > 10\ \mathrm{kW\ m^{-1}} \end{cases} \tag{10.4b}
$$

Multimodal Abdul-Razzak & Ghan (2000) cloud condensation nucleus (CCN) activation is solved across five hygroscopic modes (bimodal sea spray partitioned into $0.6\%$ film-drop mass at $r_{g,\mathrm{film}} = 95\ \mathrm{nm}, \sigma_g = 1.6, \rho_p = 2165\ \mathrm{kg\ m^{-3}}, \kappa = 1.10$ and $99.4\%$ coarse jet-drop mass at $r_{g,\mathrm{jet}} = 0.75\ \mathrm{\mu m}, \sigma_g = 2.0, \rho_p = 2165\ \mathrm{kg\ m^{-3}}, \kappa = 1.10$; accumulation-mode sulfate at $r_g = 85\ \mathrm{nm}, \sigma_g = 1.8, \rho_p = 1770, \kappa = 0.65$; organic carbon at $r_g = 85\ \mathrm{nm}, \sigma_g = 1.8, \rho_p = 1400, \kappa = 0.10$ (Petters & Kreidenweis, 2007; Liu et al., 2016); and aged hydrophilic BC at $r_g = 40\ \mathrm{nm}, \sigma_g = 1.8, \rho_p = 1800, \kappa = 0.10$) plus optional mineral dust ($r_g = 0.35\ \mathrm{\mu m}, \sigma_g = 2.0, \rho_p = 2650, \kappa = 0.03$), while local 3D black-carbon mixing ratio diagnoses INP enhancement $f_{\mathrm{BC,INP}}(z)$ (Eq. 5.10) and column mass conservation yields surface BC deposition $D_{\mathrm{BC}}$ for SNICAR snow darkening:

$$
\begin{aligned}
S_{\max} &= \left[\sum_m S_{m,c}^{-2}\left(f_{1,m}\left(\frac{\zeta}{\eta_m}\right)^{3/2} + f_{2,m}\left(\frac{S_{m,c}^2}{\eta_m + 3\zeta}\right)^{3/4}\right)\right]^{-1/2}, \\
N_{\mathrm{CCN,raw}} &= \sum_m \frac{1}{2} N_m \operatorname{erfc}\!\left(\frac{\ln(S_{m,c}/S_{\max})}{\sqrt{2}\cdot \frac{3}{2}\ln\sigma_{g,m}}\right), \qquad f_{\mathrm{BC,INP}} = \operatorname{clamp}(s_{\mathrm{BC,INP}}\,q_{\mathrm{BC}},\ 0,\ 2)
\end{aligned} \tag{10.4e}
$$

where $S_{m,c}$ is the mode critical supersaturation, $N_m$ is mode number concentration, and $(\zeta, \eta_m)$ are the Abdul-Razzak & Ghan (2000) thermodynamic vapor-competition parameters. To represent unresolved subgrid CRM convective updraft lofting above the planetary boundary layer ($z_{\mathrm{PBL}} = 1200\ \mathrm{m}$), PBL-mean CCN $N_{\mathrm{CCN,PBL}}$ is lofted upward with vertical scale height $H_{\mathrm{loft}} = 6500\ \mathrm{m}$ alongside a background free-tropospheric nucleation floor $N_{\mathrm{CCN,bg}} = 6.0\times 10^6\ \mathrm{m^{-3}}$ ($6\ \mathrm{cm^{-3}}$), feeding Eq. (5.9) across both `two_moment` and `six_class_2m` microphysics:

$$
\begin{aligned}
N_{\mathrm{CCN,PBL}} &= \frac{\sum_{z_k \le 1200\ \mathrm{m}} N_{\mathrm{CCN,raw}}(z_k)}{\max\!\big(\sum_{z_k \le 1200\ \mathrm{m}} 1,\ 1\big)}, \\
N_{\mathrm{CCN,eff}}(z) &= \operatorname{clamp}\!\left(\max\!\Big(N_{\mathrm{CCN,raw}}(z),\ N_{\mathrm{CCN,PBL}}\,e^{-z / H_{\mathrm{loft}}}\Big) + N_{\mathrm{CCN,bg}},\ 1.2\times 10^7,\ 5.0\times 10^9\right)\ [\mathrm{m^{-3}}]
\end{aligned} \tag{10.4d}
$$

When `enable_anthro_aerosols = true` (`src/aoba/anthro_aerosols.py`), `anthro_aerosol_scenario` selects among `"historical"` ($1850\text{–}2025$), `"ssp119"`, `"ssp245"`, `"ssp585"`, `"co2_coupled"`, `"constant_1850"`, and `"constant_2020"` (evaluating monthly bin midpoints $t_{\mathrm{yr}} = (\lfloor 12 Y_{\mathrm{dec}} \rfloor + 0.5)/12$, or fixed $1850.0 / 2020.0$), or custom regional/gridded files via `anthro_aerosol_path`. Eight CEDS/CMIP7 industrial and shipping regions $r$ (Europe, North America, East Asia, South Asia, Southeast Asia, Africa and Middle East, South America, and ocean shipping) project onto any SCVT mesh via multi-lobe Gaussian centers $(\phi_{r,\ell}, \lambda_{r,\ell}, \sigma_{\phi,r,\ell}, \sigma_{\lambda,r,\ell}, \omega_{r,\ell})$ masked solely by topographic land (`SURF_LAND`) or ocean (`SURF_OCEAN`) without modern biome prescriptions and normalized by Voronoi cell area $A_i$. Surface emission fluxes ($\mathrm{kg\ m^{-2}\ s^{-1}}$) apply tropospheric sulfur conversion $\eta_{\mathrm{SO_2}\to\mathrm{SO_4}} = 0.65 \times (96.06/64.06) = 0.9747$, pre-1850 ramp $s_{\mathrm{pre}} = \operatorname{clamp}((t_{\mathrm{yr}} - 1750)/100, 0, 1)$, and optional `co2_coupled` future scaling $s_{\mathrm{fut}}$ driven by anthropogenic $\mathrm{CO}_2$ emissions $E_{\mathrm{CO_2}}\ [\mathrm{Pg\ C\ yr^{-1}}]$:

$$
\begin{aligned}
\tilde{w}_{r,i} &= \mathbf{1}_{\mathrm{mask}(r),i}\sum_{\ell} \omega_{r,\ell}\exp\!\left[-\frac{1}{2}\left(\frac{\phi_i - \phi_{r,\ell}}{\sigma_{\phi,r,\ell}}\right)^2 - \frac{1}{2}\left(\frac{\Delta\lambda(\lambda_i,\lambda_{r,\ell})}{\sigma_{\lambda,r,\ell}}\right)^2\right], \qquad w_{r,i} = \frac{\tilde{w}_{r,i}}{\sum_j \tilde{w}_{r,j} A_j}\ [\mathrm{m^{-2}}], \\
E_{X,i}(t_{\mathrm{yr}}) &= \frac{10^9\,s_{\mathrm{pre}}(t_{\mathrm{yr}})\,s_{\mathrm{fut}}(t_{\mathrm{yr}})}{365.2425\,T_{\mathrm{day}}}\sum_{r=1}^{8} \eta_X\,E_{X,r}^{\mathrm{raw}}(t_{\mathrm{lookup}})\,w_{r,i}, \qquad X \in \{\mathrm{SO_4, BC, OC}\}, \\
s_{\mathrm{fut}} &= \max\!\left(0.06,\ \operatorname{clamp}\!\left(\frac{E_{\mathrm{CO_2}}}{10.9},\ 0.08,\ 1.80\right)\Big[0.25 + 0.75\,e^{-\max(t_{\mathrm{yr}}-2025,0)/65}\Big]\right)
\end{aligned} \tag{10.4c}
$$

with $\eta_{\mathrm{SO_4}} = \eta_{\mathrm{SO_2}\to\mathrm{SO_4}}$ acting on $E_{\mathrm{SO_2},r}^{\mathrm{raw}}$ and $\eta_{\mathrm{BC}} = \eta_{\mathrm{OC}} = 1$. Anthropogenic aerosols share the identical 3D FCT transport, BC aging, CCN activation, and snow-darkening deposition pathways even when `enable_natural_aerosols = false`.

When `enable_aerosol_rad_forcing = true` and either natural or anthropogenic aerosols are active, 3D shortwave extinction $\tau_{\mathrm{SW}}$, scattering $\tau_{\mathrm{scat,SW}}$ (where hygroscopic water uptake adds pure scattering $\omega_w = 1, g_w = 0.78$ while holding dry absorption $(1 - \omega_{i,\mathrm{dry}})\tau_{i,\mathrm{dry}}$ invariant), asymmetry-weighted scattering $(\tau_{\mathrm{scat}} g)_{\mathrm{SW}}$, and longwave absorption optical depth $\tau_{\mathrm{LW}}$ enter radiative transfer (Sec. 4) alongside volcanic aerosol optics (Sec. 10.5). Simultaneously, when `enable_anthro_ndep = true`, stoichiometric anthropogenic reactive nitrogen ($\mathrm{NH}_x + \mathrm{NO}_y$) deposition $D_{N,\mathrm{anthro},i}$ supplies terrestrial soil mineral nitrogen $N_{\min}$ (Sec. 7.8) and maps onto the ocean mesh (`atm_to_ocn_intensive_batch`) to supply surface marine $\mathrm{NO}_3$ in ocean BGC (Sec. 9):

$$
\begin{aligned}
\tau_{\mathrm{SW}} &= \sum_{i\in\{\mathrm{SS,SO_4,BC,OC}\}} \tau_{i,\mathrm{wet}}, \qquad \tau_{\mathrm{scat,SW}} = \sum_i \Big[\tau_{i,\mathrm{wet}} - (1 - \omega_{i,\mathrm{dry}})\tau_{i,\mathrm{dry}}\Big], \\
(\tau_{\mathrm{scat}} g)_{\mathrm{SW}} &= \sum_i \Big[g_{i,\mathrm{dry}}\omega_{i,\mathrm{dry}}\tau_{i,\mathrm{dry}} + g_w(\tau_{i,\mathrm{wet}} - \tau_{i,\mathrm{dry}})\Big], \qquad \tau_{\mathrm{LW}} = \Delta m\sum_i k_{\mathrm{abs,LW},i}\,q_i, \\
D_{N,\mathrm{anthro},i} &= \max\!\big(0.55\,E_{\mathrm{SO_4},i} + 1.40\,E_{\mathrm{OC},i},\ 0\big)\ [\mathrm{kg\ N\ m^{-2}\ s^{-1}}]
\end{aligned} \tag{10.4f}
$$

The optional four-mode aerosol microphysics scheme (`MAM4`, `enable_mam4_aerosols`) and the four-sector `Eaton–Kortum` gravity trade and critical-mineral module coupling industrial emissions and policy levers are documented in [`docs/formulation_hesm.md`](formulation_hesm.md) Sections H.15 and H.17.

### 10.5 Stratospheric Volcanic Aerosols, SAI & Solar Cycle Forcing (`src/aoba/volcanic_solar.py`)

When `enable_volcanic_aerosols = true`, `volcanic_mode` selects among discrete eruption pulses (`"pulse"`), the bundled CMIP7 v2.2.1 historical eruption catalog 1750–2023 (`"cmip7_historical"`; Aubry et al., 2026), a steady pre-industrial CMIP7 background state (`"cmip7_background"`, maintaining global-mean $550\ \mathrm{nm}$ optical depth $\mathrm{SAOD}_{550,\mathrm{bg}} = 0.0135$), or custom CSV catalogs (`"csv"`), alongside optional continuous stratospheric aerosol injection (`sai_so2_tg_yr > 0`). Discrete eruption mass $M_{\mathrm{SO_2}}\ [\mathrm{Tg}]$ at latitude $\phi_0$ (width $\sigma_\phi = \max(\Delta\phi_{\mathrm{erup}}, 5^\circ)$) and continuous SAI rate $\dot{M}_{\mathrm{SAI}}\ [\mathrm{Tg\ yr^{-1}}]$ (width $\sigma_{\mathrm{SAI}} = \max(\Delta\phi_{\mathrm{SAI}}, 5^\circ)$) inject $\mathrm{SO}_2$ via area-normalized Gaussian latitude weights, while `cmip7_background` defines steady equilibrium column burdens $(S_{\mathrm{eq}}, A_{\mathrm{eq}})$:

$$
\begin{aligned}
\Delta S_i^{\mathrm{erup}} &= \frac{10^9 M_{\mathrm{SO_2}}\,w_i}{\sum_j w_j A_j}, \quad w_i = \exp\!\left[-\frac{(\phi_i - \phi_0)^2}{2\sigma_\phi^2}\right], \qquad \Delta S_i^{\mathrm{SAI}} = \frac{10^9 \dot{M}_{\mathrm{SAI}}(\Delta t / T_{\mathrm{yr}})\,w_{\mathrm{SAI},i}}{\sum_j w_{\mathrm{SAI},j} A_j}, \\
A_{\mathrm{eq}} &= \frac{\mathrm{SAOD}_{550,\mathrm{bg}}}{k_{\mathrm{ext,SW}}} = \frac{0.0135}{3400}\ \mathrm{kg\ m^{-2}}, \qquad S_{\mathrm{eq}} = \frac{k_2}{\alpha_m k_1} A_{\mathrm{eq}}
\end{aligned} \tag{10.5a}
$$

Stratospheric $\mathrm{SO}_2$ ($\tau_{\mathrm{ox}} = k_1^{-1} = 35\ \mathrm{d}$) and sulfuric-acid aerosol $\mathrm{H}_2\mathrm{SO}_4$ ($\tau_{\mathrm{set}} = k_2^{-1} = 1.10\ \mathrm{yr}$, mass ratio $\alpha_m = 98.08/64.066$) advance via the exact inhomogeneous two-stage Bateman analytical solution ($\mathbf{1}_{\mathrm{bg}} = 1$ for `"cmip7_background"`). When `enable_solar_cycle = true`, `solar_mode = "analytic"` applies an 11-year Schwabe cycle (Lean et al., 2005; phase $\varphi = 2\pi(t_{\mathrm{yr}} - t_{\mathrm{phase}})/P_{\mathrm{sol}}$, default $A_{\mathrm{TSI}} = 1.0\ \mathrm{W\ m^{-2}}$, $P_{\mathrm{sol}} = 11.0\ \mathrm{yr}$), whereas `"cmip7_historical"` (SOLARIS-HEPPA 1850–2100) and `"csv"` linearly interpolate tabulated $\mathrm{TSI}(t)$ and stratospheric UV scaling $s_{\mathrm{UV}}(t)$ (using $1 + 0.03(\mathrm{TSI} - 1361.0)$ if a custom CSV omits `uv_scale`):

$$
\begin{aligned}
\mathcal{B}(\Delta t) &= \alpha_m\frac{k_1}{k_1 - k_2}\big(e^{-k_2\Delta t} - e^{-k_1\Delta t}\big), \qquad S^{n+1} = S^n e^{-k_1\Delta t} + \mathbf{1}_{\mathrm{bg}}\,S_{\mathrm{eq}}\big[-\operatorname{expm1}(-k_1\Delta t)\big], \\
A^{n+1} &= A^n e^{-k_2\Delta t} + S^n\mathcal{B}(\Delta t) + \mathbf{1}_{\mathrm{bg}}\Big(A_{\mathrm{eq}}\big[-\operatorname{expm1}(-k_2\Delta t)\big] - S_{\mathrm{eq}}\mathcal{B}(\Delta t)\Big), \\
\Delta\mathrm{TSI}_{\mathrm{ana}} &= 0.5\,A_{\mathrm{TSI}}\sin\varphi, \qquad s_{\mathrm{UV,ana}} = \operatorname{clamp}\!\big(1 + 0.015\,A_{\mathrm{TSI}}\sin\varphi,\ 0.85,\ 1.15\big), \\
\Delta\mathrm{TSI}_{\mathrm{tab}}(t) &= \mathrm{TSI}(t) - S_{0,\mathrm{base}}, \qquad s_{\mathrm{UV,tab}}(t) = \operatorname{clamp}\!\big(s_{\mathrm{UV}}(t),\ 0.85,\ 1.15\big)
\end{aligned} \tag{10.5}
$$

Following the Bateman oxidation step, Brewer–Dobson horizontal eddy diffusion ($K_h = \min(6\times 10^5,\ 0.15\,\Delta x_{\min}^2/\Delta t)$ integrated over $n_{\mathrm{sub}} = \max(1, \lceil 4 K_h\Delta t / (0.25\,\Delta x_{\min}^2)\rceil)$ CFL-stable SCVT Laplacian substeps) spreads $S$ and $A$ across the sphere. Column $\mathrm{H}_2\mathrm{SO}_4$ mass maps vertically via a log-pressure Gaussian plume centered at $40\ \mathrm{hPa}$ to yield shortwave and longwave radiative optical properties ($\mathrm{MEE}_{\mathrm{SW}} = 3400\ \mathrm{m^2\ kg^{-1}}$, $\omega = 0.998$, $g = 0.72$, $k_{\mathrm{LW}} = 135\ \mathrm{m^2\ kg^{-1}}$) and sulfate aerosol surface-area density $\mathrm{SAD}_k$ for heterogeneous ozone loss (Eq. 10.2h):

$$
w_{z,k} = \exp\!\left[-\frac{1}{2}\left(\frac{\ln(p_{\mathrm{hPa},k}/40)}{0.55}\right)^2\right], \qquad \Delta m_{\mathrm{H_2SO_4},k} = A_i\,\frac{w_{z,k}}{\sum_m w_{z,m}}, \qquad \mathrm{SAD}_k = \min\!\left(1.8\times 10^9\,\frac{\Delta m_{\mathrm{H_2SO_4},k}}{\max(\Delta z_k, 50)},\ 150\right)\ [\mathrm{\mu m^2\ cm^{-3}}] \tag{10.5b}
$$

### 10.6 Atmospheric $\mathrm{CO}_2$ (`co2_mode`), Non-$\mathrm{CO}_2$ GHGs (`ghg_mode`), Prognostic $\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$ & Silicate Weathering (`co2_forcing.py`, `ghg_forcing.py`, `prognostic_co2.py`, `trace_gas_cycle.py`, `planetary_geochem.py`)

The `[forcing] co2_mode` selector provides five atmospheric $\mathrm{CO}_2$ treatments (Table 10.4).

| `co2_mode` | Behavior | Advantages | Limitations & Considerations |
| :--- | :--- | :--- | :--- |
| `"constant"` *(default)* | Fixed mixing ratio `co2_ppmv` | Holds radiative forcing constant; suited for equilibrium climate sensitivity and pre-industrial spin-ups. | Carbon-cycle fluxes do not feed back onto atmospheric $\mathrm{CO}_2$. |
| `"scenario"` | `float64` linear interpolation of 25 built-in scenarios (NOAA, CMIP5 RCP, CMIP6 SSP, 800 kyr Antarctic ice-core records) | Enables concentration-driven CMIP, historical, and glacial-cycle experiments. | Concentrations remain externally prescribed without interactive carbon-cycle feedback. |
| `"1pct_co2"` | Analytic 1% $\mathrm{yr}^{-1}$ compound ramp starting from initial `co2_ppmv` | Standard CMIP DECK transient climate response experiment doubling $\mathrm{CO}_2$ at year 70 and quadrupling near year 140 without external tables. | Concentration trajectory ignores land/ocean carbon feedbacks. |
| `"csv"` | Linear interpolation of a user-supplied `(year, co2_ppmv)` CSV table | Supports custom paleoclimate trajectories and step/pulse concentration protocols. | Requires the user to provide a valid CSV file. |
| `"prognostic"` | Emissions-driven closed-loop global carbon budget (optionally coupled to 3D FCT transport) | Captures full carbon–climate feedbacks (C4MIP) among terrestrial $\mathrm{NBP}$, ocean $f_{g\mathrm{CO_2}}$, fluvial outgassing, silicate weathering, and volcanic/anthropogenic emissions. | Unspun-up land or ocean carbon pools induce initial $\mathrm{CO}_2$ drift, requiring prior equilibrium spin-up. |

In `co2_mode = "1pct_co2"`, atmospheric $\mathrm{CO}_2$ advances analytically with elapsed simulation time $t_{\mathrm{yr}}$ from baseline $[\mathrm{CO}_2]_0$:

$$
[\mathrm{CO}_2](t_{\mathrm{yr}}) = [\mathrm{CO}_2]_0 \, (1.01)^{\max(t_{\mathrm{yr}},\,0)} \tag{10.6b}
$$

When `ghg_mode = "scenario"` or `"csv"` (`src/aoba/ghg_forcing.py`, supporting `"constant_1850"`, `"constant_2020"`, `"historical"`, `"ssp119"`, `"ssp245"`, and `"ssp585"`), calendar-interpolated time series for methane $[\mathrm{CH}_4]$, nitrous oxide $[\mathrm{N}_2\mathrm{O}]$, CFC-12-equivalent halocarbons $[\mathrm{CFC\text{-}12}_{\mathrm{eq}}]$ in $\mathrm{ppbv}$, and equivalent effective stratospheric chlorine $\mathrm{EESC}$ drive both radiation and polar stratospheric ozone chemistry (`eesc_ppbv`). In RRTMGP longwave radiation, stratospheric vertical falloffs scale as $\min(p/8000\ \mathrm{Pa}, 1)^{0.38}$ for $\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$ and $\min(p/8000\ \mathrm{Pa}, 1)^{0.65}$ for $\mathrm{CFC\text{-}12}_{\mathrm{eq}}$. When `rad_scheme != "rrtmgp"`, halocarbon longwave window forcing $\Delta F_{\mathrm{CFC}} = 0.32\,\max([\mathrm{CFC\text{-}12}_{\mathrm{eq}}], 0)\ [\mathrm{W\ m^{-2}}]$ (Hodnebrog et al., 2020) reduces outgoing longwave radiation and redistributes energy conservatively between downward surface longwave flux ($f_{\mathrm{sfc}} = 0.65$) and pressure-weighted tropospheric heating:

$$
\begin{aligned}
\Delta F_{\mathrm{TOA}} &= \mathrm{OLR}_0 - \max(\mathrm{OLR}_0 - \Delta F_{\mathrm{CFC}},\ 10), \qquad \Delta F_{\mathrm{sfc}} = \min\!\left(0.65\,\Delta F_{\mathrm{CFC}},\ \frac{\Delta F_{\mathrm{TOA}}}{\max(\varepsilon_s, 0.1)}\right), \\
\Delta Q_{\mathrm{rad},k} &= \frac{(\Delta F_{\mathrm{TOA}} - \varepsilon_s\Delta F_{\mathrm{sfc}})\,w_{\mathrm{trop},k}}{\rho_{d,k}\Delta z_k c_{pd}\sum_m w_{\mathrm{trop},m}}, \qquad w_{\mathrm{trop},k} = \rho_{d,k}\Delta z_k\,\sigma\!\left(\frac{p_k - 20000}{5000}\right)
\end{aligned} \tag{10.6c}
$$

where $\varepsilon_s$ is surface emissivity and $\sigma(\cdot)$ confines residual halocarbon trapping to the troposphere ($p \gtrsim 200\ \mathrm{hPa}$) so column energy conservation holds across all substeps.

In `co2_mode = "prognostic"`, global atmospheric $\mathrm{CO}_2$ mass scaling $M_{\mathrm{ppmv,eff}}$ adapts dynamically to planetary surface pressure $p_{\mathrm{ref}}$, gravity $g$, radius $R_p$, and dry-air gas constant $R_d$ (taking $2.124\ \mathrm{Pg\ C\ ppmv^{-1}}$ on modern Earth). The global carbon budget includes anthropogenic and volcanic emissions, net $\mathrm{CH}_4 \to \mathrm{CO}_2$ oxidation closure $F_{\mathrm{CH_4\to CO_2}}$, fluvial river outgassing $F_{\mathrm{riv,outgas}}$, terrestrial net biome production $\mathrm{NBP}_{\mathrm{land}}$, air–sea flux $F_{\mathrm{ocean}}$, and silicate weathering $F_{\mathrm{weath}}$, integrated on-device with Neumaier compensated summation (`co2_ppmv_glob_comp_t`) to prevent `float32` ULP stagnation:

$$
\begin{aligned}
M_{\mathrm{ppmv,eff}} &= 2.124\,\frac{p_{\mathrm{ref}}}{10^5}\frac{9.80665}{g}\left(\frac{R_p}{6.371\times 10^6}\right)^2\frac{R_d}{287.04}, \\
\frac{d[\mathrm{CO}_2]_{\mathrm{glob}}}{dt} &= \frac{E_{\mathrm{anthro}} + E_{\mathrm{volc}} + F_{\mathrm{CH_4\to CO_2}} + F_{\mathrm{riv,outgas}} - \mathrm{NBP}_{\mathrm{land}} - F_{\mathrm{ocean}} - F_{\mathrm{weath}}}{M_{\mathrm{ppmv,eff}}}
\end{aligned} \tag{10.6}
$$

When `enable_co2_3d_transport = true`, the 3D $\mathrm{CO}_2$ volume mixing ratio $\chi_{\mathrm{CO_2}}$ is advected by SCVT FCT, receives lowest-layer surface flux injection $F_{\mathrm{sfc},i}$ (concentrating external net emissions $E_{\mathrm{ext}} = E_{\mathrm{anthro}} + E_{\mathrm{volc}} - F_{\mathrm{weath}} + F_{\mathrm{CH_4\to CO_2}}$ over land cells when continents exist), undergoes increment-form implicit tridiagonal PBL mixing across the lowest seven layers ($K_z(z)$ as in Eq. 10.2g), enforces exact dry-mass conservation against $[\mathrm{CO}_2]_{\mathrm{glob}}^{n+1}$ in anomaly form to avoid `float32` cancellation, and diagnoses the surface interhemispheric gradient $\Delta[\mathrm{CO}_2]_{\mathrm{IH}}$:

$$
\begin{aligned}
F_{\mathrm{sfc},i} &= \frac{10^{12} E_{\mathrm{ext}}}{T_{\mathrm{yr}} A_{\mathrm{land}}}\mathbf{1}_{\mathrm{land},i} - \mathrm{NBP}_{\mathrm{land},i} + F_{\mathrm{riv,outgas},i} - M_C f_{g\mathrm{CO_2},i}, \\
\chi_{\mathrm{CO_2},0,i}^* &= \operatorname{clamp}\!\left(\chi_{\mathrm{CO_2},0,i}^{\mathrm{FCT}} + \frac{F_{\mathrm{sfc},i}(M_{\mathrm{air}}/M_C)\Delta t}{\rho_{d,0,i}\Delta z_{0,i}},\ 10^{-5},\ 0.05\right), \\
(\mathbf{I} + \mathbf{L}_{\mathrm{PBL}})\Delta\chi_{\mathrm{CO_2}} &= -\mathbf{L}_{\mathrm{PBL}}\chi_{\mathrm{CO_2}}^*, \qquad \tilde{\chi}_{\mathrm{CO_2}} = \chi_{\mathrm{CO_2}}^* + \Delta\chi_{\mathrm{CO_2}}, \\
\chi_{\mathrm{CO_2},k,i}^{n+1} &= \operatorname{clamp}\!\left(\tilde{\chi}_{\mathrm{CO_2},k,i} - \frac{\sum_{m,j}(\tilde{\chi}_{\mathrm{CO_2},m,j} - 10^{-6}[\mathrm{CO}_2]_{\mathrm{glob}}^{n+1})\Delta m_{m,j} A_j}{\sum_{m,j}\Delta m_{m,j} A_j},\ 10^{-5},\ 0.05\right), \\
\Delta[\mathrm{CO}_2]_{\mathrm{IH}} &= 10^6\big(\overline{\chi_{\mathrm{CO_2},0}}^{\mathrm{NH}} - \overline{\chi_{\mathrm{CO_2},0}}^{\mathrm{SH}}\big)
\end{aligned} \tag{10.6d}
$$

When `enable_prognostic_ch4_n2o = true`, surface methane emissions $E_{\mathrm{CH_4}}$ combine anaerobic wetland methanogenesis (driven by heterotrophic respiration $R_h$, organic-matter-adjusted topsoil porosity $\phi_{\mathrm{top}}$, soil saturation excess, and dynamic wetland fraction $f_{\mathrm{wetland}}$), wildfire emissions ($F_{\mathrm{fire,C}}$), and geological seepage ($20\ \mathrm{Tg\ CH_4\ yr^{-1}}$), while nitrous oxide emissions $E_{\mathrm{N_2O}}$ integrate terrestrial denitrification ($F_{\mathrm{denit,N}}$), terrestrial nitrification ($R_h$), marine export production ($\mathrm{epc}_{100}$), and marine OMZ denitrification ($F_{\mathrm{denit,ocn}}$). Both gases advance via exact exponential relaxation against temperature-, ozone-, and self-feedback-dependent OH oxidation plus soil uptake ($k_{\mathrm{soil}} = 1/120\ \mathrm{yr^{-1}}$) and ozone-dependent stratospheric photolysis ($k_{\mathrm{N_2O}}$), with planetary molar-mass factors $M_{\mathrm{CH_4,eff}}$ and $M_{\mathrm{N_2O,eff}}$ (Earth baselines $2844\ \mathrm{Tg\ CH_4\ ppmv^{-1}}$ and $4966\ \mathrm{Tg\ N\ ppmv^{-1}}$) and atmospheric carbon reconciliation flux $F_{\mathrm{CH_4\to CO_2}}$:

$$
\begin{aligned}
\phi_{\mathrm{top}} &= (1 - f_{\mathrm{org},0})\phi_{\mathrm{por}} + 0.90\,f_{\mathrm{org},0}, \qquad f_{\mathrm{anox}} = \frac{1}{2}\operatorname{clamp}\!\left(\frac{w_{\mathrm{liq},0}/\phi_{\mathrm{top}} - 0.65}{0.35},\ 0,\ 1\right)^2 + \frac{1}{2} f_{\mathrm{wetland}}, \\
E_{\mathrm{CH_4}} &= 10^{-9} T_{\mathrm{yr}}\int \Big(0.045\cdot 1.3356\,R_h f_{\mathrm{anox}} + 0.006\,F_{\mathrm{fire,C}}\Big)\,dA + 20.0\ [\mathrm{Tg\ CH_4\ yr^{-1}}], \\
E_{\mathrm{N_2O}} &= 10^{-9} T_{\mathrm{yr}}\left[\int_{\mathrm{land}} \big(0.025\,F_{\mathrm{denit,N}} + 3.5\times 10^{-4} R_h\big)\,dA + \int_{\mathrm{ocn}} \big(3.5\times 10^{-4}\cdot 0.012011\,\mathrm{epc}_{100} + 0.030\cdot 0.014007\,F_{\mathrm{denit,ocn}}\big)\,dA\right], \\
k_{\mathrm{OH}} &= \frac{1}{9.5}\,e^{0.032(\bar{T}_s - 287)}\left(\frac{300}{\overline{\mathrm{TCO}}}\right)^{0.35}\left(\frac{[\mathrm{CH}_4]}{0.80825}\right)^{-0.32}, \qquad k_{\mathrm{N_2O}} = \frac{1}{116.0}\left(\frac{300}{\overline{\mathrm{TCO}}}\right)^{0.25}, \\
[\mathrm{CH}_4]^{n+1} &= [\mathrm{CH}_4]^n + \left(\frac{E_{\mathrm{CH_4}}}{M_{\mathrm{CH_4,eff}}(k_{\mathrm{OH}} + 1/120)} - [\mathrm{CH}_4]^n\right)\Big[-\operatorname{expm1}\!\big(-(k_{\mathrm{OH}} + 1/120)\Delta t_{\mathrm{yr}}\big)\Big], \\
[\mathrm{N}_2\mathrm{O}]^{n+1} &= [\mathrm{N}_2\mathrm{O}]^n + \left(\frac{E_{\mathrm{N_2O}}}{M_{\mathrm{N_2O,eff}}\,k_{\mathrm{N_2O}}} - [\mathrm{N}_2\mathrm{O}]^n\right)\big[-\operatorname{expm1}(-k_{\mathrm{N_2O}}\Delta t_{\mathrm{yr}})\big], \\
F_{\mathrm{CH_4\to CO_2}} &= 10^{-3}\frac{12.011}{16.0425}\big(k_{\mathrm{OH}}[\mathrm{CH}_4]M_{\mathrm{CH_4,eff}} - E_{\mathrm{wetland}} - E_{\mathrm{fire}}\big)\ [\mathrm{Pg\ C\ yr^{-1}}]
\end{aligned} \tag{10.7}
$$

When `enable_silicate_weathering = true`, Walker et al. (1981) snow-free land silicate weathering $F_{w,i}$ depends on surface temperature $T_s$, liquid runoff $q_{\mathrm{runoff}}$, and atmospheric $\mathrm{CO}_2$, balancing volcanic outgassing $E_{\mathrm{volc}}$ via a linearized implicit exponential update with acceleration factor $\alpha_{\mathrm{weath}}$ and delivering $2\ \mathrm{mol\ eq / mol\ C}$ of riverine alkalinity $F_{\mathrm{Alk},i}$ to marine BGC:

$$
\begin{aligned}
F_{w,i} &= \mathbf{1}_{\mathrm{land}}(1 - f_{\mathrm{snow}})\,K_{\mathrm{base}}\,\exp\!\left(\frac{T_s - 288.15}{13.7}\right)\left(\frac{q_{\mathrm{runoff}}}{10^{-5}}\right)^{0.65}\left(\frac{[\mathrm{CO}_2]}{284.3}\right)^{0.30}, \\
k_{\mathrm{fb}} &= \frac{0.30\,F_{\mathrm{weath}}}{M_{\mathrm{ppmv,eff}}[\mathrm{CO}_2]}, \qquad \Delta[\mathrm{CO}_2] = \frac{E_{\mathrm{volc}} - F_{\mathrm{weath}}}{M_{\mathrm{ppmv,eff}}\,k_{\mathrm{fb}}}\big[-\operatorname{expm1}(-k_{\mathrm{fb}}\,\alpha_{\mathrm{weath}}\Delta t_{\mathrm{yr}})\big], \\
F_{\mathrm{Alk},i} &= \frac{2}{0.012011}\,F_{w,i}\ [\mathrm{mol\ eq\ m^{-2}\ s^{-1}}]
\end{aligned} \tag{10.8}
$$

### 10.7 Prognostic 3D Stable Water Isotopes ($\mathrm{H}_2^{18}\mathrm{O}$, $\mathrm{HDO}$, `src/aoba/water_isotopes.py`)

When `enable_water_isotopes = true`, the VSMOW-normalized heavy isotopologues $(q_n^{18}, q_n^{\mathrm{D}})$ of non-precipitating water $q_n = q_v + q_c + q_i$ are advected by SCVT FCT (ratio consistency and conservation are described at the end of this section), diagnosing per-mil delta notation $\delta_x$ [‰] and deuterium excess $d$. Liquid–vapor equilibrium fractionation follows Majoube (1971); ice–vapor equilibrium fractionation (Majoube, 1971; Merlivat & Nief, 1967) is combined with Jouzel & Merlivat (1984) supersaturation ($S_i$, slope `ISO_ICE_SUPERSAT_SLOPE = 0.0042` $\mathrm{K}^{-1}$) kinetic fractionation (diffusivity ratios $(D/D')_{18}=1.0285$, $(D/D')_{\mathrm{D}}=1.0251$) and blended linearly over $240.15\text{–}273.15\ \mathrm{K}$ ($T_{\mathrm{ice,all}} = 240.15\ \mathrm{K}$). GPU kernels apply non-negativity guards (`max(..., -1)`, `max(1 + x, 0)`) on isotopic anomalies, and when `water_flux` is absent while prognostic precipitation grows ($q_{p}^{n+1} \ge q_{p}^{n}$), newly suspended condensate enters at the current non-precipitating ratio $R_n$:

$$
\begin{aligned}
\delta_x &= (R_x - 1)\times 1000, \qquad d = \delta\mathrm{D} - 8\,\delta^{18}\mathrm{O}, \\
\ln\alpha_{\ell,18} &= \frac{1137.0}{T^2} - \frac{0.4156}{T} - 0.0020667, \qquad \ln\alpha_{\ell,\mathrm{D}} = \frac{24844.0}{T^2} - \frac{76.248}{T} + 0.052612, \\
\ln\alpha_{i,18}^{\mathrm{eq}} &= \frac{11.839}{T} - 0.028224, \qquad \ln\alpha_{i,\mathrm{D}}^{\mathrm{eq}} = \frac{16288.0}{T^2} - 0.0934
\end{aligned} \tag{10.9}
$$

Ice deposition incorporates Jouzel & Merlivat (1984) supersaturation ($S_i$) kinetic fractionation with molecular diffusivity ratios $(D/D')_{18} = 1.0285$ and $(D/D')_{\mathrm{D}} = 1.0251$, blended linearly with liquid equilibrium over the mixed-phase temperature window $240.15\text{–}273.15\ \mathrm{K}$ ($T_{\mathrm{ice,all}} = 240.15\ \mathrm{K}$). Surface ocean evaporation applies Craig & Gordon (1965) and Merlivat & Jouzel (1979) wind-dependent kinetic fractionation ($k_{18} = 0.0060$ for smooth ocean $U_{10} < 7\ \mathrm{m\ s^{-1}}$; $k_{18} = \operatorname{clamp}(0.000285\,U_{10} + 0.00082, 0.0028, 0.012)$ for rough ocean $U_{10} \ge 7\ \mathrm{m\ s^{-1}}$; $k_{\mathrm{D}} = 0.88\,k_{18}$). Terrestrial evapotranspiration combines non-fractionating canopy transpiration ($1 - f_{\mathrm{bare}}$) and Craig–Gordon bare-soil evaporation ($f_{\mathrm{bare}} = e^{-0.5\mathrm{LAI}}$, $k_{18,\mathrm{soil}} = 0.0120, k_{\mathrm{D,soil}} = 0.88\,k_{18,\mathrm{soil}}$) from precipitation-memory soil water $R_{\mathrm{soil},x}$:

$$
\begin{aligned}
S_i &= 1 + 0.0042\,\operatorname{clamp}(273.15 - T,\ 0,\ 60), \\
\alpha_{i,x} &= \alpha_{i,x}^{\mathrm{eq}}\,\frac{S_i}{1 + \alpha_{i,x}^{\mathrm{eq}}(S_i - 1)(D/D')_x}, \\
R_{\mathrm{evap,ocn},x} &= \frac{\alpha_{\ell,\mathrm{sfc},x}^{-1} - h_s R_{0,x}}{1 - h_s}(1 - k_x), \qquad h_s = \operatorname{clamp}\!\left(\frac{q_{v,0}}{0.98\,q_{\mathrm{sat}}(T_{\mathrm{ocn}}, p_s)},\ 0.05,\ 0.94\right)
\end{aligned} \tag{10.10}
$$

Ocean evaporation applies Craig & Gordon (1965) and Merlivat & Jouzel (1979) wind-speed-dependent kinetic fractionation switching from the smooth regime ($k_{18}=0.0060$ for $U_{10} < 7\ \mathrm{m\ s^{-1}}$) to the rough regime ($k_{18}=\operatorname{clamp}(0.000285\,U_{10}+0.00082, 0.0028, 0.012)$ for $U_{10} \ge 7\ \mathrm{m\ s^{-1}}$) with $k_{\mathrm{D}} = 0.88\,k_{18}$. The humidity $h_s$ is relative to saturation over seawater at the sea-surface temperature $T_{\mathrm{ocn}}$, i.e. the ratio that drives the bulk evaporation $E \propto q_{\mathrm{sat}}(T_{\mathrm{ocn}})(1 - h_s)$ (`ocean_surface_humidity`); the relative humidity of the near-surface air is used only for falling rain below cloud and for calls without the host's land budget. Terrestrial evapotranspiration is split into the sources the host evaporates (canopy water, snow, root uptake, and Craig–Gordon fractionating soil evaporation with $k_{18,\mathrm{soil}} = 0.0120$), whose ratios are prognostic, (10.19)–(10.25). Only calls without the host's land budget use a leaf-area split ($f_{\mathrm{bare}} = \exp(-0.5\,\mathrm{LAI})$). The column update is in conservative flux form. The change of water $q \equiv q_n$ across the physics is decomposed into surface evaporation $E$, net inter-layer fluxes $F$ and net condensation $C$ (distributed over the troposphere, $z < 14\ \mathrm{km}$, with weights $w_k$, $\sum_k w_k = 1$); each water flux carries the upwind ratio $R_{\mathrm{up}}$, and the resulting diagonally dominant tridiagonal system is solved implicitly without ratio clamps. Snowfall $\delta^{18}\mathrm{O}_{\mathrm{snow}}, \delta\mathrm{D}_{\mathrm{snow}}$ is accumulated mass-weighted up to $\mathrm{SWE}_{\max} = 1000\ \mathrm{kg\ m^{-2}}$:

$$
\begin{aligned}
C &= E\Delta t - \sum_k \Delta m_k, \qquad C_k = w_k C, \qquad \Delta m_k = (q_{k}^{n+1} - q_{k}^{\ast})\,\rho_{d,k}\Delta z_k, \\
F_{k-1/2} &= F_{k+1/2} + \Delta m_k + C_k, \qquad F_{\mathrm{top}} = 0, \\
m_k^{n+1}R_k^{n+1} &= m_k^{\ast}R_k^{\ast} + F_{k-1/2}R_{\mathrm{up}} - F_{k+1/2}R_{\mathrm{up}} - \alpha_{\mathrm{eff},k}\,C_k^{+}R_k^{n+1} + C_k^{-}R_{\mathrm{cond}} + \delta_{k0}\,E\Delta t\,R_{\mathrm{evap}}^{n+1} \\
&\quad + X_{k-1/2}\,(R_{k-1} - R_k)^{n+1} - X_{k+1/2}\,(R_k - R_{k+1})^{n+1}, \qquad X_{k+1/2} = \frac{\Delta t\,\rho_d K_h}{\Delta z}\,\min(q_{k},\ q_{k+1})
\end{aligned} \tag{10.11}
$$

$X$ is the two-way turbulent exchange. MYNN mixes water with the flux $c\,(q_{k} - q_{k+1})$, $c = \Delta t\,\rho_d K_h/\Delta z$; the matching isotope flux $c\,(q_{k}R_k - q_{k+1}R_{k+1})$ is exactly that net flux (already part of $F$) carrying the upwind ratio plus $c\min(q_{k}, q_{k+1})(R_k - R_{k+1})$. It moves no net water, uses the $K_h$ and water returned by the host MYNN step (`turbulent_exchange_mass`), and does not affect the meteorology.

**Where the CRM closure runs** (the trained OSSP student on all columns, i.e. the minimal configurations), $q^{n+1}$ in (10.11) is the water right after the host's turbulent mixing and $C \approx 0$: (10.11) then only evaporates and mixes. Convection, condensation and rain follow the water fluxes the closure itself computed in that step (`WATER_FLUX_PLANES`, exported without changing any host field), in terms of anomalies $X = R - 1$ and $A_k = W_k X_k$, $W_k = q_k\rho_{d,k}\Delta z_k$. The updraft mass $M_{k+1/2}$ takes a share $\omega$ from the updraft below and entrains the rest from layer $k$; the same mass sinks in the environment:

$$
\begin{aligned}
A_k &\mathrel{+}= M_{k-1/2}\,(\hat a_{k-1/2} - q_k X_k) - M_{k+1/2}\,(\tilde a_{k+1/2} - q_{k+1} X_{k+1}), \\
\tilde a_{k+1/2} &= \omega_{k+1/2}\,\hat a_{k-1/2} + (1-\omega_{k+1/2})\,q_k X_k, \qquad \hat a_{k+1/2} = \tilde a_{k+1/2} - o_{k+1/2}\,X^{\mathrm{p}}_{k+1/2}
\end{aligned} \tag{10.14}
$$

$$
X^{\mathrm{u}} = \frac{\tilde a - (\alpha-1)\,c^{\mathrm{u}}}{\tilde q + (\alpha-1)\,c^{\mathrm{u}}}, \qquad X^{\mathrm{p}} = \alpha(1+X^{\mathrm{u}}) - 1 \tag{10.15}
$$

$$
X_{v,k} = \frac{A_k - (\alpha_k-1)\,W_{c,k}}{W_{v,k} + \alpha_k W_{c,k}}, \qquad X_{c,k} = \alpha_k(1+X_{v,k}) - 1 \tag{10.16}
$$

$\tilde q$, $c^{\mathrm{u}}$ and $o$ are the total water, condensate and fallout of the updraft [kg kg⁻¹]; its condensate is in closed-system equilibrium at the updraft temperature. (10.14) is explicit and is split into enough sub-steps (at most 32) that no layer loses more than 90% of its water per sub-step. In (10.16) the layer condensate $W_c$ of the host forms in equilibrium with the remaining vapor $W_v$. The fresh fallout $w_{o,k} = q_{\mathrm{out},k}\Delta m_k + w_{\mathrm{pl},k}$ released by each layer has the mass-weighted ratio $R_{o,k}$ of its own condensate and of the updraft fallout. As in the closure, it mixes with the precipitation $q_p^{\ast}$ already suspended in the layer, whose isotopes are prognostic (`q_p_18o`, `q_p_hdo`) and transported exactly as $q_p$ itself:

$$
R^{q_p}_k = \frac{w_{o,k}\,R_{o,k} + q_{p,k}^{\ast}\,\Delta m_k\,R^{q_p,\ast}_k}{w_{o,k} + q_{p,k}^{\ast}\,\Delta m_k} \tag{10.16a}
$$

Both the part that falls, $p_{\mathrm{fall},k}$, and the part that stays, $q_{p,k}^{n+1}\Delta m_k = q_{p,k}^{\ast}\Delta m_k + w_{o,k} - p_{\mathrm{fall},k}$, have this ratio, so no ratio has to be assumed for water carried over between steps. Cloud ice settling downward across the bottom face of layer $k$ (`m_sed_i`, plane `12` of `WATER_FLUX_PLANES`) carries the mass-weighted anomaly of locally formed cloud condensate and ice arriving from above (`m_sed_i[k+1]`) conservatively into layer $k-1$, with zero flux across the surface ($k = 0$), preserving the column isotope budget identically:

$$
\begin{aligned}
A_{\mathrm{sed},k} &= F_{i,\mathrm{sed},k}\,X_{\mathrm{cld,mix},k}, \qquad X_{\mathrm{cld,mix},k} = \frac{w_{\mathrm{cld,pre},k}\,X_{c,k} + A_{\mathrm{sed},k+1}}{w_{\mathrm{cld,pre},k} + F_{i,\mathrm{sed},k+1}}, \\
w_{\mathrm{cld,stay},k} &= w_{\mathrm{cld,pre},k} + F_{i,\mathrm{sed},k+1} - F_{i,\mathrm{sed},k}
\end{aligned} \tag{10.16b}
$$

Falling precipitation then passes the layers below in turn, and the host's evaporation $e$ joins the vapor $W_v$:

$$
\begin{aligned}
p' &= p - e, \qquad f = p'/p, \qquad a = \phi\big[(1-f_{\mathrm{eq}})\,\gamma\,(1-f^{\beta}) + f_{\mathrm{eq}}\,\alpha_\ell\big], \qquad b = \phi\,(1-f_{\mathrm{eq}})\,f^{\beta} + (1-\phi), \\
R_v' &= \frac{W_v R_v + (p - p' b)\,R_p}{W_v + e + p' a}\,, \qquad R_p' = a R_v' + b R_p
\end{aligned} \tag{10.17}
$$

An evaporating drop is colder than the air. Humidity and the liquid equilibrium factor are therefore taken at the drop surface temperature $T_s$ (Stewart, 1975; Graf et al., 2019, Eqs. A18-A20), which follows from the steady heat balance of the drop with equal ventilation of heat and vapor:

$$
K\,(T - T_s) = L_v D\,\big[\rho_{\mathrm{sat}}(T_s) - \rho_v\big], \qquad h_s = \frac{\rho_v}{\rho_{\mathrm{sat}}(T_s)} \tag{10.17a}
$$

$\rho_v$ is the vapor density of the host layer before evaporation, capped at $\rho_{\mathrm{sat}}(T)$ so that $T_s = T$ in saturated air; $1 - h_s$ has a floor of $10^{-3}$, where the solution is singular. $K$ and $D$ are the conductivity of air and the diffusivity of vapor (Pruppacher and Klett, 1997). $\gamma$ and $\beta$ are those of (10.12) with $h_s$ and $\alpha_\ell(T_s)$ of the layer, and $\phi$ is the liquid share, rising from 0 to 1 over $T_{\mathrm{frz}} \pm 2\ \mathrm{K}$; ice sublimates without fractionation. $f_{\mathrm{eq}}$ spreads the empirical sub-cloud equilibration of (10.12), which keeps the humidity at air temperature, over depth, $1 - (1 - f_{\mathrm{eq,tot}})^{\Delta z_k/1.5\,\mathrm{km}}$. No height weight, re-evaporation fraction or tuning coefficient enters. The column then satisfies, to round-off,

$$
\sum_k \rho_{d,k}\Delta z_k\,\big(q_k^{x,n+1} - q_k^{x,\ast}\big) = R_{\mathrm{evap}}E\Delta t - R_{\mathrm{precip}}P\Delta t - S_p^{x} \tag{10.18}
$$

where $S_p^{x} = \sum_k \Delta m_k\,(R^{q_p}_k q_{p,k}^{n+1} - R^{q_p,\ast}_k q_{p,k}^{\ast})$ is the storage change of the isotopes in suspended precipitation.

**Elsewhere** (warm-up steps and other CRM modes) the prescribed weights $w_k$ above and the following empirical rain re-evaporation are used. Liquid rain falling through unsaturated sub-cloud air undergoes Stewart (1975) / Risi et al. (2008) partial re-evaporation ($f_{\mathrm{drop}} = 1 - f_{\mathrm{reevap}}$, $\kappa_x = (D/D')_x^{0.58}$, $P_{\mathrm{ref}} = 1.5\times 10^{-4}\ \mathrm{kg\ m^{-2}\ s^{-1}}$), diffusive isotopic equilibration $f_{\mathrm{eq}}$ toward vapor equilibrium $\alpha_{\ell,s,x} R_{\mathrm{sub},x}$. $h_s$ and $\alpha_{\ell,s,x} = \alpha_{\ell,x}(T_s)$ follow from (10.17a) with the air of the lowest layer, while $f_{\mathrm{reevap}}$ and $f_{\mathrm{eq}}$ use its humidity $h_{\mathrm{sub}}$ at air temperature; the isotopes gained by the drops are removed exactly from sub-cloud vapor ($z < 1.5\ \mathrm{km}$, vapor mass $M_{\mathrm{sub}}$):

$$
\begin{aligned}
f_{\mathrm{reevap}} &= \frac{P_{\mathrm{rain}}}{P_{\mathrm{rain}} + P_{\mathrm{snow}}}\,\operatorname{clamp}\!\left(\frac{0.35(1 - h_{\mathrm{sub}})}{1 + P_{\mathrm{rain}}/P_{\mathrm{ref}}},\ 0,\ 0.45\right), \\
\gamma_x &= \frac{\alpha_{\ell,s,x}\,h_s}{1 - \alpha_{\ell,s,x}\kappa_x(1 - h_s)}, \qquad \beta_x = \frac{1 - \alpha_{\ell,s,x}\kappa_x(1 - h_s)}{\alpha_{\ell,s,x}\kappa_x(1 - h_s)},
\end{aligned}
$$

$$
\begin{aligned}
R_{\mathrm{drop},x} &= a_x R_{\mathrm{sub},x}^{\mathrm{new}} + b_x R_{\mathrm{cond},x}, \qquad
a_x = (1 - f_{\mathrm{eq}})\gamma_x\big(1 - f_{\mathrm{drop}}^{\beta_x}\big) + f_{\mathrm{eq}}\alpha_{\ell,s,x}, \qquad b_x = (1 - f_{\mathrm{eq}})f_{\mathrm{drop}}^{\beta_x}, \\
R_{\mathrm{sub},x}^{\mathrm{new}} &= R_{\mathrm{sub},x} + \frac{P_{\mathrm{rain}}\Delta t\,\big[(1 - b_x)R_{\mathrm{cond},x} - a_x R_{\mathrm{sub},x}\big]}{M_{\mathrm{sub}} + P_{\mathrm{rain}}\Delta t\,a_x}
\end{aligned} \tag{10.12}
$$

The column isotope inventory $I = \sum_k m_k R_k$ then satisfies, to round-off, the budget below. $S$ is the storage change of suspended precipitation, whose ratio is approximated in this branch by $R_{\mathrm{cond}}$:

$$
I^{n+1} - I^{\ast} = R_{\mathrm{evap}}E\Delta t - R_{\mathrm{precip}}P\Delta t - R_{\mathrm{cond}}S, \qquad S = (E - P)\Delta t - \sum_k \Delta m_k \tag{10.13}
$$

**Land water stores.** On land, isotopes follow the host's own water budget. Eight stores carry a prognostic ratio (`x_land_18o`, `x_land_hdo`, as $R - 1$): canopy water, snow (including snow held by the canopy), the five soil layers (liquid plus ice) and the aquifer. Their water $W$ [kg m⁻²] before and after the surface step, the throughfall $T$, snowmelt $M$, soil evaporation $E_{\mathrm{soil}}$, root uptake $U_j$, liquid dew on the ground $D_{\mathrm{gnd}}$ and runoff are taken from the host (`LAND_WATER_PLANES`) without changing it. All terms below are amounts per step. Evaporation is split by source:

$$
\begin{aligned}
E_{\mathrm{can}} &= W_{\mathrm{can}}^{n} + P_{\mathrm{rain}} - T - W_{\mathrm{can}}^{n+1}, \qquad E_{\mathrm{snw}} = W_{\mathrm{snw}}^{n} + P_{\mathrm{snow}} - M - R_{\mathrm{ice}} - W_{\mathrm{snw}}^{n+1}, \\
R_{\mathrm{evap,land}}E &= R_{\mathrm{can}}E_{\mathrm{can}}^{+} + R_{\mathrm{snw}}E_{\mathrm{snw}}^{+} + \sum_j R_j U_j + R_{\mathrm{soil}}^{\mathrm{e}}E_{\mathrm{soil}} + R_{\mathrm{aq}}E_{\mathrm{oth}}^{+} - \alpha_{\mathrm{eff}}(T_s)\,R_0\,D
\end{aligned} \tag{10.19}
$$

Superscripts $+$ and $-$ are the positive part and the magnitude of the negative part, and $D$ collects all dew and frost. Intercepted water, snow and root uptake leave with the ratio of their store after mixing with the precipitation of the step. $E_{\mathrm{oth}}$ is what the host evaporates outside these stores and outside lakes, which is zero up to rounding; it carries the aquifer ratio. Lakes add their own flux (10.23). Bare ice on ice sheets evaporates with the snow ratio. Soil evaporation follows Craig & Gordon (1965) over the top layer, implicitly in the ratio of that layer ($R_1$; $m'$ is the water left in it):

$$
R_{\mathrm{soil}}^{\mathrm{e}} = \frac{a\,(m' + E_{\mathrm{soil}})\,R_1 - b\,m' R_0}{m' + a E_{\mathrm{soil}}}, \qquad a = \frac{1-k_{\mathrm{soil}}}{(1-h)\,\alpha_\ell(T_s)}, \qquad b = \frac{(1-k_{\mathrm{soil}})\,h}{1-h}, \qquad h = \operatorname{clamp}\!\left(\frac{q_{v,0}}{q_{\mathrm{sat}}(T_s,p_s)},\ 0.25,\ 0.94\right) \tag{10.20}
$$

A layer that dries out completely thus gives up exactly the isotopes it held. $R_{\mathrm{evap,land}}$ is linear in $R_0$ and enters (10.11) implicitly, so the column gains exactly what the land loses. The soil is then advanced from the water $m_j$ left after evaporation and uptake. The downward flux $G_j$ below layer $j$ follows from the layer budgets of the host, down to the aquifer (layer 6, drained by $R_{\mathrm{sub}}$), and carries the ratio of the layer it leaves:

$$
\begin{aligned}
G_0 &= T + M + D_{\mathrm{gnd}} - R_{\mathrm{sfc}}, \qquad G_{j} = G_{j-1} - (W_j^{n+1} - m_j), \\
W_j^{n+1}R_j^{n+1} &= m_j R_j^{\ast} + G_{j-1}^{+}R_{j-1}^{n+1} - G_{j-1}^{-}R_{j}^{n+1} - G_j^{+}R_j^{n+1} + G_j^{-}R_{j+1}^{n+1}
\end{aligned} \tag{10.21}
$$

$R_{j-1}$ of the first layer is the ratio of the water that reaches the ground; surface runoff has the same ratio, except for saturation excess, which leaves with the ratio of the top layer. The land budget then closes to round-off:

$$
\sum_s \big(W_s R_s\big)^{n+1} - \sum_s \big(W_s R_s\big)^{n} = R_{\mathrm{precip}}P - R_{\mathrm{evap,land}}E - R_{\mathrm{runoff}}\,(R_{\mathrm{sfc}} + R_{\mathrm{sub}} + R_{\mathrm{ice}}) \tag{10.22}
$$

Precipitation enters in proportion to its amount, so drizzle that has almost completely evaporated hardly affects the soil. No coefficient is fitted. A run without stored land ratios starts every store from $\delta^{18}\mathrm{O} = 0.69\,T - 13.6$ (Dansgaard, 1964; $T$ [°C] of the deep ground, at most −4‰) and $\delta\mathrm{D} = 8\,\delta^{18}\mathrm{O} + 10$; soil below the top meter and the aquifer remember this guess for years. Calls without the host's land budget keep the approximation $R_{\mathrm{soil}} = 1 + 0.85\times 10^{-3}\,\delta_{\mathrm{precip}}$ with the leaf-area split above.

**Lakes, rivers and irrigation.** Lake water (liquid, ice and the snow on it, as one well-mixed store $W_{\mathrm{lake}}$ [kg m⁻² of the cell]) and the river channel of each cell ($S$ [kg]) carry prognostic ratios (`x_lake_18o`, `x_river_18o` and the same for HDO, as $R - 1$). Precipitation on lakes, lake evaporation, runoff, channel outflow, lake overflow and irrigation are taken from the host (`INLAND_WATER_PLANES`). Precipitation first mixes with the lake; open water then evaporates after Craig & Gordon (1965):

$$
\begin{aligned}
R_{\mathrm{lake}}^{\mathrm{e}} &= \frac{a\,(m' + E_{\mathrm{lake}})\,R_{\mathrm{lake}}^{\ast} - b\,m' R_0}{m' + a E_{\mathrm{lake}}}, \qquad R_{\mathrm{lake}}^{\ast} = R_{\mathrm{lake}}^{n} + \frac{P_{\mathrm{lake}}}{W_{\mathrm{lake}}' + E_{\mathrm{lake}}}\,(R_{\mathrm{precip}} - R_{\mathrm{lake}}^{n})
\end{aligned} \tag{10.23}
$$

$m' = W_{\mathrm{lake}}'$ is the lake water after the surface step. $a$ and $b$ are those of (10.20), with the open-water kinetic factor $k_{18}(U_{10})$ of the ocean and with $\alpha_\ell$ and $h$ (limited to 0.05–0.94) at the lake surface temperature. An ice-covered lake sublimates without fractionation; dew and frost form in equilibrium. The flux is linear in $R_0$ and enters (10.11) implicitly like that of the land. Runoff $L$ has the ratio of the land runoff in (10.22). In cells with a lake basin it enters the lake together with the rivers from upstream, elsewhere the channel ($L_{\mathrm{ch}}$). The channel outflow $O$ leaves after local runoff has mixed in, and lake overflow $Q_{\mathrm{spill}}$ after all inflow has:

$$
R_{\mathrm{riv}}^{\ast} = \frac{S^{n}R_{\mathrm{riv}}^{n} + L_{\mathrm{ch}}R_{\mathrm{runoff}}}{S^{n} + L_{\mathrm{ch}}}, \qquad
S^{n+1}R_{\mathrm{riv}}^{n+1} = (S^{n} + L_{\mathrm{ch}} - O)\,R_{\mathrm{riv}}^{\ast} + \sum_{\mathrm{up}} O_{\mathrm{up}}R_{\mathrm{riv,up}}^{\ast} + Q_{\mathrm{spill}}R_{\mathrm{lake}}^{n+1} \tag{10.24}
$$

Rivers from upstream enter the channel only outside basins. Irrigation $I$ is drawn from $S^{n+1}$ and mixes river water into the two top soil layers. The global budget closes to round-off:

$$
\sum_{\mathrm{cells}}\Delta\big(W_{\mathrm{lake}}R_{\mathrm{lake}} + S R_{\mathrm{riv}}\big) = \sum_{\mathrm{cells}}\big(R_{\mathrm{precip}}P_{\mathrm{lake}} - R_{\mathrm{lake}}^{\mathrm{e}}E_{\mathrm{lake}} + R_{\mathrm{runoff}}L\big) - \sum_{\mathrm{sea}} R_{\mathrm{riv}}O_{\mathrm{up}} - \sum_{\mathrm{cells}} R_{\mathrm{riv}}I \tag{10.25}
$$

The change of a deep lake in one step is below the spacing of its single-precision ratio, so lake ratios use compensated summation. Both stores start from the initial guess of the land stores; a large lake remembers it for its turnover time. Ice runoff and calving go to the sea directly and are not routed. At sea `x_river` holds the ratio of the river inflow; seawater does not respond to it ($R = 1$).

Isotopes are carried for vapor and cloud together. Transporting vapor alone and giving cloud the equilibrium value of whatever vapor it meets is not conservative: cloud advected between cells is relabelled every step, which in cold cloudy layers multiplies the ratio by a fractionation factor again and again. A companion $q_n^{\ast}$ is carried with the same FCT, eddy mixing and sixth-order filter as the isotopes and provides both $R^{\ast} = q_n^{x}/q_n^{\ast}$ and the initial state of the column update. Ocean and soil evaporation see $R$ of the lowest layer's total water, which differs from that of vapor only in fog. The water that the sixth-order filter of $q_n$ moves between cells takes along the isotopes of the cell it leaves; otherwise the column update would take it for condensation or re-evaporation and enrich columns that keep gaining water without bound. Spurious ratio extrema produced by the FCT limiters next to sharp humidity contrasts are limited to the pre-transport range over the cell, its neighbors and the adjacent layers, and the excess is returned to the same column conservatively (CAAS; Bradley et al., 2019). If a column lacks that capacity its ratios are scaled as a whole, and rain likewise removes isotopes from sub-cloud layers in proportion to their ratios, so ratios stay positive. See `limit_tracer_ratio_caas` and `mix_scalars_like_qn` (`src/aoba/scvt_dynamics.py`); closure is verified by `tests/test_water_isotope_budget.py`. Seawater is fixed at $R = 1$. The isotopes of suspended precipitation are transported with $q_p$ and bounded in the same way. Because $q_p$ is sparse, a column cannot always take up the clipped mass within the bounds; the remainder is then exchanged with the vapor and cloud of the same column, so the ratios stay bounded and every column still conserves its isotopes.

Host chemistry that changes water after the water fluxes, stratospheric $\mathrm{CH_4}$ oxidation and mesospheric Lyman-$\alpha$ photolysis (Sec. 10.2), is passed on as $\Delta q_{\mathrm{chem}}$. The column update of this section runs on $q_n - \Delta q_{\mathrm{chem}}$, and chemistry follows. Water that chemistry removes leaves with the ratio of its layer; water it makes carries the ratio of methane-derived water, the hydrogen of tropospheric $\mathrm{CH_4}$ ($\delta\mathrm{D} = -86$ permil; Quay et al., 1999) and the oxygen of atmospheric $\mathrm{O_2}$ ($\delta^{18}\mathrm{O} = +23.5$ permil; Kroopnick & Craig, 1972). This is an approximation: fractionation in the chemistry itself is ignored. Without this step a loss would leave as water of $R = 1$, and mesospheric ratios, which ice clouds keep depleting, would fall without bound:

$$
q^{x,\mathrm{new}} = \min(q^{\ast}, q^{\mathrm{new}})\,R^{\ast} + \max(q^{\mathrm{new}} - q^{\ast}, 0)\,R_{\mathrm{CH_4}}, \qquad q^{\ast} = q_n - \Delta q_{\mathrm{chem}} \tag{10.26}
$$

**Sea ice.** The host evaporates an ocean cell as $E = (1 - f_{\mathrm{ice}})E_{\mathrm{ow}} + f_{\mathrm{ice}}E_{\mathrm{si}}$, and sublimation on the ice draws first on the snow on it and then on the ice. The surface step passes on this split (`subl_seaice_snow`, `subl_seaice_bare`, `frost_seaice` of `LAND_WATER_PLANES`). The isotope flux of the cell is

$$
R_{\mathrm{evap}}E = R^{\mathrm{e}}_{\mathrm{ow}}\big(E - E_{\mathrm{sn}} - E_{\mathrm{bi}} + D_{\mathrm{si}}\big) + R_{\mathrm{sn}}E_{\mathrm{sn}} + \alpha_{\mathrm{si}}E_{\mathrm{bi}} - \alpha_i(T_{\mathrm{si}})\,R_0 D_{\mathrm{si}} \tag{10.27}
$$

The open water evaporates from seawater after Craig & Gordon (1965), (10.20), with $\alpha_\ell$ at the sea-surface temperature rather than the radiative temperature of the whole cell. Snow and ice sublimate without fractionation. Snow on sea ice is not a prognostic store here, because the host also moves it with the drifting ice; it gets $R_{\mathrm{sn}}$ of the snowfall archive of the cell. Ice frozen from seawater is enriched by the ice–water equilibrium, $\alpha_{\mathrm{si}} - 1 = 2.91$ permil for $^{18}\mathrm{O}$ and $21.2$ permil for D (Lehmann & Siegenthaler, 1991). Frost $D_{\mathrm{si}}$ forms in equilibrium with the vapor at the frost-weighted ice temperature, and the sea does not keep what the ice exchanges. The flux is linear in $R_0$ and enters (10.11) like that of the land.

For comparison with observed precipitation, `monthly.zarr` holds precipitation-weighted means $\overline{\delta} = \sum P\delta / \sum P$ summed over every step (`d18o_precip_pw_permil`, `dd_precip_pw_permil`, `dexcess_precip_pw_permil`; NaN where no precipitation fell) and their weight `precip_iso_mm_day`. Combine months with `precip_iso_mm_day` times the month length as the weight. River and lake water are written as `d18o_river_permil` and `dd_river_permil` (weighted by `river_discharge_m3s`) and `d18o_lake_permil` and `dd_lake_permil`. The older `d18o_precip_permil` is weighted only over the few output samples per day (a plain mean where $P < 0.05\ \mathrm{mm\ day^{-1}}$); use the fields above for comparison with observations.

---

## 11. Dynamic Ice-Sheet Model, Milankovitch Orbital Evolution & General Planetary Presets

### 11.1 Glen ($n=3$) SIA Ice Sheet, Glacial Isostasy & Conservative Vertical Remapping (`src/aoba/icesheet.py`)

When `enable_dynamic_icesheet = true`, annual surface mass balance $\overline{\mathrm{SMB}}_{\mathrm{yr}}$ is exponentially smoothed ($\tau_{\mathrm{EMA}} = 5\ \mathrm{yr}$) and integrated over accelerated ice-sheet time $\Delta t_{\mathrm{ice}} = \alpha_{\mathrm{acc}}\Delta t_{\mathrm{clim}}$ (default $\alpha_{\mathrm{acc}} = 100$) via an upwind finite-volume Shallow Ice Approximation (SIA) with Glen's flow law ($n=3$, $A_{\mathrm{Glen}} = 10^{-16}\ \mathrm{Pa^{-3}\ yr^{-1}}$; Mahaffy, 1976; Bueler et al., 2005) over $n_{\mathrm{sub}}$ stability-limited sub-cycles, conserving mass during marine and over-thickness ($H > 6000\ \mathrm{m}$) calving (`calved_mass_kgm2`):

$$
\begin{aligned}
\alpha_{\mathrm{EMA}} &= 1 - e^{-\Delta t_{\mathrm{clim,yr}}/\tau_{\mathrm{EMA}}}, \qquad \mathrm{SMB}_{\mathrm{EMA}}^{n+1} = (1 - \alpha_{\mathrm{EMA}})\,\mathrm{SMB}_{\mathrm{EMA}}^n + \alpha_{\mathrm{EMA}}\,\overline{\mathrm{SMB}}_{\mathrm{yr}}, \\
\Gamma_{\mathrm{SIA}} &= \frac{2}{5}\,A_{\mathrm{Glen}}(\rho_i g)^3, \qquad n_{\mathrm{sub}} = \operatorname{clamp}\!\left(\left\lceil \frac{\Delta t_{\mathrm{ice}} D_{\max}}{0.12\,\Delta x_{\min}^2}\right\rceil,\ 1,\ 256\right), \qquad D_{\mathrm{cap}} = \frac{0.12\,\Delta x_{\min}^2}{\Delta t_{\mathrm{sub}}}, \\
D_e &= \min\!\left(\Gamma_{\mathrm{SIA}} H_{\mathrm{up},e}^5 \left(\frac{s_{c_1}-s_{c_0}}{d_{c,e}}\right)^2,\ D_{\mathrm{cap}}\right), \qquad H^{m+1} = \operatorname{clamp}\!\Big(H^m + \Delta t_{\mathrm{sub}}\big(\nabla_{\mathrm{SCVT}}\cdot(D_e\nabla s) + b_{\mathrm{ice}}\big),\ 0,\ 6000\Big)
\end{aligned} \tag{11.1}
$$

Subglacial bedrock elevation $b$ relaxes exponentially ($\tau_{\mathrm{iso}} = 1000\ \mathrm{yr}$) toward local isostatic equilibrium $b_{\mathrm{eq}}$ with mantle density $\rho_m = 3300\ \mathrm{kg\ m^{-3}}$ (Pollard & DeConto, 2012):

$$
\begin{aligned}
b_{\mathrm{eq}} &= b_0 - \frac{\rho_i}{\rho_m}\,H, \\
b^{n+1} &= b^n + \left(1 - e^{-\Delta t_{\mathrm{ice,yr}}/\tau_{\mathrm{iso}}}\right)(b_{\mathrm{eq}} - b^n)
\end{aligned} \tag{11.2}
$$

Crossing the threshold $H_{\mathrm{thr}} = 5.0\ \mathrm{m}$ transitions surface type between `SURF_LAND` and `SURF_ICESHEET`. Surface topography $z_s$ is filtered via a two-pass Klemp (2011) conservative neighbor Laplacian smoother $z_s^{(p+1)} = 0.75\,z_s^{(p)} + 0.25\,\overline{z}_{s,\mathrm{nb}}^{(p)}$ on non-ocean cells. Whenever smoothed surface elevation changes exceed $0.05\ \mathrm{m}$, `remap_atmosphere_and_crm_vertical` rebuilds the STF vertical coordinate and conservatively remaps dry density $\rho_d$ and thermodynamic scalars $\psi \in \{\theta_m, q_n, q_p, q_v, q_c, q_i\}$ across both the host atmosphere and active/sparse CRM pools using the exact piecewise-constant finite-volume cell-overlap matrix $\mathrm{ov}_{j,k}$ (`_remap_thermo_state`), applying hydrostatic isentropic downward extrapolation where deglaciation exposes lower altitudes while vertically interpolating winds (`u_edge` and tangent-reprojected A–C `u_xyz`), 6-class hydrometeors, 5-species lightning space charge, aerosols, and trace gases:

$$
\begin{aligned}
\mathrm{ov}_{j,k} &= \max\!\big(0,\ \min(z_{w,j+1}^{\mathrm{new}}, z_{w,k+1}^{\mathrm{old}}) - \max(z_{w,j}^{\mathrm{new}}, z_{w,k}^{\mathrm{old}})\big), \qquad w_{\mathrm{ov},j,k} = \frac{\mathrm{ov}_{j,k}}{\sum_m \mathrm{ov}_{j,m}}, \\
\psi_j^{\mathrm{new}} &= \frac{\sum_k w_{\mathrm{ov},j,k}\rho_{d,k}^{\mathrm{old}}\psi_k^{\mathrm{old}}}{\sum_k w_{\mathrm{ov},j,k}\rho_{d,k}^{\mathrm{old}}}, \qquad f_{\mathrm{cov},j} = \operatorname{clamp}\!\left(\frac{\sum_k \mathrm{ov}_{j,k}}{\Delta z_j^{\mathrm{new}}},\ 0,\ 1\right), \\
p_{\mathrm{extrap},j} &= p_0\left[1 - \frac{g(z_{\mathrm{new},j} - z_{\mathrm{old},0})}{c_{pd}\theta_{m,0}\Pi_0}\right]^{1/\kappa_d}, \qquad \rho_{\mathrm{extrap},j} = \frac{p_{\mathrm{extrap},j}}{R_d\psi_{\theta_m,j}^{\mathrm{new}}\Pi_{\mathrm{extrap},j}}, \\
\rho_{d,j}^{\mathrm{new}} &= f_{\mathrm{cov},j}\sum_k w_{\mathrm{ov},j,k}\rho_{d,k}^{\mathrm{old}} + (1 - f_{\mathrm{cov},j})\rho_{\mathrm{extrap},j}
\end{aligned} \tag{11.3}
$$

Sub-ice-shelf cavity basal melting (`PICO`) and 10-class prognostic iceberg thermodynamics coupled to coastal ocean freshwater and heat fluxes are documented in [`docs/formulation_hesm.md`](formulation_hesm.md) Section H.15.

### 11.2 Analytic Milankovitch Orbital Evolution (`src/aoba/planetary_geochem.py`)

When `enable_milankovitch_orbit = true`, eccentricity $e(t)$ (clamped to $[0.0005, 0.065]$), obliquity $\varepsilon(t)$ (clamped to $[21.8^\circ, 24.8^\circ]$), and longitude of perihelion $\varpi(t)$ evolve continuously from J2000 epoch $t_{\mathrm{kyr}} = t_{\mathrm{kyr,start}} + \alpha_{\mathrm{orb}} t_{\mathrm{sim,yr}}/1000\ [\mathrm{kyr}]$ (with $t_{1950} = 1000\,t_{\mathrm{kyr}} + 50\ \mathrm{yr}$ relative to 1950.0 CE and general precession $\psi_0 = 50.439273''\ \mathrm{yr}^{-1}, \zeta = 3.392506^\circ$) via the 19-term eccentricity and 15-term obliquity harmonic series of Berger (1978, Tables 2 and 4):

$$
\begin{aligned}
(e\sin\tilde{\omega},\ e\cos\tilde{\omega}) &= \sum_{j=1}^{19} M_j\big(\sin(g_j t_{1950} + \beta_j),\ \cos(g_j t_{1950} + \beta_j)\big), \qquad e(t) = \sqrt{(e\sin\tilde{\omega})^2 + (e\cos\tilde{\omega})^2}, \\
\varepsilon(t) &= 23.320556^\circ + \sum_{j=1}^{15} A_j\cos(f_j t_{1950} + \delta_j), \\
\varpi(t) &= \left(\operatorname{atan2}(e\sin\tilde{\omega},\ e\cos\tilde{\omega}) + \psi_0 t_{1950} + \zeta + 180^\circ\right)\bmod 360^\circ
\end{aligned} \tag{11.4}
$$

### 11.3 General Planetary & Exoplanet Presets (`planet_preset`, `src/aoba/planetary_presets.py`)

The `[forcing] planet_preset` selector configures seven planetary and paleoclimate environments without altering the core governing equations (Table 11.1).

| `planet_preset` | Key Parameter Overrides | Surface Initial Condition | Reference |
| :--- | :--- | :--- | :--- |
| `"earth"` *(default)* | None | `Earth2014` continents, bathymetry & ice sheets | None |
| `"aquaplanet"` | `use_earth2014=false`, $\varepsilon=0^\circ, e=0$, rivers/land C/dust disabled | 100% flat ocean, $T_{\mathrm{ml}}=288\ \mathrm{K}$, zero ice | Neale & Hoskins (2000) |
| `"snowball_earth"` | $S_0=1280$, $\mathrm{CO}_2=200\ \mathrm{ppmv}$, weathering & SNICAR enabled | Ocean $T_{\mathrm{ml}}=T_{f,\mathrm{ocn}}$, $m_{\mathrm{ice}}=2750\ \mathrm{kg\ m^{-2}}$, $T_{\mathrm{ice}}=245\ \mathrm{K}$, $\mathrm{SWE}_{\mathrm{seaice}}=80\ \mathrm{kg\ m^{-2}}$; land $\mathrm{SWE}_{\mathrm{land}}=120\ \mathrm{kg\ m^{-2}}$, $T_{\mathrm{soil}}=T_{\mathrm{canopy}}=245\ \mathrm{K}$ | Pierrehumbert et al. (2011) |
| `"tidally_locked"` | `enable_tidal_lock=true`, $P_{\mathrm{rot}}=10\ \mathrm{d}$, $\varepsilon=e=0$, diurnal off | 100% flat ocean, $T_{\mathrm{ml}}=288\ \mathrm{K}$ | Yang et al. (2013) |
| `"trappist1e"` | `enable_tidal_lock=true`, $S_0=900$, $P_{\mathrm{rot}}=6.101\ \mathrm{d}$, $\mathrm{CO}_2=1000\ \mathrm{ppmv}$, diurnal/rivers/land C/dust disabled | 100% flat ocean, $T_{\mathrm{ml}}=288\ \mathrm{K}$ | Turbet et al. (2018); Fauchez et al. (2020) |
| `"mars_like"` | $S_0=589$, $g=3.711\ \mathrm{m\ s^{-2}}$, $R_p=3389.5\ \mathrm{km}$, $p_{\mathrm{ref}}=610\ \mathrm{Pa}$, $\Omega=7.0882\times 10^{-5}$, $\varepsilon=25.19^\circ$, $e=0.0934$, $X_{\mathrm{O_2}}=0.0013$, $\mathrm{CO}_2=4\%$, ocean BGC/rivers/land C disabled | 100% dry bare land ($\sigma_{\mathrm{topo}}=150\ \mathrm{m}, T=218\ \mathrm{K}, w_\ell=0.005, \mathrm{LAI}=0$) | None |
| `"pangaea"` | `use_earth2014=false`, $S_0=1333$, $\mathrm{CO}_2=1137.2\ \mathrm{ppmv}$ | 6-arc-min 250 Ma Permo-Triassic PaleoDEM, $T_{\mathrm{ml}}+3\ \mathrm{K}$ clamped $[274.5, 304.0]\ \mathrm{K}$, zero ice/snow, uniform pioneer land ($\mathrm{LAI}=0.35, h_c=2.0\ \mathrm{m}, f_{\mathrm{evg}}=0.5, f_{\mathrm{C4}}=0.2$) | Scotese & Wright (2018) |

When `enable_tidal_lock = true`, the solar zenith cosine takes a stationary distribution centered at substellar longitude $\lambda_{\mathrm{sub}}$ (`substellar_lon_deg`):

$$
\mu_0(\phi, \lambda) = \max\!\big(0,\ \cos\phi\cos(\lambda - \lambda_{\mathrm{sub}})\big), \qquad S_{\mathrm{TOA}} = S_0 \tag{11.5}
$$

---

## 12. Centralized 580-Parameter TOML Registry (581 Entries), Diagnostics (Köppen–Geiger / CMIP7 / COSP2), Zarr v3 & AOBA Studio

### 12.1 Single TOML Registry, Fused GPU Kernels & Native Zarr v3 I/O

All 25 sections and 580 unique global parameters (581 total TOML section entries, with `days_per_year` appearing in `[constants]` and as an override in `[output]`) are centralized in [`config/aoba_default.toml`](../config/aoba_default.toml) (`src/aoba/params.py`), with 100% bilingual physical documentation across all 580 unique keys maintained in [`src/aoba/param_docs.py`](../src/aoba/param_docs.py) and 13 experiment presets in `config/presets/` (plus 9 modes in `config/modes/` and 28 experiments in `config/experiments/`) spanning 79 Python modules in `src/aoba/` (Table 12.1). Hardware-portable `float32` execution (`cuda` $\to$ `mps` $\to$ `cpu` via `src/aoba/runtime.py`, including optional asynchronous two-GPU `ocean_device` execution) compiles 261 single-source fused Metal kernels across five files (`kernels.py`: 28, `kernels_ac_grid.py`: 39, `kernels_esm.py`: 18, `kernels_extra.py`: 81, `kernels_physics.py`: 95) automatically to native CUDA C++17 via `kernels_cuda.py` alongside Super-Block CUDA Graph capture/replay with zero mid-step CPU–GPU synchronizations. All native model outputs (`src/aoba/io_zarr.py`) use CF-1.11 / UGRID-1.0 Zarr v3 (`mesh.zarr`, `monthly.zarr`, `snapshots.zarr`, and optionally `cmip7_monthly.zarr` / `cmip7_fx.zarr`), alongside `daily_global.csv` and atomic checkpoints `restart.pt` / `restart_mid.pt` (supporting cross-grid spherical and conservative vertical remapping plus `--reset-ossp`).

| TOML Section | Keys | Scope |
| :--- | ---: | :--- |
| `[grid]` | 29 | SCVT `glevel`, `domain_mode`, `atmos_grid_mode`, vertical `nz`/`z_top`, CRM `(nx, ny, dx)`, time steps, chunking |
| `[forcing]` | 164 | All selectable schemes (`rad_scheme`, `microphysics_scheme`, `lightning_scheme`, `ocean_mode`, `o3_mode`, `co2_mode`, `ghg_mode`, `solar_mode`, `volcanic_mode`, `planet_preset`), two-GPU `ocean_device`, convective CMT, CMIP metadata, LULCC/anthropogenic forcing, OSSP distillation, orbit, calendar, ESM/HESM switches |
| `[icesheet]` | 6 | Dynamic SIA ice-sheet switch, EMA timescale, acceleration factor, isostasy timescale |
| `[socioecon]` | 16 | Endogenous nation partitioning, demographic/migration, economic, trade, and governance parameters |
| `[output]` | 34 | Zarr v3 cadence/splitting, CSV, mid-run checkpoints, CMIP7/COSP2 output |
| `[constants]` | 26 | Planetary radius, gravity, gas constants, latent heats, ocean/ice constants |
| `[radiation]` | 10 | Band fractions, PAR conversion, analytic ozone coefficients |
| `[microphysics]` | 43 | Hydrometeor densities, intercepts, fall-speed relations, CCN/INP scales |
| `[turbulence]` | 13 | MYNN 2.5 closure constants, De Ridder RSL parameters, air viscosity |
| `[surface]` | 25 | Soil thermal/hydrological constants, canopy interception, snow/ice albedos, emissivities |
| `[biosphere]` | 41 | $\mathrm{C}_3/\mathrm{C}_4$ EEO photosynthesis, activation energies, LAI costs, phenology |
| `[ocean_ekman]` | 27 | 1.5-layer ocean constants and 3D OGCM GM90/Redi/KPP/tidal/shortwave constants |
| `[orography]` | 3 | Lott–Miller blocking height, wake drag, and mountain-wave amplitude coefficients |
| `[gravity_wave]` | 14 | Frontal and convective non-orographic gravity-wave spectrum constants |
| `[icesheet_physics]` | 5 | Ice/mantle densities, Glen $A$, mask threshold, maximum ice thickness |
| `[dust]` | 15 | Mineral dust threshold friction velocities, emission scaling, optical/scavenging constants |
| `[aerosols]` | 18 | Sea-salt, sulfate, BC/OC settling, dry deposition, `rainout_l_cloud_mode`, MAM4 aging, and optical coefficients |
| `[land_carbon]` | 19 | Terrestrial allocation, turnover rates, soil microbe/P cycling, and wildfire fuel constants |
| `[ocean_bgc]` | 19 | FlexPFT marine BGC growth, $\mathrm{O}_2$ suboxic threshold, nitrogen fixation, calcification, and fish parameters |
| `[ozone_chemistry]` | 11 | Photochemical $\mathrm{O}_3$ production/loss scales and tropospheric $\mathrm{HO}_2$ sink |
| `[lakes]` | 6 | Dynamic lake FLake thermodynamics, depth/area caps, and snow/ice thermal constants |
| `[lightning]` | 11 | Non-inductive charging and $\mathrm{LNO}_x$ yield constants |
| `[mesosphere]` | 6 | High-top non-LTE $\mathrm{CO}_2$, UV heating, and molecular diffusion thresholds |
| `[water_isotopes]` | 8 | Heavy water isotopologue equilibrium/kinetic fractionation parameters |
| `[ossp]` | 3 | Online surrogate superparameterization controller and distillation parameters |

### 12.2 30-Class Köppen–Geiger Climate Classification & CMIP7 ESM-BCV Diagnostics (`src/aoba/koppen.py`, `src/aoba/cmip7_diag.py`)

Autonomous 30-class Köppen–Geiger classification (`classify_koppen_geiger`; Beck et al., 2018, 2023, Table 1) evaluates monthly mean surface air temperature $T_m\ [^\circ\mathrm{C}]$ and normalized monthly precipitation $P_m\ [\mathrm{mm}]$ (scaled to uniform mean month length $N_{\mathrm{yr}}/12$ from accumulated days $N_{\mathrm{days,accum},m}$). High-sun summer ($P_{\mathrm{sum}}$) and winter ($P_{\mathrm{win}}$) half-year totals are hemisphere-aware (April–September vs. October–March in the Northern Hemisphere, reversed in the Southern Hemisphere), yielding the annual aridity threshold $P_{\mathrm{th}}$:

$$
\begin{aligned}
P_m &= P_{m,\mathrm{accum}}\frac{N_{\mathrm{yr}}/12}{N_{\mathrm{days,accum},m}}, \qquad T_{\mathrm{ann}} = \frac{1}{12}\sum_{m=1}^{12} T_m, \qquad T_{\mathrm{hot}} = \max_m T_m, \qquad T_{\mathrm{cold}} = \min_m T_m, \\
N_{\ge 10} &= \sum_{m=1}^{12} \mathbf{1}_{T_m > 10}, \qquad P_{\mathrm{ann}} = \sum_{m=1}^{12} P_m, \qquad P_{\mathrm{dry}} = \min_m P_m, \\
P_{\mathrm{th}} &= \begin{cases} 2 T_{\mathrm{ann}}, & P_{\mathrm{win}} \ge 0.70\,P_{\mathrm{ann}}, \\ 2 T_{\mathrm{ann}} + 28, & P_{\mathrm{sum}} \ge 0.70\,P_{\mathrm{ann}}, \\ 2 T_{\mathrm{ann}} + 14, & \text{otherwise} \end{cases}
\end{aligned} \tag{12.1}
$$

Using half-year extrema $(P_{\mathrm{sdry}}, P_{\mathrm{swet}}, P_{\mathrm{wdry}}, P_{\mathrm{wwet}})$, the 30 climate codes (`1=Af` to `30=EF`) and five major groups are assigned in the precedence order Polar (`E`) $\to$ Arid (`B`) $\to$ Tropical (`A`) $\to$ Temperate (`C`) $\to$ Cold (`D`), resolving simultaneous dry-summer (`s`) and dry-winter (`w`) matches by comparing $P_{\mathrm{win}}$ against $P_{\mathrm{sum}}$:

$$
\begin{aligned}
\text{Group } E &\ (T_{\mathrm{hot}} < 10^\circ\mathrm{C}): \quad \mathrm{EF}\ (T_{\mathrm{hot}} < 0^\circ\mathrm{C}), \quad \mathrm{ET}\ (T_{\mathrm{hot}} \ge 0^\circ\mathrm{C}), \\
\text{Group } B &\ (\neg E \land [P_{\mathrm{ann}} < 10 P_{\mathrm{th}} \lor P_{\mathrm{ann}} < 10^{-3}]): \quad \mathrm{BW}\ (P_{\mathrm{ann}} < 5 P_{\mathrm{th}} \lor P_{\mathrm{ann}} < 10^{-3})\ \text{vs.}\ \mathrm{BS},\quad h\ (T_{\mathrm{ann}} \ge 18^\circ\mathrm{C})\ \text{vs.}\ k, \\
\text{Group } A &\ (\neg E \land \neg B \land T_{\mathrm{cold}} \ge 18^\circ\mathrm{C}): \quad \mathrm{Af}\ (P_{\mathrm{dry}} \ge 60),\quad \mathrm{Am}\ (P_{\mathrm{dry}} \ge 100 - P_{\mathrm{ann}}/25),\quad \mathrm{Aw}\ (\text{otherwise}), \\
\text{Group } C/D &\ (\neg E \land \neg B \land \neg A): \quad C\ (0 < T_{\mathrm{cold}} < 18^\circ\mathrm{C})\ \text{vs.}\ D\ (T_{\mathrm{cold}} \le 0^\circ\mathrm{C}), \\
&\quad s:\ (P_{\mathrm{sdry}} < 40 \land P_{\mathrm{sdry}} < P_{\mathrm{wwet}}/3) \land \big(\neg(P_{\mathrm{wdry}} < P_{\mathrm{swet}}/10) \lor P_{\mathrm{win}} > P_{\mathrm{sum}}\big), \\
&\quad w:\ (P_{\mathrm{wdry}} < P_{\mathrm{swet}}/10) \land \neg s, \qquad f:\ \neg s \land \neg w, \\
&\quad a:\ (T_{\mathrm{hot}} \ge 22^\circ\mathrm{C}), \quad b:\ (\neg a \land N_{\ge 10} \ge 4), \quad d:\ (\text{in } D \land \neg a \land \neg b \land T_{\mathrm{cold}} < -38^\circ\mathrm{C}), \quad c:\ (\text{otherwise})
\end{aligned} \tag{12.2}
$$

When `cmip7_output_enabled = true`, `src/aoba/cmip7_diag.py` exports 123 CMIP7 Data Request v1.2 ESM-BCV variables (`CMIP7_META`, plus six time-invariant grid fields in `cmip7_fx.zarr`: `areacella`, `sftlf`, `sftgif`, `orog`, `deptho`, `areacello`) in CF-1.11 Zarr v3, including 10 prequential OSSP teacher–student shadow diagnostics. Sea-level pressure `psl` applies the WMO / ECMWF Shuell high-plateau virtual-temperature reduction (Trenberth et al., 1993) from surface virtual temperature $T_{v,0} = T_0(1 + \delta_v q_{v,0})$ and clamped surface elevation $z_s = \max(z_{w,0}, 0)$, while $2\ \mathrm{m}$ air temperature `tas` blends radiative skin temperature $T_{\mathrm{skin}}$ and lowest-layer temperature $T_0$:

$$
\begin{aligned}
T_{v,\mathrm{sfc}}^{(1)} &= \begin{cases} \frac{1}{2}(255.0 + T_{v,0}), & T_{v,0} < 255.0\ \mathrm{K}, \\ T_{v,0}, & T_{v,0} \ge 255.0\ \mathrm{K}, \end{cases} \qquad T_{v,\mathrm{msl}} = \min(T_{v,\mathrm{sfc}}^{(1)} + 0.0065\,z_s,\ 290.5), \\
T_{v,\mathrm{sfc}} &= \begin{cases} \frac{1}{2}(290.5 + T_{v,\mathrm{sfc}}^{(1)}), & T_{v,\mathrm{sfc}}^{(1)} > 290.5\ \mathrm{K}, \\ T_{v,\mathrm{sfc}}^{(1)}, & \text{otherwise}, \end{cases} \qquad \mathrm{psl} = p_{\mathrm{sfc}}\exp\!\left[\frac{g\,z_s}{R_d\,\max\!\big(\frac{1}{2}(T_{v,\mathrm{sfc}} + T_{v,\mathrm{msl}}),\ 180\big)}\right], \\
\mathrm{tas} &= 0.35\,T_{\mathrm{skin}} + 0.65\,T_0
\end{aligned} \tag{12.3}
$$

Standard 3D atmospheric variables (`ta`, `ua`, `va`, `wap`, `zg`, `hus`, `hur`, `cl`) are interpolated linearly in log-pressure coordinate $x = -\ln p$ onto the 19 CMIP7 pressure levels `plev19` ($1000$ to $1\ \mathrm{hPa}$) via `interp_model_to_plev19`, masking subterranean ($p_{\mathrm{tgt}} > p_{\mathrm{sfc}}$) or above-model-top ($p_{\mathrm{tgt}} < p_{N_z-1}$) points as NaN:

$$
\begin{aligned}
\psi_{\mathrm{plev19}}(p_{\mathrm{tgt}}) &= \begin{cases} (1 - w)\psi_{k_0} + w\,\psi_{k_1}, & p_{N_z-1} \le p_{\mathrm{tgt}} \le p_{\mathrm{sfc}}, \\ \mathrm{NaN}, & \text{otherwise}, \end{cases} \qquad w = \operatorname{clamp}\!\left(\frac{-\ln p_{\mathrm{tgt}} + \ln p_{k_0}}{-\ln p_{k_1} + \ln p_{k_0}},\ 0,\ 1\right), \\
\omega_{\mathrm{wap}} &= -\rho_d(1 + q_n + q_p)g\,w_c
\end{aligned} \tag{12.4}
$$

COSP-equivalent total cloud cover `clt` diagnoses CRM subcolumns exceeding total condensate path $2.0\times 10^{-3}\ \mathrm{kg\ m^{-2}}$ (optical depth $\tau \approx 0.30$; Bodas-Salcedo et al., 2011), upper $0\text{–}10\ \mathrm{cm}$ soil moisture `mrsos` combines the top two soil layers, and downward ocean heat flux `hfds` subtracts open-water snowfall and glacier calving fusion heat:

$$
\begin{aligned}
\mathrm{clt} &= 100\cdot\frac{1}{N_{\mathrm{sub}}}\sum_{s=1}^{N_{\mathrm{sub}}} \mathbf{1}_{\mathrm{LWP}_s + \mathrm{IWP}_s > 2.0\times 10^{-3}}, \\
\mathrm{mrsos} &= m_{\mathrm{soil},0} + \frac{0.05}{\Delta z_{\mathrm{soil},1}} m_{\mathrm{soil},1}, \qquad \mathrm{hfds} = F_{\mathrm{net,sfc}} - L_{f0}\big(P_{\mathrm{snow}}(1 - f_{\mathrm{ice}}) + R_{\mathrm{calve}}\big)
\end{aligned} \tag{12.5}
$$

Three-dimensional ocean fields (`thetao`, `so`, `uo`, `vo`, `wo`, `chl`, `no3`, `o2`) and meridional overturning streamfunctions (`msftmz_atl`, `msftmz_glob`) are exported on AOBA's native ocean $z$-levels (`ogcm.z_c`, default `ocean_nz = 64` stretched partial-step layers masked by `og.wet_c`). Global mean pure thermosteric sea-level change `zostoga` evaluates seawater density anomalies $\rho'$ while holding initial salinity $S_{\mathrm{init}}$ fixed to exclude halosteric drift and suppress `float32` $1025\ \mathrm{kg\ m^{-3}}$ cancellation:

$$
\mathrm{zostoga} = \frac{\sum_{k,i} h_{c,k,i}\big(\overline{\rho'_{\mathrm{init}}} - \rho'(T_{k,i}, S_{\mathrm{init},k,i}, z_k)\big)\mathbf{1}_{\mathrm{wet},k,i} A_{\mathrm{ocn},i}}{(\rho_{\mathrm{sw}} + \overline{\rho'_{\mathrm{init}}})\sum_i \mathbf{1}_{\mathrm{wet},0,i} A_{\mathrm{ocn},i}} \tag{12.6}
$$

#### 12.2.1 GPU COSP2-Compatible Satellite Simulator (`src/aoba/satellite_sim.py`)

`run_aoba_cosp2` executes vectorized CFMIP/COSP2-equivalent forward models chunked across host columns (`col_chunk = 8192`) without loops over subcolumns or histogram bins. Native 3D CRM subcolumns are strided directly when present; otherwise, deterministic quasi-Monte-Carlo maximum-random SCOPS overlap (Klein & Jakob, 1999) generates $n_{\mathrm{sub}} = 20$ mean-preserving subcolumns scaled by `cloud_sw_inhomog` $\chi \in [0.25, 1]$. Optical extinction uses $\alpha_{\ell} = 1.5\rho q_c / (\rho_\ell r_{e,\ell})$ and $\alpha_i = 1.5\rho q_i / (\rho_i r_{e,i}) + 6.5\rho q_s$.

For the CALIPSO-GOCCP 532 nm lidar simulator (Chepfer et al., 2008; Cesana & Chepfer, 2013; Guzman et al., 2017), molecular backscatter $\beta_{\mathrm{mol}} = 4.52\times 10^{-9}(p/T)\ \mathrm{m^{-1}\ sr^{-1}}$, lidar ratios $(S_{\mathrm{mol}}, S_\ell, S_i) = (8\pi/3, 18.6, 25.0)\ \mathrm{sr}$, and multiple-scattering factor $\eta = 0.70$ define the top-down attenuated scattering ratio $\mathrm{SR}_k$ and cloud/opacity detection thresholds ($\mathrm{SR} > 5$, $\tau_{\mathrm{part,eff}} < 3.0$):

$$
\begin{aligned}
\Delta\tau_{\mathrm{tot,eff},k} &= \alpha_{\mathrm{mol},k}\Delta z_k + \eta(\tau_{\ell,k} + \tau_{i,k}), \qquad \mathcal{T}(\Delta\tau) = \frac{1 - e^{-2\Delta\tau}}{2\Delta\tau}, \\
\beta'_{\mathrm{tot},k} &= (\beta_{\mathrm{mol},k} + \beta_{\ell,k} + \beta_{i,k})\,e^{-2\tau_{\mathrm{tot,eff,abv},k}}\,\mathcal{T}(\Delta\tau_{\mathrm{tot,eff},k}), \qquad \mathrm{SR}_k = \frac{\beta'_{\mathrm{tot},k}}{\beta'_{\mathrm{mol},k}}
\end{aligned} \tag{12.7}
$$

For ISCCP and MODIS $7\times 7$ cloud-top-pressure versus visible-optical-depth histograms (`clisccp`, `clmodis`; Klein & Jakob, 1999; Pincus et al., 2012) over edges $p_c \in [0, 180, 310, 440, 560, 680, 800, 1100]\ \mathrm{hPa}$ and $\tau \in [0, 0.3, 1.3, 3.6, 9.4, 23, 60, \infty)$, layer IR optical depth is $\tau_{\mathrm{IR},k} = 0.47\tau_{\ell,k} + 0.50\tau_{i,k}$. The normalized 10.5 $\mu\mathrm{m}$ Planck function $B_\lambda(T) = [\exp(1370.26 / T) - 1]^{-1}$ determines equivalent top brightness temperature $T_{\mathrm{eq}}$ for ISCCP $p_{c,\mathrm{ISCCP}}$, whereas MODIS diagnoses $p_{c,\mathrm{MODIS}}$ at cumulative $\tau_{\mathrm{vis}} \ge 1$ (or the optical centroid for thin clouds) and gates valid clouds at $\tau_{\mathrm{vis,tot}} > 0.30$:

$$
B_\lambda(T_{\mathrm{eq}}) = \sum_{k=0}^{N_z-1} e^{-\tau_{\mathrm{IR,abv},k}}\big(1 - e^{-\tau_{\mathrm{IR},k}}\big)B_\lambda(T_k) + e^{-\tau_{\mathrm{IR,tot}}}B_\lambda(T_{\mathrm{sfc}}) \tag{12.8}
$$

For the CloudSat 94 GHz radar simulator (Haynes et al., 2007), Rayleigh reflectivity with Mie roll-off ($D_{\mathrm{Mie}} = 1.4\times 10^{-3}\ \mathrm{m}$) sums over all five hydrometeor classes $h \in \{c, i, r, s, g\}$ with dielectric factor $K_h = 1.0$ (liquid) or $0.21$ (ice/snow/graupel) and two-way specific attenuation $k_{\mathrm{att},k} = 4.5\,\mathrm{LWC}_k + 12.0\,\mathrm{RWC}_k\ [\mathrm{dB\ m^{-1}}]$, classifying radar cloud cover at $Z_e > -28\ \mathrm{dBZ}$ and accumulating a $15\times 15$ (`alt15` $\in [0, 20]\ \mathrm{km}$, `dbze15` $\in [-50, 25]\ \mathrm{dBZ}$) CFAD (`cfadDbze94`):

$$
\begin{aligned}
Z_{\mathrm{lin},k} &= \sum_{h\in\{c,i,r,s,g\}} K_h\,10^{18}\,\frac{6}{\pi\rho_h}\,M_{h,k}\,D_{m,h,k}^3\,\left[1 + \left(\frac{D_{m,h,k}}{D_{\mathrm{Mie}}}\right)^{2.5}\right]^{-1}, \\
Z_{e,k}\ [\mathrm{dBZ}] &= 10\log_{10}\!\big(\max(Z_{\mathrm{lin},k}, 10^{-6})\big) - 2\sum_{j < k} k_{\mathrm{att},j}\Delta z_j
\end{aligned} \tag{12.9}
$$

where $M_{h,k} = \rho_{d,k} q_{h,k}\ [\mathrm{kg\ m^{-3}}]$ and $D_{m,h,k}\ [\mathrm{m}]$ denote hydrometeor mass content and characteristic diameter.

### 12.3 AOBA Studio Workbench (`scripts/aoba_config_gui.py`)

The local web application (`python scripts/aoba_config_gui.py --port 8765`) provides bilingual editing and dropdown selection for all 580 unique parameters (581 registry entries) and 13 experiment presets, a synthetic geostationary true-color RGB satellite globe alongside six synchronized 3D orthographic globes (spanning 17 switchable ESM diagnostics plus $850\ \mathrm{hPa}$, $250\ \mathrm{hPa}$, and ocean-current streamlines) compared against observational reference ranges (ERA5, CERES EBAF, GPCP, MODIS, NSIDC), and an embedded documentation viewer with KaTeX mathematical typesetting (automatically falling back to the built-in recursive-descent renderer offline) and inline SVG schematic diagrams.
