"""Global 1:1 Superparameterized AOBA Coupled Earth System Model Driver.

Couples all AOBA subsystems on CPU or Apple Silicon `mps` GPU using **only** minimal external
physical boundary conditions (`Earth2014` geometry/elevation, planetary rotation `Omega`,
orbital insolation `S_0`, and well-mixed `CO2` / `O2`):
1. Global SCVT Voronoi C-Grid + Charney-Phillips Nonhydrostatic RK3-HEVI Host (`scvt_dynamics.py`)
2. Lott & Miller (1997) Subgrid Orographic Drag (`orography.py`)
3. 1:1 Embedded 3D Nonhydrostatic HEVI CRM + Zalesak FCT + Smagorinsky-Lilly SGS (`crm.py`)
4. Implicit MYNN Level 2.5 PBL + Analytical Roughness Sublayer (RSL) Turbulence (`turbulence.py`)
5. SAM 1-Moment Mixed-Phase Cloud Microphysics & Sedimentation (`microphysics.py`)
6. 4-Band Two-Stream Window/Non-Window Radiative Transfer (`radiation.py`)
7. Two-Leaf Non-Rectangular-Hyperbola Smith/Scott-Smith EEO Biosphere + Prognostic LAI (`biosphere.py`)
8. 5-Layer Freeze-Thaw Permafrost Soil, Snow-Burial Albedo, & Glacier Calving (`surface.py`)
9. Zero-Q-Flux 1.5-Layer Wind-Driven Voronoi Ekman Ocean & Fractional-Lead Sea Ice (`ocean_ekman.py`)
10. Emergent 30-Class Köppen-Geiger Climate Diagnostics (`koppen.py`)

AOBA Formulation Reference: Sec. 1.1 Eqs. (1.1)-(1.4), Sec. 8.6 Eq. (8.13) & Sec. 9.5 Eq. (9.8) (Coupled Time-Stepping, SP/GCRM & Current-Relative Coupling).
"""

from __future__ import annotations

import contextlib
import copy
from dataclasses import dataclass, field, fields
import math
import os
import warnings
from pathlib import Path
from typing import Any
import torch

from aoba import constants as C
from aoba.calendar import AobaCalendar
from aoba.co2_forcing import CO2ForcingSeries, resolve_co2_series
from aoba.ozone_forcing import OzoneForcingProvider, resolve_ozone_provider
from aoba.biosphere import (
    BiosphereState,
    compute_optimal_soil_water_beta,
    update_daily_acclimation_smith,
    update_daily_lai_root_height,
)
from aoba.crm import CRMState, SPTendencies, compute_crm_curtain_azimuth, step_crm_physics_and_dynamics
from aoba.dust import (
    DUST_LEGACY_RESTART_FINE_FRAC,
    compute_dust_emission_sub,
    dust_two_mode_budget,
    step_dust_column,
    step_dust_two_mode_column,
)
from aoba.gravity_wave import compute_nonorographic_gwd
from aoba.icesheet import (
    H_ICE_THRESHOLD_M,
    IceSheetState,
    init_icesheet_state,
    remap_atmosphere_and_crm_vertical,
    step_sia_icesheet_scvt,
)
from aoba.kernels import (
    can_use_elem_metal,
    dispatch_crm_pool_reanchor_pre_metal,
    dispatch_crm_pool_sanitize_post_metal,
    dispatch_crm_student_tile_fast_nonrad_metal,
    dispatch_crm_student_tile_update_metal,
    dispatch_crm_student_w_qke_nc_ni_metal,
    dispatch_q_conv_diag_metal,
    mean_2d,
    set_crm_ws3_vertical_momentum,
    set_fp16_fast_dynamics_default,
    set_scvt_ws3_vertical_momentum,
)
from aoba.kernels_extra import set_crm_rk3_tracer_transport
from aoba.koppen import classify_koppen_geiger
from aoba.microphysics import (
    CCN_DUST_SCALE_CM3,
    CCN_LAND_BASE_CM3,
    CCN_OCEAN_BASE_CM3,
    diagnose_cloud_effective_radii,
)
from aoba.ocean_bc_grid import VALID_OCEAN_GRID_MODES, ensure_ogcm_grid_state, normalize_ocean_grid_mode
from aoba.ocean_ekman import EkmanOceanState, init_ekman_ocean_state, step_ekman_ocean_voronoi
from aoba.ocean_ogcm import OceanOGCMState, init_ogcm_state, step_ogcm_voronoi
from aoba.orography import compute_orographic_drag_lott_miller
from aoba.radiation import compute_four_band_radiation
from aoba.radiation_ckd import CH4_PREIND_PPMV, N2O_PREIND_PPMV, compute_ckd_radiation
from aoba.runtime import (
    can_use_cuda_graph,
    clear_cuda_graph_cache,
    can_use_cuda_stream_overlap,
    configure_highres_device_policy,
    get_cuda_aux_stream,
    get_obj_cuda_graph_uid,
    is_in_cuda_graph_capture_or_prep,
    maybe_cuda_compile,
    maybe_reclaim_device_cache,
    resolve_runtime_chunks,
    run_cuda_graph_cached,
)
from aoba.scvt_ac_grid import (
    VALID_ATMOS_GRID_MODES,
    add_atmos_cell_wind_increment,
    apply_molecular_viscosity_u_xyz,
    cell_winds_to_xyz,
    ensure_atmos_grid_state,
    get_atmos_cell_winds,
    normalize_atmos_grid_mode,
)
from aoba.scvt_dynamics import (
    GlobalAtmosState,
    _compute_fct_horiz_nsub,
    _compute_fct_horiz_nsub_from_u,
    apply_scvt_monotone_qn_hyper6,
    apply_scvt_storm_smagorinsky,
    fct_advect_scvt,
    fct_advect_scvt_batch,
    init_global_hydrostatic_atmosphere,
    limit_tracer_ratio_caas,
    mix_scalars_like_qn,
    resolve_scvt_dt_ac_max,
    step_scvt_rk3_hevi,
)
from aoba.scvt_mesh import (
    SCVTMesh,
    build_planar_diamond_scvt_mesh,
    build_scvt_mesh,
    project_cell_vectors_to_edges,
    reconstruct_cell_winds,
)
from aoba.surface import (
    EMISSIVITY_LAND,
    EMISSIVITY_OCEAN,
    MC_SEAICE_CRIT,
    SURF_ICESHEET,
    SURF_LAND,
    SURF_OCEAN,
    SWE_GLACIER_MAX,
    SurfaceFluxDiagnostics,
    SurfaceState,
    _kahan_add,
    compute_surface_albedos,
    init_surface_state,
    step_surface,
)
from aoba.thermodynamics import (
    diagnose_pressure_exner_thetav,
    diagnose_pressure_temperature,
    diagnose_pressure_temperature_rh,
    qsat_mixed,
)
from aoba.turbulence import TKE_MIN, compute_convective_momentum_transport, step_mynn_level25
from aoba.vertical_grid import VerticalGrid, build_vertical_grid


@dataclass
class AOBAConfig:
    """Configuration for a global 1:1 Superparameterized AOBA simulation."""

    glevel: int = 6                          # SCVT mesh level (default 6 -> 40962 cells; 5 -> 10242; 4 -> 2562)
    domain_mode: str = "global"              # "global" (icosahedral SCVT sphere) or "planar_hex" (AOBA-ARM doubly-periodic regular hexagon)
    planar_nx: int = 32                      # Hexagonal cell count along axis 1 when domain_mode="planar_hex"
    planar_ny: int = 32                      # Hexagonal cell count along axis 2 when domain_mode="planar_hex"
    planar_dx: float = 0.0                   # Hexagon spacing [m] when domain_mode="planar_hex" (<=0: auto-matched to glevel mean cell area)
    planar_lat_deg: float = 0.0              # Constant f-plane latitude [deg] when domain_mode="planar_hex"
    planar_surface: str = "ocean"            # Surface layout for domain_mode="planar_hex": "ocean", "land", "island", "urban_island", or "closed_basin"
    planar_sst_k: float = 300.0              # Initial / fixed uniform SST [K] for planar_hex or ocean_mode="fixed_sst"
    planar_beta_plane: bool = False          # Enable midlatitude beta-plane Coriolis (f = f0 + beta*y) for planar_hex
    planar_ocean_depth_m: float = 4000.0     # Uniform ocean floor depth [m] for planar_hex ocean/island/closed_basin
    atmos_grid_mode: str = "ac"              # Host horizontal velocity staggering: "ac" (Helmholtz-coupled A-C grid, default), "c" (Voronoi C-grid), or "a" (3D Cartesian A-grid)
    nz: int = 64                             # Shared Charney-Phillips vertical levels (troposphere through mesosphere)
    z_top: float = 90000.0                   # Model top height [m] (~0.002 hPa mesopause; 48000 m for stratopause mode)
    dz_min: float = 60.0                     # Lowest layer thickness [m]
    z_sponge_base: float = 72000.0           # Rayleigh sponge base height [m] (upper mesosphere 72-90 km)
    tau_sponge_min: float = 1800.0           # Minimum sponge damping timescale [s]
    terrain_scale_exp: float = 1.5           # Klemp STF attenuation exponent p [-]
    h_ml_ocean: float = 10.0                 # Ocean mixed-layer depth / OGCM reference surface layer thickness [m]
    ocean_mode: str = "ogcm_3d"              # Ocean model: "ogcm_3d" (coupled 3D OGCM), "ekman_sw" (1.5-layer SW), "prescribed_sst" (AGCM), or "ogcm_only" (standalone OGCM)
    ocean_grid_mode: str = "bc"              # 3D OGCM horizontal velocity staggering: "bc" (Helmholtz-coupled B-C grid, default), "c" (Voronoi C-grid), or "b" (dual-vertex B-grid)
    ocean_glevel: int = 7                    # Independent ocean SCVT glevel (default 7 -> 163842 cells; 0 = share host glevel)
    ocean_device: str = "same"               # Device for ocean_mode="ogcm_3d": "same", "auto" (2nd CUDA GPU when >=2 GPUs exist), "cuda:1", "cuda:0", or "cpu"
    ocean_nz: int = 64                       # Vertical z-levels when ocean_mode="ogcm_3d" (0..6000 m, 2 m top)
    ocean_stride: int = 6                    # Conservative async 3D OGCM coupling interval [host steps] (default 6 -> dt_ocn=4320s; 1=every step)
    ocean_bgc_stride: int = 2                # Exact z*-conservative FlexPFT marine BGC sub-stepping stride [OGCM steps] (1=every OGCM step, 2=every 2nd)
    enable_seaice_drift: bool = True         # Enable dynamic wind/current sea-ice drift in 3D OGCM mode
    enable_ocean_bgc: bool = True            # FlexPFT marine biogeochemistry & OMIP/mocsy 2.0 carbonate chemistry
    enable_river_routing: bool = True        # Map-free Priority-Flood Voronoi river routing
    enable_land_carbon: bool = True          # Map-free terrestrial carbon cycle, permafrost soil C, & SPITFIRE wildfire
    enable_land_nitrogen: bool = True        # Stocker & Prentice (2024) CN-model & FUN/Houlton BNF nitrogen cycle
    enable_lightning: bool = True            # Map-free CRM non-inductive charging lightning & LNOx deposition
    lightning_scheme: str = "explicit_bulk"  # "diagnostic" (McCaul 2009 proxy) or "explicit_bulk" (SCALE-LT 5-species charge + Poisson + breakdown)
    enable_red_sprites: bool = True          # First-principles mesospheric red sprite & sprite-halo TLE model (Pasko 1997; Luque & GV 2012; Sentman 2008)
    enable_fire_veg_feedback: bool = True    # MAML burnt-patch crown-fire reset of EEO LAI & canopy height
    enable_seaice_evp_itd: bool = True       # MPAS-Seaice Voronoi EVP rheology + 5-category ITD
    enable_seaice_fct_advection: bool = False  # 2nd-order midpoint Zalesak (1979) FCT for sea-ice ITD + snow advection
    enable_ogcm_fct_zstar: bool = True       # FESOM2-style 3D Zalesak FCT advection + exact z* coordinate
    enable_ogcm_ws3_vertical_momentum: bool = False  # 3rd-order non-uniform RK3 vertical momentum advection in 3D OGCM
    enable_ogcm_scale_aware_gm: bool = True  # Hallberg (2013) resolution-aware GM eddy scale function
    gm_fn10_gamma: float = 1.6               # Ferrari & Nikurashin (2010) cross-jet GM/Redi suppression strength
    gm_eddy_tau_days: float = 540.0          # Exact exponential lag timescale for prognostic E_eddy [days]
    enable_ogcm_scale_aware_redi: bool = True   # Apply the same Hallberg factor to the Redi isopycnal diffusivity
    enable_microsurface_24: bool = True      # Unified 24x24 microsurface & Fourier periodic teacher coupling (preserves (ny_t, nx_t) student subgrid heterogeneity)
    enable_ogcm_submeso: bool = True         # Fox-Kemper et al. (2008) mixed-layer submesoscale eddy restratification
    enable_ogcm_tidal_mixing: bool = True    # St. Laurent et al. (2002) bathymetric roughness internal tidal mixing
    enable_current_rel_wind: bool = True     # Air-sea fluxes using wind relative to ocean current (active whenever 3D OGCM is enabled)
    enable_natural_aerosols: bool = True     # Map-free sea-salt, marine DMS sulfate, & wildfire BC/OC aerosols
    enable_anthro_aerosols: bool = True      # Anthropogenic SO2->SO4, BC, & OC boundary emissions (CEDS/CMIP7 or custom)
    anthro_aerosol_scenario: str = "constant_1850"  # "historical", "ssp119", "ssp245", "ssp585", "co2_coupled", "constant_1850", or "constant_2020"
    anthro_aerosol_path: str = ""            # Optional custom regional CSV or gridded lat-lon NPZ boundary file
    enable_anthro_ndep: bool = True          # Anthropogenic atmospheric reactive-N (NOx+NH3) deposition to land & ocean BGC
    enable_aerosol_rad_forcing: bool = True  # Direct SW+LW radiative forcing of BC/OC/SO4/sea-salt aerosols
    enable_snow_bc_darkening: bool = True    # SNICAR snow & sea-ice visible albedo darkening by BC & dust deposition
    enable_bgc_fe_lnox_coupling: bool = True # Dust Fe ocean fertilization & LNOx marine NO3 deposition into FlexPFT
    enable_bvoc_soa: bool = True             # EEO forest BVOC (isoprene/monoterpene) -> SOA -> CCN feedback
    enable_aerosol_convective_transport: bool = True  # Aerosols ride the closure's convective plume with in-plume scavenging
    enable_aerosol_rainout: bool = True     # In-cloud and below-cloud scavenging by the closure's layer precipitation, instead of the bulk washout
    enable_aerosol_budget: bool = False      # Accumulate emission, dry and wet deposition of the bulk aerosols and dust each step for monthly budgets
    enable_radionuclide_tracers: bool = False  # Passive 222Rn and 210Pb (Jacob et al., 1997) to test transport and wet removal
    enable_so2_tracer: bool = False          # Prognostic SO2 that is deposited or oxidized to sulfate (gas phase and in cloud)
    enable_prognostic_ch4_n2o: bool = False  # Prognostic natural CH4 (wetland/fire/OH) & N2O (soil/ocean/UV) cycles
    enable_silicate_weathering: bool = False # Carbonate-silicate weathering CO2 thermostat & riverine alkalinity
    enable_co2_3d_transport: bool = False    # 3D SCVT FCT CO2 transport (Keeling Curve) when co2_mode="prognostic"
    co2_anthro_pgc_yr: float = 0.0           # Prescribed anthropogenic CO2 emission rate [Pg C yr^-1] (co2_mode="prognostic")
    co2_emissions_csv_path: str = ""         # Optional time-varying emissions CSV (year, pgc_yr or gtco2_yr) for prognostic CO2
    enable_ocean_o2_omz: bool = True         # Prognostic 3D dissolved O2, OMZ hypoxia, & marine anaerobic denitrification
    enable_volcanic_aerosols: bool = True    # Stratospheric SO2 -> H2SO4 volcanic/SAI aerosols coupled to radiation & O3
    volcanic_mode: str = "cmip7_background"  # "pulse", "cmip7_historical" (1750-2023), "cmip7_background" (SAOD=0.0135), or "csv"
    volcanic_csv_path: str = ""              # Custom volcanic eruption CSV path when volcanic_mode="csv"
    volcanic_eruption_year: float = -1.0     # Simulation year to trigger discrete eruption pulse (< 0 disables pulse)
    volcanic_so2_tg: float = 0.0             # Discrete eruption SO2 mass [Tg SO2] (e.g. 15.0 for Mt. Pinatubo)
    volcanic_eruption_lat_deg: float = 15.0  # Eruption latitude [deg N]
    volcanic_eruption_width_deg: float = 15.0 # Initial meridional plume Gaussian width [deg]
    sai_so2_tg_yr: float = 0.0               # Continuous stratospheric SO2 injection rate [Tg SO2 yr^-1] (geoengineering)
    sai_lat_band_deg: float = 20.0           # Meridional band width for continuous SAI injection [deg]
    enable_solar_cycle: bool = False         # 11-year Schwabe solar cycle or CMIP7 SOLARIS-HEPPA TSI/UV modulation
    solar_mode: str = "analytic"             # "analytic" (11-yr sine), "cmip7_historical" (bundled table), or "csv"
    solar_csv_path: str = ""                 # Optional custom (year, tsi_wm2, uv_scale) CSV path when solar_mode="csv"
    solar_cycle_amp_wm2: float = 1.0         # Peak-to-trough TSI solar cycle amplitude [W m^-2] (Lean et al., 2005)
    solar_cycle_period_yr: float = 11.0      # Solar cycle period [yr]
    solar_cycle_phase_yr: float = 0.0        # Solar cycle reference phase year [yr]
    enable_maml_subgrid_topo: bool = True    # MAML subgrid elevation lapse-rate & slope microclimate downscaling
    enable_maml_wetlands_lakes: bool = True  # Dynamic MAML inundated wetlands/floodplains/lakes -> CH4 & evaporation
    enable_lulcc: bool = True                # Anthropogenic LULCC (cropland, pasture, irrigation, N fertilizer) via MAML water-filling
    lulcc_scenario: str = "constant_1850"    # "historical", "ssp119", "ssp245", "ssp585", "constant_1850", or "constant_2020"
    lulcc_path: str = ""                     # Optional custom regional CSV or gridded lat-lon LUH2/LUH3 NPZ boundary file
    enable_lulcc_irrigation: bool = True     # Mass-conserving river-channel irrigation withdrawal onto irrigated cropland tiles
    enable_dynamic_lakes: bool = True        # Map-free dynamic lakes (Earth2014/Priority-Flood basins + 2-layer FLake + ice)
    lake_init_fill_frac: float = 0.50        # Uniform initial topographic basin fill fraction in [0, 1] [-]
    lake_max_frac: float = 0.85              # Maximum lake area fraction of a land Voronoi cell [-]
    lake_max_depth_m: float = 400.0          # Cap on full-spill mean basin depth [m]
    lake_extinction_m1: float = 0.50         # Freshwater Beer-Lambert solar extinction coefficient [m^-1]
    enable_wave_coupling: bool = True        # Prognostic ocean waves H_s/T_p, Stokes Langmuir KPP mixing, & sea-spray flux
    enable_water_isotopes: bool = True       # Prognostic 3D H2^18O & HDO stable water isotopes + ice-core d18O archive
    planet_preset: str = "earth"             # "earth", "aquaplanet", "snowball_earth", "tidally_locked", "trappist1e", "mars_like"
    enable_tidal_lock: bool = False          # Synchronous tidally locked insolation (fixed substellar point)
    substellar_lon_deg: float = 0.0          # Substellar longitude [deg E] when enable_tidal_lock=True
    volcanic_co2_pgc_yr: float = 0.03        # Volcanic CO2 outgassing for silicate-weathering mode [Pg C yr^-1]
    weathering_accel_factor: float = 1.0     # Optional geological acceleration factor for weathering mode [-]
    enable_milankovitch_orbit: bool = False  # Analytical Berger (1978) / Laskar (2004) Milankovitch orbital evolution
    milankovitch_start_kyr: float = 0.0      # Starting orbital epoch relative to J2000 [kyr] (e.g. -21.0 for LGM)
    milankovitch_accel_factor: float = 1.0   # Optional orbital acceleration multiplier for paleoclimate spin-up [-]
    re_liq_um: float = 10.8                  # Fallback/1M cloud liquid droplet effective radius [um]
    re_ice_um: float = 44.0                  # Fallback/1M cloud ice crystal effective radius [um]
    cloud_sw_inhomog: float = 0.84           # Subgrid SW cloud optical inhomogeneity factor chi_SW (Cahalan et al., 1994) [-]
    microphysics_scheme: str = "six_class_2m"  # "two_moment" (KK00), "six_class_2m" (Morrison r/s/g), or "one_moment"
    crm_nx: int = 24                         # Embedded CRM x-grid points per SCVT cell (default 3D 24x24 = 30 km)
    crm_ny: int = 24                         # Embedded CRM y-grid points (default 24 -> isotropic 3D CRM; 1 = 2D curtain)
    crm_dx: float = 1250.0                   # Embedded CRM horizontal spacing [m] (1.25 km fine-grid convective regime)
    dt_host: float = 720.0                   # Coupled host / physics / SP time step [s] (12 min climate coupling)
    n_host_dyn_substeps: int = 1             # Minimum host RK3-HEVI substeps per dt_host (auto-increased if CFL requires)
    n_crm_dyn_substeps: int = 16             # Embedded 3D CRM RK3-HEVI substeps per dt_host (16 x 45 s = 720 s; auto-substepped by CFL)
    rad_stride: int = 5                      # Radiation evaluation stride (steps; 5 x 720 s = 3600 s = 1 hr)
    enable_fp16_fast_dynamics: bool = True   # Perturbation-form FP16 fast acoustic ping-pong with float32 continuity reconstruction
    chem_fct_stride: int = 2                 # Passive chemistry/aerosol host FCT subcycling stride (moisture & CO2 always every step)
    crm_col_chunk: int = 0                   # Column batch chunk size for CRM evaluation (<=0: auto-size per device VRAM)
    rad_col_chunk: int = 32768               # Subcolumn chunk size for ICA radiative transfer (caps MPS peak buffer)
    co2_ppmv: float = 284.3                  # Well-mixed atmospheric CO2 [ppmv] (default CMIP6 1850 piControl)
    co2_mode: str = "constant"               # "constant", "scenario", or "csv"
    co2_scenario: str = "obs_historical_noaa"  # Scenario key when co2_mode="scenario"
    co2_csv_path: str = ""                   # Custom (year, co2_ppmv) CSV path when co2_mode="csv"
    ch4_ppmv: float = CH4_PREIND_PPMV        # Well-mixed atmospheric CH4 [ppmv] (1850 piControl = 0.80825)
    n2o_ppmv: float = N2O_PREIND_PPMV        # Well-mixed atmospheric N2O [ppmv] (1850 piControl = 0.27302)
    cfc12eq_ppbv: float = 0.0                # Aggregated halocarbon CFC-12 equivalent concentration [ppbv] (0.0=1850, 1.12=2000)
    ghg_mode: str = "constant"               # Non-CO2 WMGHG & EESC mode: "constant", "scenario" (bundled CMIP7 CSV), or "csv"
    ghg_scenario: str = "constant_1850"      # Scenario when ghg_mode="scenario" (historical/ssp119/ssp245/ssp585/constant_1850/constant_2020)
    ghg_csv_path: str = ""                   # Optional custom (year, ch4_ppmv, n2o_ppmv, cfc12eq_ppbv, eesc_ppbv) CSV path
    amip_sst_path: str = ""                  # HadISST1 dir, AOBA run/monthly.zarr, or monthly NPZ path when ocean_mode="prescribed_sst" (AGCM)
    amip_sst_offset_k: float = 0.0           # Uniform open-ocean SST perturbation [K] for AMIP+4K/sensitivity runs when ocean_mode="prescribed_sst"
    ogcm_forcing_path: str = ""              # Atmospheric forcing source (AOBA run/monthly.zarr, custom NPZ, or blank=analytic) when ocean_mode="ogcm_only"
    ogcm_sss_restore_days: float = 30.0      # Surface salinity restoring timescale [days] when ocean_mode="ogcm_only" (<=0 disables restoring)
    cmip_experiment_id: str = "piControl"    # CMIP7 CV experiment_id metadata (piControl/historical/1pctCO2/abrupt-4xCO2/amip)
    cmip_variant_label: str = "r1i1p1f1"     # CMIP7 CV ensemble variant_label metadata
    cmip_parent_experiment_id: str = "piControl"  # CMIP7 CV parent_experiment_id metadata
    cmip_branch_time_in_parent: float = 0.0  # CMIP7 CV branch_time_in_parent [days]
    rad_scheme: str = "rrtmgp"               # "ckd" (16b), "ckd_hd" (29b/111g), "rrtmgp" (HITRAN 240g), or "four_band"
    enable_rad_3d_tica: bool = True          # 3D CRM tilted solar beam cloud shift (Várnai & Davies, 1999 TICA)
    o3_mode: str = "prognostic"              # "rcemip", "latitude_seasonal", "climatology", or "prognostic" (3D map-free O3)
    o3_file_path: str = ""                   # Optional external zonal/3D ozone (.npz/.nc) when o3_mode="climatology"
    o3_lw_coupling: bool = True              # Enable 9.6 um O3 absorption in LW2 atmospheric window
    o3_ecl_ppbv: float = 0.55                # Equivalent stratospheric Cl [ppbv] for PSC loss when o3_mode="prognostic" (0.55=1850, 3.5=2000)
    enable_strat_ch4_h2o: bool = True        # Stratospheric CH4 -> 2 H2O oxidation & mesospheric Lyman-alpha H2O photolysis sink
    enable_oro_gwd: bool = True              # Lott & Miller (1997) subgrid orographic blocking & mountain-wave drag
    enable_nonoro_gwd: bool = True           # Map-free flow-dependent convective + frontal non-orographic GWD
    solar_constant: float = 1360.75          # Total solar irradiance S_0 [W m^-2] (CMIP7 1850 piControl)
    omega: float = C.OMEGA_EARTH             # Planetary rotation rate [rad s^-1]
    obliquity_deg: float = 23.459            # Axial tilt [deg] (1850 piControl)
    eccentricity: float = 0.016764           # Orbital eccentricity [-] (1850 piControl)
    perihelion_deg: float = 280.33           # Longitude of perihelion [deg] (1850 piControl)
    start_date: str = "1850-01-01"           # Calendar start date (YYYY-MM-DD; CMIP7 1850 piControl)
    calendar_type: str = "gregorian"         # "gregorian" (leap years), "noleap" (365d), or "360_day"
    insolation_mode: str = "seasonal"        # "seasonal", "perpetual_date", "annual_mean", or "rcemip_constant"
    fixed_insolation_date: str = "2000-03-20"  # Fixed orbital date for perpetual insolation experiments
    rcemip_cos_zenith: float = 0.7426        # Uniform cos(zenith) when insolation_mode="rcemip_constant"
    diurnal_cycle: bool = True               # True: diurnal solar cycle; False: daily-mean insolation
    use_earth2014: bool = True
    earth2014_dir: str = "data/boundary/earth2014_5min"
    earth2014_stride: int = 2
    use_soil_texture: bool = True
    soil_texture_dir: str = "data/boundary/soil_texture"
    enable_superparam: bool = True           # 1:1 embedded 3D CRM in every SCVT cell
    crm_sfc_tiles: int = 4                   # Surface tiles/cell for large CRMs (0 = 1:1 with crm_ny*crm_nx; 4 = 2x2 square tiles for 24x24 3D CRM)
    enable_2d_crm_cmt: bool = False          # Allow anisotropic 2D (ny==1) CRM convective momentum transport (False suppresses spurious 2D CMT while preserving MYNN PBL drag & 3D CMT)
    enable_crm_rk3_tracer_transport: bool = True   # 3-D CRM tracers: RK3 high-order fluxes with a positivity-only limit (Eq. 8.7j)
    enable_crm_ws3_vertical_momentum: bool = False  # CRM u, v: third-order Wicker-Skamarock vertical advection instead of first-order upwind (2-D and 3-D CRMs)
    enable_scvt_ws3_vertical_momentum: bool = False  # Host SCVT u_xyz, u_edge, w: non-uniform 3-pt Lagrange quadratic upwind vertical advection
    enable_conv_cmt: bool = True             # Unified isotropic downgradient CMT (Gregory 1997; Wu & Yanai 1994) applied identically across 2D CRM teachers & OSSP students
    cmt_pg_factor: float = 0.40              # In-cloud pressure-gradient CMT attenuation factor C_pg in (1 - C_pg) [-]
    crm_orientation_mode: str = "shear"      # 2D CRM curtain azimuth orientation: "fixed" (E-W), "random" (per-column quasi-random), or "shear" (local deep tropospheric shear)
    enable_crm_self_distill: bool = True     # Online self-distilling / active-learning 2D/3D CRM acceleration
    enable_rad_self_distill: bool = True     # Online per-subcolumn ICA radiation self-distillation paired with CRM
    enable_distill_shadow_diag: bool = True  # Pre-update shadow evaluation on teachers (Host Atmos + Land Tiles)
    crm_distill_stride: int = 3414           # Teacher column stride (N_pool=12 at glevel=6; auto-scaled across glevels)
    crm_distill_warmup_steps: int = 24       # Initial 100%-CRM warmup steps before activating student inference
    crm_distill_dwell_steps: int = 30        # Continuous teacher dwell steps (>=48 enables 50% persistent RCEMIP anchor)
    crm_distill_hidden_dim: int = 256        # Hidden width of pure-GEMM residual column MLP student
    crm_distill_replay_size: int = 65536     # GPU-resident stratified replay buffer capacity [columns]
    enable_async_teacher_crm: bool = True    # Overlap OSSP 3D Teacher CRM execution on a dedicated CUDA stream with host integration
    async_teacher_stride: int = 3            # Host steps between post-warmup OSSP shadow Teacher CRM integrations (>=1; default 3 for ~20 SYPD)
    async_teacher_coldstart_updates: int = 1200  # Hold teacher stride=1 while grad_updates < threshold (0 disables gating)
    enable_dust: bool = True                 # Map-free global-parameter mineral dust aerosol + radiative coupling
    dust_emis_factor: float = 4.5e-6         # Global dust emission tuning factor T (map-free S=1 CLM5 Eq. 31.1) [-]
    enable_dynamic_icesheet: bool = False    # Dynamic SIA + EMA-accelerated ice sheet & vertical grid update
    icesheet_ema_years: float = 5.0          # EMA smoothing timescale for annual SMB [years]
    icesheet_accel_factor: float = 100.0     # Initial ice-sheet spinup acceleration multiplier [-]
    icesheet_accel_spinup_years: float = 0.0 # Optional e-folding climate timescale for accel decay to 1.0 [yr] (0=const)
    icesheet_isostasy_tau_yr: float = 1000.0 # Lithospheric isostasy relaxation timescale in ice-years [yr] (0=instant)
    enable_socioecon: bool = False           # Endogenous HESM socioeconomics & local-Gemma national governance coupling
    socioecon_n_nations: int = 12            # Number of contiguous nation blocks partitioned on land SCVT cells (1..32)
    socioecon_init_mode: str = "historical_1850"  # Map-free socioecon initialization: "historical_1850" or "emergent_niche"
    governance_mode: str = "heuristic"       # National decision backend: "heuristic" or "local_gemma" (offline Gemma + fallback)
    domestic_period_yr: int = 1              # Domestic policy decision period [yr]
    cop_period_yr: int = 4                   # Multilateral negotiation summit period after inauguration [yr]
    cop_max_rounds: int = 4                  # Maximum multilateral summit negotiation rounds per summit (2..8)
    power_weights: tuple[float, float, float] = (0.50, 0.35, 0.15)  # Bargaining weights (population, GDP, energy)
    socioecon_recluster_period_yr: int = 0   # Optional long-period nation border re-clustering interval [yr] (0=fixed borders)
    gemma_model_path: str = ""               # Local HF repo/dir, GGUF, "ollama:<tag>", or "" (auto-cached Gemma 4 E4B)
    gemma_seed: int = 42                     # Deterministic PRNG / LLM sampling seed for governance reproducibility
    gemma_temperature: float = 0.35          # Seeded sampling temperature for local Gemma governance (0.0=greedy)
    # Post-v3.2 Roadmap extension flags (Themes A-G; all False for bit-exact baseline parity)
    enable_marine_microbial_loop: bool = False  # Theme G: Non-Redfield DOM, slow copiotrophs, AOA/NOB 2-step nitrification
    marine_microbe_quasi_steady: bool = False   # Theme G: Analytical quasi-steady microbial biomass sub-step mode
    enable_explicit_soil_microbes: bool = False # Theme F: MIMICS-CN + CORPSE clay MAOM + FUN 2.0 AM/ECM symbiosis
    enable_land_phosphorus: bool = False        # Theme E.1: Terrestrial C-N-P cycle & foliar N:P Jmax/Vcmax co-limitation
    enable_marine_fish: bool = False            # Theme A-eco: BOATSv2 x FEISTY 3-guild fish spectra, O2 index & pellets
    enable_terrestrial_fauna: bool = False      # Theme B-wild: Eulerian allometric animal guilds & grazer-fire competition
    enable_pico_icebergs: bool = False          # Theme E.2: PICO 5-box sub-ice-shelf cavity & 10-class drifting icebergs
    enable_mam4_aerosols: bool = False          # Theme E.3: MAM4 4-mode 2-moment lognormal modal aerosols & 8-monolayer aging
    enable_deep_groundwater_dams: bool = False  # Theme C: Renewable/fossil aquifers, environmental flow & Hanasaki dams
    enable_hesm_fisheries: bool = False         # Theme A-econ: 200 nm EEZ/High-Seas fleet effort & MSY/moratorium diplomacy
    enable_hesm_livestock: bool = False         # Theme B-live: Endogenous ruminant/monogastric livestock & CH4/N2O closure
    enable_bilateral_trade_minerals: bool = False # Theme D: O(K^2) 4-sector gravity trade & 5 critical mineral bottlenecks
    cmip_scenario: str = ""                  # Optional parent CMIP7/CMIP6 forcing scenario key (e.g. "vl", "m", "esm-vl")
    enable_maml_urban: bool = False          # Theme H: 5-component MAML urban canopy, impervious runoff & timber pool
    urban_canopy_mode: str = "canyon_blend"  # "canyon_blend" (Tier 1) or "slucm_bem" (Tier 2 sparse 3-facet + BEM HVAC)
    urban_impervious_frac: float = 0.72      # Built impervious fraction gamma_imp inside urban MAML sub-tiles [-]
    urban_h_bld_m: float = 14.0              # Default urban mean building height [m]
    urban_h_over_w: float = 1.1              # Default street-canyon aspect ratio H/W [-]
    urban_lambda_p: float = 0.42             # Default urban plan-area building fraction lambda_p [-]
    urban_puddle_max_mm: float = 1.5         # Max impervious pavement puddle storage before overland runoff [mm]
    planar_urban_sponge_km: float = 15.0     # Peripheral relaxation sponge width for AOBA-ARM urban_island [km]
    enable_hesm_urban: bool = False          # Theme H-econ: Endogenous Bettencourt-Gao urbanization, Q_F & urban heat/flood
    _explicit_keys: tuple[str, ...] = field(default=(), repr=False, compare=False)


_AOBA_CFG_FIELD_NAMES = tuple(f.name for f in fields(AOBAConfig))
_orig_aoba_cfg_init = AOBAConfig.__init__


def _aoba_cfg_init_with_scale_defaults(self: AOBAConfig, *args: Any, **kwargs: Any) -> None:
    if "_explicit_keys" not in kwargs:
        exp_names = list(_AOBA_CFG_FIELD_NAMES[: len(args)]) + [k for k in kwargs if k != "_explicit_keys"]
        kwargs["_explicit_keys"] = tuple(dict.fromkeys(exp_names))
    _orig_aoba_cfg_init(self, *args, **kwargs)
    if not isinstance(self.power_weights, tuple):
        pw = list(self.power_weights) if isinstance(self.power_weights, (list, tuple)) else [0.50, 0.35, 0.15]
        if len(pw) != 3:
            pw = (pw + [0.50, 0.35, 0.15])[:3]
        self.power_weights = (float(pw[0]), float(pw[1]), float(pw[2]))
    exp = set(self._explicit_keys)
    if "glevel" in exp and "ocean_glevel" not in exp and int(self.glevel) < 6 and int(self.ocean_glevel) == 7:
        self.ocean_glevel = 0
    if "nz" in exp and "z_top" not in exp and int(self.nz) < 32 and float(self.z_top) >= 70000.0:
        self.z_top = 36000.0 if int(self.nz) >= 14 else 24000.0
        if "z_sponge_base" not in exp:
            self.z_sponge_base = (0.80 if float(self.z_top) >= 68000.0 else 0.75) * float(self.z_top)


AOBAConfig.__init__ = _aoba_cfg_init_with_scale_defaults  # type: ignore[method-assign]


@dataclass
class ClimateAccumulator:
    """Running daily & 12-month accumulators for EEO phenology and Köppen-Geiger classification."""

    # Daily accumulators reset every 86,400 s
    day_precip_mm: torch.Tensor
    day_pet_mm: torch.Tensor
    day_ppfd_mol: torch.Tensor
    day_temp_sum: torch.Tensor
    day_vpd_sum: torch.Tensor
    day_t_min: torch.Tensor
    day_steps: int = 0

    # 12-month climatology accumulators [12, N_cells]
    month_temp_sum_c: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    month_precip_mm: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    month_temp_comp: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    month_precip_comp: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    month_steps: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    month_days_accum: torch.Tensor = field(default_factory=lambda: torch.empty(0))
    last_month_idx: int = -1


@dataclass
class AOBAState:
    """Complete prognostic state of the coupled AOBA Earth System Model."""

    cfg: AOBAConfig
    mesh: SCVTMesh
    vgrid: VerticalGrid
    atmos: GlobalAtmosState
    crm: CRMState
    sfc: SurfaceState
    ocn: EkmanOceanState
    clim: ClimateAccumulator
    ogcm: OceanOGCMState | None = None
    ocn_mesh: SCVTMesh | None = None
    ocn_sfc: SurfaceState | None = None
    ocn_coupler: object | None = None
    sfc_sub: SurfaceState | None = None
    clim_sub: ClimateAccumulator | None = None
    icesheet: IceSheetState | None = None
    river: object | None = None
    lakes: object | None = None
    land_carbon: object | None = None
    aerosols: object | None = None
    ozone: object | None = None
    trace_gas: object | None = None
    weathering: object | None = None
    prognostic_co2: object | None = None
    volcanic_solar: object | None = None
    maml_land: object | None = None
    ocean_waves: object | None = None
    water_isotopes: object | None = None
    socioecon: object | None = None
    marine_fish: object | None = None
    terrestrial_fauna: object | None = None
    icebergs: object | None = None
    urban_canopy: object | None = None
    lulcc_f_urban: torch.Tensor | None = None  # Static-address monthly urban fraction buffer for CUDA Graph parity
    sim_time_sec: float = 0.0
    step_count: int = 0
    rad_cache: dict[str, torch.Tensor] = field(default_factory=dict)
    calendar: AobaCalendar = field(default_factory=AobaCalendar)
    co2_series: CO2ForcingSeries | None = None
    o3_provider: OzoneForcingProvider | None = None
    volcanic_catalog: object | None = None
    co2_emissions_series: object | None = None
    anthro_aerosols: object | None = None
    lulcc_inventory: object | None = None
    wmghg_series: object | None = None
    solar_tsi_series: object | None = None
    prescribed_ocean: object | None = None
    prescribed_atmos: object | None = None
    q_conv_diag: torch.Tensor | None = None  # Previous-step 1:1 CRM convective heating [Nz, N_cells] [K s^-1]
    last_sfc_diag_sub: SurfaceFluxDiagnostics | None = None  # Zero-copy ref for optional CMIP7 diagnostics
    last_s_toa: torch.Tensor | None = None                   # Zero-copy ref for TOA incident SW (`rsdt`)
    last_lightning: object | None = None                     # Latest CRM LightningDiagnostics (CG strikes + LNOx)
    last_red_sprites: object | None = None                   # Optional mesospheric RedSpriteDiagnostics when enable_red_sprites=True
    meso_nox: object | None = None                           # Optional PrognosticNOxState (3D NOx + NLC/mesopause) for high-top / sprites
    explicit_lightning: object | None = None                 # Optional ExplicitLightningState when lightning_scheme == "explicit_bulk"
    lightning_distill: object | None = None                  # Optional OSSP Hurdle lightning self-distillation state
    crm_distill: object | None = None                        # Optional online self-distilling 2D/3D CRM controller
    rad_distill: object | None = None                        # Optional online per-subcolumn ICA radiation controller
    sparse_crm_pool: object | None = None                    # Teacher-only full-3D CRM pool (when n_sub < n_crm in 3D)
    microsurface_24: object | None = None                    # Unified 24x24 microsurface & Fourier periodic basis (Pillar 2)
    ocn_flux_accum: dict[str, object] = field(default_factory=dict)  # Conservative flux accumulator for ocean_stride > 1

    def current_co2_ppmv(self, sim_time_sec: float | None = None) -> float:
        """Return active atmospheric CO2 [ppmv] at ``sim_time_sec`` (or ``self.sim_time_sec``)."""
        t_sec = self.sim_time_sec if sim_time_sec is None else float(sim_time_sec)
        c_mode = str(self.cfg.co2_mode).strip().lower()
        if c_mode == "1pct_co2":
            t_yr = max(t_sec / (C.DAYS_PER_YEAR * C.SECONDS_PER_DAY), 0.0)
            return float(self.cfg.co2_ppmv) * (1.01 ** t_yr)
        if c_mode == "prognostic" and self.prognostic_co2 is not None:
            return float(self.prognostic_co2.co2_ppmv_glob)
        if bool(self.cfg.enable_silicate_weathering) and self.weathering is not None:
            return float(self.weathering.co2_ppmv)
        if self.co2_series is None or not self.co2_series.is_time_varying:
            return float(self.cfg.co2_ppmv)
        return self.co2_series.evaluate(self.calendar.decimal_year_at(t_sec))

    def current_co2_ppmv_for_surface(self) -> float | torch.Tensor:
        """Return active atmospheric CO2 [ppmv], keeping prognostic CO2 GPU-resident to avoid sync."""
        c_mode = str(self.cfg.co2_mode).strip().lower()
        if c_mode == "prognostic" and self.prognostic_co2 is not None:
            t_buf = getattr(self.prognostic_co2, "co2_ppmv_glob_t", None)
            if isinstance(t_buf, torch.Tensor):
                return t_buf
        return self.current_co2_ppmv()

    def _eval_wmghg_eesc(self) -> tuple[float, float, float, float]:
        """Evaluate active `(ch4_ppmv, n2o_ppmv, cfc12eq_ppbv, eesc_ppbv)` from WMGHG series."""
        g_mode = str(getattr(self.cfg, "ghg_mode", "constant") or "constant").strip().lower()
        if g_mode == "constant":
            return (
                float(self.cfg.ch4_ppmv),
                float(self.cfg.n2o_ppmv),
                float(getattr(self.cfg, "cfc12eq_ppbv", 0.0)),
                float(self.cfg.o3_ecl_ppbv),
            )
        if self.wmghg_series is None:
            from aoba.ghg_forcing import init_wmghg_series

            self.wmghg_series = init_wmghg_series(
                mode=g_mode,
                scenario=str(getattr(self.cfg, "ghg_scenario", "historical")),
                csv_path=str(getattr(self.cfg, "ghg_csv_path", "")),
                ch4_const=float(self.cfg.ch4_ppmv),
                n2o_const=float(self.cfg.n2o_ppmv),
                cfc12eq_const=float(getattr(self.cfg, "cfc12eq_ppbv", 0.0)),
                eesc_const=float(self.cfg.o3_ecl_ppbv),
            )
        return self.wmghg_series.evaluate(self.calendar.decimal_year_at(self.sim_time_sec))

    def current_ch4_ppmv(self) -> float:
        """Return active atmospheric CH4 [ppmv] (prognostic if enabled, else WMGHG series or constant)."""
        if bool(self.cfg.enable_prognostic_ch4_n2o) and self.trace_gas is not None:
            return float(self.trace_gas.ch4_ppmv)
        return float(self._eval_wmghg_eesc()[0])

    def current_n2o_ppmv(self) -> float:
        """Return active atmospheric N2O [ppmv] (prognostic if enabled, else WMGHG series or constant)."""
        if bool(self.cfg.enable_prognostic_ch4_n2o) and self.trace_gas is not None:
            return float(self.trace_gas.n2o_ppmv)
        return float(self._eval_wmghg_eesc()[1])

    def current_cfc12eq_ppbv(self) -> float:
        """Return active halocarbon CFC-12 equivalent concentration [ppbv]."""
        return float(self._eval_wmghg_eesc()[2])

    def current_o3_ecl_ppbv(self) -> float:
        """Return active stratospheric EESC [ppbv] for polar PSC ozone chemistry."""
        return float(self._eval_wmghg_eesc()[3])


def resolve_crm_sfc_tile_grid(ny: int, nx: int, req: int) -> tuple[int, int]:
    """Factorize `(ny, nx)` into an isotropic 2D surface-tile grid `(ny_t, nx_t)` with `ny_t|ny, nx_t|nx`.

    Picks the exact divisor pair with `ny_t * nx_t == req` (or largest exact divisor `<= req` when
    `req` does not divide `ny * nx`) that minimizes physical tile aspect-ratio distortion
    `|log((ny / ny_t) / (nx / nx_t))|`. Examples:
    - `(16, 64), req=16` -> `(2, 8)` (`8x8` CRM blocks = exact square `32x32 km` tiles at 4 km)
    - `(16, 16), req=16` -> `(4, 4)` (`4x4` CRM blocks)
    - `(64, 64), req=16` -> `(4, 4)` (`16x16` CRM blocks)
    - `(12, 36), req=12` -> `(2, 6)` (`6x6` CRM blocks)
    - `(1, 64),  req=8`  -> `(1, 8)` (1D exact compatibility for 2D `RCE_large`)
    """
    ny_i = max(int(ny), 1)
    nx_i = max(int(nx), 1)
    n_crm = ny_i * nx_i
    req_i = int(req)
    if req_i <= 0 or req_i >= n_crm:
        return ny_i, nx_i
    div_y = [d for d in range(1, ny_i + 1) if ny_i % d == 0]
    div_x = [d for d in range(1, nx_i + 1) if nx_i % d == 0]
    best_pair = (1, 1)
    best_key: tuple[int, float, float] | None = None
    target_y = ny_i * math.sqrt(float(req_i) / float(n_crm))
    for dy_t in div_y:
        for dx_t in div_x:
            prod = dy_t * dx_t
            if prod > req_i:
                continue
            by = ny_i / float(dy_t)
            bx = nx_i / float(dx_t)
            aspect_err = abs(math.log(by / bx))
            key = (-prod, aspect_err, abs(float(dy_t) - target_y))
            if best_key is None or key < best_key:
                best_key = key
                best_pair = (dy_t, dx_t)
    return best_pair


def resolve_effective_crm_grid(cfg: AOBAConfig) -> tuple[int, int]:
    """Return active `(crm_ny, crm_nx)` (collapsed to `(1, 1)` when `enable_superparam=False`)."""
    if not bool(cfg.enable_superparam):
        return (1, 1)
    return (max(int(cfg.crm_ny), 1), max(int(cfg.crm_nx), 1))


def resolve_crm_sfc_tiles(cfg: AOBAConfig) -> int:
    """Return surface-tile count `n_sfc = ny_t * nx_t` per host cell (`<= crm_ny * crm_nx`)."""
    ny_eff, nx_eff = resolve_effective_crm_grid(cfg)
    ny_t, nx_t = resolve_crm_sfc_tile_grid(ny_eff, nx_eff, getattr(cfg, "crm_sfc_tiles", 0))
    return ny_t * nx_t


def _is_ogcm_3d_mode(ocean_mode: str | None) -> bool:
    """Return True for full 3D SCVT OGCM configurations (`ogcm_3d` coupled or `ogcm_only` standalone)."""
    return str(ocean_mode or "ogcm_3d").strip().lower() in ("ogcm_3d", "ogcm_only")


def use_sparse_crm_pool(cfg: AOBAConfig, nc: int) -> bool:
    """Return True when full-resolution CRM state should live in a teacher-only `SparseCRMPool`.

    Activates whenever superparameterization + CRM self-distillation are enabled with coarser
    surface tiles (`ny_t * nx_t < crm_ny * crm_nx`) and either a 3D CRM (`crm_ny > 1 and crm_nx > 1`)
    or a global CRM (`nc * crm_ny * crm_nx > 65_536`, i.e. Glevel-4+ with `1x32`/`1x64` CRM).
    Keeps small Glevel-2/3 unit-test dense paths unchanged while unlocking 4x lower CRM VRAM,
    homogeneous shadow-coupled OSSP, and the fused single-kernel `crm_student_tile_update_col`.
    """
    if str(getattr(cfg, "ocean_mode", "ogcm_3d")).strip().lower() == "ogcm_only":
        return False
    if not (bool(cfg.enable_superparam) and bool(cfg.enable_crm_self_distill)):
        return False
    ny, nx = max(int(cfg.crm_ny), 1), max(int(cfg.crm_nx), 1)
    n_crm = ny * nx
    ny_t, nx_t = resolve_crm_sfc_tile_grid(ny, nx, getattr(cfg, "crm_sfc_tiles", 0))
    if ny_t * nx_t >= n_crm:
        return False
    return (ny > 1 and nx > 1) or (int(nc) * n_crm > 65_536)


def resolve_effective_crm_distill_stride(cfg: AOBAConfig, nc: int) -> int:
    """Resolve effective periodic teacher rotation stride, auto-scaling 3D CRMs across glevels."""
    st = max(int(cfg.crm_distill_stride), 1)
    if bool(cfg.enable_superparam) and bool(cfg.enable_crm_self_distill):
        ny_f, nx_f = resolve_effective_crm_grid(cfg)
        if st == 5121 and 16 <= int(nc) < 40962:
            return max(2, (int(nc) + 7) // 8)
        if st == 10241 and 16 <= int(nc) < 40962:
            return max(2, (int(nc) + 3) // 4)
        if st == 64 and int(nc) >= 10242 and ny_f > 1 and nx_f > 1 and (ny_f * nx_f) >= 256:
            return max(128, (64 * int(ny_f) * int(nx_f)) // 32)
        if int(nc) >= 64:
            st = min(st, max(1, (int(nc) + 3) // 4))
    return st


def _resolve_effective_async_teacher_stride(cfg: AOBAConfig, crm_distill: Any) -> int:
    """Return 1 during warmup/cold-start adaptation, else configured async_teacher_stride."""
    if crm_distill is None:
        return 1
    if int(crm_distill.steps_seen) < int(crm_distill.warmup_steps):
        return 1
    cold_thr = max(int(getattr(cfg, "async_teacher_coldstart_updates", 0)), 0)
    if cold_thr > 0 and int(crm_distill.grad_updates) < cold_thr:
        return 1
    return max(int(getattr(cfg, "async_teacher_stride", 1)), 1)


def _in_crm_coldstart(cfg: AOBAConfig, crm_distill: Any) -> bool:
    """Return True while CRM student is inside its cold-start adaptation window."""
    if crm_distill is None:
        return True
    cold_thr = max(int(getattr(cfg, "async_teacher_coldstart_updates", 0)), 0)
    return cold_thr > 0 and int(crm_distill.grad_updates) < cold_thr


def _student_rad_subcol_chunk(dev: torch.device) -> int:
    """Return student radiation subcolumn batch limit (single batch on >=15 GB GPUs)."""
    if dev.type == "mps":
        return 196608
    if dev.type == "cuda":
        try:
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            if torch.cuda.get_device_properties(idx).total_memory >= 15 * (1024 ** 3):
                return 196608
        except Exception:
            pass
    return 32768


_CONCENTRIC_PERM_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor]] = {}


def _get_concentric_tile_perms(
    ny_t: int,
    nx_t: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return `(rank_to_block, block_to_rank)` permutations ordering 2D tile blocks radially from center."""
    key = (int(ny_t), int(nx_t), str(device))
    cached = _CONCENTRIC_PERM_CACHE.get(key)
    if cached is not None:
        return cached
    cy = 0.5 * (ny_t - 1)
    cx = 0.5 * (nx_t - 1)
    coords = [(iy, ix) for iy in range(ny_t) for ix in range(nx_t)]
    order = sorted(range(len(coords)), key=lambda idx: ((coords[idx][0] - cy) ** 2 + (coords[idx][1] - cx) ** 2, idx))
    r2b = torch.tensor(order, device=device, dtype=torch.int64)
    b2r = torch.empty_like(r2b)
    b2r[r2b] = torch.arange(len(order), device=device, dtype=torch.int64)
    _CONCENTRIC_PERM_CACHE[key] = (r2b, b2r)
    return r2b, b2r


def _crm_to_sfc_tile(
    x: torch.Tensor,
    nc: int,
    n_sfc: int,
    n_crm: int,
    *,
    ny: int = 1,
    nx: int = 0,
    ny_t: int = 1,
    nx_t: int = 0,
    concentric_center: bool = False,
) -> torch.Tensor:
    """2D Kronecker block-average `[..., nc * n_crm]` (or `[..., nc, ny, nx]`) onto `[..., nc * n_sfc]`."""
    if n_sfc == n_crm:
        if x.ndim >= 1 and x.shape[-1] == nc * n_crm:
            return x
        return x.reshape(*x.shape[:-3], nc * n_sfc)
    if n_crm == 1 and n_sfc > 1:
        lead = x.shape[:-1] if (x.ndim >= 1 and x.shape[-1] == nc) else x.shape[:-3]
        return x.reshape(*lead, nc, 1).expand(*lead, nc, n_sfc).reshape(*lead, nc * n_sfc)
    nx_eff = nx if nx > 0 else (n_crm // max(ny, 1))
    nxt_eff = nx_t if nx_t > 0 else (n_sfc // max(ny_t, 1))
    by = ny // max(ny_t, 1)
    bx = nx_eff // max(nxt_eff, 1)
    if x.ndim >= 1 and x.shape[-1] == nc * n_crm:
        lead = x.shape[:-1]
    else:
        lead = x.shape[:-3]
    if concentric_center and ny > 1 and nx_eff > 1 and n_sfc < n_crm:
        x_2d = x.reshape(*lead, nc, ny, nx_eff)
        if ny_t == 2 and nxt_eff == 2:
            x_2d = torch.roll(x_2d, shifts=(-(by // 2), -(bx // 2)), dims=(-2, -1))
        out = x_2d.reshape(*lead, nc, ny_t, by, nxt_eff, bx).mean(dim=(-3, -1))
        if ny_t >= 3 and nxt_eff >= 3:
            r2b, _ = _get_concentric_tile_perms(ny_t, nxt_eff, x.device)
            out = out.reshape(*lead, nc, n_sfc).index_select(-1, r2b)
        return out.reshape(*lead, nc * n_sfc)
    return (
        x.reshape(*lead, nc, ny_t, by, nxt_eff, bx)
        .mean(dim=(-3, -1))
        .reshape(*lead, nc * n_sfc)
    )


def _sfc_tile_to_crm(
    x: torch.Tensor,
    nc: int,
    n_sfc: int,
    n_crm: int,
    *,
    ny: int = 1,
    nx: int = 0,
    ny_t: int = 1,
    nx_t: int = 0,
    concentric_center: bool = False,
) -> torch.Tensor:
    """2D Kronecker tile-expand `[..., nc * n_sfc]` onto `[..., nc * n_crm]`."""
    if n_sfc == n_crm:
        return x
    if n_crm == 1 and n_sfc > 1:
        lead = x.shape[:-1]
        return x.reshape(*lead, nc, n_sfc).mean(dim=-1)
    nx_eff = nx if nx > 0 else (n_crm // max(ny, 1))
    nxt_eff = nx_t if nx_t > 0 else (n_sfc // max(ny_t, 1))
    by = ny // max(ny_t, 1)
    bx = nx_eff // max(nxt_eff, 1)
    lead = x.shape[:-1]
    if concentric_center and ny > 1 and nx_eff > 1 and n_sfc < n_crm:
        x_t = x.reshape(*lead, nc, n_sfc)
        if ny_t >= 3 and nxt_eff >= 3:
            _, b2r = _get_concentric_tile_perms(ny_t, nxt_eff, x.device)
            x_t = x_t.index_select(-1, b2r)
        out = (
            x_t.reshape(*lead, nc, ny_t, 1, nxt_eff, 1)
            .expand(*lead, nc, ny_t, by, nxt_eff, bx)
            .reshape(*lead, nc, ny, nx_eff)
        )
        if ny_t == 2 and nxt_eff == 2:
            out = torch.roll(out, shifts=(by // 2, bx // 2), dims=(-2, -1))
        return out.reshape(*lead, nc * n_crm)
    return (
        x.reshape(*lead, nc, ny_t, 1, nxt_eff, 1)
        .expand(*lead, nc, ny_t, by, nxt_eff, bx)
        .reshape(*lead, nc * n_crm)
    )


def _build_microsurface_teacher_sfc_and_w(
    ms24: Any,
    sub_c: Any,
    t_idx_i: torch.Tensor,
    shf_tl_t: torch.Tensor,
    evap_tl_t: torch.Tensor,
    tx_tl_t: torch.Tensor,
    ty_tl_t: torch.Tensor,
    ust_tl_t: torch.Tensor,
    buoy_tl_t: torch.Tensor,
    sst_cell_t: torch.Tensor,
    tx_cp_t: torch.Tensor,
    ty_cp_t: torch.Tensor,
    f_t_i: torch.Tensor,
    uhn0_t: torch.Tensor,
    vhn0_t: torch.Tensor,
    z_rel_t: torch.Tensor,
    dt: float,
    e_eddy_t: torch.Tensor | None = None,
) -> dict[str, torch.Tensor]:
    """Build zero-mean-conserving doubly-periodic 24x24 teacher fluxes & orographic `w` nudge.

    AOBA Formulation Reference: Sec. 8.9, Eqs. (8.19)-(8.21).
    """
    from aoba.microsurface_24 import (
        compute_microsurface_24_orographic_w,
        project_24_to_periodic_crm,
        reconstruct_microsurface_24_sst_and_eis,
    )

    n_t = int(shf_tl_t.shape[0])
    ng = int(ms24.n_grid)
    np2 = ng * ng
    tile_idx = ms24.tile4_idx_24.index_select(0, t_idx_i).reshape(n_t, np2)

    def _gather_24(v_tl: torch.Tensor) -> torch.Tensor:
        return torch.gather(v_tl.reshape(n_t, -1), 1, tile_idx).reshape(n_t, ng, ng)

    shf_24 = _gather_24(shf_tl_t)
    evap_24 = _gather_24(evap_tl_t)
    tx_24 = _gather_24(tx_tl_t)
    ty_24 = _gather_24(ty_tl_t)
    ust_24 = _gather_24(ust_tl_t)
    buoy_24 = _gather_24(buoy_tl_t)

    _, dt_sst_24, _ = reconstruct_microsurface_24_sst_and_eis(
        ms24, sst_cell_t, tx_cp_t, ty_cp_t, f_t_i,
        e_eddy_cell=e_eddy_t, cell_idx=t_idx_i,
    )
    is_ocn_24 = ms24.is_ocean_24.index_select(0, t_idx_i).to(shf_24.dtype)
    u_eff = torch.clamp(ust_24 / 0.035, min=2.0, max=20.0)
    rho_ch_u = (1.2 * 1.2e-3) * u_eff
    d_shf_raw = rho_ch_u * C.CP_D * dt_sst_24 * is_ocn_24
    dq_dt = torch.clamp(0.065 * 0.015 * torch.exp(0.065 * torch.clamp(sst_cell_t - 295.0, -30.0, 20.0)), min=2.0e-4, max=2.5e-3).view(-1, 1, 1)
    d_evap_raw = rho_ch_u * dq_dt * dt_sst_24 * is_ocn_24
    d_buoy_raw = (d_shf_raw / (1.2 * C.CP_D) + (0.608 * 290.0 / 1.2) * d_evap_raw) * (C.GRAVITY / 290.0) * is_ocn_24
    # Re-center strictly per cell so 24x24 microsurface mean equals MAML 4-tile mean
    d_shf = d_shf_raw - d_shf_raw.mean(dim=(-2, -1), keepdim=True)
    d_evap = d_evap_raw - d_evap_raw.mean(dim=(-2, -1), keepdim=True)
    d_buoy = d_buoy_raw - d_buoy_raw.mean(dim=(-2, -1), keepdim=True)

    # Apply gentle zero-horizontal-mean windward orographic vertical velocity forcing below 6 km
    w_oro = compute_microsurface_24_orographic_w(ms24, uhn0_t, vhn0_t, z_rel_t, cell_idx=t_idx_i)
    nz_c = int(z_rel_t.shape[0])
    if nz_c > 1 and sub_c.w.shape[0] > nz_c:
        alpha_oro = float(-math.expm1(-float(dt) / 900.0))
        oro_mask = (z_rel_t[1:nz_c] < 6000.0).to(sub_c.w.dtype).unsqueeze(-1).unsqueeze(-1)
        w_oro_i = 0.5 * (w_oro[: nz_c - 1] + w_oro[1:nz_c]) * oro_mask
        sub_c.w = torch.cat([sub_c.w[:1], sub_c.w[1:nz_c] + alpha_oro * w_oro_i, sub_c.w[nz_c:]], dim=0)

    return {
        "shf": project_24_to_periodic_crm(ms24, shf_24 + d_shf, cell_idx=t_idx_i),
        "evap": project_24_to_periodic_crm(ms24, evap_24 + d_evap, cell_idx=t_idx_i),
        "tau_x": project_24_to_periodic_crm(ms24, tx_24, cell_idx=t_idx_i),
        "tau_y": project_24_to_periodic_crm(ms24, ty_24, cell_idx=t_idx_i),
        "u_star": project_24_to_periodic_crm(ms24, ust_24, cell_idx=t_idx_i, preserve_bounds=True).clamp(min=0.0),
        "buoy_flux": project_24_to_periodic_crm(ms24, buoy_24 + d_buoy, cell_idx=t_idx_i),
    }


def _cell_to_sub(x: torch.Tensor, nc: int, n_sub: int) -> torch.Tensor:
    """Expand host `[..., nc]` tensor to flattened subcolumns `[..., nc * n_sub]`."""
    return x.unsqueeze(-1).expand(*x.shape, n_sub).reshape(*x.shape[:-1], nc * n_sub)


def _sub_to_cell(x: torch.Tensor, nc: int, n_sub: int) -> torch.Tensor:
    """Average flattened subcolumns `[..., nc * n_sub]` onto host cells `[..., nc]`."""
    return x.reshape(*x.shape[:-1], nc, n_sub).mean(dim=-1)


def _host_gwd_ke_heating_pure(
    theta_m: torch.Tensor,
    q_v: torch.Tensor,
    u_c: torch.Tensor,
    v_c: torch.Tensor,
    du_tot: torch.Tensor,
    dv_tot: torch.Tensor,
    ex_gwd: torch.Tensor,
    dt: float,
) -> torch.Tensor:
    """Fuse GWD kinetic-energy dissipation heating into a single pointwise kernel."""
    u_gwd_post = u_c + dt * du_tot
    v_gwd_post = v_c + dt * dv_tot
    de_gwd = torch.clamp(
        0.5 * ((u_c * u_c + v_c * v_c) - (u_gwd_post * u_gwd_post + v_gwd_post * v_gwd_post)),
        min=0.0,
    )
    dt_gwd = torch.clamp(de_gwd / C.CP_D, max=2.0)
    return theta_m + dt_gwd * (1.0 + C.RV_OVER_RD * q_v) / torch.clamp(ex_gwd, min=0.005)


def _host_post_fct_moist_pure(
    q_c_adv: torch.Tensor,
    q_i_adv: torch.Tensor,
    q_n: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Enforce cloud condensate conservation and non-negativity after host FCT advection."""
    qc_a = torch.clamp(q_c_adv, min=0.0)
    qi_a = torch.clamp(q_i_adv, min=0.0)
    qci_a = qc_a + qi_a
    sc_a = torch.clamp(q_n / torch.clamp(qci_a, min=1.0e-12), max=1.0)
    q_c = qc_a * sc_a
    q_i = qi_a * sc_a
    q_v = torch.clamp(q_n - q_c - q_i, min=0.0)
    return q_c, q_i, q_v


def _host_post_fct_6c_pure(
    qr: torch.Tensor,
    qs: torch.Tensor,
    qg: torch.Tensor,
    nr: torch.Tensor,
    ns: torch.Tensor,
    ng: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Clamp advected 6-class precipitation species and sum total precipitating water mass."""
    qr_a = torch.clamp(qr, min=0.0)
    qs_a = torch.clamp(qs, min=0.0)
    qg_a = torch.clamp(qg, min=0.0)
    nr_a = torch.clamp(nr, min=0.0)
    ns_a = torch.clamp(ns, min=0.0)
    ng_a = torch.clamp(ng, min=0.0)
    return qr_a, qs_a, qg_a, nr_a, ns_a, ng_a, qr_a + qs_a + qg_a


def _host_dyn_tend_and_drag_pure(
    theta_m: torch.Tensor,
    thm_pre: torch.Tensor,
    q_n: torch.Tensor,
    qn_pre: torch.Tensor,
    q_p: torch.Tensor,
    qp_pre: torch.Tensor,
    u_hn0: torch.Tensor,
    v_hn0: torch.Tensor,
    u_c0: torch.Tensor,
    v_c0: torch.Tensor,
    u_s0_i: torch.Tensor,
    v_s0_i: torch.Tensor,
    u_o_i: torch.Tensor,
    v_o_i: torch.Tensor,
    tx_i: torch.Tensor,
    ty_i: torch.Tensor,
    nc: int,
    n_sub: int,
    dt: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fuse host large-scale forcing tendencies and subcolumn surface-stress rotation."""
    dthm_o = (theta_m - thm_pre) / dt
    dqn_o = (q_n - qn_pre) / dt
    dqp_o = (q_p - qp_pre) / dt
    u_diff = u_s0_i - u_o_i
    v_diff = v_s0_i - v_o_i
    u_sp = u_diff + _cell_to_sub(u_hn0 - u_c0, nc, n_sub)
    v_sp = v_diff + _cell_to_sub(v_hn0 - v_c0, nc, n_sub)
    old_spd = torch.sqrt(u_diff * u_diff + v_diff * v_diff + 1.0e-4)
    tau_mag = torch.sqrt(tx_i * tx_i + ty_i * ty_i)
    drag_c = tau_mag / old_spd
    tx_n = -drag_c * u_sp
    ty_n = -drag_c * v_sp
    return dthm_o, dqn_o, dqp_o, u_sp, v_sp, tx_n, ty_n


def _sub_to_cell_matched(
    x: torch.Tensor,
    host_surf_type: torch.Tensor,
    sub_surf_type: torch.Tensor,
    nc: int,
    n_sub: int,
) -> torch.Tensor:
    """Average intensive subgrid fields over sub-tiles matching the parent cell surface type."""
    if n_sub <= 1:
        return x
    match_f = (sub_surf_type.view(nc, n_sub) == host_surf_type.unsqueeze(1)).to(x.dtype)
    cnt = match_f.sum(dim=-1, keepdim=True)
    w_sub = torch.where(cnt > 0.0, match_f / torch.clamp(cnt, min=1.0), torch.full_like(match_f, 1.0 / float(n_sub)))
    if x.ndim == 1:
        return (x.view(nc, n_sub) * w_sub).sum(dim=-1)
    return (x.view(*x.shape[:-1], nc, n_sub) * w_sub).sum(dim=-1)


def _sync_host_surface_from_subgrid(
    sfc_host: SurfaceState,
    sfc_sub: SurfaceState,
    nc: int,
    n_sub: int,
) -> None:
    """Mirror subcolumn MAML means (`sfc_sub`) back to host `[nc]` summary state (`sfc_host`).

    Matches sub-tile surface type against the parent cell surface type so coastal/island
    cells do not dilute intensive land or ocean traits by opposite-type sub-tiles.
    Batches all 1D `[nc*n_sub]` and 2D `[k, nc*n_sub]` float32 fields into at most 2 GPU reductions
    instead of ~85 per-field Python kernel launches.
    """
    m_sub = nc * n_sub
    match_f = (sfc_sub.surf_type.view(nc, n_sub) == sfc_host.surf_type.unsqueeze(1)).to(torch.float32)
    cnt = match_f.sum(dim=-1, keepdim=True)
    w_sub = torch.where(cnt > 0.0, match_f / torch.clamp(cnt, min=1.0), torch.full_like(match_f, 1.0 / float(n_sub)))
    t1_list: list[torch.Tensor] = []
    t1_dst: list[tuple[object, str]] = []
    t2_list: list[torch.Tensor] = []
    t2_meta: list[tuple[object, str, int]] = []
    for dst_obj, src_obj in ((sfc_host, sfc_sub), (sfc_host.bio, sfc_sub.bio)):
        for attr in dst_obj.__dataclass_fields__:
            if dst_obj is sfc_host and attr == "bio":
                continue
            val = getattr(src_obj, attr)
            if isinstance(val, torch.Tensor) and val.is_floating_point():
                if val.ndim == 1 and val.shape[0] == m_sub and val.dtype == torch.float32:
                    t1_list.append(val)
                    t1_dst.append((dst_obj, attr))
                elif val.ndim == 2 and val.shape[1] == m_sub and val.dtype == torch.float32:
                    t2_list.append(val)
                    t2_meta.append((dst_obj, attr, int(val.shape[0])))
                else:
                    setattr(dst_obj, attr, _sub_to_cell_matched(val, sfc_host.surf_type, sfc_sub.surf_type, nc, n_sub))
    if t1_list:
        m1 = (torch.stack(t1_list, dim=0).view(len(t1_list), nc, n_sub) * w_sub.unsqueeze(0)).sum(dim=-1)
        for i, (dst_obj, attr) in enumerate(t1_dst):
            setattr(dst_obj, attr, m1[i])
    if t2_list:
        m2 = (torch.cat(t2_list, dim=0).view(-1, nc, n_sub) * w_sub.unsqueeze(0)).sum(dim=-1)
        off = 0
        for dst_obj, attr, rows in t2_meta:
            setattr(dst_obj, attr, m2[off : off + rows])
            off += rows


def broadcast_host_surface_to_subgrid(model: AOBAState) -> None:
    """Broadcast host `[nc]` `model.sfc` & `bio` across all surface tiles in `model.sfc_sub`."""
    if model.sfc_sub is None:
        return
    nc = model.mesh.n_cells
    n_sub = resolve_crm_sfc_tiles(model.cfg)
    for attr in model.sfc.__dataclass_fields__:
        if attr == "bio":
            continue
        val = getattr(model.sfc, attr)
        if isinstance(val, torch.Tensor):
            setattr(model.sfc_sub, attr, _cell_to_sub(val, nc, n_sub).clone())
    for attr in model.sfc.bio.__dataclass_fields__:
        val = getattr(model.sfc.bio, attr)
        if isinstance(val, torch.Tensor):
            setattr(model.sfc_sub.bio, attr, _cell_to_sub(val, nc, n_sub).clone())


def _combine_ice_snow_for_radiation(
    qi: torch.Tensor,
    qs: torch.Tensor | None,
    re_i: float | torch.Tensor,
    re_snow_um: float | None = None,
    snow_rad_scale: float | None = None,
) -> tuple[torch.Tensor, float | torch.Tensor]:
    """Combine cloud ice (`q_i, r_e,i`) and prognostic snow (`q_s, r_e,s`) preserving total optical cross-section.

    Follows Waliser et al. (2011) & Li et al. (2014) (CESM2/CAM6 snow radiative effect) with a subgrid
    inhomogeneity scaling (`C.RAD_SNOW_OPT_FRAC`) so tropical deep-convective anvil snow traps LW
    realistically without over-cooling global OLR or polar LW_dn.
    """
    if qs is None:
        return qi, re_i
    re_s = float(C.RAD_RE_SNOW_UM if re_snow_um is None else re_snow_um)
    s_scale = float(C.RAD_SNOW_OPT_FRAC if snow_rad_scale is None else snow_rad_scale)
    qi_pos = torch.clamp(qi, min=0.0)
    qs_pos = s_scale * torch.clamp(qs, min=0.0)
    qi_tot = qi_pos + qs_pos
    re_i_t = re_i if isinstance(re_i, torch.Tensor) else torch.full_like(qi_tot, float(re_i))
    inv_re_eff = (qi_pos / torch.clamp(re_i_t, min=10.0) + qs_pos / re_s) / torch.clamp(qi_tot, min=1.0e-12)
    re_eff = torch.where(
        qi_tot > 1.0e-9,
        torch.clamp(1.0 / torch.clamp(inv_re_eff, min=1.0 / re_s), min=10.0, max=re_s),
        re_i_t,
    )
    return qi_tot, re_eff


def _scale_aware_cloud_sw_inhomog(base_chi: float, dx_rad_m: float) -> float:
    """Scale SW cloud optical inhomogeneity chi_SW with radiation column spacing (Cahalan et al., 1994)."""
    chi0 = min(max(float(base_chi), 0.1), 1.0)
    dx_km = max(float(dx_rad_m) * 1.0e-3, 0.05)
    return min(0.96, chi0 + (1.0 - chi0) * math.exp(-dx_km / 0.50))


def _get_tile_snow_for_rad(
    crm: CRMState,
    temp_c: torch.Tensor,
    col_sel: slice | torch.Tensor,
    nz: int,
    *,
    has_crm_stu: bool = False,
    n_sub: int = 0,
) -> torch.Tensor:
    """Return cold-phase precipitating snow mass `[nz, M]` aligned with `temp_c` for radiative optics."""
    if (not has_crm_stu) and getattr(crm, "q_s", None) is not None:
        q_raw = crm.q_s
        if q_raw.ndim == 4 and int(q_raw.shape[2] * q_raw.shape[3]) == 1 and (n_sub > 1 or int(temp_c.shape[-1]) > int(q_raw.shape[1])):
            n_sub_r = n_sub if n_sub > 1 else max(int(temp_c.shape[-1]) // max(int(q_raw.shape[1]), 1), 1)
            q_flat = q_raw.reshape(nz, int(q_raw.shape[1]), 1).expand(nz, int(q_raw.shape[1]), n_sub_r).reshape(nz, -1)
        else:
            q_flat = q_raw.reshape(nz, -1)
        return q_flat[:, col_sel]
    q_p_raw = crm.q_p
    if q_p_raw.ndim == 4 and int(q_p_raw.shape[2] * q_p_raw.shape[3]) == 1 and (n_sub > 1 or int(temp_c.shape[-1]) > int(q_p_raw.shape[1])):
        n_sub_r = n_sub if n_sub > 1 else max(int(temp_c.shape[-1]) // max(int(q_p_raw.shape[1]), 1), 1)
        q_p_flat = q_p_raw.reshape(nz, int(q_p_raw.shape[1]), 1).expand(nz, int(q_p_raw.shape[1]), n_sub_r).reshape(nz, -1)
    else:
        q_p_flat = q_p_raw.reshape(nz, -1)
    return torch.where(
        temp_c < C.T_FREEZE,
        q_p_flat[:, col_sel],
        torch.zeros_like(temp_c),
    )


def _compute_four_band_radiation_chunked(
    pres_c: torch.Tensor,
    pres_w: torch.Tensor,
    temp_c: torch.Tensor,
    temp_w: torch.Tensor,
    dz_c: torch.Tensor,
    rho_d_c: torch.Tensor,
    qv_c: torch.Tensor,
    qc_c: torch.Tensor,
    qi_c: torch.Tensor,
    t_sfc: torch.Tensor,
    albedo_vis: torch.Tensor,
    albedo_nir: torch.Tensor,
    mu0: torch.Tensor,
    s_toa: torch.Tensor,
    co2_ppmv: float,
    emiss_sfc: torch.Tensor,
    albedo_vis_dif: torch.Tensor,
    albedo_nir_dif: torch.Tensor,
    col_chunk: int,
    re_liq_um: float | torch.Tensor = 10.8,
    re_ice_um: float | torch.Tensor = 48.0,
    cloud_sw_inhomog: float = 0.46,
    q_dust_c: torch.Tensor | None = None,
    o3_vmr_c: torch.Tensor | None = None,
    o3_lw_coupling: bool = False,
    rad_scheme: str = "ckd",
    ch4_ppmv: float = CH4_PREIND_PPMV,
    n2o_ppmv: float = N2O_PREIND_PPMV,
    aero_opt: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    qc_sw_c: torch.Tensor | None = None,
    qi_sw_c: torch.Tensor | None = None,
    re_liq_sw_um: float | torch.Tensor | None = None,
    re_ice_sw_um: float | torch.Tensor | None = None,
    tica_sw_inv_fn: Any = None,
    cfc12eq_ppbv: float = 0.0,
    allow_cuda_graph: bool = True,
    do_lw: bool = True,
    q_rad_lw_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Evaluate 1D ICA radiative transfer across `[nz, m_sub]`, chunking when `m_sub > col_chunk`."""
    nz, m_sub = pres_c.shape
    chunk = max(col_chunk, 1)
    rkey = str(rad_scheme).strip().lower()
    use_rrtmgp = rkey == "rrtmgp"
    use_ckd_hd = rkey == "ckd_hd"
    use_ckd = rkey == "ckd"

    def _run_one_pass(
        sl: slice | None,
        qc_src: torch.Tensor,
        qi_src: torch.Tensor,
        re_l_src: float | torch.Tensor,
        re_i_src: float | torch.Tensor,
        do_sw: bool,
        do_lw: bool,
    ):
        if sl is None:
            pc, pw, tc, tw, dz, rh = pres_c, pres_w, temp_c, temp_w, dz_c, rho_d_c
            qv, qc, qi, ts = qv_c, qc_src, qi_src, t_sfc
            av, an, m0, st, em = albedo_vis, albedo_nir, mu0, s_toa, emiss_sfc
            avf, anf = albedo_vis_dif, albedo_nir_dif
            qd, o3 = q_dust_c, o3_vmr_c
            rel = re_l_src
            rei = re_i_src
            ao = aero_opt
        else:
            pc, pw, tc, tw, dz, rh = pres_c[:, sl], pres_w[:, sl], temp_c[:, sl], temp_w[:, sl], dz_c[:, sl], rho_d_c[:, sl]
            qv, qc, qi, ts = qv_c[:, sl], qc_src[:, sl], qi_src[:, sl], t_sfc[sl]
            av, an, m0, st, em = albedo_vis[sl], albedo_nir[sl], mu0[sl], s_toa[sl], emiss_sfc[sl]
            avf, anf = albedo_vis_dif[sl], albedo_nir_dif[sl]
            qd = q_dust_c[:, sl] if q_dust_c is not None else None
            o3 = o3_vmr_c[:, sl] if o3_vmr_c is not None else None
            rel = re_l_src[:, sl] if isinstance(re_l_src, torch.Tensor) else re_l_src
            rei = re_i_src[:, sl] if isinstance(re_i_src, torch.Tensor) else re_i_src
            ao = tuple(t[:, sl] for t in aero_opt) if aero_opt is not None else None

        # Pass cloud phase and effective radii directly to radiation schemes without
        # post-hoc dust phase overwriting or precipitable-water chi scaling.
        if not isinstance(rel, torch.Tensor):
            rel = torch.full_like(tc, float(rel))
        if not isinstance(rei, torch.Tensor):
            rei = torch.full_like(tc, float(rei))

        if use_rrtmgp:
            from aoba.radiation_rrtmgp import compute_rrtmgp_radiation

            return compute_rrtmgp_radiation(
                pres_c=pc, pres_w=pw, temp_c=tc, temp_w=tw, dz_c=dz, rho_d_c=rh,
                qv_c=qv, qc_c=qc, qi_c=qi, t_sfc=ts, albedo_vis=av, albedo_nir=an,
                mu0=m0, s_toa=st, co2_ppmv=co2_ppmv, ch4_ppmv=ch4_ppmv, n2o_ppmv=n2o_ppmv,
                emiss_sfc=em, re_liq_um=rel, re_ice_um=rei, cloud_sw_inhomog=cloud_sw_inhomog,
                albedo_vis_dif=avf, albedo_nir_dif=anf, q_dust_c=qd, o3_vmr_c=o3,
                o3_lw_coupling=o3_lw_coupling, aero_opt=ao, do_sw=do_sw, do_lw=do_lw,
                cfc12eq_ppbv=cfc12eq_ppbv,
            )
        if use_ckd_hd:
            from aoba.radiation_hd import compute_ckd_hd_radiation

            return compute_ckd_hd_radiation(
                pres_c=pc, pres_w=pw, temp_c=tc, temp_w=tw, dz_c=dz, rho_d_c=rh,
                qv_c=qv, qc_c=qc, qi_c=qi, t_sfc=ts, albedo_vis=av, albedo_nir=an,
                mu0=m0, s_toa=st, co2_ppmv=co2_ppmv, ch4_ppmv=ch4_ppmv, n2o_ppmv=n2o_ppmv,
                emiss_sfc=em, re_liq_um=rel, re_ice_um=rei, cloud_sw_inhomog=cloud_sw_inhomog,
                albedo_vis_dif=avf, albedo_nir_dif=anf, q_dust_c=qd, o3_vmr_c=o3,
                o3_lw_coupling=o3_lw_coupling, aero_opt=ao, do_sw=do_sw, do_lw=do_lw,
            )
        if use_ckd:
            from aoba.radiation_ckd import compute_ckd_radiation

            base = compute_ckd_radiation(
                pres_c=pc, pres_w=pw, temp_c=tc, temp_w=tw, dz_c=dz, rho_d_c=rh,
                qv_c=qv, qc_c=qc, qi_c=qi, t_sfc=ts, albedo_vis=av, albedo_nir=an,
                mu0=m0, s_toa=st, co2_ppmv=co2_ppmv, ch4_ppmv=ch4_ppmv, n2o_ppmv=n2o_ppmv,
                emiss_sfc=em, re_liq_um=rel, re_ice_um=rei, cloud_sw_inhomog=cloud_sw_inhomog,
                albedo_vis_dif=avf, albedo_nir_dif=anf, q_dust_c=qd, o3_vmr_c=o3,
                o3_lw_coupling=o3_lw_coupling, do_sw=do_sw, do_lw=do_lw,
            )
        else:
            from aoba.radiation import compute_four_band_radiation

            base = compute_four_band_radiation(
                pres_c=pc, pres_w=pw, temp_c=tc, temp_w=tw, dz_c=dz, rho_d_c=rh,
                qv_c=qv, qc_c=qc, qi_c=qi, t_sfc=ts, albedo_vis=av, albedo_nir=an,
                mu0=m0, s_toa=st, co2_ppmv=co2_ppmv, emiss_sfc=em,
                re_liq_um=rel, re_ice_um=rei, cloud_sw_inhomog=cloud_sw_inhomog,
                albedo_vis_dif=avf, albedo_nir_dif=anf, q_dust_c=qd, o3_vmr_c=o3,
                o3_lw_coupling=o3_lw_coupling, do_sw=do_sw, do_lw=do_lw,
            )
        if ao is not None:
            from aoba.radiation_hd import apply_aerosol_rad_delta

            return apply_aerosol_rad_delta(
                base, pc, tc, tw, dz, rh, ts, av, avf, m0 if do_sw else torch.zeros_like(m0),
                st if do_sw else torch.zeros_like(st), ao, emiss_sfc=em, albedo_nir=an, albedo_nir_dif=anf,
            )
        return base

    tica_split = qc_sw_c is not None and qi_sw_c is not None
    if chunk >= m_sub and not tica_split:
        if allow_cuda_graph and do_lw and can_use_cuda_graph(pres_c.device):
            has_rel_t = isinstance(re_liq_um, torch.Tensor)
            has_rei_t = isinstance(re_ice_um, torch.Tensor)
            has_qd_r = q_dust_c is not None
            has_o3_r = o3_vmr_c is not None
            has_ao_r = aero_opt is not None
            live_rad_in: list[torch.Tensor] = [
                pres_c, pres_w, temp_c, temp_w, dz_c, rho_d_c, qv_c, qc_c, qi_c,
                t_sfc, albedo_vis, albedo_nir, mu0, s_toa, emiss_sfc, albedo_vis_dif, albedo_nir_dif,
            ]
            if has_rel_t:
                assert isinstance(re_liq_um, torch.Tensor)
                live_rad_in.append(re_liq_um)
            if has_rei_t:
                assert isinstance(re_ice_um, torch.Tensor)
                live_rad_in.append(re_ice_um)
            if has_qd_r:
                assert q_dust_c is not None
                live_rad_in.append(q_dust_c)
            if has_o3_r:
                assert o3_vmr_c is not None
                live_rad_in.append(o3_vmr_c)
            if has_ao_r:
                assert aero_opt is not None
                live_rad_in.extend(aero_opt)

            def _rad_cg_body(ins: list[torch.Tensor]) -> list[torch.Tensor]:
                idx = 17
                rel_v = ins[idx] if has_rel_t else re_liq_um
                if has_rel_t:
                    idx += 1
                rei_v = ins[idx] if has_rei_t else re_ice_um
                if has_rei_t:
                    idx += 1
                qd_v = ins[idx] if has_qd_r else None
                if has_qd_r:
                    idx += 1
                o3_v = ins[idx] if has_o3_r else None
                if has_o3_r:
                    idx += 1
                ao_v = (ins[idx], ins[idx + 1], ins[idx + 2], ins[idx + 3]) if has_ao_r else None
                if not isinstance(rel_v, torch.Tensor):
                    rel_v = torch.full_like(ins[2], float(rel_v))
                if not isinstance(rei_v, torch.Tensor):
                    rei_v = torch.full_like(ins[2], float(rei_v))
                if use_rrtmgp:
                    from aoba.radiation_rrtmgp import compute_rrtmgp_radiation

                    ro = compute_rrtmgp_radiation(
                        pres_c=ins[0], pres_w=ins[1], temp_c=ins[2], temp_w=ins[3], dz_c=ins[4], rho_d_c=ins[5],
                        qv_c=ins[6], qc_c=ins[7], qi_c=ins[8], t_sfc=ins[9], albedo_vis=ins[10], albedo_nir=ins[11],
                        mu0=ins[12], s_toa=ins[13], co2_ppmv=co2_ppmv, ch4_ppmv=ch4_ppmv, n2o_ppmv=n2o_ppmv,
                        emiss_sfc=ins[14], re_liq_um=rel_v, re_ice_um=rei_v, cloud_sw_inhomog=cloud_sw_inhomog,
                        albedo_vis_dif=ins[15], albedo_nir_dif=ins[16], q_dust_c=qd_v, o3_vmr_c=o3_v,
                        o3_lw_coupling=o3_lw_coupling, aero_opt=ao_v, do_sw=True, do_lw=True,
                        cfc12eq_ppbv=cfc12eq_ppbv,
                    )
                elif use_ckd_hd:
                    from aoba.radiation_hd import compute_ckd_hd_radiation

                    ro = compute_ckd_hd_radiation(
                        pres_c=ins[0], pres_w=ins[1], temp_c=ins[2], temp_w=ins[3], dz_c=ins[4], rho_d_c=ins[5],
                        qv_c=ins[6], qc_c=ins[7], qi_c=ins[8], t_sfc=ins[9], albedo_vis=ins[10], albedo_nir=ins[11],
                        mu0=ins[12], s_toa=ins[13], co2_ppmv=co2_ppmv, ch4_ppmv=ch4_ppmv, n2o_ppmv=n2o_ppmv,
                        emiss_sfc=ins[14], re_liq_um=rel_v, re_ice_um=rei_v, cloud_sw_inhomog=cloud_sw_inhomog,
                        albedo_vis_dif=ins[15], albedo_nir_dif=ins[16], q_dust_c=qd_v, o3_vmr_c=o3_v,
                        o3_lw_coupling=o3_lw_coupling, aero_opt=ao_v, do_sw=True, do_lw=True,
                    )
                elif use_ckd:
                    from aoba.radiation_ckd import compute_ckd_radiation

                    ro = compute_ckd_radiation(
                        pres_c=ins[0], pres_w=ins[1], temp_c=ins[2], temp_w=ins[3], dz_c=ins[4], rho_d_c=ins[5],
                        qv_c=ins[6], qc_c=ins[7], qi_c=ins[8], t_sfc=ins[9], albedo_vis=ins[10], albedo_nir=ins[11],
                        mu0=ins[12], s_toa=ins[13], co2_ppmv=co2_ppmv, ch4_ppmv=ch4_ppmv, n2o_ppmv=n2o_ppmv,
                        emiss_sfc=ins[14], re_liq_um=rel_v, re_ice_um=rei_v, cloud_sw_inhomog=cloud_sw_inhomog,
                        albedo_vis_dif=ins[15], albedo_nir_dif=ins[16], q_dust_c=qd_v, o3_vmr_c=o3_v,
                        o3_lw_coupling=o3_lw_coupling, do_sw=True, do_lw=True,
                    )
                    if ao_v is not None:
                        from aoba.radiation_hd import apply_aerosol_rad_delta

                        ro = apply_aerosol_rad_delta(
                            ro, ins[0], ins[2], ins[3], ins[4], ins[5], ins[9], ins[10], ins[15],
                            ins[12], ins[13], ao_v, emiss_sfc=ins[14], albedo_nir=ins[11], albedo_nir_dif=ins[16],
                        )
                else:
                    from aoba.radiation import compute_four_band_radiation

                    ro = compute_four_band_radiation(
                        pres_c=ins[0], pres_w=ins[1], temp_c=ins[2], temp_w=ins[3], dz_c=ins[4], rho_d_c=ins[5],
                        qv_c=ins[6], qc_c=ins[7], qi_c=ins[8], t_sfc=ins[9], albedo_vis=ins[10], albedo_nir=ins[11],
                        mu0=ins[12], s_toa=ins[13], co2_ppmv=co2_ppmv, emiss_sfc=ins[14],
                        re_liq_um=rel_v, re_ice_um=rei_v, cloud_sw_inhomog=cloud_sw_inhomog,
                        albedo_vis_dif=ins[15], albedo_nir_dif=ins[16], q_dust_c=qd_v, o3_vmr_c=o3_v,
                        o3_lw_coupling=o3_lw_coupling, do_sw=True, do_lw=True,
                    )
                    if ao_v is not None:
                        from aoba.radiation_hd import apply_aerosol_rad_delta

                        ro = apply_aerosol_rad_delta(
                            ro, ins[0], ins[2], ins[3], ins[4], ins[5], ins[9], ins[10], ins[15],
                            ins[12], ins[13], ao_v, emiss_sfc=ins[14], albedo_nir=ins[11], albedo_nir_dif=ins[16],
                        )
                return [
                    ro.q_rad_net,
                    ro.sfc_sw1_dir_dn,
                    ro.sfc_sw1_dif_dn,
                    ro.sfc_sw2_dir_dn,
                    ro.sfc_sw2_dif_dn,
                    ro.lw_flux_dn[0],
                    ro.toa_olr,
                    ro.toa_asr,
                ]

            rad_g_key = (
                "rad_single_pass",
                rkey,
                nz,
                m_sub,
                round(float(co2_ppmv), 4),
                round(float(ch4_ppmv), 5),
                round(float(n2o_ppmv), 5),
                round(float(cfc12eq_ppbv), 5),
                round(float(cloud_sw_inhomog), 5),
                bool(o3_lw_coupling),
                has_rel_t,
                has_rei_t,
                None if has_rel_t else round(float(re_liq_um), 3),
                None if has_rei_t else round(float(re_ice_um), 3),
                has_qd_r,
                has_o3_r,
                has_ao_r,
            )
            cg_rad = run_cuda_graph_cached(
                rad_g_key, live_rad_in, _rad_cg_body,
                warmup_calls=0, clone_outputs=True, suppress_inner_graphs=True,
            )
            return tuple(cg_rad)  # type: ignore[return-value]

        rad = _run_one_pass(None, qc_c, qi_c, re_liq_um, re_ice_um, True, bool(do_lw))
        return (
            rad.q_rad_net if do_lw else rad.q_rad_sw,
            rad.sfc_sw1_dir_dn,
            rad.sfc_sw1_dif_dn,
            rad.sfc_sw2_dir_dn,
            rad.sfc_sw2_dif_dn,
            rad.lw_flux_dn[0],
            rad.toa_olr,
            rad.toa_asr,
        )

    dev, dt = pres_c.device, pres_c.dtype
    q_rad_sw_buf = torch.empty((nz, m_sub), device=dev, dtype=dt) if tica_split else None
    q_rad = torch.empty((nz, m_sub), device=dev, dtype=dt)
    sw1_dir = torch.empty(m_sub, device=dev, dtype=dt)
    sw1_dif = torch.empty(m_sub, device=dev, dtype=dt)
    sw2_dir = torch.empty(m_sub, device=dev, dtype=dt)
    sw2_dif = torch.empty(m_sub, device=dev, dtype=dt)
    lw_dn = torch.empty(m_sub, device=dev, dtype=dt)
    olr = torch.empty(m_sub, device=dev, dtype=dt)
    asr = torch.empty(m_sub, device=dev, dtype=dt)

    rel_sw = re_liq_um if re_liq_sw_um is None else re_liq_sw_um
    rei_sw = re_ice_um if re_ice_sw_um is None else re_ice_sw_um

    for i0 in range(0, m_sub, chunk):
        i1 = min(i0 + chunk, m_sub)
        sl = slice(i0, i1)
        if tica_split:
            if do_lw:
                rad_lw = _run_one_pass(sl, qc_c, qi_c, re_liq_um, re_ice_um, False, True)
                q_rad[:, sl] = rad_lw.q_rad_lw
                if q_rad_lw_out is not None:
                    q_rad_lw_out[:, sl] = rad_lw.q_rad_lw
                lw_dn[sl] = rad_lw.lw_flux_dn[0]
                olr[sl] = rad_lw.toa_olr
            else:
                q_rad[:, sl] = 0.0
                lw_dn[sl] = 0.0
                olr[sl] = 0.0
            rad_sw = _run_one_pass(sl, qc_sw_c, qi_sw_c, rel_sw, rei_sw, True, False)  # type: ignore[arg-type]
            assert q_rad_sw_buf is not None
            q_rad_sw_buf[:, sl] = rad_sw.q_rad_sw
            sw1_dir[sl] = rad_sw.sfc_sw1_dir_dn
            sw1_dif[sl] = rad_sw.sfc_sw1_dif_dn
            sw2_dir[sl] = rad_sw.sfc_sw2_dir_dn
            sw2_dif[sl] = rad_sw.sfc_sw2_dif_dn
            asr[sl] = rad_sw.toa_asr
        else:
            rad = _run_one_pass(sl, qc_c, qi_c, re_liq_um, re_ice_um, True, bool(do_lw))
            q_rad[:, sl] = rad.q_rad_net if do_lw else rad.q_rad_sw
            if q_rad_lw_out is not None:
                q_rad_lw_out[:, sl] = rad.q_rad_lw if do_lw else 0.0
            sw1_dir[sl] = rad.sfc_sw1_dir_dn
            sw1_dif[sl] = rad.sfc_sw1_dif_dn
            sw2_dir[sl] = rad.sfc_sw2_dir_dn
            sw2_dif[sl] = rad.sfc_sw2_dif_dn
            lw_dn[sl] = rad.lw_flux_dn[0]
            olr[sl] = rad.toa_olr
            asr[sl] = rad.toa_asr

    if tica_split and q_rad_sw_buf is not None:
        if tica_sw_inv_fn is not None:
            q_rad_sw_buf = tica_sw_inv_fn(q_rad_sw_buf)
        q_rad = q_rad + q_rad_sw_buf

    return q_rad, sw1_dir, sw1_dif, sw2_dir, sw2_dif, lw_dn, olr, asr


def _prepare_tica_sw_rad_args(
    enabled: bool,
    rho_rad: torch.Tensor,
    qc_unsh: torch.Tensor,
    qi_unsh: torch.Tensor,
    nc_rad: torch.Tensor | None,
    ni_rad: torch.Tensor | None,
    qs_rad: torch.Tensor | None,
    use_2m_re: bool,
    re_liq_fb: float,
    re_ice_fb: float,
    z_rel_c: torch.Tensor,
    mu0_cell: torch.Tensor,
    hour_angle_cell: torch.Tensor,
    lat_cell: torch.Tensor,
    sin_dec: float,
    cos_dec: float,
    n_cells: int,
    ny: int,
    nx: int,
    crm_dx: float,
    combine_snow_fn: Any,
    diag_re_fn: Any,
) -> tuple[
    torch.Tensor,
    torch.Tensor | None,
    float | torch.Tensor,
    float | torch.Tensor,
    torch.Tensor | None,
    float | torch.Tensor | None,
    float | torch.Tensor | None,
    Any,
]:
    """Compute unshifted LW and optional SW-only TICA shifted cloud inputs plus inverse SW heating transform."""
    if use_2m_re and nc_rad is not None and ni_rad is not None:
        re_l_lw, re_i_lw = diag_re_fn(rho_rad, qc_unsh, qi_unsh, nc_rad, ni_rad, re_liq_fallback=re_liq_fb, re_ice_fallback=re_ice_fb)
    else:
        re_l_lw, re_i_lw = re_liq_fb, re_ice_fb
    qi_lw, re_i_lw = combine_snow_fn(qi_unsh, qs_rad, re_i_lw)

    if not enabled or ny * nx <= 1:
        return qi_lw, None, re_l_lw, re_i_lw, None, None, None, None

    from aoba.radiation_hd import apply_3d_tica_cloud_shift, apply_3d_tica_sw_heating_inverse

    extras: list[torch.Tensor] = []
    idx_nc = idx_ni = idx_qs = -1
    if use_2m_re and nc_rad is not None and ni_rad is not None:
        idx_nc = len(extras)
        extras.append(nc_rad)
        idx_ni = len(extras)
        extras.append(ni_rad)
    if qs_rad is not None:
        idx_qs = len(extras)
        extras.append(qs_rad)

    shifted = apply_3d_tica_cloud_shift(
        qc_unsh, qi_unsh, z_rel_c, mu0_cell, hour_angle_cell, n_cells, ny, nx, crm_dx,
        lat_cell=lat_cell, sin_dec=sin_dec, cos_dec=cos_dec, extra_fields=tuple(extras),
    )
    qc_sw, qi_sw_raw = shifted[0], shifted[1]
    if use_2m_re and idx_nc >= 0 and idx_ni >= 0:
        re_l_sw, re_i_sw = diag_re_fn(
            rho_rad, qc_sw, qi_sw_raw, shifted[2 + idx_nc], shifted[2 + idx_ni],
            re_liq_fallback=re_liq_fb, re_ice_fallback=re_ice_fb,
        )
    else:
        re_l_sw, re_i_sw = re_liq_fb, re_ice_fb
    qs_sw = shifted[2 + idx_qs] if idx_qs >= 0 else None
    qi_sw, re_i_sw = combine_snow_fn(qi_sw_raw, qs_sw, re_i_sw)

    def _inv_sw(q_sw: torch.Tensor) -> torch.Tensor:
        return apply_3d_tica_sw_heating_inverse(
            q_sw, z_rel_c, mu0_cell, hour_angle_cell, n_cells, ny, nx, crm_dx,
            lat_cell=lat_cell, sin_dec=sin_dec, cos_dec=cos_dec,
        )

    return qi_lw, qc_sw, re_l_lw, re_i_lw, qi_sw, re_l_sw, re_i_sw, _inv_sw


def _scale_cloud_for_rad_distill(
    qc: torch.Tensor,
    qi_lw: torch.Tensor,
    re_l: float | torch.Tensor,
    re_i: float | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Scale cloud liquid and ice+snow mixing ratios by effective-radius optical-depth proxies."""
    rl_s: float | torch.Tensor = (
        10.0 / torch.clamp(re_l.to(device=qc.device, dtype=qc.dtype), min=2.0, max=60.0)
        if isinstance(re_l, torch.Tensor)
        else 10.0 / min(max(float(re_l), 2.0), 60.0)
    )
    ri_s: float | torch.Tensor = (
        30.0 / torch.clamp(re_i.to(device=qi_lw.device, dtype=qi_lw.dtype), min=5.0, max=200.0)
        if isinstance(re_i, torch.Tensor)
        else 30.0 / min(max(float(re_i), 5.0), 200.0)
    )
    return qc * rl_s, qi_lw * ri_s


def _estimate_student_re_liq(
    rho_c: torch.Tensor,
    qc_c: torch.Tensor,
    ccn_3d_cell: torch.Tensor | None,
    ccn_2d_cell: torch.Tensor | None,
    is_ocean_sub: torch.Tensor,
    q_dust_cell_sl: torch.Tensor | None,
    cell_idx: slice | torch.Tensor,
    n_sub: int,
    re_liq_fallback: float,
    *,
    f_cld_cell: torch.Tensor | None = None,
    qke_sub: torch.Tensor | None = None,
    f_sub_min: float = 1.0 / 576.0,
) -> torch.Tensor:
    """Estimate Martin et al. (1994) 2-moment liquid effective radius `[um]` on OSSP student columns.

    Matches the teacher droplet-activation CCN coupling (`AOBA Formulation Sec. 8.7`;
    `microphysics_6class.py`) when prognostic 2-moment `n_c` is absent on student subcolumns,
    reconstructing in-cloud liquid water content from the student cloud fraction `f_cld_cell`
    and scaling activated CCN by the turbulence-derived updraft factor `w_mod(qke)`.
    """
    nz, m_sub = int(rho_c.shape[0]), int(rho_c.shape[1])
    n_cells = max(m_sub // max(n_sub, 1), 1)
    if f_cld_cell is not None and n_sub > 1:
        # Exact inversion of sub-tile dilution in `crm_student_tile`
        f_cld_c = torch.clamp(f_cld_cell.to(device=rho_c.device, dtype=rho_c.dtype), min=0.0, max=1.0)
        f_tile_c = torch.clamp(f_cld_c, min=1.0 / float(n_sub), max=1.0)
        f_sub_c = torch.clamp(f_cld_c / f_tile_c, min=max(float(f_sub_min), 1.0e-4), max=1.0)
        f_sub_s = _cell_to_sub(f_sub_c, n_cells, n_sub)
        qc_eff = qc_c / f_sub_s
    else:
        qc_eff = qc_c
    if qke_sub is not None:
        w_eff = torch.sqrt(torch.clamp((2.0 / 3.0) * qke_sub.to(device=rho_c.device, dtype=rho_c.dtype), min=0.0))
        w_t = torch.clamp(w_eff, min=0.05, max=20.0)
        w_mod: float | torch.Tensor = torch.clamp(torch.pow(w_t / 0.4, 0.25), min=0.5, max=2.0)
    else:
        w_mod = 1.0
    if ccn_3d_cell is not None:
        ccn_m3 = _cell_to_sub(ccn_3d_cell[:, cell_idx], n_cells, n_sub)
    elif ccn_2d_cell is not None:
        ccn_m3 = _cell_to_sub(ccn_2d_cell[cell_idx], n_cells, n_sub).view(1, m_sub).expand(nz, m_sub)
    else:
        is_ocn = is_ocean_sub.to(dtype=rho_c.dtype).view(1, m_sub)
        ccn_cm3 = is_ocn * CCN_OCEAN_BASE_CM3 + (1.0 - is_ocn) * CCN_LAND_BASE_CM3
        if q_dust_cell_sl is not None:
            qd_sub = _cell_to_sub(q_dust_cell_sl, n_cells, n_sub)
            ccn_cm3 = ccn_cm3 + CCN_DUST_SCALE_CM3 * torch.clamp(qd_sub * 1.0e7, 0.0, 5.0)
        else:
            ccn_cm3 = ccn_cm3.expand(nz, m_sub)
        ccn_m3 = ccn_cm3 * 1.0e6
    # Match Teacher microphysics_6class.py (15-600 cm^-3 with pressure-weighted background floor and w_mod)
    p_rat = torch.clamp(rho_c * (C.R_D * 270.0 / 101325.0), min=0.05, max=1.05)
    is_ocn_e = is_ocean_sub.to(dtype=rho_c.dtype).view(1, m_sub)
    ccn_bg_cm3 = 0.65 * (is_ocn_e * 42.0 + (1.0 - is_ocn_e) * 105.0) * torch.pow(p_rat, 1.8)
    if q_dust_cell_sl is not None:
        qd_sub_bg = _cell_to_sub(q_dust_cell_sl, n_cells, n_sub)
        ccn_bg_cm3 = ccn_bg_cm3 + 0.35 * CCN_DUST_SCALE_CM3 * torch.clamp(qd_sub_bg * 1.0e7, 0.0, 5.0)
    ccn_m3_eff = torch.clamp(torch.maximum(ccn_m3 * w_mod, ccn_bg_cm3 * w_mod * 1.0e6), min=1.5e7, max=6.0e8)
    nc_est = ccn_m3_eff / torch.clamp(rho_c, min=0.05)
    qc_diag = torch.where(qc_c > 1.0e-7, qc_eff, torch.zeros_like(qc_c))
    re_l, _ = diagnose_cloud_effective_radii(
        rho_c, qc_diag, qc_diag, nc_est, None,
        re_liq_fallback=re_liq_fallback, re_ice_fallback=44.0,
    )
    return re_l


def _estimate_student_re_ice(
    rho_c: torch.Tensor,
    qi_c: torch.Tensor,
    ni_sub_sl: torch.Tensor | None,
    re_ice_fallback: float,
) -> float | torch.Tensor:
    """Diagnose 2-moment cloud ice effective radius `[um]` on OSSP student columns when `n_i` is available."""
    if ni_sub_sl is None:
        return re_ice_fallback
    _, re_i = diagnose_cloud_effective_radii(
        rho_c, qi_c, qi_c, None, ni_sub_sl,
        re_liq_fallback=10.8, re_ice_fallback=re_ice_fallback,
    )
    return re_i


def _get_tile_ni_for_rad(
    ni_raw: torch.Tensor | None,
    col_sel: slice | torch.Tensor,
    nz: int,
    m_target: int,
    *,
    n_sub: int = 0,
) -> torch.Tensor | None:
    """Slice/expand prognostic cloud-ice number `[nz, ...]` to align with `[nz, m_target]`."""
    if ni_raw is None:
        return None
    if ni_raw.ndim == 4 and int(ni_raw.shape[2] * ni_raw.shape[3]) == 1 and m_target > int(ni_raw.shape[1]):
        n_sub_r = n_sub if n_sub > 1 else max(m_target // max(int(ni_raw.shape[1]), 1), 1)
        ni_flat = ni_raw.reshape(nz, int(ni_raw.shape[1]), 1).expand(nz, int(ni_raw.shape[1]), n_sub_r).reshape(nz, -1)
    else:
        ni_flat = ni_raw.reshape(nz, -1)
    return ni_flat[:, col_sel]


def _slice_rad_arg(arg: Any, sl: Any) -> Any:
    """Slice a 1D/2D subcolumn radiation tensor along its column axis, passing through None/scalars."""
    if arg is None or not isinstance(arg, torch.Tensor):
        return arg
    return arg[:, sl] if arg.ndim == 2 else arg[sl]


def _train_and_shadow_rad_distill_from_teachers(
    rad_state: Any,
    cfg: AOBAConfig,
    step_count: int,
    *,
    pres_t: torch.Tensor,
    pres_w_t: torch.Tensor,
    temp_t: torch.Tensor,
    temp_w_t: torch.Tensor,
    dz_t: torch.Tensor,
    rho_t: torch.Tensor,
    qv_t: torch.Tensor,
    qc_t: torch.Tensor,
    qi_lw_t: torch.Tensor,
    re_l_t: float | torch.Tensor,
    re_i_t: float | torch.Tensor,
    t_rad_t: torch.Tensor,
    alb_vd_t: torch.Tensor,
    alb_vf_t: torch.Tensor,
    alb_nd_t: torch.Tensor,
    alb_nf_t: torch.Tensor,
    emiss_t: torch.Tensor,
    mu0_t: torch.Tensor,
    s_toa_t: torch.Tensor,
    co2_rad_now: float,
    ch4_rad_now: float,
    n2o_rad_now: float,
    cfc12_rad_now: float,
    qd_t: torch.Tensor | None,
    o3_t: torch.Tensor | None,
    ao_t: tuple[torch.Tensor, ...] | None,
    q_rad_t: torch.Tensor,
    sw1d_t: torch.Tensor,
    sw1f_t: torch.Tensor,
    sw2d_t: torch.Tensor,
    sw2f_t: torch.Tensor,
    lwd_t: torch.Tensor,
    olr_t: torch.Tensor,
    asr_t: torch.Tensor,
    has_tica: bool,
    land_mask_t: torch.Tensor | None,
    t_cell_sub_t: torch.Tensor | None,
    max_tr: int,
    n_grad_steps: int,
    extract_fn: Any,
    shadow_fn: Any,
    pack_fn: Any,
    train_fn: Any,
    cloud_sw_inhomog_use: float | None = None,
    q_rad_lw_t: torch.Tensor | None = None,
    is_strat_t: torch.Tensor | None = None,
) -> None:
    """Extract optically scaled features, shadow-eval, and train `rad_distill` on matched 1D-ICA targets."""
    m_tot = int(pres_t.shape[1])
    if m_tot > max_tr:
        stride_p = max(1, (m_tot // max_tr) | 1)
        while math.gcd(stride_p, m_tot) > 1:
            stride_p += 2
        tr_s: Any = (
            int(step_count) * 1315423911
            + torch.arange(max_tr, device=pres_t.device, dtype=torch.int64) * stride_p
        ) % m_tot
    else:
        tr_s = slice(None)

    pres_s = pres_t[:, tr_s]
    temp_s = temp_t[:, tr_s]
    dz_s = dz_t[:, tr_s]
    rho_s = rho_t[:, tr_s]
    qv_s = qv_t[:, tr_s]
    qc_s = qc_t[:, tr_s]
    qi_lw_s = qi_lw_t[:, tr_s]
    re_l_s = _slice_rad_arg(re_l_t, tr_s)
    re_i_s = _slice_rad_arg(re_i_t, tr_s)
    t_rad_s = t_rad_t[tr_s]
    alb_vd_s, alb_vf_s = alb_vd_t[tr_s], alb_vf_t[tr_s]
    alb_nd_s, alb_nf_s = alb_nd_t[tr_s], alb_nf_t[tr_s]
    emiss_s, mu0_s, s_toa_s = emiss_t[tr_s], mu0_t[tr_s], s_toa_t[tr_s]
    qd_s = qd_t[:, tr_s] if qd_t is not None else None
    o3_s = o3_t[:, tr_s] if o3_t is not None else None
    ao_s = tuple(a[:, tr_s] for a in ao_t) if ao_t is not None else None
    is_strat_s = is_strat_t[tr_s] if is_strat_t is not None else None

    x_rt, cp_rt_raw, s_inc_rt = extract_fn(
        pres_s, temp_s, dz_s, rho_s, qv_s, qc_s, qi_lw_s,
        t_rad_s, alb_vd_s, alb_vf_s, alb_nd_s, alb_nf_s,
        emiss_s, mu0_s, s_toa_s,
        co2_ppmv=co2_rad_now, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now,
        o3_vmr_c=o3_s, q_dust_c=qd_s,
        tau_aero_sw_c=(ao_s[0] if ao_s is not None else None),
        tau_aero_abs_sw_c=(torch.clamp(ao_s[0] - ao_s[1], min=0.0) if ao_s is not None else None),
        asym_aero_sw_c=(ao_s[2] if ao_s is not None else None),
        tau_aero_lw_c=(ao_s[3] if ao_s is not None else None),
        re_liq_c=re_l_s,
        re_ice_c=re_i_s,
    )

    # Under 3D TICA, teacher SW targets include neighbor-column clouds invisible to a single-column MLP.
    # Recompute exact 1D-ICA targets on the subsampled training columns so single-column inputs and
    # targets stay physically consistent while teacher CRM cells keep full 3D-TICA radiative heating.
    if has_tica:
        use_lw_reuse = q_rad_lw_t is not None
        qr_t_run, s1d_tgt, s1f_tgt, s2d_tgt, s2f_tgt, lwd_t_run, olr_t_run, asr_tgt = (
            _compute_four_band_radiation_chunked(
                pres_c=pres_s, pres_w=pres_w_t[:, tr_s], temp_c=temp_s, temp_w=temp_w_t[:, tr_s],
                dz_c=dz_s, rho_d_c=rho_s, qv_c=qv_s, qc_c=qc_s, qi_c=qi_lw_s,
                t_sfc=t_rad_s, albedo_vis=alb_vd_s, albedo_nir=alb_nd_s,
                mu0=mu0_s, s_toa=s_toa_s, co2_ppmv=co2_rad_now, emiss_sfc=emiss_s,
                albedo_vis_dif=alb_vf_s, albedo_nir_dif=alb_nf_s, col_chunk=cfg.rad_col_chunk,
                re_liq_um=re_l_s, re_ice_um=re_i_s,
                cloud_sw_inhomog=(float(cloud_sw_inhomog_use) if cloud_sw_inhomog_use is not None else cfg.cloud_sw_inhomog),
                q_dust_c=qd_s, o3_vmr_c=o3_s, o3_lw_coupling=cfg.o3_lw_coupling,
                rad_scheme=cfg.rad_scheme, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now,
                cfc12eq_ppbv=cfc12_rad_now, aero_opt=ao_s, allow_cuda_graph=False,
                do_lw=(not use_lw_reuse),
            )
        )
        if use_lw_reuse:
            assert q_rad_lw_t is not None
            qr_tgt = q_rad_lw_t[:, tr_s] + qr_t_run
            lwd_tgt, olr_tgt = lwd_t[tr_s], olr_t[tr_s]
        else:
            qr_tgt, lwd_tgt, olr_tgt = qr_t_run, lwd_t_run, olr_t_run
    else:
        qr_tgt, s1d_tgt, s1f_tgt = q_rad_t[:, tr_s], sw1d_t[tr_s], sw1f_t[tr_s]
        s2d_tgt, s2f_tgt, lwd_tgt = sw2d_t[tr_s], sw2f_t[tr_s], lwd_t[tr_s]
        olr_tgt, asr_tgt = olr_t[tr_s], asr_t[tr_s]

    if bool(cfg.enable_distill_shadow_diag):
        shadow_fn(
            rad_state, x_rt, cp_rt_raw, s_inc_rt,
            alb_vd_s, alb_vf_s, alb_nd_s, alb_nf_s, emiss_s, t_rad_s,
            q_rad_t=qr_tgt, sw1d_t=s1d_tgt, sw1f_t=s1f_tgt,
            sw2d_t=s2d_tgt, sw2f_t=s2f_tgt, lwd_t=lwd_tgt, olr_t=olr_tgt, asr_t=asr_tgt,
            land_mask_sub=(land_mask_t[tr_s] if land_mask_t is not None else None),
            t_cell_idx_sub=(t_cell_sub_t[tr_s] if t_cell_sub_t is not None else None),
            step_count=step_count,
            mu0=mu0_s,
            is_strat=is_strat_s,
        )

    cp_rt, cs_rt, tqr_rt, ts_rt = pack_fn(
        cp_rt_raw, s_inc_rt,
        alb_vd_s, alb_vf_s, alb_nd_s, alb_nf_s, emiss_s, t_rad_s,
        qr_tgt, s1d_tgt, s1f_tgt, s2d_tgt, s2f_tgt, lwd_tgt, olr_tgt, asr_tgt,
        mu0=mu0_s,
    )
    train_fn(rad_state, x_rt, cp_rt, cs_rt, tqr_rt, ts_rt, n_grad_steps=n_grad_steps, is_strat_fresh=is_strat_s)


# ---------------------------------------------------------------------------
# 1. Orbital Solar Geometry (Berger, 1978; Davis et al., 2017, Eqs. 2-9)
# ---------------------------------------------------------------------------
def _compute_solar_declination_sincos(
    t_sec: float,
    obliquity_deg: float = C.OBLIQUITY_DEG,
    eccentricity: float = C.ECCENTRICITY,
    perihelion_deg: float = C.PERIHELION_LON_DEG,
) -> tuple[float, float]:
    """Return instantaneous `(sin_declination, cos_declination)` from orbital elements."""
    yr_sec = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
    frac_yr = (t_sec % yr_sec) / yr_sec
    eps_rad = math.radians(obliquity_deg)
    omega_rad = math.radians(perihelion_deg)
    e = eccentricity
    nu0 = -omega_rad
    e_anom0 = 2.0 * math.atan(math.sqrt((1.0 - e) / (1.0 + e)) * math.tan(0.5 * nu0))
    m_anom = e_anom0 - e * math.sin(e_anom0) + 2.0 * math.pi * frac_yr
    # Exact Newton Kepler solver E - e sin(E) = M
    e_anom = m_anom + e * math.sin(m_anom)
    for _ in range(3):
        e_anom = e_anom - (e_anom - e * math.sin(e_anom) - m_anom) / max(1.0 - e * math.cos(e_anom), 1.0e-8)
    nu = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(0.5 * e_anom), math.sqrt(1.0 - e) * math.cos(0.5 * e_anom))
    sin_dec = math.sin(eps_rad) * math.sin(nu + omega_rad)
    cos_dec = math.sqrt(max(1.0 - sin_dec * sin_dec, 0.0))
    return sin_dec, cos_dec


def compute_orbital_insolation(
    t_sec: float,
    lat_rad: torch.Tensor,
    lon_rad: torch.Tensor,
    solar_constant: float = C.SOLAR_CONSTANT,
    obliquity_deg: float = C.OBLIQUITY_DEG,
    eccentricity: float = C.ECCENTRICITY,
    perihelion_deg: float = C.PERIHELION_LON_DEG,
    t_diurnal_sec: float | None = None,
    diurnal_cycle: bool = True,
    day_period_sec: float = C.SECONDS_PER_DAY,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute instantaneous `(cos_zenith, s_toa_eff, hour_angle_rad)` from orbital elements.

    `t_sec = 0` corresponds to Vernal Equinox (`lambda_s = 0`) at `00:00 UTC`.
    """
    yr_sec = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
    frac_yr = (t_sec % yr_sec) / yr_sec
    eps_rad = math.radians(obliquity_deg)
    omega_rad = math.radians(perihelion_deg)
    e = eccentricity

    # Mean anomaly M relative to perihelion (Vernal Equinox lambda = 0 -> true anomaly nu_0 = -omega)
    nu0 = -omega_rad
    e_anom0 = 2.0 * math.atan(math.sqrt((1.0 - e) / (1.0 + e)) * math.tan(0.5 * nu0))
    m0 = e_anom0 - e * math.sin(e_anom0)
    m_anom = m0 + 2.0 * math.pi * frac_yr

    # Exact 3-iteration Newton Kepler solver E - e sin(E) = M (accurate for all e in [0, 0.8])
    e_anom = m_anom + e * math.sin(m_anom)
    for _ in range(3):
        e_anom = e_anom - (e_anom - e * math.sin(e_anom) - m_anom) / max(1.0 - e * math.cos(e_anom), 1.0e-8)
    nu = 2.0 * math.atan2(math.sqrt(1.0 + e) * math.sin(0.5 * e_anom), math.sqrt(1.0 - e) * math.cos(0.5 * e_anom))
    lam_solar = nu + omega_rad
    dist_fac = ((1.0 + e * math.cos(nu)) / (1.0 - e * e)) ** 2
    sin_dec = math.sin(eps_rad) * math.sin(lam_solar)
    cos_dec = math.sqrt(max(1.0 - sin_dec * sin_dec, 0.0))

    # Local solar hour angle h in [-pi, pi]: h == 0 at local solar noon!
    day_sec = max(float(day_period_sec), 1.0)
    t_diur = t_sec if t_diurnal_sec is None else t_diurnal_sec
    frac_day = (t_diur % day_sec) / day_sec
    h_raw = 2.0 * math.pi * frac_day + lon_rad - math.pi
    hour_angle = torch.atan2(torch.sin(h_raw), torch.cos(h_raw))

    if diurnal_cycle:
        mu0_raw = torch.sin(lat_rad) * sin_dec + torch.cos(lat_rad) * cos_dec * torch.cos(hour_angle)
        mu0 = torch.clamp(mu0_raw, min=0.0)
    else:
        tan_lat = torch.tan(torch.clamp(lat_rad, -1.55, 1.55))
        tan_dec = sin_dec / max(cos_dec, 1.0e-6)
        h0 = torch.acos(torch.clamp(-tan_lat * tan_dec, -1.0, 1.0))
        mu0_mean = (h0 * torch.sin(lat_rad) * sin_dec + torch.cos(lat_rad) * cos_dec * torch.sin(h0)) / math.pi
        mu0 = torch.clamp(mu0_mean, min=0.0)
    s_toa = torch.full_like(mu0, solar_constant * dist_fac)
    return mu0, s_toa, hour_angle


def _device_ctx(dev: torch.device):
    """Context manager selecting `dev` on CUDA backends while preserving active device on exit."""
    return torch.cuda.device(dev) if dev.type == "cuda" else contextlib.nullcontext()


def _default_lloyd_iters(glevel: int) -> int:
    """Choose default Lloyd smoothing iterations preserving glevel<=7 caches while accelerating g>=8."""
    g = int(glevel)
    if g <= 7:
        return 10
    if g == 8:
        return 4
    return 2


def resolve_ocean_device(cfg: AOBAConfig, atm_device: torch.device | str) -> torch.device:
    """Resolve the compute device for the 3D OGCM and ocean coupler from `cfg.ocean_device`."""
    atm_dev = torch.device(atm_device)
    if str(getattr(cfg, "ocean_mode", "ogcm_3d")).strip().lower() != "ogcm_3d":
        return atm_dev
    raw = str(getattr(cfg, "ocean_device", "same") or "same").strip().lower()
    if raw in ("", "same", "host", "inherit"):
        return atm_dev
    if raw == "auto":
        if atm_dev.type == "cuda" and torch.cuda.is_available() and torch.cuda.device_count() > 1:
            atm_idx = atm_dev.index if atm_dev.index is not None else 0
            ocn_idx = (atm_idx + 1) % int(torch.cuda.device_count())
            return torch.device(f"cuda:{ocn_idx}")
        return atm_dev
    return torch.device(raw)


# ---------------------------------------------------------------------------
# 2. Model Initialization
# ---------------------------------------------------------------------------
def init_aoba_model(
    cfg: AOBAConfig | None = None,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> AOBAState:
    """Initialize global SCVT mesh, Earth2014 boundaries, atmosphere, 1:1 CRM, land, & Ekman ocean."""
    if cfg is None:
        cfg = AOBAConfig()
    from aoba.planetary_presets import apply_planet_constants, resolve_planet_preset_config

    if str(cfg.planet_preset).strip().lower() != "earth":
        cfg = resolve_planet_preset_config(cfg)
    apply_planet_constants(cfg.planet_preset)
    dev = torch.device(device)
    if dev.type == "cuda":
        clear_cuda_graph_cache(dev.index)
    resolve_runtime_chunks(cfg, device=dev)

    is_planar = str(getattr(cfg, "domain_mode", "global")).strip().lower() == "planar_hex"
    if is_planar:
        mesh = build_planar_diamond_scvt_mesh(
            nx=int(getattr(cfg, "planar_nx", 32)),
            ny=int(getattr(cfg, "planar_ny", 32)),
            dx_m=float(getattr(cfg, "planar_dx", 0.0)),
            glevel=int(cfg.glevel),
            lat_deg=float(getattr(cfg, "planar_lat_deg", 0.0)),
            surface_mode=str(getattr(cfg, "planar_surface", "ocean")),
            omega=cfg.omega,
            beta_plane=bool(getattr(cfg, "planar_beta_plane", False)),
            ocean_depth_m=float(getattr(cfg, "planar_ocean_depth_m", 4000.0)),
            device=dev,
            dtype=dtype,
        )
    else:
        mesh = build_scvt_mesh(
            glevel=cfg.glevel,
            n_lloyd_iter=_default_lloyd_iters(cfg.glevel),
            use_earth2014=cfg.use_earth2014,
            earth2014_dir=cfg.earth2014_dir,
            earth2014_stride=cfg.earth2014_stride,
            omega=cfg.omega,
            device=dev,
            dtype=dtype,
            planet_preset=cfg.planet_preset,
        )
    configure_highres_device_policy(dev, mesh.n_cells, cfg.nz)
    vgrid = build_vertical_grid(
        nz=cfg.nz,
        z_top=cfg.z_top,
        dz_min=cfg.dz_min,
        z_sponge_base=cfg.z_sponge_base,
        tau_sponge_min=cfg.tau_sponge_min,
        terrain_scale_exp=cfg.terrain_scale_exp,
        device=dev,
        dtype=dtype,
    )
    cfg.atmos_grid_mode = normalize_atmos_grid_mode(getattr(cfg, "atmos_grid_mode", "ac"))
    cfg.ocean_grid_mode = normalize_ocean_grid_mode(getattr(cfg, "ocean_grid_mode", "bc"))
    is_mars = str(cfg.planet_preset).strip().lower() == "mars_like"
    if is_planar:
        from aoba.scvt_dynamics import GlobalAtmosState
        from aoba.thermodynamics import rcemip_analytic_sounding

        sst_p = float(getattr(cfg, "planar_sst_k", 300.0))
        z_c64 = vgrid.zeta_c.detach().cpu().to(torch.float64)
        z_w64 = vgrid.zeta_w.detach().cpu().to(torch.float64)
        prof_p = rcemip_analytic_sounding(z_c64, z_w64, sst=sst_p, p_sfc=101480.0)
        temp_p64 = prof_p["temp_c"].clone()
        qv_p64 = prof_p["qv_c"].clone()
        nz_p = vgrid.nz
        nc_p = mesh.n_cells
        ne_p = mesh.n_edges
        dz0_p = float(z_c64[0] - z_w64[0])
        tv0_p = temp_p64[0] * (1.0 + C.RV_OVER_RD * qv_p64[0]) / (1.0 + qv_p64[0])
        p_col64 = torch.empty(nz_p, dtype=torch.float64)
        p_col64[0] = 101480.0 * torch.exp(-C.GRAVITY * dz0_p / (C.R_D * tv0_p))
        rho_col64 = p_col64.clone()
        rho_col64[0] = p_col64[0] / (C.R_D * temp_p64[0] * (1.0 + C.RV_OVER_RD * qv_p64[0]))
        for kk in range(1, nz_p):
            dz_wk = float(z_c64[kk] - z_c64[kk - 1])
            rt_b = rho_col64[kk - 1] * (1.0 + qv_p64[kk - 1])
            fac_k = (1.0 + qv_p64[kk]) / (C.R_D * temp_p64[kk] * (1.0 + C.RV_OVER_RD * qv_p64[kk]))
            p_col64[kk] = (p_col64[kk - 1] - 0.5 * dz_wk * C.GRAVITY * rt_b) / (1.0 + 0.5 * dz_wk * C.GRAVITY * fac_k)
            rho_col64[kk] = p_col64[kk] / (C.R_D * temp_p64[kk] * (1.0 + C.RV_OVER_RD * qv_p64[kk]))
        thm_col64 = (C.P_REF / (C.R_D * rho_col64)) * torch.pow(p_col64 / C.P_REF, 1.0 / C.GAMMA_D)
        rho_p = rho_col64.to(dtype=dtype).to(device=dev).view(nz_p, 1).expand(nz_p, nc_p).clone()
        thm_p = thm_col64.to(dtype=dtype).to(device=dev).view(nz_p, 1).expand(nz_p, nc_p).clone()
        gen_p = torch.Generator(device="cpu")
        gen_p.manual_seed(42)
        h_noise = (torch.rand((min(3, nz_p), nc_p), generator=gen_p, dtype=torch.float32) - 0.5) * 0.10
        h_noise = (h_noise - h_noise.mean(dim=-1, keepdim=True)).to(device=dev, dtype=dtype)
        thm_p[: h_noise.shape[0]] = thm_p[: h_noise.shape[0]] + h_noise
        qv_p = qv_p64.to(dtype=dtype).to(device=dev).view(nz_p, 1).expand(nz_p, nc_p).clone()
        z_zeros_c = torch.zeros((nz_p, nc_p), device=dev, dtype=dtype)
        atmos = GlobalAtmosState(
            rho_d=rho_p,
            u_edge=torch.zeros((nz_p, ne_p), device=dev, dtype=dtype),
            w=torch.zeros((nz_p + 1, nc_p), device=dev, dtype=dtype),
            theta_m=thm_p,
            q_n=qv_p.clone(),
            q_p=z_zeros_c.clone(),
            q_v=qv_p,
            q_c=z_zeros_c.clone(),
            q_i=z_zeros_c.clone(),
            z_w=vgrid.zeta_w.view(nz_p + 1, 1).expand(nz_p + 1, nc_p).clone(),
            z_c=vgrid.zeta_c.view(nz_p, 1).expand(nz_p, nc_p).clone(),
            dz_c=vgrid.dzeta_c.view(nz_p, 1).expand(nz_p, nc_p).clone(),
            grid_mode=cfg.atmos_grid_mode,
            u_xyz=torch.zeros((3, nz_p, nc_p), device=dev, dtype=dtype) if cfg.atmos_grid_mode in ("a", "ac") else None,
        )
    else:
        atmos = init_global_hydrostatic_atmosphere(
            mesh,
            vgrid,
            t_eq_sfc=225.0 if is_mars else 300.0,
            dt_pole=45.0 if is_mars else 35.0,
            p_sl=C.P_REF if is_mars else 101325.0,
            moist=not is_mars,
            baroclinic_pert=True,
            grid_mode=cfg.atmos_grid_mode,
        )
    if cfg.enable_dust:
        atmos.q_dust = torch.zeros_like(atmos.q_n)

    nz = cfg.nz
    nc = mesh.n_cells
    ny_full, nx_full = resolve_effective_crm_grid(cfg)
    n_crm_full = ny_full * nx_full
    ny_t, nx_t = resolve_crm_sfc_tile_grid(ny_full, nx_full, getattr(cfg, "crm_sfc_tiles", 0))
    n_sub = ny_t * nx_t
    m_sub = nc * n_sub
    is_ogcm_only = str(cfg.ocean_mode).strip().lower() == "ogcm_only"
    use_pool = use_sparse_crm_pool(cfg, nc)
    ny, nx = (ny_t, nx_t) if use_pool else (ny_full, nx_full)
    n_crm = ny * nx
    m_crm = nc * n_crm
    shape4 = (nz, nc, ny, nx)

    # Initialize host-mean surface summary `[nc]` & subgrid MAML surface `[nc * ny * nx]`
    if is_planar or str(cfg.ocean_mode).strip().lower() == "fixed_sst":
        sst_p0 = float(getattr(cfg, "planar_sst_k", 300.0))
        t_sfc_lat = torch.full((nc,), sst_p0, device=dev, dtype=dtype)
        sfc = init_surface_state(
            mesh.surf_type, z_topo=mesh.z_topo, t_init=sst_p0, sigma_topo=mesh.sigma_topo, h_ml_ocean=cfg.h_ml_ocean,
        )
        sfc.t_ocean_ml.fill_(sst_p0)
        if is_ogcm_only and str(getattr(cfg, "ogcm_forcing_path", "")).strip().lower().startswith("idealized:double_gyre"):
            from aoba.ocean_atmos_forcing import eval_idealized_double_gyre_forcing

            t_ctr = sst_p0 if (275.0 <= sst_p0 <= 296.0) else 289.15
            _, _, t_star_init = eval_idealized_double_gyre_forcing(mesh, t_center_k=t_ctr)
            sfc.t_ocean_ml = torch.where(mesh.surf_type == SURF_OCEAN, t_star_init.to(dtype=dtype, device=dev), sfc.t_ocean_ml)
        sfc.m_seaice.zero_()
        sfc.swe_seaice.zero_()
        land_m_h = mesh.surf_type == SURF_LAND
        if bool(land_m_h.any().item()):
            sfc.bio.lai = torch.where(land_m_h, torch.full_like(sfc.bio.lai, 3.5), sfc.bio.lai)
            sfc.bio.h_canopy = torch.where(land_m_h, torch.full_like(sfc.bio.h_canopy, 18.0), sfc.bio.h_canopy)
    else:
        t_sfc_lat = 301.0 - 40.0 * (torch.sin(mesh.lat_cell) ** 2) - 0.0065 * torch.clamp(mesh.z_topo, min=0.0)
        sfc = init_surface_state(
            mesh.surf_type, z_topo=mesh.z_topo, t_init=293.15, sigma_topo=mesh.sigma_topo, h_ml_ocean=cfg.h_ml_ocean,
        )
        s2_h = torch.sin(mesh.lat_cell) ** 2
        t_ocn_raw_h = 301.85 - 23.5 * s2_h - 18.5 * (s2_h * s2_h) / (0.23 + s2_h)
        polar_cold = (mesh.surf_type == SURF_OCEAN) & (t_ocn_raw_h < C.T_FREEZE_OCEAN)
        sfc.t_ocean_ml = torch.where(
            polar_cold,
            torch.full_like(t_ocn_raw_h, C.T_FREEZE_OCEAN),
            torch.where(
                mesh.surf_type == SURF_OCEAN,
                torch.clamp(t_ocn_raw_h, min=C.T_FREEZE_OCEAN + 0.2),
                sfc.t_ocean_ml,
            ),
        )
        sfc.t_canopy = t_sfc_lat.clone()
        sfc.t_soil = t_sfc_lat.unsqueeze(0).expand_as(sfc.t_soil).clone()
        sfc.t_soil_deep = t_sfc_lat.clone()
        sfc.t_gnd_skin = t_sfc_lat.clone()
        sfc.t_leaf_sun = t_sfc_lat.clone()
        sfc.t_leaf_sh = t_sfc_lat.clone()
        from aoba.surface import _default_aquifer_mm
        sfc.w_aquifer_mm = _default_aquifer_mm(sfc.surf_type, sfc.w_liq_soil, sfc.w_ice_soil, sfc.t_soil)
        sfc.m_seaice = torch.where(
            polar_cold,
            torch.clamp((C.T_FREEZE_OCEAN - t_ocn_raw_h) * 950.0, min=460.0, max=2800.0),
            torch.zeros_like(t_ocn_raw_h),
        )
    if str(cfg.planet_preset).strip().lower() != "earth":
        from aoba.planetary_presets import apply_planet_initial_surface

        apply_planet_initial_surface(sfc, cfg.planet_preset)
        mesh.surf_type = sfc.surf_type.clone()
        mesh.ocean_frac = (sfc.surf_type == SURF_OCEAN).to(mesh.ocean_frac.dtype)
        mesh.z_topo = sfc.z_topo.clone()
        mesh.sigma_topo = sfc.sigma_topo.clone()

    ocn = init_ekman_ocean_state(sfc)
    ocn_mesh: SCVTMesh | None = None
    ocn_sfc: SurfaceState | None = None
    ocn_coupler: object | None = None
    ocn_dev = resolve_ocean_device(cfg, dev)
    eff_ocn_glevel = int(cfg.ocean_glevel) if int(cfg.ocean_glevel) > 0 else int(cfg.glevel)
    use_indep_ocn = (not is_planar) and _is_ogcm_3d_mode(cfg.ocean_mode) and (
        (int(cfg.ocean_glevel) > 0 and eff_ocn_glevel != int(cfg.glevel)) or (ocn_dev != dev)
    )
    if use_indep_ocn:
        from aoba.ocean_coupler import build_ocean_atmos_coupler, ocn_to_atm_mean

        with _device_ctx(ocn_dev):
            ocn_mesh = build_scvt_mesh(
                glevel=eff_ocn_glevel,
                n_lloyd_iter=_default_lloyd_iters(eff_ocn_glevel),
                use_earth2014=cfg.use_earth2014,
                earth2014_dir=cfg.earth2014_dir,
                earth2014_stride=cfg.earth2014_stride,
                omega=cfg.omega,
                device=ocn_dev,
                dtype=dtype,
                planet_preset=cfg.planet_preset,
            )
            ocn_coupler = build_ocean_atmos_coupler(mesh, ocn_mesh, device=ocn_dev)
            t_ocn_lat = 301.0 - 40.0 * (torch.sin(ocn_mesh.lat_cell) ** 2) - 0.0065 * torch.clamp(ocn_mesh.z_topo, min=0.0)
            ocn_sfc = init_surface_state(
                ocn_mesh.surf_type, z_topo=ocn_mesh.z_topo, t_init=293.15,
                sigma_topo=ocn_mesh.sigma_topo, h_ml_ocean=cfg.h_ml_ocean,
            )
            s2_f = torch.sin(ocn_mesh.lat_cell) ** 2
            t_ocn_raw_f = 301.85 - 23.5 * s2_f - 18.5 * (s2_f * s2_f) / (0.23 + s2_f)
            polar_ocn = (ocn_mesh.surf_type == SURF_OCEAN) & (t_ocn_raw_f < C.T_FREEZE_OCEAN)
            ocn_sfc.t_ocean_ml = torch.where(
                polar_ocn,
                torch.full_like(t_ocn_raw_f, C.T_FREEZE_OCEAN),
                torch.where(
                    ocn_mesh.surf_type == SURF_OCEAN,
                    torch.clamp(t_ocn_raw_f, min=C.T_FREEZE_OCEAN + 0.2),
                    ocn_sfc.t_ocean_ml,
                ),
            )
            ocn_sfc.m_seaice = torch.where(
                polar_ocn,
                torch.clamp((C.T_FREEZE_OCEAN - t_ocn_raw_f) * 950.0, min=460.0, max=2800.0),
                torch.zeros_like(t_ocn_raw_f),
            )
            if str(cfg.planet_preset).strip().lower() != "earth":
                from aoba.planetary_presets import apply_planet_initial_surface

                apply_planet_initial_surface(ocn_sfc, cfg.planet_preset)
            ogcm = init_ogcm_state(ocn_sfc, ocn_mesh, nz_ocn=cfg.ocean_nz, grid_mode=cfg.ocean_grid_mode)
            if bool(cfg.enable_ocean_bgc):
                from aoba.ocean_bgc import init_ocean_bgc_state

                ogcm.bgc = init_ocean_bgc_state(
                    ogcm.wet_c, ogcm.h_c, ogcm.z_c, ocn_mesh.area_cell,
                    enable_marine_microbial_loop=bool(getattr(cfg, "enable_marine_microbial_loop", False)),
                )
            if bool(cfg.enable_seaice_evp_itd):
                from aoba.seaice_evp import init_seaice_evp_state

                ogcm.seaice_evp = init_seaice_evp_state(ocn_sfc, ocn_mesh)
        # Synchronize initial host SST & sea ice with exact area-weighted fine-ocean mean
        sfc.t_ocean_ml = ocn_to_atm_mean(ocn_coupler, ocn_sfc.t_ocean_ml, fallback_atm=sfc.t_ocean_ml)
        sfc.m_seaice = ocn_to_atm_mean(ocn_coupler, ocn_sfc.m_seaice, fallback_atm=sfc.m_seaice)
        sfc.swe_seaice = ocn_to_atm_mean(ocn_coupler, ocn_sfc.swe_seaice, fallback_atm=sfc.swe_seaice)
        sfc.h_ocean_ml = ocn_to_atm_mean(ocn_coupler, ocn_sfc.h_ocean_ml, fallback_atm=sfc.h_ocean_ml)
    else:
        ogcm = (
            init_ogcm_state(sfc, mesh, nz_ocn=cfg.ocean_nz, grid_mode=cfg.ocean_grid_mode)
            if _is_ogcm_3d_mode(cfg.ocean_mode)
            else None
        )
        if ogcm is not None and bool(cfg.enable_ocean_bgc):
            from aoba.ocean_bgc import init_ocean_bgc_state

            ogcm.bgc = init_ocean_bgc_state(
                ogcm.wet_c, ogcm.h_c, ogcm.z_c, mesh.area_cell,
                enable_marine_microbial_loop=bool(getattr(cfg, "enable_marine_microbial_loop", False)),
            )
        if ogcm is not None and bool(cfg.enable_seaice_evp_itd):
            from aoba.seaice_evp import init_seaice_evp_state

            ogcm.seaice_evp = init_seaice_evp_state(sfc, mesh)

    if _is_ogcm_3d_mode(cfg.ocean_mode):
        configure_highres_device_policy(
            ocn_dev,
            ocn_mesh.n_cells if ocn_mesh is not None else mesh.n_cells,
            cfg.ocean_nz,
        )

    sfc_sub = init_surface_state(
        _cell_to_sub(mesh.surf_type, nc, n_sub),
        z_topo=_cell_to_sub(mesh.z_topo, nc, n_sub),
        sigma_topo=_cell_to_sub(mesh.sigma_topo, nc, n_sub),
        t_init=(float(getattr(cfg, "planar_sst_k", 300.0)) if (is_planar or str(cfg.ocean_mode).strip().lower() == "fixed_sst") else 293.15),
        h_ml_ocean=cfg.h_ml_ocean,
    )
    if is_planar or str(cfg.ocean_mode).strip().lower() == "fixed_sst":
        sst_s0 = float(getattr(cfg, "planar_sst_k", 300.0))
        sfc_sub.t_ocean_ml.fill_(sst_s0)
        sfc_sub.m_seaice.zero_()
        sfc_sub.swe_seaice.zero_()
        land_m_s = sfc_sub.surf_type == SURF_LAND
        if bool(land_m_s.any().item()):
            sfc_sub.bio.lai = torch.where(land_m_s, torch.full_like(sfc_sub.bio.lai, 3.5), sfc_sub.bio.lai)
            sfc_sub.bio.h_canopy = torch.where(land_m_s, torch.full_like(sfc_sub.bio.h_canopy, 18.0), sfc_sub.bio.h_canopy)
    if (
        (not is_planar)
        and bool(getattr(cfg, "use_soil_texture", True))
        and bool(cfg.use_earth2014)
        and str(cfg.planet_preset).strip().lower() == "earth"
    ):
        try:
            from aoba.soil_texture import sample_soil_texture_for_mesh
            from aoba.surface import attach_soil_texture

            _sand_c, _clay_c = sample_soil_texture_for_mesh(
                mesh, soil_texture_dir=cfg.soil_texture_dir, device=dev, dtype=dtype,
            )
            attach_soil_texture(sfc, _sand_c, _clay_c)
            attach_soil_texture(
                sfc_sub,
                _sand_c.unsqueeze(2).expand(_sand_c.shape[0], nc, n_sub).reshape(_sand_c.shape[0], m_sub).contiguous(),
                _clay_c.unsqueeze(2).expand(_clay_c.shape[0], nc, n_sub).reshape(_clay_c.shape[0], m_sub).contiguous(),
            )
        except Exception as exc:
            print(f"[AOBA Warning] Failed to load SoilGrids texture ({exc}); using uniform loam fallback.", flush=True)

    # Initialize 1:1 embedded 3D CRM state `[Nz, N_cells, Ny, Nx]` synchronized to host columns
    u_init, v_init = get_atmos_cell_winds(mesh, atmos)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(123)
    noise = (torch.rand((3, nc, ny, nx), generator=gen, dtype=torch.float32) - 0.5) * 0.10
    noise = (noise - mean_2d(noise, keepdim=True)).to(device=dev, dtype=dtype)

    thm_crm = atmos.theta_m.view(nz, nc, 1, 1).expand(shape4).clone()
    thm_crm[:3] = thm_crm[:3] + noise

    crm = CRMState(
        rho_d=atmos.rho_d.view(nz, nc, 1, 1).expand(shape4).clone(),
        u=u_init.view(nz, nc, 1, 1).expand(shape4).clone(),
        v=v_init.view(nz, nc, 1, 1).expand(shape4).clone(),
        w=torch.zeros((nz + 1, nc, ny, nx), device=dev, dtype=dtype),
        theta_m=thm_crm,
        q_n=atmos.q_n.view(nz, nc, 1, 1).expand(shape4).clone(),
        q_p=torch.zeros(shape4, device=dev, dtype=dtype),
        q_v=atmos.q_v.view(nz, nc, 1, 1).expand(shape4).clone(),
        q_c=torch.zeros(shape4, device=dev, dtype=dtype),
        q_i=torch.zeros(shape4, device=dev, dtype=dtype),
        qke=torch.full(shape4, 2.0 * TKE_MIN, device=dev, dtype=dtype),
        dx=float(cfg.crm_dx) * float(nx_full // nx) if use_pool else float(cfg.crm_dx),
        dy=float(cfg.crm_dx) * float(ny_full // ny) if use_pool else float(cfg.crm_dx),
        f_coriolis=mesh.f_cell.clone(),
    )
    _mp_init = str(cfg.microphysics_scheme).strip().lower()
    if _mp_init in ("two_moment", "six_class_2m"):
        crm.n_c = torch.zeros_like(crm.q_c)
        crm.n_i = torch.zeros_like(crm.q_i)
        if _mp_init == "six_class_2m":
            from aoba.microphysics_6class import init_six_class_hydrometeors

            init_six_class_hydrometeors(crm)

    def _make_clim(n_pts: int, include_monthly: bool) -> ClimateAccumulator:
        z = torch.zeros(n_pts, device=dev, dtype=dtype)
        if include_monthly:
            return ClimateAccumulator(
                day_precip_mm=z.clone(),
                day_pet_mm=z.clone(),
                day_ppfd_mol=z.clone(),
                day_temp_sum=z.clone(),
                day_vpd_sum=z.clone(),
                day_t_min=torch.full_like(z, 400.0),
                day_steps=0,
                month_temp_sum_c=torch.zeros((12, n_pts), device=dev, dtype=dtype),
                month_precip_mm=torch.zeros((12, n_pts), device=dev, dtype=dtype),
                month_temp_comp=torch.zeros((12, n_pts), device=dev, dtype=dtype),
                month_precip_comp=torch.zeros((12, n_pts), device=dev, dtype=dtype),
                month_steps=torch.zeros((12, 1), device=dev, dtype=dtype),
                month_days_accum=torch.zeros((12, 1), device=dev, dtype=dtype),
                last_month_idx=-1,
            )
        return ClimateAccumulator(
            day_precip_mm=z.clone(),
            day_pet_mm=z.clone(),
            day_ppfd_mol=z.clone(),
            day_temp_sum=z.clone(),
            day_vpd_sum=z.clone(),
            day_t_min=torch.full_like(z, 400.0),
            day_steps=0,
        )

    ozone_state = None
    if str(cfg.o3_mode).strip().lower() == "prognostic":
        from aoba.ozone_chemistry import init_prognostic_ozone_state

        pres_init_oz, _, _ = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
        ozone_state = init_prognostic_ozone_state(pres_init_oz, atmos.rho_d, atmos.dz_c)

    model = AOBAState(
        cfg=cfg,
        mesh=mesh,
        vgrid=vgrid,
        atmos=atmos,
        crm=crm,
        sfc=sfc,
        ocn=ocn,
        ogcm=ogcm,
        ocn_mesh=ocn_mesh,
        ocn_sfc=ocn_sfc,
        ocn_coupler=ocn_coupler,
        clim=_make_clim(nc, include_monthly=True),
        sfc_sub=sfc_sub,
        clim_sub=_make_clim(m_sub, include_monthly=False),
        icesheet=init_icesheet_state(mesh) if cfg.enable_dynamic_icesheet else None,
        river=(
            __import__("aoba.river_routing", fromlist=["init_river_routing_state"]).init_river_routing_state(mesh, device=dev)
            if bool(cfg.enable_river_routing)
            else None
        ),
        lakes=(
            __import__("aoba.lakes", fromlist=["init_dynamic_lake_state"]).init_dynamic_lake_state(
                mesh,
                init_fill_frac=float(cfg.lake_init_fill_frac),
                max_frac=float(cfg.lake_max_frac),
                max_depth_m=float(cfg.lake_max_depth_m),
                device=dev,
                dtype=atmos.q_n.dtype,
            )
            if bool(cfg.enable_dynamic_lakes)
            else None
        ),
        land_carbon=None,
        aerosols=(
            __import__("aoba.aerosols", fromlist=["init_natural_aerosol_state"]).init_natural_aerosol_state(
                nz, nc, device=dev, dtype=atmos.q_n.dtype,
                enable_mam4_aerosols=bool(getattr(cfg, "enable_mam4_aerosols", False)),
            )
            if (bool(cfg.enable_natural_aerosols) or bool(cfg.enable_anthro_aerosols))
            else None
        ),
        ozone=ozone_state,
        calendar=AobaCalendar(
            start_date=cfg.start_date,
            calendar_type=cfg.calendar_type,
            insolation_mode=cfg.insolation_mode,
            fixed_insolation_date=cfg.fixed_insolation_date,
            diurnal_cycle=cfg.diurnal_cycle,
            seconds_per_day=C.SECONDS_PER_DAY,
        ),
        co2_series=resolve_co2_series(
            co2_mode=cfg.co2_mode,
            co2_ppmv=cfg.co2_ppmv,
            co2_scenario=cfg.co2_scenario,
            co2_csv_path=cfg.co2_csv_path,
        ),
        o3_provider=resolve_ozone_provider(
            o3_mode=cfg.o3_mode,
            o3_file_path=cfg.o3_file_path,
        ),
    )
    if model.aerosols is not None and (bool(cfg.enable_aerosol_budget) or bool(cfg.enable_radionuclide_tracers)):
        from aoba.aerosols import init_aerosol_budget, init_radionuclide_tracers

        if bool(getattr(cfg, "enable_mam4_aerosols", False)):
            warnings.warn("enable_aerosol_budget and enable_radionuclide_tracers are not used with enable_mam4_aerosols", stacklevel=2)
        else:
            if bool(cfg.enable_aerosol_budget):
                init_aerosol_budget(model.aerosols)
            if bool(cfg.enable_radionuclide_tracers):
                init_radionuclide_tracers(model.aerosols, mesh.lat_cell)
    if model.aerosols is not None and bool(cfg.enable_so2_tracer):
        if bool(getattr(cfg, "enable_mam4_aerosols", False)):
            warnings.warn("enable_so2_tracer is not used with enable_mam4_aerosols", stacklevel=2)
        else:
            if not bool(cfg.enable_aerosol_rainout):
                warnings.warn("enable_so2_tracer without enable_aerosol_rainout has no in-cloud oxidation", stacklevel=2)
            from aoba.so2_chemistry import init_so2_tracers

            init_so2_tracers(model.aerosols, diagnose_pressure_temperature_rh(model.atmos.rho_d, model.atmos.theta_m, model.atmos.q_v)[0])
    if str(cfg.ocean_mode).strip().lower() == "prescribed_sst":
        from aoba.ocean_prescribed import init_prescribed_ocean_state, step_prescribed_ocean

        model.prescribed_ocean = init_prescribed_ocean_state(
            mesh,
            amip_sst_path=str(getattr(cfg, "amip_sst_path", "")),
            start_date=str(getattr(cfg, "start_date", "")),
            device=dev,
        )
        step_prescribed_ocean(
            model.prescribed_ocean,
            sfc,
            decimal_year=model.calendar.decimal_year_at(model.sim_time_sec),
            sst_offset_k=float(getattr(cfg, "amip_sst_offset_k", 0.0)),
        )
    if is_ogcm_only:
        from aoba.ocean_atmos_forcing import init_prescribed_atmos_state

        _ocn_m_init = ocn_mesh if ocn_mesh is not None else mesh
        model.prescribed_atmos = init_prescribed_atmos_state(
            _ocn_m_init,
            ogcm_forcing_path=str(getattr(cfg, "ogcm_forcing_path", "")),
            start_date=str(getattr(cfg, "start_date", "")),
            planet_preset=str(cfg.planet_preset),
            device=dev,
        )
    broadcast_host_surface_to_subgrid(model)
    if bool(cfg.enable_lulcc):
        from aoba.lulcc_forcing import eval_lulcc_fields, init_lulcc_inventory
        from aoba.maml_land_subgrid import distribute_lulcc_to_maml_tiles, init_maml_subgrid_land_state

        if model.maml_land is None:
            model.maml_land = init_maml_subgrid_land_state(model.sfc_sub.surf_type, model.sfc_sub.sigma_topo, nc, n_sub)
        if model.lulcc_inventory is None:
            model.lulcc_inventory = init_lulcc_inventory(
                mesh,
                scenario=str(cfg.lulcc_scenario),
                custom_path=str(cfg.lulcc_path),
                sigma_topo_cell=mesh.sigma_topo,
                device=dev,
                dtype=atmos.q_n.dtype,
            )
        _dec_yr_init = model.calendar.decimal_year_at(model.sim_time_sec)
        if bool(getattr(cfg, "enable_maml_urban", False)):
            from aoba.lulcc_forcing import eval_lulcc_fields_with_urban

            _fc_i, _fp_i, _fi_i, _nf_i, _fu_i = eval_lulcc_fields_with_urban(
                model.lulcc_inventory,
                decimal_year=_dec_yr_init,
                device=dev,
                dtype=atmos.q_n.dtype,
            )
            if model.lulcc_f_urban is None or model.lulcc_f_urban.shape != _fu_i.shape or model.lulcc_f_urban.device != _fu_i.device:
                model.lulcc_f_urban = _fu_i.clone()
            else:
                model.lulcc_f_urban.copy_(_fu_i)
            distribute_lulcc_to_maml_tiles(
                model.maml_land,
                _fc_i, _fp_i, _fi_i, _nf_i,
                model.sfc_sub.surf_type, nc, n_sub,
                f_urban_cell=model.lulcc_f_urban,
            )
            model.sfc_sub.f_urban = model.maml_land.f_urban
            model.sfc.f_urban = _sub_to_cell(model.maml_land.f_urban, nc, n_sub) if model.maml_land.f_urban is not None else None
        else:
            _fc_i, _fp_i, _fi_i, _nf_i = eval_lulcc_fields(
                model.lulcc_inventory,
                decimal_year=_dec_yr_init,
                device=dev,
                dtype=atmos.q_n.dtype,
            )
            distribute_lulcc_to_maml_tiles(
                model.maml_land,
                _fc_i, _fp_i, _fi_i, _nf_i,
                model.sfc_sub.surf_type, nc, n_sub,
            )
        model.sfc_sub.f_crop = model.maml_land.f_crop
        model.sfc_sub.f_pasture = model.maml_land.f_pasture
        model.sfc.f_crop = _sub_to_cell(model.maml_land.f_crop, nc, n_sub) if model.maml_land.f_crop is not None else None
        model.sfc.f_pasture = _sub_to_cell(model.maml_land.f_pasture, nc, n_sub) if model.maml_land.f_pasture is not None else None
        if model.sfc_sub.f_crop is not None or model.sfc_sub.f_pasture is not None:
            _fc0 = torch.clamp(model.sfc_sub.f_crop, 0.0, 1.0) if model.sfc_sub.f_crop is not None else torch.zeros_like(model.sfc_sub.bio.lai)
            _fp0 = torch.clamp(model.sfc_sub.f_pasture, 0.0, 1.0) if model.sfc_sub.f_pasture is not None else torch.zeros_like(model.sfc_sub.bio.lai)
            _fman0 = torch.clamp(_fc0 + _fp0, 0.0, 1.0)
            _fnat0 = 1.0 - _fman0
            model.sfc_sub.bio.h_canopy = _fnat0 * model.sfc_sub.bio.h_canopy + _fc0 * torch.clamp(model.sfc_sub.bio.h_canopy, max=1.2) + _fp0 * torch.clamp(model.sfc_sub.bio.h_canopy, max=0.5)
            if model.sfc_sub.bio.f_evg is not None:
                model.sfc_sub.bio.f_evg = model.sfc_sub.bio.f_evg * _fnat0
    if is_planar and str(getattr(cfg, "planar_surface", "ocean")).strip().lower() == "urban_island":
        # Idealized 2D radial urban island profile: LCZ 2 dense core (r <= 0.18 R), LCZ 6 suburban ring (0.18-0.35 R), rural outside
        from aoba.urban_canopy import init_urban_canopy_state, resolve_urban_morphology

        _dx_p = float(mesh.dc_edge.mean().item()) if mesh.dc_edge.numel() > 0 else 10000.0
        _px = getattr(mesh, "planar_x_m", None)
        _py = getattr(mesh, "planar_y_m", None)
        if _px is not None and _py is not None:
            _r_p = torch.hypot(_px, _py)
            _oh = getattr(mesh, "planar_outer_hex_m", None)
            _r_out = float(torch.hypot(_oh[:, 0], _oh[:, 1]).mean().item()) if _oh is not None else max(float(_r_p.max().item()), _dx_p)
        else:
            _x_p = mesh.lon_cell * (C.EARTH_RADIUS * max(math.cos(math.radians(float(getattr(cfg, "planar_lat_deg", 0.0)))), 0.1))
            _r_p = _x_p.abs()
            _r_out = max(float(_r_p.max().item()), _dx_p)
        _fu_c = torch.where(_r_p <= 0.18 * _r_out, torch.full_like(_r_p, 0.90), torch.where(_r_p <= 0.35 * _r_out, torch.full_like(_r_p, 0.45), torch.zeros_like(_r_p)))
        _lcz_c = torch.where(_r_p <= 0.18 * _r_out, torch.full((nc,), 2, device=dev, dtype=torch.int64), torch.full((nc,), 6, device=dev, dtype=torch.int64))
        _fu_sub = _cell_to_sub(_fu_c, nc, n_sub)
        _lcz_sub = _lcz_c.unsqueeze(1).expand(nc, n_sub).reshape(-1)
        _morph = resolve_urban_morphology(nc * n_sub, dev, atmos.q_n.dtype, lcz_class=_lcz_sub)
        model.sfc_sub.f_urban = _fu_sub
        model.sfc_sub.urban_h_bld_m = _morph["h_bld_m"]
        model.sfc_sub.urban_h_over_w = _morph["h_over_w"]
        model.sfc_sub.urban_lambda_p = _morph["lambda_p"]
        model.sfc_sub.urban_gamma_imp = _morph["gamma_imp"]
        model.sfc_sub.q_anthro_wm2 = _fu_sub * 45.0
        model.sfc.f_urban = _fu_c
        model.sfc.q_anthro_wm2 = _fu_c * 45.0
        if str(getattr(cfg, "urban_canopy_mode", "canyon_blend")).strip().lower() == "slucm_bem":
            model.urban_canopy = init_urban_canopy_state(nc * n_sub, t_init=model.sfc_sub.t_canopy, device=dev, dtype=atmos.q_n.dtype)
    elif bool(getattr(cfg, "enable_maml_urban", False)) and str(getattr(cfg, "urban_canopy_mode", "canyon_blend")).strip().lower() == "slucm_bem":
        from aoba.urban_canopy import init_urban_canopy_state

        model.urban_canopy = init_urban_canopy_state(nc * n_sub, t_init=model.sfc_sub.t_canopy, device=dev, dtype=atmos.q_n.dtype)
    if bool(cfg.enable_land_carbon):
        from aoba.land_carbon import init_land_carbon_state

        model.land_carbon = init_land_carbon_state(
            model.sfc_sub.surf_type,
            model.sfc_sub.bio.lai,
            model.sfc_sub.bio.h_canopy,
            device=dev,
            maml_n_sub=n_sub,
            enable_explicit_soil_microbes=bool(getattr(cfg, "enable_explicit_soil_microbes", False)),
            enable_land_phosphorus=bool(getattr(cfg, "enable_land_phosphorus", False)),
            bio=model.sfc_sub.bio,
            soil_clay=(model.sfc_sub.soil_clay[0] if model.sfc_sub.soil_clay is not None else None),
        )
        if bool(cfg.enable_lulcc) and (model.sfc_sub.f_crop is not None or model.sfc_sub.f_pasture is not None):
            _fc_lc = torch.clamp(model.sfc_sub.f_crop, 0.0, 1.0) if model.sfc_sub.f_crop is not None else torch.zeros_like(model.land_carbon.c_wood)
            _fp_lc = torch.clamp(model.sfc_sub.f_pasture, 0.0, 1.0) if model.sfc_sub.f_pasture is not None else torch.zeros_like(model.land_carbon.c_wood)
            _fman_lc = torch.clamp(_fc_lc + _fp_lc, 0.0, 1.0)
            _cw_target = (1.0 - _fman_lc) * model.land_carbon.c_wood + _fman_lc * torch.clamp(model.land_carbon.c_wood, max=0.5)
            if model.land_carbon.n_wood is not None:
                _w_rat = torch.where(model.land_carbon.c_wood > 1.0e-6, _cw_target / torch.clamp(model.land_carbon.c_wood, min=1.0e-6), torch.ones_like(_cw_target))
                model.land_carbon.n_wood = model.land_carbon.n_wood * _w_rat
            model.land_carbon.c_wood = _cw_target
    if bool(getattr(cfg, "enable_terrestrial_fauna", False)) and model.land_carbon is not None:
        from aoba.terrestrial_fauna import init_terrestrial_fauna_state

        model.terrestrial_fauna = init_terrestrial_fauna_state(
            model.sfc_sub.surf_type, model.sfc_sub.bio.lai, device=dev, dtype=model.sfc_sub.bio.lai.dtype
        )
    if bool(getattr(cfg, "enable_marine_fish", False)) and model.ogcm is not None and model.ogcm.bgc is not None:
        from aoba.marine_fish import init_marine_fish_state

        _ocn_m_i = model.ocn_mesh if model.ocn_mesh is not None else mesh
        model.marine_fish = init_marine_fish_state(
            _ocn_m_i.n_cells, model.ogcm.wet_c[0], device=model.ogcm.temp.device, dtype=model.ogcm.temp.dtype
        )
    if bool(getattr(cfg, "enable_pico_icebergs", False)) and model.ogcm is not None:
        from aoba.icebergs import init_iceberg_state

        _ocn_m_ib = model.ocn_mesh if model.ocn_mesh is not None else mesh
        model.icebergs = init_iceberg_state(
            _ocn_m_ib.n_cells, device=model.ogcm.temp.device, dtype=model.ogcm.temp.dtype
        )
    if bool(getattr(cfg, "enable_deep_groundwater_dams", False)) and model.river is not None:
        from aoba.river_routing import ensure_deep_groundwater_dams_state

        ensure_deep_groundwater_dams_state(model.river, mesh.area_cell)
    if (not is_ogcm_only) and (not is_planar) and bool(getattr(cfg, "enable_microsurface_24", True)):
        from aoba.microsurface_24 import build_microsurface_24

        model.microsurface_24 = build_microsurface_24(
            mesh,
            ocn_mesh=model.ocn_mesh,
            use_earth2014=bool(cfg.use_earth2014),
            earth2014_dir=cfg.earth2014_dir,
            crm_dx=float(cfg.crm_dx),
            crm_nx=int(nx_full),
            device=dev,
            dtype=dtype,
        )
    if (not is_ogcm_only) and bool(cfg.enable_superparam) and bool(cfg.enable_crm_self_distill):
        from aoba.crm_self_distill import init_crm_self_distill_state, init_sparse_crm_pool

        st_eff_init = resolve_effective_crm_distill_stride(cfg, nc)
        model.crm_distill = init_crm_self_distill_state(
            n_cells=nc,
            nz=nz,
            device=dev,
            stride=st_eff_init,
            warmup_steps=int(cfg.crm_distill_warmup_steps),
            dwell_steps=int(cfg.crm_distill_dwell_steps),
            hidden_dim=int(cfg.crm_distill_hidden_dim),
            replay_size=int(cfg.crm_distill_replay_size),
            ny=ny_t,
            nx=nx_t,
            dt_host=float(cfg.dt_host),
            async_teacher_stride=max(int(getattr(cfg, "async_teacher_stride", 1)), 1),
        )
        if use_pool:
            st_eff = max(st_eff_init, 2)
            n_pool = max(1, (nc + st_eff - 1) // st_eff)
            model.sparse_crm_pool = init_sparse_crm_pool(
                n_pool=n_pool,
                nz=nz,
                ny_full=ny_full,
                nx_full=nx_full,
                ny_tile=ny_t,
                nx_tile=nx_t,
                dx=float(cfg.crm_dx),
                device=dev,
                dtype=dtype,
                microphysics_scheme=str(cfg.microphysics_scheme),
            )
    if (not is_ogcm_only) and bool(cfg.enable_rad_self_distill):
        from aoba.crm_self_distill import init_rad_self_distill_state

        r_stride = max(int(cfg.rad_stride), 1)
        model.rad_distill = init_rad_self_distill_state(
            n_cells=nc,
            nz=nz,
            device=dev,
            stride=resolve_effective_crm_distill_stride(cfg, nc),
            warmup_steps=max(int(cfg.crm_distill_warmup_steps) // r_stride, 6),
            dwell_steps=max(int(cfg.crm_distill_dwell_steps) // r_stride, 4),
            hidden_dim=min(max(int(cfg.crm_distill_hidden_dim), 64), 256),
            replay_size=int(cfg.crm_distill_replay_size),
        )
    if (not is_ogcm_only) and bool(getattr(cfg, "enable_socioecon", False)):
        from aoba.maml_land_subgrid import distribute_lulcc_to_maml_tiles, init_maml_subgrid_land_state
        from aoba.socioecon import init_socioecon_state

        model.socioecon = init_socioecon_state(
            mesh,
            cfg,
            t_sfc_k=model.sfc.t_canopy,
            f_lake_cell=(model.lakes.f_lake if model.lakes is not None else None),
            device=dev,
            dtype=atmos.q_n.dtype,
        )
        if model.maml_land is None:
            model.maml_land = init_maml_subgrid_land_state(
                model.sfc_sub.surf_type, model.sfc_sub.sigma_topo, nc, n_sub
            )
        distribute_lulcc_to_maml_tiles(
            model.maml_land,
            model.socioecon.f_crop_cell,
            model.socioecon.f_pasture_cell,
            model.socioecon.f_irrig_cell,
            model.socioecon.n_fert_cell,
            model.sfc_sub.surf_type,
            nc,
            n_sub,
        )
        model.sfc_sub.f_crop = model.maml_land.f_crop
        model.sfc_sub.f_pasture = model.maml_land.f_pasture
        model.sfc.f_crop = _sub_to_cell(model.maml_land.f_crop, nc, n_sub)
        model.sfc.f_pasture = _sub_to_cell(model.maml_land.f_pasture, nc, n_sub)
        if (not bool(cfg.enable_lulcc)) and (model.sfc_sub.f_crop is not None or model.sfc_sub.f_pasture is not None):
            _fc0_se = torch.clamp(model.sfc_sub.f_crop, 0.0, 1.0) if model.sfc_sub.f_crop is not None else torch.zeros_like(model.sfc_sub.bio.lai)
            _fp0_se = torch.clamp(model.sfc_sub.f_pasture, 0.0, 1.0) if model.sfc_sub.f_pasture is not None else torch.zeros_like(model.sfc_sub.bio.lai)
            _fman0_se = torch.clamp(_fc0_se + _fp0_se, 0.0, 1.0)
            _fnat0_se = 1.0 - _fman0_se
            model.sfc_sub.bio.h_canopy = (
                _fnat0_se * model.sfc_sub.bio.h_canopy
                + _fc0_se * torch.clamp(model.sfc_sub.bio.h_canopy, max=1.2)
                + _fp0_se * torch.clamp(model.sfc_sub.bio.h_canopy, max=0.5)
            )
            model.sfc.bio.h_canopy = _sub_to_cell_matched(model.sfc_sub.bio.h_canopy, model.sfc.surf_type, model.sfc_sub.surf_type, nc, n_sub)
            if model.sfc_sub.bio.f_evg is not None:
                model.sfc_sub.bio.f_evg = model.sfc_sub.bio.f_evg * _fnat0_se
                model.sfc.bio.f_evg = _sub_to_cell_matched(model.sfc_sub.bio.f_evg, model.sfc.surf_type, model.sfc_sub.surf_type, nc, n_sub)
            if model.land_carbon is not None:
                _cw_se = (1.0 - _fman0_se) * model.land_carbon.c_wood + _fman0_se * torch.clamp(model.land_carbon.c_wood, max=0.5)
                if model.land_carbon.n_wood is not None:
                    _w_rat_se = torch.where(model.land_carbon.c_wood > 1.0e-6, _cw_se / torch.clamp(model.land_carbon.c_wood, min=1.0e-6), torch.ones_like(_cw_se))
                    model.land_carbon.n_wood = model.land_carbon.n_wood * _w_rat_se
                model.land_carbon.c_wood = _cw_se
        model.sfc.f_solar_pv = model.socioecon.f_solar_pv_cell.clone()
        model.sfc_sub.f_solar_pv = _cell_to_sub(model.socioecon.f_solar_pv_cell, nc, n_sub).clone()
    return model


def _apply_dynamic_icesheet_update(model: AOBAState) -> None:
    """Advance 2D SIA ice sheet using annual EMA SMB, flip Land<->IceSheet masks, and remap vertical grid."""
    ice = model.icesheet
    sfc_sub = model.sfc_sub
    assert ice is not None and sfc_sub is not None
    cfg = model.cfg
    _m_cg_uid = get_obj_cuda_graph_uid(model)
    mesh = model.mesh
    nc = mesh.n_cells
    n_sub = resolve_crm_sfc_tiles(cfg)

    sim_yr = model.sim_time_sec / (C.DAYS_PER_YEAR * C.SECONDS_PER_DAY)
    if cfg.icesheet_accel_spinup_years > 0.0:
        accel_eff = 1.0 + (cfg.icesheet_accel_factor - 1.0) * math.exp(-sim_yr / cfg.icesheet_accel_spinup_years)
    else:
        accel_eff = cfg.icesheet_accel_factor

    ice_diag = step_sia_icesheet_scvt(
        ice=ice,
        mesh=mesh,
        ema_years=cfg.icesheet_ema_years,
        accel_factor=accel_eff,
        isostasy_tau_yr=cfg.icesheet_isostasy_tau_yr,
    )

    is_ocean = mesh.ocean_frac >= 0.5
    new_surf_type = torch.where(
        is_ocean,
        torch.zeros_like(mesh.surf_type),
        torch.where(
            ice.h_ice >= H_ICE_THRESHOLD_M,
            torch.full_like(mesh.surf_type, SURF_ICESHEET),
            torch.full_like(mesh.surf_type, SURF_LAND),
        ),
    )
    newly_glaciated_cell = (mesh.surf_type != SURF_ICESHEET) & (new_surf_type == SURF_ICESHEET)
    newly_deglaciated_cell = (mesh.surf_type == SURF_ICESHEET) & (new_surf_type == SURF_LAND)

    old_z_topo = mesh.z_topo
    mesh.surf_type = new_surf_type
    mesh.z_topo = ice_diag["z_topo_new"]
    mesh.z_topo_smooth = ice_diag["z_topo_smooth_new"]
    if mesh.z_min_land is not None:
        mesh.z_min_land = mesh.z_min_land + (mesh.z_topo - old_z_topo)
    model.sfc.surf_type = new_surf_type
    model.sfc.z_topo = mesh.z_topo

    new_surf_sub = _cell_to_sub(new_surf_type, nc, n_sub)
    sfc_sub.surf_type = new_surf_sub
    sfc_sub.z_topo = _cell_to_sub(mesh.z_topo, nc, n_sub)
    model.sfc.invalidate_surface_type_caches()
    sfc_sub.invalidate_surface_type_caches()

    calved_mass = ice_diag.get("calved_mass_kgm2")
    if isinstance(calved_mass, torch.Tensor):
        _accel_ice = max(float(ice_diag.get("accel_eff", 1.0)), 1.0)
        model.rad_cache["_ice_calve_kgm2s"] = calved_mass / (
            _accel_ice * C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
        )

    if newly_glaciated_cell.any():
        gl_sub = _cell_to_sub(newly_glaciated_cell, nc, n_sub)
        sfc_sub.bio.lai = torch.where(gl_sub, torch.zeros_like(sfc_sub.bio.lai), sfc_sub.bio.lai)
        if sfc_sub.bio.lai_evg is not None:
            sfc_sub.bio.lai_evg = torch.where(gl_sub, torch.zeros_like(sfc_sub.bio.lai_evg), sfc_sub.bio.lai_evg)
        if sfc_sub.bio.lai_dec is not None:
            sfc_sub.bio.lai_dec = torch.where(gl_sub, torch.zeros_like(sfc_sub.bio.lai_dec), sfc_sub.bio.lai_dec)
        if sfc_sub.bio.f_evg is not None:
            sfc_sub.bio.f_evg = torch.where(gl_sub, torch.zeros_like(sfc_sub.bio.f_evg), sfc_sub.bio.f_evg)
        sfc_sub.bio.h_canopy = torch.where(gl_sub, torch.zeros_like(sfc_sub.bio.h_canopy), sfc_sub.bio.h_canopy)
        if model.maml_land is not None:
            for _ml_attr in ("f_crop", "f_pasture", "f_wetland", "f_crop_prev", "f_pasture_prev"):
                _ml_t = getattr(model.maml_land, _ml_attr, None)
                if isinstance(_ml_t, torch.Tensor):
                    setattr(model.maml_land, _ml_attr, torch.where(gl_sub, torch.zeros_like(_ml_t), _ml_t))

    if newly_deglaciated_cell.any():
        dg_sub = _cell_to_sub(newly_deglaciated_cell, nc, n_sub)
        sfc_sub.swe_land = torch.where(dg_sub, torch.zeros_like(sfc_sub.swe_land), sfc_sub.swe_land)
        sfc_sub.swe_max_season = torch.where(dg_sub, torch.full_like(sfc_sub.swe_max_season, 10.0), sfc_sub.swe_max_season)
        sfc_sub.w_liq_soil = torch.where(dg_sub.unsqueeze(0), torch.full_like(sfc_sub.w_liq_soil, 0.25), sfc_sub.w_liq_soil)
        sfc_sub.w_ice_soil = torch.where(dg_sub.unsqueeze(0), torch.zeros_like(sfc_sub.w_ice_soil), sfc_sub.w_ice_soil)
        from aoba.surface import compute_root_zone_weights_and_water
        w_dg_avail, _, _ = compute_root_zone_weights_and_water(
            sfc_sub.w_liq_soil,
            sfc_sub.bio.s_root_cap,
            f_org_soil=getattr(sfc_sub, "f_org_soil", None),
            soil_sand=getattr(sfc_sub, "soil_sand", None),
            soil_clay=getattr(sfc_sub, "soil_clay", None),
        )
        sfc_sub.w_root = torch.where(dg_sub, w_dg_avail, sfc_sub.w_root)
        sfc_sub.bio.lai = torch.where(dg_sub, torch.full_like(sfc_sub.bio.lai, 0.25), sfc_sub.bio.lai)
        if sfc_sub.bio.lai_evg is not None:
            sfc_sub.bio.lai_evg = torch.where(dg_sub, torch.full_like(sfc_sub.bio.lai_evg, 0.125), sfc_sub.bio.lai_evg)
        if sfc_sub.bio.lai_dec is not None:
            sfc_sub.bio.lai_dec = torch.where(dg_sub, torch.full_like(sfc_sub.bio.lai_dec, 0.125), sfc_sub.bio.lai_dec)
        if sfc_sub.bio.f_evg is not None:
            sfc_sub.bio.f_evg = torch.where(dg_sub, torch.full_like(sfc_sub.bio.f_evg, 0.5), sfc_sub.bio.f_evg)
        sfc_sub.bio.h_canopy = torch.where(dg_sub, torch.full_like(sfc_sub.bio.h_canopy, 0.5), sfc_sub.bio.h_canopy)

    remap_atmosphere_and_crm_vertical(
        model.atmos,
        model.crm,
        mesh,
        model.vgrid,
        mesh.z_topo_smooth,
        sparse_crm_pool=model.sparse_crm_pool,
        aerosols=model.aerosols,
        ozone=model.ozone,
        meso_nox=model.meso_nox,
        prognostic_co2=model.prognostic_co2,
        water_isotopes=model.water_isotopes,
        explicit_lightning=model.explicit_lightning,
        explicit_t_idx=(model.lightning_distill.slot_cell_ids if model.lightning_distill is not None else None),
    )
    # Recompute Priority-Flood drainage & topographic lake basins after ice-sheet/isostasy topography shift
    if model.river is not None:
        from aoba.river_routing import init_river_routing_state
        old_riv = model.river
        old_stor = old_riv.storage_kg
        old_comp = old_riv.storage_comp
        old_stor_n = getattr(old_riv, "storage_n_kg", None)
        old_stor_c = getattr(old_riv, "storage_c_kg", None)
        old_stor_alk = getattr(old_riv, "storage_alk_mol", None)
        model.river = init_river_routing_state(mesh, device=mesh.z_topo.device, dtype=old_stor.dtype)
        is_land_r = model.river.is_land_river.to(old_stor.dtype)
        model.river.storage_kg = old_stor * is_land_r
        model.river.storage_comp = old_comp * is_land_r
        if isinstance(old_stor_n, torch.Tensor):
            model.river.storage_n_kg = old_stor_n * is_land_r
        if isinstance(old_stor_c, torch.Tensor):
            model.river.storage_c_kg = old_stor_c * is_land_r
        if isinstance(old_stor_alk, torch.Tensor):
            model.river.storage_alk_mol = old_stor_alk * is_land_r
    if model.lakes is not None:
        from aoba.lakes import rebuild_lake_basins_from_topography
        spill_m3 = rebuild_lake_basins_from_topography(
            model.lakes,
            mesh,
            max_frac=float(cfg.lake_max_frac),
            max_depth_m=float(cfg.lake_max_depth_m),
        )
        if model.river is not None:
            from aoba.surface import _kahan_add
            if model.water_isotopes is not None and model.water_isotopes.x_river_18o is not None:
                m_spill = spill_m3 * 1000.0
                share = m_spill / torch.clamp(model.river.storage_kg + m_spill, min=1.0)
                for tag in ("18o", "hdo"):
                    x_riv, x_lake = (getattr(model.water_isotopes, f"x_{w}_{tag}") for w in ("river", "lake"))
                    setattr(model.water_isotopes, f"x_river_{tag}", x_riv + share * (x_lake[0] - x_riv))
            model.river.storage_kg, model.river.storage_comp = _kahan_add(
                model.river.storage_kg, spill_m3 * 1000.0, model.river.storage_comp
            )


# ---------------------------------------------------------------------------
# 3. Coupled Global Time Step (`step_aoba_model`)
# ---------------------------------------------------------------------------
@dataclass
class GlobalStepDiagnostics:
    """Global area-weighted summary diagnostics from one coupled `step_aoba_model` call."""

    sim_time_days: float
    global_mean_t_sfc_k: float
    global_mean_olr_wm2: float
    global_mean_asr_wm2: float
    global_mean_precip_mm_day: float
    land_mean_gpp_umol: float
    land_mean_lai: float
    seaice_area_million_km2: float
    date_str: str = ""


_ACCLIM_BIO_ATTRS: tuple[str, ...] = (
    "ema_vis_beam", "ema_vis_diff", "ema_mu0_mid", "ema_temp_mid",
    "ema_vpd_mid", "ema_temp_night", "ema_temp_home", "vcmax25_c3", "jmax25_c3", "r25_c3",
    "vcmax25_c4", "jmax25_c4", "vpmax25_c4", "r25_c4", "f_c4", "chi_leaf",
)


def _coupled_post_crm_accum_core(
    rho_post_0: torch.Tensor,
    thm_post_0: torch.Tensor,
    qv_post_0: torch.Tensor,
    dz0_sub: torch.Tensor,
    rain_new_sub: torch.Tensor,
    snow_new_sub: torch.Tensor,
    sw1_dir_sub: torch.Tensor,
    sw1_dif_sub: torch.Tensor,
    sw2_dir_sub: torch.Tensor,
    sw2_dif_sub: torch.Tensor,
    lw_dn_sub: torch.Tensor,
    alb_vis_dir: torch.Tensor,
    alb_vis_dif: torch.Tensor,
    alb_nir_dir: torch.Tensor,
    alb_nir_dif: torch.Tensor,
    emiss_sfc: torch.Tensor,
    t_rad_sfc: torch.Tensor,
    day_precip_mm: torch.Tensor,
    day_pet_mm: torch.Tensor,
    day_ppfd_mol: torch.Tensor,
    day_temp_sum: torch.Tensor,
    day_vpd_sum: torch.Tensor,
    day_t_min: torch.Tensor,
    dt: float,
) -> tuple[
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
    torch.Tensor, torch.Tensor, torch.Tensor,
]:
    """Pure-tensor post-CRM lowest-level meteorology, Priestley-Taylor PET & daily accumulators."""
    from aoba.kernels import dispatch_post_crm_accum_metal

    if can_use_elem_metal(rho_post_0):
        return dispatch_post_crm_accum_metal(
            rho_post_0=rho_post_0, thm_post_0=thm_post_0, qv_post_0=qv_post_0, dz0_sub=dz0_sub,
            rain_new_sub=rain_new_sub, snow_new_sub=snow_new_sub,
            sw1_dir_sub=sw1_dir_sub, sw1_dif_sub=sw1_dif_sub, sw2_dir_sub=sw2_dir_sub, sw2_dif_sub=sw2_dif_sub,
            lw_dn_sub=lw_dn_sub,
            alb_vis_dir=alb_vis_dir, alb_vis_dif=alb_vis_dif, alb_nir_dir=alb_nir_dir, alb_nir_dif=alb_nir_dif,
            emiss_sfc=emiss_sfc, t_rad_sfc=t_rad_sfc,
            day_precip_mm=day_precip_mm, day_pet_mm=day_pet_mm, day_ppfd_mol=day_ppfd_mol,
            day_temp_sum=day_temp_sum, day_vpd_sum=day_vpd_sum, day_t_min=day_t_min, dt=dt,
        )
    # Pure-PyTorch fallback (CPU / non-float32)
    arg_p = torch.clamp(C.R_D * rho_post_0 * thm_post_0 / C.P_REF, min=1.0e-8)
    exner_0 = torch.pow(arg_p, C.R_D / C.CV_D)
    pres_post_0 = C.P_REF * arg_p * exner_0
    t_air_sub = exner_0 * (thm_post_0 / (1.0 + C.RV_OVER_RD * torch.clamp(qv_post_0, min=0.0)))
    pres_sfc_post_sub = pres_post_0 + C.GRAVITY * rho_post_0 * (1.0 + qv_post_0) * dz0_sub
    t_denom = torch.clamp(t_air_sub - 29.65, min=10.0)
    es_sub = 611.2 * torch.exp(17.67 * (t_air_sub - C.T_FREEZE) / t_denom)
    e_sub = qv_post_0 * pres_post_0 / (C.EPS_WATER + (1.0 - C.EPS_WATER) * qv_post_0)
    vpd_sub = torch.clamp(es_sub - e_sub, min=0.0)

    precip_tot_sub = rain_new_sub + snow_new_sub
    sw_net_sub = (
        (1.0 - alb_vis_dir) * sw1_dir_sub
        + (1.0 - alb_vis_dif) * sw1_dif_sub
        + (1.0 - alb_nir_dir) * sw2_dir_sub
        + (1.0 - alb_nir_dif) * sw2_dif_sub
    )
    lw_net_sub = emiss_sfc * (lw_dn_sub - C.STEFAN_BOLTZMANN * (t_rad_sfc ** 4))
    rn_pos_sub = torch.clamp(sw_net_sub + lw_net_sub, min=0.0)
    des_dt_sub = es_sub * (17.67 * 243.5) / (t_denom * t_denom)
    gamma_psy_sub = (C.CP_D * pres_sfc_post_sub) / (C.EPS_WATER * C.L_V0)
    pet_pt_sub = 1.26 * (des_dt_sub / (des_dt_sub + gamma_psy_sub)) * rn_pos_sub / C.L_V0

    day_precip_new = day_precip_mm + precip_tot_sub * dt
    day_pet_new = day_pet_mm + pet_pt_sub * dt
    day_ppfd_new = day_ppfd_mol + (4.57 * sw1_dir_sub + 4.24 * sw1_dif_sub) * 1.0e-6 * dt
    day_temp_new = day_temp_sum + t_air_sub
    day_vpd_new = day_vpd_sum + vpd_sub
    day_t_min_new = torch.minimum(day_t_min, t_air_sub)
    return (
        t_air_sub, pres_sfc_post_sub, vpd_sub,
        day_precip_new, day_pet_new, day_ppfd_new,
        day_temp_new, day_vpd_new, day_t_min_new,
    )


def _compute_lagged_cbl_buoyancy(b_raw: torch.Tensor, conv_mem_col2: torch.Tensor) -> torch.Tensor:
    """Apply asymmetric CBL thermal-inertia lag preserving 1.0 DC marine gain and afternoon land peak."""
    b_pos = torch.clamp(b_raw, min=0.0)
    mb_s = conv_mem_col2 * 0.005
    return 0.35 * b_pos + 0.65 * mb_s


def _pack_all_obj_tensors(obj: object | None) -> tuple[tuple[str, ...], list[torch.Tensor]]:
    """Collect all tensor attributes on a state dataclass for CUDA Graph capture."""
    if obj is None:
        return (), []
    keys: list[str] = []
    vals: list[torch.Tensor] = []
    for k, v in obj.__dict__.items():
        if isinstance(v, torch.Tensor):
            keys.append(k)
            vals.append(v)
    return tuple(keys), vals


def _pack_obj_tensors(obj: object | None, attr_names: tuple[str, ...]) -> tuple[tuple[str, ...], list[torch.Tensor]]:
    """Collect present `(name, tensor)` attributes from a state dataclass for CUDA Graph capture."""
    if obj is None:
        return (), []
    keys: list[str] = []
    vals: list[torch.Tensor] = []
    for name in attr_names:
        v = getattr(obj, name, None)
        if isinstance(v, torch.Tensor):
            keys.append(name)
            vals.append(v)
    return tuple(keys), vals


_LAKE_CG_MUT_ATTRS: tuple[str, ...] = (
    "v_lake_m3", "v_lake_comp", "t_ml", "t_bot", "h_ml", "h_ice", "swe_ice", "t_ice",
    "f_lake", "h_lake", "f_ice", "t_rad",
    "alb_vis_dir", "alb_vis_dif", "alb_nir_dir", "alb_nir_dif",
    "shf", "lhf", "evap", "tau_x", "tau_y", "q_inflow_m3s", "q_spill_m3s",
)
_RIVER_CG_MUT_ATTRS: tuple[str, ...] = (
    "storage_kg", "storage_comp", "discharge_m3s", "mouth_flux_kgm2s",
    "storage_n_kg", "storage_n_comp", "storage_c_kg", "storage_c_comp",
    "storage_alk_mol", "storage_alk_comp", "storage_alk_soil_mol", "storage_alk_soil_comp",
)


def _clone_obj_with_tensors(
    obj: object | None,
    keys: tuple[str, ...],
    vals: list[torch.Tensor],
    *,
    clone_tensors: bool = False,
):
    """Return a shallow copy of `obj` with tensor attributes bound to `vals`."""
    if obj is None:
        return None
    cp = copy.copy(obj)
    for k, v in zip(keys, vals):
        setattr(cp, k, v.clone() if clone_tensors else v)
    return cp


def _record_cuda_tensors_on_stream(
    root: Any,
    stream: Any,
    _seen: set[int] | None = None,
) -> None:
    """Recursively attach `stream` via `record_stream` to CUDA tensors inside state containers."""
    if root is None or stream is None:
        return
    if _seen is None:
        _seen = set()
    obj_id = id(root)
    if obj_id in _seen:
        return
    if isinstance(root, torch.Tensor):
        _seen.add(obj_id)
        if root.is_cuda:
            root.record_stream(stream)
        return
    if isinstance(root, (tuple, list)):
        _seen.add(obj_id)
        for item in root:
            _record_cuda_tensors_on_stream(item, stream, _seen)
        return
    if isinstance(root, dict):
        _seen.add(obj_id)
        for k, v in root.items():
            if k == "_static_cache":
                continue
            _record_cuda_tensors_on_stream(v, stream, _seen)
        return
    d = getattr(root, "__dict__", None)
    if isinstance(d, dict):
        _seen.add(obj_id)
        for k, v in d.items():
            if k in ("_static_cache", "mesh", "ocn_mesh", "ocn_coupler", "vgrid", "cfg"):
                continue
            _record_cuda_tensors_on_stream(v, stream, _seen)


def _write_back_obj_tensors(obj: object | None, keys: tuple[str, ...], vals: list[torch.Tensor]) -> None:
    if obj is None:
        return
    for k, v in zip(keys, vals):
        setattr(obj, k, v)


def _update_monthly_koppen_accum(
    model: AOBAState,
    t_air: torch.Tensor,
    precip_tot: torch.Tensor,
    dt: float,
) -> None:
    """Update monthly mean temperature/precipitation accumulators used by Köppen diagnostics."""
    clim = model.clim
    month_idx = model.calendar.date_at(model.sim_time_sec).month - 1
    if month_idx == 0 and clim.last_month_idx == 11:
        decay = 0.80
        clim.month_temp_sum_c.mul_(decay)
        clim.month_precip_mm.mul_(decay)
        if clim.month_temp_comp.numel() == clim.month_temp_sum_c.numel():
            clim.month_temp_comp.mul_(decay)
        if clim.month_precip_comp.numel() == clim.month_precip_mm.numel():
            clim.month_precip_comp.mul_(decay)
        clim.month_steps.mul_(decay)
        clim.month_days_accum.mul_(decay)
    clim.last_month_idx = month_idx

    if clim.month_temp_comp.numel() == clim.month_temp_sum_c.numel():
        from aoba.surface import _kahan_add

        if can_use_cuda_graph(t_air.device):
            nc_k = int(t_air.numel())
            dt_sec = float(dt)
            dt_days = dt_sec / C.SECONDS_PER_DAY
            k_in = [
                clim.month_temp_sum_c[month_idx],
                clim.month_temp_comp[month_idx],
                clim.month_precip_mm[month_idx],
                clim.month_precip_comp[month_idx],
                clim.month_steps[month_idx : month_idx + 1],
                clim.month_days_accum[month_idx : month_idx + 1],
                t_air,
                precip_tot,
            ]

            def _koppen_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                ts_m, tc_m = _kahan_add(inp[0], inp[6] - C.T_FREEZE, inp[1])
                ps_m, pc_m = _kahan_add(inp[2], inp[7] * dt_sec, inp[3])
                return [ts_m, tc_m, ps_m, pc_m, inp[4] + 1.0, inp[5] + dt_days]

            k_out = run_cuda_graph_cached(
                ("koppen_month_accum", nc_k, round(dt_sec, 6)),
                k_in,
                _koppen_cg_body,
                warmup_calls=0,
                clone_outputs=False,
                pool_tag="koppen_month_accum",
            )
            clim.month_temp_sum_c[month_idx].copy_(k_out[0])
            clim.month_temp_comp[month_idx].copy_(k_out[1])
            clim.month_precip_mm[month_idx].copy_(k_out[2])
            clim.month_precip_comp[month_idx].copy_(k_out[3])
            clim.month_steps[month_idx : month_idx + 1].copy_(k_out[4])
            clim.month_days_accum[month_idx : month_idx + 1].copy_(k_out[5])
        else:
            ts_m, tc_m = _kahan_add(clim.month_temp_sum_c[month_idx], t_air - C.T_FREEZE, clim.month_temp_comp[month_idx])
            clim.month_temp_sum_c[month_idx] = ts_m
            clim.month_temp_comp[month_idx] = tc_m
            ps_m, pc_m = _kahan_add(clim.month_precip_mm[month_idx], precip_tot * dt, clim.month_precip_comp[month_idx])
            clim.month_precip_mm[month_idx] = ps_m
            clim.month_precip_comp[month_idx] = pc_m
            clim.month_steps[month_idx] += 1.0
            clim.month_days_accum[month_idx] += dt / C.SECONDS_PER_DAY
    else:
        clim.month_temp_sum_c[month_idx] += (t_air - C.T_FREEZE)
        clim.month_precip_mm[month_idx] += precip_tot * dt
        clim.month_steps[month_idx] += 1.0
        clim.month_days_accum[month_idx] += dt / C.SECONDS_PER_DAY


def _step_aoba_ogcm_only(
    model: AOBAState,
    compute_diagnostics: bool = True,
    sync_host_surface: bool = True,
    accum_diag_gpu: torch.Tensor | None = None,
) -> GlobalStepDiagnostics:
    """Advance standalone 3D OGCM + sea-ice + wave + marine BGC driven by prescribed air forcing."""
    from aoba.ocean_atmos_forcing import eval_prescribed_atmos_forcing, init_prescribed_atmos_state
    from aoba.surface import SurfaceFluxDiagnostics, _kahan_add as _kahan_add_sfc

    cfg = model.cfg
    _m_cg_uid = get_obj_cuda_graph_uid(model)
    mesh = model.mesh
    atmos = model.atmos
    sfc = model.sfc
    sfc_sub = model.sfc_sub
    assert sfc_sub is not None
    dt = float(cfg.dt_host)
    nc = mesh.n_cells
    n_sub = max(int(sfc_sub.t_ocean_ml.shape[0] // nc), 1)
    has_indep_ocn = model.ocn_coupler is not None and model.ocn_mesh is not None and model.ocn_sfc is not None
    active_ocn_mesh = model.ocn_mesh if has_indep_ocn else mesh
    active_ocn_sfc = model.ocn_sfc if has_indep_ocn else sfc
    assert active_ocn_mesh is not None and active_ocn_sfc is not None

    if model.ogcm is None:
        model.ogcm = init_ogcm_state(
            active_ocn_sfc, active_ocn_mesh, nz_ocn=cfg.ocean_nz, grid_mode=getattr(cfg, "ocean_grid_mode", "bc")
        )
    else:
        ensure_ogcm_grid_state(active_ocn_mesh, model.ogcm, getattr(cfg, "ocean_grid_mode", model.ogcm.grid_mode))
    if bool(cfg.enable_ocean_bgc) and model.ogcm.bgc is None:
        from aoba.ocean_bgc import init_ocean_bgc_state

        model.ogcm.bgc = init_ocean_bgc_state(model.ogcm.wet_c, model.ogcm.h_c, model.ogcm.z_c, active_ocn_mesh.area_cell)
    if bool(cfg.enable_seaice_evp_itd) and model.ogcm.seaice_evp is None:
        from aoba.seaice_evp import init_seaice_evp_state

        model.ogcm.seaice_evp = init_seaice_evp_state(active_ocn_sfc, active_ocn_mesh)

    if str(getattr(cfg, "ogcm_forcing_path", "")).strip().lower().startswith("idealized:double_gyre"):
        from aoba.ocean_atmos_forcing import eval_idealized_double_gyre_forcing

        cached_dg = model.rad_cache.get("_ideal_dg_forcing")
        if cached_dg is None:
            sst_ref_dg = float(getattr(cfg, "planar_sst_k", 289.15))
            t_ctr_dg = sst_ref_dg if (275.0 <= sst_ref_dg <= 296.0) else 289.15
            tx_dg, ty_dg, t_star_dg = eval_idealized_double_gyre_forcing(active_ocn_mesh, t_center_k=t_ctr_dg)
            zeros_dg = torch.zeros_like(tx_dg)
            cached_dg = (
                tx_dg.to(device=atmos.rho_d.device, dtype=atmos.rho_d.dtype),
                ty_dg.to(device=atmos.rho_d.device, dtype=atmos.rho_d.dtype),
                t_star_dg.to(device=atmos.rho_d.device, dtype=atmos.rho_d.dtype),
                zeros_dg.to(device=atmos.rho_d.device, dtype=atmos.rho_d.dtype),
            )
            model.rad_cache["_ideal_dg_forcing"] = cached_dg
        tx_dg, ty_dg, t_star_dg, zeros_dg = cached_dg
        dt_ocn = dt
        alpha_sst = -math.expm1(-dt_ocn / (30.0 * C.SECONDS_PER_DAY))
        wet0_dg = model.ogcm.wet_c[0]
        active_ocn_sfc.t_ocean_ml = torch.where(
            wet0_dg,
            active_ocn_sfc.t_ocean_ml + alpha_sst * (t_star_dg - active_ocn_sfc.t_ocean_ml),
            active_ocn_sfc.t_ocean_ml,
        )
        model.ogcm.temp[0] = torch.where(wet0_dg, active_ocn_sfc.t_ocean_ml, model.ogcm.temp[0])
        step_ogcm_voronoi(
            ogcm=model.ogcm,
            sfc=active_ocn_sfc,
            mesh=active_ocn_mesh,
            tau_x_sfc=tx_dg,
            tau_y_sfc=ty_dg,
            f_seaice=zeros_dg,
            evap_cell=zeros_dg,
            precip_cell=zeros_dg,
            runoff_total=zeros_dg,
            runoff_glacier=zeros_dg,
            dt=dt_ocn,
            enable_seaice_drift=False,
            sw_net_ocn=None,
            sw_par_ocn=None,
            u10_ocn=None,
            co2_ppmv=model.current_co2_ppmv(),
            river_mouth_flux=None,
            enable_seaice_fct=bool(cfg.enable_seaice_fct_advection),
            enable_fct_zstar=bool(cfg.enable_ogcm_fct_zstar),
            enable_ws3_vertical_momentum=bool(cfg.enable_ogcm_ws3_vertical_momentum),
            enable_scale_aware_gm=bool(cfg.enable_ogcm_scale_aware_gm),
            enable_scale_aware_redi=bool(cfg.enable_ogcm_scale_aware_redi),
            enable_submeso=bool(cfg.enable_ogcm_submeso),
            enable_tidal_mixing=bool(cfg.enable_ogcm_tidal_mixing),
            enable_o2_omz=False,
            langmuir_fac=None,
            bgc_stride=1,
            gm_fn10_gamma=float(getattr(cfg, "gm_fn10_gamma", 1.6)),
            gm_eddy_tau_days=float(getattr(cfg, "gm_eddy_tau_days", 540.0)),
        )
        model.rad_cache["_ogcm_step_gen"] = int(model.rad_cache.get("_ogcm_step_gen", 0)) + 1
        model.rad_cache["tau_x"] = tx_dg
        model.rad_cache["tau_y"] = ty_dg
        model.sim_time_sec += dt
        model.step_count += 1
        if not compute_diagnostics:
            return GlobalStepDiagnostics(
                sim_time_days=model.sim_time_sec / C.SECONDS_PER_DAY,
                global_mean_t_sfc_k=0.0, global_mean_olr_wm2=0.0, global_mean_asr_wm2=0.0,
                global_mean_precip_mm_day=0.0, land_mean_gpp_umol=0.0, land_mean_lai=0.0,
                seaice_area_million_km2=0.0, date_str=model.calendar.date_at(model.sim_time_sec).iso_date,
            )
        t_mean_ocn = float(active_ocn_sfc.t_ocean_ml[wet0_dg].mean().item()) if bool(wet0_dg.any()) else 289.15
        return GlobalStepDiagnostics(
            sim_time_days=model.sim_time_sec / C.SECONDS_PER_DAY,
            global_mean_t_sfc_k=t_mean_ocn,
            global_mean_olr_wm2=0.0,
            global_mean_asr_wm2=0.0,
            global_mean_precip_mm_day=0.0,
            land_mean_gpp_umol=0.0,
            land_mean_lai=0.0,
            seaice_area_million_km2=0.0,
            date_str=model.calendar.date_at(model.sim_time_sec).iso_date,
        )

    if model.prescribed_atmos is None:
        model.prescribed_atmos = init_prescribed_atmos_state(
            active_ocn_mesh,
            ogcm_forcing_path=str(getattr(cfg, "ogcm_forcing_path", "")),
            start_date=str(getattr(cfg, "start_date", "")),
            planet_preset=str(cfg.planet_preset),
            device=atmos.rho_d.device,
        )

    yr_sec_trop = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
    t_seas_next, t_diur_next = model.calendar.orbital_times_sec(model.sim_time_sec + dt, yr_sec_trop)
    obl_now, ecc_now, peri_now = cfg.obliquity_deg, cfg.eccentricity, cfg.perihelion_deg
    if bool(cfg.enable_milankovitch_orbit):
        from aoba.planetary_geochem import compute_milankovitch_orbital_params

        sim_yr_now = model.sim_time_sec / yr_sec_trop
        t_kyr = float(cfg.milankovitch_start_kyr) + (sim_yr_now * 1.0e-3) * max(float(cfg.milankovitch_accel_factor), 1.0)
        ecc_now, obl_now, peri_now = compute_milankovitch_orbital_params(t_kyr)

    s0_eff = float(cfg.solar_constant)
    day_sec = (
        (2.0 * math.pi / abs(float(cfg.omega)))
        if (abs(float(cfg.omega)) > 1.0e-9 and abs(float(cfg.omega) - C.OMEGA_EARTH) > 1.0e-7 * C.OMEGA_EARTH)
        else C.SECONDS_PER_DAY
    )
    if bool(cfg.enable_tidal_lock):
        from aoba.planetary_presets import compute_tidally_locked_insolation

        mu0_ocn, s_toa_ocn, _ = compute_tidally_locked_insolation(
        )
    else:
        mu0_ocn, s_toa_ocn, _ = compute_orbital_insolation(
            t_seas_next, active_ocn_mesh.lat_cell, active_ocn_mesh.lon_cell,
            s0_eff, obl_now, ecc_now, peri_now,
            t_diurnal_sec=t_diur_next, diurnal_cycle=cfg.diurnal_cycle,
            day_period_sec=day_sec,
        )
    dec_yr = model.calendar.decimal_year_at(model.sim_time_sec + 0.5 * dt)
    f_atm = eval_prescribed_atmos_forcing(
        model.prescribed_atmos,
        dec_yr,
        mu0_ocn,
        s_toa_ocn,
        device=atmos.rho_d.device,
        dtype=atmos.rho_d.dtype,
        planet_preset=str(cfg.planet_preset),
    )

    if bool(cfg.enable_current_rel_wind):
        uo0, vo0 = reconstruct_cell_winds(
            active_ocn_mesh, (model.ogcm.u_edge[0:1] * model.ogcm.wet_e[0:1].to(model.ogcm.u_edge.dtype))
        )
        u_ocn_cur, v_ocn_cur = uo0[0], vo0[0]
    else:
        u_ocn_cur = torch.zeros_like(f_atm.u10_ms)
        v_ocn_cur = torch.zeros_like(f_atm.v10_ms)

    u_rel = f_atm.u10_ms - u_ocn_cur
    v_rel = f_atm.v10_ms - v_ocn_cur
    ocn_diag = step_surface(
        sfc=active_ocn_sfc,
        u_1=u_rel,
        v_1=v_rel,
        temp_1=f_atm.temp_air_k,
        qv_1=f_atm.qv_air,
        pres_1=f_atm.pres_sfc_pa * 0.9988,
        pres_sfc=f_atm.pres_sfc_pa,
        z_ref_rel=torch.full_like(f_atm.temp_air_k, 10.0),
        sw1_dir_down=f_atm.sw1_dir_wm2,
        sw1_dif_down=f_atm.sw1_dif_wm2,
        sw2_dir_down=f_atm.sw2_dir_wm2,
        sw2_dif_down=f_atm.sw2_dif_wm2,
        lw_down=f_atm.lw_dn_wm2,
        precip_rain=f_atm.precip_rain_kgm2s,
        precip_snow=f_atm.precip_snow_kgm2s,
        mu0=mu0_ocn,
        co2_ppmv=model.current_co2_ppmv_for_surface(),
        dt=dt,
        dynamic_icesheet_active=False,
    )

    langmuir_ocn = None
    if bool(cfg.enable_wave_coupling):
        from aoba.ocean_waves import compute_sea_spray_enthalpy_fluxes, init_ocean_wave_state, step_ocean_waves

        is_ocn_w = (active_ocn_sfc.surf_type == SURF_OCEAN)
        open_ocn_w = torch.clamp(1.0 - torch.clamp(ocn_diag.f_seaice, 0.0, 1.0), 0.0, 1.0) * is_ocn_w.to(f_atm.temp_air_k.dtype)
        u10_rel_mag = torch.hypot(u_rel, v_rel)
        d_lh_sp, d_sh_sp = compute_sea_spray_enthalpy_fluxes(
            u10_rel_mag, active_ocn_sfc.t_ocean_ml, f_atm.temp_air_k, f_atm.qv_air, f_atm.pres_sfc_pa, open_ocn_w
        )
        ocn_diag.lhf = ocn_diag.lhf + d_lh_sp
        ocn_diag.shf = ocn_diag.shf + d_sh_sp
        ocn_diag.evap = ocn_diag.evap + d_lh_sp / C.L_V0
        dt_spray = -((d_lh_sp + d_sh_sp) * dt) / (
            C.RHO_SEAWATER * C.CP_SEAWATER * torch.clamp(active_ocn_sfc.h_ocean_ml, min=1.0)
        )
        active_ocn_sfc.t_ocean_ml, active_ocn_sfc.t_ocean_ml_comp = _kahan_add_sfc(
            active_ocn_sfc.t_ocean_ml,
            torch.where(is_ocn_w, dt_spray, torch.zeros_like(dt_spray)),
            active_ocn_sfc.t_ocean_ml_comp,
        )
        if model.ocean_waves is None:
            model.ocean_waves = init_ocean_wave_state(active_ocn_mesh.n_cells, f_atm.temp_air_k.device, f_atm.temp_air_k.dtype)
        w_stride = max(int(cfg.ocean_stride), 1)
        if w_stride == 1 or (model.step_count % w_stride) == 0:
            step_ocean_waves(model.ocean_waves, u10_rel_mag, ocn_diag.f_seaice, is_ocn_w, dt * float(w_stride), mesh=active_ocn_mesh)
        langmuir_ocn = model.ocean_waves.langmuir_fac
        drag_w = torch.where(is_ocn_w, model.ocean_waves.drag_mod, torch.ones_like(ocn_diag.tau_x))
        ocn_diag.tau_x = ocn_diag.tau_x * drag_w
        ocn_diag.tau_y = ocn_diag.tau_y * drag_w

    from aoba.surface import compute_ocean_albedo_briegleb as _ocn_alb_only

    alb_ow_d, alb_ow_f = _ocn_alb_only(mu0_ocn)
    sw_net_ocn = (1.0 - torch.clamp(ocn_diag.f_seaice, 0.0, 1.0)) * (
        f_atm.sw1_dir_wm2 * (1.0 - alb_ow_d)
        + f_atm.sw1_dif_wm2 * (1.0 - alb_ow_f)
        + f_atm.sw2_dir_wm2 * (1.0 - alb_ow_d)
        + f_atm.sw2_dif_wm2 * (1.0 - alb_ow_f)
    )
    sw_par_ocn = (
        C.PAR_FRAC_OF_SW1 * (f_atm.sw1_dir_wm2 * (1.0 - alb_ow_d) + f_atm.sw1_dif_wm2 * (1.0 - alb_ow_f))
        if model.ogcm.bgc is not None
        else None
    )
    u10_ocn = torch.hypot(f_atm.u10_ms, f_atm.v10_ms) if model.ogcm.bgc is not None else None
    precip_tot_ocn = f_atm.precip_rain_kgm2s + f_atm.precip_snow_kgm2s

    ocn_stride = max(int(getattr(cfg, "ocean_stride", 1)), 1)
    tau_x_use, tau_y_use = ocn_diag.tau_x, ocn_diag.tau_y
    f_ice_use, evap_use = ocn_diag.f_seaice, ocn_diag.evap
    precip_use, sw_net_use = precip_tot_ocn, sw_net_ocn
    runoff_use = f_atm.runoff_total_kgm2s
    sw_par_use, u10_use, langmuir_use = sw_par_ocn, u10_ocn, langmuir_ocn
    if ocn_stride > 1:
        acc = model.ocn_flux_accum
        cur_cnt = int(acc.get("count", 0))
        bundle: dict[str, torch.Tensor | None] = {
            "tau_x": tau_x_use, "tau_y": tau_y_use, "f_ice": f_ice_use, "evap": evap_use,
            "precip": precip_use, "sw_net": sw_net_use, "runoff_tot": runoff_use,
            "sw_par": sw_par_use, "u10": u10_use, "langmuir": langmuir_use,
        }
        if cur_cnt == 0:
            for fk, fv in bundle.items():
                acc[fk] = fv.clone() if fv is not None else None
        else:
            for fk, fv in bundle.items():
                if fv is not None:
                    prev_v = acc.get(fk)
                    acc[fk] = (prev_v + fv) if isinstance(prev_v, torch.Tensor) else fv.clone()
        cur_cnt += 1
        acc["count"] = cur_cnt
        do_step_ogcm = cur_cnt >= ocn_stride
        if do_step_ogcm:
            inv_cnt = 1.0 / float(cur_cnt)
            tau_x_use = acc["tau_x"] * inv_cnt  # type: ignore[operator]
            tau_y_use = acc["tau_y"] * inv_cnt  # type: ignore[operator]
            f_ice_use = acc["f_ice"] * inv_cnt  # type: ignore[operator]
            evap_use = acc["evap"] * inv_cnt    # type: ignore[operator]
            precip_use = acc["precip"] * inv_cnt  # type: ignore[operator]
            sw_net_use = acc["sw_net"] * inv_cnt  # type: ignore[operator]
            runoff_use = acc["runoff_tot"] * inv_cnt  # type: ignore[operator]
            sw_par_use = (acc["sw_par"] * inv_cnt) if isinstance(acc.get("sw_par"), torch.Tensor) else None
            u10_use = (acc["u10"] * inv_cnt) if isinstance(acc.get("u10"), torch.Tensor) else None
            langmuir_use = (acc["langmuir"] * inv_cnt) if isinstance(acc.get("langmuir"), torch.Tensor) else None
            dt_ocn = dt * float(cur_cnt)
            acc.clear()
            acc["count"] = 0
        else:
            dt_ocn = dt
    else:
        do_step_ogcm = True
        dt_ocn = dt

    if do_step_ogcm:
        bgc_stride_val = max(int(getattr(cfg, "ocean_bgc_stride", 1)), 1)
        step_ogcm_voronoi(
            ogcm=model.ogcm,
            sfc=active_ocn_sfc,
            mesh=active_ocn_mesh,
            tau_x_sfc=tau_x_use,
            tau_y_sfc=tau_y_use,
            f_seaice=f_ice_use,
            evap_cell=evap_use,
            precip_cell=precip_use,
            runoff_total=runoff_use,
            runoff_glacier=torch.zeros_like(runoff_use),
            dt=dt_ocn,
            enable_seaice_drift=bool(cfg.enable_seaice_drift),
            sw_net_ocn=sw_net_use,
            sw_par_ocn=sw_par_use,
            u10_ocn=u10_use,
            co2_ppmv=model.current_co2_ppmv(),
            river_mouth_flux=None,
            enable_seaice_fct=bool(cfg.enable_seaice_fct_advection),
            enable_fct_zstar=bool(cfg.enable_ogcm_fct_zstar),
            enable_ws3_vertical_momentum=bool(cfg.enable_ogcm_ws3_vertical_momentum),
            enable_scale_aware_gm=bool(cfg.enable_ogcm_scale_aware_gm),
            enable_scale_aware_redi=bool(cfg.enable_ogcm_scale_aware_redi),
            enable_submeso=bool(cfg.enable_ogcm_submeso),
            enable_tidal_mixing=bool(cfg.enable_ogcm_tidal_mixing),
            enable_o2_omz=bool(cfg.enable_ocean_o2_omz),
            langmuir_fac=langmuir_use,
            bgc_stride=bgc_stride_val,
            gm_fn10_gamma=float(getattr(cfg, "gm_fn10_gamma", 1.6)),
            gm_eddy_tau_days=float(getattr(cfg, "gm_eddy_tau_days", 540.0)),
        )
        sss_tau_days = float(getattr(cfg, "ogcm_sss_restore_days", 30.0))
        if sss_tau_days > 0.0:
            alpha_sss = -math.expm1(-dt_ocn / max(sss_tau_days * C.SECONDS_PER_DAY, 1.0))
            wet0 = model.ogcm.wet_c[0] > 0.5
            sal0_new = torch.clamp(
                model.ogcm.sal[0] + alpha_sss * (f_atm.sss_ref_psu - model.ogcm.sal[0]),
                min=5.0,
                max=45.0,
            )
            model.ogcm.sal[0] = torch.where(wet0, sal0_new, model.ogcm.sal[0])
            if getattr(active_ocn_sfc, "s_ocean_ml", None) is not None and active_ocn_sfc.s_ocean_ml is not None:
                active_ocn_sfc.s_ocean_ml = torch.where(wet0, model.ogcm.sal[0], active_ocn_sfc.s_ocean_ml)
        model.rad_cache["_ogcm_step_gen"] = int(model.rad_cache.get("_ogcm_step_gen", 0)) + 1

    # Sync fine-ocean surface & boundary diagnostics onto host mesh for uniform diagnostics/I/O
    if has_indep_ocn:
        from aoba.ocean_coupler import ocn_to_atm_mean_batch

        host_in = torch.stack(
            [
                active_ocn_sfc.t_ocean_ml, active_ocn_sfc.m_seaice, active_ocn_sfc.swe_seaice,
                active_ocn_sfc.h_ocean_ml, ocn_diag.f_seaice, ocn_diag.t_rad_sfc, ocn_diag.evap,
                ocn_diag.shf, ocn_diag.lhf, ocn_diag.tau_x, ocn_diag.tau_y, ocn_diag.u_star,
                ocn_diag.buoy_flux, ocn_diag.alb_vis_dir, ocn_diag.alb_vis_dif,
                ocn_diag.alb_nir_dir, ocn_diag.alb_nir_dif, ocn_diag.emiss_sfc,
                f_atm.temp_air_k, f_atm.qv_air, f_atm.precip_rain_kgm2s, f_atm.precip_snow_kgm2s,
                f_atm.sw1_dir_wm2, f_atm.sw1_dif_wm2, f_atm.sw2_dir_wm2, f_atm.sw2_dif_wm2,
                f_atm.lw_dn_wm2, s_toa_ocn * mu0_ocn, sw_net_ocn,
            ],
            dim=0,
        )
        fb_zero = torch.zeros((host_in.shape[0], nc), device=host_in.device, dtype=host_in.dtype)
        mapped = ocn_to_atm_mean_batch(model.ocn_coupler, host_in, fallback_atm=fb_zero)
        (
            sfc.t_ocean_ml, sfc.m_seaice, sfc.swe_seaice, sfc.h_ocean_ml,
            f_seaice_cell, t_rad_cell, evap_cell, shf_cell, lhf_cell,
            tau_x_cell, tau_y_cell, u_star_cell, buoy_cell,
            alb_vd_cell, alb_vf_cell, alb_nd_cell, alb_nf_cell, emiss_cell,
            t_air_cell, qv_cell, rain_cell, snow_cell,
            sw1_dir_cell, sw1_dif_cell, sw2_dir_cell, sw2_dif_cell, lw_dn_cell, sw_toa_cell, sw_net_cell,
        ) = mapped.unbind(dim=0)
        if getattr(active_ocn_sfc, "s_ocean_ml", None) is not None and active_ocn_sfc.s_ocean_ml is not None and getattr(sfc, "s_ocean_ml", None) is not None:
            from aoba.ocean_coupler import ocn_to_atm_mean
            sfc.s_ocean_ml = ocn_to_atm_mean(model.ocn_coupler, active_ocn_sfc.s_ocean_ml, fallback_atm=sfc.s_ocean_ml)
    else:
        f_seaice_cell, t_rad_cell, evap_cell, shf_cell, lhf_cell = (
            ocn_diag.f_seaice, ocn_diag.t_rad_sfc, ocn_diag.evap, ocn_diag.shf, ocn_diag.lhf
        )
        tau_x_cell, tau_y_cell = ocn_diag.tau_x, ocn_diag.tau_y
        u_star_cell, buoy_cell = ocn_diag.u_star, ocn_diag.buoy_flux
        alb_vd_cell, alb_vf_cell = ocn_diag.alb_vis_dir, ocn_diag.alb_vis_dif
        alb_nd_cell, alb_nf_cell = ocn_diag.alb_nir_dir, ocn_diag.alb_nir_dif
        emiss_cell = ocn_diag.emiss_sfc
        t_air_cell, qv_cell = f_atm.temp_air_k, f_atm.qv_air
        rain_cell, snow_cell = f_atm.precip_rain_kgm2s, f_atm.precip_snow_kgm2s
        sw1_dir_cell, sw1_dif_cell = f_atm.sw1_dir_wm2, f_atm.sw1_dif_wm2
        sw2_dir_cell, sw2_dif_cell = f_atm.sw2_dir_wm2, f_atm.sw2_dif_wm2
        lw_dn_cell = f_atm.lw_dn_wm2
        sw_toa_cell = s_toa_ocn * mu0_ocn
        sw_net_cell = sw_net_ocn

    if sync_host_surface:
        is_ocn_h = sfc.surf_type == SURF_OCEAN
        t_rad_cell = torch.where(is_ocn_h, t_rad_cell, sfc.t_canopy)
        is_ocn_sub_h = sfc_sub.surf_type == SURF_OCEAN
        sfc_sub.t_ocean_ml = torch.where(is_ocn_sub_h, _cell_to_sub(sfc.t_ocean_ml, nc, n_sub), sfc_sub.t_ocean_ml)
        sfc_sub.m_seaice = torch.where(is_ocn_sub_h, _cell_to_sub(sfc.m_seaice, nc, n_sub), sfc_sub.m_seaice)
        sfc_sub.swe_seaice = torch.where(is_ocn_sub_h, _cell_to_sub(sfc.swe_seaice, nc, n_sub), sfc_sub.swe_seaice)

    # Update surface proxy diagnostics cleanly so CMIP7 / Zarr writers stay well-formed
    olr_proxy = 0.85 * C.STEFAN_BOLTZMANN * (torch.clamp(t_rad_cell, min=150.0) ** 4)
    gpp_zero = torch.zeros_like(t_rad_cell)
    precip_tot_cell = rain_cell + snow_cell
    model.rad_cache["rain"] = rain_cell
    model.rad_cache["snow"] = snow_cell
    model.rad_cache["evap"] = evap_cell
    model.rad_cache["shf"] = shf_cell
    model.rad_cache["gpp"] = gpp_zero
    model.rad_cache["olr"] = olr_proxy
    model.rad_cache["asr"] = sw_net_cell
    model.rad_cache["sw1_dir"] = sw1_dir_cell
    model.rad_cache["sw1_dif"] = sw1_dif_cell
    model.rad_cache["sw2_dir"] = sw2_dir_cell
    model.rad_cache["sw2_dif"] = sw2_dif_cell
    model.rad_cache["lw_dn"] = lw_dn_cell
    model.rad_cache["tau_x"] = tau_x_cell
    model.rad_cache["tau_y"] = tau_y_cell
    model.last_s_toa = sw_toa_cell
    model.last_sfc_diag_sub = SurfaceFluxDiagnostics(
        shf=_cell_to_sub(shf_cell, nc, n_sub),
        lhf=_cell_to_sub(lhf_cell, nc, n_sub),
        evap=_cell_to_sub(evap_cell, nc, n_sub),
        tau_x=_cell_to_sub(tau_x_cell, nc, n_sub),
        tau_y=_cell_to_sub(tau_y_cell, nc, n_sub),
        u_star=_cell_to_sub(u_star_cell, nc, n_sub),
        buoy_flux=_cell_to_sub(buoy_cell, nc, n_sub),
        alb_vis_dir=_cell_to_sub(alb_vd_cell, nc, n_sub),
        alb_vis_dif=_cell_to_sub(alb_vf_cell, nc, n_sub),
        alb_nir_dir=_cell_to_sub(alb_nd_cell, nc, n_sub),
        alb_nir_dif=_cell_to_sub(alb_nf_cell, nc, n_sub),
        t_rad_sfc=_cell_to_sub(t_rad_cell, nc, n_sub),
        emiss_sfc=_cell_to_sub(emiss_cell, nc, n_sub),
        d_disp=_cell_to_sub(torch.zeros_like(t_rad_cell), nc, n_sub),
        z0m=_cell_to_sub(torch.full_like(t_rad_cell, 1.0e-3), nc, n_sub),
        runoff_total=_cell_to_sub(torch.zeros_like(t_rad_cell), nc, n_sub),
        runoff_ice=_cell_to_sub(torch.zeros_like(t_rad_cell), nc, n_sub),
        gpp=_cell_to_sub(gpp_zero, nc, n_sub),
        f_seaice=_cell_to_sub(f_seaice_cell, nc, n_sub),
        f_snow_land=_cell_to_sub(torch.zeros_like(t_rad_cell), nc, n_sub),
    )

    _update_monthly_koppen_accum(model, t_air_cell, precip_tot_cell, dt)
    model.sim_time_sec += dt
    model.step_count += 1

    area = mesh.area_cell
    area_tot = area.sum()
    if not compute_diagnostics:
        if accum_diag_gpu is not None:
            diag_gpu = torch.stack([
                (area * t_rad_cell).sum() / area_tot,
                (area * olr_proxy).sum() / area_tot,
                (area * sw_net_cell).sum() / area_tot,
                (area * precip_tot_cell * C.SECONDS_PER_DAY).sum() / area_tot,
                torch.zeros_like(area_tot),
                torch.zeros_like(area_tot),
                (area * f_seaice_cell).sum() * 1.0e-12,
            ])
            accum_diag_gpu.add_(diag_gpu.to(dtype=accum_diag_gpu.dtype))
        return GlobalStepDiagnostics(
            sim_time_days=model.sim_time_sec / C.SECONDS_PER_DAY,
            global_mean_t_sfc_k=0.0, global_mean_olr_wm2=0.0, global_mean_asr_wm2=0.0,
            global_mean_precip_mm_day=0.0, land_mean_gpp_umol=0.0, land_mean_lai=0.0,
            seaice_area_million_km2=0.0, date_str=model.calendar.date_at(model.sim_time_sec).iso_date,
        )

    diag_vec = torch.stack([
        (area * t_rad_cell).sum() / area_tot,
        (area * olr_proxy).sum() / area_tot,
        (area * sw_net_cell).sum() / area_tot,
        (area * precip_tot_cell * C.SECONDS_PER_DAY).sum() / area_tot,
        torch.zeros_like(area_tot),
        torch.zeros_like(area_tot),
        (area * f_seaice_cell).sum() * 1.0e-12,
    ]).cpu().tolist()
    return GlobalStepDiagnostics(
        sim_time_days=model.sim_time_sec / C.SECONDS_PER_DAY,
        global_mean_t_sfc_k=diag_vec[0],
        global_mean_olr_wm2=diag_vec[1],
        global_mean_asr_wm2=diag_vec[2],
        global_mean_precip_mm_day=diag_vec[3],
        land_mean_gpp_umol=diag_vec[4],
        land_mean_lai=diag_vec[5],
        seaice_area_million_km2=diag_vec[6],
        date_str=model.calendar.date_at(model.sim_time_sec).iso_date,
    )


def _compute_crm_dyn_substeps(cfg: AOBAConfig, dt: float) -> int:
    """Derive resolution- and top-height-aware embedded CRM RK3-HEVI dynamic substep count."""
    u_cfl_ref = 115.0 if float(cfg.z_top) >= 36000.0 else 85.0
    cfl_lim = 1.20 if (int(cfg.crm_ny) > 1 and int(cfg.crm_nx) > 1) else 1.40
    n_cfl = math.ceil(u_cfl_ref * max(float(dt), 0.0) / max(cfl_lim * float(cfg.crm_dx), 1.0))
    return max(int(cfg.n_crm_dyn_substeps), int(n_cfl), 1)


def _get_pool_strat_mask(
    pool: Any, crm_distill: Any, n_act: int, dev: torch.device, min_age: int = 0
) -> torch.Tensor | None:
    """Zero-sync cached bool mask distinguishing mature spatially stratified teachers (True) from OOD/young slots (False)."""
    strat_flags = getattr(pool, "slot_is_strat_cpu", None) if pool is not None else None
    if strat_flags is not None and len(strat_flags) >= n_act:
        ages = getattr(pool, "slot_age_cpu", None)
        if min_age > 0 and ages is not None and len(ages) >= n_act:
            s_key = tuple(bool(strat_flags[i]) and (int(ages[i]) >= int(min_age)) for i in range(n_act))
        else:
            s_key = tuple(bool(x) for x in strat_flags[:n_act])
        sc = getattr(pool, "_strat_mask_cache", None)
        if sc is None or sc[0] != s_key or sc[1].device != dev:
            sm = torch.tensor(s_key, device=dev, dtype=torch.bool)
            pool._strat_mask_cache = (s_key, sm)  # type: ignore[attr-defined]
            return sm
        return sc[1]
    n_base = getattr(crm_distill, "last_n_base", None)
    if n_base is not None and 0 < int(n_base) < n_act:
        return torch.arange(n_act, device=dev, dtype=torch.int64) < int(n_base)
    return None


def harvest_pending_async_teacher(model: AOBAState) -> None:
    """Wait on any in-flight async OSSP Teacher stream, apply pool writeback, shadow metrics & online training.

    Safe to call unconditionally; returns immediately when no async Teacher launch is pending.
    """
    pend = model.rad_cache.pop("_pending_async_teacher", None)
    if pend is None:
        return
    dev = pend["dev"]
    ev_done = pend.get("ev_done")
    if ev_done is not None and dev.type == "cuda" and torch.cuda.is_available():
        _cur_st_h = torch.cuda.current_stream(dev)
        _cur_st_h.wait_event(ev_done)
        _record_cuda_tensors_on_stream(
            (pend, model.explicit_lightning, model.sparse_crm_pool),
            _cur_st_h,
        )
    if model.explicit_lightning is not None and hasattr(model.explicit_lightning, "q_chg"):
        model.rad_cache["_exp_lgt_q_chg_snap"] = model.explicit_lightning.q_chg.detach().clone()

    from aoba.crm_self_distill import (
        compute_pool_org_invariants,
        evaluate_crm_shadow_on_teachers,
        train_student_online,
    )

    pool = model.sparse_crm_pool
    if pool is None or model.crm_distill is None:
        return

    tea_out = pend["tea_out"]
    opt_keys = pend["opt_keys"]
    n_opt = len(opt_keys)
    (
        x_train_t, ctx_p_t, ctx_s_t, tgt_p_t, tgt_s_t, tgt_maps_t, has_map_t, sub_maps_t_pre,
        rain_t_tile, snow_t_tile, thm0_t_tile, qv0_t_tile,
        thm_t_post, qn_t_post, qc_t_post, qi_t_post, u_t_post, v_t_post, sp_t_rain, sp_t_snow, f_cld_t,
        rho_ctx_t, ex_ctx_t, t0_ctx_t, thm_ctx_t, qn_ctx_t, qp_ctx_t, qc_ctx_t, qi_ctx_t, u_ctx_t, v_ctx_t,
    ) = tea_out[:31]
    p_core_out = tea_out[31:42]
    p_opt_out = tea_out[42 : 42 + n_opt]
    rho_t_mean, qp_t_post, qv_t_post, gw_tx_t_cg, gw_ty_t_cg, ok_t_post = tea_out[-6:]

    p_core_dsts = (
        pool.crm.rho_d, pool.crm.u, pool.crm.v, pool.crm.w, pool.crm.theta_m,
        pool.crm.q_n, pool.crm.q_p, pool.crm.q_v, pool.crm.q_c, pool.crm.q_i, pool.crm.qke,
    )
    for dst, src in zip(p_core_dsts, p_core_out):
        if dst.data_ptr() != src.data_ptr():
            dst.copy_(src)
    for ak, src in zip(opt_keys, p_opt_out):
        dst = getattr(pool.crm, ak, None)
        if isinstance(dst, torch.Tensor) and dst.data_ptr() != src.data_ptr():
            dst.copy_(src)

    t_idx = pend["t_idx"]
    n_pool_act = int(pend["n_pool_act"])
    nc = int(pend["nc"])
    dt = float(pend["dt"])
    step_count_launch = int(pend["step_count"])
    k_top_crm_sp = pend["k_top_crm_sp"]
    atmos = model.atmos
    zero_t = pend["zero_t"]
    buoy_t = pend["buoy_t"]
    m_org_t = pend["m_org_t"]
    shf_t = pend["shf_t"]
    evap_t = pend["evap_t"]
    land_mask_t = pend["land_mask_t"]
    dz_c_t = pend["dz_c_t"]

    with torch.no_grad():
        model.rad_cache["_last_pool_org_inv"] = compute_pool_org_invariants(
            pool.crm.q_n, pool.crm.w, dx=float(model.cfg.crm_dx), dy=float(model.cfg.crm_dx),
        ).detach()

    _m_loc: torch.Tensor | None = None
    _sh_loc: torch.Tensor | None = None
    _skip_immature_all = False
    _skip_shadow_immature = False
    _strat_min_age_eff = 0
    if (
        model.crm_distill.steps_seen >= model.crm_distill.warmup_steps
        and len(getattr(pool, "slot_age_cpu", ())) >= n_pool_act
    ):
        _min_mature = min(16, max(n_pool_act // 2, 1))
        _strat_min_age = 4 if int(model.crm_distill.dwell_steps) >= 12 else 2
        _strat_min_age_eff = _strat_min_age
        _strat_flags = getattr(pool, "slot_is_strat_cpu", None)
        _m_list = [i for i in range(n_pool_act) if pool.slot_age_cpu[i] >= 0]
        if _strat_flags is not None and len(_strat_flags) >= n_pool_act:
            _sh_list = [i for i in range(n_pool_act) if (pool.slot_age_cpu[i] >= 4 and _strat_flags[i])]
        else:
            _sh_list = [i for i in range(n_pool_act) if pool.slot_age_cpu[i] >= 4]
        _dev_loc = t_idx.device
        if len(_m_list) < _min_mature:
            _skip_immature_all = True
        elif len(_m_list) < n_pool_act:
            _m_key = tuple(_m_list)
            _mc = getattr(pool, "_m_loc_cache", None)
            if _mc is None or _mc[0] != _m_key or _mc[1].device != _dev_loc:
                _m_loc = torch.tensor(_m_list, device=_dev_loc, dtype=torch.int64)
                pool._m_loc_cache = (_m_key, _m_loc)  # type: ignore[attr-defined]
            else:
                _m_loc = _mc[1]
        if _strat_flags is not None and len(_strat_flags) >= n_pool_act:
            if len(_sh_list) < _min_mature:
                _skip_shadow_immature = True
            elif len(_sh_list) < n_pool_act:
                _sh_key = tuple(_sh_list)
                _sc = getattr(pool, "_sh_loc_cache", None)
                if _sc is None or _sc[0] != _sh_key or _sc[1].device != _dev_loc:
                    _sh_loc = torch.tensor(_sh_list, device=_dev_loc, dtype=torch.int64)
                    pool._sh_loc_cache = (_sh_key, _sh_loc)  # type: ignore[attr-defined]
                else:
                    _sh_loc = _sc[1]
        else:
            if len(_sh_list) < _min_mature:
                _skip_shadow_immature = True
            elif len(_sh_list) < n_pool_act:
                _sh_key = tuple(_sh_list)
                _sc = getattr(pool, "_sh_loc_cache", None)
                if _sc is None or _sc[0] != _sh_key or _sc[1].device != _dev_loc:
                    _sh_loc = torch.tensor(_sh_list, device=_dev_loc, dtype=torch.int64)
                    pool._sh_loc_cache = (_sh_key, _sh_loc)  # type: ignore[attr-defined]
                else:
                    _sh_loc = _sc[1]
    elif (
        model.crm_distill.warmup_steps >= 12
        and len(getattr(pool, "slot_age_cpu", ())) >= n_pool_act
    ):
        _m_list = [i for i in range(n_pool_act) if pool.slot_age_cpu[i] >= 1]
        _dev_loc = t_idx.device
        if len(_m_list) < 1:
            _skip_immature_all = True
            _skip_shadow_immature = True
        elif len(_m_list) < n_pool_act:
            _m_key = tuple(_m_list)
            _mc = getattr(pool, "_m_loc_cache", None)
            if _mc is None or _mc[0] != _m_key or _mc[1].device != _dev_loc:
                _m_loc = torch.tensor(_m_list, device=_dev_loc, dtype=torch.int64)
                pool._m_loc_cache = (_m_key, _m_loc)  # type: ignore[attr-defined]
            else:
                _m_loc = _mc[1]
            _sh_loc = _m_loc

    _tea_str_h = _resolve_effective_async_teacher_stride(model.cfg, model.crm_distill)
    _tea_launch_idx = step_count_launch // _tea_str_h
    _sh_div_h = 2 if _tea_str_h >= 3 else max(4 // _tea_str_h, 1)
    _strat_t_full = _get_pool_strat_mask(
        pool, model.crm_distill, n_pool_act, t_idx.device, min_age=_strat_min_age_eff
    )
    if not _skip_shadow_immature and bool(model.cfg.enable_distill_shadow_diag) and (
        step_count_launch < 8 or (_tea_launch_idx % _sh_div_h == 0)
    ):
        ny_f, nx_f = int(pool.crm.u.shape[-2]), int(pool.crm.u.shape[-1])
        ny_t, nx_t = int(pool.ny_tile), int(pool.nx_tile)
        u0_s, v0_s = pool.crm.u[0], pool.crm.v[0]
        u0_c = 0.5 * (u0_s + torch.roll(u0_s, 1, dims=-1)) if nx_f > 1 else u0_s
        v0_c = 0.5 * (v0_s + torch.roll(v0_s, 1, dims=-2)) if ny_f > 1 else v0_s
        spd0 = torch.hypot(u0_c, v0_c)
        if ny_f == ny_t and nx_f == nx_t:
            wind0_t_tile = spd0
        else:
            wind0_t_tile = spd0.reshape(spd0.shape[0], ny_t, ny_f // ny_t, nx_t, nx_f // nx_t).mean(dim=(-3, -1))
        _r_sc_sh = torch.clamp(rho_t_mean, min=1.0e-8) / torch.clamp(rho_ctx_t, min=1.0e-8)
        _qn_sh = qn_t_post * _r_sc_sh
        _qc_sh = qc_t_post * _r_sc_sh
        _qi_sh = qi_t_post * _r_sc_sh
        if _sh_loc is not None:
            _sh_t = t_idx.index_select(0, _sh_loc)
            evaluate_crm_shadow_on_teachers(
                model.crm_distill, x_train_t.index_select(0, _sh_loc),
                rho_ctx_t.index_select(1, _sh_loc), dz_c_t.index_select(1, _sh_loc),
                ex_ctx_t.index_select(1, _sh_loc), t0_ctx_t.index_select(0, _sh_loc),
                thm_ctx_t.index_select(1, _sh_loc), qn_ctx_t.index_select(1, _sh_loc), qp_ctx_t.index_select(1, _sh_loc),
                qc_ctx_t.index_select(1, _sh_loc), qi_ctx_t.index_select(1, _sh_loc),
                u_ctx_t.index_select(1, _sh_loc), v_ctx_t.index_select(1, _sh_loc),
                zero_t.index_select(0, _sh_loc), zero_t.index_select(0, _sh_loc),
                zero_t.index_select(0, _sh_loc), zero_t.index_select(0, _sh_loc),
                dt,
                thm_t_post=thm_t_post.index_select(1, _sh_loc), qn_t_post=_qn_sh.index_select(1, _sh_loc),
                qc_t_post=_qc_sh.index_select(1, _sh_loc), qi_t_post=_qi_sh.index_select(1, _sh_loc),
                u_t_post=u_t_post.index_select(1, _sh_loc), v_t_post=v_t_post.index_select(1, _sh_loc),
                rain_t_cell=sp_t_rain.index_select(0, _sh_loc), snow_t_cell=sp_t_snow.index_select(0, _sh_loc),
                f_cld_t=f_cld_t.index_select(1, _sh_loc),
                sub_maps_t=(sub_maps_t_pre.index_select(0, _sh_loc) if sub_maps_t_pre is not None else None),
                rain_t_tile=rain_t_tile.index_select(0, _sh_loc), snow_t_tile=snow_t_tile.index_select(0, _sh_loc),
                thm0_t_tile=thm0_t_tile.index_select(0, _sh_loc), qv0_t_tile=qv0_t_tile.index_select(0, _sh_loc),
                wind0_t_tile=wind0_t_tile.index_select(0, _sh_loc),
                land_mask_tile=land_mask_t.index_select(0, _sh_loc),
                shf_tile=shf_t.index_select(0, _sh_loc), evap_tile=evap_t.index_select(0, _sh_loc),
                t_cell_idx=_sh_t,
                step_count=step_count_launch,
                buoy_flux_sfc=buoy_t.index_select(0, _sh_loc),
                m_org=m_org_t.index_select(0, _sh_loc),
                valid_mask=ok_t_post.index_select(0, _sh_loc),
            )
        else:
            evaluate_crm_shadow_on_teachers(
                model.crm_distill, x_train_t,
                rho_ctx_t, dz_c_t, ex_ctx_t, t0_ctx_t,
                thm_ctx_t, qn_ctx_t, qp_ctx_t,
                qc_ctx_t, qi_ctx_t, u_ctx_t, v_ctx_t,
                zero_t, zero_t, zero_t, zero_t,
                dt,
                thm_t_post=thm_t_post, qn_t_post=_qn_sh, qc_t_post=_qc_sh, qi_t_post=_qi_sh,
                u_t_post=u_t_post, v_t_post=v_t_post,
                rain_t_cell=sp_t_rain, snow_t_cell=sp_t_snow, f_cld_t=f_cld_t,
                sub_maps_t=sub_maps_t_pre,
                rain_t_tile=rain_t_tile, snow_t_tile=snow_t_tile,
                thm0_t_tile=thm0_t_tile, qv0_t_tile=qv0_t_tile, wind0_t_tile=wind0_t_tile,
                land_mask_tile=land_mask_t,
                shf_tile=shf_t, evap_tile=evap_t,
                t_cell_idx=t_idx,
                step_count=step_count_launch,
                buoy_flux_sfc=buoy_t,
                m_org=m_org_t,
                valid_mask=ok_t_post,
            )

    if model.crm_distill.steps_seen < model.crm_distill.warmup_steps or model.crm_distill.grad_updates < 96:
        n_cgrad = 4
    elif model.crm_distill.grad_updates >= 7200 and model.crm_distill.ema_val_rmse_thm < 0.8:
        _cgrad_div = 2 if _tea_str_h >= 3 else max(4 // _tea_str_h, 1)
        n_cgrad = 1 if (_tea_launch_idx % _cgrad_div == 0) else 0
    elif model.crm_distill.grad_updates >= 3600 and model.crm_distill.ema_val_rmse_thm < 1.2:
        _cgrad_div2 = 2 if _tea_str_h == 1 else 1
        n_cgrad = 1 if (_tea_launch_idx % _cgrad_div2 == 0) else 0
    elif model.crm_distill.grad_updates >= 1200 and model.crm_distill.ema_val_rmse_thm < 2.0:
        n_cgrad = 1
    else:
        n_cgrad = 2
    if not _skip_immature_all:
        _allow_res_h = not _in_crm_coldstart(model.cfg, model.crm_distill)
        if _m_loc is not None:
            train_student_online(
                model.crm_distill,
                x_train_t.index_select(0, _m_loc),
                ctx_p_t.index_select(0, _m_loc),
                ctx_s_t.index_select(0, _m_loc),
                tgt_p_t.index_select(0, _m_loc),
                tgt_s_t.index_select(0, _m_loc),
                dt,
                n_grad_steps=n_cgrad,
                sub_maps_fresh=(sub_maps_t_pre.index_select(0, _m_loc) if sub_maps_t_pre is not None else None),
                tgt_maps_fresh=(tgt_maps_t.index_select(0, _m_loc) if tgt_maps_t is not None else None),
                tgt_has_map_fresh=(has_map_t.index_select(0, _m_loc) if has_map_t is not None else None),
                valid_mask=ok_t_post.index_select(0, _m_loc),
                strat_mask=(_strat_t_full.index_select(0, _m_loc) if _strat_t_full is not None else None),
                allow_reservoir=_allow_res_h,
            )
        else:
            train_student_online(
                model.crm_distill, x_train_t, ctx_p_t, ctx_s_t, tgt_p_t, tgt_s_t, dt,
                n_grad_steps=n_cgrad,
                sub_maps_fresh=sub_maps_t_pre,
                tgt_maps_fresh=tgt_maps_t,
                tgt_has_map_fresh=has_map_t,
                valid_mask=ok_t_post,
                strat_mask=_strat_t_full,
                allow_reservoir=_allow_res_h,
            )

    if k_top_crm_sp is not None:
        _gw_tx_full = torch.zeros((nc,), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)
        _gw_ty_full = torch.zeros_like(_gw_tx_full)
        _gw_mask_full = torch.zeros_like(_gw_tx_full)
        _gw_tx_full.index_copy_(0, t_idx, torch.nan_to_num(gw_tx_t_cg.detach(), nan=0.0, posinf=0.0, neginf=0.0))
        _gw_ty_full.index_copy_(0, t_idx, torch.nan_to_num(gw_ty_t_cg.detach(), nan=0.0, posinf=0.0, neginf=0.0))
        _gw_mask_full.index_fill_(0, t_idx, 1.0)
        model.rad_cache["_sp_gw_tx"] = _gw_tx_full
        model.rad_cache["_sp_gw_ty"] = _gw_ty_full
        model.rad_cache["_sp_gw_mask"] = _gw_mask_full

    model.crm_distill.teacher_frac_last = float(t_idx.numel()) / float(max(nc, 1))
    model.rad_cache["_last_pool_prec_t"] = (t_idx.detach().clone(), (sp_t_rain + sp_t_snow).detach().clone())
    if pend.get("do_lightning") and model.lightning_distill is not None:
        from aoba.lightning_explicit import step_ossp_distilled_lightning

        _, model.explicit_lightning = step_ossp_distilled_lightning(
            lightning_scheme=pend["lscheme"],
            explicit_state=model.explicit_lightning,
            distill_state=model.lightning_distill,
            teacher_crm=pool.crm,
            t_idx=t_idx,
            s_idx=pend["s_idx"],
            rho_host=pend.get("rho_h_t", pend["rho_h"]),
            theta_m_host=pend.get("thm_h_t", pend["thm_h"]),
            q_v_host=pend.get("qv_h_t", pend["qv_h"]),
            q_c_host=pend.get("qc_h_t", pend["qc_h"]),
            q_i_host=pend.get("qi_h_t", pend["qi_h"]),
            q_p_host=pend.get("qp_h_t", pend["qp_h"]),
            z_c_host=pend.get("zc_h_t", pend["zc_h"]),
            dz_c_host=pend.get("dzc_h_t", pend["dzc_h"]),
            area_cell=model.mesh.area_cell,
            rain_3d=pend.get("rain_h3d_t", pend["rain_h3d"]),
            snow_3d=pend.get("snow_h3d_t", pend["snow_h3d"]),
            rain_t_3d=rain_t_tile,
            snow_t_3d=snow_t_tile,
            buoy_sfc=pend.get("buoy_h_t", pend["buoy_h"]),
            ny_out=int(pend["ny_out"]),
            nx_out=int(pend["nx_out"]),
            dx_crm=float(model.cfg.crm_dx),
            dt=dt,
            has_pool=True,
            k_top_trop=pend["k_trop_lt"],
            ccn_cell=pend.get("ccn_h_t", pend["ccn_h"]),
            teacher_post_means=(rho_t_mean, thm_t_post, qv_t_post, qc_t_post, qi_t_post, qp_t_post),
            any_slot_rotated=pend["rotated_flag"],
            teacher_only=True,
            precomputed_teacher_out=pend["lt_pre"],
            n_base_cohort=pend.get("n_base_lt"),
            strat_mask=pend.get("strat_mask_lt"),
        )


# AOBA Formulation Eqs. (8.13), (9.8)
def step_aoba_model(
    model: AOBAState,
    compute_diagnostics: bool = True,
    sync_host_surface: bool = True,
    accum_diag_gpu: torch.Tensor | None = None,
) -> GlobalStepDiagnostics:
    """Advance the global 1:1 Superparameterized AOBA Earth System Model by `cfg.dt_host` [s]."""
    assert model.sfc_sub is not None and model.clim_sub is not None
    cfg = model.cfg
    set_fp16_fast_dynamics_default(bool(getattr(cfg, "enable_fp16_fast_dynamics", True)))
    set_crm_ws3_vertical_momentum(bool(cfg.enable_crm_ws3_vertical_momentum))
    set_scvt_ws3_vertical_momentum(bool(cfg.enable_scvt_ws3_vertical_momentum))
    use_rk3_3d = bool(cfg.enable_crm_rk3_tracer_transport) and int(cfg.crm_ny) > 1
    set_crm_rk3_tracer_transport(use_rk3_3d)
    if str(cfg.ocean_mode).strip().lower() == "ogcm_only":
        return _step_aoba_ogcm_only(
            model,
            compute_diagnostics=compute_diagnostics,
            sync_host_surface=sync_host_surface,
            accum_diag_gpu=accum_diag_gpu,
        )
    _m_cg_uid = get_obj_cuda_graph_uid(model)
    mesh = model.mesh
    vgrid = model.vgrid
    atmos = model.atmos
    atmos_mode = ensure_atmos_grid_state(mesh, atmos, getattr(cfg, "atmos_grid_mode", "ac"))
    crm = model.crm
    sfc = model.sfc
    sfc_sub = model.sfc_sub
    clim = model.clim
    clim_sub = model.clim_sub

    dt = cfg.dt_host
    nz, nc, ny, nx = crm.rho_d.shape
    ny_full, nx_full = resolve_effective_crm_grid(cfg)
    n_crm_full = ny_full * nx_full
    ny_t, nx_t = resolve_crm_sfc_tile_grid(ny_full, nx_full, getattr(cfg, "crm_sfc_tiles", 0))
    n_crm = ny * nx
    m_crm = nc * n_crm
    n_sub = ny_t * nx_t
    m_sub = nc * n_sub
    pool = getattr(model, "sparse_crm_pool", None)
    has_pool = pool is not None

    _urb_concentric = bool(getattr(cfg, "enable_maml_urban", False))

    def _c2s(x: torch.Tensor, n_cells: int = nc) -> torch.Tensor:
        return _crm_to_sfc_tile(x, n_cells, n_sub, n_crm, ny=ny, nx=nx, ny_t=ny_t, nx_t=nx_t, concentric_center=_urb_concentric)

    def _s2c(x: torch.Tensor, n_cells: int = nc) -> torch.Tensor:
        return _sfc_tile_to_crm(x, n_cells, n_sub, n_crm, ny=ny, nx=nx, ny_t=ny_t, nx_t=nx_t, concentric_center=_urb_concentric)

    def _f2s(x: torch.Tensor, n_cells: int) -> torch.Tensor:
        return _crm_to_sfc_tile(x, n_cells, n_sub, n_crm_full, ny=ny_full, nx=nx_full, ny_t=ny_t, nx_t=nx_t, concentric_center=_urb_concentric)

    def _s2f(x: torch.Tensor, n_cells: int) -> torch.Tensor:
        return _sfc_tile_to_crm(x, n_cells, n_sub, n_crm_full, ny=ny_full, nx=nx_full, ny_t=ny_t, nx_t=nx_t, concentric_center=_urb_concentric)

    # Pre-synchronize teacher-only SparseCRMPool once per step so both full-3D ICA/TICA radiation
    # and full-3D RK3-HEVI CRM dynamics operate on the exact same slot-preserving teacher cohort.
    t_pool_idx: torch.Tensor | None = None
    s_pool_idx: torch.Tensor | None = None
    n_pool_act = 0
    _pool_synced_this_step = True
    _rad_str_top = max(int(cfg.rad_stride), 1)
    _need_rad_top = (not model.rad_cache) or ("q_rad_sub" not in model.rad_cache) or ((model.step_count % _rad_str_top) == 0)
    _async_tea_str_cfg = max(int(getattr(cfg, "async_teacher_stride", 1)), 1)
    _async_tea_str = _resolve_effective_async_teacher_stride(cfg, model.crm_distill)
    _enable_async_tea = bool(getattr(cfg, "enable_async_teacher_crm", True))
    _want_split_async = bool(_enable_async_tea or (_async_tea_str_cfg > 1) or (has_pool and can_use_cuda_graph(atmos.rho_d.device)))
    _in_wup_top = (model.crm_distill is None) or (model.crm_distill.steps_seen < model.crm_distill.warmup_steps)
    _will_launch_tea = _in_wup_top or ((model.step_count % _async_tea_str) == 0)
    _pend_top = model.rad_cache.get("_pending_async_teacher")
    if (not _want_split_async) or _need_rad_top or _in_wup_top or compute_diagnostics or (not has_pool):
        harvest_pending_async_teacher(model)
        _pend_top = None
    _sync_pool_now = None
    if has_pool:
        assert pool is not None
        get_obj_cuda_graph_uid(pool.crm)
        from aoba.crm_self_distill import (
            init_crm_self_distill_state,
            select_teacher_indices,
            sync_sparse_crm_pool,
        )

        if model.crm_distill is None:
            model.crm_distill = init_crm_self_distill_state(
                n_cells=nc,
                nz=nz,
                device=atmos.rho_d.device,
                stride=resolve_effective_crm_distill_stride(cfg, nc),
                warmup_steps=int(cfg.crm_distill_warmup_steps),
                dwell_steps=int(cfg.crm_distill_dwell_steps),
                hidden_dim=int(cfg.crm_distill_hidden_dim),
                replay_size=int(cfg.crm_distill_replay_size),
                ny=ny_t,
                nx=nx_t,
                k_top_crm=model.rad_cache.get("_k_top_crm_sp"),
                dt_host=float(cfg.dt_host),
                async_teacher_stride=max(int(getattr(cfg, "async_teacher_stride", 1)), 1),
            )

        def _sync_pool_now_impl() -> tuple[torch.Tensor, torch.Tensor, int]:
            assert pool is not None and model.crm_distill is not None
            _kl_ood = model.rad_cache.get("_k_top_crm_sp")
            _kl_s = int(_kl_ood) if (_kl_ood is not None and 0 < int(_kl_ood) < nz) else nz
            _cwp_ood = (
                atmos.rho_d[:_kl_s]
                * atmos.dz_c[:_kl_s]
                * (torch.clamp(atmos.q_c[:_kl_s], min=0.0) + torch.clamp(atmos.q_i[:_kl_s], min=0.0))
            ).sum(dim=0)
            _cold_dwell = (
                min(int(model.crm_distill.dwell_steps), 12)
                if ((not _in_wup_top) and _in_crm_coldstart(cfg, model.crm_distill))
                else None
            )
            pool_sel = select_teacher_indices(
                model.crm_distill,
                allow_sparse_warmup=True,
                state_ood_score=_cwp_ood,
                teacher_stride=(1 if _in_wup_top else _async_tea_str),
                dwell_override=_cold_dwell,
            )
            assert pool_sel is not None
            t_raw_pool, s_sel = pool_sel
            prev_qrad_4d = (
                model.rad_cache["q_rad_sub"].reshape(nz, nc, ny_t, nx_t)
                if ("q_rad_sub" in model.rad_cache and model.rad_cache["q_rad_sub"].shape[-1] == m_sub)
                else None
            )
            t_sel, n_act = sync_sparse_crm_pool(
                pool, t_raw_pool, crm, atmos.rho_d, mesh.f_cell,
                tile_q_rad_4d=prev_qrad_4d, step_seed=model.step_count,
                n_base=getattr(model.crm_distill, "last_n_base", None),
            )
            pool._last_cohort = (t_sel, s_sel, n_act)  # type: ignore[attr-defined]
            return t_sel, s_sel, n_act

        _sync_pool_now = _sync_pool_now_impl
        _cached_cohort = getattr(pool, "_last_cohort", None)
        if (_pend_top is not None or (not _will_launch_tea)) and _cached_cohort is not None:
            t_pool_idx, s_pool_idx, n_pool_act = _cached_cohort
            pool._rotated_last_sync = False  # type: ignore[attr-defined]
            _pool_synced_this_step = not (_pend_top is not None and _will_launch_tea)
        else:
            t_pool_idx, s_pool_idx, n_pool_act = _sync_pool_now()
            _pool_synced_this_step = True

    # 1. Orbital solar geometry & zero-sync GPU local solar noon detection
    yr_sec_trop = C.DAYS_PER_YEAR * C.SECONDS_PER_DAY
    day_sec = (
        (2.0 * math.pi / abs(float(cfg.omega)))
        if (abs(float(cfg.omega)) > 1.0e-9 and abs(float(cfg.omega) - C.OMEGA_EARTH) > 1.0e-7 * C.OMEGA_EARTH)
        else C.SECONDS_PER_DAY
    )
    _, t_diur_prev = model.calendar.orbital_times_sec(model.sim_time_sec, yr_sec_trop)
    t_seas_next, t_diur_next = model.calendar.orbital_times_sec(model.sim_time_sec + dt, yr_sec_trop)
    if str(getattr(cfg, "insolation_mode", "seasonal")).strip().lower() == "rcemip_constant":
        crossed_day_tl = int((model.sim_time_sec + dt) // C.SECONDS_PER_DAY) > int(model.sim_time_sec // C.SECONDS_PER_DAY)
        crossed_noon_gpu = torch.full((nc,), crossed_day_tl, dtype=torch.bool, device=mesh.lon_cell.device)
    elif bool(cfg.enable_tidal_lock):
        crossed_day_tl = int((model.sim_time_sec + dt) // C.SECONDS_PER_DAY) > int(model.sim_time_sec // C.SECONDS_PER_DAY)
        crossed_noon_gpu = torch.full((nc,), crossed_day_tl, dtype=torch.bool, device=mesh.lon_cell.device)
    else:
        frac_prev = (t_diur_prev % day_sec) / day_sec
        frac_next = (t_diur_next % day_sec) / day_sec
        h_raw_prev = 2.0 * math.pi * frac_prev + mesh.lon_cell - math.pi
        h_raw_next = 2.0 * math.pi * frac_next + mesh.lon_cell - math.pi
        h_prev_gpu = torch.atan2(torch.sin(h_raw_prev), torch.cos(h_raw_prev))
        h_next_gpu = torch.atan2(torch.sin(h_raw_next), torch.cos(h_raw_next))
        crossed_noon_gpu = (h_prev_gpu < 0.0) & (h_next_gpu >= 0.0) & ((h_next_gpu - h_prev_gpu) < math.pi)
    # Optional analytical Milankovitch orbital evolution (Berger, 1978; Laskar et al., 2004)
    obl_now, ecc_now, peri_now = cfg.obliquity_deg, cfg.eccentricity, cfg.perihelion_deg
    if bool(cfg.enable_milankovitch_orbit):
        from aoba.planetary_geochem import compute_milankovitch_orbital_params

        sim_yr_now = model.sim_time_sec / yr_sec_trop
        t_kyr = float(cfg.milankovitch_start_kyr) + (sim_yr_now * 1.0e-3) * max(float(cfg.milankovitch_accel_factor), 1.0)
        ecc_now, obl_now, peri_now = compute_milankovitch_orbital_params(t_kyr)
    # Optional 11-year Schwabe solar cycle modulation of TSI & stratospheric UV
    s0_eff = float(cfg.solar_constant)
    uv_j_o2_scale = 1.0
    if bool(cfg.enable_solar_cycle) or bool(cfg.enable_volcanic_aerosols):
        from aoba.volcanic_solar import (
            compute_solar_cycle_modulation,
            ensure_cmip7_background_volcanic_state,
            init_volcanic_solar_state,
        )

        if model.volcanic_solar is None:
            model.volcanic_solar = init_volcanic_solar_state(nc, atmos.rho_d.device, atmos.rho_d.dtype)
        if bool(cfg.enable_volcanic_aerosols) and str(getattr(cfg, "volcanic_mode", "pulse") or "pulse").strip().lower() in (
            "cmip7_background",
            "pi_background",
            "constant_1850",
        ):
            ensure_cmip7_background_volcanic_state(model.volcanic_solar)
        if bool(cfg.enable_solar_cycle):
            _smode = str(getattr(cfg, "solar_mode", "analytic") or "analytic").strip().lower()
            if _smode not in ("", "analytic", "sine", "schwabe"):
                if model.solar_tsi_series is None:
                    from aoba.volcanic_solar import resolve_solar_tsi_series

                    model.solar_tsi_series = resolve_solar_tsi_series(_smode, str(getattr(cfg, "solar_csv_path", "")))
                if model.solar_tsi_series is not None:
                    tsi_d, uv_j_o2_scale = model.solar_tsi_series.evaluate(
                        model.calendar.decimal_year_at(model.sim_time_sec),
                        base_solar_constant=float(cfg.solar_constant),
                    )
                else:
                    tsi_d, uv_j_o2_scale = compute_solar_cycle_modulation(
                        model.sim_time_sec / C.SECONDS_PER_DAY,
                        amp_wm2=cfg.solar_cycle_amp_wm2,
                        period_yr=cfg.solar_cycle_period_yr,
                        phase_yr=cfg.solar_cycle_phase_yr,
                    )
            else:
                tsi_d, uv_j_o2_scale = compute_solar_cycle_modulation(
                    model.sim_time_sec / C.SECONDS_PER_DAY,
                    amp_wm2=cfg.solar_cycle_amp_wm2,
                    period_yr=cfg.solar_cycle_period_yr,
                    phase_yr=cfg.solar_cycle_phase_yr,
                )
            model.volcanic_solar.tsi_delta_wm2 = tsi_d
            model.volcanic_solar.uv_j_o2_scale = uv_j_o2_scale
            s0_eff = max(100.0, s0_eff + tsi_d)
    if str(getattr(cfg, "insolation_mode", "seasonal")).strip().lower() == "rcemip_constant":
        mu0_val = float(getattr(cfg, "rcemip_cos_zenith", 0.7426))
        mu0 = torch.full((nc,), mu0_val, device=mesh.lat_cell.device, dtype=atmos.rho_d.dtype)
        s_toa = torch.full((nc,), s0_eff, device=mesh.lat_cell.device, dtype=atmos.rho_d.dtype)
        hour_angle_cell = torch.zeros((nc,), device=mesh.lat_cell.device, dtype=atmos.rho_d.dtype)
        sin_dec_rad, cos_dec_rad = 0.0, 1.0
    elif bool(cfg.enable_tidal_lock):
        from aoba.planetary_presets import compute_tidally_locked_insolation

        mu0, s_toa, hour_angle_cell = compute_tidally_locked_insolation(
            mesh.lat_cell,
            mesh.lon_cell,
            s0_eff,
            substellar_lon_deg=float(getattr(cfg, "substellar_lon_deg", 0.0)),
        )
        crossed_noon_gpu = crossed_noon_gpu & (mu0 > 0.05)
        sin_dec_rad, cos_dec_rad = 0.0, 1.0
    else:
        mu0, s_toa, hour_angle_cell = compute_orbital_insolation(
            t_seas_next, mesh.lat_cell, mesh.lon_cell,
            s0_eff, obl_now, ecc_now, peri_now,
            t_diurnal_sec=t_diur_next, diurnal_cycle=cfg.diurnal_cycle,
            day_period_sec=day_sec,
        )
        sin_dec_rad, cos_dec_rad = _compute_solar_declination_sincos(
            t_seas_next, obl_now, ecc_now, peri_now
        )
    mu0_sub = _cell_to_sub(mu0, nc, n_sub)
    s_toa_sub = _cell_to_sub(s_toa, nc, n_sub)

    if not bool(cfg.enable_superparam):
        u_h0_s, v_h0_s = get_atmos_cell_winds(mesh, atmos)
        crm.rho_d.copy_(atmos.rho_d.unsqueeze(-1).unsqueeze(-1).expand_as(crm.rho_d))
        crm.theta_m.copy_(atmos.theta_m.unsqueeze(-1).unsqueeze(-1).expand_as(crm.theta_m))
        crm.q_n.copy_(atmos.q_n.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_n))
        crm.q_p.copy_(atmos.q_p.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_p))
        crm.q_v.copy_(atmos.q_v.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_v))
        crm.q_c.copy_(atmos.q_c.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_c))
        crm.q_i.copy_(atmos.q_i.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_i))
        crm.u.copy_(u_h0_s.unsqueeze(-1).unsqueeze(-1).expand_as(crm.u))
        crm.v.copy_(v_h0_s.unsqueeze(-1).unsqueeze(-1).expand_as(crm.v))
        crm.w.copy_(atmos.w.unsqueeze(-1).unsqueeze(-1).expand_as(crm.w))

    # 2. Subcolumn CRM lowest-layer meteorology & host cell reference heights
    rho_crm_flat = crm.rho_d.reshape(nz, m_crm)
    thm_crm_flat = crm.theta_m.reshape(nz, m_crm)
    qv_crm_flat = crm.q_v.reshape(nz, m_crm)
    qc_crm_flat = crm.q_c.reshape(nz, m_crm)
    qi_crm_flat = crm.q_i.reshape(nz, m_crm)
    need_rad = (not model.rad_cache) or ("q_rad_sub" not in model.rad_cache) or (model.step_count % max(cfg.rad_stride, 1) == 0)
    z_rel_c = atmos.z_c - atmos.z_w[0:1]

    def _pre_surface_met_body(ins: list[torch.Tensor]) -> list[torch.Tensor]:
        cu0, cv0, cr0, cth0, cqv0, dz0_c, zr0, h_can = ins
        u_crm_0 = (0.5 * (cu0 + torch.roll(cu0, 1, dims=-1))).reshape(m_crm)
        v_crm_0 = (0.5 * (cv0 + torch.roll(cv0, 1, dims=-2))).reshape(m_crm)
        us0 = _c2s(u_crm_0)
        vs0 = _c2s(v_crm_0)
        rs0 = _c2s(cr0)
        ths0 = _c2s(cth0)
        qvs0 = _c2s(cqv0)
        ps0, _, ts0 = diagnose_pressure_temperature(rs0, ths0, qvs0)
        dz0_s = _cell_to_sub(dz0_c, nc, n_sub)
        psfc_s = ps0 + C.GRAVITY * rs0 * (1.0 + qvs0) * dz0_s
        # CLM5 Sec. 5.1 Eq. (5.1): lowest model level z_1 defines reference height above displacement plane d
        zref_s = torch.clamp(_cell_to_sub(zr0, nc, n_sub), min=5.0)
        return [us0, vs0, rs0, ths0, qvs0, ps0, ts0, psfc_s, zref_s, dz0_s]

    dz0_col = atmos.z_c[0] - atmos.z_w[0]
    _pre_met_in = [
        crm.u[0], crm.v[0], rho_crm_flat[0], thm_crm_flat[0], qv_crm_flat[0],
        dz0_col, z_rel_c[0], sfc_sub.bio.h_canopy,
    ]
    if can_use_cuda_graph(atmos.rho_d.device):
        _pre_met_out = run_cuda_graph_cached(
            ("pre_surface_met", nz, nc, ny, nx, n_sub, int(atmos.z_c.data_ptr()), _urb_concentric),
            _pre_met_in,
            _pre_surface_met_body,
            warmup_calls=0,
            clone_outputs=True,
            suppress_inner_graphs=True,
        )
    else:
        _pre_met_out = _pre_surface_met_body(_pre_met_in)
    (
        u_sub_0, v_sub_0, rho_sub_0, thm_sub_0, qv_sub_0,
        pres_sub_0, temp_sub_0, pres_sfc_sub, z_ref_rel_sub, dz0_sub,
    ) = _pre_met_out

    # 3. Subcolumn surface albedos & ICA 4-band radiative transfer across all `[Nz, m_sub]`
    _se_lulcc = bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None
    if bool(cfg.enable_lulcc) or _se_lulcc:
        from aoba.maml_land_subgrid import distribute_lulcc_to_maml_tiles, init_maml_subgrid_land_state

        if model.maml_land is None:
            model.maml_land = init_maml_subgrid_land_state(sfc_sub.surf_type, sfc_sub.sigma_topo, nc, n_sub)
        if _se_lulcc:
            _se_l = model.socioecon
            _fc_c = _se_l.f_crop_cell.to(device=temp_sub_0.device, dtype=temp_sub_0.dtype)
            _fp_c = _se_l.f_pasture_cell.to(device=temp_sub_0.device, dtype=temp_sub_0.dtype)
            _fi_c = _se_l.f_irrig_cell.to(device=temp_sub_0.device, dtype=temp_sub_0.dtype)
            _nf_c = _se_l.n_fert_cell.to(device=temp_sub_0.device, dtype=temp_sub_0.dtype)
            _pv_c = _se_l.f_solar_pv_cell.to(device=temp_sub_0.device, dtype=temp_sub_0.dtype)
            if sfc.f_solar_pv is None or sfc.f_solar_pv.shape != _pv_c.shape or sfc.f_solar_pv.device != _pv_c.device:
                sfc.f_solar_pv = _pv_c.clone()
            else:
                sfc.f_solar_pv.copy_(_pv_c)
            _pv_sub = _cell_to_sub(_pv_c, nc, n_sub)
            if sfc_sub.f_solar_pv is None or sfc_sub.f_solar_pv.shape != _pv_sub.shape or sfc_sub.f_solar_pv.device != _pv_sub.device:
                sfc_sub.f_solar_pv = _pv_sub.clone()
            else:
                sfc_sub.f_solar_pv.copy_(_pv_sub)
        else:
            from aoba.lulcc_forcing import eval_lulcc_fields, init_lulcc_inventory

            if model.lulcc_inventory is None:
                model.lulcc_inventory = init_lulcc_inventory(
                    mesh,
                    scenario=str(cfg.lulcc_scenario),
                    custom_path=str(cfg.lulcc_path),
                    sigma_topo_cell=mesh.sigma_topo,
                    device=temp_sub_0.device,
                    dtype=temp_sub_0.dtype,
                )
            _dec_yr_lulcc = model.calendar.decimal_year_at(model.sim_time_sec)
            if bool(getattr(cfg, "enable_maml_urban", False)):
                from aoba.lulcc_forcing import eval_lulcc_fields_with_urban

                _fc_c, _fp_c, _fi_c, _nf_c, _fu_c = eval_lulcc_fields_with_urban(
                    model.lulcc_inventory,
                    decimal_year=_dec_yr_lulcc,
                    device=temp_sub_0.device,
                    dtype=temp_sub_0.dtype,
                )
                if model.lulcc_f_urban is None or model.lulcc_f_urban.shape != _fu_c.shape or model.lulcc_f_urban.device != _fu_c.device:
                    model.lulcc_f_urban = _fu_c.clone()
                else:
                    model.lulcc_f_urban.copy_(_fu_c)
            else:
                _fc_c, _fp_c, _fi_c, _nf_c = eval_lulcc_fields(
                    model.lulcc_inventory,
                    decimal_year=_dec_yr_lulcc,
                    device=temp_sub_0.device,
                    dtype=temp_sub_0.dtype,
                )
        if (not bool(getattr(cfg, "enable_maml_urban", False))) and can_use_cuda_graph(temp_sub_0.device) and model.maml_land.f_crop is not None and model.maml_land.f_pasture is not None:
            _has_fw_lu = getattr(model.maml_land, "f_wetland", None) is not None
            _lu_in: list[torch.Tensor] = [
                _fc_c, _fp_c, _fi_c, _nf_c, sfc_sub.surf_type,
                model.maml_land.f_crop, model.maml_land.f_pasture,
            ]
            if _has_fw_lu:
                assert model.maml_land.f_wetland is not None
                _lu_in.append(model.maml_land.f_wetland)

            def _lulcc_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                ml_cp = copy.copy(model.maml_land)
                ml_cp.f_crop = inp[5]
                ml_cp.f_pasture = inp[6]
                ml_cp.f_crop_prev = None
                ml_cp.f_pasture_prev = None
                ml_cp.f_wetland = inp[7] if _has_fw_lu else None
                fc_s, fp_s, fi_s, nf_s = distribute_lulcc_to_maml_tiles(
                    ml_cp, inp[0], inp[1], inp[2], inp[3], inp[4], nc, n_sub,
                )
                fc_h = _sub_to_cell(fc_s, nc, n_sub)
                fp_h = _sub_to_cell(fp_s, nc, n_sub)
                assert ml_cp.f_crop_prev is not None and ml_cp.f_pasture_prev is not None
                return [fc_s, fp_s, fi_s, nf_s, ml_cp.f_crop_prev, ml_cp.f_pasture_prev, fc_h, fp_h]

            _lu_out = run_cuda_graph_cached(
                ("pre_rad_lulcc", get_obj_cuda_graph_uid(model.maml_land), nc, n_sub, _has_fw_lu),
                _lu_in,
                _lulcc_cg_body,
                warmup_calls=0,
                clone_outputs=False,
                pool_tag=f"pre_rad_lulcc_{_m_cg_uid}",
            )
            (
                model.maml_land.f_crop,
                model.maml_land.f_pasture,
                model.maml_land.f_irrig,
                model.maml_land.n_fert_kgn_m2s,
                model.maml_land.f_crop_prev,
                model.maml_land.f_pasture_prev,
                sfc.f_crop,
                sfc.f_pasture,
            ) = _lu_out
            sfc_sub.f_crop = model.maml_land.f_crop
            sfc_sub.f_pasture = model.maml_land.f_pasture
        else:
            _fu_arg: torch.Tensor | None = None
            _qa_arg: torch.Tensor | None = None
            if bool(getattr(cfg, "enable_maml_urban", False)):
                if _se_lulcc and getattr(model.socioecon, "f_urban_cell", None) is not None:
                    _fu_arg = model.socioecon.f_urban_cell.to(device=temp_sub_0.device, dtype=temp_sub_0.dtype)
                    _qa_src = getattr(model.socioecon, "q_anthro_cell", None)
                    _qa_arg = _qa_src.to(device=temp_sub_0.device, dtype=temp_sub_0.dtype) if _qa_src is not None else None
                elif model.lulcc_f_urban is not None:
                    _fu_arg = model.lulcc_f_urban
            distribute_lulcc_to_maml_tiles(
                model.maml_land,
                _fc_c, _fp_c, _fi_c, _nf_c,
                sfc_sub.surf_type, nc, n_sub,
                f_urban_cell=_fu_arg,
                q_anthro_cell=_qa_arg,
            )
            sfc_sub.f_crop = model.maml_land.f_crop
            sfc_sub.f_pasture = model.maml_land.f_pasture
            sfc.f_crop = _sub_to_cell(model.maml_land.f_crop, nc, n_sub) if model.maml_land.f_crop is not None else None
            sfc.f_pasture = _sub_to_cell(model.maml_land.f_pasture, nc, n_sub) if model.maml_land.f_pasture is not None else None
            if _fu_arg is not None and model.maml_land.f_urban is not None:
                _fu_s = model.maml_land.f_urban
                if sfc_sub.f_urban is not None and sfc_sub.f_urban.shape == _fu_s.shape and sfc_sub.f_urban.device == _fu_s.device and sfc_sub.f_urban.dtype == _fu_s.dtype:
                    sfc_sub.f_urban.copy_(_fu_s)
                else:
                    sfc_sub.f_urban = _fu_s.clone()
                _fu_h = _sub_to_cell(_fu_s, nc, n_sub)
                if sfc.f_urban is not None and sfc.f_urban.shape == _fu_h.shape and sfc.f_urban.device == _fu_h.device and sfc.f_urban.dtype == _fu_h.dtype:
                    sfc.f_urban.copy_(_fu_h)
                else:
                    sfc.f_urban = _fu_h.clone()
                if model.maml_land.q_anthro_sub is not None:
                    _qa_s = model.maml_land.q_anthro_sub
                    if sfc_sub.q_anthro_wm2 is not None and sfc_sub.q_anthro_wm2.shape == _qa_s.shape and sfc_sub.q_anthro_wm2.device == _qa_s.device and sfc_sub.q_anthro_wm2.dtype == _qa_s.dtype:
                        sfc_sub.q_anthro_wm2.copy_(_qa_s)
                    else:
                        sfc_sub.q_anthro_wm2 = _qa_s.clone()
                    _qa_h = _sub_to_cell(_qa_s, nc, n_sub)
                    if sfc.q_anthro_wm2 is not None and sfc.q_anthro_wm2.shape == _qa_h.shape and sfc.q_anthro_wm2.device == _qa_h.device and sfc.q_anthro_wm2.dtype == _qa_h.dtype:
                        sfc.q_anthro_wm2.copy_(_qa_h)
                    else:
                        sfc.q_anthro_wm2 = _qa_h.clone()
    _pre_alb_sub = compute_surface_albedos(sfc_sub, mu0_sub)
    alb_vd_sub, alb_vf_sub, alb_nd_sub, alb_nf_sub, _, lai_exp_sub, _, f_ice_sub = _pre_alb_sub
    if bool(cfg.enable_dynamic_lakes) and model.lakes is None:
        from aoba.lakes import init_dynamic_lake_state

        model.lakes = init_dynamic_lake_state(
            mesh,
            init_fill_frac=float(cfg.lake_init_fill_frac),
            max_frac=float(cfg.lake_max_frac),
            max_depth_m=float(cfg.lake_max_depth_m),
            device=temp_sub_0.device,
            dtype=temp_sub_0.dtype,
        )
    if need_rad:
        def _eval_radiation_into_cache() -> None:
            q_rad_lw_w: torch.Tensor | None = None
            alb_vd, alb_vf, alb_nd, alb_nf = alb_vd_sub, alb_vf_sub, alb_nd_sub, alb_nf_sub
            _lake_f_sub_rad = None
            _lake_trad_sub = None
            if bool(cfg.enable_dynamic_lakes) and model.lakes is not None:
                from aoba.lakes import EMISS_LAKE, compute_lake_surface_albedos

                l_avd, l_avf, l_and, l_anf, l_trad = compute_lake_surface_albedos(model.lakes, mu0)
                _lake_f_sub_rad = torch.clamp(_cell_to_sub(model.lakes.f_lake, nc, n_sub), 0.0, 1.0)
                _lake_trad_sub = _cell_to_sub(l_trad, nc, n_sub)
                omf_l = 1.0 - _lake_f_sub_rad
                alb_vd = omf_l * alb_vd + _lake_f_sub_rad * _cell_to_sub(l_avd, nc, n_sub)
                alb_vf = omf_l * alb_vf + _lake_f_sub_rad * _cell_to_sub(l_avf, nc, n_sub)
                alb_nd = omf_l * alb_nd + _lake_f_sub_rad * _cell_to_sub(l_and, nc, n_sub)
                alb_nf = omf_l * alb_nf + _lake_f_sub_rad * _cell_to_sub(l_anf, nc, n_sub)
            t_rad_ocn = ((1.0 - f_ice_sub) * (sfc_sub.t_ocean_ml ** 4) + f_ice_sub * (torch.clamp(sfc_sub.t_seaice, min=150.0) ** 4)) ** 0.25
            t_rad_land_eff = sfc_sub.t_canopy
            if _lake_f_sub_rad is not None and _lake_trad_sub is not None:
                t_rad_land_eff = ((1.0 - _lake_f_sub_rad) * (torch.clamp(t_rad_land_eff, min=150.0) ** 4) + _lake_f_sub_rad * (torch.clamp(_lake_trad_sub, min=150.0) ** 4)) ** 0.25
            t_rad_in = torch.where(sfc_sub.surf_type == SURF_OCEAN, t_rad_ocn, t_rad_land_eff)
            emiss_land_eff = torch.full_like(t_rad_in, EMISSIVITY_LAND)
            if _lake_f_sub_rad is not None:
                emiss_land_eff = (1.0 - _lake_f_sub_rad) * emiss_land_eff + _lake_f_sub_rad * EMISS_LAKE
            emiss_in = torch.where(
                sfc_sub.surf_type == SURF_OCEAN,
                torch.full_like(t_rad_in, EMISSIVITY_OCEAN),
                emiss_land_eff,
            )

            # Prepare host-cell [nz, nc] aerosol, dust, and ozone fields once before expanding only needed columns
            if cfg.enable_dust and atmos.q_dust is None:
                atmos.q_dust = torch.zeros_like(atmos.q_n)
            q_dust_cell = atmos.q_dust if (cfg.enable_dust and atmos.q_dust is not None) else None
            ccn_3d_rad = (
                model.aerosols.ccn_aero_3d_m3
                if (model.aerosols is not None and getattr(model.aerosols, "ccn_aero_3d_m3", None) is not None)
                else None
            )
            ccn_2d_rad = (
                model.aerosols.ccn_aero_m3
                if (model.aerosols is not None and getattr(model.aerosols, "ccn_aero_m3", None) is not None)
                else None
            )
            aero_opt_cell = None
            pres_host_rad = None
            temp_host_rad = None
            if bool(cfg.enable_aerosol_rad_forcing) and (bool(cfg.enable_natural_aerosols) or bool(cfg.enable_anthro_aerosols)) and model.aerosols is not None:
                from aoba.aerosols import compute_aerosol_radiative_optics

                pres_host_rad, temp_host_rad, rh_host_a = diagnose_pressure_temperature_rh(
                    atmos.rho_d, atmos.theta_m, atmos.q_v, rh_max=0.95
                )
                aero_opt_cell = compute_aerosol_radiative_optics(model.aerosols, atmos.rho_d, atmos.dz_c, rh_3d=rh_host_a)
            if bool(cfg.enable_volcanic_aerosols) and model.volcanic_solar is not None:
                from aoba.volcanic_solar import compute_volcanic_rad_optics_and_sad

                if pres_host_rad is None:
                    pres_host_rad, _, temp_host_rad = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
                v_cell, _ = compute_volcanic_rad_optics_and_sad(model.volcanic_solar, pres_host_rad, atmos.dz_c)
                aero_opt_cell = v_cell if aero_opt_cell is None else tuple(a + b for a, b in zip(aero_opt_cell, v_cell))

            o3_prog_cell = None
            o3_use_provider = False
            doy_now_rad = 0.0
            if str(cfg.o3_mode).strip().lower() == "prognostic":
                if model.ozone is None:
                    from aoba.ozone_chemistry import init_prognostic_ozone_state

                    if pres_host_rad is None:
                        pres_host_rad, _, temp_host_rad = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
                    model.ozone = init_prognostic_ozone_state(pres_host_rad, atmos.rho_d, atmos.dz_c)
                o3_prog_cell = model.ozone.o3_vmr
            elif model.o3_provider is not None and model.o3_provider.mode != "rcemip":
                doy_now_rad = float(model.calendar.date_at(model.sim_time_sec).doy)
                if pres_host_rad is None:
                    pres_host_rad, _, temp_host_rad = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
                o3_prog_cell = model.o3_provider.compute_vmr(
                    pres_host_rad, lat_rad=mesh.lat_cell, doy=doy_now_rad
                )

            co2_rad_now = model.current_co2_ppmv()
            ch4_rad_now = model.current_ch4_ppmv()
            n2o_rad_now = model.current_n2o_ppmv()
            cfc12_rad_now = model.current_cfc12eq_ppbv()
            allow_rad_cg = (
                str(cfg.co2_mode).strip().lower() == "constant"
                and str(cfg.ghg_mode).strip().lower() == "constant"
                and not bool(cfg.enable_silicate_weathering)
            )
            dx_host_rad_m = getattr(mesh, "_dc_edge_mean_m", None)
            if dx_host_rad_m is None:
                dx_host_rad_m = float(mesh.dc_edge.mean().item()) if hasattr(mesh, "dc_edge") else float(cfg.crm_dx)
                setattr(mesh, "_dc_edge_mean_m", dx_host_rad_m)
            dx_crm_eff_m = (
                float(cfg.crm_dx)
                if int(cfg.crm_ny) > 1
                else math.sqrt(max(float(cfg.crm_dx), 1.0) * max(float(dx_host_rad_m), float(cfg.crm_dx)))
            )
            dx_rad_full_m = dx_crm_eff_m if n_crm_full > 1 else float(dx_host_rad_m)
            dx_rad_sub_m = (
                float(dx_host_rad_m) / math.sqrt(float(max(n_sub, 1)))
                if n_sub > 1
                else (dx_crm_eff_m if n_crm > 1 else float(dx_host_rad_m))
            )
            chi_rad_full = _scale_aware_cloud_sw_inhomog(cfg.cloud_sw_inhomog, dx_rad_full_m)
            chi_rad_sub = _scale_aware_cloud_sw_inhomog(cfg.cloud_sw_inhomog, dx_rad_sub_m)
            use_rad_distill = bool(cfg.enable_rad_self_distill)
            if use_rad_distill and model.rad_distill is None:
                from aoba.crm_self_distill import init_rad_self_distill_state

                r_stride = max(int(cfg.rad_stride), 1)
                model.rad_distill = init_rad_self_distill_state(
                    n_cells=nc,
                    nz=nz,
                    device=rho_crm_flat.device,
                    stride=resolve_effective_crm_distill_stride(cfg, nc),
                    warmup_steps=max(int(cfg.crm_distill_warmup_steps) // r_stride, 6),
                    dwell_steps=max(int(cfg.crm_distill_dwell_steps) // r_stride, 4),
                    hidden_dim=min(max(int(cfg.crm_distill_hidden_dim), 64), 256),
                    replay_size=int(cfg.crm_distill_replay_size),
                )
            rad_sel = None
            if (not has_pool) and use_rad_distill and model.rad_distill is not None:
                from aoba.crm_self_distill import (
                    evaluate_rad_shadow_on_teachers,
                    extract_rad_distill_features,
                    pack_rad_teacher_context_and_targets,
                    predict_rad_student_columns,
                    select_rad_teacher_indices,
                    train_rad_student_online,
                )

                sparse_warmup_3d = (ny > 1 and nx > 1 and m_crm > 100_000)
                rad_sel = select_rad_teacher_indices(
                    model.rad_distill, crm_state=model.crm_distill, allow_sparse_warmup=sparse_warmup_3d,
                )

            use_2m_re = (
                str(cfg.microphysics_scheme).strip().lower() in ("two_moment", "six_class_2m")
                and crm.n_c is not None
                and crm.n_i is not None
            )
            f_sub_min_rad = 1.0 / float(max(int(cfg.crm_nx) * int(cfg.crm_ny), n_sub, 1))
            _stu_fcld_raw = model.rad_cache.get("_stu_f_cld_cell")
            _stu_fcld_rad = (
                _stu_fcld_raw
                if (
                    isinstance(_stu_fcld_raw, torch.Tensor)
                    and tuple(_stu_fcld_raw.shape) == (nz, nc)
                    and _stu_fcld_raw.device == rho_crm_flat.device
                )
                else None
            )
            _crm_qke_rad = getattr(crm, "qke", None)
            _qke_flat_rad = _crm_qke_rad.reshape(nz, -1) if _crm_qke_rad is not None else None

            if has_pool:
                assert t_pool_idx is not None and s_pool_idx is not None
                dev_r = rho_crm_flat.device
                n_tr = n_pool_act
                n_sr = int(s_pool_idx.numel())
                sfc_off = torch.arange(n_sub, device=dev_r, dtype=torch.int64).unsqueeze(0)
                t_sfc = (t_pool_idx.unsqueeze(1) * n_sub + sfc_off).reshape(-1)
                s_sfc = (s_pool_idx.unsqueeze(1) * n_sub + sfc_off).reshape(-1)

                # 3p-a. Active teachers: 100% genuine full-3D `(ny_full, nx_full)` ICA / 3D-TICA radiation
                m_tp = n_tr * n_crm_full
                rho_t = pool.crm.rho_d[:, :n_tr].reshape(nz, m_tp)
                thm_t = pool.crm.theta_m[:, :n_tr].reshape(nz, m_tp)
                qv_t = pool.crm.q_v[:, :n_tr].reshape(nz, m_tp)
                qc_t = pool.crm.q_c[:, :n_tr].reshape(nz, m_tp)
                qi_t = pool.crm.q_i[:, :n_tr].reshape(nz, m_tp)
                pres_t, _, temp_t = diagnose_pressure_temperature(rho_t, thm_t, qv_t)
                dz_t = _cell_to_sub(atmos.dz_c[:, t_pool_idx], n_tr, n_crm_full)
                pres_sfc_t = pres_t[0] + C.GRAVITY * rho_t[0] * (1.0 + qv_t[0]) * dz_t[0]
                pres_w_t = torch.empty((nz + 1, m_tp), device=dev_r, dtype=pres_t.dtype)
                pres_w_t[0] = pres_sfc_t
                pres_w_t[1:-1] = torch.sqrt(torch.clamp(pres_t[:-1] * pres_t[1:], min=1.0e-6))
                pres_w_t[-1] = torch.clamp(0.5 * pres_t[-1], min=1.0e-3)
                temp_w_t = torch.empty((nz + 1, m_tp), device=dev_r, dtype=temp_t.dtype)
                temp_w_t[0] = temp_t[0]
                temp_w_t[1:-1] = 0.5 * (temp_t[:-1] + temp_t[1:])
                temp_w_t[-1] = temp_t[-1]

                use_2m_re_p = (
                    str(cfg.microphysics_scheme).strip().lower() in ("two_moment", "six_class_2m")
                    and getattr(pool.crm, "n_c", None) is not None
                    and getattr(pool.crm, "n_i", None) is not None
                )
                nc_t = pool.crm.n_c[:, :n_tr].reshape(nz, m_tp) if use_2m_re_p else None
                ni_t = pool.crm.n_i[:, :n_tr].reshape(nz, m_tp) if use_2m_re_p else None
                qs_t_rad = pool.crm.q_s[:, :n_tr].reshape(nz, m_tp) if getattr(pool.crm, "q_s", None) is not None else None
                qi_lw_t, qc_sw_t, re_l_t, re_i_t, qi_sw_t, re_l_sw_t, re_i_sw_t, tica_inv_t = _prepare_tica_sw_rad_args(
                    bool(cfg.enable_rad_3d_tica) and n_crm_full > 1,
                    rho_t, qc_t, qi_t, nc_t, ni_t, qs_t_rad, use_2m_re_p, cfg.re_liq_um, cfg.re_ice_um,
                    z_rel_c[:, t_pool_idx], mu0[t_pool_idx], hour_angle_cell[t_pool_idx], mesh.lat_cell[t_pool_idx],
                    sin_dec_rad, cos_dec_rad, n_tr, ny_full, nx_full, float(cfg.crm_dx),
                    _combine_ice_snow_for_radiation, diagnose_cloud_effective_radii,
                )

                t_rad_t = _s2f(t_rad_in[t_sfc], n_tr)
                emiss_t = _s2f(emiss_in[t_sfc], n_tr)
                alb_vd_t = _s2f(alb_vd[t_sfc], n_tr)
                alb_vf_t = _s2f(alb_vf[t_sfc], n_tr)
                alb_nd_t = _s2f(alb_nd[t_sfc], n_tr)
                alb_nf_t = _s2f(alb_nf[t_sfc], n_tr)
                mu0_t = _cell_to_sub(mu0[t_pool_idx], n_tr, n_crm_full)
                s_toa_t = _cell_to_sub(s_toa[t_pool_idx], n_tr, n_crm_full)
                qd_t = _cell_to_sub(q_dust_cell[:, t_pool_idx], n_tr, n_crm_full) if q_dust_cell is not None else None
                ao_t = tuple(_cell_to_sub(a[:, t_pool_idx], n_tr, n_crm_full) for a in aero_opt_cell) if aero_opt_cell is not None else None
                if o3_prog_cell is not None:
                    o3_t = _cell_to_sub(o3_prog_cell[:, t_pool_idx], n_tr, n_crm_full)
                elif o3_use_provider:
                    o3_t = model.o3_provider.compute_vmr(
                        pres_t, lat_rad=_cell_to_sub(mesh.lat_cell[t_pool_idx], n_tr, n_crm_full), doy=doy_now_rad
                    )
                else:
                    o3_t = None

                q_rad_lw_t = (
                    torch.empty_like(pres_t)
                    if (tica_inv_t is not None and use_rad_distill and model.rad_distill is not None)
                    else None
                )
                q_rad_t, sw1d_t, sw1f_t, sw2d_t, sw2f_t, lwd_t, olr_t, asr_t = (
                    _compute_four_band_radiation_chunked(
                        pres_c=pres_t, pres_w=pres_w_t, temp_c=temp_t, temp_w=temp_w_t,
                        dz_c=dz_t, rho_d_c=rho_t, qv_c=qv_t, qc_c=qc_t, qi_c=qi_lw_t,
                        t_sfc=t_rad_t, albedo_vis=alb_vd_t, albedo_nir=alb_nd_t,
                        mu0=mu0_t, s_toa=s_toa_t, co2_ppmv=co2_rad_now, emiss_sfc=emiss_t,
                        albedo_vis_dif=alb_vf_t, albedo_nir_dif=alb_nf_t, col_chunk=cfg.rad_col_chunk,
                        re_liq_um=re_l_t, re_ice_um=re_i_t, cloud_sw_inhomog=chi_rad_full,
                        q_dust_c=qd_t, o3_vmr_c=o3_t, o3_lw_coupling=cfg.o3_lw_coupling,
                        rad_scheme=cfg.rad_scheme, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now, aero_opt=ao_t,
                        qc_sw_c=qc_sw_t, qi_sw_c=qi_sw_t, re_liq_sw_um=re_l_sw_t, re_ice_sw_um=re_i_sw_t,
                        tica_sw_inv_fn=tica_inv_t, allow_cuda_graph=allow_rad_cg,
                        q_rad_lw_out=q_rad_lw_t,
                    )
                )
                pool.q_rad[:, :n_tr] = q_rad_t.reshape(nz, n_tr, ny_full, nx_full)
                pool.q_rad_valid = True

                q_rad_sub = torch.empty((nz, m_sub), device=dev_r, dtype=rho_crm_flat.dtype)
                sw1_dir_sub = torch.empty_like(t_rad_in)
                sw1_dif_sub = torch.empty_like(t_rad_in)
                sw2_dir_sub = torch.empty_like(t_rad_in)
                sw2_dif_sub = torch.empty_like(t_rad_in)
                lw_dn_sub = torch.empty_like(t_rad_in)
                olr_sub = torch.empty_like(t_rad_in)
                asr_sub = torch.empty_like(t_rad_in)

                # 3p-b. Student cells at tile resolution `(ny_t, nx_t)`: RadSelfDistillNet or genuine tile ICA
                if use_rad_distill and model.rad_distill is not None:
                    from aoba.crm_self_distill import (
                        RAD_READY_RMSE_ASR,
                        RAD_READY_RMSE_OLR,
                        evaluate_rad_shadow_on_teachers,
                        extract_rad_distill_features,
                        pack_rad_teacher_context_and_targets,
                        predict_rad_student_columns,
                        train_rad_student_online,
                    )

                    _r_steady = (
                        model.rad_distill.steps_seen >= max(model.rad_distill.warmup_steps + 40, 40)
                        and model.rad_distill.ema_val_rmse_olr < RAD_READY_RMSE_OLR
                        and model.rad_distill.ema_val_rmse_asr < RAD_READY_RMSE_ASR
                    )
                    _r_ready = (
                        model.rad_distill.steps_seen >= model.rad_distill.warmup_steps
                        and model.rad_distill.ema_val_rmse_olr < RAD_READY_RMSE_OLR
                        and model.rad_distill.ema_val_rmse_asr < RAD_READY_RMSE_ASR
                    )
                    n_rgrad = 4 if not _r_ready else (1 if _r_steady else 2)
                    lm_t = (
                        _s2f((sfc_sub.surf_type[t_sfc] == SURF_LAND).to(t_rad_t.dtype), n_tr)
                        if bool(cfg.enable_distill_shadow_diag)
                        else None
                    )
                    t_sub_t = (
                        t_pool_idx.unsqueeze(1).expand(n_tr, n_crm_full).reshape(-1)
                        if bool(cfg.enable_distill_shadow_diag)
                        else None
                    )
                    _train_and_shadow_rad_distill_from_teachers(
                        model.rad_distill, cfg, model.step_count,
                        pres_t=pres_t, pres_w_t=pres_w_t, temp_t=temp_t, temp_w_t=temp_w_t,
                        dz_t=dz_t, rho_t=rho_t, qv_t=qv_t, qc_t=qc_t, qi_lw_t=qi_lw_t,
                        re_l_t=re_l_t, re_i_t=re_i_t,
                        t_rad_t=t_rad_t, alb_vd_t=alb_vd_t, alb_vf_t=alb_vf_t, alb_nd_t=alb_nd_t, alb_nf_t=alb_nf_t,
                        emiss_t=emiss_t, mu0_t=mu0_t, s_toa_t=s_toa_t,
                        co2_rad_now=co2_rad_now, ch4_rad_now=ch4_rad_now, n2o_rad_now=n2o_rad_now, cfc12_rad_now=cfc12_rad_now,
                        qd_t=qd_t, o3_t=o3_t, ao_t=ao_t,
                        q_rad_t=q_rad_t, sw1d_t=sw1d_t, sw1f_t=sw1f_t, sw2d_t=sw2d_t, sw2f_t=sw2f_t,
                        lwd_t=lwd_t, olr_t=olr_t, asr_t=asr_t,
                        has_tica=(tica_inv_t is not None),
                        land_mask_t=lm_t, t_cell_sub_t=t_sub_t,
                        max_tr=(4096 if tica_inv_t is not None else 6144),
                        n_grad_steps=n_rgrad,
                        extract_fn=extract_rad_distill_features,
                        shadow_fn=evaluate_rad_shadow_on_teachers,
                        pack_fn=pack_rad_teacher_context_and_targets,
                        train_fn=train_rad_student_online,
                        cloud_sw_inhomog_use=chi_rad_full,
                        q_rad_lw_t=q_rad_lw_t,
                        is_strat_t=(
                            _get_pool_strat_mask(pool, model.crm_distill, n_tr, dev_r).unsqueeze(1).expand(n_tr, n_crm_full).reshape(-1)
                            if (pool is not None and model.crm_distill is not None)
                            else None
                        ),
                    )

                    if _r_ready:
                        # Single-batch (when >=15 GB VRAM) or chunked student inference over contiguous cell slices
                        chunk_cells = max(1, _student_rad_subcol_chunk(dev_r) // max(n_sub, 1))
                        n_chunks_r = max(1, (nc + chunk_cells - 1) // chunk_cells)
                        if n_chunks_r > 1 and (nc % chunk_cells) <= max(64, chunk_cells // 16):
                            chunk_cells = (nc + n_chunks_r - 2) // (n_chunks_r - 1)
                        for c0 in range(0, nc, chunk_cells):
                            c1 = min(c0 + chunk_cells, nc)
                            n_ch = c1 - c0
                            s0 = c0 * n_sub
                            s1 = c1 * n_sub
                            is_full_sl = (c0 == 0 and c1 == nc)
                            has_crm_stu_r = bool(cfg.enable_crm_self_distill) and (model.crm_distill is not None)
                            if is_full_sl and can_use_cuda_graph(dev_r) and (o3_prog_cell is not None or not o3_use_provider):
                                _ghg_buf = model.rad_cache.get("_rad_stu_ghg_f4_buf")
                                if (
                                    not isinstance(_ghg_buf, torch.Tensor)
                                    or _ghg_buf.device != dev_r
                                    or _ghg_buf.shape != (4,)
                                ):
                                    _ghg_buf = torch.empty((4,), device=dev_r, dtype=torch.float32)
                                    model.rad_cache["_rad_stu_ghg_f4_buf"] = _ghg_buf
                                _ghg_buf[0] = math.log(max(float(co2_rad_now), 1.0) / 284.317)
                                _ghg_buf[1] = math.log(max(float(ch4_rad_now), 0.01) / 0.80825)
                                _ghg_buf[2] = math.log(max(float(n2o_rad_now), 0.01) / 0.27302)
                                _ghg_buf[3] = math.log1p(max(float(cfc12_rad_now), 0.0) / 0.5)

                                _use_crm_qs_r = (not has_crm_stu_r) and (getattr(crm, "q_s", None) is not None)
                                _has_qd_r = q_dust_cell is not None
                                _has_tau_r = aero_opt_cell is not None
                                _has_o3_r = o3_prog_cell is not None
                                _has_ccn3_r = use_2m_re and (ccn_3d_rad is not None)
                                _has_ccn2_r = use_2m_re and (ccn_2d_rad is not None)
                                _has_ni_r = use_2m_re and (getattr(crm, "n_i", None) is not None)
                                _has_fcld_r = use_2m_re and (_stu_fcld_rad is not None)
                                _has_qke_r = use_2m_re and (_crm_qke_rad is not None)

                                _rs_in: list[torch.Tensor] = [
                                    rho_crm_flat, thm_crm_flat, qv_crm_flat, qc_crm_flat, qi_crm_flat,
                                    atmos.dz_c, t_rad_in, alb_vd, alb_vf, alb_nd, alb_nf,
                                    emiss_in, mu0_sub, s_toa_sub, sfc_sub.surf_type, _ghg_buf,
                                ]
                                _rs_in.append(crm.q_s if _use_crm_qs_r else crm.q_p)  # index 16
                                if _has_qd_r:
                                    assert q_dust_cell is not None
                                    _rs_in.append(q_dust_cell)
                                if _has_tau_r:
                                    assert aero_opt_cell is not None
                                    _rs_in.extend([aero_opt_cell[0], aero_opt_cell[1], aero_opt_cell[2], aero_opt_cell[3]])
                                if _has_o3_r:
                                    assert o3_prog_cell is not None
                                    _rs_in.append(o3_prog_cell)
                                if _has_ccn3_r:
                                    assert ccn_3d_rad is not None
                                    _rs_in.append(ccn_3d_rad)
                                if _has_ccn2_r:
                                    assert ccn_2d_rad is not None
                                    _rs_in.append(ccn_2d_rad)
                                if _has_ni_r:
                                    assert crm.n_i is not None
                                    _rs_in.append(crm.n_i)
                                if _has_fcld_r:
                                    assert _stu_fcld_rad is not None
                                    _rs_in.append(_stu_fcld_rad)
                                if _has_qke_r:
                                    assert _crm_qke_rad is not None
                                    _rs_in.append(_crm_qke_rad)

                                _infer_rad_net = model.rad_distill.ema_net if model.rad_distill.ema_net is not None else model.rad_distill.net
                                _rs_key = (
                                    "rad_student_full_prep_infer",
                                    get_obj_cuda_graph_uid(model.rad_distill),
                                    get_obj_cuda_graph_uid(_infer_rad_net),
                                    get_obj_cuda_graph_uid(crm),
                                    nz, nc, n_crm, n_sub, int(atmos.dz_c.data_ptr()),
                                    bool(has_crm_stu_r), bool(_use_crm_qs_r), bool(use_2m_re),
                                    bool(_has_qd_r), bool(_has_tau_r), bool(_has_o3_r),
                                    bool(_has_ccn3_r), bool(_has_ccn2_r), bool(_has_ni_r),
                                    bool(_has_fcld_r), bool(_has_qke_r),
                                    round(float(cfg.re_liq_um), 4), round(float(cfg.re_ice_um), 4),
                                    round(float(f_sub_min_rad), 6),
                                )
                                _prof_base_r = 14 * nz

                                def _rad_stu_full_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                                    if n_crm < n_sub:
                                        r_i = _cell_to_sub(inp[0], nc, n_sub).contiguous()
                                        th_i = _cell_to_sub(inp[1], nc, n_sub).contiguous()
                                        qv_i = _cell_to_sub(inp[2], nc, n_sub).contiguous()
                                        qc_i = _cell_to_sub(inp[3], nc, n_sub).contiguous()
                                        qi_i = _cell_to_sub(inp[4], nc, n_sub).contiguous()
                                    else:
                                        r_i = inp[0].contiguous()
                                        th_i = inp[1].contiguous()
                                        qv_i = inp[2].contiguous()
                                        qc_i = inp[3].contiguous()
                                        qi_i = inp[4].contiguous()
                                    dz_i, tr_i, avd_i, avf_i, and_i, anf_i = inp[5], inp[6], inp[7], inp[8], inp[9], inp[10]
                                    em_i, mu_i, stoa_i, stype_i, ghg_i = inp[11], inp[12], inp[13], inp[14], inp[15]
                                    qps_i = inp[16]
                                    idx_r = 17
                                    qd_i = inp[idx_r] if _has_qd_r else None
                                    if _has_qd_r: idx_r += 1
                                    tau_i = inp[idx_r] if _has_tau_r else None
                                    scat_i = inp[idx_r + 1] if _has_tau_r else None
                                    asym_i = inp[idx_r + 2] if _has_tau_r else None
                                    taulw_i = inp[idx_r + 3] if _has_tau_r else None
                                    if _has_tau_r: idx_r += 4
                                    o3_i = inp[idx_r] if _has_o3_r else None
                                    if _has_o3_r: idx_r += 1
                                    c3_i = inp[idx_r] if _has_ccn3_r else None
                                    if _has_ccn3_r: idx_r += 1
                                    c2_i = inp[idx_r] if _has_ccn2_r else None
                                    if _has_ccn2_r: idx_r += 1
                                    ni_raw_i = inp[idx_r] if _has_ni_r else None
                                    if _has_ni_r: idx_r += 1
                                    fcld_i = inp[idx_r] if _has_fcld_r else None
                                    if _has_fcld_r: idx_r += 1
                                    qke_raw_i = inp[idx_r] if _has_qke_r else None
                                    qke_i = None
                                    if qke_raw_i is not None:
                                        qke_flat_i = qke_raw_i.reshape(nz, -1)
                                        qke_i = _cell_to_sub(qke_flat_i, nc, n_sub) if n_crm < n_sub else qke_flat_i
                                    crm_rad_cp = copy.copy(crm)
                                    if _use_crm_qs_r:
                                        crm_rad_cp.q_s = qps_i
                                    else:
                                        crm_rad_cp.q_p = qps_i
                                    pres_i, _, temp_i = diagnose_pressure_temperature(r_i, th_i, qv_i)
                                    qs_i = _get_tile_snow_for_rad(
                                        crm_rad_cp, temp_i, slice(0, m_sub), nz, has_crm_stu=has_crm_stu_r, n_sub=n_sub,
                                    )
                                    re_ic_base_i = (
                                        _estimate_student_re_ice(
                                            r_i, qi_i,
                                            _get_tile_ni_for_rad(ni_raw_i, slice(0, m_sub), nz, m_sub, n_sub=n_sub),
                                            cfg.re_ice_um,
                                        )
                                        if _has_ni_r
                                        else cfg.re_ice_um
                                    )
                                    qi_lw_i, re_ic_i = _combine_ice_snow_for_radiation(qi_i, qs_i, re_ic_base_i)
                                    re_lc_i = (
                                        _estimate_student_re_liq(
                                            r_i, qc_i, c3_i, c2_i,
                                            stype_i == SURF_OCEAN, qd_i,
                                            slice(0, nc), n_sub, cfg.re_liq_um,
                                            f_cld_cell=fcld_i,
                                            qke_sub=qke_i,
                                            f_sub_min=f_sub_min_rad,
                                        )
                                        if use_2m_re
                                        else cfg.re_liq_um
                                    )
                                    x_rc, cp_rc, s_inc_rc = extract_rad_distill_features(
                                        pres_i, temp_i, dz_i, r_i, qv_i, qc_i, qi_lw_i,
                                        tr_i, avd_i, avf_i, and_i, anf_i, em_i, mu_i, stoa_i,
                                        co2_ppmv=284.317, ch4_ppmv=0.80825, n2o_ppmv=0.27302, cfc12eq_ppbv=0.0,
                                        o3_vmr_c=o3_i, q_dust_c=qd_i,
                                        tau_aero_sw_c=tau_i,
                                        tau_aero_abs_sw_c=(torch.clamp(tau_i - scat_i, min=0.0) if (tau_i is not None and scat_i is not None) else None),
                                        asym_aero_sw_c=asym_i,
                                        tau_aero_lw_c=taulw_i,
                                        re_liq_c=re_lc_i,
                                        re_ice_c=re_ic_i,
                                        cell_sub=n_sub,
                                    )
                                    x_rc[:, _prof_base_r + 9 : _prof_base_r + 12] = ghg_i[:3].unsqueeze(0)
                                    x_rc[:, _prof_base_r + 13] = ghg_i[3]
                                    rad_stu_o, rad_stu_u = predict_rad_student_columns(
                                        model.rad_distill, x_rc, cp_rc, s_inc_rc,
                                        avd_i, avf_i, and_i, anf_i, em_i, tr_i, mu0=mu_i,
                                        use_cuda_graph=False,
                                    )
                                    unc_cell = rad_stu_u.reshape(nc, n_sub).mean(dim=-1)
                                    return [
                                        rad_stu_o["q_rad"],
                                        rad_stu_o["sw1_dir"], rad_stu_o["sw1_dif"],
                                        rad_stu_o["sw2_dir"], rad_stu_o["sw2_dif"],
                                        rad_stu_o["lw_dn"], rad_stu_o["olr"], rad_stu_o["asr"],
                                        unc_cell,
                                    ]

                                _rs_out = run_cuda_graph_cached(
                                    _rs_key, _rs_in, _rad_stu_full_cg_body,
                                    warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"rad_stu_full_{_m_cg_uid}",
                                )
                                q_rad_sub = _rs_out[0]
                                sw1_dir_sub = _rs_out[1]
                                sw1_dif_sub = _rs_out[2]
                                sw2_dir_sub = _rs_out[3]
                                sw2_dif_sub = _rs_out[4]
                                lw_dn_sub = _rs_out[5]
                                olr_sub = _rs_out[6]
                                asr_sub = _rs_out[7]
                                model.rad_distill.last_uncertainty.copy_(_rs_out[8])
                            else:
                                if n_crm < n_sub:
                                    rho_c = _cell_to_sub(rho_crm_flat if is_full_sl else rho_crm_flat[:, c0:c1], n_ch, n_sub).contiguous()
                                    thm_c = _cell_to_sub(thm_crm_flat if is_full_sl else thm_crm_flat[:, c0:c1], n_ch, n_sub).contiguous()
                                    qv_c = _cell_to_sub(qv_crm_flat if is_full_sl else qv_crm_flat[:, c0:c1], n_ch, n_sub).contiguous()
                                    qc_c = _cell_to_sub(qc_crm_flat if is_full_sl else qc_crm_flat[:, c0:c1], n_ch, n_sub).contiguous()
                                    qi_c = _cell_to_sub(qi_crm_flat if is_full_sl else qi_crm_flat[:, c0:c1], n_ch, n_sub).contiguous()
                                else:
                                    rho_c = rho_crm_flat.contiguous() if is_full_sl else rho_crm_flat[:, s0:s1].contiguous()
                                    thm_c = thm_crm_flat.contiguous() if is_full_sl else thm_crm_flat[:, s0:s1].contiguous()
                                    qv_c = qv_crm_flat.contiguous() if is_full_sl else qv_crm_flat[:, s0:s1].contiguous()
                                    qc_c = qc_crm_flat.contiguous() if is_full_sl else qc_crm_flat[:, s0:s1].contiguous()
                                    qi_c = qi_crm_flat.contiguous() if is_full_sl else qi_crm_flat[:, s0:s1].contiguous()
                                pres_c, _, temp_c = diagnose_pressure_temperature(rho_c, thm_c, qv_c)
                                qs_c_sl = _get_tile_snow_for_rad(
                                    crm, temp_c, slice(s0, s1), nz, has_crm_stu=has_crm_stu_r, n_sub=n_sub,
                                )
                                re_ic_base = (
                                    _estimate_student_re_ice(
                                        rho_c, qi_c,
                                        _get_tile_ni_for_rad(getattr(crm, "n_i", None), slice(s0, s1), nz, int(temp_c.shape[-1]), n_sub=n_sub),
                                        cfg.re_ice_um,
                                    )
                                    if use_2m_re
                                    else cfg.re_ice_um
                                )
                                qi_lw_c, re_ic_eff = _combine_ice_snow_for_radiation(qi_c, qs_c_sl, re_ic_base)
                                dz_c_sl = atmos.dz_c[:, c0:c1]
                                qd_c_sl = q_dust_cell[:, c0:c1] if q_dust_cell is not None else None
                                tau_c_sl = aero_opt_cell[0][:, c0:c1] if aero_opt_cell is not None else None
                                tau_abs_c_sl = torch.clamp(aero_opt_cell[0][:, c0:c1] - aero_opt_cell[1][:, c0:c1], min=0.0) if aero_opt_cell is not None else None
                                asym_c_sl = aero_opt_cell[2][:, c0:c1] if aero_opt_cell is not None else None
                                tau_lw_c_sl = aero_opt_cell[3][:, c0:c1] if aero_opt_cell is not None else None
                                if o3_prog_cell is not None:
                                    o3_c_sl = o3_prog_cell[:, c0:c1]
                                elif o3_use_provider:
                                    o3_c_sl = model.o3_provider.compute_vmr(
                                        pres_c, lat_rad=_cell_to_sub(mesh.lat_cell[c0:c1], n_ch, n_sub), doy=doy_now_rad
                                    )
                                else:
                                    o3_c_sl = None
                                qke_c_stu = None
                                if _qke_flat_rad is not None:
                                    if n_crm < n_sub:
                                        qke_c_stu = _cell_to_sub(_qke_flat_rad if is_full_sl else _qke_flat_rad[:, c0:c1], n_ch, n_sub)
                                    else:
                                        qke_c_stu = _qke_flat_rad if is_full_sl else _qke_flat_rad[:, s0:s1]
                                re_lc_stu = (
                                    _estimate_student_re_liq(
                                        rho_c, qc_c, ccn_3d_rad, ccn_2d_rad,
                                        sfc_sub.surf_type[s0:s1] == SURF_OCEAN, qd_c_sl,
                                        slice(c0, c1), n_sub, cfg.re_liq_um,
                                        f_cld_cell=(_stu_fcld_rad[:, c0:c1] if _stu_fcld_rad is not None else None),
                                        qke_sub=qke_c_stu,
                                        f_sub_min=f_sub_min_rad,
                                    )
                                    if use_2m_re
                                    else cfg.re_liq_um
                                )
                                x_rc, cp_rc, s_inc_rc = extract_rad_distill_features(
                                    pres_c, temp_c, dz_c_sl, rho_c, qv_c, qc_c, qi_lw_c,
                                    t_rad_in[s0:s1], alb_vd[s0:s1], alb_vf[s0:s1], alb_nd[s0:s1], alb_nf[s0:s1],
                                    emiss_in[s0:s1], mu0_sub[s0:s1], s_toa_sub[s0:s1],
                                    co2_ppmv=co2_rad_now, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now,
                                    o3_vmr_c=o3_c_sl, q_dust_c=qd_c_sl,
                                    tau_aero_sw_c=tau_c_sl, tau_aero_abs_sw_c=tau_abs_c_sl,
                                    asym_aero_sw_c=asym_c_sl, tau_aero_lw_c=tau_lw_c_sl,
                                    re_liq_c=re_lc_stu, re_ice_c=re_ic_eff,
                                    cell_sub=n_sub,
                                )
                                rad_stu_out, rad_stu_unc = predict_rad_student_columns(
                                    model.rad_distill, x_rc, cp_rc, s_inc_rc,
                                    alb_vd[s0:s1], alb_vf[s0:s1], alb_nd[s0:s1], alb_nf[s0:s1],
                                    emiss_in[s0:s1], t_rad_in[s0:s1], mu0=mu0_sub[s0:s1],
                                )
                                q_rad_sub[:, s0:s1] = rad_stu_out["q_rad"]
                                sw1_dir_sub[s0:s1] = rad_stu_out["sw1_dir"]
                                sw1_dif_sub[s0:s1] = rad_stu_out["sw1_dif"]
                                sw2_dir_sub[s0:s1] = rad_stu_out["sw2_dir"]
                                sw2_dif_sub[s0:s1] = rad_stu_out["sw2_dif"]
                                lw_dn_sub[s0:s1] = rad_stu_out["lw_dn"]
                                olr_sub[s0:s1] = rad_stu_out["olr"]
                                asr_sub[s0:s1] = rad_stu_out["asr"]
                                model.rad_distill.last_uncertainty[c0:c1] = rad_stu_unc.reshape(n_ch, n_sub).mean(dim=-1)

                        model.rad_distill.last_uncertainty.index_fill_(0, t_pool_idx, 0.0)
                        model.rad_distill.teacher_frac_last = float(n_tr) / float(max(nc, 1))
                    else:
                        # Clean radiation warmup: evaluate genuine tile-level RRTMGP on student cells
                        # while `rad_distill` warms up on 32-subcolumn teachers (zero untrained-NN shock).
                        q_rad_sub[:, t_sfc] = _f2s(q_rad_t, n_tr)
                        sw1_dir_sub[t_sfc] = _f2s(sw1d_t, n_tr)
                        sw1_dif_sub[t_sfc] = _f2s(sw1f_t, n_tr)
                        sw2_dir_sub[t_sfc] = _f2s(sw2d_t, n_tr)
                        sw2_dif_sub[t_sfc] = _f2s(sw2f_t, n_tr)
                        lw_dn_sub[t_sfc] = _f2s(lwd_t, n_tr)
                        olr_sub[t_sfc] = _f2s(olr_t, n_tr)
                        asr_sub[t_sfc] = _f2s(asr_t, n_tr)

                        if n_crm < n_sub:
                            rho_sw = _cell_to_sub(rho_crm_flat[:, s_pool_idx], n_sr, n_sub)
                            thm_sw = _cell_to_sub(thm_crm_flat[:, s_pool_idx], n_sr, n_sub)
                            qv_sw = _cell_to_sub(qv_crm_flat[:, s_pool_idx], n_sr, n_sub)
                            qc_sw = _cell_to_sub(qc_crm_flat[:, s_pool_idx], n_sr, n_sub)
                            qi_sw = _cell_to_sub(qi_crm_flat[:, s_pool_idx], n_sr, n_sub)
                        else:
                            rho_sw = rho_crm_flat[:, s_sfc]
                            thm_sw = thm_crm_flat[:, s_sfc]
                            qv_sw = qv_crm_flat[:, s_sfc]
                            qc_sw = qc_crm_flat[:, s_sfc]
                            qi_sw = qi_crm_flat[:, s_sfc]
                        pres_sw, _, temp_sw = diagnose_pressure_temperature(rho_sw, thm_sw, qv_sw)
                        has_crm_stu_w = bool(cfg.enable_crm_self_distill) and (model.crm_distill is not None)
                        qs_sw = _get_tile_snow_for_rad(
                            crm, temp_sw, s_sfc, nz, has_crm_stu=has_crm_stu_w, n_sub=n_sub,
                        )
                        re_i_sw_base = (
                            _estimate_student_re_ice(
                                rho_sw, qi_sw,
                                _get_tile_ni_for_rad(getattr(crm, "n_i", None), s_sfc, nz, int(temp_sw.shape[-1]), n_sub=n_sub),
                                cfg.re_ice_um,
                            )
                            if use_2m_re
                            else cfg.re_ice_um
                        )
                        qi_lw_sw, re_i_sw_eff = _combine_ice_snow_for_radiation(qi_sw, qs_sw, re_i_sw_base)
                        dz_sw = _cell_to_sub(atmos.dz_c[:, s_pool_idx], n_sr, n_sub)
                        qd_sw = _cell_to_sub(q_dust_cell[:, s_pool_idx], n_sr, n_sub) if q_dust_cell is not None else None
                        ao_sw = tuple(_cell_to_sub(a[:, s_pool_idx], n_sr, n_sub) for a in aero_opt_cell) if aero_opt_cell is not None else None
                        if o3_prog_cell is not None:
                            o3_sw = _cell_to_sub(o3_prog_cell[:, s_pool_idx], n_sr, n_sub)
                        elif o3_use_provider:
                            o3_sw = model.o3_provider.compute_vmr(
                                pres_sw, lat_rad=_cell_to_sub(mesh.lat_cell[s_pool_idx], n_sr, n_sub), doy=doy_now_rad
                            )
                        else:
                            o3_sw = None
                        pres_sfc_sw = pres_sw[0] + C.GRAVITY * rho_sw[0] * (1.0 + qv_sw[0]) * dz_sw[0]
                        pres_w_sw = torch.empty((nz + 1, n_sr * n_sub), device=dev_r, dtype=pres_sw.dtype)
                        pres_w_sw[0] = pres_sfc_sw
                        pres_w_sw[1:-1] = torch.sqrt(torch.clamp(pres_sw[:-1] * pres_sw[1:], min=1.0e-6))
                        pres_w_sw[-1] = torch.clamp(0.5 * pres_sw[-1], min=1.0e-3)
                        temp_w_sw = torch.empty((nz + 1, n_sr * n_sub), device=dev_r, dtype=temp_sw.dtype)
                        temp_w_sw[0] = temp_sw[0]
                        temp_w_sw[1:-1] = 0.5 * (temp_sw[:-1] + temp_sw[1:])
                        temp_w_sw[-1] = temp_sw[-1]
                        qke_sw = None
                        if _qke_flat_rad is not None:
                            qke_sw = (
                                _cell_to_sub(_qke_flat_rad[:, s_pool_idx], n_sr, n_sub)
                                if n_crm < n_sub
                                else _qke_flat_rad[:, s_sfc]
                            )
                        re_l_sw_stu = (
                            _estimate_student_re_liq(
                                rho_sw, qc_sw, ccn_3d_rad, ccn_2d_rad,
                                sfc_sub.surf_type[s_sfc] == SURF_OCEAN,
                                q_dust_cell[:, s_pool_idx] if q_dust_cell is not None else None,
                                s_pool_idx, n_sub, cfg.re_liq_um,
                                f_cld_cell=(_stu_fcld_rad[:, s_pool_idx] if _stu_fcld_rad is not None else None),
                                qke_sub=qke_sw,
                                f_sub_min=f_sub_min_rad,
                            )
                            if use_2m_re
                            else cfg.re_liq_um
                        )
                        qr_sw, s1d_sw, s1f_sw, s2d_sw, s2f_sw, lwd_sw, olr_sw, asr_sw = (
                            _compute_four_band_radiation_chunked(
                                pres_c=pres_sw, pres_w=pres_w_sw, temp_c=temp_sw, temp_w=temp_w_sw,
                                dz_c=dz_sw, rho_d_c=rho_sw, qv_c=qv_sw, qc_c=qc_sw, qi_c=qi_lw_sw,
                                t_sfc=t_rad_in[s_sfc], albedo_vis=alb_vd[s_sfc], albedo_nir=alb_nd[s_sfc],
                                mu0=mu0_sub[s_sfc], s_toa=s_toa_sub[s_sfc], co2_ppmv=co2_rad_now, emiss_sfc=emiss_in[s_sfc],
                                albedo_vis_dif=alb_vf[s_sfc], albedo_nir_dif=alb_nf[s_sfc], col_chunk=cfg.rad_col_chunk,
                                re_liq_um=re_l_sw_stu, re_ice_um=re_i_sw_eff, cloud_sw_inhomog=chi_rad_sub,
                                q_dust_c=qd_sw, o3_vmr_c=o3_sw, o3_lw_coupling=cfg.o3_lw_coupling,
                                rad_scheme=cfg.rad_scheme, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now, aero_opt=ao_sw,
                                allow_cuda_graph=False,
                            )
                        )
                        q_rad_sub[:, s_sfc] = qr_sw
                        sw1_dir_sub[s_sfc] = s1d_sw
                        sw1_dif_sub[s_sfc] = s1f_sw
                        sw2_dir_sub[s_sfc] = s2d_sw
                        sw2_dif_sub[s_sfc] = s2f_sw
                        lw_dn_sub[s_sfc] = lwd_sw
                        olr_sub[s_sfc] = olr_sw
                        asr_sub[s_sfc] = asr_sw
                        model.rad_distill.last_uncertainty.zero_()
                        model.rad_distill.teacher_frac_last = 1.0

                    model.rad_distill.steps_seen += 1
                else:
                    q_rad_sub[:, t_sfc] = _f2s(q_rad_t, n_tr)
                    sw1_dir_sub[t_sfc] = _f2s(sw1d_t, n_tr)
                    sw1_dif_sub[t_sfc] = _f2s(sw1f_t, n_tr)
                    sw2_dir_sub[t_sfc] = _f2s(sw2d_t, n_tr)
                    sw2_dif_sub[t_sfc] = _f2s(sw2f_t, n_tr)
                    lw_dn_sub[t_sfc] = _f2s(lwd_t, n_tr)
                    olr_sub[t_sfc] = _f2s(olr_t, n_tr)
                    asr_sub[t_sfc] = _f2s(asr_t, n_tr)

                    if n_crm < n_sub:
                        rho_s = _cell_to_sub(rho_crm_flat[:, s_pool_idx], n_sr, n_sub)
                        thm_s = _cell_to_sub(thm_crm_flat[:, s_pool_idx], n_sr, n_sub)
                        qv_s = _cell_to_sub(qv_crm_flat[:, s_pool_idx], n_sr, n_sub)
                        qc_s = _cell_to_sub(qc_crm_flat[:, s_pool_idx], n_sr, n_sub)
                        qi_s = _cell_to_sub(qi_crm_flat[:, s_pool_idx], n_sr, n_sub)
                    else:
                        rho_s = rho_crm_flat[:, s_sfc]
                        thm_s = thm_crm_flat[:, s_sfc]
                        qv_s = qv_crm_flat[:, s_sfc]
                        qc_s = qc_crm_flat[:, s_sfc]
                        qi_s = qi_crm_flat[:, s_sfc]
                    pres_s, _, temp_s = diagnose_pressure_temperature(rho_s, thm_s, qv_s)
                    has_crm_stu_f = bool(cfg.enable_crm_self_distill) and (model.crm_distill is not None)
                    qs_s = _get_tile_snow_for_rad(
                        crm, temp_s, s_sfc, nz, has_crm_stu=has_crm_stu_f, n_sub=n_sub,
                    )
                    re_i_s_base = (
                        _estimate_student_re_ice(
                            rho_s, qi_s,
                            _get_tile_ni_for_rad(getattr(crm, "n_i", None), s_sfc, nz, int(temp_s.shape[-1]), n_sub=n_sub),
                            cfg.re_ice_um,
                        )
                        if use_2m_re
                        else cfg.re_ice_um
                    )
                    qi_lw_s, re_i_s_eff = _combine_ice_snow_for_radiation(qi_s, qs_s, re_i_s_base)
                    dz_s = _cell_to_sub(atmos.dz_c[:, s_pool_idx], n_sr, n_sub)
                    qd_s = _cell_to_sub(q_dust_cell[:, s_pool_idx], n_sr, n_sub) if q_dust_cell is not None else None
                    ao_s = tuple(_cell_to_sub(a[:, s_pool_idx], n_sr, n_sub) for a in aero_opt_cell) if aero_opt_cell is not None else None
                    if o3_prog_cell is not None:
                        o3_s = _cell_to_sub(o3_prog_cell[:, s_pool_idx], n_sr, n_sub)
                    elif o3_use_provider:
                        o3_s = model.o3_provider.compute_vmr(
                            pres_s, lat_rad=_cell_to_sub(mesh.lat_cell[s_pool_idx], n_sr, n_sub), doy=doy_now_rad
                        )
                    else:
                        o3_s = None
                    pres_sfc_s = pres_s[0] + C.GRAVITY * rho_s[0] * (1.0 + qv_s[0]) * dz_s[0]
                    pres_w_s = torch.empty((nz + 1, n_sr * n_sub), device=dev_r, dtype=pres_s.dtype)
                    pres_w_s[0] = pres_sfc_s
                    pres_w_s[1:-1] = torch.sqrt(torch.clamp(pres_s[:-1] * pres_s[1:], min=1.0e-6))
                    pres_w_s[-1] = torch.clamp(0.5 * pres_s[-1], min=1.0e-3)
                    temp_w_s = torch.empty((nz + 1, n_sr * n_sub), device=dev_r, dtype=temp_s.dtype)
                    temp_w_s[0] = temp_s[0]
                    temp_w_s[1:-1] = 0.5 * (temp_s[:-1] + temp_s[1:])
                    temp_w_s[-1] = temp_s[-1]
                    qke_s_stu = None
                    if _qke_flat_rad is not None:
                        qke_s_stu = (
                            _cell_to_sub(_qke_flat_rad[:, s_pool_idx], n_sr, n_sub)
                            if n_crm < n_sub
                            else _qke_flat_rad[:, s_sfc]
                        )
                    re_l_s_stu = (
                        _estimate_student_re_liq(
                            rho_s, qc_s, ccn_3d_rad, ccn_2d_rad,
                            sfc_sub.surf_type[s_sfc] == SURF_OCEAN,
                            q_dust_cell[:, s_pool_idx] if q_dust_cell is not None else None,
                            s_pool_idx, n_sub, cfg.re_liq_um,
                            f_cld_cell=(_stu_fcld_rad[:, s_pool_idx] if _stu_fcld_rad is not None else None),
                            qke_sub=qke_s_stu,
                            f_sub_min=f_sub_min_rad,
                        )
                        if use_2m_re
                        else cfg.re_liq_um
                    )
                    qr_s, s1d_s, s1f_s, s2d_s, s2f_s, lwd_s, olr_s, asr_s = (
                        _compute_four_band_radiation_chunked(
                            pres_c=pres_s, pres_w=pres_w_s, temp_c=temp_s, temp_w=temp_w_s,
                            dz_c=dz_s, rho_d_c=rho_s, qv_c=qv_s, qc_c=qc_s, qi_c=qi_lw_s,
                            t_sfc=t_rad_in[s_sfc], albedo_vis=alb_vd[s_sfc], albedo_nir=alb_nd[s_sfc],
                            mu0=mu0_sub[s_sfc], s_toa=s_toa_sub[s_sfc], co2_ppmv=co2_rad_now, emiss_sfc=emiss_in[s_sfc],
                            albedo_vis_dif=alb_vf[s_sfc], albedo_nir_dif=alb_nf[s_sfc], col_chunk=cfg.rad_col_chunk,
                            re_liq_um=re_l_s_stu, re_ice_um=re_i_s_eff, cloud_sw_inhomog=chi_rad_sub,
                            q_dust_c=qd_s, o3_vmr_c=o3_s, o3_lw_coupling=cfg.o3_lw_coupling,
                            rad_scheme=cfg.rad_scheme, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now, aero_opt=ao_s,
                            allow_cuda_graph=allow_rad_cg,
                        )
                    )
                    q_rad_sub[:, s_sfc] = qr_s
                    sw1_dir_sub[s_sfc] = s1d_s
                    sw1_dif_sub[s_sfc] = s1f_s
                    sw2_dir_sub[s_sfc] = s2d_s
                    sw2_dif_sub[s_sfc] = s2f_s
                    lw_dn_sub[s_sfc] = lwd_s
                    olr_sub[s_sfc] = olr_s
                    asr_sub[s_sfc] = asr_s
            elif rad_sel is not None and model.rad_distill is not None:
                t_ridx, s_ridx = rad_sel
                n_tr = int(t_ridx.numel())
                n_sr = int(s_ridx.numel())
                dev_r = rho_crm_flat.device
                crm_off = torch.arange(n_crm, device=dev_r, dtype=torch.int64).unsqueeze(0)
                sfc_off = torch.arange(n_sub, device=dev_r, dtype=torch.int64).unsqueeze(0)
                t_crm = (t_ridx.unsqueeze(1) * n_crm + crm_off).reshape(-1)
                s_crm = (s_ridx.unsqueeze(1) * n_crm + crm_off).reshape(-1)
                t_sfc = (t_ridx.unsqueeze(1) * n_sub + sfc_off).reshape(-1)
                s_sfc = (s_ridx.unsqueeze(1) * n_sub + sfc_off).reshape(-1)

                # 3a. Teacher cells: 100% genuine full-n_crm ICA radiation (resolving full RCE_large self-aggregation!)
                rho_t = rho_crm_flat[:, t_crm]
                thm_t = thm_crm_flat[:, t_crm]
                qv_t = qv_crm_flat[:, t_crm]
                qc_t = qc_crm_flat[:, t_crm]
                qi_t = qi_crm_flat[:, t_crm]
                pres_t, _, temp_t = diagnose_pressure_temperature(rho_t, thm_t, qv_t)
                dz_t = _cell_to_sub(atmos.dz_c[:, t_ridx], n_tr, n_crm)
                pres_sfc_t = pres_t[0] + C.GRAVITY * rho_t[0] * (1.0 + qv_t[0]) * dz_t[0]
                pres_w_t = torch.empty((nz + 1, n_tr * n_crm), device=dev_r, dtype=pres_t.dtype)
                pres_w_t[0] = pres_sfc_t
                pres_w_t[1:-1] = torch.sqrt(torch.clamp(pres_t[:-1] * pres_t[1:], min=1.0e-6))
                pres_w_t[-1] = torch.clamp(0.5 * pres_t[-1], min=1.0e-3)
                temp_w_t = torch.empty((nz + 1, n_tr * n_crm), device=dev_r, dtype=temp_t.dtype)
                temp_w_t[0] = temp_t[0]
                temp_w_t[1:-1] = 0.5 * (temp_t[:-1] + temp_t[1:])
                temp_w_t[-1] = temp_t[-1]

                nc_t = crm.n_c[:, t_ridx].reshape(nz, n_tr * n_crm) if use_2m_re else None
                ni_t = crm.n_i[:, t_ridx].reshape(nz, n_tr * n_crm) if use_2m_re else None
                qs_t_rad = crm.q_s[:, t_ridx].reshape(nz, n_tr * n_crm) if getattr(crm, "q_s", None) is not None else None
                qi_lw_t, qc_sw_t, re_l_t, re_i_t, qi_sw_t, re_l_sw_t, re_i_sw_t, tica_inv_t = _prepare_tica_sw_rad_args(
                    bool(cfg.enable_rad_3d_tica) and n_crm > 1,
                    rho_t, qc_t, qi_t, nc_t, ni_t, qs_t_rad, use_2m_re, cfg.re_liq_um, cfg.re_ice_um,
                    z_rel_c[:, t_ridx], mu0[t_ridx], hour_angle_cell[t_ridx], mesh.lat_cell[t_ridx],
                    sin_dec_rad, cos_dec_rad, n_tr, ny, nx, float(cfg.crm_dx),
                    _combine_ice_snow_for_radiation, diagnose_cloud_effective_radii,
                )

                t_rad_t = _s2c(t_rad_in[t_sfc], n_tr)
                emiss_t = _s2c(emiss_in[t_sfc], n_tr)
                alb_vd_t = _s2c(alb_vd[t_sfc], n_tr)
                alb_vf_t = _s2c(alb_vf[t_sfc], n_tr)
                alb_nd_t = _s2c(alb_nd[t_sfc], n_tr)
                alb_nf_t = _s2c(alb_nf[t_sfc], n_tr)
                mu0_t = _cell_to_sub(mu0[t_ridx], n_tr, n_crm)
                s_toa_t = _cell_to_sub(s_toa[t_ridx], n_tr, n_crm)
                qd_t = _cell_to_sub(q_dust_cell[:, t_ridx], n_tr, n_crm) if q_dust_cell is not None else None
                ao_t = tuple(_cell_to_sub(a[:, t_ridx], n_tr, n_crm) for a in aero_opt_cell) if aero_opt_cell is not None else None
                if o3_prog_cell is not None:
                    o3_t = _cell_to_sub(o3_prog_cell[:, t_ridx], n_tr, n_crm)
                elif o3_use_provider:
                    o3_t = model.o3_provider.compute_vmr(
                        pres_t, lat_rad=_cell_to_sub(mesh.lat_cell[t_ridx], n_tr, n_crm), doy=doy_now_rad
                    )
                else:
                    o3_t = None

                q_rad_lw_d = torch.empty_like(pres_t) if (tica_inv_t is not None) else None
                q_rad_t, sw1d_t, sw1f_t, sw2d_t, sw2f_t, lwd_t, olr_t, asr_t = (
                    _compute_four_band_radiation_chunked(
                        pres_c=pres_t, pres_w=pres_w_t, temp_c=temp_t, temp_w=temp_w_t,
                        dz_c=dz_t, rho_d_c=rho_t, qv_c=qv_t, qc_c=qc_t, qi_c=qi_lw_t,
                        t_sfc=t_rad_t, albedo_vis=alb_vd_t, albedo_nir=alb_nd_t,
                        mu0=mu0_t, s_toa=s_toa_t, co2_ppmv=co2_rad_now, emiss_sfc=emiss_t,
                        albedo_vis_dif=alb_vf_t, albedo_nir_dif=alb_nf_t, col_chunk=cfg.rad_col_chunk,
                        re_liq_um=re_l_t, re_ice_um=re_i_t, cloud_sw_inhomog=chi_rad_sub,
                        q_dust_c=qd_t, o3_vmr_c=o3_t, o3_lw_coupling=cfg.o3_lw_coupling,
                        rad_scheme=cfg.rad_scheme, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now, aero_opt=ao_t,
                        qc_sw_c=qc_sw_t, qi_sw_c=qi_sw_t, re_liq_sw_um=re_l_sw_t, re_ice_sw_um=re_i_sw_t,
                        tica_sw_inv_fn=tica_inv_t, allow_cuda_graph=allow_rad_cg,
                        q_rad_lw_out=q_rad_lw_d,
                    )
                )
                from aoba.crm_self_distill import (
                    RAD_READY_RMSE_ASR,
                    RAD_READY_RMSE_OLR,
                )

                # Train radiation student online from stratified teacher subcolumns
                _r_steady_d = (
                    model.rad_distill.steps_seen >= max(model.rad_distill.warmup_steps + 40, 40)
                    and model.rad_distill.ema_val_rmse_olr < RAD_READY_RMSE_OLR
                    and model.rad_distill.ema_val_rmse_asr < RAD_READY_RMSE_ASR
                )
                _r_ready_d = (
                    model.rad_distill.steps_seen >= model.rad_distill.warmup_steps
                    and model.rad_distill.ema_val_rmse_olr < RAD_READY_RMSE_OLR
                    and model.rad_distill.ema_val_rmse_asr < RAD_READY_RMSE_ASR
                )
                n_rgrad_d = 4 if not _r_ready_d else (1 if _r_steady_d else 2)
                lm_d = (
                    _s2c((sfc_sub.surf_type[t_sfc] == SURF_LAND).to(t_rad_t.dtype), n_tr)
                    if bool(cfg.enable_distill_shadow_diag)
                    else None
                )
                t_sub_d = (
                    t_ridx.unsqueeze(1).expand(n_tr, n_crm).reshape(-1)
                    if bool(cfg.enable_distill_shadow_diag)
                    else None
                )
                _train_and_shadow_rad_distill_from_teachers(
                    model.rad_distill, cfg, model.step_count,
                    pres_t=pres_t, pres_w_t=pres_w_t, temp_t=temp_t, temp_w_t=temp_w_t,
                    dz_t=dz_t, rho_t=rho_t, qv_t=qv_t, qc_t=qc_t, qi_lw_t=qi_lw_t,
                    re_l_t=re_l_t, re_i_t=re_i_t,
                    t_rad_t=t_rad_t, alb_vd_t=alb_vd_t, alb_vf_t=alb_vf_t, alb_nd_t=alb_nd_t, alb_nf_t=alb_nf_t,
                    emiss_t=emiss_t, mu0_t=mu0_t, s_toa_t=s_toa_t,
                    co2_rad_now=co2_rad_now, ch4_rad_now=ch4_rad_now, n2o_rad_now=n2o_rad_now, cfc12_rad_now=cfc12_rad_now,
                    qd_t=qd_t, o3_t=o3_t, ao_t=ao_t,
                    q_rad_t=q_rad_t, sw1d_t=sw1d_t, sw1f_t=sw1f_t, sw2d_t=sw2d_t, sw2f_t=sw2f_t,
                    lwd_t=lwd_t, olr_t=olr_t, asr_t=asr_t,
                    has_tica=(tica_inv_t is not None),
                    land_mask_t=lm_d, t_cell_sub_t=t_sub_d,
                    max_tr=(4096 if tica_inv_t is not None else 6144),
                    n_grad_steps=n_rgrad_d,
                    extract_fn=extract_rad_distill_features,
                    shadow_fn=evaluate_rad_shadow_on_teachers,
                    pack_fn=pack_rad_teacher_context_and_targets,
                    train_fn=train_rad_student_online,
                    cloud_sw_inhomog_use=chi_rad_sub,
                    q_rad_lw_t=q_rad_lw_d,
                )

                # 3b. Student cells: fast per-surface-tile (`n_sub`) RadSelfDistillNet inference
                if n_sub == n_crm:
                    # Chunked zero-gather/zero-scatter contiguous path for 1:1 MAML+ICA grids
                    q_rad_sub = torch.empty((nz, m_crm), device=dev_r, dtype=rho_crm_flat.dtype)
                    sw1_dir_sub = torch.empty_like(t_rad_in)
                    sw1_dif_sub = torch.empty_like(t_rad_in)
                    sw2_dir_sub = torch.empty_like(t_rad_in)
                    sw2_dif_sub = torch.empty_like(t_rad_in)
                    lw_dn_sub = torch.empty_like(t_rad_in)
                    olr_sub = torch.empty_like(t_rad_in)
                    asr_sub = torch.empty_like(t_rad_in)
                    chunk_cells = max(1, _student_rad_subcol_chunk(dev_r) // max(n_sub, 1))
                    n_chunks_r = max(1, (nc + chunk_cells - 1) // chunk_cells)
                    if n_chunks_r > 1 and (nc % chunk_cells) <= max(64, chunk_cells // 16):
                        chunk_cells = (nc + n_chunks_r - 2) // (n_chunks_r - 1)
                    for c0 in range(0, nc, chunk_cells):
                        c1 = min(c0 + chunk_cells, nc)
                        n_ch = c1 - c0
                        s0 = c0 * n_sub
                        s1 = c1 * n_sub
                        is_full_sl = (c0 == 0 and c1 == nc)
                        rho_c = rho_crm_flat.contiguous() if is_full_sl else rho_crm_flat[:, s0:s1].contiguous()
                        thm_c = thm_crm_flat.contiguous() if is_full_sl else thm_crm_flat[:, s0:s1].contiguous()
                        qv_c = qv_crm_flat.contiguous() if is_full_sl else qv_crm_flat[:, s0:s1].contiguous()
                        qc_c = qc_crm_flat.contiguous() if is_full_sl else qc_crm_flat[:, s0:s1].contiguous()
                        qi_c = qi_crm_flat.contiguous() if is_full_sl else qi_crm_flat[:, s0:s1].contiguous()
                        pres_c, _, temp_c = diagnose_pressure_temperature(rho_c, thm_c, qv_c)
                        dz_c_sl = atmos.dz_c[:, c0:c1]
                        qd_c_sl = q_dust_cell[:, c0:c1] if q_dust_cell is not None else None
                        tau_c_sl = aero_opt_cell[0][:, c0:c1] if aero_opt_cell is not None else None
                        if o3_prog_cell is not None:
                            o3_c_sl = o3_prog_cell[:, c0:c1]
                        elif o3_use_provider:
                            o3_c_sl = model.o3_provider.compute_vmr(
                                pres_c, lat_rad=_cell_to_sub(mesh.lat_cell[c0:c1], n_ch, n_sub), doy=doy_now_rad
                            )
                        else:
                            o3_c_sl = None
                        has_crm_stu = bool(cfg.enable_crm_self_distill) and model.crm_distill is not None
                        if not has_crm_stu and use_2m_re and crm.n_c is not None and crm.n_i is not None:
                            nc_c_sl = crm.n_c[:, c0:c1].reshape(nz, n_ch * n_sub)
                            ni_c_sl = crm.n_i[:, c0:c1].reshape(nz, n_ch * n_sub)
                            re_lc, re_ic = diagnose_cloud_effective_radii(
                                rho_c, qc_c, qi_c, nc_c_sl, ni_c_sl,
                                re_liq_fallback=cfg.re_liq_um, re_ice_fallback=cfg.re_ice_um,
                            )
                        elif use_2m_re:
                            re_lc = _estimate_student_re_liq(
                                rho_c, qc_c, ccn_3d_rad, ccn_2d_rad,
                                sfc_sub.surf_type[s0:s1] == SURF_OCEAN, qd_c_sl,
                                slice(c0, c1), n_sub, cfg.re_liq_um,
                                f_cld_cell=(_stu_fcld_rad[:, c0:c1] if _stu_fcld_rad is not None else None),
                                qke_sub=(_qke_flat_rad[:, s0:s1] if _qke_flat_rad is not None else None),
                                f_sub_min=f_sub_min_rad,
                            )
                            re_ic = _estimate_student_re_ice(
                                rho_c, qi_c,
                                _get_tile_ni_for_rad(getattr(crm, "n_i", None), slice(s0, s1), nz, int(temp_c.shape[-1]), n_sub=n_sub),
                                cfg.re_ice_um,
                            )
                        else:
                            re_lc, re_ic = cfg.re_liq_um, cfg.re_ice_um
                        qs_c_sl = _get_tile_snow_for_rad(
                            crm, temp_c, slice(s0, s1), nz, has_crm_stu=has_crm_stu, n_sub=n_sub,
                        )
                        qi_lw_c, re_ic = _combine_ice_snow_for_radiation(qi_c, qs_c_sl, re_ic)
                        tau_abs_c_sl = torch.clamp(aero_opt_cell[0][:, c0:c1] - aero_opt_cell[1][:, c0:c1], min=0.0) if aero_opt_cell is not None else None
                        asym_c_sl = aero_opt_cell[2][:, c0:c1] if aero_opt_cell is not None else None
                        tau_lw_c_sl = aero_opt_cell[3][:, c0:c1] if aero_opt_cell is not None else None
                        x_rc, cp_rc, s_inc_rc = extract_rad_distill_features(
                            pres_c, temp_c, dz_c_sl, rho_c, qv_c, qc_c, qi_lw_c,
                            t_rad_in[s0:s1], alb_vd[s0:s1], alb_vf[s0:s1], alb_nd[s0:s1], alb_nf[s0:s1],
                            emiss_in[s0:s1], mu0_sub[s0:s1], s_toa_sub[s0:s1],
                            co2_ppmv=co2_rad_now, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now,
                            o3_vmr_c=o3_c_sl, q_dust_c=qd_c_sl,
                            tau_aero_sw_c=tau_c_sl, tau_aero_abs_sw_c=tau_abs_c_sl,
                            asym_aero_sw_c=asym_c_sl, tau_aero_lw_c=tau_lw_c_sl,
                            re_liq_c=re_lc, re_ice_c=re_ic,
                            cell_sub=n_sub,
                        )
                        rad_stu_out, rad_stu_unc = predict_rad_student_columns(
                            model.rad_distill, x_rc, cp_rc, s_inc_rc,
                            alb_vd[s0:s1], alb_vf[s0:s1], alb_nd[s0:s1], alb_nf[s0:s1],
                            emiss_in[s0:s1], t_rad_in[s0:s1], mu0=mu0_sub[s0:s1],
                        )
                        q_rad_sub[:, s0:s1] = rad_stu_out["q_rad"]
                        sw1_dir_sub[s0:s1] = rad_stu_out["sw1_dir"]
                        sw1_dif_sub[s0:s1] = rad_stu_out["sw1_dif"]
                        sw2_dir_sub[s0:s1] = rad_stu_out["sw2_dir"]
                        sw2_dif_sub[s0:s1] = rad_stu_out["sw2_dif"]
                        lw_dn_sub[s0:s1] = rad_stu_out["lw_dn"]
                        olr_sub[s0:s1] = rad_stu_out["olr"]
                        asr_sub[s0:s1] = rad_stu_out["asr"]
                        model.rad_distill.last_uncertainty[c0:c1] = rad_stu_unc.reshape(n_ch, n_sub).mean(dim=-1)

                    q_rad_sub.index_copy_(1, t_crm, q_rad_t)
                    sw1_dir_sub.index_copy_(0, t_crm, sw1d_t)
                    sw1_dif_sub.index_copy_(0, t_crm, sw1f_t)
                    sw2_dir_sub.index_copy_(0, t_crm, sw2d_t)
                    sw2_dif_sub.index_copy_(0, t_crm, sw2f_t)
                    lw_dn_sub.index_copy_(0, t_crm, lwd_t)
                    olr_sub.index_copy_(0, t_crm, olr_t)
                    asr_sub.index_copy_(0, t_crm, asr_t)

                    model.rad_distill.last_uncertainty.index_fill_(0, t_ridx, 0.0)
                    model.rad_distill.teacher_frac_last = float(n_tr) / float(max(nc, 1))
                    model.rad_distill.steps_seen += 1
                elif n_crm > n_sub:
                    # Run radiation student per native CRM subcolumn (no pre-averaging across tiles)
                    # to eliminate plane-parallel Jensen albedo bias when training on single CRM columns.
                    q_rad_sub = torch.empty((nz, m_crm), device=dev_r, dtype=rho_crm_flat.dtype)
                    sw1_dir_sub = torch.empty_like(t_rad_in)
                    sw1_dif_sub = torch.empty_like(t_rad_in)
                    sw2_dir_sub = torch.empty_like(t_rad_in)
                    sw2_dif_sub = torch.empty_like(t_rad_in)
                    lw_dn_sub = torch.empty_like(t_rad_in)
                    olr_sub = torch.empty_like(t_rad_in)
                    asr_sub = torch.empty_like(t_rad_in)

                    q_rad_sub[:, t_crm] = q_rad_t
                    sw1_dir_sub[t_sfc] = _c2s(sw1d_t, n_tr)
                    sw1_dif_sub[t_sfc] = _c2s(sw1f_t, n_tr)
                    sw2_dir_sub[t_sfc] = _c2s(sw2d_t, n_tr)
                    sw2_dif_sub[t_sfc] = _c2s(sw2f_t, n_tr)
                    lw_dn_sub[t_sfc] = _c2s(lwd_t, n_tr)
                    olr_sub[t_sfc] = _c2s(olr_t, n_tr)
                    asr_sub[t_sfc] = _c2s(asr_t, n_tr)

                    model.rad_distill.last_uncertainty.zero_()
                    has_crm_stu_s = bool(cfg.enable_crm_self_distill) and (model.crm_distill is not None)
                    chunk_cells_s = max(1, _student_rad_subcol_chunk(dev_r) // max(n_crm, 1))
                    for i0 in range(0, n_sr, chunk_cells_s):
                        i1 = min(i0 + chunk_cells_s, n_sr)
                        sr_sl = s_ridx[i0:i1]
                        n_ch = int(sr_sl.numel())
                        sr_crm = (sr_sl.unsqueeze(1) * n_crm + crm_off).reshape(-1)
                        sr_sfc = (sr_sl.unsqueeze(1) * n_sub + sfc_off).reshape(-1)

                        rho_c = rho_crm_flat[:, sr_crm].contiguous()
                        thm_c = thm_crm_flat[:, sr_crm].contiguous()
                        qv_c = qv_crm_flat[:, sr_crm].contiguous()
                        qc_c = qc_crm_flat[:, sr_crm].contiguous()
                        qi_c = qi_crm_flat[:, sr_crm].contiguous()
                        pres_c, _, temp_c = diagnose_pressure_temperature(rho_c, thm_c, qv_c)

                        dz_c_sl = atmos.dz_c[:, sr_sl]
                        qd_c_sl = q_dust_cell[:, sr_sl] if q_dust_cell is not None else None
                        tau_c_sl = aero_opt_cell[0][:, sr_sl] if aero_opt_cell is not None else None
                        tau_abs_c_sl = torch.clamp(aero_opt_cell[0][:, sr_sl] - aero_opt_cell[1][:, sr_sl], min=0.0) if aero_opt_cell is not None else None
                        asym_c_sl = aero_opt_cell[2][:, sr_sl] if aero_opt_cell is not None else None
                        tau_lw_c_sl = aero_opt_cell[3][:, sr_sl] if aero_opt_cell is not None else None
                        if o3_prog_cell is not None:
                            o3_c_sl = o3_prog_cell[:, sr_sl]
                        elif o3_use_provider:
                            o3_c_sl = model.o3_provider.compute_vmr(
                                pres_c, lat_rad=_cell_to_sub(mesh.lat_cell[sr_sl], n_ch, n_crm), doy=doy_now_rad
                            )
                        else:
                            o3_c_sl = None

                        t_rad_c = _s2c(t_rad_in[sr_sfc], n_ch)
                        emiss_c = _s2c(emiss_in[sr_sfc], n_ch)
                        alb_vd_c = _s2c(alb_vd[sr_sfc], n_ch)
                        alb_vf_c = _s2c(alb_vf[sr_sfc], n_ch)
                        alb_nd_c = _s2c(alb_nd[sr_sfc], n_ch)
                        alb_nf_c = _s2c(alb_nf[sr_sfc], n_ch)
                        mu0_c = _cell_to_sub(mu0[sr_sl], n_ch, n_crm)
                        s_toa_c = _cell_to_sub(s_toa[sr_sl], n_ch, n_crm)

                        if (not has_crm_stu_s) and use_2m_re and crm.n_c is not None and crm.n_i is not None:
                            nc_c_sl = crm.n_c[:, sr_sl].reshape(nz, n_ch * n_crm)
                            ni_c_sl = crm.n_i[:, sr_sl].reshape(nz, n_ch * n_crm)
                            re_lc, re_ic_base = diagnose_cloud_effective_radii(
                                rho_c, qc_c, qi_c, nc_c_sl, ni_c_sl,
                                re_liq_fallback=cfg.re_liq_um, re_ice_fallback=cfg.re_ice_um,
                            )
                        elif use_2m_re:
                            re_lc = _estimate_student_re_liq(
                                rho_c, qc_c, ccn_3d_rad, ccn_2d_rad,
                                _s2c((sfc_sub.surf_type[sr_sfc] == SURF_OCEAN).to(rho_c.dtype), n_ch) > 0.5,
                                qd_c_sl, sr_sl, n_crm, cfg.re_liq_um,
                                f_cld_cell=(_stu_fcld_rad[:, sr_sl] if _stu_fcld_rad is not None else None),
                                qke_sub=(_qke_flat_rad[:, sr_crm] if _qke_flat_rad is not None else None),
                                f_sub_min=f_sub_min_rad,
                            )
                            re_ic_base = _estimate_student_re_ice(
                                rho_c, qi_c,
                                (crm.n_i[:, sr_sl].reshape(nz, n_ch * n_crm) if getattr(crm, "n_i", None) is not None else None),
                                cfg.re_ice_um,
                            )
                        else:
                            re_lc, re_ic_base = cfg.re_liq_um, cfg.re_ice_um
                        qs_c_sl = (
                            crm.q_s[:, sr_sl].reshape(nz, n_ch * n_crm)
                            if getattr(crm, "q_s", None) is not None
                            else None
                        )
                        qi_lw_c, re_ic_c = _combine_ice_snow_for_radiation(qi_c, qs_c_sl, re_ic_base)

                        x_rs, cp_rs, s_inc_rs = extract_rad_distill_features(
                            pres_c, temp_c, dz_c_sl, rho_c, qv_c, qc_c, qi_lw_c,
                            t_rad_c, alb_vd_c, alb_vf_c, alb_nd_c, alb_nf_c,
                            emiss_c, mu0_c, s_toa_c,
                            co2_ppmv=co2_rad_now, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now,
                            o3_vmr_c=o3_c_sl, q_dust_c=qd_c_sl,
                            tau_aero_sw_c=tau_c_sl, tau_aero_abs_sw_c=tau_abs_c_sl,
                            asym_aero_sw_c=asym_c_sl, tau_aero_lw_c=tau_lw_c_sl,
                            re_liq_c=re_lc, re_ice_c=re_ic_c,
                            cell_sub=n_crm,
                        )
                        rad_stu_out, rad_stu_unc = predict_rad_student_columns(
                            model.rad_distill, x_rs, cp_rs, s_inc_rs,
                            alb_vd_c, alb_vf_c, alb_nd_c, alb_nf_c, emiss_c, t_rad_c,
                            mu0=mu0_c,
                        )
                        q_rad_sub[:, sr_crm] = rad_stu_out["q_rad"]
                        sw1_dir_sub[sr_sfc] = _c2s(rad_stu_out["sw1_dir"], n_ch)
                        sw1_dif_sub[sr_sfc] = _c2s(rad_stu_out["sw1_dif"], n_ch)
                        sw2_dir_sub[sr_sfc] = _c2s(rad_stu_out["sw2_dir"], n_ch)
                        sw2_dif_sub[sr_sfc] = _c2s(rad_stu_out["sw2_dif"], n_ch)
                        lw_dn_sub[sr_sfc] = _c2s(rad_stu_out["lw_dn"], n_ch)
                        olr_sub[sr_sfc] = _c2s(rad_stu_out["olr"], n_ch)
                        asr_sub[sr_sfc] = _c2s(rad_stu_out["asr"], n_ch)
                        model.rad_distill.last_uncertainty[sr_sl] = rad_stu_unc.reshape(n_ch, n_crm).mean(dim=-1)

                    model.rad_distill.teacher_frac_last = float(n_tr) / float(max(nc, 1))
                    model.rad_distill.steps_seen += 1
                else:
                    rho_s = _c2s(rho_crm_flat[:, s_crm], n_sr)
                    thm_s = _c2s(thm_crm_flat[:, s_crm], n_sr)
                    qv_s = _c2s(qv_crm_flat[:, s_crm], n_sr)
                    qc_s = _c2s(qc_crm_flat[:, s_crm], n_sr)
                    qi_s = _c2s(qi_crm_flat[:, s_crm], n_sr)
                    pres_s, _, temp_s = diagnose_pressure_temperature(rho_s, thm_s, qv_s)
                    dz_s = _cell_to_sub(atmos.dz_c[:, s_ridx], n_sr, n_sub)
                    qd_s = _cell_to_sub(q_dust_cell[:, s_ridx], n_sr, n_sub) if q_dust_cell is not None else None
                    tau_aero_s = _cell_to_sub(aero_opt_cell[0][:, s_ridx], n_sr, n_sub) if aero_opt_cell is not None else None
                    tau_abs_s = _cell_to_sub(torch.clamp(aero_opt_cell[0][:, s_ridx] - aero_opt_cell[1][:, s_ridx], min=0.0), n_sr, n_sub) if aero_opt_cell is not None else None
                    asym_s = _cell_to_sub(aero_opt_cell[2][:, s_ridx], n_sr, n_sub) if aero_opt_cell is not None else None
                    tau_lw_s = _cell_to_sub(aero_opt_cell[3][:, s_ridx], n_sr, n_sub) if aero_opt_cell is not None else None
                    if o3_prog_cell is not None:
                        o3_s = _cell_to_sub(o3_prog_cell[:, s_ridx], n_sr, n_sub)
                    elif o3_use_provider:
                        o3_s = model.o3_provider.compute_vmr(
                            pres_s, lat_rad=_cell_to_sub(mesh.lat_cell[s_ridx], n_sr, n_sub), doy=doy_now_rad
                        )
                    else:
                        o3_s = None
                    re_ls_stu = (
                        _estimate_student_re_liq(
                            rho_s, qc_s, ccn_3d_rad, ccn_2d_rad,
                            sfc_sub.surf_type[s_sfc] == SURF_OCEAN,
                            q_dust_cell[:, s_ridx] if q_dust_cell is not None else None,
                            s_ridx, n_sub, cfg.re_liq_um,
                            f_cld_cell=(_stu_fcld_rad[:, s_ridx] if _stu_fcld_rad is not None else None),
                            qke_sub=(_c2s(_qke_flat_rad[:, s_crm], n_sr) if _qke_flat_rad is not None else None),
                            f_sub_min=f_sub_min_rad,
                        )
                        if use_2m_re
                        else cfg.re_liq_um
                    )
                    has_crm_stu_s = bool(cfg.enable_crm_self_distill) and (model.crm_distill is not None)
                    qs_s = _get_tile_snow_for_rad(
                        crm, temp_s, s_sfc, nz, has_crm_stu=has_crm_stu_s, n_sub=n_sub,
                    )
                    re_is_base = (
                        _estimate_student_re_ice(
                            rho_s, qi_s,
                            _get_tile_ni_for_rad(getattr(crm, "n_i", None), s_sfc, nz, int(temp_s.shape[-1]), n_sub=n_sub),
                            cfg.re_ice_um,
                        )
                        if use_2m_re
                        else cfg.re_ice_um
                    )
                    qi_lw_s, re_is_stu = _combine_ice_snow_for_radiation(qi_s, qs_s, re_is_base)
                    x_rs, cp_rs, s_inc_rs = extract_rad_distill_features(
                        pres_s, temp_s, dz_s, rho_s, qv_s, qc_s, qi_lw_s,
                        t_rad_in[s_sfc], alb_vd[s_sfc], alb_vf[s_sfc], alb_nd[s_sfc], alb_nf[s_sfc],
                        emiss_in[s_sfc], mu0_sub[s_sfc], s_toa_sub[s_sfc],
                        co2_ppmv=co2_rad_now, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now,
                        o3_vmr_c=o3_s, q_dust_c=qd_s,
                        tau_aero_sw_c=tau_aero_s, tau_aero_abs_sw_c=tau_abs_s,
                        asym_aero_sw_c=asym_s, tau_aero_lw_c=tau_lw_s,
                        re_liq_c=re_ls_stu, re_ice_c=re_is_stu,
                    )
                    rad_stu_out, rad_stu_unc = predict_rad_student_columns(
                        model.rad_distill, x_rs, cp_rs, s_inc_rs,
                        alb_vd[s_sfc], alb_vf[s_sfc], alb_nd[s_sfc], alb_nf[s_sfc], emiss_in[s_sfc], t_rad_in[s_sfc],
                        mu0=mu0_sub[s_sfc],
                    )

                    q_rad_sub = torch.empty((nz, m_crm), device=dev_r, dtype=rho_crm_flat.dtype)
                    sw1_dir_sub = torch.empty_like(t_rad_in)
                    sw1_dif_sub = torch.empty_like(t_rad_in)
                    sw2_dir_sub = torch.empty_like(t_rad_in)
                    sw2_dif_sub = torch.empty_like(t_rad_in)
                    lw_dn_sub = torch.empty_like(t_rad_in)
                    olr_sub = torch.empty_like(t_rad_in)
                    asr_sub = torch.empty_like(t_rad_in)

                    q_rad_sub[:, t_crm] = q_rad_t
                    sw1_dir_sub[t_sfc] = _c2s(sw1d_t, n_tr)
                    sw1_dif_sub[t_sfc] = _c2s(sw1f_t, n_tr)
                    sw2_dir_sub[t_sfc] = _c2s(sw2d_t, n_tr)
                    sw2_dif_sub[t_sfc] = _c2s(sw2f_t, n_tr)
                    lw_dn_sub[t_sfc] = _c2s(lwd_t, n_tr)
                    olr_sub[t_sfc] = _c2s(olr_t, n_tr)
                    asr_sub[t_sfc] = _c2s(asr_t, n_tr)

                    q_rad_sub[:, s_crm] = _s2c(rad_stu_out["q_rad"], n_sr)
                    sw1_dir_sub[s_sfc] = rad_stu_out["sw1_dir"]
                    sw1_dif_sub[s_sfc] = rad_stu_out["sw1_dif"]
                    sw2_dir_sub[s_sfc] = rad_stu_out["sw2_dir"]
                    sw2_dif_sub[s_sfc] = rad_stu_out["sw2_dif"]
                    lw_dn_sub[s_sfc] = rad_stu_out["lw_dn"]
                    olr_sub[s_sfc] = rad_stu_out["olr"]
                    asr_sub[s_sfc] = rad_stu_out["asr"]

                    model.rad_distill.last_uncertainty.zero_()
                    model.rad_distill.last_uncertainty[s_ridx] = rad_stu_unc.reshape(n_sr, n_sub).mean(dim=-1)
                    model.rad_distill.teacher_frac_last = float(n_tr) / float(max(nc, 1))
                    model.rad_distill.steps_seen += 1
            else:
                # Full-physics / warmup ICA radiation across `[nz, m_crm]`
                pres_crm, _, temp_crm = diagnose_pressure_temperature(rho_crm_flat, thm_crm_flat, qv_crm_flat)
                dz_rad_crm = _cell_to_sub(atmos.dz_c, nc, n_crm)
                pres_sfc_crm = pres_crm[0] + C.GRAVITY * rho_crm_flat[0] * (1.0 + qv_crm_flat[0]) * dz_rad_crm[0]
                pres_w_crm = torch.empty((nz + 1, m_crm), device=pres_crm.device, dtype=pres_crm.dtype)
                pres_w_crm[0] = pres_sfc_crm
                pres_w_crm[1:-1] = torch.sqrt(torch.clamp(pres_crm[:-1] * pres_crm[1:], min=1.0e-6))
                pres_w_crm[-1] = torch.clamp(0.5 * pres_crm[-1], min=1.0e-3)
                temp_w_crm = torch.empty((nz + 1, m_crm), device=temp_crm.device, dtype=temp_crm.dtype)
                temp_w_crm[0] = temp_crm[0]
                temp_w_crm[1:-1] = 0.5 * (temp_crm[:-1] + temp_crm[1:])
                temp_w_crm[-1] = temp_crm[-1]

                nc_crm_f = crm.n_c.reshape(nz, m_crm) if use_2m_re else None
                ni_crm_f = crm.n_i.reshape(nz, m_crm) if use_2m_re else None
                qs_rad = crm.q_s.reshape(nz, m_crm) if getattr(crm, "q_s", None) is not None else None
                qi_rad, qc_sw_crm, re_liq_rad, re_ice_rad, qi_sw_crm, re_liq_sw_rad, re_ice_sw_rad, tica_inv_crm = _prepare_tica_sw_rad_args(
                    bool(cfg.enable_rad_3d_tica) and n_crm > 1,
                    rho_crm_flat, qc_crm_flat, qi_crm_flat, nc_crm_f, ni_crm_f, qs_rad, use_2m_re, cfg.re_liq_um, cfg.re_ice_um,
                    z_rel_c, mu0, hour_angle_cell, mesh.lat_cell,
                    sin_dec_rad, cos_dec_rad, nc, ny, nx, float(cfg.crm_dx),
                    _combine_ice_snow_for_radiation, diagnose_cloud_effective_radii,
                )

                t_rad_crm = _s2c(t_rad_in)
                emiss_crm = _s2c(emiss_in)
                alb_vd_crm = _s2c(alb_vd)
                alb_vf_crm = _s2c(alb_vf)
                alb_nd_crm = _s2c(alb_nd)
                alb_nf_crm = _s2c(alb_nf)
                mu0_crm = _cell_to_sub(mu0, nc, n_crm)
                s_toa_crm = _cell_to_sub(s_toa, nc, n_crm)
                q_dust_rad = _cell_to_sub(q_dust_cell, nc, n_crm) if q_dust_cell is not None else None
                aero_opt_rad = tuple(_cell_to_sub(a, nc, n_crm) for a in aero_opt_cell) if aero_opt_cell is not None else None
                if o3_prog_cell is not None:
                    o3_vmr_rad = _cell_to_sub(o3_prog_cell, nc, n_crm)
                elif o3_use_provider:
                    o3_vmr_rad = model.o3_provider.compute_vmr(
                        pres_crm, lat_rad=_cell_to_sub(mesh.lat_cell, nc, n_crm), doy=doy_now_rad
                    )
                else:
                    o3_vmr_rad = None

                q_rad_lw_w = (
                    torch.empty_like(pres_crm)
                    if ((tica_inv_crm is not None and use_rad_distill and model.rad_distill is not None) or float(cfg.z_top) >= 68000.0)
                    else None
                )
                q_rad_sub, sw1d_c, sw1f_c, sw2d_c, sw2f_c, lwd_c, olr_c, asr_c = (
                    _compute_four_band_radiation_chunked(
                        pres_c=pres_crm, pres_w=pres_w_crm, temp_c=temp_crm, temp_w=temp_w_crm,
                        dz_c=dz_rad_crm, rho_d_c=rho_crm_flat, qv_c=qv_crm_flat, qc_c=qc_crm_flat, qi_c=qi_rad,
                        t_sfc=t_rad_crm, albedo_vis=alb_vd_crm, albedo_nir=alb_nd_crm,
                        mu0=mu0_crm, s_toa=s_toa_crm, co2_ppmv=co2_rad_now, emiss_sfc=emiss_crm,
                        albedo_vis_dif=alb_vf_crm, albedo_nir_dif=alb_nf_crm, col_chunk=cfg.rad_col_chunk,
                        re_liq_um=re_liq_rad, re_ice_um=re_ice_rad, cloud_sw_inhomog=chi_rad_sub,
                        q_dust_c=q_dust_rad, o3_vmr_c=o3_vmr_rad, o3_lw_coupling=cfg.o3_lw_coupling,
                        rad_scheme=cfg.rad_scheme, ch4_ppmv=ch4_rad_now, n2o_ppmv=n2o_rad_now, cfc12eq_ppbv=cfc12_rad_now, aero_opt=aero_opt_rad,
                        qc_sw_c=qc_sw_crm, qi_sw_c=qi_sw_crm, re_liq_sw_um=re_liq_sw_rad, re_ice_sw_um=re_ice_sw_rad,
                        tica_sw_inv_fn=tica_inv_crm, allow_cuda_graph=allow_rad_cg,
                        q_rad_lw_out=q_rad_lw_w,
                    )
                )
                if use_rad_distill and model.rad_distill is not None:
                    lm_w = (
                        _s2c((sfc_sub.surf_type == SURF_LAND).to(t_rad_crm.dtype))
                        if bool(cfg.enable_distill_shadow_diag)
                        else None
                    )
                    cidx_w = (
                        torch.div(
                            torch.arange(m_crm, device=pres_crm.device), max(n_crm, 1), rounding_mode="floor"
                        )
                        if bool(cfg.enable_distill_shadow_diag)
                        else None
                    )
                    _train_and_shadow_rad_distill_from_teachers(
                        model.rad_distill, cfg, model.step_count,
                        pres_t=pres_crm, pres_w_t=pres_w_crm, temp_t=temp_crm, temp_w_t=temp_w_crm,
                        dz_t=dz_rad_crm, rho_t=rho_crm_flat, qv_t=qv_crm_flat, qc_t=qc_crm_flat, qi_lw_t=qi_rad,
                        re_l_t=re_liq_rad, re_i_t=re_ice_rad,
                        t_rad_t=t_rad_crm, alb_vd_t=alb_vd_crm, alb_vf_t=alb_vf_crm, alb_nd_t=alb_nd_crm, alb_nf_t=alb_nf_crm,
                        emiss_t=emiss_crm, mu0_t=mu0_crm, s_toa_t=s_toa_crm,
                        co2_rad_now=co2_rad_now, ch4_rad_now=ch4_rad_now, n2o_rad_now=n2o_rad_now, cfc12_rad_now=cfc12_rad_now,
                        qd_t=q_dust_rad, o3_t=o3_vmr_rad, ao_t=aero_opt_rad,
                        q_rad_t=q_rad_sub, sw1d_t=sw1d_c, sw1f_t=sw1f_c, sw2d_t=sw2d_c, sw2f_t=sw2f_c,
                        lwd_t=lwd_c, olr_t=olr_c, asr_t=asr_c,
                        has_tica=(tica_inv_crm is not None),
                        land_mask_t=lm_w, t_cell_sub_t=cidx_w,
                        max_tr=4096,
                        n_grad_steps=3,
                        extract_fn=extract_rad_distill_features,
                        shadow_fn=evaluate_rad_shadow_on_teachers,
                        pack_fn=pack_rad_teacher_context_and_targets,
                        train_fn=train_rad_student_online,
                        cloud_sw_inhomog_use=chi_rad_sub,
                        q_rad_lw_t=q_rad_lw_w,
                    )
                    model.rad_distill.teacher_frac_last = 1.0
                    model.rad_distill.steps_seen += 1

                sw1_dir_sub = _c2s(sw1d_c)
                sw1_dif_sub = _c2s(sw1f_c)
                sw2_dir_sub = _c2s(sw2d_c)
                sw2_dif_sub = _c2s(sw2f_c)
                lw_dn_sub = _c2s(lwd_c)
                olr_sub = _c2s(olr_c)
                asr_sub = _c2s(asr_c)
            if float(cfg.z_top) >= 68000.0:
                from aoba.mesosphere import compute_mesospheric_nlte_radiation
                from aoba.radiation import background_ozone_vmr

                # Apply Fomichev (1998) non-LTE CO2 15 um cooling + Strobel (1978) O2/O3 UV heating above ~55 km
                # on host columns (clouds vanish above 25 km -> exact on nc columns with zero subgrid cost!)
                n_rad_sub = max(int(q_rad_sub.shape[-1]) // max(nc, 1), 1)
                q_rad_cell_lte = _sub_to_cell(q_rad_sub, nc, n_rad_sub)
                p_rad_h, t_rad_h = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)[::2]
                if o3_prog_cell is not None:
                    o3_meso = o3_prog_cell
                elif o3_use_provider:
                    o3_meso = model.o3_provider.compute_vmr(p_rad_h, lat_rad=mesh.lat_cell, doy=doy_now_rad)
                else:
                    o3_meso = background_ozone_vmr(p_rad_h)
                k_nlte_s = model.rad_cache.get("_k_nlte_start")
                if k_nlte_s is None:
                    zc_nl = vgrid.zeta_c.detach().cpu()
                    idx_nl = torch.nonzero(zc_nl >= 25000.0, as_tuple=False)
                    k_nlte_s = max(int(idx_nl[0].item()) - 1, 0) if int(idx_nl.numel()) > 0 else 0
                    model.rad_cache["_k_nlte_start"] = k_nlte_s
                q_rad_sw_lte_cell = (
                    (q_rad_cell_lte - _sub_to_cell(q_rad_lw_w, nc, n_rad_sub))
                    if (q_rad_lw_w is not None)
                    else None
                )
                q_rad_cell_nlte, df_sw_nlte, df_lw_nlte = compute_mesospheric_nlte_radiation(
                    q_rad_lte=q_rad_cell_lte,
                    pres_c=p_rad_h,
                    temp_c=t_rad_h,
                    rho_d=atmos.rho_d,
                    dz_c=atmos.dz_c,
                    o3_vmr=o3_meso,
                    mu0=mu0,
                    co2_ppmv=co2_rad_now,
                    uv_solar_scale=uv_j_o2_scale,
                    k_start=int(k_nlte_s),
                    return_fluxes=True,
                    q_rad_sw_lte=q_rad_sw_lte_cell,
                )
                dq_nlte_cell = q_rad_cell_nlte - q_rad_cell_lte
                n_sfc_rad = max(int(asr_sub.shape[-1]) // max(nc, 1), 1)
                q_rad_sub = q_rad_sub + _cell_to_sub(dq_nlte_cell, nc, n_rad_sub)
                asr_sub = asr_sub + _cell_to_sub(df_sw_nlte, nc, n_sfc_rad)
                olr_sub = torch.clamp(olr_sub + _cell_to_sub(df_lw_nlte, nc, n_sfc_rad), min=1.0)
                if has_pool and pool is not None and pool.q_rad_valid:
                    pool.q_rad[:, :n_tr] = pool.q_rad[:, :n_tr] + dq_nlte_cell[:, t_pool_idx].unsqueeze(-1).unsqueeze(-1)
            _cfc12_now = model.current_cfc12eq_ppbv()
            if _cfc12_now > 1.0e-6 and str(cfg.rad_scheme).strip().lower() != "rrtmgp":
                from aoba.ghg_forcing import CFC12EQ_SFC_LW_FRAC, cfc12eq_lw_forcing_wm2

                _df_cfc = float(cfc12eq_lw_forcing_wm2(_cfc12_now))
                _olr_pre_cfc = olr_sub
                olr_sub = torch.clamp(_olr_pre_cfc - _df_cfc, min=10.0)
                _df_toa = torch.clamp(_olr_pre_cfc - olr_sub, min=0.0)
                _df_sfc = torch.clamp(
                    torch.full_like(_df_toa, CFC12EQ_SFC_LW_FRAC * _df_cfc),
                    max=_df_toa / torch.clamp(emiss_in, min=0.1),
                )
                lw_dn_sub = lw_dn_sub + _df_sfc
                # Conserve column energy budget: net TOA trapping minus surface LW absorption heats the troposphere
                _df_atm_sub = torch.clamp(_df_toa - emiss_in * _df_sfc, min=0.0)
                _n_sub_cfc = max(int(q_rad_sub.shape[-1]) // max(nc, 1), 1)
                _n_sfc_cfc = max(int(_df_atm_sub.shape[-1]) // max(nc, 1), 1)
                if _n_sub_cfc != _n_sfc_cfc:
                    _df_atm_cfc = _cell_to_sub(_sub_to_cell(_df_atm_sub, nc, _n_sfc_cfc), nc, _n_sub_cfc)
                else:
                    _df_atm_cfc = _df_atm_sub
                _rho_cfc = _c2s(rho_crm_flat) if int(q_rad_sub.shape[-1]) != m_crm else rho_crm_flat
                _thm_cfc = _c2s(thm_crm_flat) if int(q_rad_sub.shape[-1]) != m_crm else thm_crm_flat
                _qv_cfc = _c2s(qv_crm_flat) if int(q_rad_sub.shape[-1]) != m_crm else qv_crm_flat
                _dz_cfc = _cell_to_sub(atmos.dz_c, nc, _n_sub_cfc)
                _dm_cfc = torch.clamp(_rho_cfc * _dz_cfc, min=1.0e-3)
                _p_cfc, _, _ = diagnose_pressure_temperature(_rho_cfc, _thm_cfc, _qv_cfc)
                _w_trop = _dm_cfc * torch.sigmoid((_p_cfc - 20000.0) / 5000.0)
                _w_norm = _w_trop / torch.clamp(_w_trop.sum(dim=0, keepdim=True), min=1.0)
                _dq_cfc_sub = (_df_atm_cfc.unsqueeze(0) * _w_norm) / (_dm_cfc * C.CP_D)
                q_rad_sub = q_rad_sub + _dq_cfc_sub
                if has_pool and pool is not None and pool.q_rad_valid:
                    _dq_cfc_cell = _sub_to_cell(_dq_cfc_sub, nc, _n_sub_cfc)
                    pool.q_rad[:, :n_tr] = pool.q_rad[:, :n_tr] + _dq_cfc_cell[:, t_pool_idx].unsqueeze(-1).unsqueeze(-1)
            model.rad_cache["q_rad_sub"] = q_rad_sub
            model.rad_cache["q_rad_cell"] = _sub_to_cell(q_rad_sub, nc, max(int(q_rad_sub.shape[-1]) // max(nc, 1), 1))
            model.rad_cache["sw1_dir_sub"] = sw1_dir_sub
            model.rad_cache["sw1_dif_sub"] = sw1_dif_sub
            model.rad_cache["sw2_dir_sub"] = sw2_dir_sub
            model.rad_cache["sw2_dif_sub"] = sw2_dif_sub
            model.rad_cache["lw_dn_sub"] = lw_dn_sub
            model.rad_cache["olr_sub"] = olr_sub
            model.rad_cache["asr_sub"] = asr_sub
            # Host cell-mean convenience diagnostics
            model.rad_cache["sw1_dir"] = _sub_to_cell(sw1_dir_sub, nc, n_sub)
            model.rad_cache["sw1_dif"] = _sub_to_cell(sw1_dif_sub, nc, n_sub)
            model.rad_cache["sw2_dir"] = _sub_to_cell(sw2_dir_sub, nc, n_sub)
            model.rad_cache["sw2_dif"] = _sub_to_cell(sw2_dif_sub, nc, n_sub)
            model.rad_cache["lw_dn"] = _sub_to_cell(lw_dn_sub, nc, n_sub)
            model.rad_cache["olr"] = _sub_to_cell(olr_sub, nc, n_sub)
            model.rad_cache["asr"] = _sub_to_cell(asr_sub, nc, n_sub)
            model.rad_cache["sw_toa"] = s_toa * mu0
            model.rad_cache["s_toa_norm"] = s_toa
            model.rad_cache["mu0"] = mu0

        _eval_radiation_into_cache()
        maybe_reclaim_device_cache(atmos.rho_d.device, threshold_frac=0.70)

    q_rad_sub = model.rad_cache["q_rad_sub"]
    sw1_dir_sub = model.rad_cache["sw1_dir_sub"]
    sw1_dif_sub = model.rad_cache["sw1_dif_sub"]
    sw2_dir_sub = model.rad_cache["sw2_dir_sub"]
    sw2_dif_sub = model.rad_cache["sw2_dif_sub"]
    lw_dn_sub = model.rad_cache["lw_dn_sub"]
    olr = model.rad_cache["olr"]
    asr = model.rad_cache["asr"]

    rain_prev_sub = model.rad_cache.get("rain_sub", torch.zeros_like(pres_sfc_sub))
    snow_prev_sub = model.rad_cache.get("snow_sub", torch.zeros_like(pres_sfc_sub))

    # Snapshot pre-surface ocean ML/ice state to extract exact atmospheric surface tendencies when ocean_glevel != glevel
    has_indep_ocn = model.ocn_coupler is not None and model.ocn_mesh is not None and model.ocn_sfc is not None
    if has_indep_ocn:
        t_ml_pre_sfc = _sub_to_cell(sfc_sub.t_ocean_ml, nc, n_sub)
        m_ice_pre_sfc = _sub_to_cell(sfc_sub.m_seaice, nc, n_sub)
        swe_ice_pre_sfc = _sub_to_cell(sfc_sub.swe_seaice, nc, n_sub)

    # Ocean-current relative air-sea wind (Renault et al., 2016, 2019; Pacanowski, 1987):
    # Active whenever 3D OGCM is coupled (including 2D and 3D SP-CRM) to prevent excessive equatorial wind stress.
    use_rel_wind = bool(cfg.enable_current_rel_wind) and model.ogcm is not None
    u_ocn_sub = torch.zeros_like(u_sub_0)
    v_ocn_sub = torch.zeros_like(v_sub_0)
    if use_rel_wind:
        assert model.ogcm is not None
        ogcm_gen = int(model.rad_cache.get("_ogcm_step_gen", 0))
        uv_cached = model.rad_cache.get("_ocn_uv_sfc_c")
        if uv_cached is not None and uv_cached[0] == ogcm_gen:
            uo_c, vo_c = uv_cached[1], uv_cached[2]
        else:
            ocn_m_rw = model.ocn_mesh if has_indep_ocn else mesh
            assert ocn_m_rw is not None
            with _device_ctx(ocn_m_rw.area_cell.device):
                uo0, vo0 = reconstruct_cell_winds(
                    ocn_m_rw, (model.ogcm.u_edge[0:1] * model.ogcm.wet_e[0:1].to(model.ogcm.u_edge.dtype))
                )
            uo_c, vo_c = uo0[0], vo0[0]
            if has_indep_ocn:
                from aoba.ocean_coupler import ocn_to_atm_mean_batch

                z_atm2 = torch.zeros((2, nc), device=temp_sub_0.device, dtype=uo_c.dtype)
                uv_atm = ocn_to_atm_mean_batch(model.ocn_coupler, torch.stack([uo_c, vo_c], dim=0), fallback_atm=z_atm2)
                uo_c, vo_c = uv_atm[0], uv_atm[1]
            model.rad_cache["_ocn_uv_sfc_c"] = (ogcm_gen, uo_c, vo_c)
        is_ocn_rw = (sfc_sub.surf_type == SURF_OCEAN)
        u_ocn_sub = torch.where(is_ocn_rw, _cell_to_sub(uo_c, nc, n_sub), u_ocn_sub)
        v_ocn_sub = torch.where(is_ocn_rw, _cell_to_sub(vo_c, nc, n_sub), v_ocn_sub)

    # Optional MAML subgrid orographic microclimate downscaling (lapse rate + terrain aspect)
    temp_sfc_in = temp_sub_0
    pres_1_in = pres_sub_0
    pres_sfc_in = pres_sfc_sub
    qv_sfc_in = qv_sub_0
    sw1_dir_in = sw1_dir_sub
    sw2_dir_in = sw2_dir_sub
    if bool(cfg.enable_maml_subgrid_topo) or bool(cfg.enable_maml_wetlands_lakes) or bool(cfg.enable_lulcc) or _se_lulcc:
        from aoba.maml_land_subgrid import (
            distribute_lulcc_to_maml_tiles,
            downscale_maml_microclimate,
            init_maml_subgrid_land_state,
        )

        if model.maml_land is None:
            model.maml_land = init_maml_subgrid_land_state(sfc_sub.surf_type, sfc_sub.sigma_topo, nc, n_sub)
        if bool(cfg.enable_lulcc) or _se_lulcc:
            sfc_sub.f_crop = model.maml_land.f_crop
            sfc_sub.f_pasture = model.maml_land.f_pasture
    _has_csoil_peat = (
        bool(cfg.enable_land_carbon)
        and model.land_carbon is not None
        and getattr(model.land_carbon, "c_soil", None) is not None
    )
    if _has_csoil_peat:
        from aoba.surface import SOIL_LAYER_DEPTHS

        dz_soil_arr = getattr(sfc_sub, "_dz_soil_peat_t", None)
        if dz_soil_arr is None or dz_soil_arr.device != sfc_sub.t_soil.device or dz_soil_arr.dtype != sfc_sub.t_soil.dtype:
            dz_soil_arr = torch.tensor(SOIL_LAYER_DEPTHS, device=sfc_sub.t_soil.device, dtype=sfc_sub.t_soil.dtype).view(-1, 1)
            sfc_sub._dz_soil_peat_t = dz_soil_arr
    else:
        dz_soil_arr = None

    _do_maml_downscale = (
        (bool(cfg.enable_maml_subgrid_topo) or bool(cfg.enable_maml_wetlands_lakes) or bool(cfg.enable_lulcc))
        and bool(cfg.enable_maml_subgrid_topo)
    )
    if (
        (_do_maml_downscale or _has_csoil_peat)
        and can_use_cuda_graph(temp_sub_0.device)
        and ((not _has_csoil_peat) or int(model.land_carbon.c_soil.shape[1]) in (int(nc), int(sfc_sub.t_soil.shape[1])))
    ):
        _ps_in: list[torch.Tensor] = []
        if _do_maml_downscale:
            from aoba.maml_land_subgrid import scale_maml_direct_sw

            _ps_in.extend([temp_sub_0, pres_sfc_sub, sw1_dir_sub, qv_sub_0, pres_sub_0, sw2_dir_sub])
        if _has_csoil_peat:
            assert model.land_carbon is not None and model.land_carbon.c_soil is not None and dz_soil_arr is not None
            _ps_in.extend([model.land_carbon.c_soil, dz_soil_arr])
        _ps_key = (
            "pre_sfc_maml_peat",
            get_obj_cuda_graph_uid(model.maml_land) if _do_maml_downscale and model.maml_land is not None else 0,
            nc, n_sub, m_sub, _do_maml_downscale, _has_csoil_peat,
            int(model.land_carbon.c_soil.shape[1]) if (_has_csoil_peat and model.land_carbon is not None and model.land_carbon.c_soil is not None) else 0,
        )

        def _pre_sfc_maml_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            p = 0
            outs: list[torch.Tensor] = []
            if _do_maml_downscale:
                t_o, ps_o, sw1_o, qv_o = downscale_maml_microclimate(
                    model.maml_land, inp[0], inp[1], inp[2], qv_sub=inp[3]
                )
                p1_o = inp[4] * (ps_o / torch.clamp(inp[1], min=100.0))
                sw2_o = scale_maml_direct_sw(model.maml_land, inp[5])
                outs.extend([t_o, ps_o, sw1_o, qv_o, p1_o, sw2_o])
                p = 6
            if _has_csoil_peat:
                cs_i = inp[p]
                dz_i = inp[p + 1]
                if int(cs_i.shape[1]) == int(nc) and int(sfc_sub.t_soil.shape[1]) == int(m_sub) and n_sub > 1:
                    cs_i = cs_i.unsqueeze(2).expand(-1, nc, n_sub).reshape(cs_i.shape[0], m_sub)
                outs.append(torch.clamp((cs_i / dz_i) / 130.0, 0.0, 0.85))
            return outs

        _ps_out = run_cuda_graph_cached(
            _ps_key, _ps_in, _pre_sfc_maml_cg_body,
            warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"pre_sfc_maml_peat_{_m_cg_uid}",
        )
        _q_ps = 0
        if _do_maml_downscale:
            temp_sfc_in, pres_sfc_in, sw1_dir_in, qv_sfc_in, pres_1_in, sw2_dir_in = _ps_out[:6]
            model.rad_cache["_sw1_dir_sfc_in"] = sw1_dir_in
            model.rad_cache["_sw2_dir_sfc_in"] = sw2_dir_in
            _q_ps = 6
        if _has_csoil_peat:
            f_org_cur = _ps_out[_q_ps]
            if getattr(sfc_sub, "f_org_soil", None) is None or sfc_sub.f_org_soil is None:
                sfc_sub.f_org_soil = f_org_cur.clone()
            else:
                sfc_sub.f_org_soil.copy_(f_org_cur)
    else:
        if _do_maml_downscale:
            from aoba.maml_land_subgrid import scale_maml_direct_sw

            temp_sfc_in, pres_sfc_in, sw1_dir_in, qv_sfc_in = downscale_maml_microclimate(
                model.maml_land, temp_sub_0, pres_sfc_sub, sw1_dir_sub, qv_sub=qv_sub_0
            )
            # Scale lowest-layer mid-level pressure by the exact same barometric ratio so
            # Exner ratio (pres_sfc / pres_1)^kappa stays hydrostatically consistent on steep slopes.
            pres_1_in = pres_sub_0 * (pres_sfc_in / torch.clamp(pres_sfc_sub, min=100.0))
            sw2_dir_in = scale_maml_direct_sw(model.maml_land, sw2_dir_sub)
            model.rad_cache["_sw1_dir_sfc_in"] = sw1_dir_in
            model.rad_cache["_sw2_dir_sfc_in"] = sw2_dir_in

        if _has_csoil_peat:
            assert model.land_carbon is not None and model.land_carbon.c_soil is not None and dz_soil_arr is not None
            c_soil_cur = model.land_carbon.c_soil
            if int(c_soil_cur.shape[1]) == int(nc) and int(sfc_sub.t_soil.shape[1]) == int(m_sub) and n_sub > 1:
                c_soil_cur = c_soil_cur.unsqueeze(2).expand(-1, nc, n_sub).reshape(c_soil_cur.shape[0], m_sub)
            if int(c_soil_cur.shape[1]) == int(sfc_sub.t_soil.shape[1]):
                f_org_cur = torch.clamp((c_soil_cur / dz_soil_arr) / 130.0, 0.0, 0.85)
                if getattr(sfc_sub, "f_org_soil", None) is None or sfc_sub.f_org_soil is None:
                    sfc_sub.f_org_soil = f_org_cur
                else:
                    sfc_sub.f_org_soil.copy_(f_org_cur)

    _do_dyn_lakes = bool(cfg.enable_dynamic_lakes) and model.lakes is not None
    if _do_dyn_lakes:
        _w_liq_pre_lk = sfc_sub.w_liq_soil.clone()
        _w_ice_pre_lk = sfc_sub.w_ice_soil.clone()
        _swe_pre_lk = sfc_sub.swe_land.clone()
        _w_can_pre_lk = sfc_sub.w_canopy.clone()
        _w_sn_can_pre_lk = sfc_sub.w_snow_canopy.clone() if getattr(sfc_sub, "w_snow_canopy", None) is not None and sfc_sub.w_snow_canopy is not None else None
        _w_root_pre_lk = sfc_sub.w_root.clone()
        _w_aq_pre_lk = sfc_sub.w_aquifer_mm.clone() if getattr(sfc_sub, "w_aquifer_mm", None) is not None and sfc_sub.w_aquifer_mm is not None else None

    _do_land_iso = bool(cfg.enable_water_isotopes)
    if _do_land_iso:
        from aoba.surface import land_water_stores

        _lw_pre_iso = land_water_stores(sfc_sub)
    # Water moved by lakes, rivers and irrigation in this step, for the isotopes of these stores
    inland_rec: dict[str, torch.Tensor] | None = (
        {} if _do_land_iso and (_do_dyn_lakes or bool(cfg.enable_river_routing)) else None
    )

    # 4. Subgrid MAML Land/Snow/Soil/Two-Leaf Biosphere & Ocean/Sea-Ice Balance + Host Voronoi Ekman Ocean
    if str(cfg.ocean_mode).strip().lower() == "fixed_sst":
        _sst_fix = float(getattr(cfg, "planar_sst_k", 300.0))
        sfc_sub.t_ocean_ml.fill_(_sst_fix)
        sfc_sub.m_seaice.zero_()
        sfc_sub.swe_seaice.zero_()
    if (
        bool(getattr(cfg, "enable_maml_urban", False))
        and str(getattr(cfg, "urban_canopy_mode", "canyon_blend")).strip().lower() == "slucm_bem"
        and getattr(sfc_sub, "f_urban", None) is not None
        and sfc_sub.f_urban is not None
    ):
        from aoba.urban_canopy import init_urban_canopy_state, step_slucm_bem_sparse

        if model.urban_canopy is None:
            model.urban_canopy = init_urban_canopy_state(
                sfc_sub.f_urban.numel(),
                t_init=sfc_sub.t_canopy,
                device=temp_sfc_in.device,
                dtype=temp_sfc_in.dtype,
            )
        _sw_tot_u = sw1_dir_in + sw1_dif_sub + sw2_dir_in + sw2_dif_sub
        _wind_u = torch.hypot(u_sub_0, v_sub_0)
        _hw_u = (
            sfc_sub.urban_h_over_w
            if sfc_sub.urban_h_over_w is not None
            else torch.full_like(sfc_sub.f_urban, float(getattr(cfg, "urban_h_over_w_default", 1.1)))
        )
        _lp_u = (
            sfc_sub.urban_lambda_p
            if sfc_sub.urban_lambda_p is not None
            else torch.full_like(sfc_sub.f_urban, float(getattr(cfg, "urban_lambda_p_default", 0.42)))
        )
        _qbase_u = (
            model.maml_land.q_anthro_sub
            if (model.maml_land is not None and model.maml_land.q_anthro_sub is not None)
            else torch.zeros_like(sfc_sub.f_urban)
        )
        step_slucm_bem_sparse(
            model.urban_canopy,
            sfc_sub.f_urban,
            temp_sfc_in,
            qv_sfc_in,
            pres_sfc_in,
            _sw_tot_u,
            lw_dn_sub,
            _wind_u,
            _qbase_u,
            h_over_w=_hw_u,
            lambda_p=_lp_u,
            cool_roof_frac=(sfc_sub.urban_cool_roof_frac if sfc_sub.urban_cool_roof_frac is not None else 0.0),
            rooftop_pv_frac=(sfc_sub.f_solar_pv if sfc_sub.f_solar_pv is not None else 0.0),
            dt=dt,
        )
        _q_tot_u = (_qbase_u + model.urban_canopy.q_hvac_waste_wm2) * torch.clamp(sfc_sub.f_urban, 0.0, 1.0)
        if sfc_sub.q_anthro_wm2 is not None and sfc_sub.q_anthro_wm2.shape == _q_tot_u.shape and sfc_sub.q_anthro_wm2.device == _q_tot_u.device and sfc_sub.q_anthro_wm2.dtype == _q_tot_u.dtype:
            sfc_sub.q_anthro_wm2.copy_(_q_tot_u)
        else:
            sfc_sub.q_anthro_wm2 = _q_tot_u.clone()
    sfc_diag_sub = step_surface(
        sfc=sfc_sub,
        u_1=u_sub_0 - u_ocn_sub,
        v_1=v_sub_0 - v_ocn_sub,
        temp_1=temp_sfc_in,
        qv_1=qv_sfc_in,
        pres_1=pres_1_in,
        pres_sfc=pres_sfc_in,
        z_ref_rel=z_ref_rel_sub,
        sw1_dir_down=sw1_dir_in,
        sw1_dif_down=sw1_dif_sub,
        sw2_dir_down=sw2_dir_in,
        sw2_dif_down=sw2_dif_sub,
        lw_down=lw_dn_sub,
        precip_rain=rain_prev_sub,
        precip_snow=snow_prev_sub,
        mu0=mu0_sub,
        co2_ppmv=model.current_co2_ppmv_for_surface(),
        dt=dt,
        precomputed_albedos=_pre_alb_sub,
        dynamic_icesheet_active=bool(cfg.enable_dynamic_icesheet),
        want_land_water=_do_land_iso,
    )

    # Optional dynamic MAML wetland/floodplain/lake evaporation boost & coupled wave/sea-spray fluxes
    _do_wet_lk_sub = bool(cfg.enable_maml_wetlands_lakes) and (model.maml_land is not None)
    _do_wave_spray = bool(cfg.enable_wave_coupling)
    _u10_rel_spray_cached: torch.Tensor | None = None
    _open_ocn_spray_cached: torch.Tensor | None = None

    def _run_wet_lake_spray_body(
        st_sub_i: torch.Tensor,
        w_liq_i: torch.Tensor,
        w_ice_i: torch.Tensor,
        t_soil_i: torch.Tensor,
        w_root_i: torch.Tensor,
        swe_land_i: torch.Tensor,
        w_canopy_i: torch.Tensor,
        w_sncan_i: torch.Tensor | None,
        w_aq_i: torch.Tensor | None,
        t_ocn_ml_i: torch.Tensor,
        t_ocn_ml_c_i: torch.Tensor,
        h_ocn_ml_i: torch.Tensor,
        sd_evap_i: torch.Tensor,
        sd_lhf_i: torch.Tensor,
        sd_shf_i: torch.Tensor,
        sd_taux_i: torch.Tensor,
        sd_tauy_i: torch.Tensor,
        sd_ustar_i: torch.Tensor,
        sd_buoy_i: torch.Tensor,
        sd_trad_i: torch.Tensor,
        sd_avd_i: torch.Tensor,
        sd_avf_i: torch.Tensor,
        sd_and_i: torch.Tensor,
        sd_anf_i: torch.Tensor,
        sd_fice_i: torch.Tensor | None,
        fw_wet_i: torch.Tensor | None,
        sroot_wet_i: torch.Tensor | None,
        fc_wet_i: torch.Tensor | None,
        qr_wet_i: torch.Tensor | None,
        forg_wet_i: torch.Tensor | None,
        lk_vals_i: list[torch.Tensor] | None,
        lk_pre_i: tuple[torch.Tensor, ...] | None,
        met_sub_i: tuple[torch.Tensor, ...] | None,
        ocn_uv_i: tuple[torch.Tensor, torch.Tensor] | None,
    ) -> list[torch.Tensor]:
        w_liq = w_liq_i.clone()
        t_soil = t_soil_i.clone()
        w_ice = w_ice_i
        w_root = w_root_i
        swe_land = swe_land_i
        w_canopy = w_canopy_i
        w_sncan = w_sncan_i
        w_aq = w_aq_i
        t_ocn_ml = t_ocn_ml_i
        t_ocn_ml_c = t_ocn_ml_c_i

        s_evap = sd_evap_i
        s_lhf = sd_lhf_i
        s_shf = sd_shf_i
        s_tx = sd_taux_i
        s_ty = sd_tauy_i
        s_ust = sd_ustar_i
        s_buoy = sd_buoy_i
        s_trad = sd_trad_i
        s_avd = sd_avd_i
        s_avf = sd_avf_i
        s_and = sd_and_i
        s_anf = sd_anf_i
        d_evap_wet_out: torch.Tensor | None = None

        fw_out = fw_wet_i
        if _do_wet_lk_sub:
            assert model.maml_land is not None and fw_wet_i is not None and sroot_wet_i is not None
            from aoba.maml_land_subgrid import step_maml_wetlands_lakes
            from aoba.surface import CS_DRY_SOIL, RHO_WATER, SOIL_LAYER_DEPTHS, compute_root_zone_weights_and_water

            ml_cp = copy.copy(model.maml_land)
            ml_cp.f_wetland = fw_wet_i
            _sand_wet = getattr(sfc_sub, "soil_sand", None)
            _clay_wet = getattr(sfc_sub, "soil_clay", None)
            step_maml_wetlands_lakes(
                ml_cp, st_sub_i, sfc_sub.sigma_topo,
                w_liq[0], t_soil[0], mesh.area_cell, nc, n_sub, dt,
                river_discharge_cell=qr_wet_i,
                f_crop=fc_wet_i,
                soil_sand_top=_sand_wet[0] if _sand_wet is not None else None,
                soil_clay_top=_clay_wet[0] if _clay_wet is not None else None,
            )
            fw_out = ml_cp.f_wetland
            is_wet_land = (st_sub_i == SURF_LAND) & (s_evap > 0.0)
            d_evap_raw = torch.where(is_wet_land, 0.35 * fw_out * s_evap, torch.zeros_like(s_evap))
            avail_liq_rate = (float(RHO_WATER) * SOIL_LAYER_DEPTHS[0] / max(float(dt), 1.0)) * torch.clamp(w_liq[0] - 0.02, min=0.0)
            d_evap_wet = torch.minimum(d_evap_raw, avail_liq_rate)
            d_lhf_wet = d_evap_wet * C.L_V0
            s_evap = s_evap + d_evap_wet
            s_lhf = s_lhf + d_lhf_wet
            w_l0 = torch.clamp(w_liq[0], min=0.0)
            w_i0 = torch.clamp(w_ice[0], min=0.0)
            if _sand_wet is not None and _clay_wet is not None:
                from aoba.soil_texture import pedotransfer_mineral_properties

                _, _, _, _, _cs_dry_wet, _ = pedotransfer_mineral_properties(_sand_wet[0], _clay_wet[0])
                c_vol_0 = _cs_dry_wet + 4186.0 * float(RHO_WATER) * w_l0 + 2108.0 * float(C.RHO_SEAICE) * w_i0
            else:
                c_vol_0 = float(CS_DRY_SOIL) + 4186.0 * float(RHO_WATER) * w_l0 + 2108.0 * float(C.RHO_SEAICE) * w_i0
            w_liq[0] = w_liq[0] - (d_evap_wet * float(dt)) / (float(RHO_WATER) * SOIL_LAYER_DEPTHS[0])
            w_root_wet, _, _ = compute_root_zone_weights_and_water(
                w_liq, sroot_wet_i, f_org_soil=forg_wet_i, soil_sand=_sand_wet, soil_clay=_clay_wet,
            )
            w_root = torch.where(is_wet_land, w_root_wet, w_root)
            t_soil[0] = t_soil[0] - (d_lhf_wet * float(dt)) / (torch.clamp(c_vol_0, min=1.0e5) * SOIL_LAYER_DEPTHS[0])
            if _do_land_iso:
                d_evap_wet_out = d_evap_wet

        lk_out_list: list[torch.Tensor] = []
        if _do_dyn_lakes:
            assert model.lakes is not None and lk_vals_i is not None and lk_pre_i is not None and met_sub_i is not None
            from aoba.lakes import step_dynamic_lakes

            lk_cp = _clone_obj_with_tensors(model.lakes, _lk_keys_wls, lk_vals_i, clone_tensors=True)
            u_m, v_m, t_m, qv_m, ps_m, r_m, zr_m, s1d_m, s1f_m, s2d_m, s2f_m, lw_m, rn_m, sn_m, mu0_m = met_sub_i
            w_l_p, w_i_p, swe_p, w_c_p, w_r_p = lk_pre_i[:5]
            p_opt_k = 5
            w_sc_p = lk_pre_i[p_opt_k] if w_sncan_i is not None else None
            if w_sncan_i is not None: p_opt_k += 1
            w_aq_p = lk_pre_i[p_opt_k] if w_aq_i is not None else None

            f_lake_pre_sub = torch.clamp(_cell_to_sub(lk_cp.f_lake, nc, n_sub), 0.0, 1.0)
            step_dynamic_lakes(
                lake=lk_cp,
                u_1=_sub_to_cell(u_m, nc, n_sub),
                v_1=_sub_to_cell(v_m, nc, n_sub),
                temp_1=_sub_to_cell(t_m, nc, n_sub),
                qv_1=_sub_to_cell(qv_m, nc, n_sub),
                pres_sfc=_sub_to_cell(ps_m, nc, n_sub),
                rho_1=_sub_to_cell(r_m * (1.0 + qv_m), nc, n_sub),
                z_ref_rel=_sub_to_cell(zr_m, nc, n_sub),
                sw1_dir_dn=_sub_to_cell(s1d_m, nc, n_sub),
                sw1_dif_dn=_sub_to_cell(s1f_m, nc, n_sub),
                sw2_dir_dn=_sub_to_cell(s2d_m, nc, n_sub),
                sw2_dif_dn=_sub_to_cell(s2f_m, nc, n_sub),
                lw_dn=_sub_to_cell(lw_m, nc, n_sub),
                precip_rain=_sub_to_cell(rn_m, nc, n_sub),
                precip_snow=_sub_to_cell(sn_m, nc, n_sub),
                mu0_cell=mu0_m,
                area_cell=mesh.area_cell,
                f_cor_cell=mesh.f_cell,
                dt=dt,
                k_ext_m1=float(cfg.lake_extinction_m1),
            )
            omf_l = 1.0 - f_lake_pre_sub
            _is_land_lk = st_sub_i == SURF_LAND
            w_liq = torch.where(_is_land_lk.unsqueeze(0), w_l_p + omf_l.unsqueeze(0) * (w_liq - w_l_p), w_liq)
            w_ice = torch.where(_is_land_lk.unsqueeze(0), w_i_p + omf_l.unsqueeze(0) * (w_ice - w_i_p), w_ice)
            swe_land = torch.where(_is_land_lk, swe_p + omf_l * (swe_land - swe_p), swe_land)
            w_canopy = torch.where(_is_land_lk, w_c_p + omf_l * (w_canopy - w_c_p), w_canopy)
            if w_sc_p is not None and w_sncan is not None:
                w_sncan = torch.where(_is_land_lk, w_sc_p + omf_l * (w_sncan - w_sc_p), w_sncan)
            w_root = torch.where(_is_land_lk, w_r_p + omf_l * (w_root - w_r_p), w_root)
            if w_aq_p is not None and w_aq is not None:
                w_aq = torch.where(_is_land_lk, w_aq_p + omf_l * (w_aq - w_aq_p), w_aq)
            s_shf = omf_l * s_shf + f_lake_pre_sub * _cell_to_sub(lk_cp.shf, nc, n_sub)
            s_lhf = omf_l * s_lhf + f_lake_pre_sub * _cell_to_sub(lk_cp.lhf, nc, n_sub)
            s_evap = omf_l * s_evap + f_lake_pre_sub * _cell_to_sub(lk_cp.evap, nc, n_sub)
            s_tx = omf_l * s_tx + f_lake_pre_sub * _cell_to_sub(lk_cp.tau_x, nc, n_sub)
            s_ty = omf_l * s_ty + f_lake_pre_sub * _cell_to_sub(lk_cp.tau_y, nc, n_sub)
            rho_sfc_cell = torch.clamp(_sub_to_cell(ps_m / (C.R_D * t_m * (1.0 + C.ZVIR * qv_m)), nc, n_sub), min=0.1)
            tau_mag_lk = torch.sqrt(lk_cp.tau_x * lk_cp.tau_x + lk_cp.tau_y * lk_cp.tau_y)
            ustar_lk = torch.sqrt(tau_mag_lk / rho_sfc_cell)
            s_ust = omf_l * s_ust + f_lake_pre_sub * _cell_to_sub(ustar_lk, nc, n_sub)
            t_v1_cell = _sub_to_cell(t_m * (1.0 + C.ZVIR * qv_m), nc, n_sub)
            buoy_lk = (C.GRAVITY / torch.clamp(t_v1_cell, min=180.0)) * (
                lk_cp.shf / (rho_sfc_cell * C.CP_D) + C.ZVIR * t_v1_cell * (lk_cp.evap / rho_sfc_cell)
            )
            s_buoy = omf_l * s_buoy + f_lake_pre_sub * _cell_to_sub(buoy_lk, nc, n_sub)
            s_trad = (
                omf_l * (torch.clamp(s_trad, min=150.0) ** 4)
                + f_lake_pre_sub * (torch.clamp(_cell_to_sub(lk_cp.t_rad, nc, n_sub), min=150.0) ** 4)
            ) ** 0.25
            s_avd = omf_l * s_avd + f_lake_pre_sub * _cell_to_sub(lk_cp.alb_vis_dir, nc, n_sub)
            s_avf = omf_l * s_avf + f_lake_pre_sub * _cell_to_sub(lk_cp.alb_vis_dif, nc, n_sub)
            s_and = omf_l * s_and + f_lake_pre_sub * _cell_to_sub(lk_cp.alb_nir_dir, nc, n_sub)
            s_anf = omf_l * s_anf + f_lake_pre_sub * _cell_to_sub(lk_cp.alb_nir_dif, nc, n_sub)
            lk_out_list = [getattr(lk_cp, k) for k in _lk_keys_wls]

        u10_rel_out: torch.Tensor | None = None
        open_ocn_out: torch.Tensor | None = None
        if _do_wave_spray:
            assert met_sub_i is not None and ocn_uv_i is not None and sd_fice_i is not None
            from aoba.ocean_waves import compute_sea_spray_enthalpy_fluxes
            from aoba.surface import _kahan_add as _kahan_add_sfc

            u_m, v_m, t_m, qv_m, ps_m = met_sub_i[:5]
            uo_m, vo_m = ocn_uv_i
            is_ocn_wave_sub = (st_sub_i == SURF_OCEAN)
            open_ocn_out = torch.clamp(1.0 - torch.clamp(sd_fice_i, 0.0, 1.0), 0.0, 1.0) * is_ocn_wave_sub.to(t_m.dtype)
            u10_rel_out = torch.hypot(u_m - uo_m, v_m - vo_m)
            d_lh_sp, d_sh_sp = compute_sea_spray_enthalpy_fluxes(
                u10_rel_out, t_ocn_ml, t_m, qv_m, ps_m, open_ocn_out
            )
            s_lhf = s_lhf + d_lh_sp
            s_shf = s_shf + d_sh_sp
            s_evap = s_evap + d_lh_sp / C.L_V0
            dt_spray = -((d_lh_sp + d_sh_sp) * float(dt)) / (
                C.RHO_SEAWATER * C.CP_SEAWATER * torch.clamp(h_ocn_ml_i, min=1.0)
            )
            dt_spray_ocn = torch.where(is_ocn_wave_sub, dt_spray, torch.zeros_like(dt_spray))
            t_ocn_ml, t_ocn_ml_c = _kahan_add_sfc(t_ocn_ml, dt_spray_ocn, t_ocn_ml_c)

        res_wls: list[torch.Tensor] = [
            w_liq, w_ice, t_soil, w_root, swe_land, w_canopy,
            t_ocn_ml, t_ocn_ml_c,
            s_evap, s_lhf, s_shf, s_tx, s_ty, s_ust, s_buoy, s_trad, s_avd, s_avf, s_and, s_anf,
        ]
        if w_sncan is not None:
            res_wls.append(w_sncan)
        if w_aq is not None:
            res_wls.append(w_aq)
        if fw_out is not None:
            res_wls.append(fw_out)
        if u10_rel_out is not None and open_ocn_out is not None:
            res_wls.extend([u10_rel_out, open_ocn_out])
        if _do_wet_lk_sub and _do_land_iso:
            assert d_evap_wet_out is not None
            res_wls.append(d_evap_wet_out)
        res_wls.extend(lk_out_list)
        return res_wls

    _f_lake_pre_cell_iso: torch.Tensor | None = None
    f_lake_pre_sub: torch.Tensor | None = None
    _lk_frozen_pre_iso: torch.Tensor | None = None
    if _do_dyn_lakes:
        assert model.lakes is not None
        _f_lake_pre_cell_iso = torch.clamp(model.lakes.f_lake, 0.0, 1.0).clone()
        f_lake_pre_sub = _cell_to_sub(_f_lake_pre_cell_iso, nc, n_sub)
        _lk_frozen_pre_iso = (model.lakes.h_ice > 1.0e-4).to(mesh.area_cell.dtype)

    if _do_wet_lk_sub or _do_dyn_lakes or _do_wave_spray:
        _lk_keys_wls, _lk_vals_wls = _pack_obj_tensors(model.lakes, _LAKE_CG_MUT_ATTRS) if _do_dyn_lakes else ((), [])
        _has_w_sncan_wls = (
            getattr(sfc_sub, "w_snow_canopy", None) is not None
            and sfc_sub.w_snow_canopy is not None
            and ((not _do_dyn_lakes) or _w_sn_can_pre_lk is not None)
        )
        _has_w_aq_wls = (
            getattr(sfc_sub, "w_aquifer_mm", None) is not None
            and sfc_sub.w_aquifer_mm is not None
            and ((not _do_dyn_lakes) or _w_aq_pre_lk is not None)
        )
        _qr_wet_wls = (getattr(model.river, "discharge_m3s", None) if model.river is not None else None) if _do_wet_lk_sub else None
        _fc_wet_wls = getattr(model.maml_land, "f_crop", None) if (_do_wet_lk_sub and model.maml_land is not None) else None
        _forg_wet_wls = getattr(sfc_sub, "f_org_soil", None) if _do_wet_lk_sub else None
        _has_forg_wls = _forg_wet_wls is not None
        _need_met_wls = _do_dyn_lakes or _do_wave_spray

        if can_use_cuda_graph(temp_sub_0.device):
            _wls_in: list[torch.Tensor] = [
                sfc_sub.surf_type, sfc_sub.w_liq_soil, sfc_sub.w_ice_soil, sfc_sub.t_soil,
                sfc_sub.w_root, sfc_sub.swe_land, sfc_sub.w_canopy,
                sfc_sub.t_ocean_ml, sfc_sub.t_ocean_ml_comp, sfc_sub.h_ocean_ml,
                sfc_diag_sub.evap, sfc_diag_sub.lhf, sfc_diag_sub.shf,
                sfc_diag_sub.tau_x, sfc_diag_sub.tau_y, sfc_diag_sub.u_star, sfc_diag_sub.buoy_flux,
                sfc_diag_sub.t_rad_sfc, sfc_diag_sub.alb_vis_dir, sfc_diag_sub.alb_vis_dif,
                sfc_diag_sub.alb_nir_dir, sfc_diag_sub.alb_nir_dif,
            ]
            if _has_w_sncan_wls:
                assert sfc_sub.w_snow_canopy is not None
                _wls_in.append(sfc_sub.w_snow_canopy)
            if _has_w_aq_wls:
                assert sfc_sub.w_aquifer_mm is not None
                _wls_in.append(sfc_sub.w_aquifer_mm)
            if _do_wet_lk_sub:
                assert model.maml_land is not None
                _wls_in.append(model.maml_land.f_wetland)
                _wls_in.append(sfc_sub.bio.s_root_cap)
                if _fc_wet_wls is not None:
                    _wls_in.append(_fc_wet_wls)
                if _qr_wet_wls is not None:
                    _wls_in.append(_qr_wet_wls)
                if _forg_wet_wls is not None:
                    _wls_in.append(_forg_wet_wls)
            if _need_met_wls:
                _wls_in.extend([u_sub_0, v_sub_0, temp_sub_0, qv_sub_0, pres_sfc_sub])
            if _do_dyn_lakes:
                _wls_in.extend([
                    rho_sub_0, z_ref_rel_sub, sw1_dir_sub, sw1_dif_sub, sw2_dir_sub, sw2_dif_sub,
                    lw_dn_sub, rain_prev_sub, snow_prev_sub, mu0,
                    _w_liq_pre_lk, _w_ice_pre_lk, _swe_pre_lk, _w_can_pre_lk, _w_root_pre_lk,
                ])
                if _has_w_sncan_wls:
                    assert _w_sn_can_pre_lk is not None
                    _wls_in.append(_w_sn_can_pre_lk)
                if _has_w_aq_wls:
                    assert _w_aq_pre_lk is not None
                    _wls_in.append(_w_aq_pre_lk)
                _wls_in.extend(_lk_vals_wls)
            if _do_wave_spray:
                _wls_in.extend([u_ocn_sub, v_ocn_sub, sfc_diag_sub.f_seaice])

            _wls_key = (
                "post_sfc_wet_lake_spray",
                get_obj_cuda_graph_uid(mesh),
                get_obj_cuda_graph_uid(sfc_sub),
                get_obj_cuda_graph_uid(model.maml_land) if _do_wet_lk_sub else 0,
                get_obj_cuda_graph_uid(model.lakes) if _do_dyn_lakes else 0,
                int(getattr(sfc_sub, "_surf_type_version", 0)),
                nc, n_sub, round(float(dt), 6),
                _do_wet_lk_sub, _do_dyn_lakes, _do_wave_spray, _do_land_iso,
                _has_w_sncan_wls, _has_w_aq_wls,
                _fc_wet_wls is not None, _qr_wet_wls is not None, _has_forg_wls,
                (sfc_sub.soil_sand is not None and sfc_sub.soil_clay is not None),
                round(float(cfg.lake_extinction_m1), 6) if _do_dyn_lakes else 0.0,
            )

            def _wls_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                p = 22
                w_sc_i = inp[p] if _has_w_sncan_wls else None
                if _has_w_sncan_wls: p += 1
                w_aq_i = inp[p] if _has_w_aq_wls else None
                if _has_w_aq_wls: p += 1
                fw_i = sroot_i = fc_i = qr_i = forg_i = None
                if _do_wet_lk_sub:
                    fw_i = inp[p]; sroot_i = inp[p + 1]; p += 2
                    if _fc_wet_wls is not None:
                        fc_i = inp[p]; p += 1
                    if _qr_wet_wls is not None:
                        qr_i = inp[p]; p += 1
                    if _has_forg_wls:
                        forg_i = inp[p]; p += 1
                met_t: tuple[torch.Tensor, ...] | None = None
                if _need_met_wls:
                    if _do_dyn_lakes:
                        met_t = tuple(inp[p : p + 15])
                        p += 15
                    else:
                        met_t = tuple(inp[p : p + 5])
                        p += 5
                lk_pre_t: tuple[torch.Tensor, ...] | None = None
                lk_v_t: list[torch.Tensor] | None = None
                if _do_dyn_lakes:
                    n_pre_l = 5 + (1 if _has_w_sncan_wls else 0) + (1 if _has_w_aq_wls else 0)
                    lk_pre_t = tuple(inp[p : p + n_pre_l])
                    p += n_pre_l
                    n_lkv = len(_lk_keys_wls)
                    lk_v_t = inp[p : p + n_lkv]
                    p += n_lkv
                ocn_uv_t: tuple[torch.Tensor, torch.Tensor] | None = None
                sd_fice_i: torch.Tensor | None = None
                if _do_wave_spray:
                    ocn_uv_t = (inp[p], inp[p + 1])
                    sd_fice_i = inp[p + 2]
                res_b = _run_wet_lake_spray_body(
                    inp[0], inp[1], inp[2], inp[3], inp[4], inp[5], inp[6], w_sc_i, w_aq_i,
                    inp[7], inp[8], inp[9],
                    inp[10], inp[11], inp[12], inp[13], inp[14], inp[15], inp[16],
                    inp[17], inp[18], inp[19], inp[20], inp[21], sd_fice_i,
                    fw_i, sroot_i, fc_i, qr_i, forg_i, lk_v_t, lk_pre_t, met_t, ocn_uv_t,
                )
                in_ptrs = {x.data_ptr() for x in inp}
                return [t.clone() if t.data_ptr() in in_ptrs else t for t in res_b]

            _wls_out = run_cuda_graph_cached(
                _wls_key, _wls_in, _wls_cg_body,
                warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"post_sfc_wet_lake_spray_{_m_cg_uid}",
            )
            (
                sfc_sub.w_liq_soil, sfc_sub.w_ice_soil, sfc_sub.t_soil, sfc_sub.w_root,
                sfc_sub.swe_land, sfc_sub.w_canopy, sfc_sub.t_ocean_ml, sfc_sub.t_ocean_ml_comp,
                sfc_diag_sub.evap, sfc_diag_sub.lhf, sfc_diag_sub.shf,
                sfc_diag_sub.tau_x, sfc_diag_sub.tau_y, sfc_diag_sub.u_star, sfc_diag_sub.buoy_flux,
                sfc_diag_sub.t_rad_sfc, sfc_diag_sub.alb_vis_dir, sfc_diag_sub.alb_vis_dif,
                sfc_diag_sub.alb_nir_dir, sfc_diag_sub.alb_nir_dif,
            ) = _wls_out[:20]
            _wo = 20
            if _has_w_sncan_wls:
                sfc_sub.w_snow_canopy = _wls_out[_wo]; _wo += 1
            if _has_w_aq_wls:
                sfc_sub.w_aquifer_mm = _wls_out[_wo]; _wo += 1
            if _do_wet_lk_sub:
                assert model.maml_land is not None
                model.maml_land.f_wetland = _wls_out[_wo]; _wo += 1
            if _do_wave_spray:
                _u10_rel_spray_cached = _wls_out[_wo]
                _open_ocn_spray_cached = _wls_out[_wo + 1]
                _wo += 2
            if _do_wet_lk_sub and _do_land_iso:
                if sfc_diag_sub.land_water is not None:
                    sfc_diag_sub.land_water[2] = sfc_diag_sub.land_water[2] + _wls_out[_wo]
                _wo += 1
            if _do_dyn_lakes:
                _write_back_obj_tensors(model.lakes, _lk_keys_wls, _wls_out[_wo:])
        else:
            if bool(cfg.enable_maml_wetlands_lakes) and model.maml_land is not None:
                from aoba.maml_land_subgrid import step_maml_wetlands_lakes

                q_riv_c = getattr(model.river, "discharge_m3s", None) if model.river is not None else None
                _sand_wet = getattr(sfc_sub, "soil_sand", None)
                _clay_wet = getattr(sfc_sub, "soil_clay", None)
                step_maml_wetlands_lakes(
                    model.maml_land, sfc_sub.surf_type, sfc_sub.sigma_topo,
                    sfc_sub.w_liq_soil[0], sfc_sub.t_soil[0], mesh.area_cell, nc, n_sub, dt,
                    river_discharge_cell=q_riv_c,
                    f_crop=getattr(model.maml_land, "f_crop", None),
                    soil_sand_top=_sand_wet[0] if _sand_wet is not None else None,
                    soil_clay_top=_clay_wet[0] if _clay_wet is not None else None,
                )
                # Inundated land wetland tiles enhance positive evaporation and deduct soil water + latent enthalpy
                from aoba.surface import CS_DRY_SOIL, RHO_WATER, SOIL_LAYER_DEPTHS, compute_root_zone_weights_and_water

                is_wet_land = (sfc_sub.surf_type == SURF_LAND) & (sfc_diag_sub.evap > 0.0)
                d_evap_raw = torch.where(
                    is_wet_land,
                    0.35 * model.maml_land.f_wetland * sfc_diag_sub.evap,
                    torch.zeros_like(sfc_diag_sub.evap),
                )
                avail_liq_rate = (float(RHO_WATER) * SOIL_LAYER_DEPTHS[0] / max(float(dt), 1.0)) * torch.clamp(
                    sfc_sub.w_liq_soil[0] - 0.02, min=0.0
                )
                d_evap_wet = torch.minimum(d_evap_raw, avail_liq_rate)
                d_lhf_wet = d_evap_wet * C.L_V0
                sfc_diag_sub.evap = sfc_diag_sub.evap + d_evap_wet
                if sfc_diag_sub.land_water is not None:
                    sfc_diag_sub.land_water[2] = sfc_diag_sub.land_water[2] + d_evap_wet
                sfc_diag_sub.lhf = sfc_diag_sub.lhf + d_lhf_wet
                w_l0 = torch.clamp(sfc_sub.w_liq_soil[0], min=0.0)
                w_i0 = torch.clamp(sfc_sub.w_ice_soil[0], min=0.0)
                if _sand_wet is not None and _clay_wet is not None:
                    from aoba.soil_texture import pedotransfer_mineral_properties

                    _, _, _, _, _cs_dry_wet, _ = pedotransfer_mineral_properties(_sand_wet[0], _clay_wet[0])
                    c_vol_0 = _cs_dry_wet + 4186.0 * float(RHO_WATER) * w_l0 + 2108.0 * float(C.RHO_SEAICE) * w_i0
                else:
                    c_vol_0 = float(CS_DRY_SOIL) + 4186.0 * float(RHO_WATER) * w_l0 + 2108.0 * float(C.RHO_SEAICE) * w_i0
                sfc_sub.w_liq_soil[0] = sfc_sub.w_liq_soil[0] - (d_evap_wet * float(dt)) / (float(RHO_WATER) * SOIL_LAYER_DEPTHS[0])
                w_root_wet, _, _ = compute_root_zone_weights_and_water(
                    sfc_sub.w_liq_soil,
                    sfc_sub.bio.s_root_cap,
                    f_org_soil=getattr(sfc_sub, "f_org_soil", None),
                    soil_sand=_sand_wet,
                    soil_clay=_clay_wet,
                )
                sfc_sub.w_root = torch.where(is_wet_land, w_root_wet, sfc_sub.w_root)
                sfc_sub.t_soil[0] = sfc_sub.t_soil[0] - (d_lhf_wet * float(dt)) / (torch.clamp(c_vol_0, min=1.0e5) * SOIL_LAYER_DEPTHS[0])

            # Optional map-free dynamic lakes (2-layer FLake + 4 C overturning + lake ice) tiled conservatively with land
            if bool(cfg.enable_dynamic_lakes) and model.lakes is not None:
                from aoba.lakes import step_dynamic_lakes

                f_lake_pre_sub = torch.clamp(_cell_to_sub(model.lakes.f_lake, nc, n_sub), 0.0, 1.0)
                step_dynamic_lakes(
                    lake=model.lakes,
                    u_1=_sub_to_cell(u_sub_0, nc, n_sub),
                    v_1=_sub_to_cell(v_sub_0, nc, n_sub),
                    temp_1=_sub_to_cell(temp_sub_0, nc, n_sub),
                    qv_1=_sub_to_cell(qv_sub_0, nc, n_sub),
                    pres_sfc=_sub_to_cell(pres_sfc_sub, nc, n_sub),
                    rho_1=_sub_to_cell(rho_sub_0 * (1.0 + qv_sub_0), nc, n_sub),
                    z_ref_rel=_sub_to_cell(z_ref_rel_sub, nc, n_sub),
                    sw1_dir_dn=_sub_to_cell(sw1_dir_sub, nc, n_sub),
                    sw1_dif_dn=_sub_to_cell(sw1_dif_sub, nc, n_sub),
                    sw2_dir_dn=_sub_to_cell(sw2_dir_sub, nc, n_sub),
                    sw2_dif_dn=_sub_to_cell(sw2_dif_sub, nc, n_sub),
                    lw_dn=_sub_to_cell(lw_dn_sub, nc, n_sub),
                    precip_rain=_sub_to_cell(rain_prev_sub, nc, n_sub),
                    precip_snow=_sub_to_cell(snow_prev_sub, nc, n_sub),
                    mu0_cell=mu0,
                    area_cell=mesh.area_cell,
                    f_cor_cell=mesh.f_cell,
                    dt=dt,
                    k_ext_m1=float(cfg.lake_extinction_m1),
                )
                omf_l = 1.0 - f_lake_pre_sub
                # Close 4-way (Atm + Land + Lake + Ocean) water budget by scaling land water store increments by (1 - f_lake)
                _is_land_lk = sfc_sub.surf_type == SURF_LAND
                sfc_sub.w_liq_soil = torch.where(_is_land_lk.unsqueeze(0), _w_liq_pre_lk + omf_l.unsqueeze(0) * (sfc_sub.w_liq_soil - _w_liq_pre_lk), sfc_sub.w_liq_soil)
                sfc_sub.w_ice_soil = torch.where(_is_land_lk.unsqueeze(0), _w_ice_pre_lk + omf_l.unsqueeze(0) * (sfc_sub.w_ice_soil - _w_ice_pre_lk), sfc_sub.w_ice_soil)
                sfc_sub.swe_land = torch.where(_is_land_lk, _swe_pre_lk + omf_l * (sfc_sub.swe_land - _swe_pre_lk), sfc_sub.swe_land)
                sfc_sub.w_canopy = torch.where(_is_land_lk, _w_can_pre_lk + omf_l * (sfc_sub.w_canopy - _w_can_pre_lk), sfc_sub.w_canopy)
                if _w_sn_can_pre_lk is not None and getattr(sfc_sub, "w_snow_canopy", None) is not None and sfc_sub.w_snow_canopy is not None:
                    sfc_sub.w_snow_canopy = torch.where(_is_land_lk, _w_sn_can_pre_lk + omf_l * (sfc_sub.w_snow_canopy - _w_sn_can_pre_lk), sfc_sub.w_snow_canopy)
                sfc_sub.w_root = torch.where(_is_land_lk, _w_root_pre_lk + omf_l * (sfc_sub.w_root - _w_root_pre_lk), sfc_sub.w_root)
                if _w_aq_pre_lk is not None and getattr(sfc_sub, "w_aquifer_mm", None) is not None and sfc_sub.w_aquifer_mm is not None:
                    sfc_sub.w_aquifer_mm = torch.where(_is_land_lk, _w_aq_pre_lk + omf_l * (sfc_sub.w_aquifer_mm - _w_aq_pre_lk), sfc_sub.w_aquifer_mm)
                sfc_diag_sub.shf = omf_l * sfc_diag_sub.shf + f_lake_pre_sub * _cell_to_sub(model.lakes.shf, nc, n_sub)
                sfc_diag_sub.lhf = omf_l * sfc_diag_sub.lhf + f_lake_pre_sub * _cell_to_sub(model.lakes.lhf, nc, n_sub)
                sfc_diag_sub.evap = omf_l * sfc_diag_sub.evap + f_lake_pre_sub * _cell_to_sub(model.lakes.evap, nc, n_sub)
                sfc_diag_sub.tau_x = omf_l * sfc_diag_sub.tau_x + f_lake_pre_sub * _cell_to_sub(model.lakes.tau_x, nc, n_sub)
                sfc_diag_sub.tau_y = omf_l * sfc_diag_sub.tau_y + f_lake_pre_sub * _cell_to_sub(model.lakes.tau_y, nc, n_sub)
                rho_sfc_cell = torch.clamp(_sub_to_cell(pres_sfc_sub / (C.R_D * temp_sub_0 * (1.0 + C.ZVIR * qv_sub_0)), nc, n_sub), min=0.1)
                tau_mag_lk = torch.sqrt(model.lakes.tau_x * model.lakes.tau_x + model.lakes.tau_y * model.lakes.tau_y)
                ustar_lk = torch.sqrt(tau_mag_lk / rho_sfc_cell)
                sfc_diag_sub.u_star = omf_l * sfc_diag_sub.u_star + f_lake_pre_sub * _cell_to_sub(ustar_lk, nc, n_sub)
                t_v1_cell = _sub_to_cell(temp_sub_0 * (1.0 + C.ZVIR * qv_sub_0), nc, n_sub)
                buoy_lk = (C.GRAVITY / torch.clamp(t_v1_cell, min=180.0)) * (
                    model.lakes.shf / (rho_sfc_cell * C.CP_D) + C.ZVIR * t_v1_cell * (model.lakes.evap / rho_sfc_cell)
                )
                sfc_diag_sub.buoy_flux = omf_l * sfc_diag_sub.buoy_flux + f_lake_pre_sub * _cell_to_sub(buoy_lk, nc, n_sub)
                sfc_diag_sub.t_rad_sfc = (
                    omf_l * (torch.clamp(sfc_diag_sub.t_rad_sfc, min=150.0) ** 4)
                    + f_lake_pre_sub * (torch.clamp(_cell_to_sub(model.lakes.t_rad, nc, n_sub), min=150.0) ** 4)
                ) ** 0.25
                sfc_diag_sub.alb_vis_dir = omf_l * sfc_diag_sub.alb_vis_dir + f_lake_pre_sub * _cell_to_sub(model.lakes.alb_vis_dir, nc, n_sub)
                sfc_diag_sub.alb_vis_dif = omf_l * sfc_diag_sub.alb_vis_dif + f_lake_pre_sub * _cell_to_sub(model.lakes.alb_vis_dif, nc, n_sub)
                sfc_diag_sub.alb_nir_dir = omf_l * sfc_diag_sub.alb_nir_dir + f_lake_pre_sub * _cell_to_sub(model.lakes.alb_nir_dir, nc, n_sub)
                sfc_diag_sub.alb_nir_dif = omf_l * sfc_diag_sub.alb_nir_dif + f_lake_pre_sub * _cell_to_sub(model.lakes.alb_nir_dif, nc, n_sub)

        if _do_dyn_lakes and inland_rec is not None:
            assert model.lakes is not None and _f_lake_pre_cell_iso is not None and _lk_frozen_pre_iso is not None
            from aoba.water_isotopes import lake_water_record

            inland_rec.update(lake_water_record(
                model.lakes, _sub_to_cell(rain_prev_sub + snow_prev_sub, nc, n_sub),
                _f_lake_pre_cell_iso, _lk_frozen_pre_iso, mesh.area_cell, dt,
            ))

    # Land water budget of this surface step for the isotopes of the land stores
    land_iso: torch.Tensor | None = None
    if _do_land_iso:
        from aoba.water_isotopes import pack_land_water

        assert sfc_diag_sub.land_water is not None and sfc_diag_sub.runoff_sfc is not None
        land_iso = _sub_to_cell(
            pack_land_water(
                _lw_pre_iso, land_water_stores(sfc_sub), rain_prev_sub, snow_prev_sub, sfc_diag_sub.land_water,
                sfc_diag_sub.runoff_sfc, sfc_diag_sub.runoff_total, sfc_diag_sub.runoff_ice, dt,
                land_share=(
                    torch.where(sfc_sub.surf_type == SURF_LAND, 1.0 - f_lake_pre_sub, torch.ones_like(rain_prev_sub))
                    if (_do_dyn_lakes and f_lake_pre_sub is not None) else None
                ),
            ), nc, n_sub,
        )

    langmuir_ocn = None
    if bool(cfg.enable_wave_coupling):
        from aoba.ocean_waves import compute_sea_spray_enthalpy_fluxes, init_ocean_wave_state, step_ocean_waves

        if _u10_rel_spray_cached is not None and _open_ocn_spray_cached is not None:
            u10_rel_sub = _u10_rel_spray_cached
            open_ocn_sub = _open_ocn_spray_cached
        else:
            is_ocn_wave_sub = (sfc_sub.surf_type == SURF_OCEAN)
            open_ocn_sub = torch.clamp(1.0 - torch.clamp(sfc_diag_sub.f_seaice, 0.0, 1.0), 0.0, 1.0) * is_ocn_wave_sub.to(temp_sub_0.dtype)
            u10_rel_sub = torch.hypot(u_sub_0 - u_ocn_sub, v_sub_0 - v_ocn_sub)
            d_lh_sp, d_sh_sp = compute_sea_spray_enthalpy_fluxes(
                u10_rel_sub, sfc_sub.t_ocean_ml, temp_sub_0, qv_sub_0, pres_sfc_sub, open_ocn_sub
            )
            sfc_diag_sub.lhf = sfc_diag_sub.lhf + d_lh_sp
            sfc_diag_sub.shf = sfc_diag_sub.shf + d_sh_sp
            sfc_diag_sub.evap = sfc_diag_sub.evap + d_lh_sp / C.L_V0
            from aoba.surface import _kahan_add as _kahan_add_sfc

            dt_spray = -((d_lh_sp + d_sh_sp) * float(dt)) / (
                C.RHO_SEAWATER * C.CP_SEAWATER * torch.clamp(sfc_sub.h_ocean_ml, min=1.0)
            )
            dt_spray_ocn = torch.where(is_ocn_wave_sub, dt_spray, torch.zeros_like(dt_spray))
            sfc_sub.t_ocean_ml, sfc_sub.t_ocean_ml_comp = _kahan_add_sfc(
                sfc_sub.t_ocean_ml, dt_spray_ocn, sfc_sub.t_ocean_ml_comp
            )

        active_w_mesh = model.ocn_mesh if (str(cfg.ocean_mode).strip().lower() == "ogcm_3d" and has_indep_ocn) else mesh
        active_w_sfc = model.ocn_sfc if (str(cfg.ocean_mode).strip().lower() == "ogcm_3d" and has_indep_ocn) else sfc
        assert active_w_mesh is not None and active_w_sfc is not None
        _w_st_key = (int(active_w_sfc.surf_type.data_ptr()), int(getattr(active_w_sfc, "_surf_type_version", 0)))
        _w_ocn_cached = getattr(active_w_sfc, "_wave_is_ocean_cache", None)
        if _w_ocn_cached is None or _w_ocn_cached[0] != _w_st_key:
            _w_ocn_cached = (_w_st_key, (active_w_sfc.surf_type == SURF_OCEAN).contiguous())
            setattr(active_w_sfc, "_wave_is_ocean_cache", _w_ocn_cached)
        _w_is_ocn = _w_ocn_cached[1]
        w_dev = active_w_mesh.area_cell.device
        if model.ocean_waves is None:
            with _device_ctx(w_dev):
                model.ocean_waves = init_ocean_wave_state(active_w_mesh.n_cells, w_dev, temp_sub_0.dtype)
        # Align prognostic ocean-wave integration (tau = 6..72 h) with ocean_stride when 3D OGCM is active
        w_stride = max(int(cfg.ocean_stride), 1) if (str(cfg.ocean_mode).strip().lower() == "ogcm_3d") else 1
        u10_w_cell = _sub_to_cell(u10_rel_sub, nc, n_sub)
        fice_w_cell = _sub_to_cell(sfc_diag_sub.f_seaice, nc, n_sub)
        if w_stride == 1:
            if active_w_mesh is not mesh and model.ocn_coupler is not None:
                from aoba.ocean_coupler import atm_to_ocn_intensive

                u10_w_in = atm_to_ocn_intensive(model.ocn_coupler, u10_w_cell)
                fice_w_in = atm_to_ocn_intensive(model.ocn_coupler, fice_w_cell)
            else:
                u10_w_in = u10_w_cell
                fice_w_in = fice_w_cell
            with _device_ctx(w_dev):
                step_ocean_waves(model.ocean_waves, u10_w_in, fice_w_in, _w_is_ocn, dt, mesh=active_w_mesh)
            drag_c = model.ocean_waves.drag_mod
            if active_w_mesh is not mesh and model.ocn_coupler is not None:
                from aoba.ocean_coupler import ocn_to_atm_mean

                drag_c = ocn_to_atm_mean(
                    model.ocn_coupler, drag_c, fallback_atm=torch.ones(nc, device=temp_sub_0.device, dtype=drag_c.dtype)
                )
        else:
            w_acc_n = int(model.rad_cache.get("_wave_acc_n", 0)) + 1
            if w_acc_n == 1:
                model.rad_cache["_wave_u10_sum"] = u10_w_cell
                model.rad_cache["_wave_fice_sum"] = fice_w_cell
            else:
                model.rad_cache["_wave_u10_sum"] = model.rad_cache["_wave_u10_sum"] + u10_w_cell
                model.rad_cache["_wave_fice_sum"] = model.rad_cache["_wave_fice_sum"] + fice_w_cell
            model.rad_cache["_wave_acc_n"] = w_acc_n
            drag_cached = model.rad_cache.get("_wave_drag_c")
            if w_acc_n >= w_stride or drag_cached is None:
                inv_wn = 1.0 / float(w_acc_n)
                u10_avg = model.rad_cache["_wave_u10_sum"] * inv_wn
                fice_avg = model.rad_cache["_wave_fice_sum"] * inv_wn
                if active_w_mesh is not mesh and model.ocn_coupler is not None:
                    from aoba.ocean_coupler import atm_to_ocn_intensive, ocn_to_atm_mean

                    u10_w_in = atm_to_ocn_intensive(model.ocn_coupler, u10_avg)
                    fice_w_in = atm_to_ocn_intensive(model.ocn_coupler, fice_avg)
                else:
                    u10_w_in = u10_avg
                    fice_w_in = fice_avg
                with _device_ctx(w_dev):
                    step_ocean_waves(
                        model.ocean_waves, u10_w_in, fice_w_in, _w_is_ocn,
                        dt * float(w_acc_n), mesh=active_w_mesh,
                    )
                drag_c = model.ocean_waves.drag_mod
                if active_w_mesh is not mesh and model.ocn_coupler is not None:
                    drag_c = ocn_to_atm_mean(
                        model.ocn_coupler, drag_c, fallback_atm=torch.ones(nc, device=temp_sub_0.device, dtype=drag_c.dtype)
                    )
                model.rad_cache["_wave_drag_c"] = drag_c
                model.rad_cache["_wave_acc_n"] = 0
            else:
                drag_c = drag_cached
        langmuir_ocn = model.ocean_waves.langmuir_fac
        # Apply wave-age sea-surface drag modulation onto open-ocean subcolumns (stress & friction velocity)
        drag_sub = 1.0 + open_ocn_sub * (_cell_to_sub(drag_c, nc, n_sub) - 1.0)
        sfc_diag_sub.tau_x = sfc_diag_sub.tau_x * drag_sub
        sfc_diag_sub.tau_y = sfc_diag_sub.tau_y * drag_sub
        sfc_diag_sub.u_star = sfc_diag_sub.u_star * torch.sqrt(drag_sub)

    is_ocn_sub = sfc_sub.surf_type == SURF_OCEAN
    if str(cfg.ocean_mode).strip().lower() != "ogcm_3d":
        t1_cell_before = _sub_to_cell(sfc_sub.t_ocean_ml, nc, n_sub)
        m_ice_cell_before = _sub_to_cell(sfc_sub.m_seaice, nc, n_sub)
        swe_ice_cell_before = _sub_to_cell(sfc_sub.swe_seaice, nc, n_sub)
        sfc.t_ocean_ml = t1_cell_before.clone()
        sfc.m_seaice = m_ice_cell_before.clone()
        sfc.swe_seaice = swe_ice_cell_before.clone()
        sfc.h_ocean_ml = _sub_to_cell(sfc_sub.h_ocean_ml, nc, n_sub)
        if getattr(sfc_sub, "f_pond", None) is not None and sfc_sub.f_pond is not None:
            sfc.f_pond = _sub_to_cell(sfc_sub.f_pond, nc, n_sub).clone()

    def _sync_sfc_sub_from_ocean() -> None:
        dt1_sub = _cell_to_sub(sfc.t_ocean_ml - t1_cell_before, nc, n_sub)
        dm_ice_cell = sfc.m_seaice - m_ice_cell_before
        dswe_ice_cell = sfc.swe_seaice - swe_ice_cell_before
        dm_ice_sub = _cell_to_sub(dm_ice_cell, nc, n_sub)
        dswe_ice_sub = _cell_to_sub(dswe_ice_cell, nc, n_sub)
        m_ice_mean_safe = _cell_to_sub(m_ice_cell_before, nc, n_sub)
        swe_mean_safe = _cell_to_sub(swe_ice_cell_before, nc, n_sub)
        dm_ice_melt_sub = _cell_to_sub(torch.clamp(dm_ice_cell, max=0.0), nc, n_sub) * (
            sfc_sub.m_seaice / torch.clamp(m_ice_mean_safe, min=1.0e-12)
        )
        dswe_ice_melt_sub = _cell_to_sub(torch.clamp(dswe_ice_cell, max=0.0), nc, n_sub) * (
            sfc_sub.swe_seaice / torch.clamp(swe_mean_safe, min=1.0e-12)
        )
        dm_ice_eff = torch.where(
            dm_ice_sub < 0.0,
            torch.where(m_ice_mean_safe > 1.0e-11, dm_ice_melt_sub, torch.zeros_like(dm_ice_sub)),
            dm_ice_sub,
        )
        dswe_ice_eff = torch.where(
            dswe_ice_sub < 0.0,
            torch.where(swe_mean_safe > 1.0e-11, dswe_ice_melt_sub, torch.zeros_like(dswe_ice_sub)),
            dswe_ice_sub,
        )
        t1_sub_next = sfc_sub.t_ocean_ml + dt1_sub
        if getattr(sfc, "s_ocean_ml", None) is not None and sfc.s_ocean_ml is not None:
            sfc_sub.s_ocean_ml = (
                torch.where(is_ocn_sub, _cell_to_sub(sfc.s_ocean_ml, nc, n_sub), sfc_sub.s_ocean_ml)
                if getattr(sfc_sub, "s_ocean_ml", None) is not None
                else _cell_to_sub(sfc.s_ocean_ml, nc, n_sub)
            )
            t_frz_sub = torch.clamp(C.T_FREEZE - 0.054 * torch.clamp(sfc_sub.s_ocean_ml, 0.0, 60.0), min=268.0, max=C.T_FREEZE)
        else:
            t_frz_sub = C.T_FREEZE_OCEAN
        freeze_def = torch.where(is_ocn_sub, torch.clamp(t_frz_sub - t1_sub_next, min=0.0), torch.zeros_like(t1_sub_next))
        c1_sub = C.CP_SEAWATER * C.RHO_SEAWATER * sfc_sub.h_ocean_ml
        sfc_sub.t_ocean_ml = torch.where(is_ocn_sub, t1_sub_next + freeze_def, sfc_sub.t_ocean_ml)
        sfc_sub.m_seaice = torch.where(
            is_ocn_sub,
            torch.clamp(sfc_sub.m_seaice + dm_ice_eff + (c1_sub * freeze_def) / C.L_F0, min=0.0),
            sfc_sub.m_seaice,
        )
        sfc_sub.swe_seaice = torch.where(
            is_ocn_sub,
            torch.clamp(sfc_sub.swe_seaice + dswe_ice_eff, min=0.0),
            sfc_sub.swe_seaice,
        )
        if getattr(sfc, "f_pond", None) is not None and sfc.f_pond is not None:
            fp_sub_c = _cell_to_sub(sfc.f_pond, nc, n_sub)
            sfc_sub.f_pond = (
                torch.where(is_ocn_sub, torch.where(sfc_sub.m_seaice > 1.0e-6, fp_sub_c, torch.zeros_like(fp_sub_c)), sfc_sub.f_pond)
                if getattr(sfc_sub, "f_pond", None) is not None
                else fp_sub_c
            )
        if getattr(sfc, "f_ice_prog", None) is not None and sfc.f_ice_prog is not None:
            fi_sub_c = _cell_to_sub(sfc.f_ice_prog, nc, n_sub)
            sfc_sub.f_ice_prog = (
                torch.where(is_ocn_sub, torch.where(sfc_sub.m_seaice > 1.0e-6, fi_sub_c, torch.zeros_like(fi_sub_c)), sfc_sub.f_ice_prog)
                if getattr(sfc_sub, "f_ice_prog", None) is not None
                else torch.where(is_ocn_sub & (sfc_sub.m_seaice > 1.0e-6), fi_sub_c, torch.zeros_like(fi_sub_c))
            )

    pending_ocean_stream = None
    pending_2gpu_ocn: dict[str, Any] | None = None
    did_sync_sfc_sub = False
    _defer_ocn_reclaim = False
    if str(cfg.ocean_mode).strip().lower() == "ogcm_3d":
        active_ocn_mesh = model.ocn_mesh if has_indep_ocn else mesh
        active_ocn_sfc = model.ocn_sfc if has_indep_ocn else sfc
        assert active_ocn_mesh is not None and active_ocn_sfc is not None
        ocn_dev = active_ocn_mesh.area_cell.device
        atm_dev = atmos.rho_d.device
        is_cross_cuda = (
            has_indep_ocn
            and (atm_dev.type == "cuda")
            and (ocn_dev.type == "cuda")
            and (ocn_dev != atm_dev)
        )
        with _device_ctx(ocn_dev):
            if model.ogcm is None:
                model.ogcm = init_ogcm_state(
                    active_ocn_sfc, active_ocn_mesh, nz_ocn=cfg.ocean_nz, grid_mode=getattr(cfg, "ocean_grid_mode", "bc")
                )
            else:
                ensure_ogcm_grid_state(active_ocn_mesh, model.ogcm, getattr(cfg, "ocean_grid_mode", model.ogcm.grid_mode))
            if bool(cfg.enable_ocean_bgc) and model.ogcm.bgc is None:
                from aoba.ocean_bgc import init_ocean_bgc_state

                model.ogcm.bgc = init_ocean_bgc_state(
                    model.ogcm.wet_c, model.ogcm.h_c, model.ogcm.z_c, active_ocn_mesh.area_cell,
                    enable_marine_microbial_loop=bool(getattr(cfg, "enable_marine_microbial_loop", False)),
                )
            if bool(cfg.enable_seaice_evp_itd) and model.ogcm.seaice_evp is None:
                from aoba.seaice_evp import init_seaice_evp_state

                model.ogcm.seaice_evp = init_seaice_evp_state(active_ocn_sfc, active_ocn_mesh)

        _do_river_og = bool(cfg.enable_river_routing)
        if _do_river_og and model.river is None:
            from aoba.river_routing import init_river_routing_state

            model.river = init_river_routing_state(mesh, device=atmos.rho_d.device)
        if _do_river_og and model.river is not None and (
            bool(cfg.enable_ocean_bgc)
            or bool(cfg.enable_land_carbon)
            or model.river.storage_alk_mol is not None
            or (bool(cfg.enable_lulcc) and bool(cfg.enable_lulcc_irrigation))
            or _se_lulcc
        ):
            for _sol_attr in (
                "storage_n_kg",
                "storage_n_comp",
                "storage_c_kg",
                "storage_c_comp",
                "storage_alk_mol",
                "storage_alk_comp",
                "storage_alk_soil_mol",
                "storage_alk_soil_comp",
            ):
                if getattr(model.river, _sol_attr) is None:
                    setattr(model.river, _sol_attr, torch.zeros_like(model.river.storage_kg))

        ice_calve = model.rad_cache.get("_ice_calve_kgm2s")
        _has_bgc_og = model.ogcm.bgc is not None
        _do_dyn_lk_og = bool(cfg.enable_dynamic_lakes) and (model.lakes is not None)
        _do_irrig_og = (
            _do_river_og
            and ((bool(cfg.enable_lulcc) and bool(cfg.enable_lulcc_irrigation)) or _se_lulcc)
            and model.maml_land is not None
            and getattr(model.maml_land, "f_irrig", None) is not None
        )
        _do_irrig_lc_og = _do_irrig_og and (model.land_carbon is not None)
        _has_fpond_og = getattr(sfc_sub, "f_pond", None) is not None and sfc_sub.f_pond is not None

        if (
            can_use_cuda_graph(atm_dev)
            and (not is_cross_cuda)
            and (ocn_dev == atm_dev)
            and (not isinstance(ice_calve, torch.Tensor))
            and (not bool(getattr(cfg, "enable_deep_groundwater_dams", False)))
        ):
            _riv_keys_og, _riv_vals_og = _pack_obj_tensors(model.river, _RIVER_CG_MUT_ATTRS) if _do_river_og else ((), [])
            _lk_keys_og, _lk_vals_og = _pack_obj_tensors(model.lakes, _LAKE_CG_MUT_ATTRS) if _do_dyn_lk_og else ((), [])
            _lc_attrs_og = ("n_min", "n_min_comp", "c_lit_fast", "c_lit_fast_comp")
            _lc_keys_og, _lc_vals_og = _pack_obj_tensors(model.land_carbon, _lc_attrs_og) if _do_irrig_lc_og else ((), [])
            _ocnsfc_attrs_og = ("t_ocean_ml", "t_ocean_ml_comp", "m_seaice", "swe_seaice", "h_ocean_ml", "s_ocean_ml", "f_ice_prog")
            _osfc_keys_og, _osfc_vals_og = _pack_obj_tensors(active_ocn_sfc, _ocnsfc_attrs_og) if has_indep_ocn else ((), [])

            _oc_in: list[torch.Tensor] = [
                sfc_sub.t_ocean_ml, sfc_sub.m_seaice, sfc_sub.swe_seaice, sfc_sub.h_ocean_ml,
                sfc_diag_sub.f_seaice, sw1_dir_sub, sw1_dif_sub, sw2_dir_sub, sw2_dif_sub,
                mu0_sub,
                sfc_diag_sub.runoff_total, sfc_diag_sub.runoff_ice,
                sfc_diag_sub.tau_x, sfc_diag_sub.tau_y, sfc_diag_sub.evap,
                rain_prev_sub, snow_prev_sub,
            ]
            if _has_fpond_og:
                assert sfc_sub.f_pond is not None
                _oc_in.append(sfc_sub.f_pond)
            if _has_bgc_og:
                _oc_in.extend([u_sub_0, v_sub_0])
            if _do_dyn_lk_og:
                _oc_in.extend(_lk_vals_og)
            if _do_river_og:
                _oc_in.extend(_riv_vals_og)
            if _do_irrig_og:
                assert model.maml_land is not None and model.maml_land.f_irrig is not None
                _oc_in.extend([
                    sfc_sub.w_liq_soil, sfc_sub.t_soil, sfc_sub.w_root, sfc_sub.w_ice_soil,
                    sfc_sub.bio.s_root_cap, model.maml_land.f_irrig, sfc_sub.surf_type, temp_sfc_in,
                ])
                if _do_irrig_lc_og:
                    _oc_in.extend(_lc_vals_og)
            if has_indep_ocn:
                _oc_in.extend([t_ml_pre_sfc, m_ice_pre_sfc, swe_ice_pre_sfc])
                _oc_in.extend(_osfc_vals_og)

            _oc_key = (
                "post_sfc_river_irrig_coupler",
                get_obj_cuda_graph_uid(mesh),
                get_obj_cuda_graph_uid(model.river) if _do_river_og else 0,
                get_obj_cuda_graph_uid(model.lakes) if _do_dyn_lk_og else 0,
                get_obj_cuda_graph_uid(model.ocn_coupler) if has_indep_ocn else 0,
                nc, n_sub, round(float(dt), 6),
                _has_fpond_og, _has_bgc_og, _do_dyn_lk_og, _do_river_og, _do_irrig_og, _do_irrig_lc_og, _do_land_iso,
                has_indep_ocn, _riv_keys_og, _lk_keys_og, _lc_keys_og, _osfc_keys_og,
            )

            def _oc_cpl_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                tml_s, mice_s, swei_s, hml_s = inp[0], inp[1], inp[2], inp[3]
                fice_d, sw1d_s, sw1f_s, sw2d_s, sw2f_s = inp[4], inp[5], inp[6], inp[7], inp[8]
                mu0_d = inp[9]
                rtot_d, rice_d, tx_d, ty_d, evap_d, rn_p, sn_p = inp[10], inp[11], inp[12], inp[13], inp[14], inp[15], inp[16]
                p = 17
                fpond_s = inp[p] if _has_fpond_og else None
                if _has_fpond_og: p += 1
                u0_bgc = v0_bgc = None
                if _has_bgc_og:
                    u0_bgc = inp[p]; v0_bgc = inp[p + 1]; p += 2
                lk_cp = None
                if _do_dyn_lk_og:
                    nk = len(_lk_keys_og)
                    lk_cp = _clone_obj_with_tensors(model.lakes, _lk_keys_og, inp[p : p + nk], clone_tensors=True)
                    p += nk
                riv_cp = None
                if _do_river_og:
                    nr = len(_riv_keys_og)
                    riv_cp = _clone_obj_with_tensors(model.river, _riv_keys_og, inp[p : p + nr], clone_tensors=True)
                    p += nr
                w_liq_o = t_soil_o = w_root_o = None
                lc_cp = None
                if _do_irrig_og:
                    w_liq_i, t_soil_i, w_root_i, w_ice_i, sroot_i, firrig_i, stype_i, tsfc_i = inp[p : p + 8]
                    p += 8
                    w_liq_o = w_liq_i.clone()
                    t_soil_o = t_soil_i.clone()
                    w_root_o = w_root_i.clone()
                    if _do_irrig_lc_og:
                        nlc = len(_lc_keys_og)
                        lc_cp = _clone_obj_with_tensors(model.land_carbon, _lc_keys_og, inp[p : p + nlc], clone_tensors=True)
                        p += nlc
                osfc_cp = None
                tml_pre_i = mice_pre_i = swe_pre_i = None
                if has_indep_ocn:
                    tml_pre_i, mice_pre_i, swe_pre_i = inp[p : p + 3]; p += 3
                    nos = len(_osfc_keys_og)
                    osfc_cp = _clone_obj_with_tensors(active_ocn_sfc, _osfc_keys_og, inp[p : p + nos], clone_tensors=True)

                t1_cb = _sub_to_cell(tml_s, nc, n_sub)
                m_icb = _sub_to_cell(mice_s, nc, n_sub)
                s_icb = _sub_to_cell(swei_s, nc, n_sub)
                sfc_tml = t1_cb.clone()
                sfc_mic = m_icb.clone()
                sfc_swe = s_icb.clone()
                sfc_hml = _sub_to_cell(hml_s, nc, n_sub)
                sfc_fp = _sub_to_cell(fpond_s, nc, n_sub).clone() if fpond_s is not None else None

                from aoba.surface import compute_ocean_albedo_briegleb as _ocn_alb_cg

                alb_ow_d_cg, alb_ow_f_cg = _ocn_alb_cg(mu0_d)
                sw_abs_s = (1.0 - torch.clamp(fice_d, 0.0, 1.0)) * (
                    sw1d_s * (1.0 - alb_ow_d_cg) + sw1f_s * (1.0 - alb_ow_f_cg) + sw2d_s * (1.0 - alb_ow_d_cg) + sw2f_s * (1.0 - alb_ow_f_cg)
                )
                sw_par_o = (
                    _sub_to_cell(C.PAR_FRAC_OF_SW1 * (sw1d_s * (1.0 - alb_ow_d_cg) + sw1f_s * (1.0 - alb_ow_f_cg)), nc, n_sub)
                    if _has_bgc_og else None
                )
                u10_o = (
                    _sub_to_cell(torch.hypot(u0_bgc, v0_bgc), nc, n_sub)
                    if (_has_bgc_og and u0_bgc is not None and v0_bgc is not None) else None
                )
                runoff_tot_r = _sub_to_cell(rtot_d, nc, n_sub)
                runoff_ice_r = _sub_to_cell(rice_d, nc, n_sub)
                runoff_liq_c = torch.clamp(runoff_tot_r - runoff_ice_r, min=0.0)
                if _do_dyn_lk_og and lk_cp is not None:
                    omf_lk = torch.clamp(1.0 - lk_cp.f_lake, min=0.0, max=1.0)
                    runoff_ice_c = runoff_ice_r * omf_lk
                    runoff_tot_c = runoff_liq_c * omf_lk + runoff_ice_c
                    if not _do_river_og:
                        from aoba.lakes import update_lake_hypsometry
                        from aoba.surface import _kahan_add as _kahan_add_lk

                        dv_sp = torch.clamp(lk_cp.v_lake_m3 - lk_cp.v_cap_m3, min=0.0) * lk_cp.is_basin.to(runoff_tot_r.dtype)
                        v_ln, v_lc = _kahan_add_lk(lk_cp.v_lake_m3, -dv_sp, lk_cp.v_lake_comp)
                        lk_cp.v_lake_m3 = torch.minimum(torch.clamp(v_ln, min=0.0), lk_cp.v_cap_m3) * lk_cp.is_basin.to(runoff_tot_r.dtype)
                        lk_cp.v_lake_comp = v_lc * lk_cp.is_basin.to(runoff_tot_r.dtype)
                        lk_cp.q_spill_m3s = dv_sp / max(float(dt), 1.0)
                        update_lake_hypsometry(lk_cp, mesh.area_cell)
                        runoff_tot_c = runoff_tot_c + (lk_cp.q_spill_m3s * 1000.0) / torch.clamp(mesh.area_cell, min=1.0)
                else:
                    runoff_tot_c = runoff_tot_r
                    runoff_ice_c = runoff_ice_r

                riv_mouth_o = None
                _rec_cg: dict[str, torch.Tensor] | None = {} if (_do_land_iso and _do_river_og) else None
                if _do_river_og and riv_cp is not None:
                    from aoba.river_routing import apply_irrigation_withdrawal, step_river_routing_voronoi

                    riv_mouth_o = step_river_routing_voronoi(
                        riv_cp, runoff_liq_c, mesh.area_cell, dt, lake_state=lk_cp, record=_rec_cg,
                    )
                    if _do_irrig_og and w_liq_o is not None and t_soil_o is not None and w_root_o is not None:
                        apply_irrigation_withdrawal(
                            riv_cp, w_liq_o, t_soil_o[0], w_root_o, sroot_i, firrig_i, stype_i,
                            mesh.area_cell, nc, n_sub, dt, w_ice_soil=w_ice_i, t_soil=t_soil_o,
                            t_irrig_k=torch.clamp(tsfc_i, min=C.T_FREEZE, max=303.15),
                            land_carbon=lc_cp, record=_rec_cg,
                            soil_sand=getattr(sfc_sub, "soil_sand", None),
                            soil_clay=getattr(sfc_sub, "soil_clay", None),
                        )

                tx_o = _sub_to_cell(tx_d, nc, n_sub)
                ty_o = _sub_to_cell(ty_d, nc, n_sub)
                fi_o = _sub_to_cell(fice_d, nc, n_sub)
                ev_o = _sub_to_cell(evap_d, nc, n_sub)
                pr_o = _sub_to_cell(rn_p + sn_p, nc, n_sub)
                sw_o = _sub_to_cell(sw_abs_s, nc, n_sub)

                if has_indep_ocn and osfc_cp is not None:
                    from aoba.ocean_coupler import apply_atm_surface_increments_to_ocn_sfc

                    assert tml_pre_i is not None and mice_pre_i is not None and swe_pre_i is not None
                    apply_atm_surface_increments_to_ocn_sfc(
                        model.ocn_coupler, osfc_cp,
                        t1_cb - tml_pre_i, m_icb - mice_pre_i, s_icb - swe_pre_i,
                        t_ml_atm_ref=tml_pre_i, h_ml_atm=sfc_hml, dt=dt,
                        tau_mag_atm=torch.hypot(tx_o, ty_o),
                    )

                out_oc: list[torch.Tensor] = [
                    t1_cb, m_icb, s_icb, sfc_tml, sfc_mic, sfc_swe, sfc_hml,
                    tx_o, ty_o, fi_o, ev_o, pr_o, sw_o, runoff_tot_c, runoff_ice_c,
                ]
                if sfc_fp is not None: out_oc.append(sfc_fp)
                if riv_mouth_o is not None: out_oc.append(riv_mouth_o)
                if sw_par_o is not None and u10_o is not None:
                    out_oc.extend([sw_par_o, u10_o])
                if lk_cp is not None:
                    out_oc.extend([getattr(lk_cp, k) for k in _lk_keys_og])
                if riv_cp is not None:
                    out_oc.extend([getattr(riv_cp, k) for k in _riv_keys_og])
                if _do_irrig_og and w_liq_o is not None and t_soil_o is not None and w_root_o is not None:
                    out_oc.extend([w_liq_o, t_soil_o, w_root_o])
                    if lc_cp is not None:
                        out_oc.extend([getattr(lc_cp, k) for k in _lc_keys_og])
                if osfc_cp is not None:
                    out_oc.extend([getattr(osfc_cp, k) for k in _osfc_keys_og])
                if _rec_cg is not None:
                    out_oc.extend([
                        _rec_cg["river_old"], _rec_cg["river_runoff"], _rec_cg["river_out"],
                        _rec_cg["river_spill"], _rec_cg["is_basin"],
                    ])
                    if _do_irrig_og:
                        out_oc.extend([_rec_cg["irrig_0"], _rec_cg["irrig_1"]])
                return out_oc

            _oc_out = run_cuda_graph_cached(
                _oc_key, _oc_in, _oc_cpl_cg_body,
                warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"post_sfc_river_irrig_coupler_{_m_cg_uid}",
            )
            (
                t1_cell_before, m_ice_cell_before, swe_ice_cell_before,
                sfc.t_ocean_ml, sfc.m_seaice, sfc.swe_seaice, sfc.h_ocean_ml,
                tau_x_ocn, tau_y_ocn, f_ice_ocn, evap_ocn, precip_ocn, sw_net_ocn,
                runoff_tot_ocn, runoff_ice_ocn,
            ) = _oc_out[:15]
            _oq = 15
            if _has_fpond_og:
                sfc.f_pond = _oc_out[_oq]; _oq += 1
            if _do_river_og:
                river_mouth_ocn = _oc_out[_oq]; _oq += 1
            else:
                river_mouth_ocn = None
            if _has_bgc_og:
                sw_par_ocn = _oc_out[_oq]
                u10_ocn = _oc_out[_oq + 1]
                _oq += 2
            else:
                sw_par_ocn = None
                u10_ocn = None
            if _do_dyn_lk_og:
                _nko = len(_lk_keys_og)
                _write_back_obj_tensors(model.lakes, _lk_keys_og, _oc_out[_oq : _oq + _nko])
                _oq += _nko
            if _do_river_og:
                _nro = len(_riv_keys_og)
                _write_back_obj_tensors(model.river, _riv_keys_og, _oc_out[_oq : _oq + _nro])
                _oq += _nro
            if _do_irrig_og:
                sfc_sub.w_liq_soil = _oc_out[_oq]
                sfc_sub.t_soil = _oc_out[_oq + 1]
                sfc_sub.w_root = _oc_out[_oq + 2]
                _oq += 3
                if _do_irrig_lc_og:
                    _nlco = len(_lc_keys_og)
                    _write_back_obj_tensors(model.land_carbon, _lc_keys_og, _oc_out[_oq : _oq + _nlco])
                    _oq += _nlco
            if has_indep_ocn:
                _noso = len(_osfc_keys_og)
                _write_back_obj_tensors(active_ocn_sfc, _osfc_keys_og, _oc_out[_oq : _oq + _noso])
                _oq += _noso
                coupler = model.ocn_coupler
                dt_ml_atm = t1_cell_before - t_ml_pre_sfc
                dm_ice_atm = m_ice_cell_before - m_ice_pre_sfc
                dswe_ice_atm = swe_ice_cell_before - swe_ice_pre_sfc
            if _do_land_iso and _do_river_og and inland_rec is not None:
                inland_rec.update(
                    river_old=_oc_out[_oq], river_runoff=_oc_out[_oq + 1], river_out=_oc_out[_oq + 2],
                    river_spill=_oc_out[_oq + 3], is_basin=_oc_out[_oq + 4],
                )
                _oq += 5
                if _do_irrig_og:
                    inland_rec.update(irrig_0=_oc_out[_oq], irrig_1=_oc_out[_oq + 1])
                    _oq += 2
        else:
            t1_cell_before = _sub_to_cell(sfc_sub.t_ocean_ml, nc, n_sub)
            m_ice_cell_before = _sub_to_cell(sfc_sub.m_seaice, nc, n_sub)
            swe_ice_cell_before = _sub_to_cell(sfc_sub.swe_seaice, nc, n_sub)
            sfc.t_ocean_ml = t1_cell_before.clone()
            sfc.m_seaice = m_ice_cell_before.clone()
            sfc.swe_seaice = swe_ice_cell_before.clone()
            sfc.h_ocean_ml = _sub_to_cell(sfc_sub.h_ocean_ml, nc, n_sub)
            if getattr(sfc_sub, "f_pond", None) is not None and sfc_sub.f_pond is not None:
                sfc.f_pond = _sub_to_cell(sfc_sub.f_pond, nc, n_sub).clone()
            from aoba.surface import compute_ocean_albedo_briegleb as _ocn_alb_ncg

            alb_ow_d, alb_ow_f = _ocn_alb_ncg(mu0_sub)
            sw_abs_ocn_sub = (1.0 - torch.clamp(sfc_diag_sub.f_seaice, 0.0, 1.0)) * (
                sw1_dir_sub * (1.0 - alb_ow_d)
                + sw1_dif_sub * (1.0 - alb_ow_f)
                + sw2_dir_sub * (1.0 - alb_ow_d)
                + sw2_dif_sub * (1.0 - alb_ow_f)
            )
            sw_par_ocn = (
                _sub_to_cell(C.PAR_FRAC_OF_SW1 * (sw1_dir_sub * (1.0 - alb_ow_d) + sw1_dif_sub * (1.0 - alb_ow_f)), nc, n_sub)
                if model.ogcm.bgc is not None
                else None
            )
            u10_ocn = (
                _sub_to_cell(torch.hypot(u_sub_0, v_sub_0), nc, n_sub)
                if model.ogcm.bgc is not None
                else None
            )
            runoff_tot_raw = _sub_to_cell(sfc_diag_sub.runoff_total, nc, n_sub)
            runoff_ice_raw = _sub_to_cell(sfc_diag_sub.runoff_ice, nc, n_sub)
            runoff_liq_cell = torch.clamp(runoff_tot_raw - runoff_ice_raw, min=0.0)
            if bool(cfg.enable_dynamic_lakes) and model.lakes is not None:
                omf_lake_c = torch.clamp(1.0 - model.lakes.f_lake, min=0.0, max=1.0)
                runoff_ice_cell = runoff_ice_raw * omf_lake_c
                runoff_tot_cell = runoff_liq_cell * omf_lake_c + runoff_ice_cell
                if not bool(cfg.enable_river_routing):
                    from aoba.lakes import update_lake_hypsometry
                    from aoba.surface import _kahan_add as _kahan_add_lk

                    dv_spill_no_riv = torch.clamp(model.lakes.v_lake_m3 - model.lakes.v_cap_m3, min=0.0) * model.lakes.is_basin.to(runoff_tot_raw.dtype)
                    v_lk_n, v_lk_c = _kahan_add_lk(model.lakes.v_lake_m3, -dv_spill_no_riv, model.lakes.v_lake_comp)
                    model.lakes.v_lake_m3 = torch.minimum(torch.clamp(v_lk_n, min=0.0), model.lakes.v_cap_m3) * model.lakes.is_basin.to(runoff_tot_raw.dtype)
                    model.lakes.v_lake_comp = v_lk_c * model.lakes.is_basin.to(runoff_tot_raw.dtype)
                    model.lakes.q_spill_m3s = dv_spill_no_riv / max(float(dt), 1.0)
                    update_lake_hypsometry(model.lakes, mesh.area_cell)
                    runoff_tot_cell = runoff_tot_cell + (model.lakes.q_spill_m3s * 1000.0) / torch.clamp(mesh.area_cell, min=1.0)
            else:
                runoff_tot_cell = runoff_tot_raw
                runoff_ice_cell = runoff_ice_raw
            if isinstance(ice_calve, torch.Tensor):
                runoff_tot_cell = runoff_tot_cell + ice_calve
                runoff_ice_cell = runoff_ice_cell + ice_calve
            river_mouth_flux = None
            if bool(cfg.enable_river_routing):
                from aoba.river_routing import step_river_routing_voronoi

                assert model.river is not None
                _use_deep_gw = bool(getattr(cfg, "enable_deep_groundwater_dams", False))
                _gw_recharge_frac = 0.15 if _use_deep_gw else 0.0
                _runoff_liq_riv = runoff_liq_cell * (1.0 - _gw_recharge_frac)
                river_mouth_flux = step_river_routing_voronoi(
                    model.river,
                    _runoff_liq_riv,
                    mesh.area_cell,
                    dt,
                    lake_state=model.lakes if bool(cfg.enable_dynamic_lakes) else None,
                    record=inland_rec,
                )
                if (
                    ((bool(cfg.enable_lulcc) and bool(cfg.enable_lulcc_irrigation)) or _se_lulcc)
                    and model.maml_land is not None
                    and getattr(model.maml_land, "f_irrig", None) is not None
                ):
                    from aoba.river_routing import apply_irrigation_withdrawal

                    apply_irrigation_withdrawal(
                        model.river,
                        sfc_sub.w_liq_soil,
                        sfc_sub.t_soil[0],
                        sfc_sub.w_root,
                        sfc_sub.bio.s_root_cap,
                        model.maml_land.f_irrig,
                        sfc_sub.surf_type,
                        mesh.area_cell,
                        nc, n_sub, dt,
                        w_ice_soil=sfc_sub.w_ice_soil,
                        t_soil=sfc_sub.t_soil,
                        t_irrig_k=torch.clamp(temp_sfc_in, min=C.T_FREEZE, max=303.15),
                        land_carbon=model.land_carbon,
                        record=inland_rec,
                        w_aquifer_sub=sfc_sub.w_aquifer_mm,
                        soil_sand=getattr(sfc_sub, "soil_sand", None),
                        soil_clay=getattr(sfc_sub, "soil_clay", None),
                    )

                if model.river is not None and bool(getattr(cfg, "enable_deep_groundwater_dams", False)):
                    from aoba.river_routing import (
                        classify_transboundary_water_scarcity,
                        ensure_deep_groundwater_dams_state,
                        step_deep_groundwater_and_dams,
                    )

                    ensure_deep_groundwater_dams_state(model.river, mesh.area_cell)
                    _se_nid = (
                        model.socioecon.nation_id.to(device=mesh.area_cell.device)
                        if (bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None)
                        else None
                    )
                    _gw_cap = None
                    _tb_rel = None
                    if _se_nid is not None and model.socioecon is not None and model.socioecon.n_nations > 0:
                        _nid_cl = torch.clamp(_se_nid, 0, model.socioecon.n_nations - 1)
                        _gw_cap = torch.tensor(model.socioecon.levers.groundwater_extract_cap, device=mesh.area_cell.device, dtype=mesh.area_cell.dtype)[_nid_cl]
                        _tb_rel = torch.tensor(model.socioecon.levers.transboundary_water_release_share, device=mesh.area_cell.device, dtype=mesh.area_cell.dtype)[_nid_cl]
                    _gw_doy = int(model.calendar.date_at(model.sim_time_sec).day_of_year) if hasattr(model.calendar.date_at(model.sim_time_sec), "day_of_year") else 180
                    step_deep_groundwater_and_dams(
                        model.river, mesh.area_cell, dt,
                        recharge_kgm2s=torch.clamp(
                            runoff_liq_cell
                            * _gw_recharge_frac
                            * (omf_lake_c if (bool(cfg.enable_dynamic_lakes) and model.lakes is not None) else 1.0),
                            min=0.0,
                        ),
                        nation_id=_se_nid,
                        gw_extract_cap_frac=_gw_cap,
                        transboundary_release_share=_tb_rel,
                        day_of_year=_gw_doy,
                    )
                    if _se_nid is not None and model.socioecon is not None and model.socioecon.n_nations > 0:
                        model.rad_cache["_tb_water_summary"] = classify_transboundary_water_scarcity(
                            model.river, _se_nid,
                            torch.zeros_like(model.river.discharge_m3s),
                            torch.clamp(runoff_liq_cell * mesh.area_cell * 1.0e-3, min=0.0),
                        )

            tau_x_ocn = _sub_to_cell(sfc_diag_sub.tau_x, nc, n_sub)
            tau_y_ocn = _sub_to_cell(sfc_diag_sub.tau_y, nc, n_sub)
            f_ice_ocn = _sub_to_cell(sfc_diag_sub.f_seaice, nc, n_sub)
            evap_ocn = _sub_to_cell(sfc_diag_sub.evap, nc, n_sub)
            precip_ocn = _sub_to_cell(rain_prev_sub + snow_prev_sub, nc, n_sub)
            sw_net_ocn = _sub_to_cell(sw_abs_ocn_sub, nc, n_sub)
            runoff_tot_ocn = runoff_tot_cell
            runoff_ice_ocn = runoff_ice_cell
            river_mouth_ocn = river_mouth_flux

            if has_indep_ocn:
                from aoba.ocean_coupler import apply_atm_surface_increments_to_ocn_sfc

                coupler = model.ocn_coupler
                dt_ml_atm = t1_cell_before - t_ml_pre_sfc
                dm_ice_atm = m_ice_cell_before - m_ice_pre_sfc
                dswe_ice_atm = swe_ice_cell_before - swe_ice_pre_sfc
                if not is_cross_cuda:
                    with _device_ctx(ocn_dev):
                        apply_atm_surface_increments_to_ocn_sfc(
                            coupler,
                            active_ocn_sfc,
                            dt_ml_atm,
                            dm_ice_atm,
                            dswe_ice_atm,
                            t_ml_atm_ref=t_ml_pre_sfc,
                            h_ml_atm=sfc.h_ocean_ml,
                            dt=dt,
                            tau_mag_atm=torch.hypot(tau_x_ocn, tau_y_ocn),
                        )

        if has_indep_ocn:
            from aoba.ocean_coupler import (
                apply_atm_surface_increments_to_ocn_sfc,
                atm_to_ocn_conservative_flux,
                atm_to_ocn_conservative_flux_batch,
                atm_to_ocn_intensive,
                atm_to_ocn_intensive_batch,
                ocn_to_atm_mean,
                ocn_to_atm_mean_batch,
            )

            coupler = model.ocn_coupler

        ocn_stride = max(int(getattr(cfg, "ocean_stride", 1)), 1)
        if ocn_stride > 1:
            acc = model.ocn_flux_accum
            cur_cnt = int(acc.get("count", 0))
            flux_bundle: dict[str, torch.Tensor | None] = {
                "tau_x": tau_x_ocn,
                "tau_y": tau_y_ocn,
                "f_ice": f_ice_ocn,
                "evap": evap_ocn,
                "precip": precip_ocn,
                "sw_net": sw_net_ocn,
                "runoff_tot": runoff_tot_ocn,
                "runoff_ice": runoff_ice_ocn,
                "river_mouth": river_mouth_ocn,
                "sw_par": sw_par_ocn,
                "u10": u10_ocn,
                "langmuir": langmuir_ocn,
            }
            if cur_cnt == 0:
                for fk, fv in flux_bundle.items():
                    acc[fk] = fv.clone() if fv is not None else None
            else:
                _acc_dsts: list[torch.Tensor] = []
                _acc_srcs: list[torch.Tensor] = []
                for fk, fv in flux_bundle.items():
                    if fv is not None:
                        prev_v = acc.get(fk)
                        if isinstance(prev_v, torch.Tensor):
                            _acc_dsts.append(prev_v)
                            _acc_srcs.append(fv)
                        else:
                            acc[fk] = fv.clone()
                if len(_acc_dsts) >= 2:
                    torch._foreach_add_(_acc_dsts, _acc_srcs)
                elif len(_acc_dsts) == 1:
                    _acc_dsts[0].add_(_acc_srcs[0])
            cur_cnt += 1
            acc["count"] = cur_cnt
            do_step_ogcm = cur_cnt >= ocn_stride
            if do_step_ogcm:
                inv_cnt = 1.0 / float(cur_cnt)
                _avg_keys: list[str] = []
                _avg_vals: list[torch.Tensor] = []
                for fk in (
                    "tau_x", "tau_y", "f_ice", "evap", "precip", "sw_net",
                    "runoff_tot", "runoff_ice", "river_mouth", "sw_par", "u10", "langmuir",
                ):
                    av = acc.get(fk)
                    if isinstance(av, torch.Tensor):
                        _avg_keys.append(fk)
                        _avg_vals.append(av)
                _scaled = torch._foreach_mul(_avg_vals, inv_cnt)
                _av_map = dict(zip(_avg_keys, _scaled))
                tau_x_ocn = _av_map["tau_x"]
                tau_y_ocn = _av_map["tau_y"]
                f_ice_ocn = _av_map["f_ice"]
                evap_ocn = _av_map["evap"]
                precip_ocn = _av_map["precip"]
                sw_net_ocn = _av_map["sw_net"]
                runoff_tot_ocn = _av_map["runoff_tot"]
                runoff_ice_ocn = _av_map["runoff_ice"]
                river_mouth_ocn = _av_map.get("river_mouth")
                sw_par_ocn = _av_map.get("sw_par")
                u10_ocn = _av_map.get("u10")
                langmuir_use = _av_map.get("langmuir")
                dt_ocn = dt * float(cur_cnt)
                acc.clear()
                acc["count"] = 0
            else:
                dt_ocn = dt
                langmuir_use = langmuir_ocn
        else:
            do_step_ogcm = True
            dt_ocn = dt
            langmuir_use = langmuir_ocn

        if is_cross_cuda and not do_step_ogcm:
            with _device_ctx(ocn_dev):
                apply_atm_surface_increments_to_ocn_sfc(
                    coupler,
                    active_ocn_sfc,
                    dt_ml_atm,
                    dm_ice_atm,
                    dswe_ice_atm,
                    t_ml_atm_ref=t_ml_pre_sfc,
                    h_ml_atm=sfc.h_ocean_ml,
                    dt=dt,
                    tau_mag_atm=torch.hypot(tau_x_ocn, tau_y_ocn),
                )

        if do_step_ogcm:
            maybe_reclaim_device_cache(atm_dev, threshold_frac=0.70)
            if ocn_dev != atm_dev:
                maybe_reclaim_device_cache(ocn_dev, threshold_frac=0.70)
            bgc_stride_val = max(int(getattr(cfg, "ocean_bgc_stride", 1)), 1)

            def _run_ogcm_and_sync(allow_ocn_cg: bool = True) -> None:
                nonlocal tau_x_ocn, tau_y_ocn, f_ice_ocn, evap_ocn, sw_net_ocn
                nonlocal sw_par_ocn, u10_ocn, precip_ocn, runoff_tot_ocn, runoff_ice_ocn, river_mouth_ocn
                nonlocal did_sync_sfc_sub
                if has_indep_ocn:
                    with _device_ctx(ocn_dev):
                        _tau_ocn = atm_to_ocn_intensive_batch(coupler, torch.stack([tau_x_ocn, tau_y_ocn], dim=0), linear_recon=True)
                        tau_x_ocn, tau_y_ocn = _tau_ocn[0], _tau_ocn[1]
                        _int_list = [f_ice_ocn, sw_net_ocn]
                        if sw_par_ocn is not None:
                            _int_list.append(sw_par_ocn)
                        if u10_ocn is not None:
                            _int_list.append(u10_ocn)
                        _int_ocn = atm_to_ocn_intensive_batch(coupler, torch.stack(_int_list, dim=0))
                        f_ice_ocn, sw_net_ocn = _int_ocn[0], _int_ocn[1]
                        _p_ocn_w = coupler.parent_ocn_and_wet if coupler.parent_ocn_and_wet is not None else (coupler.atm_ocn_mask.index_select(0, coupler.ocn_to_atm_idx) & coupler.ocn_wet_mask)
                        sw_net_ocn = torch.where(_p_ocn_w, sw_net_ocn, torch.zeros_like(sw_net_ocn))
                        _ii = 2
                        if sw_par_ocn is not None:
                            sw_par_ocn = _int_ocn[_ii]
                            _ii += 1
                        if u10_ocn is not None:
                            u10_ocn = _int_ocn[_ii]
                        evap_ocn, precip_ocn = atm_to_ocn_conservative_flux_batch(
                            coupler,
                            torch.stack([evap_ocn, precip_ocn], dim=0),
                            ocean_only_source=True,
                        ).unbind(dim=0)
                        runoff_tot_ocn, runoff_ice_ocn = atm_to_ocn_conservative_flux_batch(
                            coupler,
                            torch.stack([runoff_tot_ocn, runoff_ice_ocn], dim=0),
                            ocean_only_source=False,
                            non_negative=True,
                        ).unbind(dim=0)
                        if river_mouth_ocn is not None:
                            river_mouth_ocn = atm_to_ocn_conservative_flux(coupler, river_mouth_ocn, ocean_only_source=True, non_negative=True)
                        if getattr(sfc, "f_pond", None) is not None and sfc.f_pond is not None and getattr(active_ocn_sfc, "f_pond", None) is not None:
                            active_ocn_sfc.f_pond = atm_to_ocn_intensive(coupler, sfc.f_pond, ocean_only_source=True)

                with _device_ctx(ocn_dev):
                    step_ogcm_voronoi(
                        ogcm=model.ogcm,
                        sfc=active_ocn_sfc,
                        mesh=active_ocn_mesh,
                        tau_x_sfc=tau_x_ocn,
                        tau_y_sfc=tau_y_ocn,
                        f_seaice=f_ice_ocn,
                        evap_cell=evap_ocn,
                        precip_cell=precip_ocn,
                        runoff_total=runoff_tot_ocn,
                        runoff_glacier=runoff_ice_ocn,
                        dt=dt_ocn,
                        enable_seaice_drift=bool(cfg.enable_seaice_drift),
                        sw_net_ocn=sw_net_ocn,
                        sw_par_ocn=sw_par_ocn,
                        u10_ocn=u10_ocn,
                        co2_ppmv=model.current_co2_ppmv(),
                        river_mouth_flux=river_mouth_ocn,
                        enable_seaice_fct=bool(cfg.enable_seaice_fct_advection),
                        enable_fct_zstar=bool(cfg.enable_ogcm_fct_zstar),
                        enable_ws3_vertical_momentum=bool(cfg.enable_ogcm_ws3_vertical_momentum),
                        enable_scale_aware_gm=bool(cfg.enable_ogcm_scale_aware_gm),
                        enable_scale_aware_redi=bool(cfg.enable_ogcm_scale_aware_redi),
                        enable_submeso=bool(cfg.enable_ogcm_submeso),
                        enable_tidal_mixing=bool(cfg.enable_ogcm_tidal_mixing),
                        enable_o2_omz=bool(cfg.enable_ocean_o2_omz),
                        langmuir_fac=langmuir_use,
                        bgc_stride=bgc_stride_val,
                        allow_cuda_graph=allow_ocn_cg,
                        enable_marine_microbial_loop=bool(getattr(cfg, "enable_marine_microbial_loop", False)),
                        marine_microbe_quasi_steady=bool(getattr(cfg, "marine_microbe_quasi_steady", False)),
                        gm_fn10_gamma=float(getattr(cfg, "gm_fn10_gamma", 1.6)),
                        gm_eddy_tau_days=float(getattr(cfg, "gm_eddy_tau_days", 540.0)),
                    )
                    if getattr(model.ogcm, "seaice_evp", None) is not None and model.ogcm.seaice_evp is not None:
                        active_ocn_sfc.f_ice_prog = torch.clamp(model.ogcm.seaice_evp.a_cat.sum(dim=0), 0.0, 1.0)
                if has_indep_ocn:
                    ocn_fields = [
                        active_ocn_sfc.t_ocean_ml,
                        active_ocn_sfc.m_seaice,
                        active_ocn_sfc.swe_seaice,
                        active_ocn_sfc.h_ocean_ml,
                    ]
                    fb_fields = [sfc.t_ocean_ml, sfc.m_seaice, sfc.swe_seaice, sfc.h_ocean_ml]
                    sync_sal = (
                        getattr(active_ocn_sfc, "s_ocean_ml", None) is not None
                        and getattr(sfc, "s_ocean_ml", None) is not None
                    )
                    sync_pond = (
                        getattr(active_ocn_sfc, "f_pond", None) is not None
                        and getattr(sfc, "f_pond", None) is not None
                    )
                    sync_fice = getattr(active_ocn_sfc, "f_ice_prog", None) is not None
                    if sync_sal:
                        assert active_ocn_sfc.s_ocean_ml is not None and sfc.s_ocean_ml is not None
                        ocn_fields.append(active_ocn_sfc.s_ocean_ml)
                        fb_fields.append(sfc.s_ocean_ml)
                    if sync_pond:
                        assert active_ocn_sfc.f_pond is not None and sfc.f_pond is not None
                        ocn_fields.append(active_ocn_sfc.f_pond)
                        fb_fields.append(sfc.f_pond)
                    if sync_fice:
                        assert active_ocn_sfc.f_ice_prog is not None
                        ocn_fields.append(active_ocn_sfc.f_ice_prog)
                        fb_fields.append(
                            sfc.f_ice_prog
                            if getattr(sfc, "f_ice_prog", None) is not None and sfc.f_ice_prog is not None
                            else torch.clamp(torch.clamp(sfc.m_seaice, min=0.0) / MC_SEAICE_CRIT, 0.0, 1.0)
                        )
                    with _device_ctx(ocn_dev):
                        atm_mapped = ocn_to_atm_mean_batch(
                            model.ocn_coupler,
                            torch.stack(ocn_fields, dim=0),
                            fallback_atm=torch.stack(fb_fields, dim=0),
                        )
                    sfc.t_ocean_ml, sfc.m_seaice, sfc.swe_seaice, sfc.h_ocean_ml = (
                        atm_mapped[0], atm_mapped[1], atm_mapped[2], atm_mapped[3]
                    )
                    m_idx = 4
                    if sync_sal:
                        sfc.s_ocean_ml = atm_mapped[m_idx]
                        m_idx += 1
                    if sync_pond:
                        sfc.f_pond = atm_mapped[m_idx]
                        m_idx += 1
                    if sync_fice:
                        sfc.f_ice_prog = atm_mapped[m_idx]
                _sync_sfc_sub_from_ocean()
                did_sync_sfc_sub = True

            if is_cross_cuda:
                # Asynchronous cross-GPU 3D OGCM execution: batch atmosphere->ocean inputs into one
                # contiguous `[K, nc]` P2P transfer, execute OGCM + coupler on `ocn_dev` concurrently
                # with Host+CRM on `atm_dev`, and synchronize at post-dynamics join below.
                atm_stream = torch.cuda.current_stream(atm_dev)
                ocn_stream = model.rad_cache.get("_2gpu_ocn_stream")
                if ocn_stream is None:
                    ocn_stream = torch.cuda.Stream(device=ocn_dev)
                    model.rad_cache["_2gpu_ocn_stream"] = ocn_stream
                ev_in = model.rad_cache.get("_2gpu_ev_in")
                if ev_in is None:
                    ev_in = torch.cuda.Event()
                    model.rad_cache["_2gpu_ev_in"] = ev_in
                ev_ocn_calc = model.rad_cache.get("_2gpu_ev_out")
                if ev_ocn_calc is None:
                    ev_ocn_calc = torch.cuda.Event()
                    model.rad_cache["_2gpu_ev_out"] = ev_ocn_calc
                ev_ocn_read = model.rad_cache.get("_2gpu_ev_read")
                if ev_ocn_read is None:
                    ev_ocn_read = torch.cuda.Event()
                    model.rad_cache["_2gpu_ev_read"] = ev_ocn_read

                has_sw_par = sw_par_ocn is not None
                has_u10 = u10_ocn is not None
                has_river_m = river_mouth_ocn is not None
                has_f_pond = (
                    getattr(sfc, "f_pond", None) is not None
                    and sfc.f_pond is not None
                    and getattr(active_ocn_sfc, "f_pond", None) is not None
                )
                sync_sal = (
                    getattr(active_ocn_sfc, "s_ocean_ml", None) is not None
                    and getattr(sfc, "s_ocean_ml", None) is not None
                )
                sync_pond = has_f_pond

                sync_fice = getattr(model.ogcm, "seaice_evp", None) is not None
                in_rows = [
                    dt_ml_atm, dm_ice_atm, dswe_ice_atm, t_ml_pre_sfc, sfc.h_ocean_ml,
                    tau_x_ocn, tau_y_ocn, f_ice_ocn, evap_ocn, sw_net_ocn, precip_ocn, runoff_tot_ocn, runoff_ice_ocn,
                ]
                if has_sw_par:
                    assert sw_par_ocn is not None
                    in_rows.append(sw_par_ocn)
                if has_u10:
                    assert u10_ocn is not None
                    in_rows.append(u10_ocn)
                if has_river_m:
                    assert river_mouth_ocn is not None
                    in_rows.append(river_mouth_ocn)
                if has_f_pond:
                    assert sfc.f_pond is not None
                    in_rows.append(sfc.f_pond)
                in_atm = torch.stack(in_rows, dim=0).contiguous()
                ev_in.record(atm_stream)

                with _device_ctx(ocn_dev):
                    ocn_def_stream = torch.cuda.current_stream(ocn_dev)
                in_ocn = model.rad_cache.get("_2gpu_in_ocn")
                with _device_ctx(ocn_dev), torch.cuda.stream(ocn_stream):
                    ocn_stream.wait_event(ev_in)
                    ocn_stream.wait_stream(ocn_def_stream)
                    if in_ocn is None or tuple(in_ocn.shape) != tuple(in_atm.shape) or in_ocn.dtype != in_atm.dtype:
                        in_ocn = torch.empty(in_atm.shape, device=ocn_dev, dtype=in_atm.dtype)
                        model.rad_cache["_2gpu_in_ocn"] = in_ocn
                    in_ocn.copy_(in_atm, non_blocking=True)

                    apply_atm_surface_increments_to_ocn_sfc(
                        coupler,
                        active_ocn_sfc,
                        in_ocn[0],
                        in_ocn[1],
                        in_ocn[2],
                        t_ml_atm_ref=in_ocn[3],
                        h_ml_atm=in_ocn[4],
                        dt=dt,
                        tau_mag_atm=torch.hypot(in_ocn[5], in_ocn[6]),
                    )
                    _tau_ocn = atm_to_ocn_intensive_batch(coupler, torch.stack([in_ocn[5], in_ocn[6]], dim=0), linear_recon=True)
                    _tx_o, _ty_o = _tau_ocn[0], _tau_ocn[1]
                    r_idx = 13
                    _int_list_ocn = [in_ocn[7], in_ocn[9]]
                    if has_sw_par:
                        _int_list_ocn.append(in_ocn[r_idx])
                        r_idx += 1
                    if has_u10:
                        _int_list_ocn.append(in_ocn[r_idx])
                        r_idx += 1
                    _int_ocn = atm_to_ocn_intensive_batch(coupler, torch.stack(_int_list_ocn, dim=0))
                    _fi_o, _sw_o = _int_ocn[0], _int_ocn[1]
                    _p_ocn_w = coupler.parent_ocn_and_wet if coupler.parent_ocn_and_wet is not None else (coupler.atm_ocn_mask.index_select(0, coupler.ocn_to_atm_idx) & coupler.ocn_wet_mask)
                    _sw_o = torch.where(_p_ocn_w, _sw_o, torch.zeros_like(_sw_o))
                    _oi = 2
                    _par_o = _int_ocn[_oi] if has_sw_par else None
                    if has_sw_par:
                        _oi += 1
                    _u10_o = _int_ocn[_oi] if has_u10 else None
                    _ev_o, _pr_o = atm_to_ocn_conservative_flux_batch(
                        coupler,
                        torch.stack([in_ocn[8], in_ocn[10]], dim=0),
                        ocean_only_source=True,
                    ).unbind(dim=0)
                    _rt_o, _ri_o = atm_to_ocn_conservative_flux_batch(
                        coupler,
                        in_ocn[11:13],
                        ocean_only_source=False,
                        non_negative=True,
                    ).unbind(dim=0)
                    _rm_o = None
                    if has_river_m:
                        _rm_o = atm_to_ocn_conservative_flux(coupler, in_ocn[r_idx], ocean_only_source=True, non_negative=True)
                        r_idx += 1
                    if has_f_pond:
                        active_ocn_sfc.f_pond = atm_to_ocn_intensive(coupler, in_ocn[r_idx], ocean_only_source=True)
                        r_idx += 1

                    step_ogcm_voronoi(
                        ogcm=model.ogcm,
                        sfc=active_ocn_sfc,
                        mesh=active_ocn_mesh,
                        tau_x_sfc=_tx_o,
                        tau_y_sfc=_ty_o,
                        f_seaice=_fi_o,
                        evap_cell=_ev_o,
                        precip_cell=_pr_o,
                        runoff_total=_rt_o,
                        runoff_glacier=_ri_o,
                        dt=dt_ocn,
                        enable_seaice_drift=bool(cfg.enable_seaice_drift),
                        sw_net_ocn=_sw_o,
                        sw_par_ocn=_par_o,
                        u10_ocn=_u10_o,
                        co2_ppmv=model.current_co2_ppmv(),
                        river_mouth_flux=_rm_o,
                        enable_seaice_fct=bool(cfg.enable_seaice_fct_advection),
                        enable_fct_zstar=bool(cfg.enable_ogcm_fct_zstar),
                        enable_ws3_vertical_momentum=bool(cfg.enable_ogcm_ws3_vertical_momentum),
                        enable_scale_aware_gm=bool(cfg.enable_ogcm_scale_aware_gm),
                        enable_scale_aware_redi=bool(cfg.enable_ogcm_scale_aware_redi),
                        enable_submeso=bool(cfg.enable_ogcm_submeso),
                        enable_tidal_mixing=bool(cfg.enable_ogcm_tidal_mixing),
                        enable_o2_omz=bool(cfg.enable_ocean_o2_omz),
                        langmuir_fac=langmuir_use,
                        bgc_stride=bgc_stride_val,
                        enable_marine_microbial_loop=bool(getattr(cfg, "enable_marine_microbial_loop", False)),
                        marine_microbe_quasi_steady=bool(getattr(cfg, "marine_microbe_quasi_steady", False)),
                        gm_fn10_gamma=float(getattr(cfg, "gm_fn10_gamma", 1.6)),
                        gm_eddy_tau_days=float(getattr(cfg, "gm_eddy_tau_days", 540.0)),
                    )
                    if getattr(model.ogcm, "seaice_evp", None) is not None and model.ogcm.seaice_evp is not None:
                        active_ocn_sfc.f_ice_prog = torch.clamp(model.ogcm.seaice_evp.a_cat.sum(dim=0), 0.0, 1.0)
                    ocn_fields = [
                        active_ocn_sfc.t_ocean_ml,
                        active_ocn_sfc.m_seaice,
                        active_ocn_sfc.swe_seaice,
                        active_ocn_sfc.h_ocean_ml,
                    ]
                    if sync_sal:
                        assert active_ocn_sfc.s_ocean_ml is not None
                        ocn_fields.append(active_ocn_sfc.s_ocean_ml)
                    if sync_pond:
                        assert active_ocn_sfc.f_pond is not None
                        ocn_fields.append(active_ocn_sfc.f_pond)
                    if sync_fice and active_ocn_sfc.f_ice_prog is not None:
                        ocn_fields.append(active_ocn_sfc.f_ice_prog)
                    else:
                        sync_fice = False
                    out_ocn = ocn_to_atm_mean_batch(
                        coupler,
                        torch.stack(ocn_fields, dim=0),
                        fallback_atm=None,
                        out_device=ocn_dev,
                    ).contiguous()
                    ev_ocn_calc.record(ocn_stream)

                pending_2gpu_ocn = {
                    "ev_out": ev_ocn_calc,
                    "ev_read": ev_ocn_read,
                    "out_ocn": out_ocn,
                    "in_atm_ref": in_atm,
                    "ocn_dev": ocn_dev,
                    "sync_sal": sync_sal,
                    "sync_pond": sync_pond,
                    "sync_fice": sync_fice,
                }
                _defer_ocn_reclaim = True
            else:
                crm_w_act = (
                    bool(cfg.enable_crm_self_distill)
                    and (model.crm_distill is None or model.crm_distill.steps_seen <= int(cfg.crm_distill_warmup_steps) + 2)
                )
                rad_w_act = (
                    bool(cfg.enable_rad_self_distill)
                    and (model.rad_distill is None or model.rad_distill.steps_seen <= int(model.rad_distill.warmup_steps) + 1)
                )
                ossp_warmup_active = crm_w_act or rad_w_act
                min_stream_step = max(4, ocn_stride * bgc_stride_val) if ossp_warmup_active else 2
                _will_use_ocn_aux_stream = (
                    (not has_indep_ocn or ocn_dev == atm_dev)
                    and can_use_cuda_stream_overlap(atm_dev)
                )
                ocean_stream = (
                    get_cuda_aux_stream("ocean", atm_dev)
                    if (
                        _will_use_ocn_aux_stream
                        and model.step_count >= min_stream_step
                        and not ossp_warmup_active
                    )
                    else None
                )
                if ocean_stream is not None:
                    default_stream = torch.cuda.current_stream(atm_dev)
                    ocean_stream.wait_stream(default_stream)
                    _dev_idx_ocn = atm_dev.index if atm_dev.index is not None else 0
                    _seen_in_rec: set[int] = set()
                    _record_cuda_tensors_on_stream(
                        (
                            tau_x_ocn, tau_y_ocn, f_ice_ocn, evap_ocn, precip_ocn, sw_net_ocn,
                            runoff_tot_ocn, runoff_ice_ocn, river_mouth_ocn, sw_par_ocn, u10_ocn, langmuir_use,
                            t1_cell_before, m_ice_cell_before, swe_ice_cell_before, is_ocn_sub,
                            sfc, sfc_sub, active_ocn_sfc, model.ogcm,
                        ),
                        ocean_stream,
                        _seen_in_rec,
                    )
                    # Keep warmup-allocated OGCM/sea-ice workspace caches valid while `ocean_stream` executes
                    from aoba import kernels_physics as _kp_ocn
                    from aoba.kernels_ac_grid import _OGCM_BC_WS_CACHE
                    from aoba.ocean_ogcm import _OGCM_MOM_WS_CACHE

                    _ws_caches = (
                        _kp_ocn._EVP_WS_CACHE,
                        _kp_ocn._BT_WS_CACHE,
                        _kp_ocn._OGCM_FCT_WS_CACHE,
                        _kp_ocn._OGCM_GM_WS_CACHE,
                        _kp_ocn._ITD_ADV_WS_CACHE,
                        _kp_ocn._WAVE_SWELL_WS_CACHE,
                        _OGCM_BC_WS_CACHE,
                        _OGCM_MOM_WS_CACHE,
                    )
                    _ws_sig = (_dev_idx_ocn, tuple(len(c) for c in _ws_caches))
                    _cached_ws_t = model.rad_cache.get("_ocn_ws_stream_tensors")
                    if _cached_ws_t is None or _cached_ws_t[0] != _ws_sig:
                        _ws_rec_list: list[torch.Tensor] = []
                        _ws_seen: set[int] = set()

                        def _collect_cuda_t(node: Any) -> None:
                            nid = id(node)
                            if nid in _ws_seen or node is None:
                                return
                            if isinstance(node, torch.Tensor):
                                _ws_seen.add(nid)
                                if node.is_cuda:
                                    _ws_rec_list.append(node)
                                return
                            if isinstance(node, (tuple, list)):
                                _ws_seen.add(nid)
                                for item in node:
                                    _collect_cuda_t(item)
                                return
                            if isinstance(node, dict):
                                _ws_seen.add(nid)
                                for dk, dv in node.items():
                                    if dk != "_static_cache":
                                        _collect_cuda_t(dv)

                        for _ws_cache in _ws_caches:
                            for _wk, _wv in _ws_cache.items():
                                if isinstance(_wk, tuple) and len(_wk) >= 2 and _wk[0] == "cuda" and _wk[1] == _dev_idx_ocn:
                                    _collect_cuda_t(_wv)
                        _ws_tup = tuple(_ws_rec_list)
                        model.rad_cache["_ocn_ws_stream_tensors"] = (_ws_sig, _ws_tup)
                    else:
                        _ws_tup = _cached_ws_t[1]
                    for _wt in _ws_tup:
                        _wt.record_stream(ocean_stream)
                    with torch.cuda.stream(ocean_stream):
                        _run_ogcm_and_sync()
                    _record_cuda_tensors_on_stream(
                        (sfc, sfc_sub, active_ocn_sfc, model.ogcm),
                        default_stream,
                    )
                    pending_ocean_stream = ocean_stream
                else:
                    _run_ogcm_and_sync(allow_ocn_cg=not _will_use_ocn_aux_stream)
                model.rad_cache["_ogcm_step_gen"] = int(model.rad_cache.get("_ogcm_step_gen", 0)) + 1
                if pending_ocean_stream is None:
                    if bool(getattr(cfg, "enable_pico_icebergs", False)) and model.ogcm is not None:
                        from aoba.icebergs import add_calving_flux_to_icebergs, init_iceberg_state, step_icebergs

                        with _device_ctx(ocn_dev):
                            _ocn_m_ib = active_ocn_mesh
                            _wet0_ib = model.ogcm.wet_c[0]
                            if model.icebergs is None:
                                model.icebergs = init_iceberg_state(_ocn_m_ib.n_cells, device=ocn_dev, dtype=model.ogcm.temp.dtype)
                            if isinstance(ice_calve, torch.Tensor):
                                _ic_o = ice_calve.to(device=ocn_dev)
                                if has_indep_ocn and model.ocn_coupler is not None and int(_ic_o.shape[0]) != int(_ocn_m_ib.n_cells):
                                    from aoba.ocean_coupler import atm_to_ocn_conservative_flux

                                    _ic_o = atm_to_ocn_conservative_flux(model.ocn_coupler, _ic_o, ocean_only_source=True, non_negative=True)
                                add_calving_flux_to_icebergs(model.icebergs, _ic_o, _wet0_ib)
                            _uo_ib, _vo_ib = reconstruct_cell_winds(_ocn_m_ib, model.ogcm.u_edge * model.ogcm.wet_e.to(model.ogcm.u_edge.dtype))
                            _ua_ib = torch.zeros_like(_uo_ib[0])
                            _va_ib = torch.zeros_like(_vo_ib[0])
                            _fice_ib = torch.clamp(f_ice_ocn.to(device=ocn_dev), 0.0, 1.0) if int(f_ice_ocn.shape[0]) == _ocn_m_ib.n_cells else torch.zeros_like(_uo_ib[0])
                            step_icebergs(
                                model.icebergs, _ocn_m_ib, _wet0_ib,
                                t_ocn_sfc_k=model.ogcm.temp[0], s_ocn_sfc_psu=model.ogcm.sal[0],
                                u_ocn_x=_uo_ib[0], u_ocn_y=_vo_ib[0],
                                u_air_x=_ua_ib, u_air_y=_va_ib, f_seaice=_fice_ib, dt=dt_ocn,
                            )
                            _h0_ib = torch.clamp(model.ogcm.h_c[0], min=2.0)
                            _dm_ib = model.icebergs.fw_melt_kgm2s * dt_ocn * _wet0_ib.to(model.ogcm.temp.dtype)
                            _dt_ib = (model.icebergs.heat_melt_wm2 * dt_ocn / (C.RHO_SEAWATER * C.CP_SEAWATER * _h0_ib)) * _wet0_ib.to(model.ogcm.temp.dtype)
                            model.ogcm.temp[0], model.ogcm.t_comp[0] = _kahan_add(model.ogcm.temp[0], _dt_ib, model.ogcm.t_comp[0])
                            _ds_ib = -model.ogcm.sal[0] * (_dm_ib / (C.RHO_SEAWATER * _h0_ib + _dm_ib)) * _wet0_ib.to(model.ogcm.sal.dtype)
                            model.ogcm.sal[0], model.ogcm.s_comp[0] = _kahan_add(model.ogcm.sal[0], _ds_ib, model.ogcm.s_comp[0])
                            if model.icesheet is not None and not has_indep_ocn:
                                from aoba.icesheet import H_ICE_THRESHOLD_M, compute_pico_basal_melt

                                _shelf_m = (model.icesheet.z_bed < 0.0) & (model.icesheet.h_ice >= H_ICE_THRESHOLD_M)
                                if bool(_shelf_m.any().item()):
                                    _pico = compute_pico_basal_melt(
                                        model.icesheet.h_ice, model.icesheet.z_bed, mesh.area_cell, _shelf_m,
                                        model.ogcm.temp[-1], model.ogcm.sal[-1],
                                    )
                                    model.rad_cache["_pico_basal_melt_m_yr"] = _pico.basal_melt_m_yr
                    maybe_reclaim_device_cache(
                        atm_dev,
                        threshold_frac=0.68,
                        release_transient_ws=(model.rad_cache.get("_pending_async_teacher") is None),
                        ws_scope="all",
                    )
                    if ocn_dev != atm_dev:
                        maybe_reclaim_device_cache(ocn_dev, threshold_frac=0.68, release_transient_ws=True, ws_scope="ocean")
                else:
                    _defer_ocn_reclaim = True
    else:
        if bool(cfg.enable_river_routing):
            from aoba.river_routing import init_river_routing_state, step_river_routing_voronoi

            runoff_tot_cell = _sub_to_cell(sfc_diag_sub.runoff_total, nc, n_sub)
            runoff_ice_cell = _sub_to_cell(sfc_diag_sub.runoff_ice, nc, n_sub)
            if model.river is None:
                model.river = init_river_routing_state(mesh, device=runoff_tot_cell.device)
            lake_arg = model.lakes if (bool(cfg.enable_dynamic_lakes) and model.lakes is not None) else None
            step_river_routing_voronoi(
                model.river,
                torch.clamp(runoff_tot_cell - runoff_ice_cell, min=0.0),
                mesh.area_cell,
                dt,
                lake_state=lake_arg,
                record=inland_rec,
            )
            if (
                ((bool(cfg.enable_lulcc) and bool(cfg.enable_lulcc_irrigation)) or _se_lulcc)
                and model.maml_land is not None
                and getattr(model.maml_land, "f_irrig", None) is not None
            ):
                from aoba.river_routing import apply_irrigation_withdrawal

                apply_irrigation_withdrawal(
                    model.river,
                    sfc_sub.w_liq_soil,
                    sfc_sub.t_soil[0],
                    sfc_sub.w_root,
                    sfc_sub.bio.s_root_cap,
                    model.maml_land.f_irrig,
                    sfc_sub.surf_type,
                    mesh.area_cell,
                    nc, n_sub, dt,
                    w_ice_soil=sfc_sub.w_ice_soil,
                    t_soil=sfc_sub.t_soil,
                    t_irrig_k=torch.clamp(temp_sfc_in, min=C.T_FREEZE, max=303.15),
                    land_carbon=model.land_carbon,
                    record=inland_rec,
                    w_aquifer_sub=sfc_sub.w_aquifer_mm,
                    soil_sand=getattr(sfc_sub, "soil_sand", None),
                    soil_clay=getattr(sfc_sub, "soil_clay", None),
                )
        if str(cfg.ocean_mode).strip().lower() == "fixed_sst":
            _sst_fix_post = float(getattr(cfg, "planar_sst_k", 300.0))
            sfc.t_ocean_ml.fill_(_sst_fix_post)
            sfc.m_seaice.zero_()
            sfc.swe_seaice.zero_()
            sfc_sub.t_ocean_ml.fill_(_sst_fix_post)
            sfc_sub.m_seaice.zero_()
            sfc_sub.swe_seaice.zero_()
        elif str(cfg.ocean_mode).strip().lower() == "prescribed_sst":
            from aoba.ocean_prescribed import init_prescribed_ocean_state, step_prescribed_ocean

            if model.prescribed_ocean is None:
                model.prescribed_ocean = init_prescribed_ocean_state(
                    mesh,
                    amip_sst_path=str(getattr(cfg, "amip_sst_path", "")),
                    start_date=str(getattr(cfg, "start_date", "")),
                    device=sfc.t_ocean_ml.device,
                )
            step_prescribed_ocean(
                model.prescribed_ocean,
                sfc,
                decimal_year=model.calendar.decimal_year_at(model.sim_time_sec),
                sst_offset_k=float(getattr(cfg, "amip_sst_offset_k", 0.0)),
            )
        else:
            ice_calve = model.rad_cache.get("_ice_calve_kgm2s")
            runoff_ice_ekman = _sub_to_cell(sfc_diag_sub.runoff_ice, nc, n_sub)
            if bool(cfg.enable_dynamic_lakes) and model.lakes is not None:
                runoff_ice_ekman = runoff_ice_ekman * torch.clamp(1.0 - model.lakes.f_lake, min=0.0, max=1.0)
            if isinstance(ice_calve, torch.Tensor):
                runoff_ice_ekman = runoff_ice_ekman + ice_calve
            step_ekman_ocean_voronoi(
                ocn=model.ocn,
                sfc=sfc,
                mesh=mesh,
                tau_x_sfc=_sub_to_cell(sfc_diag_sub.tau_x, nc, n_sub),
                tau_y_sfc=_sub_to_cell(sfc_diag_sub.tau_y, nc, n_sub),
                f_seaice=_sub_to_cell(sfc_diag_sub.f_seaice, nc, n_sub),
                runoff_glacier=runoff_ice_ekman,
                dt=dt,
            )
    if str(cfg.ocean_mode).strip().lower() == "prescribed_sst":
        m_sub_prev = sfc_sub.m_seaice
        m_sub_new = _cell_to_sub(sfc.m_seaice, nc, n_sub)
        keep_sub = is_ocn_sub & (m_sub_prev > 1.0e-3) & (m_sub_new > 1.0e-3)
        sfc_sub.t_ocean_ml = torch.where(is_ocn_sub, _cell_to_sub(sfc.t_ocean_ml, nc, n_sub), sfc_sub.t_ocean_ml)
        sfc_sub.t_ocean_ml_comp = torch.where(is_ocn_sub, torch.zeros_like(sfc_sub.t_ocean_ml_comp), sfc_sub.t_ocean_ml_comp)
        sfc_sub.m_seaice = torch.where(is_ocn_sub, m_sub_new, sfc_sub.m_seaice)
        sfc_sub.t_seaice = torch.where(
            is_ocn_sub & (~keep_sub),
            torch.full_like(sfc_sub.t_seaice, float(C.T_FREEZE_OCEAN)),
            sfc_sub.t_seaice,
        )
        if getattr(sfc_sub, "t_seaice_layers", None) is not None and sfc_sub.t_seaice_layers is not None:
            sfc_sub.t_seaice_layers = torch.where(
                (is_ocn_sub & (~keep_sub)).unsqueeze(0),
                torch.full_like(sfc_sub.t_seaice_layers, float(C.T_FREEZE_OCEAN)),
                sfc_sub.t_seaice_layers,
            )
        if getattr(sfc_sub, "f_pond", None) is not None and sfc_sub.f_pond is not None:
            sfc_sub.f_pond = torch.where(
                is_ocn_sub & (~keep_sub),
                torch.zeros_like(sfc_sub.f_pond),
                sfc_sub.f_pond,
            )
        f_sub_prev = torch.clamp(torch.clamp(m_sub_prev, min=0.0) / max(float(MC_SEAICE_CRIT), 1.0), 0.0, 1.0)
        f_sub_new = torch.clamp(torch.clamp(m_sub_new, min=0.0) / max(float(MC_SEAICE_CRIT), 1.0), 0.0, 1.0)
        swe_sub_keep = sfc_sub.swe_seaice * torch.clamp(f_sub_new / torch.clamp(f_sub_prev, min=1.0e-4), max=1.0)
        swe_sub_init = _cell_to_sub(sfc.swe_seaice, nc, n_sub)
        sfc_sub.swe_seaice = torch.where(
            is_ocn_sub,
            torch.where(keep_sub, swe_sub_keep, torch.where(f_sub_new > 1.0e-3, swe_sub_init, torch.zeros_like(f_sub_new))),
            sfc_sub.swe_seaice,
        )
    elif str(cfg.ocean_mode).strip().lower() == "fixed_sst":
        _sst_fix_end = float(getattr(cfg, "planar_sst_k", 300.0))
        sfc.t_ocean_ml.fill_(_sst_fix_end)
        sfc.m_seaice.zero_()
        sfc.swe_seaice.zero_()
        sfc_sub.t_ocean_ml.fill_(_sst_fix_end)
        sfc_sub.m_seaice.zero_()
        sfc_sub.swe_seaice.zero_()
    elif str(cfg.ocean_mode).strip().lower() != "ogcm_3d":
        if pending_ocean_stream is None and not did_sync_sfc_sub:
            _sync_sfc_sub_from_ocean()

    # 5 & 6. Subgrid Orographic + Non-Orographic GWD, Host SCVT RK3-HEVI, Voronoi FCT,
    #        Smagorinsky, Mesospheric Molecular Diffusion, & Post-Dynamics Surface Stress
    dc_min = getattr(mesh, "_dc_edge_min_m", None)
    if dc_min is None:
        dc_min = float(mesh.dc_edge.min().item())
        setattr(mesh, "_dc_edge_min_m", dc_min)
    dx_host_m = getattr(mesh, "_dc_edge_mean_m", None)
    if dx_host_m is None:
        dx_host_m = float(mesh.dc_edge.mean().item()) if hasattr(mesh, "dc_edge") else float(cfg.crm_dx)
        setattr(mesh, "_dc_edge_mean_m", dx_host_m)
    r_planet_m = getattr(mesh, "_planet_radius_m", None)
    if r_planet_m is None:
        r_planet_m = math.sqrt(max(float(mesh.area_cell.detach().cpu().to(torch.float64).sum().item()), 1.0) / (4.0 * math.pi))
        setattr(mesh, "_planet_radius_m", r_planet_m)
    _du_crm_is_inc = False
    _do_sp_1d_cmt = (
        bool(getattr(cfg, "enable_conv_cmt", True))
        and not (int(cfg.crm_ny) > 1 and int(cfg.crm_nx) > 1)
        and not bool(cfg.enable_2d_crm_cmt)
    )
    _did_cg_ossp_post_tile = False
    _use_split_lt = False
    if bool(cfg.enable_superparam):
        # First-baroclinic moist gravity-wave adjustment scale L_gw = min(c_1 * tau_conv, 0.03 * R_p)
        # (c_1 = 50 m/s, tau_conv = 3600 s -> 180 km on Earth; Mapes, 1993; Bretherton & Smolarkiewicz, 1989)
        # smoothly modulated across host grid resolution by a Hallberg-style gray-zone partition
        # f_SP = 1 / (1 + (dx_host / (2 L_gw))^2). Applied strictly to divergent momentum (u_div);
        # scalar, vapor, theta_m, and cloud mixing remain at the native grid scale 0.25 * dx so
        # boundary-layer moisture is not dispersed horizontally out of tropical convergence zones.
        # Keep 2nd-order gray-zone divergence damping weak (~0.0085 / dt_dyn) so synoptic/ITCZ
        # convergence and equatorial Kelvin waves remain undamped, while shifting grid-scale
        # filtering to 4th-order hyper-divergence in scvt_dynamics/scvt_ac_grid.
        l_gw_m = min(50.0 * 3600.0, 0.03 * float(r_planet_m))
        f_sp_gray = 1.0 / (1.0 + (float(dx_host_m) / max(2.0 * l_gw_m, 1.0)) ** 2)
        sp_div_len_m = 1.0 * float(dx_host_m) * f_sp_gray
        sp_qv_len_m = 0.0
        sp_th_len_m = 0.0
        nu_div_sp = f_sp_gray * (dc_min * dc_min) / (max(dt, 1.0) * 6.0)
    else:
        sp_div_len_m = 0.0
        sp_qv_len_m = 0.0
        sp_th_len_m = 0.0
        nu_div_sp = 0.0
    from aoba.scvt_dynamics import resolve_rk3_stage_n_ac

    u_cfl_cap = 320.0 if float(cfg.z_top) >= 68000.0 else 160.0
    _use_cg_hdyn = can_use_cuda_graph(atmos.rho_d.device)
    _cad_u = 8
    _step_h_cnt = int(getattr(model, "step_count", 0))
    _u_samp = model.rad_cache.get("_u_max_hdyn_sample")
    _u_refreshed = False
    if (not is_in_cuda_graph_capture_or_prep(atmos.rho_d.device)) and (
        _u_samp is None or abs(_step_h_cnt - int(_u_samp[0])) >= _cad_u
    ):
        _u_now = float(atmos.u_edge.abs().max().item())
        if not math.isfinite(_u_now):
            _u_now = u_cfl_cap
        _u_samp = (_step_h_cnt, _u_now)
        model.rad_cache["_u_max_hdyn_sample"] = _u_samp
        _u_refreshed = True
    if _u_samp is not None:
        u_cfl_eff = min(u_cfl_cap, max(85.0, 1.15 * float(_u_samp[1])))
        dt_adv_host = min(900.0, 1.10 * dc_min / u_cfl_eff)
    else:
        u_cfl_ref = 140.0 if float(cfg.z_top) >= 68000.0 else 100.0
        dt_adv_host = min(900.0, 1.10 * dc_min / u_cfl_ref)
    if not bool(cfg.enable_superparam):
        # Vertical acoustic/buoyancy modes are implicit HEVI and RK3 vertical momentum advection is
        # locally CFL-bounded (`scvt_dynamics.py:906-930`); only throttle `dt_adv_host` when real
        # nonhydrostatic updrafts (`|w| > 1.5 m/s`) actually develop on storm-resolving grids.
        dz_trop_min = model.rad_cache.get("_dz_trop_min_m")
        if dz_trop_min is None:
            zc_c = vgrid.zeta_c.detach().cpu()
            dz_c_v = vgrid.dzeta_c.detach().cpu()
            trop_m = (zc_c >= 500.0) & (zc_c <= 18000.0)
            dz_trop_min = float((dz_c_v[trop_m].min() if bool(trop_m.any()) else dz_c_v.min()).item())
            model.rad_cache["_dz_trop_min_m"] = dz_trop_min
        if not _use_cg_hdyn:
            _step_w_cnt = int(getattr(model, "step_count", 0))
            _w_samp = model.rad_cache.get("_w_max_hdyn_sample")
            if _w_samp is None or abs(_step_w_cnt - int(_w_samp[0])) >= 2:
                _w_now = float(atmos.w.abs().max().item())
                if not math.isfinite(_w_now):
                    _w_now = 25.0
                _w_samp = (_step_w_cnt, _w_now)
                model.rad_cache["_w_max_hdyn_sample"] = _w_samp
            _w_eff = 1.30 * float(_w_samp[1])
            if _w_eff > 1.5:
                dt_adv_host = min(dt_adv_host, 0.75 * max(float(dz_trop_min), 10.0) / _w_eff)
        elif dc_min < 20000.0:
            dt_adv_host = min(dt_adv_host, 0.65 * max(float(dz_trop_min), 10.0) / 18.0)
    n_hdyn_min = max(cfg.n_host_dyn_substeps, int(math.ceil(dt / max(dt_adv_host, 1.0))))
    if n_hdyn_min >= 2:
        # Acoustic-aligned substep snapping eliminates fractional ceil(dtau / dt_ac_max) jumps at G7-G9.
        dt_ac_host_lim = resolve_scvt_dt_ac_max(mesh, atmos.z_w)
        best_nh = n_hdyn_min
        best_nh_cost = float("inf")
        ovh_hdyn = 12.5 if atmos_mode in ("a", "ac") else 3.5
        for nh_cand in range(n_hdyn_min, min(n_hdyn_min + 4, 24)):
            dt_c = dt / float(nh_cand)
            na0 = resolve_rk3_stage_n_ac(0, dt_c / 3.0, dt_ac_host_lim)
            na1 = resolve_rk3_stage_n_ac(1, 0.5 * dt_c, dt_ac_host_lim)
            na2 = resolve_rk3_stage_n_ac(2, dt_c, dt_ac_host_lim)
            c_tot = float(nh_cand) * (float(na0 + na1 + na2) + ovh_hdyn)
            if c_tot < best_nh_cost - 1.0e-6:
                best_nh_cost = c_tot
                best_nh = nh_cand
        n_hdyn = best_nh
    else:
        n_hdyn = n_hdyn_min
    def _fct_floor(dt_s: float, u_r: float) -> int:
        # 1.386 = 1.20 * (2 / sqrt(3)): exact regular-hexagon uniform-flow outflow factor x 1.20 margin
        return max(1, int(math.ceil(1.386 * abs(float(dt_s)) * float(u_r) / max(float(dc_min), 1.0))))

    _u_ref_full = 120.0 if float(cfg.z_top) >= 68000.0 else 85.0
    _u_ref_trop = 65.0
    if _use_cg_hdyn and not is_in_cuda_graph_capture_or_prep(atmos.rho_d.device):
        _hw_shape = (nz, nc, round(float(dt), 3))
        if model.rad_cache.get("_cg_hdyn_hw_shape") != _hw_shape:
            model.rad_cache["_cg_hdyn_hw_shape"] = _hw_shape
            for _hk in ("_cg_hw_nhdyn", "_cg_hw_nsub_full", "_cg_hw_nsub_trop", "_cg_hw_nsub_cfull", "_cg_hw_nsub_ctrop"):
                model.rad_cache.pop(_hk, None)
            if nc >= 4096:
                _nh_floor = max(cfg.n_host_dyn_substeps, int(math.ceil(dt / max(min(900.0, 1.10 * float(dc_min) / _u_ref_full), 1.0)))) if bool(cfg.enable_superparam) else 1
                model.rad_cache["_cg_hw_nhdyn"] = _nh_floor
                model.rad_cache["_cg_hw_nsub_full"] = _fct_floor(dt, _u_ref_full)
                model.rad_cache["_cg_hw_nsub_trop"] = _fct_floor(dt, _u_ref_trop) if nz > 1 else _fct_floor(dt, _u_ref_full)
        _prev_hw_nh = int(model.rad_cache.get("_cg_hw_nhdyn", 1))
        if int(n_hdyn) >= _prev_hw_nh:
            model.rad_cache["_cg_hw_nhdyn"] = int(n_hdyn)
            model.rad_cache["_cg_hw_nhdyn_low_cnt"] = 0
        else:
            _u_cfl_hys = min(u_cfl_cap, max(85.0, 1.10 * (u_cfl_eff if _u_samp is not None else u_cfl_ref)))
            _n_hdyn_hys = max(cfg.n_host_dyn_substeps, int(math.ceil(dt / max(min(900.0, 1.10 * dc_min / _u_cfl_hys), 1.0))))
            _low_cnt = int(model.rad_cache.get("_cg_hw_nhdyn_low_cnt", 0))
            if _u_refreshed:
                if _n_hdyn_hys < _prev_hw_nh:
                    _low_cnt += 1
                else:
                    _low_cnt = 0
            if _low_cnt >= 6:
                model.rad_cache["_cg_hw_nhdyn"] = int(n_hdyn)
                model.rad_cache["_cg_hw_nhdyn_low_cnt"] = 0
            else:
                model.rad_cache["_cg_hw_nhdyn_low_cnt"] = _low_cnt
                n_hdyn = _prev_hw_nh
    dt_hdyn = dt / float(n_hdyn)

    has_dust_adv = bool(cfg.enable_dust and (atmos.q_dust is not None or atmos.q_dust_fine is not None))
    if has_dust_adv and (atmos.q_dust_fine is None or atmos.q_dust_coarse is None):
        qd_base = torch.clamp(atmos.q_dust, min=0.0) if atmos.q_dust is not None else torch.zeros_like(atmos.q_n)
        atmos.q_dust_fine = qd_base * DUST_LEGACY_RESTART_FINE_FRAC
        atmos.q_dust_coarse = qd_base * (1.0 - DUST_LEGACY_RESTART_FINE_FRAC)
    has_aero_adv = bool((bool(cfg.enable_natural_aerosols) or bool(cfg.enable_anthro_aerosols)) and model.aerosols is not None)
    # Advected aerosol-state fields: the four species, then the optional 222Rn, 210Pb, SO2 and H2O2
    _aero_adv_names: tuple[str, ...] = (
        ("q_ss", "q_so4", "q_bc", "q_oc")
        + tuple(n for n in ("q_rn222", "q_pb210", "q_so2", "q_h2o2") if getattr(model.aerosols, n, None) is not None)
        if has_aero_adv else ()
    )
    n_aero_adv = len(_aero_adv_names)
    has_bc_phil_adv = bool(has_aero_adv and getattr(model.aerosols, "f_bc_phil", None) is not None)
    has_o3_adv = bool(str(cfg.o3_mode).strip().lower() == "prognostic" and model.ozone is not None)
    has_nox_adv = bool(model.meso_nox is not None)
    has_co2_adv = bool(
        str(cfg.co2_mode).strip().lower() == "prognostic"
        and bool(cfg.enable_co2_3d_transport)
        and model.prognostic_co2 is not None
        and model.prognostic_co2.co2_vmr is not None
    )
    has_iso_adv = bool(bool(cfg.enable_water_isotopes) and model.water_isotopes is not None)
    has_iso_qp_adv = has_iso_adv and model.water_isotopes.q_p_18o is not None and model.water_isotopes.q_p_hdo is not None
    _mp_h_fct = str(cfg.microphysics_scheme).strip().lower()
    if (not bool(cfg.enable_superparam)) and (_mp_h_fct in ("two_moment", "six_class_2m")) and (crm.n_c is None or crm.n_i is None):
        crm.n_c = torch.zeros_like(crm.q_c)
        crm.n_i = torch.zeros_like(crm.q_i)
    if (not bool(cfg.enable_superparam)) and (_mp_h_fct == "six_class_2m") and (crm.q_r is None or crm.q_s is None or crm.q_g is None):
        from aoba.microphysics_6class import init_six_class_hydrometeors
        init_six_class_hydrometeors(crm)
    has_gcrm_6c_adv = bool(
        (not bool(cfg.enable_superparam))
        and (_mp_h_fct == "six_class_2m")
        and (crm.q_r is not None and crm.q_s is not None and crm.q_g is not None)
        and (crm.n_r is not None and crm.n_s is not None and crm.n_g is not None)
    )
    has_gcrm_2m_adv = bool(
        (not bool(cfg.enable_superparam))
        and (_mp_h_fct in ("two_moment", "six_class_2m"))
        and (crm.n_c is not None and crm.n_i is not None)
    )
    do_mol_diff = float(cfg.z_top) >= 68000.0
    k_mol_s = 0
    if do_mol_diff:
        k_mol_s_c = model.rad_cache.get("_k_mol_start")
        if k_mol_s_c is None:
            zc_cpu = vgrid.zeta_c.detach().cpu()
            idx_m = torch.nonzero(zc_cpu >= 40000.0, as_tuple=False)
            k_mol_s_c = max(int(idx_m[0].item()) - 1, 0) if int(idx_m.numel()) > 0 else 0
            model.rad_cache["_k_mol_start"] = k_mol_s_c
        k_mol_s = int(k_mol_s_c)

    k_top_crm_sp: int | None = model.rad_cache.get("_k_top_crm_sp")
    if k_top_crm_sp is None and "_k_top_crm_sp" not in model.rad_cache:
        if bool(cfg.enable_superparam) and float(vgrid.z_top) > 36000.0:
            zw_cpu = vgrid.zeta_w.detach().cpu()
            idx_lid = torch.nonzero(zw_cpu >= 28000.0, as_tuple=False)
            k_cand = int(idx_lid[0].item()) if int(idx_lid.numel()) > 0 else nz
            k_top_crm_sp = k_cand if 24 <= k_cand < nz else None
        else:
            k_top_crm_sp = None
        model.rad_cache["_k_top_crm_sp"] = k_top_crm_sp
    if model.crm_distill is not None:
        model.crm_distill.k_top_crm = k_top_crm_sp
    has_sp_gw = bool(cfg.enable_superparam and cfg.enable_nonoro_gwd and (k_top_crm_sp is not None))

    k_trop_adv: int = model.rad_cache.get("_k_trop_adv", -1)
    if k_trop_adv < 0:
        if float(vgrid.z_top) > 40000.0:
            zw_cpu_adv = vgrid.zeta_w.detach().cpu()
            idx_tr = torch.nonzero(zw_cpu_adv >= 30000.0, as_tuple=False)
            k_cand_tr = int(idx_tr[0].item()) if int(idx_tr.numel()) > 0 else nz
            k_trop_adv = k_cand_tr if 16 <= k_cand_tr <= (nz - 8) else nz
        else:
            k_trop_adv = nz
        model.rad_cache["_k_trop_adv"] = k_trop_adv

    _has_passive_chem = bool(has_dust_adv or has_aero_adv or has_o3_adv or has_nox_adv)
    _chem_stride = max(int(getattr(cfg, "chem_fct_stride", 1)), 1)
    if (
        (not _has_passive_chem)
        or (_chem_stride <= 1)
        or is_in_cuda_graph_capture_or_prep(atmos.rho_d.device)
    ):
        chem_phase = 0
        k_eff = 1
        model.rad_cache["_chem_k_acc"] = 0
        model.rad_cache["_chem_last_step"] = int(model.step_count)
    else:
        _k_prev = (
            int(model.rad_cache.get("_chem_k_acc", 0))
            if (model.step_count > 0 and model.rad_cache.get("_chem_last_step", -1) == model.step_count - 1)
            else 0
        )
        if _k_prev <= 0:
            chem_phase = 1
            k_eff = 1
        elif (_k_prev + 1) < _chem_stride:
            chem_phase = 2
            k_eff = _k_prev + 1
        else:
            chem_phase = 3
            k_eff = _k_prev + 1
        _chem_buf_key = (atmos.rho_d.device, atmos.rho_d.dtype, nz, nc, int(mesh.n_edges))
        _chem_ws_pre = model.rad_cache.get("_chem_subcycle_bufs")
        if chem_phase in (2, 3) and (_chem_ws_pre is None or _chem_ws_pre.get("key") != _chem_buf_key):
            chem_phase = 1
            k_eff = 1

    _adv_idx_key = (
        has_dust_adv, has_aero_adv, has_bc_phil_adv, has_o3_adv, has_nox_adv,
        has_co2_adv, has_iso_adv, has_iso_qp_adv, has_gcrm_6c_adv, has_gcrm_2m_adv, n_aero_adv,
    )
    _adv_part_cached = model.rad_cache.get("_adv_trop_part_cache")
    if _adv_part_cached is None or _adv_part_cached[0] != _adv_idx_key:
        _trop_s = {1, 2, 3}
        _passive_s: set[int] = set()
        _iq_s = 4
        if has_dust_adv:
            _trop_s.update((_iq_s, _iq_s + 1))
            _passive_s.update((_iq_s, _iq_s + 1))
            _iq_s += 2
        if has_aero_adv:
            _passive_s.update(range(_iq_s, _iq_s + n_aero_adv))
            _iq_s += n_aero_adv
        if has_bc_phil_adv:
            _passive_s.add(_iq_s)
            _iq_s += 1
        if has_o3_adv:
            _passive_s.add(_iq_s)
            _iq_s += 1
        if has_nox_adv:
            _passive_s.add(_iq_s)
            _iq_s += 1
        if has_co2_adv:
            _iq_s += 1
        if has_iso_qp_adv:  # must see the same levels and limiter as `q_p`
            _trop_s.update((_iq_s, _iq_s + 1))
            _iq_s += 2
        if has_iso_adv:
            _iq_s += 3
        if has_gcrm_6c_adv:
            _trop_s.update(range(_iq_s, _iq_s + 6))
            _iq_s += 6
        if has_gcrm_2m_adv:
            _trop_s.update((_iq_s, _iq_s + 1))
            _iq_s += 2
        _full_adv_idx = tuple(i for i in range(_iq_s) if i not in _trop_s)
        _trop_adv_idx = tuple(i for i in range(_iq_s) if i in _trop_s)
        _act_full_idx = tuple(i for i in range(_iq_s) if (i not in _trop_s and i not in _passive_s))
        _act_trop_idx = tuple(i for i in range(_iq_s) if (i in _trop_s and i not in _passive_s))
        _pass_full_idx = tuple(i for i in range(_iq_s) if (i not in _trop_s and i in _passive_s))
        _pass_trop_idx = tuple(i for i in range(_iq_s) if (i in _trop_s and i in _passive_s))
        model.rad_cache["_adv_trop_part_cache"] = (
            _adv_idx_key, _full_adv_idx, _trop_adv_idx,
            _act_full_idx, _act_trop_idx, _pass_full_idx, _pass_trop_idx,
        )
    else:
        (
            _, _full_adv_idx, _trop_adv_idx,
            _act_full_idx, _act_trop_idx, _pass_full_idx, _pass_trop_idx,
        ) = _adv_part_cached

    resolve_scvt_dt_ac_max(mesh, atmos.z_w)
    _nsub_adv_full = _compute_fct_horiz_nsub_from_u(
        mesh, atmos.u_edge, dt, cache_dict=model.rad_cache, cache_key="_nsub_fct_full",
    )
    _nsub_adv_trop = (
        _compute_fct_horiz_nsub_from_u(
            mesh, atmos.u_edge[:k_trop_adv], dt, cache_dict=model.rad_cache, cache_key="_nsub_fct_trop",
        )
        if k_trop_adv < nz
        else _nsub_adv_full
    )
    if chem_phase == 3:
        _dt_chem = float(k_eff) * float(dt)
        _nsub_chem_full = (
            _compute_fct_horiz_nsub_from_u(
                mesh, atmos.u_edge, _dt_chem, cache_dict=model.rad_cache, cache_key="_nsub_fct_chem_full",
            )
            if _pass_full_idx
            else 1
        )
        _nsub_chem_trop = (
            _compute_fct_horiz_nsub_from_u(
                mesh,
                (atmos.u_edge[:k_trop_adv] if k_trop_adv < nz else atmos.u_edge),
                _dt_chem,
                cache_dict=model.rad_cache,
                cache_key="_nsub_fct_chem_trop",
            )
            if _pass_trop_idx
            else 1
        )
    else:
        _dt_chem = float(dt)
        _nsub_chem_full = 1
        _nsub_chem_trop = 1
    def _hyst_hw_nsub(key: str, val: int, floor_val: int) -> int:
        prev_v = int(model.rad_cache.get(key, floor_val))
        lc_key = f"{key}_low_cnt"
        if int(val) >= prev_v:
            model.rad_cache[key] = int(val)
            model.rad_cache[lc_key] = 0
            return int(val)
        low_cnt = int(model.rad_cache.get(lc_key, 0))
        if _u_refreshed:
            low_cnt += 1
        if low_cnt >= 6:
            model.rad_cache[key] = int(val)
            model.rad_cache[lc_key] = 0
            return int(val)
        model.rad_cache[lc_key] = low_cnt
        return prev_v

    if _use_cg_hdyn and not is_in_cuda_graph_capture_or_prep(atmos.rho_d.device):
        _nsub_adv_full = _hyst_hw_nsub("_cg_hw_nsub_full", int(_nsub_adv_full), 1)
        _nsub_adv_trop = _hyst_hw_nsub("_cg_hw_nsub_trop", int(_nsub_adv_trop), 1)
        if chem_phase == 3:
            _cfull_def = _fct_floor(_dt_chem, _u_ref_full) if (_pass_full_idx and nc >= 4096) else 1
            _ctrop_def = _fct_floor(_dt_chem, _u_ref_trop) if (_pass_trop_idx and nc >= 4096) else 1
            _nsub_chem_full = _hyst_hw_nsub("_cg_hw_nsub_cfull", int(_nsub_chem_full), _cfull_def)
            _nsub_chem_trop = _hyst_hw_nsub("_cg_hw_nsub_ctrop", int(_nsub_chem_trop), _ctrop_def)
    _want_ac_rms = bool(compute_diagnostics)
    has_u_xyz = atmos_mode in ("a", "ac")
    has_ac_rms = atmos_mode == "ac"

    def _run_host_dyn_gwd_fct_block(inp: list[torch.Tensor]) -> list[torch.Tensor]:
        at_s = copy.copy(atmos)
        at_s.grid_mode = atmos_mode
        at_s.rho_d = inp[0]
        _hdyn_dev = at_s.rho_d.device
        _gwd_ke_fn = maybe_cuda_compile(_host_gwd_ke_heating_pure, device=_hdyn_dev)
        _post_fct_moist_fn = maybe_cuda_compile(_host_post_fct_moist_pure, device=_hdyn_dev)
        _post_fct_6c_fn = maybe_cuda_compile(_host_post_fct_6c_pure, device=_hdyn_dev)
        _dyn_tend_drag_fn = maybe_cuda_compile(_host_dyn_tend_and_drag_pure, device=_hdyn_dev)
        at_s.theta_m = inp[1]
        at_s.u_edge = inp[2]
        at_s.w = inp[3]
        at_s.q_n = inp[4]
        at_s.q_p = inp[5]
        at_s.q_c = inp[6]
        at_s.q_i = inp[7]
        at_s.q_v = inp[8]
        q_conv_i = inp[9]
        u_s0_i, v_s0_i, u_o_i, v_o_i, tx_i, ty_i = inp[10], inp[11], inp[12], inp[13], inp[14], inp[15]
        if chem_phase in (2, 3):
            chem_m_start_i, chem_uh_acc_i, chem_om_acc_i = inp[-3:]
            inp_wo_chem = inp[:-3]
        else:
            chem_m_start_i = chem_uh_acc_i = chem_om_acc_i = None
            inp_wo_chem = inp
        if has_u_xyz:
            at_s.u_xyz = inp_wo_chem[-1]
            inp_core = inp_wo_chem[:-1]
        else:
            at_s.u_xyz = None
            inp_core = inp_wo_chem
        opt_in = inp_core[16:-3] if has_sp_gw else inp_core[16:]
        gw_tx_i = inp_core[-3] if has_sp_gw else None
        gw_ty_i = inp_core[-2] if has_sp_gw else None
        gw_mask_i = inp_core[-1] if has_sp_gw else None

        z_rel_cg = at_s.z_c - at_s.z_w[0:1]
        u_c, v_c = get_atmos_cell_winds(mesh, at_s)
        _oro_on = bool(getattr(cfg, "enable_oro_gwd", True))
        _ngwd_on = bool(cfg.enable_nonoro_gwd)
        theta_v_gwd: torch.Tensor | None = None
        if (_oro_on or _ngwd_on) and at_s.q_v is not None:
            p_gwd, ex_gwd, theta_v_gwd = diagnose_pressure_exner_thetav(
                at_s.rho_d, at_s.theta_m, at_s.q_v, at_s.q_c, at_s.q_i,
            )
        else:
            p_gwd, ex_gwd, _ = diagnose_pressure_temperature(at_s.rho_d, at_s.theta_m, at_s.q_v)
        if _oro_on:
            du_og, dv_og = compute_orographic_drag_lott_miller(
                rho_d=at_s.rho_d, u_cell=u_c, v_cell=v_c, theta_m=at_s.theta_m,
                z_rel_c=z_rel_cg, dz_c=at_s.dz_c, sigma_topo=mesh.sigma_topo,
                slope_topo=mesh.slope_topo, aniso_topo=mesh.aniso_topo, angle_topo=mesh.angle_topo, dt=dt,
                q_v=at_s.q_v, q_c=at_s.q_c, q_i=at_s.q_i, dx_m=dx_host_m, theta_v=theta_v_gwd,
            )
        else:
            du_og = torch.zeros_like(u_c)
            dv_og = torch.zeros_like(v_c)
        if _ngwd_on:
            du_ng, dv_ng = compute_nonorographic_gwd(
                mesh=mesh, rho_d=at_s.rho_d, pres_c=p_gwd, u_cell=u_c, v_cell=v_c,
                theta_m=at_s.theta_m, z_rel_c=z_rel_cg, dz_c=at_s.dz_c, q_conv_c=q_conv_i, dt=dt,
                q_v=at_s.q_v, q_c=at_s.q_c, q_i=at_s.q_i,
                sp_gw_tau_x=gw_tx_i, sp_gw_tau_y=gw_ty_i, k_sp_lid=k_top_crm_sp,
                sp_gw_mask=gw_mask_i, theta_v=theta_v_gwd,
            )
            du_tot = du_og + du_ng
            dv_tot = dv_og + dv_ng
        else:
            du_ng = torch.zeros_like(du_og)
            dv_ng = torch.zeros_like(dv_og)
            du_tot, dv_tot = du_og, dv_og
        du_edge_g = project_cell_vectors_to_edges(mesh, du_tot, dv_tot)
        du_xyz_g = cell_winds_to_xyz(mesh, du_tot, dv_tot) if has_u_xyz else None
        if bool(cfg.enable_oro_gwd) and (not bool(getattr(mesh, "is_planar", False))) and (theta_v_gwd is not None):
            from aoba.orography import compute_cross_ridge_edge_barrier

            z_rel_bar = at_s.z_c - at_s.z_w[0:1]
            du_bar_edge = compute_cross_ridge_edge_barrier(
                mesh, at_s.rho_d, at_s.u_edge, theta_v_gwd, z_rel_bar, at_s.dz_c, dt,
            )
            du_edge_g = du_edge_g + du_bar_edge
            du_bar_c, dv_bar_c = reconstruct_cell_winds(mesh, du_bar_edge)
            if has_u_xyz and du_xyz_g is not None:
                du_xyz_g = du_xyz_g + cell_winds_to_xyz(mesh, du_bar_c, dv_bar_c)
            du_tot = du_tot + du_bar_c
            dv_tot = dv_tot + dv_bar_c

        thm_pre = inp[1]
        qn_pre = inp[4]
        qp_pre = inp[5]
        # Exact discrete kinetic-energy frictional dissipation heating from OGWD + NGWD
        # (Boville & Bretherton, 2003, J. Climate, 16, 3877-3887, Eq. 5; Shaw & Shepherd, 2007):
        at_s.theta_m = _gwd_ke_fn(at_s.theta_m, at_s.q_v, u_c, v_c, du_tot, dv_tot, ex_gwd, dt)
        m_old_h = at_s.rho_d * at_s.dz_c
        uh_acc = torch.zeros_like(at_s.u_edge)
        om_acc = torch.zeros_like(at_s.w)
        if has_ac_rms:
            at_s.ac_diff_rms_t = torch.zeros((), device=at_s.rho_d.device, dtype=at_s.rho_d.dtype)
        for _ in range(n_hdyn):
            if atmos_mode == "c":
                uh_e, om_z = step_scvt_rk3_hevi(
                    state=at_s, mesh=mesh, vgrid=vgrid, dt_dyn=dt_hdyn, du_phys_edge=du_edge_g,
                    nu_div_floor=nu_div_sp,
                )
            else:
                uh_e, om_z = step_scvt_rk3_hevi(
                    state=at_s,
                    mesh=mesh,
                    vgrid=vgrid,
                    dt_dyn=dt_hdyn,
                    du_phys_edge=du_edge_g,
                    du_phys_xyz=du_xyz_g,
                    grid_mode=atmos_mode,
                    nu_div_floor=nu_div_sp,
                    du_phys_xyz_is_tangent=True,
                    compute_rms=_want_ac_rms,
                )
            uh_acc = uh_acc + uh_e
            om_acc = om_acc + om_z

        inv_nh = 1.0 / float(n_hdyn)
        m_new_h = at_s.rho_d * at_s.dz_c
        uh_bar = uh_acc * inv_nh
        om_bar = om_acc * inv_nh

        adv_l = [at_s.q_n, at_s.q_p, at_s.q_c, at_s.q_i] + list(opt_in)
        _cg_cap_fct = is_in_cuda_graph_capture_or_prep(at_s.q_n.device)
        _ws_attr = f"_fct_pack_ws_p{chem_phase}"
        _fct_ws = getattr(atmos, _ws_attr, None) if not _cg_cap_fct else None
        _nc_h = int(at_s.q_n.shape[1])

        def _advect_split_set(
            f_idx: tuple[int, ...],
            t_idx: tuple[int, ...],
            m_o: torch.Tensor,
            m_n: torch.Tensor,
            u_f: torch.Tensor,
            w_f: torch.Tensor,
            dt_f: float,
            ns_full: int,
            ns_trop: int,
            ws_tag: str,
            q_scale: torch.Tensor | None = None,
        ) -> None:
            nonlocal _fct_ws
            if _fct_ws is None or _fct_ws.get("key") != (at_s.q_n.device, at_s.q_n.dtype, nz, _nc_h, len(adv_l), k_trop_adv):
                _fct_ws = {"key": (at_s.q_n.device, at_s.q_n.dtype, nz, _nc_h, len(adv_l), k_trop_adv)}
                if not _cg_cap_fct:
                    setattr(atmos, _ws_attr, _fct_ws)

            def _get_buf(name: str, shape: tuple[int, ...], zero: bool = False) -> torch.Tensor:
                b = _fct_ws.get(name)
                if b is None or tuple(b.shape) != shape or b.device != at_s.q_n.device or b.dtype != at_s.q_n.dtype:
                    b = torch.zeros(shape, device=at_s.q_n.device, dtype=at_s.q_n.dtype) if zero else torch.empty(
                        shape, device=at_s.q_n.device, dtype=at_s.q_n.dtype
                    )
                    _fct_ws[name] = b
                return b

            def _copy_in(dst: torch.Tensor, src: torch.Tensor) -> None:
                if q_scale is not None:
                    torch.mul(src, q_scale, out=dst)
                else:
                    dst.copy_(src)

            if k_trop_adv < nz:
                if f_idx:
                    q_f_in = _get_buf(f"{ws_tag}_full_in", (len(f_idx), nz, _nc_h))
                    for pos, orig_i in enumerate(f_idx):
                        _copy_in(q_f_in[pos], adv_l[orig_i])
                    q_f_out = fct_advect_scvt_batch(mesh, q_f_in, m_o, m_n, u_f, w_f, dt_f, _n_sub=ns_full)
                    for pos, orig_i in enumerate(f_idx):
                        q_adv[orig_i] = q_f_out[pos]
                if t_idx:
                    om_tr = _get_buf(f"{ws_tag}_om_tr", (k_trop_adv + 1, _nc_h), zero=True)
                    om_tr[:k_trop_adv].copy_(w_f[:k_trop_adv])
                    q_t_in = _get_buf(f"{ws_tag}_trop_in", (len(t_idx), k_trop_adv, _nc_h))
                    q_t_hi = _get_buf(f"{ws_tag}_trop_hi", (len(t_idx), nz - k_trop_adv, _nc_h))
                    m_rat_hi = m_o[k_trop_adv:] / torch.clamp(m_n[k_trop_adv:], min=1.0e-5)
                    for pos, orig_i in enumerate(t_idx):
                        src_hi = adv_l[orig_i][k_trop_adv:]
                        if q_scale is not None:
                            torch.mul(adv_l[orig_i][:k_trop_adv], q_scale[:k_trop_adv], out=q_t_in[pos])
                            q_t_hi[pos].copy_(src_hi * q_scale[k_trop_adv:] * m_rat_hi)
                        else:
                            q_t_in[pos].copy_(adv_l[orig_i][:k_trop_adv])
                            torch.mul(src_hi, m_rat_hi, out=q_t_hi[pos])
                    q_t_lo = fct_advect_scvt_batch(
                        mesh, q_t_in, m_o[:k_trop_adv], m_n[:k_trop_adv], u_f[:k_trop_adv], om_tr, dt_f, _n_sub=ns_trop,
                    )
                    for pos, orig_i in enumerate(t_idx):
                        q_adv[orig_i] = torch.cat((q_t_lo[pos], q_t_hi[pos]), dim=0)
            else:
                comb_idx = tuple(i for i in range(len(adv_l)) if (i in f_idx or i in t_idx))
                if comb_idx:
                    q_c_in = _get_buf(f"{ws_tag}_all_in", (len(comb_idx), nz, _nc_h))
                    for pos, orig_i in enumerate(comb_idx):
                        _copy_in(q_c_in[pos], adv_l[orig_i])
                    q_c_out = fct_advect_scvt_batch(mesh, q_c_in, m_o, m_n, u_f, w_f, dt_f, _n_sub=ns_full)
                    for pos, orig_i in enumerate(comb_idx):
                        q_adv[orig_i] = q_c_out[pos]

        q_adv = [adv_l[0]] * len(adv_l)
        if chem_phase == 0:
            _advect_split_set(
                _full_adv_idx, _trop_adv_idx, m_old_h, m_new_h, uh_bar, om_bar, dt,
                _nsub_adv_full, _nsub_adv_trop, "all",
            )
        else:
            _advect_split_set(
                _act_full_idx, _act_trop_idx, m_old_h, m_new_h, uh_bar, om_bar, dt,
                _nsub_adv_full, _nsub_adv_trop, "act",
            )
            if chem_phase in (1, 2):
                m_rat_skip = m_old_h / torch.clamp(m_new_h, min=1.0e-8)
                for orig_i in (_pass_full_idx + _pass_trop_idx):
                    q_adv[orig_i] = adv_l[orig_i] * m_rat_skip
            else:
                assert chem_m_start_i is not None and chem_uh_acc_i is not None and chem_om_acc_i is not None
                inv_k_eff = 1.0 / float(k_eff)
                uh_chem = (chem_uh_acc_i + uh_bar) * inv_k_eff
                om_chem = (chem_om_acc_i + om_bar) * inv_k_eff
                rebase_ratio = m_old_h / torch.clamp(chem_m_start_i, min=1.0e-8)
                _advect_split_set(
                    _pass_full_idx, _pass_trop_idx, chem_m_start_i, m_new_h, uh_chem, om_chem,
                    float(k_eff) * dt, _nsub_chem_full, _nsub_chem_trop, "pass", q_scale=rebase_ratio,
                )
        at_s.q_n = q_adv[0]
        at_s.q_p = q_adv[1]
        _n_tail_gcrm = (6 if has_gcrm_6c_adv else 0) + (2 if has_gcrm_2m_adv else 0)
        _ex_in_smag = [q_adv[2], q_adv[3], at_s.q_p] + (q_adv[-_n_tail_gcrm:] if _n_tail_gcrm > 0 else [])
        if has_iso_adv:
            # Heavy water and its companion light water see the same eddy mixing as q_n
            _iq_iso = 4 + len(opt_in) - _n_tail_gcrm - 3
            q_adv[_iq_iso : _iq_iso + 3] = mix_scalars_like_qn(
                at_s, mesh, dt, q_adv[_iq_iso : _iq_iso + 3],
                sp_div_len_m=sp_div_len_m, sp_qv_len_m=sp_qv_len_m, sp_th_len_m=sp_th_len_m,
            )
            _iso_prev = opt_in[_iq_iso - 4 : _iq_iso - 1]
            _iso_lim = limit_tracer_ratio_caas(
                mesh, torch.stack(q_adv[_iq_iso : _iq_iso + 2], dim=0), q_adv[_iq_iso + 2],
                torch.stack(list(_iso_prev[:2]), dim=0), _iso_prev[2], m_new_h,
            )
            q_adv[_iq_iso], q_adv[_iq_iso + 1] = _iso_lim[0], _iso_lim[1]
            if has_iso_qp_adv:
                # Isotopes of suspended precipitation: same transport, ratio bounds and eddy mixing as `q_p` itself.
                # `q_p` is sparse; what its column cannot take up within the bounds goes to the column's vapor and cloud
                _iso_n = torch.stack(q_adv[_iq_iso : _iq_iso + 2], dim=0)
                _qp_lim, _qp_left = limit_tracer_ratio_caas(
                    mesh, torch.stack(q_adv[_iq_iso - 2 : _iq_iso], dim=0), at_s.q_p,
                    torch.stack(list(opt_in[_iq_iso - 6 : _iq_iso - 4]), dim=0), qp_pre, m_new_h,
                    r_fill=_iso_n / torch.clamp(q_adv[_iq_iso + 2], min=1.0e-12),
                )
                _iso_n = _iso_n * (1.0 + _qp_left / torch.clamp((_iso_n * m_new_h).sum(dim=1), min=1.0e-30)).unsqueeze(1)
                q_adv[_iq_iso], q_adv[_iq_iso + 1] = _iso_n[0], _iso_n[1]
                _ex_in_smag.extend([_qp_lim[0], _qp_lim[1]])
        _ex_out_smag = apply_scvt_storm_smagorinsky(
            at_s, mesh, dt, extra_scalars=_ex_in_smag,
            sp_div_len_m=sp_div_len_m, sp_qv_len_m=sp_qv_len_m, sp_th_len_m=sp_th_len_m,
            in_place_state=True,
        )
        assert _ex_out_smag is not None
        q_adv[2], q_adv[3], at_s.q_p = _ex_out_smag[0], _ex_out_smag[1], _ex_out_smag[2]
        if _n_tail_gcrm > 0:
            q_adv[-_n_tail_gcrm:] = _ex_out_smag[3 : 3 + _n_tail_gcrm]
        if has_iso_qp_adv:
            q_adv[_iq_iso - 2], q_adv[_iq_iso - 1] = _ex_out_smag[3 + _n_tail_gcrm], _ex_out_smag[4 + _n_tail_gcrm]
        apply_scvt_monotone_qn_hyper6(
            at_s, mesh, dt, c6_q_nd=0.00075, in_place=True,
            tracers=(q_adv[_iq_iso : _iq_iso + 3] if has_iso_adv else None),  # water takes its isotopes along
        )
        if do_mol_diff:
            from aoba.mesosphere import apply_mesospheric_molecular_diffusion

            _, _, t_mol_h = diagnose_pressure_temperature(at_s.rho_d[k_mol_s:], at_s.theta_m[k_mol_s:], at_s.q_v[k_mol_s:])
            at_s.theta_m, at_s.u_edge = apply_mesospheric_molecular_diffusion(
                rho_d=at_s.rho_d, theta_m=at_s.theta_m, u_edge=at_s.u_edge,
                z_c=at_s.z_c, dz_c=at_s.dz_c, temp_c=t_mol_h,
                c0=mesh.cells_on_edge[:, 0], c1=mesh.cells_on_edge[:, 1], dt=dt, k_start=k_mol_s,
                edges_on_cell=mesh.edges_on_cell, area_e=mesh.area_edge,
                area_c=mesh.area_cell, edge_sign_on_cell=mesh.edge_sign_on_cell,
                in_place=True,
            )
            if has_u_xyz and at_s.u_xyz is not None:
                at_s.u_xyz = apply_molecular_viscosity_u_xyz(
                    u_xyz=at_s.u_xyz,
                    rho_d=at_s.rho_d,
                    z_c=at_s.z_c,
                    dz_c=at_s.dz_c,
                    temp_c=t_mol_h,
                    dt=dt,
                    mesh=mesh,
                    k_start=k_mol_s,
                    in_place=True,
                )
        at_s.q_c, at_s.q_i, at_s.q_v = _post_fct_moist_fn(q_adv[2], q_adv[3], at_s.q_n)

        opt_out: list[torch.Tensor] = []
        iq = 4
        if has_dust_adv:
            qf = q_adv[iq].clamp_(min=0.0)
            qc_d = q_adv[iq + 1].clamp_(min=0.0)
            opt_out.extend([qf, qc_d, qf + qc_d])
            iq += 2
        if has_aero_adv:
            opt_out.extend(q_adv[iq : iq + n_aero_adv])
            iq += n_aero_adv
        if has_bc_phil_adv:
            opt_out.append(q_adv[iq].clamp_(min=0.0))
            iq += 1
        if has_o3_adv:
            opt_out.append(q_adv[iq] if chem_phase in (1, 2) else q_adv[iq].clamp_(min=1.0e-10, max=4.0e-5))
            iq += 1
        if has_nox_adv:
            opt_out.append(q_adv[iq] if chem_phase in (1, 2) else q_adv[iq].clamp_(min=1.0e-12, max=2.0e-6))
            iq += 1
        if has_co2_adv:
            opt_out.append(q_adv[iq].clamp_(min=1.0e-5, max=0.05))
            iq += 1
        if has_iso_qp_adv:
            opt_out.extend([torch.clamp(q_adv[iq], min=0.0), torch.clamp(q_adv[iq + 1], min=0.0)])
            iq += 2
        if has_iso_adv:
            opt_out.extend([torch.clamp(q_adv[iq + _j], min=0.0) for _j in range(3)])
            iq += 3
        if has_gcrm_6c_adv:
            qr_a, qs_a, qg_a, nr_a, ns_a, ng_a, at_s.q_p = _post_fct_6c_fn(
                q_adv[iq], q_adv[iq + 1], q_adv[iq + 2],
                q_adv[iq + 3], q_adv[iq + 4], q_adv[iq + 5],
            )
            opt_out.extend([qr_a, qs_a, qg_a, nr_a, ns_a, ng_a])
            iq += 6
        if has_gcrm_2m_adv:
            opt_out.extend([q_adv[iq].clamp_(min=0.0), q_adv[iq + 1].clamp_(min=0.0)])
            iq += 2
        if has_u_xyz:
            assert at_s.u_xyz is not None
            opt_out.append(at_s.u_xyz)
        if has_ac_rms:
            assert at_s.ac_diff_rms_t is not None
            opt_out.append(at_s.ac_diff_rms_t)
        if chem_phase == 1:
            opt_out.extend([m_old_h, uh_bar, om_bar])
        elif chem_phase == 2:
            assert chem_m_start_i is not None and chem_uh_acc_i is not None and chem_om_acc_i is not None
            opt_out.extend([chem_m_start_i, chem_uh_acc_i + uh_bar, chem_om_acc_i + om_bar])

        u_hn, v_hn = get_atmos_cell_winds(mesh, at_s)
        dthm_o, dqn_o, dqp_o, u_sp, v_sp, tx_n, ty_n = _dyn_tend_drag_fn(
            at_s.theta_m, thm_pre, at_s.q_n, qn_pre, at_s.q_p, qp_pre,
            u_hn[0], v_hn[0], u_c[0], v_c[0],
            u_s0_i, v_s0_i, u_o_i, v_o_i, tx_i, ty_i,
            nc, n_sub, dt,
        )
        return [
            at_s.rho_d, at_s.theta_m, at_s.u_edge, at_s.w,
            at_s.q_n, at_s.q_p, at_s.q_c, at_s.q_i, at_s.q_v,
            du_og, dv_og, du_ng, dv_ng,
            dthm_o, dqn_o, dqp_o, u_hn, v_hn, u_c, v_c, u_sp, v_sp, tx_n, ty_n,
        ] + opt_out

    _q_conv_in = model.q_conv_diag if model.q_conv_diag is not None else torch.zeros_like(atmos.theta_m)
    hdyn_in = [
        atmos.rho_d, atmos.theta_m, atmos.u_edge, atmos.w,
        atmos.q_n, atmos.q_p, atmos.q_c, atmos.q_i, atmos.q_v,
        _q_conv_in, u_sub_0, v_sub_0, u_ocn_sub, v_ocn_sub,
        sfc_diag_sub.tau_x, sfc_diag_sub.tau_y,
    ]
    if has_dust_adv:
        hdyn_in.extend([atmos.q_dust_fine, atmos.q_dust_coarse])
    if has_aero_adv:
        hdyn_in.extend([getattr(model.aerosols, n) for n in _aero_adv_names])
    if has_bc_phil_adv:
        hdyn_in.append(torch.clamp(model.aerosols.q_bc, min=0.0) * torch.clamp(model.aerosols.f_bc_phil, 0.0, 1.0))
    if has_o3_adv:
        hdyn_in.append(model.ozone.o3_vmr)
    if has_nox_adv:
        hdyn_in.append(model.meso_nox.q_nox)
    if has_co2_adv:
        hdyn_in.append(model.prognostic_co2.co2_vmr)
    if has_iso_qp_adv:
        hdyn_in.extend([model.water_isotopes.q_p_18o, model.water_isotopes.q_p_hdo])
    if has_iso_adv:
        # q_n is transported a second time with the isotopes: it sees exactly the same limiter and ratio bounds,
        # so the ratios R = q_n_iso / q_n stay free of limiter noise
        hdyn_in.extend([model.water_isotopes.q_n_18o, model.water_isotopes.q_n_hdo, atmos.q_n])
    if has_gcrm_6c_adv:
        hdyn_in.extend([
            mean_2d(crm.q_r), mean_2d(crm.q_s), mean_2d(crm.q_g),
            mean_2d(crm.n_r), mean_2d(crm.n_s), mean_2d(crm.n_g),
        ])
    if has_gcrm_2m_adv:
        hdyn_in.extend([mean_2d(crm.n_c), mean_2d(crm.n_i)])
    if has_sp_gw:
        _sp_gw_tx_in = model.rad_cache.get("_sp_gw_tx")
        _sp_gw_ty_in = model.rad_cache.get("_sp_gw_ty")
        _sp_gw_mask_in = model.rad_cache.get("_sp_gw_mask")
        if _sp_gw_tx_in is None or _sp_gw_ty_in is None or int(_sp_gw_tx_in.shape[0]) != nc:
            _sp_gw_tx_in = torch.zeros((nc,), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)
            _sp_gw_ty_in = torch.zeros_like(_sp_gw_tx_in)
        if _sp_gw_mask_in is None or int(_sp_gw_mask_in.shape[0]) != nc:
            _sp_gw_mask_in = torch.zeros((nc,), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)
        hdyn_in.extend([_sp_gw_tx_in, _sp_gw_ty_in, _sp_gw_mask_in])
    if has_u_xyz:
        assert atmos.u_xyz is not None
        hdyn_in.append(atmos.u_xyz)
    if chem_phase in (2, 3):
        _chem_ws = model.rad_cache["_chem_subcycle_bufs"]
        hdyn_in.extend([_chem_ws["m_start"], _chem_ws["uh_acc"], _chem_ws["om_acc"]])

    _skip_transient_hdyn_cg = _want_ac_rms or (nc >= 4096 and model.step_count <= 1)
    if can_use_cuda_graph(atmos.rho_d.device) and not _skip_transient_hdyn_cg:
        hdyn_key = (
            "super_host_dyn_gwd_fct",
            atmos_mode,
            id(mesh), id(vgrid), int(atmos.z_c.data_ptr()), nz, nc, n_sub, n_hdyn, round(float(dt), 6),
            round(float(sp_div_len_m), 1), round(float(sp_qv_len_m), 1), round(float(nu_div_sp), 1),
            bool(getattr(cfg, "enable_oro_gwd", True)), bool(cfg.enable_nonoro_gwd), do_mol_diff, k_mol_s,
            has_dust_adv, has_aero_adv, n_aero_adv, has_o3_adv, has_nox_adv, has_co2_adv, has_iso_adv, has_iso_qp_adv,
            has_gcrm_6c_adv, has_gcrm_2m_adv, has_sp_gw, k_top_crm_sp,
            _nsub_adv_full, _nsub_adv_trop, _want_ac_rms,
            bool(getattr(cfg, "enable_fp16_fast_dynamics", True)),
            chem_phase, k_eff, _nsub_chem_full, _nsub_chem_trop,
        )
        hdyn_out = run_cuda_graph_cached(
            hdyn_key, hdyn_in, _run_host_dyn_gwd_fct_block,
            warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True,
            pool_tag=(
                f"super_hdyn_p{chem_phase}_k{k_eff}_t"
                f"{int(has_dust_adv)}{int(has_aero_adv)}{n_aero_adv}{int(has_o3_adv)}"
                f"{int(has_nox_adv)}{int(has_co2_adv)}{int(has_iso_adv)}{int(has_iso_qp_adv)}"
                f"{'_rms' if _want_ac_rms else ''}_{_m_cg_uid}"
            ),
            max_variants_per_pool=1,
        )
    else:
        hdyn_out = _run_host_dyn_gwd_fct_block(hdyn_in)
    if chem_phase > 0:
        model.rad_cache["_chem_k_acc"] = 0 if chem_phase == 3 else k_eff
        model.rad_cache["_chem_last_step"] = int(model.step_count)

    (
        atmos.rho_d, atmos.theta_m, atmos.u_edge, atmos.w,
        atmos.q_n, atmos.q_p, atmos.q_c, atmos.q_i, atmos.q_v,
        du_oro_c, dv_oro_c, du_ngwd_c, dv_ngwd_c,
        dthm_ls, dqn_ls, dqp_ls, u_host_new, v_host_new, u_cell, v_cell,
        u_sub_post, v_sub_post, sfc_diag_sub.tau_x, sfc_diag_sub.tau_y,
    ) = hdyn_out[:24]
    model.rad_cache["_du_ogwd"] = du_oro_c.detach()
    model.rad_cache["_dv_ogwd"] = dv_oro_c.detach()
    if cfg.enable_nonoro_gwd:
        model.rad_cache["_du_ngwd"] = du_ngwd_c.detach()
        model.rad_cache["_dv_ngwd"] = dv_ngwd_c.detach()
    else:
        model.rad_cache.pop("_du_ngwd", None)
        model.rad_cache.pop("_dv_ngwd", None)
    oi = 24
    if has_dust_adv:
        atmos.q_dust_fine, atmos.q_dust_coarse, atmos.q_dust = hdyn_out[oi], hdyn_out[oi + 1], hdyn_out[oi + 2]
        oi += 3
    if has_aero_adv:
        for j_a, n_a in enumerate(_aero_adv_names):
            setattr(model.aerosols, n_a, hdyn_out[oi + j_a])
        oi += n_aero_adv
    if has_bc_phil_adv:
        _qbc_post_adv = model.aerosols.q_bc
        _qbcp_post_adv = hdyn_out[oi]
        model.aerosols.f_bc_phil.copy_(
            torch.where(
                _qbc_post_adv > 1.0e-20,
                torch.clamp(_qbcp_post_adv / torch.clamp(_qbc_post_adv, min=1.0e-20), 0.0, 1.0),
                model.aerosols.f_bc_phil,
            )
        )
        oi += 1
    if has_o3_adv:
        model.ozone.o3_vmr = hdyn_out[oi]
        oi += 1
    if has_nox_adv:
        model.meso_nox.q_nox = hdyn_out[oi]
        oi += 1
    if has_co2_adv:
        model.prognostic_co2.co2_vmr = hdyn_out[oi]
        oi += 1
    if has_iso_qp_adv:
        model.water_isotopes.q_p_18o, model.water_isotopes.q_p_hdo = hdyn_out[oi], hdyn_out[oi + 1]
        oi += 2
    qn_iso_adv: torch.Tensor | None = None
    if has_iso_adv:
        model.water_isotopes.q_n_18o, model.water_isotopes.q_n_hdo = hdyn_out[oi], hdyn_out[oi + 1]
        qn_iso_adv = hdyn_out[oi + 2]
        oi += 3
    if has_gcrm_6c_adv:
        crm.q_r.copy_(hdyn_out[oi].unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_r))
        crm.q_s.copy_(hdyn_out[oi + 1].unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_s))
        crm.q_g.copy_(hdyn_out[oi + 2].unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_g))
        crm.n_r.copy_(hdyn_out[oi + 3].unsqueeze(-1).unsqueeze(-1).expand_as(crm.n_r))
        crm.n_s.copy_(hdyn_out[oi + 4].unsqueeze(-1).unsqueeze(-1).expand_as(crm.n_s))
        crm.n_g.copy_(hdyn_out[oi + 5].unsqueeze(-1).unsqueeze(-1).expand_as(crm.n_g))
        oi += 6
    if has_gcrm_2m_adv:
        crm.n_c.copy_(hdyn_out[oi].unsqueeze(-1).unsqueeze(-1).expand_as(crm.n_c))
        crm.n_i.copy_(hdyn_out[oi + 1].unsqueeze(-1).unsqueeze(-1).expand_as(crm.n_i))
        oi += 2
    if has_u_xyz:
        atmos.u_xyz = hdyn_out[oi]
        oi += 1
    if has_ac_rms:
        atmos.ac_diff_rms_t = hdyn_out[oi].detach().clone()
        model.rad_cache["_ac_diff_rms_ms"] = atmos.ac_diff_rms_t
        oi += 1
    if chem_phase in (1, 2):
        model.rad_cache["_chem_subcycle_bufs"] = {
            "key": (atmos.rho_d.device, atmos.rho_d.dtype, nz, nc, int(mesh.n_edges)),
            "m_start": hdyn_out[oi],
            "uh_acc": hdyn_out[oi + 1],
            "om_acc": hdyn_out[oi + 2],
        }
        oi += 3

    # 7. Embedded 2D/3D CRM Physics & Convective Transport with Subgrid Surface Tiles & ICA Radiation
    rain_new_sub = torch.zeros_like(pres_sfc_sub)
    snow_new_sub = torch.zeros_like(pres_sfc_sub)
    _n_qrad_sub = max(int(q_rad_sub.shape[-1]) // max(nc, 1), 1)
    q_rad_4d = (
        q_rad_sub.reshape(nz, nc, ny, nx)
        if _n_qrad_sub == n_crm
        else _sub_to_cell(q_rad_sub, nc, _n_qrad_sub).reshape(nz, nc, 1, 1).expand(nz, nc, ny, nx)
    )

    # High-top Superparameterization CRM lid (~28 km): when host atmosphere reaches >36 km
    # (stratopause/mesosphere), restrict embedded 2 km CRM dynamics/microphysics to 0..~28 km
    # (~10 km above deepest tropical overshooting tops) so mesospheric jets do not inflate CRM CFL.
    # (`k_top_crm_sp` was resolved and cached earlier alongside host GW handoff.)

    by_full = ny_full // max(ny_t, 1)
    bx_full = nx_full // max(nx_t, 1)
    by_crm = ny // max(ny_t, 1)
    bx_crm = nx // max(nx_t, 1)

    def _tile3d_to_crm3d(t: torch.Tensor, *, to_full: bool = False) -> torch.Tensor:
        ny_o, nx_o = (ny_full, nx_full) if to_full else (ny, nx)
        by_o, bx_o = (by_full, bx_full) if to_full else (by_crm, bx_crm)
        if ny_o == ny_t and nx_o == nx_t:
            return t
        if ny_o == 1 and nx_o == 1:
            return t.mean(dim=(-2, -1), keepdim=True).contiguous()
        return (
            t.reshape(t.shape[0], ny_t, 1, nx_t, 1)
            .expand(t.shape[0], ny_t, by_o, nx_t, bx_o)
            .reshape(t.shape[0], ny_o, nx_o)
            .contiguous()
        )

    def _center_crm_uv0(u0: torch.Tensor, v0: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """De-stagger Arakawa C-grid CRM surface winds `[N_col, Ny, Nx]` onto scalar cell centers."""
        uc = 0.5 * (u0 + torch.roll(u0, 1, dims=-1)) if u0.shape[-1] > 1 else u0
        vc = 0.5 * (v0 + torch.roll(v0, 1, dims=-2)) if v0.shape[-2] > 1 else v0
        return uc, vc

    def _crm3d_to_tile3d(t: torch.Tensor, *, from_full: bool = False) -> torch.Tensor:
        ny_i, nx_i = int(t.shape[-2]), int(t.shape[-1])
        if ny_i == ny_t and nx_i == nx_t:
            return t
        if ny_i == 1 and nx_i == 1:
            return t.expand(t.shape[0], ny_t, nx_t).contiguous()
        by_i = ny_i // max(ny_t, 1)
        bx_i = nx_i // max(nx_t, 1)
        return t.reshape(t.shape[0], ny_t, by_i, nx_t, bx_i).mean(dim=(-3, -1))

    def _crm4d_to_tile4d(t: torch.Tensor, *, from_full: bool = False) -> torch.Tensor:
        ny_i, nx_i = int(t.shape[-2]), int(t.shape[-1])
        if ny_i == ny_t and nx_i == nx_t:
            return t
        if ny_i == 1 and nx_i == 1:
            return t.expand(t.shape[0], t.shape[1], ny_t, nx_t).contiguous()
        by_i = ny_i // max(ny_t, 1)
        bx_i = nx_i // max(nx_t, 1)
        return t.reshape(t.shape[0], t.shape[1], ny_t, by_i, nx_t, bx_i).mean(dim=(-3, -1))

    def _tile4d_to_crm4d(t: torch.Tensor, *, to_full: bool = False) -> torch.Tensor:
        ny_o, nx_o = (ny_full, nx_full) if to_full else (ny, nx)
        by_o, bx_o = (by_full, bx_full) if to_full else (by_crm, bx_crm)
        if ny_o == ny_t and nx_o == nx_t:
            return t
        if ny_o == 1 and nx_o == 1:
            return t.mean(dim=(-2, -1), keepdim=True).contiguous()
        return (
            t.reshape(t.shape[0], t.shape[1], ny_t, 1, nx_t, 1)
            .expand(t.shape[0], t.shape[1], ny_t, by_o, nx_t, bx_o)
            .reshape(t.shape[0], t.shape[1], ny_o, nx_o)
        )

    qn_pre_iso = (
        (qn_iso_adv if qn_iso_adv is not None else atmos.q_n.clone()) if bool(cfg.enable_water_isotopes) else None
    )
    qp_pre_iso = atmos.q_p.clone() if bool(cfg.enable_water_isotopes) else None  # suspended precipitation before the closure
    mix_iso: torch.Tensor | None = None  # Two-way turbulent water exchange at interior faces for water isotopes
    flux_iso: torch.Tensor | None = None  # Closure-internal water fluxes (followed by water isotopes and aerosols)

    if cfg.enable_superparam:
        chunk = int(cfg.crm_col_chunk) if int(cfg.crm_col_chunk) > 0 else max(int(nc), 1)
        use_distill = bool(cfg.enable_crm_self_distill)
        if use_distill and model.crm_distill is None:
            from aoba.crm_self_distill import init_crm_self_distill_state

            model.crm_distill = init_crm_self_distill_state(
                n_cells=nc,
                nz=nz,
                device=atmos.rho_d.device,
                stride=resolve_effective_crm_distill_stride(cfg, nc),
                warmup_steps=int(cfg.crm_distill_warmup_steps),
                dwell_steps=int(cfg.crm_distill_dwell_steps),
                hidden_dim=int(cfg.crm_distill_hidden_dim),
                replay_size=int(cfg.crm_distill_replay_size),
                ny=ny_t,
                nx=nx_t,
                k_top_crm=model.rad_cache.get("_k_top_crm_sp"),
                dt_host=float(cfg.dt_host),
                async_teacher_stride=max(int(getattr(cfg, "async_teacher_stride", 1)), 1),
            )
        _can_super_ossp_t = (
            use_distill
            and model.crm_distill is not None
            and (
                can_use_cuda_graph(atmos.rho_d.device)
                or (
                    atmos.rho_d.device.type in ("mps", "cpu")
                    and _want_split_async
                    and not is_in_cuda_graph_capture_or_prep(atmos.rho_d.device)
                )
            )
            and has_pool
            and t_pool_idx is not None
            and s_pool_idx is not None
            and n_pool_act == pool.n_pool
            and n_sub > 1
            and pool.q_rad_valid
            and not (
                nc >= 4096
                and atmos.rho_d.device.type == "cuda"
                and bool(getattr(cfg, "enable_async_teacher_crm", True))
                and can_use_cuda_stream_overlap(atmos.rho_d.device)
                and int(model.crm_distill.steps_seen) < int(model.crm_distill.warmup_steps)
            )
        )
        n_crm_dyn_eff = _compute_crm_dyn_substeps(cfg, dt)
        thm_before_crm = atmos.theta_m if _can_super_ossp_t else atmos.theta_m.clone()
        ccn_aero_cell = model.aerosols.ccn_aero_m3 if model.aerosols is not None else None
        ccn_aero_3d = (
            model.aerosols.ccn_aero_3d_m3
            if (model.aerosols is not None and getattr(model.aerosols, "ccn_aero_3d_m3", None) is not None)
            else None
        )
        inp_bc_3d = (
            model.aerosols.inp_bc_3d
            if (model.aerosols is not None and getattr(model.aerosols, "inp_bc_3d", None) is not None)
            else None
        )
        _want_kh_iso = bool(cfg.enable_water_isotopes)
        if _can_super_ossp_t:
            sfc_diag_tile = {
                "shf": sfc_diag_sub.shf.reshape(nc, ny_t, nx_t),
                "evap": sfc_diag_sub.evap.reshape(nc, ny_t, nx_t),
            }
            is_ocn_tile = None
            u_sfc_tile = None
            q_dust_4d = None
            ccn_aero_tile = None
            ccn_aero_4d = None
            inp_bc_4d = None
        else:
            du_crm_c = torch.zeros_like(u_host_new)
            dv_crm_c = torch.zeros_like(v_host_new)
            sfc_diag_tile = {k: v.reshape(nc, ny_t, nx_t) for k, v in sfc_diag_sub.__dict__.items() if k != "land_water"}
            is_ocn_tile = is_ocn_sub.reshape(nc, ny_t, nx_t)
            u_sfc_tile = torch.hypot(u_sub_post, v_sub_post).reshape(nc, ny_t, nx_t)
            q_dust_4d = (
                atmos.q_dust.unsqueeze(-1).unsqueeze(-1).expand(nz, nc, ny, nx)
                if (cfg.enable_dust and atmos.q_dust is not None)
                else None
            )
            ccn_aero_tile = _cell_to_sub(ccn_aero_cell, nc, n_sub).reshape(nc, ny_t, nx_t) if ccn_aero_cell is not None else None
            ccn_aero_4d = (
                ccn_aero_3d.unsqueeze(-1).unsqueeze(-1).expand(nz, nc, ny, nx)
                if ccn_aero_3d is not None
                else None
            )
            inp_bc_4d = (
                inp_bc_3d.unsqueeze(-1).unsqueeze(-1).expand(nz, nc, ny, nx)
                if inp_bc_3d is not None
                else None
            )
        distill_sel = None
        sub_maps_all_sd = None
        if use_distill and model.crm_distill is not None:
            from aoba.crm_self_distill import (
                apply_subgrid_coldpool_outflow,
                apply_subgrid_surface_microclimate,
                compute_pool_org_invariants,
                compute_subgrid_structure_features,
                evaluate_crm_shadow_on_teachers,
                extract_crm_distill_features,
                extract_spatial_targets,
                extract_subgrid_spatial_maps,
                get_convective_memory_features,
                pack_teacher_context_and_targets,
                predict_student_columns,
                reconstruct_student_crm_w,
                reconstruct_subgrid_heterogeneity,
                select_teacher_indices,
                train_student_online,
                update_convective_memory,
            )

            # Synoptic-timescale nudging factor for shadow-pool teacher CRMs (tau = 3 h = 10800 s):
            # - Slow enough (alpha ~ 0.065 at dt=720s) that active 2D/3D plumes complete their own
            #   convective CAPE stabilization & cold-pool lifecycle without a 12-min CAPE-pump runaway.
            # - Fast enough that multi-day (64..480 step) dwells stay tightly anchored to the live
            #   host atmosphere with zero open-loop moisture/temperature runaway.
            _eff_tea_str_nudge = _async_tea_str if (has_pool and not _in_wup_top) else 1
            _shadow_alpha = float(-math.expm1(-float(dt) * float(_eff_tea_str_nudge) / 10800.0))
            _shadow_ls_scale = 1.0 - _shadow_alpha

            def _reanchor_shadow_crm_to_host(
                sub_crm: CRMState,
                rho_h: torch.Tensor,
                thm_h: torch.Tensor,
                qv_h: torch.Tensor,
                qc_h: torch.Tensor,
                qi_h: torch.Tensor,
                qp_h: torch.Tensor,
                u_h: torch.Tensor,
                v_h: torch.Tensor,
                k_top_crm: int | None = None,
                alpha_nudg: float = _shadow_alpha,
            ) -> None:
                """Variance-contracting convex synoptic nudging of shadow teacher CRM toward host means.

                Blends mass-weighted column means toward the post-advection host state at timescale
                `tau_nudg = 3 h` (exact host lock above `k_top_crm`), preserving 2D/3D convective
                plumes and cold pools while preventing both CAPE-pump amplification and multi-day
                open-loop drift.
                """
                drho_t = (alpha_nudg * (rho_h - mean_2d(sub_crm.rho_d))).unsqueeze(-1).unsqueeze(-1)
                sub_crm.rho_d = torch.clamp(torch.nan_to_num(sub_crm.rho_d + drho_t, nan=1.0), min=1.0e-8)
                sub_crm.theta_m = torch.nan_to_num(sub_crm.theta_m, nan=300.0, posinf=1.0e5, neginf=50.0)
                sub_crm.q_v = torch.clamp(torch.nan_to_num(sub_crm.q_v, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
                sub_crm.q_c = torch.clamp(torch.nan_to_num(sub_crm.q_c, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
                sub_crm.q_i = torch.clamp(torch.nan_to_num(sub_crm.q_i, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
                sub_crm.q_p = torch.clamp(torch.nan_to_num(sub_crm.q_p, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
                sub_crm.u = torch.nan_to_num(sub_crm.u, nan=0.0, posinf=0.0, neginf=0.0)
                sub_crm.v = torch.nan_to_num(sub_crm.v, nan=0.0, posinf=0.0, neginf=0.0)
                sub_crm.w = torch.clamp(torch.nan_to_num(sub_crm.w, nan=0.0, posinf=150.0, neginf=-150.0), -150.0, 150.0)

                inv_rt = 1.0 / torch.clamp(mean_2d(sub_crm.rho_d), min=1.0e-8)
                inv_rt_b = inv_rt.unsqueeze(-1).unsqueeze(-1)
                thm_cm = mean_2d(sub_crm.rho_d * sub_crm.theta_m) * inv_rt
                thm_tgt = thm_cm + alpha_nudg * (thm_h - thm_cm)
                thm_an = sub_crm.theta_m - thm_cm.unsqueeze(-1).unsqueeze(-1)
                thm_an = thm_an - mean_2d(sub_crm.rho_d * thm_an, keepdim=True) * inv_rt_b
                sub_crm.theta_m = torch.clamp(thm_tgt.unsqueeze(-1).unsqueeze(-1) + thm_an, min=50.0)

                def _nudge_nonneg(fld: torch.Tensor, tgt_c: torch.Tensor) -> torch.Tensor:
                    # Lower-bound-only positivity contraction preserves column mass exactly without upper clipping.
                    fld_c = torch.clamp(fld, min=0.0)
                    cm = mean_2d(sub_crm.rho_d * fld_c) * inv_rt
                    an = fld_c - cm.unsqueeze(-1).unsqueeze(-1)
                    tb = torch.clamp(cm + alpha_nudg * (torch.clamp(tgt_c, min=0.0) - cm), min=0.0).unsqueeze(-1).unsqueeze(-1)
                    min_an = an.amin(dim=(-2, -1), keepdim=True)
                    alpha_lo = torch.where(
                        min_an < -1.0e-12,
                        torch.clamp(tb / torch.clamp(-min_an, min=1.0e-12), 0.0, 1.0),
                        torch.ones_like(tb),
                    )
                    return torch.clamp(tb + alpha_lo * an, min=0.0)

                # Preserve teacher's genuine 6-class 2M microphysical condensate (q_c, q_i, q_r, q_s, q_g, n_c, n_i)
                # untouched; nudge ONLY q_v toward host synoptic vapor qv_h so host condensate bias
                # (qc_h - qc_tea, qi_h - qi_tea) never injects spurious vapor supersaturation into the teacher.
                qv_tgt_tea = torch.clamp(qv_h, min=0.0)
                sub_crm.q_v = _nudge_nonneg(sub_crm.q_v, qv_tgt_tea)
                sub_crm.q_n = sub_crm.q_v + sub_crm.q_c + sub_crm.q_i

                u_cm = mean_2d(sub_crm.u)
                v_cm = mean_2d(sub_crm.v)
                u_an = sub_crm.u - u_cm.unsqueeze(-1).unsqueeze(-1)
                u_an = u_an - mean_2d(u_an, keepdim=True)
                v_an = sub_crm.v - v_cm.unsqueeze(-1).unsqueeze(-1)
                v_an = v_an - mean_2d(v_an, keepdim=True)
                sub_crm.u = (u_cm + alpha_nudg * (u_h - u_cm)).unsqueeze(-1).unsqueeze(-1) + u_an
                sub_crm.v = (v_cm + alpha_nudg * (v_h - v_cm)).unsqueeze(-1).unsqueeze(-1) + v_an

                if (
                    getattr(sub_crm, "q_r", None) is not None
                    and getattr(sub_crm, "q_s", None) is not None
                    and getattr(sub_crm, "q_g", None) is not None
                ):
                    sub_crm.q_r = torch.clamp(torch.nan_to_num(sub_crm.q_r, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
                    sub_crm.q_s = torch.clamp(torch.nan_to_num(sub_crm.q_s, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
                    sub_crm.q_g = torch.clamp(torch.nan_to_num(sub_crm.q_g, nan=0.0, posinf=0.0, neginf=0.0), min=0.0)
                    sub_crm.q_p = sub_crm.q_r + sub_crm.q_s + sub_crm.q_g
                if getattr(sub_crm, "n_c", None) is not None:
                    from aoba.microphysics import M_MAX_DROP_KG
                    sub_crm.n_c = torch.clamp(
                        torch.maximum(torch.nan_to_num(sub_crm.n_c, nan=0.0, posinf=1.0e15, neginf=0.0), sub_crm.q_c / M_MAX_DROP_KG),
                        min=0.0,
                    )
                if getattr(sub_crm, "n_i", None) is not None:
                    from aoba.microphysics import M_MAX_ICE_KG
                    sub_crm.n_i = torch.clamp(
                        torch.maximum(torch.nan_to_num(sub_crm.n_i, nan=0.0, posinf=1.0e15, neginf=0.0), sub_crm.q_i / M_MAX_ICE_KG),
                        min=0.0,
                    )
                if k_top_crm is not None and 0 < int(k_top_crm) < int(sub_crm.theta_m.shape[0]):
                    kl = int(k_top_crm)
                    sub_crm.rho_d = torch.cat(
                        [sub_crm.rho_d[:kl], rho_h[kl:].unsqueeze(-1).unsqueeze(-1).expand_as(sub_crm.rho_d[kl:])],
                        dim=0,
                    )
                    sub_crm.theta_m = torch.cat(
                        [sub_crm.theta_m[:kl], thm_h[kl:].unsqueeze(-1).unsqueeze(-1).expand_as(sub_crm.theta_m[kl:])],
                        dim=0,
                    )
                    sub_crm.q_v = torch.cat(
                        [sub_crm.q_v[:kl], qv_h[kl:].unsqueeze(-1).unsqueeze(-1).expand_as(sub_crm.q_v[kl:])],
                        dim=0,
                    )
                    sub_crm.q_c = torch.cat(
                        [sub_crm.q_c[:kl], qc_h[kl:].unsqueeze(-1).unsqueeze(-1).expand_as(sub_crm.q_c[kl:])],
                        dim=0,
                    )
                    sub_crm.q_i = torch.cat(
                        [sub_crm.q_i[:kl], qi_h[kl:].unsqueeze(-1).unsqueeze(-1).expand_as(sub_crm.q_i[kl:])],
                        dim=0,
                    )
                    sub_crm.q_n = torch.cat(
                        [sub_crm.q_n[:kl], (qv_h[kl:] + qc_h[kl:] + qi_h[kl:]).unsqueeze(-1).unsqueeze(-1).expand_as(sub_crm.q_n[kl:])],
                        dim=0,
                    )
                    sub_crm.w = torch.cat([sub_crm.w[: kl + 1], torch.zeros_like(sub_crm.w[kl + 1 :])], dim=0)

            def _sanitize_shadow_crm_post(
                sub_crm: CRMState,
                thm_fb: torch.Tensor,
                qn_fb: torch.Tensor,
                qp_fb: torch.Tensor,
                qv_fb: torch.Tensor,
                qc_fb: torch.Tensor,
                qi_fb: torch.Tensor,
                u_fb: torch.Tensor,
                v_fb: torch.Tensor,
                rain_col: torch.Tensor,
                snow_col: torch.Tensor,
                rain_sub: torch.Tensor | None,
                snow_sub: torch.Tensor | None,
                rho_fb: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
                """Zero-sync GPU finiteness & physical-bounds guard preventing any blown-up teacher slot from poisoning pool or NN."""
                # Note: at z_top = 90 km (p ~ 0.1 Pa, T ~ 300 K), physical potential temperature
                # theta_m = T * (p0/p)^(R/cp) naturally reaches ~15,000-30,000 K, so the upper
                # blow-up bound must be 1.0e5 K (not 4000 K, which rejected 100% of 64L teachers).
                ok_1d = (
                    torch.isfinite(sub_crm.rho_d).all(dim=(0, 2, 3))
                    & ((sub_crm.rho_d > 1.0e-7) & (sub_crm.rho_d < 100.0)).all(dim=(0, 2, 3))
                    & torch.isfinite(sub_crm.theta_m).all(dim=(0, 2, 3))
                    & ((sub_crm.theta_m > 50.0) & (sub_crm.theta_m < 1.0e5)).all(dim=(0, 2, 3))
                    & torch.isfinite(sub_crm.q_n).all(dim=(0, 2, 3))
                    & ((sub_crm.q_n >= -1.0e-4) & (sub_crm.q_n < 0.95)).all(dim=(0, 2, 3))
                    & torch.isfinite(sub_crm.q_p).all(dim=(0, 2, 3))
                    & ((sub_crm.q_p >= -1.0e-4) & (sub_crm.q_p < 0.10)).all(dim=(0, 2, 3))
                    & torch.isfinite(sub_crm.q_c).all(dim=(0, 2, 3))
                    & ((sub_crm.q_c >= -1.0e-4) & (sub_crm.q_c < 0.10)).all(dim=(0, 2, 3))
                    & torch.isfinite(sub_crm.q_i).all(dim=(0, 2, 3))
                    & ((sub_crm.q_i >= -1.0e-4) & (sub_crm.q_i < 0.10)).all(dim=(0, 2, 3))
                    & torch.isfinite(sub_crm.u).all(dim=(0, 2, 3))
                    & (sub_crm.u.abs() < 500.0).all(dim=(0, 2, 3))
                    & torch.isfinite(sub_crm.v).all(dim=(0, 2, 3))
                    & (sub_crm.v.abs() < 500.0).all(dim=(0, 2, 3))
                    & torch.isfinite(sub_crm.w).all(dim=(0, 2, 3))
                    & (sub_crm.w.abs() < 150.0).all(dim=(0, 2, 3))
                    & torch.isfinite(rain_col)
                    & ((rain_col >= 0.0) & (rain_col < 0.95))
                    & torch.isfinite(snow_col)
                    & ((snow_col >= 0.0) & (snow_col < 0.95))
                )
                ok_4d = ok_1d.view(1, -1, 1, 1)
                if rho_fb is not None:
                    sub_crm.rho_d = torch.where(ok_4d, sub_crm.rho_d, rho_fb.unsqueeze(-1).unsqueeze(-1))
                sub_crm.theta_m = torch.where(ok_4d, sub_crm.theta_m, thm_fb.unsqueeze(-1).unsqueeze(-1))
                sub_crm.q_n = torch.where(ok_4d, sub_crm.q_n, torch.clamp(torch.nan_to_num(qn_fb, nan=0.0), min=0.0).unsqueeze(-1).unsqueeze(-1))
                sub_crm.q_p = torch.where(ok_4d, sub_crm.q_p, torch.clamp(torch.nan_to_num(qp_fb, nan=0.0), min=0.0).unsqueeze(-1).unsqueeze(-1))
                sub_crm.q_v = torch.where(ok_4d, sub_crm.q_v, torch.clamp(torch.nan_to_num(qv_fb, nan=0.0), min=0.0).unsqueeze(-1).unsqueeze(-1))
                sub_crm.q_c = torch.where(ok_4d, sub_crm.q_c, torch.clamp(torch.nan_to_num(qc_fb, nan=0.0), min=0.0).unsqueeze(-1).unsqueeze(-1))
                sub_crm.q_i = torch.where(ok_4d, sub_crm.q_i, torch.clamp(torch.nan_to_num(qi_fb, nan=0.0), min=0.0).unsqueeze(-1).unsqueeze(-1))
                sub_crm.u = torch.where(ok_4d, sub_crm.u, u_fb.unsqueeze(-1).unsqueeze(-1))
                sub_crm.v = torch.where(ok_4d, sub_crm.v, v_fb.unsqueeze(-1).unsqueeze(-1))
                sub_crm.w = torch.where(ok_4d, sub_crm.w, torch.zeros_like(sub_crm.w))
                if getattr(sub_crm, "qke", None) is not None and sub_crm.qke is not None:
                    sub_crm.qke = torch.where(
                        ok_4d,
                        torch.clamp(torch.nan_to_num(sub_crm.qke, nan=0.0, posinf=0.0, neginf=0.0), min=0.0),
                        torch.zeros_like(sub_crm.qke),
                    )
                if (
                    getattr(sub_crm, "q_r", None) is not None
                    and getattr(sub_crm, "q_s", None) is not None
                    and getattr(sub_crm, "q_g", None) is not None
                    and sub_crm.q_r is not None
                    and sub_crm.q_s is not None
                    and sub_crm.q_g is not None
                ):
                    warm_fb = (thm_fb > 273.15).to(qp_fb.dtype).unsqueeze(-1).unsqueeze(-1)
                    qp_fb_4d = torch.clamp(qp_fb, min=0.0).unsqueeze(-1).unsqueeze(-1)
                    sub_crm.q_r = torch.where(
                        ok_4d, torch.clamp(torch.nan_to_num(sub_crm.q_r, nan=0.0, posinf=0.0, neginf=0.0), min=0.0), qp_fb_4d * warm_fb
                    )
                    sub_crm.q_s = torch.where(
                        ok_4d, torch.clamp(torch.nan_to_num(sub_crm.q_s, nan=0.0, posinf=0.0, neginf=0.0), min=0.0), qp_fb_4d * (1.0 - warm_fb)
                    )
                    sub_crm.q_g = torch.where(
                        ok_4d, torch.clamp(torch.nan_to_num(sub_crm.q_g, nan=0.0, posinf=0.0, neginf=0.0), min=0.0), torch.zeros_like(sub_crm.q_g)
                    )
                for _na in ("n_c", "n_i", "n_r", "n_s", "n_g"):
                    _nt = getattr(sub_crm, _na, None)
                    if isinstance(_nt, torch.Tensor):
                        if _na == "n_c":
                            _n_fb = torch.clamp(qc_fb.unsqueeze(-1).unsqueeze(-1) / 4.2e-12, 0.0, 1.0e10)
                        elif _na == "n_i":
                            _n_fb = torch.clamp(qi_fb.unsqueeze(-1).unsqueeze(-1) / 1.6e-10, 0.0, 1.0e9)
                        else:
                            _n_fb = torch.zeros_like(_nt)
                        setattr(
                            sub_crm,
                            _na,
                            torch.where(
                                ok_4d,
                                torch.clamp(torch.nan_to_num(_nt, nan=0.0, posinf=1.0e15, neginf=0.0), min=0.0),
                                _n_fb,
                            ),
                        )
                rain_c_out = torch.where(ok_1d, rain_col, torch.zeros_like(rain_col))
                snow_c_out = torch.where(ok_1d, snow_col, torch.zeros_like(snow_col))
                rain_s_out = torch.where(ok_1d.view(-1, 1, 1), rain_sub, torch.zeros_like(rain_sub)) if rain_sub is not None else None
                snow_s_out = torch.where(ok_1d.view(-1, 1, 1), snow_sub, torch.zeros_like(snow_sub)) if snow_sub is not None else None
                return rain_c_out, snow_c_out, rain_s_out, snow_s_out, ok_1d

            def _reanchor_and_pre_means_shadow_crm(
                sub_crm: CRMState,
                rho_h: torch.Tensor,
                thm_h: torch.Tensor,
                qv_h: torch.Tensor,
                qc_h: torch.Tensor,
                qi_h: torch.Tensor,
                qp_h: torch.Tensor,
                u_h: torch.Tensor,
                v_h: torch.Tensor,
                dthm_t_ls: torch.Tensor,
                dqn_t_ls: torch.Tensor,
                k_top_crm: int | None = None,
            ) -> tuple[torch.Tensor, ...]:
                pre_m = dispatch_crm_pool_reanchor_pre_metal(
                    sub_crm,
                    rho_h, thm_h, qv_h, qc_h, qi_h, u_h, v_h, dthm_t_ls, dqn_t_ls,
                    _shadow_alpha, dt, k_top_crm=k_top_crm,
                )
                if pre_m is not None:
                    return pre_m
                _reanchor_shadow_crm_to_host(
                    sub_crm, rho_h, thm_h, qv_h, qc_h, qi_h, qp_h, u_h, v_h, k_top_crm=k_top_crm,
                )
                rho_tp = mean_2d(sub_crm.rho_d)
                inv_rtp = 1.0 / torch.clamp(rho_tp, min=1.0e-8)
                thm_tp = mean_2d(sub_crm.rho_d * sub_crm.theta_m) * inv_rtp + dt * dthm_t_ls
                qn_tp = torch.clamp(mean_2d(sub_crm.rho_d * sub_crm.q_n) * inv_rtp + dt * dqn_t_ls, min=0.0)
                qp_tp = torch.clamp(mean_2d(sub_crm.rho_d * sub_crm.q_p) * inv_rtp, min=0.0)
                qc_tp = torch.clamp(mean_2d(sub_crm.rho_d * sub_crm.q_c) * inv_rtp, min=0.0)
                qi_tp = torch.clamp(mean_2d(sub_crm.rho_d * sub_crm.q_i) * inv_rtp, min=0.0)
                qci_tp = qc_tp + qi_tp
                sc_tp = torch.where(qci_tp > qn_tp, qn_tp / torch.clamp(qci_tp, min=1.0e-12), torch.ones_like(qn_tp))
                qc_tp = qc_tp * sc_tp
                qi_tp = qi_tp * sc_tp
                qv_tp = torch.clamp(qn_tp - qc_tp - qi_tp, min=0.0)
                qke_tp = mean_2d(sub_crm.qke)
                return rho_tp, thm_tp, qn_tp, qp_tp, qc_tp, qi_tp, qv_tp, qke_tp

            def _sanitize_and_post_means_shadow_crm(
                sub_crm: CRMState,
                thm_fb: torch.Tensor,
                qn_fb: torch.Tensor,
                qp_fb: torch.Tensor,
                qv_fb: torch.Tensor,
                qc_fb: torch.Tensor,
                qi_fb: torch.Tensor,
                u_fb: torch.Tensor,
                v_fb: torch.Tensor,
                rain_col: torch.Tensor,
                snow_col: torch.Tensor,
                rain_sub: torch.Tensor | None,
                snow_sub: torch.Tensor | None,
                rho_fb: torch.Tensor | None = None,
                gw_tx: torch.Tensor | None = None,
                gw_ty: torch.Tensor | None = None,
            ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, tuple[torch.Tensor, ...], torch.Tensor | None, torch.Tensor | None, torch.Tensor]:
                post_res = dispatch_crm_pool_sanitize_post_metal(
                    sub_crm,
                    thm_fb, qn_fb, qp_fb, qv_fb, qc_fb, qi_fb, u_fb, v_fb,
                    rain_col, snow_col, rain_sub, snow_sub,
                    rho_fb=rho_fb,
                    return_ok=True,
                )
                if post_res is not None:
                    rc_out, sc_out, rs_out, ss_out, post_m, ok_1d = post_res
                else:
                    rc_out, sc_out, rs_out, ss_out, ok_1d = _sanitize_shadow_crm_post(
                        sub_crm, thm_fb, qn_fb, qp_fb, qv_fb, qc_fb, qi_fb, u_fb, v_fb,
                        rain_col, snow_col, rain_sub, snow_sub, rho_fb=rho_fb,
                    )
                    rt_m = mean_2d(sub_crm.rho_d)
                    irt = 1.0 / torch.clamp(rt_m, min=1.0e-8)
                    thm_po = mean_2d(sub_crm.rho_d * sub_crm.theta_m) * irt
                    qn_po = mean_2d(sub_crm.rho_d * sub_crm.q_n) * irt
                    qp_po = mean_2d(sub_crm.rho_d * sub_crm.q_p) * irt
                    qv_po = mean_2d(sub_crm.rho_d * sub_crm.q_v) * irt
                    qc_po = mean_2d(sub_crm.rho_d * sub_crm.q_c) * irt
                    qi_po = mean_2d(sub_crm.rho_d * sub_crm.q_i) * irt
                    u_po = mean_2d(sub_crm.u)
                    v_po = mean_2d(sub_crm.v)
                    f_cl_t = mean_2d(torch.clamp(((sub_crm.q_c + sub_crm.q_i) - 2.0e-7) / 2.8e-6, min=0.0, max=1.0).to(sub_crm.q_n.dtype))
                    post_m = (rt_m, thm_po, qn_po, qp_po, qv_po, qc_po, qi_po, u_po, v_po, f_cl_t)
                gw_tx_out = gw_tx
                gw_ty_out = gw_ty
                if gw_tx is not None and gw_ty is not None:
                    gw_ok = ok_1d & torch.isfinite(gw_tx) & torch.isfinite(gw_ty)
                    gw_tx_out = torch.where(
                        gw_ok,
                        torch.clamp(torch.nan_to_num(gw_tx, nan=0.0, posinf=0.0, neginf=0.0), -0.25, 0.25),
                        torch.zeros_like(gw_tx),
                    )
                    gw_ty_out = torch.where(
                        gw_ok,
                        torch.clamp(torch.nan_to_num(gw_ty, nan=0.0, posinf=0.0, neginf=0.0), -0.25, 0.25),
                        torch.zeros_like(gw_ty),
                    )
                return rc_out, sc_out, rs_out, ss_out, post_m, gw_tx_out, gw_ty_out, ok_1d

            _has_stu_2d_cache = bool(
                has_pool
                and n_sub > 1
                and tuple(crm.q_n.shape[-2:]) in ((ny_t, nx_t), (1, 1))
            )
            if _has_stu_2d_cache:
                _qn_mean_cache = model.rad_cache.get("_stu_qn_mean_tile")
                if (
                    not isinstance(_qn_mean_cache, torch.Tensor)
                    or tuple(_qn_mean_cache.shape) != (nc, ny_t, nx_t)
                    or _qn_mean_cache.device != crm.q_n.device
                    or _qn_mean_cache.dtype != crm.q_n.dtype
                ):
                    _qn_mean_cache = crm.q_n.mean(dim=0).expand(nc, ny_t, nx_t).contiguous()
                    model.rad_cache["_stu_qn_mean_tile"] = _qn_mean_cache
                _w_mean_cache = model.rad_cache.get("_stu_w_mean_tile")
                if (
                    not isinstance(_w_mean_cache, torch.Tensor)
                    or tuple(_w_mean_cache.shape) != (nc, ny_t, nx_t)
                    or _w_mean_cache.device != crm.w.device
                    or _w_mean_cache.dtype != crm.w.dtype
                ):
                    _w_mean_cache = crm.w.mean(dim=0).expand(nc, ny_t, nx_t).contiguous()
                    model.rad_cache["_stu_w_mean_tile"] = _w_mean_cache
                _qke_col_cache = model.rad_cache.get("_stu_qke_col")
                if (
                    not isinstance(_qke_col_cache, torch.Tensor)
                    or tuple(_qke_col_cache.shape) != (nz, nc)
                    or _qke_col_cache.device != crm.qke.device
                    or _qke_col_cache.dtype != crm.qke.dtype
                ):
                    _qke_col_cache = mean_2d(crm.qke).contiguous()
                    model.rad_cache["_stu_qke_col"] = _qke_col_cache
            else:
                _qn_mean_cache = None
                _w_mean_cache = None
                _qke_col_cache = None

            if has_pool and (not _pool_synced_this_step) and (not _can_super_ossp_t) and _sync_pool_now is not None:
                harvest_pending_async_teacher(model)
                t_pool_idx, s_pool_idx, n_pool_act = _sync_pool_now()
                _pool_synced_this_step = True

            if _can_super_ossp_t:
                t_idx, s_idx = t_pool_idx, s_pool_idx
                distill_sel = (t_idx, s_idx)
                shadow_pool = True
                use_contig_stu = True
                sparse_warmup_crm = False
                rain_3d = rain_new_sub.reshape(nc, ny_t, nx_t)
                snow_3d = snow_new_sub.reshape(nc, ny_t, nx_t)
                dx_sfc_eff = float(cfg.crm_dx) * float(bx_full)
                dy_sfc_eff = float(cfg.crm_dx) * float(by_full)
                _opt_crm_attrs = ("n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g")
                _opt_crm_keys, _opt_crm_vals = _pack_obj_tensors(pool.crm, _opt_crm_attrs)
                _ms24_t = getattr(model, "microsurface_24", None)
                _use_ms24_t = bool(
                    _ms24_t is not None
                    and int(ny_full) == int(_ms24_t.n_grid)
                    and int(nx_full) == int(_ms24_t.n_grid)
                )
                _sst_all_ms24 = sfc.t_ocean_ml
                if _use_ms24_t and model.ogcm is not None and getattr(model.ogcm, "e_eddy", None) is not None:
                    if model.ocn_coupler is not None and model.ogcm.e_eddy.shape[0] != nc:
                        _e_eddy_all_ms24 = ocn_to_atm_mean(
                            model.ocn_coupler, model.ogcm.e_eddy, fallback_atm=torch.zeros_like(_sst_all_ms24),
                        )
                    else:
                        _e_eddy_all_ms24 = model.ogcm.e_eddy.to(device=_sst_all_ms24.device, dtype=_sst_all_ms24.dtype)
                else:
                    _e_eddy_all_ms24 = torch.zeros_like(_sst_all_ms24)
                _has_dust_t = bool(cfg.enable_dust and atmos.q_dust is not None)
                _has_ccn_t = ccn_aero_cell is not None
                _has_ccn3d_t = ccn_aero_3d is not None
                _has_inp_bc_t = inp_bc_3d is not None
                _conv_mem_in = get_convective_memory_features(model.crm_distill, _sub_to_cell(sfc_diag_sub.buoy_flux, nc, n_sub))
                m_org_sd = torch.clamp(_conv_mem_in[:, 1] / 2.5, min=0.0, max=1.0)
                kh_mynn_sd: torch.Tensor | None = None
                _use_split_async = bool(_want_split_async and not is_in_cuda_graph_capture_or_prep(atmos.rho_d.device))
                if (not _use_split_async) and has_pool and (not _pool_synced_this_step) and _sync_pool_now is not None:
                    harvest_pending_async_teacher(model)
                    t_pool_idx, s_pool_idx, n_pool_act = _sync_pool_now()
                    t_idx, s_idx = t_pool_idx, s_pool_idx
                    distill_sel = (t_idx, s_idx)
                    _pool_synced_this_step = True
                if _use_split_async:
                    _in_qn_4 = _qn_mean_cache.unsqueeze(0) if (_has_stu_2d_cache and _qn_mean_cache is not None) else crm.q_n
                    _in_w_4 = _w_mean_cache.unsqueeze(0) if (_has_stu_2d_cache and _w_mean_cache is not None) else crm.w
                    _in_qke_2 = _qke_col_cache if (_has_stu_2d_cache and _qke_col_cache is not None) else mean_2d(crm.qke)
                    _q_rad_cell_in = model.rad_cache.get("q_rad_cell")
                    if _q_rad_cell_in is None or _q_rad_cell_in.shape != atmos.rho_d.shape:
                        _q_rad_cell_in = _sub_to_cell(q_rad_sub, nc, _n_qrad_sub)
                        model.rad_cache["q_rad_cell"] = _q_rad_cell_in
                    if model.rad_cache.get("_pending_async_teacher") is None:
                        with torch.no_grad():
                            _pool_org_inv = compute_pool_org_invariants(
                                pool.crm.q_n, pool.crm.w, dx=float(cfg.crm_dx), dy=float(cfg.crm_dx),
                            )
                        model.rad_cache["_last_pool_org_inv"] = _pool_org_inv
                    else:
                        _pool_org_inv = model.rad_cache.get("_last_pool_org_inv")
                        if _pool_org_inv is None or tuple(_pool_org_inv.shape) != (n_pool_act, 4):
                            _pool_org_inv = torch.zeros((n_pool_act, 4), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)

                    def _super_ossp_pre_student_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                        (
                            q_rad_s_i, shf_s_i, lhf_s_i, evap_s_i, buoy_s_i, ust_s_i,
                            tx_s_i, ty_s_i, trad_s_i, albv_s_i,
                            arho_i, athm_i, aqn_i, aqp_i, aqv_i, aqc_i, aqi_i,
                            cqn_i, cw_i, cthm0_i, cqv0_i, cqke_mean_i,
                            uhn_i, vhn_i, dthm_i, dqn_i, t_idx_i, conv_m_i, pool_org_i,
                        ) = inp[:29]
                        _ns_i = 29
                        q_dust_s_i = inp[_ns_i] if _has_dust_t else None
                        if _has_dust_t:
                            _ns_i += 1
                        ccn_a_s_i = inp[_ns_i] if _has_ccn_t else None
                        if _has_ccn_t:
                            _ns_i += 1
                        ccn_3d_s_i = inp[_ns_i] if _has_ccn3d_t else None
                        if _has_ccn3d_t:
                            _ns_i += 1
                        inp_bc_s_i = inp[_ns_i] if _has_inp_bc_t else None
                        qr_cp = q_rad_s_i if int(q_rad_s_i.shape[-1]) == nc else _sub_to_cell(q_rad_s_i, nc, _n_qrad_sub)
                        shf_cp = _sub_to_cell(shf_s_i, nc, n_sub)
                        lhf_cp = _sub_to_cell(lhf_s_i, nc, n_sub)
                        evap_cp = _sub_to_cell(evap_s_i, nc, n_sub)
                        buoy_cp = _sub_to_cell(buoy_s_i, nc, n_sub)
                        ust_cp = _sub_to_cell(ust_s_i, nc, n_sub)
                        tx_cp = _sub_to_cell(tx_s_i, nc, n_sub)
                        ty_cp = _sub_to_cell(ty_s_i, nc, n_sub)
                        is_ocn_cp = (sfc.surf_type == SURF_OCEAN)
                        shf_tl = shf_s_i.reshape(nc, ny_t, nx_t)
                        lhf_tl = lhf_s_i.reshape(nc, ny_t, nx_t)
                        trad_tl = trad_s_i.reshape(nc, ny_t, nx_t)
                        albv_tl = albv_s_i.reshape(nc, ny_t, nx_t)
                        sstruct = compute_subgrid_structure_features(
                            shf_tl, lhf_tl, trad_tl, albv_tl, cqn_i, cw_i,
                            dx=dx_sfc_eff, dy=dy_sfc_eff, dx_sfc=dx_sfc_eff, dy_sfc=dy_sfc_eff,
                            skip_atmo_org=True,
                        )
                        sstruct = sstruct.clone()
                        sstruct[t_idx_i, 12:16] = pool_org_i
                        smaps = extract_subgrid_spatial_maps(
                            shf_tl, lhf_tl, trad_tl, albv_tl,
                            _crm4d_to_tile4d(cqn_i), _crm4d_to_tile4d(cw_i),
                            thm0_3d=_crm3d_to_tile3d(cthm0_i), qv0_3d=_crm3d_to_tile3d(cqv0_i),
                        )
                        x_all, ex_all, _ = extract_crm_distill_features(
                            arho_i, athm_i, aqv_i, aqc_i, aqi_i, aqp_i,
                            uhn_i, vhn_i, atmos.dz_c, dthm_i, dqn_i, qr_cp,
                            shf_cp, lhf_cp, ust_cp, tx_cp, ty_cp,
                            is_ocn_cp, mesh.f_cell, dt,
                            subgrid_struct=sstruct, conv_memory=conv_m_i,
                            ccn_aero_m3=(ccn_3d_s_i if ccn_3d_s_i is not None else ccn_a_s_i),
                            q_dust=q_dust_s_i,
                            inp_bc=inp_bc_s_i,
                            k_top_crm=k_top_crm_sp,
                        )
                        thm_pls = athm_i + dt * qr_cp * (1.0 + C.RV_OVER_RD * aqv_i) / torch.clamp(ex_all, min=1.0e-3)
                        u_m, v_m, thm_m, qn_m, qke_m, _, kh_m, qv_m, qc_m, qi_m = step_mynn_level25(
                            rho_d=arho_i, u=uhn_i, v=vhn_i, theta_m_c=thm_pls,
                            q_n=aqn_i, q_v=aqv_i, q_c=aqc_i, q_i=aqi_i, qke=cqke_mean_i,
                            z_c=atmos.z_c, z_w=atmos.z_w, dz_c=atmos.dz_c,
                            u_star=ust_cp, sfc_buoy_flux=buoy_cp, tau_x_sfc=tx_cp, tau_y_sfc=ty_cp,
                            shf_sfc=shf_cp, evap_sfc=evap_cp, dt=dt,
                            return_hydrometeors=True, do_sat_adj=False, return_km_kh=_want_kh_iso,
                        )
                        pres_m, ex_m, temp_m = diagnose_pressure_temperature(arho_i, thm_m, qv_m)
                        z_sfc = torch.zeros_like(shf_cp)
                        return [
                            buoy_cp, x_all, smaps, ex_all,
                            u_m, v_m, thm_m, qn_m, qke_m, qv_m, qc_m, qi_m, pres_m, ex_m, temp_m, z_sfc, sstruct,
                        ] + ([kh_m] if _want_kh_iso else [])

                    stu_pre_in = [
                        _q_rad_cell_in, sfc_diag_sub.shf, sfc_diag_sub.lhf, sfc_diag_sub.evap, sfc_diag_sub.buoy_flux, sfc_diag_sub.u_star,
                        sfc_diag_sub.tau_x, sfc_diag_sub.tau_y, sfc_diag_sub.t_rad_sfc, sfc_diag_sub.alb_vis_dir,
                        atmos.rho_d, atmos.theta_m, atmos.q_n, atmos.q_p, atmos.q_v, atmos.q_c, atmos.q_i,
                        _in_qn_4, _in_w_4, crm.theta_m[0], crm.q_v[0], _in_qke_2,
                        u_host_new, v_host_new, dthm_ls, dqn_ls, t_idx, _conv_mem_in, _pool_org_inv,
                    ] + ([atmos.q_dust] if _has_dust_t else []) + ([ccn_aero_cell] if _has_ccn_t else []) + ([ccn_aero_3d] if _has_ccn3d_t else []) + ([inp_bc_3d] if _has_inp_bc_t else [])
                    stu_pre_key = (
                        "super_ossp_pre_student", id(mesh), id(vgrid), int(atmos.z_c.data_ptr()),
                        nz, nc, n_sub, n_pool_act, ny_t, nx_t, round(float(dt), 6), _want_kh_iso,
                        _has_dust_t, _has_ccn_t, _has_ccn3d_t, _has_inp_bc_t,
                    )
                    if can_use_cuda_graph(atmos.rho_d.device):
                        stu_pre_out = run_cuda_graph_cached(
                            stu_pre_key, stu_pre_in, _super_ossp_pre_student_body,
                            warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"ossp_pre_student_{_m_cg_uid}",
                        )
                    else:
                        stu_pre_out = _super_ossp_pre_student_body(stu_pre_in)
                    (
                        buoy_cell_pre_sd, x_all_sd, sub_maps_all_sd, exner_all_sd,
                        u_mynn_sd, v_mynn_sd, thm_mynn_sd, qn_mynn_sd, qke_mynn_sd,
                        qv_mynn_sd, qc_mynn_sd, qi_mynn_sd, pres_mynn_sd, exner_mynn_sd, temp_mynn_sd,
                        zero_sfc_sd, sstruct_all_sd,
                    ) = stu_pre_out[:17]
                    kh_mynn_sd = stu_pre_out[17] if _want_kh_iso else None
                    rho_pre_sd = atmos.rho_d
                    qp_pre_sd = atmos.q_p

                    if _will_launch_tea:
                        harvest_pending_async_teacher(model)
                        if has_pool and (not _pool_synced_this_step) and _sync_pool_now is not None:
                            t_pool_idx, s_pool_idx, n_pool_act = _sync_pool_now()
                            t_idx, s_idx = t_pool_idx, s_pool_idx
                            distill_sel = (t_idx, s_idx)
                            _pool_synced_this_step = True

                        def _super_ossp_async_teacher_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                            (
                                shf_tl_t, lhf_tl_t, evap_tl_t, tx_tl_t, ty_tl_t, ust_tl_t, buoy_tl_t, trad_tl_t, albv_tl_t,
                                arho_t, athm_t, aqn_t, aqp_t, aqv_t, aqc_t, aqi_t,
                                uhn_t, vhn_t, dthm_t_i, dqn_t_i, usfc_t_i,
                                shf_cp_t, lhf_cp_t, evap_cp_t, tx_cp_t, ty_cp_t, ust_cp_t, buoy_cp_t,
                                is_ocn_cp_t, is_ocn_t_i, dz_c_t_i, z_c_t_i, z_w_t_i, f_t_i,
                                sstruct_t_i, conv_m_t_i, t_idx_i, qrad_pool_i,
                            ) = inp[:38]
                            p_core_i = inp[38:49]
                            p_opt_i = inp[49 : 49 + len(_opt_crm_keys)]
                            _next_i = 49 + len(_opt_crm_keys)
                            q_dust_t_i = inp[_next_i] if _has_dust_t else None
                            if _has_dust_t:
                                _next_i += 1
                            ccn_a_t_i = inp[_next_i] if _has_ccn_t else None
                            if _has_ccn_t:
                                _next_i += 1
                            ccn_3d_t_i = inp[_next_i] if _has_ccn3d_t else None
                            if _has_ccn3d_t:
                                _next_i += 1
                            inp_bc_t_i = inp[_next_i] if _has_inp_bc_t else None
                            if _has_inp_bc_t:
                                _next_i += 1
                            sst_ms24_t_i = inp[_next_i] if _use_ms24_t else None
                            eeddy_ms24_t_i = inp[_next_i + 1] if _use_ms24_t else None

                            z_sfc_t_i = torch.zeros_like(shf_cp_t)
                            sub_c = copy.copy(pool.crm)
                            sub_c.rho_d = p_core_i[0]
                            sub_c.u = p_core_i[1]
                            sub_c.v = p_core_i[2]
                            sub_c.w = p_core_i[3]
                            sub_c.theta_m = p_core_i[4]
                            sub_c.q_n = p_core_i[5]
                            sub_c.q_p = p_core_i[6]
                            sub_c.q_v = p_core_i[7]
                            sub_c.q_c = p_core_i[8]
                            sub_c.q_i = p_core_i[9]
                            sub_c.qke = p_core_i[10]
                            for ak, av in zip(_opt_crm_keys, p_opt_i):
                                setattr(sub_c, ak, av)
                            dthm_t_ls = _shadow_ls_scale * dthm_t_i
                            dqn_t_ls = _shadow_ls_scale * dqn_t_i
                            if k_top_crm_sp is not None and 0 < int(k_top_crm_sp) < int(dthm_t_ls.shape[0]):
                                dthm_t_ls = dthm_t_ls.clone()
                                dqn_t_ls = dqn_t_ls.clone()
                                dthm_t_ls[k_top_crm_sp:] = 0.0
                                dqn_t_ls[k_top_crm_sp:] = 0.0
                            rho_tp, thm_tp, qn_tp, qp_tp, qc_tp, qi_tp, qv_tp, qke_tp = _reanchor_and_pre_means_shadow_crm(
                                sub_c, arho_t, athm_t, aqv_t, aqc_t, aqi_t, aqp_t, uhn_t, vhn_t,
                                dthm_t_ls, dqn_t_ls, k_top_crm=k_top_crm_sp,
                            )
                            sub_c.f_coriolis = f_t_i
                            smaps_t_pre = extract_subgrid_spatial_maps(
                                shf_tl_t, lhf_tl_t, trad_tl_t, albv_tl_t,
                                _crm4d_to_tile4d(sub_c.q_n, from_full=True), _crm4d_to_tile4d(sub_c.w, from_full=True),
                                thm0_3d=_crm3d_to_tile3d(sub_c.theta_m[0], from_full=True),
                                qv0_3d=_crm3d_to_tile3d(sub_c.q_v[0], from_full=True),
                            )
                            qrad_tc = mean_2d(qrad_pool_i)
                            x_t, ex_tp, _ = extract_crm_distill_features(
                                rho_tp, thm_tp, qv_tp, qc_tp, qi_tp, qp_tp,
                                uhn_t, vhn_t, dz_c_t_i, dthm_t_ls, dqn_t_ls, qrad_tc,
                                shf_cp_t, lhf_cp_t, ust_cp_t, tx_cp_t, ty_cp_t, is_ocn_cp_t,
                                f_t_i, dt, subgrid_struct=sstruct_t_i, conv_memory=conv_m_t_i,
                                ccn_aero_m3=(ccn_3d_t_i if ccn_3d_t_i is not None else ccn_a_t_i),
                                q_dust=q_dust_t_i,
                                inp_bc=inp_bc_t_i,
                                k_top_crm=k_top_crm_sp,
                            )
                            thm_plst = thm_tp + dt * qrad_tc * (1.0 + C.RV_OVER_RD * qv_tp) / torch.clamp(ex_tp, min=1.0e-3)
                            u_mt, v_mt, thm_mt, qn_mt, _, _, _, qv_mt, qc_mt, qi_mt = step_mynn_level25(
                                rho_d=rho_tp, u=uhn_t, v=vhn_t, theta_m_c=thm_plst,
                                q_n=qn_tp, q_v=qv_tp, q_c=qc_tp, q_i=qi_tp, qke=qke_tp,
                                z_c=z_c_t_i, z_w=z_w_t_i, dz_c=dz_c_t_i,
                                u_star=ust_cp_t, sfc_buoy_flux=buoy_cp_t, tau_x_sfc=tx_cp_t, tau_y_sfc=ty_cp_t,
                                shf_sfc=shf_cp_t, evap_sfc=evap_cp_t, dt=dt,
                                return_hydrometeors=True, do_sat_adj=False, return_km_kh=False,
                            )
                            _, ex_mt, temp_mt = diagnose_pressure_temperature(rho_tp, thm_mt, qv_mt)
                            if _use_ms24_t and _ms24_t is not None and sst_ms24_t_i is not None:
                                _sfc_d_map = _build_microsurface_teacher_sfc_and_w(
                                    _ms24_t, sub_c, t_idx_i,
                                    shf_tl_t, evap_tl_t, tx_tl_t, ty_tl_t, ust_tl_t, buoy_tl_t,
                                    sst_ms24_t_i, tx_cp_t, ty_cp_t, f_t_i,
                                    uhn_t[0], vhn_t[0], z_c_t_i - z_w_t_i[0:1],
                                    float(dt), e_eddy_t=eeddy_ms24_t_i,
                                )
                            else:
                                _sfc_d_map = {
                                    "shf": _tile3d_to_crm3d(shf_tl_t, to_full=True),
                                    "evap": _tile3d_to_crm3d(evap_tl_t, to_full=True),
                                    "tau_x": _tile3d_to_crm3d(tx_tl_t, to_full=True),
                                    "tau_y": _tile3d_to_crm3d(ty_tl_t, to_full=True),
                                    "u_star": _tile3d_to_crm3d(ust_tl_t, to_full=True),
                                    "buoy_flux": _tile3d_to_crm3d(buoy_tl_t, to_full=True),
                                }
                            _z_dum = _sfc_d_map["shf"]
                            sub_sfc_t_cg = SurfaceFluxDiagnostics(
                                shf=_sfc_d_map["shf"], lhf=_z_dum, evap=_sfc_d_map["evap"],
                                tau_x=_sfc_d_map["tau_x"], tau_y=_sfc_d_map["tau_y"],
                                u_star=_sfc_d_map["u_star"], buoy_flux=_sfc_d_map["buoy_flux"],
                                alb_vis_dir=_z_dum, alb_vis_dif=_z_dum, alb_nir_dir=_z_dum, alb_nir_dif=_z_dum,
                                t_rad_sfc=_z_dum, emiss_sfc=_z_dum, d_disp=_z_dum, z0m=_z_dum,
                                runoff_total=_z_dum, runoff_ice=_z_dum, gpp=_z_dum, f_seaice=_z_dum, f_snow_land=_z_dum,
                            )
                            qd_tin = q_dust_t_i.unsqueeze(-1).unsqueeze(-1).expand(nz, n_pool_act, ny_full, nx_full) if q_dust_t_i is not None else None
                            if ccn_3d_t_i is not None:
                                ccn_tin = ccn_3d_t_i.unsqueeze(-1).unsqueeze(-1).expand(nz, n_pool_act, ny_full, nx_full)
                            elif ccn_a_t_i is not None:
                                ccn_tin = ccn_a_t_i.view(n_pool_act, 1, 1).expand(n_pool_act, ny_full, nx_full)
                            else:
                                ccn_tin = None
                            inp_bc_tin = inp_bc_t_i.unsqueeze(-1).unsqueeze(-1).expand(nz, n_pool_act, ny_full, nx_full) if inp_bc_t_i is not None else None
                            _az_cg = (
                                compute_crm_curtain_azimuth(
                                    t_idx_i, uhn_t, vhn_t, z_c_t_i,
                                    mode=str(getattr(cfg, "crm_orientation_mode", "random")),
                                )
                                if (int(ny_full) == 1 and int(nx_full) > 1)
                                else None
                            )
                            _u_crm_pre_m = mean_2d(sub_c.u)
                            _v_crm_pre_m = mean_2d(sub_c.v)
                            sp_t_cg = step_crm_physics_and_dynamics(
                                crm=sub_c, vgrid=vgrid, dt_crm=dt, n_dyn_substeps=n_crm_dyn_eff,
                                u_host_target=uhn_t, v_host_target=vhn_t, tau_sp_mom=dt,
                                dtheta_m_ls_dt=dthm_t_ls, dq_n_ls_dt=dqn_t_ls,
                                sfc_fluxes=sub_sfc_t_cg, rad_heating_k_s=qrad_pool_i,
                                z_c_col=z_c_t_i, z_w_col=z_w_t_i, dz_c_col=dz_c_t_i,
                                microphysics_scheme=cfg.microphysics_scheme,
                                is_ocean_sub=_tile3d_to_crm3d(is_ocn_t_i, to_full=True),
                                u_sfc_sub=_tile3d_to_crm3d(usfc_t_i, to_full=True),
                                q_dust_sub=qd_tin, k_top_crm=k_top_crm_sp, ccn_aero_sub=ccn_tin, inp_bc_sub=inp_bc_tin,
                                enable_2d_crm_cmt=bool(cfg.enable_2d_crm_cmt),
                                crm_azimuth_rad=_az_cg,
                                return_updraft_diag=True,
                            )
                            gw_tx_t_cg = sp_t_cg.gw_tau_x if sp_t_cg.gw_tau_x is not None else torch.zeros_like(sp_t_cg.precip_rain)
                            gw_ty_t_cg = sp_t_cg.gw_tau_y if sp_t_cg.gw_tau_y is not None else torch.zeros_like(sp_t_cg.precip_rain)
                            pr_r_cg, pr_s_cg, pr_rs_cg, pr_ss_cg, _post_m_cg, gw_tx_t_cg, gw_ty_t_cg, ok_t_cg = _sanitize_and_post_means_shadow_crm(
                                sub_c, athm_t, aqn_t, aqp_t, aqv_t, aqc_t, aqi_t, uhn_t, vhn_t,
                                sp_t_cg.precip_rain, sp_t_cg.precip_snow,
                                sp_t_cg.precip_rain_sub, sp_t_cg.precip_snow_sub,
                                rho_fb=arho_t, gw_tx=gw_tx_t_cg, gw_ty=gw_ty_t_cg,
                            )
                            rt_m, thm_po, qn_po, qp_po, qv_po, qc_po, qi_po, u_po, v_po, f_cl_t = _post_m_cg
                            # Remove CRM host-velocity relaxation residual (tau_sp_mom = dt) for exact Teacher-Student parity
                            _alpha_m_rel = -math.expm1(-1.0)
                            _u_after_rel = (1.0 - _alpha_m_rel) * _u_crm_pre_m + _alpha_m_rel * uhn_t
                            _v_after_rel = (1.0 - _alpha_m_rel) * _v_crm_pre_m + _alpha_m_rel * vhn_t
                            _u_po_adj = uhn_t + (u_po - _u_after_rel)
                            _v_po_adj = vhn_t + (v_po - _v_after_rel)
                            u_po = torch.where(ok_t_cg.unsqueeze(0), _u_po_adj, u_mt) if ok_t_cg is not None else _u_po_adj
                            v_po = torch.where(ok_t_cg.unsqueeze(0), _v_po_adj, v_mt) if ok_t_cg is not None else _v_po_adj
                            if pr_rs_cg is not None and pr_ss_cg is not None:
                                rn_tl = _crm3d_to_tile3d(pr_rs_cg, from_full=True)
                                sn_tl = _crm3d_to_tile3d(pr_ss_cg, from_full=True)
                                f_pr_t = mean_2d(((pr_rs_cg + pr_ss_cg) > 1.0e-7).to(aqn_t.dtype))
                            else:
                                rn_tl = pr_r_cg.unsqueeze(-1).unsqueeze(-1).expand(-1, ny_t, nx_t)
                                sn_tl = pr_s_cg.unsqueeze(-1).unsqueeze(-1).expand(-1, ny_t, nx_t)
                                f_pr_t = ((pr_r_cg + pr_s_cg) > 1.0e-7).to(aqn_t.dtype)
                            m_org_cp = torch.clamp(conv_m_t_i[:, 1] / 2.5, min=0.0, max=1.0)
                            buoy_cbl_cp = _compute_lagged_cbl_buoyancy(buoy_cp_t, conv_m_t_i[:, 2])
                            _qpl_t_cg = (
                                torch.where(ok_t_cg.unsqueeze(0), torch.nan_to_num(sp_t_cg.q_out_plume_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t_cg.q_out_plume_diag))
                                if (ok_t_cg is not None and sp_t_cg.q_out_plume_diag is not None)
                                else sp_t_cg.q_out_plume_diag
                            )
                            _qtot_t_cg = (
                                torch.where(ok_t_cg.unsqueeze(0), torch.nan_to_num(sp_t_cg.q_out_tot_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t_cg.q_out_tot_diag))
                                if (ok_t_cg is not None and sp_t_cg.q_out_tot_diag is not None)
                                else sp_t_cg.q_out_tot_diag
                            )
                            _mup_t_cg = (
                                torch.where(ok_t_cg.unsqueeze(0), torch.nan_to_num(sp_t_cg.m_up_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t_cg.m_up_diag))
                                if (ok_t_cg is not None and sp_t_cg.m_up_diag is not None)
                                else sp_t_cg.m_up_diag
                            )
                            _qpnet_t_cg = (
                                torch.where(ok_t_cg.unsqueeze(0), torch.nan_to_num(sp_t_cg.q_precip_net_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t_cg.q_precip_net_diag))
                                if (ok_t_cg is not None and sp_t_cg.q_precip_net_diag is not None)
                                else sp_t_cg.q_precip_net_diag
                            )
                            cp_t, cs_t, tp_t, ts_t = pack_teacher_context_and_targets(
                                rho_tp, dz_c_t_i, ex_mt, temp_mt[0],
                                thm_mt, qn_mt, qp_tp, qc_mt, qi_mt, u_mt, v_mt,
                                z_sfc_t_i, z_sfc_t_i, z_sfc_t_i, z_sfc_t_i,
                                thm_po, qn_po, qp_po, qc_po, qi_po, u_po, v_po,
                                pr_r_cg, pr_s_cg, f_cl_t, f_pr_t,
                                buoy_flux_sfc=buoy_cbl_cp, m_org=m_org_cp,
                                rho_post=rt_m,
                                q_out_plume_tgt=_qpl_t_cg,
                                q_out_tot_tgt=_qtot_t_cg,
                                m_up_tgt=_mup_t_cg,
                                q_precip_net_tgt=_qpnet_t_cg,
                            )
                            th0_tl = _crm3d_to_tile3d(sub_c.theta_m[0], from_full=True)
                            qv0_tl = _crm3d_to_tile3d(sub_c.q_v[0], from_full=True)
                            u0_c_tl, v0_c_tl = _center_crm_uv0(sub_c.u[0], sub_c.v[0])
                            u0_tl = _crm3d_to_tile3d(u0_c_tl, from_full=True)
                            v0_tl = _crm3d_to_tile3d(v0_c_tl, from_full=True)
                            tmaps_t, hmap_t = extract_spatial_targets(
                                _crm4d_to_tile4d(sub_c.q_c, from_full=True),
                                _crm4d_to_tile4d(sub_c.q_i, from_full=True),
                                rn_tl, sn_tl, rho_tp * dz_c_t_i,
                                thm0_3d=th0_tl, qv0_3d=qv0_tl, u0_3d=u0_tl, v0_3d=v0_tl,
                            )
                            _p_core_cur = (
                                sub_c.rho_d, sub_c.u, sub_c.v, sub_c.w, sub_c.theta_m,
                                sub_c.q_n, sub_c.q_p, sub_c.q_v, sub_c.q_c, sub_c.q_i, sub_c.qke,
                            )
                            for _p_dst, _p_src in zip(p_core_i, _p_core_cur):
                                if _p_src.data_ptr() != _p_dst.data_ptr():
                                    _p_dst.copy_(_p_src)
                            p_core_out = list(p_core_i)
                            p_opt_out = []
                            for _p_dst, _ak in zip(p_opt_i, _opt_crm_keys):
                                _p_src = getattr(sub_c, _ak)
                                if _p_src.data_ptr() != _p_dst.data_ptr():
                                    _p_dst.copy_(_p_src)
                                p_opt_out.append(_p_dst)
                            return [
                                x_t, cp_t, cs_t, tp_t, ts_t, tmaps_t, hmap_t, smaps_t_pre,
                                rn_tl, sn_tl, th0_tl, qv0_tl,
                                thm_po, qn_po, qc_po, qi_po, u_po, v_po, pr_r_cg, pr_s_cg, f_cl_t,
                                rho_tp, ex_mt, temp_mt[0], thm_mt, qn_mt, qp_tp, qc_mt, qi_mt, u_mt, v_mt,
                            ] + p_core_out + p_opt_out + [rt_m, qp_po, qv_po, gw_tx_t_cg, gw_ty_t_cg, ok_t_cg]

                        _shf_cp_all = _sub_to_cell(sfc_diag_sub.shf, nc, n_sub)
                        _lhf_cp_all = _sub_to_cell(sfc_diag_sub.lhf, nc, n_sub)
                        _evap_cp_all = _sub_to_cell(sfc_diag_sub.evap, nc, n_sub)
                        _tx_cp_all = _sub_to_cell(sfc_diag_sub.tau_x, nc, n_sub)
                        _ty_cp_all = _sub_to_cell(sfc_diag_sub.tau_y, nc, n_sub)
                        _ust_cp_all = _sub_to_cell(sfc_diag_sub.u_star, nc, n_sub)
                        _usfc_all = torch.hypot(u_sub_post, v_sub_post).reshape(nc, ny_t, nx_t)
                        _is_ocn_tile_all = (sfc_sub.surf_type == SURF_OCEAN).reshape(nc, ny_t, nx_t)
                        _shf_tl_t = sfc_diag_sub.shf.reshape(nc, ny_t, nx_t).index_select(0, t_idx).contiguous()
                        _lhf_tl_t = sfc_diag_sub.lhf.reshape(nc, ny_t, nx_t).index_select(0, t_idx).contiguous()
                        _evap_tl_t = sfc_diag_sub.evap.reshape(nc, ny_t, nx_t).index_select(0, t_idx).contiguous()
                        _tx_tl_t = sfc_diag_sub.tau_x.reshape(nc, ny_t, nx_t).index_select(0, t_idx).contiguous()
                        _ty_tl_t = sfc_diag_sub.tau_y.reshape(nc, ny_t, nx_t).index_select(0, t_idx).contiguous()
                        _ust_tl_t = sfc_diag_sub.u_star.reshape(nc, ny_t, nx_t).index_select(0, t_idx).contiguous()
                        _buoy_tl_t = sfc_diag_sub.buoy_flux.reshape(nc, ny_t, nx_t).index_select(0, t_idx).contiguous()
                        _trad_tl_t = sfc_diag_sub.t_rad_sfc.reshape(nc, ny_t, nx_t).index_select(0, t_idx).contiguous()
                        _albv_tl_t = sfc_diag_sub.alb_vis_dir.reshape(nc, ny_t, nx_t).index_select(0, t_idx).contiguous()
                        _dz_c_t_copy = atmos.dz_c.index_select(1, t_idx).contiguous()
                        _z_c_t_copy = atmos.z_c.index_select(1, t_idx).contiguous()
                        _z_w_t_copy = atmos.z_w.index_select(1, t_idx).contiguous()
                        _async_tea_in = [
                            _shf_tl_t, _lhf_tl_t, _evap_tl_t, _tx_tl_t, _ty_tl_t, _ust_tl_t, _buoy_tl_t, _trad_tl_t, _albv_tl_t,
                            atmos.rho_d.index_select(1, t_idx).contiguous(),
                            atmos.theta_m.index_select(1, t_idx).contiguous(),
                            atmos.q_n.index_select(1, t_idx).contiguous(),
                            atmos.q_p.index_select(1, t_idx).contiguous(),
                            atmos.q_v.index_select(1, t_idx).contiguous(),
                            atmos.q_c.index_select(1, t_idx).contiguous(),
                            atmos.q_i.index_select(1, t_idx).contiguous(),
                            u_host_new.index_select(1, t_idx).contiguous(),
                            v_host_new.index_select(1, t_idx).contiguous(),
                            dthm_ls.index_select(1, t_idx).contiguous(),
                            dqn_ls.index_select(1, t_idx).contiguous(),
                            _usfc_all.index_select(0, t_idx).contiguous(),
                            _shf_cp_all.index_select(0, t_idx).contiguous(),
                            _lhf_cp_all.index_select(0, t_idx).contiguous(),
                            _evap_cp_all.index_select(0, t_idx).contiguous(),
                            _tx_cp_all.index_select(0, t_idx).contiguous(),
                            _ty_cp_all.index_select(0, t_idx).contiguous(),
                            _ust_cp_all.index_select(0, t_idx).contiguous(),
                            buoy_cell_pre_sd.index_select(0, t_idx).contiguous(),
                            (sfc.surf_type == SURF_OCEAN).index_select(0, t_idx).contiguous(),
                            _is_ocn_tile_all.index_select(0, t_idx).contiguous(),
                            _dz_c_t_copy, _z_c_t_copy, _z_w_t_copy,
                            mesh.f_cell.index_select(0, t_idx).contiguous(),
                            sstruct_all_sd.index_select(0, t_idx).contiguous(),
                            _conv_mem_in.index_select(0, t_idx).contiguous(),
                            t_idx.clone(), pool.q_rad[:, :n_pool_act],
                            pool.crm.rho_d, pool.crm.u, pool.crm.v, pool.crm.w, pool.crm.theta_m,
                            pool.crm.q_n, pool.crm.q_p, pool.crm.q_v, pool.crm.q_c, pool.crm.q_i, pool.crm.qke,
                        ] + _opt_crm_vals
                        if _has_dust_t:
                            _async_tea_in.append(atmos.q_dust.index_select(1, t_idx).contiguous())
                        if _has_ccn_t:
                            assert ccn_aero_cell is not None
                            _async_tea_in.append(ccn_aero_cell.index_select(0, t_idx))
                        if _has_ccn3d_t:
                            _async_tea_in.append(ccn_aero_3d.index_select(1, t_idx).contiguous())
                        if _has_inp_bc_t:
                            _async_tea_in.append(inp_bc_3d.index_select(1, t_idx).contiguous())
                        if _use_ms24_t:
                            _async_tea_in.append(_sst_all_ms24.index_select(0, t_idx).contiguous())
                            _async_tea_in.append(_e_eddy_all_ms24.index_select(0, t_idx).contiguous())

                        _async_tea_key = (
                            "super_ossp_async_teacher",
                            id(mesh), id(vgrid), int(atmos.z_c.data_ptr()), nz, nc, n_pool_act, ny_full, nx_full, ny_t, nx_t,
                            round(float(dt), 6), round(float(_shadow_alpha), 6), int(n_crm_dyn_eff), str(cfg.microphysics_scheme), k_top_crm_sp,
                            _has_dust_t, _has_ccn_t, _has_ccn3d_t, _has_inp_bc_t, _opt_crm_keys,
                            bool(cfg.enable_2d_crm_cmt), bool(cfg.enable_crm_rk3_tracer_transport), bool(cfg.enable_crm_ws3_vertical_momentum), str(getattr(cfg, "crm_orientation_mode", "random")).strip().lower(), _use_ms24_t,
                        )
                        _do_lt_async = bool(cfg.enable_lightning)
                        _lscheme_async = str(getattr(cfg, "lightning_scheme", "diagnostic")).strip().lower()
                        _k_trop_lt_async = nz
                        _rotated_lt_flag = bool(getattr(pool, "_rotated_last_sync", True))
                        if _do_lt_async:
                            from aoba.lightning_explicit import (
                                init_lightning_self_distill_state,
                                run_ossp_teacher_3d_lightning_only,
                                sync_ossp_lightning_slots,
                            )

                            if model.lightning_distill is None:
                                model.lightning_distill = init_lightning_self_distill_state(device=atmos.rho_d.device)
                            _k_trop_lt_async = model.rad_cache.get("_k_trop_lt")
                            if _k_trop_lt_async is None:
                                _zc_cpu_lt = vgrid.zeta_c.detach().cpu()
                                _idx_tr_lt = torch.nonzero(_zc_cpu_lt <= 25000.0, as_tuple=False)
                                _k_trop_lt_async = min(int(_idx_tr_lt[-1].item()) + 2, nz) if int(_idx_tr_lt.numel()) > 0 else nz
                                model.rad_cache["_k_trop_lt"] = _k_trop_lt_async
                            model.explicit_lightning = sync_ossp_lightning_slots(
                                lightning_scheme=_lscheme_async,
                                explicit_state=model.explicit_lightning,
                                distill_state=model.lightning_distill,
                                teacher_crm=pool.crm,
                                t_idx=t_idx,
                                nc=nc,
                                nz=nz,
                                any_slot_rotated=_rotated_lt_flag,
                            )

                        _dev_tea = atmos.rho_d.device
                        _use_cuda_tea_stream = bool(_dev_tea.type == "cuda" and torch.cuda.is_available() and _enable_async_tea)
                        _lt_pre_res = None
                        _ev_done_tea = None
                        if _use_cuda_tea_stream:
                            _tea_stream = getattr(pool, "_teacher_cuda_stream", None)
                            if _tea_stream is None or _tea_stream.device != _dev_tea:
                                _tea_stream = torch.cuda.Stream(device=_dev_tea)
                                pool._teacher_cuda_stream = _tea_stream  # type: ignore[attr-defined]
                            _ev_in_tea = getattr(pool, "_tea_ev_in", None) or torch.cuda.Event()
                            _ev_done_tea = getattr(pool, "_tea_ev_done", None) or torch.cuda.Event()
                            pool._tea_ev_in = _ev_in_tea  # type: ignore[attr-defined]
                            pool._tea_ev_done = _ev_done_tea  # type: ignore[attr-defined]
                            _ev_in_tea.record(torch.cuda.current_stream(_dev_tea))
                            from aoba.kernels import _CRM_WS_CACHE
                            from aoba.kernels_extra import (
                                _FCT_MULTI_WS_CACHE,
                                _FCT_QUAD_WS_CACHE,
                                _FCT_WS_CACHE,
                                _SGS_WS_CACHE,
                            )

                            _dev_idx_tea = _dev_tea.index if _dev_tea.index is not None else 0
                            _tea_ws_caches = (
                                _CRM_WS_CACHE,
                                _FCT_WS_CACHE,
                                _FCT_QUAD_WS_CACHE,
                                _FCT_MULTI_WS_CACHE,
                                _SGS_WS_CACHE,
                            )
                            _crm_ws_tea = [
                                wv
                                for _wc in _tea_ws_caches
                                for wk, wv in _wc.items()
                                if isinstance(wk, tuple) and len(wk) >= 2 and wk[0] == "cuda" and wk[1] == _dev_idx_tea
                            ]
                            _record_cuda_tensors_on_stream(
                                (
                                    _async_tea_in,
                                    model.explicit_lightning,
                                    atmos.z_c,
                                    atmos.dz_c,
                                    mesh.area_cell,
                                    pool.crm,
                                    _crm_ws_tea,
                                ),
                                _tea_stream,
                            )
                            with torch.cuda.stream(_tea_stream):
                                _tea_stream.wait_event(_ev_in_tea)
                                _tea_out = run_cuda_graph_cached(
                                    _async_tea_key, _async_tea_in, _super_ossp_async_teacher_body,
                                    warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"ossp_async_teacher_{_m_cg_uid}",
                                )
                                _lt_pre_res_rec = None
                                if _do_lt_async:
                                    get_obj_cuda_graph_uid(pool.crm)
                                    _lt_tea_view = copy.copy(pool.crm)
                                    _p_c_tea = _tea_out[31:42]
                                    (
                                        _lt_tea_view.rho_d, _lt_tea_view.u, _lt_tea_view.v, _lt_tea_view.w, _lt_tea_view.theta_m,
                                        _lt_tea_view.q_n, _lt_tea_view.q_p, _lt_tea_view.q_v, _lt_tea_view.q_c, _lt_tea_view.q_i, _lt_tea_view.qke,
                                    ) = _p_c_tea
                                    for _ok_lt, _ov_lt in zip(_opt_crm_keys, _tea_out[42 : 42 + len(_opt_crm_keys)]):
                                        setattr(_lt_tea_view, _ok_lt, _ov_lt)
                                    _lt_pre_res = run_ossp_teacher_3d_lightning_only(
                                        lightning_scheme=_lscheme_async,
                                        explicit_state=model.explicit_lightning,
                                        teacher_crm=_lt_tea_view,
                                        t_idx=_async_tea_in[36],
                                        z_c_host=atmos.z_c,
                                        dz_c_host=atmos.dz_c,
                                        area_cell=mesh.area_cell,
                                        dx_crm=float(cfg.crm_dx),
                                        dt=float(dt),
                                    )
                                    _lt_pre_res_rec = _lt_pre_res
                                _crm_ws_tea_post = [
                                    wv
                                    for _wc in _tea_ws_caches
                                    for wk, wv in _wc.items()
                                    if isinstance(wk, tuple) and len(wk) >= 2 and wk[0] == "cuda" and wk[1] == _dev_idx_tea
                                ]
                                _record_cuda_tensors_on_stream(
                                    (_tea_out, _lt_pre_res_rec, _crm_ws_tea_post),
                                    _tea_stream,
                                )
                                _ev_done_tea.record(_tea_stream)
                        else:
                            if can_use_cuda_graph(_dev_tea) and not is_in_cuda_graph_capture_or_prep(_dev_tea):
                                _tea_out = run_cuda_graph_cached(
                                    _async_tea_key, _async_tea_in, _super_ossp_async_teacher_body,
                                    warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True,
                                    pool_tag=f"ossp_async_teacher_{_m_cg_uid}",
                                )
                            else:
                                _tea_out = _super_ossp_async_teacher_body(_async_tea_in)
                            if _do_lt_async:
                                _lt_tea_view_s = copy.copy(pool.crm)
                                (
                                    _lt_tea_view_s.rho_d, _lt_tea_view_s.u, _lt_tea_view_s.v, _lt_tea_view_s.w, _lt_tea_view_s.theta_m,
                                    _lt_tea_view_s.q_n, _lt_tea_view_s.q_p, _lt_tea_view_s.q_v, _lt_tea_view_s.q_c, _lt_tea_view_s.q_i, _lt_tea_view_s.qke,
                                ) = _tea_out[31:42]
                                for _ok_lt, _ov_lt in zip(_opt_crm_keys, _tea_out[42 : 42 + len(_opt_crm_keys)]):
                                    setattr(_lt_tea_view_s, _ok_lt, _ov_lt)
                                _lt_pre_res = run_ossp_teacher_3d_lightning_only(
                                    lightning_scheme=_lscheme_async,
                                    explicit_state=model.explicit_lightning,
                                    teacher_crm=_lt_tea_view_s,
                                    t_idx=_async_tea_in[36],
                                    z_c_host=atmos.z_c,
                                    dz_c_host=atmos.dz_c,
                                    area_cell=mesh.area_cell,
                                    dx_crm=float(cfg.crm_dx),
                                    dt=float(dt),
                                )

                        _buoy_lt_async = (
                            _compute_lagged_cbl_buoyancy(
                                buoy_cell_pre_sd,
                                get_convective_memory_features(model.crm_distill, buoy_cell_pre_sd)[:, 2],
                            )
                            if model.crm_distill is not None
                            else buoy_cell_pre_sd
                        )
                        model.rad_cache["_pending_async_teacher"] = {
                            "dev": _dev_tea,
                            "ev_done": _ev_done_tea,
                            "tea_out": _tea_out,
                            "opt_keys": _opt_crm_keys,
                            "t_idx": t_idx.clone(),
                            "s_idx": s_idx.clone(),
                            "n_pool_act": n_pool_act,
                            "nc": nc,
                            "dt": float(dt),
                            "step_count": int(model.step_count),
                            "k_top_crm_sp": k_top_crm_sp,
                            "zero_t": zero_sfc_sd.index_select(0, t_idx).clone(),
                            "buoy_t": _async_tea_in[27],
                            "m_org_t": m_org_sd.index_select(0, t_idx).clone(),
                            "shf_t": _shf_tl_t,
                            "evap_t": _evap_tl_t,
                            "land_mask_t": (sfc_sub.surf_type.reshape(nc, ny_t, nx_t)[t_idx] == SURF_LAND).clone(),
                            "dz_c_t": _dz_c_t_copy,
                            "do_lightning": _do_lt_async,
                            "lscheme": _lscheme_async,
                            "rotated_flag": _rotated_lt_flag,
                            "lt_pre": _lt_pre_res,
                            "cohort": (t_idx, s_idx, n_pool_act),
                            "n_base_lt": getattr(model.crm_distill, "last_n_base", None),
                            "strat_mask_lt": _get_pool_strat_mask(pool, model.crm_distill, n_pool_act, t_idx.device),
                            "rho_h": atmos.rho_d,
                            "thm_h": atmos.theta_m,
                            "qv_h": atmos.q_v,
                            "qc_h": atmos.q_c,
                            "qi_h": atmos.q_i,
                            "qp_h": atmos.q_p,
                            "zc_h": atmos.z_c,
                            "dzc_h": atmos.dz_c,
                            "rain_h3d": rain_3d,
                            "snow_h3d": snow_3d,
                            "buoy_h": _buoy_lt_async,
                            "ny_out": int(crm.rho_d.shape[-2]),
                            "nx_out": int(crm.rho_d.shape[-1]),
                            "k_trop_lt": _k_trop_lt_async,
                            "ccn_h": ccn_aero_cell,
                        }

                    sfc_diag_tile = {
                        "shf": sfc_diag_sub.shf.reshape(nc, ny_t, nx_t),
                        "evap": sfc_diag_sub.evap.reshape(nc, ny_t, nx_t),
                    }
                    _use_split_lt = True
                    lt_teacher_crm = pool.crm
                    lt_t_idx = t_idx
                    lt_s_idx = s_idx
                    lt_rain_t = None
                    lt_snow_t = None
                    lt_post_means = None
                def _super_ossp_pre_teacher_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                    (
                        q_rad_s_i, shf_s_i, lhf_s_i, evap_s_i, buoy_s_i, ust_s_i,
                        tx_s_i, ty_s_i, trad_s_i, albv_s_i,
                        arho_i, athm_i, aqn_i, aqp_i, aqv_i, aqc_i, aqi_i,
                        cqn_i, cw_i, cthm0_i, cqv0_i, cqke_mean_i,
                        uhn_i, vhn_i, dthm_i, dqn_i, usub_i, vsub_i,
                        t_idx_i, conv_m_i, qrad_pool_i,
                    ) = inp[:31]
                    usfc_t_i = torch.hypot(usub_i, vsub_i).reshape(nc, ny_t, nx_t)
                    p_core_i = inp[31:42]
                    p_opt_i = inp[42 : 42 + len(_opt_crm_keys)]
                    _next_i = 42 + len(_opt_crm_keys)
                    q_dust_i = inp[_next_i] if _has_dust_t else None
                    if _has_dust_t:
                        _next_i += 1
                    ccn_a_i = inp[_next_i] if _has_ccn_t else None
                    if _has_ccn_t:
                        _next_i += 1
                    ccn_3d_i = inp[_next_i] if _has_ccn3d_t else None
                    if _has_ccn3d_t:
                        _next_i += 1
                    inp_bc_i = inp[_next_i] if _has_inp_bc_t else None
                    if _has_inp_bc_t:
                        _next_i += 1
                    sst_ms24_i = inp[_next_i] if _use_ms24_t else None
                    eeddy_ms24_i = inp[_next_i + 1] if _use_ms24_t else None

                    qr_cp = q_rad_s_i if int(q_rad_s_i.shape[-1]) == nc else _sub_to_cell(q_rad_s_i, nc, _n_qrad_sub)
                    shf_cp = _sub_to_cell(shf_s_i, nc, n_sub)
                    lhf_cp = _sub_to_cell(lhf_s_i, nc, n_sub)
                    evap_cp = _sub_to_cell(evap_s_i, nc, n_sub)
                    buoy_cp = _sub_to_cell(buoy_s_i, nc, n_sub)
                    ust_cp = _sub_to_cell(ust_s_i, nc, n_sub)
                    tx_cp = _sub_to_cell(tx_s_i, nc, n_sub)
                    ty_cp = _sub_to_cell(ty_s_i, nc, n_sub)
                    is_ocn_cp = (sfc.surf_type == SURF_OCEAN)

                    shf_tl = shf_s_i.reshape(nc, ny_t, nx_t)
                    lhf_tl = lhf_s_i.reshape(nc, ny_t, nx_t)
                    evap_tl = evap_s_i.reshape(nc, ny_t, nx_t)
                    tx_tl = tx_s_i.reshape(nc, ny_t, nx_t)
                    ty_tl = ty_s_i.reshape(nc, ny_t, nx_t)
                    ust_tl = ust_s_i.reshape(nc, ny_t, nx_t)
                    buoy_tl = buoy_s_i.reshape(nc, ny_t, nx_t)
                    trad_tl = trad_s_i.reshape(nc, ny_t, nx_t)
                    albv_tl = albv_s_i.reshape(nc, ny_t, nx_t)

                    sstruct = compute_subgrid_structure_features(
                        shf_tl, lhf_tl, trad_tl, albv_tl, cqn_i, cw_i,
                        dx=dx_sfc_eff, dy=dy_sfc_eff, dx_sfc=dx_sfc_eff, dy_sfc=dy_sfc_eff,
                        skip_atmo_org=True,
                    )
                    sstruct = sstruct.clone()
                    sstruct[t_idx_i, 12:16] = compute_pool_org_invariants(
                        p_core_i[5], p_core_i[3], dx=float(cfg.crm_dx), dy=float(cfg.crm_dx),
                    )
                    smaps = extract_subgrid_spatial_maps(
                        shf_tl, lhf_tl, trad_tl, albv_tl,
                        _crm4d_to_tile4d(cqn_i), _crm4d_to_tile4d(cw_i),
                        thm0_3d=_crm3d_to_tile3d(cthm0_i), qv0_3d=_crm3d_to_tile3d(cqv0_i),
                    )
                    x_all, ex_all, _ = extract_crm_distill_features(
                        arho_i, athm_i, aqv_i, aqc_i, aqi_i, aqp_i,
                        uhn_i, vhn_i, atmos.dz_c, dthm_i, dqn_i, qr_cp,
                        shf_cp, lhf_cp, ust_cp, tx_cp, ty_cp,
                        is_ocn_cp, mesh.f_cell, dt,
                        subgrid_struct=sstruct, conv_memory=conv_m_i,
                        ccn_aero_m3=(ccn_3d_i if ccn_3d_i is not None else ccn_a_i),
                        q_dust=q_dust_i,
                        inp_bc=inp_bc_i,
                        k_top_crm=k_top_crm_sp,
                    )
                    thm_pls = athm_i + dt * qr_cp * (1.0 + C.RV_OVER_RD * aqv_i) / torch.clamp(ex_all, min=1.0e-3)
                    qke_hi = cqke_mean_i
                    u_m, v_m, thm_m, qn_m, qke_m, _, kh_m, qv_m, qc_m, qi_m = step_mynn_level25(
                        rho_d=arho_i, u=uhn_i, v=vhn_i, theta_m_c=thm_pls,
                        q_n=aqn_i, q_v=aqv_i, q_c=aqc_i, q_i=aqi_i, qke=qke_hi,
                        z_c=atmos.z_c, z_w=atmos.z_w, dz_c=atmos.dz_c,
                        u_star=ust_cp, sfc_buoy_flux=buoy_cp, tau_x_sfc=tx_cp, tau_y_sfc=ty_cp,
                        shf_sfc=shf_cp, evap_sfc=evap_cp, dt=dt,
                        return_hydrometeors=True, do_sat_adj=False, return_km_kh=_want_kh_iso,
                    )
                    pres_m, ex_m, temp_m = diagnose_pressure_temperature(arho_i, thm_m, qv_m)
                    z_sfc = torch.zeros_like(shf_cp)

                    sub_c = copy.copy(pool.crm)
                    sub_c.rho_d = p_core_i[0]
                    sub_c.u = p_core_i[1]
                    sub_c.v = p_core_i[2]
                    sub_c.w = p_core_i[3]
                    sub_c.theta_m = p_core_i[4]
                    sub_c.q_n = p_core_i[5]
                    sub_c.q_p = p_core_i[6]
                    sub_c.q_v = p_core_i[7]
                    sub_c.q_c = p_core_i[8]
                    sub_c.q_i = p_core_i[9]
                    sub_c.qke = p_core_i[10]
                    for ak, av in zip(_opt_crm_keys, p_opt_i):
                        setattr(sub_c, ak, av)
                    dthm_t_ls = _shadow_ls_scale * dthm_i[:, t_idx_i]
                    dqn_t_ls = _shadow_ls_scale * dqn_i[:, t_idx_i]
                    if k_top_crm_sp is not None and 0 < int(k_top_crm_sp) < int(dthm_t_ls.shape[0]):
                        dthm_t_ls = dthm_t_ls.clone()
                        dqn_t_ls = dqn_t_ls.clone()
                        dthm_t_ls[k_top_crm_sp:] = 0.0
                        dqn_t_ls[k_top_crm_sp:] = 0.0
                    rho_tp, thm_tp, qn_tp, qp_tp, qc_tp, qi_tp, qv_tp, qke_tp = _reanchor_and_pre_means_shadow_crm(
                        sub_c,
                        arho_i[:, t_idx_i], athm_i[:, t_idx_i],
                        aqv_i[:, t_idx_i], aqc_i[:, t_idx_i], aqi_i[:, t_idx_i], aqp_i[:, t_idx_i],
                        uhn_i[:, t_idx_i], vhn_i[:, t_idx_i],
                        dthm_t_ls, dqn_t_ls,
                        k_top_crm=k_top_crm_sp,
                    )
                    sub_c.f_coriolis = mesh.f_cell[t_idx_i]
                    smaps_t_pre = extract_subgrid_spatial_maps(
                        shf_tl.index_select(0, t_idx_i), lhf_tl.index_select(0, t_idx_i),
                        trad_tl.index_select(0, t_idx_i), albv_tl.index_select(0, t_idx_i),
                        _crm4d_to_tile4d(sub_c.q_n, from_full=True), _crm4d_to_tile4d(sub_c.w, from_full=True),
                        thm0_3d=_crm3d_to_tile3d(sub_c.theta_m[0], from_full=True),
                        qv0_3d=_crm3d_to_tile3d(sub_c.q_v[0], from_full=True),
                    )
                    qrad_tc = mean_2d(qrad_pool_i)

                    x_t, ex_tp, _ = extract_crm_distill_features(
                        rho_tp, thm_tp, qv_tp, qc_tp, qi_tp, qp_tp,
                        uhn_i[:, t_idx_i], vhn_i[:, t_idx_i], atmos.dz_c[:, t_idx_i],
                        dthm_t_ls, dqn_t_ls, qrad_tc,
                        shf_cp[t_idx_i], lhf_cp[t_idx_i], ust_cp[t_idx_i],
                        tx_cp[t_idx_i], ty_cp[t_idx_i], is_ocn_cp[t_idx_i],
                        mesh.f_cell[t_idx_i], dt,
                        subgrid_struct=sstruct[t_idx_i], conv_memory=conv_m_i[t_idx_i],
                        ccn_aero_m3=(
                            ccn_3d_i[:, t_idx_i]
                            if ccn_3d_i is not None
                            else (ccn_a_i[t_idx_i] if ccn_a_i is not None else None)
                        ),
                        q_dust=(q_dust_i[:, t_idx_i] if q_dust_i is not None else None),
                        inp_bc=(inp_bc_i[:, t_idx_i] if inp_bc_i is not None else None),
                        k_top_crm=k_top_crm_sp,
                    )
                    thm_plst = thm_tp + dt * qrad_tc * (1.0 + C.RV_OVER_RD * qv_tp) / torch.clamp(ex_tp, min=1.0e-3)
                    u_mt, v_mt, thm_mt, qn_mt, _, _, _, qv_mt, qc_mt, qi_mt = step_mynn_level25(
                        rho_d=rho_tp, u=uhn_i[:, t_idx_i], v=vhn_i[:, t_idx_i], theta_m_c=thm_plst,
                        q_n=qn_tp, q_v=qv_tp, q_c=qc_tp, q_i=qi_tp, qke=qke_tp,
                        z_c=atmos.z_c[:, t_idx_i], z_w=atmos.z_w[:, t_idx_i], dz_c=atmos.dz_c[:, t_idx_i],
                        u_star=ust_cp[t_idx_i], sfc_buoy_flux=buoy_cp[t_idx_i],
                        tau_x_sfc=tx_cp[t_idx_i], tau_y_sfc=ty_cp[t_idx_i],
                        shf_sfc=shf_cp[t_idx_i], evap_sfc=evap_cp[t_idx_i], dt=dt,
                        return_hydrometeors=True, do_sat_adj=False, return_km_kh=False,
                    )
                    _, ex_mt, temp_mt = diagnose_pressure_temperature(rho_tp, thm_mt, qv_mt)

                    if _use_ms24_t and _ms24_t is not None and sst_ms24_i is not None:
                        _sfc_d_map = _build_microsurface_teacher_sfc_and_w(
                            _ms24_t, sub_c, t_idx_i,
                            shf_tl.index_select(0, t_idx_i), evap_tl.index_select(0, t_idx_i),
                            tx_tl.index_select(0, t_idx_i), ty_tl.index_select(0, t_idx_i),
                            ust_tl.index_select(0, t_idx_i), buoy_tl.index_select(0, t_idx_i),
                            sst_ms24_i.index_select(0, t_idx_i), tx_cp.index_select(0, t_idx_i),
                            ty_cp.index_select(0, t_idx_i), mesh.f_cell.index_select(0, t_idx_i),
                            uhn_i[0].index_select(0, t_idx_i), vhn_i[0].index_select(0, t_idx_i),
                            atmos.z_c.index_select(1, t_idx_i) - atmos.z_w.index_select(1, t_idx_i)[0:1],
                            float(dt),
                            e_eddy_t=(eeddy_ms24_i.index_select(0, t_idx_i) if eeddy_ms24_i is not None else None),
                        )
                    else:
                        _sfc_d_map = {
                            "shf": _tile3d_to_crm3d(shf_tl.index_select(0, t_idx_i), to_full=True),
                            "evap": _tile3d_to_crm3d(evap_tl.index_select(0, t_idx_i), to_full=True),
                            "tau_x": _tile3d_to_crm3d(tx_tl.index_select(0, t_idx_i), to_full=True),
                            "tau_y": _tile3d_to_crm3d(ty_tl.index_select(0, t_idx_i), to_full=True),
                            "u_star": _tile3d_to_crm3d(ust_tl.index_select(0, t_idx_i), to_full=True),
                            "buoy_flux": _tile3d_to_crm3d(buoy_tl.index_select(0, t_idx_i), to_full=True),
                        }
                    _z_dum = _sfc_d_map["shf"]
                    sub_sfc_t_cg = SurfaceFluxDiagnostics(
                        shf=_sfc_d_map["shf"],
                        lhf=_z_dum,
                        evap=_sfc_d_map["evap"],
                        tau_x=_sfc_d_map["tau_x"],
                        tau_y=_sfc_d_map["tau_y"],
                        u_star=_sfc_d_map["u_star"],
                        buoy_flux=_sfc_d_map["buoy_flux"],
                        alb_vis_dir=_z_dum,
                        alb_vis_dif=_z_dum,
                        alb_nir_dir=_z_dum,
                        alb_nir_dif=_z_dum,
                        t_rad_sfc=_z_dum,
                        emiss_sfc=_z_dum,
                        d_disp=_z_dum,
                        z0m=_z_dum,
                        runoff_total=_z_dum,
                        runoff_ice=_z_dum,
                        gpp=_z_dum,
                        f_seaice=_z_dum,
                        f_snow_land=_z_dum,
                    )
                    is_ocn_t_cg = (sfc_sub.surf_type == SURF_OCEAN).reshape(nc, ny_t, nx_t)
                    qd_tin = (
                        q_dust_i[:, t_idx_i].unsqueeze(-1).unsqueeze(-1).expand(nz, n_pool_act, ny_full, nx_full)
                        if q_dust_i is not None
                        else None
                    )
                    if ccn_3d_i is not None:
                        ccn_tin = ccn_3d_i[:, t_idx_i].unsqueeze(-1).unsqueeze(-1).expand(nz, n_pool_act, ny_full, nx_full)
                    elif ccn_a_i is not None:
                        ccn_tin = ccn_a_i[t_idx_i].view(n_pool_act, 1, 1).expand(n_pool_act, ny_full, nx_full)
                    else:
                        ccn_tin = None
                    inp_bc_tin = (
                        inp_bc_i[:, t_idx_i].unsqueeze(-1).unsqueeze(-1).expand(nz, n_pool_act, ny_full, nx_full)
                        if inp_bc_i is not None
                        else None
                    )
                    _az_cg = (
                        compute_crm_curtain_azimuth(
                            t_idx_i,
                            uhn_i[:, t_idx_i],
                            vhn_i[:, t_idx_i],
                            atmos.z_c[:, t_idx_i],
                            mode=str(getattr(cfg, "crm_orientation_mode", "random")),
                        )
                        if (int(ny_full) == 1 and int(nx_full) > 1)
                        else None
                    )
                    _u_h_cg = uhn_i[:, t_idx_i]
                    _v_h_cg = vhn_i[:, t_idx_i]
                    _u_crm_pre_m = mean_2d(sub_c.u)
                    _v_crm_pre_m = mean_2d(sub_c.v)
                    sp_t_cg = step_crm_physics_and_dynamics(
                        crm=sub_c, vgrid=vgrid, dt_crm=dt, n_dyn_substeps=n_crm_dyn_eff,
                        u_host_target=_u_h_cg, v_host_target=_v_h_cg, tau_sp_mom=dt,
                        dtheta_m_ls_dt=dthm_t_ls, dq_n_ls_dt=dqn_t_ls,
                        sfc_fluxes=sub_sfc_t_cg, rad_heating_k_s=qrad_pool_i,
                        z_c_col=atmos.z_c[:, t_idx_i], z_w_col=atmos.z_w[:, t_idx_i], dz_c_col=atmos.dz_c[:, t_idx_i],
                        microphysics_scheme=cfg.microphysics_scheme,
                        is_ocean_sub=_tile3d_to_crm3d(is_ocn_t_cg.index_select(0, t_idx_i), to_full=True),
                        u_sfc_sub=_tile3d_to_crm3d(usfc_t_i.index_select(0, t_idx_i), to_full=True),
                        q_dust_sub=qd_tin, k_top_crm=k_top_crm_sp, ccn_aero_sub=ccn_tin, inp_bc_sub=inp_bc_tin,
                        enable_2d_crm_cmt=bool(cfg.enable_2d_crm_cmt),
                        crm_azimuth_rad=_az_cg,
                        return_updraft_diag=True,
                    )
                    gw_tx_t_cg = sp_t_cg.gw_tau_x if sp_t_cg.gw_tau_x is not None else torch.zeros_like(sp_t_cg.precip_rain)
                    gw_ty_t_cg = sp_t_cg.gw_tau_y if sp_t_cg.gw_tau_y is not None else torch.zeros_like(sp_t_cg.precip_rain)
                    pr_r_cg, pr_s_cg, pr_rs_cg, pr_ss_cg, _post_m_cg, gw_tx_t_cg, gw_ty_t_cg, ok_t_cg = _sanitize_and_post_means_shadow_crm(
                        sub_c,
                        athm_i[:, t_idx_i], aqn_i[:, t_idx_i], aqp_i[:, t_idx_i],
                        aqv_i[:, t_idx_i], aqc_i[:, t_idx_i], aqi_i[:, t_idx_i],
                        _u_h_cg, _v_h_cg,
                        sp_t_cg.precip_rain, sp_t_cg.precip_snow,
                        sp_t_cg.precip_rain_sub, sp_t_cg.precip_snow_sub,
                        rho_fb=arho_i[:, t_idx_i],
                        gw_tx=gw_tx_t_cg,
                        gw_ty=gw_ty_t_cg,
                    )
                    rt_m, thm_po, qn_po, qp_po, qv_po, qc_po, qi_po, u_po, v_po, f_cl_t = _post_m_cg
                    # Remove CRM host-velocity relaxation residual (tau_sp_mom = dt) for exact Teacher-Student parity
                    _alpha_m_rel = -math.expm1(-1.0)
                    _u_after_rel = (1.0 - _alpha_m_rel) * _u_crm_pre_m + _alpha_m_rel * _u_h_cg
                    _v_after_rel = (1.0 - _alpha_m_rel) * _v_crm_pre_m + _alpha_m_rel * _v_h_cg
                    _u_po_adj = _u_h_cg + (u_po - _u_after_rel)
                    _v_po_adj = _v_h_cg + (v_po - _v_after_rel)
                    u_po = torch.where(ok_t_cg.unsqueeze(0), _u_po_adj, u_mt) if ok_t_cg is not None else _u_po_adj
                    v_po = torch.where(ok_t_cg.unsqueeze(0), _v_po_adj, v_mt) if ok_t_cg is not None else _v_po_adj
                    if pr_rs_cg is not None and pr_ss_cg is not None:
                        rn_tl = _crm3d_to_tile3d(pr_rs_cg, from_full=True)
                        sn_tl = _crm3d_to_tile3d(pr_ss_cg, from_full=True)
                        f_pr_t = mean_2d(((pr_rs_cg + pr_ss_cg) > 1.0e-7).to(aqn_i.dtype))
                    else:
                        rn_tl = pr_r_cg.unsqueeze(-1).unsqueeze(-1).expand(-1, ny_t, nx_t)
                        sn_tl = pr_s_cg.unsqueeze(-1).unsqueeze(-1).expand(-1, ny_t, nx_t)
                        f_pr_t = ((pr_r_cg + pr_s_cg) > 1.0e-7).to(aqn_i.dtype)
                    m_org_cp = torch.clamp(conv_m_i[:, 1] / 2.5, min=0.0, max=1.0)
                    buoy_cbl_cp = _compute_lagged_cbl_buoyancy(buoy_cp, conv_m_i[:, 2])
                    _qpl_t_cg2 = (
                        torch.where(ok_t_cg.unsqueeze(0), torch.nan_to_num(sp_t_cg.q_out_plume_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t_cg.q_out_plume_diag))
                        if (ok_t_cg is not None and sp_t_cg.q_out_plume_diag is not None)
                        else sp_t_cg.q_out_plume_diag
                    )
                    _qtot_t_cg2 = (
                        torch.where(ok_t_cg.unsqueeze(0), torch.nan_to_num(sp_t_cg.q_out_tot_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t_cg.q_out_tot_diag))
                        if (ok_t_cg is not None and sp_t_cg.q_out_tot_diag is not None)
                        else sp_t_cg.q_out_tot_diag
                    )
                    _mup_t_cg2 = (
                        torch.where(ok_t_cg.unsqueeze(0), torch.nan_to_num(sp_t_cg.m_up_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t_cg.m_up_diag))
                        if (ok_t_cg is not None and sp_t_cg.m_up_diag is not None)
                        else sp_t_cg.m_up_diag
                    )
                    _qpnet_t_cg2 = (
                        torch.where(ok_t_cg.unsqueeze(0), torch.nan_to_num(sp_t_cg.q_precip_net_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t_cg.q_precip_net_diag))
                        if (ok_t_cg is not None and sp_t_cg.q_precip_net_diag is not None)
                        else sp_t_cg.q_precip_net_diag
                    )
                    cp_t, cs_t, tp_t, ts_t = pack_teacher_context_and_targets(
                        rho_tp, atmos.dz_c[:, t_idx_i], ex_mt, temp_mt[0],
                        thm_mt, qn_mt, qp_tp, qc_mt, qi_mt, u_mt, v_mt,
                        z_sfc[t_idx_i], z_sfc[t_idx_i], z_sfc[t_idx_i], z_sfc[t_idx_i],
                        thm_po, qn_po, qp_po, qc_po, qi_po, u_po, v_po,
                        pr_r_cg, pr_s_cg, f_cl_t, f_pr_t,
                        buoy_flux_sfc=buoy_cbl_cp[t_idx_i],
                        m_org=m_org_cp[t_idx_i],
                        rho_post=rt_m,
                        q_out_plume_tgt=_qpl_t_cg2,
                        q_out_tot_tgt=_qtot_t_cg2,
                        m_up_tgt=_mup_t_cg2,
                        q_precip_net_tgt=_qpnet_t_cg2,
                    )
                    th0_tl = _crm3d_to_tile3d(sub_c.theta_m[0], from_full=True)
                    qv0_tl = _crm3d_to_tile3d(sub_c.q_v[0], from_full=True)
                    u0_c_tl, v0_c_tl = _center_crm_uv0(sub_c.u[0], sub_c.v[0])
                    u0_tl = _crm3d_to_tile3d(u0_c_tl, from_full=True)
                    v0_tl = _crm3d_to_tile3d(v0_c_tl, from_full=True)
                    tmaps_t, hmap_t = extract_spatial_targets(
                        _crm4d_to_tile4d(sub_c.q_c, from_full=True),
                        _crm4d_to_tile4d(sub_c.q_i, from_full=True),
                        rn_tl, sn_tl, rho_tp * atmos.dz_c[:, t_idx_i],
                        thm0_3d=th0_tl, qv0_3d=qv0_tl, u0_3d=u0_tl, v0_3d=v0_tl,
                    )
                    _p_core_cur = (
                        sub_c.rho_d, sub_c.u, sub_c.v, sub_c.w, sub_c.theta_m,
                        sub_c.q_n, sub_c.q_p, sub_c.q_v, sub_c.q_c, sub_c.q_i, sub_c.qke,
                    )
                    for _p_dst, _p_src in zip(p_core_i, _p_core_cur):
                        if _p_src.data_ptr() != _p_dst.data_ptr():
                            _p_dst.copy_(_p_src)
                    p_core_out = list(p_core_i)
                    p_opt_out = []
                    for _p_dst, _ak in zip(p_opt_i, _opt_crm_keys):
                        _p_src = getattr(sub_c, _ak)
                        if _p_src.data_ptr() != _p_dst.data_ptr():
                            _p_dst.copy_(_p_src)
                        p_opt_out.append(_p_dst)
                    return [
                        buoy_cp, x_all, smaps, ex_all,
                        u_m, v_m, thm_m, qn_m, qke_m, qv_m, qc_m, qi_m, pres_m, ex_m, temp_m, z_sfc,
                        x_t, cp_t, cs_t, tp_t, ts_t, tmaps_t, hmap_t, smaps_t_pre,
                        rn_tl, sn_tl, th0_tl, qv0_tl,
                        thm_po, qn_po, qc_po, qi_po, u_po, v_po, pr_r_cg, pr_s_cg, f_cl_t,
                        rho_tp, ex_mt, temp_mt[0], thm_mt, qn_mt, qp_tp, qc_mt, qi_mt, u_mt, v_mt,
                    ] + p_core_out + p_opt_out + ([kh_m] if _want_kh_iso else []) + [rt_m, qp_po, qv_po, gw_tx_t_cg, gw_ty_t_cg, ok_t_cg]

                if not _use_split_lt:
                    _in_qn_4 = _qn_mean_cache.unsqueeze(0) if (_has_stu_2d_cache and _qn_mean_cache is not None) else crm.q_n
                    _in_w_4 = _w_mean_cache.unsqueeze(0) if (_has_stu_2d_cache and _w_mean_cache is not None) else crm.w
                    _in_qke_2 = _qke_col_cache if (_has_stu_2d_cache and _qke_col_cache is not None) else mean_2d(crm.qke)
                    _q_rad_cell_in = model.rad_cache.get("q_rad_cell")
                    if _q_rad_cell_in is None or _q_rad_cell_in.shape != atmos.rho_d.shape:
                        _q_rad_cell_in = _sub_to_cell(q_rad_sub, nc, _n_qrad_sub)
                        model.rad_cache["q_rad_cell"] = _q_rad_cell_in
                    ossp_t_in = [
                        _q_rad_cell_in, sfc_diag_sub.shf, sfc_diag_sub.lhf, sfc_diag_sub.evap, sfc_diag_sub.buoy_flux, sfc_diag_sub.u_star,
                        sfc_diag_sub.tau_x, sfc_diag_sub.tau_y, sfc_diag_sub.t_rad_sfc, sfc_diag_sub.alb_vis_dir,
                        atmos.rho_d, atmos.theta_m, atmos.q_n, atmos.q_p, atmos.q_v, atmos.q_c, atmos.q_i,
                        _in_qn_4, _in_w_4, crm.theta_m[0], crm.q_v[0], _in_qke_2,
                        u_host_new, v_host_new, dthm_ls, dqn_ls, u_sub_post, v_sub_post,
                        t_idx, _conv_mem_in, pool.q_rad[:, :n_pool_act],
                        pool.crm.rho_d, pool.crm.u, pool.crm.v, pool.crm.w, pool.crm.theta_m,
                        pool.crm.q_n, pool.crm.q_p, pool.crm.q_v, pool.crm.q_c, pool.crm.q_i, pool.crm.qke,
                    ] + _opt_crm_vals + ([atmos.q_dust] if _has_dust_t else []) + ([ccn_aero_cell] if _has_ccn_t else []) + ([ccn_aero_3d] if _has_ccn3d_t else []) + ([inp_bc_3d] if _has_inp_bc_t else []) + ([_sst_all_ms24, _e_eddy_all_ms24] if _use_ms24_t else [])
                    ossp_t_key = (
                        "super_ossp_pre_teacher",
                        id(mesh), id(vgrid), int(atmos.z_c.data_ptr()), nz, nc, n_sub, n_pool_act, ny_full, nx_full, ny_t, nx_t,
                        round(float(dt), 6), round(float(_shadow_alpha), 6), str(cfg.microphysics_scheme), k_top_crm_sp,
                        _has_dust_t, _has_ccn_t, _has_ccn3d_t, _has_inp_bc_t, _opt_crm_keys,
                        bool(cfg.enable_2d_crm_cmt), bool(cfg.enable_crm_rk3_tracer_transport), bool(cfg.enable_crm_ws3_vertical_momentum), str(getattr(cfg, "crm_orientation_mode", "random")).strip().lower(), _want_kh_iso, _use_ms24_t,
                    )
                    ossp_t_out = run_cuda_graph_cached(
                        ossp_t_key, ossp_t_in, _super_ossp_pre_teacher_body,
                        warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"ossp_pre_teacher_{_m_cg_uid}",
                    )
                    (
                        buoy_cell_pre_sd, x_all_sd, sub_maps_all_sd, exner_all_sd,
                        u_mynn_sd, v_mynn_sd, thm_mynn_sd, qn_mynn_sd, qke_mynn_sd,
                        qv_mynn_sd, qc_mynn_sd, qi_mynn_sd, pres_mynn_sd, exner_mynn_sd, temp_mynn_sd, zero_sfc_sd,
                        x_train_t, ctx_p_t, ctx_s_t, tgt_p_t, tgt_s_t, tgt_maps_t, has_map_t, sub_maps_t_pre,
                        rain_t_tile, snow_t_tile, thm0_t_tile, qv0_t_tile,
                        thm_t_post, qn_t_post, qc_t_post, qi_t_post, u_t_post, v_t_post, sp_t_rain, sp_t_snow, f_cld_t,
                        rho_ctx_t, ex_ctx_t, t0_ctx_t, thm_ctx_t, qn_ctx_t, qp_ctx_t, qc_ctx_t, qi_ctx_t, u_ctx_t, v_ctx_t,
                    ) = ossp_t_out[:47]
                    (
                        pool.crm.rho_d, pool.crm.u, pool.crm.v, pool.crm.w, pool.crm.theta_m,
                        pool.crm.q_n, pool.crm.q_p, pool.crm.q_v, pool.crm.q_c, pool.crm.q_i, pool.crm.qke,
                    ) = ossp_t_out[47:58]
                    for _ok, _ov in zip(_opt_crm_keys, ossp_t_out[58 : 58 + len(_opt_crm_keys)]):
                        setattr(pool.crm, _ok, _ov)
                    kh_mynn_sd = ossp_t_out[-7] if _want_kh_iso else None
                    rho_t_mean, qp_t_post, qv_t_post, _gw_tx_t, _gw_ty_t, ok_t_post = ossp_t_out[-6:]
                    sub_crm_t = pool.crm
                    rho_pre_sd = atmos.rho_d
                    qp_pre_sd = atmos.q_p
                    sp_t = type("_SpT", (), {
                        "precip_rain": sp_t_rain, "precip_snow": sp_t_snow,
                        "gw_tau_x": _gw_tx_t, "gw_tau_y": _gw_ty_t,
                    })()
            else:
                q_rad_cell_pre = _sub_to_cell(q_rad_sub, nc, _n_qrad_sub)
                shf_cell_pre = _sub_to_cell(sfc_diag_sub.shf, nc, n_sub)
                lhf_cell_pre = _sub_to_cell(sfc_diag_sub.lhf, nc, n_sub)
                evap_cell_pre = _sub_to_cell(sfc_diag_sub.evap, nc, n_sub)
                buoy_cell_pre_sd = _sub_to_cell(sfc_diag_sub.buoy_flux, nc, n_sub)
                ustar_cell_pre = _sub_to_cell(sfc_diag_sub.u_star, nc, n_sub)
                tx_cell_pre = _sub_to_cell(sfc_diag_sub.tau_x, nc, n_sub)
                ty_cell_pre = _sub_to_cell(sfc_diag_sub.tau_y, nc, n_sub)
                is_ocn_cell_pre = (sfc.surf_type == SURF_OCEAN)
                rho_pre_sd = atmos.rho_d
                thm_pre_sd = atmos.theta_m
                qn_pre_sd = atmos.q_n
                qp_pre_sd = atmos.q_p
                qv_pre_sd = atmos.q_v
                qc_pre_sd = atmos.q_c
                qi_pre_sd = atmos.q_i
                _qn_sum_4_nc = _qn_mean_cache.unsqueeze(0) if (_has_stu_2d_cache and _qn_mean_cache is not None) else crm.q_n
                _w_sum_4_nc = _w_mean_cache.unsqueeze(0) if (_has_stu_2d_cache and _w_mean_cache is not None) else crm.w
                qke_pre_sd = (
                    _qke_col_cache.clone()
                    if (_has_stu_2d_cache and _qke_col_cache is not None)
                    else mean_2d(crm.qke)
                )
                dx_sfc_eff = float(cfg.crm_dx) * float(bx_full)
                dy_sfc_eff = float(cfg.crm_dx) * float(by_full)
                subgrid_struct_sd = compute_subgrid_structure_features(
                    sfc_diag_tile["shf"],
                    sfc_diag_tile["lhf"],
                    sfc_diag_tile["t_rad_sfc"],
                    sfc_diag_tile["alb_vis_dir"],
                    _qn_sum_4_nc,
                    _w_sum_4_nc,
                    dx=(dx_sfc_eff if has_pool else float(cfg.crm_dx)),
                    dy=(dy_sfc_eff if has_pool else float(cfg.crm_dx)),
                    dx_sfc=dx_sfc_eff,
                    dy_sfc=dy_sfc_eff,
                    skip_atmo_org=bool(_has_stu_2d_cache),
                )
                if has_pool and t_pool_idx is not None:
                    # Overwrite active teacher atmospheric organization invariants with true full-3D `(ny_full, nx_full)` stats
                    subgrid_struct_sd[t_pool_idx, 12:16] = compute_pool_org_invariants(
                        pool.crm.q_n[:, :n_pool_act],
                        pool.crm.w[:, :n_pool_act],
                        dx=float(cfg.crm_dx),
                        dy=float(cfg.crm_dx),
                    )
                if n_sub > 1:
                    sub_maps_all_sd = extract_subgrid_spatial_maps(
                        sfc_diag_tile["shf"],
                        sfc_diag_tile["lhf"],
                        sfc_diag_tile["t_rad_sfc"],
                        sfc_diag_tile["alb_vis_dir"],
                        _crm4d_to_tile4d(_qn_sum_4_nc),
                        _crm4d_to_tile4d(_w_sum_4_nc),
                        thm0_3d=_crm3d_to_tile3d(crm.theta_m[0]),
                        qv0_3d=_crm3d_to_tile3d(crm.q_v[0]),
                    )
                conv_mem_sd = get_convective_memory_features(model.crm_distill, buoy_cell_pre_sd)
                m_org_sd = torch.clamp(conv_mem_sd[:, 1] / 2.5, min=0.0, max=1.0)
                x_all_sd, exner_all_sd, temp_all_sd = extract_crm_distill_features(
                    rho_pre_sd, thm_pre_sd, qv_pre_sd, qc_pre_sd, qi_pre_sd, qp_pre_sd,
                    u_host_new, v_host_new, atmos.dz_c, dthm_ls, dqn_ls, q_rad_cell_pre,
                    shf_cell_pre, lhf_cell_pre, ustar_cell_pre, tx_cell_pre, ty_cell_pre,
                    is_ocn_cell_pre, mesh.f_cell, dt,
                    subgrid_struct=subgrid_struct_sd,
                    conv_memory=conv_mem_sd,
                    ccn_aero_m3=(ccn_aero_3d if ccn_aero_3d is not None else ccn_aero_cell),
                    q_dust=(atmos.q_dust if (cfg.enable_dust and atmos.q_dust is not None) else None),
                    inp_bc=inp_bc_3d,
                    k_top_crm=k_top_crm_sp,
                )
                thm_post_ls_sd = thm_pre_sd + dt * q_rad_cell_pre * (1.0 + C.RV_OVER_RD * qv_pre_sd) / torch.clamp(exner_all_sd, min=1.0e-3)
                sparse_warmup_crm = (ny > 1 and nx > 1 and m_crm > 100_000)
                if has_pool and t_pool_idx is not None and s_pool_idx is not None:
                    distill_sel = (t_pool_idx, s_pool_idx)
                else:
                    distill_sel = select_teacher_indices(model.crm_distill, allow_sparse_warmup=sparse_warmup_crm)

        lt_teacher_crm = None
        lt_t_idx = None
        lt_s_idx = None
        lt_rain_t = None
        lt_snow_t = None
        lt_post_means = None
        if distill_sel is not None and model.crm_distill is not None:
            if not _can_super_ossp_t:
                t_idx, s_idx = distill_sel
                rain_3d = rain_new_sub.reshape(nc, ny_t, nx_t)
                snow_3d = snow_new_sub.reshape(nc, ny_t, nx_t)

                # Operator-split OSSP baseline: advance stiff 1D vertical MYNN Level 2.5 PBL mixing and
                # surface flux injection analytically on all host columns (`[nz, nc]`, single fused tridiagonal
                # kernel) so surrogate columns preserve exact boundary-layer physics and unconditional vertical
                # stability while the neural surrogate emulates purely 3D convective transport and microphysics.
                buoy_cell_pre = _sub_to_cell(sfc_diag_sub.buoy_flux, nc, n_sub)
                qke_host_in = mean_2d(crm.qke)
                (
                    u_mynn_sd, v_mynn_sd, thm_mynn_sd, qn_mynn_sd, qke_mynn_sd,
                    _, kh_mynn_sd, qv_mynn_sd, qc_mynn_sd, qi_mynn_sd,
                ) = step_mynn_level25(
                    rho_d=rho_pre_sd,
                    u=u_host_new,
                    v=v_host_new,
                    theta_m_c=thm_post_ls_sd,
                    q_n=qn_pre_sd,
                    q_v=qv_pre_sd,
                    q_c=qc_pre_sd,
                    q_i=qi_pre_sd,
                    qke=qke_host_in,
                    z_c=atmos.z_c,
                    z_w=atmos.z_w,
                    dz_c=atmos.dz_c,
                    u_star=ustar_cell_pre,
                    sfc_buoy_flux=buoy_cell_pre,
                    tau_x_sfc=tx_cell_pre,
                    tau_y_sfc=ty_cell_pre,
                    shf_sfc=shf_cell_pre,
                    evap_sfc=evap_cell_pre,
                    dt=dt,
                    return_hydrometeors=True,
                    do_sat_adj=False,
                    return_km_kh=_want_kh_iso,
                )
                pres_mynn_sd, exner_mynn_sd, temp_mynn_sd = diagnose_pressure_temperature(rho_pre_sd, thm_mynn_sd, qv_mynn_sd)
                zero_sfc_sd = torch.zeros_like(shf_cell_pre)

                # 7a-i. Execute genuine 2D/3D CRM strictly on the active teacher subset (`1 / stride` columns).
                # In SparseCRMPool mode (`shadow_pool = True`), teachers run shadow-coupled to the live host
                # column mean (preserving 100% of their 2D/3D subgrid convective plumes & cold pools) without
                # overwriting isolated single host cells, eliminating single-cell CISK chimneys & donut halos.
                shadow_pool = bool(has_pool)
                use_contig_stu = shadow_pool or (int(t_idx.numel()) * 4 < nc)
                if has_pool:
                    n_t = n_pool_act
                    if n_t == pool.n_pool:
                        sub_crm_t = pool.crm
                    else:
                        sub_crm_t = CRMState(
                            rho_d=pool.crm.rho_d[:, :n_t],
                            u=pool.crm.u[:, :n_t],
                            v=pool.crm.v[:, :n_t],
                            w=pool.crm.w[:, :n_t],
                            theta_m=pool.crm.theta_m[:, :n_t],
                            q_n=pool.crm.q_n[:, :n_t],
                            q_p=pool.crm.q_p[:, :n_t],
                            q_v=pool.crm.q_v[:, :n_t],
                            q_c=pool.crm.q_c[:, :n_t],
                            q_i=pool.crm.q_i[:, :n_t],
                            qke=pool.crm.qke[:, :n_t],
                            dx=float(cfg.crm_dx),
                            dy=float(cfg.crm_dx),
                            f_coriolis=mesh.f_cell[t_idx],
                            n_c=pool.crm.n_c[:, :n_t] if pool.crm.n_c is not None else None,
                            n_i=pool.crm.n_i[:, :n_t] if pool.crm.n_i is not None else None,
                            q_r=pool.crm.q_r[:, :n_t] if getattr(pool.crm, "q_r", None) is not None else None,
                            q_s=pool.crm.q_s[:, :n_t] if getattr(pool.crm, "q_s", None) is not None else None,
                            q_g=pool.crm.q_g[:, :n_t] if getattr(pool.crm, "q_g", None) is not None else None,
                            n_r=pool.crm.n_r[:, :n_t] if getattr(pool.crm, "n_r", None) is not None else None,
                            n_s=pool.crm.n_s[:, :n_t] if getattr(pool.crm, "n_s", None) is not None else None,
                            n_g=pool.crm.n_g[:, :n_t] if getattr(pool.crm, "n_g", None) is not None else None,
                        )
                    if shadow_pool:
                        dthm_t_ls = _shadow_ls_scale * dthm_ls[:, t_idx]
                        dqn_t_ls = _shadow_ls_scale * dqn_ls[:, t_idx]
                        if k_top_crm_sp is not None and 0 < int(k_top_crm_sp) < int(dthm_t_ls.shape[0]):
                            dthm_t_ls = dthm_t_ls.clone()
                            dqn_t_ls = dqn_t_ls.clone()
                            dthm_t_ls[k_top_crm_sp:] = 0.0
                            dqn_t_ls[k_top_crm_sp:] = 0.0
                        rho_t_pre, thm_t_pre, qn_t_pre, qp_t_pre, qc_t_pre, qi_t_pre, qv_t_pre, qke_t_pre = _reanchor_and_pre_means_shadow_crm(
                            sub_crm_t,
                            atmos.rho_d[:, t_idx], atmos.theta_m[:, t_idx],
                            atmos.q_v[:, t_idx], atmos.q_c[:, t_idx], atmos.q_i[:, t_idx], atmos.q_p[:, t_idx],
                            u_host_new[:, t_idx], v_host_new[:, t_idx],
                            dthm_t_ls, dqn_t_ls,
                            k_top_crm=k_top_crm_sp,
                        )
                    else:
                        drho_t = (atmos.rho_d[:, t_idx] - mean_2d(sub_crm_t.rho_d)).unsqueeze(-1).unsqueeze(-1)
                        sub_crm_t.rho_d = torch.clamp(sub_crm_t.rho_d + drho_t, min=1.0e-8)
                    sub_crm_t.f_coriolis = mesh.f_cell[t_idx]
                    sub_maps_t_pre = (
                        extract_subgrid_spatial_maps(
                            sfc_diag_tile["shf"].index_select(0, t_idx),
                            sfc_diag_tile["lhf"].index_select(0, t_idx),
                            sfc_diag_tile["t_rad_sfc"].index_select(0, t_idx),
                            sfc_diag_tile["alb_vis_dir"].index_select(0, t_idx),
                            _crm4d_to_tile4d(sub_crm_t.q_n, from_full=has_pool),
                            _crm4d_to_tile4d(sub_crm_t.w, from_full=has_pool),
                            thm0_3d=_crm3d_to_tile3d(sub_crm_t.theta_m[0], from_full=has_pool),
                            qv0_3d=_crm3d_to_tile3d(sub_crm_t.q_v[0], from_full=has_pool),
                        )
                        if sub_maps_all_sd is not None
                        else None
                    )
                    q_rad_t_in = (
                        pool.q_rad[:, :n_t]
                        if pool.q_rad_valid
                        else _tile4d_to_crm4d(q_rad_4d[:, t_idx], to_full=True)
                    )
                    if shadow_pool:
                        q_rad_t_cell = mean_2d(q_rad_t_in)
                        x_t_sd, exner_t_pre, _ = extract_crm_distill_features(
                            rho_t_pre, thm_t_pre, qv_t_pre, qc_t_pre, qi_t_pre, qp_t_pre,
                            u_host_new[:, t_idx], v_host_new[:, t_idx], atmos.dz_c[:, t_idx],
                            dthm_t_ls, dqn_t_ls, q_rad_t_cell,
                            shf_cell_pre[t_idx], lhf_cell_pre[t_idx], ustar_cell_pre[t_idx],
                            tx_cell_pre[t_idx], ty_cell_pre[t_idx], is_ocn_cell_pre[t_idx],
                            mesh.f_cell[t_idx], dt,
                            subgrid_struct=subgrid_struct_sd[t_idx],
                            conv_memory=conv_mem_sd[t_idx],
                            ccn_aero_m3=(
                                ccn_aero_3d[:, t_idx]
                                if ccn_aero_3d is not None
                                else (ccn_aero_cell[t_idx] if ccn_aero_cell is not None else None)
                            ),
                            q_dust=(atmos.q_dust[:, t_idx] if (cfg.enable_dust and atmos.q_dust is not None) else None),
                            inp_bc=(inp_bc_3d[:, t_idx] if inp_bc_3d is not None else None),
                            k_top_crm=k_top_crm_sp,
                        )
                        thm_post_ls_t = thm_t_pre + dt * q_rad_t_cell * (1.0 + C.RV_OVER_RD * qv_t_pre) / torch.clamp(exner_t_pre, min=1.0e-3)
                        (
                            u_mynn_t, v_mynn_t, thm_mynn_t, qn_mynn_t, _,
                            _, _, qv_mynn_t, qc_mynn_t, qi_mynn_t,
                        ) = step_mynn_level25(
                            rho_d=rho_t_pre,
                            u=u_host_new[:, t_idx],
                            v=v_host_new[:, t_idx],
                            theta_m_c=thm_post_ls_t,
                            q_n=qn_t_pre,
                            q_v=qv_t_pre,
                            q_c=qc_t_pre,
                            q_i=qi_t_pre,
                            qke=qke_t_pre,
                            z_c=atmos.z_c[:, t_idx],
                            z_w=atmos.z_w[:, t_idx],
                            dz_c=atmos.dz_c[:, t_idx],
                            u_star=ustar_cell_pre[t_idx],
                            sfc_buoy_flux=buoy_cell_pre[t_idx],
                            tau_x_sfc=tx_cell_pre[t_idx],
                            tau_y_sfc=ty_cell_pre[t_idx],
                            shf_sfc=shf_cell_pre[t_idx],
                            evap_sfc=evap_cell_pre[t_idx],
                            dt=dt,
                            return_hydrometeors=True,
                            do_sat_adj=False,
                            return_km_kh=False,
                        )
                        _, exner_mynn_t, temp_mynn_t = diagnose_pressure_temperature(rho_t_pre, thm_mynn_t, qv_mynn_t)
                    _crm_sfc_keys = ("shf", "evap", "tau_x", "tau_y", "u_star", "buoy_flux")
                    _ms24_eager = getattr(model, "microsurface_24", None)
                    if (
                        has_pool
                        and _ms24_eager is not None
                        and int(ny_full) == int(_ms24_eager.n_grid)
                        and int(nx_full) == int(_ms24_eager.n_grid)
                    ):
                        _e_eddy_eager = None
                        if model.ogcm is not None and getattr(model.ogcm, "e_eddy", None) is not None:
                            if model.ocn_coupler is not None and model.ogcm.e_eddy.shape[0] != nc:
                                _e_eddy_eager = ocn_to_atm_mean(
                                    model.ocn_coupler, model.ogcm.e_eddy, fallback_atm=torch.zeros_like(sfc.t_ocean_ml),
                                )[t_idx]
                            else:
                                _e_eddy_eager = model.ogcm.e_eddy[t_idx].to(device=sfc.t_ocean_ml.device, dtype=sfc.t_ocean_ml.dtype)
                        _ms_sfc_t = _build_microsurface_teacher_sfc_and_w(
                            _ms24_eager, sub_crm_t, t_idx,
                            sfc_diag_tile["shf"].index_select(0, t_idx),
                            sfc_diag_tile["evap"].index_select(0, t_idx),
                            sfc_diag_tile["tau_x"].index_select(0, t_idx),
                            sfc_diag_tile["tau_y"].index_select(0, t_idx),
                            sfc_diag_tile["u_star"].index_select(0, t_idx),
                            sfc_diag_tile["buoy_flux"].index_select(0, t_idx),
                            sfc.t_ocean_ml.index_select(0, t_idx),
                            tx_cell_pre[t_idx], ty_cell_pre[t_idx], mesh.f_cell[t_idx],
                            u_host_new[0, t_idx], v_host_new[0, t_idx],
                            atmos.z_c[:, t_idx] - atmos.z_w[0:1, t_idx],
                            float(dt), e_eddy_t=_e_eddy_eager,
                        )
                        sub_sfc_t = SurfaceFluxDiagnostics(
                            **{
                                k: (_ms_sfc_t[k] if k in _crm_sfc_keys else v.index_select(0, t_idx))
                                for k, v in sfc_diag_tile.items()
                            }
                        )
                    else:
                        sub_sfc_t = SurfaceFluxDiagnostics(
                            **{
                                k: (_tile3d_to_crm3d(v.index_select(0, t_idx), to_full=True) if k in _crm_sfc_keys else v.index_select(0, t_idx))
                                for k, v in sfc_diag_tile.items()
                            }
                        )
                    q_dust_t_in = (
                        atmos.q_dust[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny_full, nx_full)
                        if (cfg.enable_dust and atmos.q_dust is not None)
                        else None
                    )
                    _az_t = (
                        compute_crm_curtain_azimuth(
                            t_idx,
                            u_host_new[:, t_idx],
                            v_host_new[:, t_idx],
                            atmos.z_c[:, t_idx],
                            mode=str(getattr(cfg, "crm_orientation_mode", "random")),
                        )
                        if (int(ny_full) == 1 and int(nx_full) > 1)
                        else None
                    )
                    _u_crm_pre_m_e = mean_2d(sub_crm_t.u) if shadow_pool else None
                    _v_crm_pre_m_e = mean_2d(sub_crm_t.v) if shadow_pool else None
                    sp_t = step_crm_physics_and_dynamics(
                        crm=sub_crm_t,
                        vgrid=vgrid,
                        dt_crm=dt,
                        n_dyn_substeps=n_crm_dyn_eff,
                        u_host_target=u_host_new[:, t_idx],
                        v_host_target=v_host_new[:, t_idx],
                        tau_sp_mom=dt,
                        dtheta_m_ls_dt=dthm_t_ls if shadow_pool else dthm_ls[:, t_idx],
                        dq_n_ls_dt=dqn_t_ls if shadow_pool else dqn_ls[:, t_idx],
                        sfc_fluxes=sub_sfc_t,
                        rad_heating_k_s=q_rad_t_in,
                        z_c_col=atmos.z_c[:, t_idx],
                        z_w_col=atmos.z_w[:, t_idx],
                        dz_c_col=atmos.dz_c[:, t_idx],
                        microphysics_scheme=cfg.microphysics_scheme,
                        is_ocean_sub=_tile3d_to_crm3d(is_ocn_tile[t_idx], to_full=True),
                        u_sfc_sub=_tile3d_to_crm3d(u_sfc_tile[t_idx], to_full=True),
                        q_dust_sub=q_dust_t_in,
                        k_top_crm=k_top_crm_sp,
                        dq_p_ls_dt=None if shadow_pool else dqp_ls[:, t_idx],
                        ccn_aero_sub=(
                            ccn_aero_3d[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny_full, nx_full)
                            if ccn_aero_3d is not None
                            else (
                                ccn_aero_cell[t_idx].view(n_t, 1, 1).expand(n_t, ny_full, nx_full)
                                if ccn_aero_cell is not None
                                else None
                            )
                        ),
                        inp_bc_sub=(
                            inp_bc_3d[:, t_idx].unsqueeze(-1).unsqueeze(-1).expand(nz, n_t, ny_full, nx_full)
                            if inp_bc_3d is not None
                            else None
                        ),
                        enable_2d_crm_cmt=bool(cfg.enable_2d_crm_cmt),
                        crm_azimuth_rad=_az_t,
                        return_updraft_diag=True,
                    )
                    _post_m_noncg = None
                    ok_t_post = None
                    if shadow_pool:
                        sp_t.precip_rain, sp_t.precip_snow, sp_t.precip_rain_sub, sp_t.precip_snow_sub, _post_m_noncg, sp_t.gw_tau_x, sp_t.gw_tau_y, ok_t_post = (
                            _sanitize_and_post_means_shadow_crm(
                                sub_crm_t,
                                atmos.theta_m[:, t_idx], atmos.q_n[:, t_idx], atmos.q_p[:, t_idx],
                                atmos.q_v[:, t_idx], atmos.q_c[:, t_idx], atmos.q_i[:, t_idx],
                                u_host_new[:, t_idx], v_host_new[:, t_idx],
                                sp_t.precip_rain, sp_t.precip_snow,
                                sp_t.precip_rain_sub, sp_t.precip_snow_sub,
                                rho_fb=atmos.rho_d[:, t_idx],
                                gw_tx=sp_t.gw_tau_x,
                                gw_ty=sp_t.gw_tau_y,
                            )
                        )
                    if n_t < pool.n_pool:
                        pool.crm.rho_d[:, :n_t] = sub_crm_t.rho_d
                        pool.crm.u[:, :n_t] = sub_crm_t.u
                        pool.crm.v[:, :n_t] = sub_crm_t.v
                        pool.crm.w[:, :n_t] = sub_crm_t.w
                        pool.crm.theta_m[:, :n_t] = sub_crm_t.theta_m
                        pool.crm.q_n[:, :n_t] = sub_crm_t.q_n
                        pool.crm.q_p[:, :n_t] = sub_crm_t.q_p
                        pool.crm.q_v[:, :n_t] = sub_crm_t.q_v
                        pool.crm.q_c[:, :n_t] = sub_crm_t.q_c
                        pool.crm.q_i[:, :n_t] = sub_crm_t.q_i
                        pool.crm.qke[:, :n_t] = sub_crm_t.qke
                    for opt_attr in ("n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g"):
                        src_f = getattr(sub_crm_t, opt_attr, None)
                        if src_f is not None:
                            if not shadow_pool:
                                dst_f = getattr(crm, opt_attr, None)
                                if dst_f is None:
                                    dst_f = torch.zeros_like(crm.q_c)
                                    setattr(crm, opt_attr, dst_f)
                                dst_f.index_copy_(1, t_idx, _crm4d_to_tile4d(src_f, from_full=True))
                            if n_t < pool.n_pool:
                                p_dst = getattr(pool.crm, opt_attr, None)
                                if p_dst is None:
                                    p_dst = torch.zeros_like(pool.crm.q_c)
                                    setattr(pool.crm, opt_attr, p_dst)
                                p_dst[:, :n_t] = src_f
                else:
                    sub_maps_t_pre = sub_maps_all_sd[t_idx] if sub_maps_all_sd is not None else None
                    rho_crm_t = crm.rho_d[:, t_idx]
                    drho_t = (atmos.rho_d[:, t_idx] - mean_2d(rho_crm_t)).unsqueeze(-1).unsqueeze(-1)
                    sub_crm_t = CRMState(
                        rho_d=torch.clamp(rho_crm_t + drho_t, min=1.0e-8),
                        u=crm.u[:, t_idx],
                        v=crm.v[:, t_idx],
                        w=crm.w[:, t_idx],
                        theta_m=crm.theta_m[:, t_idx],
                        q_n=crm.q_n[:, t_idx],
                        q_p=crm.q_p[:, t_idx],
                        q_v=crm.q_v[:, t_idx],
                        q_c=crm.q_c[:, t_idx],
                        q_i=crm.q_i[:, t_idx],
                        qke=crm.qke[:, t_idx],
                        dx=cfg.crm_dx,
                        dy=cfg.crm_dx,
                        f_coriolis=mesh.f_cell[t_idx],
                        n_c=crm.n_c[:, t_idx] if crm.n_c is not None else None,
                        n_i=crm.n_i[:, t_idx] if crm.n_i is not None else None,
                        q_r=crm.q_r[:, t_idx] if getattr(crm, "q_r", None) is not None else None,
                        q_s=crm.q_s[:, t_idx] if getattr(crm, "q_s", None) is not None else None,
                        q_g=crm.q_g[:, t_idx] if getattr(crm, "q_g", None) is not None else None,
                        n_r=crm.n_r[:, t_idx] if getattr(crm, "n_r", None) is not None else None,
                        n_s=crm.n_s[:, t_idx] if getattr(crm, "n_s", None) is not None else None,
                        n_g=crm.n_g[:, t_idx] if getattr(crm, "n_g", None) is not None else None,
                    )
                    _crm_sfc_keys2 = ("shf", "evap", "tau_x", "tau_y", "u_star", "buoy_flux")
                    sub_sfc_t = SurfaceFluxDiagnostics(
                        **{
                            k: (_tile3d_to_crm3d(v[t_idx]) if k in _crm_sfc_keys2 else v[t_idx])
                            for k, v in sfc_diag_tile.items()
                        }
                    )
                    _az_t2 = (
                        compute_crm_curtain_azimuth(
                            t_idx,
                            u_host_new[:, t_idx],
                            v_host_new[:, t_idx],
                            atmos.z_c[:, t_idx],
                            mode=str(getattr(cfg, "crm_orientation_mode", "random")),
                        )
                        if (int(ny) == 1 and int(nx) > 1)
                        else None
                    )
                    _u_crm_pre_m_e = mean_2d(sub_crm_t.u) if shadow_pool else None
                    _v_crm_pre_m_e = mean_2d(sub_crm_t.v) if shadow_pool else None
                    sp_t = step_crm_physics_and_dynamics(
                        crm=sub_crm_t,
                        vgrid=vgrid,
                        dt_crm=dt,
                        n_dyn_substeps=n_crm_dyn_eff,
                        u_host_target=u_host_new[:, t_idx],
                        v_host_target=v_host_new[:, t_idx],
                        tau_sp_mom=dt,
                        dtheta_m_ls_dt=dthm_ls[:, t_idx],
                        dq_n_ls_dt=dqn_ls[:, t_idx],
                        sfc_fluxes=sub_sfc_t,
                        rad_heating_k_s=q_rad_4d[:, t_idx],
                        z_c_col=atmos.z_c[:, t_idx],
                        z_w_col=atmos.z_w[:, t_idx],
                        dz_c_col=atmos.dz_c[:, t_idx],
                        microphysics_scheme=cfg.microphysics_scheme,
                        is_ocean_sub=_tile3d_to_crm3d(is_ocn_tile[t_idx]),
                        u_sfc_sub=_tile3d_to_crm3d(u_sfc_tile[t_idx]),
                        q_dust_sub=q_dust_4d[:, t_idx] if q_dust_4d is not None else None,
                        k_top_crm=k_top_crm_sp,
                        dq_p_ls_dt=dqp_ls[:, t_idx],
                        ccn_aero_sub=(
                            ccn_aero_4d[:, t_idx]
                            if ccn_aero_4d is not None
                            else (_tile3d_to_crm3d(ccn_aero_tile[t_idx]) if ccn_aero_tile is not None else None)
                        ),
                        inp_bc_sub=inp_bc_4d[:, t_idx] if inp_bc_4d is not None else None,
                        enable_2d_crm_cmt=bool(cfg.enable_2d_crm_cmt),
                        crm_azimuth_rad=_az_t2,
                        return_updraft_diag=True,
                    )
                    shadow_pool = False
                    _post_m_noncg = None
                    ok_t_post = None
                    for opt_attr in ("n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g"):
                        src_f = getattr(sub_crm_t, opt_attr, None)
                        if src_f is not None:
                            dst_f = getattr(crm, opt_attr, None)
                            if dst_f is None:
                                dst_f = torch.zeros_like(crm.q_c)
                                setattr(crm, opt_attr, dst_f)
                            dst_f.index_copy_(1, t_idx, src_f)

                if _post_m_noncg is not None:
                    rho_t_mean, thm_t_post, qn_t_post, qp_t_post, qv_t_post, qc_t_post, qi_t_post, u_t_post, v_t_post, f_cld_t = _post_m_noncg
                else:
                    rho_t_mean = mean_2d(sub_crm_t.rho_d)
                    inv_rho_t = 1.0 / torch.clamp(rho_t_mean, min=1.0e-8)
                    thm_t_post = mean_2d(sub_crm_t.rho_d * sub_crm_t.theta_m) * inv_rho_t
                    qn_t_post = mean_2d(sub_crm_t.rho_d * sub_crm_t.q_n) * inv_rho_t
                    qp_t_post = mean_2d(sub_crm_t.rho_d * sub_crm_t.q_p) * inv_rho_t
                    qv_t_post = mean_2d(sub_crm_t.rho_d * sub_crm_t.q_v) * inv_rho_t
                    qc_t_post = mean_2d(sub_crm_t.rho_d * sub_crm_t.q_c) * inv_rho_t
                    qi_t_post = mean_2d(sub_crm_t.rho_d * sub_crm_t.q_i) * inv_rho_t
                    u_t_post = mean_2d(sub_crm_t.u)
                    v_t_post = mean_2d(sub_crm_t.v)
                    f_cld_t = mean_2d(torch.clamp(((sub_crm_t.q_c + sub_crm_t.q_i) - 2.0e-7) / 2.8e-6, min=0.0, max=1.0).to(atmos.q_n.dtype))

                if sp_t.precip_rain_sub is not None and sp_t.precip_snow_sub is not None:
                    if shadow_pool:
                        model.rad_cache["_last_pool_rain_sub"] = sp_t.precip_rain_sub.detach()
                        model.rad_cache["_last_pool_snow_sub"] = sp_t.precip_snow_sub.detach()
                        model.rad_cache["_last_pool_prec_t"] = (t_idx.detach().clone(), (sp_t.precip_rain + sp_t.precip_snow).detach().clone())
                    rain_t_tile = _crm3d_to_tile3d(sp_t.precip_rain_sub, from_full=has_pool)
                    snow_t_tile = _crm3d_to_tile3d(sp_t.precip_snow_sub, from_full=has_pool)
                else:
                    if shadow_pool:
                        model.rad_cache["_last_pool_prec_t"] = (t_idx.detach().clone(), (sp_t.precip_rain + sp_t.precip_snow).detach().clone())
                    rain_t_tile = sp_t.precip_rain.unsqueeze(-1).unsqueeze(-1).expand(-1, ny_t, nx_t)
                    snow_t_tile = sp_t.precip_snow.unsqueeze(-1).unsqueeze(-1).expand(-1, ny_t, nx_t)

                # 7a-ii. Online self-distillation update from fresh teacher CRM + GPU replay buffer
                if sp_t.precip_rain_sub is not None and sp_t.precip_snow_sub is not None:
                    f_prec_t = mean_2d(((sp_t.precip_rain_sub + sp_t.precip_snow_sub) > 1.0e-7).to(atmos.q_n.dtype))
                else:
                    f_prec_t = ((sp_t.precip_rain + sp_t.precip_snow) > 1.0e-7).to(atmos.q_n.dtype)
                if shadow_pool:
                    x_train_t = x_t_sd
                    rho_ctx_t, ex_ctx_t, t0_ctx_t = rho_t_pre, exner_mynn_t, temp_mynn_t[0]
                    thm_ctx_t, qn_ctx_t, qp_ctx_t = thm_mynn_t, qn_mynn_t, qp_t_pre
                    qc_ctx_t, qi_ctx_t, u_ctx_t, v_ctx_t = qc_mynn_t, qi_mynn_t, u_mynn_t, v_mynn_t
                    if _u_crm_pre_m_e is not None and _v_crm_pre_m_e is not None:
                        _alpha_m_rel = -math.expm1(-1.0)
                        _uh_e = u_host_new[:, t_idx]
                        _vh_e = v_host_new[:, t_idx]
                        _u_after_rel_e = (1.0 - _alpha_m_rel) * _u_crm_pre_m_e + _alpha_m_rel * _uh_e
                        _v_after_rel_e = (1.0 - _alpha_m_rel) * _v_crm_pre_m_e + _alpha_m_rel * _vh_e
                        _u_adj_e = _uh_e + (u_t_post - _u_after_rel_e)
                        _v_adj_e = _vh_e + (v_t_post - _v_after_rel_e)
                        u_t_post = torch.where(ok_t_post.unsqueeze(0), _u_adj_e, u_ctx_t) if ok_t_post is not None else _u_adj_e
                        v_t_post = torch.where(ok_t_post.unsqueeze(0), _v_adj_e, v_ctx_t) if ok_t_post is not None else _v_adj_e
                else:
                    x_train_t = x_all_sd[t_idx]
                    rho_ctx_t, ex_ctx_t, t0_ctx_t = rho_pre_sd[:, t_idx], exner_mynn_sd[:, t_idx], temp_mynn_sd[0, t_idx]
                    thm_ctx_t, qn_ctx_t, qp_ctx_t = thm_mynn_sd[:, t_idx], qn_mynn_sd[:, t_idx], qp_pre_sd[:, t_idx]
                    qc_ctx_t, qi_ctx_t, u_ctx_t, v_ctx_t = qc_mynn_sd[:, t_idx], qi_mynn_sd[:, t_idx], u_mynn_sd[:, t_idx], v_mynn_sd[:, t_idx]
                conv_mem_pre_w = get_convective_memory_features(model.crm_distill, buoy_cell_pre)
                m_org_sd = torch.clamp(conv_mem_pre_w[:, 1] / 2.5, min=0.0, max=1.0)
                buoy_cbl_pre_w = _compute_lagged_cbl_buoyancy(buoy_cell_pre_sd, conv_mem_pre_w[:, 2])
                _qpl_t_sync = (
                    torch.where(ok_t_post.unsqueeze(0), torch.nan_to_num(sp_t.q_out_plume_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t.q_out_plume_diag))
                    if (ok_t_post is not None and sp_t.q_out_plume_diag is not None)
                    else sp_t.q_out_plume_diag
                )
                _qtot_t_sync = (
                    torch.where(ok_t_post.unsqueeze(0), torch.nan_to_num(sp_t.q_out_tot_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t.q_out_tot_diag))
                    if (ok_t_post is not None and sp_t.q_out_tot_diag is not None)
                    else sp_t.q_out_tot_diag
                )
                _mup_t_sync = (
                    torch.where(ok_t_post.unsqueeze(0), torch.nan_to_num(sp_t.m_up_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t.m_up_diag))
                    if (ok_t_post is not None and sp_t.m_up_diag is not None)
                    else sp_t.m_up_diag
                )
                _qpnet_t_sync = (
                    torch.where(ok_t_post.unsqueeze(0), torch.nan_to_num(sp_t.q_precip_net_diag, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(sp_t.q_precip_net_diag))
                    if (ok_t_post is not None and sp_t.q_precip_net_diag is not None)
                    else sp_t.q_precip_net_diag
                )
                ctx_p_t, ctx_s_t, tgt_p_t, tgt_s_t = pack_teacher_context_and_targets(
                    rho_ctx_t, atmos.dz_c[:, t_idx], ex_ctx_t, t0_ctx_t,
                    thm_ctx_t, qn_ctx_t, qp_ctx_t,
                    qc_ctx_t, qi_ctx_t, u_ctx_t, v_ctx_t,
                    zero_sfc_sd[t_idx], zero_sfc_sd[t_idx], zero_sfc_sd[t_idx], zero_sfc_sd[t_idx],
                    thm_t_post, qn_t_post, qp_t_post, qc_t_post, qi_t_post, u_t_post, v_t_post,
                    sp_t.precip_rain, sp_t.precip_snow, f_cld_t, f_prec_t,
                    buoy_flux_sfc=buoy_cbl_pre_w[t_idx],
                    m_org=m_org_sd[t_idx],
                    rho_post=rho_t_mean,
                    q_out_plume_tgt=_qpl_t_sync,
                    q_out_tot_tgt=_qtot_t_sync,
                    m_up_tgt=_mup_t_sync,
                    q_precip_net_tgt=_qpnet_t_sync,
                )
                thm0_t_tile = _crm3d_to_tile3d(sub_crm_t.theta_m[0], from_full=has_pool)
                qv0_t_tile = _crm3d_to_tile3d(sub_crm_t.q_v[0], from_full=has_pool)
                u0_t_c, v0_t_c = _center_crm_uv0(sub_crm_t.u[0], sub_crm_t.v[0])
                u0_t_tile = _crm3d_to_tile3d(u0_t_c, from_full=has_pool)
                v0_t_tile = _crm3d_to_tile3d(v0_t_c, from_full=has_pool)
                tgt_maps_t, has_map_t = (
                    extract_spatial_targets(
                        _crm4d_to_tile4d(sub_crm_t.q_c, from_full=has_pool),
                        _crm4d_to_tile4d(sub_crm_t.q_i, from_full=has_pool),
                        rain_t_tile, snow_t_tile,
                        rho_ctx_t * atmos.dz_c[:, t_idx],
                        thm0_3d=thm0_t_tile,
                        qv0_3d=qv0_t_tile,
                        u0_3d=u0_t_tile,
                        v0_3d=v0_t_tile,
                    )
                    if sub_maps_all_sd is not None
                    else (None, None)
                )
            # Exclude newly rotated teacher slots during their first 4 steps (48 min) of CRM spin-up
            # so immature zero-precip reset states do not kick online training or distill_shadow.csv.
            # Online training uses all mature slots (including active-learning OOD outliers), whereas
            # prequential shadow diagnostics evaluate strictly on mature spatially stratified slots
            # (unbiased global RMSE, eliminating the 2.4-hr OOD rotation sampling sawtooth).
            if not _use_split_lt:
                _m_loc: torch.Tensor | None = None
                _sh_loc: torch.Tensor | None = None
                _skip_immature_all = False
                _skip_shadow_immature = False
                _strat_min_age_eff = 0
                if (
                    has_pool
                    and model.crm_distill.steps_seen >= model.crm_distill.warmup_steps
                    and len(getattr(pool, "slot_age_cpu", ())) >= n_pool_act
                ):
                    _min_mature = min(16, max(n_pool_act // 2, 1))
                    _strat_min_age = 4 if int(model.crm_distill.dwell_steps) >= 12 else 2
                    _strat_min_age_eff = _strat_min_age
                    _strat_flags = getattr(pool, "slot_is_strat_cpu", None)
                    _m_list = [i for i in range(n_pool_act) if pool.slot_age_cpu[i] >= 0]
                    if _strat_flags is not None and len(_strat_flags) >= n_pool_act:
                        _sh_list = [i for i in range(n_pool_act) if (pool.slot_age_cpu[i] >= 4 and _strat_flags[i])]
                    else:
                        _sh_list = [i for i in range(n_pool_act) if pool.slot_age_cpu[i] >= 4]
                    _dev_loc = t_idx.device
                    if len(_m_list) < _min_mature:
                        _skip_immature_all = True
                    elif len(_m_list) < n_pool_act:
                        _m_key = tuple(_m_list)
                        _mc = getattr(pool, "_m_loc_cache", None)
                        if _mc is None or _mc[0] != _m_key or _mc[1].device != _dev_loc:
                            _m_loc = torch.tensor(_m_list, device=_dev_loc, dtype=torch.int64)
                            pool._m_loc_cache = (_m_key, _m_loc)  # type: ignore[attr-defined]
                        else:
                            _m_loc = _mc[1]
                    if _strat_flags is not None and len(_strat_flags) >= n_pool_act:
                        if len(_sh_list) < _min_mature:
                            _skip_shadow_immature = True
                        elif len(_sh_list) < n_pool_act:
                            _sh_key = tuple(_sh_list)
                            _sc = getattr(pool, "_sh_loc_cache", None)
                            if _sc is None or _sc[0] != _sh_key or _sc[1].device != _dev_loc:
                                _sh_loc = torch.tensor(_sh_list, device=_dev_loc, dtype=torch.int64)
                                pool._sh_loc_cache = (_sh_key, _sh_loc)  # type: ignore[attr-defined]
                            else:
                                _sh_loc = _sc[1]
                    else:
                        if len(_sh_list) < _min_mature:
                            _skip_shadow_immature = True
                        elif len(_sh_list) < n_pool_act:
                            _sh_key = tuple(_sh_list)
                            _sc = getattr(pool, "_sh_loc_cache", None)
                            if _sc is None or _sc[0] != _sh_key or _sc[1].device != _dev_loc:
                                _sh_loc = torch.tensor(_sh_list, device=_dev_loc, dtype=torch.int64)
                                pool._sh_loc_cache = (_sh_key, _sh_loc)  # type: ignore[attr-defined]
                            else:
                                _sh_loc = _sc[1]
                elif (
                    has_pool
                    and model.crm_distill.warmup_steps >= 12
                    and len(getattr(pool, "slot_age_cpu", ())) >= n_pool_act
                ):
                    _m_list = [i for i in range(n_pool_act) if pool.slot_age_cpu[i] >= 1]
                    _dev_loc = t_idx.device
                    if len(_m_list) < 1:
                        _skip_immature_all = True
                        _skip_shadow_immature = True
                    elif len(_m_list) < n_pool_act:
                        _m_key = tuple(_m_list)
                        _mc = getattr(pool, "_m_loc_cache", None)
                        if _mc is None or _mc[0] != _m_key or _mc[1].device != _dev_loc:
                            _m_loc = torch.tensor(_m_list, device=_dev_loc, dtype=torch.int64)
                            pool._m_loc_cache = (_m_key, _m_loc)  # type: ignore[attr-defined]
                        else:
                            _m_loc = _mc[1]
                        _sh_loc = _m_loc

                _strat_t_full = _get_pool_strat_mask(
                    pool if has_pool else None,
                    model.crm_distill,
                    int(t_idx.numel()),
                    t_idx.device,
                    min_age=_strat_min_age_eff,
                )
                if not _skip_shadow_immature and bool(cfg.enable_distill_shadow_diag) and (model.step_count < 8 or (model.step_count % 4 == 0)):
                    _u0_sh_c, _v0_sh_c = _center_crm_uv0(sub_crm_t.u[0], sub_crm_t.v[0])
                    wind0_t_tile = _crm3d_to_tile3d(
                        torch.hypot(_u0_sh_c, _v0_sh_c), from_full=has_pool
                    )
                    land_mask_t_tile = (sfc_sub.surf_type.reshape(nc, ny_t, nx_t)[t_idx] == SURF_LAND)
                    _r_sc_sh = torch.clamp(rho_t_mean, min=1.0e-8) / torch.clamp(rho_ctx_t, min=1.0e-8)
                    _qn_sh = qn_t_post * _r_sc_sh
                    _qc_sh = qc_t_post * _r_sc_sh
                    _qi_sh = qi_t_post * _r_sc_sh
                    if _sh_loc is not None:
                        _sh_t = t_idx.index_select(0, _sh_loc)
                        evaluate_crm_shadow_on_teachers(
                            model.crm_distill, x_train_t.index_select(0, _sh_loc),
                            rho_ctx_t.index_select(1, _sh_loc), atmos.dz_c[:, _sh_t],
                            ex_ctx_t.index_select(1, _sh_loc), t0_ctx_t.index_select(0, _sh_loc),
                            thm_ctx_t.index_select(1, _sh_loc), qn_ctx_t.index_select(1, _sh_loc), qp_ctx_t.index_select(1, _sh_loc),
                            qc_ctx_t.index_select(1, _sh_loc), qi_ctx_t.index_select(1, _sh_loc),
                            u_ctx_t.index_select(1, _sh_loc), v_ctx_t.index_select(1, _sh_loc),
                            zero_sfc_sd[_sh_t], zero_sfc_sd[_sh_t], zero_sfc_sd[_sh_t], zero_sfc_sd[_sh_t],
                            dt,
                            thm_t_post=thm_t_post.index_select(1, _sh_loc), qn_t_post=_qn_sh.index_select(1, _sh_loc),
                            qc_t_post=_qc_sh.index_select(1, _sh_loc), qi_t_post=_qi_sh.index_select(1, _sh_loc),
                            u_t_post=u_t_post.index_select(1, _sh_loc), v_t_post=v_t_post.index_select(1, _sh_loc),
                            rain_t_cell=sp_t.precip_rain.index_select(0, _sh_loc), snow_t_cell=sp_t.precip_snow.index_select(0, _sh_loc),
                            f_cld_t=f_cld_t.index_select(1, _sh_loc),
                            sub_maps_t=(sub_maps_t_pre.index_select(0, _sh_loc) if sub_maps_t_pre is not None else None),
                            rain_t_tile=rain_t_tile.index_select(0, _sh_loc), snow_t_tile=snow_t_tile.index_select(0, _sh_loc),
                            thm0_t_tile=thm0_t_tile.index_select(0, _sh_loc), qv0_t_tile=qv0_t_tile.index_select(0, _sh_loc),
                            wind0_t_tile=wind0_t_tile.index_select(0, _sh_loc),
                            land_mask_tile=land_mask_t_tile.index_select(0, _sh_loc),
                            shf_tile=sfc_diag_tile["shf"].index_select(0, _sh_t), evap_tile=sfc_diag_tile["evap"].index_select(0, _sh_t),
                            t_cell_idx=_sh_t,
                            step_count=model.step_count,
                            buoy_flux_sfc=buoy_cbl_pre_w.index_select(0, _sh_t),
                            m_org=m_org_sd.index_select(0, _sh_t),
                            valid_mask=(ok_t_post.index_select(0, _sh_loc) if ok_t_post is not None else None),
                        )
                    else:
                        evaluate_crm_shadow_on_teachers(
                            model.crm_distill, x_train_t,
                            rho_ctx_t, atmos.dz_c[:, t_idx], ex_ctx_t, t0_ctx_t,
                            thm_ctx_t, qn_ctx_t, qp_ctx_t,
                            qc_ctx_t, qi_ctx_t, u_ctx_t, v_ctx_t,
                            zero_sfc_sd[t_idx], zero_sfc_sd[t_idx], zero_sfc_sd[t_idx], zero_sfc_sd[t_idx],
                            dt,
                            thm_t_post=thm_t_post, qn_t_post=_qn_sh, qc_t_post=_qc_sh, qi_t_post=_qi_sh,
                            u_t_post=u_t_post, v_t_post=v_t_post,
                            rain_t_cell=sp_t.precip_rain, snow_t_cell=sp_t.precip_snow, f_cld_t=f_cld_t,
                            sub_maps_t=sub_maps_t_pre,
                            rain_t_tile=rain_t_tile, snow_t_tile=snow_t_tile,
                            thm0_t_tile=thm0_t_tile, qv0_t_tile=qv0_t_tile, wind0_t_tile=wind0_t_tile,
                            land_mask_tile=land_mask_t_tile,
                            shf_tile=sfc_diag_tile["shf"].index_select(0, t_idx), evap_tile=sfc_diag_tile["evap"].index_select(0, t_idx),
                            t_cell_idx=t_idx,
                            step_count=model.step_count,
                            buoy_flux_sfc=buoy_cbl_pre_w[t_idx],
                            m_org=m_org_sd[t_idx],
                            valid_mask=ok_t_post,
                        )
                if (has_pool or sparse_warmup_crm) and (model.crm_distill.steps_seen < model.crm_distill.warmup_steps or model.crm_distill.grad_updates < 96):
                    n_cgrad = 4
                elif model.crm_distill.grad_updates >= 7200 and model.crm_distill.ema_val_rmse_thm < 0.8:
                    n_cgrad = 1 if (model.step_count % 4 == 0) else 0
                elif model.crm_distill.grad_updates >= 3600 and model.crm_distill.ema_val_rmse_thm < 1.2:
                    n_cgrad = 1 if (model.step_count % 2 == 0) else 0
                elif model.crm_distill.grad_updates >= 1200 and model.crm_distill.ema_val_rmse_thm < 2.0:
                    n_cgrad = 1
                else:
                    n_cgrad = 2
                if _skip_immature_all:
                    pass
                elif _m_loc is not None:
                    _tr_t = t_idx.index_select(0, _m_loc)
                    _allow_res_s = not _in_crm_coldstart(cfg, model.crm_distill)
                    train_student_online(
                        model.crm_distill,
                        x_train_t.index_select(0, _m_loc),
                        ctx_p_t.index_select(0, _m_loc),
                        ctx_s_t.index_select(0, _m_loc),
                        tgt_p_t.index_select(0, _m_loc),
                        tgt_s_t.index_select(0, _m_loc),
                        dt,
                        n_grad_steps=n_cgrad,
                        sub_maps_fresh=(sub_maps_t_pre.index_select(0, _m_loc) if sub_maps_t_pre is not None else None),
                        tgt_maps_fresh=(tgt_maps_t.index_select(0, _m_loc) if tgt_maps_t is not None else None),
                        tgt_has_map_fresh=(has_map_t.index_select(0, _m_loc) if has_map_t is not None else None),
                        valid_mask=(ok_t_post.index_select(0, _m_loc) if ok_t_post is not None else None),
                        strat_mask=(_strat_t_full.index_select(0, _m_loc) if _strat_t_full is not None else None),
                        allow_reservoir=_allow_res_s,
                    )
                else:
                    train_student_online(
                        model.crm_distill, x_train_t, ctx_p_t, ctx_s_t, tgt_p_t, tgt_s_t, dt,
                        n_grad_steps=n_cgrad,
                        sub_maps_fresh=sub_maps_t_pre,
                        tgt_maps_fresh=tgt_maps_t,
                        tgt_has_map_fresh=has_map_t,
                        valid_mask=ok_t_post,
                        strat_mask=_strat_t_full,
                        allow_reservoir=(not _in_crm_coldstart(cfg, model.crm_distill)),
                    )

                if k_top_crm_sp is not None:
                    _gw_tx_s = getattr(sp_t, "gw_tau_x", None)
                    _gw_ty_s = getattr(sp_t, "gw_tau_y", None)
                    if _gw_tx_s is not None and _gw_ty_s is not None:
                        _gw_tx_full = torch.zeros((nc,), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)
                        _gw_ty_full = torch.zeros_like(_gw_tx_full)
                        _gw_mask_full = torch.zeros_like(_gw_tx_full)
                        _gw_tx_full.index_copy_(0, t_idx, torch.nan_to_num(_gw_tx_s.detach(), nan=0.0, posinf=0.0, neginf=0.0))
                        _gw_ty_full.index_copy_(0, t_idx, torch.nan_to_num(_gw_ty_s.detach(), nan=0.0, posinf=0.0, neginf=0.0))
                        _gw_mask_full.index_fill_(0, t_idx, 1.0)
                        model.rad_cache["_sp_gw_tx"] = _gw_tx_full
                        model.rad_cache["_sp_gw_ty"] = _gw_ty_full
                        model.rad_cache["_sp_gw_mask"] = _gw_mask_full

            if bool(cfg.enable_water_isotopes) and kh_mynn_sd is not None:
                from aoba.water_isotopes import turbulent_exchange_mass

                mix_iso = turbulent_exchange_mass(kh_mynn_sd, qn_mynn_sd, rho_pre_sd, atmos.z_c, dt)

            # 7a-iii. Conservation-constrained student inference & tile update.
            _did_fused_stu_nc_ni = False
            _rad_str = max(int(cfg.rad_stride), 1)
            _next_need_rad = (_rad_str <= 1) or (((model.step_count + 1) % _rad_str) == 0)
            _will_icesheet_remap = bool(
                model.icesheet is not None
                and sfc_diag_sub.smb_ice_flux is not None
                and (model.icesheet.year_elapsed_sec + dt >= C.DAYS_PER_YEAR * C.SECONDS_PER_DAY - 0.5 * dt)
            )
            _need_full_stu_4d = bool(
                (not has_pool)
                or (not shadow_pool)
                or _will_icesheet_remap
                or (os.environ.get("AOBA_FORCE_FULL_STU_4D", "0") == "1")
            )
            in_sparse_warmup = use_contig_stu and (
                (model.crm_distill.steps_seen < model.crm_distill.warmup_steps)
                or (
                    nc >= 10240
                    and model.crm_distill.grad_updates < 16
                    and model.crm_distill.steps_seen < 1200
                )
            )
            if in_sparse_warmup:
                # Sparse warmup (`steps_seen < warmup_steps`): advance host smoothly via 1D MYNN +
                # thermodynamic saturation adjustment (no random-weight NN residuals and no uncondensed
                # supersaturation buildup while teachers run genuine 2D/3D CRM and fill replay).
                from aoba.thermodynamics import saturation_adjustment

                t_li_w = temp_mynn_sd - (C.L_V0 * qc_mynn_sd + C.L_S0 * qi_mynn_sd) / C.CP_D
                t_w_sat, qv_w_sat, qc_w_sat, qi_w_sat = saturation_adjustment(
                    t_li_w, pres_mynn_sd, qn_mynn_sd
                )
                # Conservative warmup autoconversion & precipitation fallout prevents artificial cloud/q_p pileup
                qc_w_fall = torch.clamp(qc_w_sat - 1.2e-4, min=0.0)
                qi_w_fall = torch.clamp(qi_w_sat - 1.5e-5, min=0.0)
                qc_w_sat = qc_w_sat - qc_w_fall
                qi_w_sat = qi_w_sat - qi_w_fall
                f_qp_w = -math.expm1(-float(dt) / 1800.0)
                qp_w_pos = torch.clamp(qp_pre_sd, min=0.0)
                qp_w_fall = f_qp_w * qp_w_pos
                qp_w_rem = qp_w_pos - qp_w_fall
                p_w_mass = (rho_pre_sd * atmos.dz_c * (qc_w_fall + qi_w_fall + qp_w_fall)).sum(dim=0) / dt
                f_w_snow = torch.clamp((278.0 - t_w_sat[0]) / 6.0, min=0.0, max=1.0)
                thm_w_sat = (t_w_sat / torch.clamp(exner_mynn_sd, min=1.0e-3)) * (1.0 + C.RV_OVER_RD * qv_w_sat)
                atmos.theta_m = thm_w_sat
                atmos.q_n = qv_w_sat + qc_w_sat + qi_w_sat
                atmos.q_p = qp_w_rem
                atmos.q_v = qv_w_sat
                atmos.q_c = qc_w_sat
                atmos.q_i = qi_w_sat
                if (not _do_sp_1d_cmt) and (atmos_mode != "c"):
                    du_crm_c = u_mynn_sd - u_host_new
                    dv_crm_c = v_mynn_sd - v_host_new
                    _du_crm_is_inc = True
                else:
                    du_crm_c = (u_mynn_sd - u_host_new) / dt
                    dv_crm_c = (v_mynn_sd - v_host_new) / dt
                crm.rho_d.copy_(atmos.rho_d.unsqueeze(-1).unsqueeze(-1))
                crm.theta_m = thm_w_sat.unsqueeze(-1).unsqueeze(-1) + 0.85 * (crm.theta_m - mean_2d(crm.theta_m, keepdim=True))
                crm.q_n.copy_(atmos.q_n.unsqueeze(-1).unsqueeze(-1))
                crm.q_p.copy_(qp_w_rem.unsqueeze(-1).unsqueeze(-1))
                crm.q_v.copy_(qv_w_sat.unsqueeze(-1).unsqueeze(-1))
                crm.q_c.copy_(qc_w_sat.unsqueeze(-1).unsqueeze(-1))
                crm.q_i.copy_(qi_w_sat.unsqueeze(-1).unsqueeze(-1))
                crm.u = u_mynn_sd.unsqueeze(-1).unsqueeze(-1) + 0.85 * (crm.u - mean_2d(crm.u, keepdim=True))
                crm.v = v_mynn_sd.unsqueeze(-1).unsqueeze(-1) + 0.85 * (crm.v - mean_2d(crm.v, keepdim=True))
                crm.w.mul_(0.85)
                crm.qke.copy_(qke_mynn_sd.unsqueeze(-1).unsqueeze(-1))
                rain_3d.copy_((p_w_mass * (1.0 - f_w_snow)).unsqueeze(-1).unsqueeze(-1))
                snow_3d.copy_((p_w_mass * f_w_snow).unsqueeze(-1).unsqueeze(-1))
                rain_new_sub = rain_3d.reshape(m_sub)
                snow_new_sub = snow_3d.reshape(m_sub)
                if _has_stu_2d_cache and _qn_mean_cache is not None and _w_mean_cache is not None and _qke_col_cache is not None:
                    _qke_col_cache.copy_(qke_mynn_sd)
                    _qn_mean_cache.copy_(atmos.q_n.mean(dim=0).unsqueeze(-1).unsqueeze(-1).expand(nc, ny_t, nx_t))
                    _w_mean_cache.mul_(0.85)
                model.crm_distill.last_uncertainty.zero_()
            elif use_contig_stu:
                _cm_stu_all = _conv_mem_in if _can_super_ossp_t else get_convective_memory_features(model.crm_distill, buoy_cell_pre_sd)
                m_org_stu_all = m_org_sd if _can_super_ossp_t else torch.clamp(_cm_stu_all[:, 1] / 2.5, min=0.0, max=1.0)
                buoy_cbl_stu_all = _compute_lagged_cbl_buoyancy(buoy_cell_pre_sd, _cm_stu_all[:, 2])
                stu_out, stu_unc = predict_student_columns(
                    model.crm_distill,
                    x_all_sd,
                    rho_pre_sd, atmos.dz_c, exner_mynn_sd, temp_mynn_sd[0],
                    thm_mynn_sd, qn_mynn_sd, qp_pre_sd,
                    qc_mynn_sd, qi_mynn_sd, u_mynn_sd, v_mynn_sd,
                    zero_sfc_sd, zero_sfc_sd, zero_sfc_sd, zero_sfc_sd,
                    dt,
                    sub_maps_stu=sub_maps_all_sd,
                    want_flux=(
                        bool(shadow_pool)
                        and (
                            bool(cfg.enable_water_isotopes)
                            or bool(cfg.enable_aerosol_convective_transport)
                            or bool(cfg.enable_aerosol_rainout)
                        )
                    ),
                    buoy_flux_sfc=buoy_cbl_stu_all,
                    m_org=m_org_stu_all,
                )
                flux_iso = stu_out.get("water_flux") if shadow_pool else None
                _fc_stu_now = stu_out.get("f_cld")
                if _fc_stu_now is not None:
                    _fc_buf = model.rad_cache.get("_stu_f_cld_cell")
                    if (
                        not isinstance(_fc_buf, torch.Tensor)
                        or tuple(_fc_buf.shape) != tuple(_fc_stu_now.shape)
                        or _fc_buf.device != _fc_stu_now.device
                    ):
                        _fc_buf = torch.empty(_fc_stu_now.shape, device=_fc_stu_now.device, dtype=torch.float32)
                        model.rad_cache["_stu_f_cld_cell"] = _fc_buf
                    _fc_buf.copy_(_fc_stu_now.detach())
                atmos.theta_m = stu_out["theta_m"]
                atmos.q_n = stu_out["q_n"]
                atmos.q_p = stu_out["q_p"]
                atmos.q_v = stu_out["q_v"]
                atmos.q_c = stu_out["q_c"]
                atmos.q_i = stu_out["q_i"]
                _suppress_2d_cmt = (
                    int(cfg.crm_ny) == 1 and int(cfg.crm_nx) > 1 and not bool(cfg.enable_2d_crm_cmt)
                )
                u_stu_mean = u_mynn_sd if _suppress_2d_cmt else stu_out["u"]
                v_stu_mean = v_mynn_sd if _suppress_2d_cmt else stu_out["v"]
                if (not _do_sp_1d_cmt) and (atmos_mode != "c"):
                    du_crm_c = u_stu_mean - u_host_new
                    dv_crm_c = v_stu_mean - v_host_new
                    _du_crm_is_inc = True
                else:
                    du_crm_c = (u_stu_mean - u_host_new) / dt
                    dv_crm_c = (v_stu_mean - v_host_new) / dt

                if (
                    can_use_elem_metal(atmos.rho_d)
                    and 1 < (ny_t * nx_t) <= 64
                    and tuple(crm.rho_d.shape[-2:]) == (ny_t, nx_t)
                ):
                    if (not crm.rho_d.is_contiguous()) or crm.rho_d._base is not None:
                        crm.rho_d = crm.rho_d.contiguous().clone()
                    if (not crm.theta_m.is_contiguous()) or crm.theta_m._base is not None:
                        crm.theta_m = crm.theta_m.contiguous().clone()
                    if (not crm.q_n.is_contiguous()) or crm.q_n._base is not None:
                        crm.q_n = crm.q_n.contiguous().clone()
                    if (not crm.q_p.is_contiguous()) or crm.q_p._base is not None:
                        crm.q_p = crm.q_p.contiguous().clone()
                    if (not crm.q_v.is_contiguous()) or crm.q_v._base is not None:
                        crm.q_v = crm.q_v.contiguous().clone()
                    if (not crm.q_c.is_contiguous()) or crm.q_c._base is not None:
                        crm.q_c = crm.q_c.contiguous().clone()
                    if (not crm.q_i.is_contiguous()) or crm.q_i._base is not None:
                        crm.q_i = crm.q_i.contiguous().clone()
                    if (not crm.u.is_contiguous()) or crm.u._base is not None:
                        crm.u = crm.u.contiguous().clone()
                    if (not crm.v.is_contiguous()) or crm.v._base is not None:
                        crm.v = crm.v.contiguous().clone()
                    if (not rain_3d.is_contiguous()) or rain_3d._base is not None:
                        rain_3d = rain_3d.contiguous().clone()
                    if (not snow_3d.is_contiguous()) or snow_3d._base is not None:
                        snow_3d = snow_3d.contiguous().clone()
                    _ug_stu = stu_out.get("u_gust")
                    if _has_stu_2d_cache and _qke_col_cache is not None:
                        _qke_col_cache.copy_(qke_mynn_sd)
                        if getattr(crm, "qke", None) is not None and int(crm.qke.shape[0]) == int(qke_mynn_sd.shape[0]) and int(crm.qke.shape[1]) == int(qke_mynn_sd.shape[1]):
                            crm.qke.copy_(qke_mynn_sd.unsqueeze(-1).unsqueeze(-1).expand_as(crm.qke))
                    if (
                        (not _need_full_stu_4d)
                        and _has_stu_2d_cache
                        and _qn_mean_cache is not None
                        and _w_mean_cache is not None
                    ):
                        if not _next_need_rad:
                            dispatch_crm_student_tile_fast_nonrad_metal(
                                atmos_rho=atmos.rho_d,
                                stu_thm=stu_out["theta_m"],
                                stu_qv=stu_out["q_v"],
                                stu_qc=stu_out["q_c"],
                                stu_qi=stu_out["q_i"],
                                stu_qp=stu_out["q_p"],
                                stu_fcld=stu_out["f_cld"],
                                stu_u0=u_stu_mean[0],
                                stu_v0=v_stu_mean[0],
                                stu_rain=stu_out["precip_rain"],
                                stu_snow=stu_out["precip_snow"],
                                stu_fprec=stu_out["f_prec"],
                                score_cld=stu_out.get("score_cld"),
                                score_prec=stu_out.get("score_prec"),
                                rho_pre_0=rho_pre_sd[0],
                                dz_0=atmos.dz_c[0],
                                exner_0=exner_mynn_sd[0],
                                buoy_cell=buoy_cell_pre_sd,
                                z_c=atmos.z_c,
                                shf_tile=sfc_diag_tile["shf"],
                                evap_tile=sfc_diag_tile["evap"],
                                dthm_cp=stu_out.get("dthm_cp"),
                                dqv_cp=stu_out.get("dqv_cp"),
                                u_gust=_ug_stu,
                                crm_rho0=crm.rho_d[0],
                                crm_thm0=crm.theta_m[0],
                                crm_qn0=crm.q_n[0],
                                crm_qp0=crm.q_p[0],
                                crm_qv0=crm.q_v[0],
                                crm_qc0=crm.q_c[0],
                                crm_qi0=crm.q_i[0],
                                crm_u0=crm.u[0],
                                crm_v0=crm.v[0],
                                rain_3d=rain_3d,
                                snow_3d=snow_3d,
                                qn_mean_out=_qn_mean_cache,
                                w_mean_io=_w_mean_cache,
                                ny_t=ny_t,
                                nx_t=nx_t,
                                nz_w=int(crm.w.shape[0]),
                                step_count=model.step_count,
                                dt=dt,
                                only_means=False,
                            )
                        else:
                            dispatch_crm_student_tile_update_metal(
                                atmos_rho=atmos.rho_d,
                                stu_thm=stu_out["theta_m"],
                                stu_qv=stu_out["q_v"],
                                stu_qc=stu_out["q_c"],
                                stu_qi=stu_out["q_i"],
                                stu_qp=stu_out["q_p"],
                                stu_fcld=stu_out["f_cld"],
                                stu_u=u_stu_mean,
                                stu_v=v_stu_mean,
                                stu_rain=stu_out["precip_rain"],
                                stu_snow=stu_out["precip_snow"],
                                stu_fprec=stu_out["f_prec"],
                                score_cld=stu_out.get("score_cld"),
                                score_prec=stu_out.get("score_prec"),
                                rho_pre_0=rho_pre_sd[0],
                                dz_0=atmos.dz_c[0],
                                exner_0=exner_mynn_sd[0],
                                shf_tile=sfc_diag_tile["shf"],
                                evap_tile=sfc_diag_tile["evap"],
                                dthm_cp=stu_out.get("dthm_cp"),
                                dqv_cp=stu_out.get("dqv_cp"),
                                u_gust=_ug_stu,
                                crm_rho=crm.rho_d,
                                crm_thm=crm.theta_m,
                                crm_qn=crm.q_n,
                                crm_qp=crm.q_p,
                                crm_qv=crm.q_v,
                                crm_qc=crm.q_c,
                                crm_qi=crm.q_i,
                                crm_u=crm.u,
                                crm_v=crm.v,
                                rain_3d=rain_3d,
                                snow_3d=snow_3d,
                                ny_t=ny_t,
                                nx_t=nx_t,
                                step_count=model.step_count,
                                dt=dt,
                            )
                            dispatch_crm_student_tile_fast_nonrad_metal(
                                atmos_rho=atmos.rho_d,
                                stu_thm=stu_out["theta_m"],
                                stu_qv=stu_out["q_v"],
                                stu_qc=stu_out["q_c"],
                                stu_qi=stu_out["q_i"],
                                stu_qp=stu_out["q_p"],
                                stu_fcld=stu_out["f_cld"],
                                stu_u0=u_stu_mean[0],
                                stu_v0=v_stu_mean[0],
                                stu_rain=stu_out["precip_rain"],
                                stu_snow=stu_out["precip_snow"],
                                stu_fprec=stu_out["f_prec"],
                                score_cld=stu_out.get("score_cld"),
                                score_prec=stu_out.get("score_prec"),
                                rho_pre_0=rho_pre_sd[0],
                                dz_0=atmos.dz_c[0],
                                exner_0=exner_mynn_sd[0],
                                buoy_cell=buoy_cell_pre_sd,
                                z_c=atmos.z_c,
                                shf_tile=sfc_diag_tile["shf"],
                                evap_tile=sfc_diag_tile["evap"],
                                dthm_cp=stu_out.get("dthm_cp"),
                                dqv_cp=stu_out.get("dqv_cp"),
                                u_gust=_ug_stu,
                                crm_rho0=crm.rho_d[0],
                                crm_thm0=crm.theta_m[0],
                                crm_qn0=crm.q_n[0],
                                crm_qp0=crm.q_p[0],
                                crm_qv0=crm.q_v[0],
                                crm_qc0=crm.q_c[0],
                                crm_qi0=crm.q_i[0],
                                crm_u0=crm.u[0],
                                crm_v0=crm.v[0],
                                rain_3d=rain_3d,
                                snow_3d=snow_3d,
                                qn_mean_out=_qn_mean_cache,
                                w_mean_io=_w_mean_cache,
                                ny_t=ny_t,
                                nx_t=nx_t,
                                nz_w=int(crm.w.shape[0]),
                                step_count=model.step_count,
                                dt=dt,
                                only_means=True,
                            )
                    else:
                        dispatch_crm_student_tile_update_metal(
                            atmos_rho=atmos.rho_d,
                            stu_thm=stu_out["theta_m"],
                            stu_qv=stu_out["q_v"],
                            stu_qc=stu_out["q_c"],
                            stu_qi=stu_out["q_i"],
                            stu_qp=stu_out["q_p"],
                            stu_fcld=stu_out["f_cld"],
                            stu_u=u_stu_mean,
                            stu_v=v_stu_mean,
                            stu_rain=stu_out["precip_rain"],
                            stu_snow=stu_out["precip_snow"],
                            stu_fprec=stu_out["f_prec"],
                            score_cld=stu_out.get("score_cld"),
                            score_prec=stu_out.get("score_prec"),
                            rho_pre_0=rho_pre_sd[0],
                            dz_0=atmos.dz_c[0],
                            exner_0=exner_mynn_sd[0],
                            shf_tile=sfc_diag_tile["shf"],
                            evap_tile=sfc_diag_tile["evap"],
                            dthm_cp=stu_out.get("dthm_cp"),
                            dqv_cp=stu_out.get("dqv_cp"),
                            u_gust=_ug_stu,
                            crm_rho=crm.rho_d,
                            crm_thm=crm.theta_m,
                            crm_qn=crm.q_n,
                            crm_qp=crm.q_p,
                            crm_qv=crm.q_v,
                            crm_qc=crm.q_c,
                            crm_qi=crm.q_i,
                            crm_u=crm.u,
                            crm_v=crm.v,
                            rain_3d=rain_3d,
                            snow_3d=snow_3d,
                            ny_t=ny_t,
                            nx_t=nx_t,
                            step_count=model.step_count,
                            dt=dt,
                        )
                        if (
                            tuple(crm.w.shape[-2:]) == (ny_t, nx_t)
                            and tuple(rain_3d.shape[-2:]) == (ny_t, nx_t)
                        ):
                            if (not crm.w.is_contiguous()) or crm.w._base is not None:
                                crm.w = crm.w.contiguous().clone()
                            if (not crm.qke.is_contiguous()) or crm.qke._base is not None:
                                crm.qke = crm.qke.contiguous().clone()
                            _has_nc_ni_stu = (
                                getattr(crm, "n_c", None) is not None
                                and getattr(crm, "n_i", None) is not None
                            )
                            if _has_nc_ni_stu:
                                if (not crm.n_c.is_contiguous()) or crm.n_c._base is not None:
                                    crm.n_c = crm.n_c.contiguous().clone()
                                if (not crm.n_i.is_contiguous()) or crm.n_i._base is not None:
                                    crm.n_i = crm.n_i.contiguous().clone()
                            dispatch_crm_student_w_qke_nc_ni_metal(
                                crm_qc=crm.q_c,
                                crm_qi=crm.q_i,
                                crm_qp=crm.q_p,
                                rain_3d=rain_3d,
                                snow_3d=snow_3d,
                                buoy_cell=buoy_cell_pre_sd,
                                z_c=atmos.z_c,
                                qke_col=qke_mynn_sd,
                                crm_w=crm.w,
                                crm_qke=crm.qke,
                                dt=dt,
                                crm_nc=(crm.n_c if _has_nc_ni_stu else None),
                                crm_ni=(crm.n_i if _has_nc_ni_stu else None),
                                atmos_rho=(atmos.rho_d if _has_nc_ni_stu else None),
                                atmos_thm=(atmos.theta_m if _has_nc_ni_stu else None),
                                atmos_qv=(atmos.q_v if _has_nc_ni_stu else None),
                                exner_col=(exner_mynn_sd if _has_nc_ni_stu else None),
                                u0_host=(u_host_new[0] if _has_nc_ni_stu else None),
                                v0_host=(v_host_new[0] if _has_nc_ni_stu else None),
                                is_ocean=((sfc.surf_type == SURF_OCEAN) if _has_nc_ni_stu else None),
                                q_dust=(atmos.q_dust if (_has_nc_ni_stu and cfg.enable_dust and atmos.q_dust is not None) else None),
                                ccn_aero=(model.aerosols.ccn_aero_3d_m3 if (_has_nc_ni_stu and model.aerosols is not None) else None),
                                inp_bc=(model.aerosols.inp_bc_3d if (_has_nc_ni_stu and model.aerosols is not None) else None),
                            )
                            _did_fused_stu_nc_ni = _has_nc_ni_stu
                        else:
                            crm.w.copy_(
                                reconstruct_student_crm_w(
                                    crm.w, crm.q_c, crm.q_i, crm.q_p, rain_3d, snow_3d, buoy_cell_pre_sd, atmos.z_c, dt,
                                )
                            )
                            crm.qke.copy_(qke_mynn_sd.unsqueeze(-1).unsqueeze(-1))
                        if _has_stu_2d_cache and _qn_mean_cache is not None and _w_mean_cache is not None:
                            _qn_mean_cache.copy_(crm.q_n.mean(dim=0))
                            _w_mean_cache.copy_(crm.w.mean(dim=0))
                else:
                    all_ids = torch.arange(nc, device=atmos.rho_d.device, dtype=torch.int64)
                    qn_4s, qp_4s, qv_4s, qc_4s, qi_4s, rain_3s, snow_3s = reconstruct_subgrid_heterogeneity(
                        stu_out["q_v"], stu_out["q_c"], stu_out["q_i"], stu_out["q_p"], stu_out["f_cld"],
                        stu_out["precip_rain"], stu_out["precip_snow"], stu_out["f_prec"],
                        all_ids, ny_t, nx_t, step_count=model.step_count,
                        score_cld=stu_out.get("score_cld"),
                        score_prec=stu_out.get("score_prec"),
                        rho_thm_col=atmos.rho_d * stu_out["theta_m"],
                    )
                    rain_3d = rain_3s
                    snow_3d = snow_3s
                    if tuple(crm.rho_d.shape[-2:]) == (1, 1) and (ny_t > 1 or nx_t > 1):
                        crm.rho_d.copy_(atmos.rho_d.unsqueeze(-1).unsqueeze(-1))
                        thm_0_mc, qv_0_mc = apply_subgrid_surface_microclimate(
                            stu_out["theta_m"][0].unsqueeze(-1).unsqueeze(-1).expand(nc, ny_t, nx_t), qv_4s[0],
                            rho_pre_sd[0], atmos.dz_c[0], exner_all_sd[0],
                            sfc_diag_tile["shf"], sfc_diag_tile["evap"], dt,
                            dthm_cp=stu_out.get("dthm_cp"),
                            dqv_cp=stu_out.get("dqv_cp"),
                        )
                        crm.theta_m.copy_(stu_out["theta_m"].unsqueeze(-1).unsqueeze(-1))
                        crm.q_n.copy_(stu_out["q_n"].unsqueeze(-1).unsqueeze(-1))
                        crm.q_p.copy_(stu_out["q_p"].unsqueeze(-1).unsqueeze(-1))
                        crm.q_v.copy_(stu_out["q_v"].unsqueeze(-1).unsqueeze(-1))
                        crm.q_c.copy_(stu_out["q_c"].unsqueeze(-1).unsqueeze(-1))
                        crm.q_i.copy_(stu_out["q_i"].unsqueeze(-1).unsqueeze(-1))
                        crm.theta_m[0].copy_(mean_2d(thm_0_mc, keepdim=True))
                        crm.q_v[0].copy_(mean_2d(qv_0_mc, keepdim=True))
                        crm.q_n[0].copy_(mean_2d(qv_0_mc + qc_4s[0] + qi_4s[0], keepdim=True))
                        crm.u.copy_(u_stu_mean.unsqueeze(-1).unsqueeze(-1))
                        crm.v.copy_(v_stu_mean.unsqueeze(-1).unsqueeze(-1))
                        crm.w.copy_(
                            reconstruct_student_crm_w(
                                crm.w, crm.q_c, crm.q_i, crm.q_p,
                                mean_2d(rain_3d, keepdim=True), mean_2d(snow_3d, keepdim=True),
                                buoy_cell_pre_sd, atmos.z_c, dt,
                            )
                        )
                        crm.qke.copy_(qke_mynn_sd.unsqueeze(-1).unsqueeze(-1))
                        if _has_stu_2d_cache and _qn_mean_cache is not None and _w_mean_cache is not None and _qke_col_cache is not None:
                            _qn_mean_cache.copy_(qn_4s.mean(dim=0))
                            _w_mean_cache.copy_(crm.w.mean(dim=0).expand(nc, ny_t, nx_t))
                            _qke_col_cache.copy_(qke_mynn_sd)
                    else:
                        crm.rho_d.copy_(atmos.rho_d.unsqueeze(-1).unsqueeze(-1))
                        crm_thm_tile = _crm4d_to_tile4d(crm.theta_m)
                        thm_t_new = stu_out["theta_m"].unsqueeze(-1).unsqueeze(-1) + 0.85 * (
                            crm_thm_tile - mean_2d(crm_thm_tile, keepdim=True)
                        )
                        thm_0_mc, qv_0_mc = apply_subgrid_surface_microclimate(
                            thm_t_new[0], qv_4s[0],
                            rho_pre_sd[0], atmos.dz_c[0], exner_all_sd[0],
                            sfc_diag_tile["shf"], sfc_diag_tile["evap"], dt,
                            dthm_cp=stu_out.get("dthm_cp"),
                            dqv_cp=stu_out.get("dqv_cp"),
                        )
                        thm_t_new[0] = thm_0_mc
                        qv_4s[0] = qv_0_mc
                        qn_4s[0] = qv_0_mc + qc_4s[0] + qi_4s[0]
                        crm.theta_m = _tile4d_to_crm4d(thm_t_new)
                        crm.q_n = _tile4d_to_crm4d(qn_4s)
                        crm.q_p = _tile4d_to_crm4d(qp_4s)
                        crm.q_v = _tile4d_to_crm4d(qv_4s)
                        crm.q_c = _tile4d_to_crm4d(qc_4s)
                        crm.q_i = _tile4d_to_crm4d(qi_4s)
                        crm.u = u_stu_mean.unsqueeze(-1).unsqueeze(-1) + 0.85 * (crm.u - mean_2d(crm.u, keepdim=True))
                        crm.v = v_stu_mean.unsqueeze(-1).unsqueeze(-1) + 0.85 * (crm.v - mean_2d(crm.v, keepdim=True))
                        if stu_out.get("dthm_cp") is not None and stu_out.get("u_gust") is not None:
                            u0_cp, v0_cp = apply_subgrid_coldpool_outflow(
                                u_stu_mean[0], v_stu_mean[0],
                                stu_out["dthm_cp"],
                                stu_out["u_gust"],
                                all_ids, step_count=model.step_count,
                            )
                            crm.u[0] = _tile3d_to_crm3d(u0_cp)
                            crm.v[0] = _tile3d_to_crm3d(v0_cp)
                        crm.w.copy_(
                            reconstruct_student_crm_w(
                                crm.w, crm.q_c, crm.q_i, crm.q_p, rain_3d, snow_3d, buoy_cell_pre_sd, atmos.z_c, dt,
                            )
                        )
                        crm.qke.copy_(qke_mynn_sd.unsqueeze(-1).unsqueeze(-1))
                        if _has_stu_2d_cache and _qn_mean_cache is not None and _w_mean_cache is not None and _qke_col_cache is not None:
                            _qn_mean_cache.copy_(crm.q_n.mean(dim=0))
                            _w_mean_cache.copy_(crm.w.mean(dim=0))
                            _qke_col_cache.copy_(qke_mynn_sd)

                model.crm_distill.last_uncertainty = stu_unc
                model.crm_distill.last_uncertainty.index_fill_(0, t_idx, 0.0)
            else:
                _cm_stu_s = get_convective_memory_features(model.crm_distill, buoy_cell_pre_sd)
                m_org_s_idx = torch.clamp(_cm_stu_s[:, 1] / 2.5, min=0.0, max=1.0).index_select(0, s_idx)
                buoy_cbl_s_idx = _compute_lagged_cbl_buoyancy(buoy_cell_pre_sd, _cm_stu_s[:, 2]).index_select(0, s_idx)
                stu_out, stu_unc = predict_student_columns(
                    model.crm_distill,
                    x_all_sd.index_select(0, s_idx),
                    rho_pre_sd.index_select(1, s_idx), atmos.dz_c.index_select(1, s_idx),
                    exner_mynn_sd.index_select(1, s_idx), temp_mynn_sd[0].index_select(0, s_idx),
                    thm_mynn_sd.index_select(1, s_idx), qn_mynn_sd.index_select(1, s_idx), qp_pre_sd.index_select(1, s_idx),
                    qc_mynn_sd.index_select(1, s_idx), qi_mynn_sd.index_select(1, s_idx),
                    u_mynn_sd.index_select(1, s_idx), v_mynn_sd.index_select(1, s_idx),
                    zero_sfc_sd.index_select(0, s_idx), zero_sfc_sd.index_select(0, s_idx),
                    zero_sfc_sd.index_select(0, s_idx), zero_sfc_sd.index_select(0, s_idx),
                    dt,
                    sub_maps_stu=(sub_maps_all_sd.index_select(0, s_idx) if sub_maps_all_sd is not None else None),
                    buoy_flux_sfc=buoy_cbl_s_idx,
                    m_org=m_org_s_idx,
                )
                atmos.theta_m.index_copy_(1, s_idx, stu_out["theta_m"])
                _fc_stu_s = stu_out.get("f_cld")
                if _fc_stu_s is not None:
                    _fc_buf = model.rad_cache.get("_stu_f_cld_cell")
                    if (
                        not isinstance(_fc_buf, torch.Tensor)
                        or tuple(_fc_buf.shape) != (nz, nc)
                        or _fc_buf.device != atmos.rho_d.device
                    ):
                        _fc_buf = torch.ones((nz, nc), device=atmos.rho_d.device, dtype=torch.float32)
                        model.rad_cache["_stu_f_cld_cell"] = _fc_buf
                    _fc_buf.index_copy_(1, s_idx, _fc_stu_s.detach().to(dtype=torch.float32))
                    if int(t_idx.numel()) > 0 and "f_cld_t" in locals() and f_cld_t is not None:
                        _fc_buf.index_copy_(1, t_idx, f_cld_t.detach().to(dtype=torch.float32))
                atmos.q_n.index_copy_(1, s_idx, stu_out["q_n"])
                atmos.q_p.index_copy_(1, s_idx, stu_out["q_p"])
                atmos.q_v.index_copy_(1, s_idx, stu_out["q_v"])
                atmos.q_c.index_copy_(1, s_idx, stu_out["q_c"])
                atmos.q_i.index_copy_(1, s_idx, stu_out["q_i"])
                _suppress_2d_cmt_s = (
                    int(cfg.crm_ny) == 1 and int(cfg.crm_nx) > 1 and not bool(cfg.enable_2d_crm_cmt)
                )
                u_stu_s = u_mynn_sd.index_select(1, s_idx) if _suppress_2d_cmt_s else stu_out["u"]
                v_stu_s = v_mynn_sd.index_select(1, s_idx) if _suppress_2d_cmt_s else stu_out["v"]
                du_crm_c.index_copy_(1, s_idx, (u_stu_s - u_host_new.index_select(1, s_idx)) / dt)
                dv_crm_c.index_copy_(1, s_idx, (v_stu_s - v_host_new.index_select(1, s_idx)) / dt)

                qn_4s, qp_4s, qv_4s, qc_4s, qi_4s, rain_3s, snow_3s = reconstruct_subgrid_heterogeneity(
                    stu_out["q_v"], stu_out["q_c"], stu_out["q_i"], stu_out["q_p"], stu_out["f_cld"],
                    stu_out["precip_rain"], stu_out["precip_snow"], stu_out["f_prec"],
                    s_idx, ny_t, nx_t, step_count=model.step_count,
                    score_cld=stu_out.get("score_cld"),
                    score_prec=stu_out.get("score_prec"),
                    rho_thm_col=atmos.rho_d.index_select(1, s_idx) * stu_out["theta_m"],
                )
                rain_3d.index_copy_(0, s_idx, rain_3s)
                snow_3d.index_copy_(0, s_idx, snow_3s)
                crm.rho_d.index_copy_(
                    1, s_idx,
                    atmos.rho_d.index_select(1, s_idx).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, ny, nx).contiguous(),
                )
                crm_thm_tile_s = _crm4d_to_tile4d(crm.theta_m.index_select(1, s_idx))
                thm_t_new = stu_out["theta_m"].unsqueeze(-1).unsqueeze(-1) + 0.85 * (
                    crm_thm_tile_s - mean_2d(crm_thm_tile_s, keepdim=True)
                )
                thm_0_mc, qv_0_mc = apply_subgrid_surface_microclimate(
                    thm_t_new[0], qv_4s[0],
                    rho_pre_sd[0].index_select(0, s_idx), atmos.dz_c[0].index_select(0, s_idx),
                    exner_all_sd[0].index_select(0, s_idx),
                    sfc_diag_tile["shf"].index_select(0, s_idx), sfc_diag_tile["evap"].index_select(0, s_idx), dt,
                    dthm_cp=stu_out.get("dthm_cp"),
                    dqv_cp=stu_out.get("dqv_cp"),
                )
                thm_t_new[0] = thm_0_mc
                qv_4s[0] = qv_0_mc
                qn_4s[0] = qv_0_mc + qc_4s[0] + qi_4s[0]
                crm.theta_m.index_copy_(1, s_idx, _tile4d_to_crm4d(thm_t_new).contiguous())
                crm.q_n.index_copy_(1, s_idx, _tile4d_to_crm4d(qn_4s).contiguous())
                crm.q_p.index_copy_(1, s_idx, _tile4d_to_crm4d(qp_4s).contiguous())
                crm.q_v.index_copy_(1, s_idx, _tile4d_to_crm4d(qv_4s).contiguous())
                crm.q_c.index_copy_(1, s_idx, _tile4d_to_crm4d(qc_4s).contiguous())
                crm.q_i.index_copy_(1, s_idx, _tile4d_to_crm4d(qi_4s).contiguous())
                crm_u_s = crm.u.index_select(1, s_idx)
                crm_v_s = crm.v.index_select(1, s_idx)
                crm_u_upd = u_stu_s.unsqueeze(-1).unsqueeze(-1) + 0.85 * (crm_u_s - mean_2d(crm_u_s, keepdim=True))
                crm_v_upd = v_stu_s.unsqueeze(-1).unsqueeze(-1) + 0.85 * (crm_v_s - mean_2d(crm_v_s, keepdim=True))
                if stu_out.get("dthm_cp") is not None and stu_out.get("u_gust") is not None:
                    u0_cp, v0_cp = apply_subgrid_coldpool_outflow(
                        u_stu_s[0], v_stu_s[0],
                        stu_out["dthm_cp"],
                        stu_out["u_gust"],
                        s_idx, step_count=model.step_count,
                    )
                    crm_u_upd[0] = _tile3d_to_crm3d(u0_cp)
                    crm_v_upd[0] = _tile3d_to_crm3d(v0_cp)
                crm.u.index_copy_(1, s_idx, crm_u_upd)
                crm.v.index_copy_(1, s_idx, crm_v_upd)
                crm.w.index_copy_(
                    1, s_idx,
                    reconstruct_student_crm_w(
                        crm.w.index_select(1, s_idx),
                        crm.q_c.index_select(1, s_idx),
                        crm.q_i.index_select(1, s_idx),
                        crm.q_p.index_select(1, s_idx),
                        rain_3d.index_select(0, s_idx),
                        snow_3d.index_select(0, s_idx),
                        buoy_cell_pre_sd.index_select(0, s_idx),
                        atmos.z_c.index_select(1, s_idx),
                        dt,
                    ),
                )
                crm.qke.index_copy_(
                    1, s_idx,
                    qke_mynn_sd.index_select(1, s_idx).unsqueeze(-1).unsqueeze(-1).expand(-1, -1, ny, nx).contiguous(),
                )

                model.crm_distill.last_uncertainty.zero_()
                model.crm_distill.last_uncertainty.index_copy_(0, s_idx, stu_unc)
                if _has_stu_2d_cache and _qn_mean_cache is not None and _w_mean_cache is not None and _qke_col_cache is not None:
                    _qn_mean_cache.copy_(crm.q_n.mean(dim=0))
                    _w_mean_cache.copy_(crm.w.mean(dim=0))
                    _qke_col_cache.copy_(mean_2d(crm.qke))

            # Diagnostically relax 2-moment droplet/ice number concentrations on student CRM columns
            # toward activated CCN and Cooper/DeMott INP equilibria so radiation effective radii
            # remain consistent with student-emulated cloud condensate.
            if (not _did_fused_stu_nc_ni) and getattr(crm, "n_c", None) is not None and getattr(crm, "n_i", None) is not None:
                from aoba.microphysics import compute_natural_ccn_inp

                temp_sd_n = (
                    exner_mynn_sd * atmos.theta_m / (1.0 + C.RV_OVER_RD * torch.clamp(atmos.q_v, min=0.0))
                )
                u_sfc_sd = torch.hypot(u_host_new[0], v_host_new[0])
                q_dust_sd_n = atmos.q_dust if (cfg.enable_dust and atmos.q_dust is not None) else None
                n_act_n, n_inp_n = compute_natural_ccn_inp(
                    atmos.rho_d,
                    temp_sd_n,
                    is_ocean=(sfc.surf_type == SURF_OCEAN),
                    u_sfc=u_sfc_sd,
                    q_dust=q_dust_sd_n,
                    ccn_aero=(model.aerosols.ccn_aero_3d_m3 if model.aerosols is not None else None),
                    inp_bc=(model.aerosols.inp_bc_3d if model.aerosols is not None else None),
                )
                alpha_n_sd = float(-math.expm1(-dt / 1800.0))
                keep_n_sd = 1.0 - alpha_n_sd
                if (not crm.n_c.is_contiguous()) or crm.n_c._base is not None:
                    crm.n_c = crm.n_c.contiguous().clone()
                if (not crm.n_i.is_contiguous()) or crm.n_i._base is not None:
                    crm.n_i = crm.n_i.contiguous().clone()
                inv_rho_sd_n = 1.0 / torch.clamp(atmos.rho_d, min=0.05)
                from aoba.microphysics import M_MAX_DROP_KG, M_MAX_ICE_KG
                n_act_4d = (alpha_n_sd * n_act_n * inv_rho_sd_n).unsqueeze(-1).unsqueeze(-1)
                crm.n_c.mul_(keep_n_sd).add_(torch.where(crm.q_c > 1.0e-7, n_act_4d, 0.0))
                torch.maximum(crm.n_c, crm.q_c * (1.0 / M_MAX_DROP_KG), out=crm.n_c)
                crm.n_c.clamp_(min=0.0, max=1.0e10)
                n_inp_4d = (alpha_n_sd * n_inp_n * inv_rho_sd_n).unsqueeze(-1).unsqueeze(-1)
                crm.n_i.mul_(keep_n_sd).add_(torch.where(crm.q_i > 1.0e-8, n_inp_4d, 0.0))
                torch.maximum(crm.n_i, crm.q_i * (1.0 / M_MAX_ICE_KG), out=crm.n_i)
                crm.n_i.clamp_(min=0.0, max=1.0e9)

            # Commit exact genuine teacher state onto active `t_idx` columns only when NOT in
            # shadow-coupled SparseCRMPool mode (in shadow mode, all host cells evolve homogeneously
            # via the distilled conservation closure to eliminate single-cell CISK chimneys & halos).
            if not shadow_pool:
                atmos.theta_m.index_copy_(1, t_idx, thm_t_post)
                atmos.q_n.index_copy_(1, t_idx, qn_t_post)
                atmos.q_p.index_copy_(1, t_idx, qp_t_post)
                atmos.q_v.index_copy_(1, t_idx, qv_t_post)
                atmos.q_c.index_copy_(1, t_idx, qc_t_post)
                atmos.q_i.index_copy_(1, t_idx, qi_t_post)
                du_crm_c.index_copy_(1, t_idx, (u_t_post - u_host_new.index_select(1, t_idx)) / dt)
                dv_crm_c.index_copy_(1, t_idx, (v_t_post - v_host_new.index_select(1, t_idx)) / dt)
                rain_3d.index_copy_(0, t_idx, rain_t_tile)
                snow_3d.index_copy_(0, t_idx, snow_t_tile)
                if has_pool:
                    crm.rho_d.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.rho_d, from_full=True))
                    crm.u.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.u, from_full=True))
                    crm.v.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.v, from_full=True))
                    crm.w.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.w, from_full=True))
                    crm.theta_m.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.theta_m, from_full=True))
                    crm.q_n.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.q_n, from_full=True))
                    crm.q_p.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.q_p, from_full=True))
                    crm.q_v.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.q_v, from_full=True))
                    crm.q_c.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.q_c, from_full=True))
                    crm.q_i.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.q_i, from_full=True))
                    crm.qke.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.qke, from_full=True))
                    if getattr(crm, "n_c", None) is not None and getattr(sub_crm_t, "n_c", None) is not None:
                        crm.n_c.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.n_c, from_full=True))
                    if getattr(crm, "n_i", None) is not None and getattr(sub_crm_t, "n_i", None) is not None:
                        crm.n_i.index_copy_(1, t_idx, _crm4d_to_tile4d(sub_crm_t.n_i, from_full=True))
                else:
                    crm.rho_d.index_copy_(1, t_idx, sub_crm_t.rho_d)
                    crm.u.index_copy_(1, t_idx, sub_crm_t.u)
                    crm.v.index_copy_(1, t_idx, sub_crm_t.v)
                    crm.w.index_copy_(1, t_idx, sub_crm_t.w)
                    crm.theta_m.index_copy_(1, t_idx, sub_crm_t.theta_m)
                    crm.q_n.index_copy_(1, t_idx, sub_crm_t.q_n)
                    crm.q_p.index_copy_(1, t_idx, sub_crm_t.q_p)
                    crm.q_v.index_copy_(1, t_idx, sub_crm_t.q_v)
                    crm.q_c.index_copy_(1, t_idx, sub_crm_t.q_c)
                    crm.q_i.index_copy_(1, t_idx, sub_crm_t.q_i)
                    crm.qke.index_copy_(1, t_idx, sub_crm_t.qke)
                    for opt_attr in ("n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g"):
                        src_f = getattr(sub_crm_t, opt_attr, None)
                        if src_f is not None:
                            dst_f = getattr(crm, opt_attr, None)
                            if dst_f is None:
                                dst_f = torch.zeros_like(crm.q_c)
                                setattr(crm, opt_attr, dst_f)
                            dst_f.index_copy_(1, t_idx, src_f)
                if _has_stu_2d_cache and _qn_mean_cache is not None and _w_mean_cache is not None and _qke_col_cache is not None:
                    _qn_mean_cache.copy_(crm.q_n.mean(dim=0))
                    _w_mean_cache.copy_(crm.w.mean(dim=0))
                    _qke_col_cache.copy_(mean_2d(crm.qke))
            rain_new_sub = rain_3d.reshape(m_sub)
            snow_new_sub = snow_3d.reshape(m_sub)

            model.crm_distill.steps_seen += 1
            if not _use_split_lt:
                model.crm_distill.teacher_frac_last = float(t_idx.numel()) / float(max(nc, 1))
                lt_teacher_crm = sub_crm_t
                lt_t_idx = t_idx
                lt_s_idx = s_idx
                lt_rain_t = rain_t_tile
                lt_snow_t = snow_t_tile
                lt_post_means = (rho_t_mean, thm_t_post, qv_t_post, qc_t_post, qi_t_post, qp_t_post)
            else:
                lt_teacher_crm = pool.crm
                lt_t_idx = t_idx
                lt_s_idx = s_idx
                lt_rain_t = None
                lt_snow_t = None
                lt_post_means = None
        else:
            # High-top subtropical/stratospheric jets below ~28 km can exceed ~60 m/s; scale RK3 CRM substeps automatically from cfg without GPU sync.
            n_crm_dyn_eff = _compute_crm_dyn_substeps(cfg, dt)

            def _step_crm_guarded(target_crm: CRMState, **step_kw: Any) -> Any:
                fb = (
                    mean_2d(target_crm.rho_d, keepdim=True).expand_as(target_crm.rho_d).clone(),
                    mean_2d(target_crm.theta_m, keepdim=True).expand_as(target_crm.theta_m).clone(),
                    mean_2d(target_crm.q_n, keepdim=True).expand_as(target_crm.q_n).clone(),
                    mean_2d(target_crm.q_p, keepdim=True).expand_as(target_crm.q_p).clone(),
                    mean_2d(target_crm.q_v, keepdim=True).expand_as(target_crm.q_v).clone(),
                    mean_2d(target_crm.q_c, keepdim=True).expand_as(target_crm.q_c).clone(),
                    mean_2d(target_crm.q_i, keepdim=True).expand_as(target_crm.q_i).clone(),
                    mean_2d(target_crm.u, keepdim=True).expand_as(target_crm.u).clone(),
                    mean_2d(target_crm.v, keepdim=True).expand_as(target_crm.v).clone(),
                )
                sp_out = step_crm_physics_and_dynamics(crm=target_crm, n_dyn_substeps=n_crm_dyn_eff, **step_kw)
                ok_1d = (
                    torch.isfinite(target_crm.rho_d).all(dim=(0, 2, 3))
                    & torch.isfinite(target_crm.theta_m).all(dim=(0, 2, 3))
                    & ((target_crm.theta_m > 100.0) & (target_crm.theta_m < 1.0e5)).all(dim=(0, 2, 3))
                    & torch.isfinite(target_crm.q_n).all(dim=(0, 2, 3))
                    & torch.isfinite(target_crm.q_c).all(dim=(0, 2, 3))
                    & torch.isfinite(target_crm.q_i).all(dim=(0, 2, 3))
                    & torch.isfinite(target_crm.u).all(dim=(0, 2, 3))
                    & torch.isfinite(target_crm.v).all(dim=(0, 2, 3))
                    & torch.isfinite(target_crm.w).all(dim=(0, 2, 3))
                    & torch.isfinite(sp_out.precip_rain)
                    & torch.isfinite(sp_out.precip_snow)
                )
                ok_4d = ok_1d.view(1, -1, 1, 1)
                for attr, fb_t in zip(("rho_d", "theta_m", "q_n", "q_p", "q_v", "q_c", "q_i", "u", "v"), fb):
                    cur_t = getattr(target_crm, attr)
                    cur_t.copy_(torch.where(ok_4d, torch.nan_to_num(cur_t, nan=0.0), fb_t))
                target_crm.w.copy_(torch.where(ok_4d, torch.nan_to_num(target_crm.w, nan=0.0), torch.zeros_like(target_crm.w)))
                for opt_a in ("n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g"):
                    ft = getattr(target_crm, opt_a, None)
                    if ft is not None:
                        ft.copy_(torch.where(ok_4d, torch.nan_to_num(ft, nan=0.0, posinf=0.0, neginf=0.0), torch.zeros_like(ft)))
                sp_out.precip_rain = torch.where(ok_1d, torch.nan_to_num(sp_out.precip_rain, nan=0.0), torch.zeros_like(sp_out.precip_rain))
                sp_out.precip_snow = torch.where(ok_1d, torch.nan_to_num(sp_out.precip_snow, nan=0.0), torch.zeros_like(sp_out.precip_snow))
                if sp_out.precip_rain_sub is not None:
                    sp_out.precip_rain_sub = torch.where(
                        ok_1d.view(-1, 1, 1), torch.nan_to_num(sp_out.precip_rain_sub, nan=0.0), torch.zeros_like(sp_out.precip_rain_sub)
                    )
                if sp_out.precip_snow_sub is not None:
                    sp_out.precip_snow_sub = torch.where(
                        ok_1d.view(-1, 1, 1), torch.nan_to_num(sp_out.precip_snow_sub, nan=0.0), torch.zeros_like(sp_out.precip_snow_sub)
                    )
                return sp_out

            _want_up_w = bool(use_distill and distill_sel is None and model.crm_distill is not None)
            _qpl_w_all: torch.Tensor | None = None
            _qtot_w_all: torch.Tensor | None = None
            _mup_w_all: torch.Tensor | None = None
            _qpnet_w_all: torch.Tensor | None = None
            if chunk >= nc and n_sub == n_crm:
                rho_scale = (atmos.rho_d / torch.clamp(mean_2d(crm.rho_d), min=1.0e-8)).unsqueeze(-1).unsqueeze(-1)
                crm.rho_d = torch.clamp(crm.rho_d * rho_scale, min=1.0e-8)
                crm.f_coriolis = mesh.f_cell
                _az_full = (
                    compute_crm_curtain_azimuth(
                        torch.arange(nc, device=atmos.rho_d.device),
                        u_host_new,
                        v_host_new,
                        atmos.z_c,
                        mode=str(getattr(cfg, "crm_orientation_mode", "random")),
                    )
                    if (int(ny) == 1 and int(nx) > 1)
                    else None
                )
                sp = _step_crm_guarded(
                    crm,
                    vgrid=vgrid,
                    dt_crm=dt,
                    u_host_target=u_host_new,
                    v_host_target=v_host_new,
                    tau_sp_mom=dt,
                    dtheta_m_ls_dt=dthm_ls,
                    dq_n_ls_dt=dqn_ls,
                    sfc_fluxes=SurfaceFluxDiagnostics(**sfc_diag_tile),
                    rad_heating_k_s=q_rad_4d,
                    z_c_col=atmos.z_c,
                    z_w_col=atmos.z_w,
                    dz_c_col=atmos.dz_c,
                    microphysics_scheme=cfg.microphysics_scheme,
                    is_ocean_sub=is_ocn_tile,
                    u_sfc_sub=u_sfc_tile,
                    q_dust_sub=q_dust_4d,
                    k_top_crm=k_top_crm_sp,
                    dq_p_ls_dt=dqp_ls,
                    ccn_aero_sub=ccn_aero_4d if ccn_aero_4d is not None else ccn_aero_tile,
                    inp_bc_sub=inp_bc_4d,
                    enable_2d_crm_cmt=bool(cfg.enable_2d_crm_cmt),
                    crm_azimuth_rad=_az_full,
                    return_updraft_diag=_want_up_w,
                )
                if _want_up_w and sp.q_out_plume_diag is not None:
                    _qpl_w_all = torch.nan_to_num(sp.q_out_plume_diag, nan=0.0, posinf=0.0, neginf=0.0)
                    _qtot_w_all = torch.nan_to_num(sp.q_out_tot_diag, nan=0.0, posinf=0.0, neginf=0.0)
                    _mup_w_all = torch.nan_to_num(sp.m_up_diag, nan=0.0, posinf=0.0, neginf=0.0)
                    if sp.q_precip_net_diag is not None:
                        _qpnet_w_all = torch.nan_to_num(sp.q_precip_net_diag, nan=0.0, posinf=0.0, neginf=0.0)
                rho_crm_mean = mean_2d(crm.rho_d)
                inv_rho_crm = 1.0 / torch.clamp(rho_crm_mean, min=1.0e-8)
                atmos.rho_d = rho_crm_mean
                atmos.theta_m = mean_2d(crm.rho_d * crm.theta_m) * inv_rho_crm
                atmos.q_n = mean_2d(crm.rho_d * crm.q_n) * inv_rho_crm
                atmos.q_p = mean_2d(crm.rho_d * crm.q_p) * inv_rho_crm
                atmos.q_v = mean_2d(crm.rho_d * crm.q_v) * inv_rho_crm
                atmos.q_c = mean_2d(crm.rho_d * crm.q_c) * inv_rho_crm
                atmos.q_i = mean_2d(crm.rho_d * crm.q_i) * inv_rho_crm
                du_crm_c = (mean_2d(crm.u) - u_host_new) / dt
                dv_crm_c = (mean_2d(crm.v) - v_host_new) / dt
                if sp.precip_rain_sub is not None and sp.precip_snow_sub is not None:
                    rain_new_sub = sp.precip_rain_sub.reshape(m_sub)
                    snow_new_sub = sp.precip_snow_sub.reshape(m_sub)
                else:
                    rain_new_sub = _cell_to_sub(sp.precip_rain, nc, n_sub)
                    snow_new_sub = _cell_to_sub(sp.precip_snow, nc, n_sub)
                if k_top_crm_sp is not None and sp.gw_tau_x is not None and sp.gw_tau_y is not None:
                    model.rad_cache["_sp_gw_tx"] = torch.nan_to_num(sp.gw_tau_x.detach(), nan=0.0, posinf=0.0, neginf=0.0)
                    model.rad_cache["_sp_gw_ty"] = torch.nan_to_num(sp.gw_tau_y.detach(), nan=0.0, posinf=0.0, neginf=0.0)
                    model.rad_cache["_sp_gw_mask"] = torch.ones_like(sp.gw_tau_x)
            else:
                rain_3d = rain_new_sub.reshape(nc, ny_t, nx_t)
                snow_3d = snow_new_sub.reshape(nc, ny_t, nx_t)
                _gw_tx_acc = torch.zeros((nc,), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype) if k_top_crm_sp is not None else None
                _gw_ty_acc = torch.zeros_like(_gw_tx_acc) if _gw_tx_acc is not None else None
                _chunk_cap = 262144 if atmos.rho_d.device.type == "cuda" else 65536
                eff_chunk = min(chunk, max(1, _chunk_cap // max(n_crm, 1))) if n_sub < n_crm else chunk
                for i0 in range(0, nc, eff_chunk):
                    i1 = min(i0 + eff_chunk, nc)
                    sl = slice(i0, i1)
                    rho_crm_sl = crm.rho_d[:, sl]
                    rho_scale_sl = (atmos.rho_d[:, sl] / torch.clamp(mean_2d(rho_crm_sl), min=1.0e-8)).unsqueeze(-1).unsqueeze(-1)
                    sub_crm = CRMState(
                        rho_d=torch.clamp(rho_crm_sl * rho_scale_sl, min=1.0e-8),
                        u=crm.u[:, sl],
                        v=crm.v[:, sl],
                        w=crm.w[:, sl],
                        theta_m=crm.theta_m[:, sl],
                        q_n=crm.q_n[:, sl],
                        q_p=crm.q_p[:, sl],
                        q_v=crm.q_v[:, sl],
                        q_c=crm.q_c[:, sl],
                        q_i=crm.q_i[:, sl],
                        qke=crm.qke[:, sl],
                        dx=cfg.crm_dx,
                        dy=cfg.crm_dx,
                        f_coriolis=mesh.f_cell[sl],
                        n_c=crm.n_c[:, sl] if crm.n_c is not None else None,
                        n_i=crm.n_i[:, sl] if crm.n_i is not None else None,
                        q_r=crm.q_r[:, sl] if getattr(crm, "q_r", None) is not None else None,
                        q_s=crm.q_s[:, sl] if getattr(crm, "q_s", None) is not None else None,
                        q_g=crm.q_g[:, sl] if getattr(crm, "q_g", None) is not None else None,
                        n_r=crm.n_r[:, sl] if getattr(crm, "n_r", None) is not None else None,
                        n_s=crm.n_s[:, sl] if getattr(crm, "n_s", None) is not None else None,
                        n_g=crm.n_g[:, sl] if getattr(crm, "n_g", None) is not None else None,
                    )
                    sub_sfc = SurfaceFluxDiagnostics(**{k: _tile3d_to_crm3d(v[sl]) for k, v in sfc_diag_tile.items()})
                    _az_sl = (
                        compute_crm_curtain_azimuth(
                            torch.arange(i0, i1, device=atmos.rho_d.device),
                            u_host_new[:, sl],
                            v_host_new[:, sl],
                            atmos.z_c[:, sl],
                            mode=str(getattr(cfg, "crm_orientation_mode", "random")),
                        )
                        if (int(ny) == 1 and int(nx) > 1)
                        else None
                    )
                    sp = _step_crm_guarded(
                        sub_crm,
                        vgrid=vgrid,
                        dt_crm=dt,
                        u_host_target=u_host_new[:, sl],
                        v_host_target=v_host_new[:, sl],
                        tau_sp_mom=dt,
                        dtheta_m_ls_dt=dthm_ls[:, sl],
                        dq_n_ls_dt=dqn_ls[:, sl],
                        sfc_fluxes=sub_sfc,
                        rad_heating_k_s=q_rad_4d[:, sl],
                        z_c_col=atmos.z_c[:, sl],
                        z_w_col=atmos.z_w[:, sl],
                        dz_c_col=atmos.dz_c[:, sl],
                        microphysics_scheme=cfg.microphysics_scheme,
                        is_ocean_sub=_tile3d_to_crm3d(is_ocn_tile[sl]),
                        u_sfc_sub=_tile3d_to_crm3d(u_sfc_tile[sl]),
                        q_dust_sub=q_dust_4d[:, sl] if q_dust_4d is not None else None,
                        k_top_crm=k_top_crm_sp,
                        dq_p_ls_dt=dqp_ls[:, sl],
                        ccn_aero_sub=(
                            ccn_aero_4d[:, sl]
                            if ccn_aero_4d is not None
                            else (_tile3d_to_crm3d(ccn_aero_tile[sl]) if ccn_aero_tile is not None else None)
                        ),
                        inp_bc_sub=inp_bc_4d[:, sl] if inp_bc_4d is not None else None,
                        enable_2d_crm_cmt=bool(cfg.enable_2d_crm_cmt),
                        crm_azimuth_rad=_az_sl,
                        return_updraft_diag=_want_up_w,
                    )
                    if _want_up_w and sp.q_out_plume_diag is not None:
                        if _qpl_w_all is None:
                            _qpl_w_all = torch.zeros((nz, nc), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)
                            _qtot_w_all = torch.zeros((nz, nc), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)
                            _mup_w_all = torch.zeros((nz, nc), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)
                            _qpnet_w_all = torch.zeros((nz, nc), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)
                        _qpl_w_all[:, sl] = torch.nan_to_num(sp.q_out_plume_diag, nan=0.0, posinf=0.0, neginf=0.0)
                        _qtot_w_all[:, sl] = torch.nan_to_num(sp.q_out_tot_diag, nan=0.0, posinf=0.0, neginf=0.0)
                        _mup_w_all[:, sl] = torch.nan_to_num(sp.m_up_diag, nan=0.0, posinf=0.0, neginf=0.0)
                        if sp.q_precip_net_diag is not None and _qpnet_w_all is not None:
                            _qpnet_w_all[:, sl] = torch.nan_to_num(sp.q_precip_net_diag, nan=0.0, posinf=0.0, neginf=0.0)
                    crm.rho_d[:, sl] = sub_crm.rho_d
                    crm.u[:, sl] = sub_crm.u
                    crm.v[:, sl] = sub_crm.v
                    crm.w[:, sl] = sub_crm.w
                    crm.theta_m[:, sl] = sub_crm.theta_m
                    crm.q_n[:, sl] = sub_crm.q_n
                    crm.q_p[:, sl] = sub_crm.q_p
                    crm.q_v[:, sl] = sub_crm.q_v
                    crm.q_c[:, sl] = sub_crm.q_c
                    crm.q_i[:, sl] = sub_crm.q_i
                    crm.qke[:, sl] = sub_crm.qke
                    for opt_attr in ("n_c", "n_i", "q_r", "q_s", "q_g", "n_r", "n_s", "n_g"):
                        src_f = getattr(sub_crm, opt_attr, None)
                        if src_f is not None:
                            dst_f = getattr(crm, opt_attr, None)
                            if dst_f is None:
                                dst_f = torch.zeros_like(crm.q_c)
                                setattr(crm, opt_attr, dst_f)
                            dst_f[:, sl] = src_f

                    rho_crm_mean = mean_2d(sub_crm.rho_d)
                    inv_rho_crm = 1.0 / torch.clamp(rho_crm_mean, min=1.0e-8)
                    atmos.rho_d[:, sl] = rho_crm_mean
                    atmos.theta_m[:, sl] = mean_2d(sub_crm.rho_d * sub_crm.theta_m) * inv_rho_crm
                    atmos.q_n[:, sl] = mean_2d(sub_crm.rho_d * sub_crm.q_n) * inv_rho_crm
                    atmos.q_p[:, sl] = mean_2d(sub_crm.rho_d * sub_crm.q_p) * inv_rho_crm
                    atmos.q_v[:, sl] = mean_2d(sub_crm.rho_d * sub_crm.q_v) * inv_rho_crm
                    atmos.q_c[:, sl] = mean_2d(sub_crm.rho_d * sub_crm.q_c) * inv_rho_crm
                    atmos.q_i[:, sl] = mean_2d(sub_crm.rho_d * sub_crm.q_i) * inv_rho_crm

                    du_crm_c[:, sl] = (mean_2d(sub_crm.u) - u_host_new[:, sl]) / dt
                    dv_crm_c[:, sl] = (mean_2d(sub_crm.v) - v_host_new[:, sl]) / dt
                    if sp.precip_rain_sub is not None and sp.precip_snow_sub is not None:
                        rain_3d[sl] = _crm3d_to_tile3d(sp.precip_rain_sub)
                        snow_3d[sl] = _crm3d_to_tile3d(sp.precip_snow_sub)
                    else:
                        rain_3d[sl] = sp.precip_rain.unsqueeze(-1).unsqueeze(-1)
                        snow_3d[sl] = sp.precip_snow.unsqueeze(-1).unsqueeze(-1)
                    if _gw_tx_acc is not None and _gw_ty_acc is not None and sp.gw_tau_x is not None and sp.gw_tau_y is not None:
                        _gw_tx_acc[sl] = torch.nan_to_num(sp.gw_tau_x.detach(), nan=0.0, posinf=0.0, neginf=0.0)
                        _gw_ty_acc[sl] = torch.nan_to_num(sp.gw_tau_y.detach(), nan=0.0, posinf=0.0, neginf=0.0)
                if _gw_tx_acc is not None and _gw_ty_acc is not None:
                    model.rad_cache["_sp_gw_tx"] = _gw_tx_acc
                    model.rad_cache["_sp_gw_ty"] = _gw_ty_acc
                    model.rad_cache["_sp_gw_mask"] = torch.ones_like(_gw_tx_acc)

        if use_distill and distill_sel is None and model.crm_distill is not None:
            # Warmup phase: 100% genuine CRM ran above; collect stratified teacher pairs and pre-train student
            rain_cell_w = _sub_to_cell(rain_new_sub, nc, n_sub)
            snow_cell_w = _sub_to_cell(snow_new_sub, nc, n_sub)
            n_samp = min(nc, 512)
            if n_samp < nc:
                w_idx = torch.randperm(nc, device=atmos.rho_d.device)[:n_samp]
            else:
                w_idx = torch.arange(nc, device=atmos.rho_d.device)
            u_post_w = u_host_new[:, w_idx] + dt * du_crm_c[:, w_idx]
            v_post_w = v_host_new[:, w_idx] + dt * dv_crm_c[:, w_idx]
            f_cld_w = mean_2d(torch.clamp(((crm.q_c[:, w_idx] + crm.q_i[:, w_idx]) - 2.0e-7) / 2.8e-6, min=0.0, max=1.0).to(atmos.q_n.dtype))
            f_prec_w = mean_2d(
                ((rain_new_sub.reshape(nc, ny_t, nx_t)[w_idx] + snow_new_sub.reshape(nc, ny_t, nx_t)[w_idx]) > 1.0e-7).to(atmos.q_n.dtype)
            )
            # Advance exact same operator-split host 1D MYNN baseline (do_sat_adj=False) on warmup samples
            # so warmup replay targets are 100% consistent with post-warmup student inference (zero double-mixing).
            buoy_cell_all_w = _sub_to_cell(sfc_diag_sub.buoy_flux, nc, n_sub)
            buoy_cell_w = buoy_cell_all_w[w_idx]
            (
                u_mynn_w, v_mynn_w, thm_mynn_w, qn_mynn_w, _,
                _, _, qv_mynn_w, qc_mynn_w, qi_mynn_w,
            ) = step_mynn_level25(
                rho_d=rho_pre_sd[:, w_idx],
                u=u_host_new[:, w_idx],
                v=v_host_new[:, w_idx],
                theta_m_c=thm_post_ls_sd[:, w_idx],
                q_n=qn_pre_sd[:, w_idx],
                q_v=qv_pre_sd[:, w_idx],
                q_c=qc_pre_sd[:, w_idx],
                q_i=qi_pre_sd[:, w_idx],
                qke=qke_pre_sd[:, w_idx],
                z_c=atmos.z_c[:, w_idx],
                z_w=atmos.z_w[:, w_idx],
                dz_c=atmos.dz_c[:, w_idx],
                u_star=ustar_cell_pre[w_idx],
                sfc_buoy_flux=buoy_cell_w,
                tau_x_sfc=tx_cell_pre[w_idx],
                tau_y_sfc=ty_cell_pre[w_idx],
                shf_sfc=shf_cell_pre[w_idx],
                evap_sfc=evap_cell_pre[w_idx],
                dt=dt,
                return_hydrometeors=True,
                do_sat_adj=False,
                return_km_kh=False,
            )
            _, exner_mynn_w, temp_mynn_w = diagnose_pressure_temperature(rho_pre_sd[:, w_idx], thm_mynn_w, qv_mynn_w)
            zero_sfc_w = torch.zeros_like(shf_cell_pre[w_idx])
            _cm_w = get_convective_memory_features(model.crm_distill, buoy_cell_all_w)[w_idx]
            m_org_w = torch.clamp(_cm_w[:, 1] / 2.5, min=0.0, max=1.0)
            buoy_cbl_w = _compute_lagged_cbl_buoyancy(buoy_cell_w, _cm_w[:, 2])
            ctx_p_w, ctx_s_w, tgt_p_w, tgt_s_w = pack_teacher_context_and_targets(
                rho_pre_sd[:, w_idx], atmos.dz_c[:, w_idx], exner_mynn_w, temp_mynn_w[0],
                thm_mynn_w, qn_mynn_w, qp_pre_sd[:, w_idx],
                qc_mynn_w, qi_mynn_w, u_mynn_w, v_mynn_w,
                zero_sfc_w, zero_sfc_w, zero_sfc_w, zero_sfc_w,
                atmos.theta_m[:, w_idx], atmos.q_n[:, w_idx], atmos.q_p[:, w_idx],
                atmos.q_c[:, w_idx], atmos.q_i[:, w_idx], u_post_w, v_post_w,
                rain_cell_w[w_idx], snow_cell_w[w_idx], f_cld_w, f_prec_w,
                buoy_flux_sfc=buoy_cbl_w,
                m_org=m_org_w,
                rho_post=mean_2d(crm.rho_d[:, w_idx]),
                q_out_plume_tgt=_qpl_w_all[:, w_idx] if _qpl_w_all is not None else None,
                q_out_tot_tgt=_qtot_w_all[:, w_idx] if _qtot_w_all is not None else None,
                m_up_tgt=_mup_w_all[:, w_idx] if _mup_w_all is not None else None,
                q_precip_net_tgt=_qpnet_w_all[:, w_idx] if _qpnet_w_all is not None else None,
            )
            rain_w_tile = rain_new_sub.reshape(nc, ny_t, nx_t)[w_idx]
            snow_w_tile = snow_new_sub.reshape(nc, ny_t, nx_t)[w_idx]
            thm0_w_tile = _crm3d_to_tile3d(crm.theta_m[0, w_idx])
            qv0_w_tile = _crm3d_to_tile3d(crm.q_v[0, w_idx])
            u0_w_c, v0_w_c = _center_crm_uv0(crm.u[0, w_idx], crm.v[0, w_idx])
            u0_w_tile = _crm3d_to_tile3d(u0_w_c)
            v0_w_tile = _crm3d_to_tile3d(v0_w_c)
            tgt_maps_w, has_map_w = (
                extract_spatial_targets(
                    _crm4d_to_tile4d(crm.q_c[:, w_idx]), _crm4d_to_tile4d(crm.q_i[:, w_idx]),
                    rain_w_tile,
                    snow_w_tile,
                    rho_pre_sd[:, w_idx] * atmos.dz_c[:, w_idx],
                    thm0_3d=thm0_w_tile,
                    qv0_3d=qv0_w_tile,
                    u0_3d=u0_w_tile,
                    v0_3d=v0_w_tile,
                )
                if sub_maps_all_sd is not None
                else (None, None)
            )
            if bool(cfg.enable_distill_shadow_diag) and (model.step_count < 8 or (model.step_count % 4 == 0)):
                wind0_w_tile = _crm3d_to_tile3d(torch.hypot(u0_w_c, v0_w_c))
                land_mask_w_tile = (sfc_sub.surf_type.reshape(nc, ny_t, nx_t)[w_idx] == SURF_LAND)
                evaluate_crm_shadow_on_teachers(
                    model.crm_distill, x_all_sd[w_idx],
                    rho_pre_sd[:, w_idx], atmos.dz_c[:, w_idx], exner_mynn_w, temp_mynn_w[0],
                    thm_mynn_w, qn_mynn_w, qp_pre_sd[:, w_idx],
                    qc_mynn_w, qi_mynn_w, u_mynn_w, v_mynn_w,
                    zero_sfc_w, zero_sfc_w, zero_sfc_w, zero_sfc_w,
                    dt,
                    thm_t_post=atmos.theta_m[:, w_idx], qn_t_post=atmos.q_n[:, w_idx],
                    qc_t_post=atmos.q_c[:, w_idx], qi_t_post=atmos.q_i[:, w_idx],
                    u_t_post=u_post_w, v_t_post=v_post_w,
                    rain_t_cell=rain_cell_w[w_idx], snow_t_cell=snow_cell_w[w_idx], f_cld_t=f_cld_w,
                    sub_maps_t=(sub_maps_all_sd[w_idx] if sub_maps_all_sd is not None else None),
                    rain_t_tile=rain_w_tile, snow_t_tile=snow_w_tile,
                    thm0_t_tile=thm0_w_tile, qv0_t_tile=qv0_w_tile, wind0_t_tile=wind0_w_tile,
                    land_mask_tile=land_mask_w_tile,
                    shf_tile=sfc_diag_tile["shf"][w_idx], evap_tile=sfc_diag_tile["evap"][w_idx],
                    t_cell_idx=w_idx,
                    step_count=model.step_count,
                    buoy_flux_sfc=buoy_cbl_w,
                    m_org=m_org_w,
                )
            train_student_online(
                model.crm_distill, x_all_sd[w_idx], ctx_p_w, ctx_s_w, tgt_p_w, tgt_s_w, dt,
                sub_maps_fresh=(sub_maps_all_sd[w_idx] if sub_maps_all_sd is not None else None),
                tgt_maps_fresh=tgt_maps_w,
                tgt_has_map_fresh=has_map_w,
                allow_reservoir=(not _in_crm_coldstart(cfg, model.crm_distill)),
            )
            model.crm_distill.teacher_frac_last = 1.0
            model.crm_distill.steps_seen += 1

        if (
            (not _do_sp_1d_cmt)
            and can_use_cuda_graph(atmos.rho_d.device)
            and can_use_elem_metal(atmos.rho_d)
        ):
            _use_cmem_cg = use_distill and (model.crm_distill is not None)
            if _use_cmem_cg:
                from aoba.crm_self_distill import _ensure_convective_memory

                assert model.crm_distill is not None
                _ensure_convective_memory(model.crm_distill, buoy_cell_pre_sd)
                assert (
                    model.crm_distill.mem_prec_fast is not None
                    and model.crm_distill.mem_prec_slow is not None
                    and model.crm_distill.mem_buoy_slow is not None
                )
            _atm_is_c_pt = (atmos_mode == "c")
            _opt_in_pt: list[torch.Tensor] = [
                atmos.rho_d, atmos.theta_m, thm_before_crm, q_rad_sub,
                du_crm_c, dv_crm_c, atmos.u_edge, rain_new_sub, snow_new_sub,
            ]
            if not _atm_is_c_pt:
                ensure_atmos_grid_state(mesh, atmos, atmos_mode)
                assert atmos.u_xyz is not None
                _opt_in_pt.append(atmos.u_xyz)
            if _use_cmem_cg:
                assert model.crm_distill is not None
                assert (
                    model.crm_distill.mem_prec_fast is not None
                    and model.crm_distill.mem_prec_slow is not None
                    and model.crm_distill.mem_buoy_slow is not None
                )
                _opt_in_pt.extend([
                    buoy_cell_pre_sd,
                    model.crm_distill.mem_prec_fast,
                    model.crm_distill.mem_prec_slow,
                    model.crm_distill.mem_buoy_slow,
                ])
            _pt_key = (
                "ossp_post_tile",
                get_obj_cuda_graph_uid(model.crm_distill) if _use_cmem_cg and model.crm_distill is not None else 0,
                id(mesh), int(atmos.z_c.data_ptr()),
                nz, nc, n_sub, _n_qrad_sub, atmos_mode, _du_crm_is_inc, _use_cmem_cg, round(float(dt), 6),
            )

            def _ossp_post_tile_cg_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
                rho_i, thm_i, thm_b_i, qrad_i, du_i, dv_i, u_edge_i, rn_s_i, sn_s_i = inp[:9]
                p = 9
                u_xyz_i = inp[p] if (not _atm_is_c_pt) else None
                if not _atm_is_c_pt: p += 1
                qcd = dispatch_q_conv_diag_metal(rho_i, thm_i, thm_b_i, qrad_i, dt, _n_qrad_sub)
                atm_cp = copy.copy(atmos)
                atm_cp.u_edge = u_edge_i
                atm_cp.u_xyz = u_xyz_i
                if _atm_is_c_pt:
                    du_sp_edge = project_cell_vectors_to_edges(mesh, du_i, dv_i)
                    atm_cp.u_edge = u_edge_i + dt * du_sp_edge
                elif _du_crm_is_inc:
                    add_atmos_cell_wind_increment(mesh, atm_cp, du_i, dv_i)
                else:
                    add_atmos_cell_wind_increment(mesh, atm_cp, dt * du_i, dt * dv_i)
                rn_c = _sub_to_cell(rn_s_i, nc, n_sub)
                sn_c = _sub_to_cell(sn_s_i, nc, n_sub)
                outs_pt: list[torch.Tensor] = [qcd, atm_cp.u_edge, rn_c, sn_c]
                if not _atm_is_c_pt:
                    assert atm_cp.u_xyz is not None
                    outs_pt.append(atm_cp.u_xyz)
                if _use_cmem_cg:
                    assert model.crm_distill is not None
                    buoy_i = inp[p]
                    cd_cp = copy.copy(model.crm_distill)
                    cd_cp.mem_prec_fast = inp[p + 1].clone()
                    cd_cp.mem_prec_slow = inp[p + 2].clone()
                    cd_cp.mem_buoy_slow = inp[p + 3].clone()
                    update_convective_memory(
                        cd_cp, (rn_c + sn_c) * C.SECONDS_PER_DAY, buoy_i, dt,
                        mesh=mesh, u_edge=atm_cp.u_edge, z_c=atmos.z_c, dz_c=atmos.dz_c,
                    )
                    outs_pt.extend([cd_cp.mem_prec_fast, cd_cp.mem_prec_slow, cd_cp.mem_buoy_slow])
                return outs_pt

            _pt_out = run_cuda_graph_cached(
                _pt_key, _opt_in_pt, _ossp_post_tile_cg_body,
                warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"ossp_post_tile_{_m_cg_uid}",
            )
            model.q_conv_diag, atmos.u_edge, rain_new, snow_new = _pt_out[:4]
            _oq_pt = 4
            if not _atm_is_c_pt:
                atmos.u_xyz = _pt_out[_oq_pt]; _oq_pt += 1
            if _use_cmem_cg and model.crm_distill is not None:
                model.crm_distill.mem_prec_fast = _pt_out[_oq_pt]
                model.crm_distill.mem_prec_slow = _pt_out[_oq_pt + 1]
                model.crm_distill.mem_buoy_slow = _pt_out[_oq_pt + 2]
            _did_cg_ossp_post_tile = True
        else:
            if (not _do_sp_1d_cmt) and can_use_elem_metal(atmos.rho_d):
                model.q_conv_diag = dispatch_q_conv_diag_metal(
                    atmos.rho_d, atmos.theta_m, thm_before_crm, q_rad_sub, dt, _n_qrad_sub,
                )
            else:
                _, pi_post_crm, _ = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
                q_rad_cell = _sub_to_cell(q_rad_sub, nc, _n_qrad_sub)
                model.q_conv_diag = torch.clamp(((atmos.theta_m - thm_before_crm) / dt) * pi_post_crm - q_rad_cell, min=0.0)
            if _do_sp_1d_cmt:
                u_post_all = u_host_new + dt * du_crm_c
                v_post_all = v_host_new + dt * dv_crm_c
                precip_tot_c = _sub_to_cell(rain_new_sub + snow_new_sub, nc, n_sub)
                u_cmt, v_cmt, dth_m_cmt, _ = compute_convective_momentum_transport(
                    atmos.rho_d,
                    u_post_all,
                    v_post_all,
                    atmos.theta_m,
                    atmos.q_v,
                    atmos.q_c,
                    atmos.q_i,
                    model.q_conv_diag,
                    precip_tot_c,
                    atmos.z_c,
                    atmos.z_w,
                    atmos.dz_c,
                    dt,
                    c_pg=float(getattr(cfg, "cmt_pg_factor", 0.55)),
                    exner=pi_post_crm,
                    return_km=False,
                )
                du_cmt_inc = u_cmt - u_post_all
                dv_cmt_inc = v_cmt - v_post_all
                du_crm_c = du_crm_c + du_cmt_inc / dt
                dv_crm_c = dv_crm_c + dv_cmt_inc / dt
                atmos.theta_m = atmos.theta_m + dth_m_cmt
                crm.u.add_(du_cmt_inc.unsqueeze(-1).unsqueeze(-1))
                crm.v.add_(dv_cmt_inc.unsqueeze(-1).unsqueeze(-1))

            if atmos_mode == "c":
                du_sp_edge = project_cell_vectors_to_edges(mesh, du_crm_c, dv_crm_c)
                atmos.u_edge = atmos.u_edge + dt * du_sp_edge
            elif _du_crm_is_inc:
                add_atmos_cell_wind_increment(mesh, atmos, du_crm_c, dv_crm_c)
            else:
                add_atmos_cell_wind_increment(mesh, atmos, dt * du_crm_c, dt * dv_crm_c)
    else:
        from aoba.microphysics import step_microphysics, step_microphysics_two_moment

        thm_before_h = atmos.theta_m.clone()
        _, exner_h, _ = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
        q_rad_cell = _sub_to_cell(q_rad_sub, nc, _n_qrad_sub)
        atmos.theta_m = atmos.theta_m + dt * q_rad_cell * (1.0 + C.RV_OVER_RD * atmos.q_v) / exner_h

        shf_c_h = _sub_to_cell(sfc_diag_sub.shf, nc, n_sub)
        evap_c_h = _sub_to_cell(sfc_diag_sub.evap, nc, n_sub)
        tx_c_h = _sub_to_cell(sfc_diag_sub.tau_x, nc, n_sub)
        ty_c_h = _sub_to_cell(sfc_diag_sub.tau_y, nc, n_sub)
        ust_c_h = _sub_to_cell(sfc_diag_sub.u_star, nc, n_sub)
        buoy_c_h = _sub_to_cell(sfc_diag_sub.buoy_flux, nc, n_sub)
        qke_h = crm.qke.mean(dim=(-2, -1))

        u_m_h, v_m_h, thm_m_h, qn_m_h, qke_m_h, _, kh_m_h, qv_m_h, qc_m_h, qi_m_h = step_mynn_level25(
            rho_d=atmos.rho_d, u=u_host_new, v=v_host_new, theta_m_c=atmos.theta_m,
            q_n=atmos.q_n, q_v=atmos.q_v, q_c=atmos.q_c, q_i=atmos.q_i, qke=qke_h,
            z_c=atmos.z_c, z_w=atmos.z_w, dz_c=atmos.dz_c,
            u_star=ust_c_h, sfc_buoy_flux=buoy_c_h, tau_x_sfc=tx_c_h, tau_y_sfc=ty_c_h,
            shf_sfc=shf_c_h, evap_sfc=evap_c_h, dt=dt, return_hydrometeors=True, do_sat_adj=False,
            return_km_kh=bool(cfg.enable_water_isotopes),
        )
        if bool(cfg.enable_water_isotopes) and kh_m_h is not None:
            from aoba.water_isotopes import turbulent_exchange_mass

            mix_iso = turbulent_exchange_mass(kh_m_h, qn_m_h, atmos.rho_d, atmos.z_c, dt)
        crm.qke.copy_(qke_m_h.unsqueeze(-1).unsqueeze(-1).expand_as(crm.qke))

        is_ocn_h = (sfc.surf_type == SURF_OCEAN)
        u_sfc_h = torch.hypot(_sub_to_cell(u_sub_post, nc, n_sub), _sub_to_cell(v_sub_post, nc, n_sub))
        q_dust_h = atmos.q_dust if (cfg.enable_dust and atmos.q_dust is not None) else None
        ccn_aero_h = (
            model.aerosols.ccn_aero_3d_m3
            if (model.aerosols is not None and getattr(model.aerosols, "ccn_aero_3d_m3", None) is not None)
            else (model.aerosols.ccn_aero_m3 if model.aerosols is not None else None)
        )
        inp_bc_h = (
            model.aerosols.inp_bc_3d
            if (model.aerosols is not None and getattr(model.aerosols, "inp_bc_3d", None) is not None)
            else None
        )
        mp_key_h = str(cfg.microphysics_scheme).strip().lower()
        w_center_h = 0.5 * (atmos.w[:-1] + atmos.w[1:])
        w_eff_h = torch.clamp(w_center_h, min=0.0) + 0.7 * torch.sqrt(0.5 * torch.clamp(qke_m_h, min=0.0))

        if mp_key_h == "six_class_2m":
            from aoba.microphysics_6class import init_six_class_hydrometeors, step_microphysics_six_class_2m

            if crm.q_r is None or crm.q_s is None or crm.q_g is None:
                init_six_class_hydrometeors(crm)
            assert crm.q_r is not None and crm.q_s is not None and crm.q_g is not None
            assert crm.n_c is not None and crm.n_i is not None
            assert crm.n_r is not None and crm.n_s is not None and crm.n_g is not None
            (
                thm_4, qv_4, qc_4, qi_4, qr_4, qs_4, qg_4,
                nc_4, ni_4, nr_4, ns_4, ng_4, rain_4, snow_4,
            ) = step_microphysics_six_class_2m(
                rho_d=atmos.rho_d.reshape(nz, nc, 1, 1),
                theta_m=thm_m_h.reshape(nz, nc, 1, 1),
                q_v=qv_m_h.reshape(nz, nc, 1, 1),
                q_c=qc_m_h.reshape(nz, nc, 1, 1),
                q_i=qi_m_h.reshape(nz, nc, 1, 1),
                q_r=mean_2d(crm.q_r).reshape(nz, nc, 1, 1),
                q_s=mean_2d(crm.q_s).reshape(nz, nc, 1, 1),
                q_g=mean_2d(crm.q_g).reshape(nz, nc, 1, 1),
                n_c=mean_2d(crm.n_c).reshape(nz, nc, 1, 1),
                n_i=mean_2d(crm.n_i).reshape(nz, nc, 1, 1),
                n_r=mean_2d(crm.n_r).reshape(nz, nc, 1, 1),
                n_s=mean_2d(crm.n_s).reshape(nz, nc, 1, 1),
                n_g=mean_2d(crm.n_g).reshape(nz, nc, 1, 1),
                dz_c=atmos.dz_c,
                dt=dt,
                is_ocean_sub=is_ocn_h.reshape(nc, 1, 1),
                u_sfc_sub=u_sfc_h.reshape(nc, 1, 1),
                q_dust_sub=q_dust_h.reshape(nz, nc, 1, 1) if q_dust_h is not None else None,
                ccn_aero_sub=(
                    ccn_aero_h.reshape(nz, nc, 1, 1)
                    if (ccn_aero_h is not None and ccn_aero_h.ndim == 2)
                    else (ccn_aero_h.reshape(nc, 1, 1) if ccn_aero_h is not None else None)
                ),
                inp_bc_sub=inp_bc_h.reshape(nz, nc, 1, 1) if inp_bc_h is not None else None,
                w_eff=w_eff_h.reshape(nz, nc, 1, 1),
                dx_m=dx_host_m,
            )
            atmos.theta_m = thm_4.reshape(nz, nc)
            atmos.q_v = qv_4.reshape(nz, nc)
            atmos.q_c = qc_4.reshape(nz, nc)
            atmos.q_i = qi_4.reshape(nz, nc)
            atmos.q_n = atmos.q_v + atmos.q_c + atmos.q_i
            atmos.q_p = (qr_4 + qs_4 + qg_4).reshape(nz, nc)
            crm.q_r.copy_(qr_4.expand_as(crm.q_r))
            crm.q_s.copy_(qs_4.expand_as(crm.q_s))
            crm.q_g.copy_(qg_4.expand_as(crm.q_g))
            crm.n_c.copy_(nc_4.expand_as(crm.n_c))
            crm.n_i.copy_(ni_4.expand_as(crm.n_i))
            crm.n_r.copy_(nr_4.expand_as(crm.n_r))
            crm.n_s.copy_(ns_4.expand_as(crm.n_s))
            crm.n_g.copy_(ng_4.expand_as(crm.n_g))
            rain_h = rain_4.reshape(nc)
            snow_h = snow_4.reshape(nc)
        elif mp_key_h == "two_moment":
            if crm.n_c is None:
                crm.n_c = torch.zeros_like(crm.q_c)
            if crm.n_i is None:
                crm.n_i = torch.zeros_like(crm.q_i)
            w_center_h = 0.5 * (atmos.w[:-1] + atmos.w[1:])
            w_eff_h = torch.clamp(w_center_h, min=0.0) + 0.7 * torch.sqrt(0.5 * torch.clamp(qke_m_h, min=0.0))
            mp_h = step_microphysics_two_moment(
                rho_d=atmos.rho_d, theta_m_c=thm_m_h, q_n=qn_m_h, q_p=atmos.q_p, q_v_prev=qv_m_h,
                n_c_in=mean_2d(crm.n_c), n_i_in=mean_2d(crm.n_i), dz_c=atmos.dz_c, dt=dt, w_eff=w_eff_h,
                is_ocean=is_ocn_h, u_sfc=u_sfc_h, q_dust=q_dust_h, dx_m=dx_host_m, ccn_aero=ccn_aero_h,
                inp_bc=inp_bc_h,
            )
            atmos.theta_m = mp_h.theta_m_c
            atmos.q_n = mp_h.q_n
            atmos.q_p = mp_h.q_p
            atmos.q_v = mp_h.q_v
            atmos.q_c = mp_h.q_c
            atmos.q_i = mp_h.q_i
            if mp_h.n_c is not None:
                crm.n_c.copy_(mp_h.n_c.unsqueeze(-1).unsqueeze(-1).expand_as(crm.n_c))
            if mp_h.n_i is not None:
                crm.n_i.copy_(mp_h.n_i.unsqueeze(-1).unsqueeze(-1).expand_as(crm.n_i))
            rain_h = mp_h.precip_rain
            snow_h = mp_h.precip_snow
        else:
            mp_h = step_microphysics(
                rho_d=atmos.rho_d, theta_m_c=thm_m_h, q_n=qn_m_h, q_p=atmos.q_p, q_v_prev=qv_m_h,
                dz_c=atmos.dz_c, dt=dt,
            )
            atmos.theta_m = mp_h.theta_m_c
            atmos.q_n = mp_h.q_n
            atmos.q_p = mp_h.q_p
            atmos.q_v = mp_h.q_v
            atmos.q_c = mp_h.q_c
            atmos.q_i = mp_h.q_i
            rain_h = mp_h.precip_rain
            snow_h = mp_h.precip_snow

        rain_new_sub = _cell_to_sub(rain_h, nc, n_sub)
        snow_new_sub = _cell_to_sub(snow_h, nc, n_sub)
        _, pi_post_h, _ = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
        model.q_conv_diag = torch.clamp(((atmos.theta_m - thm_before_h) / dt) * pi_post_h - q_rad_cell, min=0.0)
        if bool(getattr(cfg, "enable_conv_cmt", True)) and dx_host_m > 10000.0:
            u_m_h, v_m_h, dth_m_cmt_h, _ = compute_convective_momentum_transport(
                atmos.rho_d,
                u_m_h,
                v_m_h,
                atmos.theta_m,
                atmos.q_v,
                atmos.q_c,
                atmos.q_i,
                model.q_conv_diag,
                rain_h + snow_h,
                atmos.z_c,
                atmos.z_w,
                atmos.dz_c,
                dt,
                c_pg=float(getattr(cfg, "cmt_pg_factor", 0.55)),
                exner=pi_post_h,
                return_km=False,
            )
            atmos.theta_m = atmos.theta_m + dth_m_cmt_h

        if atmos_mode == "c":
            du_h_edge = project_cell_vectors_to_edges(mesh, (u_m_h - u_host_new) / dt, (v_m_h - v_host_new) / dt)
            atmos.u_edge = atmos.u_edge + dt * du_h_edge
        else:
            add_atmos_cell_wind_increment(mesh, atmos, u_m_h - u_host_new, v_m_h - v_host_new)
        crm.rho_d.copy_(atmos.rho_d.unsqueeze(-1).unsqueeze(-1).expand_as(crm.rho_d))
        crm.theta_m.copy_(atmos.theta_m.unsqueeze(-1).unsqueeze(-1).expand_as(crm.theta_m))
        crm.q_n.copy_(atmos.q_n.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_n))
        crm.q_p.copy_(atmos.q_p.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_p))
        crm.q_v.copy_(atmos.q_v.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_v))
        crm.q_c.copy_(atmos.q_c.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_c))
        crm.q_i.copy_(atmos.q_i.unsqueeze(-1).unsqueeze(-1).expand_as(crm.q_i))
        crm.u.copy_(u_m_h.unsqueeze(-1).unsqueeze(-1).expand_as(crm.u))
        crm.v.copy_(v_m_h.unsqueeze(-1).unsqueeze(-1).expand_as(crm.v))
        crm.w.copy_(atmos.w.unsqueeze(-1).unsqueeze(-1).expand_as(crm.w))

    if not _did_cg_ossp_post_tile:
        rain_new = _sub_to_cell(rain_new_sub, nc, n_sub)
        snow_new = _sub_to_cell(snow_new_sub, nc, n_sub)
        if bool(cfg.enable_superparam) and use_distill and model.crm_distill is not None:
            update_convective_memory(
                model.crm_distill,
                (rain_new + snow_new) * C.SECONDS_PER_DAY,
                buoy_cell_pre_sd,
                dt,
                mesh=mesh,
                u_edge=atmos.u_edge,
                z_c=atmos.z_c,
                dz_c=atmos.dz_c,
            )

    # 7b. Map-free CRM Non-Inductive Charging Lightning & Natural LNOx Deposition
    light_diag = None
    if bool(cfg.enable_lightning):
        _lscheme = str(getattr(cfg, "lightning_scheme", "diagnostic")).strip().lower()
        if (
            bool(cfg.enable_superparam)
            and lt_teacher_crm is not None
            and lt_t_idx is not None
            and lt_s_idx is not None
            and int(lt_s_idx.numel()) > 0
        ):
            # OSSP active: execute genuine 2 km CRM lightning (`explicit_bulk` or `diagnostic`)
            # strictly on active teacher cells and self-distill onto student cells via Hurdle MLP.
            from aoba.lightning_explicit import (
                init_lightning_self_distill_state,
                step_ossp_distilled_lightning,
            )

            if model.lightning_distill is None:
                model.lightning_distill = init_lightning_self_distill_state(device=atmos.rho_d.device)
            k_trop_lt = model.rad_cache.get("_k_trop_lt")
            if k_trop_lt is None:
                zc_cpu = vgrid.zeta_c.detach().cpu()
                idx_tr = torch.nonzero(zc_cpu <= 25000.0, as_tuple=False)
                k_trop_lt = min(int(idx_tr[-1].item()) + 2, nz) if int(idx_tr.numel()) > 0 else nz
                model.rad_cache["_k_trop_lt"] = k_trop_lt
            _, _, _ny_out_l, _nx_out_l = crm.rho_d.shape
            _buoy_lt_step = (
                _compute_lagged_cbl_buoyancy(
                    buoy_cell_pre_sd,
                    get_convective_memory_features(model.crm_distill, buoy_cell_pre_sd)[:, 2],
                )
                if model.crm_distill is not None
                else buoy_cell_pre_sd
            )
            _pend_lt_u = model.rad_cache.get("_pending_async_teacher")
            if _pend_lt_u is not None and _pend_lt_u.get("do_lightning") and "rho_h_t" not in _pend_lt_u:
                _pt_i = _pend_lt_u["t_idx"]
                _pend_lt_u["rho_h_t"] = atmos.rho_d.index_select(1, _pt_i).detach().clone()
                _pend_lt_u["thm_h_t"] = atmos.theta_m.index_select(1, _pt_i).detach().clone()
                _pend_lt_u["qv_h_t"] = atmos.q_v.index_select(1, _pt_i).detach().clone()
                _pend_lt_u["qc_h_t"] = atmos.q_c.index_select(1, _pt_i).detach().clone()
                _pend_lt_u["qi_h_t"] = atmos.q_i.index_select(1, _pt_i).detach().clone()
                _pend_lt_u["qp_h_t"] = atmos.q_p.index_select(1, _pt_i).detach().clone()
                _pend_lt_u["zc_h_t"] = atmos.z_c.index_select(1, _pt_i).detach().clone()
                _pend_lt_u["dzc_h_t"] = atmos.dz_c.index_select(1, _pt_i).detach().clone()
                _pend_lt_u["rain_h3d_t"] = rain_new_sub.reshape(nc, ny_t, nx_t).index_select(0, _pt_i).detach().clone()
                _pend_lt_u["snow_h3d_t"] = snow_new_sub.reshape(nc, ny_t, nx_t).index_select(0, _pt_i).detach().clone()
                _pend_lt_u["buoy_h_t"] = _buoy_lt_step.index_select(0, _pt_i).detach().clone()
                _pend_lt_u["ccn_h_t"] = (
                    ccn_aero_cell.index_select(0, _pt_i).detach().clone()
                    if ccn_aero_cell is not None
                    else None
                )
            light_diag, model.explicit_lightning = step_ossp_distilled_lightning(
                lightning_scheme=_lscheme,
                explicit_state=model.explicit_lightning,
                distill_state=model.lightning_distill,
                teacher_crm=lt_teacher_crm,
                t_idx=lt_t_idx,
                s_idx=lt_s_idx,
                rho_host=atmos.rho_d,
                theta_m_host=atmos.theta_m,
                q_v_host=atmos.q_v,
                q_c_host=atmos.q_c,
                q_i_host=atmos.q_i,
                q_p_host=atmos.q_p,
                z_c_host=atmos.z_c,
                dz_c_host=atmos.dz_c,
                area_cell=mesh.area_cell,
                rain_3d=rain_new_sub.reshape(nc, ny_t, nx_t),
                snow_3d=snow_new_sub.reshape(nc, ny_t, nx_t),
                rain_t_3d=lt_rain_t if has_pool else None,
                snow_t_3d=lt_snow_t if has_pool else None,
                buoy_sfc=_buoy_lt_step,
                ny_out=_ny_out_l,
                nx_out=_nx_out_l,
                dx_crm=float(cfg.crm_dx),
                dt=float(dt),
                has_pool=has_pool,
                k_top_trop=k_trop_lt,
                ccn_cell=ccn_aero_cell,
                teacher_post_means=lt_post_means,
                any_slot_rotated=(bool(getattr(pool, "_rotated_last_sync", True)) if has_pool else True),
                student_only=_use_split_lt,
                n_base_cohort=getattr(model.crm_distill, "last_n_base", None),
                strat_mask=_get_pool_strat_mask(
                    pool if has_pool else None, model.crm_distill, int(lt_t_idx.numel()), lt_t_idx.device
                ),
            )
        elif _lscheme == "explicit_bulk":
            from aoba.lightning_explicit import (
                init_explicit_lightning_state,
                step_explicit_bulk_lightning_and_lnox,
            )

            _nz_l, _nc_l, _ny_l, _nx_l = crm.rho_d.shape
            if (
                model.explicit_lightning is None
                or tuple(model.explicit_lightning.q_chg.shape) != (5, _nz_l, _nc_l, _ny_l, _nx_l)
            ):
                model.explicit_lightning = init_explicit_lightning_state(
                    nz=_nz_l,
                    n_cells=_nc_l,
                    ny=_ny_l,
                    nx=_nx_l,
                    device=crm.rho_d.device,
                    dtype=crm.rho_d.dtype,
                )
            dx_lt = float(cfg.crm_dx) if bool(cfg.enable_superparam) else float(dx_host_m)
            _has_crm_stu_lt = bool(cfg.enable_crm_self_distill) and (model.crm_distill is not None)
            light_diag = step_explicit_bulk_lightning_and_lnox(
                state=model.explicit_lightning,
                rho_d=crm.rho_d,
                theta_m=crm.theta_m,
                q_v=crm.q_v,
                q_c=crm.q_c,
                q_i=crm.q_i,
                q_p=crm.q_p,
                w_stag=crm.w,
                z_c=atmos.z_c,
                dz_c=atmos.dz_c,
                area_cell=mesh.area_cell,
                dx=dx_lt,
                dt=float(dt),
                dy=dx_lt,
                u_stag=getattr(crm, "u", None),
                v_stag=getattr(crm, "v", None),
                q_r_prog=None if _has_crm_stu_lt else getattr(crm, "q_r", None),
                q_s_prog=None if _has_crm_stu_lt else getattr(crm, "q_s", None),
                q_g_prog=None if _has_crm_stu_lt else getattr(crm, "q_g", None),
                n_c_prog=getattr(crm, "n_c", None),
                n_i_prog=getattr(crm, "n_i", None),
                n_s_prog=None if _has_crm_stu_lt else getattr(crm, "n_s", None),
                n_g_prog=None if _has_crm_stu_lt else getattr(crm, "n_g", None),
            )
        else:
            from aoba.lightning import LightningDiagnostics, compute_crm_lightning_and_lnox

            _has_crm_stu_lt = bool(cfg.enable_crm_self_distill) and (model.crm_distill is not None)
            if can_use_cuda_graph(crm.rho_d.device):
                _has_qg_l = (not _has_crm_stu_lt) and (getattr(crm, "q_g", None) is not None)
                _has_qs_l = (not _has_crm_stu_lt) and (getattr(crm, "q_s", None) is not None)
                _lt_in: list[torch.Tensor] = [
                    crm.rho_d, crm.theta_m, crm.q_v, crm.q_i, crm.q_p,
                    crm.w, atmos.z_c, atmos.dz_c, mesh.area_cell,
                ]
                if _has_qg_l:
                    assert crm.q_g is not None
                    _lt_in.append(crm.q_g)
                if _has_qs_l:
                    assert crm.q_s is not None
                    _lt_in.append(crm.q_s)

                def _lt_cg_body(ins: list[torch.Tensor]) -> list[torch.Tensor]:
                    li = 9
                    qg_v = ins[li] if _has_qg_l else None
                    if _has_qg_l:
                        li += 1
                    qs_v = ins[li] if _has_qs_l else None
                    ld = compute_crm_lightning_and_lnox(
                        rho_d=ins[0],
                        theta_m=ins[1],
                        q_v=ins[2],
                        q_i=ins[3],
                        q_p=ins[4],
                        w_stag=ins[5],
                        z_c=ins[6],
                        dz_c=ins[7],
                        area_cell=ins[8],
                        q_g_prog=qg_v,
                        q_s_prog=qs_v,
                    )
                    return [
                        ld.flash_tot_sub, ld.flash_cg_sub, ld.f_cg_sub, ld.cold_cloud_km_sub,
                        ld.flash_tot_cell, ld.flash_cg_cell, ld.n_dep_lnox_sub, ld.n_dep_lnox_cell,
                    ]

                _lt_key = (
                    "diag_lightning_crm",
                    nz, nc, ny, nx,
                    int(atmos.z_c.data_ptr()),
                    _has_qg_l, _has_qs_l,
                )
                _lt_out = run_cuda_graph_cached(
                    _lt_key, _lt_in, _lt_cg_body,
                    warmup_calls=0, clone_outputs=True, suppress_inner_graphs=True,
                )
                light_diag = LightningDiagnostics(*_lt_out)
            else:
                light_diag = compute_crm_lightning_and_lnox(
                    rho_d=crm.rho_d,
                    theta_m=crm.theta_m,
                    q_v=crm.q_v,
                    q_i=crm.q_i,
                    q_p=crm.q_p,
                    w_stag=crm.w,
                    z_c=atmos.z_c,
                    dz_c=atmos.dz_c,
                    area_cell=mesh.area_cell,
                    q_g_prog=None if _has_crm_stu_lt else getattr(crm, "q_g", None),
                    q_s_prog=None if _has_crm_stu_lt else getattr(crm, "q_s", None),
                )
        model.last_lightning = light_diag
    if _use_split_lt and atmos.rho_d.device.type != "cuda":
        harvest_pending_async_teacher(model)
    _do_sprites = bool(cfg.enable_lightning) and bool(getattr(cfg, "enable_red_sprites", False)) and (light_diag is not None)
    _do_dust = bool(cfg.enable_dust)
    _do_lc = bool(cfg.enable_land_carbon)
    _do_anthro_cg = bool(cfg.enable_anthro_aerosols)
    _do_aero = bool(cfg.enable_natural_aerosols) or _do_anthro_cg
    _do_snow_bc = bool(cfg.enable_snow_bc_darkening)
    _r_st_ch4 = max(int(cfg.rad_stride), 1)
    qn_pre_chem: torch.Tensor | None = None
    dq_chem_iso: torch.Tensor | None = None  # Change of q_n by chemistry after the water fluxes, for water isotopes
    if bool(cfg.enable_strat_ch4_h2o) and (model.step_count % _r_st_ch4 == 0):
        from aoba.ozone_chemistry import step_stratospheric_ch4_oxidation

        qn_pre_chem = atmos.q_n.clone() if bool(cfg.enable_water_isotopes) else None
        step_stratospheric_ch4_oxidation(
            atmos=atmos,
            crm=model.crm if bool(cfg.enable_superparam) else None,
            ch4_ppmv=model.current_ch4_ppmv(),
            dt=dt * float(_r_st_ch4),
            sparse_crm_pool=(
                None
                if model.rad_cache.get("_pending_async_teacher") is not None
                else (model.sparse_crm_pool if bool(cfg.enable_superparam) else None)
            ),
            mu0=mu0,
            k_top_pool=k_top_crm_sp,
        )
        if qn_pre_chem is not None:
            dq_chem_iso = atmos.q_n - qn_pre_chem
    # Lazily cached end-of-step host (P, T, RH) shared across volcanics, aerosols, ozone & water isotopes
    pres_host_end: torch.Tensor | None = None
    temp_host_end: torch.Tensor | None = None
    rh_host_end: torch.Tensor | None = None

    def _get_host_pt_end() -> tuple[torch.Tensor, torch.Tensor]:
        nonlocal pres_host_end, temp_host_end
        if pres_host_end is None or temp_host_end is None:
            pres_host_end, _, temp_host_end = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
        return pres_host_end, temp_host_end

    # 8b-6. Stratospheric Volcanic / SAI Aerosols (SO2 -> H2SO4) — must run on EVERY step (including Super-Graph 4)
    volc_sad_3d = None
    if bool(cfg.enable_volcanic_aerosols) and model.volcanic_solar is not None:
        from aoba.volcanic_solar import (
            compute_volcanic_rad_optics_and_sad,
            resolve_volcanic_catalog,
            step_volcanic_aerosols,
        )

        _vmode = str(cfg.volcanic_mode or "pulse").strip().lower()
        if model.volcanic_catalog is None and _vmode in ("cmip7_historical", "cmip7", "historical", "csv"):
            model.volcanic_catalog = resolve_volcanic_catalog(_vmode, cfg.volcanic_csv_path)
        _prev_dec_yr = model.calendar.decimal_year_at(model.sim_time_sec)
        _curr_dec_yr = model.calendar.decimal_year_at(model.sim_time_sec + dt)
        _eff_sai_tgyr = (
            float(model.socioecon.sai_so2_glob_tgyr)
            if (bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None)
            else float(cfg.sai_so2_tg_yr)
        )
        step_volcanic_aerosols(
            vs=model.volcanic_solar,
            mesh=mesh,
            sim_time_days=model.sim_time_sec / C.SECONDS_PER_DAY,
            dt=dt,
            eruption_year=cfg.volcanic_eruption_year,
            eruption_so2_tg=cfg.volcanic_so2_tg,
            eruption_lat_deg=cfg.volcanic_eruption_lat_deg,
            eruption_width_deg=cfg.volcanic_eruption_width_deg,
            sai_so2_tg_yr=_eff_sai_tgyr,
            sai_lat_band_deg=cfg.sai_lat_band_deg,
            volcanic_mode=_vmode,
            volcanic_catalog=model.volcanic_catalog,
            prev_decimal_year=_prev_dec_yr,
            curr_decimal_year=_curr_dec_yr,
        )
        if str(cfg.o3_mode).strip().lower() == "prognostic" and model.ozone is not None:
            pres_host_vs, _ = _get_host_pt_end()
            _, volc_sad_3d = compute_volcanic_rad_optics_and_sad(
                model.volcanic_solar, pres_host_vs, atmos.dz_c, only_sad=True,
            )
            model.rad_cache["_volc_sad_3d_prev"] = volc_sad_3d

    if pending_2gpu_ocn is not None:
        _atm_cur_stream = torch.cuda.current_stream(atmos.rho_d.device)
        _atm_cur_stream.wait_event(pending_2gpu_ocn["ev_out"])
        _out_atm = pending_2gpu_ocn["out_ocn"].to(device=atmos.rho_d.device, non_blocking=True)
        pending_2gpu_ocn["ev_read"].record(_atm_cur_stream)
        _p_ocn_dev = pending_2gpu_ocn["ocn_dev"]
        with _device_ctx(_p_ocn_dev):
            torch.cuda.current_stream(_p_ocn_dev).wait_event(pending_2gpu_ocn["ev_read"])
        _ocn_mask_atm = mesh.surf_type == SURF_OCEAN
        sfc.t_ocean_ml = torch.where(_ocn_mask_atm, _out_atm[0], sfc.t_ocean_ml)
        sfc.m_seaice = torch.where(_ocn_mask_atm, _out_atm[1], sfc.m_seaice)
        sfc.swe_seaice = torch.where(_ocn_mask_atm, _out_atm[2], sfc.swe_seaice)
        sfc.h_ocean_ml = torch.where(_ocn_mask_atm, _out_atm[3], sfc.h_ocean_ml)
        _p_idx = 4
        if pending_2gpu_ocn["sync_sal"]:
            assert sfc.s_ocean_ml is not None
            sfc.s_ocean_ml = torch.where(_ocn_mask_atm, _out_atm[_p_idx], sfc.s_ocean_ml)
            _p_idx += 1
        if pending_2gpu_ocn["sync_pond"]:
            assert sfc.f_pond is not None
            sfc.f_pond = torch.where(_ocn_mask_atm, _out_atm[_p_idx], sfc.f_pond)
            _p_idx += 1
        if pending_2gpu_ocn.get("sync_fice", False):
            sfc.f_ice_prog = torch.where(_ocn_mask_atm, _out_atm[_p_idx], torch.zeros_like(sfc.m_seaice))
        _sync_sfc_sub_from_ocean()
        did_sync_sfc_sub = True
        model.rad_cache["_ogcm_step_gen"] = int(model.rad_cache.get("_ogcm_step_gen", 0)) + 1
        pending_2gpu_ocn = None
        if _defer_ocn_reclaim:
            _defer_ocn_reclaim = False
            maybe_reclaim_device_cache(
                atmos.rho_d.device,
                threshold_frac=0.68,
                release_transient_ws=(model.rad_cache.get("_pending_async_teacher") is None),
                ws_scope="all",
            )
            maybe_reclaim_device_cache(_p_ocn_dev, threshold_frac=0.68, release_transient_ws=True, ws_scope="ocean")
    if pending_ocean_stream is not None:
        torch.cuda.current_stream(atmos.rho_d.device).wait_stream(pending_ocean_stream)
        pending_ocean_stream = None
    if _defer_ocn_reclaim:
        _defer_ocn_reclaim = False
        maybe_reclaim_device_cache(
            atmos.rho_d.device,
            threshold_frac=0.68,
            release_transient_ws=(model.rad_cache.get("_pending_async_teacher") is None),
            ws_scope="all",
        )

    _do_nox = bool(cfg.enable_red_sprites) or float(cfg.z_top) >= 68000.0
    _do_o3 = str(cfg.o3_mode).strip().lower() == "prognostic"
    _do_iso = bool(cfg.enable_water_isotopes)
    inland_iso: torch.Tensor | None = None
    downstream_iso: torch.Tensor | None = None
    if inland_rec is not None:
        from aoba.water_isotopes import pack_inland_water

        inland_iso = pack_inland_water(inland_rec, mesh.area_cell)
        downstream_iso = (
            model.river.downstream_idx if model.river is not None else torch.arange(nc, device=mesh.area_cell.device)
        )
    if _do_iso and (
        model.water_isotopes is None or model.water_isotopes.x_land_18o is None or model.water_isotopes.x_river_18o is None
    ):
        from aoba.water_isotopes import init_land_isotopes, init_water_isotope_state

        if model.water_isotopes is None:
            model.water_isotopes = init_water_isotope_state(qn_pre_iso if qn_pre_iso is not None else atmos.q_n)
        init_land_isotopes(
            model.water_isotopes,
            _sub_to_cell(sfc_sub.t_soil_deep if sfc_sub.t_soil_deep is not None else sfc_sub.t_soil[-1], nc, n_sub),
        )
    if _do_iso and flux_iso is not None and (model.water_isotopes.q_p_18o is None or model.water_isotopes.q_p_hdo is None):
        from aoba.water_isotopes import init_suspended_precip_isotopes

        assert qp_pre_iso is not None and qn_pre_iso is not None
        init_suspended_precip_isotopes(model.water_isotopes, qp_pre_iso, qn_pre_iso, flux_iso[10])
    _noon_buf_pre = getattr(clim_sub, "_noon_buf", None)
    _noon_seen_pre = getattr(clim_sub, "_noon_seen", None)
    _has_lulcc_cg = (bool(cfg.enable_lulcc) or _se_lulcc) and (model.maml_land is not None) and (getattr(model.maml_land, "f_crop", None) is not None)
    _has_ant_ndep_cg = bool(getattr(cfg, "enable_anthro_ndep", False))
    _ndep_ant_c_cg: torch.Tensor | None = None
    _can_super_post_esm = (
        can_use_cuda_graph(atmos.rho_d.device)
        and model.step_count >= 1
        and ((not (bool(cfg.enable_lulcc) or _se_lulcc)) or _has_lulcc_cg)
        and (_noon_buf_pre is not None and _noon_seen_pre is not None)
        and ((not _do_dust) or (atmos.q_dust_fine is not None and atmos.q_dust_coarse is not None))
        and ((not _do_lc) or (model.land_carbon is not None and int(model.land_carbon.c_leaf.shape[0]) == m_sub))
        and ((not _do_aero) or (model.aerosols is not None and ((not _do_anthro_cg) or model.anthro_aerosols is not None)))
        and ((not _do_snow_bc) or (sfc_sub.bc_snow is not None and sfc_sub.dust_snow is not None))
        and ((not _do_nox) or (model.meso_nox is not None and "_k_meso_nlc" in model.rad_cache))
        and ((not _do_o3) or (model.ozone is not None))
        and ((not _do_iso) or (model.water_isotopes is not None))
        and (not bool(getattr(cfg, "enable_explicit_soil_microbes", False)))
        and (not bool(getattr(cfg, "enable_land_phosphorus", False)))
        and (not bool(getattr(cfg, "enable_terrestrial_fauna", False)))
        and (not bool(getattr(cfg, "enable_mam4_aerosols", False)))
        and not (
            nc >= 4096
            and bool(cfg.enable_crm_self_distill)
            and model.crm_distill is not None
            and model.crm_distill.steps_seen <= model.crm_distill.warmup_steps
        )
    )
    if _can_super_post_esm:
        from aoba.aerosols import compute_bvoc_soa_emission, step_natural_aerosols_column
        from aoba.land_carbon import apply_lulcc_carbon_fluxes, step_land_carbon_and_fire
        from aoba.lightning import LNOX_KG_N_PER_FLASH
        from aoba.mesosphere import step_prognostic_nox
        from aoba.ozone_chemistry import step_prognostic_ozone
        from aoba.red_sprites import RedSpriteDiagnostics, compute_red_sprites
        from aoba.surface import step_snow_impurity_darkening
        from aoba.water_isotopes import ocean_surface_humidity, step_water_isotopes

        _chl_sfc_in: torch.Tensor | None = None
        if _do_aero and model.ogcm is not None and model.ogcm.bgc is not None:
            _chl_sfc_in = model.ogcm.bgc.chl[0]
            if has_indep_ocn:
                ogcm_gen_c = int(model.rad_cache.get("_ogcm_step_gen", 0))
                chl_cached = model.rad_cache.get("_ocn_chl_sfc_c")
                if chl_cached is not None and chl_cached[0] == ogcm_gen_c:
                    _chl_sfc_in = chl_cached[1]
                else:
                    from aoba.ocean_coupler import ocn_to_atm_mean

                    _chl_sfc_in = ocn_to_atm_mean(model.ocn_coupler, _chl_sfc_in)
                    model.rad_cache["_ocn_chl_sfc_c"] = (ogcm_gen_c, _chl_sfc_in)
        _has_chl = _chl_sfc_in is not None
        _has_lakes = bool(cfg.enable_dynamic_lakes) and (model.lakes is not None)
        _has_fwet = (
            bool(cfg.enable_maml_wetlands_lakes)
            and (model.maml_land is not None)
            and (getattr(model.maml_land, "f_wetland", None) is not None)
        )
        _has_lgt = light_diag is not None
        _exp_lgt_q_chg_cg: torch.Tensor | None = None
        if _do_sprites and model.explicit_lightning is not None and hasattr(model.explicit_lightning, "q_chg") and int(model.explicit_lightning.q_chg.shape[1]) == nz:
            if model.rad_cache.get("_pending_async_teacher") is None:
                _exp_lgt_q_chg_cg = model.explicit_lightning.q_chg.detach().clone()
                model.rad_cache["_exp_lgt_q_chg_snap"] = _exp_lgt_q_chg_cg
            else:
                _snap = model.rad_cache.get("_exp_lgt_q_chg_snap")
                if isinstance(_snap, torch.Tensor) and _snap.shape == model.explicit_lightning.q_chg.shape:
                    _exp_lgt_q_chg_cg = _snap
                else:
                    _exp_lgt_q_chg_cg = torch.zeros_like(model.explicit_lightning.q_chg)
                    model.rad_cache["_exp_lgt_q_chg_snap"] = _exp_lgt_q_chg_cg
        _has_exp_lgt = _exp_lgt_q_chg_cg is not None
        _has_exp_lgt_tidx = bool(
            _has_exp_lgt
            and model.lightning_distill is not None
            and getattr(model.lightning_distill, "slot_cell_ids", None) is not None
        )
        _has_resp_leaf = sfc_diag_sub.resp_leaf is not None
        _has_transp_cg = sfc_diag_sub.transp is not None
        _has_iso_qn_pre_cg = _do_iso and (qn_pre_iso is not None)
        _has_iso_qp_cg = _do_iso and (qp_pre_iso is not None) and (model.water_isotopes.q_p_18o is not None)
        _has_iso_mix_cg = _do_iso and (mix_iso is not None)
        _has_iso_flux_cg = flux_iso is not None  # also used by the aerosols
        _has_iso_land_cg = _do_iso and (land_iso is not None)
        _has_iso_inland_cg = _has_iso_land_cg and (inland_iso is not None)
        _has_anthro_cg = _do_aero and _do_anthro_cg
        _has_lulcc_nf_cg = _has_lulcc_cg and (getattr(model.maml_land, "n_fert_kgn_m2s", None) is not None)
        _ndep_ant_s_cg: torch.Tensor | None = None
        if _has_ant_ndep_cg:
            from aoba.anthro_aerosols import eval_anthro_ndep_flux, init_anthro_aerosol_inventory

            if model.anthro_aerosols is None:
                model.anthro_aerosols = init_anthro_aerosol_inventory(
                    mesh=mesh,
                    scenario=str(cfg.anthro_aerosol_scenario),
                    custom_path=str(cfg.anthro_aerosol_path),
                    device=atmos.q_n.device,
                    dtype=atmos.q_n.dtype,
                )
            if bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None:
                _ndep_ant_c_cg = model.socioecon.emis_ndep_cell_kgn_m2s.to(
                    device=atmos.q_n.device, dtype=atmos.q_n.dtype
                )
            else:
                _ndep_ant_c_cg = eval_anthro_ndep_flux(
                    model.anthro_aerosols,
                    decimal_year=model.calendar.decimal_year_at(model.sim_time_sec),
                    device=atmos.q_n.device,
                    dtype=atmos.q_n.dtype,
                )
            if _do_lc:
                _ndep_ant_s_cg = _cell_to_sub(_ndep_ant_c_cg, nc, n_sub)
        _anthro_cg_vals: list[torch.Tensor] = []
        if _has_anthro_cg:
            from aoba.anthro_aerosols import eval_anthro_aerosol_fluxes

            if bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None:
                _a_s4 = model.socioecon.emis_so4_cell_kgm2s.to(device=atmos.q_n.device, dtype=atmos.q_n.dtype)
                _a_bc = model.socioecon.emis_bc_cell_kgm2s.to(device=atmos.q_n.device, dtype=atmos.q_n.dtype)
                _a_oc = model.socioecon.emis_oc_cell_kgm2s.to(device=atmos.q_n.device, dtype=atmos.q_n.dtype)
            else:
                _cal_cg = model.calendar.date_at(model.sim_time_sec)
                _dec_yr_cg = float(_cal_cg.year) + (float(_cal_cg.doy) - 0.5) / max(float(_cal_cg.days_in_year), 1.0)
                if model.co2_emissions_series is not None:
                    _co2_e_cg = float(model.co2_emissions_series.evaluate(_dec_yr_cg))
                elif str(cfg.co2_emissions_csv_path or "").strip():
                    from aoba.prognostic_co2 import load_co2_emissions_csv

                    model.co2_emissions_series = load_co2_emissions_csv(cfg.co2_emissions_csv_path)
                    _co2_e_cg = float(model.co2_emissions_series.evaluate(_dec_yr_cg))
                else:
                    _co2_e_cg = float(cfg.co2_anthro_pgc_yr)
                _a_s4, _a_bc, _a_oc = eval_anthro_aerosol_fluxes(
                    model.anthro_aerosols,
                    decimal_year=_dec_yr_cg,
                    device=atmos.q_n.device,
                    dtype=atmos.q_n.dtype,
                    co2_anthro_pgc_yr=_co2_e_cg,
                )
            _anthro_cg_vals = [_a_s4, _a_bc, _a_oc]
        _k_meso_nlc_cg = int(model.rad_cache.get("_k_meso_nlc", 0))
        _forcing_4_cg = model.rad_cache.get("_forcing_4_cg_buf")
        if (
            not isinstance(_forcing_4_cg, torch.Tensor)
            or _forcing_4_cg.device != atmos.rho_d.device
            or _forcing_4_cg.shape != (4,)
        ):
            _forcing_4_cg = torch.empty((4,), device=atmos.rho_d.device, dtype=torch.float32)
            model.rad_cache["_forcing_4_cg_buf"] = _forcing_4_cg
        _forcing_4_cg[0] = float(model.current_n2o_ppmv())
        _forcing_4_cg[1] = float(model.current_ch4_ppmv())
        _forcing_4_cg[2] = float(model.current_o3_ecl_ppbv())
        _forcing_4_cg[3] = float(uv_j_o2_scale)
        _co2_ppmv_cg_buf = model.rad_cache.get("_co2_ppmv_cg_buf")
        if (
            not isinstance(_co2_ppmv_cg_buf, torch.Tensor)
            or _co2_ppmv_cg_buf.device != atmos.rho_d.device
            or _co2_ppmv_cg_buf.dtype != atmos.rho_d.dtype
            or _co2_ppmv_cg_buf.shape != (1,)
        ):
            _co2_ppmv_cg_buf = torch.empty((1,), device=atmos.rho_d.device, dtype=atmos.rho_d.dtype)
            model.rad_cache["_co2_ppmv_cg_buf"] = _co2_ppmv_cg_buf
        _co2_ppmv_cg_buf.fill_(float(model.current_co2_ppmv()))
        _has_volc_sad_cg = bool(cfg.enable_volcanic_aerosols) and (model.volcanic_solar is not None)
        _volc_sad_cg = (
            model.rad_cache.get("_volc_sad_3d_prev", torch.zeros_like(atmos.rho_d))
            if (_do_o3 and _has_volc_sad_cg)
            else None
        )
        _o3_lat_rad_cg = mesh.lat_cell if _do_o3 else None

        _lc_keys, _lc_vals = _pack_all_obj_tensors(model.land_carbon) if _do_lc else ((), [])
        _bio_attrs = ("lai", "h_canopy", "lai_evg", "lai_dec", "n_avail_fac", "f_c4", "f_evg", "vcmax25_c3", "vcmax25_c4")
        _bio_keys, _bio_vals = _pack_obj_tensors(sfc_sub.bio, _bio_attrs)
        _aero_keys, _aero_vals = _pack_all_obj_tensors(model.aerosols) if _do_aero else ((), [])
        _nox_keys, _nox_vals = _pack_all_obj_tensors(model.meso_nox) if _do_nox else ((), [])
        _oz_keys, _oz_vals = _pack_all_obj_tensors(model.ozone) if _do_o3 else ((), [])
        _iso_keys, _iso_vals = _pack_all_obj_tensors(model.water_isotopes) if _do_iso else ((), [])
        _sw1_d_c = model.rad_cache.get("sw1_dir", torch.zeros(nc, device=atmos.rho_d.device, dtype=atmos.rho_d.dtype))
        _sw1_f_c = model.rad_cache.get("sw1_dif", torch.zeros(nc, device=atmos.rho_d.device, dtype=atmos.rho_d.dtype))

        def _super_post_esm_body(inp: list[torch.Tensor]) -> list[torch.Tensor]:
            p = 0
            arho_i, athm_i, aqv_i, aqi_i, aqp_i = inp[p : p + 5]; p += 5
            mu0_i, mu0s_i, cn_gpu_i = inp[p : p + 3]; p += 3
            rn_s_i, sn_s_i, rn_c_i, sn_c_i = inp[p : p + 4]; p += 4
            u0_s_i, v0_s_i, r0_s_i, qv0_s_i, lai_e_i = inp[p : p + 5]; p += 5
            ust_s_i, fsnow_s_i, z0m_s_i, ddisp_s_i, buoy_s_i = inp[p : p + 5]; p += 5
            evap_s_i, shf_s_i, gpp_s_i, trad_s_i, fice_s_i = inp[p : p + 5]; p += 5
            albvd_i, albvf_i, albnd_i, albnf_i, emiss_i = inp[p : p + 5]; p += 5
            sw1d_s_i, sw1f_s_i, sw2d_s_i, sw2f_s_i, lwd_s_i = inp[p : p + 5]; p += 5
            sw1d_c_i, sw1f_c_i = inp[p : p + 2]; p += 2
            crho0_i, cthm0_i, cqv0_i = inp[p : p + 3]; p += 3
            tsoil_s_i, wliq_s_i, wice_s_i, swel_s_i, swei_s_i, mice_s_i = inp[p : p + 6]; p += 6
            tcan_c_i, toc_c_i = inp[p : p + 2]; p += 2
            d_pr_i, d_pet_i, d_ppfd_i, d_t_i, d_vpd_i, d_tmin_i = inp[p : p + 6]; p += 6
            nb_i = inp[p].clone(); ns_i = inp[p + 1].clone(); p += 2
            f4_i = inp[p]; co2_cg_i = inp[p + 1]; p += 2
            if _do_dust:
                qdf_i, qdc_i = inp[p], inp[p + 1]; p += 2
            else:
                qdf_i = qdc_i = arho_i
            if _do_snow_bc:
                bc_sn_i, du_sn_i = inp[p], inp[p + 1]; p += 2
            else:
                bc_sn_i = du_sn_i = swel_s_i
            flake_i = inp[p] if _has_lakes else None
            if _has_lakes: p += 1
            fwet_i = inp[p] if _has_fwet else None
            if _has_fwet: p += 1
            chl_i = inp[p] if _has_chl else None
            if _has_chl: p += 1
            resp_s_i = inp[p] if _has_resp_leaf else None
            if _has_resp_leaf: p += 1
            transp_s_i = inp[p] if _has_transp_cg else None
            if _has_transp_cg: p += 1
            if _has_anthro_cg:
                anthro_s4_i, anthro_bc_i, anthro_oc_i = inp[p], inp[p + 1], inp[p + 2]; p += 3
            else:
                anthro_s4_i = anthro_bc_i = anthro_oc_i = None
            ndep_ant_s_i = inp[p] if (_has_ant_ndep_cg and _do_lc) else None
            if _has_ant_ndep_cg and _do_lc: p += 1
            if _has_lulcc_cg:
                fc_cg_i, fp_cg_i, fcp_cg_i, fpp_cg_i = inp[p : p + 4]; p += 4
                nf_cg_i = inp[p] if _has_lulcc_nf_cg else None
                if _has_lulcc_nf_cg: p += 1
            else:
                fc_cg_i = fp_cg_i = fcp_cg_i = fpp_cg_i = nf_cg_i = None
            qn_pre_iso_i = inp[p] if _has_iso_qn_pre_cg else None
            if _has_iso_qn_pre_cg: p += 1
            qp_pre_iso_i = inp[p] if _has_iso_qp_cg else None
            if _has_iso_qp_cg: p += 1
            mix_iso_i = inp[p] if _has_iso_mix_cg else None
            if _has_iso_mix_cg: p += 1
            flux_iso_i = inp[p] if _has_iso_flux_cg else None
            if _has_iso_flux_cg: p += 1
            land_iso_i = inp[p] if _has_iso_land_cg else None
            if _has_iso_land_cg: p += 1
            inland_iso_i = downstream_iso_i = None
            if _has_iso_inland_cg:
                inland_iso_i, downstream_iso_i = inp[p : p + 2]; p += 2
            aqn_iso_i = inp[p] if _do_iso else None
            if _do_iso: p += 1
            o3_lat_rad_i = inp[p] if _do_o3 else None
            if _do_o3: p += 1
            volc_sad_i = inp[p] if (_do_o3 and _has_volc_sad_cg) else None
            if _do_o3 and _has_volc_sad_cg: p += 1
            if _has_lgt:
                lgt_ft_c, lgt_fcg_c, lgt_ccd_s, lgt_ndep_s, lgt_fcg_s = inp[p : p + 5]; p += 5
            else:
                lgt_ft_c = lgt_fcg_c = lgt_ccd_s = lgt_ndep_s = lgt_fcg_s = None
            exp_lgt_i = type("_ExpLgt", (), {"q_chg": inp[p]})() if _has_exp_lgt else None
            if _has_exp_lgt: p += 1
            exp_lgt_tidx_i = inp[p] if _has_exp_lgt_tidx else None
            if _has_exp_lgt_tidx: p += 1
            lc_in = inp[p : p + len(_lc_keys)]; p += len(_lc_keys)
            bio_in = inp[p : p + len(_bio_keys)]; p += len(_bio_keys)
            aero_in = inp[p : p + len(_aero_keys)]; p += len(_aero_keys)
            nox_in = inp[p : p + len(_nox_keys)]; p += len(_nox_keys)
            oz_in = inp[p : p + len(_oz_keys)]; p += len(_oz_keys)
            iso_in = inp[p : p + len(_iso_keys)]; p += len(_iso_keys)

            # 1) Red Sprites / TLE
            sp_out: list[torch.Tensor] = []
            sp_diag_cg = None
            if _do_sprites and lgt_fcg_c is not None and lgt_ccd_s is not None:
                ccd_c = lgt_ccd_s.reshape(nc, -1).amax(dim=-1)
                sp_diag_cg = compute_red_sprites(
                    flash_cg_cell=lgt_fcg_c, cold_cloud_km_cell=ccd_c, mu0_cell=mu0_i,
                    rho_host=arho_i, theta_m_host=athm_i, q_v_host=aqv_i,
                    q_i_host=aqi_i, q_p_host=aqp_i, z_c_host=atmos.z_c, dz_c_host=atmos.dz_c,
                    area_cell=mesh.area_cell, explicit_state=exp_lgt_i, explicit_t_idx=exp_lgt_tidx_i,
                )
                sp_out = [
                    sp_diag_cg.sprite_rate_cell, sp_diag_cg.sprite_prompt_rate_cell, sp_diag_cg.sprite_delayed_rate_cell,
                    sp_diag_cg.halo_rate_cell, sp_diag_cg.cmc_median_ckm_cell, sp_diag_cg.e_over_ek_max_cell,
                    sp_diag_cg.red_1pn2_kr_cell, sp_diag_cg.blue_2pn2_kr_cell, sp_diag_cg.z_init_km_cell,
                    sp_diag_cg.z_stop_km_cell, sp_diag_cg.sprite_nox_mol_m2s,
                    sp_diag_cg.elves_rate_cell, sp_diag_cg.blue_jet_rate_cell, sp_diag_cg.gigantic_jet_rate_cell,
                    sp_diag_cg.blue_jet_top_km_cell,
                ]

            # 2) Dust 2-mode emission & column transport
            ust_c = _sub_to_cell(ust_s_i, nc, n_sub)
            fsnow_c = _sub_to_cell(fsnow_s_i, nc, n_sub)
            u10_sm = torch.hypot(u0_s_i, v0_s_i)
            u10_c = _sub_to_cell(u10_sm, nc, n_sub)
            f_dust_dep_o = torch.zeros(nc, device=arho_i.device, dtype=arho_i.dtype)
            qdf_o, qdc_o, qdt_o = qdf_i, qdc_i, qdf_i
            du_budget_o = None
            if _do_dust:
                _f_water_du = _cell_to_sub(flake_i, nc, n_sub) if flake_i is not None else None
                if fwet_i is not None:
                    _f_water_du = fwet_i if _f_water_du is None else torch.clamp(_f_water_du + fwet_i, 0.0, 1.0)
                f_du_s = compute_dust_emission_sub(
                    surf_type=sfc_sub.surf_type, lai=lai_e_i, f_snow=fsnow_s_i,
                    w_liq_soil_top=wliq_s_i[0], w_ice_soil_top=wice_s_i[0],
                    u_star=ust_s_i, rho_atm=r0_s_i * (1.0 + qv0_s_i),
                    z0m=z0m_s_i, d_disp=ddisp_s_i, dust_emis_factor=cfg.dust_emis_factor,
                    f_water_sub=_f_water_du,
                    soil_sand_top=sfc_sub.soil_sand[0] if sfc_sub.soil_sand is not None else None,
                    soil_clay_top=sfc_sub.soil_clay[0] if sfc_sub.soil_clay is not None else None,
                    buoy_flux_sub=buoy_s_i,
                )
                f_du_ec = _sub_to_cell(f_du_s, nc, n_sub)
                dm_du = torch.clamp(arho_i * atmos.dz_c, min=0.0)
                du_pre = (dm_du * torch.clamp(qdf_i + qdc_i, min=0.0)).sum(dim=0)
                qdf_o, qdc_o, qdt_o = step_dust_two_mode_column(
                    q_dust_fine=qdf_i, q_dust_coarse=qdc_i, rho_d=arho_i, dz_c=atmos.dz_c, z_c=atmos.z_c,
                    f_dust_emit=f_du_ec, precip_rate=rn_c_i + sn_c_i, u_star_cell=ust_c, dt=dt,
                )
                du_post = (dm_du * torch.clamp(qdt_o, min=0.0)).sum(dim=0)
                f_dust_dep_o = torch.clamp((du_pre + dt * f_du_ec - du_post) / max(dt, 1.0), min=0.0)
                du_budget_o = None if model.aerosols is None or model.aerosols.budget_acc is None else dust_two_mode_budget(
                    qdf_i, qdc_i, qdf_o, qdc_o, arho_i, atmos.dz_c, f_du_ec, rn_c_i + sn_c_i, dt
                )

            _sc5 = torch.stack([evap_s_i, shf_s_i, gpp_s_i, trad_s_i, fice_s_i], dim=0).reshape(5, nc, n_sub).mean(dim=-1)
            evap_c, shf_c, gpp_c, trad_c, fice_c = _sc5.unbind(dim=0)

            # 3) Post-CRM meteorology & daily accumulators + branchless solar noon
            rp0 = _c2s(crho0_i.reshape(m_crm))
            tp0 = _c2s(cthm0_i.reshape(m_crm))
            qp0 = _c2s(cqv0_i.reshape(m_crm))
            dz0_sub_cg = _cell_to_sub(atmos.z_c[0] - atmos.z_w[0], nc, n_sub)
            t_air_s, pres_ps, vpd_s, dp_n, dpet_n, dppfd_n, dt_n, dvpd_n, dtmin_n = _coupled_post_crm_accum_core(
                rp0, tp0, qp0, dz0_sub_cg, rn_s_i, sn_s_i,
                sw1d_s_i, sw1f_s_i, sw2d_s_i, sw2f_s_i, lwd_s_i,
                albvd_i, albvf_i, albnd_i, albnf_i, emiss_i, trad_s_i,
                d_pr_i, d_pet_i, d_ppfd_i, d_t_i, d_vpd_i, d_tmin_i, dt,
            )
            noon_l = _cell_to_sub(cn_gpu_i, nc, n_sub) & (sfc_sub.surf_type == SURF_LAND)
            snap8 = torch.stack([
                sw1d_s_i, sw1f_s_i, torch.clamp(mu0s_i, min=0.05), t_air_s, vpd_s,
                torch.minimum(d_tmin_i, t_air_s - 2.0), pres_ps, lai_e_i,
            ], dim=0)
            nb_i.copy_(torch.where(noon_l.unsqueeze(0), snap8, nb_i))
            ns_i.logical_or_(noon_l)

            ptot_c = rn_c_i + sn_c_i
            t_air_c = _sub_to_cell(t_air_s, nc, n_sub)

            # 4) Land carbon & MAML fire-veg feedback
            bio_cp = _clone_obj_with_tensors(sfc_sub.bio, _bio_keys, bio_in)
            lc_cp = _clone_obj_with_tensors(model.land_carbon, _lc_keys, lc_in) if _do_lc else None
            if _do_lc and lc_cp is not None:
                rl_s = resp_s_i if resp_s_i is not None else torch.zeros_like(gpp_s_i)
                f4_s = torch.clamp(bio_cp.f_c4, 0.0, 1.0)
                vc25_s = (1.0 - f4_s) * bio_cp.vcmax25_c3 + f4_s * bio_cp.vcmax25_c4
                _ndep_lc_s = _c2s(lgt_ndep_s.reshape(m_crm)) if lgt_ndep_s is not None else None
                if _has_ant_ndep_cg and ndep_ant_s_i is not None:
                    _ndep_lc_s = (_ndep_lc_s + ndep_ant_s_i) if _ndep_lc_s is not None else ndep_ant_s_i
                _fcg_lc_s = _c2s(lgt_fcg_s.reshape(m_crm)) if lgt_fcg_s is not None else None
                if _has_lulcc_cg and fc_cg_i is not None:
                    if nf_cg_i is not None:
                        _ndep_lc_s = (_ndep_lc_s + nf_cg_i) if _ndep_lc_s is not None else nf_cg_i
                    if _fcg_lc_s is not None:
                        _fcg_lc_s = _fcg_lc_s * (1.0 - 0.85 * fc_cg_i)
                _wl_lc_s, _wi_lc_s = wliq_s_i, wice_s_i
                if sfc_sub.soil_sand is not None and sfc_sub.soil_clay is not None:
                    from aoba.soil_texture import pedotransfer_mineral_properties
                    from aoba.surface import SOIL_POROSITY

                    _por_lc_s, _, _, _, _, _ = pedotransfer_mineral_properties(sfc_sub.soil_sand, sfc_sub.soil_clay)
                    _sc_lc_s = float(SOIL_POROSITY) / _por_lc_s
                    _wl_lc_s = wliq_s_i * _sc_lc_s
                    _wi_lc_s = wice_s_i * _sc_lc_s
                _slow_acc_cg = float(getattr(model, "slow_carbon_accel", 1.0)) if str(getattr(cfg, "co2_mode", "constant")).strip().lower() != "prognostic" else 1.0
                step_land_carbon_and_fire(
                    lc=lc_cp, surf_type=sfc_sub.surf_type, gpp_umol=gpp_s_i, resp_leaf_umol=rl_s,
                    lai=bio_cp.lai, h_canopy=bio_cp.h_canopy, t_soil=tsoil_s_i,
                    w_liq_soil=_wl_lc_s, w_ice_soil=_wi_lc_s, f_snow=fsnow_s_i,
                    t_sfc_k=t_air_s, vpd_pa=vpd_s, u10_ms=u10_sm, precip_kgm2s=rn_s_i + sn_s_i, dt=dt,
                    enable_nitrogen=bool(cfg.enable_land_nitrogen), vcmax25_eff=vc25_s,
                    f_evg=bio_cp.f_evg, f_c4=f4_s,
                    slope_tan=torch.clamp(_cell_to_sub(mesh.sigma_topo, nc, n_sub) / 2000.0, 0.0, 0.75),
                    transp_kgm2s=torch.clamp(transp_s_i if transp_s_i is not None else evap_s_i, min=0.0),
                    n_dep_kgn_m2s=_ndep_lc_s,
                    flash_cg_m2s=_fcg_lc_s,
                    bio=bio_cp, enable_fire_veg_feedback=bool(cfg.enable_fire_veg_feedback),
                    maml_shape=(nc, ny_t, nx_t), crm_dx_m=float(cfg.crm_dx) * math.sqrt(float(by_full * bx_full)),
                    fluvial_c_leach_frac=(0.02 if (bool(cfg.enable_river_routing) and str(cfg.ocean_mode).strip().lower() == "ogcm_3d" and bool(cfg.enable_ocean_bgc)) else 0.0),
                    f_crop=(fc_cg_i if _has_lulcc_cg else None),
                    slow_carbon_accel=_slow_acc_cg,
                )
                if _has_lulcc_cg and fc_cg_i is not None and fp_cg_i is not None:
                    apply_lulcc_carbon_fluxes(
                        lc=lc_cp, surf_type=sfc_sub.surf_type,
                        f_crop=fc_cg_i, f_pasture=fp_cg_i,
                        f_crop_prev=fcp_cg_i, f_pasture_prev=fpp_cg_i,
                        dt=dt, n_fert_kgn_m2s=nf_cg_i, h_canopy=bio_cp.h_canopy,
                    )
                lai_h = _sub_to_cell_matched(bio_cp.lai, sfc.surf_type, sfc_sub.surf_type, nc, n_sub)
                hc_h = _sub_to_cell_matched(bio_cp.h_canopy, sfc.surf_type, sfc_sub.surf_type, nc, n_sub)
                laie_h = _sub_to_cell_matched(bio_cp.lai_evg, sfc.surf_type, sfc_sub.surf_type, nc, n_sub) if bio_cp.lai_evg is not None else lai_h
                laid_h = _sub_to_cell_matched(bio_cp.lai_dec, sfc.surf_type, sfc_sub.surf_type, nc, n_sub) if bio_cp.lai_dec is not None else lai_h
                nav_h = _sub_to_cell_matched(bio_cp.n_avail_fac, sfc.surf_type, sfc_sub.surf_type, nc, n_sub) if bio_cp.n_avail_fac is not None else lai_h
            else:
                lai_h = _sub_to_cell_matched(bio_cp.lai, sfc.surf_type, sfc_sub.surf_type, nc, n_sub)
                hc_h = _sub_to_cell_matched(bio_cp.h_canopy, sfc.surf_type, sfc_sub.surf_type, nc, n_sub)
                laie_h = laid_h = nav_h = lai_h

            # 5) Natural & anthropogenic aerosols + SNICAR snow/sea-ice BC & dust darkening
            p_end, t_end, rh_end = diagnose_pressure_temperature_rh(arho_i, athm_i, aqv_i, rh_max=0.99)
            aero_cp = _clone_obj_with_tensors(model.aerosols, _aero_keys, aero_in) if _do_aero else None
            if _do_aero and aero_cp is not None:
                _nat_aero_cg = bool(cfg.enable_natural_aerosols)
                f_bc = _sub_to_cell(lc_cp.fire_bc_kg_m2s, nc, n_sub) if (_nat_aero_cg and lc_cp is not None) else None
                f_oc = _sub_to_cell(lc_cp.fire_oc_kg_m2s, nc, n_sub) if (_nat_aero_cg and lc_cp is not None) else None
                f_ib = _sub_to_cell(lc_cp.fire_intensity_kw_m, nc, n_sub) if (_nat_aero_cg and lc_cp is not None) else None
                soa_c = None
                if _nat_aero_cg and bool(cfg.enable_bvoc_soa):
                    sw_par_c = C.PAR_FRAC_OF_SW1 * (sw1d_c_i + sw1f_c_i)
                    soa_c = compute_bvoc_soa_emission(
                        sfc.surf_type, lai_h, tcan_c_i, sw_par_c, co2_ppmv=co2_cg_i.squeeze()
                    )
                step_natural_aerosols_column(
                    aero=aero_cp, rho_d=arho_i, dz_c=atmos.dz_c, surf_type=sfc.surf_type,
                    sst_k=toc_c_i, u10_ms=u10_c, f_seaice=fice_c, precip_rate=ptot_c, dt=dt,
                    chl_sfc_mg_m3=chl_i, fire_bc_kg_m2s=f_bc, fire_oc_kg_m2s=f_oc,
                    soa_oc_kg_m2s=soa_c, u_star_cell=ust_c, fire_intensity_kw_m=f_ib,
                    rh_3d=torch.clamp(rh_end, max=0.95),
                    anthro_so4_kg_m2s=anthro_s4_i,
                    anthro_bc_kg_m2s=anthro_bc_i,
                    anthro_oc_kg_m2s=anthro_oc_i,
                    enable_natural_sources=_nat_aero_cg,
                    temp_3d=t_end,
                    pres_3d=p_end,
                    q_dust_3d=(qdt_o if _do_dust else None),
                    water_flux=(flux_iso_i if bool(cfg.enable_aerosol_convective_transport) else None),
                    rainout_flux=(flux_iso_i if bool(cfg.enable_aerosol_rainout) else None),
                    use_ccn_loft=(not (bool(cfg.enable_aerosol_convective_transport) and flux_iso_i is not None)),
                    dust_budget_kgm2s=du_budget_o,
                    mu0=mu0_i, lai=lai_h, f_snow=fsnow_c,
                    o3_vmr=(oz_in[_oz_keys.index("o3_vmr")] if (_do_o3 and "o3_vmr" in _oz_keys) else None),
                )
            if _do_snow_bc:
                sfc_cp = copy.copy(sfc_sub)
                sfc_cp.swe_land = swel_s_i
                sfc_cp.swe_seaice = swei_s_i
                sfc_cp.m_seaice = mice_s_i
                sfc_cp.bc_snow = bc_sn_i
                sfc_cp.dust_snow = du_sn_i
                bc_dc = aero_cp.dep_bc_kgm2s if (aero_cp is not None and getattr(aero_cp, "dep_bc_kgm2s", None) is not None) else None
                step_snow_impurity_darkening(
                    sfc_cp,
                    bc_dep_kgm2s=_cell_to_sub(bc_dc, nc, n_sub) if bc_dc is not None else None,
                    dust_dep_kgm2s=_cell_to_sub(f_dust_dep_o, nc, n_sub) if _do_dust else None,
                    snow_fall_kgm2s=sn_s_i, dt=dt,
                )
                bc_sn_o, du_sn_o = sfc_cp.bc_snow, sfc_cp.dust_snow
            else:
                bc_sn_o, du_sn_o = bc_sn_i, du_sn_i

            # 6) Prognostic Mesospheric/Stratospheric NOx & NLC
            nox_cp = _clone_obj_with_tensors(model.meso_nox, _nox_keys, nox_in) if _do_nox else None
            if _do_nox and nox_cp is not None:
                lnox_nx = (lgt_ft_c * LNOX_KG_N_PER_FLASH) if lgt_ft_c is not None else None
                step_prognostic_nox(
                    nox=nox_cp, pres_c=p_end, temp_c=t_end, rho_d=arho_i, z_c=atmos.z_c, dz_c=atmos.dz_c,
                    q_v=aqv_i, mu0=mu0_i, lat_cell=mesh.lat_cell, precip_cell=ptot_c, dt=dt,
                    n2o_ppmv=0.0, lnox_cell_kgn_m2s=lnox_nx,
                    sprite_nox_mol_m2s=(sp_diag_cg.sprite_nox_mol_m2s if sp_diag_cg is not None else None),
                    sprite_z_init_km=(sp_diag_cg.z_init_km_cell if sp_diag_cg is not None else None),
                    sprite_z_stop_km=(sp_diag_cg.z_stop_km_cell if sp_diag_cg is not None else None),
                    solar_uv_scale=1.0, k_meso_start=_k_meso_nlc_cg, forcing_4=f4_i,
                )

            # 7) Prognostic 3D Ozone Chemistry
            oz_cp = _clone_obj_with_tensors(model.ozone, _oz_keys, oz_in) if _do_o3 else None
            if _do_o3 and oz_cp is not None:
                lnox_oz = (lgt_ft_c * LNOX_KG_N_PER_FLASH) if lgt_ft_c is not None else None
                fc_oz = _sub_to_cell(lc_cp.fire_c_kgc_m2s, nc, n_sub) if lc_cp is not None else None
                if bool(cfg.enable_bvoc_soa) and aero_cp is not None and getattr(aero_cp, "emis_soa_kgm2s", None) is not None:
                    bvoc_o3 = 0.50 * torch.clamp(aero_cp.emis_soa_kgm2s, min=0.0)
                    fc_oz = bvoc_o3 if fc_oz is None else (fc_oz + bvoc_o3)
                step_prognostic_ozone(
                    oz=oz_cp, pres_c=p_end, temp_c=t_end, rho_d=arho_i, dz_c=atmos.dz_c, q_v=aqv_i,
                    mu0=mu0_i, surf_type=sfc.surf_type, lai_cell=lai_h, f_snow_cell=fsnow_c,
                    f_seaice_cell=fice_c, dt=dt, n2o_ppmv=0.0, ch4_ppmv=0.0,
                    ecl_ppbv=0.0, lnox_cell_kgn_m2s=lnox_oz, fire_c_cell_kgc_m2s=fc_oz,
                    uv_j_o2_scale=1.0, volc_sad_um2_cm3=volc_sad_i,
                    nox_vmr_3d=(nox_cp.q_nox if nox_cp is not None else None),
                    z_c=(atmos.z_c if float(cfg.z_top) >= 68000.0 else None),
                    lat_cell=o3_lat_rad_i, forcing_4=f4_i,
                )

            # 8) Stable Water Isotopes
            iso_cp = _clone_obj_with_tensors(model.water_isotopes, _iso_keys, iso_in) if _do_iso else None
            if _do_iso and iso_cp is not None:
                step_water_isotopes(
                    iso=iso_cp, q_n=aqn_iso_i, temp_c=t_end, rho_d=arho_i, dz_c=atmos.dz_c,
                    surf_type=sfc.surf_type, t_sfc=trad_c, evap_cell=evap_c,
                    rain_cell=rn_c_i, snow_cell=sn_c_i, dt=dt,
                    rh_sfc=torch.clamp(rh_end[0], 0.15, 0.99), u10_cell=u10_c, lai_cell=lai_h,
                    qn_old=qn_pre_iso_i,
                    h_ocn=ocean_surface_humidity(aqv_i[0], toc_c_i, p_end[0], arho_i[0], atmos.dz_c[0]),
                    mix_m=mix_iso_i,
                    water_flux=flux_iso_i,
                    land_water=land_iso_i,
                    h_land=ocean_surface_humidity(aqv_i[0], trad_c, p_end[0], arho_i[0], atmos.dz_c[0], activity=1.0),
                    inland_water=inland_iso_i,
                    h_lake=(
                        ocean_surface_humidity(aqv_i[0], inland_iso_i[3], p_end[0], arho_i[0], atmos.dz_c[0], activity=1.0)
                        if inland_iso_i is not None else None
                    ),
                    downstream_idx=downstream_iso_i,
                    t_ocean=toc_c_i,
                    q_p_old=qp_pre_iso_i,
                    q_p_new=(aqp_i if qp_pre_iso_i is not None else None),
                )

            out_l: list[torch.Tensor] = [
                f_dust_dep_o, qdf_o, qdc_o, qdt_o,
                evap_c, shf_c, gpp_c, trad_c, fice_c, fsnow_c, ust_c, u10_c, u10_sm,
                t_air_c, t_air_s, pres_ps, vpd_s, ptot_c,
                dp_n, dpet_n, dppfd_n, dt_n, dvpd_n, dtmin_n, nb_i, ns_i,
                bc_sn_o, du_sn_o, lai_h, hc_h, laie_h, laid_h, nav_h,
            ]
            out_l.extend(sp_out)
            if _do_lc and lc_cp is not None:
                out_l.extend([getattr(lc_cp, k) for k in _lc_keys])
            out_l.extend([getattr(bio_cp, k) for k in _bio_keys])
            if _do_aero and aero_cp is not None:
                out_l.extend([getattr(aero_cp, k) for k in _aero_keys])
            if _do_nox and nox_cp is not None:
                out_l.extend([getattr(nox_cp, k) for k in _nox_keys])
            if _do_o3 and oz_cp is not None:
                out_l.extend([getattr(oz_cp, k) for k in _oz_keys])
            if _do_iso and iso_cp is not None:
                out_l.extend([getattr(iso_cp, k) for k in _iso_keys])
            return out_l

        post_in: list[torch.Tensor] = [
            atmos.rho_d, atmos.theta_m, atmos.q_v, atmos.q_i, atmos.q_p,
            mu0, mu0_sub, crossed_noon_gpu,
            rain_new_sub, snow_new_sub, rain_new, snow_new,
            u_sub_0, v_sub_0, rho_sub_0, qv_sub_0, lai_exp_sub,
            sfc_diag_sub.u_star, sfc_diag_sub.f_snow_land, sfc_diag_sub.z0m, sfc_diag_sub.d_disp, sfc_diag_sub.buoy_flux,
            sfc_diag_sub.evap, sfc_diag_sub.shf, sfc_diag_sub.gpp, sfc_diag_sub.t_rad_sfc, sfc_diag_sub.f_seaice,
            sfc_diag_sub.alb_vis_dir, sfc_diag_sub.alb_vis_dif, sfc_diag_sub.alb_nir_dir, sfc_diag_sub.alb_nir_dif, sfc_diag_sub.emiss_sfc,
            sw1_dir_sub, sw1_dif_sub, sw2_dir_sub, sw2_dif_sub, lw_dn_sub,
            _sw1_d_c, _sw1_f_c,
            crm.rho_d[0], crm.theta_m[0], crm.q_v[0],
            sfc_sub.t_soil, sfc_sub.w_liq_soil, sfc_sub.w_ice_soil, sfc_sub.swe_land, sfc_sub.swe_seaice, sfc_sub.m_seaice,
            sfc.t_canopy, sfc.t_ocean_ml,
            clim_sub.day_precip_mm, clim_sub.day_pet_mm, clim_sub.day_ppfd_mol, clim_sub.day_temp_sum, clim_sub.day_vpd_sum, clim_sub.day_t_min,
            _noon_buf_pre, _noon_seen_pre, _forcing_4_cg, _co2_ppmv_cg_buf,
        ]
        if _do_dust:
            post_in.extend([atmos.q_dust_fine, atmos.q_dust_coarse])
        if _do_snow_bc:
            post_in.extend([sfc_sub.bc_snow, sfc_sub.dust_snow])
        if _has_lakes:
            post_in.append(model.lakes.f_lake)
        if _has_fwet:
            assert model.maml_land is not None and model.maml_land.f_wetland is not None
            post_in.append(model.maml_land.f_wetland)
        if _has_chl:
            post_in.append(_chl_sfc_in)
        if _has_resp_leaf:
            post_in.append(sfc_diag_sub.resp_leaf)
        if _has_transp_cg:
            assert sfc_diag_sub.transp is not None
            post_in.append(sfc_diag_sub.transp)
        if _has_anthro_cg:
            post_in.extend(_anthro_cg_vals)
        if _has_ant_ndep_cg and _do_lc:
            assert _ndep_ant_s_cg is not None
            post_in.append(_ndep_ant_s_cg)
        if _has_lulcc_cg:
            assert model.maml_land is not None
            post_in.extend([
                model.maml_land.f_crop, model.maml_land.f_pasture,
                model.maml_land.f_crop_prev, model.maml_land.f_pasture_prev,
            ])
            if _has_lulcc_nf_cg:
                post_in.append(model.maml_land.n_fert_kgn_m2s)
        if _has_iso_qn_pre_cg:
            assert qn_pre_iso is not None
            post_in.append(qn_pre_iso)
        if _has_iso_qp_cg:
            assert qp_pre_iso is not None
            post_in.append(qp_pre_iso)
        if _has_iso_mix_cg:
            assert mix_iso is not None
            post_in.append(mix_iso)
        if _has_iso_flux_cg:
            assert flux_iso is not None
            post_in.append(flux_iso)
        if _has_iso_land_cg:
            assert land_iso is not None
            post_in.append(land_iso)
        if _has_iso_inland_cg:
            assert inland_iso is not None and downstream_iso is not None
            post_in.extend([inland_iso, downstream_iso])
        if _do_iso:
            post_in.append(qn_pre_chem if qn_pre_chem is not None else atmos.q_n)
        if _do_o3:
            assert _o3_lat_rad_cg is not None
            post_in.append(_o3_lat_rad_cg)
            if _has_volc_sad_cg:
                assert _volc_sad_cg is not None
                post_in.append(_volc_sad_cg)
        if _has_lgt:
            post_in.extend([
                light_diag.flash_tot_cell, light_diag.flash_cg_cell, light_diag.cold_cloud_km_sub,
                light_diag.n_dep_lnox_sub, light_diag.flash_cg_sub,
            ])
        if _has_exp_lgt:
            assert _exp_lgt_q_chg_cg is not None
            post_in.append(_exp_lgt_q_chg_cg)
        if _has_exp_lgt_tidx:
            post_in.append(model.lightning_distill.slot_cell_ids)
        post_in.extend(_lc_vals)
        post_in.extend(_bio_vals)
        post_in.extend(_aero_vals)
        post_in.extend(_nox_vals)
        post_in.extend(_oz_vals)
        post_in.extend(_iso_vals)

        post_key = (
            "super_post_lightning_esm",
            id(mesh), int(atmos.z_c.data_ptr()), int(getattr(sfc_sub, "_surf_type_version", 0)),
            nz, nc, n_sub, m_crm, round(float(dt), 6),
            _do_sprites, _do_dust, _do_lc, _do_aero, _has_anthro_cg, bool(cfg.enable_natural_aerosols),
            _do_snow_bc, _do_nox, _do_o3, _do_iso,
            _has_lakes, _has_fwet, _has_chl, _has_resp_leaf, _has_transp_cg, _has_iso_qn_pre_cg, _has_iso_qp_cg, _has_iso_mix_cg, _has_iso_flux_cg, _has_iso_land_cg, _has_iso_inland_cg,
            _has_lulcc_cg, _has_lulcc_nf_cg, _has_ant_ndep_cg,
            _has_lgt, _has_exp_lgt, _has_exp_lgt_tidx, _k_meso_nlc_cg, _has_volc_sad_cg,
            (sfc_sub.soil_sand is not None and sfc_sub.soil_clay is not None),
            _lc_keys, _bio_keys, _aero_keys, _nox_keys, _oz_keys, _iso_keys,
        )
        post_out = run_cuda_graph_cached(
            post_key, post_in, _super_post_esm_body,
            warmup_calls=0, clone_outputs=False, suppress_inner_graphs=True, pool_tag=f"super_post_esm_{_m_cg_uid}",
            max_variants_per_pool=1,
        )
        (
            _f_du_dep, _qdf, _qdc, _qdt,
            evap_cell, shf_cell, gpp_cell, t_rad_cell, f_seaice_cell, f_snow_cell, u_star_cell, u10_cell, u10_sub_mag,
            t_air, t_air_sub, pres_sfc_post_sub, vpd_sub, precip_tot,
            clim_sub.day_precip_mm, clim_sub.day_pet_mm, clim_sub.day_ppfd_mol,
            clim_sub.day_temp_sum, clim_sub.day_vpd_sum, clim_sub.day_t_min,
            _nb_out, _ns_out, _bcsn_o, _dusn_o,
            _lai_h, _hc_h, _laie_h, _laid_h, _nav_h,
        ) = post_out[:33]
        f_dust_dep_cell = _f_du_dep if _do_dust else None
        if _do_dust:
            atmos.q_dust_fine, atmos.q_dust_coarse, atmos.q_dust = _qdf, _qdc, _qdt
        _noon_buf_pre.copy_(_nb_out)
        _noon_seen_pre.copy_(_ns_out)
        if _do_snow_bc:
            sfc_sub.bc_snow, sfc_sub.dust_snow = _bcsn_o, _dusn_o
        if _do_lc:
            sfc.bio.lai = _lai_h
            sfc.bio.h_canopy = _hc_h
            if sfc_sub.bio.lai_evg is not None:
                sfc.bio.lai_evg = _laie_h
            if sfc_sub.bio.lai_dec is not None:
                sfc.bio.lai_dec = _laid_h
            if sfc_sub.bio.n_avail_fac is not None:
                sfc.bio.n_avail_fac = _nav_h
        q = 33
        if _do_sprites:
            model.last_red_sprites = RedSpriteDiagnostics(
                sprite_rate_cell=post_out[q], sprite_prompt_rate_cell=post_out[q + 1],
                sprite_delayed_rate_cell=post_out[q + 2], halo_rate_cell=post_out[q + 3],
                cmc_median_ckm_cell=post_out[q + 4], e_over_ek_max_cell=post_out[q + 5],
                red_1pn2_kr_cell=post_out[q + 6], blue_2pn2_kr_cell=post_out[q + 7],
                z_init_km_cell=post_out[q + 8], z_stop_km_cell=post_out[q + 9],
                sprite_nox_mol_m2s=post_out[q + 10], elves_rate_cell=post_out[q + 11],
                blue_jet_rate_cell=post_out[q + 12], gigantic_jet_rate_cell=post_out[q + 13],
                blue_jet_top_km_cell=post_out[q + 14],
            )
            q += 15
        if _do_lc:
            _write_back_obj_tensors(model.land_carbon, _lc_keys, post_out[q : q + len(_lc_keys)]); q += len(_lc_keys)
        _write_back_obj_tensors(sfc_sub.bio, _bio_keys, post_out[q : q + len(_bio_keys)]); q += len(_bio_keys)
        if _do_aero:
            _write_back_obj_tensors(model.aerosols, _aero_keys, post_out[q : q + len(_aero_keys)]); q += len(_aero_keys)
        if _do_nox:
            _write_back_obj_tensors(model.meso_nox, _nox_keys, post_out[q : q + len(_nox_keys)]); q += len(_nox_keys)
        if _do_o3:
            _write_back_obj_tensors(model.ozone, _oz_keys, post_out[q : q + len(_oz_keys)]); q += len(_oz_keys)
        if _do_iso:
            _write_back_obj_tensors(model.water_isotopes, _iso_keys, post_out[q : q + len(_iso_keys)]); q += len(_iso_keys)
            if qn_pre_chem is not None:
                from aoba.water_isotopes import DD_CH4_WATER, D18O_CH4_WATER, _chemical_water_isotopes

                assert model.water_isotopes is not None
                model.water_isotopes.q_n_18o = _chemical_water_isotopes(
                    model.water_isotopes.q_n_18o, qn_pre_chem, atmos.q_n, 1.0e-3 * D18O_CH4_WATER
                )
                model.water_isotopes.q_n_hdo = _chemical_water_isotopes(
                    model.water_isotopes.q_n_hdo, qn_pre_chem, atmos.q_n, 1.0e-3 * DD_CH4_WATER
                )

        model.rad_cache["rain_sub"] = rain_new_sub
        model.rad_cache["snow_sub"] = snow_new_sub
        model.rad_cache["evap_sub"] = sfc_diag_sub.evap
        model.rad_cache["shf_sub"] = sfc_diag_sub.shf
        model.rad_cache["gpp_sub"] = sfc_diag_sub.gpp
        model.rad_cache["rain"] = rain_new
        model.rad_cache["snow"] = snow_new
        model.rad_cache["evap"] = evap_cell
        model.rad_cache["shf"] = shf_cell
        model.rad_cache["gpp"] = gpp_cell
        model.last_sfc_diag_sub = sfc_diag_sub
        model.last_s_toa = model.rad_cache.get("sw_toa", s_toa * mu0)
        clim_sub.day_steps += 1
    else:
        if _do_sprites:
            from aoba.red_sprites import compute_red_sprites

            ccd_cell = light_diag.cold_cloud_km_sub.reshape(nc, -1).amax(dim=-1)
            model.last_red_sprites = compute_red_sprites(
                flash_cg_cell=light_diag.flash_cg_cell,
                cold_cloud_km_cell=ccd_cell,
                mu0_cell=mu0,
                rho_host=atmos.rho_d,
                theta_m_host=atmos.theta_m,
                q_v_host=atmos.q_v,
                q_i_host=atmos.q_i,
                q_p_host=atmos.q_p,
                z_c_host=atmos.z_c,
                dz_c_host=atmos.dz_c,
                area_cell=mesh.area_cell,
                explicit_state=model.explicit_lightning,
                explicit_t_idx=(model.lightning_distill.slot_cell_ids if model.lightning_distill is not None else None),
            )
        f_dust_dep_cell = None
        dust_budget_cell = None
        u_star_cell = _sub_to_cell(sfc_diag_sub.u_star, nc, n_sub)
        f_snow_cell = _sub_to_cell(sfc_diag_sub.f_snow_land, nc, n_sub)
        u10_sub_mag = torch.hypot(u_sub_0, v_sub_0)
        u10_cell = _sub_to_cell(u10_sub_mag, nc, n_sub)
        if cfg.enable_dust:
            if atmos.q_dust_fine is None or atmos.q_dust_coarse is None:
                if atmos.q_dust is not None:
                    qd_base = torch.clamp(atmos.q_dust, min=0.0)
                    atmos.q_dust_fine = qd_base * DUST_LEGACY_RESTART_FINE_FRAC
                    atmos.q_dust_coarse = qd_base * (1.0 - DUST_LEGACY_RESTART_FINE_FRAC)
                else:
                    atmos.q_dust_fine = torch.zeros_like(atmos.q_n)
                    atmos.q_dust_coarse = torch.zeros_like(atmos.q_n)
                    atmos.q_dust = torch.zeros_like(atmos.q_n)
            _f_water_du = None
            if bool(cfg.enable_dynamic_lakes) and model.lakes is not None:
                _f_water_du = _cell_to_sub(model.lakes.f_lake, nc, n_sub)
            if bool(cfg.enable_maml_wetlands_lakes) and model.maml_land is not None and getattr(model.maml_land, "f_wetland", None) is not None:
                _f_water_du = model.maml_land.f_wetland if _f_water_du is None else torch.clamp(_f_water_du + model.maml_land.f_wetland, 0.0, 1.0)
            f_dust_sub = compute_dust_emission_sub(
                surf_type=sfc_sub.surf_type,
                lai=lai_exp_sub,
                f_snow=sfc_diag_sub.f_snow_land,
                w_liq_soil_top=sfc_sub.w_liq_soil[0],
                w_ice_soil_top=sfc_sub.w_ice_soil[0],
                u_star=sfc_diag_sub.u_star,
                rho_atm=rho_sub_0 * (1.0 + qv_sub_0),
                z0m=sfc_diag_sub.z0m,
                d_disp=sfc_diag_sub.d_disp,
                dust_emis_factor=cfg.dust_emis_factor,
                f_water_sub=_f_water_du,
                soil_sand_top=sfc_sub.soil_sand[0] if sfc_sub.soil_sand is not None else None,
                soil_clay_top=sfc_sub.soil_clay[0] if sfc_sub.soil_clay is not None else None,
                buoy_flux_sub=sfc_diag_sub.buoy_flux,
            )
            f_dust_emit_c = _sub_to_cell(f_dust_sub, nc, n_sub)
            dm_dust_c = torch.clamp(atmos.rho_d * atmos.dz_c, min=0.0)
            dust_col_pre = (dm_dust_c * torch.clamp(atmos.q_dust_fine + atmos.q_dust_coarse, min=0.0)).sum(dim=0)
            q_du_f_pre, q_du_c_pre = atmos.q_dust_fine, atmos.q_dust_coarse
            atmos.q_dust_fine, atmos.q_dust_coarse, atmos.q_dust = step_dust_two_mode_column(
                q_dust_fine=atmos.q_dust_fine,
                q_dust_coarse=atmos.q_dust_coarse,
                rho_d=atmos.rho_d,
                dz_c=atmos.dz_c,
                z_c=atmos.z_c,
                f_dust_emit=f_dust_emit_c,
                precip_rate=rain_new + snow_new,
                u_star_cell=u_star_cell,
                dt=dt,
            )
            dust_col_post = (dm_dust_c * torch.clamp(atmos.q_dust, min=0.0)).sum(dim=0)
            f_dust_dep_cell = torch.clamp((dust_col_pre + dt * f_dust_emit_c - dust_col_post) / max(dt, 1.0), min=0.0)
            dust_budget_cell = None if model.aerosols is None or model.aerosols.budget_acc is None else dust_two_mode_budget(
                q_du_f_pre, q_du_c_pre, atmos.q_dust_fine, atmos.q_dust_coarse, atmos.rho_d, atmos.dz_c,
                f_dust_emit_c, rain_new + snow_new, dt,
            )
        _sfc_cell_5 = torch.stack(
            [sfc_diag_sub.evap, sfc_diag_sub.shf, sfc_diag_sub.gpp, sfc_diag_sub.t_rad_sfc, sfc_diag_sub.f_seaice],
            dim=0,
        ).reshape(5, nc, n_sub).mean(dim=-1)
        evap_cell, shf_cell, gpp_cell, t_rad_cell, f_seaice_cell = _sfc_cell_5.unbind(dim=0)

        model.rad_cache["rain_sub"] = rain_new_sub
        model.rad_cache["snow_sub"] = snow_new_sub
        model.rad_cache["evap_sub"] = sfc_diag_sub.evap
        model.rad_cache["shf_sub"] = sfc_diag_sub.shf
        model.rad_cache["gpp_sub"] = sfc_diag_sub.gpp
        model.rad_cache["rain"] = rain_new
        model.rad_cache["snow"] = snow_new
        model.rad_cache["evap"] = evap_cell
        model.rad_cache["shf"] = shf_cell
        model.rad_cache["gpp"] = gpp_cell
        model.last_sfc_diag_sub = sfc_diag_sub
        model.last_s_toa = model.rad_cache.get("sw_toa", s_toa * mu0)

        # 8. Subgrid Solar Noon EEO Acclimation, Daily LAI/Root Phenology, Host Sync, & Monthly Köppen
        rho_post_0 = _c2s(crm.rho_d[0].reshape(m_crm))
        thm_post_0 = _c2s(crm.theta_m[0].reshape(m_crm))
        qv_post_0 = _c2s(crm.q_v[0].reshape(m_crm))
        (
            t_air_sub, pres_sfc_post_sub, vpd_sub,
            day_precip_new, day_pet_new, day_ppfd_new,
            day_temp_new, day_vpd_new, day_t_min_new,
        ) = _coupled_post_crm_accum_core(
            rho_post_0, thm_post_0, qv_post_0, dz0_sub,
            rain_new_sub, snow_new_sub,
            sw1_dir_sub, sw1_dif_sub, sw2_dir_sub, sw2_dif_sub, lw_dn_sub,
            sfc_diag_sub.alb_vis_dir, sfc_diag_sub.alb_vis_dif,
            sfc_diag_sub.alb_nir_dir, sfc_diag_sub.alb_nir_dif,
            sfc_diag_sub.emiss_sfc, sfc_diag_sub.t_rad_sfc,
            clim_sub.day_precip_mm, clim_sub.day_pet_mm, clim_sub.day_ppfd_mol,
            clim_sub.day_temp_sum, clim_sub.day_vpd_sum, clim_sub.day_t_min, dt,
        )

        # Zero-sync GPU branchless solar-noon snapshot (eliminates pageable CPU->GPU copy & cudaStreamSynchronize!)
        noon_buf = getattr(clim_sub, "_noon_buf", None)
        noon_seen = getattr(clim_sub, "_noon_seen", None)
        if noon_buf is None or int(noon_buf.shape[1]) != m_sub or noon_buf.device != rho_post_0.device:
            noon_buf = torch.zeros((8, m_sub), device=rho_post_0.device, dtype=rho_post_0.dtype)
            noon_seen = torch.zeros(m_sub, device=rho_post_0.device, dtype=torch.bool)
            clim_sub._noon_buf = noon_buf    # type: ignore[attr-defined]
            clim_sub._noon_seen = noon_seen  # type: ignore[attr-defined]
        noon_land_sub = _cell_to_sub(crossed_noon_gpu, nc, n_sub) & (sfc_sub.surf_type == SURF_LAND)
        noon_mask_8 = noon_land_sub.unsqueeze(0)
        snap_all = torch.stack([
            sw1_dir_sub,
            sw1_dif_sub,
            torch.clamp(mu0_sub, min=0.05),
            t_air_sub,
            vpd_sub,
            torch.minimum(clim_sub.day_t_min, t_air_sub - 2.0),
            pres_sfc_post_sub,
            lai_exp_sub,
        ], dim=0)
        noon_buf.copy_(torch.where(noon_mask_8, snap_all, noon_buf))
        noon_seen.logical_or_(noon_land_sub)

        clim_sub.day_precip_mm = day_precip_new
        clim_sub.day_pet_mm = day_pet_new
        clim_sub.day_ppfd_mol = day_ppfd_new
        clim_sub.day_temp_sum = day_temp_new
        clim_sub.day_vpd_sum = day_vpd_new
        clim_sub.day_t_min = day_t_min_new
        clim_sub.day_steps += 1

        # Host monthly Köppen-Geiger accumulators (calendar month index 0..11)
        precip_tot = rain_new + snow_new
        t_air = _sub_to_cell(t_air_sub, nc, n_sub)
        if bool(cfg.enable_land_carbon):
            from aoba.land_carbon import init_land_carbon_state, step_land_carbon_and_fire

            if model.land_carbon is None:
                model.land_carbon = init_land_carbon_state(
                    sfc_sub.surf_type, sfc_sub.bio.lai, sfc_sub.bio.h_canopy, device=t_air.device, maml_n_sub=n_sub,
                    enable_explicit_soil_microbes=bool(getattr(cfg, "enable_explicit_soil_microbes", False)),
                    enable_land_phosphorus=bool(getattr(cfg, "enable_land_phosphorus", False)),
                    bio=sfc_sub.bio,
                    soil_clay=(sfc_sub.soil_clay[0] if sfc_sub.soil_clay is not None else None),
                )
            is_maml_lc = int(model.land_carbon.c_leaf.shape[0]) == m_sub
            if is_maml_lc:
                resp_leaf_sub = (
                    sfc_diag_sub.resp_leaf
                    if sfc_diag_sub.resp_leaf is not None
                    else torch.zeros_like(sfc_diag_sub.gpp)
                )
                f4_sub = torch.clamp(sfc_sub.bio.f_c4, 0.0, 1.0)
                vc25_eff_sub = (1.0 - f4_sub) * sfc_sub.bio.vcmax25_c3 + f4_sub * sfc_sub.bio.vcmax25_c4
                _ndep_sub = _c2s(light_diag.n_dep_lnox_sub.reshape(m_crm)) if light_diag is not None else None
                if bool(getattr(cfg, "enable_anthro_ndep", False)):
                    from aoba.anthro_aerosols import eval_anthro_ndep_flux, init_anthro_aerosol_inventory

                    if model.anthro_aerosols is None:
                        model.anthro_aerosols = init_anthro_aerosol_inventory(
                            mesh=mesh,
                            scenario=str(cfg.anthro_aerosol_scenario),
                            custom_path=str(cfg.anthro_aerosol_path),
                            device=sfc_sub.bio.lai.device,
                            dtype=sfc_sub.bio.lai.dtype,
                        )
                    if bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None:
                        _ndep_ant_c1 = model.socioecon.emis_ndep_cell_kgn_m2s.to(
                            device=sfc_sub.bio.lai.device, dtype=sfc_sub.bio.lai.dtype
                        )
                    else:
                        _ndep_ant_c1 = eval_anthro_ndep_flux(
                            model.anthro_aerosols,
                            decimal_year=model.calendar.decimal_year_at(model.sim_time_sec),
                            device=sfc_sub.bio.lai.device,
                            dtype=sfc_sub.bio.lai.dtype,
                        )
                    _ndep_ant_sub = _cell_to_sub(_ndep_ant_c1, nc, n_sub)
                    _ndep_sub = (_ndep_sub + _ndep_ant_sub) if _ndep_sub is not None else _ndep_ant_sub
                _fcg_sub = _c2s(light_diag.flash_cg_sub.reshape(m_crm)) if light_diag is not None else None
                _has_lulcc_sub = (bool(cfg.enable_lulcc) or _se_lulcc) and model.maml_land is not None and getattr(model.maml_land, "f_crop", None) is not None
                if _has_lulcc_sub:
                    _nf_sub = model.maml_land.n_fert_kgn_m2s
                    if _nf_sub is not None:
                        _ndep_sub = (_ndep_sub + _nf_sub) if _ndep_sub is not None else _nf_sub
                    if _fcg_sub is not None:
                        _fcg_sub = _fcg_sub * (1.0 - 0.85 * model.maml_land.f_crop)
                _wl_lc_e, _wi_lc_e = sfc_sub.w_liq_soil, sfc_sub.w_ice_soil
                if sfc_sub.soil_sand is not None and sfc_sub.soil_clay is not None:
                    from aoba.soil_texture import pedotransfer_mineral_properties
                    from aoba.surface import SOIL_POROSITY

                    _por_lc_e, _, _, _, _, _ = pedotransfer_mineral_properties(sfc_sub.soil_sand, sfc_sub.soil_clay)
                    _sc_lc_e = float(SOIL_POROSITY) / _por_lc_e
                    _wl_lc_e = sfc_sub.w_liq_soil * _sc_lc_e
                    _wi_lc_e = sfc_sub.w_ice_soil * _sc_lc_e
                _slow_acc_e = float(getattr(model, "slow_carbon_accel", 1.0)) if str(getattr(cfg, "co2_mode", "constant")).strip().lower() != "prognostic" else 1.0
                step_land_carbon_and_fire(
                    lc=model.land_carbon,
                    surf_type=sfc_sub.surf_type,
                    gpp_umol=sfc_diag_sub.gpp,
                    resp_leaf_umol=resp_leaf_sub,
                    lai=sfc_sub.bio.lai,
                    h_canopy=sfc_sub.bio.h_canopy,
                    t_soil=sfc_sub.t_soil,
                    w_liq_soil=_wl_lc_e,
                    w_ice_soil=_wi_lc_e,
                    f_snow=sfc_diag_sub.f_snow_land,
                    t_sfc_k=t_air_sub,
                    vpd_pa=vpd_sub,
                    u10_ms=u10_sub_mag,
                    precip_kgm2s=rain_new_sub + snow_new_sub,
                    dt=dt,
                    enable_nitrogen=bool(cfg.enable_land_nitrogen),
                    vcmax25_eff=vc25_eff_sub,
                    f_evg=sfc_sub.bio.f_evg,
                    f_c4=f4_sub,
                    slope_tan=torch.clamp(_cell_to_sub(mesh.sigma_topo, nc, n_sub) / 2000.0, 0.0, 0.75),
                    transp_kgm2s=torch.clamp(
                        sfc_diag_sub.transp if sfc_diag_sub.transp is not None else sfc_diag_sub.evap, min=0.0
                    ),
                    n_dep_kgn_m2s=_ndep_sub,
                    flash_cg_m2s=_fcg_sub,
                    bio=sfc_sub.bio,
                    enable_fire_veg_feedback=bool(cfg.enable_fire_veg_feedback),
                    maml_shape=(nc, ny_t, nx_t),
                    crm_dx_m=float(cfg.crm_dx) * math.sqrt(float(by_full * bx_full)),
                    fluvial_c_leach_frac=(0.02 if (bool(cfg.enable_river_routing) and str(cfg.ocean_mode).strip().lower() == "ogcm_3d" and bool(cfg.enable_ocean_bgc)) else 0.0),
                    f_crop=(model.maml_land.f_crop if _has_lulcc_sub else None),
                    slow_carbon_accel=_slow_acc_e,
                    enable_explicit_soil_microbes=bool(getattr(cfg, "enable_explicit_soil_microbes", False)),
                    soil_clay=(sfc_sub.soil_clay[0] if sfc_sub.soil_clay is not None else None),
                    enable_land_phosphorus=bool(getattr(cfg, "enable_land_phosphorus", False)),
                )
                if bool(getattr(cfg, "enable_terrestrial_fauna", False)):
                    from aoba.terrestrial_fauna import init_terrestrial_fauna_state, step_terrestrial_fauna

                    if model.terrestrial_fauna is None:
                        model.terrestrial_fauna = init_terrestrial_fauna_state(
                            sfc_sub.surf_type, sfc_sub.bio.lai, device=t_air.device, dtype=sfc_sub.bio.lai.dtype
                        )
                    _fnat_fa = (
                        torch.clamp(1.0 - model.maml_land.f_crop - model.maml_land.f_pasture, 0.0, 1.0)
                        if _has_lulcc_sub
                        else None
                    )
                    _fa_out = step_terrestrial_fauna(
                        model.terrestrial_fauna,
                        surf_type=sfc_sub.surf_type,
                        t_sfc_k=t_air_sub,
                        dt=dt,
                        c_leaf=model.land_carbon.c_leaf,
                        c_lit_fast=model.land_carbon.c_lit_fast,
                        f_nat=_fnat_fa,
                        f_evg=sfc_sub.bio.f_evg,
                        fire_accum=model.land_carbon.fire_accum,
                        precip_mm_day=(rain_new_sub + snow_new_sub) * C.SECONDS_PER_DAY,
                    )
                    if model.land_carbon.fire_accum is not None:
                        model.land_carbon.fire_accum = torch.clamp(model.land_carbon.fire_accum + _fa_out["d_fire_accum"], min=0.0)
                    model.land_carbon.c_leaf = torch.clamp(model.land_carbon.c_leaf - _fa_out["d_c_leaf_consumed"], min=0.0)
                    model.land_carbon.c_lit_fast = torch.clamp(model.land_carbon.c_lit_fast - _fa_out["d_c_lit_consumed"], min=0.0)
                    _fa_ret_c = (_fa_out["dung_c_kgc_m2s"] + _fa_out["carcass_c_kgc_m2s"]) * dt
                    model.land_carbon.c_lit_fast, model.land_carbon.c_lit_fast_comp = _kahan_add(
                        model.land_carbon.c_lit_fast, _fa_ret_c, model.land_carbon.c_lit_fast_comp
                    )
                    if model.land_carbon.n_min is not None and model.land_carbon.n_min_comp is not None:
                        _fa_ret_n = (_fa_out["dung_n_kgn_m2s"] + _fa_out["carcass_n_kgn_m2s"]) * dt
                        model.land_carbon.n_min, model.land_carbon.n_min_comp = _kahan_add(
                            model.land_carbon.n_min, _fa_ret_n, model.land_carbon.n_min_comp
                        )
                    model.land_carbon.rh_kgc_m2s = model.land_carbon.rh_kgc_m2s + _fa_out["fauna_resp_kgc_m2s"]
                    model.land_carbon.nbp_kgc_m2s = model.land_carbon.nbp_kgc_m2s - _fa_out["fauna_resp_kgc_m2s"]
                if _has_lulcc_sub:
                    from aoba.land_carbon import apply_lulcc_carbon_fluxes

                    _urb_kw = {}
                    if bool(getattr(cfg, "enable_maml_urban", False)) and getattr(model.maml_land, "f_urban", None) is not None:
                        _urb_kw = {
                            "f_urban": model.maml_land.f_urban,
                            "f_urban_prev": getattr(model.maml_land, "f_urban_prev", None),
                        }
                    apply_lulcc_carbon_fluxes(
                        lc=model.land_carbon,
                        surf_type=sfc_sub.surf_type,
                        f_crop=model.maml_land.f_crop,
                        f_pasture=model.maml_land.f_pasture,
                        f_crop_prev=model.maml_land.f_crop_prev,
                        f_pasture_prev=model.maml_land.f_pasture_prev,
                        dt=dt,
                        n_fert_kgn_m2s=model.maml_land.n_fert_kgn_m2s,
                        h_canopy=sfc_sub.bio.h_canopy,
                        **_urb_kw,
                    )
                # Mirror updated MAML LAI / canopy height / N availability back to host summary
                sfc.bio.lai = _sub_to_cell_matched(sfc_sub.bio.lai, sfc.surf_type, sfc_sub.surf_type, nc, n_sub)
                sfc.bio.h_canopy = _sub_to_cell_matched(sfc_sub.bio.h_canopy, sfc.surf_type, sfc_sub.surf_type, nc, n_sub)
                if sfc_sub.bio.lai_evg is not None:
                    sfc.bio.lai_evg = _sub_to_cell_matched(sfc_sub.bio.lai_evg, sfc.surf_type, sfc_sub.surf_type, nc, n_sub)
                if sfc_sub.bio.lai_dec is not None:
                    sfc.bio.lai_dec = _sub_to_cell_matched(sfc_sub.bio.lai_dec, sfc.surf_type, sfc_sub.surf_type, nc, n_sub)
                if sfc_sub.bio.n_avail_fac is not None:
                    sfc.bio.n_avail_fac = _sub_to_cell_matched(sfc_sub.bio.n_avail_fac, sfc.surf_type, sfc_sub.surf_type, nc, n_sub)
            else:
                lai_c = _sub_to_cell(sfc_sub.bio.lai, nc, n_sub)
                hc_c = _sub_to_cell(sfc_sub.bio.h_canopy, nc, n_sub)
                resp_leaf_c = (
                    _sub_to_cell(sfc_diag_sub.resp_leaf, nc, n_sub)
                    if sfc_diag_sub.resp_leaf is not None
                    else torch.zeros_like(gpp_cell)
                )
                f4_c = torch.clamp(_sub_to_cell(sfc_sub.bio.f_c4, nc, n_sub), 0.0, 1.0)
                vc25_eff_c = (1.0 - f4_c) * _sub_to_cell(sfc_sub.bio.vcmax25_c3, nc, n_sub) + f4_c * _sub_to_cell(sfc_sub.bio.vcmax25_c4, nc, n_sub)
                _ndep_c = light_diag.n_dep_lnox_cell if light_diag is not None else None
                if bool(getattr(cfg, "enable_anthro_ndep", False)):
                    from aoba.anthro_aerosols import eval_anthro_ndep_flux, init_anthro_aerosol_inventory

                    if model.anthro_aerosols is None:
                        model.anthro_aerosols = init_anthro_aerosol_inventory(
                            mesh=mesh,
                            scenario=str(cfg.anthro_aerosol_scenario),
                            custom_path=str(cfg.anthro_aerosol_path),
                            device=t_air.device,
                            dtype=t_air.dtype,
                        )
                    if bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None:
                        _ndep_ant_c0 = model.socioecon.emis_ndep_cell_kgn_m2s.to(
                            device=t_air.device, dtype=t_air.dtype
                        )
                    else:
                        _ndep_ant_c0 = eval_anthro_ndep_flux(
                            model.anthro_aerosols,
                            decimal_year=model.calendar.decimal_year_at(model.sim_time_sec),
                            device=t_air.device,
                            dtype=t_air.dtype,
                        )
                    _ndep_c = (_ndep_c + _ndep_ant_c0) if _ndep_c is not None else _ndep_ant_c0
                _fcg_c = light_diag.flash_cg_cell if light_diag is not None else None
                _has_lulcc_c = (bool(cfg.enable_lulcc) or _se_lulcc) and model.maml_land is not None and getattr(model.maml_land, "f_crop", None) is not None
                if _has_lulcc_c:
                    _fc_cell_l = _sub_to_cell(model.maml_land.f_crop, nc, n_sub)
                    _fp_cell_l = _sub_to_cell(model.maml_land.f_pasture, nc, n_sub)
                    _fc_prev_c = _sub_to_cell(model.maml_land.f_crop_prev, nc, n_sub)
                    _fp_prev_c = _sub_to_cell(model.maml_land.f_pasture_prev, nc, n_sub)
                    _nf_cell_l = _sub_to_cell(model.maml_land.n_fert_kgn_m2s, nc, n_sub) if model.maml_land.n_fert_kgn_m2s is not None else None
                    if _nf_cell_l is not None:
                        _ndep_c = (_ndep_c + _nf_cell_l) if _ndep_c is not None else _nf_cell_l
                    if _fcg_c is not None:
                        _fcg_c = _fcg_c * (1.0 - 0.85 * _fc_cell_l)
                _slow_acc_c = float(getattr(model, "slow_carbon_accel", 1.0)) if str(getattr(cfg, "co2_mode", "constant")).strip().lower() != "prognostic" else 1.0
                step_land_carbon_and_fire(
                    lc=model.land_carbon,
                    surf_type=sfc.surf_type,
                    gpp_umol=gpp_cell,
                    resp_leaf_umol=resp_leaf_c,
                    lai=lai_c,
                    h_canopy=hc_c,
                    t_soil=_sub_to_cell(sfc_sub.t_soil, nc, n_sub),
                    w_liq_soil=_sub_to_cell(sfc_sub.w_liq_soil, nc, n_sub),
                    w_ice_soil=_sub_to_cell(sfc_sub.w_ice_soil, nc, n_sub),
                    f_snow=f_snow_cell,
                    t_sfc_k=t_air,
                    vpd_pa=_sub_to_cell(vpd_sub, nc, n_sub),
                    u10_ms=u10_cell,
                    precip_kgm2s=precip_tot,
                    dt=dt,
                    enable_nitrogen=bool(cfg.enable_land_nitrogen),
                    vcmax25_eff=vc25_eff_c,
                    f_evg=_sub_to_cell(sfc_sub.bio.f_evg, nc, n_sub) if sfc_sub.bio.f_evg is not None else None,
                    f_c4=f4_c,
                    slope_tan=torch.clamp(mesh.sigma_topo / 2000.0, 0.0, 0.75),
                    transp_kgm2s=torch.clamp(
                        _sub_to_cell(sfc_diag_sub.transp, nc, n_sub)
                        if sfc_diag_sub.transp is not None
                        else evap_cell,
                        min=0.0,
                    ),
                    n_dep_kgn_m2s=_ndep_c,
                    flash_cg_m2s=_fcg_c,
                    bio=None,
                    enable_fire_veg_feedback=False,
                    maml_shape=None,
                    crm_dx_m=float(cfg.crm_dx),
                    slow_carbon_accel=_slow_acc_c,
                    fluvial_c_leach_frac=(0.02 if (bool(cfg.enable_river_routing) and str(cfg.ocean_mode).strip().lower() == "ogcm_3d" and bool(cfg.enable_ocean_bgc)) else 0.0),
                    f_crop=(_fc_cell_l if _has_lulcc_c else None),
                    enable_explicit_soil_microbes=bool(getattr(cfg, "enable_explicit_soil_microbes", False)),
                    soil_clay=(_sub_to_cell(sfc_sub.soil_clay[0], nc, n_sub) if sfc_sub.soil_clay is not None else None),
                    enable_land_phosphorus=bool(getattr(cfg, "enable_land_phosphorus", False)),
                )
                if bool(getattr(cfg, "enable_terrestrial_fauna", False)):
                    from aoba.terrestrial_fauna import init_terrestrial_fauna_state, step_terrestrial_fauna

                    if model.terrestrial_fauna is None:
                        model.terrestrial_fauna = init_terrestrial_fauna_state(
                            sfc.surf_type, lai_c, device=t_air.device, dtype=lai_c.dtype
                        )
                    _fa_out_c = step_terrestrial_fauna(
                        model.terrestrial_fauna,
                        surf_type=sfc.surf_type,
                        t_sfc_k=t_air,
                        dt=dt,
                        c_leaf=model.land_carbon.c_leaf,
                        c_lit_fast=model.land_carbon.c_lit_fast,
                        f_nat=(torch.clamp(1.0 - _fc_cell_l - _fp_cell_l, 0.0, 1.0) if _has_lulcc_c else None),
                        f_evg=_sub_to_cell(sfc_sub.bio.f_evg, nc, n_sub) if sfc_sub.bio.f_evg is not None else None,
                        fire_accum=model.land_carbon.fire_accum,
                        mesh=mesh,
                        area_cell=mesh.area_cell,
                        precip_mm_day=precip_tot * C.SECONDS_PER_DAY,
                    )
                    if model.land_carbon.fire_accum is not None:
                        model.land_carbon.fire_accum = torch.clamp(model.land_carbon.fire_accum + _fa_out_c["d_fire_accum"], min=0.0)
                    model.land_carbon.c_leaf = torch.clamp(model.land_carbon.c_leaf - _fa_out_c["d_c_leaf_consumed"], min=0.0)
                    model.land_carbon.c_lit_fast = torch.clamp(model.land_carbon.c_lit_fast - _fa_out_c["d_c_lit_consumed"], min=0.0)
                    _fa_rc = (_fa_out_c["dung_c_kgc_m2s"] + _fa_out_c["carcass_c_kgc_m2s"]) * dt
                    model.land_carbon.c_lit_fast, model.land_carbon.c_lit_fast_comp = _kahan_add(
                        model.land_carbon.c_lit_fast, _fa_rc, model.land_carbon.c_lit_fast_comp
                    )
                    if model.land_carbon.n_min is not None and model.land_carbon.n_min_comp is not None:
                        _fa_rn = (_fa_out_c["dung_n_kgn_m2s"] + _fa_out_c["carcass_n_kgn_m2s"]) * dt
                        model.land_carbon.n_min, model.land_carbon.n_min_comp = _kahan_add(
                            model.land_carbon.n_min, _fa_rn, model.land_carbon.n_min_comp
                        )
                    model.land_carbon.rh_kgc_m2s = model.land_carbon.rh_kgc_m2s + _fa_out_c["fauna_resp_kgc_m2s"]
                    model.land_carbon.nbp_kgc_m2s = model.land_carbon.nbp_kgc_m2s - _fa_out_c["fauna_resp_kgc_m2s"]
                if _has_lulcc_c:
                    from aoba.land_carbon import apply_lulcc_carbon_fluxes

                    apply_lulcc_carbon_fluxes(
                        lc=model.land_carbon,
                        surf_type=sfc.surf_type,
                        f_crop=_fc_cell_l,
                        f_pasture=_fp_cell_l,
                        f_crop_prev=_fc_prev_c,
                        f_pasture_prev=_fp_prev_c,
                        dt=dt,
                        n_fert_kgn_m2s=_nf_cell_l,
                        h_canopy=hc_c,
                    )
        # Hoist shared host (P, T) cache defined before _can_super_post_esm
        pres_host_end = None
        temp_host_end = None
        rh_host_end = None

        if bool(cfg.enable_natural_aerosols) or bool(cfg.enable_anthro_aerosols):
            from aoba.aerosols import init_natural_aerosol_state, step_natural_aerosols_column

            if model.aerosols is None:
                model.aerosols = init_natural_aerosol_state(
                    nz, nc, device=atmos.q_n.device, dtype=atmos.q_n.dtype,
                    enable_mam4_aerosols=bool(getattr(cfg, "enable_mam4_aerosols", False)),
                )
            chl_sfc = (
                model.ogcm.bgc.chl[0]
                if (model.ogcm is not None and model.ogcm.bgc is not None)
                else None
            )
            if chl_sfc is not None and has_indep_ocn:
                ogcm_gen_c = int(model.rad_cache.get("_ogcm_step_gen", 0))
                chl_cached = model.rad_cache.get("_ocn_chl_sfc_c")
                if chl_cached is not None and chl_cached[0] == ogcm_gen_c:
                    chl_sfc = chl_cached[1]
                else:
                    from aoba.ocean_coupler import ocn_to_atm_mean

                    chl_sfc = ocn_to_atm_mean(model.ocn_coupler, chl_sfc)
                    model.rad_cache["_ocn_chl_sfc_c"] = (ogcm_gen_c, chl_sfc)
            _nat_aero = bool(cfg.enable_natural_aerosols)
            if _nat_aero and model.land_carbon is not None:
                if int(model.land_carbon.fire_bc_kg_m2s.shape[0]) == m_sub:
                    fire_bc = _sub_to_cell(model.land_carbon.fire_bc_kg_m2s, nc, n_sub)
                    fire_oc = _sub_to_cell(model.land_carbon.fire_oc_kg_m2s, nc, n_sub)
                    fire_ib = _sub_to_cell(model.land_carbon.fire_intensity_kw_m, nc, n_sub)
                else:
                    fire_bc = model.land_carbon.fire_bc_kg_m2s
                    fire_oc = model.land_carbon.fire_oc_kg_m2s
                    fire_ib = model.land_carbon.fire_intensity_kw_m
            else:
                fire_bc = None
                fire_oc = None
                fire_ib = None
            soa_oc_cell = None
            if _nat_aero and bool(cfg.enable_bvoc_soa):
                from aoba.aerosols import compute_bvoc_soa_emission

                sw_par_cell = C.PAR_FRAC_OF_SW1 * (
                    model.rad_cache.get("sw1_dir", torch.zeros_like(t_air))
                    + model.rad_cache.get("sw1_dif", torch.zeros_like(t_air))
                )
                soa_oc_cell = compute_bvoc_soa_emission(
                    sfc.surf_type, sfc.bio.lai, sfc.t_canopy, sw_par_cell, co2_ppmv=model.current_co2_ppmv()
                )
            anthro_so4_cell = anthro_bc_cell = anthro_oc_cell = None
            if bool(cfg.enable_anthro_aerosols):
                from aoba.anthro_aerosols import eval_anthro_aerosol_fluxes, init_anthro_aerosol_inventory

                if model.anthro_aerosols is None:
                    model.anthro_aerosols = init_anthro_aerosol_inventory(
                        mesh=mesh,
                        scenario=str(cfg.anthro_aerosol_scenario),
                        custom_path=str(cfg.anthro_aerosol_path),
                        device=atmos.q_n.device,
                        dtype=atmos.q_n.dtype,
                    )
                if bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None:
                    anthro_so4_cell = model.socioecon.emis_so4_cell_kgm2s.to(device=atmos.q_n.device, dtype=atmos.q_n.dtype)
                    anthro_bc_cell = model.socioecon.emis_bc_cell_kgm2s.to(device=atmos.q_n.device, dtype=atmos.q_n.dtype)
                    anthro_oc_cell = model.socioecon.emis_oc_cell_kgm2s.to(device=atmos.q_n.device, dtype=atmos.q_n.dtype)
                else:
                    cal_a = model.calendar.date_at(model.sim_time_sec)
                    dec_yr_a = float(cal_a.year) + (float(cal_a.doy) - 0.5) / max(float(cal_a.days_in_year), 1.0)
                    if model.co2_emissions_series is not None:
                        co2_e_now = float(model.co2_emissions_series.evaluate(dec_yr_a))
                    elif str(cfg.co2_emissions_csv_path or "").strip():
                        from aoba.prognostic_co2 import load_co2_emissions_csv

                        model.co2_emissions_series = load_co2_emissions_csv(cfg.co2_emissions_csv_path)
                        co2_e_now = float(model.co2_emissions_series.evaluate(dec_yr_a))
                    else:
                        co2_e_now = float(cfg.co2_anthro_pgc_yr)
                    anthro_so4_cell, anthro_bc_cell, anthro_oc_cell = eval_anthro_aerosol_fluxes(
                        model.anthro_aerosols,
                        decimal_year=dec_yr_a,
                        device=atmos.q_n.device,
                        dtype=atmos.q_n.dtype,
                        co2_anthro_pgc_yr=co2_e_now,
                    )
            p_end, t_end, rh_host_end = diagnose_pressure_temperature_rh(atmos.rho_d, atmos.theta_m, atmos.q_v, rh_max=0.99)
            pres_host_end, temp_host_end = p_end, t_end
            step_natural_aerosols_column(
                aero=model.aerosols,
                rho_d=atmos.rho_d,
                dz_c=atmos.dz_c,
                surf_type=sfc.surf_type,
                sst_k=sfc.t_ocean_ml,
                u10_ms=u10_cell,
                f_seaice=f_seaice_cell,
                precip_rate=precip_tot,
                dt=dt,
                chl_sfc_mg_m3=chl_sfc,
                fire_bc_kg_m2s=fire_bc,
                fire_oc_kg_m2s=fire_oc,
                soa_oc_kg_m2s=soa_oc_cell,
                u_star_cell=u_star_cell,
                fire_intensity_kw_m=fire_ib,
                rh_3d=torch.clamp(rh_host_end, max=0.95),
                anthro_so4_kg_m2s=anthro_so4_cell,
                anthro_bc_kg_m2s=anthro_bc_cell,
                anthro_oc_kg_m2s=anthro_oc_cell,
                enable_natural_sources=_nat_aero,
                temp_3d=t_end,
                pres_3d=p_end,
                q_dust_3d=(atmos.q_dust if bool(cfg.enable_dust) else None),
                enable_mam4_aerosols=bool(getattr(cfg, "enable_mam4_aerosols", False)),
                water_flux=(flux_iso if bool(cfg.enable_aerosol_convective_transport) else None),
                rainout_flux=(flux_iso if bool(cfg.enable_aerosol_rainout) else None),
                use_ccn_loft=(not (bool(cfg.enable_aerosol_convective_transport) and flux_iso is not None)),
                dust_budget_kgm2s=dust_budget_cell,
                mu0=mu0, lai=sfc.bio.lai, f_snow=f_snow_cell,
                o3_vmr=(model.ozone.o3_vmr if model.ozone is not None else None),
            )
        # 8b-2. SNICAR Snow/Sea-Ice BC + Dust Albedo Darkening (Flanner et al., 2007, 2009)
        if bool(cfg.enable_snow_bc_darkening):
            from aoba.surface import step_snow_impurity_darkening

            bc_dep_c = model.aerosols.dep_bc_kgm2s if (model.aerosols is not None and getattr(model.aerosols, "dep_bc_kgm2s", None) is not None) else None
            step_snow_impurity_darkening(
                sfc_sub,
                bc_dep_kgm2s=_cell_to_sub(bc_dep_c, nc, n_sub) if bc_dep_c is not None else None,
                dust_dep_kgm2s=_cell_to_sub(f_dust_dep_cell, nc, n_sub) if f_dust_dep_cell is not None else None,
                snow_fall_kgm2s=snow_new_sub,
                dt=dt,
            )
        # 8b-7a. Prognostic 3D Mesospheric/Stratospheric NOx (Sprites + LNOx + N2O + Polar-Cap EPP) & NLC
        if bool(cfg.enable_red_sprites) or float(cfg.z_top) >= 68000.0:
            from aoba.mesosphere import init_prognostic_nox_state, step_prognostic_nox

            pres_host_nx, temp_host_nx = _get_host_pt_end()
            if model.meso_nox is None:
                model.meso_nox = init_prognostic_nox_state(pres_host_nx, n2o_ppmv=model.current_n2o_ppmv())
            lnox_nx = None
            if light_diag is not None:
                from aoba.lightning import LNOX_KG_N_PER_FLASH

                lnox_nx = light_diag.flash_tot_cell * LNOX_KG_N_PER_FLASH
            k_meso_nlc = model.rad_cache.get("_k_meso_nlc")
            if k_meso_nlc is None:
                zc_cpu = vgrid.zeta_c.detach().cpu()
                idx_nl = torch.nonzero(zc_cpu >= 58000.0, as_tuple=False)
                k_meso_nlc = max(int(idx_nl[0].item()) - 1, 0) if int(idx_nl.numel()) > 0 else 0
                model.rad_cache["_k_meso_nlc"] = k_meso_nlc
            sp_d = model.last_red_sprites
            step_prognostic_nox(
                nox=model.meso_nox,
                pres_c=pres_host_nx,
                temp_c=temp_host_nx,
                rho_d=atmos.rho_d,
                z_c=atmos.z_c,
                dz_c=atmos.dz_c,
                q_v=atmos.q_v,
                mu0=mu0,
                lat_cell=mesh.lat_cell,
                precip_cell=precip_tot,
                dt=dt,
                n2o_ppmv=model.current_n2o_ppmv(),
                lnox_cell_kgn_m2s=lnox_nx,
                sprite_nox_mol_m2s=(sp_d.sprite_nox_mol_m2s if sp_d is not None else None),
                sprite_z_init_km=(sp_d.z_init_km_cell if sp_d is not None else None),
                sprite_z_stop_km=(sp_d.z_stop_km_cell if sp_d is not None else None),
                solar_uv_scale=uv_j_o2_scale,
                k_meso_start=k_meso_nlc,
            )
        if str(cfg.o3_mode).strip().lower() == "prognostic":
            from aoba.ozone_chemistry import init_prognostic_ozone_state, step_prognostic_ozone

            pres_host_oz, temp_host_oz = _get_host_pt_end()
            if model.ozone is None:
                model.ozone = init_prognostic_ozone_state(pres_host_oz, atmos.rho_d, atmos.dz_c)
            lnox_prod_cell = None
            if light_diag is not None:
                from aoba.lightning import LNOX_KG_N_PER_FLASH

                lnox_prod_cell = light_diag.flash_tot_cell * LNOX_KG_N_PER_FLASH
            fire_c_cell = None
            if model.land_carbon is not None:
                if int(model.land_carbon.fire_c_kgc_m2s.shape[0]) == m_sub:
                    fire_c_cell = _sub_to_cell(model.land_carbon.fire_c_kgc_m2s, nc, n_sub)
                else:
                    fire_c_cell = model.land_carbon.fire_c_kgc_m2s
            if bool(cfg.enable_bvoc_soa) and model.aerosols is not None and getattr(model.aerosols, "emis_soa_kgm2s", None) is not None:
                # Biogenic VOC (isoprene/monoterpene) photochemical contribution to tropospheric O3 precursors
                bvoc_o3_eq = 0.50 * torch.clamp(model.aerosols.emis_soa_kgm2s, min=0.0)
                fire_c_cell = bvoc_o3_eq if fire_c_cell is None else (fire_c_cell + bvoc_o3_eq)
            step_prognostic_ozone(
                oz=model.ozone,
                pres_c=pres_host_oz,
                temp_c=temp_host_oz,
                rho_d=atmos.rho_d,
                dz_c=atmos.dz_c,
                q_v=atmos.q_v,
                mu0=mu0,
                surf_type=sfc.surf_type,
                lai_cell=sfc.bio.lai,
                f_snow_cell=f_snow_cell,
                f_seaice_cell=f_seaice_cell,
                dt=dt,
                n2o_ppmv=model.current_n2o_ppmv(),
                ch4_ppmv=model.current_ch4_ppmv(),
                ecl_ppbv=model.current_o3_ecl_ppbv(),
                lnox_cell_kgn_m2s=lnox_prod_cell,
                fire_c_cell_kgc_m2s=fire_c_cell,
                uv_j_o2_scale=uv_j_o2_scale,
                volc_sad_um2_cm3=volc_sad_3d,
                nox_vmr_3d=(model.meso_nox.q_nox if model.meso_nox is not None else None),
                z_c=(atmos.z_c if float(cfg.z_top) >= 68000.0 else None),
                lat_cell=mesh.lat_cell,
            )
        # 8b-8. Stable Water Isotopes (H2^18O, HDO) Fractionation & Ice-Core Archiving
        if bool(cfg.enable_water_isotopes):
            from aoba.water_isotopes import ocean_surface_humidity, step_water_isotopes

            assert model.water_isotopes is not None
            pres_host_iso, temp_host_iso = _get_host_pt_end()
            rh_sfc_iso = (
                torch.clamp(rh_host_end[0], 0.15, 0.99)
                if rh_host_end is not None
                else torch.clamp(
                    atmos.q_v[0] / torch.clamp(qsat_mixed(temp_host_iso[0], pres_host_iso[0])[0], min=1.0e-7),
                    0.15,
                    0.99,
                )
            )
            step_water_isotopes(
                iso=model.water_isotopes,
                q_n=atmos.q_n,
                temp_c=temp_host_iso,
                rho_d=atmos.rho_d,
                dz_c=atmos.dz_c,
                surf_type=sfc.surf_type,
                t_sfc=t_rad_cell,
                evap_cell=evap_cell,
                rain_cell=rain_new,
                snow_cell=snow_new,
                dt=dt,
                rh_sfc=rh_sfc_iso,
                u10_cell=u10_cell,
                lai_cell=sfc.bio.lai,
                qn_old=qn_pre_iso,
                h_ocn=ocean_surface_humidity(
                    atmos.q_v[0], sfc.t_ocean_ml, pres_host_iso[0], atmos.rho_d[0], atmos.dz_c[0]
                ),
                mix_m=mix_iso,
                water_flux=flux_iso,
                land_water=land_iso,
                h_land=ocean_surface_humidity(
                    atmos.q_v[0], t_rad_cell, pres_host_iso[0], atmos.rho_d[0], atmos.dz_c[0], activity=1.0
                ),
                inland_water=inland_iso,
                h_lake=(
                    ocean_surface_humidity(
                        atmos.q_v[0], inland_iso[3], pres_host_iso[0], atmos.rho_d[0], atmos.dz_c[0], activity=1.0
                    )
                    if inland_iso is not None else None
                ),
                downstream_idx=downstream_iso,
                dq_chem=dq_chem_iso,
                t_ocean=sfc.t_ocean_ml,
                q_p_old=qp_pre_iso,
                q_p_new=atmos.q_p,
            )

    # 8b-3. Silicate Weathering Thermostat -> Ocean BGC & Prognostic CO2 (shared across Super-Graph & eager)
    alk_weath_cell = None
    if bool(cfg.enable_silicate_weathering):
        from aoba.planetary_geochem import init_weathering_state, step_silicate_weathering

        if model.weathering is None:
            model.weathering = init_weathering_state(model.current_co2_ppmv(), cfg.volcanic_co2_pgc_yr)
        runoff_liq_w = torch.clamp(_sub_to_cell(sfc_diag_sub.runoff_total - sfc_diag_sub.runoff_ice, nc, n_sub), min=0.0)
        step_silicate_weathering(
            ws=model.weathering,
            area_cell=mesh.area_cell,
            surf_type=sfc.surf_type,
            t_sfc_k=t_air,
            runoff_liq_kgm2s=runoff_liq_w,
            f_snow_land=f_snow_cell,
            dt=dt,
            volcanic_co2_pgc_yr=cfg.volcanic_co2_pgc_yr,
            accel_factor=cfg.weathering_accel_factor,
            co2_ppmv_override=model.current_co2_ppmv() if str(cfg.co2_mode).strip().lower() == "prognostic" else None,
        )
        alk_weath_cell = model.weathering.alk_flux_mol_m2s
    # 8b-4. Land-River-Atmosphere-Ocean BGC Nutrient Coupling
    if (
        (
            bool(cfg.enable_bgc_fe_lnox_coupling)
            or alk_weath_cell is not None
            or bool(cfg.enable_river_routing)
            or _has_ant_ndep_cg
        )
        and model.ogcm is not None
        and model.ogcm.bgc is not None
    ):
        from aoba.ocean_bgc import apply_atmospheric_bgc_deposition

        du_bgc = f_dust_dep_cell if bool(cfg.enable_bgc_fe_lnox_coupling) else None
        bc_bgc = (
            model.aerosols.dep_bc_kgm2s
            if (bool(cfg.enable_bgc_fe_lnox_coupling) and model.aerosols is not None and getattr(model.aerosols, "dep_bc_kgm2s", None) is not None)
            else None
        )
        ln_bgc = (light_diag.n_dep_lnox_cell if light_diag is not None else None) if bool(cfg.enable_bgc_fe_lnox_coupling) else None
        if _has_ant_ndep_cg:
            if _ndep_ant_c_cg is None:
                from aoba.anthro_aerosols import eval_anthro_ndep_flux, init_anthro_aerosol_inventory

                if model.anthro_aerosols is None:
                    model.anthro_aerosols = init_anthro_aerosol_inventory(
                        mesh=mesh,
                        scenario=str(cfg.anthro_aerosol_scenario),
                        custom_path=str(cfg.anthro_aerosol_path),
                        device=atmos.q_n.device,
                        dtype=atmos.q_n.dtype,
                    )
                _ndep_ant_c_cg = eval_anthro_ndep_flux(
                    model.anthro_aerosols,
                    decimal_year=model.calendar.decimal_year_at(model.sim_time_sec),
                    device=atmos.q_n.device,
                    dtype=atmos.q_n.dtype,
                )
            ln_bgc = (_ndep_ant_c_cg + ln_bgc) if ln_bgc is not None else _ndep_ant_c_cg
        fire_n_bgc = None
        if bool(cfg.enable_bgc_fe_lnox_coupling) and model.land_carbon is not None and getattr(model.land_carbon, "n_fire_kgn_m2s", None) is not None:
            nf_raw = model.land_carbon.n_fire_kgn_m2s
            nf_cell = _sub_to_cell(nf_raw, nc, n_sub) if int(nf_raw.shape[0]) == m_sub else nf_raw
            a_tot_n = torch.clamp(mesh.area_cell.sum(), min=1.0)
            nf_glob = (torch.clamp(nf_cell, min=0.0) * mesh.area_cell).sum() / a_tot_n
            fire_n_bgc = 0.50 * torch.clamp(nf_cell, min=0.0) + 0.50 * nf_glob
        riv_n_bgc = riv_c_bgc = riv_fe_bgc = None
        alk_bgc = alk_weath_cell
        if bool(cfg.enable_river_routing) and model.river is not None:
            from aoba.river_routing import step_river_solute_routing

            n_leach_c = c_exp_c = None
            if model.land_carbon is not None:
                if getattr(model.land_carbon, "n_leach_kgn_m2s", None) is not None:
                    nl_r = model.land_carbon.n_leach_kgn_m2s
                    n_leach_c = _sub_to_cell(nl_r, nc, n_sub) if int(nl_r.shape[0]) == m_sub else nl_r
                if getattr(model.land_carbon, "c_leach_kgc_m2s", None) is not None:
                    cl_r = model.land_carbon.c_leach_kgc_m2s
                    c_exp_c = _sub_to_cell(cl_r, nc, n_sub) if int(cl_r.shape[0]) == m_sub else cl_r
                else:
                    rh_r = model.land_carbon.rh_kgc_m2s
                    rh_c = _sub_to_cell(rh_r, nc, n_sub) if int(rh_r.shape[0]) == m_sub else rh_r
                    c_exp_c = 0.02 * torch.clamp(rh_c, min=0.0)
            if alk_weath_cell is not None:
                alk_src_riv = alk_weath_cell
            elif bool(cfg.enable_silicate_weathering):
                runoff_liq_alk = torch.clamp(_sub_to_cell(sfc_diag_sub.runoff_total - sfc_diag_sub.runoff_ice, nc, n_sub), min=0.0)
                alk_src_riv = runoff_liq_alk * 1.0e-3
            else:
                alk_src_riv = None
            riv_n_bgc, riv_c_bgc, alk_bgc, riv_fe_bgc = step_river_solute_routing(
                model.river,
                mesh.area_cell,
                dt,
                n_leach_kgn_m2s=n_leach_c,
                c_export_kgc_m2s=c_exp_c,
                alk_src_mol_m2s=alk_src_riv,
                t_sfc_k=t_air,
                lake_state=model.lakes if bool(cfg.enable_dynamic_lakes) else None,
            )
        dep_stride = max(int(cfg.ocean_stride), 1)
        dep_dt = dt
        if dep_stride > 1:
            dep_acc = model.rad_cache.get("_bgc_dep_acc")
            if dep_acc is None:
                dep_acc = {"n": 0}
                model.rad_cache["_bgc_dep_acc"] = dep_acc
            cur_dn = int(dep_acc["n"]) + 1
            dep_acc["n"] = cur_dn
            _dep_pairs = (
                ("du", du_bgc), ("bc", bc_bgc), ("ln", ln_bgc), ("fn", fire_n_bgc),
                ("rn", riv_n_bgc), ("rc", riv_c_bgc), ("rfe", riv_fe_bgc), ("alk", alk_bgc),
            )
            if cur_dn == 1:
                for _dk, _dv in _dep_pairs:
                    if _dv is not None:
                        dep_acc[_dk] = _dv.clone()
            else:
                _d_dsts: list[torch.Tensor] = []
                _d_srcs: list[torch.Tensor] = []
                for _dk, _dv in _dep_pairs:
                    if _dv is not None:
                        prev_d = dep_acc.get(_dk)
                        if isinstance(prev_d, torch.Tensor):
                            _d_dsts.append(prev_d)
                            _d_srcs.append(_dv)
                        else:
                            dep_acc[_dk] = _dv.clone()
                if len(_d_dsts) >= 2:
                    torch._foreach_add_(_d_dsts, _d_srcs)
                elif len(_d_dsts) == 1:
                    _d_dsts[0].add_(_d_srcs[0])
            if cur_dn < dep_stride:
                du_bgc = bc_bgc = ln_bgc = fire_n_bgc = riv_n_bgc = riv_c_bgc = riv_fe_bgc = alk_bgc = None
                dep_dt = 0.0
            else:
                inv_dn = 1.0 / float(cur_dn)
                dep_dt = dt * float(cur_dn)
                _dn_keys: list[str] = []
                _dn_vals: list[torch.Tensor] = []
                for _dk in ("du", "bc", "ln", "fn", "rn", "rc", "rfe", "alk"):
                    dv_acc = dep_acc.pop(_dk, None)
                    if isinstance(dv_acc, torch.Tensor):
                        _dn_keys.append(_dk)
                        _dn_vals.append(dv_acc)
                _dn_scaled = torch._foreach_mul(_dn_vals, inv_dn) if _dn_vals else []
                _dn_map = dict(zip(_dn_keys, _dn_scaled))
                du_bgc = _dn_map.get("du")
                bc_bgc = _dn_map.get("bc")
                ln_bgc = _dn_map.get("ln")
                fire_n_bgc = _dn_map.get("fn")
                riv_n_bgc = _dn_map.get("rn")
                riv_c_bgc = _dn_map.get("rc")
                riv_fe_bgc = _dn_map.get("rfe")
                alk_bgc = _dn_map.get("alk")
                dep_acc["n"] = 0
        if dep_dt > 0.0:
            with _device_ctx(model.ogcm.temp.device):
                if has_indep_ocn:
                    from aoba.ocean_coupler import (
                        atm_to_ocn_conservative_flux,
                        atm_to_ocn_conservative_flux_batch,
                        atm_to_ocn_intensive_batch,
                    )

                    _dep_int: list[torch.Tensor] = []
                    _dep_names: list[str] = []
                    for _nm, _val in (("du", du_bgc), ("bc", bc_bgc), ("ln", ln_bgc), ("fire", fire_n_bgc)):
                        if _val is not None:
                            _dep_names.append(_nm)
                            _dep_int.append(_val)
                    if _dep_int:
                        _mapped_int = atm_to_ocn_intensive_batch(model.ocn_coupler, torch.stack(_dep_int, dim=0)).unbind(dim=0)
                        _dmap = dict(zip(_dep_names, _mapped_int))
                        du_bgc = _dmap.get("du", du_bgc)
                        bc_bgc = _dmap.get("bc", bc_bgc)
                        ln_bgc = _dmap.get("ln", ln_bgc)
                        fire_n_bgc = _dmap.get("fire", fire_n_bgc)

                    _alk_ocn_only = bool(cfg.enable_river_routing) and model.river is not None
                    _riv_list: list[torch.Tensor] = []
                    _riv_names: list[str] = []
                    for _nm, _val in (("rn", riv_n_bgc), ("rc", riv_c_bgc), ("rf", riv_fe_bgc)):
                        if _val is not None:
                            _riv_names.append(_nm)
                            _riv_list.append(_val)
                    if alk_bgc is not None and _alk_ocn_only:
                        _riv_names.append("alk")
                        _riv_list.append(alk_bgc)
                    if _riv_list:
                        _mapped_riv = atm_to_ocn_conservative_flux_batch(
                            model.ocn_coupler,
                            torch.stack(_riv_list, dim=0),
                            ocean_only_source=True,
                            non_negative=True,
                        ).unbind(dim=0)
                        _rmap = dict(zip(_riv_names, _mapped_riv))
                        riv_n_bgc = _rmap.get("rn", riv_n_bgc)
                        riv_c_bgc = _rmap.get("rc", riv_c_bgc)
                        riv_fe_bgc = _rmap.get("rf", riv_fe_bgc)
                        if "alk" in _rmap:
                            alk_bgc = _rmap["alk"]
                    if alk_bgc is not None and not _alk_ocn_only:
                        alk_bgc = atm_to_ocn_conservative_flux(
                            model.ocn_coupler, alk_bgc, ocean_only_source=False, non_negative=True
                        )
                elif alk_bgc is not None and not (bool(cfg.enable_river_routing) and model.river is not None):
                    w0 = model.ogcm.wet_c[0].to(alk_bgc.dtype)
                    a_ocn_sum = torch.clamp((mesh.area_cell * w0).sum(), min=1.0)
                    alk_tot = (alk_bgc * mesh.area_cell).sum()
                    alk_bgc = (alk_tot / a_ocn_sum) * w0
                apply_atmospheric_bgc_deposition(
                    model.ogcm.bgc, model.ogcm, du_bgc, ln_bgc, alk_bgc, dep_dt,
                    bc_dep_kgm2s=bc_bgc, fire_n_dep_kgn_m2s=fire_n_bgc,
                    river_n_kgn_m2s=riv_n_bgc, river_c_kgc_m2s=riv_c_bgc, river_fe_mol_m2s=riv_fe_bgc,
                    balance_caco3_burial=not bool(cfg.enable_silicate_weathering),
                    area_cell=(model.ocn_mesh if has_indep_ocn else mesh).area_cell,
                )
                if bool(getattr(cfg, "enable_marine_fish", False)) and model.ogcm.bgc is not None:
                    from aoba.marine_fish import (
                        build_map_free_eez_map,
                        init_marine_fish_state,
                        sink_fish_fecal_pellets_column,
                        step_marine_fish_and_fisheries,
                    )

                    _ocn_mf = model.ocn_mesh if has_indep_ocn else mesh
                    _bgc_mf = model.ogcm.bgc
                    _wet0_mf = model.ogcm.wet_c[0]
                    if model.marine_fish is None:
                        _eez_mf = None
                        if bool(getattr(cfg, "enable_hesm_fisheries", False)) and bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None:
                            _eez_mf = build_map_free_eez_map(
                                _ocn_mf.lat_cell, _ocn_mf.lon_cell, _wet0_mf,
                                mesh.lat_cell, mesh.lon_cell, model.socioecon.nation_id,
                            )
                        model.marine_fish = init_marine_fish_state(
                            _ocn_mf.n_cells, _wet0_mf, device=model.ogcm.temp.device, dtype=model.ogcm.temp.dtype, eez_nation_id=_eez_mf,
                        )
                    _o2_pel = _bgc_mf.o2[0] if _bgc_mf.o2 is not None else torch.full_like(model.ogcm.temp[0], 220.0)
                    _o2_bot = _bgc_mf.o2[-1] if _bgc_mf.o2 is not None else torch.full_like(model.ogcm.temp[0], 170.0)
                    _fe_mf = _bgc_mf.fe_sfc if _bgc_mf.fe_sfc is not None else torch.full_like(model.ogcm.temp[0], 0.5)
                    _depth_mf = (model.ogcm.h_c * model.ogcm.wet_c.to(model.ogcm.h_c.dtype)).sum(dim=0)
                    _det_rain_c = (_bgc_mf.epc100 * 1000.0) * 0.25
                    _det_rain_n = _det_rain_c / 6.625
                    _msy_k = None
                    _sub_k = None
                    _morat_mf = False
                    _nn_mf = None
                    if bool(getattr(cfg, "enable_hesm_fisheries", False)) and bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None and model.socioecon.n_nations > 0:
                        _msy_k = torch.tensor(model.socioecon.levers.fishery_msy_reg_strength, device=model.ogcm.temp.device, dtype=model.ogcm.temp.dtype)
                        _sub_k = torch.tensor(model.socioecon.levers.fishery_subsidy_rate, device=model.ogcm.temp.device, dtype=model.ogcm.temp.dtype)
                        _morat_mf = bool(getattr(model.socioecon, "high_seas_moratorium_active", False))
                        _nn_mf = int(model.socioecon.n_nations)
                    _mf_out = step_marine_fish_and_fisheries(
                        model.marine_fish,
                        wet_sfc=_wet0_mf,
                        t_pel_k=model.ogcm.temp[0],
                        t_bot_k=model.ogcm.temp[-1],
                        o2_pel_mmol_m3=_o2_pel,
                        o2_bot_mmol_m3=_o2_bot,
                        sal_pel_psu=model.ogcm.sal[0],
                        sal_bot_psu=model.ogcm.sal[-1],
                        npp_int_molc_m2s=torch.clamp(_bgc_mf.intpp, min=0.0),
                        det_rain_c_mol_m2s=torch.clamp(_det_rain_c * 1.0e-3, min=0.0),
                        det_rain_n_mol_m2s=torch.clamp(_det_rain_n * 1.0e-3, min=0.0),
                        fe_sfc_nm=_fe_mf,
                        depth_m=_depth_mf,
                        dt=dep_dt,
                        enable_fisheries=bool(getattr(cfg, "enable_hesm_fisheries", False)),
                        nation_msy_reg=_msy_k,
                        nation_subsidy=_sub_k,
                        high_seas_moratorium_active=_morat_mf,
                        cell_area_m2=_ocn_mf.area_cell,
                        n_nations=_nn_mf,
                    )
                    _pel_rc, _pel_rn, _ = sink_fish_fecal_pellets_column(
                        _mf_out["pellet_c_mol_m2s"], _mf_out["pellet_n_mol_m2s"],
                        model.ogcm.h_c, model.ogcm.wet_c.to(model.ogcm.h_c.dtype), model.ogcm.temp, dep_dt,
                    )
                    _bgc_mf.dic, _bgc_mf.dic_comp = _kahan_add(_bgc_mf.dic, _pel_rc * 1000.0, _bgc_mf.dic_comp)
                    _bgc_mf.no3, _bgc_mf.no3_comp = _kahan_add(_bgc_mf.no3, _pel_rn * 1000.0, _bgc_mf.no3_comp)
                    _bgc_mf.alk, _bgc_mf.alk_comp = _kahan_add(_bgc_mf.alk, -_pel_rn * 1000.0, _bgc_mf.alk_comp)
                    if "catch_by_nation_kgc_yr" in _mf_out:
                        model.rad_cache["_fish_catch_by_nation_kgc_yr"] = _mf_out["catch_by_nation_kgc_yr"]
    # 8b-5. Prognostic Natural CH4 & N2O Cycles
    if bool(cfg.enable_prognostic_ch4_n2o):
        from aoba.trace_gas_cycle import init_trace_gas_cycle_state, step_trace_gas_cycle

        if model.trace_gas is None:
            model.trace_gas = init_trace_gas_cycle_state(cfg.ch4_ppmv, cfg.n2o_ppmv)
        _tg_steps_per_day = max(int(round(C.SECONDS_PER_DAY / dt)), 1)
        if (clim_sub.day_steps >= _tg_steps_per_day) or (model.step_count == 0):
            _tg_dt = dt if model.step_count == 0 else (dt * float(clim_sub.day_steps))
            mean_tco_now = (
                float(((model.ozone.tco_du * mesh.area_cell).sum() / torch.clamp(mesh.area_cell.sum(), min=1.0)).item())
                if model.ozone is not None
                else 300.0
            )
            ocn_m_tg = model.ocn_mesh if has_indep_ocn else mesh
            _se_ch4 = (
                float(model.socioecon.emis_ch4_glob_tgyr)
                if (bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None)
                else 0.0
            )
            _se_n2o = (
                float(model.socioecon.emis_n2o_glob_tgn_yr)
                if (bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None)
                else 0.0
            )
            step_trace_gas_cycle(
                tg=model.trace_gas, area_cell=mesh.area_cell, surf_type=sfc.surf_type,
                t_sfc_k=t_air, w_liq_soil_top=sfc_sub.w_liq_soil[0], dt=_tg_dt,
                rh_kgc_m2s=model.land_carbon.rh_kgc_m2s if model.land_carbon is not None else None,
                fire_c_kgc_m2s=model.land_carbon.fire_c_kgc_m2s if model.land_carbon is not None else None,
                n_denit_kgn_m2s=getattr(model.land_carbon, "n_denit_kgn_m2s", None) if model.land_carbon is not None else None,
                ocean_epc100_molc_m2s=model.ogcm.bgc.epc100 if (model.ogcm is not None and model.ogcm.bgc is not None) else None,
                ocean_denit_moln_m2s=getattr(model.ogcm.bgc, "denit_moln_m2s", None) if (model.ogcm is not None and model.ogcm.bgc is not None) else None,
                ocean_n2o_moln_m2s=getattr(model.ogcm.bgc, "n2o_ocn_moln_m2s", None) if (model.ogcm is not None and model.ogcm.bgc is not None and bool(getattr(cfg, "enable_marine_microbial_loop", False))) else None,
                ocean_area_cell=ocn_m_tg.area_cell if ocn_m_tg is not None else None,
                f_wetland_sub=model.maml_land.f_wetland if (bool(cfg.enable_maml_wetlands_lakes) and model.maml_land is not None) else None,
                f_org_soil_top=sfc_sub.f_org_soil[0] if getattr(sfc_sub, "f_org_soil", None) is not None and sfc_sub.f_org_soil is not None else None,
                soil_sand_top=sfc_sub.soil_sand[0] if sfc_sub.soil_sand is not None else None,
                soil_clay_top=sfc_sub.soil_clay[0] if sfc_sub.soil_clay is not None else None,
                mean_tco_du=mean_tco_now,
                anthro_ch4_tgyr=_se_ch4,
                anthro_n2o_tgn_yr=_se_n2o,
            )
    # 8b-7. Emissions-Driven Interactive Prognostic Atmospheric CO2 (runs on EVERY step including Super-Graph 4)
    if str(cfg.co2_mode).strip().lower() == "prognostic":
        from aoba.prognostic_co2 import init_prognostic_co2_state, load_co2_emissions_csv, step_prognostic_co2

        if model.prognostic_co2 is None:
            model.prognostic_co2 = init_prognostic_co2_state(
                co2_ppmv_init=cfg.co2_ppmv,
                nz=nz,
                n_cells=nc,
                enable_3d=bool(cfg.enable_co2_3d_transport),
                device=atmos.rho_d.device,
                dtype=atmos.rho_d.dtype,
            )
        _anthro_rate = float(cfg.co2_anthro_pgc_yr)
        if str(cfg.co2_emissions_csv_path or "").strip():
            if model.co2_emissions_series is None:
                model.co2_emissions_series = load_co2_emissions_csv(cfg.co2_emissions_csv_path)
            _anthro_rate = model.co2_emissions_series.evaluate(model.calendar.decimal_year_at(model.sim_time_sec))
        ocn_m_c = model.ocn_mesh if has_indep_ocn else mesh
        fg_ocn_c = model.ogcm.bgc.fgco2 if (model.ogcm is not None and model.ogcm.bgc is not None) else None
        fg_host_c = None
        if fg_ocn_c is not None and has_indep_ocn and model.ocn_coupler is not None:
            from aoba.ocean_coupler import ocn_to_atm_mean

            z_fg_fb = torch.zeros((nc,), device=atmos.rho_d.device, dtype=fg_ocn_c.dtype)
            fg_host_c = ocn_to_atm_mean(model.ocn_coupler, fg_ocn_c, fallback_atm=z_fg_fb)
        weath_sink = float(model.weathering.weath_co2_pgc_yr) if (bool(cfg.enable_silicate_weathering) and model.weathering is not None) else 0.0
        volc_src = float(cfg.volcanic_co2_pgc_yr) if bool(cfg.enable_silicate_weathering) else 0.0
        ch4_co2_src = float(getattr(model.trace_gas, "ch4_net_co2_pgc_yr", 0.0)) if (bool(cfg.enable_prognostic_ch4_n2o) and model.trace_gas is not None) else 0.0
        _se_co2_flux = None
        if bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None:
            _anthro_rate = float(model.socioecon.emis_co2_glob_pgc_yr)
            _se_co2_flux = model.socioecon.emis_co2_cell_kgc_m2s
        step_prognostic_co2(
            state=model.prognostic_co2,
            area_cell=mesh.area_cell,
            dt=dt,
            land_nbp_kgc_m2s=model.land_carbon.nbp_kgc_m2s if model.land_carbon is not None else None,
            ocean_fgco2_molc_m2s=fg_ocn_c,
            ocean_area_cell=ocn_m_c.area_cell if ocn_m_c is not None else None,
            ocean_fgco2_host_molc_m2s=fg_host_c,
            anthro_pgc_yr=_anthro_rate,
            volcanic_pgc_yr=volc_src,
            weathering_pgc_yr=weath_sink,
            ch4_net_co2_pgc_yr=ch4_co2_src,
            river_outgas_kgc_m2s=(getattr(model.river, "outgas_c_kgc_m2s", None) if model.river is not None else None),
            anthro_flux_cell_kgc_m2s=_se_co2_flux,
            rho_d=atmos.rho_d,
            dz_c=atmos.dz_c,
            lat_cell=mesh.lat_cell,
            surf_type=sfc.surf_type,
            sync_scalars=(atmos.rho_d.device.type == "cpu") or (((model.step_count + 1) % max(cfg.rad_stride, 1)) == 0),
        )
    _update_monthly_koppen_accum(model, t_air, precip_tot, dt)

    steps_per_day = max(int(round(C.SECONDS_PER_DAY / dt)), 1)
    if clim_sub.day_steps >= steps_per_day:
        # Apply daily Smith/Scott EEO enzyme acclimation in ONE vectorized batch using exact local solar-noon snapshots
        noon_buf = getattr(clim_sub, "_noon_buf", None)
        noon_seen = getattr(clim_sub, "_noon_seen", None)
        if noon_buf is not None and noon_seen is not None:
            update_daily_acclimation_smith(
                bio=sfc_sub.bio,
                midday_vis_beam=noon_buf[0],
                midday_vis_diff=noon_buf[1],
                midday_mu0=noon_buf[2],
                midday_temp=noon_buf[3],
                midday_vpd=noon_buf[4],
                night_temp=noon_buf[5],
                pres_sfc=noon_buf[6],
                co2_ppmv=model.current_co2_ppmv(),
                lai_exposed=noon_buf[7],
                is_vegetated_land=(sfc_sub.surf_type == SURF_LAND),
                active_mask=noon_seen,
            )
            noon_seen.zero_()
        ws_beta_sub = compute_optimal_soil_water_beta(sfc_sub.w_root, sfc_sub.bio)
        daily_t_mean_sub = clim_sub.day_temp_sum / float(clim_sub.day_steps)
        daily_t_min_sub = torch.where(clim_sub.day_t_min < 399.0, clim_sub.day_t_min, daily_t_mean_sub)
        update_daily_lai_root_height(
            bio=sfc_sub.bio,
            daily_precip_mm=clim_sub.day_precip_mm,
            daily_pet_mm=torch.clamp(clim_sub.day_pet_mm, min=0.05),
            daily_ppfd_mol_m2=clim_sub.day_ppfd_mol,
            daily_temp_k=daily_t_mean_sub,
            daily_vpd_pa=clim_sub.day_vpd_sum / float(clim_sub.day_steps),
            pres_sfc=pres_sfc_post_sub,
            co2_ppmv=model.current_co2_ppmv(),
            water_stress_beta=ws_beta_sub,
            is_vegetated_land=(sfc_sub.surf_type == SURF_LAND),
            daily_t_min_k=daily_t_min_sub,
            f_crop=model.maml_land.f_crop if ((bool(cfg.enable_lulcc) or _se_lulcc) and model.maml_land is not None) else None,
            f_pasture=model.maml_land.f_pasture if ((bool(cfg.enable_lulcc) or _se_lulcc) and model.maml_land is not None) else None,
        )
        clim_sub.day_precip_mm.zero_()
        clim_sub.day_pet_mm.zero_()
        clim_sub.day_ppfd_mol.zero_()
        clim_sub.day_temp_sum.zero_()
        clim_sub.day_vpd_sum.zero_()
        clim_sub.day_t_min.fill_(400.0)
        clim_sub.day_steps = 0

    if sync_host_surface:
        _sync_host_surface_from_subgrid(sfc, sfc_sub, nc, n_sub)

    # Peripheral lateral relaxation sponge for AOBA-ARM urban_island (prevents periodic wrap-around self-heating)
    if (
        bool(getattr(mesh, "is_planar", False))
        and str(getattr(cfg, "planar_surface", "ocean")).strip().lower() == "urban_island"
        and float(getattr(cfg, "planar_urban_sponge_km", 0.0)) > 0.0
    ):
        _w_lat = getattr(model, "_urban_sponge_w", None)
        if _w_lat is None or _w_lat.shape[-1] != nc or _w_lat.device != atmos.theta_m.device:
            _px_s = getattr(mesh, "planar_x_m", None)
            _py_s = getattr(mesh, "planar_y_m", None)
            if _px_s is not None and _py_s is not None:
                _r_s = torch.hypot(_px_s, _py_s).to(device=atmos.theta_m.device, dtype=atmos.theta_m.dtype)
                _oh_s = getattr(mesh, "planar_outer_hex_m", None)
                _r_out_s = float(torch.hypot(_oh_s[:, 0], _oh_s[:, 1]).mean().item()) if _oh_s is not None else float(_r_s.max().item())
                _l_sp = float(getattr(cfg, "planar_urban_sponge_km", 15.0)) * 1000.0
                _w_lat = torch.pow(torch.clamp((_r_s - (_r_out_s - _l_sp)) / max(_l_sp, 1.0), 0.0, 1.0), 2.0).unsqueeze(0)
                model._urban_sponge_w = _w_lat
        if _w_lat is not None:
            _w_sum = torch.clamp(_w_lat.sum(), min=1.0e-6)
            _k_lat = -math.expm1(-float(dt) / 1800.0)
            _th_ring = (atmos.theta_m * _w_lat).sum(dim=-1, keepdim=True) / _w_sum
            _qn_ring = (atmos.q_n * _w_lat).sum(dim=-1, keepdim=True) / _w_sum
            atmos.theta_m = atmos.theta_m + (_k_lat * _w_lat) * (_th_ring - atmos.theta_m)
            atmos.q_n = torch.clamp(atmos.q_n + (_k_lat * _w_lat) * (_qn_ring - atmos.q_n), min=0.0)
            atmos.q_v = torch.clamp(atmos.q_n - atmos.q_c - atmos.q_i, min=0.0)

    model.sim_time_sec += dt
    model.step_count += 1

    # Dynamic / EMA-accelerated 2D SIA continental ice sheet & conservative vertical coordinate update
    if model.icesheet is not None and sfc_diag_sub.smb_ice_flux is not None:
        model.icesheet.smb_year_accum_kgm2 = model.icesheet.smb_year_accum_kgm2 + _sub_to_cell(sfc_diag_sub.smb_ice_flux, nc, n_sub) * dt
        model.icesheet.year_elapsed_sec += dt
        if model.icesheet.year_elapsed_sec >= C.DAYS_PER_YEAR * C.SECONDS_PER_DAY - 0.5 * dt:
            _apply_dynamic_icesheet_update(model)
            _sync_host_surface_from_subgrid(sfc, sfc_sub, nc, n_sub)

    # Endogenous Socioeconomics & Myopic Local-Gemma Governance (AOBA HESM)
    if bool(getattr(cfg, "enable_socioecon", False)) and model.socioecon is not None:
        from aoba.llm_governance import make_governance_callback
        from aoba.socioecon import accumulate_socioecon_step, step_socioecon_annual

        _pm25_sfc = None
        if model.aerosols is not None:
            _ae = model.aerosols
            _pm_mix = _ae.q_so4[0] + _ae.q_bc[0] + _ae.q_oc[0] + 0.10 * _ae.q_ss[0]
            if getattr(atmos, "q_dust_fine", None) is not None and atmos.q_dust_fine is not None:
                _pm_mix = _pm_mix + atmos.q_dust_fine[0]
            elif getattr(atmos, "q_dust", None) is not None and atmos.q_dust is not None:
                _pm_mix = _pm_mix + 0.35 * atmos.q_dust[0]
            _pm25_sfc = torch.clamp(atmos.rho_d[0] * _pm_mix * 1.0e9, min=0.0, max=500.0)
        elif getattr(atmos, "q_dust_fine", None) is not None and atmos.q_dust_fine is not None:
            _pm25_sfc = torch.clamp(atmos.rho_d[0] * atmos.q_dust_fine[0] * 1.0e9, min=0.0, max=500.0)
        _sw_dn_se = (
            model.rad_cache["sw1_dir"] + model.rad_cache["sw1_dif"]
            + model.rad_cache["sw2_dir"] + model.rad_cache["sw2_dif"]
            if ("sw1_dir" in model.rad_cache and "sw2_dif" in model.rad_cache)
            else None
        )
        accumulate_socioecon_step(
            model.socioecon,
            t_air_k=t_air,
            pres_sfc_pa=_sub_to_cell(pres_sfc_post_sub, nc, n_sub),
            qv_sfc=atmos.q_v[0],
            precip_rate_kgm2s=precip_tot,
            dt=dt,
            gpp_cell_umol=gpp_cell,
            w_root_cell=sfc.w_root,
            s_root_cap_cell=sfc.bio.s_root_cap,
            river_discharge_m3s=(model.river.discharge_m3s if model.river is not None else None),
            wind_sfc_ms=u10_cell,
            co2_ppmv=model.current_co2_ppmv(),
            ch4_ppbv=(float(model.trace_gas.ch4_ppmv) * 1000.0 if model.trace_gas is not None else 791.0),
            n2o_ppbv=(float(model.trace_gas.n2o_ppmv) * 1000.0 if model.trace_gas is not None else 275.0),
            net_toa_cell=(asr - olr),
            pm25_sfc_ugm3=_pm25_sfc,
            evap_rate_kgm2s=_sub_to_cell(sfc_diag_sub.evap, nc, n_sub),
            w_aquifer_mm=sfc.w_aquifer_mm,
            river_storage_kg=(model.river.storage_kg if model.river is not None else None),
            sw_sfc_down_wm2=_sw_dn_se,
        )
        _se_elapsed = float(model.socioecon.governance_meta.get("_year_elapsed_sec", 0.0)) + dt
        model.socioecon.governance_meta["_year_elapsed_sec"] = _se_elapsed
        _yr_len_s = 365.0 * C.SECONDS_PER_DAY
        if _se_elapsed >= _yr_len_s - 0.5 * dt:
            model.socioecon.governance_meta["_year_elapsed_sec"] = 0.0
            _gov_cb = model.socioecon.governance_meta.get("_cached_gov_cb")
            if _gov_cb is None:
                _gov_cb = make_governance_callback(cfg, device=str(mesh.area_cell.device))
                model.socioecon.governance_meta["_cached_gov_cb"] = _gov_cb
            step_socioecon_annual(
                model.socioecon,
                mesh,
                cfg,
                dt_yr=_se_elapsed / (C.DAYS_PER_YEAR * C.SECONDS_PER_DAY),
                f_lake_cell=(model.lakes.f_lake if model.lakes is not None else None),
                governance_callback=_gov_cb,
                enable_hesm_fisheries=bool(getattr(cfg, "enable_hesm_fisheries", False)),
                enable_hesm_livestock=bool(getattr(cfg, "enable_hesm_livestock", False)),
                enable_bilateral_trade_minerals=bool(getattr(cfg, "enable_bilateral_trade_minerals", False)),
                enable_deep_groundwater_dams=bool(getattr(cfg, "enable_deep_groundwater_dams", False)),
                fish_catch_by_nation_kgc_yr=model.rad_cache.get("_fish_catch_by_nation_kgc_yr"),
                dam_hydro_cap_factor_cell=(getattr(model.river, "hydro_cap_factor", None) if model.river is not None else None),
                gw_pumping_cost_mult_cell=(getattr(model.river, "pumping_cost_mult", None) if model.river is not None else None),
                transboundary_water_summary=model.rad_cache.get("_tb_water_summary"),
            )

    if not compute_diagnostics:
        if accum_diag_gpu is not None:
            area = mesh.area_cell
            area_tot = area.sum()
            land_mask = (sfc.surf_type == SURF_LAND).to(area.dtype)
            land_area = torch.clamp((area * land_mask).sum(), min=1.0)
            lai_cell = sfc.bio.lai if sync_host_surface else _sub_to_cell(sfc_sub.bio.lai, nc, n_sub)
            diag_gpu = torch.stack([
                (area * t_rad_cell).sum() / area_tot,
                (area * olr).sum() / area_tot,
                (area * asr).sum() / area_tot,
                (area * precip_tot * C.SECONDS_PER_DAY).sum() / area_tot,
                (area * land_mask * gpp_cell).sum() / land_area,
                (area * land_mask * lai_cell).sum() / land_area,
                (area * f_seaice_cell).sum() * 1.0e-12,
            ])
            accum_diag_gpu.add_(diag_gpu.to(dtype=accum_diag_gpu.dtype))
        if (
            atmos.rho_d.device.type == "mps"
            and torch.backends.mps.is_available()
            and os.environ.get("AOBA_MPS_STEP_SYNC", "1") != "0"
        ):
            torch.mps.synchronize()
        return GlobalStepDiagnostics(
            sim_time_days=model.sim_time_sec / C.SECONDS_PER_DAY,
            global_mean_t_sfc_k=0.0,
            global_mean_olr_wm2=0.0,
            global_mean_asr_wm2=0.0,
            global_mean_precip_mm_day=0.0,
            land_mean_gpp_umol=0.0,
            land_mean_lai=0.0,
            seaice_area_million_km2=0.0,
            date_str=model.calendar.date_at(model.sim_time_sec).iso_date,
        )

    # Compute area-weighted global diagnostics with a single batched GPU->CPU sync
    harvest_pending_async_teacher(model)
    area = mesh.area_cell
    area_tot = area.sum()
    land_mask = (sfc.surf_type == SURF_LAND).to(area.dtype)
    land_area = torch.clamp((area * land_mask).sum(), min=1.0)
    lai_cell = sfc.bio.lai if sync_host_surface else _sub_to_cell(sfc_sub.bio.lai, nc, n_sub)

    diag_vec = torch.stack([
        (area * t_rad_cell).sum() / area_tot,
        (area * olr).sum() / area_tot,
        (area * asr).sum() / area_tot,
        (area * precip_tot * C.SECONDS_PER_DAY).sum() / area_tot,
        (area * land_mask * gpp_cell).sum() / land_area,
        (area * land_mask * lai_cell).sum() / land_area,
        (area * f_seaice_cell).sum() * 1.0e-12,
    ]).cpu().tolist()
    t_sfc_mean, olr_mean, asr_mean, p_mm_day, gpp_land, lai_land, seaice_mkm2 = diag_vec

    return GlobalStepDiagnostics(
        sim_time_days=model.sim_time_sec / C.SECONDS_PER_DAY,
        global_mean_t_sfc_k=t_sfc_mean,
        global_mean_olr_wm2=olr_mean,
        global_mean_asr_wm2=asr_mean,
        global_mean_precip_mm_day=p_mm_day,
        land_mean_gpp_umol=gpp_land,
        land_mean_lai=lai_land,
        seaice_area_million_km2=seaice_mkm2,
        date_str=model.calendar.date_at(model.sim_time_sec).iso_date,
    )


def diagnose_model_koppen_geiger(model: AOBAState) -> tuple[torch.Tensor, torch.Tensor]:
    """Diagnose emergent 30-class & 5-major-group Köppen-Geiger maps from accumulated monthly means."""
    clim = model.clim
    steps_safe = torch.clamp(clim.month_steps, min=1.0)
    days_safe = torch.clamp(clim.month_days_accum, min=1.0)
    t_mon_c = clim.month_temp_sum_c / steps_safe
    # Normalize accumulated precipitation to standard 30.437-day month equivalent [mm month^-1]
    p_mon_mm = clim.month_precip_mm * ((C.DAYS_PER_YEAR / 12.0) / days_safe)
    return classify_koppen_geiger(t_mon_c, p_mon_mm, model.mesh.lat_cell)
