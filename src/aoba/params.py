"""Unified TOML configuration, parameter registry, and runtime module binding for AOBA.

Centralizes every grid setting, external forcing, output stream schedule, physical constant,
and physics tuning parameter in a single human-readable TOML file (`config/aoba_default.toml`)
while keeping programmatic defaults and `AOBAConfig(...)` calls backward-compatible.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import tomllib
from typing import Any

from aoba import aerosols as _aero
from aoba import biosphere as _bio
from aoba import constants as C
from aoba import crm_self_distill as _ossp
from aoba import dust as _dust
from aoba import gravity_wave as _gwd
from aoba import icesheet as _ice
from aoba import lakes as _lake
from aoba import land_carbon as _lc
from aoba import lightning as _lgt
from aoba import mesosphere as _meso
from aoba import microphysics as _mp
from aoba import ocean_bgc as _obgc
from aoba import ocean_ekman as _ocn
from aoba import ocean_ogcm as _ogcm
from aoba import orography as _oro
from aoba import ozone_chemistry as _o3chem
from aoba import surface as _sfc
from aoba import turbulence as _turb
from aoba import water_isotopes as _iso
from aoba.coupled_model import AOBAConfig

_NATIVE_CRM_DISTILL_CLOSURE_VERSION: int = int(_ossp.CRM_DISTILL_CLOSURE_VERSION)


def default_toml_path() -> Path:
    """Return path to the repository-level authoritative `config/aoba_default.toml`."""
    return Path(__file__).resolve().parents[2] / "config" / "aoba_default.toml"


@dataclass
class OutputConfig:
    """Output file types, temporal averaging/snapshot intervals, and partitioning settings."""

    out_dir: str = ""
    years: int = 10
    end_date: str = ""                          # Optional end date (YYYY-MM-DD); empty uses `years`
    days_per_year: float = 0.0
    zarr_dir_partition: str = "yearly"          # "yearly" (`year_XXXX/`) or "single"
    daily_csv_enabled: bool = True
    daily_csv_interval_days: float = 1.0
    monthly_mean_enabled: bool = True
    monthly_mean_periods_per_year: int = 12     # 12 -> monthly means; 24 -> semi-monthly, etc.
    monthly_mean_sample_hours: float = 5.0      # Sampling cadence within each averaging window (coprime to 24 h to avoid diurnal aliasing)
    monthly_mean_include_2d: bool = True
    monthly_mean_include_3d: bool = True
    monthly_mean_include_subgrid_2d: bool = False
    snapshots_enabled: bool = True
    snapshots_periods_per_year: int = 12        # Instantaneous snapshot cadence per year
    snapshots_include_2d: bool = True
    snapshots_include_3d: bool = True
    snapshots_include_subgrid_2d: bool = False
    restart_interval_years: int = 1
    restart_monthly: bool = True                # Save mid-year restart checkpoint at end of each month
    cmip7_output_enabled: bool = True           # Optional CMIP7 Data Request v1.2 ESM-BCV monthly Zarr stream
    cmip7_include_plev19: bool = True           # Include 3D atmospheric variables interpolated to CMIP7 plev19
    cmip7_include_ocean_3d: bool = True         # Include 3D ocean variables on model z-levels (olevel)
    highfreq_enabled: bool = True               # Enable high-frequency (e.g. 1-hourly) convective/wave Zarr streams (`highfreq.zarr`, `zonal_waves.zarr`)
    highfreq_interval_hours: float = 1.0        # Output cadence [hours] for `highfreq.zarr` and `zonal_waves.zarr` (1.0 h = 24x/day; IMERG diurnal & high-freq GW)
    highfreq_include_upper_air: bool = True     # Include selected upper-air altitude slices (T, u, v, w) in `highfreq.zarr`
    highfreq_upper_air_km: str = "10,20,30,50,75"  # Target altitudes [km] for `highfreq.zarr` upper-air slices (jet, CRM lid, stratopause, mesosphere)
    zarr_compressor: str = "blosc_zstd"         # Zarr v3 codec: "blosc_zstd", "blosc_lz4", "zstd", or "none"
    zarr_clevel: int = 3                        # Compression level [1..9]
    zarr_shuffle: str = "bitshuffle"            # Blosc shuffle filter: "bitshuffle", "shuffle", or "noshuffle"
    zarr_keepbits: int = 16                     # Mantissa BitRound keepbits (16=default lossy ~5-digit history; 0=lossless; static/coords/restarts always lossless)
    zarr_time_chunk_max: int = 24               # Max time chunk length on batched Zarr writes (cuts highfreq file count 24x)


# Module mapping for `[section]` -> `(module_obj, module_attr_name)`
# Every constant listed here is live-synchronized into `src/aoba/*` at runtime.
_MODULE_PARAM_MAP: dict[str, dict[str, tuple[Any, str]]] = {
    "constants": {
        "earth_radius": (C, "EARTH_RADIUS"),
        "gravity": (C, "GRAVITY"),
        "omega_earth": (C, "OMEGA_EARTH"),
        "seconds_per_day": (C, "SECONDS_PER_DAY"),
        "days_per_year": (C, "DAYS_PER_YEAR"),
        "r_d": (C, "R_D"),
        "cp_d": (C, "CP_D"),
        "r_v": (C, "R_V"),
        "cp_v": (C, "CP_V"),
        "p_ref": (C, "P_REF"),
        "t_freeze": (C, "T_FREEZE"),
        "t_triple": (C, "T_TRIPLE"),
        "e_triple": (C, "E_TRIPLE"),
        "l_v0": (C, "L_V0"),
        "l_f0": (C, "L_F0"),
        "t_ice_all": (C, "T_ICE_ALL"),
        "t_liq_all": (C, "T_LIQ_ALL"),
        "stefan_boltzmann": (C, "STEFAN_BOLTZMANN"),
        "von_karman": (C, "VON_KARMAN"),
        "rho_seawater": (C, "RHO_SEAWATER"),
        "cp_seawater": (C, "CP_SEAWATER"),
        "t_freeze_ocean": (C, "T_FREEZE_OCEAN"),
        "rho_seaice": (C, "RHO_SEAICE"),
        "k_therm_seaice": (C, "K_THERM_SEAICE"),
        "k_therm_snow": (C, "K_THERM_SNOW"),
        "o2_mixing_ratio": (C, "O2_MIXING_RATIO"),
    },
    "radiation": {
        "solar_frac_sw1": (C, "SOLAR_FRAC_SW1"),
        "lw_window_frac": (C, "LW_WINDOW_FRAC"),
        "o3_g1": (C, "O3_G1"),
        "o3_g2": (C, "O3_G2"),
        "o3_g3": (C, "O3_G3"),
        "par_frac_of_sw1": (C, "PAR_FRAC_OF_SW1"),
        "umol_per_joule_par": (C, "UMOL_PER_JOULE_PAR"),
    },
    "microphysics": {
        "rho_rain": (_mp, "RHO_RAIN"),
        "rho_snow": (_mp, "RHO_SNOW"),
        "rho_graupel": (_mp, "RHO_GRAUPEL"),
        "n0_rain": (_mp, "N0_RAIN"),
        "n0_snow": (_mp, "N0_SNOW"),
        "n0_graupel": (_mp, "N0_GRAUPEL"),
        "a_fall_rain": (_mp, "A_FALL_RAIN"),
        "b_fall_rain": (_mp, "B_FALL_RAIN"),
        "a_fall_snow": (_mp, "A_FALL_SNOW"),
        "b_fall_snow": (_mp, "B_FALL_SNOW"),
        "a_fall_graupel": (_mp, "A_FALL_GRAUPEL"),
        "b_fall_graupel": (_mp, "B_FALL_GRAUPEL"),
        "e_rc": (_mp, "E_RC"),
        "e_sc": (_mp, "E_SC"),
        "e_gc": (_mp, "E_GC"),
        "e_ri": (_mp, "E_RI"),
        "e_si": (_mp, "E_SI"),
        "e_gi": (_mp, "E_GI"),
        "qc_autoconv_thresh": (_mp, "QC_AUTOCONV_THRESH"),
        "qi_aggreg_thresh": (_mp, "QI_AGGREG_THRESH"),
        "rate_autoconv": (_mp, "RATE_AUTOCONV"),
        "rate_ice_aggreg": (_mp, "RATE_ICE_AGGREG"),
        "vt_cloud_ice": (_mp, "VT_CLOUD_ICE"),
        "cloud_droplet_conc_cm3": (_mp, "CLOUD_DROPLET_CONC_CM3"),
        "ccn_ocean_base_cm3": (_mp, "CCN_OCEAN_BASE_CM3"),
        "ccn_land_base_cm3": (_mp, "CCN_LAND_BASE_CM3"),
        "ccn_dust_scale_cm3": (_mp, "CCN_DUST_SCALE_CM3"),
        "inp_dust_enhance": (_mp, "INP_DUST_ENHANCE"),
        "t0_precip": (_mp, "T0_PRECIP"),
        "t00_precip": (_mp, "T00_PRECIP"),
        "t0_graupel": (_mp, "T0_GRAUPEL"),
        "t00_graupel": (_mp, "T00_GRAUPEL"),
    },
    "turbulence": {
        "mynn_b1": (_turb, "MYNN_B1"),
        "mynn_b2": (_turb, "MYNN_B2"),
        "mynn_c2": (_turb, "MYNN_C2"),
        "mynn_c3": (_turb, "MYNN_C3"),
        "mynn_c5": (_turb, "MYNN_C5"),
        "mynn_gamma1": (_turb, "MYNN_GAMMA1"),
        "mynn_pr_n": (_turb, "MYNN_PR_N"),
        "tke_min": (_turb, "TKE_MIN"),
        "rsl_mu_m": (_turb, "RSL_MU_M"),
        "rsl_mu_h": (_turb, "RSL_MU_H"),
        "rsl_nu": (_turb, "RSL_NU"),
        "rsl_lambda": (_turb, "RSL_LAMBDA"),
        "kinematic_visc_air": (_turb, "KINEMATIC_VISC_AIR"),
    },
    "surface": {
        "cs_dry_soil": (_sfc, "CS_DRY_SOIL"),
        "kappa_dry_soil": (_sfc, "KAPPA_DRY_SOIL"),
        "soil_porosity": (_sfc, "SOIL_POROSITY"),
        "psi_sat_soil": (_sfc, "PSI_SAT_SOIL"),
        "b_clapp_soil": (_sfc, "B_CLAPP_SOIL"),
        "k_sat_soil": (_sfc, "K_SAT_SOIL"),
        "ice_impedance_omega": (_sfc, "ICE_IMPEDANCE_OMEGA"),
        "wc_max_per_lai": (_sfc, "WC_MAX_PER_LAI"),
        "alpha_intercept_liq": (_sfc, "ALPHA_INTERCEPT_LIQ"),
        "f_wet_max": (_sfc, "F_WET_MAX"),
        "dsl_dmax_mm": (_sfc, "DSL_DMAX_MM"),
        "land_eb_iterations": (_sfc, "LAND_EB_ITERATIONS"),
        "rho_snowpack": (_sfc, "RHO_SNOWPACK"),
        "swe_glacier_max": (_sfc, "SWE_GLACIER_MAX"),
        "tau_snow_age": (_sfc, "TAU_SNOW_AGE"),
        "alb_snow_vis_new": (_sfc, "ALB_SNOW_VIS_NEW"),
        "alb_snow_nir_new": (_sfc, "ALB_SNOW_NIR_NEW"),
        "alb_snow_vis_old": (_sfc, "ALB_SNOW_VIS_OLD"),
        "alb_snow_nir_old": (_sfc, "ALB_SNOW_NIR_OLD"),
        "emissivity_land": (_sfc, "EMISSIVITY_LAND"),
        "emissivity_ocean": (_sfc, "EMISSIVITY_OCEAN"),
        "mc_seaice_crit": (_sfc, "MC_SEAICE_CRIT"),
        "alb_seaice_vis": (_sfc, "ALB_SEAICE_VIS"),
        "alb_seaice_nir": (_sfc, "ALB_SEAICE_NIR"),
    },
    "biosphere": {
        "theta_nrh": (_bio, "THETA_NRH"),
        "cost_c_smith": (_bio, "COST_C_SMITH"),
        "phi_psii_ref_c3": (_bio, "PHI_PSII_REF_C3"),
        "beta_c3": (_bio, "BETA_C3"),
        "beta_c4": (_bio, "BETA_C4"),
        "gamma_star25_c3": (_bio, "GAMMA_STAR25_C3"),
        "kc25_c3": (_bio, "KC25_C3"),
        "ko25_c3": (_bio, "KO25_C3"),
        "dha_gamma": (_bio, "DHA_GAMMA"),
        "dha_kc_c3": (_bio, "DHA_KC_C3"),
        "dha_ko_c3": (_bio, "DHA_KO_C3"),
        "gamma_star25_c4": (_bio, "GAMMA_STAR25_C4"),
        "kp25_umol_c4": (_bio, "KP25_UMOL_C4"),
        "dha_kp_c4": (_bio, "DHA_KP_C4"),
        "kc25_c4": (_bio, "KC25_C4"),
        "dha_kc_c4": (_bio, "DHA_KC_C4"),
        "ko25_c4": (_bio, "KO25_C4"),
        "dha_ko_c4": (_bio, "DHA_KO_C4"),
        "phi_leak_c4": (_bio, "PHI_LEAK_C4"),
        "gbs_c4": (_bio, "GBS_C4"),
        "ha_vcmax": (_bio, "HA_VCMAX"),
        "ha_jmax": (_bio, "HA_JMAX"),
        "ha_vpmax": (_bio, "HA_VPMAX"),
        "hd_enzyme": (_bio, "HD_ENZYME"),
        "b_resp_ren": (_bio, "B_RESP_REN"),
        "leaf_scat_vis": (_bio, "LEAF_SCAT_VIS"),
        "leaf_scat_nir": (_bio, "LEAF_SCAT_NIR"),
        "kd_prime_par": (_bio, "KD_PRIME_PAR"),
        "rho_cd_par": (_bio, "RHO_CD_PAR"),
        "z_foliage_cost": (_bio, "Z_FOLIAGE_COST"),
        "k_beer_lai": (_bio, "K_BEER_LAI"),
        "sigma_zhou": (_bio, "SIGMA_ZHOU"),
        "alpha_ema_acclim": (_bio, "ALPHA_EMA_ACCLIM"),
        "evg_cost_ratio_base": (_bio, "EVG_COST_RATIO_BASE"),
        "evg_cost_ratio_cold": (_bio, "EVG_COST_RATIO_COLD"),
        "evg_cold_eff_penalty": (_bio, "EVG_COLD_EFF_PENALTY"),
        "leaf_aging_b_yr": (_bio, "LEAF_AGING_B_YR"),
        "decid_flush_days": (_bio, "DECID_FLUSH_DAYS"),
        "evg_offseason_resp25": (_bio, "EVG_OFFSEASON_RESP25"),
        "evg_frost_crit_k": (_bio, "EVG_FROST_CRIT_K"),
        "evg_frost_cost": (_bio, "EVG_FROST_COST"),
    },
    "ocean_ekman": {
        "h_thermocline": (_ocn, "H_THERMOCLINE"),
        "r_ekman_damp_days": (_ocn, "R_EKMAN_DAMP_DAYS"),
        "kappa_ocn_horiz": (_ocn, "KAPPA_OCN_HORIZ"),
        "kappa_ocn_vert": (_ocn, "KAPPA_OCN_VERT"),
        "g_prime_ocn": (_ocn, "G_PRIME_OCN"),
        "tau_sw_drag_days": (_ocn, "TAU_SW_DRAG_DAYS"),
        "enable_shallow_water_ocn": (_ocn, "ENABLE_SHALLOW_WATER_OCN"),
        "kappa_gm": (_ogcm, "KAPPA_GM"),
        "kappa_redi_horiz": (_ogcm, "KAPPA_REDI_HORIZ"),
        "enable_full_redi": (_ogcm, "ENABLE_FULL_REDI"),
        "kpp_ri_crit": (_ogcm, "KPP_RI_CRIT"),
        "kpp_cs_nonlocal": (_ogcm, "KPP_CS_NONLOCAL"),
        "shear_nu_0": (_ogcm, "SHEAR_NU_0"),
        "tidal_e0_wm2": (_ogcm, "TIDAL_E0_WM2"),
        "sw_pen_zeta2_m": (_ogcm, "SW_PEN_ZETA2_M"),
        "kappa_v_bg": (_ogcm, "KAPPA_V_BG"),
        "kappa_v_abyss": (_ogcm, "KAPPA_V_ABYSS"),
        "seaice_h_ridge_m": (_ogcm, "SEAICE_H_RIDGE_M"),
    },
    "orography": {
        "hn_crit": (_oro, "HN_CRIT"),
        "cd_block": (_oro, "CD_BLOCK"),
        "g_wave": (_oro, "G_WAVE"),
    },
    "gravity_wave": {
        "ngwd_front_thresh": (_gwd, "NGWD_FRONT_THRESH"),
        "ngwd_front_launch_hpa": (_gwd, "NGWD_FRONT_LAUNCH_HPA"),
        "ngwd_front_tau0": (_gwd, "NGWD_FRONT_TAU0"),
        "ngwd_front_cw": (_gwd, "NGWD_FRONT_CW"),
        "ngwd_front_eff": (_gwd, "NGWD_FRONT_EFF"),
        "ngwd_conv_tau0": (_gwd, "NGWD_CONV_TAU0"),
        "ngwd_conv_qref": (_gwd, "NGWD_CONV_QREF"),
        "ngwd_conv_eff": (_gwd, "NGWD_CONV_EFF"),
        "ngwd_wavelength_m": (_gwd, "NGWD_WAVELENGTH_M"),
        "ngwd_cmax": (_gwd, "NGWD_CMAX"),
        "ngwd_tend_max": (_gwd, "NGWD_TEND_MAX"),
    },
    "icesheet_physics": {
        "rho_ice": (_ice, "RHO_ICE"),
        "rho_mantle": (_ice, "RHO_MANTLE"),
        "a_glen_per_year": (_ice, "A_GLEN_PER_YEAR"),
        "h_ice_threshold_m": (_ice, "H_ICE_THRESHOLD_M"),
        "h_ice_max_m": (_ice, "H_ICE_MAX_M"),
    },
    "dust": {
        "dust_vai_mbl_thr": (_dust, "DUST_VAI_MBL_THR"),
        "dust_clay_frac": (_dust, "DUST_CLAY_FRAC"),
        "v_settle_dust_fine": (_dust, "V_SETTLE_DUST_FINE"),
        "v_settle_dust_coarse": (_dust, "V_SETTLE_DUST_COARSE"),
        "alpha_wet_scav_fine": (_dust, "ALPHA_WET_SCAV_FINE"),
        "alpha_wet_scav_coarse": (_dust, "ALPHA_WET_SCAV_COARSE"),
        "dust_k_ext_sw1_fine": (_dust, "DUST_K_EXT_SW1_FINE"),
        "dust_k_ext_sw1_coarse": (_dust, "DUST_K_EXT_SW1_COARSE"),
        "dust_k_ext_sw2": (_dust, "DUST_K_EXT_SW2"),
        "dust_ssa_sw1": (_dust, "DUST_SSA_SW1"),
        "dust_ssa_sw2": (_dust, "DUST_SSA_SW2"),
        "dust_k_abs_lw1": (_dust, "DUST_K_ABS_LW1"),
        "dust_k_abs_lw2": (_dust, "DUST_K_ABS_LW2"),
    },
    "aerosols": {
        "seasalt_c0": (_aero, "SEASALT_C0"),
        "dms_to_so4_yield": (_aero, "DMS_TO_SO4_YIELD"),
        "mee_ss_550": (_aero, "MEE_SS_550"),
        "mee_so4_550": (_aero, "MEE_SO4_550"),
        "mee_bc_550": (_aero, "MEE_BC_550"),
        "mee_oc_550": (_aero, "MEE_OC_550"),
        "seasalt_wet_scav": (_aero, "SEASALT_WET_SCAV"),
        "so4_wet_scav": (_aero, "SO4_WET_SCAV"),
        "bc_wet_scav": (_aero, "BC_WET_SCAV"),
        "oc_wet_scav": (_aero, "OC_WET_SCAV"),
    },
    "land_carbon": {
        "tau_leaf_yr": (_lc, "TAU_LEAF_YR"),
        "tau_root_yr": (_lc, "TAU_ROOT_YR"),
        "tau_wood_yr": (_lc, "TAU_WOOD_YR"),
        "tau_soil_base_yr": (_lc, "TAU_SOIL_BASE_YR"),
        "soil_q10": (_lc, "SOIL_Q10"),
        "soil_frozen_suppress": (_lc, "SOIL_FROZEN_SUPPRESS"),
        "fire_ignit_eff": (_lc, "FIRE_IGNIT_EFF"),
        "fire_max_rate_yr": (_lc, "FIRE_MAX_RATE_YR"),
    },
    "ocean_bgc": {
        "flexpft_mu_max_d": (_obgc, "FLEXPFT_MU_MAX_D"),
        "det_remin_d": (_obgc, "DET_REMIN_D"),
        "det_w_sink_m_d": (_obgc, "DET_W_SINK_M_D"),
        "rain_ratio_caco3": (_obgc, "RAIN_RATIO_CACO3"),
        "o2_suboxic_mmol": (_obgc, "O2_SUBOXIC_MMOL"),
        "n2fix_max_mmol_m3_d": (_obgc, "N2FIX_MAX_MMOL_M3_D"),
        "no3_global_mean": (_obgc, "NO3_GLOBAL_MEAN"),
        "dic_global_mean": (_obgc, "DIC_GLOBAL_MEAN"),
        "alk_global_mean": (_obgc, "ALK_GLOBAL_MEAN"),
    },
    "ozone_chemistry": {
        "psc_temp_k": (_o3chem, "PSC_TEMP_K"),
        "trop_bg_prod_s": (_o3chem, "TROP_BG_PROD_S"),
        "trop_ho2_sink_s": (_o3chem, "TROP_HO2_SINK_S"),
        "lnox_o3_prod_eff": (_o3chem, "LNOX_O3_PROD_EFF"),
        "fire_o3_prod_eff": (_o3chem, "FIRE_O3_PROD_EFF"),
        "vd_o3_ocean": (_o3chem, "VD_O3_OCEAN"),
        "vd_o3_canopy_stom": (_o3chem, "VD_O3_CANOPY_STOM"),
    },
    "lakes": {
        "emiss_lake": (_lake, "EMISS_LAKE"),
        "z0_lake_open": (_lake, "Z0_LAKE_OPEN"),
        "z0_lake_ice": (_lake, "Z0_LAKE_ICE"),
        "h_ml_min_lake": (_lake, "H_ML_MIN"),
        "kz_thermocline_lake": (_lake, "KZ_THERMOCLINE"),
        "gamma_w_ice_lake": (_lake, "GAMMA_W_ICE"),
    },
    "lightning": {
        "lightning_cal_factor": (_lgt, "LIGHTNING_CAL_FACTOR"),
        "lightning_t_charge_k": (_lgt, "LIGHTNING_T_CHARGE_K"),
        "lightning_t_sigma_k": (_lgt, "LIGHTNING_T_SIGMA_K"),
        "lnox_kg_n_per_flash": (_lgt, "LNOX_KG_N_PER_FLASH"),
        "lnox_local_dep_frac": (_lgt, "LNOX_LOCAL_DEP_FRAC"),
    },
    "mesosphere": {
        "q_co2_nlte_scale_ks": (_meso, "Q_CO2_NLTE_SCALE_KS"),
        "q_uv_o3_hartley_ks": (_meso, "Q_UV_O3_HARTLEY_KS"),
        "q_uv_o2_sr_ks": (_meso, "Q_UV_O2_SR_KS"),
        "j_no_phot_max_s": (_meso, "J_NO_PHOT_MAX_S"),
        "epp_nox_polar_mol_m2s": (_meso, "EPP_NOX_POLAR_MOL_M2S"),
    },
    "water_isotopes": {
        "k_kin_18o_smooth": (_iso, "K_KIN_18O_SMOOTH"),
        "k_kin_hdo": (_iso, "K_KIN_HDO"),
        "u10_rough_switch_ms": (_iso, "U10_ROUGH_SWITCH_MS"),
        "k_kin_18o_soil": (_iso, "K_KIN_18O_SOIL"),
        "diff_ratio_18o": (_iso, "DIFF_RATIO_18O"),
        "diff_ratio_hdo": (_iso, "DIFF_RATIO_HDO"),
    },
    "ossp": {
        "crm_distill_closure_version": (_ossp, "CRM_DISTILL_CLOSURE_VERSION"),
    },
}

# Exact section keys mapping to `AOBAConfig` and `OutputConfig`
_GRID_KEYS: tuple[str, ...] = (
    "glevel", "domain_mode", "planar_nx", "planar_ny", "planar_dx", "planar_lat_deg", "planar_surface", "planar_sst_k",
    "atmos_grid_mode", "nz", "z_top", "dz_min", "z_sponge_base", "tau_sponge_min", "terrain_scale_exp",
    "crm_nx", "crm_ny", "crm_dx", "dt_host", "n_host_dyn_substeps", "n_crm_dyn_substeps",
    "rad_stride", "enable_fp16_fast_dynamics", "chem_fct_stride", "crm_col_chunk", "rad_col_chunk",
)
_FORCING_KEYS: tuple[str, ...] = (
    "co2_ppmv", "co2_mode", "co2_scenario", "co2_csv_path",
    "ch4_ppmv", "n2o_ppmv", "cfc12eq_ppbv", "ghg_mode", "ghg_scenario", "ghg_csv_path", "rad_scheme", "enable_rad_3d_tica",
    "o3_mode", "o3_file_path", "o3_lw_coupling", "o3_ecl_ppbv", "enable_strat_ch4_h2o", "enable_oro_gwd", "enable_nonoro_gwd",
    "solar_constant", "omega", "obliquity_deg", "eccentricity", "perihelion_deg",
    "start_date", "calendar_type", "insolation_mode", "fixed_insolation_date", "rcemip_cos_zenith", "diurnal_cycle",
    "use_earth2014", "earth2014_dir", "earth2014_stride", "use_soil_texture", "soil_texture_dir", "enable_superparam", "crm_sfc_tiles",
    "enable_2d_crm_cmt",
    "enable_conv_cmt",
    "cmt_pg_factor",
    "crm_orientation_mode",
    "enable_crm_self_distill", "enable_rad_self_distill", "enable_distill_shadow_diag",
    "crm_distill_stride", "crm_distill_warmup_steps",
    "crm_distill_dwell_steps", "crm_distill_hidden_dim", "crm_distill_replay_size",
    "enable_dust", "dust_emis_factor",
    "h_ml_ocean", "ocean_mode", "ocean_grid_mode", "amip_sst_path", "amip_sst_offset_k", "ogcm_forcing_path", "ogcm_sss_restore_days", "ocean_glevel", "ocean_device", "ocean_nz", "ocean_stride", "ocean_bgc_stride", "enable_seaice_drift", "enable_ocean_bgc",
    "enable_river_routing", "enable_land_carbon", "enable_land_nitrogen", "enable_lightning", "lightning_scheme", "enable_red_sprites",
    "enable_fire_veg_feedback", "enable_seaice_evp_itd", "enable_ogcm_fct_zstar",
    "enable_ogcm_scale_aware_gm", "enable_ogcm_scale_aware_redi", "enable_ogcm_submeso", "enable_ogcm_tidal_mixing",
    "enable_current_rel_wind", "enable_natural_aerosols", "enable_anthro_aerosols",
    "anthro_aerosol_scenario", "anthro_aerosol_path", "enable_anthro_ndep", "enable_aerosol_rad_forcing",
    "enable_snow_bc_darkening", "enable_bgc_fe_lnox_coupling", "enable_bvoc_soa",
    "enable_prognostic_ch4_n2o", "enable_silicate_weathering",
    "enable_co2_3d_transport", "co2_anthro_pgc_yr", "co2_emissions_csv_path", "enable_ocean_o2_omz",
    "enable_volcanic_aerosols", "volcanic_mode", "volcanic_csv_path",
    "volcanic_eruption_year", "volcanic_so2_tg",
    "volcanic_eruption_lat_deg", "volcanic_eruption_width_deg", "sai_so2_tg_yr",
    "sai_lat_band_deg", "enable_solar_cycle", "solar_mode", "solar_csv_path", "solar_cycle_amp_wm2",
    "solar_cycle_period_yr", "solar_cycle_phase_yr", "volcanic_co2_pgc_yr",
    "enable_maml_subgrid_topo", "enable_maml_wetlands_lakes",
    "enable_lulcc", "lulcc_scenario", "lulcc_path", "enable_lulcc_irrigation",
    "enable_dynamic_lakes", "lake_init_fill_frac", "lake_max_frac", "lake_max_depth_m", "lake_extinction_m1",
    "enable_wave_coupling",
    "enable_water_isotopes", "planet_preset", "enable_tidal_lock", "substellar_lon_deg",
    "weathering_accel_factor", "enable_milankovitch_orbit", "milankovitch_start_kyr",
    "milankovitch_accel_factor",
    "re_liq_um", "re_ice_um", "cloud_sw_inhomog", "microphysics_scheme",
    "cmip_experiment_id", "cmip_variant_label", "cmip_parent_experiment_id", "cmip_branch_time_in_parent",
    "enable_marine_microbial_loop", "marine_microbe_quasi_steady",
    "enable_explicit_soil_microbes", "enable_land_phosphorus",
    "enable_marine_fish", "enable_terrestrial_fauna",
    "enable_mam4_aerosols", "enable_deep_groundwater_dams",
)
_ICESHEET_CFG_KEYS: tuple[str, ...] = (
    "enable_dynamic_icesheet", "icesheet_ema_years", "icesheet_accel_factor",
    "icesheet_accel_spinup_years", "icesheet_isostasy_tau_yr", "enable_pico_icebergs",
)
_SOCIOECON_CFG_KEYS: tuple[str, ...] = (
    "enable_socioecon", "socioecon_n_nations", "socioecon_init_mode",
    "governance_mode", "domestic_period_yr", "cop_period_yr",
    "cop_max_rounds",
    "power_weights", "socioecon_recluster_period_yr",
    "gemma_model_path", "gemma_seed", "gemma_temperature",
    "enable_hesm_fisheries", "enable_hesm_livestock", "enable_bilateral_trade_minerals",
)
_OSSP_CFG_KEYS: tuple[str, ...] = ("enable_async_teacher_crm", "async_teacher_stride")
_OUTPUT_KEYS: tuple[str, ...] = tuple(OutputConfig.__dataclass_fields__.keys())


def extract_current_config_dict(
    aoba_cfg: AOBAConfig | None = None,
    out_cfg: OutputConfig | None = None,
) -> dict[str, dict[str, Any]]:
    """Snapshot all current grid, forcing, icesheet, socioecon, output, and physics module constants into a dict."""
    ac = aoba_cfg or AOBAConfig()
    oc = out_cfg or OutputConfig()
    data: dict[str, dict[str, Any]] = {
        "grid": {k: getattr(ac, k) for k in _GRID_KEYS},
        "forcing": {k: getattr(ac, k) for k in _FORCING_KEYS},
        "icesheet": {k: getattr(ac, k) for k in _ICESHEET_CFG_KEYS},
        "socioecon": {
            k: (tuple(float(x) for x in getattr(ac, k)) if k == "power_weights" else getattr(ac, k))
            for k in _SOCIOECON_CFG_KEYS
        },
        "output": {k: getattr(oc, k) for k in _OUTPUT_KEYS},
    }
    for sec, mapping in _MODULE_PARAM_MAP.items():
        data[sec] = {k: getattr(mod, attr) for k, (mod, attr) in mapping.items()}
    data.setdefault("ossp", {}).update({k: getattr(ac, k) for k in _OSSP_CFG_KEYS})
    return data


_INITIAL_DEFAULTS = extract_current_config_dict()


def default_config_dict() -> dict[str, dict[str, Any]]:
    """Return a deep copy of the baseline default AOBA configuration dict."""
    return {sec: dict(vals) for sec, vals in _INITIAL_DEFAULTS.items()}


class LoadedConfigDict(dict):
    """Dict subclass carrying the set of flat parameter keys explicitly set in a TOML file."""

    def __init__(self, *args: Any, explicit_keys: frozenset[str] = frozenset(), **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.explicit_keys: frozenset[str] = frozenset(explicit_keys)


def merge_config_dicts(base: dict[str, dict[str, Any]], override: dict[str, Any]) -> LoadedConfigDict:
    """Deep-merge `override` sections into a copy of `base`, preserving explicit override keys."""
    prev_exp = set(getattr(base, "explicit_keys", ()))
    merged = LoadedConfigDict(
        {sec: dict(vals) for sec, vals in base.items()},
        explicit_keys=frozenset(prev_exp),
    )
    new_exp = set(prev_exp)
    for sec, sec_vals in override.items():
        if isinstance(sec_vals, dict):
            if sec not in merged:
                merged[sec] = {}
            for k, v in sec_vals.items():
                if sec == "socioecon" and k == "power_weights" and isinstance(v, (list, tuple)) and len(v) == 3:
                    merged[sec][k] = (float(v[0]), float(v[1]), float(v[2]))
                else:
                    merged[sec][k] = v
                new_exp.add(k)
    merged.explicit_keys = frozenset(new_exp)
    return merged


def local_user_toml_path() -> Path:
    """Return the untracked user-local GUI overlay TOML path (`config/local/aoba_user.toml`)."""
    return Path(__file__).resolve().parents[2] / "config" / "local" / "aoba_user.toml"


def load_aoba_toml(path: str | Path) -> LoadedConfigDict:
    """Load an AOBA TOML configuration file merged cleanly over baseline defaults."""
    raw = tomllib.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    return merge_config_dicts(default_config_dict(), raw)


def load_aoba_toml_overlay(
    base_path: str | Path | None = None,
    overlay_path: str | Path | None = None,
) -> LoadedConfigDict:
    """Load base TOML (defaulting to `default_toml_path()`) plus optional local overlay TOML."""
    base_p = Path(base_path).expanduser() if base_path is not None else default_toml_path()
    base_cfg: dict[str, dict[str, Any]] = load_aoba_toml(base_p) if base_p.exists() else default_config_dict()
    ov_p = Path(overlay_path).expanduser() if overlay_path is not None else local_user_toml_path()
    if ov_p.exists():
        raw_ov = tomllib.loads(ov_p.read_text(encoding="utf-8"))
        return merge_config_dicts(base_cfg, raw_ov)
    if isinstance(base_cfg, LoadedConfigDict):
        return base_cfg
    return LoadedConfigDict(base_cfg)


def _format_toml_value(val: Any) -> str:
    if isinstance(val, bool):
        return "true" if val else "false"
    if isinstance(val, int):
        return str(val)
    if isinstance(val, float):
        if val == 0.0:
            return "0.0"
        s = repr(val)
        return s if ("." in s or "e" in s or "E" in s) else f"{s}.0"
    if isinstance(val, str):
        escaped = val.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{escaped}"'
    if isinstance(val, (list, tuple)):
        return "[" + ", ".join(_format_toml_value(x) for x in val) + "]"
    return str(val)


def dump_aoba_toml(cfg_dict: dict[str, dict[str, Any]]) -> str:
    """Serialize an AOBA configuration dictionary cleanly to standard TOML text."""
    section_titles = {
        "grid": "Horizontal, Vertical & Subgrid CRM Mesh Settings",
        "forcing": "Planetary Boundary, Orbital & Atmospheric Forcing",
        "icesheet": "Dynamic Equilibrium / Accelerated SIA Ice-Sheet Options",
        "socioecon": "Endogenous Socioeconomics & Local-LLM Governance (HESM)",
        "output": "Output Files, Time Intervals (Mean vs Instantaneous) & Restart",
        "constants": "Fundamental Physical & Planetary Constants",
        "radiation": "4-Band Analytic Two-Stream Radiation Parameters",
        "microphysics": "KR03 1-Moment Mixed-Phase Cloud Microphysics Parameters",
        "turbulence": "MYNN Level 2.5 & De Ridder (2010) RSL Parameters",
        "surface": "5-Layer Soil, Snowpack, Canopy Interception & Sea-Ice Parameters",
        "biosphere": "Two-Leaf Non-Rectangular-Hyperbola EEO Biosphere Parameters",
        "ocean_ekman": "Codron (2012) 1.5-Layer Wind-Driven Voronoi Ekman Ocean Parameters",
        "orography": "Lott & Miller (1997) Subgrid Orographic Drag Parameters",
        "gravity_wave": "Map-Free Flow-Dependent Non-Orographic GWD (Beres 2004; Charron & Manzini 2002; Richter 2010)",
        "icesheet_physics": "Glen Flow Law & Lithospheric Isostasy Physics Constants",
        "dust": "Marticorena & Bergametti (1995) Mineral Dust Emission & Radiative Parameters",
        "aerosols": "Interactive Natural Sea-Salt, DMS-SO4, BC/OC & BVOC-SOA Parameters",
        "land_carbon": "Coupled Terrestrial C-N Pools & SPITFIRE Wildfire Parameters",
        "ocean_bgc": "3D Ocean FlexPFT Plankton Ecosystem & Carbonate BGC Parameters",
        "ozone_chemistry": "Autonomous Chapman-NOx-HOx-ClOx Stratospheric & Tropospheric Ozone Parameters",
        "lakes": "2-Layer FLake Dynamic Freshwater Lakes & Basin Ice Parameters",
        "lightning": "Explicit & CAPE-Proxy Lightning NOx Emissions & Red Sprites Parameters",
        "mesosphere": "Upper-Stratosphere & Mesosphere Molecular Viscosity, Eddy Diffusion & NOx Parameters",
        "water_isotopes": "Prognostic Stable Water Isotopologues (H2_18O, HDO) Fractionation Parameters",
        "ossp": "Online Spectral-Spatial Self-Distillation (OSSP) CRM/Radiation Emulation Parameters",
    }
    lines = [
        "# =============================================================================",
        "# AOBA Coupled Earth System Model — Unified Configuration & Parameter Registry",
        "# Generated / edited via AOBA unified TOML & GUI configurator.",
        "# =============================================================================",
        "",
    ]
    for sec, vals in cfg_dict.items():
        title = section_titles.get(sec, sec)
        lines.append(f"# --- {title} ---")
        lines.append(f"[{sec}]")
        for k, v in vals.items():
            lines.append(f"{k} = {_format_toml_value(v)}")
        lines.append("")
    return "\n".join(lines)


def save_aoba_toml(cfg_dict: dict[str, dict[str, Any]], path: str | Path) -> Path:
    """Write `cfg_dict` to a TOML file on disk."""
    out_path = Path(path).expanduser()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(dump_aoba_toml(cfg_dict), encoding="utf-8")
    return out_path


def sync_rebound_constants() -> None:
    """Propagate current physics module constants to any top-level value-copied bindings."""
    import sys as _sys

    _rebind_specs = (
        ("aoba", "H_ICE_THRESHOLD_M", _ice, "H_ICE_THRESHOLD_M"),
        ("aoba.cmip7_diag", "EMISSIVITY_OCEAN", _sfc, "EMISSIVITY_OCEAN"),
        ("aoba.cmip7_diag", "MC_SEAICE_CRIT", _sfc, "MC_SEAICE_CRIT"),
        ("aoba.coupled_model", "EMISSIVITY_LAND", _sfc, "EMISSIVITY_LAND"),
        ("aoba.coupled_model", "EMISSIVITY_OCEAN", _sfc, "EMISSIVITY_OCEAN"),
        ("aoba.coupled_model", "MC_SEAICE_CRIT", _sfc, "MC_SEAICE_CRIT"),
        ("aoba.coupled_model", "TKE_MIN", _turb, "TKE_MIN"),
        ("aoba.coupled_model", "SWE_GLACIER_MAX", _sfc, "SWE_GLACIER_MAX"),
        ("aoba.coupled_model", "H_ICE_THRESHOLD_M", _ice, "H_ICE_THRESHOLD_M"),
        ("aoba.crm", "TKE_MIN", _turb, "TKE_MIN"),
        ("aoba.land_carbon", "SOIL_POROSITY", _sfc, "SOIL_POROSITY"),
        ("aoba.lightning_explicit", "LNOX_KG_N_PER_FLASH", _lgt, "LNOX_KG_N_PER_FLASH"),
        ("aoba.lightning_explicit", "LNOX_LOCAL_DEP_FRAC", _lgt, "LNOX_LOCAL_DEP_FRAC"),
        ("aoba.maml_land_subgrid", "SOIL_POROSITY", _sfc, "SOIL_POROSITY"),
        ("aoba.ocean_prescribed", "MC_SEAICE_CRIT", _sfc, "MC_SEAICE_CRIT"),
        ("aoba.seaice_evp", "MC_SEAICE_CRIT", _sfc, "MC_SEAICE_CRIT"),
        ("aoba.surface", "KD_PRIME_PAR", _bio, "KD_PRIME_PAR"),
        ("aoba.surface", "LEAF_SCAT_NIR", _bio, "LEAF_SCAT_NIR"),
        ("aoba.surface", "LEAF_SCAT_VIS", _bio, "LEAF_SCAT_VIS"),
        ("aoba.surface", "KINEMATIC_VISC_AIR", _turb, "KINEMATIC_VISC_AIR"),
        ("aoba.trace_gas_cycle", "SOIL_POROSITY", _sfc, "SOIL_POROSITY"),
    )
    for _mod_name, _dst_attr, _src_mod, _src_attr in _rebind_specs:
        _target_mod = _sys.modules.get(_mod_name)
        if _target_mod is not None:
            setattr(_target_mod, _dst_attr, getattr(_src_mod, _src_attr))


def apply_module_parameters(cfg_dict: dict[str, dict[str, Any]]) -> None:
    """Apply all physics constant sections in `cfg_dict` onto `src/aoba/*` modules."""
    from aoba import coupled_model as _cm

    for sec, mapping in _MODULE_PARAM_MAP.items():
        sec_dict = cfg_dict.get(sec, {})
        for k, (mod, attr) in mapping.items():
            if k in sec_dict:
                val = sec_dict[k]
                if sec == "ossp" and k == "crm_distill_closure_version":
                    val = max(int(val), _NATIVE_CRM_DISTILL_CLOSURE_VERSION)
                cur = getattr(mod, attr)
                if isinstance(cur, float):
                    setattr(mod, attr, float(val))
                elif isinstance(cur, int):
                    setattr(mod, attr, int(val))
                else:
                    setattr(mod, attr, val)

    C.recompute_derived_constants()
    _mp.recompute_derived_constants()
    _turb.recompute_derived_constants()
    _ocn.recompute_derived_constants()
    _ice.recompute_derived_constants()
    from aoba.planetary_presets import sync_annual_time_constants

    sync_annual_time_constants()
    sync_rebound_constants()


def reset_default_parameters() -> None:
    """Restore all `src/aoba/*` physics constants back to factory defaults."""
    apply_module_parameters(default_config_dict())


def build_configs_from_dict(cfg_dict: dict[str, dict[str, Any]], apply_modules: bool = True) -> tuple[AOBAConfig, OutputConfig]:
    """Instantiate `(AOBAConfig, OutputConfig)` from a merged config dict and apply module parameters."""
    if apply_modules:
        apply_module_parameters(cfg_dict)
    g = cfg_dict.get("grid", {})
    f = cfg_dict.get("forcing", {})
    ic = cfg_dict.get("icesheet", {})
    se = cfg_dict.get("socioecon", {})
    os_s = cfg_dict.get("ossp", {})
    o = cfg_dict.get("output", {})
    exp_keys = tuple(sorted(getattr(cfg_dict, "explicit_keys", ())))
    ac = AOBAConfig(**{
        **{k: g[k] for k in _GRID_KEYS if k in g},
        **{k: f[k] for k in _FORCING_KEYS if k in f},
        **{k: ic[k] for k in _ICESHEET_CFG_KEYS if k in ic},
        **{k: se[k] for k in _SOCIOECON_CFG_KEYS if k in se},
        **{k: os_s[k] for k in _OSSP_CFG_KEYS if k in os_s},
        "_explicit_keys": exp_keys,
    })
    oc = OutputConfig(**{k: o[k] for k in _OUTPUT_KEYS if k in o})
    return ac, oc


# Concise UI metadata (labels, units, categories) for interactive GUI configurator
SECTION_META: dict[str, dict[str, str]] = {
    "grid": {"ja": "格子・時間ステップ", "en": "Grid & Time Stepping"},
    "forcing": {"ja": "惑星・軌道・大気外力", "en": "Planetary & Orbital Forcing"},
    "icesheet": {"ja": "動的氷床・加速設定", "en": "Dynamic Ice Sheet"},
    "socioecon": {"ja": "内生社会経済・LLM政治結合 (HESM)", "en": "Socioeconomics & Governance (HESM)"},
    "output": {"ja": "出力ファイル・時間間隔", "en": "Output Streams & Cadence"},
    "constants": {"ja": "基礎物理定数", "en": "Fundamental Constants"},
    "radiation": {"ja": "4バンド放射パラメータ", "en": "4-Band Radiation"},
    "microphysics": {"ja": "KR03 雲微物理", "en": "Cloud Microphysics"},
    "turbulence": {"ja": "MYNN 2.5 / RSL 乱流", "en": "Turbulence & RSL"},
    "surface": {"ja": "陸面土壌・積雪・海氷", "en": "Surface & Cryosphere"},
    "biosphere": {"ja": "Two-Leaf EEO 植生", "en": "EEO Biosphere"},
    "ocean_ekman": {"ja": "1.5層エクマン海洋", "en": "Ekman Ocean"},
    "orography": {"ja": "山岳重力波ドラッグ", "en": "Orographic Drag"},
    "gravity_wave": {"ja": "非地形性重力波 (対流・前線)", "en": "Non-Orographic GWD"},
    "icesheet_physics": {"ja": "SIA 氷床物理定数", "en": "SIA Ice-Sheet Physics"},
    "dust": {"ja": "鉱物ダスト", "en": "Mineral Dust"},
    "aerosols": {"ja": "自然・人為起源エアロゾル", "en": "Natural & Anthro Aerosols"},
    "land_carbon": {"ja": "陸域炭素・窒素・山火事", "en": "Land Carbon & Wildfire"},
    "ocean_bgc": {"ja": "3D 海洋生態系・炭酸系", "en": "3D Ocean BGC"},
    "ozone_chemistry": {"ja": "予報オゾン化学", "en": "Prognostic Ozone Chemistry"},
    "lakes": {"ja": "動的湖沼 (FLake)", "en": "Dynamic Lakes (FLake)"},
    "lightning": {"ja": "発雷・LNOx・スプライト", "en": "Lightning & Red Sprites"},
    "mesosphere": {"ja": "中間圏分子拡散・NOx", "en": "Mesosphere Diffusion & NOx"},
    "water_isotopes": {"ja": "水安定同位体", "en": "Stable Water Isotopes"},
    "ossp": {"ja": "オンライン自己蒸留 (OSSP)", "en": "OSSP Self-Distillation"},
}
