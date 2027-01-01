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
from aoba import lightning_explicit as _lgte
from aoba import mesosphere as _meso
from aoba import microphysics as _mp
from aoba import microphysics_6class as _mp6
from aoba import ocean_bgc as _obgc
from aoba import ocean_ekman as _ocn
from aoba import ocean_ogcm as _ogcm
from aoba import orography as _oro
from aoba import ozone_chemistry as _o3chem
from aoba import seaice_evp as _evp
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
    cmip7_daily_enabled: bool = False           # Optional CMIP7 daily stream (`cmip7_daily.zarr`: MJO/extremes/storm tracks)
    cmip7_cosp_enabled: bool = False            # Optional GPU-native AOBA-COSP2 satellite simulators (CALIPSO/ISCCP/MODIS/CloudSat)
    highfreq_enabled: bool = True               # Enable high-frequency (e.g. 1-hourly) convective/wave Zarr streams (`highfreq.zarr`, `zonal_waves.zarr`)
    highfreq_interval_hours: float = 3.0        # Output cadence [hours] for `highfreq.zarr` and `zonal_waves.zarr` (3.0 h = 8x/day; IMERG diurnal & high-freq GW)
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
        "cloud_lw_inhomog_ratio": (C, "CLOUD_LW_INHOMOG_RATIO"),
        "rad_snow_opt_frac": (C, "RAD_SNOW_OPT_FRAC"),
        "rad_re_snow_um": (C, "RAD_RE_SNOW_UM"),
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
        "kk00_auto_coef_les": (_mp, "KK00_AUTO_COEF_LES"),
        "kk00_scale_exp": (_mp, "KK00_SCALE_EXP"),
        "kk00_6c_scale_exp": (_mp6, "KK00_6C_SCALE_EXP"),
        "kk00_6c_accr_coef": (_mp6, "KK00_6C_ACCR_COEF"),
        "kk00_6c_accr_exp": (_mp6, "KK00_6C_ACCR_EXP"),
        "kk00_6c_nc_exp_crm": (_mp6, "KK00_6C_NC_EXP_CRM"),
        "liq_disp_kappa": (_mp, "LIQ_DISP_KAPPA"),
        "re_liq_min_um": (_mp, "RE_LIQ_MIN_UM"),
        "re_liq_max_um": (_mp, "RE_LIQ_MAX_UM"),
        "re_ice_min_um": (_mp, "RE_ICE_MIN_UM"),
        "re_ice_max_um": (_mp, "RE_ICE_MAX_UM"),
        "inp_min_het_m3": (_mp, "INP_MIN_HET_M3"),
        "mp6_subgrid_drh_base": (_mp6, "SUBGRID_DRH_6C_BASE"),
        "mp6_k_wbf_coef": (_mp6, "K_WBF_COEF"),
        "mp6_imm_freeze_rate": (_mp6, "IMM_FREEZE_RATE"),
        "mp6_imm_freeze_slope": (_mp6, "IMM_FREEZE_SLOPE"),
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
        "cool_skin_max_k": (_sfc, "COOL_SKIN_MAX_K"),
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
        "alb_seaice_cold_vis": (_sfc, "ALB_SEAICE_COLD_VIS"),
        "alb_seaice_cold_nir": (_sfc, "ALB_SEAICE_COLD_NIR"),
        "snicar_bc_abs_m2kg": (_sfc, "SNICAR_BC_ABS_M2KG"),
        "snicar_dust_abs_m2kg": (_sfc, "SNICAR_DUST_ABS_M2KG"),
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
        "kpp_pp_tail_nu0": (_ogcm, "KPP_PP_TAIL_NU0"),
        "tidal_e0_wm2": (_ogcm, "TIDAL_E0_WM2"),
        "sw_pen_zeta2_m": (_ogcm, "SW_PEN_ZETA2_M"),
        "kappa_v_bg": (_ogcm, "KAPPA_V_BG"),
        "kappa_v_abyss": (_ogcm, "KAPPA_V_ABYSS"),
        "seaice_h_ridge_m": (_ogcm, "SEAICE_H_RIDGE_M"),
        "gm_slope_max": (_ogcm, "GM_SLOPE_MAX"),
        "gm_slope_taper_c": (_ogcm, "GM_SLOPE_TAPER_C"),
        "gm_slope_taper_d": (_ogcm, "GM_SLOPE_TAPER_D"),
        "kpp_kv_max": (_ogcm, "KPP_KV_MAX"),
        "shear_ri_0": (_ogcm, "SHEAR_RI_0"),
        "tidal_zeta_m": (_ogcm, "TIDAL_ZETA_M"),
        "c_drag_bot": (_ogcm, "C_DRAG_BOT"),
        "sw_pen_r": (_ogcm, "SW_PEN_R"),
        "sw_pen_zeta1_m": (_ogcm, "SW_PEN_ZETA1_M"),
        "evp_p_star": (_evp, "EVP_P_STAR"),
        "c_h_ice_ocn": (_sfc, "C_H_ICE_OCN"),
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
        "ngwd_bg_eff_factor": (_gwd, "NGWD_BG_EFF_FACTOR"),
        "ngwd_doppler_spread_ms": (_gwd, "NGWD_DOPPLER_SPREAD_MS"),
        "ngwd_conv_depth_scale": (_gwd, "NGWD_CONV_DEPTH_SCALE"),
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
        "v_dep_dust_fine": (_dust, "V_DEP_DUST_FINE"),
        "v_dep_dust_coarse": (_dust, "V_DEP_DUST_COARSE"),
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
        "bc_age_tau_days": (_aero, "BC_AGE_TAU_DAYS"),
        "bc_inp_scale": (_aero, "BC_INP_SCALE"),
        "bvoc_soa_base_kgm2s": (_aero, "BVOC_SOA_BASE_KGM2S"),
        "mam4_aging_n_crit": (_aero, "MAM4_AGING_N_CRIT"),
        "rainout_l_cloud_mode": (_aero, "RAINOUT_L_CLOUD_MODE"),
        "rainout_l_min_kgm3": (_aero, "RAINOUT_L_MIN"),
        "rainout_l_max_kgm3": (_aero, "RAINOUT_L_MAX"),
        "rainout_k_min_s": (_aero, "RAINOUT_K_MIN_S"),
        "rainout_fcld_min": (_aero, "RAINOUT_FCLD_MIN"),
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
        "bnf_sym_max_yr": (_lc, "BNF_SYM_MAX_YR"),
        "bnf_cost_s": (_lc, "BNF_COST_S"),
        "bnf_max_npp_frac": (_lc, "BNF_MAX_NPP_FRAC"),
        "resp_growth_frac": (_lc, "RESP_GROWTH_FRAC"),
        "r_maint_sap_yr": (_lc, "R_MAINT_SAP_YR"),
        "r_maint_root_yr": (_lc, "R_MAINT_ROOT_YR"),
        "cn_soil_target": (_lc, "CN_SOIL_TARGET"),
        "n_retrans_leaf": (_lc, "N_RETRANS_LEAF"),
        "n_leach_rate_yr": (_lc, "N_LEACH_RATE_YR"),
        "n_denit_rate_yr": (_lc, "N_DENIT_RATE_YR"),
        "fire_ros_base_m_min": (_lc, "FIRE_ROS_BASE_M_MIN"),
        "fire_max_duration_min": (_lc, "FIRE_MAX_DURATION_MIN"),
        "fire_cg_ema_days": (_lc, "FIRE_CG_EMA_DAYS"),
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
        "flexpft_alpha_i": (_obgc, "FLEXPFT_ALPHA_I"),
        "flexpft_a0_hat": (_obgc, "FLEXPFT_A0_HAT"),
        "zoo_g_max_d": (_obgc, "ZOO_G_MAX_D"),
        "zoo_k_graze": (_obgc, "ZOO_K_GRAZE"),
        "f_det_export": (_obgc, "F_DET_EXPORT"),
        "det_martin_b": (_obgc, "DET_MARTIN_B"),
        "fe_half_sat_nm": (_obgc, "FE_HALF_SAT_NM"),
        "fe_ligand_nm": (_obgc, "FE_LIGAND_NM"),
        "fe_sed_flux_surf": (_obgc, "FE_SED_FLUX_SURF"),
        "mloop_bge_0": (_obgc, "MLOOP_BGE_0"),
    },
    "ozone_chemistry": {
        "psc_temp_k": (_o3chem, "PSC_TEMP_K"),
        "trop_bg_prod_s": (_o3chem, "TROP_BG_PROD_S"),
        "trop_ho2_sink_s": (_o3chem, "TROP_HO2_SINK_S"),
        "lnox_o3_prod_eff": (_o3chem, "LNOX_O3_PROD_EFF"),
        "fire_o3_prod_eff": (_o3chem, "FIRE_O3_PROD_EFF"),
        "vd_o3_ocean": (_o3chem, "VD_O3_OCEAN"),
        "vd_o3_canopy_stom": (_o3chem, "VD_O3_CANOPY_STOM"),
        "ch4_h2o_yield": (_o3chem, "CH4_H2O_YIELD"),
        "psc_loss_tau_days": (_o3chem, "PSC_LOSS_TAU_DAYS"),
        "vd_o3_bare_snow": (_o3chem, "VD_O3_BARE_SNOW"),
        "vd_o3_canopy_cutic": (_o3chem, "VD_O3_CANOPY_CUTIC"),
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
        "lgt_e_crit_sl": (_lgte, "E_CRIT_SEA_LEVEL"),
        "lgt_extent_frac": (_lgte, "E_DISCHARGE_EXTENT_FRAC"),
        "lgt_neut_frac": (_lgte, "DISCHARGE_NEUT_FRAC"),
        "lgt_dq_max_c": (_lgte, "DQ_MAX_TAKAHASHI_C"),
        "lgt_rebound_frac": (_lgte, "REBOUND_FRAC_GI"),
        "lgt_tau_ion_s": (_lgte, "TAU_ION_RELAX_S"),
        "lgt_z_cg_max_m": (_lgte, "Z_CG_CHANNEL_MAX_M"),
        "lgt_q_break_c_m3": (_lgte, "Q_BREAK_C_M3"),
        "lgt_q_safety_clamp": (_lgte, "Q_CHG_SAFETY_VALVE_C_M3"),
        "lgt_rar_half": (_lgte, "RAR_HALF_G_M2S"),
        "lgt_w_charge_half_ref": (_lgte, "W_CHARGE_HALF_REF_MS"),
        "lgt_nc_charge_half": (_lgte, "NC_CHARGE_HALF_M3"),
        "lgt_q_per_flash": (_lgte, "Q_CHARGE_PER_FLASH_C"),
    },
    "mesosphere": {
        "q_co2_nlte_scale_ks": (_meso, "Q_CO2_NLTE_SCALE_KS"),
        "q_uv_o3_hartley_ks": (_meso, "Q_UV_O3_HARTLEY_KS"),
        "q_uv_o2_sr_ks": (_meso, "Q_UV_O2_SR_KS"),
        "j_no_phot_max_s": (_meso, "J_NO_PHOT_MAX_S"),
        "epp_nox_polar_mol_m2s": (_meso, "EPP_NOX_POLAR_MOL_M2S"),
        "nlc_s_ice_crit": (_meso, "NLC_S_ICE_CRIT"),
    },
    "water_isotopes": {
        "k_kin_18o_smooth": (_iso, "K_KIN_18O_SMOOTH"),
        "k_kin_hdo": (_iso, "K_KIN_HDO"),
        "u10_rough_switch_ms": (_iso, "U10_ROUGH_SWITCH_MS"),
        "k_kin_18o_soil": (_iso, "K_KIN_18O_SOIL"),
        "diff_ratio_18o": (_iso, "DIFF_RATIO_18O"),
        "diff_ratio_hdo": (_iso, "DIFF_RATIO_HDO"),
        "iso_ice_supersat_slope": (_iso, "ISO_ICE_SUPERSAT_SLOPE"),
        "iso_rain_reevap_kgm2s": (_iso, "ISO_RAIN_REEVAP_KGM2S"),
    },
    "ossp": {
        "crm_distill_closure_version": (_ossp, "CRM_DISTILL_CLOSURE_VERSION"),
    },
}

# Exact section keys mapping to `AOBAConfig` and `OutputConfig`
_GRID_KEYS: tuple[str, ...] = (
    "glevel", "domain_mode", "planar_nx", "planar_ny", "planar_dx", "planar_lat_deg", "planar_surface", "planar_sst_k", "planar_beta_plane", "planar_ocean_depth_m",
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
    "enable_crm_rk3_tracer_transport",
    "enable_crm_ws3_vertical_momentum",
    "enable_scvt_ws3_vertical_momentum",
    "enable_conv_cmt",
    "cmt_pg_factor",
    "crm_orientation_mode",
    "enable_crm_self_distill", "enable_rad_self_distill", "enable_distill_shadow_diag",
    "crm_distill_stride", "crm_distill_warmup_steps",
    "crm_distill_dwell_steps", "crm_distill_hidden_dim", "crm_distill_replay_size",
    "enable_dust", "dust_emis_factor",
    "h_ml_ocean", "ocean_mode", "ocean_grid_mode", "amip_sst_path", "amip_sst_offset_k", "ogcm_forcing_path", "ogcm_sss_restore_days", "ocean_glevel", "ocean_device", "ocean_nz", "ocean_stride", "ocean_bgc_stride", "enable_seaice_drift", "enable_ocean_bgc",
    "enable_river_routing", "enable_land_carbon", "enable_land_nitrogen", "enable_lightning", "lightning_scheme", "enable_red_sprites",
    "enable_fire_veg_feedback", "enable_seaice_evp_itd", "enable_seaice_fct_advection", "enable_ogcm_fct_zstar",
    "enable_ogcm_ws3_vertical_momentum",
    "enable_ogcm_scale_aware_gm", "gm_fn10_gamma", "gm_eddy_tau_days", "enable_ogcm_scale_aware_redi", "enable_microsurface_24", "enable_ogcm_submeso", "enable_ogcm_tidal_mixing",
    "enable_current_rel_wind", "enable_natural_aerosols", "enable_anthro_aerosols",
    "anthro_aerosol_scenario", "anthro_aerosol_path", "enable_anthro_ndep", "enable_aerosol_rad_forcing",
    "enable_snow_bc_darkening", "enable_bgc_fe_lnox_coupling", "enable_bvoc_soa",
    "enable_aerosol_convective_transport", "enable_aerosol_rainout", "enable_aerosol_budget", "enable_radionuclide_tracers", "enable_so2_tracer",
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
    "cmip_scenario",
    "enable_maml_urban", "urban_canopy_mode", "urban_impervious_frac",
    "urban_h_bld_m", "urban_h_over_w", "urban_lambda_p",
    "urban_puddle_max_mm", "planar_urban_sponge_km",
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
    "enable_hesm_urban",
)
_OSSP_CFG_KEYS: tuple[str, ...] = (
    "enable_async_teacher_crm",
    "async_teacher_stride",
    "async_teacher_coldstart_updates",
)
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
                if sec == "aerosols" and k == "rainout_l_cloud_mode":
                    val = str(val).strip().lower()
                    if val not in ("prognostic", "temperature"):
                        raise ValueError(f"Invalid aerosols.rainout_l_cloud_mode={val!r}; expected 'prognostic' or 'temperature'")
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
    _aero.recompute_derived_constants()
    _iso.recompute_derived_constants()
    _o3chem.sync_ozone_time_constants()
    from aoba.planetary_presets import sync_annual_time_constants

    sync_annual_time_constants()
    sync_rebound_constants()


def reset_default_parameters() -> None:
    """Restore all `src/aoba/*` physics constants back to factory defaults."""
    apply_module_parameters(default_config_dict())


def build_configs_from_dict(cfg_dict: dict[str, dict[str, Any]], apply_modules: bool = True) -> tuple[AOBAConfig, OutputConfig]:
    """Instantiate `(AOBAConfig, OutputConfig)` from a merged config dict and apply module parameters."""
    from aoba.cmip7_scenarios import sync_cmip_scenario_dict

    exp_keys_set = frozenset(getattr(cfg_dict, "explicit_keys", ()))
    sync_cmip_scenario_dict(cfg_dict, exp_keys_set)
    if apply_modules:
        apply_module_parameters(cfg_dict)
    g = cfg_dict.get("grid", {})
    f = cfg_dict.get("forcing", {})
    ic = cfg_dict.get("icesheet", {})
    se = cfg_dict.get("socioecon", {})
    os_s = cfg_dict.get("ossp", {})
    o = cfg_dict.get("output", {})
    exp_keys = tuple(sorted(exp_keys_set))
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


# ---------------------------------------------------------------------------
# Two-Layer Canonical Architecture: 7 AOBA-* Modes x Orthogonal Experiments
# ---------------------------------------------------------------------------

_CONFIG_ROOT = Path(__file__).resolve().parents[2] / "config"

MODE_CATALOG: dict[str, dict[str, Any]] = {
    "aoba_esm": {
        "display": "AOBA-ESM",
        "label_ja": "AOBA-ESM（AG6 + OG7 フル結合 ESM）",
        "label_en": "AOBA-ESM (AG6 + OG7 Full Coupled ESM)",
        "desc_ja": "標準長期積分向けの物理・生物地球化学フル結合地球システムモデル。",
        "desc_en": "Standard multi-decadal physical and biogeochemical coupled Earth System Model.",
        "path": _CONFIG_ROOT / "modes" / "aoba_esm.toml",
        "aliases": ("esm", "aoba-esm"),
    },
    "aoba_hesm": {
        "display": "AOBA-HESM",
        "label_ja": "AOBA-HESM（ESM + 数理社会経済・内生排出）",
        "label_en": "AOBA-HESM (ESM + Heuristic Socioeconomics)",
        "desc_ja": "決定論ルール統治による内生社会経済・人口・電源・排出量駆動モデル。",
        "desc_en": "Emissions-driven ESM coupled to endogenous socioeconomics with heuristic governance.",
        "path": _CONFIG_ROOT / "modes" / "aoba_hesm.toml",
        "aliases": ("hesm", "aoba-hesm"),
    },
    "aoba_aesm": {
        "display": "AOBA-AESM",
        "label_ja": "AOBA-AESM（ESM + 社会経済 + ローカル Gemma 4 AI政府）",
        "label_en": "AOBA-AESM (Agentic ESM + Local Gemma 4 Governance)",
        "desc_ja": "記憶・観測ツール・多国間サミットを備える自律 AI 国家内閣結合モデル。",
        "desc_en": "Agentic Earth System Model with local Gemma 4 national cabinets and diplomacy.",
        "path": _CONFIG_ROOT / "modes" / "aoba_aesm.toml",
        "aliases": ("aesm", "aoba-aesm"),
    },
    "aoba_hr": {
        "display": "AOBA-HR",
        "label_ja": "AOBA-HR（AG8 + OG9 高解像度物理 AOGCM, 2-GPU）",
        "label_en": "AOBA-HR (AG8 + OG9 High-Res Physical AOGCM, 2-GPU)",
        "desc_ja": "渦解像海洋と高解像度大気を2-GPU分割で結合した物理 AOGCM（非O₃ BGCオフ）。",
        "desc_en": "Eddy-resolving physical AOGCM with automatic 2-GPU atmosphere–ocean split.",
        "path": _CONFIG_ROOT / "modes" / "aoba_hr.toml",
        "aliases": ("hr", "aoba-hr"),
    },
    "aoba_edu": {
        "display": "AOBA-EDU",
        "label_ja": "AOBA-EDU（AG4 + OG4 軽量教育用 ESM）",
        "label_en": "AOBA-EDU (AG4 + OG4 Lightweight Educational ESM)",
        "desc_ja": "ノート PC や講義実習で高速動作する軽量結合 ESM。",
        "desc_en": "Lightweight coupled ESM designed for laptops and classroom exploration.",
        "path": _CONFIG_ROOT / "modes" / "aoba_edu.toml",
        "aliases": ("edu", "aoba-edu"),
    },
    "aoba_agcrm": {
        "display": "AOBA-AGCRM",
        "label_ja": "AOBA-AGCRM（OSSPなし陽的全球雲解像・大気単体）",
        "label_en": "AOBA-AGCRM (Explicit Global Cloud-Resolving, Atmos-Only)",
        "desc_ja": "埋め込み CRM・OSSP を用いずに全球雲対流を陽に解像する大気単体構成。",
        "desc_en": "Explicit global cloud-resolving atmosphere-only configuration without OSSP.",
        "path": _CONFIG_ROOT / "modes" / "aoba_agcrm.toml",
        "aliases": ("agcrm", "aoba-agcrm", "gcrm"),
    },
    "aoba_arm": {
        "display": "AOBA-ARM",
        "label_ja": "AOBA-ARM（二重周期平面六角・大気領域モデル）",
        "label_en": "AOBA-ARM (Planar Hexagonal Atmospheric Regional Model)",
        "desc_ja": "AOBA 標準力学・物理を正六角形二重周期領域上で動かす領域モデル。",
        "desc_en": "Doubly-periodic planar hexagonal Voronoi regional counterpart of AOBA.",
        "path": _CONFIG_ROOT / "modes" / "aoba_arm.toml",
        "aliases": ("arm", "aoba-arm", "ossp-rm", "sp-rm"),
    },
    "aoba_rcrm": {
        "display": "AOBA-RCRM",
        "label_ja": "AOBA-RCRM（OSSPなし二重周期平面六角・領域雲解像モデル）",
        "label_en": "AOBA-RCRM (Explicit Regional Cloud-Resolving, Planar Hex)",
        "desc_ja": "埋め込み CRM・OSSP を用いず、正六角形二重周期領域上で台風や深対流を陽に解像する領域 CRM 構成。",
        "desc_en": "Explicit cloud-resolving regional model on a doubly-periodic hexagonal Voronoi domain without OSSP.",
        "path": _CONFIG_ROOT / "modes" / "aoba_rcrm.toml",
        "aliases": ("rcrm", "aoba-rcrm", "regional-crm"),
    },
    "aoba_orm": {
        "display": "AOBA-ORM",
        "label_ja": "AOBA-ORM（平面六角閉鎖海盆・海洋領域モデル）",
        "label_en": "AOBA-ORM (Planar Hexagonal Ocean Regional Model)",
        "desc_ja": "3D OGCM（B–Cハイブリッド六角形ボロノイ格子）を平面六角閉鎖海盆・β平面上で単体実行する海洋領域モデル。",
        "desc_en": "Standalone 3D OGCM (B–C hybrid hexagonal Voronoi) on a planar hexagonal closed basin and beta-plane.",
        "path": _CONFIG_ROOT / "modes" / "aoba_orm.toml",
        "aliases": ("orm", "aoba-orm", "ocean-regional"),
    },
}

_ALL_GLOBAL_MODES = ("aoba_esm", "aoba_hesm", "aoba_aesm", "aoba_hr", "aoba_edu")
_PHYS_GLOBAL_MODES = ("aoba_esm", "aoba_hr", "aoba_edu")
_BGC_GLOBAL_MODES = ("aoba_esm", "aoba_edu")

EXPERIMENT_CATALOG: dict[str, dict[str, Any]] = {
    # Class A: Planetary & initial-era conditions
    "picontrol_1850": {
        "kind": "planetary_init",
        "compatible_modes": _ALL_GLOBAL_MODES,
        "label_ja": "piControl (1850年初期・軌道)",
        "label_en": "piControl (1850 Era & Orbit)",
        "path": _CONFIG_ROOT / "experiments" / "picontrol_1850.toml",
    },
    "present_day": {
        "kind": "planetary_init",
        "compatible_modes": _ALL_GLOBAL_MODES,
        "label_ja": "現在気候 (2025年初期)",
        "label_en": "Present Day (2025 Era)",
        "path": _CONFIG_ROOT / "experiments" / "present_day.toml",
    },
    "green_sahara_6ka": {
        "kind": "planetary_init",
        "compatible_modes": _ALL_GLOBAL_MODES,
        "label_ja": "完新世中期 6ka 緑のサハラ",
        "label_en": "Mid-Holocene 6 ka Green Sahara",
        "path": _CONFIG_ROOT / "experiments" / "green_sahara_6ka.toml",
    },
    "pangaea_250ma": {
        "kind": "planetary_init",
        "compatible_modes": _ALL_GLOBAL_MODES,
        "label_ja": "250Ma パンゲア超大陸",
        "label_en": "250 Ma Pangaea Supercontinent",
        "path": _CONFIG_ROOT / "experiments" / "pangaea_250ma.toml",
    },
    "aquaplanet": {
        "kind": "planetary_init",
        "compatible_modes": ("aoba_esm", "aoba_hr", "aoba_edu", "aoba_agcrm"),
        "label_ja": "理想化水惑星 (Aquaplanet)",
        "label_en": "Idealized Aquaplanet",
        "path": _CONFIG_ROOT / "experiments" / "aquaplanet.toml",
    },
    # Class B: Prescribed anthropogenic pathways (incompatible with endogenous HESM/AESM)
    "cmip7_1pctco2": {
        "kind": "prescribed_pathway",
        "compatible_modes": _PHYS_GLOBAL_MODES,
        "label_ja": "CMIP7 1pctCO₂ (年1%漸増)",
        "label_en": "CMIP7 1pctCO₂ (+1%/yr)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_1pctco2.toml",
    },
    "cmip7_abrupt4xco2": {
        "kind": "prescribed_pathway",
        "compatible_modes": _PHYS_GLOBAL_MODES,
        "label_ja": "CMIP7 abrupt-4×CO₂",
        "label_en": "CMIP7 abrupt-4×CO₂",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_abrupt4xco2.toml",
    },
    "cmip7_historical": {
        "kind": "prescribed_pathway",
        "compatible_modes": _PHYS_GLOBAL_MODES,
        "label_ja": "CMIP7 historical (1850–2024)",
        "label_en": "CMIP7 historical (1850–2024)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_historical.toml",
    },
    "cmip7_esm_hist": {
        "kind": "prescribed_pathway",
        "compatible_modes": _BGC_GLOBAL_MODES,
        "label_ja": "CMIP7 esm-hist (排出駆動歴史, 1850–2024)",
        "label_en": "CMIP7 esm-hist (Emissions-Driven Hist.)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_esm_hist.toml",
    },
    "cmip7_amip": {
        "kind": "prescribed_pathway",
        "compatible_modes": ("aoba_esm", "aoba_hr", "aoba_edu", "aoba_agcrm"),
        "label_ja": "CMIP7 AMIP (規定 SST)",
        "label_en": "CMIP7 AMIP (Prescribed SST)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_amip.toml",
    },
    "cmip7_piclim_control": {
        "kind": "prescribed_pathway",
        "compatible_modes": ("aoba_esm", "aoba_hr", "aoba_edu", "aoba_agcrm"),
        "label_ja": "RFMIP piClim-control (固定 1850 SST)",
        "label_en": "RFMIP piClim-control (Fixed 1850 SST)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_piclim_control.toml",
    },
    "cmip7_piclim_4xco2": {
        "kind": "prescribed_pathway",
        "compatible_modes": ("aoba_esm", "aoba_hr", "aoba_edu", "aoba_agcrm"),
        "label_ja": "RFMIP piClim-4×CO₂ (ERF)",
        "label_en": "RFMIP piClim-4×CO₂ (ERF)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_piclim_4xco2.toml",
    },
    "cmip7_piclim_aer": {
        "kind": "prescribed_pathway",
        "compatible_modes": ("aoba_esm", "aoba_hr", "aoba_edu", "aoba_agcrm"),
        "label_ja": "RFMIP piClim-aer (2014 エアロゾル ERF)",
        "label_en": "RFMIP piClim-aer (2014 Aerosol ERF)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_piclim_aer.toml",
    },
    "cmip7_piclim_ghg": {
        "kind": "prescribed_pathway",
        "compatible_modes": ("aoba_esm", "aoba_hr", "aoba_edu", "aoba_agcrm"),
        "label_ja": "RFMIP piClim-ghg (2014 GHG ERF)",
        "label_en": "RFMIP piClim-ghg (2014 GHG ERF)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_piclim_ghg.toml",
    },
    "cmip7_piclim_anthro": {
        "kind": "prescribed_pathway",
        "compatible_modes": ("aoba_esm", "aoba_hr", "aoba_edu", "aoba_agcrm"),
        "label_ja": "RFMIP piClim-anthro (2014 全人為起源 ERF)",
        "label_en": "RFMIP piClim-anthro (2014 Total Anthro ERF)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_piclim_anthro.toml",
    },
    "cmip7_vl": {
        "kind": "prescribed_pathway",
        "compatible_modes": _PHYS_GLOBAL_MODES,
        "label_ja": "ScenarioMIP-CMIP7 vl (濃度駆動)",
        "label_en": "ScenarioMIP-CMIP7 vl (Conc.)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_vl.toml",
    },
    "cmip7_m": {
        "kind": "prescribed_pathway",
        "compatible_modes": _PHYS_GLOBAL_MODES,
        "label_ja": "ScenarioMIP-CMIP7 m (濃度駆動)",
        "label_en": "ScenarioMIP-CMIP7 m (Conc.)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_m.toml",
    },
    "cmip7_h": {
        "kind": "prescribed_pathway",
        "compatible_modes": _PHYS_GLOBAL_MODES,
        "label_ja": "ScenarioMIP-CMIP7 h (濃度駆動)",
        "label_en": "ScenarioMIP-CMIP7 h (Conc.)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_h.toml",
    },
    "cmip7_esm_vl": {
        "kind": "prescribed_pathway",
        "compatible_modes": _BGC_GLOBAL_MODES,
        "label_ja": "ScenarioMIP-CMIP7 esm-vl (排出駆動)",
        "label_en": "ScenarioMIP-CMIP7 esm-vl (Emis.)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_esm_vl.toml",
    },
    "cmip7_esm_m": {
        "kind": "prescribed_pathway",
        "compatible_modes": _BGC_GLOBAL_MODES,
        "label_ja": "ScenarioMIP-CMIP7 esm-m (排出駆動)",
        "label_en": "ScenarioMIP-CMIP7 esm-m (Emis.)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_esm_m.toml",
    },
    "cmip7_ssp245": {
        "kind": "prescribed_pathway",
        "compatible_modes": _PHYS_GLOBAL_MODES,
        "label_ja": "CMIP6 互換 SSP2-4.5 (濃度駆動)",
        "label_en": "Legacy CMIP6 SSP2-4.5 (Conc.)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_ssp245.toml",
    },
    "cmip7_esm_ssp245": {
        "kind": "prescribed_pathway",
        "compatible_modes": _BGC_GLOBAL_MODES,
        "label_ja": "CMIP6 互換 esm-SSP2-4.5 (排出駆動)",
        "label_en": "Legacy CMIP6 esm-SSP2-4.5 (Emis.)",
        "path": _CONFIG_ROOT / "experiments" / "cmip7_esm_ssp245.toml",
    },
    # Class C: Regional AOBA-ARM / AOBA-RCRM experiments
    "rce_nonrot": {
        "kind": "regional_arm",
        "compatible_modes": ("aoba_arm", "aoba_rcrm"),
        "label_ja": "非回転 RCE (f = 0, SST = 300 K)",
        "label_en": "Non-Rotating RCE (f = 0, SST = 300 K)",
        "path": _CONFIG_ROOT / "experiments" / "rce_nonrot.toml",
    },
    "rce_tc_20n": {
        "kind": "regional_arm",
        "compatible_modes": ("aoba_arm", "aoba_rcrm"),
        "label_ja": "回転 RCE (20°N, SST = 300 K)",
        "label_en": "Rotating RCE (20°N, SST = 300 K)",
        "path": _CONFIG_ROOT / "experiments" / "rce_tc_20n.toml",
    },
    "rce_tc_20n_hr": {
        "kind": "regional_arm",
        "compatible_modes": ("aoba_arm",),
        "label_ja": "高解像度回転 RCE (128×128, 20°N)",
        "label_en": "High-Res Rotating RCE (128×128, 20°N)",
        "path": _CONFIG_ROOT / "experiments" / "rce_tc_20n_hr.toml",
    },
    "urban_island": {
        "kind": "regional_arm",
        "compatible_modes": ("aoba_arm", "aoba_rcrm"),
        "label_ja": "都市ヒートアイランド (SLUCM-BEM)",
        "label_en": "Urban Heat Island (SLUCM-BEM)",
        "path": _CONFIG_ROOT / "experiments" / "urban_island.toml",
    },
    # Class D: Regional AOBA-ORM experiments
    "double_gyre": {
        "kind": "regional_orm",
        "compatible_modes": ("aoba_orm",),
        "label_ja": "理想化 Double-Gyre (OG7相当 64×64, Δx ≈ 60 km)",
        "label_en": "Idealized Double-Gyre (OG7-equiv. 64×64, dx ≈ 60 km)",
        "path": _CONFIG_ROOT / "experiments" / "double_gyre.toml",
    },
    "double_gyre_hr": {
        "kind": "regional_orm",
        "compatible_modes": ("aoba_orm",),
        "label_ja": "高解像度 Double-Gyre (OG9相当 256×256, Δx ≈ 15 km)",
        "label_en": "High-Res Double-Gyre (OG9-equiv. 256×256, dx ≈ 15 km)",
        "path": _CONFIG_ROOT / "experiments" / "double_gyre_hr.toml",
    },
}


def resolve_mode_key(raw: str) -> str:
    """Resolve mode name/alias (e.g. 'AOBA-AESM', 'aesm', 'aoba_aesm') to canonical key."""
    s = str(raw or "").strip().lower().replace("-", "_")
    if s in MODE_CATALOG:
        return s
    s_hy = s.replace("_", "-")
    for key, meta in MODE_CATALOG.items():
        if s in meta["aliases"] or s_hy in meta["aliases"]:
            return key
    raise ValueError(f"Unknown AOBA mode {raw!r}. Valid modes: {sorted(MODE_CATALOG.keys())}")


def is_mode_experiment_compatible(mode_key: str, exp_key: str) -> tuple[bool, str]:
    """Return `(compatible, reason)` for pairing `mode_key` with `exp_key`."""
    mk = resolve_mode_key(mode_key)
    ek = str(exp_key or "").strip().lower().replace("-", "_")
    if ek not in EXPERIMENT_CATALOG:
        return False, f"Unknown experiment {exp_key!r}. Valid: {sorted(EXPERIMENT_CATALOG.keys())}"
    emeta = EXPERIMENT_CATALOG[ek]
    compat = tuple(emeta["compatible_modes"])
    if mk in compat:
        return True, ""
    if mk in ("aoba_hesm", "aoba_aesm") and emeta["kind"] == "prescribed_pathway":
        return (
            False,
            f"{MODE_CATALOG[mk]['display']} computes human emissions and LULCC endogenously; "
            f"prescribed pathway {ek!r} is restricted to physical/BGC modes.",
        )
    if ek == "aquaplanet" and mk in ("aoba_hesm", "aoba_aesm"):
        return False, f"{MODE_CATALOG[mk]['display']} requires land nations and cannot run on aquaplanet."
    if emeta["kind"] == "regional_arm" and mk not in ("aoba_arm", "aoba_rcrm"):
        return False, f"Regional experiment {ek!r} requires AOBA-ARM or AOBA-RCRM."
    if mk in ("aoba_arm", "aoba_rcrm") and emeta["kind"] != "regional_arm":
        return False, f"{MODE_CATALOG[mk]['display']} requires a regional_arm experiment (got {ek!r})."
    if emeta["kind"] == "regional_orm" and mk != "aoba_orm":
        return False, f"Regional ocean experiment {ek!r} requires AOBA-ORM."
    if mk == "aoba_orm" and emeta["kind"] != "regional_orm":
        return False, f"AOBA-ORM requires a regional_orm experiment (got {ek!r})."
    return (
        False,
        f"Experiment {ek!r} is incompatible with {MODE_CATALOG[mk]['display']}; "
        f"compatible modes: {[MODE_CATALOG[m]['display'] for m in compat]}.",
    )


def compose_mode_and_experiment(
    mode_key: str,
    exp_key: str | None = None,
    overrides: list[str | Path] | None = None,
) -> LoadedConfigDict:
    """Compose `default -> mode -> experiment -> user overrides` enforcing mode ownership invariants."""
    mk = resolve_mode_key(mode_key)
    m_path = Path(MODE_CATALOG[mk]["path"])
    merged = merge_config_dicts(default_config_dict(), tomllib.loads(m_path.read_text(encoding="utf-8")))
    m_se_on = bool(merged.get("socioecon", {}).get("enable_socioecon", False))
    m_gov = str(merged.get("socioecon", {}).get("governance_mode", "heuristic"))

    if exp_key:
        ek = str(exp_key).strip().lower().replace("-", "_")
        ok, reason = is_mode_experiment_compatible(mk, ek)
        if not ok:
            raise ValueError(reason)
        e_path = Path(EXPERIMENT_CATALOG[ek]["path"])
        exp_raw = tomllib.loads(e_path.read_text(encoding="utf-8"))
        # Prevent experiment from clobbering mode-owned switches
        exp_f = dict(exp_raw.get("forcing", {}))
        exp_g = dict(exp_raw.get("grid", {}))
        if m_se_on:
            for k in ("co2_mode", "enable_co2_3d_transport", "enable_prognostic_ch4_n2o", "enable_lulcc", "enable_anthro_aerosols", "enable_anthro_ndep"):
                exp_f.pop(k, None)
        if mk in ("aoba_agcrm", "aoba_rcrm"):
            for k in ("enable_superparam", "enable_crm_self_distill", "enable_rad_self_distill", "enable_distill_shadow_diag", "crm_distill_stride"):
                exp_f.pop(k, None)
            if mk == "aoba_agcrm" and ek == "aquaplanet":
                exp_f["ocean_mode"] = "fixed_sst"
            if mk == "aoba_rcrm":
                exp_g.pop("n_crm_dyn_substeps", None)
                if float(exp_g.get("planar_dx", 0.0) or 0.0) > 0.0 and "dt_host" in exp_g:
                    exp_g["dt_host"] = min(float(exp_g["dt_host"]), 0.006 * float(exp_g["planar_dx"]))
        if mk == "aoba_hr":
            for k in ("enable_ocean_bgc", "enable_land_carbon", "enable_land_nitrogen"):
                exp_f.pop(k, None)
        exp_clean = dict(exp_raw)
        if exp_f:
            exp_clean["forcing"] = exp_f
        if exp_g:
            exp_clean["grid"] = exp_g
        merged = merge_config_dicts(merged, exp_clean)

    # Re-enforce mode ownership invariants before user overrides
    if m_se_on:
        merged["socioecon"]["enable_socioecon"] = True
        merged["socioecon"]["governance_mode"] = m_gov
        merged["forcing"]["co2_mode"] = "prognostic"
        merged["forcing"]["enable_co2_3d_transport"] = True
        merged["forcing"]["enable_prognostic_ch4_n2o"] = True
        merged["forcing"]["enable_lulcc"] = False
        merged["forcing"]["enable_anthro_aerosols"] = False
        merged["forcing"]["enable_anthro_ndep"] = False
    if mk in ("aoba_agcrm", "aoba_rcrm"):
        merged["grid"]["crm_nx"] = 1
        merged["grid"]["crm_ny"] = 1
        merged["forcing"]["crm_sfc_tiles"] = 1
        merged["forcing"]["enable_superparam"] = False
        merged["forcing"]["enable_crm_self_distill"] = False
        merged["forcing"]["enable_rad_self_distill"] = False
        merged["forcing"]["enable_distill_shadow_diag"] = False
        if mk == "aoba_rcrm":
            merged["grid"]["domain_mode"] = "planar_hex"
        if merged["forcing"].get("ocean_mode") not in ("prescribed_sst", "fixed_sst"):
            merged["forcing"]["ocean_mode"] = "prescribed_sst"
    if mk == "aoba_orm":
        merged["grid"]["domain_mode"] = "planar_hex"
        merged["forcing"]["ocean_mode"] = "ogcm_only"
        merged["forcing"]["enable_superparam"] = False
        merged["forcing"]["enable_crm_self_distill"] = False
        merged["forcing"]["enable_rad_self_distill"] = False

    for ov in (overrides or ()):
        ov_raw = tomllib.loads(Path(ov).expanduser().read_text(encoding="utf-8"))
        merged = merge_config_dicts(merged, ov_raw)

    from aoba.cmip7_scenarios import sync_cmip_scenario_dict

    sync_cmip_scenario_dict(merged, merged.explicit_keys)
    return merged
