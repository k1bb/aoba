"""CMIP7 Data Request (v1.2 ESM-BCV) Optional Output Diagnostics & Pressure-Level Interpolation.

Produces CF-1.11 / UGRID-1.0 / CMIP7-compliant monthly Zarr v3 datasets (`cmip7_monthly.zarr`
and fixed grid `cmip7_fx.zarr`) covering the Baseline Climate Variables for Earth System
Modelling (ESM-BCVs) across Atmosphere (2D surface/TOA + 3D `plev19`), Ocean (2D + 3D `olevel`),
Sea Ice, and Land/Biosphere realms.

Disabled by default (`cmip7_output_enabled = false`) during multi-decadal spin-up so zero
extra compute or storage overhead is incurred until production / intercomparison runs.

References
----------
- CMIP7 Data Request v1.2 (WCRP-CMIP, 2025): Baseline Climate Variables for Earth System
  Modelling (ESM-BCVs), standardized `plev19` pressure coordinates, and CF-1.11 sign conventions.

AOBA Formulation Reference: Sec. 12.2 (CMIP7 Data Request v1.2 ESM-BCV Zarr v3 Diagnostics).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any
import numpy as np
import torch
import xarray as xr

from aoba import constants as C
from aoba.biosphere import compute_discrete_crown_clumping
from aoba.scvt_mesh import reconstruct_cell_winds
from aoba import surface as _sfc
from aoba.surface import (
    EMISSIVITY_OCEAN,
    MC_SEAICE_CRIT,
    SOIL_LAYER_DEPTHS,
    SURF_ICESHEET,
    SURF_LAND,
    SURF_OCEAN,
    compute_ocean_albedo_briegleb,
)
from aoba.thermodynamics import diagnose_pressure_temperature, qsat_mixed

if TYPE_CHECKING:
    from aoba.coupled_model import AOBAState

# Official CMIP7 standardized 19 pressure levels [Pa]
CMIP7_PLEV19_PA: tuple[float, ...] = (
    100000.0, 92500.0, 85000.0, 70000.0, 60000.0, 50000.0, 40000.0,
    30000.0, 25000.0, 20000.0, 15000.0, 10000.0, 7000.0, 5000.0,
    3000.0, 2000.0, 1000.0, 500.0, 100.0,
)

# Official CMIP7 variable metadata registry: short_name -> (standard_name, long_name, units, positive, realm)
CMIP7_META: dict[str, tuple[str, str, str, str, str]] = {
    # Atmosphere 2D / Surface & TOA
    "tas": ("air_temperature", "Near-Surface Air Temperature", "K", "", "atmos"),
    "tasmax": ("air_temperature", "Daily Maximum Near-Surface Air Temperature", "K", "", "atmos"),
    "tasmin": ("air_temperature", "Daily Minimum Near-Surface Air Temperature", "K", "", "atmos"),
    "ts": ("surface_temperature", "Surface Skin Temperature", "K", "", "atmos"),
    "ps": ("surface_air_pressure", "Surface Air Pressure", "Pa", "", "atmos"),
    "psl": ("air_pressure_at_mean_sea_level", "Sea Level Pressure", "Pa", "", "atmos"),
    "huss": ("specific_humidity", "Near-Surface Specific Humidity", "1", "", "atmos"),
    "hurs": ("relative_humidity", "Near-Surface Relative Humidity", "%", "", "atmos"),
    "uas": ("eastward_wind", "Eastward Near-Surface Wind", "m s-1", "", "atmos"),
    "vas": ("northward_wind", "Northward Near-Surface Wind", "m s-1", "", "atmos"),
    "sfcWind": ("wind_speed", "Near-Surface Wind Speed", "m s-1", "", "atmos"),
    "pr": ("precipitation_flux", "Precipitation", "kg m-2 s-1", "", "atmos"),
    "prc": ("convective_precipitation_flux", "Convective Precipitation", "kg m-2 s-1", "", "atmos"),
    "prsn": ("snowfall_flux", "Snowfall Flux", "kg m-2 s-1", "", "atmos"),
    "evspsbl": ("water_evapotranspiration_flux", "Evaporation Including Sublimation and Transpiration", "kg m-2 s-1", "", "atmos"),
    "prw": ("atmosphere_mass_content_of_water_vapor", "Water Vapor Path", "kg m-2", "", "atmos"),
    "clwvi": ("atmosphere_mass_content_of_cloud_condensed_water", "Condensed Water Path", "kg m-2", "", "atmos"),
    "clivi": ("atmosphere_mass_content_of_cloud_ice", "Ice Water Path", "kg m-2", "", "atmos"),
    "clt": ("cloud_area_fraction", "Total Cloud Cover Percentage", "%", "", "atmos"),
    "hfss": ("surface_upward_sensible_heat_flux", "Surface Upward Sensible Heat Flux", "W m-2", "up", "atmos"),
    "hfls": ("surface_upward_latent_heat_flux", "Surface Upward Latent Heat Flux", "W m-2", "up", "atmos"),
    "tauu": ("surface_downward_eastward_stress", "Surface Downward Eastward Wind Stress", "Pa", "down", "atmos"),
    "tauv": ("surface_downward_northward_stress", "Surface Downward Northward Wind Stress", "Pa", "down", "atmos"),
    "rsdt": ("toa_incoming_shortwave_flux", "TOA Incident Shortwave Radiation", "W m-2", "down", "atmos"),
    "rsut": ("toa_outgoing_shortwave_flux", "TOA Outgoing Shortwave Radiation", "W m-2", "up", "atmos"),
    "rlut": ("toa_outgoing_longwave_flux", "TOA Outgoing Longwave Radiation", "W m-2", "up", "atmos"),
    "rsds": ("surface_downwelling_shortwave_flux_in_air", "Surface Downwelling Shortwave Radiation", "W m-2", "down", "atmos"),
    "rsus": ("surface_upwelling_shortwave_flux_in_air", "Surface Upwelling Shortwave Radiation", "W m-2", "up", "atmos"),
    "rlds": ("surface_downwelling_longwave_flux_in_air", "Surface Downwelling Longwave Radiation", "W m-2", "down", "atmos"),
    "rlus": ("surface_upwelling_longwave_flux_in_air", "Surface Upwelling Longwave Radiation", "W m-2", "up", "atmos"),
    "rsutcs": ("toa_outgoing_shortwave_flux_assuming_clear_sky", "TOA Outgoing Clear-Sky Shortwave Radiation", "W m-2", "up", "atmos"),
    "rlutcs": ("toa_outgoing_longwave_flux_assuming_clear_sky", "TOA Outgoing Clear-Sky Longwave Radiation", "W m-2", "up", "atmos"),
    "rsdscs": ("surface_downwelling_shortwave_flux_in_air_assuming_clear_sky", "Surface Downwelling Clear-Sky Shortwave Radiation", "W m-2", "down", "atmos"),
    "rldscs": ("surface_downwelling_longwave_flux_in_air_assuming_clear_sky", "Surface Downwelling Clear-Sky Longwave Radiation", "W m-2", "down", "atmos"),
    "sfcWindmax": ("wind_speed", "Daily Maximum Near-Surface Wind Speed", "m s-1", "", "atmos"),
    # Daily 2D pressure-level slices for MJO / storm tracks / blocking / TC diagnostics
    "ua850": ("eastward_wind", "Eastward Wind at 850 hPa", "m s-1", "", "atmos"),
    "ua200": ("eastward_wind", "Eastward Wind at 200 hPa", "m s-1", "", "atmos"),
    "va850": ("northward_wind", "Northward Wind at 850 hPa", "m s-1", "", "atmos"),
    "va200": ("northward_wind", "Northward Wind at 200 hPa", "m s-1", "", "atmos"),
    "ta850": ("air_temperature", "Air Temperature at 850 hPa", "K", "", "atmos"),
    "ta500": ("air_temperature", "Air Temperature at 500 hPa", "K", "", "atmos"),
    "zg500": ("geopotential_height", "Geopotential Height at 500 hPa", "m", "", "atmos"),
    "wap500": ("lagrangian_tendency_of_air_pressure", "Omega (=dp/dt) at 500 hPa", "Pa s-1", "", "atmos"),
    "hus850": ("specific_humidity", "Specific Humidity at 850 hPa", "1", "", "atmos"),
    # Atmosphere 3D on plev19
    "ta": ("air_temperature", "Air Temperature", "K", "", "atmos"),
    "ua": ("eastward_wind", "Eastward Wind", "m s-1", "", "atmos"),
    "va": ("northward_wind", "Northward Wind", "m s-1", "", "atmos"),
    "wap": ("lagrangian_tendency_of_air_pressure", "Omega (=dp/dt)", "Pa s-1", "", "atmos"),
    "zg": ("geopotential_height", "Geopotential Height", "m", "", "atmos"),
    "hus": ("specific_humidity", "Specific Humidity", "1", "", "atmos"),
    "hur": ("relative_humidity", "Relative Humidity", "%", "", "atmos"),
    "cl": ("cloud_area_fraction_in_atmosphere_layer", "Percentage Cloud Cover", "%", "", "atmos"),
    # Ocean 2D & 3D (olevel)
    "tos": ("sea_surface_temperature", "Sea Surface Temperature", "degC", "", "ocean"),
    "sos": ("sea_surface_salinity", "Sea Surface Salinity", "0.001", "", "ocean"),
    "zos": ("sea_surface_height_above_geoid", "Sea Surface Height Above Geoid", "m", "", "ocean"),
    "zostoga": ("global_average_thermosteric_sea_level_change", "Global Average Steric Sea Level Change", "m", "", "ocean"),
    "mlotst": ("ocean_mixed_layer_thickness_defined_by_sigma_t", "Ocean Mixed Layer Thickness", "m", "", "ocean"),
    "hfds": ("surface_downward_heat_flux_in_sea_water", "Downward Heat Flux at Sea Water Surface", "W m-2", "down", "ocean"),
    "thetao": ("sea_water_potential_temperature", "Sea Water Potential Temperature", "degC", "", "ocean"),
    "so": ("sea_water_salinity", "Sea Water Salinity", "0.001", "", "ocean"),
    "uo": ("sea_water_x_velocity", "Sea Water Eastward Velocity", "m s-1", "", "ocean"),
    "vo": ("sea_water_y_velocity", "Sea Water Northward Velocity", "m s-1", "", "ocean"),
    "wo": ("upward_sea_water_velocity", "Sea Water Vertical Velocity", "m s-1", "", "ocean"),
    # Sea Ice
    "siconc": ("sea_ice_area_fraction", "Sea-Ice Area Percentage (Ocean Grid)", "%", "", "seaIce"),
    "sithick": ("sea_ice_thickness", "Sea Ice Thickness", "m", "", "seaIce"),
    "sivol": ("sea_ice_volume_per_area", "Sea-Ice Volume per Area", "m", "", "seaIce"),
    "sisnthick": ("surface_snow_thickness", "Snow Thickness on Sea Ice", "m", "", "seaIce"),
    # Land, Snow & Biosphere
    "snc": ("surface_snow_area_fraction", "Snow Area Percentage", "%", "", "landIce"),
    "snw": ("surface_snow_amount", "Surface Snow Amount", "kg m-2", "", "landIce"),
    "mrso": ("mass_content_of_water_in_soil", "Total Soil Moisture Content", "kg m-2", "", "land"),
    "mrsos": ("mass_content_of_water_in_soil_layer", "Moisture in Upper Portion of Soil Column (0-10 cm)", "kg m-2", "", "land"),
    "mrro": ("runoff_flux", "Total Runoff", "kg m-2 s-1", "", "land"),
    "mrros": ("surface_runoff_flux", "Surface and Glacier Runoff", "kg m-2 s-1", "", "land"),
    "tsl": ("soil_temperature", "Temperature of Soil", "K", "", "land"),
    "gpp": ("gross_primary_productivity_of_biomass_expressed_as_carbon", "Carbon Mass Flux out of Atmosphere Due to Gross Primary Production", "kg m-2 s-1", "", "land"),
    "lai": ("leaf_area_index", "Leaf Area Index", "1", "", "land"),
    "tran": ("transpiration_flux", "Transpiration Water Flux", "kg m-2 s-1", "up", "land"),
    # AOBA-Specific Autonomous EEO Biosphere Traits & Canopy CO2 Fluxes
    "rleaf": ("leaf_respiration_carbon_flux", "Canopy Leaf Dark Respiration Carbon Flux (MMRT)", "kg m-2 s-1", "up", "land"),
    "an_net": ("net_canopy_carbon_assimilation_flux", "Canopy Net CO2 Assimilation Flux (GPP - R_leaf)", "kg m-2 s-1", "down", "land"),
    "hcanopy": ("canopy_height", "Autonomous EEO Potential Canopy Height", "m", "", "land"),
    "sroot": ("root_zone_water_storage_capacity", "Optimal Drought-Bridging Root-Zone Storage Capacity S_R", "kg m-2", "", "land"),
    "fc4": ("c4_plant_area_fraction", "Autonomous C4 Photosynthetic Pathway Fraction", "1", "", "land"),
    "lai_c3": ("c3_leaf_area_index", "C3 Leaf Area Index ((1 - f_c4) * LAI)", "1", "", "land"),
    "lai_c4": ("c4_leaf_area_index", "C4 Leaf Area Index (f_c4 * LAI)", "1", "", "land"),
    "fevg": ("evergreen_plant_area_fraction", "Autonomous Evergreen Leaf-Habit Fraction", "1", "", "land"),
    "lai_evg": ("evergreen_leaf_area_index", "Evergreen Leaf Area Index", "1", "", "land"),
    "lai_dec": ("deciduous_leaf_area_index", "Deciduous Leaf Area Index", "1", "", "land"),
    "vcmax25": ("canopy_vcmax_at_25C", "Canopy-Effective Rubisco Vcmax at 25 degC", "umol m-2 s-1", "", "land"),
    "jmax25": ("canopy_jmax_at_25C", "Canopy-Effective Electron Transport Jmax at 25 degC", "umol m-2 s-1", "", "land"),
    "vcmax25_c3": ("c3_vcmax_at_25C", "C3 Acclimated Rubisco Vcmax at 25 degC", "umol m-2 s-1", "", "land"),
    "jmax25_c3": ("c3_jmax_at_25C", "C3 Acclimated Electron Transport Jmax at 25 degC", "umol m-2 s-1", "", "land"),
    "vcmax25_c4": ("c4_vcmax_at_25C", "C4 Acclimated Rubisco Vcmax at 25 degC", "umol m-2 s-1", "", "land"),
    "jmax25_c4": ("c4_jmax_at_25C", "C4 Acclimated Electron Transport Jmax at 25 degC", "umol m-2 s-1", "", "land"),
    "vpmax25_c4": ("c4_vpmax_at_25C", "C4 Acclimated PEPC Vpmax at 25 degC", "umol m-2 s-1", "", "land"),
    "r25_leaf": ("canopy_leaf_respiration_capacity_at_25C", "Canopy-Effective Leaf Dark Respiration Capacity Rd25 at 25 degC", "umol m-2 s-1", "", "land"),
    "fapar": ("fraction_of_absorbed_photosynthetically_active_radiation", "Canopy Fraction of Absorbed PAR (1 - exp(-k*LAI))", "1", "", "land"),
    "chi_leaf": ("leaf_orientation_index", "Optimal Ross-Goudriaan Leaf Orientation Index chi_L", "1", "", "land"),
    "n_avail_fac": ("nitrogen_availability_factor", "Nitrogen Availability Sufficiency Factor phi_N", "1", "", "land"),
    "t_home": ("home_thermal_acclimation_temperature", "Multi-Year Thermal-Home Adaptation Temperature T_home", "K", "", "land"),
    "wue": ("ecosystem_water_use_efficiency", "Ecosystem Water-Use Efficiency (GPP / Transpiration)", "gC kg-1", "", "land"),
    "alb_vis": ("surface_vis_albedo", "Canopy/Surface Visible Direct Albedo", "1", "", "land"),
    "alb_nir": ("surface_nir_albedo", "Canopy/Surface Near-Infrared Direct Albedo", "1", "", "land"),
    "koppen_code": ("koppen_geiger_climate_class", "Emergent 30-Class Koppen-Geiger Climate Index", "1", "", "land"),
    "koppen_major": ("koppen_geiger_major_group", "Emergent 5-Group Koppen-Geiger Climate Zone", "1", "", "land"),
    # Terrestrial Carbon Cycle (when enable_land_carbon=true)
    "cVeg": ("vegetation_carbon_content", "Carbon Mass in Vegetation", "kg m-2", "", "land"),
    "cSoil": ("soil_carbon_content", "Carbon Mass in Soil Pool", "kg m-2", "", "land"),
    "npp": ("net_primary_productivity_of_biomass_expressed_as_carbon", "Net Primary Productivity", "kg m-2 s-1", "", "land"),
    "ra": ("plant_respiration_carbon_flux", "Autotrophic Respiration Carbon Flux", "kg m-2 s-1", "up", "land"),
    "rh": ("heterotrophic_respiration_carbon_flux", "Heterotrophic Respiration Carbon Flux", "kg m-2 s-1", "up", "land"),
    "nbp": ("surface_net_downward_mass_flux_of_carbon_dioxide_expressed_as_carbon_due_to_all_land_processes", "Net Biome Productivity", "kg m-2 s-1", "down", "land"),
    "fFire": ("surface_upward_mass_flux_of_carbon_dioxide_expressed_as_carbon_due_to_emission_from_fires_excluding_anthropogenic_land_use_change", "Wildfire Carbon Emission Flux", "kg m-2 s-1", "up", "land"),
    "cropFrac": ("area_fraction_of_cropland", "Cropland Area Fraction", "1", "", "land"),
    "pastureFrac": ("area_fraction_of_pasture", "Managed Pasture Area Fraction", "1", "", "land"),
    "fLuc": ("surface_net_upward_mass_flux_of_carbon_dioxide_expressed_as_carbon_due_to_anthropogenic_land_use_change", "Net Land-Use Change Carbon Emission Flux", "kg m-2 s-1", "up", "land"),
    "cProduct": ("carbon_mass_in_products_of_land_use_change", "Carbon Mass in Harvested Wood Products", "kg m-2", "", "land"),
    # Ocean BGC (when enable_ocean_bgc=true)
    "fgco2": ("surface_downward_mass_flux_of_carbon_dioxide_expressed_as_carbon", "Surface Downward Mass Flux of Carbon as CO2", "kg m-2 s-1", "down", "ocnBgchem"),
    "spco2": ("surface_partial_pressure_of_carbon_dioxide_in_sea_water", "Surface Aqueous Partial Pressure of CO2", "Pa", "", "ocnBgchem"),
    "ph": ("sea_water_ph_reported_on_total_scale", "Surface Sea Water pH (Total Scale)", "1", "", "ocnBgchem"),
    "intpp": ("net_primary_mole_productivity_of_biomass_expressed_as_carbon_by_phytoplankton", "Primary Organic Carbon Production by Phytoplankton", "mol m-2 s-1", "", "ocnBgchem"),
    "epc100": ("sinking_mole_flux_of_particulate_organic_matter_expressed_as_carbon_in_sea_water", "Downward Flux of Particulate Organic Carbon at 100 m", "mol m-2 s-1", "down", "ocnBgchem"),
    "chl": ("mass_concentration_of_phytoplankton_expressed_as_chlorophyll_in_sea_water", "Mass Concentration of Total Phytoplankton Expressed as Chlorophyll", "kg m-3", "", "ocnBgchem"),
    "no3": ("mole_concentration_of_dissolved_inorganic_nitrogen_in_sea_water", "Dissolved Nitrate Concentration", "mol m-3", "", "ocnBgchem"),
    "o2": ("mole_concentration_of_dissolved_molecular_oxygen_in_sea_water", "Dissolved Oxygen Concentration", "mol m-3", "", "ocnBgchem"),
    # Ocean Overturning Streamfunction & Poleward Heat Transport
    "msftmz_atl": ("ocean_meridional_overturning_volume_streamfunction", "Atlantic Meridional Overturning Streamfunction (AMOC)", "Sv", "", "ocean"),
    "msftmz_glob": ("ocean_meridional_overturning_volume_streamfunction", "Global Meridional Overturning Streamfunction", "Sv", "", "ocean"),
    "oht_atl": ("northward_ocean_heat_transport", "Atlantic Northward Ocean Heat Transport", "PW", "", "ocean"),
    "oht_glob": ("northward_ocean_heat_transport", "Global Northward Ocean Heat Transport", "PW", "", "ocean"),
    # OSSP Spatial Teacher-Student Shadow Divergence Maps (Host Atmosphere & Land Surface)
    "shadow_atm_dthm_k": ("ossp_shadow_atm_theta_m_rmse", "Pre-Update OSSP CRM Shadow Column RMSE of theta_m", "K", "", "atmos"),
    "shadow_atm_dprec_mmd": ("ossp_shadow_atm_precip_mae", "Pre-Update OSSP CRM Shadow Cell-Mean Precipitation |dP|", "mm day-1", "", "atmos"),
    "shadow_atm_unc": ("ossp_shadow_atm_epistemic_uncertainty", "OSSP CRM Ensemble Epistemic Uncertainty", "1", "", "atmos"),
    "shadow_rad_dolr_wm2": ("ossp_shadow_rad_olr_mae", "Pre-Update OSSP Radiation Shadow |dOLR|", "W m-2", "", "atmos"),
    "shadow_rad_bias_olr_wm2": ("ossp_shadow_rad_olr_bias", "Pre-Update OSSP Radiation Shadow OLR Bias (Student - Physical)", "W m-2", "", "atmos"),
    "shadow_land_dthm0_k": ("ossp_shadow_land_theta_m0_rmse", "Pre-Update OSSP Land-Tile Shadow RMSE of Lowest-Layer theta_m0", "K", "", "land"),
    "shadow_land_dprec_mmd": ("ossp_shadow_land_precip_rmse", "Pre-Update OSSP Land-Tile Shadow RMSE of Tile Precipitation", "mm day-1", "", "land"),
    "shadow_land_dlwd_wm2": ("ossp_shadow_land_lwdn_mae", "Pre-Update OSSP Land-Tile Shadow |dLW_dn|", "W m-2", "", "land"),
    "shadow_land_dswd_wm2": ("ossp_shadow_land_swdn_mae", "Pre-Update OSSP Land-Tile Shadow |dSW_dn|", "W m-2", "", "land"),
    "shadow_teacher_visits": ("ossp_shadow_teacher_visit_count", "Monthly Teacher Evaluation Visit Count per Host Cell", "1", "", "atmos"),
    # CFMIP / COSP2 GPU-Native Satellite Simulators (CALIPSO-GOCCP, ISCCP, MODIS, CloudSat 94 GHz)
    "cllcalipso": ("cloud_area_fraction_in_atmosphere_layer", "CALIPSO-GOCCP Low-Level Cloud Cover", "%", "", "atmos"),
    "clmcalipso": ("cloud_area_fraction_in_atmosphere_layer", "CALIPSO-GOCCP Mid-Level Cloud Cover", "%", "", "atmos"),
    "clhcalipso": ("cloud_area_fraction_in_atmosphere_layer", "CALIPSO-GOCCP High-Level Cloud Cover", "%", "", "atmos"),
    "cltcalipso": ("cloud_area_fraction", "CALIPSO-GOCCP Total Cloud Cover", "%", "", "atmos"),
    "cllcalipso_liq": ("cloud_area_fraction_in_atmosphere_layer", "CALIPSO-GOCCP Low Liquid Cloud Cover", "%", "", "atmos"),
    "cllcalipso_ice": ("cloud_area_fraction_in_atmosphere_layer", "CALIPSO-GOCCP Low Ice Cloud Cover", "%", "", "atmos"),
    "clmcalipso_liq": ("cloud_area_fraction_in_atmosphere_layer", "CALIPSO-GOCCP Mid Liquid Cloud Cover", "%", "", "atmos"),
    "clmcalipso_ice": ("cloud_area_fraction_in_atmosphere_layer", "CALIPSO-GOCCP Mid Ice Cloud Cover", "%", "", "atmos"),
    "clhcalipso_liq": ("cloud_area_fraction_in_atmosphere_layer", "CALIPSO-GOCCP High Liquid Cloud Cover", "%", "", "atmos"),
    "clhcalipso_ice": ("cloud_area_fraction_in_atmosphere_layer", "CALIPSO-GOCCP High Ice Cloud Cover", "%", "", "atmos"),
    "cltcalipso_liq": ("cloud_area_fraction", "CALIPSO-GOCCP Total Liquid Cloud Cover", "%", "", "atmos"),
    "cltcalipso_ice": ("cloud_area_fraction", "CALIPSO-GOCCP Total Ice Cloud Cover", "%", "", "atmos"),
    "cltcalipso_opaque": ("cloud_area_fraction", "CALIPSO-GOCCP Opaque Cloud Cover (tau >= 3)", "%", "", "atmos"),
    "cltcalipso_thin": ("cloud_area_fraction", "CALIPSO-GOCCP Thin Cloud Cover (tau < 3)", "%", "", "atmos"),
    "zopaque": ("altitude_of_opaque_cloud", "CALIPSO-GOCCP Opaque Cloud Altitude z_opaque", "m", "", "atmos"),
    "cltmodis": ("cloud_area_fraction", "MODIS Total Cloud Cover (tau > 0.3)", "%", "", "atmos"),
    "cllmodis": ("cloud_area_fraction_in_atmosphere_layer", "MODIS Low Cloud Cover (CTP > 680 hPa)", "%", "", "atmos"),
    "clmmodis": ("cloud_area_fraction_in_atmosphere_layer", "MODIS Mid Cloud Cover (440-680 hPa)", "%", "", "atmos"),
    "clhmodis": ("cloud_area_fraction_in_atmosphere_layer", "MODIS High Cloud Cover (CTP < 440 hPa)", "%", "", "atmos"),
    "lwp_modis": ("atmosphere_mass_content_of_cloud_liquid_water", "MODIS Liquid-Top Cloud Water Path", "kg m-2", "", "atmos"),
    "iwp_modis": ("atmosphere_mass_content_of_cloud_ice", "MODIS Ice-Top Cloud Ice Water Path", "kg m-2", "", "atmos"),
    "tau_modis": ("cloud_optical_thickness", "MODIS Mean Visible Cloud Optical Thickness", "1", "", "atmos"),
    "clisccp": ("isccp_cloud_area_fraction", "ISCCP 7x7 CTP x tau Joint Cloud Histogram", "%", "", "atmos"),
    "clmodis": ("modis_cloud_area_fraction", "MODIS 7x7 CTP x tau Joint Cloud Histogram", "%", "", "atmos"),
    "cltcloudsat": ("cloud_area_fraction", "CloudSat 94 GHz Radar Cloud Cover (dBZ > -28)", "%", "", "atmos"),
    "cfadDbze94": ("histogram_of_equivalent_reflectivity_factor_over_height_above_reference_ellipsoid", "CloudSat 94 GHz CFAD (alt15 x dbze15)", "%", "", "atmos"),
}

CMIP7_PLEV19_VARS: tuple[str, ...] = ("ta", "ua", "va", "wap", "zg", "hus", "hur", "cl")
CMIP7_OCEAN_2D_VARS: tuple[str, ...] = (
    "tos", "sos", "zos", "mlotst", "siconc", "sithick", "sivol", "sisnthick",
    "fgco2", "spco2", "ph", "intpp", "epc100",
)
CMIP7_OCEAN_3D_VARS: tuple[str, ...] = ("thetao", "so", "uo", "vo", "wo", "chl", "no3", "o2")
CMIP7_SOIL_3D_VARS: tuple[str, ...] = ("tsl",)
CMIP7_DAILY_MEAN_VARS: tuple[str, ...] = (
    "tas", "pr", "prc", "evspsbl", "psl", "sfcWind", "uas", "vas",
    "rlut", "rsut", "rsds", "hfls", "hfss", "prw", "clt", "clwvi", "clivi",
    "mrsos", "mrro",
    "ua850", "ua200", "va850", "va200", "ta850", "ta500", "zg500", "wap500", "hus850",
)


@torch.no_grad()
def _diagnose_clearsky_toa_sfc(
    model: "AOBAState",
    pres_c: torch.Tensor,
    temp_c: torch.Tensor,
    u_c: torch.Tensor,
    v_c: torch.Tensor,
    t_skin: torch.Tensor,
    sd: Any,
    rsdt: torch.Tensor,
) -> dict[str, torch.Tensor] | None:
    """Compute exact clear-sky radiative fluxes (`rsutcs`, `rlutcs`, `rsdscs`, `rldscs`) on host columns.

    Runs cloud-free (`qc=qi=0`) radiative transfer strictly for diagnostic sampling without
    touching `model.rad_cache` or CUDA-Graph buffers, keeping time-stepping bit-identical.
    """
    try:
        from aoba.coupled_model import _compute_four_band_radiation_chunked
        from aoba.radiation import background_ozone_vmr

        cfg = model.cfg
        atmos = model.atmos
        mesh = model.mesh
        nc = int(mesh.n_cells)
        nz = int(pres_c.shape[0])
        dev = pres_c.device
        dtype = pres_c.dtype

        def _s2c(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(nc, -1).mean(dim=-1)

        # Interface pressures and temperatures (geometric mean matching active radiation pass)
        pres_w = torch.empty((nz + 1, nc), device=dev, dtype=dtype)
        temp_w = torch.empty((nz + 1, nc), device=dev, dtype=dtype)
        pres_w[1:-1] = torch.sqrt(torch.clamp(pres_c[:-1] * pres_c[1:], min=1.0e-6))
        pres_w[0] = pres_c[0] + C.GRAVITY * atmos.rho_d[0] * (1.0 + atmos.q_v[0]) * (atmos.z_c[0] - atmos.z_w[0])
        pres_w[-1] = torch.clamp(pres_c[-1] * 0.5, min=1.0e-3)
        temp_w[1:-1] = 0.5 * (temp_c[:-1] + temp_c[1:])
        temp_w[0] = temp_c[0]
        temp_w[-1] = temp_c[-1]

        s0_eff = max(float(getattr(cfg, "solar_constant", C.SOLAR_CONSTANT)), 1.0)
        rc_mu = getattr(model, "rad_cache", {})
        if "s_toa_norm" in rc_mu and isinstance(rc_mu["s_toa_norm"], torch.Tensor):
            s_toa_val = torch.clamp(rc_mu["s_toa_norm"].to(device=dev, dtype=dtype), min=1.0)
            s_toa = s_toa_val if s_toa_val.ndim == 1 else torch.full_like(rsdt, float(s_toa_val.item()))
        else:
            s_toa = torch.full_like(rsdt, s0_eff)
        if "mu0" in rc_mu and isinstance(rc_mu["mu0"], torch.Tensor) and rc_mu["mu0"].shape == rsdt.shape:
            mu0 = torch.clamp(rc_mu["mu0"].to(device=dev, dtype=dtype), 0.0, 1.0)
        else:
            mu0 = torch.clamp(rsdt / torch.clamp(s_toa, min=1.0), 0.0, 1.0)

        if sd is not None:
            alb_vd = _s2c(sd.alb_vis_dir)
            alb_vf = _s2c(sd.alb_vis_dif)
            alb_nd = _s2c(sd.alb_nir_dir)
            alb_nf = _s2c(sd.alb_nir_dif)
            emiss = _s2c(sd.emiss_sfc)
        else:
            alb_vd = torch.full_like(mu0, 0.12)
            alb_vf = alb_vd
            alb_nd = torch.full_like(mu0, 0.12)
            alb_nf = alb_nd
            emiss = torch.full_like(mu0, 0.98)

        # Ozone, dust, tropospheric & stratospheric volcanic aerosol optics matching active radiation pass
        o3_vmr = None
        if getattr(model, "ozone", None) is not None and getattr(model.ozone, "o3_vmr", None) is not None:
            o3_vmr = model.ozone.o3_vmr
        elif getattr(model, "o3_provider", None) is not None and getattr(model.o3_provider, "mode", "rcemip") != "rcemip":
            doy_now = float(model.calendar.date_at(model.sim_time_sec).doy) if getattr(model, "calendar", None) is not None else 80.0
            o3_vmr = model.o3_provider.compute_vmr(pres_c, lat_rad=mesh.lat_cell, doy=doy_now)
        else:
            o3_vmr = background_ozone_vmr(pres_c)

        q_dust = atmos.q_dust if (bool(getattr(cfg, "enable_dust", False)) and getattr(atmos, "q_dust", None) is not None) else None
        aero_opt = None
        if (
            bool(getattr(cfg, "enable_aerosol_rad_forcing", False))
            and (bool(getattr(cfg, "enable_natural_aerosols", False)) or bool(getattr(cfg, "enable_anthro_aerosols", False)))
            and getattr(model, "aerosols", None) is not None
        ):
            from aoba.aerosols import compute_aerosol_radiative_optics

            qsat_cs = torch.clamp(qsat_mixed(temp_c, pres_c)[0], min=1.0e-9)
            rh_cs = torch.clamp(atmos.q_v / qsat_cs, 0.0, 0.95)
            aero_opt = compute_aerosol_radiative_optics(model.aerosols, atmos.rho_d, atmos.dz_c, rh_3d=rh_cs)
        if bool(getattr(cfg, "enable_volcanic_aerosols", False)) and getattr(model, "volcanic_solar", None) is not None:
            from aoba.volcanic_solar import compute_volcanic_rad_optics_and_sad

            v_opt, _ = compute_volcanic_rad_optics_and_sad(model.volcanic_solar, pres_c, atmos.dz_c)
            aero_opt = v_opt if aero_opt is None else tuple(a + b for a, b in zip(aero_opt, v_opt))

        zeros = torch.zeros_like(pres_c)
        q_rad_lw_cs = torch.empty_like(pres_c) if float(getattr(cfg, "z_top", 0.0)) >= 68000.0 else None
        q_rad_cs, sw1d, sw1f, sw2d, sw2f, lwd, olr_cs, asr_cs = _compute_four_band_radiation_chunked(
            pres_c=pres_c, pres_w=pres_w, temp_c=temp_c, temp_w=temp_w,
            dz_c=atmos.dz_c, rho_d_c=atmos.rho_d, qv_c=atmos.q_v, qc_c=zeros, qi_c=zeros,
            t_sfc=t_skin, albedo_vis=alb_vd, albedo_nir=alb_nd,
            mu0=mu0, s_toa=s_toa, co2_ppmv=float(model.current_co2_ppmv()),
            emiss_sfc=emiss, albedo_vis_dif=alb_vf, albedo_nir_dif=alb_nf,
            col_chunk=max(int(getattr(cfg, "rad_col_chunk", 8192)), 512),
            q_dust_c=q_dust, o3_vmr_c=o3_vmr, o3_lw_coupling=bool(getattr(cfg, "o3_lw_coupling", False)),
            rad_scheme=str(getattr(cfg, "rad_scheme", "rrtmgp")),
            ch4_ppmv=float(model.current_ch4_ppmv()),
            n2o_ppmv=float(model.current_n2o_ppmv()),
            cfc12eq_ppbv=float(model.current_cfc12eq_ppbv()) if hasattr(model, "current_cfc12eq_ppbv") else 0.0,
            aero_opt=aero_opt,
            allow_cuda_graph=False,
            q_rad_lw_out=q_rad_lw_cs,
        )
        if float(getattr(cfg, "z_top", 0.0)) >= 68000.0:
            from aoba.mesosphere import compute_mesospheric_nlte_radiation

            k_nlte_s = model.rad_cache.get("_k_nlte_start")
            if k_nlte_s is None:
                zc_nl = model.vgrid.zeta_c.detach().cpu()
                idx_nl = torch.nonzero(zc_nl >= 25000.0, as_tuple=False)
                k_nlte_s = max(int(idx_nl[0].item()) - 1, 0) if int(idx_nl.numel()) > 0 else 0
            uv_sc = float(getattr(model.volcanic_solar, "uv_j_o2_scale", 1.0)) if getattr(model, "volcanic_solar", None) is not None else 1.0
            _, df_sw_nlte, df_lw_nlte = compute_mesospheric_nlte_radiation(
                q_rad_lte=q_rad_cs,
                pres_c=pres_c,
                temp_c=temp_c,
                rho_d=atmos.rho_d,
                dz_c=atmos.dz_c,
                o3_vmr=o3_vmr,
                mu0=mu0,
                co2_ppmv=float(model.current_co2_ppmv()),
                uv_solar_scale=uv_sc,
                k_start=int(k_nlte_s),
                return_fluxes=True,
                q_rad_sw_lte=(q_rad_cs - q_rad_lw_cs) if q_rad_lw_cs is not None else None,
            )
            asr_cs = asr_cs + df_sw_nlte
            olr_cs = torch.clamp(olr_cs + df_lw_nlte, min=1.0)
        del u_c, v_c
        return {
            "rsutcs": torch.clamp(rsdt - asr_cs, min=0.0),
            "rlutcs": torch.clamp(olr_cs, min=0.0),
            "rsdscs": torch.clamp(sw1d + sw1f + sw2d + sw2f, min=0.0),
            "rldscs": torch.clamp(lwd, min=0.0),
        }
    except Exception:
        return None


def _var_attrs(name: str, *, cell_methods: str = "area: mean time: mean") -> dict[str, str]:
    std_name, long_name, units, positive, realm = CMIP7_META[name]
    attrs = {
        "standard_name": std_name,
        "long_name": long_name,
        "units": units,
        "realm": realm,
        "cell_methods": cell_methods,
    }
    if positive:
        attrs["positive"] = positive
    return attrs


def interp_model_to_plev19(
    field_3d: torch.Tensor,
    pres_c: torch.Tensor,
    p_sfc: torch.Tensor,
    plev_pa: tuple[float, ...] = CMIP7_PLEV19_PA,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Vectorized log-pressure interpolation `[nz, nc] -> ([n_plev, nc], valid_mask[n_plev, nc])`.

    Masks target pressure levels below the surface (`p_target > p_sfc`) or above model top
    (`p_target < pres_c[-1]`) as invalid (`valid_mask = False`, value = 0.0) so monthly means
    follow CMIP7 NaN-masking rules accurately.
    """
    dev = field_3d.device
    dtype = field_3d.dtype
    nz, nc = field_3d.shape
    p_tgt = torch.tensor(plev_pa, device=dev, dtype=dtype)  # [np]
    n_p = p_tgt.shape[0]

    # Enforce monotonic -ln(p) ordering across columns for searchsorted safety
    x_src = torch.cummax(-torch.log(torch.clamp(pres_c, min=1.0)).transpose(0, 1).contiguous(), dim=1).values
    f_src = field_3d.transpose(0, 1).contiguous()  # [nc, nz]
    x_tgt = -torch.log(torch.clamp(p_tgt, min=1.0)).unsqueeze(0).expand(nc, n_p).contiguous()  # [nc, np]

    idx_hi = torch.searchsorted(x_src, x_tgt).clamp(1, nz - 1)
    idx_lo = idx_hi - 1
    x0 = torch.gather(x_src, 1, idx_lo)
    x1 = torch.gather(x_src, 1, idx_hi)
    f0 = torch.gather(f_src, 1, idx_lo)
    f1 = torch.gather(f_src, 1, idx_hi)
    w = ((x_tgt - x0) / torch.clamp(x1 - x0, min=1.0e-6)).clamp(0.0, 1.0)
    f_interp = ((1.0 - w) * f0 + w * f1).transpose(0, 1).contiguous()  # [np, nc]

    p_col = p_tgt.unsqueeze(1)  # [np, 1]
    valid = (p_col <= p_sfc.unsqueeze(0)) & (p_col >= pres_c[-1:].expand(n_p, nc))
    return torch.where(valid, f_interp, torch.full_like(f_interp, float("nan"))), valid


def export_cmip7_fx_xarray(model: "AOBAState") -> xr.Dataset:
    """Export CMIP7 fixed grid variables (`areacella`, `sftlf`, `sftgif`, `orog`, `deptho`)."""
    mesh = model.mesh
    area = mesh.area_cell.detach().cpu().numpy().astype(np.float32)
    st = mesh.surf_type.detach().cpu().numpy()
    sftlf = np.where(st != SURF_OCEAN, 100.0, 0.0).astype(np.float32)
    sftgif = np.where(st == SURF_ICESHEET, 100.0, 0.0).astype(np.float32)
    orog = mesh.z_topo.detach().cpu().numpy().astype(np.float32)

    data_vars: dict[str, Any] = {
        "areacella": (("n_cell",), area, {"standard_name": "cell_area", "units": "m2", "realm": "atmos"}),
        "sftlf": (("n_cell",), sftlf, {"standard_name": "land_area_fraction", "units": "%", "realm": "atmos"}),
        "sftgif": (("n_cell",), sftgif, {"standard_name": "land_ice_area_fraction", "units": "%", "realm": "landIce"}),
        "orog": (("n_cell",), orog, {"standard_name": "surface_altitude", "units": "m", "realm": "atmos"}),
    }
    coords: dict[str, Any] = {
        "lat_cell": ("n_cell", np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_north"}),
        "lon_cell": ("n_cell", np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_east"}),
    }
    if model.ogcm is not None:
        ocn_mesh = model.ocn_mesh if model.ocn_mesh is not None else mesh
        ocn_dim = "n_cell_ocn" if model.ocn_mesh is not None else "n_cell"
        h_col = model.ogcm.h_col.detach().cpu().numpy().astype(np.float32)
        wet0 = model.ogcm.wet_c[0].detach().cpu().numpy()
        deptho = np.where(wet0, h_col, np.nan).astype(np.float32)
        data_vars["deptho"] = (
            (ocn_dim,), deptho,
            {"standard_name": "sea_floor_depth_below_geoid", "units": "m", "realm": "ocean"},
        )
        data_vars["areacello"] = (
            (ocn_dim,), ocn_mesh.area_cell.detach().cpu().numpy().astype(np.float32),
            {"standard_name": "cell_area", "units": "m2", "realm": "ocean"},
        )
        if model.ocn_mesh is not None:
            coords["lat_cell_ocn"] = ("n_cell_ocn", np.rad2deg(ocn_mesh.lat_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_north"})
            coords["lon_cell_ocn"] = ("n_cell_ocn", np.rad2deg(ocn_mesh.lon_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_east"})

    from aoba.io_zarr import build_output_provenance_attrs

    fx_attrs = build_output_provenance_attrs(model.cfg, device=model.atmos.rho_d.device)
    fx_attrs.update({
        "Conventions": "CF-1.11 UGRID-1.0",
        "cmip7_dreq": "v1.2 ESM-BCV fx",
        "source_id": "AOBA-3-3",
        "experiment_id": str(getattr(model.cfg, "cmip_experiment_id", "piControl")),
        "variant_label": str(getattr(model.cfg, "cmip_variant_label", "r1i1p1f1")),
        "parent_experiment_id": str(getattr(model.cfg, "cmip_parent_experiment_id", "piControl")),
        "branch_time_in_parent": float(getattr(model.cfg, "cmip_branch_time_in_parent", 0.0)),
        "glevel": model.cfg.glevel,
        "ocean_glevel": model.cfg.ocean_glevel if model.cfg.ocean_glevel > 0 else model.cfg.glevel,
    })
    return xr.Dataset(
        data_vars=data_vars,
        coords=coords,
        attrs=fx_attrs,
    )


def _diagnose_tas_cell(model: "AOBAState") -> torch.Tensor:
    """Fast 2-m air temperature diagnostic `[nc]` [K] for daily `tasmax`/`tasmin` & monthly `tas`."""
    from aoba.coupled_model import resolve_crm_sfc_tiles

    _, _, temp0 = diagnose_pressure_temperature(
        model.atmos.rho_d[0:1], model.atmos.theta_m[0:1], model.atmos.q_v[0:1]
    )
    sd = getattr(model, "last_sfc_diag_sub", None)
    if sd is not None and getattr(sd, "t_rad_sfc", None) is not None:
        t_skin = torch.pow(
            torch.clamp(sd.t_rad_sfc, min=100.0).pow(4).reshape(model.mesh.n_cells, -1).mean(dim=-1),
            0.25,
        )
    elif model.sfc_sub is not None:
        ss = model.sfc_sub
        n_sub = resolve_crm_sfc_tiles(model.cfg)
        t_skin = torch.where(ss.surf_type == SURF_OCEAN, ss.t_ocean_ml, ss.t_canopy).reshape(model.mesh.n_cells, n_sub).mean(dim=-1)
    else:
        t_skin = torch.where(model.mesh.surf_type == SURF_OCEAN, model.sfc.t_ocean_ml, model.sfc.t_canopy)
    return 0.35 * t_skin + 0.65 * temp0[0]


def sample_cmip7_fields(
    model: "AOBAState",
    *,
    include_plev19: bool = True,
    include_ocean_3d: bool = True,
    include_cosp: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """Sample all instantaneous CMIP7 ESM-BCV variables on device.

    Returns
    -------
    fields : dict[str, Tensor]
        Instantaneous field values (masked entries set to 0.0 for masked sums).
    valid_masks : dict[str, Tensor]
        Optional boolean/float valid masks (present for `plev19` and ocean/land masked variables).
    """
    mesh = model.mesh
    atmos = model.atmos
    crm = model.crm
    sfc = model.sfc
    rc = model.rad_cache
    nc = mesh.n_cells
    nz, _, ny, nx = crm.rho_d.shape

    def _s2c(t: torch.Tensor) -> torch.Tensor:
        return t.reshape(nc, -1).mean(dim=-1)

    from aoba.scvt_ac_grid import get_atmos_cell_winds

    pres_c, _, temp_c = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
    u_c, v_c = get_atmos_cell_winds(mesh, atmos)

    dz0 = atmos.z_c[0] - atmos.z_w[0]
    p_sfc = pres_c[0] + C.GRAVITY * atmos.rho_d[0] * (1.0 + atmos.q_v[0]) * dz0
    tv0 = temp_c[0] * (1.0 + C.ZVIR * atmos.q_v[0])
    # WMO / ECMWF Shuell high-plateau virtual-temperature sea-level pressure reduction (Trenberth et al., 1993)
    z_s = torch.clamp(atmos.z_w[0], min=0.0)
    tv_sfc = torch.where(tv0 < 255.0, 0.5 * (255.0 + tv0), tv0)
    tv_msl = torch.minimum(tv_sfc + 0.0065 * z_s, torch.full_like(tv_sfc, 290.5))
    tv_sfc = torch.where(tv_sfc > 290.5, 0.5 * (290.5 + tv_sfc), tv_sfc)
    t_col_psl = torch.clamp(0.5 * (tv_sfc + tv_msl), min=180.0)
    psl = p_sfc * torch.exp((C.GRAVITY * z_s) / (C.R_D * t_col_psl))

    sd = model.last_sfc_diag_sub
    if sd is not None and getattr(sd, "t_rad_sfc", None) is not None:
        t_skin = torch.pow(
            torch.clamp(sd.t_rad_sfc, min=100.0).pow(4).reshape(nc, -1).mean(dim=-1),
            0.25,
        )
    else:
        t_skin = torch.where(mesh.surf_type == SURF_OCEAN, sfc.t_ocean_ml, sfc.t_canopy)
    tas = 0.35 * t_skin + 0.65 * temp_c[0]
    qsat0 = torch.clamp(qsat_mixed(temp_c[0], pres_c[0])[0], min=1.0e-9)
    hurs = torch.clamp(100.0 * atmos.q_v[0] / qsat0, 0.0, 100.0)

    # Column water vapor & cloud paths + CRM subcolumn cloud fraction
    dz_4 = atmos.dz_c[:, :, None, None]
    prw = (atmos.rho_d * atmos.q_v * atmos.dz_c).sum(dim=0)
    lwp_4 = crm.rho_d * crm.q_c * dz_4
    lwp_sub = lwp_4.sum(dim=0)
    has_crm_stu = bool(getattr(model.cfg, "enable_crm_self_distill", False)) and (getattr(model, "crm_distill", None) is not None)
    qs_4_raw = None if has_crm_stu else getattr(crm, "q_s", None)
    qs_4 = (
        qs_4_raw
        if qs_4_raw is not None
        else torch.where(temp_c[: lwp_4.shape[0], :, None, None] < 263.15, crm.q_p, torch.zeros_like(crm.q_p))
    )
    iwp_sub = (crm.rho_d * (crm.q_i + 0.5 * qs_4) * dz_4).sum(dim=0)
    clwvi = (lwp_sub + iwp_sub).reshape(nc, -1).mean(dim=-1)
    clivi = iwp_sub.reshape(nc, -1).mean(dim=-1)
    # CERES/MODIS IR+VIS radiative total-cloud detection threshold tau > 0.05 (COSP cltmodis retains tau > 0.30)
    tau_4 = 150.0 * lwp_4 + 27.3 * (crm.rho_d * crm.q_i * dz_4) + 6.5 * float(C.RAD_SNOW_OPT_FRAC) * (crm.rho_d * qs_4 * dz_4)
    if tau_4.shape[2] * tau_4.shape[3] == 1 and "f_cld" in rc:
        f_cld_2 = torch.clamp(rc["f_cld"][: tau_4.shape[0]], 0.0, 1.0)
        tau_in_2 = torch.where(f_cld_2 > 1.0e-4, tau_4[:, :, 0, 0] / torch.clamp(f_cld_2, min=1.0e-4), torch.zeros_like(f_cld_2))
        n_cosp = 20
        c_acc = torch.zeros(nc, device=tas.device, dtype=tas.dtype)
        for i_sc in range(n_cosp):
            r_cur = torch.full_like(f_cld_2[0], (i_sc + 0.5) / float(n_cosp))
            tau_abv = torch.zeros_like(c_acc)
            f_prev = torch.zeros_like(c_acc)
            for k_sc in range(int(f_cld_2.shape[0]) - 1, -1, -1):
                f_k = f_cld_2[k_sc]
                u_norm = torch.clamp((r_cur - f_prev) / torch.clamp(1.0 - f_prev, min=1.0e-6), 0.0, 1.0 - 1.0e-7)
                u_ind = torch.frac(u_norm + 0.61803399 * float(k_sc + 1))
                r_ind = f_prev + (1.0 - f_prev) * u_ind
                r_cur = torch.where(f_k <= f_prev, r_cur, torch.where(r_cur <= f_prev, r_cur, r_ind))
                tau_abv = tau_abv + (r_cur < f_k).to(tas.dtype) * tau_in_2[k_sc]
                f_prev = f_k
            c_acc = c_acc + (tau_abv > 0.05).to(tas.dtype)
        clt = c_acc * (100.0 / float(n_cosp))
    else:
        clt = ((tau_4.sum(dim=0) > 0.05).to(tas.dtype).reshape(nc, -1).mean(dim=-1)) * 100.0

    # Precipitation (total, convective from strong CRM updraft subcolumns, snowfall)
    rain = rc.get("rain", torch.zeros_like(tas))
    snow = rc.get("snow", torch.zeros_like(tas))
    pr = rain + snow
    if "rain_sub" in rc and "snow_sub" in rc:
        p_sub = (rc["rain_sub"] + rc["snow_sub"]).reshape(nc, -1)
        r_sub = rc["rain_sub"].reshape(nc, -1)
        w_max_sub = crm.w.max(dim=0).values.reshape(nc, -1)
        if w_max_sub.shape[1] != p_sub.shape[1] and (w_max_sub.shape[1] % p_sub.shape[1] == 0):
            w_max_sub = w_max_sub.reshape(nc, p_sub.shape[1], -1).max(dim=-1).values
        elif w_max_sub.shape[1] != p_sub.shape[1]:
            w_max_sub = w_max_sub.max(dim=-1, keepdim=True).values.expand_as(p_sub)
        has_crm_w = (w_max_sub.amax(dim=-1, keepdim=True) > 1.0e-4)
        prc_crm = p_sub * (w_max_sub > 0.5).to(tas.dtype)
        prc_stu = r_sub * torch.sigmoid((p_sub * C.SECONDS_PER_DAY - 8.0) / 4.0)
        prc = torch.where(has_crm_w, prc_crm, prc_stu).mean(dim=-1)
    else:
        prc = torch.zeros_like(pr)

    evap = rc.get("evap", torch.zeros_like(tas))
    hfss = rc.get("shf", torch.zeros_like(tas))
    olr = rc.get("olr", torch.zeros_like(tas))
    asr = rc.get("asr", torch.zeros_like(tas))
    rsdt = rc["sw_toa"] if "sw_toa" in rc else (model.last_s_toa if model.last_s_toa is not None else torch.zeros_like(tas))
    rsut = torch.clamp(rsdt - asr, min=0.0)

    sw1_dir = rc.get("sw1_dir", torch.zeros_like(tas))
    sw1_dif = rc.get("sw1_dif", torch.zeros_like(tas))
    sw2_dir = rc.get("sw2_dir", torch.zeros_like(tas))
    sw2_dif = rc.get("sw2_dif", torch.zeros_like(tas))
    rsds = sw1_dir + sw1_dif + sw2_dir + sw2_dif
    rlds = rc.get("lw_dn", torch.zeros_like(tas))

    if sd is not None:
        hfls = _s2c(sd.lhf)
        # AOBA tau_x/tau_y is drag acting on atmosphere; CMIP7 tauu/tauv is downward stress onto surface
        tauu = -_s2c(sd.tau_x)
        tauv = -_s2c(sd.tau_y)
        sw1_d_s = rc.get("_sw1_dir_sfc_in", rc.get("sw1_dir_sub", torch.zeros_like(sd.lhf)))
        sw1_f_s = rc.get("sw1_dif_sub", torch.zeros_like(sd.lhf))
        sw2_d_s = rc.get("_sw2_dir_sfc_in", rc.get("sw2_dir_sub", torch.zeros_like(sd.lhf)))
        sw2_f_s = rc.get("sw2_dif_sub", torch.zeros_like(sd.lhf))
        rsus = _s2c(
            sw1_d_s * sd.alb_vis_dir + sw1_f_s * sd.alb_vis_dif
            + sw2_d_s * sd.alb_nir_dir + sw2_f_s * sd.alb_nir_dif
        )
        lw_d_s = rc.get("lw_dn_sub", torch.zeros_like(sd.lhf))
        rlus = _s2c(
            sd.emiss_sfc * C.STEFAN_BOLTZMANN * (torch.clamp(sd.t_rad_sfc, min=150.0) ** 4)
            + (1.0 - sd.emiss_sfc) * lw_d_s
        )
        f_ice = _s2c(sd.f_seaice)
        f_snow = _s2c(sd.f_snow_land)
        mrro = _s2c(sd.runoff_total)
        mrros = _s2c(sd.runoff_sfc if sd.runoff_sfc is not None else torch.clamp(sd.runoff_total - sd.runoff_ice, min=0.0))
        gpp_c = _s2c(sd.gpp) * 12.011e-9  # umol CO2 m^-2 s^-1 -> kg C m^-2 s^-1
        rleaf_c = (_s2c(sd.resp_leaf) * 12.011e-9) if sd.resp_leaf is not None else torch.zeros_like(tas)
        an_net_c = (_s2c(sd.an_net) * 12.011e-9) if sd.an_net is not None else (gpp_c - rleaf_c)
        tran_c = _s2c(sd.transp) if sd.transp is not None else torch.zeros_like(tas)
    else:
        hfls = evap * C.L_V0
        tauu = torch.zeros_like(tas)
        tauv = torch.zeros_like(tas)
        rsus = torch.zeros_like(tas)
        rlus = C.STEFAN_BOLTZMANN * (torch.clamp(t_skin, min=150.0) ** 4)
        f_ice = torch.zeros_like(tas)
        f_snow = torch.zeros_like(tas)
        mrro = torch.zeros_like(tas)
        mrros = torch.zeros_like(tas)
        gpp_c = rc.get("gpp", torch.zeros_like(tas)) * 12.011e-9
        rleaf_c = torch.zeros_like(tas)
        an_net_c = gpp_c
        tran_c = torch.zeros_like(tas)

    fields: dict[str, torch.Tensor] = {
        "tas": tas,
        "ts": t_skin,
        "ps": p_sfc,
        "psl": psl,
        "huss": atmos.q_v[0],
        "hurs": hurs,
        "uas": u_c[0],
        "vas": v_c[0],
        "sfcWind": torch.hypot(u_c[0], v_c[0]),
        "pr": pr,
        "prc": prc,
        "prsn": snow,
        "evspsbl": evap,
        "prw": prw,
        "clwvi": clwvi,
        "clivi": clivi,
        "clt": clt,
        "hfss": hfss,
        "hfls": hfls,
        "tauu": tauu,
        "tauv": tauv,
        "rsdt": rsdt,
        "rsut": rsut,
        "rlut": olr,
        "rsds": rsds,
        "rsus": rsus,
        "rlds": rlds,
        "rlus": rlus,
    }
    cs_flux = _diagnose_clearsky_toa_sfc(model, pres_c, temp_c, u_c, v_c, t_skin, sd, rsdt)
    if cs_flux is not None:
        fields.update(cs_flux)
    valid_masks: dict[str, torch.Tensor] = {}

    # 3D Atmosphere on CMIP7 plev19
    if include_plev19:
        w_center = 0.5 * (atmos.w[:-1] + atmos.w[1:])
        wap_m = -atmos.rho_d * (1.0 + atmos.q_n + atmos.q_p) * C.GRAVITY * w_center
        qsat_3d = torch.clamp(qsat_mixed(temp_c, pres_c)[0], min=1.0e-9)
        hur_3d = torch.clamp(100.0 * atmos.q_v / qsat_3d, 0.0, 100.0)
        # Use mass-content threshold (10 mg m^-3 = 1e-5 kg m^-3) matching CALIPSO sensitivity across altitudes
        # rather than mixing ratio (which was 3x more sensitive at 250 hPa than near the surface).
        cl_3d = (((crm.rho_d * (crm.q_c + crm.q_i)) > 1.0e-5).to(tas.dtype).reshape(atmos.q_c.shape[0], nc, -1).mean(dim=-1)) * 100.0
        for name, src in (
            ("ta", temp_c),
            ("ua", u_c),
            ("va", v_c),
            ("wap", wap_m),
            ("zg", atmos.z_c),
            ("hus", atmos.q_v),
            ("hur", hur_3d),
            ("cl", cl_3d),
        ):
            vals, vmask = interp_model_to_plev19(src, pres_c, p_sfc)
            fields[name] = vals
            valid_masks[name] = vmask.to(tas.dtype)

    # Ocean 2D & 3D + Sea Ice (supports independent fine ocean mesh `ocn_mesh` cleanly!)
    is_ocn = (mesh.surf_type == SURF_OCEAN)
    is_ocn_f = is_ocn.to(tas.dtype)
    ocn_mesh = model.ocn_mesh if model.ocn_mesh is not None else mesh
    ocn_sfc = model.ocn_sfc if model.ocn_sfc is not None else sfc
    is_ocn_o = (ocn_mesh.surf_type == SURF_OCEAN)
    is_ocn_of = is_ocn_o.to(tas.dtype)
    if model.ogcm is not None:
        og = model.ogcm
        wet0_f = og.wet_c[0].to(tas.dtype)
        from aoba.ocean_ogcm import S_REF_PSU, compute_seawater_density_anomaly, diagnose_ocean_mld_003

        fields["tos"] = (og.temp[0] - C.T_FREEZE) * wet0_f
        fields["sos"] = og.sal[0] * wet0_f
        fields["zos"] = og.eta * wet0_f
        fields["mlotst"] = diagnose_ocean_mld_003(og) * wet0_f

        # Anomaly-form pure thermosteric sea level (held at initial salinity to exclude halosteric signal
        # and avoid float32 1025 kg/m^3 cancellation). Compute in float64 on CPU/CUDA or normalized float32 on MPS.
        sal_ref = getattr(og, "sal_init", None)
        if not isinstance(sal_ref, torch.Tensor) or sal_ref.shape != og.sal.shape:
            sal_ref = og.sal.clone()
            og.sal_init = sal_ref
        rho_anom_init_mean = getattr(og, "rho_anom_thermo_init_mean", None)
        if not isinstance(rho_anom_init_mean, (int, float)) or float(rho_anom_init_mean) == 0.0:
            rm_old = float(getattr(og, "rho_mean_init", 0.0) or 0.0)
            if rm_old != 0.0:
                rho_anom_init_mean = rm_old - float(C.RHO_SEAWATER)
            else:
                v0_64 = (og.h_c * og.wet_c.to(og.h_c.dtype)).detach().cpu().to(torch.float64) * ocn_mesh.area_cell.detach().cpu().to(torch.float64).unsqueeze(0)
                r0_64 = compute_seawater_density_anomaly(
                    og.temp.detach().cpu().to(torch.float64),
                    sal_ref.detach().cpu().to(torch.float64),
                    og.z_c.detach().cpu().to(torch.float64).unsqueeze(1),
                )
                rho_anom_init_mean = float((v0_64 * r0_64).sum().item()) / max(float(v0_64.sum().item()), 1.0)
            og.rho_anom_thermo_init_mean = float(rho_anom_init_mean)
        rho_anom_init_val = float(rho_anom_init_mean)
        rho_ref_denom = float(C.RHO_SEAWATER) + rho_anom_init_val
        if tas.device.type == "mps":
            rho_thermo_anom = compute_seawater_density_anomaly(og.temp, sal_ref, og.z_c.unsqueeze(1))
            area_raw = ocn_mesh.area_cell.to(device=og.temp.device, dtype=torch.float32)
            area_mean = torch.clamp(area_raw.mean(), min=1.0)
            ocn_area_norm = (area_raw / area_mean).unsqueeze(0)
            wet_area_norm = torch.clamp((wet0_f.to(device=og.temp.device, dtype=torch.float32) * ocn_area_norm[0]).sum(), min=1.0e-12)
            steric_vol_norm = (
                og.h_c.to(torch.float32)
                * (rho_anom_init_val - rho_thermo_anom.to(torch.float32))
                * og.wet_c.to(torch.float32)
                * ocn_area_norm
            ).sum()
            fields["zostoga"] = (steric_vol_norm / (rho_ref_denom * wet_area_norm)).to(device=tas.device, dtype=tas.dtype)
        else:
            rho_thermo_anom64 = compute_seawater_density_anomaly(
                og.temp.to(torch.float64), sal_ref.to(torch.float64), og.z_c.to(torch.float64).unsqueeze(1),
            )
            ocn_area_2d64 = ocn_mesh.area_cell.to(device=og.temp.device, dtype=torch.float64).unsqueeze(0)
            wet0_64 = og.wet_c[0].to(torch.float64)
            wet_area_64 = torch.clamp((wet0_64 * ocn_area_2d64[0]).sum(), min=1.0)
            steric_vol64 = (
                og.h_c.to(torch.float64)
                * (rho_anom_init_val - rho_thermo_anom64)
                * og.wet_c.to(torch.float64)
                * ocn_area_2d64
            ).sum()
            fields["zostoga"] = (steric_vol64 / (rho_ref_denom * wet_area_64)).to(device=tas.device, dtype=tas.dtype)
        del S_REF_PSU
        hfds_raw = (rsds - rsus) + (rlds - rlus) - hfss - hfls
        q_calve_raw = C.L_F0 * (_s2c(sd.runoff_ice) if sd is not None else torch.zeros_like(tas))
        if getattr(mesh, "coastal_ocean_idx", None) is not None:
            q_calve_c = torch.zeros_like(tas)
            q_calve_c.scatter_add_(0, mesh.coastal_ocean_idx, mesh.area_cell * torch.clamp(q_calve_raw, min=0.0))
            q_calve_c = q_calve_c / torch.clamp(mesh.area_cell, min=1.0)
        else:
            q_calve_c = q_calve_raw
        q_sn_ow = C.L_F0 * snow * torch.clamp(1.0 - f_ice, 0.0, 1.0)
        if model.ocn_coupler is not None:
            from aoba.ocean_coupler import ocn_to_atm_mean

            t_ml_a = ocn_to_atm_mean(model.ocn_coupler, ocn_sfc.t_ocean_ml)
            t_si_a = ocn_to_atm_mean(model.ocn_coupler, ocn_sfc.t_seaice)
            m_si_a = ocn_to_atm_mean(model.ocn_coupler, ocn_sfc.m_seaice)
            swe_si_a = ocn_to_atm_mean(model.ocn_coupler, ocn_sfc.swe_seaice)
        else:
            t_ml_a = sfc.t_ocean_ml
            t_si_a = sfc.t_seaice
            m_si_a = sfc.m_seaice
            swe_si_a = sfc.swe_seaice
        s0_eff = max(float(getattr(model.cfg, "solar_constant", C.SOLAR_CONSTANT)), 1.0)
        mu0_est = torch.clamp(rsdt / s0_eff, 0.0, 1.0)
        alb_ow_dir = compute_ocean_albedo_briegleb(mu0_est)[0]
        sw_ow = (sw1_dir + sw2_dir) * (1.0 - alb_ow_dir) + (sw1_dif + sw2_dif) * 0.94
        lw_net_ow = EMISSIVITY_OCEAN * (rlds - C.STEFAN_BOLTZMANN * (torch.clamp(t_ml_a, min=200.0) ** 4))
        rho_s = pres_c[0] / (C.R_D * temp_c[0] * (1.0 + C.ZVIR * atmos.q_v[0]))
        wind_s = torch.clamp(torch.hypot(u_c[0], v_c[0]), min=1.0)
        ce_u = 1.2e-3 * wind_s
        shf_ow = rho_s * (C.CP_D + C.CP_V * atmos.q_v[0]) * ce_u * (t_ml_a - temp_c[0])
        lhf_ow = C.L_V0 * rho_s * ce_u * (qsat_mixed(t_ml_a, p_sfc)[0] - atmos.q_v[0])
        q_ow = sw_ow + lw_net_ow - shf_ow - lhf_ow
        h_ice_e = torch.clamp(m_si_a / (C.RHO_SEAICE * torch.clamp(f_ice, min=0.05)), min=0.05)
        h_sn_i = (torch.clamp(swe_si_a, min=0.0) / _sfc.RHO_SNOWPACK) / torch.clamp(f_ice, min=1.0e-3)
        cond_ice = 1.0 / (0.5 * h_ice_e / C.K_THERM_SEAICE + h_sn_i / C.K_THERM_SNOW)
        s_ml_a = getattr(ocn_sfc, "s_ocean_ml", None)
        if s_ml_a is not None:
            s_ml_a_c = ocn_to_atm_mean(model.ocn_coupler, s_ml_a) if model.ocn_coupler is not None else s_ml_a
            t_frz_a = torch.clamp(C.T_FREEZE - 0.054 * torch.clamp(s_ml_a_c, 0.0, 60.0), min=268.0, max=C.T_FREEZE)
        else:
            t_frz_a = C.T_FREEZE_OCEAN
        q_ice_ocn = cond_ice * (t_si_a - t_frz_a)
        hfds_ice = (1.0 - f_ice) * q_ow + f_ice * q_ice_ocn
        hfds_sea = torch.where(f_ice > 1.0e-3, hfds_ice, hfds_raw) - q_sn_ow - q_calve_c
        fields["hfds"] = hfds_sea * is_ocn_f
        for k in ("tos", "sos", "zos", "mlotst"):
            valid_masks[k] = wet0_f
        valid_masks["hfds"] = is_ocn_f
        if og.bgc is not None:
            bgc = og.bgc
            fields["fgco2"] = (bgc.fgco2 * 0.012011) * wet0_f
            fields["spco2"] = (bgc.spco2_uatm * 0.101325) * wet0_f
            fields["ph"] = bgc.ph_sfc * wet0_f
            fields["intpp"] = bgc.intpp * wet0_f
            fields["epc100"] = bgc.epc100 * wet0_f
            for k in ("fgco2", "spco2", "ph", "intpp", "epc100"):
                valid_masks[k] = wet0_f
        if include_ocean_3d:
            wet_cf = og.wet_c.to(tas.dtype)
            uo_c, vo_c = reconstruct_cell_winds(ocn_mesh, og.u_edge * og.wet_e.to(og.u_edge.dtype))
            wo_c = 0.5 * (og.w_vel[:-1] + og.w_vel[1:])
            fields["thetao"] = (og.temp - C.T_FREEZE) * wet_cf
            fields["so"] = og.sal * wet_cf
            fields["uo"] = uo_c * wet_cf
            fields["vo"] = vo_c * wet_cf
            fields["wo"] = wo_c * wet_cf
            for k in ("thetao", "so", "uo", "vo", "wo"):
                valid_masks[k] = wet_cf
            if og.bgc is not None:
                bgc = og.bgc
                fields["chl"] = (bgc.chl * 1.0e-6) * wet_cf
                fields["no3"] = (bgc.no3 * 1.0e-3) * wet_cf
                valid_masks["chl"] = wet_cf
                valid_masks["no3"] = wet_cf
                if bgc.o2 is not None:
                    fields["o2"] = (bgc.o2 * 1.0e-3) * wet_cf
                    valid_masks["o2"] = wet_cf
    else:
        fields["tos"] = (ocn_sfc.t_ocean_ml - C.T_FREEZE) * is_ocn_of
        valid_masks["tos"] = is_ocn_of

    # Sea Ice (evaluated on native ocean mesh `ocn_sfc` when fine ocean is active)
    if model.ogcm is not None and getattr(model.ogcm, "seaice_evp", None) is not None:
        f_ice_o = torch.clamp(model.ogcm.seaice_evp.a_cat.sum(dim=0), 0.0, 1.0)
    else:
        f_ice_o = torch.clamp(torch.clamp(ocn_sfc.m_seaice, min=0.0) / MC_SEAICE_CRIT, 0.0, 1.0)
    sivol = (torch.clamp(ocn_sfc.m_seaice, min=0.0) / C.RHO_SEAICE) * is_ocn_of
    siconc = f_ice_o * 100.0 * is_ocn_of
    has_ice = is_ocn_o & (f_ice_o > 1.0e-3)
    sithick = torch.where(has_ice, sivol / torch.clamp(f_ice_o, min=1.0e-3), torch.zeros_like(sivol))
    sisnthick = torch.where(has_ice, (torch.clamp(ocn_sfc.swe_seaice, min=0.0) / _sfc.RHO_SNOWPACK) / torch.clamp(f_ice_o, min=1.0e-3), torch.zeros_like(sivol))
    fields["siconc"] = siconc
    fields["sivol"] = sivol
    fields["sithick"] = sithick
    fields["sisnthick"] = sisnthick
    valid_masks["siconc"] = is_ocn_of
    valid_masks["sivol"] = is_ocn_of
    valid_masks["sithick"] = has_ice.to(tas.dtype)
    valid_masks["sisnthick"] = has_ice.to(tas.dtype)

    # Land, Snow & Biosphere
    is_terr = (mesh.surf_type != SURF_OCEAN)
    is_land = (mesh.surf_type == SURF_LAND)
    is_terr_f = is_terr.to(tas.dtype)
    is_land_f = is_land.to(tas.dtype)
    dz_soil = torch.tensor(SOIL_LAYER_DEPTHS, device=tas.device, dtype=tas.dtype).unsqueeze(1)
    soil_mass = (sfc.w_liq_soil * _sfc.RHO_WATER + sfc.w_ice_soil * _sfc.RHO_ICE_SOLID) * dz_soil  # [n_soil, nc] [kg m^-2]
    fields["snc"] = torch.clamp(f_snow, 0.0, 1.0) * 100.0 * is_terr_f
    fields["snw"] = torch.clamp(sfc.swe_land, min=0.0) * is_terr_f
    fields["mrso"] = soil_mass.sum(dim=0) * is_terr_f
    # Exact 0-10 cm upper soil moisture (Layer 0 = 0-5 cm + top 5 cm of Layer 1 = 5-20 cm)
    mrsos_10cm = soil_mass[0] + (0.05 / SOIL_LAYER_DEPTHS[1]) * soil_mass[1]
    fields["mrsos"] = mrsos_10cm * is_terr_f
    fields["mrro"] = mrro * is_terr_f
    fields["mrros"] = mrros * is_terr_f
    fields["tsl"] = sfc.t_soil * is_terr_f.unsqueeze(0)
    bio = sfc.bio
    fc4 = torch.clamp(bio.f_c4, 0.0, 1.0)
    fevg = torch.clamp(bio.f_evg, 0.0, 1.0) if bio.f_evg is not None else torch.zeros_like(fc4)
    lai_evg = bio.lai_evg if bio.lai_evg is not None else (fevg * bio.lai)
    lai_dec = bio.lai_dec if bio.lai_dec is not None else ((1.0 - fevg) * bio.lai)
    vcmax_eff = (1.0 - fc4) * bio.vcmax25_c3 + fc4 * bio.vcmax25_c4
    jmax_eff = (1.0 - fc4) * bio.jmax25_c3 + fc4 * bio.jmax25_c4
    r25_eff = (1.0 - fc4) * bio.r25_c3 + fc4 * bio.r25_c4

    fields["gpp"] = gpp_c * is_land_f
    fields["lai"] = bio.lai * is_land_f
    fields["tran"] = tran_c * is_land_f
    fields["rleaf"] = rleaf_c * is_land_f
    fields["an_net"] = an_net_c * is_land_f
    fields["hcanopy"] = bio.h_canopy * is_land_f
    fields["sroot"] = bio.s_root_cap * is_land_f
    fields["fc4"] = fc4 * is_land_f
    fields["lai_c3"] = ((1.0 - fc4) * bio.lai) * is_land_f
    fields["lai_c4"] = (fc4 * bio.lai) * is_land_f
    fields["fevg"] = fevg * is_land_f
    fields["lai_evg"] = lai_evg * is_land_f
    fields["lai_dec"] = lai_dec * is_land_f
    fields["vcmax25"] = vcmax_eff * is_land_f
    fields["jmax25"] = jmax_eff * is_land_f
    fields["vcmax25_c3"] = bio.vcmax25_c3 * is_land_f
    fields["jmax25_c3"] = bio.jmax25_c3 * is_land_f
    fields["vcmax25_c4"] = bio.vcmax25_c4 * is_land_f
    fields["jmax25_c4"] = bio.jmax25_c4 * is_land_f
    fields["vpmax25_c4"] = bio.vpmax25_c4 * is_land_f
    fields["r25_leaf"] = r25_eff * is_land_f
    lc_pos = torch.clamp(bio.lai, min=0.0)
    omega_d_diag = compute_discrete_crown_clumping(torch.full_like(lc_pos, 0.5), lc_pos, bio.chi_leaf)[1]
    lai_clumped = omega_d_diag * lc_pos
    fields["fapar"] = (1.0 - torch.exp(-0.5 * lai_clumped)) * is_land_f
    fields["chi_leaf"] = (bio.chi_leaf if bio.chi_leaf is not None else torch.zeros_like(bio.lai)) * is_land_f
    fields["n_avail_fac"] = (bio.n_avail_fac if bio.n_avail_fac is not None else torch.ones_like(bio.lai)) * is_land_f
    fields["t_home"] = (bio.ema_temp_home if bio.ema_temp_home is not None else bio.ema_temp_mid) * is_land_f
    has_tran = is_land & (tran_c > 1.0e-9)
    fields["wue"] = torch.where(has_tran, (gpp_c * 1.0e3) / torch.clamp(tran_c, min=1.0e-9), torch.zeros_like(gpp_c))
    if sd is not None:
        fields["alb_vis"] = _s2c(sd.alb_vis_dir) * is_land_f
        fields["alb_nir"] = _s2c(sd.alb_nir_dir) * is_land_f

    if model.land_carbon is not None:
        lc = model.land_carbon
        def _lc2c(t: torch.Tensor) -> torch.Tensor:
            if t.shape[0] == nc:
                return t
            if t.shape[0] % nc == 0:
                return t.reshape(nc, -1).mean(dim=-1)
            return t[:nc]
        c_veg = _lc2c(lc.c_leaf + lc.c_wood + lc.c_root)
        c_soil_tot = _lc2c(lc.c_soil.sum(dim=0) if lc.c_soil.ndim == 2 else lc.c_soil) + _lc2c(lc.c_lit_fast + lc.c_lit_slow)
        fields["cVeg"] = c_veg * is_land_f
        fields["cSoil"] = c_soil_tot * is_land_f
        fields["npp"] = _lc2c(lc.npp_kgc_m2s) * is_land_f
        fields["ra"] = _lc2c(lc.ra_kgc_m2s) * is_land_f
        fields["rh"] = _lc2c(lc.rh_kgc_m2s) * is_land_f
        fields["nbp"] = _lc2c(lc.nbp_kgc_m2s) * is_land_f
        fields["fFire"] = _lc2c(lc.fire_c_kgc_m2s) * is_land_f
        for k in ("cVeg", "cSoil", "npp", "ra", "rh", "nbp", "fFire"):
            valid_masks[k] = is_land_f
        if getattr(lc, "lulcc_c_kgc_m2s", None) is not None:
            fields["fLuc"] = _lc2c(lc.lulcc_c_kgc_m2s) * is_land_f
            valid_masks["fLuc"] = is_land_f
        if getattr(lc, "c_wood_prod", None) is not None:
            fields["cProduct"] = _lc2c(lc.c_wood_prod) * is_land_f
            valid_masks["cProduct"] = is_land_f
    if getattr(model, "maml_land", None) is not None and getattr(model.maml_land, "f_crop", None) is not None:
        fields["cropFrac"] = _s2c(model.maml_land.f_crop) * is_land_f
        fields["pastureFrac"] = _s2c(model.maml_land.f_pasture) * is_land_f
        valid_masks["cropFrac"] = is_land_f
        valid_masks["pastureFrac"] = is_land_f

    for k in ("snc", "snw", "mrso", "mrsos", "mrro", "mrros"):
        valid_masks[k] = is_terr_f
    valid_masks["tsl"] = is_terr_f.unsqueeze(0).expand_as(sfc.t_soil)
    for k in (
        "gpp", "lai", "tran", "rleaf", "an_net", "hcanopy", "sroot",
        "fc4", "lai_c3", "lai_c4", "fevg", "lai_evg", "lai_dec",
        "vcmax25", "jmax25", "vcmax25_c3", "jmax25_c3",
        "vcmax25_c4", "jmax25_c4", "vpmax25_c4", "r25_leaf",
        "fapar", "chi_leaf", "n_avail_fac", "t_home",
    ):
        valid_masks[k] = is_land_f
    valid_masks["wue"] = has_tran.to(tas.dtype)
    if sd is not None:
        valid_masks["alb_vis"] = is_land_f
        valid_masks["alb_nir"] = is_land_f

    if include_cosp:
        from aoba.satellite_sim import run_aoba_cosp2

        f_cld_host = rc["f_cld"][:nz] if "f_cld" in rc else None
        if has_crm_stu:
            qp_sub = crm.q_p[:nz]
            t_cold = temp_c[:nz, :, None, None] < 263.15
            q_r_c = torch.where(t_cold, torch.zeros_like(qp_sub), qp_sub)
            q_s_c = torch.where(t_cold, qp_sub, torch.zeros_like(qp_sub))
            q_g_c = None
        else:
            q_r_c = getattr(crm, "q_r", None)
            q_s_c = getattr(crm, "q_s", None)
            q_g_c = getattr(crm, "q_g", None)
        re_liq_fb = float(getattr(model.cfg, "re_liq_um", 10.8))
        re_ice_fb = float(getattr(model.cfg, "re_ice_um", 44.0))
        re_liq_cosp: float | torch.Tensor = re_liq_fb
        re_ice_cosp: float | torch.Tensor = re_ice_fb
        nc_c_m = getattr(crm, "n_c", None)
        ni_c_m = getattr(crm, "n_i", None)
        if nc_c_m is not None or ni_c_m is not None:
            from aoba.microphysics import diagnose_cloud_effective_radii

            def _cmean(t: torch.Tensor | None) -> torch.Tensor | None:
                return t[:nz].reshape(nz, nc, -1).mean(dim=-1) if t is not None else None

            re_l_2d, re_i_2d = diagnose_cloud_effective_radii(
                _cmean(crm.rho_d),  # type: ignore[arg-type]
                _cmean(crm.q_c),  # type: ignore[arg-type]
                _cmean(crm.q_i),  # type: ignore[arg-type]
                _cmean(nc_c_m),
                _cmean(ni_c_m),
                re_liq_fallback=re_liq_fb,
                re_ice_fallback=re_ice_fb,
            )
            if nc_c_m is not None:
                re_liq_cosp = re_l_2d
            if ni_c_m is not None:
                re_ice_cosp = re_i_2d
        cosp_fields, cosp_masks = run_aoba_cosp2(
            pres_c=pres_c[:nz],
            temp_c=temp_c[:nz],
            z_c=atmos.z_c[:nz],
            rho_d=atmos.rho_d[:nz],
            dz_c=atmos.dz_c[:nz],
            t_skin=t_skin,
            q_c=crm.q_c,
            q_i=crm.q_i,
            q_r=q_r_c,
            q_s=q_s_c,
            q_g=q_g_c,
            f_cld=f_cld_host,
            re_liq_um=re_liq_cosp,
            re_ice_um=re_ice_cosp,
            cloud_sw_inhomog=float(getattr(model.cfg, "cloud_sw_inhomog", 0.72)),
        )
        fields.update(cosp_fields)
        valid_masks.update(cosp_masks)

    return fields, valid_masks


def _resolve_cmip7_acc_device(dev: torch.device) -> torch.device:
    """Offload large monthly CMIP7 accumulators to CPU on MPS or CUDA GPUs with <= 48 GiB VRAM."""
    if dev.type == "mps":
        return torch.device("cpu")
    if dev.type == "cuda" and torch.cuda.is_available():
        try:
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            mem_gb = float(torch.cuda.get_device_properties(idx).total_memory) / (1024.0 ** 3)
            if mem_gb <= 48.0:
                return torch.device("cpu")
        except Exception:
            pass
    return dev


@dataclass
class CMIP7MonthlyAccumulator:
    """Accumulates CMIP7 monthly mean fields (with NaN-safe masking) and daily `tasmax`/`tasmin`."""

    include_plev19: bool = True
    include_ocean_3d: bool = True
    include_cosp: bool = False
    acc_device: torch.device | None = None
    sums: dict[str, torch.Tensor] = field(default_factory=dict)
    counts: dict[str, torch.Tensor] = field(default_factory=dict)
    sample_count: int = 0
    day_tas_max: torch.Tensor | None = None
    day_tas_min: torch.Tensor | None = None
    tasmax_sum: torch.Tensor | None = None
    tasmin_sum: torch.Tensor | None = None
    day_extrema_count: int = 0
    moc_sums: dict[str, np.ndarray] = field(default_factory=dict)
    moc_counts: dict[str, np.ndarray] = field(default_factory=dict)
    moc_lat_bins: np.ndarray | None = None
    moc_sample_count: int = 0

    def update_step_extrema(self, model: "AOBAState", *, end_of_day: bool) -> None:
        """Track daily max/min of 2-m air temperature for CMIP7 `tasmax` and `tasmin`."""
        tas = _diagnose_tas_cell(model)
        if self.day_tas_max is None or self.day_tas_min is None:
            self.day_tas_max = tas.clone()
            self.day_tas_min = tas.clone()
        else:
            if self.day_tas_max.device != tas.device:
                self.day_tas_max = self.day_tas_max.to(device=tas.device)
            if self.day_tas_min.device != tas.device:
                self.day_tas_min = self.day_tas_min.to(device=tas.device)
            self.day_tas_max = torch.maximum(self.day_tas_max, tas)
            self.day_tas_min = torch.minimum(self.day_tas_min, tas)
        if end_of_day:
            if self.tasmax_sum is None or self.tasmin_sum is None:
                self.tasmax_sum = self.day_tas_max.clone()
                self.tasmin_sum = self.day_tas_min.clone()
            else:
                if self.tasmax_sum.device != self.day_tas_max.device:
                    self.tasmax_sum = self.tasmax_sum.to(device=self.day_tas_max.device)
                if self.tasmin_sum.device != self.day_tas_min.device:
                    self.tasmin_sum = self.tasmin_sum.to(device=self.day_tas_min.device)
                self.tasmax_sum += self.day_tas_max
                self.tasmin_sum += self.day_tas_min
            self.day_extrema_count += 1
            self.day_tas_max = None
            self.day_tas_min = None

    def sample(self, model: "AOBAState") -> None:
        """Add one instantaneous sample of all CMIP7 fields to the active monthly window."""
        fields, masks = sample_cmip7_fields(
            model,
            include_plev19=self.include_plev19,
            include_ocean_3d=self.include_ocean_3d,
            include_cosp=self.include_cosp,
        )
        if not fields:
            self.sample_count += 1
            return
        src_dev = next(iter(fields.values())).device
        acc_dev = self.acc_device if self.acc_device is not None else _resolve_cmip7_acc_device(src_dev)
        def _own_acc_tensor(t: torch.Tensor) -> torch.Tensor:
            # Materialize contiguous owned storage so expanded 0-stride masks (e.g. `tsl`)
            # never trigger self-overlapping in-place accumulation errors across devices.
            return t.detach().contiguous().to(acc_dev).clone()

        if self.sample_count == 0:
            self.sums = {}
            for k, v in fields.items():
                if k in masks:
                    self.sums[k] = _own_acc_tensor(torch.nan_to_num(v, nan=0.0) * masks[k])
                else:
                    self.sums[k] = _own_acc_tensor(v)
            self.counts = {k: _own_acc_tensor(m) for k, m in masks.items()}
        else:
            for k, v in fields.items():
                v_clean = (torch.nan_to_num(v, nan=0.0) * masks[k] if k in masks else v).detach().to(acc_dev)
                if k in self.sums:
                    self.sums[k] += v_clean
                else:
                    self.sums[k] = _own_acc_tensor(v_clean)
            for k, m in masks.items():
                if k in self.counts:
                    self.counts[k] += m.detach().to(acc_dev)
                else:
                    self.counts[k] = _own_acc_tensor(m)
        self.sample_count += 1
        if model.ogcm is not None:
            from aoba.ocean_ogcm import compute_moc_and_oht_profiles

            ocn_mesh_m = model.ocn_mesh if model.ocn_mesh is not None else model.mesh
            moc_d = compute_moc_and_oht_profiles(model.ogcm, ocn_mesh_m)
            self.moc_lat_bins = moc_d["lat_moc"]
            for mk in ("msftmz_atl", "msftmz_glob", "oht_atl", "oht_glob"):
                arr = moc_d[mk].astype(np.float64, copy=False)
                valid = np.isfinite(arr)
                arr_c = np.where(valid, arr, 0.0)
                cnt_c = valid.astype(np.int32)
                if mk not in self.moc_sums or self.moc_sample_count == 0:
                    self.moc_sums[mk] = arr_c.copy()
                    self.moc_counts[mk] = cnt_c.copy()
                else:
                    self.moc_sums[mk] += arr_c
                    self.moc_counts[mk] += cnt_c
            self.moc_sample_count += 1

    def to_xarray(self, model: "AOBAState", *, reset_shadow_maps: bool = False) -> xr.Dataset:
        """Finalize the current monthly window into a CF-1.11 / UGRID-1.0 / CMIP7 `xarray.Dataset`."""
        mesh = model.mesh
        t_days = np.array([model.sim_time_sec / C.SECONDS_PER_DAY], dtype=np.float64)
        inv = 1.0 / float(max(self.sample_count, 1))

        ocn_cell_dim = "n_cell_ocn" if model.ocn_mesh is not None else "n_cell"
        data_vars: dict[str, Any] = {}
        for name, s_arr in self.sums.items():
            if name in self.counts:
                cnt = self.counts[name]
                mean_t = torch.where(cnt > 0.0, s_arr / torch.clamp(cnt, min=1.0), torch.full_like(s_arr, float("nan")))
            else:
                mean_t = s_arr * inv
            arr_np = mean_t.detach().cpu().numpy().astype(np.float32)

            if name == "zostoga":
                dims = ("time",)
                arr_out = arr_np.reshape(1)
            elif name in ("clisccp", "clmodis"):
                dims = ("time", "plev7", "tau7", "n_cell")
                arr_out = arr_np[None, :, :, :]
            elif name == "cfadDbze94":
                dims = ("time", "alt15", "dbze15")
                arr_out = arr_np[None, :, :]
            elif name in CMIP7_PLEV19_VARS:
                dims = ("time", "plev", "n_cell")
                arr_out = arr_np[None, :, :]
            elif name in CMIP7_OCEAN_3D_VARS:
                dims = ("time", "lev", ocn_cell_dim)
                arr_out = arr_np[None, :, :]
            elif name in CMIP7_OCEAN_2D_VARS:
                dims = ("time", ocn_cell_dim)
                arr_out = arr_np[None, :]
            elif name in CMIP7_SOIL_3D_VARS:
                dims = ("time", "depth_soil", "n_cell")
                arr_out = arr_np[None, :, :]
            else:
                dims = ("time", "n_cell")
                arr_out = arr_np[None, :]
            data_vars[name] = (dims, arr_out, _var_attrs(name))

        # Monthly mean of daily max/min near-surface temperature (`tasmax`, `tasmin`)
        if self.tasmax_sum is not None and self.day_extrema_count > 0:
            inv_e = 1.0 / float(self.day_extrema_count)
            data_vars["tasmax"] = (
                ("time", "n_cell"),
                (self.tasmax_sum * inv_e).detach().cpu().numpy().astype(np.float32)[None, :],
                _var_attrs("tasmax", cell_methods="area: mean time: maximum within days time: mean over days"),
            )
            data_vars["tasmin"] = (
                ("time", "n_cell"),
                (self.tasmin_sum * inv_e).detach().cpu().numpy().astype(np.float32)[None, :],
                _var_attrs("tasmin", cell_methods="area: mean time: minimum within days time: mean over days"),
            )
        elif "tas" in data_vars:
            data_vars["tasmax"] = (("time", "n_cell"), data_vars["tas"][1].copy(), _var_attrs("tasmax"))
            data_vars["tasmin"] = (("time", "n_cell"), data_vars["tas"][1].copy(), _var_attrs("tasmin"))

        # Emergent Koppen-Geiger climate classification
        from aoba.coupled_model import diagnose_model_koppen_geiger

        kg30, kg5 = diagnose_model_koppen_geiger(model)
        data_vars["koppen_code"] = (("time", "n_cell"), kg30.detach().cpu().numpy()[None, :], _var_attrs("koppen_code", cell_methods="area: mean time: point"))
        data_vars["koppen_major"] = (("time", "n_cell"), kg5.detach().cpu().numpy()[None, :], _var_attrs("koppen_major", cell_methods="area: mean time: point"))

        # Spatial Teacher-Student Shadow Divergence Maps (when OSSP shadow diagnostics active)
        if getattr(model, "crm_distill", None) is not None or getattr(model, "rad_distill", None) is not None:
            from aoba.crm_self_distill import consume_distill_shadow_maps

            s_maps = consume_distill_shadow_maps(
                getattr(model, "crm_distill", None),
                getattr(model, "rad_distill", None),
                reset=bool(reset_shadow_maps),
            )
            for sk, sv in s_maps.items():
                if sk in CMIP7_META:
                    data_vars[sk] = (("time", "n_cell"), sv.detach().cpu().numpy().astype(np.float32)[None, :], _var_attrs(sk))

        cal = getattr(model, "calendar", None)
        start_date = getattr(cal, "start_date", "2000-03-20") if cal is not None else "2000-03-20"
        cal_type = getattr(cal, "calendar_type", "noleap") if cal is not None else "noleap"
        coords: dict[str, Any] = {
            "time": ("time", t_days, {"units": f"days since {start_date} 00:00:00", "calendar": str(cal_type)}),
            "lat_cell": ("n_cell", np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_north"}),
            "lon_cell": ("n_cell", np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_east"}),
            "depth_soil": ("depth_soil", np.cumsum(SOIL_LAYER_DEPTHS, dtype=np.float32) - 0.5 * np.array(SOIL_LAYER_DEPTHS, dtype=np.float32), {"units": "m", "positive": "down"}),
        }
        if model.ocn_mesh is not None:
            coords["lat_cell_ocn"] = ("n_cell_ocn", np.rad2deg(model.ocn_mesh.lat_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_north"})
            coords["lon_cell_ocn"] = ("n_cell_ocn", np.rad2deg(model.ocn_mesh.lon_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_east"})
        if self.include_plev19:
            coords["plev"] = ("plev", np.array(CMIP7_PLEV19_PA, dtype=np.float32), {"units": "Pa", "positive": "down", "axis": "Z"})
        if self.include_cosp or ("clisccp" in data_vars) or ("cfadDbze94" in data_vars):
            from aoba.satellite_sim import COSP_ALT15_MID_M, COSP_CTP7_MID_HPA, COSP_DBZE15_MID, COSP_TAU7_MID

            coords["plev7"] = ("plev7", np.array(COSP_CTP7_MID_HPA, dtype=np.float32), {"units": "hPa", "positive": "down"})
            coords["tau7"] = ("tau7", np.array(COSP_TAU7_MID, dtype=np.float32), {"units": "1"})
            coords["alt15"] = ("alt15", np.array(COSP_ALT15_MID_M, dtype=np.float32), {"units": "m", "positive": "up"})
            coords["dbze15"] = ("dbze15", np.array(COSP_DBZE15_MID, dtype=np.float32), {"units": "dBZ"})
        if model.ogcm is not None:
            coords["lev"] = ("lev", model.ogcm.z_c.detach().cpu().numpy().astype(np.float32), {"units": "m", "positive": "down", "axis": "Z"})
            # Atlantic & Global Meridional Overturning Streamfunction & Poleward Ocean Heat Transport
            if self.moc_sample_count > 0 and self.moc_lat_bins is not None and len(self.moc_sums) == 4:
                moc_d: dict[str, np.ndarray] = {"lat_moc": self.moc_lat_bins}
                for mk in ("msftmz_atl", "msftmz_glob", "oht_atl", "oht_glob"):
                    cnt = self.moc_counts[mk]
                    moc_d[mk] = np.where(cnt > 0, self.moc_sums[mk] / np.maximum(cnt, 1), np.nan).astype(np.float32)
            else:
                from aoba.ocean_ogcm import compute_moc_and_oht_profiles

                ocn_mesh_m = model.ocn_mesh if model.ocn_mesh is not None else mesh
                moc_d = compute_moc_and_oht_profiles(model.ogcm, ocn_mesh_m)
            coords["lat_moc"] = ("lat_moc", moc_d["lat_moc"], {"units": "degrees_north"})
            data_vars["msftmz_atl"] = (("time", "lat_moc", "lev"), moc_d["msftmz_atl"][None, :, :], _var_attrs("msftmz_atl"))
            data_vars["msftmz_glob"] = (("time", "lat_moc", "lev"), moc_d["msftmz_glob"][None, :, :], _var_attrs("msftmz_glob"))
            data_vars["oht_atl"] = (("time", "lat_moc"), moc_d["oht_atl"][None, :], _var_attrs("oht_atl"))
            data_vars["oht_glob"] = (("time", "lat_moc"), moc_d["oht_glob"][None, :], _var_attrs("oht_glob"))

        from aoba.io_zarr import build_output_provenance_attrs

        mon_attrs = build_output_provenance_attrs(model.cfg, device=model.atmos.rho_d.device)
        mon_attrs.update({
            "Conventions": "CF-1.11 UGRID-1.0",
            "cmip7_dreq": "v1.2 ESM-BCV",
            "source_id": "AOBA-3-3",
            "model": "AOBA (Ab initio Ocean-Biosphere-Atmosphere model)",
            "experiment_id": str(getattr(model.cfg, "cmip_experiment_id", "piControl")),
            "variant_label": str(getattr(model.cfg, "cmip_variant_label", "r1i1p1f1")),
            "parent_experiment_id": str(getattr(model.cfg, "cmip_parent_experiment_id", "piControl")),
            "branch_time_in_parent": float(getattr(model.cfg, "cmip_branch_time_in_parent", 0.0)),
            "glevel": model.cfg.glevel,
            "ocean_glevel": model.cfg.ocean_glevel if model.cfg.ocean_glevel > 0 else model.cfg.glevel,
            "co2_ppmv": float(model.current_co2_ppmv()),
            "ch4_ppmv": float(model.current_ch4_ppmv()),
            "n2o_ppmv": float(model.current_n2o_ppmv()),
            "cfc12eq_ppbv": float(model.current_cfc12eq_ppbv()) if hasattr(model, "current_cfc12eq_ppbv") else 0.0,
            "o3_ecl_ppbv": float(model.current_o3_ecl_ppbv()) if hasattr(model, "current_o3_ecl_ppbv") else float(model.cfg.o3_ecl_ppbv),
        })
        return xr.Dataset(
            data_vars=data_vars,
            coords=coords,
            attrs=mon_attrs,
        )

    def reset(self) -> None:
        self.sums.clear()
        self.counts.clear()
        self.sample_count = 0
        self.day_tas_max = None
        self.day_tas_min = None
        self.tasmax_sum = None
        self.tasmin_sum = None
        self.day_extrema_count = 0
        self.moc_sums.clear()
        self.moc_counts.clear()
        self.moc_lat_bins = None
        self.moc_sample_count = 0

    def state_dict_cpu(self) -> dict[str, Any]:
        return {
            "sums": {k: v.detach().cpu() for k, v in self.sums.items()},
            "counts": {k: v.detach().cpu() for k, v in self.counts.items()},
            "sample_count": self.sample_count,
            "day_tas_max": self.day_tas_max.detach().cpu() if self.day_tas_max is not None else None,
            "day_tas_min": self.day_tas_min.detach().cpu() if self.day_tas_min is not None else None,
            "tasmax_sum": self.tasmax_sum.detach().cpu() if self.tasmax_sum is not None else None,
            "tasmin_sum": self.tasmin_sum.detach().cpu() if self.tasmin_sum is not None else None,
            "day_extrema_count": self.day_extrema_count,
            "moc_sums": {k: v.copy() for k, v in self.moc_sums.items()},
            "moc_counts": {k: v.copy() for k, v in self.moc_counts.items()},
            "moc_lat_bins": self.moc_lat_bins.copy() if self.moc_lat_bins is not None else None,
            "moc_sample_count": self.moc_sample_count,
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device) -> None:
        acc_dev = self.acc_device if self.acc_device is not None else _resolve_cmip7_acc_device(device)
        self.sums = {
            k: v.detach().contiguous().to(device=acc_dev).clone()
            for k, v in (state.get("sums") or {}).items()
        }
        self.counts = {
            k: v.detach().contiguous().to(device=acc_dev).clone()
            for k, v in (state.get("counts") or {}).items()
        }
        self.sample_count = int(state.get("sample_count", 0))
        self.day_tas_max = state["day_tas_max"].to(device=device) if state.get("day_tas_max") is not None else None
        self.day_tas_min = state["day_tas_min"].to(device=device) if state.get("day_tas_min") is not None else None
        self.tasmax_sum = state["tasmax_sum"].to(device=device) if state.get("tasmax_sum") is not None else None
        self.tasmin_sum = state["tasmin_sum"].to(device=device) if state.get("tasmin_sum") is not None else None
        self.day_extrema_count = int(state.get("day_extrema_count", 0))
        self.moc_sums = {k: np.asarray(v, dtype=np.float64).copy() for k, v in (state.get("moc_sums") or {}).items()}
        self.moc_counts = {k: np.asarray(v, dtype=np.int32).copy() for k, v in (state.get("moc_counts") or {}).items()}
        lb = state.get("moc_lat_bins")
        self.moc_lat_bins = np.asarray(lb, dtype=np.float32).copy() if lb is not None else None
        self.moc_sample_count = int(state.get("moc_sample_count", 0))


@dataclass
class CMIP7DailyAccumulator:
    """Accumulates daily-mean CMIP7 2D + key pressure-level fields and daily step extrema.

    Stores completed daily records on CPU in float32 and flushes once per calendar month
    to `cmip7_daily.zarr`, supporting MJO Wheeler-Kiladis, storm-track, blocking, TC
    intensity, and ETCCDI extreme-index validation with minimal VRAM and disk footprint.
    """

    sums: dict[str, torch.Tensor] = field(default_factory=dict)
    counts: dict[str, torch.Tensor] = field(default_factory=dict)
    sample_count: int = 0
    day_tas_max: torch.Tensor | None = None
    day_tas_min: torch.Tensor | None = None
    day_wind_max: torch.Tensor | None = None
    records: dict[str, list[np.ndarray]] = field(default_factory=dict)
    time_days: list[float] = field(default_factory=list)

    def update_step_extrema(self, model: "AOBAState") -> None:
        """Track instantaneous step-level daily max/min of `tas` and max of `sfcWind`."""
        tas = _diagnose_tas_cell(model)
        from aoba.scvt_ac_grid import get_atmos_cell_winds

        u_c, v_c = get_atmos_cell_winds(model.mesh, model.atmos)
        ws = torch.hypot(u_c[0], v_c[0])
        if self.day_tas_max is None or self.day_tas_min is None or self.day_wind_max is None:
            self.day_tas_max = tas.detach().clone()
            self.day_tas_min = tas.detach().clone()
            self.day_wind_max = ws.detach().clone()
        else:
            dev = tas.device
            if self.day_tas_max.device != dev:
                self.day_tas_max = self.day_tas_max.to(dev)
                self.day_tas_min = self.day_tas_min.to(dev)
                self.day_wind_max = self.day_wind_max.to(dev)
            self.day_tas_max = torch.maximum(self.day_tas_max, tas.detach())
            self.day_tas_min = torch.minimum(self.day_tas_min, tas.detach())
            self.day_wind_max = torch.maximum(self.day_wind_max, ws.detach())

    def sample(self, model: "AOBAState") -> None:
        """Accumulate one sub-daily sample into the current day's mean buffers."""
        mesh = model.mesh
        atmos = model.atmos
        sfc = model.sfc
        crm = model.crm
        rc = model.rad_cache
        nc = int(mesh.n_cells)
        pres_c, _, temp_c = diagnose_pressure_temperature(atmos.rho_d, atmos.theta_m, atmos.q_v)
        from aoba.scvt_ac_grid import get_atmos_cell_winds

        u_c, v_c = get_atmos_cell_winds(mesh, atmos)
        dz0 = atmos.z_c[0] - atmos.z_w[0]
        p_sfc = pres_c[0] + C.GRAVITY * atmos.rho_d[0] * (1.0 + atmos.q_v[0]) * dz0
        tv0 = temp_c[0] * (1.0 + C.ZVIR * atmos.q_v[0])
        z_s = torch.clamp(atmos.z_w[0], min=0.0)
        tv_sfc = torch.where(tv0 < 255.0, 0.5 * (255.0 + tv0), tv0)
        tv_msl = torch.minimum(tv_sfc + 0.0065 * z_s, torch.full_like(tv_sfc, 290.5))
        tv_sfc = torch.where(tv_sfc > 290.5, 0.5 * (290.5 + tv_sfc), tv_sfc)
        psl = p_sfc * torch.exp((C.GRAVITY * z_s) / (C.R_D * torch.clamp(0.5 * (tv_sfc + tv_msl), min=180.0)))

        sd = model.last_sfc_diag_sub
        def _s2c(t: torch.Tensor) -> torch.Tensor:
            return t.reshape(nc, -1).mean(dim=-1)

        t_skin = (
            torch.pow(torch.clamp(sd.t_rad_sfc, min=100.0).pow(4).reshape(nc, -1).mean(dim=-1), 0.25)
            if (sd is not None and getattr(sd, "t_rad_sfc", None) is not None)
            else torch.where(mesh.surf_type == SURF_OCEAN, sfc.t_ocean_ml, sfc.t_canopy)
        )
        tas = 0.35 * t_skin + 0.65 * temp_c[0]
        rain = rc.get("rain", torch.zeros_like(tas))
        snow = rc.get("snow", torch.zeros_like(tas))
        pr = rain + snow
        prc = (
            (_s2c(rc["rain_sub"]) * torch.sigmoid((_s2c(rc["rain_sub"] + rc["snow_sub"]) * C.SECONDS_PER_DAY - 8.0) / 4.0))
            if ("rain_sub" in rc and "snow_sub" in rc)
            else torch.zeros_like(pr)
        )
        evap = rc.get("evap", torch.zeros_like(tas))
        hfss = rc.get("shf", torch.zeros_like(tas))
        hfls = _s2c(sd.lhf) if sd is not None else (evap * C.L_V0)
        olr = rc.get("olr", torch.zeros_like(tas))
        asr = rc.get("asr", torch.zeros_like(tas))
        rsdt = rc["sw_toa"] if "sw_toa" in rc else (model.last_s_toa if model.last_s_toa is not None else torch.zeros_like(tas))
        rsut = torch.clamp(rsdt - asr, min=0.0)
        rsds = rc.get("sw1_dir", 0.0) + rc.get("sw1_dif", 0.0) + rc.get("sw2_dir", 0.0) + rc.get("sw2_dif", 0.0)
        if not isinstance(rsds, torch.Tensor):
            rsds = torch.zeros_like(tas)
        prw = (atmos.rho_d * atmos.q_v * atmos.dz_c).sum(dim=0)
        dz_4 = atmos.dz_c[:, :, None, None]
        lwp_4 = crm.rho_d * crm.q_c * dz_4
        has_crm_stu_d = bool(getattr(model.cfg, "enable_crm_self_distill", False)) and (getattr(model, "crm_distill", None) is not None)
        qs_4_raw = None if has_crm_stu_d else getattr(crm, "q_s", None)
        qs_4 = (
            qs_4_raw
            if qs_4_raw is not None
            else torch.where(temp_c[: lwp_4.shape[0], :, None, None] < 263.15, crm.q_p, torch.zeros_like(crm.q_p))
        )
        iwp_sub = (crm.rho_d * (crm.q_i + 0.5 * qs_4) * dz_4).sum(dim=0)
        clwvi = (lwp_4.sum(dim=0) + iwp_sub).reshape(nc, -1).mean(dim=-1)
        clivi = iwp_sub.reshape(nc, -1).mean(dim=-1)
        tau_4 = 150.0 * lwp_4 + 27.3 * (crm.rho_d * crm.q_i * dz_4) + 6.5 * float(C.RAD_SNOW_OPT_FRAC) * (crm.rho_d * qs_4 * dz_4)
        clt = ((tau_4.sum(dim=0) > 0.30).to(tas.dtype).reshape(nc, -1).mean(dim=-1)) * 100.0
        is_terr_f = (mesh.surf_type != SURF_OCEAN).to(tas.dtype)
        dz_soil = torch.tensor(SOIL_LAYER_DEPTHS, device=tas.device, dtype=tas.dtype).unsqueeze(1)
        soil_mass = (sfc.w_liq_soil * _sfc.RHO_WATER + sfc.w_ice_soil * _sfc.RHO_ICE_SOLID) * dz_soil
        mrsos = (soil_mass[0] + (0.05 / SOIL_LAYER_DEPTHS[1]) * soil_mass[1]) * is_terr_f
        mrro = (_s2c(sd.runoff_total) if sd is not None else torch.zeros_like(tas)) * is_terr_f

        # Key pressure-level 2D slices (850, 500, 200 hPa)
        w_center = 0.5 * (atmos.w[:-1] + atmos.w[1:])
        wap_m = -atmos.rho_d * (1.0 + atmos.q_n + atmos.q_p) * C.GRAVITY * w_center
        p_850 = (85000.0,)
        p_500 = (50000.0,)
        p_200 = (20000.0,)
        ua850, _ = interp_model_to_plev19(u_c, pres_c, p_sfc, p_850)
        va850, _ = interp_model_to_plev19(v_c, pres_c, p_sfc, p_850)
        ta850, _ = interp_model_to_plev19(temp_c, pres_c, p_sfc, p_850)
        hus850, _ = interp_model_to_plev19(atmos.q_v, pres_c, p_sfc, p_850)
        ta500, _ = interp_model_to_plev19(temp_c, pres_c, p_sfc, p_500)
        zg500, _ = interp_model_to_plev19(atmos.z_c, pres_c, p_sfc, p_500)
        wap500, _ = interp_model_to_plev19(wap_m, pres_c, p_sfc, p_500)
        ua200, _ = interp_model_to_plev19(u_c, pres_c, p_sfc, p_200)
        va200, _ = interp_model_to_plev19(v_c, pres_c, p_sfc, p_200)

        snap: dict[str, torch.Tensor] = {
            "tas": tas, "pr": pr, "prc": prc, "evspsbl": evap, "psl": psl,
            "sfcWind": torch.hypot(u_c[0], v_c[0]), "uas": u_c[0], "vas": v_c[0],
            "rlut": olr, "rsut": rsut, "rsds": rsds, "hfls": hfls, "hfss": hfss,
            "prw": prw, "clt": clt, "clwvi": clwvi, "clivi": clivi,
            "mrsos": mrsos, "mrro": mrro,
            "ua850": ua850[0], "ua200": ua200[0], "va850": va850[0], "va200": va200[0],
            "ta850": ta850[0], "ta500": ta500[0], "zg500": zg500[0], "wap500": wap500[0],
            "hus850": hus850[0],
        }
        cpu = torch.device("cpu")
        for k, v in snap.items():
            v_f = v.detach().to(device=cpu, dtype=torch.float32)
            valid = torch.isfinite(v_f).to(torch.float32)
            v_c = torch.nan_to_num(v_f, nan=0.0)
            if self.sample_count == 0 or k not in self.sums:
                self.sums[k] = v_c.clone()
                self.counts[k] = valid.clone()
            else:
                self.sums[k] += v_c
                self.counts[k] += valid
        self.sample_count += 1

    def finalize_day(self, sim_time_days: float) -> None:
        """Close the active day window and store one CPU float32 record per variable."""
        if self.sample_count <= 0:
            return
        self.time_days.append(float(sim_time_days))
        for k in CMIP7_DAILY_MEAN_VARS:
            if k not in self.sums:
                continue
            cnt = self.counts[k]
            mean_arr = torch.where(cnt > 0.0, self.sums[k] / torch.clamp(cnt, min=1.0), torch.full_like(self.sums[k], float("nan")))
            self.records.setdefault(k, []).append(mean_arr.numpy().astype(np.float32))
        if self.day_tas_max is not None and self.day_tas_min is not None and self.day_wind_max is not None:
            self.records.setdefault("tasmax", []).append(self.day_tas_max.detach().cpu().numpy().astype(np.float32))
            self.records.setdefault("tasmin", []).append(self.day_tas_min.detach().cpu().numpy().astype(np.float32))
            self.records.setdefault("sfcWindmax", []).append(self.day_wind_max.detach().cpu().numpy().astype(np.float32))
        elif "tas" in self.records and self.records["tas"]:
            self.records.setdefault("tasmax", []).append(self.records["tas"][-1].copy())
            self.records.setdefault("tasmin", []).append(self.records["tas"][-1].copy())
            self.records.setdefault("sfcWindmax", []).append(self.records["sfcWind"][-1].copy())
        self.sums.clear()
        self.counts.clear()
        self.sample_count = 0
        self.day_tas_max = None
        self.day_tas_min = None
        self.day_wind_max = None

    def has_records(self) -> bool:
        return len(self.time_days) > 0

    def to_xarray(self, model: "AOBAState") -> xr.Dataset:
        """Convert buffered daily records into a CF-1.11 / UGRID-1.0 `xarray.Dataset`."""
        mesh = model.mesh
        data_vars: dict[str, Any] = {}
        for k, arr_list in self.records.items():
            if not arr_list:
                continue
            cm = (
                "area: mean time: maximum within days" if k in ("tasmax", "sfcWindmax")
                else "area: mean time: minimum within days" if k == "tasmin"
                else "area: mean time: mean"
            )
            data_vars[k] = (("time", "n_cell"), np.stack(arr_list, axis=0).astype(np.float32), _var_attrs(k, cell_methods=cm))
        cal = getattr(model, "calendar", None)
        start_date = getattr(cal, "start_date", "1850-01-01") if cal is not None else "1850-01-01"
        cal_type = getattr(cal, "calendar_type", "gregorian") if cal is not None else "gregorian"
        coords: dict[str, Any] = {
            "time": ("time", np.array(self.time_days, dtype=np.float64), {"units": f"days since {start_date} 00:00:00", "calendar": str(cal_type)}),
            "lat_cell": ("n_cell", np.rad2deg(mesh.lat_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_north"}),
            "lon_cell": ("n_cell", np.rad2deg(mesh.lon_cell.detach().cpu().numpy()).astype(np.float32), {"units": "degrees_east"}),
        }
        from aoba.io_zarr import build_output_provenance_attrs

        attrs = build_output_provenance_attrs(model.cfg, device=model.atmos.rho_d.device)
        attrs.update({
            "Conventions": "CF-1.11 UGRID-1.0",
            "cmip7_dreq": "v1.2 day",
            "experiment_id": str(getattr(model.cfg, "cmip_experiment_id", "piControl")),
            "variant_label": str(getattr(model.cfg, "cmip_variant_label", "r1i1p1f1")),
        })
        return xr.Dataset(data_vars=data_vars, coords=coords, attrs=attrs)

    def reset_records(self) -> None:
        self.records.clear()
        self.time_days.clear()

    def reset(self) -> None:
        self.sums.clear()
        self.counts.clear()
        self.sample_count = 0
        self.day_tas_max = None
        self.day_tas_min = None
        self.day_wind_max = None
        self.records.clear()
        self.time_days.clear()

    def state_dict_cpu(self) -> dict[str, Any]:
        return {
            "sums": {k: v.detach().cpu() for k, v in self.sums.items()},
            "counts": {k: v.detach().cpu() for k, v in self.counts.items()},
            "sample_count": self.sample_count,
            "day_tas_max": self.day_tas_max.detach().cpu() if self.day_tas_max is not None else None,
            "day_tas_min": self.day_tas_min.detach().cpu() if self.day_tas_min is not None else None,
            "day_wind_max": self.day_wind_max.detach().cpu() if self.day_wind_max is not None else None,
            "records": {k: [a.copy() for a in lst] for k, lst in self.records.items()},
            "time_days": list(self.time_days),
        }

    def load_state_dict(self, state: dict[str, Any], device: torch.device) -> None:
        cpu = torch.device("cpu")
        self.sums = {k: v.detach().to(cpu).clone() for k, v in (state.get("sums") or {}).items()}
        self.counts = {k: v.detach().to(cpu).clone() for k, v in (state.get("counts") or {}).items()}
        self.sample_count = int(state.get("sample_count", 0))
        self.day_tas_max = state["day_tas_max"].to(device) if state.get("day_tas_max") is not None else None
        self.day_tas_min = state["day_tas_min"].to(device) if state.get("day_tas_min") is not None else None
        self.day_wind_max = state["day_wind_max"].to(device) if state.get("day_wind_max") is not None else None
        self.records = {k: [np.asarray(a, dtype=np.float32).copy() for a in lst] for k, lst in (state.get("records") or {}).items()}
        self.time_days = [float(t) for t in (state.get("time_days") or [])]
