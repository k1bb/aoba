---
name: spinup-annual-audit
description: >-
  Canonical annual inspection checklist and runbook for AOBA coupled spin-up runs
  (piControl, GreenSahara 6ka, Pangaea 250Ma). Ensures every year-end audit checks
  the exact same atmosphere, OSSP, ocean, sea-ice, regional tropical-forest
  (LAI, h_canopy, f_evg, f_c4, VegC, CUE), ocean BGC, chemistry, and conservation
  metrics, and records newly discovered checks as the spin-up progresses.
---

# AOBA Spin-Up Annual Audit Runbook

> **Evaluation Baseline**: Always evaluate biases and equilibrium targets against **pre-industrial `piControl` (1850, $\mathrm{CO}_2 = 284.3\ \mathrm{ppmv}$, natural-only aerosols, zero ODS/CFC ozone depletion)** rather than present-day (2020s) observations:
> - `Ts`: 286.5–288.0 K | `P, E`: 2.6–3.0 mm/d (`P_ocean 2.9–3.1 > P_land 2.1–2.4`) | `PRW`: 23–26 kg/m² | `LWP/IWP`: 50–90 / 20–45 g/m²
> - `OLR`: ITCZ 230–242 vs Subtropics 255–270 W/m² | `|NetTOA| < 0.5 W/m²` (spinup converging to 0) | `Lightning`: Land 6–10 / Ocean 0.7–1.2 / Polar < 0.2 km⁻² yr⁻¹
> - `OSSP`: `dTh < 0.20 K`, `dOLR < 6 W/m²`, `dP < 2.5 mm/d`, `|bias_OLR| < 1.5 W/m²`, signed `bias_dP` & `bias_qv` non-drifting
> - `Ocean/Ice`: `T_vol` 3.4–3.8 °C, `S_vol` ~34.70 psu (`|dS/dt| < 1e-4`), `IceArea` NH 10–13 / SH 10–14 Mkm², `AMOC` 14–20 Sv, `ACC` +110–160 Sv, `h_bl` 40–70 m
> - `Eq. Pacific`: Warm Pool (5S–5N, 120E–160E) 28.5–30.0 °C vs Niño3 (5S–5N, 150W–90W) 24–26 °C (`WP - N3` = +3..+5 °C)
> - `Land/Veg`: `GPP` 105–130 / `NPP` 50–65 PgC/yr (`CUE` 0.45–0.52), `VegC` 450–650 / `SoilC` 1200–2200 PgC; Tropical forest `LAI` 4.5–6.5, `H` 22–35 m, `f_evg > 0.75`, `f_C4 < 0.15`; Boreal `f_evg` 0.50–0.85
> - `Ocean BGC`: `intpp` 40–55 / `epc100` 6–11 PgC/yr, `|fgCO2| < 0.5 PgC/yr`, `spCO2` 275–290 uatm, `DIC/ALK/NO3` consistent with `fgCO2`
> - `Chem/Aero & High-Top`: `O3` 285–310 DU, natural `AOD` 0.08–0.15, `Dust` 0.02–0.05 g/m²; `T(100 hPa)` ~195–205 K, `T(1 hPa)` ~260–275 K, `T(85 km)` ~175–195 K (polar summer ~135–155 K)
> - `Energy Closure`: `|NetTOA - (dOHC + dIce)| < 0.3–0.5 W/m²`

1. Run `PYTHONPATH=/S/data00/G5012/c0558/aoba/src /S/data00/G5012/c0558/miniforge3/envs/aoba_gpu/bin/python /S/data00/G5012/c0558/aoba/scripts/audit_spinup_year.py` on ES4 (or locally against a run directory) as soon as `year_NNNN/_COMPLETE` is present across active runs (`piControl`, `GreenSahara`, `Pangaea`).
2. Verify all 7 checklist sections without omitting any item:
   - **1. Atmosphere, Radiation & Water Cycle**: `Ts`, `P`, `E`, `P-E`, `PRW`, `clt`, `LWP`, `IWP`, `ASR`, `OLR`, `NetTOA`, plus **latitudinal-band & land/ocean distribution** (`90S-60S`, `60S-30S`, `30S-10S`, `10S-10N`, `10N-30N`, `30N-60N`, `60N-90N` and global `Land` vs `Ocean`) of **Precipitation**, **OLR**, and **Lightning** (`flash_tot_rate`).
   - **2. OSSP Continual-Learning Stability**: `dTh`, `dOLR`, `dP`, `unc`, `rad_bias` from `distill_shadow.csv`, plus CRM & Rad student weight norms `||W||_2` (no runaway growth).
   - **3. Ocean Physics, Dynamics & Sea Ice**: `SST`, `OGCM T_max` (verify no isolated shallow coastal/inland cell exceeds `40 °C`), `SSS`, `HBL`, `AMOC`, `ACC`, `T_vol` (`dT/yr`), `S_vol` (`dS/yr`), NH/SH sea-ice area & mass, and progress toward >= 20 years total integration for first-mode baroclinic Rossby-wave Pacific adjustment.
   - **4. Land, Carbon & Geographic Vegetation Distribution**:
     - Global `GPP`, `Ra`, `NPP`, `CUE`, `Rh`, `Fire`, `NBP`, `VegC`, `SoilC`.
     - Regional breakdown (`Amazon`, `Congo`, `SE_Asia/MC`, `Tropics_All`, `Sahara/Sahel`, `Savanna_Af`, `Temp_NH`, `Boreal_NH`): **`LAI`, `h_canopy`, `f_evg`, `f_c4`, `VegC`, `phi_N`, `GPP`, `NPP`, `CUE`, `P`**.
   - **5. Ocean Biogeochemistry (BGC)**: `intpp`, `epc100`, `ocn_fgco2` (sign & units check), `spCO2` (wet-ocean only), `pH`, `Chl`, `OMZ`, plus global volume-mean `DIC`, `ALK`, `NO3` (`dDIC/yr`, `dALK/yr`, `dNO3/yr`) from `restart.pt`.
   - **6. Atmospheric Chemistry & Aerosols**: `O3_TCO`, `AOD` (`bc/oc/so4/ss`), `Dust`, `flash_tot_rate`.
   - **7. Global Conservation Closures**: `NetTOA` vs `dOHC + dE_ice` (`year_{N-1}` -> `year_N` `restart.pt` diff), `dS_vol`, NaN/Inf check.
3. **Living Checklist Rule**: Whenever a new bug, bias, or drift mechanism is discovered during an audit, append the new diagnostic check to both this `SKILL.md` and `scripts/audit_spinup_year.py` before advancing to the next year.
4. **Resolution Transition Gate**: Once all issues are resolved at `AG4z64 + OG7z64`, upgrade the atmosphere to production resolution `AG6z64 + OG7z64` (without an offline ocean-only phase) and continue annual audits for several more years until >= 20 total years and clean equilibrium/adjustment are confirmed.

## Mandatory 5-Domain Audit Protocol (Zero-Omission Rule)

Every annual audit and tuning report MUST explicitly evaluate and report **all five domains** using global means, key regional means, spatial RMSE against observations (`/S/data00/G5012/c0558/aoba_data/`), seasonality (JJA/DJF or 12-month cycle), and visual map inspection (`scripts/eval_picontrol_obs.py` 12-panel figure). **Never omit a domain or dismiss an anomaly as "still spinning up" without diagnosing its physical driver.**

1. **SST & Ocean Dynamics (vs ERSSTv5 1854–1900)**:
   - Global mean, bias, spatial RMSE; Warm Pool (`5S–5N, 120–165E`), Niño3 (`210–270E`), SouthOcn (`50–70S`), AntShelf (`65–78S`), and North Pacific (`30–50N`).
   - Equatorial `0–300 m` thermocline `dT(1–200 m)`, meridional `2S–2N` jet (`u0`, `u_EUC`, `w_50m`), `WP |tau_x|`, and Walker `EP u250`.
   - **Ocean Wet-Mask Invariant**: Always mask ocean diagnostics strictly on active wet cells (`ocn_h_bl > 0.1` or `wet_c`); never use `T > -5 °C`, which includes dry-cell `t_abyss = +1.35 °C`.

2. **Sea Ice & Polar Stratification (vs HadISST1 ICE 1870–1900)**:
   - Monthly NH and SH sea-ice area seasonal cycle (max, min, phase), thickness, and spatial extent.
   - Southern Ocean (`50–78S`) DJF vs JAS `HBL`, `SST`, `SIC`, and `65–78S` halocline `S(1000 m) - S(1 m)` to guard against permanent Weddell polynya or summer `HBL < 15 m` collapse.

3. **Precipitation & Water Cycle (vs GPCP v2.3)**:
   - Global mean (`P`, `E`, `P-E`), Ann / JJA / DJF spatial RMSE, ITCZ/SPCZ structure, West Pacific Warm Pool, Amazon, Congo, Sahara arid-belt dryness (`< 300 mm/yr`), and monsoon seasonal shift.

4. **Radiation & Clouds (vs CERES-EBAF Ed4.2.1)**:
   - Global `ASR`, `OLR`, `NetTOA`, `CLT` (bias & spatial RMSE), `LWP`, `IWP`, `PRW`.
   - Explicit **Land vs Ocean** and **Equator-to-Pole** ASR/OLR balance (check for `+30 W/m²` land/SO overheating or `−40 W/m²` tropical dark-cloud dipoles).

5. **Terrestrial Vegetation & Carbon (Mandatory 5-Metric Gate — Zero Omission)**:
   - **LAI** (vs CMIP6 piControl Ann/JJA/DJF RMSE + regional `Amazon`, `Congo`, `SE_Asia/MC`, `Sahara`, `Sahel`, `Savanna_Af`, `Temp_NH`, `Boreal_NH`, including JJA/DJF seasonality).
   - **GPP & Carbon Use Efficiency** (vs FLUXCOM-X Ann/JJA/DJF RMSE + global `PgC/yr` + regional `CUE = NPP/GPP` and `Tcan` to catch tropical respiration blow-up).
   - **Canopy Height (`h_canopy`)**: Verify both absolute magnitude (`Amazon/Congo 25–35 m`, `Boreal 14–22 m`, `Sahara < 3 m`) and biome ordering (**never allow `Boreal > Tropical Forest` inversion to pass unflagged**).
   - **C3/C4 Balance (`f_c4`)**: Regional table + spatial map check (tropical rainforests `< 0.15`, savanna/Sahel `0.40–0.70`, temperate `< 0.15`, boreal `< 0.03`).
   - **Evergreen/Deciduous Distribution (`f_evg`)**: Regional table + spatial map check (tropical rainforests `0.80–0.95`, temperate deciduous/mixed `0.35–0.55`, boreal evergreen conifer `0.60–0.80`, arid/savanna low).
   - **Year-1 Spin-Up Non-Excuse Rule**: Even in Year 1, always diagnose `CUE`, `Tcan`, `w/S_root`, `phi_N`, direction of drift from initial state (`LAI=2.0, H=10 m`), and spatial pattern anomalies.

## Automated Red-Flag & Pre-Launch Guards
- **OSSP Shadow Gate**: Immediately halt and debug if `r < 0.80`, `dP > 10 mm/d`, `dU0 == 0.00 m/s`, or `dTh > 1.0 K` (e.g., high-top `theta_m` guard mis-rejecting teachers).
- **Chem / Aerosol / Lightning Gate**: Flag `Dust == 0.00 g/m²` (arid-zone over-greening), `Fire > 5 PgC/yr`, or order-of-magnitude `Flash` jumps across `glevel`.
- **TOML–Code Sync Guard**: Before launching any run after modifying physics defaults in `src/aoba/`, grep the active TOML for overridden keys (`t_ice_all`, `kappa_redi_horiz`, `shear_nu_0`, `cloud_sw_inhomog`, `enable_ogcm_scale_aware_redi`, etc.).
