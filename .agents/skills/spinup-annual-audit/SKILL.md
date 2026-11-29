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

> **Evaluation Baseline**: Always evaluate biases and equilibrium targets against **pre-industrial `piControl` (1850, $\mathrm{CO}_2 = 284.3\ \mathrm{ppmv}$, natural-only aerosols, zero ODS/CFC ozone depletion)** rather than present-day (2020s) observations (e.g., `Ts ~ 286.5–287.5 K`, natural `AOD ~ 0.03–0.06`, `spCO2 ~ 284 uatm`, `O3_TCO ~ 295–315 DU`).

1. Run `PYTHONPATH=/S/data00/G5012/c0558/aoba/src /S/data00/G5012/c0558/miniforge3/envs/aoba_gpu/bin/python /S/data00/G5012/c0558/aoba/scripts/audit_spinup_year.py` on ES4 (or locally against a run directory) as soon as `year_NNNN/_COMPLETE` is present across active runs (`piControl`, `GreenSahara`, `Pangaea`).
2. Verify all 7 checklist sections without omitting any item:
   - **1. Atmosphere, Radiation & Water Cycle**: `Ts`, `P`, `E`, `P-E`, `PRW`, `clt`, `LWP`, `IWP`, `ASR`, `OLR`, `NetTOA`, plus **latitudinal-band & land/ocean distribution** (`90S-60S`, `60S-30S`, `30S-10S`, `10S-10N`, `10N-30N`, `30N-60N`, `60N-90N` and global `Land` vs `Ocean`) of **Precipitation**, **OLR**, and **Lightning** (`flash_tot_rate`).
   - **2. OSSP Continual-Learning Stability**: `dTh`, `dOLR`, `dP`, `unc`, `rad_bias` from `distill_shadow.csv`, plus CRM & Rad student weight norms `||W||_2` (no runaway growth).
   - **3. Ocean Physics, Dynamics & Sea Ice**: `SST`, `SSS`, `HBL`, `AMOC`, `ACC`, `T_vol` (`dT/yr`), `S_vol` (`dS/yr`), NH/SH sea-ice area & mass, and progress toward >= 20 years total integration for first-mode baroclinic Rossby-wave Pacific adjustment.
   - **4. Land, Carbon & Geographic Vegetation Distribution**:
     - Global `GPP`, `Ra`, `NPP`, `CUE`, `Rh`, `Fire`, `NBP`, `VegC`, `SoilC`.
     - Regional breakdown (`Amazon`, `Congo`, `SE_Asia/MC`, `Tropics_All`, `Sahara/Sahel`, `Savanna_Af`, `Temp_NH`, `Boreal_NH`): **`LAI`, `h_canopy`, `f_evg`, `f_c4`, `VegC`, `phi_N`, `GPP`, `NPP`, `CUE`, `P`**.
   - **5. Ocean Biogeochemistry (BGC)**: `intpp`, `epc100`, `ocn_fgco2` (sign & units check), `spCO2` (wet-ocean only), `pH`, `Chl`, `OMZ`, plus global volume-mean `DIC`, `ALK`, `NO3` (`dDIC/yr`, `dALK/yr`, `dNO3/yr`) from `restart.pt`.
   - **6. Atmospheric Chemistry & Aerosols**: `O3_TCO`, `AOD` (`bc/oc/so4/ss`), `Dust`, `flash_tot_rate`.
   - **7. Global Conservation Closures**: `NetTOA` vs `dOHC + dE_ice` (`year_{N-1}` -> `year_N` `restart.pt` diff), `dS_vol`, NaN/Inf check.
3. **Living Checklist Rule**: Whenever a new bug, bias, or drift mechanism is discovered during an audit, append the new diagnostic check to both this `SKILL.md` and `scripts/audit_spinup_year.py` before advancing to the next year.
4. **Resolution Transition Gate**: Once all issues are resolved at `AG4z64 + OG7z64`, upgrade the atmosphere to production resolution `AG6z64 + OG7z64` (without an offline ocean-only phase) and continue annual audits for several more years until >= 20 total years and clean equilibrium/adjustment are confirmed.
