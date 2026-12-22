# AOBA 3D CRM RCE Regime Behavior, Pre-Industrial Coupled Climate Evaluation, and Throughput Performance

This document summarizes the standalone three-dimensional (3D) cloud-resolving model (CRM) radiative–convective equilibrium (RCE) self-aggregation regimes across horizontal resolution $H$ and domain width $L$, global coupled pre-industrial (`piControl`, 1850) climate, ocean, cryosphere, and PFT-free biosphere evaluation (`AG6z64 + OG7z64`, $24 \times 24$ 3D CRM at $\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$), and end-to-end GPU throughput measurements.

---

## 1. 3D CRM Radiative–Convective Equilibrium Self-Aggregation Regimes

### 1.1 Experimental Protocol and Classification Criteria

Convective self-aggregation (CSA) sensitivity in AOBA's standalone 3D CRM solver follows the protocol of Yanase et al. (2020) across $37$ doubly periodic experiments spanning horizontal grid spacings $H \in \{500, 1{,}000, 1{,}500, 1{,}750, 1{,}875, 2{,}000, 3{,}000, 4{,}000\}\ \mathrm{m}$ and square domain widths $L \in [32, 960]\ \mathrm{km}$. Each integration runs for $50\ \mathrm{days}$ over a uniform sea surface temperature $\mathrm{SST} = 300\ \mathrm{K}$ with $\mathrm{CO}_2 = 348\ \mathrm{ppmv}$, $44$ vertical layers up to $z_{\mathrm{top}} = 36\ \mathrm{km}$, $\Delta t = 120\ \mathrm{s}$, interactive radiation every $5$ steps (`rad_stride = 5`), six-class two-moment microphysics, MYNN Level 2.5 planetary boundary layer turbulence, and isotropic 3D Smagorinsky–Lilly subgrid mixing on a staggered Arakawa C-grid.

Column precipitable water $\mathrm{PW}(x, y)$ is sampled at 3-hourly intervals. For each 2D snapshot, the dry-patch area fraction $f_{<30}$ (fraction of columns with $\mathrm{PW} < 30\ \mathrm{kg\ m^{-2}}$) and spatial standard deviation $\sigma_{\mathrm{PW}}$ are averaged over Days $45\text{--}50$. A run is classified as aggregated (`AGG`) when both the persistent dry-patch fraction and spatial moisture variance exceed threshold values separating organized dry patches from random convective noise:

$$
\begin{aligned}
\overline{f}_{<30} &\ge 0.04, \\
\overline{\sigma}_{\mathrm{PW}} &\ge 4.0\ \mathrm{kg\ m^{-2}}.
\end{aligned}
$$

To verify isotropic horizontal diffusion on the Arakawa C-grid and exclude $45^\circ$ diagonal banding artifacts, the lag-3 diagonal spatial autocorrelation asymmetry $\Delta r_{\mathrm{diag}}$ is evaluated from Day-50 moisture anomalies $\mathrm{PW}' = \mathrm{PW} - \langle \mathrm{PW} \rangle$:

$$
r(\Delta i, \Delta j) = \frac{\sum_{i,j} \mathrm{PW}'_{i,j}\,\mathrm{PW}'_{i+\Delta i,\,j+\Delta j}}{\sum_{i,j} \left(\mathrm{PW}'_{i,j}\right)^2},
$$

$$
\Delta r_{\mathrm{diag}} = r(+3, +3) - r(+3, -3).
$$

### 1.2 Regime Transitions and Embedded 3D CRM Configuration Selection

![AOBA 3D CRM time evolution of dry-patch fraction and RCE regime diagram compared with Yanase et al. (2020)](assets/yanase2020_fig2_aoba.png)

![Day-50 spatial precipitable water standard deviation map and six representative 2D morphology snapshots](assets/yanase2020_rce_diagnostics.png)

Three physical regimes emerge across the $37$ completed 50-day integrations:

1. **Fine-grid non-aggregating regime ($H \le 1{,}500\ \mathrm{m}$)**: Across all $11$ experiments spanning $H \in \{500, 1{,}000, 1{,}500\}\ \mathrm{m}$ up to $L = 576\ \mathrm{km}$, dry pockets remain absent ($\overline{f}_{<30} \le 0.0035$, $\overline{\sigma}_{\mathrm{PW}} \le 2.92\ \mathrm{kg\ m^{-2}}$, Day-50 minimum $\mathrm{PW} \ge 25.2\ \mathrm{kg\ m^{-2}}$).
2. **Sharp Line II resolution boundary ($H = 1{,}500\text{–}1{,}750\ \mathrm{m}$) and Line III domain boundary ($H = 2{,}000\ \mathrm{m}$)**: At $H = 1{,}750\text{–}1{,}875\ \mathrm{m}$, circular dry patches emerge cleanly for $L \ge 252\ \mathrm{km}$ ($\mathrm{PW}_{\min} = 8.5\text{–}12.4\ \mathrm{kg\ m^{-2}}$, $\overline{\sigma}_{\mathrm{PW}} = 4.34\text{–}5.25\ \mathrm{kg\ m^{-2}}$), with `H1875L270` sitting on the onset boundary ($\overline{\sigma}_{\mathrm{PW}} = 3.90\ \mathrm{kg\ m^{-2}}$, $\mathrm{PW}_{\min} = 17.8\ \mathrm{kg\ m^{-2}}$). At $H = 2{,}000\ \mathrm{m}$, a Line III transition separates scattered small domains ($L \in \{32, 64, 96\}\ \mathrm{km}$, $\overline{\sigma}_{\mathrm{PW}} = 3.70\text{–}3.84\ \mathrm{kg\ m^{-2}}$, $\mathrm{PW}_{\min} \ge 21.3\ \mathrm{kg\ m^{-2}}$) from large-domain self-aggregation ($L \ge 192\ \mathrm{km}$, $\overline{f}_{<30} = 0.1414\text{–}0.1790$, $\overline{\sigma}_{\mathrm{PW}} = 6.85\text{–}7.51\ \mathrm{kg\ m^{-2}}$, $\mathrm{PW}_{\min} = 8.2\text{–}10.5\ \mathrm{kg\ m^{-2}}$).
3. **Coarse-grid drying regime ($H = 3{,}000\text{–}4{,}000\ \mathrm{m}$)**: All $10$ coarse-resolution experiments aggregate rapidly across every tested domain size down to $L = 96\ \mathrm{km}$ at $H = 3{,}000\ \mathrm{m}$ and $L = 32\ \mathrm{km}$ at $H = 4{,}000\ \mathrm{m}$ ($\overline{f}_{<30} = 0.2947\text{–}0.5537$).
4. **Isotropic circular patch morphology**: For all aggregated grids with at least $16 \times 16$ columns ($H \le 4{,}000\ \mathrm{m}$, $L \ge 64\ \mathrm{km}$), diagonal autocorrelation asymmetry satisfies $|\Delta r_{\mathrm{diag}}| \le 0.0302$ ($|\Delta r_{\mathrm{diag}}| \le 0.0285$ for $H \le 3{,}000\ \mathrm{m}$).

These regime bounds confirm that fine-resolution grids with $H \le 1{,}500\ \mathrm{m}$ avoid premature self-aggregation: AOBA v3 adopts a compact $24 \times 24$ 3D CRM at $\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$ ($L = 30\ \mathrm{km}$) as its production default (inside the $H = 1{,}250\ \mathrm{m}$ dispersed regime well away from the Line II boundary at $H = 1{,}500\text{–}1{,}750\ \mathrm{m}$), alongside the $40 \times 40$ ($L = 50\ \mathrm{km}$) reference configuration marked by the green star in both regime maps.

### 1.3 Complete 37-Case Day-50 Dataset

All $37$ JSON time-series summaries and $6$ representative Day-50 2D snapshots reside under `benchmarks/yanase2020_rce/`.

| Case | $H$ ($\mathrm{m}$) | $L$ ($\mathrm{km}$) | $\overline{f}_{<30}$ (Day 45–50) | $\overline{\sigma}_{\mathrm{PW}}$ ($\mathrm{kg\ m^{-2}}$) | Day-50 $\mathrm{PW}_{\min}$ ($\mathrm{kg\ m^{-2}}$) | Regime |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `H500L192` | 500 | 192 | 0.0000 | 1.74 | 36.1 | `SCA` |
| `H500L96` | 500 | 96 | 0.0000 | 1.77 | 37.3 | `SCA` |
| `H1000L560` | 1000 | 560 | 0.0000 | 2.39 | 29.1 | `SCA` |
| `H1000L384` | 1000 | 384 | 0.0000 | 2.40 | 29.9 | `SCA` |
| `H1000L192` | 1000 | 192 | 0.0000 | 2.38 | 31.2 | `SCA` |
| `H1000L96` | 1000 | 96 | 0.0000 | 2.41 | 31.8 | `SCA` |
| `H1500L576` | 1500 | 576 | 0.0034 | 2.89 | 25.2 | `SCA` |
| `H1500L480` | 1500 | 480 | 0.0034 | 2.88 | 25.2 | `SCA` |
| `H1500L384` | 1500 | 384 | 0.0026 | 2.83 | 26.2 | `SCA` |
| `H1500L288` | 1500 | 288 | 0.0035 | 2.91 | 25.7 | `SCA` |
| `H1500L216` | 1500 | 216 | 0.0029 | 2.92 | 28.3 | `SCA` |
| `H1750L672` | 1750 | 672 | 0.0493 | 4.40 | 10.9 | `AGG` |
| `H1750L504` | 1750 | 504 | 0.0501 | 4.42 | 11.9 | `AGG` |
| `H1750L378` | 1750 | 378 | 0.0604 | 4.74 | 10.1 | `AGG` |
| `H1750L336` | 1750 | 336 | 0.0423 | 4.34 | 11.0 | `AGG` |
| `H1750L252` | 1750 | 252 | 0.0834 | 5.25 | 12.4 | `AGG` |
| `H1875L540` | 1875 | 540 | 0.0666 | 4.91 | 8.5 | `AGG` |
| `H1875L360` | 1875 | 360 | 0.0856 | 5.21 | 12.0 | `AGG` |
| `H1875L270` | 1875 | 270 | 0.0466 | 3.90 | 17.8 | `SCA` |
| `H2000L960` | 2000 | 960 | 0.1436 | 6.85 | 8.5 | `AGG` |
| `H2000L384` | 2000 | 384 | 0.1697 | 7.51 | 9.3 | `AGG` |
| `H2000L288` | 2000 | 288 | 0.1414 | 6.92 | 8.2 | `AGG` |
| `H2000L240` | 2000 | 240 | 0.1610 | 7.28 | 10.2 | `AGG` |
| `H2000L192` | 2000 | 192 | 0.1790 | 7.22 | 10.5 | `AGG` |
| `H2000L96` | 2000 | 96 | 0.0560 | 3.70 | 25.3 | `SCA` |
| `H2000L64` | 2000 | 64 | 0.0559 | 3.83 | 21.3 | `SCA` |
| `H2000L32` | 2000 | 32 | 0.0554 | 3.84 | 26.8 | `SCA` |
| `H3000L288` | 3000 | 288 | 0.3544 | 9.83 | 11.6 | `AGG` |
| `H3000L192` | 3000 | 192 | 0.2947 | 8.57 | 11.2 | `AGG` |
| `H3000L144` | 3000 | 144 | 0.4345 | 9.65 | 11.4 | `AGG` |
| `H3000L96` | 3000 | 96 | 0.5081 | 10.13 | 12.5 | `AGG` |
| `H4000L384` | 4000 | 384 | 0.4243 | 9.83 | 9.3 | `AGG` |
| `H4000L192` | 4000 | 192 | 0.4418 | 9.58 | 9.2 | `AGG` |
| `H4000L144` | 4000 | 144 | 0.5065 | 9.76 | 12.8 | `AGG` |
| `H4000L96` | 4000 | 96 | 0.5537 | 9.00 | 15.2 | `AGG` |
| `H4000L64` | 4000 | 64 | 0.4867 | 7.00 | 17.9 | `AGG` |
| `H4000L32` | 4000 | 32 | 0.4238 | 4.25 | 24.3 | `AGG` |

To regenerate both figures from stored summaries:

```bash
python scripts/plot_yanase2020_regime.py \
  --work-dir benchmarks/yanase2020_rce \
  --out-dir docs/assets \
  --dpi 200 \
  --proposal-point "1250,50,Selected SP 3D CRM (1.25 km, 50 km)"
```

---

## 2. Global Coupled Pre-Industrial Climate, Ocean, Cryosphere, and PFT-Free Biosphere Evaluation

This section presents annual-mean diagnostics from Year 2 of the AOBA `v3.2.3` pre-industrial (`piControl`, 1850, $\mathrm{CO}_2 = 284.3\ \mathrm{ppmv}$, natural-only aerosols) coupled integration (`AG6z64 + OG7z64`, $24 \times 24$ 3D CRM, `six_class_2m` microphysics, RRTMGP radiation, conservative water isotopes, PFT-free eco-evolutionary optimality (EEO) biosphere, and 3D marine biogeochemistry).

### 2.1 Atmospheric Radiation, Circulation, Cloud Vertical Structure, and Explicit 3D CRM Lightning

![AOBA piControl atmospheric radiation, precipitation, surface air temperature, cloud cover, and explicit lightning compared with observations](assets/picontrol_fig2_atmosphere_climate.png)

Top-of-atmosphere radiative fluxes (`ASR`, `OLR`, `NetTOA`), 2 m air temperature (`tas`), precipitation (`pr`), vertical cloud fractions (`cll`, `clh`, `clt`), sea-level pressure (`psl`), and explicit 3D CRM non-inductive charging lightning density (`flash`) reproduce the large-scale atmospheric circulation and radiative structure. Excess warm-cloud liquid water path (`LWP = 110.5 g m⁻²`, `CWP` bias `+45.8 g m⁻²`) in the tropical and subtropical belt suppresses low-latitude `ASR`, which together with excessive ocean evaporation contributes to the global precipitation (`+0.54 mm d⁻¹`) and near-surface cold (`tas`: `-0.95 K`) biases.

| Variable | Units | Model Mean | Obs Mean | Bias | RMSE | Spatial $r$ | Reference Dataset |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Absorbed SW `ASR` | $\mathrm{W\ m^{-2}}$ | 237.25 | 241.69 | −4.43 | 13.39 | 0.988 | CERES-EBAF Ed4.2.1 |
| Outgoing LW `OLR` | $\mathrm{W\ m^{-2}}$ | 238.88 | 240.58 | −1.70 | 9.99 | 0.945 | CERES-EBAF Ed4.2.1 |
| Net TOA Flux `NetTOA` | $\mathrm{W\ m^{-2}}$ | −1.24 | — | — | — | — | Annual mean (`y0002`) |
| 2 m Air Temperature `tas` | ${}^\circ\mathrm{C}$ | 13.12 | 14.07 | −0.95 | 2.66 | 0.985 | ERA5 / HadCRUT |
| Precipitation `pr` | $\mathrm{mm\ d^{-1}}$ | 3.23 | 2.69 | +0.54 | 1.51 | 0.792 | GPCP v2.3 |
| Precipitable Water `prw` | $\mathrm{kg\ m^{-2}}$ | 18.64 | 25.16 | −6.52 | 8.26 | 0.986 | ERA5 / RSS |
| Low Cloud Cover `cll` | $\%$ | 34.71 | 37.45 | −2.73 | 8.13 | 0.904 | CALIPSO-GOCCP |
| High Cloud Cover `clh` | $\%$ | 27.55 | 32.88 | −5.33 | 10.15 | 0.742 | CALIPSO-GOCCP |
| Total Cloud Cover `clt` | $\%$ | 63.45 | 67.18 | −3.73 | 8.90 | 0.844 | CALIPSO-GOCCP |
| Cloud Water Path `CWP` | $\mathrm{g\ m^{-2}}$ | 133.22 | 87.45 | +45.76 | 74.41 | 0.410 | MODIS |
| Sea-Level Pressure `psl` | $\mathrm{hPa}$ | 1012.59 | 1011.32 | +1.28 | 2.69 | 0.939 | ERA5 |
| Lightning Flash Rate `flash` | $\mathrm{km^{-2}\ yr^{-1}}$ | 3.65 | 3.36 | +0.29 | 6.90 | 0.478 | LIS/OTD |
| Total Column Ozone `TCO` | $\mathrm{DU}$ | 294.43 | 295.26 | −0.83 | 9.37 | 0.971 | Bodeker / OMI |

### 2.2 3D Boussinesq Ocean Circulation, Poleward Heat Transport, Sea Ice, and Marine Biogeochemistry

![AOBA piControl sea surface temperature, salinity, AMOC, poleward ocean heat transport, sea-ice seasonal cycle, and marine biogeochemistry](assets/picontrol_fig3_ocean_cryosphere_bgc.png)

Sea surface temperature (`tos`, $r = 0.990$, RMSE $1.93\ ^\circ\mathrm{C}$), surface nitrate (`no3`, $r = 0.869$), and the $26.5^\circ\mathrm{N}$ Atlantic meridional overturning circulation (`AMOC = 13.12 Sv`, maximum `15.34 Sv`) are realistically maintained. Two primary biases remain:

1. **Poleward Ocean Heat Transport (`OHT`)**: Global `OHT` peaks at $+1.03\ \mathrm{PW}$ ($+16^\circ\mathrm{N}$) and $-0.52\ \mathrm{PW}$ ($-20^\circ\mathrm{S}$), with Atlantic `OHT` of $+0.62\ \mathrm{PW}$ ($+24^\circ\mathrm{N}$) and $+0.09\ \mathrm{PW}$ ($-36^\circ\mathrm{S}$). Although trade-wind Ekman transport is robust, excessive low-latitude warm-cloud `CWP` and convective-gustiness latent cooling starve tropical ocean net heat uptake, while strong GM bolus cancellation across Southern Ocean fronts damps cross-equatorial South Atlantic NADW import.
2. **Sea-Ice Area Seasonal Cycle**: Northern Hemisphere winter maximum sea-ice area overshoots to `17.29 Mkm²` (HadISST1: `14.48 Mkm²`) across subpolar marginal seas, with a summer minimum of `5.82 Mkm²` (observed `6.99 Mkm²`). In the Southern Hemisphere, September $>15\%$ ice extent reaches `17.92 Mkm²`, yet mean pack concentration remains near $60\%$, restricting sea-ice area to `0.73–10.52 Mkm²` (observed `2.67–19.73 Mkm²`).

| Variable | Units | Model Value | Obs Value | Bias | RMSE | Spatial $r$ | Reference Dataset |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Sea Surface Temperature `tos` | ${}^\circ\mathrm{C}$ | 16.60 | 17.73 | −1.13 | 1.93 | 0.990 | HadISST1 |
| Sea Surface Salinity `sos` | $\mathrm{psu}$ | 34.44 | 34.55 | −0.11 | 1.72 | 0.656 | WOA23 |
| Mixed-Layer Depth `mlotst` | $\mathrm{m}$ | 72.87 | 58.87 | +14.00 | 64.33 | 0.476 | de Boyer Montégut |
| Sea-Ice Concentration `siconc` | $\%$ | 5.62 | 6.53 | −0.90 | 8.06 | 0.923 | HadISST1 |
| Surface Nitrate `no3` | $\mathrm{mmol\ m^{-3}}$ | 5.15 | 5.11 | +0.05 | 4.23 | 0.869 | WOA23 |
| Air–Sea $\Delta p\mathrm{CO}_2$ | $\mu\mathrm{atm}$ | −13.50 | — | — | 30.01 | 0.573 | Landschützer |
| Marine Primary Prod. `intpp` | $\mathrm{gC\ m^{-2}\ yr^{-1}}$ | 142.50 | 185.49 | −43.00 | 152.34 | 0.453 | VGPM / SeaWiFS |
| `AMOC` ($26.5^\circ\mathrm{N}$ / max) | $\mathrm{Sv}$ | 13.12 / 15.34 | — | — | — | — | RAPID |
| Global `OHT` ($16^\circ\mathrm{N}$ / $-20^\circ\mathrm{S}$) | $\mathrm{PW}$ | +1.03 / −0.52 | — | — | — | — | Ganachaud & Wunsch |
| Atlantic `OHT` ($24^\circ\mathrm{N}$ / $-36^\circ\mathrm{S}$) | $\mathrm{PW}$ | +0.62 / +0.09 | — | — | — | — | RAPID / WOCE |
| NH Sea-Ice Area (min / max) | $\mathrm{Mkm^2}$ | 5.82 / 17.29 | 6.99 / 14.48 | — | — | — | HadISST1 |
| SH Sea-Ice Area (min / max) | $\mathrm{Mkm^2}$ | 0.73 / 10.52 | 2.67 / 19.73 | — | — | — | HadISST1 |

### 2.3 Map-Free Eco-Evolutionary Optimality (EEO) Terrestrial Biosphere

![AOBA piControl map-free EEO biosphere (LAI, GPP, canopy height, evergreen fraction, C4 fraction, and vegetation carbon) compared with observations](assets/picontrol_fig4_eeo_biosphere.png)

Without prescribed plant functional type (PFT) maps, coupled optimality equations for stomatal regulation, photosynthesis, leaf longevity, and Darcy-pipe canopy hydraulics reproduce realistic zonal patterns of leaf area index (`LAI`, $r = 0.752$), gross primary production (`GPP`, $r = 0.762$, global `143.7 PgC yr⁻¹`), canopy height (`h_canopy`, $r = 0.584$), and evapotranspiration (`ET`, $r = 0.876$). Regional compensating errors remain visible on spatial maps: (i) west-to-east Amazon continuity and semi-arid northeastern Brazil overgrowth, (ii) tall/evergreen bias across strongly seasonal tropical savannas (Miombo, northern Australia, Cerrado), (iii) inverted leaf-habit contrast between winter-deciduous eastern North America and evergreen boreal Canada, and (iv) suppressed boreal taiga `GPP`, `LAI`, and summer seasonal amplitude across Siberia and Canada.

| Variable | Units | Model Value | Obs Value | Bias | RMSE | Spatial $r$ | Reference Dataset |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Leaf Area Index `LAI` | $\mathrm{m^2\ m^{-2}}$ | 1.86 | 1.41 | +0.45 | 1.34 | 0.752 | MODIS |
| Gross Primary Prod. `GPP` | $\mathrm{gC\ m^{-2}\ d^{-1}}$ | 2.82 | 2.64 | +0.18 | 1.64 | 0.762 | FLUXCOM-X |
| Canopy Height `h_canopy` | $\mathrm{m}$ | 11.74 | 7.83 | +3.91 | 10.12 | 0.584 | Simard ICESat-GLAS |
| Evergreen Fraction `f_evg` | — | 0.44 | 0.38 | +0.05 | 0.44 | 0.434 | MODIS Land Cover |
| C<sub>4</sub> Fraction `f_c4` | — | 0.08 | 0.12 | −0.05 | 0.17 | 0.478 | Luo et al. C<sub>4</sub> Map |
| Vegetation Carbon `cVeg` | $\mathrm{kgC\ m^{-2}}$ | 3.84 | 2.82 | +1.02 | 4.09 | 0.541 | Spawn Biomass |
| Evapotranspiration `ET` | $\mathrm{mm\ d^{-1}}$ | 1.52 | 1.52 | +0.004 | 0.59 | 0.876 | GLEAM |
| Precip. $\delta^{18}\mathrm{O}$ | ‰ | −11.98 | −8.34 | −3.64 | 5.04 | 0.861 | GNIP |
| Global Carbon (`GPP` / `NPP` / `VegC`) | $\mathrm{PgC\ (yr^{-1})}$ | 143.7 / 77.3 / 345.2 | — | — | — | — | Annual total (`y0002`) |

### 2.4 Online Self-Distilled Superparameterization (OSSP) Prequential Fidelity and Conservation Scorecard

![AOBA piControl OSSP prequential teacher-student errors, energy and water conservation closures, and multivariate normalized RMSE scorecard](assets/picontrol_ed_fig8_ossp_scorecard.png)

Prequential shadow diagnostics for online self-distilled superparameterization (OSSP) confirm bounded student-to-teacher divergence across atmosphere, radiation, and land operators alongside global conservation closures and normalized multivariate RMSE scores benchmarked against the CMIP6 ensemble.

---

## 3. V3 Production Throughput (`AG6z64 + OG7z64`, `24×24` 3D CRM, Conservative Isotopes)

### 3.1 V3 Acceleration Architecture & Verified Hardware Throughput

AOBA `v3.0.0` sets the compact $24 \times 24$ ($\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$) 3D CRM as its production default alongside `ocean_stride = 6`, `enable_fp16_fast_dynamics = true` (FP16 CRM acoustic substeps), `chem_fct_stride = 2`, asynchronous OSSP teacher execution (`enable_async_teacher_crm = true`, `async_teacher_stride = 2`), and conservative host-water-cycle-coupled `H2^18O`/`HDO` isotopes (`enable_water_isotopes = true`).

Subprocess-isolated throughput benchmarks (`54` warmup steps, `60` measured steps; all configurations finite with `AOBA_CUDA_FAST_MATH=1` on A100 and `mps` on Apple M4 Pro, `enable_water_isotopes = true`):

| Label | 3D CRM Grid | `crm_distill_stride` | NVIDIA A100-40GB (`ms/step`) | NVIDIA A100-40GB (`SYPD`) | A100 Peak Alloc / HW VRAM ($\mathrm{GB}$) | Apple M4 Pro (`ms/step`) | Apple M4 Pro (`SYPD`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `opt_24x24_p8_s2_o6` (**V3 Default**) | `24×24` | 5121 | **122.43** | **16.112** | 17.71 / 25.41 | **718.69** | **2.745** |
| `opt_24x24_p4_s2_o6` (Fast Stride) | `24×24` | 10241 | **93.98** | **20.990** | 17.90 / 25.54 | **459.03** | **4.297** |
| `opt_32x32_p8_s2_o6` | `32×32` | 5121 | 136.11 | 14.493 | 17.92 / 25.80 | — | — |
| `opt_40x40_p8_s2_o6` | `40×40` | 5121 | 154.19 | 12.794 | 18.18 / 26.10 | — | — |

### 3.2 Multi-Day CUDA Graph Stability & HESM Verification (A100-40GB)

Six-hundred-step (5 simulated days at $\Delta t = 720\ \mathrm{s}$) continuous runs on NVIDIA A100-40GB (`enable_water_isotopes = true`, zero CUDA Graph capture fallbacks, zero OOMs, and zero illegal-memory-access errors):

- `opt_24x24_p8_s2_o6` (`stride = 5121`): `finite = true`, steady throughput `142.51 ms/step` (**`13.842 SYPD`**), allocated VRAM `15.75 GB` (step 120) to `16.09 GB` (step 600), hardware VRAM `24.99 GB`.
- `opt_24x24_p4_s2_o6` (`stride = 10241`): `finite = true`, steady throughput `129.91 ms/step` (**`15.184 SYPD`**), allocated VRAM `15.95 GB` (step 120) to `16.26 GB` (step 600), hardware VRAM `26.58 GB`.
- HESM coupled smoke (`enable_socioecon = true`, `socioecon_n_nations = 12`, 36 steps, `enable_water_isotopes = true`): `finite = true`, hardware VRAM `24.78 GB`.

---

## 4. Historical Reference: `AG6z64 + OG7z64` with $40 \times 40$ 3D CRM (`v2` Profiler Suite)

### 4.1 Benchmark Configuration

End-to-end coupled throughput is benchmarked with `scripts/profile_g6_3dcrm.py` using the full global model (`glevel = 6`, $40{,}962$ atmospheric columns, `ocean_glevel = 7`, `nz = 64`, `dt_host = 720 s`) coupled via Online Self-Distilled Superparameterization (OSSP) and 3D TICA radiation (`rad_stride = 5`) to an embedded $40 \times 40$ 3D CRM ($\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$, `k_top_crm_sp = 44`, `crm_sfc_tiles = 4`). Simulated years per day ($\mathrm{SYPD}$) measures $365$-day throughput ($43{,}800$ host steps per simulated year).

### 4.2 Hardware Throughput Summary (Suite 1)

#### NVIDIA A100-SXM4-40GB (`cuda:0`, 108 SMs, 39.5 GB)

Recorded in `benchmarks/g6_3dcrm_40x40/cuda_a100.json` ($6$ warmup steps, $16$ timed steps per case; all $9$ cases finite):

| Case Label | Teacher Pool $N_{\mathrm{pool}}$ | `crm_distill_stride` | Microphysics | Wall Time ($\mathrm{ms/step}$) | Throughput ($\mathrm{SYPD}$) | Peak VRAM ($\mathrm{GB}$) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| `N08_6c2m` | 8 | 5121 | `six_class_2m` | **126.17** | **15.635** | 21.02 |
| `N12_6c2m` | 12 | 3414 | `six_class_2m` | 158.98 | 12.408 | 21.68 |
| `N16_6c2m` | 16 | 2561 | `six_class_2m` | 188.44 | 10.468 | 22.43 |
| `N24_6c2m` | 24 | 1707 | `six_class_2m` | 249.47 | 7.907 | 23.63 |
| `N32_6c2m` | 32 | 1281 | `six_class_2m` | 310.75 | 6.348 | 25.12 |
| `N12_2m` | 12 | 3414 | `two_moment` | 153.11 | 12.884 | 23.95 |
| `N16_2m` | 16 | 2561 | `two_moment` | 180.84 | 10.908 | 24.13 |
| `N24_2m` | 24 | 1707 | `two_moment` | 238.12 | 8.284 | 24.56 |
| `N16_2m_moist2` | 16 | 2561 | `two_moment` (`moist_subcycles=2`) | 180.90 | 10.904 | 24.27 |

In steady-state full-step CUDA Graph execution after capturing all $21$ graph sections (zero graph capture fallbacks and zero allocator OOM warnings), `N08_6c2m` sustains **126.43 ms/step (15.603 SYPD)**.

#### Apple M4 Pro (`mps`, 16 GPU cores, 37.4 GB Unified Memory)

Recorded in `benchmarks/g6_3dcrm_40x40/mps_m4pro.json` (`--quick-mps`: $6$ warmup steps, $8$ timed steps per case; all $4$ cases finite):

| Case Label | Teacher Pool $N_{\mathrm{pool}}$ | `crm_distill_stride` | Microphysics | Wall Time ($\mathrm{ms/step}$) | Throughput ($\mathrm{SYPD}$) |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `N08_6c2m` | 8 | 5121 | `six_class_2m` | **630.53** | **3.129** |
| `N12_6c2m` | 12 | 3414 | `six_class_2m` | 826.57 | 2.386 |
| `N16_6c2m` | 16 | 2561 | `six_class_2m` | 971.75 | 2.030 |
| `N16_2m` | 16 | 2561 | `two_moment` | 958.57 | 2.058 |

### 4.3 Synchronized Component Breakdown (Suite 2, $N_{\mathrm{pool}} = 16$, `six_class_2m`, CUDA Graph OFF)

| Component | NVIDIA A100 ($\mathrm{ms/step}$) | A100 Share | Apple M4 Pro ($\mathrm{ms/step}$) | M4 Pro Share | Calls/step |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Teacher_3D_CRM` (inclusive) | 131.62 | 52.2% | 603.03 | 59.0% | 1.0 |
| `CRM_RK3_HEVI_Dyn` | 105.77 | 41.9% | 536.96 | 52.6% | 16.0 |
| `CRM_3D_FCT_Metal` | 13.63 | 5.4% | 33.97 | 3.3% | 16.0 |
| `Host_SCVT_Dycore` | 15.74 | 6.2% | 90.01 | 8.8% | 1.0 |
| `Ocean_3D_OGCM_SeaIce_BGC` | 12.53 | 5.0% | 67.26 | 6.6% | 0.25 |
| `Surface_EEO` | 9.73 | 3.9% | 6.82 | 0.7% | 1.0 |
| `Rad_Full_RRTMGP` | 7.71 | 3.1% | 37.13 | 3.6% | 0.5 |
| `CRM_Student_Predict` | 5.13 | 2.0% | 31.33 | 3.1% | 1.25 |
| `Lightning_OSSP` | 4.64 | 1.8% | 16.60 | 1.6% | 1.0 |
| `Host_SCVT_FCT` | 4.28 | 1.7% | 20.30 | 2.0% | 2.0 |
| `Host_NonOro_GWD` | 1.73 | 0.7% | 4.98 | 0.5% | 1.0 |
| Other Physics, ML Train & Dispatch | 59.15 | 23.4% | 143.96 | 14.1% | — |
| **Synchronized Step Wall Total** | **252.24** | **100.0%** | **1,021.43** | **100.0%** | **1.0** |

To reproduce the benchmark suite locally:

```bash
# NVIDIA CUDA GPU
python scripts/profile_g6_3dcrm.py --device cuda --out-json cuda_bench.json

# Apple Silicon MPS
python scripts/profile_g6_3dcrm.py --device mps --quick-mps --out-json mps_bench.json
```
