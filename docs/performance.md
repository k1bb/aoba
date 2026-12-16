# AOBA 3D CRM RCE Regime Behavior and Coupled Throughput Performance

This document summarizes the standalone three-dimensional (3D) cloud-resolving model (CRM) radiative–convective equilibrium (RCE) self-aggregation regimes across horizontal resolution $H$ and domain width $L$, together with end-to-end throughput measurements for the coupled global Earth system model (`glevel = 6`, $40{,}962$ cells) coupled to an embedded $40 \times 40$ 3D CRM ($\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$).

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

These regime bounds motivate the coupled superparameterized 3D CRM geometry of $40 \times 40$ columns at $\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$ ($L = 50\ \mathrm{km}$), highlighted by the green star in both regime maps. This operating point lies inside the fine-resolution dispersed regime well away from the Line II boundary at $H = 1{,}500\text{–}1{,}750\ \mathrm{m}$ and avoids artificial small-domain drying seen at $H \ge 3{,}000\ \mathrm{m}$.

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

## 2. Coupled Global ESM (`AG6z64 + OG7z64`) with $40 \times 40$ 3D CRM Throughput

### 2.1 Benchmark Configuration

End-to-end coupled throughput is benchmarked with `scripts/profile_g6_3dcrm.py` using the full global model (`glevel = 6`, $40{,}962$ atmospheric columns, `ocean_glevel = 7`, `nz = 64`, `dt_host = 720 s`) coupled via Online Self-Distilled Superparameterization (OSSP) and 3D TICA radiation (`rad_stride = 5`) to an embedded $40 \times 40$ 3D CRM ($\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$, `k_top_crm_sp = 44`, `crm_sfc_tiles = 4`). Simulated years per day ($\mathrm{SYPD}$) measures $365$-day throughput ($43{,}800$ host steps per simulated year).

### 2.2 Hardware Throughput Summary (Suite 1)

#### NVIDIA A100-SXM4-40GB (`cuda:0`, 108 SMs, 39.5 GB)

Recorded in `benchmarks/g6_3dcrm_40x40/cuda_a100.json` ($5$ warmup steps, $15$ timed steps per case; all $9$ cases finite):

| Case Label | Teacher Pool $N_{\mathrm{pool}}$ | `crm_distill_stride` | Microphysics | Wall Time ($\mathrm{ms/step}$) | Throughput ($\mathrm{SYPD}$) | Peak VRAM ($\mathrm{GB}$) |
| :--- | ---: | ---: | :--- | ---: | ---: | ---: |
| `N08_6c2m` | 8 | 5121 | `six_class_2m` | **193.07** | **10.217** | 23.92 |
| `N12_6c2m` | 12 | 3414 | `six_class_2m` | 231.73 | 8.512 | 24.61 |
| `N16_6c2m` | 16 | 2561 | `six_class_2m` | 270.74 | 7.286 | 25.44 |
| `N24_6c2m` | 24 | 1707 | `six_class_2m` | 354.18 | 5.569 | 26.75 |
| `N32_6c2m` | 32 | 1281 | `six_class_2m` | 435.66 | 4.528 | 28.41 |
| `N12_2m` | 12 | 3414 | `two_moment` | 220.47 | 8.947 | 27.03 |
| `N16_2m` | 16 | 2561 | `two_moment` | 255.66 | 7.716 | 27.26 |
| `N24_2m` | 24 | 1707 | `two_moment` | 331.07 | 5.958 | 27.69 |
| `N16_2m_moist2` | 16 | 2561 | `two_moment` (`moist_subcycles=2`) | 255.76 | 7.713 | 27.42 |

In steady-state full-step CUDA Graph execution after capturing all $13$ graph sections (zero graph capture fallbacks and zero allocator OOM warnings), `N08_6c2m` sustains **191.32 ms/step (10.310 SYPD)** and `N12_6c2m` sustains **238.61 ms/step (8.267 SYPD)**.

#### Apple M4 Pro (`mps`, 16 GPU cores, 37.4 GB Unified Memory)

Recorded in `benchmarks/g6_3dcrm_40x40/mps_m4pro.json` (`--quick-mps`: $3$ warmup steps, $10$ timed steps per case; all $3$ cases finite):

| Case Label | Teacher Pool $N_{\mathrm{pool}}$ | `crm_distill_stride` | Microphysics | Wall Time ($\mathrm{ms/step}$) | Throughput ($\mathrm{SYPD}$) |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `N12_6c2m` | 12 | 3414 | `six_class_2m` | **1,079.56** | **1.827** |
| `N16_6c2m` | 16 | 2561 | `six_class_2m` | 1,246.96 | 1.582 |
| `N16_2m` | 16 | 2561 | `two_moment` | 1,255.50 | 1.571 |

### 2.3 Synchronized Component Breakdown (Suite 2, $N_{\mathrm{pool}} = 16$, `six_class_2m`, CUDA Graph OFF)

| Component | NVIDIA A100 ($\mathrm{ms/step}$) | A100 Share | Apple M4 Pro ($\mathrm{ms/step}$) | M4 Pro Share | Calls/step |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Teacher_3D_CRM` (inclusive) | 179.51 | 52.6% | 762.85 | 56.6% | 1.0 |
| `CRM_RK3_HEVI_Dyn` | 137.46 | 40.3% | 667.17 | 49.5% | 24.0 |
| `CRM_3D_FCT_Metal` | 26.94 | 7.9% | 51.97 | 3.9% | 24.0 |
| `Ocean_3D_OGCM_SeaIce_BGC` | 31.72 | 9.3% | 114.64 | 8.5% | 0.3 / 0.2 |
| `Host_SCVT_Dycore` | 27.83 | 8.2% | 160.76 | 11.9% | 1.0 |
| `Lightning_OSSP` | 11.77 | 3.5% | 40.77 | 3.0% | 1.0 |
| `Surface_EEO` | 9.65 | 2.8% | 6.60 | 0.5% | 1.0 |
| `Rad_Full_RRTMGP` | 6.15 | 1.8% | 30.76 | 2.3% | 0.4 |
| `CRM_Student_Predict` | 5.58 | 1.6% | 39.48 | 2.9% | 1.4 / 1.5 |
| `Host_SCVT_FCT` | 4.49 | 1.3% | 22.29 | 1.7% | 2.0 |
| `Host_NonOro_GWD` | 3.55 | 1.0% | 8.90 | 0.7% | 1.0 |
| Other Physics, ML Train & Dispatch | 40.42 | 11.9% | 161.58 | 12.0% | — |
| **Synchronized Step Wall Total** | **341.02** | **100.0%** | **1,348.34** | **100.0%** | **1.0** |

To reproduce the benchmark suite locally:

```bash
# NVIDIA CUDA GPU
python scripts/profile_g6_3dcrm.py --device cuda --out-json cuda_bench.json

# Apple Silicon MPS
python scripts/profile_g6_3dcrm.py --device mps --quick-mps --out-json mps_bench.json
```
