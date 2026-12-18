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

## 2. V3 Production Throughput (`AG6z64 + OG7z64`, `24×24` 3D CRM, Conservative Isotopes)

### 2.1 V3 Acceleration Architecture & Verified Hardware Throughput

AOBA `v3.0.0` sets the compact $24 \times 24$ ($\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$) 3D CRM as its production default alongside `ocean_stride = 6`, `enable_fp16_fast_dynamics = true` (FP16 CRM acoustic substeps), `chem_fct_stride = 2`, asynchronous OSSP teacher execution (`enable_async_teacher_crm = true`, `async_teacher_stride = 2`), and conservative host-water-cycle-coupled `H2^18O`/`HDO` isotopes (`enable_water_isotopes = true`).

Subprocess-isolated throughput benchmarks (`54` warmup steps, `60` measured steps; all configurations finite with `AOBA_CUDA_FAST_MATH=1` on A100 and `mps` on Apple M4 Pro, `enable_water_isotopes = true`):

| Label | 3D CRM Grid | `crm_distill_stride` | NVIDIA A100-40GB (`ms/step`) | NVIDIA A100-40GB (`SYPD`) | A100 Peak Alloc / HW VRAM ($\mathrm{GB}$) | Apple M4 Pro (`ms/step`) | Apple M4 Pro (`SYPD`) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `opt_24x24_p8_s2_o6` (**V3 Default**) | `24×24` | 5121 | **122.43** | **16.112** | 17.71 / 25.41 | **718.69** | **2.745** |
| `opt_24x24_p4_s2_o6` (Fast Stride) | `24×24` | 10241 | **93.98** | **20.990** | 17.90 / 25.54 | **459.03** | **4.297** |
| `opt_32x32_p8_s2_o6` | `32×32` | 5121 | 136.11 | 14.493 | 17.92 / 25.80 | — | — |
| `opt_40x40_p8_s2_o6` | `40×40` | 5121 | 154.19 | 12.794 | 18.18 / 26.10 | — | — |

### 2.2 Multi-Day CUDA Graph Stability & HESM Verification (A100-40GB)

Six-hundred-step (5 simulated days at $\Delta t = 720\ \mathrm{s}$) continuous runs on NVIDIA A100-40GB (`enable_water_isotopes = true`, zero CUDA Graph capture fallbacks, zero OOMs, and zero illegal-memory-access errors):

- `opt_24x24_p8_s2_o6` (`stride = 5121`): `finite = true`, steady throughput `142.51 ms/step` (**`13.842 SYPD`**), allocated VRAM `15.75 GB` (step 120) to `16.09 GB` (step 600), hardware VRAM `24.99 GB`.
- `opt_24x24_p4_s2_o6` (`stride = 10241`): `finite = true`, steady throughput `129.91 ms/step` (**`15.184 SYPD`**), allocated VRAM `15.95 GB` (step 120) to `16.26 GB` (step 600), hardware VRAM `26.58 GB`.
- HESM coupled smoke (`enable_socioecon = true`, `socioecon_n_nations = 12`, 36 steps, `enable_water_isotopes = true`): `finite = true`, hardware VRAM `24.78 GB`.

---

## 3. Historical Reference: `AG6z64 + OG7z64` with $40 \times 40$ 3D CRM (`v2` Profiler Suite)

### 3.1 Benchmark Configuration

End-to-end coupled throughput is benchmarked with `scripts/profile_g6_3dcrm.py` using the full global model (`glevel = 6`, $40{,}962$ atmospheric columns, `ocean_glevel = 7`, `nz = 64`, `dt_host = 720 s`) coupled via Online Self-Distilled Superparameterization (OSSP) and 3D TICA radiation (`rad_stride = 5`) to an embedded $40 \times 40$ 3D CRM ($\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$, `k_top_crm_sp = 44`, `crm_sfc_tiles = 4`). Simulated years per day ($\mathrm{SYPD}$) measures $365$-day throughput ($43{,}800$ host steps per simulated year).

### 3.2 Hardware Throughput Summary (Suite 1)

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

### 3.3 Synchronized Component Breakdown (Suite 2, $N_{\mathrm{pool}} = 16$, `six_class_2m`, CUDA Graph OFF)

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
