# AOBA 3D CRM 放射対流平衡レジーム特性および結合実行性能

本書では、AOBA の 3 次元雲解像モデル（3D CRM）単体における放射対流平衡（RCE）自己組織化レジームの水平解像度 $H$・領域幅 $L$ 依存性と、全地球結合モデル（`glevel = 6`, $40{,}962$ 格子）に $40 \times 40$ 3D CRM（$\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$）を結合した標準実行スループットをまとめる。

---

## 1. 3D CRM 放射対流平衡における対流自己組織化レジーム

### 1.1 実験プロトコルおよび判定基準

AOBA 3D CRM 単体における対流自己組織化（CSA）の系統的評価は Yanase et al. (2020) の実験手順に準拠し、水平格子間隔 $H \in \{500, 1{,}000, 1{,}500, 1{,}750, 1{,}875, 2{,}000, 3{,}000, 4{,}000\}\ \mathrm{m}$ および正方形領域幅 $L \in [32, 960]\ \mathrm{km}$ にまたがる $37$ ケースの二重周期境界 RCE 実験群からなる。各実験は一様海面水温 $\mathrm{SST} = 300\ \mathrm{K}$、$\mathrm{CO}_2 = 348\ \mathrm{ppmv}$、上端高度 $z_{\mathrm{top}} = 36\ \mathrm{km}$・$44$ 鉛直層、時間刻み $\Delta t = 120\ \mathrm{s}$、放射間引き `rad_stride = 5`、6 クラス 2 モーメント微物理、MYNN Level 2.5 境界層乱流、および Arakawa C 格子上の等方 3 次元 Smagorinsky–Lilly サブグリッド混合を用いて $50$ 日間積分する。

可降水量場 $\mathrm{PW}(x, y)$ は $3$ 時間ごとにサンプリングし、乾燥面積率 $f_{<30}$（$\mathrm{PW} < 30\ \mathrm{kg\ m^{-2}}$ を満たす格子割合）および空間標準偏差 $\sigma_{\mathrm{PW}}$ を Day $45\text{–}50$ の平均値として評価する。ランダムな対流揺らぎと持続的な乾燥パッチ形成を分離するため、以下の両条件を同時に満たす実験を自己組織化（`AGG`）と判定する：

$$
\begin{aligned}
\overline{f}_{<30} &\ge 0.04, \\
\overline{\sigma}_{\mathrm{PW}} &\ge 4.0\ \mathrm{kg\ m^{-2}}.
\end{aligned}
$$

さらに、Arakawa C 格子上の水平混合における斜め $45^\circ$ 方向の数値異方性の有無を検証するため、Day 50 の可降水量偏差 $\mathrm{PW}' = \mathrm{PW} - \langle \mathrm{PW} \rangle$ からラグ $3$ の斜め空間自己相関非対称性 $\Delta r_{\mathrm{diag}}$ を算出する：

$$
r(\Delta i, \Delta j) = \frac{\sum_{i,j} \mathrm{PW}'_{i,j}\,\mathrm{PW}'_{i+\Delta i,\,j+\Delta j}}{\sum_{i,j} \left(\mathrm{PW}'_{i,j}\right)^2},
$$

$$
\Delta r_{\mathrm{diag}} = r(+3, +3) - r(+3, -3).
$$

### 1.2 レジーム遷移境界および超パラメータ化 3D CRM 標準構成の根拠

![AOBA 3D CRM における乾燥面積率の時間発展と Yanase et al. (2020) レジームダイアグラム比較](assets/yanase2020_fig2_aoba.png)

![Day 50 可降水量空間標準偏差マップと代表 6 ケースの 2 次元 PW 分布](assets/yanase2020_rce_diagnostics.png)

全 $37$ ケースの $50$ 日積分により、以下の 3 つの物理レジームが確認された：

1. **細格子・非組織化レジーム（$H \le 1{,}500\ \mathrm{m}$）**: $H \in \{500, 1{,}000, 1{,}500\}\ \mathrm{m}$ の全 $11$ ケース（最大領域 $L = 576\ \mathrm{km}$）で乾燥パッチは形成されず、散乱対流が維持される（$\overline{f}_{<30} \le 0.0035$、$\overline{\sigma}_{\mathrm{PW}} \le 2.92\ \mathrm{kg\ m^{-2}}$、Day 50 最小 $\mathrm{PW} \ge 25.2\ \mathrm{kg\ m^{-2}}$）。
2. **Line II 解像度境界（$H = 1{,}500\text{–}1{,}750\ \mathrm{m}$）と Line III 領域境界（$H = 2{,}000\ \mathrm{m}$）**: $H = 1{,}750\text{–}1{,}875\ \mathrm{m}$ では $L \ge 252\ \mathrm{km}$ で円形の乾燥パッチが出現する（$\mathrm{PW}_{\min} = 8.5\text{–}12.4\ \mathrm{kg\ m^{-2}}$、$\overline{\sigma}_{\mathrm{PW}} = 4.34\text{–}5.25\ \mathrm{kg\ m^{-2}}$。`H1875L270` は発芽境界上の $\overline{\sigma}_{\mathrm{PW}} = 3.90\ \mathrm{kg\ m^{-2}}$, $\mathrm{PW}_{\min} = 17.8\ \mathrm{kg\ m^{-2}}$）。$H = 2{,}000\ \mathrm{m}$ では小領域の散乱レジーム（$L \in \{32, 64, 96\}\ \mathrm{km}$, $\overline{\sigma}_{\mathrm{PW}} = 3.70\text{–}3.84\ \mathrm{kg\ m^{-2}}$, $\mathrm{PW}_{\min} \ge 21.3\ \mathrm{kg\ m^{-2}}$）と大領域 CSA（$L \ge 192\ \mathrm{km}$, $\overline{f}_{<30} = 0.1414\text{–}0.1790$, $\overline{\sigma}_{\mathrm{PW}} = 6.85\text{–}7.51\ \mathrm{kg\ m^{-2}}$, $\mathrm{PW}_{\min} = 8.2\text{–}10.5\ \mathrm{kg\ m^{-2}}$）の間に明瞭な Line III 境界が現れる。
3. **粗格子・早期乾燥レジーム（$H = 3{,}000\text{–}4{,}000\ \mathrm{m}$）**: $H = 3{,}000\ \mathrm{m}$ の $L = 96\ \mathrm{km}$ および $H = 4{,}000\ \mathrm{m}$ の $L = 32\ \mathrm{km}$ を含む全 $10$ ケースで強い乾燥化と自己組織化が進行する（$\overline{f}_{<30} = 0.2947\text{–}0.5537$）。
4. **乾燥パッチの等方性**: $16 \times 16$ 格子以上（$H \le 4{,}000\ \mathrm{m}$, $L \ge 64\ \mathrm{km}$）のすべての自己組織化ケースで $|\Delta r_{\mathrm{diag}}| \le 0.0302$（$H \le 3{,}000\ \mathrm{m}$ では $|\Delta r_{\mathrm{diag}}| \le 0.0285$）となり、等方的な円形乾燥パッチが得られている。

これらのレジーム構造から、$H \le 1{,}500\ \mathrm{m}$ の細格子側で人工的な早期乾燥化を回避できることが確認された。AOBA v3 では結合版標準 3D CRM 構成として $H = 1{,}500\text{–}1{,}750\ \mathrm{m}$ の Line II 遷移境界から十分内側に位置する $\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$・$24 \times 24$ 格子（$L = 30\ \mathrm{km}$）を標準採用し、あわせて $40 \times 40$ 格子（$L = 50\ \mathrm{km}$、両図中の緑星）を参照構成として維持している。

### 1.3 全 37 ケース Day 50 結果一覧

全 $37$ ケースの時系列 JSON および代表 $6$ ケースの Day 50 2 次元スナップショットは `benchmarks/yanase2020_rce/` に格納している。

| ケース | $H$ ($\mathrm{m}$) | $L$ ($\mathrm{km}$) | $\overline{f}_{<30}$ (Day 45–50) | $\overline{\sigma}_{\mathrm{PW}}$ ($\mathrm{kg\ m^{-2}}$) | Day 50 $\mathrm{PW}_{\min}$ ($\mathrm{kg\ m^{-2}}$) | レジーム判定 |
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

保存済みデータから上記 2 枚を再描画するコマンド：

```bash
python scripts/plot_yanase2020_regime.py \
  --work-dir benchmarks/yanase2020_rce \
  --out-dir docs/assets \
  --dpi 200 \
  --proposal-point "1250,50,Selected SP 3D CRM (1.25 km, 50 km)"
```

---

## 2. V3 標準本番スループット（`AG6z64 + OG7z64`, `24×24` 3D CRM, 保存的水同位体有効）

### 2.1 V3 高速化構成と実測スループット

AOBA `v3.0.0` では、コンパクトな $24 \times 24$（$\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$）3D CRM を標準としつつ、`ocean_stride = 6`、`enable_fp16_fast_dynamics = true`（FP16 音波サブステップ）、`chem_fct_stride = 2`、非同期 OSSP 教師実行（`enable_async_teacher_crm = true`, `async_teacher_stride = 2`）、およびホスト水循環厳密保存の水同位体（`enable_water_isotopes = true`）を標準有効化している。

プロセス分離ベンチマーク（ウォームアップ $54$ ステップ、本計測 $60$ ステップ；全構成 finite；A100 は `AOBA_CUDA_FAST_MATH=1`、Mac は `mps`、`enable_water_isotopes = true`）：

| 構成ラベル | 3D CRM 格子 | `crm_distill_stride` | NVIDIA A100-40GB ($\mathrm{ms/step}$) | NVIDIA A100-40GB ($\mathrm{SYPD}$) | A100 ピーク確保 / 実測 VRAM ($\mathrm{GB}$) | Apple M4 Pro ($\mathrm{ms/step}$) | Apple M4 Pro ($\mathrm{SYPD}$) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `opt_24x24_p8_s2_o6`（**V3 標準**） | `24×24` | 5121 | **122.43** | **16.112** | 17.71 / 25.41 | **718.69** | **2.745** |
| `opt_24x24_p4_s2_o6`（高速間引き） | `24×24` | 10241 | **93.98** | **20.990** | 17.90 / 25.54 | **459.03** | **4.297** |
| `opt_32x32_p8_s2_o6` | `32×32` | 5121 | 136.11 | 14.493 | 17.92 / 25.80 | — | — |
| `opt_40x40_p8_s2_o6` | `40×40` | 5121 | 154.19 | 12.794 | 18.18 / 26.10 | — | — |

### 2.2 複数日 CUDA Graph 連続安定性および HESM 検証（A100-40GB）

NVIDIA A100-40GB 上での 600 ステップ（$\Delta t = 720\ \mathrm{s}$ で模擬 5 日間、`enable_water_isotopes = true`、CUDA Graph キャプチャフォールバック 0 件・OOM 0 件・不正メモリアクセス 0 件）：

- `opt_24x24_p8_s2_o6`（`stride = 5121`）：`finite = true`、定常速度 `142.51 ms/step`（**`13.842 SYPD`**）、割当 VRAM `15.75 GB`（120 ステップ目）→ `16.09 GB`（600 ステップ目）、実測消費 VRAM `24.99 GB`。
- `opt_24x24_p4_s2_o6`（`stride = 10241`）：`finite = true`、定常速度 `129.91 ms/step`（**`15.184 SYPD`**）、割当 VRAM `15.95 GB`（120 ステップ目）→ `16.26 GB`（600 ステップ目）、実測消費 VRAM `26.58 GB`。
- HESM 結合スモーク（`enable_socioecon = true`, `socioecon_n_nations = 12`, 36 ステップ, `enable_water_isotopes = true`）：`finite = true`、実測消費 VRAM `24.78 GB`。

---

## 3. 参照記録：`AG6z64 + OG7z64` ＋ $40 \times 40$ 3D CRM 詳細プロファイル（v2 基準）

### 3.1 ベンチマーク構成

結合版スループットは `scripts/profile_g6_3dcrm.py` により、全球大気（`glevel = 6`, $40{,}962$ 列, `nz = 64`, `dt_host = 720 s`）・3D 海洋（`ocean_glevel = 7`）・オンライン自己蒸留超パラメータ化（OSSP）・3D TICA 放射（`rad_stride = 5`）に $40 \times 40$ 3D CRM（$\Delta x_{\mathrm{CRM}} = 1{,}250\ \mathrm{m}$, `k_top_crm_sp = 44`, `crm_sfc_tiles = 4`）を結合して計測した。実効速度 $\mathrm{SYPD}$ は 1 年あたり $365$ 日（$43{,}800$ ステップ）換算の 1 日あたり積分年数である。

### 3.2 ハードウェア別スループット（Suite 1）

#### NVIDIA A100-SXM4-40GB（`cuda:0`, 108 SMs, 39.5 GB）

`benchmarks/g6_3dcrm_40x40/cuda_a100.json`（ウォームアップ $6$ ステップ、計測 $16$ ステップ；全 $9$ ケース finite）：

| ケース名 | 教師プール $N_{\mathrm{pool}}$ | `crm_distill_stride` | 雲微物理スキーム | 1 ステップ時間 ($\mathrm{ms/step}$) | スループット ($\mathrm{SYPD}$) | ピーク VRAM ($\mathrm{GB}$) |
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

全 $21$ 区間の CUDA Graph 捕捉が完了した定常実行時（捕捉フォールバック 0 件、アロケータ OOM 警告 0 件）には、`N08_6c2m` で **126.43 ms/step（15.603 SYPD）** を達成している。

#### Apple M4 Pro（`mps`, 16 GPU コア, 37.4 GB ユニファイドメモリ）

`benchmarks/g6_3dcrm_40x40/mps_m4pro.json`（`--quick-mps`：ウォームアップ $6$ ステップ、計測 $8$ ステップ；全 $4$ ケース finite）：

| ケース名 | 教師プール $N_{\mathrm{pool}}$ | `crm_distill_stride` | 雲微物理スキーム | 1 ステップ時間 ($\mathrm{ms/step}$) | スループット ($\mathrm{SYPD}$) |
| :--- | ---: | ---: | :--- | ---: | ---: |
| `N08_6c2m` | 8 | 5121 | `six_class_2m` | **630.53** | **3.129** |
| `N12_6c2m` | 12 | 3414 | `six_class_2m` | 826.57 | 2.386 |
| `N16_6c2m` | 16 | 2561 | `six_class_2m` | 971.75 | 2.030 |
| `N16_2m` | 16 | 2561 | `two_moment` | 958.57 | 2.058 |

### 3.3 コンポーネント別同期計算時間内訳（Suite 2, $N_{\mathrm{pool}} = 16$, `six_class_2m`, CUDA Graph OFF）

| コンポーネント | NVIDIA A100 ($\mathrm{ms/step}$) | A100 比率 | Apple M4 Pro ($\mathrm{ms/step}$) | M4 Pro 比率 | 呼出回数/step |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Teacher_3D_CRM` (合算) | 131.62 | 52.2% | 603.03 | 59.0% | 1.0 |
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
| その他物理・ML 学習・ホストオーバーヘッド | 59.15 | 23.4% | 143.96 | 14.1% | — |
| **同期ステップ総計** | **252.24** | **100.0%** | **1,021.43** | **100.0%** | **1.0** |

手元の環境でベンチマークを再実行するコマンド：

```bash
# NVIDIA CUDA GPU
python scripts/profile_g6_3dcrm.py --device cuda --out-json cuda_bench.json

# Apple Silicon MPS
python scripts/profile_g6_3dcrm.py --device mps --quick-mps --out-json mps_bench.json
```
