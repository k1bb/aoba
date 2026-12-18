# AOBA 実験構成ガイド（標準構成・スピンアップ・論文実験プリセット）

AOBA は単一のコードベースと全 25 セクション・447 パラメータ（延べ 448 エントリ）の統一レジストリ（`config/aoba_default.toml`）により、V3 標準の高解像度濃度駆動地球システムモデル構成（`AG6z64 + OG7z64`, 90 km, `24×24` `1.25 km` 3D CRM ＋ `FP16` 高速音波力学, `ocean_stride = 6`, `chem_fct_stride = 2`, 非同期 OSSP 教師ストリーム, `RRTMGP + 3D-TICA`, 6 クラス 2M 微物理, 予報 $\mathrm{O}_3$, 陽的非誘導発雷・スプライト, FlexPFT BGC＋$\mathrm{O}_2$/OMZ, MAML 地形/湖沼, 波浪, 保存的安定水同位体 `H2^18O`/`HDO`, 選択式 HESM `[socioecon]`）に加え、`config/presets/` 配下のスピンアップ・論文実験用プリセットを一元管理している。`python scripts/run_aoba.py --config <file>.toml`（未指定時は `config/aoba_default.toml`）および AOBA Studio から起動できる。

---

## 1. 用途別構成の比較早見表

| 構成名 | TOML ファイル | 大気格子 (`glevel` / `nz` / CRM) | 海洋格子 (`ocean_glevel` / `ocean_nz`) | 放射 / オゾン | 物質循環・追加物理 | 推奨環境（1 GPU） | 実行速度の目安 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1. 標準高解像度 濃度駆動 ALL-ESM（`AG6z64 + OG7z64`, `piControl`）** | `config/aoba_default.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16` 音波) | `7` (28–55 km) / `64` (表層 `10 m`, `ocean_stride=6`) | `rrtmgp`＋3D TICA / `prognostic`（`OSSP` `stride=5121` ＋ 非同期教師 `stride=2` ＋ シャドウ診断） | 全 ALL-ESM ＋ 保存的水同位体（`enable_water_isotopes=true`）＋ CMIP 1850 `piControl`（`1850-01-01` 軌道・$S_0 = 1360.75\ \mathrm{W\ m^{-2}}$・`constant_1850` 人為起源エアロゾル/N沈着/LULCC・`cmip7_background` 火山 `SAOD=0.0135`、`cmip7_output_enabled=true`） | NVIDIA A100 (40/80 GB) / H100 | **A100 `16.1 SYPD`**（`stride=10241` で **`21.0 SYPD`**；M4 Pro `2.75–4.30 SYPD`） |
| **2. 濃度駆動 ALL-ESM スピンアップ構成（`AG4z64 + OG7z64`, `piControl`）** | `config/presets/earth_g4z64_g7z64_all_esm_spinup.toml` | `4` (220 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (表層 `10 m`, `ocean_stride=6`) | `rrtmgp`＋3D TICA / `prognostic`（`OSSP` `stride=321` ＋ シャドウ診断） | 同一 ALL-ESM ＋ 保存的水同位体 ＋ CMIP 1850 `piControl` 境界条件（`30 yr`, `cmip7_output_enabled=false`, `snapshots_enabled=false`；`scripts/run_offline_ogcm_spinup.py` 併用） | NVIDIA A100 (40 GB) / M4 Pro | **A100 `>22 SYPD`** |
| **3. 完新世中期 6 ka「緑のサハラ」ALL-ESM スピンアップ構成（`AG4z64 + OG7z64`）** | `config/presets/paleo_g4z64_g7z64_all_esm_green_sahara_6ka_spinup.toml` | `4` (220 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (表層 `10 m`, `ocean_stride=6`) | `rrtmgp`＋3D TICA / `prognostic`（`OSSP` `stride=321` ＋ シャドウ診断） | 6 ka 軌道・GHG（`co2_ppmv=264.4`, `ch4_ppmv=0.597`, `n2o_ppmv=0.262`, 6 ka 軌道パラメータ） | NVIDIA A100 (40 GB) / M4 Pro | A100 `>22 SYPD` |
| **4. 完新世中期 6 ka「緑のサハラ」ALL-ESM 本番構成（`AG6z64 + OG7z64`）** | `config/presets/paleo_g6z64_g7z64_all_esm_green_sahara_6ka.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (表層 `10 m`, `ocean_stride=6`) | `rrtmgp`＋3D TICA / `prognostic`（`OSSP` `stride=5121` ＋ シャドウ診断） | 同一 6 ka 強制の本番解像度構成（`AG4 → AG6` 再補間＋ `cmip7_output_enabled=true`） | NVIDIA A100 (40/80 GB) / H100 | A100 約 16 SYPD |
| **5. 2.5 億年前ペルム紀–三畳紀パンゲア ALL-ESM スピンアップ構成（`AG4z64 + OG7z64`）** | `config/presets/pangaea_g4z64_g7z64_all_esm_spinup.toml` | `4` (220 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (表層 `10 m`, `ocean_stride=6`) | `rrtmgp`＋3D TICA / `prognostic`（`OSSP` `stride=321` ＋ シャドウ診断） | 250 Ma パンゲア古地形（`planet_preset="pangaea"`, `co2_ppmv=1137.2`, `solar_constant=1333.0`） | NVIDIA A100 (40 GB) / M4 Pro | A100 `>22 SYPD` |
| **6. 2.5 億年前ペルム紀–三畳紀パンゲア ALL-ESM 本番構成（`AG6z64 + OG7z64`）** | `config/presets/pangaea_g6z64_g7z64_all_esm.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (表層 `10 m`, `ocean_stride=6`) | `rrtmgp`＋3D TICA / `prognostic`（`OSSP` `stride=5121` ＋ シャドウ診断） | 同一 250 Ma パンゲア強制の本番解像度構成（`AG4 → AG6` 再補間＋ `cmip7_output_enabled=true`） | NVIDIA A100 (40/80 GB) / H100 | A100 約 16 SYPD |
| **7. CMIP7 DECK `1pctCO2`（`AG6z64 + OG7z64`）** | `config/presets/cmip7_deck_1pctco2.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`ocean_stride=6`) | `rrtmgp` / `prognostic` | `co2_mode = "1pct_co2"`（`284.3 ppmv` 起算）＋ `six_class_2m` ＋ `cmip7_output_enabled = true` | NVIDIA A100 (40/80 GB) / H100 | A100 約 16 SYPD |
| **8. CMIP7 DECK `abrupt-4×CO2`（`AG6z64 + OG7z64`）** | `config/presets/cmip7_deck_abrupt4xco2.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`ocean_stride=6`) | `rrtmgp` / `prognostic` | `co2_mode = "constant"`（`1137.2 ppmv`）＋ `six_class_2m` ＋ `cmip7_output_enabled = true` | NVIDIA A100 (40/80 GB) / H100 | A100 約 16 SYPD |
| **9. CMIP7 DECK `amip`（`AG6z64`, 規定 SST）** | `config/presets/cmip7_deck_amip.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `ocean_mode = "prescribed_sst"` (`ocean_stride=4`) | `rrtmgp` / `prognostic` | `co2_mode = "scenario"`, `ghg_mode = "scenario"`, `solar_mode = "cmip7_historical"`, `volcanic_mode = "cmip7_historical"`, `enable_anthro_aerosols`, `enable_anthro_ndep`, `enable_lulcc`, `enable_lulcc_irrigation`, `cmip7_output_enabled = true` | NVIDIA A100 (40/80 GB) / H100 | A100 `>18 SYPD` |
| **10. CMIP7 Historical 歴史再現 1850–2023（`AG6z64 + OG7z64`）** | `config/presets/cmip7_historical.toml` | `6` (55–110 km) / `64` (90 km) / `24×24` (`1.25 km`, `sfc_tiles=4`, `FP16`) | `7` (28–55 km) / `64` (`ocean_stride=6`) | `rrtmgp` / `prognostic` | `co2_mode = "scenario"`, `ghg_mode = "scenario"`（`historical`）, `solar_mode = "cmip7_historical"`, `volcanic_mode = "cmip7_historical"`, `enable_anthro_aerosols`, `enable_anthro_ndep`, `enable_lulcc`, `enable_lulcc_irrigation`, `cmip7_output_enabled = true` | NVIDIA A100 (40/80 GB) / H100 | A100 約 16 SYPD |

> **生物物理（Biogeophysics）の常時稼働について**：2 葉 $\mathrm{C}_3/\mathrm{C}_4$ P-Model 光合成・熱順化 $T_{\mathrm{home}}$・Lambert-$W_0$ 予報 LAI・常緑/落葉葉習性 $f_{\mathrm{evg}}$・樹高 $h_c$・根圏容量 $S_R$・離散樹冠クランピング $\Omega(\mu_0, L)$・非反復最適葉傾角 $\chi_L$ は陸面コア（`surface.py` + `biosphere.py`）に統合されているため、陸域炭素・窒素・海洋 BGC・エアロゾル・ダスト・雷をすべてオフにしても陸面の植生・アルベド・蒸散・粗度フィードバックは完全に動作する。

---

## 2. 構成 1：Mac / ノートPC お試し構成（Glevel-5 軽量物理コア）

Apple Silicon Mac（MPS, ユニファイドメモリ 16〜32 GB）や手元のデスクトップ GPU で、全球の雲・降水帯・季節変化・自律植生（LAI・樹高・葉角）・海氷を手軽に試すための構成。

- **設計の狙い**：`glevel = 5`（約 110 km）で中緯度傾圧渦を解像しつつ、鉛直層を `32`、埋め込み CRM を `4×1`、放射を `four_band`（または `ckd`）、海洋を軽量な `ekman_sw`（3D 海洋を見たい場合は `ogcm_3d`・`ocean_nz = 18`）にすることで、ノート PC でも 1 か月〜1 年の積分を現実的な時間で確認できる。

```toml
[grid]
glevel = 5
nz = 32
z_top = 42000.0
crm_nx = 4
crm_ny = 1
crm_dx = 4000.0
dt_host = 720.0
n_host_dyn_substeps = 1
n_crm_dyn_substeps = 10
rad_stride = 5
crm_col_chunk = 12288
rad_col_chunk = 16384

[forcing]
rad_scheme = "ckd"                # さらに軽量にする場合は "four_band"
o3_mode = "latitude_seasonal"
enable_superparam = true
microphysics_scheme = "two_moment"
enable_nonoro_gwd = true
use_earth2014 = true
earth2014_stride = 2
ocean_mode = "ekman_sw"           # 3D海洋も試す場合は "ogcm_3d", ocean_nz = 18
h_ml_ocean = 50.0
enable_river_routing = true
# 物質循環オフ（P-model・LAI・常緑/落葉・樹高・クランピング・葉角は自動でオン）
enable_dust = false
enable_natural_aerosols = false
enable_land_carbon = false
enable_land_nitrogen = false
enable_ocean_bgc = false
enable_lightning = false
enable_dynamic_lakes = false

[output]
years = 1
monthly_mean_include_subgrid_2d = false
snapshots_include_subgrid_2d = false
```

---

## 3. 構成 2：大循環・ジェット緯度の自発的創発（理想化アクアプラネット）

陸海分布・山岳定常波・緯度固定オゾン分布をすべて排除した完全対称な球面海洋上で、**ハドレー循環幅・亜熱帯ジェット・渦駆動の寒帯前線ジェット（および自転速度 $\Omega$ 変化に伴う多重ジェットや $\mathrm{CO}_2$ 増加に伴う極側シフト）が第一原理のみから自発的に創発すること**を検証する構成。

- **重要な物理条件**：
  1. **傾圧渦の解像**：中緯度ロスビー変形半径 $L_d \approx 800\text{–}1000\ \mathrm{km}$ を実効解像度（$\sim 6\Delta x$）で解像するため `glevel = 5`（最低ライン）〜 `6`（理想、約 55 km）を用いる。
  2. **緯度依存の外力を完全除去**：`o3_mode = "prognostic"`（3次元光化学＋Brewer–Dobson 輸送）または一様基準プロファイル `"rcemip"` を選び、現代地球の緯度に固定されたオゾン気候値を避ける。AOBA の非地形 GWD（`enable_nonoro_gwd = true`）は前線と対流から自律励起するマップフリー実装のためオンにして問題ない。
  3. **高速な熱平衡**：`ocean_mode = "ekman_sw"`, `h_ml_ocean = 30.0` と薄めの混合層にすることで、1〜2 年で熱的準平衡に達し、計 5 年積分で明瞭な東西平均ジェット構造と渦運動量フラックス収束が得られる。

```toml
[grid]
glevel = 6                        # 手軽に試す場合は 5 (dt_host = 720, n_host_dyn_substeps = 1)
nz = 56
z_top = 65000.0
crm_nx = 8
crm_ny = 1
dt_host = 600.0
n_host_dyn_substeps = 2
rad_stride = 6

[forcing]
use_earth2014 = false             # 全面平坦海洋（アクアプラネット）
insolation_mode = "annual_mean"   # 季節移動を見る場合は "seasonal"
rad_scheme = "ckd"                # 厳密比較時は "rrtmgp"
o3_mode = "prognostic"            # 純粋理論比較時は "rcemip" も可
o3_lw_coupling = true
enable_superparam = true
enable_nonoro_gwd = true
ocean_mode = "ekman_sw"
h_ml_ocean = 30.0
# 感度実験用：自転角速度 omega (例: 0.5x, 1x, 2x, 4x) や co2_ppmv (284 -> 1136) を変更
omega = 7.292115e-05
co2_ppmv = 284.3
enable_dust = false
enable_natural_aerosols = false
enable_land_carbon = false
enable_land_nitrogen = false
enable_ocean_bgc = false
enable_lightning = false

[output]
years = 5
monthly_mean_include_subgrid_2d = false
snapshots_include_subgrid_2d = false
```

---

## 4. 構成 3：大循環・ジェット緯度＆海流前線結合（現実地球・高解像度物理コア）

現実地球の地形・海陸分布のもとで、**渦許容（eddy-permitting）海洋の黒潮・メキシコ湾流・南極周極流 (ACC) のシャープな SST 前線**、**最高精度の公式 HITRAN / MT\_CKD 4.1 放射 (`rrtmgp`)**、**3 次元予報オゾン**、および**マップフリー陸面生物物理**を結合し、ジェット緯度・ストームトラック・モンスーンの自発的創発を最高精度で調べる構成（HighResMIP 級）。

- **構成のポイント**：
  - 大気 `glevel = 6`（55 km, 44 層, `8×1` CRM）に対し、海洋を独立細格子 `ocean_glevel = 7`（約 28 km, `ocean_nz = 36` 層, 表層 15 m〜5500 m）で保存結合する（`earth2014_stride = 1` でフル 5 分解像度の海底地形・海峡を反映）。
  - 雷（不確実性が大きいためオフ）や炭素・窒素・海洋 BGC・エアロゾル・ダストはオフにし、物理力学・放射・予報オゾン・陸面生物物理に計算資源を集中する。なお `o3_mode = "prognostic"` は Chapman 光化学・$\mathrm{NO}_x/\mathrm{HO}_x/\mathrm{PSC}$ 破壊・Brewer–Dobson 3D 移流輸送を単独で閉じるため、他物質循環オフでも現実的な成層圏・対流圏界面オゾン分布が創発する。
  - **段階的運用**：1 年積分（`years = 1`, `restart_monthly = true`）ずつ投入し、毎年の放射収支・ジェット緯度・SST 前線・海氷を確認しながら調整・継続する運用に適する。
  - **軽量バリアント**：海洋解像度だけ `ocean_glevel = 6`（約 55 km）, `ocean_nz = 32` に 1 段落とすと、海洋計算コストが約 $1/6$ に下がり全体が約 1.5〜1.7 倍高速化する。

```toml
[grid]
glevel = 6
nz = 56
z_top = 65000.0
z_sponge_base = 52000.0
crm_nx = 8
crm_ny = 1
crm_dx = 4000.0
dt_host = 600.0
n_host_dyn_substeps = 2
n_crm_dyn_substeps = 10
rad_stride = 6
crm_col_chunk = 49152
rad_col_chunk = 32768

[forcing]
rad_scheme = "rrtmgp"             # 公式 HITRAN / MT_CKD 4.1 240 g-pt (128 LW + 112 SW)
o3_mode = "prognostic"            # 自発的 3D オゾン光化学＋Brewer-Dobson 輸送
o3_lw_coupling = true
enable_nonoro_gwd = true
use_earth2014 = true
earth2014_stride = 1              # Glevel-7 (28 km) 海岸線・海峡用のフル 5 分解像度
enable_superparam = true
microphysics_scheme = "two_moment"
re_liq_um = 10.0
re_ice_um = 48.0
cloud_sw_inhomog = 0.82

ocean_mode = "ogcm_3d"
ocean_glevel = 7                  # 軽量化する場合は 6 (55 km), ocean_nz = 32
ocean_nz = 36                     # 表層 15 m から 5500 m へ幾何ストレッチ
h_ml_ocean = 15.0
enable_seaice_drift = true
enable_seaice_evp_itd = true
enable_ogcm_fct_zstar = true
enable_ogcm_scale_aware_gm = true
enable_ogcm_submeso = true
enable_ogcm_tidal_mixing = true
enable_current_rel_wind = true
enable_river_routing = true

# 雷・BGC・エアロゾル・ダストはオフ（P-model・LAI・常緑/落葉・樹高・クランピング・葉角はオン）
enable_lightning = false
enable_dust = false
enable_natural_aerosols = false
enable_aerosol_rad_forcing = false
enable_snow_bc_darkening = false
enable_land_carbon = false
enable_land_nitrogen = false
enable_fire_veg_feedback = false
enable_ocean_bgc = false
enable_bgc_fe_lnox_coupling = false
enable_bvoc_soa = false
enable_prognostic_ch4_n2o = false
enable_silicate_weathering = false
enable_dynamic_lakes = false

[output]
years = 1
restart_interval_years = 1
restart_monthly = true
monthly_mean_include_subgrid_2d = false
snapshots_include_subgrid_2d = false
```

---

## 5. 構成 4：長期結合スピンアップ標準構成（Phase-1 PI-Control）

30〜100 年規模の結合気候スピンアップ、気候ドリフト検証、$4\times\mathrm{CO}_2$ 平衡気候感度 (ECS) 実験の主力構成。A100 1 GPU で約 `22 秒/モデル日`（約 `2.2 時間/年`）で進行し、30 年積分を 48 時間ジョブ 1.5 回分（~66 GPU-h）で完走できる。

- `glevel = 5`, `nz = 44`, `crm_nx = 8, crm_ny = 1`, `dt_host = 720.0`, `rad_stride = 5`
- `rad_scheme = "ckd"`, `o3_mode = "latitude_seasonal"`（または `"prognostic"`）
- `ocean_mode = "ogcm_3d"`, `ocean_glevel = 0`（大気と同 110 km）, `ocean_nz = 18`, `h_ml_ocean = 50.0`, EVP-ITD 海氷・FCT-$z^*$・GM90/サブメソ・潮汐混合・河川ルーティングすべてオン
- ダスト（`enable_dust = true`）＋ 4 種自然エアロゾル（`enable_natural_aerosols = true`）オン、炭素・窒素・海洋 BGC はスピンアップ速度優先で Phase-1 ではオフ（Phase-2 でオン化）。

---

## 6. 構成 5：フル ESM（全地球システム完全結合）構成

大気非静力学・埋め込み 2D CRM・最高精度放射・6 種 2 モーメント雲微物理・3D オゾン・渦許容海洋・EVP-ITD 海氷・波浪・海洋 BGC/OMZ・陸域 C/N/永久凍土/山火事・MAML サブグリッド地形/湿地・マップフリー動的湖沼・全エアロゾル・水同位体・温室効果ガス循環・ケイ酸塩風化・動的氷床まで、AOBA の全コンポーネントを結合する構成。

```toml
[grid]
glevel = 5                        # 高解像度版は glevel = 6, dt_host = 600, n_host_dyn_substeps = 2
nz = 56
z_top = 65000.0
crm_nx = 8
crm_ny = 1
dt_host = 720.0
rad_stride = 5

[forcing]
rad_scheme = "rrtmgp"             # 3D 雲側方散乱も有効にする場合は enable_rad_3d_tica = true
enable_rad_3d_tica = true
microphysics_scheme = "six_class_2m"
o3_mode = "prognostic"
o3_lw_coupling = true
co2_mode = "prognostic"           # 濃度規定なら "constant" または "scenario"
enable_co2_3d_transport = true
enable_prognostic_ch4_n2o = true
enable_silicate_weathering = true

ocean_mode = "ogcm_3d"
ocean_glevel = 6                  # 28 km 海洋にする場合は 7
ocean_nz = 32
h_ml_ocean = 20.0
enable_seaice_drift = true
enable_seaice_evp_itd = true
enable_ocean_bgc = true
enable_ocean_o2_omz = true
enable_wave_coupling = true
enable_current_rel_wind = true

enable_river_routing = true
enable_dynamic_lakes = true       # マップフリー動的湖沼（岩盤＋Priority-Flood＋2層FLake）
lake_init_fill_frac = 0.5
enable_maml_subgrid_topo = true
enable_maml_wetlands_lakes = true
enable_land_carbon = true
enable_land_nitrogen = true
enable_fire_veg_feedback = true
enable_lightning = true
enable_dust = true
enable_natural_aerosols = true
enable_aerosol_rad_forcing = true
enable_snow_bc_darkening = true
enable_bgc_fe_lnox_coupling = true
enable_bvoc_soa = true
enable_water_isotopes = true

[icesheet]
enable_dynamic_icesheet = true
icesheet_ema_years = 5.0
icesheet_accel_factor = 100.0
icesheet_accel_spinup_years = 20.0
```

---

## 7. 構成 6：古気候・氷期・系外惑星構成（マップフリー設計の応用）

- **完新世中期「緑のサハラ」／氷期–間氷期実験**：
  - `enable_milankovitch_orbit = true`, `milankovitch_start_kyr = -6.0`（6 ka）または `-21.0`（LGM）
  - `enable_dynamic_lakes = true`（`lake_init_fill_frac = 0.0` でゼロからメガチャド湖や氷河湖アガシを自律形成）
  - `enable_dynamic_icesheet = true`, `icesheet_accel_factor = 100.0`（氷床の成長・後退と地殻アイソスタシーによる盆地・河川網の再編を追跡）
- **潮汐固定系外惑星・古大陸（例：TRAPPIST-1e / 火星型 / パンゲア）**：
  - `planet_preset = "trappist1e"`（または `"tidally_locked"`, `"mars_like"`, `"snowball_earth"`, `"pangaea"`, `"aquaplanet"`）, 潮汐固定系では `enable_tidal_lock = true`, `use_earth2014 = false`, `rad_scheme = "ckd"` or `"rrtmgp"`, `o3_mode = "prognostic"` or `"rcemip"`。

---

## 8. GPU 資源運用とメモリ調整の指針

1. **1 実行 ＝ 1 GPU 設計**：AOBA は単一 GPU 上でメモリ帯域を飽和させる融合カーネル設計であるため、1 本のジョブに 2 GPU 以上を割り当てても計算は高速化しない。複数 GPU を活用する場合は、異なる設定・アンサンブル・感度実験（例：$1\times\mathrm{CO}_2$ と $4\times\mathrm{CO}_2$、あるいは `G5` 長期ランと `G6+G7` 高解像度ラン）を**独立した 1 GPU ジョブとして同時並列投入**するのが最も高効率である。
2. **VRAM 容量に応じたチャンク自動調整**：既定の `crm_col_chunk = 0` を指定すると、NVIDIA CUDA（A100/H100 では G6 教師群を非分割一括処理）および Apple Silicon MPS の実メモリ容量に応じて最速かつ安全なチャンク幅を自動選択する。メモリ容量が限られる GPU では、`crm_col_chunk = 8192` や `rad_col_chunk = 16384` などの正値で上限を明示指定でき、計算結果を一切変えずにピーク VRAM を抑えられる。
3. **Zarr v3 メッシュキャッシュとユニバーサル異格子リスタート**：`build_scvt_mesh` は `glevel >= 4` の SCVT 格子と Earth2014 境界データを `~/aoba_outputs/_mesh_cache/`（`AOBA_OUTPUT_DIR/_mesh_cache/`）に CF/UGRID 準拠の Zarr v3 ストアとして自動キャッシュするため、2 回目以降の G6+G7 起動は **1 秒台** で完了する。また `scripts/run_aoba.py` のリスタート読込は `(glevel, nz, z_top, crm_nx/ny, ocean_glevel, ocean_nz)` の任意変更に対応しており、海陸・湿潤セル対応の球面 `cKDTree` 補間と静水圧成層圏・中間圏延長（例：`z_top = 48 km / 44 層` から `90 km / 64 層` への継続や、G4/G5 スピンアップから G6/G7 への引き継ぎ）を自動で実行する。クロージャ更新後に生徒重みを初期化してクリーンに再ウォームアップする場合は `--reset-ossp` フラグを併用できる。
4. **オンライン自己蒸留 2D/3D CRM・教師専用 `SparseCRMPool` ＆ ペア ICA 放射加速（`enable_crm_self_distill`, `enable_rad_self_distill`）**：`[forcing]` で `enable_crm_self_distill = true` を有効化すると、空間層化ローテーション班と 2 ヘッドアンサンブル不確実性上位列の計 `1 / crm_distill_stride`（V3 `AG6z64` 既定 `1/5121`）のみ本物 CRM を連続実行し、残りの列を厳密保存則レイヤー（水質量・湿潤エンタルピー・水平運動量を代数的に厳密保存）・2D/3D 地表面不均一性クラスタ記述子・FiLM 変調付き周期 2D 空間配置ヘッド（`SubgridSpatialHead`）・教師あり対流コールドプール結合を備えた学生ネットワーク（`CRMSelfDistillNet`）で推論しつつ、GPU 常駐デュアルゾーンリプレイバッファから毎ステップ自己蒸留する。`enable_rad_self_distill = true` はサブカラム単位の ICA 放射自己蒸留（`RadSelfDistillNet`）を同期させ、TOA–大気–地表面の厳密放射エネルギー保存を保持する。3D CRM 疎タイル構成では教師専用 `SparseCRMPool` が稼働教師列のみに 3D 力学・3D-TICA 配列を確保する。全 **252 本の単一ソース融合 Metal/CUDA カーネル**（全 25 セクション・447 パラメータ／延べ 448 エントリ）、Super-Block CUDA Graph 自動記録・再生、`enable_fp16_fast_dynamics = true`（FP16 音波サブステップ）、`chem_fct_stride = 2`、非同期 OSSP 教師ストリーム（`enable_async_teacher_crm = true`, `async_teacher_stride = 2`）、および保存的非同期海洋結合（`ocean_stride = 6`）により、V3 標準 `AG6z64 + OG7z64` `24×24` 構成（`enable_water_isotopes = true`）は単一 NVIDIA A100 上で **`16.1 SYPD`**（`122.4 ms/step`, `stride = 5121`）〜 **`21.0 SYPD`**（`94.0 ms/step`, `stride = 10241`）、Apple M4 Pro 上で **`2.75 SYPD`**（`718.7 ms/step`）〜 **`4.30 SYPD`**（`459.0 ms/step`）で動作する。
5. **出力容量の最適化**：高解像度実験で Zarr 出力を抑えたい場合は `monthly_mean_include_subgrid_2d = false`, `snapshots_include_subgrid_2d = false` とし、日次診断・月次 2D/3D 平均・月次リスタート（`restart_monthly = true`）を有効にして 1 年単位で安全にリレー実行する。

---

## 9. HESM（`[socioecon]`）および保存的安定水同位体（`[water_isotopes]`）

### 9.1 内生社会経済・近視眼ローカル Gemma 統治（`[socioecon]`）

全支配方程式・29 編の文献対応表・撤回済み成長率回帰を排除した設計根拠は [docs/formulation_hesm_ja.md](docs/formulation_hesm_ja.md)（[English](docs/formulation_hesm.md)）に記載している。`enable_socioecon = true` を設定すると、地形・環境収容力重み付き球面 $k$-means 法で連続 $K$ カ国を分割し、毎年の国内政策更新と 4 年毎の 2 ラウンド COP 交渉を実行する：

```toml
[socioecon]
enable_socioecon = false
socioecon_n_nations = 12             # 連続国家数 K（1-32）
socioecon_init_mode = "historical_1850" # または "emergent_niche"
governance_mode = "heuristic"        # または "local_gemma"（uv sync で外部 API 不要の unsloth/gemma-3-1b-it 動作）
domestic_period_yr = 1               # 国内政策・支持率更新周期（年）
cop_period_yr = 4                    # 2 ラウンド COP サミット周期（年）
power_weights = [0.5, 0.35, 0.15]    # 交渉発言力 W_b の重み（人口, GDP, エネルギー）
socioecon_recluster_period_yr = 0    # 0 = 初期国境固定, >0 = 再クラスタ周期（年）
gemma_model_path = ""                # 空文字列でローカル HF キャッシュ / unsloth/gemma-3-1b-it GGUF を自動解決
gemma_seed = 42                      # 決定論推論用固定シード
```

### 9.2 ホスト水循環厳密結合・安定水同位体（`[water_isotopes]`）

V3 で既定有効化（`enable_water_isotopes = true`）された保存的 $\mathrm{H}_2^{18}\mathrm{O}$・$\mathrm{HDO}$ 輸送・分別は、以下の 6 個の同位体分別・分子拡散パラメータで制御される：

```toml
[water_isotopes]
k_kin_18o_smooth = 0.006             # 滑面海上蒸発の動的同位体分別係数（18O）
k_kin_hdo = 0.00528                  # 海上蒸発の動的同位体分別係数（HDO）
u10_rough_switch_ms = 7.0            # 滑面–粗面遷移 10 m 風速閾値（m/s）
k_kin_18o_soil = 0.012               # 裸地土壌蒸発の動的分別係数（18O）
diff_ratio_18o = 1.0285              # 分子拡散係数比 D(H2O)/D(H2^18O)
diff_ratio_hdo = 1.0251              # 分子拡散係数比 D(H2O)/D(HDO)
```
