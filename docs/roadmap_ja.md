# AOBA 開発ロードマップ

> **言語 (Language)**: [English (roadmap.md)](roadmap.md) | 日本語

本ドキュメントは、**AOBA**（**A**b initio **O**cean–**B**iosphere–**A**tmosphere Human–Earth System Model）の `v3.2.0` 以降における現行開発ロードマップを定義します。すでに実装・検証を完了した旧マイルストーンや現在の研究焦点から外れる項目を整理し、収集・精査した **62 編の原著論文**に基づいて AOBA を**「微生物ループ・菌根共生から高次動物・都市キャノピー・水資源・国際サプライチェーン・資源外交までを一貫閉包する個人用仮想地球実験室（Personal HESM Laboratory）」**へ拡張する段階的実装計画に焦点を絞っています。

### `v3.2.0` 到達済みベースライン（実装完了項目）

旧ロードマップに記載されていた本番 `AG6z64 + OG7z64` 結合調整、`SoilGrids` 5 層土壌テクスチャと木部キャビテーション水力生理、2-GPU 非同期大気–海洋分割による `AG8 + OG9` 渦解像結合、および 2 層ハイブリッド Human–Earth System Model（`HESM`）基盤はいずれも **`v3.2.0` で実装・検証済み**です（数理仕様と実測性能は [docs/formulation_ja.md](formulation_ja.md)、[docs/formulation_hesm_ja.md](formulation_hesm_ja.md)、[docs/performance_ja.md](performance_ja.md) を参照）：
- **物理・生物地球化学 ESM コア**: 90 km 中間圏対応の統一 SCVT Helmholtz A–C 非静力学大気（標準 `AG6z64`）＋埋め込み `24 × 24` / `40 × 40`（`1.25 km`）3D CRM と事前学習不要のオンライン自己蒸留 `OSSP`、252 個の単一ソース融合 Metal/CUDA カーネル（単一 NVIDIA A100-40GB で **`16.1〜21.0 SYPD`**、Apple M4 Pro 48 GB で **`2.75〜4.30 SYPD`**）、`RRTMGP + 3D-TICA`、6 クラス 2 モーメント微物理＋陽的 3D 雷放電、予報 3D $\mathrm{O}_3$/$\mathrm{NO}_x$、独立 64 層 $z^*$ FCT `OG7z64` B–C 海洋、EVP-ITD 海氷、動的 SIA 氷床、`FlexPFT` 海洋 BGC（`Fe`・$\mathrm{O}_2$/OMZ・`MOCSY` 炭酸系）、PFT マップ不要の `EEO` 陸域生物圏（Darcy パイプ樹高・木部水力枯死・5 層 `SoilGrids`・陸域 C/N/`SPITFIRE` 火災・4 タイル `MAML` 地形/湖沼・Priority-Flood ボロノイ河川）、自然/人為質量エアロゾル、ダスト、保存型水同位体、および CMIP7 Zarr v3 出力。
- **2 層 `HESM v3.2.0` 社会経済・政治意思決定コア（`src/aoba/socioecon.py`, `src/aoba/llm_governance.py`）**: 保存則厳密な PyTorch 社会経済テンソルコア（地図不要な球面測地障壁 $k$-means 連続国家分割［標準 `K = 12`］、3 コホート人口動態・重力移住、撤回論文の成長率外挿を排除した非撤回 4 経路気候損害、Wright 学習曲線と有限化石埋蔵量を備える 6 電源グリッド、KKT 有界単体射影 $\Pi_{\mathcal{U}}$）と、事前知識汚染を排除したローカル量子化 `Gemma 4` 国家内閣ボット（9 種の読み取り専用 `ESM_OBSERVATORY_TOOLS`、年次国内政策・支持率政権交代 $V_b < 0.42$、および非対称交渉力 $W_b(t)$ に基づくオンデマンド多国間 `CBAM` / `SAI` サミット）。

---

## 1. 共通アーキテクチャ不変条件と 4 段階実装スケジュール（テーマ A〜H）

`v3.2.0` 基盤の上に、陸海の微生物生態系・高次動物群集・棚氷海洋空洞・モーダルエアロゾル・MAML 都市キャノピーと内生都市化・人間水資源・二国間貿易/重要鉱物外交を閉包する **8 系統の次世代拡張（テーマ A〜H）**を実装します。すべての拡張は以下の 4 つの設計不変条件を厳守します。

1. **機能フラグによるビット完全後方互換性**: すべての新規過程は独立した `[aoba]` TOML フラグ（検証完了までデフォルト `false`）でゲートし、無効化時は現行 `v3.2.0` の物理 ESM・HESM 軌道と機械精度でビット一致を維持します。
2. **多元素・水・エネルギーの機械精度閉包**: すべての生物・水文・都市熱収支・経済フラックスにおいて炭素（$\mathrm{C}$）・窒素（$\mathrm{N}$）・リン（$\mathrm{P}$、`enable_land_phosphorus = true` 時）・溶存酸素（$\mathrm{O}_2$）・アルカリ度（$\mathrm{Alk}$）・淡水質量（$\mathrm{H}_2\mathrm{O}$）・エンタルピー（人為排熱 $Q_F$ を含む）を GPU `float32` Kahan 補償加算器（`*_comp`）と `CPU float64` 監査縮約（MPS 上では `.detach().cpu().to(torch.float64)` の 2 段階転送）で厳密保存します。
3. **地図不要な第一原理創発（Map-Free Emergence）**: 内生モードでは固定の種分布図・PFT 境界図・都市ポリゴン・国境シェープファイルを一切導入せず、微生物機能群、`AM`/`ECM` 菌根森林境界、浮魚/底魚サイズスペクトル、野生草食獣密度、沖積低地の都市集積、および沿岸から測地距離 `200 海里` の排他的経済水域（`EEZ`）を気候・基質化学量論・水深・SCVT 幾何から自律創発させます。
4. **下部基質からのボトムアップ実装順序（Phase I → IV）**: 高次消費者・都市キャノピーフィードバック・資源採取・国際交渉は下層の栄養塩・微生物・水文・地表面フラックスに依存するため、以下の 4 段階で順次実装・検証します。

| 実装段階 | 対象テーマ | 対象モジュール (`src/aoba/`) | 主な新規予報状態テンソル | 推定計算負荷増 (`AG6+OG7`) |
|---|---|---|---|---:|
| **Phase I**<br>*(微生物・栄養塩化学量論基盤)* | **テーマ G**（海洋 DOM・微生物）<br>**テーマ F**（土壌微生物・菌根菌）<br>**テーマ E.1**（陸域 `C–N–P` 循環） | `ocean_bgc.py`<br>`land_carbon.py`<br>`biosphere.py` | `doc_sl`, `don_sl`, `dop_sl`, `doc_sr`, `don_sr`, `nh4`, `no2`, `b_het_l`, `b_het_sl`, `b_aoa`, `b_nob` (`(N_o, N_z)`); `c/n_mic_r`, `c/n_mic_k`, `c/n_som_p/c/a`, `f_ecm`, `p_leaf/wood/root`, `p_sol/lab/sec/occ` (`(N_c,)`) | `+5〜8%` *(海洋 3D FCT 移流)* |
| **Phase II**<br>*(高次動物・棚氷氷山・モーダルエアロゾル・MAML 都市物理)* | **テーマ A-eco**（魚類・糞粒輸出）<br>**テーマ B-wild**（野生動物–火災）<br>**テーマ E.2**（`PICO` 棚氷・氷山）<br>**テーマ E.3**（`MAM4` 4モード）<br>**テーマ H-phys / H-bc**（MAML 都市キャノピー・境界条件モード） | `marine_fish.py` *(新規)*<br>`terrestrial_fauna.py` *(新規)*<br>`icesheet.py`, `icebergs.py` *(新規)*<br>`aerosols.py`, `microphysics.py`<br>`maml_land_subgrid.py`, `lulcc_forcing.py`, `surface.py`, `turbulence.py` | `fish_spec` (`(N_o, 3, N_m)`), `benthic_det` (`(N_o,)`); `fauna_mass`, `fauna_fat` (`(N_c, 4)`); `berg_mass_10` (`(N_o, 10)`); 4モード `num_m`, `q_spec_m` (`(N_c, N_z, 4)`); `f_urban_cell`, `f_urban_prev`, `c_bldg_wood`, `w_urb_puddle` (`(N_c,)`), 疎タイル `t_roof/wall/road` (`(N_urb,)`) | `+9.5〜14%` *(大気 3D 4モード FCT ＋ 疎都市 `<1.1%`)* |
| **Phase III**<br>*(内生都市化・資源採取・畜産・水資源・国際貿易コア)* | **テーマ A-econ**（漁獲船団動態）<br>**テーマ B-live**（畜産・$\mathrm{CH}_4$）<br>**テーマ C**（深層地下水・ダム）<br>**テーマ D**（重力貿易・重要鉱物）<br>**テーマ H-econ**（HESM 内生都市化・排熱 $Q_F$・都市湿球熱波/水害） | `marine_fish.py`, `socioecon.py`<br>`trace_gas_cycle.py`<br>`river_routing.py`, `surface.py` | `fish_effort` (`(N_o, 3)`); `livestock_rum`, `livestock_mono` (`(N_c,)`); `w_gw_ren`, `w_gw_nonren`, `res_storage` (`(N_c,)`); `trade_share_ks` (`(4, K, K)`), `mineral_res/stock` (`(K, 5)`); `f_urban_target`, `q_anthro_cell`, `twb_urban_max` (`(N_c,)`) | `< 1.7%` *(2D / $\mathcal{O}(K^2)$ 演算)* |
| **Phase IV**<br>*(多国間資源/都市政策と OSSP 追従)* | **テーマ A, B, C, D, H** の第 2 層 `Gemma 4` 接続 ＋ `OSSP` オンライン蒸留追従検証 | `llm_governance.py`<br>`crm_self_distill.py`<br>`cmip7_diag.py` | `NationalPolicyLevers` 拡張（+11 政策レバー）＋ `ESM_OBSERVATORY_TOOLS` 拡張（+6 監視ツール） | `~0%` *(年次/サミット周期)* |

---

## 2. Phase I — 微生物ループと栄養塩化学量論基盤（テーマ G・F・E.1）

### 2.1 テーマ G — 海洋微生物ループ拡張：非 Redfield DOM 沈み込み輸出・従属栄養原核生物・2 段階硝化古細菌（`src/aoba/ocean_bgc.py`）

#### 文献吟味と構造的動機
現行 `OceanBGCState` は非沈降性の滲出・捕食漏出有機物を即座に無機栄養塩へ戻し、硝化を単段階の暗黙速度で扱っています。原著 6 編（＋`PISCES-v2`）の精査から以下の 3 機構を導入します。
1. **非 Redfield 溶存有機物（DOM）の沈み込み炭素輸出**: 海洋 DOM は `~662 PgC`（全海洋生物バイオマスの 200 倍超；Hansell, 2013）を保持し、半易分解性（`SLDOM`, $\tau \approx 0.5\text{--}1.5\text{ 年}$）および半難分解性（`SRDOM`, $\tau \approx 15\text{--}20\text{ 年}$）画分の移流・沈み込み輸出は `100 m` 以深への全有機炭素輸出の **`~20〜25%`** を担います（Letscher et al., 2015）。微生物酵素分解と有光層光分解では $\mathrm{DOP} \to \mathrm{DON} \to \mathrm{DOC}$ の順で栄養塩が優先開裂（$\tau_{\mathrm{DOP}} < \tau_{\mathrm{DON}} < \tau_{\mathrm{DOC}}$；Letscher & Moore, 2015）するため、表層窒素を奪わずに炭素過剰 DOM を中深層へ輸送できるよう `DOC` と `DON`（`DOP`）を独立トレーサ化します。
2. **「遅い富栄養菌（Slow Copiotrophs）」による表層 DOC 蓄積の生態学的統御**: Zakem et al. (2025, *Science*) は太平洋観測断面（`P16N/S`）と形質モデルの統合により、表層では強い微小動物プランクトン捕食圧のために難分解 DOC 消費菌が競争排除され、捕食圧が下がる中深層で初めて**「遅い富栄養菌（`SAR324`・`SAR202` 相当）」**が `SLDOC`/`SRDOC` を分解すること（表層は `SAR11` 貧栄養型から高緯度 `Flavobacteriales` 富栄養型へ遷移）を実証しました。
3. **2 段階硝化（`AOA`/`NOB`）と亜表層亜硝酸極大（`PNM`）・$\mathrm{N}_2\mathrm{O}$**: 無機態窒素を $\mathrm{NH}_4^+$, $\mathrm{NO}_2^-$, $\mathrm{NO}_3^-$ に分離し、アンモニア酸化古細菌（`AOA`: $\mathrm{NH}_4^+ \to \mathrm{NO}_2^-$）と亜硝酸酸化細菌（`NOB`: $\mathrm{NO}_2^- \to \mathrm{NO}_3^-$）の最低維持濃度 $R^*_{ij} = K_{ij} L_i / (y_{ij} V^{\max}_{ij} - L_i)$ と光・鉄制約を陽に解くことで、有光層下端の亜硝酸極大（`PNM`: `10–1000 nmol L⁻¹`；Zakem et al., 2018）と貧酸素境界の $\mathrm{N}_2\mathrm{O}$ 収率（Azam et al., 1983; Aumont et al., 2015）を機構的に閉じます。

#### 実装仕様
- **新規 3D FCT 予報テンソル（`(N_o, N_z)` ＋ Kahan `*_comp`）**: `nh4`, `no2`、非 Redfield `doc_sl`, `don_sl`（`dop_sl`）, `doc_sr`, `don_sr`（数万年寿命の超難分解性 `RDOC ~ 40 µmol C kg⁻¹` はスピンアップ破綻を防ぐため診断分離；Hansell, 2013）、および 4 原核生物機能群（表層易分解 DOM 消費群 $B_{\mathrm{het,L}}$、表層捕食排除を受ける中深層 `SLDOM`/`SRDOM` 消費群 $B_{\mathrm{het,SL}}$、硝化群 $B_{\mathrm{AOA}}, B_{\mathrm{NOB}}$；オフライン高速スピンアップ用の準定常サブステップ切替付き）を導入します。
- **反応閉包**: 短波 PAR 比例の UV 光ブリーチング（`Letscher et al., 2015`）と温度依存の細菌成長効率 $\mathrm{BGE}(T) = \mathrm{BGE}_0 / [1 + \gamma_B \exp(E_r/k_B T_0 - E_r/k_B T)]$ により菌体（$\mathrm{C:N}_B \approx 5.5$）と `o2` 消費呼吸 `dic` を分配し、全窒素変換に伴うアルカリ度変化（$\Delta\mathrm{Alk} = +\Delta\mathrm{NH}_4^+ - \Delta\mathrm{NO}_2^- - \Delta\mathrm{NO}_3^-$）と `TraceGasCycleState.n2o_emis_ocean_tgn_yr` への `AOA` $\mathrm{N}_2\mathrm{O}$ フラックスを厳密閉包します。

---

### 2.2 テーマ F — 形質ベース陽的土壌微生物群集（`MIMICS-CN`）と PFT 不要の自律 `AM`/`ECM` 菌根栄養経済（`FUN 2.0`）（`src/aoba/land_carbon.py`, `biosphere.py`）

#### 文献吟味と EEO 陸面モデルとの融合
現行 `LandCarbonState` の 1 次線形分解（`c_lit_fast`, `c_lit_slow`, `c_soil`）を、原著 8 編の統合により AOBA の PFT 不要 EEO 設計と完全整合する地下微生物–鉱物–菌根共生コアへ刷新します。
1. **ネクロマス鉱物安定化（`MEMS`）と $r/K$ 化学量論恒常性（`MIMICS-CN`）**: 易分解リターが高 `CUE` 微生物ネクロマスを経て粘土鉱物結合有機物（`MAOM`）を形成する経路（Cotrufo et al., 2013）を、`MIMICS-CN v1.0`（Wieder et al., 2014, 2015; Kyker-Snowman et al., 2020）の細菌型富栄養群（$\mathrm{MIC}_r$, $\mathrm{C:N}_r = 6$）と真菌型貧栄養群（$\mathrm{MIC}_K$, $\mathrm{C:N}_K = 10$）、逆 Michaelis–Menten 動力学、非減衰振動を防ぐ密度依存死亡（$\tau_{\mathrm{mic}} \propto \mathrm{MIC}^{\beta}$）、$\mathrm{NUE} = 0.85$、およびオーバーフロー呼吸で定式化します。
2. **高 $\mathrm{CO}_2$ 根圏プライミングと `SoilGrids` 粘土保護（`CORPSE`）**: 根滲出物増加による非保護 SOM 分解促進（土壌炭素増加を最大 `40〜50%` 相殺）とネクロマス `MAOM` 蓄積の競合（Sulman et al., 2014）を、実装済みの 5 層 `SurfaceState.soil_clay` / `soil_sand` に直結して外部データ追加なしで閉包します。
3. **自律 `AM`/`ECM` 菌根栄養経済（`MANE` & `FUN 2.0`）**: NPP の `5〜20%` を消費し植物 N の最大 `50%` を供給する菌根共生（Phillips et al., 2013; Brzostek et al., 2014）について、無機 N 循環型のアーバスキュラー菌根（`AM`）と難分解有機態 N を酵素採掘する外生菌根（`ECM`）の気候決定分岐（Steidinger et al., 2019）を `FUN 2.0` の並列抵抗回路で自律創発させます。

#### 実装仕様
- **`LandCarbonState` プール拡張（`(N_c,)` ＋ Kahan `*_comp`）**: `LIT_m`, `LIT_s`, `MIC_r`, `MIC_K`、粘土保護 `SOM_p`（`MAOM`）、化学難分解 `SOM_c`、非保護 `SOM_a` の C・N 対プールを実装し、`n_min` 無機化/不動化とオーバーフロー `rh_kgc_m2s` を閉じます。
- **`biosphere.py` の PFT 不要 `FUN 2.0` 並列抵抗配分**: 局所 `ECM` 優占率 $f_{\mathrm{ECM}} \in [0, 1]$（`BiosphereState.f_ecm`）を予報し、単位 N 獲得炭素コスト $\mathcal{C}_{\mathrm{acq}}$（Brzostek et al., 2014）を 5 経路並列抵抗で計算します：
  $$\frac{1}{\mathcal{C}_{\mathrm{acq}}} = \frac{1 - f_{\mathrm{ECM}}}{R_{\mathrm{AM}}(N_{\mathrm{min}})} + \frac{f_{\mathrm{ECM}}}{R_{\mathrm{ECM}}(N_{\mathrm{SOM}_c}, N_{\mathrm{min}})} + \frac{1}{R_{\mathrm{root}}(N_{\mathrm{min}}, C_{\mathrm{root}})} + \frac{1}{R_{\mathrm{resorb}}(N_{\mathrm{leaf}})} + \frac{1}{R_{\mathrm{BNF}}(T_{\mathrm{soil}})}$$
  獲得支出 $\Delta C_{\mathrm{myc}} = \mathcal{C}_{\mathrm{acq}} F_{\mathrm{N,uptake}}$ を `npp_kgc_m2s` から根圏滲出プライミングへ供給しつつ、`ECM` 採掘で `SOM_c` から直接有機態 N を獲得し、$-\partial \mathcal{C}_{\mathrm{acq}} / \partial f_{\mathrm{ECM}}$ に沿う適応（$\tau_{\mathrm{sym}} \approx 5\text{ 年}$）により全球 `AM`–`ECM` 森林境界を第一原理創発させます。

---

### 2.3 テーマ E.1 — 熱帯林を制約する陸域リン（`C–N–P`）循環と葉内 N:P 共制限（`src/aoba/land_carbon.py`, `biosphere.py`）

- **文献根拠と実装（`Wang et al., 2010`; `Yang et al., 2014`）**: 強風化熱帯土壌での $\mathrm{CO}_2$ 肥沃化を律速するリン循環を `CASA-CNP` / `CLM-CNP` に準拠して導入します。植物組織 `p_leaf/wood/root`、有機態 P、および 4 無機地球化学プール（`p_lab` と高速 Langmuir 平衡 $P_{\mathrm{lab}} = S_{\max}(\text{clay})\,P_{\mathrm{sol}} / (K_s + P_{\mathrm{sol}})$ にある `p_sol`、二次鉱物 `p_sec`、閉塞態 `p_occ`、`planetary_geochem.py` 風化＋ダスト P 沈着）を追加し、高 $\mathrm{CO}_2$ 応答の鍵となる**ホスファターゼ生化学的無機化**と**二次鉱物 P 脱着**（Yang et al., 2014）を `FUN 2.0` に統合するとともに、葉内 N:P 比で EEO 電子伝達容量比 $J_{\max,25} / V_{c\max,25}$ を拘束します。

---

## 3. Phase II — 高次動物生態系・棚氷海洋空洞・モーダルエアロゾル・MAML 都市キャノピー物理（テーマ A-eco・B-wild・E.2・E.3・H-phys・H-bc）

### 3.1 テーマ A（生態系・生物ポンプコア）— `BOATSv2 × FEISTY` 魚類サイズスペクトル・代謝酸素指数 $\Phi$・高速沈降魚類糞粒（`src/aoba/marine_fish.py`, `ocean_bgc.py`）

- **浮魚・底魚 3 スペクトル統合（`Carozza et al., 2016, 2017`; `Petrik et al., 2019, 2020`; `Guiet et al., 2024`）**: 新規モジュール `src/aoba/marine_fish.py` において、3 機能群 $k \in \{\text{小型浮魚}, \text{大型浮魚}, \text{底魚}\}$（体重 $10\text{ g}\text{--}100\text{ kg}$、対数 $N_m = 25$ ビン）の McKendrick–von Foerster 連続サイズスペクトル方程式を解きます：
  $$\frac{\partial f_k}{\partial t} = -\frac{\partial (\gamma_k f_k)}{\partial m} + \frac{\gamma_k f_k}{m} - \Lambda_k f_k - h_k(m, t)$$
  `FEISTY`（Petrik et al., 2019, 2020）および `BOATSv2`（Guiet et al., 2024）に従い、浮魚 2 群は有光層プランクトン生産（`fe_sfc` 鉄制限補正付き）から、底魚群は海底到達 `det_c`/`det_n` が養う 2D ベントス $B_{\mathrm{benth}}$ から駆動し、LME モンテカルロ制約（$b \approx 0.65$, $\alpha \approx 0.15$, $\beta \approx 5000$、および自然死亡の温度感度が成長を上回る非対称活性化エネルギー $\omega_{a,\lambda} \approx 0.47\text{ eV} > \omega_{a,A} \approx 0.41\text{ eV}$；Carozza et al., 2017）を採用します。
- **代謝酸素生息域制約と魚類糞粒ポンプ（`Deutsch et al., 2015`; `Bianchi et al., 2021`）**: 3D `OceanBGCState.o2` 分圧と水温から代謝指数 $\Phi = A_o m^{-\epsilon} p\mathrm{O}_2 / \exp(-E_o / k_B T)$ を算出して温暖化＋`OMZ` 拡大による生息域圧縮を反映し、非同化摂餌分を全海洋炭素輸出の `~10%` を担う高速沈降魚類糞粒（$w_{\mathrm{pellet}} \approx 200\text{ m d}^{-1}$；Bianchi et al., 2021）として深層デトリタスへ結合します。

---

### 3.2 テーマ B（野生動物コア）— オイラー決定論アロメトリー動物機能群と草食獣–`SPITFIRE` 火災競合（`src/aoba/terrestrial_fauna.py`, `land_carbon.py`）

- **決定論 GPU 機能群設計（`Harfoot et al., 2014`; `Brown et al., 2004`; `Pachzelt et al., 2013, 2015`）**: CUDA Graph 決定論を崩す確率的エージェント追跡を避け、代謝理論 $M^{3/4} e^{-E/k_B T}$（Brown et al., 2004）と Illius–O'Connor 脂肪デポ消化生理（Pachzelt et al., 2013, 2015）を統合した 4 機能群（恒温草食獣・恒温葉食獣・恒温肉食獣・変温消費者）の構造バイオマス $B_g$ と脂肪デポ $F_g$（`(N_c, 4)`）を `f_nat_cell` 上で予報し、乾季餓死/繁殖・Holling II 型肉食捕食・隣接 SCVT 拡散移動を閉じます。
- **草食獣 vs. 火災の消費者競合（`Archibald & Hempson, 2016`; `Pachzelt et al., 2015`）**: 草本葉・新鮮リター採食が `SPITFIRE` 燃料負荷（`fire_accum`）を直接削減することで、乾燥肥沃サバンナの草食獣優占と湿潤貧栄養サバンナの火災優占のレジーム分化を再現し、排泄物・死骸を化学量論通りに土壌 C/N へ還元します。

---

### 3.3 テーマ E.2・E.3 — `PICO` 棚氷空洞＋10 階級氷山漂流と `MAM4` 4 モードエアロゾル微物理

- **`PICO` 棚氷底面融解と動的氷山（`Reese et al., 2018`; `Martin & Adcroft, 2010`; `src/aoba/icesheet.py`, `icebergs.py`, `ocean_ogcm.py`）**: 3D 格子再構築不要な 5 ボックス浮力オーバーターニング `PICO`（流量 $q = C(\rho_{\star} - \rho_1)$、圧力依存氷点 $T_f(S_k, p_k)$；Reese et al., 2018）により寒冷棚氷の再凍結（`~0.1 m yr⁻¹`）から温暖 `CDW` 貫入域の強融解（`~16 m yr⁻¹`）までを再現し、カービング氷を 10 質量階級の動的漂流氷山（海流・風・海氷・波浪抗力、底面乱流融解 $M_b$・側面浮力対流 $M_v$・波浪侵食 $M_e$；Martin & Adcroft, 2010）として `OceanOGCMState` の熱・淡水収支へ結合します。
- **4 モード 2 モーメント `MAM4`（`Liu et al., 2012, 2016`; `src/aoba/aerosols.py`, `microphysics.py`）**: 蓄積・Aitken・粗大・疎水性一次炭素（`BC`/`POA`）の 4 対数正規モードで数濃度 $N_m$ と化学種質量 $q_{m,s}$ を予報し、$\mathrm{H}_2\mathrm{SO}_4$ 核形成・凝縮・凝集、**硫酸換算 8 単分子層被覆**による一次炭素モードから親水性蓄積モードへのエージング遷移（Liu et al., 2016）、Köhler CCN 活性化、硫酸被覆ダスト `INP`、および雪氷面 `bc_snow`/`dust_snow` 沈着を統合します。

---

### 3.4 テーマ H（物理 MAML サブグリッド・境界条件コア）— 耕作地準拠の 5 成分 MAML 都市キャノピー・`LUH2`/`LCZ` 境界強制・単体 `plane-AOBA` 領域都市実験（`src/aoba/maml_land_subgrid.py`, `lulcc_forcing.py`, `surface.py`, `turbulence.py`, `land_carbon.py`, `river_routing.py`, `crm.py`）

- **耕作地（`f_crop`）準拠の 5 成分土地単体と低標高 Rank-1 優先サブタイル配分（`Lin et al., 2023`; `Lawrence et al., 2019`）**:
  - `enable_maml_urban` フラグ下で `project_maml_land_simplex_np` を 4 成分から 5 成分単体（$f_{\mathrm{urban}} + f_{\mathrm{crop}} + f_{\mathrm{pasture}} + f_{\mathrm{nat}} + f_{\mathrm{lake}} = 1$）へ拡張します。既存の灌漑・天水耕作地と同じ低標高側（Rank 1：沖積平野・河口三角州・盆地底）からの決定論的 water-filling 累積区間分割を `Wetland` $\to$ **`Urban`** $\to$ `Irrigated Crop` $\to$ `Rainfed Crop` $\to$ `Pasture` $\to$ `Natural EEO` の順に一般化し、**遷移境界の混在サブタイルを高々 1 個に抑える不変条件**を維持したまま内部の都市サブタイルを純粋都市（$f_{\mathrm{urb},m} = 1$）として分離します。
  - 周期境界を持つ埋め込み 3D CRM（`24 × 24` / `40 × 40`、`1.25 km`）上で都市ヒートアイランド上昇流プルームが境界分断されないよう、`crm_sfc_tiles` において都市タイルを CRM ドメイン中心へ同心円状に集約配置し、セル平均人為排熱 $Q_{F,i}$（Flanner, 2009）および `MAM4` 第 4 モード都市一次炭素排出を濃縮重み $w_{\mathrm{urb},m} = f_{\mathrm{urb},m} / \max(f_{\mathrm{urban},i}, 10^{-6})$ によって都市サブタイル直上カラムへ局所注入します。
- **2 段階キャノピー熱収支（連続形質混合 / 疎タイル 3 面 `SLUCM–BEM`）・ブラフボディ熱粗度・不浸透流出・木造建築炭素シンク（`Masson, 2000`; `Kusaka et al., 2001`; `Macdonald et al., 1998`; `Kanda et al., 2007`; `De Ridder, 2010`; `Salamanca et al., 2010`; `Oleson & Feddema, 2020`; `Churkina et al., 2020`）**:
  - *Tier 1（標準・連続キャニオン形質ブレンディング）*: 都市サブタイルを不浸透キャニオン画分 $f_{\mathrm{built},m} = \gamma_{\mathrm{imp}} f_{\mathrm{urb},m}$ と都市緑地画分 $(1-\gamma_{\mathrm{imp}})f_{\mathrm{urb},m}$（既存の EEO 街路樹・公園蒸散がそのまま稼働）に分け、アスペクト比 $H/W$ と天空率 $\psi_{\mathrm{sky}} = \sqrt{1 + (H/W)^2} - H/W$ から多重反射実効短波アルベド $\alpha_{\mathrm{canyon}}$・実効長波射出率 $\varepsilon_{\mathrm{canyon}}$ を解析評価し（Masson, 2000; Kusaka et al., 2001）、5 層 Thomas 地中熱伝導ソルバの熱物性をコンクリート／アスファルト実効値（$\kappa_{\mathrm{urb}}, C_{\mathrm{urb}}$）へ遷移させて夜間蓄熱放出ヒステリシスを再現します。
  - *Tier 2（`urban_canopy_mode = "slucm_bem"`）*: $f_{\mathrm{urb},m} > 0$ のアクティブ都市タイルのみを `torch.index_select` で疎抽出（非都市・海洋セルへの計算負荷ゼロ）し、屋根（`roof`）・壁面（`wall`）・路面（`road`）の 3 面放射・乱流熱収支（Kusaka et al., 2001; Oleson et al., 2013; Oleson & Feddema, 2020）と室温空調ビルエネルギーモデル（`BEM`；Salamanca et al., 2010）を陽に解きます。
  - *形態学的粗度・不浸透水文・木造建築炭素プール*: 建物高 $H_{\mathrm{bld}}$・建蔽率 $\lambda_p$・前面面積率 $\lambda_f$ から Macdonald et al. (1998) の運動量粗度 $z_{0m}$・ゼロ面変位 $d$ を算出し、Kanda et al. (2007) のブラフボディ熱粗度比 $\ln(z_{0m}/z_{0h}) = 1.29\,\mathrm{Re}_*^{0.25} - 2.0$ を既存の De Ridder (2010) 粗度サブレイヤ（RSL）補正へ結合します。不浸透面 $f_{\mathrm{imp},m}$ では土壌浸透をバイパスして `q_overland` 表面流出へ直結しつつ路面薄層水たまり貯留（$W_{\mathrm{puddle}} \le 1.5\text{ mm}$；Kusaka et al., 2001）からの降雨後蒸発冷却を閉じます。さらに `lulcc_clearing_flux` の `f_crop_prev` 開墾炭素会計と同型の `f_urban_prev` 都市転換遷移を追加し、伐採・収穫木材の構造材画分を長寿命の**都市建築木材炭素プール** `c_bldg_wood`（$\tau_{\mathrm{bldg}} \approx 50\text{ 年}$；Churkina et al., 2020）へ格納します。
- **外生境界条件モード（`lulcc_forcing.py`）と単体 `plane-AOBA` 領域都市ヒートアイランド実験（`domain_mode = "planar_hex"`）**:
  - *全球歴史/SSP 強制・2D `LCZ` 格子境界*: 耕作地の 2 系統境界条件をそのまま都市へ拡張し、(i) `"cmip7"` モードでは `assets/lulcc_cmip7.csv` の地域別都市面積 `urban_mkm2`（`HYDE 3.2`, Klein Goldewijk et al., 2017; `LUH2`, Hurtt et al., 2020; SSP 都市投影, Gao & O'Neill, 2020）を地形平坦度 $\times$ 沿岸・大河川合流適合度重みで面積保存配分し、(ii) `"custom"` モードでは `.npz` から 2D `f_urban` と任意の `WUDAPT` Local Climate Zone（`LCZ 1〜10`；Stewart & Oke, 2012; Demuzere et al., 2022）形態量（`h_bld_m`, `h_over_w`, `lambda_p`）および Flanner (2009) 排熱 $Q_F(t)$ を読み込みます。
  - *単体 `plane-AOBA` 領域都市モード（`planar_surface = "urban_island"`）*: `domain_mode = "planar_hex"`（`1.25 km` 六角形 C-grid）に都心 `LCZ` コア・郊外・農地／海陸風海岸線を配置する領域都市実験構成を追加し、周期境界の熱自己循環を防ぐ外周緩和スポンジ（郊外・海洋プロファイルへの水平ナッジング）を適用します（※$\Delta x \sim 2\text{--}10\text{ m}$ の建物解像型都市 LES・乱流流入境界生成は設計スコープ外とします）。

---

## 4. Phase III & Phase IV — 内生都市化・資源採取・深層地下水/ダム・二国間貿易/重要鉱物と `Gemma 4` 政策外交（テーマ A-econ・B-live・C・D・H-econ・H-gov）

### 4.1 EEZ・公海船団動態と越境移動魚群の国際管理（`src/aoba/marine_fish.py`, `socioecon.py`, `llm_governance.py`）

- **船団動態と C/N 社会還元（`Carozza et al., 2017`; `Galbraith et al., 2017`; `Guiet et al., 2024`）**: `OG7` 海洋セルを沿岸国家セルから測地 `200 海里` 以内の `EEZ_b` と公海に自動区分し、離岸距離・水深依存コスト $c_k(\mathbf{x})$（Guiet et al., 2024）のもとで漁獲努力 $E_k(\mathbf{x}, t)$ を利潤駆動更新します（無規制均衡閾値 $F^{\mathrm{crit}}_k = c_k / (p_k q_k)$）。水揚げ C/N は `SocioEconState` 食料供給へ入り、消費後排水 N を `river_routing.py` 経由で海洋へ戻して全地球 C/N を保存します。
- **MSY 規制 vs. 補助金と極移動資源摩擦（`Scherrer & Galbraith, 2020`; `Pinsky et al., 2018`）**: `fishery_msy_reg_strength`、`fishery_subsidy_rate`、`high_seas_moratorium_vote` を政策レバーに追加し、温暖化で `EEZ` 国境を越えて極移動する魚群（Pinsky et al., 2018）をめぐる `Gemma 4` 漁獲枠交渉を実装します。

### 4.2 HESM 内生畜産セクター・飼料転換効率・メタン閉包（`src/aoba/terrestrial_fauna.py`, `socioecon.py`, `trace_gas_cycle.py`）

- **食生活転換と飼料–厩肥質量保存（`Wolf et al., 2017`; `Chang et al., 2021`）**: 1 人当たり GDP に応じた動物性タンパク需要を**反芻家畜**（`f_pasture_cell` 採食＋粗飼料）と**単胃家畜**（`ag_yield_cell` からの飼料穀物控除）に配分し、乾物摂取 `DMI` から畜産物・呼吸 $\mathrm{CO}_2$・腸内発酵/糞尿 $\mathrm{CH}_4$・土壌厩肥還元までの C/N 収支（Wolf et al., 2017）を厳密閉包します。所得・R&D 駆動の生産効率改善（Chang et al., 2021）と緩和レバー `livestock_methane_abate_rate` を予報 `TraceGasCycleState.ch4_ppmv` / `n2o_emis_land_tgn_yr` へ直結します。

### 4.3 再生可能/化石深層地下水・環境流量限界・目的別ダム操作・越境水外交（`src/aoba/river_routing.py`, `surface.py`, `socioecon.py`, `llm_governance.py`）

- **深層化石帯水層と環境流量限界（`Hanasaki et al., 2018`; `Wada et al., 2014`; `de Graaf et al., 2019`）**: 地下水を基底流出結合の再生可能地下水 $W_{\mathrm{gw,ren}}$ と孤立した非再生深層地下水 $W_{\mathrm{gw,nonren}}$（Hanasaki et al., 2018）に分け、灌漑・工業冷却・生活取水の蒸発消費と回帰水（Wada et al., 2014）を閉じます。帯水層枯渇前に地下水位低下で河川が漏水河川へ反転し渇水期維持流量が崩壊する**環境流量限界** $Q_{\mathrm{base}} = k_{\mathrm{bf}} \max(0, W_{\mathrm{gw,ren}} - W_{\mathrm{crit,stream}})$（de Graaf et al., 2019）と揚水電力コスト急増を実装します。
- **目的別ダム操作と越境水ストレス 4 類型（`Hanasaki et al., 2006`; `Munia et al., 2018`）**: ボロノイ主要河道セルに灌漑優先ダム・非灌漑（水力/治水）ダムの月別放流則（$c_i = C_{\mathrm{res},i}/I_{\mathrm{ann},i}$；Hanasaki et al., 2006）を導入して `SocioEconState` 水力設備利用率と結合し、越境河川エッジの上流取水依存度を **`Munia et al. (2018)` の `NNN / SNN / SNS / SSS` 4 類型**で診断して `Gemma 4` 上下流水外交へ接続します。

### 4.4 多部門一般均衡二国間貿易ネットワークと重要鉱物サプライチェーン制約（`src/aoba/socioecon.py`, `llm_governance.py`）

- **$\mathcal{O}(K^2)$ リカード構造重力貿易コア（`Eaton & Kortum, 2002`; `Anderson & van Wincoop, 2003`）**: 4 部門 $s \in \{\text{食料}, \text{化石燃料}, \text{クリーン工業財}, \text{重要鉱物}\}$ について $K \times K$ 二国間支出シェア $\pi_{ni}^{(s)}$ と価格指数 $P_n^{(s)}$ を閉形式（`K = 12` で `< 0.1 ms/年`）で解きます：
  $$\pi_{ni}^{(s)} = \frac{T_i^{(s)}\,\left[c_i^{(s)}\,d_{ni}^{(s)}\,\left(1 + \tau_{ni}^{(s)}\right)\right]^{-\theta_s}}{\sum_{m=1}^{K} T_m^{(s)}\,\left[c_m^{(s)}\,d_{nm}^{(s)}\,\left(1 + \tau_{nm}^{(s)}\right)\right]^{-\theta_s}}, \qquad P_n^{(s)} = \gamma_s \left(\sum_{m=1}^{K} T_m^{(s)}\,\left[c_m^{(s)}\,d_{nm}^{(s)}\,\left(1 + \tau_{nm}^{(s)}\right)\right]^{-\theta_s}\right)^{-1/\theta_s}$$
  内向き・外向き**多国間抵抗項**（Anderson & van Wincoop, 2003）の不動点正規化により、測地輸送コスト $d_{ni}^{(s)}$ と一般関税・`CBAM`・陣営制裁関税 $\tau_{ni}^{(s)}$ の一般均衡転換効果を厳密評価します。
- **食料貿易の飢餓緩和 vs. 禁輸増幅と重要鉱物リサイクル制約（`Janssens et al., 2020`; `Shi et al., 2025`）**: 地域収量ショックに対する自由貿易の緩衝効果と近視眼的禁輸レバー `food_export_ban_rate` による食料インフレ・政権不安定化（Janssens et al., 2020）を結合します。同時に重要鉱物 5 種（`Cu, Li, Ni, Co, REE`）の偏在埋蔵量・採掘能力・都市鉱山ストック・退役リサイクル回収（$\rho_{\mathrm{recyc},b}$）を追跡し、`solar_pv`・`wind`・蓄電新設 $\Delta K_{b,g}$ に化学量論的鉱物投入 $\sum_g \mu_{m,g}\,\Delta K_{b,g}$ を課すことで（Shi et al., 2025）、鉱物供給逼迫による単価上昇と循環経済投資 `mineral_recycling_invest_rate`・資源陣営外交を内生創発させます。

### 4.5 テーマ H（社会経済・都市ガバナンスコア）— 都市スケーリング則・優良農地蚕食・空調排熱 $Q_F$ 閉包・都市湿球熱ストレス政策（`src/aoba/socioecon.py`, `llm_governance.py`）

- **人口・資本スケーリング則とインフラ履歴効果（`Bettencourt, 2013`; `Gao & O'Neill, 2020`; `Krugman, 1991`; `Jones & O'Neill, 2016`）**: `lulcc_forcing = "hesm"` 時に、セル $i$ の目標都市面積 $A_{\mathrm{urb},i}^*$ を人口 $P_i$ の劣線形集積スケーリング（$\beta_P \approx 0.75\text{--}0.85$；Bettencourt, 2013）、1 人当たり資本ストック $K_i/P_i$（Gao & O'Neill, 2020）、および国家コンパクトシティ規制レバー $u_{\mathrm{compact},b} \in [0, 1]$ から診断します：
  $$A_{\mathrm{urb},i}^* = a_0 \, P_i^{\beta_P} \left[1 + \eta_K \left(\frac{K_i / P_i}{k_0}\right)^{\beta_K}\right] \left(1 - \xi_{\mathrm{zone}}\, u_{\mathrm{compact},b}\right)$$
  舗装・建築物の物理的ロックインを反映して都市拡大（$\tau_{\mathrm{urb}} \approx 10\text{ 年}$）と人口減少下の自然脱都市化（$\tau_{\mathrm{deurb}} \approx 80\text{ 年}$）に非対称緩和時定数を課し、内生農地・牧草地需要とともに 5 成分単体 `project_maml_land_simplex_np` へ同時射影します。
- **都市近郊の優良農地蚕食・電源/空調廃熱 $Q_F$ 閉包・都市湿球熱波/内水氾濫損害（`Bren d'Amour et al., 2017`; `Flanner, 2009`; `Salamanca et al., 2010`; `Sherwood & Huber, 2010`; `Tuholske et al., 2021`; `Zhao et al., 2021`）**:
  - *Rank-1 沖積優良農地の優先蚕食*: `Urban` と灌漑・天水農地（`f_irrig`/`f_crop`）が同じ低標高 Rank-1 平野を競合するため、都市スプロールが高生産性農地を優先的に押し出し（Bren d'Amour et al., 2017）、`ag_yield_cell` の低下からテーマ D の国際食料価格 $P_n^{(\mathrm{food})}$ へ内生波及します。
  - *6 電源グリッド＋空調室外機排熱 $Q_F$ の熱力学第 1 法則閉包*: HESM 一次エネルギー散逸と `BEM` 冷暖房電力・成績係数 $\mathrm{COP}(T_{\mathrm{can}})$ に応じた空調顕熱排熱（Salamanca et al., 2010）をセル排熱 $Q_{F,i}(t)$ として `f_urban` サブタイルへ集中放出します（Flanner, 2009）。
  - *都市サブタイル湿球温度ストレスと不浸透内水氾濫*: 格子平均気温ではなく**都市サブタイル固有のキャノピー湿球温度** $T_{\mathrm{wb,urb}}$ および `WBGT > 30 °C` 曝露人日（Tuholske et al., 2021; Zhao et al., 2021; Sherwood & Huber, 2010）で都市人口の労働生産性損失・超過死亡リスクを駆動し、不浸透面 `f_imp` によるピーク流出増幅を物理資本減耗率 $\delta_{\mathrm{clim},i}(t)$ の都市水害項へ、都市生活取水をテーマ C（`river_routing.py`）へ結合します。
- **第 2 層 `Gemma 4` 都市政策レバーと `OSSP` 蒸留追従（`llm_governance.py`, `crm_self_distill.py`）**: `NationalPolicyLevers` に `urban_compactness_zoning`（スプロール抑制による優良農地保全 vs. 都市混雑コスト）、`urban_cool_roof_frac`（高反射屋根＋屋上 `solar_pv` 併設による $T_{\mathrm{wb,urb}}$・冷房ピーク電力削減）、`timber_construction_mandate`（中層建築の構造木材化による `c_bldg_wood` 長期炭素固定；Churkina et al., 2020）を追加し、`ESM_OBSERVATORY_TOOLS` に `query_urban_heat_and_flood_risk` を新設するとともに、都市風収束・風下対流降水強化に対する `OSSP` オンライン生徒追従を検証します。

---

## 5. 段階別検証ゲートと単一 GPU 結合実験ベンチマーク

各 Phase の本採用にあたっては、以下の 3 段階の定量ゲートを課します。
1. **多元素保存則・フラグ無効時ビット一致テスト（`tests/`）**: 既存の 46 テストスイート（CPU / Apple Silicon MPS / NVIDIA CUDA）を各 Phase ごとに拡張し、捕食・漁獲・畜産・都市転換（`c_bldg_wood`）・地下水・不浸透流出（`w_urb_puddle`）・貿易を跨ぐ全球 $\mathrm{C, N, P, O_2, Alk, H_2O}$ および地表面–大気エンタルピー収支（`SLUCM`/`BEM` 貯熱と人為排熱 $Q_F$ を含む）の相対ドリフト `< 10⁻¹²`、ならびに機能フラグ（`enable_maml_urban` 等）`false` 時のビット完全一致を自動検証します。
2. **観測生物地理・都市気候・歴史資源統計ベンチマーク**: `Hansell` / `GLODAP` / `WOA23` の海洋 DOM・亜硝酸極大断面、`Steidinger (2019)` および `LIDET` の全球 `AM`–`ECM` 森林境界と `MAOM` 土壌炭素、`WUDAPT`（Demuzere et al., 2022）・`Tuholske et al. (2021)` および単体 `plane-AOBA` `urban_island` 実験による都市ヒートアイランド日変化ヒステリシス・キャニオン貯熱・湿球熱曝露・海陸風/風下降水構造、`SAUP` / `RAM Legacy` の LME 最大漁獲量と公海努力分布、`GRDC` のダム調整河川季節流量、ならびに歴史的畜産 $\mathrm{CH}_4$・重要鉱物需要との整合性を検証します。
3. **単一 GPU / ワークステーション結合反実仮想実験（`AG6z64 + OG7z64 + HESM`）**: `Gemma 4` モードと決定論 `"heuristic"` モードの双方において、(a) 地域干ばつ下の自由食料貿易 vs. 関税・禁輸分断世界、(b) 海洋温暖化・貧酸素拡大下の `MSY` 協調管理 vs. 補助金乱獲競争、(c) 一次鉱物採掘ボトルネック世界 vs. 高リサイクル循環経済移行、(d) 無規制スプロール・化石電源空調都市化 vs. コンパクト・クールルーフ・木造都市移行（複合湿球熱波と都市近郊優良農地競合下）の対照アンサンブル実験を実施します。
