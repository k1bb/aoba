# AOBA 開発ロードマップ

> **言語 (Language)**: [English (roadmap.md)](roadmap.md) | 日本語

本ドキュメントは、**AOBA**（**A**b initio **O**cean–**B**iosphere–**A**tmosphere Human–Earth System Model）の `v3.2.0` 以降における拡張設計・検証ゲート（第 1〜5 節）、バイアス補正完了後に実施する物理 ESM フラッグシップ実験計画（第 6 節）、および全球子領域の環境強制アーカイブを用いたオフライン湿潤 LES / `1.25 km` CRM ツイン実験による MYNN 近似階層（Level 4 → 2.5/3）・混合長スケール $L_M$ 検証計画（第 7 節）を定義します。

### 実装済みベースライン（`v3.2.0` コアおよび `v3.3+` テーマ A〜H モジュール）

`AG6z64 + OG7z64` 本番結合、`SoilGrids` 5 層土壌テクスチャと木部キャビテーション水力生理、2-GPU 非同期大気–海洋分割による `AG8 + OG9` 渦解像結合、および 2 層ハイブリッド Human–Earth System Model（`HESM`）基盤は `v3.2.0` で実装済みです（数理仕様と実測性能は [docs/formulation_ja.md](formulation_ja.md)、[docs/formulation_hesm_ja.md](formulation_hesm_ja.md)、[docs/performance_ja.md](performance_ja.md) を参照）。さらに `v3.3+` では、第 1〜4 節の **8 系統拡張（テーマ A〜H、Phase I〜IV）** の全モジュール（`ocean_bgc.py`, `land_carbon.py`, `biosphere.py`, `marine_fish.py`, `terrestrial_fauna.py`, `icesheet.py`, `icebergs.py`, `aerosols.py`, `urban_canopy.py`, `maml_land_subgrid.py`, `lulcc_forcing.py`, `river_routing.py`, `socioecon.py`, `llm_governance.py`）がオプトイン TOML フラグ（既定 `false`、無効時ビット完全一致）のもとで実装されており、第 5 節の観測ベンチマーク・結合検証ゲートを順次実施します：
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

---

## 6. 物理 ESM フラッグシップ実験計画：熱帯太平洋昇温パターン論争と鮮新世パズルの切り分け（PlioMIP2 準拠）

### 6.1 背景と科学的な問い

#### 6.1.1 パターン効果と「東太平洋トレンド問題」

Roe and Baker (2007) が示した通り、素過程のフィードバック積み上げ（ボトムアップ）から平衡気候感度（ECS）の上限を制約することは数理的に困難である。IPCC AR6 では歴史観測や古気候記録を統合して不確実性レンジを狭めたが、そこでは近年の観測に見られる東太平洋・南大洋の昇温遅れ（La Niña 的トレンド）は一時的なものであり、長期的には El Niño 的パターンへ移行して見かけの気候感度が上昇するという**パターン効果（Pattern Effect）**の仮定が大きな役割を果たしている。

しかし現在、温暖化に対する熱帯太平洋の真の応答を巡っては、以下の 2 つの仮説が未解決のままである。

- **過渡期シフト説（Watanabe et al., 2024 等）**: 数十年スケールでは海洋サーモスタットや南大洋等からの遠隔冷却で La Niña 的になるが、湧昇水の昇温に伴い長期的（準平衡）には熱力学・低層雲フィードバックが勝って El Niño 的へ転換する。
- **本質的 La Niña 説（Kohyama et al., 2017; Kang et al., 2026）**: 粗解像度 CMIP モデルの El Niño 的応答は積雲・低層雲や冷舌の系統バイアスによるものであり、ENSO の非線形整流効果（NEWS）やメソスケール・境界層素過程の適切な結合があれば、準平衡状態でも揺り戻しなく La Niña 的パターンが維持され得る。

#### 6.1.2 最大の試金石：「鮮新世中期（Mid-Pliocene）パズル」

本質的 La Niña 説に対する最大の反論は、現代と同程度の $\mathrm{CO}_2$ 濃度（約 $400\ \mathrm{ppmv}$）で数万年かけて平衡に達していた鮮新世中期（約 $3.2\ \mathrm{Ma}$）のプロキシ記録において、東西 SST 勾配が現代より大幅に縮小していた（El Niño 的平均場であった）という古気候学的証拠である。

単一の地球システムモデル（物理定数・スキーム無修正）を用いて、

1. 純粋な $\mathrm{CO}_2$ 強制（$280 \to 400\ \mathrm{ppmv}$）だけでは La Niña 的（または東西勾配維持）になること、
2. 鮮新世の古地理・氷床境界条件を与えたときに初めて El Niño 的（東西勾配弱化）に反転すること

を示せれば、現代の温室効果ガス強制に対する応答が La Niña 的であることと鮮新世が El Niño 的であったことの矛盾を統一的な物理枠組みで解消できる。

### 6.2 AOBA-ESM を用いる構造的優位性

従来の CMIP 級モデルを古気候実験（PlioMIP2）に適用する際には、現代気候にチューニングされた経験的パラメタリゼーションや外部処方される古植生マップ（PFT マップ）が外挿バイアスや循環論法の原因となる。AOBA-ESM はコードおよびチューニング定数を一切変更せず、純粋な境界条件の差し替えのみで全実験を一貫実行できる。

- **自律的植生応答（EEO：生態進化最適性）**: 古植生マップを外部から処方せずとも、$\mathrm{CO}_2$ と氷床退縮に伴う高緯度温暖化に対して光合成・気孔コンダクタンス・葉面積・樹高が第一原理的に応答し、北方林の北上とアルベド・蒸発散フィードバックが内生的に立ち上がる。
- **レジーム適応型の対流表現（OSSP）**: 現代気候で重みを凍結したオフライン機械学習サロゲートとは異なり、自己蒸留（Self-distilling）機構により温暖・高水蒸気レジームや異なる海陸境界条件へ動的に追従できる。
- **非対称解像度による長期積分と海峡解像の両立**: 大気 `glevel-6`（水平格子間隔約 $120\ \mathrm{km}$）で数百年スケールの準平衡スピンアップを複数本回せる高速性を確保しつつ、海洋 `glevel-7`（水平格子間隔約 $60\ \mathrm{km}$）で赤道ケルビン波・ロスビー波・赤道湧昇の基本構造と、PlioMIP2 で重要なベーリング海峡・カナダ北極諸島（CAA）の開閉を格子辺レベルで明瞭に表現する。

### 6.3 実験デザイン（PlioMIP2 準拠 Factor Separation）

PlioMIP2（Haywood et al., 2016）のプロトコル（MIS KM5c, $3.205\ \mathrm{Ma}$）に準拠し、3 つの標準実験（および必要に応じた線形性検証実験 1 本）を実施する。歳差・地軸傾斜・離心率などの軌道要素および非 $\mathrm{CO}_2$ 温室効果ガス（$\mathrm{CH}_4$, $\mathrm{N}_2\mathrm{O}$）濃度は、MIS KM5c が現代に極めて近いため全実験で `E280`（`piControl`）と同一に固定する。

```mermaid
flowchart LR
    E280["E280 (280 ppmv, 現代地形・氷床)"] -->|"純粋 CO2: 280 -> 400 ppmv"| E400["E400 (400 ppmv, 現代地形・氷床)"]
    E400 -->|"PRISM4 古地形・氷床 + EEO 植生"| EoI400["EoI400 (400 ppmv, PRISM4)"]
    E280 -.->|"任意: 線形性検証 (PRISM4)"| EoI280["EoI280 (280 ppmv, PRISM4)"]
    EoI280 -.->|"鮮新世地形下の CO2 応答"| EoI400
```

| 実験 ID | 実験名・位置づけ | $\mathrm{CO}_2$ 濃度 | 地形・海陸マスク（海峡） | 氷床分布 | 植生 | 推奨積分期間 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `E280` | 産業革命前基準実験 (`piControl`) | $280\ \mathrm{ppmv}$ | 現代地形（ベーリング海峡・CAA：開） | 現代氷床 | EEO 自律計算 | スピンアップ後 $300\text{--}500\ \mathrm{yr}$ |
| `E400` | 純粋 $\mathrm{CO}_2$ 増加実験 | $400\ \mathrm{ppmv}$ | 現代地形（`E280` と同一） | 現代氷床 | EEO 自律計算 | `E280` から分岐し $300\text{--}500\ \mathrm{yr}$ |
| `EoI400` | 鮮新世中期フル実験 (`midPliocene-eoi400`) | $400\ \mathrm{ppmv}$ | PRISM4 古地形（ベーリング海峡・CAA：閉、ハドソン湾陸化等） | PRISM4 氷床（グリーンランド大部分・西南極氷床を除去） | EEO 自律計算 | 新地形スピンアップ含め $500\text{--}1000\ \mathrm{yr}$ |
| `EoI280` *(任意)* | 古地理・氷床単独実験（線形性検証用） | $280\ \mathrm{ppmv}$ | PRISM4 古地形 | PRISM4 氷床 | EEO 自律計算 | $300\ \mathrm{yr}$ |

任意の診断量 $X$ について、要因分離（Factor Separation）は次式で定義される：

$$
\begin{aligned}
\Delta X_{\mathrm{CO_2}} &= X(\mathrm{E400}) - X(\mathrm{E280}), \\
\Delta X_{\mathrm{OG+IS}} &= X(\mathrm{EoI400}) - X(\mathrm{E400}), \\
\Delta X_{\mathrm{Plio}} &= X(\mathrm{EoI400}) - X(\mathrm{E280}), \\
\Delta X_{\mathrm{nonlin}} &= \left[X(\mathrm{EoI400}) - X(\mathrm{E400})\right] - \left[X(\mathrm{EoI280}) - X(\mathrm{E280})\right],
\end{aligned}
$$

ここで $\Delta X_{\mathrm{CO_2}}$ は現代地形下の純粋な $\mathrm{CO}_2$ 強制応答、$\Delta X_{\mathrm{OG+IS}}$ は PRISM4 古地理・氷床退縮（＋内生 EEO 植生シフト）の効果、$\Delta X_{\mathrm{Plio}}$ は対プロキシ検証用の鮮新世トータル応答、$\Delta X_{\mathrm{nonlin}}$ は `EoI280` 実行時の非線形相互作用項を表す。

### 6.4 境界条件作成と実装チェックリスト

PRISM4（USGS PlioMIP2 標準データセット, $1^\circ \times 1^\circ$ 等）から AOBA の二十面体／ボロノイ格子（大気 `glevel-6`、海洋 `glevel-7`）へ補間する際、以下の 4 項目を事前に検証する。

1. **海峡の速度点（辺・頂点）レベルでの導通／閉鎖チェック**: `E280` / `E400` の海洋 `glevel-7` において、ベーリング海峡がスカラー点だけでなく速度定義点でも閉塞せず、北極海〜太平洋間の通過流が抜けることを確認する。`EoI400` ではベーリング海峡および CAA の海峡群が完全に陸マスクとして閉鎖され、リーク流量がゼロであることを確認する。またパナマ地峡が全実験で確実に閉鎖されていること、およびインドネシア通過流（ITF）・スンダ陸棚周辺の浅海域が意図通り表現されていることを確認する。
2. **氷床除去域の陸面初期化（`EoI400`）**: グリーンランドおよび西南極（WAIS）で氷床マスクを剥がした陸面セルに対し、裸地／土壌パラメータ（土壌厚・アルベド初期値）を割り当て、EEO 植生モジュールが氷床跡地へ自然に定着できる状態にする。氷床除去に伴う大気 `glevel-6` の表面標高低下（数千 $\mathrm{m}$ スケール）に対し、初期表面気圧の静水圧調整を行ってから積分を開始して初期ショックを回避する。
3. **非対称格子間（大気 `glevel-6`–海洋 `glevel-7`）の沿岸フラックス整合性**: `EoI400` で海陸マスクを変更したセル（ハドソン湾や閉鎖海峡周辺）において、リマッピング時の海面フラックス保存性と端数セル（海岸線タイル・`24x24` マイクロサーフェス）の扱いに不整合がないか確認する。
4. **海洋初期値とスピンアップ平衡監視**: `EoI400` では北大西洋の深層水形成（AMOC）が強化されやすいため、初期過渡応答のドリフトを監視し、全球平均 TOA 放射不均衡 $N_{\mathrm{TOA}}$ のトレンドと赤道太平洋躍層水温（上層 $500\ \mathrm{m}$）が準定常に落ち着くまで積分する。

### 6.5 主要な診断指標

解析は過渡応答期（分岐後 $1\text{--}50\ \mathrm{yr}$）と準平衡期（最後の $100\ \mathrm{yr}$ 平均）の 2 つの時間窓に分けて実施する。

#### 6.5.1 熱帯太平洋の東西勾配と大気海洋結合

西部太平洋暖水プール（$\mathrm{WP}$: $5^\circ\mathrm{S}\text{--}5^\circ\mathrm{N},\ 140^\circ\mathrm{E}\text{--}170^\circ\mathrm{E}$）と東部赤道太平洋冷舌（$\mathrm{EP}$: $5^\circ\mathrm{S}\text{--}5^\circ\mathrm{N},\ 150^\circ\mathrm{W}\text{--}90^\circ\mathrm{W}$）の東西 SST 勾配指数を次式で定義する：

$$
\Delta\mathrm{SST}_{\mathrm{W-E}} = \overline{\mathrm{SST}}_{\mathrm{WP}} - \overline{\mathrm{SST}}_{\mathrm{EP}},
$$

ここで上線は面積加重空間平均を表し、変化量 $\delta(\Delta\mathrm{SST}_{\mathrm{W-E}}) > 0$ は La Niña 的、$\delta(\Delta\mathrm{SST}_{\mathrm{W-E}}) < 0$ は El Niño 的な応答に対応する。併せてウォーカー循環の指標（赤道太平洋上の東西風応力 $\tau_x$、海面気圧差 $\Delta\mathrm{SLP}_{\mathrm{EP-WP}}$、$500\ \mathrm{hPa}$ 鉛直気圧速度 $\omega_{500}$）および海洋亜表層構造（赤道断面 $2^\circ\mathrm{S}\text{--}2^\circ\mathrm{N}$ の $20\ ^\circ\mathrm{C}$ 等温線深度 $Z_{20}$ と赤道湧昇速度 $w$）を評価する。

#### 6.5.2 ENSO 非線形性と整流効果（NEWS メカニズム）

Niño 3 / Niño 3.4 月別 SST アノマリ $T'$ について、標準偏差（振幅）、極端な El Niño イベントの頻度変化、非線形整流項が時間平均東西勾配に与える寄与、および次式の歪度（Skewness）を評価する：

$$
S_{\mathrm{ENSO}} = \frac{\left\langle (T')^3 \right\rangle}{\left\langle (T')^2 \right\rangle^{3/2}},
$$

ここで山括弧は解析時間窓における時間平均を表す。

#### 6.5.3 全球放射フィードバックとパターン効果（Gregory 解析）

全期間にわたる全球平均 TOA 正味放射フラックス $N(t)$ を全球平均地上気温変化 $\Delta T_s(t)$ に対して回帰する：

$$
N(t) = F - \lambda\,\Delta T_s(t),
$$

ここで $F$ は有効放射強制力、$\lambda$ は正味放射フィードバックパラメータである。初期 $50\ \mathrm{yr}$ の傾き $\lambda_{1\text{--}50}$ と後半 $150\ \mathrm{yr}$ 以降の傾き $\lambda_{150+}$ の差（Gregory プロットの曲率）、および東太平洋の海洋性層積雲領域における短波雲放射効果（$\Delta\mathrm{SWCRE}$）と大気安定度（$\Delta\mathrm{EIS}$）の応答を追跡する。

#### 6.5.4 高緯度テレコネクションとプロキシ比較

`EoI400` で応答が変化する物理経路を特定するため、AMOC 流量指数（北大西洋深層水形成の変化 $\to$ 熱帯 ITCZ 南北シフト $\to$ 太平洋風系変調）、EEO 植生による北方林拡大に伴う高緯度陸面アルベド変化と極域増幅、海盆間熱輸送の変化、および古気候 SST プロキシ（McClymont et al., 2020 等の PlioVAR データセット）との直接比較を実施する。

### 6.6 予想される結果の分岐と論文化のストーリー（Outcome Matrix）

どの象限に結果が落ちても明確な科学的メッセージが成立する実験設計とする。

| ケース | `E400 - E280`（純粋 $\mathrm{CO}_2$ 応答） | `EoI400 - E280`（鮮新世フル応答） | 導かれる結論とインパクト |
| :--- | :--- | :--- | :--- |
| **Case A（Target）** | La Niña 的（準平衡まで維持） | El Niño 的（東西勾配が縮小） | 純粋な温室効果強制に対する応答は準平衡でも La Niña 的であり、鮮新世プロキシに見られる El Niño 的平均場は氷床退縮・海峡閉鎖・高緯度植生北上が駆動していたことを実証。本質的 La Niña 説と古気候の矛盾を解消する。 |
| **Case B** | 初期 La Niña $\to$ 長期 El Niño | 最初から強く El Niño 的 | フラックス補正等の人工的操作なしに、単一モデル内で海洋サーモスタットの減衰に伴う過渡期から準平衡へのレジーム転換（Watanabe et al., 2024）と Gregory プロットの屈曲を直接実証する。 |
| **Case C** | La Niña 的 | La Niña 的（勾配縮小せず） | モデル内の東太平洋冷却機構（層積雲結合や ENSO 整流変化）が古地理強制に対しても極めて強靭であることを示し、鮮新世プロキシとのギャップから沿岸湧昇や大気解像度（`glevel-7` 以上）等の閾値過程の必要性を議論する。 |
| **Case D** | El Niño 的 | さらに強い El Niño 的 | コード無修正・古植生マップ処方なし（EEO＋OSSP）という第一原理的構成で、主流 CMIP6/PlioMIP2 モデル群と整合的な鮮新世温暖化と高緯度増幅を再現する PlioMIP2 ベンチマーク論文となる。 |

### 6.7 実行スケジュール

1. **Phase 1：境界条件生成とマスク検証（〜1 週間）**: PRISM4 データセットを取得し、大気 `glevel-6`・海洋 `glevel-7` 用の `EoI400` 地形・氷床・海陸マスクファイルを生成する。ベーリング海峡・CAA の導通（`E280`/`E400`）と完全閉鎖（`EoI400`）を速度点ベースで確認する。
2. **Phase 2：短期テストラン（10〜20 年積分）**: `EoI400` の氷床除去域における初期静水圧調整の安定性、EEO 植生の立ち上がり、および閉鎖海峡周辺の結合フラックス保存性をチェックする。
3. **Phase 3：本積分（各 300〜500 年以上）**: `E280` の平衡状態から `E400` を分岐させると並行して、`EoI400` のスピンアップ・本積分（必要に応じて `EoI280`）を実行する。
4. **Phase 4：診断解析**: $\Delta\mathrm{SST}_{\mathrm{W-E}}$ の時系列（過渡期 vs. 準平衡期）、ENSO 歪度 $S_{\mathrm{ENSO}}$、Gregory プロットの曲率、および PlioVAR SST プロキシとの比較図を作成し、第 6.6 節の Outcome Matrix のレジームを判定する。

---

## 7. 湿潤 LES モード実装・研究計画：全球子領域環境強制アーカイブに基づく MYNN 近似階層（Level 4 → 2.5/3）と混合長スケール（$L_M$）の第一原理検証

### 7.1 目的と科学的な問い

本研究の目的は、地球システムモデルが遭遇する湿潤条件・極端条件を含むあらゆる大気レジームで破綻しない MYNN 乱流クロージャを構築すること（および現行 MYNN Level 2.5/3 のまま妥当である範囲を第一原理的に確定すること）にある。現行の MYNN（Nakanishi & Niino, 2004, 2009）は Mellor (1973) のフル 2 次モーメント方程式（Level 4）に段階的近似を施し、主に乾燥境界層 LES で定数・長さスケールを校正したスキームである。マスター混合長スケール $L_M$ は、接地層スケール $L_S$、乱流境界層スケール $L_T$、および安定成層・浮力スケール $L_B$ の調和平均として診断される：

$$
\frac{1}{L_M} = \frac{1}{L_S} + \frac{1}{L_T} + \frac{1}{L_B}.
$$

同一の力学コア（RK3-HEVI）・6 クラス 2 モーメント微物理・放射のもとで以下の 3 点を切り分ける：

1. **Mellor (1973) Level 4 から Level 3 / Level 2.5 への近似妥当性**: Rotta 圧力歪み・圧力スカラー再配分近似、Level 2.5 代数安定度関数（$S_M, S_H$）における 3 次モーメント乱流輸送の省略と実現可能性（realizability）境界、保存量共分散（$\overline{w'\theta_l'}, \overline{w'q_t'}, \overline{\theta_l'^2}, \overline{q_t'^2}, \overline{\theta_l'q_t'}$）から湿潤浮力生成項 $(g/\theta_0)\overline{w'\theta_v'}$ への部分凝結変換、およびグレーゾーン（$\Delta x = 1.25\ \mathrm{km}$）での 3D 解像対流との二重計上の有無を項別に評価する。
2. **マスター混合長スケール $L_M$ の診断則**: 上記の調和平均則が、飽和雲コア、蒸発コールドプール、雲頂放射冷却逆転層、海氷縁リード、および複雑陸面でも系統的破綻なく成立するかを独立に検証する。
3. **DNS ではなく湿潤 LES で十分かつ適切である物理的根拠**: 大気境界層・積雲対流のレイノルズ数は $\mathrm{Re} = U L / \nu \sim 10^8\text{--}10^9$、コルモゴロフ微細スケールは $\eta \sim 0.5\text{--}1\ \mathrm{mm}$ であり、全領域の直接数値シミュレーション（DNS）には $\mathcal{O}(\mathrm{Re}^{9/4}) \sim 10^{18}\text{--}10^{20}$ 格子が必要で物理的に実行不能である。一方、高 $\mathrm{Re}$ 乱流のエネルギー散逸率 $\varepsilon$ は分子粘性 $\nu$ ではなくエネルギー含有渦からのカスケード律速（散逸異常・乱流の第 0 法則）によって決まるため、格子幅 $\Delta$ が慣性小領域に入り全 TKE の 80% 以上を陽に解像する LES（Pope, 2000; 目安 $z_i / \Delta \gtrsim 15\text{--}25$）によって、Level 4 近似評価および $L_M$ 検証に必要な $\varepsilon$ と 2 次モーメント収支を第一原理的に確定できる（※雲端の数 cm〜数 m における液滴衝突・分子混合のみを対象とする場合は別途局所 DNS の課題となる; Mellado, 2017）。

### 7.2 湿潤 LES モードと子領域環境強制レコーダの実装仕様

- **3D 等方/異方サブグリッド乱流クロージャの選択スイッチ（`crm_sgs_scheme`）**:
  - 現行の 1D/2.5D MYNN（`"mynn"`）に加え、3D サブグリッドモデルとして (i) 浮力成層補正付き Smagorinsky–Lilly（`"smagorinsky_lilly"`; Lilly, 1962）および (ii) 予報サブグリッド TKE 1.5 次クロージャ（`"deardorff_tke"`; Deardorff, 1980）を TOML パラメータ制御で追加する。
  - 格子フィルタ幅は異方格子補正 $\Delta = (\Delta x\,\Delta y\,\Delta z)^{1/3}$ とし、安定成層下では Deardorff (1980) の浮力制限長 $l_{\mathrm{SGS}} = \min(\Delta,\, 0.76\,\sqrt{e_{\mathrm{SGS}}} / N_m)$（湿潤 Brunt–Väisälä 振動数 $N_m$ を使用）を適用する。
  - 単一ソース融合 Metal/CUDA カーネル（`src/aoba/kernels_crm.py`）に 3D 対称応力テンソル $\tau_{ij} = -2 K_m (S_{ij} - \frac{1}{3}\delta_{ij} S_{kk})$ と 3D スカラーフラックス発散を組み込み、ホットパスにおける Python ループおよび CPU–GPU 同期ゼロを維持する。
- **全球子領域環境強制レコーダとオフライン・ツインドライバ**:
  - 通常の全球結合 AOBA（`AG6z64 + OG7z64`）積分中に、全子領域へ渡される大規模環境条件（初期・背景鉛直プロファイル $(\rho_d, \theta_m, q_v, q_c, q_i, q_p, u, v)$、親格子大規模移流・放射傾向、MAML 2D 地表面顕熱・潜熱・運動量フラックス不均一性、粗度・アルベド、およびコリオリパラメータ $f$）を Zarr v3 形式で記録する。
  - 記録した同一の環境強制アーカイブを、オフラインの湿潤 LES と `1.25 km` 標準子領域 CRM（`24 × 24`）の双方へそのまま入力し、鉛直ストレッチ格子・大規模鉛直速度 $w_{\mathrm{LS}}$・オンライン空間粗視化 2 次モーメント診断を同一ドライバ上で実行できるようにする。単一 GPU 実行に加え、2D 水平 MPI/NCCL ハロー交換による領域分割を組み込み、将来の大容量アクセラレータおよびマルチ GPU クラスタ上で子領域全体（$30 \times 30\ \mathrm{km}$）を高解像度積分できる設計とする。
  - すべての SGS 定数（$C_s$, $C_k$, $C_\varepsilon$, $\mathrm{Pr}_t$ 等）は `config/aoba_default.toml` および `src/aoba/params.py` に登録し、ソースコード直書きを排除する。

### 7.3 全球 AOBA 環境強制アーカイブ駆動の 3 段階オフライン・ツイン実験設計

理想化された標準ケースだけに頼ると、実大気で MYNN が破綻する遷移・極端条件を見落とす恐れがある。そのため、全球 AOBA の通常実行から全子領域の環境条件を網羅的にアーカイブした上で、同一環境強制のもとで湿潤 LES と `1.25 km` CRM のオフライン・ツイン計算を行う：

```mermaid
flowchart LR
    A["Stage 1: 全球 AOBA 通常ラン (AG6z64+OG7z64)"] -->|"全子領域の大規模環境条件を記録"| B["子領域環境強制アーカイブ (代表レジーム + 極端・破綻候補)"]
    B -->|"同一環境強制でオフライン積分"| C["湿潤 LES (30x30km 子領域一致, dx=10-50m, マルチGPU対応)"]
    B -->|"同一環境強制でオフライン積分"| D["現行子領域 CRM (24x24, dx=1.25km + MYNN)"]
    C -->|"1.25km 粗視化・2次モーメント収支"| E["Level 4->2.5/3 近似検証 & L_M 検証"]
    D --> E
    E -->|"破綻域のみ最小限改訂 (妥当域は維持)"| F["ロバスト湿潤 MYNN -> 全球 AOBA 還元"]
```

- **Stage 1（全球子領域環境条件の網羅記録とレジーム抽出）**: 季節サイクルを通じた全子領域の環境強制をアーカイブし、層化クラスタリングで代表レジーム（貿易風浅積雲、海洋性層積雲、熱帯深積雲・スコールライン、寒気吹き出し、海氷縁リード、乾燥対流境界層、夜間安定境界層、MAML 陸面・都市海岸線）を抽出する。同時に、強シア、急峻逆転層、急激な相変化、MYNN 実現可能性クランプ作動セルなどの**破綻候補（エッジケース）**を重点抽出する。
- **Stage 2（同一環境条件下での湿潤 LES vs. `1.25 km` CRM オフライン・ツイン計算）**: 抽出した各環境条件のもとで、力学コア（RK3-HEVI）・6 クラス 2 モーメント微物理・放射を完全一致させたまま、単一 GPU や特定世代（A100 等）のメモリ容量に縛られないマルチ GPU 2D 水平領域分割（または将来の大容量 GPU ノード）を用いて、(i) AOBA の `24 × 24`（$\Delta x = 1.25\ \mathrm{km}$）子領域と**完全に同一の $30 \times 30\ \mathrm{km}$ 周期水平領域および 2D MAML 地表面不均一性**を $\Delta x \approx 10\text{--}50\ \mathrm{m}$（例：$600^2\text{--}3000^2 \times 128\text{--}256$ 鉛直ストレッチ層）で解像する湿潤 LES と、(ii) 現行標準の `24 × 24`（$\Delta x = 1.25\ \mathrm{km}$）CRM+MYNN をオフライン並行積分し、領域サイズの違いによるバイアスを原理的に排除する。併せて、以下の国際標準 4 ケースを外部検証アンカーとして実行する：

| ケース | 対象レジーム（標準プロトコル） | 領域サイズ ($L_x \times L_y \times L_z$) | 解像度 ($\Delta x, \Delta z$) | 検証対象とする MYNN 要素 |
| :--- | :--- | :--- | :--- | :--- |
| **LES-DC** | 深積雲対流・コールドプール（RCE / GATE 型; Bryan et al., 2003） | $32 \times 32 \times 20\ \mathrm{km}$ | $\Delta x \approx 62.5\ \mathrm{m}$<br>$\Delta z = 40\text{--}250\ \mathrm{m}$ | 深い湿潤対流コア・コールドプール前面の Level 4 近似・$L_T, L_B$ と二重計上 |
| **LES-Cu** | 貿易風浅積雲（BOMEX / RICO 型; Siebesma et al., 2003） | $12.8 \times 12.8 \times 4\ \mathrm{km}$ | $\Delta x = 25\ \mathrm{m}$<br>$\Delta z \approx 25\ \mathrm{m}$ | 雲底移行層・側方エントレインメントにおける湿潤 $L_T$ と部分凝結変換 |
| **LES-Sc** | 海洋性層積雲（DYCOMS-II 型; Stevens et al., 2005） | $6.4 \times 6.4 \times 1.5\ \mathrm{km}$ | $\Delta x = 12.5\ \mathrm{m}$<br>雲頂付近 $\Delta z = 5\ \mathrm{m}$ | 雲頂放射冷却・逆転層エントレインメントにおける $L_B$ と浮力フラックス閉包 |
| **LES-SBL** | 夜間安定境界層（GABLS1 型; Beare et al., 2006） | $1.0 \times 1.0 \times 0.4\ \mathrm{km}$ | $\Delta x = 2.0\ \mathrm{m}$<br>$\Delta z = 2\text{--}3\ \mathrm{m}$ | 強安定成層下の $L_B$ 上限・臨界リチャードソン数・低層ジェット |

### 7.4 Level 4 近似階層と混合長スケール $L_M$ の分離検証プロトコル

1. **Level 4 → Level 3 / Level 2.5 クロージャ近似の項別検証**:
   湿潤 LES の 3D 出力を AOBA 子領域幅 $\Delta_{\mathrm{CRM}} = 1.25\ \mathrm{km}$（および比較用の $\{0.25, 0.5, 1.0, 2.0, 4.0\}\ \mathrm{km}$）へ空間ボックスフィルタリング（$\widetilde{\phi}$）し、サブフィルタレイノルズ応力 $\tau_{ij} = \widetilde{u_i u_j} - \widetilde{u}_i\widetilde{u}_j$、保存スカラーフラックス・分散（$\theta_l, q_t$）、圧力歪み・圧力スカラー相関、3 次モーメント輸送、および真の湿潤浮力フラックス $\widetilde{w\theta_v} - \widetilde{w}\widetilde{\theta}_v$ を直接算出する。まず次項で LES から抽出した真の有効混合長 $L_{\mathrm{eff}}$ を代入した状態で Level 2.5/3 の代数安定度関数（$S_M, S_H$）と部分凝結浮力変換の予測フラックスを評価し、**長さスケールの誤差を混入させずに Level 4 からの近似誤差・実現可能性破綻だけを切り分ける**。
2. **真の有効混合長スケール $L_{\mathrm{eff}}$ と MYNN $L_M$ の独立検証**:
   フィルタ済み TKE $e_{\mathrm{sub}} = \frac{1}{2}(\widetilde{u_i u_i} - \widetilde{u}_i \widetilde{u}_i) + \widetilde{e}_{\mathrm{SGS}}$ および総エネルギー散逸率 $\varepsilon_{\mathrm{tot}} = \varepsilon_{\mathrm{res}} + \widetilde{\varepsilon}_{\mathrm{SGS}}$ から、MYNN 散逸関係式に対応する真の有効混合長スケール $L_{\mathrm{eff}}$ を直接評価する：

   $$
   L_{\mathrm{eff}}(z; \Delta_{\mathrm{CRM}}) = \frac{\left(2 e_{\mathrm{sub}}\right)^{3/2}}{B_1\,\varepsilon_{\mathrm{tot}}},
   $$

   ここで $B_1 = 24.0$ は MYNN の散逸定数（Nakanishi & Niino, 2009）である。全抽出レジーム・全破綻候補・全 $\Delta_{\mathrm{CRM}}$ にわたり $L_{\mathrm{eff}}$ と MYNN の $L_M$（および $L_S, L_T, L_B$ 各成分）を比較し、湿潤浮力やグレーゾーン解像度に対する系統誤差を特定する。
3. **最小改訂原則に基づく *a posteriori* 検証と全球還元**:
   現行 MYNN が LES 不確実性内で妥当なレジームでは無用な複雑化を避けて定式化を維持し、Level 4 近似または $L_M$ に系統的破綻が確認された箇所のみ実現可能性を保証する湿潤・スケール認識型アップデートを導入する。同一の環境強制アーカイブ上のオフライン `1.25 km` CRM 全アンサンブルで *a posteriori* 誤差削減と無破綻性（雲水量・雲量・鉛直質量フラックス・エントレインメント率）を確認したのち、全球結合 `AG6z64 + OG7z64`（OSSP 教師 CRM）へ還元する。

### 7.5 実装・実験スケジュール

1. **Phase 1：3D LES SGS カーネル・強制レコーダ・オフライン再生ドライバ実装（〜2 週間）**: `crm_sgs_scheme`（`"deardorff_tke"`, `"smagorinsky_lilly"`）の融合 Metal/CUDA カーネル、全球子領域環境強制レコーダ（Zarr v3）、および 2D MPI/NCCL ハロー交換対応のオフライン・ツイン再生ドライバを実装し、乾燥対流境界層および `LES-SBL`（GABLS1）で既報 LES アンサンブル（Beare et al., 2006）と整合することを確認する。
2. **Phase 2：全球 AOBA 環境強制アーカイブ構築とレジーム抽出（〜1 週間）**: 通常の全球 AOBA ランから季節サイクルを通じた全子領域の環境条件を記録し、層化代表レジームと極端・破綻候補ケースを抽出する。
3. **Phase 3：湿潤 LES vs. `1.25 km` CRM オフライン・ツイン積分データベース構築（〜1 ヶ月）**: マルチ GPU クラスタ上で、抽出アンサンブル（子領域と同一の $30 \times 30\ \mathrm{km}$ 領域を解像する湿潤 LES vs. `24 × 24`［`1.25 km`］CRM）および国際標準 4 ケース（`LES-DC`, `LES-Cu`, `LES-Sc`, `LES-SBL`）を並行積分し、慣性小領域 $-5/3$ スペクトルと解像 TKE 比 $> 80\%$ を確認する。
4. **Phase 4：Level 4 → 2.5/3 近似項と $L_M$ の分離検証・最小改訂・全球還元（〜2 週間）**: 粗視化 2 次モーメント収支から Level 4 近似誤差と $L_M$ 誤差を分離診断し、破綻域への最小限アップデート（または現行妥当性の実証）をオフライン全アンサンブルおよび全球 AOBA 結合ランで検証する。
