<img src="docs/assets/aoba_icon.png" width="96" align="right" alt="AOBA Icon" />

# AOBA (Ab initio Ocean–Biosphere–Atmosphere Human–Earth System Model)

> **言語 (Language)**: [English (README.md)](README.md) | 日本語

**AOBA**（**A**b initio **O**cean–**B**iosphere–**A**tmosphere 人間–地球システムモデル）は、**事前学習不要のオンライン自己蒸留型機械学習加速（OSSP）**、生態進化的最適性（EEO: Eco-Evolutionary Optimality）に基づく自律陸面生態系、球面重心ボロノイ直交 C-grid 上の超パラメータ化全球非静力学大気、独立高解像度 3D SCVT ボロノイ OGCM、および厳密保存則付きの内生社会経済・ローカル LLM 国家統治系を統合した軽量・GPU ネイティブな人間–地球システムモデル（HESM）です（`enable_socioecon = false` でビット完全一致の物理・生物地球化学 ESM として動作）。モデル名は英語の頭字語であると同時に日本語の**「青葉（あおば）」**にかけており、大気・海洋・陸域生態系の結合系から生命ある緑の植生と気候帯が自律的に芽吹く様子を象徴しています。外部境界条件として**「海陸・氷床分布、地表面標高・海底地形（`Earth2014`）、任意の鉱物土性（`SoilGrids`、既定 `use_soil_texture = true`、`false` で一様ローム）、自転周期、太陽放射、初期大気ガス濃度」（社会経済結合時は地質堆積盆地の炭化水素埋蔵量を含む）のみ**を与え、積雲パラメタリゼーション、処方海洋 *Q* フラックス、アルベド地図、植物機能型（PFT）パラメータ表を排した最小制約系において、地球の気候帯・海洋循環・雲・エアロゾル・生態系・人間社会が普遍的な物理・経済法則からいかに創発するかを解明することを目指しています。

## 開発の動機とモデル設計思想

### 既存の気候モデルが抱える構造的課題
- **地理的境界条件による現在気候の暗黙的制約**: PFT・土壌・アルベドの空間マップ、処方海洋 *Q* フラックス、地域調整された重力波源やダスト発生源地図は、現在気候の循環・生物地理を外部入力として暗黙に固定している。そのため気候帯や生態系の自律創発の検証や、放射強制・軌道要素が大きく変化する状況（熱帯拡大、緑のサハラ、古気候レジーム遷移など）の表現を制約し得る。
- **積雲パラメタリゼーションのレジーム依存性**: 降水・雲放射フィードバック・テレコネクションは積雲スキームの閉合仮定に強く依存し、熱帯海洋上の深い対流を前提としたスキームでは陸上対流や浅い積雲・層積雲レジームで構造的バイアスが生じやすい。
- **陽的スーパーパラメタリゼーションの計算コストとオフライン ML エミュレータの分布外脆弱性**: 全全球コラムで雲解像モデル（CRM）と独立コラム放射を直接実行すると長期結合 ESM 計算のコストが膨大になる一方、現在気候データで事前学習して重みを固定するオフライン機械学習エミュレータは、急激な 4×CO<sub>2</sub>・古気候・系外惑星レジームで保存則破綻や分布外ドリフトを起こしやすい。
- **構造的不連続と参入障壁**: ホストとサブグリッドで異なる力学コアを結合する不整合、機関照会を要する境界データ、レガシー Fortran、特定スパコン専用実装、散在する設定ファイル、英語限定のドキュメントが研究・教育利用の障壁となっている。

### AOBA の設計思想
- **厳密保存則付き・事前学習不要のオンライン機械学習加速（OSSP）**: AOBA は 2D/3D スーパーパラメタリゼーション、サブコラム ICA/3D-TICA 放射計算、および発雷診断を、**オンライン代理スーパーパラメタリゼーション（`OSSP`: Online Surrogate Superparameterization）** で加速する。空間層化＋認識的不確実性誘導で選んだ教師コラムのみ本物の非静力学 CRM・放射ソルバ・陽的発雷を実行し、残りのコラムは水質量・湿潤エンタルピー・水平運動量・放射フラックス収束を機械精度で厳密保存する軽量残差ニューラル代理モデル（`CRMSelfDistillNet`, `RadSelfDistillNet`, `LightningSelfDistillNet`）で前進させつつ GPU 上でリアルタイムにオンライン学習する。事前学習重みも緯度経度入力も持たないため、急激な 4×CO<sub>2</sub>・氷期・系外惑星へ自動適応し、さらに **逐次シャドウ乖離診断（Shadow Divergence Diagnostics）** により代理モデルと実物理の誤差を常時定量監視できる。
- **最小限の地理的境界条件からの自律創発**: 地表面標高・海底地形（`Earth2014`）、任意の鉱物土性（`SoilGrids`、`use_soil_texture` で切替、`false` 時は一様ローム）、および任意のオゾン気候値（社会経済結合時は地質学的炭化水素盆地を含む）を除き、バイオーム・アルベドの空間マップ型境界データを一切使用せず、気候帯・陸域生態系・森林火災・ダスト・海洋生態系・雲・海洋循環・重力波スペクトルを普遍方程式とグローバルパラメータのみから創発させる。
- **統一マルチスケール基盤と親・子モデルの完全同一力学**: 低解像度 SP 長期気候積分（`enable_superparam = true`）と高解像度直接雲解像計算（`enable_superparam = false`）を単一コードで実行でき、全球ホスト（親）と埋め込み CRM（子）の双方に同一のフラックス保存型完全圧縮性非静力学オイラー方程式・選択式水平配置（既定の Hodge–Helmholtz 結合 A–C 格子 `atmos_grid_mode = "ac"` / `"c"` / `"a"`）・Charney–Phillips 鉛直配置・RK3-HEVI・Zalesak FCT を採用する。
- **自動解像度スケーリングとラップトップ〜スパコン貫通 GPU ポータビリティ**: 格子間隔・時間刻み依存の物理・数値パラメータ（サブグリッド LWC 分散微物理、重調和粘性、発散減衰、Hallberg スケール適応 GM90、Smagorinsky 混合、CFL サブステップ）を稼働メッシュから自動算出する。アクセラレータ自動検知（`cuda` → `mps` → `cpu`）、**全 259 個の単一ソース融合 Metal/CUDA カーネル**、および Super-Block CUDA Graphs により、Apple Silicon ノート PC からクラウド GPU・地球シミュレータ（ES4 A100）まで同一コードで高速実行する。
- **オープン・可読・日英バイリンガル研究基盤**: 現代的で型注釈・文献引用付きの Python 実装、`uv` だけで自動取得・実行できるローカル Gemma 4 推論（`unsloth/gemma-4-E4B-it`）、単一の 564 パラメータ（565 エントリ・25 セクション）TOML レジストリ、日英同期の教科書型ドキュメント、および対話型 Web ワークベンチ `AOBA Studio` を提供する。

> **AOBA 公式ポータル・Web 数式ドキュメント・オンライン ESM 教科書**: モデル公式ホームページ **[https://aoba-esm.dev](https://aoba-esm.dev)** にて、KaTeX 数式描画対応モデルドキュメントリーダー（**[https://aoba-esm.dev/docs/](https://aoba-esm.dev/docs/)**：`formulation` 等をブラウザ上で日英閲覧可能）および全 15 章の日本語教科書『地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装』（**[https://aoba-esm.dev/textbook/](https://aoba-esm.dev/textbook/)**、原稿: [docs/textbook/ESM_Textbook_AOBA.md](docs/textbook/ESM_Textbook_AOBA.md)）を公開しています。
> **記述論文プレプリント**: AOBA の体系的モデル記述論文（プレプリント）は **[https://doi.org/10.21203/rs.3.rs-12146859/v1](https://doi.org/10.21203/rs.3.rs-12146859/v1)** にて公開しています。
> **🤖 AI 生成に関する明記と改善要望の歓迎**: **AOBA モデル本体**（全 Python ソースコード・259 個の融合 Metal/CUDA GPU カーネル・数理定式化仕様書）、**公式ホームページ（[https://aoba-esm.dev](https://aoba-esm.dev)）**、および**全 15 章オンライン ESM 教科書**は**すべて AI によって生成（AI-generated）**されています。バグ報告・数式や物理記述の誤りのご指摘・図版やドキュメントの改善要望・機能提案は **[GitHub Issues](https://github.com/k1bb/aoba/issues)** および **[Pull Requests](https://github.com/k1bb/aoba/pulls)** を通じて歓迎いたします。

## 主要アーキテクチャと機能

1. **オンライン自己蒸留型機械学習加速（`OSSP`：CRM ＋ 対称 ICA 放射 ＋ `SparseCRMPool` ＋ シャドウ診断）**:
   - **教師・生徒オンライン蒸留（`src/aoba/crm_self_distill.py`）**: 空間層化＋認識的不確実性（2-head アンサンブル）により選定された教師コラム群（`1 / crm_distill_stride`、対流記憶を保持する連続滞在ウィンドウ＋50% 永続アンカー群）でのみ本物の 2D/3D 非静力学 CRM および ICA/3D-TICA 放射を実行し、残余コラムを軽量残差 MLP（`CRMSelfDistillNet`, `RadSelfDistillNet`, ハードル型 `LightningSelfDistillNet`）で推論しつつ、GPU 常駐の二層リプレイバッファ（容量を短期 FIFO リング 50% と長期 Vitter リザーバ 50% に分割し、バッチの 75%/25% を各々挿入）から常時オンライン更新します。
   - **厳密保存クロージャとサブグリッド組織化結合**: 緯度経度に依存しない局所熱力学プロファイル、SCVT 移流スカラー対流組織化記憶 *M*<sub>org</sub>、予報日周地表浮力記憶 *M*<sub>B,slow</sub>（Mapes & Neale, 2011; Colin et al., 2019）、および 16 種の周期 2D/3D 地表面不均一性・対流記憶不変量（Moran の *I*、パッチ長スケール *L*<sub>patch</sub>、ρ(SHF, LHF)；Patton et al., 2005）を入力します。選択的 2D 重み減衰と適応学習率を備えた継続学習 AdamW により長期重みノルムドリフトを防ぎつつ、融合 GPU クロージャカーネルがコラム水質量・顕熱/潜熱エンタルピー・水平運動量・サブコラムごとの TOA–大気–地表面放射収支を機械精度で厳密保存し（Beucler et al., 2021）、周期 `SubgridSpatialHead` を通じてゼロ平均コールドプール微気候およびガスト流出を MAML 陸面タイルへ結合します。
   - **教師専用 `SparseCRMPool` と逐次シャドウ乖離診断**: 表面タイルを独立解像する大規模 3D CRM（例：`64 × 16` `RCE_large`）では、`SparseCRMPool` が活性教師スロットのみに 3D CRM 状態メモリを確保します（`~37 GB` → `~0.15 GB`）。`enable_distill_shadow_diag = true` を有効化すると、毎回のオンライン勾配更新直前に教師コラム上で代理モデルをシャドウ評価し、急激な CO<sub>2</sub> 4 倍増などのレジーム遷移におけるホスト大気・陸面タイル双方の out-of-sample 乖離を無バイアスに記録します。
   - **実測スループット**: 全 ESM 要素・保存的水同位体（`enable_water_isotopes = true`）を完全結合した V3 標準本番構成（`AG6z64 + OG7z64`：90 km 高トップ Helmholtz A–C 大気 ＋ `24 × 24` `1.25 km` 3D CRM ＋ 4 タイル `2 × 2` MAML EEO 陸面 ＋ `ocean_stride = 6` Helmholtz B–C 海洋、`FP16` 高速音波力学、`chem_fct_stride = 2`、非同期 OSSP 教師ストリーム、`RRTMGP + 3D-TICA`、`six_class_2m`、予報 O<sub>3</sub>/NO<sub>x</sub>、FlexPFT 海洋 BGC/Fe/O<sub>2</sub>、EVP-ITD 海氷、C/N/火災、エアロゾル；[docs/performance_ja.md](docs/performance_ja.md)）において、単一 NVIDIA A100-40GB 上で既定 `crm_distill_stride = 5121` にて **`16.1 SYPD`**（`122.4 ms/step`）、高速 `stride = 10241` にて **`21.0 SYPD`**（`94.0 ms/step`）、Apple M4 Pro Mac mini（48 GB）上でそれぞれ **`2.75 SYPD`**（`718.7 ms/step`）・**`4.30 SYPD`**（`459.0 ms/step`）を達成しています。より大きな `40 × 40` 3D CRM でも A100 上で **`12.8 SYPD`**（`154.2 ms/step`）、2-GPU 非同期大気・海洋デバイス分割による渦解像 `AG8 + OG9` 構成では **`約 0.5 SYPD`**（90 km 上端 48 層では `約 0.3 SYPD`）で動作します。

2. **直交 C-grid / Helmholtz A–C × Charney–Phillips 統一圧縮性非静力学力学（SCVT ホスト ＋ 2D/3D CRM）**:
   - **全球ホスト力学コア（`src/aoba/scvt_dynamics.py`）**: 球面重心ボロノイ格子（SCVT、`Glevel-4`〜`Glevel-8+`）上で選択式の **Helmholtz 結合 A–C 格子**（`atmos_grid_mode = "ac"`：五角形渦度ノイズを抑えつつ C-grid 分散を維持）、TRiSK C-grid、または共点 A-grid を備え、Charney–Phillips 鉛直配置（`nz = 32`〜`64`、中間圏解像の上端 `z_top = 90 km` まで対応）、平滑化地形追従座標（Klemp, 2011）、RK3-HEVI 鉛直陰解法、正値保存 Zalesak FCT 移流、Lott & Miller (1997) サブグリッド地形性ブロッキング/重力波ドラッグ、およびマップ不要の流れ依存非地形性重力波ドラッグ（`src/aoba/gravity_wave.py`）を統合しています（Ringler et al., 2008, 2010; Thuburn et al., 2009; Skamarock et al., 2012; Gassmann, 2013; Nishizawa et al., 2025）。
   - **埋め込み 3D/2D CRM と乱流階層（`src/aoba/crm.py`, `src/aoba/turbulence.py`）**: 各ホストセルに周期圧縮性非静力学 CRM（V3 標準は等方 3D **`24 × 24`** `1.25 km`、2D カーテンや `40 × 40`・`64 × 16` `RCE_large` まで可変）を埋め込み、陰解法 **MYNN Level 2.5** 境界層乱流（Nakanishi & Niino, 2009）と等方 **Smagorinsky–Lilly** 3D SGS 拡散を結合します。

3. **選択式放射伝達（`four_band` / `ckd` / `ckd_hd` / `rrtmgp` ＋ 3D-TICA）と雲微物理（`one_moment` / `two_moment` / `six_class_2m`）**:
   - **放射伝達**: `rad_scheme` により解析 4 バンド（`four_band`）、16 バンド 50 g点 Correlated-*k*（`ckd`）、111 g点高精細 CKD（`ckd_hd`）、および公式 240 g点 HITRAN / MT\_CKD 4.1 **RRTMGP**（`rrtmgp`, LW 128 + SW 112；Pincus et al., 2019）を切替でき、3D 傾斜独立コラム近似（`enable_rad_3d_tica`；Várnai & Davies, 1999）およびエアロゾル・ダスト・雲・オゾン放射結合に対応します。
   - **雲微物理と選択制発雷**: `microphysics_scheme` により 1 モーメント混相（`one_moment`；Khairoutdinov & Randall, 2003）、2 モーメント雲水/雲氷（`two_moment`）、および 6 クラス 2 モーメント（`six_class_2m`：水蒸気・雲水・雲氷・雨・雪・霰；Morrison et al., 2005; Seifert & Beheng, 2006）を選択でき、自然海塩・硫酸塩・ダスト由来の CCN/INP 活性化および選択制非誘導帯電発雷・LNO<sub>x</sub> 生成（`lightning_scheme = "diagnostic"` `src/aoba/lightning.py` または SCALE-LT 相当 `"explicit_bulk"` 5 種電荷・ポアソン電場・放電 `src/aoba/lightning_explicit.py`；McCaul et al., 2009; Takahashi, 1978; Sato et al., 2019）を備えます。

4. **PFT フリー Two-Leaf C<sub>3</sub>/C<sub>4</sub> EEO 生態系、MAML サブグリッド地形・湖沼、陸域 C/N 凍土、火災、河川ルーティング**:
   - **自律 EEO 植生と熱順化（`src/aoba/biosphere.py`）**: 非直角双曲線最適性光合成（*V*<sub>cmax25</sub>, *J*<sub>max25</sub>, *V*<sub>pmax25</sub>, *R*<sub>25</sub>）、3 本柱熱順化（*T*<sub>growth</sub>, *T*<sub>home</sub>）、陽葉・陰葉閉形式配分、離散樹冠クランピングと最適葉傾斜角、気候適応土壌水分応答 τ(*D*<sub>max</sub>)、最適根圏貯水容量 *S*<sub>R</sub>、冬季凍害を含む自律常緑/落葉比率 *f*<sub>evg</sub>、Lambert-*W*<sub>0</sub> 予報 LAI、および管束水力樹冠高 *h*<sub>c</sub> と解析的粗度サブレイヤ（RSL）を統合します（de Pury & Farquhar, 1997; Prentice et al., 2014; Smith et al., 2019; Scott & Smith, 2022; Wang et al., 2023; Schneider et al., 2025; Zhou et al., 2025）。
   - **MAML 地形・動的湖沼・C/N 循環・火災・河川**: MAML サブグリッド標高微気候ダウンスケーリングおよび TOPMODEL 湿地（`src/aoba/maml_land_subgrid.py`）、`Earth2014` 窪地体積と 2 層 FLake 熱力学によるマップ不要の動的湖沼（`src/aoba/lakes.py`）、5 層凍土熱伝導/Richards 浸透・積雪エージング/BC 暗色化（`src/aoba/surface.py`）、5 層永久凍土 C/N を含む陸域炭素–窒素循環と離散パッチ SPITFIRE 森林火災（`src/aoba/land_carbon.py`）、および Priority-Flood ボロノイ河川・溶存物質ルーティング（`src/aoba/river_routing.py`）を結合します。

5. **独立高解像度 3D z<sup>*</sup> FCT ボロノイ OGCM、EVP-ITD 海氷、FlexPFT 海洋 BGC ＋ O<sub>2</sub>/OMZ、波浪、オフライン深海加速**:
   - **選択式海洋コア（`ocean_mode = "ogcm_3d"` / `"ekman_sw"` / `"prescribed_sst"` / `"ogcm_only"`）**: 独立細格子ボロノイ海洋（`ocean_glevel = 7` 約 56 km、`ocean_nz = 64` 表層 10 m〜5,500 m の `Earth2014` 部分海底ステップ地形）に対応し、選択式沿岸厳密 **Helmholtz 結合 B–C 格子**（`ocean_grid_mode = "bc"`、*W*<sub>e</sub> 随伴二重頂点コリオリ）、厳密 z<sup>*</sup> 自由表面・512 サブステップ GFB 順圧ソルバ、Zalesak FCT トレーサ移流、Roquet (2015) 状態方程式、Hallberg (2013) スケール適応 GM90 ＋ 回転 Redi 拡散、Fox-Kemper サブメソスケール再成層、エッジ直接シア KPP・Ri シア・内部潮汐深海混合、海流相対風応力、表面波浪結合（`src/aoba/ocean_waves.py`）、および C-grid Hollingsworth–Bernoulli 発散減衰（`src/aoba/ocean_ogcm.py`）を実装しています（軽量な 1.5 層エクマン浅水コア `src/aoba/ocean_ekman.py` および AMIP 規定海面水温・海氷境界モード `src/aoba/ocean_prescribed.py` も選択可）。
   - **EVP-ITD 海氷・厳密エンタルピー結合器・10 トレーサ FlexPFT 海洋 BGC**: 5 カテゴリー氷厚分布（ITD）＋ 24 サブサイクルボロノイ弾粘塑性（EVP）力学 ＋ Bitz–Lipscomb エンタルピー熱力学・SNICAR 積雪・融解池（`src/aoba/seaice_evp.py`）、水＋海氷の総エンタルピーを厳密保存する海洋–海氷結合器（`src/aoba/ocean_coupler.py`）、および OMIP/mocsy 2.0 炭酸化学・O<sub>2</sub>/OMZ 及び陸棚底泥脱窒・大気ダスト鉄/LNO<sub>x</sub>/河川溶存物質と結合した **10 トレーサ FlexPFT 海洋生物地球化学**（予報 3 次元溶存鉄・リガンド錯体・海底/側壁底生鉄供給を含む、`src/aoba/ocean_bgc.py`）を備えます。
   - **自己強制オフライン OGCM 深海スピンアップ加速（`scripts/run_offline_ogcm_spinup.py`）**: Phase-1 結合計算の複数年大気フラックスを単独 3D OGCM ＋ FlexPFT BGC ＋ EVP-ITD 海氷へ循環投入し（深海ドリフト `< 0.01 K/century` で自動停止）、数百年〜千年規模の深海・海洋炭素平衡化を大幅に省資源・高速化します。

6. **大気化学・高トップ中間圏・自然エアロゾル・水同位体・動的氷床・古気候/系外惑星拡張**:
   - **予報 3D オゾン・高トップ中間圏・自然エアロゾル・水同位体**: 4 種のオゾンモード（`rcemip`, `latitude_seasonal`, `climatology`, `prognostic` 3D Chapman ＋ HO<sub>x</sub>/NO<sub>x</sub>/ClO<sub>x</sub>/PSC 光化学＋Brewer–Dobson 輸送；`src/aoba/ozone_chemistry.py`）、68 km 超で自動起動する高トップ中間圏物理（非 LTE CO<sub>2</sub>/UV 放射、分子粘性・熱拡散、予報 3D NO<sub>x</sub> ↔ O<sub>3</sub> 結合、夜光雲 NLC；`src/aoba/mesosphere.py`）、4 種の自然エアロゾル（海塩・FlexPFT 結合 DMS/SO<sub>4</sub>・火災 BC/OC・BVOC-SOA；`src/aoba/aerosols.py`）、マップ不要の鉱物ダスト（`src/aoba/dust.py`）、積雪 BC/ダスト暗色化、およびホスト水循環と厳密保存結合された安定水同位体（H<sub>2</sub><sup>18</sup>O, HDO、既定で `enable_water_isotopes = true`；`src/aoba/water_isotopes.py`）を搭載します。
   - **任意の排出量駆動・CMIP7 強制・古気候・系外惑星オプション**: 選択式 CO<sub>2</sub> モード（`constant` / `scenario` / `1pct_co2` / `csv` / `prognostic` 3D 輸送）、非 CO<sub>2</sub> WMGHG・EESC（`ghg_mode`）、LUH2/LUH3 土地利用・灌漑（`enable_lulcc`）、CEDS/CMIP7 人為エアロゾル・窒素沈着（`enable_anthro_aerosols`, `enable_anthro_ndep`）、予報 CH<sub>4</sub>/N<sub>2</sub>O（`src/aoba/trace_gas_cycle.py`）、火山・太陽強制（`volcanic_mode`, `solar_mode`, `cmip7_historical` 対応; `src/aoba/volcanic_solar.py`）、珪酸塩風化とミランコビッチ軌道変動（`src/aoba/planetary_geochem.py`）、加速 Glen 流動則 SIA 動的氷床（`src/aoba/icesheet.py`）、および惑星プリセット（`earth`, `aquaplanet`, `snowball_earth`, `tidally_locked`, `trappist1e`, `mars_like`, `pangaea`；`src/aoba/planetary_presets.py`）を備えます。

7. **内生社会経済・ローカル Gemma 国家統治結合（HESM）**:
   - **厳密保存則 GPU 社会経済・人口コア（`src/aoba/socioecon.py`）**: `enable_socioecon = true` 時（`false` で物理 ESM とビット完全一致）に、地形・環境収容力重み付き球面重心ボロノイ *k*-means 法（Du et al., 1999）で 1–32 カ国を分割します。3 コーホート人口動態と質量保存重力移住、非単調気温・日降水量の TFP レベル損害（Kalkuhl & Wenz, 2020; Kotz et al., 2022）、湿球温度労働限界（Sherwood & Huber, 2010）、5 経路の公衆衛生指数、河川・不圧帯水層からの灌漑取水と MAML 食料・バイオ燃料耕作地配分、USGS 地質堆積盆地に基づく化石燃料埋蔵量とゼロサム燃料貿易収支、Wright 学習曲線付き 6 系統電源資本（`coal`, `oil_gas`, 砂漠アルベド結合付き `solar_pv`, `wind`, `hydro`, `nuclear_firm`；Way et al., 2022）、人口・GDP・エネルギー重み付き交渉発言力 *W*<sub>b</sub>(*t*) と連続的二国間アラインメント／CBAM・関税・技術波及（Nordhaus, 2015）、および機械精度の Π<sub>U</sub> 単体・C/N 保存射影を結合します（詳細数理は [docs/formulation_hesm_ja.md](docs/formulation_hesm_ja.md)）。
   - **ローカル Gemma 4 国家統治（`src/aoba/llm_governance.py`）**: 外部 API 通信不要で自動キャッシュされるローカル Gemma 4（`unsloth/gemma-4-E4B-it`）または決定論 `heuristic` ルールにより、15 の財政・関税・福祉・環境・6 電源・土地利用レバーを年次更新（`domestic_period_yr = 1`）します。各内閣は連続 3 次元のマンデート重み（長期志向・対外開放性・社会再分配）、複数年の政策日誌および検証済み診断アーカイブ、ならびにインフレ・雇用・税負担・健康・災害損壊に反応する有権者支持率フィードバック（Healy & Malhotra, 2009）を保持します。温暖化等の事前ヒントを含まないマクロ・生活レポートから出発し、必要に応じて 9 種の読み取り専用ツール（国内長期統計・分野別物理ログ・他国経済/貿易情報）を呼び出し、`call_international_summit` によるオンデマンド多ラウンド国際サミット（最大 `cop_max_rounds` ラウンド、発言力上位大国優先配置）を開催します。国境線・都市明かり・内閣メモ・サミット議事録は `AOBA Studio` でリアルタイム監視できます。

8. **259 個の単一ソース融合 Metal/CUDA カーネル、平面六角 `AOBA-ARM` / `AOBA-ORM` モード、564 パラメータ一元管理 `AOBA Studio`**:
   - **単一ソース GPU バックエンド**: `kernels.py`・`kernels_ac_grid.py`・`kernels_extra.py`・`kernels_physics.py`・`kernels_esm.py` に記述された **全 259 個の融合 GPU カーネル**が、Apple Silicon（`mps` Metal シェーダー：0B スレッドグループ `stage_fused_simd` CRM カーネルを維持）および NVIDIA GPU（`src/aoba/kernels_cuda.py` による決定論的 Metal→CUDA C++17 自動トランスパイル、24 KB 1-wave SMEM CRM カーネル、Triton 融合）の双方でネイティブ動作し、Super-Block CUDA Graphs 自動キャプチャ/リプレイ（`src/aoba/runtime.py`）と任意 2-GPU 大気・海洋分割によりステップ途中の CPU–GPU 同期ゼロを実現しています。
   - **平面六角ボロノイ `AOBA-ARM` モード**: `domain_mode = "planar_hex"` により、AOBA 標準構成の二重周期領域モデル版を正六角形ボロノイ格子（60°/120° ひし形の Wigner–Seitz 等価正六角形、`planar_dx <= 0` で `glevel` 平均セル面積へ自動整合：例 `32 × 32`・`glevel = 6` で `dx_host = 119.91 km`、`128 × 128 = 16,384` セル・`glevel = 8` で `dx_host = 29.98 km`、同一の差渡し幅 `3,837 km`）上で実行します。標準の TRiSK フリー Helmholtz 結合 A–C ハイブリッド力学コア（`atmos_grid_mode = "ac"`）・64 層 90 km 大気柱・`24 × 24`（28 km リッド）3D CRM・3D TICA RRTMGP・6 クラス 2M 微物理・非山岳重力波抵抗・ランドマーク六角形固定（`pinned_teacher_ids`）OSSP を維持し、一様規定強制の RCE 条件（`o3_mode = "rcemip"`, `CO2 = 348 ppmv`, `SST = 300 K`、エアロゾルなし）のプリセット [`config/presets/sp_rm_rce_32x32.toml`](config/presets/sp_rm_rce_32x32.toml)（非回転 `f = 0`）・[`config/presets/sp_rm_tc_world_32x32.toml`](config/presets/sp_rm_tc_world_32x32.toml)（`20°N` 回転 TC-world, `glevel = 6`）・[`config/presets/sp_rm_tc_world_g8_128x128.toml`](config/presets/sp_rm_tc_world_g8_128x128.toml)（`20°N` 回転 TC-world, `glevel = 8`）と実行スクリプト `scripts/run_sp_rm_rce.py` を備えます。さらに、`AOBA-ESM` / `AOBA-HESM` / `AOBA-AESM` / `AOBA-HR` / `AOBA-EDU` / `AOBA-AGCRM` / `AOBA-ARM` / `AOBA-RCRM`（OSSP なしの陽的領域雲解像、`urban_island` を含む）/ `AOBA-ORM`（閉鎖海盆 β 平面上の B–C ハイブリッド 3D 海洋領域モデル、`double_gyre` / `double_gyre_hr`）を直交分離した `config/modes/` × `config/experiments/` 体系、ScenarioMIP-CMIP7 新7シナリオ（`vl`, `ln`, `l`, `ml`, `m`, `hl`, `h`, `*-ext`, `esm-*`）および LUH3 都市土地利用、オプションの MAML 都市キャノピー / SLUCM-BEM（`enable_maml_urban`, `enable_hesm_urban`）を統合しています。
   - **設定管理・プリセット・標準診断**: 全 25 セクション・**564 ユニークパラメータ（延べ 565 TOML エントリ）** を [`config/aoba_default.toml`](config/aoba_default.toml) に一元化し（日英 100% 物理解説 `src/aoba/param_docs.py`）、**13 本の即実行プリセット**（`config/presets/`）、任意解像度・層数間（例：`AG4 → AG6`）の汎用リスタート再補間（生徒重み再初期化用の `--reset-ossp` 対応）、任意の中間圏 5 クラス TLE 診断（`src/aoba/red_sprites.py`）、30 クラス Köppen–Geiger 気候帯診断（`src/aoba/koppen.py`）、CMIP7 Data Request v1.2 出力（`src/aoba/cmip7_diag.py`）、および対話型 Web ワークベンチ `AOBA Studio`（`scripts/aoba_config_gui.py`）を提供します。

9. **単精度（`float32`）ネイティブ設計と長期保存性・数値安定性対策**:
   - **なぜ単精度ベースか**: Apple Silicon（`mps` はネイティブ `float64` 非対応）や汎用 NVIDIA GPU では倍精度演算が強く制限されます。メモリ帯域律速の流体・物理ソルバを `float32` ネイティブ化することで実効メモリ帯域を 2 倍に高め、ラップトップからクラウド GPU まで高速に実行できます。
   - **単精度誤差・ドリフト・振動対策**: ① 3D 海洋鉛直混合・5 層土壌熱伝導/Richards 浸透における増分・テレスコーピングフラックス差分型三重対角陰解法、② 全大容量リザーバ（海洋水温・塩分・陸域/海洋炭素窒素プール）に対する Neumaier–Kahan 補償加算（`_kahan_add`）、③ 基準値偏差移流および `float64` スケール炭酸平衡・初期静水圧積分、④ 水＋海氷総エンタルピー保存型海面結合、⑤ 高樹冠上の 2Δ*t* 顕熱振動を抑止する *C*<sup>∞</sup> 滑らかな Kalnay–Kanamitsu 陰的バルク輸送係数リミッタ（`src/aoba/surface.py`）、⑥ C-grid Hollingsworth–Bernoulli 発散減衰（`src/aoba/ocean_ogcm.py`）、⑦ `expm1`/`log1p`・Δτ → 0 Taylor 展開・オーバーフロー回避型 Lambert *W*<sub>0</sub>。

## ディレクトリ構成

```text
aoba/
├── README.md                 # プロジェクト概要（英語）
├── README_ja.md              # プロジェクト概要（日本語）
├── config/
│   ├── aoba_default.toml     # 564 パラメータ（延べ 565 エントリ）一元管理 TOML（25 セクション）
│   └── presets/              # 13 本の用途別プリセット（CMIP7 DECK・AOBA-ARM・スピンアップ・古気候）
├── docs/
│   ├── architecture.md       # 支配構成・根拠文献トレーサビリティ仕様書（EN/JA）
│   ├── configurations.md     # 実験構成ガイド・OSSP ＆ GPU 運用指針（EN/JA）
│   ├── development_history.md # 開発履歴・人間–AI協働プロセス記録（EN）
│   ├── formulation.md        # 物理・生物地球化学 数理定式化モデル記述書（EN/JA）
│   ├── formulation_hesm.md   # HESM 社会経済・LLM 統治数理定式化仕様書（EN/JA）
│   ├── performance.md        # 3D CRM RCE レジーム特性と結合 A100/M4 Pro 性能（EN/JA）
│   ├── roadmap.md            # 開発ロードマップ（EN/JA）
│   ├── textbook/             # 日本語 ESM 教科書（全 15 章: https://aoba-esm.dev/textbook/）＆ ベクター SVG 66 点
│   └── assets/               # アイコン ＆ 概念図 SVG 9 点
├── data/                     # Earth2014 地形・検証データ（ローカル専用）
├── src/
│   └── aoba/                 # PyTorch + 259 融合 Metal/CUDA カーネル（全 79 モジュール）
├── tests/                    # 単体・保存則・カーネル・HESM・OSSP 検証スイート（全 59 本）
├── scripts/                  # 結合実行・オフライン OGCM 加速・GUI・可視化ツール
├── notebooks/                # Colab A100/H100 自動再開ノートブック
└── pyproject.toml
```

## クイックスタート

> 初回セットアップから **AOBA Studio**（**EN / JA** 切替）・ノート PC 向け **教育モード**・高速 `glevel = 4` 実行・論文掲載プリセットまでを約 5 分で体験できるガイドは **[TUTORIAL_ja.md](TUTORIAL_ja.md)**（[English](TUTORIAL.md)）を参照してください。

### Python 未導入環境からの最速起動（`uv` 自動環境構築・macOS / Linux 推奨）

Python や PyTorch が入っていない環境でも、[`uv`](https://docs.astral.sh/uv/getting-started/installation/)（単一バイナリ、Homebrew の場合は `brew install uv`）だけ導入すれば、リポジトリ内で以下を実行するだけで **Python 本体（3.11〜3.14 対応、`--python 3.12` や `--python 3.14` 指定可）・隔離仮想環境 `.venv`・PyTorch ほか全依存ライブラリ・Earth2014 地形データ・GPU 自動チューニング・基本検証テスト** まで自動実行され、ブラウザで `AOBA Studio` が立ち上がります（初回のみ数分、2 回目以降は即起動）。

```bash
# 1. 初回セットアップ（Python 3.12 + 依存導入・Earth2014 取得・GPU 自動最適化・検証テスト＆スモークラン）
uv run --python 3.12 setup_aoba.py

# 2. 日英対話型 Web ワークベンチ（AOBA Studio）の起動（ブラウザ言語を自動判定／--lang en または --lang ja で明示指定可）
uv run --python 3.12 scripts/aoba_config_gui.py
```

### 既存の Python（>= 3.11）環境から実行する場合

```bash
# 1. 一括セットアップ（依存確認・Earth2014 地形データ取得・GPU 自動チューニング・コアテスト＆スモークラン）
python setup_aoba.py

# 2. 日英対話型 Web ワークベンチ（AOBA Studio）の起動（--education 指定で教育モード直接起動）
python scripts/aoba_config_gui.py

# 3. CUI での結合計算実行（無指定時は config/aoba_default.toml の標準 AG6+OG7 piControl を実行）
python -u scripts/run_aoba.py
python -u scripts/run_aoba.py --config config/presets/earth_g4z64_g7z64_all_esm_spinup.toml
python -u scripts/run_aoba.py --config config/presets/cmip7_deck_abrupt4xco2.toml
python -u scripts/run_aoba.py --config config/presets/paleo_g6z64_g7z64_all_esm_green_sahara_6ka.toml
# （任意）チェックポイント再開時に --reset-ossp を指定すると OSSP 生徒重みを初期化し最新クロージャでクリーンに再ウォームアップ可能

# （任意）自己強制オフライン 3D OGCM + FlexPFT BGC + EVP-ITD 深海スピンアップ加速
python -u scripts/run_offline_ogcm_spinup.py \
  --coupled-dir ~/aoba_outputs/<phase1_run> \
  --out-dir ~/aoba_outputs/<phase2_offline> \
  --years 1000 --stop-deep-drift 0.01

# （任意）editable インストールまたは開発者向け全 46 スイート実行
pip install --no-build-isolation --no-deps -e .
pytest tests/
```

## 計算出力フォーマット

- **ネイティブ `Zarr v3` 入出力**: モデル本体のヒストリ出力・CMIP7 診断・リスタートチェックポイント・事前計算メッシュはすべて **CF-1.11 / UGRID-1.0 準拠の `Zarr v3 (.zarr)`** に統一し、デフォルトで `~/aoba_outputs`（環境変数 `AOBA_OUTPUT_DIR` で変更可）に保存します。外部解析ツール（`cdo`, Panoply 等）向けの `NetCDF4 (.nc)` 変換は `scripts/zarr_to_netcdf.py` で行います。

## 検証ベンチマークとモデル構成階層

- **単一カラム RCE テストベッド（`scripts/run_rce.py`）**: 1 ホストカラムに 3D C-grid / Charney–Phillips HEVI CRM、MYNN 2.5 / RSL 乱流、選択式放射、Two-Leaf C<sub>3</sub>/C<sub>4</sub> EEO 陸面・スラブ海洋を結合した放射対流平衡（Wing et al., 2018）。
- **全球力学コアベンチマーク（`scripts/run_held_suarez.py`）**: `Earth2014` 平滑化実地形を備えた全球 SCVT ボロノイ C-grid（TRiSK）＋ Charney–Phillips HEVI ホストコアによる Held–Suarez 検証（Held & Suarez, 1994）。
- **OSSP オンライン自己蒸留 ＆ レジーム遷移シャドウ検証**: `piControl`（284.3 ppmv）から `abrupt-4×CO2`（1137.2 ppmv）への遷移におけるホスト大気・陸面タイル双方の逐次シャドウ乖離（`enable_distill_shadow_diag = true`）および 30 クラス Köppen–Geiger 気候帯創発（Beck et al., 2018, 2023）の定量評価。
- **マルチスケール・惑星応用実験**: 水惑星ジェット創発、HighResMIP 級 `AG6z64 + OG7z64` 全 ESM 結合計算、中期完新世「緑のサハラ」／氷期サイクル、潮汐固定系外惑星シミュレーション。

## 公式ポータル・Web 数式ドキュメント・オンライン ESM 教科書・プレプリント

- **AOBA 公式ホームページ**: **[https://aoba-esm.dev](https://aoba-esm.dev)**（日英バイリンガル）
- **KaTeX モデルドキュメントリーダー**: `formulation`・`formulation_hesm`・`architecture`・`configurations`・`performance` 等の全数式をブラウザ上で鮮明に閲覧できる Web リーダーを **[https://aoba-esm.dev/docs/](https://aoba-esm.dev/docs/)** にて公開しています。
- **オンライン ESM 教科書**: AOBA を用いて気候・生態系・物質循環・社会経済の数理と実装を第一原理から体系的に学べる全 15 章の日本語教科書『地球システムモデル入門 — AOBA で学ぶ気候・生態系・物質循環の数理と実装』を **[https://aoba-esm.dev/textbook/](https://aoba-esm.dev/textbook/)** にて公開しています（原稿: [docs/textbook/ESM_Textbook_AOBA.md](docs/textbook/ESM_Textbook_AOBA.md)）。
- **記述論文（プレプリント）**: AOBA のモデル構造および検証ベンチマークをまとめた技術論文プレプリントは **[https://doi.org/10.21203/rs.3.rs-12146859/v1](https://doi.org/10.21203/rs.3.rs-12146859/v1)** から閲覧できます。

```bibtex
@article{Hashimoto2026AOBA,
  title   = {AOBA: Ab initio Ocean--Biosphere--Atmosphere Earth System Model},
  author  = {Hashimoto, Keiichi},
  year    = {2026},
  doi     = {10.21203/rs.3.rs-12146859/v1},
  url     = {https://doi.org/10.21203/rs.3.rs-12146859/v1}
}
```

## AI 生成に関する明記と改善要望（コントリビューション）

本リポジトリの **AOBA モデル本体**（ソースコード・GPU カーネル・数理定式化ドキュメント群）、**公式ホームページ（[https://aoba-esm.dev](https://aoba-esm.dev)）**、および**オンライン教科書（[https://aoba-esm.dev/textbook/](https://aoba-esm.dev/textbook/)）**は、すべて AI によって生成されています。

物理過程・数式導出・数値スキームの誤りのご指摘、図版や解説の改善要望、バグ報告、および新機能のご提案を歓迎しております。**[GitHub Issues](https://github.com/k1bb/aoba/issues)** での起票、**[Pull Requests](https://github.com/k1bb/aoba/pulls)** の送信、またはオンライン教科書右上の「📝 改善要望」トレイからの Issue 送信をぜひご活用ください。

設計上の不変条件・GPU 性能および CUDA Graph の留意点・数値精度規約・テストスイート実行手順については **[CONTRIBUTING_ja.md](CONTRIBUTING_ja.md)**（[English](CONTRIBUTING.md)）および **[AGENTS.md](AGENTS.md)** を参照してください。

## ライセンス

MIT License. Copyright (c) 2026 Keiichi Hashimoto.
