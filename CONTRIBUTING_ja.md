# AOBA コントリビューションガイド

本ガイドは、外部コントリビューターおよびレビュアーが AOBA の科学的不変条件・GPU 性能ルール・数値精度対策・ドキュメント規約・テストスイートを確認し、安全に変更・検証できるようにまとめたものです。英語版は [CONTRIBUTING.md](CONTRIBUTING.md) を参照してください。

規模の大きい変更に着手する前に、GitHub 上の固定（Pinned）Tracking Issue を確認し、進行中のブランチや編集対象ファイルの重複を把握してください。

## 1. 科学的・アーキテクチャ上の不変条件

`src/aoba/` への変更は、以下の基本原則を守る必要があります。

- **地理的境界条件の最小処方**：表面地形・海底地形・氷床形状（`Earth2014`）およびオプションのオゾン気候値を除き、空間的に固定された地理マップ（PFT 分布、土壌・アルベド参照マップ、海洋 $Q$-flux、地域別ダスト・エアロゾル排出インベントリ、緯度調整済み非地形性 GWD テーブル等）を導入しないでください。気候帯・大循環・雲・生態系は物理方程式とグローバルパラメータから自律的に創発させます。
- **積雲パラメタリゼーションレスと親子統一定式化**：従来の積雲パラメタリゼーションは導入しません。全球ホスト（親）と埋め込み CRM（子）は同じ圧縮性非静力学離散化（直交 Arakawa C 格子／A–C ハイブリッド、Charney–Phillips 鉛直スタッガリング、RK3-HEVI、Zalesak FCT、共通物理過程）を使用します。
- **解像度自動スケーリング**：水平・鉛直格子間隔（$\Delta x$, $\Delta x_{\mathrm{CRM}}$, $\Delta z$）や時間刻み（$\Delta t$）に依存するパラメータは、アクティブなメッシュ幾何・時間刻みからスケール則で自動導出します（超粘性 $\nu_4$、Hallberg GM90 減衰、Smagorinsky 混合、サブグリッド自動変換分散、CFL サブステップ数など）。単一の `glevel` や `crm_dx` 向けに調整した固定定数を直書きしないでください。
- **単一コードベースのハードウェア可搬性**：自動バックエンド選択（`cuda` → `mps` → `cpu`）を維持し、特定 HPC 専用コードへロックインしないでください。
- **標準 I/O 形式**：モデルの履歴出力・リスタート・前処理済みメッシュ／境界キャッシュは CF/UGRID 準拠の Zarr v3（`.zarr`）を使用します。NetCDF4 変換は独立した後処理ユーティリティで行います。
- **ローカルデータの保護**：大規模データセットや文献 PDF、一時出力（`data/`, `references/`, `scratch/` 等）はコミットしないでください。
- **OSSP 機械学習サロゲートの設計原則**：オンライン自己蒸留サロゲート（CRM・放射・雷および将来の ML コンポーネント）は以下の 4 原則を守ってください。
  1. **補正係数を一切使わない**：サロゲート出力に対する後付けの乗算／加算バイアス補正、EMA ゲイン再スケーリング、シャドーマップ補正などは導入しないでください。期待値の無バイアス性は、無バイアスな学習サンプリング（例：一様 `base_cohort` マスク）、学習・推論特徴量の完全一致、および適正スコアリング則の損失関数によって直接達成します。
  2. **数週間での追従と長期記憶の両立**：適応学習率や OOD トリガーにより、新しい気候状態・強制・季節レジームへおおよそ 2〜4 週間で追従させると同時に、季節やリスタートをまたいで永続化される層化／リザーバ・リプレイを保持し、既知レジームの再訪時に再学習ラグが生じないようにします。
  3. **クロージャに頼りすぎない（保存則・実現可能領域に限定）**：サブグリッド物理を解析的クロージャ式に肩代わりさせないでください。クロージャは厳密な物理保存則および物理的実現可能性の制約（質量・水物質・エンタルピー／湿潤静的エネルギー・運動量・放射エネルギー境界・非負性・厳密な物理的不在ガード等）のみに限定し、非線形なサブグリッド物理は 3D Teacher CRM からニューラルネットワーク自身に学習させます。
  4. **クロージャに恣意的なパラメタを入れない**：エントレインメント率、相対湿度閾値、自動変換指数、雲底以下蒸発率、ライミング閾値などの従来型パラメタリゼーションに相当する経験的・恣意的パラメータを ML クロージャ内に埋め込まず、普遍的物理定数と厳密な保存恒等式のみを残してください。

## 2. GPU 性能と CUDA Graph の留意点

AOBA は GPU（CUDA および Apple Silicon MPS）上で高解像度の長期気候積分を行います。ホスト CPU オーバーヘッド増大や CUDA Graph 再キャプチャは計算速度の直接的な低下を招きます。

- **ホットパスでの Python ループ禁止**：`step_aoba_model` 内および毎ステップ実行される計算において、格子セル・鉛直層（`for k in range(nz)`）・トレーサー／エアロゾル種・ITD カテゴリ・ニュートン反復・高頻度サブサイクル（`for _ in range(n_sub)`）に対する Python ループを書かないでください。代わりに以下を使用します：
  1. 層・種・カテゴリ方向にバッチ化／ベクトル化されたテンソル演算
  2. `src/aoba/kernels*.py` 内の単一ソース融合 Metal/CUDA カーネル（`src/aoba/kernels_cuda.py` 経由で自動トランスパイル）
- **ステップ途中の CPU–GPU 同期禁止**：ホットパス内で GPU テンソルに対して `.item()`, `.cpu()`, `.tolist()`, `.numpy()` や Python の条件分岐（`if tensor > ...`）を行わないでください。診断量は GPU テンソル上に蓄積し、ログ出力・診断・チェックポイント境界のみで同期します。
- **CUDA Graph 互換性**：時間ステップ間でテンソル形状と状態バッファのメモリアドレスを固定してください。キャッシュ済み強制値・リスタート・オンライン蒸留バッファは属性の差し替えではなくインプレース `.copy_()` で更新し、再キャプチャを防ぎます。
- **単一ソース Metal → CUDA カーネルの検証**：`src/aoba/kernels*.py` の MSL シェーダーを編集した際は、必ず `transpile_metal_to_cuda` が成功し有効な C++/CUDA バインディングが生成されることを確認してください（第 5 節参照）。トランスパイラ未対応の MSL 構文は避けてください。
- **インターフェースの後方互換性**：共有配列や診断レイアウトは極力後方互換を維持してください（例：`WATER_FLUX_PLANES` へ新規プレーンを追加する場合は末尾に追記し既存インデックスを変更しない、新物理過程は既定値安全な設定スイッチで制御する）。

## 3. 数値精度と時間積分スキームの制約

メモリ帯域幅効率を最大化するためコア時間積分は `float32` を基本としますが、桁落ち・丸め誤差・計算不安定を防ぐ対策が必須です。

- **`float32` 精度保護**：
  - 陰的トリダイアゴナル鉛直拡散は、極小係数で `1.0f + c/h == 1.0f` となる保存誤差を避けるため、インクリメント／フラックス差分形式（`(I + L) dq = -L q` とテレスコーピング再構成）を使用します。
  - 大容量リザーバー（海洋 `T`/`S`、混合層熱、陸域・海洋炭素／栄養塩プール）の緩やかな傾向項には Neumaier/Kahan 補償加算（`_kahan_add`）を使用します。
  - 引き算による桁落ちが生じ得る箇所ではアノマリ形式移流（`q - q_ref`）および `float64` スケール平衡計算（炭酸系等）を使用します。
  - 静水圧／基準場の初期化と全球診断リダクションは `float64` で行います。
  - 微小光学的厚さや指数減衰には `expm1` / `-torch.expm1(-k * dt)` や `log1p` 等の厳密・テイラー展開形式を使用します。
- **1 次陽的 Forward Euler の禁止**：振動・移流・分散・コリオリ・波動・硬い（stiff）傾向項に対し、`x += dt * f(x)` 形式の陽的 Forward Euler を使用しないでください。演算子に応じて以下を選択します：
  - 移流・波動・コリオリ：3 段 Wicker–Skamarock RK3 / RK3-HEVI
  - トレーサー輸送：Zalesak FCT フラックス形式
  - 硬い抵抗・拡散・沈降：半陰解法または陰解法（`(I + dt * L)`）
  - 線形緩和・崩壊・除去：厳密指数積分（`-expm1(-k * dt)`）
- **上限・下限ガード駆動の禁止（定式化上の律速と緊急安全弁の峻別）**：傾向項や ML クロージャ内で `max`, `min`, `clamp`/`clip` および有界活性化の上下限を使用できるのは、物理・化学・生態・厳密保存則そのものを表す場合（例：Farquhar 光合成の律速 $\min(A_c, A_j, A_p)$、質量・エネルギー分配比 $f \in [0, 1]$、濃度・質量の非負性 $q \ge 0$、熱力学第二法則に基づく放射境界、FCT のクーラン空化制限）のみです。数値安全弁（`exp` のオーバーフロー／アンダーフロー防止、`isfinite` 検査、極端なマッハ破綻限界等）は、強い対流や温暖・古気候・惑星気候を含む到達可能な物理領域から十分遠くに配置し、通常積分でほぼ発動しない（ヒット率 ~0%）最後の非常弁として機能させてください。恣意的なマジックナンバー上限（例：$q_v$、降水・雲物質、$|w|$ の固定上限）で極端値を切り捨てたり保存則を壊したりしてはならず、状態変数・傾向項・ML サロゲート出力が定常的に上下限へ張り付いている場合は、物理経路の欠落・定式化不備・CFL 破綻などの根本バグとして原因を修正してください。

## 4. パラメータ登録・典拠文献管理と日英ドキュメント同期

- **パラメタのハードコード禁止（TOML 単一ソース原則）**：物理・化学・生態・社会経済・数値スキームの調整可能パラメタを `src/aoba/*.py` や `src/aoba/kernels*.py` にリテラル直書きしないでください。リテラルとして許容するのは普遍的な数学・物理定数（$\pi$, $R^*$, $\sigma_{\mathrm{SB}}$, $N_A$ 等）、配列次元・構造インデックス、純粋な数値安全下限（`1e-12` 等）のみです。調整可能パラメタは Python 演算子および融合 Metal/CUDA カーネルへ引数経由で渡し、有効なスキームから参照されない死蔵 TOML キーを残さないでください（特定スキーム専用キーは `param_docs.py` に適用スキームを明記）。
- **パラメータの中央登録**：新しいグローバル調整パラメータを追加する際は、以下 3 箇所すべてに登録してください：
  1. `config/aoba_default.toml`
  2. `src/aoba/params.py`（`AOBAConfig`）
  3. `src/aoba/param_docs.py`（日英 `en` / `ja` の物理的説明：意味・単位・増減時の影響・有効な選択肢。列挙型モードは AOBA Studio の `<select>` ドロップダウンとして公開）
  `tests/test_params_and_gui.py` が説明網羅率 100% を自動検証します。
- **科学的根拠の明示と典拠文献一覧 CSV（`docs/references.csv`：モデル＋教科書 SSOT）**：根拠のない独自の計算式や野良コードは導入しないでください。すべての物理・化学・生態・社会経済・数値スキームおよびパラメタリゼーションは、次のいずれかを満たす必要があります：
  1. 既存研究に基づく場合：ソースコードのコメント・定式化ドキュメント・`docs/references.csv` に原著文献を明記する（未確認の DOI や書誌情報を捏造せず、`python scripts/sync_references.py` で教科書の `## 参考文献` を再生成する）。
  2. 新規の第一原理的実装である場合：物理的・数理的導出、仮定、および妥当性検証の結果をソースコードのコメント・定式化ドキュメント・PR 説明に明記する。
  `docs/references.csv` はモデルと教科書の単一ソースであり、CSV 整合性と同期一致は `tests/test_references.py` で自動検証します。
- **日英ドキュメントの同期**：英語版と日本語版（`docs/formulation.md` と `docs/formulation_ja.md`、`docs/architecture.md` と `docs/architecture_ja.md`、`README.md` と `README_ja.md` など）を同期して更新してください。
- **式番号と相互参照**：日英の定式化ドキュメント間で節ごとの式番号（`\tag{S.N}`）を一致させ、ソースコードのコメントに原著文献と AOBA 式番号の両方を記載します（例：`# AOBA Formulation Eq. (10.4h); Author (Year)`）。
- **簡潔で自己完結した記述**：ドキュメントやコードコメントには、メタ的な前置きや開発履歴・内部議論の言い回しを書かず、直接的な科学的・技術的記述のみを残してください。

## 5. テストスイートと検証手順

### セットアップ

```bash
python -m pip install -e .
python -m pip install pytest
```

### 高速 CPU チェック（GitHub Actions CI と同一構成）

PR 作成前に以下を実行してください（CPU で 1 分未満で完了します）：

```bash
pytest -q \
  tests/test_provenance.py \
  tests/test_params_and_gui.py \
  tests/test_references.py \
  tests/test_mps_co2_safeguards.py \
  tests/test_aerosol_wet_removal.py \
  tests/test_radionuclides_and_aerosol_budget.py

pytest -q tests/test_cuda_kernels.py -k "test_transpiler_and_pytorch_cpp_binding_syntax"
```

### 領域別テスト一覧

変更対象に応じて該当するテストを実行してください。

| 対象領域 | テストファイル |
| --- | --- |
| バージョン・メタデータ整合性 | `tests/test_provenance.py` |
| パラメータ・TOML 登録・AOBA Studio | `tests/test_params_and_gui.py`, `tests/test_gui_modes_and_graceful_stop.py` |
| 典拠文献 CSV・教科書同期 | `tests/test_references.py` |
| Metal → CUDA トランスパイラ・CUDA Graph | `tests/test_cuda_kernels.py`, `tests/test_cuda_streams_and_graphs.py`, `tests/test_esm_kernels.py` |
| エアロゾル・湿性除去・放射性核種 | `tests/test_aerosol_wet_removal.py`, `tests/test_radionuclides_and_aerosol_budget.py`, `tests/test_natural_aerosols.py`, `tests/test_phase2_trophic_pico_mam4.py` |
| 水同位体 | `tests/test_water_isotope_budget.py` |
| 大気力学コア・3D CRM・雲微物理 | `tests/test_atmos_ac_grid.py`, `tests/test_3dcrm_fast.py`, `tests/test_microphysics_2m.py`, `tests/test_phase1_crm_rce.py` |
| OSSP オンライン自己蒸留 | `tests/test_ossp_speedups.py`, `tests/test_crm_self_distill.py`, `tests/test_rad_distill_consistency.py` |
| 海洋 OGCM・海氷・海洋 BGC | `tests/test_ocean_ogcm.py`, `tests/test_ogcm_fct_zstar.py`, `tests/test_seaice_evp.py`, `tests/test_ocean_bgc_flexpft.py`, `tests/test_orm_double_gyre.py` |
| 放射・オゾン・雷・COSP 衛星シミュレータ | `tests/test_radiation_ckd.py`, `tests/test_rrtmgp_radiation.py`, `tests/test_explicit_lightning.py`, `tests/test_satellite_sim.py`, `tests/test_mesosphere_sprites_o3.py` |
| 陸域生態系・都市キャノピー・河川・HESM | `tests/test_land_carbon.py`, `tests/test_theme_h_urban.py`, `tests/test_river_routing.py`, `tests/test_socioecon_hesm.py` |
| 領域・平面構成 | `tests/test_planar_sp_rm.py`, `tests/test_iter08_km_teleconnection.py` |
| 結合保存性・総合テスト | `tests/test_universal_esm_suite.py`, `tests/test_universal_restart_remap.py` |

注意：`tests/test_crm_self_distill.py` には計算量の大きい CPU テストが含まれます。GPU 環境での短時間検証では `-k` で GPU 対象テストに絞って実行してください。

### ホットパス変更時の性能・パリティ確認

`step_aoba_model` 内で実行される演算子を変更した場合は、以下も確認してください。

1. 変更した演算子の CPU と GPU（`mps` または `cuda`）間の数値一致（未初期化バッファやエイリアシングがないこと）。
2. 定常積分速度（`run_aoba.py` ログの `s/d`）が劣化せず、意図しない CUDA Graph 再キャプチャが発生しないこと。
3. 長寿命リザーバーやトレーサーを変更した場合は、複数ステップにわたる非負性・有限性・ゼロ強制保存性。

## 6. Pull Request の進め方

1. リポジトリをフォークし、`main` からトピックブランチ（`feat/<topic>`, `fix/<topic>`, `perf/<topic>`, `docs/<topic>`）を作成します。
2. 変更範囲を絞り、固定（Pinned）Tracking Issue の進行中作業との干渉があれば記載してください。
3. PR テンプレート（`.github/PULL_REQUEST_TEMPLATE.md`）のチェックリストを埋め、実行したテストコマンドと検証バックエンド（`cpu` / `mps` / `cuda`）を明記してください。
4. バグ修正や既定挙動を変える物理更新では、予想される定量的影響および既存リスタート／診断出力との後方互換性について補足してください。
