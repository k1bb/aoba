# AOBA 開発ロードマップ

> **言語 (Language)**: [English (roadmap.md)](roadmap.md) | 日本語

本ロードマップでは、現在の AOBA 結合地球システムモデル基盤（90 km 中間圏対応の統一 SCVT 非静力学力学、オンライン代理スーパーパラメタリゼーション `OSSP`、122 個の単一ソース Metal/CUDA カーネル、`RRTMGP + 3D-TICA`、6 クラス 2 モーメント微物理、予報 3D $\mathrm{O}_3$/$\mathrm{NO}_x$、独立高解像度 64 層 $z^*$ FCT `OG7` 海洋、EVP-ITD 海氷、FlexPFT 海洋 BGC ＋ $\mathrm{O}_2$/OMZ、自律 EEO 生態系＋陸域 C/N/火災＋MAML 地形/湖沼、自然エアロゾル、ダスト、水同位体、CMIP7 Zarr v3 出力）の上で進める今後の検証マイルストーン・マルチ GPU 並列化・次世代物理拡張を整理します。

---

## 1. 数百年規模平衡スピンアップと本番 `piControl` / `abrupt-4×CO2` 評価

当面の最優先マイルストーンは、全 17 の濃度駆動 ESM 要素を有効化した完全結合実験キャンペーン（`earth_g4z64_g7z64_all_esm_spinup.toml` → `earth_g6z64_g7z64_all_esm_flagship.toml`）の完遂と定量評価です。
- **3 段階加速平衡スピンアップ**: Phase 1 の `AG4z64 + OG7z64 ALL-ESM` 結合計算（約 15 年）、Phase 2 の自己強制オフライン `OG7z64 + FlexPFT BGC + O₂/OMZ + EVP-ITD` 深海平衡化（`scripts/run_offline_ogcm_spinup.py`、深海ドリフト `< 0.01 K/century` で自動停止）、および Phase 3 の結合再平衡化（約 20 年）を経て、汎用異格子再補間（`AG4 → AG6`）による検証・微調整ののち、`AG6z64 + OG7z64` で本番 **`piControl` 10 年 ＋ `abrupt-4×CO2` 10 年**を実行します。
- **逐次 OSSP レジーム遷移検証**: 急激な $4\times\mathrm{CO}_2$ 昇温前後におけるホスト大気・陸面タイル双方のシャドウ乖離（`enable_distill_shadow_diag = true`）を定量化し、事前学習重みなしで保存則と気候感度を維持したオンライン適応性能を実証します。
- **観測・CMIP 比較評価**: 季節平均降水・OLR・雲分布、30 クラス Köppen–Geiger 気候帯、自律 $\mathrm{C}_3/\mathrm{C}_4$/LAI/樹冠バイオーム、AMOC/ACC/OMZ 海洋構造、およびオゾン分布を ERA5・CERES EBAF・GPCP・MODIS・WOA23・CMIP6/7 アンサンブルと比較評価します。

---

## 2. 統一格子解像度階層とマルチ GPU 並列化

現行 AOBA は 122 融合カーネルと Super-Block CUDA Graphs により単一 GPU（Apple Silicon `mps` / NVIDIA A100・H100 `cuda`）のメモリ帯域を飽和させており、1 GPU（A100）で 3D `8×8` `OSSP + OG7` を **`~25.4 SYPD`**、全 17 要素 `AG4z64 + OG7z64 ALL-ESM` を **`~10.0 SYPD`** で実行できます。さらに渦解像海洋（`OG8–OG9`）および全球直接雲解像（`1 × 1`, `G10–G11`）へ展開するため、2 段階のマルチ GPU 並列化を計画しています。

| 格子レベル | 全球セル数 | 格子間隔 $\Delta x$ | 結合・海洋レジーム | 想定並列構成 |
|---|---:|---:|---|---|
| **Glevel-4 / 5** | 2,562 / 10,242 | 約 448 / 224 km | 高速 OSSP スピンアップ・探索的結合 ESM | 1 GPU（Mac MPS / A100） |
| **Glevel-6** | 40,962 | 約 112 km（約 1.0°） | 本番 HighResMIP 級超パラメータ化 ESM | 1 GPU（A100/H100） |
| **Glevel-7** | 163,842 | 約 56 km（約 0.5°） | 渦許容海洋（`OG7z64`）、赤道潜流・ENSO・主要海峡 | 1 GPU（独立海洋） / Stage 1 |
| **Glevel-8** | 655,362 | 約 28 km（約 0.25°） | 低〜中緯度中規模渦許容海洋と鮮明な SST 前線 | Stage 1–2（4–8 GPUs） |
| **Glevel-9** | 2,621,442 | 約 14 km（約 0.125°） | 中緯度渦解像海洋および全球嵐許容（`1 × 1`） | Stage 2（多ノード NCCL/MPI） |
| **Glevel-10 / 11** | 1,050 万 / 4,190 万 | 約 7.0 / 3.5 km | 全球直接雲解像（`1 × 1`）DYAMOND / MJO 実験 | Stage 2（多ノード NCCL/MPI） |

1. **Stage 1 — ノード内コラム並列化（NVLink 上の `torch.distributed`）**: 水平ハロー通信を要しない独立コラム物理（教師 CRM・放射・微物理・MAML 陸面タイル）を同一ノード内 4〜8 GPU に分散し、大規模 3D `RCE_large` CRM や `Glevel-7` 大気を線形スケールさせます。
2. **Stage 2 — SCVT 水平領域分割（MPI / NCCL ハロー通信）**: SCVT セルを複数ノードに分割してホスト力学・FCT トレーサ・3D OGCM・EVP 海氷を 1〜2 リングのハロー交換で並列化し、単一 GPU メモリ上限（`80 GB` 超）を超える `Glevel-8`〜`11` を実現します。

---

## 3. 次世代物理・生物地球化学拡張候補

現行の 17 要素 ESM をさらに拡張する候補過程は以下の通りです。
- **陸域リン循環とサイズ構造植生デモグラフィ**: 現行の C–N 循環に無機・有機土壌リン循環を追加して熱帯林の栄養塩制限を精緻化するとともに、樹高・齢級構造競争および水力干ばつ枯死を導入する。
- **モーダルエアロゾル微物理**: 現行の 4 種質量エアロゾル（海塩・硫酸塩・BC・OC/SOA）およびダストを、核形成・凝集・内部混合・硫酸被覆ダスト INP エージングを扱う対数正規モード表現へ拡張する。
- **棚氷下部海洋空洞と氷山漂流結合**: 既存の動的 SIA 氷床および 3D $z^*$ OGCM に浮遊棚氷底面融解と氷山漂流・淡水放出を結合し、ハインリッヒイベントや南極氷床後退の過渡応答を再現する。
- **メタン酸化水蒸気生成と詳細ハロゲン・対流圏 $\mathrm{VOC}-\mathrm{NO}_x-\mathrm{O}_3$ 化学–QBO 結合**: 実装済みの 90 km 高トップ中間圏（`src/aoba/mesosphere.py`：非 LTE 放射・予報 $\mathrm{NO}_x \leftrightarrow \mathrm{O}_3$・夜光雲）を基盤に、メタン酸化由来の成層圏水蒸気生成および詳細なハロゲン・対流圏 $\mathrm{VOC}-\mathrm{NO}_x-\mathrm{O}_3$ 化学を統合する。
- **排出量駆動の数万年古気候・氷期サイクル実験**: 実装済みのミランコビッチ軌道モジュール、珪酸塩風化、予報 3D $\mathrm{CO}_2/\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$、動的 SIA 氷床、および動的湖沼を統合し、10 万年規模の氷期–間氷期遷移実験を展開する。
