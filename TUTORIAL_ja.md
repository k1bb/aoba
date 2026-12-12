# AOBA v1.1.5 対話的クイックスタート・チュートリアル

本チュートリアルでは、手元のパーソナルコンピュータ（ユニファイドメモリ 16 GB 以上の Apple Silicon Mac、VRAM 12 GB 以上の NVIDIA CUDA GPU 搭載 Linux/Windows マシン、または低解像度デモ用の CPU 環境）において、新規クローンから約 5 分以内に結合地球システムモデル AOBA と **AOBA Studio** を起動して対話的に操作する手順を示します。

---

## 動作環境

- **Python ≥ 3.11**（または [`uv`](https://docs.astral.sh/uv/getting-started/installation/)）
- 初回セットアップ時に公開データ `Earth2014`（5 分角全球地形・海底地形バイナリ 4 本、合計約 74 MB）および必要な Python パッケージ（`torch`, `numpy`, `scipy`, `xarray`, `zarr`, `netcdf4`, `matplotlib`, 任意の `cartopy`）を自動取得・検証するためのネットワーク接続。

---

## Step 1: 初期セットアップ・GPU 判定・Earth2014 境界データ自動取得（約 2 分）

`v1.1.5` タグをクローンし、リポジトリ直下でブートストラップスクリプトを実行します。

```bash
git clone --branch v1.1.5 https://github.com/k1bb/aoba.git
cd aoba
python setup_aoba.py --install-deps --skip-autotune --skip-tests
```

*（Python 未導入環境で `uv` を使う場合は、`python` を `uv run --python 3.12` に置き換えてください。）*

このコマンド 1 つで以下が自動実行されます：
1. 不足パッケージの導入と GPU バックエンド判定（Apple Silicon 上の `mps`、NVIDIA GPU 上の `cuda`、または `cpu`）。
2. 4 本の 5 分角 `Earth2014` バイナリ（`SUR2014`, `ICE2014`, `TBI2014`, `BED2014`）の `data/boundary/earth2014_5min/` への自動ダウンロード。
3. AOBA Studio 用 SCVT G0–G6 プレビューアーカイブ（`scvt_preview_meshes.npz`）の事前生成。
4. 6 時間分の結合 `Glevel-3` スモークランおよび **Zarr v3** 出力検証。

デバイス固有の Metal/CUDA カーネル自動チューニングと単体・保存則テストスイートもまとめて実行する場合は、スキップフラグを外して実行します（約 3〜5 分）：

```bash
python setup_aoba.py
```

---

## Step 2: AOBA Studio 対話型 3D ワークベンチの起動（10 秒未満）

433 パラメータ一元管理 TOML ファイルを指定して Web GUI を起動します：

```bash
python scripts/aoba_config_gui.py --toml config/aoba_default.toml
```

端末に表示されるローカル URL（`http://127.0.0.1:8765`）をブラウザで開きます。初期表示言語はブラウザの言語設定に応じて日英が自動選択されるほか（`--lang en` / `--lang ja` または URL クエリ `?lang=en` / `?lang=ja` での明示指定も可）、右上の **EN / JA** 切替ボタンから UI・ツールチップ・全 433 パラメータ解説・理論ドキュメントの日英表示をリアルタイムで切り替えられます。

---

## Step 3: ライブ結合シミュレーションの対話的体験（約 2 分）

### A. 教育モード（Education Mode：ラップトップで即座に多日/分進行）
1. 画面上部の **🎓 教育モード** を押すか、`python scripts/aoba_config_gui.py --education` で直接起動します。
2. 軽量結合構成（`Glevel-4`・16 層・6 タイル MAML ＋ 3D 海洋・海洋 BGC・発雷診断）が自動設定されます。
3. 画面上で将来数十年の CO<sub>2</sub> 排出量カーブをドラッグ操作して **実行開始** を押すと、数秒〜数十秒ごとに静止気象衛星風 True-Color RGB 地球儀と 6 種類の正射図法 3D 地球儀がリアルタイム更新されます。

### B. ノート PC での全 17 サブシステム結合高速実行（`glevel = 4`、Apple Silicon で約 20–30 秒/模擬日）
1. 上部の構成プリセットから **教育用・軽量 (AG4 OG4)** を選ぶか、**1. モデル構成・格子・陸面共有** タブで `glevel = 4`（約 450 km 大気・90 km 上端 64 層）を設定します。
2. **5. 監視＆7地球プレビュー** タブを開き、上部バーの **▶ この設定で実行＆監視** を押して実行を開始すると、True-Color RGB 地球儀と 6 つの 3D 地球儀（LAI、樹高 $h_c$、常緑/落葉比率、C<sub>4</sub> 比率、オゾン全量、発雷頻度、TLE スプライト、クロロフィル a、有義波高）およびリアルタイム観測・OSSP シャドウ RMSE グラフを確認できます。

### C. 産業革命前・古気候・仮想惑星プリセット
上部バーで解像度・構成（標準は **AG6 OG7 OSSP (標準)**）と **シナリオ** プリセット、独立した **生物地球化学 (BGC) ON/OFF** スイッチを選択して実行（または **6. TOML・CLI** タブから読込・CLI 実行）できます：
- **産業革命前標準実験（`piControl (1850)`）**: `config/presets/cmip7_deck_picontrol.toml`
- **完新世中期 緑のサハラ（`6 ka 緑のサハラ`）**: `config/presets/paleo_g6z64_g7z64_all_esm_green_sahara_6ka.toml`
- **2.5 億年前 パンゲア超大陸（`250 Ma パンゲア`）**: `config/presets/pangaea_g6z64_g7z64_all_esm.toml`
- **仮想惑星レジーム（`古気候・惑星` グループ内）**: **水惑星 (`Aquaplanet`)** / **全球凍結 (`Snowball Earth`)**

---

## Step 4: CUI バッチ実行と NetCDF4 変換（任意）

すべてのプリセットおよび Studio 出力 TOML はブラウザなしで実行可能です：

```bash
# ラップトップ向け G4 64 層全物理結合スピンアップ（Apple Silicon で約 20–30 秒/模擬日）
python -u scripts/run_aoba.py --config config/presets/earth_g4z64_g7z64_all_esm_spinup.toml

# 標準 CMIP7 DECK piControl（G6 大気 + G7 海洋 + OSSP）
python -u scripts/run_aoba.py --config config/presets/cmip7_deck_picontrol.toml

# 250 Ma ペルム紀・三畳紀 パンゲア超大陸実験
python -u scripts/run_aoba.py --config config/presets/pangaea_g6z64_g7z64_all_esm.toml
```

出力は `~/aoba_outputs/<run_name>/`（環境変数 `AOBA_OUTPUT_DIR` または `--out-dir` で変更可）に Zarr v3（`monthly.zarr`, `cmip7_monthly.zarr`, `highfreq.zarr`）、CSV 診断、および `restart.pt` として保存されます。NetCDF4 への変換には以下を使用します：

```bash
python scripts/zarr_to_netcdf.py --zarr ~/aoba_outputs/<run_name>/year_0001/cmip7_monthly.zarr
```
