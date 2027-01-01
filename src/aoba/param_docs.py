"""Bilingual (JA/EN) physical descriptions for all AOBA TOML configuration parameters."""

from __future__ import annotations

PARAM_DOCS: dict[str, dict[str, str]] = {
    # =========================================================================
    # [grid] (16)
    # =========================================================================
    "glevel": {
        "ja": "正二十面体 SCVT 球面格子の再帰分割レベル (0〜6)。N_cells = 10×4^g + 2（G3:642, G4:2562, G5:10242セル）。",
        "en": "Icosahedral SCVT horizontal recursion level (0–6). N_cells = 10×4^g + 2 (G3=642, G4=2562, G5=10242 cells).",
    },
    "domain_mode": {
        "ja": "水平領域モード: 'global' (既定: 全球正二十面体 SCVT 球面) / 'planar_hex' (AOBA-ARM / AOBA-RCRM / AOBA-ORM: ひし形二重周期を正六角形 Wigner-Seitz 領域に写像した平面ボロノイ格子)。",
        "en": "Horizontal domain geometry: 'global' (default icosahedral SCVT sphere) or 'planar_hex' (AOBA-ARM / AOBA-RCRM / AOBA-ORM doubly-periodic diamond folded into a Wigner-Seitz regular hexagon).",
    },
    "planar_nx": {
        "ja": "domain_mode='planar_hex' 時の x 軸方向六角形セル数 [-]（既定 32）。planar_nx == planar_ny で等方正六角形領域となる。",
        "en": "Number of hexagonal Voronoi cells along the first diamond axis when domain_mode='planar_hex' (default 32; equal to planar_ny gives an isotropic regular hexagon).",
    },
    "planar_ny": {
        "ja": "domain_mode='planar_hex' 時の y 軸方向六角形セル数 [-]（既定 32）。N_cells = planar_nx × planar_ny。",
        "en": "Number of hexagonal Voronoi cells along the second diamond axis when domain_mode='planar_hex' (default 32; N_cells = planar_nx * planar_ny).",
    },
    "planar_dx": {
        "ja": "domain_mode='planar_hex' 時の六角形中心間距離 Δx_host [m]。0.0（既定）で glevel 相当の球面 SCVT 平均セル面積から自動算出（glevel=6 時は約 119,910 m）。",
        "en": "Hexagon center-to-center spacing dx_host [m] when domain_mode='planar_hex'. When 0.0 (default), automatically matched to the global SCVT cell area of glevel (~119,910 m at glevel=6).",
    },
    "planar_lat_deg": {
        "ja": "domain_mode='planar_hex' 時の f 平面緯度 [deg]（既定 0.0°: 赤道無コリオリ RCE 条件）。",
        "en": "Constant f-plane latitude [deg] when domain_mode='planar_hex' (default 0.0 deg = non-rotating equatorial RCE).",
    },
    "planar_surface": {
        "ja": "domain_mode='planar_hex' 時の地表面構成: 'ocean' (全面海洋) / 'land' (全面植生陸地) / 'island' (中央に円形島を配置した海陸混在) / 'urban_island' (LCZ 都市島コア＋郊外・外周スポンジ) / 'closed_basin' (AOBA-ORM: 外周を陸地壁で閉じた一様水深の閉鎖海盆)。",
        "en": "Surface configuration when domain_mode='planar_hex': 'ocean' (uniform ocean), 'land' (uniform vegetated land), 'island' (circular central island), 'urban_island' (LCZ metropolitan core with rural/sponge periphery), or 'closed_basin' (AOBA-ORM closed ocean basin ringed by land walls).",
    },
    "planar_sst_k": {
        "ja": "domain_mode='planar_hex' または ocean_mode='fixed_sst' 時の初期・固定海面水温 [K]（既定 300.0 K）。AOBA-ORM Double-Gyre では海盆中心参照 SST として使用。",
        "en": "Initial and prescribed uniform sea-surface temperature [K] for domain_mode='planar_hex' or ocean_mode='fixed_sst' (default 300.0 K; basin-center reference SST in AOBA-ORM Double-Gyre).",
    },
    "planar_beta_plane": {
        "ja": "domain_mode='planar_hex' 時に中緯度 β 平面コリオリ（f = f₀ + βy）を有効化するか（既定 false = f 平面）。AOBA-ORM Double-Gyre で西岸強化流を生じさせるために true を指定。",
        "en": "Enable midlatitude beta-plane Coriolis (f = f0 + beta*y) when domain_mode='planar_hex' (default false = constant f-plane). Set true for AOBA-ORM Double-Gyre western boundary intensification.",
    },
    "planar_ocean_depth_m": {
        "ja": "domain_mode='planar_hex'（ocean / island / closed_basin）時の一様海底水深 [m]（既定 4000.0 m）。",
        "en": "Uniform ocean basin floor depth [m] for planar_hex ocean/island/closed_basin configurations (default 4000.0 m).",
    },
    "atmos_grid_mode": {
        "ja": "大気ホスト水平速度の配置モード: 'ac' (既定: Helmholtz結合 A-C グリッド), 'c' (標準 Voronoi C-grid TRiSK), 'a' (3D接デカルト A-grid + Rhie-Chow)。",
        "en": "Atmospheric host horizontal velocity grid mode: 'ac' (default: Helmholtz-coupled A-C grid), 'c' (Voronoi C-grid TRiSK), or 'a' (3D tangent Cartesian A-grid + Rhie-Chow).",
    },
    "nz": {
        "ja": "ホスト大気と埋め込み CRM に共通する鉛直層数 [-]。成層圏標準は 44 層、高速対流圏実験は 32 層。",
        "en": "Number of shared vertical levels [-] for host atmosphere and embedded CRM (44 for stratosphere, 32 for troposphere).",
    },
    "z_top": {
        "ja": "大気モデル上端高度 [m]。48000 m (~0.85 hPa) で成層圏界面をカバー、24000 m で低トップ対流圏構成。",
        "en": "Atmospheric model top altitude [m] (48000 m ≈ 0.85 hPa stratopause; 24000 m low-top troposphere).",
    },
    "dz_min": {
        "ja": "地表最下層の格子厚 [m]。小さくすると境界層解像度が上がるが CFL 条件が厳しくなる。",
        "en": "Lowest atmospheric layer thickness [m]. Finer values resolve the PBL better but tighten vertical CFL.",
    },
    "z_sponge_base": {
        "ja": "モデル上部のレイリー減衰スポンジ層底面高度 [m]。上方伝播する重力波の反射を吸収する。",
        "en": "Base altitude [m] of the upper-level Rayleigh damping sponge absorbing upward-propagating gravity waves.",
    },
    "tau_sponge_min": {
        "ja": "モデル上端での最小スポンジ減衰時定数 [s]。小さいほど上端波減衰が強い。",
        "en": "Minimum Rayleigh sponge damping timescale [s] at the model top (smaller = stronger wave absorption).",
    },
    "terrain_scale_exp": {
        "ja": "Klemp (2011) 平滑化地形追従座標 (STF) の鉛直減衰指数 p [-]。大きいほど山岳の歪みが早く消える。",
        "en": "Vertical decay exponent p [-] in Klemp (2011) smoothed terrain-following (STF) coordinates.",
    },
    "crm_nx": {
        "ja": "各ホストセル内に埋め込む CRM の x 方向（東西）カラム数 [-]（既定 24：dx=1250 m 時 30 km 幅）。",
        "en": "Embedded CRM column count along x [-] per host cell (default 24; 30 km width at dx = 1250 m).",
    },
    "crm_ny": {
        "ja": "埋め込み CRM の y 方向（南北）カラム数 [-]（既定 24：等方 24×24 3D CRM；1 で 2.5D カーテン）。",
        "en": "Embedded CRM column count along y [-] (default 24 for isotropic 24x24 3D CRM; 1 = 2.5D curtain).",
    },
    "crm_dx": {
        "ja": "埋め込み CRM の水平格子幅 [m]（既定 1250.0 m：細格子・対流解像領域で積雲対流を直接解像）。",
        "en": "Embedded CRM horizontal grid spacing [m] (default 1250.0 m explicitly resolves convective updrafts without cumulus schemes).",
    },
    "dt_host": {
        "ja": "ホスト大気・物理過程・SP 結合の時間刻み [s]。標準 720 s（12 分）。",
        "en": "Coupled host atmosphere, physics, and superparameterization time step [s] (default 720 s = 12 min).",
    },
    "n_host_dyn_substeps": {
        "ja": "1 結合ステップあたりのホスト力学最小サブステップ数 [-]。CFL 条件で自動増加される。",
        "en": "Minimum host RK3-HEVI dynamical substeps per dt_host [-] (auto-increased when required by CFL).",
    },
    "n_crm_dyn_substeps": {
        "ja": "1 結合ステップあたりの埋め込み CRM 力学サブステップ数 [-]。既定 16（dt_host=720 s 時 dt_crm = 45 s）。",
        "en": "Embedded CRM RK3-HEVI substeps per dt_host [-] (default 16 gives dt_crm = 45 s at dt_host = 720 s).",
    },
    "rad_stride": {
        "ja": "放射計算を呼び出すステップ間隔 [-]。5 で 1 時間ごと（dt_host=720 s 時）。",
        "en": "Radiation call interval in host steps [-] (5 = hourly radiative updates at dt_host = 720 s).",
    },
    "enable_fp16_fast_dynamics": {
        "ja": "CRM およびホスト SCVT の高速音波・HEVI 陽的時間積分ピンポン状態配列に摂動形式 FP16（half）を使用し、各ステージ終端・Zalesak FCT 連続式を float32 で厳密再構成して DRAM 帯域を削減する高速化フラグ [-]（既定 true）。",
        "en": "Enable perturbation-form FP16 (half) fast acoustic ping-pong state buffers in CRM and host SCVT solvers with exact float32 stage-end and Zalesak FCT mass continuity reconstruction [-] (default true).",
    },
    "chem_fct_stride": {
        "ja": "受動的エアロゾル・化学トレーサー（ダスト・エアロゾル・オゾン・NOₓ）に対するホスト水平/鉛直 FCT 移流のサブサイクル間隔（ステップ数、≥1; 既定 2）。水物質 q_n/q_p/q_c/q_i および予報 CO₂ は設定に関わらず毎ステップ移流する。",
        "en": "Host FCT transport subcycling stride [host steps] (>=1, default 2) for passive aerosol/chemical tracers (dust, aerosols, O₃, NOₓ); core moisture (q_n, q_p, q_c, q_i) and prognostic CO₂ always advect every step.",
    },
    "crm_col_chunk": {
        "ja": "CRM 計算時の GPU/CPU メモリ制御チャンク幅 [カラム数]。0（既定）で NVIDIA CUDA / Apple Silicon MPS の VRAM 容量に応じ最速・安全幅を自動選択し、正値で明示的な上限値を指定できる（計算精度には影響しない）。",
        "en": "Column batch chunk size [columns] for CRM memory control; 0 (default) auto-selects the fastest VRAM-safe batch size on NVIDIA CUDA and Apple Silicon MPS, while positive values impose an explicit upper bound without altering numerical results.",
    },
    "rad_col_chunk": {
        "ja": "放射計算時の GPU/CPU メモリ制御チャンク幅 [カラム数]。解像度には影響しない。",
        "en": "Column batch chunk size [columns] for radiation memory control; does not alter numerical results.",
    },

    # =========================================================================
    # [forcing] (83)
    # =========================================================================
    "co2_ppmv": {
        "ja": "大気 CO₂ 濃度 [ppmv]（co2_mode='constant' 時の固定値、'prognostic' 時の初期値。産業革命前 284.3）。",
        "en": "Atmospheric CO₂ mole fraction [ppmv] (fixed value in 'constant' mode or initial value in 'prognostic' mode).",
    },
    "co2_mode": {
        "ja": "大気 CO₂ モード選択: constant(固定) / scenario(CMIP・古気候補間) / 1pct_co2(年率1%漸増) / csv(独自表) / prognostic(排出駆動双方向予報)。",
        "en": "CO₂ mode selector: 'constant', 'scenario' (CMIP/paleo/NOAA), '1pct_co2' (1%/yr compound increase), 'csv' (custom), or 'prognostic' (emissions-driven).",
    },
    "co2_scenario": {
        "ja": "co2_mode='scenario' 時に参照する CO₂ 推移シナリオ名（NOAA 観測・SSP・RCP・氷床コア 80 万年等）。",
        "en": "Scenario identifier used when co2_mode='scenario' (e.g., obs_historical_noaa, cmip6_ssp245, paleo_800kyr).",
    },
    "co2_csv_path": {
        "ja": "co2_mode='csv' 時に読み込む独自 (year, co2_ppmv) CSV ファイルパス。",
        "en": "Path to a custom (year, co2_ppmv) CSV table when co2_mode='csv'.",
    },
    "ch4_ppmv": {
        "ja": "大気メタン CH₄ 濃度 [ppmv]（既定 0.80825 = 1850 年 piControl）。予報有効時は初期値となる。",
        "en": "Atmospheric CH₄ concentration [ppmv] (default 0.80825 = 1850 piControl; initial value if prognostic).",
    },
    "n2o_ppmv": {
        "ja": "大気一酸化二窒素 N₂O 濃度 [ppmv]（既定 0.27302 = 1850 年 piControl）。予報有効時は初期値となる。",
        "en": "Atmospheric N₂O concentration [ppmv] (default 0.27302 = 1850 piControl; initial value if prognostic).",
    },
    "rad_scheme": {
        "ja": "放射伝達スキーム選択: four_band(高速4帯) / ckd(16帯50g点) / ckd_hd(高精度29帯111g点) / rrtmgp(既定: 公式HITRAN 240g点)。",
        "en": "Radiation scheme selector: 'four_band' (fast), 'ckd' (16-band), 'ckd_hd' (29-band), or 'rrtmgp' (default: HITRAN 240 g-pt).",
    },
    "enable_rad_3d_tica": {
        "ja": "3D 傾斜独立カラム近似 (TICA) の有効化。太陽天頂角に応じ雲を水平シフトし、雲側面散乱・影を近似する。",
        "en": "Enable 3D Tilted Independent Column Approximation (TICA) shifting cloud columns along slant solar beams.",
    },
    "o3_mode": {
        "ja": "オゾン O₃ モード選択: rcemip(1D) / latitude_seasonal(2D解析) / climatology(外部CMIP) / prognostic(3D光化学予報)。",
        "en": "Ozone mode: 'rcemip' (1D), 'latitude_seasonal' (2D analytic), 'climatology' (CMIP), or 'prognostic' (3D photochemistry).",
    },
    "o3_file_path": {
        "ja": "o3_mode='climatology' 時に読み込む外部 CMIP6/CMIP7 帯状平均オゾンファイルパス（空欄で自動探索）。",
        "en": "Path to external CMIP6/CMIP7 zonal-mean ozone file when o3_mode='climatology' (empty = auto-discover).",
    },
    "o3_lw_coupling": {
        "ja": "オゾン 9.6 μm 窓領域長波吸収および成層圏放射冷却結合の有効化。",
        "en": "Enable 9.6 μm ozone longwave window absorption and stratospheric radiative coupling.",
    },
    "o3_ecl_ppbv": {
        "ja": "成層圏等価有効塩素量 EESC [ppbv]。極域成層圏雲 (PSC) によるオゾンホール破壊率を制御（現代~3.5、1850年~0.55）。",
        "en": "Stratospheric equivalent effective chlorine EESC [ppbv] controlling polar PSC ozone loss (~0.55 PI, ~3.5 modern).",
    },
    "enable_strat_ch4_h2o": {
        "ja": "成層圏メタン酸化（CH₄ → 2 H₂O）および中間圏ライマンα光解離による水蒸気シンクの有効化。CH₄増加に伴う成層圏水蒸気・HOxオゾン結合・赤外放射フィードバックを再現する。",
        "en": "Enable stratospheric CH4 -> 2 H2O oxidation and mesospheric Lyman-alpha photolysis sink for CH4-driven stratospheric H2O and HOx-O3 coupling.",
    },
    "enable_oro_gwd": {
        "ja": "Earth2014 地形統計量に基づく Lott & Miller (1997) 亜格子山岳ブロッキング・地形性重力波抵抗（GWD）の有効化。GCRM 高解像度域では解像度減衰因子を自動適用。",
        "en": "Enable Lott & Miller (1997) subgrid orographic blocking and mountain-wave drag from Earth2014 terrain statistics (with automatic scale-aware attenuation).",
    },
    "enable_nonoro_gwd": {
        "ja": "地図不要・流れ依存の非地形性重力波抵抗（前線・対流起源）の有効化。成層圏ジェットや QBO の駆動に重要。",
        "en": "Enable map-free flow-dependent non-orographic gravity wave drag (frontal & convective sources).",
    },
    "solar_constant": {
        "ja": "太陽定数 S₀ [W m⁻²]（現代地球 1361.0、微弱な若い太陽 1280、TRAPPIST-1e 900）。",
        "en": "Total solar irradiance S₀ [W m⁻²] at 1 AU (modern Earth 1361.0, faint young Sun ~1280, TRAPPIST-1e 900).",
    },
    "omega": {
        "ja": "惑星自転角速度 Ω [rad s⁻¹]（地球 7.292115×10⁻⁵）。コリオリ力とハドレー循環幅を直接支配する。",
        "en": "Planetary angular rotation rate Ω [rad s⁻¹] (Earth = 7.292115e-5); governs Coriolis force and Hadley width.",
    },
    "obliquity_deg": {
        "ja": "自転軸傾斜角（黄道傾斜角）[deg]（現代地球 23.44°）。季節変化の強さを決定する。",
        "en": "Planetary obliquity (axial tilt) [deg] (modern Earth 23.44°); controls seasonal amplitude.",
    },
    "eccentricity": {
        "ja": "公転軌道離心率 e [-]（現代地球 0.0167、円軌道 0.0）。近日点と遠日点の日射差を生む。",
        "en": "Orbital eccentricity e [-] (modern Earth 0.0167; 0.0 = circular orbit).",
    },
    "perihelion_deg": {
        "ja": "春分点から測った近日点黄経 [deg]（現代地球 283°＝北半球冬に近日点）。",
        "en": "Longitude of perihelion from vernal equinox [deg] (modern Earth 283°, perihelion in NH winter).",
    },
    "start_date": {
        "ja": "シミュレーション開始暦日（YYYY-MM-DD 形式、例: 2000-03-20）。",
        "en": "Simulation calendar start date in YYYY-MM-DD format (e.g., 2000-03-20).",
    },
    "calendar_type": {
        "ja": "暦法選択: gregorian(閏年あり) / noleap(365日固定) / 360_day(理想360日暦)。",
        "en": "Calendar convention: 'gregorian' (leap years), 'noleap' (365 days/yr), or '360_day' (idealized 12×30 days).",
    },
    "insolation_mode": {
        "ja": "日射季節モード: seasonal(通常の年周季節変化) / perpetual_date(指定日固定) / annual_mean(年平均固定) / rcemip_constant(RCEMIP定常日射)。",
        "en": "Insolation mode: 'seasonal' (full annual cycle), 'perpetual_date' (fixed day), 'annual_mean', or 'rcemip_constant' (constant RCEMIP zenith).",
    },
    "fixed_insolation_date": {
        "ja": "insolation_mode='perpetual_date' 時に固定する暦日（YYYY-MM-DD、例: 春分固定なら 2000-03-20）。",
        "en": "Calendar date (YYYY-MM-DD) held fixed when insolation_mode='perpetual_date'.",
    },
    "rcemip_cos_zenith": {
        "ja": "insolation_mode='rcemip_constant' 時に全セルへ一様適用する太陽天頂角余弦 cos θ [-]（既定 0.7426: S_0 = 551.58 W/m² 時に 409.6 W/m²）。",
        "en": "Uniform cosine of solar zenith angle cos(theta) [-] when insolation_mode='rcemip_constant' (default 0.7426 gives 409.6 W/m^2 at S_0 = 551.58 W/m^2).",
    },
    "diurnal_cycle": {
        "ja": "日周日射サイクルの有効化。false にすると各緯度の日平均太陽天頂角で連続照射する。",
        "en": "Enable diurnal solar cycle. If false, applies smooth daily-mean insolation at each latitude.",
    },
    "use_earth2014": {
        "ja": "Earth2014 実地球地形・海底地形・氷床幾何データを使用する（false で理想化大陸／水惑星）。",
        "en": "Load real Earth2014 topography, bathymetry, and ice-sheet geometry (false = idealized geometry).",
    },
    "earth2014_dir": {
        "ja": "Earth2014 境界データ（5分格子）を格納・自動ダウンロードするディレクトリパス。",
        "en": "Local directory caching/auto-downloading Earth2014 5-arcmin surface elevation/bathymetry files.",
    },
    "earth2014_stride": {
        "ja": "Earth2014 読み込み時の間引きストライド [-]。2 で高速・省メモリに地形と粗さ σ_topo を抽出。",
        "en": "Subsampling stride [-] when reading Earth2014 grids to accelerate mesh initialization.",
    },
    "use_soil_texture": {
        "ja": "ISRIC SoilGrids v2.0 の 5 層鉱物土性（砂・粘土割合）を地理的境界条件として使用する（既定 true）。Cosby/Johansen/CLM5 ペドトランスファー則により土壌水理・熱伝導・裸地鉱物アルベド・ダスト放出へ結合。false や非地球／理想化地形では一様ロームにフォールバック。",
        "en": "Use ISRIC SoilGrids v2.0 5-layer mineral soil texture (% sand / % clay) as a geographic boundary condition (default true), coupled via Cosby/Johansen/CLM5 pedotransfer laws into soil hydraulics, thermodynamics, bare-soil mineral albedo, and dust mobilization. Falls back to uniform medium loam when false or on non-Earth/idealized geometry.",
    },
    "soil_texture_dir": {
        "ja": "ISRIC SoilGrids v2.0 土性データ（5 層 Zarr v3 キャッシュ）を格納・自動ダウンロードするディレクトリパス。",
        "en": "Local directory caching/auto-downloading ISRIC SoilGrids v2.0 5-layer soil-texture Zarr v3 data.",
    },
    "enable_superparam": {
        "ja": "埋め込み CRM による超パラメタリゼーション (SP) の有効化。false にすると単独の全球雲解像モデルモードになる。",
        "en": "Enable embedded-CRM superparameterization (SP). False switches AOBA into standalone global CRM mode.",
    },
    "crm_sfc_tiles": {
        "ja": "大規模 3D/2D CRM 使用時の 1 セルあたり独立陸面・海氷タイル数 [-]（既定 4：24×24 3D CRM に対する 2×2 正方タイル）。0 は CRM サブカラムと 1:1 結合。",
        "en": "Number of independent MAML land/sea-ice surface tiles per host cell [-] for multi-column CRMs (default 4 = 2x2 square tiles for 24x24 3D CRM; 0 couples 1:1 with crm_ny*crm_nx).",
    },
    "enable_2d_crm_cmt": {
        "ja": "2D カーテン CRM（crm_ny = 1）におけるドメイン平均対流運動量輸送 (CMT) の有効化（既定 false）。false のときは異方性 2D 非静水圧・回転結合による過大な反勾配運動量輸送を抑制し、MYNN 境界層抵抗・渦擾乱・CRM 上端重力波フラックスはそのまま維持する（3D CRM では常に有効）。",
        "en": "Enable domain-mean convective momentum transport (CMT) in 2D curtain CRMs (crm_ny = 1; default false). When false, suppresses spurious anisotropic 2D upgradient momentum transport prior to MYNN PBL mixing while retaining MYNN surface stress drag, internal eddy perturbations, and lid gravity-wave fluxes (always active in full 3D CRMs).",
    },
    "enable_crm_rk3_tracer_transport": {
        "ja": "3D CRM のトレーサー移流に、RK3 予測値から作る高次流束（Wicker & Skamarock, 2002）と、負値だけを防ぐ制限を使う（既定 true; 式 8.7j）。false ではステップ初めの値から高次流束を作り、単調性の制限（Zalesak, 1979）をかける。この方式は約 U^2 dt/2 の負の拡散をもち、CRM の移動座標に対して動く波を強める。3D CRM（crm_ny > 1、水平 1600 列・64 層以下）で有効になり、2D CRM（crm_ny = 1）では単段 Zalesak FCT に自動フォールバックする。",
        "en": "Transport 3-D CRM tracers with high-order fluxes of an RK3 predictor (Wicker & Skamarock, 2002) and a limit that only prevents negative values (default true; Eq. 8.7j). When false, the high-order fluxes use the field at the start of the step with the monotone limit of Zalesak (1979); this is anti-diffusive (about U^2 dt/2) and amplifies waves that move relative to the CRM frame. Applies to 3-D CRMs (crm_ny > 1, at most 1600 columns and 64 levels) and automatically falls back to single-stage Zalesak FCT for 2-D CRMs (crm_ny = 1).",
    },
    "enable_crm_ws3_vertical_momentum": {
        "ja": "CRM の u, v の鉛直移流に、水平移流と同じ 3 次 Wicker–Skamarock 上風バイアス流束差分を使う（既定 false）。false では 1 次風上差分を使う。この差分は、平均鉛直流が 0 の層でも、水平平均風を数値拡散係数 <|w|> dz/2 で混ぜ、OSSP の学習部分もこの混合を学ぶ。true では、この混合が大きく減り、上部対流圏と下部成層圏の鉛直シアーが強まる。2D・3D の CRM の両方で有効。",
        "en": "Advect CRM u and v vertically with the third-order Wicker–Skamarock upwind-biased flux difference already used horizontally (default false). When false, first-order upwind differences are used; they mix the horizontal-mean wind with a numerical diffusivity <|w|> dz/2 even where the mean vertical velocity is zero, and the OSSP student learns this mixing. True removes most of it and increases the vertical wind shear in the upper troposphere and lower stratosphere. Applies to 2-D and 3-D CRMs.",
    },
    "enable_scvt_ws3_vertical_momentum": {
        "ja": "親格子 SCVT 大気力学コアの水平運動量（u_xyz, u_edge）および鉛直速度 w の鉛直移流に、非一様格子対応の 3 点ラグランジュ 2 次上風界面再構成を使う（既定 false）。false では既存の 1 次風上バイアス差分（u は β_upw >= 0.35、w は 1 次風上）を使う。true では鉛直シア・上部対流圏ジェット・成層圏波動の過剰な数値拡散を抑える。\"ac\"（既定）・\"c\"・\"a\" すべての格子モードと CPU・Metal・CUDA の全バックエンドで有効。",
        "en": "Advect host SCVT horizontal momentum (u_xyz, u_edge) and vertical velocity w vertically using non-uniform 3-point Lagrange quadratic upwind face reconstruction (default false). When false, the baseline upwind-biased first-order formulation (beta_upw >= 0.35 for u, first-order upwind for w) is used. When true, spurious numerical vertical diffusion of shear, upper-tropospheric jets, and stratospheric waves is reduced across \"ac\" (default), \"c\", and \"a\" grid modes on CPU, Metal, and CUDA.",
    },
    "enable_conv_cmt": {
        "ja": "2D カーテン CRM の教師列および OSSP 機械学習代理列（および粗格子非 SP モード）に対し、同一の等方性下勾配対流運動量輸送 (CMT) を統一適用する（既定 true; Gregory et al., 1997; Wu & Yanai, 1994）。対流加熱率 Q_conv と静的安定度から補償下降質量流束 M_c(z) と雲底下線形流入ランプを算出し、列水平運動量および離散運動エネルギー散逸加熱を厳密保存する陰的 3 重対角ソルバで熱帯収束帯の過剰流入シアーを緩和する。",
        "en": "Enable unified isotropic downgradient convective momentum transport (CMT; default true; Gregory et al., 1997; Wu & Yanai, 1994) applied identically across 2D CRM teacher columns, OSSP ML-student columns, and coarse non-SP host columns. Derives compensating convective mass flux M_c(z) with a sub-cloud linear inflow ramp from diagnosed convective heating Q_conv and solves an implicit tridiagonal system conserving exact column momentum and discrete kinetic-energy dissipation heating.",
    },
    "cmt_pg_factor": {
        "ja": "等方性対流運動量輸送における積雲内水平圧力傾度減衰係数 C_pg [-]（既定 0.55; Gregory et al., 1997）。乱流粘性係数 K_m,CMT は (1 - C_pg) に比例して減衰する。上げるほど CMT が弱まり、下げるほど対流層シアーの混合が強まる。",
        "en": "In-cloud horizontal pressure-gradient CMT attenuation factor C_pg [-] (default 0.55; Gregory et al., 1997). Scales the isotropic CMT eddy viscosity by (1 - C_pg); raising C_pg weakens convective momentum mixing while lowering C_pg strengthens vertical shear damping.",
    },
    "crm_orientation_mode": {
        "ja": "2D カーテン CRM（crm_ny = 1, crm_nx > 1）の水平配向モード（既定 \"random\"）。\"fixed\" は東西固定、\"random\" は各親セルに黄金比数列による空間一様な決定論的擬似乱数方位角 phi in [0, pi) を割り当て方向異方性を除去（E3SM-MMF; Hannah et al., 2020）、\"shear\" は各時刻の対流圏深層風鉛直シアーベクトル (8-12 km 平均風 - 0.5-2 km 平均風) に自動整列させる（Grabowski, 2004; Tulich, 2015）。",
        "en": "Horizontal orientation mode for 2D curtain CRMs (crm_ny = 1, crm_nx > 1; default \"random\"). \"fixed\" keeps East-West alignment; \"random\" assigns a spatially uniform deterministic golden-ratio azimuth phi in [0, pi) per host cell to eliminate directional anisotropy (E3SM-MMF; Hannah et al., 2020); \"shear\" dynamically aligns each curtain with the local deep tropospheric wind-shear vector u(8-12 km) - u(0.5-2 km) (Grabowski, 2004; Tulich, 2015).",
    },
    "enable_crm_self_distill": {
        "ja": "オンライン代理超パラメタリゼーション（Online Surrogate Superparameterization, OSSP）の 2D/3D CRM 代理加速の有効化（既定 true）。一部の教師列のみ本物 CRM を連続実行し、残りを厳密保存則クロージャ付き密行列積 MLP＋周期 2D 空間ヘッド（地表面不均一性の空間配置・植生風・森林ロック対応）でオンライン推論・同時学習する。",
        "en": "Enable 2D/3D CRM emulation for Online Surrogate Superparameterization (OSSP; default true). Executes the genuine CRM on a rotating + high-uncertainty teacher subset while a conservation-constrained dense-GEMM MLP and periodic 2D spatial head (resolving surface patch clustering, vegetation breezes, and forest-locking) emulate the remaining columns and train online.",
    },
    "enable_rad_self_distill": {
        "ja": "OSSP サブカラム ICA 放射伝達代理モデルの有効化（既定 true）。教師列（CRM 教師と同期）のみ本物 CKD/RRTMGP 放射を解き、残りのサブカラムを厳密列エネルギー保存制約付き代理 MLP で推論しつつ同時学習する（陸面各タイルのアルベド・射出率はそのまま保持）。",
        "en": "Enable per-subcolumn ICA radiative transfer emulation for Online Surrogate Superparameterization (OSSP; default true). Runs genuine CKD/RRTMGP radiation on teacher columns (synced with CRM teachers) while a column-energy-conserving surrogate MLP emulates the remaining subcolumns online while preserving exact per-tile surface albedo and emissivity.",
    },
    "enable_distill_shadow_diag": {
        "ja": "OSSP 教師セル上の事前更新（prequential）シャドウ評価の有効化（既定 true）。CRM・放射のオンライン学習直前に教師セル上で代理モデルを裏実行し、ホスト大気結合（θ_m・q_n・雲・風・降水・OLR・ASR・Q_rad）および陸面タイル結合（最下層 θ_m0・q_v0・風速・タイル降水・下向き SW/PAR/LW）の物理モデルとの乖離を distill_shadow.csv へ連続記録する（状態や学習軌道には一切影響しない）。",
        "en": "Enable pre-update (prequential) shadow evaluation of OSSP CRM and radiation students on active teacher columns (default true). Evaluates each student strictly before online gradient updates to log physical-vs-surrogate divergence for both Host Atmosphere coupling (theta_m, q_n, cloud, winds, precipitation, OLR, ASR, Q_rad) and Land Surface tile coupling (lowest-layer theta_m0, q_v0, wind speed, tile precipitation, downward SW/PAR/LW) to distill_shadow.csv without affecting model state or training.",
    },
    "crm_distill_stride": {
        "ja": "OSSP の教師列ストライド [-]。毎ステップ全球の 1/stride の列のみ本物 2D/3D CRM を実行する（既定 3414：Glevel-6 で N_pool=12 教師、低 Glevel では N_pool=4 以上へ自動スケール）。大きいほど高速。",
        "en": "Teacher sampling stride [-] for OSSP (1 in `stride` columns executes the genuine 2D/3D CRM per step; default 3414 gives N_pool=12 at glevel=6 and auto-scales at lower glevels). Larger values increase speedup.",
    },
    "crm_distill_warmup_steps": {
        "ja": "OSSP の初期ウォームアップステップ数 [-]。この期間中は本物 CRM でリプレイバッファを充填し代理モデルを初期学習する（既定 24）。",
        "en": "Initial warmup steps [-] for OSSP to populate the GPU replay buffer from the genuine CRM and pre-train the surrogate before activating full surrogate inference (default 24).",
    },
    "crm_distill_dwell_steps": {
        "ja": "OSSP 教師ローテーション班の連続滞在ステップ数 [-]（既定 30）。48 以上（例：60〜240）にすると教師の 50% を全球層化永続アンカー列として固定し、RCE_large の対流自己組織化を長期連続発展させながら学習できる。",
        "en": "Continuous teacher dwell steps [-] per rotating OSSP cohort (default 30). Values >= 48 (e.g., 60-240) activate a 50% globally stratified persistent anchor cohort so RCEMIP-class convective self-aggregation matures uninterrupted.",
    },
    "crm_distill_hidden_dim": {
        "ja": "OSSP CRM 代理ネットワーク（純粋密行列積 Residual Column MLP）の隠れ層幅 [-]（既定 256）。増やすと表現力が上がり、減らすと推論が高速化する。",
        "en": "Hidden layer width [-] of the conservation-constrained dense-GEMM residual column MLP OSSP CRM surrogate (default 256). Larger increases capacity; smaller speeds up inference.",
    },
    "crm_distill_replay_size": {
        "ja": "OSSP の GPU 常駐リプレイバッファ容量（保持列数）[-]（既定 65536）。季節・緯度多様性を保持して破滅的忘却を防ぐ。",
        "en": "Capacity (number of atmospheric columns) of the GPU-resident stratified OSSP replay buffer [-] preventing seasonal and latitudinal forgetting (default 65536).",
    },
    "enable_dust": {
        "ja": "地図不要の鉱物ダスト飛散・3D 輸送・放射・氷晶核 (INP) 結合の有効化。",
        "en": "Enable map-free wind-driven mineral dust emission, 3D FCT transport, radiative forcing, and INP coupling.",
    },
    "dust_emis_factor": {
        "ja": "鉱物ダスト放出スケーリング係数 [kg s² m⁻⁵]（既定 3.5×10⁻⁵）。裸地摩擦速度 u* に比例するダスト光学的厚さを調整する。",
        "en": "Global mineral dust emission scaling factor [kg s² m⁻⁵] (default 3.5e-5) controlling bare-soil dust aerosol optical depth.",
    },
    "h_ml_ocean": {
        "ja": "1.5層エクマン海洋 (`ekman_sw`) の混合層厚、または 3D OGCM の基準海面混合層厚 [m]（既定 10 m）。",
        "en": "Ocean mixed-layer thickness [m] for `ekman_sw` or reference surface thickness scale for `ogcm_3d` (default 10 m).",
    },
    "ocean_mode": {
        "ja": "モデル結合・海洋モード選択: ogcm_3d(大気・3D多層OGCM結合) / ekman_sw(大気・1.5層浅水エクマン結合) / prescribed_sst(AGCM大気単体: 規定SST・海氷境界) / fixed_sst(一様固定SST: RCE/OSSP-RM用) / ogcm_only(OGCM海洋・海氷・BGC単体: 規定大気外力OMIP型)。",
        "en": "Ocean / coupling execution mode: 'ogcm_3d' (coupled atmosphere + 3D multi-layer SCVT OGCM), 'ekman_sw' (coupled 1.5-layer Ekman), 'prescribed_sst' (AGCM standalone with prescribed SST/SIC), 'fixed_sst' (uniform fixed SST for RCE/OSSP-RM), or 'ogcm_only' (standalone 3D OGCM + sea-ice + marine BGC driven by atmospheric boundary forcing).",
    },
    "ocean_grid_mode": {
        "ja": "3D海洋OGCMの水平速度配置モード: 'bc' (既定: Helmholtz結合 B-C グリッド・TRiSKフリー), 'c' (標準 Voronoi C-grid TRiSK), 'b' (双対頂点3D接デカルト B-grid + Rhie-Chow)。",
        "en": "3D OGCM horizontal velocity grid mode: 'bc' (default: Helmholtz-coupled B-C grid, zero TRiSK), 'c' (Voronoi C-grid TRiSK), or 'b' (dual-vertex 3D tangent B-grid + Rhie-Chow).",
    },
    "ocean_glevel": {
        "ja": "独立高解像度海洋グリッドの分割レベル [-]。0 で大気と同一格子、>0（例: 6〜7）で細密海洋格子を結合。",
        "en": "Independent fine ocean SCVT glevel [-] (0 = match atmosphere grid; >0 enables fine-ocean coupling).",
    },
    "ocean_device": {
        "ja": "3D OGCM・EVP-ITD海氷・波浪の実行デバイス選択（'same': 大気と同一デバイス / 'auto': 2基以上のCUDA GPU検出時に自動オフロード / 'cuda:1' / 'cuda:0' / 'cpu'）。AG8+OG8/OG9 の 2GPU 並列分割に使用する。",
        "en": "Execution device placement for the 3D OGCM, EVP-ITD sea ice, and ocean waves ('same': share atmosphere device, 'auto': offload to secondary CUDA GPU when available, 'cuda:1', 'cuda:0', or 'cpu'). Enables asynchronous 2-GPU atmosphere–ocean split.",
    },
    "ocean_nz": {
        "ja": "3D OGCM の鉛直層数 [-]（既定 64 層、表層 2 m〜深海 6000 m）。",
        "en": "Number of vertical depth layers [-] in the 3D OGCM (default 64 layers spanning 2 m top to 6000 m abyss).",
    },
    "ocean_stride": {
        "ja": "3D OGCM 力学・トレーサー更新の非同期結合間隔 [大気ステップ数]（既定 6：dt_ocn = 4320 s・1 日 20 ステップ。1＝毎ステップ、>1 で大気→海洋フラックスを厳密時間平均して更新し海洋コストを 1/ocean_stride に削減）。",
        "en": "Conservative asynchronous 3D OGCM coupling interval [host steps] (default 6 -> dt_ocn = 4320 s = 20 ocean steps/day; 1 runs every step, >1 strictly time-averages atmosphere-to-ocean heat/water/salt/momentum fluxes and advances the 3D OGCM with dt_ocn = dt_host * ocean_stride).",
    },
    "ocean_bgc_stride": {
        "ja": "3D 海洋生物地球化学 (FlexPFT BGC) の厳密 z* 保存サブステップ間隔 [OGCM ステップ数]（既定 2。1＝毎 OGCM ステップ、2 で連続 2 OGCM ステップの体積輸送・鉛直拡散・PAR を厳密時間平均し初期層厚 h*_old から dt_bgc = 2×dt_ocn で一括更新して BGC 計算量を半減）。",
        "en": "Exact z*-conservative FlexPFT marine BGC sub-stepping stride [OGCM steps] (default 2; 1 runs every OGCM step, value 2 time-averages 3D transports, vertical diffusivity, and surface PAR/wind across 2 consecutive OGCM steps and advances BGC over dt_bgc = 2 * dt_ocn with exact telescoping layer-thickness continuity).",
    },
    "enable_seaice_drift": {
        "ja": "風応力・海流による海氷の水平力学移流（漂流）を有効化する。",
        "en": "Enable wind- and current-driven horizontal sea-ice dynamical drift.",
    },
    "enable_ocean_bgc": {
        "ja": "FlexPFT 海洋生物地球化学（NO₃・PO₄・鉄 Fe・DIC・アルカリ度・クロロフィル・DMS）の有効化。",
        "en": "Enable 3D FlexPFT marine biogeochemistry (NO₃, PO₄, Fe, DIC, Alk, emergent chlorophyll, DMS).",
    },
    "enable_river_routing": {
        "ja": "地形勾配に基づく D8 全球河川流路・Manning 流速ルーティング（陸域流出 $\to$ 沿岸海洋淡水・栄養塩供給）。",
        "en": "Enable topographic D8 global river routing with Manning flow delivering runoff and nutrients to coastal ocean.",
    },
    "enable_land_carbon": {
        "ja": "陸域 6 プール炭素循環（葉・木部・根・リター・土壌炭素）および純生態系生産量 NBP の予報を有効化。",
        "en": "Enable prognostic 6-pool terrestrial carbon cycle (leaf, wood, root, litter, soil C) and land NBP.",
    },
    "enable_land_nitrogen": {
        "ja": "陸域窒素循環（無機 N プール・生物的窒素固定 BNF・窒素制限による光合成 Vcmax 調整）を有効化。",
        "en": "Enable terrestrial nitrogen cycle (mineral N pool, BNF, and N-limitation feedback on Vcmax and LAI).",
    },
    "enable_lightning": {
        "ja": "埋め込み CRM 上昇流・氷／霰粒子に基づく発雷頻度および雷起源 NOₓ (LNOx) 放出を有効化。",
        "en": "Enable CRM convective updraft/ice-graupel lightning flash rate and lightning NOₓ (LNOx) production.",
    },
    "lightning_scheme": {
        "ja": "発雷物理スキームの選択（diagnostic: 高速 CRM 霰フラックス＋寒冷雲厚診断 McCaul 2009 / Price & Rind 1993；explicit_bulk: SCALE-LT 相当の 5 水物質電荷密度予報・Takahashi 1978 温度–LWC 極性反転非誘導帯電・2D/3D FFT＋Thomas ポアソン電場解法・Fierro 2013 絶縁破壊放電・IC/CG 分離）。",
        "en": "Lightning physics scheme selector (diagnostic: fast McCaul 2009 graupel-flux + Price & Rind 1993 cold-cloud-depth proxy; explicit_bulk: SCALE-LT-class 5-species prognostic hydrometeor charge density, Takahashi 1978 temperature–LWC polarity-reversal riming electrification, exact 2D/3D FFT+Thomas Poisson electric potential, Fierro 2013 dielectric breakdown discharge, and explicit IC/CG separation).",
    },
    "enable_red_sprites": {
        "ja": "対地雷 (CG) 電荷モーメント変化と昼夜 D 層電離圏遮蔽に基づく中間圏レッドスプライト・スプライトハローモデル（Pasko 1997; Luque & Ebert 2009; Ebert 2010; Luque & Gordillo-Vázquez 2012; Sentman 2008：発生率・1PN2赤/2PN2青輝度・終端高度・中間圏 NOₓ）を有効化（既定 true）。",
        "en": "Enable first-principles mesospheric red sprite & sprite-halo TLE model driven by CG charge moment change and day/night Wait-Spies D-region screening (Pasko 1997; Luque & Ebert 2009; Ebert 2010; Luque & Gordillo-Vázquez 2012; Sentman 2008: prompt/delayed sprite & halo rates, 1PN2 red / 2PN2 blue brightness, stopping altitude, and mesospheric NOₓ; default true).",
    },
    "enable_fire_veg_feedback": {
        "ja": "SPITFIRE 機構に基づく MAML パッチ山火事（発雷着火・乾燥度・植生燃焼・煙エアロゾル・CO₂ 放出）を有効化。",
        "en": "Enable SPITFIRE wildfire ignition/spread on MAML land patches with vegetation mortality and smoke/CO₂ emissions.",
    },
    "enable_seaice_evp_itd": {
        "ja": "5 カテゴリ氷厚分布 (ITD) と弾粘塑性 (EVP) レオロジーによる高精度海氷力学（融合 GPU カーネル）を有効化。",
        "en": "Enable 5-category Ice Thickness Distribution (ITD) and Elastic-Viscous-Plastic (EVP) sea-ice rheology.",
    },
    "enable_seaice_fct_advection": {
        "ja": "EVP-ITD 海氷面積・体積・積雪の水平ボロノイ移流に 2 次精度中点 Zalesak (1979) FCT を使用（既定 false）。false のときは SSP-RK2 1 次風上移流を使用する。",
        "en": "Use second-order midpoint Zalesak (1979) flux-corrected transport (FCT) for horizontal Voronoi advection of sea-ice ITD area, volume, and snow (default false). When false, SSP-RK2 first-order upwind advection is used.",
    },
    "enable_ogcm_fct_zstar": {
        "ja": "OGCM における Zalesak FCT トレーサ移流および z* 自由表面座標（淡水収支の厳密保存）を有効化。",
        "en": "Enable Zalesak FCT tracer advection and z* free-surface vertical coordinates in the 3D OGCM.",
    },
    "enable_ogcm_ws3_vertical_momentum": {
        "ja": "3D OGCM 傾圧運動量の鉛直移流に非一様 z* 格子対応の 3 次精度風上バイアス再構成を Wicker–Skamarock (2002) RK3 各段で適用（既定 false）。false のときは f_fixed 内の 1 次風上移流を使用する。",
        "en": "Use third-order non-uniform upwind-biased vertical momentum advection evaluated at every Wicker–Skamarock (2002) RK3 stage on the stretched z* grid across B-C, C, and B ocean staggering modes (default false). When false, first-order upwind advection in f_fixed is used.",
    },
    "enable_ogcm_scale_aware_gm": {
        "ja": "第一傾圧ロスビー変形半径に応じ中規模渦拡散 κ_GM を自動減衰する解像度適応 GM90 (Hallberg, 2013) を有効化。",
        "en": "Enable Hallberg (2013) scale-aware tapering of Gent–McWilliams eddy diffusivity for eddy-permitting ocean grids.",
    },
    "enable_ogcm_scale_aware_redi": {
        "ja": "Redi 等密度面トレーサ拡散係数 K_Redi に GM と同じ Hallberg (2013) 解像度因子 R(L_d/Δx) を乗じ、変形半径が解像される赤道・中緯度で K_Redi を自動縮小する（既定: 有効）。",
        "en": "Apply the same Hallberg (2013) resolution factor R(L_d/dx) used by GM to the Redi isopycnal diffusivity so K_Redi shrinks automatically where the deformation radius is resolved (default: enabled).",
    },
    "enable_ogcm_submeso": {
        "ja": "海洋混合層内の前線サブメソスケール再成層パラメタリゼーション (Fox-Kemper et al., 2008) を有効化。",
        "en": "Enable Fox-Kemper et al. (2008) mixed-layer submesoscale eddy restratification in the OGCM.",
    },
    "enable_ogcm_tidal_mixing": {
        "ja": "Earth2014 海底粗さに基づく深海内部潮汐混合 (St. Laurent et al., 2002) を有効化。深層循環 (AMOC) 維持に寄与。",
        "en": "Enable St. Laurent et al. (2002) rough-bathymetry abyssal internal tidal mixing sustaining overturning circulation.",
    },
    "enable_current_rel_wind": {
        "ja": "海面フラックス・風応力を海流相対風速 (u_a - u_o) で計算（3D CRM または standalone CRM 時に自動適用）。",
        "en": "Compute air-sea fluxes using current-relative wind (u_a - u_o) when 3D CRM or standalone CRM is active.",
    },
    "enable_natural_aerosols": {
        "ja": "自然起源エアロゾル（海塩・海洋 DMS 硫酸塩・山火事 BC/OC）の 3D 放出・輸送・乾湿沈着を有効化。",
        "en": "Enable 3D prognostic natural aerosols (sea salt, marine DMS sulfate, wildfire BC/OC) with dry/wet deposition.",
    },
    "enable_anthro_aerosols": {
        "ja": "人為起源エアロゾル（SO₂→硫酸塩・黒色炭素 BC・有機炭素 OC）の境界条件排出を有効化（直接放射・CCN・積雪BC暗化へ自動結合）。",
        "en": "Enable anthropogenic aerosol boundary emissions (SO2->SO4, BC, OC), automatically coupled to direct radiation, CCN, and snow BC darkening.",
    },
    "anthro_aerosol_scenario": {
        "ja": "人為エアロゾル排出シナリオ（'historical' / 'ssp119' / 'ssp245' / 'ssp585' / 'co2_coupled' / 'constant_1850' / 'constant_2020'）。",
        "en": "Anthropogenic aerosol emission scenario ('historical', 'ssp119', 'ssp245', 'ssp585', 'co2_coupled', 'constant_1850', or 'constant_2020').",
    },
    "anthro_aerosol_path": {
        "ja": "独自の人為エアロゾル排出境界ファイル（地域別 CSV または 2D 緯度経度格子 NPZ）。空欄時は同梱 CMIP7/CEDS データベースを使用。",
        "en": "Optional custom anthropogenic aerosol boundary file (regional CSV or 2D lat-lon gridded NPZ); blank uses bundled CMIP7/CEDS inventory.",
    },
    "enable_lulcc": {
        "ja": "人為的土地利用・土地被覆変化（LULCC：耕作地・牧草地・灌漑・窒素施肥）を MAML 低標高優先タイル配分で有効化。",
        "en": "Enable anthropogenic Land-Use & Land-Cover Change (LULCC: cropland, pasture, irrigation, N fertilizer) via low-elevation MAML tile water-filling.",
    },
    "lulcc_scenario": {
        "ja": "LULCC シナリオ（'historical' / 'vl' / 'ln' / 'l' / 'ml' / 'm' / 'hl' / 'h' / '*_ext' / 'ssp119' / 'ssp245' / 'ssp585' / 'constant_1850' / 'constant_2020'）。",
        "en": "LULCC scenario ('historical', ScenarioMIP-CMIP7 'vl'/'ln'/'l'/'ml'/'m'/'hl'/'h'/'*_ext', legacy 'ssp119'/'ssp245'/'ssp585', 'constant_1850', or 'constant_2020').",
    },
    "lulcc_path": {
        "ja": "独自の LULCC 境界ファイル（地域別 CSV または LUH2/LUH3 由来の 2D 緯度経度格子 NPZ）。空欄時は同梱 CMIP7 データベースを使用。",
        "en": "Optional custom LULCC boundary file (regional CSV or LUH2/LUH3 2D lat-lon gridded NPZ); blank uses bundled CMIP7 database.",
    },
    "enable_lulcc_irrigation": {
        "ja": "LULCC 有効時に灌漑耕作地（f_irrig）への河川貯留からの質量保存型取水・土壌水分補給を有効化。",
        "en": "Enable mass-conserving river-channel irrigation water withdrawal onto irrigated cropland tiles when LULCC is enabled.",
    },
    "cfc12eq_ppbv": {
        "ja": "ハロカーボン CFC-12 等価濃度 [ppbv]（既定 0.0、2000年ピーク ≈ 1.12 ppbv で約 +0.36 W m⁻² の長波放射強制）。",
        "en": "Aggregated halocarbon CFC-12 equivalent mole fraction [ppbv] (default 0.0; ~1.12 ppbv at 2000 peak gives ~+0.36 W m⁻² LW forcing).",
    },
    "ghg_mode": {
        "ja": "非 CO₂ 温室効果ガス（CH₄・N₂O・CFC-12eq）および成層圏 EESC の強制モード（'constant' / 'scenario' / 'csv'）。",
        "en": "Well-mixed non-CO2 GHG (CH4, N2O, CFC-12eq) and stratospheric EESC forcing mode ('constant', 'scenario', or 'csv').",
    },
    "ghg_scenario": {
        "ja": "ghg_mode='scenario' 時のシナリオ名（'historical' / 'ssp119' / 'ssp245' / 'ssp585' / 'constant_1850' / 'constant_2020'）。",
        "en": "Scenario name when ghg_mode='scenario' ('historical', 'ssp119', 'ssp245', 'ssp585', 'constant_1850', or 'constant_2020').",
    },
    "ghg_csv_path": {
        "ja": "ghg_mode='csv' 時に読み込む独自 (year, ch4_ppmv, n2o_ppmv, cfc12eq_ppbv, eesc_ppbv) CSV パス。",
        "en": "Optional custom CSV path for (year, ch4_ppmv, n2o_ppmv, cfc12eq_ppbv, eesc_ppbv) when ghg_mode='csv'.",
    },
    "solar_mode": {
        "ja": "太陽放射照度（TSI）・UV 変動モード（'analytic': 11年正弦波 / 'cmip7_historical': 同梱 SOLARIS-HEPPA 時系列 / 'csv': 独自CSV）。",
        "en": "Solar irradiance/UV modulation mode ('analytic' 11-yr sine, 'cmip7_historical' bundled SOLARIS-HEPPA table, or 'csv').",
    },
    "solar_csv_path": {
        "ja": "solar_mode='csv' 時に読み込む独自 (year, tsi_wm2, uv_scale) CSV パス。",
        "en": "Optional custom (year, tsi_wm2, uv_scale) CSV path when solar_mode='csv'.",
    },
    "amip_sst_path": {
        "ja": "ocean_mode='prescribed_sst'（AGCM / AMIP モード）時に読み込む HadISST1 ディレクトリ、AOBA 結合ラン出力ディレクトリ/monthly.zarr、または月別 SST/海氷 NPZ パス。空欄時は解析的季節気候値を使用。",
        "en": "HadISST1 directory, AOBA coupled run directory / monthly.zarr, or monthly gridded SST/SIC NPZ path used when ocean_mode='prescribed_sst' (AGCM/AMIP mode). Blank uses analytic seasonal climatology.",
    },
    "amip_sst_offset_k": {
        "ja": "ocean_mode='prescribed_sst'（AGCM モード）時に外洋域の海面水温へ一律に加算する摂動量 [K]（既定 0.0 K）。例: +4.0 で CMIP AMIP+4K 温暖化実験、海氷域および融点は自動保護される。",
        "en": "Uniform open-ocean SST perturbation [K] added in ocean_mode='prescribed_sst' (AGCM/AMIP mode; default 0.0 K). Positive values (e.g., +4.0) configure uniform-warming AMIP+4K sensitivity experiments while freezing point/sea-ice bounds remain protected.",
    },
    "ogcm_forcing_path": {
        "ja": "ocean_mode='ogcm_only'（OGCM 海洋単体モード）時に海上大気境界外力（気温・比湿・10m風・下向き短波/長波放射・降水・河川流出・参照SSS）を読み込む AOBA ラン出力ディレクトリ/monthly.zarr または月別 NPZ パス。空欄時は地図不要の解析的季節大気外力を使用。",
        "en": "Surface atmospheric boundary forcing source (AOBA run directory/monthly.zarr or gridded monthly NPZ providing air temperature, specific humidity, 10 m winds, downward SW/LW radiation, precipitation, runoff, and reference SSS) for ocean_mode='ogcm_only'. Blank uses map-free analytic seasonal forcing.",
    },
    "ogcm_sss_restore_days": {
        "ja": "ocean_mode='ogcm_only'（OGCM 海洋単体モード）時の海面塩分（SSS）緩和時定数 τ [days]（既定 30.0 日）。厳密指数緩和 exp(-Δt/τ) でモデル drift を抑制し、値を大きくすると自由度が増し、0 以下で塩分緩和を無効化する。",
        "en": "Surface salinity (SSS) restoring relaxation timescale tau [days] in ocean_mode='ogcm_only' (default 30.0 days). Applied via exact exponential integration (1 - exp(-dt/tau)); larger values weaken restoring toward reference SSS, and <= 0 disables salinity restoring.",
    },
    "enable_anthro_ndep": {
        "ja": "人為起源大気窒素沈着（NOₓ + NH₃）を陸域炭素窒素循環および海洋 BGC へ供給する。",
        "en": "Enable anthropogenic atmospheric reactive-N (NOx + NH3) deposition into terrestrial C-N and marine BGC cycles.",
    },
    "cmip_experiment_id": {
        "ja": "CMIP7 CV 準拠の実験識別子（'piControl-spinup' / 'piControl' / 'historical' / '1pctCO2' / 'abrupt-4xCO2' / 'amip' 等）。",
        "en": "CMIP7 Controlled Vocabulary experiment_id metadata ('piControl-spinup', 'piControl', 'historical', '1pctCO2', 'abrupt-4xCO2', 'amip', etc.).",
    },
    "cmip_variant_label": {
        "ja": "CMIP7 アンサンブル識別子 variant_label（既定 'r1i1p1f1'）。",
        "en": "CMIP7 ensemble variant_label metadata (default 'r1i1p1f1').",
    },
    "cmip_parent_experiment_id": {
        "ja": "親実験の experiment_id（既定 'piControl'、スピンアップ・AMIP 等は 'no parent'）。",
        "en": "Parent experiment_id metadata (default 'piControl'; 'no parent' for initial spinup or AMIP).",
    },
    "cmip_branch_time_in_parent": {
        "ja": "親実験からの分岐時刻 branch_time_in_parent [days]（既定 0.0）。",
        "en": "Branch time in parent experiment [days] for CMIP7 metadata (default 0.0).",
    },
    "enable_aerosol_rad_forcing": {
        "ja": "予報エアロゾル（ダスト・海塩・硫酸塩・BC・OC/SOA）の直接放射強制（短波散乱・吸収）を放射へ結合。",
        "en": "Couple prognostic 5-species aerosols into shortwave/longwave direct radiative transfer.",
    },
    "enable_snow_bc_darkening": {
        "ja": "SNICAR 方式による黒色炭素 (BC)・ダスト沈着の積雪・海氷アルベド暗化効果を有効化。",
        "en": "Enable SNICAR-style black carbon and dust darkening of snow and sea-ice visible albedo.",
    },
    "enable_bgc_fe_lnox_coupling": {
        "ja": "鉱物ダスト可溶性鉄 (Fe) および雷 LNOx の海洋沈着を FlexPFT 海洋基礎生産へ結合する。",
        "en": "Couple atmospheric dust soluble iron (Fe) and lightning LNOx deposition into FlexPFT marine productivity.",
    },
    "enable_bvoc_soa": {
        "ja": "EEO 森林からの生物起源揮発性有機化合物 (BVOC) 放出と二次有機エアロゾル (SOA)/CCN 生成を有効化。",
        "en": "Enable terrestrial EEO forest BVOC emissions forming hygroscopic secondary organic aerosols (SOA) and CCN.",
    },
    "enable_aerosol_convective_transport": {
        "ja": "海塩・硫酸塩・BC・有機物エアロゾルを、層別レインアウトより先に閉鎖式の対流プルーム（同位体と同じ上昇流・補償下降流）で運ぶ（既定 true、OSSP の閉鎖式が動くとき）。上昇流中では、凝結水のうち降水になる割合に連続的な混相雲（WBF）氷相補間付きの捕捉率 R_u(T_up)（液相で溶けやすい粒子 0.99、新規BC 0.40、氷相で 0.10、OCは段階的親水化；Stier et al., 2005）を掛けた分を除去し、降水の再蒸発に応じて放出する。",
        "en": "Carry sea salt, sulfate, BC and OC aerosols with the closure's convective plume before layer rainout (the updraft and compensating subsidence that water isotopes follow; default true; works where the OSSP closure runs). In the updraft the share R_u(T_up) x E is scavenged with continuous mixed-phase WBF interpolation (0.99 soluble, 0.40 fresh BC, 0.10 ice, aging OC; Stier et al., 2005); evaporating precipitation releases it in proportion.",
    },
    "enable_aerosol_rainout": {
        "ja": "海塩・硫酸塩・BC・有機物エアロゾルの降水による除去を、地上降水に比例する一括係数ではなく、対流プルーム後の雲内・雲下除去に分けて計算する（既定 true）。雲内除去は予報凝結水 q_cond と雲量 f_cld から求めた雲内凝結水密度 L_k = clamp(ρ_d q_cond / max(f_cld, 0.05), 0.05, 2.0) g m⁻³ および雲量上限付き降水面積率 F_k ≤ f_cld（Luo et al., 2019; 予報雲量がない場合は気温依存 L(T) へフォールバック）と、連続的な混相雲（WBF）捕捉率 R_i(T) を用いる。雲下は降水の通過量と衝突係数（Croft et al., 2009）による。降水の再蒸発に応じて放出する。enable_mam4_aerosols のときは使わない。",
        "en": "Remove sea salt, sulfate, BC and OC aerosols by separate in-cloud and below-cloud scavenging after convective plume transport instead of one bulk coefficient times precipitation (default true). In-cloud removal uses prognostic condensed water q_cond and cloud fraction f_cld (L_k = clamp(rho_d q_cond / max(f_cld, 0.05), 0.05, 2.0) g m-3, precipitating fraction capped at f_cld; Luo et al., 2019, falling back to L(T) when absent) with continuous mixed-phase WBF scavenging ratios R_i(T); below cloud the falling precipitation collects particles with the coefficients of Croft et al. (2009). Evaporating precipitation releases them. Not used with enable_mam4_aerosols.",
    },
    "gm_fn10_gamma": {
        "ja": "Ferrari & Nikurashin (2010) による平均流（ACC 等の強流帯）に対する GM/Redi 渦拡散抑制の強さ γ_FN（既定 1.6）。0 以下で動的抑制と渦エネルギー時間遅れを無効化し、静的な Hallberg (2013) スケール係数へ戻る。",
        "en": "Ferrari & Nikurashin (2010) cross-jet kinematic suppression strength gamma_FN applied to GM and Redi diffusivities (default 1.6). Values <= 0 disable dynamic jet suppression and eddy-energy lag, reverting to the static Hallberg (2013) factor.",
    },
    "gm_eddy_tau_days": {
        "ja": "予報中規模渦運動エネルギー E_eddy の平衡値 E_eq への厳密指数緩和時定数 τ_eddy [days]（既定 540.0 日）。温暖化・風応力変化に対する南大洋渦補償の時間遅れを表す。",
        "en": "Exact exponential relaxation timescale tau_eddy [days] for prognostic subgrid mesoscale eddy kinetic energy E_eddy toward thermal-wind equilibrium E_eq (default 540.0 days), capturing Southern Ocean eddy-compensation lag under transient forcing.",
    },
    "enable_microsurface_24": {
        "ja": "陸域地形・海岸線・海洋 SST 勾配および未解像沿岸湧昇冷舌を統合した 24×24（AG6 で約 5 km）2D マイクロサーフェスと、デトレンド波数選択 2D フーリエ周期結合（教師 24×24 3D CRM 向け）を有効化。生徒 CRM はサブグリッド雲・降水非一様性のために (ny_t, nx_t) タイル構成を保持（既定 true）。",
        "en": "Enable the unified 24x24 (~5 km at AG6) land-topography-coastline-ocean 2D microsurface and detrended wavenumber-aware 2D Fourier periodic projection onto 24x24 teacher CRMs while preserving (ny_t, nx_t) student subgrid cloud and precipitation heterogeneity (default true).",
    },
    "enable_aerosol_budget": {
        "ja": "海塩・硫酸塩・BC・有機物・ダスト（と 210Pb）の放出、乾性沈着、湿性沈着を毎ステップ積算し、月平均の収支と気柱量を monthly.zarr に書く（既定 false）。false のとき emis_ss と emis_so4 は出力時刻の値のまま。enable_mam4_aerosols のときは使わない。",
        "en": "Accumulate emission, dry and wet deposition of sea salt, sulfate, BC, OC and dust (and 210Pb) every step, and write their monthly means and the column loads to monthly.zarr (default false). When false, emis_ss and emis_so4 stay snapshots at the output times. Not used with enable_mam4_aerosols.",
    },
    "enable_radionuclide_tracers": {
        "ja": "受動トレーサーの 222Rn と、その壊変で生じる 210Pb を計算する（既定 false、一括のエアロゾルが有効なとき。enable_mam4_aerosols では使わない）。Rn は Jacob et al. (1997) の放出（陸 60°S–60°N で 1 atom cm⁻² s⁻¹、海洋と 60–70° の陸で 0.005、凍結時は 1/3）、Pb は硫酸塩と同じ沈着を受け、鉛直輸送と湿性除去の評価に使う。",
        "en": "Compute passive 222Rn and its decay product 210Pb (default false; needs the bulk aerosols, not enable_mam4_aerosols). 222Rn uses the Jacob et al. (1997) source (1 atom cm-2 s-1 on land 60S-60N, 0.005 over oceans and land at 60-70 degrees, a third over frozen ground); 210Pb is removed like sulfate. They test vertical transport and wet removal.",
    },
    "enable_so2_tracer": {
        "ja": "硫黄を SO₂ として放出し、乾性沈着・OH による気相酸化・雲内の H₂O₂ と O₃ による酸化を経て硫酸塩にする（既定 false、一括のエアロゾルが有効なとき。enable_mam4_aerosols では使わない）。雲内酸化には enable_aerosol_rainout が必要。false では硫酸塩を直接放出する。",
        "en": "Emit sulfur as SO₂, which is deposited or becomes sulfate through OH in the gas phase and H₂O₂ and O₃ in cloud (default false; needs the bulk aerosols, not enable_mam4_aerosols). In-cloud oxidation needs enable_aerosol_rainout. When false, sulfate is emitted directly.",
    },
    "enable_prognostic_ch4_n2o": {
        "ja": "湿地・山火事・土壌・海洋 OMZ からの CH₄ / N₂O 放出と OH・成層圏 UV 消滅を解く温室効果ガス予報を有効化。",
        "en": "Enable prognostic global CH₄ and N₂O budgets balancing natural sources against OH and stratospheric UV sinks.",
    },
    "enable_silicate_weathering": {
        "ja": "数万年〜数億年スケールのケイ酸塩風化–火山 CO₂ サーモスタット（Walker et al., 1981）を有効化。",
        "en": "Enable Walker et al. (1981) carbonate–silicate weathering thermostat regulating long-term atmospheric CO₂.",
    },
    "enable_co2_3d_transport": {
        "ja": "co2_mode='prognostic' 時に 3 次元 CO₂ 移流・PBL 混合を有効化し、地域的な CO₂ 季節変動と南北勾配を再現。",
        "en": "Enable 3D SCVT FCT transport and PBL mixing of prognostic CO₂ to resolve seasonal and meridional gradients.",
    },
    "co2_anthro_pgc_yr": {
        "ja": "人為的 CO₂ 排出速度 [Pg C yr⁻¹]（co2_mode='prognostic' 時に大気炭素収支へ直接加算。現代 ~10 PgC/yr）。",
        "en": "Prescribed anthropogenic CO₂ emission rate [Pg C yr⁻¹] for prognostic CO₂ experiments (~10 PgC/yr modern).",
    },
    "co2_emissions_csv_path": {
        "ja": "時系列人為的 CO₂ 排出量 CSV パス（year, gtco2_yr または pgc_yr 列; co2_mode='prognostic' 時に co2_anthro_pgc_yr を上書き）。",
        "en": "Time-varying anthropogenic CO₂ emissions CSV path (year, gtco2_yr or pgc_yr; overrides co2_anthro_pgc_yr when co2_mode='prognostic').",
    },
    "enable_ocean_o2_omz": {
        "ja": "海洋 3D 溶存酸素 (O₂)・貧酸素水塊 (OMZ)・嫌気的脱窒および海洋 N₂O 放出の予報を有効化。",
        "en": "Enable 3D marine dissolved O₂, oxygen minimum zones (OMZ), anaerobic denitrification, and marine N₂O fluxes.",
    },
    "enable_volcanic_aerosols": {
        "ja": "成層圏火山性エアロゾル（SO₂ → H₂SO₄ 酸化・拡散・沈降）の放射・オゾン不均一破壊結合を有効化。",
        "en": "Enable stratospheric volcanic SO₂ → H₂SO₄ aerosol life cycle coupled to SW/LW radiation and heterogeneous O₃ loss.",
    },
    "volcanic_mode": {
        "ja": "火山噴火強制モード（pulse: 単発噴火パルス / cmip7_historical: CMIP7 v2.2.1 歴史噴火カタログ 1750–2023 / cmip7_background: CMIP7 1850–2021平均 定常背景 SAOD=0.0135 / csv: 独自CSV）。",
        "en": "Volcanic eruption forcing mode (pulse: single pulse / cmip7_historical: bundled CMIP7 v2.2.1 1750-2023 catalog / cmip7_background: CMIP7 1850-2021 mean steady SAOD=0.0135 / csv: custom CSV).",
    },
    "volcanic_csv_path": {
        "ja": "独自火山噴火カタログ CSV パス（decimal_year または year/month/day, lat_deg, so2_tg 列; volcanic_mode='csv' 時）。",
        "en": "Custom volcanic eruption catalog CSV path (decimal_year or year/month/day, lat_deg, so2_tg; used when volcanic_mode='csv').",
    },
    "volcanic_eruption_year": {
        "ja": "離散的大規模火山噴火パルスを発火するシミュレーション年 [yr]（負値で無効）。",
        "en": "Simulation year [yr] at which to inject a discrete explosive volcanic SO₂ pulse (< 0 disables).",
    },
    "volcanic_so2_tg": {
        "ja": "離散的火山噴火パルスの成層圏 SO₂ 注入量 [Tg SO₂]（例: 1991年ピナツボ噴火 ≈ 17 Tg）。",
        "en": "Stratospheric SO₂ mass [Tg SO₂] injected by a discrete eruption pulse (e.g., 17 Tg for 1991 Mt. Pinatubo).",
    },
    "volcanic_eruption_lat_deg": {
        "ja": "離散的火山噴火の緯度 [deg N]（例: ピナツボ 15°N、熱帯噴火は両半球へ拡散）。",
        "en": "Latitude [deg N] of the discrete volcanic eruption plume (tropical eruptions spread into both hemispheres).",
    },
    "volcanic_eruption_width_deg": {
        "ja": "噴火初期プルームの南北ガウス半値幅 [deg]。",
        "en": "Initial meridional Gaussian half-width [deg] of the injected volcanic SO₂ plume.",
    },
    "sai_so2_tg_yr": {
        "ja": "成層圏エアロゾル注入 (SAI) ジオエンジニアリング実験用の連続 SO₂ 注入率 [Tg SO₂ yr⁻¹]（0 で無効）。",
        "en": "Continuous stratospheric aerosol injection (SAI) SO₂ rate [Tg SO₂ yr⁻¹] for geoengineering experiments (0 = off).",
    },
    "sai_lat_band_deg": {
        "ja": "連続 SAI 注入を適用する低緯度帯幅 [±deg]。",
        "en": "Meridional half-band [±deg] over which continuous SAI SO₂ is injected.",
    },
    "enable_solar_cycle": {
        "ja": "11 年シュワーベ太陽活動周期による全太陽放射照度 (TSI) および成層圏 UV 光解離の変調を有効化。",
        "en": "Enable 11-year Schwabe solar cycle modulation of total solar irradiance (TSI) and stratospheric UV photolysis.",
    },
    "solar_cycle_amp_wm2": {
        "ja": "太陽活動周期の極大〜極小 TSI 振幅 [W m⁻²]（観測値 ≈ 1.0 W m⁻²）。",
        "en": "Peak-to-trough TSI amplitude [W m⁻²] of the solar cycle (observed ≈ 1.0 W m⁻²).",
    },
    "solar_cycle_period_yr": {
        "ja": "太陽活動周期の長さ [yr]（標準 11.0 年）。",
        "en": "Solar activity cycle period [yr] (default 11.0 yr).",
    },
    "solar_cycle_phase_yr": {
        "ja": "太陽活動周期の基準位相年 [yr]。",
        "en": "Reference phase year [yr] for the sinusoidal solar activity cycle.",
    },
    "volcanic_co2_pgc_yr": {
        "ja": "地質学的火山脱ガス CO₂ 供給率 [Pg C yr⁻¹]（ケイ酸塩風化サーモスタットとの長期平衡用、既定 0.03）。",
        "en": "Background volcanic CO₂ outgassing rate [Pg C yr⁻¹] balancing silicate weathering (default 0.03).",
    },
    "enable_maml_subgrid_topo": {
        "ja": "MAML サブグリッド山岳微気候ダウンスケーリング（Earth2014 σ_topo からの標高気温減率・斜面日射差）を有効化。",
        "en": "Enable MAML subgrid orographic lapse-rate and slope-aspect microclimate downscaling from Earth2014 σ_topo.",
    },
    "enable_maml_wetlands_lakes": {
        "ja": "MAML 動的湿地・氾濫原・湖沼の冠水率診断（水面蒸発・湿地 CH₄ 放出への結合）を有効化。",
        "en": "Enable dynamic MAML inundated wetlands, floodplains, and lakes coupled to open-water evaporation and CH₄.",
    },
    "enable_dynamic_lakes": {
        "ja": "湖マップ不使用の自律動的湖沼モデル（Earth2014 岩盤凹地＋谷底 Priority-Flood 盆地貯留、2層 FLake 熱力学・4°C 密度最大転倒・湖氷アルベド・河川溢流結合・乾燥消失）を有効化。",
        "en": "Enable map-free autonomous dynamic lakes (Earth2014 bedrock + valley-floor Priority-Flood basin storage, 2-layer FLake thermodynamics, 4 C overturning, lake ice/albedo, river sill-overflow, and desiccation).",
    },
    "lake_init_fill_frac": {
        "ja": "動的湖沼の初期一律満水率 [0–1]（地域マップなしの全球スカラー。0 で乾燥状態から降水・流出のみで形成、0.5 で中立初期値から気候平衡へ緩和）。",
        "en": "Uniform global initial fill fraction [0–1] for topographic lake basins (map-free scalar; 0 starts completely dry, 0.5 relaxes rapidly to wet/dry climate equilibrium).",
    },
    "lake_max_frac": {
        "ja": "1陸域 Voronoi セル内で動的湖沼が占め得る最大面積率 [0–1]（既定 0.85）。上げると大盆地の最大水面拡大を許容。",
        "en": "Maximum area fraction [0–1] of a land Voronoi cell allowed to flood as a dynamic lake (default 0.85).",
    },
    "lake_max_depth_m": {
        "ja": "動的湖沼の満水時平均水深の上限 [m]（既定 400 m）。上げるとバイカル湖やカスピ海等の深湖の熱慣性が増大。",
        "en": "Upper cap on full-spill mean dynamic lake depth [m] (default 400 m); raising increases thermal inertia of deep rift/tectonic basins.",
    },
    "lake_extinction_m1": {
        "ja": "淡水湖の Beer–Lambert 短波消散係数 k_ext [m⁻¹]（既定 0.5 m⁻¹）。上げると日射が浅い混合層に集中し夏季成層が強まる。",
        "en": "Freshwater Beer–Lambert shortwave extinction coefficient k_ext [m⁻¹] (default 0.5 m⁻¹); higher values concentrate solar heating in the epilimnion and strengthen summer stratification.",
    },
    "enable_wave_coupling": {
        "ja": "予報海洋波浪 (H_s, T_p)・Stokes ドリフト Langmuir 混合・波齢粗度・強風時海塩飛沫フラックスを有効化。",
        "en": "Enable prognostic ocean waves (H_s, T_p), Stokes-drift Langmuir KPP mixing, wave drag, and sea-spray fluxes.",
    },
    "enable_water_isotopes": {
        "ja": "3 次元水安定同位体 (H₂¹⁸O, HDO) の輸送・蒸発/凝結分別および積雪・氷床コア δ¹⁸O アーカイブを有効化。",
        "en": "Enable 3D prognostic stable water isotopes (H₂¹⁸O, HDO), Rayleigh/Craig–Gordon fractionation, and snow δ¹⁸O archive.",
    },
    "planet_preset": {
        "ja": "汎用惑星プリセット: earth / aquaplanet(全球海) / snowball_earth(全球凍結) / tidally_locked / trappist1e / mars_like / pangaea(250 Ma パンゲア超大陸)。",
        "en": "Universal planetary preset: 'earth', 'aquaplanet', 'snowball_earth', 'tidally_locked', 'trappist1e', 'mars_like', or 'pangaea' (250 Ma supercontinent).",
    },
    "enable_tidal_lock": {
        "ja": "同期潮汐固定日射（太陽直下点を経度固定、常昼半球と常夜半球を形成する系外惑星モード）を有効化。",
        "en": "Enable synchronous tidally locked insolation with a fixed substellar point (eyeball exoplanet climate).",
    },
    "substellar_lon_deg": {
        "ja": "潮汐固定モード (`enable_tidal_lock = true`) 時の太陽直下点経度 [deg E]。",
        "en": "Fixed substellar longitude [deg E] when enable_tidal_lock is true.",
    },
    "weathering_accel_factor": {
        "ja": "ケイ酸塩風化・火山脱ガスの地質時間加速倍率 [-]。古気候の長期 CO₂ 平衡を短時間で到達させる。",
        "en": "Geological acceleration multiplier [-] for silicate weathering and volcanic CO₂ equilibration.",
    },
    "enable_milankovitch_orbit": {
        "ja": "Berger (1978) / Laskar (2004) に基づくミランコビッチ軌道要素（離心率・傾斜角・歳差）の連続進化を有効化。",
        "en": "Enable continuous analytical Milankovitch orbital evolution (eccentricity, obliquity, precession).",
    },
    "milankovitch_start_kyr": {
        "ja": "ミランコビッチ軌道計算の開始エポック（J2000 基準 [kyr]、例: 最終氷期極大期 LGM なら -21.0）。",
        "en": "Starting orbital epoch relative to J2000 [kyr] (e.g., -21.0 for Last Glacial Maximum).",
    },
    "milankovitch_accel_factor": {
        "ja": "ミランコビッチ軌道進化の時間加速倍率 [-]（例: 100 で 100 モデル年に 1 万年分の軌道変化）。",
        "en": "Orbital acceleration factor [-] for paleoclimate transient runs (e.g., 100 compresses 10 kyr into 100 model yr).",
    },
    "re_liq_um": {
        "ja": "1 モーメント微物理時（またはフォールバック時）の液雲有効半径 r_e [μm]（既定 10.0 μm）。",
        "en": "Fallback / 1-moment liquid cloud droplet effective radius r_e [μm] (default 10.0 μm).",
    },
    "re_ice_um": {
        "ja": "1 モーメント微物理時（またはフォールバック時）の氷雲有効半径 r_e [μm]（既定 60.0 μm）。",
        "en": "Fallback / 1-moment ice cloud crystal effective radius r_e [μm] (default 60.0 μm).",
    },
    "cloud_sw_inhomog": {
        "ja": "雲内部のサブグリッド短波光学的不均一性係数 χ_SW [-]（Cahalan et al., 1994; 既定 0.84）。小さいほど雲アルベド低下。",
        "en": "Subgrid shortwave cloud optical inhomogeneity factor χ_SW [-] (Cahalan et al., 1994; default 0.84).",
    },
    "microphysics_scheme": {
        "ja": "雲微物理スキーム選択: one_moment(1M SAM) / two_moment(2M KK00) / six_class_2m(既定: 6種2M Morrison雨雪霰)。",
        "en": "Cloud microphysics selector: 'one_moment' (SAM 1M), 'two_moment' (KK00 2M), or 'six_class_2m' (default: Morrison 6-class).",
    },

    # =========================================================================
    # [icesheet] (5)
    # =========================================================================
    "enable_dynamic_icesheet": {
        "ja": "Glen 流動則 (n=3) SIA 動的氷床モデルと基盤アイソスタシー・鉛直格子再構築を有効化。",
        "en": "Enable Glen (n=3) SIA dynamic ice-sheet flow, bedrock isostasy, and conservative vertical grid remapping.",
    },
    "icesheet_ema_years": {
        "ja": "氷床表面質量収支 (SMB) の年々変動を平滑化する指数移動平均 (EMA) 時定数 [yr]。",
        "en": "Exponential moving-average (EMA) smoothing timescale [yr] for climatic ice-sheet surface mass balance.",
    },
    "icesheet_accel_factor": {
        "ja": "氷床流動・質量収支の時間加速倍率 [-]（1.0 で実時間、100.0 で 1 モデル年あたり 100 年分の氷床進化）。",
        "en": "Ice-sheet asynchronous time acceleration factor [-] (1.0 = real time; 100.0 = 100 ice-years per climate year).",
    },
    "icesheet_accel_spinup_years": {
        "ja": "氷床加速倍率を 1.0 へ指数減衰させるスピンアップ年数 [yr]（0.0 で一定倍率維持）。",
        "en": "Spin-up e-folding timescale [yr] relaxing acceleration toward 1.0 (0.0 keeps constant acceleration).",
    },
    "icesheet_isostasy_tau_yr": {
        "ja": "氷床荷重に対するマントル・リソスフェアのアイソスタシー緩和時定数 [yr]（既定 1000 年）。",
        "en": "Glacial isostatic adjustment (bedrock–mantle relaxation) timescale [yr] (default 1000 yr).",
    },

    # =========================================================================
    # [output] (23)
    # =========================================================================
    "out_dir": {
        "ja": "計算結果（Zarr / CSV / リスタート）の保存先ディレクトリ（空欄で ~/aoba_outputs を自動使用）。",
        "en": "Output directory for Zarr stores, CSV diagnostics, and restarts (empty = default ~/aoba_outputs).",
    },
    "years": {
        "ja": "積分年数 [yr]（end_date が空欄のときに有効）。",
        "en": "Total integration length [yr] (used when end_date is empty).",
    },
    "end_date": {
        "ja": "任意の終了暦日（YYYY-MM-DD 形式）。指定すると years より優先される。",
        "en": "Optional explicit calendar end date (YYYY-MM-DD); overrides 'years' when non-empty.",
    },
    "days_per_year": {
        "ja": "1 年の公転日数 [days yr⁻¹]（現代地球グレゴリオ平均 365.2425 日。`[output]` で 0.0 を指定すると `[constants]` の値と連動する）。",
        "en": "Orbital year length [days yr⁻¹] (default 365.2425 days for Gregorian Earth; setting 0.0 in `[output]` inherits `[constants] days_per_year`).",
    },
    "zarr_dir_partition": {
        "ja": "Zarr 出力分割方式: yearly(年別 year_XXXX/ フォルダへ分割・推奨) / single(単一ストアへ追記)。",
        "en": "Zarr partitioning strategy: 'yearly' (per-year year_XXXX/ folders, recommended) or 'single'.",
    },
    "daily_csv_enabled": {
        "ja": "全球日平均時系列ファイル `daily_global.csv` の書き出しを有効化。",
        "en": "Enable writing daily global-mean diagnostic time series (`daily_global.csv`).",
    },
    "daily_csv_interval_days": {
        "ja": "`daily_global.csv` の出力時間間隔 [日]（既定 1.0 日）。",
        "en": "Output cadence [days] for `daily_global.csv` (default 1.0 day).",
    },
    "monthly_mean_enabled": {
        "ja": "時間平均 2D/3D/サブグリッド気候場 `monthly.zarr` の出力を有効化。",
        "en": "Enable writing time-averaged climate fields to `monthly.zarr`.",
    },
    "monthly_mean_periods_per_year": {
        "ja": "`monthly.zarr` の年間平均区間数 [-]（12 で月平均、24 で半月平均）。",
        "en": "Number of averaging periods per year [-] in `monthly.zarr` (12 = monthly, 24 = semi-monthly).",
    },
    "monthly_mean_sample_hours": {
        "ja": "月平均積算時のサンプリング間隔 [時間]（既定 6.0 時間＝1日4回積算）。",
        "en": "Sampling cadence [hours] accumulated into each `monthly.zarr` average (default 6.0 h).",
    },
    "monthly_mean_include_2d": {
        "ja": "`monthly.zarr` に 2D 地表・TOA・海洋・ESM 診断変数を含める。",
        "en": "Include 2D surface, TOA, ocean, and ESM diagnostic variables in `monthly.zarr`.",
    },
    "monthly_mean_include_3d": {
        "ja": "`monthly.zarr` に 3D 大気変数（気温・気圧・水蒸気・風速等）を含める。",
        "en": "Include 3D atmospheric variables (T, p, q_v, u, v) in `monthly.zarr`.",
    },
    "monthly_mean_include_subgrid_2d": {
        "ja": "`monthly.zarr` に埋め込み CRM / MAML サブグリッド 2D 統計変数を含める。",
        "en": "Include embedded CRM / MAML subgrid 2D statistics in `monthly.zarr`.",
    },
    "snapshots_enabled": {
        "ja": "瞬時スナップショット `snapshots.zarr`（全 ESM 2D/3D 瞬時場）の出力を有効化。",
        "en": "Enable writing instantaneous state snapshots to `snapshots.zarr`.",
    },
    "snapshots_periods_per_year": {
        "ja": "`snapshots.zarr` の年間出力回数 [-]（既定 12 回＝毎月1回）。",
        "en": "Number of instantaneous snapshots written per year [-] (default 12).",
    },
    "snapshots_include_2d": {
        "ja": "`snapshots.zarr` に 2D 表面・ESM 変数（オゾン・同位体・波浪・湿地・CO₂ 等）を含める。",
        "en": "Include 2D surface and Full-ESM variables (O₃, isotopes, waves, wetlands, CO₂) in `snapshots.zarr`.",
    },
    "snapshots_include_3d": {
        "ja": "`snapshots.zarr` に 3D 大気瞬時場を含める。",
        "en": "Include 3D instantaneous atmospheric fields in `snapshots.zarr`.",
    },
    "snapshots_include_subgrid_2d": {
        "ja": "`snapshots.zarr` に CRM / MAML サブグリッド 2D 瞬時場を含める。",
        "en": "Include CRM / MAML subgrid 2D instantaneous fields in `snapshots.zarr`.",
    },
    "restart_interval_years": {
        "ja": "年次チェックポイント `restart.pt` の保存間隔 [年]（既定 1 年）。",
        "en": "Annual checkpoint (`restart.pt`) save interval [years] (default 1).",
    },
    "restart_monthly": {
        "ja": "毎月末に中間リスタート `restart_mid.pt` を自動保存（途中中断からの完全決定論的再開を可能にする）。",
        "en": "Save mid-year checkpoint `restart_mid.pt` at every month end for lossless interruption recovery.",
    },
    "cmip7_output_enabled": {
        "ja": "CMIP7 Data Request v1.2 準拠の標準化月平均 Zarr ストリーム出力を有効化（既定 true；スピンアップ負荷を抑える場合は false）。",
        "en": "Enable CMIP7 Data Request v1.2 standardized monthly Zarr stream (default true; set false to omit during spin-up).",
    },
    "cmip7_include_plev19": {
        "ja": "CMIP7 出力時に 3D 大気変数を標準 19 気圧面 (plev19) へ鉛直補間して出力する。",
        "en": "Interpolate 3D atmospheric variables onto CMIP7 standard 19 pressure levels (plev19).",
    },
    "cmip7_include_ocean_3d": {
        "ja": "CMIP7 出力時に 3D 海洋変数（水温・塩分・流速・BGC）を海洋鉛直層 (olevel) で出力する。",
        "en": "Include 3D ocean variables (thetao, so, uo, vo, BGC) on model ocean levels (olevel) in CMIP7 output.",
    },
    "cmip7_daily_enabled": {
        "ja": "CMIP7 日平均・日極値・主要気圧面（850/500/200 hPa）ストリーム `cmip7_daily.zarr` を出力する（MJO・赤道波・ストームトラック・ETCCDI 極端指数評価用）。",
        "en": "Enable CMIP7 daily mean, extrema (tasmax/tasmin/sfcWindmax), and 850/500/200 hPa slice stream (`cmip7_daily.zarr`) for MJO, storm-track, and ETCCDI diagnostics.",
    },
    "cmip7_cosp_enabled": {
        "ja": "GPU ネイティブ衛星シミュレータ `AOBA-COSP2`（CALIPSO-GOCCP ライダー・位相・不透明度、ISCCP/MODIS 7×7 結合ヒストグラム、CloudSat 94 GHz レーダー CFAD）を `cmip7_monthly.zarr` に出力する。",
        "en": "Enable GPU-native AOBA-COSP2 satellite simulators (CALIPSO-GOCCP lidar/phase/opacity, ISCCP/MODIS 7x7 joint histograms, CloudSat 94 GHz CFAD) in `cmip7_monthly.zarr`.",
    },
    "highfreq_enabled": {
        "ja": "高頻度2D対流・波動出力 `highfreq.zarr`（降水日周期・Wheeler–Kiladis 赤道波・上層波動）および全鉛直層帯状平均波動・GWD 出力 `zonal_waves.zarr`（QBO・EPフラックス・CRM上面連続性・重力波ドラッグ）を有効化する。",
        "en": "Enable high-frequency 2D convective/wave output (`highfreq.zarr`: diurnal precipitation cycle, Wheeler–Kiladis equatorial waves, upper-air waves) and full-column zonal-mean wave/GWD diagnostics (`zonal_waves.zarr`: QBO, EP flux, CRM-lid continuity, GWD).",
    },
    "highfreq_interval_hours": {
        "ja": "`highfreq.zarr` および `zonal_waves.zarr` の出力時間間隔 [時間]（既定 3.0 時間＝1日8回；降水日周期・極端降水・高周波重力波・熱潮汐・準2日波・赤道波スペクトルを解像）。",
        "en": "Output cadence [hours] for `highfreq.zarr` and `zonal_waves.zarr` (default 3.0 h = 8x/day; resolves diurnal precipitation, extreme rain, high-frequency gravity waves, tides, Q2DW, and equatorial waves).",
    },
    "highfreq_include_upper_air": {
        "ja": "`highfreq.zarr` に指定高度スライスの瞬時上層場（気温・東西風・南北風・鉛直速度）を含める（ジェット流路・ストームトラック・重力波・中間圏ノーマルモード解析用）。",
        "en": "Include instantaneous upper-air altitude slices (T, u, v, w) in `highfreq.zarr` for jet-stream, storm-track, gravity-wave, and mesospheric normal-mode/tide analysis.",
    },
    "highfreq_upper_air_km": {
        "ja": "`highfreq.zarr` で抽出する上層スライスの目標高度 [km]（カンマ区切り、既定 `10,20,30,50,75`＝ジェット・CRMスポンジ下/上・成層圏界面・中間圏）。各モデルの最近傍鉛直層へ自動対応。",
        "en": "Comma-separated target altitudes [km] for `highfreq.zarr` upper-air slices (default `10,20,30,50,75`: jet, below/above CRM sponge, stratopause, mesosphere); automatically mapped to nearest valid model levels.",
    },

    # =========================================================================
    # [constants] (26)
    # =========================================================================
    "earth_radius": {
        "ja": "惑星平均半径 R_E [m]（地球 6.371×10⁶ m）。SCVT セル面積・距離・球面微分演算子に反映。",
        "en": "Mean planetary radius R_E [m] (Earth 6.371e6 m); scales SCVT areas, distances, and spherical operators.",
    },
    "gravity": {
        "ja": "表面重力加速度 g [m s⁻²]（地球標準重力 9.80665 m s⁻²）。静力学平衡と浮力を支配する。",
        "en": "Surface gravitational acceleration g [m s⁻²] (Earth 9.80665); governs hydrostatics and buoyancy.",
    },
    "omega_earth": {
        "ja": "地球基準自転角速度 Ω_E [rad s⁻¹]（7.292115×10⁻⁵）。既定の参照定数。",
        "en": "Reference Earth angular rotation rate Ω_E [rad s⁻¹] (7.292115e-5).",
    },
    "seconds_per_day": {
        "ja": "1 恒星/太陽日の秒数 [s day⁻¹]（地球 86400 s）。日周サイクル・日次積算の基準。",
        "en": "Length of one planetary solar day [s day⁻¹] (Earth 86400 s).",
    },
    "r_d": {
        "ja": "乾燥空気の気体定数 R_d [J kg⁻¹ K⁻¹]（287.04）。状態方程式 p = ρ R T に使用。",
        "en": "Specific gas constant for dry air R_d [J kg⁻¹ K⁻¹] (287.04).",
    },
    "cp_d": {
        "ja": "乾燥空気の定圧比熱 c_pd [J kg⁻¹ K⁻¹]（1004.64）。断熱減率と温位変換に使用。",
        "en": "Specific heat capacity of dry air at constant pressure c_pd [J kg⁻¹ K⁻¹] (1004.64).",
    },
    "r_v": {
        "ja": "水蒸気の気体定数 R_v [J kg⁻¹ K⁻¹]（461.5）。仮温位浮力と Clausius–Clapeyron 式に使用。",
        "en": "Specific gas constant for water vapor R_v [J kg⁻¹ K⁻¹] (461.5).",
    },
    "cp_v": {
        "ja": "水蒸気の定圧比熱 c_pv [J kg⁻¹ K⁻¹]（1846.0）。",
        "en": "Specific heat capacity of water vapor at constant pressure c_pv [J kg⁻¹ K⁻¹] (1846.0).",
    },
    "p_ref": {
        "ja": "温位・エクスナー関数の基準気圧 p₀ [Pa]（100000 Pa = 1000 hPa）。",
        "en": "Reference pressure p₀ [Pa] for potential temperature and Exner function (100000 Pa).",
    },
    "t_freeze": {
        "ja": "純水の凝固点温度 [K]（273.15 K = 0 °C）。積雪・凍土・相変化の基準。",
        "en": "Freezing point of pure liquid water [K] (273.15 K = 0 °C).",
    },
    "t_triple": {
        "ja": "水の三重点温度 [K]（273.16 K）。飽和水蒸気圧式の基準点。",
        "en": "Triple-point temperature of water [K] (273.16 K) used in saturation vapor pressure.",
    },
    "e_triple": {
        "ja": "水の三重点飽和水蒸気圧 [Pa]（611.2 Pa）。",
        "en": "Saturation vapor pressure at the triple point of water [Pa] (611.2 Pa).",
    },
    "l_v0": {
        "ja": "0 °C における水の蒸発潜熱 L_v0 [J kg⁻¹]（2.501×10⁶）。",
        "en": "Latent heat of vaporization of water at 0 °C [J kg⁻¹] (2.501e6).",
    },
    "l_f0": {
        "ja": "0 °C における水の融解潜熱 L_f0 [J kg⁻¹]（3.337×10⁵）。",
        "en": "Latent heat of fusion of ice at 0 °C [J kg⁻¹] (3.337e5).",
    },
    "t_ice_all": {
        "ja": "混合相雲が 100% 氷晶となる下限温度 [K]（既定 253.15 K = -20 °C）。",
        "en": "Temperature [K] below which mixed-phase cloud condensate is 100% ice (default 253.15 K).",
    },
    "t_liq_all": {
        "ja": "混合相雲が 100% 過冷却水滴となる上限温度 [K]（既定 273.16 K）。",
        "en": "Temperature [K] above which cloud condensate is 100% liquid (default 273.16 K).",
    },
    "stefan_boltzmann": {
        "ja": "シュテファン・ボルツマン定数 σ [W m⁻² K⁻⁴]（5.670374419×10⁻⁸）。黒体長波放射 σT⁴ に使用。",
        "en": "Stefan–Boltzmann constant σ [W m⁻² K⁻⁴] (5.670374419e-8) for thermal blackbody emission.",
    },
    "von_karman": {
        "ja": "カルマン定数 κ [-]（0.40）。接地境界層および粗度サブレイヤ相似則に使用。",
        "en": "von Kármán constant κ [-] (0.40) in surface-layer and RSL similarity theory.",
    },
    "rho_seawater": {
        "ja": "海水の基準密度 ρ_sw [kg m⁻³]（1025.0）。海洋熱容量・応力変換に使用。",
        "en": "Reference seawater density ρ_sw [kg m⁻³] (1025.0).",
    },
    "cp_seawater": {
        "ja": "海水の定圧比熱 c_p,sw [J kg⁻¹ K⁻¹]（3990.0）。海洋貯熱量計算に使用。",
        "en": "Specific heat capacity of seawater c_p,sw [J kg⁻¹ K⁻¹] (3990.0).",
    },
    "t_freeze_ocean": {
        "ja": "塩分 ~35 psu 海水の凝固点温度 [K]（271.35 K = -1.8 °C）。海氷結氷・融解基準。",
        "en": "Freezing point of saline ocean water [K] (271.35 K = -1.8 °C) governing sea-ice formation.",
    },
    "rho_seaice": {
        "ja": "海氷密度 ρ_ice [kg m⁻³]（917.0）。海氷質量から氷厚への換算に使用。",
        "en": "Sea-ice bulk density ρ_ice [kg m⁻³] (917.0).",
    },
    "k_therm_seaice": {
        "ja": "海氷の熱伝導率 k_ice [W m⁻¹ K⁻¹]（2.034）。海氷を通じた海洋から大気への伝導熱流を支配。",
        "en": "Thermal conductivity of sea ice [W m⁻¹ K⁻¹] (2.034) governing conductive heat flux through ice.",
    },
    "k_therm_snow": {
        "ja": "積雪の熱伝導率 k_snow [W m⁻¹ K⁻¹]（0.3096）。海氷・陸地上の断熱効果を決定。",
        "en": "Thermal conductivity of snowpack [W m⁻¹ K⁻¹] (0.3096) controlling surface insulation.",
    },
    "o2_mixing_ratio": {
        "ja": "大気中の酸素モル分率 [mol mol⁻¹]（現代地球 0.20946）。光呼吸およびオゾン光化学に使用。",
        "en": "Atmospheric O₂ mole fraction [mol mol⁻¹] (Earth 0.20946) used in photorespiration and ozone chemistry.",
    },

    # =========================================================================
    # [radiation] (7)
    # =========================================================================
    "solar_frac_sw1": {
        "ja": "全太陽放射のうち可視・紫外域 (SW1, <0.7 μm) が占める割合 [-]（既定 0.45976）。",
        "en": "Fraction [-] of total solar irradiance in the UV+VIS band (SW1, <0.7 μm; default 0.45976).",
    },
    "lw_window_frac": {
        "ja": "黒体長波放射のうち大気窓領域 (8–12 μm) に配分する割合 [-]（4バンド放射用）。",
        "en": "Fraction [-] of blackbody LW flux assigned to the 8–12 μm atmospheric window (4-band scheme).",
    },
    "o3_g1": {
        "ja": "RCEMIP 解析的オゾン鉛直プロファイル係数 g₁ [ppmv]（ピーク濃度スケール）。",
        "en": "RCEMIP analytic ozone profile peak scale parameter g₁ [ppmv].",
    },
    "o3_g2": {
        "ja": "解析的オゾン鉛直プロファイルの上空減衰指数 g₂ [-]（高空外挿のべき乗則にも使用）。",
        "en": "Analytic ozone profile upper-stratospheric pressure exponent g₂ [-].",
    },
    "o3_g3": {
        "ja": "解析的オゾン鉛直プロファイルのピーク気圧係数 g₃ [hPa]（成層圏ピーク高度を制御）。",
        "en": "Analytic ozone profile peak-pressure coefficient g₃ [hPa].",
    },
    "par_frac_of_sw1": {
        "ja": "SW1（可視＋紫外）のうち光合成有効放射 PAR (400–700 nm) が占める割合 [-]（既定 0.88）。",
        "en": "Fraction [-] of SW1 irradiance falling in photosynthetically active radiation (PAR, 400–700 nm).",
    },
    "umol_per_joule_par": {
        "ja": "PAR エネルギーから光合成光量子束密度 PPFD への換算係数 [μmol photons J⁻¹]（既定 4.57）。",
        "en": "Conversion factor from PAR energy to photon flux density PPFD [μmol photons J⁻¹] (default 4.57).",
    },

    # =========================================================================
    # [microphysics] (32)
    # =========================================================================
    "rho_rain": {"ja": "雨滴の粒子密度 ρ_r [kg m⁻³]（1000.0）。", "en": "Bulk density of rain drops ρ_r [kg m⁻³] (1000.0)."},
    "rho_snow": {"ja": "雪片のかさ密度 ρ_s [kg m⁻³]（100.0）。", "en": "Bulk density of snow aggregates ρ_s [kg m⁻³] (100.0)."},
    "rho_graupel": {"ja": "霰（あられ）の粒子密度 ρ_g [kg m⁻³]（400.0）。", "en": "Bulk density of rimed graupel ρ_g [kg m⁻³] (400.0)."},
    "n0_rain": {"ja": "Marshall–Palmer 雨滴粒径分布の切片パラメータ N₀,r [m⁻⁴]（8×10⁶）。", "en": "Rain exponential size-distribution intercept N₀,r [m⁻⁴] (8e6)."},
    "n0_snow": {"ja": "雪粒径分布の切片パラメータ N₀,s [m⁻⁴]（3×10⁶）。", "en": "Snow exponential size-distribution intercept N₀,s [m⁻⁴] (3e6)."},
    "n0_graupel": {"ja": "霰粒径分布の切片パラメータ N₀,g [m⁻⁴]（4×10⁶）。", "en": "Graupel exponential size-distribution intercept N₀,g [m⁻⁴] (4e6)."},
    "a_fall_rain": {"ja": "雨滴終端落下速度則 v_r = a_r D^{b_r} の係数 a_r [m^{1-b} s⁻¹]（842.0）。", "en": "Rain terminal fall-speed prefactor a_r in v = a D^b (842.0)."},
    "b_fall_rain": {"ja": "雨滴終端落下速度則のべき指数 b_r [-]（0.80）。", "en": "Rain terminal fall-speed exponent b_r [-] (0.80)."},
    "a_fall_snow": {"ja": "雪片終端落下速度則の係数 a_s [m^{1-b} s⁻¹]（5.75）。", "en": "Snow terminal fall-speed prefactor a_s (5.75)."},
    "b_fall_snow": {"ja": "雪片終端落下速度則のべき指数 b_s [-]（0.25）。", "en": "Snow terminal fall-speed exponent b_s [-] (0.25)."},
    "a_fall_graupel": {"ja": "霰終端落下速度則の係数 a_g [m^{1-b} s⁻¹]（94.5）。", "en": "Graupel terminal fall-speed prefactor a_g (94.5)."},
    "b_fall_graupel": {"ja": "霰終端落下速度則のべき指数 b_g [-]（0.50）。", "en": "Graupel terminal fall-speed exponent b_g [-] (0.50)."},
    "e_rc": {"ja": "雨滴による雲水捕捉効率 E_rc [-]（1.0）。", "en": "Collection efficiency E_rc [-] of cloud liquid by rain (1.0)."},
    "e_sc": {"ja": "雪片による雲水捕捉（ライミング）効率 E_sc [-]（1.0）。", "en": "Riming collection efficiency E_sc [-] of cloud liquid by snow (1.0)."},
    "e_gc": {"ja": "霰による雲水捕捉効率 E_gc [-]（1.0）。", "en": "Collection efficiency E_gc [-] of cloud liquid by graupel (1.0)."},
    "e_ri": {"ja": "雨滴による雲氷捕捉効率 E_ri [-]（1.0）。", "en": "Collection efficiency E_ri [-] of cloud ice by rain (1.0)."},
    "e_si": {"ja": "雪片による雲氷凝集捕捉効率 E_si [-]（0.26）。", "en": "Aggregation collection efficiency E_si [-] of cloud ice by snow (0.26)."},
    "e_gi": {"ja": "霰による雲氷捕捉効率 E_gi [-]（0.1）。", "en": "Collection efficiency E_gi [-] of cloud ice by graupel (0.1)."},
    "qc_autoconv_thresh": {
        "ja": "1M (KR03) スキーム専用で雲水が雨へ自動変換を開始する閾値混合比 q_c0 [kg kg⁻¹]（1×10⁻³）。標準の six_class_2m / two_moment では kk00_* を使用。",
        "en": "Cloud liquid mixing-ratio threshold q_c0 [kg kg⁻¹] (1e-3) for one_moment (KR03) autoconversion only; two_moment/six_class_2m use kk00_* parameters.",
    },
    "qi_aggreg_thresh": {
        "ja": "雲氷が雪へ凝集変換を開始する閾値混合比 q_i0 [kg kg⁻¹]（2.0×10⁻⁶）。",
        "en": "Cloud ice mixing-ratio threshold q_i0 [kg kg⁻¹] for ice-to-snow aggregation (2.0e-6).",
    },
    "rate_autoconv": {
        "ja": "1M (KR03) スキーム専用の雲水自動変換時定数逆数 α_auto [s⁻¹]（1×10⁻³）。標準の six_class_2m / two_moment では kk00_* を使用。",
        "en": "Cloud-to-rain autoconversion rate constant [s⁻¹] (1e-3) for one_moment (KR03) only; two_moment/six_class_2m use kk00_* parameters.",
    },
    "rate_ice_aggreg": {
        "ja": "雲氷から雪への凝集変換速度定数 [s⁻¹]（5.0×10⁻³）。",
        "en": "Cloud-ice to snow aggregation rate constant [s⁻¹] (5.0e-3).",
    },
    "vt_cloud_ice": {
        "ja": "雲氷（巻雲）の代表沈降速度 v_ti [m s⁻¹]（既定 1.10; Heymsfield & Iaquinta, 2000）。上層雲寿命と OLR を大きく左右する。",
        "en": "Characteristic cloud-ice sedimentation speed [m s⁻¹] (1.10; Heymsfield & Iaquinta, 2000); strongly affects cirrus lifetime and OLR.",
    },
    "cloud_droplet_conc_cm3": {
        "ja": "1M/参照雲粒数濃度 N_c [cm⁻³]（既定 60）。2M ではエアロゾルから動的予報される。",
        "en": "Reference cloud droplet number concentration N_c [cm⁻³] (60; prognostic in 2M schemes).",
    },
    "ccn_ocean_base_cm3": {
        "ja": "清浄な海洋大気の背景雲凝結核 (CCN) 数濃度 [cm⁻³]（既定 30; Andreae, 2009）。",
        "en": "Background maritime cloud condensation nuclei (CCN) concentration [cm⁻³] (default 30; Andreae, 2009).",
    },
    "ccn_land_base_cm3": {
        "ja": "清浄な陸域大気の背景 CCN 数濃度 [cm⁻³]（既定 95）。",
        "en": "Background continental CCN concentration [cm⁻³] (default 95).",
    },
    "ccn_dust_scale_cm3": {
        "ja": "鉱物ダスト質量から追加活性化される CCN 数濃度スケール [cm⁻³]（既定 120）。",
        "en": "Additional CCN activation scale [cm⁻³] from prognostic mineral dust loading (default 120).",
    },
    "inp_dust_enhance": {
        "ja": "鉱物ダスト存在下での氷晶核 (INP) 増強倍率 [-]（既定 4.0）。混合相雲の凍結率を高める。",
        "en": "Ice-nucleating particle (INP) enhancement multiplier [-] due to mineral dust (default 4.0).",
    },
    "t0_precip": {"ja": "1M/2M 降水種診断で雨 100% となる上限温度 [K]（283.16 K）。", "en": "Upper temperature [K] for 100% rain partitioning in diagnostic precipitation (283.16 K)."},
    "t00_precip": {"ja": "1M/2M 降水種診断で固体降水（雪・霰）100% となる下限温度 [K]（268.16 K）。", "en": "Lower temperature [K] for 100% frozen precipitation partitioning (268.16 K)."},
    "t0_graupel": {"ja": "固体降水中の霰比率が最大となる上限温度 [K]（283.16 K）。", "en": "Upper temperature [K] controlling graupel fraction in diagnostic frozen precipitation (283.16 K)."},
    "t00_graupel": {"ja": "固体降水がすべて雪となる下限温度 [K]（223.16 K）。", "en": "Lower temperature [K] below which diagnostic frozen precipitation is pure snow (223.16 K)."},

    # =========================================================================
    # [turbulence] (13)
    # =========================================================================
    "mynn_b1": {"ja": "MYNN Level 2.5 乱流運動エネルギー (TKE) 散逸定数 B₁ [-]（24.0）。", "en": "MYNN Level 2.5 TKE dissipation closure constant B₁ [-] (24.0)."},
    "mynn_b2": {"ja": "MYNN Level 2.5 温位分散散逸定数 B₂ [-]（15.0）。", "en": "MYNN Level 2.5 temperature-variance dissipation constant B₂ [-] (15.0)."},
    "mynn_c2": {"ja": "MYNN 圧力歪み相関定数 C₂ [-]（0.75）。", "en": "MYNN pressure-strain correlation constant C₂ [-] (0.75)."},
    "mynn_c3": {"ja": "MYNN 浮力圧力相関定数 C₃ [-]（0.352）。", "en": "MYNN buoyancy-pressure correlation constant C₃ [-] (0.352)."},
    "mynn_c5": {"ja": "MYNN 速度剪断圧力相関定数 C₅ [-]（0.20）。", "en": "MYNN shear-pressure correlation constant C₅ [-] (0.20)."},
    "mynn_gamma1": {"ja": "MYNN 等方化定数 γ₁ [-]（0.235）。", "en": "MYNN return-to-isotropy constant γ₁ [-] (0.235)."},
    "mynn_pr_n": {"ja": "中立成層時の乱流プラントル数 Pr_n = K_m/K_h [-]（0.74）。", "en": "Neutral turbulent Prandtl number Pr_n = K_m/K_h [-] (0.74)."},
    "tke_min": {"ja": "数値安定性のための TKE 下限値 [m² s⁻²]（1×10⁻⁴）。", "en": "Minimum floor value for turbulent kinetic energy TKE [m² s⁻²] (1e-4)."},
    "rsl_mu_m": {"ja": "De Ridder (2010) 粗度サブレイヤ (RSL) 運動量補正パラメータ μ_m [-]（2.59）。", "en": "De Ridder (2010) Roughness Sublayer (RSL) momentum parameter μ_m [-] (2.59)."},
    "rsl_mu_h": {"ja": "De Ridder (2010) RSL 熱・水蒸気補正パラメータ μ_h [-]（0.95）。", "en": "De Ridder (2010) RSL scalar (heat/moisture) parameter μ_h [-] (0.95)."},
    "rsl_nu": {"ja": "De Ridder (2010) RSL 減衰スケール定数 ν [-]（0.50）。", "en": "De Ridder (2010) RSL decay-scale constant ν [-] (0.50)."},
    "rsl_lambda": {"ja": "De Ridder (2010) RSL 長さ比定数 λ [-]（1.50）。", "en": "De Ridder (2010) RSL length-scale ratio λ [-] (1.50)."},
    "kinematic_visc_air": {"ja": "空気の分子動粘性係数 ν_air [m² s⁻¹]（1.5×10⁻⁵）。滑面海面粗度計算に使用。", "en": "Molecular kinematic viscosity of air [m² s⁻¹] (1.5e-5) for aerodynamically smooth ocean drag."},

    # =========================================================================
    # [surface] (24)
    # =========================================================================
    "cs_dry_soil": {"ja": "乾燥土壌の体積熱容量 [J m⁻³ K⁻¹]（1.26×10⁶）。", "en": "Volumetric heat capacity of dry mineral soil [J m⁻³ K⁻¹] (1.26e6)."},
    "kappa_dry_soil": {"ja": "乾燥土壌の熱伝導率 [W m⁻¹ K⁻¹]（0.30）。", "en": "Thermal conductivity of dry soil [W m⁻¹ K⁻¹] (0.30)."},
    "soil_porosity": {"ja": "土壌空隙率（飽和体積含水率）θ_sat [m³ m⁻³]（0.43）。", "en": "Soil porosity (saturated volumetric water content) θ_sat [m³ m⁻³] (0.43)."},
    "psi_sat_soil": {"ja": "飽和土壌マトリックポテンシャル ψ_sat [m]（-0.20 m）。", "en": "Saturated soil matric potential ψ_sat [m] (-0.20 m)."},
    "b_clapp_soil": {"ja": "Clapp–Hornberger 土壌水分特性曲線のべき指数 b [-]（5.39）。", "en": "Clapp–Hornberger soil water retention exponent b [-] (5.39)."},
    "k_sat_soil": {"ja": "飽和透水係数 K_sat [m s⁻¹]（7×10⁻⁶）。土壌浸透と地下流出速度を支配。", "en": "Saturated hydraulic conductivity K_sat [m s⁻¹] (7e-6) controlling infiltration and drainage."},
    "ice_impedance_omega": {"ja": "凍土氷含有率による透水阻害指数 Ω [-]（6.0）。永久凍土の浸透抑制を表現。", "en": "Frozen-soil hydraulic impedance exponent Ω [-] (6.0) reducing drainage in permafrost."},
    "wc_max_per_lai": {"ja": "単位 LAI あたりの樹冠遮断貯留容量 [kg m⁻² LAI⁻¹]（0.10 mm/LAI）。", "en": "Canopy rainfall interception storage capacity per unit LAI [kg m⁻² LAI⁻¹] (0.10)."},
    "alpha_intercept_liq": {"ja": "降水が樹冠に遮断される効率係数 [-]（0.45；CLM5 Eq. 7.4）。", "en": "Canopy rainfall interception efficiency factor [-] (0.45; CLM5 Eq. 7.4)."},
    "f_wet_max": {"ja": "樹冠濡れ面積率の上限 [-]（0.25；CLM5 樹冠遮断蒸発）。", "en": "Maximum wetted canopy fraction [-] (0.25; CLM5 canopy interception evaporation)."},
    "dsl_dmax_mm": {"ja": "乾燥表土層 (DSL) の最大厚 [mm]（15.0 mm）。裸地蒸発の乾燥抵抗を制御。", "en": "Maximum dry surface layer (DSL) thickness [mm] (15.0 mm) controlling bare-soil evaporation resistance."},
    "land_eb_iterations": {"ja": "3 源（陽葉・陰葉・地表）連成エネルギー収支の陰的反復回数 [-]（既定 3）。", "en": "Number of coupled implicit iterations [-] for the 3-source sunlit/shaded/ground energy balance (3)."},
    "rho_snowpack": {"ja": "積雪の代表かさ密度 [kg m⁻³]（250.0）。積雪深と遮蔽率の換算に使用。", "en": "Bulk density of terrestrial snowpack [kg m⁻³] (250.0)."},
    "swe_glacier_max": {"ja": "陸面積雪水当量 (SWE) の上限キャップ [kg m⁻²]（1000.0）。超過分は氷河流出または氷床 SMB へ送る。", "en": "Maximum land snow water equivalent (SWE) cap [kg m⁻²] (1000.0); excess feeds glacier runoff or ice-sheet SMB."},
    "tau_snow_age": {"ja": "積雪アルベド経年低下（エージング）の時定数 [s]（1×10⁶ s ≈ 11.6 日）。", "en": "Snow albedo aging relaxation timescale [s] (1e6 s ≈ 11.6 days)."},
    "alb_snow_vis_new": {"ja": "清浄新雪の可視域アルベド [-]（0.95; SNICAR）。", "en": "Clean fresh snow visible-band albedo [-] (0.95; SNICAR)."},
    "alb_snow_nir_new": {"ja": "清浄新雪の近赤外域アルベド [-]（0.73; SNICAR）。", "en": "Clean fresh snow near-infrared albedo [-] (0.73; SNICAR)."},
    "alb_snow_vis_old": {"ja": "経年雪・融雪期雪の可視域アルベド下限 [-]（0.74）。", "en": "Aged/melting snow visible-band albedo floor [-] (0.74)."},
    "alb_snow_nir_old": {"ja": "経年雪の近赤外域アルベド下限 [-]（0.48）。", "en": "Aged snow near-infrared albedo floor [-] (0.48)."},
    "emissivity_land": {"ja": "陸面・植生・積雪の熱赤外射出率 ε_land [-]（0.98）。", "en": "Longwave thermal emissivity of land surfaces [-] (0.98)."},
    "emissivity_ocean": {"ja": "開水面の熱赤外射出率 ε_ocn [-]（0.985）。", "en": "Longwave thermal emissivity of open ocean [-] (0.985)."},
    "mc_seaice_crit": {"ja": "海氷被覆率が 1.0 へ達する Hibler (1979) 線形限界海氷質量 [kg m⁻²]（460.0 ≈ 氷厚 0.50 m）。", "en": "Hibler (1979) linear demarcation sea-ice mass [kg m⁻²] (460.0 ≈ 0.50 m) for 100% ice cover."},
    "alb_seaice_vis": {"ja": "融解期裸海氷の可視域アルベド [-]（0.78）。", "en": "Bare melting sea-ice visible-band albedo [-] (0.78)."},
    "alb_seaice_nir": {"ja": "融解期裸海氷の近赤外域アルベド [-]（0.43）。", "en": "Bare melting sea-ice near-infrared albedo [-] (0.43)."},
    "alb_seaice_cold_vis": {"ja": "低温凍結裸海氷の可視域アルベド [-]（0.86; Ebert & Curry, 1993）。", "en": "Cold dry frozen bare sea-ice visible-band albedo [-] (0.86; Ebert & Curry, 1993)."},
    "alb_seaice_cold_nir": {"ja": "低温凍結裸海氷の近赤外域アルベド [-]（0.60; Ebert & Curry, 1993）。", "en": "Cold dry frozen bare sea-ice near-infrared albedo [-] (0.60; Ebert & Curry, 1993)."},
    "snicar_bc_abs_m2kg": {"ja": "SNICAR 積雪・海氷表層の黒色炭素（BC）可視暗化吸収係数 [m² kg⁻¹]（既定 2.0×10⁵；半飽和質量 5×10⁻⁶ kg m⁻² ≈ 1000 ng g⁻¹）。増加で積雪アルベド低下と高緯度温暖化が強まる（Flanner et al., 2007）。", "en": "SNICAR snow/sea-ice black carbon (BC) visible darkening coefficient [m² kg⁻¹] (default 2.0e5; half-saturation load 5e-6 kg m⁻² ≈ 1000 ng g⁻¹). Increasing strengthens snow darkening and polar warming (Flanner et al., 2007)."},
    "snicar_dust_abs_m2kg": {"ja": "SNICAR 積雪・海氷表層の鉱物ダスト可視暗化吸収係数 [m² kg⁻¹]（既定 200；半飽和質量 5×10⁻³ kg m⁻² ≈ 1000 ppmw）。増加でダスト沈着域の積雪アルベドが低下する（Flanner et al., 2007）。", "en": "SNICAR snow/sea-ice mineral dust visible darkening coefficient [m² kg⁻¹] (default 200.0; half-saturation load 5e-3 kg m⁻² ≈ 1000 ppmw). Increasing strengthens dust-induced snow darkening (Flanner et al., 2007)."},

    # =========================================================================
    # [biosphere] (41)
    # =========================================================================
    "theta_nrh": {"ja": "非直角双曲線光合成曲線の曲率パラメータ θ [-]（0.85）。Rubisco 律速と電子伝達律速の滑らかな遷移を表す。", "en": "Non-rectangular hyperbola curvature θ [-] (0.85) blending Rubisco- and electron-transport-limited photosynthesis."},
    "cost_c_smith": {"ja": "Smith et al. (2019) 電子伝達維持コスト係数 c* [-]（0.05336251）。最適 Jmax:Vcmax 比を決定。", "en": "Smith et al. (2019) unit electron-transport maintenance cost c* [-] (0.05336251)."},
    "phi_psii_ref_c3": {"ja": "C₃ 光合成の基準群落スケール光化学系 II 量子収率 φ₀ [-]（0.185）。", "en": "Reference canopy-scale C₃ photosystem-II quantum yield φ₀ [-] (0.185)."},
    "beta_c3": {"ja": "C₃ 植物の蒸散コスト対カルボキシル化コスト比 β_C3 [-]（146.0）。最適気孔比 χ を決定。", "en": "C₃ ratio of transpiration-to-carboxylation unit costs β_C3 [-] (146.0) setting optimal χ = ci/ca."},
    "beta_c4": {"ja": "C₄ 植物のコスト比 β_C4 [-]（166.0）。C₄ の高い水利用効率を支配。", "en": "C₄ cost ratio β_C4 [-] (166.0) governing higher C₄ water-use efficiency."},
    "gamma_star25_c3": {"ja": "25 °C における C₃ 光呼吸 CO₂ 補償点 Γ*₂₅ [Pa]（4.332 Pa）。", "en": "C₃ photorespiratory CO₂ compensation point at 25 °C Γ*₂₅ [Pa] (4.332 Pa)."},
    "kc25_c3": {"ja": "25 °C における C₃ Rubisco の CO₂ ミカエリス定数 K_c25 [Pa]（41.03 Pa）。", "en": "C₃ Rubisco Michaelis–Menten constant for CO₂ at 25 °C K_c25 [Pa] (41.03 Pa)."},
    "ko25_c3": {"ja": "25 °C における C₃ Rubisco の O₂ 競合阻害定数 K_o25 [Pa]（28210 Pa）。", "en": "C₃ Rubisco Michaelis–Menten constant for O₂ at 25 °C K_o25 [Pa] (28210 Pa)."},
    "dha_gamma": {"ja": "Γ* のアレニウス活性化エネルギー ΔH_a [J mol⁻¹]（37830）。", "en": "Arrhenius activation energy ΔH_a [J mol⁻¹] for Γ* (37830)."},
    "dha_kc_c3": {"ja": "C₃ K_c の活性化エネルギー [J mol⁻¹]（79430）。", "en": "Arrhenius activation energy [J mol⁻¹] for C₃ K_c (79430)."},
    "dha_ko_c3": {"ja": "C₃ K_o の活性化エネルギー [J mol⁻¹]（36380）。", "en": "Arrhenius activation energy [J mol⁻¹] for C₃ K_o (36380)."},
    "gamma_star25_c4": {"ja": "25 °C における C₄ 維管束鞘内の CO₂ 補償点 [Pa]（2.6 Pa）。", "en": "C₄ bundle-sheath CO₂ compensation point at 25 °C [Pa] (2.6 Pa)."},
    "kp25_umol_c4": {"ja": "25 °C における C₄ PEP カルボキシラーゼのミカエリス定数 K_p25 [Pa]（60.5）。", "en": "C₄ PEP carboxylase Michaelis constant at 25 °C K_p25 (60.5)."},
    "dha_kp_c4": {"ja": "C₄ K_p の活性化エネルギー [J mol⁻¹]（27200）。", "en": "Arrhenius activation energy [J mol⁻¹] for C₄ K_p (27200)."},
    "kc25_c4": {"ja": "25 °C における C₄ Rubisco K_c25 [Pa]（121.0）。", "en": "C₄ Rubisco K_c25 at 25 °C [Pa] (121.0)."},
    "dha_kc_c4": {"ja": "C₄ K_c の活性化エネルギー [J mol⁻¹]（64200）。", "en": "Arrhenius activation energy [J mol⁻¹] for C₄ K_c (64200)."},
    "ko25_c4": {"ja": "25 °C における C₄ Rubisco K_o25 [Pa]（29200）。", "en": "C₄ Rubisco K_o25 at 25 °C [Pa] (29200)."},
    "dha_ko_c4": {"ja": "C₄ K_o の活性化エネルギー [J mol⁻¹]（10500）。", "en": "Arrhenius activation energy [J mol⁻¹] for C₄ K_o (10500)."},
    "phi_leak_c4": {"ja": "C₄ 維管束鞘からの CO₂ 漏出率 φ_leak [-]（0.20）。", "en": "Fraction [-] of CO₂ leaking back from C₄ bundle-sheath cells (0.20)."},
    "gbs_c4": {"ja": "C₄ 維管束鞘の CO₂ コンダクタンス g_bs [mol m⁻² s⁻¹]（0.003）。", "en": "C₄ bundle-sheath CO₂ conductance g_bs [mol m⁻² s⁻¹] (0.003)."},
    "ha_vcmax": {"ja": "最大カルボキシル化速度 V_cmax の活性化エネルギー [J mol⁻¹]（71513）。", "en": "Activation energy [J mol⁻¹] for Rubisco capacity V_cmax (71513)."},
    "ha_jmax": {"ja": "最大電子伝達速度 J_max の活性化エネルギー [J mol⁻¹]（40710）。", "en": "Activation energy [J mol⁻¹] for electron transport capacity J_max (40710)."},
    "ha_vpmax": {"ja": "C₄ PEP カルボキシラーゼ最大速度 V_pmax の活性化エネルギー [J mol⁻¹]（55000）。", "en": "Activation energy [J mol⁻¹] for C₄ PEP carboxylase capacity V_pmax (55000)."},
    "hd_enzyme": {"ja": "高温での光合成酵素失活エネルギー H_d [J mol⁻¹]（200000）。熱ストレス上限を規定。", "en": "High-temperature enzyme deactivation energy H_d [J mol⁻¹] (200000)."},
    "b_resp_ren": {"ja": "Ren et al. 普遍的葉暗呼吸比 R_d25 / V_cmax25 [-]（0.018）。", "en": "Universal leaf dark respiration ratio R_d25 / V_cmax25 [-] (0.018)."},
    "leaf_scat_vis": {"ja": "個葉の可視域 (PAR) 散乱係数 ω_vis [-]（0.15）。樹冠 2 ストリームアルベドに使用。", "en": "Single-leaf visible (PAR) scattering coefficient ω_vis [-] (0.15)."},
    "leaf_scat_nir": {"ja": "短波第2帯 (0.7–5.0 μm) 全体での個葉＋枝幹の近赤外・短波赤外散乱係数 ω_nir [-]（0.66）。樹冠アルベドの観測整合と砂漠–植生コントラストを規定。", "en": "Flux-weighted leaf and stem SW2 (0.7–5.0 μm) near-IR/SWIR scattering coefficient ω_nir [-] (0.66)."},
    "kd_prime_par": {"ja": "散乱を考慮した散乱光 PAR の樹冠消散係数 k'_d [-]（0.719）。", "en": "Diffuse PAR canopy extinction coefficient k'_d [-] including leaf scattering (0.719)."},
    "rho_cd_par": {"ja": "厚い樹冠での散乱光 PAR 反射率 ρ_cd [-]（0.036）。", "en": "Deep-canopy diffuse PAR reflectance ρ_cd [-] (0.036)."},
    "z_foliage_cost": {
        "ja": "単位 LAI 建設・維持コスト z [mol C m⁻² yr⁻¹]（3.60）。Lambert-W₀ 解による最適 LAI の上限を決定。",
        "en": "Unit foliage carbon construction/maintenance cost z [mol C m⁻² yr⁻¹] (3.60) setting optimal LAI.",
    },
    "k_beer_lai": {"ja": "Beer–Lambert 法則の標準樹冠光消散係数 k [-]（0.50、球面葉群分布）。", "en": "Beer–Lambert canopy light extinction coefficient k [-] (0.50, spherical leaf angle)."},
    "sigma_zhou": {"ja": "Zhou et al. 最適 LAI における水制限指数 σ [-]（既定 1.0）。", "en": "Zhou et al. moisture-limitation scaling factor σ [-] (default 1.0) in optimal LAI allocation."},
    "alpha_ema_acclim": {
        "ja": "光合成順化（Vcmax25/Jmax25 最適再調整）の日次 EMA 係数 [-]（0.067 ≈ 15 日時定数）。",
        "en": "Daily EMA acclimation rate [-] for photosynthetic enzyme adjustment (0.067 ≈ 15-day memory).",
    },
    "evg_cost_ratio_base": {"ja": "温暖気候での常緑葉対落葉葉の相対建設コスト比 [-]（1.42）。", "en": "Warm-climate evergreen-to-deciduous leaf construction cost ratio [-] (1.42)."},
    "evg_cost_ratio_cold": {"ja": "寒冷気候での針葉樹（常緑）コスト優位係数 [-]（0.25）。北方針葉樹林の自律出現に寄与。", "en": "Cold-climate evergreen needleleaf cost advantage factor [-] (0.25) enabling emergent boreal forests."},
    "evg_cold_eff_penalty": {"ja": "低温下での常緑葉光合成効率ペナルティ係数 [-]（0.116）。", "en": "Cold-season photosynthetic efficiency penalty [-] for evergreen foliage (0.116)."},
    "leaf_aging_b_yr": {"ja": "葉齢進行に伴う光合成能力低下スケール [yr]（15.0）。", "en": "Leaf-aging photosynthetic decline timescale [yr] (15.0)."},
    "decid_flush_days": {"ja": "落葉樹が春に展葉・展開完了するまでの日数 [日]（27.0 日）。", "en": "Spring leaf-flush duration [days] for deciduous phenology (27.0 days)."},
    "evg_offseason_resp25": {"ja": "非成長期（冬・乾季）における常緑葉の維持呼吸コスト基準値 [mol C m⁻² yr⁻¹]（13.8）。", "en": "Off-season baseline maintenance respiration cost [mol C m⁻² yr⁻¹] for evergreen foliage (13.8)."},
    "evg_frost_crit_k": {"ja": "常緑樹が深刻な凍害コストを受ける臨界最低気温 [K]（234.15 K = -39 °C）。シベリア落葉針葉樹帯の境界。", "en": "Critical extreme-frost threshold [K] (234.15 K = -39 °C) favoring cold-deciduous taiga over evergreens."},
    "evg_frost_cost": {"ja": "極寒凍害ペナルティの強度係数 [mol C m⁻² yr⁻¹]（8.5）。", "en": "Strength coefficient [mol C m⁻² yr⁻¹] of extreme-frost damage cost on evergreen foliage (8.5)."},

    # =========================================================================
    # [ocean_ekman] (18)
    # =========================================================================
    "h_thermocline": {"ja": "1.5層浅水海洋の基準躍層厚 H_th [m]（200.0 m）。傾圧ロスビー波速 c = √(g'H) を決定。", "en": "Reference thermocline thickness H_th [m] (200.0 m) for 1.5-layer shallow-water ocean mode."},
    "r_ekman_damp_days": {"ja": "エクマン流速のレイリー摩擦減衰時定数 [日]（2.0 日）。赤道発散防止に必須。", "en": "Rayleigh friction damping timescale [days] (2.0 days) regulating equatorial Ekman velocity."},
    "kappa_ocn_horiz": {"ja": "1.5層海洋の水平渦拡散係数 κ_h [m² s⁻¹]（2000.0）。", "en": "Horizontal eddy diffusivity κ_h [m² s⁻¹] (2000.0) in the 1.5-layer ocean."},
    "kappa_ocn_vert": {"ja": "1.5層海洋の鉛直湧昇・混合拡散係数 κ_v [m² s⁻¹]（2×10⁻⁵）。", "en": "Vertical diffusivity κ_v [m² s⁻¹] (2e-5) in the 1.5-layer ocean."},
    "g_prime_ocn": {"ja": "1.5層浅水海洋の還元重力 g' [m s⁻²]（0.03）。エルニーニョ型赤道波の位相速度を決定。", "en": "Reduced gravity g' [m s⁻²] (0.03) governing baroclinic Kelvin/Rossby wave speeds."},
    "tau_sw_drag_days": {"ja": "1.5層浅水海洋の地衡流運動量減衰時定数 [日]（180.0 日）。", "en": "Linear drag timescale [days] (180.0 days) damping geostrophic currents in 1.5-layer ocean."},
    "enable_shallow_water_ocn": {"ja": "1.5層エクマン海洋で浅水波動力学（傾圧ロスビー・ケルビン波）を有効化する。", "en": "Enable 1.5-layer shallow-water baroclinic wave dynamics in 'ekman_sw' ocean mode."},
    "kappa_gm": {"ja": "3D OGCM の Gent–McWilliams (1990) 等密度面平坦化渦輸送係数 κ_GM [m² s⁻¹]（既定 500）。", "en": "Gent–McWilliams (1990) isopycnal thickness diffusivity κ_GM [m² s⁻¹] (default 500) in 3D OGCM."},
    "kappa_redi_horiz": {"ja": "3D OGCM の Redi (1982) 等密度面トレーサ拡散係数 κ_Redi [m² s⁻¹]（既定 900）。", "en": "Redi (1982) along-isopycnal tracer diffusivity κ_Redi [m² s⁻¹] (default 900) in 3D OGCM."},
    "enable_full_redi": {"ja": "完全な等密度面回転拡散テンソル (Redi) を有効化する（false で水平拡散近似）。", "en": "Enable full rotated isopycnal Redi diffusion tensor in 3D OGCM (false = horizontal fallback)."},
    "kpp_ri_crit": {"ja": "KPP 海洋境界層深さ (MLD) を決める臨界バルクリチャードソン数 Ri_c [-]（既定 0.30）。", "en": "Critical bulk Richardson number Ri_c [-] (0.30) determining KPP ocean mixed-layer depth."},
    "kpp_cs_nonlocal": {"ja": "KPP 不安定成層時の非局所対流輸送係数 c_s [-]（6.33; Large et al., 1994）。", "en": "KPP convective non-local transport coefficient c_s [-] (6.33; Large et al., 1994)."},
    "shear_nu_0": {"ja": "海洋内部シアー不安定混合の最大拡散係数 ν₀ [m² s⁻¹]（5×10⁻³）。赤道潜流下の混合を表現。", "en": "Maximum interior shear-instability diffusivity ν₀ [m² s⁻¹] (5e-3) beneath equatorial currents."},
    "kpp_pp_tail_nu0": {"ja": "海洋内部シアー混合に付加する Pacanowski & Philander (1981) テール拡散係数 ν_PP [m² s⁻¹]（既定 0.0 = 純粋な Large et al., 1994 KPP）。", "en": "Pacanowski & Philander (1981) interior shear tail diffusivity ν_PP [m² s⁻¹] (default 0.0 = pure Large et al., 1994 KPP)."},
    "tidal_e0_wm2": {"ja": "深海内部潮汐エネルギー散逸基準フラックス E₀ [W m⁻²]（8×10⁻³）。", "en": "Abyssal internal tidal energy dissipation flux scale E₀ [W m⁻²] (8e-3)."},
    "sw_pen_zeta2_m": {"ja": "海洋表層への短波透過 e-folding 深さ ζ₂ [m]（既定 23.0 m、Jerlov Type I 清浄海水）。", "en": "Shortwave solar penetration e-folding depth ζ₂ [m] (23.0 m, Jerlov Type I water)."},
    "kappa_v_bg": {"ja": "海洋上部〜中層の背景鉛直拡散係数 κ_v,bg [m² s⁻¹]（1.5×10⁻⁵）。", "en": "Background interior diapycnal diffusivity κ_v,bg [m² s⁻¹] (1.5e-5)."},
    "kappa_v_abyss": {"ja": "深海（>2000 m）の背景鉛直拡散係数 κ_v,abyss [m² s⁻¹]（3×10⁻⁵）。", "en": "Abyssal background diapycnal diffusivity κ_v,abyss [m² s⁻¹] (3e-5)."},
    "seaice_h_ridge_m": {"ja": "海氷圧縮時の氷丘（リジング）代表厚 [m]（3.0 m）。", "en": "Characteristic ridged sea-ice thickness [m] (3.0 m) limiting compressive ice piling."},

    # =========================================================================
    # [orography] (3)
    # =========================================================================
    "hn_crit": {"ja": "Lott & Miller (1997) 山岳ブロッキング（迂回流）が開始する臨界無次元山岳高度 H_nc [-]（0.50）。", "en": "Critical non-dimensional mountain height H_nc [-] (0.50) triggering Lott–Miller low-level blocking."},
    "cd_block": {"ja": "サブグリッド山岳低層ブロッキングの抗力係数 C_d [-]（1.0）。", "en": "Low-level subgrid orographic blocking drag coefficient C_d [-] (1.0)."},
    "g_wave": {"ja": "山岳重力波（山岳波）発生振幅係数 G [-]（0.80）。ジェット気流と極渦強度を調整。", "en": "Orographic gravity-wave launch amplitude factor G [-] (0.80)."},

    # =========================================================================
    # [gravity_wave] (11)
    # =========================================================================
    "ngwd_front_thresh": {"ja": "前線起源非地形性重力波を発射する前線生成関数閾値 [K² m⁻² s⁻¹]（1.25×10⁻¹⁵）。", "en": "Frontogenesis threshold [K² m⁻² s⁻¹] (1.25e-15) triggering frontal non-orographic GWD."},
    "ngwd_front_launch_hpa": {"ja": "前線重力波の発射高度気圧面 [hPa]（600 hPa）。", "en": "Launch pressure level [hPa] (600 hPa) for frontal non-orographic gravity waves."},
    "ngwd_front_tau0": {"ja": "前線重力波の基準運動量フラックス τ₀ [Pa]（1.5×10⁻³）。", "en": "Reference momentum flux τ₀ [Pa] (1.5e-3) for frontal gravity waves."},
    "ngwd_front_cw": {"ja": "前線重力波スペクトルの代表位相速度幅 c_w [m s⁻¹]（30.0）。", "en": "Characteristic phase-speed spectral width c_w [m s⁻¹] (30.0) for frontal GWD."},
    "ngwd_front_eff": {"ja": "前線重力波の砕波運動量付与効率 [-]（0.28）。", "en": "Efficiency factor [-] (0.28) scaling frontal GWD momentum deposition."},
    "ngwd_conv_tau0": {"ja": "対流起源重力波の基準運動量フラックス τ₀ [Pa]（2.0×10⁻³）。赤道 QBO 駆動に重要。", "en": "Reference momentum flux τ₀ [Pa] (2e-3) for convective gravity waves driving tropical QBO."},
    "ngwd_conv_qref": {"ja": "対流重力波強度を規格化する基準非断熱加熱率 Q_ref [K s⁻¹]（2×10⁻⁴）。", "en": "Reference convective heating scale Q_ref [K s⁻¹] (2e-4) normalizing convective GWD."},
    "ngwd_conv_eff": {"ja": "対流重力波の砕波運動量付与効率 [-]（0.25）。", "en": "Efficiency factor [-] (0.25) scaling convective GWD momentum deposition."},
    "ngwd_wavelength_m": {"ja": "非地形性重力波の代表水平波長 λ_h [m]（200 km）。", "en": "Representative horizontal wavelength λ_h [m] (200 km) of non-orographic gravity waves."},
    "ngwd_cmax": {"ja": "非地形性重力波スペクトルの最大位相速度 [m s⁻¹]（100.0）。", "en": "Maximum phase speed [m s⁻¹] (100.0) in the non-orographic GWD spectrum."},
    "ngwd_tend_max": {"ja": "成層圏上部での数値安定性用 GWD 風速変化率上限 [m s⁻²]（1.157×10⁻³ ≈ 100 m/s/day）。", "en": "Upper bound on GWD wind tendency [m s⁻²] (1.157e-3 ≈ 100 m s⁻¹ day⁻¹) for numerical stability."},

    # =========================================================================
    # [icesheet_physics] (5)
    # =========================================================================
    "rho_ice": {"ja": "大陸氷床氷の密度 ρ_ice [kg m⁻³]（917.0）。駆動応力とアイソスタシー比に使用。", "en": "Continental ice-sheet density ρ_ice [kg m⁻³] (917.0)."},
    "rho_mantle": {"ja": "上部マントル密度 ρ_m [kg m⁻³]（3300.0）。平衡沈降比 ρ_ice/ρ_m ≈ 0.278 を決定。", "en": "Upper mantle density ρ_m [kg m⁻³] (3300.0) setting equilibrium isostatic ratio ρ_ice/ρ_m."},
    "a_glen_per_year": {"ja": "Glen 流動則 (n=3) の氷軟化係数 A [Pa⁻³ yr⁻¹]（1×10⁻¹⁶）。大きいほど氷床が速く薄く広がる。", "en": "Glen flow-law (n=3) rate factor A [Pa⁻³ yr⁻¹] (1e-16) controlling ice-sheet fluidity."},
    "h_ice_threshold_m": {"ja": "陸地と氷床セルのマスク切替を行う臨界氷厚 [m]（5.0 m）。", "en": "Ice thickness threshold [m] (5.0 m) triggering dynamic Land <-> IceSheet mask transitions."},
    "h_ice_max_m": {"ja": "氷床厚の数値的上限キャップ [m]（6000.0 m）。", "en": "Numerical upper cap on continental ice-sheet thickness [m] (6000.0 m)."},

    # =========================================================================
    # [dust] (13)
    # =========================================================================
    "dust_vai_mbl_thr": {"ja": "鉱物ダスト放出が完全に抑制される植生面積指数 (LAI+SAI) 上限閾値 [-]（0.3）。", "en": "Leaf+stem area index threshold [-] (0.3) above which mineral dust mobilization stops."},
    "dust_clay_frac": {"ja": "汎用ローム土壌に仮定する粘土質量分率 [-]（0.20）。砂粒塩跳躍から細粒ダスト放出効率を決定。", "en": "Universal loam clay mass fraction [-] (0.20) scaling sandblasting dust emission efficiency."},
    "v_settle_dust_fine": {"ja": "細粒鉱物ダスト (0.1–2.5 µm) の重力落下速度 [m s⁻¹]（5×10⁻⁴）。長距離輸送寿命を決定。", "en": "Gravitational settling velocity [m s⁻¹] (5e-4) for fine mineral dust (0.1–2.5 µm)."},
    "v_settle_dust_coarse": {"ja": "粗粒鉱物ダスト (2.5–10 µm) の重力落下速度 [m s⁻¹]（8×10⁻³）。発生源近傍での急速沈着を制御。", "en": "Gravitational settling velocity [m s⁻¹] (8e-3) for coarse mineral dust (2.5–10 µm)."},
    "alpha_wet_scav_fine": {"ja": "細粒ダストの降水湿性除去係数 [m² kg⁻¹]（0.40）。", "en": "Precipitation wet-scavenging coefficient [m² kg⁻¹] (0.40) for fine mineral dust."},
    "alpha_wet_scav_coarse": {"ja": "粗粒ダストの降水衝突洗浄係数 [m² kg⁻¹]（0.65）。", "en": "Precipitation impaction wet-scavenging coefficient [m² kg⁻¹] (0.65) for coarse dust."},
    "dust_k_ext_sw1_fine": {"ja": "細粒ダストの可視域 (SW1) 質量消散効率 [m² kg⁻¹]（1100.0）。", "en": "Visible (SW1) mass extinction efficiency [m² kg⁻¹] (1100.0) for fine mineral dust."},
    "dust_k_ext_sw1_coarse": {"ja": "粗粒ダストの可視域 (SW1) 質量消散効率 [m² kg⁻¹]（450.0）。", "en": "Visible (SW1) mass extinction efficiency [m² kg⁻¹] (450.0) for coarse mineral dust."},
    "dust_k_ext_sw2": {"ja": "鉱物ダストの近赤外域 (SW2) 質量消散効率 [m² kg⁻¹]（400.0）。", "en": "Near-infrared (SW2) mass extinction efficiency [m² kg⁻¹] (400.0) for mineral dust."},
    "dust_ssa_sw1": {"ja": "鉱物ダストの可視域 (SW1) 単一散乱アルベド [-]（0.92）。小さいほど日射吸収・大気加熱が増加。", "en": "Visible (SW1) single-scattering albedo [-] (0.92) of mineral dust (lower = stronger SW absorption)."},
    "dust_ssa_sw2": {"ja": "鉱物ダストの近赤外域 (SW2) 単一散乱アルベド [-]（0.95）。", "en": "Near-infrared (SW2) single-scattering albedo [-] (0.95) of mineral dust."},
    "dust_k_abs_lw1": {"ja": "鉱物ダストの長波非窓領域 (LW1) 質量吸収効率 [m² kg⁻¹]（100.0）。", "en": "Non-window longwave (LW1) mass absorption efficiency [m² kg⁻¹] (100.0) for mineral dust."},
    "dust_k_abs_lw2": {"ja": "鉱物ダストの大気窓領域 (LW2) 質量吸収効率 [m² kg⁻¹]（150.0）。", "en": "Atmospheric-window longwave (LW2) mass absorption efficiency [m² kg⁻¹] (150.0) for dust."},

    # =========================================================================
    # [aerosols] (10)
    # =========================================================================
    "seasalt_c0": {"ja": "砕波海塩エアロゾル放出フラックス基準係数 [kg m⁻² s⁻¹ (m s⁻¹)⁻³·⁴¹]（1.9×10⁻¹³）。", "en": "Sea-spray salt mass flux prefactor [kg m⁻² s⁻¹ (m s⁻¹)^-3.41] (1.9e-13)."},
    "dms_to_so4_yield": {"ja": "海洋 DMS 酸化から非海塩硫酸塩 (nss-SO₄) への有効モル変換収率 [-]（既定 0.42; Kloster et al., 2006; Fung et al., 2022）。", "en": "Effective molar conversion yield [-] (default 0.42) from marine DMS oxidation to nss-sulfate aerosol (Kloster et al., 2006; Fung et al., 2022)."},
    "mee_ss_550": {"ja": "乾燥海塩エアロゾルの 550 nm 質量消散効率 [m² kg⁻¹]（1350.0）。", "en": "Dry 550 nm mass extinction efficiency [m² kg⁻¹] (1350.0) for sea-salt aerosol."},
    "mee_so4_550": {"ja": "乾燥硫酸塩エアロゾルの 550 nm 質量消散効率 [m² kg⁻¹]（3800.0）。", "en": "Dry 550 nm mass extinction efficiency [m² kg⁻¹] (3800.0) for sulfate aerosol."},
    "mee_bc_550": {"ja": "黒色炭素 (BC) エアロゾルの 550 nm 質量消散効率 [m² kg⁻¹]（10000.0）。", "en": "550 nm mass extinction efficiency [m² kg⁻¹] (10000.0) for black carbon aerosol."},
    "mee_oc_550": {"ja": "乾燥有機炭素 (OC / SOA) の 550 nm 質量消散効率 [m² kg⁻¹]（3200.0）。", "en": "Dry 550 nm mass extinction efficiency [m² kg⁻¹] (3200.0) for organic carbon and SOA."},
    "seasalt_wet_scav": {"ja": "海塩エアロゾルの雲下降水洗浄係数 [m² kg⁻¹]（0.80）。", "en": "Wet scavenging coefficient [m² kg⁻¹] (0.80) for sea-salt aerosol."},
    "so4_wet_scav": {"ja": "硫酸塩エアロゾルの吸湿性降水除去係数 [m² kg⁻¹]（0.22）。", "en": "Precipitation wet scavenging coefficient [m² kg⁻¹] (0.22) for sulfate aerosol."},
    "bc_wet_scav": {"ja": "黒色炭素 (BC) エアロゾルの湿性沈着係数 [m² kg⁻¹]（0.30）。", "en": "Wet scavenging coefficient [m² kg⁻¹] (0.30) for black carbon aerosol."},
    "oc_wet_scav": {"ja": "有機炭素 (OC) エアロゾルの湿性沈着係数 [m² kg⁻¹]（0.50）。", "en": "Wet scavenging coefficient [m² kg⁻¹] (0.50) for organic carbon aerosol."},

    # =========================================================================
    # [land_carbon] (8)
    # =========================================================================
    "tau_leaf_yr": {"ja": "葉炭素プールの平均代謝回転時定数 τ_leaf [yr]（1.5 年）。", "en": "Mean turnover timescale τ_leaf [yr] (1.5) of the terrestrial foliar carbon pool."},
    "tau_root_yr": {"ja": "細根炭素プールの平均代謝回転時定数 τ_root [yr]（2.0 年）。", "en": "Mean turnover timescale τ_root [yr] (2.0) of the fine-root carbon pool."},
    "tau_wood_yr": {"ja": "木部・粗根炭素プールの平均代謝回転時定数 τ_wood [yr]（40.0 年）。", "en": "Mean turnover timescale τ_wood [yr] (40.0) of the woody stem/coarse-root pool."},
    "tau_soil_base_yr": {"ja": "基準温度 25 °C・地表面付近での土壌有機炭素分解時定数 τ_soil [yr]（35.0 年）。", "en": "Baseline surface soil organic carbon turnover timescale τ_soil [yr] (35.0) at 25 °C."},
    "soil_q10": {"ja": "土壌微生物従属栄養呼吸 R_h の温度感度係数 Q₁₀ [-]（2.0）。高いほど温暖化で土壌炭素放出が増加。", "en": "Temperature sensitivity factor Q₁₀ [-] (2.0) for soil heterotrophic respiration R_h."},
    "soil_frozen_suppress": {"ja": "完全凍結永久凍土層における有機物分解抑制倍率 [-]（0.05）。高緯度凍土炭素蓄積を制御。", "en": "Decomposition rate multiplier [-] (0.05) in fully frozen permafrost soil layers."},
    "fire_ignit_eff": {"ja": "SPITFIRE 対地落雷 (CG) あたりの乾燥燃料自然着火効率 [-]（0.205）。", "en": "Natural dry-fuel ignition efficiency [-] (0.205) per cloud-to-ground lightning flash in SPITFIRE."},
    "fire_max_rate_yr": {"ja": "1セル・パッチあたりの年間最大許容燃焼率上限 [yr⁻¹]（0.45）。", "en": "Maximum allowed annual fractional burned-area cap [yr⁻¹] (0.45) per tile."},

    # =========================================================================
    # [ocean_bgc] (9)
    # =========================================================================
    "flexpft_mu_max_d": {"ja": "海洋植物プランクトン群集の基準温度最大潜在成長速度 μ_max [d⁻¹]（1.4）。", "en": "Community potential maximum phytoplankton growth rate μ_max [d⁻¹] (1.4) in FlexPFT."},
    "det_remin_d": {"ja": "沈降有機物デトリタスの基準水温再無機化速度 [d⁻¹]（0.105）。栄養塩鉛直勾配を決定。", "en": "Particulate organic detritus remineralization rate [d⁻¹] (0.105) at T_ref."},
    "det_w_sink_m_d": {"ja": "Martin 曲線沈降速度の下限（基準）値 w_sink,min [m d⁻¹]（8.0）。深海生物炭素ポンプ輸送深度を支配。", "en": "Minimum/reference detritus sinking speed [m d⁻¹] (8.0) in the Martin-curve gravitational sinking law."},
    "rain_ratio_caco3": {"ja": "有光層底 (100 m) における有機炭素輸出に対する炭酸カルシウム CaCO₃ 降雨比 [-]（0.07）。", "en": "CaCO₃-to-POC export rain ratio [-] (0.07) across the 100 m export horizon."},
    "o2_suboxic_mmol": {"ja": "酸素極小層 (OMZ) 脱窒が立ち上がる貧酸素閾値 [mmol O₂ m⁻³]（20.0）。", "en": "Hypoxic oxygen threshold [mmol O₂ m⁻³] (20.0) initiating water-column denitrification."},
    "n2fix_max_mmol_m3_d": {"ja": "高温・低硝酸域における表層海洋窒素固定菌の最大固定速度 [mmol N m⁻³ d⁻¹]（0.012）。", "en": "Maximum warm-oligotrophic marine diazotroph N₂ fixation rate [mmol N m⁻³ d⁻¹] (0.012)."},
    "no3_global_mean": {"ja": "海洋 BGC 初期場における全球平均溶存硝酸塩濃度 [mmol N m⁻³]（30.5）。", "en": "Initial global mean oceanic dissolved nitrate concentration [mmol N m⁻³] (30.5)."},
    "dic_global_mean": {"ja": "海洋 BGC 初期場における体積濃度基準の全球平均溶存無機炭素 (DIC) 濃度 [mmol C m⁻³]（2250.0）。", "en": "Initial global mean oceanic volumetric dissolved inorganic carbon (DIC) [mmol C m⁻³] (2250.0)."},
    "alk_global_mean": {"ja": "海洋 BGC 初期場における体積濃度基準の全球平均全アルカリ度 (Alk) 濃度 [mmol eq m⁻³]（2424.0）。", "en": "Initial global mean oceanic volumetric total alkalinity (Alk) [mmol eq m⁻³] (2424.0)."},

    # =========================================================================
    # [ozone_chemistry] (7)
    # =========================================================================
    "psc_temp_k": {"ja": "極成層圏雲 (PSC) による不均一塩素活性化・オゾンホール破壊の臨界気温 [K]（195.0 K）。", "en": "Critical polar stratospheric cloud (PSC) threshold temperature [K] (195.0 K) for ozone destruction."},
    "trop_bg_prod_s": {"ja": "清浄対流圏における光化学オゾン背景生成率 [VMR s⁻¹]（1.8×10⁻¹⁴）。", "en": "Background clean tropospheric photochemical ozone production scale [VMR s⁻¹] (1.8e-14)."},
    "trop_ho2_sink_s": {"ja": "対流圏における HO₂/HOₓ 系オゾン光化学消失率 [s⁻¹]（1.9×10⁻⁷）。", "en": "Background tropospheric HO₂ photochemical ozone sink rate [s⁻¹] (1.9e-7)."},
    "lnox_o3_prod_eff": {"ja": "自由対流圏における雷起源 LNOₓ 窒素 1 分子あたりの正味オゾン生成効率 [-]（10.0）。", "en": "Net tropospheric ozone production efficiency [-] (10.0 mol O₃ / mol N) per LNOₓ molecule."},
    "fire_o3_prod_eff": {"ja": "森林火災起源 CO/NOₓ/VOC からの炭素 1 モルあたりオゾン生成効率 [-]（0.04）。", "en": "Net tropospheric ozone yield [-] (0.04 mol O₃ / mol C) from wildfire precursor emissions."},
    "vd_o3_ocean": {"ja": "外洋および海氷面における地表面オゾン乾性沈着速度 [m s⁻¹]（0.0005）。", "en": "Surface ozone dry deposition velocity [m s⁻¹] (0.0005) over open ocean and sea ice."},
    "vd_o3_canopy_stom": {"ja": "日中植生気孔における最大オゾン乾性沈着速度スケール [m s⁻¹]（0.0042）。", "en": "Daytime stomatal canopy ozone uptake velocity scale [m s⁻¹] (0.0042)."},

    # =========================================================================
    # [lakes] (6)
    # =========================================================================
    "emiss_lake": {"ja": "動的淡水湖沼および湖氷面の長波射出率 [-]（0.985）。", "en": "Broadband longwave surface emissivity [-] (0.985) for freshwater lakes and lake ice."},
    "z0_lake_open": {"ja": "開水状態の動的湖沼表面の運動量粗度長 z₀m [m]（1×10⁻⁴ m）。", "en": "Aerodynamic momentum roughness length z₀m [m] (1e-4) over open lake water."},
    "z0_lake_ice": {"ja": "凍結湖氷面の運動量粗度長 z₀m [m]（1×10⁻³ m）。", "en": "Aerodynamic momentum roughness length z₀m [m] (1e-3) over frozen lake ice."},
    "h_ml_min_lake": {"ja": "湖沼混合層厚の最小維持下限値 [m]（1.0 m、全水深が十分ある場合）。", "en": "Minimum freshwater lake mixed-layer thickness [m] (1.0 m) when total lake depth permits."},
    "kz_thermocline_lake": {"ja": "湖沼躍層（上層混合層—深層間）の鉛直渦拡散係数 [m² s⁻¹]（2×10⁻⁵）。", "en": "Vertical eddy diffusivity [m² s⁻¹] (2e-5) across the 2-layer lake thermocline."},
    "gamma_w_ice_lake": {"ja": "湖氷下面における氷—湖水間乱流熱伝達速度 [m s⁻¹]（5×10⁻⁵）。", "en": "Under-ice turbulent heat transfer velocity [m s⁻¹] (5e-5) in frozen lakes."},

    # =========================================================================
    # [lightning] (5)
    # =========================================================================
    "lightning_cal_factor": {"ja": "CRM McCaul 型氷粒フラックス発雷頻度の全球校正乗数 [-]（3.6、目標全球平均 ~44 flashes s⁻¹）。", "en": "Global calibration multiplier [-] (3.6) tuning CRM McCaul lightning to ~44 flashes s⁻¹."},
    "lightning_t_charge_k": {"ja": "非誘導あられ着氷荷電層の中央温度 [K]（258.15 K = -15 °C）。", "en": "Center temperature [K] (258.15 K = -15 °C) of the non-inductive graupel-ice charging zone."},
    "lightning_t_sigma_k": {"ja": "混相荷電層の温度ガウス分布半値幅 σ_T [K]（7.0 K）。", "en": "Gaussian temperature half-width σ_T [K] (7.0 K) of the convective charging zone."},
    "lnox_kg_n_per_flash": {"ja": "1 回の発雷あたり生成される窒素酸化物 LNOₓ 質量 [kg N flash⁻¹]（3.5 ≈ 250 mol N/flash）。", "en": "Nitrogen mass produced per lightning flash [kg N flash⁻¹] (3.5 ≈ 250 mol N/flash)."},
    "lnox_local_dep_frac": {"ja": "生成 LNOₓ のうち局地対流性湿性沈着で即時地表へ降下する割合 [-]（0.50）。", "en": "Fraction [-] (0.50) of produced LNOₓ removed locally via convective wet scavenging."},

    # =========================================================================
    # [mesosphere] (5)
    # =========================================================================
    "q_co2_nlte_scale_ks": {"ja": "成層圏界面〜中間圏 (55–85 km) における CO₂ 15 µm NLTE 放射冷却係数 [K s⁻¹]（5×10⁻³）。", "en": "Calibration prefactor [K s⁻¹] (5e-3) for CO₂ 15 µm non-LTE cooling across 55–85 km."},
    "q_uv_o3_hartley_ks": {"ja": "成層圏界面付近のオゾン Hartley 帯太陽紫外加熱スケール係数 [K s⁻¹]（1.3×10⁻⁴）。", "en": "Hartley-band O₃ solar UV heating scale [K s⁻¹] (1.3e-4) near the stratopause."},
    "q_uv_o2_sr_ks": {"ja": "上部中間圏 (80–90 km) における O₂ Schumann–Runge/Ly-α 紫外加熱スケール [K s⁻¹]（4.5×10⁻⁵）。", "en": "Upper-mesospheric (80–90 km) O₂ Schumann–Runge UV heating scale [K s⁻¹] (4.5e-5)."},
    "j_no_phot_max_s": {"ja": "上部中間圏における昼間 NO 光解離および共食い消失率の上限 [s⁻¹]（4.5×10⁻⁶）。", "en": "Maximum sunlit NO photolysis + cannibalistic loss rate [s⁻¹] (4.5e-6) in the mesosphere."},
    "epp_nox_polar_mol_m2s": {"ja": "磁気極域 (>76 km) への高エネルギー粒子降り込み (EPP) NOₓ 生成フラックス [molec m⁻² s⁻¹]（1.2×10¹²）。", "en": "Polar-cap (>76 km) energetic particle precipitation NOₓ source [molec m⁻² s⁻¹] (1.2e12)."},

    # =========================================================================
    # [water_isotopes] (6)
    # =========================================================================
    "k_kin_18o_smooth": {"ja": "滑面海洋蒸発時 (U₁₀ < U_switch) における H₂¹⁸O の速度論的分別係数 [-]（0.0060）。", "en": "Kinetic fractionation factor [-] (0.0060) for H₂¹⁸O during smooth ocean evaporation."},
    "k_kin_hdo": {"ja": "滑面海洋蒸発時における HDO の速度論的分別係数 [-]（0.00528）。", "en": "Kinetic fractionation factor [-] (0.00528) for HDO during smooth ocean evaporation."},
    "u10_rough_switch_ms": {"ja": "海面空気力学状態が滑面から粗面 (波しぶき混合) へ遷移する風速閾値 [m s⁻¹]（7.0）。", "en": "10 m wind-speed threshold [m s⁻¹] (7.0) switching ocean kinetic fractionation from smooth to rough."},
    "k_kin_18o_soil": {"ja": "裸地土壌境界層拡散における H₂¹⁸O 速度論的分別係数 [-]（0.0120）。", "en": "Soil diffusive boundary-layer kinetic fractionation factor [-] (0.0120) for H₂¹⁸O."},
    "diff_ratio_18o": {"ja": "軽水 H₂¹⁶O に対する H₂¹⁸O の空気中分子拡散係数比 D/D' [-]（1.0285）。", "en": "Molecular diffusivity ratio D(H₂¹⁶O)/D(H₂¹⁸O) [-] (1.0285) in air."},
    "diff_ratio_hdo": {"ja": "軽水 H₂¹⁶O に対する HDO の空気中分子拡散係数比 D/D' [-]（1.0251）。", "en": "Molecular diffusivity ratio D(H₂¹⁶O)/D(HDO) [-] (1.0251) in air."},
    "iso_ice_supersat_slope": {"ja": "Jouzel & Merlivat (1984) 氷晶過飽和速度論的分別勾配 [K⁻¹]（0.0042）。", "en": "Jouzel & Merlivat (1984) ice-supersaturation kinetic fractionation slope [K⁻¹] (0.0042)."},
    "iso_rain_reevap_kgm2s": {"ja": "雲底下雨滴再蒸発の参照降水強度 [kg m⁻² s⁻¹]（1.5×10⁻⁴、約 13 mm/日）。", "en": "Reference rain intensity [kg m⁻² s⁻¹] (1.5e-4) for below-cloud raindrop re-evaporation."},
    "cloud_lw_inhomog_ratio": {"ja": "SW 雲光学不均一係数に対する LW 不均一係数の比 [-]（既定 0.94; Shonk & Hogan, 2008）。", "en": "LW-to-SW cloud optical inhomogeneity ratio [-] (default 0.94; Shonk & Hogan, 2008)."},
    "rad_snow_opt_frac": {"ja": "放射計算に含める降水雪質量の有効割合 [-]（0.34）。", "en": "Radiatively active fraction of prognostic precipitating snow mass [-] (0.34)."},
    "rad_re_snow_um": {"ja": "放射計算に用いる雪片の有効半径 [μm]（135.0）。", "en": "Effective radius [μm] (135.0) of radiatively active snow."},
    "kk00_auto_coef_les": {"ja": "50 m LES 基準の KK00 暖かい雨自動変換係数 [-]（既定 1100.0；2M/six_class_2m 用）。", "en": "Baseline 50 m LES KK00 warm-rain autoconversion prefactor [-] (default 1100.0) for two_moment/six_class_2m."},
    "kk00_scale_exp": {"ja": "2M スキームの KK00 解像度スケール指数 [-]（0.784486）。", "en": "Scale-aware KK00 grid-spacing exponent [-] (0.784486) for two_moment microphysics."},
    "kk00_6c_scale_exp": {"ja": "six_class_2m の KK00 解像度スケール指数 [-]（1.36）。", "en": "Scale-aware KK00 grid-spacing exponent [-] (1.36) for six_class_2m microphysics."},
    "kk00_6c_accr_coef": {"ja": "six_class_2m の雲・雨サブグリッド重なり捕捉強化係数 [-]（既定 1.65）。", "en": "Subgrid cloud–rain overlap accretion enhancement coefficient [-] (default 1.65) for six_class_2m."},
    "kk00_6c_accr_exp": {"ja": "six_class_2m の雲・雨重なり捕捉強化スケール指数 [-]（0.65）。", "en": "Grid-spacing exponent [-] (0.65) for six_class_2m accretion overlap enhancement."},
    "kk00_6c_nc_exp_crm": {"ja": "six_class_2m の CRM 解像度（Δx ≥ 1 km）におけるエントレインメント緩衝 KK00 雲粒数濃度指数 [-]（既定 -0.85；Δx ≤ 50 m LES の -1.79 から連続補間; Wood, 2005; Gryspeerdt et al., 2019; Bellouin et al., 2020）。", "en": "Entrainment-buffered KK00 CDNC exponent [-] at CRM spacing (dx >= 1 km, default -0.85; smoothly interpolated from raw LES -1.79 at dx <= 50 m; Wood, 2005; Gryspeerdt et al., 2019; Bellouin et al., 2020)."},
    "liq_disp_kappa": {"ja": "Martin et al. (1994) 雲粒スペクトル分散比 κ = (r_v/r_e)³ [-]（0.72）。", "en": "Martin et al. (1994) cloud droplet spectral dispersion ratio κ = (r_v/r_e)³ [-] (0.72)."},
    "re_liq_min_um": {"ja": "液雲有効半径の下限値 [μm]（6.0）。", "en": "Lower bound on diagnosed liquid cloud effective radius [μm] (6.0)."},
    "re_liq_max_um": {"ja": "液雲有効半径の上限値 [μm]（25.0）。", "en": "Upper bound on diagnosed liquid cloud effective radius [μm] (25.0)."},
    "re_ice_min_um": {"ja": "氷雲有効半径の下限値 [μm]（20.0）。", "en": "Lower bound on diagnosed ice cloud effective radius [μm] (20.0)."},
    "re_ice_max_um": {"ja": "氷雲有効半径の上限値 [μm]（120.0）。", "en": "Upper bound on diagnosed ice cloud effective radius [μm] (120.0)."},
    "inp_min_het_m3": {"ja": "混合相雲における背景不均一氷晶核 (INP) 下限濃度 [m⁻³]（既定 2.0×10³、清浄極域・海洋域の過冷却液水雲を保持; DeMott et al., 2016; McCluskey et al., 2018）。", "en": "Background heterogeneous ice-nucleating particle (INP) floor concentration [m⁻³] (default 2.0e3) in mixed-phase clouds, preserving pristine polar and marine supercooled liquid (DeMott et al., 2016; McCluskey et al., 2018)."},
    "mp6_subgrid_drh_base": {"ja": "6 クラス 2 モーメント微物理における Smith (1990) サブグリッド RH 半幅基準値 [-]（既定 0.077; 層積雲キャップ逆転層のスケール因子とは独立）。", "en": "Base Smith (1990) subgrid RH half-width [-] (default 0.077) in 6-class 2-moment microphysics, decoupled from the stratocumulus inversion grid-scale factor."},
    "mp6_k_wbf_coef": {"ja": "6 クラス 2 モーメント微物理の Wegener–Bergeron–Findeisen (WBF) 氷晶昇華成長係数 [m³ kg⁻¹/³ s⁻¹]（既定 4.2×10⁻⁵; 過飽和度に線形）。", "en": "Linear-in-supersaturation Wegener–Bergeron–Findeisen (WBF) ice diffusional growth coefficient [-] (default 4.2e-5) in 6-class 2-moment microphysics."},
    "mp6_imm_freeze_rate": {"ja": "6 クラス 2 モーメント微物理の Bigg (1953) / DeMott et al. (2010) 不均一浸漬凍結基準速度定数 [s⁻¹]（既定 2.0×10⁻⁶）。", "en": "Base Bigg (1953) / DeMott et al. (2010) heterogeneous immersion freezing rate coefficient [s⁻¹] (default 2.0e-6) in 6-class 2-moment microphysics."},
    "mp6_imm_freeze_slope": {"ja": "6 クラス 2 モーメント微物理の Bigg (1953) / DeMott et al. (2010) 浸漬凍結指数過冷却傾き [K⁻¹]（既定 0.34）。", "en": "Exponential supercooling slope [K⁻¹] (default 0.34) for Bigg (1953) / DeMott et al. (2010) heterogeneous immersion freezing in 6-class 2-moment microphysics."},
    "cool_skin_max_k": {"ja": "海面分子クールスキン温度低下量の上限 [K]（0.60）。", "en": "Maximum ocean molecular cool-skin temperature depression [K] (0.60)."},
    "gm_slope_max": {"ja": "Gent–McWilliams 等密度面傾斜の上限キャップ [-]（0.01）。", "en": "Danabasoglu & McWilliams (1995) maximum isopycnal slope cap [-] (0.01)."},
    "gm_slope_taper_c": {"ja": "Danabasoglu & McWilliams (1995, Eq. A.7) / Griffies (2004, Eq. 16.51) の Redi/GM 中立面傾斜テーパー遷移中心 S_c [-]（既定 0.004）。", "en": "Danabasoglu & McWilliams (1995, Eq. A.7) / Griffies (2004, Eq. 16.51) neutral-slope taper cutoff S_c [-] for Redi/GM (default 0.004)."},
    "gm_slope_taper_d": {"ja": "Danabasoglu & McWilliams (1995, Eq. A.7) / Griffies (2004, Eq. 16.51) の Redi/GM 中立面傾斜テーパー遷移幅 S_d [-]（既定 0.001）。", "en": "Danabasoglu & McWilliams (1995, Eq. A.7) / Griffies (2004, Eq. 16.51) neutral-slope taper width S_d [-] for Redi/GM (default 0.001)."},
    "kpp_kv_max": {"ja": "KPP 境界層鉛直拡散係数の上限値 [m² s⁻¹]（0.10）。", "en": "Upper cap on KPP oceanic boundary-layer diffusivity [m² s⁻¹] (0.10)."},
    "shear_ri_0": {"ja": "海洋内部シアー混合の臨界勾配リチャードソン数 [-]（0.70）。", "en": "Critical gradient Richardson number [-] (0.70) for interior ocean shear mixing."},
    "tidal_zeta_m": {"ja": "海底潮汐混合の鉛直減衰スケール高さ [m]（500.0）。", "en": "Vertical e-folding decay height [m] (500.0) of abyssal tidal mixing."},
    "c_drag_bot": {"ja": "海洋海底摩擦の二次抵抗係数 [-]（2.5×10⁻³）。", "en": "Quadratic bottom friction drag coefficient [-] (2.5e-3) for the 3D OGCM."},
    "sw_pen_r": {"ja": "海洋短波透過モデルの赤色/赤外急減衰割合 [-]（0.58）。", "en": "Rapidly attenuated red/NIR fraction [-] (0.58) of penetrating ocean shortwave."},
    "sw_pen_zeta1_m": {"ja": "海洋短波赤色/赤外帯の減衰深度 [m]（0.35）。", "en": "Attenuation depth [m] (0.35) of the red/NIR shortwave band in seawater."},
    "evp_p_star": {"ja": "EVP 海氷レオロジー圧縮強度パラメータ P* [N m⁻²]（2.75×10⁴）。", "en": "EVP sea-ice compressive strength parameter P* [N m⁻²] (2.75e4)."},
    "c_h_ice_ocn": {"ja": "海氷底面乱流熱交換スタントン数 [-]（McPhee, 1992: 0.0055）。", "en": "Ice–ocean turbulent basal heat transfer Stanton number [-] (McPhee, 1992: 0.0055)."},
    "ngwd_bg_eff_factor": {"ja": "非地形性等方背景重力波の前線効率に対する相対効率係数 [-]（0.22）。", "en": "Isotropic background GWD efficiency factor relative to frontal efficiency [-] (0.22)."},
    "ngwd_doppler_spread_ms": {"ja": "非地形性重力波のドップラー飽和速度平滑化スケール [m s⁻¹]（24.0）。", "en": "Doppler saturation velocity smoothing scale [m s⁻¹] (24.0) for non-orographic GWD."},
    "ngwd_conv_depth_scale": {"ja": "Beres (2004) 対流加熱層厚から位相速度幅への換算係数 [-]（0.60）。", "en": "Beres (2004) convective heating depth-to-phase-speed scaling factor [-] (0.60)."},
    "v_dep_dust_fine": {"ja": "細粒ダストの地表面乾性沈着速度 [m s⁻¹]（3.5×10⁻³）。", "en": "Surface dry deposition velocity [m s⁻¹] (3.5e-3) for fine mineral dust."},
    "v_dep_dust_coarse": {"ja": "粗粒ダストの地表面乾性沈着速度 [m s⁻¹]（1.2×10⁻²）。", "en": "Surface dry deposition velocity [m s⁻¹] (1.2e-2) for coarse mineral dust."},
    "bc_age_tau_days": {"ja": "疎水性から親水性 BC への被覆エージング時定数 [d]（1.5）。", "en": "Hydrophobic-to-hydrophilic black-carbon aging timescale [d] (1.5)."},
    "bc_inp_scale": {"ja": "混合相雲における黒色炭素 (BC) 質量混合比から氷晶核増倍係数への換算係数 [kg kg⁻¹]⁻¹（既定 2.0×10⁶; Schill et al., 2020）。", "en": "Scaling factor converting BC mass mixing ratio to mixed-phase immersion-freezing INP enhancement [-] (default 2.0e6; Schill et al., 2020)."},
    "bvoc_soa_base_kgm2s": {"ja": "生物起源 VOC 由来二次有機エアロゾル基準生成フラックス [kg m⁻² s⁻¹]（2.0×10⁻¹⁰）。", "en": "Baseline biogenic VOC secondary organic aerosol source flux [kg m⁻² s⁻¹] (2.0e-10)."},
    "mam4_aging_n_crit": {"ja": "MAM4 炭素エアロゾル親水化に必要な硫酸換算単分子層数 [-]（8.0）。", "en": "Sulfate-equivalent monolayer count [-] (8.0) required for MAM4 BC/OC aging."},
    "rainout_l_cloud_mode": {"ja": "層状雲インクラウド除去 (rainout) における雲水量 L の算出モード（'prognostic': ρd q_cond / f_cld と f_cld 上限を使用 [既定] / 'temperature': 雲量上限なしで Gultepe et al., 2002 の温度関数 L(T) を使用）。", "en": "In-cloud condensed water L mode for layer-cloud rainout ('prognostic': bounded rho_d*q_cond/f_cld with f_cld cap [default]; 'temperature': Gultepe et al., 2002 temperature curve L(T) without f_cld cap)."},
    "rainout_l_min_kgm3": {"ja": "層状雲インクラウド除去 (rainout) で予報雲水量 ρd q_cond / f_cld に課す下限値 [kg m⁻³]（既定 5.0×10⁻⁴; Liu et al., 2001; Luo et al., 2019）。小さくすると薄い海洋性霧雨での SO₄ 過剰除去が強まり寿命が短縮する。", "en": "Lower bound [kg m⁻³] on prognostic in-cloud condensed water ρd q_cond / f_cld in layer-cloud rainout (default 5.0e-4; Liu et al., 2001; Luo et al., 2019). Lowering it intensifies SO₄ scavenging in thin marine drizzle and shortens aerosol lifetime."},
    "rainout_l_max_kgm3": {"ja": "層状雲インクラウド除去 (rainout) で予報雲水量 ρd q_cond / f_cld に課す上限値 [kg m⁻³]（既定 2.0×10⁻³; Liu et al., 2001）。", "en": "Upper bound [kg m⁻³] on prognostic in-cloud condensed water ρd q_cond / f_cld in layer-cloud rainout (default 2.0e-3; Liu et al., 2001)."},
    "rainout_k_min_s": {"ja": "層状雲インクラウド除去 (rainout) における雲水→降水変換率の最小値 k_min [s⁻¹]（既定 1.0×10⁻⁴; Luo et al., 2019）。大きくすると弱降水時の除去率が上昇する。", "en": "Minimum cloud-water-to-precipitation conversion rate k_min [s⁻¹] in layer-cloud rainout (default 1.0e-4; Luo et al., 2019). Raising it increases removal in light precipitation."},
    "rainout_fcld_min": {"ja": "層状雲インクラウド除去 (rainout) の予報雲水量算出で用いる雲量分母の下限 [-]（既定 0.05）。小さくすると極小雲量時の過大な L 算出を防ぐ。", "en": "Minimum cloud-fraction denominator [-] used when diagnosing prognostic in-cloud water ρd q_cond / f_cld in layer-cloud rainout (default 0.05)."},
    "bnf_sym_max_yr": {"ja": "共生窒素固定の生理的最大面積フラックス [kg N m⁻² yr⁻¹]（0.0018）。", "en": "Physiological area-rate cap [kg N m⁻² yr⁻¹] (0.0018) on symbiotic N₂ fixation."},
    "bnf_cost_s": {"ja": "FUN/Houlton 共生窒素固定の基準炭素コスト係数 [kg C (kg N)⁻¹]（10.0）。", "en": "FUN/Houlton base carbon cost factor [kg C (kg N)⁻¹] (10.0) for symbiotic BNF."},
    "bnf_max_npp_frac": {"ja": "正 NPP のうち共生窒素固定へ配分可能な最大比率 [-]（0.085）。", "en": "Maximum fraction of positive NPP [-] (0.085) allocatable to symbiotic BNF."},
    "resp_growth_frac": {"ja": "純生産余剰に対する成長呼吸の割合 [-]（0.20）。", "en": "Growth respiration fraction [-] (0.20) of (GPP − maintenance respiration)."},
    "r_maint_sap_yr": {"ja": "25 °C における生木質辺材の維持呼吸速度 [yr⁻¹]（0.022）。", "en": "Live sapwood maintenance respiration rate at 25 °C [yr⁻¹] (0.022)."},
    "r_maint_root_yr": {"ja": "25 °C における細根の維持呼吸速度 [yr⁻¹]（0.14）。", "en": "Fine-root maintenance respiration rate at 25 °C [yr⁻¹] (0.14)."},
    "cn_soil_target": {"ja": "腐植化土壌有機物の目標 C:N 比 [kg C (kg N)⁻¹]（15.0）。", "en": "Target C:N mass ratio [kg C (kg N)⁻¹] (15.0) of humified soil organic matter."},
    "n_retrans_leaf": {"ja": "落葉時の葉内窒素再転流効率 [-]（0.50）。", "en": "Foliar nitrogen resorption efficiency [-] (0.50) during leaf senescence."},
    "n_leach_rate_yr": {"ja": "湿潤排水時の土壌無機窒素溶脱速度定数 [yr⁻¹]（0.22）。", "en": "Mineral-N leaching rate constant [yr⁻¹] (0.22) under wet soil drainage."},
    "n_denit_rate_yr": {"ja": "過湿嫌気条件での脱窒速度定数 [yr⁻¹]（0.28）。", "en": "Anaerobic denitrification rate constant [yr⁻¹] (0.28) under waterlogging."},
    "fire_ros_base_m_min": {"ja": "Rothermel 乾燥燃料での基準延焼速度 [m min⁻¹]（3.5）。", "en": "Baseline Rothermel dry-fuel fire spread velocity [m min⁻¹] (3.5)."},
    "fire_max_duration_min": {"ja": "SPITFIRE 自然火災の最大継続時間 [min]（Thonicke et al., 2010 Eq. 14: 241）。", "en": "Maximum unsuppressed SPITFIRE wildfire duration [min] (Thonicke et al., 2010, Eq. 14: 241)."},
    "fire_cg_ema_days": {"ja": "乾燥雷・燻焼引火を平滑化する対地落雷 (CG) EMA 時定数 [days]（2.0）。", "en": "Cloud-to-ground lightning EMA smoothing timescale [days] (2.0) for dry-lightning wildfire ignition."},
    "flexpft_alpha_i": {"ja": "FlexPFT クロロフィルあたり初期 P–I 曲線勾配 [m² W⁻¹ (g Chl)⁻¹ mol C d⁻¹]（0.68）。", "en": "FlexPFT Chl-specific initial P–I slope [m² W⁻¹ (g Chl)⁻¹ mol C d⁻¹] (0.68)."},
    "flexpft_a0_hat": {"ja": "FlexPFT 潜在最大窒素吸収親和力 [m³ (mmol N)⁻¹ d⁻¹]（14.5）。", "en": "FlexPFT potential maximum nitrogen affinity [m³ (mmol N)⁻¹ d⁻¹] (14.5)."},
    "zoo_g_max_d": {"ja": "基準温度における動物プランクトン最大摂食速度 [d⁻¹]（1.0）。", "en": "Maximum zooplankton grazing rate at T_ref [d⁻¹] (1.0)."},
    "zoo_k_graze": {"ja": "Holling III 型摂食の半飽和バイオマス [mmol N m⁻³]（0.50）。", "en": "Holling Type III grazing half-saturation biomass [mmol N m⁻³] (0.50)."},
    "f_det_export": {"ja": "植物プランクトン死骸・摂食残渣のうち沈降性 POC へ移行する割合 [-]（0.45）。", "en": "Fraction of mortality and sloppy grazing entering sinking POC [-] (0.45)."},
    "det_martin_b": {"ja": "Kriest & Oschlies (2008) Martin 曲線沈降フラックス冪指数 b [-]（0.858）。", "en": "Martin-curve power-law attenuation exponent b [-] (0.858) for detritus sinking."},
    "fe_half_sat_nm": {"ja": "植物プランクトン成長の溶存鉄 Michaelis–Menten 半飽和定数 [nM]（0.34）。", "en": "Dissolved iron half-saturation constant [nM] (0.34) for phytoplankton growth."},
    "fe_ligand_nm": {"ja": "沈殿除去を防ぐ強鉄結合性リガンド濃度 [nM]（0.35）。", "en": "Strong Fe-binding ligand concentration [nM] (0.35) protecting Fe from scavenging."},
    "fe_sed_flux_surf": {"ja": "陸棚・斜面域の還元性堆積物からの鉄供給フラックス [μmol Fe m⁻² d⁻¹]（1.75）。", "en": "Shelf/upper-slope reducing-sediment dissolved Fe flux [μmol Fe m⁻² d⁻¹] (1.75)."},
    "mloop_bge_0": {"ja": "海洋微生物ループの基準細菌成長効率 BGE₀ [-]（0.35）。", "en": "Reference marine bacterial growth efficiency BGE₀ [-] (0.35)."},
    "ch4_h2o_yield": {"ja": "成層圏 CH₄ 酸化1分子あたりの有効 H₂O 生成収率 [-]（1.6）。", "en": "Effective stratospheric H₂O yield per oxidized CH₄ molecule [-] (1.6)."},
    "psc_loss_tau_days": {"ja": "基準塩素濃度での極成層圏雲 (PSC) 触媒オゾン破壊時定数 [d]（12.0）。", "en": "Sunlit PSC catalytic ozone-loss timescale [d] (12.0) at reference eCl = 3.5 ppbv."},
    "vd_o3_bare_snow": {"ja": "裸地・積雪面におけるオゾン乾性沈着速度 [m s⁻¹]（0.0008）。", "en": "Ozone dry deposition velocity [m s⁻¹] (0.0008) over bare soil and snow."},
    "vd_o3_canopy_cutic": {"ja": "植生キャノピー内クチクラ・土壌面のオゾン沈着速度 [m s⁻¹]（0.0018）。", "en": "Cuticular and under-canopy soil ozone deposition velocity [m s⁻¹] (0.0018)."},
    "lgt_e_crit_sl": {"ja": "海面基準の放電絶縁破壊臨界電場 E_crit [V m⁻¹]（9.60×10⁴）。", "en": "Sea-level breakeven dielectric breakdown threshold electric field [V m⁻¹] (9.60e4)."},
    "lgt_extent_frac": {"ja": "放電路が伸展する絶縁破壊臨界電場比 [-]（0.30; Fierro et al., 2013）。", "en": "Channel propagation electric-field threshold fraction of E_crit [-] (0.30; Fierro et al., 2013)."},
    "lgt_neut_frac": {"ja": "1 回の放電パスで中和される過剰電荷割合 [-]（0.30）。", "en": "Fraction of excess space charge neutralized per lightning discharge pass [-] (0.30)."},
    "lgt_dq_max_c": {"ja": "霰–氷晶/雪の反発衝突 1 回あたりの最大分離電荷量 δq_max [C]（1.0×10⁻¹³ = 100 fC; Takahashi, 1978; Mansell et al., 2005）。", "en": "Peak charge separated per rebounding graupel–ice/snow collision [C] (1.0e-13 = 100 fC; Takahashi, 1978; Mansell et al., 2005)."},
    "lgt_rebound_frac": {"ja": "霰–氷晶/雪衝突における非付着反発確率 [-]（0.90）。", "en": "Non-sticking rebound fraction for graupel–ice/snow collisions [-] (0.90)."},
    "lgt_tau_ion_s": {"ja": "晴天大気イオン導電緩和時定数 τ_ion [s]（600; Chiu, 1978）。", "en": "Fair-weather atmospheric ionic conductivity relaxation timescale [s] (600; Chiu, 1978)."},
    "lgt_z_cg_max_m": {"ja": "対地雷 (CG) 接続を判定する下部絶縁破壊コアの最大高度 AGL [m]（8550）。", "en": "Maximum AGL altitude of the lower breakdown core to connect to ground (CG) [m] (8550)."},
    "lgt_q_break_c_m3": {"ja": "1 放電サイクルあたりの準定常空間電荷包絡尺度 Q_break [C m⁻³]（3.0×10⁻⁹; Stolzenburg et al., 1998）。超過分は飽和切捨てせず複数回放電サイクル数 M_cyc へ連続変換する。", "en": "Quasi-steady bulk space-charge storage scale per discharge cycle [C m^-3] (3.0e-9; Stolzenburg et al., 1998); excess charging converts continuously into multi-flash cycle count M_cyc rather than clamping."},
    "lgt_q_safety_clamp": {"ja": "体積電荷密度の数値オーバーフロー保護上限 [C m⁻³]（1.0×10⁻³、通常稼働時ヒット率 0%）。", "en": "Last-resort numerical overflow safety bound on volumetric charge density [C m^-3] (1.0e-3; ~0% hit rate in operation)."},
    "lgt_rar_half": {"ja": "Saunders & Peck (1998) 着氷速度 RAR 半飽和尺度 [g m⁻² s⁻¹]（1.6）。", "en": "Saunders & Peck (1998) rime accretion rate (LWC × v_tg) half-saturation scale [g m⁻² s⁻¹] (1.6)."},
    "lgt_w_charge_half_ref": {"ja": "水平 2 km 格子基準の対流上昇流荷電半飽和速度 w₀,ref [m s⁻¹]（2.55）。", "en": "Reference convective updraft charging half-saturation speed at 2 km spacing [m s⁻¹] (2.55)."},
    "lgt_nc_charge_half": {"ja": "STP 換算雲粒数濃度の荷電半飽和尺度 N_c,0 [m⁻³]（2.05×10⁸ = 205 cm⁻³）。", "en": "STP-normalized cloud-droplet concentration charging half-saturation scale [m⁻³] (2.05e8 = 205 cm⁻³)."},
    "lgt_q_per_flash": {"ja": "1 発雷あたりの双極子中和電荷量 Q_flash [C flash⁻¹]（15.0）。", "en": "Fleet-average IC+CG bipolar charge neutralized per lightning flash [C flash⁻¹] (15.0)."},
    "nlc_s_ice_crit": {"ja": "夜光雲 (NLC) 雲量シグモイドの氷過飽和比臨界値 [-]（1.15）。", "en": "Ice-frost saturation ratio midpoint [-] (1.15) for noctilucent cloud fraction."},

    # =========================================================================
    # [ossp] (4)
    # =========================================================================
    "crm_distill_closure_version": {"ja": "OSSP CRM 学習チェックポイント互換性を管理するクロージャ仕様バージョン番号 [-]。", "en": "Closure specification version integer [-] ensuring OSSP checkpoint semantic compatibility."},
    "enable_async_teacher_crm": {"ja": "ウォームアップ後に OSSP 教師 3D CRM 積分を専用 CUDA ストリーム上へ分離し、ホスト Student 推論・陸面・海洋と並列パイプライン実行する [-]（既定 true）。", "en": "Run post-warmup OSSP 3D Teacher CRM integration asynchronously on a dedicated CUDA stream overlapped with Student inference, surface, and ocean steps [-] (default true)."},
    "async_teacher_stride": {"ja": "ウォームアップ後の OSSP シャドウ教師 3D CRM 実行間隔（ホストステップ数、≥1; 既定 3）。", "en": "Host step interval (>=1, default 3) between post-warmup OSSP shadow 3D Teacher CRM updates."},
    "async_teacher_coldstart_updates": {"ja": "OSSP コールドスタート時の 1:1 教師ケイデンス維持しきい値（grad_updates、≥0; 既定 1200）。crm_distill.grad_updates がこの値未満の間（新規開始や --reset-ossp 後の初期約 5 日間）はシャドウ教師 3D CRM をストライド 1（ホスト 1:1 刻み）で実行して教師ナッジ時計不一致による LWP 暴走を防ぎ、到達後に async_teacher_stride へ自動遷移する。0 で無効化。", "en": "Cold-start grad_updates threshold (>=0, default 1200) holding the OSSP shadow 3D Teacher CRM at 1:1 host cadence (stride 1) during early adaptation (cold start or --reset-ossp, roughly the first 5 days) to prevent clock-mismatch LWP amplification before seamlessly switching to async_teacher_stride. Set to 0 to disable gating."},

    # =========================================================================
    # [socioecon] (12)
    # =========================================================================
    "enable_socioecon": {"ja": "内生社会経済・人口動態・ローカル Gemma 国家代表ボット結合 (HESM) の有効化。false で従来の濃度/外力駆動モードとビット完全一致。", "en": "Enable endogenous socioeconomics, demographics, and local-Gemma national governance coupling (HESM); false preserves bit-exact baseline behavior."},
    "socioecon_n_nations": {"ja": "陸域 SCVT セルを人口・地形重み付き球面測地 k-means 法で分割する連続国家ブロック数 K [-] (1〜32)。", "en": "Number of contiguous nation blocks K [-] (1–32) partitioned across land SCVT cells via weighted geodesic spherical k-means."},
    "socioecon_init_mode": {"ja": "地図不要な社会経済初期分布モード: 'historical_1850' (環境収容力比例＋1850年全球マクロ統計基準化・地球堆積盆地埋蔵量) / 'emergent_niche' (気候・地形ニッチのみからの創発初期化)。", "en": "Socioeconomic initialization mode: 'historical_1850' (suitability-weighted, scaled to 1850 global totals with Earth geological basins) or 'emergent_niche' (purely emergent niche density)."},
    "governance_mode": {"ja": "国家政策決定バックエンド: 'heuristic' (決定論的ルールベース政策) / 'local_gemma' (オフライン量子化 Gemma JSON・ツール呼出推論＋失敗時決定論フォールバック)。", "en": "National governance policy backend: 'heuristic' (deterministic rule-based policy) or 'local_gemma' (offline local Gemma JSON/tool inference with deterministic fallback)."},
    "domestic_period_yr": {"ja": "各国代表ボットが国内経済・インフレ・健康・水・電源・災害指標を見て国内政策レバーを更新する周期 [yr] (標準 1 年)。", "en": "Cadence [yr] (default 1) at which national representative bots update domestic fiscal, trade, welfare, power, and land-use policy levers."},
    "cop_period_yr": {"ja": "完全オンデマンド方式（いずれかの国が call_international_summit を呼んだ時のみ開催）における、単独小国による連続招集の最小クールダウン間隔 [yr] (既定 4 年；複数国または大国要請時は即開催)。", "en": "Minimum cooldown interval [yr] (default 4) for repeated single-minor-caller summit requests; summits are strictly on-demand via `call_international_summit` and never convened on a fixed calendar."},
    "cop_max_rounds": {"ja": "1 回の国際サミットにおける最大交渉ラウンド数 [-] (2〜8、既定 4)。連続ラウンド間で合意案が収束した場合は早期終了し SYPD を維持する。", "en": "Maximum negotiation rounds per multilateral summit [-] (2–8, default 4). Terminates early when proposals stabilize between consecutive rounds to preserve SYPD."},
    "power_weights": {"ja": "国際交渉発言力 W_b の算出重み (人口比 ω_P, GDP 比 ω_Y, エネルギー消費比 ω_E) [-]。", "en": "Dimensionless weights (population ω_P, GDP ω_Y, energy consumption ω_E) [-] defining national bargaining power W_b."},
    "socioecon_recluster_period_yr": {"ja": "長周期で国境を再分割する間隔 [yr]。0 (既定) で初期国境を固定し、境界振動を防ぐ。", "en": "Optional long-period nation border re-clustering interval [yr]; 0 (default) keeps initial boundaries fixed to prevent border oscillation."},
    "gemma_model_path": {"ja": "ローカル Gemma 重み指定 (空欄で無認証の unsloth/gemma-4-E4B-it を自動キャッシュ＋不要な画像/音声タワーを解放した PyTorch CUDA/MPS/CPU 推論；ローカルディレクトリ・GGUF・'ollama:<tag>' も指定可)。", "en": "Local Gemma weights specifier: empty auto-caches unsloth/gemma-4-E4B-it (pruning unused vision/audio towers on CPU before GPU transfer), or accepts a local dir, GGUF file, or 'ollama:<tag>'."},
    "gemma_seed": {"ja": "国家代表ボットのサンプリング・選挙交代乱数を再現可能にする固定シード [-] (既定 42)。", "en": "Fixed PRNG and local LLM sampling seed [-] (default 42) ensuring reproducible governance decisions and electoral transitions."},
    "gemma_temperature": {"ja": "ローカル Gemma 推論のシード固定サンプリング温度 [-] (既定 0.35；0.0 で貪欲決定論出力)。国際秩序の確率的創発を可能にする。", "en": "Seeded local Gemma sampling temperature [-] (default 0.35; 0.0 for greedy decoding), enabling stochastic divergence of diplomatic regimes."},
    # =========================================================================
    # Post-v3.2 Roadmap Extension Feature Flags (12)
    # =========================================================================
    "enable_marine_microbial_loop": {"ja": "海洋微生物ループ拡張（非 Redfield SLDOM/SRDOM・遅い富栄養菌・AOA/NOB 2段階硝化・PNM・貧酸素 N₂O 収率）の有効化。false で既存 FlexPFT とビット一致。", "en": "Enable marine microbial loop expansion (non-Redfield SLDOM/SRDOM, slow copiotrophs, AOA/NOB two-step nitrification, PNM, and hypoxic N₂O yield); false keeps FlexPFT bit-identical."},
    "marine_microbe_quasi_steady": {"ja": "海洋微生物ループ有効時に、4原核生物機能群（B_het,L, B_het,SL, AOA, NOB）をオフライン高速スピンアップ用の解析的準定常バイオマスで解く。", "en": "Use analytical quasi-steady biomass diagnostics for the four marine prokaryotic guilds (B_het,L, B_het,SL, AOA, NOB) to accelerate offline spin-up."},
    "enable_explicit_soil_microbes": {"ja": "陽的土壌微生物群集（MIMICS-CN r/K 型・CORPSE 粘土 MAOM 保護・根圏プライミング）と PFT 不要 FUN 2.0 自律 AM/ECM 菌根経済の有効化。", "en": "Enable trait-based explicit soil microbes (MIMICS-CN r/K guilds, CORPSE clay-protected MAOM, rhizosphere priming) and PFT-free FUN 2.0 autonomous AM/ECM mycorrhizal allocation."},
    "enable_land_phosphorus": {"ja": "陸域リン (C–N–P) 循環（植物/有機態 P・4無機地球化学プール・Langmuir 平衡・ホスファターゼ無機化・葉内 N:P による Jmax25/Vcmax25 共制限）の有効化。", "en": "Enable terrestrial phosphorus (C–N–P) cycling (vegetation/organic P, 4 inorganic pools with Langmuir equilibrium, phosphatase mineralization, and foliar N:P co-limitation of Jmax25/Vcmax25)."},
    "enable_marine_fish": {"ja": "BOATSv2 × FEISTY 統合 3機能群 25階級 McKendrick–von Foerster 魚類サイズスペクトル・Deutsch 代謝酸素指数 Φ・高速沈降糞粒（200 m/d）の有効化。", "en": "Enable hybrid BOATSv2 × FEISTY 3-guild 25-bin McKendrick–von Foerster marine fish size spectra, Deutsch metabolic O₂ index Φ, and fast-sinking fecal pellets (200 m d⁻¹)."},
    "enable_terrestrial_fauna": {"ja": "決定論オイラー 4機能群アロメトリー野生動物（恒温草食/葉食/肉食・変温消費者）・脂肪デポ生理・草食獣–SPITFIRE 火災競合の有効化。", "en": "Enable deterministic Eulerian 4-guild allometric terrestrial wildlife (endotherm grazer/browser/carnivore, ectotherm consumer), fat-reserve physiology, and grazer–SPITFIRE fire competition."},
    "enable_pico_icebergs": {"ja": "PICO 5ボックス棚氷空洞オーバーターニング底面融解と、カービング駆動 10質量階級動的漂流氷山（Martin & Adcroft 2010）の海洋熱・淡水結合を有効化する。", "en": "Enable 5-box PICO sub-ice-shelf cavity overturning melt and 10-size-class interactive drifting icebergs (Martin & Adcroft, 2010) conservatively coupled to ocean heat and freshwater."},
    "enable_mam4_aerosols": {"ja": "MAM4 4モード 2モーメント対数正規モーダルエアロゾル（蓄積・Aitken・粗大・疎水性一次炭素・硫酸換算8単分子層エージング）微物理を有効化する。", "en": "Enable MAM4 four-mode two-moment lognormal modal aerosols (accumulation, Aitken, coarse, hydrophobic primary carbon with 8-monolayer sulfate/SOA coating aging)."},
    "enable_deep_groundwater_dams": {"ja": "再生可能/化石深層地下水・de Graaf (2019) 環境流量閾値・Hanasaki (2006) 目的別ダム操作則・Munia (2018) 越境水ストレス4類型の有効化。", "en": "Enable renewable vs. fossil deep groundwater aquifers, de Graaf (2019) environmental flow thresholds, Hanasaki (2006) reservoir release rules, and Munia (2018) transboundary scarcity regimes."},
    "enable_hesm_fisheries": {"ja": "地図不要な 200海里測地 EEZ と公海における利潤駆動船団漁獲動態・MSY 規制/補助金・公海モラトリアム・食料/排水窒素 C–N 閉包の有効化。", "en": "Enable map-free 200 nm geodesic EEZ and High Seas profit-driven fishing fleet effort, MSY/subsidy policy levers, moratorium voting, and harvested C/N to wastewater closure."},
    "enable_hesm_livestock": {"ja": "所得駆動の食生活転換（反芻/単胃家畜）・乾物摂取 DMI 炭素/窒素収支・R&D 飼料転換効率・畜産メタン削減レバーと大気 CH₄/N₂O 結合の有効化。", "en": "Enable endogenous HESM ruminant/monogastric livestock demand, exact DMI carbon/nitrogen balance, R&D feed efficiency, and methane abatement coupled to atmospheric CH₄ and N₂O."},
    "enable_bilateral_trade_minerals": {"ja": "O(K²) 4部門リカード構造重力二国間貿易（多国間抵抗・食料禁輸・CBAM）と重要鉱物 5種（Cu/Li/Ni/Co/REE）埋蔵量・都市鉱山リサイクル制約の有効化。", "en": "Enable O(K²) 4-sector Eaton–Kortum structural gravity bilateral trade (multilateral resistance, food export bans, CBAM) and 5 critical mineral (Cu/Li/Ni/Co/REE) supply/recycling bottlenecks."},
    "cmip_scenario": {"ja": "CMIP7 / CMIP6 強制シナリオ親キー（空欄=個別設定使用）。例: 'vl', 'm', 'h', 'esm-vl', 'historical', 'ssp245'。指定時に CO₂・WMGHG・エアロゾル・LULCC を一括同期。", "en": "Optional parent CMIP7/CMIP6 forcing scenario key (e.g. 'vl', 'm', 'h', 'esm-vl', 'historical', 'ssp245'). Synchronizes CO₂, WMGHG, aerosols, and LULCC unless individually overridden."},
    "enable_maml_urban": {"ja": "テーマ H: 5成分 MAML 都市キャノピー（Rank-1 低標高都市サブタイル・不浸透流出・舗装水たまり・木造建築炭素プール c_bldg_wood）の有効化。false 時はビット完全一致。", "en": "Theme H: Enable 5-component MAML urban canopy sub-tiles (Rank-1 valley-floor urban priority, impervious runoff, puddle storage, and structural timber carbon pool c_bldg_wood). Bit-exact when false."},
    "urban_canopy_mode": {"ja": "都市キャノピー熱収支スキーム: 'canyon_blend' (既定: 連続キャニオン形質混合＋5層蓄熱) / 'slucm_bem' (疎タイル 3面 roof/wall/road＋BEM 空調排熱)。", "en": "Urban canopy energetics tier: 'canyon_blend' (default continuous canyon trait blending with 5-layer storage) or 'slucm_bem' (sparse 3-facet roof/wall/road energy balance with indoor BEM HVAC)."},
    "urban_impervious_frac": {"ja": "都市サブタイル内の不浸透建物・舗装割合 γ_imp [-]（既定 0.72；残余 1-γ_imp は EEO 都市緑地）。", "en": "Impervious built fraction gamma_imp [-] inside urban MAML sub-tiles (default 0.72; remainder hosts native EEO urban green space)."},
    "urban_h_bld_m": {"ja": "既定の都市平均建物高さ H_bld [m]（LCZ 個別入力がない場合に使用、既定 14.0 m）。", "en": "Default mean urban building height H_bld [m] when gridded LCZ morphology is absent (default 14.0 m)."},
    "urban_h_over_w": {"ja": "既定のストリートキャニオン縦横比 H/W [-]（天空率・多重反射アルベドを制御、既定 1.1）。", "en": "Default street-canyon aspect ratio H/W [-] controlling sky-view factor and radiative trapping (default 1.1)."},
    "urban_lambda_p": {"ja": "既定の都市建蔽率（平面面積指数）λ_p [-]（Macdonald 1998 形態粗度 z_0m/d に使用、既定 0.42）。", "en": "Default urban building plan-area index lambda_p [-] for Macdonald (1998) morphometric roughness (default 0.42)."},
    "urban_puddle_max_mm": {"ja": "不浸透舗装面の最大水たまり貯留深 W_puddle [mm]（超過分は地表面流出 q_overland へ直送、既定 1.5 mm）。", "en": "Maximum impervious pavement puddle storage depth [mm] before overflow to overland runoff (default 1.5 mm)."},
    "planar_urban_sponge_km": {"ja": "AOBA-ARM urban_island モードの外周水平緩和スポンジ幅 [km]（周期境界の熱自己再循環を抑制、既定 15.0 km）。", "en": "Peripheral lateral relaxation sponge width [km] for AOBA-ARM planar_surface='urban_island' (default 15.0 km)."},
    "enable_hesm_urban": {"ja": "テーマ H-econ: HESM/AESM における Bettencourt–Gao 内生都市化スケーリング・優良農地蚕食・空調排熱 Q_F・都市湿球熱波/水害損害の有効化。", "en": "Theme H-econ: Enable endogenous HESM/AESM Bettencourt–Gao urban scaling, peri-urban cropland displacement, First-Law HVAC waste heat Q_F, and urban wet-bulb/flash-flood damages."},
    # =========================================================================
    # [output] Zarr v3 Compression & Chunking (5)
    # =========================================================================
    "zarr_compressor": {"ja": "Zarr v3 履歴出力の圧縮コーデック: 'blosc_zstd' (既定・並列高速高圧縮), 'blosc_lz4' (超高速), 'zstd' (単一フィルタ), 'none' (非圧縮)。", "en": "Zarr v3 history compression codec: 'blosc_zstd' (default, multi-threaded high ratio), 'blosc_lz4' (ultra-fast), 'zstd', or 'none'."},
    "zarr_clevel": {"ja": "Zarr v3 圧縮レベル (1〜9、既定 3)。大きいほどサイズは微減するが書き込み負荷が増える。", "en": "Zarr v3 compression level (1–9, default 3). Higher levels slightly shrink files at greater CPU write cost."},
    "zarr_shuffle": {"ja": "Blosc 圧縮前の並べ替えフィルタ: 'bitshuffle' (既定・IEEE-754 ビット面整列), 'shuffle' (バイト整列), 'noshuffle'。", "en": "Blosc pre-compression shuffle filter: 'bitshuffle' (default, IEEE-754 bit-plane alignment), 'shuffle' (byte shuffle), or 'noshuffle'."},
    "zarr_keepbits": {"ja": "Zarr v3 浮動小数点ヒストリ出力の仮数部 BitRound 保持ビット数 (既定 16: 約 5 桁精度・約 40% 削減；0 = 完全可逆；10〜23 で調整可)。座標・静的メッシュ変数・整数・restart.pt は常に完全可逆。", "en": "IEEE-754 mantissa BitRound keepbits for time-dependent float history variables (default 16: ~5 decimal digits, ~40% smaller; 0 = lossless; tunable 10–23). Coordinates, static mesh fields, integers, and restart.pt stay lossless."},
    "zarr_time_chunk_max": {"ja": "Zarr v3 書き込み時の時間方向最大チャンク長 (既定 24)。monthly/snapshots は 1 ステップ追記のまま、highfreq/zonal_waves のチャンクファイル数を 24 分の 1 に削減。", "en": "Maximum time-dimension chunk length for batched Zarr v3 writes (default 24). Keeps single-step monthly/snapshot appends intact while cutting highfreq/zonal_waves file count by 24x."},
}
