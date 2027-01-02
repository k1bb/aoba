# AOBA 地球システムモデル — 物理・数値定式化

## 目次

1. [モデル構成・基礎物理定数・暦法・軌道日射幾何](#1-モデル構成基礎物理定数暦法軌道日射幾何)
2. [空間離散化：SCVT ボロノイ親格子・埋め込み CRM・鉛直 STF 座標](#2-空間離散化scvt-ボロノイ親格子埋め込み-crm鉛直-stf-座標)
3. [湿潤圧縮性熱力学と混合相飽和調節](#3-湿潤圧縮性熱力学と混合相飽和調節)
4. [大気放射伝達：選択制スキーム (`rad_scheme`)・3D TICA・サブコラム雲重複](#4-大気放射伝達選択制スキーム-rad_scheme3d-ticaサブコラム雲重複)
5. [雲微物理：選択制スキーム (`microphysics_scheme`)・非誘導帯電落雷・$\mathrm{LNO}_x$・超高層発光現象 (TLE)](#5-雲微物理選択制スキーム-microphysics_scheme非誘導帯電落雷lno_x超高層発光現象-tle)
6. [境界層乱流・粗度サブレイヤ (RSL)・MYNN 2.5・3D Smagorinsky–Lilly SGS](#6-境界層乱流粗度サブレイヤ-rslmynn-253d-smagorinskylilly-sgs)
7. [陸面過程・自律 2 葉 $\mathrm{C}_3/\mathrm{C}_4$ EEO 生態系・土壌水文・陸域 C/N・山火事・湖沼・河川流路・LULCC](#7-陸面過程自律-2-葉-c_3c_4-eeo-生態系土壌水文陸域-cn山火事湖沼河川流路lulcc)
8. [全球非静力学 SCVT 力学・埋め込み CRM・重力波抵抗・SP 結合・OSSP](#8-全球非静力学-scvt-力学埋め込み-crm重力波抵抗sp-結合ossp)
9. [海洋循環 (`ocean_mode`)・独立高解像海洋・波浪・EVP–ITD 海氷・FlexPFT 海洋 BGC](#9-海洋循環-ocean_mode独立高解像海洋波浪evpitd-海氷flexpft-海洋-bgc)
10. [大気化学 (`o3_mode`)・自然/火山/人為エアロゾル・炭素/微量気体循環 (`co2_mode`)・水安定同位体](#10-大気化学-o3_mode自然火山人為エアロゾル炭素微量気体循環-co2_mode水安定同位体)
11. [動的氷床モデル・ミランコビッチ軌道進化・汎用惑星プリセット](#11-動的氷床モデルミランコビッチ軌道進化汎用惑星プリセット)
12. [一元 580 パラメータ TOML レジストリ（延べ 581 エントリ）・診断（Köppen–Geiger / CMIP7 / COSP2）・Zarr v3・AOBA Studio](#12-一元-580-パラメータ-toml-レジストリ延べ-581-エントリ診断köppengeiger--cmip7--cosp2zarr-v3aoba-studio)

---

## 1. モデル構成・基礎物理定数・暦法・軌道日射幾何

### 1.1 モデル構成・設計原則・時間積分シーケンス (`src/aoba/coupled_model.py`)

AOBA は、圧縮性非静力学大気力学、多波長大気放射伝達、選択制雲微物理、境界層乱流・粗度サブレイヤ (RSL)、多層凍土・リチャーズ陸面水文、自律生態進化最適性 (EEO) $\mathrm{C}_3/\mathrm{C}_4$ 陸域生態系、陸域炭素・窒素循環・永久凍土・SPITFIRE 山火事、Priority-Flood 河川流路、選択制海洋大循環 (1.5 層または 3D SCVT OGCM)、予報表面波浪、5 カテゴリ EVP–ITD 力学海氷、FlexPFT 海洋生物地球化学・溶存酸素・OMZ、大気オゾン光化学、自然・成層圏火山エアロゾル、閉ループ $\mathrm{CO}_2/\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$・ケイ酸塩風化、3D 安定水同位体 ($\mathrm{H}_2^{18}\mathrm{O}$, $\mathrm{HDO}$) および動的 SIA 氷床を単一のコードベースで結合した地球システムモデル (ESM) である。

空間固定的な現代地球マップ（PFT 植生分布図、地域別ダスト発生源マップ、海洋熱フラックス補正、緯度依存非地形性重力波源テーブル）および積雲パラメタリゼーションを排し、外部地理境界条件は地表面標高・海底地形・初期氷床幾何（`Earth2014`）および選択時のオゾン気候値のみに限定される。全球親格子（既定 `glevel = 6`、セル数 $N_c = 40{,}962$、`atmos_grid_mode = "ac"`、鉛直 $N_z = 64$ 層、モデル上端 $z_{\mathrm{top}} = 90{,}000\ \mathrm{m}$、最小層厚 $\Delta z_{\min} = 60\ \mathrm{m}$、スポンジ層底面 `z_sponge_base = 64000 m`、最小減衰時定数 `tau_sponge_min = 900 s`）と埋め込み雲解像モデル (CRM; 既定 `crm_nx = 32`, `crm_ny = 1`, 水平格子間隔 `crm_dx = 2000 m`, `crm_sfc_tiles = 8` MAML 地表面タイル) は同一のフラックス形式圧縮性非静力学 Euler 方程式を共有し、`enable_superparam = true` の超パラメタリゼーション (SP) と `enable_superparam = false` の単独全球雲解像実行を同一離散化で切り替える。独立高解像 3D 海洋の既定構成は `ocean_glevel = 7`（$163{,}842$ セル）・`ocean_nz = 64` 層である。主要物理スキーム（`rad_scheme`, `microphysics_scheme`, `ocean_mode`, `o3_mode`, `co2_mode`, `planet_preset`）および物理定数は [`config/aoba_default.toml`](../config/aoba_default.toml) に一元集約されており、25 セクションにわたる 581 個の TOML レジストリエントリ（580 個の固有パラメータキー）を定義する。

![図 1.1: AOBA 統合地球システムモデル全体構造とマルチスケール結合](assets/fig_01_aoba_overview.svg)

`step_aoba_model` は大気結合ループに先立って `ocean_mode` を判定し、`ocean_mode = "ogcm_only"` の場合には `_step_aoba_ogcm_only` へ直接分岐して、規定大気境界外力または解析的季節外力（`ogcm_forcing_path`）のもとで 3D SCVT OGCM・EVP–ITD 海氷・波浪・海洋 BGC を単独積分する。大気結合実行において疎オンライン教師プール（`SparseCRMPool`）が有効な場合は、ステップ開始時に `sync_sparse_crm_pool` がスロット保持型教師コホートを事前同期し、独立カラム放射（手順 3）と RK3–HEVI CRM 力学（手順 7）が完全に同一の教師カラム集合上で動作するよう保証する。親時間ステップ $\Delta t_{\mathrm{host}}$（既定 $720\ \mathrm{s}$）ごとの結合時間積分は以下の順序で実行される：
1. 軌道時刻・日射・南中判定：`AobaCalendar` により季節時刻 $t_{\mathrm{seas}}$ と日周時刻 $t_{\mathrm{diur}}$ を算出し、ミランコビッチ軌道要素・11 年太陽周期・潮汐固定日射を評価する。
2. サブカラム気象抽出：CRM 最下層風速・気温・水蒸気および全層プロファイルを全サブカラム数 $M_{\mathrm{sub}} = N_c N_y N_x$ へ展開し、地表面気圧 $p_{\mathrm{sfc}}$ および地表面参照高度 $z_{\mathrm{ref,rel}}$ を診断する。
3. 地表面アルベドおよび間引き独立カラム放射（`rad_stride` ステップごと、既定 5 ステップ $= 3600\ \mathrm{s}$）：2 帯域直達・散乱アルベド、複合海洋・海氷放射温度 $T_{\mathrm{rad,ocn}}$、光学断面積保存型の雲氷・降雪放射結合（`_combine_ice_snow_for_radiation`、第 4 節参照）、領域等価スケール依存短波雲光学非一様性因子 $\chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}})$、2M/6C 雲有効半径、3D TICA シフト、エアロゾル・火山光学厚およびオゾン混合比を入力し選択制放射スキームを実行する。さらに $z_{\mathrm{top}} \ge 68\ \mathrm{km}$ の高上端構成では、高度 $25\ \mathrm{km}$ 以高において Fomichev 非 LTE $\mathrm{CO}_2$ $15\ \mu\mathrm{m}$ 冷却および $\mathrm{O}_2/\mathrm{O}_3$ UV・化学再結合加熱（第 10 節）を親カラム上で評価し、サブカラム放射加熱率・TOA/地表フラックスおよび `SparseCRMPool` 教師スロットへ加算する。
4. MAML 地表面および海洋・海氷更新：任意で MAML サブグリッド地形ダウンスケーリングおよび海流相対風速を適用したうえで `step_surface` を積分し、湿地蒸発補正・波浪/海塩飛沫フラックスを加算する。続いて `step_ogcm_voronoi`（独立高解像海洋結合・河川流路を含む）または `step_ekman_ocean_voronoi` を進め、海洋増分 $(\Delta T_{\mathrm{ml}}, \Delta m_{\mathrm{ice}}, \Delta\mathrm{SWE}_{\mathrm{ice}})$ を凍結エンタルピー保存条件付きで地表面へ反映する。
5. 山岳・非地形性重力波抵抗および摩擦散逸加熱：親セル風速を再構成し、Lott–Miller 山岳抵抗および任意で前線・対流起源非地形性重力波抵抗（前ステップの $Q_{\mathrm{conv}}$ および SP-CRM 上端波動応力駆動）を評価してエッジ傾向および 3D 接線ベクトルへ射影し、OGWD と NGWD による離散運動エネルギー摩擦散逸を親力学の前に $\theta_m$ へ加熱付与する。
6. 親格子 SCVT RK3–HEVI 力学・分割 FCT 移流・中間圏分子拡散および地表応力再射影：CFL 判定で決定した $n_{\mathrm{hdyn}}$ サブステップで `step_scvt_rk3_hevi` を積分し、時間平均質量フラックスを得る。$z_{\mathrm{top}} > 40\ \mathrm{km}$ では、単一 `fct_advect_scvt_batch` 呼び出しを全層トレーサ（$q_n$、エアロゾル、$\mathrm{O}_3$、$\mathrm{NO}_x$、$\mathrm{CO}_2$、水安定同位体）と $30\ \mathrm{km}$ 上限界面 $k_{\mathrm{trop,adv}}$ 以下の対流圏・下部成層圏水物質・鉱物ダストに分割して移流し、$k \ge k_{\mathrm{trop,adv}}$ 上層では乾燥空気質量比による質量再正規化を行う。Storm Smagorinsky 拡散に続き、$z_{\mathrm{top}} \ge 68\ \mathrm{km}$ では高度 $40\ \mathrm{km}$ 以高（$62\ \mathrm{km}$ 付近で滑らかに活性化）に陰的 Sutherland 分子粘性・熱伝導（第 10 節）を作用させる。最後に力学前後の差分から大規模強制傾向 $(\partial\theta_m/\partial t)_{\mathrm{LS}}, (\partial q_n/\partial t)_{\mathrm{LS}}$ を得て、更新後最下層相対風速へ地表風応力を再射影する。
7. 超パラメタリゼーション結合（`enable_superparam = true` 時）：CRM 密度を親格子平均に整合させたのち、`step_crm_physics_and_dynamics`（RK3–HEVI + 3D SGS + MYNN 2.5 + 選択制雲微物理；高上端構成では $28\ \mathrm{km}$ 上端蓋で打ち切り）を積分し、質量加重平均で親格子状態量とエッジ風速へ還元して対流加熱率 $Q_{\mathrm{conv}}$ を診断する。`enable_superparam = false` の場合は単独 GCRM モードとして親格子物理を直接積分する。
8. 化学・物質循環・生態系順化：CRM 発雷・$\mathrm{LNO}_x$、鉱物ダスト、Priestley–Taylor 潜在蒸発散量 $\mathrm{PET}$、南中時 EEO 酵素順化、陸域 C/N・SPITFIRE 山火事、自然・人為エアロゾル・BVOC SOA、SNICAR 積雪暗化、ケイ酸塩風化、海洋 BGC 大気沈着、予報 $\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$、成層圏火山エアロゾル、予報 $\mathrm{CO}_2$、予報 3D $\mathrm{O}_3$、3D 水安定同位体、日次 LAI・根圏・樹高更新および月次 Köppen–Geiger / CMIP7 積算を実行する。
9. 年次動的氷床更新および鉛直再補間：年次境界で Glen SIA 氷床およびアイソスタシーを更新し、地形変化が $0.05\ \mathrm{m}$ を超えた場合に静水圧測高外挿による STF 鉛直格子再構築を行う。

手順 2 で評価される地表面静水圧外挿気圧 $p_{\mathrm{sfc}}$ は次式で与えられる：

$$
p_{\mathrm{sfc}} = p_0 + g\,\rho_{d,0}(1 + q_{v,0})(z_{c,0} - z_{w,0}) \tag{1.1}
$$

植生樹冠高さ $h_c$ によるゼロ面変位を考慮した参照高度 $z_{\mathrm{ref,rel}}$ は次式で与えられる：

$$
z_{\mathrm{ref,rel}} = \max\!\big(z_{\mathrm{rel},0} - 0.65\,h_c,\ 5.0\ \mathrm{m}\big) \tag{1.2}
$$

手順 3 において開水面と海氷を放射平衡で合成した海洋表面有効放射温度 $T_{\mathrm{rad,ocn}}$ は次式で定義される：

$$
T_{\mathrm{rad,ocn}} = \Big[(1 - f_{\mathrm{ice}})T_{\mathrm{ml}}^4 + f_{\mathrm{ice}}T_{\mathrm{ice}}^4\Big]^{1/4} \tag{1.3}
$$

手順 8 の陸面水収支・植生最適化に用いる Priestley–Taylor (1972) 潜在蒸発散量 $\mathrm{PET}$ は次式で与えられる：

$$
\mathrm{PET} = 1.26\,\frac{s}{s + \gamma_{\mathrm{psy}}}\,\frac{R_n^+}{L_{v0}} \tag{1.4}
$$

ここで $p_0, \rho_{d,0}, q_{v,0}$ は大気最下層中心（高度 $z_{c,0}$、地表界面 $z_{w,0}$、地上高度 $z_{\mathrm{rel},0} = z_{c,0} - z_{w,0}$）の気圧・乾燥空気密度・水蒸気混合比、$f_{\mathrm{ice}}, T_{\mathrm{ml}}, T_{\mathrm{ice}}$ は海氷面積率・海洋混合層水温・海氷表面温度、$s = de_{sw}/dT$ は飽和水蒸気圧曲線の温度勾配、$\gamma_{\mathrm{psy}} = c_{pd} p_{\mathrm{sfc}} / (\varepsilon_w L_{v0})$ は乾湿計定数、$R_n^+ = \max(R_n, 0)$ は地表正味放射エネルギーである。式 (1.1) は最下層半分厚の静水圧荷重を加えて正確な地表気圧を復元し、式 (1.3) は Stefan–Boltzmann 則の 4 乗平均により開水面と海氷の混在セルからの上向き長波放射を厳密に保存する。

手順 3 の放射光学では、雲氷 ($q_i, r_{e,i}$) と予報雪 ($q_s, r_{e,\mathrm{snow}} = 135\ \mu\mathrm{m}$、サブグリッドスケール係数 $s_{\mathrm{snow}} = 0.14$) を総光学断面積保存のもとで結合し、さらに放射カラム領域等価間隔 $\Delta x_{\mathrm{rad}}$ に応じた短波雲光学非一様性因子 $\chi_{\mathrm{SW}}$ を次式で評価する：

$$
\begin{aligned}
q_{i,\mathrm{rad}} &= q_i^+ + s_{\mathrm{snow}}\,q_s^+, \qquad \frac{1}{r_{e,\mathrm{eff}}} = \frac{q_i^+/\max(r_{e,i}, 10\ \mu\mathrm{m}) + s_{\mathrm{snow}}\,q_s^+/r_{e,\mathrm{snow}}}{\max(q_{i,\mathrm{rad}}, 10^{-12})}, \\
\chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}}) &= \min\!\left(0.96,\ \chi_0 + (1 - \chi_0)\exp\!\left(-\frac{\max(10^{-3}\Delta x_{\mathrm{rad}},\ 0.05)}{0.50}\right)\right)
\end{aligned} \tag{1.4a}
$$

ここで $q_i^+ = \max(q_i, 0)$, $q_s^+ = \max(q_s, 0)$ であり、$r_{e,\mathrm{eff}}$ は $q_{i,\mathrm{rad}} > 10^{-9}\ \mathrm{kg\ kg^{-1}}$ のとき $[10, 135]\ \mu\mathrm{m}$ に制限（それ以外は $r_{e,i}$）される。$\chi_0 =$ `cloud_sw_inhomog`（既定 $0.80$）、2D カーテン ($N_y = 1$) の全 CRM 等価解像度は $\Delta x_{\mathrm{rad,full}} = \sqrt{\max(\Delta x_{\mathrm{CRM}}, 1)\max(\overline{d}_e, \Delta x_{\mathrm{CRM}})}$（3D CRM では $\Delta x_{\mathrm{CRM}}$）、MAML サブタイル ($n_{\mathrm{sub}} > 1$) 上では $\Delta x_{\mathrm{rad,sub}} = \overline{d}_e / \sqrt{n_{\mathrm{sub}}}$ である。

手順 5 では、OGWD と NGWD の合算風速傾向 $\dot{\mathbf{u}}_{\mathrm{GWD}}$ によって $\Delta t_{\mathrm{host}}$ 間に失われる非負の離散運動エネルギー散逸を親力学の前に $\theta_m$ へ変換する：

$$
\Delta e_{\mathrm{GWD}} = \max\!\left(\frac{1}{2}\Big(|\mathbf{u}_c|^2 - |\mathbf{u}_c + \Delta t_{\mathrm{host}}\,\dot{\mathbf{u}}_{\mathrm{GWD}}|^2\Big),\ 0\right), \qquad \Delta\theta_{m,\mathrm{GWD}} = \min\!\left(\frac{\Delta e_{\mathrm{GWD}}}{c_{pd}},\ 2.0\right)\frac{1 + (R_v/R_d)q_v}{\max(\Pi,\ 0.005)} \tag{1.4b}
$$

ここで $\mathbf{u}_c$ は再構成されたセル中心水平風速、$\Pi$ はエクスナー関数である。

手順 6 において $k_{\mathrm{trop,adv}} < N_z$（$z_{\mathrm{top}} > 40\ \mathrm{km}$ の高上端構成で $\zeta_{w,k} \ge 30\ \mathrm{km}$ となる最下界面）のとき、対流圏・下部成層圏水物質およびダストは $k < k_{\mathrm{trop,adv}}$ でのみ `fct_advect_scvt_batch`（$k_{\mathrm{trop,adv}}$ 上端鉛直フラックス零）で移流され、上層 $k \ge k_{\mathrm{trop,adv}}$ ではカラム乾燥質量を厳密保存するよう次式で再正規化される：

$$
q_k^{\mathrm{new}} = q_k^{\mathrm{old}}\,\frac{m_k^{\mathrm{old}}}{\max(m_k^{\mathrm{new}},\ 10^{-5})} \qquad (k \ge k_{\mathrm{trop,adv}}) \tag{1.4c}
$$

ここで $m_k^{\mathrm{old}}$ および $m_k^{\mathrm{new}}$ は RK3–HEVI 力学積分前後の層乾燥空気質量（$\rho_d\Delta z_c$）である。

手順 6 の終端では、更新後の親格子最下層風速増分 $(\mathbf{u}_{\mathrm{host},0}^{n+1} - \mathbf{u}_{\mathrm{host},0}^n)$ を用いて最下層海流相対風速 $\mathbf{u}_{\mathrm{rel}}^{\mathrm{post}}$ を更新し、手順 4 の抗力大きさを保ったまま地表風応力 $\boldsymbol{\tau}_{\mathrm{sfc}} = (\tau_x, \tau_y)$ を再射影する：

$$
\mathbf{u}_{\mathrm{rel}}^{\mathrm{post}} = (\mathbf{u}_{\mathrm{sub},0} - \mathbf{u}_{\mathrm{ocn,sub}}) + (\mathbf{u}_{\mathrm{host},0}^{n+1} - \mathbf{u}_{\mathrm{host},0}^n), \qquad \boldsymbol{\tau}_{\mathrm{sfc}}^{\mathrm{post}} = -\frac{|\boldsymbol{\tau}_{\mathrm{sfc}}|}{\sqrt{|\mathbf{u}_{\mathrm{sub},0} - \mathbf{u}_{\mathrm{ocn,sub}}|^2 + 10^{-4}}}\,\mathbf{u}_{\mathrm{rel}}^{\mathrm{post}} \tag{1.4d}
$$

ここで $\mathbf{u}_{\mathrm{sub},0}, \mathbf{u}_{\mathrm{ocn,sub}}$ は力学更新前のサブカラム最下層風速および海面流速である。

### 1.2 基礎物理定数 (`src/aoba/constants.py`)

全モジュールが参照する基礎定数は `src/aoba/constants.py` および TOML `[constants]` に集約され、惑星プリセット適用時に `recompute_derived_constants()` が従属定数（$c_{vd}, \kappa_d, \gamma_d, \varepsilon_w, R_v/R_d, \delta_v, L_{s0}$）を自動再計算する。

| 記号 | 標準値 | 単位 | 物理的定義 |
| :--- | :--- | :--- | :--- |
| $R_E$ | $6.371 \times 10^6$ | $\mathrm{m}$ | 惑星平均半径 (`earth_radius`) |
| $g$ | $9.80665$ | $\mathrm{m\ s^{-2}}$ | 表面標準重力加速度 (`gravity`) |
| $\Omega_E$ | $7.292115 \times 10^{-5}$ | $\mathrm{rad\ s^{-1}}$ | 基準恒星自転角速度 (`omega_earth`) |
| $T_{\mathrm{day}}, N_{\mathrm{yr}}$ | $86400.0,\ 365.2425$ | $\mathrm{s},\ \mathrm{d}$ | 1 太陽日長および回帰年日数 |
| $S_0, \varepsilon, e, \varpi$ | $1361.0,\ 23.44^\circ,\ 0.0167,\ 283.0^\circ$ | $\mathrm{W\ m^{-2}}, ^\circ, -, ^\circ$ | 基準太陽定数・黄道傾斜角・離心率・近日点黄経 |
| $R_d, c_{pd}, c_{vd}$ | $287.04,\ 1004.64,\ 717.60$ | $\mathrm{J\ kg^{-1}\ K^{-1}}$ | 乾燥空気の気体定数・定圧比熱・定積比熱 |
| $R_v, c_{pv}$ | $461.50,\ 1846.0$ | $\mathrm{J\ kg^{-1}\ K^{-1}}$ | 水蒸気の気体定数・定圧比熱 |
| $\varepsilon_w, \delta_v$ | $0.62197,\ 0.60779$ | $-$ | $R_d/R_v$ および仮温度係数 $R_v/R_d - 1$ |
| $p_0, T_{\mathrm{freeze}}, T_0, e_0$ | $10^5,\ 273.15,\ 273.16,\ 611.2$ | $\mathrm{Pa},\ \mathrm{K},\ \mathrm{K},\ \mathrm{Pa}$ | 基準気圧・氷点・三重点温度・三重点飽和蒸気圧 |
| $L_{v0}, L_{f0}, L_{s0}$ | $2.501\times 10^6,\ 3.337\times 10^5,\ 2.8347\times 10^6$ | $\mathrm{J\ kg^{-1}}$ | 蒸発潜熱・融解潜熱・昇華潜熱 |
| $\sigma_{\mathrm{SB}}, R^*$ | $5.670374419\times 10^{-8},\ 8.314462618$ | $\mathrm{W\ m^{-2}\ K^{-4}},\ \mathrm{J\ mol^{-1}\ K^{-1}}$ | シュテファン・ボルツマン定数・普遍気体定数 |
| $\kappa, X_{\mathrm{O}_2}$ | $0.40,\ 0.20946$ | $-,\ \mathrm{mol\ mol^{-1}}$ | カルマン定数・大気酸素体積混合比 |
| $\rho_{\mathrm{sw}}, c_{p,\mathrm{sw}}, T_{f,\mathrm{ocn}}$ | $1025.0,\ 3990.0,\ 271.35$ | $\mathrm{kg\ m^{-3}},\ \mathrm{J\ kg^{-1}\ K^{-1}},\ \mathrm{K}$ | 海水基準密度・定圧比熱・凝固点 |
| $\rho_{\mathrm{ice}}, k_{\mathrm{ice}}, k_{\mathrm{snow}}$ | $917.0,\ 2.034,\ 0.3096$ | $\mathrm{kg\ m^{-3}},\ \mathrm{W\ m^{-1}\ K^{-1}}$ | 海氷/氷床密度・海氷および積雪熱伝導率 |

### 1.3 暦法および軌道時刻写像 (`src/aoba/calendar.py`)

暦法は `gregorian`（負の紀元前暦年を含む先発グレゴリオ暦：4 で割り切れかつ 100 で割り切れないか 400 で割り切れる年を閏年 366 日とする）、`noleap`（一律 365 日）および `360_day`（$12\times 30 = 360$ 日）に対応する。経過時間 $t\ [\mathrm{s}]$ に対する日内端数 $f_{\mathrm{day}}$、10 進暦年 $Y_{\mathrm{dec}}$ および春分点基準の年端数 $f_{\mathrm{yr}}$ は次式で定義される：

$$
\begin{aligned}
f_{\mathrm{day}} &= \frac{t \bmod T_{\mathrm{day}}}{T_{\mathrm{day}}}, \\
Y_{\mathrm{dec}} &= Y + \frac{(\mathrm{doy} - 1) + f_{\mathrm{day}}}{N_{\mathrm{days}}(Y)}, \\
f_{\mathrm{yr}} &= \frac{(\mathrm{doy} - 1 + f_{\mathrm{day}} - d_{\mathrm{VE}}) \bmod N_{\mathrm{days}}(Y)}{N_{\mathrm{days}}(Y)}
\end{aligned} \tag{1.5}
$$

ここで $Y$ は暦年、$\mathrm{doy}$ は年初からの通日（1 始まり）、$N_{\mathrm{days}}(Y)$ は年日数、$d_{\mathrm{VE}}$ は春分点（3 月 20 日）の 0 始まり通日オフセットであり、`360_day`（$2 \times 30 + 19 = 79$）および閏グレゴリオ年で `79`、平年グレゴリオ年および `noleap` で `78` を採る。軌道季節時刻および日周時刻は $t_{\mathrm{seas}} = f_{\mathrm{yr}} N_{\mathrm{yr}} T_{\mathrm{day}}$、$t_{\mathrm{diur}} = f_{\mathrm{day}} T_{\mathrm{day}}$ で与えられ、`insolation_mode = "perpetual_date"` では指定日付の正午（$f_{\mathrm{day}} = 0.5$）に季節時刻を固定する。

異なる `start_date` 設定の実行からチェックポイントを再開する際（例：`2000-03-20` のスピンアップを `1850-01-01` 起点の本実験へ接続する場合）、`_rebase_calendar_start_date_on_resume`（`scripts/run_aoba.py`）は再開時の暦月日 $(m_{\mathrm{old}}, d_{\mathrm{old}})$ および日内時刻 $t_{\mathrm{tod}} = t_{\mathrm{old}} \bmod T_{\mathrm{day}}$ を不変に保つよう経過時間 `sim_time_sec` を再基準化し、春分基準軌道位相 $f_{\mathrm{yr}}$ と地方太陽時角 $H$ の連続性を厳密に維持する：

$$
\begin{aligned}
d_{\mathrm{tgt}} &= \min\!\big(d_{\mathrm{old}},\ N_{\mathrm{month}}(Y_{\mathrm{tgt}}, m_{\mathrm{old}})\big), \\
N_{\mathrm{origin}} &= \sum_{y = Y_0^{\mathrm{new}}}^{Y_{\mathrm{tgt}} - 1} N_{\mathrm{days}}(y) + \mathrm{doy}_0(Y_{\mathrm{tgt}}, m_{\mathrm{old}}, d_{\mathrm{tgt}}) - \mathrm{doy}_0(Y_0^{\mathrm{new}}, m_0^{\mathrm{new}}, d_0^{\mathrm{new}}), \\
t_{\mathrm{new}} &= N_{\mathrm{origin}}\,T_{\mathrm{day}} + t_{\mathrm{tod}}, \qquad \Delta t_{\mathrm{rebase}} = t_{\mathrm{new}} - t_{\mathrm{old}}
\end{aligned} \tag{1.5a}
$$

ここで $(Y_0^{\mathrm{new}}, m_0^{\mathrm{new}}, d_0^{\mathrm{new}})$ は新暦原点（`start_date`）、$Y_{\mathrm{tgt}} = Y_0^{\mathrm{new}} + \max(Y_{\mathrm{run}} - 1, 0)$（$(Y_{\mathrm{tgt}}, m_{\mathrm{old}}, d_{\mathrm{tgt}}) < (Y_0^{\mathrm{new}}, m_0^{\mathrm{new}}, d_0^{\mathrm{new}})$ のとき $N_{\mathrm{origin}} \ge 0$ を保つため $+1$ 年）、$N_{\mathrm{month}}(Y, m)$ は月日数、$\mathrm{doy}_0$ は 0 始まり通日である。同年内の既存 Zarr `time` 座標は $\Delta t_{\mathrm{rebase}} / T_{\mathrm{day}}$ だけシフトされ、単位属性は `"days since <start_date> 00:00:00"` へ更新される。

### 1.4 軌道日射幾何と太陽天頂角 (`src/aoba/radiation.py`, `src/aoba/coupled_model.py`)

Berger (1978) および Davis et al. (2017) に基づき、春分点（真近点角 $\nu_0 = -\varpi$）における離心近点角 $E_0$ を起点として、季節端数 $f_{\mathrm{yr}}$ における平均近点角 $M$ を求める：

$$
\begin{aligned}
E_0 &= 2\arctan\!\left(\sqrt{\frac{1-e}{1+e}}\tan\frac{-\varpi}{2}\right), \\
M &= E_0 - e\sin E_0 + 2\pi f_{\mathrm{yr}}
\end{aligned} \tag{1.6}
$$

続いてケプラー方程式 $E - e\sin E = M$ の 3 反復 Newton–Raphson 解から離心近点角 $E$、真近点角 $\nu$ および真太陽黄経 $\lambda_s$ を得る：

$$
\begin{aligned}
E_{n+1} &= E_n - \frac{E_n - e\sin E_n - M}{1 - e\cos E_n}, \\
\nu &= 2\operatorname{atan2}\!\left(\sqrt{1 + e}\sin\frac{E}{2},\ \sqrt{1 - e}\cos\frac{E}{2}\right), \qquad \lambda_s = \nu + \varpi
\end{aligned} \tag{1.7}
$$

ケプラー楕円軌道に伴う太陽距離逆二乗因子 $(a/r)^2$、大気上端入射フラックス $S_{\mathrm{TOA}}$ および太陽赤緯 $\delta$ は次式で与えられる：

$$
\begin{aligned}
\left(\frac{a}{r}\right)^2 &= \left[\frac{1 + e\cos\nu}{1 - e^2}\right]^2, \\
S_{\mathrm{TOA}} &= S_0\left(\frac{a}{r}\right)^2, \\
\sin\delta &= \sin\varepsilon\sin\lambda_s
\end{aligned} \tag{1.8}
$$

緯度 $\phi$・経度 $\lambda$ における地方時角 $H$（正午で $0$、東西対称に $[-\pi, \pi]$ へ折り返す）および瞬間太陽天頂角余弦 $\mu_0$（`diurnal_cycle = true`）は次式で評価する：

$$
\begin{aligned}
H &= \operatorname{atan2}\!\Big(\sin(2\pi f_{\mathrm{day}} + \lambda - \pi),\ \cos(2\pi f_{\mathrm{day}} + \lambda - \pi)\Big), \\
\mu_0(\phi, \lambda, t) &= \max\!\big(0,\ \sin\phi\sin\delta + \cos\phi\cos\delta\cos H\big)
\end{aligned} \tag{1.9}
$$

日周変化を無効化した場合（`diurnal_cycle = false`）には、日出・日没の半日長時角 $h_0$（極昼で $\pi$、極夜で $0$）を用いて 24 時間平均の太陽天頂角余弦 $\bar{\mu}_0$ を解析積分で与える：

$$
\begin{aligned}
h_0 &= \arccos\!\big(\operatorname{clamp}(-\tan\phi\tan\delta, -1, 1)\big), \\
\bar{\mu}_0(\phi, t) &= \max\!\left(0,\ \frac{h_0\sin\phi\sin\delta + \cos\phi\cos\delta\sin h_0}{\pi}\right)
\end{aligned} \tag{1.10}
$$

---

## 2. 空間離散化：SCVT ボロノイ親格子・埋め込み CRM・鉛直 STF 座標

### 2.1 正二十面体 SCVT ボロノイ格子と Arakawa C-Grid 幾何 (`src/aoba/scvt_mesh.py`)

水平親格子には極特異点のない準一様球面重心ボロノイ格子 (Spherical Centroidal Voronoi Tessellation: SCVT; Ringler et al., 2008, 2010) を採用する。正二十面体を単位球面上で細分化レベル `glevel` $= g$ 回再帰分割し、解像度に応じた Lloyd 反復スケジュール（`_default_lloyd_iters`：$g \le 7$ で 10 回、$g = 8$ で 4 回、$g \ge 9$ で 2 回；単独 `build_scvt_mesh` 呼び出しの既定値は 12 回）により母点を各ボロノイ多角形の球面重心へ収束させる。総セル数 $N_c$（12 個の五角形と $N_c - 12$ 個の六角形）、双対三角形数 $N_v$、エッジ数 $N_e$ および単位球面三角形 $(\mathbf{a}, \mathbf{b}, \mathbf{c})$ の厳密面積 $A_\triangle$（Eriksson の公式）は次式で与えられる：

$$
\begin{aligned}
N_c &= 10\cdot 4^g + 2, \qquad N_v = 2N_c - 4, \qquad N_e = 3N_c - 6, \\
A_\triangle(\mathbf{a},\mathbf{b},\mathbf{c}) &= 2\operatorname{atan2}\!\Big(|\mathbf{a}\cdot(\mathbf{b}\times\mathbf{c})|,\ \max\big(1 + \mathbf{a}\cdot\mathbf{b} + \mathbf{b}\cdot\mathbf{c} + \mathbf{c}\cdot\mathbf{a},\ 10^{-15}\big)\Big)
\end{aligned} \tag{2.1}
$$

各ボロノイ多角形セル $c$ は母点 $\mathbf{r}_c$ を中心として双対頂点および辺中点 $\mathbf{r}_e$ を結ぶ $2\deg(c)$ 個の球面小三角形 $(\mathbf{r}_c, \mathbf{v}_{\mathrm{start},e}, \mathbf{r}_e)$ と $(\mathbf{r}_c, \mathbf{r}_e, \mathbf{v}_{\mathrm{end},e})$ に分割され、Eriksson の球面過剰面積の総和として厳密なセル面積 $A_c$ が定義されることにより、全球表面積および離散ガウスの発散定理が `float64` 計算機精度まで厳密に閉じる：

$$
N_{\mathrm{Lloyd}}(g) = \begin{cases} 10, & g \le 7, \\ 4, & g = 8, \\ 2, & g \ge 9, \end{cases} \qquad A_c = R_E^2 \sum_{e \in E(c)} \Big[A_\triangle(\mathbf{r}_c, \mathbf{v}_{\mathrm{start},e}, \mathbf{r}_e) + A_\triangle(\mathbf{r}_c, \mathbf{r}_e, \mathbf{v}_{\mathrm{end},e})\Big], \qquad \sum_{c=1}^{N_c} A_c = 4\pi R_E^2 \tag{2.1a}
$$

各エッジ $e$ は隣接セル $(c_0, c_1)$ と双対頂点 $(v_0, v_1)$ を結び、単位法線 $\mathbf{n}_e$（$c_0\to c_1$）と単位接線 $\mathbf{t}_e = \mathbf{r}_e\times\mathbf{n}_e$ が厳密に直交する。セル中心間の大円距離 $d_e$、ボロノイ辺長 $l_e$、およびエッジ菱形面積 $A_e$（両隣接セルへのカイト重み $w_{c,e} = \frac{1}{4}d_e l_e$ へ均等分配）は次式で定義される：

$$
\begin{aligned}
d_e &= R_E\arccos(\mathbf{r}_{c_0}\cdot\mathbf{r}_{c_1}), \\
l_e &= R_E\arccos(\mathbf{v}_0\cdot\mathbf{v}_1), \\
A_e &= \frac{1}{2}\,d_e l_e
\end{aligned} \tag{2.2}
$$

スカラー量および質量はセル中心に、法線風速 $u_e$ はエッジ中点に配置する直交 Arakawa C-grid を採る（選択可能な `"a"` および `"ac"` 水平離散化の詳細は第 8 節参照）。超パラメタリゼーション構成では各親セル内に任意の水平格子間隔 $\Delta x = \Delta y$（`crm_dx`、既定 $2\ \mathrm{km}$）およびカラム数（`crm_nx` $\times$ `crm_ny`、既定 $32 \times 1$）をもつ 2D/3D 周期 CRM を埋め込み、独立した陸面サブグリッドタイルと結合する（MAML、既定 `crm_sfc_tiles = 8`、`crm_sfc_tiles = 0` 時は全 CRM カラムと 1 対 1 対応）。

SCVT ボロノイ格子上の Arakawa C-grid には以下の利点と数値的制約があり、AOBA ではそれぞれの制約に対応する数値安定化策を組み込んでいる。
- 利点：
  1. 極特異点の排除と準一様解像度：緯度経度格子のような極域での子午線収束が存在しないため、極フィルタを要さず全球で均一な CFL 時間刻みを維持できる。
  2. 厳密直交性と大域保存性：ボロノイ辺と母点間線分が直交するため、有限体積発散および水平気圧傾度力が 2 次精度で簡潔に記述でき、離散ガウスの発散定理（$\sum_i A_i (\nabla\cdot F)_i \equiv 0$）が厳密に成立する。
  3. 重力波分散特性と厳密エネルギー保存：Arakawa C-grid はロスビー変形半径に対して良好な等方重力波分散特性を持ち、歪対称 TRiSK コリオリ重み（式 2.5）により定常地衡流モードと運動エネルギー保存を両立できる（Thuburn et al., 2009; Ringler et al., 2010）。
  4. 局所細分化への拡張性：重心ボロノイ分割は密度関数の導入によりハンギングノードなしに滑らかな可変解像度格子へ拡張できる。
- 欠点および AOBA における対処：
  1. 自由度比不整合に伴う数値計算モード（Thuburn, 2008; Gassmann, 2011）：六角形格子では質量自由度 $N_c$ に対しエッジ速度自由度が $N_e \approx 3 N_c$、双対三角形の渦度自由度が $N_v \approx 2 N_c$ と 2 倍過剰になり、格子スケールに偽の慣性重力・ロスビー計算モード（Hollingsworth 型の不安定や停滞渦度モード）が生じ得る。AOBA では厳密歪対称 TRiSK 重み（および精密計量 `"ac"` A/C ハイブリッド離散化）に加え、力学ステップでスケール選択的な 4 階超粘性拡散および発散減衰（第 8.2 節）を作用させて格子スケール雑音を抑止している。
  2. 接線風速再構成の局所 1 次精度と五角形インプリンティング（Peixoto, 2016; Gassmann, 2018）：12 個の五角形セル近傍やボロノイ辺中点と母点間線分中点が厳密一致しない箇所では、TRiSK 接線風速再構成の打ち切り誤差が局所的に 1 次精度へ低下する。AOBA では式 (2.1a) の Lloyd SCVT 緩和を施して母点とボロノイ重心を一致させ、格子歪みとインプリンティングを最小化している。
  3. 非構造間接参照によるメモリアクセス負荷：規則構造格子に比べエッジ–セル間や TRiSK 10 近傍ステンシルの間接ギャザー・スキャッタが増加するため、`_spherical_hilbert_order` が単位球面座標を 6 つの立方球面へ投影し、等角写像 $\xi = \frac{1}{2}(1 + \frac{4}{\pi}\arctan u)$, $\eta = \frac{1}{2}(1 + \frac{4}{\pi}\arctan v)$ により $2^{16} \times 2^{16}$ 整数格子へ写したのち 32 bit 2D Hilbert 曲線インデックス $h_{32}$ を生成し、ボロノイセル・双対頂点・エッジ中点を 64 bit キー `(face << 32) | h32` に沿って連続配列することで（中央値 $|c_1 - c_0| \approx 3$）、GPU L1/L2 キャッシュ局所性を最大化しつつ全水平演算子をバッチ化テンソル演算および融合 Metal/CUDA カーネルで実装している。

![図 2.1: 水平 SCVT-CRM マルチスケール格子と鉛直 Charney-Phillips スタッガリング](assets/fig_02_grid_staggering.svg)

### 2.2 離散 SCVT 演算子・厳密歪対称 TRiSK 重み・風速再構成

SCVT 上のセル中心発散 $(\nabla\cdot F)_i$ および双対頂点渦度 $\zeta_v$ は、球面全域で厳密保存を満たす有限体積形式で定義される（Ringler et al., 2010）：

$$
\begin{aligned}
(\nabla\cdot F)_i &= \frac{1}{A_i}\sum_{e\in E(i)} s_{i,e}\,l_e F_e, \\
\zeta_v &= \frac{1}{A_v}\sum_{e\in E(v)} s_{v,e}\,d_e u_e
\end{aligned} \tag{2.3}
$$

これらを用いたエッジ上のベクトルラプラシアン $(\nabla^2 u)_e$ およびセル中心スカラーラプラシアン $(\nabla^2 \phi)_i$ は次式で与えられる：

$$
\begin{aligned}
(\nabla^2 u)_e &= \frac{(\nabla\cdot u)_{c_1} - (\nabla\cdot u)_{c_0}}{d_e} - \frac{\zeta_{v_1} - \zeta_{v_0}}{\max(l_e, 100)}, \\
(\nabla^2 \phi)_i &= \nabla\cdot\!\left(\frac{\phi_{c_1}-\phi_{c_0}}{d_e}\right)
\end{aligned} \tag{2.4}
$$

ここで $A_i, A_v$ はセルおよび双対三角形の球面面積、$s_{i,e}\in\{+1,-1\}$ はセル外向き法線符号、$s_{v,e}\in\{+1,-1\}$ は頂点周りの反時計回り循環符号である。接線風速を再構成する TRiSK 重み $w_{e,e'}$（Thuburn et al., 2009; Ringler et al., 2010, Eq. 23）は、各セル $i\in\{c_0, c_1\}$ 周りのカイト面積比 $R_{i,v}/A_i$ の累積和 $t_{e,e'}$ から素の重み $w_{e,e'}^{\mathrm{raw}}$ を構築したのち、コリオリ力による運動エネルギー生成が浮動小数点精度まで厳密ゼロ（歪対称性）となるよう次式で反対称化する：

$$
\begin{aligned}
w_{e,e'}^{\mathrm{raw}} &= s_{i,e}\,s_{i,e'}\,t_{e,e'}\,\frac{l_{e'}}{d_e}, \\
w_{e_1,e_2} &= \frac{g_{e_1} w_{e_1,e_2}^{\mathrm{raw}} - g_{e_2} w_{e_2,e_1}^{\mathrm{raw}}}{2 g_{e_1}}, \qquad g_e = l_e d_e \implies l_{e_1}d_{e_1}w_{e_1,e_2} + l_{e_2}d_{e_2}w_{e_2,e_1} = 0
\end{aligned} \tag{2.5}
$$

セル中心の東西・南北水平風 $(u_i, v_i)$ の再構成（Perot, 2000; Ringler et al., 2010, Eq. 29）およびセル中心風傾向からエッジ法線風速 $v_e$ への射影は次式による：

$$
\begin{aligned}
(u_i, v_i) &= \frac{1}{A_i}\sum_{e\in E(i)} \frac{1}{2}\,d_e l_e u_e \big(\mathbf{n}_e\cdot\hat{\mathbf{e}}_\lambda,\ \mathbf{n}_e\cdot\hat{\mathbf{e}}_\phi\big), \\
v_e &= \frac{1}{2}\Big[(u_{c_0}+u_{c_1})(\mathbf{n}_e\cdot\hat{\mathbf{e}}_\lambda) + (v_{c_0}+v_{c_1})(\mathbf{n}_e\cdot\hat{\mathbf{e}}_\phi)\Big]
\end{aligned} \tag{2.6}
$$

### 2.3 `Earth2014` 地形集約と Lott–Miller サブグリッド山岳テンソル

5 分角（$2160\times 4320$）の `Earth2014` データ（`SUR2014`, `ICE2014`, `TBI2014`, `BED2014`; Hirt & Rexer, 2015）を $\cos\phi$ 面積重み付きで最近傍ボロノイセルへ集約する。海洋率 $f_{\mathrm{ocn}} \ge 0.5$ のセルを海洋 (`SURF_OCEAN=0`)、それ以外で氷床率 $f_{\mathrm{ice}} \ge f_{\mathrm{land}}$ を大陸氷床 (`SURF_ICESHEET=2`)、残余を陸面 (`SURF_LAND=1`) と分類する。平均標高 $z_{\mathrm{topo}}$ および岩盤標高 $z_{\mathrm{bed}}$ に加え、セル内の非海洋画素における最小標高 $z_{\min,\mathrm{land}}$（海洋セルや未定義セルでは $z_{\mathrm{topo}}$）を抽出し、Priority-Flood 河川流路網および閉鎖盆地・氾濫原浸水解析（第 7 節）の谷底標高として用いる。高解像地形の局所勾配 $(h_x, h_y)$ に対する 2 次勾配テンソル不変量 $(K, M, L)$ から、Lott & Miller (1997, App. A) のサブグリッド山岳標準偏差 $\mu$、山脈主軸方位角 $\psi$、異方性比 $\gamma$（$\gamma=1$ で等方、$\gamma\to 0$ で線状山脈）および平均二乗平方根勾配 $\sigma$ を算出する：

$$
\begin{aligned}
K &= \frac{1}{2}\big(\overline{h_x^2} + \overline{h_y^2}\big), \qquad M = \frac{1}{2}\big(\overline{h_x^2} - \overline{h_y^2}\big), \qquad L = \overline{h_x h_y}, \\
\mu &= \sqrt{\max(\overline{h^2} - \bar{h}^2, 0)}, \qquad \psi = \frac{1}{2}\operatorname{atan2}(L, M), \\
\gamma &= \sqrt{\frac{\max(K - \sqrt{M^2+L^2},\ 0)}{\max(K + \sqrt{M^2+L^2},\ 10^{-12})}}, \qquad \sigma = \sqrt{\overline{h_x^2} + \overline{h_y^2}}
\end{aligned} \tag{2.7}
$$

解像地形 $z_{\mathrm{topo}}$ には格子スケール急勾配による気圧傾度誤差を防ぐため、陸域上で 2 回の加重ラプラシアン平滑化を適用する：

$$
z_i^{(m+1)} = 0.75\,z_i^{(m)} + \frac{0.25}{\deg(i)}\sum_{j\in N(i)} z_j^{(m)} \qquad (m = 0, 1) \tag{2.8}
$$

ここで $N(i)$ はセル $i$ の隣接セル集合、$\deg(i) \in \{5, 6\}$ は隣接セル数である。

### 2.4 Charney–Phillips 鉛直格子・ハイブリッド伸長・Klemp STF 座標・スポンジ層 (`src/aoba/vertical_grid.py`)

鉛直方向には親格子・CRM 共通の Charney–Phillips スタッガード格子を採用し、鉛直速度 $w$ および層界面高度 $z_w$ を $N_z + 1$ 半レベルに、密度・気圧・水平風・湿潤仮温位・トレーサを $N_z$ 全レベル中心 $z_{c,k} = \frac{1}{2}(z_{w,k}+z_{w,k+1})$ に配置する。基準計算鉛直座標 $\zeta$ の層厚 $\Delta\zeta_k$（`float64` 初期化、既定 $N_z = 64$, $z_{\mathrm{top}} = 90\ \mathrm{km}$, $\Delta z_{\min} = 60\ \mathrm{m}$）は境界層と対流圏・成層圏・中間圏の解像度を両立するハイブリッドべき乗則（下層を $s^{1.35}$ で緩やかに、上層を $s^{4.2}$ で急峻に伸長）で決定する：

$$
\begin{aligned}
s_k &= \frac{k}{\max(N_z - 1, 1)}, \qquad S_k = 0.38\,s_k^{1.35} + 0.62\,s_k^{4.2}, \\
\Delta\zeta_k &= \Delta z_{\min} + \frac{z_{\mathrm{top}} - N_z \Delta z_{\min}}{\sum_{j=0}^{N_z-1} S_j}\,S_k
\end{aligned} \tag{2.9}
$$

山岳上の水平気圧傾度力誤差を抑えつつ高度 $24\ \mathrm{km}$ 以高の成層圏・中間圏座標面を完全に平坦に保つため、減衰上限高度 $z_{\mathrm{atten}} = \min(z_{\mathrm{top}}, 24\ \mathrm{km})$ に対して Klemp (2011, Eqs. 4 & 7) の余弦べき乗減衰関数 $A(\zeta_w)$ と最小層厚圧縮保護（$\gamma_{\min} = 0.20$）を組み合わせた平滑化地形追従座標 (STF) を構成する（既定指数 $p =$ `terrain_scale_exp` $= 1.5$）：

$$
\begin{aligned}
z_{\mathrm{atten}} &= \min(z_{\mathrm{top}},\ 24000\ \mathrm{m}), \qquad A(\zeta_w) = \left[\cos\!\left(\frac{\pi}{2}\,\min\!\left(\frac{\zeta_w}{z_{\mathrm{atten}}},\ 1\right)\right)\right]^{2p}, \\
z_{w,k} &= \max\!\Big(\zeta_{w,k} + A(\zeta_{w,k})h_s,\ z_{w,k-1} + \gamma_{\min}\Delta\zeta_{c,k-1}\Big)
\end{aligned} \tag{2.10}
$$

剛体上端境界での内部重力波反射を抑えるため、上限制限された実効スポンジ底面 $z_{\mathrm{sp,eff}} = \min(z_{\mathrm{sponge\_base}}, 0.86\,z_{\mathrm{top}})$（既定 `z_sponge_base = 64 km`）以高に $\sin^2$ 型レイリー減衰率 $\gamma_r(\zeta)$ を適用する（最小減衰時定数 $\tau_{\mathrm{sp,min}} = 900\ \mathrm{s}$）。さらに高上端構成（$z_{\mathrm{top}} > 32\ \mathrm{km}$）では、平均水平循環を過度に減速させずに剛体上端での波動反射を吸収するため、鉛直速度 $w$ に対してのみ $z_{\mathrm{sp},w} = \min(z_{\mathrm{sponge\_base}}, 0.72\,z_{\mathrm{top}})$ 以高に陰的鉛直波動吸収層（$\tau_{w,\min} = 10\ \mathrm{s}$; Klemp et al., 2008, Eq. 12）を重畳する：

$$
\begin{aligned}
z_{\mathrm{sp,eff}} &= \min(z_{\mathrm{sponge\_base}},\ 0.86\,z_{\mathrm{top}}), \\
\gamma_r(\zeta) &= \frac{1}{\tau_{\mathrm{sp,min}}}\sin^2\!\left(\frac{\pi}{2}\,\operatorname{clamp}\!\left(\frac{\zeta - z_{\mathrm{sp,eff}}}{\max(z_{\mathrm{top}} - z_{\mathrm{sp,eff}}, 1)},\ 0,\ 1\right)\right), \\
\gamma_{r,w}(\zeta_w) &= \max\!\left(\gamma_r(\zeta_w),\ \frac{\mathbb{I}[z_{\mathrm{top}} > 32\ \mathrm{km}]}{\tau_{w,\min}}\sin^2\!\left(\frac{\pi}{2}\,\operatorname{clamp}\!\left(\frac{\zeta_w - z_{\mathrm{sp},w}}{\max(z_{\mathrm{top}} - z_{\mathrm{sp},w}, 1)},\ 0,\ 1\right)\right)\right)
\end{aligned} \tag{2.11}
$$

高上端構成（$z_{\mathrm{top}} > 32\ \mathrm{km}$）の埋め込み周期 CRM に対しては、親格子平均場を損なうことなく $1/\sqrt{\rho}$ 増幅を受ける捕捉対流重力波を吸収するため、$z_{\mathrm{crm,sp}} = \min(z_{\mathrm{sponge\_base}}, 26{,}000\ \mathrm{m})$ 以高で親格子スポンジとの最大値をとる専用の摂動専用上部重力波吸収プロファイル `crm_sponge_w`（$\tau_{\mathrm{crm},w} = 20\ \mathrm{s}$）および `crm_sponge_c`（$\tau_{\mathrm{crm},c} = 90\ \mathrm{s}$）を定義する：

$$
\begin{aligned}
z_{\mathrm{crm,sp}} &= \min(z_{\mathrm{sponge\_base}},\ 26000\ \mathrm{m}), \\
\gamma_{\mathrm{crm},w}(\zeta_w) &= \max\!\left(\gamma_{r,w}(\zeta_w),\ \frac{\mathbb{I}[z_{\mathrm{top}} > 32\ \mathrm{km}]}{20\ \mathrm{s}}\sin^2\!\left(\frac{\pi}{2}\,\operatorname{clamp}\!\left(\frac{\zeta_w - z_{\mathrm{crm,sp}}}{\max(z_{\mathrm{top}} - z_{\mathrm{crm,sp}}, 1)},\ 0,\ 1\right)\right)\right), \\
\gamma_{\mathrm{crm},c}(\zeta_c) &= \max\!\left(\gamma_r(\zeta_c),\ \frac{\mathbb{I}[z_{\mathrm{top}} > 32\ \mathrm{km}]}{90\ \mathrm{s}}\sin^2\!\left(\frac{\pi}{2}\,\operatorname{clamp}\!\left(\frac{\zeta_c - z_{\mathrm{crm,sp}}}{\max(z_{\mathrm{top}} - z_{\mathrm{crm,sp}}, 1)},\ 0,\ 1\right)\right)\right)
\end{aligned} \tag{2.11a}
$$

---

## 3. 湿潤圧縮性熱力学と混合相飽和調節

### 3.1 圧縮性状態方程式と凝結物荷重 (`src/aoba/thermodynamics.py`)

圧縮性非静力学力学コアは乾燥空気密度 $\rho_d$ と湿潤仮温位 $\theta_m$ を基本状態量として予報し（Skamarock et al., 2012, Eqs. 5–6）、水蒸気混合比 $q_v$ から無次元密度温位比 $\xi$ およびエクスナー関数 $\Pi$ を次式で診断する：

$$
\theta_m = \theta\left(1 + \frac{R_v}{R_d} q_v\right), \qquad \xi = \max\!\left(\frac{R_d\rho_d\theta_m}{p_0},\ 10^{-8}\right), \qquad \Pi = \xi^{R_d / c_{vd}} \tag{3.1}
$$

これらから全気圧 $p$ および絶対温度 $T$ が次式で診断される：

$$
p = p_0\,\xi^{\gamma_d} = p_0\,\xi\,\Pi, \qquad T = \frac{\Pi\,\theta_m}{1 + (R_v / R_d)\max(q_v, 0)}, \qquad \gamma_d = \frac{c_{pd}}{c_{vd}} \approx 1.400 \tag{3.2}
$$

鉛直浮力および気圧傾度項に入る総湿潤密度 $\rho_{\mathrm{tot}}$ には水蒸気および全凝結水（雲水 $q_c$、雲氷 $q_i$、降水 $q_p$）の荷重が含まれる：

$$
\rho_{\mathrm{tot}} = \rho_d\left(1 + q_v + q_c + q_i + q_p\right) \tag{3.3}
$$

### 3.2 飽和水蒸気圧・混合相分配・飽和微分

液面および氷面に対する飽和水蒸気圧 $e_{sw}(T)$（Bolton, 1980, Eq. 10）および $e_{si}(T)$（Murray, 1967）を次式で計算する：

$$
e_{sw}(T) = 611.2\exp\!\left(\frac{17.67(T - 273.15)}{T - 29.65}\right), \qquad e_{si}(T) = 611.2\exp\!\left(\frac{21.8745584(T - 273.15)}{T - 7.66}\right) \tag{3.4}
$$

$T_{00n} = 240.15\ \mathrm{K}$ から $T_{0n} = 273.16\ \mathrm{K}$ の混合相域では区分線形液相割合 $\omega_n(T)$ により混合相飽和混合比 $q_{\mathrm{sat}}(T, p)$ および厳密な温度微分 $\partial q_{\mathrm{sat}}/\partial T$ を与える（Khairoutdinov & Randall, 2003, Eqs. A8–A14）：

$$
\omega_n(T) = \operatorname{clamp}\!\left(\frac{T - T_{00n}}{T_{0n} - T_{00n}},\ 0,\ 1\right), \qquad q_{sx}(T, p) = \frac{\varepsilon_w e_{sx}(T)}{\max(p - e_{sx}(T),\ 0.05 p)}, \qquad q_{\mathrm{sat}} = \omega_n q_{sw} + (1 - \omega_n) q_{si} \tag{3.5}
$$

### 3.3 エンタルピー保存 Newton–Raphson 飽和調節と RCEMIP 初期プロファイル

液氷相当温度 $T_{li}$ および総非降水水分 $q_n = q_v + q_c + q_i$ を保存したまま、過飽和格子（$q_n > q_{\mathrm{sat}}(T_{li}, p)$）における飽和平衡温度 $T$ は以下のエンタルピー残差方程式の根として定義される：

$$
\begin{aligned}
T_{li} &= T - \frac{L_{v0} q_c + L_{s0} q_i}{c_{pd}}, \\
L_{\mathrm{eff}}(T) &= \omega_n(T) L_{v0} + \big(1 - \omega_n(T)\big) L_{s0}, \\
f(T) &= T - T_{li} - \frac{L_{\mathrm{eff}}(T)}{c_{pd}}\max\!\big(q_n - q_{\mathrm{sat}}(T, p),\ 0\big) = 0
\end{aligned} \tag{3.6}
$$

6 回の減衰ベクトル化 Newton–Raphson 反復（`n_steps = max(n_iter, 6)`）により $f(T) = 0$ を解く際、混合相遷移帯の潜熱勾配をヤコビアン $f'(T)$ に厳密に含め、各反復ステップを $\Delta T \in [-40, +40]\ \mathrm{K}$ に制限しつつ物理的エンタルピー根区間 $[T_{li},\ T_{li} + (L_{s0}/c_{pd})q_n]$ 内に解を拘束する：

$$
\begin{aligned}
f'(T) &= 1 + \frac{L_{\mathrm{eff}}(T)}{c_{pd}}\frac{\partial q_{\mathrm{sat}}}{\partial T} - \frac{\mathbf{1}_{(T_{00n}, T_{0n})}(L_{v0} - L_{s0})}{c_{pd}(T_{0n} - T_{00n})}\,q_{\mathrm{cond}}, \\
\Delta T^{(m)} &= \operatorname{clamp}\!\left(\frac{f(T^{(m)})}{\max(f'(T^{(m)}), 1)},\ -40,\ 40\right), \qquad T^{(m+1)} = \operatorname{clamp}\!\left(T^{(m)} - \Delta T^{(m)},\ T_{li},\ T_{li} + \frac{L_{s0}}{c_{pd}}q_n\right)
\end{aligned} \tag{3.7}
$$

収束後、凝結総量 $q_{\mathrm{cond}}$ と各相混合比 $(q_v, q_c, q_i)$ を次式で確定する：

$$
\begin{aligned}
q_{\mathrm{cond}} &= \max\!\big(q_n - q_{\mathrm{sat}}(T, p),\ 0\big), \\
q_v &= q_n - q_{\mathrm{cond}}, \qquad q_c = \omega_n(T)\,q_{\mathrm{cond}}, \qquad q_i = \big(1 - \omega_n(T)\big)\,q_{\mathrm{cond}}
\end{aligned} \tag{3.8}
$$

理想化放射対流平衡実験向けには、Wing et al. (2018, Sec. 3.2.3, Eqs. 2–5 & Table 2) の RCEMIP 解析湿潤静水圧初期プロファイル（対流圏界面 $z_t = 15\ \mathrm{km}$、仮温度減率 $\Gamma = 6.7 \times 10^{-3}\ \mathrm{K\ m^{-1}}$、水蒸気スケールハイト $z_{q1} = 4\ \mathrm{km}, z_{q2} = 7.5\ \mathrm{km}$、上部比湿 $q_t = 10^{-14}\ \mathrm{kg\ kg^{-1}}$、地表気圧 $p_{\mathrm{sfc}} = 1014.8\ \mathrm{hPa}$）を `rcemip_analytic_sounding` として次式で与える：

$$
\begin{aligned}
q_{\mathrm{spec}}(z) &= \begin{cases} q_0\exp\!\left(-\dfrac{z}{z_{q1}}\right)\exp\!\left[-\left(\dfrac{z}{z_{q2}}\right)^2\right], & z \le z_t, \\ q_t, & z > z_t, \end{cases} \\
T_v(z) &= \begin{cases} T_{v0} - \Gamma z, & z \le z_t, \\ T_{vt}, & z > z_t, \end{cases} \qquad T(z) = \frac{T_v(z)}{1 + 0.608\,q_{\mathrm{spec}}(z)}, \\
p(z) &= \begin{cases} p_{\mathrm{sfc}}\left[\max\!\left(\dfrac{T_{v0} - \Gamma z}{T_{v0}},\ 10^{-4}\right)\right]^{g/(R_d \Gamma)}, & z \le z_t, \\ p_t\exp\!\left(-\dfrac{g(z - z_t)}{R_d T_{vt}}\right), & z > z_t, \end{cases} \qquad q_v(z) = \frac{q_{\mathrm{spec}}(z)}{\max(1 - q_{\mathrm{spec}}(z),\ 0.5)}
\end{aligned} \tag{3.9}
$$

ここで $q_0$ は $\mathrm{SST} = 295, 300, 305\ \mathrm{K}$ でそれぞれ $0.01200, 0.01865, 0.02400\ \mathrm{kg\ kg^{-1}}$（それ以外の $\mathrm{SST}$ では相対湿度 $80\%$ の $q_0 = 0.80\,\varepsilon_w e_{sw}(\mathrm{SST})/(p_{\mathrm{sfc}} - e_{sw}(\mathrm{SST}))$）、$T_{v0} = \mathrm{SST}(1 + 0.608\,q_0)$, $T_{vt} = T_{v0} - \Gamma z_t$, $p_t = p_{\mathrm{sfc}}(T_{vt}/T_{v0})^{g/(R_d\Gamma)}$ である。全レベルおよび半レベルで $(p, T, q_v)$ から $\theta_m = (T/\Pi)(1 + (R_v/R_d)q_v)$ と $\rho_d = p/[R_d T(1 + (R_v/R_d)q_v)]$ を厳密静水圧平衡で初期化する。

### 3.4 汎用異格子表面種別整合水平補間・静水圧鉛直リスタート再構成 (`scripts/run_aoba.py`)

チェックポイント再開時には、水平解像度 (`glevel`)・鉛直層数および上端高度 (`nz`, `z_top`)・CRM サブグリッド構成 (`crm_nx`, `crm_ny`)・海洋格子 (`ocean_glevel`, `ocean_nz`) の任意の組合せ変更を横断して、第 11 節（式 11.3）の年次動的氷床 STF 鉛直再補間と補完的に機能する汎用異格子リスタート再マッピングを適用する。

大気水平写像では、`_build_surface_aware_remap_idx` が旧格子・新格子の全セルを表面種別 $s \in \{0\ (\text{海洋}),\ 1\ (\text{陸面}),\ 2\ (\text{氷床})\}$ に分割し、`float64` 3 次元単位球面 `cKDTree` により同一種別内で最近傍探索を行う（旧格子に氷床が存在しない場合の氷床ターゲットは陸面 $s = 1$ にフォールバックし、それ以外は全体最近傍を用いる）ことで、海岸線や氷床縁辺を跨ぐ気温・水蒸気混合を防止する。空間充填曲線による配列順置換などで `nc_old == nc_new` の 1 対 1 全単射 $\pi$ が成立する場合には、`_build_same_res_edge_perm` が旧セル座標の `ConvexHull` から双対位相（`c0_old < c1_old`）を再構築し、無順序セル対 $(\min(\pi(c_0), \pi(c_1)), \max(\pi(c_0), \pi(c_1)))$ の一致により厳密なエッジ置換添字を復元し、$\pi(c_{0,\mathrm{new}}) < \pi(c_{1,\mathrm{new}})$ なら $+1$、逆向きなら $-1$ の符号 $s_e$ をエッジ法線風速 $u_e$ に乗じる（水平解像度変更時はセル中心風速を補間したのちエッジへ再射影する）。

鉛直方向では、`_remap_thermo_columns` が `float64` で $(p_{\mathrm{old}}, T_{\mathrm{old}})$ を診断し、$(\ln p, T, q_v, q_c, q_i, q_p)$ を幾何高度 $z_c$ 上で区分線形補間する。粗格子山岳の谷間など旧格子最下端より低い領域（$z < z_{\mathrm{bot,old}}$）では、凝結物を零としたうえで標準対流圏減率 $0.0065\ \mathrm{K\ m^{-1}}$ で下方外挿し、下方静水圧積分により谷底の衝撃波を防止する。旧モデル上端以高（$z > z_{\mathrm{top,old}}$）では、`_stratosphere_temp_extension` が米国標準大気 (U.S. Standard Atmosphere, 1976) の区分線形温度オフセット $\Delta T_{\mathrm{US76}}(z) - \Delta T_{\mathrm{US76}}(z_{\mathrm{top,old}})$ を用いて成層圏・中間圏へ連続外挿し、乾燥水蒸気 $q_v \in [10^{-7}, 4 \times 10^{-6}]\ \mathrm{kg\ kg^{-1}}$・凝結物零を与える。さらに水平格子変更時（`rebalance_hydrostatic = True`）には、全層にわたり HEVI 力学コアと整合する離散台形静水圧平衡を課して上端音響衝撃を除去し、旧上端以高の水平風はスケールハイト $12\ \mathrm{km}$ の指数減衰で漸減させる：

$$
\begin{aligned}
\Delta T_{\mathrm{US76}}(z) &= \begin{cases}
0, & z \le 20\ \mathrm{km}, \\
0.0010\,(z - 20000), & 20 < z \le 32\ \mathrm{km}, \\
12.0 + 0.0028\,(z - 32000), & 32 < z \le 47\ \mathrm{km}, \\
54.0, & 47 < z \le 51\ \mathrm{km}, \\
54.0 - 0.0028\,(z - 51000), & 51 < z \le 71\ \mathrm{km}, \\
\max\!\big(-2.0 - 0.0020\,(z - 71000),\ -32.0\big), & z > 71\ \mathrm{km},
\end{cases} \\
T_{\mathrm{below}}(z) &= \operatorname{clamp}\!\big(T_{\mathrm{old},0} + 0.0065\,(z_{\mathrm{bot,old}} - z),\ 180,\ 330\big), \\
T_{\mathrm{above}}(z) &= \operatorname{clamp}\!\big(T_{\mathrm{old,top}} + \Delta T_{\mathrm{US76}}(z) - \Delta T_{\mathrm{US76}}(z_{\mathrm{top,old}}),\ 180,\ 285\big), \\
p_k^{\mathrm{dn}} &= p_{k+1}\exp\!\left(\frac{g(z_{k+1} - z_k)}{R_d\,\overline{T}_{v,k+1/2}}\right), \qquad p_k^{\mathrm{rebal}} = \frac{p_{k-1} - \frac{1}{2}g\,\Delta z_k\,\rho_{\mathrm{tot},k-1}}{1 + \frac{1}{2}g\,\Delta z_k\,\dfrac{1 + q_{\mathrm{tot},k}}{R_d T_k\big(1 + (R_v/R_d)q_{v,k}\big)}}, \\
\rho_{d,k} &= \frac{p_k}{R_d T_k\big(1 + (R_v/R_d)q_{v,k}\big)}, \qquad \theta_{m,k} = \frac{p_0}{R_d \rho_{d,k}}\left(\frac{p_k}{p_0}\right)^{1/\gamma_d}, \qquad \mathbf{u}_{\mathrm{remap}}(z) = \mathbf{u}_{\mathrm{interp}}(z)\exp\!\left(-\frac{\max(z - z_{\mathrm{top,old}},\ 0)}{12000}\right)
\end{aligned} \tag{3.10}
$$

ここで $q_{\mathrm{tot},k} = q_{v,k} + q_{c,k} + q_{i,k} + q_{p,k}$、$\Delta z_k = z_k - z_{k-1}$ であり、$p_k^{\mathrm{rebal}} \le 0.1\,p_{k-1}$ のときは指数静水圧式 $p_{k-1}\exp[-g\Delta z_k / (R_d \overline{T}_{v,k-1/2})]$ にフォールバックする。

3 次元 OGCM 状態量については、`_build_wet_ocean_remap_idx`、`_forward_fill_wet_downward` および `_remap_ocean_3d_field` により、新格子の各海洋セルを球面上で最寄りの表層湿潤ソースセル $i_{\mathrm{wet}}(i)$（$M_{\mathrm{wet},0}^{\mathrm{old}} > 0.5$）へ対応付け、鉛直補間 $\mathcal{I}_z$ の前に最深湿潤層の値を海底地形下の乾燥セル（$k = 1, \dots, N_z^{\mathrm{old}} - 1$）へ下方前方充填したのち、新海底マスク $M_{\mathrm{wet},k,i}^{\mathrm{new}}$ でマスクする：

$$
\tilde{\psi}_{k,i} = \begin{cases} \psi_{k,i_{\mathrm{wet}}(i)}^{\mathrm{old}}, & M_{\mathrm{wet},k,i_{\mathrm{wet}}(i)}^{\mathrm{old}} > 0.5, \\ \tilde{\psi}_{k-1,i}, & M_{\mathrm{wet},k,i_{\mathrm{wet}}(i)}^{\mathrm{old}} \le 0.5, \end{cases} \qquad \psi_{k,i}^{\mathrm{new}} = \mathbb{I}\!\big[M_{\mathrm{wet},k,i}^{\mathrm{new}} > 0.5\big]\,\mathcal{I}_z\!\big(\tilde{\psi}_{\cdot,i};\, z^{\mathrm{old}} \to z^{\mathrm{new}}\big)_k \tag{3.11}
$$

---

---

## 4. 大気放射伝達：選択制スキーム (`rad_scheme`)・3D TICA・サブコラム雲重複

### 4.1 選択制スキーム階層 (`rad_scheme`)

AOBA は `[forcing] rad_scheme` により 4 つの放射伝達スキームを切り替えることができる。全スキームは同一インターフェースで短波直達・散乱（VIS/NIR）・PAR 地表フラックス、長波下向きフラックス、大気上端放射収支（ASR/OLR）および大気放射加熱率を出力する。軌道日射量および日平均太陽天頂角余弦 $\bar{\mu}_0$ は第 1.4 節の式 (1.6)–(1.10) に従う（`src/aoba/coupled_model.py` の `compute_orbital_insolation` はケプラー方程式を 3 回ニュートン反復で解く一方、`src/aoba/radiation.py` の単独関数 `compute_solar_zenith` は 1 次離心率展開 $\lambda_s \approx M + 2e\sin M + \varpi$ を用いる）。

| `rad_scheme` | スペクトル解像度 | 気体吸収・光学物理 | 利点 | 制約・留意点 |
| :--- | :--- | :--- | :--- | :--- |
| `"four_band"` | 4 バンド（SW 2 + LW 2） | Lacis–Hansen $\mathrm{O}_3/\mathrm{H}_2\mathrm{O}$、解析 $\mathrm{CO}_2/\mathrm{H}_2\mathrm{O}$ LW、雲・雪・ダスト | 計算負荷が最小で外部ファイル不要。理想化水惑星・高速プロトタイピングに最適。 | $\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$ および非ダスト 4 種エアロゾルの直接効果を含まず、高 $\mathrm{CO}_2$ 域のバンド重複精度は近似的。 |
| `"ckd"` | 16 バンド / 50 $g$ 点 | 6 SW (18 $g$) + 10 LW (32 $g$)、$\mathrm{H}_2\mathrm{O}, \mathrm{CO}_2, \mathrm{CH}_4, \mathrm{N}_2\mathrm{O}, \mathrm{O}_3, \mathrm{O}_2$、雲・雪・ダスト | 外部テーブル不要で 5 種主要温室効果ガスと水蒸気連続吸収を扱い、速度と精度の均衡が良い。多十年〜多世紀実験の標準。 | 長波雲散乱を省略し、2 気体重複は独立加算近似のため極端な高濃度域では RRTMGP に比べ微小な放射強制力バイアスが残る。 |
| `"ckd_hd"` | 16 基底 / 111 $g$ 点 | 39 SW + 72 LW $g$ 点、Chou LW 雲後方散乱増強、5 種自然＋火山エアロゾル、雪 | 外部テーブル不要のまま長波雲散乱増強と全自然＋火山エアロゾルの帯域光学特性を直接統合（融合 GPU カーネル対応）。 | `ckd` の約 2 倍の放射計算コストを要し、吸収係数は HITRAN 厳密テーブルではなく基底 $g$ 点細分化に基づく。 |
| `"rrtmgp"` *(既定)* | 30 バンド / 240 $g$ 点 | 公式 HITRAN + MT\_CKD 4.1（128 LW + 112 SW）、$\text{CFC-12}_{\mathrm{eq}}$ を含む 10 気体 $(T, \ln p, \eta)$ 補間 | 公式 HITRAN 分光データと 2 気体重複 $\eta$ 補間により CMIP 準拠の最高精度を実現（融合 GPU で高速化）。 | 初回に BSD-3 係数ファイルの自動取得が必要で、放射計算負荷は 4 スキーム中最大。プランク放射は $160\ \mathrm{K}$ 未満（下限 $100\ \mathrm{K}$）で $T^4$ 外挿され、$355\ \mathrm{K}$ 超ではテーブル上限でクランプされる。 |

![図 4.1: 大気放射伝達の物理過程と 4 つの選択制スキーム階層](assets/fig_03_radiation_schemes.svg)

### 4.2 共通 2 ストリーム伝達ソルバ（Toon et al., 1989）(`src/aoba/radiation.py`)

全 4 スキームは、短波に Toon et al. (1989) の $\delta$-Quadrature $2N\times 2N$ 三重対角 2 ストリーム法 (`toon_two_stream_sw`) を、長波に純吸収（$\omega_0 = 0$）線形 $\tau$ 非結合 2 ストリーム掃引法 (`toon_two_stream_lw`) を用いる。内部では上端 $n=0$ から地表面 $n=N-1$ へのトップダウン添字に変換して解く。

短波では各層の光学的厚さ $\tau$・単一散乱アルベド $\omega_0$・非対称因子 $g_0$ に対し、前方散乱ピークを直達光へ繰り込む Joseph, Wiscombe & Weinman (1976) の $\delta$ スケーリング（前方散乱率 $f = g_0^2$）および Quadrature 2 ストリーム係数（拡散余弦 $\mu_1 = 1/\sqrt{3}$; Toon et al., 1989, Table 1）を適用する：

$$
\begin{aligned}
\tau' &= \max\!\big(\tau(1 - \omega_0 g_0^2),\ 10^{-7}\big), \\
\omega' &= \operatorname{clamp}\!\left(\frac{\omega_0(1 - g_0^2)}{1 - \omega_0 g_0^2},\ 0,\ 0.999999\right), \\
g' &= \frac{g_0 - g_0^2}{1 - g_0^2}
\end{aligned} \tag{4.1}
$$

この $\delta$ スケーリング済み光学量から、Quadrature 2 ストリーム係数 $(\gamma_1, \gamma_2, \gamma_3, \gamma_4)$ は次式で与えられる：

$$
\begin{aligned}
\gamma_1 &= \frac{\sqrt{3}}{2}\big[2 - \omega'(1 + g')\big], \qquad \gamma_2 = \frac{\sqrt{3}}{2}\omega'(1 - g'), \\
\gamma_3 &= \frac{1}{2}\big(1 - \sqrt{3}\,g'\mu_0\big), \qquad \gamma_4 = 1 - \gamma_3
\end{aligned} \tag{4.2}
$$

共鳴特異点（$\lambda_{\mathrm{raw},n} \approx \mu_0^{-1}$）近傍では、生固有値 $\lambda_{\mathrm{raw},n}$ を半値幅 $\varepsilon_{\mathrm{res}} = 2\times 10^{-3}\max(\mu_0^{-1}, 1)$ の帯域外へシフトし、$\gamma_{1,s,n} = \sqrt{\lambda_n^2 + \gamma_{2,n}^2}$ を再計算することで $\gamma_{1,s,n}^2 - \gamma_{2,n}^2 \equiv \lambda_n^2$ を桁落ちなく厳密に維持する。半無限層反射率 $\Gamma_n$、累積光学的厚さ $\tau_{c,n}$、同次解基底因子 $(e_{1,n}, e_{2,n}, e_{3,n}, e_{4,n})$ および直達太陽光の特解 $C_n^\pm(\tau)$ は次式で構成する：

$$
\begin{aligned}
\lambda_{\mathrm{raw},n} &= \sqrt{\max(\gamma_{1,n}^2 - \gamma_{2,n}^2,\ 10^{-12})}, \qquad \varepsilon_{\mathrm{res}} = 2\times 10^{-3}\max(\mu_0^{-1},\ 1), \\
\lambda_n &= \begin{cases} \mu_0^{-1} + \operatorname{sgn}(\lambda_{\mathrm{raw},n} - \mu_0^{-1})\,\varepsilon_{\mathrm{res}}, & |\lambda_{\mathrm{raw},n} - \mu_0^{-1}| < \varepsilon_{\mathrm{res}}, \\ \lambda_{\mathrm{raw},n}, & \text{それ以外}, \end{cases} \qquad \gamma_{1,s,n} = \sqrt{\lambda_n^2 + \gamma_{2,n}^2}, \\
\Gamma_n &= \frac{\gamma_{2,n}}{\gamma_{1,s,n} + \lambda_n}, \qquad \tau_{c,n} = \sum_{j=0}^{n-1}\tau'_j, \\
e_{1,n} &= 1 + \Gamma_n e^{-\lambda_n\tau'_n}, \qquad e_{2,n} = 1 - \Gamma_n e^{-\lambda_n\tau'_n}, \qquad e_{3,n} = \Gamma_n + e^{-\lambda_n\tau'_n}, \qquad e_{4,n} = \Gamma_n - e^{-\lambda_n\tau'_n}
\end{aligned} \tag{4.3}
$$

直達太陽光の特解 $C_n^\pm(\tau)$ は次式で表される：

$$
C_n^\pm(\tau) = \frac{\omega'_n F_s\big[(\gamma_{1,s,n} \mp \mu_0^{-1})\gamma_{3/4,n} + \gamma_{4/3,n}\gamma_{2,n}\big]}{\lambda_n^2 - \mu_0^{-2}}\,e^{-(\tau_{c,n}+\tau)/\mu_0} \tag{4.4}
$$

上端の散乱下向き入射ゼロ条件 $F_0^-(0) = 0$、層間フラックス連続条件（Toon et al., 1989, Eqs. 39–43）、および直達・散乱別地表アルベド $(r_{\mathrm{dir}}, r_{\mathrm{dif}})$ に対する下端反射境界条件から $2N\times 2N$ 三重対角連立一次方程式を `solve_tridiagonal_batched` で解き、各界面の上向き・下向き直達・下向き散乱フラックスを復元する：

$$
F^\uparrow_N = r_{\mathrm{dir}}\,\mu_0 F_s\,e^{-\tau_{c,N}/\mu_0} + r_{\mathrm{dif}}\,F^\downarrow_{\mathrm{dif},N} \tag{4.5}
$$

長波では拡散因子 $D$（`four_band` で $D=2$、`ckd`/`ckd_hd` で $D=1.66$、`rrtmgp` で帯域最適セカント角）に対する有効層光学的厚さ $\Delta\tau_{\mathrm{eff}}$ と透過率 $E$ を定義し、層内プランク関数の線形 $\tau$ 分布を仮定した非結合掃引を小 $\Delta\tau$ での桁落ちを回避する形式で解く：

$$
\begin{aligned}
\Delta\tau_{\mathrm{eff}} &= \operatorname{clamp}(D\tau,\ 10^{-6},\ 50), \qquad E = e^{-\Delta\tau_{\mathrm{eff}}}, \\
\alpha &= \begin{cases} -\operatorname{expm1}(-\Delta\tau_{\mathrm{eff}})/\Delta\tau_{\mathrm{eff}}, & \Delta\tau_{\mathrm{eff}} > 10^{-3}, \\ 1 - \frac{1}{2}\Delta\tau_{\mathrm{eff}} + \frac{1}{6}\Delta\tau_{\mathrm{eff}}^2, & \Delta\tau_{\mathrm{eff}} \le 10^{-3}, \end{cases} \\
w_1 &= 1 - \alpha, \qquad w_2 = \max(\alpha - E,\ 0)
\end{aligned} \tag{4.6}
$$

この重みを用いた下向き・上向き長波プランクフラックスの掃引式は次のとおりである：

$$
\begin{aligned}
F^\downarrow_{n+1} &= F^\downarrow_n E_n + w_{2,n} B_{\mathrm{top},n} + w_{1,n} B_{\mathrm{bot},n}, \\
F^\uparrow_N &= \epsilon_s B_s + (1 - \epsilon_s) F^\downarrow_N, \\
F^\uparrow_n &= F^\uparrow_{n+1} E_n + w_{1,n} B_{\mathrm{top},n} + w_{2,n} B_{\mathrm{bot},n}
\end{aligned} \tag{4.7}
$$

`ckd_hd` および `rrtmgp` ではこれと等価な Fu & Liou (1992) の線形 $\tau$ 重み $w_{\mathrm{lin}}$ を用いる：

$$
w_{\mathrm{lin}} = \begin{cases} \Delta\tau_{\mathrm{eff}}^{-1} - \dfrac{E}{1 - E}, & \Delta\tau_{\mathrm{eff}} > 10^{-3}, \\ \dfrac{1}{2} - \dfrac{\Delta\tau_{\mathrm{eff}}}{12}, & \Delta\tau_{\mathrm{eff}} \le 10^{-3} \end{cases} \tag{4.8}
$$

大気各層の放射加熱率 $Q_{\mathrm{rad},k}$ は正味上向きフラックス $F^{\mathrm{net}} = F^\uparrow - F^\downarrow$ の鉛直収束を層熱容量 $C_{\mathrm{layer},k}$ で除して与えられる：

$$
\begin{aligned}
Q_{\mathrm{rad},k} &= -\frac{F^{\mathrm{net}}_{k+1} - F^{\mathrm{net}}_k}{C_{\mathrm{layer},k}}, \\
C_{\mathrm{layer},k} &= c_{pd}\rho_{d,k}\Delta z_k
\end{aligned} \tag{4.9}
$$

### 4.3 選択肢 1：`rad_scheme = "four_band"`（4 バンド解析放射、`src/aoba/radiation.py`）

短波を SW1（$0.25\text{–}0.69\ \mu\mathrm{m}$, 太陽重み $f_{\mathrm{SW1}} = 0.459760$）および SW2（$0.69\text{–}4.00\ \mu\mathrm{m}$, $f_{\mathrm{SW2}} = 0.540240$）に、長波を非窓帯 LW1（重み $1-\beta = 0.680$）および $8\text{–}12.5\ \mu\mathrm{m}$ 大気窓帯 LW2（重み $\beta = 0.320$）に分割する。

SW1 では球殻空気質量因子 $M(\mu_0)$（Rodgers, 1967）、累積斜路程 $x = M(\mu_0)(u_{\mathrm{O_3,above}} + \sum \Delta u_{\mathrm{O_3}})$ に対する Lacis & Hansen (1974, Eqs. 8–10) のオゾン UV+Chappuis 吸収率 $A_{\mathrm{oz}}(x)$（モデル上端 $p_{\mathrm{top}}$ より上空の Hartley 帯過剰加熱を防ぐため Wing et al. 2018 分布 $p_{\mathrm{hPa}}^{g_2}e^{-p_{\mathrm{hPa}}/g_3}$, $g_2 = 0.83209, g_3 = 11.3515\ \mathrm{hPa}$ の解析上端外挿柱量 $u_{\mathrm{O_3,above}}$ を含む）およびレイリー散乱光学的厚さ $\Delta\tau_{\mathrm{ray}}$ を、SW2 では圧力・温度スケーリング水蒸気斜路程 $y = \mu_0^{-1}\sum \Delta y_{\mathrm{wv}}$ に対する Lacis & Hansen (1974, Eq. 21) の水蒸気吸収率 $A_{\mathrm{wv}}(y)$ を評価して層別光学的厚さへ変換する：

$$
\begin{aligned}
M(\mu_0) &= \frac{35}{\sqrt{1224\mu_0^2 + 1}}, \qquad \Delta\tau_{\mathrm{ray}} = 0.095\,\frac{\Delta p}{p_0}, \\
A_{\mathrm{wv}}(y) &= \frac{2.9\,y}{(1 + 141.5\,y)^{0.635} + 5.925\,y}
\end{aligned} \tag{4.10}
$$

オゾン吸収率 $A_{\mathrm{oz}}(x)$、モデル上端上空の解析オゾン柱量 $u_{\mathrm{O_3,above}}$、および圧力・温度スケーリング水蒸気路程増分 $\Delta y_{\mathrm{wv}}$ は次式で与えられる：

$$
\begin{aligned}
A_{\mathrm{oz}}(x) &= \frac{1.082\,x}{(1 + 138.6\,x)^{0.805}} + \frac{0.0658\,x}{1 + (103.6\,x)^3} + \frac{0.02118\,x}{1 + 0.042\,x + 3.23\times 10^{-4} x^2}, \\
u_{\mathrm{O_3,above}} &= \frac{\chi_{\mathrm{O_3,top}}\,(48.0 / 28.964)\,(p_{\mathrm{top}} / g)}{(g_2 + 1)\cdot 2.1415\times 10^{-2}}\left[1 + \min\!\left(\frac{p_{\mathrm{top,hPa}}}{g_3(g_2 + 2)},\ 0.8\right)\right]\ [\mathrm{cm\text{-}NTP}], \\
\Delta y_{\mathrm{wv}} &= 0.1\,q_v\,\Delta m_d\,\left(\frac{p}{p_0}\right)\sqrt{\frac{T_0}{\max(T,\ 180)}}\ [\mathrm{cm}]
\end{aligned} \tag{4.10a}
$$

雲の短波光学特性は Slingo (1989) の液雲および Ebert & Curry (1992) の氷雲パラメータに、放射カラム代表間隔 $\Delta x_{\mathrm{rad}}$ に応じた Cahalan et al. (1994) のスケール対応サブグリッド雲不均一性低減係数 $\chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}})$（$\chi_0 = \operatorname{clamp}(\chi_{\mathrm{base}}, 0.1, 1.0)$、既定 `cloud_sw_inhomog = 0.72`、長波雲不均一係数 $\chi_{\mathrm{LW}} = r_{\mathrm{LW/SW}}\operatorname{clamp}(\chi_{\mathrm{SW}}, 0.1, 1.0)$、既定 `cloud_lw_inhomog_ratio` $= 0.88$）を乗じて計算する（$W$ は雲水路 $\mathrm{LWP}$ または雲氷路 $\mathrm{IWP}\ [\mathrm{g\ m^{-2}}]$、$r_e$ は有効半径 $[\mu\mathrm{m}]$）：

$$
\begin{aligned}
\chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}}) &= \min\!\left(0.96,\ \chi_0 + (1 - \chi_0)\exp\!\left(-\frac{\max(\Delta x_{\mathrm{rad}},\ 50\ \mathrm{m})}{500\ \mathrm{m}}\right)\right), \\
\tau_{\mathrm{cld}} &= \chi_{\mathrm{SW}}(\Delta x_{\mathrm{rad}})\,W\left(a + \frac{b}{r_e}\right), \\
\omega_0 &= \operatorname{clamp}\big(1 - (c + d\,r_e),\ 0,\ 0.999999\big), \\
g &= e + f\,r_e
\end{aligned} \tag{4.11}
$$

全 4 スキーム共通で（`src/aoba/coupled_model.py`）、代表間隔 $\Delta x_{\mathrm{rad}}$ はフル CRM カラムで面積等価間隔 $\Delta x_{\mathrm{CRM,eff}}$、サブグリッド放射タイル（$N_{\mathrm{sub}} = N_{x,\mathrm{sub}}N_{y,\mathrm{sub}}$）で $\Delta x_{\mathrm{rad,sub}}$ を用いる。`six_class_2m` 有効時には降水雪 $q_s$ を `_combine_ice_snow_for_radiation`（スケーリング係数 $f_{\mathrm{snow,rad}} = 0.14$、雪有効半径 $r_{e,s} = 135.0\ \mu\mathrm{m}$）により光学断面積を保存しつつ雲氷光学特性へ結合する：

$$
\begin{aligned}
\Delta x_{\mathrm{CRM,eff}} &= \begin{cases} \Delta x_{\mathrm{CRM}}, & N_{y,\mathrm{CRM}} > 1\ \text{(3D CRM)}, \\ \sqrt{\Delta x_{\mathrm{CRM}}\,\Delta x_{\mathrm{host}}}, & N_{y,\mathrm{CRM}} = 1\ \text{(2D カーテン CRM)}, \end{cases} \\
\Delta x_{\mathrm{rad,full}} &= \begin{cases} \Delta x_{\mathrm{CRM,eff}}, & N_{\mathrm{CRM}} > 1, \\ \Delta x_{\mathrm{host}}, & N_{\mathrm{CRM}} = 1, \end{cases} \qquad
\Delta x_{\mathrm{rad,sub}} = \begin{cases} \dfrac{\Delta x_{\mathrm{host}}}{\sqrt{N_{\mathrm{sub}}}}, & N_{\mathrm{sub}} > 1, \\ \Delta x_{\mathrm{rad,full}}, & N_{\mathrm{sub}} = 1, \end{cases} \\
q_{i,\mathrm{rad}} &= q_i + f_{\mathrm{snow,rad}}\,q_s, \qquad r_{e,i,\mathrm{rad}} = \operatorname{clamp}\!\left(\frac{q_{i,\mathrm{rad}}}{\dfrac{q_i}{\max(r_{e,i},\ 10)} + \dfrac{f_{\mathrm{snow,rad}}\,q_s}{r_{e,s}}},\ 10.0,\ 135.0\right)\ [\mu\mathrm{m}]
\end{aligned} \tag{4.11a}
$$

雲長波吸収は Stephens (1978)（$\kappa_{\mathrm{liq}} = 0.090\ \mathrm{m^2\ g^{-1}}$）および Ebert & Curry (1992) に拡散因子比 $1.66/2.0 = 0.83$ を乗じて与え、鉱物ダストは Balkanski et al. (2007)（SW1 $k_{\mathrm{ext}}=600$, SW2 $400$, LW1 $k_{\mathrm{abs}}=100$, LW2 $150\ \mathrm{m^2\ kg^{-1}}$）を結合する。

LW1・LW2 の気体光学的厚さは対数 $\mathrm{CO}_2$ 濃度比 $r_{\mathrm{CO_2}}$、成層圏 $15\ \mu\mathrm{m}$ 冷却項 $c_{\mathrm{strat}}$、LW2 窓域 $\mathrm{CO}_2$ 翼部重複 $\Delta\tau_{\mathrm{CO_2,LW2}}$、Roberts et al. (1976) の水蒸気自己連続吸収および任意で $9.6\ \mu\mathrm{m}$ オゾン吸収（$4.5\,m_{\mathrm{O_3}}$）を含む：

$$
\begin{aligned}
r_{\mathrm{CO_2}} &= \frac{\max(C_{\mathrm{CO_2}}, 1)}{284.3}, \\
\Delta\tau_{\mathrm{CO_2,LW1}} &= \max(0.02,\ 0.85 + 0.22\ln r_{\mathrm{CO_2}})\,\frac{\Delta(p^2)}{p_0^2} + (0.020 + c_{\mathrm{strat}})\,\frac{\Delta p}{p_0}, \\
\Delta\tau_{\mathrm{wv,LW1}} &= 0.30\left(\frac{p}{p_0}\right)^{0.55} q_v\,\Delta m_d
\end{aligned} \tag{4.12}
$$

成層圏 $15\ \mu\mathrm{m}$ $\mathrm{CO}_2$ 冷却項 $c_{\mathrm{strat}}$ および LW2 窓域 $\mathrm{CO}_2$ 翼部重複光学的厚さ $\Delta\tau_{\mathrm{CO_2,LW2}}$ は次式である：

$$
\begin{aligned}
c_{\mathrm{strat}} &= 0.22\max(0.20,\ 1 + 0.35\ln r_{\mathrm{CO_2}})\,e^{-p / 10000}\left[\max\!\left(\frac{10000}{\max(p,\ 50)},\ 1\right)\right]^{0.50}, \\
\Delta\tau_{\mathrm{CO_2,LW2}} &= \max(0,\ 0.015 + 0.024\ln r_{\mathrm{CO_2}})\,\frac{\Delta(p^2)}{p_0^2}
\end{aligned} \tag{4.12a}
$$

LW2（$8\text{–}12.5\ \mu\mathrm{m}$ 大気窓域）の水蒸気自己・外気連続吸収光学的厚さは次式で評価する：

$$
\Delta\tau_{\mathrm{wv,LW2}} = \left(0.45\,\frac{e_v}{p_0}\exp\!\left[1800\left(\frac{1}{T} - \frac{1}{296}\right)\right] + 0.0025\,\frac{p}{p_0}\right)q_v\,\Delta m_d \tag{4.13}
$$

陸域光合成へ渡す地表光合成有効放射 $\mathrm{PAR}$ および光合成有効光量子束密度 $\mathrm{PPFD}$ は SW1 地表下向きフラックスから次式で変換する：

$$
\mathrm{PAR} = 0.88\,F^\downarrow_{\mathrm{SW1,sfc}}, \qquad \mathrm{PPFD} = 4.57\,\mathrm{PAR} \quad [\mu\mathrm{mol\ m^{-2}\ s^{-1}}] \tag{4.14}
$$

### 4.4 選択肢 2：`rad_scheme = "ckd"`（16 バンド / 50 $g$ 点 Correlated-$k$、`src/aoba/radiation_ckd.py`）

短波 6 バンド（$0.20\text{–}4.00\ \mu\mathrm{m}$, 計 18 $g$ 点；地表 $\mathrm{PAR} = 0.94\,F^\downarrow_{\mathrm{SW1,sfc}}$）と長波 10 バンド（波数境界 $0, 350, 500, 630, 700, 820, 980, 1080, 1180, 1400, \infty\ \mathrm{cm^{-1}}$, 計 32 $g$ 点）により $\mathrm{H}_2\mathrm{O}, \mathrm{CO}_2, \mathrm{CH}_4, \mathrm{N}_2\mathrm{O}, \mathrm{O}_3, \mathrm{O}_2$ の吸収を扱う。長波バンド別プランク関数は Widger & Woodall (1976) の 6 項級数展開による厳密積分比 $F_{\mathrm{tail}}(\nu, T)$ の差分で求め、全バンド和が恒等的に $\sigma_{\mathrm{SB}} T^4$ へ一致するエネルギー保存性を保証する：

$$
\begin{aligned}
F_{\mathrm{tail}}(\nu, T) &= \frac{15}{\pi^4}\sum_{n=1}^{6}\frac{e^{-nx}}{n^4}\Big[(nx)^3 + 3(nx)^2 + 6(nx) + 6\Big], \\
x &= \frac{c_2 \nu}{\max(T, 100)}, \qquad c_2 = 1.438776877\ \mathrm{cm\ K}, \\
B_b(T) &= \sigma_{\mathrm{SB}} T^4\big[F_{\mathrm{tail}}(\nu_{b,\mathrm{low}}, T) - F_{\mathrm{tail}}(\nu_{b,\mathrm{high}}, T)\big]
\end{aligned} \tag{4.15}
$$

成層圏上部で光解離により減少する $\mathrm{CH}_4$・$\mathrm{N}_2\mathrm{O}$ には圧力減衰因子 $s_{\mathrm{strat}}$ を適用する。各長波 $g$ 点の気体線吸収光学的厚さ $\tau_{g,\mathrm{line}}$ は Voigt 圧力下限および $\mathrm{CO}_2$ ホットバンド・ボルツマン温度補正を含み、各短波 $g$ 点は 5 気体（$\mathrm{O}_3, \mathrm{H}_2\mathrm{O}, \mathrm{CO}_2, \mathrm{CH}_4, \mathrm{O}_2$）の圧力補正付き光学的厚さと上端外挿オゾン減衰を加え、さらにバンド別の水蒸気自己・外気連続吸収 $\tau_{b,\mathrm{cont}}$、雲（Hu & Stamnes, 1993; Ebert & Curry, 1992）およびダスト吸収を合算して重み付き和で広帯域フラックスを合成する：

$$
\begin{aligned}
s_{\mathrm{strat}}(p) &= \min\!\left(\frac{p}{8000},\ 1\right)^{0.38}, \\
\tau_{g,\mathrm{line}} &= k_{\mathrm{H_2O}}\!\left(\frac{p+80}{p_0}\right)^{\gamma_h}\!u_{\mathrm{H_2O}} + k_{\mathrm{CO_2}}\!\left(\frac{p+p_{\mathrm{vc}}}{p_0}\right)^{\gamma_c}\!e^{b_{T,c}(260^{-1}-T^{-1})} u_{\mathrm{CO_2}} \\
&\quad + k_{\mathrm{O_3}}\!\left(\frac{p+120}{p_0}\right)^{\gamma_o}\!u_{\mathrm{O_3}} + k_{\mathrm{CH_4}}\!\left(\frac{p+100}{p_0}\right)^{\gamma_m}\!s_{\mathrm{strat}} u_{\mathrm{CH_4}} + k_{\mathrm{N_2O}}\!\left(\frac{p+100}{p_0}\right)^{\gamma_n}\!s_{\mathrm{strat}} u_{\mathrm{N_2O}}
\end{aligned} \tag{4.16}
$$

各短波 $g$ 点の 5 気体光学的厚さ $\tau_{\mathrm{SW},b,g}$ および上端オゾン減衰後の大気上端放射照度 $F_{\mathrm{TOA},b,g}$ は次式に従う：

$$
\begin{aligned}
\tau_{\mathrm{SW},b,g} &= \tau_{\mathrm{base},b} + k_{\mathrm{O_3},b,g}\,u_{\mathrm{O_3}} + k_{\mathrm{H_2O},b,g}\!\left(\frac{p+80}{p_0}\right)^{\gamma_h} u_{\mathrm{H_2O}} + k_{\mathrm{CO_2},b,g}\!\left(\frac{p+150}{p_0}\right)^{\gamma_c} u_{\mathrm{CO_2}} \\
&\quad + k_{\mathrm{CH_4},b,g}\!\left(\frac{p+100}{p_0}\right)^{\gamma_m} u_{\mathrm{CH_4}} + k_{\mathrm{O_2},b,g}\!\left(\frac{p}{p_0}\right)^{0.85} u_{\mathrm{O_2}}, \\
F_{\mathrm{TOA},b,g} &= w_{b,g}\,f_{\mathrm{SW},b}\,S_{\mathrm{TOA}}\,\exp\!\left(-\min\!\left(\frac{k_{\mathrm{O_3},b,g}\,u_{\mathrm{O_3,above}}}{\mu_0},\ 40\right)\right)
\end{aligned} \tag{4.16a}
$$

バンド別水蒸気連続吸収 $\tau_{b,\mathrm{cont}}$ を加算し求積重み $w_{b,g}$ で合成すると、広帯域放射フラックスを得る：

$$
\begin{aligned}
\tau_{b,\mathrm{cont}} &= \Big[C_{\mathrm{self},b}\,e_{\mathrm{atm}}\,e^{1800(T^{-1}-296^{-1})} + C_{\mathrm{for},b}\,p_{\mathrm{atm}}\Big]\,u_{\mathrm{H_2O}}, \\
F^\pm(z) &= \sum_{b}\sum_{g=1}^{N_{g,b}} w_{b,g}\,F_{b,g}^\pm(z)
\end{aligned} \tag{4.17}
$$

### 4.5 選択肢 3：`rad_scheme = "ckd_hd"`（111 $g$ 点 CKD-HD とエアロゾル直接効果、`src/aoba/radiation_hd.py`）

16 バンド基底の各 $g$ 点を平均保存 2 分割 $(0.52w, 0.72k)$ および $(0.48w, 1.30k)$ し、さらに吸収の強い長波 $\mathrm{CO}_2$/$\mathrm{O}_3$ 帯および短波 UV 帯を再細分化することで計 111 $g$ 点（39 SW + 72 LW; Sekiguchi & Nakajima, 2008 MSTRN11 級）を構築する。長波雲吸収係数には Chou et al. (1999) の後方散乱による単一通過実効吸収増強係数 $\Lambda_{\mathrm{LW}} = (1.03, 1.04, 1.05, 1.05, 1.06, 1.08, 1.08, 1.07, 1.05, 1.04)$（10 長波バンドでいずれも $> 1.0$）を乗じ、5 種自然エアロゾルおよび火山性硫酸エアロゾルの短波帯域スケーリング（Ångström 指数 $\alpha \approx 1.1$）と長波光学厚を直接統合する。

`four_band` や `ckd` と高速結合するための `apply_aerosol_rad_delta`（`src/aoba/radiation_hd.py`）では、晴天レイリー基準（$\tau_{\mathrm{ref}} = 10^{-4}, \omega_{\mathrm{ref}} = 0.999$）とエアロゾル付加時の 2 対の短波 2 ストリーム掃引（VIS $f_{\mathrm{SW1}}$ および NIR $0.45\tau_a, f_{\mathrm{SW2}}$）を実行し、厚い雲層下でもフラックス正値性を保つ下向き透過率比 $T_{\mathrm{dn}}$・局所下向き比 $w_{\mathrm{dn}}$・雲頂上方の上向き短波吸収減衰 $\Delta F_{\mathrm{up,cld},k}$ を適用するとともに、長波大気窓域プランク割合 $f_{\mathrm{win}} = 0.32$ に対して 2 回の完全な `toon_two_stream_lw` 掃引で長波エアロゾル直接効果差分を算出する：

$$
\begin{aligned}
T_{\mathrm{dn},k} &= \operatorname{clamp}\!\left(\frac{F_{\mathrm{dn,aer},k}^{\mathrm{clr}}}{F_{\mathrm{dn,clean},k}^{\mathrm{clr}}},\ 0,\ 1.5\right), \qquad F_{\mathrm{dn,SW},k}^{\mathrm{new}} = F_{\mathrm{dn,SW},k}^{\mathrm{base}}\,T_{\mathrm{dn},k}, \\
w_{\mathrm{dn},k} &= \operatorname{clamp}\!\left(\frac{F_{\mathrm{dn,SW},k}^{\mathrm{base}}}{F_{\mathrm{dn,clean},k}^{\mathrm{clr}}},\ 0,\ 1.2\right), \qquad \tau_{\mathrm{abs,SW},j} = \big[f_{\mathrm{SW1}}(1 - \omega_V) + 0.45 f_{\mathrm{SW2}}(1 - \omega_N)\big]\tau_{a,\mathrm{SW},j}, \\
\Delta F_{\mathrm{up,cld},k} &= \max\!\big(F_{\mathrm{up,SW},k}^{\mathrm{base}} - F_{\mathrm{up,clean},k}^{\mathrm{clr}},\ 0\big)\operatorname{expm1}\!\left(-1.66\sum_{j \ge k}\tau_{\mathrm{abs,SW},j}\right), \\
F_{\mathrm{up,SW},k}^{\mathrm{new}} &= F_{\mathrm{up,SW},k}^{\mathrm{base}} + w_{\mathrm{dn},k}\big(F_{\mathrm{up,aer},k}^{\mathrm{clr}} - F_{\mathrm{up,clean},k}^{\mathrm{clr}}\big) + \Delta F_{\mathrm{up,cld},k}, \\
B_{\mathrm{win}}(T) &= 0.32\,\sigma_{\mathrm{SB}}\max(T, 100)^4, \qquad \Delta F_{\mathrm{LW}}^\pm = \mathcal{L}_{\mathrm{2s}}\!\left(\frac{1.66}{2}\tau_{a,\mathrm{LW}},\, B_{\mathrm{win}},\, \epsilon_s\right) - \mathcal{L}_{\mathrm{2s}}\big(0,\, B_{\mathrm{win}},\, \epsilon_s\big)
\end{aligned} \tag{4.18}
$$

放射へ渡される 5 種自然エアロゾル＋成層圏火山性 $\mathrm{H}_2\mathrm{SO}_4$ の広帯域光学混合量 $(\tau_{a,\mathrm{SW}}, \mathcal{S}_{a,\mathrm{SW}}, \mathcal{G}_{a,\mathrm{SW}}, \tau_{a,\mathrm{LW}})$ は、海塩・硫酸塩・有機炭素の吸湿成長 $f_i(\mathrm{RH})$（乾燥吸収 $\tau_{\mathrm{dry},i}(1 - \omega_{\mathrm{dry},i})$ を不変に保ちつつ純水散乱 $\omega_w = 1, g_w = 0.78$ を付加；`src/aoba/aerosols.py`）、黒色炭素、Balkanski et al. (2007) 微細・粗大ダスト（$\mathrm{MEE}_{550} = 1100, 450\ \mathrm{m^2\ kg^{-1}}$、バルク $\omega_{\mathrm{SW}} = 0.92, 0.95$、$g_{\mathrm{SW}} = 0.70, 0.65$、$k_{\mathrm{LW}} = 100, 150\ \mathrm{m^2\ kg^{-1}}$）、および 15–100 hPa 成層圏硫酸エアロゾル（$k_{\mathrm{ext,SW}} = 3400\ \mathrm{m^2\ kg^{-1}}, \omega = 0.998, g = 0.72, k_{\mathrm{abs,LW}} = 135\ \mathrm{m^2\ kg^{-1}}$；`src/aoba/volcanic_solar.py`）の合算で構成する：

$$
\begin{aligned}
\tau_{\mathrm{dry},i} &= \mathrm{MEE}_{550,i}\,q_i\,\Delta m_d, \qquad \tau_{\mathrm{ext},i} = \tau_{\mathrm{dry},i}\,f_i(\mathrm{RH}), \\
\tau_{\mathrm{sca},i} &= \tau_{\mathrm{ext},i} - (1 - \omega_{\mathrm{dry},i})\tau_{\mathrm{dry},i}, \\
\tau_{a,\mathrm{SW}} &= \sum_i \tau_{\mathrm{ext},i} + \tau_{\mathrm{volc,SW}}, \qquad \mathcal{S}_{a,\mathrm{SW}} = \sum_i \tau_{\mathrm{sca},i} + \omega_{\mathrm{volc}}\tau_{\mathrm{volc,SW}}, \\
\mathcal{G}_{a,\mathrm{SW}} &= \sum_i \Big[g_{\mathrm{dry},i}\omega_{\mathrm{dry},i}\tau_{\mathrm{dry},i} + g_w(\tau_{\mathrm{ext},i} - \tau_{\mathrm{dry},i})\Big] + g_{\mathrm{volc}}\omega_{\mathrm{volc}}\tau_{\mathrm{volc,SW}}, \\
\tau_{a,\mathrm{LW}} &= \Delta m_d\sum_i k_{\mathrm{LW},i}\,q_i + k_{\mathrm{LW,volc}}\,\Delta m_{\mathrm{H_2SO_4}}
\end{aligned} \tag{4.18a}
$$

### 4.6 選択肢 4：`rad_scheme = "rrtmgp"`（公式 HITRAN / MT\_CKD 4.1 240 $g$ 点、`src/aoba/radiation_rrtmgp.py`）

BSD-3 公式 RTE+RRTMGP 気体光学係数（`rrtmgp-gas-lw-g128.nc`: 16 バンド / 128 LW $g$ 点、`rrtmgp-gas-sw-g112.nc`: 14 バンド / 112 SW $g$ 点; Pincus et al., 2019）を自動取得し、`cfc12eq_ppbv` ハロカーボン（$\text{CFC-12}_{\mathrm{eq}}$）を含む 10 種の気体吸収成分（$\mathrm{H}_2\mathrm{O}, \mathrm{CO}_2, \mathrm{O}_3, \mathrm{N}_2\mathrm{O}, \mathrm{CO}, \mathrm{CH}_4, \mathrm{O}_2, \mathrm{N}_2, \text{CFC-12}_{\mathrm{eq}}$ ＋ MT\_CKD 4.1 連続吸収；非 RRTMGP スキームでは第 10.6 節のエネルギー保存型 CFC 窓域トラッピングを用いる）を扱う。単精度浮動小数点での桁落ち・アンダーフローを防ぐため乾燥空気分子柱密度 $N_{\mathrm{dry}}$ を $10^{-20}$ スケーリングし、対流圏界面 $p_{\mathrm{ref,trop}}$ の上下で 2 種の主要吸収気体 $(s_1, s_2)$ の相対混合比 $\eta$ に関する $(T, \ln p, \eta)$ の 3 重線形補間を行う：

$$
\begin{aligned}
f_{\mathrm{ref}}(j_T) &= \frac{\mathrm{VMR}_{\mathrm{ref}}(j_T, s_1)}{\mathrm{VMR}_{\mathrm{ref}}(j_T, s_2)}, \\
\eta &= \frac{v_{s_1}}{v_{s_1} + f_{\mathrm{ref}} v_{s_2}}, \\
\tau_{\mathrm{maj}} &= N_{\mathrm{dry}}\big(v_{s_1} + f_{\mathrm{ref}} v_{s_2}\big)\,k_{\mathrm{maj}}(T, \ln p, \eta)
\end{aligned} \tag{4.19}
$$

微量気体および MT\_CKD 4.1 水蒸気連続吸収は、$(T, \eta)$ 双線形補間吸収係数に対し、全圧密度因子 $0.01\,p/T$（$\mathrm{hPa\ K^{-1}}$ 換算）および湿潤空気比 $1 + v_{\mathrm{H}_2\mathrm{O}}$ による希釈・補数スケーリングを適用し、短波レイリー散乱光学的厚さは $N_{\mathrm{dry}}(1 + v_{\mathrm{H}_2\mathrm{O}})$ で重み付けする（Pincus et al., 2019）。水雲（$r_{e,\ell}\in[2.5,21.5]\ \mu\mathrm{m}$；Hu & Stamnes, 1993）および中粗度氷雲（$D_e = 2 r_{e,i}\in[10,180]\ \mu\mathrm{m}$；Yi et al., 2013）の光学特性は、公式 RTE+RRTMGP バンド LUT（`src/aoba/rrtmgp_cloud_lut.py`）の有効粒径線形補間により算出し、長波には Chou et al. (1999) の前方散乱有効吸収係数を適用する：

$$
\begin{aligned}
N_{\mathrm{min}} &= N_{\mathrm{dry}} v_{\mathrm{gas}} \left[\frac{0.01\,p}{T}\right]^{\delta_{\mathrm{dens}}} \times \begin{cases} 1 - \dfrac{v_{\mathrm{scl}}}{1 + v_{\mathrm{H}_2\mathrm{O}}}, & \text{補数スケーリング}, \\[6pt] \dfrac{v_{\mathrm{scl}}}{1 + v_{\mathrm{H}_2\mathrm{O}}}, & \text{直接スケーリング}, \end{cases} \\
\tau_{\mathrm{Rayl}} &= N_{\mathrm{dry}}(1 + v_{\mathrm{H}_2\mathrm{O}})\,k_{\mathrm{Rayl}}(T, \eta), \\
k_{\mathrm{abs,eff}}^{\mathrm{LW}}(r) &= k_{\mathrm{ext}}^{\mathrm{LW}}(r)\!\left[1 - \omega_0^{\mathrm{LW}}(r)\,\frac{1 + g^{\mathrm{LW}}(r)}{2}\right]
\end{aligned} \tag{4.19b}
$$

さらに `rrtmgp` では、`cfc12eq_ppbv` の成層圏光解離減衰 $\chi_{\mathrm{CFC12}}(p)$、`totplnk` テーブル下限（$160\ \mathrm{K}$）未満から $100\ \mathrm{K}$ までの $T^4$ 中間圏プランク外挿、静穏・ファキュラ・黒点成分による太陽スペクトル放射照度（SSI）合成および波数区間厳密重なりに基づく VIS（$\tilde{\nu} \ge 14285.714\ \mathrm{cm^{-1}}$）・PAR（$\tilde{\nu} \in [14285.714, 25000]\ \mathrm{cm^{-1}}$）分配重み、ならびに液雲 20 点（$\Delta r_\ell = 1.0\ \mu\mathrm{m}$）および氷雲 18 点（$\Delta D_i = 10.0\ \mu\mathrm{m}$）の区分線形雲光学 LUT 補間を実装する：

$$
\begin{aligned}
\chi_{\mathrm{CFC12}}(p) &= 10^{-9}[\mathrm{CFC\text{-}12}_{\mathrm{eq}}]\left[\min\!\left(\frac{p}{8000\ \mathrm{Pa}},\ 1\right)\right]^{0.65}, \\
B_b(T) &= \pi\,\mathrm{totplnk}_b\!\big(\operatorname{clamp}(T, 160, 355)\big)\left[\min\!\left(\frac{\max(T, 100)}{160},\ 1\right)\right]^4, \\
S_g &= \frac{\max(S_{\mathrm{quiet},g} + m_g S_{\mathrm{fac},g} + s_b S_{\mathrm{spot},g},\ 0)}{\sum_{g'} \max(S_{\mathrm{quiet},g'} + m_g S_{\mathrm{fac},g'} + s_b S_{\mathrm{spot},g'},\ 0)}, \\
u_\ell &= \operatorname{clamp}\!\left(\frac{r_{e,\ell} - 2.5}{1.0},\ 0,\ 18.9999\right), \quad j_\ell = \lfloor u_\ell \rfloor, \quad \alpha_\ell = u_\ell - j_\ell, \\
u_i &= \operatorname{clamp}\!\left(\frac{2 r_{e,i} - 10.0}{10.0},\ 0,\ 16.9999\right), \quad j_i = \lfloor u_i \rfloor, \quad \alpha_i = u_i - j_i, \\
\psi_{x,b}(u_x) &= (1 - \alpha_x)\,\Psi_{x,b}[j_x] + \alpha_x\,\Psi_{x,b}[j_x + 1], \qquad \psi \in \{k_{\mathrm{ext}}, \omega_0, g, k_{\mathrm{abs,eff}}^{\mathrm{LW}}\},\ x\in\{\ell, i\}
\end{aligned} \tag{4.19c}
$$

長波プランク源は `totplnk` 表と 3 重線形補間 `plank_fraction` の積、長波拡散因子は帯域最適セカント角 $\operatorname{clamp}(\sec\theta_{\mathrm{opt}}, 1.45, 2.05)$ を用い、ダスト（Balkanski et al., 2007）および 5 種エアロゾル光学特性は各バンド中心波数 $\tilde{\nu}_b$ の滑らかな解析関数（$\lambda_{\mathrm{SW},b} = 10^4/\tilde{\nu}_b$ に応じた $(0.55/\lambda_{\mathrm{SW},b})^{1.05}$ 等）として与えられる。

### 4.7 3D 傾斜独立カラム近似 (`enable_rad_3d_tica`) と ISCCP サブコラム雲重複

`enable_rad_3d_tica = true` 時、太陽赤緯 $\delta$・緯度 $\phi$・時角 $H$ から定まる太陽逆向き 2 次元単位影ベクトル $(u_x, u_y)$ に沿って CRM 周期配列の $(x, y)$ 両方向へ **短波** 雲水・雲氷・数濃度・雪配列 $(q_c, q_i, n_c, n_i, q_s)$ のみを高度別全単射シフトさせ（Várnai & Davies, 1999）、**長波** 放射伝達は鉛直方向のまま無シフトで計算する（`_prepare_tica_sw_rad_args`, `src/aoba/coupled_model.py`, `src/aoba/radiation_hd.py`）：

$$
\begin{aligned}
s_x &= \cos\delta\sin H, \qquad s_y = \sin\phi\cos\delta\cos H - \cos\phi\sin\delta, \qquad (u_x, u_y) = \frac{(s_x, s_y)}{\max\!\big(\sqrt{s_x^2 + s_y^2},\ 10^{-5}\big)}, \\
\mu_{\mathrm{safe}} &= \operatorname{clamp}(\mu_0,\ 0.15,\ 1.0), \qquad \tan\theta_{\mathrm{eff}} = \mathbf{1}_{\mu_0 > 0.08}\min\!\left(\frac{\sqrt{1 - \mu_{\mathrm{safe}}^2}}{\mu_{\mathrm{safe}}},\ 2.5\right), \\
k_{\mathrm{amp}}(z_k) &= \operatorname{clamp}\!\left(\frac{(z_k - z_{\mathrm{sfc}})\tan\theta_{\mathrm{eff}}}{\max(\Delta x_{\mathrm{CRM}},\ 100)},\ 0,\ 3\right), \\
\Delta i_x &= \operatorname{round}(k_{\mathrm{amp}} u_x), \qquad \Delta i_y = \operatorname{round}(k_{\mathrm{amp}} u_y), \\
i_x^{\mathrm{src}} &= (i_x - \Delta i_x) \bmod N_x, \qquad i_y^{\mathrm{src}} &= (i_y - \Delta i_y) \bmod N_y
\end{aligned} \tag{4.20}
$$

日中短波加熱率 $Q_{\mathrm{rad,SW}}$ の計算後、`apply_3d_tica_sw_heating_inverse` が逆シフト $(-\Delta i_x, -\Delta i_y)$ を適用して短波吸収加熱を斜め光線上の晴天大気ではなく実体の雲水塊そのものへ戻すことで、層平均エンタルピーを恒等保存する：

$$
Q_{\mathrm{rad,SW}}^{\mathrm{phys}}(z_k, i_y, i_x) = Q_{\mathrm{rad,SW}}^{\mathrm{shifted}}\!\big(z_k,\ (i_y + \Delta i_y)\bmod N_y,\ (i_x + \Delta i_x)\bmod N_x\big) \tag{4.20a}
$$

サブコラム雲生成（`src/aoba/crm_self_distill.py`）および CMIP7 全雲量診断（`src/aoba/cmip7_diag.py`）では、密度温位プロキシ $\rho_d\theta_m\ [\mathrm{kg\ K\ m^{-3}}]$（ISCCP の $680\ \mathrm{hPa}$ および $440\ \mathrm{hPa}$ 境界に対応）で分割した **ISCCP 3 領域鉛直雲重複**（Hogan & Illingworth, 2000; Barker, 2008）を採用する。下層雲（$b_k = 0$）では順位シフト $\Delta r_k = 0$（境界層内最大重複）を維持し、中・上層雲（$b_k \in \{1, 2\}$）では 12 ステップごとに更新される 32 bit ハッシュ巡回順位シフト $\Delta r_k \in \{0, \dots, N_{\mathrm{sub}}-1\}$ を与えて領域間ランダム重複を実現する。また CMIP7 全雲量 `clt` は COSP ISCCP/MODIS 光学的厚さ閾値（$\tau \approx 0.30$、$\mathrm{LWP}_s + \mathrm{IWP}_s > 2\times 10^{-3}\ \mathrm{kg\ m^{-2}}$）で診断する：

$$
\begin{aligned}
b_k &= \begin{cases} 0\ \text{(下層: } p \gtrsim 680\ \mathrm{hPa}\text{)}, & \rho_{d,k}\theta_{m,k} > 264.4, \\ 1\ \text{(中層: } 440 \lesssim p \lesssim 680\ \mathrm{hPa}\text{)}, & 193.8 \le \rho_{d,k}\theta_{m,k} \le 264.4, \\ 2\ \text{(上層: } p \lesssim 440\ \mathrm{hPa}\text{)}, & \rho_{d,k}\theta_{m,k} < 193.8, \end{cases} \\
f_{c,\mathrm{eff},k} &= \operatorname{clamp}\!\left(\max\!\left(f_{\mathrm{cld},k},\ \frac{q_{c,k} + q_{i,k}}{0.006}\right),\ \frac{1}{N_{\mathrm{sub}}},\ 1\right), \\
r_{k,s} &= (\operatorname{round}(r_{0,s}) + \Delta r_k) \bmod N_{\mathrm{sub}}, \qquad w_{k,s} = \operatorname{clamp}(N_{\mathrm{sub}} f_{c,\mathrm{eff},k} - r_{k,s},\ 0,\ 1), \\
m_{k,s} &= \frac{w_{k,s}}{\frac{1}{N_{\mathrm{sub}}}\sum_{s'=1}^{N_{\mathrm{sub}}} w_{k,s'}}, \qquad \mathrm{clt} = \frac{100}{N_{\mathrm{sub}}}\sum_{s=1}^{N_{\mathrm{sub}}} \mathbf{1}_{\mathrm{LWP}_s + \mathrm{IWP}_s > 2\times 10^{-3}\ \mathrm{kg\ m^{-2}}}
\end{aligned} \tag{4.21}
$$

---

## 5. 雲微物理：選択制スキーム (`microphysics_scheme`)・非誘導帯電落雷・$\mathrm{LNO}_x$・超高層発光現象 (TLE)

### 5.1 選択制スキーム階層 (`microphysics_scheme`)

`[forcing] microphysics_scheme` により以下の 3 つのバルク雲微物理スキームを選択できる。

| `microphysics_scheme` | 予報水物質変数 | 利点 | 制約・留意点 |
| :--- | :--- | :--- | :--- |
| `"one_moment"` | $q_n, q_p$（固定有効半径） | 予報変数が 2 種のみで計算量・メモリ消費が最小。理想化 RCE や力学コア検証に好適。 | 雲粒数濃度と有効半径が固定のためエアロゾル間接効果（Twomey・寿命効果）を表現できず、雨・雪・霰は温度診断分配に依存する。 |
| `"two_moment"` | $q_n, q_p, n_c, n_i$ | 二峰性海塩・硫酸塩・OC・BC・ダスト CCN および Cooper–DeMott INP と結合し、エアロゾル間接効果・予報有効半径・粒径依存氷落下を低負荷で実現。 | 降水物質（雨・雪・霰）は単一バルク $q_p$ の温度診断分配であり、過冷却雨や霰の独立滞留・ライミング履歴を直接追跡しない。 |
| `"six_class_2m"` *(既定)* | $(q_c,n_c),(q_i,n_i),(q_r,n_r),(q_s,n_s),(q_g,n_g)$ | 雨・雪・霰の質量・数濃度・ライミング・$235.15\ \mathrm{K}$ 超の過冷却液水保持・融解・種別沈降を完全予報し、深対流・霰/雹・非誘導落雷 $\mathrm{LNO}_x$ の物理忠実度が最高。 | 予報水物質が 11 変数へ増加するため CRM メモリ使用量と移流・微物理計算コストが増大する。 |

![図 5.1: 選択制雲微物理スキームと水物質相変化・降水・帯電経路](assets/fig_04_microphysics_convection.svg)

### 5.2 共通降水定数および温度診断分配 (`src/aoba/microphysics.py`)

Khairoutdinov & Randall (2003, App. A–B) に従い、雨 ($r$)、雪 ($s$)、霰 ($g$) の各降水種 $m$ には指数型粒径分布 $n_m(D)$ および空気密度補正付きべき乗終端落下速度則 $v_m(D)$（基準空気密度 $\rho_0 = 1.29\ \mathrm{kg\ m^{-3}}$）を仮定する：

$$
\begin{aligned}
n_m(D) &= N_{0m}\,\exp(-\lambda_m D), \\
v_m(D) &= a_m D^{b_m}\left(\frac{\rho_0}{\rho_d}\right)^{1/2}
\end{aligned} \tag{5.1}
$$

ここで $D$ は粒子径 $[\mathrm{m}]$、$N_{0m}$ は粒径分布切片パラメータ $[\mathrm{m^{-4}}]$、$\lambda_m = (\pi\rho_m N_{0m} / (\rho_d q_m))^{1/4}$ は傾斜パラメータ、$(a_m, b_m)$ は落下速度係数である。

| 降水種 $m$ | $\rho_m\ [\mathrm{kg\ m^{-3}}]$ | $N_{0m}\ [\mathrm{m^{-4}}]$ | $a_m$ | $b_m$ | $a_{fm}$ | $b_{fm}$ | $C_m$ | $E_{mc}$ | $E_{mi}$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 雨 ($r$) | $1000$ | $8.0\times 10^6$ | $842.0$ | $0.80$ | $0.78$ | $0.31$ | $1.0$ | $1.0$ | $1.0$ |
| 雪 ($s$) | $100$ | $3.0\times 10^6$ | $4.84$ | $0.25$ | $0.65$ | $0.44$ | $2/\pi$ | $1.0$ | $0.1$ |
| 霰 ($g$) | $400$ | $4.0\times 10^6$ | $94.5$ | $0.50$ | $0.78$ | $0.31$ | $1.0$ | $1.0$ | $0.1$ |

`one_moment` および `two_moment` では、総降水混合比 $q_p$ を温度ランプ関数 $\omega_p(T)$（雨・固体降水遷移帯 $T_{00p}=268.16\ \mathrm{K}$〜$T_{0p}=283.16\ \mathrm{K}$）および $\omega_g(T)$（雪・霰遷移帯 $T_{00g}=223.16\ \mathrm{K}$〜$T_{0g}=283.16\ \mathrm{K}$）により診断分配する：

$$
\begin{aligned}
\omega_p(T) &= \operatorname{clamp}\!\left(\frac{T - T_{00p}}{T_{0p} - T_{00p}},\ 0,\ 1\right), \\
\omega_g(T) &= \operatorname{clamp}\!\left(\frac{T - T_{00g}}{T_{0g} - T_{00g}},\ 0,\ 1\right)
\end{aligned} \tag{5.2}
$$

総降水混合比 $q_p$ はこの温度ランプにより雨・雪・霰へ診断分配される：

$$
q_r = \omega_p q_p, \qquad q_s = (1 - \omega_p)(1 - \omega_g)q_p, \qquad q_g = (1 - \omega_p)\omega_g q_p \tag{5.3}
$$

### 5.3 選択肢 1：`microphysics_scheme = "one_moment"`（SAM 1 モーメント）

1. 過冷却液水を保持するため均質凍結下限を $T_{00n} = 240.15\ \mathrm{K}$ へ引き下げた混相飽和調節（KR03 $253.15\ \mathrm{K}$ の拡張）により $T_{li}$ を保存しつつ $(T, q_v, q_c, q_i)$ を得る。
2. 暖雲自動変換は、雲粒数濃度 $N_d > 0$（既定 $60\ \mathrm{cm^{-3}}$）時に Berry (1968) / Tomita (2008; SCALE-RM Eqs. 8.221–8.222) の分散幅 $D_d$ を用いた変換率を適用し（$N_d = 0$ 時は KR03 閾値則 $\alpha\max(q_c - q_{co}, 0)$）、雲氷凝集は KR03 Eq. A31（$\beta = 2.0\times 10^{-3}\ \mathrm{s^{-1}}$, 閾値 $q_{io} = 1.6\times 10^{-5}\ \mathrm{kg\ kg^{-1}}$）を用いる：

$$
\begin{aligned}
D_d &= \max\!\left(0.146 - 5.964\times 10^{-2}\ln\frac{\max(N_d, 1)}{2000},\ 0.05\right), \\
\left(\frac{\partial q_p}{\partial t}\right)_{\mathrm{auto}} &= \frac{16.7\,D_d(\rho_d q_c)^2 q_c}{5.0\,D_d\rho_d q_c + 3.6\times 10^{-5} N_d}
\end{aligned} \tag{5.4}
$$

雲氷から雪への凝集速度は KR03 Eq. A31 に従う：

$$
\left(\frac{\partial q_p}{\partial t}\right)_{\mathrm{aggr}} = \beta\,e^{0.025(T - T_0)}\max(q_i - q_{io},\ 0) \tag{5.5}
$$

3. Marshall–Palmer 連続捕捉成長係数 $A_{\mathrm{pref},ml}$（KR03 Eqs. A27–A29; $l\in\{c, i\}$）による捕捉成長率、および未飽和度 $S_{\mathrm{sub}}$ に対する通風補正付き降水蒸発・昇華率 $E_m$（KR03 Eqs. A21–A26）を計算する：

$$
\begin{aligned}
A_{\mathrm{pref},ml} &= \frac{\pi}{4}\,a_m N_{0m} E_{ml}\,\Gamma(3 + b_m)\,\rho_0^{1/2}\big(\pi\rho_m N_{0m}\big)^{-(3+b_m)/4}, \\
\left(\frac{\partial q_p}{\partial t}\right)_{\mathrm{accr}} &= \rho_d^{-1/2}\sum_{m\in\{r,s,g\}}\Big[A_{\mathrm{pref},mc}\,q_c + e^{0.025(T-T_0)} A_{\mathrm{pref},mi}\,q_i\Big](\rho_d q_m)^{(3+b_m)/4}
\end{aligned} \tag{5.6}
$$

未飽和空気中の通風補正付き降水蒸発・昇華率は KR03 Eqs. A21–A26 で与えられる：

$$
\begin{aligned}
S_{\mathrm{sub}} &= \max\!\left(1 - \frac{q_v}{q_{\mathrm{sat}}},\ 0\right), \\
E_m &= \frac{2\pi C_m N_{0m}}{\rho_d (A+B)_{l/i}}\Big[a_{em}(\rho_d q_m)^{1/2} + b_{em}\rho_d^{-1/4}(\rho_d q_m)^{(5+b_m)/8}\Big]S_{\mathrm{sub}}
\end{aligned} \tag{5.7}
$$

`one_moment` と `two_moment` に共通して、混相飽和調節は $T \in [240.15, 273.16]\ \mathrm{K}$ における線形ランプ $\omega_n(T)$ で液水・氷を分配し、雲底下の降水蒸発・昇華は湿球熱力学平衡上限 $\Delta q_{\mathrm{wb}}$ で制限され、さらに $0\,^\circ\mathrm{C}$ 境界を跨いで沈降する固体降水には融解潜熱冷却 $\Delta T_{\mathrm{melt,sed}}$ が適用される：

$$
\begin{aligned}
\omega_n(T) &= \operatorname{clamp}\!\left(\frac{T - T_{00n}}{T_{0n} - T_{00n}},\ 0,\ 1\right), \qquad T_{00n} = 240.15\ \mathrm{K}, \quad T_{0n} = 273.16\ \mathrm{K}, \\
q_{\mathrm{sat,mix}} &= \omega_n q_{\mathrm{sat},w} + (1 - \omega_n) q_{\mathrm{sat},i}, \qquad L_{\mathrm{eff}} = \omega_p L_{v0} + (1 - \omega_p) L_{s0}, \\
\Delta q_{\mathrm{wb}} &= \frac{\max(q_{\mathrm{sat,mix}} - q_v,\ 0)}{1 + \dfrac{L_{\mathrm{eff}}^2\,q_{\mathrm{sat,mix}}}{c_{pd}\,R_v\,T^2}}, \qquad \Delta q_{\mathrm{evap}} = \min\!\big((E_r + E_s + E_g)\Delta t,\ \min(q_{p,\mathrm{mid}}, \Delta q_{\mathrm{wb}})\big), \\
\Delta T_{\mathrm{melt,sed},k} &= -\frac{L_{f0}}{c_{pd}}(\omega_{p,k} - \omega_{p,k+1})\,\frac{\Delta t\,F_{p,k+1}}{m_k}
\end{aligned} \tag{5.7a}
$$

4. 潜熱変化を $T_{li}$ へ保存的に反映したのち、降水 $q_p$ の鉛直落下質量フラックス $P_0$・実効質量落下速度 $r_{p,k}$ および雲氷 $q_i$（終端速度 $V_{TI} = 0.40\ \mathrm{m\ s^{-1}}$）を無条件安定な陰的ドナーセル上二重対角 Thomas ソルバで鉛直沈降させる：

$$
\begin{aligned}
P_0 &= \rho_d^{-1/2}\sum_{m\in\{r,s,g\}} F_{\mathrm{pref},m}(\rho_d q_m)^{1 + b_m/4}, \\
r_{p,k} &= \min\!\left(\frac{P_{0,k}}{q_{p,k}},\ 15\,\rho_{d,k}\right), \\
\left(1 + \frac{\Delta t\,r_k}{m_k}\right) q_k^{n+1} - \frac{\Delta t\,r_{k+1}}{m_k} q_{k+1}^{n+1} &= q_k^n, \qquad m_k = \rho_{d,k}\Delta z_k
\end{aligned} \tag{5.8}
$$

最後に第 2 飽和調節により $(T, q_v, q_c, q_i)$ と $\theta_m$ を更新する。

### 5.4 選択肢 2：`microphysics_scheme = "two_moment"`（エアロゾル結合 2 モーメント KK00）

雲水数混合比 $n_c\ [\mathrm{kg^{-1}}]$ および雲氷数混合比 $n_i\ [\mathrm{kg^{-1}}]$ を予報変数に追加する。`two_moment` と `six_class_2m` で共通する局所 3 次元 CCN 活性化数濃度 $N_{\mathrm{act}}(z)$ は、$M \in \{5, 6\}$ モード間の過飽和度競合を解く Abdul-Razzak & Ghan (2000) の多モード Köhler 活性化法（二峰性海塩：$0.6\%$ フィルム滴蓄積質量 $r_g = 95\ \mathrm{nm}, \sigma_g = 1.6, \kappa = 1.10, \rho_p = 2165\ \mathrm{kg\ m^{-3}}$ および $99.4\%$ ジェット滴粗大質量 $r_g = 0.75\ \mu\mathrm{m}, \sigma_g = 2.0, \kappa = 1.10, \rho_p = 2165\ \mathrm{kg\ m^{-3}}$；硫酸塩 $r_g = 70\ \mathrm{nm}, \sigma_g = 1.8, \kappa = 0.65, \rho_p = 1770\ \mathrm{kg\ m^{-3}}$；有機炭素 $r_g = 85\ \mathrm{nm}, \sigma_g = 1.8, \kappa = 0.10, \rho_p = 1400\ \mathrm{kg\ m^{-3}}$（Petters & Kreidenweis, 2007; Liu et al., 2016）；エイジング済み親水性黒色炭素 $q_{\mathrm{BC,eff}} = f_{\mathrm{BC,phil}} q_{\mathrm{BC}}$，$r_g = 40\ \mathrm{nm}, \sigma_g = 1.8, \kappa = 0.10, \rho_p = 1800\ \mathrm{kg\ m^{-3}}$；および任意の鉱物ダスト $r_g = 0.35\ \mu\mathrm{m}, \sigma_g = 2.0, \kappa = 0.03, \rho_p = 2650\ \mathrm{kg\ m^{-3}}$）を基準上昇流 $w_{\mathrm{ref}} = 0.4\ \mathrm{m\ s^{-1}}$ で評価したのち局所上昇流速度 $w_+$ で変調して算出する：

$$
\begin{aligned}
\frac{1}{S_{\max}^2} &= \sum_{m=1}^{M}\frac{1}{S_{\mathrm{crit},m}^2}\left[f_{1,m}\left(\frac{\zeta}{\eta_m}\right)^{3/2} + f_{2,m}\left(\frac{S_{\mathrm{crit},m}^2}{\eta_m + 3\zeta}\right)^{3/4}\right], \qquad f_{\mathrm{act},m} = \frac{1}{2}\operatorname{erfc}\!\left(\frac{2\ln(S_{\mathrm{crit},m}/S_{\max})}{3\sqrt{2}\ln\sigma_m}\right), \\
N_{\mathrm{CCN,aero}}(z) &= \sum_{m=1}^{M} N_m(z)\,f_{\mathrm{act},m}(S_{\max}), \qquad \phi_w = \operatorname{clamp}\!\left(\left(\frac{w_+}{0.4\ \mathrm{m\ s^{-1}}}\right)^{0.25},\ 0.5,\ 2.0\right), \\
N_{\mathrm{act}} &= 10^6\,\operatorname{clamp}\!\Big(10^{-6}N_{\mathrm{CCN,aero}}(z)\,\phi_w,\ 15,\ 600\Big)\ [\mathrm{m^{-3}}]
\end{aligned} \tag{5.9}
$$

3 次元エアロゾルトレーサが無効な場合は、海上風速依存海塩、陸上背景値（`two_moment` では $140\ \mathrm{cm^{-3}}$、`six_class_2m` フォールバックでは $380\ \mathrm{cm^{-3}}$ 指数鉛直減衰分布）、および鉱物ダスト濃度 $D_{\mu\mathrm{g}} = 10^9\rho_d q_{\mathrm{dust}}\ [\mu\mathrm{g\ m^{-3}}]$ に対し Twomey (1959) 型フォールバック CCN 活性化式を用いる：

$$
\begin{aligned}
N_{\mathrm{CCN,base}} &= f_{\mathrm{ocn}}\,\operatorname{clamp}\!\big(45\,e^{0.055\,U_{10}},\ 30,\ 140\big) + (1 - f_{\mathrm{ocn}})\cdot 140 + 120\sqrt{\frac{D_{\mu\mathrm{g}}}{10} + 10^{-6}}\ [\mathrm{cm^{-3}}], \\
N_{\mathrm{act,fb}} &= 10^6\,\operatorname{clamp}\!\left(N_{\mathrm{CCN,base}}\left(\frac{w_+}{w_+ + 0.35}\right)^{0.45},\ 15,\ 450\right)\ [\mathrm{m^{-3}}]
\end{aligned} \tag{5.9a}
$$

氷晶核 INP 数濃度 $N_{\mathrm{INP}}(z)$ は、Cooper (1986) 過冷却曲線に DeMott et al. (2010) ダスト強化項および 3 次元黒色炭素 INP 強化項 $f_{\mathrm{BC,INP}} = \operatorname{clamp}(s_{\mathrm{BC,INP}} q_{\mathrm{BC}}, 0, 2)$（`bc_inp_scale`、既定 $s_{\mathrm{BC,INP}} = 5.0\times 10^6$；Schill et al., 2020）を加えた不均質凍結 $N_{\mathrm{het}}$ に、$238\ \mathrm{K}$ 以下での均質凍結重み $f_{\mathrm{hom}}$ を結合して評価する：

$$
\begin{aligned}
f_{\mathrm{hom}} &= \operatorname{clamp}\!\left(\frac{238 - T}{6},\ 0,\ 1\right), \qquad f_{\mathrm{BC,INP}} = \operatorname{clamp}\!\big(s_{\mathrm{BC,INP}}\,q_{\mathrm{BC}},\ 0,\ 2\big), \\
N_{\mathrm{het}} &= \operatorname{clamp}\!\left(5.0\,e^{0.304\,\mathrm{clamp}(273.15 - T,\,0,\,40)}\left[1 + 4.0\left(\frac{D_{\mu\mathrm{g}}}{10}\right)^{0.4} + f_{\mathrm{BC,INP}}\right],\ 3\times 10^3,\ 5\times 10^5\right), \\
N_{\mathrm{INP}} &= (1 - f_{\mathrm{hom}})N_{\mathrm{het}} + 2\times 10^5\,f_{\mathrm{hom}}
\end{aligned} \tag{5.10}
$$

`six_class_2m` ではさらに、ダスト・BC 強化項を付加する前に海上の不均質 INP 基底値を $(1 - 0.80 f_{\mathrm{ocn}})$ 倍へ抑制し（DeMott et al., 2016）、低温巻雲の均質凍結 $N_{i,\mathrm{hom}} = 2.5\times 10^5\,\phi_w\,\sigma((235.15 - T)/3.0)\ [\mathrm{m^{-3}}]$ と合成するとともに、時間刻み前段で $(n_c, n_i)$ を $\Delta t$ 非依存の厳密指数緩和因子 $\alpha_{\mathrm{num}}$（時定数 $\tau_{\mathrm{num}} = 1040\ \mathrm{s}$）で目標値へ緩和する：

$$
\begin{aligned}
N_{i,\mathrm{tgt,6c}} &= \rho_d^{-1}\Big[5.0\,e^{0.304\,\mathrm{clamp}(273.15 - T,\ 0,\ 40)}\big[(1 - 0.80 f_{\mathrm{ocn}}) + 4.0\operatorname{clamp}(10^7 q_{\mathrm{dust}},\ 0,\ 5) + f_{\mathrm{BC,INP}}\big] + 2.5\times 10^5\,\phi_w\,\sigma\!\left(\frac{235.15 - T}{3.0}\right)\Big], \\
\alpha_{\mathrm{num}} &= -\operatorname{expm1}\!\left(-\frac{\Delta t}{1040}\right), \qquad n_y \leftarrow (1 - \alpha_{\mathrm{num}})n_y + \alpha_{\mathrm{num}}\,n_{y,\mathrm{tgt}}, \qquad y \in \{c, i\}
\end{aligned} \tag{5.10a}
$$

暖雲自動変換は、50 m LES（$900$）から雲解像格子（$\Delta x = 4\ \mathrm{km}$ で $42000$）まで水平格子間隔 $\Delta x$ に応じてサブグリッド雲水量分散補正を自動スケーリングする Khairoutdinov & Kogan (2000) 則 $C_{\mathrm{KK00}}(\Delta x)$（Morrison & Gettelman, 2008; Boutle et al., 2014）を採用し、予報数濃度から算出した雲粒・氷晶有効半径 $(r_{e,l}, r_{e,i})$（分散係数 $\kappa_{\mathrm{disp}} = 0.72$, 雲氷密度 $\rho_{i,\mathrm{cld}} = 500\ \mathrm{kg\ m^{-3}}$）を放射スキーム（式 4.11）および粒径依存雲氷終端落下速度 $V_{TI,\mathrm{eff}}$ へ渡す：

$$
\begin{aligned}
C_{\mathrm{KK00}}(\Delta x) &= \operatorname{clamp}\!\left(900\left(\frac{\max(\Delta x,\,50)}{50}\right)^{0.7845},\ 900,\ 1.2\times 10^5\right), \\
\left(\frac{\partial q_p}{\partial t}\right)_{\mathrm{auto,KK00}} &= C_{\mathrm{KK00}}(\Delta x)\,q_c^{2.47}\,N_{c,\mathrm{cm^{-3}}}^{-1.79}
\end{aligned} \tag{5.11}
$$

予報数濃度から雲粒・氷晶有効半径 $(r_{e,l}, r_{e,i})$ および粒径依存雲氷終端落下速度 $V_{TI,\mathrm{eff}}$ を次式で診断する：

$$
\begin{aligned}
r_{e,l} &= \operatorname{clamp}\!\left(10^6\left(\frac{3 q_c}{4\pi\rho_r\kappa_{\mathrm{disp}} n_c}\right)^{1/3},\ 4,\ 25\right)\ [\mu\mathrm{m}], \\
r_{e,i} &= \operatorname{clamp}\!\left(1.15\times 10^6\left(\frac{3 q_i}{4\pi\rho_{i,\mathrm{cld}} n_i}\right)^{1/3},\ 24,\ 120\right)\ [\mu\mathrm{m}], \\
V_{TI,\mathrm{eff}} &= \operatorname{clamp}\!\left(1.12\,\frac{r_{e,i}}{48},\ 0.04,\ 0.35\right)\ [\mathrm{m\ s^{-1}}]
\end{aligned} \tag{5.12}
$$

### 5.5 選択肢 3：`microphysics_scheme = "six_class_2m"`（6 種 2 モーメント、`src/aoba/microphysics_6class.py`）

雨 $(q_r, n_r)$・雪 $(q_s, n_s)$・霰 $(q_g, n_g)$ を含む全 6 種 11 変数を独立予報し、融合 GPU カーネル `microphysics_6class_col` 内で全変換過程を厳密有界な指数変換因子 $1 - e^{-k\Delta t} = -\operatorname{expm1}(-k\Delta t)$ で積分する（Morrison et al., 2005; Seifert & Beheng, 2006）。スケール対応型暖雲自動変換速度 $k_{\mathrm{auto}}$ はスケール指数 $1.27$ に加えて、事前ステップの浅い海洋層積雲境界層重み $w_{\mathrm{sc,pbl}}$ を用いて散乱積雲と全面層積雲の間を滑らかに補間しつつ Liu & Daum (2004) 平均体積半径衝突閾値ゲート $f_{r6}$ および Boutle et al. (2014) 弱上昇流分散ゲート $f_{\mathrm{up,KK}}$ を組み込み、雨滴捕捉強化係数 $E_{\mathrm{accr}}(\Delta x)$ は重複係数 $1.00$ を用いる。さらに $T < 273.15\ \mathrm{K}$ での雪・霰ライミング速度 $k_{\mathrm{rime}}$、重ライミングによる雪 $\to$ 霰変換速度 $k_{s\to g}$、および $T < T_{00p} = 268.16\ \mathrm{K}$ での過冷却雨滴凍結速度 $k_{\mathrm{frz}}$ を計算する：

$$
\begin{aligned}
C_{\mathrm{KK00,6c}}(\Delta x) &= \operatorname{clamp}\!\left(1100\left(\frac{\max(\Delta x,\,50)}{50}\right)^{1.27},\ 1100,\ 1.6\times 10^5\right), \\
w_{\mathrm{sc,pbl}} &= \operatorname{clamp}\!\left(w_{\mathrm{sc}}^{\mathrm{pre}}\operatorname{clamp}\!\left(\frac{\Pi - 0.920\,\Pi_0}{0.020\,\Pi_0},\ 0,\ 1\right),\ 0,\ 1\right), \\
w_{0,\mathrm{up}} &= 0.35 + 0.07\,w_{\mathrm{sc,pbl}}, \qquad f_{\mathrm{up,min}} = 0.42 - 0.34\,w_{\mathrm{sc,pbl}}, \\
f_{\mathrm{up,KK}} &= \begin{cases} f_{\mathrm{up,min}} + (1 - f_{\mathrm{up,min}})\,\sigma\!\left(\dfrac{w_{\mathrm{eff}} - w_{0,\mathrm{up}}}{0.15}\right), & w_{\mathrm{eff}}\ \text{指定時}, \\ 0.75 - 0.15\,w_{\mathrm{sc,pbl}}, & \text{それ以外}, \end{cases} \qquad C_{\mathrm{KK,eff}} = 1100 + \big(C_{\mathrm{KK00,6c}}(\Delta x) - 1100\big)f_{\mathrm{up,KK}}, \\
r_v &= 620.35\left(\frac{\rho_d q_c}{N_{c,\mathrm{cm^{-3}}}}\right)^{1/3}\ [\mu\mathrm{m}], \qquad r_{6,\mathrm{thr}} = (5.5 - 1.2\,w_{\mathrm{warm,kk}}) + 3.5\,w_{\mathrm{sc,pbl}}, \\
f_{r6,\min} &= 0.50 - 0.38\,w_{\mathrm{sc,pbl}}, \qquad f_{r6} = f_{r6,\min} + (1 - f_{r6,\min})\,\sigma\!\left(\frac{r_v - r_{6,\mathrm{thr}}}{1.0 + 0.2\,w_{\mathrm{sc,pbl}}}\right), \\
E_{\mathrm{accr}}(\Delta x) &= \min\!\left(1 + 1.00\left[\frac{\max(\Delta x - 50,\,0)}{1000}\right]^{0.65},\ 5.5\right), \\
k_{\mathrm{auto}} &= C_{\mathrm{KK,eff}}\,f_{r6}\,q_c^{1.47}\,N_{c,\mathrm{cm^{-3}}}^{-1.79}, \qquad k_{\mathrm{accr}} = 67\,E_{\mathrm{rc}}\,E_{\mathrm{accr}}(\Delta x)\,q_r^{1.15}\,q_c^{0.15}, \\
k_{\mathrm{rime}} &= 1.0\,q_s^{0.80} + 1.2\,q_g^{0.80}, \qquad k_{s\to g} = 250\,q_c, \qquad k_{\mathrm{frz}} = 0.015\,\exp\!\big(0.25(268.16 - T)\big)
\end{aligned} \tag{5.13}
$$

均質凍結温度を超える領域（$T_{\mathrm{mid}} > 235.15\ \mathrm{K}$）では、予報雲氷 $q_i$ を保持したまま $q_v + q_c$ に対して液水飽和 $q_{\mathrm{sat},w}$ 基準の純液相 Smith (1990) 飽和調節を実行することで過冷却液水雲の非物理的な氷晶化を防ぎ、液水が消失して（$q_{c,\mathrm{sa}} \le 10^{-12}$）かつ $(1 - \delta_{\mathrm{RH}})q_{\mathrm{sat},i}$ 未満の未飽和状態にあるときに限り湿球上限内で雲氷を昇華させる：

$$
\begin{aligned}
\Delta q_{\mathrm{sub},i} &= \min\!\left(q_i,\ \frac{\max\!\big((1 - \delta_{\mathrm{RH}})q_{\mathrm{sat},i}(T_{\mathrm{sa},\ell}, p) - q_{v,\mathrm{sa},\ell},\ 0\big)}{1 + \dfrac{L_{s0}^2\,q_{\mathrm{sat},i}(T_{\mathrm{sa},\ell}, p)}{c_{pd}\,R_v\,T_{\mathrm{sa},\ell}^2}}\right), \\
q_i &\leftarrow q_i - \Delta q_{\mathrm{sub},i}, \qquad q_v \leftarrow q_{v,\mathrm{sa},\ell} + \Delta q_{\mathrm{sub},i}, \qquad T \leftarrow T_{\mathrm{sa},\ell} - \frac{L_{s0}}{c_{pd}}\Delta q_{\mathrm{sub},i}
\end{aligned} \tag{5.13a}
$$

雲氷凝集（閾値 $q_{i,\mathrm{th,6c}} = \max(q_{io}, 1.0\times 10^{-6})\ \mathrm{kg\ kg^{-1}}$、既定 $q_{io} = 2.0\times 10^{-6}\ \mathrm{kg\ kg^{-1}}$ 超過時の $q_i\to q_s$、基準速度定数 $\beta = 5.0\times 10^{-3}\ \mathrm{s^{-1}}$）に続き、INP 依存の Bigg (1953) / DeMott et al. (2010) 不均一浸漬凍結（基準速度定数 $r_{\mathrm{imm}} = 8.5\times 10^{-7}\ \mathrm{s^{-1}}$ [`mp6_imm_freeze_rate`]、過冷却指数傾き $s_{\mathrm{imm}} = 0.40\ \mathrm{K^{-1}}$ [`mp6_imm_freeze_slope`]）で $T < 268.15\ \mathrm{K}$ の過冷却液水を雲氷へ変換したうえで、氷結晶静電容量・数濃度依存の 2 モーメント Wegener–Bergeron–Findeisen（WBF）蒸気沈着成長（数濃度 $n_{i,\mathrm{m^{-3}}} = \operatorname{clamp}(N_i\rho_d, 10, 2\times 10^6)$、湿球分母 $D_{\mathrm{wb},i} = 1 + L_{s0}^2 q_{\mathrm{sat},i}/(c_{pd} R_v T^2)$）を適用する：

$$
\begin{aligned}
k_{\mathrm{imm}} &= r_{\mathrm{imm}}\,\operatorname{clamp}(f_{\mathrm{INP}},\ 0.05,\ 5.0)\,\operatorname{expm1}\!\big(s_{\mathrm{imm}}\,\operatorname{clamp}(268.15 - T,\ 0,\ 33)\big), \\
\Delta q_{\mathrm{imm}} &= \big[-\operatorname{expm1}\!\big(-\min(k_{\mathrm{imm}}\Delta t,\ 10)\big)\big]\,q_c, \\
k_{\mathrm{WBF}} &= 2.2\times 10^{-5}\,n_{i,\mathrm{m^{-3}}}^{2/3}\,(q_i\rho_d)^{1/3}\,\frac{\max(q_v - q_{\mathrm{sat},i},\ 0)}{q_{\mathrm{sat},i}}, \\
\Delta q_{\mathrm{WBF}} &= \big[1 - \exp(-k_{\mathrm{WBF}}\Delta t)\big]\,\frac{\max(q_v - q_{\mathrm{sat},i},\ 0)}{D_{\mathrm{wb},i}}
\end{aligned} \tag{5.13b}
$$

$T < T_0$ における雲氷凝集の直後、雪・霰による雲氷の捕捉（$q_i \to q_s$: 捕捉効率 $E_{si} = 0.35$、$q_i \to q_g$: $E_{gi} = 0.10$）を比例的な雲氷数濃度減少とともに有界指数積分で計算し、潜熱放出を伴わずに全固相凝結質量を厳密保存する（Morrison et al., 2005; KR03 Eq. A29）：

$$
\begin{aligned}
f_T &= \exp\!\big(\operatorname{clamp}(0.025(T - T_0),\ -3.0,\ 0.0)\big), \\
k_{\mathrm{acc},si} &= E_{si}\,f_T\,q_s^{0.80}, \qquad k_{\mathrm{acc},gi} = 1.2\,E_{gi}\,f_T\,q_g^{0.80}, \qquad k_{\mathrm{acc},i} = k_{\mathrm{acc},si} + k_{\mathrm{acc},gi}, \\
\Delta q_{\mathrm{acc},i} &= \big[-\operatorname{expm1}\!\big(-\min(k_{\mathrm{acc},i}\Delta t,\ 8)\big)\big]\,q_i, \qquad (q_i > 10^{-8},\ q_s + q_g > 10^{-6}), \\
\Delta q_{i\to s,\mathrm{acc}} &= \Delta q_{\mathrm{acc},i}\,\frac{k_{\mathrm{acc},si}}{\max(k_{\mathrm{acc},i},\ 10^{-12})}, \qquad \Delta q_{i\to g,\mathrm{acc}} = \Delta q_{\mathrm{acc},i} - \Delta q_{i\to s,\mathrm{acc}}, \\
n_i &\leftarrow n_i\,\operatorname{clamp}\!\left(1 - \frac{\Delta q_{\mathrm{acc},i}}{\max(q_i,\ 10^{-12})},\ 0,\ 1\right)
\end{aligned} \tag{5.13c}
$$

種別終端落下速度 $(v_i, v_r, v_s, v_g)$ は、上層からの流入沈降フラックスを考慮した実効混合比 $q_{x,\mathrm{eff},k}$、代表雲氷落下速度 $V_{TI} = 1.10\ \mathrm{m\ s^{-1}}$、空気密度補正 $f_\rho$、結晶習性の温度依存補正 $f_{\mathrm{habit}}(T)$（上層寒冷アンビル小結晶の低落下速度化と高温凝集氷晶の迅速降下を分離; Heymsfield & Iaquinta, 2000; Hong et al., 2004）、および $(a_m, \rho_m)$ 由来の種別スケール係数 $(s_r, s_s, s_g)$ から算出する：

$$
\begin{aligned}
q_{i,\mathrm{eff},k} &= \max\!\left(q_{i,k},\ \frac{F_{i,k+1}}{0.2\,\rho_{d,k}}\right), \quad q_{r,\mathrm{eff},k} = \max\!\left(q_{r,k},\ \frac{F_{r,k+1}}{3.0\,\rho_{d,k}}\right), \\
q_{s,\mathrm{eff},k} &= \max\!\left(q_{s,k},\ \frac{F_{s,k+1}}{1.0\,\rho_{d,k}}\right), \quad q_{g,\mathrm{eff},k} = \max\!\left(q_{g,k},\ \frac{F_{g,k+1}}{3.0\,\rho_{d,k}}\right), \\
f_\rho &= \sqrt{\operatorname{clamp}\!\left(\frac{1.2}{\rho_d},\ 0.5,\ 6.0\right)}, \qquad f_{\mathrm{habit}}(T) = 0.75 + 0.25\,\sigma\!\left(\frac{T - 243.15}{7.0}\right), \\
v_{i,\mathrm{sc}} &= \max\!\left(\frac{V_{TI}}{0.35},\ 0.20\right)f_{\mathrm{habit}}(T), \qquad v_i = \operatorname{clamp}\!\left(\left[0.08 + 0.24\left(\frac{q_{i,\mathrm{eff}}}{10^{-4}}\right)^{0.25}\right]v_{i,\mathrm{sc}},\ 0.06\,v_{i,\mathrm{sc}},\ 0.45\,v_{i,\mathrm{sc}}\right), \\
v_r &= \operatorname{clamp}\!\big(6.5\,s_r\,(10^3\rho_d q_{r,\mathrm{eff}})^{0.14} f_\rho,\ 1.0\,s_r,\ 9.5\,s_r\big), \\
v_s &= \operatorname{clamp}\!\big(1.1\,s_s\,(10^3\rho_d q_{s,\mathrm{eff}})^{0.10} f_\rho,\ 0.3\,s_s,\ 2.2\,s_s\big), \qquad v_g = \operatorname{clamp}\!\big(4.2\,s_g\,(10^3\rho_d q_{g,\mathrm{eff}})^{0.18} f_\rho,\ 0.8\,s_g,\ 8.5\,s_g\big)
\end{aligned} \tag{5.14}
$$

雪 $\to$ 霰ライミング変換および Biggs 雨凍結に伴う数濃度移行に加え、$T_k > 273.15\ \mathrm{K}$ の暖気層では局所融解と滞留時間 $\tau_{m,x} = \max(\Delta t, \Delta z_k / v_{x,k})$ に応じた沈降中融解（雪・霰・雲氷）を潜熱上限 $(T_k - T_0)c_{pd}/L_{f0}$ 内で陰的沈降前に実行する：

$$
\begin{aligned}
\Delta n_{s\to g} &= n_s\frac{\Delta q_{s\to g}}{\max(q_s,\ 10^{-12})}, \qquad \Delta n_{r,\mathrm{frz}} = n_r\frac{\Delta q_{r,\mathrm{frz}}}{\max(q_r,\ 10^{-12})}, \qquad n_g \leftarrow n_g + \frac{\Delta q_{c\to g} + \Delta q_{s\to g}}{2.0\times 10^{-7}} + \frac{\Delta q_{r,\mathrm{frz}}}{2.5\times 10^{-7}}, \\
f_{m,x,\mathrm{loc}} &= -\operatorname{expm1}\!\big(-c_{\mathrm{loc},x}(T - T_0)\Delta t\big), \qquad (c_{\mathrm{loc},s}, c_{\mathrm{loc},g}) = (0.008,\ 0.004)\ \mathrm{K^{-1}\ s^{-1}}, \\
\tau_{m,x} &= \max\!\left(\Delta t,\ \frac{\Delta z_k}{v_{x,k}}\right), \qquad f_{m,x,\mathrm{sed}} = s_{\mathrm{mlt}}\!\big[-\operatorname{expm1}\!\big(-c_{m,x}(T_k - T_0)\tau_{m,x}\big)\big], \qquad (c_{m,s}, c_{m,g}, c_{m,i}) = (0.025,\ 0.012,\ 0.050)\ \mathrm{K^{-1}\ s^{-1}}, \\
s_{\mathrm{mlt}} &= \min\!\left(1,\ \frac{\max(T_k - T_0,\ 0)\,c_{pd}/L_{f0}}{\max(\sum_{x\in\{s,g,i\}} f_{m,x,\mathrm{raw}}(q_{x,k} + \frac{\Delta t}{m_k}F_{x,k+1}),\ 10^{-18})}\right)
\end{aligned} \tag{5.14a}
$$

層 $k$ から $k-1$ へのトップダウン陰的上風沈降により中間濃度および下向きフラックス $(q_{x,k}^*, F_{x,k}^*)$ を得る：

$$
q_{x,k}^* = \frac{m_k q_{x,k}^{\mathrm{in}} + \Delta t\,F_{x,k+1}^{\mathrm{in}}}{m_k + \Delta t\,\rho_{d,k} v_{x,k}}, \qquad F_{x,k}^* = \rho_{d,k} v_{x,k} q_{x,k}^*, \qquad x\in\{i, r, s, g\} \tag{5.15}
$$

同一トップダウン鉛直掃引内の各層 $k$ において、合算供給量 $q_{x,\mathrm{avail}} = q_{x,k}^{\mathrm{in}} + (\Delta t / m_k) F_{x,k+1}^{\mathrm{in}}$ に対し、**CGS 空気密度** $\rho_{\mathrm{cgs}} = 10^{-3}\rho_d\ [\mathrm{g\ cm^{-3}}]$ および $q_{x,k}^*$ で評価した Klemp & Wilhelmson (1978, Eq. 2.14a) の通風・拡散定式化による液水飽和 $q_{\mathrm{sat,w}}$ 基準の雨滴蒸発および氷飽和 $q_{\mathrm{sat,i}}$ 基準の雪・霰昇華（雪 $0.65$, 霰 $0.45$、湿球残余上限 `sub_rem` を共有）を作用させ、気柱総水分と湿潤エンタルピーを厳密保存する。最終飽和調節後に新規凝結した液水は $\alpha_{\mathrm{num}}$ を重ねて乗じることなく $n_{c,\mathrm{tgt}}$ へ向かう比例活性化として雲粒数濃度 $n_c$ を更新する：

$$
\begin{aligned}
\rho_{\mathrm{cgs}} &= 10^{-3}\rho_d, \qquad c_{\mathrm{vent},x} = 1.6 + 124.9\,(\rho_{\mathrm{cgs}} q_{x,k}^*)^{0.2046}, \qquad D_{\mathrm{KW},p} = 5.4\times 10^5 + \frac{2.55\times 10^8}{p\,q_{\mathrm{sat},p}}, \\
E_x &= \frac{\alpha_x\,(1 - q_v/q_{\mathrm{sat},p})\,c_{\mathrm{vent},x}\,(\rho_{\mathrm{cgs}} q_{x,k}^*)^{0.525}}{\rho_{\mathrm{cgs}} D_{\mathrm{KW},p}}, \qquad \alpha_r = 1,\ \alpha_s = 0.65,\ \alpha_g = 0.45, \\
\Delta q_{\mathrm{ev},x} &= \min\!\left(\big(1 - e^{-(E_x / q_{x,\mathrm{avail}})\Delta t}\big) q_{x,\mathrm{avail}},\ \frac{\max(q_{\mathrm{sat},p} - q_v,\, 0)}{1 + \frac{L_p^2 q_{\mathrm{sat},p}}{c_{pd} R_v T^2}}\right), \\
\big(q_{x,k}^{n+1},\, F_{x,k}\big) &= \left(1 - \frac{\Delta q_{\mathrm{ev},x}}{q_{x,\mathrm{avail}}}\right)\big(q_{x,k}^*,\, F_{x,k}^*\big), \\
n_{c,\mathrm{act}} &= n_c + \operatorname{clamp}\!\left(\frac{q_c - q_c^{\mathrm{pre}}}{\max(q_c,\ 10^{-12})},\ 0,\ 1\right)\max(n_{c,\mathrm{tgt}} - n_c,\, 0)
\end{aligned} \tag{5.15a}
$$

鉛直沈降とフラックス蒸発後の最終飽和調節は $T_{\mathrm{hom}} = 235.15\ \mathrm{K}$ で分岐し、対称三角形型全水量 PDF（半値幅 $\delta_{\mathrm{RH}} = \min(\delta_{\mathrm{RH,base}} + \delta_{\mathrm{RH,sc}}, 0.34)$）の Smith (1990) サブグリッド凝結を用いる。基底半値幅 $\delta_{\mathrm{RH,base}}$ は $\delta_{\mathrm{RH},0}(\Delta x) = \delta_{\mathrm{RH,b}}\,\operatorname{clamp}((\Delta x_{\mathrm{CRM}} - 100)/1900, 0, 1)$（`mp6_subgrid_drh_base`、既定 $\delta_{\mathrm{RH,b}} = 0.070$）に対しエクスナー LCL 因子 $f_{\mathrm{LCL}}$（$f_{\mathrm{LCL},0} = 0$）、圧力ランプ $f_p(p)$（$p \le 550\ \mathrm{hPa}$ で $\delta_{\mathrm{RH}} \equiv 0$ とし上部対流圏巻雲・成層圏に厳格な $\mathrm{RH}_{\mathrm{mix/ice}} \ge 100\%$ 核形成ゲートを課す）、低温因子 $f_{\mathrm{cold}}$（$250.15\ \mathrm{K}$）、および局所逆転安定度因子 $f_{\mathrm{inv}}$ を乗じて求める。さらに海洋境界層（$\Pi_0 - \Pi \in [0.0035\Pi_0, 0.070\Pi_0]$, $T_{li} > 248.15\ \mathrm{K}$）では Wood & Bretherton (2006) の推定逆転層強度 $\mathrm{EIS}$ から算出する Kawai, Koshiro & Webb (2017, Eq. 3) の推定雲頂エントレインメント指標 $\mathrm{ECTEI}$ と上方逆転から下方伝播する非局所蓋逆転強度 $\delta_{\mathrm{RH,sc}}$ を用いて亜熱帯層積雲の部分凝結および温暖化時の低雲フィードバックを評価する：

$$
\begin{aligned}
\delta_{\mathrm{RH,base}} &= \min\!\left(0.20,\ \delta_{\mathrm{RH},0}(\Delta x)\,f_{\mathrm{LCL}}\,\operatorname{clamp}\!\left(\frac{p - 55000}{25000},\ 0,\ 1\right)\operatorname{clamp}\!\left(\frac{300 - \theta_{li}}{12},\ 0.04,\ 1\right)\operatorname{clamp}\!\left(\frac{T_{li} - 250.15}{20},\ 0.30,\ 1\right)f_{\mathrm{inv}}\right), \\
\mathrm{EIS} &= (\theta_{li,700} - \theta_{li,0}) - \Gamma_{m,850}\max(z_{700} - z_{\mathrm{LCL}},\ 0), \qquad \mathrm{ECTEI} = \mathrm{EIS} - 0.23\,\frac{L_{v0}}{c_{pd}}\max(q_{n,0} - q_{n,700},\ 0), \\
S_{\mathrm{sc},k} &= \max_{j \ge k}\!\big(w_{z,\mathrm{sc},j}\,S_j\,e^{-(z_j - z_k)/450\ \mathrm{m}}\big), \\
w_{\mathrm{sc}} &= f_{\mathrm{ocn}}\,f_{\mathrm{scale}}\,w_{\mathrm{dry}}^{3/2}\,\operatorname{clamp}\!\left(\frac{\mathrm{ECTEI} + 4.5}{5.2},\ 0,\ 1\right)\operatorname{clamp}\!\left(\frac{\mathrm{EIS} - 0.8}{2.4},\ 0,\ 1\right)\operatorname{clamp}\!\left(\frac{T_{li,0} - 267.15}{3.5},\ 0,\ 1\right)w_{\mathrm{coupled}}, \\
\delta_{\mathrm{RH,sc},k} &= w_{z,\mathrm{sc},k}\,\operatorname{clamp}\!\left(\frac{T_{li,k} - 248.15}{12.0},\ 0,\ 1\right)w_{\mathrm{sc}}\,\min\!\big(68.0\max(S_{\mathrm{sc},k} - 0.0018,\ 0),\ 0.30\big), \\
\delta_{\mathrm{RH}} &= \min(\delta_{\mathrm{RH,base}} + \delta_{\mathrm{RH,sc}},\ 0.34), \qquad d_s = \delta_{\mathrm{RH}}\,q_{\mathrm{sat}}(T, p), \qquad u = \frac{q_n - q_{\mathrm{sat}}(T, p)}{d_s}, \\
q_{\mathrm{cond}} &= \begin{cases}
0, & u \le -1, \\
\frac{d_s}{6}(1 + u)^3, & -1 < u \le 0, \\
q_n - q_{\mathrm{sat}} + \frac{d_s}{6}(1 - u)^3, & 0 < u < 1, \\
q_n - q_{\mathrm{sat}}, & u \ge 1
\end{cases}
\end{aligned} \tag{5.15b}
$$

ここで $f_{\mathrm{LCL}} = \operatorname{clamp}((\Pi_0 - \Pi - 0.0025\Pi_0)/(0.0055\Pi_0), 0, 1)$、$f_{\mathrm{inv}} = 1 + 10\operatorname{clamp}(\partial_z\theta_{li}^+ - 0.015, 0, 0.030)$、$w_{\mathrm{dry}} = \operatorname{clamp}((0.58 - \mathrm{RH}_{\mathrm{MFT}})/0.24, 0, 1)$（$\Pi/\Pi_0 \in [0.815, 0.905]$）、$w_{\mathrm{coupled}} = \operatorname{clamp}((0.025 - \partial_z\theta_{li,01})/0.015, 0, 1)$、$f_{\mathrm{scale}} = \operatorname{clamp}((\Delta x_{\mathrm{CRM}} - 100)/1150, 0, 1)$ であり、減衰ニュートン反復によって $T_{li}$ と $\theta_{li}$ を厳密保存する。OSSP 生徒閉鎖（`src/aoba/crm_self_distill.py`, 第 8.7 節）では、無パラメータの Clausius–Clapeyron 飽和調節と、厳密な対称非負 PDF 実行可能区間 $[q_{\mathrm{eq}}, q_{\mathrm{cap}}]$ 上の凸包 3 次サブグリッド凝結補間（式 8.14b）を用い、CRM 上端リッド以高の全層（$k \ge k_{\mathrm{top,crm}}$）で厳密な剛体蓋恒等写像を課す。

### 5.6 選択制 CRM 非誘導帯電落雷・$\mathrm{LNO}_x$ および超高層発光現象 (`lightning_scheme`)

いずれの発雷スキームも地理ルックアップ表を一切用いず、埋め込み CRM が陽的に解像する水物質場・鉛直流場から駆動され、同一形式の `LightningDiagnostics`（サブコラム全発雷率・対地雷率および質量保存型 $\mathrm{LNO}_x$ 沈着フラックス）を SPITFIRE 火災、予報オゾン化学、および陸域・海洋窒素循環へ供給する。

| `lightning_scheme` | 予報電荷変数 | 物理範囲と放電表現 | 計算コストと推奨用途 |
| :--- | :--- | :--- | :--- |
| `"diagnostic"` | なし（診断型） | McCaul et al. (2009) 混相霰–上昇流フラックスおよび IWP 指標と Price & Rind (1993) 冷雲厚 IC/CG 比。 | 追加コスト極小（既定の `lightning_scheme` は `"explicit_bulk"`）。 |
| `"explicit_bulk"` *(既定)* | 5 種水物質電荷密度 $\rho_{q,s}\ (s\in\{c,r,i,s,g\})$ | SCALE-LT 相当の陽的バルク帯電：Takahashi (1978) / Sato et al. (2019) の $T$–LWC 極性反転雲粒捕捉帯電、保存的 3D 移流・重力沈降、FFT ＋ Thomas 厳密ポアソン電場求解、および Dwyer (2003) / Fierro et al. (2013) 絶縁破壊 IC/CG 放電。 | 中程度の CRM 追加コスト（5 種電荷配列＋親ステップ当たり 1 回の非反復 FFT–Thomas 求解）。3D CRM 深対流・雷雲電荷構造研究向け。 |

#### 5.6.1 診断型非誘導帯電スキーム (`lightning_scheme = "diagnostic"`, `src/aoba/lightning.py`)

CRM が陽的に解像する上昇流 $w_+ = \max(\bar{w}_k, 0)$ と霰混合比 $q_g$（`six_class_2m` 有効時は予報 $q_g$、非有効時は $0.25$ 診断霰分配 $q_{g,\mathrm{diag}} = 0.25\,\operatorname{clamp}((T_0 - T)/(T_0 - T_{00p}), 0, 1)\operatorname{clamp}((T - T_{00g})/(T_{0g} - T_{00g}), 0, 1)\,q_p$）から、$-15^\circ\mathrm{C}$ 混合相帯ガウス重み $W_T(T)$ を用いて McCaul et al. (2009) と Saunders et al. (1991) の非誘導帯電指標 $(G_{\max}, G_{\mathrm{chg}})$ および全発雷頻度 $\mathcal{F}_{\mathrm{tot}}$（全球校正係数 $c_{\mathrm{cal}} = 2.1$）を算出する：

$$
\begin{aligned}
W_T(T) &= \exp\!\left(-\left(\frac{T - 258.15}{7.0}\right)^2\right), \\
G_{\max} &= \max_k\!\big[W_T(T_k)\,\rho_{d,k}\,w_{+,k}\,(10^3 q_{g,k})\big], \\
G_{\mathrm{chg}} &= \max_k\!\big[W_T(T_k)\,\rho_{d,k}\,w_{+,k}^{1.65}\,(10^3 q_{g,k})\big]
\end{aligned} \tag{5.16}
$$

$(G_{\max}, G_{\mathrm{chg}})$ および全氷水路 $\mathrm{IWP}_{\mathrm{tot}}$ から McCaul et al. (2009) のフラックス指標 $(F_1, F_2)$ と全発雷頻度密度 $\mathcal{F}_{\mathrm{tot}}$ を算出する：

$$
\begin{aligned}
F_1 &= 0.042\,G_{\mathrm{chg}}, \qquad F_2 = 0.20\,\mathrm{IWP}_{\mathrm{tot}}\left(\frac{G_{\max}}{G_{\max} + 1.8}\right)^2, \\
\mathcal{F}_{\mathrm{tot}} &= \frac{c_{\mathrm{cal}}(0.95 F_1 + 0.05 F_2)}{300\times 10^6}\ [\mathrm{flashes\ m^{-2}\ s^{-1}}]
\end{aligned} \tag{5.17}
$$

雲内放電対対地雷比 $Z$ および対地雷割合 $f_{\mathrm{CG}}$ は Price & Rind (1993, Eq. 1) に従い $0^\circ\mathrm{C}$ 高度（対流圏 $z < 12\ \mathrm{km}$ に限定）から氷雲頂（$q_i + q_{p,\mathrm{ice}} \ge 10^{-5}$、$z < 22\ \mathrm{km}$ に限定して $50\ \mathrm{km}$ 成層圏界面の誤検出を防止）までの冷雲厚 $H\in[5.5, 14.0]\ \mathrm{km}$ の 4 次多項式で与える。Schumann & Huntrieser (2007) の窒素生成量 $Y_{\mathrm{N}} = 3.5\ \mathrm{kg\ N\ flash^{-1}}$ から局所 50%・全球平均 50% の質量保存 $\mathrm{LNO}_x$ 窒素沈着フラックス $D_{\mathrm{N,LNOx}}$ を供給する：

$$
\begin{aligned}
Z &= \operatorname{clamp}\!\big(0.021 H^4 - 0.648 H^3 + 7.493 H^2 - 36.54 H + 63.09,\ 1,\ 19\big), \\
f_{\mathrm{CG}} &= \frac{1}{1 + Z}, \qquad D_{\mathrm{N,LNOx}} = 0.50\,S_{\mathrm{N,loc}} + 0.50\,\overline{S}_{\mathrm{N,glob}}
\end{aligned} \tag{5.18}
$$

#### 5.6.2 陽的バルク帯電・放電スキーム (`lightning_scheme = "explicit_bulk"`, `src/aoba/lightning_explicit.py`)

`explicit_bulk` モードでは、2D/3D CRM 格子上で 5 種の凝結水物質 $s \in \{c, r, i, s_{\mathrm{nw}}, g\}$ の体積電荷密度 $\rho_{q,s}\ [\mathrm{C\ m^{-3}}]$ を陽的に予報する（`six_class_2m` 無効時は上記の $0.25$ 診断霰分配を使用）。対流コア基準スケール $\Delta x_{\mathrm{ref}} = 500\ \mathrm{m}$ を超える水平格子幅 $\Delta x_{\mathrm{eff}} = \max(\sqrt{\Delta x\,\Delta y}, \Delta x_{\mathrm{ref}})$ に対してコア雲水量 $\mathrm{LWC}_{\mathrm{core}} = 10^3\rho_d q_c \sqrt{\Delta x_{\mathrm{eff}}/\Delta x_{\mathrm{ref}}}\ [\mathrm{g\ m^{-3}}]$ を評価し、霰と雲氷・雪の反発衝突に伴う 1 衝突当たりの移動電荷量 $\delta q_{\mathrm{coll}}$ を $-40^\circ\mathrm{C} < T_C < 0^\circ\mathrm{C}$ の過冷却混合相領域で Takahashi (1978) / Saunders & Peck (1998) / Deierling & Petersen (2008) / Sato et al. (2019) の極性反転・着氷降水量（$\mathrm{RAR} = \mathrm{LWC}_{\mathrm{core}} v_{t,g}$、$\mathrm{RAR}_0 = 1.6\ \mathrm{g\ m^{-2}\ s^{-1}}$）・対流上昇流ゲート（$w_+ = \max(w, 0)$、$w_0 = \operatorname{clamp}(w_{0,\mathrm{ref}}\,(2000\ \mathrm{m} / \Delta x_{\mathrm{eff}})^{0.35}\,c_{w,\mathrm{3D}},\ 0.1,\ 6.5)\ [\mathrm{m\ s^{-1}}]$、ここで $w_{0,\mathrm{ref}} = 2.5\ \mathrm{m\ s^{-1}}$、$c_{w,\mathrm{3D}}$ は 3D で $0.62$・2D で $1.0$）・雲粒数濃度ゲート $f_{\mathrm{drop}}\in[0.003, 3.35]$（半飽和スケール $N_{c,0} = 1.25\times 10^8\ \mathrm{m^{-3}}$）で与え（$\delta q_{\max} = 1.0\times 10^{-13}\ \mathrm{C}$ = $100\ \mathrm{fC}$; Mansell et al., 2005）、さらに $-9^\circ\mathrm{C} < T_C < -2^\circ\mathrm{C}$ の着氷帯では Hallett–Mossop 二次氷晶破砕増殖 $N_{i,\mathrm{HM}}$ を考慮する：

$$
\begin{aligned}
T_{\mathrm{rev}}(\mathrm{LWC}_{\mathrm{core}}) &= -10.0 - 10.0\,\tanh\!\big(0.65(\mathrm{LWC}_{\mathrm{core}} - 0.55)\big), \\
f_{\mathrm{drop}} &= \operatorname{clamp}\!\left(0.003 + \frac{3.347\,(N_{c,\mathrm{STP}} / N_{c,0})^3}{1 + (N_{c,\mathrm{STP}} / N_{c,0})^3},\ 0.0,\ 3.35\right), \\
\delta q_{\mathrm{coll}} &= \delta q_{\max}\,\tanh\!\left(\frac{T_C - T_{\mathrm{rev}}}{4.0}\right)\frac{\mathrm{LWC}_{\mathrm{core}}}{\mathrm{LWC}_{\mathrm{core}} + 0.15}\,\frac{\mathrm{RAR}^2}{\mathrm{RAR}^2 + \mathrm{RAR}_0^2}\,\frac{w_+^2}{w_+^2 + w_0^2}\,f_{\mathrm{drop}}\,\sigma\!\left(\frac{T_C + 40}{3.0}\right)\sigma\!\left(-\frac{T_C}{1.5}\right)\,\mathbf{1}_{T_C < 0}, \\
N_{i,\mathrm{eff}} &= \max\!\left(N_i,\ 0.65\,N_{i,\mathrm{MP}},\ 4.0\times 10^4\,\max\!\left(1 - \frac{|T_C + 5.5|}{3.5},\ 0\right)\frac{\mathrm{LWC}_{\mathrm{core}}}{\mathrm{LWC}_{\mathrm{core}} + 0.10}\right), \\
N_{x,\mathrm{eff}} &= \max\!\left(N_x,\ 0.65\,N_{x,\mathrm{MP}}\right), \qquad x\in\{s, g\}
\end{aligned} \tag{5.19}
$$

ここで $\sigma(x) = (1 + e^{-x})^{-1}$、$N_{c,\mathrm{STP}} = \rho_0 n_c$（$\rho_0 = 1.225\ \mathrm{kg\ m^{-3}}$、$N_{c,0} = 1.25\times 10^8\ \mathrm{m^{-3}} = 125\ \mathrm{cm^{-3}}$; Avila et al., 1998; Mansell & Ziegler, 2013; Thornton et al., 2017）である。重力捕捉衝突頻度 $R_{gi}, R_{gs}$ は上昇流コア共存係数 $C_{\mathrm{clump}} = \Delta x_{\mathrm{eff}} / \Delta x_{\mathrm{ref}}$ と反発割合 $\alpha_{\mathrm{reb}} = 0.90$ を含み、晴天イオン導電緩和（$\tau_{\mathrm{ion}} = 600\ \mathrm{s}$; Chiu, 1978）との厳密指数積分 $\Delta t_{\mathrm{chg}} = \tau_{\mathrm{ion}}(1 - e^{-\Delta t / \tau_{\mathrm{ion}}})$ で生成された電荷増分をクランプ切捨てせず、準定常絶縁破壊空間電荷包絡尺度 $Q_{\mathrm{break}} = 3.0\ \mathrm{nC\ m^{-3}}$（Stolzenburg et al., 1998）に対する気柱最大比から非有界の複数回放電サイクル倍率 $M_{\mathrm{cyc}}$ へ連続変換し、鉛直双極子構造と衝突頻度・雲粒数濃度への線形応答を保ったまま全 5 種の移流・沈降・融解移行・乾燥漏洩緩和（$\tau_{\mathrm{dry}} = 300\ \mathrm{s}$）方程式へ結合する：

$$
\begin{aligned}
R_{gx} &= C_{\mathrm{clump}}\,\alpha_{\mathrm{reb}}\,\frac{\pi}{4}(D_g + D_x)^2\,|v_{t,g} - v_{t,x}|\,N_g N_x, \qquad x\in\{i, s\}, \\
M_{\mathrm{cyc}} &= \max\!\left(1,\ \frac{\max_k \max(|\Delta\rho_{q,i}^{\mathrm{raw}}|,\ |\Delta\rho_{q,s}^{\mathrm{raw}}|,\ |\Delta\rho_{q,g}^{\mathrm{raw}}|)}{Q_{\mathrm{break}}}\right), \qquad \Delta\rho_{q,x} = \frac{\Delta\rho_{q,x}^{\mathrm{raw}}}{M_{\mathrm{cyc}}}, \quad \Delta\rho_{q,g} = -(\Delta\rho_{q,i} + \Delta\rho_{q,s}), \\
\frac{\partial \rho_{q,s}}{\partial t} &= -\nabla_h\cdot(\mathbf{u}_h \rho_{q,s}) - \frac{\partial}{\partial z}\big[(w - v_{t,s})\rho_{q,s}\big] + S_{\mathrm{ni},s} + S_{\mathrm{melt},s} - \frac{\rho_{q,s}}{\tau_{\mathrm{rel},s}}
\end{aligned} \tag{5.20}
$$

$T > T_0 = 273.15\ \mathrm{K}$ の融解層では、雪および霰の保有電荷が時定数 $180\ \mathrm{s}$ の指数緩和則で雨へ保存的に移行する：

$$
\begin{aligned}
f_{\mathrm{melt},q} &= \operatorname{clamp}\!\left(\frac{T - T_0}{3.0},\ 0,\ 1\right)\big(1 - e^{-\Delta t / 180}\big), \\
\rho_{q,r} &\leftarrow \rho_{q,r} + f_{\mathrm{melt},q}(\rho_{q,s} + \rho_{q,g}), \qquad \rho_{q,s} \leftarrow (1 - f_{\mathrm{melt},q})\rho_{q,s}, \qquad \rho_{q,g} \leftarrow (1 - f_{\mathrm{melt},q})\rho_{q,g}
\end{aligned} \tag{5.20a}
$$

総空間電荷密度 $\rho_q = \sum_s \rho_{q,s}$ に対する水平周期・上下端接地 Dirichlet 境界条件 $\Phi_e(0) = \Phi_e(z_{\mathrm{top}}) = 0$ のポアソン方程式は、水平 2D 実数 FFT の離散固有値 $\lambda_{m,n}$ ごとに鉛直伸縮格子有限体積三重対角系（$\Delta z_{\mathrm{dn},0} = \frac{1}{2}\Delta z_0$, $\Delta z_{\mathrm{dn},k} = \Delta z_{\mathrm{up},k-1} = \frac{1}{2}(\Delta z_{k-1} + \Delta z_k)$, $\Delta z_{\mathrm{up},N_z-1} = \frac{1}{2}\Delta z_{N_z-1}$, $c_{\mathrm{dn},k} = 1/\Delta z_{\mathrm{dn},k}$, $c_{\mathrm{up},k} = 1/\Delta z_{\mathrm{up},k}$）を Thomas 法で直接解き、3 次元電場 $\mathbf{E} = -\nabla \Phi_e$ を復元する：

$$
\begin{aligned}
\nabla^2 \Phi_e &= -\frac{\rho_q}{\varepsilon_0}, \qquad \lambda_{m,n} = \frac{4}{\Delta x^2}\sin^2\!\left(\frac{\pi m}{N_x}\right) + \frac{4}{\Delta y^2}\sin^2\!\left(\frac{\pi n}{N_y}\right), \\
-c_{\mathrm{dn},k}\,\hat{\Phi}_{k-1} &+ \big(c_{\mathrm{dn},k} + c_{\mathrm{up},k} + \Delta z_k\,\lambda_{m,n}\big)\hat{\Phi}_k - c_{\mathrm{up},k}\,\hat{\Phi}_{k+1} = \frac{\Delta z_k}{\varepsilon_0}\hat{\rho}_{q,k}, \\
E_{x,i} &= -\frac{\Phi_{i+1} - \Phi_{i-1}}{2\Delta x}, \qquad E_{y,j} = -\frac{\Phi_{j+1} - \Phi_{j-1}}{2\Delta y}, \qquad E_{z,k} = -\frac{1}{2}\left(\frac{\Phi_{k+1} - \Phi_k}{\Delta z_{\mathrm{up},k}} + \frac{\Phi_k - \Phi_{k-1}}{\Delta z_{\mathrm{dn},k}}\right)
\end{aligned} \tag{5.21}
$$

各種電荷密度のクランプは通常稼働時ヒット率 0% の最終オーバーフロー保護上限（$|\rho_{q,s}| \le 1.0\ \mathrm{mC\ m^{-3}}$）のみとし、物理的な空間電荷量は絶縁破壊放電そのものによって制御される。最大電場強度 $|\mathbf{E}|$ が絶縁破壊閾値 $E_{\mathrm{crit}}$（$E_{\mathrm{crit},0} = 110\ \mathrm{kV\ m^{-1}}$; Marshall et al., 1995; Fierro et al., 2013; Sato et al., 2019）を超過すると、$|\mathbf{E}| \ge 0.30\,E_{\mathrm{crit}}$ の放電路（Fierro et al., 2013）内で中和率 $f_{\mathrm{neut}} = \min\big(0.30\operatorname{clamp}(\max(|\mathbf{E}|/E_{\mathrm{crit}}), 1.0, 6.0),\ 0.85\big)$ で中和し、純粋な雲内放電（IC）では正負双極子電荷積分（$Q_+ = \int_{\mathrm{chan}} \rho_q^+\,dV$, $Q_- = \int_{\mathrm{chan}} (-\rho_q)^+\,dV$, $Q_{\mathrm{pair}} = \min(Q_+, Q_-)$）を等量化して総電荷を厳密保存する：

$$
\begin{aligned}
E_{\mathrm{crit}} &= E_{\mathrm{crit},0}\left(\frac{\Delta x_{\mathrm{ref}}}{\Delta x_{\mathrm{eff}}}\right)^{0.35}\max\!\left(\frac{\rho_d}{\rho_0},\ 0.05\right), \\
f_{\mathrm{neut}} &= \min\!\left(0.30\,\operatorname{clamp}\!\left(\max\frac{|\mathbf{E}|}{E_{\mathrm{crit}}},\ 1.0,\ 6.0\right),\ 0.85\right), \\
\Delta\rho_{q,s}^{\mathrm{neut}} &= -f_{\mathrm{vox}}\,\rho_{q,s}, \qquad f_{\mathrm{vox}} = \begin{cases}
f_{\mathrm{neut}}, & \text{対地放電 (CG)}, \\
f_{\mathrm{neut}}\,\frac{Q_{\mathrm{pair}}}{Q_+}, & \text{雲内放電 (IC) かつ }\rho_q > 0, \\
f_{\mathrm{neut}}\,\frac{Q_{\mathrm{pair}}}{Q_-}, & \text{雲内放電 (IC) かつ }\rho_q < 0
\end{cases}
\end{aligned} \tag{5.22}
$$

放電路が $z_{\mathrm{cg,max}} = 7.5\ \mathrm{km}$ AGL 以下に達するか $|E_z(z_0)| \ge 0.08\,E_{\mathrm{crit}}(z_0)$ を満たす場合、$f_{\mathrm{CG}}$ は下層対全層の正規化静電場エネルギー比から決まり、全発雷頻度密度 $\mathcal{F}_{\mathrm{tot}}$ は中和双極子電荷量（$Q_{\mathrm{flash}} = 15.0\ \mathrm{C\ flash^{-1}}$; Fierro et al., 2013; Rakov & Uman, 2003）から診断される：

$$
\begin{aligned}
\mathcal{F}_{\mathrm{tot}} &= \frac{1}{2\,Q_{\mathrm{flash}}\,\Delta t}\int_0^{z_{\mathrm{top}}} \left|\sum_s \Delta\rho_{q,s}^{\mathrm{neut}}\right|\,dz\ [\mathrm{flashes\ m^{-2}\ s^{-1}}], \\
f_{\mathrm{CG}} &= \mathbf{1}_{\mathrm{ground\text{-}link}}\,\operatorname{clamp}\!\left(\frac{\int_0^{z_{\mathrm{cg,max}}}(|\mathbf{E}|/E_{\mathrm{crit}})^2\,dz}{\int_0^{z_{\mathrm{top}}}(|\mathbf{E}|/E_{\mathrm{crit}})^2\,dz},\ 0.05,\ 0.80\right), \\
D_{\mathrm{N,LNOx}} &= 0.50\,Y_{\mathrm{N}}\mathcal{F}_{\mathrm{tot}} + 0.50\,\overline{Y_{\mathrm{N}}\mathcal{F}_{\mathrm{tot}}}_{\mathrm{glob}}
\end{aligned} \tag{5.23}
$$

予報オゾン化学（`src/aoba/ozone_chemistry.py`）では、気柱 $\mathrm{LNO}_x$ 生成量 $D_{\mathrm{N,LNOx}}\ [\mathrm{kg\ N\ m^{-2}\ s^{-1}}]$ を対流圏内（$f_{\mathrm{trop}}$）の $350\ \mathrm{hPa}$ 中心ガウス重み分布 $w_{\mathrm{LNOx},k}$（Pickering et al., 1998）に従って上部対流圏アンビル層へ鉛直配分する：

$$
w_{\mathrm{LNOx},k} = \exp\!\left[-\left(\frac{p_k/100 - 350}{180}\right)^2\right] f_{\mathrm{trop}}(p_k), \qquad \left.\frac{\partial\chi_{\mathrm{NOx},k}}{\partial t}\right|_{\mathrm{LNOx}} = \frac{M_d}{M_{\mathrm{N}}}\,\frac{D_{\mathrm{N,LNOx}}\,w_{\mathrm{LNOx},k}\,m_k}{\rho_{d,k}\Delta z_k\sum_m w_{\mathrm{LNOx},m}\,m_m} \tag{5.23a}
$$

オンライン代理スーパーパラメタリゼーション（`enable_crm_self_distill = true`）有効時は、2 km CRM 発雷を活性教師セル集合上で実行し、15 個の普遍的コラム特徴量 $\mathbf{x}$ から発雷確率 $p_{\mathrm{strike}}$・条件付き対数圧縮発雷強度 $\ln(1 + \mathcal{F}_{\mathrm{tot}}/\mathcal{F}_0)$（$\mathcal{F}_0 = 10^{-13}\ \mathrm{flashes\ m^{-2}\ s^{-1}}$）・対地雷割合 $f_{\mathrm{CG}}$・冷雲厚 $H_{\mathrm{cold}}/15\ \mathrm{km}$ を予測する 2 段階 Hurdle MLP（`LightningSelfDistillNet`）によって全生徒セルへオンライン蒸留する。推論時は経験的閾値および事後ゲイン補正を持たない純粋な非誘導混相存在ガード $g_{\mathrm{mix}}$（$-40\,^\circ\mathrm{C} < T < 0\,^\circ\mathrm{C}$ に氷と過冷却液水の双方が存在）のみを課し、二重領域リング・リザーバ GPU バッファ上で二値交差エントロピーおよびシフト Poisson 逸脱度損失により学習する（第 8.7 節、式 8.16b）：

$$
\begin{aligned}
g_{\mathrm{mix}} &= \mathbb{I}\!\left[\mathrm{IWP}_{\mathrm{mix}} > 10^{-5}\ \mathrm{kg\ m^{-2}}\ \land\ \mathrm{LWC}_{\mathrm{mix}} > 10^{-6}\ \mathrm{kg\ m^{-2}}\right], \\
p_{\mathrm{strike}} &= g_{\mathrm{mix}}\,\sigma(z_{\mathrm{act}}), \qquad \hat{\mathcal{F}}_{\mathrm{student}} = p_{\mathrm{strike}}\,\mathcal{F}_0\,\operatorname{expm1}\!\Big(\min\!\big(\operatorname{softplus}(z_{\mathrm{rate}}),\ 14.0\big)\Big)
\end{aligned} \tag{5.23b}
$$

#### 5.6.3 任意オプション：超高層発光現象 TLE モデル（スプライトハロー・レッドスプライト・エルブス・ブルージェット・巨大ジェット）(`enable_red_sprites = true`, `src/aoba/red_sprites.py`)

`enable_red_sprites = true`（既定 `true`）を有効化すると、地理マップを一切用いず AOBA 上部大気 $(\rho, T)$ へ静水圧接続した 26 層の中間圏鉛直格子（$z \in [38, 88]\ \mathrm{km}$, $\Delta z = 2\ \mathrm{km}$；モデル上端 `z_top >= 70 km` では解像された $\rho(z)$ を直接内挿し、上端より上空では中間圏気温減率 $T_{\mathrm{eff}}(z)$ に基づく静水圧外挿を実行）上で、5 種類の超高層発光現象（TLE：スプライトハロー、即発・遅延レッドスプライト、エルブス（ELVES）、ブルージェット（Blue Jets）、および巨大ジェット（Gigantic Jets））の発生頻度、$\mathrm{N}_2$ 光学発光、および中間圏 $\mathrm{NO}_x$ 生成を評価する。薄明遷移重み $f_{\mathrm{day}}(\mu_0)$ により Wait & Spies (1964) / Pasko et al. (1997) の昼夜 D 層電子密度 $N_e(z)$（夜間 $h' = 85\ \mathrm{km}, \beta = 0.50\ \mathrm{km}^{-1}$、昼間 $h' = 70\ \mathrm{km}, \beta = 0.30\ \mathrm{km}^{-1}$）と全導電率 $\sigma(z)$（$55\ \mathrm{km}$ 以下でスケールハイト $6\ \mathrm{km}$、$55\ \mathrm{km}$ 超で $16\ \mathrm{km}$ へ折れ曲がる宇宙線イオン導電率ロールオーバーを含む；Pasko et al., 1997, Fig. 6b）を与え、誘電緩和時間 $\tau_\sigma(z) = \varepsilon_0/\sigma(z)$ を求める：

$$
\begin{aligned}
f_{\mathrm{day}} &= \operatorname{clamp}\!\left(\frac{\mu_0 + 0.10}{0.20},\ 0,\ 1\right), \qquad h' = 85(1 - f_{\mathrm{day}}) + 70 f_{\mathrm{day}}, \qquad \beta = 0.50(1 - f_{\mathrm{day}}) + 0.30 f_{\mathrm{day}}, \\
T_{\mathrm{eff}}(z) &= \operatorname{clamp}\!\big(T_{\mathrm{top}} - 1.8\,\operatorname{clamp}(z_{\mathrm{km}} - 50,\ 0,\ 35),\ 185,\ 265\big), \qquad \rho(z) = \rho_{\mathrm{top}}\exp\!\left(-\frac{z_{\mathrm{km}} - z_{\mathrm{top,km}}}{R_d\bar{T}/(10^3 g)}\right), \\
N_e(z) &= 1.43\times 10^{13}\exp\!\big(-0.15\,h' + (\beta - 0.15)(z_{\mathrm{km}} - h')\big)\ [\mathrm{m^{-3}}], \\
\sigma(z) &= q_e N_e(z)\,\mu_{e0}\frac{N_0}{N(z)} + 5\times 10^{-14}\exp\!\left(\frac{\min(z_{\mathrm{km}}, 55)}{6.0} + \frac{\max(z_{\mathrm{km}} - 55,\ 0)}{16.0}\right), \qquad \tau_\sigma(z) = \frac{\varepsilon_0}{\sigma(z)}
\end{aligned} \tag{5.24}
$$

放電時定数 $\tau_f = 1\ \mathrm{ms}$ で鉛直電荷モーメント変化 $\Delta M_Q = Q_{\mathrm{CG}} z_Q\ [\mathrm{C\ km}]$ を除去する対地雷（CG）上空の鏡像双極子準静電場 $E_{\mathrm{QE}}(z)$ に対し、誘電緩和遮蔽係数（$r = \tau_\sigma/\tau_f$, $u = \ln r$）を解析的に適用し、Townsend 密度相似則による通常絶縁破壊電場 $E_k(z) = E_{k0}(N/N_0)$（$E_{k0} = 3.2\times 10^6\ \mathrm{V\ m^{-1}} \approx 120\ \mathrm{Td}$; Pasko et al., 1997）と比較する：

$$
\begin{aligned}
E_{\mathrm{QE}}(z) &= \frac{\Delta M_Q}{\pi\varepsilon_0}\frac{z}{(z^2 - z_Q^2)^2}, \\
E_{\mathrm{peak}}(z) &= E_{\mathrm{QE}}(z)\,\exp\!\left(-\frac{u}{e^u - 1}\right), \qquad E_k(z) = E_{k0}\frac{N(z)}{N_0}
\end{aligned} \tag{5.25}
$$

スプライトハローは $E_{\mathrm{peak}} \ge 0.50\,E_k$（Qin et al., 2014）、即発下方ストリーマは $E_{\mathrm{peak}} \ge E_k$（Luque & Ebert, 2009）、$\mathrm{O}^- + \mathrm{N}_2 \to \mathrm{N}_2\mathrm{O} + e^-$ 結合電子脱離による亜破壊遅延スプライトは $\tau_\sigma \ge 1.5\ \mathrm{ms}$ の夜間中間圏で $0.70\,E_k \le E_{\mathrm{peak}} < E_k$ を満たすときに発火する（Luque & Gordillo-Vázquez, 2012）。対数正規 CG 電荷モーメント分布（$\sigma_{\ln} = 1.15$）の超過確率を $\operatorname{erfc}$ で解析積分し、下方ストリーマの終端高度 $z_{\mathrm{stop}}$ は Ebert et al. (2010) の正・負ストリーマ安定電場（$E_{\mathrm{st},0}^+ = 4.4\times 10^5$, $E_{\mathrm{st},0}^- = 1.25\times 10^6\ \mathrm{V\ m^{-1}}$）で決定する：

$$
\begin{aligned}
P(\Delta M_Q \ge \Delta M_{Q,\mathrm{crit}}) &= \frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln(\Delta M_{Q,\mathrm{crit}} / \Delta M_{Q,\mathrm{med}})}{\sqrt{2}\,\sigma_{\ln}}\right), \\
z_{\mathrm{stop}} &= \min\!\big\{z \le z_{\mathrm{init}} : E_{\mathrm{peak}}(z) \ge E_{\mathrm{st}}^\pm(z)\big\}
\end{aligned} \tag{5.26}
$$

$\mathrm{N}_2$ 第 1 正帯（$1\mathrm{PN}_2$、深紅 650–750 nm；$A_{1P} = 1.7\times 10^5\ \mathrm{s^{-1}}$、約 $53\ \mathrm{km}$ 以下で $\mathrm{N}_2$ 衝突消光）および第 2 正帯（$2\mathrm{PN}_2$、青紫 337 nm；$A_{2P} = 2.0\times 10^7\ \mathrm{s^{-1}}$、約 $30\ \mathrm{km}$ 以下で $\mathrm{O}_2$ 衝突消光）の消光係数 $Q_{1P}, Q_{2P}$ により上部赤・下部青いひげの色遷移を再現し（Pasko et al., 1997）、中間圏 $\mathrm{NO}_x$ 生成量は Sentman et al. (2008; $Y_{\mathrm{NOx,sp}} = 5\times 10^{22}\ \mathrm{molecules\ sprite^{-1}}$) に従う：

$$
\begin{aligned}
Q_{1P}(z) &= \frac{A_{1P}}{A_{1P} + k_{q,1P} f_{\mathrm{N}_2} N(z)}, \qquad Q_{2P}(z) &= \frac{A_{2P}}{A_{2P} + k_{q,2P} f_{\mathrm{O}_2} N(z)}, \\
S_{\mathrm{NOx,TLE}} &= \mathcal{F}_{\mathrm{sprite}}\,Y_{\mathrm{NOx,sp}}\,\operatorname{clamp}\!\left(\frac{z_{\mathrm{init}} - z_{\mathrm{stop}}}{25\ \mathrm{km}},\ 0.3,\ 2.0\right) + \mathcal{F}_{\mathrm{GJ}}\,Y_{\mathrm{NOx,GJ}}
\end{aligned} \tag{5.27}
$$

`lightning_scheme = "explicit_bulk"` が 3D 電荷密度を保持するときは実電荷分布から電荷重心高度 $z_Q$ と正極性 +CG 割合 $f_{+\mathrm{CG}}$ を診断し（層状アンビル指標 $f_{\mathrm{anvil}}$ と 50/50 統合）、極性重み $w_{\mathrm{pol}} = f_{+\mathrm{CG}} + 0.12(1 - f_{+\mathrm{CG}})$ でスプライト頻度を重み付けするとともに、99 パーセンタイル換算電場 $x_E = \operatorname{clamp}(E_{\mathrm{peak},99}/E_k, 0, 4.0)$ とストリーマ先端増強係数 $B_{\mathrm{str}}(z)$（活動ストリーマ内 $12$、外部 $1$）から $1\mathrm{PN}_2$/$2\mathrm{PN}_2$ 発光輝度 $I_{1P}, I_{2P}\ [\mathrm{kR}]$ を算出する：

$$
\begin{aligned}
f_{\mathrm{anvil}} &= \operatorname{clamp}\!\left(0.5\frac{\mathrm{IWP}}{\mathrm{IWP} + 0.25} + 0.5\operatorname{clamp}\!\left(\frac{H_{\mathrm{cold}} - 6.0}{7.0},\ 0,\ 1\right),\ 0,\ 1\right), \\
\Delta M_{Q,\mathrm{med}} &= 22.0 + 48.0\,f_{\mathrm{anvil}}\ [\mathrm{C\ km}], \qquad w_{\mathrm{pol}} = f_{+\mathrm{CG}} + 0.12(1 - f_{+\mathrm{CG}}), \\
\mathcal{F}_{\mathrm{sprite}} &= \mathcal{F}_{\mathrm{CG}}\,w_{\mathrm{pol}}\,\big(P_{\mathrm{prompt}} + P_{\mathrm{delay}}\big), \qquad \mathcal{F}_{\mathrm{halo}} = \mathcal{F}_{\mathrm{CG}}\,P_{\mathrm{halo}}, \\
I_{1P} &= \max_z\!\big[4500\,B_{\mathrm{str}}(z)\,\mathbf{1}_{x_E > 0.20}\,e^{-2.8/\max(x_E, 0.20)}\,Q_{1P}(z)\big]\ [\mathrm{kR}], \\
I_{2P} &= \max_z\!\big[1800\,B_{\mathrm{str}}(z)\,\mathbf{1}_{x_E > 0.25}\,e^{-4.2/\max(x_E, 0.25)}\,Q_{2P}(z)\big]\ [\mathrm{kR}]
\end{aligned} \tag{5.27a}
$$

さらに同一 TLE モジュール内で、夜間 D 層下端における電磁パルス（EMP）起因のエルブス（ELVES；Inan et al., 1991; Barrington-Leigh & Inan, 1999；帰還雷撃速度 $v_{\mathrm{rs}} = 1.5\times 10^8\ \mathrm{m\ s^{-1}}$、斜距離 $R = 150\ \mathrm{km}$、中央ピーク電流 $I_{\mathrm{med}} = 24.0 + 18.0\,f_{\mathrm{anvil}}\ [\mathrm{kA}]$、対数正規分散 $\sigma_{\ln,I} = 0.72$、閾値 $E_{\mathrm{EMP}} \ge 0.45\,E_k(z_{\mathrm{ion}})$）、オーバーシュート雲頂（$z_{\mathrm{cld}} \gtrsim 11.5\ \mathrm{km}$）から成層圏へ伸展するブルージェット（Blue Jets）、および夜間高雲頂（$z_{\mathrm{cld}} \gtrsim 14.2\ \mathrm{km}$）から電離圏下端まで直接架橋する巨大ジェット（Gigantic Jets；Pasko et al., 2002; Krehbiel et al., 2008；$Y_{\mathrm{NOx,GJ}} = 5\times 10^{23}\ \mathrm{molecules\ GJ^{-1}}$）も同時に評価する：

$$
\begin{aligned}
E_{\mathrm{EMP}} &= \frac{\mu_0 v_{\mathrm{rs}} I_{\mathrm{peak}}}{2\pi R}\sin\theta\,\exp(-3.2\,f_{\mathrm{day}}), \\
\mathcal{F}_{\mathrm{ELVES}} &= \mathcal{F}_{\mathrm{CG}}\,\frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln(I_{\mathrm{crit}} / I_{\mathrm{med}})}{\sqrt{2}\,\sigma_{\ln,I}}\right), \qquad \mathcal{F}_{\mathrm{GJ}} = \mathcal{F}_{\mathrm{BJ}}\cdot 0.14\,\sigma\!\left(\frac{z_{\mathrm{cld}} - 14.2}{0.85}\right)(1 - 0.85\,f_{\mathrm{day}})\,\min\!\left(\frac{P_{\mathrm{halo}}}{0.05}, 1.5\right)
\end{aligned} \tag{5.28}
$$

ブルージェットの発火頻度 $\mathcal{F}_{\mathrm{BJ}}$ および到達高度 $z_{\mathrm{BJ,top}}$ は、オーバーシュート雲頂高度 $z_{\mathrm{cld}}$、アンビル近傍電場 $E_{\mathrm{cld,eff}}$、および正ストリーマ安定電場 $E_{\mathrm{st}}^+(z_{\mathrm{cld}})$ から次式で与えられる：

$$
\begin{aligned}
z_{\mathrm{cld}} &= \operatorname{clamp}\!\big(4.8 + \operatorname{clamp}(H_{\mathrm{cold}},\ 0,\ 14),\ 4.8,\ 18.0\big)\ [\mathrm{km}], \qquad g_{\mathrm{ov}} = \sigma\!\left(\frac{z_{\mathrm{cld}} - 11.5}{1.2}\right)f_{\mathrm{anvil}}, \\
E_{\mathrm{cld,eff}} &= \frac{10^3\,\Delta M_{Q,\mathrm{med}}}{2\pi\varepsilon_0\,(3500\ \mathrm{m})^3}\,g_{\mathrm{ov}}, \qquad r_{\mathrm{BJ}} = \frac{E_{\mathrm{cld,eff}}}{E_{\mathrm{st},0}^+\exp(-z_{\mathrm{cld}} / 7.2\ \mathrm{km})}, \\
\mathcal{F}_{\mathrm{BJ}} &= \mathcal{F}_{\mathrm{CG}}\cdot 0.008\,g_{\mathrm{ov}}\cdot\frac{1}{2}\operatorname{erfc}\!\left(\frac{\ln(1.8 / \max(r_{\mathrm{BJ}},\ 10^{-4}))}{\sqrt{2}\,\sigma_{\ln}}\right), \qquad z_{\mathrm{BJ,top}} = \operatorname{clamp}\!\big(z_{\mathrm{cld}} + 14.0 + 10.0\tanh r_{\mathrm{BJ}},\ 24.0,\ 44.0\big)\ [\mathrm{km}]
\end{aligned} \tag{5.28b}
$$

---

## 6. 境界層乱流・粗度サブレイヤ (RSL)・MYNN 2.5・3D Smagorinsky–Lilly SGS

### 6.1 植生および海面の空力粗度長 (`src/aoba/turbulence.py`)

植生上のゼロ面変位 $d_0$ および粗度長 $(z_{0m}, z_{0h})$ は、自律成長した樹冠高さ $h_c$ と露出葉面積指数 $\mathrm{LAI}$ から修正 Raupach (1994, Eqs. 8, 10–11) の解析則で決定する（$z_{0,\mathrm{soil}} = 0.01\ \mathrm{m}$）：

$$
x = \sqrt{3.75\,\max(\mathrm{LAI}, 10^{-4})}, \qquad 1 - \frac{d_0}{h_c} = \frac{1 - e^{-x}}{x}, \qquad \frac{u_*}{U_h} = \min\!\left(\sqrt{0.003 + 0.075\,\mathrm{LAI}},\ 0.24\right) \tag{6.1}
$$

これから植生面の運動量およびスカラー空力粗度長を得る：

$$
z_{0m,\mathrm{land}} = \max\!\left(h_c\left(1 - \frac{d_0}{h_c}\right)\exp\!\left(-\frac{\kappa}{u_*/U_h}\right),\ z_{0,\mathrm{soil}}\right), \qquad z_{0h,\mathrm{land}} = e^{-2} z_{0m,\mathrm{land}} \tag{6.2}
$$

海面粗度長は海流相対風速 $\mathbf{u}_{\mathrm{rel}} = \mathbf{u}_1 - \mathbf{u}_{\mathrm{ocn}}$ に駆動される COARE 3.5 バルク定式化（Fairall et al., 2003, Eq. 28; Edson et al., 2013; $\nu_a = 1.5\times 10^{-5}\ \mathrm{m^2\ s^{-1}}$）に従い、滑面粘性項と高風速域で飽和する風速依存 Charnock 係数 $\alpha_{\mathrm{Ch}}(u_*)$、および粗度レイノルズ数 $R_r = u_* z_{0m,\mathrm{ocn}}/\nu_a$ に伴うスカラー粗度低下則で構成する。さらに予報海洋波浪有効時（`src/aoba/ocean_waves.py`）には Janssen (1991) の波齢依存応力変調係数 $\chi_{\mathrm{drag}}(A_w)$（第 9.3 節式 9.9）が開洋面の運動量応力へ乗じられる：

$$
\begin{aligned}
\alpha_{\mathrm{Ch}}(u_*) &= \operatorname{clamp}\!\big(0.011 + 0.038\,\max(u_* - 0.20,\ 0),\ 0.011,\ 0.028\big), \\
z_{0m,\mathrm{ocn}} &= \operatorname{clamp}\!\left(\frac{0.11\,\nu_a}{u_*} + \frac{\alpha_{\mathrm{Ch}}(u_*)\,u_*^2}{g},\ 10^{-6},\ 0.05\right), \\
R_r &= \max\!\left(\frac{u_* z_{0m,\mathrm{ocn}}}{\nu_a},\ 10^{-3}\right), \\
z_{0h,\mathrm{ocn}} = z_{0q,\mathrm{ocn}} &= \operatorname{clamp}\!\big(\min(1.1\times 10^{-4},\ 5.5\times 10^{-5}\,R_r^{-0.60}),\ 10^{-7},\ 1.1\times 10^{-4}\big)
\end{aligned} \tag{6.3}
$$

### 6.2 Monin–Obukhov 相似則および De Ridder (2010) 解析 RSL 補正

森林樹冠直上の粗度サブレイヤ（RSL 厚さ $z_* = \max(2h_c - d_0, 0)$ 以下の領域、無次元高度 $\chi = z/z_*$）におけるコヒーレント渦による混合強化を、De Ridder (2010, Eqs. 16–22) の解析的 RSL 補正関数 $\psi_i^*(\zeta, \chi)$（$\mu_M = 2.59$, $\mu_H = 0.95$, $\nu_{\mathrm{RSL}} = 0.50$, $\lambda_{\mathrm{RSL}} = 1.50$）で Dyer (1974) および Paulson (1970) 安定度関数 $(\Phi_i, \Psi_i)$ へ組み込む：

$$
\psi_i^*(\zeta, \chi) = \Phi_i\!\left(\left(1 + \frac{\nu_{\mathrm{RSL}}}{\mu_i\chi}\right)\zeta\right)\frac{1}{\lambda_{\mathrm{RSL}}}\ln\!\left(1 + \frac{\lambda_{\mathrm{RSL}}}{\mu_i\chi}\right)e^{-\mu_i\chi}, \qquad i\in\{M, H\} \tag{6.4}
$$

式 (6.4)–(6.5) で用いられる不安定側 Businger–Dyer（$\zeta < 0$）および安定側対数線形（$\zeta \in [0, 2]$）の勾配・積分安定度関数 $(\Phi_i, \Psi_i)$ は次式で与えられる：

$$
\begin{aligned}
\Phi_M(\zeta) &= \begin{cases} (1 - 16\zeta)^{-1/4}, & \zeta < 0, \\ 1 + 5\zeta, & \zeta \ge 0, \end{cases} \qquad
\Phi_H(\zeta) = \begin{cases} (1 - 16\zeta)^{-1/2}, & \zeta < 0, \\ 1 + 5\zeta, & \zeta \ge 0, \end{cases} \\
\Psi_M(\zeta) &= \begin{cases} 2\ln\!\left(\frac{1 + x}{2}\right) + \ln\!\left(\frac{1 + x^2}{2}\right) - 2\arctan x + \frac{\pi}{2}, & x = (1 - 16\zeta)^{1/4},\ \zeta < 0, \\ -5\zeta, & \zeta \ge 0, \end{cases} \\
\Psi_H(\zeta) &= \begin{cases} 2\ln\!\left(\frac{1 + (1 - 16\zeta)^{1/2}}{2}\right), & \zeta < 0, \\ -5\zeta, & \zeta \ge 0 \end{cases}
\end{aligned} \tag{6.4a}
$$

Beljaars (1995) 対流境界層浮力ガスト $w_{\mathrm{gust}}^2$ を組み込んだ有効風速 $U_{\mathrm{eff}}$（CRM および OSSP 生徒サブコラムではさらに Deardorff 自由対流速度スケール $w_* = (z_i\max(B_{\mathrm{sfc}}, 0))^{1/3}$, $z_i = 1000\ \mathrm{m}$ およびコールドプール放射状密度流アウトフロー $\mathbf{u}'_{\mathrm{cp}}$ を重畳；第 8.7 節参照）、無次元粗度座標 $\chi = z / z_*$・$\chi_{0i} = \min(\chi, \max(z_{0i} / z_*, 0.40))$（Harman & Finnigan, 2007; Bonan et al., 2018, Eq. 6）、およびバルクリチャードソン数 $\mathrm{Ri}_b$（$[-5.0, 1.5]$ にクランプ）に対し 4 回の不動点反復で安定度パラメータ $\zeta$ とプロファイル関数 $f_i$ を求め、バルク輸送係数 $(C_M, C_H, C_Q)$ および摩擦速度 $u_*$ を得る：

$$
\begin{aligned}
w_{\mathrm{gust}}^2 &= 0.25 + \operatorname{clamp}\!\big(2.2(\theta_{v,\mathrm{sfc}} - \theta_{v,1}),\ 0.0,\ 16.0\big), \qquad U_{\mathrm{eff}} = \sqrt{u_1^2 + v_1^2 + w_{\mathrm{gust}}^2}, \\
f_i &= \max\!\left(\ln\frac{z}{z_{0i}} - \Psi_i(\zeta) + \Psi_i(\zeta_{0i}) - \big[\psi_i^*(\zeta_{0i}, \chi_{0i}) - \psi_i^*(\zeta, \chi)\big],\ 0.8\right), \\
\zeta &\leftarrow \operatorname{clamp}\!\left(\operatorname{clamp}(\mathrm{Ri}_b,\ -5.0,\ 1.5)\frac{f_M^2}{f_H},\ -5,\ 2\right)
\end{aligned} \tag{6.5}
$$

収束したプロファイル関数 $(f_M, f_H, f_Q)$ からバルク輸送係数および摩擦速度が次式で定まる：

$$
C_M = \frac{\kappa^2}{f_M^2}, \qquad C_H = \frac{\kappa^2}{f_M f_H}, \qquad C_Q = \frac{\kappa^2}{f_M f_Q}, \qquad u_* = \sqrt{C_M}\,U_{\mathrm{eff}} \tag{6.6}
$$

薄い最下層上の高粗度森林樹冠における $2\Delta t$ 地表–大気振動を抑止するため、地表面交換では $\alpha_{\max} = 1.50$ の $C^\infty$ 滑らかな Kalnay & Kanamitsu (1988) 陰的最下層コンダクタンス制限器（`_implicit_coupled_transfer`, `src/aoba/surface.py`; 第 7.6 節式 7.35b）を適用する：

$$
\alpha_X = \frac{C_X U_{\mathrm{eff}}\Delta t}{2\max(z_{\mathrm{ref,rel}},\ 5\ \mathrm{m})}, \qquad C_{X,\mathrm{eff}} = \frac{C_X}{\sqrt{1 + (\alpha_X / 1.50)^2}}, \qquad X \in \{M, H, Q\} \tag{6.6a}
$$

### 6.3 陰的 MYNN Level 2.5 PBL クロージャ (`step_mynn_level25`)

Nakanishi & Niino (2009) および SCALE-RM v5.5.5（Sec. 8.2.1, Eqs. 8.96–8.176）に準拠し、基礎定数 $B_1 = 24.0, B_2 = 15.0, C_2 = 0.75, C_3 = 0.352, C_5 = 0.20, \gamma_1 = 0.235, \mathrm{Pr}_N = 0.74$（導出定数 $A_1 = 1.180, A_2 = 0.6645, C_1 = 0.1371, \gamma_2 = 0.5525, R_{f1} = 0.3737, R_{f2} = 0.3131, R_{fc} = 0.2984$）を用いる。保存変数として液氷温位 $\theta_l$ をとり、乱流積分長 $L_T$ は境界層高度包絡内（$z_{\mathrm{rel}} \le 4\ \mathrm{km}$）の超過乱流速度 $q_{\mathrm{exc}} = \max(q - \sqrt{2\,\mathrm{TKE}_{\min}}, 0)$ で重み付けして $[20, 500]\ \mathrm{m}$ に有界化する。接地層スケール $L_S$・乱流積分長 $L_T$・浮力長 $L_B$ の調和平均から、高度依存上限 $L_{\max}(z) = 30 + 120\exp(-\max(z - 1\ \mathrm{km}, 0)/800\ \mathrm{m})\ \mathrm{m}$ の範囲内でマスター混合距離 $L$ を決定する：

$$
\begin{aligned}
\theta_l &= \theta - \frac{L_{v0} q_c + L_{s0} q_i}{c_{pd}\Pi}, \\
L_T &= \operatorname{clamp}\!\left(0.23\,\frac{\int_{0}^{4\ \mathrm{km}} q_{\mathrm{exc}}\,z_{\mathrm{rel}}\,dz}{\max\!\left(\int_{0}^{4\ \mathrm{km}} q_{\mathrm{exc}}\,dz,\ 10^{-4}\right)},\ 20,\ 500\right), \\
L &= \min\!\Big(\max\!\big[\big(L_S^{-1} + L_T^{-1} + L_B^{-1}\big)^{-1},\ 0.5\big],\ L_{\max}(z)\Big)
\end{aligned} \tag{6.7}
$$

浮力振動数 $N^2$ は、格子平均相変化の有無（`do_sat_adj = true` またはサブグリッド雲保存モード `do_sat_adj = false`）にかかわらず湿潤保存液水温位 $\theta_l$、$[0.865\,q_{sl}, 1.135\,q_{sl}]$ を線形補間する連続部分凝結浮力割合 $r_{\mathrm{grid}} = \max(\mathbf{1}_{q_c + q_i > 10^{-6}}, r_{\mathrm{sub}})$、および飽和熱力学係数 $(a_{\mathrm{cond}}, b_{\mathrm{cond}}, c_{\mathrm{cond}})$ を一貫して用いて評価し、Level-2 平衡強度 $q_2^2$ との比 $\alpha_c$ から Level-2.5 渦拡散係数 $(K_M, K_H)$（$[0, 500]\ \mathrm{m^2\ s^{-1}}$ に有界化）を求める：

$$
\begin{aligned}
a_{\mathrm{cond}} &= \frac{1}{1 + \dfrac{L_{v0}}{c_{pd}}\dfrac{\partial q_{sl}}{\partial T}}, \qquad b_{\mathrm{cond}} = \frac{T}{\theta}\frac{\partial q_{sl}}{\partial T}, \qquad c_{\mathrm{cond}} = \big[1 + \delta_v q_n - (1 + \delta_v)(q_c + q_i)\big]\frac{\theta L_{v0}}{T c_{pd}} - (1 + \delta_v)\theta, \\
r_{\mathrm{sub}} &= \operatorname{clamp}\!\left(\frac{q_n - 0.865\,q_{sl}}{\max(0.270\,q_{sl},\ 10^{-7})},\ 0,\ 1\right), \qquad r_{\mathrm{grid}} = \max\!\big(\mathbf{1}_{q_c + q_i > 10^{-6}},\ r_{\mathrm{sub}}\big), \\
\beta_\theta &= 1 + \delta_v q_n - (1 + \delta_v)(q_c + q_i) - r_{\mathrm{grid}}\, a_{\mathrm{cond}}\, b_{\mathrm{cond}}\, c_{\mathrm{cond}}, \qquad \beta_q = \delta_v\theta + r_{\mathrm{grid}}\, a_{\mathrm{cond}}\, c_{\mathrm{cond}}, \\
N^2 &= \frac{g}{\theta}\left(\beta_\theta\frac{\partial \theta_l}{\partial z} + \beta_q\frac{\partial q_n}{\partial z}\right), \\
q_2^2 &= B_1 L^2 S_{M2}(1 - R_f) S^2, \qquad \alpha_c = \min\!\left(\frac{q}{q_2},\ 1\right), \\
K_M &= \min(L q S_M,\ 500), \qquad K_H = \min(L q S_H,\ 500)
\end{aligned} \tag{6.8}
$$

境界層雲水路 $\mathrm{LWP}_{\mathrm{PBL}} = \sum_{z_{\mathrm{rel}} \le 2500\ \mathrm{m}} \rho_d\max(q_c, 0)\Delta z$ による雲頂長波放射冷却は上からの対流浮力フラックス $B_{\mathrm{rad}}$ を生成し、地表浮力フラックス $B_{\mathrm{sfc}}$ と合算した実効浮力フラックス $B_{\mathrm{eff}}$ が Monin–Obukhov 長さ $L_{\mathrm{MO}}$（および接地層長 $L_S(\zeta)$）と対流速度スケール $q_c$（および浮力長 $L_B$）を駆動することで、$B_{\mathrm{sfc}} \le 0$ の条件下でも亜熱帯海洋性層積雲のトップダウン混合とエントレインメントを維持する。これらと Level-2 フラックスリチャードソン数 $R_f$・$(S_{H2}, S_{M2})$ および Level-2.5 安定度多項式 $(\Phi_{1\dots 5}, S_M, S_H)$ の全閉鎖系は次式で与えられる：

$$
\begin{aligned}
B_{\mathrm{rad}} &= 1.6\times 10^{-3}\big(1 - e^{-40.0\,\mathrm{LWP}_{\mathrm{PBL}}}\big)\ [\mathrm{m^2\ s^{-3}}], \qquad B_{\mathrm{eff}} = B_{\mathrm{sfc}} + B_{\mathrm{rad}}, \qquad L_{\mathrm{MO}} = -\frac{u_*^3}{\kappa\,B_{\mathrm{eff}}}, \\
L_S(\zeta) &= \begin{cases} \kappa z(1 - 100\zeta)^{0.20}, & \zeta < 0, \\ \dfrac{\kappa z}{1 + 2.7\zeta}, & 0 \le \zeta < 1, \\ \dfrac{\kappa z}{3.7}, & \zeta \ge 1, \end{cases} \qquad q_c = \big(\max(B_{\mathrm{eff}}, 0)\,L_T\big)^{1/3}, \qquad L_B = \begin{cases} \left(1 + 5\sqrt{\dfrac{q_c}{L_T N}}\right)\dfrac{q}{N}, & \zeta < 0, \\ \dfrac{q}{N}, & \zeta \ge 0, \end{cases} \\
R_f &= \frac{1}{2\alpha_f}\left[\mathrm{Ri} + \alpha_f R_{f1} - \sqrt{\mathrm{Ri}^2 + 2\alpha_f(R_{f1} - 2R_{f2})\mathrm{Ri} + (\alpha_f R_{f1})^2}\right], \qquad \alpha_f = \frac{A_1 F_1}{A_2 F_2}, \\
S_{H2} &= 3 A_2(\gamma_1 + \gamma_2)\frac{R_{fc} - R_f}{1 - R_f}, \qquad S_{M2} = \alpha_f\,\frac{R_{f1} - R_f}{R_{f2} - R_f}\,S_{H2}, \\
G_M &= \frac{L^2}{q^2}S^2, \qquad G_H = \operatorname{clamp}\!\left(-\frac{L^2}{q^2}N^2,\ -4.0,\ 0.028\right), \\
\Phi_1 &= 1 - 3\alpha_c^2 A_2 B_2(1 - C_3)G_H, \qquad \Phi_2 = 1 - 9\alpha_c^2 A_1 A_2(1 - C_2)G_H, \\
\Phi_3 &= \Phi_1 + 9\alpha_c^2 A_2^2(1 - C_2)(1 - C_5)G_H, \qquad \Phi_4 = \Phi_1 - 12\alpha_c^2 A_1 A_2(1 - C_2)G_H, \qquad \Phi_5 = 6\alpha_c^2 A_1^2 G_M, \\
S_M &= \operatorname{clamp}\!\left(\alpha_c A_1\frac{\Phi_3 - 3 C_1 \Phi_4}{\Phi_2 \Phi_4 + \Phi_5 \Phi_3},\ 0,\ 2.5\right), \qquad S_H = \operatorname{clamp}\!\left(\alpha_c A_2\frac{\Phi_2 + 3 C_1 \Phi_5}{\Phi_2 \Phi_4 + \Phi_5 \Phi_3},\ 0,\ 3.0\right)
\end{aligned} \tag{6.8a}
$$

乱流運動エネルギーの 2 倍量 $q^2 = 2e$（$[2\,\mathrm{TKE}_{\min}, 100]\ \mathrm{m^2\ s^{-2}}$）の時間発展は、正の生成項 $P_+ = \max(P, 0)$ を陽的に、負の浮力減衰・鉛直拡散（拡散係数 $3 K_M$）・平衡整合型粘性散逸 $2 q_{\mathrm{diss}}/(B_1 L)$（$q_{\mathrm{diss}} = \max\!\big(q,\ (B_1 L P_+ / 2)^{1/3}\big)$）を陰的三重対角 Thomas ソルバで積分し、親格子時間刻みでも局所 3 次平衡へ単調収束させる：

$$
\frac{\partial q^2}{\partial t} = 2\left(K_M S^2 - K_H N^2\right) + \frac{1}{\rho_d}\frac{\partial}{\partial z}\left(3\rho_d K_M \frac{\partial q^2}{\partial z}\right) - \frac{2 q^3}{B_1 L} \tag{6.9}
$$

最下層（$k = 0$）における TKE 生成率は、第 1 内部界面生成率の半値に地表シアーおよび地表浮力 TKE 生成源を加算して与えられる：

$$
P_{\mathrm{sfc},0} = \frac{1}{2}P_{1/2} + 2\max\!\left(\frac{u_*^3}{\kappa\max(z_{\mathrm{rel},0},\ 1.0)} + B_{\mathrm{sfc}},\ 0\right) \tag{6.9a}
$$

水平風 $(u, v)$ の陰的鉛直拡散では地表応力が風に逆らう場合（$\tau_{\mathrm{sfc}}\cdot u_0 < 0$）に最下層対角項へ陰的レイリー抗力 $r_{\mathrm{drag}}$ を組み込んで大時間刻みでの逆転振動を防ぐとともに、地表抗力・内部鉛直シアーおよび陰的運動量減衰に伴う厳密な離散運動エネルギー散逸（Boville & Bretherton, 2003, Eq. 5; Shaw & Shepherd, 2007）を局所非負の摩擦散逸加熱 $\Delta T_{\mathrm{fric},k}$ として $\theta_l$（`do_sat_adj = false` 時は $\theta$）へ戻し、山岳・非山岳重力波抵抗についても同様に $\Delta T_{\mathrm{gwd},k} = \max(\frac{1}{2}(|\mathbf{u}_0|^2 - |\mathbf{u}_1|^2), 0)/c_{pd}$ を加算する：

$$
\begin{aligned}
r_{\mathrm{drag}} &= \frac{|\tau_{\mathrm{sfc}}|}{\max(|u_0|,\ 0.10)}, \\
\Delta E_{\mathrm{fric},k} &= \frac{m_k}{2}|\mathbf{u}^{n+1}_k - \mathbf{u}^n_k|^2 + \delta_{k,0}\max\!\big(-\Delta t\,\boldsymbol{\tau}_{\mathrm{eff}}\cdot\mathbf{u}^{n+1}_0,\ 0\big) + \frac{1}{2}\big(D_{k-1/2} + D_{k+1/2}\big), \qquad \Delta T_{\mathrm{fric},k} = \frac{\Delta E_{\mathrm{fric},k}}{c_{pd}\,m_k}
\end{aligned} \tag{6.10}
$$

### 6.4 異方性 3D Smagorinsky–Lilly SGS クロージャ (`compute_smagorinsky_lilly_3d`)

CRM の水平サブグリッド乱流混合には、扁平格子における等方長さと鉛直解像度の不整合を補正する Lilly (1962) および Scotti, Meneveau & Lilly (1993) の異方性フィルター・アスペクト比補正因子（SCALE-RM Eqs. 8.25–8.40; $C_S = 0.18$, $\mathrm{Pr}_N = 0.70$, 臨界リチャードソン数 $\mathrm{Ri}_c = 0.25$, $g_c = (1 - \mathrm{Pr}_N)/\mathrm{Ri}_c = 1.2$）を適用する。一般の 3 軸比 $a_1 = \Delta_{\min}/\Delta_{\max}, a_2 = \Delta_{\mathrm{mid}}/\Delta_{\max}$ に対する因子 $f(a_1, a_2)$ は、$\Delta_h = \sqrt{\Delta x\Delta y}$ および $a = \max(\Delta_h/\Delta z, \Delta z/\Delta_h)$ において閉じた三角・多項式近似 `scotti_aspect_factor`（$\beta_1 = \arctan(1/a), \beta_2 = \pi/2 - \beta_1$）へ帰着する。さらに `src/aoba/crm.py` および融合 GPU カーネル `crm_sgs_eddy_uv`（`src/aoba/kernels_extra.py`）はいずれも背景数値粘性 $\nu_{\mathrm{bg}} = 0.001\,\Delta x\Delta y / 10$ を付加し、陽的水平拡散安定上限 $\nu_{\max}$ でクランプする：

$$
\begin{aligned}
f(a_1, a_2) &\approx \cosh\sqrt{\frac{4}{27}\Big[(\ln a_1)^2 - \ln a_1\ln a_2 + (\ln a_2)^2\Big]}, \qquad a_1 = \frac{\Delta_{\min}}{\Delta_{\max}},\quad a_2 = \frac{\Delta_{\mathrm{mid}}}{\Delta_{\max}}, \\
f(a) &= 1.736\,a^{1/3}\Big[4 P_1(\beta_1)a^{1/3} + 0.222 P_2(\beta_1)a^{-5/3} + 0.077 P_3(\beta_1)a^{-11/3} - 3\beta_1 + 4 P_1(\beta_2) + 0.222 P_2(\beta_2) + 0.077 P_3(\beta_2) - 3\beta_2\Big]^{-3/4}, \\
\lambda &= f(a)(\Delta x\Delta y\Delta z)^{1/3}, \qquad \nu_{\mathrm{bg}} = 0.001\,\frac{\Delta x\Delta y}{10.0}, \qquad \nu_{\max} = \frac{0.12}{\Delta t_{\mathrm{sub}}(\Delta x^{-2} + \mathbf{1}_{N_y > 1}\Delta y^{-2})}, \\
\nu_{\mathrm{SGS}} &= \min\!\left(\max(\nu_{\max} - \nu_{\mathrm{bg}},\ 0),\ \begin{cases} (C_S\lambda)^2 |S|\sqrt{1 - 16\,\mathrm{Ri}}, & \mathrm{Ri} < 0, \\ (C_S\lambda)^2 |S|(1 - \mathrm{Ri}/\mathrm{Ri}_c)^4, & 0 \le \mathrm{Ri} < \mathrm{Ri}_c, \\ 0, & \mathrm{Ri} \ge \mathrm{Ri}_c \end{cases}\right), \\
D_{\mathrm{SGS}} &= \min\!\left(\nu_{\max},\ \begin{cases} \dfrac{(C_S\lambda)^2 |S|}{\mathrm{Pr}_N}\sqrt{1 - 40\,\mathrm{Ri}}, & \mathrm{Ri} < 0, \\ \dfrac{(C_S\lambda)^2 |S|}{\mathrm{Pr}_N}(1 - \mathrm{Ri}/\mathrm{Ri}_c)^4(1 - g_c\mathrm{Ri}), & 0 \le \mathrm{Ri} < \mathrm{Ri}_c, \\ 0, & \mathrm{Ri} \ge \mathrm{Ri}_c \end{cases}\right)
\end{aligned} \tag{6.11}
$$

---

---

## 7. 陸面過程・自律 2 葉 $\mathrm{C}_3/\mathrm{C}_4$ EEO 生態系・土壌水文・陸域 C/N・山火事・湖沼・河川流路・LULCC

### 7.1 陸面・生態系・生物地球化学結合の全体像

AOBA の陸面系は静的な植生機能型 (PFT) マップや土壌テクスチャマップを使用せず、各 CRM カラム直下の独立陸面タイル（MAML）において、2 葉群落放射伝達・自律 $\mathrm{C}_3/\mathrm{C}_4$ 生態進化最適性 (EEO) 光合成および呼吸順化・最適 LAI/常緑落葉比/根圏貯水容量/樹高予測・3 源エネルギー収支・積雪被覆ヒステリシスおよび SNICAR 暗化・5 層凍土 Richards 水文および熱伝導・サブグリッド地形微気候および動的湿地・Stocker–Prentice 陸域炭素窒素循環および 5 層永久凍土 C/N・MAML 離散パッチ SPITFIRE 山火事・Priority-Flood ボロノイ河川流路・動的地形湖沼・人為的土地利用および灌漑取水結合を統一的に解く。

![図 7.1: MAML サブグリッド陸面・自律 EEO 生態系・土壌水文・陸域 C/N 循環](assets/fig_05_land_maml_eeo.svg)

### 7.2 群落放射伝達・離散樹冠クランピング・最適葉傾角・2 葉酵素配分 (`src/aoba/biosphere.py`)

葉角分布は球面仮定に固定せず、Ross (1975) および Goudriaan (1977) の葉傾角指数 $\chi_L \in [-0.40, +0.50]$（$\chi_L = 0$: 球面分布、$\chi_L < 0$: 直立葉、$\chi_L > 0$: 水平葉）により投影関数 $G(\mu_0; \chi_L)$ と散乱光平均逆光学厚さ $\bar{\mu}(\chi_L)$（Dai et al., 2004, Eq. A4c; $\phi_2\to 0$ で 3 項 Taylor 展開により $\bar{\mu}\to (2\phi_1)^{-1}=1$ へ接続）を定める。さらに反復不要の閉形式最適則により、高 LAI における群落深部への光配分（直立葉化; Monsi & Saeki, 1953; Hikosaka & Hirose, 1997）と乾燥・高 VPD・強日射環境での過昇温・蒸散コスト回避（直立葉化; Ehleringer & Werk, 1986; Falster & Westoby, 2003; Pisek et al., 2013）の均衡点 $\chi_L^*$ へ約 30 日時定数で日次順化する：

$$
\begin{aligned}
\phi_1 &= 0.5 - 0.633\,\chi_L - 0.330\,\chi_L^2, \qquad \phi_2 = 0.877(1 - 2\phi_1), \qquad G(\mu_0;\chi_L) = \phi_1 + \phi_2\,\mu_0, \\
\bar{\mu}(\chi_L) &= \frac{1}{\phi_2}\left[1 - \frac{\phi_1}{\phi_2}\ln\!\left(1 + \frac{\phi_2}{\phi_1}\right)\right], \\
\chi_{\mathrm{light}} &= 0.25\tanh\!\left(\frac{2.5 - L}{2.0}\right), \qquad S_{\mathrm{dry}} = \operatorname{clamp}\!\left(\frac{1.2 - \mathrm{MI}}{1.2},\ 0,\ 1\right), \\
S_{\mathrm{vpd}} &= \frac{D_{\mathrm{mid}}}{D_{\mathrm{mid}} + 1500\ \mathrm{Pa}}, \qquad S_{\mathrm{sun}} = \operatorname{clamp}\!\left(\frac{\bar{\mu}_{0,\mathrm{mid}} - 0.35}{0.55},\ 0,\ 1\right), \\
\chi_L^* &= \operatorname{clamp}\!\Big(\chi_{\mathrm{light}} - 0.55(0.60 S_{\mathrm{dry}} + 0.40 S_{\mathrm{vpd}})(0.40 + 0.60 S_{\mathrm{sun}}),\ -0.40,\ +0.50\Big)
\end{aligned} \tag{7.1}
$$

ここで $\mathrm{MI} = P_{\mathrm{ann}}/\mathrm{PET}_{\mathrm{ann}}$ は年水収支指数、$D_{\mathrm{mid}}, \bar{\mu}_{0,\mathrm{mid}}$ は南中 EMA 飽差および太陽天頂角余弦である。次に、水平一様・無限広がり群落（de Pury & Farquhar, 1997）が低 LAI 域（サバンナ・疎林・乾燥地）で受光量を過大評価するバイアスを PFT マップなしで除去するため、最小樹冠内葉密度 $L_{c,0} = 1.50\ \mathrm{m^2\ m^{-2}}$ をもつポアソン離散球状樹冠の幾何光学ギャップ理論（Li & Strahler, 1992; Nilson, 1999; Ni-Meister et al., 2010; Braghiere et al., 2019）により太陽天頂角依存の直達・散乱クランピング係数 $\Omega(\mu, L_c) \in [0.35, 1.0]$ を解析的に導出する：

$$
\begin{aligned}
f_c(\mu) &= 1 - \exp\!\left(-\frac{L_c}{L_{c,0}\max(\mu,\ 0.15)}\right), \qquad k_0(\mu) = \frac{G(\mu;\chi_L)}{\mu}, \\
P_{\mathrm{gap}}(\mu) &= \big(1 - f_c(\mu)\big) + f_c(\mu)\exp\!\left(-\frac{k_0(\mu)\,L_c}{f_c(\mu)}\right), \\
\Omega(\mu, L_c) &= \frac{-\ln P_{\mathrm{gap}}(\mu)}{k_0(\mu)\,L_c}, \qquad \lim_{L_c\to 0}\Omega(\mu, L_c) = \frac{1 - e^{-G(\mu;\chi_L) L_{c,0}}}{G(\mu;\chi_L) L_{c,0}}
\end{aligned} \tag{7.2}
$$

低 LAI では樹冠間の裸地ギャップと樹冠内自己遮蔽により $\Omega < 1$ が生じ、低太陽高度（小 $\mu$）では横影の重なりにより $\Omega$ が増大、閉鎖林冠（$L_c \gg L_{c,0}$）では $\Omega \to 1$ へ収束する。McCree (1972) の光子換算係数（直達 $4.57$, 散乱 $4.24\ \mu\mathrm{mol\ J^{-1}}$）および葉面散乱係数（可視 $\sigma_{\mathrm{vis}} = 0.15$, 短波第 2 帯 $0.7\text{--}5.0\ \mu\mathrm{m}$ 全体フラックス加重葉・茎散乱 $\sigma_{\mathrm{nir}} = 0.66$）に対し、クランピングおよび葉傾角を反映した直達消散係数 $k_{db}$、散乱補正消散係数 $k'_b$、散乱光消散係数 $k'_d$（散乱光代表余弦 $\mu_d = \operatorname{clamp}(0.55\bar{\mu}, 0.25, 0.90)$ に対する $\Omega_d = \Omega(\mu_d, L_c)$）、および直達・散乱群落頂面反射率 $(\rho_{cb}, \rho_{cd})$ を次式で定義する：

$$
\begin{aligned}
k_{db} &= \Omega(\mu_0, L_c)\,\frac{G(\mu_0;\chi_L)}{\max(\mu_0,\ 0.01)}, \qquad k'_b = k_{db}\sqrt{1 - \sigma_{\mathrm{vis}}}, \qquad k'_d = \frac{0.719\,\Omega_d}{\bar{\mu}(\chi_L)}, \\
\rho_h &= \frac{1 - \sqrt{1 - \sigma_{\mathrm{vis}}}}{1 + \sqrt{1 - \sigma_{\mathrm{vis}}}}, \qquad \rho_{cb} = \frac{2\rho_h k_{db}}{1 + k_{db}}, \qquad \rho_{cd} = 0.036
\end{aligned} \tag{7.3}
$$

これらを用いて群落全体・陽葉・陰葉の吸収光合成有効光量子束密度 $(I_c, I_{\mathrm{sun}}, I_{\mathrm{sh}})$ および陽葉・陰葉面積指数 $(L_{\mathrm{sun}}, L_{\mathrm{sh}})$ を解析計算する：

$$
\begin{aligned}
I_c &= (1 - \rho_{cb}) I_{b0}\big(1 - e^{-k'_b L_c}\big) + (1 - \rho_{cd}) I_{d0}\big(1 - e^{-k'_d L_c}\big), \\
L_{\mathrm{sun}} &= \frac{1 - e^{-k_{db} L_c}}{k_{db}}, \qquad L_{\mathrm{sh}} = L_c - L_{\mathrm{sun}}
\end{aligned} \tag{7.4}
$$

対応する陽葉・陰葉吸収 PAR $(I_{\mathrm{sun}}, I_{\mathrm{sh}})$ は直達・散乱直達・散乱光成分を陽葉存在確率上で積分して算出する：

$$
\begin{aligned}
I_{\mathrm{sun}} &= I_{b0}(1 - \sigma_{\mathrm{vis}})\big(1 - e^{-k_{db} L_c}\big) + I_{b0}\!\left[\frac{(1-\rho_{cb})k'_b\big(1 - e^{-(k'_b+k_{db})L_c}\big)}{k'_b+k_{db}} - \frac{1-\sigma_{\mathrm{vis}}}{2}\big(1 - e^{-2k_{db} L_c}\big)\right] \\
&\quad + I_{d0}\,\frac{(1-\rho_{cd})k'_d\big(1 - e^{-(k'_d+k_{db})L_c}\big)}{k'_d+k_{db}}, \\
I_{\mathrm{sh}} &= \max(I_c - I_{\mathrm{sun}},\ 0)
\end{aligned} \tag{7.5}
$$

群落全体の順化酵素容量 $X_{\mathrm{tot}}\in\{V_{c\max 25}, J_{\max 25}, V_{p\max 25}, R_{25}\}$ は、南中 EMA 平滑化入射放射 $(\tilde{I}_{b0}, \tilde{I}_{d0}, \tilde{k}'_b, \tilde{\rho}_{cb}, \tilde{I}_c)$ の鉛直吸収プロファイルに比例して最適配置されている（Field, 1983; Farquhar, 1989; de Pury & Farquhar, 1997）として、瞬間陽葉確率 $f_{\mathrm{sun}}(L) = e^{-k_{db} L}$ で積分した閉形式により陽葉・陰葉へ配分する：

$$
\begin{aligned}
X_{\mathrm{sun}} &= \frac{X_{\mathrm{tot}}}{\tilde{I}_c}\left[\frac{(1-\tilde{\rho}_{cb})\tilde{k}'_b\tilde{I}_{b0}}{\tilde{k}'_b + k_{db}}\big(1 - e^{-(\tilde{k}'_b+k_{db})L_c}\big) + \frac{(1-\rho_{cd})k'_d\tilde{I}_{d0}}{k'_d + k_{db}}\big(1 - e^{-(k'_d+k_{db})L_c}\big)\right], \\
X_{\mathrm{sh}} &= \max(X_{\mathrm{tot}} - X_{\mathrm{sun}},\ 10^{-6})
\end{aligned} \tag{7.6}
$$

広帯域 VIS（$\omega = \sigma_{\mathrm{vis}} = 0.15$）および NIR（$\omega = \sigma_{\mathrm{nir}} = 0.66$）の直達・散乱群落アルベド $(\alpha_{\mathrm{dir}}, \alpha_{\mathrm{dif}})$ と実効林床透過率 $\tau_{\mathrm{eff}}$ は、一般 Ross–Goudriaan 投影 $(G(\mu_0;\chi_L), \bar{\mu}(\chi_L))$ およびクランピング実効光学厚さ（$L_{\mathrm{dir}} = \Omega(\mu_0, L_c)L_c$, $L_{\mathrm{dif}} = \Omega_d L_c$, $\mu_s = \max(\mu_0, 0.02)$, $k_{\mathrm{opt}} = G(\mu_s;\chi_L)/\mu_s$, 散乱上向き分配 $\beta = 0.5$）に対する Sellers (1985, Eq. 15) および Dai, Dickinson & Wang (2004, App. A) の $s_1$ 規格化 $2\times 2$ Cramer 解析解（$|(\bar{\mu} k_{\mathrm{opt}})^2 - (b^2 - c^2)| < 10^{-4}$ で $k_{\mathrm{reg}}$ を微小正則化）で厳密エネルギー保存解法する：

$$
\begin{aligned}
b_{\mathrm{ss}} &= \max(G + \mu_s\phi_2,\ 10^{-4}), \qquad a_{\mathrm{ss}} = \max(\mu_s\phi_1,\ 10^{-5}), \qquad a_s = \frac{\omega G}{2 b_{\mathrm{ss}}}\left[1 - \frac{a_{\mathrm{ss}}}{b_{\mathrm{ss}}}\ln\!\left(1 + \frac{b_{\mathrm{ss}}}{a_{\mathrm{ss}}}\right)\right], \\
\beta_0 &= \operatorname{clamp}\!\left(\frac{(1 + \bar{\mu} k_{\mathrm{opt}})a_s}{\max(\omega\bar{\mu} k_{\mathrm{opt}},\ 10^{-5})},\ 0.05,\ 0.95\right), \qquad b = 1 - \frac{\omega}{2}, \qquad c = \frac{\omega}{2}, \qquad h = \frac{\sqrt{b^2 - c^2}}{\bar{\mu}}, \\
p_{1,2} &= b \pm \bar{\mu} h, \qquad q_{1,2} = 1 - \alpha_{\mathrm{gnd}}\frac{p_{1,2}}{c}, \qquad s_{1,d} = e^{-h L_{\mathrm{dif}}}, \qquad s_1 = e^{-h L_{\mathrm{dir}}}, \qquad s_2 = e^{-k_{\mathrm{opt}} L_{\mathrm{dir}}}, \\
\alpha_{\mathrm{dif}} &= \frac{c\,(q_2 - q_1 s_{1,d}^2)}{p_1 q_2 - p_2 q_1 s_{1,d}^2}, \qquad \tau_{\mathrm{dif}} = \frac{s_{1,d}(p_1 q_2 - p_2 q_1)}{p_1 q_2 - p_2 q_1 s_{1,d}^2}, \qquad \sigma_{\mathrm{2s}} = (\bar{\mu} k_{\mathrm{reg}})^2 - (b^2 - c^2), \\
d_{\mathrm{2s}} &= \omega\bar{\mu} k_{\mathrm{reg}}\beta_0, \qquad f_{\mathrm{2s}} = \omega\bar{\mu} k_{\mathrm{reg}}(1 - \beta_0), \qquad h_1 = -d_{\mathrm{2s}}(b - \bar{\mu} k_{\mathrm{reg}}) - c f_{\mathrm{2s}}, \qquad h_4 = -f_{\mathrm{2s}}(b + \bar{\mu} k_{\mathrm{reg}}) - c d_{\mathrm{2s}}, \\
r_1 &= -\frac{c h_4}{\sigma_{\mathrm{2s}}}, \qquad r_2 = \left[\alpha_{\mathrm{gnd}}\!\left(1 + \frac{h_4}{\sigma_{\mathrm{2s}}}\right) - \frac{h_1}{\sigma_{\mathrm{2s}}}\right]s_2, \qquad h_2 = \frac{r_1 q_2 - p_2 r_2 s_1}{p_1 q_2 - p_2 q_1 s_1^2}, \qquad \tilde{h}_3 = \frac{p_1 r_2 - r_1 q_1 s_1}{p_1 q_2 - p_2 q_1 s_1^2}, \\
\alpha_{\mathrm{dir}} &= \frac{h_1}{\sigma_{\mathrm{2s}}} + h_2 + s_1\tilde{h}_3, \qquad \tau_{\mathrm{dir}} = s_2\!\left(1 + \frac{h_4}{\sigma_{\mathrm{2s}}}\right) + \frac{h_2 p_1 s_1 + \tilde{h}_3 p_2}{c}, \qquad \tau_{\mathrm{eff}} = \frac{1}{2}(\tau_{\mathrm{dir}} + \tau_{\mathrm{dif}})
\end{aligned} \tag{7.6a}
$$

各波長帯（$\omega \in \{\sigma_{\mathrm{vis}}, \sigma_{\mathrm{nir}}\}$）の群落吸収短波エネルギー $Q_c(\omega)$ [$\mathrm{W\ m^{-2}}$] を陽葉・陰葉へ分配する解析陽葉吸収率 $f_{\mathrm{sun,SW}}(\omega)$ は、$k'_{b,\omega} = k_{db}\sqrt{1 - \omega}$, $k'_{d,\omega} = \Omega_d(0.719/\bar{\mu})\sqrt{(1 - \omega)/(1 - \sigma_{\mathrm{vis}})}$, $\rho_{h,\omega} = (1 - \sqrt{1 - \omega})/(1 + \sqrt{1 - \omega})$, $\rho_{cb,\omega} = 2\rho_{h,\omega} k_{db}/(1 + k_{db})$, $\rho_{cd,\omega} = 2\rho_{h,\omega}(0.78/1.78)$ を用いて次式で与える：

$$
\begin{aligned}
Q_c(\omega) &= (1 - \rho_{cb,\omega})I_{b,\mathrm{sw}}\big(1 - e^{-k'_{b,\omega} L_c}\big) + (1 - \rho_{cd,\omega})I_{d,\mathrm{sw}}\big(1 - e^{-k'_{d,\omega} L_c}\big), \\
Q_{\mathrm{sun}}(\omega) &= I_{b,\mathrm{sw}}(1 - \omega)\big(1 - e^{-k_{db} L_c}\big) + I_{b,\mathrm{sw}}\max\!\left[\frac{(1 - \rho_{cb,\omega})k'_{b,\omega}\big(1 - e^{-(k'_{b,\omega} + k_{db})L_c}\big)}{k'_{b,\omega} + k_{db}} - \frac{1 - \omega}{2}\big(1 - e^{-2k_{db} L_c}\big),\ 0\right] \\
&\quad + I_{d,\mathrm{sw}}\frac{(1 - \rho_{cd,\omega})k'_{d,\omega}\big(1 - e^{-(k'_{d,\omega} + k_{db})L_c}\big)}{k'_{d,\omega} + k_{db}}, \qquad f_{\mathrm{sun,SW}}(\omega) = \operatorname{clamp}\!\left(\frac{Q_{\mathrm{sun}}(\omega)}{Q_c(\omega)},\ 0,\ 1\right)
\end{aligned} \tag{7.6b}
$$

### 7.3 日次 EEO 光合成順化（$\mathrm{C}_3$ および $\mathrm{C}_4$ P-Model）と暗呼吸 (`src/aoba/biosphere.py`)

南中時の入射可視放射・太陽天頂角・葉温 $T_g$・飽差 $D$ および夜間温度 $T_{\mathrm{night}}$ を 15 日時定数（$\alpha_{\mathrm{EMA}} = 0.067$; Mengoli et al., 2022）で指数移動平均し、さらに生育日（$T_{\mathrm{day}} = \frac{1}{2}(T_{\mathrm{mid}} + T_{\mathrm{night}}) > 273.15\ \mathrm{K}$）のみ 1.5 年時定数（$\alpha_{\mathrm{home}} = (1.5 \times 365.2425)^{-1}$）で順応温度 $T_{\mathrm{home}}$ を更新する。水の相対粘性 $\eta^*(T)$（Vogel 式; Prentice et al., 2014）、群落スケール光化学系 II 実効量子収率 $\phi_{\mathrm{PSII}}(T)$（Stocker et al., 2020; Bernacchi et al., 2003; Smith et al., 2019）、および葉暗呼吸の MMRT 温度応答 $f_r(T)$（Heskel et al., 2016; Ren et al., 2024, 2025）は次式で与えられる（$T_C = T - 273.15$）：

$$
\begin{aligned}
\eta^*(T) &= \frac{\exp\!\left(-3.719 + \dfrac{580}{T - 138}\right)}{\exp\!\left(-3.719 + \dfrac{580}{298.15 - 138}\right)}, \\
\phi_{\mathrm{PSII}}(T) &= 0.222\,\frac{\max(0.352 + 0.022 T_C - 3.4\times 10^{-4} T_C^2,\ 0.02)}{0.656}, \\
f_r(T) &= \exp\!\big(0.1012\,T_C - 0.0005\,T_C^2 - 2.2175\big)
\end{aligned} \tag{7.7}
$$

酵素活性のピーク型 Arrhenius 温度応答（Kumarathunge et al., 2019; Schneider, Gessler & Stocker, 2025; 失活エネルギー $H_d = 200\ \mathrm{kJ\ mol^{-1}}$, 基準温度 $T_0 = 298.15\ \mathrm{K}$）は、生育温度 $T_g$ および多年生育環境温度 $T_{\mathrm{home}}$ に順応した活性化エネルギー $H_a$ とエントロピー因子 $\Delta S$ を用いて次式で表される：

$$
\begin{aligned}
f_{\mathrm{enz}}(T; T_g, T_{\mathrm{home}}) &= \exp\!\left[\frac{H_a(T - T_0)}{R^* T_0 T}\right]\frac{1 + \exp\!\left(\dfrac{T_0\Delta S - H_d}{R^* T_0}\right)}{1 + \exp\!\left(\dfrac{T\Delta S - H_d}{R^* T}\right)}, \\
H_{a,V}(T_g) &= 42600 + 1140\,T_{g,C}, \qquad \Delta S_V(T_g) = 645.13 - 0.38\,T_{g,C}, \\
H_{a,J} &= 40710, \qquad \Delta S_J(T_g, T_{\mathrm{home}}) = 658.77 - 0.84\,T_{\mathrm{home},C} - 0.52(T_{g,C} - T_{\mathrm{home},C}), \\
H_{a,P} &= 55000, \qquad \Delta S_P(T_g) = \Delta S_V(T_g)
\end{aligned} \tag{7.8}
$$

**$\mathrm{C}_3$ P-Model（Smith et al., 2019, Eqs. 1–20）**：電子伝達速度 $J$ を非直角双曲線 $\theta J^2 - (\phi_{\mathrm{PSII}} I_{\mathrm{abs}} + J_{\max})J + \phi_{\mathrm{PSII}} I_{\mathrm{abs}} J_{\max} = 0$（曲率 $\theta = 0.85$、電子伝達限界コスト $c = 0.05336251$、水対カルボキシル化コスト比 $\beta_{\mathrm{C3}} = 146.0$）で表し、最小コスト仮説から気孔感度係数 $\xi_{\mathrm{C3}}$、最適葉内 $\mathrm{CO}_2$ 比 $\chi_{\mathrm{C3}}$、電子伝達因子 $m_{\mathrm{C3}}$ および閉形式最適係数 $(\omega, \omega^*)$ を算出する：

$$
\begin{aligned}
\xi_{\mathrm{C3}} &= \sqrt{\frac{\beta_{\mathrm{C3}}(K_{m,\mathrm{C3}} + \Gamma^*_{\mathrm{C3}})}{1.6\,\eta^*}}, \\
\chi_{\mathrm{C3}} &= \operatorname{clamp}\!\left(\frac{\Gamma^*_{\mathrm{C3}}}{c_a} + \left(1 - \frac{\Gamma^*_{\mathrm{C3}}}{c_a}\right)\frac{\xi_{\mathrm{C3}}}{\xi_{\mathrm{C3}} + \sqrt{D}},\ 0.05,\ 0.95\right), \\
m_{\mathrm{C3}} &= \frac{c_{i,\mathrm{C3}} - \Gamma^*_{\mathrm{C3}}}{c_{i,\mathrm{C3}} + 2\Gamma^*_{\mathrm{C3}}}, \qquad c_{i,\mathrm{C3}} = \chi_{\mathrm{C3}} c_a
\end{aligned} \tag{7.9}
$$

$m_{\mathrm{C3}}$ から非直角双曲線最適係数 $(\omega, \omega^*)$ が閉形式で得られる：

$$
\begin{aligned}
\omega &= -(1 - 2\theta) + \operatorname{sgn}\!\left(1 - 2\theta\frac{4c}{m}\right)\sqrt{(1 - \theta)\left[\frac{1}{\dfrac{4c}{m}\left(1 - \theta\dfrac{4c}{m}\right)} - 4\theta\right]}, \\
\omega^* &= 1 + \omega - \sqrt{(1 + \omega)^2 - 4\theta\omega}
\end{aligned} \tag{7.10}
$$

協調仮説（$A_c = A_j$）のもとで最適順化酵素容量 $(J_{\max,\mathrm{opt}}^{\mathrm{C3}}, V_{c\max,\mathrm{opt}}^{\mathrm{C3}})$ および生育温度 $T_g$ を基準とする $25^\circ\mathrm{C}$ 暗呼吸容量 $R_{25}$（$b_{\mathrm{resp}} = 0.0115$; Wang et al., 2020, Eq. 3; Ren et al., 2025, Eq. 13）は次式で求まる（$m \le 4c$ ではゼロ）：

$$
\begin{aligned}
J_{\max,\mathrm{opt}}^{\mathrm{C3}} &= \phi_{\mathrm{PSII}} I_{\mathrm{abs}}\,\omega_{\mathrm{C3}}, \\
A_{j,\mathrm{opt}}^{\mathrm{C3}} &= \frac{\phi_{\mathrm{PSII}} I_{\mathrm{abs}}\,m_{\mathrm{C3}}\,\omega^*_{\mathrm{C3}}}{8\theta}, \\
V_{c\max,\mathrm{opt}}^{\mathrm{C3}} &= A_{j,\mathrm{opt}}^{\mathrm{C3}}\,\frac{c_{i,\mathrm{C3}} + K_{m,\mathrm{C3}}}{c_{i,\mathrm{C3}} - \Gamma^*_{\mathrm{C3}}}, \\
R_{25} &= \frac{b_{\mathrm{resp}}\,V_{c\max,\mathrm{opt}}}{f_r(T_g)}
\end{aligned} \tag{7.11}
$$

得られた日次最適容量はピーク型 Arrhenius・MMRT 温度係数で $25^\circ\mathrm{C}$ 基準プール目標値へ換算し、露出葉面積 $L_{\mathrm{sc}} = \max(L_{\mathrm{exp}}, 1)$ に比例した上限と CN モデル（第 7.8 節）の窒素順化係数 $s_{N,\mathrm{photo}}$ を乗じて 15 日 EMA で更新する（同時に温暖生育日のみ $T_{\mathrm{home}}$ を更新）：

$$
\begin{aligned}
T_{\mathrm{home}}^{n+1} &= T_{\mathrm{home}}^n + \alpha_{\mathrm{home}}\mathbb{I}_{T_{\mathrm{day}} > 273.15}(T_{\mathrm{day}} - T_{\mathrm{home}}^n), \qquad s_{N,\mathrm{photo}} = 0.48 + 0.52\operatorname{clamp}(\phi_N,\ 0.15,\ 1.0), \\
V_{c\max 25,\mathrm{tgt}}^k &= s_{N,\mathrm{photo}}\,\min\!\left(\frac{V_{c\max,\mathrm{opt}}^k}{\max(f_V(T_g), 0.05)},\ 300\,L_{\mathrm{sc}}\right), \qquad J_{\max 25,\mathrm{tgt}}^k = s_{N,\mathrm{photo}}\,\min\!\left(\frac{J_{\max,\mathrm{opt}}^k}{\max(f_J(T_g), 0.05)},\ 700\,L_{\mathrm{sc}}\right), \\
V_{p\max 25,\mathrm{tgt}}^{\mathrm{C4}} &= s_{N,\mathrm{photo}}\,\min\!\left(\frac{V_{p\max,\mathrm{opt}}^{\mathrm{C4}}}{\max(f_P(T_g), 0.05)},\ 400\,L_{\mathrm{sc}}\right), \qquad R_{25,\mathrm{tgt}}^k = s_{N,\mathrm{photo}}\,\min\!\left(\frac{b_{\mathrm{resp}}V_{c\max,\mathrm{opt}}^k}{\max(f_r(T_g), 0.05)},\ 10\,L_{\mathrm{sc}}\right)
\end{aligned} \tag{7.11b}
$$

**$\mathrm{C}_4$ P-Model（Scott & Smith, 2022, JAMES, Eqs. 1–26; von Caemmerer, 2000）**：$\mathrm{C}_4$ 植物は葉肉細胞での PEPC 炭酸固定（ミカエリス定数 $K_{p25} = 60.5\ \mu\mathrm{mol\ mol^{-1}}$, $\Delta H_{a,K_p} = 27.2\ \mathrm{kJ\ mol^{-1}}$, $\beta_{\mathrm{C4}} = 166.0$）と維管束鞘細胞への $\mathrm{CO}_2$ 濃縮機構（漏出率 $\phi_L = 0.20$、維管束鞘コンダクタンス $g_{bs} = 0.003\ \mathrm{mol\ m^{-2}\ s^{-1}}$、$\Gamma^*_{25,\mathrm{C4}} = 2.60\ \mathrm{Pa}$, $K_{c25,\mathrm{C4}} = 121.0\ \mathrm{Pa}$, $K_{o25,\mathrm{C4}} = 29200\ \mathrm{Pa}$）を持つ。最適葉肉 $\mathrm{CO}_2$ 比 $\chi_{m,\mathrm{C4}}$ および葉肉分圧 $c_m = \chi_{m,\mathrm{C4}} c_a$ は次式で与えられる：

$$
\begin{aligned}
\xi_{\mathrm{C4}} &= \sqrt{\frac{\beta_{\mathrm{C4}} K_p}{1.6\,\eta^*}}, \\
\chi_{m,\mathrm{C4}} &= \operatorname{clamp}\!\left(\frac{\xi_{\mathrm{C4}}}{\xi_{\mathrm{C4}} + \sqrt{D}},\ 0.05,\ 0.92\right)
\end{aligned} \tag{7.12}
$$

$\mathrm{C}_4$ の RuBP/PEP 再生に要する $5\ \mathrm{mol\ e^- / mol\ CO_2}$ 化学量論（比 $4/5 = 0.80$）、維管束鞘漏出 ATP 損失 $(1 - \phi_L)$（実効量子収率比 $0.64$）および低温感受性シグモイドゲート $g_{\mathrm{chill}}(T_g)$ を含め、初期推定値 $c_{bs}^{(0)} = c_m + 250\ \mathrm{Pa}$ から 2 回の不動点反復で維管束鞘 $\mathrm{CO}_2$ 分圧 $c_{bs}$ と光律速同化速度 $A_{l,\mathrm{opt}}^{\mathrm{C4}}$ を連立する：

$$
\begin{aligned}
g_{\mathrm{chill}}(T_g) &= \frac{1}{1 + \exp\!\big(-0.35(T_{g,C} - 12.0)\big)}, \\
m_{\mathrm{C4}} &= 0.80(1 - \phi_L)\,g_{\mathrm{chill}}(T_g)\,\frac{c_{bs} - \Gamma^*_{\mathrm{C4}}}{c_{bs} + 2\Gamma^*_{\mathrm{C4}}}, \\
A_{l,\mathrm{opt}}^{\mathrm{C4}} &= \frac{\phi_{\mathrm{PSII}} I_{\mathrm{abs}}\,m_{\mathrm{C4}}\,\omega^*_{\mathrm{C4}}}{8\theta}
\end{aligned} \tag{7.13}
$$

各不動点反復では維管束鞘漏出速度 $L_{\mathrm{leak}}$ と露出群落コンダクタンスを用いて $c_{bs}$ を更新する：

$$
\begin{aligned}
L_{\mathrm{leak}} &= \frac{\phi_L}{1 - \phi_L}\,A_{l,\mathrm{opt}}^{\mathrm{C4}}, \\
c_{bs} &= c_m + \frac{L_{\mathrm{leak}}\times 10^{-6}}{g_{bs}\,\max(L_{\mathrm{exp}}, 0.02)}\,p_{\mathrm{sfc}}
\end{aligned} \tag{7.14}
$$

収束後の 3 酵素配位（電子伝達・PEPC・Rubisco）の最適容量は次式で決まり、式 (7.11b) により 15 日 EMA で $25^\circ\mathrm{C}$ 基準プールへ順化される：

$$
\begin{aligned}
J_{\max,\mathrm{opt}}^{\mathrm{C4}} &= \phi_{\mathrm{PSII}} I_{\mathrm{abs}}\,\omega_{\mathrm{C4}}, \\
V_{p\max,\mathrm{opt}}^{\mathrm{C4}} &= \big(A_{l,\mathrm{opt}}^{\mathrm{C4}} + L_{\mathrm{leak}}\big)\frac{K_p + c_m}{c_m}, \\
V_{c\max,\mathrm{opt}}^{\mathrm{C4}} &= A_{l,\mathrm{opt}}^{\mathrm{C4}}\,\frac{c_{bs} + K_{m,\mathrm{C4}}}{c_{bs} - \Gamma^*_{\mathrm{C4}}}
\end{aligned} \tag{7.15}
$$

自律 $\mathrm{C}_4$ 優占度 $F_4$（Scott & Smith, 2022, Eq. 26; Luo et al., 2024; Lavergne et al., 2026）は、日中 Kok 抑制を含む南中純同化速度 $A_{n,k}^{\mathrm{mid}}$ の相対優位度 $\Delta A_{\mathrm{rel}}$（閾値 $0.01$）に、生育期低温ゲート $f_{\mathrm{chill,C4}}$、木本上層林冠による被陰 $\exp(-k L\, f_{\mathrm{woody}})$、生産力ゲート、および定着葉面積指数ゲートを乗じた目標値 $F_{4,\mathrm{tgt}}$ へ緩和する。冬季や乾季の休眠期に確立済みの $\mathrm{C}_3/\mathrm{C}_4$ 組成が消失しないよう、緩和率 $\alpha_{F_4}$ は活動期ゲート $f_{\mathrm{act,C4}}$ で制御され、活動期約 43 日、休眠期はその 50 分の 1 の速度で緩やかに更新する：

$$
\begin{aligned}
A_{n,k}^{\mathrm{mid}} &= A_{\mathrm{opt},k} - (1 - 0.30)b_{\mathrm{resp}}V_{c\max,\mathrm{opt}}^k, \qquad \Delta A_{\mathrm{rel}} = \frac{A_{n,\mathrm{C4}}^{\mathrm{mid}} - A_{n,\mathrm{C3}}^{\mathrm{mid}}}{|A_{n,\mathrm{C3}}^{\mathrm{mid}}| + 1.0}, \\
f_{\mathrm{sav,gap}} &= \sigma\big(4.0(\mathrm{AI} - 1.05)\big), \qquad f_{\mathrm{crown}} = (1 - f_{\mathrm{sav,gap}})(0.78 + 0.22\,f_{\mathrm{evg}}) + f_{\mathrm{sav,gap}}(0.30 + 0.70\,f_{\mathrm{evg}}), \\
f_{\mathrm{woody}} &= \sigma\!\left(\frac{h_c - 5.5}{2.5}\right) f_{\mathrm{crown}}, \qquad f_{\mathrm{chill,C4}} = \sigma\!\big(0.35(T_g - 285.15)\big), \\
F_{4,\mathrm{tgt}} &= \exp(-k L\,f_{\mathrm{woody}})\,f_{\mathrm{chill,C4}}\,\sigma\!\big(8(\Delta A_{\mathrm{rel}} - 0.01)\big)\,\sigma\!\left(\frac{\max(A_{n,\mathrm{C3}}^{\mathrm{mid}}, A_{n,\mathrm{C4}}^{\mathrm{mid}}) - 0.35}{0.20}\right)\big(1 - e^{-L/0.08}\big), \\
f_{\mathrm{act,C4}} &= \sigma\!\left(\frac{\max(A_{n,\mathrm{C3}}^{\mathrm{mid}}, A_{n,\mathrm{C4}}^{\mathrm{mid}}) - 1.0}{0.5}\right)\big(1 - e^{-L_{\mathrm{exp}}/0.25}\big), \qquad \alpha_{F_4} = 0.35\,\alpha_{\mathrm{EMA}}\,(0.02 + 0.98\,f_{\mathrm{act,C4}})
\end{aligned} \tag{7.16}
$$

### 7.4 瞬間 2 葉ガス交換・$\mathrm{C}_3/\mathrm{C}_4$ リービッヒ共律速と重み付け混合・葉面境界層連成・土壌水分ストレス $\beta_{\mathrm{opt}}$

日周ステップでは、順化気孔感度 $\xi(T_g)$ と量子収率 $\phi_{\mathrm{PSII}}(T_g)$ を日内一定に保持したまま（Schneider et al., 2025）、陽葉・陰葉（添字 $f\in\{\mathrm{sun}, \mathrm{sh}\}$）のそれぞれで土壌水分ストレス $\beta_{\mathrm{opt}}$ とピーク型 Arrhenius 応答により瞬時酵素活性 $(V_c, J_{\max}, V_p)$ を評価し、非直角双曲線（曲率 $\theta = 0.85$）で電子伝達速度 $(J_{\mathrm{C3}}, J_{\mathrm{C4}})$ を求める。

AOBA は 2 葉（陽葉・陰葉）分割および MAML サブグリッド不均一性により群落スケールで律速遷移を生じるため、単葉の双曲線平滑化に伴う協調点での系統的目減り（$\mathrm{C}_3$ で約 $-12\%$、$\mathrm{C}_4$ 二重平滑化で約 $-29\%$〜$-41\%$）を排し、各葉区分で厳密なリービッヒ最小値則（Farquhar et al., 1980; von Caemmerer, 2000）により $\mathrm{C}_3$ および $\mathrm{C}_4$ 総同化速度 $(A_{\mathrm{C3}}, A_{\mathrm{C4}})$ を算出する：

$$
\begin{aligned}
A_{c,\mathrm{C3}} &= V_{c,\mathrm{C3}}\,\max\!\left(\frac{c_{i,\mathrm{C3}} - \Gamma^*_{\mathrm{C3}}}{c_{i,\mathrm{C3}} + K_{m,\mathrm{C3}}},\ 0\right), \qquad A_{j,\mathrm{C3}} = \frac{J_{\mathrm{C3}}}{4}\,\max\!\left(\frac{c_{i,\mathrm{C3}} - \Gamma^*_{\mathrm{C3}}}{c_{i,\mathrm{C3}} + 2\Gamma^*_{\mathrm{C3}}},\ 0\right), \\
A_{\mathrm{C3}} &= \min\!\big(A_{c,\mathrm{C3}},\ A_{j,\mathrm{C3}}\big)
\end{aligned} \tag{7.17}
$$

$\mathrm{C}_4$ 光合成では濃縮維管束鞘分圧 $c_{bs,4} = 10\,c_{m,\mathrm{C4}}$ および $\Gamma^*_{4,\mathrm{inst}} = 0.1\,\Gamma^*_{\mathrm{C3}}(T_l)$ のもとで Rubisco・電子伝達・PEPC の 3 律速速度を評価する：

$$
\begin{aligned}
c_{bs,4} &= 10\,c_{m,\mathrm{C4}}, \qquad \Gamma^*_{4,\mathrm{inst}} = 0.1\,\Gamma^*_{\mathrm{C3}}(T_l), \qquad A_{c,\mathrm{C4}} = V_{c,\mathrm{C4}}\,\max\!\left(\frac{c_{bs,4} - \Gamma^*_{4,\mathrm{inst}}}{\max(c_{bs,4} + K_{m,\mathrm{C3}}(T_l),\ 1.0)},\ 0\right), \\
A_{l,\mathrm{C4}} &= 0.20(1 - \phi_L)\,J_{\mathrm{C4}}\,g_{\mathrm{chill}}(T_l), \qquad A_{p,\mathrm{C4}} = (1 - \phi_L)\,V_{p,\mathrm{C4}}\,\frac{c_{m,\mathrm{C4}}}{\max(c_{m,\mathrm{C4}} + K_p,\ 0.5)}, \\
A_{\mathrm{C4}} &= \min\!\big(A_{c,\mathrm{C4}},\ A_{l,\mathrm{C4}},\ A_{p,\mathrm{C4}}\big)
\end{aligned} \tag{7.18}
$$

ここで $T_l$ は陽葉または陰葉の葉温である。式 (7.17)–(7.18) により、南中順化点における瞬時同化速度は式 (7.11) および式 (7.13) の協調順化速度へ厳密比 $1.000$ で一致する。葉暗呼吸は日中の光による Kok 抑制係数 $f_{\mathrm{Kok}}(I_{\mathrm{PAR}})$（明所で最大 $30\%$ 抑制、半飽和 $20\ \mu\mathrm{mol\ m^{-2}\ s^{-1}}$; Heskel et al., 2013; Tcherkez et al., 2017; Mercado et al., 2018）および土壌水分ストレス低減係数 $f_{\mathrm{ws}}(\beta_{\mathrm{opt}}) = 0.35 + 0.65\,\beta_{\mathrm{opt}}$ を含む。各経路の気孔コンダクタンス（モル単位）、低 LAI スケーリング付きクチクラ最小コンダクタンス $g_0$、および自律優占度 $F_4$ による $\mathrm{C}_3/\mathrm{C}_4$ 重み付け混合（総同化 $A_{\mathrm{mix}}$・葉呼吸 $R_{d,\mathrm{mix}}$・気孔コンダクタンス $g_{sw,\mathrm{mol}}$）は次式で与えられる：

$$
\begin{aligned}
f_{\mathrm{Kok}}(I_{\mathrm{PAR}}) &= 1 - 0.30\,\operatorname{clamp}\!\left(\frac{I_{\mathrm{PAR}}}{I_{\mathrm{PAR}} + 20},\ 0,\ 1\right), \qquad f_{\mathrm{ws}}(\beta_{\mathrm{opt}}) = 0.35 + 0.65\,\beta_{\mathrm{opt}}, \\
R_{d,k} &= R_{25,k}\,f_r(T_l)\,f_{\mathrm{Kok}}(I_{\mathrm{PAR}})\,f_{\mathrm{ws}}(\beta_{\mathrm{opt}}) \quad (k\in\{\mathrm{C3},\mathrm{C4}\}), \\
g_{sw,3} &= \frac{1.6\,\max(A_{\mathrm{C3}} - R_{d,\mathrm{C3}},\ 0)\times 10^{-6}}{\max\!\big((c_s/p_{\mathrm{sfc}})(1 - \chi_{\mathrm{C3}}),\ 10^{-6}\big)}, \\
g_{sw,4} &= \frac{1.6\,\max(A_{\mathrm{C4}} - R_{d,\mathrm{C4}},\ 0)\times 10^{-6}}{\max\!\big((c_s/p_{\mathrm{sfc}})(1 - \chi_{m,\mathrm{C4}}),\ 10^{-6}\big)}, \\
g_0 &= 0.002\,\beta_{\mathrm{opt}}\operatorname{clamp}(L_{\mathrm{exp}}, 0, 1)\,\mathbb{I}_{L_{\mathrm{sun}} + L_{\mathrm{sh}} > 0.01}, \\
A_{\mathrm{mix}} &= (1 - F_4) A_{\mathrm{C3}} + F_4 A_{\mathrm{C4}}, \qquad R_{d,\mathrm{mix}} = (1 - F_4) R_{d,\mathrm{C3}} + F_4 R_{d,\mathrm{C4}}, \\
g_{sw,\mathrm{mol}} &= (1 - F_4) g_{sw,3} + F_4 g_{sw,4} + g_0
\end{aligned} \tag{7.19}
$$

さらに葉面境界層コンダクタンス $g_{bw}$ との直列連成を二重計上なく整合させるため、葉面 $\mathrm{CO}_2$ 分圧 $c_s$ および葉面飽差 $D_s$ について 2 回の不動点反復を実行する（$\mathrm{CO}_2$ 境界層コンダクタンス $g_{bc} = g_{bw}/1.37$; Dai et al., 2004, Eqs. 11, 45; Bonan et al., 2018）：

$$
\begin{aligned}
c_s &= \operatorname{clamp}\!\left(c_a - \frac{\max(A_{\mathrm{mix}} - R_{d,\mathrm{mix}},\ 0)\times 10^{-6}}{g_{bc}}\,p_{\mathrm{sfc}},\ 0.35\,c_a,\ c_a\right), \\
D_s &= \max\!\left(\frac{g_{bw}}{g_{bw} + g_{sw,\mathrm{mol}}}\,D_{\mathrm{af}},\ 20.0\right), \\
g_{sw,\mathrm{ms}} &= g_{sw,\mathrm{mol}}\,\frac{R^* T_l}{p_{\mathrm{sfc}}}
\end{aligned} \tag{7.20}
$$

気孔土壌水分ストレス係数 $\beta_{\mathrm{opt}}\in[0,1]$ は経験的閾値を用いず、Holtzman et al. (2024, Eqs. 2, 7) および Lu, Duursma & Medlyn (2016) の時間積分最適気孔理論により、気候学的生育期最長無降雨日数 $D_{\max}$ から決まる乾燥時定数 $\tau$、15 日平均潜在蒸発散量 $E_{\mathrm{pot}}$、根圏貯水容量 $S_R$ および根圏有効液相水分 $W_{\mathrm{avail}}$（下限 $w_c = 0.05 S_R$）から求める：

$$
\begin{aligned}
\tau &= 0.85\,D_{\max} + 6.59\ [\mathrm{days}], \\
\beta_{\mathrm{opt}} &= \operatorname{clamp}\!\left(\sqrt{\frac{\max(W_{\mathrm{avail}} - w_c,\ 0)}{\operatorname{clamp}(\tau E_{\mathrm{pot}},\ 0.10 S_R,\ 0.85 S_R)}},\ 0,\ 1\right)
\end{aligned} \tag{7.21}
$$

### 7.5 予報 EEO 葉面積指数（Lambert-$W_0$ 導出）・常緑/落葉比・根圏容量 $S_R$・樹高 $h_c$

日次更新 `update_daily_lai_root_height` では、$\mathrm{C}_3/\mathrm{C}_4$ 日次光利用効率 $(\mathrm{LUE}_{\mathrm{C3}}, \mathrm{LUE}_{\mathrm{C4}})$、完全被覆（$\mathrm{fAPAR} = 1$）時の日次潜在総一次生産 $A_{0,\mathrm{day}}$（Körner, 2012 の $5^\circ\mathrm{C}$ 維管束成長ゲート付き）および土壌水分ゲート付き生産 $A_{0,\mathrm{fav}}$ を評価する：

$$
\begin{aligned}
\mathrm{LUE}_{\mathrm{C3}} &= \phi_{\mathrm{PSII}}(T)\,m_{\mathrm{C3}}\,\frac{\omega^*_{\mathrm{C3}}}{8\theta}, \qquad m_{\mathrm{C4,day}} = 0.92\,\frac{c_{i4}}{c_{i4} + K_p}, \\
\mathrm{LUE}_{\mathrm{C4}} &= 0.68\,\phi_{\mathrm{PSII}}(T)\,m_{\mathrm{C4,day}}\,\frac{\omega^*_{\mathrm{C4}}}{8\theta}\,\sigma\!\big(0.35(T_C - 13)\big), \qquad \mathrm{LUE}_{\mathrm{eff}} = (1 - f_{\mathrm{C4}})\mathrm{LUE}_{\mathrm{C3}} + f_{\mathrm{C4}}\max(\mathrm{LUE}_{\mathrm{C4}}, \mathrm{LUE}_{\mathrm{C3}}), \\
A_{0,\mathrm{day}} &= \mathrm{LUE}_{\mathrm{eff}}\,\mathrm{PPFD}_{\mathrm{day}}\,\frac{1}{1 + \exp\!\big(-0.5(T_C - 5.0)\big)}, \qquad A_{0,\mathrm{fav}} = A_{0,\mathrm{day}}\,\beta_{\mathrm{opt}}\,\sigma\!\big(14(\beta_{\mathrm{opt}} - 0.25)\big)
\end{aligned} \tag{7.22}
$$

潜在蒸発散基準の無降雨判定閾値 $P_{\mathrm{dry,th}}$ により微小霧雨が熱帯の乾季連続無降雨日数を誤リセットするのを防ぎつつ、湿潤化時は速く（$\alpha_{\mathrm{hydro}} = 1.50\,\alpha_{\mathrm{yr}}$）乾燥化時は年時定数（$\alpha_{\mathrm{yr}} = 1/365.2425$）をとる非対称水文気候 EMA、$\alpha_{\mathrm{PET}} = 1.25\,\alpha_{\mathrm{yr}}$、最盛期包絡線 $A_{0,\mathrm{day,max}}$（対称な 1 年 EEO 記憶 $\alpha_{\mathrm{yr}}$）、および暖候期乾燥頻度 $f_{\mathrm{dr,yr}}$（$T > 278.15\ \mathrm{K}$ かつ $\beta_{\mathrm{opt}} < 0.42$）を追跡する：

$$
\begin{aligned}
P_{\mathrm{dry,th}} &= \operatorname{clamp}(0.35\,\mathrm{PET}_{\mathrm{day}},\ 0.5,\ 2.5)\ [\mathrm{mm}], \qquad w_{\mathrm{erode}} = \frac{P_{\mathrm{day}}}{\max(0.50\,\mathrm{PET}_{\mathrm{day}},\ 2.5)}, \\
D_{\mathrm{spell}}^{n+1} &= \begin{cases} D_{\mathrm{spell}}^n + 1, & P_{\mathrm{day}} < P_{\mathrm{dry,th}}\ \text{かつ}\ T > 273.15\ \mathrm{K}, \\ \max(D_{\mathrm{spell}}^n - w_{\mathrm{erode}},\ 0), & \text{それ以外}, \end{cases} \\
D_{\max,\mathrm{ann}}^{n+1} &= \max\!\big((1 - \alpha_{\mathrm{yr}})D_{\max,\mathrm{ann}}^n,\ D_{\mathrm{spell}}^{n+1}\big), \qquad D_{\max}^{n+1} = (1 - \alpha_{\mathrm{yr}})D_{\max}^n + \alpha_{\mathrm{yr}}\operatorname{clamp}(D_{\max,\mathrm{ann}}^{n+1},\ 1,\ 200), \\
P_{\mathrm{yr}}^{n+1} &= (1 - \alpha_{\mathrm{hydro}})P_{\mathrm{yr}}^n + \alpha_{\mathrm{hydro}}(365.2425\,P_{\mathrm{day}}), \qquad \mathrm{PET}_{\mathrm{yr}}^{n+1} = (1 - \alpha_{\mathrm{PET}})\mathrm{PET}_{\mathrm{yr}}^n + \alpha_{\mathrm{PET}}(365.2425\,\mathrm{PET}_{\mathrm{day}}), \\
A_{0,\mathrm{day,max}}^{n+1} &= (1 - \alpha_{\mathrm{env}})A_{0,\mathrm{day,max}}^n + \alpha_{\mathrm{env}} A_{0,\mathrm{fav}}, \qquad f_{\mathrm{dr,yr}}^{n+1} = (1 - \alpha_{\mathrm{yr}})f_{\mathrm{dr,yr}}^n + \alpha_{\mathrm{yr}}\mathbb{I}_{T > 278.15}\,\mathbb{I}_{\beta_{\mathrm{opt}} < 0.42}
\end{aligned} \tag{7.22b}
$$

**1. 年間上限 $\mathrm{fAPAR}_{\max}$ と $L_{\max}$（Cai et al., 2025, Eqs. 1–2, 12; Zhou et al., 2025, Eq. 6）**：乾燥指数 $\mathrm{AI} = \mathrm{PET}_{\mathrm{yr}} / P_{\mathrm{yr}}$・実効乾季日数 $d_{\mathrm{eff}} = \max(D_{\max}, \operatorname{clamp}(D_{\mathrm{cum}}/E_{\mathrm{pot}}, 0, 200))$・生育期加重飽差 $D_{\mathrm{grow}} = D_{\mathrm{ann}}(0.65 + 0.35 f_{\mathrm{gsl}})$（$D_{\mathrm{ann}}$ は $T > 278.15\ \mathrm{K}$ かつ $(\beta_{\mathrm{opt}} > 0.22$ または $P_{\mathrm{day}} > 1.0\ \mathrm{mm})$ で $\alpha_{\mathrm{EMA}}$、休眠日は $0.25\,\alpha_{\mathrm{yr}}$ で更新）から利用可能降水率 $f_0(\mathrm{AI}, d_{\mathrm{eff}})$ を介して水律速上限 $\mathrm{fAPAR}_w$ と基準葉同化量 $a_{\mathrm{leaf}}$ 診断用の予備光律速上限 $\mathrm{fAPAR}_{c0}$ を算出する：

$$
\begin{aligned}
\mathrm{AI} &= \frac{\mathrm{PET}_{\mathrm{yr}}}{\max(P_{\mathrm{yr}},\ 1.0)}, \qquad f_{\mathrm{hyper}} = \sigma\!\left(\frac{P_{\mathrm{yr}} - 62.0}{20.0}\right), \qquad f_{\mathrm{seas}} = 1 - 0.16\,\sigma\!\big(3.5(\mathrm{AI} - 1.15)\big)\,\sigma\!\left(\frac{d_{\mathrm{eff}} - 60.0}{20.0}\right), \\
f_0(\mathrm{AI}, d_{\mathrm{eff}}) &= \frac{0.80\,f_{\mathrm{hyper}}\,f_{\mathrm{seas}}}{1 + 0.11\,\max(\mathrm{AI} - 1.10,\ 0)^{1.05}}, \qquad f_{\mathrm{wh}} = \sigma\big(4.0(1.05 - \mathrm{AI})\big)\,\sigma\!\left(\frac{T_{\mathrm{hom}} - 295.15}{2.5}\right), \\
D_{\mathrm{leaf,eff}} &= \frac{D_{\mathrm{grow}}}{1 + 0.45\,f_{\mathrm{wh}}\,\max(D_{\mathrm{grow}} - 900.0,\ 0)/1000.0}, \\
A_{0,\mathrm{can,yr}} &= \max\!\big[f_{\mathrm{evg}} A_{0,\mathrm{yr}} + (1 - f_{\mathrm{evg}}) A_{0,\mathrm{fav,yr}},\ \operatorname{clamp}(0.75 f_{\mathrm{gsl}},\ 0.05,\ 0.22)\,A_{0,\mathrm{yr}}\big], \\
\mathrm{fAPAR}_w &= \frac{f_0(\mathrm{AI}, d_{\mathrm{eff}})\,P_{\mathrm{mol,yr}}\,c_a(1 - \chi_{\mathrm{eff,yr}})}{1.6\,D_{\mathrm{leaf,eff}}\,A_{0,\mathrm{can,yr}}}, \qquad \mathrm{fAPAR}_{c0} = 1 - \frac{z_{\mathrm{dec}} z_{\mathrm{herb}}}{k \max(A_{0,\mathrm{fav,yr}}, 0.35 A_{0,\mathrm{yr}})}
\end{aligned} \tag{7.23}
$$

式 (7.28)–(7.29) で常緑優占度 $f_{\mathrm{evg}}$ と実効葉建設コスト $z_{\mathrm{eff}}$ を更新した後、群落スケールの寒冷気候針葉クラスタリング・低高度太陽斜行消散係数 $k_{\mathrm{eff}}$（Stenberg, 1996; Chen et al., 1997; 非生育期低温レジーム $f_{\mathrm{cold,reg}} = \sigma((279.15 - T_{\mathrm{off}})/4.5)$ に依存）を適用し、限界利益条件 $\partial[A_{0,\mathrm{can,c}}(1 - e^{-k_{\mathrm{eff}} L}) - z_{\mathrm{eff}} L]/\partial L = 0$ の最終光律速上限 $\mathrm{fAPAR}_c$ で $\mathrm{fAPAR}_{c0}$ を置換する：

$$
\begin{aligned}
f_{\mathrm{cold,reg}} &= \sigma\!\left(\frac{279.15 - T_{\mathrm{off}}}{4.5}\right), \qquad k_{\mathrm{eff}} = k\big[1 + 0.90\,f_{\mathrm{cold,reg}}\big(0.35 + 0.95(1 - f_{\mathrm{gsl}})\big)\big], \\
A_{0,\mathrm{can,c}} &= \max\!\big[f_{\mathrm{evg}} A_{0,\mathrm{yr}} + (1 - f_{\mathrm{evg}}) A_{0,\mathrm{fav,yr}},\ \operatorname{clamp}(0.85 f_{\mathrm{gsl}},\ 0.08,\ 0.30)\,A_{0,\mathrm{yr}}\big], \\
\mathrm{fAPAR}_c &= 1 - \frac{z_{\mathrm{eff}}}{k_{\mathrm{eff}}\,A_{0,\mathrm{can,c}}}
\end{aligned} \tag{7.23b}
$$

水律速上限と光律速上限を対数和指数平滑最小（$K_{\mathrm{lse}} = 35$）で結合して $\mathrm{fAPAR}_{\max}$ および $L_{\max}$ を得る：

$$
\begin{aligned}
\mathrm{fAPAR}_{\max} &= \operatorname{clamp}\!\Big(\operatorname{lsemin}_{K=35}(\mathrm{fAPAR}_w,\ \mathrm{fAPAR}_c),\ 0,\ 0.96\Big), \\
L_{\max} &= -\frac{1}{k_{\mathrm{eff}}}\ln(1 - \mathrm{fAPAR}_{\max})
\end{aligned} \tag{7.24}
$$

**2. 季節定常落葉葉面積指数 $L_s$ と Lambert-$W_0$ 厳密解の導出（Zhou et al., 2025, Eqs. 15–20）**：季節的な葉面積の炭素収支均衡は、1 日の光合成同化量 $A_{0,\mathrm{fav}}(1 - e^{-k_{\mathrm{eff}} L_s})$ に葉への炭素配分効率 $m_{\mathrm{alloc}}$（配分係数 $\sigma_{\mathrm{Zhou}} = 1.0$、生育期日数 $\mathrm{GSL}$）を乗じた葉生成量が現存葉面積 $L_s$ の代謝・落葉損失と釣り合う不動点方程式で与えられる：

$$
\begin{aligned}
m_{\mathrm{alloc}} &= \frac{\sigma_{\mathrm{Zhou}}\,\mathrm{GSL}\,L_{\max}}{\max\big(A_{0,\mathrm{fav,yr}},\ 0.60\,A_{0,\mathrm{day,max}}\,\mathrm{GSL}\big)\,\mathrm{fAPAR}_{\max}}, \qquad \mu = m_{\mathrm{alloc}}\max\!\big(A_{0,\mathrm{day}}\beta_{\mathrm{opt}},\ 0.25\,\mathbb{I}_{\mathrm{fav}} A_{0,\mathrm{day,max}}\big), \\
L_s &= \mu\left(1 - e^{-k_{\mathrm{eff}} L_s}\right)
\end{aligned} \tag{7.25}
$$

式 (7.25) を $k_{\mathrm{eff}}(L_s - \mu) = -k_{\mathrm{eff}}\mu e^{-k_{\mathrm{eff}} L_s} = -k_{\mathrm{eff}}\mu e^{-k_{\mathrm{eff}}\mu} e^{-k_{\mathrm{eff}}(L_s - \mu)}$ すなわち $[-k_{\mathrm{eff}}(L_s - \mu)]e^{-k_{\mathrm{eff}}(L_s - \mu)} = -k_{\mathrm{eff}}\mu e^{-k_{\mathrm{eff}}\mu}$ と変形すると、Lambert-$W$ 関数の主枝 $W_0$（$W_0(x)e^{W_0(x)} = x$, Halley 3 次反復 5 回で評価）により厳密閉形式解が得られる：

$$
L_s = \min\!\left(\mu + \frac{1}{k_{\mathrm{eff}}} W_0\!\left(-k_{\mathrm{eff}}\mu e^{-k_{\mathrm{eff}}\mu}\right),\ L_{\max}\right) \tag{7.26}
$$

ここで $u = k_{\mathrm{eff}}\mu \le 1$ のとき $W_0(-u e^{-u}) = -u$ となって $L_s \equiv 0$（群落が自己維持できない休眠・乾燥状態）、$u > 1$ のとき $W_0(-u e^{-u}) \in (-1, 0) > -u$ となって正の定常葉面積 $L_s > 0$ が立ち上がる。

**3. 自律常緑・落葉葉習性 $f_{\mathrm{evg}}$ と窒素・低温結合実効コスト $z_{\mathrm{eff}}$（Kikuzawa, 1991; Givnish, 2002; Sakai & Larcher, 1987; Wang et al., 2023）**：落葉コスト $c_{\mathrm{dec}} = 4.45\ \mathrm{mol\ C\ m^{-2}\ yr^{-1}}$ に対し、年最低気温 $T_{\min,\mathrm{yr}}$ における耐寒強化因子 $f_{\mathrm{cold}}$、常緑葉建設コスト $c_{\mathrm{evg}}$、針葉光合成効率 $\eta_{\mathrm{evg}}$ および $-39^\circ\mathrm{C}$（$234.15\ \mathrm{K}$）以下の大陸性極寒凍害ペナルティ $\mathrm{frost}_{\mathrm{pen}}$ を次式で定める：

$$
\begin{aligned}
f_{\mathrm{cold}} &= \sigma\!\left(\frac{273.15 - T_{\min,\mathrm{yr}}}{5.0}\right), \qquad \tau_{\mathrm{evg}} = \operatorname{clamp}\!\left(\sqrt{\frac{2 b\, c_{\mathrm{evg}}}{\eta_{\mathrm{evg}} a_{\mathrm{leaf}}}},\ 1,\ 8\right), \\
S_{\mathrm{drought}} &= \max\!\left(\sigma\!\big(5.0(\mathrm{AI} - 1.35)\big)(1 - f_{\mathrm{gsl}}),\ 1.25(1 - f_{\mathrm{gsl}})\,\sigma\!\left(\frac{d_{\mathrm{eff}} - 55.0}{12.0}\right)\sigma\!\left(\frac{T_{\mathrm{hom}} - 285.0}{4.0}\right)\sigma\!\big(4.0(\mathrm{AI} - 1.08)\big),\ 0.88\,\sigma\!\left(\frac{D_{\mathrm{cum}} - 290}{45}\right)\sigma\!\left(\frac{\mathrm{AI} - 1.04}{0.12}\right)\sigma\!\left(\frac{T_{\mathrm{hom}} - 292.15}{3.0}\right)\right), \\
c_{\mathrm{dec,eff}} &= c_{\mathrm{dec}}\big[1 + 0.80(1 - \phi_N)(1 - S_{\mathrm{drought}})\big], \qquad c_{\mathrm{evg}} = \big[1.31 + 0.18\,f_{\mathrm{cold}} + 0.15(1 - \phi_N)\big]\,c_{\mathrm{dec}}, \qquad \eta_{\mathrm{evg}} = 1 - 0.11\,f_{\mathrm{cold}}, \\
\mathrm{frost}_{\mathrm{pen}} &= 8.5\,\sigma\!\left(\frac{234.15 - T_{\min,\mathrm{yr}}}{2.5}\right)
\end{aligned} \tag{7.27}
$$

Kikuzawa (1991, Eq. 5) の最適常緑葉寿命 $\tau_{\mathrm{evg}}$（葉老化時定数 $b = 15\ \mathrm{yr}$）、非生育期維持呼吸 $f_{\mathrm{resp,off}}$（$Q_{10}\approx 2$）、年乾燥指数 $\mathrm{AI} = 1.35$ 超の乾燥ストレスと温暖気候下（$T_{\mathrm{hom}} > 285\ \mathrm{K}$）での 55 日超の実効連続乾燥日数 $d_{\mathrm{eff}}$（$\mathrm{AI} > 1.08$）および $290\ \mathrm{mm}$ 超（$\mathrm{AI} > 1.04, T_{\mathrm{hom}} > 292.15\ \mathrm{K}$）の累積水分不足量 $D_{\mathrm{cum}}$ に伴う木部水理塞栓維持ストレス $S_{\mathrm{drought}}$（ペナルティ尺度 $C_{\mathrm{drought}} = 14.5\ \mathrm{mol\ C\ m^{-2}\ yr^{-1}}$; Malhi et al., 2009; Choat et al., 2012; Hirota et al., 2011）、Paulsen & Körner (2014) の 90 日生育期森林限界（$f_{\mathrm{gsl}} < 0.24$）に基づく亜寒帯ツンドラ除外項、および落葉展葉遅延（27 日）を用いて常緑・落葉の年間純炭素利得 $(g_{\mathrm{evg}}, g_{\mathrm{dec}})$ と常緑優占度目標 $f_{\mathrm{evg,tgt}}$ を評価する（$\mathrm{C}_4$ 草本ペナルティは非木本林冠ギャップ $(1 - f_{\mathrm{wood,st}})$ にのみ作用させ、高木閉鎖熱帯雨林におけるサバンナ双安定ロックを排する）：

$$
\begin{aligned}
g_{\mathrm{evg}} &= \eta_{\mathrm{evg}}\!\left(1 - \frac{\tau_{\mathrm{evg}}}{2b}\right)a_{\mathrm{leaf}} - \frac{c_{\mathrm{evg}}}{\tau_{\mathrm{evg}}} - 13.8\,f_{\mathrm{resp,off}}(1 - f_{\mathrm{gsl}}) - \mathrm{frost}_{\mathrm{pen}} - 11\,\sigma\!\big(22(0.24 - f_{\mathrm{gsl}})\big)\sigma\!\left(\frac{261.15 - T_{\mathrm{off}}}{3.5}\right) - C_{\mathrm{drought}}\,S_{\mathrm{drought}}, \\
g_{\mathrm{dec}} &= \left(1 - \frac{27}{365.2425 f_{\mathrm{gsl}}}\right)\!\left(1 - \frac{f_{\mathrm{gsl}}}{2 b_{\mathrm{dec}}}\right)a_{\mathrm{leaf}} - c_{\mathrm{dec,eff}}, \\
f_{\mathrm{evg,tgt}} &= \sigma\!\left(\frac{6(g_{\mathrm{evg}} - g_{\mathrm{dec}})}{c_{\mathrm{dec}}}\right)\big[1 - 0.75\,f_{\mathrm{C4}}(1 - f_{\mathrm{wood,st}})\big]
\end{aligned} \tag{7.28}
$$

ここで基準葉同化量 $a_{\mathrm{leaf}}$、落葉老化定数 $b_{\mathrm{dec}}$、非生育期呼吸温度係数 $f_{\mathrm{resp,off}}$、および適応的常緑緩和率 $\alpha_{\mathrm{evg,nat}}$ は次式で与えられる：

$$
\begin{aligned}
a_{\mathrm{leaf}} &= \max\!\left(\frac{A_{0,\mathrm{fav,yr}}\,\mathrm{fAPAR}_{\max,0}}{\max(L_{\max,0},\ 0.50)},\ 1.0\right), \qquad b_{\mathrm{dec}} = \frac{b}{2.5} = 6.0\ \mathrm{yr}, \\
f_{\mathrm{resp,off}} &= \exp\!\Big(\operatorname{clamp}\big(0.0693(T_{\mathrm{off}} - 298.15),\ -6,\ 3\big)\Big), \qquad \alpha_{\mathrm{evg,nat}} = \begin{cases} 3.5\,\alpha_{\mathrm{yr}}, & |f_{\mathrm{evg,tgt}} - f_{\mathrm{evg}}| > 0.18, \\ 1.5\,\alpha_{\mathrm{yr}}, & \text{それ以外} \end{cases}
\end{aligned} \tag{7.28b}
$$

常緑葉の償却コスト・木本占有率 $f_{\mathrm{wood,st}} = h_c/(h_c + 2.5)$・草本 $\mathrm{C}_4$ 葉高 SLA 建設比 $z_{\mathrm{herb}}$・低温土壌の細根/菌根養分獲得および冬期維持支持コストペナルティ $c_{\mathrm{cold,soil}}$（Reich et al., 2014; Wang et al., 2023）・暖候期乾燥頻度ペナルティ（$f_{\mathrm{dr,yr}}$）・陸域 CN モデル（第 7.8 節）の窒素充足度 $\phi_N \in [0.25, 1.0]$（Stocker & Prentice, 2024）を統合して実効葉建設コスト $z_{\mathrm{eff}}$ を定め、常緑成分 $L_{\mathrm{evg}}$（生育温度・水分ゲート付き成長、乾燥枯死および $T_{\mathrm{frost}} = 234.15\ \mathrm{K}$ 急性凍死付き）と落葉成分 $L_{\mathrm{dec}}$（15 日 EMA）の 2 時間スケールで総葉面積 $L = L_{\mathrm{evg}} + L_{\mathrm{dec}}$ を予報する：

$$
\begin{aligned}
f_{\mathrm{wood,st}} &= \frac{h_c}{h_c + 2.5}, \qquad z_{\mathrm{herb}} = 1 - 0.50\,f_{\mathrm{C4}}(1 - f_{\mathrm{wood,st}})\sigma\!\left(\frac{\mathrm{AI} - 1.35}{0.5}\right), \\
c_{\mathrm{cold,soil}} &= 1 + 3.5\,f_{\mathrm{cold,reg}}\big(0.25 + 1.20(1 - f_{\mathrm{gsl}})\big), \qquad c_{\mathrm{sav,dr}} = 1 + 0.45\,f_{\mathrm{dr,yr}}\,\sigma\!\left(\frac{T_{\mathrm{home}} - 288.15}{3.0}\right)(0.4 + 0.6\,f_{\mathrm{C4}})f_{\mathrm{wood,st}}, \\
z_{\mathrm{eff}} &= \max\!\left((1 - f_{\mathrm{evg}})c_{\mathrm{dec}}z_{\mathrm{herb}} + f_{\mathrm{evg}}\frac{c_{\mathrm{evg}}}{\tau_{\mathrm{evg}}},\ 0.45\,c_{\mathrm{dec}}\right)c_{\mathrm{cold,soil}}\,c_{\mathrm{sav,dr}}\big[1 + 0.30(1 - \phi_N)\big], \\
\alpha_{\mathrm{evg,up}} &= \min\!\left(\frac{8}{\tau_{\mathrm{evg}} \cdot 365.2425},\ \alpha_{\mathrm{EMA}}\right)\sigma\big(0.5(T_C - 5)\big)\beta_{\mathrm{opt}}, \\
\alpha_{\mathrm{evg,dn}} &= \max\!\left(\frac{3}{\tau_{\mathrm{evg}}\cdot 365.2425},\ 0.025\,\sigma\!\left(\frac{T_{\mathrm{frost}} - T_{\min}}{2.5}\right),\ 0.020\,\operatorname{clamp}\!\left(\frac{0.25 - \beta_{\mathrm{opt}}}{0.25},\ 0,\ 1\right)\right)
\end{aligned} \tag{7.29}
$$

**4. 最適耐乾根圏貯水容量 $S_R$（Gao et al., 2014; Davis et al., 2017）**：日次累積水不足量 $D_{\mathrm{cum}}$ と深部通気帯降雨涵養効率 $f_{\mathrm{rech}}$（半乾燥サバンナで最大となり極乾燥砂漠で減衰）から根圏貯水容量目標 $S_{R,\mathrm{tgt}} \in [50, 450]\ \mathrm{kg\ m^{-2}}$（$\mathrm{mm}$ 等価）を算出し、乾燥拡大時は 3.3 倍速い非対称ラチェット応答（$10\alpha_{\mathrm{yr}}$ 対 $3\alpha_{\mathrm{yr}}$）で適応させる：

$$
\begin{aligned}
D_{\mathrm{cum}}^{n+1} &= \operatorname{clamp}\!\big((1 - 0.5\alpha_{\mathrm{yr}})D_{\mathrm{cum}}^n + \mathrm{fAPAR}_{\max}\mathrm{PET}_{\mathrm{day}} - P_{\mathrm{day}},\ 0,\ 450\big)\ [\mathrm{mm}], \\
f_{\mathrm{rech}} &= \frac{1}{1 + \big[\max(\mathrm{AI} - 1.25,\ 0) / 3.5\big]^{2.4}}, \qquad S_{R,\mathrm{tgt}} = \operatorname{clamp}\!\big(50 + 0.85\,D_{\mathrm{cum}}\,f_{\mathrm{rech}},\ 50,\ 450\big)\ [\mathrm{kg\ m^{-2}}]
\end{aligned} \tag{7.30}
$$

**5. 上限リミッタを用いない凝集–張力則・Darcy–重力–パイプモデル定常収支による潜在樹高 $h_c$（Koch et al., 2004; Choat et al., 2012; Hacke et al., 2001; Shinozaki et al., 1964; Kempes et al., 2011; Paulsen & Körner, 2014）**：林冠投影面積当たりの木本幹炭素供給 $S_{\mathrm{crown}}(h)$ と維持呼吸・幹枯死回転損失 $L_{\mathrm{crown}}(h)$ の自己制限的平衡から潜在樹高 $h_w^*$ を上限リミッタなしで解く。雨季有効乾燥指数 $\mathrm{AI}_{\mathrm{wet}}$ による土壌マトリック張力 $\Psi_{\mathrm{soil}}\ [\mathrm{MPa}]$ と季節乾燥木本の耐キャビテーション限界張力 $\Delta\Psi_{\mathrm{crit}} = 2.4 + 0.85\,s_{\mathrm{seas}}\ [\mathrm{MPa}]$（$s_{\mathrm{seas}} = \sigma(4(\mathrm{AI}-1.05))$、Choat et al., 2012）がキャビテーション余裕度 $\Delta\Psi_0 = \max(\Delta\Psi_{\mathrm{crit}} - \Psi_{\mathrm{soil}}, 0)$ と静水圧重力限界高度 $h_{\mathrm{grav}} = \Delta\Psi_0 / (\rho_w g)$（$\rho_w g = 9.80665\times 10^{-3}\ \mathrm{MPa\ m^{-1}}$）を定める。木部安全性–輸送効率トレードオフ ($k_v$)、形成層木化限界ゲート ($\phi_{\mathrm{xylog}}$)、葉窒素スケーリング ($n_{\mathrm{sc},h}$)、Shinozaki パイプモデル辺材呼吸 ($c_{\mathrm{pipe}}$)、および季節性キャビテーション回転促進を含む Niklas–Euler 幹回転 ($c_{\mathrm{turn}}$, 基準 $a_w = 0.16\ \mathrm{kg\ C\ m^{-2}\ m^{-1.30}}$, $\tau_w = 40\ \mathrm{yr}$) の交点として $h_w^*$ が決まり、草本高 $h_{\mathrm{herb}}$ と結合して非対称時定数（成長時 $5.0\,\alpha_{\mathrm{yr}}$、乾燥・過剰樹高枯死時 $6.0\,\alpha_{\mathrm{yr}}$、通常老化時 $2.5\,\alpha_{\mathrm{yr}}$）で日次更新する：

$$
\begin{aligned}
\mathrm{AI}_{\mathrm{wet}} &= \mathrm{AI}\,\operatorname{clamp}(0.32 + 0.68 f_{\mathrm{gsl}},\ 0.32,\ 1.0), \qquad s_{\mathrm{seas}} = \sigma\big(4(\mathrm{AI} - 1.05)\big), \qquad \Delta\Psi_{\mathrm{crit}} = 2.4 + 0.85\,s_{\mathrm{seas}}, \\
\Psi_{\mathrm{soil}} &= 0.30\,\mathrm{AI}_{\mathrm{wet}}^{1.20}\left(1 + \frac{d_{\mathrm{eff}}\,s_{\mathrm{seas}}}{140}\right), \qquad \Delta\Psi_0 = \max(\Delta\Psi_{\mathrm{crit}} - \Psi_{\mathrm{soil}},\ 0), \qquad h_{\mathrm{grav}} = \frac{\Delta\Psi_0}{\rho_w g}, \\
\phi_{\mathrm{xylog}} &= \sigma\!\left(\frac{T_{\mathrm{home}} - 278.15}{2.2}\right)\sigma\!\left(\frac{A_{0,\mathrm{fav,yr}} - 22}{8}\right)\sigma\!\left(\frac{f_{\mathrm{gsl}} - 0.24}{0.035}\right)\sigma\!\left(\frac{T_{\mathrm{off}} - 258.15}{4.0}\right), \qquad n_{\mathrm{sc},h} = 0.35 + 0.65\operatorname{clamp}(\phi_N,\ 0.15,\ 1.0), \\
S_{\mathrm{crown},0} &= 0.42\,\left[1 - 0.42\,f_{\mathrm{C4}}\,\sigma\!\left(\frac{\mathrm{AI} - 1.8}{0.9}\right)\right]\phi_{\mathrm{xylog}}\,n_{\mathrm{sc},h}\,(0.012011\,A_{0,\mathrm{fav,yr}})\,\mathrm{fAPAR}_{\max}^{1.35}\,\frac{\Delta\Psi_0}{\Delta\Psi_{\mathrm{crit}}}, \\
k_v &= \frac{\eta_w(T_{\mathrm{home}})(1 + 2\,s_{\mathrm{seas}})}{50}\sqrt{\frac{D_{\mathrm{ann}} + 150}{1000}}, \qquad c_{\mathrm{pipe}} = 0.55\,r_{\mathrm{sap}}\,Q_{10}\,(0.045)\,\frac{L_{\max}}{\max(\mathrm{fAPAR}_{\max}, 0.10)}, \qquad c_{\mathrm{turn}} = \frac{a_w}{\tau_w}\!\left[1 + 1.6\,s_{\mathrm{seas}}\,\sigma\!\left(\frac{d_{\mathrm{eff}} - 25}{15}\right)\right], \\
S_{\mathrm{crown},0}&\frac{\max(1 - h_w^* / h_{\mathrm{grav}}, 0)}{1 + k_v h_w^*} = c_{\mathrm{pipe}}\,h_w^* + c_{\mathrm{turn}}\,(h_w^*)^{1.30}, \qquad h_{\mathrm{herb}} = 0.05 + 0.35\,\frac{L_{\max}}{L_{\max} + 1.5}, \qquad h_{c,\mathrm{tgt}} = \max(h_w^*, h_{\mathrm{herb}})\ [\mathrm{m}], \\
\alpha_{h_c,\mathrm{base}} &= \begin{cases} 5.0\,\alpha_{\mathrm{yr}}, & h_{c,\mathrm{tgt}} > h_c, \\ 6.0\,\alpha_{\mathrm{yr}}, & h_{c,\mathrm{tgt}} \le h_c\ \text{かつ}\ (\beta_{\mathrm{opt}} < 0.35\ \text{または}\ h_c > h_{c,\mathrm{tgt}} + 3\ \mathrm{m}), \\ 2.5\,\alpha_{\mathrm{yr}}, & \text{それ以外} \end{cases}
\end{aligned} \tag{7.31}
$$

土地利用・土地被覆変化（`enable_lulcc = true`）により農地率 $f_{\mathrm{crop}}$ および牧草地率 $f_{\mathrm{past}}$（自然植生率 $f_{\mathrm{nat}} = \max(1 - f_{\mathrm{crop}} - f_{\mathrm{past}}, 0)$）が与えられる場合、管理被覆における年間上限 $L_{\max}$ の直接制限（農地 $\le 4.5$、牧草地 $\le 3.5$）、運動量粗度長上限（農地 $z_{0m} \le 0.12\ \mathrm{m}$、牧草地 $z_{0m} \le 0.06\ \mathrm{m}$）、および植生アルベド（$f_v = 1 - e^{-L_{\mathrm{exp}}}$, $(\alpha_{c,\mathrm{ref}}, \alpha_{p,\mathrm{ref}})$ は VIS 帯 $(0.14, 0.12)$、NIR 帯 $(0.42, 0.38)$）を自然 EEO 植生と面積重み付き統合する（$f_{\mathrm{evg}}, S_R, h_c$ の管理制限は第 7.11 節）：

$$
\begin{aligned}
L_{\max,\mathrm{man}} &= f_{\mathrm{nat}}\,L_{\max} + f_{\mathrm{crop}}\,\min(L_{\max},\ 4.5) + f_{\mathrm{past}}\,\min(L_{\max},\ 3.5), \\
z_{0m,\mathrm{eff}} &= f_{\mathrm{nat}}\,z_{0m} + f_{\mathrm{crop}}\,\min(z_{0m},\ 0.12) + f_{\mathrm{past}}\,\min(z_{0m},\ 0.06), \\
\alpha_{\mathrm{crop}} &= (1 - f_v)\,\alpha_{\mathrm{gnd}} + f_v\,\alpha_{c,\mathrm{ref}}, \qquad \alpha_{\mathrm{past}} = (1 - f_v)\,\alpha_{\mathrm{gnd}} + f_v\,\alpha_{p,\mathrm{ref}}
\end{aligned} \tag{7.31b}
$$

### 7.6 3 源エネルギー収支・積雪ヒステリシス/SNICAR・5 層凍土 Richards 土壌 (`src/aoba/surface.py`)

**積雪被覆率・樹冠埋没・積雪/裸地アルベド・SNICAR 暗化**：Swenson & Lawrence (2012, Eqs. 4–6) に従い、季節最大積雪水量 $S_{n,\max}$ とサブグリッド地形粗度 $\sigma_{\mathrm{topo}}$ により決まる融雪形状指数 $N_{\mathrm{melt}}$ から積雪・融雪ヒステリシス付き被覆率 $A_{\mathrm{sn}}$ を診断し、MATSIRO6 (2021, Eqs. 2.1–2.3) により積雪深 $d_{\mathrm{sn}} = S_n/\rho_{\mathrm{sn}}$（$\rho_{\mathrm{sn}} = 250\ \mathrm{kg\ m^{-3}}$）による樹冠埋没後の露出樹高 $h_{\mathrm{exp}}$ および露出葉面積 $L_{\mathrm{exp}}$ を評価する：

$$
\begin{aligned}
N_{\mathrm{melt}} &= \frac{200}{\operatorname{clamp}(\sigma_{\mathrm{topo}},\ 10,\ 1000)}, \\
A_{\mathrm{sn}} &= \min\!\left(\tanh\frac{S_n}{25},\ 1 - \left[\frac{\arccos(2 S_n/S_{n,\max} - 1)}{\pi}\right]^{N_{\mathrm{melt}}}\right), \\
h_{\mathrm{exp}} &= (1 - A_{\mathrm{sn}})h_c + A_{\mathrm{sn}}\max(h_c - d_{\mathrm{sn}},\ 0), \qquad L_{\mathrm{exp}} = L\frac{h_{\mathrm{exp}}}{\max(h_c,\ 0.05)}
\end{aligned} \tag{7.32}
$$

`enable_snow_bc_darkening = true` 時は表層 2 cm の黒色炭素・ダスト負荷 $(C_{\mathrm{BC}}, C_{\mathrm{dust}})$ による SNICAR 可視暗化率 $d_{\mathrm{frac}}$（Flanner et al., 2007；既定吸収係数 $k_{\mathrm{BC}} = 2.0\times 10^5\ \mathrm{m^2\ kg^{-1}}$、$k_{\mathrm{dust}} = 2.0\times 10^2\ \mathrm{m^2\ kg^{-1}}$ の滑らかな Michaelis–Menten 減衰）を適用し、鉱物レゴリス裸地アルベドは乾燥状態（VIS $0.20$, NIR $0.36$）から飽和状態（VIS $0.10$, NIR $0.20$）へ表層土壌飽和度 $s_0$ に応じて連続湿潤暗化する（CLM4.5 Sec. 3.2）：

$$
\begin{aligned}
\tau_{\mathrm{imp}} &= k_{\mathrm{BC}} C_{\mathrm{BC}} + k_{\mathrm{dust}} C_{\mathrm{dust}}, \qquad d_{\mathrm{frac}} = 0.45\,\frac{\tau_{\mathrm{imp}}}{1 + \tau_{\mathrm{imp}}}, \\
\alpha_{\mathrm{soil,vis}} &= 0.10 + 0.10(1 - s_0)^{1.5}, \qquad \alpha_{\mathrm{soil,nir}} = 0.20 + 0.16(1 - s_0)^{1.5}
\end{aligned} \tag{7.33}
$$

積雪アルベドは Yang et al. (1997) および MATSIRO6 の無次元雪齢 $A_g$（時定数 $\tau_{\mathrm{age}} = 10^6\ \mathrm{s}$, $T_{\mathrm{sn}} = \min(T_{\mathrm{skin}}, T_f)$, SNICAR が不純物を陽に扱う氷床上は $r_{\mathrm{dirt}} = 0$・陸地 $0.30$, 林床通過降雪 $P_{\mathrm{snow,thru}}$ でリフレッシュ）により清浄新雪（VIS $0.95$, NIR $0.73$；Flanner et al., 2007）から古雪（VIS $0.74$, NIR $0.48$）へ太陽天頂角補正（直達 $\mu = \mu_0$, 散乱 $\mu = \cos 50^\circ$）付きで遷移し、裸氷床（$S_n \le 0.01\ \mathrm{kg\ m^{-2}}$）は地温重み $w_{\mathrm{abl}} = \operatorname{clamp}((T_{s,0} - (T_f - 3))/3, 0, 1)$ に応じて低温乾燥フィルン（VIS $0.85$, NIR $0.60$；Cuffey & Paterson, 2010）から融解帯裸氷（VIS $0.55$, NIR $0.35$）へ遷移、樹冠積雪被覆（上限 $W_{\mathrm{sn,cap}} = 4.0\,L_{\mathrm{exp}}$）は積雪アルベドへ連続混成する：

$$
\begin{aligned}
f_{\mathrm{age}} &= \exp\!\left[5000\left(\frac{1}{T_f} - \frac{1}{\max(T_{\mathrm{sn}}, 200)}\right)\right], \qquad \Delta A_g = \big(f_{\mathrm{age}} + f_{\mathrm{age}}^{10} + r_{\mathrm{dirt}}\big)\frac{\Delta t}{\tau_{\mathrm{age}}}, \\
A_g^{n+1} &= \left[1 - \operatorname{clamp}\!\left(\frac{P_{\mathrm{snow,thru}}\Delta t}{10},\ 0,\ 1\right)\right](A_g^n + \Delta A_g), \qquad f_{\mathrm{alb}} = \frac{A_g}{1 + A_g}, \\
\hat{\alpha}_b &= \alpha_{b,\mathrm{new}} + f_{\mathrm{alb}}(\alpha_{b,\mathrm{old}} - \alpha_{b,\mathrm{new}}), \qquad \alpha_{\mathrm{sn},b}(\mu) = \hat{\alpha}_b + (1 - \hat{\alpha}_b)\,0.4(1 - \mu)^5 \quad (b\in\{\mathrm{vis},\mathrm{nir}\}), \\
f_{\mathrm{sn,can}} &= \operatorname{clamp}\!\left(\frac{W_{\mathrm{sn,can}}}{\max(4.0\,L_{\mathrm{exp}},\ 0.1)},\ 0,\ 1\right), \qquad \alpha_{\mathrm{can},b} = (1 - f_{\mathrm{sn,can}})\alpha_{\mathrm{can},b}^{(0)} + f_{\mathrm{sn,can}}\alpha_{\mathrm{sn},b}(1 - d_{\mathrm{frac}}\delta_{b,\mathrm{vis}})
\end{aligned} \tag{7.33a}
$$

表層 2 cm 積雪・海氷上の不純物負荷 $C_X$（$X\in\{\mathrm{BC}, \mathrm{dust}\}$、上限 BC $5\times 10^{-5}\ \mathrm{kg\ m^{-2}}$・ダスト $5\times 10^{-2}\ \mathrm{kg\ m^{-2}}$）は、新雪 $15.0\ \mathrm{kg\ m^{-2}}$ 埋没および 45 日流出・昇華による減衰率 $k_{\mathrm{bury}}$ の厳密指数積分で予報する：

$$
\begin{aligned}
k_{\mathrm{bury}} &= \frac{\max(P_{\mathrm{snow}},\ 0)}{15.0} + \frac{1}{45\ \mathrm{d}}, \\
C_X^{n+1} &= C_X^n e^{-k_{\mathrm{bury}}\Delta t} + F_{\mathrm{dep},X}\frac{1 - e^{-k_{\mathrm{bury}}\Delta t}}{k_{\mathrm{bury}}} \qquad (X\in\{\mathrm{BC},\ \mathrm{dust}\})
\end{aligned} \tag{7.33b}
$$

**CLM5 樹冠遮断・樹冠積雪・乾燥表層 (DSL) 土壌蒸発抵抗・3 源 $3\times 3$ Newton エネルギー収支**：液相樹冠遮断率 $f_{\mathrm{int}}$（$\alpha_{\mathrm{liq}} = 0.45$; Lawrence et al., 2020, Eq. 7.4）、最大貯水量 $W_{c,\max}$、上限付き湿潤葉面積割合 $f_{\mathrm{wet}} \le 0.25$（Lawrence et al., 2007, Eq. 5; CLM4.5 Eq. 7.3）、ゼロ面変位 $d_0$ 上方の参照高度 $z_{\mathrm{ref}} = z_1$（CLM5 Eq. 5.1）、および裸地土壌蒸発における Kelvin 間隙相対湿度 $h_{\mathrm{soil}}$ と乾燥表層 (DSL) 土壌蒸発抵抗 $r_{\mathrm{soil}}$（Swenson & Lawrence, 2014; CLM5 Eqs. 5.72–5.81）は次式で与えられる：

$$
\begin{aligned}
f_{\mathrm{int}} &= 0.45\,\tanh(L_{\mathrm{exp}}), \qquad W_{c,\max} = 0.10\,L_{\mathrm{exp}}, \qquad f_{\mathrm{wet}} = \operatorname{clamp}\!\left[\left(\frac{W_c}{W_{c,\max}}\right)^{2/3},\ 0,\ 0.25\right], \\
h_{\mathrm{soil}} &= \exp\!\left(\frac{\psi_0 g}{R_v T_{s,0}}\right), \qquad r_{\mathrm{soil}} = \frac{d_{\mathrm{sl}}}{D_{\mathrm{vap}}(T_{s,0})\,\tau_{\mathrm{soil}}}
\end{aligned} \tag{7.34}
$$

樹冠積雪貯留 $W_{\mathrm{sn,can}}$ は降雪を遮断保持し（上限 $W_{\mathrm{sn,cap}} = 4.0\,L_{\mathrm{exp}}\ [\mathrm{kg\ m^{-2}}]$; Niu & Yang, 2004）、$271.15\ \mathrm{K}$ 超で時定数 $\tau_{\mathrm{unl}} = 2\ \mathrm{d}$（以下では $14\ \mathrm{d}$）で林床積雪面へ落下放出する：

$$
W_{\mathrm{sn,mid}} = W_{\mathrm{sn,can}}^n + f_{\mathrm{int,sn}} P_{\mathrm{snow}}\Delta t, \qquad U_{\mathrm{sn}} = \max(W_{\mathrm{sn,mid}} - W_{\mathrm{sn,cap}}, 0) + \min(W_{\mathrm{sn,mid}}, W_{\mathrm{sn,cap}})\big(1 - e^{-\Delta t/\tau_{\mathrm{unl}}}\big) \tag{7.34b}
$$

式 (7.34) の Swenson & Lawrence (2014) 乾燥表層厚 $d_{\mathrm{sl}} \le 15\ \mathrm{mm}$、気相屈曲度 $\tau_{\mathrm{soil}}$、および水蒸気分子拡散係数 $D_{\mathrm{vap}}$ は次式で閉じる：

$$
\begin{aligned}
\theta_{\mathrm{init}} &= 0.80\,w_{\mathrm{sat}}, \qquad \theta_{\mathrm{air}} = w_{\mathrm{sat}}\left(\frac{|\psi_s|\times 10^3}{10^7}\right)^{1/b}, \qquad d_{\mathrm{sl}} = 0.015\operatorname{clamp}\!\left(\frac{\theta_{\mathrm{init}} - w_{\ell,0}}{\theta_{\mathrm{init}} - \theta_{\mathrm{air}}},\ 0,\ 1\right)\ [\mathrm{m}], \\
\phi_{\mathrm{air}} &= w_{\mathrm{sat}} - \theta_{\mathrm{air}}, \qquad \tau_{\mathrm{soil}} = \phi_{\mathrm{air}}^2\left(\frac{\phi_{\mathrm{air}}}{w_{\mathrm{sat}}}\right)^{3/b}, \qquad D_{\mathrm{vap}}(T_{s,0}) = 2.12\times 10^{-5}\left(\frac{T_{s,0}}{T_f}\right)^{1.75}\ [\mathrm{m^2\ s^{-1}}]
\end{aligned} \tag{7.34c}
$$

林冠下空力抵抗 $r_{d,\mathrm{uc}}$ および陽葉・陰葉境界層コンダクタンス $(g_{b,\mathrm{sun}}, g_{b,\mathrm{sh}})$ のもとで、陽葉温度 $T_{\mathrm{sun}}$・陰葉温度 $T_{\mathrm{sh}}$・地表面温度 $T_{\mathrm{gnd}}$ の 3 源エネルギー収支および林冠空気 $(T_{\mathrm{af}}, q_{\mathrm{af}})$・気孔コンダクタンス・創発的な樹冠バイオマス＋樹冠内気層熱容量 $C_{\mathrm{can}}(L_{\mathrm{exp}}, h_{\mathrm{exp}})$（Swenson et al., 2019; Bonan, 2019）を $3\times 3$ 余因子ヤコビアン陰的 Newton 法（`LAND_EB_ITERATIONS = 3`）で連成解法する：

$$
\begin{aligned}
C_{\mathrm{can}} &= 4200\,L_{\mathrm{exp}} + 5500\,h_{\mathrm{exp}}, \qquad c_i = \frac{f_i\,C_{\mathrm{can}}}{\Delta t} \quad (i \in \{\mathrm{sun}, \mathrm{sh}\}), \quad c_{\mathrm{gnd}} = 0, \\
R_{n,i} &- H_i(T_i, T_{\mathrm{af}}) - \lambda_i E_i(T_i, q_{\mathrm{af}}) - c_i(T_i - T_i^n) - \delta_{i,2} G_0(T_{\mathrm{gnd}}, T_{s,0}) = 0, \qquad i \in \{\mathrm{sun}, \mathrm{sh}, \mathrm{gnd}\}
\end{aligned} \tag{7.35}
$$

薄い最下層大気（$\Delta z_1 = 60\ \mathrm{m}$）と高樹冠の組み合わせで生じる $2\Delta t$ 顕熱数値振動を抑止するため、空力バルク輸送係数 $C_x$（$x \in \{h, m\}$）には $C^\infty$ 滑らかな 2 次 Kalnay–Kanamitsu (1988) 陰的最下層コンダクタンスリミッタ（`_implicit_coupled_transfer`, $\alpha_{\max} = 1.50$）を適用する：

$$
\alpha = \frac{C_x\,U_{\mathrm{eff}}\,\Delta t}{2\max(z_{\mathrm{ref,rel}},\ 5\ \mathrm{m})}, \qquad C_{x,\mathrm{eff}} = \frac{C_x}{\sqrt{1 + (\alpha / \alpha_{\max})^2}} \tag{7.35b}
$$

樹冠貯熱項 $S_{\mathrm{can}} = c_{\mathrm{sun}}(T_{\mathrm{sun}}^{n+1} - T_{\mathrm{sun}}^n) + c_{\mathrm{sh}}(T_{\mathrm{sh}}^{n+1} - T_{\mathrm{sh}}^n)$ を正味地表面エネルギー残差から差し引いて地中熱フラックス $G_{\mathrm{soil}} = \mathrm{SW}_{\mathrm{abs}} + \mathrm{LW}_\downarrow - \mathrm{LW}_\uparrow - \mathrm{SHF} - \mathrm{LHF} - Q_{\mathrm{melt}} - S_{\mathrm{can}}$ を構成する。水分供給上限により樹冠遮断蒸発（$E_{\mathrm{int}} < E_{\mathrm{int}}^+$）、根圏蒸散（$E_{\mathrm{tr}} < E_{\mathrm{tr}}^+$）、裸地蒸発（$E_{\mathrm{soil}} < E_{\mathrm{soil}}^+$）、または積雪昇華（$E_{\mathrm{sn}} < E_{\mathrm{sn}}^+$）が制限された際は、制限された潜熱不足分をすべて顕熱フラックス $\mathrm{SHF}$ へ保存還元するとともに、樹冠積雪昇華 $E_{\mathrm{sn,can}}$ による潜熱補償 $-L_{s0} E_{\mathrm{sn,can}}$ と遮断蒸発潜熱 $\lambda_{\mathrm{int}} \in \{L_{v0}, L_{s0}\}$ を厳密反映する：

$$
\Delta \mathrm{SHF} = \lambda_{\mathrm{int}}\big(E_{\mathrm{int}}^+ - E_{\mathrm{int}}\big) - L_{s0} E_{\mathrm{sn,can}} + L_{v0}\big(E_{\mathrm{tr}}^+ - E_{\mathrm{tr}} + E_{\mathrm{soil}}^+ - E_{\mathrm{soil}}\big) + L_{s0}\big(E_{\mathrm{sn}}^+ - E_{\mathrm{sn}}\big) \tag{7.35c}
$$

式 (7.35) を閉じる Raupach (1994) ゼロ面変位 $d$・運動量粗度長 $z_{0m}$・スカラー粗度長 $z_{0h}$・粗度サブレイヤ (RSL) 厚 $z_{\mathrm{RSL}}$・RSL 葉面境界層コンダクタンス $(g_{b,\mathrm{sun}}, g_{b,\mathrm{sh}})$・林冠下空力抵抗 $r_{d,\mathrm{uc}}$ および林冠内気層 $(T_{\mathrm{af}}, q_{\mathrm{af}})$ は次式で与えられる：

$$
\begin{aligned}
x_R &= \sqrt{7.5\,L_{\mathrm{exp}}}, \qquad d = h_{\mathrm{exp}}\!\left(1 - \frac{1 - e^{-x_R}}{x_R}\right), \qquad \frac{u_*}{U_h} = \min\!\left(\sqrt{0.003 + 0.15\,L_{\mathrm{exp}}},\ 0.30\right), \\
z_{0m} &= \max\!\left[h_{\mathrm{exp}}\frac{1 - e^{-x_R}}{x_R}\exp\!\left(-\frac{\kappa U_h}{u_*} + 0.193\right),\ z_{0,\mathrm{soil}}\right], \qquad z_{0h} = e^{-2} z_{0m}, \qquad z_{\mathrm{RSL}} = \max(2h_{\mathrm{exp}} - d,\ 0), \\
\beta_{\mathrm{RSL}} &= \operatorname{clamp}\!\left(\frac{u_*}{U_h},\ 0.12,\ 0.30\right), \qquad \alpha_{u/2} = \frac{1}{2}\operatorname{clamp}\!\left(\frac{0.20}{2\beta_{\mathrm{RSL}}^2},\ 0.30,\ 1.20\right), \qquad u_{\mathrm{top}} = \min\!\big(\max(u_*/\beta_{\mathrm{RSL}},\ 0.10),\ U_{\mathrm{eff}}\big), \\
g_{b,\mathrm{top}} &= 0.01\sqrt{\frac{u_{\mathrm{top}}}{0.04}}, \qquad g_{b,\mathrm{sun}} = g_{b,\mathrm{top}}\frac{1 - e^{-(k_{db}+\alpha_{u/2})L_{\mathrm{exp}}}}{k_{db} + \alpha_{u/2}}, \qquad g_{b,\mathrm{sh}} = g_{b,\mathrm{top}}\frac{1 - e^{-\alpha_{u/2} L_{\mathrm{exp}}}}{\alpha_{u/2}} - g_{b,\mathrm{sun}}, \\
r_{d,\mathrm{uc}} &= \left[\big((1 - f_v)c_{\mathrm{bare}} + f_v c_{\mathrm{dense}}\big)u_*\right]^{-1}, \qquad T_{\mathrm{af}} = \frac{g_a T_a + g_{h,0}T_{\mathrm{sun}} + g_{h,1}T_{\mathrm{sh}} + g_{h,2}T_{\mathrm{gnd}}}{g_a + g_{h,0} + g_{h,1} + g_{h,2}}, \\
q_{\mathrm{af}} &= \frac{g_a q_v + g_{w,0}q_{\mathrm{sat}}(T_{\mathrm{sun}}) + g_{w,1}q_{\mathrm{sat}}(T_{\mathrm{sh}}) + g_{w,2}h_{\mathrm{gnd}}q_{\mathrm{sat}}(T_{\mathrm{gnd}})}{g_a + g_{w,0} + g_{w,1} + g_{w,2}}
\end{aligned} \tag{7.35d}
$$

蒸散フラックス $E_{\mathrm{tr}}$ は通水生理上限 $E_{\mathrm{tr},\max}$ で抑えられる（$f_{\mathrm{veg}} = 1 - e^{-L_{\mathrm{exp}}}$）。積雪融解時は $T_{\mathrm{gnd}} \le 273.15\ \mathrm{K}$ にクランプして余剰熱を融雪潜熱へ振り分け、積雪水量 $S'_n$ が上限 $S_{\max} = 200\ \mathrm{kg\ m^{-2}}$ を超えた分を時定数 $\tau_{\mathrm{calve}} = 60\ \mathrm{d}$ の指数減衰で氷河流出（calving）$R_{\mathrm{glac}}$ として分離する（動的氷床有効時 `enable_dynamic_icesheet = true` の `SURF_ICESHEET` 上は氷床力学が担当）。沿岸河川水＋氷河流出 $R_{\mathrm{coast}}$ および融解潜熱冷却 $Q_{\mathrm{calve}} = L_{f0} R_{\mathrm{glac}}$ は `coastal_ocean_idx` 経由で海洋湿潤セル 3 重ボロノイリング（$a_{e,\mathrm{pl}} = 0.10\min(A_{c_0}, A_{c_1})$）へ保存拡散され、表層 $0\text{--}40\ \mathrm{m}$ 水柱へ鉛直配分される：

$$
\begin{aligned}
E_{\mathrm{tr},\max} &= \frac{1.05}{3600}\,\beta_{\mathrm{opt}}\big[0.60 + 0.35\operatorname{clamp}\!\big(-\ln\max(1 - f_{\mathrm{veg}}, 0.002),\ 0,\ 6.2\big)\big]\ [\mathrm{kg\ m^{-2}\ s^{-1}}], \\
R_{\mathrm{glac}} &= \frac{\max(S'_n - 200,\ 0)\big(1 - e^{-\Delta t / (60\ \mathrm{d})}\big)}{\Delta t}, \qquad Q_{\mathrm{calve},i} = \frac{1}{A_i}\sum_{j \to i} L_{f0} R_{\mathrm{glac},j} A_j, \\
F_{\mathrm{pl},e} &= 0.10\min(A_{c_0}, A_{c_1})(X_{c_0} - X_{c_1}) \quad (3\ \text{rings}), \qquad w_{\mathrm{riv},k} \propto \max\big(\min(z_{\mathrm{bot},k},\ 40\ \mathrm{m}) - z_{\mathrm{top},k},\ 0\big)
\end{aligned} \tag{7.35e}
$$

**動的根系深さ・泥炭有機質土壌・5 層陰的 Richards 土壌水文・帯水層・深部岩盤熱伝導**：鉛直 5 層（層厚 $0.05, 0.15, 0.40, 0.80, 1.60\ \mathrm{m}$）において、土壌有機炭素由来の有機質割合 $f_{\mathrm{org},k} = \operatorname{clamp}(C_{s,k}/(130\,\Delta z_k), 0, 0.85)$ により鉱物ローム（$w_{\mathrm{sat}} = 0.43, b = 5.39, K_{\mathrm{sat}} = 7.0\times 10^{-6}\ \mathrm{m\ s^{-1}}$）と泥炭特性（$w_{\mathrm{sat,org}} = 0.90, b_{\mathrm{org}} = 2.7, K_{\mathrm{sat,org}} = 10^{-4}\ \mathrm{m\ s^{-1}}$; Lawrence & Slater, 2008）を連続混成する。動的根系深さ $z_{\mathrm{root}}$、凍土透水阻害係数 $f_{\mathrm{ice}}$（Swenson et al., 2012; CLM5 Eq. 7.89）、上部 $0.60\ \mathrm{m}$ 土壌湿潤度 $S_{\mathrm{top3}}$ と帯水層水位に基づく飽和地表流出率 $f_{\mathrm{sat}}$、および根系マクロポアによる浸透能強化係数 $f_{\mathrm{macro}}$ を定める：

$$
\begin{aligned}
z_{\mathrm{root}} &= \operatorname{clamp}\!\left(\frac{S_R}{\rho_w(\theta_{\mathrm{fc}} - \theta_{\mathrm{wp}})},\ 0.15,\ 3.0\right)\ [\mathrm{m}], \qquad f_{\mathrm{ice}} = 10^{-6\,w_i/w_{\mathrm{sat},k}}, \\
S_{\mathrm{top3}} &= \frac{\sum_{k=0}^{2}\Delta z_k(w_{\ell,k}+w_{i,k})}{\sum_{k=0}^{2}\Delta z_k w_{\mathrm{sat},k}}, \qquad f_{\mathrm{sat}} = (1 - f_{\mathrm{ice},0}) + f_{\mathrm{ice},0}\!\left[0.70\,S_{\mathrm{top3}}^4 + 0.30\!\left(\frac{W_{\mathrm{aq}}}{W_{\mathrm{aq},\max}}\right)^2\right], \\
f_{\mathrm{macro}} &= \left[1 + 3.5\,\operatorname{clamp}\!\left(\frac{z_{\mathrm{root}} - 0.18}{1.8},\ 0,\ 1\right)\right]\big(1 + 0.60\,f_{\mathrm{org},0}\big), \qquad q_{\mathrm{infil,cap}} = \rho_w f_{\mathrm{ice},0} K_{\mathrm{sat},0} f_{\mathrm{macro}} \left(1 + \frac{\psi_s - \psi_0}{0.5\Delta z_0}\right)
\end{aligned} \tag{7.36}
$$

有機質泥炭の水理パラメータ連続混成および鉛直積分した根圏有効液相水分 $W_{\mathrm{avail}}$（層別根系重なり $\alpha_{\mathrm{root},k} = \operatorname{clamp}((z_{\mathrm{root}} - z_{\mathrm{top},k})/\Delta z_k, 0, 1)$, 永久萎凋点 $\theta_{\mathrm{wp},k} = w_{\mathrm{sat},k}(|\psi_s|/150)^{1/b_k}$）は次式に従う：

$$
\begin{aligned}
f_{\mathrm{org},k} &= \operatorname{clamp}\!\left(\frac{C_{s,k}}{130\,\Delta z_k},\ 0,\ 0.85\right), \qquad w_{\mathrm{sat},k} = (1 - f_{\mathrm{org},k})\,0.43 + 0.90\,f_{\mathrm{org},k}, \\
b_k &= (1 - f_{\mathrm{org},k})\,5.39 + 2.7\,f_{\mathrm{org},k}, \qquad K_{\mathrm{sat},k} = 7.0\times 10^{-6}\exp\!\left[f_{\mathrm{org},k}\ln\!\left(\frac{10^{-4}}{7.0\times 10^{-6}}\right)\right], \\
W_{\mathrm{avail}} &= \sum_{k=0}^{4}\rho_w\Delta z_k\alpha_{\mathrm{root},k}\max(w_{\ell,k} - \theta_{\mathrm{wp},k},\ 0)
\end{aligned} \tag{7.36b}
$$

線形化陰的三重対角 Richards 方程式は、粗鉛直格子における上流湿潤前線重み付け（下方浸透 $s_k > s_{k+1}$ 時に $s_{\mathrm{int},k} = 0.75\,s_k + 0.25\,s_{k+1}$）と根系選択流マクロポア浸透促進 $f_{\mathrm{macro},k}$（Beven & Germann, 1982; Fan et al., 2017）により熱帯暴雨が深層土壌を確実に涵養したうえで、下端重力排水（$q_{\mathrm{drain}} = K_{\mathrm{bot}}$）で有界不圧帯水層 $W_{\mathrm{aq}} \in [0, 5000]\ \mathrm{mm}$（Niu et al., 2007）を満たし、時定数 $\tau_{\mathrm{bf}} = 90\ \mathrm{d}$ の指数緩和で基底流出 $q_{\mathrm{sub}}$ を放出するとともに、第 4 層（$\Delta z_4 = 1.60\ \mathrm{m}$）の水分不足に対して凍土透過率 $f_{\mathrm{ice},4}$・深根重なり $\alpha_{\mathrm{root},4}$・時定数 $\tau_{\mathrm{cap}} = 15\ \mathrm{d}$ に応じた質量保存型の毛細管・深根吸水補給 $m_{\mathrm{cap}}$ を返す（Nepstad et al., 1994）：

$$
\begin{aligned}
s_{\mathrm{int},k} &= \begin{cases} 0.75\,s_k + 0.25\,s_{k+1}, & s_k > s_{k+1}, \\ 0.50\,(s_k + s_{k+1}), & \text{それ以外}, \end{cases} \qquad f_{\mathrm{macro},k} = 1 + 3.5\,\alpha_{\mathrm{root},k+1}\operatorname{clamp}\!\left(\frac{s_k - s_{\mathrm{fc},k}}{\max(1 - s_{\mathrm{fc},k},\ 0.05)},\ 0,\ 1\right), \\
\frac{\partial \theta_\ell}{\partial t} &= \frac{\partial}{\partial z}\left[f_{\mathrm{ice}} K_{\mathrm{sat},k} f_{\mathrm{macro},k}\, s_{\mathrm{int},k}^{2b_k+3}\left(\frac{\partial \psi(\theta_\ell)}{\partial z} + 1\right)\right] - S_{\mathrm{root}}, \qquad \psi(\theta_\ell) = \psi_s\left(\frac{\theta_\ell}{w_{\mathrm{sat},k}}\right)^{-b_k}, \\
W_{\mathrm{aq,mid}} &= W_{\mathrm{aq}}^n + q_{\mathrm{drain}}\Delta t, \qquad q_{\mathrm{sub}} = \frac{\max(W_{\mathrm{aq,mid}} - W_{\mathrm{aq},\max}, 0) + \min(W_{\mathrm{aq,mid}}, W_{\mathrm{aq},\max})(1 - e^{-f_{\mathrm{ice},4}\Delta t/\tau_{\mathrm{bf}}})}{\Delta t}, \\
W_{\mathrm{aq}}^* &= W_{\mathrm{aq,cap}} - B_{\mathrm{bf}}, \qquad x_{\mathrm{cap}} = f_{\mathrm{ice},4}(0.15 + 0.85\,\alpha_{\mathrm{root},4})\operatorname{clamp}\!\left(\frac{W_{\mathrm{aq}}^*}{400},\ 0,\ 1\right)\frac{\Delta t}{\tau_{\mathrm{cap}}}, \\
m_{\mathrm{cap}} &= \min\!\Big(\rho_w\Delta z_4\max\!\big(\min(\theta_{\mathrm{fc},4}, w_{\mathrm{max},4}) - \theta_{\ell,4}^*,\,0\big)(1 - e^{-x_{\mathrm{cap}}}),\ W_{\mathrm{aq}}^*\Big), \qquad W_{\mathrm{aq}}^{n+1} = W_{\mathrm{aq}}^* - m_{\mathrm{cap}}
\end{aligned} \tag{7.37}
$$

土壌熱伝導では SCALE-RM Sec. 8.7.1 および MATSIRO6 Ch. 10 に従い、泥炭混成熱容量 $C_{\mathrm{vol},k}$・断熱熱伝導率 $\kappa_{s,k}$ と $0^\circ\mathrm{C}$ 相変化（ゼロカーテン効果）を厳密保存積分したのち、第 4 層下端を厚さ $5\ \mathrm{m}$ の深部岩盤熱貯留層（$C_{\mathrm{deep}} = 1.0\times 10^7\ \mathrm{J\ m^{-2}\ K^{-1}}$, $\kappa_{\mathrm{deep}} = 2.5\ \mathrm{W\ m^{-1}\ K^{-1}}$）と陰的結合する：

$$
\begin{aligned}
C_{\mathrm{vol},k} &= (1 - f_{\mathrm{org},k})\,1.26\times 10^6 + f_{\mathrm{org},k}\,0.58\times 10^6 + c_\ell\rho_w w_{\ell,k} + c_i\rho_i w_{i,k}, \\
\kappa_{s,k} &= \big[(1 - f_{\mathrm{org},k})\,0.30 + f_{\mathrm{org},k}\,0.05\big]\left[1 + 5.5\tanh\!\left(\frac{w_{\ell,k} + w_{i,k}}{0.25}\right)\right] + 0.8\,w_{i,k}, \\
T_{\mathrm{deep}}^{n+1} &= T_{\mathrm{deep}}^n + \frac{\kappa_{\mathrm{bot}}\,\Delta t / \Delta z_{\mathrm{bot}}}{C_{\mathrm{deep}} + \kappa_{\mathrm{bot}}\,\Delta t / \Delta z_{\mathrm{bot}}}\big(T_{s,4}^{n+1} - T_{\mathrm{deep}}^n\big)
\end{aligned} \tag{7.38}
$$

陰的三重対角 Fourier 熱伝導ステップの前段において、$T_f$ 基準の層内部エネルギー $U_k$ から液相質量 $m_{w,k} = \rho_w w_{\ell,k}$ および氷相質量 $m_{i,k} = \rho_i w_{i,k}$（総質量 $m_{\mathrm{tot},k} = m_{w,k} + m_{i,k}$）の $0^\circ\mathrm{C}$ 相変化をエンタルピー厳密保存で更新する：

$$
\begin{aligned}
U_k^n &= C_{\mathrm{vol},k}(T_{s,k}^n - T_f) - L_{f0} m_{i,k}^n, \qquad U_k^* = U_k^n + \delta_{k,0}\frac{\Delta t}{\Delta z_0}G_{\mathrm{soil}}, \\
m_{i,k}^* &= \operatorname{clamp}\!\left(-\frac{U_k^*}{L_{f0}},\ 0,\ m_{\mathrm{tot},k}\right), \qquad m_{w,k}^* = m_{\mathrm{tot},k} - m_{i,k}^*, \qquad T_{s,k}^* = T_f + \frac{U_k^* + L_{f0} m_{i,k}^*}{C_{\mathrm{vol},k}^*}
\end{aligned} \tag{7.38b}
$$

### 7.7 MAML サブグリッド山岳微気候および動的湿地・湖沼 (`src/aoba/maml_land_subgrid.py`)

`enable_maml_subgrid_topo = true` 時、`Earth2014` 標高標準偏差 $\sigma_{\mathrm{topo}}$ から各親セル内 $N_{\mathrm{sub}} = N_y N_x$ 個の MAML タイルへ親セル平均ゼロの対称標高分位点 $\Delta z_m \in [-1800, 1800]\ \mathrm{m}$ と交互斜面方位による日射変調因子 $s_{\mathrm{sw},m}$ を与え、気温減率 $\Gamma_m = 6.5\ \mathrm{K\ km^{-1}}$ および静水圧測高で微気候ダウンスケーリングする（Fiddes & Gruber, 2014）：

$$
\begin{aligned}
T_{\mathrm{air},m} &= T_{\mathrm{air}} - \Gamma_m\Delta z_m, \qquad p_{\mathrm{sfc},m} = p_{\mathrm{sfc}}\exp\!\left(-\frac{g\Delta z_m}{R_d T_{\mathrm{air}}}\right), \\
s_{\mathrm{sw},m} &= 1 \pm 0.12\min\!\left(\frac{\sigma_{\mathrm{topo}}}{400},\ 1\right), \qquad \sum_{m=1}^{N_{\mathrm{sub}}}\Delta z_m = 0
\end{aligned} \tag{7.39}
$$

サブグリッド微気候ダウンスケーリングでは相対湿度を保存しつつ比湿 $q_{v,m}$ を標高別飽和水蒸気量へ変換し、急峻山岳斜面で静水圧 Exner 比を保つよう最下層大気モデル気圧 $p_{1,m}$ を同じ測高比でスケーリングし、直達短波放射を親セル平均保存で再規格化するとともに、規格化標高分位点 $q_m$ から谷底集水重み $w_{\mathrm{val},m}$ を定義する：

$$
\begin{aligned}
q_{v,m} &= \operatorname{clamp}\!\left(\frac{q_v}{q_{\mathrm{sat}}(T_{\mathrm{air}}, p_{\mathrm{sfc}})},\ 0,\ 1\right)q_{\mathrm{sat}}(T_{\mathrm{air},m}, p_{\mathrm{sfc},m}), \qquad p_{1,m} = p_1\frac{p_{\mathrm{sfc},m}}{p_{\mathrm{sfc}}}, \\
I_{\mathrm{dir},m} &= I_{\mathrm{dir}}\,s_{\mathrm{sw},m}\,\frac{\sum_{j=1}^{N_{\mathrm{sub}}} I_{\mathrm{dir},j}}{\sum_{j=1}^{N_{\mathrm{sub}}} I_{\mathrm{dir},j}\,s_{\mathrm{sw},j}}, \qquad w_{\mathrm{val},m} = \operatorname{clamp}(1 - 0.55\,q_m,\ 0.4,\ 1.8)
\end{aligned} \tag{7.39b}
$$

`enable_maml_wetlands_lakes = true` 時、TOPMODEL 原理（Beven & Kirkby, 1979）に基づく地形平坦度 $f_{\mathrm{flat}}$、表層土壌飽和超過項、谷底重み $w_{\mathrm{val}}$、融解因子 $f_{\mathrm{thaw}}$、河川氾濫項 $f_{\mathrm{flood}}$ および農地除外因子 $(1 - f_{\mathrm{crop},m})$ から目標冠水率 $f_{\mathrm{wet,tgt}}$ を算出し、時定数 $\tau_{\mathrm{wet}} = 10\ \mathrm{d}$ の指数緩和で動的湿地率 $f_{\mathrm{wet}} \in [0, 0.85]$ を更新する：

$$
\begin{aligned}
f_{\mathrm{flat}} &= \left(1 + \frac{\sigma_{\mathrm{topo}}}{80}\right)^{-1}, \qquad f_{\mathrm{flood}} = 0.35\,\frac{Q_{\mathrm{riv}}}{Q_{\mathrm{riv}} + 4000}, \\
f_{\mathrm{thaw}} &= \operatorname{clamp}\!\left(\frac{T_{s,0} - 270.15}{5.0},\ 0.15,\ 1.0\right), \\
f_{\mathrm{wet,tgt}} &= \operatorname{clamp}\!\left(f_{\mathrm{flat}}\,w_{\mathrm{val}}\,f_{\mathrm{thaw}}\,(1 - f_{\mathrm{crop},m})\left(\left[\frac{\max(s_0 - 0.58,\ 0)}{0.42}\right]^{1.6} + f_{\mathrm{flood}}\right),\ 0,\ 0.85\right)
\end{aligned} \tag{7.40}
$$

冠水した陸域湿地タイルにおいて表面蒸発が正（$E > 0$）の場合、開水面蒸発促進 $\Delta E_{\mathrm{wet}}$ が表面蒸発量と潜熱フラックスを増加させ、対応する水量および気化潜熱を第 0 土壌層（$w_{\ell,0}, W_{\mathrm{root}}, T_{s,0}$）から保存差し引きする：

$$
\begin{aligned}
\Delta E_{\mathrm{wet}} &= \min\!\left(0.35\,f_{\mathrm{wet}}\max(E, 0),\ \frac{\rho_w\Delta z_0}{\Delta t}\max(w_{\ell,0} - 0.02,\ 0)\right), \\
E' &= E + \Delta E_{\mathrm{wet}}, \qquad \mathrm{LHF}' = \mathrm{LHF} + L_{v0}\Delta E_{\mathrm{wet}}, \qquad \Delta T_{s,0} = -\frac{L_{v0}\Delta E_{\mathrm{wet}}\Delta t}{C_{\mathrm{vol},0}\Delta z_0}
\end{aligned} \tag{7.40b}
$$

### 7.8 陸域炭素–窒素循環・5 層永久凍土 C/N・MAML SPITFIRE 山火事 (`src/aoba/land_carbon.py`)

炭素 6 プール（葉 $C_l$・木部 $C_w$・細根 $C_r$・速分解リター $C_{lf}$・遅分解リター $C_{ls}$・5 層土壌有機炭素 $C_{s,0..4}$、LULCC 有効時は木材製品 $C_{\mathrm{wp}}$ を含む）および窒素 7 プール（各有機プール $N_l, N_w, N_r, N_{lf}, N_{ls}, N_{s,0..4}$ に加え土壌無機窒素 $N_{\min}$）を Neumaier/Kahan 補償加算で保存積分する。Priority-Flood 河川炭素輸送と海洋生物地球化学の結合時（$f_{\mathrm{fluv}} = 0.02$）には従属栄養呼吸 $R_h$ を大気 CO<sub>2</sub> 放出 $R_{h,\mathrm{atm}} = (1 - f_{\mathrm{fluv}})R_h$ と河川溶存・懸濁流出 $F_{C,\mathrm{riv}} = f_{\mathrm{fluv}} R_h$ に分配し（非結合時は $f_{\mathrm{fluv}} = 0$）、LULCC 伐採・製品崩壊・収穫炭素フラックス $F_{\mathrm{LULCC,C}}$ および合成肥料・人為起源窒素沈着 $(F_{\mathrm{fert}} + D_{N,\mathrm{anthro}})$ を含めて全球収支を閉じる：

$$
\begin{aligned}
R_{h,\mathrm{atm}} &= (1 - f_{\mathrm{fluv}})R_h, \qquad F_{C,\mathrm{riv}} = f_{\mathrm{fluv}} R_h, \qquad \mathrm{NBP}_{\mathrm{atm}} = \mathrm{GPP} - R_{a,\mathrm{eff}} - R_{h,\mathrm{atm}} - F_{\mathrm{fire,C}} - F_{\mathrm{LULCC,C}}, \\
\frac{dC_{\mathrm{tot}}}{dt} &= \mathrm{NBP}_{\mathrm{atm}} - F_{C,\mathrm{riv}} = \mathrm{GPP} - R_{a,\mathrm{eff}} - R_h - F_{\mathrm{fire,C}} - F_{\mathrm{LULCC,C}}, \\
\frac{dN_{\mathrm{tot}}}{dt} &= F_{\mathrm{dep}} + D_{N,\mathrm{anthro}} + F_{\mathrm{fert}} + F_{\mathrm{BNF}} - F_{\mathrm{leach}} - F_{\mathrm{denit}} - F_{\mathrm{fire,N}}
\end{aligned} \tag{7.41}
$$

1. **独立栄養呼吸および機能均衡動的炭素配分**：活性辺材バイオマス（$C_{\mathrm{sap}} = \min[C_w,\ (0.045\,L_{\mathrm{eff}} + 0.015)\max(h_c,\ 0.5)]$, $r_{\mathrm{sap}} = 0.022\ \mathrm{yr^{-1}}$）・細根（$0.14\ \mathrm{yr^{-1}}$）の $Q_{10}=2.0$ 維持呼吸と葉暗呼吸 $R_{\mathrm{leaf}}$ の和に対し正の余剰へ成長呼吸 $20\%$（Clark et al., 2011）を加える。新成長炭素の配分では木部形成温度ゲート付き基本木部配分 $f_{w0}$・アロメトリー自己間引き上限（$1.12 \times 0.16$、45 日時定数で難分解木質リターへ移送）に加え、窒素制限時（$\phi_N < 1$）に細根配分を自律増加させる機能均衡則（Stocker & Prentice, 2024）を適用する：

$$
\begin{aligned}
f_{w0} &= f_{\mathrm{xylo}}(T_{s,0})\left(0.08 + 0.30\,\frac{h_c}{h_c + 3.5}\right), \qquad f_{\mathrm{xylo}}(T_{s,0}) = \sigma\!\left(\frac{T_{s,0} - 278.15}{2.0}\right), \\
C_{\mathrm{sap}} &= \min\!\big[C_w,\ (0.045\,L_{\mathrm{eff}} + 0.015)\max(h_c,\ 0.5)\big], \qquad C_{w,\mathrm{cap}} = (1.12 \times 0.16)\,\frac{h_c}{h_c + 1.5}\,h_c^{1.30}, \\
f_{\mathrm{root}} &= \operatorname{clamp}\!\big(0.45(1 - f_{w0}) + 0.35(1 - \phi_N) + 0.24(1 - f_{\mathrm{moist,root}}),\ 0.15,\ 0.72\big)
\end{aligned} \tag{7.42}
$$

木部・葉配分率 $(f_{\mathrm{wood}}, f_{\mathrm{leaf}})$ の閉合、根圏乾燥ストレスに応じた木部枯死時定数 $\tau_{w,\mathrm{eff}}$、および窒素吸収後の器官生理 C:N 上限（葉 $75$・細根 $80$・木部 $375$）を超過する余剰炭素の呼吸オーバーフロー $R_{a,\mathrm{eff}}$ への還流は次式で表される：

$$
\begin{aligned}
f_{\mathrm{wood}} &= (1 - f_{\mathrm{root}})\,\frac{f_{w0}}{\max(1 - 0.45(1 - f_{w0}),\ 0.10)}, \qquad f_{\mathrm{leaf}} = 1 - f_{\mathrm{root}} - f_{\mathrm{wood}}, \\
\tau_{w,\mathrm{eff}} &= 40\,(0.55 + 0.45\,f_{\mathrm{moist,root}})\ [\mathrm{yr}], \qquad \tau_{\mathrm{leaf,eff}} = \tau_{\mathrm{leaf},0}\big[1 + 0.80(1 - \phi_N)\big], \\
\Delta C_{\mathrm{ovf},k} &= \max\!\big(f_k\,\mathrm{NPP}_+\Delta t - \max(\mathrm{CN}_{\max,k}(N_k + \Delta N_k) - C_k,\ 0),\ 0\big) \quad (k\in\{l, r, w\}), \qquad R_{a,\mathrm{eff}}' = R_{a,\mathrm{eff}} + \frac{1}{\Delta t}\sum_{k\in\{l,r,w\}}\Delta C_{\mathrm{ovf},k}
\end{aligned} \tag{7.42b}
$$

2. **Stocker & Prentice (2024) 最適葉窒素需要・土壌溶質輸送窒素吸収・FUN/Houlton 生物的窒素固定 (BNF)**：Dong et al. (2022) に従い、単位葉面積当たり順化酵素活性 $v_{c25,\mathrm{leaf}} = \operatorname{clamp}(V_{c\max 25,\mathrm{tot}} / \max(L, 0.25),\ 5,\ 200)$ および創発葉面積重 $\mathrm{LMA}$ から最適葉窒素量 $N_{\mathrm{area,opt}}$ と最適葉 C:N 比 $\mathrm{CN}_{l,\mathrm{opt}} = \operatorname{clamp}(\mathrm{LMA}/N_{\mathrm{area,opt}}, 15, 65)$ を決定する（目標細根 $45$・木部 $250$・腐植土壌 $15$）。枯死回転時の内部再転流（葉 $50\%$・細根 $25\%$）を差し引いた正味窒素需要に対し、土壌無機窒素 $N_{\min}$ からの吸収を蒸散質量流 $u_{\mathrm{mass}}$ と細根拡散吸収 $u_{\mathrm{diff}}$ で評価する：

$$
\begin{aligned}
\mathrm{LMA} &= 0.045 + 0.055\,f_{\mathrm{evg}} + 0.025\,f_{\mathrm{cold}} + 0.035(1 - \phi_N) + 0.018\,f_{\mathrm{C4}}(1 - f_{\mathrm{moist,root}})\ [\mathrm{kg\ C\ m^{-2}}], \\
v_{c25,\mathrm{leaf}} &= \operatorname{clamp}\!\left(\frac{V_{c\max 25,\mathrm{tot}}}{\max(L,\ 0.25)},\ 5,\ 200\right), \qquad N_{\mathrm{area,opt}} = 1.76\times 10^{-5}\,v_{c25,\mathrm{leaf}} + 0.016\,\mathrm{LMA}, \\
u_{\mathrm{mass}} &= \Big[1 - \exp\!\left(-\frac{E_{\mathrm{tr}}\Delta t}{W_{\mathrm{root,col}}}\right)\Big]N_{\min}, \\
k_{\mathrm{diff}} &= 180.0\,f_{\mathrm{moist}}\,f_{\mathrm{freeze}}\,\frac{C_r}{C_r + 0.25}, \qquad u_{\mathrm{diff}} = \big(1 - e^{-k_{\mathrm{diff}}\Delta t_{\mathrm{yr}}}\big)(N_{\min} - u_{\mathrm{mass}})
\end{aligned} \tag{7.43}
$$

総窒素需要 $D_{N,\mathrm{gross}}$ は日中の新成長需要 $D_{N,\mathrm{new}}$ と時定数 $\tau_{\mathrm{def}} = 60\ \mathrm{d}$ で 24 時間連続的に行われる器官化学量論不足補填需要の和であり、再転流を差し引いた残余に対して土壌窒素吸収 $u_{\mathrm{soil}}$ を求める：

$$
\begin{aligned}
f_{\mathrm{upt}} &= 1 - e^{-\Delta t / (60\ \mathrm{d})}, \\
w_{N,l} &= \mathrm{NPP}_+\frac{f_{\mathrm{leaf}}}{\mathrm{CN}_{l,\mathrm{opt}}} + f_{\mathrm{upt}}\max\!\left(\frac{C_l}{\mathrm{CN}_{l,\mathrm{opt}}} - N_l,\ 0\right), \qquad w_{N,r} = \mathrm{NPP}_+\frac{f_{\mathrm{root}}}{45} + f_{\mathrm{upt}}\max\!\left(\frac{C_r}{45} - N_r,\ 0\right), \\
w_{N,w} &= \mathrm{NPP}_+\frac{f_{\mathrm{wood}}}{250} + f_{\mathrm{upt}}\max\!\left(\frac{C_w}{250} - N_w,\ 0\right), \qquad D_{N,\mathrm{gross}} = w_{N,l} + w_{N,r} + w_{N,w}, \\
D_{N,\mathrm{new}} &= \mathrm{NPP}_+\!\left(\frac{f_{\mathrm{leaf}}}{\mathrm{CN}_{l,\mathrm{opt}}} + \frac{f_{\mathrm{root}}}{45} + \frac{f_{\mathrm{wood}}}{250}\right), \qquad u_{\mathrm{soil}} = \min\!\big(\max(D_{N,\mathrm{gross}} - N_{\mathrm{retrans}}, 0),\ u_{\mathrm{mass}} + u_{\mathrm{diff}}\big)
\end{aligned} \tag{7.43b}
$$

不足需要には土壌利用可能無機態窒素による半飽和抑制（$K_{\mathrm{BNF}} = 0.005\ \mathrm{kg\ N\ m^{-2}}$）のもとで正 NPP の最大 $8.5\%$ を投資し、Houlton et al. (2008) および Fisher et al. (2010, FUN Eq. 6) の土壌温度依存共生 BNF 炭素コスト $\mathrm{cost}_{\mathrm{BNF}}(T_{s,0})$（基準定数 $10.0$、最小コスト下限 $6.2\ \mathrm{kg\ C / kg\ N}$、低温域では急増；消費炭素は $R_{a,\mathrm{eff}}$ に加算）を用いる。瞬間窒素充足度 $\phi_N^{\mathrm{inst}}$ および 15 日 EMA $\phi_N$ は、日中の積極成長時間帯（$\mathrm{pos\_in} = \max(\mathrm{NPP}\cdot\Delta t, 0) > 10^{-8}\ \mathrm{kg\ C\ m^{-2}}$ かつ $D_{N,\mathrm{new}} > 10^{-12}\ \mathrm{kg\ N\ m^{-2}}$）のみ更新し、夜間および冬季休眠時は $\phi_N$ を凍結保持する：

$$
\begin{aligned}
\mathrm{cost}_{\mathrm{BNF}}(T_C) &= \max\!\left(6.2,\ 10.0\,\exp\!\left(-\left[-3.62 + 0.27\,T_C\left(1 - \frac{T_C}{50.30}\right)\right]\right)\right), \\
C_{\mathrm{BNF,cap}} &= \frac{0.085\,\mathrm{pos\_in}}{1 + N_{\min,\mathrm{avail}} / 0.005}, \qquad \mathrm{BNF}_{\mathrm{sym}} = \min\!\big(D_{N,\mathrm{rem}},\ C_{\mathrm{BNF,cap}} / \mathrm{cost}_{\mathrm{BNF}}(T_C)\big), \\
\phi_{\mathrm{CN}} &= \operatorname{clamp}\!\left(\frac{\mathrm{CN}_{l,\mathrm{opt}}}{\max(C_l / N_l,\ 15.0)},\ 0.20,\ 1.0\right), \qquad \phi_N^{\mathrm{inst}} = \operatorname{clamp}\!\left(0.70\operatorname{clamp}\!\left(\frac{N_{\mathrm{retrans}} + u_{\mathrm{soil}} + \mathrm{BNF}_{\mathrm{sym}}}{D_{N,\mathrm{new}}},\ 0,\ 1\right) + 0.30\,\phi_{\mathrm{CN}},\ 0.15,\ 1.0\right), \\
\phi_N^{n+1} &= \begin{cases} (1 - \alpha_\phi)\phi_N^n + \alpha_\phi\phi_N^{\mathrm{inst}}, & \mathrm{pos\_in} > 10^{-8}\ \mathrm{kg\ C\ m^{-2}}\ \text{かつ}\ D_{N,\mathrm{new}} > 10^{-12}\ \mathrm{kg\ N\ m^{-2}}, \\ \phi_N^n, & \text{それ以外} \end{cases}
\end{aligned} \tag{7.44}
$$

15 日 EMA 平滑化した窒素充足度 $\phi_N$ は日次順化光合成・呼吸能力 $(V_{c\max 25}, J_{\max 25}, V_{p\max 25}, R_{d 25})$ を $0.48 + 0.52\operatorname{clamp}(\phi_N, 0.15, 1.0)$ でスケーリングし（式 7.11b）、式 (7.29)・(7.31)・(7.42) へ双方向結合する。春期展葉や雨季回復により $C_l < \mathrm{LMA}_{\mathrm{eff}}\,L$（$\mathrm{LMA}_{\mathrm{eff}} = 0.045 + 0.055\,f_{\mathrm{evg}}$）となるときは、細根貯蔵非構造性炭素・窒素から日率上限 $0.045(1 - e^{-\Delta t / 1\ \mathrm{d}})C_r$ の範囲で葉へ保存移送（$C_r \to C_l$, $N_r \to N_l$）を行う。逆に秋期の落葉や乾燥落葉により $C_l' > 1.10\,\mathrm{LMA}_{\mathrm{eff}}\,L$ となった場合は、余剰の葉炭素を時定数 $\tau_{\mathrm{shed}} = 15\ \mathrm{d}$ で速分解リター $C_{lf}$ へ落葉移行し（葉窒素は再転流率 $f_{\mathrm{ret},l} = 0.50$ を $N_r$ へ回収し残余を $N_{lf}$ へ移行）、木部支持樹高（$0.024\,f_{\mathrm{crown},h}$）および葉炭素による $L$ の下向き上限拘束には実生定着下限 $\min(L, 0.22)$ を設ける：

$$
\begin{aligned}
\Delta C_{\mathrm{flush}} &= \min\!\Big[\big(1 - e^{-\Delta t / \tau_{\mathrm{shed}}}\big)\max\!\big(\mathrm{LMA}_{\mathrm{eff}}\,L - C_l,\ 0\big),\ 0.045\big(1 - e^{-\Delta t / 1\ \mathrm{d}}\big)C_r\Big], \\
\Delta N_{\mathrm{flush}} &= \min\!\left(\frac{\Delta C_{\mathrm{flush}}}{30.0},\ 0.50\,N_r\right), \qquad C_l' = C_l + \Delta C_{\mathrm{flush}}, \\
\Delta C_{\mathrm{shed}} &= \big(1 - e^{-\Delta t / \tau_{\mathrm{shed}}}\big)\max\!\big(C_l' - 1.10\,\mathrm{LMA}_{\mathrm{eff}}\,L,\ 0\big), \qquad f_{\mathrm{crown},h} = \frac{h_c}{h_c + 1.5}, \qquad C_{w,\mathrm{cap}} = 1.12\times 0.16\,f_{\mathrm{crown},h}\,h_c^{1.30}, \\
\Delta C_{w,\mathrm{die}} &= \big(1 - e^{-\Delta t / 45\ \mathrm{d}}\big)\max\!\big(C_w - C_{w,\mathrm{cap}},\ 0\big), \qquad h_{\mathrm{tgt}} = \min\!\left(h_c,\ h_{\mathrm{herb}}(L) + \left[\frac{C_w - \Delta C_{w,\mathrm{die}}}{0.024\,f_{\mathrm{crown},h}}\right]^{1/1.30}\right), \\
\Delta N_{\mathrm{shed}} &= \frac{\Delta C_{\mathrm{shed}}}{C_l'}N_l', \qquad C_l'' = C_l' - \Delta C_{\mathrm{shed}}, \qquad L_{\mathrm{tgt}} = \min\!\left(L,\ \max\!\left[\operatorname{clamp}\!\left(\frac{C_l''}{\mathrm{LMA}_{\mathrm{eff}}},\ 0,\ 8\right),\ \min(L,\ 0.22)\right]\right)
\end{aligned} \tag{7.44b}
$$

細根枯渇時（$C_r < 8\times 10^{-3}\ \mathrm{kg\ C\ m^{-2}}$）かつ $L > 10^{-3}$ の先駆実生段階では、速分解リター $C_{lf}$（$C_{lf} > 2\times 10^{-3}$ 時）または第 0 層表土 $C_{s,0}$（それ以外で $C_{s,0} > 2\times 10^{-3}$ 時）から保存的発芽フラッシュ $\Delta C_{\mathrm{germ}}$ と比例窒素 $\Delta N_{\mathrm{germ}}$ を抽出し、$50\%/50\%$ で葉 $(C_l, N_l)$ と細根 $(C_r, N_r)$ へ配分する：

$$
\begin{aligned}
\Delta C_{lf,\mathrm{germ}} &= \mathbb{I}_{C_r < 8\times 10^{-3}}\mathbb{I}_{L > 10^{-3}}\mathbb{I}_{C_{lf} > 2\times 10^{-3}}\min(10^{-3},\ 0.25\,C_{lf}), \\
\Delta C_{s0,\mathrm{germ}} &= \mathbb{I}_{C_r < 8\times 10^{-3}}\mathbb{I}_{L > 10^{-3}}\mathbb{I}_{C_{lf} \le 2\times 10^{-3}}\mathbb{I}_{C_{s,0} > 2\times 10^{-3}}\min(10^{-3},\ 0.25\,C_{s,0}), \\
\Delta C_{\mathrm{germ}} &= \Delta C_{lf,\mathrm{germ}} + \Delta C_{s0,\mathrm{germ}}, \qquad \Delta N_{\mathrm{germ}} = \frac{\Delta C_{lf,\mathrm{germ}}}{C_{lf}}N_{lf} + \frac{\Delta C_{s0,\mathrm{germ}}}{C_{s,0}}N_{s,0}
\end{aligned} \tag{7.44c}
$$

3. **5 層永久凍土土壌 C/N 分解および凍土撹乱（Koven et al., 2013）**：土壌 5 層（$0.05\text{--}1.60\ \mathrm{m}$）は腐植化リター入力（第 0 層 $70\%$・第 1 層 $30\%$；腐植化率 $0.14$ 速分解・$0.18$ 遅分解）を受け、深さ減衰因子 $\exp(-z_{\mathrm{mid},k}/0.50\ \mathrm{m})$・$Q_{10}=2.0$ 温度応答（基準 $\tau_{s,0} = 35\ \mathrm{yr}$）・水分正弦応答 $f_{\mathrm{moist},k}$・凍結時 $0.05$ への永久凍土抑制のもとで指数分解し、鉛直保存凍土撹乱（拡散係数 $D_{\mathrm{cryo}} = 5.0\times 10^{-4}\ \mathrm{m^2\ yr^{-1}}$、隣接層間移送は現存量の $25\%$ 上限）で炭素・窒素を同時更新する：

$$
\begin{aligned}
f_{\mathrm{moist},k} &= \operatorname{clamp}\!\big(0.15 + 0.85\sin(\pi\operatorname{clamp}(s_k, 0, 0.95)),\ 0.10,\ 1.0\big), \qquad f_{\mathrm{frz},k} = 1 - 0.95\,\frac{w_{i,k}}{w_{\ell,k} + w_{i,k}}, \\
E_{\mathrm{soil},k} &= 2^{(T_{s,k} - 298.15)/10}\,f_{\mathrm{moist},k}\,f_{\mathrm{frz},k}, \qquad k_{\mathrm{dec},k} = -\operatorname{expm1}\!\left(-\frac{\Delta t_{\mathrm{yr}}}{35\ \mathrm{yr}}\,e^{-z_{\mathrm{mid},k}/0.50\ \mathrm{m}}\,E_{\mathrm{soil},k}\right), \\
F_{\mathrm{cryo},k+\frac{1}{2}} &= \operatorname{clamp}\!\left(-D_{\mathrm{cryo}}\Delta t_{\mathrm{yr}}\frac{(X_{s,k+1}/\Delta z_{k+1}) - (X_{s,k}/\Delta z_k)}{\frac{1}{2}(\Delta z_k + \Delta z_{k+1})},\ -0.25\min(X_{s,k}, X_{s,k+1}),\ 0.25\min(X_{s,k}, X_{s,k+1})\right)
\end{aligned} \tag{7.44d}
$$

非共生自由生活 BNF（$25^\circ\mathrm{C}$ 最大 $4.5\times 10^{-4}\ \mathrm{kg\ N\ m^{-2}\ yr^{-1}}$）、リター無機化・不動化（目標 $\mathrm{CN}_{\mathrm{soil}} = 15$）、湿潤溶脱（$s_0 > 0.35$ で $0.22\ \mathrm{yr^{-1}}$）、および嫌気脱窒（$s_0 > 0.65$ で $0.28\ \mathrm{yr^{-1}}$）が $N_{\min}$ 収支を閉じる：

$$
\begin{aligned}
\mathrm{BNF}_{\mathrm{asym}} &= 4.5\times 10^{-4}\,\Delta t_{\mathrm{yr}}\,\min\!\left(\frac{10.0}{\mathrm{cost}_{\mathrm{BNF}}(T_C)},\ 1.0\right)f_{\mathrm{moist},0} f_{\mathrm{frz},0}, \\
N_{\mathrm{immob}} &= \min\!\left(\max\!\left(\frac{C_{\mathrm{humif}}}{15} - N_{\mathrm{lit,rel}},\ 0\right),\ 0.5\,N_{\min,\mathrm{post}}\right), \qquad N_{\min,\mathrm{lit}} = N_{\mathrm{lit,rel}} - \min\!\left(\frac{C_{\mathrm{humif}}}{15},\ N_{\mathrm{lit,rel}} + N_{\mathrm{immob}}\right), \\
k_{\mathrm{leach}} &= 0.22\,\operatorname{clamp}\!\left(\frac{s_0 - 0.35}{0.65},\ 0,\ 1\right)f_{\mathrm{frz},0}, \qquad k_{\mathrm{denit}} = 0.28\,\operatorname{clamp}\!\left(\frac{s_0 - 0.65}{0.35},\ 0,\ 1\right)2^{(T_{s,0}-298.15)/10} f_{\mathrm{frz},0}
\end{aligned} \tag{7.44e}
$$

4. **プロセスベース MAML SPITFIRE 山火事（Thonicke et al., 2010; Pfeiffer et al., 2013; Rothermel, 1972; Byram, 1959; Van Wagner, 1973）**：Nesterov 乾燥指数 $\mathrm{DI}$ から火災危険指数 $\mathrm{FDI}$ を求め、地表燃料層を 1 時間細粒リター＋乾季枯化 $\mathrm{C}_4$ 草本燃料（$c_{1\mathrm{h}} = c_{\mathrm{lit,fast}} + f_{\mathrm{cure}} f_{\mathrm{C4}} c_{\mathrm{leaf}}$, $f_{\mathrm{cure}} = \operatorname{clamp}(0.25 + 0.75\,\mathrm{FDI},\ 0.25,\ 1.0)$）と 100 時間粗粒木質リター（$c_{100\mathrm{h}} = c_{\mathrm{lit,slow}}$）へ分離し、農地火管理・消火抑制係数 $f_{\mathrm{supp}} = 1 - 0.80\,f_{\mathrm{crop}}$ を適用して前進延焼速度 $R_f$、焼失面積 $A_{\mathrm{fire}}$、Byram 火線強度 $I_B$（自己消火閾値 $50\ \mathrm{kW\ m^{-1}}$）、Van Wagner 焦げ高さ $\mathrm{SH}$、および樹高依存樹皮厚 $d_{\mathrm{bark}}$ を評価する：

$$
\begin{aligned}
\mathrm{FDI} &= 1 - \exp(-3\times 10^{-4}\,\mathrm{DI}), \qquad f_{\mathrm{supp}} = 1 - 0.80\,f_{\mathrm{crop}}, \qquad R_f = f_{\mathrm{supp}}\,\operatorname{clamp}\!\big(R_{\mathrm{base}}\,\eta_M\,(1 + \phi_w + \phi_s)\,f_{\mathrm{fuel}},\ 0,\ 60\big), \\
A_{\mathrm{fire}} &= \frac{\pi}{4 L_B}\big[(R_f + R_b)\,t_{\mathrm{fire}}\big]^2, \qquad F_c = 2.0\big(0.80\,c_{1\mathrm{h}} + 0.35\,\eta_{M,100\mathrm{h}}\,c_{100\mathrm{h}}\big), \\
I_B &= 18000\,F_c\,\frac{R_f}{60}\ [\mathrm{kW\ m^{-1}}], \qquad \mathrm{SH} = 0.11\,I_B^{2/3}\ [\mathrm{m}], \qquad d_{\mathrm{bark}} = 0.8 + 1.8\left(\frac{h_c}{10}\right)^{0.6}\ [\mathrm{cm}]
\end{aligned} \tag{7.45}
$$

時間刻み不変な連続指数降雨減衰を含む Nesterov 乾燥指数 $\mathrm{DI}$、Rothermel 3 次燃料水分減衰 $(\eta_M, \eta_{M,100\mathrm{h}})$、樹冠減速風速 $u_{\mathrm{fwd}}$、風速楕円長短軸比 $L_B$、自然火災継続時間 $t_{\mathrm{fire}}$、および樹冠焼損・形成層熱死の複合枯死率 $p_{\mathrm{mort}}$ は次式で与えられる：

$$
\begin{aligned}
\mathrm{DI}^{n+1} &= \mathbb{I}_{f_{\mathrm{snow}} \le 0.20}\,\operatorname{clamp}\!\left(\mathrm{DI}^n e^{-P_{\mathrm{step}}/1.5} + \mathbb{I}_{P_{\mathrm{day}} \le 3.0}\max(T_C, 0)\operatorname{clamp}\!\left(\frac{D}{160}, 0, 35\right)\frac{\Delta t}{86400},\ 0,\ 5000\right), \\
s_{\mathrm{sub}} &= 0.40\,s_1 + 0.35\,s_2 + 0.25\,s_3, \qquad f_{\mathrm{can,hum}} = \operatorname{clamp}(f_{\mathrm{evg}}, 0, 1)\big(1 - \operatorname{clamp}(f_{\mathrm{C4}}, 0, 1)\big)\operatorname{clamp}\!\left(\frac{h_c - 9}{9},\ 0,\ 1\right), \\
s_{\mathrm{eff,1h}} &= \operatorname{clamp}(0.30\,s_0 + 0.55\,s_{\mathrm{sub}}\,f_{\mathrm{can,hum}},\ 0,\ 0.95), \qquad s_{\mathrm{eff,100h}} = \operatorname{clamp}(0.55\,s_0 + 0.40\,s_{\mathrm{sub}}\,f_{\mathrm{can,hum}},\ 0,\ 0.95), \\
r_{M,1\mathrm{h}} &= \operatorname{clamp}\!\big(1 - \mathrm{FDI}(1 - s_{\mathrm{eff,1h}}),\ 0.04,\ 1\big), \qquad r_{M,100\mathrm{h}} = \operatorname{clamp}\!\big(1 - 0.72\,\mathrm{FDI}(1 - s_{\mathrm{eff,100h}}),\ 0.08,\ 1\big), \\
\eta_M(r_M) &= \operatorname{clamp}\!\big(1 - 2.59 r_M + 5.11 r_M^2 - 3.52 r_M^3,\ 0,\ 1\big), \qquad u_{\mathrm{fwd}} = u_{10}\big[1 - 0.45\tanh(h_c / 8)\big], \\
L_B &= 1 + 8.729\big(1 - e^{-0.03 u_{\mathrm{fwd}}}\big)^{2.155}, \qquad t_{\mathrm{fire}} = \frac{720}{1 + 240\,e^{-11.06\,\mathrm{FDI}}}\ [\mathrm{min}], \\
f_{ck} &= \operatorname{clamp}\!\left(\frac{\mathrm{SH} - 0.35 h_c}{\max(0.65 h_c, 0.5)},\ 0,\ 1\right), \qquad p_{\mathrm{crown}} = 0.85 f_{ck}^3, \qquad p_{\mathrm{camb}} = \operatorname{clamp}\!\left(\frac{(1.5 + 0.002 I_B)/(2.9 d_{\mathrm{bark}}^2) - 0.22}{1.78},\ 0,\ 1\right), \\
p_{\mathrm{mort}} &= 1 - (1 - p_{\mathrm{crown}})(1 - p_{\mathrm{camb}})
\end{aligned} \tag{7.45c}
$$

CRM 対地落雷 $F_{\mathrm{CG}}$（親セル平均 50/50 ブレンドに 7 日間乾燥雷 EMA を組み合わせ、LULCC 下では $(1 - 0.85\,f_{\mathrm{crop}})$ で減衰、着火効率 $\eta_{\mathrm{ig}} = 0.008$・最大燃焼率上限 $0.45\ \mathrm{yr^{-1}}$）が Kahan 補償付き離散 MAML パッチ累積ハザード $H_{\mathrm{fire},m}$ を進め、$d_{\mathrm{major}} = (R_f + R_b)t_{\mathrm{fire}} \ge 0.40\,\Delta x_{\mathrm{CRM}}$ かつ $\mathrm{FDI} > 0.25$ 時に 2D 隣接乾燥パッチへ $+0.25$ の飛び火延焼を起こし、燃焼炭素・BC/OC 煙および燃焼窒素（$55\%$ 揮散、$45\%$ 灰分として $N_{\min}$ 還元）を放出するとともに燃焼パッチの EEO $\mathrm{LAI}$ と $h_c$ を直接低下させる：

$$
\begin{aligned}
r_{\mathrm{burn}} &= \min\!\Big(\eta_{\mathrm{ig}} F_{\mathrm{CG,eff}}\,\mathrm{FDI}\,A_{\mathrm{fire}} f_{\mathrm{supp}},\ \frac{0.45}{\mathrm{yr}}\Big)\mathbb{I}_{I_B \ge 50}, \qquad p_{\mathrm{burn}} = -\operatorname{expm1}(-r_{\mathrm{burn}}\Delta t), \\
H_{\mathrm{fire},m}^* &= H_{\mathrm{fire},m}^n + p_{\mathrm{burn},m} + 0.25\,\mathbb{I}_{\mathrm{unburnt},m}\,\mathbb{I}_{\mathrm{nb,reach},m}\,\mathbb{I}_{\mathrm{FDI} > 0.25}, \\
L_{\mathrm{burnt}} &= L\Big[1 - \operatorname{clamp}\!\big(f_{\mathrm{burn}}(0.35 + 0.55\,p_{\mathrm{mort}}),\ 0,\ 0.92\big)\Big], \qquad h_{c,\mathrm{burnt}} = \max\!\Big(h_c\big[1 - \operatorname{clamp}(0.65\,f_{\mathrm{burn}}\,p_{\mathrm{mort}},\ 0,\ 0.85)\big],\ 0.10\Big)
\end{aligned} \tag{7.45d}
$$

人為的土地利用・土地被覆変化（`enable_lulcc = true`）有効時には、拡大分 $f_{\mathrm{clear}}$ および管理残余木質上限 $C_{\mathrm{cap}}$ 超過分から木部炭素 $C_w$ を伐採除去し、即時大気放出（$35\%$）・木材製品プール（$45\%$, $\tau_{\mathrm{wp}} = 15\ \mathrm{yr}$）・粗大リター（$20\%$）へ分配するとともに、年率 $r_{\mathrm{harv}} = 0.65\ \mathrm{yr}^{-1}$ で作物収穫炭素を除去し、化学肥料 $F_{\mathrm{fert}}$ および人為的反応性窒素沈着 $D_{N,\mathrm{anthro}}$（`enable_anthro_ndep = true`）を $N_{\min}$ へ供給する（木部・葉窒素保存および灌漑詳細は第 7.11 節）：

$$
\begin{aligned}
f_{\mathrm{man}} &= \operatorname{clamp}(f_{\mathrm{crop}} + f_{\mathrm{past}},\ 0,\ 0.95), \qquad f_{\mathrm{clear}} = \operatorname{clamp}\!\left(\frac{\max(f_{\mathrm{man}} - f_{\mathrm{man}}^{n-1},\ 0)}{\max(1 - f_{\mathrm{man}}^{n-1},\ 0.05)},\ 0,\ 1\right), \\
C_{\mathrm{cap}} &= (1 - f_{\mathrm{man}})\max(2.5\times 0.45\,h_c^{1.3},\ 2.0) + 0.5\,f_{\mathrm{man}}, \\
\Delta C_{\mathrm{clear}} &= C_w\,f_{\mathrm{clear}} + \max(C_w(1 - f_{\mathrm{clear}}) - C_{\mathrm{cap}},\ 0)\big[-\operatorname{expm1}(-\Delta t_{\mathrm{yr}} / 2)\big], \\
\Delta C_{\mathrm{wp}} &= 0.45\,\Delta C_{\mathrm{clear}} - \big(C_{\mathrm{wp}} + 0.45\,\Delta C_{\mathrm{clear}}\big)\big[-\operatorname{expm1}(-\Delta t_{\mathrm{yr}} / \tau_{\mathrm{wp}})\big], \\
C_{\mathrm{harv}} &= C_l\big[-\operatorname{expm1}(-r_{\mathrm{harv}}\,f_{\mathrm{crop}}\,\Delta t_{\mathrm{yr}})\big], \qquad D_{N,\mathrm{anthro}} = 0.55\,E_{\mathrm{SO_4}} + 1.40\,E_{\mathrm{OC}}
\end{aligned} \tag{7.45b}
$$

ここで $E_{\mathrm{SO_4}}$ と $E_{\mathrm{OC}}$ は人為起源硫酸塩および有機炭素の放出フラックス（$\mathrm{kg\ m^{-2}\ s^{-1}}$）である。灌漑取水・溶質輸送および熱混合結合は第 7.11 節で定式化する。任意の拡張陸域生物地球化学・生態系モジュール（形質ベース土壌微生物 `MIMICS-CN`/`CORPSE` と `FUN 2.0` 菌根経済、陸域リン循環 `C–N–P` 葉内共制限、および決定論アロメトリ野生動物・内生家畜）は [`docs/formulation_hesm_ja.md`](formulation_hesm_ja.md) の H.11、H.12、および H.14 節で詳述する。

### 7.9 Priority-Flood SCVT ボロノイ河川流路網 (`src/aoba/river_routing.py`)

外部河川方向マップを用いず、`Earth2014` 標高から Barnes, Lehman & Mulla (2014) の最小ヒープ Priority-Flood アルゴリズムにより全海洋セルから内陸へ無閉路のボロノイ河川網を自動構築する。非海洋の内陸閉鎖盆地は谷底標高 $z_{\mathrm{valley},i}$（`z_min_land`）上の下り勾配に沿って凹地底の連結終端セルへ内向きに流下させ、全陸域セルに対して Kahn 位相整列で完全な非循環 DAG を検証する。各セルの流路勾配 $S_i \in [10^{-4}, 10^{-1}]$ から運動学的流速 $v_{\mathrm{riv},i}$（Miller et al., 1994; Mizukami et al., 2016）を定め、厳密指数線形貯水池流出と Kahan 補償加算により陸域液体流出を沿岸海洋セルおよび閉鎖盆地終端湖へ保存的に輸送する：

$$
\begin{aligned}
v_{\mathrm{riv},i} &= \operatorname{clamp}\!\left(0.50\sqrt{\frac{S_i}{10^{-3}}},\ 0.15,\ 2.00\right)\ [\mathrm{m\ s^{-1}}], \\
f_{\mathrm{out},i} &= -\operatorname{expm1}\!\left(-\frac{v_{\mathrm{riv},i}}{L_i}\Delta t\right), \qquad Q_{\mathrm{out},i} = f_{\mathrm{out},i}\,S_{\mathrm{riv},i}, \\
\Delta S_{\mathrm{riv},i} &= R_{\mathrm{liq},i} A_i \Delta t + \sum_{j\in\mathrm{up}(i)} Q_{\mathrm{out},j} - Q_{\mathrm{out},i}
\end{aligned} \tag{7.46}
$$

陸域炭素・窒素循環および海洋生物地球化学が有効な場合、同一の Priority-Flood 河川網上で陸域溶脱窒素 $F_{\mathrm{leach},i}$、河川溶存・懸濁炭素輸出 $F_{C,\mathrm{riv},i} = 0.02\,R_{h,i}$（Regnier et al., 2013）、および総アルカリ度供給 $F_{\mathrm{Alk,tot},i}$ を Kahan 補償付き河道貯留量 $S_{X,i}$ として輸送する。地形湖沼盆地（$V_{\mathrm{cap},i} > 0$）内では、下流への溶質流出が湖沼溢流割合 $\chi_{\mathrm{flush},i}$ により制御され（非溢流の閉鎖内陸湖ではゼロ）、河道内損失を先に適用した上で下流へ流下する。河川窒素には水温依存の脱窒（$k_{\mathrm{denit},20} = 0.03\ \mathrm{d^{-1}}$, $Q_{10} = 2$; Seitzinger et al., 2002）、河道溶存炭素には水温依存の河川 CO<sub>2</sub> 脱ガス（$k_{\mathrm{evas},20} = 0.16\ \mathrm{d^{-1}}$, $Q_{10} = 1.5$；予報大気 CO<sub>2</sub> 収支式 10.6 へ直結）を適用し、河口凝集を経て外洋へ到達する生物利用可能鉄フラックス（$c_{\mathrm{Fe,est}} = 10^{-7}\ \mathrm{mol\ kg^{-1}}$; Raiswell & Canfield, 2012）は河口淡水流入 $F_{\mathrm{mouth},i}$ に比例して与える：

$$
\begin{aligned}
\chi_{\mathrm{flush},i} &= \begin{cases} \operatorname{clamp}\!\left(\dfrac{Q_{\mathrm{spill},i}}{\max(Q_{\mathrm{inflow},i},\ 10^{-12})},\ 0,\ 1\right), & V_{\mathrm{cap},i} > 0, \\ 1, & V_{\mathrm{cap},i} = 0, \end{cases} \\
f_{\mathrm{denit},i} &= -\operatorname{expm1}\!\left(-k_{\mathrm{denit},20}\,2^{(T_{\mathrm{sfc},i}-293.15)/10}\Delta t\right), \qquad f_{\mathrm{evas},i} = -\operatorname{expm1}\!\left(-k_{\mathrm{evas},20}\,e^{0.0405(T_{\mathrm{sfc},i}-293.15)}\Delta t\right), \\
\Delta S_{X,i} &= F_{X,i} A_i \Delta t + \sum_{j\in\mathrm{up}(i)} \chi_{\mathrm{flush},j} f_{\mathrm{out},j}(1 - f_{\mathrm{loss},j})S_{X,j} - \big[f_{\mathrm{loss},i} + (1 - f_{\mathrm{loss},i})\chi_{\mathrm{flush},i} f_{\mathrm{out},i}\big]S_{X,i}, \\
F_{\mathrm{Fe,mouth},i} &= c_{\mathrm{Fe,est}}\,F_{\mathrm{mouth},i}
\end{aligned} \tag{7.46b}
$$

ここで窒素では $f_{\mathrm{loss},i} = f_{\mathrm{denit},i}$、河川炭素では $f_{\mathrm{loss},i} = f_{\mathrm{evas},i}$（脱ガスした CO<sub>2</sub> を直接大気へ放出）、アルカリ度では $f_{\mathrm{loss},i} = 0$ である。河川総アルカリ度供給 $F_{\mathrm{Alk,tot},i}$ は珪酸塩風化フラックス $F_{\mathrm{Alk,weath},i}$（`enable_silicate_weathering = false` 時は $10^{-3} R_{\mathrm{liq},i}$）と灌漑土壌アルカリ度貯留 $S_{\mathrm{Alk,soil},i}$ の 30 日時定数還流（第 7.11 節）の和とする。海洋表層への流入時（第 9.8 節）には、河川溶存無機窒素（DIN）は河口・陸棚域での脱窒・保持（$72\%$）を差し引いた $0.28$ 倍のみが海洋 $\mathrm{NO}_3$ へ到達し（Seitzinger et al., 2006）、陸域風化陽イオンで電荷補償されているため表層アルカリ度を変化させない（対照的に大気 $\mathrm{HNO}_3$ 沈着は $-\Delta\mathrm{NO}_3$ のアルカリ度を消費する）：

$$
\begin{aligned}
F_{\mathrm{Alk,tot},i} &= F_{\mathrm{Alk,weath},i} + \frac{S_{\mathrm{Alk,soil},i}\big[1 - e^{-\Delta t / (30\ \mathrm{d})}\big]}{A_i\Delta t}, \qquad F_{\mathrm{Alk,weath},i}^{\mathrm{off}} = 10^{-3}\,R_{\mathrm{liq},i}\ [\mathrm{mol\ eq\ m^{-2}\ s^{-1}}], \\
\Delta\mathrm{NO}_{3,\mathrm{riv}} &= \frac{0.28\,F_{\mathrm{N,mouth}}\Delta t}{0.014007\,h_0}\times 10^3\ [\mathrm{mmol\ m^{-3}}], \qquad \Delta\mathrm{Alk}_{\mathrm{riv,DIN}} = 0
\end{aligned} \tag{7.46c}
$$

### 7.10 マップフリー自律動的湖沼モデル（地形凹地＋2 層 FLake 熱力学・湖氷、`src/aoba/lakes.py`, `enable_dynamic_lakes`）

気候変化に伴う内陸湖の拡大・縮小・乾燥消失（例：完新世中期「緑のサハラ」のメガチャド湖、アラル海の干拓・乾燥化、氷床後退に伴う氷河湖アガシの形成と決壊）を湖沼分布マップや規定水深マップを用いずに表現する。固体地球の `Earth2014` 岩盤凹地（非海洋・非氷床ピクセルにおける $z_{\mathrm{SUR}} - z_{\mathrm{BED}} > 0.5\ \mathrm{m}$ の面積率 $f_{\mathrm{bed},i}$ と体積 $V_{\mathrm{bed},i}$）と、谷底標高 $z_{\mathrm{valley},i}$（粗格子でのアマゾン川・コンゴ川渓谷偽ダムを回避するセル内最小非海洋標高 `z_min_land`、氷床連動時は動的地形更新に追従）上の Barnes et al. (2014) Priority-Flood 閉凹地深さ $d_{\mathrm{pf},i} = \max(z_{\mathrm{filled},i} - z_{\mathrm{valley},i}, 0)$（集水域斜面の偽湛水を抑え実際の盆地底セルへ集中化）から、各陸域 Voronoi セルの幾何学的最大貯留容量 $(f_{\mathrm{cap},i}, h_{\mathrm{cap},i}, V_{\mathrm{cap},i})$ を決定する：

$$
\begin{aligned}
f_{\mathrm{pf},i} &= f_{\max}\,\frac{d_{\mathrm{pf},i}}{d_{\mathrm{pf},i} + \max(\sigma_{\mathrm{topo},i},\ 50\ \mathrm{m})}, \qquad V_{\mathrm{pf},i} = \frac{1}{1.5}\,(f_{\mathrm{pf},i} A_i)\,\min(d_{\mathrm{pf},i},\ d_{\max}), \\
f_{\mathrm{cap},i} &= \min\!\big(f_{\max},\ \max(f_{\mathrm{bed},i},\ f_{\mathrm{pf},i})\big), \qquad h_{\mathrm{cap},i} = \operatorname{clamp}\!\left(\frac{\max(V_{\mathrm{bed},i}, V_{\mathrm{pf},i})}{f_{\mathrm{cap},i} A_i},\ 1.0,\ d_{\max}\right), \\
V_{\mathrm{cap},i} &= f_{\mathrm{cap},i} A_i h_{\mathrm{cap},i}
\end{aligned} \tag{7.47}
$$

ここで $f_{\max} = 0.85$（`lake_max_frac`）、$d_{\max} = 400\ \mathrm{m}$（`lake_max_depth_m`）である。各閉鎖凹地連結成分（溢流鞍部標高 $z_{\mathrm{sill}}$、最深点 $z_{\mathrm{pit}}$、総起伏 $d_{\mathrm{comp}} = \max(z_{\mathrm{sill}} - z_{\mathrm{pit}}, 0)$）内では、凹地底連鎖選別により湖盆貯留を $z_{\mathrm{floor},\max}$ 以下の低平盆地底セルへ限定し、深い盆地では段差上限 $d_{\mathrm{step}}$ を課す：

$$
\begin{aligned}
z_{\mathrm{floor},\max} &= \begin{cases} z_{\mathrm{pit}} + d_{\mathrm{comp}}, & d_{\mathrm{comp}} < 15\ \mathrm{m}, \\ z_{\mathrm{pit}} + \min(95\ \mathrm{m},\ 0.55\,d_{\mathrm{comp}}), & d_{\mathrm{comp}} \ge 15\ \mathrm{m}, \end{cases} \\
d_{\mathrm{pf},i} &= \min\!\big(\max(z_{\mathrm{filled},i} - z_{\mathrm{valley},i},\ 0),\ d_{\mathrm{step},i}\big), \qquad d_{\mathrm{step},i} = \operatorname{clamp}\!\big(\max(z_{\mathrm{next},i} - z_{\mathrm{valley},i},\ 18),\ 12,\ 45\big)\ [\mathrm{m}] \quad (d_{\mathrm{comp}} \ge 15\ \mathrm{m})
\end{aligned} \tag{7.47b}
$$

予報液相＋湖氷水当量体積 $V_i \in [0, V_{\mathrm{cap},i}]$（Kahan 補償加算付き）から、放物面盆地の厳密体積保存ヒプソメトリ則により動的水面面積率 $f_{\mathrm{lake},i}$ と平均水深 $h_{\mathrm{lake},i}$ を診断し（$h_{\mathrm{lake},i} < 0.05\ \mathrm{m}$ で完全乾燥 $f_{\mathrm{lake},i} = 0$）、河川ルーティング（式 7.46）と溢流結合する：

$$
\begin{aligned}
\phi_i &= \operatorname{clamp}\!\left(\frac{V_i}{V_{\mathrm{cap},i}},\ 0,\ 1\right), \qquad f_{\mathrm{lake},i} = f_{\mathrm{cap},i}\,\phi_i^{2/3}, \qquad h_{\mathrm{lake},i} = h_{\mathrm{cap},i}\,\phi_i^{1/3}, \\
M_{\mathrm{in},i} &= (1 - f_{\mathrm{lake},i}) R_{\mathrm{liq},i} A_i \Delta t + \sum_{j\in\mathrm{up}(i)} Q_{\mathrm{out},j}, \qquad M_{\mathrm{spill},i} = \rho_w\max\!\left(V_i + \frac{M_{\mathrm{in},i}}{\rho_w} - V_{\mathrm{cap},i},\ 0\right)
\end{aligned} \tag{7.48}
$$

$f_{\mathrm{lake},i} A_i h_{\mathrm{lake},i} \equiv V_i$ が恒等的に成り立ち、内陸閉鎖湖（$V_i < V_{\mathrm{cap},i} \Rightarrow M_{\mathrm{spill},i} = 0$; カスピ海・チャド湖・エア湖）と外洋流出湖（$V_i = V_{\mathrm{cap},i} \Rightarrow M_{\mathrm{spill},i} > 0$; 五大湖・バイカル湖）が同一方程式から自律創発する。水面面積が $f_{\mathrm{lake}}^{\mathrm{old}}$ から $f_{\mathrm{lake}}^{\mathrm{new}}$ へ変化する際は、氷厚および氷上積雪水当量を面積比 $f_{\mathrm{lake}}^{\mathrm{old}} / f_{\mathrm{lake}}^{\mathrm{new}}$ で再配分して総質量を保存し、結氷湖面のアルベドは氷上積雪量 $\mathrm{SWE}_{\mathrm{ice}}$ に応じて裸氷から積雪氷面へ滑らかに遷移させる：

$$
\begin{aligned}
h_{\mathrm{ice}}^{\mathrm{new}} &= \min\!\left(h_{\mathrm{ice}}^{\mathrm{old}}\frac{f_{\mathrm{lake}}^{\mathrm{old}}}{f_{\mathrm{lake}}^{\mathrm{new}}},\ \frac{\rho_w}{\rho_{\mathrm{ice}}}h_{\mathrm{lake}}^{\mathrm{new}}\right), \qquad \mathrm{SWE}_{\mathrm{ice}}^{\mathrm{new}} = \mathrm{SWE}_{\mathrm{ice}}^{\mathrm{old}}\frac{f_{\mathrm{lake}}^{\mathrm{old}}}{f_{\mathrm{lake}}^{\mathrm{new}}}, \\
f_{\mathrm{snow,ice}} &= \frac{\mathrm{SWE}_{\mathrm{ice}}}{\mathrm{SWE}_{\mathrm{ice}} + 20.0}, \qquad \alpha_{\mathrm{ice,vis}} = 0.55 + 0.27\,f_{\mathrm{snow,ice}}, \qquad \alpha_{\mathrm{ice,nir}} = 0.30 + 0.22\,f_{\mathrm{snow,ice}}
\end{aligned} \tag{7.48b}
$$

熱力学は Mironov (2008, FLake) および Hostetler & Bartlein (1990) に基づく 2 層液相（表水層温度 $T_{\mathrm{ml}}$・深さ $h_{\mathrm{ml}}$、深水層温度 $T_{\mathrm{bot}}$・深さ $h_{\mathrm{bot}} = h_{\mathrm{liq}} - h_{\mathrm{ml}}$）および湖氷・氷上積雪層 $(h_{\mathrm{ice}}, \mathrm{SWE}_{\mathrm{ice}}, T_{\mathrm{ice}})$ で記述する。開水面では Beer–Lambert 短波透過分配 $f_{\mathrm{sw,ml}} = 1 - e^{-k_{\mathrm{ext}} h_{\mathrm{ml}}}$（既定 $k_{\mathrm{ext}} = 0.5\ \mathrm{m^{-1}}$）と無条件安定な陰的後退オイラー表面熱収支（降雪融解潜熱 $-L_f P_{\mathrm{snow}}$ を含む）により $T_{\mathrm{ml}}$ を更新し、$T_{\mathrm{ml}}^* < T_f$ の過冷却熱量から新湖氷を生成する：

$$
\begin{aligned}
F_{\mathrm{net},0} &= f_{\mathrm{sw,ml}} F_{\mathrm{sw}} + \epsilon_l F_{\mathrm{lw}\downarrow} - \epsilon_l \sigma T_{\mathrm{ml}}^4 - c_p g_a (T_{\mathrm{ml}} - T_a) - L_v g_a\big(q_{\mathrm{sat}}(T_{\mathrm{ml}}) - q_v\big) - L_f P_{\mathrm{snow}}, \\
\Delta T_{\mathrm{ml}} &= \frac{F_{\mathrm{net},0}\,\Delta t}{\rho_w c_{pw} h_{\mathrm{ml}} + \Delta t\left(4\epsilon_l\sigma T_{\mathrm{ml}}^3 + c_p g_a + L_v g_a \frac{\partial q_{\mathrm{sat}}}{\partial T}\right)}, \qquad \Delta h_{\mathrm{ice}} = \frac{\rho_w c_{pw} h_{\mathrm{ml}}\max(T_f - T_{\mathrm{ml}}^*,\ 0)}{\rho_{\mathrm{ice}} L_f}
\end{aligned} \tag{7.49}
$$

結氷湖（$h_{\mathrm{ice}} > 10^{-4}\ \mathrm{m}$）では氷・積雪の直列実効熱伝導率 $k_{\mathrm{eff}} = (h_{\mathrm{ice}}/k_{\mathrm{ice}} + h_{\mathrm{snow}}/k_{\mathrm{snow}})^{-1}$ を含む陰的熱収支から氷面温度 $T_{\mathrm{ice}} \le T_f$、表面融雪・融氷、氷底伝導凍結および氷下水塊からの厳密指数融解熱束を計算し、アルベドは開水面の Fresnel 反射（式 9.1）から式 (7.48b) の湖氷アルベドへ遷移させる：

$$
\begin{aligned}
k_{\mathrm{eff}} &= \left(\frac{h_{\mathrm{ice}}}{k_{\mathrm{ice}}} + \frac{\mathrm{SWE}_{\mathrm{ice}}}{\rho_{\mathrm{snow}} k_{\mathrm{snow}}}\right)^{-1}, \qquad F_{\mathrm{cond}} = k_{\mathrm{eff}}(T_f - T_{\mathrm{ice}}), \\
\Delta h_{\mathrm{ice,base}} &= \frac{F_{\mathrm{cond}}\,\Delta t - \rho_w c_{pw} h_{\mathrm{ml}}(T_{\mathrm{ml}} - T_f)\big(1 - e^{-\gamma_w \Delta t / h_{\mathrm{ml}}}\big)}{\rho_{\mathrm{ice}} L_f}
\end{aligned} \tag{7.50}
$$

淡水の $T_{\mathrm{md}} = 277.13\ \mathrm{K}$（$3.98^\circ\mathrm{C}$）における密度極大を表す 2 次状態方程式 $\rho_f(T)$ を用い、表水層密度が深水層以上（$\rho_f(T_{\mathrm{ml}}) \ge \rho_f(T_{\mathrm{bot}})$）になった瞬間にエンタルピー厳密保存の春・秋全層対流転倒を行い、安定成層時には風応力–浮力平衡深さ $h_{\mathrm{eq}}$ への指数緩和によるエンタルピー保存エントレインメント／デトレインメントおよび解析的 2 層指数温度躍層拡散（$K_z = 2\times 10^{-5}\ \mathrm{m^2\ s^{-1}}$）を適用する：

$$
\begin{aligned}
\rho_f(T) &= \rho_w\Big[1 - 6.8\times 10^{-6}\,(T - 277.13)^2\Big], \qquad T_{\mathrm{mix}} = \frac{h_{\mathrm{ml}} T_{\mathrm{ml}} + h_{\mathrm{bot}} T_{\mathrm{bot}}}{h_{\mathrm{ml}} + h_{\mathrm{bot}}}, \\
h_{\mathrm{eq}} &= \operatorname{clamp}\!\left(\frac{0.25\,u_{*w}}{|f| + 0.15\,N + 10^{-4}},\ \min(1.0, h_{\mathrm{liq}}),\ h_{\mathrm{liq}}\right), \qquad d_{\mathrm{fac}} = -\operatorname{expm1}\!\left(-\frac{K_z\,\Delta t}{0.5\,h_{\mathrm{ml}} h_{\mathrm{bot}}}\right)
\end{aligned} \tag{7.51}
$$

式 (7.51) を補完する深水層 Beer–Lambert 短波加熱、1 日時定数の混合層深さ緩和 $h_{\mathrm{ml}} \to h_{\mathrm{eq}}$ に伴うエンタルピー保存エントレインメント（$\Delta h_{\mathrm{ml}} > 0$）・デトレインメント（$\Delta h_{\mathrm{ml}} < 0$）、層厚重み付き温度躍層拡散増分、および陸域水貯留増分（$X_{\mathrm{land}} \in \{w_{\ell,k}, w_{i,k}, S_n, W_c, W_{\mathrm{sn,can}}, W_{\mathrm{root}}, W_{\mathrm{aq}}\}$）の $(1 - f_{\mathrm{lake}})$ スケーリングによる 4 圏（大気・陸面・湖沼・海洋）水収支閉合は次式で与えられる：

$$
\begin{aligned}
\Delta T_{\mathrm{bot,sw}} &= \frac{(1 - f_{\mathrm{sw,ml}})F_{\mathrm{sw}}\Delta t}{\rho_w c_{pw} h_{\mathrm{bot}}}, \qquad h_{\mathrm{ml}}^{\mathrm{new}} = h_{\mathrm{ml}} + (h_{\mathrm{eq}} - h_{\mathrm{ml}})\big(1 - e^{-\Delta t / (1\ \mathrm{d})}\big), \\
T_{\mathrm{ml}}^{\mathrm{ent}} &= \frac{h_{\mathrm{ml}} T_{\mathrm{ml}} + \max(\Delta h_{\mathrm{ml}}, 0)\,T_{\mathrm{bot}}}{h_{\mathrm{ml}}^{\mathrm{new}}}, \qquad T_{\mathrm{bot}}^{\mathrm{det}} = \frac{h_{\mathrm{bot}} T_{\mathrm{bot}} + \max(-\Delta h_{\mathrm{ml}}, 0)\,T_{\mathrm{ml}}}{h_{\mathrm{bot}}^{\mathrm{new}}}, \\
\Delta T_{\mathrm{ml,diff}} &= -(T_{\mathrm{ml}} - T_{\mathrm{bot}})d_{\mathrm{fac}}\frac{h_{\mathrm{bot}}}{h_{\mathrm{liq}}}, \qquad \Delta T_{\mathrm{bot,diff}} = +(T_{\mathrm{ml}} - T_{\mathrm{bot}})d_{\mathrm{fac}}\frac{h_{\mathrm{ml}}}{h_{\mathrm{liq}}}, \\
X_{\mathrm{land}}^{n+1} &= X_{\mathrm{land}}^n + (1 - f_{\mathrm{lake}})\,\Delta X_{\mathrm{land}}
\end{aligned} \tag{7.51b}
$$

最後に、各陸域セルの地表面アルベド・射出温度・乱流フラックスおよび鉱物ダスト発生率を陸面 $(1 - f_{\mathrm{lake},i})$ と湖面 $f_{\mathrm{lake},i}$ で面積重み付けタイリングし、単一起動融合 Metal/CUDA カーネル `dynamic_lake_step_col`（`src/aoba/kernels_esm.py`）で全セル同時積分する：

$$
\begin{aligned}
\alpha_{\mathrm{cell}} &= (1 - f_{\mathrm{lake}})\,\alpha_{\mathrm{land}} + f_{\mathrm{lake}}\,\alpha_{\mathrm{lake}}, \qquad T_{\mathrm{rad,cell}}^4 = (1 - f_{\mathrm{lake}})\,T_{\mathrm{rad,land}}^4 + f_{\mathrm{lake}}\,T_{\mathrm{rad,lake}}^4, \\
(H, \mathrm{LHF}, E, \boldsymbol{\tau})_{\mathrm{cell}} &= (1 - f_{\mathrm{lake}})\,(H, \mathrm{LHF}, E, \boldsymbol{\tau})_{\mathrm{land}} + f_{\mathrm{lake}}\,(H, \mathrm{LHF}, E, \boldsymbol{\tau})_{\mathrm{lake}}, \qquad F_{\mathrm{dust,eff}} = (1 - f_{\mathrm{lake}})\,F_{\mathrm{dust,land}}
\end{aligned} \tag{7.52}
$$

### 7.11 人為的 LULCC 空間投影・MAML 谷底優先タイル配分・河川灌漑取水結合 (`src/aoba/lulcc_forcing.py`, `src/aoba/maml_land_subgrid.py`, `src/aoba/river_routing.py`)

`enable_lulcc = true` 時、`init_lulcc_inventory` および `eval_lulcc_fields` は同梱 CMIP7 データベース（`assets/lulcc_cmip7.csv`：欧州・北米・東アジア・南アジア・東南アジア・アフリカ中東・南米・中央アジアの 8 農業地域、`historical`, `ssp119`, `ssp245`, `ssp585`, `constant_1850`, `constant_2020` シナリオ対応、月次キャッシュ）または外部 `.csv`/2D 格子 `.npz`（LUH2/LUH3）から農地・牧草地・灌漑面積 $(A_{\mathrm{crop},r}, A_{\mathrm{past},r}, A_{\mathrm{irrig},r})$ および窒素肥料投入量 $\dot{M}_{\mathrm{fert},r}$ を SCVT 格子へ投影する。各地域 $r$ の多峰性ガウス耕作適性核 $\mathcal{L}_r$ に `Earth2014` 地形平坦度重みと高緯度除外マスクを掛けて面積保存規格化（$\sum_i W_{r,i} A_i = 1$）することで、格子解像度に依存しない地域・全球総面積および窒素投入量保存を保証する：

$$
\begin{aligned}
S_{\mathrm{suit},i} &= \mathbb{I}_{\mathrm{land},i}\,\left(1 + \frac{\sigma_{\mathrm{topo},i}}{250\ \mathrm{m}}\right)^{-1}\left[1 + \exp\!\left(\frac{|\phi_i| - 62^\circ}{3^\circ}\right)\right]^{-1}, \\
w_{r,i} &= S_{\mathrm{suit},i}\sum_{\ell \in \mathcal{L}_r} \omega_{r,\ell}\exp\!\left[-\frac{1}{2}\left(\frac{\phi_i - \phi_{r,\ell}}{\sigma_{\phi,r,\ell}}\right)^2 - \frac{1}{2}\left(\frac{\Delta\lambda_{i,r,\ell}}{\sigma_{\lambda,r,\ell}}\right)^2\right], \qquad W_{r,i} = \frac{w_{r,i}}{\sum_j w_{r,j} A_j}, \\
f_{\mathrm{crop},i} &= \operatorname{clamp}\!\left(\sum_r A_{\mathrm{crop},r}(t_{\mathrm{eff}})\,W_{r,i},\ 0,\ 0.95\right)\mathbb{I}_{\mathrm{land},i}, \\
f_{\mathrm{past},i} &= \min\!\left[\max\!\left(\sum_r A_{\mathrm{past},r}(t_{\mathrm{eff}})\,W_{r,i},\ 0\right),\ \max(0.95 - f_{\mathrm{crop},i},\ 0)\right]\mathbb{I}_{\mathrm{land},i}, \\
f_{\mathrm{irrig},i} &= \min\!\left[\max\!\left(\sum_r A_{\mathrm{irrig},r}(t_{\mathrm{eff}})\,W_{r,i},\ 0\right),\ f_{\mathrm{crop},i}\right]\mathbb{I}_{\mathrm{land},i}, \qquad F_{\mathrm{fert},i} = \max\!\left(\sum_r \dot{M}_{\mathrm{fert},r}(t_{\mathrm{eff}})\,W_{r,i},\ 0\right)\mathbb{I}_{\mathrm{land},i}
\end{aligned} \tag{7.53}
$$

各親セル内では、`distribute_lulcc_to_maml_tiles` が最低標高の谷底タイル（$\Delta z_0 < 0$）から最高標高の尾根タイル（$\Delta z_{N_{\mathrm{sub}}-1} > 0$）へ順に並んだ MAML タイル $m \in \{0, \dots, N_{\mathrm{sub}} - 1\}$ の非冠水陸面容量 $c_m = \operatorname{clamp}(1 - f_{\mathrm{wet},m}, 0, 1)$（累積下位容量 $C_m = \sum_{j=0}^{m-1} c_j$）に対し、貪欲（greedy）低標高水張り配分を行う。これにより親セル平均を厳密保存しつつ農地・灌漑・肥料を低地タイルへ集中させ、1 親セル当たりの混合境界タイルを高々 1 枚に抑制する：

$$
\begin{aligned}
f_{\mathrm{crop},m} &= \min\!\big(\max(N_{\mathrm{sub}} f_{\mathrm{crop,cell}} - C_m,\ 0),\ c_m\big), \\
f_{\mathrm{tot},m} &= \min\!\big(\max(N_{\mathrm{sub}}(f_{\mathrm{crop,cell}} + f_{\mathrm{past,cell}}) - C_m,\ 0),\ c_m\big), \qquad f_{\mathrm{past},m} = \operatorname{clamp}(f_{\mathrm{tot},m} - f_{\mathrm{crop},m},\ 0,\ 1), \\
f_{\mathrm{irrig},m} &= \min\!\big(\max(N_{\mathrm{sub}} f_{\mathrm{irrig,cell}} - C_m,\ 0),\ f_{\mathrm{crop},m}\big), \qquad F_{\mathrm{fert},m} = F_{\mathrm{fert,cell}}\,\frac{N_{\mathrm{sub}}\,f_{\mathrm{crop},m}}{\sum_{j=0}^{N_{\mathrm{sub}}-1} f_{\mathrm{crop},j}}
\end{aligned} \tag{7.54}
$$

式 (7.31b) に加えて、LULCC は常緑優占度目標 $f_{\mathrm{evg,tgt}}$ を抑制し、根圏貯水容量（農地 $120\ \mathrm{kg\ m^{-2}}$、牧草地 $100\ \mathrm{kg\ m^{-2}}$）および樹高（農地 $1.2\ \mathrm{m}$、牧草地 $0.5\ \mathrm{m}$）へ管理上限（$f_{\mathrm{man}} > 10^{-3}$ 時は伐採緩和率加速）を課し、式 (7.40) の動的湿地を $(1 - f_{\mathrm{crop}})$ で抑え、さらに式 (7.45) の SPITFIRE 抑制 $f_{\mathrm{supp}}$ に加えて対地落雷着火頻度も $(1 - 0.85\,f_{\mathrm{crop}})$ で減衰させる：

$$
\begin{aligned}
f_{\mathrm{evg,tgt}}^{\mathrm{man}} &= (1 - f_{\mathrm{man}})\,f_{\mathrm{evg,tgt}}, \qquad \alpha_{\mathrm{evg,lulcc}} = \max(\alpha_{\mathrm{evg,nat}},\ 0.05)\ \text{for}\ f_{\mathrm{man}} > 10^{-3}, \\
S_{R,\mathrm{tgt,man}} &= f_{\mathrm{nat}}\,S_{R,\mathrm{tgt}} + f_{\mathrm{crop}}\,\min(S_{R,\mathrm{tgt}},\ 120) + f_{\mathrm{past}}\,\min(S_{R,\mathrm{tgt}},\ 100)\ [\mathrm{kg\ m^{-2}}], \\
h_{c,\mathrm{tgt,man}} &= f_{\mathrm{nat}}\,h_{c,\mathrm{tgt}} + f_{\mathrm{crop}}\,\min(h_{c,\mathrm{tgt}},\ 1.2) + f_{\mathrm{past}}\,\min(h_{c,\mathrm{tgt}},\ 0.5)\ [\mathrm{m}], \\
\alpha_{h_c} &= \max(\alpha_{h_c,\mathrm{base}},\ 0.05)\ \text{for}\ f_{\mathrm{man}} > 10^{-3}\ \text{かつ}\ h_{c,\mathrm{tgt,man}} < h_c, \qquad F_{\mathrm{CG,lulcc}} = (1 - 0.85\,f_{\mathrm{crop}})\,F_{\mathrm{CG}}
\end{aligned} \tag{7.55}
$$

式 (7.45b) に伴う炭素・窒素収支閉合では、伐採木部窒素 $\Delta N_{\mathrm{clear}}$ を遅分解リター $N_{ls}$（$50\%$）と無機態 $N_{\min}$（$50\%$）へ、収穫葉窒素 $N_{\mathrm{harv}}$ を速分解リター $N_{lf}$（$50\%$）と無機態 $N_{\min}$（$50\%$）へ人為損失ゼロで分配し、正味 LULCC 炭素放出 $F_{\mathrm{LULCC,C}}$ を式 (7.41) の $\mathrm{NBP}_{\mathrm{atm}}$ から差し引く：

$$
\begin{aligned}
\Delta N_{\mathrm{clear}} &= N_w\,\operatorname{clamp}\!\left(\frac{\Delta C_{\mathrm{clear}}}{C_w},\ 0,\ 1\right), \qquad \Delta N_{ls,\mathrm{clear}} = 0.50\,\Delta N_{\mathrm{clear}}, \qquad \Delta N_{\min,\mathrm{clear}} = 0.50\,\Delta N_{\mathrm{clear}}, \\
N_{\mathrm{harv}} &= N_l\big[-\operatorname{expm1}(-r_{\mathrm{harv}}\,f_{\mathrm{crop}}\,\Delta t_{\mathrm{yr}})\big], \qquad \Delta N_{lf,\mathrm{harv}} = 0.50\,N_{\mathrm{harv}}, \qquad \Delta N_{\min,\mathrm{harv}} = 0.50\,N_{\mathrm{harv}}, \\
F_{\mathrm{LULCC,C}} &= \frac{0.35\,\Delta C_{\mathrm{clear}} + C_{\mathrm{wp,decay}} + C_{\mathrm{harv}}}{\Delta t}, \qquad C_{\mathrm{wp,decay}} = (C_{\mathrm{wp}} + 0.45\,\Delta C_{\mathrm{clear}})\big[-\operatorname{expm1}(-\Delta t_{\mathrm{yr}} / \tau_{\mathrm{wp}})\big]
\end{aligned} \tag{7.56}
$$

`enable_lulcc_irrigation = true` と河川ルーティング併用時、`apply_irrigation_withdrawal` は生育期（$T_{s,0} > 278.15\ \mathrm{K}$）の灌漑農地タイル $f_{\mathrm{irrig},m}$ において表層 2 層（$k \in \{0, 1\}$, $\Delta z_0 = 0.05\ \mathrm{m}, \Delta z_1 = 0.15\ \mathrm{m}$）の非凍結間隙の $72\%$ を目標含水率として日上限 $12.0\ \mathrm{mm\ d^{-1}}$ で灌漑需要 $D_{\mathrm{irr},m}$ を計算する。親セル合計取水量は河道貯留 $S_{\mathrm{riv},i}$ の $50\%$ を上限としてスケーリングされ、両層の空き間隙容量へ順次浸透（$\Delta W_0, \Delta W_1$）して Kahan 補償加算で $S_{\mathrm{riv},i}$ から引き去られるとともに根圏水分 $W_{\mathrm{root}}$ を更新する：

$$
\begin{aligned}
D_{\mathrm{irr},m} &= f_{\mathrm{irrig},m}\,\mathbb{I}_{T_{s,0} > 278.15}\,\min\!\left[\sum_{k=0}^{1}\rho_w\Delta z_k\max\big(0.72(w_{\mathrm{sat}} - w_{i,k}) - w_{\ell,k},\ 0\big),\ 12.0\,\frac{\Delta t}{86400}\right], \\
\gamma_{\mathrm{riv},i} &= \operatorname{clamp}\!\left(\frac{0.50\,S_{\mathrm{riv},i}}{\sum_{m\in i} D_{\mathrm{irr},m} A_m},\ 0,\ 1\right), \qquad W_{\mathrm{app},m} = \gamma_{\mathrm{riv},i}\,D_{\mathrm{irr},m}, \\
\Delta W_0 &= \min\!\big(W_{\mathrm{app},m},\ \rho_w\Delta z_0\max(w_{\mathrm{sat}} - w_{i,0} - w_{\ell,0}, 0)\big), \qquad \Delta W_1 = \min\!\big(W_{\mathrm{app},m} - \Delta W_0,\ \rho_w\Delta z_1\max(w_{\mathrm{sat}} - w_{i,1} - w_{\ell,1}, 0)\big), \\
W_{\mathrm{act},m} &= \Delta W_0 + \Delta W_1, \qquad W_{\mathrm{root}}' = \min\!\big(W_{\mathrm{root}} + W_{\mathrm{act},m},\ \max(S_R,\ 20)\big)
\end{aligned} \tag{7.57}
$$

液相土壌水分の加算前に、水温 $T_{\mathrm{irr}} = \operatorname{clamp}(T_{\mathrm{air},m}, 273.15, 303.15)\ \mathrm{K}$ の灌漑水を第 0・1 土壌層の熱容量へエンタルピー保存混合する。同時に、実取水割合 $f_{\mathrm{sol},i} = \operatorname{clamp}(M_{\mathrm{irr},i} / S_{\mathrm{riv},i}, 0, 1)$ に等しい河川溶存物質を河道貯留から引き去り、溶存窒素はタイル $N_{\min}$ へ、溶存河川炭素はタイル速分解リター $C_{lf}$ へ供給し、溶存アルカリ度は Kahan 補償付き灌漑土壌アルカリ度バッファ $S_{\mathrm{Alk,soil},i}$ へ一旦蓄積したうえで 30 日時定数の還流（式 7.46c）により河川へ戻す：

$$
\begin{aligned}
T_{s,k}^{n+1} &= \frac{C_{\mathrm{old},k}\Delta z_k T_{s,k}^n + c_\ell\Delta W_k T_{\mathrm{irr}}}{C_{\mathrm{old},k}\Delta z_k + c_\ell\Delta W_k} \quad (k\in\{0, 1\}), \qquad f_{\mathrm{sol},i} = \operatorname{clamp}\!\left(\frac{M_{\mathrm{irr},i}}{\max(S_{\mathrm{riv},i},\ 1.0)},\ 0,\ 1\right), \\
\Delta N_{\mathrm{irr},m} &= f_{\mathrm{sol},i} S_{N,\mathrm{riv},i}\frac{W_{\mathrm{act},m}}{M_{\mathrm{irr},i}}, \qquad \Delta C_{\mathrm{irr},m} = f_{\mathrm{sol},i} S_{C,\mathrm{riv},i}\frac{W_{\mathrm{act},m}}{M_{\mathrm{irr},i}}, \qquad \Delta S_{\mathrm{Alk,soil},i} = +f_{\mathrm{sol},i} S_{\mathrm{Alk,riv},i}
\end{aligned} \tag{7.58}
$$

---

---

### 7.12 MAML 都市キャノピー・街路キャニオン放射・SLUCM–BEM（`urban_canopy.py`）

`enable_maml_urban = true` 時、陸域被覆シンプレックスを排他的な 5 成分（$f_{\mathrm{urban}} + f_{\mathrm{crop}} + f_{\mathrm{pasture}} + f_{\mathrm{nat}} + f_{\mathrm{lake}} = 1$）へ拡張し、WUDAPT Local Climate Zone 形態クラス `1–10`（Stewart & Oke, 2012; Demuzere et al., 2022）を割り当てる。各都市サブタイルは不浸透人工被覆 $f_{\mathrm{built}} = \gamma_{\mathrm{imp}} f_{\mathrm{urban}}$ と、自然 EEO 植生の蒸散を保持する都市緑地 $(1 - \gamma_{\mathrm{imp}}) f_{\mathrm{urban}}$ に分割される。深層帯水層地下水・環境流量上限・Hanasaki ダム運用・Munia 類型、および内生都市化と 5 成分シンプレックス政策レバーは [`docs/formulation_hesm_ja.md`](formulation_hesm_ja.md) の H.16 および H.18 節で定式化する。

街路キャニオンの天空率 $\psi_{\mathrm{sky}}$ および壁面視界係数 $\psi_{\mathrm{wall}}$ は Masson (2000) および Kusaka et al. (2001) に従う：

$$
\psi_{\mathrm{sky}} = \operatorname{clamp}\!\left(\sqrt{1 + (H/W)^2} - H/W,\ 0.05,\ 1\right), \qquad \psi_{\mathrm{wall}} = \operatorname{clamp}\!\left(\frac{1 - \psi_{\mathrm{sky}}}{2(H/W)},\ 0.02,\ 0.5\right) \tag{7.59}
$$

クールルーフ率 $f_{\mathrm{cr}}$、屋根上太陽光 PV 被覆率 $f_{\mathrm{pv}}$、建蔽率 $\lambda_p$ を用いると、無限反射級数の閉形式による実効短波アルベドおよびキャビティ長波射出率は次式で与えられる：

$$
\begin{aligned}
\alpha_{\mathrm{roof}}^{\mathrm{eff}} &= (1 - f_{\mathrm{pv}})\bigl(\alpha_{\mathrm{roof}} + 0.45 f_{\mathrm{cr}}(0.72 - \alpha_{\mathrm{roof}})\bigr) + 0.11 f_{\mathrm{pv}}, \\
\alpha_{\mathrm{can}} &= \psi_{\mathrm{sky}}\alpha_{\mathrm{road}} + \frac{(1 - \psi_{\mathrm{sky}})\alpha_{\mathrm{wall}}(1 - \alpha_{\mathrm{road}})\psi_{\mathrm{wall}}}{1 - r_{\mathrm{eff}}}, \qquad \alpha_{\mathrm{urb}} = \lambda_p \alpha_{\mathrm{roof}}^{\mathrm{eff}} + (1 - \lambda_p)\alpha_{\mathrm{can}}
\end{aligned} \tag{7.60}
$$

Tier 1（`"canyon_blend"`）では、コンクリート・アスファルトの熱物性を $f_{\mathrm{built}}$ で 5 層陰的 Thomas 土壌熱伝導ソルバーへ線形合成する：

$$
C_{\mathrm{dry}}^{\mathrm{eff}} = (1 - f_{\mathrm{built}}) C_{\mathrm{dry}}^{\mathrm{nat}} + f_{\mathrm{built}} C_{\mathrm{urb}}, \qquad \kappa_{\mathrm{dry}}^{\mathrm{eff}} = (1 - f_{\mathrm{built}}) \kappa_{\mathrm{dry}}^{\mathrm{nat}} + f_{\mathrm{built}} \kappa_{\mathrm{urb}} \tag{7.61}
$$

ゼロ面変位 $d$、運動量粗度 $z_{0m}$、および鈍頭体熱粗度 $z_{0h}$ は Macdonald et al. (1998) および Kanda et al. (2007) に従う：

$$
\begin{aligned}
d &= H_{\mathrm{bld}}\bigl(1 + \alpha_{\mathrm{M}}^{-\lambda_p}(\lambda_p - 1)\bigr), \qquad z_{0m} = H_{\mathrm{bld}}(1 - d/H_{\mathrm{bld}})\exp\!\left(-\left[\frac{\beta_{\mathrm{M}} C_d}{2\kappa^2}(1 - d/H_{\mathrm{bld}})\lambda_f\right]^{-1/2}\right), \\
\ln\!\left(\frac{z_{0m}}{z_{0h}}\right) &= \operatorname{clamp}\!\left(1.29\,Re_*^{0.25} - 2.0,\ -2.0,\ 12.0\right), \qquad Re_* = \frac{u_* z_{0m}}{\nu_{\mathrm{air}}}
\end{aligned} \tag{7.62}
$$

Tier 2（`"slucm_bem"`）では、活動的な都市サブタイル上で 3 面（屋根・壁・道路）の陰的増分熱収支と室内建物エネルギーモデル（BEM; Salamanca et al., 2010）を結合し、外気温劣化付きの冷房成績係数 $\mathrm{COP}(T_{\mathrm{can}})$ に基づく第一法則凝縮器排熱をキャニオン空気へ放出する。不浸透路面上の降雨・融雪は有界な水たまり貯留 $w_{\mathrm{pud}} \le w_{\max}$ に入り、超過分を表面流出へ直接回す：

$$
\mathrm{COP}(T_{\mathrm{can}}) = \operatorname{clamp}\!\bigl(4.2 - 0.08(T_{\mathrm{can}} - 298.15),\ 1.8,\ 5.0\bigr), \qquad Q_{F,\mathrm{HVAC}} = Q_{\mathrm{cool}}\!\left(1 + \frac{1}{\mathrm{COP}(T_{\mathrm{can}})}\right) + (P_{\mathrm{heat}} - Q_{\mathrm{heat}}) \tag{7.63}
$$

## 8. 全球非静力学 SCVT 力学・埋め込み CRM・重力波抵抗・SP 結合・OSSP

AOBA は球面重心ボロノイ分割（SCVT）親格子上の全球大気力学、埋め込み型雲解像モデル（CRM）、解像度適応型重力波抵抗、およびオンライン代理超パラメタリゼーション（OSSP）を単一の圧縮性非静力学方程式系のもとで結合する。図 8.1 にハイブリッド A–C 親格子速度配置、親格子と埋め込み CRM 間のスケール適応結合、およびデタッチ滞在型 OSSP 教師・生徒構造の全体像を示す。

![図 8.1: ハイブリッド SCVT A–C 大気力学コアおよびオンライン代理超パラメタリゼーション（OSSP）構造](assets/fig_8b_atmos_ac_ossp.svg)

### 8.1 統一圧縮性 Euler 方程式系・静水圧初期化・Held–Suarez 基準 (`src/aoba/scvt_dynamics.py`)

全球 SCVT 親格子と埋め込み CRM の双方は、同一のフラックス形式圧縮性非静力学 Euler 方程式系（結合乾燥空気質量 $m = \rho_d\Delta z_c$、結合湿潤仮温位 $\Theta_m = m\theta_m$、水平風 $\mathbf{u}_h$、鉛直速度 $w$）を解く：

$$
\begin{aligned}
\frac{\partial m}{\partial t} + \nabla_h\cdot(m\mathbf{u}_h) + \frac{\partial \Omega}{\partial \zeta} &= 0, \\
\frac{\partial \Theta_m}{\partial t} + \nabla_h\cdot(m\mathbf{u}_h\theta_m) + \frac{\partial (\Omega\theta_m)}{\partial \zeta} &= m S_{\theta_m}
\end{aligned} \tag{8.1}
$$

水平運動量は絶対渦度 $(\zeta + f)$、運動エネルギー勾配、鉛直移流、気圧傾度力、乱流、重力波抵抗、SP 強制および散逸のもとでベクトル不変形式で発展する：

$$
\frac{\partial \mathbf{u}_h}{\partial t} + (\zeta + f)\hat{\mathbf{k}}\times\mathbf{u}_h + \nabla_h K + \tilde{w}\frac{\partial \mathbf{u}_h}{\partial z} = -\frac{1}{\rho_{\mathrm{tot}}}\nabla_h p + \mathbf{F}_{\mathrm{turb}} + \mathbf{F}_{\mathrm{GWD}} + \mathbf{F}_{\mathrm{sp}} + \mathcal{D}_u \tag{8.2}
$$

鉛直速度は Charney–Phillips 境界面上で非静力学摂動気圧傾度、凝結物荷重を含む浮力、乱流・SP 傾向および上端レイリースポンジ減衰のもとで発展する：

$$
\frac{\partial w}{\partial t} + (\mathbf{u}\cdot\nabla)w = -\frac{1}{\rho_{\mathrm{tot}}}\frac{\partial p'}{\partial z} - g\frac{\rho_{\mathrm{tot}}'}{\rho_{\mathrm{tot}}} + F_{w,\mathrm{turb}} + F_{w,\mathrm{sp}} - \gamma_r w \tag{8.3}
$$

ここで地形追従反変鉛直質量フラックス $\Omega$（剛体上下境界条件 $\Omega_0 = \Omega_{N_z} = 0$）およびセル中心運動エネルギー $K_i$ は次式で定義される：

$$
\Omega = \rho_{dw}\big(w - \mathbf{u}_h\cdot\nabla z_w\big), \qquad K_i = \frac{1}{2 A_i}\sum_{e\in E(i)} A_e u_e^2 \tag{8.4}
$$

初期大気は `float64` 離散台形静水圧積分で構築され（赤道 $300\ \mathrm{K}$・極差 $35\ \mathrm{K}$ の地表温度、$6.5\ \mathrm{K\ km^{-1}}$ 対流圏減率、U.S. Standard Atmosphere 1976 成層圏逆転層、任意傾圧波摂動および指数減少相対湿度）、乾燥力学コア検証用の Held and Suarez (1994, Eqs. 1–4) 強制も内蔵する。

### 8.2 SCVT 親格子 RK3–HEVI 音波分離解法・選択可能格子モード・バッチ Zalesak FCT (`src/aoba/scvt_dynamics.py`, `src/aoba/scvt_ac_grid.py`)

各力学ステップ $\Delta t_{\mathrm{dyn}}$（移流 CFL 制限 $\Delta t_{\mathrm{adv,host}} = \min(900, 0.40 d_{\min}/100)$ による自動サブステップおよび音波サブステップ整合）では、総観規模の前線・ジェット・雲バンドの実効水平解像度を保ったまま格子スケール雑音と単一セル対流グリッドポイントストームを抑止するため、水平発散減衰 $\nu_{\mathrm{div}}$、固有値整合 4 階超拡散 $(\nu_4, \nu_{4,\mathrm{div}}, \nu_{4,s})$、および閾値不要の単調 2 次元 Smagorinsky 渦拡散 $K_h$（Skamarock et al., 2012, Sec. 3d; Zängl et al., 2015, Sec. 2.5）を組み合わせる。超パラメタリゼーション（SP）有効時は、第 1 傾圧湿潤重力波による対流調節スケール $L_{\mathrm{gw}} = \min(c_1 \tau_{\mathrm{conv}}, 0.03 R_p)$（$c_1 = 50\ \mathrm{m\ s^{-1}}$, 対流調節時間 $\tau_{\mathrm{conv}} = 3600\ \mathrm{s}$; Mapes, 1993; Bretherton & Smolarkiewicz, 1989）に基づいて、Hallberg 型解像度遷移係数 $f_{\mathrm{SP}}(\bar{d}_e) = [1 + (\bar{d}_e / (2 L_{\mathrm{gw}}))^2]^{-1}$ を介して発散運動量のみに作用する発散減衰下限 $\nu_{\mathrm{div,SP}} = f_{\mathrm{SP}} L_{\mathrm{gw}}^2 / (4 \tau_{\mathrm{conv}})$（五角形セル最短辺での固定段陽的安定条件を満たす上限 $0.015\,d_{\min}^2/\Delta t_{\mathrm{dyn}}$ 付き）と発散 Smagorinsky 長さ尺度 $\ell_{\mathrm{div,SP}} = 2 L_{\mathrm{gw}} f_{\mathrm{SP}}$（細格子での単調サブステップ $n_{\mathrm{sub}} = \operatorname{clamp}(\lceil 0.7\ell_{\mathrm{div,SP}} / (0.75\,d_{\min})\rceil, 1, 6)$ 付き）を適用する。一方、熱力学スカラー $(q_n, \theta_m)$、雲凝結物・降水粒子 $(q_c, q_i, q_p)$ および鉛直流 $w$ の混合長は格子幅そのもの $(0.25\,d_{c,e})^2$ に据え置き、熱帯収束帯の水蒸気収束、雲頂構造、および前線の鮮鋭さを損なわない（全球 CRM モードでは $f_{\mathrm{SP}} = 0$）：

$$
\begin{aligned}
L_{\mathrm{gw}} &= \min(c_1 \tau_{\mathrm{conv}}, 0.03 R_p), \qquad f_{\mathrm{SP}} = \left[1 + \left(\frac{\bar{d}_e}{2 L_{\mathrm{gw}}}\right)^2\right]^{-1}, \\
\nu_{\mathrm{div,SP}} &= f_{\mathrm{SP}}\frac{L_{\mathrm{gw}}^2}{4\tau_{\mathrm{conv}}}, \qquad \nu_{\mathrm{div}} = \min\!\left(0.015\,\frac{d_{\min}^2}{\Delta t_{\mathrm{dyn}}},\ \max\!\left(0.002\,\frac{d_{\min}^2}{\Delta t_{\mathrm{dyn}}},\ \nu_{\mathrm{div,SP}}\right)\right), \\
\nu_4 &= 0.0002\,\frac{d_{\min}^4}{\Delta t_{\mathrm{dyn}}}, \qquad \nu_{4,\mathrm{div}} = \begin{cases} 0.0028\,\dfrac{d_{\min}^4}{\Delta t_{\mathrm{dyn}}}, & \nu_{\mathrm{div,floor}} > 0\ (\text{SP モード}), \\[6pt] 0.0022\,\dfrac{d_{\min}^4}{\Delta t_{\mathrm{dyn}}}, & \nu_{\mathrm{div,floor}} = 0\ (\text{GCRM モード}), \end{cases} \qquad \nu_{4,s} = 0.0010\,\frac{d_{\min}^4}{\Delta t_{\mathrm{dyn}}}, \\
\mathcal{D}_u &= \nu_{\mathrm{div}}\nabla(\nabla\cdot\mathbf{u}) - \nu_4\nabla^4\mathbf{u} - \nu_{4,\mathrm{div}}\nabla\!\big(\nabla^2(\nabla\cdot\mathbf{u})\big), \\
\mathcal{D}_{\Theta_m} &= -\nabla\cdot\!\big(\nu_{4,s}\,\bar{m}_e\,\nabla(\nabla^2\theta_m)\big), \qquad \Delta w_{\mathrm{diff}} = -\nu_{4,s}\Delta t_{\mathrm{dyn}}\,\nabla^4 w, \\
c_{s,\mathrm{div,eff}} &= \sqrt{0.35^2 + \left(\frac{2 L_{\mathrm{gw}} f_{\mathrm{SP}}}{\bar{d}_e}\right)^2}, \qquad c_{s,\mathrm{sc}} = 0.25, \\
\chi_e &= \max\!\big(-(\nabla\cdot\mathbf{u})_{c_0},\ -(\nabla\cdot\mathbf{u})_{c_1},\ 0\big), \qquad K_{h,\phi} = \min\!\left((c_{s,\phi}\,d_{c,e})^2\,\chi_e,\ 0.12\,\frac{d_{\min}^2}{\Delta t / n_{\mathrm{sub}}}\right) \quad (\phi \in \{\mathrm{sc}, \mathrm{div}\})
\end{aligned} \tag{8.5}
$$

水平収束辺（$\chi_e > 0$）でのみ、閾値不要でスケール不変な単調フラックス発散演算子 $\nabla\cdot(\bar{m}_e K_{h,\mathrm{sc}}\nabla\phi)$ が熱力学・雲スカラー $(q_n, \theta_m, q_c, q_i, q_p)$ および鉛直流 $w$ を格子幅 $K_{h,\mathrm{sc}}$（$c_{s,\mathrm{sc}} = 0.25$）で混合し、$K_{h,\mathrm{div}}\nabla(\nabla\cdot\mathbf{u})$ が純発散の対流流入を減衰させる。上層の発散アンビル雲（$\nabla\cdot\mathbf{u} \ge 0$）および回転ジェットでは $K_h = 0$ となるため、雲頂構造の鮮鋭さを保ちつつ、ギブス振動ゼロ・離散最大値原理および球面厳密保存を満たす。

3 段 Wicker–Skamarock RK3（$\Delta\tau \in \{\Delta t_{\mathrm{dyn}}/3, \Delta t_{\mathrm{dyn}}/2, \Delta t_{\mathrm{dyn}}\}$）の各段で、コリオリ・渦度項、運動エネルギー勾配 $-\nabla K$、鉛直運動量移流および散逸項からなる低速傾向を凍結し、高速音波サブステップ（最大時間刻み $\Delta t_{\mathrm{ac,max}} = \min(\max(c_{\mathrm{ac}}\,d_{\min}/350, 1), 300)\ \mathrm{s}$、地形勾配依存係数 $c_{\mathrm{ac}} = 0.50/\sqrt{1 + (3 s_{\max})^2}$、鉛直陰的重み $\beta_{\mathrm{HEVI}} = 0.60$）を各段の非対称 Courant 緩和倍率 $(1.18, 1.24, 1.00)$（`resolve_rk3_stage_n_ac`）で決定されたサブステップ数 $n_{\mathrm{ac},s}$ だけ積分する。山岳上の水平気圧傾度力には Klemp (2011) の静水圧指数重みを桁落ち回避型の `expm1` 対称差分形式 $(f_{z,\mathrm{avg}}, f_{z,\mathrm{dif}})$ として $0.15$ 上風バイアス辺再構成 $\theta_{m,e}$ と併用し、水平質量フラックスには前向きオフセンタリング $U_h^{(k)}$ を用いる。内部境界面 $k + \tfrac{1}{2}$ の陽的鉛直 $\theta_m$ 移流には保存型 MPAS-A 3 次上風バイアス流束再構成（$\beta_v = 0.25$; Skamarock & Gassmann, 2011, Eq. 5; Skamarock et al., 2012, Eq. 20）を適用し、静的な鉛直数値拡散を加えずに格子スケール $2\Delta z$ 鉛直計算モードを減衰させる。この流束は音波サブステップごとに 1 回前進差分で進めるため、Lax & Wendroff (1960) の時間 2 次補正（調整係数なし）を加える。補正がないと、強い上昇流の中で約 4 層の波長の波が増幅する：

$$
\begin{aligned}
a_0 &= -\frac{\rho_{\mathrm{tot},c_0} g}{2 p_{c_0}}\Delta z_{10}, \qquad a_1 = +\frac{\rho_{\mathrm{tot},c_1} g}{2 p_{c_1}}\Delta z_{10}, \\
f_{z,\mathrm{avg}} &= 1 + \frac{\operatorname{expm1}(a_1) + \operatorname{expm1}(a_0)}{2}, \qquad f_{z,\mathrm{dif}} = \operatorname{expm1}(a_1) - \operatorname{expm1}(a_0), \\
\mathrm{pgf}_e^{(k)} &= -\frac{f_{z,\mathrm{avg}}\big(p_{c_1}^{(k)} - p_{c_0}^{(k)}\big) + f_{z,\mathrm{dif}}\,\frac{1}{2}\big(p_{c_1}^{(k)} + p_{c_0}^{(k)}\big)}{\bar{\rho}_{\mathrm{tot},e}\,d_e}, \\
U_h^{(k)} &= \bar{m}_e\big(1.10\,u^{(k+1)} - 0.10\,u^{(k)}\big), \qquad p^{(k)} = p_s + \frac{\gamma_d p_s}{\Theta_{m,s}}\big(\Theta_m^{(k)} - \Theta_{m,s}\big), \\
\theta_{m,k+1/2}^{\mathrm{up}} &= \frac{7(\theta_{m,k} + \theta_{m,k+1}) - (\theta_{m,k-1} + \theta_{m,k+2})}{12} - \frac{\beta_v\,\operatorname{sgn}(\Omega_{k+1/2})}{12}\Big[3(\theta_{m,k+1} - \theta_{m,k}) - (\theta_{m,k+2} - \theta_{m,k-1})\Big] - \frac{\Delta t_{\mathrm{ac}}\,\Omega_{k+1/2}}{m_k + m_{k+1}}(\theta_{m,k+1} - \theta_{m,k}), \\
n_{\mathrm{ac},s} &= \max\!\left(1,\ \left\lceil\frac{\Delta\tau_s}{\lambda_{\mathrm{CFL},s}\,\Delta t_{\mathrm{ac,max}}}\right\rceil\right), \qquad \lambda_{\mathrm{CFL}} = (1.18,\ 1.24,\ 1.00)
\end{aligned} \tag{8.6}
$$

鉛直音波は線形化状態方程式を用いて反変鉛直フラックス増分 $\delta\Omega_k$ に関する $(N_z - 1)$ 層三重対角 Helmholtz 方程式へ帰着させる。第 3 段の時間平均質量フラックス $(\bar{U}_h, \bar{\Omega})$ を用い、全水分・エアロゾル・化学・$\mathrm{CO}_2$・水同位体トレーサを単一のバッチ Zalesak (1979) フラックス補正輸送 (`fct_advect_scvt_batch`) で移流する。同スキームは無条件単調な陰的鉛直 Thomas ドナーセル予測子と水平流出 Courant 条件 $C_h \le 0.85$ に基づく適応型水平サブステップ分割 $n_{\mathrm{sub,FCT}}$（`_compute_fct_horiz_nsub`）、および水平 2 次・鉛直 4 次高次流束＋局所極値リミタ $C_h, C_z \in [0, 1]$ を組み合わせ、厳密非負性と質量保存を保証する：

$$
\begin{aligned}
a_k\,\delta\Omega_{k-1} + b_k\,\delta\Omega_k + c_k\,\delta\Omega_{k+1} &= r_{\Omega,k}, \qquad m^{(k+1)} = m^\dagger - \beta_{\mathrm{HEVI}}\Delta t_{\mathrm{ac}}\Delta\delta\Omega, \\
C_{h,\max} &= \max_{c,k}\left(\frac{\Delta t_{\mathrm{adv}}}{m_{c,k}^{\mathrm{old}} A_c}\sum_{e\in E(c)}\max\big(s_{c,e} l_e \bar{U}_{h,e,k},\ 0\big)\right), \qquad n_{\mathrm{sub,FCT}} = \max\!\left(1,\ \left\lceil\frac{s_{\mathrm{safe}}\,C_{h,\max}}{0.85}\right\rceil\right)
\end{aligned} \tag{8.7}
$$

ここで安全係数 $s_{\mathrm{safe}}$ は GPU 実行時（パイプライン停止を防ぐため周期サンプリング）に $1.15$、CPU 実行時に $1.0$ とする。

親格子大気の水平速度配置は `[grid] atmos_grid_mode` で選択できる（`src/aoba/scvt_ac_grid.py`, `src/aoba/kernels_ac_grid.py`）：

| `atmos_grid_mode` | 水平速度配置 | コリオリ・圧力結合方式 | 主な数値特性 |
| :--- | :--- | :--- | :--- |
| `"c"` | Voronoi 辺法線速度 `u_edge` | 歪対称 TRiSK 重み $w_{e,e'}$ | Ringler et al. (2010) 準拠のエネルギー保存 C-grid 定式化、傾圧ストームトラック分散を保持 |
| `"ac"` *(既定)* | 辺法線速度 `u_edge` ＋セル中心 3 次元接ベクトル $\mathbf{u}_{\mathrm{xyz}}$ | 厳密局所 3D コリオリ＋完全コンパクト C-grid PGF＋4 次コリオリ逆畳み込みと高層 $\ker(\mathcal{R}_{\mathrm{exact}})$ PGF 減衰の混合＋離散 Helmholtz 結合 | TRiSK 重み不使用、6 階 A-grid 接平面超粘性（$c_{6,u} = 7.5\times 10^{-4}$）、ステップ末 4 階 A-grid 零空間フィルタ（$\alpha_{\mathrm{null}} = 0.06$） |
| `"a"` | セル中心 3 次元接デカルトベクトル $\mathbf{u}_{\mathrm{xyz}}$ | 局所 3D コリオリ＋Rhie–Chow エッジ流束安定化 | 適応上風運動量移流、TRiSK 不使用、4 階重調和チェッカーボード減衰 |

`"ac"` スキームでは、対流圏全域（$w_{\mathrm{lid},k} = 0$, $z \le 30\ \mathrm{km}$）の C-grid 辺で完全なコンパクト 2 点圧力勾配 $\mathrm{pgf}_e$ を保持するとともに、高上端構成（$z_{\mathrm{top}} > 32\ \mathrm{km}$）では非対称鉛直速度スポンジ飽和重み $w_{\mathrm{sp},k}$ と $30\text{--}45\ \mathrm{km}$ の滑らかな希薄化ランプ $w_{\mathrm{hi},k}$ の最大値 $w_{\mathrm{lid},k}$ を用いて、4 次コリオリ逆畳み込み $(1 - w_{\mathrm{lid},k})\,\mathcal{P}(\mathbf{F}_{\mathrm{cor},A,k})$ と高層 $\ker(\mathcal{R}_{\mathrm{exact}})$ 圧力勾配減衰 $-w_{\mathrm{lid},k}\,\mathrm{pgf}_{s,k}$ を混合する。厳密な A-grid 地衡流バランス（$\mathbf{F}_{\mathrm{cor},A} = -\mathcal{R}_{\mathrm{exact}}(\mathrm{pgf}_s)$）の下で正味の辺残留は $(1 - w_{\mathrm{lid},k})\,\mathbf{n}_2(\mathrm{pgf}_{s,k})$ に恒等的に一致し、$30\ \mathrm{km}$ 以下では 4 次微小、高層（$w_{\mathrm{lid}} = 0.98$）では $0.02\,\mathbf{n}_2$ となる：

$$
\begin{aligned}
\gamma_{\mathrm{asym},k} &= \max\!\big(\tfrac{1}{2}(\gamma_{w,k-1/2} + \gamma_{w,k+1/2}) - 1.25\,\max(\gamma_{c,k}, \gamma_{c,k+1}),\ 0\big), \\
w_{\mathrm{sp},k} &= 0.98\,\big(1 - \exp(-2\,\Delta t_{\mathrm{dyn}}\,\gamma_{\mathrm{asym},k})\big), \\
w_{\mathrm{hi},k} &= \begin{cases} 0.98\,\mathrm{clip}\!\left(\dfrac{z_k - 30\ \mathrm{km}}{15\ \mathrm{km}},\, 0,\, 1\right)^2, & z_{\mathrm{top}} > 32\ \mathrm{km}, \\ 0, & z_{\mathrm{top}} \le 32\ \mathrm{km}, \end{cases} \qquad w_{\mathrm{lid},k} = \max(w_{\mathrm{sp},k}, w_{\mathrm{hi},k}), \\
\mathbf{s}_{C,k} &= (1 - w_{\mathrm{lid},k})\,\mathcal{P}(\mathbf{F}_{\mathrm{cor},A,k}) - w_{\mathrm{lid},k}\,\mathrm{pgf}_{s,k}, \\
\big(\partial_t u_C\big)_{\mathrm{slow,ac},k} &= \mathcal{P}(\mathbf{F}_{A,\mathrm{slow,inv},k}) + \big(\mathbf{s}_{C,k} - \mathcal{P}(\mathcal{R}_{\mathrm{exact}}(\mathbf{s}_{C,k}))\big) + D_{u,C,k} + F_{\mathrm{phys},C,k}
\end{aligned} \tag{8.7a}
$$

ここで $\mathcal{R}_{\mathrm{exact}}$ は計量厳密辺→セル再構成、$\mathcal{P}$ はセル→辺法線射影、$\gamma_{w,k\pm 1/2}$ および $\gamma_{c,k}$ は鉛直速度および水平運動量のレイリースポンジ減衰率、$\mathrm{pgf}_{s,k}$ は線形化ステージ初期辺圧力勾配、$D_{u,C,k}$ は C-grid 粘性・発散減衰項、$F_{\mathrm{phys},C,k}$ は外部物理強制項である。

`"a"` と `"ac"` の双方は、各ボロノイセル中心 $(\lambda_c, \phi_c)$ における水平速度 $\mathbf{u}_{A,c} \in \mathbb{R}^3$ を極座標特異点のない地球中心 3 次元デカルト座標の局所球面接平面上で表現し、接平面射影 $\mathcal{T}_c$、セル→辺法線射影 $\mathcal{P}$、および CPU `float64` で前計算する Peixoto and Barros (2013) の計量厳密 $2\times 2$ 最小二乗辺→セル再構成 $\mathcal{R}_{\mathrm{exact}}$（不規則な五角形・六角形セル上でも任意の一様接ベクトル場を機械精度で再現）で相互変換する：

$$
\begin{aligned}
\hat{\mathbf{e}}_{\lambda,c} &= (-\sin\lambda_c,\ \cos\lambda_c,\ 0), \qquad \hat{\mathbf{e}}_{\phi,c} = (-\sin\phi_c\cos\lambda_c,\ -\sin\phi_c\sin\lambda_c,\ \cos\phi_c), \\
\hat{\mathbf{r}}_c &= (\cos\phi_c\cos\lambda_c,\ \cos\phi_c\sin\lambda_c,\ \sin\phi_c), \qquad \mathcal{T}_c(\mathbf{v}) = \mathbf{v} - (\mathbf{v}\cdot\hat{\mathbf{r}}_c)\hat{\mathbf{r}}_c, \\
\mathcal{P}(\mathbf{u}_A)_e &= \frac{1}{2}\big(\mathbf{u}_{A,c_0(e)} + \mathbf{u}_{A,c_1(e)}\big)\cdot\hat{\mathbf{n}}_e, \\
\mathbf{M}_c &= \sum_{e\in E(c)}\frac{A_e}{A_c}\begin{pmatrix}\alpha_{c,e}^2 & \alpha_{c,e}\beta_{c,e} \\ \alpha_{c,e}\beta_{c,e} & \beta_{c,e}^2\end{pmatrix}, \qquad \alpha_{c,e} = \hat{\mathbf{n}}_e\cdot\hat{\mathbf{e}}_{\lambda,c}, \qquad \beta_{c,e} = \hat{\mathbf{n}}_e\cdot\hat{\mathbf{e}}_{\phi,c}, \\
\mathbf{w}_{c,e}^{\mathrm{rec}} &= \frac{A_e}{A_c}\Big[\big(M_{c,\lambda\lambda}^{-1}\alpha_{c,e} + M_{c,\lambda\phi}^{-1}\beta_{c,e}\big)\hat{\mathbf{e}}_{\lambda,c} + \big(M_{c,\phi\lambda}^{-1}\alpha_{c,e} + M_{c,\phi\phi}^{-1}\beta_{c,e}\big)\hat{\mathbf{e}}_{\phi,c}\Big], \qquad \mathcal{R}_{\mathrm{exact}}(u_e)_c = \sum_{e\in E(c)}\mathbf{w}_{c,e}^{\mathrm{rec}}\,u_e
\end{aligned} \tag{8.7c}
$$

ここで $\hat{\mathbf{n}}_e$ は辺 $e$ の中点において $c_0(e)$ から $c_1(e)$ へ向かう単位 3 次元測地接ベクトルである。この共配置 A-grid 上で、非粘性低速傾向は局所厳密球面コリオリ加速（非局所 TRiSK ステンシルおよびロスビー変形歪みゼロ）、適応上風重み $w_{\mathrm{upw},e}$（$w_{\mathrm{upw},0} = 0.0$）を用いた CFL 制限付き共変 3 次元水平移流、および局所 CFL 制限付き上風バイアス鉛直運動量移流を結合する：

$$
\begin{aligned}
\left(\frac{\partial\mathbf{u}_{A,c}}{\partial t}\right)_{\mathrm{Cor}} &= -f_c\,\big(\hat{\mathbf{r}}_c \times \mathbf{u}_{A,c}\big), \\
u_{f,\mathrm{eff},e} &= \frac{u_{\mathrm{face},e}}{\max\!\big(|u_{\mathrm{face},e}|\Delta\tau / (0.60\,d_e),\ 1\big)}, \qquad w_{\mathrm{upw},e} = \operatorname{clamp}\!\left(0.50\max\!\left(\frac{|u_{f,\mathrm{eff},e}|\Delta\tau}{d_e} - 0.35,\ 0\right),\ w_{\mathrm{upw},0},\ 0.50\right), \\
\mathbf{u}_{A,e}^{\mathrm{upw}} &= \frac{1}{2}\big(\mathbf{u}_{A,c_0} + \mathbf{u}_{A,c_1}\big) - w_{\mathrm{upw},e}\operatorname{sgn}(u_{f,\mathrm{eff},e})\big(\mathbf{u}_{A,c_1} - \mathbf{u}_{A,c_0}\big), \\
\left(\frac{\partial\mathbf{u}_{A,c}}{\partial t}\right)_{\mathrm{adv},h} &= -\mathcal{T}_c\!\Big(\nabla_{\mathrm{SCVT}}\cdot\big(u_{f,\mathrm{eff}}\,\mathbf{u}_{A,e}^{\mathrm{upw}}\big) - \mathbf{u}_{A,c}\,\nabla_{\mathrm{SCVT}}\cdot u_{f,\mathrm{eff}}\Big), \\
\tilde{w}_k &= \frac{\Omega_k}{\rho_{d,\mathrm{int},k}}, \qquad \mathrm{CFL}_{z,k} = \frac{|\tilde{w}_k|\Delta\tau}{\Delta z_{w,k}}, \qquad \tilde{w}_{\mathrm{eff},k} = \frac{\tilde{w}_k}{\max(\mathrm{CFL}_{z,k}/0.40,\ 1)}, \qquad \beta_{\mathrm{upw},k} = \min(0.35 + 1.5\,\mathrm{CFL}_{z,k},\ 1), \\
F_{z,k} &= \frac{1}{2}\Big[(1 - \beta_{\mathrm{upw},k})\tilde{w}_{\mathrm{eff},k}\big(\mathbf{u}_{A,k} + \mathbf{u}_{A,k-1}\big) + \beta_{\mathrm{upw},k}\big(\tilde{w}_{\mathrm{eff},k}^+\mathbf{u}_{A,k-1} + \tilde{w}_{\mathrm{eff},k}^-\mathbf{u}_{A,k}\big)\Big], \qquad \left(\frac{\partial\mathbf{u}_{A,k}}{\partial t}\right)_{\mathrm{adv},z} = -\mathcal{T}_c\!\left(\frac{F_{z,k+1} - F_{z,k}}{\Delta z_{c,k}}\right)
\end{aligned} \tag{8.7d}
$$

`enable_scvt_ws3_vertical_momentum = true`（既定 false）では、親格子 SCVT の水平速度（`"a"` および `"ac"` モードの $\mathbf{u}_A$、`"c"` モードの辺法線速度 $u_C$）および界面鉛直速度 $w$ の鉛直移流において、上記の 1 次風上バイアス差分に替えて中点界面に対する非一様 3 点ラグランジュ 2 次上風再構成を用い（Wicker & Skamarock, 2002; Skamarock et al., 2012）、鉛直シア・上部対流圏ジェット・成層圏波動に対する過剰な数値鉛直拡散を低減する。内点層（$0 < k < N_z - 1$）では両界面をセル中心 CFL 制限速度 $\tilde{w}_{\mathrm{eff},c} = 0.5(\tilde{w}_{\mathrm{eff},u} + \tilde{w}_{\mathrm{eff},d})$ で同一方向に上風化し、任意の $\partial w/\partial z$ の下で $2\Delta z$ モード成長率を非正に抑える：

$$
\begin{aligned}
L_d &= \frac{0.5\,s_1 + s_2}{2(s_1 + s_2)}, \qquad L_u = \frac{0.5\,s_1 + s_2}{2\,s_2}, \qquad L_{u2} = 1 - L_d - L_u, \\
q_f &= L_d\,q_d + L_u\,q_u + L_{u2}\,q_{u2}, \\
\left(\frac{\partial q}{\partial t}\right)_{\mathrm{adv},z} &= -\frac{\tilde{w}_{\mathrm{eff},c}\,(q_{f,u} - q_{f,d})}{0.5(s_u + s_d)}
\end{aligned} \tag{8.7k}
$$

ここで $s_1$ は第 1 風上ノード $q_u$ と風下ノード $q_d$ を隔てる対象界面の鉛直間隔、$s_2$ は $q_u$ と第 2 風上ノード $q_{u2}$ の間隔であり、第 2 風上ノードが存在しない境界付近の界面では 2 点線形平均 $0.5(q_d + q_u)$ に切り替える。一様格子上では $(L_d, L_u, L_{u2}) = (3/8, 6/8, -1/8)$ に一致し、任意の非一様伸縮鉛直格子上で 2 次プロファイルを厳密に再現する。界面鉛直速度 $w$ はセル中心界面上で方向別クーラン上限 $0.45$ により同一ステンシルを適用し、水平速度は上限 $0.40$ および最下層（$k = 0$）・最上層（$k = N_z - 1$）の片側流入移流を適用する。

純粋共配置 `"a"` モード（`step_scvt_agrid_rk3_hevi`）では、各音波サブステップにおける質量および温位の水平流束を Rhie and Chow (1983) 型の 4 階圧力安定化辺速度（$\alpha_{\mathrm{RC}} = 1.0$）で駆動し、チェッカーボード型圧力・速度分離を排除する：

$$
u_{\mathrm{RC},e}^{(m+1)} = \mathcal{P}\big(\mathbf{u}_A^{(m+1)}\big)_e + \frac{\alpha_{\mathrm{RC}}\Delta t_{\mathrm{ac}}}{1 + \Delta t_{\mathrm{ac}}\gamma_{r,c}}\Big[\mathrm{pgf}_e^{(m)} - \mathcal{P}\big(\mathcal{R}_{\mathrm{exact}}(\mathrm{pgf}^{(m)})\big)_e\Big] \tag{8.7e}
$$

ハイブリッド `"ac"` モード（`step_scvt_ac_rk3_hevi`）では、$\mathcal{R}_{\mathrm{exact}}$ の線形性により、$n_{\mathrm{ac}}$ 回の音波ループ内ではスカラー法線速度 $u_{C,e}$ のみを（式 8.7a を用いて）更新し、RK3 各段の終端で $n_{\mathrm{ac}}$ サブステップ分の音波およびレイリースポンジ増分を閉形式の線形テレスコーピング和で $\mathbf{u}_A$ へ一括適用する（`_closed_form_ac_stage_u_xyz`）。同時に接平面 6 階超粘性（$c_{6,u} = 7.5\times 10^{-4}/\Delta t_{\mathrm{dyn}}$）および再構成された C-grid 2 階・4 階発散減衰（$D_C = \nabla_{\mathrm{SCVT}}\cdot u_C$）を付与する：

$$
\begin{aligned}
\alpha_k &= (1 + \Delta t_{\mathrm{ac}}\gamma_{r,c,k})^{-1}, \qquad S_{\Delta t,k} = \Delta t_{\mathrm{ac}}\sum_{m=1}^{n_{\mathrm{ac}}}\alpha_k^m, \\
\mathbf{u}_{A,k}^{\mathrm{stage}} &= \mathcal{T}_c\!\Big[\alpha_k^{n_{\mathrm{ac}}}\mathbf{u}_{A,k}^0 + S_{\Delta t,k}\mathbf{F}_{A,\mathrm{slow},k} + \mathcal{R}_{\mathrm{exact}}\big(u_{C,k}^{\mathrm{new}} - \alpha_k^{n_{\mathrm{ac}}}u_{C,k}^0 - S_{\Delta t,k}F_{C,\mathrm{slow},k}\big)\Big], \\
\mathcal{D}_{\mathbf{u}_A} &= c_{6,u}\,\Delta c_{\min}^6\,\big(\mathcal{T}_c\nabla_{\mathrm{SCVT}}^2\big)^3\mathbf{u}_A + \mathcal{R}_{\mathrm{exact}}\!\big(\nu_{\mathrm{div}}\nabla_e D_C - \nu_{4,\mathrm{div}}\nabla_e\nabla_{\mathrm{SCVT}}^2 D_C\big)
\end{aligned} \tag{8.7f}
$$

水平 Smagorinsky 混合の直後、総水混合比 $q_n$ に対して、離散ラプラシアンの符号反転辺（$L_1(q)_{c_0} L_1(q)_{c_1} < 0$）かつダウングラディエント流束（$F_e\,\Delta q_e < 0$）のみに作用する単調・質量保存 6 階フィルタ（`apply_scvt_monotone_qn_hyper6`, $c_{6,q} = 7.5\times 10^{-4}$, Xue, 2000）を適用し、単調な前線や雲境界を鈍らせずに発散・下降域の $2\Delta x$ 水蒸気縞を除去する。3 段 RK3 親格子力学ステップ $\Delta t_{\mathrm{dyn}}$ が完了した時点で 1 回のみ、`"ac"` モードは（i）滑らかな地衡流（$\mathcal{N}(\mathbf{u}_A) \approx \mathbf{0}$）を保存したまま C-grid 発散に不可視な $\ker(\mathcal{P})$ サブグリッドモードを抑制する 4 階零空間フィルタ（`_damp_agrid_checkerboard_nullspace`, $\alpha_{\mathrm{null}} = 0.06$）、および（ii）逐次双方向 Hodge–Helmholtz 回転・発散結合（`couple_ac_helmholtz`, $\gamma_{\mathrm{rot}} = 0.04$, $\gamma_{\mathrm{div}} = 0.12$）を実行し、$\Delta\zeta_v$ でセル発散を変えずに $u_C$ の回転成分を同期し、更新後の $u_C^{\mathrm{out}}$ で $\mathbf{u}_A$ の発散成分を同期する：

$$
\begin{aligned}
\mathcal{N}(\mathbf{u}_A) &= \mathbf{u}_A - \mathcal{R}_{\mathrm{exact}}\!\big(\mathcal{P}(\mathbf{u}_A)\big), \qquad \mathbf{u}_A \leftarrow \mathcal{T}_c\!\big(\mathbf{u}_A - \alpha_{\mathrm{null}}\,\mathcal{N}(\mathcal{N}(\mathbf{u}_A))\big), \\
\Delta\zeta_v &= \zeta_v\!\big(u_C - \mathcal{P}(\mathbf{u}_A)\big), \qquad u_{C,e}^{\mathrm{out}} = u_{C,e} - \gamma_{\mathrm{rot}}\,d_{\min}^2\,\frac{\Delta\zeta_{v_1(e)} - \Delta\zeta_{v_0(e)}}{\max(l_e,\ 100\ \mathrm{m})}, \\
\Delta D_c &= \nabla_{\mathrm{SCVT}}\cdot\big(\mathcal{P}(\mathbf{u}_A) - u_C^{\mathrm{out}}\big)_c, \qquad \mathbf{u}_{A,c}^{\mathrm{out}} = \mathcal{T}_c\!\Big(\mathbf{u}_{A,c} + \gamma_{\mathrm{div}}\,d_{\min}^2\,\mathcal{R}_{\mathrm{exact}}(\nabla_e \Delta D)_c\Big)
\end{aligned} \tag{8.7g}
$$

高層モデル（$z_{\mathrm{top}} \ge 68\ \mathrm{km}$）では、高度 $62\ \mathrm{km}$ 以高で滑らかに立ち上がる Sutherland の分子粘性則（上限 $40.0\ \mathrm{m^2\ s^{-1}}$）を $\mathbf{u}_A$ に作用させ、保存型増分三重対角ソルバ $(I + L)\Delta\mathbf{u}_A = -L\mathbf{u}_A$ と接平面射影 $\mathcal{T}_c$ により陰的に積分する：

$$
\mu_{\mathrm{dyn}}(T) = \frac{1.458\times 10^{-6}\,T^{3/2}}{T + 110.4}, \qquad w_{\mathrm{mol}}(z) = \sigma\!\left(\frac{z\ [\mathrm{km}] - 62.0}{4.0}\right), \qquad \nu_{\mathrm{mol}} = \min\!\left(\frac{\mu_{\mathrm{dyn}}(T)}{\max(\rho_d,\ 10^{-7})},\ 40.0\right)w_{\mathrm{mol}}(z) \tag{8.7h}
$$

### 8.3 埋め込み CRM の RK3–HEVI コア・高層リッド・単独 RCE モード (`src/aoba/crm.py`)

埋め込み CRM（二重周期 2D/3D Arakawa C-grid / Charney–Phillips、水平格子間隔 $\Delta x = \Delta y$ は `[grid] crm_dx` で設定・既定 $2\ \mathrm{km}$）は親格子と同一の RK3–HEVI 圧縮性 Euler 方程式を解く。水平運動量移流には 3 次 Wicker–Skamarock 上風バイアス流束差分法を用いる。運動量の鉛直移流には、Courant 数の上限を $0.45$ とした 1 次風上差分を用いる。この差分は $u$ と $v$ について、$\langle w\rangle = 0$ の層でも、水平平均風を数値拡散係数 $\langle|w|\rangle\,\Delta z/2$ で混ぜる。`enable_crm_ws3_vertical_momentum = true`（既定 false）では、$u$ と $v$ の鉛直移流にも 3 次の流束差分を用いる（最下端と最上端の内部界面では中心値、Courant 数の上限は同じ）。$\theta_m$ には 4 次中心＋$0.25$ 上風散逸を、全スカラー移流には 3D Zalesak FCT（水平・鉛直 4 次高次流束）を用いる。水平サブグリッド乱流には第 6.4 節の 3D Smagorinsky–Lilly SGS（軽量な背景数値粘性 $\nu_{\mathrm{bg}} = 0.001\,\Delta x\Delta y/10$ と陽的 CFL 拡散上限 $\nu_{\max} = 0.12 / [\Delta t_{\mathrm{sub}}(\Delta x^{-2} + \mathbb{I}_{N_y > 1}\Delta y^{-2})]$ を含む）を、鉛直乱流には第 6.3 節の MYNN 2.5 を適用する。

`enable_crm_rk3_tracer_transport = false` では、トレーサーの高次流束 $\mathbf{F}_H$ をステップ初めの値 $q^n$ から作り、Zalesak (1979) の単調性の制限をかける。中心差分の流束による前進 1 段の積分は、CRM の移動座標に対する風速 $U$ について約 $U^2\Delta t/2$ の負の拡散をもち、格子を横切って運ばれる波を強める。`enable_crm_rk3_tracer_transport = true`（3D CRM の既定 true。`crm_ny = 1` の 2D CRM では単段 Zalesak FCT に自動フォールバック）では、$\mathbf{F}_H$ を Wicker and Skamarock (2002) の RK3 の第 3 段で評価し、制限は負値だけを防ぐ:

$$
\begin{aligned}
\rho^{(s)} q^{(s)} &= \rho_d^{n} q^{n} - \frac{\Delta t}{4 - s}\,\nabla\!\cdot\mathbf{F}_H\big(q^{(s-1)}\big), \qquad \rho^{(s)} = \rho_d^{n} + \frac{\rho_d^{n+1} - \rho_d^{n}}{4 - s}, \qquad s = 1, 2, \quad q^{(0)} = q^{n}, \\
\rho_d^{n+1} q^{n+1} &= \rho_d^{n+1} q^{\mathrm{td}} - \Delta t\,\nabla\!\cdot\Big[C\,\Big(\mathbf{F}_H\big(q^{(2)}\big) - \mathbf{F}_L\big(q^{n}\big)\Big)\Big], \qquad q^{\max} = \infty, \quad q^{\min} = 0
\end{aligned} \tag{8.7j}
$$

ここで $\mathbf{F}_L$ は厳密保存型の水平クーラン排出係数 $c_{\mathrm{out}} = \min\!\big(1,\ \rho_d^n / [\Delta t\,\dot{m}_{\mathrm{out}}]\big)$ で制限された風上流束（強い鉛直シア下で 2 次元水平 CFL が 1 を超えた際の負値アンダーシュートと非保存クランプを防止し、$\mathrm{CFL}_h \le 1$ では恒等的に $1$ となる）、$q^{\mathrm{td}}$ は風上解、$C$ は Zalesak の補正係数である。カラム質量は丸め誤差の範囲で保存される。

高速平均風による水平移流 CFL 制約を緩和するため、サブサイクル前に各親カラムで厳密なガリレイ並進速度 $(\bar{u}_k, \bar{v}_k)$ を差し引き（水平 CFL が渦速度 $\mathbf{u}'_h = \mathbf{u}_h - \overline{\mathbf{u}}_h$ のみに依存するようにし）、積分後に復元する。次元整合コリオリ項は 3D のみ水平摂動風 $(u', v')$ に作用する（1D/2D では無効）。高高度上端（$z_{\mathrm{top}} > 36\ \mathrm{km}$）の SP 実行時は、CRM 力学・MYNN・雲微物理を $k_{\mathrm{top,crm}} = \min\{k : \zeta_{w,k} \ge 28\ \mathrm{km}\}$ までの `[0 : k_top_crm]`（64 層 $90\ \mathrm{km}$ 格子で $k_{\mathrm{top,crm}} = 44$, $\zeta_{w,44} = 28.011\ \mathrm{km}$）に限定し、剛体リッド $w_{k_{\mathrm{lid}}} = 0$、$z_{\mathrm{sb}} = \max(z_{\mathrm{lid}} - 7000\ \mathrm{m}, 0.72 z_{\mathrm{lid}})$ 以高の $7\ \mathrm{km}$ 2 乗型摂動限定レイリースポンジ（$\tau_{\mathrm{lid}} = 600\ \mathrm{s}$）、$k_{\mathrm{lid}}$ 以高の静穏親格子＋放射前進、およびスポンジ基底直下での解像された上向き重力波応力抽出 $\boldsymbol{\tau}_{\mathrm{lid}}$ を行う：

$$
\begin{aligned}
\gamma_{\mathrm{lid}}(\zeta) &= \frac{1}{\tau_{\mathrm{lid}}}\sin^2\!\left(\frac{\pi}{2}\operatorname{clamp}\!\left(\frac{\zeta - z_{\mathrm{sb}}}{z_{\mathrm{lid}} - z_{\mathrm{sb}}},\ 0,\ 1\right)\right), \\
\boldsymbol{\tau}_{\mathrm{lid}} &= \operatorname{clamp}\!\left(+\overline{\rho_d\,\mathbf{u}'_h w'}_{[k_{\mathrm{lid}}-4 : k_{\mathrm{lid}}-1]},\ -0.25,\ +0.25\right)\ [\mathrm{Pa}]
\end{aligned} \tag{8.7i}
$$

対流グレーゾーン（$N_x > 1$ または $N_y > 1$）において地表面浮力フラックス $B_{\mathrm{sfc}} > 0$ または蒸発フラックス $E_{\mathrm{sfc}} > 0$ が未解像の境界層サーマルを生成する際、共通の平均ゼロ・分散 1 の正規乱数空間場 $\eta_{i,j}$ を用いて最下層 8 層（鉛直重み $w_z = (1.0, 0.90, 0.80, 0.68, 0.55, 0.42, 0.30, 0.18)$）に自己消滅型 Deardorff (1970) の熱揺らぎと同期水蒸気揺らぎを付与し（厳密質量重み付き水平平均ゼロ $\overline{\rho_d\,\delta\theta'_m} = 0$, $\overline{\rho_d\,\delta q'_v} = 0$、かつ $q_n = q_v + q_c + q_i$ を更新）、暖かいサーマルが整合的に湿潤上昇流となるようにする：

$$
\begin{aligned}
w_* &= \big(\max(B_{\mathrm{sfc}}, 0)\,z_{\mathrm{ref}}\big)^{1/3}, \qquad \theta_* = \frac{\max(B_{\mathrm{sfc}}, 0)\,\theta_0 / g}{\max(w_*, 0.10)}, \qquad q_{v*} = \frac{\max(E_{\mathrm{sfc}}, 0)/\rho_{d,0}}{\max(w_*, 0.10)}, \\
f_{\mathrm{gz}} &= \frac{\Delta x_{\mathrm{eff}}^2}{\Delta x_{\mathrm{eff}}^2 + L_{\mathrm{th}}^2}, \qquad \Delta x_{\mathrm{eff}} = \max(\Delta x_{\mathrm{CRM}}, \Delta y_{\mathrm{CRM}}), \\
\sigma_{\theta} &= \max\!\Big(\min(1.6\,f_{\mathrm{gz}}\,\theta_*,\ 1.10\ \mathrm{K}) - \operatorname{std}_{2\times 2}(\theta'_{m,0}),\ 0\Big), \\
\sigma_{q_v} &= \max\!\Big(\min(1.2\,f_{\mathrm{gz}}\,q_{v*},\ 2.0\times 10^{-3}) - \operatorname{std}_{2\times 2}(q'_{v,0}),\ 0\Big)
\end{aligned} \tag{8.7b}
$$

ここで $z_{\mathrm{ref}} = 1000\ \mathrm{m}$、$\theta_0 = 300\ \mathrm{K}$、$L_{\mathrm{th}} = 1000\ \mathrm{m}$ であり、$\eta_{i,j}$ は標準化前に周期 $3\times 3$ ボックスフィルタで平滑化し、$\operatorname{std}_{2\times 2}$ は $2\times 2$ 局所平均後の水平標準偏差とする。夜間安定境界層（$B_{\mathrm{sfc}} \le 0$）、高解像度 LES 極限（$\Delta x_{\mathrm{CRM}} \to 0$）、および既に分解された CRM 熱・水蒸気分散が目標値に達したカラムでは自動的に停止する。単独周期 3D CRM 放射対流平衡実験ドライバ `step_coupled_crm_rce`（Wing et al., 2018; 既定 $S_0 = 551.58\ \mathrm{W\ m^{-2}}, \mathrm{CO}_2 = 400\ \mathrm{ppmv}$）も同一コード内に実装されている。

### 8.4 サブグリッド山岳ブロッキングおよび山岳重力波抵抗 (`src/aoba/orography.py`)

`Earth2014` から算出したサブグリッド山岳テンソル $(\mu, \psi, \gamma, \sigma)$（式 2.7）が有効地形条件 $\mu > 10\ \mathrm{m}$ かつ $\sigma > 10^{-4}$ を満たすセルにおいて、Lott and Miller (1997, Eqs. 7–22) の低層ブロッキング抗力と山岳内部重力波抵抗を計算する（臨界フルード数逆数 $H_{nc} = 0.50$, 抗力係数 $C_d = 1.00$, 発射係数 $G = 0.80$）。凝結物荷重を含む湿潤仮温位 $\theta_v$ から上下限付き浮力振動数平方 $N_k^2 \in [2.5\times 10^{-5}, 10^{-3}]\ \mathrm{s^{-2}}$ を求め、低層平均風 $(u_{\mathrm{low}}, v_{\mathrm{low}})$ と山岳主軸のなす角 $\Delta\psi = \theta_{\mathrm{wind}} - \psi$ および楕円異方性多項式 $(B(\gamma), C(\gamma))$ から方向因子 $D_{\mathrm{dir}}$ を構築する。無次元山岳高度 $H_n > H_{nc}$ のときブロッキング深さ $Z_b$ 以下の層に陰的ウェイク抗力を作用させる：

$$
\begin{aligned}
\theta_v &= \theta_m\,\frac{1 + \delta_v q_v - q_c - q_i}{\max\big(1 + (R_v/R_d)q_v,\ 1\big)}, \qquad N_k^2 = \operatorname{clamp}\!\left(\frac{g}{\theta_{v,k}}\frac{\partial\theta_v}{\partial z},\ 2.5\times 10^{-5},\ 10^{-3}\right)\ [\mathrm{s^{-2}}], \\
B(\gamma) &= 1 - 0.18\gamma - 0.04\gamma^2, \qquad C(\gamma) = 0.48\gamma + 0.30\gamma^2, \\
D_{\mathrm{dir}} &= \operatorname{clamp}\!\left(\sqrt{(B\cos^2\Delta\psi + C\sin^2\Delta\psi)^2 + (B - C)^2\sin^2\Delta\psi\cos^2\Delta\psi},\ 0.05,\ 1.5\right), \\
H_n &= \frac{2\mu N_{\mathrm{low}}}{U_{\mathrm{low}}}, \qquad Z_b = 2\mu\,\max\!\left(1 - \frac{H_{nc}}{H_n},\ 0\right), \\
r_{\mathrm{blk}} &= C_d\frac{\sigma}{2\mu}D_{\mathrm{dir}}\sqrt{\frac{Z_b - z_{\mathrm{rel}}}{z_{\mathrm{rel}} + \mu}}\,|\mathbf{u}|, \qquad \left(\frac{\partial\mathbf{u}}{\partial t}\right)_{\mathrm{blk}} = -\frac{r_{\mathrm{blk}}}{1 + \Delta t\,r_{\mathrm{blk}}}\,\mathbf{u}
\end{aligned} \tag{8.8}
$$

残余の有効山岳高さ $h_{\mathrm{wave}} = \max(2\mu - Z_b, 0)$ からグレーゾーン減衰係数 $f_{\mathrm{gz,og}}(\Delta x) = (\Delta x / L_{0,\mathrm{og}})^2 / [1 + (\Delta x / L_{0,\mathrm{og}})^2]$（$L_{0,\mathrm{og}} = 25\ \mathrm{km}$、$G_{\mathrm{eff}} = f_{\mathrm{gz,og}}(\Delta x)\,G$ を介して $k_{\mathrm{wave}}, \tau_{\mathrm{launch}}, \tau_{\mathrm{sat}}$ に適用；`enable_oro_gwd` で制御）を乗じた山岳重力波運動量フラックス $\tau_{\mathrm{launch}}$ を上方へ伝播させ、Lindzen 飽和限界 $\tau_{\mathrm{sat},k}$、**開放上端放射境界条件**（$\tau_{N_z} = \tau_{N_z - 1}$、残存波動が最上層へ偽抗力を落とさず領域外へ自由放射する）、および 1 ステップ射影風速オーバーシュート上限 $|\Delta\mathbf{u}_{\mathrm{wave}}| \le 0.8\,u_{\mathrm{proj},c}/\Delta t$ を適用する。さらに地形性および非地形性重力波抵抗（$\dot{\mathbf{u}}_{\mathrm{GWD}}$）の運動エネルギー散逸加熱を親格子 RK3–HEVI 積分の直前に $\theta_m$ へ還元する（Boville & Bretherton, 2003, Eq. 5; Shaw & Shepherd, 2007）：

$$
\begin{aligned}
k_{\mathrm{wave}} &= G\,\frac{\sigma}{4\mu}\,D_{\mathrm{dir}}, \qquad \tau_{\mathrm{launch}} = f_{\mathrm{gz,og}}(\Delta x)\,\rho_{\mathrm{low}}\,k_{\mathrm{wave}}\,N_{\mathrm{low}}\,U_{\mathrm{low}}\,h_{\mathrm{wave}}^2, \\
\tau_{\mathrm{sat},k} &= H_{nc}^2\,\frac{\bar{\rho}_k\,k_{\mathrm{wave}}\,u_{\mathrm{proj}}^3}{N_k}, \qquad \tau_{N_z} = \tau_{N_z - 1}, \qquad \left(\frac{\partial\mathbf{u}}{\partial t}\right)_{\mathrm{wave},k} = -\min\!\left(\frac{\tau_k - \tau_{k+1}}{\rho_{d,k}\Delta z_k},\ \frac{0.8\,u_{\mathrm{proj},c}}{\Delta t}\right)\hat{\mathbf{u}}, \\
\Delta e_{\mathrm{GWD}} &= \max\!\Big(\frac{1}{2}\big(|\mathbf{u}_c|^2 - |\mathbf{u}_c + \Delta t\,\dot{\mathbf{u}}_{\mathrm{GWD}}|^2\big),\ 0\Big), \qquad \Delta\theta_{m,\mathrm{GWD}} = \min\!\left(\frac{\Delta e_{\mathrm{GWD}}}{c_{pd}},\ 2.0\right)\frac{1 + (R_v/R_d)q_v}{\max(\Pi,\ 0.005)}
\end{aligned} \tag{8.9}
$$

サブグリッド地形分散が非等方な尾根軸を横切る SCVT エッジ（`compute_cross_ridge_edge_barrier`, `src/aoba/orography.py`）では、$\bar{h}_e = 2\max(\sigma_{c_0}, \sigma_{c_1}) > 100\ \mathrm{m}$ の条件下で分流高度 $Z_{b,e}$ 以下の法線エッジ風 $u_e$ に対して、無条件縮小な陰的ブロッキング層抵抗（$c_{\mathrm{bar}} = 1.5$, $\tau_{\mathrm{bar}} = 900\ \mathrm{s}$、グレーゾーン減衰係数 $f_{\mathrm{gz,og}}(d_{c,e})$ および地形主勾配軸 $\psi_e$ との整列係数 $\chi_{\perp,e}$ 付き）を作用させる：

$$
\begin{aligned}
f_{\mathrm{gz,og}}(d_{c,e}) &= \frac{(d_{c,e}/L_{0,\mathrm{og}})^2}{1 + (d_{c,e}/L_{0,\mathrm{og}})^2}, \qquad \chi_{\perp,e} = (1 - \gamma_e) + \gamma_e\cos^2(\theta_{n,e} - \psi_e), \\
\sigma_e &= \max(\sigma_{c_0}, \sigma_{c_1}), \qquad \bar{h}_e = 2\sigma_e, \qquad z_{\mathrm{frac},k,e} = \operatorname{clamp}\!\left(\frac{Z_{b,e} - z_{\mathrm{rel},k,e}}{\max(Z_{b,e} + 0.25\,\bar{h}_e,\,50\ \mathrm{m})},\ 0,\ 1\right), \\
r_{\mathrm{bar},k,e} &= \mathbb{I}[\bar{h}_e > 100\ \mathrm{m}]\,\frac{c_{\mathrm{bar}}}{\tau_{\mathrm{bar}}}\,f_{\mathrm{gz,og}}(d_{c,e})\,\chi_{\perp,e}\,z_{\mathrm{frac},k,e}, \\
\left(\frac{\partial u}{\partial t}\right)_{\mathrm{bar},k,e} &= -\frac{r_{\mathrm{bar},k,e}}{1 + \Delta t\,r_{\mathrm{bar},k,e}}\,u_{k,e}
\end{aligned} \tag{8.9a}
$$

ここで $\gamma_e$ はエッジ平均サブグリッド地形非等方度、$\theta_{n,e}$ はエッジ $e$ の単位法線方位角、$\psi_e$ は粗い側隣接セルの主勾配軸、$Z_{b,e}$ はエッジ上のブロッキング層厚である。

### 8.5 地図不要の非地形性重力波抵抗 (`src/aoba/gravity_wave.py`)

`enable_nonoro_gwd = true` 時、グレーゾーン減衰係数 $f_{\mathrm{gz,ng}}(\Delta x) = (\Delta x / L_{0,\mathrm{ng}})^2 / [1 + (\Delta x / L_{0,\mathrm{ng}})^2]$（$L_{0,\mathrm{ng}} = 50\ \mathrm{km}$）を適用し、緯度依存テーブルを一切用いず 2 種の物理波源（Charron & Manzini, 2002; Beres et al., 2004, 2005; Richter et al., 2010）から $N_{\mathrm{bins}} = 17$ 位相速度ビン（$c_m \in [-60, +60]\ \mathrm{m\ s^{-1}}$、刻み $\Delta c = 7.5\ \mathrm{m\ s^{-1}}$、代表水平波数 $k_h = 1.8\times 10^{-5}\ \mathrm{m^{-1}}$）の重力波スペクトルを発射する：

1. **前線・等方背景起源（$650\ \mathrm{hPa}$ 付近）**：隣接セル風を極ねじれのない局所 3 次元デカルト接平面へ射影したうえで（`_compute_scvt_frontogenesis`）Gauss–Green 水平勾配から 2D 前線生成関数 $F$（Hoskins, 1982）を評価し、$F > 0.5 F_{\mathrm{th}}$（$F_{\mathrm{th}} = 1.0\times 10^{-12}\ \mathrm{K^2\ m^{-2}\ s^{-1}}$）の前線域で方向性ガウススペクトル（$\tau_{0,\mathrm{front}} = 2.2\times 10^{-3}\ \mathrm{Pa}$、幅 $\sigma_{\mathrm{fr}} = 30\ \mathrm{m\ s^{-1}}$、間欠効率 $c_{\mathrm{sat}} = 0.68$、振幅 $A_{\mathrm{fr}}$）を発射するとともに、全球一様な等方 4 方位背景スペクトル（$\tau_{0,\mathrm{bg}} = 0.35\times 10^{-3}\ \mathrm{Pa}$; Scinocca, 2003; Orr et al., 2010）を重畳する。発射高度で $|c_m - u_{\mathrm{src}}| \le 2\ \mathrm{m\ s^{-1}}$ のビンを零とし、東西・南北各軸の総応力が厳密一致するよう規格化する：

$$
\begin{aligned}
F &= -\theta_x^2 u_x - \theta_y^2 v_y - \theta_x\theta_y(v_x + u_y), \qquad A_{\mathrm{fr}} = \mathbb{I}[F > 0.5 F_{\mathrm{th}}]\,\sigma\!\left(2.5\,\frac{F - F_{\mathrm{th}}}{F_{\mathrm{th}}}\right), \\
G_m^{\mathrm{axis}} &= \mathbb{I}[|c_m - u_{\mathrm{src}}| > 2]\,\exp\!\left(-\frac{(c_m - u_{\mathrm{src}})^2}{2\sigma_{\mathrm{fr}}^2}\right), \\
\tau_{0,\mathrm{ew}}(c_m) &= \big(\tau_{0,\mathrm{bg}} + \tau_{0,\mathrm{front}} A_{\mathrm{fr}}\cos^2\Delta\varphi\big)\frac{G_m^{\mathrm{ew}}}{\sum_{m'}G_{m'}^{\mathrm{ew}}}, \qquad \tau_{0,\mathrm{ns}}(c_m) = \big(\tau_{0,\mathrm{bg}} + \tau_{0,\mathrm{front}} A_{\mathrm{fr}}\sin^2\Delta\varphi\big)\frac{G_m^{\mathrm{ns}}}{\sum_{m'}G_{m'}^{\mathrm{ns}}}
\end{aligned} \tag{8.10}
$$

2. **対流起源（CRM 対流加熱 $Q_{\mathrm{conv}}$）**：加熱層厚 $h_d \in [1, 16]\ \mathrm{km}$ および平均浮力振動数 $N_h$ から位相速度幅 $\sigma_c$ およびフラックス振幅 $\tau_{\mathrm{scale}}$（$\tau_{0,\mathrm{conv}} = 2.0\times 10^{-3}\ \mathrm{Pa}$, $Q_{\mathrm{ref}} = 2.0\times 10^{-4}\ \mathrm{K\ s^{-1}}$, 対流波動生成効率 $\epsilon_{\mathrm{conv}} = 0.25$）を定め、東西・南北両軸に規格化レイリー型スペクトル $S_m$ を対流加熱層頂部 $k_{\mathrm{top}}$ から発射する：

$$
\begin{aligned}
\sigma_c &= \operatorname{clamp}\!\left(\frac{N_h h_d}{\pi},\ 10,\ 60\right)\ [\mathrm{m\ s^{-1}}], \qquad \tau_{\mathrm{scale}} = \tau_{0,\mathrm{conv}}\,\min\!\left(\frac{Q_{\max}}{Q_{\mathrm{ref}}},\ 4\right)^2, \\
x_m &= \frac{|c_m - u_{\mathrm{src}}|}{\sigma_c}, \qquad S_m = x_m\,\exp\!\left(-\frac{x_m^2}{2}\right), \qquad \tau_{0,\mathrm{conv}}^{\mathrm{axis}}(c_m) = \frac{1}{2}\epsilon_{\mathrm{conv}}\tau_{\mathrm{scale}}\,\frac{S_m}{\sum_{m'} S_{m'}}
\end{aligned} \tag{8.11}
$$

各ビンは上方へ伝播し、臨界層（$(c_m - u_{w,k}) s_m \le 2\ \mathrm{m\ s^{-1}}$）で全吸収、またはスペクトルビン正規化・ドップラー拡がり広帯域飽和限界 $\tau_{\mathrm{sat},k}(c_m)$（$c_{\mathrm{ds}} = 26\ \mathrm{m\ s^{-1}}$; Hines, 1997; Scinocca, 2003）で砕波減衰し、開放上端放射境界条件、ビン別臨界層減速上限 $|a_{m,k}| \le |c_m - u_k| / (2\Delta t)$、および総傾向上限 $a_{\max,\mathrm{NGWD}} = 1.157\times 10^{-3}\ \mathrm{m\ s^{-2}}$（$100\ \mathrm{m\ s^{-1}\ d^{-1}}$）のもとで運動量を付与する：

$$
\begin{aligned}
\hat{c}_{\mathrm{eff}} &= \frac{|c_m - u_{w,k}|}{1 + |c_m - u_{w,k}| / c_{\mathrm{ds}}}, \qquad \tau_{\mathrm{sat},k}(c_m) = \frac{k_h}{2(N_{\mathrm{bins}} - 1)}\,\frac{\rho_{w,k}}{N_{w,k}}\,\hat{c}_{\mathrm{eff}}^3, \\
\left(\frac{\partial u}{\partial t}\right)_{\mathrm{GWD},k} &= \operatorname{clamp}\!\left(\mathrm{eff}_{\mathrm{gw}}\sum_{m=1}^{N_{\mathrm{bins}}}\operatorname{clamp}\!\left(\frac{s_m\max(\tau_{\mathrm{in},m} - \tau_{\mathrm{out},m},\ 0)}{\rho_{d,k}\Delta z_{c,k}},\ -\frac{|c_m - u_k|}{2\Delta t},\ \frac{|c_m - u_k|}{2\Delta t}\right),\ -a_{\max,\mathrm{NGWD}},\ +a_{\max,\mathrm{NGWD}}\right)
\end{aligned} \tag{8.12}
$$

3. **SP-CRM 上端の重力波運動量フラックス接続（$k > k_{\mathrm{top,CRM}}$）**：埋め込み CRM の上端が親格子より低い場合（`crm_z_top < z_top`）、スポンジ層下端で解像された非静水圧上向き擬運動量フラックス $(\tau_{x,\mathrm{lid}}, \tau_{y,\mathrm{lid}}) = +\overline{\rho_d(\mathbf{u}' w')}$ を効率 $\epsilon_{\mathrm{conv}} = 0.25$ とともに親格子上層 $k > k_{\mathrm{top,CRM}}$ へ（$\partial_t\bar{\mathbf{u}} = -\rho_d^{-1}\partial_z\boldsymbol{\tau}$）Lindzen 砕波飽和則に基づき保存伝播させる：

$$
(\tau_{x,\mathrm{lid}}, \tau_{y,\mathrm{lid}}) = +\overline{\rho_d(\mathbf{u}' w')}\big|_{k_{\mathrm{lid}}}, \qquad \tau_{\mathrm{sat,lid},k} = \frac{k_h}{2}\,\frac{\rho_{w,k}}{N_{w,k}}\,\hat{c}_{\mathrm{rel},k}^3 \tag{8.12b}
$$

ここで固有位相速度包絡は $\hat{c}_{\mathrm{rel},k} = \max(24.0 - (u_{\mathrm{proj},k} - u_{\mathrm{lid}}), 0)$ とし、最上 3 層スポンジでの残存フラックス完全吸収により上端運動量フラックスをゼロへ閉じ、解像 SP リッド波フラックスを供給するカラムでは `sp_gw_mask` によりパラメタライズド Beres 対流 GWD を自動抑止して二重計上を防ぐ：

$$
\hat{c}_{\mathrm{rel},k} = \max\!\big(24.0 - (u_{\mathrm{proj},k} - u_{\mathrm{lid}}),\ 0\big), \qquad \tau_{\mathrm{lid},k}^{\mathrm{eff}} = \epsilon_{\mathrm{conv}}\,|\boldsymbol{\tau}_{\mathrm{lid}}|, \qquad Q_{\mathrm{conv,Beres}} = (1 - \mathrm{sp\_gw\_mask})\,Q_{\mathrm{conv}} \tag{8.12c}
$$

### 8.6 超パラメタリゼーション結合・対流運動量輸送・単独全球 CRM 切替 (`src/aoba/coupled_model.py`, `src/aoba/turbulence.py`)

`enable_superparam = true` 時、親格子力学傾向 $(\partial\theta_m/\partial t)_{\mathrm{LS}}, (\partial q_n/\partial t)_{\mathrm{LS}}$ で強制しながら CRM を `n_crm_dyn_substeps` 回（既定 $12\times 60\ \mathrm{s}$）積分し、熱力学ラチェット誤差を完全に防ぐ**厳密質量加重平均**で親格子へ同期する。同時に、CRM 領域平均風と親格子風の差を式 (2.6) でエッジ風速 $u_e$ へ射影し、次ステップの Beres 重力波駆動用に対流加熱率 $Q_{\mathrm{conv}}$ を診断する。2D カーテン CRM（`crm_ny = 1`, `crm_nx > 1`）では水平閉じ込めとコリオリ射影により異方的なドメイン平均対流運動量輸送（CMT）が過剰成長し得るため、`enable_2d_crm_cmt = false`（既定）のときは非静水圧サブステップ後のドメイン平均風を MYNN レベル 2.5 境界層緩和後の基準風速 $(\bar{u}_{\mathrm{mynn}}, \bar{v}_{\mathrm{mynn}})$ へ厳密に戻し、内部渦擾乱 $(\mathbf{u}', w')$・地表面応力抵抗 $(\tau_x, \tau_y)$・CRM 上端重力波フラックスおよび完全 3D CRM（`crm_ny > 1`）の CMT はそのまま保持する：

$$
\begin{aligned}
\rho_{d,\mathrm{host}} &= \overline{\rho_{d,\mathrm{crm}}}, \qquad \phi_{\mathrm{host}} = \frac{\overline{\rho_{d,\mathrm{crm}}\phi_{\mathrm{crm}}}}{\max(\overline{\rho_{d,\mathrm{crm}}},\ 10^{-5})}, \qquad \phi \in \{\theta_m, q_n, q_p, q_v, q_c, q_i\}, \\
Q_{\mathrm{conv}} &= \max\!\left(\frac{\theta_m^{\mathrm{post}} - \theta_m^{\mathrm{pre}}}{\Delta t}\,\Pi - \overline{Q_{\mathrm{rad}}},\ 0\right)
\end{aligned} \tag{8.13}
$$

2D カーテン CRM（`crm_ny = 1`, `crm_nx > 1`）における全球方向の系統的異方性を除去するため、`crm_orientation_mode` により各親セルに東向き反時計回り方位角 $\phi_i$ を設定できる（`"fixed"`：$\phi_i = 0$、`"random"`：黄金比数列により空間一様な決定論的擬似乱数角 $\phi_{\mathrm{rand},i} \in [0, \pi)$ を付与する Hannah et al., 2020 の手法、`"shear"` *(既定)*：局所 $1\text{–}6\ \mathrm{km}$ AGL 鉛直風シアー $(\Delta\bar{u}, \Delta\bar{v}) = (\bar{u}_{4.5\text{–}6.5\ \mathrm{km}} - \bar{u}_{0.3\text{–}1.5\ \mathrm{km}},\ \bar{v}_{4.5\text{–}6.5\ \mathrm{km}} - \bar{v}_{0.3\text{–}1.5\ \mathrm{km}})$ へ弱シアー時 $0.5\ \mathrm{m\ s^{-1}}$ 黄金比タイブレーカー付きで動的整列させる Grabowski, 2004 および Tulich, 2015 の手法）。CRM 水平風・親格子風・地表面応力は直交回転行列 $\mathbf{R}(\phi_i)$ により 2D コリオリ回転不変性を保ったままカーテン座標系へ変換され、出力の運動量傾向と上端重力波フラックスは逆回転 $\mathbf{R}(-\phi_i)$ により地理座標へ戻される：

$$
\begin{aligned}
\phi_{\mathrm{rand},i} &= \pi\big((i + 1)\varphi_g \bmod 1\big), \qquad \phi_{\mathrm{shear},i} = \operatorname{atan2}\!\big(\Delta\bar{v}_i + 0.5\sin\phi_{\mathrm{rand},i},\ \Delta\bar{u}_i + 0.5\cos\phi_{\mathrm{rand},i}\big), \\
\mathbf{u}_{\mathrm{curt}} &= \begin{pmatrix}\cos\phi_i & \sin\phi_i \\ -\sin\phi_i & \cos\phi_i\end{pmatrix}\begin{pmatrix}u_E \\ v_N\end{pmatrix}
\end{aligned} \tag{8.13b}
$$

ここで $\varphi_g = (\sqrt{5} - 1)/2$ である。さらに `enable_conv_cmt = true` かつ 2D 異方 CMT を無効化した状態（`enable_2d_crm_cmt = false`）では、教師 CRM 列と OSSP 代理生徒列の双方が親格子上で合流した直後に等方性下勾配対流運動量輸送（`compute_convective_momentum_transport`; Gregory, Kershaw & Inness, 1997; Wu & Yanai, 1994）を統一適用する。降水または雲凝結水ゲート $g_{\mathrm{moist}}$ および高度テーパ $w_{\mathrm{alt}}(z_{\mathrm{rel}})$（$0.3\text{–}17\ \mathrm{km}$）のもとで自由対流圏対流加熱率 $Q_{\mathrm{conv}}$ と静的安定度から補償下降質量流束 $M_c(z)$（鉛直 `[0.25, 0.50, 0.25]` 平滑・上限 $0.25\ \mathrm{kg\ m^{-2}\ s^{-1}}$）を求め、トランク静的安定度（$1\text{–}4.5\ \mathrm{km}$ AGL, $\Gamma_{\mathrm{eff}} \ge 1.5\times 10^{-3}\ \mathrm{K\ m^{-1}}$）に基づく高度 $2\ \mathrm{km}$ 未満への線形流入ランプと結合し、列水平運動量を厳密保存するゼロフラックス増分陰的 3 重対角ソルバ（$K_{m,\mathrm{CMT}} \le 200\ \mathrm{m^2\ s^{-1}}$）および Boville and Bretherton (2003, Eq. 5) の厳密離散運動エネルギー散逸加熱を $\theta_m$ へ還元する：

$$
\begin{aligned}
g_{\mathrm{moist}} &= \operatorname{clamp}\!\left(\max\!\left(\frac{P_{\mathrm{tot}}}{10^{-5}},\ \frac{\mathrm{CWP}}{0.05}\right),\ 0,\ 1\right), \qquad w_{\mathrm{alt}}(z_{\mathrm{rel}}) = \operatorname{clamp}\!\left(\frac{z_{\mathrm{rel}} - 300}{500},\ 0,\ 1\right)\operatorname{clamp}\!\left(\frac{17000 - z_{\mathrm{rel}}}{3000},\ 0,\ 1\right), \\
M_c(z) &= \min\!\left(\frac{\rho_d Q_{\mathrm{conv}} w_{\mathrm{alt}} g_{\mathrm{moist}}}{\max(\Pi\,\partial_z\theta,\ 2.5\times 10^{-3})},\ 0.25\right), \qquad M_{c,\mathrm{int}} = \max\!\left(\overline{M}_c,\ M_{c,\mathrm{trunk}}\min\!\left(\frac{z}{2000},\ 1\right)\mathbf{1}_{z<2000}\right), \\
L_{\mathrm{CMT}} &= \operatorname{clamp}\!\left(\sum_{M_c > 5\times 10^{-4}}\Delta z_c,\ 500,\ 3500\right)\ [\mathrm{m}], \qquad K_{m,\mathrm{CMT}} = \min\!\left((1 - C_{\mathrm{pg}})\,\frac{M_{c,\mathrm{int}}}{\rho_d}\,L_{\mathrm{CMT}},\ 200\right), \\
\frac{\partial \mathbf{u}_h}{\partial t}\Big|_{\mathrm{CMT}} &= \frac{1}{\rho_d}\frac{\partial}{\partial z}\!\left(\rho_d K_{m,\mathrm{CMT}}\frac{\partial \mathbf{u}_h}{\partial z}\right), \\
\Delta E_{\mathrm{fric},k} &= \frac{1}{2}m_k\big((\Delta u_k)^2 + (\Delta v_k)^2\big) + \frac{1}{2}f_{c,k-1/2}\big|\Delta_z\mathbf{u}_{k-1/2}^{n+1}\big|^2 + \frac{1}{2}f_{c,k+1/2}\big|\Delta_z\mathbf{u}_{k+1/2}^{n+1}\big|^2, \\
\Delta\theta_{m,\mathrm{CMT},k} &= \operatorname{clamp}\!\left(\frac{\Delta E_{\mathrm{fric},k}}{c_{pd} m_k},\ 0,\ 1\right)\frac{1 + (R_v/R_d)q_{v,k}}{\max(\Pi_k,\ 0.005)}
\end{aligned} \tag{8.13c}
$$

ここで $C_{\mathrm{pg}} = 0.40$（`cmt_pg_factor`）は積雲内水平圧力傾度による運動量減衰係数、$f_{c,k\pm 1/2}$ は離散三重対角界面拡散コンダクタンスである。

`enable_superparam = false` とすると埋め込み CRM を $1\times 1$ へ縮退させ、SP グレーゾーン発散減衰を無効化し（$\nu_{\mathrm{div,SP}} = 0$, $\nu_{4,\mathrm{div}} = 0.0022\,d_{\min}^4/\Delta t_{\mathrm{dyn}}$）、$1.30\max|w| > 1.5\ \mathrm{m\ s^{-1}}$ で積雲解像型鉛直 CFL 親格子サブステップ制限を有効化し、2 モーメント 6 種水物質（`q_r, q_s, q_g, n_r, n_s, n_g, n_c, n_i`）を 3 次元 SCVT 親格子上で直接バッチ Zalesak FCT＋対流 Smagorinsky 混合により移流し、サブグリッド乱流エネルギー補強鉛直速度 $w_{\mathrm{eff}} = \max(w_c, 0) + 0.7\sqrt{\frac{1}{2}\mathrm{QKE}}$ を用いて親格子柱上で直接 MYNN レベル 2.5 と雲微物理を積分し（等方 CMT は $\overline{d}_e > 10\ \mathrm{km}$ のみ適用）、単独全球 SCVT 非静力学クラウド解像シミュレーション（GCRM）を実行する。

| 結合モード (`enable_superparam`) | 構造 | 利点 | 制約・留意点 |
| :--- | :--- | :--- | :--- |
| `true` *(既定：超パラメタリゼーション SP)* | 全球 SCVT 親格子（G3–G6、標準構成 G6）＋各セル内埋め込み CRM（任意 `crm_dx`、既定 $2\ \mathrm{km}$）＋MAML | 数十年〜数百年の多世紀気候積分を単一 GPU で実行しつつ、積雲パラメタリゼーションなしで深い対流・MJO・日周対流・サブグリッド陸面不均一性を陽的に表現できる。 | 2D カーテン（`crm_ny=1`）では CRM 内の 3 次元回転力学・メソ対流系回転が簡略化され、親セル間の直接的なサブグリッド水平伝播は親格子平均場を介する。 |
| `false`（単独全球雲解像 GCRM） | 埋め込み CRM なし・全球 SCVT 格子単体 | 親–子スケール分離や周期境界仮定が一切存在せず、高解像度格子（G8–G10 相当）で全球の対流・前線・地形流を連続 3 次元解像できる。 | 対流を陽的に解像するには水平格子幅 $\le 4\text{–}10\ \mathrm{km}$ が必要となり、粗い格子（G3–G6）で単独実行すると格子スケール対流が過大または遅延する。 |

### 8.7 オンライン代理超パラメタリゼーション（Online Surrogate Superparameterization, OSSP; `src/aoba/crm_self_distill.py`, `src/aoba/lightning_explicit.py`)

`enable_crm_self_distill = true` および `enable_rad_self_distill = true` のとき、AOBA はオンライン代理超パラメタリゼーション（OSSP）を有効化し、デタッチ滞在型 `SparseCRMPool` 内の空間層化ローテーションおよび高エピステミック不確実性（OOD）選択によって抽出した教師親セル（`1 / crm_distill_stride`、既定ストライド `1280`、滞在 `dwell_steps = 60`）のみで本物の 2D/3D CRM、厳密 ICA / 3D-TICA 放射伝達、および陽的・診断的発雷を実行し、全親格子カラムを GPU リング・リザーバ再生バッファ（`[-100, 100]` にクランプした `float16` 格納および対応環境での `bfloat16` AMP）付きオンライン学習 2 ヘッド残差 MLP（`CRMSelfDistillNet`, `RadSelfDistillNet`, `LightningSelfDistillNet`）で均質に前進させる。全 OSSP 代理モデルは 4 つの設計不変条件を満たす：（1）事後的な乗算・加算バイアス／ゲイン補正係数の排除、（2）新規気候・強制力変化に対する 2–4 週間での適応とリスタートを跨ぐ持続的な長期記憶（層化・リザーバ再生）、（3）厳密保存則と熱力学実行可能条件のみに限定したクロージャ、（4）クロージャ内の恣意的パラメタリゼーション閾値・調整指数の排除。`[ossp]` セクションは `enable_async_teacher_crm`, `async_teacher_stride = 1`, `crm_distill_closure_version = 80` を管理し、チェックポイントは強制力シグネチャ（`forcing_sig`：$\mathrm{CO}_2$, $\mathrm{CH}_4$, エアロゾル変化時にリザーバと重みを保持したまま直近リングのみを消去し RMSE トリガを上げる）および `ck_ver >= 59` からのウォーム転送に対応する。教師セル選定は晴天マスクで CRM を停止する仕組みではなく、晴天セルも空間層化ローテーションに含まれて乾燥境界層サーマルおよび雲発生過程をカバーし（`enable_crm_self_distill = false` の標準 SP では全セルで CRM を実行）、OOD 不確実性枠が対流活発域へ追加の CRM 計算を集中させる。事前学習済み重みを持たないため、惑星気候・古気候・急激な放射強制変化にも実行中に自律適応する。

#### 8.7.1 ニューラルネットワーク構造・特徴量正規化・MAML 空間ヘッド

1. **対流代理モデル（`CRMSelfDistillNet` および `SubgridSpatialHead`）**：
   `CRMSelfDistillNet` は $D_{\mathrm{in}}^{\mathrm{conv}} = 17 N_z + 23$ 次元（$N_z = 64$ で $1111$ 次元）の地図情報フリー無次元特徴量を受け取る。内訳は 17 本の鉛直プロファイル（`extract_crm_distill_features`: $(T_{li}-250)/50$, $0.4(\ln p - 10)$, $(\theta_l - 320)/80$, $\ln(1 + 10^3 q_n)$, 格子平均過飽和過剰量 $\ln(1 + 10^3 \max(q_n - q_{\mathrm{sat}}(T_{li}), 0))$, 混相液相分率 $\omega(T_{li}) = \operatorname{clamp}((T_{li} - T_{\mathrm{ice,all}})/(T_{\mathrm{liq,all}} - T_{\mathrm{ice,all}}), 0, 1)$, $\ln(1 + 10^3 q_p)$, $q_n / q_{\mathrm{sat}}(T_{li})$, $u/30$, $v/30$, $\Delta t\,\dot{\theta}_{m,\mathrm{LS}}$, $\Delta t\,\dot{q}_{n,\mathrm{LS}}\cdot 10^3$, $0.1\cdot 86400\,Q_{\mathrm{rad}}$, $\ln(2\times 10^{-3}\Delta z_c)$, エアロゾル CCN 濃度 $N_{\mathrm{CCN,aero}}$, 鉱物ダスト $q_{\mathrm{dust}}$, 黒色炭素 INP 強化項 $f_{\mathrm{BC,INP}}$）、7 個の親格子・地表面基本スカラー（$\mathrm{SHF}/200$, $\mathrm{LHF}/200$, $2 u_*$, $5 \tau_x$, $5 \tau_y$, $\mathbb{I}_{\mathrm{ocean}}$, $|f_{\mathrm{cor}}|\cdot 10^4$）、および 16 個のサブグリッド空間構造・対流記憶スカラー（`compute_subgrid_structure_features`）である。構造ブロックの第 0–11 列は回転・並進不変な 2 次元周期タイル不均一性統計（$\mathrm{SHF}, \mathrm{LHF}, T_{\mathrm{rad}}$ の標準偏差・周期最近接 Moran's $I \in [-1, 1]$・$\ln(1 + L_{\mathrm{patch,km}})$［ただし $L_{\mathrm{patch}} = \sqrt{2\,\mathrm{Var}(\phi)/\langle|\nabla\phi'|^2\rangle_{\mathrm{iso}}}$］、$\rho(\mathrm{SHF}, \mathrm{LHF})$、および $\alpha_{\mathrm{vis}}$ の標準偏差と Moran's $I$）を符号化し、第 12–15 列は教師・生徒で厳密共通な 4 個の予報型対流記憶特徴量 $(0.15 M_{p,\mathrm{fast}}, 0.15 M_{p,\mathrm{slow}}, 200 M_{B,\mathrm{slow}}, 200(B_{\mathrm{sfc}}^+ - M_{B,\mathrm{slow}}))$ を格納する。密結合入力射影 `Linear(17 N_z + 23, H) -> SiLU`（`crm_distill_hidden_dim` 既定 $H = 256$）に続く 2 段の事前活性化残差ブロック $h \leftarrow h + W_2\,\mathrm{SiLU}(W_1\,\mathrm{LN}(h))$ が、ほぼゼロ初期化された独立な 2 本の線形ヘッド `head_a`, `head_b`（出力次元 $10 N_z + 3$、$N_z = 64$ で $643$：10 本のプロファイルロジット $r_0\text{–}r_9$＋落下速度 $\beta_{\mathrm{sed}}$・降雪分率 $f_{\mathrm{snow}}$・降水面積率 $f_{\mathrm{prec}}$ の 3 スカラーロジット）へ分岐し、推論時は `sigmoid`/`softplus` 前の生ロジット平均に伴う凸 Jensen 収縮を避けて学習・推論を厳密整合させるため保存クロージャを `head_a` 上で評価し、ヘッド間差 `|head_a - head_b|` からエピステミック不確実性を診断する。
   結合される `SubgridSpatialHead` はサイズ不変の FiLM 変調周期 2D 畳み込みネットワーク（`c_hid = 16`）であり、`film(h)`（$\gamma, \beta \in \mathbb{R}^{16}$）と 8 枚の平均ゼロ正規化 MAML タイル偏差マップ（`extract_subgrid_spatial_maps`: $0.01\,\mathrm{SHF}'$, $0.01\,\mathrm{LHF}'$, $0.2\,T'_{\mathrm{rad}}$, $5.0\,\alpha'_{\mathrm{vis}}$, $10^3 q'_n$, $w_{\mathrm{col}}$, $0.5\,\theta'_{m,0}$, $500\,q'_{v,0}$）を 2 層の周期 $3\times 3$ 畳み込み（`conv1`、FiLM 変調 $s\cdot(1 + 0.25\tanh\gamma) + 0.25\beta$、残差 `conv2`、$1\times 1$ `conv_out`）に通し、タイル別 5 チャンネル（雲配置スコア $s_{\mathrm{cld}}$、降水配置スコア $s_{\mathrm{prec}}$、平均ゼロ冷気プール $\Delta\theta'_{m,\mathrm{cp}} = 8\tanh(0.25 z_2) - \overline{\Delta\theta'_{m,\mathrm{cp}}}\ [\mathrm{K}]$、平均ゼロ冷気プール $\Delta q'_{v,\mathrm{cp}} = 6\times 10^{-3}\tanh(0.25 z_3) - \overline{\Delta q'_{v,\mathrm{cp}}}\ [\mathrm{kg\ kg^{-1}}]$、およびガスト風速 $u_{\mathrm{gust}} = \operatorname{clamp}(2\,\mathrm{softplus}(z_4 - 2.0), 0, 15)\ \mathrm{m\ s^{-1}}$）を予測する。

2. **放射代理モデル（`RadSelfDistillNet`, `RAD_FEATURE_VERSION = 4`, `RAD_CLOSURE_VERSION = 6`）**：
   `RadSelfDistillNet` は $D_{\mathrm{in}}^{\mathrm{rad}} = 14 N_z + 16$ 次元（$N_z = 64$ で $912$ 次元）を入力とする。14 本の鉛直プロファイル（`extract_rad_distill_features`: $\operatorname{clamp}(0.02(T-250),-5,5)$, $\operatorname{clamp}(0.4(\ln p - 10),-5,5)$, $\ln(1 + 10^3 q_v)$, 非スケール生値 $\ln(1 + 10^4 q_c)$, 非スケール生値 $\ln(1 + 10^4 q_i)$, $\ln(1 + 10^{-3}\Delta m_{\mathrm{dry}})$, $\ln(1 + 10^6 \mathrm{O}_3)$, $\ln(1 + 10^6 q_{\mathrm{dust}})$, $\ln(1 + 10\tau_{\mathrm{aero,SW}})$, $\tau_{\mathrm{aero,abs,SW}}$, $g_{\mathrm{aero,SW}}$, $\tau_{\mathrm{aero,LW}}$, $\mathbb{I}[q_c > 10^{-7}]\ln(r_{e,\mathrm{liq}}/10)$, $\mathbb{I}[q_i > 10^{-8}]\ln(r_{e,\mathrm{ice}}/30)$）および 16 個のカラムスカラー（$\mu_0$, $S_{\mathrm{inc}}/1361$, 昼間マスク $\mathbb{I}[\mu_0 > 10^{-4}]$, $\alpha_{\mathrm{vd}}$, $\alpha_{\mathrm{vf}}$, $\alpha_{\mathrm{nd}}$, $\alpha_{\mathrm{nf}}$, $\varepsilon_{\mathrm{sfc}}$, $\operatorname{clamp}(0.03(T_{\mathrm{sfc}} - 280),-6,6)$, $\ln(\mathrm{CO}_2/284.317)$, $\ln(\mathrm{CH}_4/0.80825)$, $\ln(\mathrm{N}_2\mathrm{O}/0.27302)$, $\ln(1 + 10\,\mathrm{CWP})$, $\ln(1 + \mathrm{CFC12}_{\mathrm{eq}}/0.5)$, $0.1/\mu_{0,\mathrm{eff}}$, 斜め光路 $\ln(1 + 10\,\mathrm{CWP}/\mu_{0,\mathrm{eff}})$）が `Linear(14 N_z + 16, H) -> SiLU`（既定 $H = 128$）と 2 段の事前活性化残差ブロックを通り、$N_z + 7$ 次元（$N_z = 64$ で $71$：$N_z$ 層加熱率＋式 (8.16) の短波単体および黒体長波上限へ写像される 7 フラックスロジット）の 2 ヘッド `head_a`, `head_b` を出力する。生徒推論は初期事前値 `99.0` からの検証 RMSE が `RAD_READY_RMSE_ASR` $= 15.0\ \mathrm{W\ m^{-2}}$ かつ `RAD_READY_RMSE_OLR` $= 10.0\ \mathrm{W\ m^{-2}}$ 未満に達した時点で有効化する。`enable_rad_3d_tica = true` 時、教師 CRM サブカラムは 3D-TICA 斜めビーム短波加熱を受ける一方、`RadSelfDistillNet` は学習用サブカラム上で整合する 1D-ICA 教師目標を再計算し、隣接列の斜め影が 1 次元代理モデルを汚染するのを防ぐ。

3. **2 段階ハードル残差 MLP 発雷代理モデル（`LightningSelfDistillNet`）**：
   15 個の地図フリー物理カラムスカラー（`extract_lightning_distill_features`: $\ln(1+P_{\mathrm{rain}})$, $\operatorname{clamp}(z_{\mathrm{LCL}}/3, 0, 2.5)$, $\ln(1+10\,\mathrm{CWP})$, $\ln(1+10\,\mathrm{IWP})$, $\ln(1+10\,\mathrm{IWP}_{\mathrm{mix}})$, $\ln(1+10\,\mathrm{LWC}_{\mathrm{mix}})$, $(T_{\mathrm{sfc}} - 273.15)/30$, $\mathrm{CAPE}_{\mathrm{proxy}}$, $q_{v,0}/0.02$, $z_{\mathrm{frz}}/6$, $z_{\mathrm{ctop}}/16$, $\mathrm{CCD}/12$, $w_{*,\mathrm{CBL}}/2.5$, $\ln(1+10(P_{\mathrm{rain}}+P_{\mathrm{snow}})\mathrm{IWP}_{\mathrm{mix}})$, $\ln(1 + N_{\mathrm{CCN}}/5\times 10^7)$）を `Linear(15, 64) -> LayerNorm -> SiLU`、幅 64 の事前活性化残差ブロック 2 段、および `Linear(64, 4)` で $(\ell_p, r_{\ln F}, \ell_{\mathrm{CG}}, \ell_{\mathrm{CCD}})$ へ写像し、CPU–GPU 同期なしの二重領域 GPU バッファ（全天 `cap_all = 16384` 枠および活発嵐 `cap_act = 8192` 枠；いずれも循環履歴リング 50% と Vitter リザーバ 50% に均等分割）で学習する。

#### 8.7.2 デタッチ滞在型 `SparseCRMPool`・コホート交代・再生バッファ・継続学習最適化

`SparseCRMPool` は $N_{\mathrm{pool}} = \lceil N_c / S\rceil$ 枠の活性教師のみにフル解像度 $N_y\times N_x$ の CRM と TICA 放射状態を確保し、`model.crm` は軽量なタイル解像度状態のみを保持する。活性教師は時定数 $\tau_{\mathrm{nudg}} = 3\ \mathrm{h} = 10{,}800\ \mathrm{s}$ の凸総観ナッジング（$\alpha_{\mathrm{nudg}} = 1 - e^{-\Delta t / 10800}$、大規模強制を $1 - \alpha_{\mathrm{nudg}}$ 倍）により親格子へシャドウ結合され、$k_{\mathrm{top,crm}}$ 未満で教師側の 6 種 2 モーメント凝結水・降水粒子 $(q_c, q_i, q_r, q_s, q_g, n_c, n_i)$ を 100% 無損失に保持したまま水蒸気 $q_v$ のみを親格子水蒸気 $q_{v,\mathrm{tgt}} = \max(q_{v,\mathrm{host}}, 0)$ へ緩和し（親格子の凝結水バイアスが教師へ偽の水蒸気過飽和を注入するのを防止）、全 $N_c$ 個の親格子カラムは蒸留済み生徒クロージャにより均質に時間発展する（`shadow_pool = True`、単一セル CISK 煙突やドーナツハローを排除）。

教師選択（`select_teacher_indices`）はボロノイセル上の決定論的 Knuth 乗算ハッシュ `(cell_id * 2654435761) mod stride` を用い、基本設定 `crm_distill_dwell_steps >= 48` の場合のみ（`async_teacher_stride` 乗算値では発動しない）基本枠の $50\%$ を複数日かけてゆっくり交代するアンカーバックボーン（恒久的な地表面フラックス刷り込みを防止）に割り当て、$K_{\mathrm{dwell}}$ ステップごとに層化コホートを交代させ（コールドスタート中 `grad_updates < async_teacher_coldstart_updates` は初期全球カバレッジ確保のため $\min(K_{\mathrm{dwell}}, 12)$ に短縮）、非層化の能動学習枠（$n_{\mathrm{OOD}} = \max(1, N_{\mathrm{free}} // 6)$）を $\min(K_{\mathrm{dwell}}, 6)$ ステップごとに最大不確実性生徒セルと最大気柱凝結水量（$\mathrm{CWP}$）セルへ均等割り当てする。交代直後の層化スロット（`slot_age < 4`、スピンアップ最初の $48\ \mathrm{min}$）はオンライン学習およびシャドウ評価から除外される一方、非層化の能動学習スロットは `slot_age = 0` から点別オンライン学習（`w_pt = 0.25`；全体平均バイアス項、長期リザーバ、および事前更新シャドウ検証からは除外）へ投入され、親格子が実際に訪れる高凝結状態上での教師の回復傾向を学習する。生徒セルから 6 種プールへ移入する際に `(q_r, q_s, q_g)` がゼロかつ `q_p > 0` の場合、`sync_sparse_crm_pool` は再アンカー前に $T_{\mathrm{freeze}}$ を境として `q_p` を雨と雪（および整合する数濃度 `n_r`, `n_s`）へ初期分割する。事前更新シャドウ検証は成熟した層化スロットのみ（`slot_is_strat == True` かつ `slot_age >= 4`）で評価して OOD 抽出バイアスを排除する。

（発雷も `strat_mask` 重み付きの不偏乱数キー `topk` を使用）。シャドウプール実行時は CRM リッド以高の大規模強制を零化し、生徒の `n_c`, `n_i` は乾燥空気質量あたりの数混合比（`# kg_air^-1`, 下限 `32 cm^-3`）へ変換し、逆伝播プルーム走査 `crm_plume_scan_bwd` は `m_prev == m_up` で対称半劣勾配を評価する。

教師・生徒データ対は二重領域 `GPUReplayBuffer`（既定容量 $65{,}536$、初期コールドスタート 3 日以内は `min_replay = 192`、事前学習済みリスタート再開時は `1024/2048`）および `GPURadReplayBuffer` へ格納する。`GPUReplayBuffer` では解像度・教師ストライド・非同期教師周期・時間刻み幅に応じて最新履歴 FIFO リング容量を約 14 日分（$[\min(2048, C/2),\ C/2]$）へ自動調整し、コールドスタート中（`grad_updates < async_teacher_coldstart_updates`）は `allow_reservoir = False` として全標本を FIFO リングへ格納した後に `75% / 25%` のリング・リザーバ分割へ移行する（ウォームアップ後は 1 ステップ当たり 128 列を上限とし、分割前の不偏シャッフル、`is_strat` リザーバ受容、および `strat_mask` 損失重み付けを実施）。リザーバ抽出比は $n_{\mathrm{res}} < 4096$ の間 $\min(0.5,\ n_{\mathrm{res}}/8192)$ で滑らかに立ち上げる。`GPURadReplayBuffer` は `50% / 50%` 均等分割とする。新規・再生バッチ比は全段階で CRM `50/50 -> 25/75`、放射 `25/75` とする。満杯リザーバの置換には互いに素な素数ストライド（`_pick_coprime_stride`）による重複なし巡回と、受容確率 $p_{\mathrm{acc}} = \max(\min(1, C_{\mathrm{res}} / (n_{\mathrm{res,seen}} + n_{\mathrm{res}})),\ 0.02)$ の Vitter 判定を用いる。継続学習最適化には選択的 2D 重み減衰付き AdamW（`ndim >= 2` 行列に `weight_decay = 1.0e-4`、バイアスと LayerNorm に `0.0`、$\beta = (0.5, 0.99)$、勾配クリッピング $2.0$）と 3 段階適応学習率（CRM：$1.0\times \to 0.5\times \to 0.2\times$；放射：`grad_updates` 駆動の段階制御で、定常判定 `is_rad_steady`［`OLR < 6.0, ASR < 8.0`, `lr = 0.10 * base_lr`］より先に OOD ブースト `high_err`［`n_steps = 8, lr = 0.75 * base_lr`］を配置し中程度誤差時は `n_steps = 4, lr = 0.35 * base_lr` とする）を用い、厳密適切 MSE 損失（式 8.15d および 8.16）、デッドゾーンロジットペナルティ、および空間配置損失（`_compute_spatial_placement_loss`）を最小化する。推論重みはレジーム適応型 Polyak EMA（CRM：`ema_decay = 0.988`、`grad_updates < 3000` は $0.94$、$\mathrm{RMSE}(\theta_m) > 0.6\ \mathrm{K}$ 時は $0.50$ へ加速；放射：`ema_decay = 0.990`）で追従する。スカラー学習・標本外シャドウ診断は `grad_updates` 周期でのみ同期し（非同期ストライド偶奇デッドロックを回避）、ウォームアップ後は事前更新 `shadow_metrics_gpu` を直接参照して適応学習率と準備完了ゲートを制御する。

#### 8.7.3 保存専用クロージャ方程式系と SCVT 移流対流記憶

`CRMSelfDistillNet` 実行前に、演算子分割前段階が全カラムで放射加熱 $\theta_m^* = \theta_m^n + \Delta t\,Q_{\mathrm{rad}}(1 + (R_v/R_d)q_v^n)/\Pi^n$ と陰的 1 次元 MYNN レベル 2.5 鉛直乱流拡散（`do_sat_adj = false`：真の $\mathrm{SHF}, E_{\mathrm{sfc}}, \tau_x, \tau_y$ を消費し、二重境界層混合を防ぐためクロージャへはゼロ表面フラックスを渡す）を前進させる。

融合 GPU クロージャ（`apply_exact_conservation_closure`, `crm_distill_closure_col`）は解析的パラメタリゼーション定数を一切持たず、厳密保存則と熱力学実行可能条件のみを課す。活性層 $k \in \{0,\dots,k_{\mathrm{top,crm}}-1\}$ 上のネットワークロジット $r_0,\dots,r_9$ およびスカラーロジット $s_0, s_1, s_2$ と、乾燥空気層質量 $\Delta m_k = \max(\rho_{d,k}\Delta z_k, 10^{-6})$、Exner 関数 $\Pi_k$、閉鎖前全非降水水分 $q_{n,k}^0$、液氷温 $T_{li,k}^0$、液氷温位 $\theta_{l,k}^0 = T_{li,k}^0 / \Pi_k$ に対し、上向きストリームチューブ輸送は厳密な熱力学氷液相当温位上昇上限 $\theta_{e,\mathrm{ceil},k}$ でゲートされ、上昇流質量フラックス $m_{\mathrm{up},k+1/2}$ と残余渦質量フラックス $m_{\mathrm{rem},k+1/2}$ はいずれも層 $k$ 以下の気塊が層 $k+1$ を浮力上昇できない場合に厳密にゼロとなる：

$$
\begin{aligned}
\theta_{e,\mathrm{ceil},k} &= \max\!\left(\theta_{l,k}^0\exp\!\left(\min\!\left(\frac{(L_{v0} + L_{f0})q_{\mathrm{tot},k}}{\max(c_{pd}T_k^{\mathrm{pre}}, 100)},\ 4\right)\right),\ \frac{T_{li,k}^0 + (L_{v0} + L_{f0})q_{\mathrm{tot},k}/c_{pd}}{\Pi_k}\right), \qquad \mathbb{I}_{\mathrm{asc},k} = \mathbb{I}\!\left[\max_{j \le k}\theta_{e,\mathrm{ceil},j} > \theta_{l,k+1}^0\right], \\
m_{\max,k+1/2} &= 0.49\,\min(\Delta m_k, \Delta m_{k+1}), \qquad m_{\mathrm{up},k+1/2} = \mathbb{I}_{\mathrm{asc},k}\,m_{\max,k+1/2}\,\sigma(r_{1,k}), \\
m_{\mathrm{rem},k+1/2} &= \mathbb{I}_{\mathrm{asc},k}\,\max(m_{\max,k+1/2} - m_{\mathrm{up},k+1/2},\ 0), \\
w_{\mathrm{keep},k} &= \operatorname{clamp}\!\left(\frac{\min(m_{\mathrm{up},k-1/2}, m_{\mathrm{up},k+1/2})}{\max(m_{\mathrm{up},k+1/2}, 10^{-12})},\ 0,\ 1\right), \\
\phi_{u,\mathrm{mix},k} &= w_{\mathrm{keep},k}\,\phi_{u,k-1} + (1 - w_{\mathrm{keep},k})\,\phi_k^0 \qquad (\phi \in \{q_n, \theta_l, u, v\}), \\
F_{q,\mathrm{dn},k+1/2} &= m_{\mathrm{up},k+1/2}(q_{u,\mathrm{mix},k} - q_{\mathrm{tot},k+1}), \qquad F_{q,\mathrm{up},k+1/2} = m_{\mathrm{up},k+1/2}(q_{u,\mathrm{next},k} - q_{\mathrm{tot},k+1}), \\
H_{\mathrm{eddy},k+1/2} &= m_{\mathrm{rem},k+1/2}\,\sigma(r_{0,k})\,c_{pd}\max(\theta_{l,k}^0 - \theta_{l,k+1}^0,\ 0)\,\Pi_{k+1/2}, \\
F_{u,\mathrm{pl},k+1/2} &= m_{\mathrm{up},k+1/2}(u_{u,\mathrm{mix},k} - u_{k+1}^0), \qquad F_{v,\mathrm{pl},k+1/2} = m_{\mathrm{up},k+1/2}(v_{u,\mathrm{mix},k} - v_{k+1}^0), \\
g_{u,k+1/2} &= \min(\Delta m_k, \Delta m_{k+1})\operatorname{softplus}(r_{5,k})^2, \qquad g_{v,k+1/2} = \min(\Delta m_k, \Delta m_{k+1})\operatorname{softplus}(r_{6,k})^2
\end{aligned} \tag{8.14}
$$

ここで $H_{\mathrm{eddy},k+1/2}$ は静的不安定界面（$\theta_{l,k}^0 > \theta_{l,k+1}^0$）のみに作用するガリレイ不変な凸下方勾配熱渦交換を定義する。テレスコーピング界面差分によって $q_{n,\mathrm{tr}}$、$\Delta T_{\mathrm{trans}}$、および地表面応力力積 $(\tau_x\Delta t, \tau_y\Delta t)$ とプルーム運動量フラックス $F_{u,\mathrm{pl}}, F_{v,\mathrm{pl}}$ を加味した中間風速 $u^*, v^*$ を更新する。続いて $\mathbb{I}_{\mathrm{asc},k}$ ゲートおよび陽的 CFL 上限を持たない非制約の陰的下方勾配運動量拡散として、各成分 $\phi \in \{u, v\}$ に対称対角優位三重対角増分系 $(I + L_\phi)\Delta\phi = -L_\phi\phi^*$ を界面コンダクタンス $g_{\phi,k+1/2}$ で解き、テレスコーピングフラックス $F_{\phi,k+1/2} = g_{\phi,k+1/2}[(\phi_k^* + \Delta\phi_k) - (\phi_{k+1}^* + \Delta\phi_{k+1})]$ により $\phi^{n+1}$ を再構成することで、気柱全水量・エンタルピー・水平運動量を機械精度で保存する。上昇ストリームチューブ内では 2 反復 Clausius–Clapeyron 調節が凝結量 $\Delta q_{\mathrm{cond},u,k+1}$ を与え、$f_{\mathrm{out},u,k+1} = \sigma(r_{9,k+1})$ によって落下降水 $q_{\mathrm{out,plume},k+1}$ とデトレインメント雲水 $q_{\mathrm{cld,det},k+1}$ へ分配される（気柱沈降率 $f_{\mathrm{sed}} = \sigma(s_0)$）。

鉛直輸送後、4 K 均一凍結遷移帯（$\omega_{\mathrm{hom}} = \operatorname{clamp}((T - T_{\mathrm{ice,all}})/4,\ 0,\ 1)$；3D 教師微物理と整合させ、$T_{\mathrm{ice,all}} + 4\ \mathrm{K}$ 以上で純水飽和を用いることで水未飽和域の過冷却偽液相雲水強制を防ぐ）上の $T_{g0} = \operatorname{clamp}(T^{\mathrm{pre}} + \Delta T_{\mathrm{trans}}, 180, 340)\ \mathrm{K}$ からウォームスタートする 3 反復 Clausius–Clapeyron 格子平均飽和調節が平衡凝結量 $q_{\mathrm{eq},k}$ および温度 $T_{\mathrm{eq},k}$ を与える。サブグリッド凝結は $[0, 2q_{n,\mathrm{tr},k}]$ 上の任意の非負対称 PDF と整合する厳密な凸包実行可能区間 $[q_{\mathrm{eq},k}, q_{\mathrm{cap},k}]$（$q_{n,\mathrm{tr},k} \le 0.5\,q_{\mathrm{sat,eq},k}$ で厳密にゼロ）に対し、Smith (1990) の小雲量 3 次スケーリング $\alpha_{\mathrm{sub},k} = \sigma(r_{3,k})^3$ で補間する（非有界ロジスティック裾に特有の $\exp(-1/x)$ 勾配消失特異点を除去する）。相分割は $[T_{\mathrm{ice,all}}, T_{\mathrm{freeze}}]$ の厳密な熱力学境界を強制し、雲量 $f_{\mathrm{cld},k}$ はストレートスルー Markov 上限（順伝播の厳密なゼロ保護を保ったまま薄い雲のサブグリッド凝結勾配を流す）を介して凝結質量から分離される：

$$
\begin{aligned}
q_{\mathrm{cap},k} &= \min\!\left(q_{n,\mathrm{tr},k},\ \max\!\left(q_{\mathrm{eq},k},\ \frac{\max(q_{n,\mathrm{tr},k} - 0.5\,q_{\mathrm{sat,eq},k},\ 0)}{\gamma_{\mathrm{eq},k}}\right)\right), \\
q_{\mathrm{cond,raw},k} &= q_{\mathrm{eq},k} + \sigma(r_{3,k})^3\,\max\!\big(q_{\mathrm{cap},k} - q_{\mathrm{eq},k},\ 0\big), \\
q_{\mathrm{cond},k} &= q_{\mathrm{cond,raw},k} + \operatorname{sg}\!\left(q_{\mathrm{cond,raw},k}\,\mathbb{I}[q_{\mathrm{cond,raw},k} > 10^{-9}] - q_{\mathrm{cond,raw},k}\right), \\
f_{\mathrm{ice},k} &= \begin{cases} 1, & T_{\mathrm{eq},k} \le T_{\mathrm{ice,all}}, \\ \sigma(r_{4,k}), & T_{\mathrm{ice,all}} < T_{\mathrm{eq},k} < T_{\mathrm{freeze}}, \\ 0, & T_{\mathrm{eq},k} \ge T_{\mathrm{freeze}}, \end{cases} \\
q_{\mathrm{out,strat},k} &= \sigma(r_{2,k})\,q_{\mathrm{cond},k}, \qquad q_{\mathrm{cld},k} = q_{\mathrm{cond},k} - q_{\mathrm{out,strat},k}, \\
q_{c,k}^{n+1} &= q_{\mathrm{cld},k}(1 - f_{\mathrm{ice},k}), \qquad q_{i,k}^{n+1} = q_{\mathrm{cld},k}\,f_{\mathrm{ice},k}, \\
f_{\mathrm{cld,cap},k}^{\mathrm{soft}} &= \operatorname{clamp}\!\left(\dfrac{q_{\mathrm{cld},k}}{3.0 \times 10^{-6}},\ 0,\ 1\right), \qquad f_{\mathrm{cld,cap},k}^{\mathrm{hard}} = f_{\mathrm{cld,cap},k}^{\mathrm{soft}}\,\mathbb{I}\!\left[q_{\mathrm{cld},k} > \dfrac{2.0 \times 10^{-7}}{32}\right], \\
f_{\mathrm{cld,cap},k} &= f_{\mathrm{cld,cap},k}^{\mathrm{soft}} + \operatorname{sg}\!\left(f_{\mathrm{cld,cap},k}^{\mathrm{hard}} - f_{\mathrm{cld,cap},k}^{\mathrm{soft}}\right), \\
f_{\mathrm{cld},k} &= f_{\mathrm{cld,cap},k}\,\sigma(r_{7,k})
\end{aligned} \tag{8.14b}
$$

ここで $\gamma_{\mathrm{eq},k} = 1 + (L_{\mathrm{eff,eq},k}/c_{pd})(L_{\mathrm{eff,eq},k} q_{\mathrm{sat,eq},k} / (R_v T_{\mathrm{eq},k}^{2}))$、$\omega_{\mathrm{hom},k} = \operatorname{clamp}((T_{\mathrm{eq},k} - T_{\mathrm{ice,all}})/4,\ 0,\ 1)$、$L_{\mathrm{eff,eq},k} = L_{v0} + (1 - \omega_{\mathrm{hom},k})L_{f0}$、および $q_{\mathrm{sat,eq},k}$ は $T_{\mathrm{eq},k}$ 上の 4 K 均一凍結混合で評価する。

親格子および教師 CRM の MYNN レベル 2.5 鉛直乱流拡散ソルバ（`step_mynn_level25`, `src/aoba/turbulence.py`）では、湿潤浮力係数に Clausius–Clapeyron スケール整合の連続雲水ランプ $R = \max\!\big(\operatorname{clamp}(q_{ci}/\max(0.02\,q_{\mathrm{sat}},\ 10^{-5}),\ 0,\ 1),\ R_{\mathrm{sub}}\big)$ を用い、高度 $400$〜$1600\ \mathrm{m}$ AGL に位置する浅い雲頂付き CTEI 整合の蓋逆転界面（$\Delta\theta_{k+1/2} > 1.0\ \mathrm{K}$）でのみ界面渦拡散係数 $K_h$（および $0.5 + 0.5 f_{\mathrm{inv}}$ の重みで $K_m$）を減衰させる（$\Delta z_{k+1/2} \le 35\ \mathrm{m}$ では厳密に $1$ へ帰着する）：

$$
\begin{aligned}
\Delta\theta_{vl,k+1/2} &= \Delta\theta_{l,k+1/2} + 0.61\,\theta_{k+1/2}\,\Delta q_{n,k+1/2}, \\
f_{\mathrm{inv},k+1/2} &= \begin{cases}
\left[1 + 0.55\,\max\!\left(\dfrac{\Delta z_{k+1/2}}{35} - 1,\ 0\right)\operatorname{clamp}\!\left(\dfrac{\Delta\theta_{vl,k+1/2} - 2.0}{4.0},\ 0,\ 1\right)\right]^{-1}, & \begin{aligned}[t]&400 \le z_{w,k+1/2} \le 1600\ \mathrm{m},\ q_{ci,k} > 10^{-5}, \\ &\Delta\theta > 1.0\ \mathrm{K},\ \Delta\theta_{vl} > 2.0\ \mathrm{K},\ \Delta q_n < -0.15\max(q_{n,k}, 10^{-4}),\end{aligned} \\
1, & \text{その他},
\end{cases} \\
K_{h,k+1/2}^{\mathrm{eff}} &= f_{\mathrm{inv},k+1/2}\,K_{h,k+1/2}, \qquad K_{m,k+1/2}^{\mathrm{eff}} = \big(0.5 + 0.5\,f_{\mathrm{inv},k+1/2}\big)\,K_{m,k+1/2}
\end{aligned} \tag{8.14c}
$$

ここで $\Delta z_{k+1/2}$ は界面 $k+1/2$ を挟む層中心間隔、$q_{ci,k} = q_{c,k} + q_{i,k}$ は界面直下の全雲凝縮量、$\Delta\theta_{l,k+1/2}$、$\Delta\theta_{vl,k+1/2}$ および $\Delta q_{n,k+1/2}$ は界面を挟む液水温位、仮液水温位および全水量の鉛直差である。

相分割の直後、雲氷は地表面 $k = 0$ を開放境界（降氷を降雪または Stefan 融解雨へ出力）とし、気柱基底終端落下速度と有界鉛直対数比変調 $v_{\mathrm{fall},i,k} = \max(\operatorname{softplus}(\bar{r}_8),\ 10^{-4})^2 \exp(\tanh(r_{8,k} - \bar{r}_8))\ [\mathrm{m\ s^{-1}}]$（$\bar{r}_8 = \frac{1}{k_{\mathrm{top,crm}}}\sum_{j=0}^{k_{\mathrm{top,crm}}-1} r_{8,j}$）を無次元クーラン数 $c_{\mathrm{sed},i,k} = v_{\mathrm{fall},i,k}\,\Delta t / \max(\Delta z_k,\ 1.0)$ へ変換した上から下への陰的沈降掃引を受ける。下層の未飽和空気へ落下した氷は格子平均の氷飽和湿球不足（晴天域割合を既に内包する）に対して調和昇華し、$T > T_{\mathrm{freeze}}$ の暖層へ進入した氷は Stefan 融解により液相降水へ移送される。$\tanh(r_{8,k} - \bar{r}_8)$ には鉛直 1 階・2 階差分平滑化罰則（重み $0.5$ および $1.0$）、プルーム質量フラックスゲート $\sigma(r_{1,k})$ には鉛直 2 階差分平滑化罰則（重み $1.5$）を課す：

$$
\begin{aligned}
\bar{r}_8 &= \frac{1}{k_{\mathrm{top,crm}}}\sum_{j=0}^{k_{\mathrm{top,crm}}-1} r_{8,j}, \\
v_{\mathrm{fall},i,k} &= \max\!\big(\operatorname{softplus}(\bar{r}_8),\ 10^{-4}\big)^2 \exp\!\big(\tanh(r_{8,k} - \bar{r}_8)\big), \qquad c_{\mathrm{sed},i,k} = \frac{v_{\mathrm{fall},i,k}\,\Delta t}{\max(\Delta z_k,\ 1.0)}, \\
M_{i,\mathrm{avail},k} &= \Delta m_k\,q_{i,k}^{\mathrm{pre}} + F_{i,\mathrm{sed},k+1}, \qquad M_{i,\mathrm{stay},k} = \frac{M_{i,\mathrm{avail},k}}{1 + c_{\mathrm{sed},i,k}}, \qquad F_{i,\mathrm{sed},k} = M_{i,\mathrm{avail},k} - M_{i,\mathrm{stay},k}, \qquad M_{i,\mathrm{gain},k} = \max(M_{i,\mathrm{stay},k} - \Delta m_k q_{i,k}^{\mathrm{pre}},\ 0), \\
W_{\mathrm{sub},i,k} &= W_{\mathrm{wb},i,k}, \qquad \Delta m_{\mathrm{sub},i,k} = \frac{M_{i,\mathrm{gain},k}\,W_{\mathrm{sub},i,k}}{\max(M_{i,\mathrm{gain},k} + W_{\mathrm{sub},i,k},\ 10^{-12})}, \\
\Delta m_{\mathrm{melt},i,k} &= \min\!\left(M_{i,\mathrm{stay},k} - \Delta m_{\mathrm{sub},i,k},\ \frac{c_{pd}\Delta m_k}{L_{f0}}\max(T_{\mathrm{after,sub},k} - T_{\mathrm{freeze}},\ 0)\right), \\
q_{i,k}^{n+1} &= \frac{M_{i,\mathrm{stay},k} - \Delta m_{\mathrm{sub},i,k} - \Delta m_{\mathrm{melt},i,k}}{\Delta m_k}, \qquad q_{c,k}^{n+1} = q_{c,k}^{\mathrm{pre}}, \qquad P_{\mathrm{fall},k}^{\mathrm{eff}} = P_{\mathrm{fall},k} + \Delta m_{\mathrm{melt},i,k}, \\
q_{v,k}^{\mathrm{sed}} &= q_{v,k}^{\mathrm{pre}} + \frac{\Delta m_{\mathrm{sub},i,k}}{\Delta m_k}, \qquad T_{\mathrm{base},k}^{\mathrm{sed}} = T_{\mathrm{after,sub},k} - \frac{L_{f0}\Delta m_{\mathrm{melt},i,k}}{c_{pd}\Delta m_k}
\end{aligned} \tag{8.14d}
$$

ここで $T_{\mathrm{after,sub},k} = T_{\mathrm{base},k} - (L_{v0} + L_{f0})\Delta m_{\mathrm{sub},i,k} / (c_{pd}\Delta m_k)$、$W_{\mathrm{wb},i,k} = \Delta m_k\max(q_{\mathrm{sat},i,\mathrm{eq},k} - q_{v,k}^{\mathrm{pre}}, 0)/\gamma_{i,\mathrm{eq},k}$ は降氷昇華専用の氷飽和湿球不足（氷過飽和空気での偽昇華を防止）、$W_{\mathrm{wb,rain},k} = \Delta m_k\max(q_{\mathrm{sat,eq},k} - q_{v,k}^{\mathrm{pre}}, 0)/\gamma_{\mathrm{eq},k}$ は液相／均一凍結湿球不足（残余 $W_{\mathrm{wb},k}^{\mathrm{rem}} = \max(W_{\mathrm{wb,rain},k} - \Delta m_{\mathrm{sub},i,k}, 0)$ を後続の降水蒸発へ渡す）であり、$F_{i,\mathrm{sed},k}$ は `WATER_FLUX_PLANES` 第 `12` 面（`"m_sed_i"`）、$\Delta m_{\mathrm{melt},i,k}$ は第 `14` 面（`"dm_melt_i"`）へ出力される。地表面 $k = 0$ を抜けた降氷 $F_{i,\mathrm{sed},0}$ は地表降水に加わり、湿球凍結配分の前に Stefan 融解 $\Delta m_{\mathrm{melt},i,0} = \min(F_{i,\mathrm{sed},0},\ (c_{pd}\Delta m_0 / L_{f0})\max(T_0^{\mathrm{pre}} - T_{\mathrm{freeze}},\ 0))$ を受ける。最終診断雲量 $f_{\mathrm{cld},k}$ は沈降後の凝結物 $q_{c,k}^{n+1} + q_{i,k}^{n+1}$ から式 (8.14b) と同一のストレートスルー Markov 上限で評価する。

浮遊降水 $q_p$ は基底スカラーロジット $s_0$ と第 `11` プロファイル出力チャネル $r_{10,k}$ が予測する気柱基底終端落下速度および有界鉛直対数比変調 $v_{\mathrm{fall},k} = \max(\operatorname{softplus}(s_0),\ 10^{-4})^2 \exp(\tanh(r_{10,k}))\ [\mathrm{m\ s^{-1}}]$ を局所層厚・時間刻みから無次元クーラン数 $c_{\mathrm{sed},p,k} = v_{\mathrm{fall},k}\,\Delta t / \max(\Delta z_k,\ 1.0)$ へ自動変換し、地表面 $k = 0$ を開放境界とした上から下への陰的沈降掃引を受ける（$\tanh(r_{10,k})$ に対する鉛直 1 階・2 階差分平滑化罰則の重みは $0.5$ および $1.0$）：

$$
\begin{aligned}
c_{\mathrm{sed},p,k} &= \frac{v_{\mathrm{fall},k}\,\Delta t}{\max(\Delta z_k,\ 1.0)}, \qquad a_{p,k} = \frac{c_{\mathrm{sed},p,k}}{1 + c_{\mathrm{sed},p,k}}, \qquad s_{p,k} = \prod_{j=0}^{k} a_{p,j} = \exp\!\left(\sum_{j=0}^{k}\left[\ln\max(c_{\mathrm{sed},p,j},\ 10^{-12}) - \ln(1 + c_{\mathrm{sed},p,j})\right]\right), \\
M_{p,\mathrm{loc},k} &= \Delta m_k\,q_{p,k}^{\mathrm{avail}}, \qquad M_{p,\mathrm{avail},k} = M_{p,\mathrm{loc},k} + F_{p,\mathrm{sed},k+1}, \\
M_{p,\mathrm{stay},k} &= \frac{M_{p,\mathrm{avail},k}}{1 + c_{\mathrm{sed},p,k}}, \qquad F_{p,\mathrm{sed},k} = M_{p,\mathrm{avail},k} - M_{p,\mathrm{stay},k}, \qquad q_{p,k}^{n+1} = \frac{M_{p,\mathrm{stay},k}}{\Delta m_k}, \\
P_{\mathrm{fall},k} &= s_{p,k}\,M_{p,\mathrm{loc},k}, \qquad F_{p,\mathrm{sed},k}^{\mathrm{susp}} = (1 - s_{p,k-1})\,F_{p,\mathrm{sed},k}
\end{aligned} \tag{8.14e}
$$

ここで $s_{p,-1} = 1$ であり、$\sum_k P_{\mathrm{fall},k} = F_{p,\mathrm{sed},0}$ が後続の雨滴蒸発・Stefan 融解スキャンへ流入する。浮遊成分のみの沈降フラックス $F_{p,\mathrm{sed},k}^{\mathrm{susp}}$（$k = 0$ で厳密に $0$）は `WATER_FLUX_PLANES` 第 `13` 面（`"m_sed_p"`）へ出力され、浮遊降水の水同位体輸送を厳密保存する。対流プルーム内の降水生成（$q_{\mathrm{out,plume}}$、$\sigma(r_{9,k})$ 駆動）と層状雲の降水生成（$q_{\mathrm{out,strat}}$、$\sigma(r_{2,k})$ 駆動）の配分が統一予報降水下で弱識別となることを防ぐため、各 3D CRM 教師ステップで Siebesma and Cuijpers (1995) の浮力上昇流コア判定 $\mathcal{U}$、総雲→降水変換量 $Q_{\mathrm{prod}}$（$q_s \to q_g$ や $q_r \to q_g$ 等の降水間変換は除外）、および 1 ホストステップあたりの浮力上昇流質量フラックス $M_{\mathrm{up}}^{\mathrm{T}}$ を診断する：

$$
\begin{aligned}
Q_{\mathrm{prod},k} &= \Delta q_{c\to r,k} + \Delta q_{i\to s,k} + \Delta q_{\mathrm{accr},i,k} + \Delta q_{c\to g,k}, \\
Q_{\mathrm{evap},k} &= \Delta q_{\mathrm{ev},k} + \Delta q_{\mathrm{ss},k} + \Delta q_{\mathrm{sg},k}, \\
\mathcal{U}_k &= \mathbf{1}\!\left(\frac{w_k + w_{k+1}}{2} > 0 \;\land\; \theta_{m,k} > \overline{\theta_{m,k}}\right), \\
q_{\mathrm{out,tot},k}^{\mathrm{T}} &= \frac{\overline{\rho_{d,k}\,Q_{\mathrm{prod},k}}}{\max(\overline{\rho_{d,k}},\ 10^{-8})}, \qquad q_{\mathrm{out,plume},k}^{\mathrm{T}} = \frac{\overline{\rho_{d,k}\,Q_{\mathrm{prod},k}\,\mathcal{U}_k}}{\max(\overline{\rho_{d,k}},\ 10^{-8})}, \\
s_{\mathrm{net},k}^{\mathrm{T}} &= \sum_{m=1}^{N_{\mathrm{moist}}} \frac{\overline{\rho_{d,k}^{(m)}\big(Q_{\mathrm{prod},k}^{(m)} - Q_{\mathrm{evap},k}^{(m)}\big)}}{\max(\overline{\rho_{d,k}^{(m)}},\ 10^{-8})}, \\
M_{\mathrm{up},k+1/2}^{\mathrm{T}} &= \Delta t_{\mathrm{CRM}}\,\overline{\rho_{d,k+1/2}\,\max(w_{k+1},\ 0)\,\mathbf{1}(\theta_{m,k+1/2} > \overline{\theta_{m,k+1/2}})}
\end{aligned} \tag{8.14f}
$$

ここで上線は CRM 水平平均、$Q_{\mathrm{evap},k}$ は雨滴蒸発（$\Delta q_{\mathrm{ev},k}$）と雪・あられ昇華（$\Delta q_{\mathrm{ss},k}$、$\Delta q_{\mathrm{sg},k}$）の和であり、$s_{\mathrm{net},k}^{\mathrm{T}}$ は正負部へ分解する前にホスト 1 ステップ内の $N_{\mathrm{moist}}$ 回の湿潤サブサイクルにわたり符号付きのまま加算する。層状雲降水生成ターゲットは $q_{\mathrm{out,strat}}^{\mathrm{T}} = \max(q_{\mathrm{out,tot}}^{\mathrm{T}} - q_{\mathrm{out,plume}}^{\mathrm{T}}, 0)$ で与えられる。12 チャンネルの教師ターゲット（旧 8・11 チャンネル互換のためサンプルごとの論理マスクで管理）が有効なとき、オンライン蒸留損失は $q_{\mathrm{out,plume}}$（層別および気柱積分質量パス）、$q_{\mathrm{out,strat}}$、$m_{\max} = 0.49\,\min(\Delta m_k, \Delta m_{k+1})$ で無次元化した $M_{\mathrm{up}}$ に加え、層正味降水生成 $s_{\mathrm{net}} = (q_{\mathrm{out,plume}} + q_{\mathrm{out,strat}}) - \Delta q_{\mathrm{evap}}$ の正成分と負成分を直接監督する：

$$
s_{\mathrm{form},k} = \max(s_{\mathrm{net},k},\ 0), \qquad s_{\mathrm{evap},k} = \max(-s_{\mathrm{net},k},\ 0) \tag{8.14g}
$$

$s_{\mathrm{form},k}$・$s_{\mathrm{evap},k}$ を解像度・時間刻み不変の層別質量フラックス速度（$\mathrm{mm\ d^{-1}}$）、気柱積分（$q_{\mathrm{out,plume}}$ および $q_{\mathrm{out,strat}}$ の気柱積分を含む）、下部対流圏（$p \ge 680\ \mathrm{hPa}$）積分、さらに 6 つの対流圏気圧バンド（$>900$, $800\text{–}900$, $680\text{–}800$, $560\text{–}680$, $440\text{–}560$, $<440\ \mathrm{hPa}$）における $q_{\mathrm{out,plume}}$・$q_{\mathrm{out,strat}}$・$s_{\mathrm{form}}$・$s_{\mathrm{evap}}$ の厳密プロパー MSE で監督することで、雲底降水蒸発効率 $\eta_{\mathrm{evap}}$ を拘束し、鉛直再配分の相殺バイアスを抑止する。非希釈クロージャのプルーム核はエントレインメントを含む 3D CRM 浮力上昇流の総質量フラックスを超えない（$0 \le M_{\mathrm{up}} \le M_{\mathrm{up}}^{\mathrm{T}}$）ため、$M_{\mathrm{up}}$ には物理質量フラックス（1 ステップあたり $\mathrm{kg\ m^{-2}}$）の片側上限罰則 $\max(M_{\mathrm{up}} - M_{\mathrm{up}}^{\mathrm{T}}, 0)$ を課し、晴天・浅い乱流渦カラムでの偽鉛直水蒸気ポンプを防止する。さらに低凝縮レジーム（$\mathrm{LWP}_{\mathrm{in}} < 10\ \mathrm{g\ m^{-2}}$）および温暖下層雲レジーム（$\mathrm{LWP}_{\mathrm{in}} \ge 10$、$\mathrm{IWP}_{\mathrm{in}} < 10\ \mathrm{g\ m^{-2}}$）においてゼロ和の層別水蒸気再配分バイアス（$\Delta q_{n,k}$）を、温暖下層雲レジームにおいて下部対流圏（$p \ge 680\ \mathrm{hPa}$）雲量バイアスを監督する。加えて飽和比湿正規化水分誤差 $\Delta q_{n,k}/\max(q_{\mathrm{sat},k}, 2 \times 10^{-5}\ \mathrm{kg\ kg^{-1}})$ に対し、全層・層別平均バイアス（重み $0.10$、尺度 $0.005^{-1}$）、上層（$p < 440\ \mathrm{hPa}$）バンド平均バイアス（重み $4.0$、尺度 $0.005^{-1}$）、および降水カラム（$\mathrm{RWP}_{\mathrm{in}} \ge 20\ \mathrm{g\ m^{-2}}$）での層別平均バイアス（重み $0.10$、尺度 $0.02^{-1}$）を監督し、混合比が微小な上部対流圏および熱帯対流圏界面層の乾燥バイアスを拘束する。2 格子間隔の鉛直チェッカーボードを抑制するため、$\sigma(r_{9,k})$（重み $1.0$）にも $\sigma(r_{2,k})$（重み $1.0$）および $\sigma(r_{3,k})$（重み $1.5$）と並ぶ鉛直 2 階差分曲率平滑化罰則を課す。オンライン蒸留損失では、成熟した不偏な層別抽出サンプル（$\mathrm{age} \ge 4$, `is_strat=True`）上で高凝縮レジーム（$\mathrm{IWP}_{\mathrm{in}} \ge 100$、$\mathrm{RWP}_{\mathrm{in}} \ge 20$、$\mathrm{LWP}_{\mathrm{in}} \ge 100\ \mathrm{g\ m^{-2}}$）および層別質量積分条件付きバイアス、温暖下層雲レジーム（$\mathrm{LWP}_{\mathrm{in}} \ge 10$、$\mathrm{IWP}_{\mathrm{in}} < 10\ \mathrm{g\ m^{-2}}$）、全体平均閉合項を強化する。交代直後の層別スロット（$\mathrm{age} < 4$）および OOD 外れ値サンプル（`is_strat=False`）は直近リングのみに投入し（`strat_mask=False`）、長期リザーバおよび平均バイアス項を汚さずに点別・高凝縮修正の教師信号を与える。

顕熱エンタルピーは真気温空間での上から下へのスキャンにより、残余の格子平均湿球不足 $W_{\mathrm{wb},k}^{\mathrm{rem}}$ に対する調和湿球雲底降水蒸発 $\Delta m_{\mathrm{evap},k}$（蒸発効率 $\eta_{\mathrm{evap}} = \sigma(r_{0,k_{\mathrm{top,crm}}-1})$）および $T_{\mathrm{freeze}}$ より高温の層顕熱を上限とする Stefan 融解 $\Delta m_{\mathrm{melt},k}$ を適用して閉じる。最下層湿球温度 $T_{w,0} \le T_{\mathrm{freeze}}$ 時は凍結率 $\sigma(s_1)$ で降雪化し、降水面積率は $f_{\mathrm{prec}} = \sigma(s_2)$ とする。CRM リッド以高の全層（$k \ge k_{\mathrm{top,crm}}$）は厳密な剛体蓋恒等写像に従う（`want_flux = true` 時もトレーサ・水同位体比のため `water_flux` 第 `0, 5, 10` 面へ未変更の $(q_n, T, T)$ を格納する）：

$$
\begin{aligned}
W_{\mathrm{evap},k} &= \eta_{\mathrm{evap}}\,W_{\mathrm{wb},k}^{\mathrm{rem}}, \\
\Delta m_{\mathrm{evap},k} &= \frac{P_{b,k}\,W_{\mathrm{evap},k}}{\max(P_{b,k} + W_{\mathrm{evap},k},\ 10^{-12})}, \qquad \Delta m_{\mathrm{sub},k} = \Delta m_{\mathrm{evap},k}\,\operatorname{clamp}\!\left(\frac{P_{i,b,k}}{\max(P_{b,k}, 10^{-12})},\ 0,\ 1\right), \\
\Delta m_{\mathrm{melt},k} &= \min\!\left(P_{i,b,k} - \Delta m_{\mathrm{sub},k},\ \frac{c_{pd}\Delta m_k}{L_{f0}}\max(T_{\mathrm{after},k} - T_{\mathrm{freeze}},\ 0)\right), \\
\Delta T_{\mathrm{em},k} &= -\frac{L_{v0}\Delta m_{\mathrm{evap},k} + L_{f0}(\Delta m_{\mathrm{sub},k} + \Delta m_{\mathrm{melt},k})}{c_{pd}\Delta m_k}, \\
\theta_{m,k}^{n+1} &= \begin{cases}
\theta_{m,k}^{\mathrm{post,ls}} + \dfrac{\Delta T_{\mathrm{tot},k}\big(1 + \frac{R_v}{R_d} q_{v,k}^{n+1}\big) + T_k^{\mathrm{pre}}\frac{R_v}{R_d}\big(q_{v,k}^{n+1} - q_{v,k}^0\big)}{\max(\Pi_k, 0.005)}, & k < k_{\mathrm{top,crm}}, \\
\theta_{m,k}^{\mathrm{post,ls}}, & k \ge k_{\mathrm{top,crm}},
\end{cases} \\
(q_n, q_p, q_v, q_c, q_i, u, v, f_{\mathrm{cld}})_k^{n+1} &= (q_n^0, q_p^0, q_v^0, q_c^0, q_i^0, u^0, v^0, 0)_k, \qquad k \ge k_{\mathrm{top,crm}}
\end{aligned} \tag{8.15}
$$

ここで $P_{b,k}$ および $P_{i,b,k}$ は層 $k$ へ流入する積算下方総降水・氷降水質量、$T_{\mathrm{after},k} = T_{\mathrm{base},k} - (L_{v0}\Delta m_{\mathrm{evap},k} + L_{f0}\Delta m_{\mathrm{sub},k})/(c_{pd}\Delta m_k)$ である。格子平均の飽和不足 $q_{\mathrm{sat,eq},k} - \bar{q}_{v,k} = (1 - f_{\mathrm{cld},k})(q_{\mathrm{sat,eq},k} - q_{v,\mathrm{clr},k})$ 自体が既に晴天域割合を含んでいるため（式 8.14d の $W_{\mathrm{wb},i,k}$ も同様）、$W_{\mathrm{sub},i,k}$ および $W_{\mathrm{evap},k}$ では $(1 - f_{\mathrm{cld},k})$ を重複乗算しない。

オイラーセル固定の降水ロッキングを起こさずに数時間規模の対流自己組織化、伝播するメソ対流系（MCS）、および日周期地表面浮力位相遅れを表現するため（Mapes & Neale, 2011; Colin et al., 2019）、2 種の予報型対流組織化スカラー $M_{p,\mathrm{fast}}$（$\tau_{\mathrm{fast}} = 3\ \mathrm{h}$）および $M_{p,\mathrm{slow}}$（$\tau_{\mathrm{slow}} = 10\ \mathrm{h}$）を高度 $0.8\text{–}5.2\ \mathrm{km}$ AGL の操舵風により SCVT ボロノイセル間で厳密偏差形式移流（`advect_convective_memory_scvt`, CFL $\le 0.85$）し、霧雨閾値以上の組織化降水（$P_{\mathrm{tot}} > 2.5\ \mathrm{mm\ d^{-1}}$）で駆動し、日周期地表面浮力記憶 $M_{B,\mathrm{slow}}$（$\tau_B = 3\ \mathrm{h}$）と併せて厳密指数積分で更新する：

$$
\begin{aligned}
M_{p,c}^{*} &= \operatorname{clamp}\!\left(M_{p,c}^n - \frac{\Delta t}{A_c}\sum_{e\in E(c)}\min\!\left(1,\ \frac{0.85}{\mathrm{CFL}_c}\right)\Delta t\,\max\big(-s_{c,e}l_e\bar{u}_{\mathrm{steer},e},\ 0\big)\big(M_{p,c}^n - M_{p,\mathrm{nb}(e)}^n\big),\ 0,\ 500\right), \\
P_{\mathrm{org}} &= \max\!\big(P_{\mathrm{tot}}\ [\mathrm{mm\ d^{-1}}] - 2.5,\ 0\big), \qquad M_{p,\{\mathrm{fast,slow}\}}^{n+1} = M_{p,\{\mathrm{fast,slow}\}}^{*} + \alpha_{\{\mathrm{fast,slow}\}}\big(P_{\mathrm{org}} - M_{p,\{\mathrm{fast,slow}\}}^{*}\big), \\
M_{B,\mathrm{slow}}^{n+1} &= M_{B,\mathrm{slow}}^n + \alpha_{3\mathrm{h}}\big(\max(B_{\mathrm{sfc}}, 0) - M_{B,\mathrm{slow}}^n\big), \qquad M_{\mathrm{org}} = \operatorname{clamp}\!\left(\frac{0.15\,M_{p,\mathrm{slow}}}{2.5},\ 0,\ 1\right)
\end{aligned} \tag{8.15b}
$$

学生セルのサブグリッド凝結物 $(q_c, q_i, q_p)$ および境界層偏差 $(\theta_{m,0}', q_{v,0}', u_0', v_0')$ は、前ステップ偏差へ累積させることなく MAML タイル上に厳密ゼロ平均・平均質量保存で直接再構成する（`reconstruct_subgrid_heterogeneity`, `apply_subgrid_surface_microclimate`, `apply_subgrid_coldpool_outflow`, `reconstruct_student_crm_w`）。雲の鉛直重なりには $\rho_{d,k}\theta_{m,k}$ に基づく ISCCP 3 レジーム気圧区分（下層雲層 `band_k = 0` を $\mathrm{reg\_shift}_k = 0$ で水平コヒーレントに保ち、中層・上層対流バンドを決定論的セル・バンドハッシュで非相関化; Barker, 2008）と $6\ \mathrm{g\ kg^{-1}}$ の物理的雲内凝結物上限を適用する。冷気プール流出は予測ガスト風速 $u_{\mathrm{gust}}$ をサブグリッド温度勾配 $\nabla_{x,y}\Delta\theta'_{m,\mathrm{cp}}$ の下り方向へ向け、タイル平均を差し引いて親格子運動量を厳密保存しつつ渦運動エネルギーを $\overline{u_{\mathrm{gust}}^2}$（上限 $2$ 倍）へ一致させ、さらに学生鉛直速度 $w$ を $900\ \mathrm{s}$ 時定数で、2 モーメント $(N_c, N_i)$ を $1800\ \mathrm{s}$ 時定数で活性 CCN・Cooper/DeMott INP 平衡値へ緩和する：

$$
\begin{aligned}
\mathrm{band}_k &= \begin{cases} 0\ (\text{下層雲, }\mathrm{reg\_shift}_k = 0), & \rho_{d,k}\theta_{m,k} > 264.4, \\ 1\ (\text{中層雲}), & 193.8 \le \rho_{d,k}\theta_{m,k} \le 264.4, \\ 2\ (\text{上層雲}), & \rho_{d,k}\theta_{m,k} < 193.8, \end{cases} \qquad f_{c,\mathrm{eff},k} = \operatorname{clamp}\!\left(\max\!\left(f_{\mathrm{cld},k},\ \frac{q_{c,k}+q_{i,k}}{0.006}\right),\ \frac{1}{n_{\mathrm{sub}}},\ 1\right), \\
\mathbf{u}_{\mathrm{raw},s} &= u_{\mathrm{gust},s}\,\frac{\nabla_{x,y}\Delta\theta'_{m,\mathrm{cp},s}}{\max(|\nabla_{x,y}\Delta\theta'_{m,\mathrm{cp},s}|,\ 10^{-4})}, \qquad \mathbf{u}_{0,s} = \overline{\mathbf{u}}_0 + s_{\mathrm{EKE}}\big(\mathbf{u}_{\mathrm{raw},s} - \overline{\mathbf{u}}_{\mathrm{raw}}\big)
\end{aligned} \tag{8.15c}
$$

裾の重い雲凝結物・降水分布上で不偏な条件付き期待値を得るため、CRM 代理モデルは 2 つの認識ヘッド $h \in \{a, b\}$ 上で厳密適切 MSE 損失（ヘッド間の逆相関相殺を防ぐヘッド別平均二乗バイアス項を用い、スケール済みプロファイル、境界層重み付き気温、鉛直差分 $\Delta_z T, \Delta_z q_n, \Delta_z q_c, \Delta_z q_i, \Delta_z f_{\mathrm{cld}}$、降水・$f_{\mathrm{prec}}$、列平均 $\overline{T}$・$\overline{q_n}$、ISCCP/CALIPSO 気圧帯別（$p \ge 680\ \mathrm{hPa}$、$440\text{–}680\ \mathrm{hPa}$、$p < 440\ \mathrm{hPa}$）雲量・雲水量経路、1 ステップ傾向 $\Delta q_n$・$\Delta T$、相対湿度正規化対流圏および熱帯圏界面層（TTL）全層水分、線形 LWP/IWP/RWP 経路、点別層質量積分水分・氷量誤差、各層および 4 高度帯質量積分 $\Delta q_n$・$\Delta T$ 平均バイアス、入力状態条件付き 3 区分 IWP・2 区分 RWP・晴天/低 LWP レジーム平均バイアス（および晴天対流圏下層 $\Delta T$ バイアス）、ならびに気柱平均加熱率を網羅）、過冷却混相領域で $q_{\mathrm{cld}}^2 f_{\mathrm{ice}}(1 - f_{\mathrm{ice}})$ の勾配消失を防ぐ生ロジット $r_{4,k}$ への質量重み付き混相氷相率二値交差エントロピー損失と 4 温度帯平均バイアス項（$[-10,0)$、$[-20,-10)$、$[-30,-20)$、$[-40,-30)\ ^\circ\mathrm{C}$）、上昇流質量フラックスゲート $\sigma(r_{1,k})$ の鉛直 2 階差分平滑化項、および $[-10, 10]$ 内で勾配を一切持たないデッドゾーンロジットペナルティを最小化する：

$$
\begin{aligned}
\mathcal{L}_{\mathrm{CRM}} &= \sum_{m=0}^{7} w_m\,\mathrm{MSE}\big(\hat{P}_m, P_m^{\mathrm{tgt}}\big) + 2\,\mathrm{MSE}_w(\hat{T}, T^{\mathrm{tgt}}) + 1.2\,\mathrm{MSE}(\Delta_z\hat{T}, \Delta_z T^{\mathrm{tgt}}) + \mathcal{L}_{\Delta_z q} + \mathcal{L}_{\mathrm{scal}} + \mathcal{L}_{\mathrm{mean}} + \mathcal{L}_{\mathrm{band},p} + \mathcal{L}_{\Delta} \\
&\quad + \mathcal{L}_{\mathrm{RH}} + 0.8\,\mathcal{L}_{\mathrm{RH,TTL}} + \mathcal{L}_{\mathrm{path}} + 1.0\,\mathcal{L}_{\Delta m,q_n} + 1.0\,\mathcal{L}_{\Delta m,q_i} + \mathcal{L}_{\mathrm{reg,in}} + 2.5\,\mathcal{L}_{\mathrm{BCE},f_{\mathrm{ice}}} + 4.0\,\mathcal{L}_{\mathrm{bin},f_{\mathrm{ice}}} \\
&\quad + 1.5\,\mathcal{L}_{\mathrm{smooth},m_{\mathrm{up}}} + 0.5\,\mathcal{L}_{\mathrm{smooth},f_{\mathrm{sed},i}} + 0.6\,\mathcal{L}_{\mathrm{spatial}} + 10^{-4}\Big(\overline{\max(|p_{\mathrm{both}}| - 10,\ 0)^2} + \overline{\max(|s_{\mathrm{both}}| - 10,\ 0)^2}\Big)
\end{aligned} \tag{8.15d}
$$

ここで $w = (2.0, 2.5, 0.8, 1.5, 1.5, 0.5, 0.5, 1.8)$ は 8 本のプロファイルチャンネル重み、$\mathcal{L}_{\mathrm{RH,TTL}} = \overline{\big((\hat{q}_n - q_n^{\mathrm{tgt}})/\max(q_{\mathrm{sat,in}}, 2\times 10^{-5})\big)^2}$ は熱帯圏界面層を含む全活性 CRM 層上の相対湿度誤差、$\mathcal{L}_{\Delta m,q_n} = \overline{\big(\Delta m(\hat{q}_n - q_n^{\mathrm{tgt}})\times 10^3 / 15\big)^2}$ および $\mathcal{L}_{\Delta m,q_i} = \overline{\big(\Delta m(\hat{q}_i - q_i^{\mathrm{tgt}})\times 10^3 / 4\big)^2}$ は点別層質量積分水分・氷量誤差、$\mathcal{L}_{\mathrm{reg,in}}$ は事前状態 IWP（$< 10$、$[10, 100)$、$\ge 100\ \mathrm{g\ m^{-2}}$；IWP スケール $1/5, 1/8, 1/12\ \mathrm{g\ m^{-2}}$、降水スケール $1/0.4, 1/0.8, 1/1.5\ \mathrm{mm\ d^{-1}}$、重み $2.0$）と事前状態 RWP（$< 20$、$\ge 20\ \mathrm{g\ m^{-2}}$；RWP スケール $1/10, 1/30\ \mathrm{g\ m^{-2}}$、降水スケール $1/0.4, 1/2.0\ \mathrm{mm\ d^{-1}}$、重み $1.5$）および事前状態 LWP による晴天・低 LWP・高 LWP レジームバイアス項（$< 10$、$[10, 100)$、$\ge 100\ \mathrm{g\ m^{-2}}$；LWP スケール $1/3, 1/8, 1/25\ \mathrm{g\ m^{-2}}$、下位 2 区分の $k < 10$ 質量加重 $\Delta T$ バイアススケール $1/0.015, 1/0.025\ \mathrm{K}$、重み $1.5$；線形平均 LWP 項スケール $1/10\ \mathrm{g\ m^{-2}}$、重み $2.5$；OOD 能動学習スロットの点別サンプル重み $w_{\mathrm{pt}} = 0.15 + 0.85\,\mathbb{I}_{\mathrm{strat}}$；教師側水分ターゲットは静的密度クロージャとの厳密水収支整合のため $\rho_{\mathrm{post}}/\rho_{\mathrm{pre}}$ で $\rho_{\mathrm{pre}}$ 上へ写像）で条件付けたヘッド別平均二乗バイアス、$\mathcal{L}_{\mathrm{smooth},m_{\mathrm{up}}} = \overline{\big(\sigma(r_{1,k+1}) - 2\sigma(r_{1,k}) + \sigma(r_{1,k-1})\big)^2}$ は $2\Delta z$ 上昇流振動を抑制する平滑化項、$p_{\mathrm{both}}, s_{\mathrm{both}}$ は両ヘッドから連結した生プロファイル・スカラーロジット、$\mathcal{L}_{\mathrm{spatial}}$ は雲・降水配置交差エントロピーおよび冷気プール Smooth-$L_1$ 損失（`_compute_spatial_placement_loss`）である。

放射 ICA 保存専用クロージャ（`apply_exact_rad_conservation_closure`, `rad_distill_closure_col`）は調整パラメータや解析的放射伝達式を一切持たない。短波フラックスは $[0, S_{\mathrm{inc}}]$ 上の 6 経路 `softmax` エネルギー単体（TOA 反射を暗黙の基準ロジット 0 に固定）で表現し、あらゆる入力で $0 \le F_{\mathrm{SW,sfc,net}} \le \mathrm{ASR} \le S_{\mathrm{inc}}$ を代数的に保証する。長波フラックスは $T_{\mathrm{max,eff}} = \max(T_{\mathrm{sfc}}, T_{\mathrm{col,max}})$ に基づく熱力学第 2 法則 Schwarzschild 黒体上限および Kirchhoff 地表放射収支に従い、各層放射加熱率には層フラックス発散 `tanh` 上限と厳密気柱エネルギー閉合を適用する。学習は厳密適切 MSE 損失（ヘッド別平均二乗バイアス評価および `head_a` 推論整合）、定数シフト零空間ゲージ固定、およびデッドゾーンロジットペナルティを最小化する：

$$
\begin{aligned}
\mathbf{p}_{\mathrm{SW}} &= \operatorname{softmax}\!\big(s_0, s_1, s_2, s_3, s_4, 0\big), \qquad F_{\mathrm{SW},j} = p_{\mathrm{SW},j}\,S_{\mathrm{inc}}\quad (j \in \{1\mathrm{dir}, 1\mathrm{dif}, 2\mathrm{dir}, 2\mathrm{dif}\}), \\
F_{\mathrm{SW,sfc}}^{\mathrm{net}} &= \sum_{j=0}^{3}(1 - \alpha_j)F_{\mathrm{SW},j}, \qquad \mathrm{ASR} = F_{\mathrm{SW,sfc}}^{\mathrm{net}} + p_{\mathrm{SW},4}\,S_{\mathrm{inc}}, \\
E_{b,\mathrm{sfc}} &= \sigma_{\mathrm{SB}} T_{\mathrm{sfc}}^4, \qquad E_{b,\max} = \sigma_{\mathrm{SB}} T_{\mathrm{max,eff}}^4, \qquad T_{\mathrm{max,eff}} = \max(T_{\mathrm{sfc}}, T_{\mathrm{col,max}}), \\
F_{\mathrm{LW},\downarrow} &= \sigma(s_5)\,E_{b,\max}, \qquad \mathrm{OLR} = \sigma(s_6)\,E_{b,\max}, \qquad F_{\mathrm{LW,sfc}}^{\mathrm{net}} = \varepsilon_{\mathrm{sfc}}(F_{\mathrm{LW},\downarrow} - E_{b,\mathrm{sfc}}), \\
Q_{\mathrm{bound},k} &= \frac{S_{\mathrm{inc}} + 2 E_{b,\max}}{\max(c_{p,\mathrm{moist},k}\Delta m_k, 1)}, \qquad Q_{\mathrm{rad},k}^{\mathrm{raw}} = Q_{\mathrm{bound},k}\tanh\!\left(\frac{\hat{q}_{\mathrm{rad},k} / 86400}{Q_{\mathrm{bound},k}}\right), \\
Q_{\mathrm{rad},k} &= Q_{\mathrm{rad},k}^{\mathrm{raw}} + \frac{(\mathrm{ASR} - \mathrm{OLR}) - (F_{\mathrm{SW,sfc}}^{\mathrm{net}} + F_{\mathrm{LW,sfc}}^{\mathrm{net}}) - \sum_j c_{p,\mathrm{moist},j}\Delta m_j Q_{\mathrm{rad},j}^{\mathrm{raw}}}{\max(\sum_j c_{p,\mathrm{moist},j}\Delta m_j, 1)}, \\
\mathcal{L}_{\mathrm{rad}} &= 0.05\,\mathcal{L}_{Q,\mathrm{unif}} + 2.0\,\mathcal{L}_{Q,\mathrm{mass}} + \mathcal{L}_{Q,\mathrm{mean}} + \mathcal{L}_{\mathrm{flux}} + \mathcal{L}_{\mathrm{flux,mean}} + 5\times 10^{-3}\big(\overline{\bar{q}_a^2} + \overline{\bar{q}_b^2}\big) + 10^{-4}\mathcal{R}_{\mathrm{dz}}(q, s)
\end{aligned} \tag{8.16}
$$

ここで $\mathcal{L}_{Q,\mathrm{unif}}, \mathcal{L}_{Q,\mathrm{mass}}, \mathcal{L}_{Q,\mathrm{mean}}$, $\mathcal{L}_{\mathrm{flux}}$, および $\mathcal{L}_{\mathrm{flux,mean}}$ は $0.01\ (\mathrm{W\ m^{-2}})^{-1}$ でスケーリングした 7 フラックス出力に重み $(2, 2, 2, 2, 16, 6, 6)\times 100$（サンプル毎）および $\times 200$（バッチ平均）を付した厳密適切 MSE 項であり、$\mathcal{R}_{\mathrm{dz}}$ は $|q| > 25$ および $|s| > 12$ の外側のみに二次ペナルティを課す。

発雷蒸留（`step_ossp_distilled_lightning`, `src/aoba/lightning_explicit.py`）では、`LightningSelfDistillNet` が経験的クロージャ閾値を排した純粋物理的な混相存在ガード（$g_{\mathrm{mix}} = \mathbb{I}[\mathrm{IWP}_{\mathrm{mix}} > 10^{-5}\ \mathrm{kg\ m^{-2}} \land \mathrm{LWC}_{\mathrm{mix}} > 10^{-6}\ \mathrm{kg\ m^{-2}}]$）のみを適用し、二値交差エントロピー、全天シフト Poisson 逸脱度（$\epsilon_a = 10^{-2}$）、条件付き活発嵐シフト Poisson 逸脱度（$\epsilon_+ = 1.0$；バッチ平均スカラー正規化により対数中央値 Jensen バイアスを排除）、IC/CG ロジット交差エントロピー、および冷雲厚 MSE で二重領域 GPU バッファ上をエンドツーエンド学習する：

$$
\begin{aligned}
p_{\mathrm{strike}} &= g_{\mathrm{mix}}\,\sigma(\ell_p), \qquad F_{\mathrm{cell}} = p_{\mathrm{strike}}\,F_{\mathrm{scale}}\operatorname{expm1}\!\big(\min(\operatorname{softplus}(r_{\ln F}),\ 14.0)\big), \qquad F_{\mathrm{scale}} = 10^{-13}\ \mathrm{flashes\ m^{-2}\ s^{-1}}, \\
D_{\mathrm{Pois}}(\mu, y;\,\epsilon) &= \max\!\left((\mu - y) - (y + \epsilon)\ln\!\frac{\mu + \epsilon}{y + \epsilon},\ 0\right), \\
\mathcal{L}_{\mathrm{lt}} &= \mathcal{L}_{\mathrm{BCE}}(p_{\mathrm{strike}}, h) + 0.5\,\frac{\overline{D_{\mathrm{Pois}}(\mu, y;\,\epsilon_a)}}{\max(\bar{y},\,0.5)} + 0.25\,\mathcal{L}_{\mathrm{CCD,all}} + \mathbb{I}_{\mathrm{act}}\!\left(\frac{\overline{D_{\mathrm{Pois}}(\mu_+, y_+;\,\epsilon_+)}}{\max(\bar{y}_+,\,5.0)} + 0.35\,\mathcal{L}_{\mathrm{BCE}}(\ell_{\mathrm{CG}}, f_{\mathrm{CG}}) + 0.75\,\mathcal{L}_{\mathrm{CCD,act}}\right)
\end{aligned} \tag{8.16b}
$$

ここで $\mu_+ = \operatorname{expm1}(\min(\operatorname{softplus}(r_{\ln F}), 14.0))$、$\mu = p_{\mathrm{strike}}\mu_+$、$y = F^{\mathrm{tgt}} / F_{\mathrm{scale}}$、$\bar{y}, \bar{y}_+$ は勾配切り離し済みのバッチ平均スカラーであり、一意な線形期待値最小解 $\mu^* = \mathbb{E}[Y \mid \mathbf{x}]$ を保存する。$\mathbb{I}_{\mathrm{act}}$ は活発嵐バッファ充填時のマスクである。

#### 8.7.4 事前更新シャドウ標本外検証指標

`enable_distill_shadow_diag` が有効な場合、各代理モデルはオンライン勾配更新の直前に成熟した層化教師カラム（`slot_age >= 4`）上でシャドウ評価される（`evaluate_crm_shadow_on_teachers`, `evaluate_rad_shadow_on_teachers`）。これにより、モデル状態や学習軌道に一切影響を与えずに、$\mathrm{CO}_2$ 急増などのレジーム遷移時における物理モデルと代理モデルの不偏な事前更新（prequential）乖離を連続計測できる。ホスト大気結合の一致度は、鉛直プロファイル（$\theta_m, q_n, q_c + q_i, u, v$）を乾燥空気層質量 $\Delta m_{k,i} = \rho_{d,k,i}\Delta z_{k,i}$ で、放射加熱率 $Q_{\mathrm{rad}}$ を湿潤熱容量 $c_{p,\mathrm{moist},k,i}\Delta m_{k,i}$ で重み付けして評価し、セル平均降水 $P$ および大気上端放射フラックス $(\mathrm{OLR}, \mathrm{ASR})$ と併せて記録する：

$$
\begin{aligned}
\mathrm{RMSE}_{\mathrm{atm}}(\psi) &= \sqrt{\frac{\sum_{i\in\mathcal{T}}\sum_{k=0}^{N_z-1} \Delta m_{k,i}\big(\hat{\psi}_{k,i} - \psi_{k,i}^{\mathrm{phys}}\big)^2}{\sum_{i\in\mathcal{T}}\sum_{k=0}^{N_z-1} \Delta m_{k,i}}}, \\
\mathrm{RMSE}_{\mathrm{rad}}(Q_{\mathrm{rad}}) &= \sqrt{\frac{\sum_{m\in\mathcal{T}_{\mathrm{rad}}}\sum_{k=0}^{N_z-1} c_{p,\mathrm{moist},k,m}\Delta m_{k,m}\big(\hat{Q}_{\mathrm{rad},k,m} - Q_{\mathrm{rad},k,m}^{\mathrm{phys}}\big)^2}{\sum_{m\in\mathcal{T}_{\mathrm{rad}}}\sum_{k=0}^{N_z-1} c_{p,\mathrm{moist},k,m}\Delta m_{k,m}}}
\end{aligned} \tag{8.17}
$$

ここで $\mathcal{T}$ は評価対象となる成熟層化教師ホスト列集合、$\mathcal{T}_{\mathrm{rad}}$ は教師放射サブカラム集合、$\hat{\psi}$ は更新前の代理予測値、$\psi^{\mathrm{phys}}$ は物理 CRM または放射伝達スキームの計算値である。陸面タイル結合の一致度は MAML タイル解像度 $(N_{y,\mathrm{tile}}, N_{x,\mathrm{tile}})$ 上の陸面タイル（$\mathbb{I}_{\mathrm{land},i,j} = 1$）に限定し、学生セルと同一の順位重み付きタイル降水・ゼロ平均冷気プール微気候 $(\theta_{m,0}, q_{v,0})$・ガスト補正地表風速 $|\mathbf{u}_0|$ の再構成結果、およびタイル別下向き短波放射（$\mathrm{SW}_\downarrow$）・光合成有効放射（$\mathrm{PAR}$）・下向き長波放射（$\mathrm{LW}_\downarrow$）を物理出力と比較する：

$$
\begin{aligned}
\mathrm{RMSE}_{\mathrm{land}}(\phi) &= \sqrt{\frac{\sum_{i\in\mathcal{T}}\sum_{j=1}^{N_{\mathrm{tile}}} \mathbb{I}_{\mathrm{land},i,j}\big(\hat{\phi}_{i,j} - \phi_{i,j}^{\mathrm{phys}}\big)^2}{\sum_{i\in\mathcal{T}}\sum_{j=1}^{N_{\mathrm{tile}}} \mathbb{I}_{\mathrm{land},i,j}}}, \\
r_{\mathrm{land,anom}}(P) &= \operatorname{corr}_{\mathbb{I}_{\mathrm{land}}=1}\!\left(\hat{P}_{i,j} - \overline{\hat{P}}_i,\ P_{i,j}^{\mathrm{phys}} - \overline{P}_i^{\mathrm{phys}}\right)
\end{aligned} \tag{8.18}
$$

ここで $\phi \in \{\theta_{m,0}, q_{v,0}, |\mathbf{u}_0|, P_{\mathrm{tile}}, \mathrm{SW}_\downarrow, \mathrm{PAR}, \mathrm{LW}_\downarrow\}$ であり、上線はホストセル内のタイル平均を表す。

### 8.8 統一 $24\times 24$ 陸面・地形・海岸線・海洋マイクロサーフェスとフーリエ周期結合 (`src/aoba/microsurface_24.py`, `src/aoba/ocean_coupler.py`)

`enable_microsurface_24 = true` 時、各ホスト SCVT セルは Earth2014 サブグリッド標高・局所斜面勾配・海岸線・沖向き法線を保持する静的な $24\times 24$ 接平面マイクロサーフェスを持ち、生徒 CRM は陸面と放射における晴天率およびサブグリッド雲・降水非一様性を維持するため $(n_{y,t}, n_{x,t})$ タイル配置を保持する。幅 $W_i = \sqrt{A_i}$ のホスト $24\times 24$ パッチを領域幅 $L_{\mathrm{CRM}}$ の二重周期 $24\times 24$ 教師 CRM へ急峻な海岸斜面でのギブス振動なしに射影するため、各物理量 $X$ を厳密セル平均 $\bar{X}$、$C^\infty$ 周期基本余弦モードへ滑らかに写像される非周期一次傾斜 $(g_x\xi + g_y\eta)$、およびスケール比パラメータ $\alpha_i = \operatorname{clamp}(L_{\mathrm{CRM}}/W_i, 0.05, 1.0)$ により 2 次元実フーリエ空間で等方フィルタリングされる周期残差 $X_{\mathrm{per}}$ に分解する：

$$
\begin{aligned}
\hat{X}_{\mathrm{per}}(\mathbf{k}) &= \mathcal{F}_{2\mathrm{D}}\big(X - \bar{X} - g_x\xi - g_y\eta\big), \qquad H(|\mathbf{k}|; \alpha_i) = \alpha_i + (1 - \alpha_i)\,\frac{1}{2}\left[1 + \cos\!\left(\pi\operatorname{clamp}\!\left(\frac{|\mathbf{k}| - 6}{6},\,0,\,1\right)\right)\right], \\
\widetilde{X}_{\mathrm{CRM}} &= \bar{X} - \frac{\alpha_i}{2\sqrt{2}}\big(g_x\cos(2\pi u) + g_y\cos(2\pi v)\big) + \mathcal{F}_{2\mathrm{D}}^{-1}\!\Big(H(|\mathbf{k}|; \alpha_i)\,\hat{X}_{\mathrm{per}}(\mathbf{k})\Big)
\end{aligned} \tag{8.19}
$$

ここで $(\xi, \eta) \in (-0.5, 0.5)^2$ は中心化接平面座標、$(u, v) = (\xi + 0.5, \eta + 0.5)$ であり、一次傾斜除去は周期境界ジャンプが最大内部差分を $1.5$ 倍以上超える場合のみ滑らかに有効化され、$\alpha_i \to 1$ では厳密な恒等写像へ収束する。

海洋サブピクセル上のサブグリッド海面水温偏差 $\Delta T_{24}$ は、ホスト SST 勾配、未解像ロスビー変形半径の沿岸エクマン湧昇冷水フィラメント（海洋風応力 $\boldsymbol{\tau}_{\mathrm{ocn}} = -\boldsymbol{\tau}_{\mathrm{sfc}}$ および未解像渦率 $1 - R_{\mathrm{Hallberg}}$）、および $\sqrt{E_{\mathrm{eddy}}}$ に比例する零平均中規模渦 SST 分散を合成し、沿岸下部対流圏安定度ブースト $\Delta\mathrm{EIS}$ と同一親大気セル $p$ 内の高解像度海洋子セル $j\in\mathcal{V}_p$ 間の零和熱フラックス差分配分を伴う：

$$
\begin{aligned}
\mathbf{M}_{\mathrm{Ek}} &= \frac{\boldsymbol{\tau}_{\mathrm{ocn}} \times \hat{\mathbf{z}}}{\rho_0 f}, \qquad \Delta T_{\mathrm{up}} = -1.65\,(1 - R_{\mathrm{GM}})\,\max(\mathbf{M}_{\mathrm{Ek}}\cdot\hat{\mathbf{n}}_{\mathrm{off}},\,0)\,\exp\!\left(-\frac{d_{\mathrm{coast}}}{28\ \mathrm{km}}\right), \\
\Delta T_{24}' &= \Delta T_{\mathrm{grad}} + \Delta T_{\mathrm{up}} + \min\!\left(2.2\sqrt{E_{\mathrm{eddy}}}\,(1 - R_{\mathrm{GM}}),\,1.5\right)\eta_{\mathrm{eddy}}, \qquad \Delta T_{24} = \Delta T_{24}' - \overline{\Delta T_{24}'}^{\,\mathrm{wet}}, \\
\Delta\mathrm{EIS} &= \operatorname{clamp}\!\big(0.55\max(-\Delta T_{\mathrm{up}}),\,0,\,2.2\big), \qquad \Delta Q_j = \lambda_{QT}(T_j - \bar{T}_p) - \overline{\lambda_{QT}(T - \bar{T}_p)}^{\,\mathcal{V}_p}
\end{aligned} \tag{8.20}
$$

ここで $\hat{\mathbf{n}}_{\mathrm{off}}$ は沖向き単位法線、$d_{\mathrm{coast}}$ は海岸からの距離、$\eta_{\mathrm{eddy}}$ は決定論的零平均単位分散パターン、$\lambda_{QT} = -35\ \mathrm{W\ m^{-2}\ K^{-1}}$ である。

陸上サブピクセルでは、周期射影された標高偏差 $h_{\mathrm{per}}$ に沿う風上上昇が地上高度とともに指数減衰（$H_{\mathrm{oro}} = 1500\ \mathrm{m}$）する水平平均零の鉛直流強制 $w_{\mathrm{oro}}$ を生成し、地形勾配 $(\partial_x h, \partial_y h)$ がセル平均水平ビームフラックスを保存しつつ直達短波放射を変調する：

$$
\begin{aligned}
w_{\mathrm{sfc}} &= \mathbf{u}_{\mathrm{low}}\cdot\nabla_h h_{\mathrm{per}} - \overline{\mathbf{u}_{\mathrm{low}}\cdot\nabla_h h_{\mathrm{per}}}, \qquad w_{\mathrm{oro}}(z_{\mathrm{rel}}) = w_{\mathrm{sfc}}\exp\!\left(-\frac{\max(z_{\mathrm{rel}},\,0)}{H_{\mathrm{oro}}}\right), \\
f_{\mathrm{SW},24} &= \frac{\max(\mu_0 - s_E\partial_x h - s_N\partial_y h,\,0)}{\overline{\max(\mu_0 - s_E\partial_x h - s_N\partial_y h,\,0)}}
\end{aligned} \tag{8.21}
$$

ここで $\mathbf{u}_{\mathrm{low}}$ は最下層ホスト風、$\mu_0$ は太陽天頂角余弦、$(s_E, s_N)$ は局所太陽単位ベクトルの東西・南北成分である。

---

---

## 9. 海洋循環 (`ocean_mode`)・独立高解像海洋・波浪・EVP–ITD 海氷・FlexPFT 海洋 BGC

海洋は日変化する表層スキン加熱から千年規模の深層子午面循環・炭酸塩緩衝作用に至る幅広い時間スケールで地球気候を制御する。AOBA は球面重心ボロノイ格子 (SCVT) 上で、海面放射・乱流フラックス、多層熱力学・力学海氷、予報表面波浪、選択制海洋力学ソルバ、および 10 変数海洋生物地球化学モデルを双方向結合する。海洋中規模渦や境界流のロスビー変形半径は大気総観場よりはるかに小さいため、AOBA では海洋・海氷・波浪・海洋 BGC を大気より高解像度の独立した海洋ボロノイ格子 (`ocean_glevel > glevel`) 上で実行し、質量・エンタルピー保存型カプラーで結合できる。

### 9.1 選択制海洋モード (`ocean_mode`) と単体 OMIP 大気境界強制 (`src/aoba/ocean_atmos_forcing.py`)

研究目的に応じた計算コストと物理的網羅性の選択のため、`[forcing] ocean_mode` は共通の海面フラックス・海氷・結合インターフェースを共有する 4 つの海洋実行モードを提供する：

| `ocean_mode` | 鉛直構造・実行対象 | 利点 | 制約・留意点 |
| :--- | :--- | :--- | :--- |
| `"ekman_sw"` | 1.5 層（混合層＋還元重力躍層） | 処方 $Q$ フラックスなしで赤道湧昇・ロスビー/ケルビン波・亜熱帯還流を極めて高速に再現でき、数年で平衡に達する。 | 塩分・深層水形成・熱塩循環 (AMOC)・深海熱吸収および 3D 海洋生物地球化学を表現できない。 |
| `"ogcm_3d"` *(既定)* | 3 次元多層（既定 64 層ストレッチ格子 / 表層 $10\ \mathrm{m}$ 〜深海 $5500\ \mathrm{m}$） | 実海底地形上の水温・塩分・海面高度・AMOC/ACC・KPP/潮汐混合・GM90/サブメソ・海洋 BGC を一貫して再現でき、`ocean_glevel > glevel` で高解像化も可能。 | 深海熱塩平衡には数百年〜千年規模のスピンアップを要し、順圧サブサイクルおよび 3D 移流拡散に伴う計算負荷が大きい。 |
| `"prescribed_sst"` | AGCM 大気単体（HadISST1・AOBA Zarr 出力・格子 NPZ・解析気候値＋一律摂動 `amip_sst_offset_k`） | 観測や結合ランの海面水温・海氷被覆のもとで大気・雲・放射・エアロゾル・陸面応答を純粋に分離評価できる（CMIP7 DECK AMIP および AMIP+4K）。 | 境界水温・海氷が固定されるため海洋熱吸収および海洋–大気双方向フィードバックは作用しない。 |
| `"ogcm_only"` | OGCM 海洋・海氷・波浪・海洋 BGC 単体（OMIP 型規定大気境界強制） | 3 次元大気力学・CRM/OSSP・放射・陸面をスキップし、規定海上大気・放射・降水・流出・海面塩分緩和（`ogcm_sss_restore_days`）のもとで 3D 海洋スピンアップや感度実験を高速実行できる。 | 大気気温・暴風帯・降水応答などの大気側フィードバックは `ogcm_forcing_path` または解析的季節気候値に固定される。 |

海洋単体モード（`"ogcm_only"`）では、`ogcm_forcing_path` により外部の OMIP 型 NetCDF/Zarr 大気データセットを読み込めるほか、外部指定がない場合には海洋メッシュの緯度 $\phi$・太陽天頂角余弦 $\mu_0$・大気上端日射量 $S_{\mathrm{TOA}}$・年内経過割合 $f_{\mathrm{yr}} = t_{\mathrm{yr}} - \lfloor t_{\mathrm{yr}} \rfloor$ のみから地図非依存の解析的季節大気強制を生成する。季節位相 $s_{\mathrm{yr}} = \sin[2\pi(f_{\mathrm{yr}} - 0.30)]$、緯度絶対値 $|\phi_{\mathrm{deg}}| = (180/\pi)|\phi|$、標準海面気圧 $p_s = 101325\ \mathrm{Pa}$ を用いると、海上気温 $T_a$（全球凍結実験時は $238.0 + 12.0\cos^2\phi$）、相対湿度 $80\%$ に対応する比湿 $q_a$、および 3 循環帯状・子午 $10\ \mathrm{m}$ 風 $(u_{10}, v_{10})$ は次式で与えられる：

$$
\begin{aligned}
T_a(\phi, t) &= \operatorname{clamp}\!\big(271.5 + 28.0\cos^2\phi + 7.5\sin(2\phi)\,s_{\mathrm{yr}},\ 242.0,\ 305.0\big), \\
q_a(\phi, t) &= \operatorname{clamp}\!\left(\frac{0.80 \cdot 0.622\,e_{\mathrm{sat}}(T_a)}{\max(p_s - 0.378\,e_{\mathrm{sat}}(T_a),\ 1000.0)},\ 10^{-5},\ 0.03\right), \\
u_{10}(\phi, t) &= -6.5\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 14}{14}\right)^2\right] + 9.5\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 48}{13}\right)^2\right] - 4.0\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 72}{12}\right)^2\right] + 2.0\,s_{\mathrm{yr}}\sin\phi, \\
v_{10}(\phi, t) &= -2.0\sin\phi\,\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 12}{15}\right)^2\right]
\end{aligned} \tag{9.1e}
$$

ここで $e_{\mathrm{sat}}(T_a) = 611.2\exp[17.67(T_a - 273.15)/\max(T_a - 29.65, 50.0)]\ \mathrm{Pa}$ は液水飽和水蒸気圧である。さらに下向き短波放射 $\mathrm{SW}_{\downarrow}$（可視 $52\%$・近赤外 $48\%$、$\mu_0 > 0.1$ で直達割合 $f_{\mathrm{dir}} = 0.65\mu_0$）、下向き長波放射 $\mathrm{LW}_{\downarrow}$、季節移動する熱帯収束帯 $\phi_{\mathrm{ITCZ}} = 5^\circ s_{\mathrm{yr}}$ を含む降水 $(P_{\mathrm{rain}}, P_{\mathrm{snow}})$、および地図非依存の解析参照海面塩分 $S_{\mathrm{ref}}(\phi)$（解析強制時は河川流出 $R_{\mathrm{runoff}} = 0$）は次式で規定される：

$$
\begin{aligned}
\mathcal{T}_{\mathrm{SW}}(\phi) &= 0.62\,\operatorname{clamp}\!\left(1 - 0.25\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 50}{18}\right)^2\right],\ 0.38,\ 0.75\right), \qquad \mathrm{SW}_{\downarrow} = \operatorname{clamp}\!\big(S_{\mathrm{TOA}}\mu_0\mathcal{T}_{\mathrm{SW}},\ 0,\ 1200\big), \\
\varepsilon_{\mathrm{sky}} &= \operatorname{clamp}\!\left(0.72 + 0.055\sqrt{e_{\mathrm{hPa}}} + 0.06\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 52}{16}\right)^2\right],\ 0.65,\ 0.96\right), \qquad \mathrm{LW}_{\downarrow} = \varepsilon_{\mathrm{sky}}\sigma T_a^4, \\
P_{\mathrm{tot}}(\phi, t) &= \frac{1}{86400}\left(6.8\exp\!\left[-\left(\frac{\phi_{\mathrm{deg}} - \phi_{\mathrm{ITCZ}}}{8.5}\right)^2\right] + 3.6\exp\!\left[-\left(\frac{|\phi_{\mathrm{deg}}| - 48}{14}\right)^2\right] + 0.7\right), \\
P_{\mathrm{snow}} &= P_{\mathrm{tot}}\,\mathbb{I}(T_a < 273.15), \qquad P_{\mathrm{rain}} = P_{\mathrm{tot}} - P_{\mathrm{snow}}, \\
S_{\mathrm{ref}}(\phi) &= \operatorname{clamp}\!\big(35.0 + 1.05\sin(2.5|\phi|) - 1.55\sin^4\phi,\ 31.5,\ 37.5\big)
\end{aligned} \tag{9.1f}
$$

ここで $e_{\mathrm{hPa}} = \operatorname{clamp}(0.80\,e_{\mathrm{sat}}(T_a)\cdot 0.01, 0.2, 45.0)\ \mathrm{hPa}$ は海面水蒸気圧である。海面乱流・放射フラックスは海洋表層流 $\mathbf{u}_o$ に対する相対風速を用いて `step_surface` で評価され、`ogcm_sss_restore_days` ($\tau_{\mathrm{SSS}} > 0$) が正のときは海洋湿潤セル上の最表層塩分 $S_1$ を $[5.0, 45.0]\ \mathrm{psu}$ の範囲内で参照海面塩分 $S_{\mathrm{ref}}$ へ厳密指数積分により緩和する：

$$
S_1^{n+1} = \operatorname{clamp}\!\left(S_1^* + \Big[1 - \exp\!\Big(-\frac{\Delta t_{\mathrm{ocn}}}{\tau_{\mathrm{SSS}}}\Big)\Big]\,\big(S_{\mathrm{ref}} - S_1^*\big),\ 5.0,\ 45.0\right) \tag{9.1d}
$$

ここで $S_1^*$ は海洋ステップ $\Delta t_{\mathrm{ocn}}$ の降水・蒸発・河川流出・3 次元移流・KPP/GM90 混合後の最表層塩分、$\tau_{\mathrm{SSS}} = 86400\ \text{ogcm\_sss\_restore\_days}\ [\mathrm{s}]$ である。

![図 9.1: 選択制海洋モデル・波浪・EVP-ITD 海氷・FlexPFT 海洋生物地球化学](assets/fig_06_ocean_ice_bgc.svg)

### 9.2 海面アルベド・クールスキン・混合層熱収支・Bitz–Lipscomb リード付き熱力学海氷 (`src/aoba/surface.py`)

全海洋格子では開水面と海氷域が混在する複合海面を介して大気と熱・水蒸気・運動量・放射を交換する。開水面の直達日射アルベド $\alpha_{\mathrm{dir}}(\mu_0)$ は低太陽高度で急増し（Briegleb et al., 1986, Eq. 11；散乱アルベド $0.06$）、海氷アルベドは海氷被覆率 $f_i$・氷上積雪被覆率 $f_{\mathrm{sn,ice}}$・融解池割合 $f_{\mathrm{pond}}$・湿雪アルベド低下・SNICAR 不純物（黒色炭素 BC・鉱物ダスト）黒化によって決まる。5 カテゴリ ITD の予報海氷面積 `f_ice_prog` が有効かつ $m_{\mathrm{ice}} > 10^{-6}\ \mathrm{kg\ m^{-2}}$ のときは $f_i$ にITD総面積 $\sum_n a_n$ を用い、それ以外では線形質量限界則 $f_{i,\mathrm{lin}} = \operatorname{clamp}(m_{\mathrm{ice}}/460, 0, 1)$（$M_{\mathrm{crit}} = 460\ \mathrm{kg\ m^{-2}} \approx 0.50\ \mathrm{m}$）を使用する。裸氷アルベドは氷表面温度重み $w_{\mathrm{melt,si}} = \operatorname{clamp}((T_i - (T_0 - 2.0))/2.0, 0, 1)$ により低温凍結裸海氷（可視 $\alpha_{\mathrm{si,cold,V}} = 0.86$、近赤外 $\alpha_{\mathrm{si,cold,N}} = 0.60$；Ebert & Curry, 1993）と融解期裸海氷（可視 $\alpha_{\mathrm{si,V}} = 0.78$、近赤外 $\alpha_{\mathrm{si,N}} = 0.43$；Perovich et al., 2002）の間を遷移し、融解池（可視 $0.27$、近赤外 $0.08$）の有効面積率は凍結蓋形成を表す $f_{p,\mathrm{eff}} = w_{\mathrm{melt,si}}\operatorname{clamp}(f_{\mathrm{pond}}, 0, 0.12)$ とする（予報値 $f_{\mathrm{pond}}$ はリード排水上限 $f_{\mathrm{pond,cap}}(f_i) = 0.12\big[0.15 + 0.85\operatorname{clamp}((f_i - 0.35)/0.50, 0, 1)\big]$、排水時定数 $271.65\ \mathrm{K}$ 以下で $\tau_{\mathrm{drain}} = 3\ \mathrm{d}$・高温時 $6\ \mathrm{d}$ で時間発展）。さらに湿雪重み $w_{\mathrm{wet}} = \operatorname{clamp}((T_i - 271.65)/1.5, 0, 1)$ および SNICAR 不純物黒化率 $d_{\mathrm{imp}}$ が適用される：

$$
\begin{aligned}
\alpha_{\mathrm{dir}}(\mu_0) &= \frac{0.026}{\mu_0^{1.7} + 0.065} + 0.15(\mu_0 - 0.1)(\mu_0 - 0.5)(\mu_0 - 1.0), \\
f_i &= \begin{cases} \operatorname{clamp}(f_{\mathrm{ice,prog}},\ 0,\ 1), & \text{ITD 有効かつ } m_{\mathrm{ice}} > 10^{-6}\ \mathrm{kg\ m^{-2}} \\ \operatorname{clamp}(m_{\mathrm{ice}}/760,\ 0,\ 1), & \text{それ以外} \end{cases}, \qquad f_{\mathrm{sn,ice}} = \tanh\!\left(\frac{\mathrm{SWE}_{\mathrm{ice}}}{15\max(f_i, 10^{-3})}\right), \\
\tau_{\mathrm{imp}} &= k_{\mathrm{BC}}\,m_{\mathrm{BC}} + k_{\mathrm{dust}}\,m_{\mathrm{dust}}, \qquad d_{\mathrm{imp}} = 0.45\,\frac{\tau_{\mathrm{imp}}}{1 + \tau_{\mathrm{imp}}}, \qquad \alpha_{\mathrm{sn,V}} = \alpha_{\mathrm{sn,V0}} - 0.12\,w_{\mathrm{wet}}, \qquad \alpha_{\mathrm{sn,N}} = \alpha_{\mathrm{sn,N0}} - 0.15\,w_{\mathrm{wet}}, \\
w_{\mathrm{melt,si}} &= \operatorname{clamp}\!\left(\frac{T_i - (T_0 - 2.0)}{2.0},\ 0,\ 1\right), \qquad f_{p,\mathrm{eff}} = w_{\mathrm{melt,si}}\operatorname{clamp}(f_{\mathrm{pond}},\ 0,\ 0.12), \\
\alpha_{\mathrm{si},b,\mathrm{eff}} &= \alpha_{\mathrm{si,cold},b} + w_{\mathrm{melt,si}}(\alpha_{\mathrm{si},b} - \alpha_{\mathrm{si,cold},b}) \quad (b\in\{\mathrm{V},\mathrm{N}\}), \\
\alpha_{\mathrm{ice,V}} &= \Big[(1 - f_{\mathrm{sn,ice}})\big((1 - f_{p,\mathrm{eff}})\alpha_{\mathrm{si,V,eff}} + 0.27\,f_{p,\mathrm{eff}}\big) + f_{\mathrm{sn,ice}}\alpha_{\mathrm{sn,V}}\Big](1 - d_{\mathrm{imp}}), \\
f_{\mathrm{pond}}^{n+1} &= \operatorname{clamp}\!\left(f_{\mathrm{pond}}^n\,e^{-\Delta t/\tau_{\mathrm{drain}}} + \frac{\Delta m_{\mathrm{melt}}}{600},\ 0,\ f_{\mathrm{pond,cap}}(f_i)\right), \qquad T_{f,\mathrm{ocn}}(S) = \operatorname{clamp}\!\big(T_0 - 0.054\,S,\ 268.0,\ T_0\big)
\end{aligned} \tag{9.1}
$$

ここで $T_0 = 273.15\ \mathrm{K}$ であり、近赤外海氷アルベド $\alpha_{\mathrm{ice,N}}$ には近赤外裸氷（$0.33$）・融解池（$0.08$）・湿雪値が適用される（表面熱収支ソルバ内の湿雪勾配は可視 $-0.16$・近赤外 $-0.24$）。開水面の粗度には波齢係数 $\chi_{\mathrm{drag}}$ を乗じた COARE 3.5 / Miller の Charnock 則を用い、海氷粗度（$z_{0m,\mathrm{ice}} = 10^{-3}\ \mathrm{m}$、$z_{0h,\mathrm{ice}} = z_{0q,\mathrm{ice}} = 2\times 10^{-4}\ \mathrm{m}$）と $f_i$ で線形混成する。

海氷内部の熱伝導は Bitz & Lipscomb (1999, Eqs. 1–12) に従い、有効海氷厚 $h_{i,\mathrm{eff}} = \max(m_{\mathrm{ice}}/(\rho_i\max(f_i, 0.05)), 0.05\ \mathrm{m})$（$\rho_i = 917\ \mathrm{kg\ m^{-3}}$）を層厚 $h_{\mathrm{lay}} = h_{i,\mathrm{eff}}/3$・バルク塩分 $S_i = 4\ \mathrm{psu}$ の 3 層に分割し、ブラインポケットの相変化潜熱を含む有効熱容量 $c_{\mathrm{eff}}(T_l, S_i)$（固体氷比熱 $c_{p,\mathrm{ice}} = 2106\ \mathrm{J\ kg^{-1}\ K^{-1}}$）のもとで解く。積雪熱抵抗 $h_{\mathrm{sn}}/k_{\mathrm{snow}}$（$h_{\mathrm{sn}} = \mathrm{SWE}_{\mathrm{ice}}/(\rho_{\mathrm{sn}}\max(f_i, 10^{-3}))$、$\rho_{\mathrm{sn}} = 300\ \mathrm{kg\ m^{-3}}$、$k_{\mathrm{snow}} = 0.30\ \mathrm{W\ m^{-1}\ K^{-1}}$）は海氷最上層半層（$k_{\mathrm{ice}} = 2.03\ \mathrm{W\ m^{-1}\ K^{-1}}$）と直列結合し、線形化大気応答係数 $\lambda_{\mathrm{atm}} = \rho_s c_p g_{a,h} + L_{s0}\rho_s g_{a,q}(\partial q_{\mathrm{sat},i}/\partial T) + 4\varepsilon_o\sigma T_i^3$ と底面凍結点 $T_{f,\mathrm{ocn}}$ の間で 3 層温度 $(T_{l,0}^{\mathrm{new}}, T_{l,1}^{\mathrm{new}}, T_{l,2}^{\mathrm{new}})$ を 3 重対角陰解法で連成解く。積雪荷重が海氷乾舷を超えると Leppäranta (1983) のアルキメデス冠水変成により過剰積雪（換算密度 $\rho_{s,\mathrm{fl}} = 330\ \mathrm{kg\ m^{-3}}$）と流入海水 $\Delta m_{\mathrm{sw,fl}}$ を海氷へ転換し、凍結潜熱 $L_{f0}\Delta m_{\mathrm{sw,fl}}$ を混合層へ還元する：

$$
\begin{aligned}
c_{\mathrm{eff},l} &= \frac{h_{\mathrm{lay}}}{\Delta t}\,\rho_i\!\left[c_{p,\mathrm{ice}} + \frac{\mu S_i L_{f0}}{\max(T_0 - \min(T_{l}, T_0 - 0.5),\ 0.5)^2}\right], \qquad k_{\mathrm{top}} = \left(\frac{0.5\,h_{\mathrm{lay}}}{k_{\mathrm{ice}}} + \frac{h_{\mathrm{sn}}}{k_{\mathrm{snow}}}\right)^{-1}, \\
k_{\mathrm{int}} &= \frac{k_{\mathrm{ice}}}{h_{\mathrm{lay}}}, \qquad k_{\mathrm{bot}} = \frac{k_{\mathrm{ice}}}{0.5\,h_{\mathrm{lay}}}, \qquad k_{\mathrm{sfc},0} = \frac{\lambda_{\mathrm{atm}} k_{\mathrm{top}}}{\lambda_{\mathrm{atm}} + k_{\mathrm{top}}}, \qquad T_{\mathrm{eq},0} = T_i + \operatorname{clamp}\!\left(\frac{R_{\mathrm{atm},i}}{\lambda_{\mathrm{atm}}},\ -30,\ 30\right), \\
(c_{\mathrm{eff},0} + k_{\mathrm{sfc},0} + k_{\mathrm{int}})\,T_{l,0}^{\mathrm{new}} - k_{\mathrm{int}}\,T_{l,1}^{\mathrm{new}} &= c_{\mathrm{eff},0} T_{l,0} + k_{\mathrm{sfc},0} T_{\mathrm{eq},0}, \\
-k_{\mathrm{int}}\,T_{l,0}^{\mathrm{new}} + (c_{\mathrm{eff},1} + 2 k_{\mathrm{int}})\,T_{l,1}^{\mathrm{new}} - k_{\mathrm{int}}\,T_{l,2}^{\mathrm{new}} &= c_{\mathrm{eff},1} T_{l,1}, \\
-k_{\mathrm{int}}\,T_{l,1}^{\mathrm{new}} + (c_{\mathrm{eff},2} + k_{\mathrm{int}} + k_{\mathrm{bot}})\,T_{l,2}^{\mathrm{new}} &= c_{\mathrm{eff},2} T_{l,2} + k_{\mathrm{bot}} T_{f,\mathrm{ocn}}, \\
T_i^{\mathrm{raw}} &= \frac{R_{\mathrm{atm},i} + \lambda_{\mathrm{atm}} T_i + k_{\mathrm{top}} T_{l,0}^{\mathrm{new}}}{\lambda_{\mathrm{atm}} + k_{\mathrm{top}}}, \qquad G_{oi} = k_{\mathrm{bot}}\big(T_{f,\mathrm{ocn}} - T_{l,2}^{\mathrm{new}}\big), \\
\Delta m_{\mathrm{sn,fl}} &= \frac{\rho_{s,\mathrm{fl}}}{\rho_{\mathrm{sw}} - \rho_i + \rho_{s,\mathrm{fl}}}\max\!\left(\mathrm{SWE}_{\mathrm{ice}} - \frac{\rho_{\mathrm{sw}} - \rho_i}{\rho_i}\,m_{\mathrm{ice}},\ 0\right), \qquad \Delta m_{\mathrm{sw,fl}} = \frac{\rho_i - \rho_{s,\mathrm{fl}}}{\rho_{s,\mathrm{fl}}}\,\Delta m_{\mathrm{sn,fl}}
\end{aligned} \tag{9.1a}
$$

ここで $\mu = 0.054\ \mathrm{K\ psu^{-1}}$、$R_{\mathrm{atm},i} = \mathrm{SW}_{\mathrm{abs,ice}} + \mathrm{LW}_\downarrow - \mathrm{LW}_{\uparrow,\mathrm{ice}}^0 - H_{\mathrm{ice}}^0 - L_{s0} E_{\mathrm{ice}}^0$ は海氷面エネルギー残差であり、表面温度は $T_i^{\mathrm{new}} = \min(T_i^{\mathrm{raw}}, T_0)$ に抑えられ、超過分 $f_i\max(T_i^{\mathrm{raw}} - T_0, 0)(\lambda_{\mathrm{atm}} + k_{\mathrm{top}})$ が氷上積雪および海氷を上面から融解する。$G_{oi}$ は海氷底から海氷内部への上向き伝導熱流束である。

開水面では、降雪が融解潜熱冷却 $-L_{f0} P_{\mathrm{snow}}$ を与え、海水面飽和比湿には塩分による水活量低下 $0.98$（$q_{\mathrm{sat,ow}} = 0.98\,\epsilon_w e_{\mathrm{sat}}(T_{\mathrm{ml}})/\max(p_s - e_{\mathrm{sat}}, 0.1 p_s)$）と Bolton (1980, Eq. 10) の勾配 $\partial q_{\mathrm{sat,ow}}/\partial T$ を用いる。上向き乱流・長波フラックスは混合層熱容量 $C_w = \rho_{\mathrm{sw}} c_{p,\mathrm{sw}} h_{\mathrm{ml}}$ と半陰的に結合し（Polcher et al., 1998; Best et al., 2004）、$2\Delta t$ 数値振動を抑えつつ大気–海洋間のエネルギー保存を厳密維持する。冬季開水路（$1 - f_i > 0.01$, $G_{\mathrm{ow}}^0 < 0$）で水温が凍結点近傍（$0 < \Delta T_+ = T_{\mathrm{ml}}^* - T_{f,\mathrm{ocn}} < 0.90\ \mathrm{K}$）にある場合、冷却熱の $55\%$ がサブグリッドのフラジル氷生成 $E_{\mathrm{frazil}}$ へ直接変換され、逆に凍結点以上の混合層熱量は被覆遮蔽付き McPhee (1992) 底面融解 $E_{\mathrm{basal}}$（$C_{H,oi} = 0.0012$、遮蔽率 $1 - 0.65 f_i$）を駆動する：

$$
\begin{aligned}
\frac{\partial q_{\mathrm{sat,ow}}}{\partial T} &= q_{\mathrm{sat,ow}}(T_{\mathrm{ml}})\frac{4302.645}{\big(\max(T_{\mathrm{ml}}, 200.0) - 29.65\big)^2}, \qquad \lambda_{\mathrm{ow}} = \rho_s c_p g_{a,h} + L_{v0}\rho_s g_{a,q}\frac{\partial q_{\mathrm{sat,ow}}}{\partial T} + 4\varepsilon_o\sigma T_{\mathrm{ml}}^3, \\
\Delta T_{\mathrm{ml}} &= \frac{\Delta t\big[(1 - f_i) G_{\mathrm{ow}}^0 - f_i G_{oi}\big]}{C_w + \Delta t(1 - f_i)\lambda_{\mathrm{ow}}}, \qquad H_{\mathrm{ow}} = H_{\mathrm{ow}}^0 + \rho_s c_p g_{a,h}\,\Delta T_{\mathrm{ml}}, \\
E_{\mathrm{ow}} &= E_{\mathrm{ow}}^0 + \rho_s g_{a,q}\frac{\partial q_{\mathrm{sat,ow}}}{\partial T}\,\Delta T_{\mathrm{ml}}, \qquad \mathrm{LW}_{\mathrm{emit,ow}} = \max\!\big(\mathrm{LW}_{\mathrm{emit,ow}}^0 + 4\varepsilon_o\sigma T_{\mathrm{ml}}^3\,\Delta T_{\mathrm{ml}},\ 0\big), \\
E_{\mathrm{frazil}} &= \mathbb{I}\big(1 - f_i > 0.01,\ G_{\mathrm{ow}}^0 < 0,\ 0 < \Delta T_+ < 0.90\big)\min\!\left(C_w(0.90 - \Delta T_+),\ -0.55\,\Delta t(1 - f_i) G_{\mathrm{ow}}^0\Big(1 - \frac{\Delta T_+}{0.90}\Big)\right), \\
u_{*,o} &= \max\!\left((1 - 0.65 f_i) u_{*,a}\sqrt{\frac{\rho_s}{\rho_{\mathrm{sw}}}},\ 0.003\right), \qquad E_{\mathrm{basal}} = \min\!\big(C_w\Delta T_+,\ \Delta t\,f_i\,\rho_{\mathrm{sw}} c_{p,\mathrm{sw}} C_{H,oi}\,u_{*,o}\,\Delta T_+\big)
\end{aligned} \tag{9.1b}
$$

ここで $G_{\mathrm{ow}}^0 = \mathrm{SW}_{\mathrm{abs,ow}} + \mathrm{LW}_\downarrow - \mathrm{LW}_{\uparrow,\mathrm{ow}}^0 - H_{\mathrm{ow}}^0 - L_{v0} E_{\mathrm{ow}}^0 - L_{f0} P_{\mathrm{snow}}$ であり、仮水温 $T_{\mathrm{ml}}^* = T_{\mathrm{ml}}^n + \Delta T_{\mathrm{ml}}$ および潜熱補正後の $T_{\mathrm{ml}}^{n+1}$ は Neumaier/Kahan 補償加算で更新される。また高解像度海洋結合カプラー（`ocean_coupler.py`）内では底面融解時定数 $\tau_{\mathrm{basal}} = \max(h_{\mathrm{ml}}, 5.0)/(0.0012\times 0.004)$（深い混合層で $\sim 6\ \mathrm{h}$ 相当）および正味冷却時遮蔽係数 $\operatorname{clamp}(\Delta T_+/1.20, 0.15, 1.0)$ を適用する。

さらに $G_{\mathrm{ow}}^0$ を評価する際、界面フラックス $H_{\mathrm{ow}}^0, E_{\mathrm{ow}}^0, \mathrm{LW}_{\mathrm{emit,ow}}^0$ には Fairall et al. (1996, Eqs. 11–17) および Zeng & Beljaars (2005, Eqs. 3–6) に基づく海水分子熱境界層（クールスキン）の温度低下量 $\Delta T_{\mathrm{cool}} = T_{\mathrm{ml}} - T_{\mathrm{ow,skin}}$ を組み込む：

$$
\begin{aligned}
Q_{\mathrm{ns}} &= \varepsilon_o(\sigma T_{\mathrm{ml}}^4 - \mathrm{LW}_\downarrow) + H_{\mathrm{ow,bulk}} + L_{v0} E_{\mathrm{ow,bulk}} + L_{f0} P_{\mathrm{snow}}, \qquad u_{*,w} = u_{*,a}\sqrt{\frac{\rho_s}{\rho_{\mathrm{sw}}}}, \\
\delta_{\mathrm{cs}} &= \lambda_s\nu_w\left(u_{*,w}^4 + \frac{16 g \alpha_w \nu_w^3 \max(Q_{\mathrm{ns}}, 0)}{\rho_{\mathrm{sw}} c_{p,\mathrm{sw}} \kappa_w^2}\right)^{-1/4}, \\
f_{c,\mathrm{sw}}(\delta_{\mathrm{cs}}) &= \operatorname{clamp}\!\left(0.065 + 11\,\delta_{\mathrm{cs}} - \frac{6.6\times 10^{-5}}{\max(\delta_{\mathrm{cs}}, 10^{-5})}\left(1 - e^{-\delta_{\mathrm{cs}}/8\times 10^{-4}}\right),\ 0.02,\ 0.20\right), \\
\Delta T_{\mathrm{cool}} &= \min\!\left(\operatorname{clamp}\!\left(\frac{\max(Q_{\mathrm{ns}} - f_{c,\mathrm{sw}}\mathrm{SW}_{\mathrm{abs,ow}},\ 0)\,\delta_{\mathrm{cs}}}{\kappa_w},\ 0,\ 0.60\right),\ \max(T_{\mathrm{ml}} - T_{f,\mathrm{ocn}},\ 0)\right)
\end{aligned} \tag{9.1c}
$$

ここで $\nu_w = 1.0\times 10^{-6}\ \mathrm{m^2\ s^{-1}}$ は海水動粘性係数、$\kappa_w = 0.60\ \mathrm{W\ m^{-1}\ K^{-1}}$ は熱伝導率、$\lambda_s = 6$ は Saunders 定数、$\alpha_w(T_{\mathrm{ml}}) = \max(1.67\times 10^{-4} + 1.0\times 10^{-5}(T_{\mathrm{ml}} - 283.15), 2\times 10^{-5})\ \mathrm{K^{-1}}$ は熱膨張率、$\delta_{\mathrm{cs}}$ は分子境界層厚、$f_{c,\mathrm{sw}}$ は $\delta_{\mathrm{cs}}$ 内の短波吸収割合であり、$H_{\mathrm{ow}}^0 = H_{\mathrm{ow,bulk}} - \rho_s c_p g_{a,h}\Delta T_{\mathrm{cool}}$、$E_{\mathrm{ow}}^0 = E_{\mathrm{ow,bulk}} - \rho_s g_{a,q}(\partial q_{\mathrm{sat,ow}}/\partial T)\Delta T_{\mathrm{cool}}$、$\mathrm{LW}_{\mathrm{emit,ow}}^0 = \max(\varepsilon_o\sigma T_{\mathrm{ml}}^4 - 4\varepsilon_o\sigma T_{\mathrm{ml}}^3\Delta T_{\mathrm{cool}}, 0)$ とシフトすることで大気–海洋間のエンタルピー保存を厳密維持する。

### 9.3 選択肢 1：`ocean_mode = "ekman_sw"`（1.5 層エクマン＋浅水波海洋、`src/aoba/ocean_ekman.py`）

深海熱塩平衡を待たず数年スケールで赤道湧昇・エルニーニョ南方振動・亜熱帯還流を高速に再現したい場合には、`"ekman_sw"` が用いられる。沿岸フラックスゼロ条件のもとでエッジ上の正則化エクマン質量輸送（摩擦時定数 $\tau_{\mathrm{Ek}} = 2\ \mathrm{d}$、$r_E = \tau_{\mathrm{Ek}}^{-1}$）を還元重力 $g' = 0.03\ \mathrm{m\ s^{-2}}$ の 1.5 層浅水躍層厚 $H_{\mathrm{sw}} \in [h_1 + 20, 800]\ \mathrm{m}$ と結合し、全浅水輸送からエクマン成分を差し引いて二重計上のない地衡流速 $u_{g,e}$ を分離する：

$$
\begin{aligned}
\mathbf{M}_{\mathrm{Ek},e} &= \frac{r_E\boldsymbol{\tau}_e - f_e\hat{\mathbf{k}}\times\boldsymbol{\tau}_e}{f_e^2 + r_E^2}, \qquad \frac{\partial H_{\mathrm{sw}}}{\partial t} = -\nabla_{\mathrm{SCVT}}\cdot(H_{\mathrm{sw},\mathrm{up}} u_{\mathrm{sw}}), \\
u_{g,e} &= u_{\mathrm{sw},e} - \frac{M_{n,\mathrm{Ek},e}}{\rho_w\bar{H}_{\mathrm{sw},e}}
\end{aligned} \tag{9.2}
$$

浅水流速 $u_{\mathrm{sw},e}$ は重力波速 $\sqrt{g'\cdot 600\ \mathrm{m}}$ に対する $\mathrm{CFL} \le 0.40$ サブステップの Wicker–Skamarock 3 段 RK3 法により、TRiSK 渦度移流・還元重力と運動エネルギーの Bernoulli 圧力傾度・海面風応力・解像度適応 Munk 粘性 $A_{h,\mathrm{sw}}$・レイリー摩擦（$\tau_{\mathrm{sw}} = 180\ \mathrm{d}$）を受けて時間発展する：

$$
\begin{aligned}
\frac{\partial u_{\mathrm{sw},e}}{\partial t} &= \sum_{e'\in\mathcal{S}(e)} w_{e,e'}\,\frac{\eta_{a,e} + \eta_{a,e'}}{2}\,u_{\mathrm{sw},e'} - \frac{1}{d_{c,e}}\Big(g'(H_{\mathrm{sw},c_1} - H_{\mathrm{sw},c_0}) + K_{\mathrm{sw},c_1} - K_{\mathrm{sw},c_0}\Big) \\
&\quad + \frac{\tau_{n,e}}{\rho_w\max(\bar{H}_{\mathrm{sw},e}, 20)} + A_{h,\mathrm{sw}}(\nabla^2_w u_{\mathrm{sw}})_e - \frac{u_{\mathrm{sw},e}}{\tau_{\mathrm{sw}}}, \\
A_{h,\mathrm{sw}} &= \min\!\left(\beta_0(1.6\,\Delta c_{\min})^3,\ \frac{0.08\,\Delta c_{\min}^2}{\Delta t_{\mathrm{sw}}}\right), \qquad \beta_0 = 2.28\times 10^{-11}\ \mathrm{m^{-1}\ s^{-1}}
\end{aligned} \tag{9.2a}
$$

熱収支は混合層（$h_1, T_1$）と下部躍層（$h_2 = \max(H_{\mathrm{sw}} - h_1, 20\ \mathrm{m}), T_2$）の 2 層間で、$T_0 = 273.15\ \mathrm{K}$ 基準の偏差形式風上移流（$T'_l = T_l - T_0$）、水平渦拡散 $\kappa_h = 2000\ \mathrm{m^2\ s^{-1}}$、エクマン湧昇・沈降 $W_E = \nabla_{\mathrm{SCVT}}\cdot M_1$（$M_{1,e} = M_{\mathrm{Ek},n,e} + \rho_w\bar{h}_{1,e} u_{g,e}$、$M_{2,e} = \rho_w\bar{v}_{\mathrm{sw},e} - M_{1,e}$）、鉛直等密度面横断熱交換（$\kappa_v = 2\times 10^{-5}\ \mathrm{m\ s^{-1}}$）、`coastal_ocean_idx` へ配分される沿岸氷河流出融解冷却 $Q_{\mathrm{calve}}$、Kahan 補償加算、および $T_1, T_2 < T_{f,\mathrm{ocn}}$ 時の保存的結氷によって積分される：

$$
\begin{aligned}
\Delta T_1 &= \frac{\Delta t}{\rho_w c_{p,\mathrm{sw}} h_1}\Big[-c_{p,\mathrm{sw}}\big(\nabla_{\mathrm{SCVT}}\cdot(F_{1,\mathrm{adv}} + F_{1,\mathrm{diff}}) - W_E T'_{\mathrm{up}}\big) + c_{p,\mathrm{sw}}\rho_w\kappa_v(T_2 - T_1) - Q_{\mathrm{calve}}\Big], \\
\Delta T_2 &= \frac{h_2^{\mathrm{old}} - h_2^{\mathrm{new}}}{h_2^{\mathrm{new}}}\,T'_2 + \frac{\Delta t}{\rho_w c_{p,\mathrm{sw}} h_2^{\mathrm{new}}}\Big[-c_{p,\mathrm{sw}}\big(\nabla_{\mathrm{SCVT}}\cdot(F_{2,\mathrm{adv}} + F_{2,\mathrm{diff}}) + W_E T'_{\mathrm{up}}\big) - c_{p,\mathrm{sw}}\rho_w\kappa_v(T_2 - T_1)\Big], \\
\Delta m_{\mathrm{ice}} &= \frac{\rho_w c_{p,\mathrm{sw}}}{L_{f0}}\Big[h_1\max(T_{f,\mathrm{ocn}} - T_1^*, 0) + h_2^{\mathrm{new}}\max(T_{f,\mathrm{ocn}} - T_2^*, 0)\Big]
\end{aligned} \tag{9.2b}
$$

ここで $T'_{\mathrm{up}}$ は湧昇時（$W_E \ge 0$）に $T'_2$、沈降時（$W_E < 0$）に $T'_1$ をとり、$T_1^*, T_2^*$ は Kahan 加算後の暫定水温（結氷処理後に $T_{f,\mathrm{ocn}}$ へクランプ）である。

### 9.4 選択肢 2：`ocean_mode = "ogcm_3d"`（3D 多層 SCVT OGCM、`src/aoba/ocean_ogcm.py`, `src/aoba/ocean_bc_grid.py`）

全地球規模の熱塩循環・深海熱吸収・海氷–海洋力学相互作用・3 次元海洋物質循環を自己無撞着に解く場合、`"ogcm_3d"` は実海底地形上のストレッチ $z^*$ 部分ステップ鉛直座標系で 3 次元静水圧 Boussinesq プリミティブ方程式を積分する。図 9.2 に鉛直座標・部分ステップ地形およびハイブリッド B–C 水平格子の全体構造を示す。

![図 9.2: 3D OGCM 鉛直座標系（z*・部分ステップ海底地形）およびハイブリッド B–C 水平格子](assets/fig_9b_ocean_3d_dynamics.svg)

#### 9.4.1 ストレッチ鉛直格子・Earth2014 海底地形マッピング・部分ステップ・$z^*$ 座標・多段階テレスコーピング結合

日変化する混合層、密度躍層、深海海底地形を同一の座標系で無理なく解像するため、`build_ogcm_dz_levels` は等比伸長率 $r \in [1.001, 2.0]$ に対する 40 回二分法により、表層厚 $h_{\mathrm{ml},0} = 10.0\ \mathrm{m}$（`h_ml_ocean = 10.0`）から最大水深 $H_{\max} = 5500.0\ \mathrm{m}$ を張る既定 $N_{zo} = 64$ 層（`[forcing] ocean_nz = 64`）の名目層厚を自動生成する（$N_{zo} = 18$ かつ $h_{\mathrm{ml},0} = 50\ \mathrm{m}$ の場合に限り旧来 18 層・$6000\ \mathrm{m}$ 配列を使用）。海底地形と海陸マスクは地理ルックアップ表を一切使わず、`Earth2014`（`SUR`, `BED`, `ICE`, `TBI`）の各ピクセル $p$ を緯度重み $w_p = \max(\cos\phi_p, 10^{-4})$ で最近傍 SCVT セル中心 $\mathcal{P}_i$ へ直接投影する：

$$
\begin{aligned}
\sum_{k=0}^{N_{zo}-1} h_{\mathrm{ml},0}\,r^k &= h_{\mathrm{ml},0}\frac{r^{N_{zo}} - 1}{r - 1} = H_{\max}, \qquad \Delta z_{\mathrm{nom},k} = h_{\mathrm{ml},0}\,r^k, \qquad z_{w,k+1} = \sum_{m=0}^k \Delta z_{\mathrm{nom},m}, \qquad z_{c,k} = \frac{z_{w,k} + z_{w,k+1}}{2}, \\
\mathbb{I}_{\mathrm{ocn},p} &= \mathbb{I}(\mathrm{SUR}_p = 0)\,\mathbb{I}(\mathrm{TBI}_p < 0 \lor \mathrm{BED}_p < 0)\,\mathbb{I}(\mathrm{ICE}_p = 0), \\
f_{\mathrm{ocn},i} &= \frac{\sum_{p\in\mathcal{P}_i} w_p \mathbb{I}_{\mathrm{ocn},p}}{\sum_{p\in\mathcal{P}_i} w_p}, \qquad \mathbb{I}_{\mathrm{ocn},i} = \mathbb{I}(f_{\mathrm{ocn},i} \ge 0.5), \qquad z_{\mathrm{bed},i} = \frac{\sum_{p\in\mathcal{P}_i} w_p \mathrm{BED}_p}{\sum_{p\in\mathcal{P}_i} w_p}
\end{aligned} \tag{9.16}
$$

ここで同時に算出されるサブグリッド海底地形標準偏差 $\sigma_{\mathrm{topo},i} = \sqrt{\max(\overline{\mathrm{SUR}^2}_i - \overline{\mathrm{SUR}}_i^2, 0)}$ は第 9.4.5 節の内部潮汐混合に用いられる。

完全格子 $z$ 座標は陸棚斜面を粗い階段状に歪める一方、極端に薄い海底セルは CFL 制約を招く。そのため AOBA は最小部分セル厚 $h_{\min,k} = \min(20.0\ \mathrm{m}, 0.35\,\Delta z_{\mathrm{nom},k})$（`MIN_PARTIAL_FRAC = 0.35`, `MIN_PARTIAL_DZ_M = 20.0`）および鉛直単調湿潤マスク (`wet_c`) 付きの部分ステップ海底格子を採用する：

$$
\begin{aligned}
H_{\mathrm{tgt},i} &= \mathbb{I}_{\mathrm{ocn},i}\operatorname{clamp}\!\big(-z_{\mathrm{bed},i},\ h_{\mathrm{ml},0},\ z_{w,N_{zo}}\big), \qquad h_{c,0,i} = \Delta z_{\mathrm{nom},0}\,\mathbb{I}_{\mathrm{ocn},i}, \\
\mathrm{rem}_{k,i} &= \operatorname{clamp}\!\big(H_{\mathrm{tgt},i} - z_{w,k},\ 0,\ \Delta z_{\mathrm{nom},k}\big), \qquad h_{c,k,i} = \mathrm{rem}_{k,i}\,\mathbb{I}(\mathrm{rem}_{k,i} \ge h_{\min,k})\,\mathbb{I}(h_{c,k-1,i} > 0) \quad (k \ge 1), \\
\mathrm{wet}_{c,k,i} &= \mathbb{I}(h_{c,k,i} > 0), \qquad \mathrm{wet}_{e,k,e} = \mathrm{wet}_{c,k,c_0(e)}\,\mathrm{wet}_{c,k,c_1(e)}, \qquad h_{e,k,e} = \min(h_{c,k,c_0(e)}, h_{c,k,c_1(e)})\,\mathrm{wet}_{e,k,e}, \\
H_i &= \sum_{k=0}^{N_{zo}-1} h_{c,k,i}, \qquad H_e = \sum_{k=0}^{N_{zo}-1} h_{e,k,e}
\end{aligned} \tag{9.17}
$$

浅海でも自由表面変位 $\eta_i$ により第 0 層が干出しないよう、Adcroft & Campin (2004) および Danilov et al. (2017) の $z^*$ 鉛直伸縮座標を用いる。水平質量流束発散 $\mathcal{D}_{k,i} = \nabla_{\mathrm{SCVT}}\cdot(h_{e,k}(u_k + u_{\mathrm{GM},k}))_i$ に対し、上向きオイラー鉛直流速 $w_{k-1/2,i}$ と反変 $z^*$ 鉛直流速 $w^*_{k+1/2,i}$ は全層で離散体積保存 $(h^{*,n+1}_{k,i} - h^{*,n}_{k,i})/\Delta t + \mathcal{D}_{k,i} - (w^*_{k+1/2,i} - w^*_{k-1/2,i}) = 0$ を厳密に満たす：

$$
\begin{aligned}
s_i(\eta_i) &= \operatorname{clamp}\!\left(1 + \frac{\eta_i}{\max(H_i, 1.0)},\ 0.5,\ 1.5\right), \qquad h^*_{k,i}(\eta_i) = h_{c,k,i}\,s_i(\eta_i), \\
w_{k-1/2,i} &= -\sum_{m=k}^{N_{zo}-1} \mathcal{D}_{m,i}, \qquad w^*_{k+1/2,i} = w_{k+1/2,i} - \frac{\sum_{m=k+1}^{N_{zo}-1} h_{c,m,i}}{\max(H_i, 1.0)}\frac{\eta_i^{n+1} - \eta_i^n}{\Delta t}
\end{aligned} \tag{9.18}
$$

多段階時間ストライド（`ocean_stride = 6`, `ocean_bgc_stride = 2`）では、OGCM が大気 $K_{\mathrm{ocn}}$ ステップの平均海面フラックスで $\Delta t_{\mathrm{ocn}} = K_{\mathrm{ocn}}\Delta t_{\mathrm{atm}}$ を進め、BGC 受動トレーサは海洋 $K_{\mathrm{BGC}}$ ステップごとに時間平均水平質量流束 $\overline{h_e u_{\mathrm{tot}}} = K_{\mathrm{BGC}}^{-1}\sum_{m=1}^{K_{\mathrm{BGC}}}(h_e u_{\mathrm{tot}})^{(m)}$・平均反変鉛直流 $\overline{w^*}$・および区間の始終端水位 $(\eta^{(0)}, \eta^{(K_{\mathrm{BGC}})})$ を用いてテレスコーピング輸送するため、多段階結合下でも $z^*$ トレーサ質量保存が厳密維持される。

#### 9.4.2 非線形 TEOS-10 状態方程式・名目深度静水圧傾度・3D コールドスタート初期場

高緯度の深層水形成やキャベリング、熱圧縮効果を表現するため、基準温度 $T_{\mathrm{ref}} = 283.15\ \mathrm{K}$・基準塩分 $S_{\mathrm{ref}} = 34.7\ \mathrm{psu}$（$\Delta T = T - T_{\mathrm{ref}}$, $\Delta S = S - S_{\mathrm{ref}}$, $\rho_0 = 1026.0\ \mathrm{kg\ m^{-3}}$）に対する密度偏差 $\rho'(T, S, z)$ には Roquet et al. (2015, Table 1) の非線形 TEOS-10 多項式（$\alpha_0 = 1.67\times 10^{-4}\ \mathrm{K^{-1}}$、$\alpha_T = 5.45\times 10^{-6}\ \mathrm{K^{-2}}$、$\alpha_{T2} = 4.50\times 10^{-8}\ \mathrm{K^{-3}}$、$\alpha_z = 1.60\times 10^{-8}\ \mathrm{m^{-1}\ K^{-1}}$、$\beta_0 = 7.80\times 10^{-4}\ \mathrm{psu^{-1}}$、$\alpha_S = 2.00\times 10^{-6}\ \mathrm{K^{-1}\ psu^{-1}}$）を用いる。静水圧傾度は Pacanowski & Gnanadesikan (1998) に従い固定名目層厚 $\Delta z_{\mathrm{nom},m}$ 上で積分することで、急峻な部分ステップ海底上でも水平成層静止状態での偽気圧傾度力を厳密ゼロにする：

$$
\begin{aligned}
\rho'(T, S, z) &= \rho_0\Big[-\big(\alpha_0 + (\alpha_T - \alpha_{T2}\Delta T)\Delta T + \alpha_z z + \alpha_S\Delta S\big)\Delta T + \beta_0\Delta S\Big], \\
p_{\mathrm{baroc},k,i} &= \sum_{m=0}^{k-1} g\,\rho'(T_{m,i}, S_{m,i}, z_{c,m})\,\Delta z_{\mathrm{nom},m} + \frac{1}{2}\,g\,\rho'(T_{k,i}, S_{k,i}, z_{c,k})\,\Delta z_{\mathrm{nom},k}
\end{aligned} \tag{9.3}
$$

鉛直静的安定度（$N^2$・対流調節・シアー混合・潮汐混合・GM90/Redi 中立面勾配）では隣接 2 層を共通界面中点深度 $z_{k+1/2} = \frac{1}{2}(z_{c,k} + z_{c,k+1})$ に参照して圧縮率寄与を相殺し（McDougall, 1987）、KPP バルク浮力差 $\Delta b_k$ は表層中心深度 $z_{c,0}$ 基準のポテンシャル密度差で評価する：

$$
\left.\frac{\partial\rho}{\partial z}\right|_{\mathrm{local},\,k+1/2} = \frac{\rho'(T_{k+1}, S_{k+1}, z_{k+1/2}) - \rho'(T_k, S_k, z_{k+1/2})}{\Delta z_{c,k+1/2}}, \qquad \Delta b_k = \frac{g}{\rho_0}\Big[\rho'(T_k, S_k, z_{c,0}) - \rho'(T_0, S_0, z_{c,0})\Big] \tag{9.3b}
$$

ここで $\Delta z_{c,k+1/2} = \max(\frac{1}{2}(h_{c,k} + h_{c,k+1}), 1.0\ \mathrm{m})$ である。

地図非依存の標準地球コールドスタート初期化では、緯度 $\phi$ と相対深度 $z_{\mathrm{rel}} = \max(z_{c,k} - \frac{1}{2}\Delta z_{\mathrm{nom},0}, 0)$ の解析関数から 3D 水温 $T_{\mathrm{init}}(z, \phi)$、全球体積平均を $S_{\mathrm{ref}} = 34.7\ \mathrm{psu}$ に規格化した 3D 塩分 $S_{\mathrm{init}}(z, \phi)$、および上部 $2000\ \mathrm{m}$ の傾圧気圧傾度力を相殺する比容平衡自由表面高度 $\eta_{\mathrm{init}}$（$[-3.0, 3.0]\ \mathrm{m}$ にクランプ）を与え、計算初期の深層重力スランプ波を抑止する：

$$
\begin{aligned}
T_{\mathrm{ocn,raw}}(\phi) &= 301.85 - 23.5\sin^2\phi - \frac{18.5\sin^4\phi}{0.23 + \sin^2\phi}, \qquad d_1(\phi) = 185 + 420\sin^2\phi\cos^2\phi, \qquad d_2(\phi) = 300 + 850\cos^2\phi, \\
D(z_{\mathrm{rel}}, \phi) &= 0.75\exp\!\left[-\left(\frac{z_{\mathrm{rel}}}{d_1(\phi)}\right)^{1.35}\right] + 0.25\exp\!\left(-\frac{z_{\mathrm{rel}}}{d_2(\phi)}\right), \\
T_{\mathrm{prof}}(z, \phi) &= \max\!\big(T_{\mathrm{abyss}} + (T_{\mathrm{ml}}(\phi) - T_{\mathrm{abyss}})D(z_{\mathrm{rel}}, \phi),\ T_{f,\mathrm{ocn}}\big), \qquad A_{\mathrm{sub}} = 0.25\operatorname{clamp}\!\left(\frac{\Delta\mathrm{SST}_{\mathrm{eq-pole}}}{20},\ 0,\ 1\right), \\
\Delta S_{\mathrm{lat}}(\phi) &= \begin{cases} 2.0\sin^8\phi, & \phi \ge 0 \\ 1.60\sin^6|\phi|, & \phi < 0 \end{cases}, \qquad S_{\mathrm{raw}}(z, \phi) = S_{\mathrm{ref}} + A_{\mathrm{sub}}\sin^2(2\phi)\,e^{-z_{\mathrm{rel}}/350} - \Delta S_{\mathrm{lat}}(\phi)\,e^{-z_{\mathrm{rel}}/200}, \\
S_{\mathrm{init}} &= S_{\mathrm{raw}} + S_{\mathrm{ref}} - \frac{\sum_{k,i} V_{k,i} S_{\mathrm{raw},k,i}}{\sum_{k,i} V_{k,i}}, \qquad \eta_{\mathrm{raw}} = -\frac{1}{\rho_0}\int_0^{2000} \rho'(T_{\mathrm{prof}}, S_{\mathrm{init}}, z)\,dz, \qquad \eta_{\mathrm{init}} = \operatorname{clamp}\!\big(\eta_{\mathrm{raw}} - \overline{\eta}_{\mathrm{raw,ocn}},\ -3.0,\ 3.0\big)
\end{aligned} \tag{9.3c}
$$

ここで $T_{\mathrm{abyss}} = 274.5\ \mathrm{K}$、$\Delta\mathrm{SST}_{\mathrm{eq-pole}}$ は初期海面水温の全球最大–最小差である。

#### 9.4.3 淡水プルーム配分・仮想塩分フラックス・Manizza 生物光学短波透過

Boussinesq 海洋では、蒸発 $E$・降水 $P$・海氷凍結融解 $\Delta m_{\mathrm{ice}} = m_{\mathrm{ice}}^{n+1} - m_{\mathrm{ice}}^n$（$S_{\mathrm{ice}} = 4\ \mathrm{psu}$）・氷上積雪変化 $\Delta\mathrm{SWE}_{\mathrm{ice}}$・沿岸河川流出 $R_{\mathrm{coast}}$・氷河カービング $Q_{\mathrm{calve}}$ が仮想塩分フラックスとして作用する。単一沿岸セルへの非物理的な淡水滞留を防ぐため、沿岸流出とカービングは湿潤近傍 3 リングの面積保存ボロノイ平滑化 $q^{(r+1)}_i = 0.5\,q^{(r)}_i + 0.5\,A_i^{-1}\sum_{\text{wet } j\sim i} A_j q^{(r)}_j / \max(n_{\mathrm{wet,nb},j}, 1)$（$r = 0, 1, 2$、$\sum_i A_i q^{(3)}_i \equiv \sum_i A_i q^{(0)}_i$）を施したのち、海気・結氷フラックス（$\Delta m_{\mathrm{ice,frz}} = \max(\Delta m_{\mathrm{ice}}, 0)$）を第 0 層、海氷融解水（$\Delta m_{\mathrm{ice,mlt}} = \min(\Delta m_{\mathrm{ice}}, 0)$）を $0\text{--}25\ \mathrm{m}$ プルーム（重み $w_{\mathrm{melt},k,i} = \Delta z_{\mathrm{ov}}(k, 25\ \mathrm{m})/\min(H_i, 25\ \mathrm{m})$）、河川・カービング流入を $0\text{--}40\ \mathrm{m}$ プルーム（重み $w_{\mathrm{riv},k,i} = \Delta z_{\mathrm{ov}}(k, 40\ \mathrm{m})/\min(H_i, 40\ \mathrm{m})$）へ配分する。同時に透過短波放射は Paulson & Simpson (1977) Jerlov Type IA 2 波長帯に Manizza et al. (2005) の表層クロロフィル濃度 $\mathrm{Chl}_0$ 依存青緑帯消散を組み合わせ、海底到達残差を最深湿潤層 $k_{\mathrm{bot}}(i)$ に完全吸収させる：

$$
\begin{aligned}
F_{\mathrm{fw,loc},i} &= E_i - P_i + \frac{(1 - S_{\mathrm{ice}}/S^n_{0,i})\,\Delta m_{\mathrm{ice,frz},i} + \Delta\mathrm{SWE}_{\mathrm{ice},i}}{\Delta t}, \\
\Delta S_{k,i} &= S^n_{k,i}\,\frac{\Delta t}{\rho_0\,h_{c,\mathrm{pre},k,i}}\left[\delta_{k,0} F_{\mathrm{fw,loc},i} + w_{\mathrm{melt},k,i}\frac{(1 - S_{\mathrm{ice}}/S^n_{0,i})\,\Delta m_{\mathrm{ice,mlt},i}}{\Delta t} - w_{\mathrm{riv},k,i}(R_{\mathrm{coast},i} + Q_{\mathrm{calve},i})\right]\mathrm{wet}_{c,k,i}, \\
k_{\mathrm{vis},i} &= \frac{1}{23.0} + 0.052\,\big[\operatorname{clamp}(\mathrm{Chl}_{0,i},\ 0.01,\ 10.0)\big]^{0.658}, \qquad I_i(z) = 0.58\,e^{-z/0.35} + 0.42\,e^{-k_{\mathrm{vis},i}\,z}, \\
\Delta T_{\mathrm{SW},k,i} &= \frac{\Delta t\,(1 - f_{\mathrm{ice},i})\,\mathrm{SW}_{\mathrm{net},i}}{\rho_0 c_{p,\mathrm{sw}} h_{c,\mathrm{pre},k,i}}\Big[-\delta_{k,0}\,I_i(z_{w,1}) + (1 - \delta_{k,0})\big(I_i(z_{w,k}) - I_i(z_{w,k+1})\big) + \delta_{k,k_{\mathrm{bot}}(i)}\,I_i(z_{w,k+1})\Big]
\end{aligned} \tag{9.4}
$$

ここで $h_{c,\mathrm{pre},0,i} = \max(h_{c,0,i} + \eta^n_i, 0.5 h_{c,0,i})$ であり、$\Delta S_{k,i}$ は `_kahan_add` で加算し $[2.0, 44.0]\ \mathrm{psu}$ にクランプする（BGC 無効時は $k_{\mathrm{vis},i} = 1/23.0\ \mathrm{m^{-1}}$）。

#### 9.4.4 選択制水平力学格子 (`ocean_grid_mode`: `"c"`, `"b"`, `"bc"`)・粘性・$0\text{--}20\ \mathrm{m}$ 風応力・512 サブステップ GFB 順圧解法

水平速度の格子配置は `[forcing] ocean_grid_mode` で選択でき（`src/aoba/ocean_bc_grid.py`, `src/aoba/kernels_ac_grid.py`）、分散特性や海岸境界流表現を比較・制御できる：

| `ocean_grid_mode` | 予報速度変数 | コリオリ・気圧傾度離散化 | 特徴と留意点 |
| :--- | :--- | :--- | :--- |
| `"bc"` *(既定)* | C 格子辺法線速度 `u_edge` ＋ 双対頂点 3D 接ベクトル $\mathbf{u}_{\mathrm{vert,xyz}}$ | 海岸厳密 $W_e$-随伴 $S_v$ 正規化 Lamb–Coriolis (`Cor_BC`)・沿岸海峡プラネタリ補償・スケール依存発散減衰 $a_{\mathrm{div}}$・Hodge–Helmholtz 結合・TRiSK 不使用 | 内海・海岸双方で厳密な離散エネルギー中立性を満たし、C 格子チェッカーボードや B 格子発散ノイズを抑えつつ西岸境界流を保持。 |
| `"c"` | 辺法線速度 `u_edge` | 層厚重み付き Ringler et al. (2010) TRiSK 渦度フラックス＋発散減衰 | メモリ使用量が最小で質量・スカラー輸送と整合するが、TRiSK ステンシル由来の発散モード抑制のため発散減衰を必要とする。 |
| `"b"` | 双対頂点 3D 接ベクトル $\mathbf{u}_{\mathrm{vert,xyz}}$ | 頂点局所 Lamb–Coriolis＋Moore–Penrose $\mathcal{R}_v$ 気圧傾度＋Rhie–Chow 安定化＋沿岸摩擦 | 粗解像度でも良好な地衡流分散特性を示すが、チェッカーボード圧力モード抑制に Rhie–Chow 安定化を用いる。 |

いずれのモードでも、海面応力（非 EVP 結合時 $1 - 0.85 f_i$、EVP–ITD 時 $1 - a_{\mathrm{ice}}$ の海氷減衰付き海上風応力と海氷–海洋応力 $\boldsymbol{\tau}_{io}$ の和）は、高鉛直解像度表層（$h_{c,0} = 10\ \mathrm{m}$）での過剰な表層加速を防ぐため上部 $H_\tau = 20.0\ \mathrm{m}$ に保存配分される。`"c"` モードの 3D 傾圧運動量方程式はベクトル不変形式で記述され、3 段 WS-RK3（$\Delta t_s \in \{\Delta t/3, \Delta t/2, \Delta t\}$）上で層厚重み付き TRiSK 渦度フラックス $\mathrm{Rot}_{C,k,e}$、湿潤マスク対称ラプラシアン／重調和超粘性（$\delta_{M4} = 0.65\,\Delta c_{\min}$、$\delta_{M2} = 0.16\,\Delta c_{\min}$）、CFL 制限付き風上鉛直移流（$\min(|w_{e,k+1/2}|, 0.40\min(h_{e,k}, h_{e,k+1})/\Delta t)$）、Bernoulli 水頭統合型発散減衰（$p_{\mathrm{Bern},k,i} = p_{\mathrm{baroc},k,i} + \rho_0 g\eta^n_i + \rho_0 K_{k,i} - \rho_0 a_{\mathrm{div}} D_{k,i}$）、半陰的レイリー（$r_{\mathrm{Ray}} = (1800\ \mathrm{d})^{-1}$）＋二次海底摩擦（$C_{d,\mathrm{bot}} = 2.5\times 10^{-3}$）、および float32 安全な増分形式陰的鉛直粘性（$A_{v,\mathrm{tot}} = A_{v,\mathrm{bg}} + K_{v,\mathrm{KPP}} + K_{v,\mathrm{shear}}$）で時間積分される：

$$
\begin{aligned}
\left(\frac{\tau_w}{\rho_0 h_e}\right)_{k,e} &= \frac{\tau_{n,e}}{\rho_0}\frac{\max\big(\min(z_{\mathrm{bot},k,e}, 20.0) - z_{\mathrm{top},k,e},\ 0\big)}{\max(h_{e,k,e}, 1.0)\,\max(\min(H_e, 20.0),\ 1.0)}, \qquad K_{k,i} = \frac{1}{4 A_i}\sum_{e\in\mathcal{E}(i)} d_{c,e} d_{v,e}\,u_{k,e}^2, \\
\mathrm{Rot}_{C,k,e} &= \frac{1}{\max(h_{e,k,e}, 1.0)}\sum_{e'\in\mathcal{S}(e)} w_{e,e'}\,\frac{\eta_{a,k,e} + \eta_{a,k,e'}}{2}\,h_{e,k,e'} u_{k,e'}\,\mathrm{wet}_{e,k,e'}, \qquad a_{\mathrm{div}} = 0.030\,\frac{\Delta c_{\min}^2}{\Delta t}, \\
\nu_4 &= \min\!\left(\beta_0(0.65\,\Delta c_{\min})^5,\ 10^{-3}\frac{\Delta c_{\min}^4}{\Delta t}\right), \qquad \nu_{4,\mathrm{eff},k,e} = \operatorname{clamp}\!\left(\max\!\Big(\nu_4,\ \big(c_S S_{\mathrm{vd},k,e} + c_L \Delta c_e \|\nabla\zeta,\nabla D\|_{k,e}\big)\min(\Delta c_e/\Delta c_{\min}, 2)^4\Delta c_{\min}^4\Big),\ 0,\ 0.00135\frac{\Delta c_{\min}^4}{\Delta t}\right), \\
A_h &= \min\!\left(\beta_0(0.16\,\Delta c_{\min})^3,\ 0.04\frac{\Delta c_{\min}^2}{\Delta t}\right), \qquad \frac{\partial \mathbf{u}_o}{\partial t} + (\zeta + f)\hat{\mathbf{k}}\times\mathbf{u}_o = -g\nabla\eta - \nabla\!\left(\frac{p_{\mathrm{baroc}}}{\rho_0} + K - a_{\mathrm{div}}\nabla\cdot\mathbf{u}_o\right) + \frac{\partial}{\partial z}\left(A_{v,\mathrm{tot}}\frac{\partial \mathbf{u}_o}{\partial z}\right) + A_h\nabla_w^2\mathbf{u}_o - \nabla_w^2\big(\nu_{4,\mathrm{eff}}\nabla_w^2\mathbf{u}_o\big) - r_{\mathrm{drag}}\mathbf{u}_o
\end{aligned} \tag{9.6}
$$

ここで $\nabla^2_w u_{k,e} = \big[(D_{k,c_1} - D_{k,c_0})/d_{c,e} - (\zeta_{k,v_1} - \zeta_{k,v_0})/d_{v,e}\big]\mathrm{wet}_{e,k,e}$ は沿岸頂点 $n_{\mathrm{wet}} < 3$ で厳密にフリースリップ $\zeta_{k,v} = 0$ を課し、動的 Smagorinsky–Leith 複調和係数は $c_S = 0.015$（Griffies & Hallberg, 2000）および $c_L = 0.035$（Fox-Kemper & Menemenlis, 2008）、局所シアー率 $S_{\mathrm{vd},k,e} = \sqrt{\tfrac{1}{2}(\zeta_{k,v_0}^2 + \zeta_{k,v_1}^2 + D_{k,c_0}^2 + D_{k,c_1}^2)}$・勾配率 $\|\nabla\zeta,\nabla D\|_{k,e} = \sqrt{[(\zeta_{k,v_1} - \zeta_{k,v_0})/d_{v,e}]^2 + [(D_{k,c_1} - D_{k,c_0})/d_{c,e}]^2}$ として自己随伴形式 $-\nabla_w^2(\nu_{4,\mathrm{eff}}\nabla_w^2\mathbf{u}_o)$ で適用し、鉛直シアーは $(I + \Delta t\,\mathcal{L}_v)\Delta u = -\Delta t\,\mathcal{L}_v u_{\mathrm{rk3}}$ で解く。

`"b"` モードでは、双対頂点 $\hat{\mathbf{r}}_v \in \mathbb{S}^2$ を接続湿潤辺数 $n_{\mathrm{wet}}(k,v) = \sum_{e\in\mathcal{E}(v)} \mathrm{wet}_{e,k,e}$ により内点（$n_{\mathrm{wet}} = 3$）、沿岸・海山（$1 \le n_{\mathrm{wet}} \le 2$）、乾燥（$n_{\mathrm{wet}} = 0$）へ分類する。内点では $2\times 2$ 厳密 Moore–Penrose 最小二乗再構成 $\mathcal{R}_v$、沿岸頂点では単位沿岸接線 $\hat{\mathbf{t}}_{\mathrm{coast},k,v}$ への 1D フリースリップ射影 $\mathcal{P}_{\mathrm{tan},v}$、正則化ハニカム頂点ラプラシアン $\nabla^2_v$、解像度依存沿岸摩擦 $r_{\mathrm{coast},k,v}$、およびチェッカーボード圧力振動を抑える Rhie–Chow 安定化（$\alpha_{\mathrm{RC}} = 0.25$）による辺法線射影 $\mathcal{P}_{v\to e}$ を用いる：

$$
\begin{aligned}
\mathcal{R}_v(u_e)_{k,v} &= \begin{cases} \sum_{m=1}^3 \mathbf{W}_{\mathrm{rec},v,m}\,u_{k,e_m}, & n_{\mathrm{wet}}(k,v) = 3 \\ \sum_{m=1}^3 \mathrm{wet}_{e,k,e_m}\,u_{k,e_m}\,\hat{\mathbf{n}}_{\mathrm{tan},v,e_m}, & 1 \le n_{\mathrm{wet}}(k,v) \le 2 \\ \mathbf{0}, & n_{\mathrm{wet}}(k,v) = 0 \end{cases}, \qquad \mathcal{P}_{v\to e}(\mathbf{u}_v)_{k,e} = \frac{\mathbf{u}_{k,v_0} + \mathbf{u}_{k,v_1}}{2}\cdot\hat{\mathbf{n}}_e\,\mathrm{wet}_{e,k,e}, \\
(\nabla^2_v\mathbf{u})_{k,v} &= \mathcal{P}_{\mathrm{tan},v}\!\left(\sum_{m=1}^3 \frac{d_{c,e_m}\mathrm{wet}_{e,k,e_m}}{\max(A_v, 0.25\bar{d}_{c,v}^2)\max(d_{v,e_m}, 0.40 d_{c,e_m})}\big(\mathbf{u}_{k,\mathrm{nb}(v,m)} - \mathbf{u}_{k,v}\big)\right), \\
r_{\mathrm{coast},k,v} &= \mathbb{I}(1 \le n_{\mathrm{wet}} \le 2)\,0.025\,A_v^{-1/2}\max\big(\|\mathbf{u}_{k,v}\|,\ 0.10\big), \\
u^*_{k,e} &= \mathcal{P}_{v\to e}(\mathbf{u}^*_{k,v}) + 0.25\,\Delta t\left(-\frac{1}{\rho_0}\nabla_e p_{\mathrm{Bern},B} - \mathcal{P}_{v\to e}\mathcal{R}_v\!\left(-\frac{1}{\rho_0}\nabla_e p_{\mathrm{Bern},B}\right)\right)_{k,e}
\end{aligned} \tag{9.19}
$$

ここで B 格子調和粘性上限は $A_{h,B} = \min(A_h, 0.012\,\Delta c_{\min}^2/\Delta t)$、自己随伴動的 Smagorinsky 複調和係数は $\nu_{4,B,\mathrm{eff},k,v} = \operatorname{clamp}(\max(\min(\nu_4, 2.5\times 10^{-4}\Delta c_{\min}^4/\Delta t),\,0.015\,\Delta c_{\min}^4 S_{B,k,v}),\,0,\,8.0\times 10^{-4}\Delta c_{\min}^4/\Delta t)$（$S_{B,k,v} = \Delta c_{\min}^{-1}\sqrt{\sum_m w_m \|\mathbf{u}_{k,\mathrm{nb}(v,m)} - \mathbf{u}_{k,v}\|^2}$）である。

既定 `"bc"` モードでは C 格子辺と B 格子双対頂点が TRiSK 重みなしで連成する。各湿潤辺は端点の内点指示関数 $I_{\mathrm{int},k,v} = \mathbb{I}(n_{\mathrm{wet}}(k,v) = 3)$ に応じた逆数重み $\alpha_{k,e} = 1/n_{\mathrm{int},v}(k,e)$（内海で $1/2$、海岸境界辺で $1$）を用い、双対頂点の Lamb ベクトルを接平面 $2\times 2$ グラム行列 $\mathbf{G}_{k,v} = \sum_{m=0}^2 w_{\mathrm{skew},k,e_m}\mathbf{n}_{\mathrm{proj},v,m}\mathbf{n}_{\mathrm{proj},v,m}^\top$（$\mathbf{n}_{\mathrm{proj},v,m} = \hat{\mathbf{n}}_{e_m} - (\hat{\mathbf{n}}_{e_m}\cdot\hat{\mathbf{r}}_v)\hat{\mathbf{r}}_v$）の**厳密最大固有値** $S_{k,v} = \lambda_{\max}(\mathbf{G}_{k,v})$ で正規化することで、海岸境界に隣接する辺を含め厳密な $W_e$-随伴エネルギー中立性 $\sum_e W_{k,e} u_{C,k,e}\mathrm{Cor}_{\mathrm{BC},k,e} \equiv 0$（$W_{k,e} = d_{c,e} d_{v,e} h_{e,k,e}$）を実現する。また両端点が沿岸頂点となる狭い海峡辺（$n_{\mathrm{int},v}(k,e) = 0$）では、プラネタリコリオリ補償 $\boldsymbol{\Lambda}_{\mathrm{coast},k,v} = -f_v(\hat{\mathbf{r}}_v\times\mathcal{R}_v(u_{C,k})_v)$ により海峡内の地衡流バランスを維持する：

$$
\begin{aligned}
n_{\mathrm{int},v}(k,e) &= I_{\mathrm{int},k,v_0} + I_{\mathrm{int},k,v_1}, \qquad \alpha_{k,e} = \frac{\mathbb{I}(n_{\mathrm{int},v} \ge 1)}{\max(n_{\mathrm{int},v}, 1)}, \qquad w_{\mathrm{skew},k,e} = \frac{1}{4}\,h_{e,k,e}\,\frac{d_{c,e} d_{v,e}}{\bar{d}_c^2}\,\mathrm{wet}_{e,k,e}\,\alpha_{k,e}, \\
S_{k,v} &= \lambda_{\max}(\mathbf{G}_{k,v}) = \frac{1}{2}\left(\operatorname{tr}\mathbf{G}_{k,v} + \sqrt{\max\!\big((\operatorname{tr}\mathbf{G}_{k,v})^2 - 4\det\mathbf{G}_{k,v},\ 0\big)}\right), \\
\boldsymbol{\Lambda}_{\mathrm{int},k,v} &= -\frac{q^*_{k,v}}{S_{k,v}}\,\hat{\mathbf{r}}_v \times \sum_{m=0}^2 w_{\mathrm{skew},k,e_m}\,u_{C,k,e_m}\,\hat{\mathbf{n}}_{e_m}, \qquad q^*_{k,v} = q_{k,v} - \min\!\left(0.5\,\Delta t,\ \frac{0.25\,d_{v,\min,v}}{\max(\|\mathbf{u}_{B,k,v}\|, 0.05)}\right)\mathbf{u}_{B,k,v}\cdot\nabla_v q_{k,v}, \qquad q_{k,v} = \zeta_{C,k,v} + f_v, \\
\boldsymbol{\Lambda}_{\mathrm{coast},k,v} &= -f_v\big(\hat{\mathbf{r}}_v \times \mathcal{R}_v(u_{C,k})_v\big), \qquad \mathrm{Cor}_{\mathrm{BC},k,e} = \begin{cases} \alpha_{k,e}\big(\boldsymbol{\Lambda}_{\mathrm{int},k,v_0} I_{\mathrm{int},k,v_0} + \boldsymbol{\Lambda}_{\mathrm{int},k,v_1} I_{\mathrm{int},k,v_1}\big)\cdot\hat{\mathbf{n}}_e\,\mathrm{wet}_{e,k,e}, & n_{\mathrm{int},v}(k,e) \ge 1 \\ \frac{1}{2}\big(\boldsymbol{\Lambda}_{\mathrm{coast},k,v_0} + \boldsymbol{\Lambda}_{\mathrm{coast},k,v_1}\big)\cdot\hat{\mathbf{n}}_e\,\mathrm{wet}_{e,k,e}, & n_{\mathrm{int},v}(k,e) = 0 \ \text{(沿岸海峡)} \end{cases}
\end{aligned} \tag{9.6a}
$$

鉛直粘性ステップのあと、`"bc"` では C–B 間の速度偏差 $\delta u_{k,e} = (u^*_{C,k,e} - \mathcal{P}_{v\to e}(\mathbf{u}^*_{B,k})_e)\mathrm{wet}_{e,k,e}$ に対して海岸厳密 Hodge–Helmholtz 結合（$\gamma_{\mathrm{rot}} = 0.08$, $\gamma_{\mathrm{div}} = 0.06$, $\alpha_{\mathrm{null}} = 0.04$）を施す。沿岸・乾燥頂点上で $\psi_{k,v} \equiv 0$ となる純非発散流線関数修正が $u^*_C$ を調整し、純非回転発散修正と 4 階 $\ker(\mathcal{P}_{v\to e})$ ヌル空間減衰 $(\mathcal{I} - \mathcal{R}_v\mathcal{P}_{v\to e})^2$ が内点 $\mathbf{u}^*_B$ を調整し（沿岸頂点は $\mathcal{R}_v(u^{\mathrm{coupled}}_C)$ に固定）、順圧更新後の速度増分も同様に内点頂点へ持ち上げられる：

$$
\begin{aligned}
\psi_{k,v} &= I_{\mathrm{int},k,v}\operatorname{clamp}\!\left(\frac{\min_{e\in\mathcal{E}(v)} d_{v,e}}{6\max_{e\in\mathcal{E}(v)} d_{c,e}},\ 0,\ \frac{1}{6}\right)\sum_{e\in\mathcal{E}(v)} s_{v,e}\,d_{c,e}\,\delta u_{k,e}, \\
u^{\mathrm{coupled}}_{C,k,e} &= \left(u^*_{C,k,e} + \gamma_{\mathrm{rot}}\frac{\psi_{k,v_1} - \psi_{k,v_0}}{d_{v,e}}\right)\mathrm{wet}_{e,k,e}, \\
\Delta D_{k,i} &= (\nabla_{\mathrm{SCVT}}\cdot\delta u_k)_i\,\mathrm{wet}_{c,k,i}, \qquad \Delta u^{\mathrm{div}}_{B,k,e} = -\frac{\gamma_{\mathrm{div}}}{8}\frac{A_{c_0} + A_{c_1}}{2}\frac{\Delta D_{k,c_1} - \Delta D_{k,c_0}}{d_{c,e}}\mathrm{wet}_{c,k,c_0}\mathrm{wet}_{c,k,c_1}, \\
\tilde{\mathbf{u}}_{B,k,v} &= \mathbf{u}^*_{B,k,v} + \mathcal{R}_v(\Delta u^{\mathrm{div}}_{B,k})_v, \qquad \mathbf{n}^{(1)}_{B,k,v} = I_{\mathrm{int},k,v}\,\mathcal{P}_{\mathrm{tan},v}\!\big(\tilde{\mathbf{u}}_{B,k,v} - \mathcal{R}_v\mathcal{P}_{v\to e}(\tilde{\mathbf{u}}_{B,k})_v\big), \\
\mathbf{u}^{\mathrm{coupled}}_{B,k,v} &= \mathcal{P}_{\mathrm{tan},v}\!\Big(\tilde{\mathbf{u}}_{B,k,v} - \alpha_{\mathrm{null}}\big(\mathbf{n}^{(1)}_{B,k,v} - \mathcal{R}_v\mathcal{P}_{v\to e}(\mathbf{n}^{(1)}_{B,k})_v\big)\Big) \quad (n_{\mathrm{wet}} = 3), \\
\mathbf{u}^{n+1}_{B,k,v} &= \mathcal{P}_{\mathrm{tan},v}\!\Big(\mathbf{u}^{\mathrm{coupled}}_{B,k,v} + \mathcal{R}_v\big(u^{n+1}_{C,k} - u^{\mathrm{coupled}}_{C,k}\big)_v\Big) \quad (n_{\mathrm{wet}} = 3)
\end{aligned} \tag{9.20}
$$

外部重力波速 $c_{\mathrm{bt}} = \sqrt{g\max(H_{\max}, 50\ \mathrm{m})} \approx 232\ \mathrm{m\ s^{-1}}$ に対応するため、2D 順圧自由表面モード $(u_{\mathrm{bt}}, \eta)$ は最大 `MAX_BT_SUBSTEPS = 512` サブサイクル（$N_{\mathrm{bt}} = \operatorname{clamp}(\lceil\Delta t / (0.62\,\Delta c_{\min}/c_{\mathrm{bt}})\rceil, 1, 512)$、$\Delta t_{\mathrm{bt}} = \Delta t/N_{\mathrm{bt}}$）で融合 GPU カーネルにより積分される。一般化 Forward–Backward (GFB) 法（Shchepetkin & McWilliams, 2005; $\gamma_{\mathrm{fb}} = 0.10$）とステップ前鉛直平均流速 $\bar{u}^n_e$ に係留した定常抵抗ゼロの高速変動減衰 $r_{\mathrm{bt,pert}} = 1/\Delta t$ を用い、時間平均順圧流速 $\bar{u}_{\mathrm{bt},e}$ で 3D 流速の順圧成分を置換する：

$$
\begin{aligned}
F_{\mathrm{baro},e} &= \frac{\bar{u}^*_e - \bar{u}^n_e}{\Delta t} + g\frac{\eta^n_{c_1} - \eta^n_{c_0}}{d_{c,e}}\mathrm{wet}_{e,0,e} + r_{\mathrm{bt,pert}}\,\bar{u}^n_e, \\
\eta^{(m+1)}_i &= \operatorname{clamp}\!\Big(\eta^{(m)}_i - \Delta t_{\mathrm{bt}}\,\nabla_{\mathrm{SCVT}}\cdot(H_e u_{\mathrm{bt}}^{(m)})_i,\ -5.0,\ 5.0\Big)\mathbb{I}_{\mathrm{ocn},i}, \qquad \eta_{\mathrm{fb}}^{(m+1)} = (1 + \gamma_{\mathrm{fb}})\eta^{(m+1)} - \gamma_{\mathrm{fb}}\eta^{(m)}, \\
u_{\mathrm{bt},e}^{(m+1)} &= \operatorname{clamp}\!\left(\frac{u_{\mathrm{bt},e}^{(m)} + \Delta t_{\mathrm{bt}}\Big({-g}\dfrac{\eta_{\mathrm{fb},c_1}^{(m+1)} - \eta_{\mathrm{fb},c_0}^{(m+1)}}{d_{c,e}} + F_{\mathrm{baro},e}\Big)}{1 + \Delta t_{\mathrm{bt}}\,r_{\mathrm{bt,pert}}},\ -2.5,\ 2.5\right)\mathrm{wet}_{e,0,e}, \\
\bar{u}_{\mathrm{bt},e} &= \frac{1}{N_{\mathrm{bt}}}\sum_{m=1}^{N_{\mathrm{bt}}} u_{\mathrm{bt},e}^{(m)}, \qquad u^{n+1}_{k,e} = \operatorname{clamp}\!\big(u^*_{k,e} + (\bar{u}_{\mathrm{bt},e} - \bar{u}^*_e),\ -4.0,\ 4.0\big)\mathrm{wet}_{e,k,e}
\end{aligned} \tag{9.21}
$$

Boussinesq 座標系での力学水位偏差 $\eta$ を `float32` 全球平均ドリフトから分離するため、毎ステップ湿潤海域面積平均 $\overline{\eta}_{\mathrm{ocn}}$ を除去しつつ、正味淡水・河川・氷床融解水フラックスを Kahan 補償付きの全球ユースタティック海面水位状態 $\eta_{\mathrm{eust}}$ として積分し、初期 3D 塩分 $S_{\mathrm{init}}$（`sal_init`）を固定した全球熱膨張海面水位偏差 `zostoga` をオンライン診断する：

$$
\eta \leftarrow \eta - \overline{\eta}_{\mathrm{ocn}}, \qquad \Delta\eta_{\mathrm{eust}} = \frac{\overline{(R_{\mathrm{coast}} + P - E)}_{\mathrm{ocn}}\,\Delta t}{\rho_{\mathrm{sw}}}, \qquad \mathrm{zostoga} = \frac{\sum_{k,i}\mathrm{wet}_{c,k,i}\,h_{c,k,i}\,A_i\big(\overline{\rho'_{\mathrm{thermo},0}} - \rho'(T_{k,i}, S_{\mathrm{init},k,i}, z_{c,k})\big)}{\big(\rho_0 + \overline{\rho'_{\mathrm{thermo},0}}\big)\sum_i \mathrm{wet}_{c,0,i}\,A_i} \tag{9.7b}
$$

ここで $\overline{\rho'_{\mathrm{thermo},0}}$ は初期状態の `float64` 全球体積平均密度偏差である。

`enable_ogcm_ws3_vertical_momentum = true`（既定 false）のとき、`f_fixed` 内の 1 次風上鉛直運動量移流を停止し、伸長 $z^*$ 格子上の非一様 3 点風上バイアス 2 次再構成を Wicker and Skamarock (2002) の 3 段 RK3 各段で評価する（海面・海底・部分段差湿潤境界に接する界面では 2 点線形補間へ縮退する）。上側層厚 $h_m$ と下側層厚 $h_{m+1}$ を隔てる湿潤内点界面 $m + 1/2$ において上限付き上向き流速 $w_m = \operatorname{clamp}(\bar{w}_{m+1/2},\,-0.80\,\Delta z_m/\Delta t,\,0.80\,\Delta z_m/\Delta t)$ を定義し、上下両側に湿潤界面をもつ内点層では両界面をセル中心速度 $w_{c,k} = 0.5(w_k + w_{k-1})$ で同一方向に上風化して任意の $\partial w/\partial z$ に対する $2\Delta z$ モード成長率を非正に抑える（片側湿潤境界層では流入のみを適用する）。風下セル $d$・風上セル $u$・第 2 風上セル $u_2$ の界面からの距離を $(d_1, d_2, d_3) = (h_d/2,\,h_u/2,\,h_u + h_{u_2}/2)$ とすると次式を得る：

$$
\begin{aligned}
L_d &= \frac{d_2 d_3}{(d_1 + d_2)(d_1 + d_3)}, \qquad L_u = \frac{d_1 d_3}{(d_1 + d_2)(d_3 - d_2)}, \qquad L_{u_2} = 1 - L_d - L_u, \\
u_{m+1/2} &= L_d\,u_d + L_u\,u_u + L_{u_2}\,u_{u_2}, \qquad \left(\frac{\partial u_k}{\partial t}\right)_{\mathrm{vadv}} = \frac{w_{c,k}\,(u_{k+1/2} - u_{k-1/2})}{h_k}
\end{aligned} \tag{9.8b}
$$

`"bc"` および `"b"` モードの B 格子頂点速度でも同一のスカラ重み $(L_d, L_u, L_{u_2})$ を直交 3 成分へ適用したのち、球面接平面または海岸接線ベクトルへ射影する。

#### 9.4.5 KPP 境界層・直接ボロノイ辺シアー・Bryan–Lewis 背景拡散・内部潮汐混合

鉛直乱流混合は表層境界層、海洋内部のシアー不安定、背景等密度面横拡散、および海底地形由来の内部潮汐散逸を統合する。波浪結合時は KPP 評価前に海洋表面摩擦速度 $u_{*,o} = \sqrt{[(1 - A)\tau_a + \tau_{io}]/\rho_0}$ へ Langmuir 係数 $u_{*,o}^{\mathrm{KPP}} = \operatorname{clamp}(E_L, 1.0, 2.2)\,u_{*,o}$ を 1 回のみ乗じ（総拡散係数 $K_{v,\mathrm{tot}}$ へ二重乗算しない）、Large, McWilliams & Doney (1994, Eq. 24) に従いバルクリチャードソン数 $\mathrm{Ri}_{b,k}$ が臨界値 `kpp_ri_crit` $= \mathbf{0.45}$ を横切る深度を線形補間して境界層深さ $h_{\mathrm{BL}}$ を求める。安定成層 $B_0 > 0$ では $\max(0.7 u_{*,o}^{\mathrm{KPP}}/\max(|f_i|, 10^{-5}),\ h_{\mathrm{MLD},0.03})$ で上限を抑え、かつ第 1 亜表層界面 $N^2_{1+1/2}$ で減衰する風混合下限 $h_{\mathrm{wind,floor}}$ を設けることで浅い赤道水温躍層の過侵食を防ぐ。内部シアーには C 格子辺速度の Perot/Voronoi 恒等式に基づく直接辺シアー $S^2_{\mathrm{edge},c}$ と累積バルクシアー下限 $\Delta V^2_k$ を用いる：

$$
\begin{aligned}
S^2_{\mathrm{edge},c,k+1/2,i} &= \frac{1}{A_i}\sum_{e\in\mathcal{E}(i)} \frac{1}{2}d_{c,e} d_{v,e}\left(\frac{u_{k,e} - u_{k+1,e}}{\Delta z_{e,k+1/2}}\right)^2\mathrm{wet}_{e,k,e}\mathrm{wet}_{e,k+1,e}, \\
\Delta V^2_{k,i} &= \max\!\left((u_{\mathrm{cell},k,i} - u_{\mathrm{cell},0,i})^2 + (v_{\mathrm{cell},k,i} - v_{\mathrm{cell},0,i})^2,\ \frac{1}{2}\left(\sum_{m=0}^{k-1}\sqrt{S^2_{m+1/2,i}}\,\Delta z_{c,m+1/2,i}\right)^2\right), \\
\mathrm{Ri}_{b,k} &= \frac{\Delta b_k\,(z_{c,k} - z_{c,0})}{\Delta V^2_k + 2.1\sqrt{\max(N^2_{\mathrm{lvl},k}, 0)}\,z_{c,k}\,w_{s0,k} + 14.0\,(u_{*,o}^{\mathrm{KPP}})^2 + 10^{-10}}, \qquad \mathrm{Ri}_b(h_{\mathrm{BL}}) = 0.45, \\
\zeta_{10} &= \operatorname{clamp}\!\left(\frac{5 h_{c,0}\kappa\max(B_0, 0)}{(u_{*,o}^{\mathrm{KPP}})^3 + 10^{-12}},\ 0,\ 6\right), \qquad f_{\mathrm{strat}} = \big(1 + 400\max(N^2_{1+1/2}, 0)\big)^{-1/2}, \\
h_{\mathrm{wind,floor}} &= h_{c,0} + \mathbb{I}(u_{*,o}^{\mathrm{KPP}} > 1.5\times 10^{-3})\operatorname{clamp}\!\left(\frac{0.50\,u_{*,o}^{\mathrm{KPP}}}{\max(|f_i|, 2.5\times 10^{-5})}(1 + 1.5\zeta_{10})^{-1/2} f_{\mathrm{strat}},\ 0,\ 15.0\right)
\end{aligned} \tag{9.5a}
$$

ここで $w_{s0,k} = \kappa\big((u_{*,o}^{\mathrm{KPP}})^3 + 2\max(-B_0, 0)z_{c,k}\big)^{1/3}$（$\kappa = 0.40$）、$S^2_{k+1/2,i} = \max\big(S^2_{\mathrm{edge},c,k+1/2,i},\ (\partial_z u_{\mathrm{cell}})^2 + (\partial_z v_{\mathrm{cell}})^2\big)$ である。

これに乱流速度スケール $w_s(\sigma)$（$\sigma = z_{w,k+1}/h_{\mathrm{BL}}$）、3 次形状関数 $G(\sigma) = \sigma(1-\sigma)^2$、不安定時非局所フラックス $F_{\mathrm{NL},\psi}$（$C_s = 6.33$）、Large et al. (1994)＋Pacanowski & Philander (1981) シアーテール混合 $K_{v,\mathrm{shear}}(\mathrm{Ri}_g)$（$\nu_0 = 5.0\times 10^{-3}\ \mathrm{m^2\ s^{-1}}$, $\mathrm{Ri}_0 = 0.70$）、Bryan–Lewis 背景拡散 $K_{v,\mathrm{bg}}(z)$（$\kappa_{v,\mathrm{bg}} = 1.5\times 10^{-5}$, $\kappa_{v,\mathrm{abyss}} = 3.0\times 10^{-5}\ \mathrm{m^2\ s^{-1}}$）、および海底勾配 $|\nabla H|_i$ と粗度 $\sigma_{\mathrm{topo},i}$ に依存する Simmons et al. (2004) / St. Laurent et al. (2002) 内部潮汐混合（$E_0 = 2.8\times 10^{-3}\ \mathrm{W\ m^{-2}}$, $\Gamma_{\mathrm{tide}} = 0.20$, $q_{\mathrm{tide}} = 0.33$, $\zeta_{\mathrm{tide}} = 500\ \mathrm{m}$）を合算し、静的密度逆転層（$\partial_z\rho_{\mathrm{local}} < 0$）には対流調節 $\kappa_{v,\mathrm{conv}} = 1.0\ \mathrm{m^2\ s^{-1}}$ を適用する：

$$
\begin{aligned}
w_s(\sigma) &= \begin{cases} \kappa\big((u_{*,o}^{\mathrm{KPP}})^3 + 16\kappa\sigma\max(-B_0, 0)h_{\mathrm{BL}}\big)^{1/3}, & B_0 \le 10^{-11} \\ \dfrac{\kappa\,u_{*,o}^{\mathrm{KPP}}}{1 + \operatorname{clamp}\!\big(5 z_{w,k+1}\kappa B_0 / ((u_{*,o}^{\mathrm{KPP}})^3 + 10^{-12}),\ 0,\ 4\big)}, & B_0 > 10^{-11} \end{cases}, \qquad G(\sigma) = \sigma(1 - \sigma)^2, \\
K_{v,\mathrm{KPP}} &= \operatorname{clamp}\!\big(h_{\mathrm{BL}}\,w_s(\sigma)\,G(\sigma),\ 0,\ 0.10\big)\mathbb{I}(0 < \sigma < 1), \qquad F_{\mathrm{NL},\psi} = -6.33\,G(\sigma)\,\overline{w'\psi'}_0\,\mathbb{I}(B_0 < -10^{-11})\mathbb{I}(0 < \sigma < 1), \\
K_{v,\mathrm{shear}}(\mathrm{Ri}_g) &= \nu_0\left[1 - \min\!\left(\frac{\max(\mathrm{Ri}_g, 0)}{0.70},\ 1\right)^2\right]^3 + \frac{\nu_{\mathrm{PP}}}{\big(1 + 5\operatorname{clamp}(\mathrm{Ri}_g, 0, 10)\big)^2}, \\
K_{v,\mathrm{bg}}(z) &= 1.5\times 10^{-5} + 0.75\times 10^{-5}\left[1 + \tanh\!\left(\frac{z - 2000}{800}\right)\right], \\
E_{\mathrm{tide},i} &= E_0\operatorname{clamp}\!\left(\frac{|\nabla H|_i}{4\times 10^{-3}},\ 0,\ 4\right)^2\left[1 + 0.5\operatorname{clamp}\!\left(\frac{\sigma_{\mathrm{topo},i}}{250},\ 0,\ 4\right)\right]\operatorname{clamp}\!\left(\frac{H_i - 80}{220},\ 0.05,\ 1.0\right), \\
K_{v,\mathrm{tide},i}(z) &= \operatorname{clamp}\!\left(\frac{\Gamma_{\mathrm{tide}} q_{\mathrm{tide}} E_{\mathrm{tide},i}}{\rho_0\max(N^2_i(z), 10^{-7})}\frac{e^{-\max(H_i - z, 0)/500}}{500\max(1 - e^{-H_i/500}, 10^{-2})},\ 0,\ 5\times 10^{-3}\right), \\
K_{v,\mathrm{tot}}(z) &= \max\!\big(K_{v,\mathrm{bg}}(z) + K_{v,\mathrm{tide}}(z) + K_{v,\mathrm{KPP}}(z) + K_{v,\mathrm{shear}}(\mathrm{Ri}_g),\ \kappa_{v,\mathrm{conv}}\mathbb{I}(\partial_z\rho_{\mathrm{local}} < 0)\big)
\end{aligned} \tag{9.5}
$$

ここで $\mathrm{Ri}_g = N^2/(S^2 + 10^{-10})$、$\nu_{\mathrm{PP}}$（`kpp_pp_tail_nu0`、既定 $0.0\ \mathrm{m^2\ s^{-1}}$ で Pacanowski & Philander, 1981 の内部シアーテールを含まない純粋な Large et al., 1994 KPP）、$\overline{w'\psi'}_0 = (\psi_0^{\mathrm{post}} - \psi_0^{\mathrm{prev}})h_{0,\mathrm{eff}}/\Delta t$ は水温・塩分の表層運動学的フラックスである。

#### 9.4.6 渦パラメータ化・回転 Redi 拡散・2 サブステップ $z^*$ Zalesak FCT・深層加速・ボロノイ断面 AMOC/OHT

未解像の傾圧不安定による等密度面平坦化は Gent–McWilliams (1990) のボーラス転覆流れ関数 $\Psi_{\mathrm{GM}}$（`kappa_gm`）で表現し、Visbeck et al. (1997) の傾圧勾配増強 $f_{\mathrm{slope,GM}}$、Hallberg (2013) のロスビー半径 $L_{d,e}$ 減衰 $R_{\mathrm{GM},e}$（浅海陸棚テーパ付き）、滑らかな正半定値 Danabasoglu & McWilliams (1995, Eq. A.7) / Griffies (2004, Eq. 16.51) 中立面傾斜テーパー $t_{\mathrm{DM95}}$（`gm_slope_taper_c` $= S_c = 0.004$, `gm_slope_taper_d` $= S_d = 0.001$）、および Ferrari et al. (2008, Eq. 29) の境界層 2 次テーパーを併用する。Redi 交差項を $t_{\mathrm{Redi}} S_{\mathrm{unc}}$、対角鉛直拡散項を $t_{\mathrm{Redi}} S_{\mathrm{unc}}^2$ として同一係数 $t_{\mathrm{Redi}}$ に線形比例させることで、急傾斜前線域でも反拡散的な鉛直密度逆転を起こさずに拡散テンソルの正半定値性を維持する。さらに混合層内部の傾圧前線再成層は Fox-Kemper et al. (2008, 2011) のサブメソスケール混合層渦流れ関数 $\Psi_{\mathrm{MLE}}$ により表現され、合成ボーラス流速 $u_{\mathrm{GM},k,e}$（$\Psi_{\mathrm{tot}}$ 上限 $0.15\min(h_{e,k}, h_{e,k+1})$）を与える：

$$
\begin{aligned}
c_{1,e} &= 2.2\sqrt{\operatorname{clamp}\!\left(\frac{H_e}{1500},\ 0.01,\ 1.0\right)}\left[0.65 + \frac{0.35}{1 + (|f_e|/8\times 10^{-5})^2}\right], \qquad L_{d,e} = \frac{c_{1,e}}{\max(|f_e|,\ \sqrt{2\beta_e c_{1,e}},\ 10^{-6})}, \\
S_{\mathrm{unc},k+1/2,e} &= \operatorname{clamp}\!\left(\frac{-\overline{\partial_x\rho'}_e}{\max(\overline{\partial_z\rho_{\mathrm{local}}}_e,\,10^{-5})},\ -1,\ 1\right)\mathrm{wet}_{\mathrm{int},e}, \qquad t_{\mathrm{DM95},k+1/2,e} = \frac{1}{2}\left[1 + \tanh\!\left(\operatorname{clamp}\!\left(\frac{S_c - |S_{\mathrm{unc}}|}{S_d},\ -15,\ 15\right)\right)\right], \\
t_{\mathrm{Redi},k+1/2,e} &= \operatorname{clamp}\!\left(\frac{z_{w,k+1}}{\max(h_{\mathrm{BL},e}, 35)},\ 0,\ 1\right)^2 t_{\mathrm{DM95},k+1/2,e}, \qquad S_{x,k+1/2,e} = t_{\mathrm{Redi},k+1/2,e}\,S_{\mathrm{unc},k+1/2,e}, \\
S_{\mathrm{GM},k+1/2,e} &= \operatorname{clamp}\!\big(t_{\mathrm{DM95},k+1/2,e}\,S_{\mathrm{unc},k+1/2,e},\ -S_{\max},\ S_{\max}\big), \qquad R_{\mathrm{GM},e} = \frac{L_{d,e}^2}{L_{d,e}^2 + d_{c,e}^2}\operatorname{clamp}\!\left(\frac{H_e - 50}{200},\ 0.10,\ 1.0\right), \\
\Psi_{\mathrm{GM},k+1/2,e} &= \kappa_{\mathrm{GM}}\,R_{\mathrm{GM},e}\,f_{\mathrm{slope,GM}}(S_{\mathrm{GM}})\,S_{\mathrm{GM},k+1/2,e}\,\operatorname{clamp}\!\left(\frac{z_{w,k+1}}{\operatorname{clamp}(0.5 h_{\mathrm{BL},e}, 30, 75)},\ 0,\ 1\right), \qquad f_{\mathrm{slope,GM}}(S_{\mathrm{GM}}) = 0.65 + 0.80\operatorname{clamp}\!\left(\frac{|S_{\mathrm{GM}}|}{0.0020},\ 0,\ 1\right), \\
L_{f,e} &= \operatorname{clamp}\!\left(\frac{0.25}{\max(|f_e|, 10^{-6})},\ 1000,\ 15000\right), \qquad C_{\mathrm{FK},e} = 0.06\operatorname{clamp}\!\left(\frac{d_{c,e}}{L_{f,e}},\ 1.0,\ 8.0\right)\frac{|f_e|}{f_e^2 + (5\times 86400)^{-2}}, \\
\Psi_{\mathrm{MLE},k+1/2,e} &= \operatorname{clamp}\!\left(C_{\mathrm{FK},e}\,h_{\mathrm{BL},e}^2\Big({-\frac{g}{\rho_0}}\frac{\rho'_{0,c_1} - \rho'_{0,c_0}}{d_{c,e}}\Big)(1 - \xi^2)\Big(1 + \frac{5}{21}\xi^2\Big),\ -2.5,\ 2.5\right)\mathbb{I}(|\xi| < 1), \\
u_{\mathrm{GM},k,e} &= -\frac{\Psi_{\mathrm{tot},k+1/2,e} - \Psi_{\mathrm{tot},k-1/2,e}}{h_{e,k,e}}, \qquad K_{\mathrm{Redi},e} = \kappa_{\mathrm{Redi}}\big(0.15 + 0.85\,R_{\mathrm{GM},e}\big), \qquad (I + \Delta t\,\mathcal{L}_v)\Delta q = -\Delta t\,\mathcal{L}_v q'
\end{aligned} \tag{9.7}
$$

ここで $\xi = 2 z_{w,k+1}/\max(h_{\mathrm{BL},e}, 10) - 1$、$\kappa_{\mathrm{Redi}} = 900\ \mathrm{m^2\ s^{-1}}$ であり、$(I + \Delta t\,\mathcal{L}_v)\Delta q = -\Delta t\,\mathcal{L}_v q'$ は厳密テレスコーピング流束再構成による float32 安全な増分形式陰的鉛直拡散ソルバである。

偏西風強化に対する南大洋中規模渦エネルギーの遅延応答とジェット横断渦混合抑制を表現するため（`update_dynamic_gm_eddy_suppression`, `src/aoba/ocean_ogcm.py`; Ferrari & Nikurashin, 2010）、各海洋セルは平衡渦エネルギー $E_{\mathrm{eq}}$ へ向けて時定数 $\tau_{\mathrm{eddy}}$（`gm_eddy_tau_days`、既定値 $540\ \mathrm{d}$）の厳密指数緩和で積分される予報渦エネルギー $E_{\mathrm{eddy}}$ を保持し、`gm_fn10_gamma` で制御される係数 $f_{\mathrm{FN10},e}$ により GM・Redi 双方のエッジ拡散係数を変調する：

$$
\begin{aligned}
E_{\mathrm{eddy}}^{n+1} &= E_{\mathrm{eddy}}^n + \big(1 - e^{-\Delta t / \tau_{\mathrm{eddy}}}\big)\big(E_{\mathrm{eq}} - E_{\mathrm{eddy}}^n\big), \\
f_{\mathrm{FN10},e} &= \operatorname{clamp}\!\left(\frac{\sqrt{E_{\mathrm{eddy},e} / \max(E_{\mathrm{eq},e},\,10^{-4})}}{1 + \gamma_{\mathrm{FN10}}\,R_{\mathrm{GM},e}\left(\frac{\max(|\bar{u}_e| - c_{w,e},\,0)}{u_{\mathrm{rms},e}}\right)^2},\,0.18,\,1.40\right), \\
R_{\mathrm{GM},e}^{\mathrm{eff}} &= R_{\mathrm{GM},e}\,f_{\mathrm{FN10},e}, \qquad K_{\mathrm{Redi},e}^{\mathrm{eff}} = K_{\mathrm{Redi},e}\,f_{\mathrm{FN10},e}
\end{aligned} \tag{9.7a}
$$

ここで $c_{w,e}$ は傾圧ロスビー波位相速度、$\bar{u}_e$ はエッジ $e$ における上層 $1000\ \mathrm{m}$ 層厚重み平均流速、$u_{\mathrm{rms},e} = \sqrt{\max(E_{\mathrm{eddy},e},\,10^{-3})}$、$\gamma_{\mathrm{FN10}}$ は Ferrari–Nikurashin ジェット横断抑制パラメータである。

等密度面拡散はトレーサ偏差 $q' = q - q_{\mathrm{ref}}$ に対して完全 3 次元回転 Redi (1982) テンソルを適用し、水平エッジ流束 $F_{\mathrm{Redi},h}$（鉛直交差微分項を含む）、ボロノイ重み $w_{\mathrm{vor},e} = \frac{1}{2} d_{c,e} d_{v,e}$ 上の CFL 制限付き陽的鉛直交差流束 $F_{\mathrm{Redi},v}^{\mathrm{cross}}$、および有効鉛直拡散係数 $K_{v,\mathrm{eff}} = K_{v,\mathrm{tot}} + K_{v,\mathrm{Redi}}$ へ統合される陰的対角成分 $K_{v,\mathrm{Redi}}$ に分解する：

$$
\begin{aligned}
F_{\mathrm{Redi},h,k,e} &= -K_{\mathrm{Redi},e}\,h_{e,k,e}\left(\partial_{x,e} q'_k + \overline{S_{x,e}\,\partial_z q'_e}^{\,z}_k\right)\mathrm{wet}_{e,k,e}, \\
F_{v,\mathrm{cap},k+1/2,i} &= \frac{0.35\min(h^*_{k,i}, h^*_{k+1,i})\big(|q'_{k+1,i} - q'_{k,i}| + 0.5\big)}{\Delta t}, \\
F_{\mathrm{Redi},v,k+1/2,i}^{\mathrm{cross}} &= \operatorname{clamp}\!\left(\frac{\kappa_{\mathrm{Redi}}}{A_i}\sum_{e\in\mathcal{E}(i)} w_{\mathrm{vor},e}\,S_{x,k+1/2,e}\,\frac{\partial_{x,e} q'_k + \partial_{x,e} q'_{k+1}}{2},\ -F_{v,\mathrm{cap}},\ F_{v,\mathrm{cap}}\right), \\
K_{v,\mathrm{Redi},k+1/2,i} &= \frac{\kappa_{\mathrm{Redi}}}{A_i}\sum_{e\in\mathcal{E}(i)} w_{\mathrm{vor},e}\,t_{\mathrm{Redi},k+1/2,e}\,S_{\mathrm{unc},k+1/2,e}^2
\end{aligned} \tag{9.22}
$$

3 次元トレーサ移流は偏差 $q' = q - q_{\mathrm{ref}}$ に対して $z^*$ 座標上の Zalesak (1979) 多次元流束補正輸送 (FCT) を実行し、$\Delta t > 1800\ \mathrm{s}$ の場合は自動的に $\Delta t/2$ の 2 サブステップ（$\eta^n \to \eta^{n+1/2} \to \eta^{n+1}$）へ分割する。全水平輸送 $U_{k,e} = h_{e,k,e}(u_{k,e} + u_{\mathrm{GM},k,e})$ に基づく低次単調風上流束 $(F^L_h, F^L_v)$ から予測値 $q'_{\mathrm{td}}$ を求め、$F_{\mathrm{Redi},h}, F_{\mathrm{Redi},v}^{\mathrm{cross}}, F_{\mathrm{NL}}$ を含む高次中心流束 $(F^H_h, F^H_v)$ を湿潤近傍の局所極値 $(q^{\min}, q^{\max})$ に制限し、さらに拡散後の第 0 層過冷却をブライン排出付き結氷へ変換する。千年スピンアップ加速時（`ocean_deep_accel` $= \alpha_{\mathrm{deep}} > 1$）には $300\ \mathrm{m}$ 以深の $T/S$ 鉛直拡散および Redi 傾向へ Bryan (1984) の深層加速係数 $\alpha_{\mathrm{Bryan}}(z_c)$ を乗じる：

$$
\begin{aligned}
q'_{\mathrm{td},k,i} &= q'_{k,i} + \frac{\Delta t\big(-\nabla_{\mathrm{SCVT}}\cdot F^L_{h,k,i} + F^L_{v,k+1/2,i} - F^L_{v,k-1/2,i}\big) - (h^{*,n+1}_{k,i} - h^{*,n}_{k,i})q'_{k,i}}{h^{*,n+1}_{k,i}}, \\
Q^+_{k,i} &= \frac{h^{*,n+1}_{k,i}}{\Delta t}\big(q^{\max}_{k,i} - q'_{\mathrm{td},k,i}\big), \qquad Q^-_{k,i} = \frac{h^{*,n+1}_{k,i}}{\Delta t}\big(q'_{\mathrm{td},k,i} - q^{\min}_{k,i}\big), \\
E_{\mathrm{frz},i} &= \rho_0 c_{p,\mathrm{sw}} h^{*,n+1}_{0,i}\max(T_{f,\mathrm{ocn},i} - T_{0,i},\ 0), \qquad \Delta m_{\mathrm{ice,frz},i} = \frac{E_{\mathrm{frz},i}}{L_{f0}}, \qquad \Delta S_{0,\mathrm{frz},i} = \frac{S_{0,i}\Delta m_{\mathrm{ice,frz},i}}{\rho_0 h^{*,n+1}_{0,i}}, \\
\alpha_{\mathrm{Bryan}}(z_c) &= 1 + (\alpha_{\mathrm{deep}} - 1)\,\frac{1}{2}\left[1 - \cos\!\left(\pi\operatorname{clamp}\!\left(\frac{z_c - 300}{1200},\ 0,\ 1\right)\right)\right]
\end{aligned} \tag{9.23}
$$

子午面転覆循環 (`msftmz`) および海洋熱輸送 (`hfbasin`) は、対象緯度 $\phi_m$ を横切るすべての湿潤辺からなる位相幾何学的に閉じたボロノイ緯度切断面 $\Gamma(\phi_m)$ 上で厳密積分される（北向き符号 $\sigma_{m,e} = \pm 1$、海盆マスク `global`・`atl_arc`・`indopac` 重み $b_{m,e} \in \{0, \frac{1}{2}, 1\}$）：

$$
\begin{aligned}
V_{\mathrm{north},b}(k, \phi_m) &= \sum_{e\in\Gamma(\phi_m)} b_{m,e}\,\sigma_{m,e}\,d_{v,e}\,h_{e,k,e}\big(u_{k,e} + u_{\mathrm{GM},k,e}\big)\mathrm{wet}_{e,k,e}, \qquad \Psi_{\mathrm{MOC},b}(z_{w,k}, \phi_m) = 10^{-6}\,\rho_0\sum_{l=0}^{k-1} V_{\mathrm{north},b}(l, \phi_m), \\
\mathrm{OHT}_b(\phi_m) &= \rho_0 c_{p,\mathrm{sw}}\sum_{k=0}^{N_{zo}-1}\sum_{e\in\Gamma(\phi_m)} b_{m,e}\,\sigma_{m,e}\,d_{v,e}\,h_{e,k,e}\left[\big(u_{k,e} + u_{\mathrm{GM},k,e}\big)\left(\frac{\theta_{k,c_0} + \theta_{k,c_1}}{2} - 273.15\right) - K_{\mathrm{Redi},e}\frac{\theta_{k,c_1} - \theta_{k,c_0}}{d_{c,e}}\right]\mathrm{wet}_{e,k,e}
\end{aligned} \tag{9.24}
$$

ここで混合層深 `mlotst` は表層基準ポテンシャル密度 $\sigma_0(T_k, S_k, 0)$ が深度 $10\ \mathrm{m}$ 値 $\sigma_0(10\ \mathrm{m})$ を $0.03\ \mathrm{kg\ m^{-3}}$ 上回る深度の線形鉛直補間から診断される。

#### 9.4.7 選択肢 3：`ocean_mode = "prescribed_sst"`（AMIP 規定海面境界、`src/aoba/ocean_prescribed.py`）

AMIP 大気単独実験向けに `ocean_mode = "prescribed_sst"` を選択した場合、混合層水温 $T_{\mathrm{ml}}$、海氷質量 $m_{\mathrm{ice}}$、海氷上積雪 $\mathrm{SWE}_{\mathrm{ice}}$ は HadISST1 月別 $1^\circ\times 1^\circ$ ASCII アーカイブ、外部格子 NPZ、AOBA Zarr 出力、または解析的季節海面水温気候値（$T_{c,\mathrm{clim}} = -1.8 + 29.8\cos^2\phi + 4.5\sin(2\phi)\sin[2\pi(f_{\mathrm{yr}} - 0.30)]$）を日別線形補間して毎ステップ更新される（`amip_sst_offset_k` は開水域 $\mathrm{SIC}(t) < 0.15$ かつ $T_{\mathrm{SST}}(t) > T_{f,\mathrm{ocn}} + 0.15\ \mathrm{K}$ のみに加算）。式 (9.1) の線形被覆率関係と整合的に、海氷質量は $M_{\mathrm{crit}} = 460.0\ \mathrm{kg\ m^{-2}}$ に対する**線形則**で与えられ、既存積雪は密接度比に応じて保存的に保持される：

$$
\begin{aligned}
f_i(t) &= \operatorname{clamp}\big(\mathrm{SIC}(t),\ 0,\ 1\big), \qquad m_{\mathrm{ice}}(t) = 460.0\,f_i(t), \qquad T_{\mathrm{ml}}(t) = \operatorname{clamp}\!\big(T_{\mathrm{SST,eff}}(t),\ T_{f,\mathrm{ocn}},\ 315\ \mathrm{K}\big), \\
\mathrm{SWE}_{\mathrm{ice}}(t) &= \begin{cases} \mathrm{SWE}_{\mathrm{ice}}(t^-)\,\min\!\left(\dfrac{f_i(t)}{\max(f_i(t^-), 0.05)},\ 1.0\right), & f_i(t) > 0.05 \land f_i(t^-) > 0.05 \\ 20.0\,\mathbb{I}\big(f_i(t) > 0.15\big), & f_i(t) > 0.05 \land f_i(t^-) \le 0.05 \\ 0, & f_i(t) \le 0.05 \end{cases}
\end{aligned} \tag{9.7c}
$$

ここで $T_{\mathrm{SST,eff}}(t)$ は補間（および摂動加算後）の海面水温、$\mathrm{SIC}(t)$ は規定海氷密接度であり、連続結氷セルでは海氷表面・内部 3 層温度 $T_i, T_l$ をそのまま保持し新規結氷セルのみ $T_{f,\mathrm{ocn}}$ に初期化するとともに、サブグリッド海洋結氷加算を無効化する。

### 9.5 独立高解像度海洋グリッド結合 (`ocean_glevel > glevel`) と海流相対風速 (`src/aoba/ocean_coupler.py`)

海洋格子が大気格子より高解像度（`ocean_glevel > glevel`）のとき、両格子の海岸線は一致しない。各細密海洋セル $j$ は包含親大気セル $p(j) = \arg\max_i(\mathbf{x}_{\mathrm{ocn},j}\cdot\mathbf{x}_{\mathrm{atm},i})$ に対応づけられるが、親大気セルが陸分類（$f_{\mathrm{ocn,coarse}} < 0.5$）の場合は `ocn_to_atm_ocn_idx` により**最近傍の粗大気海洋セル**から示強境界量（$T_a, q_a, z_{0m}, g_a$）を参照し、沿岸フィヨルドや縁辺海への陸面高温・粗度混入を防ぐ。逆に湿潤細密海洋セルを全く含まない粗大気セルからの流出・カービングは最近傍湿潤細密海洋セル（`orphan_dst`）へ全量転送する。海洋 $\to$ 大気は湿潤面積加重平均、大気 $\to$ 海洋の示量フラックスは Barth–Jespersen 接平面線形再構成＋勾配制限 $\alpha_i \in [0, 1]$ のうえ全球残差 $\Delta M = \sum_i A_{\mathrm{atm},i} F_i - \sum_j A_{\mathrm{ocn},j} \tilde{F}_j$ を比例配分で厳密閉合する。3D OGCM 結合かつ `enable_current_rel_wind = true` 時には海流相対風速 $\mathbf{U}_{\mathrm{rel}}$（Renault et al., 2016）を用いる：

$$
\begin{aligned}
\bar{\psi}_{\mathrm{atm},i} &= \frac{\sum_{j:\,p(j)=i} A_{\mathrm{ocn},j}\,w_{\mathrm{wet},j}\,\psi_{\mathrm{ocn},j}}{\sum_{j:\,p(j)=i} A_{\mathrm{ocn},j}\,w_{\mathrm{wet},j}}, \qquad \alpha_i = \min_{j:\,p(j)=i}\,\operatorname{clamp}\!\left(\frac{\max(F_i, 0)}{\max(-\delta c_j,\,10^{-30})},\ 0,\ 1\right), \\
\Delta E_{\mathrm{ocn},j} &= \Delta E_{\mathrm{atm},q(j)} + \delta E_{\mathrm{coast}}, \qquad \delta E_{\mathrm{coast}} = \frac{\sum_{i\in\Omega_{\mathrm{atm}}} A_{\mathrm{atm},i}\,\Delta E_{\mathrm{atm},i} - \sum_{j\in\Omega_{\mathrm{ocn}}} A_{\mathrm{ocn},j}\,\Delta E_{\mathrm{atm},q(j)}}{\sum_{j\in\Omega_{\mathrm{ocn}}} A_{\mathrm{ocn},j}}, \\
\Delta E_{\mathrm{fb},j} &= -\rho_{\mathrm{sw}} c_{p,\mathrm{sw}} h_{\mathrm{ml},j}\left[1 - \exp\!\left(-\frac{\lambda_{\mathrm{as}}\,\Delta t}{\rho_{\mathrm{sw}} c_{p,\mathrm{sw}} h_{\mathrm{ml},j}}\right)\right]\big(T_{\mathrm{ocn},j}^n - \bar{T}_{\mathrm{ocn},p(j)}^n\big), \qquad \Delta E_{\mathrm{tot},j} = \Delta E_{\mathrm{ocn},j} + \big(\Delta E_{\mathrm{fb},j} - \overline{\Delta E}_{\mathrm{fb},p(j)}\big), \\
\mathbf{U}_{\mathrm{rel}} &= \mathbf{u}_a(z_1) - \mathbf{u}_o(z=0)
\end{aligned} \tag{9.8}
$$

ここで $\lambda_{\mathrm{as}} = \operatorname{clamp}(\rho_a c_p g_{a,h} + \rho_a L_v g_{a,q}\partial_T q_{\mathrm{sat}} + 4\varepsilon_o\sigma T_{\mathrm{ml}}^3,\ 5.0,\ 250.0)\ \mathrm{W\ m^{-2}\ K^{-1}}$ は親セル内の面積平均水温 $\bar{T}_{\mathrm{ocn},p(j)}^n$ に対する厳密ゼロ和の Haney (1971) / Barnier et al. (1995) / Ma et al. (2016) サブセル熱負フィードバックである。

単一の粗大気セル下に開水面と海氷域が混在する場合でも偽の海氷増殖ラチェットを生じないよう、`apply_atm_surface_increments_to_ocn_sfc` は総大気エンタルピー増分 $\Delta E_{\mathrm{atm},p} = \rho_{\mathrm{sw}} c_{p,\mathrm{sw}} h_{\mathrm{ml,atm}}\Delta T_{\mathrm{ml,atm}} - L_{f0}\Delta m_{\mathrm{ice,atm}}$ を 2 段階に分離する。第 1 段階では海氷上面融解熱 $E_{\mathrm{top,atm},p}$ を細密セルの既存海氷質量 $m_{\mathrm{ice},j}$ 重みで海氷被覆セルのみへ配分し、第 2 段階では残余エンタルピー $\Delta E_{\mathrm{rem},p}$ を式 (9.8) で全湿潤細密セルへ再配分したのち、各細密セル局所の塩分依存凍結点 $T_f(S_j)$ 基準の温度偏差 $\Delta T_{\mathrm{eff},j} = (T_{\mathrm{prov},j} - T_f(S_j)) + c_{\mathrm{comp},j}$ に応じて冬季リード結氷（$0 < \Delta T_{\mathrm{eff},j} < 0.90\ \mathrm{K}$ かつ $\Delta E_{\mathrm{tot},j} < 0$）、過冷却結氷、および冷却時遮蔽付き McPhee 底面融解へ配分する：

$$
\begin{aligned}
E_{\mathrm{top,atm},p} &= \min\!\big(f_{\mathrm{ice},p}\max(\Delta E_{\mathrm{atm},p}, 0),\ L_{f0}\max(-\Delta m_{\mathrm{ice,atm},p}, 0)\big), \qquad \Delta E_{\mathrm{rem},p} = \Delta E_{\mathrm{atm},p} - E_{\mathrm{top,atm},p}, \\
\tau_{\mathrm{basal},j} &= \frac{\max(h_{\mathrm{ml},j}, 5.0)}{0.0012\times 0.004}, \qquad s_{\mathrm{shield},j} = \begin{cases} \operatorname{clamp}(\Delta T_{\mathrm{eff},j}/1.20,\ 0.15,\ 1.0), & \Delta E_{\mathrm{tot},j} < 0 \\ 1.0, & \Delta E_{\mathrm{tot},j} \ge 0 \end{cases}, \\
f_{\mathrm{basal},j} &= f_{\mathrm{ice},j}\left[1 - \exp\!\left(-\frac{\Delta t}{\tau_{\mathrm{basal},j}}\right)\right] s_{\mathrm{shield},j}, \qquad E_{\mathrm{basal},j} = C_{w,j}\max(\Delta T_{\mathrm{eff},j}, 0)\,f_{\mathrm{basal},j}, \\
E_{\mathrm{frazil},j} &= \mathbb{I}\big(1 - f_{\mathrm{ice},j} > 0.01,\ \Delta E_{\mathrm{tot},j} < 0,\ 0 < \Delta T_{\mathrm{eff},j} < 0.90\big)\min\!\left(C_{w,j}(0.90 - \Delta T_{\mathrm{eff},j}),\ -0.55\,\Delta E_{\mathrm{tot},j}(1 - f_{\mathrm{ice},j})\left(1 - \frac{\Delta T_{\mathrm{eff},j}}{0.90}\right)\right)
\end{aligned} \tag{9.8a}
$$

物理海水温 $T_{\mathrm{next},j}$ は $[T_f(S_j), 313.15\ \mathrm{K}]$ にクランプされ、氷上積雪変化 $\Delta\mathrm{SWE}_{\mathrm{ice}}$ も海氷被覆セル上に保存再配分される。

### 9.6 予報表面波浪・Voronoi うねり伝播・Stokes/Langmuir 混合・波齢抗力・海塩飛沫 (`src/aoba/ocean_waves.py`)

`enable_wave_coupling = true` 時、予報有義波高 $H_s$ とピーク波周期 $T_p$ はまず深水群速度 $c_g = g T_p / (4\pi)$ および等方うねり平均自由行程スケール $L_{\mathrm{sw}} = 6\times 10^5\ \mathrm{m}$ を用いた開水域エッジ（$f_{\mathrm{open},c_0} > 0.05 \land f_{\mathrm{open},c_1} > 0.05$）上の水平輸送により、波浪エネルギー指標 $E_w = \operatorname{clamp}(H_s, 0, 20)^2 f_{\mathrm{open}}$ とエネルギー加重周期 $P_w = E_w T_p$ を伝播させる。全解像度で非負性とエネルギー保存を保つため、伝播は $N_{\mathrm{sub}} = \operatorname{clamp}(\lceil\Delta t\max_i R_i/0.40\rceil, 1, 32)$ サブステップ（$\Delta t_{\mathrm{sub}} = \Delta t/N_{\mathrm{sub}}$）および $0.42$-Courant 上限付き有効コンダクタンス $G_e^{\mathrm{eff}}$ で積分される：

$$
\begin{aligned}
c_g &= \frac{g T_p}{4\pi}\,f_{\mathrm{open}}, \qquad K_{\mathrm{swell},e} = 0.5\,\bar{c}_{g,e}\,\max(d_{c,e},\ L_{\mathrm{sw}}), \qquad G_e = w_{\mathrm{open},e}\,K_{\mathrm{swell},e}\,\frac{d_{v,e}}{d_{c,e}}, \\
S_i &= \frac{\Delta t_{\mathrm{sub}}}{A_i}\sum_{e\ni i} G_e, \qquad G_e^{\mathrm{eff}} = G_e\,\min\!\left(1.0,\ \frac{0.42}{\max(S_{c_0(e)},\ S_{c_1(e)},\ 10^{-12})}\right), \\
E_w^{(m+1)} &= f_{\mathrm{open},i}\left(E_{w,i}^{(m)} - \frac{\Delta t_{\mathrm{sub}}}{A_i}\sum_{e\ni i} G_e^{\mathrm{eff}}\big(E_{w,i}^{(m)} - E_{w,\mathrm{nb}}^{(m)}\big)\right)
\end{aligned} \tag{9.9a}
$$

$P_w^{(m+1)}$ も同様に更新されたのち、$H_s^* = \sqrt{\operatorname{clamp}(E_w^{(N_{\mathrm{sub}})}, 0, 400)} f_{\mathrm{open}}$ および $T_p^* = \operatorname{clamp}(P_w/\max(E_w, 10^{-4}), 2.5, 22.0\ \mathrm{s})$ が復元される。

続いて $(H_s, T_p)$ は Pierson–Moskowitz 平衡状態 $(H_{s,\mathrm{eq}}, T_{p,\mathrm{eq}})$ へ非対称厳密指数積分（発達時定数 $\tau_{\mathrm{grow}} = 6\ \mathrm{h}$、周期依存うねり減衰時定数 $\tau_{\mathrm{decay}}(T_p) = 18\ \mathrm{h}\cdot\operatorname{clamp}((T_p/8)^{1.5}, 1, 4)$; Ardhuin et al., 2009）で緩和し、深水表層 Stokes ドリフト $u_s$ と乱流ラングミュア数 $\mathrm{La}_t$ から KPP 混合強化係数 $E_L$（McWilliams & Sullivan, 2000; Takaya et al., 2010）および波齢依存海面抗力倍率 $\chi_{\mathrm{drag}}$（Janssen, 1991）を算出する：

$$
\begin{aligned}
H_{s,\mathrm{eq}} &= \operatorname{clamp}(0.0246\,U_{10}^2,\ 0,\ 18.0)\,f_{\mathrm{open}}, \qquad T_{p,\mathrm{eq}} = \operatorname{clamp}(0.81\,U_{10},\ 2.5,\ 20.0)\,f_{\mathrm{open}} + 2.5(1 - f_{\mathrm{open}}), \\
H_s^{n+1} &= \operatorname{clamp}\!\Big(H_s^* + \big(1 - e^{-\Delta t/\tau_H}\big)(H_{s,\mathrm{eq}} - H_s^*),\ 0,\ 20.0\Big)\,f_{\mathrm{open}}, \qquad T_p^{n+1} = \operatorname{clamp}\!\Big(T_p^* + \big(1 - e^{-\Delta t/\tau_T}\big)(T_{p,\mathrm{eq}} - T_p^*),\ 2.5,\ 22.0\Big), \\
u_s &= \operatorname{clamp}\!\left(\frac{\pi^3 H_s^2}{g T_p^3},\ 0,\ 1.2\right)\,f_{\mathrm{open}}, \qquad \mathrm{La}_t = \sqrt{\operatorname{clamp}\!\left(\frac{u_{*w}}{\max(u_s, 10^{-4})},\ 0.04,\ 25.0\right)}, \\
E_L &= \operatorname{clamp}\!\left(\sqrt{1 + \frac{0.08}{\mathrm{La}_t^4} + \frac{0.04}{\mathrm{La}_t^2}},\ 1.0,\ 2.2\right), \qquad \chi_{\mathrm{drag}} = \operatorname{clamp}\!\left(\left(\frac{25.0}{\operatorname{clamp}(c_p/u_{*a}, 5, 60)}\right)^{0.25},\ 0.85,\ 1.35\right)
\end{aligned} \tag{9.9}
$$

ここで $u_{*a} = \sqrt{1.3\times 10^{-3}}\max(U_{10}, 0.5)$、$c_p = g T_p/(2\pi)$ はピーク波位相速度である。

強風域（$U_{10} > 12\ \mathrm{m\ s^{-1}}$）では砕波海塩飛沫因子 $F_{\mathrm{spray}}$ が追加潜熱 $\Delta\mathrm{LH}_{\mathrm{spray}}$ および顕熱 $\Delta\mathrm{SH}_{\mathrm{spray}}$（Fairall et al., 2009; Andreas et al., 2015）を境界層へ注入し、海洋混合層は Kahan 加算による補償冷却 $\Delta T_{\mathrm{spray}}$ でエネルギーを厳密保存する：

$$
\begin{aligned}
F_{\mathrm{spray}} &= \operatorname{clamp}\!\left(\left(\frac{\max(U_{10} - 12,\ 0)}{20}\right)^{2.6},\ 0,\ 4.0\right) f_{\mathrm{open}}, \qquad \Delta\mathrm{LH}_{\mathrm{spray}} = \operatorname{clamp}\!\left(120\,F_{\mathrm{spray}}\,\frac{\Delta q}{0.006},\ 0,\ 450\right), \\
\Delta\mathrm{SH}_{\mathrm{spray}} &= \operatorname{clamp}\!\left(25\,F_{\mathrm{spray}}\,\frac{\Delta T_{sa}}{2} - 0.25\,\Delta\mathrm{LH}_{\mathrm{spray}},\ -150,\ 150\right), \qquad \Delta T_{\mathrm{spray}} = -\frac{\Delta t\,(\Delta\mathrm{LH}_{\mathrm{spray}} + \Delta\mathrm{SH}_{\mathrm{spray}})}{\rho_0 c_{p,\mathrm{sw}} h_{\mathrm{ml}}}
\end{aligned} \tag{9.10}
$$

### 9.7 5 カテゴリ ITD・EVP 力学海氷 (`src/aoba/seaice_evp.py`)

`enable_seaice_evp_itd = true` 時、海氷の面積割合 $a_n \ge 0$（$\sum_n a_n = A \le 1$）および単位面積体積 $v_n \ge 0$（$\sum_n v_n = m_{\mathrm{ice}}/\rho_{\mathrm{si}}$）を 5 つの氷厚カテゴリ（下限境界 $0.0, 0.60, 1.40, 2.40, 3.60\ \mathrm{m}$）で予報する。各ステップの最初に `step_surface` からの熱力学的体積変化 $\Delta v = m_{\mathrm{ice}}^{\mathrm{sfc}}/\rho_{\mathrm{si}} - \sum_n v_n$ を同期し、成長時（$\Delta v > 0$）には開水面側方結氷 $\Delta v_{\mathrm{lat}} = \Delta v(1 - A)$ をパンケーキ・フラジル基準厚 $h_0 = 0.12\ \mathrm{m}$ でカテゴリ 0 の面積拡張へ、結氷成長 $\Delta v_{\mathrm{cong}} = \Delta v\,A$ を $a_n/A$ 重みで各カテゴリへ配分し、融解時（$\Delta v < 0$）には面積を $(v_n^{\mathrm{new}}/v_n)^{0.12}$ で縮小させたのち、カテゴリ再配分（rebinning）および総密接度 $A > 1$ 時の厚さ 2 倍化機械的リジング（$a_{n+1} \mathrel{+}= 0.5\Delta a_n$）を行う。運動量積分後には全 11 場 $(a_{0..4}, v_{0..4}, \mathrm{SWE}_{\mathrm{ice}})$ を水平拡散 $K_{\mathrm{ice}} = 40\ \mathrm{m^2\ s^{-1}}$ 付き 2 段 SSP-RK2（Heun 法）＋Kahan 体積加算で保存移流し、移流後に再度リジングと再配分を適用する：

$$
\begin{aligned}
\Delta v_{\mathrm{lat}} &= \Delta v\,(1 - A), \qquad \Delta a_{0,\mathrm{lat}} = \min\!\left(\frac{\Delta v_{\mathrm{lat}}}{0.12},\ 1 - A\right), \qquad \Delta v_n = \delta_{n,0}\Delta v_{\mathrm{lat}} + \Delta v_{\mathrm{cong}}\frac{a_n}{\max(A, 10^{-6})} \quad (\Delta v > 0), \\
a_n^{\mathrm{new}} &= a_n\left(\frac{v_n^{\mathrm{new}}}{\max(v_n, 10^{-7})}\right)^{0.12} \quad (\Delta v < 0), \qquad \left(\frac{\partial \mathbf{q}}{\partial t}\right)_{\mathrm{adv}} = -\nabla_{\mathrm{SCVT}}\cdot\big(\mathbf{u}_{\mathrm{ice}}\mathbf{q}_{\mathrm{up}} - K_{\mathrm{ice}}\nabla_e\mathbf{q}\big), \qquad \mathbf{q} = (a_{0..4}, v_{0..4}, \mathrm{SWE}_{\mathrm{ice}})
\end{aligned} \tag{9.25}
$$

海氷内部応力は Hibler (1979) 圧縮強度 $P$（$P^* = 2.75\times 10^4\ \mathrm{N\ m^{-2}}$, $C^* = 20$, 楕円軸比 $e = 2$）および Kreyscher et al. (2000) の線形歪み速度下限 $\Delta = \Delta_{\mathrm{kin}} + \Delta_{\min}$（$\Delta_{\min} = 2.0\times 10^{-9}\ \mathrm{s^{-1}}$）に基づく Hunke & Dukowicz (1997, Eqs. 16–17) 弾粘塑性 (EVP) レオロジーに従う。ガリレイ不変の重み付き最小二乗 (WLS) セル重み $(w_{11}, w_{22}, w_{12})$ で対称歪み速度テンソル $(\dot{\varepsilon}_{11}, \dot{\varepsilon}_{22}, \dot{\varepsilon}_{12})$（$\dot{\varepsilon}_I = \dot{\varepsilon}_{11} + \dot{\varepsilon}_{22}$, $\dot{\varepsilon}_D = \dot{\varepsilon}_{11} - \dot{\varepsilon}_{22}$, $\dot{\varepsilon}_{II} = \sqrt{\dot{\varepsilon}_D^2 + 4\dot{\varepsilon}_{12}^2}$）を再構成し、融合 GPU カーネル内で $N_{\mathrm{EVP}} = 24$ 弾性サブサイクル（$\Delta t_e = \Delta t / 24$, $T_{\mathrm{damp}} = 0.36\Delta t$, $\alpha_e = \Delta t_e/T_{\mathrm{damp}}$）を実行して楕円降伏曲線クランプ付きの全 3 応力テンソル成分 $(\sigma_1, \sigma_2, \sigma_{12})$（$\sigma_{11} = \frac{1}{2}(\sigma_1 + \sigma_2)$, $\sigma_{22} = \frac{1}{2}(\sigma_1 - \sigma_2)$）を時間発展させる：

$$
\begin{aligned}
P &= P^* V\,\exp\!\big(-C^*(1 - A)\big), \qquad \Delta_{\mathrm{kin}} = \sqrt{\dot{\varepsilon}_I^2 + e^{-2}\dot{\varepsilon}_{II}^2}, \qquad \Delta = \Delta_{\mathrm{kin}} + \Delta_{\min}, \qquad \zeta = \frac{P}{2\Delta}, \qquad \eta = \frac{\zeta}{e^2}, \\
\sigma_1^{\mathrm{new}} &= \operatorname{clamp}\!\left(\frac{\sigma_1 + 2\alpha_e\zeta(\dot{\varepsilon}_I - \Delta_{\mathrm{kin}})}{1 + \alpha_e},\ -2P - 1,\ 0\right), \\
\tilde{\sigma}_2 &= \frac{\sigma_2 + 2\alpha_e\eta\dot{\varepsilon}_D}{1 + \alpha_e}, \qquad \tilde{\sigma}_{12} = \frac{\sigma_{12} + 2\alpha_e\eta\dot{\varepsilon}_{12}}{1 + \alpha_e}, \qquad (\sigma_2^{\mathrm{new}}, \sigma_{12}^{\mathrm{new}}) = \min\!\left(1,\ \frac{P + 1}{\max(\sqrt{\tilde{\sigma}_2^2 + 4\tilde{\sigma}_{12}^2},\ 10^{-12})}\right)(\tilde{\sigma}_2, \tilde{\sigma}_{12})
\end{aligned} \tag{9.11}
$$

離散仮想仕事原理 $-\sum_i A_i(\sigma_{11}\dot{\varepsilon}_{11} + \sigma_{22}\dot{\varepsilon}_{22} + 2\sigma_{12}\dot{\varepsilon}_{12}) = \sum_e d_{c,e} d_{v,e} u_{\mathrm{ice},e} (\nabla\cdot\boldsymbol{\sigma})_e$ より、WLS 歪み速度演算子はボロノイ辺上の厳密な歪対称随伴内部応力発散 $(\nabla\cdot\boldsymbol{\sigma})_e$ を与える。各 EVP サブサイクルは陰的二次海洋抗力（$C_w = 5.5\times 10^{-3}$, $m_{\mathrm{safe},e} = \max(m_{\mathrm{ice},e}, 10\ \mathrm{kg\ m^{-2}})$, 速度上限 $u_{\mathrm{cap}} = \min(0.60, 0.25\,\Delta c_{\min}/\Delta t)$）付きの 2 段半陰的中点法で運動量方程式を解き、海氷–海洋応力 $\tau_{io,e} = a_{\mathrm{ice},e}\rho_0 C_w|u_{\mathrm{ice},e} - u_{o,0,e}|(u_{\mathrm{ice},e} - u_{o,0,e})$ を OGCM へ引き渡す：

$$
\begin{aligned}
(\nabla\cdot\boldsymbol{\sigma})_e &= -\frac{1}{d_{c,e} d_{v,e}}\sum_{i\in\{c_0(e), c_1(e)\}} A_i\big(\sigma_{11,i} w_{11,i,e} + \sigma_{22,i} w_{22,i,e} + 2\sigma_{12,i} w_{12,i,e}\big), \\
m_{\mathrm{ice}}\frac{\partial\mathbf{u}_{\mathrm{ice}}}{\partial t} &= -m_{\mathrm{ice}} f\hat{\mathbf{k}}\times\mathbf{u}_{\mathrm{ice}} + A\boldsymbol{\tau}_a + A\rho_0 C_w\big(|\mathbf{u}_o - \mathbf{u}_{\mathrm{ice}}| + 0.05\big)(\mathbf{u}_o - \mathbf{u}_{\mathrm{ice}}) - m_{\mathrm{ice}} g\nabla\eta + \nabla\cdot\boldsymbol{\sigma}
\end{aligned} \tag{9.12}
$$

`enable_seaice_evp_itd = false` の場合は、`step_seaice_drift_voronoi` が正則化 $f$–$r_{\mathrm{ice}}$（$r_{\mathrm{ice}} = 5.5\times 10^{-5}\ \mathrm{s^{-1}}$）自由漂流および塑性リジング減衰 $\operatorname{clamp}((1500 - m_{\mathrm{ice}})/600, 0, 1)$ を実行する。

`enable_seaice_fct_advection = true`（既定 false）のとき、式 (9.25) の SSP-RK2 風上移流を湿潤海洋ボロノイ近傍のみ（$\mathrm{mask}_e = 1$）を用いた 2 次精度中点 Zalesak (1979) 流束補正輸送 (FCT) へ置き換える。低次風上＋拡散傾向 $t_L$、予測値 $q_{\mathrm{td}} = \max(q + \Delta t\,t_L, 0)$、および中点状態 $q_{1/2} = \max(q + 0.5\Delta t\,t_L, 0)$ から、反拡散外向き辺流束 $a_{c\to n}$ とセル制限比 $(R_c^+, R_c^-)$ は次式で与えられる：

$$
\begin{aligned}
F_{L,c\to n} &= \max(u_{\mathrm{out}}, 0)\,q_c + \min(u_{\mathrm{out}}, 0)\,q_n - K_{\mathrm{ice}}\,d_{c,e}^{-1}(q_n - q_c), \\
F_{H,c\to n} &= \tfrac{1}{2}u_{\mathrm{out}}\big(q_{1/2,c} + q_{1/2,n}\big) - K_{\mathrm{ice}}\,d_{c,e}^{-1}(q_{1/2,n} - q_{1/2,c}), \qquad a_{c\to n} = F_{H,c\to n} - F_{L,c\to n}, \\
R_c^+ &= \operatorname{clamp}\!\left(\frac{q_c^{\max} - q_{\mathrm{td},c}}{\Delta t\sum_{n\in\mathcal{N}_{\mathrm{ocn}}(c)}\max(-w_e a_{c\to n}, 0) + \varepsilon},\ 0,\ 1\right), \qquad R_c^- = \operatorname{clamp}\!\left(\frac{q_{\mathrm{td},c} - q_c^{\min}}{\Delta t\sum_{n\in\mathcal{N}_{\mathrm{ocn}}(c)}\max(w_e a_{c\to n}, 0) + \varepsilon},\ 0,\ 1\right), \\
\Delta q_{\mathrm{FCT},c} &= \Delta t\left(t_{L,c} - \sum_{n\in\mathcal{N}_{\mathrm{ocn}}(c)} w_e\,C_{c,n}\,a_{c\to n}\right)
\end{aligned} \tag{9.12b}
$$

ここで $w_e = d_{v,e}/A_c$、$\varepsilon = 10^{-12}$、局所極値 $(q_c^{\min}, q_c^{\max})$ は陸地を除いたセル $c$ と湿潤海洋隣接セルの $q$ および $q_{\mathrm{td}}$ から算出し、$C_{c,n}$ は $a_{c\to n} \ge 0$ のとき $\min(R_c^-, R_n^+)$、$a_{c\to n} < 0$ のとき $\min(R_c^+, R_n^-)$ である。

### 9.8 10 変数 3D FlexPFT 海洋生物地球化学・OMIP/mocsy 2.0 炭酸系・$\mathrm{O}_2$ / OMZ / 堆積物脱窒 (`src/aoba/ocean_bgc.py`)

`enable_ocean_bgc = true` 時、10 種の 3D 予報トレーサ（硝酸塩 $\mathrm{NO}_3$・植物プランクトン窒素 $P$・同炭素 $P_C$・動物プランクトン窒素 $Z$・デトリタス窒素 $D_N$・同炭素 $D_C$・溶存無機炭素 $\mathrm{DIC}$・全アルカリ度 $\mathrm{Alk}$・3 次元溶存鉄 $\mathrm{Fe}$・および `enable_ocean_o2_omz = true` 時の溶存酸素 $\mathrm{O}_2$）と予報クロロフィル窒素比 `chl_to_n` ($[\mathrm{g\ Chl\ (mol\ N)^{-1}}]$) が、OGCM の 2 サブステップ $z^*$ Zalesak FCT・回転 Redi・増分陰的鉛直拡散によりバッチ輸送される。地図非依存の初期場は全球平均 $\overline{\mathrm{NO}_3} = 30.5$、$\overline{\mathrm{DIC}} = 2250$、$\overline{\mathrm{Alk}} = 2424\ \mathrm{mmol\ m^{-3}}$、$\mathrm{Fe}(z) = 0.25 + 0.45(1 - e^{-z/500})\ \mathrm{nM}$、および AOU 整合な鉛直酸素分布 $\mathrm{O}_2(z) = \operatorname{clamp}(250 - 135\exp[-((z - 650)/380)^2] - 45(1 - e^{-z/1200}),\ 25,\ 340)\ \mathrm{mmol\ m^{-3}}$ で与えられる。

3 次元溶存鉄 $\mathrm{Fe}\ [\mathrm{nM} = \mu\mathrm{mol\ Fe\ m^{-3}}]$ は表層鉱物ダスト沈着（鉄含有 $3.5\%$・可溶率 $2\%$）・山火事 BC 由来可溶鉄沈着（鉄/BC 質量比 $4\%$・可溶率 $15\%$; Ito et al., 2019）・河川鉄流入 $F_{\mathrm{Fe,riv}}$ を受け、生物摂取／再無機化（$R_{\mathrm{Fe:C}} = 4.5\times 10^{-3}\ \mu\mathrm{mol\ Fe\ (mmol\ C)^{-1}}$）および Parekh 二次式 Fe–リガンド錯体平衡（$L_{\mathrm{tot}} = 0.55\ \mathrm{nM}$, $K_{\mathrm{FeL}} = 100\ \mathrm{nM^{-1}}$）から決まる遊離無機鉄 $\mathrm{Fe}'$ の粒子依存スキャベンジング（$k_{\mathrm{scav,ex}} = 0.045\ \mathrm{d^{-1}}$、背景減衰 $k_{\mathrm{scav,bg}} = 10^{-4}\ \mathrm{d^{-1}}$）と釣り合う：

$$
\begin{aligned}
S_{\mathrm{Fe}} &= \frac{1.253\times 10^4\,F_{\mathrm{dust,dep}} + 1.07\times 10^5\,F_{\mathrm{BC,dep}} + 10^6\,F_{\mathrm{Fe,riv}}}{h_0}, \qquad b_{\mathrm{lig}} = \mathrm{Fe} - L_{\mathrm{tot}} - K_{\mathrm{FeL}}^{-1}, \\
\mathrm{Fe}' &= \frac{1}{2}\left(b_{\mathrm{lig}} + \sqrt{b_{\mathrm{lig}}^2 + 4 K_{\mathrm{FeL}}^{-1}\mathrm{Fe}}\right), \\
\Delta\mathrm{Fe}_{\mathrm{scav}} &= -\mathrm{Fe}'\Big[-\operatorname{expm1}\!\left(-k_{\mathrm{scav,ex}}\big(0.35 + 0.65\operatorname{clamp}(D_C/2,\ 0,\ 3)\big)\Delta t_{\mathrm{d}}\right)\Big] - \mathrm{Fe}\Big[-\operatorname{expm1}\!\big(-k_{\mathrm{scav,bg}}\Delta t_{\mathrm{d}}\big)\Big]
\end{aligned} \tag{9.12b}
$$

さらに海底セル（$\mathbb{I}_{\mathrm{bot},k,i}$：深海熱水背景 $0.08$＋還元陸棚堆積物フラックス $1.75\,e^{-z_{\mathrm{bot}}/600}\ \mu\mathrm{mol\ Fe\ m^{-2}\ d^{-1}}$）に加え、非海底層の大陸縁辺斜面における湿潤–乾燥隣接壁面割合 $f_{\mathrm{wall},k,i} = n_{\mathrm{dry,nb}}(k,i)/n_{\mathrm{nb}}(i)$ に比例したサブグリッド側壁底生鉄供給および生物鉄循環が作用する：

$$
\Delta\mathrm{Fe}_{\mathrm{sed},k,i} = \frac{\Delta t_d}{h^*_{k,i}}\Big[\mathbb{I}_{\mathrm{bot},k,i}\big(0.08 + 1.75\,e^{-z_{\mathrm{bot},k,i}/600}\big) + (1 - \mathbb{I}_{\mathrm{bot},k,i})\cdot 0.35\times 1.75\,f_{\mathrm{wall},k,i}\,e^{-z_{c,k}/600}\Big], \qquad \Delta\mathrm{Fe}_{\mathrm{bio}} = R_{\mathrm{Fe:C}}\big(-\Delta C_{\mathrm{up}} + \Delta C_{Z,\mathrm{resp}} + \Delta C_{\mathrm{remin}} + \Delta C_{\mathrm{DOM}} + \Delta C_{\mathrm{benth}}\big) \tag{9.26}
$$

植物プランクトンの光順化・可変 C:N 化学量論・最適成長は FlexPFT 理論（Pahlow et al., 2013; Smith et al., 2016; Sasai et al., 2022, Eqs. 2–7）に基づく。クロロフィル自己遮蔽（$k_d = 0.04 + 0.03\,\mathrm{Chl}$）下の層平均 PAR と Arrhenius 温度関数 $F(T) = \exp[-(E_a/R)(T^{-1} - T_{\mathrm{ref}}^{-1})]$（$E_a = 32\ \mathrm{kJ\ mol^{-1}}$, $T_{\mathrm{ref}} = 293.15\ \mathrm{K}$）に対し、最適葉緑体 $\mathrm{Chl:C}$ 比 $\hat{\theta}$（$\alpha_I = 0.48$, $\zeta^{\mathrm{Chl}} = 0.60$, $R_M^{\mathrm{Chl}} = 0.05\ \mathrm{d^{-1}}$）は光順化ポテンシャル $V_{0,\mathrm{Chl}} = \mu_{\max}\sqrt{\max(F(T), 0.04)}$（$\mu_{\max} = 2.15\ \mathrm{d^{-1}}$, 閾値光量 $I_0 = \zeta^{\mathrm{Chl}} R_M^{\mathrm{Chl}}/\alpha_I$）を用いて評価される。潜在窒素摂取 $\hat{V}^N$（$\hat{V}_0 = 1.7\ \mathrm{d^{-1}}$, $\hat{A}_0 = 3.8$）、最適細胞 N:C クオータ $Q$（$Q_s = 0.0195$, $Q \in [1.05\,Q_s, 0.25]$）、細胞サイズ依存の 3D 鉄律速係数 $f_{\mathrm{Fe}}$（$K_{\mathrm{Fe}}(P)$ は貧栄養小型種 $0.044\ \mathrm{nM}$ からブルーム大型種 $0.22\ \mathrm{nM}$ へ連続遷移）、吸収 C:N 比 $\mathrm{CN}_{\mathrm{up}}$、および葉緑体配分 $f_C$ と夜間保持則（$I \le I_0$ で $\exp(-0.05 F(T)\Delta t_d)$）を備えた時間緩和型 $\mathrm{Chl:N}$ が解析的に求まる：

$$
\begin{aligned}
\hat{\theta} &= \mathbb{I}(I > I_0)\left[\frac{1}{\zeta^{\mathrm{Chl}}} + \frac{V_{0,\mathrm{Chl}}}{\alpha_I I}\Big(1 - W_0(e^y)\Big)\right], \qquad y = \ln\!\left(1 + \frac{R_M^{\mathrm{Chl}}}{\mu_{\max}}\right) + 1 + \frac{\alpha_I I}{\zeta^{\mathrm{Chl}} V_{0,\mathrm{Chl}}}, \qquad V_L = V_0\left(1 - e^{-\alpha_I\hat{\theta} I / V_0}\right), \\
\hat{V}^N &= \frac{V_{0,N}\,\mathrm{NO}_3}{\mathrm{NO}_3 + \dfrac{V_{0,N}}{A_{0,N}} + 2\sqrt{\dfrac{V_{0,N}}{A_{0,N}}\,\mathrm{NO}_3}}, \qquad Q = Q_s\left(1 + \sqrt{1 + \frac{1}{Q_s(V_L/\hat{V}^N + \zeta^N)}}\right), \qquad f_V = \frac{1 - Q_s/Q}{1 + (\hat{V}^N/V_L)(\zeta^N + Q^{-1})}, \\
K_{\mathrm{Fe}}(P) &= 0.22\left(0.20 + 0.80\,\frac{P}{P + 0.25}\right), \qquad f_{\mathrm{Fe}} = \frac{\mathrm{Fe}}{\mathrm{Fe} + K_{\mathrm{Fe}}(P)}, \qquad \mu_{\mathrm{fl}} = \frac{f_V\hat{V}^N}{Q}\,f_{\mathrm{Fe}}, \qquad \mathrm{CN}_{\mathrm{up}} = \min\!\left(\frac{1}{Q},\ 12.0\right), \\
f_C &= \operatorname{clamp}\!\left(1 - \frac{Q_s}{Q} - f_V,\ 0.08,\ 0.95\right), \qquad (\mathrm{Chl:N})^{n+1} = \begin{cases} (\mathrm{Chl:N})^n + \big(1 - e^{-\max(\mu_{\mathrm{fl}}, 0.35)\Delta t_d}\big)\big(\frac{f_C\hat{\theta}}{Q} - (\mathrm{Chl:N})^n\big), & I > I_0 \\ (\mathrm{Chl:N})^n\,e^{-0.05 F(T)\Delta t_d}, & I \le I_0 \end{cases}
\end{aligned} \tag{9.13}
$$

ここで $V_0 = \mu_{\max} F(T)$、$V_{0,N} = \hat{V}_0 F(T)$、$A_{0,N} = \hat{A}_0 F(T)$、$\zeta^N = 0.60$、$(\mathrm{Chl:N})^{n+1} \in [0.03, 3.5]\ \mathrm{g\ Chl\ (mol\ N)^{-1}}$、診断クロロフィルは $\mathrm{Chl} = P\cdot(\mathrm{Chl:N})^{n+1}$ である。

硝酸・鉄制限下の一次生産（$\Delta N_{\mathrm{up}} = \min(\mu_{\mathrm{fl}} P\Delta t_d,\ 0.5\mathrm{NO}_3,\ 0.5\mathrm{Fe}/(R_{\mathrm{Fe:C}}\mathrm{CN}_{\mathrm{up}}))$, $\Delta C_{\mathrm{up}} = \mathrm{CN}_{\mathrm{up}}\Delta N_{\mathrm{up}}$）は、動的細胞比 $q_{\mathrm{C:N}} = \operatorname{clamp}(P_C/\max(P, 10^{-6}), 4, 40)$、Holling Type III 動物プランクトン摂食（$g_{\max} = 1.0\ \mathrm{d^{-1}}$, $K_G = 0.65\ \mathrm{mmol\ N\ m^{-3}}$, 同化効率 $\gamma_Z = 0.70$）、植物プランクトン枯死（$m_P = 0.015\ \mathrm{d^{-1}}$, $m_{P2} = 0.05$）、動物プランクトン排泄（$r_Z = 0.07\ \mathrm{d^{-1}}$）と 2 次枯死（$m_{Z2} = 0.28$）、Redfield ホメオスタシス余剰炭素呼吸（$R_{\mathrm{C:N}} = 106/16 = 6.625$）、現存量依存の沈降デトリタス対微生物 DOM 再無機化分配（$f_{\mathrm{det}}(P) = 0.16 + 0.36\,P/(P + 0.25)$）、$\mathrm{CaCO}_3$ レイン比 $r_{\mathrm{CaCO_3}} = 0.07$、指数分解（$r_{D0} = 0.105\ \mathrm{d^{-1}}$）、および海底即時再無機化付き後退オイラー Martin 曲線鉛直沈降（$w_{s,0} = 22.0\ \mathrm{m\ d^{-1}}$, $b = 0.858$; Kriest & Oschlies, 2008）からなる保存的 NPZD + $P_C$ + $\mathrm{CaCO}_3$ 系を駆動する：

$$
\begin{aligned}
\Delta N_{\mathrm{graz}} &= g_{\max} F(T)\frac{P^2}{K_G^2 + P^2} Z\,\Delta t_d, \qquad \Delta N_{\mathrm{pmort}} = \big(m_P F(T) P + m_{P2} P^2\big)\Delta t_d, \\
\Delta C_{Z,\mathrm{resp}} &= \gamma_Z\Delta N_{\mathrm{graz}}\big(q_{\mathrm{C:N}} - R_{\mathrm{C:N}}\big) + \Delta N_{Z,\mathrm{excr}}\,R_{\mathrm{C:N}}, \qquad f_{\mathrm{remin}} = -\operatorname{expm1}\big(-r_{D0} F(T)\Delta t_d\big), \\
\Delta D_N &= f_{\mathrm{det}}(P)\big(\Delta N_{\mathrm{pmort}} + (1 - \gamma_Z)\Delta N_{\mathrm{graz}}\big) + \Delta N_{Z,\mathrm{mort}} - f_{\mathrm{remin}} D_N, \\
\Delta\mathrm{Alk} &= -\Delta\mathrm{NO}_3 - 2\,r_{\mathrm{CaCO_3}}\big(\Delta C_{P\to D} + \Delta C_{\mathrm{fecal},D} + \Delta C_{Z,\mathrm{mort}} - f_{\mathrm{remin}} D_C\big), \\
w_s(z) &= \operatorname{clamp}\!\left(22.0 + \frac{r_{D0} F(T)}{0.858}\,z_{\mathrm{bot}},\ 22.0,\ 180.0\right), \qquad D_k^{n+1} = \frac{h^*_k D_k^* + F_{\mathrm{in},k}}{h^*_k + w_s(z_k)\Delta t_d}
\end{aligned} \tag{9.27}
$$

ケイ酸塩風化無効時（`balance_caco3_burial = true`）には、河川風化アルカリ度供給 $\Delta\mathrm{Alk}_{\mathrm{riv}}$（第 0 層 $\mathrm{DIC}$ への $+0.5\,\Delta\mathrm{Alk}_{\mathrm{riv}}$ を含む）を、Mucci (1983) / Millero (1995) の圧力補正海底方解石飽和度 $\Omega_{\mathrm{calc,bot}} = [\mathrm{Ca}^{2+}][\mathrm{CO}_3^{2-}]_{\mathrm{bot}}/K_{\mathrm{sp,calc}}(T, S, p_{\mathrm{bar}})$（$p_{\mathrm{bar}} = 0.1 z_{\mathrm{bot}}$, $[\mathrm{Ca}^{2+}] = 0.01028\,S/35$）で重み付けした海底 $\mathrm{CaCO}_3$ 埋没 $\Delta\mathrm{Alk}_{\mathrm{bur}}$ により全球積分ゼロで厳密相殺する：

$$
\begin{aligned}
f_{\mathrm{pres},i} &= \operatorname{clamp}\!\left(\frac{\Omega_{\mathrm{calc,bot},i} - 0.8}{0.6},\ 0.05,\ 1.0\right), \qquad w_{\mathrm{bur},i} = \big(\mathrm{epc100}_i\,f_{\mathrm{pres},i} + 10^{-12}\big)A_i\,\mathrm{wet}_{c,0,i}, \\
\Delta\mathrm{Alk}_{\mathrm{net}} &= \Delta\mathrm{Alk}_{\mathrm{riv}} - \Delta\mathrm{Alk}_{\mathrm{bur}}, \qquad \Delta\mathrm{DIC}_{\mathrm{bur}} = 0.5\,\Delta\mathrm{Alk}_{\mathrm{net}}
\end{aligned} \tag{9.13b}
$$

表層炭酸平衡は OMIP / mocsy 2.0（Orr & Epitalon, 2015; Orr et al., 2017）に従い、Lueker et al. (2000) の $K_1, K_2$、Dickson (1990) の $K_B$、Uppström (1974) の $B_T$、Millero (1995) の $K_W$ を用い、スケール変数 $x = [\mathrm{H}^+]\times 10^8$ の **12 回**有界減衰 Newton–Raphson 反復で $A_T(x) = A_{\mathrm{obs}}$ を解く。これに全球積分ゼロの OMIP 仮想淡水希釈（$\mathrm{DIC}_0 \mathrel{+}= 2070\,\Delta m'_{\mathrm{fw}}/(\rho_0 h^*_0)$, $\mathrm{Alk}_0 \mathrel{+}= 2363\,\Delta m'_{\mathrm{fw}}/(\rho_0 h^*_0)$）、海面気圧比 $P_{\mathrm{sfc}}/10^5\ \mathrm{Pa}$ でスケーリングした Weiss & Price (1980) の $\mathrm{CO}_2$ 溶解度、および**極域冬季 3% 開水リード換気下限**付きの Wanninkhof (2014) ガス交換速度 $k_w$ を組み合わせる：

$$
\begin{aligned}
A_T(x) &= C_T\frac{K_{1s} x + 2 K_{1s} K_{2s}}{x^2 + K_{1s} x + K_{1s} K_{2s}} + B_T\frac{K_{Bs}}{x + K_{Bs}} + \left(\frac{K_{Ws}}{x} - x\right)\times 10^{-8}, \qquad \mathrm{pH}_T = 8 - \log_{10} x, \\
f_{\mathrm{open,gas}} &= \operatorname{clamp}\big(1.0 - 0.97\,f_{\mathrm{ice}},\ 0.03,\ 1.0\big), \qquad k_w = f_{\mathrm{open,gas}}\cdot 6.97\times 10^{-7}\,U_{10}^2\sqrt{\frac{660}{\mathrm{Sc}_{\mathrm{CO_2}}}}, \\
[\mathrm{CO}_2]_{\mathrm{sat}} &= \phi_{\mathrm{CO_2}}^0\,X_{\mathrm{CO_2}}\,\frac{P_{\mathrm{sfc}}}{10^5}, \qquad f_{g\mathrm{CO_2}} = k_w\big([\mathrm{CO}_2]_{\mathrm{sat}} - [\mathrm{CO}_2^*]\big)
\end{aligned} \tag{9.14}
$$

溶存酸素 $\mathrm{O}_2$（`enable_ocean_o2_omz = true`）は Garcia & Gordon (1992) の飽和酸素濃度 $\mathrm{O}_{2,\mathrm{sat}}$、Anderson & Sarmiento (1994) の $R_{\mathrm{O_2:C}} = 138/106$、および同一の **3% 開水リード下限** $f_{\mathrm{open,gas}}$ 付きガス交換で予報される。$\mathrm{O}_2 < 20\ \mathrm{mmol\ m^{-3}}$ の貧酸素水塊 (OMZ) では**線形 Monod 関数** $f_{\mathrm{ox}} = \mathrm{O}_2/(\mathrm{O}_2 + 5.0)$ および OMZ ゲート $g_{\mathrm{OMZ}} = \operatorname{clamp}((20.0 - \mathrm{O}_2)/20.0, 0, 1)$ を介して硝酸還元（$R_{\mathrm{denit}} = 0.8\ \mathrm{mol\ N\ (mol\ O_2)^{-1}}$）へ遷移し、海底境界（$\mathbb{I}_{\mathrm{bot}}$）では水深減衰 $f_{\mathrm{shelf}}(z_{\mathrm{bot}}) = \exp(-z_{\mathrm{bot}}/350\ \mathrm{m})$ に従う **Middelburg et al. (1996) の浅海有機物フラックス依存・富栄養（$\mathrm{NO}_3 > 32\ \mathrm{mmol\ m^{-3}}$）堆積物脱窒**が作用して $\mathrm{NO}_3$ 還元 1 mol 当たり $+1\ \mathrm{eq\ Alk}$ を回復し、海洋 $\mathrm{N}_2\mathrm{O}$ 放出（第 10.6 節）へ結合する：

$$
\begin{aligned}
\frac{\partial\mathrm{O}_2}{\partial t} &= \mathcal{T}(\mathrm{O}_2) + R_{\mathrm{O_2:C}}\big(\mathrm{NPP} - f_{\mathrm{ox}} R_{\mathrm{remin}}\big) + \frac{k_w^{\mathrm{O_2}} f_{\mathrm{open,gas}}}{h^*_0}\big(\mathrm{O}_{2,\mathrm{sat}} - \mathrm{O}_2\big)\delta_{k,0}, \\
f_{\mathrm{ox}} &= \frac{\mathrm{O}_2}{\mathrm{O}_2 + 5.0}, \qquad g_{\mathrm{OMZ}} = \operatorname{clamp}\!\left(\frac{20.0 - \mathrm{O}_2}{20.0},\ 0,\ 1\right), \qquad R_{\mathrm{denit,OMZ}} = 0.8\,R_{\mathrm{O_2,dem}}(1 - f_{\mathrm{ox}})\,g_{\mathrm{OMZ}}, \\
R_{\mathrm{denit,sed}} &= \mathbb{I}_{\mathrm{bot}}\cdot 0.32\times 0.8\,R_{\mathrm{O_2,dem}}\big(0.25 + 0.75\,f_{\mathrm{shelf}}(z_{\mathrm{bot}})\big)\frac{\mathrm{NO}_3}{\mathrm{NO}_3 + 12.0}, \\
k_{\mathrm{eutro}} &= \mathbb{I}_{\mathrm{bot}}\cdot 3.5\times 10^{-7}\,f_{\mathrm{shelf}}(z_{\mathrm{bot}})\operatorname{clamp}\!\left(\frac{\mathrm{NO}_3 - 32.0}{32.0},\ 0,\ 4.0\right), \\
\Delta\mathrm{NO}_{3,\mathrm{denit}} &= \mathrm{NO}_3\left[1 - \exp\!\left(-\left(\frac{R_{\mathrm{denit,OMZ}} + R_{\mathrm{denit,sed}}}{\max(\mathrm{NO}_3, 10^{-4})} + k_{\mathrm{eutro}}\right)\Delta t\right)\right]
\end{aligned} \tag{9.15}
$$

百年〜千年スケールの固定窒素収支を脱窒損失と均衡させるため、温暖（$T_c > 18\ ^\circ\mathrm{C}$）・低硝酸・鉄律速下の表層ジアゾトロフ $\mathrm{N}_2$ 固定（Monteiro et al., 2011; Landolfi et al., 2017）が $-1:1$ のアルカリ度低下を伴って第 0 層へ $\Delta\mathrm{NO}_{3,\mathrm{fix}}$ を供給し、さらに外部窒素供給においては大気 $\mathrm{HNO}_3$ 沈着（$-\Delta\mathrm{NO}_{3,\mathrm{atm}}$ のアルカリ度低下）と河口脱窒透過率 $0.28\times$（Seitzinger et al., 2006）の電荷中立な河川 DIN（アルカリ度減算なし）を厳密に区別する：

$$
\begin{aligned}
\Delta\mathrm{NO}_{3,\mathrm{fix}} &= r_{\mathrm{fix},\max}\,\frac{\Delta t}{86400}\left[\operatorname{clamp}\!\left(\frac{T_{c,0} - 18}{10},\ 0,\ 1\right)\right]^2 \frac{K_{N,\mathrm{inh}}}{K_{N,\mathrm{inh}} + \mathrm{NO}_{3,0}}\,\frac{\mathrm{Fe}_{\mathrm{sfc}}}{\mathrm{Fe}_{\mathrm{sfc}} + 0.08}\,(1 - f_{\mathrm{ice}}), \\
\Delta\mathrm{NO}_{3,\mathrm{atm}} &= \frac{(F_{\mathrm{N,light}} + F_{\mathrm{N,fire}})\Delta t}{0.014007\,h^*_0}\times 10^3, \qquad \Delta\mathrm{NO}_{3,\mathrm{riv}} = \frac{0.28\,F_{\mathrm{N,riv}}\Delta t}{0.014007\,h^*_0}\times 10^3, \\
\Delta\mathrm{DIC}_{\mathrm{riv}} &= \frac{F_{C,\mathrm{riv}}\Delta t}{0.012011\,h^*_0}\times 10^3, \qquad \Delta\mathrm{Alk}_{0,\mathrm{ext}} = -\Delta\mathrm{NO}_{3,\mathrm{fix}} - \Delta\mathrm{NO}_{3,\mathrm{atm}}
\end{aligned} \tag{9.15b}
$$

ここで $r_{\mathrm{fix},\max} = 0.038\ \mathrm{mmol\ N\ m^{-3}\ d^{-1}}$、$K_{N,\mathrm{inh}} = 1.5\ \mathrm{mmol\ N\ m^{-3}}$ である。任意の拡張海洋・雪氷圏結合（非 Redfield DOM と 2 段階硝化を含む海洋微生物ループ、代謝酸素指標と EEZ 漁業を備えたハイブリッド `BOATSv2 × FEISTY` 魚類サイズスペクトル、および `PICO` 棚氷底面キャビティ・10 クラス氷山）は [`docs/formulation_hesm_ja.md`](formulation_hesm_ja.md) の H.10、H.13、および H.15 節で定式化する。

---

---

## 10. 大気化学 (`o3_mode`)・自然/火山/人為エアロゾル・炭素/微量気体循環 (`co2_mode`)・水安定同位体

### 10.1 物質循環・微量気体・同位体結合の概要

大気オゾン、鉱物ダスト、自然および人為起源エアロゾル、成層圏火山性硫酸塩、閉ループ炭素・メタン・亜酸化窒素循環、ならびに 3D 安定水同位体（$\mathrm{H}_2^{18}\mathrm{O}$, $\mathrm{HDO}$）は、球面重心ボロノイ分割（SCVT）流束制限輸送（FCT）、放射伝達、雲微物理、および陸域/海洋生物地球化学と双方向に結合される（図 10.1）。

![図 10.1: 閉ループ物質循環・水安定同位体・動的氷床・汎用惑星プリセット](assets/fig_07_biogeochem_planetary.svg)

### 10.2 大気オゾン (`o3_mode`)・3D 光化学・成層圏水蒸気 (`src/aoba/ozone_forcing.py`, `src/aoba/ozone_chemistry.py`)

`[forcing] o3_mode` セレクタにより、処方 1D プロファイルから完全双方向 3D 光化学までの 4 種類のオゾン表現を選択できる（表 10.1）。

| `o3_mode` | 次元 | 物理内容・データ源 | 利点 | 制約・留意点 |
| :--- | :--- | :--- | :--- | :--- |
| `"rcemip"` | 1D ($p$) | Wing et al. (2018) ガンマ解析プロファイル | 計算負荷ゼロで RCEMIP 相互比較基準と厳密整合する。 | 緯度勾配・季節変化・極渦オゾン変動を表現しない。 |
| `"latitude_seasonal"` *(既定)* | 2D ($\phi, p, t$) | 地図不要の緯度×季節 Brewer–Dobson 解析オゾン | 外部ファイル不要・ほぼゼロ負荷で中高緯度の春季オゾン極大を再現し、古気候や理想化実験にも適用できる。 | 力学輸送・火山エアロゾル・PSC・$\mathrm{CH}_4/\mathrm{LNO}_x$ との双方向化学フィードバックを持たない。 |
| `"climatology"` | 2D 帯状月平均 | 外部 CMIP6 / CMIP7 input4MIPs NetCDF | 歴史気候再現および CMIP 実験の標準強制と整合する。 | 外部データファイルが必要であり、現代以外の軌道・気候状態では固定分布となる。 |
| `"prognostic"` | 3D ($\mathbf{x}, z, t$) | 3D FCT＋Chapman UV＋$\mathrm{NO}_x/\mathrm{HO}_x$＋PSC＋対流圏前駆体＋乾性沈着＋火山/太陽応答 | Brewer–Dobson 輸送・オゾンホール・火山/太陽応答・系外惑星大気化学を自己無撞着に予報できる。 | 3D トレーサ移流と光化学計算の追加コストを要し、成層圏温度バイアスが PSC 反応へ影響する。 |

`o3_mode = "rcemip"` では、オゾン体積混合比 $\chi_{\mathrm{O_3}}^{\mathrm{rcemip}}(p)$ は気圧 $p_{\mathrm{hPa}} = 0.01\,p\ [\mathrm{hPa}]$ に関する水平一様な Wing et al. (2018) ガンマ分布に従う。`o3_mode = "latitude_seasonal"` では、極向き Brewer–Dobson 下降流によりピーク気圧高度 $g_3(\phi)$ が高緯度ほど低空へ下がり、季節位相係数 $f_{\mathrm{seas}}(\phi, \mathrm{DOY})$ と極向き柱増幅係数 $g_1(\phi, \mathrm{DOY})$ が中高緯度春季のオゾン全量極大（熱帯 $\sim 260\ \mathrm{DU}$ から高緯度 $360\text{–}400\ \mathrm{DU}$；Fortuin & Kelder, 1998）を再現する：

$$
\begin{aligned}
\chi_{\mathrm{O_3}}^{\mathrm{rcemip}}(p) &= 10^{-6}\,g_1\,p_{\mathrm{hPa}}^{g_2}\exp\!\left(-\frac{p_{\mathrm{hPa}}}{g_3}\right), \qquad (g_1, g_2, g_3) = (3.6478,\ 0.83209,\ 11.3515), \\
g_3(\phi) &= 9.5 + 6.5\sin^2\phi, \qquad f_{\mathrm{seas}}(\phi, \mathrm{DOY}) = 1 + 0.16\sin\phi\cos\!\left(\frac{2\pi(\mathrm{DOY} - 85)}{365.2425}\right), \\
g_1(\phi, \mathrm{DOY}) &= g_1\big(0.86 + 0.34\sin^2\phi\big)f_{\mathrm{seas}}(\phi,\mathrm{DOY})\left(\frac{g_3}{g_3(\phi)}\right)^{g_2 + 1}, \\
\chi_{\mathrm{O_3}}(\phi, p, \mathrm{DOY}) &= 10^{-6}\,g_1(\phi,\mathrm{DOY})\,p_{\mathrm{hPa}}^{g_2}\exp\!\left(-\frac{p_{\mathrm{hPa}}}{g_3(\phi)}\right)
\end{aligned} \tag{10.1}
$$

`o3_mode = "climatology"` では、連続循環月指数 $m_{\mathrm{float}}$ に基づき月別帯状平均場 $\chi_{\mathrm{O_3}}^{\mathrm{clim}}(m, \phi, \ln p_{\mathrm{hPa}})$ を $(\phi, \ln p_{\mathrm{hPa}})$ で双線形補間し、気候値上端気圧 $p_{\mathrm{top}}$ 以高はべき乗外挿する（外部ファイル不在時は `"latitude_seasonal"` へフォールバックする）：

$$
m_{\mathrm{float}} = \left(\frac{\mathrm{DOY} - 15.2}{365.2425}\right)\cdot 12 \pmod{12}, \qquad \chi_{\mathrm{O_3}}(p) = \chi_{\mathrm{O_3}}(p_{\mathrm{top}})\left(\frac{p_{\mathrm{hPa}}}{p_{\mathrm{top}}}\right)^{g_2} \quad (p_{\mathrm{hPa}} < p_{\mathrm{top}}) \tag{10.1a}
$$

`o3_mode = "prognostic"`（融合 GPU カーネル `ozone_chem_col`）では、3D オゾン混合比 $\chi_{\mathrm{O_3}}$ を SCVT Zalesak FCT で保存移流し、奇酸素 Riccati 方程式で時間積分する。桁落ちのない正平衡根 $\chi_{\mathrm{eq}}$ と厳密指数緩和を用いることで、前進オイラー法による打切り誤差を排し任意の時間刻みで非負性と無条件安定性を保つ：

$$
\begin{aligned}
\frac{d\chi_{\mathrm{O_3}}}{dt} &= P - L_1\chi_{\mathrm{O_3}} - L_2\chi_{\mathrm{O_3}}^2, \qquad \chi_{\mathrm{eq}} = \frac{2P}{L_1 + \sqrt{L_1^2 + 4 P L_2}}, \\
\chi_{\mathrm{O_3}}^{n+1} &= \chi_{\mathrm{O_3}}^n + (\chi_{\mathrm{eq}} - \chi_{\mathrm{O_3}}^n)\Big[-\operatorname{expm1}\!\Big(-\big(L_1 + L_2(\chi_{\mathrm{O_3}}^n + \chi_{\mathrm{eq}})\big)\Delta t\Big)\Big]
\end{aligned} \tag{10.2}
$$

ここで総生成率 $P = P_{\mathrm{Chap}} + P_{\mathrm{trop}}$ および一次消滅率 $L_1 = L_{1,\mathrm{NOx}} + L_{1,\mathrm{HOx}} + L_{1,\mathrm{PSC}} + L_{1,\mathrm{trop}} + \delta_{k,0} k_{\mathrm{dep},0}$ は成層圏・対流圏・地表面過程を統合し、二次奇酸素消滅率は $L_2 = L_{2,\mathrm{Chap}}$ である。上空鉛直積算気柱密度 $N_{\mathrm{O_2}}^{\uparrow}, N_{\mathrm{O_3},k}^{\uparrow}\ [\mathrm{molec\ cm^{-2}}]$ を球殻空気質量因子 $\mathrm{AMF}$（$\mu_0$ は太陽天頂角余弦、$m_{\mathrm{air}} = 28.9647\times 10^{-3}/N_A\ \mathrm{kg\ molec^{-1}}$）で斜め光路長へ換算し、6 バンド光解離速度（Herzberg, Schumann–Runge, Hartley, Chappuis, UV-B）と JPL 評価 19 の Chapman 反応係数（Burkholder et al., 2019; Brasseur & Solomon, 2005）を算出する：

$$
\begin{aligned}
N_{\mathrm{O_2}}^{\uparrow} &= X_{\mathrm{O_2}}\frac{p}{m_{\mathrm{air}} g}\cdot 10^{-4}, \qquad N_{\mathrm{O_3},k}^{\uparrow} = N_{\mathrm{O_3,top}} + \sum_{m>k}\Delta N_{\mathrm{O_3},m} + \frac{1}{2}\Delta N_{\mathrm{O_3},k}, \\
\mathrm{AMF} &= \frac{35}{\sqrt{1224\mu_0^2 + 1}}, \qquad S_X = \mathrm{AMF}\cdot N_X^{\uparrow} \quad (X \in \{\mathrm{O_2, O_3}\}), \\
J_{\mathrm{O_2}} &= s_{\mathrm{UV}}\,\mathbf{1}_{\mu_0 > 10^{-4}}\Big[8.2\times 10^{-10} e^{-(6.2\times 10^{-24} S_{\mathrm{O_2}} + 9.0\times 10^{-19} S_{\mathrm{O_3}})} + 4.2\times 10^{-10} e^{-(2.5\times 10^{-22} S_{\mathrm{O_2}} + 4.5\times 10^{-19} S_{\mathrm{O_3}})}\Big], \\
J_{\mathrm{O_3}} &= \mathbf{1}_{\mu_0 > 10^{-4}}\Big[8.5\times 10^{-3} e^{-2.6\times 10^{-18} S_{\mathrm{O_3}}} + 4.5\times 10^{-4} e^{-1.0\times 10^{-20} S_{\mathrm{O_3}}}\Big], \\
J_{\mathrm{O(^1D)}} &= \mathbf{1}_{\mu_0 > 10^{-4}}\Big[3.0\times 10^{-4} e^{-1.8\times 10^{-18} S_{\mathrm{O_3}}} + 4.5\times 10^{-5} e^{-2.8\times 10^{-19} S_{\mathrm{O_3}}}\sqrt{\mu_0 + 10^{-6}}\Big], \\
k_2(T) &= 6.0\times 10^{-34}\left(\frac{300}{T}\right)^{2.4}, \qquad k_3(T) = 8.0\times 10^{-12} e^{-2060/T}, \\
\frac{[\mathrm{O}]}{[\mathrm{O}_3]} &= \frac{J_{\mathrm{O_3}}}{k_2 X_{\mathrm{O_2}} M^2}, \qquad P_{\mathrm{Chap}} = 2 J_{\mathrm{O_2}} X_{\mathrm{O_2}}, \qquad L_{2,\mathrm{Chap}} = 2 k_3 \frac{[\mathrm{O}]}{[\mathrm{O}_3]} M
\end{aligned} \tag{10.2e}
$$

ここで $s_{\mathrm{UV}}$ は太陽 UV 光解離倍率、$M = 10^{-6} p/(k_B T)\ [\mathrm{molec\ cm^{-3}}]$ は空気数密度、$X_{\mathrm{O_2}}$ は乾燥空気 $\mathrm{O}_2$ 体積混合比である。$k_3(T)$ が温度とともに急増するため、$\mathrm{CO}_2$ 増加に伴う成層圏寒冷化は奇酸素分配をオゾン増加方向へ移動させる。

成層圏触媒破壊サイクルは、全大気一酸化二窒素 $[\mathrm{N}_2\mathrm{O}]\ [\mathrm{ppmv}]$、予報水蒸気 $\chi_{\mathrm{H_2O}} = q_v(28.9647/18.015)$、および等価有効成層圏塩素 $\mathrm{eCl}\ [\mathrm{ppbv}]$（`o3_ecl_ppbv`、既定 `0.55`、または `ghg_mode` 有効時の動的 EESC）と成層圏重み $f_{\mathrm{strat}} = \sigma((130 - p_{\mathrm{hPa}})/25)$（$f_{\mathrm{trop}} = 1 - f_{\mathrm{strat}}$, $\sigma(x) = (1 + e^{-x})^{-1}$）の下で結合される。極域成層圏雲（PSC）不均一ハロゲン活性化は日照下の極域成層圏（$|\phi_{\mathrm{deg}}| > 48^\circ$, $8 \le p_{\mathrm{hPa}} \le 90$）が $T_{\mathrm{PSC}} = 195.0\ \mathrm{K}$ 未満に冷却した際に自律起動する（Cariolle & Teyssèdre, 2007）：

$$
\begin{aligned}
\chi_{\mathrm{NO_y}} &= 10.2\times 10^{-9}\frac{[\mathrm{N_2O}]}{0.273}\exp\!\left[-\left(\frac{\ln(\max(p_{\mathrm{hPa}},0.3)/6.0)}{1.65}\right)^2\right] f_{\mathrm{strat}}, \\
f_{\mathrm{NO_2}} &= 0.55\operatorname{clamp}\!\left(\frac{k_{\mathrm{NO+O_3}}\chi_{\mathrm{O_3}} M}{k_{\mathrm{NO+O_3}}\chi_{\mathrm{O_3}} M + J_{\mathrm{NO_2}} + 10^{-12}},\ 0.08,\ 0.65\right), \qquad L_{1,\mathrm{NOx}} = 2 k_{\mathrm{NO_2+O}}(f_{\mathrm{NO_2}}\chi_{\mathrm{NO_y}} M)\frac{[\mathrm{O}]}{[\mathrm{O}_3]}, \\
\chi_{\mathrm{HO_2}} &= 2.5\times 10^{-10}\sqrt{\frac{\max(\chi_{\mathrm{H_2O}}, 4.5\times 10^{-6})}{5\times 10^{-6}}\frac{J_{\mathrm{O(^1D),HT}}}{10^{-4}}}\,f_{\mathrm{strat}}, \qquad L_{1,\mathrm{HOx}} = \left(2 k_{\mathrm{HO_2+O}}\frac{[\mathrm{O}]}{[\mathrm{O}_3]} + 2 k_{\mathrm{HO_2+O_3}}\right)\chi_{\mathrm{HO_2}} M, \\
L_{1,\mathrm{PSC}} &= \frac{1}{12\,T_{\mathrm{day}}}\left(\frac{\mathrm{eCl}}{3.5}\right)^2 \mathbf{1}_{\mu_0 > 10^{-4}}\,\sigma\!\left(\frac{90 - p_{\mathrm{hPa}}}{10}\right)\sigma\!\left(\frac{p_{\mathrm{hPa}} - 8}{3}\right)\sigma\!\left(\frac{T_{\mathrm{PSC}} - T}{2}\right)\sigma\!\left(\frac{|\phi_{\mathrm{deg}}| - 48}{4}\right)
\end{aligned} \tag{10.2f}
$$

ここで反応速度定数は $k_{\mathrm{NO+O_3}} = 3.0\times 10^{-12}e^{-1500/T}$, $J_{\mathrm{NO_2}} = \mathbf{1}_{\mu_0 > 10^{-4}}\,8.5\times 10^{-3}e^{-0.06\,\mathrm{AMF}}$, $k_{\mathrm{NO_2+O}} = 5.1\times 10^{-12}e^{210/T}$, $k_{\mathrm{HO_2+O}} = 3.0\times 10^{-11}e^{200/T}$, $k_{\mathrm{HO_2+O_3}} = 1.1\times 10^{-14}e^{-490/T}\ [\mathrm{cm^3\ s^{-1}}]$ である。

対流圏におけるオゾン生成は、清浄メタン酸化背景項（$P_{\mathrm{bg}} = 1.85\times 10^{-14}\ \mathrm{mol\ mol^{-1}\ s^{-1}}$）、対流圏雷 $\mathrm{NO}_x$ 注入（$F_{\mathrm{LNOx}}\ [\mathrm{kg\ N\ m^{-2}\ s^{-1}}]$、生成効率 $10.0\ \mathrm{mol\ O_3\ (mol\ N)^{-1}}$、中対流圏アンビル鉛直分布 $w_{\mathrm{LNOx}} = \exp[-((p_{\mathrm{hPa}}-350)/180)^2] f_{\mathrm{trop}}$）、および山火事・生物起源 VOC 前駆体プルーム（$F_{\mathrm{fire,C}} + 0.5\,F_{\mathrm{SOA}}\ [\mathrm{kg\ C\ m^{-2}\ s^{-1}}]$、生成効率 $0.04\ \mathrm{mol\ O_3\ (mol\ C)^{-1}}$、下層対流圏分布 $w_{\mathrm{fire}} = \sigma((p_{\mathrm{hPa}}-650)/80) f_{\mathrm{trop}}$）の和で表される。対流圏消滅は $\mathrm{O}(^1\mathrm{D})+\mathrm{H}_2\mathrm{O}$ 湿潤反応と Arrhenius 依存の $\mathrm{HO}_2 + \mathrm{O}_3$ 反応（$k_{\mathrm{HO_2,trop}} = 2.2\times 10^{-7}\ \mathrm{s^{-1}}$）を結合し、最下層 $k=0$ の Wesely (1989) 乾性沈着（海洋・海氷上 $v_{d,\mathrm{ocean}} = 0.0005\ \mathrm{m\ s^{-1}}$）および最下 6 層の対保存陰的乱流混合（$h_{\mathrm{PBL}} = 1500\ \mathrm{m}$）と連動する：

$$
\begin{aligned}
P_{\mathrm{trop}} &= f_{\mathrm{trop}}\,P_{\mathrm{bg}}\sqrt{\frac{[\mathrm{CH}_4]}{0.808}}\,\mu_0 + 10.0\,\frac{(F_{\mathrm{LNOx}}/0.014007)\,\hat{w}_{\mathrm{LNOx}}}{\Delta m / 0.0289647}(0.25 + 0.75\,\mathbf{1}_{\mu_0 > 10^{-4}}) \\
&\quad + 0.04\,\frac{((F_{\mathrm{fire,C}} + 0.5\,F_{\mathrm{SOA}})/0.012011)\,\hat{w}_{\mathrm{fire}}}{\Delta m / 0.0289647}\mathbf{1}_{\mu_0 > 10^{-4}}, \\
L_{1,\mathrm{trop}} &= f_{\mathrm{trop}}\left[J_{\mathrm{O(^1D)}}\frac{7\chi_{\mathrm{H_2O}}}{1 + 7\chi_{\mathrm{H_2O}}} + k_{\mathrm{HO_2,trop}}\exp\!\left(-600\left(\frac{1}{T} - \frac{1}{298.15}\right)\right)(0.3 + 0.7\mu_0)\right], \\
f_{\mathrm{veg}} &= 1 - e^{-0.5\,\mathrm{LAI}}, \qquad v_{d,\mathrm{land}} = f_{\mathrm{snow}}\cdot 0.0008 + (1-f_{\mathrm{snow}})\big[(1-f_{\mathrm{veg}})\cdot 0.0008 + f_{\mathrm{veg}}(0.0018 + 0.0042\,\mu_0)\big], \\
k_{\mathrm{dep},0} &= \frac{v_{d,\mathrm{sfc}}}{\max(\Delta z_0, 10)}, \qquad K_z(z) = \begin{cases} 12\left(\dfrac{z}{1500}\right)\left(1 - \dfrac{z}{1500}\right)^2 + 2.0, & z < 1500\ \mathrm{m}, \\ 0.5, & z \ge 1500\ \mathrm{m} \end{cases}
\end{aligned} \tag{10.2g}
$$

ここで $\hat{w}_k = w_k\Delta m_k / \sum_m w_m\Delta m_m$ は層乾燥空気質量 $\Delta m_k = \rho_{d,k}\Delta z_k$ で正規化した鉛直注入重みである。

主光化学・PBL 混合ステップに続き、火山硫酸塩表面積密度 $\mathrm{SAD}\ [\mathrm{\mu m^2\ cm^{-3}}]$ による低温成層圏不均一ハロゲン破壊（Solomon et al., 1996）、予報超過窒素酸化物 $\chi_{\mathrm{NOx}}^{\mathrm{ex}} = \max(\chi_{\mathrm{NOx}} - \chi_{\mathrm{NOx,bg}}, 0)$ による昼間触媒破壊と夜間 $\mathrm{NO}+\mathrm{O}_3$ 滴定破壊、および上部中間圏（$72\text{–}90\ \mathrm{km}$, 緩和時定数 $\tau_{\mathrm{meso}} = 1200\ \mathrm{s}$［昼］/ $2400\ \mathrm{s}$［夜］）の二次オゾン極大緩和を指数緩和で適用する（`ozone_pert_col`）：

$$
\begin{aligned}
k_{\mathrm{volc}} &= \frac{1}{60\,T_{\mathrm{day}}}\left(\frac{\mathrm{eCl}}{3.5}\right)^2\operatorname{clamp}\!\left(\frac{\mathrm{SAD}}{20},\ 0,\ 6\right)\mathbf{1}_{\mu_0 > 10^{-4}}\,\sigma\!\left(\frac{180-p_{\mathrm{hPa}}}{20}\right)\sigma\!\left(\frac{p_{\mathrm{hPa}}-8}{3}\right)\sigma\!\left(\frac{215-T}{6}\right), \\
L_{\mathrm{NOx,cat}} &= f_{\mathrm{strat}}\left[2 k_{\mathrm{NO_2+O}}(0.45\,\chi_{\mathrm{NOx}}^{\mathrm{ex}} M)\left(\frac{[\mathrm{O}]}{[\mathrm{O}_3]}\right)_{\mathrm{eff}} + 3.0\times 10^{-12} e^{-1500/T}(1-\mathbf{1}_{\mu_0 > 10^{-4}})\sigma\!\left(\frac{0.6 - p_{\mathrm{hPa}}}{0.2}\right)\chi_{\mathrm{NOx}}^{\mathrm{ex}} M\right], \\
\chi_{\mathrm{O_3,meso}}^{\mathrm{tgt}} &= \frac{X_{\mathrm{O_2}}}{0.20946}\left[0.25\times 10^{-6}\,\mathbf{1}_{\mu_0 > 10^{-4}} + \frac{3.5\times 10^{-6}(1-\mathbf{1}_{\mu_0 > 10^{-4}})}{1 + \operatorname{clamp}(\chi_{\mathrm{NOx}}\cdot 10^9/25,\ 0,\ 4)}\right], \quad w_{\mathrm{sec}} = \sigma\!\left(\frac{z_{\mathrm{km}}-72}{3}\right)\sigma\!\left(\frac{90-z_{\mathrm{km}}}{3}\right)
\end{aligned} \tag{10.2h}
$$

ここで $\chi_{\mathrm{O_3}}$ は係数 $-\operatorname{expm1}(-w_{\mathrm{sec}}\Delta t / \tau_{\mathrm{meso}})$ で $\chi_{\mathrm{O_3,meso}}^{\mathrm{tgt}}$ へ緩和する。

`enable_strat_ch4_h2o = true` 時、熱帯圏界面コールドポイント上方の成層圏（$p < 65\ \mathrm{hPa}$）に限定された昼間日射重み $f_{\mathrm{sun}}(\mu_0) = \operatorname{clamp}(2\mu_0, 0, 1)$ 付きの生成専用（$\max(q_{v,\mathrm{eq}}^{\mathrm{strat}} - q_v, 0)$ として成層圏水蒸気テープレコーダ振幅を保存）メタン酸化（$\mathrm{CH}_4 + 2\,\mathrm{O}_2 \to \mathrm{CO}_2 + 2\,\mathrm{H}_2\mathrm{O}$、$\tau_{\mathrm{ox}} = 180\ \mathrm{d}$、有効収率 $1.6$）および上部中間圏 Lyman-$\alpha$ $\mathrm{H}_2\mathrm{O}$ 光解離（$p < 20\ \mathrm{Pa}$、$\tau_{\mathrm{phot}} = 30\ \mathrm{d}$；Brasseur & Solomon, 2005; Remsberg et al., 2018）を親大気および埋め込み CRM の $q_v, q_n$ へ適用し、等温定 $\rho_d$ の仮温位スケーリング（$M_v/M_d = 18.01528/28.9647$）で閉じる：

$$
\begin{aligned}
q_{v,\mathrm{eq}}^{\mathrm{strat}} &= \frac{M_v}{M_d}\!\left[3.5\times 10^{-6} + 1.6\,\chi_{\mathrm{CH_4}}\!\left(1 - \operatorname{clamp}\!\left(\frac{p}{7000\ \mathrm{Pa}},\ 0,\ 1\right)^{0.70}\right)\right], \qquad q_{v,\mathrm{eq}}^{\mathrm{meso}} = \frac{M_v}{M_d}\cdot 10^{-6}, \\
w_{\mathrm{strat}} &= \sigma\!\left(\frac{6000 - p}{1000}\right)f_{\mathrm{sun}}, \qquad w_{\mathrm{meso}} = \sigma\!\left(\frac{20 - p}{5}\right)f_{\mathrm{sun}}, \\
\Delta q_v^{\mathrm{strat}} &= \big[-\operatorname{expm1}(-w_{\mathrm{strat}}\Delta t / \tau_{\mathrm{ox}})\big]\max(q_{v,\mathrm{eq}}^{\mathrm{strat}} - q_v^n, 0), \\
\Delta q_v^{\mathrm{meso}} &= \big[-\operatorname{expm1}(-w_{\mathrm{meso}}\Delta t / \tau_{\mathrm{phot}})\big]\big(q_{v,\mathrm{eq}}^{\mathrm{meso}} - (q_v^n + \Delta q_v^{\mathrm{strat}})\big), \\
\theta_m^{n+1} &= \theta_m^n\,\exp\!\left(\frac{1}{\gamma_d}\ln\!\frac{1 + (R_v/R_d)\,q_v^{n+1}}{1 + (R_v/R_d)\,q_v^n}\right)
\end{aligned} \tag{10.2i}
$$

#### 10.2.1 ハイトップ中間圏・非 LTE 放射・予報 $\mathrm{NO}_x \leftrightarrow \mathrm{O}_3$ 双方向結合・夜光雲 (`src/aoba/mesosphere.py`)

`z_top >= 68 km`（ハイトップ設定既定値 `z_top = 90 km`, $N_z = 64$ で高度 $50\text{–}90\ \mathrm{km}$ に 10 層の中間圏を解像）のとき、非地形性重力波抵抗（第 8.5 節）と協調して夏極上昇・冬極下降の中間圏残差循環、低温夏極中間圏界面（$T < 150\ \mathrm{K}$）、および TLE–$\mathrm{NO}_x$–$\mathrm{O}_3$ 双方向結合を地理マップなしで再現する 4 つの物理過程が起動する。

高度約 $57\ \mathrm{km}$（$p < 0.35\ \mathrm{hPa}$）以高では $\mathrm{CO}_2$ $15\ \mathrm{\mu m}$ 帯の局所熱力学平衡（LTE）が破綻する。対数気圧重み $w_{\mathrm{nLTE}}$（$40\ \mathrm{km}$ 以下では $10^{-4}$ 未満）により、LTE 放射加熱率へ Fomichev et al. (1998) の非 LTE $\mathrm{CO}_2$ $15\ \mathrm{\mu m}$ 冷却（中性分子および原子状酸素 $\mathrm{O}(^3\mathrm{P})$ との衝突緩和と Einstein 係数 $A_{15} = 1.35\ \mathrm{s^{-1}}$ の競合）および Strobel (1978)・Mlynczak & Solomon (1993) の UV・化学発熱再結合加熱を滑らかに接続する：

$$
\begin{aligned}
w_{\mathrm{nLTE}} &= \sigma\!\left(\frac{-0.32 - \log_{10} p_{\mathrm{hPa}}}{0.20}\right)\sigma\!\left(\frac{2.5 - p_{\mathrm{hPa}}}{0.35}\right), \qquad \Lambda_{\mathrm{nLTE}} = \frac{k_{\mathrm{CO_2\text{-}M}} M + k_{\mathrm{CO_2\text{-}O}} \chi_{\mathrm{O}} M}{k_{\mathrm{CO_2\text{-}M}} M + k_{\mathrm{CO_2\text{-}O}} \chi_{\mathrm{O}} M + A_{15}\phi_{\mathrm{esc}}}, \\
Q_{\mathrm{rad,eff}} &= (1 - w_{\mathrm{nLTE}})\,Q_{\mathrm{rad,LTE}} + w_{\mathrm{nLTE}}\,\operatorname{clamp}\!\big(Q_{\mathrm{CO_2,nLTE}} + Q_{\mathrm{UV,O_3}} + Q_{\mathrm{UV,O_2}},\ -6\times 10^{-4},\ +6\times 10^{-4}\big)
\end{aligned} \tag{10.2a}
$$

ここで原子状酸素混合比 $\chi_{\mathrm{O}}$ は $70\ \mathrm{km}$ 以高で急増し、$k_{\mathrm{CO_2\text{-}O}} = 3.0\times 10^{-12}\ \mathrm{cm^3\ s^{-1}}$（$k_{\mathrm{CO_2\text{-}M}} = 2.5\times 10^{-15}\ \mathrm{cm^3\ s^{-1}}$）を通じて衝突励起を強める。非 LTE $\mathrm{CO}_2$ 冷却（$Q_{\mathrm{CO_2,0}} = 4.2\times 10^{-3}\ \mathrm{K\ s^{-1}}$、振動温度 $T_{\mathrm{vib}} = 960\ \mathrm{K}$、成層圏界面上向き交換項 $0.62\,e^{-960/230}$）は、昼間奇酸素光解離による $\chi_{\mathrm{O_3,day}}$ 減少、Mlynczak & Solomon (1993) 化学加熱効率 $\varepsilon_{\mathrm{chem}}(p)$、$\mathrm{O}_3$ Hartley–Huggins 帯 UV 加熱（$Q_{\mathrm{UV,O_3,0}} = 1.3\times 10^{-4}\ \mathrm{K\ s^{-1}}$）、および $\mathrm{O}_2$ Schumann–Runge 帯 UV＋発熱 $\mathrm{O}+\mathrm{O}+\mathrm{M}$・$\mathrm{O}+\mathrm{O}_2+\mathrm{M}$ 再結合加熱（$68\text{–}90\ \mathrm{km}$ にわたり $Q_{\mathrm{UV,O_2,0}} = 8.5\times 10^{-5}\ \mathrm{K\ s^{-1}}$）と組み合わされる：

$$
\begin{aligned}
\chi_{\mathrm{O}} &= \min\!\Big(1.5\times 10^{-5}\,\operatorname{clamp}\!\left(\frac{0.03}{p_{\mathrm{hPa}}},\ 10^{-3},\ 100\right)^{1.65},\ 0.04\Big), \qquad \phi_{\mathrm{esc}} = \operatorname{clamp}\!\left(0.12 + 0.85\,\sigma\!\left(\frac{-1.30 - \log_{10} p_{\mathrm{hPa}}}{0.45}\right),\ 0.10,\ 0.98\right), \\
f_{\mathrm{CO_2}} &= \left(\frac{[\mathrm{CO}_2]}{284.3}\right)^{0.35 + 0.55\,\sigma((-1.10 - \log_{10} p_{\mathrm{hPa}})/0.40)}, \\
Q_{\mathrm{CO_2,nLTE}} &= -Q_{\mathrm{CO_2,0}}\,f_{\mathrm{CO_2}}\,\phi_{\mathrm{esc}}\,\Lambda_{\mathrm{nLTE}}\left[e^{-960/T} - 0.62\,e^{-960/230}\,\sigma\!\left(\frac{-1.05 - \log_{10} p_{\mathrm{hPa}}}{0.45}\right)\right], \\
\chi_{\mathrm{O_3,day}} &= \frac{\chi_{\mathrm{O_3}}}{1 + 8.5\times 10^{-3}/(k_2 X_{\mathrm{O_2}} M^2)}, \qquad \varepsilon_{\mathrm{chem}} = 0.68 + 0.32\,\sigma\!\left(\frac{\log_{10} p_{\mathrm{hPa}} + 1.40}{0.45}\right), \\
Q_{\mathrm{UV,O_3}} &= \mathbf{1}_{\mu_0 > 10^{-4}}\,s_{\mathrm{UV}}\,\varepsilon_{\mathrm{chem}}\,Q_{\mathrm{UV,O_3,0}}\,\frac{\chi_{\mathrm{O_3,day}}}{2\times 10^{-6}}\,e^{-2.4\times 10^{-18} S_{\mathrm{O_3,day}}}, \\
Q_{\mathrm{UV,O_2}} &= \mathbf{1}_{\mu_0 > 10^{-4}}\,s_{\mathrm{UV}}\cdot 0.65\,Q_{\mathrm{UV,O_2,0}}\,e^{-2.0\times 10^{-21} S_{\mathrm{O_2}}}\,\sigma\!\left(\frac{-1.15 - \log_{10} p_{\mathrm{hPa}}}{0.45}\right)
\end{aligned} \tag{10.2j}
$$

気柱エンタルピー変化に対応する大気上端短波・長波フラックス増分 $(\Delta F_{\mathrm{SW}}, \Delta F_{\mathrm{LW}})$ も整合的に評価される。

高度 $60\ \mathrm{km}$ 以高では、Sutherland 則の動粘性係数 $\nu_{\mathrm{mol}} = \mu(T)/\rho$ および Fourier 則の分子熱拡散係数 $\kappa_{\mathrm{mol}} = \nu_{\mathrm{mol}}/\mathrm{Pr}$（$\mathrm{Pr} = 0.71$; Banks & Kockarts, 1973）を、無条件安定かつ `float32` 保存性を満たす増分形式の陰的三重対角拡散により顕熱温度 $T$（$\Delta\theta_m = \Delta T\,\theta_m/T$ として温位へ変換し、等温成層中間圏での偽下向き熱輸送をゼロ化）、辺風速 `u_edge`、および A–C セル接線風速 `u_xyz` へ適用する：

$$
(\mathbf{I} + \mathbf{L}_{\mathrm{mol}})\,\Delta q = -\mathbf{L}_{\mathrm{mol}}\,q^n, \qquad \nu_{\mathrm{mol}} = \min\!\left(\frac{1.458\times 10^{-6}\,T^{3/2}}{\rho(T + 110.4)},\ 40\ \mathrm{m^2\ s^{-1}}\right)\sigma\!\left(\frac{z - 62\ \mathrm{km}}{4\ \mathrm{km}}\right) \tag{10.2b}
$$

各ボロノイセル $c$ の隣接辺 $e \in E(c)$ で分子粘性により散逸した運動エネルギーは保存的に顕熱加熱へ変換され、運動エネルギーとエンタルピーの和を保存する（`meso_mol_diff_xyz_col`）：

$$
\Delta\mathrm{KE}_{\mathrm{cell},c} = \sum_{e \in E(c)} \frac{1}{4}\frac{A_e}{A_c}\Delta m_e\big(u_{e,\mathrm{old}}^2 - u_{e,\mathrm{new}}^2\big), \qquad \Delta T_{\mathrm{KE},c} = \frac{\Delta\mathrm{KE}_{\mathrm{cell},c}}{\Delta m_c c_{pd}} \tag{10.2k}
$$

`enable_red_sprites = true` または `z_top >= 68 km` のとき、予報 3D 反応性窒素トレーサ $\chi_{\mathrm{NOx}}$（`q_nox`）をバッチ SCVT Zalesak FCT（`fct_advect_scvt_batch`）で移流し、厳密指数積分したのち背景超過分をオゾン触媒破壊（式 10.2h）へ結合する：

$$
\chi_{\mathrm{NOx}}^{n+1} = \chi_{\mathrm{NOx}}^n + \left(\frac{P_{\mathrm{NOx}}}{L_{\mathrm{NOx}}} - \chi_{\mathrm{NOx}}^n\right)\big[-\operatorname{expm1}(-L_{\mathrm{NOx}}\Delta t)\big], \qquad \chi_{\mathrm{O_3}} \leftarrow \chi_{\mathrm{O_3}}\exp\!\big(-L_{\mathrm{NOx,cat}}(\chi_{\mathrm{NOx}}^{\mathrm{excess}})\,\Delta t\big) \tag{10.2c}
$$

生成項 $P_{\mathrm{NOx}}$ および消滅率 $L_{\mathrm{NOx}}$ は、成層圏 $\mathrm{N}_2\mathrm{O}$ 起因の背景緩和（$52\ \mathrm{km}$ 未満で時定数 $20\ \mathrm{d}$）、5 種類の高高度発光現象（TLE）放電クラス（`red_sprites.py`: スプライト 1 回あたり $5\times 10^{22}$ 分子、巨大ジェット 1 回あたり $5\times 10^{23}$ 分子をストリーマ停止–開始高度 $[z_{\mathrm{stop}}, z_{\mathrm{init}}]$ に配分）、対流圏雷 $\mathrm{LNO}_x$（$200\text{–}700\ \mathrm{hPa}$）、および双極子極冠高エネルギー粒子降下（$74\ \mathrm{km}$ 以高で $\dot{N}_{\mathrm{EPP},0} = 1.2\times 10^{12}\ \mathrm{molec\ m^{-2}\ s^{-1}}$）と、日照中間圏 $\mathrm{NO}$ 光解離（$J_{\mathrm{NO,max}} = 4.5\times 10^{-6}\ \mathrm{s^{-1}}$；極夜では消滅せず極夜渦下降流で輸送される）および対流圏湿性洗浄の収支で与えられる：

$$
\begin{aligned}
k_{\mathrm{strat,rel}} &= \frac{1}{20\,T_{\mathrm{day}}} f_{\mathrm{strat}}\!\left(1 - \sigma\!\left(\frac{z_{\mathrm{km}} - 52}{5}\right)\right), \\
P_{\mathrm{NOx}} &= k_{\mathrm{strat,rel}}\chi_{\mathrm{NOx,bg}} + \frac{\dot{N}_{\mathrm{sprite}}}{N_A}\frac{\hat{w}_{\mathrm{sp}}}{\Delta n_{\mathrm{air}}} + \frac{F_{\mathrm{LNOx}}}{0.014007}\frac{\hat{w}_{\mathrm{LNOx}}}{\Delta n_{\mathrm{air}}} + \frac{1.2\times 10^{12}}{N_A}s_{\mathrm{UV}}(0.05 + 0.95\sin^4\phi)\frac{\hat{w}_{\mathrm{EPP}}}{\Delta n_{\mathrm{air}}}, \\
w_{\mathrm{sp}} &= \sigma\!\left(\frac{z_{\mathrm{km}}-z_{\mathrm{lo}}}{2.5}\right)\sigma\!\left(\frac{z_{\mathrm{hi}}-z_{\mathrm{km}}}{2.5}\right), \qquad w_{\mathrm{EPP}} = \sigma\!\left(\frac{z_{\mathrm{km}}-74}{3}\right), \\
L_{\mathrm{NOx}} &= k_{\mathrm{strat,rel}} + J_{\mathrm{NO,\max}}\mathbf{1}_{\mu_0 > 10^{-4}}\sqrt{\mu_0 + 10^{-6}}\,\sigma\!\left(\frac{z_{\mathrm{km}}-60}{5}\right) + f_{\mathrm{trop}}\!\left[\frac{1}{2.5\,T_{\mathrm{day}}} + 2.5\times 10^{-4}\operatorname{clamp}(10^3 P_{\mathrm{sfc}}, 0, 5)\right]
\end{aligned} \tag{10.2l}
$$

ここで $\Delta n_{\mathrm{air}} = \rho_d\Delta z / 0.0289647\ [\mathrm{mol\ air\ m^{-2}}]$、$\hat{w}$ は気柱モル質量正規化重みである。

上部中間圏（$72\text{–}92\ \mathrm{km}$）では、解像された水蒸気と気温から Murphy & Koop (2005, Eq. 7) の六方晶氷過飽和度 $S_{\mathrm{ice}} = e_{\mathrm{H_2O}} / e_{\mathrm{sat,ice}}(T)$ により極域中間圏雲／夜光雲（NLC / PMC）の雲量 $f_{\mathrm{NLC}}$ および最大氷水含有量 $\mathrm{IWC}_{\mathrm{NLC}}\ [\mathrm{mg\ m^{-3}}]$ を診断する：

$$
\begin{aligned}
S_{\mathrm{ice}} &= \frac{\chi_{\mathrm{H_2O}}\,p}{\exp\!\left(9.550426 - \frac{5723.265}{T} + 3.53068\ln T - 0.00728332\,T\right)}, \\
f_{\mathrm{NLC}} &= \mathbf{1}_{S_{\mathrm{ice,max}} > 1}\,\sigma\!\left(\frac{S_{\mathrm{ice,max}} - 1.15}{0.25}\right), \qquad \mathrm{IWC}_{\mathrm{NLC}} = \max_{72 \le z_{\mathrm{km}} \le 92}\!\left[10^6 \rho_d \frac{M_v}{M_d}\chi_{\mathrm{H_2O}}\max(1 - S_{\mathrm{ice}}^{-1},\ 0)\right]
\end{aligned} \tag{10.2d}
$$

### 10.3 地図不要の鉱物ダスト (`src/aoba/dust.py`)

外部ダスト発生源マップを用いず（$S \equiv 1$）、DEAD / CLM5 Ch. 31（Zender et al., 2003; Lawrence et al., 2020）の物理放出過程を各 MAML 陸面タイル上で評価する。飛散可能裸地率 $f_m$ は積雪率 $f_{\mathrm{snow}}$、枯死茎葉・リターを含む植生面積指数（$\mathrm{VAI} = \mathrm{LAI} + 0.35(1 - e^{-\mathrm{LAI}/0.35})$）、動的湿地・湖沼被覆率 $f_{\mathrm{water}}$、および表層凍結氷 $w_{\mathrm{ice},0}$ を除外する。Iversen & White (1982) の乾燥閾値摩擦速度 $u_{*,t,\mathrm{dry}}$ には、重量含水率 $w_g$ と粘土分率閾値 $w_t = 0.17\,f_{\mathrm{clay}} + 0.14\,f_{\mathrm{clay}}^2$（$f_{\mathrm{clay}} = 0.20$ で $w_t = 0.0396\ \mathrm{kg\ kg^{-1}}$、間隙率 $\phi_{\mathrm{por}}$）から定まる Fécan et al. (1999) の土壌水分阻害因子 $f_w$ および土性補正係数 $f_{u,\mathrm{tex}}$（`pedotransfer_mineral_properties`, `src/aoba/soil_texture.py`）を乗じる。乾燥対流境界層の突風効果は Deardorff 対流速度スケール $w_{*,\mathrm{CBL}} = (1200\,B_{\mathrm{sfc}}^+)^{1/3}$ により $u_{*,s} = \sqrt{u_*^2 + (0.14\,w_{*,\mathrm{CBL}})^2}$ として組み込まれる。Owen (1964) の跳躍強化摩擦速度、White (1979) 水平跳躍フラックス $Q_s$、Marticorena & Bergametti (1995) サンドブラスト効率 $\alpha = 0.04786\ \mathrm{m^{-1}}$、3 対数正規輸送質量比 $\sum M_{i,j} = 0.8712$、および全球調整係数 $T_{\mathrm{emis}}$（既定 `dust_emis_factor = 4.5e-6`）から鉛直ダスト放出フラックスを求める：

$$
\begin{aligned}
f_m &= \mathbf{1}_{\mathrm{land}}(1 - f_{\mathrm{snow}})\left(1 - \operatorname{clamp}\!\left(\frac{\mathrm{VAI}}{0.30},\ 0,\ 1\right)\right)(1 - f_{\mathrm{water}})\frac{w_{\mathrm{liq},0}}{w_{\mathrm{liq},0} + w_{\mathrm{ice},0}}, \\
w_g &= \frac{1000(w_{\mathrm{liq},0} + 0.917\,w_{\mathrm{ice},0})}{(1 - \phi_{\mathrm{por}})\cdot 2700}, \qquad f_w = \begin{cases} 1, & w_g \le w_t, \\ \sqrt{1 + 1.21\big[100(w_g - w_t)\big]^{0.68}}, & w_g > w_t, \end{cases} \\
u_{*,t,\mathrm{dry}} &= \frac{0.22655}{\sqrt{\rho}}, \qquad u_{*,t} = u_{*,t,\mathrm{dry}}\,f_w, \qquad u_{*,s} = u_* + 0.003\big(\max(u_{10} - u_{10,t},\ 0)\big)^2, \\
Q_s &= 2.61\frac{\rho u_{*,s}^3}{g}\left(1 - \frac{u_{*,t}}{u_{*,s}}\right)\left(1 + \frac{u_{*,t}}{u_{*,s}}\right)^2, \qquad F_{\mathrm{dust}} = T_{\mathrm{emis}}\,f_m\,\alpha\,Q_s\sum M_{i,j}
\end{aligned} \tag{10.3}
$$

大気柱内では、CLM5 3 対数正規発生源分布（Table 31.1）に基づき全放出量 $F_{\mathrm{dust}}$ を独立に SCVT FCT 移流される微細モード $q_{\mathrm{dust,fine}}$（$0.1\text{–}2.5\ \mathrm{\mu m}$、放出比 $f_{\mathrm{fine}} = 0.208$）と粗大モード $q_{\mathrm{dust,coarse}}$（$2.5\text{–}10\ \mathrm{\mu m}$、放出比 $f_{\mathrm{coarse}} = 0.792$）へ分離する（表 10.2）。各モードは融合 GPU カーネル `dust_column_col` により最下層注入、$h_{\mathrm{PBL}}$ 以下の全界面にわたる乾燥突風境界層の陰的（三重対角）混合（高摩擦速度・無降水時に $h_{\mathrm{PBL}} = 1200(1 + g_{\mathrm{dry}})$ が $1.2\ \mathrm{km}$ から $2.4\ \mathrm{km}$ へ深化）、トップダウン陰的重力沈降および地表面乾性沈着、ならびに対流圏（$z < 14\ \mathrm{km}$）限定指数湿性洗浄で積分される：

$$
\begin{aligned}
F_{\mathrm{dust,fine}} &= f_{\mathrm{fine}}\,F_{\mathrm{dust}}, \qquad F_{\mathrm{dust,coarse}} = f_{\mathrm{coarse}}\,F_{\mathrm{dust}}, \\
q_{\mathrm{dust}} &= q_{\mathrm{dust,fine}} + q_{\mathrm{dust,coarse}}, \qquad \mathrm{AOD}_{\mathrm{dust}} = \sum_k \rho_{d,k}\Delta z_k \left(1100\,q_{\mathrm{dust,fine},k} + 450\,q_{\mathrm{dust,coarse},k}\right), \\
g_{\mathrm{dry}} &= \operatorname{clamp}\!\left(\frac{u_* - 0.20}{0.35},\ 0,\ 1\right)\big(1 - \operatorname{clamp}(10^5 P_{\mathrm{sfc}}, 0, 1)\big), \\
h_{\mathrm{PBL}} &= 1200(1 + g_{\mathrm{dry}}), \qquad K_z(z) = 0.4\,u_* z\left(1 - \frac{z}{h_{\mathrm{PBL}}}\right)^2 (1 + 1.5\,g_{\mathrm{dry}}) \quad (z < h_{\mathrm{PBL}})
\end{aligned} \tag{10.3a}
$$

乱流混合は、鉛直拡散の後退オイラー 1 ステップを $h_{\mathrm{PBL}}$ 以下の全界面にわたる三重対角系として解く（`mix_column_implicit_`）。混合の深さは層数ではなく $h_{\mathrm{PBL}}$ で決まる：

$$
\begin{aligned}
\Delta m_k\big(q_k^{n+1} - q_k^{*}\big) &= E_{k+1/2}\big(q_{k+1}^{n+1} - q_k^{n+1}\big) - E_{k-1/2}\big(q_k^{n+1} - q_{k-1}^{n+1}\big), \\
E_{k+1/2} &= \begin{cases} \dfrac{\Delta t\,\rho_{d,k+1/2}\,K_z(z_{k+1/2})}{\max(z_{k+1} - z_k,\ 10\ \mathrm{m})}, & z_{k+1/2} < h_{\mathrm{PBL}}, \\ 0, & z_{k+1/2} \ge h_{\mathrm{PBL}} \end{cases}
\end{aligned} \tag{10.3b}
$$

ここで $q_k^{*}$ は放出を加えた後の混合比、$\Delta m_k = \rho_{d,k}\Delta z_k$ は層質量 $[\mathrm{kg\ m^{-2}}]$、$E_{k+1/2}$ は層 $k$ と $k+1$ の間の交換質量である。このステップは気柱質量を保存し、$q \ge 0$ を保つ。

| モード | 粒径範囲 | 放出比 | $v_{\mathrm{settle}}\ [\mathrm{m\ s^{-1}}]$ | $v_{\mathrm{dep}}\ [\mathrm{m\ s^{-1}}]$ | $\alpha_{\mathrm{wet}}\ [\mathrm{m^2\ kg^{-1}}]$ | $\mathrm{MEE}_{550}\ [\mathrm{m^2\ kg^{-1}}]$ |
| :--- | :---: | ---: | ---: | ---: | ---: | ---: |
| 微細モード ($q_{\mathrm{dust,fine}}$) | $0.1\text{–}2.5\ \mathrm{\mu m}$ | $0.208$ | $1.4\times 10^{-3}$ | $3.5\times 10^{-3}$ | $0.40$ | $1100$ |
| 粗大モード ($q_{\mathrm{dust,coarse}}$) | $2.5\text{–}10.0\ \mathrm{\mu m}$ | $0.792$ | $8.0\times 10^{-3}$ | $1.2\times 10^{-2}$ | $0.65$ | $450$ |

### 10.4 自然・人為起源エアロゾル・光学特性・反応性窒素沈着 (`src/aoba/aerosols.py`, `src/aoba/anthro_aerosols.py`)

4 種の 3D エアロゾルトレーサ（$q_{\mathrm{ss}}, q_{\mathrm{so4}}, q_{\mathrm{bc}}, q_{\mathrm{oc}}$）は SCVT FCT 移流および 4 種融合 GPU カーネル `natural_aerosol_4sp_col` で更新される。境界層混合は、次の拡散係数で式 (10.3b) を解く：

$$
K_z(z) = 0.4\,\max(u_*,\ 0.05)\,z\left(1 - \frac{z}{h_{\mathrm{PBL}}}\right)^2 \quad (z < h_{\mathrm{PBL}}), \qquad h_{\mathrm{PBL}} = 1200\ \mathrm{m} \tag{10.4g}
$$

海塩放出 $F_{\mathrm{ss}}$（Jaeglé et al., 2011; Gong, 2003）、海洋 DMS 由来の非海塩硫酸塩放出 $F_{\mathrm{SO_4}}$（Kloster et al., 2006; Wanninkhof, 2014; Quinn et al., 2017; FlexPFT 有効時は表層クロロフィル $\mathrm{Chl}_0$ から海水 $[\mathrm{DMS}]_w$ を診断し、粒子変換収率 $Y_{\mathrm{SO_4}} = 0.42$、有効風速 $U_{\mathrm{eff}} = \sqrt{u_{10}^2 + 1.2^2}$、$M_{\mathrm{SO_4}} = 0.09606\ \mathrm{kg\ mol^{-1}}$ を適用）、および森林 BVOC 由来の二次有機エアロゾル放出 $F_{\mathrm{SOA}}$（Guenther et al., 2012; Hallquist et al., 2009; OC プールへ合算）は次式で与えられる：

$$
\begin{aligned}
f_{\mathrm{SST}}(T_c) &= 0.3 + 0.1\,T_c - 0.0076\,T_c^2 + 0.00021\,T_c^3, \qquad F_{\mathrm{ss}} = f_{\mathrm{open}}\cdot 2.0\times 10^{-13}\,f_{\mathrm{SST}}(T_c)\,u_{10}^{3.41}, \\
[\mathrm{DMS}]_w &= \begin{cases} \operatorname{clamp}\!\big(1.2 + 2.8\ln(1 + \mathrm{Chl}_0) + 3.2\,e^{-((T_c - 2)/8)^2},\ 0.5,\ 12.0\big), & \text{FlexPFT 有効時}, \\ 2.0 + 1.5\,e^{-((T_c - 10)/12)^2} + 3.2\,e^{-((T_c - 2)/8)^2}, & \text{その他}, \end{cases} \\
\mathrm{Sc}_{\mathrm{DMS}} &= 2855.7 - 177.63\,T_c + 6.0438\,T_c^2 - 0.11645\,T_c^3 + 0.00094743\,T_c^4, \\
F_{\mathrm{SO_4}} &= f_{\mathrm{open}}\big(10^{-6}[\mathrm{DMS}]_w\big)\cdot 6.97\times 10^{-7}\,U_{\mathrm{eff}}^2\sqrt{\frac{660}{\max(\mathrm{Sc}_{\mathrm{DMS}}, 50)}}\,Y_{\mathrm{SO_4}} M_{\mathrm{SO_4}}, \\
F_{\mathrm{SOA}} &= \mathbf{1}_{\mathrm{land}}\cdot 1.2\times 10^{-10}\big(1 - e^{-0.5\mathrm{LAI}}\big)\,f_T^{\mathrm{MEGAN}}(T_c)\left(0.35 + 0.65\,\frac{\mathrm{PAR}}{\mathrm{PAR} + 120}\,\frac{\gamma_{\mathrm{CO}_2}(C_a)}{\gamma_{\mathrm{CO}_2}(284.3)}\right), \\
f_T^{\mathrm{MEGAN}}(T_c) &= \max\!\left(\frac{1}{f_{T,\mathrm{ref}}}\,\frac{C_{T2}\exp(C_{T1} x_T)}{C_{T2} - C_{T1}[1 - \exp(C_{T2} x_T)]},\ 0.18\,\sigma\!\left(\frac{T_c - 2}{4}\right)\right), \\
\gamma_{\mathrm{CO}_2}(C_a) &= I_{S,\max} - \frac{I_{S,\max}\,C_i^{h}}{C^{*h} + C_i^{h}}, \qquad C_i = 0.7\,\max(C_a, 10)
\end{aligned} \tag{10.4}
$$

ここで $x_T = (T_{\mathrm{opt}}^{-1} - T_c^{-1})/R^*$（$T_{\mathrm{opt}} = 312.5\ \mathrm{K}$、$C_{T1} = 95\ \mathrm{kJ\ mol^{-1}}$、$C_{T2} = 230\ \mathrm{kJ\ mol^{-1}}$、$303.15\ \mathrm{K}$ で $1$ に正規化；MEGAN2.1; Guenther et al., 2012, Eqs. 8–9）、$I_{S,\max} = 1.344$、$h = 1.4614$、$C^* = 585.0\ \mathrm{ppmv}$ は光依存イソプレン放出に対する $\mathrm{CO}_2$ 抑制係数（Guenther et al., 2012, Eqs. 12–13）を表し、産業革命前 $C_a = 284.3\ \mathrm{ppmv}$ で $1$ に正規化される（光非依存モノテルペン成分 $0.35$ は $\mathrm{CO}_2$ 非依存）。海塩 $f_{\mathrm{SST}}(T_c)$（Jaeglé et al., 2011, Eq. 4）は妥当範囲 $[-2, 30]\ ^\circ\mathrm{C}$ で評価する。一方、山火事 BC・OC は SPITFIRE から結合される。これら 4 種の沈着および光学パラメータを表 10.3 に示す。

| 種別 | $v_{\mathrm{settle}}\ [\mathrm{m\ s^{-1}}]$ | $v_{\mathrm{dry}}\ [\mathrm{m\ s^{-1}}]$ | $\alpha_{\mathrm{wet}}\ [\mathrm{m^2\ kg^{-1}}]$ | $\mathrm{MEE}_{550,\mathrm{dry}}\ [\mathrm{m^2\ kg^{-1}}]$ | $\gamma_{\mathrm{RH}}$ | $f_{\max}$ | $\omega_{\mathrm{SW,dry}}$ | $g_{\mathrm{SW,dry}}$ | $k_{\mathrm{abs,LW}}\ [\mathrm{m^2\ kg^{-1}}]$ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 海塩 (SS) | $4\times 10^{-3}$ | $5\times 10^{-3}$ | $0.42$ | $1350$ | $0.52$ | $4.2$ | $0.99$ | $0.76$ | $80$ |
| 硫酸塩 ($\mathrm{SO}_4$) | $2\times 10^{-5}$ | $4\times 10^{-4}$ | $0.21$ | $3800$ | $0.40$ | $3.2$ | $0.99$ | $0.70$ | $120$ |
| 黒色炭素 (BC) | $2\times 10^{-5}$ | $1.0\times 10^{-3}$ | $0.30$ | $10000$ | $0.00$ | $1.0$ | $0.25$ | $0.35$ | $75$ |
| 有機炭素 (OC/SOA) | $2\times 10^{-5}$ | $5.0\times 10^{-4}$ | $0.29$ | $3200$ | $0.20$ | $1.9$ | $0.92$ | $0.70$ | $180$ |

海塩・硫酸塩・有機炭素の短波消散光学的厚さには吸湿成長係数 $f_i(\mathrm{RH})$（Chin et al., 2002; Tang & Munkelwitz, 1994）を乗じ、乾燥吸収を保ったまま純散乱成分のみを増大させる。対流圏湿性洗浄は局所降水フラックス $P_{\mathrm{col}}(z)$ に鉛直洗浄プロファイル $\exp(-4 u_z^2)(1 - u_z)$（$u_z = \operatorname{clamp}(z / 14\ \mathrm{km}, 0, 1)$）を重み付けする。新規放出 BC は地表面人為排出（初期親水性割合 $0.15$）および地上・プルーム山火事排出（初期親水性割合 $0.20$）による質量希釈を受けた後、時定数 $\tau_{\mathrm{age}} = 1.5\ \mathrm{d}$ の指数エイジングにより親水化し、湿性洗浄係数は気柱質量平均親水性割合 $\bar{f}_{\mathrm{BC,phil}}$ でスケールされる：

$$
\begin{aligned}
f_i(\mathrm{RH}) &= \operatorname{clamp}\!\left(\big(1 - \operatorname{clamp}(\mathrm{RH},\ 0,\ 0.95)\big)^{-\gamma_i},\ 1.0,\ f_{\max,i}\right), \qquad \tau_{\mathrm{ext},i} = \rho_d\Delta z\,q_i\,\mathrm{MEE}_{550,\mathrm{dry},i}\,f_i(\mathrm{RH}), \\
f_{\mathrm{BC,dil},k} &= \frac{q_{\mathrm{BC},k}^n f_{\mathrm{BC,phil},k}^n + 0.20\,\Delta q_{\mathrm{BC,plume},k} + \delta_{k,0}\big(0.20\,\Delta q_{\mathrm{BC,fire,grd},0} + 0.15\,\Delta q_{\mathrm{BC,anthro},0}\big)}{q_{\mathrm{BC},k}^n + \Delta q_{\mathrm{BC,plume},k} + \delta_{k,0}\Delta q_{\mathrm{BC,grd},0}}, \\
f_{\mathrm{BC,phil},k}^{n+1} &= f_{\mathrm{BC,dil},k} + (1 - f_{\mathrm{BC,dil},k})\big[-\operatorname{expm1}(-\Delta t/\tau_{\mathrm{age}})\big], \\
\alpha_{\mathrm{wet,BC,eff}} &= \alpha_{\mathrm{wet,BC}}\big(0.35 + 1.30\,\operatorname{clamp}(\bar{f}_{\mathrm{BC,phil}}, 0, 1)\big), \qquad \bar{f}_{\mathrm{BC,phil}} = \frac{\sum_k \Delta m_k q_{\mathrm{BC},k} f_{\mathrm{BC,phil},k}}{\sum_k \Delta m_k q_{\mathrm{BC},k}}
\end{aligned} \tag{10.4a}
$$

`enable_aerosol_convective_transport = true` を有効にすると、層別レインアウトより先にこれら 4 種および第 5 トレーサの親水性 BC（$q_{\mathrm{BC,phil}} = q_{\mathrm{BC}} f_{\mathrm{BC,phil}}$）を水同位体と同一の OSSP 閉鎖式対流プルーム（上昇流および補償下降流、`WATER_FLUX_PLANES`；交換率が $90\%$ を超える層は自動サブステップ分割）によって輸送し、輸送後の $f_{\mathrm{BC,phil}}$ を更新する。対流輸送と `flux_iso` がともに有効なときは二重計上を防ぐため自由対流圏 CCN 持ち上げ（`use_ccn_loft`）を無効化する。上昇流内部では凝結水のうち降水化する割合 $\Delta q_{\mathrm{out},u}/\Delta q_{\mathrm{cond},u}$ に、氷相率 $f_{\mathrm{ice}}(T) = \operatorname{clamp}((273.15 - T)/35,\,0,\,1)$ に沿って連続的に補間した混相雲（WBF）捕捉率 $R_{u,i}(T_{\mathrm{up}})$（液相で海塩・硫酸塩 $0.99$、新規 BC $0.40$、段階的親水化 OC $0.40 + 0.59\,f_{\mathrm{OC,phil}}$［$f_{\mathrm{OC,phil}} = 0.50 + 0.50\,f_{\mathrm{BC,phil}}$］、氷相 $T \le -35\ {}^\circ\mathrm{C}$ で $0.10$；Stier et al., 2005）を乗じた分が降水へ移行する。さらに `enable_aerosol_rainout = true` では、プルーム輸送後に一括洗浄係数 $\alpha_{\mathrm{wet}}$ に代えて層別の雲内除去（レインアウト）および雲下除去（ウォッシュアウト）を解く。プルーム外の各層 $k$ における降水生成率 $Q_k\ [\mathrm{kg\ m^{-3}\ s^{-1}}]$、セレクタ `aerosols.rainout_l_cloud_mode = "prognostic" | "temperature"`（既定 `"prognostic"`：閉鎖式の予報凝結水 `q_cond` と雲量 `f_cld`［`WATER_FLUX_PLANES` 第 11 面］から下限 `rainout_l_min_kgm3 = 5.0e-4`・上限 `rainout_l_max_kgm3 = 2.0e-3` $\mathrm{kg\ m^{-3}}$・分母下限 `rainout_fcld_min = 0.05` で算出し、不在時または `"temperature"` 指定時は航空機観測曲線 $L_{\mathrm{fit}}(T_k)$ を使用）による雲内凝結水密度 $L_k$、最小変換率 `rainout_k_min_s = 1.0e-4` $\mathrm{s^{-1}}$、および層平均降水フラックス $P_k\ [\mathrm{kg\ m^{-2}\ s^{-1}}]$（Giorgi & Chameides, 1986; Jacob et al., 2000; Liu et al., 2001; Gultepe et al., 2002; Luo et al., 2019）を用いて、除去後の混合比は次式で与えられる：

$$
\begin{aligned}
L_k &= \begin{cases}
\operatorname{clamp}\!\left(\dfrac{\rho_{d,k}\,q_{\mathrm{cond},k}}{\max(f_{\mathrm{cld},k},\,f_{\mathrm{cld,min}})},\ L_{\min},\ L_{\max}\right), & \text{mode}=\text{"prognostic"},\ q_{\mathrm{cond},k} > 10^{-12},\ f_{\mathrm{cld},k} > 10^{-4}, \\
L_{\mathrm{fit}}(T_k) = 1.5\times 10^{-3}\ \mathrm{kg\ m^{-3}}\,\dfrac{0.1525 + 0.0058\,T_c + 5\times10^{-5}\,T_c^2}{0.1525}, & \text{それ以外},
\end{cases} \\
k_k &= k_{\min} + \frac{Q_k}{L_k}, \qquad f_k = \min\!\left(\frac{Q_k}{k_k L_k},\ f_{\mathrm{prec,cap},k}\right), \qquad f_{\mathrm{ice}}(T_k) = \operatorname{clamp}\!\left(\frac{273.15 - T_k}{35},\ 0,\ 1\right), \\
R_i(T_k) &= \big(1 - f_{\mathrm{ice}}(T_k)\big)\,R_{i,\mathrm{liq}} + f_{\mathrm{ice}}(T_k)\,R_{i,\mathrm{ice}}, \\
q_{i,k}^{n+1} &= q_{i,k}\Big[1 - R_i(T_k)\,f_k\big(1 - e^{-k_k\Delta t}\big)\Big]\,e^{-c_i(T_k)\,P_k\Delta t} + \frac{A_{i,k}}{\Delta m_k}\,\frac{E_k}{P_k^{\mathrm{in}} + F_{p,\mathrm{sed},k}^{\mathrm{susp}}}
\end{aligned} \tag{10.4h}
$$

ここで $T_c = \min(\max(T_k - 273.15\ \mathrm{K},\,-35),\,0)$、$k_{\min}$ は `rainout_k_min_s`、$L_{\min}, L_{\max}$ は `rainout_l_min_kgm3`, `rainout_l_max_kgm3`、$f_{\mathrm{cld,min}}$ は `rainout_fcld_min` であり、予報雲量が有効なときは降水面積率の上限を $f_{\mathrm{prec,cap},k} = f_{\mathrm{cld},k}$（`"temperature"` およびフォールバック時は $1$）とすることで晴天域の過剰洗浄を抑える。液相から氷相への捕捉率端点 $R_{i,\mathrm{liq}}/R_{i,\mathrm{ice}}$ は硫酸塩・親水化 BC/OC で $0.85/0.10$、海塩で $0.99/0.10$、新規疎水性 BC で $0.40/0.10$（Stier et al., 2005, Table 3）とし、OC は $f_{\mathrm{OC,phil}} = 0.50 + 0.50\,f_{\mathrm{BC,phil}}$ で段階的親水化を反映する。微粒子モードの重力沈降速度は硫酸塩・BC・OC とも $2\times10^{-5}\ \mathrm{m\ s^{-1}}$、OC の乾性沈着速度は $5\times10^{-4}\ \mathrm{m\ s^{-1}}$ とする。雲下捕捉係数 $c_i$ は雨・雪に対して $10^{-3}$ および $5\times10^{-3}\ \mathrm{m^2\ kg^{-1}}$（海塩の雨中除去のみ $10^{-1}\ \mathrm{m^2\ kg^{-1}}$；Croft et al., 2009, Table 1）とする。$P_k^{\mathrm{in}}$ は、ステップ内に地表へ届く降水のうち上の層から来る分に、$P_{\mathrm{fall},k}$ と融解した雲氷 $\Delta m_{\mathrm{melt},i,k}$（`dm_melt_i`、プレーン 14）を加えたものである。$P_k$ には、層を通って沈降する浮遊降水の分 $\tfrac12(F_{p,\mathrm{sed},k}^{\mathrm{susp}} + F_{p,\mathrm{sed},k+1}^{\mathrm{susp}})$（`m_sed_p`、プレーン 13、1 ステップあたり）も加える。捕捉されたエアロゾル量 $A_{i,k}$ はこれらすべての降水とともに落下し、再蒸発割合 $E_k/(P_k^{\mathrm{in}} + F_{p,\mathrm{sed},k}^{\mathrm{susp}})$ に応じて当該層へ再放出されるため、気柱質量収支は丸め誤差内で厳密に閉じる。浮遊降水が捕捉したエアロゾルはステップ間で保持せず、同じステップで沈着させる。プルーム降水からの再放出にも同じ割合を用いる。両オプションは既定で有効であり、OSSP 閉鎖式が動作する場合のみ適用され、モーダルスキーム（`enable_mam4_aerosols`）では使用しない。

`enable_radionuclide_tracers = true` を有効にすると、鉛直輸送および湿性除去を検証するための 2 種の受動トレーサ（土壌起源ガス $^{222}\mathrm{Rn}$ と、サブミクロンエアロゾルに付着して挙動する壊変生成物 $^{210}\mathrm{Pb}$；個数混合比 $n\ [\mathrm{atoms\ kg^{-1}}]$；Jacob et al., 1997）を解く：

$$
\begin{aligned}
\frac{\partial n_{\mathrm{Rn}}}{\partial t} &= \mathcal{T}(n_{\mathrm{Rn}}) + \frac{\delta_{k,0}\,F_{\mathrm{Rn}}}{\Delta m_0} - \lambda_{\mathrm{Rn}} n_{\mathrm{Rn}}, \qquad
\frac{\partial n_{\mathrm{Pb}}}{\partial t} = \mathcal{T}(n_{\mathrm{Pb}}) + \lambda_{\mathrm{Rn}} n_{\mathrm{Rn}} - \lambda_{\mathrm{Pb}} n_{\mathrm{Pb}} - \mathcal{D}_{\mathrm{SO_4}}(n_{\mathrm{Pb}})
\end{aligned} \tag{10.4i}
$$

ここで $\mathcal{T}$ はエアロゾルと共通の輸送演算子（SCVT FCT、式 (10.4g) の境界層混合、および有効時は対流プルーム輸送；捕捉率は $^{222}\mathrm{Rn}$ で $R_u = 0$、$^{210}\mathrm{Pb}$ で $R_u = 0.99$）、$\mathcal{D}_{\mathrm{SO_4}}$ は硫酸塩と同一の重力沈降・乾性沈着・湿性除去であり、半減期はそれぞれ $3.8235\ \mathrm{d}$ および $22.2\ \mathrm{yr}$ である。放出フラックス $F_{\mathrm{Rn}}$ は緯度 $60^\circ$ 以内の陸域で $10^4\ \mathrm{atoms\ m^{-2}\ s^{-1}}$、$60$–$70^\circ$ の陸域および $70^\circ$ 以内の開氷海洋で $50\ \mathrm{atoms\ m^{-2}\ s^{-1}}$、それより高緯度および氷床上では $0$ とし、$0\ {}^\circ\mathrm{C}$ 未満の凍結陸域では $1/3$ 倍に減衰させる。

`enable_so2_tracer = true`（既定 `false`）では、硫黄を $\mathrm{SO_2}$ として放出し、輸送中に硫酸塩へ変える（`src/aoba/so2_chemistry.py`）：

$$
\begin{aligned}
\frac{\partial q_{\mathrm{SO_2}}}{\partial t} &= \mathcal{T}(q_{\mathrm{SO_2}}) + \frac{\delta_{k,0}\,(E_{\mathrm{SO_2}} - \rho v_d q_{\mathrm{SO_2}})}{\Delta m_0} - \left(k_{\mathrm{OH}}[\mathrm{OH}] + f_c\,(k_{\mathrm{O_3}} + k_{\mathrm{H_2O_2}} x_{\mathrm{H_2O_2}})\right) q_{\mathrm{SO_2}} - \mathcal{W}, \\
\frac{\partial q_{\mathrm{SO_4}}}{\partial t} &= \cdots + \frac{M_{\mathrm{SO_4}}}{M_{\mathrm{SO_2}}}\left(k_{\mathrm{OH}}[\mathrm{OH}] + f_c\,(k_{\mathrm{O_3}} + k_{\mathrm{H_2O_2}} x_{\mathrm{H_2O_2}})\right) q_{\mathrm{SO_2}}, \qquad [\mathrm{OH}] = 4.35\times 10^{6}\,\mu_0\ \mathrm{cm^{-3}}
\end{aligned} \tag{10.4j}
$$

人為起源の排出は全量を用い、その 2.5% を硫酸塩として放出する（Stier et al., 2005）。硫酸塩を直接放出する場合に仮定している一律 35% の損失は、陽に計算する乾性沈着で置き換える。DMS 起源の硫黄は $\mathrm{SO_2}$ として入る。$k_{\mathrm{OH}}$ は Sun et al. (2022) に従い、$[\mathrm{OH}]$ は 200 hPa より上で 0、対流圏の全球平均が Lelieveld et al. (2016) の値になる。雲内の反応速度は、ヘンリー則、pH 4.5 における $\mathrm{S(IV)}$ の解離、および Jaruga and Pawlowska (2018) の表の定数を用い、層の雲域 $f_c$ の液水中で計算する（`enable_aerosol_rainout` が必要）。対流プルーム内の雲では反応させない。$x_{\mathrm{H_2O_2}}$ は輸送されるトレーサであり、雲内酸化で同じモル数だけ消費され、観測された鉛直分布（Hamryszczak et al., 2023）に $\mu_0$ を掛けた値へ光化学的な消失速度で戻る。$v_d$ は、水面、雪氷、土壌、植生について Zhang et al. (2003) の抵抗を組み合わせる。$\mathcal{W}$ は溶解した割合（約 3%）のプルームとレインアウトによる除去である。$\mathrm{SO_2}$ から失われる硫黄は、すべて沈着するか硫酸塩になる。`enable_aerosol_budget` を有効にすると、`monthly.zarr` に `emis_so2`、`drydep_so2`、`wetdep_so2`、`oxgas_so2`、`oxaq_so2` も出力される。

`enable_aerosol_budget = true` 時には、エアロゾル 4 種・ダスト・$^{210}\mathrm{Pb}$ の放出・乾性沈着・湿性沈着フラックスが毎ステップ積算され、月平均値（`emis_*`, `drydep_*`, `wetdep_*`）と気柱量（`load_*`）が `monthly.zarr` へ出力される。乾性沈着には最下層の陰的沈着フラックスを用い、湿性沈着には層別の気柱減少量残差に式 (10.4h) および対流プルーム除去量を加算する。

山火事起源の BC および OC は Byram 火災線強度 $I_B\ [\mathrm{kW\ m^{-1}}]$ に応じた浮力煙プルーム高度 $[0, z_{\mathrm{plume}}]$ へ一様に鉛直注入し（Freitas et al., 2007; Val Martin et al., 2012）、生物起源 SOA は最下層へ注入する：

$$
z_{\mathrm{plume}} = \begin{cases} 0, & I_B \le 10\ \mathrm{kW\ m^{-1}}, \\ \operatorname{clamp}\!\left(300 + 220\sqrt{I_B / 100},\ 300,\ 3500\right)\ \mathrm{m}, & I_B > 10\ \mathrm{kW\ m^{-1}} \end{cases} \tag{10.4b}
$$

多モード Abdul-Razzak & Ghan (2000) 雲凝結核（CCN）活性化は 5 つの吸湿モード（質量比 $0.6\%$ のフィルム液滴モード $r_{g,\mathrm{film}} = 95\ \mathrm{nm}, \sigma_g = 1.6, \rho_p = 2165\ \mathrm{kg\ m^{-3}}, \kappa = 1.10$ と $99.4\%$ の粗大ジェット液滴モード $r_{g,\mathrm{jet}} = 0.75\ \mathrm{\mu m}, \sigma_g = 2.0, \rho_p = 2165\ \mathrm{kg\ m^{-3}}, \kappa = 1.10$ に二峰性分割した海塩、蓄積モード硫酸塩 $r_g = 70\ \mathrm{nm}, \sigma_g = 1.8, \rho_p = 1770, \kappa = 0.65$、有機炭素 $r_g = 85\ \mathrm{nm}, \sigma_g = 1.8, \rho_p = 1400, \kappa = 0.10$（Petters & Kreidenweis, 2007; Liu et al., 2016）、親水化 BC $r_g = 40\ \mathrm{nm}, \sigma_g = 1.8, \rho_p = 1800, \kappa = 0.10$）および任意の鉱物ダスト（$r_g = 0.35\ \mathrm{\mu m}, \sigma_g = 2.0, \rho_p = 2650, \kappa = 0.03$）を連成して解く。同時に 3D 黒色炭素混合比から氷晶核強化因子 $f_{\mathrm{BC,INP}}(z)$（式 5.10）および気柱質量保存の BC 沈着フラックス $D_{\mathrm{BC}}$（SNICAR 積雪暗色化入力）を算出する：

$$
\begin{aligned}
S_{\max} &= \left[\sum_m S_{m,c}^{-2}\left(f_{1,m}\left(\frac{\zeta}{\eta_m}\right)^{3/2} + f_{2,m}\left(\frac{S_{m,c}^2}{\eta_m + 3\zeta}\right)^{3/4}\right)\right]^{-1/2}, \\
N_{\mathrm{CCN,raw}} &= \sum_m \frac{1}{2} N_m \operatorname{erfc}\!\left(\frac{\ln(S_{m,c}/S_{\max})}{\sqrt{2}\cdot \frac{3}{2}\ln\sigma_{g,m}}\right), \qquad f_{\mathrm{BC,INP}} = \operatorname{clamp}(s_{\mathrm{BC,INP}}\,q_{\mathrm{BC}},\ 0,\ 2)
\end{aligned} \tag{10.4e}
$$

ここで $S_{m,c}$ はモード臨界過飽和度、$N_m$ はモード数濃度、$(\zeta, \eta_m)$ は Abdul-Razzak & Ghan (2000) の水蒸気競合無次元パラメータである。親格子境界層（$z_{\mathrm{PBL}} = 1200\ \mathrm{m}$）以高における未解像 CRM 対流上昇流輸送を表すため、PBL 平均 CCN 濃度 $N_{\mathrm{CCN,PBL}}$ を輸送スケールハイト $H_{\mathrm{loft}} = 6500\ \mathrm{m}$ で自由対流圏へ持ち上げ、新粒子生成背景値 $N_{\mathrm{CCN,bg}} = 6.0\times 10^6\ \mathrm{m^{-3}}$（$6\ \mathrm{cm^{-3}}$）を加えて `two_moment` および `six_class_2m` 雲微物理（式 5.9）へ渡す：

$$
\begin{aligned}
N_{\mathrm{CCN,PBL}} &= \frac{\sum_{z_k \le 1200\ \mathrm{m}} N_{\mathrm{CCN,raw}}(z_k)}{\max\!\big(\sum_{z_k \le 1200\ \mathrm{m}} 1,\ 1\big)}, \\
N_{\mathrm{CCN,eff}}(z) &= \operatorname{clamp}\!\left(\max\!\Big(N_{\mathrm{CCN,raw}}(z),\ N_{\mathrm{CCN,PBL}}\,e^{-z / H_{\mathrm{loft}}}\Big) + N_{\mathrm{CCN,bg}},\ 1.2\times 10^7,\ 5.0\times 10^9\right)\ [\mathrm{m^{-3}}]
\end{aligned} \tag{10.4d}
$$

`enable_anthro_aerosols = true`（`src/aoba/anthro_aerosols.py`）有効時には、`anthro_aerosol_scenario` により `"historical"`（$1850\text{–}2025$）、`"ssp119"`、`"ssp245"`、`"ssp585"`、`"co2_coupled"`、`"constant_1850"`、および `"constant_2020"`（月平均ビン中央値 $t_{\mathrm{yr}} = (\lfloor 12 Y_{\mathrm{dec}} \rfloor + 0.5)/12$ または固定年 $1850.0 / 2020.0$ で評価）を選択でき、`anthro_aerosol_path` による外部格子・地域ファイルにも対応する。8 大工業・海運地域 $r$（欧州、北米、東アジア、南アジア、東南アジア、アフリカ・中東、南米、外洋海運）は現代バイオーム依存のない地形陸域（`SURF_LAND`）または海域（`SURF_OCEAN`）マスク付き多極ガウス核 $(\phi_{r,\ell}, \lambda_{r,\ell}, \sigma_{\phi,r,\ell}, \sigma_{\lambda,r,\ell}, \omega_{r,\ell})$ をボロノイセル面積 $A_i$ で厳密正規化して任意 SCVT 格子へ投影される。地表面排出フラックス（$\mathrm{kg\ m^{-2}\ s^{-1}}$）には対流圏酸化換算係数 $\eta_{\mathrm{SO_2}\to\mathrm{SO_4}} = 0.65 \times (96.06/64.06) = 0.9747$、1850 年以前立ち上げ重み $s_{\mathrm{pre}} = \operatorname{clamp}((t_{\mathrm{yr}} - 1750)/100, 0, 1)$、および人為 $\mathrm{CO}_2$ 排出 $E_{\mathrm{CO_2}}\ [\mathrm{Pg\ C\ yr^{-1}}]$ に連動する `co2_coupled` 将来係数 $s_{\mathrm{fut}}$ が作用する：

$$
\begin{aligned}
\tilde{w}_{r,i} &= \mathbf{1}_{\mathrm{mask}(r),i}\sum_{\ell} \omega_{r,\ell}\exp\!\left[-\frac{1}{2}\left(\frac{\phi_i - \phi_{r,\ell}}{\sigma_{\phi,r,\ell}}\right)^2 - \frac{1}{2}\left(\frac{\Delta\lambda(\lambda_i,\lambda_{r,\ell})}{\sigma_{\lambda,r,\ell}}\right)^2\right], \qquad w_{r,i} = \frac{\tilde{w}_{r,i}}{\sum_j \tilde{w}_{r,j} A_j}\ [\mathrm{m^{-2}}], \\
E_{X,i}(t_{\mathrm{yr}}) &= \frac{10^9\,s_{\mathrm{pre}}(t_{\mathrm{yr}})\,s_{\mathrm{fut}}(t_{\mathrm{yr}})}{365.2425\,T_{\mathrm{day}}}\sum_{r=1}^{8} \eta_X\,E_{X,r}^{\mathrm{raw}}(t_{\mathrm{lookup}})\,w_{r,i}, \qquad X \in \{\mathrm{SO_4, BC, OC}\}, \\
s_{\mathrm{fut}} &= \max\!\left(0.06,\ \operatorname{clamp}\!\left(\frac{E_{\mathrm{CO_2}}}{10.9},\ 0.08,\ 1.80\right)\Big[0.25 + 0.75\,e^{-\max(t_{\mathrm{yr}}-2025,0)/65}\Big]\right)
\end{aligned} \tag{10.4c}
$$

ここで $\eta_{\mathrm{SO_4}} = \eta_{\mathrm{SO_2}\to\mathrm{SO_4}}$（$E_{\mathrm{SO_2},r}^{\mathrm{raw}}$ に作用）、$\eta_{\mathrm{BC}} = \eta_{\mathrm{OC}} = 1$ である。人為起源エアロゾルは `enable_natural_aerosols = false` 時にも同一の 3D FCT 移流・BC エイジング・CCN 活性化・積雪暗色化経路を通じて独立に動作する。

`enable_aerosol_rad_forcing = true` かつ自然または人為エアロゾルが有効なとき、3D 短波消散光学的厚さ $\tau_{\mathrm{SW}}$、散乱光学的厚さ $\tau_{\mathrm{scat,SW}}$（吸湿水分は乾燥吸収 $(1 - \omega_{i,\mathrm{dry}})\tau_{i,\mathrm{dry}}$ を変えずに純散乱 $\omega_w = 1, g_w = 0.78$ のみを付加）、非対称因子加重散乱 $(\tau_{\mathrm{scat}} g)_{\mathrm{SW}}$、および長波吸収光学的厚さ $\tau_{\mathrm{LW}}$ が放射伝達（第 4 節）へ火山性エアロゾル光学特性（第 10.5 節）と合算して渡される。同時に `enable_anthro_ndep = true` 有効時には、化学量論的な人為反応性窒素（$\mathrm{NH}_x + \mathrm{NO}_y$）沈着フラックス $D_{N,\mathrm{anthro},i}$ が陸域無機窒素 $N_{\min}$（第 7.8 節）および海洋 BGC 表層 $\mathrm{NO}_3$（第 9 節；`atm_to_ocn_intensive_batch` 経由）へ供給される：

$$
\begin{aligned}
\tau_{\mathrm{SW}} &= \sum_{i\in\{\mathrm{SS,SO_4,BC,OC}\}} \tau_{i,\mathrm{wet}}, \qquad \tau_{\mathrm{scat,SW}} = \sum_i \Big[\tau_{i,\mathrm{wet}} - (1 - \omega_{i,\mathrm{dry}})\tau_{i,\mathrm{dry}}\Big], \\
(\tau_{\mathrm{scat}} g)_{\mathrm{SW}} &= \sum_i \Big[g_{i,\mathrm{dry}}\omega_{i,\mathrm{dry}}\tau_{i,\mathrm{dry}} + g_w(\tau_{i,\mathrm{wet}} - \tau_{i,\mathrm{dry}})\Big], \qquad \tau_{\mathrm{LW}} = \Delta m\sum_i k_{\mathrm{abs,LW},i}\,q_i, \\
D_{N,\mathrm{anthro},i} &= \max\!\big(0.55\,E_{\mathrm{SO_4},i} + 1.40\,E_{\mathrm{OC},i},\ 0\big)\ [\mathrm{kg\ N\ m^{-2}\ s^{-1}}]
\end{aligned} \tag{10.4f}
$$

任意の 4 モードエアロゾル微物理スキーム（`MAM4`, `enable_mam4_aerosols`）、および産業排出・政策レバーと結合する 4 部門 `Eaton–Kortum` 重力貿易・重要鉱物モジュールは [`docs/formulation_hesm_ja.md`](formulation_hesm_ja.md) の H.15 および H.17 節で定式化する。

### 10.5 成層圏火山性エアロゾル・SAI・太陽活動周期強制 (`src/aoba/volcanic_solar.py`)

`enable_volcanic_aerosols = true` 時、`volcanic_mode` は単発噴火パルス（`"pulse"`）、内蔵 CMIP7 v2.2.1 歴史噴火カタログ 1750–2023（`"cmip7_historical"`; Aubry et al., 2026）、産業革命前定常背景状態（`"cmip7_background"`；全球平均 $550\ \mathrm{nm}$ 光学的厚さ $\mathrm{SAOD}_{550,\mathrm{bg}} = 0.0135$ を維持）、または外部 CSV カタログ（`"csv"`）から選択でき、連続成層圏エアロゾル注入 SAI（`sai_so2_tg_yr > 0`）も併用できる。緯度 $\phi_0$ への個別噴火質量 $M_{\mathrm{SO_2}}\ [\mathrm{Tg}]$（幅 $\sigma_\phi = \max(\Delta\phi_{\mathrm{erup}}, 5^\circ)$）および連続 SAI 注入率 $\dot{M}_{\mathrm{SAI}}\ [\mathrm{Tg\ yr^{-1}}]$（幅 $\sigma_{\mathrm{SAI}} = \max(\Delta\phi_{\mathrm{SAI}}, 5^\circ)$）は面積正規化ガウス緯度重みで注入され、`cmip7_background` は定常平衡気柱量 $(S_{\mathrm{eq}}, A_{\mathrm{eq}})$ を定義する：

$$
\begin{aligned}
\Delta S_i^{\mathrm{erup}} &= \frac{10^9 M_{\mathrm{SO_2}}\,w_i}{\sum_j w_j A_j}, \quad w_i = \exp\!\left[-\frac{(\phi_i - \phi_0)^2}{2\sigma_\phi^2}\right], \qquad \Delta S_i^{\mathrm{SAI}} = \frac{10^9 \dot{M}_{\mathrm{SAI}}(\Delta t / T_{\mathrm{yr}})\,w_{\mathrm{SAI},i}}{\sum_j w_{\mathrm{SAI},j} A_j}, \\
A_{\mathrm{eq}} &= \frac{\mathrm{SAOD}_{550,\mathrm{bg}}}{k_{\mathrm{ext,SW}}} = \frac{0.0135}{3400}\ \mathrm{kg\ m^{-2}}, \qquad S_{\mathrm{eq}} = \frac{k_2}{\alpha_m k_1} A_{\mathrm{eq}}
\end{aligned} \tag{10.5a}
$$

成層圏 $\mathrm{SO}_2$（$\tau_{\mathrm{ox}} = k_1^{-1} = 35\ \mathrm{d}$）および硫酸エアロゾル $\mathrm{H}_2\mathrm{SO}_4$（$\tau_{\mathrm{set}} = k_2^{-1} = 1.10\ \mathrm{yr}$、質量換算比 $\alpha_m = 98.08/64.066$）は厳密非同次 2 段 Bateman 解析解で積分される（`"cmip7_background"` 時は $\mathbf{1}_{\mathrm{bg}} = 1$）。太陽周期（`enable_solar_cycle = true`）では、`solar_mode = "analytic"` が 11 年シュワーベ周期（Lean et al., 2005; 位相 $\varphi = 2\pi(t_{\mathrm{yr}} - t_{\mathrm{phase}})/P_{\mathrm{sol}}$, 既定 $A_{\mathrm{TSI}} = 1.0\ \mathrm{W\ m^{-2}}, P_{\mathrm{sol}} = 11.0\ \mathrm{yr}$）を適用し、`"cmip7_historical"`（SOLARIS-HEPPA 1850–2100）および `"csv"` が表値 $\mathrm{TSI}(t)$ と成層圏 UV 倍率 $s_{\mathrm{UV}}(t)$ を線形補間する（CSV に `uv_scale` 列がない場合は $1 + 0.03(\mathrm{TSI} - 1361.0)$ を使用）：

$$
\begin{aligned}
\mathcal{B}(\Delta t) &= \alpha_m\frac{k_1}{k_1 - k_2}\big(e^{-k_2\Delta t} - e^{-k_1\Delta t}\big), \qquad S^{n+1} = S^n e^{-k_1\Delta t} + \mathbf{1}_{\mathrm{bg}}\,S_{\mathrm{eq}}\big[-\operatorname{expm1}(-k_1\Delta t)\big], \\
A^{n+1} &= A^n e^{-k_2\Delta t} + S^n\mathcal{B}(\Delta t) + \mathbf{1}_{\mathrm{bg}}\Big(A_{\mathrm{eq}}\big[-\operatorname{expm1}(-k_2\Delta t)\big] - S_{\mathrm{eq}}\mathcal{B}(\Delta t)\Big), \\
\Delta\mathrm{TSI}_{\mathrm{ana}} &= 0.5\,A_{\mathrm{TSI}}\sin\varphi, \qquad s_{\mathrm{UV,ana}} = \operatorname{clamp}\!\big(1 + 0.015\,A_{\mathrm{TSI}}\sin\varphi,\ 0.85,\ 1.15\big), \\
\Delta\mathrm{TSI}_{\mathrm{tab}}(t) &= \mathrm{TSI}(t) - S_{0,\mathrm{base}}, \qquad s_{\mathrm{UV,tab}}(t) = \operatorname{clamp}\!\big(s_{\mathrm{UV}}(t),\ 0.85,\ 1.15\big)
\end{aligned} \tag{10.5}
$$

Bateman 酸化ステップの後、CFL 安定な SCVT ラプラシアンサブサイクル（拡散係数 $K_h = \min(6\times 10^5,\ 0.15\,\Delta x_{\min}^2/\Delta t)$、サブステップ数 $n_{\mathrm{sub}} = \max(1, \lceil 4 K_h\Delta t / (0.25\,\Delta x_{\min}^2)\rceil)$）により $S$ と $A$ の Brewer–Dobson 水平輸送を解き、$40\ \mathrm{hPa}$ 中心対数気圧ガウス鉛直重みにより短波・長波光学特性（$\mathrm{MEE}_{\mathrm{SW}} = 3400\ \mathrm{m^2\ kg^{-1}}, \omega = 0.998, g = 0.72, k_{\mathrm{LW}} = 135\ \mathrm{m^2\ kg^{-1}}$）およびオゾン不均一反応用の表面積密度 $\mathrm{SAD}_k$（式 10.2h）へ展開する：

$$
w_{z,k} = \exp\!\left[-\frac{1}{2}\left(\frac{\ln(p_{\mathrm{hPa},k}/40)}{0.55}\right)^2\right], \qquad \Delta m_{\mathrm{H_2SO_4},k} = A_i\,\frac{w_{z,k}}{\sum_m w_{z,m}}, \qquad \mathrm{SAD}_k = \min\!\left(1.8\times 10^9\,\frac{\Delta m_{\mathrm{H_2SO_4},k}}{\max(\Delta z_k, 50)},\ 150\right)\ [\mathrm{\mu m^2\ cm^{-3}}] \tag{10.5b}
$$

### 10.6 大気 $\mathrm{CO}_2$ (`co2_mode`)・非 $\mathrm{CO}_2$ 温室効果ガス (`ghg_mode`)・予報 $\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$・ケイ酸塩風化 (`co2_forcing.py`, `ghg_forcing.py`, `prognostic_co2.py`, `trace_gas_cycle.py`, `planetary_geochem.py`)

`[forcing] co2_mode` セレクタにより 5 種類の $\mathrm{CO}_2$ 境界・予報モードを選択できる（表 10.4）。

| `co2_mode` | 動作仕様 | 利点 | 制約・留意点 |
| :--- | :--- | :--- | :--- |
| `"constant"` *(既定)* | 固定値 `co2_ppmv` | 放射強制力を一定に保ち、平衡気候感度・産業革命前スピンアップに適する。 | 炭素循環から大気 $\mathrm{CO}_2$ への双方向フィードバックは閉じない。 |
| `"scenario"` | NOAA・CMIP5 RCP・CMIP6 SSP・80 万年南極氷床コアなど 25 種シナリオを `float64` 線形補間 | CMIP 濃度駆動実験・歴史再現・氷期サイクル強制を実行できる。 | 濃度は外部処方であり、陸域・海洋炭素吸収の応答は大気濃度へ帰還しない。 |
| `"1pct_co2"` | 初期値 `co2_ppmv` から年率 $1\%$ 複利漸増する解析ランプ | 外部データ表なしで 70 年倍増・140 年 4 倍増の標準 CMIP DECK 過渡気候応答実験を実行できる。 | 濃度推移は外部規定であり炭素循環の帰還を受けない。 |
| `"csv"` | 外部指定 `(year, co2_ppmv)` CSV ファイルを補間 | 独自の古気候時系列やステップ/パルス濃度実験を構築できる。 | ユーザが有効な CSV ファイルを用意する必要がある。 |
| `"prognostic"` | 排出駆動の閉ループ全球炭素収支（任意で 3D FCT 移流を結合） | 陸域 $\mathrm{NBP}$・海洋 $f_{g\mathrm{CO_2}}$・河川脱ガス・ケイ酸塩風化・火山/人為排出の完全な炭素–気候フィードバック（C4MIP）を再現できる。 | 陸域・海洋炭素プールが未平衡のまま開始すると初期ドリフトが大気 $\mathrm{CO}_2$ 濃度へ伝播するため事前スピンアップを要する。 |

`co2_mode = "1pct_co2"` では基準濃度 $[\mathrm{CO}_2]_0$ から経過年数 $t_{\mathrm{yr}}$ に応じて次式で更新される：

$$
[\mathrm{CO}_2](t_{\mathrm{yr}}) = [\mathrm{CO}_2]_0 \, (1.01)^{\max(t_{\mathrm{yr}},\,0)} \tag{10.6b}
$$

`ghg_mode = "scenario"` または `"csv"`（`src/aoba/ghg_forcing.py`；`"constant_1850"`, `"constant_2020"`, `"historical"`, `"ssp119"`, `"ssp245"`, `"ssp585"` に対応）では、カレンダー補間されたメタン $[\mathrm{CH}_4]$、一酸化二窒素 $[\mathrm{N}_2\mathrm{O}]$、CFC-12 等価ハロカーボン $[\mathrm{CFC\text{-}12}_{\mathrm{eq}}]$（$\mathrm{ppbv}$）、および等価有効成層圏塩素 $\mathrm{EESC}$ が放射伝達と極域成層圏オゾン光化学（`eesc_ppbv`）を駆動する。RRTMGP 長波放射では、成層圏鉛直減衰が $\mathrm{CH}_4/\mathrm{N}_2\mathrm{O}$ に対して $\min(p/8000\ \mathrm{Pa}, 1)^{0.38}$、$\mathrm{CFC\text{-}12}_{\mathrm{eq}}$ に対して $\min(p/8000\ \mathrm{Pa}, 1)^{0.65}$ となる。`rad_scheme != "rrtmgp"` 選択時、ハロカーボン長波窓領域放射強制 $\Delta F_{\mathrm{CFC}} = 0.32\,\max([\mathrm{CFC\text{-}12}_{\mathrm{eq}}], 0)\ [\mathrm{W\ m^{-2}}]$（Hodnebrog et al., 2020）は上向き長波放射 $\mathrm{OLR}$ を低減するとともに、下向き地表面長波フラックス（$f_{\mathrm{sfc}} = 0.65$）と気圧加重対流圏放射加熱率へ気柱エネルギー保存的に配分される：

$$
\begin{aligned}
\Delta F_{\mathrm{TOA}} &= \mathrm{OLR}_0 - \max(\mathrm{OLR}_0 - \Delta F_{\mathrm{CFC}},\ 10), \qquad \Delta F_{\mathrm{sfc}} = \min\!\left(0.65\,\Delta F_{\mathrm{CFC}},\ \frac{\Delta F_{\mathrm{TOA}}}{\max(\varepsilon_s, 0.1)}\right), \\
\Delta Q_{\mathrm{rad},k} &= \frac{(\Delta F_{\mathrm{TOA}} - \varepsilon_s\Delta F_{\mathrm{sfc}})\,w_{\mathrm{trop},k}}{\rho_{d,k}\Delta z_k c_{pd}\sum_m w_{\mathrm{trop},m}}, \qquad w_{\mathrm{trop},k} = \rho_{d,k}\Delta z_k\,\sigma\!\left(\frac{p_k - 20000}{5000}\right)
\end{aligned} \tag{10.6c}
$$

ここで $\varepsilon_s$ は地表面射出率、$\sigma(\cdot)$ は残余エネルギー捕捉を対流圏（$p \gtrsim 200\ \mathrm{hPa}$）へ配分するロジスティック重みである。

`co2_mode = "prognostic"` では、全球大気 $\mathrm{CO}_2$ 質量換算係数 $M_{\mathrm{ppmv,eff}}$ が惑星基準気圧 $p_{\mathrm{ref}}$、重力 $g$、半径 $R_p$、乾燥空気気体定数 $R_d$ に応じて自動スケールされる（現代地球では $2.124\ \mathrm{Pg\ C\ ppmv^{-1}}$）。全球炭素収支には人為排出 $E_{\mathrm{anthro}}$、火山脱ガス $E_{\mathrm{volc}}$、大気 $\mathrm{CH}_4 \to \mathrm{CO}_2$ 酸化収支項 $F_{\mathrm{CH_4\to CO_2}}$、河川 $\mathrm{CO}_2$ 脱ガス $F_{\mathrm{riv,outgas}}$、陸域純バイオーム生産 $\mathrm{NBP}_{\mathrm{land}}$、海洋炭素交換 $F_{\mathrm{ocean}}$、およびケイ酸塩風化 $F_{\mathrm{weath}}$ が含まれ、`float32` 桁落ちを防止するデバイス上 Neumaier 補償加算（`co2_ppmv_glob_comp_t`）で積分される：

$$
\begin{aligned}
M_{\mathrm{ppmv,eff}} &= 2.124\,\frac{p_{\mathrm{ref}}}{10^5}\frac{9.80665}{g}\left(\frac{R_p}{6.371\times 10^6}\right)^2\frac{R_d}{287.04}, \\
\frac{d[\mathrm{CO}_2]_{\mathrm{glob}}}{dt} &= \frac{E_{\mathrm{anthro}} + E_{\mathrm{volc}} + F_{\mathrm{CH_4\to CO_2}} + F_{\mathrm{riv,outgas}} - \mathrm{NBP}_{\mathrm{land}} - F_{\mathrm{ocean}} - F_{\mathrm{weath}}}{M_{\mathrm{ppmv,eff}}}
\end{aligned} \tag{10.6}
$$

`enable_co2_3d_transport = true` のとき、3D $\mathrm{CO}_2$ 体積混合比 $\chi_{\mathrm{CO_2}}$ は SCVT FCT 移流を受け、最下層 $k=0$ へ地表面フラックス $F_{\mathrm{sfc},i}$（外部正味排出 $E_{\mathrm{ext}} = E_{\mathrm{anthro}} + E_{\mathrm{volc}} - F_{\mathrm{weath}} + F_{\mathrm{CH_4\to CO_2}}$ は陸域存在時は陸面積 $A_{\mathrm{land}}$ へ集中注入）を受け取り、最下 7 層の増分形式陰的三重対角 PBL 混合（拡散係数 $K_z(z)$ は式 10.2g）を経て、`float32` 相殺誤差を防ぐ偏差形式の全球乾燥空気質量ロック補正により $[\mathrm{CO}_2]_{\mathrm{glob}}^{n+1}$ と厳密整合させ、地表面南北半球間勾配 $\Delta[\mathrm{CO}_2]_{\mathrm{IH}}$ を診断する：

$$
\begin{aligned}
F_{\mathrm{sfc},i} &= \frac{10^{12} E_{\mathrm{ext}}}{T_{\mathrm{yr}} A_{\mathrm{land}}}\mathbf{1}_{\mathrm{land},i} - \mathrm{NBP}_{\mathrm{land},i} + F_{\mathrm{riv,outgas},i} - M_C f_{g\mathrm{CO_2},i}, \\
\chi_{\mathrm{CO_2},0,i}^* &= \operatorname{clamp}\!\left(\chi_{\mathrm{CO_2},0,i}^{\mathrm{FCT}} + \frac{F_{\mathrm{sfc},i}(M_{\mathrm{air}}/M_C)\Delta t}{\rho_{d,0,i}\Delta z_{0,i}},\ 10^{-5},\ 0.05\right), \\
(\mathbf{I} + \mathbf{L}_{\mathrm{PBL}})\Delta\chi_{\mathrm{CO_2}} &= -\mathbf{L}_{\mathrm{PBL}}\chi_{\mathrm{CO_2}}^*, \qquad \tilde{\chi}_{\mathrm{CO_2}} = \chi_{\mathrm{CO_2}}^* + \Delta\chi_{\mathrm{CO_2}}, \\
\chi_{\mathrm{CO_2},k,i}^{n+1} &= \operatorname{clamp}\!\left(\tilde{\chi}_{\mathrm{CO_2},k,i} - \frac{\sum_{m,j}(\tilde{\chi}_{\mathrm{CO_2},m,j} - 10^{-6}[\mathrm{CO}_2]_{\mathrm{glob}}^{n+1})\Delta m_{m,j} A_j}{\sum_{m,j}\Delta m_{m,j} A_j},\ 10^{-5},\ 0.05\right), \\
\Delta[\mathrm{CO}_2]_{\mathrm{IH}} &= 10^6\big(\overline{\chi_{\mathrm{CO_2},0}}^{\mathrm{NH}} - \overline{\chi_{\mathrm{CO_2},0}}^{\mathrm{SH}}\big)
\end{aligned} \tag{10.6d}
$$

`enable_prognostic_ch4_n2o = true` 時、メタン排出 $E_{\mathrm{CH_4}}$ は湿地嫌気メタン生成（有機物補正表層間隙率 $\phi_{\mathrm{top}}$・土壌飽和超過・動的湿地率 $f_{\mathrm{wetland}}$ による無酸素重み $f_{\mathrm{anox}}$ と従属栄養呼吸 $R_h$）、山火事排出（$F_{\mathrm{fire,C}}$）、および地質放出（$20\ \mathrm{Tg\ CH_4\ yr^{-1}}$）を積分し、$\mathrm{N}_2\mathrm{O}$ 排出 $E_{\mathrm{N_2O}}$ は陸域脱窒（$F_{\mathrm{denit,N}}$）・硝化（$R_h$）および海洋沈降 POC（$\mathrm{epc}_{100}$）・OMZ 脱窒（$F_{\mathrm{denit,ocn}}$）を積分する。両気体は温度・オゾン全量・自己フィードバック依存 OH 酸化＋土壌吸収（$1/120\ \mathrm{yr^{-1}}$）およびオゾン依存成層圏光解離（$k_{\mathrm{N_2O}}$）に対して厳密指数更新され（惑星換算質量 $M_{\mathrm{CH_4,eff}}, M_{\mathrm{N_2O,eff}}$；地球基準 $2844\ \mathrm{Tg\ CH_4\ ppmv^{-1}}, 4966\ \mathrm{Tg\ N\ ppmv^{-1}}$）、$\mathrm{CH}_4 \to \mathrm{CO}_2$ 炭素移動項 $F_{\mathrm{CH_4\to CO_2}}$ で炭素循環を閉じる：

$$
\begin{aligned}
\phi_{\mathrm{top}} &= (1 - f_{\mathrm{org},0})\phi_{\mathrm{por}} + 0.90\,f_{\mathrm{org},0}, \qquad f_{\mathrm{anox}} = \frac{1}{2}\operatorname{clamp}\!\left(\frac{w_{\mathrm{liq},0}/\phi_{\mathrm{top}} - 0.65}{0.35},\ 0,\ 1\right)^2 + \frac{1}{2} f_{\mathrm{wetland}}, \\
E_{\mathrm{CH_4}} &= 10^{-9} T_{\mathrm{yr}}\int \Big(0.045\cdot 1.3356\,R_h f_{\mathrm{anox}} + 0.006\,F_{\mathrm{fire,C}}\Big)\,dA + 20.0\ [\mathrm{Tg\ CH_4\ yr^{-1}}], \\
E_{\mathrm{N_2O}} &= 10^{-9} T_{\mathrm{yr}}\left[\int_{\mathrm{land}} \big(0.025\,F_{\mathrm{denit,N}} + 3.5\times 10^{-4} R_h\big)\,dA + \int_{\mathrm{ocn}} \big(3.5\times 10^{-4}\cdot 0.012011\,\mathrm{epc}_{100} + 0.030\cdot 0.014007\,F_{\mathrm{denit,ocn}}\big)\,dA\right], \\
k_{\mathrm{OH}} &= \frac{1}{9.5}\,e^{0.032(\bar{T}_s - 287)}\left(\frac{300}{\overline{\mathrm{TCO}}}\right)^{0.35}\left(\frac{[\mathrm{CH}_4]}{0.80825}\right)^{-0.32}, \qquad k_{\mathrm{N_2O}} = \frac{1}{116.0}\left(\frac{300}{\overline{\mathrm{TCO}}}\right)^{0.25}, \\
[\mathrm{CH}_4]^{n+1} &= [\mathrm{CH}_4]^n + \left(\frac{E_{\mathrm{CH_4}}}{M_{\mathrm{CH_4,eff}}(k_{\mathrm{OH}} + 1/120)} - [\mathrm{CH}_4]^n\right)\Big[-\operatorname{expm1}\!\big(-(k_{\mathrm{OH}} + 1/120)\Delta t_{\mathrm{yr}}\big)\Big], \\
[\mathrm{N}_2\mathrm{O}]^{n+1} &= [\mathrm{N}_2\mathrm{O}]^n + \left(\frac{E_{\mathrm{N_2O}}}{M_{\mathrm{N_2O,eff}}\,k_{\mathrm{N_2O}}} - [\mathrm{N}_2\mathrm{O}]^n\right)\big[-\operatorname{expm1}(-k_{\mathrm{N_2O}}\Delta t_{\mathrm{yr}})\big], \\
F_{\mathrm{CH_4\to CO_2}} &= 10^{-3}\frac{12.011}{16.0425}\big(k_{\mathrm{OH}}[\mathrm{CH}_4]M_{\mathrm{CH_4,eff}} - E_{\mathrm{wetland}} - E_{\mathrm{fire}}\big)\ [\mathrm{Pg\ C\ yr^{-1}}]
\end{aligned} \tag{10.7}
$$

`enable_silicate_weathering = true` 時、Walker et al. (1981) に基づく非積雪陸面の温度・液体流出・$\mathrm{CO}_2$ 依存ケイ酸塩風化フラックス $F_{w,i}$ は、火山脱ガス $E_{\mathrm{volc}}$ との収支を加速倍率 $\alpha_{\mathrm{weath}}$ 付きの線形化陰的指数法で積分するとともに、化学量論比 $2\ \mathrm{mol\ eq / mol\ C}$ の河川アルカリ度フラックス $F_{\mathrm{Alk},i}$ を海洋 BGC へ供給する：

$$
\begin{aligned}
F_{w,i} &= \mathbf{1}_{\mathrm{land}}(1 - f_{\mathrm{snow}})\,K_{\mathrm{base}}\,\exp\!\left(\frac{T_s - 288.15}{13.7}\right)\left(\frac{q_{\mathrm{runoff}}}{10^{-5}}\right)^{0.65}\left(\frac{[\mathrm{CO}_2]}{284.3}\right)^{0.30}, \\
k_{\mathrm{fb}} &= \frac{0.30\,F_{\mathrm{weath}}}{M_{\mathrm{ppmv,eff}}[\mathrm{CO}_2]}, \qquad \Delta[\mathrm{CO}_2] = \frac{E_{\mathrm{volc}} - F_{\mathrm{weath}}}{M_{\mathrm{ppmv,eff}}\,k_{\mathrm{fb}}}\big[-\operatorname{expm1}(-k_{\mathrm{fb}}\,\alpha_{\mathrm{weath}}\Delta t_{\mathrm{yr}})\big], \\
F_{\mathrm{Alk},i} &= \frac{2}{0.012011}\,F_{w,i}\ [\mathrm{mol\ eq\ m^{-2}\ s^{-1}}]
\end{aligned} \tag{10.8}
$$

### 10.7 予報 3D 水安定同位体 ($\mathrm{H}_2^{18}\mathrm{O}$, $\mathrm{HDO}$, `src/aoba/water_isotopes.py`)

`enable_water_isotopes = true` 時、非降水性の水 $q_n = q_v + q_c + q_i$（水蒸気と雲）の VSMOW 規格化重同位体 $(q_n^{18}, q_n^{\mathrm{D}})$ を SCVT FCT 移流し（比の整合と保存性は本節末尾を参照）、千分率同位体比偏差 $\delta_x$ [‰] および重水素過剰 $d$ を診断する。液–気平衡分別は Majoube (1971)、氷–気平衡分別は Majoube (1971) / Merlivat & Nief (1967) に Jouzel & Merlivat (1984) の過飽和度 $S_i$（勾配 `ISO_ICE_SUPERSAT_SLOPE = 0.0042` $\mathrm{K}^{-1}$）依存動的分別係数（拡散比 $(D/D')_{18}=1.0285, (D/D')_{\mathrm{D}}=1.0251$）を組み合わせ、$240.15\text{–}273.15\ \mathrm{K}$（$T_{\mathrm{ice,all}} = 240.15\ \mathrm{K}$）で線形混合する。GPU カーネルは同位体偏差に非負ガード（`max(..., -1)`, `max(1 + x, 0)`）を適用し、`water_flux` 非供給時に予報降水が増加するとき（$q_p^{n+1} \ge q_p^n$）は新規懸濁凝結物を現在の非降水比 $R_n$ で導入する：

$$
\begin{aligned}
\delta_x &= (R_x - 1)\times 1000, \qquad d = \delta\mathrm{D} - 8\,\delta^{18}\mathrm{O}, \\
\ln\alpha_{\ell,18} &= \frac{1137.0}{T^2} - \frac{0.4156}{T} - 0.0020667, \qquad \ln\alpha_{\ell,\mathrm{D}} = \frac{24844.0}{T^2} - \frac{76.248}{T} + 0.052612, \\
\ln\alpha_{i,18}^{\mathrm{eq}} &= \frac{11.839}{T} - 0.028224, \qquad \ln\alpha_{i,\mathrm{D}}^{\mathrm{eq}} = \frac{16288.0}{T^2} - 0.0934
\end{aligned} \tag{10.9}
$$

氷晶沈着には分子拡散比 $(D/D')_{18}=1.0285, (D/D')_{\mathrm{D}}=1.0251$ を用いた Jouzel & Merlivat (1984) の過飽和度 $S_i$ 依存動的分別を組み合わせ、混相雲温度帯 $240.15\text{–}273.15\ \mathrm{K}$（$T_{\mathrm{ice,all}} = 240.15\ \mathrm{K}$）で液相平衡と線形混合する。海面蒸発には Craig & Gordon (1965) および Merlivat & Jouzel (1979) の風速依存動的分別（滑面域 $U_{10} < 7\ \mathrm{m\ s^{-1}}$ で $k_{18}=0.0060$、粗面域 $U_{10} \ge 7\ \mathrm{m\ s^{-1}}$ で $k_{18}=\operatorname{clamp}(0.000285\,U_{10}+0.00082, 0.0028, 0.012)$、$k_{\mathrm{D}} = 0.88\,k_{18}$）を適用し、陸面蒸発散は非分別蒸散（$1 - f_{\mathrm{bare}}$）と降水記憶土壌水 $R_{\mathrm{soil},x}$ からの Craig–Gordon 裸地蒸発（$f_{\mathrm{bare}} = e^{-0.5\mathrm{LAI}}$, $k_{18,\mathrm{soil}} = 0.0120, k_{\mathrm{D,soil}} = 0.88\,k_{18,\mathrm{soil}}$）を合成する：

$$
\begin{aligned}
S_i &= 1 + 0.0042\,\operatorname{clamp}(273.15 - T,\ 0,\ 60), \\
\alpha_{i,x} &= \alpha_{i,x}^{\mathrm{eq}}\,\frac{S_i}{1 + \alpha_{i,x}^{\mathrm{eq}}(S_i - 1)(D/D')_x}, \\
R_{\mathrm{evap,ocn},x} &= \frac{\alpha_{\ell,\mathrm{sfc},x}^{-1} - h_s R_{0,x}}{1 - h_s}(1 - k_x), \qquad h_s = \operatorname{clamp}\!\left(\frac{q_{v,0}}{0.98\,q_{\mathrm{sat}}(T_{\mathrm{ocn}}, p_s)},\ 0.05,\ 0.94\right)
\end{aligned} \tag{10.10}
$$

海面蒸発には Craig & Gordon (1965) および Merlivat & Jouzel (1979) の風速依存動的分別（滑面域 $U_{10} < 7\ \mathrm{m\ s^{-1}}$ で $k_{18}=0.0060$、粗面域 $U_{10} \ge 7\ \mathrm{m\ s^{-1}}$ で $k_{18}=\operatorname{clamp}(0.000285\,U_{10}+0.00082, 0.0028, 0.012)$、$k_{\mathrm{D}} = 0.88\,k_{18}$）を適用する。湿度 $h_s$ は海面水温 $T_{\mathrm{ocn}}$ における海水上の飽和に対する値、すなわちバルク蒸発 $E \propto q_{\mathrm{sat}}(T_{\mathrm{ocn}})(1 - h_s)$ を決める比とし（`ocean_surface_humidity`）、地表付近の気温基準の相対湿度は、雲底下の落下雨滴と、本体の陸の水収支を渡さない呼び出しにのみ用いる。陸面蒸発散は、本体が蒸発させる供給源（樹冠水、積雪、根の吸水、Craig–Gordon 分別を伴う土壌蒸発、$k_{18,\mathrm{soil}} = 0.0120$）ごとに分け、同位体比は (10.19)〜(10.25) の予報変数とする。本体の陸の水収支を渡さない呼び出しだけは、葉面積による配分（$f_{\mathrm{bare}} = \exp(-0.5\,\mathrm{LAI})$）を使う。カラム内の同位体は保存的なフラックス形式で更新する。物理過程前後の水 $q \equiv q_n$ の変化を、地表蒸発 $E$、正味の層間フラックス $F$、正味凝結 $C$（対流圏 $z < 14\ \mathrm{km}$ に重み $w_k$, $\sum_k w_k = 1$ で配分）に分解し、それぞれの水フラックスに風上側の同位体比 $R_{\mathrm{up}}$ を乗せて、対角優位な三重対角系として陰的に解く（比のクランプは用いない）。降雪 $\delta^{18}\mathrm{O}_{\mathrm{snow}}, \delta\mathrm{D}_{\mathrm{snow}}$ を氷床コア比較用診断場へ上限 $\mathrm{SWE}_{\max} = 1000\ \mathrm{kg\ m^{-2}}$ で質量加重積算する：

$$
\begin{aligned}
C &= E\Delta t - \sum_k \Delta m_k, \qquad C_k = w_k C, \qquad \Delta m_k = (q_{k}^{n+1} - q_{k}^{\ast})\,\rho_{d,k}\Delta z_k, \\
F_{k-1/2} &= F_{k+1/2} + \Delta m_k + C_k, \qquad F_{\mathrm{top}} = 0, \\
m_k^{n+1}R_k^{n+1} &= m_k^{\ast}R_k^{\ast} + F_{k-1/2}R_{\mathrm{up}} - F_{k+1/2}R_{\mathrm{up}} - \alpha_{\mathrm{eff},k}\,C_k^{+}R_k^{n+1} + C_k^{-}R_{\mathrm{cond}} + \delta_{k0}\,E\Delta t\,R_{\mathrm{evap}}^{n+1} \\
&\quad + X_{k-1/2}\,(R_{k-1} - R_k)^{n+1} - X_{k+1/2}\,(R_k - R_{k+1})^{n+1}, \qquad X_{k+1/2} = \frac{\Delta t\,\rho_d K_h}{\Delta z}\,\min(q_{k},\ q_{k+1})
\end{aligned} \tag{10.11}
$$

$X$ は乱流による双方向の交換量である。MYNN は水をフラックス $c\,(q_{k} - q_{k+1})$, $c = \Delta t\,\rho_d K_h/\Delta z$ で混合し、これに対応する同位体フラックス $c\,(q_{k}R_k - q_{k+1}R_{k+1})$ は、風上側の比を運ぶ正味フラックス（すでに $F$ に含まれる）と $c\min(q_{k}, q_{k+1})(R_k - R_{k+1})$ の和に厳密に等しい。この項は正味の水を運ばず、親格子の MYNN が返す $K_h$ と混合後の水を用い（`turbulent_exchange_mass`）、気象場には影響しない。

**CRM クロージャを使う場合**（学習済みの OSSP 代理モデルを全カラムに使う minimal 構成など）は、(10.11) の $q^{n+1}$ を親格子の乱流混合直後の水とする。このとき $C \approx 0$ で、(10.11) が扱うのは蒸発と乱流混合だけになる。対流・凝結・降水は、クロージャがそのステップで計算した水フラックスに沿って運ぶ（`WATER_FLUX_PLANES`。取り出しても親格子の場は変わらない）。以下では偏差 $X = R - 1$ と $A_k = W_k X_k$, $W_k = q_k\rho_{d,k}\Delta z_k$ を用いる。上昇流の質量 $M_{k+1/2}$ のうち割合 $\omega$ は下から来た上昇流、残りは層 $k$ から取り込んだ空気で、同じ質量が周囲で沈降する：

$$
\begin{aligned}
A_k &\mathrel{+}= M_{k-1/2}\,(\hat a_{k-1/2} - q_k X_k) - M_{k+1/2}\,(\tilde a_{k+1/2} - q_{k+1} X_{k+1}), \\
\tilde a_{k+1/2} &= \omega_{k+1/2}\,\hat a_{k-1/2} + (1-\omega_{k+1/2})\,q_k X_k, \qquad \hat a_{k+1/2} = \tilde a_{k+1/2} - o_{k+1/2}\,X^{\mathrm{p}}_{k+1/2}
\end{aligned} \tag{10.14}
$$

$$
X^{\mathrm{u}} = \frac{\tilde a - (\alpha-1)\,c^{\mathrm{u}}}{\tilde q + (\alpha-1)\,c^{\mathrm{u}}}, \qquad X^{\mathrm{p}} = \alpha(1+X^{\mathrm{u}}) - 1 \tag{10.15}
$$

$$
X_{v,k} = \frac{A_k - (\alpha_k-1)\,W_{c,k}}{W_{v,k} + \alpha_k W_{c,k}}, \qquad X_{c,k} = \alpha_k(1+X_{v,k}) - 1 \tag{10.16}
$$

$\tilde q$, $c^{\mathrm{u}}$, $o$ は上昇流の全水量・凝結量・落下量 [kg kg⁻¹] で、凝結物は上昇流の温度で閉鎖系平衡にあるとする。(10.14) は陽的に解き、どの層も 1 回に失う水が 90% を超えないように細分する（最大 32 回）。(10.16) では、親格子の層内凝結量 $W_c$ が残りの水蒸気 $W_v$ と平衡で生じる。各層で新たに生じた落下量 $w_{o,k} = q_{\mathrm{out},k}\Delta m_k + w_{\mathrm{pl},k}$ は、その層の凝結物と上昇流からの落下物の質量加重平均の比 $R_{o,k}$ を持つ。閉鎖スキームと同じく、これは層内にすでに浮遊している降水 $q_p^{\ast}$ と混ざる。浮遊降水の同位体は予報変数（`q_p_18o`, `q_p_hdo`）で、$q_p$ 自身と同じ方法で輸送する：

$$
R^{q_p}_k = \frac{w_{o,k}\,R_{o,k} + q_{p,k}^{\ast}\,\Delta m_k\,R^{q_p,\ast}_k}{w_{o,k} + q_{p,k}^{\ast}\,\Delta m_k} \tag{10.16a}
$$

落下する分 $p_{\mathrm{fall},k}$ と層に残る分 $q_{p,k}^{n+1}\Delta m_k = q_{p,k}^{\ast}\Delta m_k + w_{o,k} - p_{\mathrm{fall},k}$ はともにこの比を持つため、ステップをまたいで残る水の比を仮定する必要はない。層 $k$ の下面を通って下層へ沈降する雲氷（`m_sed_i`、`WATER_FLUX_PLANES` 第 `12` 面）は、局所生成された雲凝結物と上層からの沈降雲氷（`m_sed_i[k+1]`）の質量加重偏差を保存的に層 $k-1$ へ運び（地表面 $k = 0$ でゼロ）、気柱同位体収支を厳密に保つ：

$$
\begin{aligned}
A_{\mathrm{sed},k} &= F_{i,\mathrm{sed},k}\,X_{\mathrm{cld,mix},k}, \qquad X_{\mathrm{cld,mix},k} = \frac{w_{\mathrm{cld,pre},k}\,X_{c,k} + A_{\mathrm{sed},k+1}}{w_{\mathrm{cld,pre},k} + F_{i,\mathrm{sed},k+1}}, \\
w_{\mathrm{cld,stay},k} &= w_{\mathrm{cld,pre},k} + F_{i,\mathrm{sed},k+1} - F_{i,\mathrm{sed},k}
\end{aligned} \tag{10.16b}
$$

降水は下の層を順に通り、親格子の蒸発量 $e$ が水蒸気 $W_v$ に加わる：

$$
\begin{aligned}
p' &= p - e, \qquad f = p'/p, \qquad a = \phi\big[(1-f_{\mathrm{eq}})\,\gamma\,(1-f^{\beta}) + f_{\mathrm{eq}}\,\alpha_\ell\big], \qquad b = \phi\,(1-f_{\mathrm{eq}})\,f^{\beta} + (1-\phi), \\
R_v' &= \frac{W_v R_v + (p - p' b)\,R_p}{W_v + e + p' a}\,, \qquad R_p' = a R_v' + b R_p
\end{aligned} \tag{10.17}
$$

蒸発中の水滴は気温より冷たい。そのため、湿度と液相の平衡分別係数は水滴の表面温度 $T_s$ で評価する（Stewart, 1975; Graf et al., 2019, 式 A18–A20）。$T_s$ は、熱と水蒸気の換気係数を等しいとした水滴の定常熱収支から求める：

$$
K\,(T - T_s) = L_v D\,\big[\rho_{\mathrm{sat}}(T_s) - \rho_v\big], \qquad h_s = \frac{\rho_v}{\rho_{\mathrm{sat}}(T_s)} \tag{10.17a}
$$

$\rho_v$ は蒸発前の親格子の層の水蒸気密度で、飽和した空気で $T_s = T$ となるように $\rho_{\mathrm{sat}}(T)$ を上限とする。$1 - h_s$ には、解が特異になるのを避けるため下限 $10^{-3}$ を置く。$K$ と $D$ は空気の熱伝導率と水蒸気の拡散係数である（Pruppacher and Klett, 1997）。$\gamma$, $\beta$ は (10.12) の式に各層の $h_s$ と $\alpha_\ell(T_s)$ を入れたものである。$\phi$ は液相の割合で、$T_{\mathrm{frz}} \pm 2\ \mathrm{K}$ の間に 0 から 1 へ増える。氷は分別なしで昇華する。$f_{\mathrm{eq}}$ は (10.12) の経験的な雲底下の平衡化（湿度は気温で評価したまま）を層厚に応じて $1 - (1 - f_{\mathrm{eq,tot}})^{\Delta z_k/1.5\,\mathrm{km}}$ と配分する。高さの重み、再蒸発率の経験式、調整係数は使わない。カラムは丸め誤差の範囲で次の収支を満たす：

$$
\sum_k \rho_{d,k}\Delta z_k\,\big(q_k^{x,n+1} - q_k^{x,\ast}\big) = R_{\mathrm{evap}}E\Delta t - R_{\mathrm{precip}}P\Delta t - S_p^{x} \tag{10.18}
$$

$S_p^{x} = \sum_k \Delta m_k\,(R^{q_p}_k q_{p,k}^{n+1} - R^{q_p,\ast}_k q_{p,k}^{\ast})$ は浮遊降水が持つ同位体の貯留変化である。

**それ以外の場合**（ウォームアップ中のステップと他の CRM モード）は、上の固定重み $w_k$ と、次の経験的な雨滴再蒸発を使う。未飽和な雲底下大気中を落下する液相雨滴には Stewart (1975) / Risi et al. (2008) の部分再蒸発・拡散交換（$f_{\mathrm{drop}} = 1 - f_{\mathrm{reevap}}$, $\kappa_x = (D/D')_x^{0.58}$, $P_{\mathrm{ref}} = 1.5\times 10^{-4}\ \mathrm{kg\ m^{-2}\ s^{-1}}$）、最下層水蒸気平衡比 $\alpha_{\ell,s,x} R_{0,x}$ への同位体拡散平衡混合 $f_{\mathrm{eq}}$ を適用し、雨滴が得た同位体を雲底下（$z < 1.5\ \mathrm{km}$, 水蒸気量 $M_{\mathrm{sub}}$）の水蒸気から過不足なく差し引いて、熱帯雨量効果および乾燥域での降水重水素過剰低下を再現する。$h_s$ と $\alpha_{\ell,s,x} = \alpha_{\ell,x}(T_s)$ は最下層の空気について (10.17a) から求め、$f_{\mathrm{reevap}}$ と $f_{\mathrm{eq}}$ には気温で評価した湿度 $h_{\mathrm{sub}}$ を使う：

$$
\begin{aligned}
f_{\mathrm{reevap}} &= \frac{P_{\mathrm{rain}}}{P_{\mathrm{rain}} + P_{\mathrm{snow}}}\,\operatorname{clamp}\!\left(\frac{0.35(1 - h_{\mathrm{sub}})}{1 + P_{\mathrm{rain}}/P_{\mathrm{ref}}},\ 0,\ 0.45\right), \\
\gamma_x &= \frac{\alpha_{\ell,s,x}\,h_s}{1 - \alpha_{\ell,s,x}\kappa_x(1 - h_s)}, \qquad \beta_x = \frac{1 - \alpha_{\ell,s,x}\kappa_x(1 - h_s)}{\alpha_{\ell,s,x}\kappa_x(1 - h_s)},
\end{aligned}
$$

$$
\begin{aligned}
R_{\mathrm{drop},x} &= a_x R_{\mathrm{sub},x}^{\mathrm{new}} + b_x R_{\mathrm{cond},x}, \qquad
a_x = (1 - f_{\mathrm{eq}})\gamma_x\big(1 - f_{\mathrm{drop}}^{\beta_x}\big) + f_{\mathrm{eq}}\alpha_{\ell,s,x}, \qquad b_x = (1 - f_{\mathrm{eq}})f_{\mathrm{drop}}^{\beta_x}, \\
R_{\mathrm{sub},x}^{\mathrm{new}} &= R_{\mathrm{sub},x} + \frac{P_{\mathrm{rain}}\Delta t\,\big[(1 - b_x)R_{\mathrm{cond},x} - a_x R_{\mathrm{sub},x}\big]}{M_{\mathrm{sub}} + P_{\mathrm{rain}}\Delta t\,a_x}
\end{aligned} \tag{10.12}
$$

このとき、カラムの同位体量 $I = \sum_k m_k R_k$ は丸め誤差の範囲で次の収支を満たす。$S$ は空中の降水の貯留変化で、この計算経路ではその比を $R_{\mathrm{cond}}$ で近似する：

$$
I^{n+1} - I^{\ast} = R_{\mathrm{evap}}E\Delta t - R_{\mathrm{precip}}P\Delta t - R_{\mathrm{cond}}S, \qquad S = (E - P)\Delta t - \sum_k \Delta m_k \tag{10.13}
$$

**陸の水の貯留**: 陸上の同位体は、本体自身の水収支に従う。樹冠水、積雪（樹冠上の雪を含む）、土壌 5 層（液体＋氷）、地下水の 8 つの貯留が予報変数の比を持つ（`x_land_18o`, `x_land_hdo`、$R - 1$ で保持）。地表ステップ前後の水量 $W$ [kg m⁻²]、樹冠通過雨 $T$、融雪 $M$、土壌蒸発 $E_{\mathrm{soil}}$、根の吸水 $U_j$、地面への液体の露 $D_{\mathrm{gnd}}$、流出は、本体の計算を変えずに受け取る（`LAND_WATER_PLANES`）。以下の項はすべて 1 ステップあたりの量である。蒸発は供給源ごとに分ける:

$$
\begin{aligned}
E_{\mathrm{can}} &= W_{\mathrm{can}}^{n} + P_{\mathrm{rain}} - T - W_{\mathrm{can}}^{n+1}, \qquad E_{\mathrm{snw}} = W_{\mathrm{snw}}^{n} + P_{\mathrm{snow}} - M - R_{\mathrm{ice}} - W_{\mathrm{snw}}^{n+1}, \\
R_{\mathrm{evap,land}}E &= R_{\mathrm{can}}E_{\mathrm{can}}^{+} + R_{\mathrm{snw}}E_{\mathrm{snw}}^{+} + \sum_j R_j U_j + R_{\mathrm{soil}}^{\mathrm{e}}E_{\mathrm{soil}} + R_{\mathrm{aq}}E_{\mathrm{oth}}^{+} - \alpha_{\mathrm{eff}}(T_s)\,R_0\,D
\end{aligned} \tag{10.19}
$$

上付きの $+$ と $-$ は正の部分と、負の部分の大きさを表し、$D$ は露と霜の合計である。遮断水、積雪、根の吸水は、そのステップの降水と混ざった後の貯留の比で出ていく。$E_{\mathrm{oth}}$ はこれらの貯留と湖のどちらにも属さない蒸発で、丸め誤差を除いてゼロであり、地下水の比を与える。湖の蒸発は (10.23) で別に加える。氷床の裸氷は積雪の比で昇華する。土壌蒸発には、最上層に対する Craig & Gordon (1965) を、その層の比 $R_1$ について陰的に用いる（$m'$ は層に残る水量）:

$$
R_{\mathrm{soil}}^{\mathrm{e}} = \frac{a\,(m' + E_{\mathrm{soil}})\,R_1 - b\,m' R_0}{m' + a E_{\mathrm{soil}}}, \qquad a = \frac{1-k_{\mathrm{soil}}}{(1-h)\,\alpha_\ell(T_s)}, \qquad b = \frac{(1-k_{\mathrm{soil}})\,h}{1-h}, \qquad h = \operatorname{clamp}\!\left(\frac{q_{v,0}}{q_{\mathrm{sat}}(T_s,p_s)},\ 0.25,\ 0.94\right) \tag{10.20}
$$

そのため、完全に乾く層は、持っていた同位体をちょうどすべて放出する。$R_{\mathrm{evap,land}}$ は $R_0$ の 1 次式で、(10.11) に陰的に入るので、大気が得る量は陸が失う量と厳密に一致する。次に、蒸発と吸水の後に残る水量 $m_j$ から土壌を進める。層 $j$ の下面の下向き流量 $G_j$ は、本体の各層の収支から地下水（第 6 層、$R_{\mathrm{sub}}$ で流出）まで順に求まり、出ていく層の比を運ぶ:

$$
\begin{aligned}
G_0 &= T + M + D_{\mathrm{gnd}} - R_{\mathrm{sfc}}, \qquad G_{j} = G_{j-1} - (W_j^{n+1} - m_j), \\
W_j^{n+1}R_j^{n+1} &= m_j R_j^{\ast} + G_{j-1}^{+}R_{j-1}^{n+1} - G_{j-1}^{-}R_{j}^{n+1} - G_j^{+}R_j^{n+1} + G_j^{-}R_{j+1}^{n+1}
\end{aligned} \tag{10.21}
$$

第 1 層の $R_{j-1}$ は地面に達した水の比である。地表流出も同じ比を持つが、飽和してあふれた分は最上層の比で出ていく。これにより、陸の収支は丸め誤差まで閉じる:

$$
\sum_s \big(W_s R_s\big)^{n+1} - \sum_s \big(W_s R_s\big)^{n} = R_{\mathrm{precip}}P - R_{\mathrm{evap,land}}E - R_{\mathrm{runoff}}\,(R_{\mathrm{sfc}} + R_{\mathrm{sub}} + R_{\mathrm{ice}}) \tag{10.22}
$$

降水は量に比例して入るので、ほぼ蒸発しきった小雨は土壌にほとんど影響しない。観測に合わせた係数はない。陸の比を持たない再開ファイルから始める場合は、すべての貯留を $\delta^{18}\mathrm{O} = 0.69\,T - 13.6$（Dansgaard, 1964。$T$ [°C] は深部地温、上限 −4‰）と $\delta\mathrm{D} = 8\,\delta^{18}\mathrm{O} + 10$ で初期化する。深さ約 1 m より下の土壌と地下水には、この初期値の影響が数年残る。本体の陸の水収支を渡さない呼び出しでは、上記の葉面積による配分と $R_{\mathrm{soil}} = 1 + 0.85\times 10^{-3}\,\delta_{\mathrm{precip}}$ の近似を使う。

**湖、河川、灌漑**: 湖水（液体、氷、湖氷上の雪をまとめた、よく混合した 1 つの貯留 $W_{\mathrm{lake}}$ [格子平均 kg m⁻²]）と、各格子の河道貯留（$S$ [kg]）は、予報変数の同位体比（`x_lake_18o`、`x_river_18o` と HDO の同名変数。$R - 1$ で保持）をもつ。湖面への降水、湖面蒸発、流出、河道からの流出、湖の越流、灌漑は、本体の値（`INLAND_WATER_PLANES`）をそのまま使う。降水はまず湖全体と混ざり、開水面は Craig & Gordon (1965) に従って蒸発する:

$$
\begin{aligned}
R_{\mathrm{lake}}^{\mathrm{e}} &= \frac{a\,(m' + E_{\mathrm{lake}})\,R_{\mathrm{lake}}^{\ast} - b\,m' R_0}{m' + a E_{\mathrm{lake}}}, \qquad R_{\mathrm{lake}}^{\ast} = R_{\mathrm{lake}}^{n} + \frac{P_{\mathrm{lake}}}{W_{\mathrm{lake}}' + E_{\mathrm{lake}}}\,(R_{\mathrm{precip}} - R_{\mathrm{lake}}^{n})
\end{aligned} \tag{10.23}
$$

$m' = W_{\mathrm{lake}}'$ は地表過程のステップ後の湖水量である。$a$ と $b$ は (10.20) と同じ形で、動的分別係数には海洋と同じ開水面の $k_{18}(U_{10})$ を、$\alpha_\ell$ と $h$（0.05〜0.94 に制限）には湖面温度での値を使う。氷に覆われた湖は分別なしで昇華し、露と霜は平衡で生じる。このフラックスは $R_0$ について線形なので、陸と同じく (10.11) に陰的に入る。流出 $L$ の比は (10.22) の陸の流出の比である。湖盆のある格子では、流出は上流からの河川水とともに湖へ入り、それ以外では河道へ入る（$L_{\mathrm{ch}}$）。河道からの流出 $O$ は格子内の流出が混ざった後の比で、湖の越流 $Q_{\mathrm{spill}}$ はすべての流入が混ざった後の比で出ていく:

$$
R_{\mathrm{riv}}^{\ast} = \frac{S^{n}R_{\mathrm{riv}}^{n} + L_{\mathrm{ch}}R_{\mathrm{runoff}}}{S^{n} + L_{\mathrm{ch}}}, \qquad
S^{n+1}R_{\mathrm{riv}}^{n+1} = (S^{n} + L_{\mathrm{ch}} - O)\,R_{\mathrm{riv}}^{\ast} + \sum_{\mathrm{up}} O_{\mathrm{up}}R_{\mathrm{riv,up}}^{\ast} + Q_{\mathrm{spill}}R_{\mathrm{lake}}^{n+1} \tag{10.24}
$$

上流からの河川水が河道へ入るのは、湖盆のない格子だけである。灌漑 $I$ は $S^{n+1}$ から取水され、河川水として上 2 層の土壌に混ざる。全球の収支は丸め誤差の範囲で閉じる:

$$
\sum_{\mathrm{cells}}\Delta\big(W_{\mathrm{lake}}R_{\mathrm{lake}} + S R_{\mathrm{riv}}\big) = \sum_{\mathrm{cells}}\big(R_{\mathrm{precip}}P_{\mathrm{lake}} - R_{\mathrm{lake}}^{\mathrm{e}}E_{\mathrm{lake}} + R_{\mathrm{runoff}}L\big) - \sum_{\mathrm{sea}} R_{\mathrm{riv}}O_{\mathrm{up}} - \sum_{\mathrm{cells}} R_{\mathrm{riv}}I \tag{10.25}
$$

深い湖が 1 ステップで受ける変化は、単精度で表した比の刻みより小さい。そのため、湖の比は補償付き加算で更新する。どちらの貯留も陸の貯留と同じ初期値から始まり、大きな湖には滞留時間のあいだ初期値の影響が残る。氷の流出と氷山分離は直接海へ入り、河道は通らない。海の格子の `x_river` は河川流入の比を表すが、海水は $R = 1$ のままで、流入に応答しない。

同位体は水蒸気と雲を合わせて運ぶ。水蒸気だけを運び、雲には行き先の水蒸気と平衡な値を与える方法は保存的でない。移流で入ってきた雲の値が毎ステップ付け直され、低温の雲層で比に分別係数が繰り返し掛かるためである。移流では、同位体と同じ FCT・渦混合・6 階フィルタを施した随伴量 $q_n^{\ast}$ を併せて輸送し、$R^{\ast} = q_n^{x}/q_n^{\ast}$ と上式の始値に用いる。海面と土壌の蒸発には最下層の全水量の $R$ を使う。これが水蒸気の $R$ と異なるのは霧があるときだけである。$q_n$ の 6 階フィルタがセル間で動かす水には、出ていくセルの同位体比を持たせる。そうしないと、列の計算がこの水を凝結や再蒸発とみなし、水を受け取り続ける列の比が際限なく上がる。さらに FCT リミッタが湿度の急変域に作る偽の極値を、移流前の自セル・隣接セル・上下層の比の範囲へ制限し、超過分を同じカラム内へ質量保存で再配分する（CAAS; Bradley et al., 2019）。戻し先の余裕が足りないカラムでは全層の比を一律の倍率で調整し、雨滴による除去も雲底下各層の比に比例させるため、比は常に正に保たれる。実装は `limit_tracer_ratio_caas`・`mix_scalars_like_qn`（`src/aoba/scvt_dynamics.py`）、収支の検証は `tests/test_water_isotope_budget.py` にある。海水の同位体比は $R = 1$ に固定する。浮遊降水の同位体は $q_p$ とともに輸送し、同じ方法で範囲を制限する。$q_p$ はまばらなため、切り取った質量を列の中で範囲内に収めきれないことがある。その残りは同じ列の水蒸気と雲へ渡すので、比は必ず範囲内に収まり、各列の同位体量も保存される。

水フラックスの後に本体の化学が水を変える分、すなわち成層圏の $\mathrm{CH_4}$ 酸化と中間圏の Lyman-$\alpha$ 光分解（10.2 節）は $\Delta q_{\mathrm{chem}}$ として渡す。本節のカラム更新は $q_n - \Delta q_{\mathrm{chem}}$ に対して行い、その後に化学を適用する。化学が取り除く水はその層の比で抜け、化学が作る水はメタン由来の水の比、すなわち対流圏 $\mathrm{CH_4}$ の水素（$\delta\mathrm{D} = -86$ permil; Quay et al., 1999）と大気 $\mathrm{O_2}$ の酸素（$\delta^{18}\mathrm{O} = +23.5$ permil; Kroopnick & Craig, 1972）の比をもつ。化学反応そのものの分別は無視した近似である。この扱いがないと、減った分が $R = 1$ の水として抜け、氷雲が軽くし続ける中間圏の比は際限なく下がる：

$$
q^{x,\mathrm{new}} = \min(q^{\ast}, q^{\mathrm{new}})\,R^{\ast} + \max(q^{\mathrm{new}} - q^{\ast}, 0)\,R_{\mathrm{CH_4}}, \qquad q^{\ast} = q_n - \Delta q_{\mathrm{chem}} \tag{10.26}
$$

**海氷.** 本体は海の格子の蒸発を $E = (1 - f_{\mathrm{ice}})E_{\mathrm{ow}} + f_{\mathrm{ice}}E_{\mathrm{si}}$ とし、氷上の昇華はまず氷上の雪から、雪がなくなれば氷から取る。地表面ステップはこの内訳を渡す（`LAND_WATER_PLANES` の `subl_seaice_snow`・`subl_seaice_bare`・`frost_seaice`）。格子の同位体フラックスは次のとおり:

$$
R_{\mathrm{evap}}E = R^{\mathrm{e}}_{\mathrm{ow}}\big(E - E_{\mathrm{sn}} - E_{\mathrm{bi}} + D_{\mathrm{si}}\big) + R_{\mathrm{sn}}E_{\mathrm{sn}} + \alpha_{\mathrm{si}}E_{\mathrm{bi}} - \alpha_i(T_{\mathrm{si}})\,R_0 D_{\mathrm{si}} \tag{10.27}
$$

開水面は海水から Craig & Gordon (1965) の式 (10.20) で蒸発する。$\alpha_\ell$ には格子全体の放射温度ではなく海面水温での値を使う。雪と氷は分別せずに昇華する。本体は海氷上の雪を漂流する氷と一緒に動かすため、ここでは雪を予報貯留にしない。雪の比 $R_{\mathrm{sn}}$ には、その格子の降雪の積算値を使う。海水が凍ってできた氷は氷–水平衡の分だけ重く、$\alpha_{\mathrm{si}} - 1$ は $^{18}\mathrm{O}$ で 2.91 permil、D で 21.2 permil である（Lehmann & Siegenthaler, 1991）。霜 $D_{\mathrm{si}}$ は、霜で重みづけした氷の温度で水蒸気と平衡に生じる。氷が交換した分は海に残さない。このフラックスは $R_0$ について線形で、陸と同じく (10.11) に入る。

降水の観測と比べるため、`monthly.zarr` には毎ステップ積算した降水量重みつき平均 $\overline{\delta} = \sum P\delta / \sum P$（`d18o_precip_pw_permil`・`dd_precip_pw_permil`・`dexcess_precip_pw_permil`。降水がなかった格子は NaN）と、その重み `precip_iso_mm_day` を出力する。複数の月をまとめるときは、`precip_iso_mm_day` に月の長さを掛けた値で重みづけする。河川水と湖水は `d18o_river_permil`、`dd_river_permil`（流量 `river_discharge_m3s` で加重）と `d18o_lake_permil`、`dd_lake_permil` に出力する。従来の `d18o_precip_permil` は、1 日に数回の出力標本だけで降水加重した値である（$P < 0.05\ \mathrm{mm\ day^{-1}}$ では単純平均）。観測との比較には上記の変数を使う。

---

## 11. 動的氷床モデル・ミランコビッチ軌道進化・汎用惑星プリセット

### 11.1 Glen ($n=3$) SIA 氷床・アイソスタシー・保存有限体積鉛直リマップ (`src/aoba/icesheet.py`)

`enable_dynamic_icesheet = true` 時、年次表面質量収支 $\overline{\mathrm{SMB}}_{\mathrm{yr}}$ を指数移動平均（$\tau_{\mathrm{EMA}} = 5\ \mathrm{yr}$）し、加速時間刻み $\Delta t_{\mathrm{ice}} = \alpha_{\mathrm{acc}}\Delta t_{\mathrm{clim}}$（既定 $\alpha_{\mathrm{acc}} = 100$）上で Glen 流動則（$n=3$, 流動係数 $A_{\mathrm{Glen}} = 10^{-16}\ \mathrm{Pa^{-3}\ yr^{-1}}$）の浅氷近似 (SIA) 上流型有限体積拡散方程式を安定性制約付き $n_{\mathrm{sub}}$ サブサイクルで解き（Mahaffy, 1976; Bueler et al., 2005）、海洋セル流出および上限厚（$H > 6000\ \mathrm{m}$）超過時のカービング質量（`calved_mass_kgm2`）を保存集計する：

$$
\begin{aligned}
\alpha_{\mathrm{EMA}} &= 1 - e^{-\Delta t_{\mathrm{clim,yr}}/\tau_{\mathrm{EMA}}}, \qquad \mathrm{SMB}_{\mathrm{EMA}}^{n+1} = (1 - \alpha_{\mathrm{EMA}})\,\mathrm{SMB}_{\mathrm{EMA}}^n + \alpha_{\mathrm{EMA}}\,\overline{\mathrm{SMB}}_{\mathrm{yr}}, \\
\Gamma_{\mathrm{SIA}} &= \frac{2}{5}\,A_{\mathrm{Glen}}(\rho_i g)^3, \qquad n_{\mathrm{sub}} = \operatorname{clamp}\!\left(\left\lceil \frac{\Delta t_{\mathrm{ice}} D_{\max}}{0.12\,\Delta x_{\min}^2}\right\rceil,\ 1,\ 256\right), \qquad D_{\mathrm{cap}} = \frac{0.12\,\Delta x_{\min}^2}{\Delta t_{\mathrm{sub}}}, \\
D_e &= \min\!\left(\Gamma_{\mathrm{SIA}} H_{\mathrm{up},e}^5 \left(\frac{s_{c_1}-s_{c_0}}{d_{c,e}}\right)^2,\ D_{\mathrm{cap}}\right), \qquad H^{m+1} = \operatorname{clamp}\!\Big(H^m + \Delta t_{\mathrm{sub}}\big(\nabla_{\mathrm{SCVT}}\cdot(D_e\nabla s) + b_{\mathrm{ice}}\big),\ 0,\ 6000\Big)
\end{aligned} \tag{11.1}
$$

基盤岩高度 $b$ はマントル（$\rho_m = 3300\ \mathrm{kg\ m^{-3}}$）とのアイソスタシー平衡 $b_{\mathrm{eq}}$ へ緩和時定数 $\tau_{\mathrm{iso}} = 1000\ \mathrm{yr}$ で指数緩和する（Pollard & DeConto, 2012）：

$$
\begin{aligned}
b_{\mathrm{eq}} &= b_0 - \frac{\rho_i}{\rho_m}\,H, \\
b^{n+1} &= b^n + \left(1 - e^{-\Delta t_{\mathrm{ice,yr}}/\tau_{\mathrm{iso}}}\right)(b_{\mathrm{eq}} - b^n)
\end{aligned} \tag{11.2}
$$

氷厚が $H_{\mathrm{thr}} = 5.0\ \mathrm{m}$ を横断すると `SURF_LAND` と `SURF_ICESHEET` が遷移する。地表面標高 $z_s$ には非海洋セル上で Klemp (2011) 2 パス保存近傍平滑化 $z_s^{(p+1)} = 0.75\,z_s^{(p)} + 0.25\,\overline{z}_{s,\mathrm{nb}}^{(p)}$ を適用する。平滑化後地形の変化量が $0.05\ \mathrm{m}$ を超えると、`remap_atmosphere_and_crm_vertical` が新 STF 鉛直座標を再構築し、乾燥空気密度 $\rho_d$ および熱力学スカラー量 $\psi \in \{\theta_m, q_n, q_p, q_v, q_c, q_i\}$ を親大気と全 CRM プール上で厳密区分定数セル重なり行列 $\mathrm{ov}_{j,k}$ による質量保存有限体積リマップ（`_remap_thermo_state`）へ通すとともに、脱氷河による下方露出域へ静水圧等エントロピー外挿を施す（水平風速 `u_edge`・接線風速 `u_xyz`・6 クラス微物理・5 種発雷空間電荷・エアロゾル・微量気体は高度線形補間）：

$$
\begin{aligned}
\mathrm{ov}_{j,k} &= \max\!\big(0,\ \min(z_{w,j+1}^{\mathrm{new}}, z_{w,k+1}^{\mathrm{old}}) - \max(z_{w,j}^{\mathrm{new}}, z_{w,k}^{\mathrm{old}})\big), \qquad w_{\mathrm{ov},j,k} = \frac{\mathrm{ov}_{j,k}}{\sum_m \mathrm{ov}_{j,m}}, \\
\psi_j^{\mathrm{new}} &= \frac{\sum_k w_{\mathrm{ov},j,k}\rho_{d,k}^{\mathrm{old}}\psi_k^{\mathrm{old}}}{\sum_k w_{\mathrm{ov},j,k}\rho_{d,k}^{\mathrm{old}}}, \qquad f_{\mathrm{cov},j} = \operatorname{clamp}\!\left(\frac{\sum_k \mathrm{ov}_{j,k}}{\Delta z_j^{\mathrm{new}}},\ 0,\ 1\right), \\
p_{\mathrm{extrap},j} &= p_0\left[1 - \frac{g(z_{\mathrm{new},j} - z_{\mathrm{old},0})}{c_{pd}\theta_{m,0}\Pi_0}\right]^{1/\kappa_d}, \qquad \rho_{\mathrm{extrap},j} = \frac{p_{\mathrm{extrap},j}}{R_d\psi_{\theta_m,j}^{\mathrm{new}}\Pi_{\mathrm{extrap},j}}, \\
\rho_{d,j}^{\mathrm{new}} &= f_{\mathrm{cov},j}\sum_k w_{\mathrm{ov},j,k}\rho_{d,k}^{\mathrm{old}} + (1 - f_{\mathrm{cov},j})\rho_{\mathrm{extrap},j}
\end{aligned} \tag{11.3}
$$

沿岸海洋の淡水・熱フラックスと結合する `PICO` 棚氷底面キャビティ融解および 10 クラス予報氷山熱力学は [`docs/formulation_hesm_ja.md`](formulation_hesm_ja.md) の H.15 節で定式化する。

### 11.2 解析的ミランコビッチ軌道進化 (`src/aoba/planetary_geochem.py`)

`enable_milankovitch_orbit = true` 時、J2000 基準経過時間 $t_{\mathrm{kyr}} = t_{\mathrm{kyr,start}} + \alpha_{\mathrm{orb}} t_{\mathrm{sim,yr}}/1000\ [\mathrm{kyr}]$（1950.0 CE 基準年 $t_{1950} = 1000\,t_{\mathrm{kyr}} + 50\ \mathrm{yr}$、一般歳差定数 $\psi_0 = 50.439273''\ \mathrm{yr}^{-1}, \zeta = 3.392506^\circ$）に対し、Berger (1978, Tables 2 & 4) の 19 項離心率級数および 15 項黄道傾斜角級数により離心率 $e(t)$（$[0.0005, 0.065]$ に制限）、黄道傾斜角 $\varepsilon(t)$（$[21.8^\circ, 24.8^\circ]$ に制限）、および近日点黄経 $\varpi(t)$ を連続更新する：

$$
\begin{aligned}
(e\sin\tilde{\omega},\ e\cos\tilde{\omega}) &= \sum_{j=1}^{19} M_j\big(\sin(g_j t_{1950} + \beta_j),\ \cos(g_j t_{1950} + \beta_j)\big), \qquad e(t) = \sqrt{(e\sin\tilde{\omega})^2 + (e\cos\tilde{\omega})^2}, \\
\varepsilon(t) &= 23.320556^\circ + \sum_{j=1}^{15} A_j\cos(f_j t_{1950} + \delta_j), \\
\varpi(t) &= \left(\operatorname{atan2}(e\sin\tilde{\omega},\ e\cos\tilde{\omega}) + \psi_0 t_{1950} + \zeta + 180^\circ\right)\bmod 360^\circ
\end{aligned} \tag{11.4}
$$

### 11.3 汎用惑星・系外惑星プリセット (`planet_preset`, `src/aoba/planetary_presets.py`)

`[forcing] planet_preset` セレクタにより、支配方程式系を一切変更することなく 7 種類の惑星・古気候環境を選択できる（表 11.1）。

| `planet_preset` | 主なパラメータ上書き | 地表面初期条件 | 基準文献 |
| :--- | :--- | :--- | :--- |
| `"earth"` *(既定)* | なし | `Earth2014` 実大陸・海底・氷床 | なし |
| `"aquaplanet"` | `use_earth2014=false`, $\varepsilon=0^\circ, e=0$, 河川/陸域 C/ダスト無効 | 100% 海洋・平坦、$T_{\mathrm{ml}}=288\ \mathrm{K}$、海氷 0 | Neale & Hoskins (2000) |
| `"snowball_earth"` | $S_0=1280$, $\mathrm{CO}_2=200\ \mathrm{ppmv}$, 風化・SNICAR 有効 | 海洋 $T_{\mathrm{ml}}=T_{f,\mathrm{ocn}}$, $m_{\mathrm{ice}}=2750\ \mathrm{kg\ m^{-2}}$, $T_{\mathrm{ice}}=245\ \mathrm{K}$, $\mathrm{SWE}_{\mathrm{seaice}}=80\ \mathrm{kg\ m^{-2}}$; 陸 $\mathrm{SWE}_{\mathrm{land}}=120\ \mathrm{kg\ m^{-2}}$, $T_{\mathrm{soil}}=T_{\mathrm{canopy}}=245\ \mathrm{K}$ | Pierrehumbert et al. (2011) |
| `"tidally_locked"` | `enable_tidal_lock=true`, $P_{\mathrm{rot}}=10\ \mathrm{d}$, $\varepsilon=e=0$, 日周無効 | 100% 海洋・平坦、$T_{\mathrm{ml}}=288\ \mathrm{K}$ | Yang et al. (2013) |
| `"trappist1e"` | `enable_tidal_lock=true`, $S_0=900$, $P_{\mathrm{rot}}=6.101\ \mathrm{d}$, $\mathrm{CO}_2=1000\ \mathrm{ppmv}$, 日周/河川/陸域 C/ダスト無効 | 100% 海洋・平坦、$T_{\mathrm{ml}}=288\ \mathrm{K}$ | Turbet et al. (2018); Fauchez et al. (2020) |
| `"mars_like"` | $S_0=589$, $g=3.711\ \mathrm{m\ s^{-2}}$, $R_p=3389.5\ \mathrm{km}$, $p_{\mathrm{ref}}=610\ \mathrm{Pa}$, $\Omega=7.0882\times 10^{-5}$, $\varepsilon=25.19^\circ$, $e=0.0934$, $X_{\mathrm{O_2}}=0.0013$, $\mathrm{CO}_2=4\%$, 海洋 BGC/河川/陸域 C 無効 | 100% 乾燥裸地 ($\sigma_{\mathrm{topo}}=150\ \mathrm{m}, T=218\ \mathrm{K}, w_\ell=0.005, \mathrm{LAI}=0$) | なし |
| `"pangaea"` | `use_earth2014=false`, $S_0=1333$, $\mathrm{CO}_2=1137.2\ \mathrm{ppmv}$ | 6 分解像度 250 Ma ペルム–三畳紀 PaleoDEM、海洋 $T_{\mathrm{ml}}+3\ \mathrm{K}$ ($[274.5, 304.0]\ \mathrm{K}$ 制限)、氷雪 0、一様初期陸面 ($\mathrm{LAI}=0.35, h_c=2.0\ \mathrm{m}, f_{\mathrm{evg}}=0.5, f_{\mathrm{C4}}=0.2$) | Scotese & Wright (2018) |

`enable_tidal_lock = true` 時、太陽天頂角余弦は太陽直下経度 $\lambda_{\mathrm{sub}}$（`substellar_lon_deg`）に対し定常分布となる：

$$
\mu_0(\phi, \lambda) = \max\!\big(0,\ \cos\phi\cos(\lambda - \lambda_{\mathrm{sub}})\big), \qquad S_{\mathrm{TOA}} = S_0 \tag{11.5}
$$

---

## 12. 一元 580 パラメータ TOML レジストリ（延べ 581 エントリ）・診断（Köppen–Geiger / CMIP7 / COSP2）・Zarr v3・AOBA Studio

### 12.1 単一 TOML 設定管理・融合 GPU カーネル・ネイティブ Zarr v3 出力

全 25 セクション・580 ユニークグローバルパラメータ（`[constants]` および `[output]` 上書き項目として重複登録された `days_per_year` を含む延べ 581 エントリ）が [`config/aoba_default.toml`](../config/aoba_default.toml)（`src/aoba/params.py`）に集約され、全 580 ユニークキーの日英物理解説が [`src/aoba/param_docs.py`](../src/aoba/param_docs.py) で、13 本の実験プリセットが `config/presets/`（加えて `config/modes/` の 9 モード・`config/experiments/` の 28 実験、`src/aoba/` 内全 79 モジュール）で管理されている（表 12.1）。ハードウェア可搬 `float32` 実行（`src/aoba/runtime.py` による `cuda` $\to$ `mps` $\to$ `cpu` 自動切替、および任意の非同期 2 GPU 海洋分離実行 `ocean_device` 対応）では、5 ファイル計 261 本の単一ソース融合 Metal カーネル（`kernels.py`: 28, `kernels_ac_grid.py`: 39, `kernels_esm.py`: 18, `kernels_extra.py`: 81, `kernels_physics.py`: 95）を `kernels_cuda.py` でネイティブ CUDA C++17 へ自動変換し、Super-Block CUDA Graph 記録・再生によりステップ途中 CPU–GPU 同期ゼロで実行する。モデルコアの全履歴出力（`src/aoba/io_zarr.py`）は CF-1.11 / UGRID-1.0 準拠の Zarr v3（`mesh.zarr`, `monthly.zarr`, `snapshots.zarr`, 選択時 `cmip7_monthly.zarr` / `cmip7_fx.zarr`）、日別全球診断 `daily_global.csv`、および原子的チェックポイント `restart.pt` / `restart_mid.pt`（水平・鉛直解像度間の球面・保存鉛直再補間および `--reset-ossp` 対応）を使用する。

| TOML セクション | 項目数 | 管轄領域 |
| :--- | ---: | :--- |
| `[grid]` | 29 | SCVT `glevel`、`domain_mode`、`atmos_grid_mode`、鉛直層 `nz`/`z_top`、CRM `(nx, ny, dx)`、時間刻み、チャンク設定 |
| `[forcing]` | 164 | 全選択制スキーム（`rad_scheme`, `microphysics_scheme`, `lightning_scheme`, `ocean_mode`, `o3_mode`, `co2_mode`, `ghg_mode`, `solar_mode`, `volcanic_mode`, `planet_preset`）、2 GPU `ocean_device`、対流運動量輸送、CMIP メタデータ、LULCC/人為強制、OSSP 自己蒸留、軌道・暦法、ESM/HESM スイッチ |
| `[icesheet]` | 6 | 動的 SIA 氷床有効化、EMA 時定数、加速倍率、アイソスタシー時定数 |
| `[socioecon]` | 16 | 内生国家分割・人口/移住・経済・貿易・統治パラメータ |
| `[output]` | 34 | Zarr v3 出力間隔・分割方式、CSV、月末リスタート、CMIP7/COSP2 出力 |
| `[constants]` | 26 | 惑星半径・重力・気体定数・潜熱・海水/海氷基礎定数 |
| `[radiation]` | 10 | バンド分割比・PAR 換算・解析オゾン係数 |
| `[microphysics]` | 43 | 雨/雪/霰密度・粒径分布切片・落下速度則・CCN/INP スケール |
| `[turbulence]` | 13 | MYNN 2.5 クロージャ定数・De Ridder RSL 係数・空気動粘性係数 |
| `[surface]` | 25 | 土壌熱/水文定数・樹冠遮断・積雪/海氷アルベド・射出率 |
| `[biosphere]` | 41 | $\mathrm{C}_3/\mathrm{C}_4$ EEO 光合成・酵素活性化エネルギー・LAI コスト・フェノロジー |
| `[ocean_ekman]` | 27 | 1.5 層海洋定数および 3D OGCM GM90/Redi/KPP/潮汐/短波透過定数 |
| `[orography]` | 3 | Lott–Miller ブロッキング臨界高度・抗力係数・山岳波振幅係数 |
| `[gravity_wave]` | 14 | 前線・対流起源非地形性重力波スペクトル定数 |
| `[icesheet_physics]` | 5 | 氷・マントル密度、Glen 係数 $A$、マスク切替閾値、氷厚上限 |
| `[dust]` | 15 | 鉱物ダスト摩擦速度閾値・放出スケーリング・光学/洗浄定数 |
| `[aerosols]` | 18 | 海塩・硫酸塩・BC/OC 沈降・乾性沈着・`rainout_l_cloud_mode`・MAM4 エージング・光学特性定数 |
| `[land_carbon]` | 19 | 陸域炭素配分・回転率・土壌微生物/リン循環・山火事燃料定数 |
| `[ocean_bgc]` | 19 | FlexPFT 海洋生物地球化学成長率・亜酸素閾値・窒素固定・石灰化・魚類パラメータ |
| `[ozone_chemistry]` | 11 | オゾン光化学生成/消失係数および対流圏 $\mathrm{HO}_2$ 消失時定数 |
| `[lakes]` | 6 | 動的湖沼 FLake 熱力学・深さ/面積上限・湖氷積雪熱定数 |
| `[lightning]` | 11 | 非誘導帯電および $\mathrm{LNO}_x$ 生成収率定数 |
| `[mesosphere]` | 6 | 高トップ非 LTE $\mathrm{CO}_2$・UV 加熱・分子拡散閾値高度定数 |
| `[water_isotopes]` | 8 | 水安定同位体平衡・動的分別定数 |
| `[ossp]` | 3 | オンライン代理スーパーパラメタリゼーション制御・蒸留パラメータ |

### 12.2 30 区分 Köppen–Geiger 気候分類と CMIP7 ESM-BCV 診断 (`src/aoba/koppen.py`, `src/aoba/cmip7_diag.py`)

自律的 30 区分 Köppen–Geiger 気候分類（`classify_koppen_geiger`; Beck et al., 2018, 2023, Table 1）は、月平均地表気温 $T_m\ [^\circ\mathrm{C}]$ と月積算日数 $N_{\mathrm{days,accum},m}$ から平均月長 $N_{\mathrm{yr}}/12$ へ正規化した月降水量 $P_m\ [\mathrm{mm}]$ を用いて気候帯を分類する。半球別の高日照夏半年（北半球 4–9 月、南半球 10–3 月）と冬半年の降水合計 $(P_{\mathrm{sum}}, P_{\mathrm{win}})$ から年乾燥閾値 $P_{\mathrm{th}}$ を決定する：

$$
\begin{aligned}
P_m &= P_{m,\mathrm{accum}}\frac{N_{\mathrm{yr}}/12}{N_{\mathrm{days,accum},m}}, \qquad T_{\mathrm{ann}} = \frac{1}{12}\sum_{m=1}^{12} T_m, \qquad T_{\mathrm{hot}} = \max_m T_m, \qquad T_{\mathrm{cold}} = \min_m T_m, \\
N_{\ge 10} &= \sum_{m=1}^{12} \mathbf{1}_{T_m > 10}, \qquad P_{\mathrm{ann}} = \sum_{m=1}^{12} P_m, \qquad P_{\mathrm{dry}} = \min_m P_m, \\
P_{\mathrm{th}} &= \begin{cases} 2 T_{\mathrm{ann}}, & P_{\mathrm{win}} \ge 0.70\,P_{\mathrm{ann}}, \\ 2 T_{\mathrm{ann}} + 28, & P_{\mathrm{sum}} \ge 0.70\,P_{\mathrm{ann}}, \\ 2 T_{\mathrm{ann}} + 14, & \text{その他} \end{cases}
\end{aligned} \tag{12.1}
$$

半年間月降水極値 $(P_{\mathrm{sdry}}, P_{\mathrm{swet}}, P_{\mathrm{wdry}}, P_{\mathrm{wwet}})$ に基づき、優先順位 寒帯 (`E`) $\to$ 乾燥帯 (`B`) $\to$ 熱帯 (`A`) $\to$ 温帯 (`C`) $\to$ 冷帯 (`D`) に従って 30 区分コード（`1=Af`～`30=EF`）と 5 大区分を決定し、夏乾 (`s`)・冬乾 (`w`) 双方の条件を満たす場合は $P_{\mathrm{win}} > P_{\mathrm{sum}}$ の比較で判定する：

$$
\begin{aligned}
E\text{ 群} &\ (T_{\mathrm{hot}} < 10^\circ\mathrm{C}): \quad \mathrm{EF}\ (T_{\mathrm{hot}} < 0^\circ\mathrm{C}), \quad \mathrm{ET}\ (T_{\mathrm{hot}} \ge 0^\circ\mathrm{C}), \\
B\text{ 群} &\ (\neg E \land [P_{\mathrm{ann}} < 10 P_{\mathrm{th}} \lor P_{\mathrm{ann}} < 10^{-3}]): \quad \mathrm{BW}\ (P_{\mathrm{ann}} < 5 P_{\mathrm{th}} \lor P_{\mathrm{ann}} < 10^{-3})\ \text{対}\ \mathrm{BS},\quad h\ (T_{\mathrm{ann}} \ge 18^\circ\mathrm{C})\ \text{対}\ k, \\
A\text{ 群} &\ (\neg E \land \neg B \land T_{\mathrm{cold}} \ge 18^\circ\mathrm{C}): \quad \mathrm{Af}\ (P_{\mathrm{dry}} \ge 60),\quad \mathrm{Am}\ (P_{\mathrm{dry}} \ge 100 - P_{\mathrm{ann}}/25),\quad \mathrm{Aw}\ (\text{その他}), \\
C/D\text{ 群} &\ (\neg E \land \neg B \land \neg A): \quad C\ (0 < T_{\mathrm{cold}} < 18^\circ\mathrm{C})\ \text{対}\ D\ (T_{\mathrm{cold}} \le 0^\circ\mathrm{C}), \\
&\quad s:\ (P_{\mathrm{sdry}} < 40 \land P_{\mathrm{sdry}} < P_{\mathrm{wwet}}/3) \land \big(\neg(P_{\mathrm{wdry}} < P_{\mathrm{swet}}/10) \lor P_{\mathrm{win}} > P_{\mathrm{sum}}\big), \\
&\quad w:\ (P_{\mathrm{wdry}} < P_{\mathrm{swet}}/10) \land \neg s, \qquad f:\ \neg s \land \neg w, \\
&\quad a:\ (T_{\mathrm{hot}} \ge 22^\circ\mathrm{C}), \quad b:\ (\neg a \land N_{\ge 10} \ge 4), \quad d:\ (D\text{ 内}\ \land \neg a \land \neg b \land T_{\mathrm{cold}} < -38^\circ\mathrm{C}), \quad c:\ (\text{その他})
\end{aligned} \tag{12.2}
$$

`cmip7_output_enabled = true` 時、`src/aoba/cmip7_diag.py` は CF-1.11 準拠 Zarr v3 により全 123 個の CMIP7 Data Request v1.2 ESM-BCV 変数（`CMIP7_META`；10 種の事前学習 OSSP 教師・生徒影診断を含む）および 6 個の時間不変格子変数（`cmip7_fx.zarr`: `areacella`, `sftlf`, `sftgif`, `orog`, `deptho`, `areacello`）を出力する。海面更正気圧 `psl` は地表面仮気温 $T_{v,0} = T_0(1 + \delta_v q_{v,0})$ と地表標高 $z_s = \max(z_{w,0}, 0)$ から WMO / ECMWF Shuell 高原仮気温更正（Trenberth et al., 1993）により算出され、2 m 気温 `tas` は放射スキン温度 $T_{\mathrm{skin}}$ と最下層気温 $T_0$ を線形結合する：

$$
\begin{aligned}
T_{v,\mathrm{sfc}}^{(1)} &= \begin{cases} \frac{1}{2}(255.0 + T_{v,0}), & T_{v,0} < 255.0\ \mathrm{K}, \\ T_{v,0}, & T_{v,0} \ge 255.0\ \mathrm{K}, \end{cases} \qquad T_{v,\mathrm{msl}} = \min(T_{v,\mathrm{sfc}}^{(1)} + 0.0065\,z_s,\ 290.5), \\
T_{v,\mathrm{sfc}} &= \begin{cases} \frac{1}{2}(290.5 + T_{v,\mathrm{sfc}}^{(1)}), & T_{v,\mathrm{sfc}}^{(1)} > 290.5\ \mathrm{K}, \\ T_{v,\mathrm{sfc}}^{(1)}, & \text{その他}, \end{cases} \qquad \mathrm{psl} = p_{\mathrm{sfc}}\exp\!\left[\frac{g\,z_s}{R_d\,\max\!\big(\frac{1}{2}(T_{v,\mathrm{sfc}} + T_{v,\mathrm{msl}}),\ 180\big)}\right], \\
\mathrm{tas} &= 0.35\,T_{\mathrm{skin}} + 0.65\,T_0
\end{aligned} \tag{12.3}
$$

標準 3D 大気変数（`ta`, `ua`, `va`, `wap`, `zg`, `hus`, `hur`, `cl`）は `interp_model_to_plev19` により 19 標準気圧面 `plev19`（$1000\text{–}1\ \mathrm{hPa}$）へ対数気圧座標 $x = -\ln p$ 上で線形補間され、地下域（$p_{\mathrm{tgt}} > p_{\mathrm{sfc}}$）およびモデル上端以高（$p_{\mathrm{tgt}} < p_{N_z-1}$）を NaN マスクする：

$$
\begin{aligned}
\psi_{\mathrm{plev19}}(p_{\mathrm{tgt}}) &= \begin{cases} (1 - w)\psi_{k_0} + w\,\psi_{k_1}, & p_{N_z-1} \le p_{\mathrm{tgt}} \le p_{\mathrm{sfc}}, \\ \mathrm{NaN}, & \text{その他}, \end{cases} \qquad w = \operatorname{clamp}\!\left(\frac{-\ln p_{\mathrm{tgt}} + \ln p_{k_0}}{-\ln p_{k_1} + \ln p_{k_0}},\ 0,\ 1\right), \\
\omega_{\mathrm{wap}} &= -\rho_d(1 + q_n + q_p)g\,w_c
\end{aligned} \tag{12.4}
$$

COSP 等価全雲量 `clt` は総凝結水経路 $2.0\times 10^{-3}\ \mathrm{kg\ m^{-2}}$（光学的厚さ $\tau \approx 0.30$；Bodas-Salcedo et al., 2011）を超える CRM サブカラム割合として診断され、表層 $0\text{–}10\ \mathrm{cm}$ 土壌水分 `mrsos` および海氷・氷山融解潜熱補正付き下向き海水熱フラックス `hfds` が算出される：

$$
\begin{aligned}
\mathrm{clt} &= 100\cdot\frac{1}{N_{\mathrm{sub}}}\sum_{s=1}^{N_{\mathrm{sub}}} \mathbf{1}_{\mathrm{LWP}_s + \mathrm{IWP}_s > 2.0\times 10^{-3}}, \\
\mathrm{mrsos} &= m_{\mathrm{soil},0} + \frac{0.05}{\Delta z_{\mathrm{soil},1}} m_{\mathrm{soil},1}, \qquad \mathrm{hfds} = F_{\mathrm{net,sfc}} - L_{f0}\big(P_{\mathrm{snow}}(1 - f_{\mathrm{ice}}) + R_{\mathrm{calve}}\big)
\end{aligned} \tag{12.5}
$$

3D 海洋変数（`thetao`, `so`, `uo`, `vo`, `wo`, `chl`, `no3`, `o2`）および子午面循環流関数（`msftmz_atl`, `msftmz_glob`）は海洋モデル固有 $z$ 層（`ogcm.z_c`, 既定 `ocean_nz = 64` 部分段階層、`og.wet_c` マスク）上に出力される。全球平均純熱膨張海面水位変化 `zostoga` は塩分変化による寄与を除き `float32` の $1025\ \mathrm{kg\ m^{-3}}$ 桁落ちを回避するため、初期塩分 $S_{\mathrm{init}}$ を固定した海水密度偏差 $\rho'$ の偏差形式で計算される：

$$
\mathrm{zostoga} = \frac{\sum_{k,i} h_{c,k,i}\big(\overline{\rho'_{\mathrm{init}}} - \rho'(T_{k,i}, S_{\mathrm{init},k,i}, z_k)\big)\mathbf{1}_{\mathrm{wet},k,i} A_{\mathrm{ocn},i}}{(\rho_{\mathrm{sw}} + \overline{\rho'_{\mathrm{init}}})\sum_i \mathbf{1}_{\mathrm{wet},0,i} A_{\mathrm{ocn},i}} \tag{12.6}
$$

#### 12.2.1 GPU ネイティブ COSP2 互換衛星シミュレータ (`src/aoba/satellite_sim.py`)

`run_aoba_cosp2` はサブカラムおよびヒストグラムビンに対するループを含まないベクトル化 CFMIP/COSP2 等価フォワードモデルを、親カラムチャンク（`col_chunk = 8192`）単位で実行する。ネイティブ 3D CRM サブカラムが存在する場合は均等ストライドで直接抽出し、それ以外では決定論的準モンテカルロ最大・ランダム重複 SCOPS（Klein & Jakob, 1999）により `cloud_sw_inhomog` $\chi \in [0.25, 1]$ に基づく平均保存型 $n_{\mathrm{sub}} = 20$ サブカラムを生成する。光学的消散係数は $\alpha_\ell = 1.5\rho q_c / (\rho_\ell r_{e,\ell})$ および $\alpha_i = 1.5\rho q_i / (\rho_i r_{e,i}) + 6.5\rho q_s$ で計算する。

CALIPSO-GOCCP 532 nm ライダーシミュレータ（Chepfer et al., 2008; Cesana & Chepfer, 2013; Guzman et al., 2017）では、分子後方散乱係数 $\beta_{\mathrm{mol}} = 4.52\times 10^{-9}(p/T)\ \mathrm{m^{-1}\ sr^{-1}}$、ライダー比 $(S_{\mathrm{mol}}, S_\ell, S_i) = (8\pi/3, 18.6, 25.0)\ \mathrm{sr}$、および多重散乱因子 $\eta = 0.70$ から上端からの減衰散乱比 $\mathrm{SR}_k$ を定義し、$\mathrm{SR} > 5$ かつ $\tau_{\mathrm{part,eff}} < 3.0$ で雲検出・不透明雲診断を行う：

$$
\begin{aligned}
\Delta\tau_{\mathrm{tot,eff},k} &= \alpha_{\mathrm{mol},k}\Delta z_k + \eta(\tau_{\ell,k} + \tau_{i,k}), \qquad \mathcal{T}(\Delta\tau) = \frac{1 - e^{-2\Delta\tau}}{2\Delta\tau}, \\
\beta'_{\mathrm{tot},k} &= (\beta_{\mathrm{mol},k} + \beta_{\ell,k} + \beta_{i,k})\,e^{-2\tau_{\mathrm{tot,eff,abv},k}}\,\mathcal{T}(\Delta\tau_{\mathrm{tot,eff},k}), \qquad \mathrm{SR}_k = \frac{\beta'_{\mathrm{tot},k}}{\beta'_{\mathrm{mol},k}}
\end{aligned} \tag{12.7}
$$

ISCCP および MODIS の $7\times 7$ 雲頂気圧・可視光学的厚さ結合ヒストグラム（`clisccp`, `clmodis`; Klein & Jakob, 1999; Pincus et al., 2012；境界 $p_c \in [0, 180, 310, 440, 560, 680, 800, 1100]\ \mathrm{hPa}$, $\tau \in [0, 0.3, 1.3, 3.6, 9.4, 23, 60, \infty]$）では、層赤外光学的厚さを $\tau_{\mathrm{IR},k} = 0.47\tau_{\ell,k} + 0.50\tau_{i,k}$ とする。正規化 10.5 $\mu\mathrm{m}$ Planck 関数 $B_\lambda(T) = [\exp(1370.26 / T) - 1]^{-1}$ から等価輝度温度 $T_{\mathrm{eq}}$ を求めて ISCCP 雲頂気圧 $p_{c,\mathrm{ISCCP}}$ を定義する一方、MODIS は積算 $\tau_{\mathrm{vis}} \ge 1$ 到達層（薄い雲では光学重心）から $p_{c,\mathrm{MODIS}}$ を算出し $\tau_{\mathrm{vis,tot}} > 0.30$ で雲を判定する：

$$
B_\lambda(T_{\mathrm{eq}}) = \sum_{k=0}^{N_z-1} e^{-\tau_{\mathrm{IR,abv},k}}\big(1 - e^{-\tau_{\mathrm{IR},k}}\big)B_\lambda(T_k) + e^{-\tau_{\mathrm{IR,tot}}}B_\lambda(T_{\mathrm{sfc}}) \tag{12.8}
$$

CloudSat 94 GHz レーダーシミュレータ（Haynes et al., 2007）では、Mie 減衰補正（$D_{\mathrm{Mie}} = 1.4\times 10^{-3}\ \mathrm{m}$）付き Rayleigh 反射因子を 5 種水物質 $h \in \{c, i, r, s, g\}$（誘電因子 $K_h = 1.0$［液相］、$0.21$［氷・雪・霰］）について合算し、往復比減衰率 $k_{\mathrm{att},k} = 4.5\,\mathrm{LWC}_k + 12.0\,\mathrm{RWC}_k\ [\mathrm{dB\ m^{-1}}]$ を差し引いて $Z_e > -28\ \mathrm{dBZ}$ でレーダー雲量を判定し、$15\times 15$（`alt15` $\in [0, 20]\ \mathrm{km}$, `dbze15` $\in [-50, 25]\ \mathrm{dBZ}$）の CFAD（`cfadDbze94`）を集計する：

$$
\begin{aligned}
Z_{\mathrm{lin},k} &= \sum_{h\in\{c,i,r,s,g\}} K_h\,10^{18}\,\frac{6}{\pi\rho_h}\,M_{h,k}\,D_{m,h,k}^3\,\left[1 + \left(\frac{D_{m,h,k}}{D_{\mathrm{Mie}}}\right)^{2.5}\right]^{-1}, \\
Z_{e,k}\ [\mathrm{dBZ}] &= 10\log_{10}\!\big(\max(Z_{\mathrm{lin},k}, 10^{-6})\big) - 2\sum_{j < k} k_{\mathrm{att},j}\Delta z_j
\end{aligned} \tag{12.9}
$$

ここで $M_{h,k} = \rho_{d,k} q_{h,k}\ [\mathrm{kg\ m^{-3}}]$ および $D_{m,h,k}\ [\mathrm{m}]$ は各水物質の質量濃度および代表粒径である。

### 12.3 AOBA Studio ワークベンチ (`scripts/aoba_config_gui.py`)

ローカル Web アプリケーション（`python scripts/aoba_config_gui.py --port 8765`）は、全 580 ユニークパラメータ（延べ 581 エントリ）の日英解説・列挙型ドロップダウン編集と全 13 本の実験プリセット適用、合成静止気象衛星 True-Color RGB 地球儀と同期回転する 6 つの 3D 正射図法地球儀（17 種の切替可能な ESM 診断場と $850\ \mathrm{hPa}$・$250\ \mathrm{hPa}$・海流流線表示）による観測基準範囲（ERA5, CERES EBAF, GPCP, MODIS, NSIDC）との対比、および KaTeX 数式組版（オフライン時は内蔵再帰下降レンダラへ自動フォールバック）と SVG 概念図を備えたドキュメントビューアを提供する。
