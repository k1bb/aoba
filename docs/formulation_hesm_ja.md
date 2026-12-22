# AOBA 内生社会経済・ローカル LLM 国家統治結合（HESM）数理仕様書

> **言語 (Language)**: [English (formulation_hesm.md)](formulation_hesm.md) | 日本語

---

## H.1 双方向結合アーキテクチャと設計原理

AOBA Human–Earth System Model（HESM）は、外部から固定シナリオ（SSP/CMIP）として与えられてきた二酸化炭素・非二酸化炭素温室効果ガス排出量、人為起源エアロゾル・反応性窒素排出量、土地利用・被覆変化（LULCC）、および成層圏エアロゾル注入（SAI）をモデル内部の状態変数へと内生化し、物理・生物地球化学地球システムと双方向結合する（Calvin & Bond-Lamberty, 2018; Motesharrei et al., 2016; Collins et al., 2015; Beckage et al., 2018; Donges et al., 2020; Schoenberg et al., 2025）。

この結合において、人間意思決定の政治経済的・選挙制約と物理・経済法則の厳密な保存則を両立させるため、以下の 2 層ハイブリッド構造を採用する：

```mermaid
flowchart LR
    ESM["AOBA 物理・BGC コア\n(3D CRM, EEO 植生, 河川・高潮, CO2/CH4/N2O, 火山/SAI)"]
    ACC["ステップ・日次気候被害積算器\n(T_wb, 湿日>1mm, 極端降水, GPP, 洪水/高潮)"]
    CORE["Layer 1: 保存則厳密 GPU 社会経済コア\nsrc/aoba/socioecon.py\n(GDP, 人口, 移住, Wright 学習, 発言力 W_b, 射影 Π_U)"]
    BOT["Layer 2: ローカル Gemma 国家代表ボット\nsrc/aoba/llm_governance.py\n(年次国内決定 + オンデマンド多ラウンド国際サミット)"]

    ESM -->|"気候場・災害・生態系収量"| ACC
    ACC -->|"年次統計量"| CORE
    CORE -->|"直近 3-5 年国内指標・有権者支持率・大国声明"| BOT
    BOT -->|"政策レバー JSON (税・補助・投資配分・CBAM・SAI)"| CORE
    CORE -->|"射影 Π_U 後の CO2/CH4/N2O・エアロゾル・LULCC・SAI"| ESM
```

第 1 層（`src/aoba/socioecon.py`）は PyTorch テンソル演算により $\mathcal{O}(N_c)$ で全球人口・資本・エネルギー技術・土地面積・埋蔵量・炭素窒素収支を閉包する。第 2 層（`src/aoba/llm_governance.py`）は人口・GDP・エネルギー消費に依存した非対称な発言力 $W_b(t)$ および選挙支持率制約のもとで政策レバーのみを選択する。大気・海洋・陸面状態の保存量は LLM に直接出力させず、すべての政策出力は第 1 層の射影演算子 $\Pi_{\mathcal{U}}$ により物理的実行可能領域へ射影される。

---

## H.2 地図不要な測地球面 $k$-means 国家領域分割

AOBA の非地理規定境界原則を堅持するため、国境マップの読み込みを行わず、SCVT 陸域セル $\mathcal{L} = \{i \mid \text{surf\_type}_i = 1\}$ のみを対象に、人口収容力および地形・海洋障壁重み付き測地球面 $k$-means 法（Du, Faber, & Gunzburger, 1999）を用いて $K = \mathrm{socioecon\_n\_nations}$ 個（$1 \le K \le 32$）の連続国家領域 $\mathcal{N}_b$（$b \in \{0, \dots, K-1\}$）へ分割する。隣接セル対 $(u, v)$ 間の有効測地距離は次式で定義される：

$$
d_{\mathrm{eff}}(u, v) = d_{c}(u, v)\left[1 + \alpha_{\mathrm{ocn}}\,\mathbb{I}_{\mathrm{ocn}}(u, v) + \alpha_{\mathrm{topo}}\,\frac{|z_u - z_v| + \frac{1}{2}(\sigma_u + \sigma_v)}{1000\,\mathrm{m}}\right] \tag{H.1}
$$

ここで $d_c(u,v)$ は SCVT 測地エッジ距離 [km]、$\mathbb{I}_{\mathrm{ocn}}$ は海域通過指標（非陸セル双方で $1$、境界跨ぎで $0.5$、純陸で $0$）、$\alpha_{\mathrm{ocn}} = 12.0$、$\alpha_{\mathrm{topo}} = 4.0$、$z_u, \sigma_u$ は標高および亜格子地形標準偏差 [m] である。陸域以外のセルには領域番号 $-1$ を割り当てる。境界振動を防ぐため、標準設定（`socioecon_recluster_period_yr = 0`）では初期分割国境を固定する（`src/aoba/socioecon.py: partition_scvt_nations`）。

---

## H.3 内生人口動態と質量保存厳密な重力移住

### H.3.1 人口転換と極端気象・食料不足による超過死亡

各陸域セル $i$ の人口 $P_i(t)$ [人] の自然増減率 $r_{\mathrm{nat},i}$ は、1 人当たり実質所得 $y_{\mathrm{pc},i}$ [kUSD yr$^{-1}$] の上昇に伴う出生率低下（KC & Lutz, 2017）、基底死亡率、湿球熱波日数 $D_{\mathrm{hw},i}$ による熱中症超過死亡（Sherwood & Huber, 2010; Xu et al., 2020）、および国家別食料不足率 $F_{\mathrm{def},b}$ による飢饉超過死亡から定まり、指数積分で正値性を保ったまま更新される：

$$
P_i^{\mathrm{nat}}(t + \Delta t) = P_i(t)\,\exp\!\left[\left(b_i(y_{\mathrm{pc},i}) - m_{0,i}(y_{\mathrm{pc},i}) - m_{\mathrm{heat},i}(D_{\mathrm{hw},i}, s_{\mathrm{adapt},i}) - m_{\mathrm{fam},b}(F_{\mathrm{def},b})\right)\Delta t\right] \tag{H.2}
$$

出生率と基底死亡率は 1 人当たり所得の滑らかな単調関数として与えられる：

$$
b_i(y) = 0.011 + \frac{0.024}{1 + (y / 6.5)^{1.2}} \tag{H.3}
$$

$$
m_{0,i}(y) = 0.007 + 0.016\,\exp\!\left(-\frac{y}{4.5}\right) \tag{H.4}
$$

ここで $s_{\mathrm{adapt},i} \in [0, 0.72]$ は適応資本比率から定まる防護係数である。

### H.3.2 階層的 $\mathcal{O}(N_c + K^2)$ 重力移住

移住による人口再配分を 100% 厳密保存かつ計算量 $\mathcal{O}(N_c + K^2)$ で実行するため、国際間移住と国内再配分に階層化する（Xu et al., 2020; Krugman, 1991; Jones & O'Neill, 2016; Benveniste, Oppenheimer, & Fleurbaey, 2020）。国家 $b$ の平均所得・人間気候ニッチ快適度・都市集積指数から魅力度 $\mathcal{A}_b$ を定義し、国家 $a$ から $b$ への一方向移住流 $M_{a \to b} \ge 0$ を次式で評価する：

$$
M_{a \to b} = \mu_{\mathrm{intl}}\,\min(1, \Delta t)\,P_a^{\mathrm{nat}}\,\frac{\max(\mathcal{A}_b - \mathcal{A}_a, 0)}{\mathcal{A}_a + \mathcal{A}_b}\,\exp\!\left(-\frac{D_{ab}}{L_{\mathrm{mig}}}\right)\,\frac{\phi_a + \phi_b}{2} \tag{H.5}
$$

ここで $D_{ab}$ は国家重心間の測地大円距離 [km]、$L_{\mathrm{mig}} = 4500\,\mathrm{km}$、$\phi_a \in (0.1, 1.0]$ は国境政策摩擦係数である。一国の年間総流出量は $0.04\,P_a^{\mathrm{nat}}$ で上限クリップされ、反対称純流入 $\Delta P_{\mathrm{intl},b} = \sum_a M_{a \to b} - \sum_a M_{b \to a}$ は倍精度浮動小数点（`float64`）で総和零を保証する：

$$
\sum_{b=0}^{K-1} \Delta P_{\mathrm{intl},b} = 0 \tag{H.6}
$$

$$
\sum_{i=1}^{N_c} \Delta P_{\mathrm{mig},i} = 0 \tag{H.7}
$$

国内のセル間移動は各国家内の総人口制約 $P_b^{\mathrm{nat}} + \Delta P_{\mathrm{intl},b}$ を保ったままセル魅力度（実質賃金、気候ニッチ、局所集積）に比例して再配分される（`src/aoba/socioecon.py: step_socioecon_annual`）。

---

## H.4 気候損害閉包（非撤回 4 経路）と方法論的根拠

### H.4.1 撤回論文の棄却とレベル損害・資本減耗設計の根拠

分散ラグ累積による恒久的な GDP 成長率ドリフト外挿モデルは、ウズベキスタン（1995–1999 年）の統計異常値と空間自己相関への過敏性により撤回された論文（Kotz, Levermann, & Wenz, 2024, *Nature* 628, 551; 撤回通知 Kotz, Levermann, & Wenz, 2025, *Nature* 648, 764）の方法論的欠陥を有し、温暖化停止後も永続的に負の経済成長ドリフトを生み出す非物理的発散を招く。AOBA HESM では分散ラグ成長率回帰を完全に棄却し、恒久成長率ドリフトを否定して地域生産性レベル損害を実証した Kalkuhl & Wenz (2020) を主軸に、以下の非撤回 4 経路を採用する。

### H.4.2 経路 (i): EEO 直結農業食料供給

各セルの食料供給量 $Y_{\mathrm{ag},i}(t)$ は EEO 植生（`biosphere.py`）の年総一次生産量 $G_i$、根圏有効水分、および施肥効率から算出される：

$$
Y_{\mathrm{ag},i}(t) = A_i\,(f_{\mathrm{crop},i} + 0.35\,f_{\mathrm{past},i})\,y_0\,\left(0.30 + 0.70\frac{G_i}{G_{\mathrm{ref}}}\right)\,\theta_{\mathrm{eff},i}\,\left(1 + 0.55\,\frac{u_{\mathrm{fert},b}}{0.35 + u_{\mathrm{fert},b}}\right) \tag{H.8}
$$

ここで $A_i$ はセル面積 [m$^2$]、$G_i$ は年総一次生産量 [kg C m$^{-2}$ yr$^{-1}$]、$\theta_{\mathrm{eff},i}$ は根圏土壌水分と灌漑強度 $u_{\mathrm{irrig},b}$ による有効水分指数、$u_{\mathrm{fert},b}$ は施肥強度である。

### H.4.3 経路 (ii): 湿球温度による有効労働供給

毎ステップの表面気温 $T_c$ [$^\circ\mathrm{C}$] と相対湿度 $RH$ [%] から Stull (2011) の解析式で湿球温度 $T_{\mathrm{wb},i}$ を診断し、日最高湿球温度 $T_{\mathrm{wb,max},i,d}$ の $35\,^\circ\mathrm{C}$ 熱力学適応限界（Sherwood & Huber, 2010; Lenton et al., 2023）に基づき日次有効労働供給係数 $\ell_{\mathrm{exp},i,d}$ および年平均有効労働供給係数 $L_{\mathrm{eff},i}(t)$ を算出する：

$$
\ell_{\mathrm{exp},i,d} = \frac{1}{1 + \exp\!\left(\dfrac{T_{\mathrm{wb,max},i,d} - 30.0}{1.6}\right)} \tag{H.9}
$$

$$
L_{\mathrm{eff},i}(t) = (1 - 0.55\,s_{\mathrm{adapt},i})\,\overline{\ell_{\mathrm{exp},i}} + 0.55\,s_{\mathrm{adapt},i}\,\max(\overline{\ell_{\mathrm{exp},i}}, 0.35) \tag{H.10}
$$

### H.4.4 経路 (iii): 当年 TFP 生産性レベル乗数 $\Omega_i(t)$

年平均気温 $T_{\mathrm{ann},i}$ の最適気温 $T_{\mathrm{opt}} = 13.0\,^\circ\mathrm{C}$ からの非線形乖離（Burke, Hsiang, & Miguel, 2015 の効率曲率形状を Kalkuhl & Wenz, 2020 のレベル損害スケールに較正）および年間降水日数超過 $\Delta N_{\mathrm{wet},i}^+$（日降水 $> 1\,\mathrm{mm}$）・極端日降水量超過 $\Delta P_{\mathrm{ext},i}^+$（Kotz, Levermann, & Wenz, 2022）を当年レベル損失として統合する：

$$
\Lambda_{T,i}(t) = (1 - 0.45\,s_{\mathrm{adapt},i})\left[\kappa_{T,+}\max(T_{\mathrm{ann},i} - T_{\mathrm{opt}}, 0)^2 + \kappa_{T,-}\max(T_{\mathrm{opt}} - T_{\mathrm{ann},i}, 0)^2\right] \tag{H.11}
$$

$$
\Lambda_{P,i}(t) = 0.085\,\frac{\max(N_{\mathrm{wet},i} - N_{\mathrm{wet},0,i}, 0)}{365.2425} + 0.045\,\min\!\left(\frac{\max(P_{\mathrm{ext},i} - P_{\mathrm{ext},0,i}, 0)}{P_{\mathrm{ext},0,i}},\, 3.0\right) \tag{H.12}
$$

$$
\Omega_i(t) = \mathrm{clamp}\!\left(\frac{1}{1 + \Lambda_{T,i}(t) + \Lambda_{P,i}(t)},\, 0.15,\, 1.0\right) \tag{H.13}
$$

### H.4.5 経路 (iv): 洪水・高潮災害による直接物理資本減耗 $\delta_{\mathrm{clim},i}(t)$

河川流路網（`river_routing.py`）の河道流下超過および沿岸強風高潮指数から物理資本への直接破壊率 $\delta_{\mathrm{clim},i}(t) \in [0, 0.25]$ を算定し、基底減耗率 $\delta_0 = 0.05\,\mathrm{yr}^{-1}$ に加算して物理資本 $K_i(t)$ を更新する：

$$
K_i(t + \Delta t) = \max\!\left[K_i(t)\left(1 - (\delta_0 + \delta_{\mathrm{clim},i}(t))\Delta t\right) + b_{\mathrm{cap},b}\,Y_i(t)\,\Delta t,\, 0\right] \tag{H.14}
$$

ここで $b_{\mathrm{cap},b}$ は国家マクロ予算単体の物理資本投資比率である。

---

## H.5 生産関数・エネルギー技術学習・埋蔵量保存閉包

セル総生産 $Y_i(t)$ は、当年 TFP レベル乗数 $\Omega_i(t)$ を乗じたコブ・ダグラス型生産関数（Nordhaus, 2010）で与えられ、フロンティア全要素生産性 $A_i(t)$ の成長率 $g_{A,i}$ は気候変数に依存せず恒久負成長ドリフトを生じない：

$$
Y_i(t) = 1.35\,\tau_{\mathrm{trade},b}\,\Omega_i(t)\,A_i(t)\,K_i(t)^{\alpha}\left(10^{-9} L_{\mathrm{eff},i}(t) P_i(t)\right)^{\beta} E_{\mathrm{svc},i}(t)^{1-\alpha-\beta} \tag{H.15}
$$

$$
A_i(t+\Delta t) = A_i(t)\exp(g_{A,i}\Delta t) \tag{H.16}
$$

ここで $(\alpha, \beta, 1-\alpha-\beta) = (0.30, 0.56, 0.14)$、$\tau_{\mathrm{trade},b} \le 1$ は `CBAM` 炭素クラブ非加盟および公約不履行ペナルティによる貿易摩擦乗数である。エネルギー設備資本は 4 系統 $g \in \{\text{coal}, \text{oil\_gas}, \text{renewable}, \text{clean\_firm}\}$ で表現され、累積導入容量 $Q_{\mathrm{cum},g}(t)$ に伴う Wright 経験曲線（Way et al., 2022; Acemoglu et al., 2012）により設備単価 $c_g(t)$ が内生的に低下する：

$$
c_g(t) = \max\!\left(c_{0,g}\,f_{\min,g},\; c_{0,g}\left(\frac{Q_{\mathrm{cum},g}(t)}{Q_{\mathrm{cum},g,0}}\right)^{-\beta_g}\right) \tag{H.17}
$$

ここで再生可能電源の学習指数 $\beta_{\mathrm{renewable}} = 0.36$、クリーンベース電源は $\beta_{\mathrm{clean\_firm}} = 0.18$ とする。炭素価格 $\tau_{\mathrm{c},b}$・補助金調整後の実効発電量 $E_{i,g}$ から抽出される化石炭素量は確認埋蔵量 $R_{\mathrm{coal}}(t), R_{\mathrm{oil\_gas}}(t) \ge 0$ の上限を厳格に遵守し、大気 CO<sub>2</sub>・CH<sub>4</sub>・N<sub>2</sub>O・SO<sub>4</sub>・BC・OC および反応性窒素沈着フラックスへ厳密な質量単位換算で供給される：

$$
E_{\mathrm{CO}_2, i}^{\mathrm{flux}} = \frac{10^{12}}{S_{\mathrm{yr}}\,A_i}\,\sum_{g} \epsilon_{\mathrm{CO}_2, g}\,E_{i,g} \tag{H.18}
$$

$$
R_g(t + \Delta t) = \max\!\left(R_g(t) - \sum_{i} \epsilon_{\mathrm{CO}_2, g}\,E_{i,g}\,\Delta t,\, 0\right) \tag{H.19}
$$

---

## H.6 非対称発言力・選挙支持率動態・オンデマンド多ラウンド国際交渉

国際交渉における国家 $b$ の発言力 $W_b(t)$ は人口・GDP・エネルギー消費量の重み付き線形和を `float64` 正規化して定義する（Keohane & Victor, 2011; Barrett, 1994）：

$$
W_b(t) = \frac{\omega_P \dfrac{P_b}{P_{\mathrm{glob}}} + \omega_Y \dfrac{Y_b}{Y_{\mathrm{glob}}} + \omega_E \dfrac{E_b}{E_{\mathrm{glob}}}}{\sum_{j=0}^{K-1}\left(\omega_P \dfrac{P_j}{P_{\mathrm{glob}}} + \omega_Y \dfrac{Y_j}{Y_{\mathrm{glob}}} + \omega_E \dfrac{E_j}{E_{\mathrm{glob}}}\right)}, \qquad \sum_{b=0}^{K-1} W_b(t) = 1 \tag{H.20}
$$

`CBAM` 炭素クラブ（Nordhaus, 2015）および SAI モラトリアム（Weitzman, 2015）は賛成国の発言力総和が発効定足数 $0.55$ 以上となったときに発効する。非加盟国・モラトリアム離脱国・NDC 不履行国に課される国際制裁には大国耐性 $(1 - \beta_{\mathrm{heg}} W_b(t))$（$\beta_{\mathrm{heg}} = 0.65$）を適用する：

$$
\tau_{\mathrm{trade},b} = \left[1 - 0.025\,(1 - C_{\mathrm{NDC},b})(1 - \beta_{\mathrm{heg}} W_b)\right]\max\!\left(0.85,\, 1 - 0.035\,W_{\mathrm{club}}\,(1 - 0.35\,W_b)\right) \tag{H.21}
$$

$$
\mathrm{SAI}_{\mathrm{eff},b} = \mathrm{SAI}_{\mathrm{req},b}\left[1 - 0.85\,W_{\mathrm{ban}}\,(1 - \beta_{\mathrm{heg}} W_b)\right] \tag{H.22}
$$

各国の有権者支持率 $V_b(t) \in [0.05, 0.95]$ は Healy & Malhotra (2009) に従い直近の GDP 成長率 $g_{Y,b}$、食料・エネルギーインフレ $\pi_{\mathrm{tot},b}$、新規炭素増税 $\Delta \tau_{\mathrm{c},b}^+$、および災害資本損壊率 $\delta_{\mathrm{clim},b}$ に反応し、長期的緩和便益を強く割り引く。離散的な政策タイプ（カテゴリカルなペルソナ）は持たず、各内閣の政策選好は連続 3 次元のマンデート重みベクトル $\boldsymbol{\psi}_b(t) = (\psi_{\mathrm{horiz},b},\; \psi_{\mathrm{open},b},\; \psi_{\mathrm{redist},b}) \in [0.05, 0.95]^3$（長期志向・対外開放性・社会再分配）として表現される。平常時は有権者圧力による微小な連続ドリフトが生じ、閾値 $V_b(t) < 0.42$ での政権敗北時には失点要因（インフレ、貿易摩擦、貧困・失業、災害・健康悪化）と乱数揺らぎに応じた連続的な対抗馬シフト $\Delta \boldsymbol{\psi}_b$ が発生する：

$$
V_b(t+1) = 0.45\,V_b(t) + 0.55\,\mathrm{clamp}\!\left(0.58 + 2.2\,g_{Y,b} - 1.6\max(\pi_{\mathrm{tot},b} - 0.04, 0) - 0.004\,\Delta \tau_{\mathrm{c},b}^+ - 2.8\,\delta_{\mathrm{clim},b} + 0.05\,\mathrm{NDC}_b,\, 0.05,\, 0.95\right) \tag{H.23}
$$

ローカル Gemma ボット（空指定時は非ゲート公開モデル `unsloth/gemma-4-E4B-it` を初回のみローカルキャッシュへ自動取得し、不要な画像・音声タワーを CPU 上で解放した上でオフライン PyTorch CUDA / MPS / CPU 推論を実行；任意でローカル GGUF・ローカル HuggingFace ディレクトリ・loopback Ollama も選択可；利用不可・パース失敗時は同一 JSON スキーマの決定論ルールへ無停止フォールバック）は、温暖化や CO<sub>2</sub> の事前語彙を含まない最小限の国内生活・マクロ経済レポート、国際概況（他国数、自国発言力順位、最大陣営シェア、世界平均関税率）、および永続化された複数年の内閣記憶（直近の政策日誌 `cabinet_memory` と官僚機構の検証済み診断アーカイブ `institutional_findings`、任意で次年度への引き継ぎメモ `cabinet_memo` を出力）を受け取る。必要に応じて 9 種の読み取り専用ツール（国内長期統計・財政日誌 `inspect_domestic_macro_and_fiscal`、他国経済・関税・燃料収支・陣営構造を調べる `inspect_foreign_nations_and_trade`、保健・農業・水と土地・電力網・気象・大気放射のアーカイブ群、および必要時招集専用の `call_international_summit`）を呼び出し、AOBA 自身の時系列から複合課題や温暖化・放射不均衡を自律的に検証する。毎年国内周期（`domestic_period_yr = 1`）で中立的財政・貿易・エネルギー・土地利用・バイオ燃料政策ベクトル $\boldsymbol{u}_b$ を提案し、いずれかの国が `call_international_summit` を明示的に呼び出した年のみ多ラウンド国際サミット（第 2 ラウンド以降では発言力 $W_b(t)$ 上位大国の声明と遵守率をプロンプト先頭に優先配置；Abdelnabi et al., 2024; Horton, Filippas, & Manning, 2026; Park et al., 2023; Zheng et al., 2022）を開催する（`cop_period_yr` は単独小国からの連年招集を抑えるクールダウンとして機能）。なお、成層圏エアロゾル注入（SAI）は 1 人当たり GDP の技術実現閾値（5,000 USD 以上）と温暖化発見の両条件を満たす国家のみ実行可能としている。

---

## H.7 ハードコード保存射影器 $\Pi_{\mathcal{U}}$

提案された全政策ベクトル $\boldsymbol{u}_b^{\mathrm{prop}}$ は、年次更新時に次の境界付き単体・変化幅射影器 $\Pi_{\mathcal{U}}$ により実行可能集合へ写像される：

$$
\boldsymbol{u}_b(t) = \Pi_{\mathcal{U}}\!\left(\mathrm{clip}\!\left(\boldsymbol{u}_b^{\mathrm{prop}},\, \boldsymbol{u}_b(t-1) - \Delta\boldsymbol{u}_{\max},\; \boldsymbol{u}_b(t-1) + \Delta\boldsymbol{u}_{\max}\right)\right) \tag{H.24}
$$

5 成分マクロ予算配分 $\boldsymbol{b}_b \in \mathbb{R}^5$（消費・物理資本投資・エネルギー投資・適応投資・気候資金）および 4 系統エネルギー投資配分 $\boldsymbol{w}_{e,b} \in \mathbb{R}^4$ には上下限制約と総和 1 制約を同時満足する厳密二分法ユークリッド射影を適用し、MAML セル土地面積には厳密面積単体保存を適用する：

$$
f_{\mathrm{crop},i} + f_{\mathrm{pasture},i} + f_{\mathrm{nat},i} + f_{\mathrm{lake},i} = 1, \qquad 0 \le f_{\mathrm{irrig},i} \le f_{\mathrm{crop},i} \tag{H.25}
$$

---

## H.8 6 系統電源・地質埋蔵量・水資源枯渇・高齢化・貧困・創発的国際秩序

### H.8.1 地質炭化水素埋蔵量とゼロサム燃料貿易収支

現行地球条件の初期化（`historical_1850` かつ Earth2014 地形使用時）では、石油・ガス（総量 600 Pg C）および石炭（総量 1,000 Pg C）の主要堆積盆地を球面ガウス分布として陸域セルに配分し、非地球条件や古気候プリセットでは標高・平坦度・海岸距離から堆積盆地代理分布を算出する。燃料輸入国の支払額と資源余剰国の輸出レント $B_{\mathrm{fuel},b}$ は厳密にゼロサム保存を満たす：

$$
\sum_{b=1}^{K} B_{\mathrm{fuel},b} = 0, \qquad \sum_{b=1}^{K} R_{\mathrm{og},b}(t) = R_{\mathrm{og,glob}}(t), \qquad \sum_{b=1}^{K} R_{\mathrm{coal},b}(t) = R_{\mathrm{coal,glob}}(t) \tag{H.26}
$$

### H.8.2 気象・水文・系統結合型 6 系統電源定式化

電源構成を石炭、石油・ガス、太陽光 PV、風力、水力、原子力の 6 系統へ拡張する。太陽光 PV は地表下向き短波放射・パネル温度減衰・成層圏エアロゾル減光に応答し、設置面積率 $f_{\mathrm{pv},i}$ が無雪陸面アルベド（可視 0.13、近赤外 0.17）を直接低下させることで放射エネルギー保存下のヒートアイランド昇温を生む。風力はハブ高度風速の 3 乗出力曲線に、水力は河川流量比に応答する：

$$
\begin{aligned}
\eta_{\mathrm{pv},i} &= \mathrm{clip}\!\left(\frac{S_{\downarrow,i}}{195}\,\left[1 - 0.0045\,\max(T_i - 25, 0)\right],\; 0.30,\; 1.45\right), \\
\eta_{\mathrm{wind},i} &= \mathrm{clip}\!\left(\frac{\overline{C_{w,i}}}{C_{w,0,i}},\; 0.20,\; 1.55\right), \qquad
\eta_{\mathrm{hydro},i} = \mathrm{clip}\!\left(\frac{Q_{\mathrm{riv},i}}{Q_{0,i}},\; 0.10,\; 1.30\right)
\end{aligned} \tag{H.27}
$$

原子力は確率的なランダム事故を用いず、1 人当たり GDP 2,500 USD の産業成熟閾値、平坦な Wright 学習指数（$\beta = 0.06$）、高債務国での金利による資本費効率低下、河川高温・渇水時の内陸冷却水出力制限、および変動性再エネ比率が高い電力系統での調整電源価値により記述する：

$$
\eta_{\mathrm{nuc},i} = \mathrm{clip}\!\left(1 - 0.35\,(1 - m_{\mathrm{coast},i})\,\mathrm{clip}\!\left(\frac{T_i - 22}{10}, 0, 1\right)\left(1 - a_{w,i}\right) - 0.15\,\mathrm{clip}\!\left(\frac{T_{\mathrm{wb,max},i} - 29}{5}, 0, 1\right),\; 0.45,\; 1.0\right) \tag{H.28}
$$

ここで $m_{\mathrm{coast},i} \in \{0, 1\}$ は沿岸フラグ、$a_{w,i} \in [0.18, 1]$ は水供給充足率である。実効電力サービス $E_{\mathrm{svc},i}$ には変動性電源比率 $s_{\mathrm{vre},i}$ による系統出力抑制を乗じる：

$$
E_{\mathrm{svc},i} = \frac{\sum_{j=1}^{6} E_{\mathrm{real},i,j}}{1 + 0.38\,\left[\max\!\left(s_{\mathrm{vre},i} - 0.45 - 0.25\,u_{\mathrm{clean},b},\; 0\right)\right]^2} \tag{H.29}
$$

### H.8.3 農地拡大微気候・水資源枯渇・3 世代高齢化・貧困・5 経路健康度

過度な森林伐採・プランテーション拡大（自然植生被覆率 $f_{\mathrm{nat},i} < 0.28$）は土壌侵食および局地蒸発散低下を通じて農収持続係数 $\lambda_{\mathrm{land},i} = 0.72 + 0.28\,\mathrm{clip}(f_{\mathrm{nat},i}/0.28, 0, 1)$ を引き下げ、河川および不圧帯水層からの灌漑取水は死貯留 15 mm を下限として質量保存下に枯渇する。人口動態は年少（0–14 歳）・生産年齢（15–64 歳）・高齢（65 歳以上）の 3 コーホート単体 $(s_{y,b}, s_{w,b}, s_{e,b})$ で更新し、老年従属人口比率 $D_{65+,b} = s_{e,b}/s_{w,b}$ が公的年金支出を駆動する：

$$
s_{y,b} + s_{w,b} + s_{e,b} = 1, \qquad H_{\mathrm{pub},b} = \mathrm{clip}\!\left(94 - G_{\mathrm{med},b} - G_{\mathrm{nut},b} - G_{\mathrm{wat},b} - G_{\mathrm{ap},b} - G_{\mathrm{wb},b},\; 5,\; 99\right) \tag{H.30}
$$

ここで $H_{\mathrm{pub},b}$ は医療衛生、栄養、水不足、PM2.5 大気汚染、湿球熱負荷を統合した公衆衛生指標であり、既定の国内報告書には内訳や温暖化関連語彙を一切含めない。貧困率 $P_{\mathrm{pov},b}$ は可処分所得、社会保障移転率、失業率、消費者物価上昇率、食料不足および災害損壊率から算出する：

$$
P_{\mathrm{pov},b} = \mathrm{clip}\!\left(68\exp\!\left(-\frac{y_{\mathrm{disp},b}}{2.6} - 7.5\,u_{\mathrm{soc},b} - 4.5\,u_{\mathrm{he},b}\right) + 28\,d_{\mathrm{food},b} + 45\,u_{\mathrm{unemp},b} + 18\,\max(\pi_{c,b} - 0.04, 0) + 35\,\delta_{\mathrm{clim},b},\; 1,\; 80\right) \tag{H.31}
$$

### H.8.4 個別国の外交同調・二国間市場統合と食料・バイオ燃料配分

国際秩序に対する離散的な状態ラベルや切り替え規則は設けず、各国が毎回の複数ラウンド交渉（最大 $R_{\max}$ ラウンド、連続ラウンドの数値差 $< 0.015$ かつ離散選択一致時に早期収束）において独立に選択する同調相手国 $a_b \in \{-1, 0, \dots, K-1\}$（$-1$ は独立）、制度開放・同調強度 $\theta_b \in [0, 1]$、および関税上限公約 $\tau^{\mathrm{cap}}_b$ から連続的な二国間制度統合度 $\sigma_{bm} \in [0, 1]$ を構成する。同調連鎖に循環が生じる場合は経済発言力 $W_m$ 最大国をブロック主導国 $h(b)$ とする。国際信頼度 $T_{\mathrm{glob}} \in [0.02, 0.98]$ の時間発展は経済発言力加重平均の市場統合度 $\overline{I}_{\mathrm{mkt}}$、NDC 遵守率 $\overline{c}$、資金拠出 $\overline{u}_{\mathrm{fin}}$、平均二国間関税率 $\bar{\tau}$、一方的 SAI 展開 $P_{\mathrm{sai}}$、および低信頼時の原子力拡大摩擦 $P_{\mathrm{nuc}}$ に連続的に依存する：

$$
\frac{dT_{\mathrm{glob}}}{dt} = 0.085(\overline{I}_{\mathrm{mkt}} - 0.25) + 0.045(\overline{c} - 0.70) + 1.8\,\overline{u}_{\mathrm{fin}} - 0.34\,\max(\bar{\tau} - 0.08, 0) - P_{\mathrm{sai}} - P_{\mathrm{nuc}} \tag{H.32}
$$

他国が最大経済発言力国へ強く同調すれば実質的な単一市場・政策調和ブロック（事実上の世界政府）が形成され、互恵的関税上限と資金拠出が広がれば水平的協調が、高関税と孤立選択が続けば断片化と安全保障負担増が、個別の意思決定のみから創発する。国境を越える気候・財政移転 $F_{\mathrm{net},b}$ は二国間統合度 $\sigma_{jm}$ に沿って厳密なゼロサム保存を満たす：

$$
\sum_{b=1}^{K} F_{\mathrm{net},b} = 0 \tag{H.33}
$$

さらに各国政府は MAML 耕作地被覆率 $f_{\mathrm{crop},i}$ のうちバイオ燃料作物へ割り当てる比率 $\phi_{\mathrm{bio},b} \in [0, 0.60]$ を決定し、食料生産と化石燃料輸入代替のトレードオフおよび森林開墾時の土地利用炭素放出を結合する：

$$
f_{\mathrm{food},i} = (1 - \phi_{\mathrm{bio},b})\,f_{\mathrm{crop},i}, \qquad f_{\mathrm{bio},i} = \phi_{\mathrm{bio},b}\,f_{\mathrm{crop},i}, \qquad E_{\mathrm{bio},i} = A_i\,f_{\mathrm{bio},i}\,Y_{\mathrm{bio},0}\,g_{\mathrm{crop},i} \tag{H.34}
$$

ここで $Y_{\mathrm{bio},0} = 1.4 \times 10^{-11}\ \mathrm{EJ\ m^{-2}\ yr^{-1}}$ は基準バイオエネルギー収率、$g_{\mathrm{crop},i}$ は GPP・土壌水分・灌漑・施肥・熱ストレス・過雨・森林伐採持続係数の積である。

---

## H.9 文献対応表（有効 76 編＋撤回反面教師記録 2 編）

| カテゴリ | 文献 | AOBA HESM 実装・数理定式化における役割 | 対応コード / 式 |
|---|---|---|---|
| HESM 結合設計 | Calvin & Bond-Lamberty (2018) | 双方向オンライン結合枠組み・境界整合原則 | §H.1, `coupled_model.py` |
| HESM 結合設計 | Motesharrei et al. (2016) | 人口・資源制約と地球システム双方向閉包 | §H.1, `socioecon.py` |
| HESM 結合設計 | Collins et al. (2015) | ESM カプラー内 LULCC・排出双方向接続 | §H.1, `coupled_model.py` |
| HESM 結合設計 | Beckage et al. (2018) | 極端事象知覚から気候政策への社会的フィードバック | §H.6, `llm_governance.py` |
| HESM 結合設計 | Donges et al. (2020) | 生物物理圏–代謝経済–政治文化層の階層分離 | §H.1, `socioecon.py` |
| HESM 結合設計 | Schoenberg et al. (2025) | フィードバック駆動型非最適化人間–気候統合 | §H.1, §H.5 |
| マクロ・技術・空間 | Nordhaus (2010) | 多地域生産関数・資本蓄積・排出強度定式化 | Eqs. (H.14)–(H.15) |
| マクロ・技術・空間 | Acemoglu et al. (2012) | 炭素税とクリーン補助金による指向性技術転換 | `socioecon.py` |
| マクロ・技術・空間 | Way et al. (2022) | 累積導入容量による Wright 経験曲線コスト低下 | Eq. (H.17) |
| マクロ・技術・空間 | Du, Faber, & Gunzburger (1999) | 重み付き球面測地 $k$-means 連続国家領域分割 | Eq. (H.1) |
| 人口・ニッチ・移住 | KC & Lutz (2017) | 1人当たり所得上昇に伴う内生人口転換 | Eqs. (H.2)–(H.4) |
| 人口・ニッチ・移住 | Xu et al. (2020) | 人間気候ニッチ（居住好適温度帯・極端高温回避） | Eqs. (H.2), (H.5) |
| 人口・ニッチ・移住 | Lenton et al. (2023) | 湿球熱ストレス適応限界と人的脆弱性評価 | Eqs. (H.9)–(H.10) |
| 人口・ニッチ・移住 | Jones & O'Neill (2016) | 空間明示的重力移住の測地距離減衰定式化 | Eq. (H.5) |
| 人口・ニッチ・移住 | Benveniste et al. (2020) | 国境政策摩擦係数による国際移住制限結合 | Eq. (H.5) |
| 人口・ニッチ・移住 | Krugman (1991) | 収穫逓増・都市集積経済による移住吸引項 | Eq. (H.5) |
| 非撤回気候損害 | Sherwood & Huber (2010) | $T_{\mathrm{wb}} \to 35\,^\circ\mathrm{C}$ 有効労働供給限界 | Eqs. (H.9)–(H.10) |
| 非撤回気候損害 | Kalkuhl & Wenz (2020) | 恒久成長率ドリフト否定・地域生産性レベル損害 | Eqs. (H.11), (H.13) |
| 非撤回気候損害 | Burke, Hsiang, & Miguel (2015) | $13\,^\circ\mathrm{C}$ 最適気温周りの非線形レベル効率曲率形状のみ参照 | Eq. (H.11) |
| 非撤回気候損害 | Kotz, Levermann, & Wenz (2022) | 降水日数（$>1\,\mathrm{mm}$）と極端日降水レベル阻害 | Eq. (H.12) |
| 国際交渉・選挙政治 | Nordhaus (2015) | `CBAM` 炭素クラブ・定足数・非加盟国関税摩擦 | Eq. (H.21) |
| 国際交渉・選挙政治 | Barrett (1994) | 自己拘束的国際環境協定の協調・離脱誘因 | `llm_governance.py` |
| 国際交渉・選挙政治 | Keohane & Victor (2011) | 非対称大国レジーム複合体・大国制裁耐性 | Eqs. (H.20)–(H.22) |
| 国際交渉・選挙政治 | Weitzman (2015) | 一方的 SAI の Free-Driver 外部性とモラトリアム投票 | Eq. (H.22) |
| 国際交渉・選挙政治 | Healy & Malhotra (2009) | 選挙支持率関数と事前防災の割引効果 | Eq. (H.23) |
| LLM 経済・交渉エージェント | Horton, Filippas, & Manning (2026) | 経済政策選好を持つ *Homo Silicus* 設計 | `llm_governance.py` |
| LLM 経済・交渉エージェント | Park et al. (2023) | 記憶バッファ・状態一貫性を保つ生成エージェント | `llm_governance.py` |
| LLM 経済・交渉エージェント | Abdelnabi et al. (2024) | 複数ステークホルダー非対称 2 ラウンド LLM 交渉 | `llm_governance.py` |
| LLM 経済・交渉エージェント | Zheng et al. (2022) | 二層政策設計（国家代表 × 空間経済応答） | §H.1, `llm_governance.py` |
| 海洋微生物ループ | Hansell (2013) | 全球 DOM インベントリと超難分解 DOC 診断値 | §H.10, `ocean_bgc.py` |
| 海洋微生物ループ | Letscher & Moore (2015) | DOP・DON の DOC に対する選択的無機化 | Eq. (H.36), `ocean_bgc.py` |
| 海洋微生物ループ | Letscher et al. (2015) | SLDOM/SRDOM 沈み込み輸送と UV 光退色 | Eq. (H.36), `ocean_bgc.py` |
| 海洋微生物ループ | Zakem et al. (2018) | 2 段階硝化（`AOA`/`NOB`）・$R^*$・第一次亜硝酸極大 | Eq. (H.38), `ocean_bgc.py` |
| 海洋微生物ループ | Zakem et al. (2025) | 緩慢好栄養細菌と微小動物プランクトン捕食排除 | Eq. (H.37), `ocean_bgc.py` |
| 海洋微生物ループ | Azam et al. (1983) | 溶存有機物滲出・再無機化の微生物ループ経路 | §H.10, `ocean_bgc.py` |
| 海洋微生物ループ | Aumont et al. (2015) | PISCES における摂餌漏れ・DOM 分配・BGC 閉包 | §H.10, `ocean_bgc.py` |
| 土壌微生物・菌根共生 | Cotrufo et al. (2013) | MEMS 微生物死骸の粘土結合 MAOM 安定化 | Eq. (H.41), `land_carbon.py` |
| 土壌微生物・菌根共生 | Wieder et al. (2014) | 逆ミカエリス・メンテン型微生物分解速度論 | Eq. (H.41), `land_carbon.py` |
| 土壌微生物・菌根共生 | Wieder et al. (2015) | MIMICS 温度感応型 $r$/$K$ 微生物ギルド枠組み | Eq. (H.41), `land_carbon.py` |
| 土壌微生物・菌根共生 | Sulman et al. (2014) | CORPSE 根圏プライミングと粘土物理保護 | Eq. (H.40), `land_carbon.py` |
| 土壌微生物・菌根共生 | Kyker-Snowman et al. (2020) | MIMICS-CN v1.0 炭素–窒素化学量論と過剰呼吸 | §H.11, `land_carbon.py` |
| 土壌微生物・菌根共生 | Phillips et al. (2013) | 菌根関連養分経済（MANE）枠組み | §H.11, `land_carbon.py` |
| 土壌微生物・菌根共生 | Brzostek et al. (2014) | FUN 2.0 における 5 経路並列抵抗窒素獲得コスト | Eq. (H.39), `land_carbon.py` |
| 土壌微生物・菌根共生 | Steidinger et al. (2019) | 気候制御下での AM・ECM 森林優占分布の創発 | Eq. (H.40), `biosphere.py` |
| 陸域 C–N–P 循環 | Wang et al. (2010) | CASA-CNP 地球化学リン貯蔵庫とホスファターゼ無機化 | Eqs. (H.42)–(H.43), `land_carbon.py` |
| 陸域 C–N–P 循環 | Yang et al. (2014) | CLM-CNP 吸脱着平衡と熱帯葉内リン制限 | Eqs. (H.42)–(H.44), `biosphere.py` |
| 海洋魚類・漁業経済 | Carozza et al. (2016) | BOATS 連続魚類サイズスペクトル動態 | Eq. (H.45), `marine_fish.py` |
| 海洋魚類・漁業経済 | Carozza et al. (2017) | 非対称アレニウス活性化エネルギー（$E_m > E_g$） | Eq. (H.46), `marine_fish.py` |
| 海洋魚類・漁業経済 | Petrik et al. (2019) | FEISTY 表層・大型表層・底生魚類ギルド結合 | §H.13, `marine_fish.py` |
| 海洋魚類・漁業経済 | Petrik et al. (2020) | 底生–表層結合と大陸棚–海盆魚類現存量 | §H.13, `marine_fish.py` |
| 海洋魚類・漁業経済 | Guiet et al. (2024) | BOATSv2 離岸距離・水深依存漁業コストと船団 | Eq. (H.48), `marine_fish.py` |
| 海洋魚類・漁業経済 | Deutsch et al. (2015) | 代謝酸素指標 $\Phi$ と好気生息域圧縮 | Eq. (H.47), `marine_fish.py` |
| 海洋魚類・漁業経済 | Bianchi et al. (2021) | 高速沈降魚類糞粒による炭素輸出ポンプ | Eq. (H.48), `marine_fish.py` |
| 海洋魚類・漁業経済 | Galbraith et al. (2017) | 気候・魚価変動に対する全球漁船団の生物経済応答 | Eq. (H.48), `marine_fish.py` |
| 海洋魚類・漁業経済 | Scherrer & Galbraith (2020) | MSY 漁獲規制と能力増強補助金の対比 | Eq. (H.48), `llm_governance.py` |
| 海洋魚類・漁業経済 | Pinsky et al. (2018) | 海洋温暖化に伴う EEZ 跨ぎ魚類資源の極方向移動 | §H.13, §H.17, `llm_governance.py` |
| 陸域野生動物・畜産 | Harfoot et al. (2014) | 機能ギルド構造とホリング II 型捕食 | Eq. (H.50), `terrestrial_fauna.py` |
| 陸域野生動物・畜産 | Brown et al. (2004) | 代謝生態学理論（MTE）による $M^{3/4}$ スケーリング | Eq. (H.49), `terrestrial_fauna.py` |
| 陸域野生動物・畜産 | Pachzelt et al. (2013) | 決定論的 Illius–O'Connor 脂肪貯蔵生理 | Eq. (H.50), `terrestrial_fauna.py` |
| 陸域野生動物・畜産 | Pachzelt et al. (2015) | 草食動物とサバンナ植生–火災フィードバック | §H.14, `terrestrial_fauna.py` |
| 陸域野生動物・畜産 | Archibald & Hempson (2016) | 草食動物と SPITFIRE 火災レジームの燃料競合 | §H.14, `terrestrial_fauna.py` |
| 陸域野生動物・畜産 | Wolf et al. (2017) | 乾物摂取量（DMI）質量閉包と家畜 CH<sub>4</sub> 排出 | Eq. (H.51), `socioecon.py` |
| 陸域野生動物・畜産 | Chang et al. (2021) | 所得・研究開発駆動の家畜飼料変換効率改善 | Eq. (H.51), `socioecon.py` |
| 棚氷空洞・氷山 | Reese et al. (2018) | PICO 5 ボックス棚氷下循環と底面融解 | Eqs. (H.52)–(H.53), `icesheet.py` |
| 棚氷空洞・氷山 | Martin & Adcroft (2010) | 10 粒径クラス漂流氷山・抵抗力学・融解フラックス | Eq. (H.54), `icebergs.py` |
| モードエアロゾル (MAM4) | Liu et al. (2012) | 3 モード 2 モーメント対数正規エアロゾル枠組み | Eq. (H.56), `aerosols.py` |
| モードエアロゾル (MAM4) | Liu et al. (2016) | 疎水性一次炭素第 4 モードと 8 単分子層老化 | Eq. (H.55), `aerosols.py` |
| 深層地下水・ダム | Hanasaki et al. (2006) | 貯水容量比荷重の月次ダム放流規則 | Eq. (H.59), `river_routing.py` |
| 深層地下水・ダム | Hanasaki et al. (2018) | H08 における再生可能・化石深層帯水層の分離 | Eq. (H.57), `river_routing.py` |
| 深層地下水・ダム | Wada et al. (2014) | 部門別の消費蒸発散と還元流量の配分 | Eq. (H.57), `river_routing.py` |
| 深層地下水・ダム | de Graaf et al. (2019) | 帯水層低下に伴う環境流量・基底流出停止閾値 | Eq. (H.58), `river_routing.py` |
| 深層地下水・ダム | Munia et al. (2018) | 国際河川水ストレス `NNN/SNN/SNS/SSS` 分類 | Eq. (H.60), `river_routing.py` |
| 貿易・重要鉱物 | Eaton & Kortum (2002) | リカード型構造重力貿易シェアと価格指数 | Eq. (H.61), `socioecon.py` |
| 貿易・重要鉱物 | Anderson & van Wincoop (2003) | 多国間貿易抵抗の不動点正規化 | Eq. (H.62), `socioecon.py` |
| 貿易・重要鉱物 | Janssens et al. (2020) | 農産物貿易開放と輸出禁止による飢饉増幅 | §H.17, `socioecon.py` |
| 貿易・重要鉱物 | Shi et al. (2025) | 重要鉱物制約・都市鉱山ストック・リサイクル閉包 | Eq. (H.63), `socioecon.py` |
| 撤回隔離アーカイブ（較正使用禁止） | Kotz, Levermann, & Wenz (2024 / 撤回通知 2025) | `[RETRACTED — DO NOT CITE FOR CALIBRATION]` ウズベキスタン 1995–1999 異常値・空間自己相関敏感性により撤回。AOBA では分散ラグ成長率回帰を全面棄却した否定的根拠としてのみ言及 | §H.4.1（実装コードでの引用・使用は禁止） |

---

## H.10 海洋微生物ループ・非レッドフィールド DOM・2 段階硝化（テーマ G）

溶存有機物（DOM）は全球海洋で約 662 Pg C を保持し、海洋生物現存量の 200 倍以上に達する（Hansell, 2013）。`src/aoba/ocean_bgc.py`（`enable_marine_microbial_loop`）は、植物プランクトン滲出および動物プランクトン摂餌漏れを無機栄養塩へ即時還元する代わりに（Azam et al., 1983; Aumont et al., 2015）、準易分解（`doc_sl`, `don_sl`, `dop_sl`）および準難分解（`doc_sr`, `don_sr`）貯蔵庫と 4 つの原核生物ギルド—易分解 DOM 従属栄養細菌（$B_{\mathrm{het,L}}$）、中層緩慢好栄養細菌（$B_{\mathrm{het,SL}}$; Zakem et al., 2025）、アンモニア酸化古細菌（$B_{\mathrm{AOA}}$）、亜硝酸酸化細菌（$B_{\mathrm{NOB}}$; Zakem et al., 2018）—を明示的に解く。超難分解 DOC 背景値（約 $41\,\mathrm{mmol\,C\,m^{-3}}$）は長期スピンアップドリフトを防ぐため診断量として保持する。

```mermaid
flowchart LR
    EX["滲出・摂餌漏れ\n(易分解 0.62 | SLDOM 0.30 | SRDOM 0.08)"]
    SR["SRDOM (C:N = 18)\nUV/PAR 光退色"]
    SL["SLDOM (C:N = 12, N:P = 16)\nP/N 選択的分解"]
    HL["B_het,L (易分解細菌)\n微小動物捕食"]
    HSL["B_het,SL (緩慢好栄養細菌)\n中層再無機化"]
    NIT["2 段階硝化\nAOA: NH4+ -> NO2- (+ N2O)\nNOB: NO2- -> NO3-"]
    ALK["厳密閉包\ndDIC, dO2, dAlk = +dNH4 - dNO2 - dNO3"]

    EX --> SR
    EX --> SL
    EX --> HL
    SR -->|"光退色"| SL
    SR --> HSL
    SL --> HSL
    SL -->|"選択分解"| ALK
    HL --> NIT
    HSL --> NIT
    NIT --> ALK
```

細菌成長効率（BGE）は呼吸エネルギー需要が生合成より急速に増加するため、海水温 $T$ [K] の上昇とともに低下する：

$$
\mathrm{BGE}(T) = \mathrm{clamp}\!\left(\frac{\mathrm{BGE}_0}{1 + \gamma_B\,\exp\!\left[\dfrac{E_r}{R_g}\left(\dfrac{1}{T_0} - \dfrac{1}{T}\right)\right]},\; 0.03,\; \mathrm{BGE}_0\right) \tag{H.35}
$$

ここで $\mathrm{BGE}_0 = 0.35$、$\gamma_B = 1.0$、$E_r = 3.0 \times 10^4\,\mathrm{J\,mol^{-1}}$、$T_0 = 293.15\,\mathrm{K}$、$R_g$ は普遍気体定数である。

有光層では紫外線・光合成有効放射（PAR）が炭素・窒素を厳密保存したまま準難分解 DOM を準易分解 DOM へ光退色させる。さらに細胞外酵素がリンと窒素を炭素より優先的に切断するため（$\tau_{\mathrm{DOP}} = 90\,\mathrm{d} < \tau_{\mathrm{DON}} = 180\,\mathrm{d} < \tau_{\mathrm{DOC}} = 365\,\mathrm{d}$; Letscher & Moore, 2015; Letscher et al., 2015）、深層へ輸出される DOM は炭素過多となる：

$$
\begin{aligned}
f_{\mathrm{photo}} &= 1 - \exp\!\left[-k_{\mathrm{photo}}\,\frac{\mathrm{PAR}}{\mathrm{PAR} + \mathrm{PAR}_{\mathrm{ref}}}\,\Delta t_d\right], \\
f_{\mathrm{clv},X} &= 1 - \exp\!\left[-k_{\mathrm{clv},X}\,f_T(T)\,\Delta t_d\right], \qquad X \in \{\mathrm{DOP}, \mathrm{DON}, \mathrm{DOC}\}
\end{aligned} \tag{H.36}
$$

ここで $k_{\mathrm{photo}} = 0.008\,\mathrm{d^{-1}}$、$\mathrm{PAR}_{\mathrm{ref}} = 20.0\,\mathrm{W\,m^{-2}}$、$\Delta t_d$ は時間ステップ [日]、$f_T(T)$ はアレニウス温度係数である。

緩慢好栄養細菌（$B_{\mathrm{het,SL}}$）は細胞化学量論 $\mathrm{C:N}_B = 5.5$ を保って準易分解・準難分解炭素を摂取し、微小動物プランクトンからの強い捕食排除（$g_{\mathrm{SL}} = 1.25\,g_{\mathrm{mz}}$; Zakem et al., 2025）を受けるため、表層での DOC 蓄積と中層での再無機化が創発する：

$$
k_{\mathrm{up},SL} = \frac{V_{\max,SL}\,f_T\,B_{C,SL}}{[\mathrm{DOC}_{\mathrm{SL}}] + K_{\mathrm{SL}}}, \qquad
k_{\mathrm{up},SR} = \frac{V_{\max,SL}\,\eta_{SR}\,f_T\,B_{C,SL}}{[\mathrm{DOC}_{\mathrm{SR}}] + K_{\mathrm{SR}}}, \qquad
g_{\mathrm{mz}} = g_0 + g_Z\,Z \tag{H.37}
$$

ここで $V_{\max,SL} = 0.65\,\mathrm{d^{-1}}$、$\eta_{SR} = 0.15$、$K_{\mathrm{SL}} = 3.0\,\mathrm{mmol\,C\,m^{-3}}$、$K_{\mathrm{SR}} = 15.0\,\mathrm{mmol\,C\,m^{-3}}$、$Z$ は動物プランクトン窒素現存量である。

2 段階硝化は AOA によるアンモニア酸化と NOB による亜硝酸酸化を分離し（Zakem et al., 2018）、NOB の強い光阻害（$I_{\mathrm{NOB}} = 0.6 < I_{\mathrm{AOA}} = 3.5\,\mathrm{W\,m^{-2}}$）と鉄制限によって第一次亜硝酸極大を再現するとともに、貧酸素水塊での N<sub>2</sub>O 生成とアルカリ度厳密保存を閉包する：

$$
\begin{aligned}
k_{\mathrm{AOA}} &= \frac{V_{\max,\mathrm{AOA}}\,f_T\,f_{\mathrm{O}_2}\,f_{I,\mathrm{AOA}}\,B_{\mathrm{AOA}}}{[\mathrm{NH}_4^+] + K_{\mathrm{NH}_4}}, \qquad
k_{\mathrm{NOB}} = \frac{V_{\max,\mathrm{NOB}}\,f_T\,f_{\mathrm{O}_2}\,f_{I,\mathrm{NOB}}\,f_{\mathrm{Fe}}\,B_{\mathrm{NOB}}}{[\mathrm{NO}_2^-] + K_{\mathrm{NO}_2}}, \\
y_{\mathrm{N}_2\mathrm{O}} &= \mathrm{clamp}\!\left(\alpha_0 + \frac{\alpha_1}{[\mathrm{O}_2] + K_{\mathrm{N}_2\mathrm{O}}},\; 0,\; 0.15\right), \qquad
\Delta \mathrm{Alk} = \Delta[\mathrm{NH}_4^+] - \Delta[\mathrm{NO}_2^-] - \Delta[\mathrm{NO}_3^-]
\end{aligned} \tag{H.38}
$$

ここで $\alpha_0 = 5 \times 10^{-4}$、$\alpha_1 = 0.08\,\mathrm{mmol\,O_2\,m^{-3}}$、$K_{\mathrm{N}_2\mathrm{O}} = 5.0\,\mathrm{mmol\,O_2\,m^{-3}}$ である。

---

## H.11 形質ベース土壌微生物群集（`MIMICS-CN`/`CORPSE`）と `FUN 2.0` 菌根経済（テーマ F）

植生機能型（PFT）を規定せずに受動的 1 次分解モデルを置換するため、`src/aoba/land_carbon.py`（`enable_explicit_soil_microbes`）は代謝性・構造性リター（`LIT_m`, `LIT_s`）、細菌型好栄養ギルド（`MIC_r`）、糸状菌型貧栄養ギルド（`MIC_K`）、粘土保護鉱物結合有機物（`SOM_p`）、化学的難分解有機物（`SOM_c`）、および可給態有機物（`SOM_a`）の炭素・窒素対プールを追跡する（Cotrufo et al., 2013; Wieder et al., 2014, 2015; Kyker-Snowman et al., 2020）。植物の窒素獲得は `FUN 2.0`（Phillips et al., 2013; Brzostek et al., 2014）に従い、アーバスキュラー菌根（AM）と外生菌根（ECM）の共生比率 $f_{\mathrm{ECM}} \in [0.01, 0.99]$ を気候と土壌化学量論から自律的に創発させる（Steidinger et al., 2019）。

```mermaid
flowchart LR
    NPP["植物 NPP・根滲出\n(C_acq * F_N,uptake)"]
    FUN["FUN 2.0 並列抵抗網\n(AM, ECM, 根, 再転流, BNF)"]
    LIT["リター供給\n(LIT_m・LIT_s)"]
    MIC["微生物ギルド\n(MIC_r 細菌 | MIC_K 糸状菌)"]
    SOM["SOM プール\n(SOM_p 粘土 MAOM | SOM_c 難分解 | SOM_a 可給態)"]
    NMIN["無機態 N・従属栄養 CO2\n(厳密 C・N 閉包)"]

    NPP --> FUN
    FUN -->|"ECM 有機態採掘"| SOM
    FUN -->|"滲出プライミング"| SOM
    LIT --> MIC
    MIC -->|"死骸 (f_phys 粘土)"| SOM
    SOM -->|"脱着・プライミング"| MIC
    MIC --> NMIN
```

植物の統合窒素獲得炭素コスト $\mathcal{C}_{\mathrm{acq}}$ [kg C (kg N)$^{-1}$] は 5 つの並列経路から計算される（Brzostek et al., 2014）：

$$
\frac{1}{\mathcal{C}_{\mathrm{acq}}} = \frac{1 - f_{\mathrm{ECM}}}{R_{\mathrm{AM}}(N_{\mathrm{min}})} + \frac{f_{\mathrm{ECM}}}{R_{\mathrm{ECM}}(N_{\mathrm{SOM},c}, N_{\mathrm{min}})} + \frac{1}{R_{\mathrm{root}}(N_{\mathrm{min}}, C_{\mathrm{root}})} + \frac{1}{R_{\mathrm{resorb}}(N_{\mathrm{leaf}})} + \frac{1}{R_{\mathrm{BNF}}(T_{\mathrm{soil}})} \tag{H.39}
$$

ここで $R_{\mathrm{AM}}$、$R_{\mathrm{ECM}}$、$R_{\mathrm{root}}$、$R_{\mathrm{resorb}}$、$R_{\mathrm{BNF}}$ はそれぞれ AM 菌根、難分解 $N_{\mathrm{SOM},c}$ を採掘する ECM 菌根、直接根吸収、落葉前再転流、および生物的窒素固定の比炭素抵抗である。

局所の ECM 優占度は限界コスト勾配に沿って進化し、菌根・根滲出炭素は `CORPSE` 根圏プライミング乗数を通じて非保護有機物分解を加速する（Sulman et al., 2014; Steidinger et al., 2019）：

$$
\frac{\partial \mathcal{C}_{\mathrm{acq}}}{\partial f_{\mathrm{ECM}}} = -\mathcal{C}_{\mathrm{acq}}^2\left(\frac{1}{R_{\mathrm{ECM}}} - \frac{1}{R_{\mathrm{AM}}}\right), \qquad
m_{\mathrm{prime}} = 1 + \mathrm{clamp}\!\left(\gamma_{\mathrm{prime}}\,\frac{\Delta C_{\mathrm{myc}}}{\Delta t_{\mathrm{yr}}},\; 0,\; 2.5\right) \tag{H.40}
$$

ここで $\Delta C_{\mathrm{myc}}$ はステップあたりの菌根炭素投資 [kg C m$^{-2}$]、$\gamma_{\mathrm{prime}}$ はプライミング係数である。

リターおよび可給態 SOM から細菌（$\mathrm{MIC}_r$）・糸状菌（$\mathrm{MIC}_K$）への基質摂取は逆ミカエリス・メンテン酵素速度論で支配され、表層粘土含有率 $f_{\mathrm{clay}}$ が物理的 MAOM 安定化率を決定する（Cotrufo et al., 2013; Wieder et al., 2014, 2015）：

$$
\begin{aligned}
r_g &= V_{\max,g}\,E_{\mathrm{env}}\,\frac{C_{\mathrm{MIC},g}}{K_{m,g} + C_{\mathrm{MIC},g}}, \qquad g \in \{r, K\}, \\
f_{\mathrm{phys}} &= \mathrm{clamp}\!\left(0.15 + 0.65\,f_{\mathrm{clay}},\; 0.15,\; 0.80\right)
\end{aligned} \tag{H.41}
$$

ここで $E_{\mathrm{env}}$ は $Q_{10}$ 温度・土壌水分・凍結因子の積である。すべての炭素・窒素プールは厳密指数輸送と Kahan 補償加算で更新される。

---

## H.12 陸域リン（`C–N–P`）循環と熱帯葉内共制限（テーマ E.1）

強く風化した熱帯土壌では窒素が十分でも岩石由来のリンが一次生産力および CO<sub>2</sub> 肥沃化効果を制約する（`CASA-CNP`, Wang et al., 2010; `CLM-CNP`, Yang et al., 2014）。`enable_land_phosphorus` 有効時、`src/aoba/land_carbon.py` は植生（`p_leaf`, `p_root`, `p_wood`）、有機態（`p_lit_fast`, `p_lit_slow`, `p_soil`）、および 4 つの地球化学プール—溶存態（`p_sol`）、交換性不安定吸着態（`p_lab`）、鉄・アルミニウム酸化物結合二次態（`p_sec`）、閉塞態（`p_occ`）—を保持する。

```mermaid
flowchart LR
    EXT["岩石風化・ダスト P 沈着"]
    PSOL["溶存 P (p_sol)\n植物吸収・溶脱"]
    PLAB["不安定吸着 P (p_lab)\n粘土ラングミュア平衡"]
    PSEC["二次態 P (p_sec)\n・閉塞態 P (p_occ)"]
    PORG["植生・土壌有機 P\n(リター・SOM・火災灰)"]
    PHI["葉内 N:P 比充足率\nphi_P in [0.25, 1.0]"]

    EXT --> PSOL
    PSOL <-->|"ラングミュア"| PLAB
    PLAB <-->|"緩慢吸着"| PSEC
    PSOL --> PORG
    PORG -->|"ホスファターゼ無機化"| PSOL
    PORG --> PHI
```

溶存態 $P_{\mathrm{sol}}$ と不安定吸着態 $P_{\mathrm{lab}}$ の急速平衡は交換可能総量 $P_{\mathrm{tot}} = P_{\mathrm{sol}} + P_{\mathrm{lab}}$ を保存し、粘土依存のラングミュア等温式の桁落ち回避正根から解かれる（Wang et al., 2010; Yang et al., 2014）：

$$
P_{\mathrm{lab}} = \frac{S_{\max}(f_{\mathrm{clay}})\,P_{\mathrm{sol}}}{K_s + P_{\mathrm{sol}}}, \qquad
b = K_s + S_{\max} - P_{\mathrm{tot}}, \qquad
P_{\mathrm{sol}}^{\mathrm{eq}} =
\begin{cases}
\dfrac{2\,P_{\mathrm{tot}}\,K_s}{b + \sqrt{b^2 + 4\,P_{\mathrm{tot}}\,K_s}}, & b \ge 0, \\
\dfrac{-b + \sqrt{b^2 + 4\,P_{\mathrm{tot}}\,K_s}}{2}, & b < 0
\end{cases} \tag{H.42}
$$

ここで $S_{\max}(f_{\mathrm{clay}}) = S_0 + S_1 f_{\mathrm{clay}}$ は最大吸着容量、$K_s$ は半飽和定数である。

需要が溶存供給を上回るとホスファターゼによる有機態リンの生化学的無機化速度が増大する一方、緩慢な地球化学反応がリンを二次態・閉塞態へ移行させる：

$$
k_{\mathrm{biomin}} = k_{\mathrm{biomin},\max}\left[0.15 + 0.85\,\max\!\left(1 - \phi_P,\; \frac{D_P - U_P}{D_P}\right)\right] E_{\mathrm{env}} \tag{H.43}
$$

ここで $D_P$ は植物の純リン需要、$U_P$ は溶存根吸収量、$E_{\mathrm{env}}$ は土壌環境因子である。

葉内化学量論は充足係数 $\phi_P$（最適上限 $\mathrm{N:P}_{\mathrm{opt}} = 16$）を通じて `src/aoba/biosphere.py` の `EEO` 光合成へフィードバックする：

$$
\phi_P =
\begin{cases}
1, & N_{\mathrm{leaf}} / P_{\mathrm{leaf}} \le 16, \\
\mathrm{clamp}\!\left(\dfrac{16}{N_{\mathrm{leaf}} / P_{\mathrm{leaf}}},\; 0.25,\; 1.0\right), & N_{\mathrm{leaf}} / P_{\mathrm{leaf}} > 16
\end{cases} \tag{H.44}
$$

不揮発性の山火事灰分は燃焼バイオマスリンを `p_sol` へ直接還元し、厳密な陸域リン保存を満たす。

---

## H.13 `BOATSv2 × FEISTY` 魚類サイズスペクトル・代謝酸素指標・EEZ 漁業（テーマ A）

海洋生態系は一次生産を高次栄養段階、貧酸素生息域圧縮、高速生物炭素ポンプ、および商業漁業へ結合する。`src/aoba/marine_fish.py`（`enable_marine_fish`）は、小型表層魚・大型表層魚・底生魚の 3 機能ギルドを $0.01\,\mathrm{kg}$ から $100\,\mathrm{kg}$ の対数等間隔 $N_m = 25$ 体重階級で解き、`BOATSv2` の連続サイズスペクトル（Carozza et al., 2016, 2017; Guiet et al., 2024）と `FEISTY` の底生–表層ギルド結合（Petrik et al., 2019, 2020）を統合する。

```mermaid
flowchart LR
    BGC["OceanBGCState\n(NPP, Fe, O2, デトリタス)"]
    SPEC["3 ギルド × 25 階級スペクトル\n(小型表層 | 大型表層 | 底生)"]
    PHI["代謝酸素指標 Phi\n(温暖化 + OMZ 圧縮)"]
    PUMP["高速糞粒ポンプ\n(w = 200 m d-1, DIC/NH4/O2/Alk)"]
    EEZ["200 nm 測地 EEZ・公海\n(漁獲努力量・MSY 上限・補助金)"]
    HESM["HESM 食料供給\n・排水 N 還元"]

    BGC --> SPEC
    PHI --> SPEC
    SPEC --> PUMP
    PUMP --> BGC
    SPEC --> EEZ
    EEZ --> HESM
```

各ギルド現存量密度スペクトル $f_k(m, t)$ は、無条件正値指数風上フラックスおよび階級 24 から階級 0 への閉じた産卵更新で離散化された McKendrick–von Foerster 保存則に従う：

$$
\frac{\partial f_k}{\partial t} = -\frac{\partial (\gamma_k f_k)}{\partial m} + \frac{\gamma_k f_k}{m} - \Lambda_k f_k - h_k(m, t) \tag{H.45}
$$

ここで $\gamma_k$ は体成長率、$\Lambda_k$ は自然死亡・被食死亡率、$h_k(m, t)$ は漁獲死亡率である。

アロメトリー比速度は $m^{b-1}$（$b = 0.65$）に従い、温度依存性は自然死亡が成長より速く増大する非対称アレニウス活性化エネルギー（$E_m = 0.47\,\mathrm{eV} > E_g = 0.41\,\mathrm{eV}$; Carozza et al., 2017）で与える。大型表層魚の小型表層魚捕食は最適捕食者–被食者質量比 $\beta = 5000$ を中心とする対数正規カーネルに従う：

$$
f_T(T; E_a) = \exp\!\left[-\frac{E_a}{k_B}\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right)\right], \qquad
K_{\mathrm{PPMR}}(m_{\mathrm{pred}}, m_{\mathrm{prey}}) = \exp\!\left[-\frac{\left(\ln(m_{\mathrm{pred}}/m_{\mathrm{prey}}) - \ln \beta\right)^2}{2\sigma_{\ln}^2}\right] \tag{H.46}
$$

ここで $k_B$ はボルツマン定数、$T_{\mathrm{ref}} = 283.15\,\mathrm{K}$、$\sigma_{\ln} = 1.50$ である。

好気生息域圧縮は溶存 O<sub>2</sub> 飽和度と静水圧フガシティから算定される Deutsch et al. (2015) の代謝酸素指標 $\Phi$ で表現する：

$$
\Phi = A_o\,m^{-\epsilon}\,\frac{p_{\mathrm{O}_2}}{p_{\mathrm{O}_2,\mathrm{ref}}}\,\exp\!\left[\frac{E_o}{k_B}\left(\frac{1}{T} - \frac{1}{T_{\mathrm{ref}}}\right)\right], \qquad
f_{\mathrm{O}_2}(\Phi) = \mathrm{clamp}\!\left(\frac{\Phi^2}{\Phi^2 + 1},\; 10^{-3},\; 1\right) \tag{H.47}
$$

ここで $A_o = 3.5$、$\epsilon = 0.22$、$E_o = 0.45\,\mathrm{eV}$ である。

未同化摂餌分（30%）および自然死亡死骸の半分は高速沈降糞粒経路（$w_{\mathrm{pellet}} = 200\,\mathrm{m\,d^{-1}}$; Bianchi et al., 2021）に入り、溶存 DIC・NH<sub>4</sub><sup>+</sup>・O<sub>2</sub>・アルカリ度を厳密閉包する。地図を用いない 200 nm（$370.4\,\mathrm{km}$）測地距離により沿岸海域を各国排他的経済水域（`EEZ`）、外洋を公海共有地へ分割する（Galbraith et al., 2017; Guiet et al., 2024; Pinsky et al., 2018）。漁獲努力量 $E_k$ は収入対費用比、補助金率 $s_b$、および MSY 規制上限（$F_{\mathrm{MSY}} \approx 0.6\,M$; Scherrer & Galbraith, 2020）に従って指数更新される：

$$
F_k = q_k\,S(m)\,E_k, \qquad
E_k(t + \Delta t) = E_k(t)\,\exp\!\left[\lambda_E\,\mathrm{clamp}\!\left(\frac{p_f\,C_k}{c_k(1 - s_b)\,E_k} - 1,\; -1,\; 4\right)\Delta t_{\mathrm{yr}}\right] \tag{H.48}
$$

ここで $q_k$ は漁獲効率、$S(m)$ はロジスティック網目選択率、$p_f$ は魚価、$C_k$ は漁獲量、$c_k$ は離岸距離・水深に依存する努力量単価である。

---

## H.14 決定論的アロメトリー野生動物・草食–`SPITFIRE` 競合・内生畜産（テーマ B）

陸上脊椎動物消費者はサバンナの草本–樹木バランス、火災頻度、および大気 CH<sub>4</sub> を大きく左右する。決定論的 GPU 実行を阻害する確率的個体モデル（Harfoot et al., 2014）の代わりに、`src/aoba/terrestrial_fauna.py`（`enable_terrestrial_fauna`）は 4 つのオイラー型機能ギルド—内温性グレーザー（$150\,\mathrm{kg}$）、内温性ブラウザー（$250\,\mathrm{kg}$）、内温性肉食動物（$60\,\mathrm{kg}$）、外温性消費者（$0.5\,\mathrm{kg}$）—の構造バイオマス $B_g$ と脂肪貯蔵量 $F_g$ を追跡する（Pachzelt et al., 2013, 2015）。並行して `src/aoba/socioecon.py: step_hesm_livestock` が所得駆動型の反芻家畜・単胃家畜部門を解く（Wolf et al., 2017; Chang et al., 2021）。

```mermaid
flowchart LR
    VEG["自然植生・リター\n(c_leaf, c_lit_fast)"]
    WILD["野生動物 4 ギルド\n(MTE + 脂肪貯蔵 + 捕食)"]
    FIRE["SPITFIRE 燃料プール\n(草食・火災競合)"]
    AG["農作物・牧草供給\n(HESM 農業)"]
    LIVE["反芻・単胃家畜部門\n(DMI 炭素・窒素閉包)"]
    GHG["TraceGasCycleState\n(腸内発酵/糞尿 CH4・土壌 N)"]

    VEG --> WILD
    WILD -->|"燃料除去"| FIRE
    WILD -->|"糞尿・死骸"| VEG
    AG --> LIVE
    LIVE --> GHG
```

野生動物の基礎代謝要求は代謝生態学理論（MTE; Brown et al., 2004）に従い、$M^{-1/4}$ 質量則に内温動物の低温体温調節負荷と外温動物のアレニウス感応性を結合する：

$$
\mathrm{BMR}_g(T) =
\begin{cases}
i_{0,\mathrm{endo}}\,M_g^{-1/4}\left[1 + 0.015\,\mathrm{clamp}(T_{\mathrm{tn}} - T,\; 0,\; 45)\right], & \text{内温動物}, \\
i_{0,\mathrm{ecto}}\,M_g^{-1/4}\,\exp\!\left[\dfrac{E}{k_B}\left(\dfrac{1}{T_{\mathrm{ref}}} - \dfrac{1}{T}\right)\right], & \text{外温動物}
\end{cases} \tag{H.49}
$$

ここで $T_{\mathrm{tn}} = 288.15\,\mathrm{K}$、$T_{\mathrm{ref}} = 293.15\,\mathrm{K}$、$E = 0.65\,\mathrm{eV}$ である。

摂食量は厳密指数消費制限付きのホリング II 型飽和則を用い、被食者・燃料プールを負にしない。草本葉・表層リターの除去は `SPITFIRE` の火災燃料を直接減少させ、草食優占サバンナと火災優占パイロームの遷移を再現する（Archibald & Hempson, 2016; Pachzelt et al., 2015）。余剰同化炭素は Illius–O'Connor 脂肪貯蔵庫（$F_g \le 0.25\,B_g$）へ蓄積され、エネルギー不足時は脂肪減少を経て餓死率を上昇させる：

$$
C_{\mathrm{raw},g} = B_g\,I_{\max,g}\,\frac{R}{R + K_R}, \qquad
\Delta R = R\left[1 - \exp\!\left(-\frac{C_{\mathrm{raw}}\,\Delta t}{R}\right)\right], \qquad
\mu_{\mathrm{starv},g} = \mu_{\max}\left(1 - \frac{F_g}{0.25\,B_g}\right) \tag{H.50}
$$

ここで $R$ は利用可能な草・枝葉・リター・被食者現存量、$K_R$ は半飽和密度である。

社会経済畜産部門では動物性タンパク質需要が 1 人当たり所得とともに増大し、研究開発投資が飼料変換効率（FCE）を改善する（Chang et al., 2021）。乾物摂取量（DMI）の炭素・窒素は畜産物、好気呼吸 CO<sub>2</sub>、腸内・糞尿 CH<sub>4</sub>（削減率 $a_b$ 適用）、および土壌還元糞尿へ厳密に保存配分される（Wolf et al., 2017）：

$$
\begin{aligned}
F_{\mathrm{DMI,C}} &= F_{\mathrm{prod,C}} + F_{\mathrm{resp,CO}_2} + F_{\mathrm{ent,CH}_4} + F_{\mathrm{man,CH}_4} + F_{\mathrm{man\to soil,C}}, \\
F_{\mathrm{DMI,N}} &= F_{\mathrm{prod,N}} + F_{\mathrm{man\to soil,N}}, \qquad
E_{\mathrm{CH}_4} = \left(F_{\mathrm{ent,CH}_4} + F_{\mathrm{man,CH}_4}\right)\frac{M_{\mathrm{CH}_4}}{M_{\mathrm{C}}}
\end{aligned} \tag{H.51}
$$

メタン削減で節約された炭素は呼吸 CO<sub>2</sub> へ再配分され、全球炭素・窒素質量保存を保ったまま `TraceGasCycleState` へ結合する。

---

## H.15 `PICO` 棚氷下空洞・10 クラス漂流氷山・`MAM4` モードエアロゾル（テーマ E.2・E.3）

極域海洋成層と雲・エアロゾル放射フィードバックは未解像の棚氷空洞循環、氷山融解水の沖合輸送、および内部混合エアロゾルの老化に依存する。`enable_pico_icebergs` 有効時、`src/aoba/icesheet.py` は浮遊棚氷を 5 ボックス `PICO` 転覆空洞モデル（Reese et al., 2018）へ結合し、`src/aoba/icebergs.py` はカービング流束を 10 粒径クラスの漂流氷山（Martin & Adcroft, 2010）として輸送する。`enable_mam4_aerosols` 有効時、`src/aoba/aerosols.py` は外部混合質量エアロゾルを、数濃度と内部混合成分質量を予報する 4 対数正規モード（`MAM4`; Liu et al., 2012, 2016）へ拡張する。

```mermaid
flowchart LR
    OCN["海底海洋 (T0, S0)"]
    PICO["PICO 5 ボックス空洞\n(接地線 Box 1 -> 前端 Box 5)"]
    CALV["SIA カービング流束\n(10 粒径クラス)"]
    BERG["漂流氷山\n(コリオリ + 抵抗 + 波浪 + 融解)"]
    MAM["MAM4 モードエアロゾル\n(蓄積 | エイトケン | 粗大 | 一次炭素)"]
    CLD["CCN / INP・放射\n(雲微物理・地表面アルベド)"]

    OCN --> PICO
    PICO -->|"底面融解・-L_f M"| OCN
    CALV --> BERG
    BERG -->|"淡水・潜熱"| OCN
    MAM -->|"8 単分子層老化"| CLD
```

各空洞海盆における接地線浮力転覆輸送量 $q = C\,\max(0, \rho_0 - \rho_1)$（$C = 10^6\,\mathrm{m^6\,s^{-1}\,kg^{-1}}$）は、圧力依存海水凍結点と整合する桁落ち回避 2 次方程式の正根から求まる（Reese et al., 2018）：

$$
T_f(S_k, p_k) = a\,S_k + b - c\,p_k, \qquad
q = \frac{2\,c_q}{b_q + \sqrt{b_q^2 + 4\,c_q}}, \qquad
q_{\mathrm{eff}} = \max\!\left(q,\; 0.015\,\gamma_T^*\,A_1\right) \tag{H.52}
$$

ここで $a = -0.0572\,^\circ\mathrm{C\,PSU^{-1}}$、$b = 0.0788\,^\circ\mathrm{C}$、$c = 7.77 \times 10^{-8}\,\mathrm{K\,Pa^{-1}}$、$\gamma_T^* = 2.0 \times 10^{-5}\,\mathrm{m\,s^{-1}}$、$A_1$ は第 1 ボックス面積であり、背景潮汐交換項が過冷却空洞での再凍結を可能にする。

接地線（Box 1）からカービング前端（Box 5）まで順に顕熱・潜熱・塩分収支を解き、各ボックスの底面融解質量フラックス $m_k$ [kg m$^{-2}$ s$^{-1}$]（再凍結時は負）を算出する：

$$
m_k = \frac{\rho_0\,c_{p,\mathrm{sw}}}{L_f}\,\gamma_T^*\,\frac{q_{\mathrm{eff}}}{q_{\mathrm{eff}} + \gamma_T^*\,A_k\,x_k}\left(T_{k-1} - T_f(S_{k-1}, p_k)\right), \qquad
Q_{\mathrm{ocn},k} = -L_f\,m_k \tag{H.53}
$$

ここで $x_k = 1 - a S_{k-1} / (L_f / c_{p,\mathrm{sw}})$ である。

カービング氷は長さ `60 m` から `2200 m` の 10 卓状氷山クラスに分配され（Martin & Adcroft, 2010）、波浪放射応力 $(a_{wx}, a_{wy})$ を含む半陰的 $2 \times 2$ コリオリ・線形化海洋／大気／海氷抵抗系で漂流速度 $(v_x, v_y)$ を決定する：

$$
\left(\begin{array}{cc}
1 + \Delta t\sum\lambda & -f\,\Delta t \\
f\,\Delta t & 1 + \Delta t\sum\lambda
\end{array}\right)
\left(\begin{array}{c} v_x \\ v_y \end{array}\right)
=
\left(\begin{array}{c}
v_x^{\mathrm{prev}} + \Delta t\left(\sum\lambda u_x + a_{wx} - f u_{\mathrm{ocn},y}\right) \\
v_y^{\mathrm{prev}} + \Delta t\left(\sum\lambda u_y + a_{wy} + f u_{\mathrm{ocn},x}\right)
\end{array}\right) \tag{H.54}
$$

その後 CFL 制限付き風上ボロノイエッジ移流および底面乱流・側面浮力対流・波浪侵食の厳密指数融解を行う。

`MAM4` では、疎水性一次炭素モード（Mode 3：`BC`/`POA`、$\sigma_g = 1.8$）が硫酸塩・SOA 被覆の厚さ $N_{\mathrm{crit}} = 8$ 単分子層（$h_m = 4.76 \times 10^{-10}\,\mathrm{m}$）に達すると親水性蓄積モード（Mode 0）へ老化遷移する（Liu et al., 2016）：

$$
u_{\mathrm{sh}} = \frac{2\,N_{\mathrm{crit}}\,h_m}{d_{p,3}}, \qquad
r_{v,\mathrm{crit}} = u_{\mathrm{sh}}\left[3 + u_{\mathrm{sh}}(3 + u_{\mathrm{sh}})\right], \qquad
k_{\mathrm{age}} = \frac{1}{\tau_{\mathrm{slow}}} + \frac{1}{\tau_{\mathrm{fast}}}\,\mathrm{clamp}\!\left(\frac{V_{\mathrm{coat}}}{r_{v,\mathrm{crit}}\,V_{\mathrm{core}}},\; 0,\; 1\right) \tag{H.55}
$$

ここで $\tau_{\mathrm{fast}} = 6\,\mathrm{h}$、$\tau_{\mathrm{slow}} = 5\,\mathrm{d}$ である。

気相 H<sub>2</sub>SO<sub>4</sub> は各モードへの Fuchs–Sutugin 凝縮とエイトケンモード（Mode 1）への H<sub>2</sub>SO<sub>4</sub>–H<sub>2</sub>O 二成分核生成に分配され、ブラウン凝集および陰的ストークス・カニンガム重力沈降と結合される（Liu et al., 2012）：

$$
k_{\mathrm{cond},m} = 2\pi\,D_v\,\rho\,N_m\,d_{g,m}\,\exp\!\left(\frac{1}{2}\ln^2\sigma_{g,m}\right)\,\beta_{\mathrm{FS}}(Kn_m), \qquad
v_{\mathrm{set},m} = \frac{\rho_{\mathrm{eff},m}\,d_{\mathrm{set},m}^2\,g\,C_c(Kn_m)}{18\,\mu_{\mathrm{air}}} \tag{H.56}
$$

ここで $D_v$ は H<sub>2</sub>SO<sub>4</sub> 拡散係数、$\beta_{\mathrm{FS}}$ は遷移域補正因子、$C_c$ はカニンガム滑り補正係数である。

---

## H.16 深層地下水帯水層・環境流量制限・Hanasaki ダム・Munia 国際河川分類（テーマ C）

地表河川流路のみでは、非持続可能な帯水層枯渇、生態系渇水、および国境上流ダム操作を表現できない。`enable_deep_groundwater_dams` 有効時、`src/aoba/river_routing.py` は地下水を基底流出と結合した再生可能地下水（$W_{\mathrm{gw,ren}}$）と隔離化石帯水層（$W_{\mathrm{gw,nonren}}$）に分離し（Hanasaki et al., 2018）、農業・工業・生活取水を消費蒸発散と還元流量へ配分する（Wada et al., 2014）。さらに環境流量制限（de Graaf et al., 2019）、目的別ダム放流規則（Hanasaki et al., 2006）、および国際河川水ストレス分類（Munia et al., 2018）を実行する。

```mermaid
flowchart LR
    DEM["部門別水需要\n(農業 | 工業 | 生活)"]
    HIER["取水優先階層\n(河川 -> ダム -> 再生 GW -> 化石 GW)"]
    BF["de Graaf 基底流出\n(W_crit 以下で停止)"]
    RES["Hanasaki ダム放流規則\n(灌漑・水力目的別)"]
    MUN["Munia 国際河川分類\n(NNN / SNN / SNS / SSS)"]
    HESM["HESM 揚水コスト\n・水力設備利用率"]

    DEM --> HIER
    HIER -->|"還元流量"| RES
    HIER --> BF
    BF --> HESM
    RES --> HESM
    RES --> MUN
```

実取水量は河川貯留→ダム→再生可能地下水→化石帯水層の供給階層に従い、非消費分を河道へ還元して淡水総量を厳密保存する：

$$
W_{\mathrm{act}} = W_{\mathrm{riv}} + W_{\mathrm{res}} + W_{\mathrm{ren}} + W_{\mathrm{nonren}}, \qquad
E_{\mathrm{cons}} = f_{\mathrm{cons}}\,W_{\mathrm{act}}, \qquad
R_{\mathrm{ret}} = (1 - f_{\mathrm{cons}})\,W_{\mathrm{act}} \tag{H.57}
$$

ここで $f_{\mathrm{cons}}$ は灌漑・工業冷却・生活部門加重の消費率である（Wada et al., 2014）。

帯水層貯留量が環境流量閾値 $W_{\mathrm{crit,stream}}$ 以下に達すると河川基底流出が停止し（de Graaf et al., 2019）、揚水電力コスト乗数は水位低下量の 2 乗で急増する：

$$
Q_{\mathrm{bf}} = \frac{\max(W_{\mathrm{gw,ren}} - W_{\mathrm{crit,stream}},\, 0)}{\Delta t}\left[1 - \exp(-k_{\mathrm{bf}}\,\Delta t)\right], \qquad
\chi_{\mathrm{pump}} = \mathrm{clamp}\!\left(1 + \alpha_p\,\left(\frac{W_{\mathrm{init}} - W_{\mathrm{gw,ren}}}{W_{\mathrm{init}}}\right)^2,\; 1,\; \chi_{\max}\right) \tag{H.58}
$$

ここで $k_{\mathrm{bf}}$ は帯水層排水係数である。

調整ダムノードでは貯水容量比 $c_i = C_{\mathrm{res},i} / I_{\mathrm{ann},i}$ と貯水率係数 $k_r$ に基づき目標放流量を瞬間流入量とブレンドし、落差依存の水力発電設備利用率を更新する（Hanasaki et al., 2006）：

$$
w_{\mathrm{reg}} = \mathrm{clamp}\!\left(\frac{c_i}{0.5},\; 0,\; 1\right)^2, \qquad
R_{\mathrm{target}} = w_{\mathrm{reg}}\,k_r\,R'_{\mathrm{purp}} + (1 - w_{\mathrm{reg}})\,I_{\mathrm{inst}}, \qquad
\eta_{\mathrm{hydro,dam}} = \mathrm{clamp}\!\left(\frac{R_{\mathrm{rel}}}{Q_{\mathrm{ann}}}\,f_{\mathrm{fill}}^{\gamma_h},\; \eta_{\min},\; 1\right) \tag{H.59}
$$

ここで $R'_{\mathrm{purp}}$ は水力・治水ダムで $Q_{\mathrm{ann}}$、灌漑ダムで $0.5\,Q_{\mathrm{ann}} + 0.5\,D_{\mathrm{irr}}$ とする。

非巡回河川グラフ上の国境横断エッジ（`nation_id[u] != nation_id[v]`）において上流消費前後の利用可能水量を比較し、Munia et al. (2018) の `NNN`（非逼迫）、`SNN`（上流誘発逼迫）、`SNS`（局所逼迫かつ上流枯渇寄与 $>10\%$）、および `SSS`（重度逼迫 $S_{\mathrm{tot}} \ge 0.80$）へ分類する：

$$
S_{\mathrm{loc}} = \frac{D}{R_{\mathrm{loc}} + Q_{\mathrm{up,nat}}}, \qquad
S_{\mathrm{tot}} = \frac{D}{R_{\mathrm{loc}} + Q_{\mathrm{up,rem}}}, \qquad
\delta_{\mathrm{up}} = \frac{\max(Q_{\mathrm{up,nat}} - Q_{\mathrm{up,rem}},\, 0)}{R_{\mathrm{loc}} + Q_{\mathrm{up,nat}}} \tag{H.60}
$$

ここで $D$ は局所需要、$R_{\mathrm{loc}}$ は局所流出、$Q_{\mathrm{up,nat}}$ は自然上流流入、$Q_{\mathrm{up,rem}}$ は上流消費後残存流入である。

---

## H.17 4 部門 `Eaton–Kortum` 重力貿易・重要鉱物・多国間資源外交（テーマ D）

地域干ばつ、漁獲崩壊、およびクリーンエネルギー導入加速は国際貿易網と重要鉱物サプライチェーンを介して全球に波及する。`src/aoba/socioecon.py` は $\mathcal{O}(K^2)$ の 4 部門リカード型構造重力貿易モデル（$s \in \{\mathrm{food}, \mathrm{fossil\_fuels}, \mathrm{clean\_ind}, \mathrm{crit\_minerals}\}$; Eaton & Kortum, 2002; Anderson & van Wincoop, 2003; Janssens et al., 2020）を 5 種の重要鉱物（`Cu`, `Li`, `Ni`, `Co`, `REE`; Shi et al., 2025）の埋蔵量・都市鉱山ストック・リサイクル動態と結合し、`src/aoba/llm_governance.py` の拡張政策レバーへ接続する。

```mermaid
flowchart LR
    PROD["部門別生産性 T_i^(s)・原価 c_i^(s)\n(農業・漁業・エネルギー)"]
    EK["Eaton-Kortum 重力貿易核\n4 部門 × K × K 国対"]
    MR["Anderson-van Wincoop\n多国間貿易抵抗正規化"]
    MIN["重要鉱物 5 種\n(Cu, Li, Ni, Co, REE 埋蔵・循環)"]
    GOV["Gemma 4 内閣・サミット\n(輸出禁止・MSY・河川配分・循環投資)"]

    PROD --> EK
    EK --> MR
    MR -->|"食料価格・貿易"| GOV
    MR -->|"鉱物貿易 pi_ni"| MIN
    MIN -->|"希少性コスト上乗せ"| GOV
    GOV -->|"関税・禁止・投資"| EK
```

貿易弾力性 $\theta_s \in \{4.0, 6.0, 4.5, 3.5\}$、氷山距離コスト $d_{ni}^{(s)} = 1 + a_s (D_{ni} / 5000\,\mathrm{km})$、および従価関税・障壁（一般関税、`CBAM`、食料輸出禁止を含む; Janssens et al., 2020）$\tau_{ni}^{(s)}$ のもと、二国間支出シェアと消費者価格指数は次式で与えられる（Eaton & Kortum, 2002）：

$$
\pi_{ni}^{(s)} = \frac{T_i^{(s)}\,\left[c_i^{(s)}\,d_{ni}^{(s)}\,(1 + \tau_{ni}^{(s)})\right]^{-\theta_s}}{\sum_{m=1}^{K} T_m^{(s)}\,\left[c_m^{(s)}\,d_{nm}^{(s)}\,(1 + \tau_{nm}^{(s)})\right]^{-\theta_s}}, \qquad
P_n^{(s)} = \left(\sum_{m=1}^{K} T_m^{(s)}\,\left[c_m^{(s)}\,d_{nm}^{(s)}\,(1 + \tau_{nm}^{(s)})\right]^{-\theta_s}\right)^{-1/\theta_s} \tag{H.61}
$$

行和制約 $\sum_{i=1}^K \pi_{ni}^{(s)} = 1$ は `float64` 対数空間計算により厳密に保たれる。

第 3 国貿易障壁の影響を取り込むため、輸入側（$P_n$）・輸出側（$\Pi_i$）多国間貿易抵抗を幾何平均ゲージ正規化付き不動点反復で解く（Anderson & van Wincoop, 2003）：

$$
P_n = \left[\sum_{m=1}^{K} y_m\,\left(w_{nm}\,\Pi_m\right)^{-\theta_s}\right]^{-1/\theta_s}, \qquad
\Pi_i = \left[\sum_{n=1}^{K} y_n\,\left(w_{ni}\,P_n\right)^{-\theta_s}\right]^{-1/\theta_s}, \qquad
w_{ni} = d_{ni}^{(s)}(1 + \tau_{ni}^{(s)}) \tag{H.62}
$$

ここで $y_m$ は正規化部門産出シェアである。

新規電源増設量 $\Delta K_{b,g}$ は `Cu`, `Li`, `Ni`, `Co`, `REE` の化学量論需要を発生させる（Shi et al., 2025）。耐用年数到達設備の回収リサイクル率 $\rho_b$ を考慮しつつ、地質埋蔵量 $R_{b,m}$、都市鉱山ストック $S_{b,m}$、および廃棄残渣 $W_m$ の全球質量保存を厳密維持する：

$$
\begin{aligned}
D_{b,m} &= \sum_{g=1}^{6} \mu_{g,m}\,\max(\Delta K_{b,g},\, 0), \qquad
\sum_{b=1}^{K}\left(R_{b,m} + S_{b,m}\right) + W_m = M_{0,m}, \\
\psi_{\mathrm{scarc},b} &= 1 + \mathrm{clamp}\!\left(\bar{r}_{\mathrm{prem}} + 1.8\,\max_m \frac{D_{b,m}^{\mathrm{unmet}}}{D_{b,m}} + 0.35\,\bar{\phi}_{\mathrm{tight}},\; 0,\; 4.0\right)
\end{aligned} \tag{H.63}
$$

ここで $\mu_{g,m}$ は鉱物原単位 [Mt (EJ yr$^{-1}$)$^{-1}$]、$\psi_{\mathrm{scarc},b}$ は採掘制約時の資本費希少性プレミアム乗数である。

第 2 層内閣（`src/aoba/llm_governance.py`）は射影演算子 $\Pi_{\mathcal{U}}$ を通じて、漁業 MSY 規制強度、漁業補助金率、家畜メタン削減率、食料輸出禁止率、鉱物リサイクル投資率、国際河川放流比率、および公海モラトリアム投票（発効定足数 $W_{\mathrm{quorum}} = 0.55$）を決定する：

$$
u_b^{\mathrm{res}} = \Pi_{\mathcal{U}}\!\left(r_{\mathrm{MSY},b},\; s_{\mathrm{fish},b},\; a_{\mathrm{CH}_4,b},\; \beta_{\mathrm{ban},b},\; r_{\mathrm{recyc},b},\; \sigma_{\mathrm{water},b},\; v_{\mathrm{HS},b}\right) \tag{H.64}
$$

各国は読み取り専用の観測ツール群（`inspect_fisheries_and_marine_stocks`、`inspect_livestock_and_feed_balance`、`inspect_groundwater_and_transboundary_rivers`、`inspect_bilateral_trade_and_supply_chains`、`query_urban_heat_and_flood_risk`）を用いて、AOBA 内部時系列のみから魚類移動、飼料不足、上流取水逼迫、鉱物ボトルネック、および都市熱・洪水リスクを自律的に検証する。

### H.13 内生都市化・5 成分シンプレックス・都市政策レバー

`enable_hesm_urban = true` 時（`src/aoba/socioecon.py`）、各陸域セルは人口密度 $\rho_{\mathrm{pop}}$、1 人当たり GDP $y_{\mathrm{pc}}$、およびコンパクトシティ規制 $z_{\mathrm{comp},b} \in [0, 1]$ に依存する目標都市率（Bettencourt, 2013; Gao & O'Neill, 2020）へ向かって非対称ヒステリシス（拡張 $\tau_{\mathrm{grow}} = 10\ \mathrm{yr}$・縮小 $\tau_{\mathrm{shrink}} = 80\ \mathrm{yr}$）付きの厳密指数緩和で進化する：

$$
\begin{aligned}
f_{\mathrm{urban},i}^{\star} &= \operatorname{clamp}\!\left(0.0012\,\rho_{\mathrm{pop},i}^{0.72}\left(\frac{y_{\mathrm{pc},i}}{5000}\right)^{0.18}(1 - 0.35 z_{\mathrm{comp},b}),\ 0,\ 0.85\right), \\
f_{\mathrm{urban},i}^{n+1} &= f_{\mathrm{urban},i}^n + \bigl(f_{\mathrm{urban},i}^{\star} - f_{\mathrm{urban},i}^n\bigr)\bigl(1 - e^{-\Delta t_y / \tau_{\mathrm{urb}}}\bigr)
\end{aligned} \tag{H.65}
$$

セル被覆率は都市最優先（Rank 1）の 5 成分シンプレックスへ射影され、都市化はまず郊外農牧地を押し出し、残余で自然 EEO 植生と整合する：

$$
f_{\mathrm{urban},i} + f_{\mathrm{crop},i} + f_{\mathrm{pasture},i} + f_{\mathrm{nat},i} + f_{\mathrm{lake},i} = 1, \qquad 0 \le f_{\mathrm{irrig},i} \le f_{\mathrm{crop},i} \tag{H.66}
$$

第 2 層内閣は射影演算子 $\Pi_{\mathcal{U}}$ を通じて、コンパクト規制 $z_{\mathrm{comp},b}$、クールルーフ導入率 $f_{\mathrm{cr},b}$、および木造建築推進率 $m_{\mathrm{timb},b}$（伐採木材の C/N を寿命 50 年の建築木材プールへ転送）の 3 つの `[0, 1]` 政策レバーを制御する：

$$
u_b^{\mathrm{urb}} = \Pi_{\mathcal{U}}\!\left(z_{\mathrm{comp},b},\; f_{\mathrm{cr},b},\; m_{\mathrm{timb},b}\right) \tag{H.67}
$$
