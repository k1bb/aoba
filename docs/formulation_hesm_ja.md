# AOBA 内生社会経済・近視眼ローカル LLM 国家交渉結合（HESM）数理仕様書

> **言語 (Language)**: [English (formulation_hesm.md)](formulation_hesm.md) | 日本語

---

## H.1 双方向結合アーキテクチャと設計原理

AOBA Human–Earth System Model（HESM）は、外部から固定シナリオ（SSP/CMIP）として与えられてきた二酸化炭素・非二酸化炭素温室効果ガス排出量、人為起源エアロゾル・反応性窒素排出量、土地利用・被覆変化（LULCC）、および成層圏エアロゾル注入（SAI）をモデル内部の状態変数へと内生化し、物理・生物地球化学地球システムと双方向結合する（Calvin & Bond-Lamberty, 2018; Motesharrei et al., 2016; Collins et al., 2015; Beckage et al., 2018; Donges et al., 2020; Schoenberg et al., 2025）。

この結合において、人間意思決定の近視眼的・政治経済的制約と物理・経済法則の厳密な保存則を両立させるため、以下の 2 層ハイブリッド構造を採用する：

```mermaid
flowchart LR
    ESM["AOBA 物理・BGC コア\n(3D CRM, EEO 植生, 河川・高潮, CO2/CH4/N2O, 火山/SAI)"]
    ACC["ステップ・日次気候被害積算器\n(T_wb, 湿日>1mm, 極端降水, GPP, 洪水/高潮)"]
    CORE["Layer 1: 保存則厳密 GPU 社会経済コア\nsrc/aoba/socioecon.py\n(GDP, 人口, 移住, Wright 学習, 発言力 W_b, 射影 Π_U)"]
    BOT["Layer 2: 近視眼ローカル Gemma 国家代表ボット\nsrc/aoba/llm_governance.py\n(年次国内決定 + 4年2ラウンド COP サミット)"]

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

## H.6 非対称発言力・近視眼選挙支持率・2 ラウンド COP 交渉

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

## H.9 文献対応表（有効 29 編＋撤回反面教師記録 2 編）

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
| 国際交渉・近視眼政治 | Nordhaus (2015) | `CBAM` 炭素クラブ・定足数・非加盟国関税摩擦 | Eq. (H.21) |
| 国際交渉・近視眼政治 | Barrett (1994) | 自己拘束的国際環境協定の協調・離脱誘因 | `llm_governance.py` |
| 国際交渉・近視眼政治 | Keohane & Victor (2011) | 非対称大国レジーム複合体・大国制裁耐性 | Eqs. (H.20)–(H.22) |
| 国際交渉・近視眼政治 | Weitzman (2015) | 一方的 SAI の Free-Driver 外部性とモラトリアム投票 | Eq. (H.22) |
| 国際交渉・近視眼政治 | Healy & Malhotra (2009) | 近視眼的選挙支持率関数と事前防災軽視バイアス | Eq. (H.23) |
| LLM 経済・交渉エージェント | Horton, Filippas, & Manning (2026) | 経済政策選好を持つ *Homo Silicus* 設計 | `llm_governance.py` |
| LLM 経済・交渉エージェント | Park et al. (2023) | 記憶バッファ・状態一貫性を保つ生成エージェント | `llm_governance.py` |
| LLM 経済・交渉エージェント | Abdelnabi et al. (2024) | 複数ステークホルダー非対称 2 ラウンド LLM 交渉 | `llm_governance.py` |
| LLM 経済・交渉エージェント | Zheng et al. (2022) | 二層政策設計（国家代表 × 空間経済応答） | §H.1, `llm_governance.py` |
| 撤回隔離アーカイブ（較正使用禁止） | Kotz, Levermann, & Wenz (2024 / 撤回通知 2025) | `[RETRACTED — DO NOT CITE FOR CALIBRATION]` ウズベキスタン 1995–1999 異常値・空間自己相関敏感性により撤回。AOBA では分散ラグ成長率回帰を全面棄却した否定的根拠としてのみ言及 | §H.4.1（実装コードでの引用・使用は禁止） |
