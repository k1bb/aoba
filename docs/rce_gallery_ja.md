# RCE・理想化海洋シミュレーション動画ギャラリー

本ページでは、AOBA 公式 YouTube チャンネル（[@aoba-esm](https://www.youtube.com/@aoba-esm)）で公開している大気放射対流平衡（RCE）および海洋二重循環（Double-Gyre）の理想化シミュレーション動画をまとめています。親格子ホストと埋め込み 3D 雲解像モデル（CRM）の役割分担、ホスト解像度（Glevel）による表現の違い、超パラメタリゼーション（SP）を使わない直接雲解像計算、および海洋解像度による中規模渦表現の遷移を順に示します。

---

## 1. 超パラメタリゼーション（SP）と OSSP の役割分担

AOBA の大気モデル（`AOBA-ARM` および全球版 `AOBA-ESM`）は、従来の積雲パラメタリゼーションを用いず、**親格子ホスト大気**と各セルに埋め込まれた **3D 非静力学雲解像モデル（CRM）**、およびオンライン自己蒸留サロゲート（**OSSP**）の三層でマルチスケール大気対流を表現します。

| 層 | 担当スケール・格子 | 主な物理・力学の役割 |
| --- | --- | --- |
| **親格子ホスト大気** | 六角ボロノイ / SCVT 格子（AG6 相当 $\Delta x \approx 120\ \mathrm{km}$ 〜 AG8 相当 $\Delta x \approx 30\ \mathrm{km}$）、64 層（上端 90 km） | 惑星規模・総観規模の非静力学力学（RK3-HEVI・Zalesak FCT）、コリオリ回転、熱帯低気圧の外側循環・アイウォール周辺の気圧傾度、大規模水蒸気収束と水平輸送。 |
| **子モデル（埋め込み 3D CRM）** | 周期境界 $24 \times 24 \times 44$ 格子（領域 $30 \times 30\ \mathrm{km}$, $\Delta x = 1.25\ \mathrm{km}$, 上端 28 km） | 深い積雲・浅い積雲・層積雲の非静力学上昇流と補償下降流、コールドプール、6 クラス 2 モーメント雲微物理、3D-TICA RRTMGP 放射伝達。 |
| **OSSP（オンライン自己蒸留）** | 親格子全セル（教員 CRM セルから逐次学習） | 現役の 3D CRM 教員セルからサブグリッド傾向をオンライン学習し、水・湿潤エンタルピー・運動量・放射エネルギーの厳密保存クロージャの下で全ホストセルへ推論展開。 |

### AOBA-ARM 動画の 4 パネル構成

- **左上**: ホスト六角ボロノイ領域（領域幅 $W = 3{,}837\ \mathrm{km}$、二重周期境界）の可降水量（PW [mm]）と 850 hPa 水平風ベクトル。金色の枠で固定教員セル（ピン留めセル）を示します。
- **右上**: 金色の親セル内部で実際に時間発展している 3D 非静力学 CRM（$24 \times 24 \times 44$, $\Delta x = 1.25\ \mathrm{km}$）の PW [mm] と、中層（$z = 5.3\ \mathrm{km}$）の上昇流（$w \ge 1\ \mathrm{m\ s^{-1}}$）。
- **左下**: 領域最低海面気圧 $P_{\min}$ [hPa]・最大低層風速 $V_{\max}$ [m s<sup>−1</sup>]、または非回転実験における可降水量と空間標準偏差 $\sigma(\mathrm{PW})$ [mm] の時間変化。
- **右下**: 24 時間平均の放射・海面エネルギー収支（OLR, ASR, LHF+SHF, $L_v P$ [W m<sup>−2</sup>]）。

---

## 2. ホスト解像度（Glevel）による大気 RCE 表現の比較

全大気実験は同一の領域幅（$W = 3{,}837\ \mathrm{km}$）・一様海面水温（SST = 300 K）・一定日射（$409.6\ \mathrm{W\ m^{-2}}$, $S_0 = 551.58\ \mathrm{W\ m^{-2}}$, $\cos\theta_z = 0.7426$）・CO<sub>2</sub> = 348 ppmv の条件で実行しています。

| 構成（動画） | 相当解像度・格子数 | 水平格子間隔 $\Delta x$ | 回転条件 | 対流表現 | 鉛直層・$\Delta t$ | 主な創発構造・極値 |
| --- | --- | --- | --- | --- | --- | --- |
| **AOBA-ARM**（非回転） | AG6 相当（$32 \times 32 = 1{,}024$） | 119.9 km | $f = 0$ | SP + OSSP（CRM 1.25 km） | 64 層（90 km）, 720 s | 対流自己組織化：平均 PW が 51.8 → 26.4 mm へ乾燥、$\sigma(\mathrm{PW}) = 12.8\ \mathrm{mm}$ |
| **AOBA-ARM**（回転） | AG6 相当（$32 \times 32 = 1{,}024$） | 119.9 km | $20^\circ\mathrm{N}$ | SP + OSSP（CRM 1.25 km） | 64 層（90 km）, 720 s | 単一スパイラル渦：$P_{\min} = 986.6\ \mathrm{hPa}$, $V_{\max} = 27.7\ \mathrm{m\ s^{-1}}$ |
| **AOBA-ARM**（回転） | AG8 相当（$128 \times 128 = 16{,}384$） | 30.0 km | $20^\circ\mathrm{N}$ | SP + OSSP（CRM 1.25 km） | 64 層（90 km）, 360 s | 複数熱帯低気圧の相互作用：$P_{\min} = 980.4\ \mathrm{hPa}$, $V_{\max} = 34.5\ \mathrm{m\ s^{-1}}$ |
| **AOBA-RCRM**（回転） | 直接雲解像（$768 \times 768 = 589{,}824$） | 5.0 km | $20^\circ\mathrm{N}$ | **SP なし（直接非静力学）** | 48 層（48 km）, 20 s | 鋭い眼と +10 K 以上の暖気核：$P_{\min} = 951.8\ \mathrm{hPa}$, $V_{\max,\mathrm{sfc}} = 54.4\ \mathrm{m\ s^{-1}}$（850 hPa: 73.1 m s<sup>−1</sup>） |

### 2.1 AG6 相当（$\Delta x = 120\ \mathrm{km}$）・非回転 RCE（$f = 0$）

気候計算の標準解像度である AG6 相当（$\Delta x = 119.9\ \mathrm{km}$）で、わずかな初期温度擾乱から深対流が自発的に自己組織化（self-aggregation）します。乾燥沈降域（6.8 mm）と持続的な湿潤対流クラスター（最大 72.5 mm）へ明瞭に分化し、領域平均 PW が 51.8 mm から 26.4 mm へ低下します（[YouTube で開く](https://www.youtube.com/watch?v=_RohHrQmiMI)）。

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/_RohHrQmiMI?rel=0" title="AOBA-ARM (dx = 120 km) | 100-Day RCE (f = 0, SST = 300 K)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

### 2.2 AG6 相当（$\Delta x = 120\ \mathrm{km}$）・回転 RCE（$20^\circ\mathrm{N}$）

同じ AG6 相当ホストに $20^\circ\mathrm{N}$ の $f$ 平面回転（$f = 4.99 \times 10^{-5}\ \mathrm{s^{-1}}$）を与えると、自己組織化した対流クラスターがスパイラル状の熱帯低気圧へ発達します（60.1 日目に $P_{\min} = 986.6\ \mathrm{hPa}$、84.2 日目に $V_{\max} = 27.7\ \mathrm{m\ s^{-1}}$）。SP+OSSP により積雲スケールを埋め込み 3D CRM で解像するため気候解像度でも対流組織化と旋回構造が創発しますが、ホスト格子間隔が 120 km のため眼や狭いアイウォールは平滑化されます（[YouTube で開く](https://www.youtube.com/watch?v=DTY8tXPm7sU)）。

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/DTY8tXPm7sU?rel=0" title="AOBA-ARM (dx = 120 km) | 100-Day Rotating RCE (20N, SST = 300 K)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

### 2.3 AG8 相当（$\Delta x = 30\ \mathrm{km}$）・回転 RCE（$20^\circ\mathrm{N}$）

埋め込み CRM（1.25 km）の設定を維持したままホスト格子を 4 倍細分化すると（$128 \times 128 = 16{,}384$ 六角形、$\Delta x = 30.0\ \mathrm{km}$）、スパイラルレインバンドが鋭くなり、領域内で複数の熱帯低気圧が同時に発生・相互作用します。低気圧の深化も進み、$P_{\min} = 980.4\ \mathrm{hPa}$、最大低層風速 $V_{\max} = 34.5\ \mathrm{m\ s^{-1}}$ に達します（[YouTube で開く](https://www.youtube.com/watch?v=2iP0Cj3LlOI)）。

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/2iP0Cj3LlOI?rel=0" title="AOBA-ARM (dx = 30 km) | 100-Day Rotating RCE (20N, SST = 300 K)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

---

## 3. SP を使わない直接雲解像計算（AOBA-RCRM, $\Delta x = 5.0\ \mathrm{km}$）

AOBA では親格子ホストと埋め込み CRM が**同一の圧縮性非静力学ボロノイ力学コアおよび 6 クラス 2 モーメント雲微物理**を共有しています。そのため、設定ファイルで `enable_superparam = false` に切り替えるだけで、積雲パラメタリゼーションも超パラメタリゼーション（SP）も介さない**直接雲解像モデル（`AOBA-RCRM`）**として単一コードベースのまま実行できます。

下動画は、上記 `AOBA-ARM`（$\Delta x = 30\ \mathrm{km}$）回転 RCE の 100 日目を初期値として 5.0 km 格子（$768 \times 768 = 589{,}824$ 六角形、48 層・上端 48 km、$\Delta t = 20\ \mathrm{s}$）へダウンスケールし、11 日間直接積分した結果です。右上パネルには埋め込み CRM の代わりに、追跡した回転中心を通る東西鉛直断面図（接線風 $v_t$、暖気核温度偏差 $T'$、雲・降水混合比、二次循環 $(u, 10w)$）を表示しています。

5.0 km 直接雲解像ではアイウォールが急速に収縮して明瞭な眼と +10 K を超える上層暖気核が形成され、5.08 日目に最低海面気圧 $P_{\min} = 951.8\ \mathrm{hPa}$、低層最大風速 54.4 m s<sup>−1</sup>、850 hPa 最大風速 73.1 m s<sup>−1</sup> へ達した後、10〜11 日目には約 979 hPa の準定常状態へ落ち着きます（[YouTube で開く](https://www.youtube.com/watch?v=e8CsNhQ3_Gs)）。

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/e8CsNhQ3_Gs?rel=0" title="AOBA-RCRM (dx = 5.0 km) | 11-Day Rotating RCE (20N, SST = 300 K)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

---

## 4. 海洋モデル（AOBA-ORM）理想化二重循環・解像度比較

大気と同様に、AOBA の独立 3D $z^*$ 海洋コンポーネントも閉鎖六角ボロノイ海盆（幅 $W = 3{,}837\ \mathrm{km}$、一様水深 4,000 m、18 鉛直層、$35^\circ\mathrm{N}$ $\beta$ 平面、定常東西風応力 $\tau_0 = 0.12\ \mathrm{Pa}$ および南北 SST 緩和）上の理想化二重循環（Double-Gyre）実験として 10 年間スピンアップできます。Hallberg（2013）のスケール適応型 Gent–McWilliams 渦パラメタリゼーション（GM90）により、第一傾圧ロスビー変形半径 $\langle L_d \rangle = 22.2\ \mathrm{km}$ に対する解像度比に応じて渦パラメタリゼーション強度 $\langle R_{\mathrm{GM}} \rangle$ が自動的に減衰します。

| 構成（動画） | 相当解像度・格子数 | 水平格子間隔 $\Delta x$ | $\Delta t$ | GM 適応係数 $\langle R_{\mathrm{GM}} \rangle$ | 6〜10 年平均の特徴 |
| --- | --- | --- | --- | --- | --- |
| **AOBA-ORM**（OG7 相当） | $64 \times 64$（湿潤 3,541 六角形） | 60.0 km | 1,800 s | 0.876 | 渦パラメタリゼーション主体。$\Psi_{\mathrm{sub}} \approx 56\ \mathrm{Sv}$, $\Psi_{\mathrm{pol}} \approx 53\ \mathrm{Sv}$, $U_{\max} \approx 1.24\ \mathrm{m\ s^{-1}}$ |
| **AOBA-ORM**（OG9 相当） | $256 \times 256$（湿潤 56,407 六角形） | 15.0 km | 900 s | 0.340 | 中規模渦解像レジーム。渦運動エネルギー（EKE）が OG7 の **20.8 倍**、海盆平均 $\mathrm{KE} = 2.96\ \mathrm{J\ m^{-3}}$, $U_{\max} = 2.65\ \mathrm{m\ s^{-1}}$ |

### 4.1 OG7 相当（$\Delta x = 60\ \mathrm{km}$）・10 年二重循環スピンアップ

静止状態から傾圧ロスビー波が西岸へ伝播して亜熱帯循環（$\Psi_{\mathrm{sub}} \approx 56\ \mathrm{Sv}$）と亜寒帯循環（$\Psi_{\mathrm{pol}} \approx 53\ \mathrm{Sv}$）が立ち上がり、西岸境界流と暖水再循環セルが形成されます。動的 Smagorinsky–Leith 重調和粘性とエネルギー中立 APVM により、六角形西岸境界を含め $2\Delta x$ 計算モードは抑えられています（[YouTube で開く](https://www.youtube.com/watch?v=K6LMzPeZ8C0)）。

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/K6LMzPeZ8C0?rel=0" title="AOBA-ORM (dx = 60 km) | 10-Year Double-Gyre Spin-Up (35N beta-Plane)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

### 4.2 OG9 相当（$\Delta x = 15\ \mathrm{km}$）・10 年渦解像二重循環スピンアップ

水平格子間隔が第一傾圧変形半径 $\langle L_d \rangle = 22.2\ \mathrm{km}$ を下回る $\Delta x = 15.0\ \mathrm{km}$ では、スケール適応型 GM90 係数が 0.340 まで自動減衰し、西岸境界流の鋭い離岸・暖水／冷水リング・SST 渦フィラメントが明瞭に創発します（[YouTube で開く](https://www.youtube.com/watch?v=H6pTNQZ4tz0)）。

<div class="video-embed">
  <iframe src="https://www.youtube-nocookie.com/embed/H6pTNQZ4tz0?rel=0" title="AOBA-ORM (dx = 15 km) | 10-Year Double-Gyre Spin-Up (35N beta-Plane)" loading="lazy" referrerpolicy="strict-origin-when-cross-origin" allow="accelerometer; autoplay; clipboard-write; encrypted-media; gyroscope; picture-in-picture; web-share" allowfullscreen></iframe>
</div>

---

## 関連ドキュメント

- [計算性能・RCE 検証・結合気候評価 (`docs/performance_ja.md`)](performance_ja.md)
- [数理定式化モデル記述書 — 第 8 章（SCVT 大気・埋め込み CRM・OSSP）・第 9 章（3D 海洋）](formulation_ja.md)
- [ハンズオン・チュートリアル (`TUTORIAL_ja.md`)](../TUTORIAL_ja.md)
- [AOBA 公式 YouTube チャンネル (@aoba-esm)](https://www.youtube.com/@aoba-esm)
