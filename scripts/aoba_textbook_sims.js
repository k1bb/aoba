(function() {
  "use strict";

  const DPR_CAP = 2;
  const LOGICAL_W = 880;
  const LOGICAL_H = 404;
  const FONT_UI = '"IBM Plex Sans", "IBM Plex Sans JP", "Hiragino Sans", -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif';
  const FONT_MONO = '"IBM Plex Mono", ui-monospace, "SFMono-Regular", Menlo, Monaco, Consolas, monospace';

  function clamp(v, lo, hi) { return v < lo ? lo : (v > hi ? hi : v); }
  function lerp(a, b, t) { return a + (b - a) * t; }

  function drawPanelBox(ctx, x, y, w, h, title, badgeColor) {
    ctx.save();
    ctx.fillStyle = "#ffffff";
    ctx.strokeStyle = "#cbd5e1";
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.roundRect(x, y, w, h, 8);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = badgeColor || "#0f766e";
    ctx.fillRect(x, y, 5, 28);
    ctx.fillStyle = "#0f172a";
    ctx.font = "700 12.2px " + FONT_UI;
    ctx.fillText(title, x + 12, y + 18.5);
    ctx.strokeStyle = "#f1f5f9";
    ctx.beginPath();
    ctx.moveTo(x + 6, y + 27);
    ctx.lineTo(x + w - 6, y + 27);
    ctx.stroke();
    ctx.restore();
  }

  function drawAxes(ctx, ax, ay, aw, ah, xlim, ylim, xticks, yticks, xlabel, ylabel) {
    ctx.save();
    ctx.fillStyle = "#fafcff";
    ctx.strokeStyle = "#94a3b8";
    ctx.lineWidth = 1.0;
    ctx.fillRect(ax, ay, aw, ah);
    ctx.strokeRect(ax, ay, aw, ah);

    const x0 = xlim[0], x1 = xlim[1], y0 = ylim[0], y1 = ylim[1];
    const mapX = (vx) => ax + ((vx - x0) / (x1 - x0)) * aw;
    const mapY = (vy) => ay + ah - ((vy - y0) / (y1 - y0)) * ah;

    ctx.font = "500 10px " + FONT_UI;
    ctx.fillStyle = "#475569";
    ctx.textAlign = "center";
    for (const [xv, lbl] of xticks) {
      const px = mapX(xv);
      if (px > ax + 1 && px < ax + aw - 1) {
        ctx.strokeStyle = "#e2e8f0";
        ctx.beginPath(); ctx.moveTo(px, ay); ctx.lineTo(px, ay + ah); ctx.stroke();
      }
      ctx.strokeStyle = "#64748b";
      ctx.beginPath(); ctx.moveTo(px, ay + ah); ctx.lineTo(px, ay + ah + 4); ctx.stroke();
      if (lbl !== undefined && lbl !== "") ctx.fillText(String(lbl), px, ay + ah + 14);
    }

    ctx.textAlign = "right";
    for (const [yv, lbl] of yticks) {
      const py = mapY(yv);
      if (py > ay + 1 && py < ay + ah - 1) {
        ctx.strokeStyle = "#e2e8f0";
        ctx.beginPath(); ctx.moveTo(ax, py); ctx.lineTo(ax + aw, py); ctx.stroke();
      }
      ctx.strokeStyle = "#64748b";
      ctx.beginPath(); ctx.moveTo(ax - 4, py); ctx.lineTo(ax, py); ctx.stroke();
      if (lbl !== undefined && lbl !== "") ctx.fillText(String(lbl), ax - 6, py + 3.5);
    }

    ctx.fillStyle = "#1e293b";
    ctx.font = "600 10.6px " + FONT_UI;
    if (xlabel) {
      ctx.textAlign = "center";
      ctx.fillText(xlabel, ax + aw / 2, ay + ah + 28);
    }
    if (ylabel) {
      ctx.save();
      ctx.translate(ax - 32, ay + ah / 2);
      ctx.rotate(-Math.PI / 2);
      ctx.textAlign = "center";
      ctx.fillText(ylabel, 0, 0);
      ctx.restore();
    }
    ctx.restore();
    return { mapX, mapY, ax, ay, aw, ah };
  }

  function drawArrow(ctx, x1, y1, x2, y2, color, lw) {
    const dx = x2 - x1, dy = y2 - y1;
    const len = Math.hypot(dx, dy);
    if (len < 1e-3) return;
    const ux = dx / len, uy = dy / len;
    const head = Math.min(8, 3.5 + (lw || 1.8) * 1.6);
    ctx.save();
    ctx.strokeStyle = color;
    ctx.fillStyle = color;
    ctx.lineWidth = lw || 1.8;
    ctx.beginPath();
    ctx.moveTo(x1, y1);
    ctx.lineTo(x2 - ux * head * 0.6, y2 - uy * head * 0.6);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(x2, y2);
    ctx.lineTo(x2 - ux * head - uy * head * 0.52, y2 - uy * head + ux * head * 0.52);
    ctx.lineTo(x2 - ux * head + uy * head * 0.52, y2 - uy * head - ux * head * 0.52);
    ctx.closePath();
    ctx.fill();
    ctx.restore();
  }

  function hslToRgbCss(h, s, l) {
    return "hsl(" + Math.round(h) + "," + Math.round(s) + "%," + Math.round(l) + "%)";
  }

  const SIM_SPECS = {};

  // =========================================================================
  // 1. Ch 0: Planetary Energy Balance & Ice-Albedo Bifurcation
  // =========================================================================
  SIM_SPECS["ebm-feedback"] = {
    controls: [
      { key: "sRatio", label: "太陽定数比 S/S₀", min: 0.86, max: 1.14, step: 0.01, val: 1.00, fmt: (v) => v.toFixed(2) },
      { key: "dF", label: "CO₂等 放射強制力 ΔF [W/m²]", min: -6.0, max: 12.0, step: 0.2, val: 0.0, fmt: (v) => (v >= 0 ? "+" : "") + v.toFixed(1) },
      { key: "Tinit", label: "初期全球気温 T₀ [K]", min: 230, max: 305, step: 1, val: 286, fmt: (v) => v.toFixed(0) + " K" }
    ],
    presets: [
      { label: "現在の温暖地球", vals: { sRatio: 1.00, dF: 0.0, Tinit: 286 } },
      { label: "2×CO₂ 温暖化 (+3.7)", vals: { sRatio: 1.00, dF: 3.7, Tinit: 288 } },
      { label: "全球凍結分岐 (Snowball)", vals: { sRatio: 0.91, dF: 0.0, Tinit: 272 } },
      { label: "高CO₂で凍結脱出", vals: { sRatio: 0.96, dF: 10.5, Tinit: 236 } }
    ],
    init(st, p) {
      st.T = p.Tinit;
      st.t = 0;
      st.rays = Array.from({ length: 12 }, (_, i) => ({ phase: i / 12 }));
      st.lastTinit = p.Tinit;
    },
    step(st, p, dt) {
      if (st.lastTinit !== p.Tinit) {
        st.T = p.Tinit;
        st.lastTinit = p.Tinit;
      }
      const alpha = (T) => 0.62 - 0.32 * (0.5 + 0.5 * Math.tanh((T - 268.0) / 7.5));
      const Rin = 340.2 * p.sRatio * (1.0 - alpha(st.T));
      const Rout = 205.0 + 2.15 * (st.T - 273.15) - p.dF;
      st.T = clamp(st.T + ((Rin - Rout) / 14.0) * dt, 218, 322);
      st.t += dt;
      st.Rin = Rin;
      st.Rout = Rout;
      st.alpha = alpha(st.T);
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 468, 388, "惑星エネルギー収支と雪氷線（氷アルベドフィードバック）", "#0f766e");
      drawPanelBox(ctx, 484, 8, 388, 388, "吸収短波 R_in(T) vs 射出長波 R_out(T) 相空間", "#1d4ed8");

      // Left: Space + Earth + animated SW/LW rays + Polar Ice Cap
      ctx.save();
      ctx.fillStyle = "#0f172a";
      ctx.beginPath(); ctx.roundRect(18, 42, 448, 342, 7); ctx.fill();

      // Atmospheric greenhouse halo
      const cx = 290, cy = 214, R = 98;
      const gHalo = ctx.createRadialGradient(cx, cy, R * 0.95, cx, cy, R + 34);
      const ghAlpha = clamp(0.18 + (p.dF + 6) * 0.02, 0.08, 0.55);
      gHalo.addColorStop(0, "rgba(56,189,248," + ghAlpha.toFixed(2) + ")");
      gHalo.addColorStop(1, "rgba(15,23,42,0)");
      ctx.fillStyle = gHalo;
      ctx.beginPath(); ctx.arc(cx, cy, R + 34, 0, Math.PI * 2); ctx.fill();

      // Ocean globe
      ctx.save();
      ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.clip();
      const gOcn = ctx.createLinearGradient(cx - R, cy - R, cx + R, cy + R);
      gOcn.addColorStop(0, "#0284c7"); gOcn.addColorStop(1, "#0c4a6e");
      ctx.fillStyle = gOcn;
      ctx.fillRect(cx - R, cy - R, 2 * R, 2 * R);

      // Continents hint
      ctx.fillStyle = st.T > 268 ? "#16a34a" : "#cbd5e1";
      ctx.beginPath(); ctx.ellipse(cx - 18, cy - 8, 34, 22, -0.3, 0, Math.PI * 2); ctx.fill();
      ctx.beginPath(); ctx.ellipse(cx + 34, cy + 18, 26, 18, 0.4, 0, Math.PI * 2); ctx.fill();

      // Dynamic ice cap extending from poles toward equator based on st.alpha
      const iceFrac = clamp((st.alpha - 0.29) / 0.33, 0.04, 1.0);
      const iceH = iceFrac * R;
      ctx.fillStyle = "#f8fafc";
      ctx.fillRect(cx - R, cy - R, 2 * R, iceH);
      ctx.fillRect(cx - R, cy + R - iceH, 2 * R, iceH);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.beginPath();
      ctx.moveTo(cx - R, cy - R + iceH); ctx.lineTo(cx + R, cy - R + iceH);
      ctx.moveTo(cx - R, cy + R - iceH); ctx.lineTo(cx + R, cy + R - iceH);
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = "#7dd3fc"; ctx.lineWidth = 1.5;
      ctx.beginPath(); ctx.arc(cx, cy, R, 0, Math.PI * 2); ctx.stroke();

      // Animated SW rays from left & reflected albedo rays & OLR
      for (let i = 0; i < 5; i++) {
        const ry = cy - 64 + i * 32;
        const ph = (st.t * 0.85 + i * 0.2) % 1;
        drawArrow(ctx, 32, ry, cx - R - 6, ry, "#fbbf24", 2.2 + p.sRatio);
        const px = lerp(34, cx - R - 10, ph);
        ctx.fillStyle = "#fde047";
        ctx.beginPath(); ctx.arc(px, ry, 3.5, 0, Math.PI * 2); ctx.fill();
      }
      // Reflected SW proportional to albedo
      const refW = 1.0 + 4.0 * st.alpha;
      drawArrow(ctx, cx - R * 0.65, cy - 52, 54, cy - 118, "#e2e8f0", refW);
      ctx.fillStyle = "#e2e8f0"; ctx.font = "600 11px " + FONT_UI;
      ctx.fillText("反射 αS/4 (" + (st.alpha * 100).toFixed(0) + "%)", 34, 80);
      ctx.fillStyle = "#fde047";
      ctx.fillText("入射短波 S/4 = " + (340.2 * p.sRatio).toFixed(0) + " W/m²", 30, 356);

      // Outgoing OLR arrows to right + greenhouse back-radiation
      drawArrow(ctx, cx + R + 4, cy - 32, 444, cy - 66, "#f87171", 2.6);
      drawArrow(ctx, cx + R + 4, cy + 32, 444, cy + 66, "#f87171", 2.6);
      ctx.fillStyle = "#fca5a5";
      ctx.fillText("射出長波 OLR", 364, 128);
      ctx.fillText((st.Rout || 240).toFixed(1) + " W/m²", 364, 145);

      // Greenhouse return arc
      ctx.strokeStyle = "#fb923c"; ctx.lineWidth = 2.0; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.arc(cx + 12, cy, R + 18, -0.55, 0.55); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#fdba74"; ctx.font = "600 10.5px " + FONT_UI;
      ctx.fillText("温室効果逆放射 ΔF=" + (p.dF >= 0 ? "+" : "") + p.dF.toFixed(1), 296, 368);
      ctx.restore();

      // Right: Phase portrait R_in(T) vs R_out(T)
      const ax = drawAxes(
        ctx, 534, 52, 320, 294, [220, 315], [110, 310],
        [[230, "230"], [250, "250"], [273, "273"], [290, "290"], [310, "310"]],
        [[120, "120"], [160, "160"], [200, "200"], [240, "240"], [280, "280"]],
        "全球平均地上気温 T_s [K]", "放射フラックス [W m⁻²]"
      );
      const alphaFn = (T) => 0.62 - 0.32 * (0.5 + 0.5 * Math.tanh((T - 268.0) / 7.5));
      ctx.save();
      // R_in curve
      ctx.strokeStyle = "#d97706"; ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let T = 220; T <= 315; T += 1.5) {
        const rin = 340.2 * p.sRatio * (1 - alphaFn(T));
        const px = ax.mapX(T), py = ax.mapY(rin);
        if (T === 220) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // R_out curve
      ctx.strokeStyle = "#2563eb"; ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let T = 220; T <= 315; T += 2) {
        const rout = 205.0 + 2.15 * (T - 273.15) - p.dF;
        const px = ax.mapX(T), py = ax.mapY(clamp(rout, 110, 310));
        if (T === 220) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Current state marker
      const curX = ax.mapX(st.T), curY = ax.mapY(clamp(st.Rin, 110, 310));
      ctx.fillStyle = "#dc2626";
      ctx.beginPath(); ctx.arc(curX, curY, 6, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.6; ctx.stroke();

      ctx.font = "700 10.5px " + FONT_UI;
      ctx.fillStyle = "#b45309"; ctx.fillText("― 吸収短波 R_in(T)", 546, 70);
      ctx.fillStyle = "#1d4ed8"; ctx.fillText("― 射出長波 R_out(T)", 546, 86);
      ctx.fillStyle = "#dc2626"; ctx.fillText("● 現在の全球気温状態 T_s", 546, 102);
      ctx.restore();

      const net = (st.Rin || 0) - (st.Rout || 0);
      return "地上気温 T_s = " + st.T.toFixed(2) + " K (" + (st.T - 273.15).toFixed(1) + " ℃) ｜ アルベド α = " + st.alpha.toFixed(3) +
             " ｜ TOA不均衡 ΔR = " + (net >= 0 ? "+" : "") + net.toFixed(2) + " W/m²";
    }
  };

  // =========================================================================
  // 2. Ch 1: Keplerian Orbit, Precession & Latitude-Season Insolation
  // =========================================================================
  SIM_SPECS["kepler-insolation"] = {
    controls: [
      { key: "ecc", label: "軌道離心率 e", min: 0.00, max: 0.25, step: 0.005, val: 0.017, fmt: (v) => v.toFixed(3) },
      { key: "obl", label: "地軸傾斜角 ε [°]", min: 0.0, max: 54.0, step: 0.5, val: 23.4, fmt: (v) => v.toFixed(1) + "°" },
      { key: "omega", label: "近日点黄経 ω̃ [°]", min: 0, max: 360, step: 5, val: 283, fmt: (v) => v.toFixed(0) + "°" },
      { key: "lat", label: "注目緯度 φ [°]", min: -85, max: 85, step: 5, val: 65, fmt: (v) => (v >= 0 ? v + "°N" : (-v) + "°S") }
    ],
    presets: [
      { label: "現代地球 (e=0.017, ε=23.4°)", vals: { ecc: 0.017, obl: 23.4, omega: 283, lat: 65 } },
      { label: "間氷期型：高離心×北半球夏近日点", vals: { ecc: 0.058, obl: 24.4, omega: 90, lat: 65 } },
      { label: "氷期誘発型：低傾斜×北半球夏遠日点", vals: { ecc: 0.055, obl: 22.1, omega: 270, lat: 65 } },
      { label: "高傾斜惑星 (ε=45° 極域夏極大)", vals: { ecc: 0.12, obl: 45.0, omega: 90, lat: 75 } }
    ],
    init(st) { st.M = 0; },
    step(st, p, dt) {
      st.M = (st.M + dt * 0.85) % (Math.PI * 2);
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 452, 388, "ケプラー楕円軌道（面積速度一定）と地軸傾斜・昼夜境界", "#0f766e");
      drawPanelBox(ctx, 468, 8, 404, 388, "日平均大気上端日射量 Q_TOA(φ) の緯度プロファイルと季節曲線", "#7c3aed");

      // Solve Kepler equation M = E - e sin E
      const e = p.ecc;
      let E = st.M;
      for (let k = 0; k < 5; k++) E = E - (E - e * Math.sin(E) - st.M) / (1 - e * Math.cos(E));
      const nu = 2 * Math.atan2(Math.sqrt(1 + e) * Math.sin(E / 2), Math.sqrt(1 - e) * Math.cos(E / 2));
      const rRatio = (1 - e * e) / (1 + e * Math.cos(nu)); // r / a
      const lamS = nu + (p.omega * Math.PI) / 180;
      const epsRad = (p.obl * Math.PI) / 180;
      const sinDec = Math.sin(epsRad) * Math.sin(lamS);
      const dec = Math.asin(clamp(sinDec, -1, 1));

      // Draw orbit in left panel
      const ocx = 224, ocy = 216, aPx = 148, bPx = aPx * Math.sqrt(1 - e * e);
      const cFocus = aPx * e;
      ctx.save();
      ctx.fillStyle = "#0f172a";
      ctx.beginPath(); ctx.roundRect(18, 42, 432, 342, 7); ctx.fill();

      // Orbit ellipse centered at (ocx - cFocus, ocy), Sun at focus (ocx, ocy)!
      ctx.strokeStyle = "#475569"; ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
      ctx.beginPath(); ctx.ellipse(ocx - cFocus, ocy, aPx, bPx, 0, 0, Math.PI * 2); ctx.stroke();
      ctx.setLineDash([]);

      // Swept sector from Sun to Earth
      const ex = ocx + rRatio * aPx * Math.cos(nu);
      const ey = ocy - rRatio * aPx * Math.sin(nu);
      ctx.fillStyle = "rgba(251, 191, 36, 0.16)";
      ctx.beginPath();
      ctx.moveTo(ocx, ocy);
      for (let s = -0.35; s <= 0; s += 0.05) {
        const ang = nu + s / Math.max(0.3, rRatio * rRatio);
        const rr = (1 - e * e) / (1 + e * Math.cos(ang));
        ctx.lineTo(ocx + rr * aPx * Math.cos(ang), ocy - rr * aPx * Math.sin(ang));
      }
      ctx.closePath(); ctx.fill();

      // Sun at focus
      ctx.fillStyle = "#fbbf24";
      ctx.beginPath(); ctx.arc(ocx, ocy, 17, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#fef08a"; ctx.lineWidth = 3; ctx.stroke();

      // Earth on orbit with tilted axis
      ctx.fillStyle = "#38bdf8";
      ctx.beginPath(); ctx.arc(ex, ey, 11, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#f43f5e"; ctx.lineWidth = 2.2;
      const axDx = 19 * Math.sin(epsRad), axDy = 19 * Math.cos(epsRad);
      ctx.beginPath(); ctx.moveTo(ex - axDx, ey + axDy); ctx.lineTo(ex + axDx, ey - axDy); ctx.stroke();

      // Inset Day/Night cross-section at bottom-left
      const gx = 72, gy = 324, gr = 36;
      ctx.fillStyle = "#0284c7";
      ctx.beginPath(); ctx.arc(gx, gy, gr, 0, Math.PI * 2); ctx.fill();
      // Night hemisphere rotated by declination
      ctx.save();
      ctx.translate(gx, gy);
      ctx.rotate(-dec);
      ctx.fillStyle = "rgba(2, 6, 23, 0.72)";
      ctx.beginPath(); ctx.arc(0, 0, gr, -Math.PI / 2, Math.PI / 2); ctx.fill();
      // Axis & Selected Latitude line
      ctx.strokeStyle = "#fda4af"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.moveTo(0, -gr - 6); ctx.lineTo(0, gr + 6); ctx.stroke();
      ctx.restore();
      const latStr = p.lat >= 0 ? (p.lat + "°N") : ((-p.lat) + "°S");
      const phiObsRad = (p.lat * Math.PI) / 180;
      ctx.strokeStyle = "#fde047"; ctx.lineWidth = 1.8;
      ctx.beginPath();
      const ly = gy - gr * Math.sin(phiObsRad);
      const lw = gr * Math.cos(phiObsRad);
      ctx.moveTo(gx - lw, ly); ctx.lineTo(gx + lw, ly); ctx.stroke();

      ctx.fillStyle = "#fde047"; ctx.font = "600 10.2px " + FONT_UI;
      ctx.fillText("黄線: 注目緯度 φ = " + latStr, 122, 326);
      ctx.fillStyle = "#e2e8f0"; ctx.font = "600 10.5px " + FONT_UI;
      ctx.fillText("太陽赤緯 δ = " + ((dec * 180) / Math.PI).toFixed(1) + "°", 122, 345);
      ctx.fillText("距離比 r/a = " + rRatio.toFixed(3) + " (強度 ×" + (1 / (rRatio * rRatio)).toFixed(2) + ")", 122, 364);
      ctx.fillStyle = "#94a3b8";
      ctx.fillText("近日点", ocx + aPx * (1 - e) - 18, ocy - 12);
      ctx.fillText("遠日点", ocx - aPx * (1 + e) + 4, ocy - 12);
      ctx.restore();

      // Helper for daily-mean insolation Q(phi, dec, rRatio)
      function dailyInsol(phiRad, decRad, rr) {
        const arg = -Math.tan(phiRad) * Math.tan(decRad);
        const H0 = arg <= -1 ? Math.PI : (arg >= 1 ? 0 : Math.acos(arg));
        return (1361 / Math.PI) * (1 / (rr * rr)) * (H0 * Math.sin(phiRad) * Math.sin(decRad) + Math.cos(phiRad) * Math.cos(decRad) * Math.sin(H0));
      }

      // Right top (ax1): Instantaneous daily-mean Q_TOA(phi) vs latitude phi;
      // Red dot & dashed guide mark the active slider latitude phi = p.lat at current orbital position!
      const ax1 = drawAxes(
        ctx, 518, 48, 336, 134, [-90, 90], [0, 650],
        [[-90, "90°S"], [-45, "45°S"], [0, "赤道"], [45, "45°N"], [90, "90°N"]],
        [[0, "0"], [250, "250"], [500, "500"]],
        "緯度 φ", "Q_TOA [W/m²]"
      );
      ctx.save();
      const pxLat = ax1.mapX(p.lat);
      ctx.strokeStyle = "rgba(220, 38, 38, 0.45)"; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(pxLat, ax1.ay); ctx.lineTo(pxLat, ax1.ay + ax1.ah); ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = "#0f766e"; ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let deg = -89.5; deg <= 89.5; deg += 2) {
        const q = dailyInsol((deg * Math.PI) / 180, dec, rRatio);
        const px = ax1.mapX(deg), py = ax1.mapY(clamp(q, 0, 650));
        if (deg === -89.5) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      const qObsNow = dailyInsol(phiObsRad, dec, rRatio);
      ctx.fillStyle = "#dc2626";
      ctx.beginPath(); ctx.arc(pxLat, ax1.mapY(clamp(qObsNow, 0, 650)), 5.4, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.stroke();

      ctx.fillStyle = "rgba(255, 255, 255, 0.84)";
      ctx.fillRect(523, 52, 214, 30);
      ctx.font = "700 9.6px " + FONT_UI;
      ctx.fillStyle = "#0f766e"; ctx.fillText("― 現時点の緯度分布 Q_TOA(φ)", 527, 64);
      ctx.fillStyle = "#dc2626"; ctx.fillText("● 注目緯度 φ (" + latStr + ") の現在日射量", 527, 78);
      ctx.restore();

      // Right bottom (ax2): Full-year seasonal Q_TOA curve at selected latitude phi = p.lat vs solar longitude lambda_s;
      // Red dot & dashed cursor mark the planet's current orbital season phase lambda_s = curLsDeg!
      const ax2 = drawAxes(
        ctx, 518, 232, 336, 124, [0, 360], [0, 650],
        [[0, "春分"], [90, "夏至"], [180, "秋分"], [270, "冬至"], [360, "360°"]],
        [[0, "0"], [250, "250"], [500, "500"]],
        "太陽黄経 λ_s [°]（季節進行）", "Q_TOA(φ) [W/m²]"
      );
      ctx.save();
      const curLsDeg = (((lamS * 180) / Math.PI) % 360 + 360) % 360;
      const pxLs = ax2.mapX(curLsDeg);
      ctx.strokeStyle = "rgba(220, 38, 38, 0.45)"; ctx.lineWidth = 1.2; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(pxLs, ax2.ay); ctx.lineTo(pxLs, ax2.ay + ax2.ah); ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let lsDeg = 0; lsDeg <= 360; lsDeg += 4) {
        const lsR = (lsDeg * Math.PI) / 180;
        const nuAt = lsR - (p.omega * Math.PI) / 180;
        const rrAt = (1 - e * e) / (1 + e * Math.cos(nuAt));
        const decAt = Math.asin(clamp(Math.sin(epsRad) * Math.sin(lsR), -1, 1));
        const qAt = dailyInsol(phiObsRad, decAt, rrAt);
        const px = ax2.mapX(lsDeg), py = ax2.mapY(clamp(qAt, 0, 650));
        if (lsDeg === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.fillStyle = "#dc2626";
      ctx.beginPath(); ctx.arc(pxLs, ax2.mapY(clamp(qObsNow, 0, 650)), 5.4, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.stroke();

      ctx.fillStyle = "rgba(255, 255, 255, 0.84)";
      ctx.fillRect(523, 236, 224, 30);
      ctx.font = "700 9.6px " + FONT_UI;
      ctx.fillStyle = "#7c3aed"; ctx.fillText("― 注目緯度 φ (" + latStr + ") の年間日射曲線", 527, 248);
      ctx.fillStyle = "#dc2626"; ctx.fillText("● 現在の公転季節位相 (λ_s = " + curLsDeg.toFixed(0) + "°)", 527, 262);
      ctx.restore();

      return "太陽黄経 λ_s = " + curLsDeg.toFixed(0) + "° ｜ 太陽赤緯 δ = " + ((dec * 180) / Math.PI).toFixed(1) +
             "° ｜ 注目緯度 (" + latStr + ") 日平均日射 = " + qObsNow.toFixed(1) + " W/m²";
    }
  };

  // =========================================================================
  // 3. Ch 2: Staggered Grid (A vs C/AC) Gravity-Wave Dispersion & 2dx Mode
  // =========================================================================
  SIM_SPECS["grid-dispersion"] = {
    controls: [
      { key: "gridMode", label: "格子配置 (0=A格子, 1=C/AC格子)", min: 0, max: 1, step: 1, val: 1, fmt: (v) => (v > 0.5 ? "C / A–C 格子" : "コロケート A 格子") },
      { key: "k0", label: "波束中心波数 kΔx / π", min: 0.12, max: 0.96, step: 0.04, val: 0.72, fmt: (v) => v.toFixed(2) + " π" },
      { key: "invLr", label: "回転効果 Δx / L_R", min: 0.0, max: 1.5, step: 0.1, val: 0.4, fmt: (v) => v.toFixed(1) }
    ],
    presets: [
      { label: "C / A–C 格子：短波長も順方向へ正常伝播", vals: { gridMode: 1, k0: 0.72, invLr: 0.4 } },
      { label: "A 格子：kΔx > π/2 で逆向き群速度 (c_g < 0)!", vals: { gridMode: 0, k0: 0.72, invLr: 0.4 } },
      { label: "A 格子：2Δx チェッカーボード停滞モード", vals: { gridMode: 0, k0: 0.96, invLr: 0.4 } },
      { label: "長波長極限 (kΔx ≪ π: 両格子が一致)", vals: { gridMode: 0, k0: 0.16, invLr: 0.4 } }
    ],
    init(st, p) {
      const N = 64;
      st.N = N;
      st.h = new Float64Array(N);
      st.u = new Float64Array(N);
      st.v = new Float64Array(N);
      const kRad = p.k0 * Math.PI;
      for (let i = 0; i < N; i++) {
        const env = Math.exp(-Math.pow((i - 22) / 5.2, 2));
        st.h[i] = env * Math.cos(kRad * (i - 22));
        st.u[i] = st.h[i];
        st.v[i] = 0;
      }
      st.cfgKey = p.gridMode + "|" + p.k0;
    },
    step(st, p, dt) {
      const key = p.gridMode + "|" + p.k0;
      if (st.cfgKey !== key) this.init(st, p);
      const N = st.N, h = st.h, u = st.u, v = st.v;
      const dh = new Float64Array(N), du = new Float64Array(N), dv = new Float64Array(N);
      const sub = 6, ds = (dt * 6.0) / sub;
      const fCor = p.invLr;
      for (let s = 0; s < sub; s++) {
        if (p.gridMode > 0.5) {
          // Staggered C/AC grid: u_{i+1/2} sits between h_i and h_{i+1}
          for (let i = 0; i < N; i++) {
            const ip = (i + 1) % N, im = (i - 1 + N) % N;
            dh[i] = -(u[i] - u[im]);
            du[i] = -(h[ip] - h[i]) + fCor * v[i];
            dv[i] = -fCor * u[i];
          }
        } else {
          // Collocated A-grid: centered 2*dx differences!
          for (let i = 0; i < N; i++) {
            const ip = (i + 1) % N, im = (i - 1 + N) % N;
            dh[i] = -0.5 * (u[ip] - u[im]);
            du[i] = -0.5 * (h[ip] - h[im]) + fCor * v[i];
            dv[i] = -fCor * u[i];
          }
        }
        for (let i = 0; i < N; i++) {
          h[i] += 0.5 * ds * dh[i];
          u[i] += 0.5 * ds * du[i];
          v[i] += 0.5 * ds * dv[i];
        }
        // RK2 midpoint
        for (let i = 0; i < N; i++) {
          const ip = (i + 1) % N, im = (i - 1 + N) % N;
          if (p.gridMode > 0.5) {
            dh[i] = -(u[i] - u[im]);
            du[i] = -(h[ip] - h[i]) + fCor * v[i];
            dv[i] = -fCor * u[i];
          } else {
            dh[i] = -0.5 * (u[ip] - u[im]);
            du[i] = -0.5 * (h[ip] - h[im]) + fCor * v[i];
            dv[i] = -fCor * u[i];
          }
        }
        for (let i = 0; i < N; i++) {
          h[i] += 0.5 * ds * dh[i];
          u[i] += 0.5 * ds * du[i];
          v[i] += 0.5 * ds * dv[i];
        }
      }
    },
    draw(ctx, st, p) {
      const isC = p.gridMode > 0.5;
      drawPanelBox(ctx, 8, 8, 492, 388, "1次元浅水重力波パケット η_i(t) の離散格子伝播 (" + (isC ? "C / A–C 格子" : "A 格子") + ")", "#0f766e");
      drawPanelBox(ctx, 508, 8, 364, 388, "離散慣性重力波の分散関係 ω(kΔx) と群速度 c_g", "#1d4ed8");

      const axW = drawAxes(
        ctx, 54, 56, 430, 300, [0, 64], [-1.3, 1.3],
        [[0, "0"], [16, "16Δx"], [32, "32Δx"], [48, "48Δx"], [64, "64Δx"]],
        [[-1, "-1.0"], [0, "0"], [1, "+1.0"]],
        "空間格子インデックス i（初期位置 i=22 から右向き +x 伝播が物理真解）", "自由表面偏差 η_i"
      );
      ctx.save();
      // Initial position reference line i=22
      ctx.strokeStyle = "#94a3b8"; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(axW.mapX(22), axW.ay); ctx.lineTo(axW.mapX(22), axW.ay + axW.ah); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#64748b"; ctx.font = "600 10px " + FONT_UI;
      ctx.fillText("初期中心 (i=22) → 真の伝播方向 (+x)", axW.mapX(22) + 6, axW.ay + 16);

      ctx.strokeStyle = isC ? "#0f766e" : "#dc2626";
      ctx.lineWidth = 2.0;
      ctx.beginPath();
      for (let i = 0; i < st.N; i++) {
        const px = axW.mapX(i), py = axW.mapY(clamp(st.h[i], -1.28, 1.28));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      for (let i = 0; i < st.N; i++) {
        const px = axW.mapX(i), py = axW.mapY(clamp(st.h[i], -1.28, 1.28));
        ctx.fillStyle = isC ? "#0d9488" : "#ef4444";
        ctx.beginPath(); ctx.arc(px, py, 2.4, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();

      // Right: Dispersion curves (Exact continuum vs C-grid vs A-grid)
      const axD = drawAxes(
        ctx, 554, 56, 302, 298, [0, 1.0], [0, 3.3],
        [[0, "0"], [0.25, "0.25π"], [0.5, "0.5π"], [0.75, "0.75π"], [1.0, "π (2Δx)"]],
        [[0, "0"], [1, "1"], [2, "2"], [3, "3"]],
        "無次元波数 kΔx / π", "無次元角振動数 ω Δx / c₀"
      );
      const f2 = p.invLr * p.invLr;
      const wExact = (kn) => Math.sqrt(f2 + Math.pow(kn * Math.PI, 2));
      const wC = (kn) => Math.sqrt(f2 + Math.pow(2 * Math.sin((kn * Math.PI) / 2), 2));
      const wA = (kn) => Math.sqrt(f2 + Math.pow(Math.sin(kn * Math.PI), 2));

      const plotCurve = (fn, col, dash, lw) => {
        ctx.save();
        ctx.strokeStyle = col; ctx.lineWidth = lw;
        if (dash) ctx.setLineDash(dash);
        ctx.beginPath();
        for (let s = 0; s <= 100; s++) {
          const kn = s / 100;
          const px = axD.mapX(kn), py = axD.mapY(clamp(fn(kn), 0, 3.28));
          if (s === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
      };
      plotCurve(wExact, "#64748b", [4, 4], 1.6);
      plotCurve(wC, "#0f766e", null, 2.6);
      plotCurve(wA, "#dc2626", null, 2.4);

      const activeFn = isC ? wC : wA;
      const wCur = activeFn(p.k0);
      const dk = 0.005;
      const cg = (activeFn(clamp(p.k0 + dk, 0, 1)) - activeFn(clamp(p.k0 - dk, 0, 1))) / (2 * dk * Math.PI);
      ctx.fillStyle = isC ? "#0f766e" : "#dc2626";
      ctx.beginPath(); ctx.arc(axD.mapX(p.k0), axD.mapY(clamp(wCur, 0, 3.28)), 5.8, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.4; ctx.stroke();

      ctx.font = "700 10px " + FONT_UI;
      ctx.fillStyle = "#64748b"; ctx.fillText("--- 連続解析解", 564, 74);
      ctx.fillStyle = "#0f766e"; ctx.fillText("― C / A–C 格子 (単調 c_g > 0)", 564, 90);
      ctx.fillStyle = "#dc2626"; ctx.fillText("― A 格子 (kΔx>π/2 で折返し逆進!)", 564, 106);
      ctx.fillStyle = isC ? "#0f766e" : "#dc2626"; ctx.fillText("● 選択中の中心波数 kΔx", 564, 122);

      return (isC ? "C / A–C 格子" : "A 格子") + " ｜ 中心波数 kΔx = " + p.k0.toFixed(2) + "π ｜ 離散振動数 ω = " + wCur.toFixed(2) +
             " ｜ 群速度 c_g / c₀ = " + (cg >= 0 ? "+" : "") + cg.toFixed(2) + (cg < -0.02 ? " 【警告：偽の逆向きエネルギー伝播！】" : "");
    }
  };

  // =========================================================================
  // 4. Ch 3: Moist Parcel Adiabatic Ascent, LCL/LFC & WBF Mixed-Phase Cloud
  // =========================================================================
  SIM_SPECS["parcel-ascent"] = {
    controls: [
      { key: "T0", label: "地表気塊温度 T₀ [K]", min: 286, max: 306, step: 0.5, val: 300.0, fmt: (v) => v.toFixed(1) + " K" },
      { key: "RH0", label: "地表相対湿度 RH₀ [%]", min: 40, max: 96, step: 2, val: 78, fmt: (v) => v.toFixed(0) + "%" },
      { key: "lapseEnv", label: "環境減率 Γ_env [K/km]", min: 5.4, max: 8.0, step: 0.1, val: 6.6, fmt: (v) => v.toFixed(1) + " K/km" }
    ],
    presets: [
      { label: "熱帯暖湿対流 (高 CAPE)", vals: { T0: 302.0, RH0: 82, lapseEnv: 6.7 } },
      { label: "中緯度混合相積雲 (WBF 氷成長顕著)", vals: { T0: 293.0, RH0: 74, lapseEnv: 6.8 } },
      { label: "乾燥環境・安定成層 (低雲頂・対流抑制)", vals: { T0: 295.0, RH0: 52, lapseEnv: 5.7 } }
    ],
    init(st) { st.zParcel = 0; },
    step(st, p, dt) {
      st.zParcel = (st.zParcel + dt * 2.4) % 14.0;
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 430, 388, "湿潤気塊の上昇・LCL 凝結・混合相 WBF 氷晶遷移アニメーション", "#0f766e");
      drawPanelBox(ctx, 446, 8, 426, 388, "気塊 vs 環境温度プロファイル（CAPE/CIN）と雲水 q_c・雲氷 q_i", "#0284c7");

      // Integrate 1D moist parcel profile z = 0 .. 14 km
      const nz = 141;
      const zs = [], Tp = [], Te = [], qc = [], qi = [];
      const esat = (T) => 611.2 * Math.exp((17.67 * (T - 273.15)) / (T - 29.65));
      let Tcur = p.T0, pPa = 100000;
      const qt = (p.RH0 / 100) * (0.622 * esat(p.T0)) / (pPa - 0.378 * esat(p.T0));
      let zLCL = null, cape = 0, cin = 0;

      for (let k = 0; k < nz; k++) {
        const zKm = k * 0.1;
        const Tenv = (p.T0 - 1.2) - p.lapseEnv * Math.min(zKm, 11.8) + Math.max(0, zKm - 11.8) * 1.5;
        let qsat = (0.622 * esat(Tcur)) / Math.max(2000, pPa - 0.378 * esat(Tcur));
        let qcond = Math.max(0, qt - qsat);
        if (qcond > 1e-5 && zLCL === null) zLCL = zKm;
        const fliq = clamp((Tcur - 253.15) / 20.0, 0, 1);
        zs.push(zKm); Tp.push(Tcur); Te.push(Tenv);
        qc.push(qcond * fliq * 1000); qi.push(qcond * (1 - fliq) * 1000);

        if (k < nz - 1) {
          const dz = 100.0;
          const b = 9.81 * (Tcur - Tenv) / Tenv;
          if (b > 0) cape += b * dz; else if (zKm < 4.5) cin += -b * dz;
          // Moist vs dry adiabatic lapse rate
          const Lv = 2.5e6 * fliq + 2.834e6 * (1 - fliq);
          const gamma = qcond > 0
            ? 9.81 * (1 + (Lv * qsat) / (287.05 * Tcur)) / (1004 + (Lv * Lv * qsat * 0.622) / (287.05 * 287.05 * Tcur * Tcur))
            : 9.81 / 1004;
          pPa *= Math.exp((-9.81 * dz) / (287.05 * Tenv));
          Tcur -= gamma * dz;
        }
      }

      // Left visual column
      ctx.save();
      const colX = 68, colY = 46, colW = 344, colH = 326;
      const gSky = ctx.createLinearGradient(0, colY, 0, colY + colH);
      gSky.addColorStop(0, "#1e293b"); gSky.addColorStop(0.5, "#bae6fd"); gSky.addColorStop(1, "#e0f2fe");
      ctx.fillStyle = gSky;
      ctx.fillRect(colX, colY, colW, colH);
      ctx.strokeStyle = "#94a3b8"; ctx.strokeRect(colX, colY, colW, colH);
      const zToY = (zk) => colY + colH - (zk / 14.0) * colH;

      // Mixed-phase WBF band (253.15 K .. 273.15 K)
      let z0C = 0, zM20 = 14;
      for (let k = 0; k < nz; k++) {
        if (Tp[k] >= 273.15) z0C = zs[k];
        if (Tp[k] >= 253.15) zM20 = zs[k];
      }
      ctx.fillStyle = "rgba(124, 58, 237, 0.12)";
      ctx.fillRect(colX, zToY(zM20), colW, zToY(z0C) - zToY(zM20));
      ctx.strokeStyle = "#7c3aed"; ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(colX, zToY(z0C)); ctx.lineTo(colX + colW, zToY(z0C));
      ctx.moveTo(colX, zToY(zM20)); ctx.lineTo(colX + colW, zToY(zM20));
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#5b21b6"; ctx.font = "600 10px " + FONT_UI;
      ctx.fillText("0℃ 融解高度", colX + 6, zToY(z0C) - 4);
      ctx.fillText("-20℃ WBF氷化完了", colX + 6, zToY(zM20) - 4);

      if (zLCL !== null) {
        ctx.strokeStyle = "#0f766e"; ctx.lineWidth = 1.6; ctx.setLineDash([6, 3]);
        ctx.beginPath(); ctx.moveTo(colX, zToY(zLCL)); ctx.lineTo(colX + colW, zToY(zLCL)); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#0f766e";
        ctx.fillText("持ち上げ凝結高度 LCL (" + zLCL.toFixed(2) + " km)", colX + 148, zToY(zLCL) + 13);
      }

      // Animated rising air parcel bubble!
      const kIdx = clamp(Math.round(st.zParcel * 10), 0, nz - 1);
      const py = zToY(st.zParcel);
      const rBub = 22 + st.zParcel * 1.6; // expands as density drops!
      const pcx = colX + colW * 0.46;
      ctx.fillStyle = zLCL !== null && st.zParcel >= zLCL ? "rgba(255,255,255,0.88)" : "rgba(254,243,199,0.72)";
      ctx.strokeStyle = Tp[kIdx] > Te[kIdx] ? "#dc2626" : "#0284c7";
      ctx.lineWidth = 2.2;
      ctx.beginPath(); ctx.arc(pcx, py, rBub, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      // Draw droplets (blue circles) vs ice crystals (purple stars/diamonds) inside parcel
      const nDrop = Math.min(10, Math.round(qc[kIdx] * 2.2));
      const nIce = Math.min(10, Math.round(qi[kIdx] * 2.2));
      for (let i = 0; i < nDrop; i++) {
        const ang = i * 2.3 + st.zParcel;
        const rr = (rBub - 7) * ((i % 3 + 1) / 3.2);
        ctx.fillStyle = "#0284c7";
        ctx.beginPath(); ctx.arc(pcx + rr * Math.cos(ang), py + rr * Math.sin(ang), 2.8, 0, Math.PI * 2); ctx.fill();
      }
      for (let i = 0; i < nIce; i++) {
        const ang = i * 1.9 - st.zParcel + 1.0;
        const rr = (rBub - 7) * ((i % 3 + 1) / 3.2);
        const ix = pcx + rr * Math.cos(ang), iy = py + rr * Math.sin(ang);
        ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.moveTo(ix - 3.5, iy); ctx.lineTo(ix + 3.5, iy); ctx.moveTo(ix, iy - 3.5); ctx.lineTo(ix, iy + 3.5); ctx.stroke();
      }

      ctx.fillStyle = "#0f172a"; ctx.font = "700 10.5px " + FONT_UI;
      ctx.fillText("z=" + st.zParcel.toFixed(1) + " km, T_p=" + (Tp[kIdx] - 273.15).toFixed(1) + "℃", pcx + rBub + 6, py + 4);

      // Altitude ticks on left of colX
      ctx.textAlign = "right"; ctx.fillStyle = "#475569"; ctx.font = "500 10px " + FONT_UI;
      for (let zk = 0; zk <= 14; zk += 2) {
        ctx.fillText(zk + " km", colX - 6, zToY(zk) + 3.5);
      }
      ctx.restore();

      // Right sub-plot 1: Temperature deviation T_p - T_env (Buoyancy) & Right sub-plot 2: q_c, q_i
      const axB = drawAxes(
        ctx, 494, 52, 168, 304, [-8, 10], [0, 14],
        [[-5, "-5"], [0, "0"], [5, "+5"], [10, "+10"]],
        [[0, "0"], [4, "4"], [8, "8"], [12, "12"]],
        "浮力温度差 T_p − T_env [K]", "高度 z [km]"
      );
      ctx.save();
      ctx.strokeStyle = "#94a3b8"; ctx.beginPath(); ctx.moveTo(axB.mapX(0), axB.ay); ctx.lineTo(axB.mapX(0), axB.ay + axB.ah); ctx.stroke();
      // Shade CAPE > 0
      ctx.fillStyle = "rgba(239, 68, 68, 0.20)";
      ctx.beginPath();
      ctx.moveTo(axB.mapX(0), axB.mapY(0));
      for (let k = 0; k < nz; k++) ctx.lineTo(axB.mapX(clamp(Math.max(0, Tp[k] - Te[k]), -8, 10)), axB.mapY(zs[k]));
      ctx.lineTo(axB.mapX(0), axB.mapY(14));
      ctx.closePath(); ctx.fill();

      ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let k = 0; k < nz; k++) {
        const px = axB.mapX(clamp(Tp[k] - Te[k], -8, 10)), py2 = axB.mapY(zs[k]);
        if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
      }
      ctx.stroke();
      ctx.fillStyle = "#dc2626";
      ctx.beginPath(); ctx.arc(axB.mapX(clamp(Tp[kIdx] - Te[kIdx], -8, 10)), axB.mapY(st.zParcel), 5.0, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.4; ctx.stroke();
      ctx.font = "700 9.6px " + FONT_UI;
      ctx.fillStyle = "#dc2626"; ctx.fillText("● 上昇気塊の現在高度", 500, 68);
      ctx.restore();

      const axQ = drawAxes(
        ctx, 700, 52, 158, 304, [0, 14], [0, 14],
        [[0, "0"], [5, "5"], [10, "10"]],
        [[0, ""], [4, ""], [8, ""], [12, ""]],
        "凝結水量 q_c(青)・q_i(紫) [g/kg]", ""
      );
      ctx.save();
      ctx.strokeStyle = "#0284c7"; ctx.lineWidth = 2.3;
      ctx.beginPath();
      for (let k = 0; k < nz; k++) {
        const px = axQ.mapX(clamp(qc[k], 0, 14)), py2 = axQ.mapY(zs[k]);
        if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
      }
      ctx.stroke();
      ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 2.3;
      ctx.beginPath();
      for (let k = 0; k < nz; k++) {
        const px = axQ.mapX(clamp(qi[k], 0, 14)), py2 = axQ.mapY(zs[k]);
        if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
      }
      ctx.stroke();
      ctx.font = "700 10px " + FONT_UI;
      ctx.fillStyle = "#0284c7"; ctx.fillText("― 液相雲水 q_c", 708, 70);
      ctx.fillStyle = "#7c3aed"; ctx.fillText("― 氷相雲氷 q_i", 708, 86);
      ctx.restore();

      return "LCL = " + (zLCL !== null ? zLCL.toFixed(2) + " km" : "未飽和") +
             " ｜ CAPE = " + cape.toFixed(0) + " J/kg ｜ CIN = " + cin.toFixed(0) +
             " J/kg ｜ 現在高度 z=" + st.zParcel.toFixed(1) + " km (q_c=" + qc[kIdx].toFixed(1) + ", q_i=" + qi[kIdx].toFixed(1) + " g/kg)";
    }
  };

  // =========================================================================
  // 5. Ch 4: Multi-Layer 2-Stream Radiative Transfer & Cloud Overlap
  // =========================================================================
  SIM_SPECS["twostream-rad"] = {
    controls: [
      { key: "tauLow", label: "下層水雲 光学厚 τ_low", min: 0, max: 24, step: 0.5, val: 10.0, fmt: (v) => v.toFixed(1) },
      { key: "tauHigh", label: "上層巻雲 光学厚 τ_high", min: 0, max: 6, step: 0.2, val: 1.4, fmt: (v) => v.toFixed(1) },
      { key: "overlap", label: "2層雲の水平重なり度", min: 0.0, max: 1.0, step: 0.05, val: 0.85, fmt: (v) => Math.round(v * 100) + "%" },
      { key: "tauLW", label: "温室効果気体 長波光学厚", min: 0.5, max: 4.5, step: 0.1, val: 2.0, fmt: (v) => v.toFixed(1) }
    ],
    presets: [
      { label: "晴天大気 (雲なし温室効果)", vals: { tauLow: 0.0, tauHigh: 0.0, overlap: 0.85, tauLW: 2.0 } },
      { label: "海洋層積雲 (強い短波反射＋雲頂長波冷却)", vals: { tauLow: 15.0, tauHigh: 0.0, overlap: 0.85, tauLW: 2.2 } },
      { label: "高層薄い巻雲 (長波温室効果が短波反射を凌駕)", vals: { tauLow: 0.0, tauHigh: 1.8, overlap: 0.85, tauLW: 2.0 } },
      { label: "2層雲：ランダム最小重なり (被覆面積増大)", vals: { tauLow: 10.0, tauHigh: 2.0, overlap: 0.15, tauLW: 2.0 } }
    ],
    init(st) {
      st.photons = Array.from({ length: 34 }, (_, i) => ({
        x: (i * 37) % 360,
        y: (i * 53) % 300,
        kind: i < 20 ? "sw" : "lw",
        dir: i < 20 ? 1 : -1
      }));
    },
    step(st, p, dt) {
      const cFrac = 0.52;
      const lowX0 = 40, lowW = 360 * cFrac;
      const shift = (1 - p.overlap) * 360 * (1 - cFrac);
      const hiX0 = 40 + shift, hiW = 360 * cFrac;
      for (const ph of st.photons) {
        ph.y += ph.dir * dt * (ph.kind === "sw" ? 135 : 95);
        // Reflection checks
        if (ph.kind === "sw" && ph.dir > 0) {
          if (Math.abs(ph.y - 96) < 6 && ph.x >= hiX0 && ph.x <= hiX0 + hiW && Math.random() < p.tauHigh / (p.tauHigh + 7)) ph.dir = -1;
          if (Math.abs(ph.y - 226) < 7 && ph.x >= lowX0 && ph.x <= lowX0 + lowW && Math.random() < p.tauLow / (p.tauLow + 4)) ph.dir = -1;
        }
        if (ph.y > 316) {
          if (ph.kind === "sw") { ph.y = 12; ph.dir = 1; ph.x = (ph.x + 47) % 360; }
          else { ph.y = 314; ph.dir = -1; }
        }
        if (ph.y < 8) {
          if (ph.kind === "sw") { ph.y = 12; ph.dir = 1; ph.x = (ph.x + 61) % 360; }
          else { ph.y = 312; ph.dir = -1; ph.x = (ph.x + 53) % 360; }
        }
      }
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 444, 388, "2ストリーム短波・長波光子束と2層雲の重なり幾何（TICA / Max-Random）", "#0f766e");
      drawPanelBox(ctx, 460, 8, 412, 388, "正味放射加熱率プロファイル ∂T/∂t [K/day] と TOA 雲放射効果", "#dc2626");

      const bx = 42, by = 48, bw = 376, bh = 318;
      ctx.save();
      const gAtm = ctx.createLinearGradient(0, by, 0, by + bh);
      gAtm.addColorStop(0, "#0f172a"); gAtm.addColorStop(0.35, "#dbeafe"); gAtm.addColorStop(1, "#f0f9ff");
      ctx.fillStyle = gAtm; ctx.fillRect(bx, by, bw, bh);
      ctx.fillStyle = "#15803d"; ctx.fillRect(bx, by + bh - 12, bw, 12);

      const cFrac = 0.52;
      const lowW = bw * cFrac;
      const hiShift = (1 - p.overlap) * bw * (1 - cFrac);
      const totCover = clamp(cFrac + cFrac * (1 - p.overlap), cFrac, 1.0);

      // Upper cirrus slab (z ~ 10-12 km)
      if (p.tauHigh > 0.05) {
        ctx.fillStyle = "rgba(224, 231, 255, " + clamp(0.3 + p.tauHigh * 0.12, 0.3, 0.92).toFixed(2) + ")";
        ctx.strokeStyle = "#6366f1"; ctx.lineWidth = 1.6;
        ctx.beginPath(); ctx.roundRect(bx + hiShift, by + 84, lowW, 24, 8); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#312e81"; ctx.font = "700 10px " + FONT_UI;
        ctx.fillText("上層氷巻雲 (τ=" + p.tauHigh.toFixed(1) + ", T≈225 K)", bx + hiShift + 10, by + 100);
      }
      // Lower stratus slab (z ~ 1.5-3 km)
      if (p.tauLow > 0.05) {
        ctx.fillStyle = "rgba(241, 245, 249, " + clamp(0.45 + p.tauLow * 0.03, 0.45, 0.96).toFixed(2) + ")";
        ctx.strokeStyle = "#475569"; ctx.lineWidth = 1.8;
        ctx.beginPath(); ctx.roundRect(bx, by + 216, lowW, 30, 8); ctx.fill(); ctx.stroke();
        ctx.fillStyle = "#0f172a"; ctx.font = "700 10px " + FONT_UI;
        ctx.fillText("下層水雲 (τ=" + p.tauLow.toFixed(1) + ", T≈280 K)", bx + 10, by + 235);
      }

      // Photons
      for (const ph of st.photons) {
        const px = bx + 8 + ph.x, py = by + ph.y;
        ctx.fillStyle = ph.kind === "sw" ? (ph.dir > 0 ? "#f59e0b" : "#fde047") : "#ef4444";
        ctx.beginPath(); ctx.arc(px, py, 3.3, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = ctx.fillStyle; ctx.lineWidth = 1.4;
        ctx.beginPath(); ctx.moveTo(px, py); ctx.lineTo(px, py - ph.dir * 9); ctx.stroke();
      }
      ctx.fillStyle = "#ffffff"; ctx.font = "600 10.2px " + FONT_UI;
      ctx.fillText("総雲被覆率 C_tot = " + (totCover * 100).toFixed(0) + "% (黄: 短波光子 / 赤: 長波熱放射)", bx + 10, by + 18);
      ctx.restore();

      // Right: Compute 2-stream radiative heating rate profile Q_rad(z) [K/day]
      const axH = drawAxes(
        ctx, 514, 54, 336, 298, [-8, 6], [0, 16],
        [[-8, "-8"], [-4, "-4"], [0, "0"], [4, "+4"]],
        [[0, "0"], [4, "4"], [8, "8"], [12, "12"], [16, "16"]],
        "放射加熱率 ∂T/∂t [K day⁻¹]（青: 長波 / 橙: 短波 / 黒: 正味）", "高度 z [km]"
      );
      const nz = 81;
      const qSW = [], qLW = [], qNet = [], zArr = [];
      for (let k = 0; k < nz; k++) {
        const z = (k / (nz - 1)) * 16.0;
        zArr.push(z);
        let sw = 0.75 * Math.exp(-z / 9.0) + 0.45 * Math.exp(-Math.pow((z - 14.5) / 3.0, 2));
        let lw = -1.35 * (p.tauLW / 2.0) * Math.exp(-Math.pow((z - 5.5) / 5.5, 2));
        // Lower cloud top strong LW cooling & SW absorption (~ z = 3.0 km)
        if (p.tauLow > 0.1) {
          const ampL = Math.min(1, p.tauLow / 8.0) * cFrac;
          lw += -6.2 * ampL * Math.exp(-Math.pow((z - 3.1) / 0.45, 2)) + 1.8 * ampL * Math.exp(-Math.pow((z - 2.1) / 0.5, 2));
          sw += 2.1 * ampL * Math.exp(-Math.pow((z - 2.9) / 0.55, 2));
        }
        // High cirrus warming at base, slight cooling at top (~ z = 11 km)
        if (p.tauHigh > 0.1) {
          const ampH = Math.min(1, p.tauHigh / 2.5) * cFrac;
          lw += 2.2 * ampH * Math.exp(-Math.pow((z - 10.6) / 0.7, 2)) - 1.1 * ampH * Math.exp(-Math.pow((z - 11.7) / 0.5, 2));
          sw += 0.8 * ampH * Math.exp(-Math.pow((z - 11.2) / 0.7, 2));
        }
        qSW.push(sw); qLW.push(lw); qNet.push(sw + lw);
      }

      ctx.save();
      ctx.strokeStyle = "#94a3b8"; ctx.beginPath(); ctx.moveTo(axH.mapX(0), axH.ay); ctx.lineTo(axH.mapX(0), axH.ay + axH.ah); ctx.stroke();
      const drawProf = (arr, col, lw, dash) => {
        ctx.strokeStyle = col; ctx.lineWidth = lw;
        ctx.setLineDash(dash || []);
        ctx.beginPath();
        for (let k = 0; k < nz; k++) {
          const px = axH.mapX(clamp(arr[k], -8, 6)), py2 = axH.mapY(zArr[k]);
          if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
        }
        ctx.stroke();
      };
      drawProf(qLW, "#0284c7", 2.0, [5, 3]);
      drawProf(qSW, "#d97706", 2.0, [3, 3]);
      drawProf(qNet, "#0f172a", 2.7, null);
      ctx.restore();

      const swCRE = -totCover * (68 * (p.tauLow / (p.tauLow + 6)) + 18 * (p.tauHigh / (p.tauHigh + 4)));
      const lwCRE = cFrac * (11 * (1 - Math.exp(-p.tauLow * 0.6)) + 46 * (1 - Math.exp(-p.tauHigh * 0.75)));
      const netCRE = swCRE + lwCRE;
      return "総雲量 C_tot = " + (totCover * 100).toFixed(0) + "% ｜ 短波雲強制 SW_CRE = " + swCRE.toFixed(1) +
             " W/m² ｜ 長波雲強制 LW_CRE = +" + lwCRE.toFixed(1) + " W/m² ｜ 正味 CRE = " + (netCRE >= 0 ? "+" : "") + netCRE.toFixed(1) + " W/m²";
    }
  };

  // =========================================================================
  // 6. Ch 5: Cloud Microphysics, Non-Inductive Charging & Lightning / Sprite
  // =========================================================================
  SIM_SPECS["cloud-lightning"] = {
    controls: [
      { key: "wMax", label: "対流上昇流速度 w_max [m/s]", min: 3.0, max: 26.0, step: 0.5, val: 14.0, fmt: (v) => v.toFixed(1) + " m/s" },
      { key: "lwc", label: "過冷却雲水供給 [g/m³]", min: 0.3, max: 2.5, step: 0.1, val: 1.4, fmt: (v) => v.toFixed(1) },
      { key: "Trev", label: "帯電逆転温度 T_rev [℃]", min: -22, max: -10, step: 1, val: -15, fmt: (v) => v.toFixed(0) + " ℃" }
    ],
    presets: [
      { label: "大陸性強積乱雲 (頻繁な落雷＋スプライト)", vals: { wMax: 18.0, lwc: 1.8, Trev: -15 } },
      { label: "海洋性対流 (弱上昇流・低発雷率)", vals: { wMax: 5.5, lwc: 0.9, Trev: -15 } },
      { label: "低温逆転レジーム (正極性電荷層拡大)", vals: { wMax: 15.0, lwc: 2.2, Trev: -20 } }
    ],
    init(st) {
      st.charge = 0.25;
      st.flashTimer = 0;
      st.flashes = 0;
      st.lnoxScale = 0.2;
      st.particles = Array.from({ length: 42 }, (_, i) => ({
        x: (i * 29) % 260,
        z: (i * 0.37) % 14.5,
        kind: i % 2 === 0 ? "ice" : "graupel"
      }));
      st.bolt = [];
    },
    step(st, p, dt) {
      const chargeRate = 0.022 * Math.pow(p.wMax / 10, 1.35) * p.lwc;
      st.charge += chargeRate * dt;
      if (st.flashTimer > 0) st.flashTimer = Math.max(0, st.flashTimer - dt);
      if (st.charge >= 1.0) {
        st.charge = 0.22;
        st.flashTimer = 0.42;
        st.flashes += 1;
        st.lnoxScale = Math.min(1.4, st.lnoxScale + 0.18);
        // Generate jagged lightning bolt path
        st.bolt = [];
        let bx = 185;
        for (let s = 0; s <= 10; s++) {
          st.bolt.push([bx, s / 10]);
          bx += (Math.random() - 0.5) * 26;
        }
      }
      st.lnoxScale = Math.max(0.2, st.lnoxScale - 0.04 * dt);
      for (const pt of st.particles) {
        if (pt.kind === "ice") {
          pt.z += dt * (p.wMax * 0.22);
          if (pt.z > 13.8) { pt.z = 3.2; pt.x = (pt.x + 43) % 250; }
        } else {
          pt.z -= dt * 2.1;
          if (pt.z < 1.5) { pt.z = 11.2; pt.x = (pt.x + 67) % 250; }
        }
      }
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 456, 388, "霰–氷晶衝突帯電・三極電荷蓄積と雷放電／中間圏スプライト発光", "#d97706");
      drawPanelBox(ctx, 472, 8, 400, 388, "鉛直電場 E_z(z) vs 絶縁破壊閾値と C字型 LNOₓ 生成分布", "#1d4ed8");

      const bx = 46, by = 46, bw = 384, bh = 330;
      ctx.save();
      // Top band (by .. by+84): Mesosphere 50-95 km; Bottom band (by+84 .. by+bh): Troposphere 0-15 km
      ctx.fillStyle = "#090d16"; ctx.fillRect(bx, by, bw, 84);
      const gTrop = ctx.createLinearGradient(0, by + 84, 0, by + bh);
      gTrop.addColorStop(0, "#1e3a8a"); gTrop.addColorStop(1, "#bae6fd");
      ctx.fillStyle = gTrop; ctx.fillRect(bx, by + 84, bw, bh - 84);
      ctx.fillStyle = "#166534"; ctx.fillRect(bx, by + bh - 10, bw, 10);

      ctx.strokeStyle = "#475569"; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(bx, by + 84); ctx.lineTo(bx + bw, by + 84); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#94a3b8"; ctx.font = "600 9.8px " + FONT_UI;
      ctx.fillText("上部中間圏・下部熱圏 (50–95 km: TLE 発光領域)", bx + 8, by + 15);
      ctx.fillStyle = "#e2e8f0";
      ctx.fillText("対流圏積乱雲 (0–15 km)", bx + 8, by + 100);

      const zTropY = (zk) => by + bh - 10 - (zk / 15.0) * (bh - 94);
      const zRev = clamp(2.0 + (-p.Trev) * 0.34, 4.0, 10.5);

      // Cloud silhouette
      ctx.fillStyle = "rgba(241, 245, 249, 0.85)";
      ctx.beginPath(); ctx.roundRect(bx + 54, zTropY(13.8), 268, zTropY(1.4) - zTropY(13.8), 28); ctx.fill();

      // Charge layers growing in opacity with st.charge
      const cOp = clamp(0.2 + 0.65 * st.charge, 0.2, 0.88);
      ctx.fillStyle = "rgba(239, 68, 68, " + cOp.toFixed(2) + ")";
      ctx.beginPath(); ctx.ellipse(bx + 188, zTropY(11.6), 98, 20, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "rgba(37, 99, 235, " + cOp.toFixed(2) + ")";
      ctx.beginPath(); ctx.ellipse(bx + 188, zTropY(zRev - 0.5), 92, 22, 0, 0, Math.PI * 2); ctx.fill();
      ctx.fillStyle = "rgba(249, 115, 22, " + (cOp * 0.7).toFixed(2) + ")";
      ctx.beginPath(); ctx.ellipse(bx + 188, zTropY(2.6), 62, 13, 0, 0, Math.PI * 2); ctx.fill();

      ctx.strokeStyle = "#7c3aed"; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(bx + 44, zTropY(zRev)); ctx.lineTo(bx + 340, zTropY(zRev)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#5b21b6"; ctx.font = "700 9.8px " + FONT_UI;
      ctx.fillText("T_rev = " + p.Trev + "℃", bx + 338, zTropY(zRev) - 4);

      // Hydrometeor particles
      for (const pt of st.particles) {
        const px = bx + 66 + pt.x, py = zTropY(pt.z);
        if (pt.kind === "ice") {
          ctx.fillStyle = pt.z > zRev ? "#dc2626" : "#2563eb";
          ctx.fillRect(px - 2, py - 2, 4, 4);
        } else {
          ctx.fillStyle = pt.z > zRev ? "#1d4ed8" : "#ea580c";
          ctx.beginPath(); ctx.arc(px, py, 3.2, 0, Math.PI * 2); ctx.fill();
        }
      }

      // Active Lightning flash + Mesospheric Sprite & ELVES!
      if (st.flashTimer > 0) {
        const al = st.flashTimer / 0.42;
        ctx.strokeStyle = "rgba(253, 224, 71, " + al.toFixed(2) + ")";
        ctx.lineWidth = 3.6;
        ctx.beginPath();
        for (let i = 0; i < st.bolt.length; i++) {
          const px = bx + st.bolt[i][0];
          const py = lerp(zTropY(zRev), by + bh - 10, st.bolt[i][1]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();

        // Red Sprite & ELVES in mesosphere when wMax >= 12!
        if (p.wMax >= 11) {
          ctx.strokeStyle = "rgba(244, 63, 94, " + al.toFixed(2) + ")";
          ctx.lineWidth = 2.6;
          ctx.beginPath(); ctx.ellipse(bx + 188, by + 24, 96 * (1.2 - 0.4 * al), 7, 0, 0, Math.PI * 2); ctx.stroke();
          ctx.fillStyle = "rgba(239, 68, 68, " + (al * 0.85).toFixed(2) + ")";
          ctx.beginPath(); ctx.ellipse(bx + 188, by + 48, 22, 12, 0, 0, Math.PI * 2); ctx.fill();
          for (let dx = -18; dx <= 18; dx += 9) {
            ctx.beginPath(); ctx.moveTo(bx + 188 + dx * 0.5, by + 56); ctx.lineTo(bx + 188 + dx, by + 79); ctx.stroke();
          }
        }
      }
      ctx.restore();

      // Right plot: E_z(z) / E_init and C-shaped LNOx
      const axE = drawAxes(
        ctx, 524, 54, 330, 298, [-1.2, 1.4], [0, 15],
        [[-1.0, "-E_init"], [-0.5, "-0.5"], [0, "0"], [0.5, "+0.5"], [1.0, "+E_init"]],
        [[0, "0"], [3, "3"], [6, "6"], [9, "9"], [12, "12"], [15, "15"]],
        "規格化電場 E_z / E_init (青) と LNOₓ 生成分布 (緑)", "高度 z [km]"
      );
      ctx.save();
      ctx.strokeStyle = "#ef4444"; ctx.setLineDash([4, 3]);
      ctx.beginPath();
      ctx.moveTo(axE.mapX(1.0), axE.ay); ctx.lineTo(axE.mapX(1.0), axE.ay + axE.ah);
      ctx.moveTo(axE.mapX(-1.0), axE.ay); ctx.lineTo(axE.mapX(-1.0), axE.ay + axE.ah);
      ctx.stroke(); ctx.setLineDash([]);

      // Plot E_z(z)
      ctx.strokeStyle = "#1d4ed8"; ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let k = 0; k <= 75; k++) {
        const z = k * 0.2;
        const Ez = st.charge * (1.02 * Math.exp(-Math.pow((z - (zRev + 1.8)) / 2.0, 2)) - 0.85 * Math.exp(-Math.pow((z - (zRev - 2.2)) / 1.8, 2)));
        const px = axE.mapX(clamp(Ez, -1.18, 1.38)), py2 = axE.mapY(z);
        if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
      }
      ctx.stroke();

      // Plot C-shaped LNOx
      ctx.strokeStyle = "#0f766e"; ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let k = 0; k <= 75; k++) {
        const z = k * 0.2;
        const lnox = st.lnoxScale * (0.72 * Math.exp(-Math.pow((z - 1.5) / 1.6, 2)) + 0.16 + 0.92 * Math.exp(-Math.pow((z - 11.2) / 2.1, 2)));
        const px = axE.mapX(clamp(lnox, -1.18, 1.38)), py2 = axE.mapY(z);
        if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
      }
      ctx.stroke();
      ctx.restore();

      return "電場蓄積度 |E_max|/E_init = " + (st.charge * 100).toFixed(0) + "% ｜ 累積放電回数 = " + st.flashes +
             " 回 ｜ 帯電逆転高度 z_rev ≈ " + zRev.toFixed(1) + " km (" + p.Trev + " ℃)";
    }
  };

  // =========================================================================
  // 7. Ch 6 (Turbulence 1): PBL Eddies, Richardson Number & MYNN Level 2.5 TKE
  // =========================================================================
  SIM_SPECS["pbl-turbulence"] = {
    controls: [
      { key: "H0", label: "地表顕熱フラックス H₀ [W/m²]", min: -60, max: 320, step: 10, val: 200, fmt: (v) => (v >= 0 ? "+" : "") + v.toFixed(0) + " W/m²" },
      { key: "Ug", label: "上空地衡風速 U_g [m/s]", min: 2, max: 22, step: 1, val: 9, fmt: (v) => v.toFixed(0) + " m/s" },
      { key: "hc", label: "森林樹冠高 h_c [m]", min: 1, max: 30, step: 1, val: 16, fmt: (v) => v.toFixed(0) + " m" }
    ],
    presets: [
      { label: "昼間：自由対流サーマル混合 (Ri < 0)", vals: { H0: 240, Ug: 7, hc: 18 } },
      { label: "強風：中立シアー乱流 (Ri ≈ 0)", vals: { H0: 10, Ug: 20, hc: 15 } },
      { label: "夜間：安定成層と乱流崩壊 (Ri > Ri_c)", vals: { H0: -45, Ug: 6, hc: 16 } }
    ],
    init(st) {
      st.t = 0;
      st.tracers = Array.from({ length: 190 }, (_, i) => ({
        x: (i * 41) % 416,
        z: 0.03 + ((i * 73) % 97) / 100 * 1.15,
        seed: i * 1.37
      }));
    },
    step(st, p, dt) {
      st.t += dt;
      // Diagnose PBL top z_i [km], w_*, u_*, bulk Ri
      const ustar = 0.045 * p.Ug * (1 + 0.012 * p.hc);
      const zi = p.H0 >= 0 ? clamp(0.45 + 0.0032 * p.H0 + 0.02 * p.Ug, 0.35, 1.55) : clamp(0.18 + 0.015 * p.Ug, 0.14, 0.55);
      const wstar = p.H0 > 0 ? Math.pow((9.81 / 300) * (p.H0 / 1200) * (zi * 1000), 1 / 3) : 0;
      st.zi = zi; st.ustar = ustar; st.wstar = wstar;

      for (const tr of st.tracers) {
        const zn = tr.z / zi;
        const uMean = p.Ug * Math.pow(clamp(tr.z / 1.2, 0.02, 1.2), p.H0 >= 0 ? 0.16 : 0.45);
        // Coherent convective thermal eddies below z_i + shear turbulence
        let turbAmp = 0;
        if (tr.z < zi) {
          turbAmp = (ustar * 1.6 + wstar * 1.35 * Math.sin(Math.PI * clamp(zn, 0.02, 0.98)));
          if (p.H0 < -10) turbAmp *= Math.max(0.06, 1.0 + p.H0 / 65);
        } else {
          turbAmp = 0.06;
        }
        const kx = (2 * Math.PI) / (0.85 * zi * 260);
        const phase = kx * tr.x - st.t * 1.2;
        const wx = uMean * 11 + turbAmp * 26 * Math.cos(phase) * Math.cos(Math.PI * clamp(zn, 0, 1.2));
        const wz = turbAmp * 0.28 * Math.sin(phase) * Math.sin(Math.PI * clamp(zn, 0.03, 0.99)) +
                   0.12 * turbAmp * Math.sin(st.t * 3.8 + tr.seed);
        tr.x = (tr.x + wx * dt + 416) % 416;
        tr.z = clamp(tr.z + wz * dt, 0.02, 1.72);
      }
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 452, 388, "大気境界層（PBL）の乱流渦・森林粗度サブレイヤと逆転層 (z_i)", "#0f766e");
      drawPanelBox(ctx, 468, 8, 404, 388, "MYNN Level 2.5 乱流運動エネルギー TKE・渦拡散 K_H・Ri_g", "#7c3aed");

      const bx = 22, by = 44, bw = 424, bh = 334;
      const zToY = (zk) => by + bh - (zk / 1.8) * bh;
      const zi = st.zi || 1.0;

      ctx.save();
      const gBg = ctx.createLinearGradient(0, by, 0, by + bh);
      gBg.addColorStop(0, "#e0f2fe");
      gBg.addColorStop(1, p.H0 > 30 ? "#fef3c7" : (p.H0 < -10 ? "#dbeafe" : "#f1f5f9"));
      ctx.fillStyle = gBg; ctx.fillRect(bx, by, bw, bh);
      ctx.strokeStyle = "#94a3b8"; ctx.strokeRect(bx, by, bw, bh);

      // Forest canopy roughness sublayer at bottom
      const canH = Math.max(6, (p.hc / 1800) * bh * 4.5);
      ctx.fillStyle = "#14532d";
      ctx.fillRect(bx, by + bh - 5, bw, 5);
      for (let tx = bx + 10; tx < bx + bw - 8; tx += 18) {
        ctx.fillStyle = "#16a34a";
        ctx.beginPath();
        ctx.moveTo(tx, by + bh - 5 - canH);
        ctx.lineTo(tx - 7, by + bh - 5);
        ctx.lineTo(tx + 7, by + bh - 5);
        ctx.closePath(); ctx.fill();
      }

      // Coherent eddy loops inside PBL when turbulent
      const eddyStr = p.H0 >= 0 ? clamp((st.wstar + st.ustar) / 2.5, 0.15, 0.85) : clamp(0.35 + p.H0 / 160, 0.04, 0.35);
      if (eddyStr > 0.12) {
        ctx.strokeStyle = "rgba(15, 118, 110, " + (eddyStr * 0.45).toFixed(2) + ")";
        ctx.lineWidth = 1.6; ctx.setLineDash([5, 4]);
        const nRolls = Math.max(2, Math.round(bw / (zi * 155)));
        const rw = bw / nRolls;
        for (let r = 0; r < nRolls; r++) {
          const rcx = bx + ((r * rw + st.t * p.Ug * 3.5) % bw);
          const rcy = zToY(zi * 0.52);
          ctx.beginPath(); ctx.ellipse(rcx, rcy, rw * 0.36, (zi / 1.8) * bh * 0.38, 0, 0, Math.PI * 2); ctx.stroke();
        }
        ctx.setLineDash([]);
      }

      // Inversion height z_i line
      ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2.0; ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(bx, zToY(zi)); ctx.lineTo(bx + bw, zToY(zi)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#b91c1c"; ctx.font = "700 10.5px " + FONT_UI;
      ctx.fillText("境界層頂・エントレインメント逆転層 z_i = " + (zi * 1000).toFixed(0) + " m", bx + 10, zToY(zi) - 6);

      // Lagrangian tracer parcels colored by vertical buoyancy / altitude
      for (const tr of st.tracers) {
        const px = bx + 4 + tr.x, py = zToY(tr.z);
        const warm = tr.z < zi && p.H0 > 0;
        ctx.fillStyle = tr.z > zi ? "#64748b" : (warm ? "#ea580c" : "#0284c7");
        ctx.beginPath(); ctx.arc(px, py, tr.z < zi ? 2.8 : 2.1, 0, Math.PI * 2); ctx.fill();
      }
      ctx.restore();

      // Right profiles: TKE e(z) [m²/s²], Eddy diffusivity K_H / 20, and Ri_g
      const axP = drawAxes(
        ctx, 518, 54, 336, 298, [-0.5, 4.0], [0, 1.8],
        [[0, "0"], [0.25, "Ri_c"], [1, "1"], [2, "2"], [3, "3"], [4, "4"]],
        [[0, "0"], [0.5, "0.5"], [1.0, "1.0"], [1.5, "1.5"]],
        "TKE [m²/s²] (橙) ／ 渦拡散 K_H/30 (緑) ／ Ri_g (紫)", "高度 z [km]"
      );
      ctx.save();
      // Critical Ri_c = 0.25 vertical line
      ctx.strokeStyle = "#a855f7"; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(axP.mapX(0.25), axP.ay); ctx.lineTo(axP.mapX(0.25), axP.ay + axP.ah); ctx.stroke();
      ctx.setLineDash([]);

      const nz = 73;
      const zArr = [], tkeArr = [], khArr = [], riArr = [];
      for (let k = 0; k < nz; k++) {
        const z = (k / (nz - 1)) * 1.8;
        zArr.push(z);
        const zn = z / zi;
        let tke = 0.02, kh = 0.01, ri = 0.8;
        if (zn <= 1.05) {
          const shape = Math.pow(Math.max(0, 1 - zn * 0.92), 1.4);
          tke = (st.ustar * st.ustar * 3.8 + st.wstar * st.wstar * 0.65 * Math.sin(Math.PI * clamp(zn, 0.05, 0.95))) * shape;
          if (p.H0 < -5) tke *= Math.max(0.05, 1 + p.H0 / 65);
          kh = (0.4 * z * 1000 * Math.sqrt(Math.max(0, tke)) * Math.max(0, 1 - zn)) / 30.0;
          ri = p.H0 >= 0 ? -0.35 * (p.H0 / 200) * (1 - zn) + 0.35 * Math.pow(zn, 3) : 0.12 + (-p.H0 / 50) * (0.15 + 0.6 * zn);
        } else {
          ri = 1.2;
        }
        tkeArr.push(tke); khArr.push(kh); riArr.push(ri);
      }

      const drawL = (arr, col, lw) => {
        ctx.strokeStyle = col; ctx.lineWidth = lw;
        ctx.beginPath();
        for (let k = 0; k < nz; k++) {
          const px = axP.mapX(clamp(arr[k], -0.48, 3.98)), py2 = axP.mapY(zArr[k]);
          if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
        }
        ctx.stroke();
      };
      drawL(tkeArr, "#ea580c", 2.6);
      drawL(khArr, "#0f766e", 2.4);
      drawL(riArr, "#7c3aed", 2.0);
      ctx.restore();

      const riMid = riArr[Math.min(nz - 1, Math.round((0.5 * zi / 1.8) * nz))];
      return "境界層高度 z_i = " + (zi * 1000).toFixed(0) + " m ｜ 摩擦速度 u_* = " + st.ustar.toFixed(2) +
             " m/s ｜ 対流速度 w_* = " + st.wstar.toFixed(2) + " m/s ｜ 中層 Ri_g = " + riMid.toFixed(2) +
             (riMid > 0.25 ? " (安定成層による乱流減衰)" : " (活発な乱流混合)");
    }
  };

  // =========================================================================
  // 8. Ch 6.4 (Turbulence 2): Live 2D Fluid Vorticity Solver, KH Roll-up & Cascade
  // =========================================================================
  SIM_SPECS["turbulence-cascade"] = {
    controls: [
      { key: "Cs", label: "Smagorinsky 渦粘性係数 C_s", min: 0.02, max: 0.36, step: 0.02, val: 0.10, fmt: (v) => v.toFixed(2) },
      { key: "shear", label: "背景シアー不安定強制", min: 0.0, max: 1.0, step: 0.05, val: 0.35, fmt: (v) => v.toFixed(2) },
      { key: "presetMode", label: "初期渦場 (0=KH不安定, 1=乱流渦合体)", min: 0, max: 1, step: 1, val: 0, fmt: (v) => (v < 0.5 ? "KHせん断渦列" : "多渦乱流合体") }
    ],
    presets: [
      { label: "ケルビン・ヘルムホルツ渦巻き発生", vals: { Cs: 0.08, shear: 0.40, presetMode: 0 } },
      { label: "自由減衰乱流と逆エネルギーカスケード (渦合体)", vals: { Cs: 0.06, shear: 0.00, presetMode: 1 } },
      { label: "強 Smagorinsky 散逸 (微細フィラメント平滑化)", vals: { Cs: 0.32, shear: 0.25, presetMode: 0 } }
    ],
    init(st, p) {
      const N = 56;
      st.N = N;
      st.w = new Float32Array(N * N);
      st.psi = new Float32Array(N * N);
      st.img = null;
      st.modeSnap = p.presetMode;
      for (let j = 0; j < N; j++) {
        for (let i = 0; i < N; i++) {
          const x = (i / N) * Math.PI * 2, y = (j / N) * Math.PI * 2;
          let val = 0;
          if (p.presetMode < 0.5) {
            // Double shear layer (Kelvin-Helmholtz billow instability!)
            const y1 = Math.PI * 0.65, y2 = Math.PI * 1.35;
            val = 3.6 / Math.pow(Math.cosh((y - y1) / 0.22), 2) -
                  3.6 / Math.pow(Math.cosh((y - y2) / 0.22), 2) +
                  0.45 * Math.sin(2 * x) * Math.exp(-Math.pow((y - y1) / 0.35, 2)) +
                  0.45 * Math.cos(2 * x + 0.7) * Math.exp(-Math.pow((y - y2) / 0.35, 2));
          } else {
            val = 2.8 * (Math.sin(3 * x) * Math.cos(3 * y) + 0.7 * Math.cos(4 * x + 1.1) * Math.sin(2 * y - 0.5) +
                         0.5 * Math.sin(5 * x - 0.8) * Math.sin(5 * y + 0.4));
          }
          st.w[j * N + i] = val;
        }
      }
    },
    onPointer(st, normX, normY, dxNorm, dyNorm) {
      // Allow reader to stir eddies directly on the fluid canvas!
      if (normX < 0.02 || normX > 0.52 || normY < 0.1 || normY > 0.92) return;
      const N = st.N;
      const gx = ((normX - 0.03) / 0.47) * N;
      const gy = ((normY - 0.12) / 0.78) * N;
      const curlImpulse = clamp((dxNorm - dyNorm) * 85, -4.5, 4.5) || 2.8;
      for (let dj = -3; dj <= 3; dj++) {
        for (let di = -3; di <= 3; di++) {
          const ii = (Math.round(gx) + di + N) % N;
          const jj = (Math.round(gy) + dj + N) % N;
          st.w[jj * N + ii] = clamp(st.w[jj * N + ii] + curlImpulse * Math.exp(-(di * di + dj * dj) / 3.5), -8, 8);
        }
      }
    },
    step(st, p, dt) {
      if (st.modeSnap !== p.presetMode) this.init(st, p);
      const N = st.N, w = st.w, psi = st.psi;
      const dx = (2 * Math.PI) / N;
      const dx2 = dx * dx;

      // Solve Nabla^2 psi = -w via SOR relaxation (14 iterations is fast & accurate on 56x56)
      for (let it = 0; it < 14; it++) {
        for (let j = 0; j < N; j++) {
          const jp = ((j + 1) % N) * N, jm = ((j - 1 + N) % N) * N, jc = j * N;
          for (let i = 0; i < N; i++) {
            const ip = (i + 1) % N, im = (i - 1 + N) % N;
            const target = 0.25 * (psi[jc + ip] + psi[jc + im] + psi[jp + i] + psi[jm + i] + dx2 * w[jc + i]);
            psi[jc + i] += 1.55 * (target - psi[jc + i]);
          }
        }
      }

      // Semi-Lagrangian advection + Smagorinsky strain-dependent subgrid viscosity!
      const wNew = new Float32Array(N * N);
      const dtSim = Math.min(0.055, dt * 1.4);
      let ke = 0, ens = 0;
      for (let j = 0; j < N; j++) {
        const jp = ((j + 1) % N) * N, jm = ((j - 1 + N) % N) * N, jc = j * N;
        const y = (j / N) * Math.PI * 2;
        const fShear = p.shear * 0.45 * (Math.exp(-Math.pow((y - Math.PI * 0.65) / 0.26, 2)) - Math.exp(-Math.pow((y - Math.PI * 1.35) / 0.26, 2)));
        for (let i = 0; i < N; i++) {
          const ip = (i + 1) % N, im = (i - 1 + N) % N;
          const u = -(psi[jp + i] - psi[jm + i]) / (2 * dx);
          const v = (psi[jc + ip] - psi[jc + im]) / (2 * dx);
          ke += 0.5 * (u * u + v * v);
          ens += 0.5 * w[jc + i] * w[jc + i];

          // Backtrace departure point
          let srcX = i - (u * dtSim) / dx;
          let srcY = j - (v * dtSim) / dx;
          srcX = ((srcX % N) + N) % N;
          srcY = ((srcY % N) + N) % N;
          const i0 = Math.floor(srcX), j0 = Math.floor(srcY);
          const fx = srcX - i0, fy = srcY - j0;
          const i1 = (i0 + 1) % N, j1 = (j0 + 1) % N;
          const adv = (1 - fx) * (1 - fy) * w[j0 * N + i0] + fx * (1 - fy) * w[j0 * N + i1] +
                      (1 - fx) * fy * w[j1 * N + i0] + fx * fy * w[j1 * N + i1];

          // Local vorticity gradient / strain proxy for Smagorinsky eddy viscosity nu_SGS = (Cs * dx)^2 |S|
          const lap = (w[jc + ip] + w[jc + im] + w[jp + i] + w[jm + i] - 4 * w[jc + i]) / dx2;
          const sMag = Math.abs(w[jc + i]) + 0.8;
          const nuSgs = Math.pow(p.Cs * dx, 2) * sMag + 0.0004;
          wNew[jc + i] = clamp(adv + dtSim * (nuSgs * lap + fShear), -8, 8);
        }
      }
      st.w.set(wNew);
      st.ke = ke / (N * N);
      st.ens = ens / (N * N);
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 456, 388, "2次元ナビエ・ストークス乱流渦度場 ζ(x,y,t)（ドラッグで渦注入可！）", "#0f766e");
      drawPanelBox(ctx, 472, 8, 400, 388, "乱流エネルギースペクトル E(k) とコルモゴロフ / エンストロフィー勾配", "#7c3aed");

      const N = st.N, w = st.w;
      const fx = 26, fy = 46, fSize = 334;
      if (!st.offCanvas) {
        st.offCanvas = document.createElement("canvas");
        st.offCanvas.width = N;
        st.offCanvas.height = N;
      }
      const octx = st.offCanvas.getContext("2d");
      const img = octx.createImageData(N, N);
      const data = img.data;
      for (let idx = 0; idx < N * N; idx++) {
        const val = clamp(w[idx] / 4.2, -1, 1);
        // Diverging scientific colormap: Blue (-1) -> Crisp White/Slate (0) -> Teal/Orange/Crimson (+1)
        let r, g, b;
        if (val >= 0) {
          r = Math.round(248 - 28 * val);
          g = Math.round(250 - 165 * Math.pow(val, 0.85));
          b = Math.round(252 - 215 * Math.pow(val, 0.7));
        } else {
          const a = -val;
          r = Math.round(248 - 225 * Math.pow(a, 0.75));
          g = Math.round(250 - 140 * Math.pow(a, 0.85));
          b = Math.round(252 - 35 * a);
        }
        data[idx * 4] = r; data[idx * 4 + 1] = g; data[idx * 4 + 2] = b; data[idx * 4 + 3] = 255;
      }
      octx.putImageData(img, 0, 0);

      ctx.save();
      ctx.imageSmoothingEnabled = true;
      ctx.drawImage(st.offCanvas, fx, fy, fSize, fSize);
      ctx.strokeStyle = "#64748b"; ctx.lineWidth = 1.2; ctx.strokeRect(fx, fy, fSize, fSize);

      // Colorbar on right of fluid square
      const cbx = fx + fSize + 14, cby = fy + 24, cbw = 14, cbh = 250;
      const gCb = ctx.createLinearGradient(0, cby, 0, cby + cbh);
      gCb.addColorStop(0, "#dc2626"); gCb.addColorStop(0.5, "#f8fafc"); gCb.addColorStop(1, "#1d4ed8");
      ctx.fillStyle = gCb; ctx.fillRect(cbx, cby, cbw, cbh);
      ctx.strokeRect(cbx, cby, cbw, cbh);
      ctx.fillStyle = "#334155"; ctx.font = "600 9.8px " + FONT_UI;
      ctx.fillText("+ζ (反時計)", cbx + 18, cby + 8);
      ctx.fillText("0", cbx + 18, cby + cbh / 2 + 3);
      ctx.fillText("−ζ (時計)", cbx + 18, cby + cbh - 2);
      ctx.fillText("🖱 マウスで", cbx - 2, cby + cbh + 24);
      ctx.fillText("なぞると渦発生", cbx - 2, cby + cbh + 38);
      ctx.restore();

      // Compute radial wavenumber spectrum E(k) via 1D horizontal/vertical DFT slices!
      const kMax = 20;
      const Ek = new Float64Array(kMax + 1);
      for (let k = 1; k <= kMax; k++) {
        let powSum = 0;
        for (let row = 0; row < N; row += 4) {
          let re = 0, im = 0;
          for (let i = 0; i < N; i++) {
            const ang = (2 * Math.PI * k * i) / N;
            const v = w[row * N + i];
            re += v * Math.cos(ang); im -= v * Math.sin(ang);
          }
          powSum += (re * re + im * im) / (N * N * k * k);
        }
        Ek[k] = Math.max(1e-6, powSum / (N / 4));
      }

      const axS = drawAxes(
        ctx, 524, 56, 330, 294, [0, 1.32], [-5.2, 0.5],
        [[0, "k=1"], [0.48, "k=3"], [0.78, "k=6"], [1.0, "k=10"], [1.3, "k=20"]],
        [[-5, "10⁻⁵"], [-3, "10⁻³"], [-1, "10⁻¹"], [0, "10⁰"]],
        "対数波数 log₁₀(k)（右ほど微細渦スケール）", "運動エネルギースペクトル E(k)"
      );
      ctx.save();
      // Reference slopes k^-5/3 and k^-3
      ctx.strokeStyle = "#94a3b8"; ctx.setLineDash([4, 3]); ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(axS.mapX(0.2), axS.mapY(-0.5)); ctx.lineTo(axS.mapX(1.25), axS.mapY(-0.5 - 1.67 * 1.05)); ctx.stroke();
      ctx.strokeStyle = "#cbd5e1";
      ctx.beginPath(); ctx.moveTo(axS.mapX(0.3), axS.mapY(-0.7)); ctx.lineTo(axS.mapX(1.25), axS.mapY(-0.7 - 3.0 * 0.95)); ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let k = 1; k <= kMax; k++) {
        const lk = Math.log10(k), le = clamp(Math.log10(Ek[k]), -5.15, 0.45);
        const px = axS.mapX(lk), py = axS.mapY(le);
        if (k === 1) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.font = "600 10px " + FONT_UI;
      ctx.fillStyle = "#475569"; ctx.fillText("--- k⁻⁵/³ (3D慣性小領域)", 692, 86);
      ctx.fillStyle = "#64748b"; ctx.fillText("--- k⁻³ (エンストロフィーカスケード)", 662, 104);
      ctx.fillStyle = "#7c3aed"; ctx.fillText("― 実測スペクトル E(k) (高波数を C_s が散逸)", 538, 336);
      ctx.restore();

      return "平均運動エネルギー K = " + (st.ke || 0).toFixed(3) + " ｜ エンストロフィー Z = ½⟨ζ²⟩ = " + (st.ens || 0).toFixed(2) +
             " ｜ Smagorinsky C_s = " + p.Cs.toFixed(2);
    }
  };
  // =========================================================================
  // 9. Ch 7: EEO Stomatal Optimal Control, Farquhar Ac/Aj & Transpiration WUE
  // =========================================================================
  SIM_SPECS["eeo-stomata"] = {
    controls: [
      { key: "PAR", label: "光量子束密度 PAR [μmol/m²/s]", min: 60, max: 1800, step: 30, val: 1100, fmt: (v) => v.toFixed(0) },
      { key: "ca", label: "大気 CO₂ 濃度 c_a [ppm]", min: 220, max: 1000, step: 20, val: 420, fmt: (v) => v.toFixed(0) + " ppm" },
      { key: "VPD", label: "大気飽差 VPD [kPa]", min: 0.3, max: 4.5, step: 0.1, val: 1.2, fmt: (v) => v.toFixed(1) + " kPa" },
      { key: "betaW", label: "土壌水分ストレス β_soil", min: 0.15, max: 1.00, step: 0.05, val: 0.95, fmt: (v) => v.toFixed(2) }
    ],
    presets: [
      { label: "湿潤・強光 (気孔開大・Rubisco A_c 律速)", vals: { PAR: 1400, ca: 420, VPD: 0.9, betaW: 1.00 } },
      { label: "乾燥熱波 (高 VPD & 土壌乾燥で気孔閉鎖)", vals: { PAR: 1500, ca: 420, VPD: 3.6, betaW: 0.35 } },
      { label: "高 CO₂ 環境 (800 ppm: 気孔縮小・高水利用効率)", vals: { PAR: 1200, ca: 800, VPD: 1.4, betaW: 0.90 } },
      { label: "弱光・陰葉 (電子伝達 A_j 律速)", vals: { PAR: 180, ca: 420, VPD: 0.8, betaW: 1.00 } }
    ],
    init(st) {
      st.t = 0;
      st.mols = Array.from({ length: 28 }, (_, i) => ({
        phase: i / 28,
        kind: i % 2 === 0 ? "co2" : "h2o",
        lane: (i % 5) - 2
      }));
    },
    step(st, p, dt) { st.t += dt; },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 424, 388, "気孔孔辺細胞の開閉応答と CO₂ 吸収 / H₂O 蒸散分子流", "#15803d");
      drawPanelBox(ctx, 440, 8, 432, 388, "Farquhar A_c・A_j 双曲線共律速と EEO 最適気孔動作点 (c_i*, A*)", "#0f766e");

      // Compute EEO optimal chi = ci / ca = xi / (xi + sqrt(VPD)) * betaW adjustment
      const gammaS = 42.0, KcKm = 460.0, Vcmax = 75.0;
      const J = (165.0 * 0.34 * p.PAR) / Math.sqrt(Math.pow(165.0, 2) + Math.pow(0.34 * p.PAR, 2));
      const xi = 14.5 * Math.sqrt(p.betaW);
      const chi = clamp(gammaS / p.ca + (1 - gammaS / p.ca) * (xi / (xi + Math.sqrt(p.VPD * 10))), 0.22, 0.94);
      const ciStar = Math.max(gammaS + 2, chi * p.ca);

      const evalA = (ciVal) => {
        const ac = Vcmax * Math.max(0, ciVal - gammaS) / (ciVal + KcKm);
        const aj = (J / 4.0) * Math.max(0, ciVal - gammaS) / (ciVal + 2 * gammaS);
        const th = 0.90;
        const disc = Math.max(0, Math.pow(ac + aj, 2) - 4 * th * ac * aj);
        return { ac, aj, a: ((ac + aj) - Math.sqrt(disc)) / (2 * th) };
      };
      const op = evalA(ciStar);
      const Astar = op.a * Math.pow(p.betaW, 0.35);
      const gsc = Astar / Math.max(8, p.ca - ciStar); // mol/m2/s for CO2
      const gsw = 1.6 * gsc;
      const Etrans = gsw * (p.VPD / 101.3) * 1000; // mmol H2O / m2 / s
      const openFrac = clamp(gsw / 0.42, 0.08, 1.0);

      // Left: Cross-section of Leaf epidermis, Guard cells, Stomatal pore, Mesophyll chloroplasts
      ctx.save();
      const bx = 24, by = 46, bw = 392, bh = 330;
      ctx.fillStyle = "#f0f9ff"; ctx.fillRect(bx, by, bw, 138); // Atmosphere above pore
      ctx.fillStyle = "#dcfce7"; ctx.fillRect(bx, by + 178, bw, bh - 178); // Mesophyll interior

      // Chloroplasts in mesophyll
      for (let cx = bx + 42; cx < bx + bw - 30; cx += 64) {
        ctx.fillStyle = "#22c55e";
        ctx.beginPath(); ctx.ellipse(cx, by + 292, 22, 11, 0.2, 0, Math.PI * 2); ctx.fill();
        ctx.strokeStyle = "#15803d"; ctx.stroke();
      }
      ctx.fillStyle = "#14532d"; ctx.font = "700 10.5px " + FONT_UI;
      ctx.fillText("葉肉細胞間隙 (c_i* = " + ciStar.toFixed(0) + " ppm, 飽和蒸気 e_sat)", bx + 68, by + 322);
      ctx.fillStyle = "#0369a1";
      ctx.fillText("葉外大気 (c_a = " + p.ca + " ppm, VPD = " + p.VPD.toFixed(1) + " kPa)", bx + 78, by + 24);

      // Epidermis & dynamic guard cells around pore center x = pcx
      const pcx = bx + bw / 2, pyGate = by + 158;
      const poreHalf = 6 + 38 * openFrac;
      ctx.fillStyle = "#86efac"; ctx.strokeStyle = "#15803d"; ctx.lineWidth = 2;
      ctx.beginPath(); ctx.roundRect(bx + 6, pyGate - 18, pcx - poreHalf - (bx + 6) - 18, 36, 8); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.roundRect(pcx + poreHalf + 18, pyGate - 18, bx + bw - 6 - (pcx + poreHalf + 18), 36, 8); ctx.fill(); ctx.stroke();

      // Left & right guard cells
      ctx.fillStyle = "#4ade80";
      ctx.beginPath(); ctx.ellipse(pcx - poreHalf - 10, pyGate, 14, 22, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
      ctx.beginPath(); ctx.ellipse(pcx + poreHalf + 10, pyGate, 14, 22, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      // Animated CO2 (green moving down) & H2O (sky blue moving up) molecules
      const speed = 0.25 + 0.95 * openFrac;
      for (const m of st.mols) {
        const ph = (m.phase + st.t * speed * (m.kind === "co2" ? 0.55 : 0.75)) % 1;
        const spread = m.lane * (poreHalf * 0.36 + Math.abs(ph - 0.5) * 42);
        const my = m.kind === "co2" ? lerp(by + 36, by + 276, ph) : lerp(by + 276, by + 36, ph);
        const mx = pcx + spread;
        ctx.fillStyle = m.kind === "co2" ? "#16a34a" : "#0284c7";
        ctx.beginPath(); ctx.arc(mx, my, m.kind === "co2" ? 4.0 : 3.2, 0, Math.PI * 2); ctx.fill();
      }
      ctx.fillStyle = "#166534"; ctx.font = "700 10px " + FONT_UI;
      ctx.fillText("気孔開度 " + Math.round(openFrac * 100) + "% (g_sw = " + gsw.toFixed(2) + " mol/m²/s)", bx + 14, pyGate - 26);
      ctx.restore();

      // Right: A-ci plot
      const cMax = Math.max(500, p.ca + 40);
      const ax = drawAxes(
        ctx, 492, 54, 362, 298, [0, cMax], [0, 38],
        [[0, "0"], [200, "200"], [400, "400"], [cMax > 700 ? 800 : 500, cMax > 700 ? "800" : "500"]],
        [[0, "0"], [10, "10"], [20, "20"], [30, "30"]],
        "葉内 CO₂ 濃度 c_i [ppm]", "純同化速度 A [μmol m⁻² s⁻¹]"
      );
      ctx.save();
      const plotA = (keyName, col, dash, lw) => {
        ctx.strokeStyle = col; ctx.lineWidth = lw; ctx.setLineDash(dash || []);
        ctx.beginPath();
        let started = false;
        for (let ci = gammaS; ci <= cMax; ci += 8) {
          const r = evalA(ci);
          const val = (keyName === "a" ? r.a * Math.pow(p.betaW, 0.35) : r[keyName]);
          const px = ax.mapX(ci), py = ax.mapY(clamp(val, 0, 37.8));
          if (!started) { ctx.moveTo(px, py); started = true; } else ctx.lineTo(px, py);
        }
        ctx.stroke();
      };
      plotA("ac", "#2563eb", [5, 3], 1.9);
      plotA("aj", "#d97706", [4, 3], 1.9);
      plotA("a", "#15803d", null, 2.8);

      // Stomatal supply line from (ca, 0) to (ci*, A*)
      ctx.setLineDash([]);
      ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2.2;
      ctx.beginPath();
      ctx.moveTo(ax.mapX(Math.min(cMax, p.ca)), ax.mapY(0));
      ctx.lineTo(ax.mapX(ciStar), ax.mapY(clamp(Astar, 0, 37.8)));
      ctx.stroke();

      ctx.fillStyle = "#dc2626";
      ctx.beginPath(); ctx.arc(ax.mapX(ciStar), ax.mapY(clamp(Astar, 0, 37.8)), 5.8, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.5; ctx.stroke();

      ctx.font = "700 10px " + FONT_UI;
      ctx.fillStyle = "#2563eb"; ctx.fillText("--- A_c (Rubisco)", 504, 72);
      ctx.fillStyle = "#d97706"; ctx.fillText("--- A_j (電子伝達)", 504, 88);
      ctx.fillStyle = "#15803d"; ctx.fillText("― 共律速曲線 A(c_i)", 504, 104);
      ctx.fillStyle = "#dc2626"; ctx.fillText("― EEO 気孔供給線 (傾き -g_sc)", 504, 120);
      ctx.fillStyle = "#dc2626"; ctx.fillText("● EEO 最適動作点 (c_i*, A*)", 504, 136);
      ctx.restore();

      const wue = Astar / Math.max(0.05, Etrans);
      return "光合成 A* = " + Astar.toFixed(1) + " μmol/m²/s ｜ 葉内/大気比 χ = c_i/c_a = " + (ciStar / p.ca).toFixed(2) +
             " ｜ 蒸散 E = " + Etrans.toFixed(2) + " mmol/m²/s ｜ 水利用効率 A/E = " + wue.toFixed(1) + " μmol/mmol";
    }
  };

  // =========================================================================
  // 10. Ch 8 (Gravity Waves): Internal Gravity Wave Propagation & Critical Level
  // =========================================================================
  SIM_SPECS["gravity-waves"] = {
    controls: [
      { key: "N", label: "成層度 N [×10⁻² s⁻¹]", min: 0.8, max: 2.4, step: 0.1, val: 1.5, fmt: (v) => v.toFixed(1) },
      { key: "dU", label: "上空背景風シアー ΔŪ [m/s]", min: -34, max: 28, step: 2, val: -22, fmt: (v) => (v >= 0 ? "+" : "") + v.toFixed(0) + " m/s" },
      { key: "cPhase", label: "波の水平位相速度 c [m/s]", min: 0, max: 20, step: 1, val: 0, fmt: (v) => v.toFixed(0) + " m/s" },
      { key: "amp", label: "励起振幅（山岳高 / 対流強制）", min: 0.3, max: 1.8, step: 0.1, val: 1.0, fmt: (v) => v.toFixed(1) }
    ],
    presets: [
      { label: "山岳定常波 (c=0)：逆風シアーでの臨界層吸収！", vals: { N: 1.5, dU: -22, cPhase: 0, amp: 1.0 } },
      { label: "成層圏への順風高高度伝播と密度減少砕波", vals: { N: 1.8, dU: 16, cPhase: 0, amp: 1.2 } },
      { label: "対流起源の東進重力波 (c=+12 m/s) 臨界層吸収", vals: { N: 1.4, dU: 22, cPhase: 12, amp: 1.1 } }
    ],
    init(st) { st.t = 0; },
    step(st, p, dt) { st.t += dt * 2.4; },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 496, 388, "内部重力波 (x, z) 断面：下向き位相速度 c_p と上向き群速度 c_g・臨界層砕波", "#0f766e");
      drawPanelBox(ctx, 512, 8, 360, 388, "運動量フラックス τ_gw(z) と平均流加速 ∂Ū/∂t プロファイル", "#1d4ed8");

      const bx = 46, by = 46, bw = 442, bh = 326;
      const zMax = 32.0; // km
      const U0 = p.cPhase === 0 ? 15.0 : 2.0;
      const Ubar = (z) => U0 + p.dU * (z / zMax);
      // Find critical altitude z_c where Ubar(z) == cPhase
      let zCrit = null;
      for (let z = 0.5; z <= zMax; z += 0.25) {
        if ((Ubar(z - 0.25) - p.cPhase) * (Ubar(z) - p.cPhase) <= 0) { zCrit = z; break; }
      }

      // Compute WKB vertical phase integral phi_z(z), wave amplitude, saturation & tau(z)
      const nz = 129;
      const zArr = [], phZ = [0], ampArr = [], tauArr = [], dragArr = [];
      const kHoriz = (2 * Math.PI) / 48.0; // km^-1
      const Nval = p.N * 0.01; // s^-1
      let curTau = 1.0 * p.amp * p.amp;
      let broken = false;
      for (let k = 0; k < nz; k++) {
        const z = (k / (nz - 1)) * zMax;
        zArr.push(z);
        const Uint = Ubar(z) - p.cPhase; // intrinsic wind [m/s]
        if (zCrit !== null && z >= zCrit - 0.4) broken = true;
        const mLocal = broken ? 0 : clamp((Nval * 1000) / Math.max(1.4, Math.abs(Uint)), 0.15, 7.5); // rad/km
        if (k > 0) phZ.push(phZ[k - 1] - Math.sign(Uint || 1) * mLocal * (zMax / (nz - 1)));

        // Density factor exp(z / 2H) grows amplitude until saturation threshold |Uint|!
        const rhoScale = Math.exp(z / 14.5);
        const satCap = broken ? 0.0 : clamp(Math.abs(Uint) / 14.0, 0.0, 1.8);
        const rawAmp = p.amp * 0.65 * rhoScale * Math.sqrt(Math.max(0.2, Math.abs(U0 - p.cPhase)) / Math.max(1.2, Math.abs(Uint)));
        const effAmp = Math.min(rawAmp, satCap);
        if (rawAmp > satCap && !broken) {
          curTau = Math.min(curTau, Math.pow(satCap / Math.max(0.1, rhoScale * 0.65), 2));
        }
        if (broken) curTau *= 0.45;
        ampArr.push(effAmp);
        tauArr.push(curTau);
      }
      const sgnDrag = Math.sign((p.cPhase - U0) || -1);
      for (let k = 0; k < nz; k++) {
        const km = Math.max(0, k - 1), kp = Math.min(nz - 1, k + 1);
        const dtau = (tauArr[kp] - tauArr[km]) / ((kp - km) * (zMax / (nz - 1)));
        const rhoInv = Math.exp(zArr[k] / 12.0) * 0.35;
        dragArr.push(clamp(-sgnDrag * dtau * rhoInv * 8.0, -14, 14));
      }

      // Render 2D (x, z) w'(x,z,t) color shading + isentropes theta(z)
      const nx = 88, nzImg = 64;
      if (!st.gwCanvas) {
        st.gwCanvas = document.createElement("canvas");
        st.gwCanvas.width = nx;
        st.gwCanvas.height = nzImg;
      }
      const gctx = st.gwCanvas.getContext("2d");
      const img = gctx.createImageData(nx, nzImg);
      const d = img.data;
      const omegaAnim = p.cPhase === 0 ? 1.8 : 2.6; // animate intrinsic wave phase progression clearly!
      for (let j = 0; j < nzImg; j++) {
        const z = ((nzImg - 1 - j) / (nzImg - 1)) * zMax;
        const kIdx = clamp(Math.round((z / zMax) * (nz - 1)), 0, nz - 1);
        const a = ampArr[kIdx];
        const pz = phZ[kIdx];
        for (let i = 0; i < nx; i++) {
          const xKm = (i / nx) * 144.0;
          const envX = Math.exp(-Math.pow((xKm - 70 - z * 0.45) / 46.0, 2));
          const wave = clamp(a * envX * Math.cos(kHoriz * xKm + pz - st.t * omegaAnim), -1.1, 1.1) / 1.1;
          const idx = (j * nx + i) * 4;
          if (wave >= 0) {
            d[idx] = 246; d[idx + 1] = Math.round(248 - 135 * wave); d[idx + 2] = Math.round(250 - 175 * wave);
          } else {
            const aw = -wave;
            d[idx] = Math.round(246 - 195 * aw); d[idx + 1] = Math.round(248 - 105 * aw); d[idx + 2] = 252;
          }
          d[idx + 3] = 255;
        }
      }
      gctx.putImageData(img, 0, 0);

      ctx.save();
      ctx.drawImage(st.gwCanvas, bx, by, bw, bh - 14);
      ctx.strokeStyle = "#64748b"; ctx.strokeRect(bx, by, bw, bh - 14);

      const zToY = (zk) => by + bh - 14 - (zk / zMax) * (bh - 14);

      // Isentrope lines theta(x, z)
      ctx.strokeStyle = "rgba(15, 23, 42, 0.42)"; ctx.lineWidth = 1.2;
      for (let zLev = 3; zLev < zMax; zLev += 3.5) {
        const kIdx = clamp(Math.round((zLev / zMax) * (nz - 1)), 0, nz - 1);
        ctx.beginPath();
        for (let i = 0; i <= 72; i++) {
          const xKm = (i / 72) * 144.0;
          const envX = Math.exp(-Math.pow((xKm - 70 - zLev * 0.45) / 46.0, 2));
          const dzDisp = ampArr[kIdx] * 1.35 * envX * Math.sin(kHoriz * xKm + phZ[kIdx] - st.t * omegaAnim);
          const px = bx + (i / 72) * bw, py = zToY(clamp(zLev + dzDisp, 0.2, zMax - 0.2));
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }

      // Critical level z_c marker & wave-breaking turbulence symbols
      if (zCrit !== null) {
        const yc = zToY(zCrit);
        ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2.2; ctx.setLineDash([6, 4]);
        ctx.beginPath(); ctx.moveTo(bx, yc); ctx.lineTo(bx + bw, yc); ctx.stroke();
        ctx.setLineDash([]);
        ctx.fillStyle = "#b91c1c"; ctx.font = "700 10.5px " + FONT_UI;
        ctx.fillText("⚡ 臨界高度 z_c = " + zCrit.toFixed(1) + " km (Ū = c: 鉛直波長 λ_z → 0・砕波吸収！)", bx + 10, yc - 6);
      }

      // Orthogonal c_g (upward energy) vs c_p (downward phase) vector diagram overlay
      const vx0 = bx + 235, vy0 = zToY(Math.min(11, zCrit ? zCrit * 0.52 : 11));
      drawArrow(ctx, vx0, vy0, vx0 + 28, vy0 - 52, "#15803d", 2.8);
      drawArrow(ctx, vx0, vy0, vx0 - 38, vy0 + 22, "#7c3aed", 2.4);
      ctx.font = "700 10.2px " + FONT_UI;
      ctx.fillStyle = "#14532d"; ctx.fillText("群速度 c_g (エネルギー上向き)", vx0 + 32, vy0 - 48);
      ctx.fillStyle = "#5b21b6"; ctx.fillText("位相速度 c_p (等位相面は下向き!)", vx0 - 155, vy0 + 34);

      // Mountain ridge or convective source at bottom
      ctx.fillStyle = "#334155";
      ctx.beginPath();
      ctx.moveTo(bx, by + bh);
      for (let i = 0; i <= 80; i++) {
        const px = bx + (i / 80) * bw;
        const mH = p.cPhase === 0 ? 22 * p.amp * Math.exp(-Math.pow((i - 38) / 7.5, 2)) : 6;
        ctx.lineTo(px, by + bh - 14 - mH);
      }
      ctx.lineTo(bx + bw, by + bh); ctx.closePath(); ctx.fill();
      if (p.cPhase > 0) {
        ctx.fillStyle = "#ea580c";
        ctx.beginPath(); ctx.ellipse(bx + 195, by + bh - 24, 28, 12, 0, 0, Math.PI * 2); ctx.fill();
        ctx.fillStyle = "#ffffff"; ctx.font = "700 9.5px " + FONT_UI;
        ctx.fillText("移動対流熱源", bx + 168, by + bh - 21);
      }

      // Left altitude ticks
      ctx.textAlign = "right"; ctx.fillStyle = "#475569"; ctx.font = "500 9.8px " + FONT_UI;
      for (let zk = 0; zk <= 32; zk += 8) ctx.fillText(zk + "km", bx - 5, zToY(zk) + 3);
      ctx.restore();

      // Right plot: Wave stress tau_gw(z) & Mean-flow acceleration dU/dt
      const axR = drawAxes(
        ctx, 558, 54, 298, 298, [-14, 14], [0, 32],
        [[-12, "-12"], [-6, "-6"], [0, "0"], [6, "+6"], [12, "+12"]],
        [[0, "0"], [8, "8"], [16, "16"], [24, "24"], [32, "32"]],
        "波フラックス τ×6 (青) ／ 平均風加速 ∂Ū/∂t [m/s/day] (赤)", "高度 z [km]"
      );
      ctx.save();
      ctx.strokeStyle = "#94a3b8"; ctx.beginPath(); ctx.moveTo(axR.mapX(0), axR.ay); ctx.lineTo(axR.mapX(0), axR.ay + axR.ah); ctx.stroke();

      ctx.strokeStyle = "#0284c7"; ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let k = 0; k < nz; k++) {
        const px = axR.mapX(clamp(tauArr[k] * 6.0 * sgnDrag, -13.8, 13.8)), py2 = axR.mapY(zArr[k]);
        if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
      }
      ctx.stroke();

      ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2.6;
      ctx.beginPath();
      for (let k = 0; k < nz; k++) {
        const px = axR.mapX(clamp(dragArr[k], -13.8, 13.8)), py2 = axR.mapY(zArr[k]);
        if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
      }
      ctx.stroke();
      ctx.restore();

      const lz0 = ((2 * Math.PI * Math.abs(U0 - p.cPhase)) / (Nval * 1000)).toFixed(1);
      return "下層鉛直波長 λ_z(0) = " + lz0 + " km ｜ " +
             (zCrit !== null ? ("臨界高度 z_c = " + zCrit.toFixed(1) + " km で完全吸収・強運動量沈着") : "臨界層なし（成層圏上層で密度減少に伴う飽和砕波）") +
             " ｜ c_pz < 0 と c_gz > 0 の直交関係を確認";
    }
  };

  // =========================================================================
  // 11. Ch 8.6-8.7: Embedded CRM Superparameterization & OSSP Self-Distillation
  // =========================================================================
  SIM_SPECS["sp-ossp"] = {
    controls: [
      { key: "sst", label: "海面水温強制 SST [K]", min: 297.0, max: 306.0, step: 0.5, val: 301.5, fmt: (v) => v.toFixed(1) + " K" },
      { key: "ent", label: "中層乾燥エントレインメント抑制", min: 0.1, max: 1.0, step: 0.05, val: 0.35, fmt: (v) => v.toFixed(2) },
      { key: "fTeach", label: "教師 CRM サンプリング率", min: 0.03, max: 0.30, step: 0.01, val: 0.10, fmt: (v) => Math.round(v * 100) + "%" }
    ],
    presets: [
      { label: "熱帯暖水プール対流 (OSSP 高精度収束)", vals: { sst: 302.0, ent: 0.30, fTeach: 0.10 } },
      { label: "+4K 温暖化急変ジャンプ (ゼロ事前学習からオンライン追従!)", vals: { sst: 306.0, ent: 0.25, fTeach: 0.15 } },
      { label: "乾燥中層・Tokioka エントレインメントによる浅雲抑制", vals: { sst: 300.0, ent: 0.85, fTeach: 0.10 } }
    ],
    init(st, p) {
      st.t = 0;
      st.weights = new Float64Array(32); // Student OSSP vertical basis weights
      st.emaErr = 0.65;
      st.lastSst = p.sst;
      st.plumes = [
        { x: 95, age: 0.1 },
        { x: 245, age: 0.55 },
        { x: 350, age: 0.82 }
      ];
    },
    step(st, p, dt) {
      st.t += dt;
      if (Math.abs(p.sst - st.lastSst) > 0.4) {
        st.emaErr = Math.min(1.0, st.emaErr + Math.abs(p.sst - st.lastSst) * 0.18);
        st.lastSst = p.sst;
      }
      // Target Teacher CRM Q1(z) profile [K/day]
      const zTop = clamp(14.5 - 7.5 * p.ent + (p.sst - 300) * 0.55, 4.5, 16.2);
      const ampQ = Math.max(1.2, (p.sst - 295.5) * 1.65 * (1.15 - 0.55 * p.ent));
      st.zTop = zTop;
      st.q1True = new Float64Array(32);
      st.q1Pred = new Float64Array(32);
      const lr = 1.8 * p.fTeach * dt * 6.0;
      let err2 = 0, massSum = 0, residSum = 0;
      for (let k = 0; k < 32; k++) {
        const z = (k / 31) * 17.0;
        const rho = Math.exp(-z / 8.0);
        const qTrue = z <= zTop ? ampQ * Math.sin((Math.PI * z) / zTop) * (1 + 0.25 * (z / zTop)) - 0.8 * Math.exp(-z / 1.4) : -0.35 * Math.exp(-(z - zTop));
        st.q1True[k] = qTrue;
        st.weights[k] += lr * (qTrue - st.weights[k]);
        st.q1Pred[k] = st.weights[k];
        massSum += rho;
        residSum += rho * (st.q1Pred[k] - qTrue);
      }
      // Hard column enthalpy conservation projection!
      const corr = residSum / massSum;
      for (let k = 0; k < 32; k++) {
        st.q1Pred[k] -= corr;
        const diff = st.q1Pred[k] - st.q1True[k];
        err2 += diff * diff;
      }
      st.emaErr = 0.92 * st.emaErr + 0.08 * Math.sqrt(err2 / 32);

      for (const pl of st.plumes) {
        pl.age = (pl.age + dt * 0.22) % 1.0;
      }
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 464, 388, "周期 2D CRM カーテン（積雲上昇流・冷気プール衝突・エントレインメント）", "#0f766e");
      drawPanelBox(ctx, 480, 8, 392, 388, "教師 CRM 見かけ熱源 Q₁(z) vs 生徒 OSSP オンライン学習・保存射影", "#ea580c");

      const bx = 26, by = 46, bw = 428, bh = 328;
      const zToY = (zk) => by + bh - 12 - (zk / 17.0) * (bh - 12);
      ctx.save();
      const gCrm = ctx.createLinearGradient(0, by, 0, by + bh);
      gCrm.addColorStop(0, "#0f172a"); gCrm.addColorStop(0.35, "#bae6fd"); gCrm.addColorStop(1, "#e0f2fe");
      ctx.fillStyle = gCrm; ctx.fillRect(bx, by, bw, bh);
      ctx.fillStyle = "#0284c7"; ctx.fillRect(bx, by + bh - 12, bw, 12); // warm ocean surface

      // Sponge layer & Gravity-wave handoff level (15-17 km)
      ctx.fillStyle = "rgba(124, 58, 237, 0.16)";
      ctx.fillRect(bx, by, bw, 34);
      ctx.fillStyle = "#e2e8f0"; ctx.font = "600 9.6px " + FONT_UI;
      ctx.fillText("CRM 上端リッド & 重力波運動量ハンドオフ抽出層", bx + 10, by + 16);

      // Animate 3 convective plumes + cold pools inside periodic 2D CRM domain
      const zTop = st.zTop || 12;
      for (const pl of st.plumes) {
        const cx = bx + pl.x;
        const grow = Math.sin(Math.PI * pl.age);
        const hCur = Math.max(1.8, zTop * grow);
        const wPlume = 20 + 12 * grow;

        // Cloud column & anvil if tall
        ctx.fillStyle = "rgba(255, 255, 255, " + (0.45 + 0.45 * grow).toFixed(2) + ")";
        ctx.strokeStyle = "#64748b"; ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.roundRect(cx - wPlume, zToY(hCur), wPlume * 2, zToY(1.1) - zToY(hCur), 14);
        ctx.fill(); ctx.stroke();
        if (hCur > 9.5) {
          ctx.beginPath(); ctx.ellipse(cx, zToY(hCur) + 10, wPlume * 2.1, 12, 0, 0, Math.PI * 2); ctx.fill();
        }
        // Updraft arrow
        drawArrow(ctx, cx, zToY(0.8), cx, zToY(hCur * 0.88), "#dc2626", 2.2);

        // Lateral dry-air entrainment arrows proportional to p.ent
        if (p.ent > 0.25) {
          const ey = zToY(Math.min(hCur * 0.55, 5.5));
          drawArrow(ctx, cx - wPlume - 22, ey, cx - wPlume + 2, ey, "#d97706", 1.4 + p.ent);
          drawArrow(ctx, cx + wPlume + 22, ey, cx + wPlume - 2, ey, "#d97706", 1.4 + p.ent);
        }

        // Evaporative downdraft & spreading surface cold pool during mature/decaying stage (pl.age > 0.45)
        if (pl.age > 0.42) {
          const cpR = (pl.age - 0.42) * 115;
          ctx.fillStyle = "rgba(56, 189, 248, 0.45)";
          ctx.strokeStyle = "#0369a1";
          ctx.beginPath(); ctx.ellipse(cx, by + bh - 16, cpR, 9, 0, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        }
      }
      ctx.fillStyle = "#0f172a"; ctx.font = "700 10px " + FONT_UI;
      ctx.fillText("周期境界 2D CRM (Δx=2 km) — 雲頂 z_top ≈ " + zTop.toFixed(1) + " km", bx + 10, by + bh - 20);
      ctx.restore();

      // Right plot: Q1_CRM(z) vs Q1_OSSP(z)
      const axQ = drawAxes(
        ctx, 530, 54, 324, 298, [-3, 14], [0, 17],
        [[-2, "-2"], [0, "0"], [4, "+4"], [8, "+8"], [12, "+12"]],
        [[0, "0"], [4, "4"], [8, "8"], [12, "12"], [16, "16"]],
        "見かけの熱源 Q₁ [K day⁻¹]（橙: 教師 CRM / 緑破線: 生徒 OSSP）", "高度 z [km]"
      );
      ctx.save();
      ctx.strokeStyle = "#94a3b8"; ctx.beginPath(); ctx.moveTo(axQ.mapX(0), axQ.ay); ctx.lineTo(axQ.mapX(0), axQ.ay + axQ.ah); ctx.stroke();
      if (st.q1True && st.q1Pred) {
        ctx.strokeStyle = "#ea580c"; ctx.lineWidth = 2.8;
        ctx.beginPath();
        for (let k = 0; k < 32; k++) {
          const z = (k / 31) * 17.0;
          const px = axQ.mapX(clamp(st.q1True[k], -2.9, 13.9)), py2 = axQ.mapY(z);
          if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
        }
        ctx.stroke();

        ctx.strokeStyle = "#0f766e"; ctx.lineWidth = 2.6; ctx.setLineDash([6, 3]);
        ctx.beginPath();
        for (let k = 0; k < 32; k++) {
          const z = (k / 31) * 17.0;
          const px = axQ.mapX(clamp(st.q1Pred[k], -2.9, 13.9)), py2 = axQ.mapY(z);
          if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
        }
        ctx.stroke();
        ctx.setLineDash([]);
      }
      ctx.font = "700 10px " + FONT_UI;
      ctx.fillStyle = "#c2410c"; ctx.fillText("― 教師 CRM Q₁(z)", 716, 74);
      ctx.fillStyle = "#0f766e"; ctx.fillText("--- 生徒 OSSP Q̂₁(z)", 716, 92);
      ctx.fillStyle = "#15803d"; ctx.fillText("エンタルピー保存誤差 = 0.00 W/m²", 672, 112);
      ctx.restore();

      const speedup = (1 / (p.fTeach + 0.015)).toFixed(1);
      return "オンライン蒸留 RMSE = " + (st.emaErr || 0).toFixed(3) + " K/day ｜ 実効高速化倍率 ≈ " + speedup +
             "× ｜ カラム質量重みエネルギー残差 Δ⟨h⟩ = 0.000 (ハード射影保証)";
    }
  };

  // =========================================================================
  // 12. Ch 9.3-9.6: Rossby Westward Propagation, Western Boundary Current & Langmuir
  // =========================================================================
  SIM_SPECS["ocean-gyre-waves"] = {
    controls: [
      { key: "viewMode", label: "現象切替 (0=黒潮・ロスビー西進, 1=ラングミュア循環)", min: 0, max: 1, step: 1, val: 0, fmt: (v) => (v < 0.5 ? "風成循環・西岸強化" : "波浪ラングミュア混合") },
      { key: "beta", label: "惑星渦度勾配 β [無次元]", min: 0.2, max: 2.2, step: 0.1, val: 1.4, fmt: (v) => v.toFixed(1) },
      { key: "visc", label: "水平粘性 / 境界摩擦", min: 0.12, max: 0.90, step: 0.04, val: 0.26, fmt: (v) => v.toFixed(2) },
      { key: "U10", label: "海上風速 U₁₀ [m/s]", min: 4, max: 22, step: 1, val: 12, fmt: (v) => v.toFixed(0) + " m/s" }
    ],
    presets: [
      { label: "ロスビー波西進と黒潮・湾流の西岸強化 (大 β・低粘性)", vals: { viewMode: 0, beta: 1.6, visc: 0.22, U10: 12 } },
      { label: "f平面 (β→0：西岸強化が消滅し東西対称ジャイアへ)", vals: { viewMode: 0, beta: 0.2, visc: 0.45, U10: 12 } },
      { label: "強風波浪下のラングミュア循環渦列 (La_t ≈ 0.3)", vals: { viewMode: 1, beta: 1.4, visc: 0.26, U10: 18 } }
    ],
    init(st) {
      st.t = 0;
      st.rossbyPhase = 0;
      st.floaters = Array.from({ length: 120 }, (_, i) => ({
        x: ((i * 53) % 396) / 396,
        y: ((i * 79) % 310) / 310
      }));
    },
    step(st, p, dt) {
      st.t += dt;
      st.rossbyPhase = Math.min(1.0, st.rossbyPhase + dt * 0.28 * p.beta);
      // Stommel western boundary width delta_S = visc / beta
      const dS = clamp(p.visc / Math.max(0.15, p.beta), 0.06, 0.85);
      st.dS = dS;
      for (const fl of st.floaters) {
        if (p.viewMode < 0.5) {
          // Stommel gyre streamfunction psi(x,y) = sin(pi y) * (1 - x - exp(-x/dS)) (adjusted for symmetry when beta small)
          const fx = (x) => (1 - x) * (1 - Math.exp(-x / dS));
          const eps = 0.005;
          const dfdx = (fx(clamp(fl.x + eps, 0, 1)) - fx(clamp(fl.x - eps, 0, 1))) / (2 * eps);
          const u = -Math.PI * Math.cos(Math.PI * fl.y) * fx(fl.x) * 0.16 * (p.U10 / 12);
          const v = Math.sin(Math.PI * fl.y) * dfdx * 0.16 * (p.U10 / 12);
          fl.x = clamp(fl.x + u * dt, 0.01, 0.99);
          fl.y = clamp(fl.y + v * dt, 0.01, 0.99);
        } else {
          // 4 counter-rotating Langmuir cells in (y, z): fl.x is cross-wind y [0..1], fl.y is depth z [0..1]
          const cell = fl.x * 4 * Math.PI;
          const amp = (p.U10 / 12) * 0.35;
          const vy = -amp * Math.sin(cell) * Math.cos(Math.PI * fl.y);
          const vz = amp * Math.cos(cell) * Math.sin(Math.PI * fl.y);
          fl.x = (fl.x + vy * dt * 0.45 + 1) % 1;
          fl.y = clamp(fl.y + vz * dt * 0.45, 0.02, 0.96);
        }
      }
    },
    draw(ctx, st, p) {
      if (p.viewMode < 0.5) {
        drawPanelBox(ctx, 8, 8, 464, 388, "β平面海洋ベースン：ロスビー波の西進と西岸境界流（黒潮・湾流）強化", "#0284c7");
        drawPanelBox(ctx, 480, 8, 392, 388, "東西断面 南北流速プロファイル v(x)（西岸 Munk/Stommel 境界層）", "#1d4ed8");

        const bx = 34, by = 48, bw = 412, bh = 318;
        const dS = st.dS || 0.2;
        ctx.save();
        ctx.fillStyle = "#0c4a6e"; ctx.fillRect(bx, by, bw, bh);
        // Western & Eastern continental coasts
        ctx.fillStyle = "#cbd5e1";
        ctx.fillRect(bx - 10, by, 10, bh);
        ctx.fillRect(bx + bw, by, 10, bh);

        // Streamfunction contours + propagating Rossby wave crest moving westward!
        const fx = (x) => (1 - x) * (1 - Math.exp(-x / dS));
        let fMax = 0.01;
        for (let k = 0; k <= 50; k++) fMax = Math.max(fMax, fx(k / 50));

        for (let lv = 0.18; lv <= 0.9; lv += 0.18) {
          ctx.strokeStyle = lv > 0.7 ? "#fde047" : "rgba(125, 211, 252, 0.55)";
          ctx.lineWidth = lv > 0.7 ? 2.0 : 1.3;
          ctx.beginPath();
          let first = true;
          for (let deg = 0; deg <= 360; deg += 5) {
            // Trace contour numerically by scanning radius from gyre center (xPeak, 0.5)
            const ang = (deg * Math.PI) / 180;
            let rBest = 0;
            const xCenter = clamp(dS * 1.15, 0.07, 0.48);
            for (let r = 0.01; r < 0.92; r += 0.015) {
              const xx = xCenter + r * Math.cos(ang), yy = 0.5 + r * Math.sin(ang) * 0.55;
              if (xx <= 0 || xx >= 1 || yy <= 0 || yy >= 1) break;
              const val = (Math.sin(Math.PI * yy) * fx(xx)) / fMax;
              if (val >= lv) rBest = r;
            }
            if (rBest > 0) {
              const px = bx + (xCenter + rBest * Math.cos(ang)) * bw;
              const py = by + bh - (0.5 + rBest * Math.sin(ang) * 0.55) * bh;
              if (first) { ctx.moveTo(px, py); first = false; } else ctx.lineTo(px, py);
            }
          }
          ctx.closePath(); ctx.stroke();
        }

        // Westward propagating Rossby wave packet marker
        const rx = bx + bw * (1 - ((st.t * 0.18 * p.beta) % 0.88));
        ctx.strokeStyle = "rgba(251, 146, 60, 0.75)"; ctx.setLineDash([4, 3]); ctx.lineWidth = 2;
        ctx.beginPath(); ctx.arc(rx, by + bh * 0.5, 26, 0, Math.PI * 2); ctx.stroke();
        ctx.setLineDash([]);
        drawArrow(ctx, rx + 18, by + bh * 0.5, rx - 18, by + bh * 0.5, "#fb923c", 2.0);
        ctx.fillStyle = "#fed7aa"; ctx.font = "600 10px " + FONT_UI;
        ctx.fillText("長ロスビー波 c_px = -β/(k²+R_d⁻²) < 0", rx - 45, by + bh * 0.5 - 32);

        // Lagrangian ocean drifters
        for (const fl of st.floaters) {
          const px = bx + fl.x * bw, py = by + (1 - fl.y) * bh;
          ctx.fillStyle = fl.x < dS * 1.4 ? "#fde047" : "#38bdf8";
          ctx.beginPath(); ctx.arc(px, py, fl.x < dS * 1.4 ? 2.8 : 2.1, 0, Math.PI * 2); ctx.fill();
        }
        ctx.fillStyle = "#ffffff"; ctx.font = "700 10.5px " + FONT_UI;
        ctx.fillText("西岸 (日本・北米東岸): 強北上流", bx + 8, by + 18);
        ctx.fillText("内部領域: 緩やかな南下スヴェルドラップ流", bx + 168, by + bh - 12);
        ctx.restore();

        // Right plot: v(x) across mid-gyre y = 0.5
        const axV = drawAxes(
          ctx, 528, 54, 326, 298, [0, 1.0], [-0.4, 1.8],
          [[0, "西岸 0"], [0.25, "0.25 L"], [0.5, "0.50 L"], [0.75, "0.75 L"], [1.0, "東岸 L"]],
          [[-0.3, "-0.3"], [0, "0"], [0.5, "+0.5"], [1.0, "+1.0"], [1.5, "+1.5"]],
          "東西無次元座標 x / L", "南北流速 v(x) [m s⁻¹]"
        );
        ctx.save();
        ctx.strokeStyle = "#94a3b8"; ctx.beginPath(); ctx.moveTo(axV.ax, axV.mapY(0)); ctx.lineTo(axV.ax + axV.aw, axV.mapY(0)); ctx.stroke();
        ctx.strokeStyle = "#1d4ed8"; ctx.lineWidth = 2.7;
        ctx.beginPath();
        let vPeak = 0;
        for (let k = 0; k <= 120; k++) {
          const x = k / 120;
          const eps = 0.004;
          const dfdx = (fx(Math.min(1, x + eps)) - fx(Math.max(0, x - eps))) / (2 * eps);
          const vVal = clamp(dfdx * 0.22 * (p.U10 / 12), -0.38, 1.78);
          vPeak = Math.max(vPeak, vVal);
          const px = axV.mapX(x), py = axV.mapY(vVal);
          if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
        ctx.restore();
        return "西岸境界層幅 δ_S/L ≈ " + dS.toFixed(2) + " ｜ 西岸境界流ピーク流速 v_max = " + vPeak.toFixed(2) +
               " m/s ｜ ロスビー波がエネルギーを西岸へ集積し渦粘性と釣合う";
      } else {
        drawPanelBox(ctx, 8, 8, 464, 388, "表面波浪ストークスドリフトとラングミュア循環セル断面 (y, z)", "#0284c7");
        drawPanelBox(ctx, 480, 8, 392, 388, "ラングミュア乱流増幅係数 K_L(z) / K₀ と混合層深化", "#0f766e");

        const bx = 34, by = 64, bw = 412, bh = 304;
        ctx.save();
        const gM = ctx.createLinearGradient(0, by, 0, by + bh);
        gM.addColorStop(0, "#0284c7"); gM.addColorStop(1, "#0f172a");
        ctx.fillStyle = gM; ctx.fillRect(bx, by, bw, bh);

        // Surface windrows (convergence foam bands at x = 0.25, 0.75) & wave crests
        for (const xc of [0.25, 0.75]) {
          const px = bx + xc * bw;
          ctx.fillStyle = "#fef08a";
          ctx.beginPath(); ctx.arc(px, by - 4, 6, 0, Math.PI * 2); ctx.fill();
          drawArrow(ctx, px, by + 16, px, by + bh * 0.72, "#fde047", 2.4);
        }
        ctx.fillStyle = "#0369a1"; ctx.font = "700 10px " + FONT_UI;
        ctx.fillText("海面収束帯（風筋 Windrows：気泡・海藻が集積し強い下降ジェット発生）", bx + 14, by - 14);

        for (const fl of st.floaters) {
          const px = bx + fl.x * bw, py = by + fl.y * bh;
          ctx.fillStyle = "#bae6fd";
          ctx.beginPath(); ctx.arc(px, py, 2.5, 0, Math.PI * 2); ctx.fill();
        }
        ctx.restore();

        const La = clamp(0.65 / Math.sqrt(p.U10 / 6), 0.22, 0.7);
        const enh = Math.sqrt(1 + 0.08 * Math.pow(La, -4));
        const axL = drawAxes(
          ctx, 532, 54, 322, 298, [0, 3.5], [-80, 0],
          [[0, "0"], [1, "1×"], [2, "2×"], [3, "3×"]],
          [[0, "0m"], [-20, "-20m"], [-40, "-40m"], [-60, "-60m"], [-80, "-80m"]],
          "乱流渦拡散率 K(z) [波なし青破線 vs ラングミュア緑実線]", "水深 z [m]"
        );
        ctx.save();
        for (const [mult, col, dash] of [[1.0, "#0284c7", [5, 3]], [enh, "#0f766e", []]]) {
          ctx.strokeStyle = col; ctx.lineWidth = 2.6; ctx.setLineDash(dash);
          ctx.beginPath();
          for (let k = 0; k <= 80; k++) {
            const z = -k;
            const hml = 28 + p.U10 * 2.1 * (mult > 1.05 ? 1.25 : 1.0);
            const zn = Math.min(1, k / hml);
            const kv = mult * 1.15 * Math.sin(Math.PI * zn) * (k < hml ? 1 : 0.03);
            const px = axL.mapX(clamp(kv, 0, 3.48)), py2 = axL.mapY(z);
            if (k === 0) ctx.moveTo(px, py2); else ctx.lineTo(px, py2);
          }
          ctx.stroke();
        }
        ctx.restore();
        return "乱流ラングミュア数 La_t = √(u_*/u_St) ≈ " + La.toFixed(2) + " ｜ 鉛直混合増幅係数 = " + enh.toFixed(2) +
               "× ｜ 白波海塩飛沫フラックス ∝ U₁₀^{3.4}";
      }
    }
  };

  // =========================================================================
  // 13. Ch 9.8: Marine Biological Carbon Pump & Seawater Carbonate Bjerrum Shift
  // =========================================================================
  SIM_SPECS["carbonate-pump"] = {
    controls: [
      { key: "pco2", label: "大気 CO₂ 分圧 [ppm]", min: 180, max: 1200, step: 20, val: 420, fmt: (v) => v.toFixed(0) + " ppm" },
      { key: "sst", label: "表層水温 SST [℃]", min: 2, max: 30, step: 1, val: 18, fmt: (v) => v.toFixed(0) + " ℃" },
      { key: "iron", label: "ダスト溶存鉄供給度 dFe", min: 0.15, max: 1.00, step: 0.05, val: 0.70, fmt: (v) => v.toFixed(2) },
      { key: "bMartin", label: "Martin 沈降減衰指数 b", min: 0.50, max: 1.30, step: 0.05, val: 0.86, fmt: (v) => v.toFixed(2) }
    ],
    presets: [
      { label: "産業革命前 (280 ppm: pH 8.17, 高飽和度 Ω)", vals: { pco2: 280, sst: 17, iron: 0.70, bMartin: 0.86 } },
      { label: "高排出酸性化海洋 (960 ppm: Ω_arag < 1 溶解危機!)", vals: { pco2: 960, sst: 21, iron: 0.65, bMartin: 0.95 } },
      { label: "氷期南大洋ダスト鉄施肥 (高生物ポンプ炭素隔離)", vals: { pco2: 190, sst: 12, iron: 1.00, bMartin: 0.70 } }
    ],
    init(st) {
      st.snow = Array.from({ length: 48 }, (_, i) => ({
        x: (i * 37) % 360,
        z: (i * 93) % 4500,
        calc: i % 3 === 0
      }));
    },
    step(st, p, dt) {
      for (const sn of st.snow) {
        sn.z += dt * (sn.calc ? 950 : 620);
        if (sn.z > 4500) { sn.z = 60; sn.x = (sn.x + 59) % 360; }
      }
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 436, 388, "海洋生物ポンプ（マリンスノー POC / CaCO₃ 沈降と溶解深度）", "#0f766e");
      drawPanelBox(ctx, 452, 8, 420, 388, "海水炭酸化学平衡（Bjerrum 曲線）と現在 pH・アラゴナイト飽和度 Ω", "#1d4ed8");

      // Carbonate equilibrium approximation at Alk = 2320 umol/kg
      const K0 = 0.034 * Math.exp(-0.028 * (p.sst - 15)); // mol/kg/atm
      const co2Aq = K0 * (p.pco2 * 1e-6) * 1e6; // umol/kg
      const pK1 = 5.86 - 0.008 * (p.sst - 18), pK2 = 8.95 - 0.012 * (p.sst - 18);
      const K1 = Math.pow(10, -pK1), K2 = Math.pow(10, -pK2);
      // Solve Alk ≈ [HCO3-] + 2[CO3^2-] = co2Aq * (K1/H + 2 K1 K2 / H^2) = 2320
      const Alk = 2320.0;
      // Quadratic in u = 1/H: (2*co2Aq*K1*K2) u^2 + (co2Aq*K1) u - Alk = 0
      const qa = 2 * co2Aq * K1 * K2, qb = co2Aq * K1, qc = -Alk;
      const invH = (-qb + Math.sqrt(qb * qb - 4 * qa * qc)) / (2 * qa);
      const H = 1 / invH;
      const pH = -Math.log10(H);
      const hco3 = co2Aq * K1 * invH;
      const co3 = hco3 * K2 * invH;
      const dic = co2Aq + hco3 + co3;
      const omegaArag = co3 / 66.0;
      const revelle = clamp((dic / co2Aq) * (1 / (1 + (4 * co3) / hco3)) * 0.14 + 8.2 + (p.pco2 - 280) * 0.007, 8.0, 18.5);
      const zLyso = clamp(3900 - (4.2 - omegaArag) * 780, 450, 4300);

      // Left ocean column (0 - 4500 m)
      const bx = 46, by = 46, bw = 372, bh = 326;
      const zToY = (zm) => by + (zm / 4500) * bh;
      ctx.save();
      const gO = ctx.createLinearGradient(0, by, 0, by + bh);
      gO.addColorStop(0, "#22d3ee"); gO.addColorStop(0.12, "#0284c7"); gO.addColorStop(1, "#020617");
      ctx.fillStyle = gO; ctx.fillRect(bx, by, bw, bh);

      // Euphotic phytoplankton bloom band (0 - 200 m) scaled by p.iron
      ctx.fillStyle = "rgba(74, 222, 128, " + (0.22 + 0.55 * p.iron).toFixed(2) + ")";
      ctx.fillRect(bx, by, bw, 30);
      ctx.fillStyle = "#064e3b"; ctx.font = "700 10px " + FONT_UI;
      ctx.fillText("有光層 FlexPFT ブルーム (鉄律速充足度 " + Math.round(p.iron * 100) + "%)", bx + 10, by + 19);

      // Lysocline depth z_lyso
      ctx.strokeStyle = "#fb7185"; ctx.lineWidth = 1.8; ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(bx, zToY(zLyso)); ctx.lineTo(bx + bw, zToY(zLyso)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#fda4af"; ctx.font = "700 10px " + FONT_UI;
      ctx.fillText("炭酸塩溶解躍層 Lysocline z ≈ " + zLyso.toFixed(0) + " m (下方は CaCO₃ 殻溶解)", bx + 10, zToY(zLyso) - 6);

      // Sinking marine snow (attenuating size/opacity by Martin power law (z/100)^-b!)
      for (const sn of st.snow) {
        const atten = Math.pow(Math.max(100, sn.z) / 100, -p.bMartin);
        if (sn.calc && sn.z > zLyso + 350) continue;
        const r = Math.max(1.3, (sn.calc ? 3.8 : 4.2) * Math.pow(atten, 0.35) * p.iron);
        ctx.fillStyle = sn.calc ? "#fef08a" : "rgba(134, 239, 172, " + clamp(0.25 + atten, 0.25, 0.95).toFixed(2) + ")";
        ctx.beginPath(); ctx.arc(bx + 6 + sn.x, zToY(sn.z), r, 0, Math.PI * 2); ctx.fill();
      }
      ctx.textAlign = "right"; ctx.fillStyle = "#475569"; ctx.font = "500 9.8px " + FONT_UI;
      for (const zm of [0, 1000, 2000, 3000, 4000]) ctx.fillText(zm + "m", bx - 5, zToY(zm) + 4);
      ctx.restore();

      // Right plot: Bjerrum curves + live vertical pH line
      const axB = drawAxes(
        ctx, 502, 54, 352, 298, [5.5, 9.8], [0, 1.02],
        [[6, "6.0"], [7, "7.0"], [8, "8.0"], [9, "9.0"]],
        [[0, "0"], [0.25, "0.25"], [0.5, "0.50"], [0.75, "0.75"], [1.0, "1.00"]],
        "海水 pH（赤縦線が現在の表層海洋 pH）", "DIC モル分率 (赤: CO₂* / 緑: HCO₃⁻ / 青: CO₃²⁻)"
      );
      ctx.save();
      const plotSpec = (idx, col) => {
        ctx.strokeStyle = col; ctx.lineWidth = 2.5;
        ctx.beginPath();
        for (let s = 0; s <= 120; s++) {
          const phV = 5.5 + (s / 120) * 4.3;
          const hV = Math.pow(10, -phV);
          const den = hV * hV + K1 * hV + K1 * K2;
          const frac = idx === 0 ? (hV * hV) / den : (idx === 1 ? (K1 * hV) / den : (K1 * K2) / den);
          const px = axB.mapX(phV), py = axB.mapY(frac);
          if (s === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      };
      plotSpec(0, "#dc2626");
      plotSpec(1, "#0f766e");
      plotSpec(2, "#2563eb");

      // Active pH vertical marker
      const pxPh = axB.mapX(clamp(pH, 5.5, 9.8));
      ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2.2; ctx.setLineDash([5, 3]);
      ctx.beginPath(); ctx.moveTo(pxPh, axB.ay); ctx.lineTo(pxPh, axB.ay + axB.ah); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#b91c1c"; ctx.font = "700 10.5px " + FONT_UI;
      ctx.fillText("現在 pH = " + pH.toFixed(2), pxPh - 82, axB.ay + 22);
      ctx.fillStyle = omegaArag < 1.2 ? "#dc2626" : "#1e3a8a";
      ctx.fillText("Ω_arag = " + omegaArag.toFixed(2) + (omegaArag < 1.0 ? " (未飽和溶解!)" : ""), pxPh - 82, axB.ay + 40);
      ctx.restore();

      return "表層 pH = " + pH.toFixed(2) + " ｜ DIC = " + dic.toFixed(0) + " μmol/kg ([CO₃²⁻]=" + co3.toFixed(0) +
             ") ｜ アラゴナイト飽和度 Ω_arag = " + omegaArag.toFixed(2) + " ｜ Revelle 緩衝因子 R ≈ " + revelle.toFixed(1);
    }
  };

  // =========================================================================
  // 14. Ch 10.2: Stratospheric Ozone Photochemistry & PSC Antarctic Ozone Hole
  // =========================================================================
  SIM_SPECS["ozone-psc-aerosol"] = {
    controls: [
      { key: "eesc", label: "成層圏塩素負荷 EESC [ppb]", min: 0.6, max: 4.2, step: 0.2, val: 3.4, fmt: (v) => v.toFixed(1) + " ppb" },
      { key: "Tmin", label: "冬季極渦最低温度 T_min [K]", min: 182, max: 204, step: 1, val: 187, fmt: (v) => v.toFixed(0) + " K" },
      { key: "sulfate", label: "火山硫酸エアロゾル倍率", min: 1.0, max: 12.0, step: 0.5, val: 1.0, fmt: (v) => v.toFixed(1) + "×" }
    ],
    presets: [
      { label: "1990年代ピーク塩素・南極オゾンホール (< 130 DU)", vals: { eesc: 3.8, Tmin: 186, sulfate: 1.0 } },
      { label: "モントリオール議定書による21世紀後半回復期", vals: { eesc: 1.1, Tmin: 187, sulfate: 1.0 } },
      { label: "北極型：暖冬 (T_min=198 K > 195 K で PSC 不発・オゾン維持)", vals: { eesc: 3.4, Tmin: 198, sulfate: 1.0 } },
      { label: "大噴火成層圏エアロゾル増加による塩素活性化増幅", vals: { eesc: 3.2, Tmin: 194, sulfate: 9.0 } }
    ],
    init(st) { st.season = 0; }, // 0..1 across May -> Jan
    step(st, p, dt) { st.season = (st.season + dt * 0.14) % 1.0; },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 436, 388, "極渦成層圏チャンバ：PSC 凝結 (T < 195 K)・不均一反応・春季 ClOₓ 触媒破壊", "#7c3aed");
      drawPanelBox(ctx, 452, 8, 420, 388, "季節進行（5月→1月）：極渦気温 T・活性塩素 ClOₓ・全オゾン量 [DU]", "#0f766e");

      // Compute full seasonal trajectory (100 points: s=0 May -> s=0.55 Oct -> s=1.0 Jan)
      const N = 100;
      const T_arr = [], clox_arr = [], o3_arr = [], psc_arr = [];
      let clAct = 0.05, o3 = 310.0;
      for (let i = 0; i < N; i++) {
        const s = i / (N - 1);
        const T = p.Tmin + (222 - p.Tmin) * Math.pow(Math.abs(s - 0.36) / 0.64, 1.55);
        const sun = clamp((s - 0.34) / 0.25, 0, 1); // polar sunrise starts at s=0.34 (late Aug / Sep!)
        const pscArea = Math.max(0, 195.0 - T) * 0.14 + (p.sulfate - 1) * 0.045 * Math.max(0, 202 - T) * 0.1;
        // Heterogeneous conversion on PSC/sulfate builds Cl2/ClOx; late spring vortex breakup deactivates
        const dCl = pscArea * (p.eesc * 0.85 - clAct) * 0.22 - (s > 0.66 ? clAct * 0.18 : 0.01 * clAct);
        clAct = clamp(clAct + dCl, 0.03, p.eesc * 0.95);
        // Catalytic ClOx + sunlight destroys O3; midlatitude mixing restores after s > 0.68
        const loss = 0.72 * sun * Math.pow(clAct, 1.45) * (s < 0.70 ? 1 : 0.15);
        const recov = (s > 0.65 ? (305 - o3) * 0.11 : (305 - o3) * 0.012);
        o3 = clamp(o3 - loss + recov, 82, 330);
        T_arr.push(T); clox_arr.push(clAct); o3_arr.push(o3); psc_arr.push(pscArea);
      }

      const idxNow = clamp(Math.round(st.season * (N - 1)), 0, N - 1);
      const Tnow = T_arr[idxNow], clNow = clox_arr[idxNow], o3Now = o3_arr[idxNow], pscNow = psc_arr[idxNow];
      const sunNow = clamp((st.season - 0.34) / 0.25, 0, 1);

      // Left reaction chamber
      const bx = 30, by = 46, bw = 392, bh = 326;
      ctx.save();
      ctx.fillStyle = sunNow > 0.1 ? "#1e1b4b" : "#090d16";
      ctx.beginPath(); ctx.roundRect(bx, by, bw, bh, 10); ctx.fill();

      // Polar vortex swirling ring
      const vcx = bx + bw / 2, vcy = by + bh / 2 + 8;
      ctx.strokeStyle = "rgba(167, 139, 250, 0.45)"; ctx.lineWidth = 3; ctx.setLineDash([12, 8]);
      ctx.beginPath(); ctx.arc(vcx, vcy, 124, st.season * 18, st.season * 18 + Math.PI * 1.85); ctx.stroke();
      ctx.setLineDash([]);

      // Sunlight rays when spring arrives
      if (sunNow > 0.05) {
        for (let r = 0; r < 5; r++) {
          drawArrow(ctx, bx + 16, by + 48 + r * 52, bx + 92, by + 68 + r * 52, "rgba(253, 224, 71, " + (sunNow * 0.85).toFixed(2) + ")", 2.2);
        }
      }

      // PSC hexagonal iridescent ice/NAT crystals when T < 195 K!
      if (pscNow > 0.05) {
        const nPsc = Math.min(12, Math.ceil(pscNow * 9));
        for (let k = 0; k < nPsc; k++) {
          const ang = (k / nPsc) * Math.PI * 2 + st.season * 6;
          const px = vcx + 56 * Math.cos(ang), py = vcy + 44 * Math.sin(ang);
          ctx.fillStyle = "rgba(186, 230, 253, 0.78)";
          ctx.strokeStyle = "#f0abfc"; ctx.lineWidth = 1.5;
          ctx.beginPath(); ctx.arc(px, py, 9, 0, Math.PI * 2); ctx.fill(); ctx.stroke();
        }
      }

      // O3 molecules (teal triads) proportional to o3Now
      const nO3 = Math.max(4, Math.round((o3Now / 310) * 26));
      for (let k = 0; k < nO3; k++) {
        const ang = k * 2.399 + st.season * 5;
        const rr = 18 + (k % 5) * 21;
        const ox = vcx + rr * Math.cos(ang), oy = vcy + rr * Math.sin(ang);
        ctx.fillStyle = "#2dd4bf";
        ctx.beginPath(); ctx.arc(ox, oy, 3.6, 0, Math.PI * 2); ctx.fill();
      }
      // Active ClOx radicals (crimson dots)
      const nCl = Math.round(clNow * 6);
      for (let k = 0; k < nCl; k++) {
        const ang = -k * 1.9 + st.season * 9;
        const rr = 26 + (k % 4) * 24;
        ctx.fillStyle = "#fb7185";
        ctx.beginPath(); ctx.arc(vcx + rr * Math.cos(ang), vcy + rr * Math.sin(ang), 3.3, 0, Math.PI * 2); ctx.fill();
      }

      const months = ["5月(秋)", "6月(極夜)", "7月(極夜)", "8月(極夜末)", "9月(春・日射回復!)", "10月(極小期)", "11月", "12月(回復)"];
      const mLbl = months[Math.min(7, Math.floor(st.season * 8))];
      ctx.fillStyle = "#f8fafc"; ctx.font = "700 11px " + FONT_UI;
      ctx.fillText("季節: " + mLbl + " ｜ 極渦温度 T = " + Tnow.toFixed(1) + " K", bx + 14, by + 22);
      ctx.fillStyle = o3Now < 220 ? "#fda4af" : "#99f6e4";
      ctx.fillText("オゾン全量 = " + o3Now.toFixed(0) + " DU " + (o3Now < 220 ? "【オゾンホール状態 < 220 DU】" : "（正常域）"), bx + 14, by + bh - 14);
      ctx.restore();

      // Right plot: Total column O3 [DU] and Active ClOx * 80
      const axO = drawAxes(
        ctx, 502, 54, 352, 298, [0, 1.0], [70, 340],
        [[0, "5月"], [0.25, "7月"], [0.5, "9–10月"], [0.75, "11月"], [1.0, "1月"]],
        [[100, "100"], [160, "160"], [220, "220(閾値)"], [280, "280"], [330, "330"]],
        "極域季節進行（冬季極夜冷却 → 春季日射回復 → 夏季極渦崩壊）", "全オゾン量 [DU] (緑) ／ 活性 ClOₓ (赤)"
      );
      ctx.save();
      // 220 DU Ozone Hole threshold
      ctx.strokeStyle = "#f43f5e"; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(axO.ax, axO.mapY(220)); ctx.lineTo(axO.ax + axO.aw, axO.mapY(220)); ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = "#0f766e"; ctx.lineWidth = 2.7;
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const px = axO.mapX(i / (N - 1)), py = axO.mapY(o3_arr[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      ctx.strokeStyle = "#e11d48"; ctx.lineWidth = 2.2;
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const px = axO.mapX(i / (N - 1)), py = axO.mapY(75 + clox_arr[i] * 55);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();

      // Time cursor
      const curPx = axO.mapX(st.season);
      ctx.strokeStyle = "#334155"; ctx.lineWidth = 1.4;
      ctx.beginPath(); ctx.moveTo(curPx, axO.ay); ctx.lineTo(curPx, axO.ay + axO.ah); ctx.stroke();
      ctx.fillStyle = "#0f766e";
      ctx.beginPath(); ctx.arc(curPx, axO.mapY(o3Now), 5.2, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.4; ctx.stroke();
      ctx.font = "700 9.6px " + FONT_UI;
      ctx.fillStyle = "#0f766e"; ctx.fillText("● 現在の季節位相・全オゾン量", 510, 70);
      ctx.restore();

      const minO3 = Math.min(...o3_arr);
      return "現在オゾン量 = " + o3Now.toFixed(0) + " DU (春季極小値 = " + minO3.toFixed(0) +
             " DU) ｜ 活性 ClOₓ = " + clNow.toFixed(2) + " ppb ｜ " + (Tnow < 195 ? "PSC 凝結・不均一塩素活性化進行中" : "気相反応域");
    }
  };

  // =========================================================================
  // 15. Ch 11.1: Glen (n=3) Shallow Ice Approximation (SIA) & Bedrock Isostasy
  // =========================================================================
  SIM_SPECS["icesheet-sia"] = {
    controls: [
      { key: "ELA", label: "平衡線高度 ELA [m]", min: 700, max: 2900, step: 50, val: 1350, fmt: (v) => v.toFixed(0) + " m" },
      { key: "accMax", label: "最大降雪涵養率 [m/yr]", min: 0.2, max: 1.3, step: 0.05, val: 0.75, fmt: (v) => v.toFixed(2) + " m/yr" },
      { key: "glenA", label: "グレン氷流動係数倍率", min: 0.4, max: 3.0, step: 0.1, val: 1.0, fmt: (v) => v.toFixed(1) + "×" }
    ],
    presets: [
      { label: "氷期拡大 (低 ELA 1200 m：大陸氷床の成長と地殻沈降)", vals: { ELA: 1200, accMax: 0.85, glenA: 1.0 } },
      { label: "温暖化退氷 (ELA 2600 m へ上昇：急速融解とアイソスタシー隆起)", vals: { ELA: 2600, accMax: 0.65, glenA: 1.4 } },
      { label: "寒冷乾燥氷床 (低降雪・高粘性ドーム)", vals: { ELA: 1100, accMax: 0.35, glenA: 0.5 } }
    ],
    init(st) {
      const N = 61;
      st.N = N;
      st.H = new Float64Array(N);
      st.b0 = new Float64Array(N);
      st.b = new Float64Array(N);
      st.hist = [];
      st.kyr = 0;
      for (let i = 0; i < N; i++) {
        const xn = (i / (N - 1)) * 2 - 1; // -1 .. +1 (2000 km domain)
        // High plateau mountain seed in center so ice nucleates naturally!
        st.b0[i] = 450 + 1150 * Math.exp(-Math.pow((xn + 0.15) / 0.28, 2)) + 300 * Math.max(0, 1 - xn * xn);
        st.b[i] = st.b0[i];
        st.H[i] = Math.max(0, 420 * Math.exp(-Math.pow((xn + 0.15) / 0.22, 2)));
      }
    },
    step(st, p, dt) {
      const N = st.N, H = st.H, b = st.b, b0 = st.b0;
      const dx = 35.0; // km
      const sub = 10;
      const dtKyr = (dt * 1.8) / sub; // kyr per substep
      const Dcoeff = 22.0 * p.glenA;

      for (let s = 0; s < sub; s++) {
        const flux = new Float64Array(N - 1);
        for (let i = 0; i < N - 1; i++) {
          const Hm = 0.5 * (H[i] + H[i + 1]) / 1000.0; // km
          const dhdx = ((b[i + 1] + H[i + 1]) - (b[i] + H[i])) / (dx * 1000);
          // Glen n=3 SIA diffusivity D ~ H^5 |dh/dx|^2
          const Diff = Dcoeff * Math.pow(Hm, 5) * (dhdx * dhdx * 1e6 + 0.04);
          flux[i] = -Diff * (((b[i + 1] + H[i + 1]) - (b[i] + H[i])) / dx);
        }
        for (let i = 1; i < N - 1; i++) {
          const hSfc = b[i] + H[i];
          const smb = clamp(0.0055 * (hSfc - p.ELA), -3.2, p.accMax) * 1000.0; // m / kyr
          const divF = (flux[i] - flux[i - 1]) / dx;
          H[i] = Math.max(0, H[i] + dtKyr * (-divF + smb));
          // Viscoelastic bedrock relaxation tau_iso = 3.0 kyr, rho_i/rho_m = 0.278
          const bEq = b0[i] - 0.278 * H[i];
          b[i] += dtKyr * ((bEq - b[i]) / 3.0);
        }
        H[0] = 0; H[N - 1] = 0; // calving ocean margins!
      }
      st.kyr += dt * 1.8;
      let vol = 0, hMax = 0;
      for (let i = 0; i < N; i++) { vol += H[i] * dx * 1e-3; hMax = Math.max(hMax, H[i]); }
      st.vol = vol; st.hMax = hMax;
      if (st.hist.length === 0 || st.kyr - st.hist[st.hist.length - 1][0] > 0.4) {
        st.hist.push([st.kyr, p.ELA, vol]);
        if (st.hist.length > 90) st.hist.shift();
      }
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 492, 388, "浅氷近似（SIA, n=3）氷床断面進化 h(x,t) と地殻アイソスタシー沈降", "#0284c7");
      drawPanelBox(ctx, 508, 8, 364, 388, "氷床体積ヒステリシス軌跡 (ELA vs 氷体積) と内部流速分布", "#7c3aed");

      const ax = drawAxes(
        ctx, 56, 54, 428, 300, [-1000, 1000], [-600, 4200],
        [[-1000, "-1000"], [-500, "-500"], [0, "0"], [500, "+500"], [1000, "+1000"]],
        [[-500, "-500"], [0, "0m"], [1500, "1500"], [3000, "3000"], [4000, "4000"]],
        "大陸横断距離 x [km]（両端は海洋カービング境界）", "標高 z [m]"
      );
      const N = st.N;
      const xAt = (i) => -1000 + (i / (N - 1)) * 2000;

      ctx.save();
      // Sea level z = 0
      ctx.strokeStyle = "#0284c7"; ctx.setLineDash([3, 3]);
      ctx.beginPath(); ctx.moveTo(ax.ax, ax.mapY(0)); ctx.lineTo(ax.ax + ax.aw, ax.mapY(0)); ctx.stroke();

      // Unloaded initial bedrock b0(x) dashed
      ctx.strokeStyle = "#92400e"; ctx.setLineDash([4, 4]);
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const px = ax.mapX(xAt(i)), py = ax.mapY(st.b0[i]);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke(); ctx.setLineDash([]);

      // Depressed bedrock polygon
      ctx.fillStyle = "#fde68a"; ctx.strokeStyle = "#b45309"; ctx.lineWidth = 1.8;
      ctx.beginPath();
      ctx.moveTo(ax.mapX(-1000), ax.mapY(-600));
      for (let i = 0; i < N; i++) ctx.lineTo(ax.mapX(xAt(i)), ax.mapY(clamp(st.b[i], -590, 4180)));
      ctx.lineTo(ax.mapX(1000), ax.mapY(-600));
      ctx.closePath(); ctx.fill(); ctx.stroke();

      // Ice sheet polygon
      ctx.fillStyle = "rgba(186, 230, 253, 0.88)"; ctx.strokeStyle = "#0284c7"; ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let i = 0; i < N; i++) {
        const px = ax.mapX(xAt(i)), py = ax.mapY(clamp(st.b[i] + st.H[i], -590, 4180));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      for (let i = N - 1; i >= 0; i--) ctx.lineTo(ax.mapX(xAt(i)), ax.mapY(clamp(st.b[i], -590, 4180)));
      ctx.closePath(); ctx.fill(); ctx.stroke();

      // ELA red dashed line
      ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 1.8; ctx.setLineDash([6, 4]);
      ctx.beginPath(); ctx.moveTo(ax.ax, ax.mapY(p.ELA)); ctx.lineTo(ax.ax + ax.aw, ax.mapY(p.ELA)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.fillStyle = "#b91c1c"; ctx.font = "700 10.2px " + FONT_UI;
      ctx.fillText("平衡線高度 ELA = " + p.ELA + " m (上方が降雪涵養・下方が融解消耗)", ax.ax + 10, ax.mapY(p.ELA) - 6);
      ctx.restore();

      // Right plot: Phase diagram (ELA on x-axis vs Ice Volume on y-axis) showing hysteresis loop!
      const axH = drawAxes(
        ctx, 558, 54, 298, 298, [650, 3000], [0, 3800],
        [[800, "800"], [1400, "1400"], [2000, "2000"], [2800, "2800"]],
        [[0, "0"], [1000, "1000"], [2000, "2000"], [3000, "3000"]],
        "平衡線高度 ELA [m]（右ほど温暖気候）", "氷床断面積・体積指標 [km²]"
      );
      ctx.save();
      if (st.hist.length > 1) {
        ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 2.4;
        ctx.beginPath();
        for (let k = 0; k < st.hist.length; k++) {
          const px = axH.mapX(st.hist[k][1]), py = axH.mapY(clamp(st.hist[k][2], 0, 3780));
          if (k === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      ctx.fillStyle = "#dc2626";
      ctx.beginPath(); ctx.arc(axH.mapX(p.ELA), axH.mapY(clamp(st.vol || 0, 0, 3780)), 5.8, 0, Math.PI * 2); ctx.fill();
      ctx.strokeStyle = "#ffffff"; ctx.lineWidth = 1.4; ctx.stroke();
      ctx.font = "600 10px " + FONT_UI;
      ctx.fillStyle = "#475569";
      ctx.fillText("ELA を上下させて成長経路と退氷経路の", 570, 76);
      ctx.fillText("非可逆ヒステリシス（標高–質量収支効果）を確認", 570, 93);
      ctx.font = "700 9.8px " + FONT_UI;
      ctx.fillStyle = "#dc2626";
      ctx.fillText("● 現在の氷床状態 (ELA, 体積)", 570, 110);
      ctx.restore();

      const maxDep = Math.max(...st.b0.map((v, i) => v - st.b[i]));
      return "積分経過 = " + (st.kyr || 0).toFixed(1) + " 千年 (kyr) ｜ 最大氷厚 H_max = " + (st.hMax || 0).toFixed(0) +
             " m ｜ 最大地殻アイソスタシー沈降量 = " + maxDep.toFixed(0) + " m";
    }
  };

  // =========================================================================
  // 16. Ch 13: Lorenz-63 Chaos Predictability & Ensemble Kalman Filter (EnKF)
  // =========================================================================
  SIM_SPECS["lorenz-da"] = {
    controls: [
      { key: "daInt", label: "同化周期 Δt_DA (2.5=同化OFF)", min: 0.2, max: 2.5, step: 0.1, val: 0.6, fmt: (v) => (v >= 2.45 ? "OFF (自由発散)" : v.toFixed(1)) },
      { key: "obsErr", label: "観測誤差標準偏差 σ_o", min: 0.5, max: 6.0, step: 0.5, val: 2.0, fmt: (v) => v.toFixed(1) },
      { key: "initSpr", label: "初期アンサンブル摂動幅", min: 0.2, max: 3.5, step: 0.1, val: 1.2, fmt: (v) => v.toFixed(1) }
    ],
    presets: [
      { label: "EnKF データ同化 ON (カオス軌道の高精度追跡)", vals: { daInt: 0.5, obsErr: 1.8, initSpr: 1.2 } },
      { label: "同化 OFF：純粋初期値問題のカオス発散 (~2週間の壁)", vals: { daInt: 2.5, obsErr: 2.0, initSpr: 0.5 } },
      { label: "大観測誤差レジーム (カルマンゲインによる事前予報重視)", vals: { daInt: 0.7, obsErr: 5.5, initSpr: 1.5 } }
    ],
    extraAction: {
      label: "📡 今すぐ観測同化",
      run(st, p) { SIM_SPECS["lorenz-da"].assimilateNow(st, p); }
    },
    assimilateNow(st, p) {
      // Observe (X, Z) with Gaussian noise sigma_o and apply Ensemble Square-Root / Perturbed-Obs Kalman update!
      const randn = () => Math.sqrt(-2 * Math.log(Math.max(1e-6, Math.random()))) * Math.cos(2 * Math.PI * Math.random());
      const yoX = st.truth[0] + p.obsErr * randn();
      const yoZ = st.truth[2] + p.obsErr * randn();
      st.lastObs = [yoX, yoZ, 0.55];

      const M = st.ens.length;
      for (const dim of [0, 2]) {
        const yo = dim === 0 ? yoX : yoZ;
        let mean = 0;
        for (let m = 0; m < M; m++) mean += st.ens[m][dim];
        mean /= M;
        let varF = 0;
        for (let m = 0; m < M; m++) varF += Math.pow(st.ens[m][dim] - mean, 2);
        varF = Math.max(0.04, (varF / (M - 1)) * 1.04); // slight covariance inflation
        const R = p.obsErr * p.obsErr;
        const K = varF / (varF + R);

        // Also update cross-correlated Y via sample covariance!
        let covY = 0, meanY = 0;
        for (let m = 0; m < M; m++) meanY += st.ens[m][1];
        meanY /= M;
        for (let m = 0; m < M; m++) covY += (st.ens[m][dim] - mean) * (st.ens[m][1] - meanY);
        covY /= (M - 1);
        const Ky = covY / (varF + R);

        for (let m = 0; m < M; m++) {
          const pertYo = yo + p.obsErr * randn();
          const innov = pertYo - st.ens[m][dim];
          st.ens[m][dim] += K * innov;
          st.ens[m][1] += clamp(Ky * innov, -12, 12);
        }
      }
    },
    init(st, p) {
      st.truth = [-8.0, -8.0, 25.0];
      st.freeRun = [-8.0 + 0.35, -8.0, 25.0];
      st.ens = Array.from({ length: 22 }, (_, i) => [
        -8.0 + (Math.sin(i * 2.1) * p.initSpr),
        -8.0 + (Math.cos(i * 1.7) * p.initSpr),
        25.0 + (Math.sin(i * 3.3) * p.initSpr)
      ]);
      st.trail = [];
      st.series = [];
      st.t = 0;
      st.sinceDa = 0;
      st.lastObs = null;
    },
    step(st, p, dt) {
      const rk4 = (v, h) => {
        const f = (s) => [10 * (s[1] - s[0]), s[0] * (28 - s[2]) - s[1], s[0] * s[1] - (8 / 3) * s[2]];
        const k1 = f(v);
        const k2 = f([v[0] + 0.5 * h * k1[0], v[1] + 0.5 * h * k1[1], v[2] + 0.5 * h * k1[2]]);
        const k3 = f([v[0] + 0.5 * h * k2[0], v[1] + 0.5 * h * k2[1], v[2] + 0.5 * h * k2[2]]);
        const k4 = f([v[0] + h * k3[0], v[1] + h * k3[1], v[2] + h * k3[2]]);
        return [
          v[0] + (h / 6) * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]),
          v[1] + (h / 6) * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1]),
          v[2] + (h / 6) * (k1[2] + 2 * k2[2] + 2 * k3[2] + k4[2])
        ];
      };
      const dtLor = Math.min(0.025, dt * 0.42);
      const sub = 3;
      for (let s = 0; s < sub; s++) {
        st.truth = rk4(st.truth, dtLor / sub);
        st.freeRun = rk4(st.freeRun, dtLor / sub);
        for (let m = 0; m < st.ens.length; m++) st.ens[m] = rk4(st.ens[m], dtLor / sub);
      }
      st.t += dtLor;
      st.sinceDa += dtLor;
      if (st.lastObs) {
        st.lastObs[2] -= dt;
        if (st.lastObs[2] <= 0) st.lastObs = null;
      }
      if (p.daInt < 2.45 && st.sinceDa >= p.daInt) {
        st.sinceDa = 0;
        this.assimilateNow(st, p);
      }

      st.trail.push([st.truth[0], st.truth[2]]);
      if (st.trail.length > 260) st.trail.shift();

      let meanX = 0;
      for (const e of st.ens) meanX += e[0];
      meanX /= st.ens.length;
      let sprX = 0;
      for (const e of st.ens) sprX += Math.pow(e[0] - meanX, 2);
      sprX = Math.sqrt(sprX / st.ens.length);
      st.meanX = meanX; st.sprX = sprX;
      st.rmse = Math.abs(meanX - st.truth[0]);

      st.series.push([st.t, st.truth[0], meanX, sprX, st.freeRun[0]]);
      if (st.series.length > 150) st.series.shift();
    },
    draw(ctx, st, p) {
      drawPanelBox(ctx, 8, 8, 436, 388, "ローレンツ・アトラクタ (X, Z) 相空間：真の大気 vs 22アンサンブル雲", "#0f766e");
      drawPanelBox(ctx, 452, 8, 420, 388, "時系列 X(t)：真値 (黒)・EnKF 平均±スプレッド (緑)・同化なし予報 (赤破線)", "#1d4ed8");

      const axA = drawAxes(
        ctx, 54, 52, 372, 304, [-24, 24], [2, 50],
        [[-20, "-20"], [-10, "-10"], [0, "0"], [10, "+10"], [20, "+20"]],
        [[5, "5"], [20, "20"], [35, "35"], [48, "48"]],
        "対流ロール強度 X", "鉛直温度歪み Z"
      );
      ctx.save();
      // Attractor trail
      if (st.trail.length > 1) {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.55)"; ctx.lineWidth = 1.4;
        ctx.beginPath();
        for (let i = 0; i < st.trail.length; i++) {
          const px = axA.mapX(st.trail[i][0]), py = axA.mapY(st.trail[i][1]);
          if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
        }
        ctx.stroke();
      }
      // Ensemble particles
      for (const e of st.ens) {
        ctx.fillStyle = "rgba(14, 165, 233, 0.80)";
        ctx.beginPath(); ctx.arc(axA.mapX(clamp(e[0], -23.8, 23.8)), axA.mapY(clamp(e[2], 2.2, 49.8)), 3.3, 0, Math.PI * 2); ctx.fill();
      }
      // Free-run unassimilated control particle
      ctx.fillStyle = "#ef4444";
      ctx.beginPath(); ctx.arc(axA.mapX(clamp(st.freeRun[0], -23.8, 23.8)), axA.mapY(clamp(st.freeRun[2], 2.2, 49.8)), 4.6, 0, Math.PI * 2); ctx.fill();

      // True state
      ctx.fillStyle = "#f59e0b"; ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 1.6;
      ctx.beginPath(); ctx.arc(axA.mapX(clamp(st.truth[0], -23.8, 23.8)), axA.mapY(clamp(st.truth[2], 2.2, 49.8)), 6.2, 0, Math.PI * 2); ctx.fill(); ctx.stroke();

      // Observation flash crosshair
      if (st.lastObs) {
        const ox = axA.mapX(clamp(st.lastObs[0], -23.5, 23.5)), oz = axA.mapY(clamp(st.lastObs[1], 2.5, 49.5));
        ctx.strokeStyle = "#d946ef"; ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.arc(ox, oz, 11, 0, Math.PI * 2);
        ctx.moveTo(ox - 15, oz); ctx.lineTo(ox + 15, oz);
        ctx.moveTo(ox, oz - 15); ctx.lineTo(ox, oz + 15);
        ctx.stroke();
      }
      ctx.font = "700 9.8px " + FONT_UI;
      ctx.fillStyle = "#b45309"; ctx.fillText("● 真の大気 (Nature Run)", 64, 70);
      ctx.fillStyle = "#0284c7"; ctx.fillText("● EnKF アンサンブル (22メンバー)", 64, 86);
      ctx.fillStyle = "#dc2626"; ctx.fillText("● 同化なし初期値予報 (カオス乖離)", 64, 102);
      ctx.restore();

      // Right time series plot
      const tEnd = st.t || 1;
      const tStart = st.series.length > 0 ? st.series[0][0] : 0;
      const span = Math.max(0.5, tEnd - tStart);
      const axT = drawAxes(
        ctx, 498, 52, 358, 304, [0, 1], [-24, 24],
        [[0, "過去"], [0.5, ""], [1, "現在"]],
        [[-20, "-20"], [-10, "-10"], [0, "0"], [10, "+10"], [20, "+20"]],
        "無次元時間 t（観測同化の瞬間にスプレッド帯が収縮！）", "状態変数 X(t)"
      );
      ctx.save();
      if (st.series.length > 1) {
        // Ensemble spread envelope
        ctx.fillStyle = "rgba(20, 184, 166, 0.24)";
        ctx.beginPath();
        for (let i = 0; i < st.series.length; i++) {
          const xn = (st.series[i][0] - tStart) / span;
          const py = axT.mapY(clamp(st.series[i][2] + st.series[i][3], -23.8, 23.8));
          if (i === 0) ctx.moveTo(axT.mapX(xn), py); else ctx.lineTo(axT.mapX(xn), py);
        }
        for (let i = st.series.length - 1; i >= 0; i--) {
          const xn = (st.series[i][0] - tStart) / span;
          ctx.lineTo(axT.mapX(xn), axT.mapY(clamp(st.series[i][2] - st.series[i][3], -23.8, 23.8)));
        }
        ctx.closePath(); ctx.fill();

        // Free-run diverging forecast (red dashed)
        ctx.strokeStyle = "#ef4444"; ctx.lineWidth = 1.6; ctx.setLineDash([4, 3]);
        ctx.beginPath();
        for (let i = 0; i < st.series.length; i++) {
          const xn = (st.series[i][0] - tStart) / span;
          const py = axT.mapY(clamp(st.series[i][4], -23.8, 23.8));
          if (i === 0) ctx.moveTo(axT.mapX(xn), py); else ctx.lineTo(axT.mapX(xn), py);
        }
        ctx.stroke(); ctx.setLineDash([]);

        // True trajectory (dark slate)
        ctx.strokeStyle = "#0f172a"; ctx.lineWidth = 2.2;
        ctx.beginPath();
        for (let i = 0; i < st.series.length; i++) {
          const xn = (st.series[i][0] - tStart) / span;
          const py = axT.mapY(clamp(st.series[i][1], -23.8, 23.8));
          if (i === 0) ctx.moveTo(axT.mapX(xn), py); else ctx.lineTo(pxOr(axT.mapX(xn)), py);
        }
        function pxOr(v) { return v; }
        ctx.stroke();

        // EnKF mean (teal)
        ctx.strokeStyle = "#0f766e"; ctx.lineWidth = 2.4;
        ctx.beginPath();
        for (let i = 0; i < st.series.length; i++) {
          const xn = (st.series[i][0] - tStart) / span;
          const py = axT.mapY(clamp(st.series[i][2], -23.8, 23.8));
          if (i === 0) ctx.moveTo(axT.mapX(xn), py); else ctx.lineTo(axT.mapX(xn), py);
        }
        ctx.stroke();
      }
      ctx.restore();

      const freeErr = Math.abs((st.freeRun[0] || 0) - (st.truth[0] || 0));
      return "EnKF 解析誤差 |X̄ - X_true| = " + (st.rmse || 0).toFixed(2) + " (スプレッド σ_ens = " + (st.sprX || 0).toFixed(2) +
             ") ｜ 同化なし自由予報誤差 = " + freeErr.toFixed(2);
    }
  };

  // =========================================================================
  // Ch.14: HESM 6-Power Wright's Law & Carbon Club (CBAM) Dynamics Simulator
  // =========================================================================
  SIM_SPECS["hesm-club-dynamics"] = {
    height: 360,
    controls: [
      { key: "pClub", label: "クラブ炭素価格 p_club", min: 0, max: 240, step: 10, value: 90, unit: " $/tCO2" },
      { key: "thetaClub", label: "CBAM 発動定足数 Θ_club", min: 0.30, max: 0.80, step: 0.05, value: 0.55, unit: "" },
      { key: "betaPv", label: "太陽光 Wright 学習指数 β_pv", min: 0.18, max: 0.45, step: 0.01, value: 0.38, unit: "" },
      { key: "trustGlob", label: "国際協調・学習波及度 T_glob", min: 0.15, max: 0.95, step: 0.05, value: 0.65, unit: "" }
    ],
    presets: [
      { label: "協調炭素クラブ + 高速学習", values: { pClub: 120, thetaClub: 0.50, betaPv: 0.38, trustGlob: 0.80 } },
      { label: "標準 HESM (Θ=0.55)", values: { pClub: 90, thetaClub: 0.55, betaPv: 0.38, trustGlob: 0.65 } },
      { label: "多極分断・CBAM不成立", values: { pClub: 30, thetaClub: 0.75, betaPv: 0.26, trustGlob: 0.25 } }
    ],
    init(params) { return { phase: 0 }; },
    step(st, params, dt) { st.phase = (st.phase + dt * 0.45) % 1.0; },
    draw(ctx, W, H, st, params) {
      ctx.clearRect(0, 0, W, H);
      const pad = 12, gap = 14;
      const pw = (W - pad * 2 - gap) / 2;
      const ph = H - pad * 2;
      const nations = [
        [0.21, 0.05, 0.24, 0.62, 0.9], [0.18, 0.17, 0.18, 0.58, 0.8],
        [0.14, 0.06, 0.17, 0.84, 0.3], [0.08, 0.18, 0.07, 0.52, 0.3],
        [0.07, 0.02, 0.09, 0.76, 0.2], [0.06, 0.04, 0.05, 0.34, 0.6],
        [0.05, 0.07, 0.04, 0.48, 0.3], [0.05, 0.09, 0.04, 0.44, 0.4],
        [0.05, 0.03, 0.04, 0.28, 0.7], [0.04, 0.11, 0.03, 0.50, 0.2],
        [0.04, 0.10, 0.03, 0.46, 0.2], [0.03, 0.08, 0.02, 0.55, 0.1]
      ];
      const rawW = nations.map((n) => 0.50 * n[0] + 0.35 * n[1] + 0.15 * n[2]);
      const sumW = rawW.reduce((a, b) => a + b, 0);
      const Wb = rawW.map((w) => w / sumW);
      let member = nations.map((n) => (n[3] + 0.32 * (params.trustGlob - 0.5) >= 0.53));
      let Wclub = member.reduce((acc, m, idx) => acc + (m ? Wb[idx] : 0), 0);
      const cbamActive = (Wclub >= params.thetaClub && params.pClub >= 25);
      if (cbamActive) {
        for (let i = 0; i < nations.length; i++) {
          if (!member[i]) {
            const tariffPressure = (params.pClub / 160) * Wclub * (1 - 0.65 * nations[i][4]);
            if (nations[i][3] + tariffPressure >= 0.54) member[i] = true;
          }
        }
        Wclub = member.reduce((acc, m, idx) => acc + (m ? Wb[idx] : 0), 0);
      }
      const etaLearn = clamp(0.35 + 0.65 * params.trustGlob, 0.35, 1.0);
      const years = 100;
      const emSeries = [], dTSeries = [], cleanShareSeries = [];
      let Qpv = 1.0, Qwind = 1.0, cumPgC = 0.0, crossoverYr = null;
      for (let yr = 0; yr <= years; yr++) {
        const effP = params.pClub * (cbamActive ? (0.85 * Wclub + 0.25 * (1 - Wclub)) : (0.55 * Wclub));
        const cCoal = 0.018 * (1 + 0.28 * (cumPgC / 900)) + 0.00022 * effP;
        const cOg = 0.021 * (1 + 0.36 * (cumPgC / 700)) + 0.00014 * effP;
        const cPv = 0.052 * Math.max(0.12, Math.pow(Qpv, -etaLearn * params.betaPv));
        const cWind = 0.044 * Math.max(0.22, Math.pow(Qwind, -etaLearn * 0.24));
        const cClean = 0.52 * cPv + 0.30 * cWind + 0.18 * 0.042;
        const cFossil = 0.54 * cCoal + 0.46 * cOg;
        if (crossoverYr === null && cPv < cCoal) crossoverYr = yr;
        const logit = clamp((cFossil - cClean) * 95 + 0.9 * (params.trustGlob - 0.4), -4.5, 5.5);
        const targetClean = clamp(0.18 + 0.78 / (1 + Math.exp(-logit)), 0.15, 0.96);
        const prevClean = yr === 0 ? 0.22 : cleanShareSeries[yr - 1];
        const cleanSh = prevClean + 0.085 * (targetClean - prevClean);
        cleanShareSeries.push(cleanSh);
        const worldE = 610 * Math.pow(1.011, yr) * (1 - 0.18 * (yr / years));
        Qpv += (worldE * cleanSh * 0.55) / 140;
        Qwind += (worldE * cleanSh * 0.30) / 160;
        const emPgC = Math.max(0.35, (worldE * (1 - cleanSh)) * 0.0195);
        cumPgC += emPgC * 0.52;
        emSeries.push([yr, emPgC]);
        dTSeries.push([yr, 1.25 + 0.00175 * cumPgC]);
      }

      drawPanelBox(ctx, pad, pad, pw, ph, "K=12 国家の発言力 W_b と炭素クラブ参加・再エネ転換", "#0f766e");
      const bx = pad + 16, by = pad + 42, bw = pw - 32, bh = 128;
      ctx.save();
      ctx.font = "11px sans-serif";
      ctx.fillStyle = "#334155";
      ctx.fillText("クラブ加重シェア W_club = " + (Wclub * 100).toFixed(1) + "% (定足数 " + (params.thetaClub * 100).toFixed(0) + "%: " + (cbamActive ? "CBAM関税 発動中" : "未達・自主削減のみ") + ")", bx, by - 6);
      const barGap = 4, colW = (bw - barGap * 11) / 12;
      for (let i = 0; i < 12; i++) {
        const hBar = clamp(Wb[i] / 0.24, 0.08, 1.0) * (bh - 28);
        const x0 = bx + i * (colW + barGap), y0 = by + bh - 18 - hBar;
        ctx.fillStyle = member[i] ? "#0d9488" : "#94a3b8";
        ctx.fillRect(x0, y0, colW, hBar);
        ctx.strokeStyle = member[i] ? "#115e59" : "#64748b";
        ctx.lineWidth = 1;
        ctx.strokeRect(x0, y0, colW, hBar);
        ctx.fillStyle = "#475569";
        ctx.font = "9.5px sans-serif";
        ctx.textAlign = "center";
        ctx.fillText("N" + (i + 1), x0 + colW / 2, by + bh - 4);
      }
      ctx.restore();

      const axClean = drawAxes(ctx, pad + 42, pad + 202, pw - 58, ph - 236, [0, 100], [0, 100], [0, 25, 50, 75, 100], [0, 50, 100], "経過年 [yr]", "非化石電源比率 [%]");
      ctx.save();
      ctx.strokeStyle = "#0284c7"; ctx.lineWidth = 2.4;
      ctx.beginPath();
      for (let yr = 0; yr <= years; yr++) {
        const px = axClean.mapX(yr), py = axClean.mapY(cleanShareSeries[yr] * 100);
        if (yr === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      if (crossoverYr !== null) {
        const cx = axClean.mapX(crossoverYr), cy = axClean.mapY(cleanShareSeries[crossoverYr] * 100);
        ctx.fillStyle = "#d97706";
        ctx.beginPath(); ctx.arc(cx, cy, 4.2, 0, Math.PI * 2); ctx.fill();
        ctx.font = "10px sans-serif";
        ctx.fillText("PV<石炭 (" + crossoverYr + "年目)", clamp(cx + 6, pad + 46, pad + pw - 115), clamp(cy - 6, pad + 214, pad + ph - 42));
      }
      ctx.restore();

      const rx = pad + pw + gap;
      drawPanelBox(ctx, rx, pad, pw, ph, "全球 CO2 排出量 [PgC/yr] と全球平均昇温 ΔT_s [K]", "#1d4ed8");
      const axEm = drawAxes(ctx, rx + 44, pad + 46, pw - 62, (ph - 118) / 2, [0, 100], [0, 14], [0, 25, 50, 75, 100], [0, 7, 14], "", "排出 [PgC/yr]");
      ctx.save();
      ctx.strokeStyle = "#dc2626"; ctx.lineWidth = 2.3;
      ctx.beginPath();
      for (let i = 0; i < emSeries.length; i++) {
        const px = axEm.mapX(emSeries[i][0]), py = axEm.mapY(clamp(emSeries[i][1], 0, 14));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      const axDT = drawAxes(ctx, rx + 44, pad + 76 + (ph - 118) / 2, pw - 62, (ph - 118) / 2, [0, 100], [1.0, 4.0], [0, 25, 50, 75, 100], [1.0, 2.0, 3.0, 4.0], "経過年 [yr]", "昇温 ΔT_s [K]");
      ctx.save();
      ctx.strokeStyle = "#94a3b8"; ctx.setLineDash([4, 3]);
      ctx.beginPath(); ctx.moveTo(axDT.mapX(0), axDT.mapY(2.0)); ctx.lineTo(axDT.mapX(100), axDT.mapY(2.0)); ctx.stroke();
      ctx.setLineDash([]);
      ctx.strokeStyle = "#7c3aed"; ctx.lineWidth = 2.5;
      ctx.beginPath();
      for (let i = 0; i < dTSeries.length; i++) {
        const px = axDT.mapX(dTSeries[i][0]), py = axDT.mapY(clamp(dTSeries[i][1], 1.0, 4.0));
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
      ctx.restore();

      const endEm = emSeries[emSeries.length - 1][1];
      const endDT = dTSeries[dTSeries.length - 1][1];
      const endClean = cleanShareSeries[cleanShareSeries.length - 1] * 100;
      return "クラブ発言力 W_club = " + (Wclub * 100).toFixed(1) + "% (" + (cbamActive ? "CBAM発動" : "CBAM未発動") +
             ") ｜ 100年後: 非化石電源 " + endClean.toFixed(1) + "%, 排出 " + endEm.toFixed(2) + " PgC/yr, ΔT_s = +" + endDT.toFixed(2) + " K";
    }
  };

  // =========================================================================
  // DOM Hydration, Controls, Retina Canvas & IntersectionObserver Engine
  // =========================================================================
  const instances = [];
  let sharedIo = null;
  let rafStarted = false;

  function ensureIntersectionObserver() {
    if (sharedIo || !("IntersectionObserver" in window)) return sharedIo;
    sharedIo = new IntersectionObserver((entries) => {
      for (const en of entries) {
        const found = instances.find((it) => it.container === en.target);
        if (found) {
          found.inViewport = en.isIntersecting;
          found.lastTs = 0;
        }
      }
    }, { rootMargin: "120px 0px" });
    return sharedIo;
  }

  function releaseSimulatorInstance(inst) {
    if (!inst) return;
    inst.playing = false;
    inst.inViewport = false;
    if (sharedIo && inst.container) {
      try { sharedIo.unobserve(inst.container); } catch {}
    }
    if (inst.cleanupListeners) {
      try { inst.cleanupListeners(); } catch {}
    }
    if (inst.state) {
      if (inst.state.offCanvas) { inst.state.offCanvas.width = 1; inst.state.offCanvas.height = 1; }
      if (inst.state.gwCanvas) { inst.state.gwCanvas.width = 1; inst.state.gwCanvas.height = 1; }
    }
    if (inst.canvas) {
      inst.canvas.width = 1;
      inst.canvas.height = 1;
    }
    if (inst.container) {
      inst.container.classList.remove("aoba-sim-mounted");
    }
    inst.state = {};
  }

  function unmountSimulators(rootEl) {
    for (let i = instances.length - 1; i >= 0; i--) {
      const it = instances[i];
      if (!rootEl || !it.container.isConnected || rootEl.contains(it.container)) {
        releaseSimulatorInstance(it);
        instances.splice(i, 1);
      }
    }
  }

  function tickAll(ts) {
    for (let i = instances.length - 1; i >= 0; i--) {
      const it = instances[i];
      if (!it.container.isConnected) {
        releaseSimulatorInstance(it);
        instances.splice(i, 1);
        continue;
      }
      if (!it.playing || !it.inViewport) continue;
      const dt = it.lastTs ? Math.min(0.05, (ts - it.lastTs) / 1000) : 0.016;
      it.lastTs = ts;
      it.spec.step(it.state, it.params, dt);
      it.renderOnce();
    }
    window.requestAnimationFrame(tickAll);
  }

  function mountAllSimulators(rootEl) {
    for (let i = instances.length - 1; i >= 0; i--) {
      if (!instances[i].container.isConnected) {
        releaseSimulatorInstance(instances[i]);
        instances.splice(i, 1);
      }
    }
    const scope = (rootEl && rootEl.querySelectorAll) ? rootEl : document;
    const nodes = scope.querySelectorAll(".aoba-sim[data-sim]:not(.aoba-sim-mounted)");
    if (!nodes.length) return;

    const io = ensureIntersectionObserver();

    nodes.forEach((container) => {
      const simKey = container.getAttribute("data-sim") || "";
      const spec = SIM_SPECS[simKey];
      if (!spec) return;

      const simLabel = container.getAttribute("data-sim-label") || "対話型アニメーション";
      const simTitle = container.getAttribute("data-sim-title") || simKey;

      container.textContent = "";
      container.classList.add("aoba-sim-mounted");

      // 1. Header bar
      const head = document.createElement("div");
      head.className = "aoba-sim-head";

      const titleWrap = document.createElement("div");
      titleWrap.className = "aoba-sim-title-wrap";
      const badge = document.createElement("span");
      badge.className = "aoba-sim-badge";
      badge.textContent = "🎬 " + simLabel;
      const titleEl = document.createElement("strong");
      titleEl.className = "aoba-sim-title";
      titleEl.textContent = simTitle;
      titleWrap.appendChild(badge);
      titleWrap.appendChild(titleEl);
      head.appendChild(titleWrap);

      const actWrap = document.createElement("div");
      actWrap.className = "aoba-sim-actions no-print";

      const btnPlay = document.createElement("button");
      btnPlay.type = "button";
      btnPlay.className = "sim-btn primary";
      btnPlay.textContent = "⏸ 一時停止";

      const btnReset = document.createElement("button");
      btnReset.type = "button";
      btnReset.className = "sim-btn";
      btnReset.textContent = "↺ リセット";

      actWrap.appendChild(btnPlay);
      actWrap.appendChild(btnReset);

      if (spec.extraAction) {
        const btnExtra = document.createElement("button");
        btnExtra.type = "button";
        btnExtra.className = "sim-btn accent";
        btnExtra.textContent = spec.extraAction.label;
        btnExtra.addEventListener("click", () => {
          spec.extraAction.run(inst.state, inst.params);
          inst.renderOnce();
        });
        actWrap.appendChild(btnExtra);
      }

      const btnAsk = document.createElement("button");
      btnAsk.type = "button";
      btnAsk.className = "sim-btn tutor";
      btnAsk.textContent = "🤖 アニメを質問";

      const btnFb = document.createElement("button");
      btnFb.type = "button";
      btnFb.className = "sim-btn";
      btnFb.textContent = "📝 改善要望";

      actWrap.appendChild(btnAsk);
      actWrap.appendChild(btnFb);
      head.appendChild(actWrap);
      container.appendChild(head);

      // 2. Preset chips bar
      const params = {};
      const sliderRefs = {};
      for (const c of spec.controls) params[c.key] = c.val;

      if (spec.presets && spec.presets.length) {
        const presetBar = document.createElement("div");
        presetBar.className = "aoba-sim-presets no-print";
        const pLbl = document.createElement("span");
        pLbl.className = "preset-prefix";
        pLbl.textContent = "プリセット実験:";
        presetBar.appendChild(pLbl);

        spec.presets.forEach((pr) => {
          const b = document.createElement("button");
          b.type = "button";
          b.className = "sim-preset-chip";
          b.textContent = pr.label;
          b.addEventListener("click", () => {
            Object.keys(pr.vals).forEach((k) => {
              params[k] = pr.vals[k];
              if (sliderRefs[k]) {
                sliderRefs[k].input.value = String(pr.vals[k]);
                sliderRefs[k].valSpan.textContent = sliderRefs[k].ctrl.fmt(params[k]);
              }
            });
            spec.init(inst.state, params);
            spec.step(inst.state, params, 0.001);
            inst.renderOnce();
          });
          presetBar.appendChild(b);
        });
        container.appendChild(presetBar);
      }

      // 3. Responsive High-DPI Canvas
      const canvasWrap = document.createElement("div");
      canvasWrap.className = "aoba-sim-canvas-wrap";
      const canvas = document.createElement("canvas");
      const dpr = Math.min(DPR_CAP, window.devicePixelRatio || 1);
      canvas.width = LOGICAL_W * dpr;
      canvas.height = LOGICAL_H * dpr;
      canvas.className = "aoba-sim-canvas";
      canvasWrap.appendChild(canvas);
      container.appendChild(canvasWrap);

      // 4. Parameter sliders grid
      const ctrlGrid = document.createElement("div");
      ctrlGrid.className = "aoba-sim-controls no-print";
      spec.controls.forEach((ctrl) => {
        const item = document.createElement("label");
        item.className = "sim-ctrl-item";
        const topRow = document.createElement("div");
        topRow.className = "sim-ctrl-top";
        const nameSpan = document.createElement("span");
        nameSpan.textContent = ctrl.label;
        const valSpan = document.createElement("span");
        valSpan.className = "sim-ctrl-val";
        valSpan.textContent = ctrl.fmt(params[ctrl.key]);
        topRow.appendChild(nameSpan);
        topRow.appendChild(valSpan);

        const inp = document.createElement("input");
        inp.type = "range";
        inp.min = String(ctrl.min);
        inp.max = String(ctrl.max);
        inp.step = String(ctrl.step);
        inp.value = String(ctrl.val);
        inp.addEventListener("input", () => {
          params[ctrl.key] = Number(inp.value);
          valSpan.textContent = ctrl.fmt(params[ctrl.key]);
          if (!inst.playing) inst.renderOnce();
        });

        item.appendChild(topRow);
        item.appendChild(inp);
        ctrlGrid.appendChild(item);
        sliderRefs[ctrl.key] = { input: inp, valSpan, ctrl };
      });
      container.appendChild(ctrlGrid);

      // 5. Live Diagnostic Readout Footer
      const readout = document.createElement("div");
      readout.className = "aoba-sim-readout";
      container.appendChild(readout);

      const ctx = canvas.getContext("2d");
      const inst = {
        key: simKey,
        container,
        canvas,
        ctx,
        dpr,
        spec,
        params,
        state: {},
        playing: true,
        inViewport: !io,
        lastTs: 0,
        lastReadoutText: "",
        cleanupListeners: null,
        renderOnce() {
          ctx.save();
          ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
          ctx.fillStyle = "#f8fafc";
          ctx.fillRect(0, 0, LOGICAL_W, LOGICAL_H);
          const msg = spec.draw(ctx, this.state, this.params) || "";
          ctx.restore();
          if (msg !== this.lastReadoutText) {
            this.lastReadoutText = msg;
            readout.textContent = "📊 " + msg;
          }
        }
      };

      // Pointer drag hook (e.g. stirring eddies in 2D Navier-Stokes!)
      if (spec.onPointer) {
        canvas.classList.add("interactive-pointer");
        let dragging = false, prevX = 0, prevY = 0;
        const handlePtr = (clientX, clientY, isStart) => {
          const r = canvas.getBoundingClientRect();
          const nx = (clientX - r.left) / Math.max(1, r.width);
          const ny = (clientY - r.top) / Math.max(1, r.height);
          const dx = isStart ? 0 : nx - prevX;
          const dy = isStart ? 0 : ny - prevY;
          prevX = nx; prevY = ny;
          spec.onPointer(inst.state, nx, ny, dx, dy);
          if (!inst.playing) inst.renderOnce();
        };
        const onMove = (e) => { if (dragging) handlePtr(e.clientX, e.clientY, false); };
        const onUp = () => { dragging = false; };
        canvas.addEventListener("pointerdown", (e) => {
          dragging = true;
          handlePtr(e.clientX, e.clientY, true);
        });
        window.addEventListener("pointermove", onMove);
        window.addEventListener("pointerup", onUp);
        inst.cleanupListeners = () => {
          window.removeEventListener("pointermove", onMove);
          window.removeEventListener("pointerup", onUp);
        };
      }

      btnPlay.addEventListener("click", () => {
        inst.playing = !inst.playing;
        btnPlay.textContent = inst.playing ? "⏸ 一時停止" : "▶ 再生";
        inst.lastTs = 0;
      });

      btnReset.addEventListener("click", () => {
        spec.init(inst.state, inst.params);
        spec.step(inst.state, inst.params, 0.001);
        inst.renderOnce();
      });

      btnAsk.addEventListener("click", () => {
        const hooks = window.AOBA_TEXTBOOK_HOOKS;
        if (hooks && hooks.askAboutSim) {
          const paramLines = spec.controls.map((c) => c.label + " = " + c.fmt(inst.params[c.key]));
          const runtimeCode = [
            "// SIM_SPECS[\"" + simKey + "\"] implementation",
            spec.init ? String(spec.init) : "",
            spec.step ? String(spec.step) : "",
            spec.draw ? String(spec.draw) : ""
          ].filter(Boolean).join("\n\n");
          hooks.askAboutSim(
            container,
            simLabel,
            simTitle + " (" + inst.lastReadoutText + ")",
            canvas,
            {
              simKey,
              simLabel,
              simTitle,
              readout: inst.lastReadoutText,
              paramSummary: paramLines.join(" ／ "),
              runtimeSource: runtimeCode
            }
          );
        }
      });

      btnFb.addEventListener("click", () => {
        const hooks = window.AOBA_TEXTBOOK_HOOKS;
        if (hooks && hooks.feedbackOnSim) {
          hooks.feedbackOnSim(container, simLabel, simTitle + " — " + inst.lastReadoutText);
        }
      });

      spec.init(inst.state, inst.params);
      spec.step(inst.state, inst.params, 0.001);
      inst.renderOnce();
      instances.push(inst);
      if (io) io.observe(container);
    });

    if (!rafStarted) {
      rafStarted = true;
      window.requestAnimationFrame(tickAll);
    }
  }

  window.AOBA_SIMS = {
    mount(rootEl) {
      for (let i = instances.length - 1; i >= 0; i--) {
        if (!instances[i].container.isConnected) {
          releaseSimulatorInstance(instances[i]);
          instances.splice(i, 1);
        }
      }
      mountAllSimulators(rootEl);
    },
    unmount(rootEl) {
      unmountSimulators(rootEl || document);
    }
  };

  if (document.readyState === "loading") {
    document.addEventListener("DOMContentLoaded", () => mountAllSimulators(document));
  } else {
    mountAllSimulators(document);
  }
  if (document.fonts && document.fonts.ready) {
    document.fonts.ready.then(() => {
      instances.forEach((inst) => { if (!inst.playing) inst.renderOnce(); });
    }).catch(() => {});
  }
})();
