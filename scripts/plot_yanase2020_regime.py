#!/usr/bin/env python3
"""Plot AOBA 3D CRM RCE self-aggregation time-series and Yanase et al. (2020) Regime Diagram."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


# Reference regime boundaries digitized from Yanase et al. (2020, Fig. 2b)
YANASE2020_BOUNDARY = np.array([
    [500.0, 500.0],
    [1000.0, 490.0],
    [1500.0, 465.0],
    [1750.0, 355.0],
    [1875.0, 310.0],
    [2000.0, 200.0],
    [3000.0, 155.0],
    [4000.0, 145.0],
])

MH12_BOUNDARY = np.array([
    [1950.0, 960.0],
    [2000.0, 260.0],
    [3000.0, 198.0],
    [4000.0, 188.0],
])

AGG_PW_LT_30_THRESHOLD = 0.04
AGG_PW_STD_THRESHOLD = 4.0


def _classify_aggregated(d: dict) -> bool:
    """Classify Day 45-50 CSA onset: persistent dry fraction >= 0.04 and spatial std >= 4.0 kg m^-2."""
    pw30 = d.get("day45_50_pw_lt_30")
    pw_std = d.get("day45_50_pw_std")
    if pw30 is None or pw_std is None:
        return bool(d.get("aggregated", False))
    return bool(float(pw30) >= AGG_PW_LT_30_THRESHOLD and float(pw_std) >= AGG_PW_STD_THRESHOLD)


def _load_results(res_dir: Path) -> list[dict]:
    items: list[dict] = []
    for p in sorted(res_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("completed", False):
            d["aggregated"] = _classify_aggregated(d)
            items.append(d)
    items.sort(key=lambda d: (d["h_m"], -d["l_km"]))
    return items


def _load_all_results(res_dir: Path) -> tuple[list[dict], list[dict]]:
    """Return `(completed_items, pending_items)` sorted by `(h_m, -l_km)`."""
    completed: list[dict] = []
    pending: list[dict] = []
    for p in sorted(res_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("completed", False):
            d["aggregated"] = _classify_aggregated(d)
            completed.append(d)
        elif d.get("series", {}).get("t_day"):
            pending.append(d)
    completed.sort(key=lambda d: (d["h_m"], -d["l_km"]))
    pending.sort(key=lambda d: (d["h_m"], -d["l_km"]))
    return completed, pending


def _daily_running_mean(t_days: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute daily binned means of 3-hourly `PW_lt_30` series matching Fig. 2a smoothing."""
    max_day = max(int(np.ceil(float(np.max(t_days)))), 1) if len(t_days) else 50
    out_t: list[float] = [0.0]
    out_v: list[float] = [float(vals[0])]
    for d in range(1, min(max_day, 50) + 1):
        m = (t_days > (d - 1.0)) & (t_days <= float(d))
        if np.any(m):
            out_t.append(float(d))
            out_v.append(float(np.mean(vals[m])))
    return np.asarray(out_t), np.asarray(out_v)


def _infer_aoba_boundary(items: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Compute midpoint critical L(H) for large-domain CSA above the scattered regime per H."""
    by_h: dict[int, list[dict]] = {}
    for d in items:
        by_h.setdefault(int(d["h_m"]), []).append(d)

    hs: list[float] = []
    ls: list[float] = []
    for h in sorted(by_h):
        runs = sorted(by_h[h], key=lambda x: x["l_km"])
        agg_ls = [r["l_km"] for r in runs if r["aggregated"]]
        sca_ls = [r["l_km"] for r in runs if not r["aggregated"]]
        if agg_ls and sca_ls:
            max_sca = max(sca_ls)
            agg_above = [l for l in agg_ls if l > max_sca]
            if agg_above:
                hs.append(float(h))
                ls.append(0.5 * (max_sca + min(agg_above)))
    return np.asarray(hs), np.asarray(ls)


def _parse_proposal_point(spec: str | None) -> tuple[float, float, str] | None:
    if not spec:
        return None
    parts = [p.strip() for p in spec.split(",", 2)]
    if len(parts) < 2:
        raise ValueError(f"Invalid --proposal-point '{spec}'; expected 'H_m,L_km[,Label]'")
    lbl = parts[2] if len(parts) == 3 and parts[2] else "Proposed 3D CRM"
    return float(parts[0]), float(parts[1]), lbl


def plot_fig2_counterpart(
    items: list[dict],
    out_path: Path,
    *,
    pending_items: list[dict] | None = None,
    proposal_point: tuple[float, float, str] | None = None,
    dpi: int = 300,
) -> None:
    """Render two-panel Yanase et al. (2020) Fig. 2 counterpart for AOBA 3D CRM."""
    pending_items = pending_items or []
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "legend.fontsize": 6.3,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(12.2, 5.8), gridspec_kw={"width_ratios": [1.15, 1.0]}
    )

    agg_items = [d for d in items if d["aggregated"]]
    sca_items = [d for d in items if not d["aggregated"]]
    cmap = plt.get_cmap("tab20")

    for i, d in enumerate(agg_items):
        td = np.asarray(d["series"]["t_day"], dtype=np.float64)
        yv = np.asarray(d["series"]["pw_lt_30"], dtype=np.float64)
        xt, xv = _daily_running_mean(td, yv)
        ax_a.plot(
            xt, xv, color=cmap(i % 20), linestyle="-", linewidth=1.45, label=d["name"]
        )

    for j, d in enumerate(sca_items):
        td = np.asarray(d["series"]["t_day"], dtype=np.float64)
        yv = np.asarray(d["series"]["pw_lt_30"], dtype=np.float64)
        xt, xv = _daily_running_mean(td, yv)
        ax_a.plot(
            xt, xv, color=cmap((len(agg_items) + j) % 20), linestyle="--", linewidth=1.0,
            alpha=0.80, label=d["name"]
        )

    pending_colors = ["#ff7f0e", "#d95f02", "#e6550d", "#a63603"]
    for k, d in enumerate(pending_items):
        td = np.asarray(d["series"]["t_day"], dtype=np.float64)
        yv = np.asarray(d["series"]["pw_lt_30"], dtype=np.float64)
        xt, xv = _daily_running_mean(td, yv)
        cur_day = int(round(float(d.get("current_day", td[-1]))))
        ax_a.plot(
            xt, xv, color=pending_colors[k % len(pending_colors)], linestyle=":",
            linewidth=1.3, alpha=0.9, label=f"{d['name']} (d{cur_day})"
        )

    ax_a.axhline(
        AGG_PW_LT_30_THRESHOLD,
        color="#666666",
        linestyle=":",
        linewidth=0.9,
        label=f"Threshold ({AGG_PW_LT_30_THRESHOLD:.2f})",
    )
    ax_a.set_xlim(0.0, 50.0)
    ax_a.set_ylim(0.0, 0.85)
    ax_a.set_xlabel("Time (day)")
    ax_a.set_ylabel(r"Area fraction with $\mathrm{PW} < 30\ \mathrm{kg\ m^{-2}}$")
    n_tot = len(items) + len(pending_items)
    status_tag = f"{len(items)}/{n_tot} completed" if pending_items else f"{len(items)} completed"
    ax_a.set_title(rf"(a) Dry-patch fraction evolution ($\mathrm{{PW}} < 30\ \mathrm{{kg\ m^{{-2}}}}$, {status_tag})")
    ax_a.grid(True, linestyle=":", alpha=0.45)

    n_cols = 5 if n_tot > 30 else (4 if n_tot > 20 else 3)
    ax_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.14),
        ncol=n_cols,
        frameon=True,
        framealpha=0.92,
        edgecolor="#bbbbbb",
        handlelength=1.5,
        columnspacing=0.75,
        labelspacing=0.30,
    )

    # Panel (b): RCE Regime Diagram (H vs L)
    if agg_items:
        ax_b.scatter(
            [d["h_m"] for d in agg_items],
            [d["l_km"] for d in agg_items],
            c="#d62728",
            marker="o",
            s=46,
            zorder=5,
            label="AOBA aggregated",
        )
    if sca_items:
        ax_b.scatter(
            [d["h_m"] for d in sca_items],
            [d["l_km"] for d in sca_items],
            c="#111111",
            marker="x",
            s=36,
            linewidths=1.2,
            zorder=5,
            label="AOBA scattered",
        )
    if pending_items:
        ax_b.scatter(
            [d["h_m"] for d in pending_items],
            [d["l_km"] for d in pending_items],
            facecolors="none",
            edgecolors="#ff7f0e",
            marker="s",
            s=54,
            linewidths=1.5,
            zorder=6,
            label="AOBA in progress",
        )
        for d in pending_items:
            cur_day = int(round(float(d.get("current_day", d["series"]["t_day"][-1]))))
            x_off = -95.0 if d["h_m"] >= 2000 else 75.0
            ha_align = "right" if d["h_m"] >= 2000 else "left"
            ax_b.text(
                float(d["h_m"]) + x_off, float(d["l_km"]) + 6.0, f"d{cur_day}",
                fontsize=7.2, color="#d95f02", ha=ha_align, va="bottom", zorder=7
            )

    bh, bl = _infer_aoba_boundary(items)
    if len(bh) >= 2:
        ax_b.plot(bh, bl, "k-", linewidth=2.0, zorder=4, label="AOBA large-domain boundary")
    elif len(bh) == 1:
        ax_b.plot(
            [bh[0] - 200.0, bh[0] + 150.0], [bl[0], bl[0]],
            "k-", linewidth=2.2, zorder=4, label=f"AOBA boundary ({int(bl[0])} km at {int(bh[0])} m)"
        )

    ax_b.plot(
        YANASE2020_BOUNDARY[:, 0],
        YANASE2020_BOUNDARY[:, 1],
        color="#1f77b4",
        linestyle="--",
        linewidth=1.4,
        zorder=3,
        label="Yanase et al. (2020) SCALE",
    )
    ax_b.plot(
        MH12_BOUNDARY[:, 0],
        MH12_BOUNDARY[:, 1],
        color="#555555",
        linestyle=":",
        linewidth=1.3,
        zorder=3,
        label="MH12 reference",
    )

    if proposal_point is not None:
        ph, pl, plbl = proposal_point
        ax_b.scatter(
            [ph], [pl],
            c="#2ca02c",
            marker="*",
            s=195,
            edgecolors="#0b3d0b",
            linewidths=0.9,
            zorder=8,
            label=plbl,
        )

    # Highlight SP embedded CRM domain widths (32, 64, 96, 128 km) cleanly along the left
    for sp_l, txt in [(32, "32 km"), (64, "64 km"), (96, "96 km"), (128, "128 km")]:
        ax_b.axhline(sp_l, color="#999999", linestyle="-.", linewidth=0.60, alpha=0.45)
        ax_b.text(65.0, sp_l + 6.0, txt, fontsize=6.6, color="#666666", ha="left")

    # Label Yanase et al. (2020) reference boundary regimes I, II, III
    for hx, ly, lbl in [(850.0, 515.0, "I"), (1680.0, 355.0, "II"), (3300.0, 175.0, "III")]:
        ax_b.text(hx, ly, lbl, fontsize=9.0, fontweight="bold", color="#1f77b4", ha="center")

    ax_b.set_xlim(0.0, 4250.0)
    ax_b.set_ylim(0.0, 1020.0)
    ax_b.set_xlabel("Horizontal grid spacing $H$ (m)")
    ax_b.set_ylabel("Domain size $L$ (km)")
    ax_b.set_title("(b) RCE Regime Diagram (AOBA 3D CRM)")
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(
        loc="upper right",
        fontsize=6.8,
        frameon=True,
        framealpha=0.92,
        edgecolor="#bbbbbb",
    )

    fig.subplots_adjust(left=0.06, right=0.98, top=0.92, bottom=0.33, wspace=0.20)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics_figure(
    items: list[dict],
    snap_dir: Path,
    out_path: Path,
    *,
    pending_items: list[dict] | None = None,
    proposal_point: tuple[float, float, str] | None = None,
    dpi: int = 300,
) -> None:
    """Render PW spatial standard deviation regime map and representative Day-50 PW snapshots."""
    pending_items = pending_items or []
    fig = plt.figure(figsize=(13.8, 6.8))
    gs = fig.add_gridspec(
        2, 7,
        width_ratios=[1.45, 0.06, 0.28, 1.0, 1.0, 1.0, 0.06],
        wspace=0.22,
        hspace=0.34,
    )

    max_std = max([d["day45_50_pw_std"] for d in items] + [10.0])
    ax_map = fig.add_subplot(gs[:, 0])
    sc = ax_map.scatter(
        [d["h_m"] for d in items],
        [d["l_km"] for d in items],
        c=[d["day45_50_pw_std"] for d in items],
        cmap="plasma",
        s=60,
        edgecolors="k",
        linewidths=0.6,
        vmin=0.0,
        vmax=max_std,
        zorder=5,
        label="Completed (day 45–50)",
    )
    if pending_items:
        pend_std = [float(d["series"]["pw_std"][-1]) for d in pending_items]
        ax_map.scatter(
            [d["h_m"] for d in pending_items],
            [d["l_km"] for d in pending_items],
            c=pend_std,
            cmap="plasma",
            marker="s",
            s=62,
            edgecolors="#ff7f0e",
            linewidths=1.4,
            vmin=0.0,
            vmax=max_std,
            zorder=6,
            label="In progress (latest)",
        )
    cax_map = fig.add_subplot(gs[:, 1])
    cbar = fig.colorbar(sc, cax=cax_map)
    cbar.set_label(r"Spatial $\sigma_{\mathrm{PW}}\ (\mathrm{kg\ m^{-2}})$")
    ax_map.plot(YANASE2020_BOUNDARY[:, 0], YANASE2020_BOUNDARY[:, 1], "k--", linewidth=1.1, label="Yanase20")
    bh, bl = _infer_aoba_boundary(items)
    if len(bh) >= 2:
        ax_map.plot(bh, bl, "k-", linewidth=1.6, label="AOBA boundary")
    elif len(bh) == 1:
        ax_map.plot([bh[0] - 200.0, bh[0] + 150.0], [bl[0], bl[0]], "k-", linewidth=1.8, label="AOBA boundary")
    if proposal_point is not None:
        ax_map.scatter(
            [proposal_point[0]], [proposal_point[1]],
            c="#2ca02c", marker="*", s=180, edgecolors="#0b3d0b", linewidths=0.8,
            zorder=8, label="Proposed 3D CRM",
        )
    ax_map.set_xlim(0, 4250)
    ax_map.set_ylim(0, 1020)
    ax_map.set_xlabel("$H$ (m)")
    ax_map.set_ylabel("$L$ (km)")
    ax_map.set_title(r"(a) Spatial $\sigma_{\mathrm{PW}}$ regime map")
    ax_map.grid(True, linestyle=":", alpha=0.45)
    ax_map.legend(loc="upper left", frameon=True, framealpha=0.92, edgecolor="#bbbbbb", fontsize=6.8)

    # Pick 6 representative snapshots across small-box pocket, scattered window, large-domain CSA, and fine-H wet regimes
    preferred = ["H1000L560", "H1500L576", "H1750L378", "H2000L384", "H2000L96", "H4000L384"]
    item_map = {d["name"]: d for d in items}
    chosen = [item_map[k] for k in preferred if k in item_map and (snap_dir / f"{k}_pw_day50.npy").exists()]
    if len(chosen) < 6:
        avail = [d for d in items if (snap_dir / f"{d['name']}_pw_day50.npy").exists() and d not in chosen]
        chosen.extend(avail[: 6 - len(chosen)])

    panel_tags = ["(b)", "(c)", "(d)", "(e)", "(f)", "(g)"]
    last_im = None
    for idx in range(6):
        r = idx // 3
        c = 3 + (idx % 3)
        ax = fig.add_subplot(gs[r, c])
        if idx < len(chosen):
            d = chosen[idx]
            pw = np.load(snap_dir / f"{d['name']}_pw_day50.npy")
            last_im = ax.imshow(
                pw,
                origin="lower",
                extent=[0, d["l_km"], 0, d["l_km"]],
                cmap="YlGnBu",
                vmin=15.0,
                vmax=60.0,
            )
            tag = "AGG" if d["aggregated"] else "SCA"
            ax.set_title(
                f"{panel_tags[idx]} {d['name']} ({tag}, $\\sigma$={d['day45_50_pw_std']:.1f})",
                fontsize=8.6,
            )
            if r == 1:
                ax.set_xlabel("$x$ (km)", fontsize=8)
            if idx % 3 == 0:
                ax.set_ylabel("$y$ (km)", fontsize=8)
        else:
            ax.axis("off")

    cax = fig.add_subplot(gs[:, 6])
    if last_im is not None:
        cbar2 = fig.colorbar(last_im, cax=cax)
        cbar2.set_label(r"Day-50 PW ($\mathrm{kg\ m^{-2}}$)", fontsize=9)
    else:
        cax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot AOBA Yanase2020 RCE Regime Diagram")
    parser.add_argument("--work-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    parser.add_argument(
        "--proposal-point",
        type=str,
        default=None,
        help="Optional 'H_m,L_km[,Label]' marker to highlight proposed 3D CRM settings.",
    )
    parser.add_argument("--dpi", type=int, default=300, help="Output figure DPI (default: 300).")
    args = parser.parse_args()

    work_dir = Path(args.work_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    items, pending_items = _load_all_results(work_dir / "results")
    if not items:
        raise SystemExit(f"No completed results in {work_dir / 'results'}")

    prop = _parse_proposal_point(args.proposal_point)
    plot_fig2_counterpart(
        items, out_dir / "yanase2020_fig2_aoba.png",
        pending_items=pending_items, proposal_point=prop, dpi=args.dpi,
    )
    plot_diagnostics_figure(
        items, work_dir / "snapshots", out_dir / "yanase2020_rce_diagnostics.png",
        pending_items=pending_items, proposal_point=prop, dpi=args.dpi,
    )
    print(f"Rendered {len(items)} completed (+ {len(pending_items)} in-progress) cases -> {out_dir}")


if __name__ == "__main__":
    main()
