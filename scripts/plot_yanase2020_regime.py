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


def _load_results(res_dir: Path) -> list[dict]:
    items: list[dict] = []
    for p in sorted(res_dir.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        if d.get("completed", False):
            items.append(d)
    items.sort(key=lambda d: (d["h_m"], -d["l_km"]))
    return items


def _daily_running_mean(t_days: np.ndarray, vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Compute daily binned means of 3-hourly `PW_lt_30` series matching Fig. 2a smoothing."""
    days = np.arange(0, 51, dtype=np.float64)
    out_t: list[float] = [0.0]
    out_v: list[float] = [float(vals[0])]
    for d in range(1, 51):
        m = (t_days > (d - 1.0)) & (t_days <= float(d))
        if np.any(m):
            out_t.append(float(d))
            out_v.append(float(np.mean(vals[m])))
    return np.asarray(out_t), np.asarray(out_v)


def _infer_aoba_boundary(items: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    """Compute midpoint critical L(H) boundary separating aggregated vs scattered per H."""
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
            min_agg = min(agg_ls)
            below_sca = [l for l in sca_ls if l < min_agg]
            if below_sca:
                hs.append(float(h))
                ls.append(0.5 * (max(below_sca) + min_agg))
    return np.asarray(hs), np.asarray(ls)


def plot_fig2_counterpart(items: list[dict], out_path: Path) -> None:
    """Render two-panel Yanase et al. (2020) Fig. 2 counterpart for AOBA 3D CRM."""
    plt.rcParams.update({
        "font.size": 9,
        "axes.titlesize": 10.5,
        "axes.labelsize": 10,
        "legend.fontsize": 6.8,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
    })

    fig, (ax_a, ax_b) = plt.subplots(
        1, 2, figsize=(11.6, 5.6), gridspec_kw={"width_ratios": [1.18, 1.0]}
    )

    agg_items = [d for d in items if d["aggregated"]]
    sca_items = [d for d in items if not d["aggregated"]]
    cmap = plt.get_cmap("tab20")

    for i, d in enumerate(agg_items):
        td = np.asarray(d["series"]["t_day"], dtype=np.float64)
        yv = np.asarray(d["series"]["pw_lt_30"], dtype=np.float64)
        xt, xv = _daily_running_mean(td, yv)
        ax_a.plot(
            xt, xv, color=cmap(i % 20), linestyle="-", linewidth=1.35, label=d["name"]
        )

    for j, d in enumerate(sca_items):
        td = np.asarray(d["series"]["t_day"], dtype=np.float64)
        yv = np.asarray(d["series"]["pw_lt_30"], dtype=np.float64)
        xt, xv = _daily_running_mean(td, yv)
        ax_a.plot(
            xt, xv, color=cmap((len(agg_items) + j) % 20), linestyle="--", linewidth=1.05,
            alpha=0.85, label=d["name"]
        )

    ax_a.axhline(0.10, color="#666666", linestyle=":", linewidth=0.9, label="Threshold (0.10)")
    ax_a.set_xlim(0.0, 50.0)
    ax_a.set_ylim(0.0, 0.85)
    ax_a.set_xlabel("Time (day)")
    ax_a.set_ylabel(r"Area fraction with $\mathrm{PW} < 30\ \mathrm{kg\ m^{-2}}$")
    ax_a.set_title("(a) Dry-patch fraction evolution ($\\mathrm{PW} < 30\\ \\mathrm{kg\\ m^{-2}}$)")
    ax_a.grid(True, linestyle=":", alpha=0.45)

    n_cols = 4 if len(items) > 24 else 3
    ax_a.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=n_cols,
        frameon=True,
        framealpha=0.92,
        edgecolor="#bbbbbb",
        handlelength=1.8,
        columnspacing=0.9,
        labelspacing=0.35,
    )

    # Panel (b): RCE Regime Diagram (H vs L)
    if agg_items:
        ax_b.scatter(
            [d["h_m"] for d in agg_items],
            [d["l_km"] for d in agg_items],
            c="#d62728",
            marker="o",
            s=44,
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

    bh, bl = _infer_aoba_boundary(items)
    if len(bh) >= 2:
        ax_b.plot(bh, bl, "k-", linewidth=2.0, zorder=4, label="AOBA regime boundary")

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

    # Highlight SP embedded CRM domain widths (32, 64, 128 km) on the left to avoid H=4000 m markers
    for sp_l, txt in [(32, "SP 32 km"), (64, "SP 64 km"), (128, "SP 128 km")]:
        ax_b.axhline(sp_l, color="#999999", linestyle="-.", linewidth=0.65, alpha=0.55)
        ax_b.text(80.0, sp_l + 8.0, txt, fontsize=7.0, color="#555555", ha="left")

    # Label Yanase et al. (2020) reference boundary regimes I, II, III
    for hx, ly, lbl in [(850.0, 515.0, "I"), (1680.0, 355.0, "II"), (3300.0, 175.0, "III")]:
        ax_b.text(hx, ly, lbl, fontsize=9.0, fontweight="bold", color="#1f77b4", ha="center")

    ax_b.set_xlim(0.0, 4200.0)
    ax_b.set_ylim(0.0, 1000.0)
    ax_b.set_xlabel("Horizontal grid spacing $H$ (m)")
    ax_b.set_ylabel("Domain size $L$ (km)")
    ax_b.set_title("(b) RCE Regime Diagram (AOBA 3D CRM)")
    ax_b.grid(True, linestyle=":", alpha=0.45)
    ax_b.legend(
        loc="upper right",
        frameon=True,
        framealpha=0.92,
        edgecolor="#bbbbbb",
    )

    fig.subplots_adjust(left=0.07, right=0.97, top=0.92, bottom=0.33, wspace=0.22)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def plot_diagnostics_figure(items: list[dict], snap_dir: Path, out_path: Path) -> None:
    """Render PW spatial standard deviation regime map and representative Day-50 PW snapshots."""
    fig = plt.figure(figsize=(12.0, 6.8))
    gs = fig.add_gridspec(2, 4, width_ratios=[1.35, 1.0, 1.0, 1.0], wspace=0.28, hspace=0.34)

    ax_map = fig.add_subplot(gs[:, 0])
    sc = ax_map.scatter(
        [d["h_m"] for d in items],
        [d["l_km"] for d in items],
        c=[d["day45_50_pw_std"] for d in items],
        cmap="plasma",
        s=58,
        edgecolors="k",
        linewidths=0.6,
        vmin=0.0,
        vmax=max(12.0, max(d["day45_50_pw_std"] for d in items)),
    )
    cbar = fig.colorbar(sc, ax=ax_map, pad=0.03)
    cbar.set_label(r"Day 45–50 mean $\sigma_{\mathrm{PW}}\ (\mathrm{kg\ m^{-2}})$")
    ax_map.plot(YANASE2020_BOUNDARY[:, 0], YANASE2020_BOUNDARY[:, 1], "k--", linewidth=1.1, label="Yanase20")
    bh, bl = _infer_aoba_boundary(items)
    if len(bh) >= 2:
        ax_map.plot(bh, bl, "k-", linewidth=1.6, label="AOBA boundary")
    ax_map.set_xlim(0, 4200)
    ax_map.set_ylim(0, 1000)
    ax_map.set_xlabel("$H$ (m)")
    ax_map.set_ylabel("$L$ (km)")
    ax_map.set_title(r"(a) Day 45–50 spatial $\sigma_{\mathrm{PW}}$")
    ax_map.grid(True, linestyle=":", alpha=0.45)
    ax_map.legend(loc="upper right", frameon=True, framealpha=0.9, edgecolor="#bbbbbb", fontsize=7.5)

    # Pick up to 6 representative snapshots across small/scattered/boundary/aggregated
    preferred = ["H4000L32", "H2000L64", "H1000L192", "H1500L384", "H2000L384", "H1000L560"]
    item_map = {d["name"]: d for d in items}
    chosen = [item_map[k] for k in preferred if k in item_map and (snap_dir / f"{k}_pw_day50.npy").exists()]
    if len(chosen) < 6:
        avail = [d for d in items if (snap_dir / f"{d['name']}_pw_day50.npy").exists() and d not in chosen]
        chosen.extend(avail[: 6 - len(chosen)])

    for idx in range(6):
        r = idx // 3
        c = 1 + (idx % 3)
        ax = fig.add_subplot(gs[r, c])
        if idx < len(chosen):
            d = chosen[idx]
            pw = np.load(snap_dir / f"{d['name']}_pw_day50.npy")
            im = ax.imshow(
                pw,
                origin="lower",
                extent=[0, d["l_km"], 0, d["l_km"]],
                cmap="YlGnBu",
                vmin=15.0,
                vmax=70.0,
            )
            tag = "AGG" if d["aggregated"] else "SCA"
            ax.set_title(f"{d['name']} ({tag}, {d['day45_50_pw_lt_30']:.2f})", fontsize=8.8)
            ax.set_xlabel("$x$ (km)", fontsize=8)
            ax.set_ylabel("$y$ (km)", fontsize=8)
            if idx == 5:
                cbar2 = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
                cbar2.set_label(r"PW ($\mathrm{kg\ m^{-2}}$)", fontsize=8)
        else:
            ax.axis("off")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot AOBA Yanase2020 RCE Regime Diagram")
    parser.add_argument("--work-dir", type=str, required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()

    work_dir = Path(args.work_dir).expanduser().resolve()
    out_dir = Path(args.out_dir).expanduser().resolve()
    items = _load_results(work_dir / "results")
    if not items:
        raise SystemExit(f"No completed results in {work_dir / 'results'}")

    plot_fig2_counterpart(items, out_dir / "yanase2020_fig2_aoba.png")
    plot_diagnostics_figure(items, work_dir / "snapshots", out_dir / "yanase2020_rce_diagnostics.png")
    print(f"Rendered {len(items)} completed cases -> {out_dir}")


if __name__ == "__main__":
    main()
