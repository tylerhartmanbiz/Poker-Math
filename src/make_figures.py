"""Render the README charts into docs/img/."""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/img"
OUT.mkdir(parents=True, exist_ok=True)
INK, MUTED, ACCENT, RED, GRID = "#1f2328", "#8b949e", "#2f6feb", "#cf222e", "#d8dee4"
plt.rcParams.update({"font.size": 11, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": INK,
                     "ytick.color": INK, "axes.spines.top": False, "axes.spines.right": False,
                     "figure.dpi": 160, "savefig.bbox": "tight", "savefig.facecolor": "white"})


def ev_loss_by_player():
    d = pd.read_csv(ROOT / "report/pro_scorecard.csv").dropna(subset=["ev_loss_pct_pot"])
    d = d.sort_values("ev_loss_pct_pot", ascending=False)
    fig, ax = plt.subplots(figsize=(8, 5.2))
    for i, r in enumerate(d.itertuples()):
        c = MUTED if r.kind != "Pro" else ACCENT
        ax.plot([r.ev_loss_pct_pot_ci_lo, r.ev_loss_pct_pot_ci_hi], [i, i], color=c, alpha=0.45, lw=3, solid_capstyle="round")
        ax.plot(r.ev_loss_pct_pot, i, "o", color=c, ms=8)
    plu = d[d.kind != "Pro"].ev_loss_pct_pot.iloc[0]
    ax.axvline(plu, color=MUTED, ls="--", lw=1)
    ax.text(plu, -0.9, " Pluribus (AI) = measurement floor", color=MUTED, fontsize=9, va="center")
    ax.set_ylim(-1.3, len(d) - 0.5)
    ax.set_yticks(range(len(d)), [p if k == "Pro" else f"{p} (AI)" for p, k in zip(d.player, d.kind)])
    ax.set_xlabel("EV lost per postflop decision (% of pot), 95% interval")
    ax.set_title("Elite pros vs the solver: how much EV each decision gives up", loc="left", fontsize=13, color=INK)
    ax.grid(axis="x", color=GRID, lw=0.6)
    fig.savefig(OUT / "ev_loss_by_player.png")


def adherence_vs_winrate():
    d = pd.read_csv(ROOT / "report/pro_scorecard.csv")
    d = d[(d.kind == "Pro") & (d.hands >= 1300)]
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.errorbar(d.gto_adherence_index, d.bb100_allin_adj, yerr=1.96 * d.bb100_se, fmt="o", color=ACCENT, ecolor=GRID, elinewidth=2, ms=8)
    for r in d.itertuples():
        ax.annotate(r.player, (r.gto_adherence_index, r.bb100_allin_adj), xytext=(6, 4), textcoords="offset points", fontsize=9, color=INK)
    ax.axhline(0, color=MUTED, lw=1)
    ax.set_xlabel("GTO adherence index (0 = least, 100 = most solver-like)")
    ax.set_ylabel("Win rate, bb/100 (all-in luck removed)")
    ax.set_title("Elite pros: no clear link between GTO adherence and profit (10k hands)", loc="left", fontsize=13, color=INK)
    fig.savefig(OUT / "adherence_vs_winrate.png")


def quintiles():
    q = pd.read_csv(ROOT / "report/livestream_quintiles.csv")
    labels = ["Most\nGTO-like", "2", "3", "4", "Least\nGTO-like"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    v = q.pooled_bb_per_hr
    axes[0].bar(labels, v, color=[ACCENT if x >= 0 else RED for x in v])
    for i, x in enumerate(v):
        axes[0].text(i, x + 0.12 if x >= 0 else x / 2, f"{x:+.1f}", ha="center", va="bottom" if x >= 0 else "center",
                     fontsize=10, color=INK if x >= 0 else "white", fontweight="normal" if x >= 0 else "bold")
    axes[0].axhline(0, color=MUTED, lw=1)
    axes[0].set_title("Win rate (BB/hour)", loc="left", fontsize=12)
    w = q.median_sd_bb_sqrt_hr
    axes[1].bar(labels, w, color=ACCENT)
    for i, x in enumerate(w):
        axes[1].text(i, x + 2, f"{x:.0f}", ha="center", va="bottom", fontsize=10)
    axes[1].set_title("Volatility (BB per √hour, lower = steadier)", loc="left", fontsize=12)
    fig.suptitle("619 livestream players, 95,500 hours (2011–2026), grouped by distance from GTO preflop play",
                 x=0.01, ha="left", fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(OUT / "livestream_quintiles.png")


def streets():
    import json
    f = json.load(open(ROOT / "results/findings.json"))["by_street"]
    names = ["flop", "turn", "river"]
    loss = [100 * f[n]["loss"] for n in names]
    mis = [100 * f[n]["mistakes"] for n in names]
    fig, ax = plt.subplots(figsize=(7, 3.6))
    x = range(3)
    ax.bar([i - 0.2 for i in x], loss, 0.4, color=ACCENT, label="EV lost (% of pot)")
    ax.bar([i + 0.2 for i in x], mis, 0.4, color=MUTED, label="Clear mistakes (% of decisions)")
    for i in x:
        ax.text(i - 0.2, loss[i] + 0.15, f"{loss[i]:.2f}%", ha="center", fontsize=9)
        ax.text(i + 0.2, mis[i] + 0.15, f"{mis[i]:.1f}%", ha="center", fontsize=9)
    ax.set_xticks(list(x), ["Flop", "Turn", "River"])
    ax.legend(frameon=False, fontsize=9)
    ax.set_title("Where pros drift from the solver", loc="left", fontsize=13, color=INK)
    fig.savefig(OUT / "by_street.png")


if __name__ == "__main__":
    ev_loss_by_player(); adherence_vs_winrate(); quintiles(); streets()
    print(sorted(p.name for p in OUT.glob("*.png")))
