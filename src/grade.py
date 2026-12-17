"""Turn raw solver output into per-decision grades and per-player GTO-adherence scores.

Inputs : results/solves*.jsonl (from scripts/run_solver.py)
Outputs: results/decisions.csv      one row per graded postflop decision
         results/postflop_players.csv
         results/postflop_player_sessions.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MAX_EXPL_PCT = 3.0  # drop solves that did not converge to within 3% of the pot
MISTAKE, BLUNDER = 0.05, 0.20  # EV loss thresholds as a share of the pot


def load_decisions() -> pd.DataFrame:
    rows = []
    for fp in sorted((ROOT / "results").glob("solves*.jsonl")):
        for line in fp.open():
            r = json.loads(line)
            if not r.get("ok"):
                continue
            m = r["meta"]
            bb = m.get("bb", 100)
            for k, d in enumerate(r["decisions"]):
                if not d["strategy"] or d["hand_weight"] <= 0:
                    continue
                ev = np.array(d["ev"], dtype=float)
                c = d["chosen"]
                loss = float(ev.max() - ev[c])
                rows.append({
                    "hand": r["id"],
                    "session": m["session"],
                    "player": m["players"][d["player"]],
                    "position": m["positions"][d["player"]],
                    "opponent": m["players"][1 - d["player"]],
                    "street": {1: "flop", 2: "turn", 3: "river"}[d["street"]],
                    "decision_idx": k,
                    "facing_bet": "f" in d["actions"],
                    "action": d["actions"][c],
                    "solver_freq": float(d["strategy"][c]),
                    "solver_best": d["actions"][int(np.argmax(ev))],
                    "solver_top_freq_action": d["actions"][int(np.argmax(d["strategy"]))],
                    "ev_loss_chips": loss,
                    "ev_loss_bb": loss / bb,
                    "pot_bb": d["pot"] / bb,
                    "ev_loss_pct_pot": loss / d["pot"],
                    "size_err": d["size_err"],
                    "expl_pct": r["exploitability_pct_pot"],
                })
    df = pd.DataFrame(rows)
    df = df[df.expl_pct <= MAX_EXPL_PCT]
    df["mistake"] = df.ev_loss_pct_pot > MISTAKE
    df["blunder"] = df.ev_loss_pct_pot > BLUNDER
    df["pure_deviation"] = df.solver_freq < 0.05  # took an action the solver (almost) never takes
    return df


def boot_ci(x: np.ndarray, groups: np.ndarray, n: int = 1000, seed: int = 0) -> tuple[float, float]:
    """Cluster bootstrap over hands for the mean."""
    rng = np.random.default_rng(seed)
    uniq, inv = np.unique(groups, return_inverse=True)
    sums = np.bincount(inv, weights=x)
    cnts = np.bincount(inv)
    stats = []
    for _ in range(n):
        s = rng.integers(0, len(uniq), len(uniq))
        stats.append(sums[s].sum() / cnts[s].sum())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def summarize(df: pd.DataFrame) -> pd.DataFrame:
    out = []
    for p, g in df.groupby("player"):
        lo, hi = boot_ci(g.ev_loss_pct_pot.values, g.hand.values)
        out.append({
            "player": p,
            "postflop_decisions": len(g),
            "hands_graded": g.hand.nunique(),
            "ev_loss_pct_pot": g.ev_loss_pct_pot.mean() * 100,
            "ev_loss_pct_pot_ci_lo": lo * 100,
            "ev_loss_pct_pot_ci_hi": hi * 100,
            "ev_loss_bb_per_decision": g.ev_loss_bb.mean(),
            "ev_loss_bb_per_hand": g.groupby("hand").ev_loss_bb.sum().mean(),
            "mean_solver_freq": g.solver_freq.mean(),
            "mistake_rate": g.mistake.mean(),
            "blunder_rate": g.blunder.mean(),
            "pure_deviation_rate": g.pure_deviation.mean(),
            "flop_loss": g[g.street == "flop"].ev_loss_pct_pot.mean() * 100,
            "turn_loss": g[g.street == "turn"].ev_loss_pct_pot.mean() * 100,
            "river_loss": g[g.street == "river"].ev_loss_pct_pot.mean() * 100,
            "facing_bet_loss": g[g.facing_bet].ev_loss_pct_pot.mean() * 100,
            "not_facing_bet_loss": g[~g.facing_bet].ev_loss_pct_pot.mean() * 100,
        })
    return pd.DataFrame(out).sort_values("ev_loss_pct_pot")


def main() -> None:
    df = load_decisions()
    df.to_csv(ROOT / "results/decisions.csv", index=False)
    s = summarize(df)
    s.to_csv(ROOT / "results/postflop_players.csv", index=False)
    ss = (df.groupby(["player", "session"])
            .agg(decisions=("ev_loss_pct_pot", "size"), ev_loss_pct_pot=("ev_loss_pct_pot", "mean"),
                 mistake_rate=("mistake", "mean"))
            .reset_index())
    ss["ev_loss_pct_pot"] *= 100
    ss.to_csv(ROOT / "results/postflop_player_sessions.csv", index=False)
    pd.set_option("display.width", 220)
    print(f"{len(df)} decisions from {df.hand.nunique()} hands")
    print(s.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
