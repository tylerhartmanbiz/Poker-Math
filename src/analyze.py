"""Combine solver grades, preflop stats and results for the Pluribus pros; test the hypotheses.

Run after: parse_phh.py, pluribus_stats.py, run_solver.py, grade.py, livestream.py
Writes results/pro_scorecard.csv and results/findings.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results"


def spearman(a, b):
    r, p = stats.spearmanr(a, b, nan_policy="omit")
    return {"rho": round(float(r), 3), "p": float(f"{p:.3g}"), "n": int(np.isfinite(a).sum())}


def main() -> None:
    pre = pd.read_csv(R / "pluribus_players.csv")
    post = pd.read_csv(R / "postflop_players.csv")
    dec = pd.read_csv(R / "decisions.csv")
    sess = pd.read_csv(R / "pluribus_sessions.csv")
    psess = pd.read_csv(R / "postflop_player_sessions.csv")

    df = pre.merge(post, on="player", how="left")
    # solver-implied cost of postflop deviations, in bb per 100 hands dealt
    hands_with_dec = dec.groupby("player").hand.nunique()
    loss_total = dec.groupby("player").ev_loss_bb.sum()
    # graded hands are a random sample of heads-up flops (47.35% of all hands reach one), so
    # bb lost per graded hand * 47.35 = estimated postflop cost per 100 hands dealt
    df["postflop_cost_bb100"] = df.player.map(loss_total / hands_with_dec) * 100 * (4735 / 10000)

    # consistency (per session = one day/table of the experiment)
    s = sess[sess.hands >= 100].copy()
    s["z"] = s.bb100_allin_adj * np.sqrt(s.hands / 100)  # scale-free result swing
    df["result_volatility"] = df.player.map(s.groupby("player").z.std())
    df["winning_session_pct"] = df.player.map(s.groupby("player").bb100_allin_adj.apply(lambda x: (x > 0).mean()))
    ps = psess[psess.decisions >= 15]
    df["decision_quality_sd"] = df.player.map(ps.groupby("player").ev_loss_pct_pot.std())
    df["sessions"] = df.player.map(s.groupby("player").size())

    # GTO adherence index: mean z-score of (preflop agreement, -postflop EV loss, -mistake rate), scaled 0-100 over pros
    pros = df[df.player != "Pluribus"].copy()
    comp = pd.DataFrame({
        "a": (pros.preflop_agreement - pros.preflop_agreement.mean()) / pros.preflop_agreement.std(),
        "b": -(pros.ev_loss_pct_pot - pros.ev_loss_pct_pot.mean()) / pros.ev_loss_pct_pot.std(),
        "c": -(pros.mistake_rate - pros.mistake_rate.mean()) / pros.mistake_rate.std(),
    }).mean(axis=1)
    lo, hi = comp.min(), comp.max()
    df.loc[pros.index, "gto_adherence_index"] = 100 * (comp - lo) / (hi - lo)
    df["vpip_pfr_distance_6max"] = np.sqrt((100 * (df.vpip - df.loc[df.player == "Pluribus", "vpip"].iloc[0])) ** 2 +
                                            (100 * (df.pfr - df.loc[df.player == "Pluribus", "pfr"].iloc[0])) ** 2)
    df = df.sort_values("gto_adherence_index", ascending=False)
    df.to_csv(R / "pro_scorecard.csv", index=False)

    pros = df[df.player != "Pluribus"]
    big = pros[pros.hands >= 1300]
    f = {
        "graded_hands": int(dec.hand.nunique()),
        "graded_decisions": int(len(dec)),
        "pluribus_reference": df[df.player == "Pluribus"][["ev_loss_pct_pot", "mistake_rate", "preflop_agreement", "bb100", "bb100_allin_adj", "bb100_se"]].iloc[0].to_dict(),
        "pros_mean_ev_loss_pct_pot": float(np.average(pros.ev_loss_pct_pot, weights=pros.postflop_decisions)),
        "pros_mean_mistake_rate": float(np.average(pros.mistake_rate, weights=pros.postflop_decisions)),
        "hypotheses_pros": {
            "adherence_vs_bb100_allin_adj": spearman(big.gto_adherence_index, big.bb100_allin_adj),
            "postflop_loss_vs_bb100_allin_adj": spearman(big.ev_loss_pct_pot, big.bb100_allin_adj),
            "adherence_vs_result_volatility": spearman(big.gto_adherence_index, big.result_volatility),
            "adherence_vs_decision_quality_sd": spearman(big.gto_adherence_index, big.decision_quality_sd),
            "proxy_validation_vpip_pfr_distance_vs_postflop_loss": spearman(big.vpip_pfr_distance_6max, big.ev_loss_pct_pot),
        },
        "by_street": dec.groupby("street").agg(loss=("ev_loss_pct_pot", "mean"), mistakes=("mistake", "mean"), n=("hand", "size")).round(4).to_dict(orient="index"),
        "facing_bet_vs_not": dec.groupby("facing_bet").agg(loss=("ev_loss_pct_pot", "mean"), mistakes=("mistake", "mean")).round(4).to_dict(orient="index"),
        "biggest_leak_types": (dec[dec.player != "Pluribus"].assign(kind=lambda d: d.action.str[0] + "_instead_of_" + d.solver_best.str[0])
                               .query("ev_loss_pct_pot > 0.05").kind.value_counts().head(8).to_dict()),
    }
    json.dump(f, open(R / "findings.json", "w"), indent=1, default=float)
    pd.set_option("display.width", 250)
    print(df[["player", "hands", "gto_adherence_index", "preflop_agreement", "ev_loss_pct_pot", "mistake_rate", "postflop_decisions",
              "bb100_allin_adj", "bb100_se", "result_volatility", "decision_quality_sd", "vpip_pfr_distance_6max"]].round(3).to_string(index=False))
    print(json.dumps(f["hypotheses_pros"], indent=1))


if __name__ == "__main__":
    main()
