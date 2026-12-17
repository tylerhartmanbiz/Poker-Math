"""Livestream cash-game analysis (2011+): does solver-like preflop play go with winning and consistency?

Data: data/raw/hrp/sessions.csv (per player per episode: VPIP, PFR, hours, net, BB/hr)
Units (verified by the scraper): netWinnings in cents; weight = BB*hours normaliser, so
BB/hr = sum(net)/sum(weight)/100 for aggregates.

The preflop "solver-likeness" proxy: distance of a player's VPIP/PFR from a solver baseline
for full-ring, big-blind-ante 100bb+ cash (VPIP ~25%, PFR ~20%). It is only a proxy; it is
validated against true solver grades on the Pluribus pros in analyze.py.

Writes results/livestream_players.csv and results/livestream_summary.json
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
BASE_VPIP, BASE_PFR = 25.0, 20.0
HANDS_PER_HOUR = 25.0  # typical live-stream pace, for sampling-noise correction
MIN_HOURS, MIN_SESSIONS = 25, 8


def wvar(x, w):
    m = np.average(x, weights=w)
    return float(np.average((x - m) ** 2, weights=w)), float(m)


def main() -> None:
    s = pd.read_csv(ROOT / "data/raw/hrp/sessions.csv", parse_dates=["date"])
    s = s[(s.date >= "2011-01-01") & (s.hours > 0) & (s.weight > 0)].copy()
    s["bb_hr"] = s.netWinnings / s.weight / 100
    s["bb_won"] = s.bb_hr * s.hours
    rows = []
    for (pid, name), g in s.groupby(["player_id", "player_name"]):
        if g.hours.sum() < MIN_HOURS or len(g) < MIN_SESSIONS:
            continue
        h = g.hours.values
        wr = g.netWinnings.sum() / g.weight.sum() / 100
        sd_hr = np.sqrt(((g.bb_won - wr * g.hours) ** 2).sum() / h.sum())  # BB per sqrt(hour)
        gv = g.dropna(subset=["vpip"])
        gp = g.dropna(subset=["pfr"])
        if len(gv) < 3 or gv.hours.sum() <= 0:
            continue
        vpip_var, vpip = wvar(gv.vpip.values, gv.hours.values)
        pfr_var, pfr = wvar(gp.pfr.values, gp.hours.values) if len(gp) > 2 else (np.nan, np.nan)
        # remove binomial sampling noise from session-to-session style variance
        noise_v = np.average((vpip * (100 - vpip)) / (HANDS_PER_HOUR * gv.hours.values), weights=gv.hours.values)
        noise_p = np.average((pfr * (100 - pfr)) / (HANDS_PER_HOUR * gp.hours.values), weights=gp.hours.values) if len(gp) > 2 else np.nan
        rows.append({
            "player_id": pid, "player": name,
            "sessions": len(g), "hours": h.sum(),
            "first": g.date.min().date(), "last": g.date.max().date(),
            "main_show": g.groupby("locationName").hours.sum().idxmax(),
            "net_usd": g.netWinnings.sum() / 100,
            "bb_per_hr": wr,
            "bb_per_hr_se": sd_hr / np.sqrt(h.sum()),
            "sd_bb_per_sqrt_hr": sd_hr,
            "win_session_pct": (g.netWinnings > 0).mean(),
            "vpip": vpip, "pfr": pfr,
            "style_sd_vpip": np.sqrt(max(vpip_var - noise_v, 0)),
            "style_sd_pfr": np.sqrt(max(pfr_var - noise_p, 0)) if not np.isnan(pfr_var) else np.nan,
        })
    df = pd.DataFrame(rows)
    df["gto_distance_pp"] = np.sqrt((df.vpip - BASE_VPIP) ** 2 + (df.pfr - BASE_PFR) ** 2)
    df["aggression_ratio"] = df.pfr / df.vpip
    # empirical-Bayes shrinkage of win rates toward the population mean (precision-weighted)
    # Skill vs luck, estimated from split halves (alternate sessions) of players with >= 100 h:
    #   true-skill variance tau2 = cov(half A win rate, half B win rate)
    #   per-hour noise sigma2    = E[(A - B)^2 / (1/hA + 1/hB)]
    ss = s.sort_values("date").copy()
    ss["half"] = ss.groupby("player_id").cumcount() % 2
    hh = ss.groupby(["player_id", "half"]).agg(net=("netWinnings", "sum"), w=("weight", "sum"), h=("hours", "sum"))
    hh["wr"] = hh.net / hh.w / 100
    u = hh.unstack("half").dropna()
    u = u[(u[("h", 0)] >= 50) & (u[("h", 1)] >= 50)]
    a_, b_ = u[("wr", 0)], u[("wr", 1)]
    tau2 = max(float(np.cov(a_, b_)[0, 1]), 1e-6)
    sigma2 = float(((a_ - b_) ** 2 / (1 / u[("h", 0)] + 1 / u[("h", 1)])).mean())
    split_half_r = float(stats.spearmanr(a_, b_)[0])
    df["bb_per_hr_se"] = np.sqrt(sigma2 / df.hours)
    w = 1 / df.bb_per_hr_se ** 2
    prior_m = float(np.average(df.bb_per_hr, weights=df.hours))
    k = tau2 / (tau2 + df.bb_per_hr_se ** 2)
    df["bb_per_hr_shrunk"] = prior_m + k * (df.bb_per_hr - prior_m)
    df["style_consistency"] = -(df.style_sd_vpip.fillna(df.style_sd_vpip.median()) + df.style_sd_pfr.fillna(df.style_sd_pfr.median())) / 2
    df = df.sort_values("hours", ascending=False)
    df.to_csv(ROOT / "results/livestream_players.csv", index=False)

    d = df.dropna(subset=["pfr"])
    def sp(a, b, sub=d):
        r, p = stats.spearmanr(sub[a], sub[b])
        return {"rho": round(float(r), 3), "p": float(f"{p:.3g}"), "n": int(len(sub))}
    big = d[d.hours >= 100]
    import statsmodels.api as sm  # precision-weighted regression of win rate on GTO distance
    X = sm.add_constant(d[["gto_distance_pp"]])
    wls = sm.WLS(d.bb_per_hr, X, weights=1 / d.bb_per_hr_se ** 2).fit()
    summary = {
        "skill_spread_sd_bb_per_hr": float(np.sqrt(tau2)),
        "luck_sd_bb_per_sqrt_hr": float(np.sqrt(sigma2)),
        "hours_for_skill_to_equal_luck": float(sigma2 / tau2),
        "split_half_winrate_spearman_50h_halves": split_half_r,
        "split_half_n": int(len(u)),
        "population_mean_bb_per_hr": float(prior_m),
        "wls_bb_per_hr_per_10pp_gto_distance": {"coef": float(wls.params.iloc[1] * 10), "se": float(wls.bse.iloc[1] * 10), "p": float(wls.pvalues.iloc[1])},
        "players": int(len(df)), "sessions": int(df.sessions.sum()), "hours": float(df.hours.sum()),
        "date_range": [str(s.date.min().date()), str(s.date.max().date())],
        "spearman_all": {
            "gto_distance_vs_bb_per_hr": sp("gto_distance_pp", "bb_per_hr"),
            "gto_distance_vs_win_session_pct": sp("gto_distance_pp", "win_session_pct"),
            "gto_distance_vs_result_volatility": sp("gto_distance_pp", "sd_bb_per_sqrt_hr"),
            "gto_distance_vs_style_sd_vpip": sp("gto_distance_pp", "style_sd_vpip"),
            "vpip_vs_bb_per_hr_shrunk": sp("vpip", "bb_per_hr_shrunk"),
            "aggression_ratio_vs_bb_per_hr_shrunk": sp("aggression_ratio", "bb_per_hr_shrunk"),
            "style_consistency_vs_bb_per_hr_shrunk": sp("style_consistency", "bb_per_hr_shrunk"),
        },
        "spearman_100h_plus": {
            "gto_distance_vs_bb_per_hr": sp("gto_distance_pp", "bb_per_hr", big),
            "gto_distance_vs_result_volatility": sp("gto_distance_pp", "sd_bb_per_sqrt_hr", big),
            "gto_distance_vs_style_sd_vpip": sp("gto_distance_pp", "style_sd_vpip", big),
            "style_consistency_vs_bb_per_hr_shrunk": sp("style_consistency", "bb_per_hr_shrunk", big),
        },
    }
    # quintiles of GTO distance
    d = d.copy()
    d["gto_quintile"] = pd.qcut(d.gto_distance_pp, 5, labels=["Q1 most GTO-like", "Q2", "Q3", "Q4", "Q5 least"])
    q = d.groupby("gto_quintile", observed=True).apply(lambda g: pd.Series({
        "players": len(g), "mean_vpip": g.vpip.mean(), "mean_pfr": g.pfr.mean(),
        "pooled_bb_per_hr": np.average(g.bb_per_hr, weights=g.hours),
        "pct_players_winning": (g.bb_per_hr > 0).mean(),
        "median_sd_bb_sqrt_hr": g.sd_bb_per_sqrt_hr.median(),
        "median_style_sd_vpip": g.style_sd_vpip.median(),
        "win_session_pct": g.win_session_pct.mean(),
    }), include_groups=False)
    q.to_csv(ROOT / "results/livestream_quintiles.csv")
    summary["quintiles"] = json.loads(q.round(3).to_json(orient="index"))
    json.dump(summary, open(ROOT / "results/livestream_summary.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 200)
    print(json.dumps(summary["spearman_all"], indent=0)); print(json.dumps(summary["spearman_100h_plus"], indent=0))
    print(q.round(2).to_string())
    print(df.head(25)[["player", "hours", "sessions", "vpip", "pfr", "gto_distance_pp", "bb_per_hr", "bb_per_hr_shrunk", "sd_bb_per_sqrt_hr", "style_sd_vpip"]].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
