"""Export tidy CSVs for the report dashboard (report/*.csv)."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R, OUT = ROOT / "results", ROOT / "report"
OUT.mkdir(exist_ok=True)

sc = pd.read_csv(R / "pro_scorecard.csv")
sc["kind"] = sc.player.map(lambda p: "AI reference" if p == "Pluribus" else "Pro")
pro = sc[["player", "kind", "hands", "gto_adherence_index", "preflop_agreement", "ev_loss_pct_pot",
          "ev_loss_pct_pot_ci_lo", "ev_loss_pct_pot_ci_hi", "mistake_rate", "blunder_rate", "postflop_decisions",
          "postflop_cost_bb100", "bb100_allin_adj", "bb100_se", "result_volatility", "winning_session_pct",
          "decision_quality_sd", "vpip", "pfr"]].copy()
for c in ("preflop_agreement", "mistake_rate", "blunder_rate", "winning_session_pct", "vpip", "pfr"):
    pro[c] = (pro[c] * 100).round(1)
pro = pro.round(2).sort_values(["kind", "gto_adherence_index"], ascending=[False, False])
pro.to_csv(OUT / "pro_scorecard.csv", index=False)

q = pd.read_csv(R / "livestream_quintiles.csv")
q["pct_players_winning"] = (q.pct_players_winning * 100).round(1)
q["win_session_pct"] = (q.win_session_pct * 100).round(1)
q.round(2).to_csv(OUT / "livestream_quintiles.csv", index=False)

lp = pd.read_csv(R / "livestream_players.csv")
lp = lp[lp.hours >= 150].copy()
lp["win_session_pct"] = (lp.win_session_pct * 100).round(1)
lp = lp[["player", "main_show", "first", "last", "sessions", "hours", "vpip", "pfr", "gto_distance_pp",
         "bb_per_hr", "bb_per_hr_shrunk", "net_usd", "sd_bb_per_sqrt_hr", "win_session_pct", "style_sd_vpip"]]
lp.round(2).sort_values("gto_distance_pp").to_csv(OUT / "livestream_players.csv", index=False)

f = json.load(open(R / "findings.json"))
s = json.load(open(R / "livestream_summary.json"))
H = f["hypotheses_pros"]
rows = [
    {"metric": "graded_hands", "value": f["graded_hands"]},
    {"metric": "graded_decisions", "value": f["graded_decisions"]},
    {"metric": "pros_ev_loss_pct_pot", "value": round(f["pros_mean_ev_loss_pct_pot"], 2)},
    {"metric": "pluribus_ev_loss_pct_pot", "value": round(f["pluribus_reference"]["ev_loss_pct_pot"], 2)},
    {"metric": "pros_mistake_rate_pct", "value": round(100 * f["pros_mean_mistake_rate"], 1)},
    {"metric": "rho_adherence_vs_winrate", "value": H["adherence_vs_bb100_allin_adj"]["rho"]},
    {"metric": "p_adherence_vs_winrate", "value": H["adherence_vs_bb100_allin_adj"]["p"]},
    {"metric": "rho_adherence_vs_volatility", "value": H["adherence_vs_result_volatility"]["rho"]},
    {"metric": "p_adherence_vs_volatility", "value": H["adherence_vs_result_volatility"]["p"]},
    {"metric": "rho_proxy_validation", "value": H["proxy_validation_vpip_pfr_distance_vs_postflop_loss"]["rho"]},
    {"metric": "p_proxy_validation", "value": H["proxy_validation_vpip_pfr_distance_vs_postflop_loss"]["p"]},
    {"metric": "ls_players", "value": s["players"]},
    {"metric": "ls_hours", "value": round(s["hours"])},
    {"metric": "ls_sessions", "value": s["sessions"]},
    {"metric": "ls_hours_skill_equals_luck", "value": round(s["hours_for_skill_to_equal_luck"])},
    {"metric": "ls_skill_sd_bb_hr", "value": round(s["skill_spread_sd_bb_per_hr"], 1)},
    {"metric": "ls_luck_sd_bb_sqrt_hr", "value": round(s["luck_sd_bb_per_sqrt_hr"])},
    {"metric": "ls_bbhr_per_10pp", "value": round(s["wls_bb_per_hr_per_10pp_gto_distance"]["coef"], 2)},
    {"metric": "ls_bbhr_per_10pp_p", "value": float(f"{s['wls_bb_per_hr_per_10pp_gto_distance']['p']:.2g}")},
    {"metric": "ls_rho_distance_volatility_100h", "value": s["spearman_100h_plus"]["gto_distance_vs_result_volatility"]["rho"]},
    {"metric": "ls_rho_distance_stylesd_100h", "value": s["spearman_100h_plus"]["gto_distance_vs_style_sd_vpip"]["rho"]},
    {"metric": "ls_rho_distance_winrate_100h", "value": s["spearman_100h_plus"]["gto_distance_vs_bb_per_hr"]["rho"]},
    {"metric": "ls_rho_styleconsistency_winrate_100h", "value": s["spearman_100h_plus"]["style_consistency_vs_bb_per_hr_shrunk"]["rho"]},
    {"metric": "flop_loss_pct_pot", "value": round(100 * f["by_street"]["flop"]["loss"], 2)},
    {"metric": "turn_loss_pct_pot", "value": round(100 * f["by_street"]["turn"]["loss"], 2)},
    {"metric": "river_loss_pct_pot", "value": round(100 * f["by_street"]["river"]["loss"], 2)},
    {"metric": "flop_mistake_pct", "value": round(100 * f["by_street"]["flop"]["mistakes"], 1)},
    {"metric": "turn_river_mistake_pct", "value": round(100 * (f["by_street"]["turn"]["mistakes"] * f["by_street"]["turn"]["n"] + f["by_street"]["river"]["mistakes"] * f["by_street"]["river"]["n"]) / (f["by_street"]["turn"]["n"] + f["by_street"]["river"]["n"]), 1)},
]
pd.DataFrame(rows).to_csv(OUT / "headline.csv", index=False)
print("exported", [p.name for p in OUT.glob("*.csv")])
