"""Preflop strategy adherence + luck-adjusted results for every player in the Pluribus logs.

Writes results/pluribus_players.csv and results/pluribus_sessions.csv
"""
from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

import pandas as pd
from treys import Card, Evaluator

from build_spots import CLASSES, COMBOS, hand_class, neighbors

ROOT = Path(__file__).resolve().parents[1]
EV = Evaluator()
RNG = random.Random(7)
DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]

# Approximate published 6-max 100bb cash solver RFI frequencies (no rake / low rake),
# used only as a secondary reference next to Pluribus.
SOLVER_RFI = {"UTG": 0.175, "HJ": 0.215, "CO": 0.28, "BTN": 0.43, "SB": 0.42}


# ---------------------------------------------------------------- all-in EV
def equity_2(h1: str, h2: str, board: str, n_mc: int = 3000) -> float:
    c1 = [Card.new(h1[:2]), Card.new(h1[2:])]
    c2 = [Card.new(h2[:2]), Card.new(h2[2:])]
    known = [board[i:i + 2] for i in range(0, len(board), 2)]
    dead = set(known) | {h1[:2], h1[2:], h2[:2], h2[2:]}
    rest = [c for c in DECK if c not in dead]
    need = 5 - len(known)
    kb = [Card.new(c) for c in known]
    if need == 0:
        runs = [()]
    elif need <= 2:
        runs = [(a,) for a in rest] if need == 1 else [(rest[i], rest[j]) for i in range(len(rest)) for j in range(i + 1, len(rest))]
    else:
        runs = [tuple(RNG.sample(rest, need)) for _ in range(n_mc)]
    w = 0.0
    for r in runs:
        b = kb + [Card.new(x) for x in r]
        s1, s2 = EV.evaluate(c1, b), EV.evaluate(c2, b)
        w += 1.0 if s1 < s2 else (0.5 if s1 == s2 else 0.0)
    return w / len(runs)


def allin_adjusted_net(h: dict) -> list[float]:
    """Replace the realised result of a 2-way all-in before the river by its equity value."""
    net = list(h["net"])
    acts = h["actions"]
    folded = {a["p"] for a in acts if a["a"] == "f"}
    live = [p for p in range(1, h["n"] + 1) if p not in folded]
    if len(live) != 2 or not acts:
        return net
    last_street = acts[-1]["street"]
    if last_street >= 3:  # action finished on the river: nothing left to run out
        return net
    if not any(a["allin"] for a in acts):
        return net
    board_at = {0: 0, 1: 6, 2: 8, 3: 10}[last_street]
    if board_at >= 10:
        return net
    a, b = live
    ha, hb = h["holes"][a - 1], h["holes"][b - 1]
    if not ha or not hb:
        return net
    contrib = defaultdict(int)
    for x in acts:
        contrib[x["p"]] += x.get("amt", 0)
    blinds = {1: h["bb"] // 2, 2: h["bb"]}
    for p, v in blinds.items():
        contrib[p] += v
    matched = min(contrib[a], contrib[b])
    dead = sum(v for p, v in contrib.items() if p not in (a, b))
    pot = dead + 2 * matched
    eq = equity_2(ha, hb, h["board"][:board_at])
    net[a - 1] = eq * pot - matched
    net[b - 1] = (1 - eq) * pot - matched
    return net


# ---------------------------------------------------------------- preflop
def preflop_decisions(h: dict):
    """Yield (player_seat, situation, action) for every preflop decision."""
    level = 0
    limped = False
    opener = None
    for a in h["actions"]:
        if a["street"] != 0:
            break
        p = a["p"]
        pos = h["positions"][p - 1]
        if level == 0 and not limped:
            sit = ("RFI", pos)
        elif level == 0 and limped:
            sit = ("vsLimp", pos)
        elif level == 1:
            sit = ("vsOpen", pos)
        elif level == 2 and p == opener:
            sit = ("vs3bet", pos)
        else:
            sit = ("other", pos)
        yield p, sit, a["a"]
        if a["a"] == "r":
            level += 1
            if level == 1:
                opener = p
        elif a["a"] == "c" and level == 0:
            limped = True


def act_cat(a: str) -> str:
    return {"f": "fold", "x": "check", "c": "call", "r": "raise"}[a]


def build_reference(hands: list[dict], who: str):
    """Smoothed P(action | situation, hand class) from `who`'s own decisions."""
    cnt = defaultdict(lambda: defaultdict(Counter))  # sit -> class -> action counts
    for h in hands:
        for p, sit, a in preflop_decisions(h):
            if h["players"][p - 1] != who or sit[0] == "other":
                continue
            key = sit if sit[0] in ("RFI",) else (sit[0], "any")
            cnt[key][hand_class(h["holes"][p - 1])][act_cat(a)] += 1
    ref = {}
    for key, by_class in cnt.items():
        acts = sorted({x for c in by_class.values() for x in c})
        tot = Counter()
        for c in by_class.values():
            tot.update(c)
        n_tot = sum(tot.values())
        prior = {x: tot[x] / n_tot for x in acts}
        probs = {}
        for c in CLASSES:
            pool = Counter(by_class.get(c, Counter()))
            for nb in neighbors(c):  # borrow strength from adjacent hands at half weight
                for x, v in by_class.get(nb, Counter()).items():
                    pool[x] += 0.5 * v
            n = sum(pool.values())
            k = 2.0  # prior pseudo-count
            probs[c] = {x: (pool[x] + k * prior[x]) / (n + k) for x in acts}
        ref[key] = probs
    return ref


def main() -> None:
    hands = [json.loads(l) for l in open(ROOT / "data/processed/hands.jsonl")]
    hands = [h for h in hands if h["source"] == "pluribus"]
    ref = build_reference(hands, "Pluribus")

    rows = defaultdict(lambda: defaultdict(float))
    sess = defaultdict(lambda: defaultdict(float))
    for h in hands:
        bb = h["bb"]
        adj = allin_adjusted_net(h)
        vp, pr = set(), set()
        for p, sit, a in preflop_decisions(h):
            name = h["players"][p - 1]
            r = rows[name]
            kind, pos = sit
            if a in ("c", "r"):
                vp.add(p)
            if a == "r":
                pr.add(p)
            if kind == "RFI" and pos != "BB":
                r[f"rfi_opp_{pos}"] += 1
                r[f"rfi_{pos}"] += a == "r"
                r["limp"] += a == "c"
                r["rfi_opp"] += 1
            if kind == "vsOpen":
                r["vsopen_opp"] += 1
                r["threebet"] += a == "r"
                r["vsopen_fold"] += a == "f"
            if kind == "vs3bet":
                r["vs3_opp"] += 1
                r["fold_to_3bet"] += a == "f"
            if kind in ("RFI", "vsOpen", "vs3bet") and not (kind == "RFI" and pos == "BB"):
                key = sit if kind == "RFI" else (kind, "any")
                pr_ref = ref.get(key, {}).get(hand_class(h["holes"][p - 1]))
                if pr_ref:
                    r["agree_sum"] += pr_ref.get(act_cat(a), 0.0)
                    r["agree_n"] += 1
                    r["mistake_n"] += pr_ref.get(act_cat(a), 0.0) < 0.05
        for i, name in enumerate(h["players"]):
            r = rows[name]
            r["hands"] += 1
            r["vpip"] += (i + 1) in vp
            r["pfr"] += (i + 1) in pr
            r["net"] += h["net"][i] / bb
            r["net_adj"] += adj[i] / bb
            r["net_sq"] += (adj[i] / bb) ** 2
            s = sess[(name, h["session"])]
            s["hands"] += 1
            s["net"] += h["net"][i] / bb
            s["net_adj"] += adj[i] / bb

    out = []
    for name, r in rows.items():
        n = r["hands"]
        d = {
            "player": name,
            "hands": int(n),
            "vpip": r["vpip"] / n,
            "pfr": r["pfr"] / n,
            "threebet": r["threebet"] / max(r["vsopen_opp"], 1),
            "fold_to_3bet": r["fold_to_3bet"] / max(r["vs3_opp"], 1),
            "limp_rate": r["limp"] / max(r["rfi_opp"], 1),
            "bb100": 100 * r["net"] / n,
            "bb100_allin_adj": 100 * r["net_adj"] / n,
            "preflop_agreement": r["agree_sum"] / max(r["agree_n"], 1),
            "preflop_clear_mistake_rate": r["mistake_n"] / max(r["agree_n"], 1),
            "preflop_decisions_graded": int(r["agree_n"]),
        }
        var = r["net_sq"] / n - (r["net_adj"] / n) ** 2
        d["bb100_se"] = 100 * math.sqrt(var / n)
        for pos in ("UTG", "HJ", "CO", "BTN", "SB"):
            d[f"rfi_{pos}"] = r[f"rfi_{pos}"] / max(r[f"rfi_opp_{pos}"], 1)
        out.append(d)
    df = pd.DataFrame(out).sort_values("hands", ascending=False)
    plur = df[df.player == "Pluribus"].iloc[0]
    stats = ["vpip", "pfr", "threebet", "fold_to_3bet"] + [f"rfi_{p}" for p in ("UTG", "HJ", "CO", "BTN", "SB")]
    df["preflop_freq_dev_vs_pluribus_pp"] = df[stats].sub(plur[stats]).abs().mean(axis=1) * 100
    df["rfi_dev_vs_solver_pp"] = sum((df[f"rfi_{p}"] - v).abs() for p, v in SOLVER_RFI.items()) / len(SOLVER_RFI) * 100
    df.to_csv(ROOT / "results/pluribus_players.csv", index=False)

    srows = [{"player": k[0], "session": k[1], "hands": int(v["hands"]),
              "bb100": 100 * v["net"] / v["hands"], "bb100_allin_adj": 100 * v["net_adj"] / v["hands"]}
             for k, v in sess.items()]
    pd.DataFrame(srows).to_csv(ROOT / "results/pluribus_sessions.csv", index=False)
    pd.set_option("display.width", 220)
    print(df[["player", "hands", "vpip", "pfr", "threebet", "bb100", "bb100_allin_adj", "bb100_se",
              "preflop_agreement", "preflop_clear_mistake_rate", "preflop_freq_dev_vs_pluribus_pp", "rfi_dev_vs_solver_pp"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
