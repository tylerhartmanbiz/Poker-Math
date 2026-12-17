"""Build solver jobs for every heads-up flop in the Pluribus data.

Ranges are *empirical*: every hole card in the Pluribus logs is known, so for each
preflop line ("BTN opened", "BB called an open", "CO opened then called a 3-bet", ...)
we count which hand classes actually took that line across all 10k hands and turn
those counts into weighted ranges (with hierarchical smoothing for rare lines).

Output: data/processed/spots.jsonl  (one solver job per line, plus metadata)
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RANKS = "23456789TJQKA"
ALPHA = 60.0  # smoothing strength toward the parent (position-agnostic) line

# Simplified tree (memory-bounded on a 16 GB machine): one standard size per street,
# all-in raises, plus every size actually used in the hand being graded.
DEFAULT = {
    1: ("50%", "a"),
    2: ("66%", "a"),
    3: ("a", "a"),
}


def hand_class(cards: str) -> str:
    r1, s1, r2, s2 = cards[0], cards[1], cards[2], cards[3]
    if RANKS.index(r1) < RANKS.index(r2):
        r1, s1, r2, s2 = r2, s2, r1, s1
    if r1 == r2:
        return r1 + r2
    return r1 + r2 + ("s" if s1 == s2 else "o")


def all_classes() -> list[str]:
    out = []
    for i in range(12, -1, -1):
        for j in range(i, -1, -1):
            if i == j:
                out.append(RANKS[i] * 2)
            else:
                out.append(RANKS[i] + RANKS[j] + "s")
                out.append(RANKS[i] + RANKS[j] + "o")
    return out


CLASSES = all_classes()
COMBOS = {c: 6 if len(c) == 2 else (4 if c[2] == "s" else 12) for c in CLASSES}


def preflop_signatures(h: dict) -> dict[int, str]:
    """Per player: their own preflop action sequence tagged with the raise level faced."""
    sig: dict[int, list[str]] = defaultdict(list)
    level = 0
    for a in h["actions"]:
        if a["street"] != 0:
            break
        sig[a["p"]].append(f"{a['a']}{min(level, 3)}")
        if a["a"] == "r":
            level += 1
    return {p: "-".join(v) for p, v in sig.items()}


def build_range_model(hands: list[dict]):
    cnt: dict[tuple[str, str], Counter] = defaultdict(Counter)  # (pos, sig) -> class counts
    par: dict[str, Counter] = defaultdict(Counter)  # sig -> class counts (any pos)
    for h in hands:
        sigs = preflop_signatures(h)
        for p, s in sigs.items():
            if s.endswith("f0") or s.endswith("f1") or s.endswith("f2") or s.endswith("f3"):
                continue
            hole = h["holes"][p - 1]
            if not hole or "?" in hole:
                continue
            c = hand_class(hole)
            pos = h["positions"][p - 1]
            cnt[(pos, s)][c] += 1
            par[s][c] += 1
    return cnt, par


def neighbors(c: str) -> list[str]:
    """Hand classes one rank-step away with the same shape (pair/suited/offsuit)."""
    hi, lo = RANKS.index(c[0]), RANKS.index(c[1])
    out = []
    if len(c) == 2:
        for d in (-1, 1):
            if 0 <= hi + d < 13:
                out.append(RANKS[hi + d] * 2)
        return out
    for h2, l2 in ((hi + 1, lo), (hi - 1, lo), (hi, lo + 1), (hi, lo - 1)):
        if 0 <= l2 < h2 < 13:
            out.append(RANKS[h2] + RANKS[l2] + c[2])
    return out


def smooth(counts: Counter) -> dict[str, float]:
    """Kernel smoothing on per-combo frequency: 60% own class, 40% mean of neighbours."""
    dens = {c: counts[c] / COMBOS[c] for c in CLASSES}
    out = {}
    for c in CLASSES:
        nb = neighbors(c)
        m = sum(dens[x] for x in nb) / len(nb) if nb else dens[c]
        out[c] = (0.6 * dens[c] + 0.4 * m) * COMBOS[c]
    return out


def range_weights(cnt, par, pos: str, sig: str) -> dict[str, float]:
    own = smooth(cnt.get((pos, sig), Counter()))
    parent = smooth(par.get(sig, Counter()))
    n_own, n_par = sum(own.values()), sum(parent.values())
    w = {}
    for c in CLASSES:
        q = parent[c] / n_par if n_par else 1 / len(CLASSES)
        p = (own[c] + ALPHA * q) / (n_own + ALPHA)
        w[c] = p / COMBOS[c]
    m = max(w.values()) or 1.0
    return {c: v / m for c, v in w.items()}


def range_string(w: dict[str, float], force: list[str]) -> str:
    parts = []
    for c in CLASSES:
        v = w[c]
        if c in force:
            v = max(v, 0.05)
        if v < 0.04:
            continue
        parts.append(f"{c}:{min(v, 1.0):.3f}")
    return ",".join(parts)


def street_sizes(actual: dict, street: int) -> dict:
    out = {}
    for side in ("oop", "ip"):
        bet, raise_ = DEFAULT[street]
        extra_b = sorted(set(actual[(street, side, "b")]))
        extra_r = sorted(set(actual[(street, side, "r")]))
        if extra_b:
            bet = bet + ", " + ", ".join(f"{v}c" for v in extra_b)
        if extra_r:
            raise_ = raise_ + ", " + ", ".join(f"{v:.2f}x" for v in extra_r)
        out[side] = {"bet": bet, "raise": raise_}
    return out


def build_job(h: dict, cnt, par) -> dict | None:
    flop_acts = [a for a in h["actions"] if a["street"] >= 1]
    if not flop_acts or flop_acts[0]["n_active"] != 2:
        return None
    # players who saw the flop heads-up
    folded_pre = {a["p"] for a in h["actions"] if a["street"] == 0 and a["a"] == "f"}
    live = [p for p in range(1, h["n"] + 1) if p not in folded_pre]
    if len(live) != 2:
        return None
    oop, ip = sorted(live)  # lower seat index acts first postflop (SB, BB, UTG, ...)
    if any(a["allin"] for a in h["actions"] if a["street"] == 0):
        return None  # all-in preflop: no postflop decisions
    sigs = preflop_signatures(h)
    pos = h["positions"]
    holes = [h["holes"][oop - 1], h["holes"][ip - 1]]
    rw = [range_weights(cnt, par, pos[oop - 1], sigs[oop]), range_weights(cnt, par, pos[ip - 1], sigs[ip])]
    pot = flop_acts[0]["pot"]
    stack = _eff_stack(h, oop, ip)
    actual = defaultdict(list)
    line = []
    street = 1
    board = h["board"]
    last_to = 0
    for a in flop_acts:
        if a["street"] != street:
            street = a["street"]
            line.append({"t": "card", "c": board[6 + 2 * (street - 2): 8 + 2 * (street - 2)]})
            last_to = 0
        side = "oop" if a["p"] == oop else "ip"
        if a["a"] == "b":
            actual[(street, side, "b")].append(a["to"])
            last_to = a["to"]
        elif a["a"] == "r":
            if last_to > 0:
                actual[(street, side, "r")].append(round(a["to"] / last_to, 2))
            last_to = a["to"]
        line.append({"t": "act", "a": a["a"], "to": a.get("to", 0)})
    return {
        "id": f"{h['source']}/{h['hand_id']}",
        "oop_range": range_string(rw[0], [hand_class(holes[0])]),
        "ip_range": range_string(rw[1], [hand_class(holes[1])]),
        "flop": board[:6],
        "pot": pot,
        "stack": stack,
        "flop_sizes": street_sizes(actual, 1),
        "turn_sizes": street_sizes(actual, 2),
        "river_sizes": street_sizes(actual, 3),
        "line": line,
        "hands": holes,
        "meta": {
            "players": [h["players"][oop - 1], h["players"][ip - 1]],
            "positions": [pos[oop - 1], pos[ip - 1]],
            "sigs": [sigs[oop], sigs[ip]],
            "session": h["session"],
            "bb": h["bb"],
        },
    }


def _eff_stack(h: dict, oop: int, ip: int) -> int:
    pre = defaultdict(int)
    for a in h["actions"]:
        if a["street"] == 0 and a["a"] in ("c", "r"):
            pre[a["p"]] += a["amt"]
    posted = {1: h["bb"] // 2, 2: h["bb"]}  # SB, BB blinds (Pluribus: 50/100)
    rem = []
    for p in (oop, ip):
        rem.append(h["starting_stacks"][p - 1] - pre[p] - posted.get(p, 0))
    return min(rem)


def main() -> None:
    hands = [json.loads(l) for l in open(ROOT / "data/processed/hands.jsonl")]
    plur = [h for h in hands if h["source"] == "pluribus"]
    cnt, par = build_range_model(plur)
    out = ROOT / "data/processed/spots.jsonl"
    n = 0
    with out.open("w") as f:
        for h in plur:
            j = build_job(h, cnt, par)
            if j:
                f.write(json.dumps(j) + "\n")
                n += 1
    print("jobs", n)
    # save ranges for inspection
    rng = {f"{p}|{s}": sum(c.values()) for (p, s), c in cnt.items()}
    json.dump(dict(sorted(rng.items(), key=lambda x: -x[1])), open(ROOT / "data/processed/line_counts.json", "w"), indent=1)


if __name__ == "__main__":
    main()
