"""Parse PHH (Poker Hand History) no-limit hold'em files into structured hands + decisions.

Output: data/processed/hands.jsonl  (one JSON object per hand)

Each hand records seats, positions, hole cards, board, the full action log with
pot/stack context at every decision, and each player's net result.
Only no-limit hold'em ('NT') hands are kept.
"""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
POS6 = {1: "SB", 2: "BB", 3: "UTG", 4: "HJ", 5: "CO", 6: "BTN"}


def positions(n: int) -> dict[int, str]:
    if n == 6:
        return POS6
    if n == 2:
        return {1: "SB", 2: "BB"}  # PHH heads-up: p1 = SB/BTN in many sources
    names = ["SB", "BB"] + [f"EP{i}" for i in range(1, n - 3)] + ["CO", "BTN"]
    return {i + 1: names[i] for i in range(n)}


def load_phh(path: Path) -> dict:
    d = {}
    for line in path.read_text().splitlines():
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        try:
            d[k] = ast.literal_eval(v.replace("true", "True").replace("false", "False"))
        except Exception:
            d[k] = v
    return d


def parse_hand(d: dict, source: str, session: str, hand_id: str) -> dict | None:
    if d.get("variant") != "NT":
        return None
    n = len(d["players"])
    pos = positions(n)
    blinds = d["blinds_or_straddles"]
    antes = d.get("antes") or [0] * n
    stacks = list(d["starting_stacks"])
    bb = max(blinds)
    holes: dict[int, str] = {}
    board = ""
    street = 0  # 0 pre, 1 flop, 2 turn, 3 river
    contrib = [0] * n  # this street
    total = [0] * n  # whole hand
    for i in range(n):
        a = antes[i]
        stacks[i] -= a
        total[i] += a
    pot_dead = sum(antes)
    for i in range(n):
        b = blinds[i]
        stacks[i] -= b
        contrib[i] = b
        total[i] += b
    folded = [False] * n
    allin = [False] * n
    actions = []
    for raw in d["actions"]:
        parts = raw.split()
        if parts[0] == "d":
            if parts[1] == "dh":
                holes[int(parts[2][1:])] = parts[3] if len(parts) > 3 else "????"
            elif parts[1] == "db":
                board += parts[2]
                street += 1
                contrib = [0] * n
            continue
        p = int(parts[0][1:])
        i = p - 1
        act = parts[1]
        if act == "sm":
            continue
        to_call = max(contrib) - contrib[i]
        pot = sum(total)
        rec = {
            "p": p,
            "street": street,
            "pot": pot,  # pot before acting (all money committed so far)
            "to_call": min(to_call, stacks[i]),
            "stack": stacks[i],
            "contrib": contrib[i],
            "max_contrib": max(contrib),
            "n_active": sum(1 for j in range(n) if not folded[j]),
            "board": board,
        }
        if act == "f":
            folded[i] = True
            rec["a"] = "f"
        elif act == "cc":
            amt = min(to_call, stacks[i])
            stacks[i] -= amt
            contrib[i] += amt
            total[i] += amt
            rec["a"] = "x" if amt == 0 else "c"
            rec["amt"] = amt
        elif act == "cbr":
            to = int(float(parts[2]))
            amt = to - contrib[i]
            stacks[i] -= amt
            contrib[i] = to
            total[i] += amt
            rec["a"] = "b" if rec["max_contrib"] == 0 or (street == 0 and False) else "r"
            if street > 0 and rec["max_contrib"] == 0:
                rec["a"] = "b"
            rec["to"] = to
            rec["amt"] = amt
        else:
            continue
        if stacks[i] == 0:
            allin[i] = True
        rec["allin"] = allin[i]
        actions.append(rec)
    fin = d.get("finishing_stacks")
    net = [fin[i] - d["starting_stacks"][i] for i in range(n)] if fin else None
    return {
        "source": source,
        "session": session,
        "hand_id": hand_id,
        "event": d.get("event"),
        "year": d.get("year"),
        "n": n,
        "bb": bb,
        "players": d["players"],
        "positions": [pos[i + 1] for i in range(n)],
        "starting_stacks": d["starting_stacks"],
        "holes": [holes.get(i + 1) for i in range(n)],
        "board": board,
        "actions": actions,
        "net": net,
        "pot_dead": pot_dead,
    }


def main() -> None:
    out = ROOT / "data/processed/hands.jsonl"
    out.parent.mkdir(parents=True, exist_ok=True)
    cnt = 0
    with out.open("w") as f:
        for src in ["pluribus", "wsop"]:
            base = ROOT / "data/raw" / src
            for path in sorted(base.rglob("*.phh")):
                rel = path.relative_to(base)
                session = str(rel.parent)
                d = load_phh(path)
                h = parse_hand(d, src, session, str(rel.with_suffix("")))
                if h:
                    if src == "pluribus":
                        h["year"] = 2019
                    f.write(json.dumps(h) + "\n")
                    cnt += 1
    print(f"wrote {cnt} hands -> {out}", file=sys.stderr)


if __name__ == "__main__":
    main()
