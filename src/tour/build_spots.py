"""Verified broadcast hands -> heads-up postflop solver jobs (gto-grade) + preflop line table.

Ranges are empirical, like the Pluribus study: every player whose hole cards the broadcast showed
contributes their hand to the range of the preflop line they took, keyed by
(position group, line, stack-depth bucket) and smoothed toward coarser parents
(line+depth -> line -> any). Line = action + raise level faced (r0 open, c1 call an open, r1 3-bet, ...).

A job is built only when:
  * exactly two players reach the flop and neither is all-in preflop,
  * both players' hole cards were read consistently,
  * the flop passed exact chip accounting; turn/river are included only while each street passes,
  * both stacks at the flop are known.
Output: data/processed/tour_spots.jsonl
"""
from __future__ import annotations
import glob, itertools, json, sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.build_spots import hand_class, CLASSES, smooth, range_string  # noqa: E402

STREETS = ["preflop", "flop", "turn", "river"]
POST_ORDER = ["SB", "D/SB", "BB", "D/BB", "UTG", "UTG+1", "UTG+2", "UTG+3", "UTG+4", "EP", "MP", "MP+1", "LJ", "HJ", "CO", "D", "BTN"]
POS_GROUP = {"SB": "SB", "D/SB": "SB", "BB": "BB", "D/BB": "BB", "UTG": "EP", "UTG+1": "EP", "UTG+2": "EP", "UTG+3": "MP", "UTG+4": "MP", "EP": "EP",
             "MP": "MP", "MP+1": "MP", "LJ": "MP", "HJ": "LP", "CO": "LP", "D": "BTN", "BTN": "BTN"}
ALPHA = 40.0
MIN_TOTAL = 0  # weights below this are dropped by range_string's own threshold


def drop_repeats(H):
    """The same hand can be broadcast several times (re-streams, replays, a stream that starts over), and the copies are not
    always read alike. Same deal = two players with the same cards on the same flop, one of them with the same name (the other may be
    misread), or three named players with the same cards.
    Keeps the best-verified copy."""
    def holes(h):
        P = h["players"].values() if isinstance(h["players"], dict) else h["players"]
        return sorted(("".join(c for c in p["name"].upper() if c.isalnum()), *sorted(p["hole"])) for p in P if p.get("hole") and all(p["hole"]))

    def quality(h):
        return (sum(c.get("status") == "pass" for c in h["checks"].values()), len(holes(h)),
                sum(bool(c) and "?" not in c for c in h["board"] or []), len(h["actions"]))

    seen, keep = set(), []
    for h in sorted(H, key=quality, reverse=True):
        known, flop = holes(h), (h["board"] or [])[:3]
        keys = set(itertools.combinations(known, 3))
        if len(flop) == 3 and all(c and "?" not in c for c in flop):
            f = tuple(sorted(flop))
            keys |= {(f, tuple(sorted((x[1:], y[1:]))), z[0]) for x, y in itertools.combinations(known, 2) for z in (x, y)}
        if not keys & seen:
            keep.append(id(h))
        seen |= keys
    keep = set(keep)
    return [h for h in H if id(h) in keep]


def load_hands():
    H = []
    for f in sorted(glob.glob(str(ROOT / "data/processed/hands_v2/*.jsonl"))):
        H += [json.loads(l) for l in open(f)]
    H = drop_repeats(H)
    for h in H:                                 # an unread card ends the hand there, it is never guessed
        h["board"] = [c if c and "?" not in c else None for c in h["board"]]
    return H


def depth_bucket(bb_stack):
    if bb_stack is None:
        return "?"
    return "s" if bb_stack < 20 else ("m" if bb_stack < 40 else "d")


def preflop_lines(h):
    """Per player: line signature, e.g. r0 (open), c1 (call 1 raise), r1 (3-bet), c0 (limp/complete), x0 (BB check)."""
    level, sig = 0, {}
    for a in h["actions"]:
        if a["street"] != "preflop":
            continue
        k, act = a["p"], a["a"]
        if act in ("raise", "bet") or (act == "allin" and (a.get("to") or 0) > (h.get("bb") or 0)):
            sig[k] = f"r{level}"; level += 1
        elif act in ("call", "allin_call"):
            sig[k] = f"c{level}"
        elif act == "check":
            sig[k] = "x0"
        elif act == "fold":
            sig[k] = sig.get(k, "") + "f" if k in sig else f"f{level}"
    return sig


def stack_at_street_start(p, street, actions):
    """Chips behind at the start of `street`: a reading on that street before the player acts on it,
    else a reading corrected by the chips the player added after it."""
    adds = [(a["t"], a["street"], a.get("add") or 0) for a in actions if a["p"] == p["_k"]]
    si = STREETS.index(street)
    tl = p.get("stack_tl") or []
    for t, s, v in tl:
        if s == street:
            added = sum(x for tt, ss, x in adds if ss == street and tt <= t + 0.01)
            return v + added
    prev = [(t, s, v) for t, s, v in tl if STREETS.index(s) < si]
    if prev:
        t, s, v = prev[-1]
        later = sum(x for tt, ss, x in adds if STREETS.index(ss) < si and tt > t + 0.01)
        return v - later
    return None


def street_line(acts, oop, ip, went_on):
    """One heads-up street as legal betting: [(side, x|b|r|c|f, street total)], and whether the street is complete.

    The broadcast can show an action twice (no chips added the second time: dropped) or never show a check. A check is
    filled in only where nothing else is possible: the player in position acted first, or the next card came although
    no chips went in. Anything else that is not legal betting ends the line there."""
    side = {oop: "oop", ip: "ip"}
    put = {oop: 0, ip: 0}
    out, last, turn, closed = [], 0, oop, False
    for a in acts:
        p, act, to = a["p"], a["a"], a.get("to") or 0
        if p not in side:
            return out, False
        if act in ("bet", "raise", "allin", "call", "allin_call") and to <= put[p]:
            continue                            # the same action on screen again
        if act == "check" and (side[p], "x", 0) in out:
            continue
        if closed:
            return out, False
        if act == "check":
            m = "x" if last == 0 else None
        elif act == "fold":
            m = "f" if last > put[p] else None
        elif act in ("call", "allin_call") or (act == "allin" and last and to <= last):
            m = "c" if last > put[p] else None
        elif act in ("bet", "raise", "allin"):
            m = "b" if last == 0 else ("r" if to > last else None)
        else:
            m = None
        if m is None:
            return out, False
        if p != turn:
            if out or m not in "xb":
                return out, False
            out.append(("oop", "x", 0))
        out.append((side[p], m, to if m in "br" else 0))
        if m in "br":
            put[p] = last = to
        elif m == "c":
            put[p] = last
        turn = ip if p == oop else oop
        closed = m in "cf" or [x[1] for x in out] == ["x", "x"]
    if not closed and went_on:
        if any(x[1] != "x" for x in out):
            return out, False
        out += [("oop", "x", 0), ("ip", "x", 0)][len(out):]
        closed = True
    return out, closed


def build(H):
    # ---------- range model
    cnt = defaultdict(Counter)
    for h in H:
        bb = h.get("bb")
        sig = preflop_lines(h)
        for k, p in h["players"].items():
            if not p.get("hole") or p.get("conflict") or k not in sig or sig[k].endswith("f"):
                continue
            st = stack_at_street_start(dict(p, _k=k), "preflop", h["actions"])
            d = depth_bucket(st / bb if (st and bb) else None)
            g = POS_GROUP.get(p.get("pos"), "?")
            c = hand_class("".join(p["hole"]))
            for keyt in ((g, sig[k], d), (g, sig[k]), (sig[k],), ("any",)):
                cnt[keyt][c] += 1

    def weights(g, s, d):
        chain = [(g, s, d), (g, s), (s,), ("any",)]
        w = smooth(cnt[chain[-1]]) if cnt[chain[-1]] else {c: 1.0 for c in CLASSES}
        for keyt in reversed(chain[:-1]):
            c = cnt.get(keyt)
            if not c:
                continue
            n = sum(c.values())
            own = smooth(c)
            w = {cl: (n * own.get(cl, 0) + ALPHA * w.get(cl, 0)) / (n + ALPHA) for cl in CLASSES}
        m = max(w.values()) or 1
        return {cl: v / m for cl, v in w.items()}

    # ---------- jobs
    jobs, skipped = [], Counter()
    for h in H:
        chk = h["checks"]
        if chk.get("flop", {}).get("status") != "pass":
            skipped["flop_not_verified"] += 1; continue
        pre = [a for a in h["actions"] if a["street"] == "preflop"]
        folded = {a["p"] for a in h["actions"] if a["a"] == "fold" and a["street"] == "preflop"}
        allin_pre = {a["p"] for a in pre if a["a"] in ("allin", "allin_call")}
        flop_acts = [a for a in h["actions"] if a["street"] != "preflop"]
        live = [k for k in h["players"] if k not in folded]
        actors = {a["p"] for a in flop_acts}
        if len(actors) != 2 or not actors <= set(live) or allin_pre or len([k for k in live if k not in actors and h["players"][k].get("allin")]) > 0:
            skipped["not_heads_up"] += 1; continue
        a1, a2 = sorted(actors, key=lambda k: POST_ORDER.index(h["players"][k]["pos"]) if h["players"][k]["pos"] in POST_ORDER else 99)
        P1, P2 = h["players"][a1], h["players"][a2]
        if not (P1.get("hole") and P2.get("hole")) or P1.get("conflict") or P2.get("conflict"):
            skipped["holes_unknown"] += 1; continue
        if P1["pos"] not in POST_ORDER or P2["pos"] not in POST_ORDER:
            skipped["position_unknown"] += 1; continue
        if not h["cards_unique"] or not all(h["board"][:3]):
            skipped["board"] += 1; continue
        pot = h["pot_start"].get("flop")
        s1 = stack_at_street_start(dict(P1, _k=a1), "flop", h["actions"])
        s2 = stack_at_street_start(dict(P2, _k=a2), "flop", h["actions"])
        if not pot or not s1 or not s2:
            skipped["stack_or_pot_unknown"] += 1; continue
        eff = min(s1, s2)
        bb = h.get("bb")
        sig = preflop_lines(h)
        d = depth_bucket(eff / bb if bb else None)
        r1 = weights(POS_GROUP.get(P1["pos"], "?"), sig.get(a1, "c0"), d)
        r2 = weights(POS_GROUP.get(P2["pos"], "?"), sig.get(a2, "c0"), d)
        hole1, hole2 = "".join(P1["hole"]), "".join(P2["hole"])
        # line, truncated at the first street that did not verify or at the first action that cannot be right
        line, actual = [], defaultdict(list)
        for si, cur in enumerate(STREETS[1:], 1):
            if cur != "flop":
                card = h["board"][3] if cur == "turn" else h["board"][4]
                if chk.get(cur, {}).get("status") != "pass" or not card:
                    break
                line.append({"t": "card", "c": card})
            nxt = STREETS[si + 1] if si < 3 else None
            went_on = bool(nxt and h["board"][3 if nxt == "turn" else 4] and chk.get(nxt, {}).get("status") == "pass")
            acts, whole = street_line([a for a in flop_acts if a["street"] == cur], a1, a2, went_on)
            last_to = 0
            for side, m, to in acts:
                if m == "b":
                    actual[(si, side, "b")].append(to); last_to = to
                elif m == "r":
                    actual[(si, side, "r")].append(round(to / last_to, 2)); last_to = to
                line.append({"t": "act", "a": m, "to": to})
            if not whole or (acts and acts[-1][1] == "f"):
                break
            if not went_on:
                break
        while line and line[-1]["t"] == "card":
            line.pop()
        if not any(x["t"] == "act" for x in line):
            skipped["no_postflop_action"] += 1; continue

        def sizes(si):
            out = {}
            for side in ("oop", "ip"):
                # lean tree (same as the Pluribus study): one standard size + the sizes actually used + all-in
                base = {1: ["33%"], 2: ["66%"], 3: []}[si]
                bets = [f"{v}c" for v in actual.get((si, side, "b"), [])]
                rais = [f"{v}x" for v in actual.get((si, side, "r"), [])]
                out[side] = {"bet": ", ".join(base + bets + ["a"]), "raise": ", ".join(rais + ["a"])}
            return out
        jobs.append({
            "id": f"{h['hand_id']}",
            "oop_range": range_string(r1, [hand_class(hole1)]),
            "ip_range": range_string(r2, [hand_class(hole2)]),
            "flop": "".join(h["board"][:3]), "pot": int(pot), "stack": int(eff),
            "flop_sizes": sizes(1), "turn_sizes": sizes(2), "river_sizes": sizes(3),
            "line": line, "hands": [hole1, hole2],
            "meta": {"players": [a1, a2], "names": [P1["name"], P2["name"]], "positions": [P1["pos"], P2["pos"]],
                     "sigs": [sig.get(a1), sig.get(a2)], "video": h["video_id"], "event": h["event"],
                     "bb": bb, "eff_bb": round(eff / bb, 1) if bb else None, "t0": h["t0"]},
        })
    return jobs, skipped, cnt


if __name__ == "__main__":
    H = load_hands()
    jobs, skipped, cnt = build(H)
    out = ROOT / "data/processed/tour_spots.jsonl"
    with open(out, "w") as f:
        for j in jobs:
            f.write(json.dumps(j) + "\n")
    print(len(H), "hands ->", len(jobs), "heads-up postflop jobs;", dict(skipped))
