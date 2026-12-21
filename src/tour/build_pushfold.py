"""Preflop all-in decisions with short stacks, in the form the push/fold Nash grader takes.

Graded: (1) everyone folded to the player and they moved all-in or folded; (2) one player moved all-in first in, and the
next decision is call or fold. Only when the stacks in play are at most MAX_BB big blinds, where all-in or fold is the
normal game; deeper, a small raise may be better and this model cannot say. Players who folded before the first decision
modelled are left out: with one ante paid by the big blind they change nothing. Everyone behind an all-in player stays in,
even after folding, because that player had to get through them. A hand is used only if its preflop pot check passed, the blinds and
ante add up to 2.5 big blinds, and the stack of every player still to act was on screen. Chip value only, no payouts.
"""
import collections, json
from pathlib import Path

from src.tour.build_spots import load_hands

ROOT = Path(__file__).resolve().parents[2]
MAX_BB = 15.0
LATE = {"HJ": ["CO", "D", "SB", "BB"], "CO": ["D", "SB", "BB"], "D": ["SB", "BB"], "SB": ["BB"], "D/SB": ["BB"], "BB": []}
ORDER = ["UTG", "UTG+1", "UTG+2", "UTG+3", "LJ", "MP", "HJ", "CO", "D", "SB", "BB"]
ALIN = ("allin", "allin_call")


def pos(p):
    return {"BTN": "D", "BU": "D", "DEALER": "D"}.get(p, p)


def behind(h, near, p):
    """Positions that act after p, or None when the size of the table is not certain."""
    if p in LATE:
        return LATE[p]
    here = {pos(x["pos"]) for x in h["players"].values()}
    if p not in ORDER or not {"D", "SB", "BB"} <= here or here != near:
        return None
    return [q for q in ORDER[ORDER.index(p) + 1:] if q in here]


def spots(h, near):
    why = collections.Counter()
    if h["checks"].get("preflop", {}).get("status") != "pass":
        return [], {"preflop pot not verified": 1}
    bb, start = h.get("bb"), h["pot_start"].get("preflop")
    if not bb or not start or abs(start / bb - 2.5) > 0.11:
        return [], {"blinds or ante unclear": 1}
    P = h["players"]
    at = {}
    for n, x in P.items():
        if pos(x["pos"]) in at:
            return [], {"two players in one seat": 1}
        at[pos(x["pos"])] = n
    stack = lambda n: (P[n]["stack_by_street"].get("preflop") or 0) / bb
    out, jam, acted = [], None, set()
    for a in [a for a in h["actions"] if a["street"] == "preflop"]:
        n, act = a["p"], a["a"]
        if n not in P or n in acted or act not in ("fold", "call") + ALIN:
            break                                   # a small raise or a limp: not an all-in-or-fold hand
        p = pos(P[n]["pos"])
        if jam is None and act == "call":
            break
        rest = behind(h, near, pos(P[jam]["pos"]) if jam else p)
        hole = P[n].get("hole")
        if rest is None:
            why["table size unclear"] += 1
        else:
            seats = [pos(P[jam]["pos"]) if jam else p] + rest
            if hole and p in seats and all(s in at and stack(at[s]) > 0 for s in seats):
                S = [stack(at[s]) for s in seats]
                if jam:
                    S[0] = jam_to
                me = seats.index(p)
                if not jam and act in ALIN:
                    S[0] = max(S[0], (a.get("to") or 0) / bb)
                eff = min(S[0], S[me] if jam else max(S[1:]))
                if eff <= MAX_BB and (act == "fold" or jam or act in ALIN) and 2 <= len(S) <= 9:
                    out.append(dict(id=f"{h['hand_id']}:{n}", hand=h["hand_id"], video=h["video_id"], name=n, n=len(S), stacks=[round(x, 2) for x in S],
                                    sb=0.5, bb=1.0, ante=1.0, ante_mode="bb", hero=me, facing={"jammer": 0} if jam else None,
                                    hero_hand="".join(hole), action="fold" if act == "fold" else "call" if jam else "jam"))
                else:
                    why["too deep"] += 1
            else:
                why["a stack or the cards not on screen"] += 1
        acted.add(n)
        if act in ALIN and jam is None:
            jam, jam_to = n, (a.get("to") or 0) / bb
            if not jam_to:
                break
        elif act != "fold":
            break                                   # a second player is in: no longer a simple decision
    return out, why


def build():
    who = json.load(open(ROOT / "data/processed/player_match.json"))
    out, why = [], collections.Counter()
    by_video = collections.defaultdict(list)
    for h in load_hands():                          # each hand once, also when two channels showed the same event
        by_video[h["video_id"]].append(h)
    for H in by_video.values():
        for i, h in enumerate(H):
            near = set().union(*({pos(x["pos"]) for x in g["players"].values()} for g in H[max(0, i - 2):i + 3]))
            s, w = spots(h, near); why.update(w)
            for x in s:
                x["who"] = who.get(x["video"], {}).get(x["name"])
                out.append(x)
    return out, why


if __name__ == "__main__":
    S, w = build()
    T = [s for s in S if s["who"] and s["who"]["rank"] <= 1000]
    print(len(S), "decisions,", len(T), "by top-1,000 players;", dict(w))
    print(collections.Counter((s["action"], bool(s["facing"])) for s in T), "players at the table", collections.Counter(s["n"] for s in T))
    for s in T[:8]:
        print(s["id"], s["stacks"], s["hero"], s["facing"], s["hero_hand"], s["action"])
