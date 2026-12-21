"""Ranked by earnings: how close each of the top 1,000 players is to the solver, from every decision graded so far.

Score of one decision: 100% when the action costs at most 1% of the pot against the solver's best action (the solver's own
error is about 0.5%), falling in a straight line to 0% at 10% of the pot. Several actions of equal value all count as right.
A player's GTO % is the mean over their decisions; the 95% interval resamples whole hands.
Writes results/leaderboard.csv and prints the list.   python3 scripts/leaderboard.py [--all]
"""
import collections, csv, glob, json, random, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FREE, ZERO = 0.01, 0.10                          # share of the pot
MIN_DECISIONS, SOLID = 10, 50


def score(loss):
    return max(0.0, min(1.0, (ZERO - loss) / (ZERO - FREE)))


def decisions():
    """player id -> hand id -> [(score, loss / pot, street)]"""
    D = collections.defaultdict(lambda: collections.defaultdict(list))
    seen = set()
    current = {json.loads(l)["id"] for l in open(ROOT / "data/processed/tour_spots.jsonl")}     # each hand once, with valid betting
    for f in sorted(glob.glob(str(ROOT / "results/tour_graded*.jsonl"))):
        for l in open(f):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            if not r.get("ok") or r["id"] in seen or r["id"] not in current or r["exploitability_pct_pot"] > 1.6:
                continue
            seen.add(r["id"])
            for d in r["decisions"]:
                w = r["meta"]["who"][d["player"]]
                if w and d["ev"]:
                    loss = max(0.0, max(d["ev"]) - d["ev"][d["chosen"]]) / d["pot"]
                    D[w["id"]][r["id"]].append((score(loss), loss, d["street"]))
    try:
        pre = [json.loads(l) for l in open(ROOT / "results/tour_pushfold.jsonl")]
    except OSError:
        pre = []
    for r in pre:                                # short-stacked preflop all-in or fold, from the push/fold equilibrium
        if r.get("ok") and r["solver_gap_bb"] < 0.02:
            loss = r["ev_loss_pct_pot"] / 100
            D[r["who"]["id"]][r["hand"]].append((score(loss), loss, 0))
    return D, len(seen)


def interval(hands, n=1000):
    rnd, H = random.Random(1), [(sum(x[0] for x in h), len(h)) for h in hands]
    m = []
    for _ in range(n):
        s = rnd.choices(H, k=len(H))
        m.append(sum(a for a, _ in s) / sum(b for _, b in s))
    m.sort()
    return m[int(.025 * n)], m[int(.975 * n)]


def main():
    top = [r for r in csv.DictReader(open(ROOT / "data/raw/cardplayer/top_earners.csv")) if int(r["rank_2011plus"]) <= 1000]
    D, n_hands = decisions()
    rows = []
    for r in sorted(top, key=lambda r: int(r["rank_2011plus"])):
        H = list(D.get(r["cardplayer_id"], {}).values()); x = [d for h in H for d in h]
        row = dict(rank=int(r["rank_2011plus"]), name=r["name"], earnings=round(float(r["earnings_2011plus"])), hands=len(H), decisions=len(x),
                   gto_pct="", low="", high="", avg_loss_pct_pot="", preflop_allin="", flop="", turn="", river="", confidence="no graded hands yet")
        if x:
            lo, hi = interval(H)
            row.update(gto_pct=round(100 * sum(d[0] for d in x) / len(x), 1), low=round(100 * lo, 1), high=round(100 * hi, 1),
                       avg_loss_pct_pot=round(100 * sum(d[1] for d in x) / len(x), 2),
                       confidence="solid" if len(x) >= SOLID else "early" if len(x) >= MIN_DECISIONS else "too few")
            for s, nm in ((0, "preflop_allin"), (1, "flop"), (2, "turn"), (3, "river")):
                y = [d[0] for d in x if d[2] == s]
                row[nm] = round(100 * sum(y) / len(y), 1) if y else ""
        rows.append(row)
    with open(ROOT / "results/leaderboard.csv", "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    c = collections.Counter(r["confidence"] for r in rows)
    print(f"{n_hands} solved hands;", dict(c))
    for r in rows:
        if r["decisions"] >= (1 if "--all" in sys.argv else MIN_DECISIONS):
            print(f"{r['rank']:>4}. {r['name']}: {r['gto_pct']:.0f}%   ({r['low']:.0f}-{r['high']:.0f}%, {r['decisions']} decisions, {r['confidence']})")


if __name__ == "__main__":
    main()
