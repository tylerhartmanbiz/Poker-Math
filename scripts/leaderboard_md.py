"""Writes LEADERBOARD.md, the readable form of results/leaderboard.csv (run scripts/leaderboard.py first).
   python3 scripts/leaderboard_md.py
"""
import csv, math, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MARK = {"solid": "", "early": " ·", "too few": " ··"}


def spearman(a, b):
    def ranks(v):
        r = [0.0] * len(v)
        for j, i in enumerate(sorted(range(len(v)), key=lambda i: v[i])):
            r[i] = j
        return r
    A, B, n = ranks(a), ranks(b), len(a)
    rho = 1 - 6 * sum((x - y) ** 2 for x, y in zip(A, B)) / (n * (n * n - 1))
    t = rho * math.sqrt((n - 2) / (1 - rho * rho))
    p = math.erfc(abs(t) / math.sqrt(2))          # normal approximation, fine for n > 50
    return rho, p


def money(x):
    return f"${float(x) / 1e6:.1f}M" if float(x) >= 1e6 else f"${float(x) / 1e3:.0f}K"


def pct(x):
    return f"{float(x):.0f}%" if x else ""


def main():
    rows = list(csv.DictReader(open(ROOT / "results/leaderboard.csv")))
    scored = [r for r in rows if r["gto_pct"]]
    solid = [r for r in scored if r["confidence"] == "solid"]
    count = {c: sum(r["confidence"] == c for r in scored) for c in ("solid", "early", "too few")}
    rho, p = spearman([float(r["gto_pct"]) for r in solid], [float(r["earnings"]) for r in solid])
    out = [
        "# The top 1,000 tournament earners vs GTO",
        "",
        "Every player who won the most in live tournaments from 2011 on, in order of those earnings, with how close their play "
        "came to the solver in the hands that could be read from tournament livestreams. "
        f"Updated {time.strftime('%B %-d, %Y')}. Method and limits: [README](README.md#4-the-top-1000-tournament-earners-vs-gto).",
        "",
        f"**{len(scored)} of the 1,000 have a score**: {count['solid']} solid (50+ graded decisions), "
        f"{count['early']} early (10-49, marked ·) and {count['too few']} with under 10 (marked ··, read these as anecdotes). "
        "The rest never sat at a featured table in a stream the reader could read.",
        "",
        "**GTO %**: the average score of their decisions. A decision scores 100% when it gives up at most 1% of the pot "
        "against the solver's best play, falling to 0% at 10% of the pot. **Range**: 95% interval from resampling their hands. "
        "**Flop / Turn / River / All-in**: the same score by street (All-in = short-stack preflop shoves and calls).",
        "",
        "| # | Player | Earnings 2011+ | GTO % | Range | Decisions | Hands | Flop | Turn | River | All-in |",
        "|--:|---|--:|--:|--:|--:|--:|--:|--:|--:|--:|",
    ]
    for r in rows:
        if r["gto_pct"]:
            out.append(f"| {r['rank']} | {r['name']}{MARK[r['confidence']]} | {money(r['earnings'])} | **{pct(r['gto_pct'])}** | "
                       f"{pct(r['low'])}-{pct(r['high'])} | {r['decisions']} | {r['hands']} | {pct(r['flop'])} | {pct(r['turn'])} | "
                       f"{pct(r['river'])} | {pct(r['preflop_allin'])} |")
        else:
            out.append(f"| {r['rank']} | {r['name']} | {money(r['earnings'])} | – | | | | | | | |")
    out += ["", f"Among the {len(solid)} solid players, GTO % and earnings rank together weakly "
                f"(Spearman ρ = {rho:.2f}, p ≈ {p:.2f}).", ""]
    (ROOT / "LEADERBOARD.md").write_text("\n".join(out))
    print(f"LEADERBOARD.md: {len(rows)} players, {len(scored)} scored; solid rho {rho:.2f} p {p:.3f}")


if __name__ == "__main__":
    main()
