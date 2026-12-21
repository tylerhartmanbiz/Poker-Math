"""Who is "MATEOS" on screen? Surname + festival -> a player of the top-earners list, confirmed by that player's own cashes.

The overlay only shows surnames. A name counts as matched when exactly one listed player with that surname cashed at that
festival (same place, same year). A surname that fits a listed player who has no cash there is NOT matched: it is
reported as unconfirmed, because it may be somebody else with the same name.
Output: data/processed/player_match.json  {video_id: {surname on screen: {"name", "rank", "how"}}}
"""
import collections, csv, glob, json, os, re, sys, unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import prefetch_videos as pf

SERIES = {"barcelona": r"barcelona", "monte": r"monte[- ]?carlo|monaco", "prague": r"prague", "paris": r"paris", "london": r"london",
          "malta": r"malta", "cyprus": r"cyprus", "campione": r"campione", "nottingham": r"nottingham|ukipt", "manila": r"manila|appt",
          "vegas": r"north american poker tour|napt", "irish": r"irish", "bsop": r"bsop|brazil", "madrid": r"madrid",
          "pca": r"caribbean|pca|bahamas", "pspc": r"players.*championship|pspc|caribbean|pca|bahamas"}
BRAND = re.compile(r"european poker tour|\bept\b|pokerstars|north american poker tour|napt|appt|asia pacific|bsop|brazil|irish|caribbean|pca|ukipt|estrellas", re.I)


def norm(s):
    s = s.upper().replace("Ø", "O").replace("Ł", "L").replace("ß", "SS").replace("Đ", "D")
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return re.sub(r"[^A-Z]", "", s)


def surnames(full):
    """Every way the overlay may print a name: its last word, last two words, ... and "YONG KIM" for "Kim Yong"."""
    p = [w for w in re.split(r"[\s-]+", full) if w and w.upper().strip(".") not in ("JR", "SR", "II", "III")]
    out = {norm(" ".join(p[k:])) for k in range(1, len(p))}
    if len(p) > 2:
        out.add(norm(p[-2]))                 # "Adrian Mateos Diaz" is shown as MATEOS
    return {x for x in out if len(x) >= 2}


def near(a, b):
    """One misread letter in a long name."""
    return len(a) == len(b) and len(a) >= 6 and sum(x != y for x, y in zip(a, b)) == 1


def main():
    top = list(csv.DictReader(open(ROOT / "data/raw/cardplayer/top_earners.csv")))
    rank = {r["cardplayer_id"]: int(r["rank_2011plus"]) for r in top}
    name = {r["cardplayer_id"]: r["name"] for r in top}
    by_sur = collections.defaultdict(set)
    for i, n in name.items():
        for s in surnames(n):
            by_sur[s].add(i)
    cash = collections.defaultdict(set)      # (place, year) -> players who cashed there
    for c in csv.DictReader(open(ROOT / "data/raw/cardplayer/cashes.csv")):
        if c["player_id"] not in name or not BRAND.search(c["series"]):
            continue
        for pl, rx in SERIES.items():
            if re.search(rx, c["series"], re.I):
                cash[(pl, c["date"][:4])].add(c["player_id"])
    cat = {r["id"]: r for r in csv.DictReader(open(ROOT / "data/raw/video_catalog/queue.csv"))}
    out, stat, unconfirmed = {}, collections.Counter(), collections.Counter()
    for f in sorted(glob.glob(str(ROOT / "data/processed/hands_v2/*.jsonl"))):
        vid = os.path.basename(f)[:-6]
        r = cat.get(vid) or {"title": "", "year": ""}
        H = [json.loads(l) for l in open(f)]
        title = r["title"] or (H[0]["event"] if H else "") or ""
        place = pf.broadcast(dict(r, title=title))[0]
        years = {m for m in re.findall(r"20[12]\d", title)} or ({str(r["year"])} if r["year"] else set())
        here = set().union(*[cash[(place, y)] for y in years]) if place and years else set()
        if not here and place:               # no year known: any edition of that festival
            here = set().union(*[v for (p, y), v in cash.items() if p == place and int(y) >= 2022])
        seen = collections.Counter(p["name"] for h in H for p in h["players"].values() if p["name"])
        m = {}
        for shown, n in seen.items():
            k = norm(shown)
            cand = by_sur.get(k, set())
            how = "exact"
            if not cand & here:
                close = {i for s, ids in by_sur.items() if near(s, k) for i in ids} & here
                cand, how = (close, "one letter misread") if len(close) == 1 else (cand, how)
            hit = cand & here
            if len(hit) == 1:
                i = next(iter(hit)); m[shown] = dict(name=name[i], rank=rank[i], id=i, how=how); stat["seats matched"] += n
                stat["seats top 1000"] += n * (rank[i] <= 1000)
            elif cand:
                stat["seats unconfirmed"] += n; unconfirmed[(shown, "several" if len(hit) > 1 else "no cash there")] += n
            else:
                stat["seats not listed"] += n
        out[vid] = m
    json.dump(out, open(ROOT / "data/processed/player_match.json", "w"), indent=0, ensure_ascii=False)
    print(dict(stat), "| players of the top 1,000 seen so far:", len({x["id"] for m in out.values() for x in m.values() if x["rank"] <= 1000}))
    print("unconfirmed:", unconfirmed.most_common(25))


if __name__ == "__main__":
    main()
