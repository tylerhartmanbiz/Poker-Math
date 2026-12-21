#!/usr/bin/env python3
"""Polite stdlib-only scraper: top live-tournament earners from CardPlayer's public player database.

Method (documented deviation from a pure event-snowball):
  CardPlayer's /poker-players index is paginated with ?ppage=N (NOT the disallowed ?c= sort params)
  and lists EVERY player in its database with their Recorded Earnings. Event-by-event enumeration
  2011-2026 would need hundreds of thousands of requests, so we enumerate the player index instead
  (stage `list`), then use the event pages only as an independent recall check (stage `eventcheck`).

Stages (all resumable; every response is cached on disk, so reruns are free):
  list        crawl /poker-players?ppage=N until deep enough that nobody big can remain
  cashes      for candidates in descending all-time-earnings order, crawl /results/overall?page=N
              until the page's oldest row is before WINDOW_START; prune once all-time < current Nth best
  profiles    fetch profile page of the final top-N (wins, total cashes, nationality)
  finalize    merge duplicate profiles, rank, write top_earners.csv / cashes.csv / merges.csv
  eventcheck  independent recall check using event result pages of big buy-in events
  all         list -> cashes -> profiles -> finalize

Robots: never touches /search, ?c=, &c=, */link/, */visit/, /poker-tournaments/daily, /poker-blogs.
"""
import argparse, csv, glob, gzip, hashlib, heapq, html, json, os, random, re, sys, time
import urllib.error, urllib.request
from collections import defaultdict
from datetime import date

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data", "raw", "cardplayer")
CACHE = os.path.join(OUT, "html")
BASE = "https://www.cardplayer.com"
UA = ("Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36")
MIN_INTERVAL = 1.1
WINDOW_START = date(2011, 1, 1)
TOP_N = 1500
FORBIDDEN = ("/search", "?c=", "&c=", "/link/", "/visit/", "/poker-tournaments/daily", "/poker-blogs", "news-recaps")

os.makedirs(CACHE, exist_ok=True)
_last = [0.0]
STATS = {"net": 0, "cache": 0}


def cpath(url):
    h = hashlib.sha1(url.encode()).hexdigest()
    return os.path.join(CACHE, h[:2], h + ".html.gz")


def fetch(url, retries=6):
    """Return HTML for url (cached on disk). Raises RuntimeError on permanent failure; returns None on 404."""
    if any(f in url for f in FORBIDDEN):
        raise ValueError("forbidden by robots.txt: " + url)
    p = cpath(url)
    if os.path.exists(p):
        STATS["cache"] += 1
        with gzip.open(p, "rt", encoding="utf-8") as f:
            s = f.read()
        return None if s == "__404__" else s
    delay = 4.0
    for attempt in range(retries):
        wait = MIN_INTERVAL - (time.time() - _last[0])
        if wait > 0:
            time.sleep(wait + random.random() * 0.15)
        _last[0] = time.time()
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA, "Accept": "text/html",
                                                       "Accept-Language": "en-US,en;q=0.9"})
            with urllib.request.urlopen(req, timeout=40) as r:
                body = r.read().decode("utf-8", "replace")
            STATS["net"] += 1
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                body = "__404__"
                break
            if e.code in (429, 500, 502, 503, 504, 520, 522, 524):
                ra = e.headers.get("Retry-After")
                time.sleep(min(float(ra), 120) if ra and ra.isdigit() else delay)
                delay = min(delay * 2, 120)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError):
            time.sleep(delay)
            delay = min(delay * 2, 120)
    else:
        raise RuntimeError("failed after retries: " + url)
    os.makedirs(os.path.dirname(p), exist_ok=True)
    tmp = p + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8", compresslevel=6) as f:
        f.write(body)
    os.replace(tmp, p)
    return None if body == "__404__" else body


def money(s):
    s = re.sub(r"[^\d.]", "", s or "")
    return float(s) if s else 0.0


def txt(s):
    return html.unescape(re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s))).strip()


MONTHS = {m: i + 1 for i, m in enumerate("Jan Feb Mar Apr May Jun Jul Aug Sep Oct Nov Dec".split())}


def parse_date(s):
    m = re.match(r"([A-Z][a-z]{2}) (\d{1,2}), '(\d{2})", html.unescape(s).replace("\u2019", "'"))
    if not m:
        return None
    yy = int(m.group(3))
    return date(1900 + yy if yy > 50 else 2000 + yy, MONTHS[m.group(1)], int(m.group(2)))


def norm_name(n):
    n = html.unescape(n).lower()
    n = re.sub(r"[^a-z0-9 ]", "", n)
    return re.sub(r"\s+", " ", n).strip()


# ---------------------------------------------------------------- list stage
ROW_RE = re.compile(
    r'<tr>\s*<td[^>]*>\s*<a class="brown-color" href="[^"]*poker-players/(\d+)-([^"/]+)">(.*?)</a>\s*</td>'
    r'\s*<td[^>]*>(.*?)</td>\s*<td[^>]*>\s*(\$[\d,]*)\s*</td>', re.S)


def parse_list(h):
    i = h.find("<table")
    out = []
    for pid, slug, name, loc, earn in ROW_RE.findall(h[i:] if i >= 0 else h):
        fl = re.search(r"flag ([a-z]{2})", loc)
        out.append({"id": int(pid), "slug": slug, "name": txt(name), "location": txt(loc),
                    "flag": fl.group(1).upper() if fl else "", "earnings_alltime": int(money(earn))})
    return out


def stage_list(a):
    path = os.path.join(OUT, "player_index.json")
    players = {}
    page = 1
    window = []  # max earnings of last K pages
    maxp = 0
    while True:
        h = fetch(f"{BASE}/poker-players?ppage={page}")
        rows = parse_list(h or "")
        if not rows:
            print(f"page {page}: empty -> end of index", flush=True)
            break
        for r in rows:
            players[r["id"]] = r
        window.append(max(r["earnings_alltime"] for r in rows))
        window = window[-a.stop_window:]
        if page % 50 == 0:
            print(f"page {page} players={len(players)} window_max={max(window):,} net={STATS['net']}", flush=True)
        if page >= a.min_pages and len(window) == a.stop_window and max(window) < a.stop_earnings:
            print(f"stop at page {page}: last {a.stop_window} pages max {max(window):,} < {a.stop_earnings:,}")
            break
        if a.max_pages and page >= a.max_pages:
            break
        page += 1
    with open(path, "w") as f:
        json.dump({"last_page": page, "players": list(players.values())}, f)
    print(f"index: {len(players)} players through page {page} -> {path}")


# -------------------------------------------------------------- cashes stage
def parse_results_page(h):
    """Return (rows, recorded_earnings, max_page)."""
    rows = []
    for tr in re.findall(r"<tr>\s*<td.*?</tr>", h, re.S):
        tds = re.findall(r"<td[^>]*>(.*?)</td>", tr, re.S)
        if len(tds) < 5:
            continue
        d = parse_date(txt(tds[0]))
        if d is None:
            continue
        links = re.findall(r'<a [^>]*href="([^"]+)"[^>]*>(.*?)</a>', tds[1], re.S)
        if not links:
            continue
        ev_url, ev_name = links[0][0], txt(links[0][1])
        series = txt(links[1][1]) if len(links) > 1 else ""
        place = txt(tds[3])
        rows.append({"date": d, "event": ev_name, "series": series, "buyin": txt(tds[2]),
                     "place": place, "winnings_usd": money(txt(tds[4])), "event_url": ev_url})
    m = re.search(r"Recorded Earnings\s*(?:<[^>]+>\s*)*\$([\d,]+)", h)
    rec = int(m.group(1).replace(",", "")) if m else None
    pages = [int(x) for x in re.findall(r'overall\?page=(\d+)"', h)]
    return rows, rec, (max(pages) if pages else 1)


def crawl_player(p):
    """Fetch results pages until oldest row < WINDOW_START. Returns dict or None."""
    base = f"{BASE}/poker-players/{p['id']}-{p['slug']}/results/overall"
    cashes, page, rec, maxp, complete = [], 1, None, 1, False
    while True:
        h = fetch(base if page == 1 else f"{base}?page={page}")
        if h is None:
            return None
        rows, r, mp = parse_results_page(h)
        if page == 1:
            rec = r
        maxp = max(maxp, mp)
        cashes += rows
        if not rows or page >= maxp:
            complete = True
            break
        if min(r_["date"] for r_ in rows) < WINDOW_START:
            break
        page += 1
    return {"rec": rec, "cashes": cashes, "complete": complete, "pages": page}


def load_index():
    with open(os.path.join(OUT, "player_index.json")) as f:
        pl = json.load(f)["players"]
    ex = os.path.join(OUT, "extras.json")  # players found by the event snowball but absent from crawled index pages
    if os.path.exists(ex):
        have = {p["id"] for p in pl}
        pl += [p for p in json.load(open(ex)) if p["id"] not in have]
    return pl


def summary_path():
    return os.path.join(OUT, "player_summaries.jsonl")


def load_summaries():
    d = {}
    if os.path.exists(summary_path()):
        for line in open(summary_path()):
            s = json.loads(line)
            d[s["id"]] = s
    return d


def stage_cashes(a):
    players = load_index()
    # name groups: duplicates are crawled if the group's combined all-time earnings qualify
    groups = defaultdict(list)
    for p in players:
        groups[norm_name(p["name"])].append(p)
    gsum = {k: sum(x["earnings_alltime"] for x in v) for k, v in groups.items()}
    order = sorted(players, key=lambda p: -max(p["earnings_alltime"], gsum[norm_name(p["name"])] if len(groups[norm_name(p["name"])]) > 1 else 0))
    done = load_summaries()
    heap = []  # min-heap of earnings_2011plus of crawled players
    for s in done.values():
        heapq.heappush(heap, s["earnings_2011plus"])
        if len(heap) > a.top_n + a.margin:
            heapq.heappop(heap)
    sf = open(summary_path(), "a")
    n_new = 0
    for p in order:
        key = max(p["earnings_alltime"], gsum[norm_name(p["name"])] if len(groups[norm_name(p["name"])]) > 1 else 0)
        if len(heap) >= a.top_n + a.margin and key < heap[0]:
            print(f"prune: all-time {key:,} < current {a.top_n + a.margin}th best 2011+ {heap[0]:,}; done.")
            break
        if p["id"] in done:
            continue
        res = crawl_player(p)
        if res is None:
            print("404 profile", p["id"], p["slug"])
            continue
        cs = [c for c in res["cashes"] if c["date"] >= WINDOW_START]
        s = {"id": p["id"], "slug": p["slug"], "name": p["name"], "flag": p["flag"], "location": p["location"],
             "earnings_alltime": res["rec"] if res["rec"] is not None else p["earnings_alltime"],
             "earnings_2011plus": round(sum(c["winnings_usd"] for c in cs), 2), "complete": res["complete"],
             "pages": res["pages"],
             "cashes": [dict(c, date=c["date"].isoformat()) for c in cs]}
        sf.write(json.dumps(s) + "\n")
        sf.flush()
        done[p["id"]] = s
        heapq.heappush(heap, s["earnings_2011plus"])
        if len(heap) > a.top_n + a.margin:
            heapq.heappop(heap)
        n_new += 1
        if n_new % 25 == 0:
            print(f"crawled {len(done)} players; net={STATS['net']} cache={STATS['cache']}; "
                  f"current cutoff {heap[0]:,} (size {len(heap)}); at all-time {key:,}", flush=True)
        if a.max_players and n_new >= a.max_players:
            print("max_players reached; rerun to continue")
            break
    print(f"cashes stage: {len(done)} players crawled")


# ------------------------------------------------------------ profile stage
def parse_profile(h):
    t = txt(h)
    out = {}
    for k, pat in (("wins", r"Tournament Wins (\d[\d,]*)"), ("total_cashes", r"Total Cashes (\d[\d,]*)"),
                   ("nationality", r"Nationality (.*?) (?:Hometown|Recent Cashes|Birthday|Age|Date of Birth)")):
        m = re.search(pat, t)
        out[k] = (m.group(1).replace(",", "") if m else "")
    return out


POSSIBLE_DUPS = []


def final_ranking(a):
    summ = load_summaries()
    groups = defaultdict(list)
    # Merge duplicate profiles only on strong evidence: same normalised name + same flag + same non-empty
    # location string. Same-name/same-country alone is NOT enough (e.g. several unrelated "David Baker"s).
    for s in summ.values():
        loc = s["location"].strip().lower()
        groups[(norm_name(s["name"]), s["flag"], loc if loc else "#%d" % s["id"])].append(s)
    merged, merges = [], []
    for k, mem in groups.items():
        if len(mem) > 1:
            merges.append(mem)
        merged.append(mem)
    global POSSIBLE_DUPS
    loose = defaultdict(list)
    for mem in merged:
        loose[(norm_name(mem[0]["name"]), mem[0]["flag"])].append(mem)
    POSSIBLE_DUPS = [v for v in loose.values() if len(v) > 1]
    ent = []
    for mem in merged:
        mem.sort(key=lambda s: -s["earnings_alltime"])
        main = mem[0]
        seen, cashes = set(), []
        for s in mem:
            for c in s["cashes"]:
                k = (c["event_url"], c["place"], c["winnings_usd"], c["date"])
                if k in seen:
                    continue
                seen.add(k)
                cashes.append(dict(c, player_id=main["id"], name=main["name"]))
        cashes.sort(key=lambda c: c["date"], reverse=True)
        ent.append({"main": main, "ids": [s["id"] for s in mem], "cashes": cashes,
                    "earnings_alltime": sum(s["earnings_alltime"] for s in mem),
                    "earnings_2011plus": round(sum(c["winnings_usd"] for c in cashes), 2),
                    "complete": all(s["complete"] for s in mem)})
    return ent, merges


def stage_profiles(a):
    ent, _ = final_ranking(a)
    ent.sort(key=lambda e: -e["earnings_2011plus"])
    for i, e in enumerate(ent[:a.top_n]):
        m = e["main"]
        h = fetch(f"{BASE}/poker-players/{m['id']}-{m['slug']}")
        if i % 100 == 0:
            print("profile", i, flush=True)
        if h is None:
            print("no profile", m["id"])
    print("profiles done")


def drop_double_listings(e):
    """CardPlayer lists a few events twice under two spellings of the series ("... Online" / "... Online Series").
    Same event, buy-in, place and prize within a day, and one series name a prefix of the other = one cash.
    Equal prizes in numbered events of one series are real separate cashes and are kept."""
    keep = []
    for c in sorted(e["cashes"], key=lambda c: c["date"]):
        twin = any(c["winnings_usd"] == k["winnings_usd"] and c["winnings_usd"] > 0
                   and all(c[f] == k[f] for f in ("place", "event", "buyin")) and c["series"] != k["series"]
                   and (c["series"].startswith(k["series"]) or k["series"].startswith(c["series"])) and k["series"] and c["series"]
                   and abs((date.fromisoformat(c["date"]) - date.fromisoformat(k["date"])).days) <= 1
                   for k in keep[-12:])
        if twin:
            e["earnings_2011plus"] -= c["winnings_usd"]
            e["earnings_alltime"] -= c["winnings_usd"]
            print(f"double listing removed: {c['name']} {c['date']} {c['winnings_usd']:,.0f} {c['series']}")
        else:
            keep.append(c)
    e["cashes"] = keep


def stage_finalize(a):
    ent, merges = final_ranking(a)
    for e in ent:
        drop_double_listings(e)
    ent.sort(key=lambda e: -e["earnings_2011plus"])
    top = ent[:a.top_n]
    by_all = sorted(ent, key=lambda e: -e["earnings_alltime"])
    rank_all = {id(e): i + 1 for i, e in enumerate(by_all)}
    rows = []
    for i, e in enumerate(top):
        m = e["main"]
        prof = {}
        h = fetch(f"{BASE}/poker-players/{m['id']}-{m['slug']}") if a.use_profiles else None
        if h:
            prof = parse_profile(h)
        cs = e["cashes"]
        dates = [c["date"] for c in cs]
        rows.append({
            "rank_2011plus": i + 1, "rank_alltime": rank_all[id(e)], "name": m["name"],
            "cardplayer_id": m["id"], "slug": m["slug"], "profile_url": f"{BASE}/poker-players/{m['id']}-{m['slug']}",
            "earnings_2011plus": f"{e['earnings_2011plus']:.2f}", "earnings_alltime": e["earnings_alltime"],
            "cashes_2011plus": len(cs), "wins_2011plus": sum(1 for c in cs if c["place"] in ("1", "1st")),
            "biggest_cash": f"{max((c['winnings_usd'] for c in cs), default=0):.2f}",
            "first_cash_2011plus": min(dates, default=""), "last_cash": max(dates, default=""),
            "nationality": prof.get("nationality", ""), "flag": m["flag"], "location": m["location"],
            "wins_alltime": prof.get("wins", ""), "cashes_alltime": prof.get("total_cashes", ""),
            "merged_ids": ";".join(str(x) for x in e["ids"]) if len(e["ids"]) > 1 else "",
            "history_complete": int(e["complete"]),
        })
    with open(os.path.join(OUT, "top_earners.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    with open(os.path.join(OUT, "cashes.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["player_id", "name", "date", "event", "series", "buyin", "place", "winnings_usd", "event_url"])
        for e in top:
            for c in e["cashes"]:
                w.writerow([c["player_id"], c["name"], c["date"], c["event"], c["series"], c["buyin"],
                            c["place"], f"{c['winnings_usd']:.2f}", c["event_url"]])
    with open(os.path.join(OUT, "merges.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "flag", "ids", "alltime_earnings_each"])
        for mem in merges:
            w.writerow([mem[0]["name"], mem[0]["flag"], ";".join(str(s["id"]) for s in mem),
                        ";".join(str(s["earnings_alltime"]) for s in mem)])
    with open(os.path.join(OUT, "possible_duplicates_not_merged.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "flag", "ids", "alltime_earnings_each", "locations"])
        for grp in POSSIBLE_DUPS:
            m = [g[0] for g in grp]
            w.writerow([m[0]["name"], m[0]["flag"], ";".join(str(x["id"]) for x in m),
                        ";".join(str(x["earnings_alltime"]) for x in m), " | ".join(x["location"] for x in m)])
    print(f"wrote {len(rows)} players, {sum(len(e['cashes']) for e in top)} cashes, {len(merges)} merge groups")


# --------------------------------------------------------------- event check
def stage_eventcheck(a):
    """Independent recall check: take distinct big-buy-in 2011+ events seen in crawled cashes, fetch their
    result pages, and verify every player with a >= threshold cash is present in the player index."""
    with open(os.path.join(OUT, "player_index.json")) as f:
        players = json.load(f)["players"]
    by_id = {p["id"]: p for p in players}
    summ = load_summaries()
    ev = {}
    for s in summ.values():
        for c in s["cashes"]:
            b = money(c["buyin"])
            if b >= a.min_buyin and c["event_url"].startswith(BASE):
                ev[c["event_url"]] = b
    urls = sorted(ev, key=lambda u: -ev[u])[: a.max_events]
    random.Random(1).shuffle(urls)
    seen_players, missing, big, n = set(), [], 0, 0
    for u in urls:
        h = fetch(u.rstrip("/") + "/results" if not u.endswith("/results") else u)
        if not h:
            continue
        n += 1
        for pid, slug, pay in re.findall(
                r'poker-players/(\d+)-([^"/]+)"[^>]*>.*?</a>\s*</td>\s*<td[^>]*>\s*(\$[\d,]+)', h, re.S):
            if money(pay) >= a.threshold:
                big += 1
                pid = int(pid)
                seen_players.add(pid)
                if pid not in by_id:
                    missing.append((pid, slug, pay, u))
    extras = []
    ex_path = os.path.join(OUT, "extras.json")
    if os.path.exists(ex_path):
        extras = json.load(open(ex_path))
    have = {e["id"] for e in extras}
    for pid, slug, pay, u in missing:
        if pid in have:
            continue
        ph = fetch(f"{BASE}/poker-players/{pid}-{slug}")
        if not ph:
            continue
        m = re.search(r"Recorded Earnings\s*(?:<[^>]+>\s*)*\$([\d,]+)", ph)
        tt = re.search(r"<title>(.*?)</title>", ph, re.S)
        fl = re.search(r"flags/([A-Z]{2})\.svg", ph)
        nm = html.unescape(tt.group(1)).split(" (")[0].split(" - ")[0].strip() if tt else slug
        extras.append({"id": pid, "slug": slug, "name": nm, "location": "", "flag": fl.group(1) if fl else "",
                       "earnings_alltime": int(m.group(1).replace(",", "")) if m else 0, "source": "eventcheck"})
        have.add(pid)
    json.dump(extras, open(ex_path, "w"), indent=0)
    cand_not_crawled = [p for p in seen_players if p in by_id and p not in summ]
    rich_unlisted = [m for m in missing]
    res = {"events_checked": n, "cashes>=thr": big, "distinct_players": len(seen_players),
           "not_in_index": len(rich_unlisted), "in_index_not_crawled": len(cand_not_crawled),
           "extras_added_total": len(extras), "not_in_index_examples": rich_unlisted[:10]}
    # of the not-crawled, do any beat the cutoff by all-time earnings?
    top_cut = sorted((s["earnings_2011plus"] for s in summ.values()), reverse=True)
    cut = top_cut[min(a.top_n, len(top_cut)) - 1] if top_cut else 0
    res["cutoff_2011plus"] = cut
    res["not_crawled_alltime_above_cutoff"] = [(by_id[p]["name"], by_id[p]["earnings_alltime"]) for p in cand_not_crawled
                                               if by_id[p]["earnings_alltime"] >= cut]
    json.dump(res, open(os.path.join(OUT, "eventcheck.json"), "w"), indent=1, default=str)
    print(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["list", "cashes", "profiles", "finalize", "eventcheck", "all"])
    ap.add_argument("--stop-window", type=int, default=400)
    ap.add_argument("--stop-earnings", type=int, default=600000)
    ap.add_argument("--min-pages", type=int, default=1000)
    ap.add_argument("--max-pages", type=int, default=0)
    ap.add_argument("--top-n", type=int, default=TOP_N)
    ap.add_argument("--margin", type=int, default=50, help="extra players kept for merge safety")
    ap.add_argument("--max-players", type=int, default=0, help="per-run cap in the cashes stage (for chunking)")
    ap.add_argument("--use-profiles", type=int, default=1)
    ap.add_argument("--min-buyin", type=float, default=5000)
    ap.add_argument("--max-events", type=int, default=400)
    ap.add_argument("--threshold", type=float, default=100000)
    a = ap.parse_args()
    st = ["list", "cashes", "profiles", "finalize"] if a.stage == "all" else [a.stage]
    t0 = time.time()
    for s in st:
        globals()["stage_" + s](a)
    print(f"elapsed {time.time() - t0:.0f}s net={STATS['net']} cache={STATS['cache']}")


if __name__ == "__main__":
    main()
