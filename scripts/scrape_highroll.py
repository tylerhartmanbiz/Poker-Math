#!/usr/bin/env python3
"""Polite scraper for highrollpoker.com livestream cash-game tracker (stdlib only).

Outputs (relative to project root):
  data/raw/hrp/players.csv   all-time player list
  data/raw/hrp/sessions.csv  per-episode rows for players with hoursPlayed >= MIN_HOURS
  data/raw/hrp/html/         cached HTML (reruns do not refetch)

Units (verified): netWinnings / hourlyNetWinnings are CENTS (Grandoli HCL 366703000 = $3,667,030).
Aggregate hourlyBb = sum(net_cents)/sum(weight)/100 (HCL: 366703000/391960/100 = 9.3556 BB/h, matches page 9.36).
Per-episode: hourlyBb = net_cents/weight (i.e. BB/hour x 100), weight = an hours x stake weight.
"""
import csv, json, os, re, sys, time, urllib.request, urllib.error

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data/raw/hrp")
HTML = os.path.join(OUT, "html")
BASE = "https://highrollpoker.com"
UA = "Mozilla/5.0 (Macintosh) Chrome/131"
MIN_HOURS = 10
PER = 50
SORT_P = "%5B%22netWinnings.desc%22%5D"
SORT_E = "%5B%22date.desc%22%5D"
os.makedirs(HTML, exist_ok=True)

def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)

def fetch(url, key):
    path = os.path.join(HTML, key + ".html")
    if os.path.exists(path) and os.path.getsize(path) > 0:
        return open(path, encoding="utf-8").read()
    err = None
    for i in range(3):
        try:
            time.sleep(0.7)
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=45) as r:
                h = r.read().decode("utf-8", "replace")
            if "rowCount" not in h:
                raise ValueError("no rowCount in response")
            with open(path, "w", encoding="utf-8") as f:
                f.write(h)
            return h
        except Exception as e:
            err = e
            time.sleep(2 * (i + 1) ** 2)
    raise RuntimeError(f"fetch failed {url}: {err}")

def split_top(s):
    parts, cur, q, esc = [], [], False, False
    for c in s:
        if q:
            cur.append(c)
            if esc: esc = False
            elif c == "\\": esc = True
            elif c == '"': q = False
        elif c == '"': q = True; cur.append(c)
        elif c == ",": parts.append("".join(cur)); cur = []
        else: cur.append(c)
    parts.append("".join(cur))
    return parts

def val(v):
    v = v.strip()
    if v in ("null", "void 0"): return None
    if v == "!0": return True
    if v == "!1": return False
    if v.startswith('"'):
        try: return json.loads(v)
        except Exception: return v.strip('"')
    try: return float(v) if ("." in v or "e" in v.lower()) else int(v)
    except ValueError: return v  # e.g. $R[12] ref, kept raw

def objs(html, required):
    out = []
    for m in re.finditer(r"\{([^{}]*)\}", html):
        body = m.group(1)
        if not all(k + ":" in body for k in required): continue
        d = {}
        for p in split_top(body):
            k, _, v = p.partition(":")
            d[k.strip()] = val(v)
        if all(k in d for k in required): out.append(d)
    return out

def rowcount(h):
    m = re.search(r"rowCount:(\d+)", h)
    return int(m.group(1)) if m else 0

PCOLS = ["id","name","nickname","overallRank","rankChange","netWinnings","vpip","pfr","hoursPlayed","hourlyNetWinnings","hourlyBb"]
SCOLS = ["id","date","name","stakeName","locationName","weight","netWinnings","vpip","pfr","hoursPlayed","hourlyNetWinnings","hourlyBb"]

def get_players():
    h = fetch(f"{BASE}/tracker/players?page=1&perPage={PER}&sort={SORT_P}", "players_p1")
    total = rowcount(h); pages = -(-total // PER)
    log("players rowCount", total, "pages", pages)
    seen = {}
    for p in range(1, pages + 1):
        h = h if p == 1 else fetch(f"{BASE}/tracker/players?page={p}&perPage={PER}&sort={SORT_P}", f"players_p{p}")
        for d in objs(h, ["id", "name", "overallRank", "netWinnings", "hoursPlayed"]):
            seen[d["id"]] = d
        if p % 10 == 0: log("players page", p, len(seen))
    rows = sorted(seen.values(), key=lambda d: d["overallRank"])
    with open(os.path.join(OUT, "players.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(PCOLS + ["netWinnings_usd"])
        for d in rows: w.writerow([d.get(c) for c in PCOLS] + [d["netWinnings"] / 100])
    log("players.csv", len(rows), "expected", total)
    return rows

def get_sessions(players):
    elig = [p for p in players if (p.get("hoursPlayed") or 0) >= MIN_HOURS]
    log("eligible players", len(elig))
    allrows, failed, mism = [], [], []
    for i, pl in enumerate(elig):
        pid = pl["id"]
        try:
            u = lambda n: f"{BASE}/tracker/players/{pid}?tab=episodes&page={n}&perPage={PER}&sort={SORT_E}"
            h = fetch(u(1), f"ep_{pid}_p1")
            total = rowcount(h); pages = max(1, -(-total // PER)); got = {}
            for n in range(1, pages + 1):
                hh = h if n == 1 else fetch(u(n), f"ep_{pid}_p{n}")
                for d in objs(hh, ["id", "date", "weight", "netWinnings"]):
                    got[d["id"]] = d
            if len(got) != total: mism.append((pid, pl["name"], len(got), total))
            for d in got.values():
                allrows.append([pid, pl["name"]] + [d.get(c) for c in SCOLS])
        except Exception as e:
            log("FAIL player", pid, pl["name"], e); failed.append(pid)
        if i % 25 == 0: log(f"player {i+1}/{len(elig)} rows so far {len(allrows)}")
    hdr = ["player_id", "player_name"] + ["session_id" if c == "id" else ("session_name" if c == "name" else c) for c in SCOLS]
    hdr += ["net_usd", "hours", "hourly_bb_per_hr"]
    with open(os.path.join(OUT, "sessions.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr)
        for r in allrows:
            net = r[2 + SCOLS.index("netWinnings")]; wt = r[2 + SCOLS.index("weight")]
            hb = r[2 + SCOLS.index("hourlyBb")]
            w.writerow(r + [net / 100 if net is not None else None, r[2 + SCOLS.index("hoursPlayed")],
                            hb / 100 if isinstance(hb, (int, float)) else None])
    log("sessions.csv rows", len(allrows), "failed players", failed)
    log("rowCount mismatches (pid,name,got,expected):", mism)
    return allrows

def summary(players, rows):
    from collections import Counter
    pl = Counter(); dates = []
    for r in rows:
        pl[r[2 + SCOLS.index("locationName")]] += 1; dates.append(r[2 + SCOLS.index("date")])
    log("SUMMARY players:", len(players), "players with sessions:", len({r[0] for r in rows}), "sessions rows:", len(rows),
        "unique episodes:", len({r[2] for r in rows}))
    log("date range:", min(dates), max(dates))
    log("rows per location:", dict(pl))
    log("units: netWinnings cents (Grandoli HCL 366703000 = $3,667,030); hourlyBb agg=net/weight/100; row hourlyBb = BB/hr x100")

if __name__ == "__main__":
    ps = get_players()
    rs = get_sessions(ps)
    summary(ps, rs)
