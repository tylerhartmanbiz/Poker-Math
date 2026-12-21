"""Prefetch stream videos from PokerStars' public Twitch archive, then YouTube (720p video-only) so extraction never waits on downloads.

YouTube: one download at a time, a pause between videos, and exponential back-off whenever it answers with a
bot check. Never uses browser cookies. Twitch (public archive): a few downloads at a time.

Order: the events with the most top-1,000 players first (see `tier`), only families the extractor can already read. Safe to stop and restart at any point: processed videos are never fetched
again, partial files are discarded, and a YouTube back-off is remembered. Pauses when free disk drops below MIN_FREE_GB.

Run in a Terminal tab:  python3 scripts/prefetch_videos.py
"""
import csv, json, os, re, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from jobs import STATE, VIDEO as OUT, single_instance

PROCESS_LOG = os.path.join(ROOT, "data/processed/process_log.jsonl")
HANDS_DIR = os.path.join(ROOT, "data/processed/hands_v2")
BACKOFF_FILE = os.path.join(STATE, "youtube_backoff.json")
MIN_FREE_GB = 50    # a fuller disk makes macOS offload iCloud files
DOWNLOAD_GB = 12    # room one running download may still need
GAP_S = 45          # between YouTube downloads
PARALLEL = 3        # Twitch downloads at the same time
FAMILY_ORDER = {"ept": 0}   # add a family only once the extractor can read its graphics


READABLE_FROM = 2022    # older EPT streams use other graphics; fetch them once a reader for those exists
OFFLINE = re.compile(r"Failed to resolve|nodename nor servname|Network is unreachable|No route to host|Failed to establish a new connection", re.I)
OLD_UNDATED = re.compile(r"pokerstars championship|\bept ?(?:[1-9]|1[0-4])\b|cards[- ]up|sochi|blowout|hard rock|moneymaker|season \d|live at the bike", re.I)
# the same broadcasts with Czech, Russian, Spanish, Portuguese, German, French, Italian... commentary: same hands twice
FOREIGN = re.compile(r"[\u0400-\u04ff\u0370-\u03ff\u3040-\u9fff]|[ěščřžůąęłńśźżőűășț]|cartas|cartes|\bevento\b|principal|\bd[ií]a \d|\bdia \d|\btag \d|\bjour \d|giorno|finaltisch|mesa final|table finale|tavolo|hole ?cards? auf|deutsch|fran[cç]ais|espa[nñ]ol|portugu|italiano|stůl|stolik|dzie[nń] \d|ziua|nap\b|\((?:italian|polish|french|russian|german|spanish|portuguese|czech|greek|hungarian|romanian)\)", re.I)


def readable(r):
    if FOREIGN.search(r["title"]):
        return False
    return int(r["year"]) >= READABLE_FROM if r["year"] else not OLD_UNDATED.search(r["title"])


def tier(r):
    """Most valuable first. Measured share of seats held by top-1,000 players: super high rollers 85-100%,
    main event final tables 30-60%, days 4-5 45-55%, day 3 30%, small events 5-25%."""
    t = r["title"].lower()
    place, event, day = broadcast(r)
    small = re.search(r"bsop|appt|ukipt|nottingham|campione|online|series|festival|ipt\d|madrid|fintan|platinum pass|new year", t)
    if small:
        return 6 if day != "final" else 5
    if place == "pspc":                     # another overlay without a readable pot: 0 usable hands in 3 streams
        return 6
    if not r["year"] and re.search(r"all episodes|world championship of nlhe", t):      # edited episodes, online play
        return 6
    if event == "high" and not re.search(r"2,700|\$5k", t):
        return 0
    if event == "side" or "nap" in t or "2,700" in t or "$5k high" in t:
        return 4
    if day == "final":
        return 1
    return {"6": 2, "5": 2, "4": 2, "3": 3}.get(day, 5)


def priority(r):
    return (FAMILY_ORDER.get(r["family"], 9), tier(r), not on_twitch(r), not r["year"], -(int(r["year"]) if r["year"] else 0))


def on_twitch(r):
    return r["channel"].startswith("twitch:")


PLACES = ["barcelona", "monte", "prague", "paris", "london", "malta", "cyprus", "sochi", "campione", "nottingham", "manila", "vegas",
          "irish", "bsop", "pca", "pspc", "madrid"]


# days of play that the titles leave out; YouTube has the same three days of EPT Prague 2023 under "Day 3-5"
DAY = {"v2003785221": "3", "v2004644333": "4", "v2005559873": "5"}


def broadcast(r):
    """(place, event, day) of a stream, to recognise the same broadcast on YouTube and Twitch."""
    t = r["title"].lower()
    place = next((p for p in PLACES if p in t), None)
    event = ("high" if re.search(r"high roller|invitational|one drop|legends|[€$][125]\d{0,1}[05]k\b(?!.*main)", t) else
             "side" if re.search(r"estrellas|\bfps\b|mystery|ladies|women|[€$]1k(?!.*irish)", t) and "irish" not in t else "main")
    if r["id"] in DAY:
        return place, "main", DAY[r["id"]]
    d = re.search(r"day ?(\d)", t)
    final = re.search(r"final table|final day|heads[- ]up|final \d players? ?🏆|day 7", t)
    return place, event, "final" if final else (d.group(1) if d else None)


def ready(r):
    """Streams whose graphics the reader handles: the EPT-style ones, every day of play. Irish Open uses a green design."""
    return broadcast(r)[0] != "irish"


def queue():
    rows = [r for r in csv.DictReader(open(os.path.join(ROOT, "data/raw/video_catalog/queue.csv")))
            if r["family"] in FAMILY_ORDER and r["kind"] == "tournament" and readable(r) and ready(r)]
    done = processed()
    yt, tw = [r for r in rows if not on_twitch(r)], [r for r in rows if on_twitch(r)]
    have_yt = [r for r in yt if r["id"] in done or os.path.exists(os.path.join(OUT, f"{r['id']}.mp4"))]
    got = {(broadcast(r), str(r["year"])) for r in have_yt}
    tw = [r for r in tw if r["id"] in done or (broadcast(r), str(r["year"])) not in got]       # already read from YouTube
    dated, undated = {(broadcast(r), str(r["year"])) for r in tw}, {broadcast(r) for r in tw}
    yt = [r for r in yt if r in have_yt or ((broadcast(r), r["year"]) not in dated if r["year"] else broadcast(r) not in undated)]
    return sorted(tw + yt, key=priority)


def processed():
    """Videos already dealt with ("reread" = read before the reader knew their layout, so to be fetched again).
    A read that failed is tried again, three times in all."""
    if not os.path.exists(PROCESS_LOG):
        return set()
    last, failed = {}, {}
    for l in open(PROCESS_LOG):
        if l.strip():
            d = json.loads(l); last[d["id"]] = d.get("status")
            failed[d["id"]] = failed.get(d["id"], 0) + 1 if d.get("status") == "extract_failed" else 0
    return {v for v, st in last.items() if st != "reread" and not 0 < failed[v] < 3}


def have(vid):
    return (os.path.exists(os.path.join(OUT, f"{vid}.mp4")) or os.path.exists(os.path.join(HANDS_DIR, f"{vid}.jsonl"))
            or vid in processed())


def hours(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path],
                       capture_output=True, text=True)
    try:
        return float(r.stdout.strip()) / 3600
    except ValueError:
        return 0.0


def youtube_blocked():
    try:
        return time.time() < json.load(open(BACKOFF_FILE))["until"]
    except Exception:
        return False


def free_gb():
    return shutil.disk_usage(OUT).free / 1e9


def clear_partials(vid=None):
    for f in os.listdir(OUT):
        if ".tmp." in f and (vid is None or f.startswith(vid + ".")):
            os.remove(os.path.join(OUT, f))


def log(msg):
    print(f"{time.strftime('%m-%d %H:%M')} {msg}", flush=True)


def fetch(r):
    """Download one stream. -> "ok", "blocked" (YouTube bot check), "offline" or "skip"."""
    vid, t0 = r["id"], time.time()
    tmp = os.path.join(OUT, f"{vid}.tmp.mp4")
    clear_partials(vid)                          # a partial file must never be mistaken for a finished one
    log(f"get  {vid} [tier {tier(r)} {r['year']}] {r['title'][:70]}")
    p = subprocess.run(["yt-dlp", "--no-warnings", "--no-part", "-N", "4",
                        "-f", "b[height=720]/bv*[height=720]" if on_twitch(r) else "bv*[height=720][vcodec^=avc1]/bv*[height=720]",
                        "--merge-output-format", "mp4", "-o", tmp,
                        f"https://www.twitch.tv/videos/{vid[1:]}" if on_twitch(r) else f"https://www.youtube.com/watch?v={vid}"],
                       capture_output=True, text=True)
    err = (p.stderr or "")[-400:]
    if p.returncode == 0 and os.path.exists(tmp):
        if hours(tmp) < 0.97 * float(r["hours"] or 0):
            log(f"skip {vid}: incomplete file ({hours(tmp):.2f} of {r['hours']} h)")
            clear_partials(vid)
            return "skip"
        os.replace(tmp, os.path.join(OUT, f"{vid}.mp4"))
        log(f"done {vid} {os.path.getsize(os.path.join(OUT, vid + '.mp4')) / 1e9:.1f} GB in {time.time() - t0:.0f}s  free={free_gb():.0f}GB")
        return "ok"
    clear_partials(vid)
    if not on_twitch(r) and ("not a bot" in err or "HTTP Error 429" in err):
        return "blocked"
    if OFFLINE.search(p.stderr or ""):          # this computer's connection, not the video: does not use up a try
        log(f"no internet connection, {vid} again in a minute")
        return "offline"
    log(f"skip {vid}: {err.strip().splitlines()[-1] if err.strip() else 'unknown error'}")
    return "skip"


def main():
    """Twitch streams three at a time; YouTube one at a time with pauses, and not at all while it asks for a break."""
    _lock = single_instance("prefetch")
    clear_partials()
    tried, running, next_yt, online_from = {}, {}, 0.0, 0.0
    log(f"{len([r for r in queue() if not have(r['id'])])} videos queued")
    with ThreadPoolExecutor(PARALLEL + 1) as pool:
        while True:
            for vid, (f, r) in list(running.items()):
                if not f.done():
                    continue
                running.pop(vid)
                res = f.result()
                if not on_twitch(r):
                    next_yt = time.time() + GAP_S
                    if res == "blocked":
                        try:
                            wait = json.load(open(BACKOFF_FILE))["next"]
                        except Exception:
                            wait = 15 * 60
                        log(f"YouTube bot check - leaving it alone for {wait // 60} min")
                        json.dump({"until": time.time() + wait, "next": min(wait * 2, 4 * 3600)}, open(BACKOFF_FILE, "w"))
                    elif res == "ok" and os.path.exists(BACKOFF_FILE):
                        os.remove(BACKOFF_FILE)
                if res == "offline":
                    online_from = time.time() + 60
                if res == "skip":
                    tried[vid] = tried.get(vid, 0) + 1
            todo = [r for r in queue() if r["id"] not in running and tried.get(r["id"], 0) < 2 and not have(r["id"])]
            if not todo and not running:
                log("everything is fetched")
                return
            tw = sum(on_twitch(r) for _, r in running.values())
            yt = len(running) - tw
            for r in todo:
                if time.time() < online_from:
                    break
                if free_gb() - DOWNLOAD_GB * len(running) < MIN_FREE_GB:
                    break
                if on_twitch(r) and tw < PARALLEL:
                    tw += 1
                elif not on_twitch(r) and yt == 0 and time.time() > next_yt and not youtube_blocked():
                    yt += 1
                else:
                    continue
                running[r["id"]] = (pool.submit(fetch, r), r)
            time.sleep(5)


if __name__ == "__main__":
    main()
