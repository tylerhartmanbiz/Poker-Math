"""Live 0-100% progress bar for the tournament-pros GTO project.

Run:  python3 scripts/status.py        (refreshes every 5 s; Ctrl-C to quit)
      python3 scripts/status.py --once

Progress is read from files on disk, so it moves on its own as the pipeline runs.
Build steps without an output file to count are tracked in status/milestones.json (0..1).
"""
import glob, json, os, re, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
P = lambda *a: os.path.join(ROOT, *a)

# (label, weight) — weights sum to 100
STAGES = [
    ("Earnings list (top 1,000)", 5),
    ("Hand extractor built", 10),
    ("Push/fold grader built", 5),
    ("Hands extracted from video", 45),
    ("Decisions graded", 30),
    ("Leaderboard published", 5),
]


def milestones():
    try:
        return json.load(open(P("status", "milestones.json")))
    except Exception:
        return {}


def count_lines(pattern):
    n = 0
    for f in glob.glob(P(pattern)):
        with open(f, "rb") as fh:
            n += sum(1 for _ in fh)
    return n


def fractions():
    m = milestones()
    f = {}
    f["Earnings list (top 1,000)"] = 1.0 if os.path.exists(P("data/raw/cardplayer/top_earners.csv")) else m.get("earnings", 0.0)
    f["Hand extractor built"] = m.get("extractor", 0.0)
    f["Push/fold grader built"] = m.get("pushfold", 0.0)

    v = video_progress(m)
    f["Hands extracted from video"] = v["done_h"] / v["all_h"] if v["all_h"] else 0.0

    hands = count_lines("data/processed/hands_v2/*.jsonl")
    graded = count_lines("results/tour_graded*.jsonl")
    spots = expected_spots(m, hands, v)
    f["Decisions graded"] = min(1.0, graded / spots) if spots else 0.0
    f["Leaderboard published"] = m.get("published", 0.0)
    extra = dict(videos=f"{v['done']}/{v['all']}", hands=hands, graded=graded, v=v, spots_left=max(0, spots - graded), m=m)
    return f, extra


def video_progress(m):
    """Readable videos done / left, and how fast each step has really been going (video-hours per second)."""
    sys.path.insert(0, P("scripts"))
    import prefetch_videos as pv
    from jobs import LOGS, VIDEO
    hours = {r["id"]: float(r["hours"] or 0) for r in pv.queue()}
    log = P("data/processed/process_log.jsonl")
    recs = [json.loads(l) for l in open(log) if l.strip()] if os.path.exists(log) else []
    done = pv.processed() & set(hours)      # failed reads are tried again, so they do not count
    waiting = {f[:-4] for f in os.listdir(VIDEO) if f.endswith(".mp4") and ".tmp." not in f} - done

    # reading speed: the last 10 videos read by the current version; until there are some, the benchmark figure
    recent = [r for r in recs if r.get("done_at", 0) > m.get("read_since", 0) and r.get("wall_s") and r.get("status") == "ok"][-6:]
    read = (sum(float(r["hours"]) for r in recent) / sum(r["wall_s"] for r in recent)) if recent else m.get("read_speed_x", 50) / 3600

    dl = []
    try:
        for l in open(os.path.join(LOGS, "prefetch.log")):
            g = re.search(r"done (\S+) .* in (\d+)s", l)
            if g and g.group(1) in hours:
                dl.append((hours[g.group(1)], int(g.group(2)) + pv.GAP_S))
    except OSError:
        pass
    dl = dl[-10:]
    down = sum(h for h, _ in dl) / sum(s for _, s in dl) if dl else None
    blocked = 0.0
    try:
        blocked = max(0.0, json.load(open(pv.BACKOFF_FILE))["until"] - time.time())
    except Exception:
        pass
    left = set(hours) - done
    if any(i.startswith("v") and i[1:].isdigit() for i in left - waiting):
        blocked = 0.0                       # downloads come from Twitch; a YouTube pause does not hold them up
    return dict(done=len(done), all=len(hours), done_h=sum(hours[i] for i in done), all_h=sum(hours.values()),
                left_h=sum(hours[i] for i in left), to_get_h=sum(hours[i] for i in left - waiting),
                read=read, down=down, blocked=blocked)


def expected_spots(m, hands, v):
    """Hands to solve once all videos are read: those with a decision of a top-1,000 player, at the rate seen so far."""
    try:
        seen = sum('"rank": ' in l for l in open(P("data/processed/tour_spots.jsonl")))
    except OSError:
        seen = 0
    return int(seen / v["done_h"] * v["all_h"]) if v["done_h"] else 0


def fetched_all():
    """The downloader ends by itself once every video it can get is on disk."""
    try:
        lines = [l for l in open(os.path.expanduser("~/.cache/pokermath/logs/prefetch.log")) if l.strip()]
        return lines[-1].rstrip().endswith("everything is fetched")
    except OSError:
        return False


def finish_lines(extra):
    v, m = extra["v"], extra["m"]
    sys.path.insert(0, P("scripts"))
    import watchdog as w
    stopped = [n for n in w.JOBS if not w.running(n) and not (n == "prefetch" and fetched_all())]
    if stopped:
        return [f"  EST. FINISH  paused - not running: {', '.join(stopped)}"]
    # reader and solver take turns on the machine, so their times add up
    alone = m["read_speed_x"]
    t_read = v["left_h"] / alone * 3600
    t_solve = extra["spots_left"] * m["solve_s"]
    t_down = v["to_get_h"] / v["down"] if v["down"] else 0
    t = max(t_read + t_solve, t_down)
    import cloud
    c = cloud.settings()
    if c:       # GitHub solves while this computer reads; the last batch starts when the last video is read
        per_hour = c["machines"] * 3600 / c["hand_s"]
        t_solve = max(0, extra["spots_left"]) / per_hour * 3600
        t_read = v["left_h"] / v["read"]        # at the speed of the last videos, not the best case
        if v["blocked"] and v["to_get_h"]:      # only YouTube videos are left and YouTube refuses: no honest finish time
            return [f"  EST. FINISH  waiting for YouTube (blocked, next try {time.strftime('%a %-I:%M %p', time.localtime(time.time() + v['blocked']))})",
                    f"               {v['all'] - v['done']} videos left, {v['to_get_h']:.0f} h: about {(t_read + t_solve) / 3600:.0f} h of reading and solving once they are downloaded",
                    "               Everything else is read and graded."]
        t = max(t_read, t_down, t_solve) + 1800
        b = cloud.pending()
        return [f"  EST. FINISH  everything   {time.strftime('%a %b %-d, %-I %p', time.localtime(time.time() + t))}   (about {t / 3600:.0f} h: "
                f"{t_read / 3600:.0f} h reading video, while GitHub solves: {t_solve / 3600:.0f} h)",
                f"               GitHub: {len(b['meta'])} hands on {b['machines']} machines since {time.strftime('%H:%M', time.localtime(b['at']))}" if b else
                "               GitHub: waiting for the next batch",
                "               If the Mac stays on. EPT-style events 2022-2026; older EPT, Triton and PokerGO come later."]
    return [f"  EST. FINISH  everything   {time.strftime('%a %b %-d, %-I %p', time.localtime(time.time() + t))}   (about {t / 3600:.0f} h: "
            f"{t_read / 3600:.0f} h reading video + {t_solve / 3600:.0f} h solving)",
            "               The ranking is usable long before that: biggest events first, fewest-hands players first.",
            "               If the Mac stays on. EPT-style events 2022-2026; older EPT, Triton and PokerGO come later."]


def bar(frac, width=40):
    full = int(round(frac * width))
    return "█" * full + "░" * (width - full)


def ranking_line():
    """How many of the 1,000 have a score so far, from results/leaderboard.csv."""
    import csv
    try:
        n = [int(r["decisions"]) for r in csv.DictReader(open(P("results/leaderboard.csv")))]
    except (OSError, KeyError, ValueError):
        return "ranking: not started"
    return f"ranking: {sum(x > 0 for x in n)} players scored so far, {sum(x >= 10 for x in n)} with 10+ decisions, {sum(x >= 50 for x in n)} with 50+"


def jobs_line():
    try:
        sys.path.insert(0, P("scripts"))
        import watchdog as w
        run = "   ".join(f"{label}: {'running' if w.running(n) else 'finished' if n == 'prefetch' and fetched_all() else 'STOPPED'}"
                         for n, label in (("prefetch", "downloader"), ("extract", "reader"), ("solve", "solver")))
        try:
            run += time.strftime("   last hourly check %H:%M", time.localtime(json.load(open(w.STATE_FILE))["last_check"]))
        except Exception:
            pass
        return run
    except Exception as e:
        return f"job status unavailable ({e})"


def render():
    f, extra = fractions()
    total = sum(w * f[name] for name, w in STAGES)
    lines = ["", f"  POKER MATH — tournament pros vs GTO      {time.strftime('%H:%M:%S')}", "",
             f"  OVERALL  {bar(total / 100)}  {total:5.1f}%", ""]
    for name, w in STAGES:
        pct = f[name] * 100
        mark = "✓" if pct >= 100 else ("…" if pct > 0 else " ")
        lines.append(f"  {mark} {name:<28} {bar(f[name], 20)} {pct:5.1f}%")
    lines += [""] + finish_lines(extra) + ["", f"  videos {extra['videos']}   hands {extra['hands']:,}   graded {extra['graded']:,}", "  " + ranking_line(), "  " + jobs_line(), ""]
    return "\n".join(lines)


if __name__ == "__main__":
    if "--once" in sys.argv:
        print(render()); sys.exit()
    try:
        while True:
            sys.stdout.write("\033[2J\033[H" + render()); sys.stdout.flush()
            time.sleep(5)
    except KeyboardInterrupt:
        pass
