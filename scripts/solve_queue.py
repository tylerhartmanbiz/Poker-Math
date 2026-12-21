"""Grade the real decisions of the top-1,000 players with the solver, for as long as there are hands left.

Loop: match screen names to players -> rebuild the list of heads-up postflop spots from every video read so far ->
solve the spots in which a matched top-1,000 player acted. Order: the player with the fewest solved hands first (ties: higher on the
earnings list), so the ranking covers as many players as possible at any moment. Solved ids are skipped, so the job
can be stopped and restarted at any time.
With scripts/cloud.py switched on, the hands go to GitHub's machines in batches and this computer is left to the reader;
it solves hands itself only while GitHub cannot be reached, or when a hand came back twice without a result.
Output: results/tour_graded_0.jsonl
"""
import collections, glob, json, os, random, re, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import cloud, jobs, match_players
from src.tour import build_spots

BIN = os.environ.get("GTO_GRADE", os.path.expanduser("~/.cache/gto-grade-fast/gto-grade"))
OUT = ROOT / "results/tour_graded_0.jsonl"
LIMITS = dict(max_mem_gb=2.6, max_secs=1500, max_iter=600)      # the accuracy target (1.5% of the pot) ends a solve, not the clock
REFRESH_S = 600
BATCH_MIN = 48                                  # GitHub gets a batch once this many hands wait, or when every video is read


def log(*a):
    print(time.strftime("%m-%d %H:%M"), *a, flush=True)


def graded():
    out = {}
    for fp in glob.glob(str(ROOT / "results/tour_graded*.jsonl")):
        for l in open(fp):
            try:
                r = json.loads(l); out[r["id"]] = r
            except Exception:
                pass                            # half a line from an interrupted run: that spot is solved again
    return out


def stamp():
    return sorted((f, os.path.getmtime(f)) for f in glob.glob(str(ROOT / "data/processed/hands_v2/*.jsonl")))


def refresh():
    match_players.main()
    who = json.load(open(ROOT / "data/processed/player_match.json"))
    H = build_spots.load_hands()
    J, skipped, _ = build_spots.build(H)
    tmp = ROOT / "data/processed/tour_spots.jsonl.tmp"
    for j in J:
        m = j["meta"]
        m["who"] = [who.get(m["video"], {}).get(n) for n in m["names"]]
        m["range_hands"] = len(H)               # how many hands the range model was built from
    with open(tmp, "w") as f:
        f.writelines(json.dumps(j) + "\n" for j in J)
    os.replace(tmp, ROOT / "data/processed/tour_spots.jsonl")
    log(len(H), "hands ->", len(J), "spots;", dict(skipped))
    return J


def stars(j):
    """Players of the top 1,000 who have a decision in this spot."""
    acted = {0} | ({1} if sum(x["t"] == "act" for x in j["line"]) > 1 else set())
    return [w for k, w in enumerate(j["meta"]["who"]) if w and w["rank"] <= 1000 and k in acted]


def too_big_here(r):
    """Refused for the memory of this computer; GitHub's machines have room for it."""
    g = re.match(r"tree too large: ([\d.]+) GB", r.get("error") or "")
    return bool(g) and float(g.group(1)) <= cloud.LIMITS["max_mem_gb"] and r.get("solved_on") != "github"


def via_github(todo, done):
    """Fetch what is ready, send what waits. -> True if this computer should leave the solving to GitHub for now."""
    if cloud.pending():
        R = cloud.collect()
        if R is None:
            return True
        with open(OUT, "a") as f:
            f.writelines(json.dumps(r) + "\n" for r in R)
        cloud.finished()
        done.update((r["id"], r) for r in R)
        log("GitHub:", sum(bool(r.get("ok")) for r in R), "hands graded,", sum(not r.get("ok") for r in R), "could not be solved")
        ranking()
    J = [j for j in todo if j["id"] not in done and cloud.eligible(j)]
    reading = jobs.try_lock("reading")
    if reading:
        reading.close()
    if len(J) >= BATCH_MIN or J and reading:
        log("GitHub:", len(J), "hands sent to", cloud.submit(J), "machines")
    return bool(J) or not todo


def ranking():
    subprocess.run([sys.executable, str(ROOT / "scripts/leaderboard.py")], stdout=subprocess.DEVNULL)


def main():
    _lock = jobs.single_instance("solve")
    done = graded()
    count, said = collections.Counter(), 0.0
    pre, proc, J, seen, t_ref, github_from = None, None, [], None, 0.0, 0.0
    while True:
        if stamp() != seen and time.time() - t_ref > REFRESH_S or not J:
            seen, t_ref = stamp(), time.time()
            J = refresh()
            count.clear()
            for j in J:
                if done.get(j["id"], {}).get("ok"):
                    count.update(w["id"] for w in stars(j))
            random.Random(42).shuffle(J)        # which hands of a player come first is random
            cmd = [sys.executable, str(ROOT / "scripts/pushfold_queue.py")]                 # preflop all-ins: quick, cached
            if not cloud.settings():
                subprocess.run(cmd)
            elif pre is None or pre.poll() is not None:     # the reader never pauses now, so no waiting for a turn
                pre = subprocess.Popen(["/usr/bin/nice", "-n", "15"] + cmd + ["--beside-reader"],
                                       env=dict(os.environ, NUMBA_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1"))
            ranking()
        on = cloud.settings() if time.time() > github_from else None
        todo = [j for j in J if (j["id"] not in done or on and too_big_here(done[j["id"]])) and stars(j)]
        if on:
            try:
                for j in todo:                  # so that via_github sends the ones that were too big here
                    done.pop(j["id"], None)
                leave_it = via_github(todo, done)
            except Exception as e:
                log("GitHub: not reachable, solving here for 30 minutes:", str(e)[-200:])
                github_from, leave_it = time.time() + 1800, False
            if leave_it:
                with open(jobs.BACKLOG, "w") as f:
                    f.write("0")                # nothing for the reader to wait for
                if time.time() - said > 290:
                    said = time.time(); log("GitHub is solving;", len(todo), "hands open")
                time.sleep(60); continue
            todo = [j for j in todo if j["id"] not in done]
        with open(jobs.BACKLOG, "w") as f:
            f.write(str(len(todo)))
        if not todo:
            log("nothing to solve, waiting for new hands"); J = []; time.sleep(300); continue
        j = min(todo, key=lambda j: min((count[w["id"]], w["rank"]) for w in stars(j)))
        if proc is None or proc.poll() is not None:
            proc = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        mine = jobs.my_turn_to_solve()
        t = time.time()
        proc.stdin.write(json.dumps({**{k: v for k, v in j.items() if k != "meta"}, **LIMITS}) + "\n"); proc.stdin.flush()
        line = proc.stdout.readline()
        mine.close()
        if not line:
            log("solver stopped on", j["id"], "- restarting it"); r = dict(id=j["id"], ok=False, error="solver stopped")
            proc = None
        else:
            r = json.loads(line)
        r["meta"] = j["meta"]
        with open(OUT, "a") as f:
            f.write(json.dumps(r) + "\n")
        done[r["id"]] = r
        if r.get("ok"):
            count.update(w["id"] for w in stars(j))
        if len(done) % 25 == 0:
            ranking()
        log(len(todo) - 1, "left", r["id"], " & ".join(w["name"] for w in stars(j)), r.get("error") or f"{time.time() - t:.0f}s {r['iters']} it {r['exploitability_pct_pot']:.2f}% {r['mem_gb']:.1f}GB")


if __name__ == "__main__":
    main()
