"""Hourly check that the long-running jobs are alive and advancing; restarts them when they are not.

Run by launchd (com.pokermath.watchdog): every hour, at login, and on wake if an hour was slept through.
Uses no AI. A job counts as stuck only after STUCK_S of *awake* time without progress (macOS time.monotonic
does not advance during sleep), and only processes this script started are ever stopped.

  python3 scripts/watchdog.py            check and repair
  python3 scripts/watchdog.py --status   report only
"""
import glob, json, os, signal, subprocess, sys, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "scripts"))
from jobs import LOGS, STATE, VIDEO, YIELD, fresh, single_instance, try_lock

STATE_FILE = os.path.join(STATE, "watchdog.json")
STUCK_S = 50 * 60
# The jobs run from a folder outside iCloud, because macOS offloads iCloud files when the disk fills up and background
# jobs then cannot open them. The project folder in iCloud gets a copy of everything new each hour.
ICLOUD = os.path.expanduser("~/Library/Mobile Documents/com~apple~CloudDocs/Code/Poker-Math")
VENV_PY = os.path.expanduser("~/.venvs/pokermath/bin/python")
JOBS = {
    "prefetch": ["/opt/homebrew/bin/python3", "-u", os.path.join(ROOT, "scripts/prefetch_videos.py")],
    "extract": [VENV_PY, "-u", os.path.join(ROOT, "scripts/process_queue.py"), "--workers", "9"],
    "solve": [VENV_PY, "-u", os.path.join(ROOT, "scripts/solve_queue.py")],
}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M')} {msg}"
    print(line, flush=True)
    with open(os.path.join(LOGS, "watchdog.log"), "a") as f:
        f.write(line + "\n")


def running(name):
    fh = try_lock(name)
    if fh:
        fh.close()
    return fh is None


def size(pattern):
    return sum(os.path.getsize(f) for f in glob.glob(pattern) if os.path.exists(f))


def signature(name):
    """A value that changes while the job has work and advances; None when it is legitimately idle."""
    if name == "prefetch":                       # waiting out a back-off or a gap is not being stuck
        busy = glob.glob(os.path.join(VIDEO, "*.tmp.mp4*"))
        return size(os.path.join(VIDEO, "*.tmp.mp4*")) if busy else None
    if name == "solve":                          # it writes a log line at least every 5 minutes, solving or waiting
        return size(os.path.join(LOGS, "solve.log"))
    if fresh(YIELD, 300):                        # the reader is letting the solver go first
        return None
    waiting = [f for f in glob.glob(os.path.join(VIDEO, "*.mp4")) if not f.endswith(".tmp.mp4")]
    if not waiting:
        return None
    return [size(os.path.join(VIDEO, "*.obs*")), size(os.path.join(ROOT, "data/processed/process_log.jsonl"))]


def members(pgid):
    """Commands of the live (non-zombie) processes in a process group."""
    out = subprocess.run(["ps", "-axo", "pgid=,stat=,command="], capture_output=True, text=True).stdout
    rows = [l.split(None, 2) for l in out.splitlines()]
    return [r[2] for r in rows if len(r) == 3 and r[0] == str(pgid) and not r[1].startswith("Z")]


def stop_group(pgid):
    """Stop leftovers of a job this script started, after checking the group is still ours."""
    if not any(ROOT in c or VIDEO in c for c in members(pgid)):
        return
    for sig in (signal.SIGTERM, signal.SIGKILL):
        try:
            os.killpg(pgid, sig)
        except (ProcessLookupError, PermissionError):   # macOS answers EPERM when only zombies are left
            pass
        for _ in range(50):
            if not members(pgid):
                return
            time.sleep(0.1)
    log(f"process group {pgid} could not be stopped")


def start(name):
    env = dict(os.environ, PATH="/opt/homebrew/bin:/usr/bin:/bin:/usr/sbin:/sbin")
    with open(os.path.join(LOGS, f"{name}.log"), "a") as out:
        # caffeinate -s: no idle sleep while the job runs, on mains power only; nice: apps in use go first
        p = subprocess.Popen(["/usr/bin/caffeinate", "-s", "/usr/bin/nice", "-n", "5"] + JOBS[name], cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                             stdout=out, stderr=out, start_new_session=True)
    return p.pid


def copy_to_icloud():
    if os.path.realpath(ROOT) == os.path.realpath(ICLOUD) or not os.path.isdir(ICLOUD):
        return
    try:
        r = subprocess.run(["/usr/bin/rsync", "-a", "--update", "--exclude", ".git", "--exclude", "__pycache__", "--exclude", "*.tmp", "--exclude", ".DS_Store",
                            ROOT + "/", ICLOUD + "/"], capture_output=True, text=True, timeout=900)
        log("copy to iCloud: " + ("ok" if r.returncode == 0 else f"FAILED {r.stderr.strip()[-200:]}"))
    except subprocess.TimeoutExpired:
        log("copy to iCloud: FAILED (took over 15 minutes)")


def main():
    if "--status" in sys.argv:
        for n in JOBS:
            print(n, "running" if running(n) else "NOT running")
        return
    _lock = single_instance("watchdog")
    try:
        state = json.load(open(STATE_FILE))
    except Exception:
        state = {}
    now = time.monotonic()
    for name in JOBS:
        s = state.setdefault(name, {})
        sig, alive = signature(name), running(name)
        if sig is None or sig != s.get("sig") or now < s.get("mono", 0):
            s.update(sig=sig, mono=now)
        stuck = alive and sig is not None and now - s["mono"] >= STUCK_S
        if alive and not stuck:
            log(f"{name}: ok")
            continue
        if stuck and not s.get("pgid"):
            log(f"{name}: stuck, but not started by the watchdog - left alone")
            continue
        if s.get("pgid"):
            stop_group(s["pgid"])
        s.update(pgid=start(name), sig=None, mono=now)
        for _ in range(100):
            if running(name):
                break
            time.sleep(0.1)
        log(f"{name}: {'stuck' if stuck else 'not running'} -> restarted, {'ok' if running(name) else 'FAILED TO START'}")
    state["last_check"] = time.time()
    with open(STATE_FILE + ".tmp", "w") as f:
        json.dump(state, f)
    os.replace(STATE_FILE + ".tmp", STATE_FILE)
    copy_to_icloud()


if __name__ == "__main__":
    main()
