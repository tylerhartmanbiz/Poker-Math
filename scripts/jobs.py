"""Shared paths and the single-instance lock used by the long-running jobs and scripts/watchdog.py."""
import fcntl, os, sys, time

STATE = os.path.expanduser("~/.cache/pokermath")      # survives reboots, outside iCloud
VIDEO = os.path.join(STATE, "video")
LOGS = os.path.join(STATE, "logs")
for _d in (VIDEO, LOGS):
    os.makedirs(_d, exist_ok=True)


BACKLOG = os.path.join(STATE, "solve_backlog")        # written by the solver before every hand: hands waiting
YIELD = os.path.join(STATE, "extract_yields")         # touched by the reader every minute while it lets the solver go first


def fresh(path, seconds):
    return os.path.exists(path) and time.time() - os.path.getmtime(path) < seconds


def try_lock(name):
    """Return an open, locked file, or None if another process holds the lock. Released when the process ends."""
    fh = open(os.path.join(STATE, f"{name}.lock"), "a")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return fh
    except BlockingIOError:
        fh.close()
        return None


def wait_lock(name, note=None):
    """Like try_lock, but waits for it; calls `note` every 5 minutes meanwhile."""
    t = time.time()
    while True:
        fh = try_lock(name)
        if fh:
            return fh
        time.sleep(0.5)
        if note and time.time() - t > 300:
            t = time.time(); note()


# The reader and the solver take turns: side by side a large hand took 6-10 times as long as alone.
# "reading" is held for a whole video, "solving" for one hand; the reader goes first once the current hand is done.
def still_waiting():
    """The solver's note while it waits: keeps its log moving and its count of waiting hands current."""
    print(time.strftime("%m-%d %H:%M"), "waiting while a video is read", flush=True)
    if os.path.exists(BACKLOG):
        os.utime(BACKLOG)


def my_turn_to_solve(note=still_waiting):
    while True:
        wait_lock("reading", note).close()
        mine = wait_lock("solving")
        r = try_lock("reading")
        if r:
            r.close()
            return mine
        mine.close()


def single_instance(name):
    fh = try_lock(name)
    if fh is None:
        sys.exit(f"{name} is already running")
    return fh
