"""Solve hands on GitHub's free machines for public repositories (branch `solver-jobs`, workflow `solve.yml`).

One batch at a time: submit() pushes the hands without player names, collect() fetches the grades once the run is over and
puts the names back. A hand that comes back without a result is sent again; after TRIES times it is left to this computer.
Settings: ~/.cache/pokermath/cloud.json, e.g. {"on": true, "os": "ubuntu-24.04-arm", "machines": 16}
"""
import collections, glob, gzip, json, os, shutil, subprocess, tempfile, time

from jobs import STATE

REPO = "tylerhartmanbiz/Poker-Math"
BRANCH = "solver-jobs"
TREE = os.path.expanduser("~/.local/share/pokermath/solver-jobs")       # a checkout of the branch
SETTINGS, BATCH, TRIED = (os.path.join(STATE, f) for f in ("cloud.json", "cloud_batch.json", "cloud_tried.json"))
LIMITS = dict(max_mem_gb=10, max_secs=5400, max_iter=600)               # slower machines, so more time; the accuracy target is the same
TRIES, GIVE_UP_S = 2, 12 * 3600


def load(path, default):
    try:
        return json.load(open(path))
    except (OSError, ValueError):
        return default


def save(path, x):
    with open(path + ".tmp", "w") as f:
        json.dump(x, f)
    os.replace(path + ".tmp", path)


def settings():
    s = load(SETTINGS, {})
    return s if s.get("on") else None


def sh(*a, cwd=TREE, timeout=300):
    r = subprocess.run(a, cwd=cwd, capture_output=True, text=True, timeout=timeout, env=dict(os.environ, GIT_TERMINAL_PROMPT="0", GH_PROMPT_DISABLED="1"))
    if r.returncode:
        raise RuntimeError(f"{' '.join(a[:3])}: {(r.stderr or r.stdout).strip()[-300:]}")
    return r.stdout.strip()


def eligible(j):
    return load(TRIED, {}).get(j["id"], 0) < TRIES


def pending():
    return load(BATCH, None)


def submit(J):
    """Push a batch; returns the number of machines it runs on."""
    s = settings()
    n = min(s.get("machines", 16), max(1, len(J) // 8))
    with gzip.open(os.path.join(TREE, "batch/jobs.jsonl.gz"), "wt") as f:
        for j in J:
            f.write(json.dumps({**{k: v for k, v in j.items() if k != "meta"}, **LIMITS}) + "\n")
    name = time.strftime("%Y-%m-%d %H:%M")
    with open(os.path.join(TREE, "batch/config.json"), "w") as f:
        json.dump(dict(name=name, systems=[s["os"]], shards=[dict(os=s["os"], shard=i, of=n) for i in range(n)]), f)
    sh("git", "add", "batch")
    sh("git", "commit", "-q", "-m", f"Batch {name}: {len(J)} hands\n\nCo-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>")
    sha = sh("git", "rev-parse", "HEAD")
    # noted before the push: after a crash in between, collect() finds out whether the batch got there
    save(BATCH, dict(sha=sha, at=time.time(), machines=n, meta={j["id"]: j["meta"] for j in J}))
    sh("git", "push", "-q", "origin", BRANCH, timeout=600)
    return n


def collect():
    """None while the batch is being solved, else its grades with the names put back (possibly fewer than were sent)."""
    b = pending()
    age = time.time() - b["at"]
    runs = json.loads(sh("gh", "api", f"repos/{REPO}/actions/runs?head_sha={b['sha']}"))["workflow_runs"]
    if not runs and age < 1800 or runs and runs[0]["status"] != "completed" and age < GIVE_UP_S:
        return None
    out = {}
    if runs:
        tmp = tempfile.mkdtemp(prefix="solver-results-")
        try:
            arts = json.loads(sh("gh", "api", f"repos/{REPO}/actions/runs/{runs[0]['id']}/artifacts?per_page=100"))["artifacts"]
            if any(a["name"].startswith("results-") for a in arts):
                sh("gh", "run", "download", str(runs[0]["id"]), "-R", REPO, "-D", tmp, "-p", "results-*", timeout=900)
            for fp in glob.glob(tmp + "/**/*.jsonl", recursive=True):
                for l in open(fp):
                    try:
                        r = json.loads(l)
                    except ValueError:
                        continue
                    if r.get("id") in b["meta"]:
                        out[r["id"]] = {**r, "meta": b["meta"][r["id"]], "solved_on": "github"}
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
    tried = load(TRIED, {})
    for i in b["meta"] if runs else []:         # a batch that never got there does not count as a try
        if i not in out:
            tried[i] = tried.get(i, 0) + 1
    save(TRIED, tried)
    return list(out.values())


def finished():
    """Call once the grades are safely on disk."""
    os.remove(BATCH)
