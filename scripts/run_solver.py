"""Resumable driver: feeds spots to the gto-grade solver in a fixed random order.

Usage: python scripts/run_solver.py WORKER NWORKERS   (e.g. 0 3, 1 3, 2 3)
Appends to results/solves.jsonl; already-solved ids are skipped, so it can be
stopped and restarted at any time. Random order => partial results are an
unbiased sample of all heads-up flops.
"""
import json, random, subprocess, sys, os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = os.environ.get("GTO_GRADE", str(Path.home() / ".cache/gto-grade-target/release/gto-grade"))
wk, nw = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
out_path = ROOT / f"results/solves_{wk}.jsonl"
done = set()
for fp in (ROOT / "results").glob("solves*.jsonl"):
    for l in fp.open():
        try:
            done.add(json.loads(l)["id"])
        except Exception:
            pass
jobs = [json.loads(l) for l in open(ROOT / "data/processed/spots.jsonl")]
random.Random(42).shuffle(jobs)
todo = [j for k, j in enumerate(jobs) if k % nw == wk and j["id"] not in done]
print(f"{len(done)} done, {len(todo)} to go", flush=True)
proc = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
with out_path.open("a") as f:
    for k, j in enumerate(todo):
        meta = j.pop("meta")
        proc.stdin.write(json.dumps(j) + "\n")
        proc.stdin.flush()
        res = json.loads(proc.stdout.readline())
        res["meta"] = meta
        f.write(json.dumps(res) + "\n")
        f.flush()
        if k % 10 == 0:
            print(k, res["id"], res.get("error"), res.get("solve_ms"), flush=True)
proc.stdin.close()
