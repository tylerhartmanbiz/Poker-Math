"""Resumable driver for tournament spots (data/processed/tour_spots.jsonl) -> results/tour_graded_<wk>.jsonl.

Same solver settings as the Pluribus study (gto-grade). Jobs are processed in a fixed random order so a
partial run is an unbiased sample; already-graded ids are skipped, so it can be stopped/restarted any time.
Usage: python scripts/run_tour_solver.py [WORKER NWORKERS]
"""
import json, os, random, subprocess, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BIN = os.environ.get("GTO_GRADE", str(Path.home() / ".cache/gto-grade-target/release/gto-grade"))
wk, nw = (int(sys.argv[1]), int(sys.argv[2])) if len(sys.argv) > 2 else (0, 1)
out_path = ROOT / f"results/tour_graded_{wk}.jsonl"
done = set()
for fp in (ROOT / "results").glob("tour_graded*.jsonl"):
    for l in fp.open():
        try:
            done.add(json.loads(l)["id"])
        except Exception:
            pass
jobs = [json.loads(l) for l in open(ROOT / "data/processed/tour_spots.jsonl")]
random.Random(42).shuffle(jobs)
todo = [j for k, j in enumerate(jobs) if k % nw == wk and j["id"] not in done]
print(f"{len(done)} done, {len(todo)} to go", flush=True)
proc = subprocess.Popen([BIN], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
with out_path.open("a") as f:
    for k, j in enumerate(todo):
        meta = j.pop("meta")
        proc.stdin.write(json.dumps(j) + "\n"); proc.stdin.flush()
        res = json.loads(proc.stdout.readline())
        res["meta"] = meta
        f.write(json.dumps(res) + "\n"); f.flush()
        if k % 10 == 0:
            print(k, res["id"], res.get("error"), res.get("solve_ms"), flush=True)
proc.stdin.close()
