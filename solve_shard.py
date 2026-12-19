"""Solve every n-th hand of batch/jobs.jsonl.gz and write results/shard_<i>.jsonl, one line per hand."""
import gzip, json, os, subprocess, sys, time

shard, of = int(sys.argv[1]), int(sys.argv[2])
START, STOP_AFTER = time.time(), 5 * 3600        # leave room before the 6-hour job limit; what is left goes into the next batch
jobs = [json.loads(l) for l in gzip.open("batch/jobs.jsonl.gz", "rt")][shard::of]
os.makedirs("results", exist_ok=True)
proc = None
with open(f"results/shard_{shard}.jsonl", "w") as out:
    for k, j in enumerate(jobs):
        if time.time() - START > STOP_AFTER:
            print("out of time,", len(jobs) - k, "hands left"); break
        if proc is None or proc.poll() is not None:
            proc = subprocess.Popen(["bin/gto-grade"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
        t = time.time()
        proc.stdin.write(json.dumps(j) + "\n"); proc.stdin.flush()
        line = proc.stdout.readline()
        if line:
            r = json.loads(line)
        else:
            r, proc = dict(id=j["id"], ok=False, error="solver stopped"), None
        out.write(json.dumps(r) + "\n"); out.flush()
        print(f"{k + 1}/{len(jobs)} {r['id']} {time.time() - t:.0f}s {r.get('iters')} it {r.get('exploitability_pct_pot')} % {r.get('error') or ''}", flush=True)
