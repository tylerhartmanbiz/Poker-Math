"""Batch driver: every downloaded stream -> observations -> verified hands; then delete the video.

Watches the prefetch folder, processes one video at a time with N extraction workers (chunks of the same
video in parallel), assembles hands with src.vision.assemble2, and records per-video stats. Videos whose
broadcast graphics the configured family can't read are logged as unsupported, never guessed.

Run in a Terminal tab:  ~/.venvs/pokermath/bin/python scripts/process_queue.py --workers 9
"""
import argparse, csv, glob, gzip, json, os, shutil, subprocess, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
from jobs import BACKLOG, VIDEO, YIELD, fresh, single_instance, wait_lock
import prefetch_videos as pf

WORK = Path(VIDEO)
HANDS = ROOT / "data/processed/hands_v2"
OBS = ROOT / "data/processed/video_obs"
LOG = ROOT / "data/processed/process_log.jsonl"


def catalog():
    return {r["id"]: r for r in csv.DictReader(open(ROOT / "data/raw/video_catalog/queue.csv"))}


def done_ids():
    ids = {p.stem for p in HANDS.glob("*.jsonl")}
    return ids | pf.processed()


def process(vid, meta, workers, py):
    t0 = time.time()
    video = WORK / f"{vid}.mp4"
    fam = meta.get("family", "ept")
    if fam != "ept":
        return dict(id=vid, status="unsupported_family", family=fam)
    r = subprocess.run([py, str(ROOT / "scripts/extract_video.py"), str(video), "--video-id", vid, "--family", fam,
                        "--work-dir", str(WORK), "--stage", "extract", "--probe", "--workers", str(workers), "--title", meta.get("title", "")],
                       capture_output=True, text=True)
    if r.returncode == 3:      # none of the sampled frames has graphics this reader knows
        video.unlink(missing_ok=True)
        return dict(id=vid, family=fam, year=meta.get("year"), title=meta.get("title"), hours=meta.get("hours"), frames=0,
                    frames_with_panel=0, hands=0, flop_pass=0, wall_s=round(time.time() - t0), status="unsupported_skin")
    obs_files = sorted(glob.glob(str(WORK / f"{vid}.obs*.jsonl")))
    obs_files = [f for f in obs_files if not f.endswith(".done")]
    if r.returncode != 0 or not obs_files:
        return dict(id=vid, status="extract_failed", err=f"exit {r.returncode}: " + (r.stderr or r.stdout or "")[-500:])
    OBS.mkdir(parents=True, exist_ok=True)
    gz = OBS / f"{vid}.obs.jsonl.gz"
    with gzip.open(gz, "wt") as g:
        for f in obs_files:
            g.write(open(f).read())
    from src.vision import assemble2 as A
    recs = A.assemble_file(str(gz), vid, meta.get("title", ""))
    n_rows = sum(1 for l in gzip.open(gz, "rt") if '"rows": [{' in l)
    n_frames = sum(1 for _ in gzip.open(gz, "rt"))
    stat = dict(id=vid, family=fam, year=meta.get("year"), title=meta.get("title"), hours=meta.get("hours"),
                frames=n_frames, frames_with_panel=n_rows, hands=len(recs),
                flop_pass=sum(1 for x in recs if x["checks"].get("flop", {}).get("status") == "pass"),
                wall_s=round(time.time() - t0))
    seats = [p for x in recs for p in x["players"].values()]
    stat["cards_known"] = round(sum(bool(p.get("hole")) for p in seats) / max(1, len(seats)), 2)
    if n_rows >= 50 and len(seats) >= 20 and stat["cards_known"] < 0.6:     # a layout with the cards somewhere else: keep the video
        stat["status"] = "cards_unread"
        (WORK / "cards_unread").mkdir(exist_ok=True)
        for f in glob.glob(str(WORK / f"{vid}.obs*")):
            os.remove(f)
        video.rename(WORK / "cards_unread" / video.name)
        return stat
    if n_rows < 50:  # graphics not recognised: a different skin than the configured one
        stat["status"] = "unsupported_skin"
    else:
        stat["status"] = "ok"
        HANDS.mkdir(parents=True, exist_ok=True)
        tmp = HANDS / f"{vid}.jsonl.tmp"
        with open(tmp, "w") as f:
            for x in recs:
                f.write(json.dumps(x) + "\n")
        os.replace(tmp, HANDS / f"{vid}.jsonl")
    for f in glob.glob(str(WORK / f"{vid}.obs*")):
        os.remove(f)
    video.unlink(missing_ok=True)
    return stat


def solver_first(meta, limit=300):
    """Reading and solving share the machine. After the top events (tiers 0-1) the reader waits while many hands are unsolved."""
    return pf.tier(meta) >= 2 and fresh(BACKLOG, 2400) and int(open(BACKLOG).read() or 0) > limit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=9)
    a = ap.parse_args()
    _lock = single_instance("extract")
    py = sys.executable
    cat = catalog()
    while True:
        done = done_ids()
        todo = [p for p in sorted(WORK.glob("*.mp4"), key=lambda p: (pf.priority(cat[p.stem]) if p.stem in cat else (99,), p.stem))
                if not p.name.endswith(".tmp.mp4") and p.stem not in done]
        if not todo:
            time.sleep(60); continue
        vid = todo[0].stem
        if vid in cat and solver_first(cat[vid]):
            open(YIELD, "w").close()
            time.sleep(60); continue
        print(time.strftime("%m-%d %H:%M"), "process", vid, cat.get(vid, {}).get("title", "")[:70], flush=True)
        reading = wait_lock("reading")
        wait_lock("solving").close()            # let the hand in progress finish
        st = process(vid, cat.get(vid, {}), a.workers, py)
        reading.close()
        st["done_at"] = round(time.time())
        with open(LOG, "a") as f:
            f.write(json.dumps(st) + "\n")
        print(time.strftime("%m-%d %H:%M"), st.get("status"), "hands", st.get("hands"), "flop_pass", st.get("flop_pass"),
              "wall", st.get("wall_s"), flush=True)
        if st["status"] == "extract_failed":        # perhaps the computer's fault, not the video's: wait before the next try
            print(st.get("err"), flush=True)
            time.sleep(600)


if __name__ == "__main__":
    main()
