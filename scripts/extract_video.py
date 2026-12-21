#!/usr/bin/env python
"""YouTube poker livestream -> verified hand histories (broadcast-graphics OCR).

  python scripts/extract_video.py https://www.youtube.com/watch?v=sKxI_mLZL9g --family ept
  python scripts/extract_video.py /path/video.mp4 --video-id X --title "..." --stage assemble

Stages: download -> extract (per-frame observations, parallel chunks, resumable) -> assemble (hands + validation) -> JSONL.
Large media only goes to --work-dir (never the repo); the video is deleted afterwards unless --keep.
"""
import argparse, gzip, importlib, json, multiprocessing as mp, os, re, shutil, subprocess, sys, time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEFAULT_WORK = Path.home() / ".cache/pokermath/video"
OUT_DIR = ROOT / "data" / "processed" / "video_hands"


def vid_of(src):
    m = re.search(r"(?:v=|youtu\.be/)([\w-]{11})", src)
    return m.group(1) if m else Path(src).stem


def download(url, work, vid):
    path = work / f"{vid}.mp4"
    if path.exists():
        return path, None
    t = time.time()
    # format 232 = 720p avc1 HLS (the https DASH 136 currently 403s); fall back to any 720p avc1 / best <=720p
    fmts = ["232", "bv*[height=720][vcodec^=avc1]", "bv*[height<=720]"]
    for f in fmts:
        r = subprocess.run(["yt-dlp", "-f", f, "-N", "8", "--no-progress", "-o", str(work / f"{vid}.%(ext)s"), url], capture_output=True, text=True)
        if r.returncode == 0 and path.exists():
            break
    else:
        raise SystemExit("download failed:\n" + r.stderr[-800:])
    el = time.time() - t
    return path, dict(seconds=el, mb=path.stat().st_size / 1e6, mb_per_s=path.stat().st_size / 1e6 / el)


def duration(path):
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)], capture_output=True, text=True).stdout
    return float(out.strip())


def _chunk(args):
    family, video, a, b, out, fps, shift, hw = args
    cv2.setNumThreads(1)
    from src.vision import cards as C
    from src.vision.extract import Extractor
    cfg = importlib.import_module(f"src.vision.config_{family}")
    if os.path.exists(out + ".done"):
        return out, None
    if os.path.exists(out):
        os.remove(out)
    ex = Extractor(cfg, C.CardClassifier(getattr(cfg, 'TEMPLATES', C.TEMPLATE_PATH)))
    st = ex.run(video, out, a, b, fps, shift=shift, hw=hw)
    open(out + ".done", "w").write(json.dumps(st))
    return out, st


SHIFTS = (0, 3)  # 0 = almost every broadcast; 3 = e.g. EPT Monte-Carlo 2023 Super High Roller
MAX_GAPS = 0.3   # good broadcasts have 0-8% boards with gaps, a wrong shift about 90%
MIN_BOARDS = 200
PROBES = 240     # a panel on screen 5% of the time would be missed with probability 0.95**240 = 0.000005


REAL_BOARDS = [[True] * n + [False] * (5 - n) for n in (3, 4, 5)]


def note(vid, *msg):
    """The batch driver keeps no output of this script, so what it decided goes to a log of its own."""
    print(*msg, flush=True)
    log = Path.home() / ".cache/pokermath/logs/extract_detail.log"
    if log.parent.is_dir():
        with open(log, "a") as f:
            print(time.strftime("%m-%d %H:%M"), vid, *msg, file=f)


def _probe(args):
    """What is readable at this moment of the video for each vertical shift of the overlay (px): {shift: (real board 0/1, cards)}.

    A real board is a flop, turn or river without gaps. Hole cards do not settle the shift: their crop has room to spare, and
    EPT Barcelona 2023 day 6 read more of them at the wrong shift (468 v 294) where not one board was real (0 v 51)."""
    family, video, t = args
    cv2.setNumThreads(1)
    from src.vision import cards as C, panel as P
    from src.vision.frames import iter_frames
    cfg = importlib.import_module(f"src.vision.config_{family}")
    clf = C.CardClassifier(getattr(cfg, "TEMPLATES", C.TEMPLATE_PATH))
    skins = [sk for sk in cfg.SKINS.values() if "text" in sk]
    for _, fr in iter_frames(video, t, t + 0.5, fps=2.0):
        n = {}
        for s in SHIFTS:
            f = fr[s:]
            cards = real = 0
            for sk in skins:
                for k in range(P.count_rows(f, sk)):
                    top = sk["row_bottom_top"] - sk["row_pitch"] * k
                    if all(clf.classify(C.glyphs(f[top + dy:top + dy + ch, cx:cx + cw]))[0] for cx, dy, cw, ch in sk["cards"]):
                        cards += 2
            if cards and P.pot_present(f, skins[0]):
                slots, _ = P.read_board(f, skins[0], P.bar_present(f, skins[0]["side_bar"]), clf)
                board = [bool(c) for c, _ in slots]
                cards += sum(board)
                real = int(board in REAL_BOARDS)
            n[s] = (real, cards)
        return n
    return {}


def board_gaps(obs_files):
    """(frames showing community cards, share of them that cannot be a real board, such as a turn card without a flop)."""
    shown = gaps = 0
    for p in obs_files:
        for line in open(p):
            o = json.loads(line)
            if o.get("kind") == "obs" and any(o.get("board") or []):
                cards = [bool(c) for c in o["board"]]
                shown += 1
                gaps += cards not in REAL_BOARDS
    return shown, gaps / max(1, shown)


def extract(family, video, work, vid, fps, workers, start, end, probe=False):
    dur = duration(video)
    end = min(end or dur, dur)
    # chunks of ~20 min handed out as workers free up, so none sits idle while the busiest part finishes
    n = max(1, workers, round((end - start) / 1200))
    cuts = [round((start + i * (end - start) / n) * 2) / 2 for i in range(n)] + [end]   # on the sampling grid
    t, shift = time.time(), 0
    second = work / f"{vid}.obs.second"      # exists from the start of a second reading: after an interruption carry on at its shift
    with mp.get_context("spawn").Pool(max(1, workers)) as pool:
        if probe and second.exists():
            shift = int(second.read_text())
        elif probe:
            hits = pool.map(_probe, [(family, str(video), start + (k + .5) * (end - start) / PROBES) for k in range(PROBES)])
            votes = [tuple(sum(h.get(dy, (0, 0))[i] for h in hits) for i in (0, 1)) for dy in SHIFTS]     # real boards decide, then cards
            if not any(cards for _, cards in votes):
                return None, time.time() - t, end - start
            shift = SHIFTS[votes.index(max(votes))]          # a tie goes to 0
            note(vid, "overlay shift", shift, "(real boards, cards) at", dict(zip(SHIFTS, votes)))

        def read(shift):
            jobs = [(family, str(video), cuts[i], min(end, cuts[i + 1] + 30),          # 30 s overlap, de-duplicated in assembly
                     str(work / f"{vid}.obs{i:03d}of{n:03d}.jsonl"), fps, shift, True) for i in range(n)]
            pool.map(_chunk, jobs, chunksize=1)
            return [j[4] for j in jobs]

        files = read(shift)
        if probe and not second.exists():       # the boards themselves show a wrong shift: then read the video again at the other one, keep the better
            shown, gaps = board_gaps(files)
            if shown >= MIN_BOARDS and gaps > MAX_GAPS:
                note(vid, f"{gaps:.0%} of the boards have gaps at shift {shift}, reading again")
                other = next(dy for dy in SHIFTS if dy != shift)
                for f in files:
                    os.replace(f, f + ".first"); os.remove(f + ".done")
                second.write_text(str(other))
                read(other)
                again = board_gaps(files)
                note(vid, f"second reading: {again[1]:.0%} of {again[0]} with gaps")
                for f in files:
                    if again[0] < shown / 2 or again[1] >= gaps:
                        os.replace(f + ".first", f)
                    else:
                        os.remove(f + ".first")
    return files, time.time() - t, end - start


def assemble(family, obs_files, vid, title, out_path):
    from src.vision import hands as H
    cfg = importlib.import_module(f"src.vision.config_{family}")
    ev = H.load_obs(obs_files)
    obs = H.stabilise_pots([e for e in ev if e["kind"] == "obs"])
    allev = sorted(obs + [e for e in ev if e["kind"] == "idle"], key=lambda e: e["t"])
    segs = H.segment(allev, cfg.IDLE_GAP_NEW_HAND)
    fn = H.fullnames_from_fullscreen(ev)
    recs = []
    for h in segs:
        r = H.assemble(vid, title, h, len(recs), cfg, fn)
        if r["players"] or r["board"]["flop"]:       # skip pure overlay noise (no player rows, no board)
            recs.append(r)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".jsonl.tmp")          # a finished video is signalled only by the final file appearing
    with open(tmp, "w") as f:
        for r in recs:
            f.write(json.dumps(r) + "\n")
    os.replace(tmp, out_path)
    return recs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source"); ap.add_argument("--family", default="ept")
    ap.add_argument("--video-id"); ap.add_argument("--title", default=None)
    ap.add_argument("--work-dir", default=str(DEFAULT_WORK)); ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--fps", type=float, default=2.0); ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--start", type=float, default=0.0); ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--stage", choices=["all", "extract", "assemble"], default="all")
    ap.add_argument("--probe", action="store_true", help="stop at once (exit 3) if no sampled frame has readable graphics")
    ap.add_argument("--keep", action="store_true", help="keep the downloaded video")
    a = ap.parse_args()
    work = Path(a.work_dir); work.mkdir(parents=True, exist_ok=True)
    if str(work.resolve()).startswith(str(ROOT)):
        raise SystemExit("work-dir must be outside the repo")
    vid = a.video_id or vid_of(a.source)
    is_url = a.source.startswith("http")
    title = a.title
    if title is None and is_url:
        title = subprocess.run(["yt-dlp", "--print", "title", a.source], capture_output=True, text=True).stdout.strip() or None
    stats = {}
    video = Path(a.source) if not is_url else work / f"{vid}.mp4"
    if a.stage in ("all", "extract"):
        if is_url:
            video, dl = download(a.source, work, vid)
            stats["download"] = dl
        obs_files, wall, covered = extract(a.family, video, work, vid, a.fps, a.workers, a.start, a.end, a.probe)
        if obs_files is None:
            print("no readable graphics found"); sys.exit(3)
        stats["extract"] = dict(wall_s=wall, video_s=covered, speed_x_realtime=covered / wall,
                                video_hours_per_wall_hour=covered / wall)
    else:
        obs_files = sorted(str(p) for p in work.glob(f"{vid}.obs*.jsonl"))
    if a.stage in ("all", "assemble"):
        recs = assemble(a.family, obs_files, vid, title, Path(a.out_dir) / f"{vid}.jsonl")
        v = [r for r in recs if r["validation"]["verified"]]
        stats["hands_total"], stats["hands_verified"] = len(recs), len(v)
        with gzip.open(Path(a.out_dir) / f"{vid}.obs.jsonl.gz", "wt") as g:
            for p in obs_files:
                g.write(open(p).read())
    (Path(a.out_dir)).mkdir(parents=True, exist_ok=True)
    json.dump(stats, open(Path(a.out_dir) / f"{vid}.stats.json", "w"), indent=1, default=str)
    print(json.dumps(stats, indent=1, default=str))
    if is_url and not a.keep and a.stage == "all" and video.exists():
        video.unlink()
        print("deleted", video)


if __name__ == "__main__":
    main()
