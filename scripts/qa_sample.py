#!/usr/bin/env python
"""Manual-QA helper: pick N random verified hands and write a contact sheet of cropped frames (panel + board/pot) per hand.
  python scripts/qa_sample.py data/processed/video_hands/<id>.jsonl <video.mp4> --n 5 --out <dir>
Only crops are written (small); read each sheet and compare with the printed record."""
import argparse, json, random, subprocess, sys
from pathlib import Path
import numpy as np, cv2

W, H = 1280, 720


def grab(video, t):
    p = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{t:.2f}", "-i", str(video), "-frames:v", "1", "-f", "rawvideo", "-pix_fmt", "bgr24", "-"], capture_output=True)
    return np.frombuffer(p.stdout, np.uint8).reshape(H, W, 3) if len(p.stdout) == W * H * 3 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jsonl"); ap.add_argument("video"); ap.add_argument("--n", type=int, default=5)
    ap.add_argument("--seed", type=int, default=7); ap.add_argument("--out", required=True)
    ap.add_argument("--which", default="verified", choices=["verified", "all"])
    a = ap.parse_args()
    recs = [json.loads(l) for l in open(a.jsonl)]
    pool = [r for r in recs if r["validation"]["verified"]] if a.which == "verified" else recs
    random.Random(a.seed).shuffle(pool)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    for r in pool[:a.n]:
        t0, t1 = r["timestamp_start"], r["timestamp_end"]
        # three times: first third, middle, last quarter of the hand (where overlay is present)
        ts = [t0 + (t1 - t0) * f for f in (0.25, 0.55, 0.9)]
        tiles = []
        for t in ts:
            fr = grab(a.video, t)
            if fr is None:
                continue
            panel = fr[85:665, 60:310]
            board = fr[540:665, 940:1230]
            board = cv2.resize(board, (250, int(125 * 250 / 290)))
            tiles.append(np.vstack([panel, board]))
        if tiles:
            sheet = np.hstack(tiles)
            cv2.imwrite(str(out / f"{r['hand_id']}.png"), sheet)
        print(json.dumps({k: r[k] for k in ("hand_id", "timestamp_start", "timestamp_end", "board", "results")}),
              [(p["name"], p["position"], p["hole"], p["stack_start"]) for p in r["players"]],
              [(x["street"], x["player"], x["action"], x["amount"]) for x in r["actions"]], r["pots"], "ts_sampled", [round(t, 1) for t in ts])


if __name__ == "__main__":
    main()
