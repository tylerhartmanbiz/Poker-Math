"""Rebuild data/processed/hands_v2 from the saved observations, after the hand assembler has improved. No video needed."""
import glob, json, os, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vision import assemble2 as A

recs = {r["id"]: r for r in map(json.loads, open(ROOT / "data/processed/process_log.jsonl"))}
n = 0
for gz in sorted(glob.glob(str(ROOT / "data/processed/video_obs/*.obs.jsonl.gz"))):
    vid = os.path.basename(gz).split(".")[0]
    if recs.get(vid, {}).get("status") != "ok":
        continue
    hands = A.assemble_file(gz, vid, recs[vid].get("title") or "")
    out = ROOT / f"data/processed/hands_v2/{vid}.jsonl"
    with open(f"{out}.tmp", "w") as f:
        f.writelines(json.dumps(h) + "\n" for h in hands)
    os.replace(f"{out}.tmp", out)
    n += len(hands)
print(n, "hands rebuilt")
