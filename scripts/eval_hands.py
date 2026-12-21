#!/usr/bin/env python
"""Summarise extraction quality for a video: counts, equity-check card accuracy, pot-check pass rate, OCR-vs-template rank agreement."""
import argparse, collections, gzip, json, re, sys
from pathlib import Path

RX = re.compile(r"^(10|[2-9JQKA])")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("video_id"); ap.add_argument("--dir", default="data/processed/video_hands")
    a = ap.parse_args()
    d = Path(a.dir)
    recs = [json.loads(l) for l in open(d / f"{a.video_id}.jsonl")]
    V = lambda r: r["validation"]
    out = {}
    out["hands_total"] = len(recs)
    out["hands_verified"] = sum(V(r)["verified"] for r in recs)
    out["hands_complete"] = sum(V(r)["complete"] for r in recs)
    out["hands_with_>=2_holes"] = sum(r["n_holes_known"] >= 2 for r in recs)
    out["cards_unique_rate"] = sum(V(r)["cards_unique"] for r in recs) / max(1, len(recs))
    chk = [V(r)["equity_check"] for r in recs if V(r)["equity_check"]["n_checks"]]
    n = sum(c["n_checks"] for c in chk); p = sum(c["n_pass"] for c in chk); ps = sum(c["n_pass_strict_board"] for c in chk)
    out["equity_checks"] = dict(hands=len(chk), snapshots=n, snapshots_pass=p, snapshot_accuracy=p / n if n else None,
                                snapshots_pass_with_current_board=ps, hands_pass=sum(c["status"] == "pass" for c in chk))
    pc = [V(r)["pot_check"] for r in recs if V(r)["pot_check"]["n_checks"]]
    out["pot_checks"] = dict(hands_checked=len(pc), hands_pass=sum(c["status"] == "pass" for c in pc),
                             actions_checked=sum(c["n_checks"] for c in pc), actions_failed=sum(c["n_fail"] for c in pc),
                             action_pass_rate=1 - sum(c["n_fail"] for c in pc) / max(1, sum(c["n_checks"] for c in pc)))
    # OCR vs template rank agreement (independent readers)
    ag = tot = 0
    conf = collections.Counter()
    obsf = d / f"{a.video_id}.obs.jsonl.gz"
    if obsf.exists():
        for l in gzip.open(obsf, "rt"):
            o = json.loads(l)
            if o.get("kind") != "obs":
                continue
            for r in o["rows"]:
                for c, tk in zip(r.get("cards") or [], r.get("card_tok") or []):
                    if not c or not tk:
                        continue
                    m = RX.match(tk.upper().replace("O", "0").replace("I", "1"))
                    if not m:
                        continue
                    rk = "T" if m.group(1) == "10" else m.group(1)
                    tot += 1
                    if rk == c[0]:
                        ag += 1
                    else:
                        conf[(rk, c[0])] += 1
    out["ocr_vs_template_rank"] = dict(compared=tot, agree=ag, rate=ag / tot if tot else None, top_disagreements=conf.most_common(6))
    print(json.dumps(out, indent=1))
    json.dump(out, open(d / f"{a.video_id}.eval.json", "w"), indent=1)


if __name__ == "__main__":
    main()
