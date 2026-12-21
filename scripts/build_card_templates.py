#!/usr/bin/env python
"""Bootstrap card templates from the video itself.
Pass 1 (collect): sample frames, store (rank bitmap, suit bitmap, colour, OCR rank) for every card on screen.
Pass 2 (build):   clean rank labels by clustering, split suits by colour+kmeans; write ept_templates.npz.
Suit cluster -> suit letter assignment is checked visually once (montage) and stored in SUIT_MAP below.
"""
import sys, argparse, pickle, hashlib
from pathlib import Path
import numpy as np, cv2
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.vision import config_ept as cfg, panel as P, cards as C
from src.vision.frames import iter_frames
from src.vision.ocr import ocr


def rank_ocr(card_bgr):
    h, w = card_bgr.shape[:2]
    cut = int(w * 0.5)
    crop = card_bgr[:, :cut]
    big = cv2.resize(crop, None, fx=5, fy=5, interpolation=cv2.INTER_CUBIC)
    big = cv2.copyMakeBorder(big, 30, 30, 30, 30, cv2.BORDER_CONSTANT, value=(255, 255, 255))
    res = ocr(big, scale=1.0, level="accurate", pad=0)
    return "".join(t for t, c, b in res).replace(" ", "").upper() if res else ""


def hole_tokens(fr, sk, n):
    """OCR the whole panel (3x) and return {(k,j): token} for tokens that sit over a hole-card rank area."""
    top_all = sk["row_bottom_top"] - sk["row_pitch"] * (n - 1)
    x0, x1 = sk["panel_x"]
    crop = fr[top_all:sk["row_bottom_top"] + sk["row_h"], x0:x1]
    out = {}
    for text, conf, (x, y, w, h) in ocr(crop, scale=3.0, level="accurate"):
        xc, yc = x0 + x + w / 2, top_all + y + h / 2
        for k in range(n):
            top = sk["row_bottom_top"] - sk["row_pitch"] * k
            for j, (cx, dy, cw, ch) in enumerate(sk["cards"]):
                if cx <= xc <= cx + cw * 0.6 and top + dy <= yc <= top + dy + ch:
                    out[(k, j)] = text.upper().replace(" ", "")
    return out


def collect(video, step, start, end, out):
    sk = cfg.SKINS["B"]
    seen, items = set(), []
    nfr = 0
    for t, fr in iter_frames(video, start, end, fps=1.0 / step):
        nfr += 1
        n = P.count_rows(fr, sk)
        new_hole = []
        for k in range(n):
            top = sk["row_bottom_top"] - sk["row_pitch"] * k
            for j, (cx, dy, cw, ch) in enumerate(sk["cards"]):
                cr = fr[top + dy:top + dy + ch, cx:cx + cw]
                g = C.glyphs(cr)
                if g is not None:
                    new_hole.append((k, j, cr, g))
        toks = hole_tokens(fr, sk, n) if new_hole else {}
        crops = [("hole", cr, g, toks.get((k, j), "")) for k, j, cr, g in new_hole]
        for sp in (False, True):
            bt = P.board_top(sk, sp)
            for i in range(5):
                x = int(round(sk["board_x0"] + sk["board_pitch"] * i))
                cr = fr[bt:bt + sk["board_h"], x:x + sk["board_w"]]
                g = C.glyphs(cr)
                if g is not None:
                    crops.append(("board", cr, g, ""))
        for kind, cr, g, tok in crops:
            key = hashlib.md5(((g["rank"][::2, ::2] * 4).astype(np.uint8)).tobytes() + ((g["suit"][::3, ::3] * 4).astype(np.uint8)).tobytes() + bytes([g["red"]]) + tok.encode()).hexdigest()
            if key in seen:
                continue
            seen.add(key)
            items.append(dict(kind=kind, t=t, rank=g["rank"], suit=g["suit"], red=g["red"], redness=g["redness"],
                              rank_w=g["rank_w"], rank_h=g["rank_h"], suit_wh=g["suit_wh"], tok=tok, crop=cr))
        if nfr % 200 == 0:
            print(nfr, t, len(items), flush=True)
    pickle.dump(items, open(out, "wb"))
    print("collected", len(items))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("video"); ap.add_argument("--step", type=float, default=4)
    ap.add_argument("--start", type=float, default=0); ap.add_argument("--end", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    collect(a.video, a.step, a.start, a.end, a.out)
