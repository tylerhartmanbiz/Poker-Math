"""Card glyph extraction + template classification.

A card crop is split into a rank region (left) and a suit region (right). Both are binarised to 'ink'
(dark pixels on the white card face), colour (red/black) is measured from the ink pixels, and the
glyph bitmaps are classified against exemplar templates built from the video itself
(src/vision/data/<family>_templates.npz, created by scripts/build_card_templates.py).
"""
from __future__ import annotations
import numpy as np, cv2
from pathlib import Path

RANKS = "23456789TJQKA"
SUITS = "cdhs"
TEMPLATE_PATH = Path(__file__).parent / "data" / "ept_templates.npz"
RANK_SZ = (30, 24)   # canvas w,h (glyph scaled to height 24 keeping aspect)
SUIT_SZ = (18, 18)


def _ink(gray: np.ndarray) -> np.ndarray:
    """0..1 'ink' image: dark glyph pixels on a bright card face."""
    g = gray.astype(np.float32)
    lo, hi = np.percentile(g, 3), 235.0
    return np.clip((hi - g) / max(hi - lo, 40.0), 0, 1)


def _bbox(ink):
    ys, xs = np.where(ink > 0.35)
    if len(xs) < 6:
        return None
    return xs.min(), xs.max() + 1, ys.min(), ys.max() + 1


def _crop_resize(ink: np.ndarray, size, keep_aspect=False):
    bb = _bbox(ink)
    if bb is None:
        return None, (0, 0, 0, 0)
    x0, x1, y0, y1 = bb
    g = ink[y0:y1, x0:x1]
    if keep_aspect:   # scale to canvas height, keep width proportional, centre on canvas
        cw, ch = size
        sc = ch / g.shape[0]
        nw = max(1, min(cw, int(round(g.shape[1] * sc))))
        g2 = cv2.resize(g, (nw, ch), interpolation=cv2.INTER_AREA)
        canvas = np.zeros((ch, cw), np.float32)
        ox = (cw - nw) // 2
        canvas[:, ox:ox + nw] = g2
        return canvas, (x0, y0, x1 - x0, y1 - y0)
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA), (x0, y0, x1 - x0, y1 - y0)


def _runs(v):
    r, st = [], None
    for i, x in enumerate(v):
        if x and st is None:
            st = i
        if not x and st is not None:
            r.append([st, i]); st = None
    if st is not None:
        r.append([st, len(v)])
    return r


def glyphs(card_bgr: np.ndarray):
    """-> dict(rank=bitmap, suit=bitmap, red=bool, ...) or None if the crop is not a clean card face."""
    h, w = card_bgr.shape[:2]
    gray = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2GRAY)
    hsv = cv2.cvtColor(card_bgr, cv2.COLOR_BGR2HSV)
    # card face = near-white, unsaturated; check the top strip and right strip (glyph-free margins)
    strip = np.concatenate([gray[2:5, 4:w - 3].ravel(), gray[4:h - 3, w - 6:w - 3].ravel()])
    sat = np.concatenate([hsv[2:5, 4:w - 3, 1].ravel(), hsv[4:h - 3, w - 6:w - 3, 1].ravel()])
    if (strip > 200).mean() < 0.78 or sat.mean() > 45 or (gray > 200).mean() < 0.45:
        return None
    inner = card_bgr[3:h - 2, 3:w - 5]
    ink = _ink(gray[3:h - 2, 3:w - 5])
    ih, iw = ink.shape
    cols = (ink > 0.35).sum(0) >= 2
    runs = _runs(cols)
    if len(runs) < 2:
        return None
    suit_run = runs[-1]
    if suit_run[1] - suit_run[0] < 0.28 * iw:
        return None
    cut = suit_run[0]
    r, rbox = _crop_resize(ink[:, :max(cut - 1, 1)], RANK_SZ, keep_aspect=True)
    s, sbox = _crop_resize(ink[:, cut:], SUIT_SZ)
    if r is None or s is None:
        return None
    if not (0.45 * ih <= rbox[3] <= 0.85 * ih) or not (0.28 * iw <= sbox[2] <= 0.68 * iw) or not (0.3 * ih <= sbox[3] <= 0.7 * ih):
        return None
    sub = inner[:, cut:].astype(np.int32)
    m = ink[:, cut:] > 0.5
    if m.sum() < 8:
        return None
    px = sub[m]
    redness = float((px[:, 2] - np.maximum(px[:, 0], px[:, 1])).mean())
    return dict(rank=r, suit=s, red=redness > 40, redness=redness, rank_w=rbox[2], rank_h=rbox[3],
                suit_wh=(sbox[2], sbox[3]), rank_ink=float(ink[:, :cut].sum()))


class CardClassifier:
    """Nearest-exemplar classifier. Per-class min distance; reports margin (2nd-best / best) so weak reads are rejected."""
    RANK_MAX_D = 14.0   # absolute distance cap (bitmap L2^2); beyond = not a clean glyph
    SUIT_MAX_D = 9.0
    MARGIN = 1.35

    def __init__(self, path: Path = TEMPLATE_PATH):
        d = np.load(path, allow_pickle=True)
        self.rank_x = d["rank_x"].reshape(len(d["rank_y"]), -1).astype(np.float32) / 255
        self.rank_y = d["rank_y"]
        self.suit_x = d["suit_x"].reshape(len(d["suit_y"]), -1).astype(np.float32) / 255
        self.suit_y = d["suit_y"]

    @staticmethod
    def _best(X, Y, q, allowed=None):
        d = ((X - q[None, :]) ** 2).sum(1)
        per = {}
        for lab in np.unique(Y):
            if allowed is not None and lab not in allowed:
                continue
            per[str(lab)] = float(d[Y == lab].min())
        order = sorted(per.items(), key=lambda kv: kv[1])
        (b, d1), (b2, d2) = order[0], order[1]
        return b, d1, d2 / max(d1, 1e-3)

    def classify(self, g):
        """-> (card code like 'Ah' or None, info dict)."""
        if g is None:
            return None, {}
        r, rd, rm = self._best(self.rank_x, self.rank_y, g["rank"].ravel())
        allowed = {"h", "d"} if g["red"] else {"c", "s"}
        s, sd, sm = self._best(self.suit_x, self.suit_y, g["suit"].ravel(), allowed)
        ok = rd <= self.RANK_MAX_D and sd <= self.SUIT_MAX_D and rm >= self.MARGIN and sm >= self.MARGIN
        return (r + s if ok else None), dict(rank=r, suit=s, rd=rd, sd=sd, rm=rm, sm=sm)
