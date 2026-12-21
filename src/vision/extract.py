"""Pass 1: video -> per-frame observations (only frames whose overlay content changed).

Cheap gating: pixel signatures of the panel / pot+board areas; OCR and card classification only run when a signature
changes. Idle frames (no overlay) are sampled every `idle_every` seconds for full-screen graphics (standings, blinds,
break ticker). Output: one JSON object per changed frame.
"""
from __future__ import annotations
import json, time, re
import numpy as np, cv2
from . import panel as P, cards as C
from .frames import iter_frames
from .ocr import ocr


def _sig(img, size):
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.resize(g, size, interpolation=cv2.INTER_AREA).astype(np.float32)


CHANGED = 12   # grey levels, in any one cell of about 6 x 6 pixels. One changed digit moves a cell by 40 or more; the mean over
               # the whole picture (used before) could miss it: "100,000" stayed on record while the bar showed "180,000"


def _same(sig, old):
    return old is not None and old.shape == sig.shape and np.abs(sig - old).max() < CHANGED


class Extractor:
    def __init__(self, cfg, clf, skin="B", idle_every=10.0):
        self.cfg, self.clf, self.sk = cfg, clf, cfg.SKINS[skin]
        self.skin = skin
        self.skins = {k: v for k, v in cfg.SKINS.items() if "text" in v}
        self.idle_every = idle_every
        self.stats = dict(frames=0, ocr_panel=0, ocr_pot=0, ocr_full=0)
        self._panel_sig = None
        self._panel_rows = []
        self._pot_sig = None
        self._pot = (None, None, False)
        self._bar_cache = {}
        self._board = [None] * 5
        self._last_idle = -1e9
        self._last_obs = None
        self._repeat = 0
        self.confirm = 1

    def _board_read(self, frame, side_present):
        sk = self.sk
        slots, gl = P.read_board(frame, sk, side_present, self.clf)
        out = []
        for (code, info), g in zip(slots, gl):
            out.append(code if code else ("??" if g is not None else None))
        return out

    def _panel(self, frame, n):
        sk = self.sk
        top_all = sk["row_bottom_top"] - sk["row_pitch"] * (n - 1)
        sig = _sig(frame[top_all:sk["row_bottom_top"] + sk["row_h"], sk["panel_x"][0]:sk["panel_x"][1]], (40, 16 * n))
        if _same(sig, self._panel_sig):
            return self._panel_rows
        self._panel_sig = sig
        self.stats["ocr_panel"] += 1
        self.skin = P.pick_skin(frame, self.skins, n, self.clf, self.skin)
        self.stats["skin_" + self.skin] = self.stats.get("skin_" + self.skin, 0) + 1
        rows = P.read_rows(frame, self.skins[self.skin], self.cfg, n, self.clf)
        for r in rows:
            r.pop("card_info", None); r.pop("glyphs", None)
        rows = [r for r in rows if (r["name"] and (r["pos"] or any(r["cards"] or []))) or all(r["cards"] or [None])]
        self._panel_rows = rows
        return rows

    def _pot_board(self, frame):
        sk = self.sk
        side_present = P.bar_present(frame, sk["side_bar"])
        pot_present = P.pot_present(frame, sk)
        if not pot_present:
            self._pot_sig = None
            self._pot, self._board = (None, None, False), [None] * 5
            return self._pot, self._board
        bt = P.board_top(sk, side_present)
        sig = _sig(frame[bt:660, 940:1230], (58, 24))
        if _same(sig, self._pot_sig) and side_present == self._pot[2]:
            return self._pot, self._board
        self._pot_sig = sig
        self.stats["ocr_pot"] += 1
        pot, side, sp = P.read_pot(frame, sk, self.cfg, self._bar_cache)
        self._pot = (pot, side, sp)
        self._board = self._board_read(frame, sp)
        return self._pot, self._board

    def _idle_ocr(self, t, frame):
        """Full-screen graphics (standings/blinds) and break ticker."""
        self.stats["ocr_full"] += 1
        res = ocr(frame, scale=1.0, level="accurate", pad=0)
        lines = [(txt, [round(v) for v in b]) for txt, c, b in res if txt]
        txt_all = " ".join(l[0].upper() for l in lines)
        keep = any(k in txt_all for k in ("CHIPS", "BLINDS", "LEVEL", "FINAL TABLE", "RESUMES", "PAYOUT", "PRIZE", "SEAT", "ANTE"))
        if keep:
            return dict(t=round(t, 1), kind="fullscreen", lines=lines)
        return None

    def run(self, video, out_path, start=0.0, end=None, fps=2.0, log=None, shift=0, hw=False):
        t0 = time.time()
        n_out = 0
        with open(out_path, "a") as fo:
            for t, fr in iter_frames(video, start, end, fps=fps, hwaccel=hw):
                self.stats["frames"] += 1
                if shift:       # this broadcast draws the whole overlay a few pixels lower
                    fr = np.concatenate([fr[shift:], fr[-shift:]], 0)
                n = max(P.count_rows(fr, s) for s in self.skins.values())
                pot_present = P.pot_present(fr, self.sk)
                rows = self._panel(fr, n) if n else []
                if not rows and not pot_present:
                    self._panel_sig, self._panel_rows = None, []
                    self._pot_sig, self._pot, self._board = None, (None, None, False), [None] * 5
                    if t - self._last_idle >= self.idle_every:
                        self._last_idle = t
                        ev = self._idle_ocr(t, fr)
                        if ev:
                            fo.write(json.dumps(ev) + "\n"); n_out += 1
                    state = ("idle",)
                    if self._last_obs != state:
                        fo.write(json.dumps(dict(t=round(t, 2), kind="idle")) + "\n")
                else:
                    (pot, side, sp), board = self._pot_board(fr) if pot_present else ((None, None, False), [None] * 5)
                    state = (json.dumps(rows, sort_keys=True, default=str), pot, side, tuple(board))
                    # a state is written when it appears and once more when the next sample still shows it: the hand
                    # builder only trusts what it sees twice in a row
                    self._repeat = self._repeat + 1 if state == self._last_obs else 0
                    if self._repeat <= self.confirm:
                        fo.write(json.dumps(dict(t=round(t, 2), kind="obs", n=len(rows), rows=rows, pot=pot, side=side,
                                                 board=board), default=str) + "\n")
                        n_out += 1
                self._last_obs = state
                if log and self.stats["frames"] % 600 == 0:
                    el = time.time() - t0
                    log(f"t={t:.0f}s frames={self.stats['frames']} out={n_out} ocr={self.stats} wall={el:.0f}s")
        self.stats.update({k: v for k, v in P.STATS.items() if k != "last"})
        self.stats["wall_s"] = time.time() - t0
        return self.stats
