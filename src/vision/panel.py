"""Per-frame readers for the hole-card panel, pot bar and board (skin-config driven)."""
from __future__ import annotations
import re
import numpy as np, cv2
from . import cards as C
from .ocr import ocr
from . import fastread

STATS = {"panel_fast": 0, "panel_ocr": 0, "pot_fast": 0, "pot_ocr": 0}


def _bar_mask(bgr):
    b, g, r = bgr[..., 0].astype(int), bgr[..., 1].astype(int), bgr[..., 2].astype(int)
    blue = (b - r > 25) & (b > 40)
    red = (r - b > 60) & (r > 120)
    return blue | red


def count_rows(frame, sk):
    """Number of stacked player rows (contiguous from the bottom) judged from the coloured action bar. At the PCA the bar of a
    player who is not acting is nearly black; such a row counts when both its hole cards are there."""
    n = 0
    x0, x1 = sk["bar_x"]
    for k in range(sk["max_rows"]):
        top = sk["row_bottom_top"] - sk["row_pitch"] * k
        y0, y1 = top + sk["bar_dy"][0], top + sk["bar_dy"][1]
        if y0 < 0:
            break
        reg = frame[y0:y1, x0:x1]
        if _bar_mask(reg).mean() > 0.6 or top >= 0 and (reg.max(2) < 40).mean() > 0.6 and all(
                C.glyphs(frame[top + dy:top + dy + ch, cx:cx + cw]) is not None for cx, dy, cw, ch in sk["cards"]):
            n += 1
        else:
            break
    return n


def pick_skin(frame, skins, n_rows, clf, last):
    """Which panel layout this frame shows: the one whose card positions hold readable cards (else the last one seen)."""
    best = {}
    for name, sk in skins.items():
        best[name] = sum(clf.classify(C.glyphs(frame[y:y + ch, cx:cx + cw]))[0] is not None
                         for k in range(n_rows) for cx, dy, cw, ch in sk["cards"]
                         for y in [sk["row_bottom_top"] - sk["row_pitch"] * k + dy])
    top = max(best, key=best.get)
    return top if best[top] > best.get(last, 0) else last


def bar_present(frame, box, thr=0.6):
    x0, x1, y0, y1 = box
    return _bar_mask(frame[y0:y1, x0:x1]).mean() > thr


def pot_present(frame, sk):
    """The POT bar is on screen. At the PCA it is a dark teal, too dark for the other bars' colour test."""
    x0, x1, y0, y1 = sk["pot_bar"]
    reg = frame[y0:y1, x0:x1]
    b, g, r = (reg[..., i].astype(int) for i in range(3))
    return (_bar_mask(reg) | (b - r > 25) & (g - r > 20) & (b > 30)).mean() > 0.6


def to_int(s):
    s = re.sub(r"[^\d]", "", s or "")
    return int(s) if s else None


def parse_stack(txt, cfg):
    m = cfg.RE_STACK.match(txt.replace(" ", ""))
    if not m:
        return None
    v = float(m.group(1).replace(",", "."))
    return int(round(v * (1000 if m.group(2).lower() == "k" else 1_000_000)))


CYRILLIC = str.maketrans("АВЕКМНОРСТХІ", "ABEKMHOPCTXI")


def parse_pos(tt, cfg):
    """Position tag, with "+1" written the same way as "UTG+1"; None when it is not a position."""
    m = re.fullmatch(r"\+([1-4])", tt)
    tt = f"UTG+{m.group(1)}" if m else tt
    return tt if tt in cfg.POS_TAGS else None


def _norm_action(t):
    t = t.upper().strip().translate(CYRILLIC)          # OCR sometimes answers with look-alike Cyrillic letters
    t = re.sub(r"\bCH[EF][CG][KX]\b", "CHECK", t)
    t = re.sub(r"\d{1,3}(?:[.,]\s?\d{3})+(?!\d)", lambda m: re.sub(r"[.\s]", ",", m.group(0)).replace(",,", ","), t)   # 1.375,000
    t = re.sub(r"\b[GC]ALL?\b|\bCAL L\b|\bCALI\b", "CALL", t)
    t = t.replace("T0 ", "TO ").replace("ALLIN", "ALL IN").replace("ALL-IN", "ALL IN")
    return t


def classify_action(txt, cfg):
    t = _norm_action(txt)
    for kind, rx in cfg.RE_ACTIONS:
        m = rx.match(t)
        if m:
            amt = m.group(1) if m.groups() else None
            return kind, to_int(amt)
    return None, None


def read_rows(frame, sk, cfg, n_rows, clf=None, want_glyphs=False):
    """OCR + card classification for every visible player row (index 0 = bottom row)."""
    if n_rows == 0:
        return []
    top_all = sk["row_bottom_top"] - sk["row_pitch"] * (n_rows - 1)
    x0, x1 = sk["panel_x"]
    y_end = sk["row_bottom_top"] + sk["row_h"]
    crop = frame[top_all:y_end, x0:x1]
    res = fastread.panel_lines(crop, sk["key"], n_rows) if sk.get("key") else None
    STATS["panel_fast" if res is not None else "panel_ocr"] += 1
    STATS["last"] = "fast" if res is not None else "ocr"
    if res is None:
        res = ocr(crop, scale=2.0, level="accurate")
    tx = sk["text"]
    rows = [dict(k=k, lines=[]) for k in range(n_rows)]
    for text, conf, (x, y, w, h) in res:
        yc = top_all + y + h / 2
        k = int((sk["row_bottom_top"] + sk["row_h"] - yc) // sk["row_pitch"])
        k = min(max(k, 0), n_rows - 1)
        top = sk["row_bottom_top"] - sk["row_pitch"] * k
        rows[k]["lines"].append((text, conf, x + x0, yc - top))
    fast = res is not None and STATS["last"] == "fast"
    out = []
    for r in rows:
        top = sk["row_bottom_top"] - sk["row_pitch"] * r["k"]
        d = dict(k=r["k"], name=None, pos=None, equity=None, stack=None, stack_txt=None, action=None, action_amt=None,
                 action_txt=None, raw=[l[0] for l in r["lines"]])
        # name = alpha text on the name line (rel y 45..72), longest
        d["card_tok"] = [None, None]
        for text, conf, x, ry in sorted(r["lines"], key=lambda l: l[3]):
            t = text.strip()
            tt = t.upper().replace(" ", "")
            cmatch = cfg.RE_EQUITY.match(t.replace(" ", ""))
            on_cards = ry < 48 and tx["card_x"][0] <= x < tx["card_x"][1]
            if on_cards:    # text over the card faces = OCR's own opinion of the ranks (independent cross-check)
                for j, (cx, dy, cw, ch) in enumerate(sk["cards"]):
                    if cx - 6 <= x < cx + cw * 0.7:
                        d["card_tok"][j] = t
                continue
            if cmatch and ry < 50 and x >= tx["equity_x"]:
                d["equity"] = int(cmatch.group(1))
            elif x > tx["pos_x"] and parse_pos(tt, cfg):
                d["pos"] = parse_pos(tt, cfg)
            elif ry > 68 and tx["stack"] == "right":   # bar line: "ACTION stack", often read as one text
                m = re.match(r"^(.*?)\W*(\d+(?:[.,]\d+)?\s*[kKmM])\W*$", t)
                act = t
                if m and (x > tx["stack_x"] or m.group(1)):
                    d["stack"], d["stack_txt"] = parse_stack(m.group(2), cfg), m.group(2)
                    act = m.group(1).strip(" |")
                if act and x < tx["stack_x"]:
                    k_, a_ = classify_action(act, cfg)
                    if k_:
                        d["action"], d["action_amt"], d["action_txt"] = k_, a_, act
                    elif d["action_txt"] is None:
                        d["action_txt"] = act
            elif ry > 68:   # bar line: "stack ACTION" possibly merged
                m = re.match(r"^\W*(\d+(?:[.,]\d+)?\s*[kKmM])\b\s*[|\]\[]?\s*(.*)$", t)
                rest = t
                if m:
                    stk = parse_stack(m.group(1), cfg)
                    if stk is not None and x < 140:
                        d["stack"], d["stack_txt"] = stk, m.group(1)
                        rest = m.group(2).strip(" |")
                if rest:
                    k_, a_ = classify_action(rest.replace("|", "").strip(), cfg)
                    if k_:
                        d["action"], d["action_amt"], d["action_txt"] = k_, a_, rest
                    elif parse_stack(rest, cfg) and d["stack"] is None:
                        d["stack"] = parse_stack(rest, cfg)
                    elif d["action_txt"] is None and rest and not re.match(r"^[\d.,]+[kKmM]?$", rest):
                        d["action_txt"] = rest
            elif 40 <= ry <= 72 and re.search(r"[A-Za-z]", t) and len(t) >= 2 and d["name"] is None:
                nm = re.sub(r"\s+\+\s?[1-4]$", "", t)
                if nm != t and d["pos"] is None:
                    d["pos"] = parse_pos("+" + t[-1], cfg)
                t = nm
                nm = re.sub(r"\s+(%s)$" % "|".join(sorted((re.escape(p) for p in cfg.POS_TAGS), key=len, reverse=True)), "", t, flags=re.I)
                if not cfg.RE_STACK.match(nm.replace(" ", "")) and not cfg.RE_ACTION_WORDS.search(nm):
                    d["name"] = nm
                    if not fast:
                        fastread.learn(r["k"], nm)
        if not fast and d["name"] and d["pos"] is None and sk.get("key") and fastread.row_dealer(crop, sk["key"], n_rows, r["k"]):
            d["pos"] = "D"
        # hole cards
        cs, gl = [], []
        for (cx, dy, cw, ch) in sk["cards"]:
            y0 = top + dy
            g = C.glyphs(frame[y0:y0 + ch, cx:cx + cw])
            gl.append(g)
            if clf is not None:
                cs.append(clf.classify(g))
        d["cards"] = [c[0] for c in cs] if clf is not None else None
        d["card_info"] = [c[1] for c in cs] if clf is not None else None
        if want_glyphs:
            d["glyphs"] = gl
        out.append(d)
    return out


SAME_BAR_MAXDIFF = 40   # on 2,961 real reads a changed number never moved any pixel by less than 177


def _bar_ink(frame, box):
    """Smoothed grey interior of a pot bar (its outer edge shows the moving video behind it)."""
    x0, x1, y0, y1 = box
    g = cv2.GaussianBlur(cv2.cvtColor(frame[y0 - 2:y1 + 2, x0:x1], cv2.COLOR_BGR2GRAY), (3, 3), 0)
    return g[5:-5, 20:-20].astype(np.int16)


def _read_bar(frame, box, cache, reader):
    """Read a bar, or reuse the last value actually read while its interior looks the same. Failed reads are retried."""
    ink = _bar_ink(frame, box)
    old = cache.get(box) if cache is not None else None
    if old is not None and np.abs(ink - old[0]).max() < SAME_BAR_MAXDIFF:
        return old[1]
    v = reader()
    if cache is not None:
        if v is None:
            cache.pop(box, None)
        else:
            cache[box] = (ink, v)
    return v


def read_pot(frame, sk, cfg, cache=None):
    """-> (pot, side_pot) ints (None if unreadable)."""
    side_present = bar_present(frame, sk["side_bar"])

    def number(box, need_label):
        x0, x1, y0, y1 = box
        crop = frame[y0 - 2:y1 + 2, x0:x1]
        res = fastread.pot_lines(crop) if need_label else fastread.side_empty(crop)
        STATS["pot_fast" if res is not None else "pot_ocr"] += 1
        if res is None:
            res = ocr(crop, scale=2.0, level="accurate")
        nums = [t for t, c, b in res if re.fullmatch(r"[\d,]+", t.replace(" ", ""))]
        if nums and (not need_label or any(t.upper().startswith("POT") for t, c, b in res)):
            return to_int(nums[-1])
        return None

    pot = _read_bar(frame, sk["pot_bar"], cache, lambda: number(sk["pot_bar"], True))
    side = _read_bar(frame, sk["side_bar"], cache, lambda: number(sk["side_bar"], False)) if side_present else None
    return pot, side, side_present


def board_top(sk, side_present):
    return sk["board_top_side"] if side_present else sk["board_top_noside"]


def read_board(frame, sk, side_present, clf=None, want_glyphs=False):
    """-> list of 5 slots: card code, None (empty slot / unreadable), plus glyphs."""
    bt = board_top(sk, side_present)
    slots, gl = [], []
    for i in range(5):
        x = int(round(sk["board_x0"] + sk["board_pitch"] * i))
        crop = frame[bt:bt + sk["board_h"], x:x + sk["board_w"]]
        g = C.glyphs(crop)
        gl.append(g)
        slots.append(clf.classify(g) if (clf is not None) else (None, {}))
    return slots, gl
