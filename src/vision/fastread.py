"""Fast reader for the overlay's own typeface: a small convolutional network trained on this overlay (teacher: Apple OCR).

`panel_lines` / `pot_lines` return what `ocr` would return for the same crop, or None when any line is not read with
high confidence - the caller then asks Apple OCR exactly as before. So a doubtful line is never guessed here.
Trained by scripts/train_fastread.py; the held-out comparison with Apple OCR is in src/vision/data/fastread.json.
"""
from __future__ import annotations
import json, re
from pathlib import Path
import numpy as np
import objc, CoreML
from Foundation import NSURL

DATA = Path(__file__).parent / "data"
CHARS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789,.+-%/'"
H, W, PAD, STEP = 28, 256, 6, 2         # line height and width given to the net, its left margin, pixels per output step
LINES = {"eq": (20, 48), "name": (44, 72), "bar": (68, 96)}      # rows of each text line, relative to the player row
LEFT = {"B": {"eq": 172, "name": 52, "bar": 0}, "C": {"eq": 122, "name": 0, "bar": 0}}   # right of the cards / the photo
SPLIT = 22                              # distance between neighbouring characters (px) that separates two texts
BATCH = 9                               # the compiled model takes 9 lines at a time (3 player rows)
_net = None


def _array(r):
    """numpy view of a CoreML multi-array."""
    shape, strides = tuple(int(x) for x in r.shape()), tuple(int(x) * 4 for x in r.strides())
    n = sum((a - 1) * t for a, t in zip(shape, strides)) // 4 + 1
    return np.lib.stride_tricks.as_strided(np.frombuffer(r.dataPointer().as_buffer(n), np.float32), shape, strides, writeable=True)


def _load():
    """The network runs on the Mac's neural engine (about 0.05 ms a line)."""
    global _net, MIN_CONF
    if _net is None:
        conf = CoreML.MLModelConfiguration.alloc().init()
        conf.setComputeUnits_(3)        # CPU + neural engine
        m, e = CoreML.MLModel.modelWithContentsOfURL_configuration_error_(NSURL.fileURLWithPath_(str(DATA / "fastread.mlmodelc")), conf, None)
        if m is None:
            raise RuntimeError(f"cannot load the fast reader: {e}")
        x, e = CoreML.MLMultiArray.alloc().initWithShape_dataType_error_([BATCH, 3, H, W], 65568, None)
        feed, e = CoreML.MLDictionaryFeatureProvider.alloc().initWithDictionary_error_({"x": x}, None)
        MIN_CONF = json.load(open(DATA / "fastread.json"))["min_conf"]
        _net = m, x, feed
    return _net


def _forward(x):
    """(n, 3, H, W) pixels -> (n, classes, steps) log-probabilities."""
    m, buf, feed = _load()
    out = []
    for i in range(0, len(x), BATCH):
        part = x[i:i + BATCH]
        with objc.autorelease_pool():
            view = _array(buf)
            view[:len(part)] = part
            view[len(part):] = 0
            r, e = m.predictionFromFeatures_error_(feed, None)
            if r is None:
                raise RuntimeError(f"fast reader failed: {e}")
            out.append(_array(r.featureValueForName_("y").multiArrayValue())[:len(part)].copy())
    return np.concatenate(out).astype(np.float64)


def _fit(st):
    st = np.pad(st, ((0, max(0, H - st.shape[0])), (PAD, max(0, W - PAD - st.shape[1])), (0, 0)), mode="edge")
    return st[:H, :W]


def _string_prob(lp, seq):
    """Probability of the decoded string summed over every way to align it (CTC forward pass)."""
    z = np.zeros(2 * len(seq) + 1, int); z[1::2] = seq
    n = len(z)
    a = np.full(n, -1e9); a[0] = lp[0, 0]
    if n == 1:
        return float(np.exp(lp[0].sum()))
    a[1] = lp[z[1], 0]
    skip = np.zeros(n, bool); skip[3::2] = z[3::2] != z[1:-2:2]
    e = lp[z]
    for t in range(1, lp.shape[1]):
        b = a.copy()
        b[1:] = np.logaddexp(b[1:], a[:-1])
        b[2:] = np.where(skip[2:], np.logaddexp(b[2:], a[:-2]), b[2:])
        a = b + e[:, t]
    return float(np.exp(np.logaddexp(a[-1], a[-2])))


def read(strips, raw=False):
    """-> per strip: (list of (char, x), probability that the whole string is right[, the net's output])."""
    y = _forward(np.stack([_fit(s) for s in strips]).astype(np.float32).transpose(0, 3, 1, 2))
    out = []
    for lp in y:
        a = lp.argmax(0)
        starts = [i for i, c in enumerate(a) if c and (i == 0 or a[i - 1] != c)]
        chars = []
        for i in starts:
            k = i
            while k + 1 < len(a) and a[k + 1] == a[i]:
                k += 1
            chars.append((CHARS[a[i] - 1], (i + k + 1) / 2 * STEP - PAD))
        p = _string_prob(lp, [int(a[i]) for i in starts])
        out.append((chars, p, lp) if raw else (chars, p))
    return out


AMT = r"[1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{0,2}"
STACK = r"(?:0|[1-9]\d{0,2})(?:\.\d{1,2})?[MK]"
ACTION = [(re.compile(rx), fmt) for rx, fmt in (
    (rf"(RAISE|BET|CALL)({AMT})", "{} {}"), (rf"(\d)-?BET({AMT})", "{}-BET {}"), (rf"({AMT})TOCALL", "{} TO CALL"),
    (rf"ALLINFOR({AMT})", "ALL IN FOR {}"), (r"ALLINTOCALL([1-9]\d{0,2}(?:,\d{3})+|[1-9]\d{2})", "ALL IN TO CALL {}"), (r"(CHECK|FOLD)", "{}"),
    (r"ALLINTOCALL()", "ALL IN TO CALL{}"), (r"ALLIN()", "ALL IN{}"), (rf"([+-])({AMT})", "{}{}"))]
POS = re.compile(r"(?:UTG)?\+\d|UTG|D/SB|D/BB|HJ|CO|LJ|MP|EP|BTN|SB|BB|D")
WORD_GAP = 6                            # blank columns between two letters that may be a space


def _action(s):
    for rx, fmt in ACTION:
        m = rx.fullmatch(s)
        if m:
            return fmt.format(*m.groups())
    return None


def _bar(s, skin):
    """The bar line "stack ACTION" (B) or "ACTION stack" (C) -> [(text, index of its first character)], None if it is neither."""
    if not s or re.fullmatch(r"SPLIT\d{1,3}%", s):
        return [(s, 0)] if s else []
    cuts = []                           # every way to read it as an action and a stack; it must be the only one
    for k in range(len(s) + 1):
        stack, act = (s[:k], s[k:]) if skin == "B" else (s[k:], s[:k])
        if (not stack or re.fullmatch(STACK, stack)) and (not act or _action(act)):
            cuts.append((stack, act, k))
    if len(cuts) != 1:
        return None
    stack, act, k = cuts[0]
    parts = [(stack, 0), (_action(act) if act else "", k)] if skin == "B" else [(_action(act) if act else "", 0), (stack, k)]
    return [(t, min(k, len(s) - 1)) for t, k in parts if t]


def _widest_gap(strip, a, b):
    """Widest run of columns without any lettering between x = a and x = b."""
    g = strip[4:-4, max(0, int(a) - 2):int(b) + 3].astype(np.float32).mean(2)
    c = np.ptp(g, axis=0)
    widest = n = 0
    for blank in c < 0.3 * c.max():
        n = n + 1 if blank else 0
        widest = max(widest, n)
    return widest


def _name(s, xs, strip):
    """The name line -> name (with its spaces, measured in the picture) and position tag."""
    cut = len(s)
    for k in range(1, len(s)):
        if xs[k] - xs[k - 1] > SPLIT:   # the tag stands apart at the right end
            if not POS.fullmatch(s[k:]):
                return None
            cut = k
            break
    name = s[:cut]
    if not re.fullmatch(r"[A-Z][A-Z'.-]*", name):
        return None
    if _widest_gap(strip, xs[0], xs[cut - 1]) >= WORD_GAP:
        return None                     # perhaps two words ("DE SILVA"): leave the spacing to Apple OCR
    return [(name, 0)] + ([(s[cut:], cut)] if cut < len(s) else [])


_alias = {}                             # the net's spelling of a name -> how Apple OCR has read that same picture, with counts
_asked = {}                             # player row -> the net's spelling in the panel Apple OCR is reading now


def learn(row, name):
    """Apple OCR's answer for a player row whose name the net was not sure about."""
    k = _asked.pop(row, None)
    if k and name:
        a = _alias.setdefault(k, {})
        a[name] = a.get(name, 0) + 1


def _learned(k):
    """The name Apple OCR gives whenever the net spells it like this: seen at least twice, 9 times out of 10 the same."""
    a = _alias.get(k)
    if not a:
        return None
    name, n = max(a.items(), key=lambda z: z[1])
    return name if n >= 2 and n >= 0.9 * sum(a.values()) else None


DEALER_X = {"B": (169, 191), "C": (194, 216)}                    # right end of the name line: the lone "D" and the blank before it
DEALER_MIN = 0.8                        # 13,000+ labelled rows: a D scores 0.8-1.0, every other tag at most 0.76
_dealer_t = {}


def dealer(strip, skin):
    """Is the position tag a lone "D" (button)? Apple OCR misses this single letter about two times out of three."""
    if not _dealer_t:
        _dealer_t.update(np.load(DATA / "dealer_tag.npz"))
    a, b = DEALER_X[skin]
    if strip.shape[0] < 26 or strip.shape[1] < b:
        return False
    g = strip[2:26, a:b].astype(np.float32).mean(2)
    g = g - g.mean()
    n = np.linalg.norm(g)
    return bool(n > 60 and abs(float((g * _dealer_t[skin]).sum())) / n >= DEALER_MIN)


def row_dealer(crop, skin, n_rows, k):
    """The same for player row k (0 = bottom) of a whole panel."""
    y = 96 * (n_rows - 1 - k) + LINES["name"][0]
    return dealer(crop[y:y + H, LEFT[skin]["name"]:], skin)


def _split_name(s, xs, lp):
    """(spelling of the name, position tag, index of the tag) when the net is certain about the tag, or that there is none."""
    cut = next((k for k in range(1, len(s)) if xs[k] - xs[k - 1] > SPLIT), len(s))
    if cut < 3 or (cut < len(s) and not POS.fullmatch(s[cut:])):
        return None
    mid = (xs[cut - 1] + xs[cut]) / 2 if cut < len(s) else xs[-1] + 12
    rest = lp[:, int((mid + PAD) / STEP):]
    if not rest.shape[1]:               # the letters run to the edge of the picture: nothing after them to judge, so Apple OCR reads the line
        return None
    tag = _string_prob(rest, [CHARS.index(c) + 1 for c in s[cut:]])
    return (s[:cut], s[cut:], cut) if tag >= MIN_CONF else None


def panel_lines(crop, skin, n_rows):
    strips, where = [], []
    for r in range(n_rows):
        for nm, (a, b) in LINES.items():
            x0 = LEFT[skin][nm]
            strips.append(crop[96 * r + a:min(96 * r + b, crop.shape[0]), x0:])
            where.append((nm, n_rows - 1 - r, 96 * r + a, x0))
    out, ok = [], True
    _asked.clear()
    for (chars, conf, lp), (nm, row, y, x0), st in zip(read(strips, True), where, strips):
        s, xs = "".join(c for c, _ in chars), [x for _, x in chars]
        sure = conf >= MIN_CONF
        if nm == "bar":
            parts = _bar(s, skin) if sure else None
        elif nm == "eq":
            parts = ([(s, 0)] if re.fullmatch(r"(?:100|\d{1,2})%", s) else ([] if not s else None)) if sure else None
        else:
            if s and dealer(st, skin):  # the tag is known from its picture: judge the letters before it on their own
                edge = DEALER_X[skin][0]
                keep = [i for i, x in enumerate(xs) if x < edge]
                s, xs = "".join(s[i] for i in keep), [xs[i] for i in keep]
                lp = np.concatenate([lp[:, :int((edge + PAD) / STEP)], np.log(np.eye(lp.shape[0], 1) + 1e-9)], 1)
                sure = _string_prob(lp, [CHARS.index(c) + 1 for c in s]) >= MIN_CONF
                tag = [("D", 0)]
            else:
                tag = []
            parts = (_name(s, xs, st) if s else []) if sure else None
            if parts is None and s:
                q = _split_name(s, xs, lp)
                if q:
                    name = _learned(q[0])
                    if name:
                        parts = [(name, 0)] + ([(q[1], q[2])] if q[1] else [])
                    else:
                        _asked[row] = q[0]
            if parts and tag:
                out.append(("D", 1.0, (x0 + DEALER_X[skin][1] - 14, y + 4, 8, H - 8)))
        if parts is None:
            ok = False                  # keep going: the other rows' spellings can be learned from the same answer
            continue
        out += [(t, 1.0, (x0 + xs[k] - 4, y + 4, 8 * len(t), H - 8)) for t, k in parts]
    return out if ok else None


def pot_lines(crop):
    """The pot bar, "POT ... 125,000" -> [("POT", ...), ("125,000", ...)], or None unless it reads exactly like that."""
    y = (crop.shape[0] - H) // 2
    (l, c1), (r, c2) = read([crop[y:y + H, :90], crop[y:y + H, crop.shape[1] - 200:]])
    label, number = "".join(c for c, _ in l), "".join(c for c, _ in r)
    if min(c1, c2) >= MIN_CONF and not label and not number:
        return []                       # the bar is still empty (it fades in before its text)
    if min(c1, c2) < MIN_CONF or label != "POT" or not re.fullmatch(r"[1-9]\d{0,2}(,\d{3})+", number):
        return None
    return [(label, 1.0, (0, 0, 90, H)), (number, 1.0, (90, 0, 200, H))]


def side_empty(crop):
    """[] when the place of the side-pot bar holds no text (usually the blue table behind it), else None: Apple OCR reads it."""
    (chars, conf), = read([crop[:H, crop.shape[1] - 200:]])
    return [] if not chars and conf >= MIN_CONF else None
