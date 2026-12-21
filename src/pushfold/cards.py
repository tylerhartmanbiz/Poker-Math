"""Card / hand-class helpers and a fast numba 7-card evaluator.

Card id = rank*4 + suit, rank 0..12 (2..A), suit 0..3.
Class id (0..168) = 13*row + col :  pairs row==col, suited row>col (row = high rank),
offsuit row<col (col = high rank).
"""
import numpy as np
from numba import njit

RANKS = "23456789TJQKA"
SUITS = "cdhs"


def class_name(cid: int) -> str:
    r, c = divmod(cid, 13)
    if r == c:
        return RANKS[r] * 2
    if r > c:
        return RANKS[r] + RANKS[c] + "s"
    return RANKS[c] + RANKS[r] + "o"


CLASS_NAMES = [class_name(i) for i in range(169)]
NAME_TO_CLASS = {n: i for i, n in enumerate(CLASS_NAMES)}


def class_of_cards(c1: int, c2: int) -> int:
    r1, r2 = c1 >> 2, c2 >> 2
    if r1 == r2:
        return 13 * r1 + r1
    hi, lo = max(r1, r2), min(r1, r2)
    return 13 * hi + lo if (c1 & 3) == (c2 & 3) else 13 * lo + hi


def parse_card(s: str) -> int:
    return RANKS.index(s[0].upper()) * 4 + SUITS.index(s[1].lower())


def parse_hand(h: str) -> int:
    """'AsKd' / 'As Kd' / 'AKs' / 'AKo' / 'TT' / int class id -> class id."""
    if isinstance(h, (int, np.integer)):
        return int(h)
    h = h.replace(" ", "").replace(",", "")
    if len(h) == 4 and h[1].lower() in SUITS and h[3].lower() in SUITS:
        return class_of_cards(parse_card(h[:2]), parse_card(h[2:]))
    if len(h) == 2 and h[0].upper() == h[1].upper():
        return NAME_TO_CLASS[h.upper()]
    if len(h) == 3:
        return NAME_TO_CLASS[h[0].upper() + h[1].upper() + h[2].lower()]
    if len(h) == 2:  # e.g. 'AK' -> treat as ambiguous
        raise ValueError(f"ambiguous hand {h!r}; give suited/offsuit")
    raise ValueError(f"bad hand {h!r}")


def class_combos():
    """All 1326 hole combos as (c1,c2) with c1<c2, plus class id per combo."""
    hc = np.array([(a, b) for a in range(52) for b in range(a + 1, 52)], dtype=np.int8)
    cl = np.array([class_of_cards(int(a), int(b)) for a, b in hc], dtype=np.int16)
    return hc, cl


def _tables():
    n = 8192
    hb = np.full(n, -1, np.int8)
    pc = np.zeros(n, np.int8)
    st = np.full(n, -1, np.int8)
    t5 = np.zeros(n, np.int32)
    for m in range(n):
        bits = [i for i in range(13) if m >> i & 1]
        pc[m] = len(bits)
        if bits:
            hb[m] = bits[-1]
        top = sorted(bits, reverse=True)[:5]
        v = 0
        for k in range(5):
            v = (v << 4) | (top[k] if k < len(top) else 0)
        t5[m] = v
        best = -1
        for t in range(12, 3, -1):  # straight with top card t (t>=4 normal)
            if all(m >> (t - j) & 1 for j in range(5)):
                best = t
                break
        if best < 0 and all(m >> j & 1 for j in range(4)) and (m >> 12 & 1):
            best = 3  # wheel
        st[m] = best
    return hb, pc, st, t5


HB, PC, ST, T5 = _tables()


@njit(cache=True, inline="always")
def eval7(s0, s1, s2, s3, HB, PC, ST, T5):
    """Hand value from 4 suit rank-masks (13 bit) of 7 cards. Higher is better."""
    ones = s0 | s1 | s2 | s3
    # flush
    fm = -1
    if PC[s0] >= 5:
        fm = s0
    elif PC[s1] >= 5:
        fm = s1
    elif PC[s2] >= 5:
        fm = s2
    elif PC[s3] >= 5:
        fm = s3
    if fm >= 0:
        sf = ST[fm]
        if sf >= 0:
            return (8 << 24) | sf
    q = s0 & s1 & s2 & s3
    if q:
        hq = HB[q]
        k = HB[ones & ~(1 << hq)]
        return (7 << 24) | (hq << 4) | k
    t = (s0 & s1 & s2) | (s0 & s1 & s3) | (s0 & s2 & s3) | (s1 & s2 & s3)
    p = (s0 & s1) | (s0 & s2) | (s0 & s3) | (s1 & s2) | (s1 & s3) | (s2 & s3)
    if t:
        ht = HB[t]
        p2 = p & ~(1 << ht)
        if p2:
            return (6 << 24) | (ht << 4) | HB[p2]
    if fm >= 0:
        return (5 << 24) | T5[fm]
    sv = ST[ones]
    if sv >= 0:
        return (4 << 24) | sv
    if t:
        ht = HB[t]
        return (3 << 24) | (ht << 8) | (T5[ones & ~(1 << ht)] >> 12)
    if p:
        h1 = HB[p]
        p &= ~(1 << h1)
        if p:
            h2 = HB[p]
            k = HB[ones & ~(1 << h1) & ~(1 << h2)]
            return (2 << 24) | (h1 << 8) | (h2 << 4) | k
        return (1 << 24) | (h1 << 12) | (T5[ones & ~(1 << h1)] >> 8)
    return T5[ones]
