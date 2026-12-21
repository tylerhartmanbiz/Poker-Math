"""Malmuth-Harville ICM (bitmask DP, exact for <=~12 players)."""
import numpy as np
from numba import njit


@njit(cache=True)
def _harville(s, pay):
    n = s.shape[0]
    full = 1 << n
    q = np.zeros(full)
    sm = np.zeros(full)
    q[0] = 1.0
    eq = np.zeros(n)
    total = s.sum()
    for mask in range(full):
        if mask:
            low = mask & -mask
            i = 0
            while (1 << i) != low:
                i += 1
            sm[mask] = sm[mask ^ low] + s[i]
        if q[mask] == 0.0:
            continue
        k = 0
        for i in range(n):
            if mask >> i & 1:
                k += 1
        if k >= n:
            continue
        rem = total - sm[mask]
        if rem <= 0:
            continue
        for i in range(n):
            if not (mask >> i & 1):
                p = q[mask] * s[i] / rem
                q[mask | (1 << i)] += p
                eq[i] += p * pay[k]
    return eq


def icm_equity(stacks, payouts):
    """ICM prize equity per player. Zero-stack players (eliminated simultaneously) split the
    payouts of the places they occupy equally."""
    stacks = np.asarray(stacks, float)
    n = len(stacks)
    pay = np.zeros(n)
    pl = list(payouts)[:n]
    pay[: len(pl)] = pl
    pos = stacks > 1e-9
    m = int(pos.sum())
    eq = np.zeros(n)
    if m == 0:
        return np.full(n, pay.mean())
    eq[pos] = _harville(stacks[pos].copy(), pay[:m].copy())
    if m < n:
        eq[~pos] = pay[m:].mean()
    return eq
