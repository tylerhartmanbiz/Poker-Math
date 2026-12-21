"""Exact heads-up 169x169 all-in equity tables, combo-count tensors and Monte-Carlo 3-way equities.

HU method (exact): for every board (all C(52,5)=2,598,960) evaluate all 1326 hole combos once, then
compare one representative combo of each of the 169 classes against every combo (suit symmetry makes
the class representative sufficient).  Equity(A,B) is then the exact average over every combo pair /
board with card removal.  3-way: Monte Carlo over uniformly sampled disjoint combo triples + boards
for every unordered class triple (see N3_SAMPLES; standard error ~ 0.45/sqrt(N) per entry).
"""
import os
import time
import numpy as np
from numba import njit, prange, set_num_threads
from .cards import HB, PC, ST, T5, eval7, class_combos

DATA_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "data", "processed", "pushfold"))
HU_FILE = os.path.join(DATA_DIR, "hu_equity.npz")
TRI_FILE = os.path.join(DATA_DIR, "tri_equity.npz")
N3_SAMPLES = 20000
N_BOARDS = 1712304  # C(48,5): boards disjoint from 4 given cards

_HC, _CL = class_combos()


@njit(cache=True)
def _hu_chunk(tid, nthr, hc, hm, reps, acc_w, acc_t, HB, PC, ST, T5, pmax):
    vals = np.empty(1326, np.int32)
    ra = np.empty(5, np.int64)
    ms = np.zeros(4, np.int64)
    # enumerate (c1,c2) prefixes round-robin
    pid = 0
    for c1 in range(52):
        for c2 in range(c1 + 1, 52):
            pid += 1
            if (pid - 1) % nthr != tid or pid > pmax:
                continue
            for c3 in range(c2 + 1, 52):
                for c4 in range(c3 + 1, 52):
                    for c5 in range(c4 + 1, 52):
                        bm = (1 << c1) | (1 << c2) | (1 << c3) | (1 << c4) | (1 << c5)
                        b0 = 0; b1 = 0; b2 = 0; b3 = 0
                        for c in (c1, c2, c3, c4, c5):
                            s = c & 3
                            bit = 1 << (c >> 2)
                            if s == 0: b0 |= bit
                            elif s == 1: b1 |= bit
                            elif s == 2: b2 |= bit
                            else: b3 |= bit
                        for h in range(1326):
                            if hm[h] & bm:
                                vals[h] = 1 << 30
                            else:
                                x0 = b0; x1 = b1; x2 = b2; x3 = b3
                                for c in (hc[h, 0], hc[h, 1]):
                                    s = c & 3
                                    bit = 1 << (c >> 2)
                                    if s == 0: x0 |= bit
                                    elif s == 1: x1 |= bit
                                    elif s == 2: x2 |= bit
                                    else: x3 |= bit
                                vals[h] = eval7(x0, x1, x2, x3, HB, PC, ST, T5)
                        for a in range(169):
                            ha = reps[a]
                            if hm[ha] & bm:
                                continue
                            va = vals[ha]
                            for b in range(1326):
                                vb = vals[b]
                                acc_w[a, b] += va > vb
                                acc_t[a, b] += va == vb


@njit(parallel=True, cache=True)
def _hu_all(nthr, hc, hm, reps, HB, PC, ST, T5, pmax):
    acc_w = np.zeros((nthr, 169, 1326), np.int32)
    acc_t = np.zeros((nthr, 169, 1326), np.int32)
    for t in prange(nthr):
        _hu_chunk(t, nthr, hc, hm, reps, acc_w[t], acc_t[t], HB, PC, ST, T5, pmax)
    return acc_w, acc_t


def _hole_masks():
    hm = (np.int64(1) << _HC[:, 0].astype(np.int64)) | (np.int64(1) << _HC[:, 1].astype(np.int64))
    reps = np.zeros(169, np.int64)
    seen = set()
    for i, c in enumerate(_CL):
        if int(c) not in seen:
            seen.add(int(c)); reps[c] = i
    return hm, reps


def compute_hu(nthr=10, verbose=True):
    t0 = time.time()
    set_num_threads(nthr)
    hm, reps = _hole_masks()
    aw, at = _hu_all(nthr, _HC.astype(np.int64), hm, reps, HB, PC, ST, T5, 10**9)
    W = aw.sum(0, dtype=np.int64); T = at.sum(0, dtype=np.int64)
    K2 = np.zeros((169, 169), np.int64)
    win = np.zeros((169, 169)); tie = np.zeros((169, 169))
    for a in range(169):
        ok = (hm & hm[reps[a]]) == 0
        for b in range(169):
            sel = ok & (_CL == b)
            n = int(sel.sum())
            K2[a, b] = n
            if n:
                win[a, b] = W[a, sel].sum() / (n * N_BOARDS)
                tie[a, b] = T[a, sel].sum() / (n * N_BOARDS)
    eq = win + 0.5 * tie
    np.savez(HU_FILE, eq=eq, win=win, tie=tie, K2=K2)
    if verbose:
        print(f"HU equities done in {time.time()-t0:.0f}s")
    return eq, win, tie, K2


@njit(cache=True)
def _k3(hc, hm, cl, reps):
    K = np.zeros((169, 169, 169), np.int16)
    for a in range(169):
        ma = hm[reps[a]]
        for b in range(1326):
            if hm[b] & ma:
                continue
            mb = ma | hm[b]
            for c in range(1326):
                if hm[c] & mb:
                    continue
                K[a, cl[b], cl[c]] += 1
    return K


@njit(cache=True)
def _xs(s):
    s ^= (s << np.uint64(13)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    s ^= s >> np.uint64(7)
    s ^= (s << np.uint64(17)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return s


@njit(parallel=True, cache=True)
def _tri_mc(triples, nsamp, combo_start, combo_list, hc, HB, PC, ST, T5):
    nt = triples.shape[0]
    out = np.zeros((nt, 3), np.float32)
    for ti in prange(nt):
        cls = triples[ti]
        s = np.uint64(ti * 2654435761 + 88172645463325252) | np.uint64(1)
        for _ in range(10):
            s = _xs(s)
        ncomb = np.empty(3, np.int64)
        for k in range(3):
            ncomb[k] = combo_start[cls[k] + 1] - combo_start[cls[k]]
        acc = np.zeros(3)
        done = 0
        tries = 0
        while done < nsamp and tries < nsamp * 50:
            tries += 1
            used = np.int64(0)
            ok = True
            hh = np.empty(3, np.int64)
            for k in range(3):
                s = _xs(s)
                idx = combo_list[combo_start[cls[k]] + np.int64(s % np.uint64(ncomb[k]))]
                m = (np.int64(1) << hc[idx, 0]) | (np.int64(1) << hc[idx, 1])
                if used & m:
                    ok = False
                    break
                used |= m
                hh[k] = idx
            if not ok:
                continue
            bm0 = 0; bm1 = 0; bm2 = 0; bm3 = 0
            n = 0
            while n < 5:
                s = _xs(s)
                c = np.int64(s % np.uint64(52))
                if used & (np.int64(1) << c):
                    continue
                used |= np.int64(1) << c
                n += 1
                sb = c & 3
                bit = 1 << (c >> 2)
                if sb == 0: bm0 |= bit
                elif sb == 1: bm1 |= bit
                elif sb == 2: bm2 |= bit
                else: bm3 |= bit
            best = -1
            v = np.empty(3, np.int64)
            for k in range(3):
                x0 = bm0; x1 = bm1; x2 = bm2; x3 = bm3
                for j in range(2):
                    c = hc[hh[k], j]
                    sb = c & 3
                    bit = 1 << (c >> 2)
                    if sb == 0: x0 |= bit
                    elif sb == 1: x1 |= bit
                    elif sb == 2: x2 |= bit
                    else: x3 |= bit
                v[k] = eval7(x0, x1, x2, x3, HB, PC, ST, T5)
                if v[k] > best:
                    best = v[k]
            nw = 0
            for k in range(3):
                if v[k] == best:
                    nw += 1
            for k in range(3):
                if v[k] == best:
                    acc[k] += 1.0 / nw
            done += 1
        for k in range(3):
            out[ti, k] = acc[k] / done if done else 1.0 / 3
    return out


def compute_tri(nthr=10, nsamp=N3_SAMPLES, verbose=True):
    t0 = time.time()
    set_num_threads(nthr)
    hm, reps = _hole_masks()
    K3 = _k3(_HC.astype(np.int64), hm, _CL.astype(np.int64), reps)
    order = np.argsort(_CL, kind="stable")
    combo_list = order.astype(np.int64)
    combo_start = np.concatenate([[0], np.cumsum(np.bincount(_CL, minlength=169))]).astype(np.int64)
    tr = np.array([(i, j, k) for i in range(169) for j in range(i, 169) for k in range(j, 169)], dtype=np.int64)
    if verbose:
        print(f"{len(tr)} unordered class triples, {nsamp} samples each", flush=True)
    res = _tri_mc(tr, nsamp, combo_start, combo_list, _HC.astype(np.int64), HB, PC, ST, T5)
    S3 = np.full((169, 169, 169), 1 / 3, np.float32)
    for (i, j, k), r in zip(tr, res):
        r = r.astype(np.float64)
        # symmetrise equal classes
        for grp in ({i, j, k},):
            pass
        cl = [i, j, k]
        for c in set(cl):
            idxs = [p for p in range(3) if cl[p] == c]
            r[idxs] = r[idxs].mean()
        for p in ((0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)):
            S3[cl[p[0]], cl[p[1]], cl[p[2]]] = r[p[0]]
    np.savez(TRI_FILE, S3=S3, K3=K3.astype(np.uint8), nsamp=nsamp)
    if verbose:
        print(f"3-way tables done in {time.time()-t0:.0f}s")
    return S3, K3


_cache = {}


def load(build=True):
    """Return dict with eq, win, tie, K2 (HU) and S3, K3 (3-way). Builds + caches on first use."""
    if "hu" not in _cache:
        os.makedirs(DATA_DIR, exist_ok=True)
        if not os.path.exists(HU_FILE):
            if not build:
                raise FileNotFoundError(HU_FILE)
            compute_hu()
        z = np.load(HU_FILE)
        _cache["hu"] = {k: z[k] for k in ("eq", "win", "tie", "K2")}
    return _cache["hu"]


def load_tri(build=True):
    if "tri" not in _cache:
        os.makedirs(DATA_DIR, exist_ok=True)
        if not os.path.exists(TRI_FILE):
            if not build:
                raise FileNotFoundError(TRI_FILE)
            compute_tri()
        z = np.load(TRI_FILE)
        _cache["tri"] = {"S3": z["S3"], "K3": z["K3"].astype(np.float32)}
    return _cache["tri"]


if __name__ == "__main__":
    import sys
    if "hu" in sys.argv or len(sys.argv) == 1:
        compute_hu()
    if "tri" in sys.argv or len(sys.argv) == 1:
        compute_tri()
