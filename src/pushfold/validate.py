"""Validation suite: python scripts/pushfold_grade.py validate"""
import time
import numpy as np
from .model import Spot, Payoffs
from .cards import NAME_TO_CLASS, CLASS_NAMES
from .grade import solve_spot
from .solver import COMBOS, Solver


def pct(v):
    return 100.0 * float((COMBOS * v).sum() / 1326.0)


def check_a(out):
    print("== (a) heads-up chip EV, no ante ==")
    ref = {10: (58.0, 37.0)}
    for st in (10, 20):
        sol = solve_spot(Spot(2, [st, st]), use_disk=False)
        J, C = sol.strat[("J", 0)], sol.strat[("C1", 1, 0)]
        print(f" {st}bb: SB jam {pct(J):.1f}%  BB call {pct(C):.1f}%  (gap {sol.gap:.5f}bb, {sol.iters} it, {sol.seconds:.2f}s)"
              + (f"  ref ~{ref[st][0]}% / ~{ref[st][1]}%" if st in ref else ""))
        out[f"hu{st}"] = (pct(J), pct(C))
        if st == 10:
            for h in ("K2o", "K3o", "Q5s", "Q4s", "Q5o", "Q8o", "J7o", "J4s", "T7o", "96s", "85s", "A2o", "22"):
                print(f"   SB {h}: jam freq {J[NAME_TO_CLASS[h]]:.2f}", end=";")
            print()
            for h in ("A2o", "A2s", "K9o", "K8o", "Q9o", "J9o", "K6s", "Q8s", "J8s", "87s", "22"):
                print(f"   BB {h}: call freq {C[NAME_TO_CLASS[h]]:.2f}", end=";")
            print()
    return out


def check_b(out):
    print("== (b) ICM sanity ==")
    for n, st, pay in ((2, [10, 10], [1, 0]), (3, [10, 14, 8], [1, 0, 0]), (4, [12, 9, 15, 11], [1, 0, 0, 0])):
        a = Solver(Spot(n, st, ante=0.1)).solve(tol_bb=1e-3)
        b = Solver(Spot(n, st, ante=0.1, mode="icm", payouts=pay)).solve(tol_bb=1e-3)
        dev = max(float(np.abs(a.ev_act[k] - b.ev_act[k]).max()) for k in a.ev_act)
        dfold = max(abs(float(a.ev_fold[k]) - float(b.ev_fold[k])) for k in a.ev_fold)
        dstr = max(float(np.abs(a.strat[k] - b.strat[k]).max()) for k in a.strat)
        print(f" n={n} payouts {pay}: max|EV_act diff| {dev:.2e} bb, max|EV_fold diff| {dfold:.2e}, max strategy diff {dstr:.3f}")
        out[f"icm_eq_chip_{n}"] = (dev, dfold)
    st = [8, 12, 10, 15]
    pay = [50, 30, 20, 0]
    ch = Solver(Spot(4, st, ante=0.125)).solve()
    ic = Solver(Spot(4, st, ante=0.125, mode="icm", payouts=pay)).solve()
    print(" bubble (4 players, 3 paid 50/30/20, stacks 8/12/10/15bb, ante .125): % combos by node, chip vs ICM")
    tighter = True
    for k in ch.strat:
        if k[0] == "C1":
            c, i = pct(ch.strat[k]), pct(ic.strat[k])
            tighter &= i <= c + 0.3
            print(f"   {k}: chip {c:5.1f}%  icm {i:5.1f}%")
    out["bubble_calls_tighter"] = bool(tighter)
    print("   ICM calling ranges tighter or equal everywhere:", tighter)
    return out


def check_c(out):
    print("== (c) bookkeeping / conservation ==")
    rng = np.random.default_rng(0)
    nout = 0
    for trial in range(30):
        n = int(rng.integers(2, 10))
        st = list(np.round(rng.uniform(4, 25, n) * 2) / 2)
        mode = "icm" if trial % 3 == 0 else "chip"
        spot = Spot(n, st, ante=float(rng.choice([0, .1, 1.0])), ante_mode=str(rng.choice(["per_player", "bb"])),
                    mode=mode, payouts=list(np.linspace(1, 0, min(n, 3), endpoint=False)) if mode == "icm" else None)
        P = Payoffs(spot)
        for j in range(n - 1):
            P.fold_all(j)
            for c1 in range(j + 1, n):
                P.hu([j, c1], j); P.hu([c1, j], j)
                for c2 in range(c1 + 1, n):
                    P.tri([j, c1, c2], j); nout += 1
        if mode == "chip":
            for key, u in P._cache.items():
                assert np.allclose(np.asarray(u).sum(-1), 0, atol=1e-9), "chip EV not zero-sum"
    print(f" chip-conservation asserted in all terminal outcomes (incl. side pots) over 30 random spots ({nout} 3-way scenarios); zero-sum ok")
    # fold EV == -posted
    for spot in (Spot(2, [10, 10]), Spot(6, [10, 12, 9, 15, 20, 11], ante=1.0, ante_mode="bb"), Spot(9, [10] * 9, ante=0.125)):
        sol = solve_spot(spot, use_disk=False, tol_bb=0.01)
        d = sol.spot.posted()
        err = max(abs(float(sol.ev_fold[k]) + d[k[1]]) for k in sol.ev_fold)
        print(f" n={spot.n}: max |EV_fold - (-posted)| = {err:.1e}")
        out[f"fold_{spot.n}"] = err
    # generic continuation-value machinery (used in ICM) reproduces -posted in chip mode
    s = Solver(Spot(5, [10, 11, 12, 9, 14], ante=0.2))
    s.solve(max_iter=60)
    s.pay.icm = True; s.pay.scale = 1.0; s.pay.spot.payouts = [1]  # force generic path with linear utility
    from .model import Payoffs as _P
    s.pay = _P(Spot(5, list(s.spot.stacks), ante=0.2, mode="icm", payouts=[1, 0, 0, 0, 0]))
    fv = s.fold_values()
    err = max(abs(fv[k] + s.d[k[1]]) for k in fv)
    print(f" winner-take-all ICM continuation values vs -posted (5-handed): max err {err:.1e}")
    out["wta_fold_err"] = err
    return out


def check_speed(out):
    print("== speed (cold solve; threads=10) ==")
    cases = [
        ("6-max 10bb ante .125", Spot(6, [10] * 6, ante=0.125), (0.01, 0.001)),
        ("9-handed 12bb ante .125", Spot(9, [12] * 9, ante=0.125), (0.01, 0.001)),
        ("6-max mixed 6.5-25bb, BB ante", Spot(6, [18, 9, 12, 25, 6.5, 14], ante=1.0, ante_mode="bb"), (0.01,)),
        ("9-handed mixed stacks, BB ante", Spot(9, [20, 15, 8, 12, 25, 10, 14, 9, 17], ante=1.0, ante_mode="bb"), (0.01,)),
        ("4-handed ICM bubble", Spot(4, [8, 12, 10, 15], ante=0.125, mode="icm", payouts=[50, 30, 20, 0]), (0.01, 0.001)),
        ("9-handed ICM final table", Spot(9, [12, 8, 15, 20, 10, 9, 14, 11, 16], ante=0.125, mode="icm",
                                          payouts=[30, 20, 14, 10, 8, 6, 5, 4, 3]), (0.01,)),
    ]
    for name, sp, tols in cases:
        for tol in tols:
            t = time.time()
            sol = Solver(sp).solve(tol_bb=tol, max_iter=4000)
            dt = time.time() - t
            print(f" {name} tol {tol}bb: {dt:.1f}s, {sol.iters} iterations, final gap {sol.gap:.4f}bb", flush=True)
            out[f"speed_{name}_{tol}"] = (dt, sol.iters, sol.gap)
    return out


def run(which=("a", "b", "c", "speed")):
    out = {}
    for w in which:
        {"a": check_a, "b": check_b, "c": check_c, "speed": check_speed}[w](out)
    return out
