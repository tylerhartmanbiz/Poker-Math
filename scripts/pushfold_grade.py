#!/usr/bin/env python
"""CLI for the push/fold Nash grader.

  pushfold_grade.py build-equity               # (re)build HU exact + 3-way MC tables
  pushfold_grade.py solve --n 6 --stacks 10 12 9 15 20 11 --ante 1 --ante-mode bb [--mode icm --payouts 50 30 20]
  pushfold_grade.py grade --n 2 --stacks 10 10 --hero SB --hand K2o --action jam
  pushfold_grade.py grade --n 6 --stacks ... --hero BB --facing-jammer BTN --hand A9o --action call
  pushfold_grade.py batch in.jsonl out.jsonl
  pushfold_grade.py validate [a b c speed]
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
import importlib  # noqa: E402
G = importlib.import_module('pushfold.grade')
from pushfold.model import Spot, position_names  # noqa: E402
from pushfold.cards import CLASS_NAMES  # noqa: E402


def spot_args(p):
    p.add_argument("--n", type=int, required=True)
    p.add_argument("--stacks", type=float, nargs="+", required=True, help="in bb, acting order (SB,BB last)")
    p.add_argument("--sb", type=float, default=0.5)
    p.add_argument("--bb", type=float, default=1.0)
    p.add_argument("--ante", type=float, default=0.0)
    p.add_argument("--ante-mode", default="per_player", choices=["per_player", "bb"])
    p.add_argument("--mode", default="chip", choices=["chip", "icm"])
    p.add_argument("--payouts", type=float, nargs="+")
    p.add_argument("--tol", type=float, default=1e-3, help="solver tolerance in bb")


def mk(a):
    return Spot(a.n, a.stacks, a.sb, a.bb, a.ante, a.ante_mode, a.mode, a.payouts)


def top_hands(v, k=12):
    ids = [i for i in sorted(range(169), key=lambda i: -v[i]) if v[i] > 0.5]
    return " ".join(CLASS_NAMES[i] for i in ids[:k]) + (" ..." if len(ids) > k else "")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("build-equity")
    s = sub.add_parser("solve"); spot_args(s)
    g = sub.add_parser("grade"); spot_args(g)
    g.add_argument("--hero", required=True); g.add_argument("--hand", required=True)
    g.add_argument("--action", required=True)
    g.add_argument("--facing-jammer"); g.add_argument("--facing-caller")
    b = sub.add_parser("batch"); b.add_argument("inp"); b.add_argument("out")
    v = sub.add_parser("validate"); v.add_argument("which", nargs="*", default=["a", "b", "c", "speed"])
    a = ap.parse_args()
    if a.cmd == "build-equity":
        from pushfold import equity as E
        E.compute_hu(); E.compute_tri()
    elif a.cmd == "solve":
        sp = mk(a)
        sol = G.solve_spot(sp, tol_bb=a.tol)
        names = position_names(sp.n)
        print(f"solved in {sol.seconds:.1f}s, {sol.iters} iterations, gap {sol.gap:.5f} bb")
        for nd, pc in G.range_summary(sol).items():
            if nd[0] == "J" or (nd[0] == "C1" and pc > 0.05):
                lab = f"{names[nd[1]]} jam" if nd[0] == "J" else f"{names[nd[1]]} calls {names[nd[2]]}"
                print(f"  {lab:22s} {pc:5.1f}%  {top_hands(sol.strat[nd])}")
    elif a.cmd == "grade":
        sp = mk(a)
        fac = None
        if a.facing_jammer is not None:
            fac = {"jammer": a.facing_jammer, "caller": a.facing_caller}
        print(json.dumps(G.grade(sp, a.hand, a.action, hero=a.hero, facing=fac, tol_bb=a.tol), indent=1))
    elif a.cmd == "batch":
        G.grade_batch(a.inp, a.out)
    elif a.cmd == "validate":
        from pushfold import validate
        validate.run(tuple(a.which))


if __name__ == "__main__":
    main()
