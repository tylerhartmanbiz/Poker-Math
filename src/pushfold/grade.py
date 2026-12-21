"""Grading API: EV of every option for a real hand vs. the Nash equilibrium of the table."""
import hashlib
import json
import os
import pickle
import time
import numpy as np
from .cards import parse_hand, CLASS_NAMES
from .model import Spot, position_names
from . import equity as EQ

_SOL_MEM = {}
_SOL_DIR = os.path.join(EQ.DATA_DIR, "solutions")
STACK_ROUND = 0.5
_JAM = {"jam", "push", "shove", "allin", "all-in", "all_in", "j"}
_CALL = {"call", "c"}
_FOLD = {"fold", "f"}


def _as_spot(d):
    if isinstance(d, Spot):
        return d
    keys = ("n", "stacks", "sb", "bb", "ante", "ante_mode", "mode", "payouts")
    return Spot(**{k: d[k] for k in keys if k in d and d[k] is not None})


def _hash(key):
    return hashlib.sha1(repr(key).encode()).hexdigest()[:20]


def solve_spot(spot, rnd=STACK_ROUND, tol_bb=1e-3, use_disk=True, max_iter=2000, verbose=False):
    """Solve (or fetch from cache) the equilibrium for a spot. Cached by (n, stacks rounded to `rnd` bb,
    blinds, antes, mode, payouts)."""
    from .solver import Solver
    spot = _as_spot(spot)
    key = spot.key(rnd) + (tol_bb,)
    if key in _SOL_MEM:
        return _SOL_MEM[key]
    f = os.path.join(_SOL_DIR, _hash(key) + ".pkl")
    if use_disk and os.path.exists(f):
        with open(f, "rb") as fh:
            sol = pickle.load(fh)
        _SOL_MEM[key] = sol
        return sol
    rs = spot.rounded(rnd)
    sol = Solver(rs).solve(tol_bb=tol_bb, max_iter=max_iter, verbose=verbose)
    sol.cached = False
    _SOL_MEM[key] = sol
    if use_disk:
        os.makedirs(_SOL_DIR, exist_ok=True)
        with open(f, "wb") as fh:
            pickle.dump(sol, fh)
    return sol


def _pos(x, n):
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, str) and x.isdigit():
        return int(x)
    names = position_names(n)
    return names.index(x.upper() if x.upper() in names else x)


def node_for(spot, hero, facing=None):
    n = spot.n
    p = _pos(hero, n)
    if not facing:
        if p > n - 2:
            raise ValueError("BB never has a first-in decision (everyone folded to him)")
        return ("J", p)
    j = _pos(facing["jammer"], n)
    q = facing.get("caller")
    if q is None:
        if not j < p:
            raise ValueError("hero must act after the jammer")
        return ("C1", p, j)
    q = _pos(q, n)
    if not j < q < p:
        raise ValueError("need jammer < caller < hero in acting order")
    return ("C2", p, j, q)


def pot_before(spot, node):
    d = spot.posted()
    S = np.array(spot.stacks)
    pot = float(d.sum())
    if node[0] == "J":
        return pot
    j = node[2]
    others = [i for i in range(spot.n) if i != j]
    bet = min(S[j], max(S[i] for i in others)) - d[j]
    pot += bet
    if node[0] == "C2":
        q = node[3]
        pot += min(S[q], S[j]) - d[q]
    return pot


def grade(spot, hero_hand, action, hero=None, facing=None, sol=None, rnd=STACK_ROUND, tol_bb=1e-3):
    """Grade `action` ('jam'/'call'/'fold') for `hero_hand` (e.g. 'AsKd' or 'AKo') at seat `hero`.

    facing=None: action folded to hero (jam/fold); facing={'jammer': j, 'caller': q|None}: hero faces a jam.
    All EVs are in big blinds relative to the stack before posting (fold = -posted).
    """
    if isinstance(spot, dict):
        hero = spot.get("hero", hero)
        facing = spot.get("facing", facing)
    spot = _as_spot(spot)
    if hero is None:
        raise ValueError("hero position required")
    sol = sol or solve_spot(spot, rnd=rnd, tol_bb=tol_bb)
    node = node_for(sol.spot, hero, facing)
    c = parse_hand(hero_hand)
    ev_fold = float(sol.ev_fold[node])
    ev_act = float(sol.ev_act[node][c])
    sigma = float(sol.strat[node][c])
    a = str(action).lower()
    if a in _FOLD:
        chosen, freq = ev_fold, 1.0 - sigma
    elif (node[0] == "J" and a in _JAM) or (node[0] != "J" and a in _CALL) or a in ("act",):
        chosen, freq = ev_act, sigma
    else:
        raise ValueError(f"action {action!r} not valid at node {node}")
    best = max(ev_fold, ev_act)
    bb = sol.spot.bb
    loss = max(best - chosen, 0.0)
    pot = pot_before(sol.spot, node)
    return {
        "node": list(node),
        "hero_class": CLASS_NAMES[c],
        "mode": sol.spot.mode,
        "ev_fold": ev_fold / bb,
        "ev_jam_or_call": ev_act / bb,
        "ev_chosen": chosen / bb,
        "ev_best": best / bb,
        "best_action": ("fold" if ev_fold >= ev_act else ("jam" if node[0] == "J" else "call")),
        "ev_loss": loss / bb,
        "ev_loss_pct_pot": 100.0 * loss / pot,
        "pot_before_action_bb": pot / bb,
        "nash_freq_of_action": freq,
        "solver_gap_bb": sol.gap,
        "solved_stacks": list(sol.spot.stacks),
    }


def grade_batch(in_path, out_path, rnd=STACK_ROUND, tol_bb=1e-3, verbose=True):
    """JSONL in -> JSONL out. Each line: spot fields (n, stacks, sb, bb, ante, ante_mode, mode, payouts) +
    hero, facing, hero_hand, action (+ any passthrough id fields, echoed in `meta`)."""
    t0 = time.time()
    nok = nerr = 0
    with open(in_path) as fi, open(out_path, "w") as fo:
        for line in fi:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            try:
                res = grade(rec, rec["hero_hand"], rec["action"], rnd=rnd, tol_bb=tol_bb)
                nok += 1
            except Exception as e:  # keep batch going
                res = {"error": f"{type(e).__name__}: {e}"}
                nerr += 1
            res["meta"] = {k: rec[k] for k in rec if k not in ("stacks", "payouts")}
            fo.write(json.dumps(res) + "\n")
    if verbose:
        print(f"graded {nok} ok, {nerr} errors in {time.time()-t0:.1f}s; {len(_SOL_MEM)} distinct solves")
    return nok, nerr


def range_summary(sol):
    """Percent of combos in each strategy node."""
    from .solver import COMBOS
    return {nd: 100.0 * float((COMBOS * s).sum() / 1326.0) for nd, s in sol.strat.items()}
