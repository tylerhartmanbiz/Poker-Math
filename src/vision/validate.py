"""Independent correctness checks: card uniqueness, equity vs. the broadcast's own equity numbers, pot arithmetic."""
from __future__ import annotations
import itertools, random
from functools import lru_cache
from treys import Card, Evaluator

_EV = Evaluator()
_DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]


def _c(code):
    return Card.new(code[0].upper() + code[1].lower())


def equity(holes, board, mc=6000, dead=()):
    """cached wrapper. `dead` = other known cards (folded players' holes; the broadcast excludes them too)."""
    return list(_equity_cached(tuple(tuple(h) for h in holes), tuple(board), mc, tuple(sorted(dead))))


@lru_cache(maxsize=20000)
def _equity_cached(holes, board, mc, dead):
    return tuple(_equity(list(map(list, holes)), list(board), mc, None, dead))


def _equity(holes, board, mc=6000, rng=None, dead=()):
    """Exact (board>=3 -> enumerate runouts; <=2 cards remaining combos) else Monte-Carlo. Returns % per player (ties split)."""
    used = set(sum(holes, [])) | set(board) | set(dead)
    deck = [c for c in _DECK if c not in used]
    need = 5 - len(board)
    H = [[_c(c) for c in h] for h in holes]
    B = [_c(c) for c in board]
    wins = [0.0] * len(holes)
    n = 0

    def score(runout):
        nonlocal n
        full = B + list(runout)
        sc = [_EV.evaluate(full, h) for h in H]
        best = min(sc)
        winners = [i for i, s in enumerate(sc) if s == best]
        for i in winners:
            wins[i] += 1.0 / len(winners)
        n += 1

    if need == 0:
        score([])
    elif need <= 2:
        for ro in itertools.combinations([_c(c) for c in deck], need):
            score(ro)
    else:
        rng = rng or random.Random(1)
        dk = [_c(c) for c in deck]
        for _ in range(mc):
            score(rng.sample(dk, need))
    return [100.0 * w / n for w in wins]


def cards_unique(cards: list[str]) -> bool:
    cards = [c for c in cards if c and c != "??"]
    return len(cards) == len(set(cards))
