"""Spot definition, posted amounts, side-pot layering and terminal utilities.

Players are indexed in acting order. n>=3: [EP..., BTN, SB, BB]; n==2: [SB(button), BB].
Stacks are *starting* stacks (before blinds/antes), in big blinds (or any consistent unit).
"""
from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np
from .icm import icm_equity

_NAMES6 = ["UTG", "HJ", "CO", "BTN", "SB", "BB"]


def position_names(n):
    if n == 2:
        return ["SB", "BB"]
    if n <= 6:
        return _NAMES6[6 - n:] if n < 6 else _NAMES6[:]
    return ["UTG"] + [f"UTG+{i}" for i in range(1, n - 5)] + _NAMES6[1:]


@dataclass
class Spot:
    n: int
    stacks: List[float]
    sb: float = 0.5
    bb: float = 1.0
    ante: float = 0.0
    ante_mode: str = "per_player"   # 'per_player' (every player posts `ante`) or 'bb' (BB posts `ante` for the table)
    mode: str = "chip"              # 'chip' or 'icm'
    payouts: Optional[List[float]] = None

    def __post_init__(self):
        if len(self.stacks) != self.n:
            raise ValueError("stacks length must equal n")
        if not 2 <= self.n <= 9:
            raise ValueError("n must be 2..9")
        if self.mode == "icm" and not self.payouts:
            raise ValueError("icm mode needs payouts")
        self.stacks = [float(x) for x in self.stacks]
        if self.ante_mode not in ("per_player", "bb"):
            raise ValueError("ante_mode")

    def posted(self) -> np.ndarray:
        d = np.zeros(self.n)
        sbi, bbi = (0, 1) if self.n == 2 else (self.n - 2, self.n - 1)
        d[sbi] += self.sb
        d[bbi] += self.bb
        if self.ante_mode == "per_player":
            d += self.ante
        else:
            d[bbi] += self.ante
        return np.minimum(d, self.stacks)

    def key(self, rnd=0.5):
        r = (lambda x: round(round(x / rnd) * rnd, 4)) if rnd else (lambda x: round(x, 4))
        return (self.n, tuple(r(s) for s in self.stacks), self.sb, self.bb, self.ante, self.ante_mode,
                self.mode, tuple(self.payouts) if self.payouts else None)

    def rounded(self, rnd=0.5):
        if not rnd:
            return self
        return Spot(self.n, [max(round(round(s / rnd) * rnd, 4), rnd) for s in self.stacks], self.sb, self.bb,
                    self.ante, self.ante_mode, self.mode, self.payouts)


class Payoffs:
    """Terminal utilities (change vs. starting stacks; chips, or ICM chip-equivalents)."""

    def __init__(self, spot: Spot):
        self.spot = spot
        self.n = spot.n
        self.S = np.array(spot.stacks, float)
        self.d = spot.posted()
        if (self.S < self.d - 1e-9).any() or self.S.min() < spot.bb + (spot.ante if spot.ante_mode == "per_player" else 0):
            raise ValueError("every stack must cover the blind/ante it must post")
        self.icm = spot.mode == "icm"
        if self.icm:
            self.scale = self.S.sum() / float(sum(spot.payouts))
            self._icm0 = icm_equity(self.S, spot.payouts)
        self._cache = {}

    def util(self, final):
        if not self.icm:
            return final - self.S
        return self.scale * (icm_equity(final, self.spot.payouts) - self._icm0)

    def fold_all(self, j):
        """Everyone folds to jammer j (n-vector of utilities)."""
        key = ("f", j)
        if key not in self._cache:
            final = self.S - self.d
            final[j] = self.S[j] + self.d.sum() - self.d[j]
            self._cache[key] = self.util(final)
        return self._cache[key]

    def bb_walk(self):
        """Everyone folds to the BB (no decision)."""
        return self.fold_all(self.n - 1)

    def commits(self, players, jammer):
        S = self.S
        t = {}
        callers = [p for p in players if p != jammer]
        t[jammer] = min(S[jammer], max(S[c] for c in callers))
        for c in callers:
            t[c] = min(S[c], S[jammer])
        return t

    def showdown(self, players, jammer, outcomes):
        """Utilities for given finishing structure.
        outcomes: list of rank tuples (rank per role in `players`, lower = better, equal = tie).
        Returns array (len(outcomes), n)."""
        key = ("s", tuple(players), jammer, tuple(outcomes))
        if key in self._cache:
            return self._cache[key]
        t = self.commits(players, jammer)
        dead = float(sum(self.d[i] for i in range(self.n) if i not in players))
        levels = sorted(set(round(v, 9) for v in t.values()))
        res = []
        for rk in outcomes:
            final = self.S - self.d
            for p in players:
                final[p] = self.S[p] - t[p]
            prev = 0.0
            for li, L in enumerate(levels):
                elig = [r for r, p in enumerate(players) if t[p] >= L - 1e-9]
                amount = (L - prev) * len(elig) + (dead if li == 0 else 0.0)
                best = min(rk[r] for r in elig)
                win = [r for r in elig if rk[r] == best]
                for r in win:
                    final[players[r]] += amount / len(win)
                prev = L
            assert abs(final.sum() - self.S.sum()) < 1e-6, "chip conservation violated"
            res.append(self.util(final))
        out = np.array(res)
        self._cache[key] = out
        return out

    # canonical outcome sets
    HU_OUT = [(0, 1), (0, 0), (1, 0)]  # role0 wins, tie, role1 wins
    ORDERS = [(0, 1, 2), (0, 2, 1), (1, 0, 2), (1, 2, 0), (2, 0, 1), (2, 1, 0)]  # finishing order of roles

    def hu(self, players, jammer):
        return self.showdown(list(players), jammer, self.HU_OUT)

    def tri(self, players, jammer):
        # rank per role from finishing order: ORDERS[o] lists roles best-first
        outs = []
        for od in self.ORDERS:
            rk = [0, 0, 0]
            for pos, r in enumerate(od):
                rk[r] = pos
            outs.append(tuple(rk))
        return self.showdown(list(players), jammer, outs)
