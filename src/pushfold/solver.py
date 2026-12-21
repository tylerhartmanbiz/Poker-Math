"""Nash push/fold solver (jam-or-fold first-in, call-or-fold facing a jam, <=2 callers).

Strategy nodes
  ('J',p)        player p's jam frequency per hand class when action folds to him
  ('C1',p,j)     p calls jammer j (no earlier caller)
  ('C2',k,j,q)   k overcalls jammer j and first caller q
Solved by simultaneous damped best-response / fictitious play on the 169 classes.
"""
import time
import numpy as np
from numba import njit, prange
from . import equity as EQ
from .cards import class_combos
from .model import Spot, Payoffs

from concurrent.futures import ThreadPoolExecutor
_POOL = ThreadPoolExecutor(10)
_EPS = 1e-12
_HC, _CL = class_combos()
COMBOS = np.bincount(_CL, minlength=169).astype(float)
P0 = COMBOS / 1326.0


@njit(nogil=True, cache=True)
def _tri_mass(K3, SA, SX, G, wy, ys):
    M = np.zeros((169, 6))
    for a in range(169):
        for x in range(169):
            g = G[a, x]
            if g == 0.0:
                continue
            for yi in range(ys.shape[0]):
                y = ys[yi]
                k = K3[a, x, y]
                if k == 0.0:
                    continue
                w = g * k * wy[y]
                sa = SA[a, x, y]; sx = SX[a, x, y]; sy = 1.0 - sa - sx
                dxy = sx + sy + _EPS; dax = sa + sx + _EPS; day = sa + sy + _EPS
                M[a, 0] += w * sa * sx / dxy
                M[a, 1] += w * sa * sy / dxy
                M[a, 2] += w * sx * sa / day
                M[a, 3] += w * sx * sy / day
                M[a, 4] += w * sy * sa / dax
                M[a, 5] += w * sy * sx / dax
    return M


@njit(nogil=True, cache=True)
def _contract_k(K3, h, ys, den):
    out = np.zeros((169, 169))
    for a in range(169):
        for x in range(169):
            acc = 0.0
            for yi in range(ys.shape[0]):
                y = ys[yi]
                acc += K3[a, x, y] * h[y]
            out[a, x] = acc / den[a, x]
    return out


class Solution:
    def __init__(self):
        self.strat = {}
        self.ev_act = {}
        self.ev_fold = {}
        self.gap = np.inf
        self.iters = 0
        self.seconds = 0.0
        self.spot = None


class Solver:
    def __init__(self, spot: Spot):
        hu = EQ.load()
        tri = EQ.load_tri()
        self.spot = spot
        self.n = spot.n
        self.K2 = hu["K2"].astype(np.float64)
        self.K2pos = self.K2 > 0
        self.win = hu["win"]; self.tie = hu["tie"]
        self.loss = 1.0 - self.win - self.tie
        self.K3 = tri["K3"]; self.S3 = tri["S3"]
        self.SX = np.ascontiguousarray(self.S3.transpose(1, 0, 2))
        self.K2den = np.maximum(self.K2, 1.0) * 1128.0
        self.pay = Payoffs(spot)
        n = self.n
        self.d = self.pay.d
        strength = (self.K2 * hu["eq"]).sum(1) / self.K2.sum(1)
        self.order = np.argsort(-strength)
        rank = np.empty(169); rank[self.order] = np.arange(169)
        self.rank = rank
        self.jammers = list(range(n - 1))
        self.nodes = []
        for p in range(n - 1):
            self.nodes.append(("J", p))
        for j in range(n - 1):
            for p in range(j + 1, n):
                self.nodes.append(("C1", p, j))
        for j in range(n - 1):
            for q in range(j + 1, n):
                for k in range(q + 1, n):
                    self.nodes.append(("C2", k, j, q))
        self.strat = {}
        for nd in self.nodes:
            frac = {"J": 0.45, "C1": 0.15, "C2": 0.05}[nd[0]]
            self.strat[nd] = (rank < frac * 169).astype(float)
        self.pool = _POOL
        self.c2_every = 4
        self.lr_p = 0.85
        self.lr_floor = 0.003
        self.kthr = 0.1
        self.kgain = 0.5
        self.fold_cache = {}
        self.ev_act = {}
        self.ev_fold = {}

    # ---------- helpers
    def _contract(self, h):
        ys = np.nonzero(h > 0)[0]
        if len(ys) == 0:
            return np.zeros((169, 169))
        return _contract_k(self.K3, h.astype(np.float32), ys.astype(np.int64), self.K2den)

    def _tri(self, G, wy):
        ys = np.nonzero(wy > 0)[0].astype(np.int64)
        if len(ys) == 0 or not G.any():
            return np.zeros((169, 6))
        return _tri_mass(self.K3, self.S3, self.SX, np.ascontiguousarray(G, np.float32), wy.astype(np.float32), ys)

    def _hu_masses(self, W):
        return np.stack([(W * self.win).sum(1), (W * self.tie).sum(1), (W * self.loss).sum(1)], 1)

    def _eff_jam(self, j):
        J = self.strat[("J", j)]
        if (P0 * J).sum() < 1e-7:  # unreachable node: assume a nominal 15% jam range for off-path EVs
            return (self.rank < 0.15 * 169).astype(float)
        return J

    # ---------- jam tree (jammer's perspective, callers from `start`)
    def jam_tree(self, j, start):
        n = self.n
        C1 = {m: self.strat[("C1", m, j)] for m in range(start, n)}
        c = {m: (self.K2 @ C1[m]) / 1225.0 for m in range(start, n)}
        mass_none = np.ones(169)
        for m in range(start, n):
            mass_none = mass_none * (1 - c[m])
        pre = np.ones(169)
        items = []
        for p in range(start, n):
            h1 = C1[p]
            oc = {r: self._contract(self.strat[("C2", r, j, p)]) for r in range(p + 1, n)}
            nooc = np.ones((169, 169))
            for r in oc:
                nooc = nooc * (1 - oc[r])
            H = pre[:, None] * self.K2 / 1225.0 * h1[None, :]
            if H.any():
                items.append(((j, p), self._hu_masses(H * nooc)))
                cum = np.ones((169, 169))
                for m in range(p + 1, n):
                    G = pre[:, None] * h1[None, :] * cum / (1225.0 * 1128.0) * self.K2pos
                    items.append(((j, p, m), self._tri(G, self.strat[("C2", m, j, p)])))
                    cum = cum * (1 - oc[m])
            pre = pre * (1 - c[p])
        return mass_none, items

    def _util(self, players, jammer):
        return self.pay.hu(players, jammer) if len(players) == 2 else self.pay.tri(players, jammer)

    # ---------- EVs of acting
    def ev_jam(self, j):
        mn, items = self.jam_tree(j, j + 1)
        ev = mn * self.pay.fold_all(j)[j]
        for pl, M in items:
            ev = ev + M @ self._util(pl, j)[:, j]
        return ev

    def ev_c1(self, p, j):
        n = self.n
        Jv = self._eff_jam(j)
        oc = {r: self._contract(self.strat[("C2", r, j, p)]) for r in range(p + 1, n)}
        nooc = np.ones((169, 169))
        for r in oc:
            nooc = nooc * (1 - oc[r])
        H = self.K2 / 1225.0 * Jv[None, :]
        Mhu = self._hu_masses(H * nooc)
        num = Mhu @ self.pay.hu([p, j], j)[:, p]
        den = Mhu.sum(1)
        cum = np.ones((169, 169))
        for m in range(p + 1, n):
            G = Jv[None, :] * cum / (1225.0 * 1128.0) * self.K2pos
            M3 = self._tri(G, self.strat[("C2", m, j, p)])
            num = num + M3 @ self.pay.tri([p, j, m], j)[:, p]
            den = den + M3.sum(1)
            cum = cum * (1 - oc[m])
        return num / np.maximum(den, 1e-300)

    def ev_c2(self, k, j, q):
        Jv = self._eff_jam(j)
        G = np.broadcast_to(Jv[None, :], (169, 169)).copy()
        wy = self.strat[("C1", q, j)]
        if not wy.any():
            wy = (self.rank < 0.15 * 169).astype(float)
        M3 = self._tri(G, wy)
        num = M3 @ self.pay.tri([k, j, q], j)[:, k]
        return num / np.maximum(M3.sum(1), 1e-300)

    # ---------- fold values (non-participant continuation values; ICM only)
    def v_jam(self, j, start):
        mn, items = self.jam_tree(j, start)
        wj = P0 * self._eff_jam(j)
        wj = wj / wj.sum()
        vec = (wj * mn).sum() * 0 + (wj @ mn) * self.pay.fold_all(j)
        for pl, M in items:
            vec = vec + (wj @ M) @ self._util(pl, j)
        return vec

    def fold_values(self):
        n = self.n
        fv = {}
        if self.pay.icm is False:
            for nd in self.nodes:
                fv[nd] = -self.d[nd[1]]
            return fv
        vj = {}
        vfirst = {n - 1: self.pay.bb_walk()}
        for k in range(n - 2, -1, -1):
            pj = float((P0 * self.strat[("J", k)]).sum())
            vfirst[k] = pj * self.v_jam(k, k + 1) + (1 - pj) * vfirst[k + 1]
        for nd in self.nodes:
            if nd[0] == "J":
                p = nd[1]
                fv[nd] = vfirst[p + 1][p]
            elif nd[0] == "C1":
                _, p, j = nd
                fv[nd] = self.v_jam(j, p + 1)[p] if p < n - 1 else self.pay.fold_all(j)[p]
            else:
                _, k, j, q = nd
                wj = P0 * self._eff_jam(j)
                wj = wj / wj.sum()
                h1 = self.strat[("C1", q, j)]
                if not h1.any():
                    h1 = (self.rank < 0.15 * 169).astype(float)
                W = wj[:, None] * self.K2 / 1225.0 * h1[None, :]
                Mh = np.array([(W * self.win).sum(), (W * self.tie).sum(), (W * self.loss).sum()])
                fv[nd] = float(Mh @ self.pay.hu([j, q], j)[:, k]) / float(W.sum())
        return fv

    # ---------- main loop
    def evaluate(self, refresh_folds=True, refresh_c2=True):
        def one(nd):
            if nd[0] == "J":
                return self.ev_jam(nd[1])
            if nd[0] == "C1":
                return self.ev_c1(nd[1], nd[2])
            return self.ev_c2(nd[1], nd[2], nd[3])

        todo = [nd for nd in self.nodes if refresh_c2 or nd[0] != "C2" or nd not in self.ev_act]
        evs = dict(self.ev_act)
        evs.update(zip(todo, self.pool.map(one, todo)))
        self.ev_act = evs
        if refresh_folds or not self.fold_cache:
            self.fold_cache = self.fold_values()
        return evs, self.fold_cache

    def solve(self, tol_bb=1e-3, max_iter=1500, verbose=False, fold_every=3):
        t0 = time.time()
        tol = tol_bb * self.spot.bb
        gap = np.inf
        it = 0
        for it in range(max_iter):
            rc2 = it % self.c2_every == 0
            evs, fv = self.evaluate(refresh_folds=(not self.pay.icm) or it % fold_every == 0, refresh_c2=rc2)
            gap = 0.0
            lr = max(1.0 / (it + 2.0) ** self.lr_p, self.lr_floor)
            for nd in self.nodes:
                if nd[0] == "C2" and not rc2:
                    continue
                dlt = evs[nd] - fv[nd]
                sig = self.strat[nd]
                br = (dlt > 0).astype(float)
                g = np.abs(dlt) * np.abs(sig - br)
                gap = max(gap, float(g.max()))
                lr_n = lr if nd[0] != "C2" else max(1.0 / (it / self.c2_every + 2.0) ** self.lr_p, self.lr_floor)
                new = sig + lr_n * (br - sig)
                if it > 10**9:  # near equilibrium: proportional controller on borderline hands
                    soft = np.abs(dlt) < self.kthr * self.spot.bb
                    new = np.where(soft, np.clip(sig + self.kgain * dlt / self.spot.bb, 0.0, 1.0), new)
                self.strat[nd] = new
            if verbose and it % 10 == 0:
                print(f"it {it} gap {gap/self.spot.bb:.5f} lr {lr:.3f}", flush=True)
            if gap < tol and it > 5 and rc2 and (not self.pay.icm or it % fold_every == 0):
                break
        # final consistent evaluation with fresh folds
        evs, fv = self.evaluate(refresh_folds=True, refresh_c2=True)
        gap = 0.0
        for nd in self.nodes:
            dlt = evs[nd] - fv[nd]
            br = (dlt > 0).astype(float)
            gap = max(gap, float((np.abs(dlt) * np.abs(self.strat[nd] - br)).max()))
        sol = Solution()
        sol.strat = {k: v.copy() for k, v in self.strat.items()}
        sol.ev_act = evs
        sol.ev_fold = fv
        sol.gap = gap / self.spot.bb
        sol.iters = it + 1
        sol.seconds = time.time() - t0
        sol.spot = self.spot
        return sol
