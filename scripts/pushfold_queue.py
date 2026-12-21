"""Grade every short-stacked preflop all-in decision of the top-1,000 players. Writes results/tour_pushfold.jsonl (rebuilt each time;
equilibria are cached on disk)."""
import json, os, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(ROOT / "scripts")]
import importlib
import jobs
from src.tour import build_pushfold

G = importlib.import_module("pushfold.grade")
OUT = ROOT / "results/tour_pushfold.jsonl"
TOL = 0.005                         # big blinds a player could still gain: 0.2% of the smallest pot, well under the postflop solver's 1.5%


def solution(s):
    """The equilibrium: a finer one if it is already on disk, else solved to TOL during the solver's turn on the machine."""
    spot = G._as_spot(s)
    path = lambda tol: os.path.join(G._SOL_DIR, G._hash(spot.key(G.STACK_ROUND) + (tol,)) + ".pkl")
    for tol in (0.001, TOL):
        if os.path.exists(path(tol)):
            return G.solve_spot(spot, tol_bb=tol)
    if "--beside-reader" in sys.argv:           # one core, lowest priority
        return G.solve_spot(spot, tol_bb=TOL)
    mine = jobs.my_turn_to_solve()
    sol = G.solve_spot(spot, tol_bb=TOL)
    mine.close()
    return sol


FACTS = ("id", "hand", "video", "name", "stacks", "hero", "facing", "hero_hand", "action")


def graded_before():
    """Grades from the last run, by everything they depend on: the same decision is not worked out twice."""
    try:
        R = [json.loads(l) for l in open(OUT)]
    except (OSError, ValueError):
        return {}
    return {json.dumps([r[k] for k in FACTS]): r for r in R if r.get("ok") and r.get("tol") == TOL}


def main():
    old = graded_before()
    S, _ = build_pushfold.build()
    T = [s for s in S if s["who"] and s["who"]["rank"] <= 1000]
    t, bad, rows = time.time(), 0, []
    for s in T:
        r = old.get(json.dumps([s[k] for k in FACTS], default=str))
        if r:
            rows.append({**r, "who": s["who"]}); continue
        try:
            r = G.grade(s, s["hero_hand"], s["action"], sol=solution(s))
            rows.append({**{k: s[k] for k in FACTS + ("who",)}, **r, "ok": True, "tol": TOL})
        except Exception as e:
            bad += 1; rows.append({"id": s["id"], "ok": False, "error": f"{type(e).__name__}: {e}"})
    with open(str(OUT) + ".tmp", "w") as f:
        f.writelines(json.dumps(r, default=str) + "\n" for r in rows)
    os.replace(str(OUT) + ".tmp", OUT)
    print(f"{len(rows) - bad} preflop all-in decisions graded, {bad} errors, {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    main()
