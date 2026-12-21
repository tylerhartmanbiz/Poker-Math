"""Observation timeline -> complete, chip-verified hand records (v2).

How the EPT overlay behaves (checked frame-by-frame on the pilot video):
  * Players appear in the panel when they are first to act and STAY until they fold (camera cuts hide the
    whole overlay, not single rows). A row that vanishes for good while the panel is still up = a fold.
  * The POT box (+ SIDE-POT box) is the total of all chips committed in the hand, including the current
    street's bets and the blinds/antes. So every action can be checked against it exactly.
  * "RAISE x" / "BET x" = player's total on this street; "CALL x" = chips added; "x TO CALL" = a prompt,
    not an action; "ALL IN FOR x" = player's total on this street; "+x"/"-x" = result at hand end.
  * Action text clears at the start of each street.

A hand is cut at: a result marker followed by new rows, a hole-card change for a player already seen
(confirmed on 2 frames), the board resetting to empty after a flop, or >60 s without any overlay.

Every street is verified independently: (displayed pot at street start) + (chips the actions add) must equal
every later stable displayed pot on that street. Only streets that pass are used for grading.
"""
from __future__ import annotations
import gzip, json, re

from . import config_ept as cfg
from .panel import classify_action, parse_pos

STREETS = ["preflop", "flop", "turn", "river"]
RE_RESULT = re.compile(r"^[+\-\u2013\u2014]\s*\d")
POS_ORDER_PRE = ["UTG", "UTG+1", "UTG+2", "UTG+3", "UTG+4", "EP", "MP", "MP+1", "LJ", "HJ", "CO", "D", "BTN", "D/SB", "SB", "BB", "D/BB"]
POS_ORDER_POST = ["SB", "D/SB", "BB", "D/BB", "UTG", "UTG+1", "UTG+2", "UTG+3", "UTG+4", "EP", "MP", "MP+1", "LJ", "HJ", "CO", "D", "BTN"]
IDLE_SPLIT_S = 60.0


def key(name):
    return re.sub(r"[^A-Z]", "", (name or "").upper())


def repair(r):
    """Re-read the saved text of rows recorded before the reader knew "3-BET", "1.375,000" and "+1"."""
    if r.get("action") is None and r.get("action_txt") and not is_result(r):
        k, a = classify_action(r["action_txt"].replace("|", "").strip(), cfg)
        if k:
            r["action"], r["action_amt"] = k, a
    if r.get("pos") is None:
        r["pos"] = next((p for x in r.get("raw") or [] for p in [parse_pos(x.upper().replace(" ", ""), cfg)] if p), None)


def load(path):
    op = gzip.open if path.endswith(".gz") else open
    obs = [json.loads(l) for l in op(path, "rt")]
    obs.sort(key=lambda o: o["t"])
    for o in obs:
        for r in o.get("rows") or []:
            repair(r)
    out, seen = [], set()
    for o in obs:  # overlapping extraction chunks repeat frames: keep one per timestamp
        k = (round(o["t"], 2), o.get("kind"))
        if k not in seen:
            seen.add(k); out.append(o)
    return out


def nboard(o):
    b = o.get("board") or []
    return sum(1 for c in b if c)


def street_from_board(n, prev):
    return {0: 0, 3: 1, 4: 2, 5: 3}.get(n, prev)


def total(o):
    if o.get("pot") is None:
        return None
    return o["pot"] + (o.get("side") or 0)


def rows(o):
    return [r for r in (o.get("rows") or []) if key(r.get("name"))]


def cardpair(r):
    c = r.get("cards") or []
    return tuple(c) if len(c) == 2 and all(c) else None


def is_result(r):
    return bool(RE_RESULT.match((r.get("action_txt") or "").strip()))


# ------------------------------------------------------------------------------------------------ segmentation
def segment(obs):
    frames = [o for o in obs if o.get("kind") == "obs"]
    hands, cur = [], None
    last_seen_t = -1e9

    def close():
        nonlocal cur
        if cur and cur["frames"]:
            hands.append(cur)
        cur = None

    for i, o in enumerate(frames):
        R = rows(o)
        if not R:
            if cur and o["t"] - last_seen_t > IDLE_SPLIT_S:
                close()
            continue
        nxt = frames[i + 1] if i + 1 < len(frames) else None
        nxt_rows = {key(r["name"]): r for r in rows(nxt)} if nxt else {}
        start_new = cur is None
        if cur and not start_new:
            if o["t"] - last_seen_t > IDLE_SPLIT_S:
                start_new = True
            elif cur["ended"] and any(not is_result(r) for r in R):
                start_new = True
            else:
                for r in R:
                    k, cp = key(r["name"]), cardpair(r)
                    known = cur["cards"].get(k)
                    nr = nxt_rows.get(k)
                    if cp and known and set(cp) != set(known) and nr and cardpair(nr) and set(cardpair(nr)) == set(cp):
                        start_new = True
                        break
                if not start_new and cur["max_street"] >= 1 and nboard(o) == 0 and nxt and nboard(nxt) == 0 \
                        and not any(is_result(r) for r in R):
                    start_new = True
        if start_new:
            close()
            cur = dict(frames=[], cards={}, votes={}, ended=False, max_street=0)
        cur["frames"].append(o)
        last_seen_t = o["t"]
        st = street_from_board(nboard(o), cur["max_street"])
        cur["max_street"] = max(cur["max_street"], st)
        for r in R:
            k, cp = key(r["name"]), cardpair(r)
            if cp:
                v = cur["votes"].setdefault(k, {})
                v[tuple(sorted(cp))] = v.get(tuple(sorted(cp)), 0) + 1
                cur["cards"][k] = max(v, key=v.get)
            if is_result(r):
                cur["ended"] = True
    close()
    return hands


# ------------------------------------------------------------------------------------------------ reconstruction
def _ed1(a, b):
    """True when two OCR'd names differ by at most one substitution/insertion/deletion."""
    if a == b:
        return True
    if abs(len(a) - len(b)) > 1 or min(len(a), len(b)) < 4:
        return False
    if len(a) == len(b):
        return sum(x != y for x, y in zip(a, b)) <= 1
    if len(a) > len(b):
        a, b = b, a
    return any(b[:i] + b[i + 1:] == a for i in range(len(b)))


POS_WORDS = {"BB", "SB", "DSB", "DBB", "UTG", "D", "BTN", "CO", "HJ", "LJ", "MP", "EP", "CALL", "CHECK", "FOLD", "BET", "RAISE", "ALLIN"}


def canon_map(F):
    cnt = {}
    for o in F:
        for r in rows(o):
            k = key(r["name"]); cnt[k] = cnt.get(k, 0) + 1
    order = sorted(cnt, key=lambda k: -cnt[k])
    m = {}
    for k in order:
        m[k] = next((c for c in order if cnt[c] > cnt[k] and _ed1(c, k) and m.get(c, c) == c), k)
        if m[k] == k and (k in POS_WORDS or len(k) < 3 or cnt[k] < 2):
            # fragment of a longer name (e.g. "OSIAN" of "MARTIROSIAN") or junk -> merge or drop
            sup = next((c for c in order if c != k and k in c and cnt[c] >= cnt[k]), None)
            m[k] = sup or None
    return m


def reconstruct(h, video_id, idx, title=""):
    F = h["frames"]
    cm = canon_map(F)
    K = lambda r: cm.get(key(r["name"]), key(r["name"]))
    rowsK = lambda o: [r for r in rows(o) if K(r)]
    st, sts = 0, []
    for o in F:
        st = max(st, street_from_board(nboard(o), st))
        sts.append(st)
    players, events, votes = {}, [], {}
    last_txt, emitted = {}, set()
    for j, o in enumerate(F):
        R = rowsK(o)
        nxt = F[j + 1] if j + 1 < len(F) else None
        nxtR = {K(r): r for r in rowsK(nxt)} if nxt else {}
        gap_next = (nxt["t"] - o["t"]) if nxt else 99
        for r in R:
            k = K(r)
            p = players.setdefault(k, dict(name=r["name"], pos=None, first_t=o["t"], last_t=o["t"], stacks=[],
                                           allin=False, results=None, prompts=[]))
            p["last_t"] = o["t"]
            if r.get("pos"):
                p["pos"] = r["pos"]
            if r.get("stack"):
                p["stacks"].append((o["t"], sts[j], r["stack"]))
            cp = cardpair(r)
            if cp:
                v = votes.setdefault(k, {}); cc = tuple(sorted(cp)); v[cc] = v.get(cc, 0) + 1
            txt = (r.get("action_txt") or "").strip()
            kind = r.get("action")
            if is_result(r):
                p["results"] = txt
                continue
            if not txt or kind is None:
                last_txt[k] = None
                continue
            if kind == "to_call":
                p["prompts"].append((o["t"], sts[j], r.get("action_amt")))
                last_txt[k] = txt
                continue
            nr = nxtR.get(k)
            # frames are only stored when the overlay changes, so a long gap to the next frame also confirms
            confirmed = (nr is not None and (nr.get("action_txt") or "").strip() == txt) or gap_next >= 0.9
            sig = (k, sts[j], txt)
            if confirmed and txt != last_txt.get(k) and sig not in emitted:
                emitted.add(sig)
                events.append(dict(t=o["t"], street=sts[j], p=k, kind=kind, amt=r.get("action_amt"), txt=txt))
                if kind in ("allin", "allin_call"):
                    p["allin"] = True
            last_txt[k] = txt
    showdown = any(p["results"] for p in players.values())
    for k, p in players.items():
        if p["allin"] or p["results"]:
            continue
        later = [(o, sts[j]) for j, o in enumerate(F) if o["t"] > p["last_t"] and rowsK(o)]
        if len(later) >= 3 and all(K(r) != k for o, _ in later for r in rowsK(o)):
            events.append(dict(t=later[0][0]["t"], street=later[0][1], p=k, kind="fold", amt=None, txt="(left panel)"))
    events.sort(key=lambda e: (e["t"], e["street"]))
    cards = {k: list(max(v, key=v.get)) for k, v in votes.items()}
    return dict(video_id=video_id, hand_id=f"{video_id}_{idx:04d}", event=title,
                t0=F[0]["t"], t1=F[-1]["t"], frames=F, sts=sts, players=players, events=events,
                cards=cards, votes=votes, showdown=showdown, name_merges={k: v for k, v in cm.items() if k != v})


def board_of(F):
    best = [None] * 5
    votes = [dict() for _ in range(5)]
    for o in F:
        for i, c in enumerate(o.get("board") or []):
            if c:
                votes[i][c] = votes[i].get(c, 0) + 1
    for i in range(5):
        if votes[i]:
            best[i] = max(votes[i], key=votes[i].get)
    return best


# ------------------------------------------------------------------------------------------------ chip accounting
LAG_S = 3.0  # the pot box may trail an action by a few seconds


def _simulate(evs, base, commit0, maxbet0):
    """Apply actions in order. Returns the pot timeline [(t, pot)], per-action rows and per-time state."""
    commit, maxbet, pot = dict(commit0), maxbet0, base
    tl, acts, states = [], [], []
    for e in evs:
        k, kind, amt = e["p"], e["kind"], e["amt"]
        c0 = commit.get(k, 0)
        if kind in ("bet", "raise"):
            add = amt - c0
        elif kind == "allin_call" and amt is None:
            add = max(0, maxbet - c0)
        elif kind in ("call", "allin_call"):
            add = amt
        elif kind == "allin":
            add = amt if e.get("interp") == "add" else max(0, amt - c0)
        else:
            add = 0
        if add < 0:
            return None
        commit[k] = c0 + add
        maxbet = max(maxbet, commit[k])
        pot += add
        tl.append((e["t"], pot))
        acts.append(dict(p=k, a=kind, amt=amt, add=add, to=commit[k], t=e["t"], implied=e.get("implied", False)))
        states.append((e["t"], dict(commit), maxbet))
    return tl, acts, states


def _model_at(tl, base, t):
    m = base
    for tt, pv in tl:
        if tt <= t + 0.01:
            m = pv
    return m


def _check(displays, tl, base):
    """A display matches if it equals the model pot at some moment within +-LAG_S (pot box and action
    text update a few seconds apart, in either order)."""
    bad = []
    for t, v in displays:
        ok = {_model_at(tl, base, t - LAG_S)} | {pv for tt, pv in tl if t - LAG_S <= tt <= t + LAG_S}
        if v not in ok:
            bad.append((t, v, _model_at(tl, base, t)))
    return bad


def verify_street(sev, displays, base, commit0, maxbet0, alive):
    """Replay one street; repair only what the displayed pots prove (implicit calls, all-in reading)."""
    evs = [dict(e) for e in sev]
    if any(e["kind"] in ("bet", "raise", "call", "allin") and e["amt"] is None for e in evs):
        return dict(status="missing_amount"), None
    fixes = []
    for _ in range(10):
        sim = _simulate(evs, base, commit0, maxbet0)
        if sim is None:
            return dict(status="fail", reason="negative_add"), None
        tl, acts, states = sim
        bad = _check(displays, tl, base)
        if not bad:
            return dict(status="pass" if displays else "unchecked", n_ok=len(displays), n_bad=0, fixes=fixes,
                        pot_start=base, pot_end=tl[-1][1] if tl else base), (acts, states)
        t_bad, v_bad, m_bad = bad[0]
        fixed = False
        # (a) the other reading of an earlier "ALL IN FOR x"
        for e in reversed([e for e in evs if e["kind"] == "allin" and e["t"] <= t_bad + 0.01 and not e.get("flipped")]):
            trial = [dict(x) for x in evs]
            for x in trial:
                if x is not e and x["t"] == e["t"] and x["p"] == e["p"]:
                    x["interp"] = "add" if x.get("interp") != "add" else "total"; x["flipped"] = True
            sim2 = _simulate(trial, base, commit0, maxbet0)
            if sim2 and len(_check(displays, sim2[0], base)) < len(bad):
                evs = trial; fixes.append(("allin_reading", e["p"], e["t"])); fixed = True
                break
        if fixed:
            continue
        # (b) a call the overlay never printed: the pot rose by exactly one live player's amount-to-call
        diff = v_bad - m_bad
        st_now = None
        for tt, c, mb in states:
            if tt <= t_bad + 0.01:
                st_now = (c, mb)
        commit, mb = st_now if st_now else (dict(commit0), maxbet0)
        folded = {e["p"] for e in evs if e["kind"] == "fold" and e["t"] <= t_bad}
        cands = [k for k in alive if k not in folded and mb - commit.get(k, 0) == diff and diff > 0]
        if len(cands) == 1:
            t_ins = next((t for t, v in displays if v == v_bad), t_bad) - 0.01
            evs.append(dict(t=t_ins, street=sev[0]["street"] if sev else None, p=cands[0], kind="call",
                            amt=diff, txt="(implied by pot)", implied=True))
            evs.sort(key=lambda e: e["t"]); fixes.append(("implied_call", cands[0], t_ins))
            continue
        return dict(status="fail", n_bad=len(bad), bad=bad[:3], fixes=fixes, pot_start=base), None
    return dict(status="fail", reason="too_many_fixes"), None


def verify(H):
    F, sts, ev = H["frames"], H["sts"], H["events"]
    # the hand is decided after the last fold that leaves <=1 live player, or when a result is shown
    t_end = None
    for o in F:
        if any(is_result(r) for r in rows(o)):
            t_end = o["t"]; break
    last_ev = ev[-1] if ev else None
    if last_ev and last_ev["kind"] == "fold":
        t_end = min(t_end, last_ev["t"]) if t_end is not None else last_ev["t"]
    disp = []
    for j in range(len(F) - 1):
        a, b = total(F[j]), total(F[j + 1])
        if a is not None and a == b and (t_end is None or F[j]["t"] < t_end):
            disp.append((F[j]["t"], sts[j], a))
    alive_all = [k for k in H["players"]]
    out, actions, pot_start = {}, [], {}
    prev_end = None
    # preflop blinds from the first prompt (before any action)
    prompts = sorted((t, a, p["pos"]) for p in H["players"].values() for (t, s, a) in p["prompts"] if s == 0 and a)
    first_ev_t = min((e["t"] for e in ev if e["street"] == 0), default=1e18)
    bb = None
    if prompts and prompts[0][0] <= first_ev_t:
        t, a, pos = prompts[0]
        bb = 2 * a if pos in ("SB", "D/SB") else a
    H["bb_guess"] = bb
    folded_before = set()
    for s in range(4):
        ds = [(t, v) for t, ss, v in disp if ss == s]
        sev = [e for e in ev if e["street"] == s]
        if not ds and not sev:
            continue
        t_first = sev[0]["t"] if sev else 1e18
        pre = [v for t, v in ds if t < t_first]
        base = pre[0] if pre else prev_end
        cont = None
        if s > 0 and pre and prev_end is not None:
            cont = (pre[0] == prev_end)
        if base is None:
            out[STREETS[s]] = dict(status="no_base"); prev_end = None
            folded_before |= {e["p"] for e in sev if e["kind"] == "fold"}
            continue
        pot_start[s] = base
        commit0, maxbet0 = {}, 0
        if s == 0 and bb:
            for k, p in H["players"].items():
                if p["pos"] in ("BB", "D/BB"):
                    commit0[k] = bb
                elif p["pos"] in ("SB", "D/SB"):
                    commit0[k] = bb // 2
            maxbet0 = bb
        alive = [k for k in alive_all if k not in folded_before]
        res, sim = verify_street(sev, ds, base, commit0, maxbet0, alive)
        if s > 0 and cont is False:
            res = dict(res, status="fail", reason="pot_discontinuity")
        res["continuity"] = cont
        out[STREETS[s]] = res
        if sim:
            for a in sim[0]:
                actions.append(dict(a, street=STREETS[s]))
            prev_end = res.get("pot_end")
        else:
            for e in sev:
                actions.append(dict(p=e["p"], a=e["kind"], amt=e["amt"], add=None, to=None, t=e["t"],
                                    implied=False, street=STREETS[s]))
            prev_end = None
        folded_before |= {e["p"] for e in sev if e["kind"] == "fold"}
    return out, actions, pot_start


def to_record(H):
    checks, actions, pot_start = verify(H)
    board = board_of(H["frames"])
    players = {}
    for k, p in H["players"].items():
        stk = {}
        for t, s, v in p["stacks"]:
            stk.setdefault(STREETS[s], v)  # first stack seen on each street (before acting on it, usually)
        players[k] = dict(name=p["name"], pos=p["pos"], hole=H["cards"].get(k), stack_by_street=stk,
                          stack_tl=[(t, STREETS[s], v) for t, s, v in p["stacks"]][:400],
                          allin=p["allin"], result=p["results"], conflict=len(H["votes"].get(k, {})) > 1 and
                          sorted(H["votes"][k].values())[-2] >= 2)
    name_merges = H.get("name_merges", {})
    cards = [c for v in H["cards"].values() for c in v] + [c for c in board if c]
    seen_from_start = any(s == 0 for s in H["sts"][:1]) and bool(H["players"]) and \
        any(p["prompts"] and p["prompts"][0][1] == 0 for p in H["players"].values())
    return dict(video_id=H["video_id"], hand_id=H["hand_id"], event=H["event"], t0=H["t0"], t1=H["t1"],
                bb=H.get("bb_guess"), players=players, board=board, actions=actions,
                pot_start={STREETS[s]: v for s, v in pot_start.items()}, checks=checks,
                cards_unique=len(cards) == len(set(cards)), showdown=H["showdown"],
                seen_from_start=seen_from_start, max_street=STREETS[max(H["sts"])], name_merges=name_merges)


def assemble_file(obs_path, video_id, title=""):
    obs = load(obs_path)
    out = []
    for i, h in enumerate(segment(obs)):
        H = reconstruct(h, video_id, i, title)
        if not H["players"]:
            continue
        out.append(to_record(H))
    return out


if __name__ == "__main__":
    import sys, collections
    recs = assemble_file(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "")
    c = collections.Counter()
    for r in recs:
        for s, v in r["checks"].items():
            c[(s, v["status"])] += 1
    print(len(recs), "hands")
    for k in sorted(c):
        print(k, c[k])
    if len(sys.argv) > 4:
        with open(sys.argv[4], "w") as f:
            for r in recs:
                f.write(json.dumps(r) + "\n")
