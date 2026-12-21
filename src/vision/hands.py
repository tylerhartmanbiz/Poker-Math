"""Pass 2: observation timeline -> hand records (+ validation flags).

Rules of the EPT overlay (learned from the pilot):
  * a row for a player only shows while the camera is on them (so most hands are *partially* observed);
  * "RAISE x"/"BET x" = total bet size on that street, "CALL x"/"ALL IN FOR x" = chips added, "x TO CALL" = prompt (not an action);
  * the pot box is the exact pot (chips already collected); equity % in the rows is live (can lead the board overlay by seconds);
  * a "+110,000" / "-85,000" text appears at hand end (net result).
"""
from __future__ import annotations
import re, json, difflib, collections
from . import panel as P
from .validate import equity, cards_unique


def norm_key(name: str) -> str:
    return re.sub(r"[^A-Z]", "", (name or "").upper())


# ------------------------------------------------------------------------------------------ loading / cleaning
def load_obs(paths):
    ev = []
    for p in paths:
        for l in open(p):
            try:
                ev.append(json.loads(l))
            except Exception:
                pass
    ev.sort(key=lambda e: e["t"])
    out, last = [], None
    for e in ev:   # drop exact duplicates created by overlapping chunks
        sig = (round(e["t"], 1), e["kind"])
        if sig == last:
            continue
        last = sig
        out.append(e)
    return out


def total_pot(e):
    if e.get("pot") is None:
        return None
    return e["pot"] + (e.get("side") or 0)


def stabilise_pots(obs):
    """Drop single-frame pot glitches (misreads during animations)."""
    for i, e in enumerate(obs):
        e["pot_s"] = total_pot(e)
    for i, e in enumerate(obs):
        if e["pot_s"] is None:
            continue
        nxt_t = obs[i + 1]["t"] if i + 1 < len(obs) else e["t"] + 5
        dur = nxt_t - e["t"]
        prev = next((o["pot_s"] for o in reversed(obs[:i]) if o["pot_s"] is not None), None)
        nxt = next((o["pot_s"] for o in obs[i + 1:i + 6] if o["pot_s"] is not None), None)
        if dur < 0.9 and e["pot_s"] != prev and e["pot_s"] != nxt:
            e["pot_s"] = None
    return obs


# ------------------------------------------------------------------------------------------ segmentation
def _board_codes(e):
    return [b for b in (e.get("board") or []) if b and b != "??"]


def segment(events, idle_gap=8.0):
    """Split the event stream into per-hand lists of obs events.
    A new hand starts when: the overlay was absent for > idle_gap s; the (stable) pot drops; the flop changes
    (two consecutive observations disagree with the known flop); or a player's hole cards change to a disjoint pair."""
    obs = [e for e in events if e["kind"] in ("obs", "idle")]
    hands, cur = [], []
    prev_pot, flop, pair_run, idle_since = None, None, {}, None
    for i, e in enumerate(obs):
        if e["kind"] == "idle":
            if idle_since is None:
                idle_since = e["t"]
            continue
        new = False
        if cur:
            if idle_since is not None and e["t"] - idle_since > idle_gap:
                new = True
            if e["pot_s"] is not None and prev_pot is not None and e["pot_s"] < prev_pot:
                new = True
            bc = _board_codes(e)
            if flop is not None and len(bc) >= 3 and len(set(bc[:3]) & set(flop)) <= 1:
                nxt = next((o for o in obs[i + 1:i + 4] if o["kind"] == "obs" and len(_board_codes(o)) >= 3), None)
                if nxt is not None and len(set(_board_codes(nxt)[:3]) & set(flop)) <= 1:
                    new = True
            for r in e["rows"]:
                k = norm_key(r["name"])
                cs = r.get("cards")
                if k and cs and all(cs):
                    pr = pair_run.get(k)
                    if pr and not (set(pr[0]) & set(cs)) and pr[1] >= 2:
                        new = True
        idle_since = None
        if new and cur:
            hands.append(cur)
            cur, prev_pot, flop, pair_run = [], None, None, {}
        cur.append(e)
        if e["pot_s"] is not None:
            prev_pot = e["pot_s"] if prev_pot is None else max(prev_pot, e["pot_s"])
        bc = _board_codes(e)
        if len(bc) >= 3 and flop is None:
            flop = bc[:3]
        for r in e["rows"]:
            k = norm_key(r["name"])
            cs = r.get("cards")
            if k and cs and all(cs):
                pr = pair_run.get(k)
                pair_run[k] = (tuple(cs), pr[1] + 1 if pr and pr[0] == tuple(cs) else 1)
    if cur:
        hands.append(cur)
    return hands


# ------------------------------------------------------------------------------------------ assembly
def merge_names(raw_names):
    """cluster OCR variants of a name -> {variant: canonical}"""
    cnt = collections.Counter(raw_names)
    canon = {}
    for n, _ in cnt.most_common():
        k = norm_key(n)
        hit = next((c for c in set(canon.values()) if difflib.SequenceMatcher(None, norm_key(c), k).ratio() >= 0.82), None)
        canon[n] = hit or n
    return canon


def street_of(e):
    n = len(_board_codes(e))
    return {0: "preflop", 3: "flop", 4: "turn", 5: "river"}.get(n)


def assemble(video_id, title, hand_obs, idx, cfg, fullname_map=None):
    t0, t1 = hand_obs[0]["t"], hand_obs[-1]["t"]
    names = [r["name"] for e in hand_obs for r in e["rows"] if r["name"]]
    canon = merge_names(names)
    # ---- consolidated board (per slot majority over readable obs)
    slot_votes = [collections.Counter() for _ in range(5)]
    for e in hand_obs:
        for i, b in enumerate(e.get("board") or []):
            if b and b != "??":
                slot_votes[i][b] += 1
    board = []
    unreadable_board = False
    for i in range(5):
        if slot_votes[i]:
            board.append(slot_votes[i].most_common(1)[0][0])
        else:
            board.append(None)
    # board slots seen as '??' (filled but unreadable) => unreadable
    for e in hand_obs:
        for i, b in enumerate(e.get("board") or []):
            if b == "??" and not slot_votes[i]:
                unreadable_board = True
    n_board = 0
    for i in range(5):
        if board[i] is None:
            break
        n_board += 1
    board_final = board[:n_board] if n_board in (0, 3, 4, 5) else board[:3] if n_board in (1, 2) else board[:n_board]
    # ---- players
    pl = collections.OrderedDict()
    for e in hand_obs:
        for r in e["rows"]:
            if not r["name"]:
                continue
            nm = canon[r["name"]]
            p = pl.setdefault(nm, dict(name_raw=nm, key=norm_key(nm), pos=collections.Counter(), holes=collections.Counter(),
                                       stacks=[], first_t=e["t"], rows_obs=0))
            p["rows_obs"] += 1
            if r["pos"]:
                p["pos"][r["pos"]] += 1
            if r.get("cards") and all(r["cards"]):
                p["holes"][tuple(r["cards"])] += 1
            if r["stack"]:
                p["stacks"].append((e["t"], r["stack"]))
    # merge OCR name variants that carry the same hole cards (e.g. MATEOS / LEUS)
    for nm in list(pl):
        p = pl.get(nm)
        if p is None or not p["holes"]:
            continue
        for nm2 in list(pl):
            q = pl.get(nm2)
            if nm2 == nm or q is None or not q["holes"]:
                continue
            if set(p["holes"]) & set(q["holes"]) and p["rows_obs"] >= q["rows_obs"]:
                p["holes"].update(q["holes"]); p["pos"].update(q["pos"]); p["stacks"] += q["stacks"]; p["rows_obs"] += q["rows_obs"]
                for kk, vv in list(canon.items()):
                    if vv == nm2:
                        canon[kk] = nm
                del pl[nm2]
    players = []
    for nm, p in pl.items():
        hole, conflict = None, False
        if p["holes"]:
            (h, c), = p["holes"].most_common(1)
            tot = sum(p["holes"].values())
            if c >= 2 and c / tot >= 0.6:
                hole = list(h)
            elif c >= 1 and tot == 1:
                hole = list(h)
            conflict = len(p["holes"]) > 1 and c / tot < 0.8
        stk = [s for t, s in p["stacks"]]
        fm = (fullname_map or {}).get(p["key"])
        players.append(dict(name=nm, name_key=p["key"], full_name=fm, position=(p["pos"].most_common(1)[0][0] if p["pos"] else None),
                            hole=hole, hole_votes=dict(((''.join(k), v) for k, v in p["holes"].items())), hole_conflict=conflict,
                            stack_start=(stk[0] if stk else None), stack_end=(stk[-1] if stk else None), rows_observed=p["rows_obs"]))
    # ---- actions timeline
    actions, results, facing, allin_seen = [], {}, {}, {}
    last = {}
    for e in hand_obs:
        st = street_of(e)
        for r in e["rows"]:
            if not r["name"]:
                continue
            nm = canon[r["name"]]
            txt = (r.get("action_txt") or "").strip()
            res = cfg.RE_RESULT.match(txt.replace(" ", "")) if txt else None
            if res:
                v = int(res.group(2).replace(",", "")) * (1 if res.group(1) == "+" else -1)
                results[nm] = v
                continue
            kind, amt = r.get("action"), r.get("action_amt")
            if amt is not None and amt < 1000:
                amt = None          # truncated OCR amount
            if kind == "to_call":
                facing[(nm, st)] = amt
                last[nm] = None
                continue
            if not kind:
                last[nm] = None
                continue
            sig = (kind, amt, st)
            if last.get(nm) == sig:
                continue
            if kind in ("allin", "allin_call"):
                if nm in allin_seen and allin_seen[nm][1] == amt:
                    continue          # all-in label persists on later streets; record it once
                allin_seen[nm] = (kind, amt)
            last[nm] = sig
            actions.append(dict(t=e["t"], street=st, player=nm, action=kind, amount=amt, source="overlay"))
    # ---- pots by street
    pots = {}
    seq = []
    for e in hand_obs:
        if e["pot_s"] is None:
            continue
        seq.append((e["t"], e["pot_s"]))
        s = street_of(e)
        if s:
            d = pots.setdefault(s, dict(start=e["pot_s"], end=e["pot_s"]))
            d["end"] = e["pot_s"]
    side = max([e.get("side") or 0 for e in hand_obs] + [0])
    # ---- pot check. The pot box updates when an action completes, so one pot jump may also contain the still-open bet it
    # answers ("CALL 60,000" facing "RAISE 120,000" moves the pot by 180,000). Each amount-bearing action is classified:
    #   exact   : pot jump == amount (or amount + another bet/raise/prompt amount seen on the same street)
    #   bounded : amount <= jump <= amount + all other observed amounts on the street + opening pot (blinds/antes)
    #   fail    : jump smaller than the amount, or larger than that bound (misread amount / pot)
    #   unchecked: no pot jump coincides with the action
    amt_by_street = collections.defaultdict(list)
    for a_ in actions:
        if a_["amount"]:
            amt_by_street[a_["street"]].append(a_["amount"])
    for (nm_, st_), v_ in facing.items():
        if v_:
            amt_by_street[st_].append(v_)
    open_pot = seq[0][1] if seq else 0
    checks = []
    for a_ in actions:
        if a_["amount"] is None or a_["action"] == "check":
            continue
        X = a_["amount"]
        jump = next(((p0, p1) for (t0_, p0), (t1_, p1) in zip(seq, seq[1:]) if p1 > p0 and a_["t"] - 2.0 <= t1_ <= a_["t"] + 4.0), None)
        if jump is None:
            checks.append(dict(t=a_["t"], player=a_["player"], action=a_["action"], amount=X, result="unchecked"))
            continue
        d = jump[1] - jump[0]
        others = list(amt_by_street[a_["street"]])
        if X in others:
            others.remove(X)
        pairs = {0} | set(others) | {x + y for i_, x in enumerate(others) for y in others[i_ + 1:]}
        if d == X or (d - X) in pairs:
            res = "exact"
        elif X <= d <= X + sum(others) + open_pot:
            res = "bounded"
        elif a_["action"] in ("raise", "allin", "allin_call") and d < X and ((X - d) in pairs or (a_["street"] == "preflop" and X - d <= open_pot)):
            res = "bounded"      # "raise/all-in TO x" includes chips already posted (blind) or bet earlier on the street
        else:
            res = "fail"
        checks.append(dict(t=a_["t"], player=a_["player"], action=a_["action"], amount=X, pot_jump=d, result=res))
    stk_max = {nm: max([x for t_, x in p["stacks"]] or [0]) for nm, p in pl.items()}
    for c in checks:     # an amount can never exceed what the player had (stack read is rounded to 3 sig. digits)
        sm = stk_max.get(c["player"], 0)
        if sm and c["amount"] > 1.03 * sm and c["result"] != "fail":
            c["result"], c["why"] = "fail", "amount_exceeds_stack"
    cnt = collections.Counter(c["result"] for c in checks)
    pot_check = dict(status=("fail" if cnt["fail"] else ("pass" if (cnt["exact"] + cnt["bounded"]) else None)),
                     n_checks=cnt["exact"] + cnt["bounded"] + cnt["fail"], n_exact=cnt["exact"], n_bounded=cnt["bounded"],
                     n_fail=cnt["fail"], n_unchecked=cnt["unchecked"], failures=[c for c in checks if c["result"] == "fail"][:5])
    # ---- equity check
    others = [c for p in players if p["hole"] for c in p["hole"]]
    eq = equity_check(hand_obs, board_final, dead=others)
    # ---- flags
    all_cards = [c for p in players if p["hole"] for c in p["hole"]] + [b for b in board_final]
    uniq = cards_unique(all_cards)
    showdown = len(board_final) == 5 and any((r.get("equity") in (0, 100)) for e in hand_obs for r in e["rows"])
    complete = bool(results) or showdown
    hole_known = sum(1 for p in players if p["hole"])
    verified = bool(uniq and eq["status"] == "pass" and pot_check["status"] != "fail" and complete and not unreadable_board
                    and not any(p["hole_conflict"] for p in players))
    return dict(
        video_id=video_id, hand_id=f"{video_id}_{idx:04d}", event=title, source="live_overlay",
        timestamp_start=round(t0, 1), timestamp_end=round(t1, 1),
        players=players, board=dict(flop=board_final[:3] or None, turn=board_final[3] if len(board_final) > 3 else None,
                                    river=board_final[4] if len(board_final) > 4 else None),
        actions=actions, pots=pots, side_pot=side or None, results=results, facing=[dict(player=k[0], street=k[1], to_call=v) for k, v in facing.items()],
        n_players_seen=len(players), n_holes_known=hole_known,
        validation=dict(cards_unique=uniq, equity_check=eq, pot_check=pot_check, complete=complete,
                        board_unreadable=unreadable_board, verified=verified),
    )


def equity_check(hand_obs, board_final, tol_river=1.0, tol_other=3.0, tol_mc=3.5, dead=()):
    """Compare overlay equity% with equity computed from the read cards (board prefixes allowed: overlay equity can lead the board)."""
    n_checks = n_pass = n_strict = 0
    fails, seen_snap = [], set()
    prefixes = [board_final[:k] for k in (0, 3, 4, 5) if k <= len(board_final)]
    for e in hand_obs:
        rows = [r for r in e["rows"] if r.get("cards") and all(r["cards"])]
        if len(rows) < 2 or any(r.get("equity") is None for r in rows):
            continue
        s = sum(r["equity"] for r in rows)
        if not 97 <= s <= 103:
            continue
        holes = [list(r["cards"]) for r in rows]
        flat = sum(holes, [])
        if len(set(flat)) != len(flat):
            n_checks += 1
            fails.append(dict(t=e["t"], why="duplicate_cards"))
            continue
        disp = [r["equity"] for r in rows]
        cur_board = _board_codes(e)
        skey = (tuple(map(tuple, holes)), tuple(disp), tuple(cur_board))
        if skey in seen_snap:
            continue            # identical snapshot already judged
        seen_snap.add(skey)
        cands = []
        if len(cur_board) in (0, 3, 4, 5):
            cands.append(cur_board)
        for pre in prefixes:
            if pre not in cands:
                cands.append(pre)
        best, best_strict = None, None
        for b in cands:
            if set(b) & set(flat):
                continue
            dd = tuple(c for c in dead if c not in flat and c not in b)
            calc = equity(holes, b, dead=dd)
            err = max(abs(c - d) for c, d in zip(calc, disp))
            tol = tol_river if len(b) == 5 else (tol_other if len(b) >= 3 else tol_mc)
            if err <= tol and (best is None or err < best):
                best = err
            if b == cur_board and err <= tol:
                best_strict = err
        n_checks += 1
        if best is not None:
            n_pass += 1
        else:
            fails.append(dict(t=e["t"], disp=disp, holes=[''.join(h) for h in holes], board=''.join(cur_board)))
        if best_strict is not None:
            n_strict += 1
    status = None
    if n_checks:
        status = "pass" if n_pass >= 1 and n_pass / n_checks >= 0.8 else "fail"
    return dict(status=status, n_checks=n_checks, n_pass=n_pass, n_pass_strict_board=n_strict, fails=fails[:4])


def blinds_from_fullscreen(events):
    """-> sorted [(t, sb, bb)] from full-screen graphics that print 'a/b' blinds."""
    out = []
    for e in events:
        if e["kind"] != "fullscreen":
            continue
        txt = " ".join(l[0] for l in e["lines"])
        m = re.search(r"BLINDS?[^0-9]*([\d,]+)\s*/\s*([\d,]+)", txt, re.I)
        if m:
            out.append((e["t"], int(m.group(1).replace(",", "")), int(m.group(2).replace(",", ""))))
    return out


def fullnames_from_fullscreen(events):
    """Map surname key -> full name from 'FINAL TABLE'-style standings graphics (capitalised multi-word lines)."""
    cands = collections.Counter()
    for e in events:
        if e["kind"] != "fullscreen":
            continue
        txt = " ".join(l[0].upper() for l in e["lines"])
        if "FINAL TABLE" not in txt and "CHIPS" not in txt:
            continue
        for t, box in e["lines"]:
            t2 = re.sub(r"^[^A-Za-z]+", "", t).strip()
            if re.fullmatch(r"[A-Z][A-Za-z'\-]+(?: [A-Z][A-Za-z'\-]+)+", t2) and t2.isupper() and len(t2) > 5:
                cands[t2] += 1
    best = {}
    for n, c in cands.most_common():
        best.setdefault(norm_key(n.split()[-1]), n.title())
    return best
