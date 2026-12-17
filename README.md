# Poker-Math

**Question:** do the best poker players actually follow solver (GTO) strategy, is following it profitable, and are solver-like players more consistent?

Two layers of data, all from 2011 or later:

| Layer | Data | What it measures |
|---|---|---|
| Hand-level solver grading | 2019 Pluribus experiment, 10,000 six-max NLHE hands: 13 elite pros (each won $1M+) vs Facebook/CMU's superhuman AI, every hole card known ([PHH dataset](https://github.com/uoftcprg/phh-dataset)) | Every postflop decision in 584 randomly sampled heads-up flops, solved and graded by EV lost vs the solver's best action |
| Livestream results | 619 players, 21,496 player-sessions, 95,542 hours of televised cash games 2011–2026 (Hustler Casino Live, Poker at the Lodge, Triton, High Stakes Poker, ...) scraped from the [Highroll Poker tracker](https://highrollpoker.com/tracker) | Win rate, session-to-session consistency, and preflop distance from solver play |

## Findings

**1. Elite pros play very close to the solver, though not perfectly.**
Across 2,919 graded postflop decisions, the pros give up **0.94% of the pot per decision** on average. Pluribus, a near-equilibrium AI graded the same way, measures 0.75%; that is roughly the measurement floor for this solver setup. **4.3%** of pro decisions are clear mistakes (losing more than 5% of the pot).

| Street | EV lost per decision (% of pot) | Clear mistakes |
|---|---|---|
| Flop | 0.32% | 0.8% |
| Turn | 1.51% | 8.1% |
| River | 1.48% | 7.6% |

The leaks are on the turn and river. The commonest errors are betting where the solver checks, folding where it calls, and checking where it bets.

**2. Among elite pros, following the solver more closely did not visibly pay over 10k hands.**
- The rank correlation between the GTO adherence index and luck-adjusted win rate is +0.28 (p = 0.40, 11 pros), which is not significant.
- The sample's biggest winner, MrBlue (+18.4 ± 8.4 bb/100), has the *lowest* adherence among the regulars.
- Win-rate standard errors of 8–20 bb/100 swamp any effect. Even Pluribus shows −1.8 ± 7.9 bb/100 after all-in adjustment; the original study needed AIVAT variance reduction to show it won.

**3. Across 95,000 livestream hours, solver-like preflop play does pay, and comes with much more consistency.**
- **Win rate:** every 10 points further from solver-like VPIP/PFR costs **−1.39 BB/hr** (weighted regression, p = 0.0035). The most solver-like fifth of players wins +1.6 BB/hr pooled, and 59% of them are winners. The least solver-like fifth loses −1.7 BB/hr, and 44% are winners.
- **Consistency:** solver-like players swing less (rank correlation 0.39 between distance from GTO and result volatility, p < 1e-8, players with 100+ hours) and keep a steadier style (0.62).
- **Consistency alone isn't skill:** a steady style by itself does not predict winning (rank correlation 0.09, not significant).
- **Caveat:** this preflop proxy did *not* predict postflop solver EV loss on the Pluribus pros (rank correlation 0.04). It measures preflop discipline, and partly how recreational a player is, not full GTO play.

**4. Luck dominates poker results.**
In the livestream data, true skill differences are about ±3.8 BB/hr, while luck swings results by about ±107 BB/√hr. It takes **about 780 hours** before a player's results say more about skill than luck. Win rates only weakly persist between alternate halves of a player's sessions (correlation 0.16–0.24), while style persists strongly (0.95).

**Bottom line:**
- Top pros already play near-GTO; their remaining errors cost about 1% of the pot per decision, concentrated on later streets.
- At that level, extra adherence doesn't show up in results over 10k hands.
- Across the wider live-stream population, the disciplined, solver-like players win more and are far more consistent.
- Luck masks all of this for hundreds of hours.

## How it works

```
src/parse_phh.py         PHH hand histories -> data/processed/hands.jsonl
src/build_spots.py       empirical preflop ranges (from known hole cards) + solver jobs per heads-up flop
solver/ (Rust)           gto-grade: batch CLI over b-inary/postflop-solver (discounted CFR); solves each flop,
                         walks the real line, reports solver mix + per-action EV for the actual hand
scripts/run_solver.py    resumable, random-order driver (partial runs are unbiased samples)
src/grade.py             per-decision grades -> per-player postflop scores with cluster-bootstrap CIs
src/pluribus_stats.py    preflop agreement vs Pluribus, preflop frequencies, all-in-EV-adjusted win rates
scripts/scrape_highroll.py   livestream tracker scraper (stdlib, cached)
src/livestream.py        livestream skill/luck split (split-half), quintiles, weighted regression
src/analyze.py           pro scorecard + hypothesis tests
src/export_report.py     CSVs for the report dashboard (report/)
```

**Solver settings:**
- Target exploitability: 1.5% of the pot, with a 60 s cap per hand. Solves that end above 3% are dropped.
- Bet tree: one standard size per street (50% / 66% / all-in), all-in raises, plus every size actually used in the graded hand, so real actions map exactly.
- Memory: under 1.2 GB per tree.

**Coverage:**
- Multiway pots (~10% of flops) and all-in-preflop hands are not graded.
- Preflop is graded against Pluribus's own play, not a preflop solve.

**Reproduce:**

```bash
python3 -m venv ~/.venvs/pokermath && ~/.venvs/pokermath/bin/pip install pokerkit numpy pandas scipy statsmodels matplotlib treys
(cd solver && cargo build --release)            # set GTO_GRADE to the binary path if not using ~/.cache/gto-grade-target
P=~/.venvs/pokermath/bin/python
$P src/parse_phh.py && $P src/build_spots.py
$P scripts/run_solver.py                        # ~20-40 s per hand on a 10-core Mac; resumable
$P src/grade.py && $P src/pluribus_stats.py
$P scripts/scrape_highroll.py && $P src/livestream.py
$P src/analyze.py && $P src/export_report.py
```

Grading all 4,735 heads-up flops (instead of 584) takes about a day; rerun `scripts/run_solver.py` and it continues where it stopped.
