<h1 align="center">Poker Math</h1>
<h3 align="center">Is it more profitable to follow GTO strategy or instincts?</h3>

<p align="center">
  <img alt="Hands solved" src="https://img.shields.io/badge/solver--graded%20decisions-2%2C919-2f6feb">
  <img alt="Livestream hours" src="https://img.shields.io/badge/livestream%20hours-95%2C542-2f6feb">
  <img alt="Players" src="https://img.shields.io/badge/players-632-2f6feb">
  <img alt="Years" src="https://img.shields.io/badge/data-2011%E2%80%932026-8b949e">
  <img alt="Solver" src="https://img.shields.io/badge/solver-discounted%20CFR%20(Rust)-8b949e">
</p>

Poker solvers compute **GTO** (game-theory-optimal) strategy: a way of playing that can't be exploited. Every serious pro studies them. But do the best players actually *play* that way at the table, and does it make them money? This project measures both:

- **Hand by hand:** every postflop decision of 13 elite pros is graded against a solver.
- **Across hundreds of players:** 15 years of televised cash games show who wins and who is steady.

## TL;DR

| Question | Answer |
|---|---|
| Do elite pros follow the solver? | **Very closely.** They give up just **0.94% of the pot** per postflop decision, close to the superhuman Pluribus AI (0.75%) graded the same way. |
| Where do they deviate? | **The turn and river.** The flop is near-perfect (0.8% mistakes); about **8%** of turn and river decisions are clear mistakes. |
| Does more GTO = more profit at the elite level? | **Not detectably.** No significant link over 10k hands, and the biggest winner was the *least* solver-like regular. |
| Does it pay across the wider player pool? | **Yes.** Players furthest from GTO preflop lose about **1.7 BB/hour**; for every 10 points further from GTO, win rate drops **1.4 BB/hour** (p = 0.004). |
| Are GTO-style players more consistent? | **Yes, strongly.** They swing far less from session to session and keep a steadier style. |
| How much is luck? | **A lot.** It takes about **780 hours** of play before results say more about skill than luck. |

**Verdict:** "instincts" only beat GTO at the very top. The elite players already play close to GTO, and their small departures from it are probably deliberate exploits. Everywhere else, the closer a player stays to solver fundamentals, the more they win and the less they swing. Luck hides all of this for hundreds of hours.

---

## 1. Elite pros vs the solver

The data is the [2019 Pluribus experiment](https://www.science.org/doi/10.1126/science.aay2400): 13 pros, each with $1M+ in career winnings, played 10,000 hands of six-max No-Limit Hold'em against Facebook/CMU's superhuman AI. Every hole card is in the public logs, so every decision can be graded exactly. The logs give the pros pseudonyms.

For 584 randomly sampled heads-up flops, a solver computed the equilibrium for that exact board, pot and stack depth. Each real decision was then scored by **how much EV it gave up** compared with the solver's best action for that exact hand.

<p align="center"><img src="docs/img/ev_loss_by_player.png" width="780"></p>

Most pros sit right on top of Pluribus. Their remaining gap from the solver is smaller than this method can measure precisely; only a few (MrBlue, Joe, ORen) clearly drift further.

<p align="center"><img src="docs/img/by_street.png" width="620"></p>

The deviations sit on later streets. The commonest mistakes:

- **betting where the solver checks**
- **folding where it calls** (over-folding)
- **checking where it bets**

### Does adherence pay at the top?

<p align="center"><img src="docs/img/adherence_vs_winrate.png" width="760"></p>

Rank correlation between adherence and luck-adjusted win rate: **+0.28 (p = 0.40)**. The error bars are the problem: 10,000 hands leaves every pro with a ±8–20 bb/100 standard error. Even Pluribus, which provably beat these players, shows −1.8 ± 7.9 bb/100 here; the original paper needed AIVAT variance reduction to show it won. The standout is **MrBlue**: the least solver-like regular and the biggest winner.

## 2. Fifteen years of televised cash games

I scraped session-level results and preflop stats for **619 players** (25+ hours each), covering **21,496 player-sessions** and **95,542 hours** of play from 2011–2026. Shows include Hustler Casino Live, Poker at the Lodge, Triton and High Stakes Poker.

Each player gets a **distance from GTO** score: how far their VPIP/PFR sits from a full-ring solver baseline (25% / 20%).

<p align="center"><img src="docs/img/livestream_quintiles.png" width="900"></p>

- **Profit:** win rate falls **1.39 BB/hour** for every 10 points further from GTO (precision-weighted regression, p = 0.0035). Most of this comes from the least GTO-like fifth, the loose, passive "instinct" players: 44% of them are winners, against 59% of the most GTO-like fifth.
- **Consistency:** distance from GTO correlates with result volatility (ρ = 0.39, p < 1e-8) and with style drift between sessions (ρ = 0.62), among players with 100+ hours.
- **Consistency alone is not skill:** a steady style without GTO fundamentals doesn't predict winning (ρ = 0.09, not significant).

> **Caveat:** this score uses preflop stats only, because livestreams don't publish full hand histories. Tested on the Pluribus pros, it did *not* predict postflop solver accuracy (ρ = 0.04). Read it as preflop discipline, which also tracks how recreational a player is, rather than full GTO play.

## 3. How big is luck?

Splitting each player's sessions into two alternating halves gives:

| | Persistence between halves |
|---|---|
| Playing style (VPIP) | ρ ≈ **0.95** |
| Win rate | ρ ≈ **0.16–0.24** |

True skill differences are about **±3.8 BB/hour**, while luck swings results by **±107 BB per √hour**. A player needs about **780 hours** before their results reflect skill more than luck.

---

## Method

| Step | Details |
|---|---|
| **Solver** | [b-inary/postflop-solver](https://github.com/b-inary/postflop-solver), an open-source discounted-CFR engine, the same algorithm family as PioSOLVER and GTO Wizard. A Rust CLI (`solver/`) batch-solves each flop, walks the real action line, and reports the solver's mix and per-action EV for the actual hand. |
| **Ranges** | Empirical. With every hole card known, the range for each preflop line (e.g. "CO opens, BTN calls") is what players actually held when they took it, kernel-smoothed across neighbouring hands. |
| **Bet trees** | One standard size per street (50% / 66% / all-in), all-in raises, plus every size actually used in the graded hand, so real actions map exactly. Solved to ~1.5% of the pot (solves that end above 3% are dropped). |
| **Grades** | EV loss = EV(best action) − EV(chosen action) for that exact hand, as % of pot. Mixed strategies cost 0. Mistake = loss > 5% of pot. The **GTO adherence index** combines preflop agreement with Pluribus, postflop EV loss and mistake rate (z-scores, scaled 0–100). |
| **Luck** | Pluribus results are all-in-EV adjusted. Livestream skill and luck are separated by split-half covariance, with empirical-Bayes shrinkage for the "skill-adjusted" win rates. |
| **Not covered** | Multiway pots (~10% of flops) and all-in-preflop hands. Preflop is compared with Pluribus's play rather than a separate preflop solve. 584 of 4,735 heads-up flops are graded; the driver resumes to grade the rest. |

### Project layout

```
src/parse_phh.py            PHH hand histories -> structured hands
src/build_spots.py          empirical ranges + one solver job per heads-up flop
solver/                     gto-grade: Rust batch grader over postflop-solver
scripts/run_solver.py       resumable, random-order solver driver
src/grade.py                per-decision grades -> per-player scores (bootstrap CIs)
src/pluribus_stats.py       preflop agreement, frequencies, all-in-adjusted win rates
scripts/scrape_highroll.py  livestream tracker scraper (stdlib, cached)
src/livestream.py           skill/luck split, quintiles, weighted regression
src/analyze.py              pro scorecard + hypothesis tests
src/make_figures.py         README charts
results/                    every output table (CSV / JSON)
```

### Reproduce

```bash
python3 -m venv ~/.venvs/pokermath
~/.venvs/pokermath/bin/pip install pokerkit numpy pandas scipy statsmodels matplotlib treys
(cd solver && CARGO_TARGET_DIR=~/.cache/gto-grade-target cargo build --release)
P=~/.venvs/pokermath/bin/python
$P src/parse_phh.py && $P src/build_spots.py
$P scripts/run_solver.py          # ~20-40 s per hand on a 10-core Mac; stop and resume any time
$P src/grade.py && $P src/pluribus_stats.py
$P scripts/scrape_highroll.py && $P src/livestream.py
$P src/analyze.py && $P src/make_figures.py
```

## Data sources

- **Hand histories:** [uoftcprg/phh-dataset](https://github.com/uoftcprg/phh-dataset) (CC BY 4.0). Kim, *Recording and Describing Poker Hands* (2023).
- **Pluribus:** Brown & Sandholm, *Superhuman AI for multiplayer poker*, Science (2019).
- **Livestream results:** the public [Highroll Poker livestream tracker](https://highrollpoker.com/tracker), sessions from 2011 on.

*Not affiliated with any of the shows, players or data providers. Pseudonyms are as published in the Pluribus logs.*
