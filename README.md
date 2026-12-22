<h1 align="center">Poker Math</h1>
<h3 align="center">Is it more profitable to follow GTO strategy or instincts?</h3>

<p align="center">
  <img alt="Hands solved" src="https://img.shields.io/badge/solver--graded%20decisions-2%2C919-2f6feb">
  <img alt="Livestream hours" src="https://img.shields.io/badge/livestream%20hours-95%2C542-2f6feb">
  <img alt="Players" src="https://img.shields.io/badge/players-632-2f6feb">
  <img alt="Top 1,000 earners" src="https://img.shields.io/badge/top%201%2C000%20earners-259%20scored-2f6feb">
  <img alt="Years" src="https://img.shields.io/badge/data-2011%E2%80%932026-8b949e">
  <img alt="Solver" src="https://img.shields.io/badge/solver-discounted%20CFR%20(Rust)-8b949e">
</p>

Poker solvers compute **GTO** (game-theory-optimal) strategy: a way of playing that can't be exploited. Every serious pro studies them. But do the best players actually *play* that way at the table, and does it make them money? This project measures both:

- **Hand by hand:** every postflop decision of 13 elite pros is graded against a solver.
- **Across hundreds of players:** 15 years of televised cash games show who wins and who is steady.
- **The top 1,000 tournament earners:** 1,439 hours of tournament livestreams, read by computer vision, grade 13,691 real decisions. **[See the full ranking →](LEADERBOARD.md)** · [▶ 80-second video](https://tylerhartmanbiz.github.io/Poker-Math/)

## TL;DR

| Question | Answer |
|---|---|
| Do elite pros follow the solver? | **Very closely.** They give up just **0.94% of the pot** per postflop decision, close to the superhuman Pluribus AI (0.75%) graded the same way. |
| Where do they deviate? | **The turn and river.** The flop is near-perfect (0.8% mistakes); about **8%** of turn and river decisions are clear mistakes. |
| Does more GTO = more profit at the elite level? | **Not detectably.** No significant link over 10k hands, and the biggest winner was the *least* solver-like regular. |
| Does it pay across the wider player pool? | **Yes.** Players furthest from GTO preflop lose about **1.7 BB/hour**; for every 10 points further from GTO, win rate drops **1.4 BB/hour** (p = 0.004). |
| Are GTO-style players more consistent? | **Yes, strongly.** They swing far less from session to session and keep a steadier style. |
| How close are the biggest tournament winners to GTO? | **Very close, and fairly even.** The 88 players with 50+ graded decisions score from 85% to 99% (median 94%). Errors grow street by street: flop 97%, turn 92%, river 89%. Higher earners lean slightly closer to GTO (ρ = 0.23, p ≈ 0.03). |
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

## 4. The top 1,000 tournament earners vs GTO

**[Full ranking of all 1,000 →](LEADERBOARD.md)** ([CSV](results/leaderboard.csv))

<p align="center"><a href="https://tylerhartmanbiz.github.io/Poker-Math/"><img src="docs/img/findings_video.png" width="640" alt="Watch the 80-second video of the findings"></a><br><sub>▶ <a href="https://tylerhartmanbiz.github.io/Poker-Math/">Watch the 80-second video of the findings</a> (made with <code>scripts/make_video.py</code>)</sub></p>

The 1,000 players with the most live-tournament earnings since 2011, in order of earnings, each graded on every decision of theirs that could be read from a tournament livestream. Sections 1–3 grade 13 pros from a research data set; this one grades the real players in real tournaments.

The first rows of the ranking (players with 50+ graded decisions; the full list has everyone):

| # | Player | Earnings 2011+ | GTO % | 95% range | Decisions |
|--:|---|--:|--:|--:|--:|
| 2 | Stephen Chidwick | $83.5M | **97%** | 94–99% | 106 |
| 3 | Jason Koon | $77.2M | **93%** | 87–98% | 61 |
| 4 | Mikita Badziakouski | $75.3M | **94%** | 91–97% | 167 |
| 5 | Adrian Mateos | $74.1M | **96%** | 94–97% | 386 |
| 14 | Seth Davies | $51.4M | **96%** | 92–99% | 89 |
| 15 | Steve O'Dwyer | $48.5M | **93%** | 88–96% | 81 |
| 18 | Aleksejs Ponakovs | $47.7M | **94%** | 91–97% | 206 |
| 20 | Artur Martirosian | $44.1M | **95%** | 93–97% | 325 |
| 24 | Sean Winter | $42.6M | **93%** | 88–98% | 56 |
| 25 | Sam Greenwood | $42.5M | **94%** | 89–97% | 52 |
| 29 | Erik Seidel | $40.2M | **97%** | 95–99% | 155 |
| 30 | Ben Heath | $39.9M | **98%** | 96–99% | 152 |
| 31 | Michael Watson | $39.7M | **96%** | 94–98% | 216 |
| 35 | Jesse Lonis | $35.4M | **89%** | 84–93% | 99 |
| 37 | Patrik Antonius | $32.4M | **96%** | 94–98% | 162 |

**What a score means.** Each decision is scored by how much of the pot it gives up against the solver's best play in that exact spot: 100% when it loses at most 1% of the pot (about the solver's own margin of error), falling in a straight line to 0% at 10%. A player's GTO % is the average over their decisions. A 97% player and a 90% player are far apart: most decisions are routine and score 100% for everyone, so the gap comes from the hard spots.

**Findings**

- **Everyone at this level is close to GTO.** Among the 88 solid players the median is **94%**, the range 85–99%, and the average decision gives up about **1.0% of the pot**, about the same as the Pluribus pros in section 1.
- **The river is where the money leaks.** Flop decisions score **97%**, turn **92%**, river **89%**. Short-stack preflop shoves and calls, checked against the push/fold equilibrium, score **89%**.
- **Earnings and GTO go together, weakly.** Among solid players, a higher earnings rank comes with a slightly higher GTO % (Spearman ρ = 0.23, p ≈ 0.03; ρ = 0.13, p ≈ 0.07 over all 210 players with 10+ decisions). It is a lean, not a law: Jesse Lonis, at #35 one of the biggest winners, is among the least solver-like regulars, much as MrBlue was in section 1.

**How the hands were collected**

| Step | Details |
|---|---|
| **Earnings list** | Every player in [CardPlayer's](https://www.cardplayer.com/poker-players) public database, ranked by live-tournament cashes from 2011 on, recounted cash by cash. |
| **Video** | 204 PokerStars EPT-family livestreams from 2022–2026 on YouTube and Twitch (the events with the most top-1,000 players first). 169 were read: **1,439 hours**, **23,737 hands**. 36 used older or other graphics the reader can't read, and 2 were not available in high enough quality. |
| **Reading** | A small neural network trained on the broadcasts plus Apple's OCR read the on-screen cards, names, stacks, bets and pot at 2 frames per second. A hand is kept only when the chips add up exactly on every street. |
| **Who is who** | The overlay shows surnames only. A name is credited to a player only when exactly one listed player with that surname cashed at that same festival. Ambiguous names (O'Neill, Park, Chen, Rocha, Liu and others) are left uncredited rather than guessed. |
| **Solving** | Every heads-up postflop hand that reached the flop with both hole cards shown and a top-1,000 player acting: 4,239 hands, solved with the same engine and empirical-range method as section 1 (ranges built from every hand shown in the broadcasts). Solves that end above 1.6% of the pot are dropped. Short-stack all-ins (≤ 15 big blinds) are graded against the push/fold equilibrium. |
| **Confidence** | Solid = 50+ decisions, early = 10–49, too few = under 10. The 95% range resamples whole hands. |

**Limits.** Broadcasts show the hands with action and both players' cards, so the sample is featured-table play, mostly at EPT events, and big-pot heads-up hands more than routine folds. Multiway pots and most preflop play (anything but short-stack all-ins) aren't graded. **741 of the 1,000** never sat at a featured table in a stream the reader handles (WSOP, Triton and PokerGO broadcasts use other graphics), so they have no score yet.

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

Top 1,000 tournament earners (section 4):
scripts/scrape_cardplayer_earnings.py   earnings list from CardPlayer (cached, resumable)
scripts/prefetch_videos.py              downloads the queued livestreams
scripts/extract_video.py, src/vision/   reads the broadcast graphics -> verified hands
scripts/match_players.py                on-screen surnames -> listed players
src/tour/build_spots.py                 empirical ranges + one solver job per heads-up hand
scripts/solve_queue.py, scripts/cloud.py  solving, locally and on GitHub Actions
scripts/pushfold_grade.py, src/pushfold/  short-stack all-in grader (push/fold equilibrium)
scripts/leaderboard.py                  results/leaderboard.csv; leaderboard_md.py -> LEADERBOARD.md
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
- **Tournament earnings:** [CardPlayer](https://www.cardplayer.com/poker-players) public player results, 2011 on.
- **Tournament hands:** PokerStars European Poker Tour livestreams on YouTube and Twitch, 2022–2026, read from the broadcast graphics. No video is stored or redistributed.
- **Livestream results:** the public [Highroll Poker livestream tracker](https://highrollpoker.com/tracker), sessions from 2011 on.

*Not affiliated with any of the shows, players or data providers. Pseudonyms are as published in the Pluribus logs.*
