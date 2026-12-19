`postflop-solver` by Wataru Inariba (AGPL-3.0, https://github.com/b-inary/postflop-solver, commit 9d1509f) with these speed changes:

* `game/batch.rs`: showdowns and folds below one river card are evaluated together, 4 or 8 at a time.
* `game/runout.rs`: pots that are all-in before the river use a table of rivers won minus rivers lost, built once per spot.
* `solver.rs`: river cards can be dealt in rotating groups (`RIVER_GROUPS`); exploitability is always measured on the full game.

Checked on 31 real decisions against solutions at 0.3% exploitability: mean error of the graded EV loss 0.48% of the pot,
the same as full passes (0.49%) at the same 1.5% target.
