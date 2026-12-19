# Solver jobs

Working branch of [Poker Math](https://github.com/tylerhartmanbiz/Poker-Math): the solver, the hands waiting to be graded (`batch/`)
and the workflow that solves them. Each push of a new batch starts one run; the grades end up in the project's results.

The solver builds on `postflop-solver` (AGPL-3.0), see `solver/vendor/README.md` for the source and the changes.
