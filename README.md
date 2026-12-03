# Nonogram solver

A solver for the make.fun `nonogram-solver-01` bounty: one program answers
a whole set of 10 nonogram puzzles in a single run, writing one
`solution.txt` per instance (`#` filled, `.` empty, one line per row).

## How it works

These puzzles are random grids at about 50% density, and line solving on
its own settles almost nothing — on a 44x43 puzzle, propagation leaves
~1,870 of 1,892 cells unknown. So the search branches on whole rows, not
single cells:

1. **Exact line solving.** Each row and column is solved by dynamic
   programming: a forward table of where the first blocks can go and a
   backward table of where the remaining blocks can go. A cell is settled
   only when every placement of the blocks agrees on it; a line with no
   fitting placement is a contradiction. Lines are propagated to a fixed
   point, re-solving only the lines a change touches.
2. **Row search.** At each node the search picks the unassigned row with
   the fewest feasible placements (counted by DP, not enumerated) and tries
   placements for it. Fixing a whole row lets the column solver settle
   forced cells in every other row, which prunes the next row hard.
3. **Odds-weighted sampling.** A row can have hundreds of thousands of
   placements, so they are not enumerated. Instead, placements are drawn
   from the distribution weighted by the crossing columns' odds (each
   column's clue, on its own, says how likely the crossing cell is to be
   filled). A typical draw is tried — not the single most likely placement,
   which over-fits the odds and piles filled cells into the same columns.
   The best-scoring samples are tried first.
4. **Cheap rejection.** Before paying for full propagation, a placement is
   checked against every column with a forward-only feasibility test,
   tightest columns first, so a placement that breaks a column is rejected
   fast.
5. **Counted budgets, fixed restarts.** Work is bounded by counted line
   solves and placement attempts, never by the clock, and a search whose
   budget runs out is run again from scratch with a fresh draw sequence a
   fixed number of times. The only randomness comes from a fixed-seed
   generator, so two runs write byte-identical files.

## Running it locally

Node 22 or later (the file is erasable TypeScript; no dependencies, no
network):

```sh
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

It reads `puzzle.txt` from each directory under the input dir and writes
`solution.txt` into the matching directory under the output dir, creating
it as needed. With `MAKEFUN_DEBUG=1` it prints one line per puzzle to
stderr with the outcome and the counted work.

## Results

Scored with the kit's checker (`program/scorer/checker/check.mjs`), 1,000
points per solved instance:

| set | solved | score (of 1,000,000) | wall time |
| --- | ------ | -------------------: | --------: |
| practice (kit) | 5/10 | 500,000 | 9.3 s |
| fresh set 1 (seed `11…11`) | 4/10 | 400,000 | 9.4 s |
| fresh set 2 (seed `22…22`) | 4/10 | 400,000 | 9.6 s |

Practice set per instance:

| instance | size | result | work (line solves) | attempts |
| -------- | ---: | ------ | -----------------: | -------: |
| i001 | 22x17 | solved | 129 | 1 |
| i002 | 23x20 | solved | 166 | 3 |
| i003 | 30x24 | solved | 264 | 1 |
| i004 | 26x21 | solved | 184 | 2 |
| i005 | 44x43 | unsolved | 50,001 | 698 |
| i006 | 49x40 | solved | 8,248 | 68 |
| i007 | 61x66 | unsolved | 40,002 | 398 |
| i008 | 60x67 | unsolved | 40,002 | 559 |
| i009 | 65x69 | unsolved | 40,002 | 596 |
| i010 | 65x68 | unsolved | 40,002 | 478 |

For comparison, the house baseline (`line-guess`) scores 200,000 on the
practice set (2/10: i001 and i003). Unsolved instances are still answered
with a grid in the required format (unknown cells written as `.`), so every
instance counts as answered.

Two runs on the practice set produce byte-identical output (verified with
`diff -r`).

## Honest limits

The 60–70-a-side puzzles resist this search: their rows are only weakly
constrained until many are fixed, so the first few row choices are nearly
blind and contradictions surface a few rows in, while backtracking through
thousands of placements per row is expensive. Belief propagation was tried
and converges to overconfident but inconsistent assignments on these
puzzles; min-conflicts local search plateaus far from zero energy. The
budgets are therefore set tight on purpose — the large puzzles are capped
instead of chased — so the whole run stays around 10 seconds, far inside
the 60-second wall, even on a slower machine or a harder drawn set.
