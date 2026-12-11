# Is the EV the Big 2 hint shows right? A check against a range-EV benchmark (2026-12-10)

**Asked by the owner:** a robust check of the EV number each hint shows (EV: the mover's
expected final score of the deal in points, the `score` beside a hinted move), using the
lesson from Dou Dizhu, where the EV had been scored against one play-out of the one real deal
(a poor truth).

## Headline

**No, outside the last cards. The hint's move is as good as the network's own top move, but the
score it shows next to a move is not a reliable EV, and the differences between the scores of
the serious candidates carry no usable information while more than 20 cards are left, and
mislead with 29 or more.**

**Cause (Task 75, §9-11):** the search reads each new position's value from the next player's
side, and it deals the hidden cards with the belief network, whose layouts disagree with the play
so far. Changing both cuts the score's error from 6.73 to 2.21 points and makes the differences
between serious moves usable (share 0.57). The phone's WebAssembly gives the same hints as this
source.

**Fix (Task 76, §12):** the engine now reads the value from the mover's side: error 6.73 to
4.46, share on serious moves -0.81 to 0.38, the pick as good as before. Dealing by the history
and hiding few-visit scores wait for the owner.

Measured on 1,008 decisions, against a benchmark whose own error is about 0.5 points a move:

| What | Result |
|---|---|
| The first move's shown score against the benchmark (RMS error, the benchmark's own error taken off) | **6.7 points**; half the scores are within 2.2 points, 24 % are off by more than 5, 11 % by more than 10 |
| Bias of the first move's score (mean of shown minus benchmark) | **+0.11 ± 0.42**: none. The errors go both ways |
| Share of the real differences between moves that the shown differences reproduce, every move the search valued | **0.05** [-0.15, 0.21] as shown; **-0.81** [-1.24, -0.48] for moves with at least 30 visits |
| The same between the listed moves (the second and third against the first) | **0.36** [0.17, 0.51] as shown; **-0.43** [-0.82, -0.14] for moves with at least 30 visits |
| The first listed move is the benchmark's best | **70 %**; it loses 1.7 points when it is not, **0.51 a decision** on average. The network's top move with no search: 69 %, 0.50 |
| The benchmark's own error (one run, per move) | about **0.5 points** (0.5 to 0.6 with more than 20 cards left, under 0.1 with 20 or fewer) |

"Share" is 1 when the shown differences equal the real ones, 0 when they tell nothing (as if
every move showed the same score), and below 0 when a player is better off ignoring them.

By stage (cards left in all four hands), every number against the same benchmark:

| Cards left | First move's score, RMS error | Share, moves with at least 30 visits | First move is the best | Points lost a decision |
|---|---:|---:|---:|---:|
| 45-52 | 10.1 | -0.77 | 70 % | 0.68 |
| 37-44 | 8.6 | -1.82 | 64 % | 0.47 |
| 29-36 | 6.4 | -1.10 | 61 % | 0.66 |
| 21-28 | 6.6 | -0.24 | 61 % | 0.82 |
| 13-20 | 3.1 | 0.09 | 71 % | 0.35 |
| 2-12 | 1.2 | 0.78 | 91 % | 0.10 |

Where it is sound: **the exact endgame** (71 decisions where the hint solved the position
instead of searching): score error 0.55 points, share 0.89, the first move the best in 70 of 71.

Four things a player sees today that follow from this:

1. **The list is in the order of the search's visits, not of the shown scores.** In 420 of the
   1,008 positions a move lower in the list shows a higher score than the first. The first move
   is the better advice: taking the listed move with the highest shown score instead would lose
   1.22 points a decision, not 0.51.
2. **139 of the 2,790 listed moves were never tried by the search and show score 0.00**, as if
   that were their value; 441 more rest on 1 to 29 visits.
3. **The gap is not search noise.** Asked twice with another random seed, the hint repeats
   itself: same first move 98 % of the time, the first move's score within 0.74 points (RMS),
   and the second run reproduces 0.91 of the first run's differences. So the scores are
   steadily different from the benchmark, not merely jittery; more simulations would not fix it.
4. **The network's own value of a move, with no search at all, is the better EV**: error 4.7
   points on the first move, share 0.78 [0.71, 0.83] over all moves and 0.67 between the listed
   ones. The search makes the shown number worse than what it started from.

It is also not a matter of the benchmark's convention (§7): playing the same layouts out with
moves drawn at temperature 1 instead of top moves moves a move's EV by under 1 point and leaves
the hint's scores exactly as far away (share -0.27 against both, on the 180 check positions).

An example (deal `g202612100001169`, 36 cards left). Seat 1 holds 11 cards and must answer K♥:

| Move | Search visits | Score the hint shows | Benchmark EV |
|---|---:|---:|---:|
| pass (listed first) | 1,494 | -1.50 | +7.35 ± 0.31 |
| 2♦ (second) | 268 | +4.19 | +5.73 ± 0.23 |
| 2♠ (third) | 157 | +4.45 | +5.61 ± 0.36 |
| A♣ (not listed) | 81 | +1.79 | -0.38 ± 0.16 |

The advice (pass) is right. The numbers say passing costs 6 points against 2♠; in truth it gains
1.7. "Diff" below means these differences: 2♦ is +5.69 in the hint's column and -1.63 in the
benchmark's.

## 1. What was compared

**Positions.** 1,008 decisions from 4,063 fresh deals (seed 20261210) in which all four seats
play the app's network (hour 88, `models/big2-selfplay.pknn`) with each move drawn from its
prior at temperature 1 (the app's `master` level; temperature 1 means a move the network gives
30 % is played 30 % of the time). One decision a deal, 84 for each of 12 cells: 6 stages by cards
left in all hands (45-52, 37-44, 29-36, 21-28, 13-20, 2-12) times leading a trick or answering a
play. Forced decisions (one legal move) are left out. The seat and the cell are fixed before the
deal is dealt and the deal stops at the seat's first decision in the cell, so whether a decision
is taken depends only on what its mover sees. That makes the real hidden hands an exact draw
from the mover's posterior under the model, which the sampler relies on.

**The stated EV** is what the app shows: `Api::hint(game, seat, budget_ms = 0)` on the restored
position, with the belief network loaded, reading each listed move's `score` and `win_rate`.
The hint lists three moves; for the others the value comes from `solver::judge`, the function
the hint calls, with the same seed (it returned the hint's own moves, scores and visits on
1,008 of 1,008 positions). Nothing in `crates/app-api` was changed.

- The app does load the belief network before a hint: `hk-games/app/src/engine/load.ts` starts
  the download with the engine and `prepareCall` waits for it before `hint`, `grade` and
  `review`; its file is byte for byte `models/big2-belief.pknn`, and hk-games' copy of
  `solver.rs` differs from this repo's only in comments. Not checked: that the WebAssembly file
  the phone downloads was built from that source.
- The app asks with `budget_ms = 800` (`HINT_BUDGET_MS`), so a slow phone can cut the search
  short. This check used no budget (the full 2,000 simulations, the same answer every time):
  the hint at its best.

**The benchmark EV** of a move: play the move, then let all four seats (the mover included)
play the network's top move to the end, take the mover's real final score in points (tiered
penalties, pairwise settlement, 包 as the engine scores it), and average over 1,024 layouts of
the hidden cards. A layout is one way to give the cards the mover cannot see to the other three
seats. Each layout counts in proportion to the probability, under the network at temperature 1,
of every play and pass those three seats made so far (`HistoryWeights::log_lik`): layouts in
which the others would not have played as they did hardly count. The same 1,024 layouts are used
for every move of a position, so differences between moves are far more precise than the EVs
themselves.

- Up to 200,000 possible layouts (327 positions): every layout is listed with its weight and
  the 1,024 are independent draws from that exact list.
- More (681 positions): a Metropolis walk from the real deal. A step proposes trading one card
  (two in a quarter of the steps) between two hidden hands and accepts with probability
  min(1, new weight / old weight); every 64th layout is kept (65,472 steps a position). The
  walk needs no warm-up because it starts from an exact draw.
- Menu: every legal move where there are at most 16 (969 positions); else 16: the hint's three,
  the network's top move, then the moves the search visited most (39 positions). 6,172 moves
  valued, each in 1,024 layouts.

**Scores.** RMS (root mean square) is the typical size of an error, large ones counting more;
a standard error (se, the ± after a benchmark EV) is the typical size of the benchmark's own
sampling error. For a set of positions: (a) RMS error of a move's shown score against the benchmark,
with the benchmark's own variance (from its batch means) taken off; (b) bias: the mean of
shown minus benchmark for the hint's first move; (c) share = 1 - Σ(benchmark diff - shown
diff)² / Σ(benchmark diff)², where a move's diff is its EV minus the first listed move's EV in
the same column, over every move the search valued, with a 95 % interval from drawing the
positions again 2,000 times; (d) the same over the hint's second and third moves only; (e) how
often the first listed move is the benchmark's best, and the benchmark EV it gives up; (f) the
same scores for two stand-ins: one play-out on the real deal, and the network's value head.
"Clearly not the best": the best move's lead over the first listed move is more than twice its
standard error.

## 2. The hint as the app shows it

Every move with a number: the three listed ones (the 139 unvisited ones at their shown 0.00) and
every other move the search visited at least once.

| Positions | n | EV error of the first move (RMS, net) | Bias of the first move | EV error, every valued move (RMS, net) | Share, every valued move [95 %] (moves) | Share, listed moves [95 %] (moves) | First move is the benchmark's best | Lost when not | Lost on average | Clearly not the best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1008 | 6.73 | +0.11 ± 0.42 | 10.15 | 0.05 [-0.15, 0.21] (4069) | 0.36 [0.17, 0.51] (1782) | 70 % | 1.70 | 0.51 | 17 % |
| 45-52 cards | 168 | 10.13 | -0.84 ± 1.53 | 13.50 | -0.12 [-0.91, 0.29] (737) | 0.34 [0.04, 0.56] (310) | 70 % | 2.30 | 0.68 | 10 % |
| 37-44 cards | 168 | 8.64 | -0.33 ± 1.31 | 11.86 | -0.07 [-0.44, 0.17] (1035) | -0.28 [-0.97, 0.14] (316) | 64 % | 1.29 | 0.47 | 14 % |
| 29-36 cards | 168 | 6.35 | +0.35 ± 0.97 | 10.05 | 0.01 [-0.57, 0.36] (815) | 0.48 [-0.42, 0.74] (313) | 61 % | 1.68 | 0.66 | 23 % |
| 21-28 cards | 168 | 6.60 | +0.81 ± 1.00 | 8.97 | 0.15 [-0.21, 0.42] (697) | 0.43 [0.09, 0.68] (300) | 61 % | 2.11 | 0.82 | 27 % |
| 13-20 cards | 168 | 3.06 | +0.56 ± 0.46 | 5.33 | 0.57 [0.30, 0.74] (447) | 0.59 [0.27, 0.76] (290) | 71 % | 1.21 | 0.35 | 21 % |
| 2-12 cards | 168 | 1.17 | +0.12 ± 0.18 | 2.36 | 0.72 [0.64, 0.79] (338) | 0.68 [0.57, 0.77] (253) | 91 % | 1.17 | 0.10 | 8 % |
| Leading | 504 | 5.80 | +0.07 ± 0.51 | 8.64 | 0.13 [-0.18, 0.34] (2497) | 0.59 [0.37, 0.72] (960) | 65 % | 1.21 | 0.42 | 19 % |
| Following | 504 | 7.55 | +0.15 ± 0.66 | 12.00 | -0.09 [-0.35, 0.13] (1572) | -0.01 [-0.21, 0.16] (822) | 74 % | 2.36 | 0.60 | 15 % |
| A seat holds one card (包 near) | 191 | 2.93 | +0.23 ± 0.42 | 6.74 | 0.46 [0.18, 0.68] (468) | 0.49 [0.18, 0.74] (299) | 83 % | 1.91 | 0.33 | 15 % |
| No seat holds one card | 817 | 7.34 | +0.08 ± 0.50 | 10.57 | -0.00 [-0.24, 0.17] (3601) | 0.33 [0.10, 0.49] (1483) | 67 % | 1.67 | 0.56 | 18 % |
| Hint from the exact endgame | 71 | 0.55 | +0.02 ± 0.13 | 1.26 | 0.89 [0.78, 0.95] (117) | 0.87 [0.73, 0.94] (97) | 99 % | 2.00 | 0.03 | 1 % |
| Hint from the search | 937 | 6.98 | +0.12 ± 0.45 | 10.34 | 0.04 [-0.18, 0.20] (3952) | 0.35 [0.15, 0.49] (1685) | 68 % | 1.70 | 0.55 | 19 % |

Reading the "All" line: the first move's score is 6.73 points from the benchmark (RMS); over
all 4,069 other valued moves the shown diffs reproduce 0.05 of the real ones; between listed
moves 0.36; the first move is the benchmark's best in 70 % of positions and gives up 0.51 points
a decision; in 17 % another move is clearly better.

- **Stage.** The error falls from 10 points with nearly all cards out to 1.2 with 12 or fewer.
  The share is near zero or below until 20 cards are left.
- **Leading against following.** The score of the first move is worse when following (7.6
  against 5.8), and the shares between listed moves differ sharply: 0.59 leading, -0.01
  following. When following, "pass" is usually on the list and its shown score is often far
  off (the example above).
- **包 near** (a seat holds one card; 191 positions, mostly late): error 2.9, share 0.46, first
  move best in 83 %. Where the next player holds one card (64): error 2.1, share 0.66 [0.37,
  0.82], best move 95 %. Where 包 ends at least 10 % of the first move's play-outs (25
  positions): error 5.1, bias +0.9 ± 2.0, share 0.44. The worry that the
  value head cannot express 包 (`bao-rule.md`) does not show as a bias here; the sample of 25
  is small.

The positive shares "as shown" lean on moves the search barely tried: their shown scores are low
or 0.00 and they are usually bad moves, so "much lower" comes out right by default. Among the
moves the search itself counts as evaluated (30 visits or more, the app's own line), the picture
is the one that matters for a player comparing two serious candidates:

| Positions | n | EV error of the first move (RMS, net) | Bias of the first move | EV error, every valued move (RMS, net) | Share, every valued move [95 %] (moves) | Share, listed moves [95 %] (moves) | First move is the benchmark's best | Lost when not | Lost on average | Clearly not the best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1008 | 6.73 | +0.11 ± 0.42 | 7.87 | -0.81 [-1.24, -0.48] (1942) | -0.43 [-0.82, -0.14] (1217) | 70 % | 1.70 | 0.51 | 17 % |
| 45-52 cards | 168 | 10.13 | -0.84 ± 1.53 | 10.34 | -0.77 [-2.03, -0.05] (315) | -0.74 [-1.81, -0.15] (189) | 70 % | 2.30 | 0.68 | 10 % |
| 37-44 cards | 168 | 8.64 | -0.33 ± 1.31 | 9.84 | -1.82 [-3.20, -0.92] (460) | -1.01 [-3.01, -0.20] (246) | 64 % | 1.29 | 0.47 | 14 % |
| 29-36 cards | 168 | 6.35 | +0.35 ± 0.97 | 8.51 | -1.10 [-2.64, -0.39] (387) | -1.23 [-3.18, -0.36] (229) | 61 % | 1.68 | 0.66 | 23 % |
| 21-28 cards | 168 | 6.60 | +0.81 ± 1.00 | 6.76 | -0.24 [-0.83, 0.12] (356) | 0.09 [-0.36, 0.29] (214) | 61 % | 2.11 | 0.82 | 27 % |
| 13-20 cards | 168 | 3.06 | +0.56 ± 0.46 | 3.56 | 0.09 [-0.23, 0.34] (232) | 0.11 [-0.28, 0.40] (178) | 71 % | 1.21 | 0.35 | 21 % |
| 2-12 cards | 168 | 1.17 | +0.12 ± 0.18 | 1.60 | 0.78 [0.63, 0.87] (192) | 0.76 [0.58, 0.86] (161) | 91 % | 1.17 | 0.10 | 8 % |

Of 793 listed second and third moves with at least 30 visits where the benchmark's difference
is clear (over twice its error), the hint has the sign right (better or worse than the first)
in 486: 61 %.

## 3. Stand-ins: one play-out on the real deal, and the value head

The old kind of truth, **one play-out on the real deal** (the same play-out as the benchmark's,
on the one real layout), scored as if it were the stated EV. In this table and the next, the
last four columns are about the stand-in's own pick (its highest-valued move), and diffs are
still taken against the hint's first move:

| Positions | n | EV error of the first move (RMS, net) | Bias of the first move | EV error, every valued move (RMS, net) | Share, every valued move [95 %] (moves) | Share, listed moves [95 %] (moves) | First move is the benchmark's best | Lost when not | Lost on average | Clearly not the best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1008 | 11.54 | +0.62 ± 0.71 | 13.34 | -0.45 [-0.91, -0.10] (5164) | -0.69 [-1.38, -0.22] (1782) | 54 % | 4.25 | 1.96 | 36 % |
| 45-52 cards | 168 | 17.22 | +1.05 ± 2.61 | 19.29 | -2.12 [-5.31, -0.57] (986) | -2.65 [-5.76, -1.12] (310) | 38 % | 5.93 | 3.70 | 46 % |
| 37-44 cards | 168 | 15.78 | +0.41 ± 2.39 | 15.79 | -0.72 [-1.51, -0.20] (1308) | -2.40 [-6.42, -0.92] (316) | 32 % | 5.24 | 3.58 | 52 % |
| 29-36 cards | 168 | 12.96 | +1.21 ± 1.96 | 12.88 | 0.21 [-0.43, 0.51] (1082) | -0.34 [-2.77, 0.33] (313) | 40 % | 3.95 | 2.35 | 49 % |
| 21-28 cards | 168 | 8.71 | +0.89 ± 1.32 | 9.05 | 0.47 [0.23, 0.65] (871) | 0.58 [0.17, 0.78] (300) | 55 % | 3.89 | 1.74 | 35 % |
| 13-20 cards | 168 | 2.90 | +0.13 ± 0.44 | 2.89 | 0.93 [0.87, 0.96] (561) | 0.89 [0.76, 0.95] (290) | 68 % | 0.90 | 0.29 | 27 % |
| 2-12 cards | 168 | 1.27 | +0.05 ± 0.19 | 1.90 | 0.85 [0.74, 0.93] (356) | 0.90 [0.83, 0.95] (253) | 90 % | 1.14 | 0.11 | 8 % |

It misses the first move's benchmark EV by 11.5 points and reproduces little or none of the
differences while 29 or more cards are left. Judged against it, any EV would look bad, and a
good one could not be told from a poor one: that is the Dou Dizhu lesson, and it holds for Big 2. Late in the deal it
turns good (share 0.93 at 13-20 cards) because by then the history pins the hidden cards down
to a handful of layouts.

**The network's value head** (the expected score the network itself gives a move, read from the
mover's own side, no search; `PvOutput::candidate_score`):

| Positions | n | EV error of the first move (RMS, net) | Bias of the first move | EV error, every valued move (RMS, net) | Share, every valued move [95 %] (moves) | Share, listed moves [95 %] (moves) | First move is the benchmark's best | Lost when not | Lost on average | Clearly not the best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1008 | 4.74 | +0.33 ± 0.29 | 5.37 | 0.78 [0.71, 0.83] (5164) | 0.67 [0.55, 0.78] (1782) | 66 % | 2.34 | 0.79 | 20 % |
| 45-52 cards | 168 | 6.27 | -0.09 ± 0.96 | 5.51 | 0.68 [0.58, 0.85] (986) | 0.67 [0.48, 0.88] (310) | 68 % | 2.66 | 0.86 | 12 % |
| 37-44 cards | 168 | 4.51 | +0.94 ± 0.68 | 5.09 | 0.83 [0.78, 0.87] (1308) | 0.70 [0.48, 0.82] (316) | 63 % | 1.46 | 0.54 | 12 % |
| 29-36 cards | 168 | 5.60 | +0.76 ± 0.84 | 5.35 | 0.85 [0.71, 0.91] (1082) | 0.81 [0.43, 0.91] (313) | 60 % | 1.62 | 0.64 | 23 % |
| 21-28 cards | 168 | 5.67 | +0.09 ± 0.86 | 6.11 | 0.80 [0.69, 0.87] (871) | 0.76 [0.52, 0.87] (300) | 57 % | 2.16 | 0.92 | 29 % |
| 13-20 cards | 168 | 3.03 | +0.34 ± 0.46 | 5.95 | 0.59 [0.40, 0.81] (561) | 0.39 [0.18, 0.78] (290) | 69 % | 3.72 | 1.15 | 23 % |
| 2-12 cards | 168 | 1.53 | -0.09 ± 0.23 | 2.83 | 0.67 [0.57, 0.76] (356) | 0.62 [0.52, 0.73] (253) | 80 % | 3.18 | 0.62 | 18 % |

As an EV it is closer to the benchmark than the hint at every stage but the last, where the
hint has its exact endgame (2-12 cards: 1.5 against 1.2). As advice it is worse: the move with
the highest value-head score loses 0.79 a decision against the hint's 0.51.

## 4. Is it search noise? The hint asked twice

Every position again with another game seed, which changes only the search's random numbers:

| Stage | Positions | Same first move | RMS difference of the first move's score | Moves with at least 30 visits both times | RMS difference of their diff | Share of the first run's diffs the second reproduces |
|---|---:|---:|---:|---:|---:|---:|
| All | 1008 | 98 % | 0.74 | 1875 | 1.17 | 0.91 |
| 45-52 cards | 168 | 96 % | 0.61 | 301 | 1.26 | 0.91 |
| 37-44 cards | 168 | 98 % | 0.82 | 432 | 1.30 | 0.93 |
| 29-36 cards | 168 | 98 % | 0.83 | 377 | 1.35 | 0.92 |
| 21-28 cards | 168 | 95 % | 1.12 | 343 | 1.22 | 0.86 |
| 13-20 cards | 168 | 99 % | 0.48 | 231 | 0.72 | 0.80 |
| 2-12 cards | 168 | 100 % | 0.23 | 191 | 0.39 | 0.99 |

The hint's numbers repeat to about 1 point, so the 6.7-point gap to the benchmark is a steady
property of how the search values moves.

**Cause: not established.** Two readings of the same network were scored on the 180 check
positions against the same benchmark: from the mover's side (above), and as the search reads a
position right after the move, from the next player's side, where the network sees the next
player's cards and not the mover's:

| Positions | n | EV error of the first move (RMS, net) | Bias of the first move | EV error, every valued move (RMS, net) | Share, every valued move [95 %] (moves) | Share, listed moves [95 %] (moves) | First move is the benchmark's best | Lost when not | Lost on average | Clearly not the best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| The hint | 180 | 6.49 | +0.63 ± 0.95 | 9.09 | -0.27 [-0.62, -0.03] (706) | -0.07 [-0.41, 0.22] (321) | 67 % | 1.85 | 0.62 | 17 % |
| Value head, mover's side | 180 | 4.88 | +0.99 ± 0.70 | 4.96 | 0.81 [0.70, 0.87] (914) | 0.61 [0.38, 0.77] (321) | 65 % | 2.25 | 0.79 | 19 % |
| Value head, next player's side | 180 | 9.63 | -0.31 ± 1.41 | 12.65 | -0.38 [-0.94, -0.04] (914) | -0.37 [-1.12, 0.07] (321) | 32 % | 5.03 | 3.41 | 62 % |

Read from the next player's side the network is a poor judge of the mover's score (error 9.6,
share -0.38), and that is where the search's values start: `crates/search/src/puct.rs` values a
new node from the side of the player to move there. But the hint's numbers are not simply that
reading either (share of its diffs reproduced -0.09; of the mover's-side reading -0.20). So this
is a candidate, not a finding; the search's mix of moves below the root and the belief network's
layouts are the others. Not tested here.

(Task 75 tested them: §9. The next player's reading and the belief network's layouts are the cause.)

## 5. Win rate

The hint's `win_rate` (chance the mover goes out first) against the benchmark's share of
layouts in which the mover goes out first, in percentage points:

| Positions | n | First move: RMS error | First move: bias | Listed moves: RMS error |
|---|---:|---:|---:|---:|
| All | 1008 | 16.4 pts | +2.4 pts | 19.9 pts |
| 45-52 cards | 168 | 16.9 pts | -0.7 pts | 18.4 pts |
| 37-44 cards | 168 | 16.8 pts | +1.3 pts | 18.2 pts |
| 29-36 cards | 168 | 15.6 pts | +3.1 pts | 18.7 pts |
| 21-28 cards | 168 | 17.1 pts | +4.6 pts | 19.8 pts |
| 13-20 cards | 168 | 17.6 pts | +3.7 pts | 23.1 pts |
| 2-12 cards | 168 | 14.2 pts | +2.4 pts | 21.3 pts |
| Leading | 504 | 17.0 pts | +2.8 pts | 19.9 pts |
| Following | 504 | 15.8 pts | +2.1 pts | 20.0 pts |
| A seat holds one card (包 near) | 191 | 16.6 pts | +2.7 pts | 22.2 pts |
| No seat holds one card | 817 | 16.3 pts | +2.4 pts | 19.4 pts |
| Hint from the exact endgame | 71 | 5.3 pts | +0.1 pts | 13.6 pts |
| Hint from the search | 937 | 17.0 pts | +2.6 pts | 20.3 pts |

Off by 16 points on the first move at every stage, with a small lean to the hopeful side
(+2.4); 5 points where the exact endgame answered.

## 6. The benchmark's own error

**How the layouts were drawn.** "Effective layouts" is how many equally likely layouts would
carry the same information as the weighted list (late in a deal the history leaves very few).
The standard errors come from batch means: the 1,024 layouts in 16 consecutive batches of 64,
which stays honest when neighbouring layouts of a walk resemble each other.

| Stage | Positions | Listed (exact draws) | Median layouts listed | Median effective layouts of a listing | Walked | Median share of steps accepted | Median distinct layouts of 1,024 (walk) | Lowest | Median se of a move's EV | Median se of a diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 1008 | 327 | 756 | 7 | 681 | 26 % | 1,024 | 19 | 0.36 | 0.35 |
| 45-52 cards | 168 | 0 | – | – | 168 | 79 % | 1,024 | 1,024 | 0.53 | 0.65 |
| 37-44 cards | 168 | 0 | – | – | 168 | 33 % | 1,024 | 961 | 0.44 | 0.45 |
| 29-36 cards | 168 | 0 | – | – | 168 | 20 % | 1,023 | 844 | 0.38 | 0.36 |
| 21-28 cards | 168 | 30 | 32,175 | 189 | 138 | 15 % | 959 | 208 | 0.19 | 0.18 |
| 13-20 cards | 168 | 129 | 7,920 | 19 | 39 | 13 % | 696 | 19 | 0.05 | 0.05 |
| 2-12 cards | 168 | 168 | 168 | 4 | 0 | – | – | – | 0.01 | 0.01 |

**Three check runs**, each compared with the main run move by move. "Expected" is what the two
runs' batch-mean errors predict for the difference; a walk that mixed badly would show a larger
difference than expected.

**A second run, another seed (same method)**

| Stage | Positions | Moves | RMS difference of a move's EV | Expected from the batch means | RMS difference of a move's diff | Expected | Mean difference (first move) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 180 | 1094 | 0.72 | 0.72 | 0.76 | 0.76 | -0.00 ± 0.08 |
| 45-52 cards | 30 | 186 | 0.82 | 0.90 | 0.94 | 0.97 | +0.12 ± 0.26 |
| 37-44 cards | 30 | 276 | 0.88 | 0.83 | 0.80 | 0.89 | +0.00 ± 0.25 |
| 29-36 cards | 30 | 233 | 0.81 | 0.77 | 0.92 | 0.82 | -0.14 ± 0.25 |
| 21-28 cards | 30 | 173 | 0.66 | 0.67 | 0.65 | 0.62 | +0.02 ± 0.23 |
| 13-20 cards | 30 | 119 | 0.12 | 0.18 | 0.14 | 0.16 | -0.02 ± 0.06 |
| 2-12 cards | 30 | 107 | 0.10 | 0.12 | 0.12 | 0.11 | +0.00 ± 0.02 |

**Walk from a random layout (after a burn-in) against the main run**

| Stage | Positions | Moves | RMS difference of a move's EV | Expected from the batch means | RMS difference of a move's diff | Expected | Mean difference (first move) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 120 | 839 | 0.73 | 0.82 | 0.73 | 0.87 | -0.05 ± 0.11 |
| 45-52 cards | 30 | 186 | 0.81 | 0.89 | 0.95 | 0.97 | -0.01 ± 0.24 |
| 37-44 cards | 30 | 276 | 0.80 | 0.83 | 0.77 | 0.90 | +0.03 ± 0.29 |
| 29-36 cards | 30 | 233 | 0.67 | 0.82 | 0.58 | 0.85 | -0.14 ± 0.17 |
| 21-28 cards | 24 | 129 | 0.54 | 0.74 | 0.47 | 0.67 | -0.08 ± 0.17 |
| 13-20 cards | 6 | 15 | 0.23 | 0.20 | 0.30 | 0.26 | -0.01 ± 0.23 |

**Walk from the real deal against the exact listing**

| Stage | Positions | Moves | RMS difference of a move's EV | Expected from the batch means | RMS difference of a move's diff | Expected | Mean difference (first move) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 327 | 1365 | 0.25 | 0.26 | 0.24 | 0.26 | -0.01 ± 0.02 |
| 21-28 cards | 30 | 241 | 0.53 | 0.56 | 0.45 | 0.50 | +0.01 ± 0.13 |
| 13-20 cards | 129 | 600 | 0.14 | 0.16 | 0.16 | 0.17 | -0.02 ± 0.02 |
| 2-12 cards | 168 | 524 | 0.11 | 0.08 | 0.12 | 0.08 | -0.00 ± 0.01 |

- A second run of 180 positions (15 a cell) with another seed differs by 0.72 points a move
  (RMS), as expected, so one run's error is about 0.5 (0.72 / √2): 0.5 to 0.6 with more than 20
  cards left, under 0.1 below. For a diff the same.
- A walk started from a uniformly random layout instead of the real deal (after 8,192 warm-up
  steps; the 120 of those positions that were walked) agrees with the main run just as well, so
  the answer does not come from starting at the real deal.
- On all 327 positions where the exact list exists, the walk agrees with it (0.25 against an
  expected 0.26; mean difference -0.01 ± 0.02).

Unit tests (`crates/big2/src/range.rs`): the proposal is symmetric (a trade and its reverse are
equally likely, also with unequal hand sizes); the walk's long-run frequencies match the exact
list; the real deal has weight; a layout the mover can rule out, or the history rules out, is
refused; a walk repeats from its seed.

Against these, the hint's errors are about ten times larger at every stage, and all "net"
figures above have the benchmark's variance taken off.

## 7. The convention, and its limit

The benchmark EV is **the EV when everyone, the mover included, plays the network's top move
after the valued move, with the hidden hands weighted as the network at temperature 1 would
have played them**. The hint's number comes from a search that looks for better play than that
and deals the hidden cards with the belief network. So part of any gap is a difference of
convention, not an error. Two measurements bound it:

**Another continuation.** The same layouts (seed 1) on the 180 check positions, every seat's
later moves drawn at temperature 1 instead of the top move:

**Sampled play-outs against the main run (the same layouts)**

| Stage | Positions | Moves | RMS difference of a move's EV | Expected from the batch means | RMS difference of a move's diff | Expected | Mean difference (first move) |
|---|---:|---:|---:|---:|---:|---:|---:|
| All | 180 | 1094 | 0.91 | 0.72 | 0.93 | 0.77 | +0.01 ± 0.13 |
| 45-52 cards | 30 | 186 | 0.95 | 0.88 | 1.07 | 0.96 | +0.40 ± 0.32 |
| 37-44 cards | 30 | 276 | 1.00 | 0.84 | 0.94 | 0.89 | +0.06 ± 0.28 |
| 29-36 cards | 30 | 233 | 0.95 | 0.79 | 0.79 | 0.85 | -0.14 ± 0.38 |
| 21-28 cards | 30 | 173 | 0.86 | 0.67 | 0.94 | 0.60 | -0.26 ± 0.33 |
| 13-20 cards | 30 | 119 | 0.65 | 0.19 | 0.73 | 0.17 | -0.09 ± 0.25 |
| 2-12 cards | 30 | 107 | 0.79 | 0.12 | 1.12 | 0.13 | +0.06 ± 0.28 |

| Positions | n | EV error of the first move (RMS, net) | Bias of the first move | EV error, every valued move (RMS, net) | Share, every valued move [95 %] (moves) | Share, listed moves [95 %] (moves) | First move is the benchmark's best | Lost when not | Lost on average | Clearly not the best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Benchmark as designed (top move), these positions | 180 | 6.49 | +0.63 ± 0.95 | 9.09 | -0.27 [-0.62, -0.03] (706) | -0.07 [-0.41, 0.22] (321) | 67 % | 1.85 | 0.62 | 17 % |
| Benchmark with sampled play-outs | 180 | 6.14 | +0.63 ± 0.90 | 8.86 | -0.27 [-0.64, -0.03] (706) | -0.06 [-0.40, 0.22] (321) | 70 % | 1.85 | 0.56 | 17 % |

A move's EV changes by 0.9 points (part of it the extra randomness of sampled play), and the
hint is exactly as far from this benchmark as from the designed one. (These 180 positions
score a little lower than all 1,008: share -0.27 [-0.62, -0.03] against 0.05 [-0.15, 0.21].) A change of who plays how
after the move moves the benchmark by about 1 point; it cannot account for 6.7.

**Exact play, late.** On the 168 positions of the last stage, every layout of the exact list
was also solved with all hands open (each seat playing perfectly for its own score, max^n) and
averaged with the same weights. This credits the mover with seeing the cards later, so it is
not the true hidden-card EV either (decision 0012), but it is as far from "everyone plays the
network's top move" as a convention can be:

| Positions | n | Open-hand exact minus benchmark, first move (mean) | RMS | RMS of the two diffs' difference (moves) | Share of the benchmark's diffs the open-hand diffs reproduce | Hint against open-hand exact: RMS, first move | Hint against open-hand: share, every valued move |
|---|---:|---:|---:|---:|---:|---:|---:|
| All solved | 168 | -0.00 | 0.57 | 1.09 (356) | 0.96 | 1.15 | 0.74 |
| Hint from the exact endgame | 71 | +0.02 | 0.18 | 0.76 (117) | 0.98 | 0.53 | 0.90 |
| Hint from the search | 97 | -0.02 | 0.73 | 1.22 (239) | 0.95 | 1.44 | 0.66 |

The two conventions differ by 0.57 points on the first move and agree on 0.96 of the differences
between moves. Where the hint used its exact endgame it is within 0.53 of the open-hand value
computed with the right weights (its own weights are the belief network's): that 0.5 is what
the belief network costs there.

**Limits.**
- The benchmark is exact only for players who play like the network at temperature 1. Against
  humans or the app's other levels the weights of the layouts are a model, not the truth.
- No exact check of the convention was possible before the last 12 cards; there the statement
  rests on the sampled-play comparison alone.
- The benchmark says nothing about which convention the app should show. It says the number
  shown today is not the EV under either of the two tried, does not repeat the network's own
  estimate, and gets the sign of the difference between two serious candidates right 61 % of
  the time.
- One network (hour 88), one search setting (2,000 simulations, no time budget), default rules.

## 8. Cost and how to reproduce

About 10 thread-hours in all, no GPU: queue job 1391 (the main run and three check runs, 2
threads, 4 h 12 min wall beside the Dou Dizhu jobs) and job 1425 (sampled play, 26 min), plus
about 0.7 thread-hours of pilots and the repeat run. Benchmark time summed over positions: main
run 6.0 thread-hours (3.7 drawing layouts, 2.2 playing out), checks 3.0. The hint itself: 179 s
for 1,008 positions. Peak memory 0.96 GB (the queue's measure for job 1391).

```powershell
cargo test --release -p big2-big2 -p big2-evcheck          # sampler and benchmark tests
python -m pytest -q python/tests/test_range_ev_report.py   # the scoring
cargo build --release -p big2-evcheck
mkdir runs\range_ev; copy target\release\range-ev.exe runs\range_ev\
# the whole run (positions, stated EV, benchmark, check runs, tables.md); resumable
powershell -NoProfile -File <repo>\.claude\job-queue\jobq.ps1 add -Lane cpu -Threads 2 -Label big2-range-ev -Script experiments\range_ev_job.ps1
# the hint asked twice, then the tables again
runs\range_ev\range-ev.exe stated runs\range_ev\positions.jsonl models\big2-belief.pknn runs\range_ev\stated-seed2.jsonl 1000003
python experiments\range_ev_report.py runs\range_ev runs\range_ev\tables.md
```

Program: `crates/big2/src/range.rs` (listing, walk), `crates/evcheck` (`range-ev`: positions,
stated EV, benchmark), `experiments/range_ev_report.py` (scores and tables),
`experiments/range_ev_job.ps1`; data `runs/range_ev/` in the worktree `big2-evcheck`
(git-ignored). The main run was made by the build of commit `ec3ecdf`; the sampled-play run and
the next player's reading by `cf4b693` (same layouts: same seed). No paid API spend.

## 9. Cause (plan Task 75)

**The cause is two things in the search, and together they explain about 90 % of the gap.**

1. **The search values a new position from the next player's side.** After a move, the player
   to move is usually an opponent. The search asks the network for that opponent's view. The
   network then sees the opponent's sampled cards, not the mover's real hand. Reading the value
   from the mover's side instead cuts the first move's error from 6.73 to 4.46 points. It also
   turns the share on serious moves from -0.81 to +0.38.
2. **The search deals the hidden cards with the belief network, and those layouts disagree with
   the play so far.** On the app's own 2,048 candidate layouts, the belief network's weights and
   the history's weights overlap 0.30 (1 = the same). The history leaves about 15 of the 2,048
   with real weight. Dealing from the history posterior alone cuts the error to 5.38.

With both changed, the error is 2.21 points, the share on serious moves 0.57, and the advice
loses 0.40 points a decision instead of 0.51. The benchmark's own error is about 0.5 points a
move, so 2.2 is still four times the benchmark's noise.

**How it was tested.** `crates/evcheck/src/variant.rs` is a copy of the hint's search with
switches. With the app's settings it gives the app's own moves, visits and scores, number for
number, on 937 of 937 searched positions (and in a unit test). Each row below changes one
switch and runs on the same 1,008 positions against the same benchmark. Nothing in
`crates/app-api` or the app changed. "Share" is as in §1: 1 = the shown differences between
moves equal the real ones, 0 = they tell nothing, below 0 = worse than nothing. "Serious moves"
are moves with at least 30 visits (the app's own line). The last column is how much of the
hint's error the change removes: in points of the first move's RMS error, and as a share of
its square (6.73² = 45.3).

| Candidate | What was changed for the test | First move's score, RMS error (net) | Share, every valued move | Share, moves with ≥ 30 visits [95 %] | Share, listed moves | Share, listed moves with ≥ 30 visits | First move is the benchmark's best | Points lost a decision | Error removed (points; share of the squared error) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Today | Nothing: the copy with the app's settings (the hint as shown) | 6.73 | 0.05 | -0.81 [-1.24, -0.48] | 0.36 | -0.43 | 70 % | 0.51 | 0 |
| (a) whose side | The new node's value read from the mover's side: the opponents play the network's top move up to the mover's next turn, then the network values the position from there | 4.46 | 0.53 | 0.38 [0.25, 0.49] | 0.53 | 0.33 | 70 % | 0.46 | 2.27 (56 %) |
| (b) which hidden hands | Layouts drawn from the history posterior (the benchmark's own distribution: listed up to 20,000 layouts, else 512 from a walk) instead of the belief network's | 5.38 | 0.11 | -0.93 [-1.35, -0.59] | 0.38 | -0.53 | 70 % | 0.43 | 1.35 (36 %) |
| (a) and (b) | Both | **2.21** | 0.62 | **0.57** [0.46, 0.67] | 0.58 | 0.54 | 70 % | **0.40** | **4.52 (89 %)** |
| (b), cheaper | The app's own 2,048 candidates weighed by the history instead of the belief network | 5.69 | 0.08 | -1.12 [-1.67, -0.69] | 0.39 | -0.64 | 70 % | 0.46 | 1.04 (29 %) |
| (a) and cheaper (b) | Both of those | 3.50 | 0.55 | 0.26 [0.04, 0.44] | 0.53 | 0.30 | 71 % | 0.43 | 3.23 (73 %) |
| (a) at today's time | (a) at 1,000 simulations (its leaf costs about 1.7 times a simulation) | 4.45 | 0.48 | 0.39 [0.22, 0.52] | 0.49 | 0.35 | 70 % | 0.48 | 2.28 (56 %) |
| (a) and cheaper (b), today's time | The same at 1,000 simulations | 3.40 | 0.51 | 0.30 [0.08, 0.46] | 0.49 | 0.25 | 70 % | 0.45 | 3.33 (75 %) |
| (c) what the number averages | Each move's most-visited line instead of its average over all visits | 8.69 | -0.46 | -2.44 [-3.53, -1.64] | -0.20 | -2.74 | 70 % | 0.51 | -1.96 (worse) |
| (c), with (a) | The most-visited line with the mover's-side leaf | 8.13 | -0.23 | -2.01 [-3.36, -1.09] | -0.18 | -2.46 | 70 % | 0.46 | -1.40 (worse) |
| (c), no search | The network's value of the position after the move, mover's side (the hint's order and visits) | 4.74 | 0.67 | 0.04 [-0.14, 0.24] | 0.67 | 0.04 | 70 % | 0.51 | 1.99 (50 %) |
| (d) few visits | See the visits table below: not a change of the search | – | – | – | – | – | – | – | – |
| (e) units, scaling | Exploration constant 0.25 instead of 2.5 (the search's values are points / 117, so 2.5 lets the prior decide the visits) | 6.68 | 0.16 | -0.46 [-0.77, -0.22] | 0.25 | -0.44 | 65 % | 0.77 | 0.05 (1 %) |
| (e), with (a) | Mover's-side leaf and exploration 0.25 | 4.63 | 0.59 | 0.10 [-0.11, 0.28] | 0.52 | 0.07 | 72 % | 0.43 | 2.10 (53 %) |
| (4) fewer simulations | 1,000 / 500 / 250 simulations, app otherwise | 6.86 / 7.07 / 7.31 | 0.00 / -0.09 / -0.13 | -0.81 / -0.86 / -0.72 | 0.31 / 0.21 / 0.16 | -0.49 / -0.87 / -0.84 | 69 / 70 / 70 % | 0.50 / 0.47 / 0.48 | -0.13 / -0.34 / -0.58 |

(Error and shares are over all 1,008 positions. On the 71 the exact endgame answered, every row
keeps the hint's own numbers: the search does not run there.)

By stage, the first move's error and the share on serious moves:

| Cards left | Today: error | Today: share | (a): error | (a): share | (b): error | (b): share | (a)+(b): error | (a)+(b): share | (a)+cheaper (b): error | (a)+cheaper (b): share | Value head: error | Value head: share |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| All | 6.73 | -0.81 | 4.46 | 0.38 | 5.38 | -0.93 | 2.21 | 0.57 | 3.50 | 0.26 | 4.74 | 0.04 |
| 45-52 | 10.13 | -0.77 | 4.25 | 0.58 | 8.82 | -0.79 | 2.84 | 0.57 | 2.68 | 0.55 | 6.27 | -0.12 |
| 37-44 | 8.64 | -1.82 | 4.85 | 0.26 | 7.83 | -2.50 | 3.13 | 0.42 | 4.73 | -0.11 | 4.51 | 0.32 |
| 29-36 | 6.35 | -1.10 | 4.59 | 0.25 | 4.91 | -1.48 | 2.26 | 0.31 | 4.74 | -0.12 | 5.60 | -0.05 |
| 21-28 | 6.60 | -0.24 | 6.84 | 0.19 | 2.99 | 0.03 | 2.29 | 0.61 | 4.45 | 0.19 | 5.67 | -0.30 |
| 13-20 | 3.06 | 0.09 | 2.95 | 0.03 | 1.07 | 0.39 | 0.95 | 0.75 | 1.23 | 0.70 | 3.03 | 0.06 |
| 2-12 | 1.17 | 0.78 | 1.18 | 0.77 | 0.49 | 0.86 | 0.49 | 0.86 | 0.46 | 0.87 | 1.53 | 0.49 |
| Leading | 5.80 | -1.56 | 3.52 | 0.42 | 4.83 | -1.48 | 1.85 | 0.59 | 2.88 | 0.31 | 4.57 | 0.20 |
| Following | 7.55 | -0.27 | 5.24 | 0.35 | 5.88 | -0.30 | 2.53 | 0.56 | 4.03 | 0.23 | 4.90 | -0.07 |

The two causes act at different stages. The side the value is read from (a) matters most early
(45-52 cards: 10.1 to 4.3). The layouts (b) matter most in the middle (21-28 cards: 6.6 to 3.0),
where the history pins the hidden cards down and the belief network does not follow it. Neither
alone makes the differences between serious moves usable; both together do at every stage (share
0.31 to 0.86). The steady gap of §4 is these two: they do not shrink with more simulations.

**(a) Whose side, and the signs.** `crates/search/src/puct.rs` keeps every value in absolute
seat order (`PvNet::prior_value` maps the network's seats, which are relative to the player to
act, back to seats). Each node adds the value for the player who chose its move. The signs and
seats are right; what is wrong is the viewpoint. The network's estimate of the mover's score
comes from a player who sees other cards than the mover, and that reading has error 9.6 on its
own (§4). Three seats of four are opponents, so most new nodes (not counted) have an opponent
to move and are read that way.

**(b) Which hidden hands.** The app draws 2,048 uniform layouts, weighs them by the belief
network, and tempers the weights so that about 512 count (`BeliefConfig`, `min_ess` 0.25).
Against the history posterior (the network's own play at temperature 1, the benchmark's
weights), on those same 2,048 candidates:

| Cards left | Positions | App's weights: effective layouts of 2,048 | History: effective layouts of the same 2,048 | Overlap of the two (1 = same) | History's weight on the layouts that carry the app's top half | Tempering (1 = belief as is) |
|---|---:|---:|---:|---:|---:|---:|
| All | 866 | 512 | 15 | 0.30 | 0.50 | 0.73 |
| 45-52 | 97 | 543 | 150 | 0.56 | 0.41 | 1.00 |
| 37-44 | 168 | 512 | 23 | 0.37 | 0.47 | 0.77 |
| 29-36 | 168 | 512 | 7 | 0.25 | 0.60 | 0.64 |
| 21-28 | 168 | 512 | 8 | 0.23 | 0.58 | 0.65 |
| 13-20 | 168 | 512 | 9 | 0.26 | 0.56 | 0.69 |
| 2-12 | 97 | 512 | 38 | 0.33 | 0.43 | 0.91 |

(Medians over the positions with a history.) The app spreads its draws over about 512 layouts;
the play so far leaves about 15 of them with real weight. Given layouts from the benchmark's
own distribution (row (b) of the first table), the first move's error falls by 1.35 points; with
the mover's-side leaf as well, by 4.5.

**(c) What the shown number averages.** A move's score is the mean over every simulation under
it, so visits spent on bad replies count. The value of the most-visited line (from the move,
step to the most visited child while it has 30 or more visits, take that node's mean) is
further from the benchmark, not closer: 8.69 against 6.73. The average is not the problem. The
network's own value after the move, with no search, is closer than today's hint (4.74), but its
differences between serious moves tell nothing (share 0.04).

**(d) Few-visit moves.** Every move the hint gives a number, by its visits:

| Visits | Moves | Score error (RMS, net) | Mean of shown minus benchmark | Diff error (RMS) | Share of the real diffs (moves not first) |
|---|---:|---:|---:|---:|---:|
| 0 (shows 0.00) | 139 | 18.03 | +5.30 | 16.40 | 0.57 |
| 1-29 | 2003 | 12.14 | +1.22 | 10.66 | -0.04 |
| 30-199 | 1140 | 9.40 | +2.92 | 6.07 | -0.80 |
| 200 and more | 1795 | 6.75 | +0.45 | 3.79 | -0.86 |

The error falls as visits grow: 18 points with none, 12 with 1-29, 9.4 with 30-199, 6.8 with
200 or more. An unvisited move shows 0.00 while its benchmark EV is 5.3 points lower on average:
the search left it alone because it is usually bad, and the 0.00 hides that. These moves add to
the error of the list as shown, but not to the first move's error, which always has the most
visits. So few visits are a cause of the bad lower lines, not of the 6.73.

**(e) Units, scaling, clipping and 包.** The shown score is in points, as the benchmark: the
search adds the raw scores (`Sums::add_value`), and only the exploration term uses points / 117
(the largest possible score). No value is clipped: the largest shown score is 90.7.

| Measure | Value |
|---|---:|
| Slope of the first move's shown score on its benchmark EV (1 = same units) | 0.74 |
| Their correlation | 0.92 |
| Slope of a shown diff on the benchmark diff, moves with ≥ 30 visits (through 0) | 0.16 |
| Their correlation | 0.13 |
| Largest shown score, in points (the scale is 117: no clipping is reached) | 90.7 |
| First move's score error, 包 in no play-out of the first move (334 positions) | 4.93 |
| First move's score error, 包 in under 10 % (649 positions) | 7.54 |
| First move's score error, 包 in 10 % or more (25 positions) | 5.07 |

The first move's level follows the benchmark in the right units (slope 0.74, correlation 0.92);
the differences between serious moves do not (slope 0.16, correlation 0.13). Making the values
count more against the prior in the visits (exploration 0.25) changes the error by 0.05 points.
Where 包 ends 10 % or more of the first move's play-outs the error is 5.07, no worse than the
rest; the middle group is mostly early positions, where every error is larger. Units are not a
cause.

## 10. The listed order, the 0.00, the 800 ms budget and the phone's build (Task 75)

**Why the list is by visits.** `puct.rs` sorts the root moves by visits, ties by mean score
("robust child": the most tried move is the pick). `Api::hint` (`crates/app-api/src/api.rs`)
lists the first three of that order. So the first move is the search's pick, and the two after
it are the next most tried, not the next best scored. That keeps the pick sound (§2: taking the
highest shown score instead would lose 1.22 points a decision, not 0.51).

**Why an unvisited move shows 0.00.** A move's numbers come from `MoveStats::from_sums`, which
divides the sums by `max(visits, 1)`. With no visit both sums are 0, so the mean is 0.00, the
win rate 0 % and the error range 0. Nothing marks it as "not valued". Its `loss` is
`max(0, first move's score - 0)`, also from nothing.

**What the app does with them** (hk-games `app/src/screens/table/big2/Big2TableView.tsx` lines
160-185, read only): it shows the three moves in the engine's order, each with "win x %" and
"score y" to one decimal. It does not show visits. Only when the time limit stopped the search
before its pick was clear (`quality.graded` false) does it hide the numbers. So a player can see
"score 0.0, win 0 %" for a move the search never tried, and a lower line with a higher score
than the first.

**The hint at the app's 800 ms budget.** The app asks with `budget_ms = 800` and runs the
engine in a Web Worker. The WebAssembly the app loads, run in Node on this PC on 40 of the
positions: simulations done in 800 ms min 32, median 432, max 2,000; 5 of 40 reached 2,000 and
35 said `stopped`. (A phone is likely slower than this PC; not measured.) A stopped search ends
early, so it is like a search with fewer simulations; on all 1,008 positions:

| Simulations | First move's score, RMS error | Share, moves with ≥ 30 visits | First move is the benchmark's best | Points lost a decision |
|---:|---:|---:|---:|---:|
| 2,000 (the check) | 6.73 | -0.81 | 70 % | 0.51 |
| 1,000 | 6.86 | -0.81 | 69 % | 0.50 |
| 500 | 7.07 | -0.86 | 70 % | 0.47 |
| 250 | 7.31 | -0.72 | 70 % | 0.48 |

At the budget the shown score is a little worse (about 0.3 to 0.6 points), the advice the same.
(The cut also stops the belief setup when it runs out of time; that is not modelled here.)

**Is the phone's WebAssembly built from this source?** Yes, by behaviour. The app loads
`hk-games/app/src/engine/wasm/big2/big2_app_api_bg.wasm` (1,721,758 bytes, sha256
`6bdac546…ebba3`, the hash in `app/engine-files.lock.json`). hk-games builds it with wasm-pack
from its submodule `games/big2`, pinned at `ddc8a6e` (Task 73, 8 Dec); since then this repo's
hint path changed only in comments (`git diff ddc8a6e HEAD -- crates`). With the belief network
loaded (byte for byte `models/big2-belief.pknn`), its hint on the first 40 positions equals the
native build's (`stated.jsonl`) on 40 of 40: the same moves in the same order, scores and
visits. The build commit itself is not recorded anywhere; `ddc8a6e` is inferred from the dates.

## 11. Recommended fix (for Task 76)

**Read every new node's value from the mover's side, and deal the hidden cards by the play
history.** On the same 1,008 positions, a test build of both reaches:

| | Today | Recommended: (a) and (b) | Phone-sized: (a) and the history-weighed candidates | The same at 1,000 simulations (today's search time, plus the weighing) |
|---|---:|---:|---:|---:|
| First move's score error (RMS) | 6.73 | 2.21 | 3.50 | 3.40 |
| Share, serious moves | -0.81 | 0.57 | 0.26 | 0.30 [0.08, 0.46] |
| Share, listed serious moves | -0.43 | 0.54 | 0.30 | 0.25 |
| First move is the benchmark's best | 70 % | 70 % | 71 % | 70 % |
| Points lost a decision | 0.51 | 0.40 | 0.43 | 0.45 |

Cost on this PC, one thread (60 positions): today's search 0.31 s; with the mover's-side leaf
0.54 s (1.7 times); weighing the 2,048 candidates by the history 2.1 s more a decision. The
WebAssembly took about 7 s for a full search in Node here, about 20 times native, so the
history weighing as built here would take far more than the 800 ms budget on a phone. The walk
of the full fix (b) is slower again (seconds a position natively). So:

1. **(a) is cheap and safe:** at 1,000 simulations it costs today's time, and its error is
   4.45 with share 0.39 [0.22, 0.52] on serious moves. Recommended first.
2. **(b) needs a cheaper history weighing** to fit the phone: weigh fewer candidates, keep the
   weights from one decision to the next (`HistoryWeights` already updates incrementally as
   play goes on), or weigh while the opponents play (`HistoryWeights::prepare`). Task 76 should
   measure which fits 800 ms.
3. Show no score for a move with fewer than 30 visits (they are 12 to 18 points off), and none
   for an unvisited move.

Even with both, the error (2.2) is four times the benchmark's own and the share 0.57, below
Task 76's proposed gate (0.70). What is left is likely the network's own value error from the
mover's side (the value head alone: 4.74).

**Reproduce.**

```powershell
cargo build --release -p big2-evcheck --bin range-ev       # not just cargo test (docs/known-issues.md)
copy target\release\range-ev.exe <Dir>\cause\range-ev-cause.exe
# 4 queue jobs of 2 threads, Part 0..3 (-Only 'hist,hist_mover' -Name extra for a second pass)
jobq.ps1 add -Lane cpu -Threads 2 -Script experiments\range_ev_cause_job.ps1 -ScriptArgs "-Dir '<Dir>' -Part 0 -Parts 4"
python experiments\range_ev_cause.py <Dir> <Dir>\cause\tables.md
cargo test --release -p big2-evcheck; python -m pytest -q python/tests/test_range_ev_cause.py
```

Cost: queue jobs 1426-1429 (main pass, 1.5 thread-hours), 1434-1437 (history-weighed
candidates), 1438-1441 (1,000 simulations), about 3 thread-hours in all, no GPU; the WebAssembly
check about 10 minutes. No paid API spend.

## 12. Fix (plan Task 76)

**Built: the value of each new search position is now read from the mover's side.** This is
§11's cheap half (a). After a move, the other seats play the network's top move until the mover
is to move again; the network values that position from the mover's side
(`crates/search/src/puct.rs`, `LeafView::Observer`; `solver::judge` turns it on, so hint, review
and grade all use it). The bots and training keep the old reading (the default). The engine's
search gives the test copy's numbers exactly (`variant.rs`,
`tests::the_copy_reproduces_judge` with the mover's-side leaf). The search stays at 2,000
simulations (the owner's choice for hint, review and grade, decisions 0009 and 0010).

**The owner's answer (2026-12-10): "let's wait for the full fix".** hk-games pins nothing until
the hidden cards are also dealt to agree with the play so far, within the phone's 800 ms, and
few-try moves hide their score. Then one pin.

**Built: few-try moves no longer show a score.** `Api::hint` lists a move below the first only
when the search tried it at least 30 times (`EVALUATED_VISITS`), so an unvisited move no longer
shows 0.00. The exact endgame's moves stay listed at any count: their scores are exact. The hint
may now list one or two moves instead of three; hk-games' interface already says "up to 3
moves", so the call's shape is unchanged.

**Being measured: dealing the hidden cards by the play history at phone cost.** §11's weighing
of all 2,048 candidates takes far more than 800 ms on a phone. Two cheaper ways, on both
position sets (`range-ev cause`, variants `mover_pow*` and `mover_sir*`; report
`experiments/range_ev_layouts_report.py`):

1. The belief network's weights untempered or sharpened (power 1, 2, 4). Today they are
   flattened until a quarter of the 2,048 candidates count; the history leaves about 15. No
   extra cost on the phone.
2. 16, 64 or 256 layouts drawn by the belief weights, each weighed by the history and divided
   by its chance of being drawn. The phone weighs only those. On 4 trial positions that cost
   82, 342 and 1,202 network calls (median); a call takes about 0.7 ms in Node WebAssembly, so
   64 layouts cost about 0.25 s of the 800 ms (estimated).

Queue jobs 1470 (the 1,008 positions) and 1471 (the 504 fresh ones) run them. The way that
meets the gate at the least phone cost goes into `solver::judge`; if neither does, the numbers
go to the owner.

**Result on the 1,008 positions (job 1470): neither way meets the gate, and neither beats the
build.** With few-try moves hidden (`experiments/range_ev_layouts_report.py runs\range_ev_fix`):

| Layouts | Error (RMS) | Share, moves with ≥ 30 visits [95 %] | Share, listed moves | Lowest share, 21-52 card bands | First move is best | Points lost | Bias of the first move | Phone's network calls (median / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before Task 76 | 6.73 | -0.81 [-1.24, -0.48] | -0.43 | -1.82 | 70 % | 0.51 | +0.11 ± 0.42 | 0 |
| as built (weights tempered) | 4.46 | 0.38 [0.25, 0.49] | 0.33 | 0.19 | 70 % | 0.46 | +0.55 ± 0.28 | 0 |
| weights, power 1 | 4.47 | 0.35 [0.20, 0.47] | 0.32 | 0.06 | 70 % | 0.44 | +0.59 ± 0.28 | 0 |
| weights, power 2 | 5.01 | 0.07 [-0.18, 0.27] | 0.11 | -0.41 | 70 % | 0.46 | +0.74 ± 0.31 | 0 |
| weights, power 4 | 6.46 | -0.49 [-0.97, -0.13] | -0.51 | -1.01 | 70 % | 0.44 | +0.89 ± 0.40 | 0 |
| 16 layouts by the history | 5.73 | -0.55 [-1.04, -0.18] | -0.56 | -1.94 | 70 % | 0.45 | +0.69 ± 0.35 | 147 / 298 |
| 64 layouts by the history | 4.94 | -0.05 [-0.35, 0.18] | -0.03 | -1.11 | 71 % | 0.38 | +0.52 ± 0.30 | 492 / 1037 |
| 256 layouts by the history | 4.18 | -0.09 [-0.46, 0.21] | -0.06 | -1.19 | 70 % | 0.45 | +0.57 ± 0.26 | 1414 / 3344 |

Sharpening the belief weights makes every share worse. Drawing layouts by the history lowers
the error only at 256 layouts, beyond the phone's budget, and it breaks the share. The build
as it stands (value-side half plus score hiding) stays the best phone-sized option. The choice
between shipping the build and funding a bigger fix (belief retraining or more layouts) went to
the owner.

**Result on the 504 fresh positions (job 1471): the same verdict.** No phone-sized variant meets
the gate (`experiments/range_ev_layouts_report.py runs\range_ev_fresh`):

| Layouts | Error (RMS) | Share, moves with ≥ 30 visits [95 %] | Share, listed moves | Lowest share, 21-52 card bands | First move is best | Points lost | Bias of the first move | Phone's network calls (median / p95) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| before Task 76 | 7.21 | -0.64 [-1.06, -0.33] | -0.50 | -3.52 | 65 % | 0.59 | -0.78 ± 0.63 | 0 |
| as built (weights tempered) | 4.70 | 0.16 [-0.12, 0.35] | 0.13 | -0.26 | 65 % | 0.54 | +0.21 ± 0.41 | 0 |
| weights, power 1 | 4.51 | 0.13 [-0.13, 0.34] | 0.15 | -0.17 | 65 % | 0.58 | +0.28 ± 0.40 | 0 |
| weights, power 2 | 5.12 | -0.02 [-0.30, 0.20] | -0.05 | -0.54 | 65 % | 0.59 | +0.50 ± 0.45 | 0 |
| weights, power 4 | 6.61 | -0.32 [-0.96, 0.08] | -0.41 | -2.59 | 65 % | 0.55 | +0.65 ± 0.58 | 0 |
| 16 layouts by the history | 6.21 | -1.00 [-1.66, -0.44] | -1.15 | -2.22 | 66 % | 0.57 | +0.47 ± 0.54 | 148 / 300 |
| 64 layouts by the history | 4.50 | -0.14 [-0.50, 0.18] | -0.06 | -1.79 | 66 % | 0.54 | +0.26 ± 0.39 | 488 / 1035 |
| 256 layouts by the history | 4.02 | 0.24 [-0.14, 0.50] | 0.18 | -0.92 | 66 % | 0.50 | +0.18 ± 0.35 | 1316 / 3351 |

On the fresh set 256 layouts give the best share (0.24) and error (4.02), but the interval
still spans 0, the lowest band stays negative, and the phone cannot afford them. Every share
interval includes the build's 0.16; no variant is clearly better.

**The owner's answer (2026-12-10 ~20:20): "let's fund a bigger fix then".** The bigger fix
(belief network retrained, or many more layouts; GPU allowed, not phone-sized at first) is a
new plan task, aimed at the shares 0.70 / 0.60, the bias, and a first move better than 70 %.

**The gate on the same 1,008 positions** (built by `range-ev stated` with the fixed engine;
`experiments/range_ev_fix_report.py`). "Serious" moves have at least 30 visits; the targets are
the checker's proposal, not the owner's pass mark:

| Measure | Before | After [95 %] | Value head alone | Target | Met |
|---|---:|---:|---:|---|---|
| First move's score error, RMS (net of the benchmark's own) | 6.73 | **4.46** | 4.71 | at most 4.7 | yes |
| Share, every serious move | -0.81 | **0.38** [0.25, 0.49] | 0.78 | at least 0.70 | no |
| Share, the hint's listed serious moves | -0.43 | **0.33** [0.22, 0.42] | – | at least 0.60 | no |
| Share in each 21-52 card band (lowest band) | -1.82 | **0.19** (21-28) | – | at least 0.40 | no |
| Listed moves (not first) shown from fewer than 30 visits | 565 | 594 | – | 0 | no: waits on the owner |
| First move is the benchmark's best | 70 % | **70 %** | – | at least 69 % | yes |
| Points lost a decision | 0.51 | **0.46** | – | at most 0.55 | yes |
| Bias of the first move's score | +0.11 ± 0.42 | +0.55 ± 0.28 | – | within ±0.5 | no (just) |
| Hint time on the PC (no budget) | – | about 1.75 times | – | dropped by the owner's choice of 2,000 | – |

By stage:

| Cards left | n | Before: error | After: error | Before: share | After: share [95 %] |
|---|---:|---:|---:|---:|---:|
| 45-52 | 168 | 10.13 | 4.25 | -0.77 | 0.58 [0.09, 0.75] |
| 37-44 | 168 | 8.64 | 4.85 | -1.82 | 0.26 [-0.03, 0.41] |
| 29-36 | 168 | 6.35 | 4.59 | -1.10 | 0.25 [-0.09, 0.44] |
| 21-28 | 168 | 6.60 | 6.84 | -0.24 | 0.19 [-0.04, 0.38] |
| 13-20 | 168 | 3.06 | 2.95 | 0.09 | 0.03 [-0.19, 0.29] |
| 2-12 | 168 | 1.17 | 1.18 | 0.78 | 0.77 [0.62, 0.86] |

These equal §9's row (a) to the last digit, as they should: the engine now runs that variant.
The fix removes the misleading sign (every band's share is now 0 or above) and halves the error
early in the deal. It does not reach the proposed shares: the middle of the deal (21-36 cards)
needs the hidden cards dealt by the history as well (§9: both together give share 0.57).

The example of §1 (deal `g202612100001169`, answer K♥): today the hint shows pass -1.50, 2♦
+4.19, 2♠ +4.45; after the fix pass +5.78, 2♦ +4.22, 2♠ +4.94. The benchmark: +7.35, +5.73,
+5.61. Passing now shows as the best, as it is.

**Time.** On the PC, both builds alternating three times on the same 60 positions: the median
hint went from 0.24 s to 0.42 s (sum 14.5 s to 25.3 s, about 1.75 times). In Node WebAssembly
(the phone stand-in) at the app's 800 ms budget, the two builds taking turns on 40 positions:
simulations done median 1,192 before and 776 after (min 320 and 112; 11 and 6 of 40 reached
2,000). The phone's time a hint stays 800 ms; its search does about a third fewer simulations.
(§10's 432 was measured under other load on the PC; only side-by-side numbers compare.)

**Grades and puzzles.** Not re-measured: the orchestrator ruled them out with the 2,000
simulations kept. Review and grade use the same search, so their scores move with the hint's;
the pick, which drives the grade's word, is the benchmark's best as often as before (70 %).

**Fresh positions** (504 decisions from a new seed, 42 a cell, never used to tune anything):
queue job 1450 (`experiments/range_ev_fix_job.ps1`) built the positions, today's and the fixed
hint, the benchmark and the gate table (`runs/range_ev_fresh/gate.md`). All 504 scored:

| Measure | Before | After [95 %] | Value head alone | Target | Met |
|---|---:|---:|---:|---|---|
| First move's score error, RMS (net of the benchmark's own) | 7.21 | **4.70** | 4.88 | at most 4.7 | yes (just) |
| Share, every serious move | -0.64 | **0.16** [-0.12, 0.35] | 0.82 | at least 0.70 | no |
| Share, the hint's listed serious moves | -0.50 | **0.13** [-0.19, 0.36] | – | at least 0.60 | no |
| Listed moves (not first) shown from fewer than 30 visits | 298 | 314 | – | 0 | no (now hidden, see above) |
| First move is the benchmark's best | 65 % | **65 %** | – | at least 69 % | no |
| Points lost a decision | 0.59 | **0.54** | – | at most 0.55 | yes |
| Bias of the first move's score | -0.78 ± 0.63 | +0.21 ± 0.41 | – | within ±0.5 | yes |

| Cards left | n | Before: error | After: error | Before: share | After: share [95 %] |
|---|---:|---:|---:|---:|---:|
| 45-52 | 84 | 10.61 | 3.57 | -0.76 | -0.07 [-1.02, 0.64] |
| 37-44 | 84 | 8.27 | 3.66 | -3.52 | -0.08 [-0.75, 0.31] |
| 29-36 | 84 | 9.46 | 8.72 | -0.70 | -0.26 [-1.45, 0.27] |
| 21-28 | 84 | 5.72 | 4.75 | -0.14 | 0.26 [0.03, 0.39] |
| 13-20 | 84 | 2.82 | 2.55 | 0.22 | 0.39 [0.15, 0.59] |
| 2-12 | 84 | 1.04 | 1.06 | 0.83 | 0.83 [0.63, 0.91] |

The fresh set confirms the error cut (7.21 to 4.70) but gives a weaker share than the tuning set
(0.16 against 0.38). The first move is the best as often as before (65 %); 69 % was the tuning
set's level, not reached here before the fix either.

**Reproduce.**

```powershell
cargo build --release -p big2-evcheck --bin range-ev
# the fixed hint on the 1,008 positions (positions and benchmark from §8's run)
range-ev.exe stated runs\range_ev_fix\positions.jsonl models\big2-belief.pknn runs\range_ev_fix\stated.jsonl
python experiments\range_ev_fix_report.py runs\range_ev_fix runs\range_ev_fix\gate.md
# the phone stand-in, two nodejs builds of crates/app-api (wasm-pack --target nodejs)
node experiments\hint_budget_wasm.mjs runs\range_ev_fix\positions.jsonl models\big2-belief.pknn 40 800 <pkg-before> <pkg-fix>
```

Cost: about 2 thread-hours of CPU on the PC, no GPU, plus queue job 1450. No paid API spend.

## 13. Bigger fix (plan Task 77)

**Stage 1, the ceiling: even perfect hidden cards miss the gate.** Here the hint searches over
the benchmark's own layouts (the history posterior: every layout listed up to 20,000, else 512
from a walk), with the mover's-side leaf and 2,000 simulations. No better belief network can deal
closer to the play so far than this. With few-try moves hidden
(`experiments/range_ev_layouts_report.py --ceiling runs\range_ev_fix runs\range_ev_fresh`):

| Set | Layouts | Error (RMS) | Share, moves with ≥ 30 visits [95 %] | Share, listed moves | Lowest share, 21-52 card bands | First move is best | Points lost | Bias of the first move |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tuning (1,008) | as built (belief weights) | 4.46 | 0.38 [0.25, 0.49] | 0.33 | 0.19 | 70 % | 0.46 | +0.55 ± 0.28 |
| tuning | 256 drawn, weighed by the history | 4.18 | -0.09 [-0.46, 0.21] | -0.06 | -1.19 | 70 % | 0.45 | +0.57 ± 0.26 |
| tuning | all 2,048 candidates weighed by the history | 3.50 | 0.26 [0.04, 0.44] | 0.30 | -0.12 | 71 % | 0.43 | +0.52 ± 0.22 |
| tuning | **the benchmark's own** | **2.21** | **0.57** [0.46, 0.67] | 0.54 | 0.31 | 70 % | 0.40 | +0.29 ± 0.14 |
| tuning | the benchmark's own, 8,000 simulations | 2.16 | 0.68 [0.56, 0.77] | 0.69 | 0.41 | 71 % | 0.36 | +0.33 ± 0.13 |
| tuning | the benchmark's own, walk keeping 2,048 | 2.33 | 0.54 [0.41, 0.63] | 0.51 | 0.09 | 70 % | 0.42 | +0.35 ± 0.15 |
| tuning | the benchmark's own, walk keeping 2,048, 8,000 simulations | 2.28 | 0.65 [0.52, 0.75] | 0.64 | 0.31 | 71 % | 0.34 | +0.36 ± 0.14 |
| fresh (504) | as built (belief weights) | 4.70 | 0.16 [-0.12, 0.35] | 0.13 | -0.26 | 65 % | 0.54 | +0.21 ± 0.41 |
| fresh | 256 drawn, weighed by the history | 4.02 | 0.24 [-0.14, 0.50] | 0.18 | -0.92 | 66 % | 0.50 | +0.18 ± 0.35 |
| fresh | all 2,048 candidates weighed by the history | 3.20 | 0.23 [-0.07, 0.45] | 0.25 | -0.59 | 65 % | 0.51 | +0.39 ± 0.28 |
| fresh | **the benchmark's own** | **2.32** | **0.50** [0.23, 0.64] | 0.49 | -0.05 | 66 % | 0.48 | +0.16 ± 0.21 |
| fresh | the benchmark's own, 8,000 simulations | 2.45 | 0.52 [0.35, 0.64] | 0.48 | 0.32 | 67 % | 0.44 | +0.29 ± 0.22 |
| fresh | the benchmark's own, walk keeping 2,048 | 2.57 | 0.46 [0.16, 0.61] | 0.45 | -0.27 | 67 % | 0.48 | +0.21 ± 0.23 |
| fresh | the benchmark's own, walk keeping 2,048, 8,000 simulations | 2.50 | 0.53 [0.36, 0.65] | 0.51 | 0.25 | 68 % | 0.41 | +0.31 ± 0.22 |

Against the gate (share 0.70, listed 0.60, lowest band 0.40, first move best 69 % and the owner's
aim above 70 %), the perfect layouts meet the error and the bias but not the shares, and the
first move is the best no more often than today (70 % / 66 %). So retraining the belief network
alone cannot pass; what is left is the value network's own error (stage 3 of the task).

**8,000 simulations with the perfect layouts** (jobs 1503-1511): four times the search lifts the
tuning set's share to 0.68 (listed 0.69, lowest band 0.41), just under the gate, but not the
fresh set's (0.52). The first move is the best in 71 % / 67 %, one point above 2,000
simulations. The error does not shrink (2.16 / 2.45), as §4 found. So the value network's own
error still caps the first move near 70 %, with perfect hidden cards and four times the search.

**A walk keeping 2,048 layouts** (variants `range_mover_k2048`, `range_mover_sims8000_k2048`,
jobs 1513-1518): four times the layouts give nothing. Every measure is within its interval of
the 512-layout rows (share 0.54 / 0.46 at 2,000 simulations, 0.65 / 0.53 at 8,000), and the
first move is the best in 70-71 % / 67-68 %. So more layouts are not the lever either; stage 1
ends with the value network as the limit.

**One hand** (`g202612100000797`, tuning set). Seat 1 holds all 13 cards
(3♥ 5♦ 6♣ 7♣ 8♠ T♦ T♥ J♣ K♦ K♠ A♠ 2♣ 2♥) and must beat T♠; the others hold 7, 8 and 8.
The benchmark, in points: A♠ -9.39, 2♣ -9.50, 2♥ -9.86, J♣ -12.18, pass -16.52. The hint
lists (shown score, visits):

| Layouts | First | Second | Third |
|---|---|---|---|
| as built | J♣ -9.98 (903) | 2♣ -9.53 (394) | A♠ -9.13 (289) |
| the benchmark's own, 2,000 simulations | J♣ -10.24 (886) | 2♣ -9.13 (418) | 2♥ -9.55 (302) |
| the benchmark's own, 8,000 simulations | J♣ -9.41 (3,600) | 2♣ -8.98 (1,648) | A♠ -8.85 (1,187) |

With perfect hidden cards and four times the search the hint still picks J♣, which loses
2.8 points, and its shown order is the reverse of the benchmark's. Its shown score for J♣ is
2.8 points too high; likely (inferred, not measured on this hand alone) the value network rates
the positions after J♣ too well, so the search keeps visiting it.

The `$only` bug: jobs 1505-1511 were meant to run the 2,048-layout walk but did not: `range_ev_cause_job.ps1` built its flags in `$only`, which PowerShell treats as the
`[string]` parameter `$Only` (names ignore case), so the flags reached `range-ev` as one string
split into letters. Every pass since Task 75 therefore ran all variants with the default
flags; the numbers stay right (same settings, same seeds), only slower: the repeated pass
matches the first one in all 1,874 of 1,874 rows compared (checked). Jobs 1505-1511 repeated
the 512-layout pass with 8,000 simulations, which is where the rows above come from. Fixed
2026-12-10 (the flags are now in `$flags`); one real position run gave the tagged variants
with 2,048 layouts. The orchestrator (2026-12-10): these numbers go to the owner before any
training run.

```powershell
cargo build --release -p big2-evcheck --bin range-ev
copy target\release\range-ev.exe <Dir>\cause\range-ev-extra-ceil.exe   # and range-ev-extra-ceilk.exe
jobq.ps1 add -Lane cpu -Threads 2 -Script experiments\range_ev_cause_job.ps1 -ScriptArgs "-Dir '<Dir>' -Part 0 -Parts 2 -Only 'range_mover_sims8000' -Name extra-ceil -NoCheck"
jobq.ps1 add -Lane cpu -Threads 2 -Script experiments\range_ev_cause_job.ps1 -ScriptArgs "-Dir '<Dir>' -Part 0 -Parts 4 -Only 'range_mover,range_mover_sims8000' -Name extra-ceilk -Kept 2048 -Tag '_k2048' -NoCheck"
python experiments\range_ev_layouts_report.py --ceiling runs\range_ev_fix runs\range_ev_fresh
```

Cost so far: none beyond the earlier jobs (the 2,000-simulation rows reuse jobs 1470 and 1471);
jobs 1503-1511 about 9 CPU thread-hours, jobs 1513-1518 about 4 (from the queue's start and
end times, 2 threads each). No GPU, no paid API spend.

**Stage 3, the value network fine-tuned on range-EV labels (measured: no gain).** The
orchestrator's default from the owner's "fund a bigger fix" (2026-12-10 ~22:10): retrain the
position judge first. What was built:

1. **Labels** (`range-ev labels`, `big2_evcheck::range_labels`). Fresh deals of a new seed (77,
   never the check's), one decision a deal in the check's twelve cells, taken in turn. At each,
   32 layouts of the hidden cards from the history walk, started at the real deal (an exact
   draw, so every kept layout is one too), 8 steps apart. Every legal move, or the 8 with the
   highest prior, is played out in each layout with the network's top move in all seats: the
   benchmark's convention at a small size. A label is, per seat, how many layouts ended with
   that seat holding 0 to 13 cards (the value head's own form), plus the mover's mean score.
   Cost measured: 0.33 thread-seconds a position (21 positions from 48 deals in 3.4 s on 2
   threads).
2. **Fine-tune** (`python -m big2.rl.rangefit`). It starts from `runs/selfplay_bao2/hour_88.pt`,
   the checkpoint of the app's network (its export matches `models/big2-selfplay.pknn` in all
   but 11 of 1,173,982 bytes, a few rounded biases). Loss: the cross-entropy of each labelled
   move's cards-left distributions against the label's shares, plus a pull on every move's
   prior toward the start (KL, weight 1), so the bots' play and the search's prior stay put.
   No dropout, learning rate 3e-5, 6 passes; 10 % of positions held out, the best pass kept by
   their loss. Self-play had trained these heads on one real outcome of the move played, under
   sampled play, at weight 0.1 beside the policy; the labels here give every top move its own
   averaged outcome.
3. **Measure.** `range-ev cause --net <file>`: the search runs the fine-tuned network, while
   the layouts and the history weights stay the app's network (the model of how the others
   played). Variants `mover` (the build's layouts) and `range_mover` (the benchmark's own) on
   both sets, tag `_rf1`; `experiments/range_ev_layouts_report.py --rangefit`.

```powershell
cargo build --release -p big2-evcheck --bin range-ev
copy target\release\range-ev.exe runs\rangefit\range-ev-labels.exe
jobq.ps1 add -Lane cpu -Threads 8 -Script experiments\rangefit_job.ps1 -ScriptArgs "-Step labels"
jobq.ps1 add -Lane gpu -After <labels job> -Script experiments\rangefit_job.ps1 -ScriptArgs "-Step fit"
copy target\release\range-ev.exe <Dir>\cause\range-ev-extra-rf1.exe   # both sets
jobq.ps1 add -Lane cpu -Threads 2 -After <fit job> -Script experiments\range_ev_cause_job.ps1 -ScriptArgs "-Dir '<Dir>' -Part 0 -Parts 4 -Only 'mover,range_mover' -Name extra-rf1 -Tag '_rf1' -NoCheck -Net 'runs\rangefit\fit1\best.pknn'"
python experiments\range_ev_layouts_report.py --rangefit runs\range_ev_fix runs\range_ev_fresh
```

**Stage 3 results** (jobs 1521 labels, 1522 fit, 1523-1528 measure; 2026-12-11/12). The labels
job gave 49,995 positions from 140,000 deals (45,012 to train, 4,983 held out) in 15 minutes on
8 threads (about 2 thread-hours). The fit ran 6 passes in 24 s on the GPU. On the held-out
labels it moved little: cards-left cross-entropy 1.808 to 1.801, error of the mover's score
8.13 to 7.91, share 0.58 to 0.59 (`runs/rangefit/fit1/log.jsonl`); the pull kept the prior
within KL 0.003. With few-try moves hidden (`--rangefit`):

| Set | Layouts, network | Error (RMS) | Share, moves with ≥ 30 visits [95 %] | Share, listed moves | Lowest share, 21-52 card bands | First move is best | Points lost | Bias of the first move |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tuning (1,008) | as built, the app's network | 4.46 | 0.38 [0.25, 0.49] | 0.33 | 0.19 | 70 % | 0.46 | +0.55 ± 0.28 |
| tuning | as built, fine-tuned | 4.42 | 0.35 [0.21, 0.47] | 0.32 | 0.15 | 70 % | 0.43 | +0.56 ± 0.27 |
| tuning | the benchmark's own, the app's network | 2.21 | 0.57 [0.46, 0.67] | 0.54 | 0.31 | 70 % | 0.40 | +0.29 ± 0.14 |
| tuning | the benchmark's own, fine-tuned | 2.21 | 0.47 [0.30, 0.61] | 0.42 | 0.26 | 70 % | 0.40 | +0.35 ± 0.14 |
| fresh (504) | as built, the app's network | 4.70 | 0.16 [-0.12, 0.35] | 0.13 | -0.26 | 65 % | 0.54 | +0.21 ± 0.41 |
| fresh | as built, fine-tuned | 4.46 | 0.15 [-0.10, 0.35] | 0.21 | -0.26 | 65 % | 0.57 | +0.24 ± 0.39 |
| fresh | the benchmark's own, the app's network | 2.32 | 0.50 [0.23, 0.64] | 0.49 | -0.05 | 66 % | 0.48 | +0.16 ± 0.21 |
| fresh | the benchmark's own, fine-tuned | 2.19 | 0.46 [0.17, 0.62] | 0.49 | -0.17 | 66 % | 0.48 | +0.22 ± 0.19 |

The fine-tuned network changes nothing that counts: every share is within its interval of the
app's network, the first move is the best exactly as often (70 % / 65-66 %), and with perfect
layouts the tuning share even drops (0.57 to 0.47, intervals overlap). This fit misses the gate
on both sets. Likely (inferred) it was too gentle to move the value heads: a learning rate of
3e-5 for 6 passes moved the held-out labels' share by 0.01, and each label is itself a
32-layout, top-move play-out with its own noise. Cost: about 2 CPU thread-hours and under a
minute of GPU; no paid API.

**A stronger fit** (the orchestrator, 2026-12-12: one more fit before the owner decides). The
same labels, learning rate 3e-4 (ten times), 30 passes, the pass with the lowest held-out loss
kept; it runs on the CPU (`-Device cpu`) so it starts beside the GPU queue. Job 1564 fits
(`runs/rangefit/fit2`), jobs 1565-1570 measure it on both sets (variants `mover_rf2`,
`range_mover_rf2`; the `--rangefit` report lists them once in).

**Stronger fit results** (jobs 1564 fit, 1565-1570 measure; 2026-12-12). The fit took 16.6
minutes on 8 CPU threads. The held-out loss was lowest after pass 2 (cards-left cross-entropy
1.808 to 1.804, error of the mover's score 8.13 to 7.95, share 0.58 to 0.59; prior KL 0.020),
so that pass is the one kept. From pass 3 on, the training loss kept falling (1.79 to 1.66)
while the held-out loss rose (to 1.893 at pass 30): the network learns these labels' noise, not
more of their signal. With few-try moves hidden (`--rangefit`):

| Set | Layouts, network | Error (RMS) | Share, moves with ≥ 30 visits [95 %] | Share, listed moves | Lowest share, 21-52 card bands | First move is best | Points lost | Bias of the first move |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| tuning (1,008) | as built, the stronger fit | 4.46 | 0.51 [0.25, 0.69] | 0.47 | 0.19 | 70 % | 0.44 | +0.69 ± 0.27 |
| tuning | the benchmark's own, the stronger fit | 2.42 | 0.72 [0.51, 0.84] | 0.69 | 0.34 | 70 % | 0.39 | +0.45 ± 0.15 |
| fresh (504) | as built, the stronger fit | 4.51 | 0.17 [-0.05, 0.36] | 0.16 | -0.25 | 65 % | 0.56 | +0.32 ± 0.40 |
| fresh | the benchmark's own, the stronger fit | 2.67 | 0.30 [0.02, 0.54] | 0.32 | -0.05 | 67 % | 0.51 | +0.38 ± 0.23 |

The stronger fit misses the gate too. On the tuning set it lifts the share (as built 0.38 to
0.51; perfect layouts 0.57 to 0.72), but the fresh set does not follow (0.16 to 0.17; perfect
layouts 0.50 to 0.30), and every interval overlaps the app's network. The first move is the
best exactly as often as before (70 % / 65-67 %), the lowest band stays under 0.40, and the
bias grows (+0.55 to +0.69 on the tuning set). So no stage of Task 77 reaches the gate on both
sets, and the first move never rises above 71 %. Likely (inferred) a value fix needs labels with
far less noise and many more positions than these 50,000 of 32 layouts each; this fit's held-out
loss turned after two passes. Cost: about 2.2 CPU thread-hours (fit) and 1.1 (measure); no GPU,
no paid API. Task 77 in all: about 20 CPU thread-hours and under a minute of GPU.

The best reached, for the owner (share on serious moves, tuning / fresh; first move the best):
the build as it stands 0.38 / 0.16, 70 % / 65 %; with perfect hidden cards and four times the
search 0.68 / 0.52, 71 % / 67 %; the stronger fit with perfect hidden cards 0.72 / 0.30,
70 % / 67 %. The gate is 0.70 on both and above 70 %.
