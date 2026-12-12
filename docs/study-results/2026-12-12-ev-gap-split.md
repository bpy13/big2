# Why the hint picks well and states the EV differences badly: Big 2's part of a three-game study (2026-12-12)

The owner's question, 2026-12-12: "investigate the gap in generating an accurate EV, despite the
solvers are strong enough to predict good moves. ... The core problem is that the EV requires
simulations and is intrinsically a spread, so matching the EV is not that easy, in comparison to
aiming to win as much as possible which can be clearly verified". And, the same day: "make sure
the session knows this is a problem common to all 3 games".

The study covers Dou Dizhu, Big 2 and Hong Kong mahjong with the same measurements. The shared
report is in the Dou Dizhu repo: `docs/study-results/2026-12-12-ev-gap.md`. This note holds
Big 2's numbers, the new tool, and the work that follows for this repo.

Every number is measured in this study unless it is marked *given* (from an earlier report in
this repo), *reading* (an interpretation) or *not measured*. Ranges in square brackets are 90 %
ranges from drawing the positions again. Numbers are given as tuning set / fresh set
(`runs/range_ev_fix`, 1,008 positions, used to tune the Task 76 fix; `runs/range_ev_fresh`, 504
positions, made after). The fresh set is the fair one.

## Words

- **Hint**: `solver::judge`: the pick and up to two more moves, each with an EV.
- **Listed moves**: the moves a hint shows beside the pick. This repo's build lists a move
  below the first only after 30 visits.
- **Difference**: a listed move's EV minus the pick's EV, in points.
- **Layout**: one way the unseen cards can lie in the three hidden hands.
- **Hand guess**: which layouts a method averages over, and with what weights.
- **Valuation**: how a method values one move in one layout. A **play-out** plays the game to
  its end. The value network reads the position instead.
- **Benchmark**: `range-ev bench`: 1,024 layouts drawn by how likely the play so far makes
  them, every move played out in each.
- **Share**: how much of the benchmark's differences between listed moves the shown numbers
  account for. 1 is exact. 0 is what "equal" for every listed move scores. Below 0 misleads.
- **Miss**: 1 minus the share. **Its own spread** is the part of a miss that the method's own
  standard errors state. More layouts, drawn and valued the same way, remove that part and
  no other.
- **Settled**: a difference over 2 of its own standard errors.
- **EV error a move**: how far a move's own shown EV is from the benchmark's, root mean
  square, in points.

## The answer for Big 2

1. **The pick is good.** Against the best of its own listed moves it loses 0.43 / 0.56 points
   a position. A typical listed difference is 3.4 / 3.3 points.
2. **The shown differences are not.** The hint as built scores +0.26 [0.14, 0.35] on the tuning
   set and -0.03 [-0.35, 0.20] on the fresh set. "Equal" for every listed move scores 0.
3. **The EV itself is further off, and most of that error is common to a position's moves.**
   A shown EV is off by 4.58 / 4.42 points, more than a typical listed difference. 87 % / 83 %
   of the squared error is common to a position's moves, so it cancels in a difference. A
   stated difference is off by 2.94 / 3.32 points.
4. **Both parts of the EV miss.** With the benchmark's hands in place of the hint's, the share
   rises by about +0.4 on both sets. With play-outs in place of the tree search and its value
   network, it rises by +0.06 to +0.15 (tuning) or +0.4 (fresh).
5. **The right hands and play-outs together score +0.79 / +0.76** at the hint's size: 64
   layouts drawn by a walk, every move played out on the same 64. What is left is spread:
   0.18 / 0.20 of the 0.21 / 0.24 that is missing. The hint's own miss is not spread: its
   search states 0.02 / 0.03 and misses 0.74 / 1.03.
6. **That method does not fit the phone.** It costs a median 1.6 to 1.8 s of one PC thread a
   position, 3 times the search's own 0.54 s (*given*). The search already takes about 7 s in Node
   (*given*) against an 800 ms budget.
7. **Weighing the hint's own 2,048 candidates by the history is not a way round.** Once
   weighed they are worth a median 18 / 25 layouts. Play-outs on them score -0.34 / -0.81.
   It works only at 2-12 cards left.
8. **The search's "clear" mark overstates.** Of the differences it calls settled, 22 % / 26 %
   have the wrong sign. Its standard error leaves the hand-guess error out.
9. **The same holds in the other two games**, with one difference each. Dou Dizhu's hint
   values a layout by play-outs already, so its miss is the hand guess and the spread that
   guess makes. Mahjong's hint misses in its leaf valuation first, and in its tiles only
   late in the hand. The shared report has the tables.

## 1. What was run

A new tool, `crates/evcheck/src/bin/evsplit.rs`, with the job script
`experiments/evsplit_job.ps1`. For each benchmark position it draws 64 layouts three ways and
plays every benchmark move out on them, every seat playing the network's top move, as the
benchmark does:

- **the hint's hands**: the app's own sampler, with the hint's seed;
- **the hint's hands weighed by the history**: its 2,048 candidates, weighed by the network's
  chance of the plays so far;
- **the benchmark's hands**: every layout where they number at most 20,000, else a walk from
  the real deal. This is the control: it reproduces `bench-main` within noise.

The tree-search rows come from the repo's own files in `cause/` (its Tasks 75 and 76). The
scores come from one script shared by the three games, `scripts/analysis/ev-gap/split_games.py`
in the Dou Dizhu repo.

## 2. The listed differences

| | Tuning | Fresh |
|---|---|---|
| Listed moves (30 visits), in searched positions | 1,112 in 692 | 537 in 340 |
| Searched positions with no second listed move | 245 | 131 |
| Typical (RMS) difference | 3.41 points | 3.26 points |
| Median size | 0.72 | 0.79 |
| Squares held by the largest 5 % of the moves | 74 % | 62 % |
| The benchmark's own noise, share of the squares | 4.7 % | 1.7 % |
| The network's liking against the difference (correlation) | +0.24 | +0.21 |
| The pick's loss against the best listed move | 0.43 [0.32, 0.56] | 0.56 [0.42, 0.71] |
| Positions where a listed move is better beyond noise | 19 % | 27 % |

One layout's spread over the typical difference, and the rightly drawn layouts needed for a
share of 0 / 0.5 / 0.9:

| Cards left | Tuning | Fresh | Share of the searched positions' squares |
|---|---|---|---|
| 29-52 | 4.2 times; 18 / 36 / 179 | 4.4 times; 20 / 39 / 197 | 60 % / 57 % |
| 13-28 | 1.5 times; 2 / 4 / 21 | 2.0 times; 4 / 8 / 41 | 37 % / 38 % |
| 2-12 | 0.6 times; 0 / 1 / 4 | 0.6 times; 0 / 1 / 4 | 3 % / 5 % |
| All | 3.4 times; 12 / 23 / 115 | 3.6 times; 13 / 26 / 128 | |

The last column is worked out from each stage's listed moves and typical difference.

So the EV difference is a spread early in the hand. From 28 cards left a few dozen rightly
drawn layouts settle it, and from 12 cards left a handful.

## 3. Who gets the differences right

Share [90 % range]; the gain is over the hint as built, on the same moves.

| Estimate | Tuning | Fresh |
|---|---|---|
| The hint as built | +0.26 [0.14, 0.35] | -0.03 [-0.35, 0.20] |
| The value network alone, no search | -0.09 [-0.28, 0.08] | -0.15 [-0.36, 0.01] |
| The search before the Task 76 fix | -0.65 | -0.78 |
| Tree search, the hint's hands weighed by the history | +0.24 [0.04, 0.38] | +0.12 [-0.18, 0.36] |
| Tree search on the benchmark's hands | +0.65 [0.51, 0.76], gain +0.39 [0.25, 0.51] | +0.38 [0.14, 0.57], gain +0.42 [0.23, 0.65] |
| The same with 8,000 simulations | +0.71 [0.57, 0.83] | +0.49 [0.30, 0.64] |
| The hint as built at 1,000 simulations | +0.26 | -0.09 |
| Play-outs on the hint's hands, 16 / 64 layouts | -0.06 / +0.32 [0.20, 0.45] | -0.26 / +0.39 [0.21, 0.52] |
| Play-outs on the hint's hands weighed by the history, 16 / 64 | -0.75 / -0.34 | -1.21 / -0.81 |
| Play-outs on the benchmark's hands, 16 / 64 | +0.28 / +0.79 [0.68, 0.88], gain +0.53 [0.43, 0.64] | +0.03 / +0.76 [0.67, 0.83], gain +0.79 [0.57, 1.06] |
| The benchmark's own first 64 layouts | +0.73 | +0.67 |
| One play-out on the real deal | -10.9 | -9.2 |
| Exact endgame answers | +0.87 [0.77, 0.93] (97 moves) | +0.89 [0.79, 0.95] (53 moves) |

The split, as a table (the same listed moves in every cell):

| | The hint's hands | The benchmark's hands | Gain from the hands |
|---|---|---|---|
| The hint's valuation (tree search, value network at the leaf) | +0.26 / -0.03 | +0.65 / +0.38 | +0.39 / +0.42 |
| Play-outs, 64 layouts | +0.32 / +0.39 | +0.79 / +0.76 | +0.47 / +0.37 |
| Gain from play-outs | +0.06 / +0.42 | +0.15 / +0.38 | |

By stage, fresh set:

| Cards left | Hint valuation: hint hands, benchmark hands | Play-outs: hint hands, benchmark hands | *Reading* |
|---|---|---|---|
| 29-52 | -0.21, +0.22 | +0.52, +0.65 | Both parts miss; the valuation more |
| 13-28 | +0.16, +0.55 | +0.17, +0.90 | The hand guess is nearly everything |
| 2-12 | +0.56, +0.98 | +0.57, +0.99 | The hand guess is everything |

- **Over all positions the hand guess is worth about +0.4**, with either valuation and on
  both sets.
- **More search does not replace it.** 8,000 simulations on the benchmark's hands score +0.71 /
  +0.49. 1,000 simulations on the hint's hands score about what 2,000 do.
- **16 layouts are too few**, even with the right hands, except from 28 cards left.

**How much of a miss is spread.** The miss is 1 minus the share. A method's own spread is the
sum of the squared standard errors it states, over the benchmark's squares. More layouts, drawn
and valued the same way, would remove that part and no other. Each cell: tuning / fresh, over
the searched positions (1,112 / 537 listed moves). The search states a standard error for each
move's EV, not for a difference.

| Estimate | Miss | Its own spread | Beyond the spread |
|---|---|---|---|
| The hint as built | 0.74 / 1.03 | 0.02 [0.02, 0.03] / 0.03 [0.02, 0.04] | +0.72 [0.63, 0.84] / +1.00 [0.77, 1.33] |
| Play-outs on the hint's hands, 64 layouts | 0.68 / 0.61 | 0.16 [0.12, 0.22] / 0.19 [0.15, 0.23] | +0.52 [0.39, 0.63] / +0.43 [0.29, 0.59] |
| Play-outs on the benchmark's hands, 64 layouts | 0.21 / 0.24 | 0.18 [0.14, 0.24] / 0.20 [0.17, 0.25] | +0.03 [-0.04, 0.10] / +0.04 [-0.02, 0.10] |

Beyond the spread, by stage (tuning / fresh):

| Cards left | The hint as built | Play-outs on the hint's hands | Play-outs on the benchmark's hands |
|---|---|---|---|
| 29-52 | +0.67 [0.57, 0.86] / +1.18 [0.76, 1.75] | +0.38 [0.21, 0.57] / +0.20 [0.08, 0.32] | +0.01 [-0.10, 0.14] / +0.04 [-0.05, 0.14] |
| 13-28 | +0.79 [0.66, 0.98] / +0.81 [0.69, 0.96] | +0.73 [0.63, 0.86] / +0.78 [0.46, 1.24] | +0.06 [0.03, 0.09] / +0.04 [-0.01, 0.10] |
| 2-12 | +0.71 [0.46, 1.09] / +0.43 [0.26, 0.69] | +0.61 [0.39, 0.96] / +0.42 [0.24, 0.71] | -0.00 [-0.01, 0.00] / -0.00 [-0.01, 0.00] |

- **With the right hands and play-outs, what is left is spread.** The miss is 0.21 / 0.24 and
  the spread 0.18 / 0.20. More layouts drawn the same way would remove it.
- **That spread sits early.** At 29-52 cards left it is 0.28 / 0.31 of the squares. At 13-28
  it is 0.03 / 0.06, and at 2-12 it is 0.01.
- **The hint's miss is not spread.** The search states a spread of 0.02 / 0.03 and misses 0.74
  / 1.03. More simulations of the same search do not remove that.
- **On the hint's hands, play-outs miss +0.52 / +0.43 beyond their spread.** That part is the
  hand guess. It is largest at 13-28 cards left (+0.73 / +0.78).

## 4. The EV itself

How far a move's own shown EV is from the benchmark's, over the pick and the listed moves
(1,804 moves in 692 positions / 877 in 340). The last column is the error of a stated
difference between listed moves.

| Estimate | EV error a move | Reads too high by | Common to a position's moves | Error of a difference |
|---|---|---|---|---|
| The hint as built | 4.58 [3.98, 5.20] / 4.42 [3.78, 5.06] | +0.67 [0.40, 0.95] / +0.17 [-0.19, 0.51] | 87 % / 83 % | 2.94 / 3.32 |
| The value network alone, no search | 4.58 / 4.97 | +0.28 / -0.20 | 81 % / 84 % | 3.57 / 3.51 |
| Tree search on the benchmark's hands | 2.55 / 2.63 | +0.33 / +0.14 | 80 % / 72 % | 2.03 / 2.57 |
| Play-outs on the hint's hands, 64 layouts | 4.79 / 4.80 | +0.59 / +0.26 | 89 % / 90 % | 2.81 / 2.55 |
| Play-outs on the benchmark's hands, 64 layouts | 1.83 [1.62, 2.00] / 1.70 [1.54, 1.86] | +0.02 / -0.13 | 78 % / 74 % | 1.56 / 1.60 |

The hint as built, by stage:

| Cards left | EV error a move | Reads too high by | Error of a difference |
|---|---|---|---|
| 29-52 | 3.96 / 4.95 | +0.77 / +0.58 | 2.91 / 3.69 |
| 13-28 | 5.82 / 4.08 | +0.62 / -0.38 | 3.17 / 3.03 |
| 2-12 | 1.90 / 1.50 | +0.22 / -0.04 | 1.84 / 1.62 |

- **The EV is off by more than a typical listed difference** (4.58 / 4.42 points against 3.41 /
  3.26). Over four fifths of that squared error is common to a position's moves. It cancels
  in a difference, which is why the pick stays good.
- **The level error is the hand guess.** With the benchmark's hands it falls to 2.55 / 2.63
  under the tree search and to 1.83 / 1.70 under play-outs. On the hint's own hands, play-outs
  are no nearer than the tree search (4.79 / 4.80).
- **The hint has no settled lean on the fresh set**: it reads +0.17 [-0.19, 0.51] too high
  there, and +0.67 [0.40, 0.95] on the tuning set.
- **Play-outs on the benchmark's hands are off by 1.83 / 1.70 points** a move and by 1.56 /
  1.60 in a difference: the smallest error in both columns. *Reading*: that is about the
  noise of 64 layouts. One layout's spread of a difference is 3.4 / 3.6 times the typical
  difference, 11.6 / 11.7 points, and an eighth of that is 1.45 / 1.47.

## 5. Why the cheap hand guess fails

The hint draws 2,048 layouts from what the rules allow. Weighed by the network's chance of the
plays so far, they are worth:

| | Tuning | Fresh |
|---|---|---|
| Layouts the 2,048 are worth (median) | 18 | 25 |
| The same at 29-52 / 13-28 / 2-12 cards left | 20 / 9 / 61 | 44 / 9 / 53 |
| Positions where they are worth under 8 | 32 % | 29 % |

So the weight piles onto a few draws. Play-outs on the weighed draws score worse than on the
unweighed ones (-0.34 / -0.81 against +0.32 / +0.39). Only at 2-12 cards left, where the
layouts are few, does the weighing work (+0.99 / +0.98). The same fault was measured in Dou
Dizhu, where 64 plain draws are worth 2 to 2.5. The fix is to draw differently, not to weigh
better.

## 6. What the method costs

Seconds a position on one PC thread, every benchmark move played out (about 6 a position),
median / mean / 90 %:

| Part | Tuning | Fresh |
|---|---|---|
| The hint's hands and 64 play-outs | 0.23 / 0.39 / 0.99 | 0.21 / 0.36 / 0.96 |
| The hint's 2,048 candidates weighed by the history, and 64 play-outs | 1.32 / 1.22 / 2.28 | 1.25 / 1.20 / 2.24 |
| The benchmark's hands (listing or walk) and 64 play-outs | 1.77 / 2.06 / 4.66 | 1.63 / 1.95 / 4.58 |

The search itself takes 0.54 s native and about 7 s in Node (*given*,
`docs/study-results/2026-12-10-hint-ev-range-check.md`). So the play-outs are cheap. Drawing
the hands right is what costs.

## 7. The display rule and the pull toward zero

**Showing a difference only when it is settled.** "Sign right" counts the shown moves whose
sign the benchmark itself settles.

| | Sign right, every number shown | Sign right, settled only | Moves that keep a number | The benchmark lies within 2 standard errors (95 % if honest) |
|---|---|---|---|---|
| The hint as built | 0.72 / 0.67 | 0.78 / 0.74 | 65 % / 66 % | 47 % / 38 % |
| 64 play-outs on the hint's hands | 0.76 / 0.73 | 0.87 / 0.85 | 33 % / 30 % | 75 % / 72 % |
| 64 play-outs on the benchmark's hands | 0.88 / 0.91 | 0.99 / 0.98 | 34 % / 34 % | 90 % / 93 % |

The search calls two thirds of its differences settled, and about a quarter of those have the
wrong sign. Its standard error counts simulation noise only. With the right hands and play-outs
the error bars are nearly honest (90 % / 93 % against 95 %).

**Pulling each number toward zero by a fitted factor.** On the fresh set one factor raises the
hint from -0.03 to +0.11 (gain +0.14 [0.00, 0.34]; +0.14 [0.05, 0.28] with the factor fitted on
the tuning set). On the tuning set it gains nothing. The fitted factors by stage differ between
the sets (0.69 / 0.83 / 0.74 against 0.39 / 0.80 / 1.22). So no factor helps reliably.

**The same pull on the method's play-outs** (64 play-outs on the benchmark's hands). Each
difference is pulled by its own size in standard errors. The constants are fitted on half the
positions and scored on the other half. The tuning set rises from 0.79 to 0.87 [0.78, 0.94]
(gain +0.07 [0.04, 0.12]). The fresh set gains nothing settled: 0.76 to 0.77 [0.68, 0.84] (+0.01
[-0.03, 0.05]), and 0.78 [0.70, 0.85] with the tuning set's constants. In mahjong the same pull
lifts play-outs to the end from 0.49 to 0.82, because their spread is larger (the shared report,
section 8).

## 8. Which build

This repo's build is the Task 76 search: the value network reads each leaf from the mover's
side, and a move below the first is listed only after 30 visits. The released app has the older
search (the next player's leaf) and lists its top 3 without that rule. The sets hold this
repo's stated numbers.

| Listing rule | Listed moves | Typical difference | The hint as built | The value network alone | The older search | The search on the benchmark's hands | Play-outs on the hint's hands, 64 | Play-outs on the benchmark's hands, 64 |
|---|---|---|---|---|---|---|---|---|
| 30 visits (this repo) | 1,112 / 537 | 3.41 / 3.26 | +0.26 / -0.03 | -0.09 / -0.15 | -0.65 / -0.78 | +0.65 / +0.38 | +0.32 / +0.39 | +0.79 / +0.76 |
| Every top-3 move | 1,685 / 839 | 9.63 / 10.69 | +0.53 / +0.61 | +0.69 / +0.76 | +0.10 / -0.02 | +0.71 / +0.74 | +0.85 / +0.87 | +0.96 / +0.97 |

- The 30-visit rule drops the moves the search itself finds far behind. Those hold most of the
  squares.
- What is left are the moves the search cannot tell apart. There its numbers score about
  "equal" on the fresh set.
- On the wider list the value network alone beats the search, and plain play-outs beat both,
  even on the hint's own unweighed hands.
- Both rows use this repo's listed moves. The released app's own list is *not measured*.

## 9. Is the benchmark sound

Yes. A walk from a uniformly drawn layout (`bench-random.jsonl`, 120 positions, 8,192 steps of
burn-in) agrees with the main walk: correlation 0.995, lean to the real deal +0.002 [-0.009,
0.010]. The walk and the exact listing agree at correlation 1.000. So a live hint could run the
same walk from a cold start. Its cost is the obstacle.

## 10. What this means for Task 77, and work that follows

Task 77 asks whether to ship today's build or keep paying for fixes. The decision is the
owner's. What bears on it:

- Today's build is better than the released app's search between listed moves, on either list.
- No further tuning of the tree search reaches the method's 0.76 to 0.79 without the right
  hands.
- The "clear" mark is not a safe guide to which numbers to show.

Work items, for a worker:

1. **Make the search's error bars honest, or drop the "clear" mark.** Done when a settled sign
   is right in 95 % or more on the fresh set.
2. **A hand guess by a walk**, off the phone first (a server hint, stored puzzles, review).
   `evsplit` is the reference. Done when a cold start scores the same on the fresh set and its
   time is known.
3. `evsplit` could not call `variant::history_sampler`: it panics when every candidate has
   zero history weight. Worth a guard.
4. `runs/range_ev_fix/stated.jsonl` has 1,211 rows for 1,008 ids. The scoring uses the last row
   of an id.

Decisions for the owner are listed in the shared report: whether numbers between listed moves
stay on screen, and whether to pay for the method off the phone.

## 11. Not run

- A timed cold-start walk. The repo's own check shows a cold start agrees; its time is not
  measured.
- The released app's own listed moves.
- Any phone timing. Phone figures are this repo's earlier estimates.

## 12. How to reproduce

```text
cargo build --release -p big2-evcheck --bin evsplit
# freeze the binary, then queue (see the header of experiments/evsplit_job.ps1)
evsplit <positions and benchmark of a run dir> ... (one row a position into evsplit.jsonl)
```

The runs of this note: queue jobs `big2-evgap-split-fix` and `big2-evgap-split-fresh`, 1.5
thread-hours together, into `runs/evgap/fix/evsplit.jsonl` and `runs/evgap/fresh/evsplit.jsonl`
(not in git). Scores, from the Dou Dizhu checkout:

```text
python scripts/analysis/ev-gap/split_games.py big2 <big2>/runs/range_ev_fix   <big2>/runs/evgap/fix/evsplit.jsonl   --fit-out pull.json
python scripts/analysis/ev-gap/split_games.py big2 <big2>/runs/range_ev_fresh <big2>/runs/evgap/fresh/evsplit.jsonl --fit-in pull.json
python scripts/analysis/ev-gap/bench_checks.py big2 <big2>/runs/range_ev_fix
```

`--min-visits 0` gives the "every top-3 move" row. The shares, the EV errors, the display
rule, the pull, what the candidates are worth and the seconds all come from that one output.

Checks run for the tool: `cargo fmt --check`, `cargo clippy -p big2-evcheck --all-targets`, and
`cargo test --workspace` (the tool has 3 unit tests). The Python and web suites were not run:
no Python or web file changed.
