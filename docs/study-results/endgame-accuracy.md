# Late in the deal: does the bot pick the right move and give the right EV? (plan Task 54)

**Source.** 300 non-forced decisions per band of cards left in all four hands, drawn at random
(seed 54) from Task 42's net-t1 self-play deals (`runs/p6_mistakes/decisions-net-t1.jsonl`:
every seat the hour-24 network's prior at temperature 1, every decision already labelled by
PUCT-2000 as grading runs it; none of the review puzzles' deals). Forced moves are left out
(always right).

**Truth.** Task 53's method: every deal of the cards the mover cannot see, weighted by the
likelihood of the history under net-t1 (the policy that played every seat); in each deal the
rest of the deal is solved exactly (max^n, each player maximises their own settlement score,
ties to the first best move in the engine's order). The heaviest deals are solved exactly until
they hold 99 % of the weight (at most 60 s a position); any weight left is estimated from 30
deals drawn in proportion to their weight, the same deals for every move, with its standard
error. Bias: this is "each deal solved with every hand open, then averaged", which credits the
mover with knowing the cards later in the deal; it is the standard the plan names. Also the
value with the real hands (every hand open).

**Bots.** (a) The raw network: its top-prior move and its value head's expected score for that
move. (b) PUCT-2000 as grading ran it (belief net, 2,000 simulations per option, exact
information-set endgame at <= 12 hidden cards and <= 10 in all hands): its pick and its EV.

Program: `crates/search/examples/endgame_accuracy.rs`; selection and report:
`experiments/endgame_accuracy.py`; data `runs/p6_endgame/` (in the big2-2 worktree, `.worktrees/.worktrees/big2-2`).

**Scope (orchestrator's call, 2026-11-29, Brian: "Taking this much resource is unrealistic"):**
bands up to 12 and 13-16 only; 17-20 is reported as timing and cost only (§3). 21-24 was out
by the plan (over a minute a position).

## 1. Results

Loss: points the bot's move loses against the exactly best move. EV error: the bot's EV of its
own move minus that move's exact value (+ = too hopeful). ± is the 95 % range of the mean.

| cards left | n | bot | right move | mean loss | EV error (mean) | EV error (mean abs) | right vs open hands |
|---|---|---|---|---|---|---|---|
| up to 12 | 300 | network | 87.7 % | 0.14 ± 0.06 | +0.02 ± 0.19 | 0.96 | 92.7 % |
| up to 12 | 300 | puct2000 | 92.3 % | 0.07 ± 0.04 | +0.07 ± 0.14 | 0.71 | 95.3 % |
| 13-16 | 300 | network | 80.7 % | 0.17 ± 0.08 | -0.07 ± 0.28 | 1.61 | 88.3 % |
| 13-16 | 300 | puct2000 | 83.0 % | 0.13 ± 0.07 | +0.02 ± 0.24 | 1.42 | 89.7 % |

Up to 12 cards: PUCT used its exact endgame in 56 % of these decisions and still picks a wrong
move in 7.7 %: its endgame weights the deals by the belief net, not by the history.

13-16 cards (queue job 450): PUCT never reaches its exact endgame here, and its edge over the
raw network shrinks to 2.3 points of right-move rate. 42 of the 300 positions held less than
99 % of the weight solved within 60 s (27 under 90 %, 7 under 50 %, lowest 31 %); for those the
rest comes from the paired 30-deal tail. Its 95 % range on a move's exact value is ±0.01
median, ±0.07 at the 90th percentile and ±0.74 at worst, small beside the bots' errors.
Worst for both bots (13-16): `1255300008-48`, 15 cards left, seat 0 to beat 3♥ holding
3♣ 4♦ 9♣ J♦ J♣: J♦ is best (+2.9); the network plays 9♣ (-3.0, its EV +5.0), PUCT 4♦ (-4.0,
its EV +4.4), losses 5.9 and 6.9.

The 5 worst positions per band and bot, in plain words: `runs/p6_endgame/report.md`. Worst
for both bots (up to 12): `1255300271-42`, 9 cards left, seat 2 leads holding 8♥ 10♦ J♥
(seat 0 5♣, seat 1 4♣ 10♥, seat 3 4♦ 9♠ 10♣): both lead 10♦ (exact -1.9; network EV +5.0,
PUCT EV +3.0); J♥ is best (+1.0), loss 2.9.

## 2. Timing (one thread a position)

| cards left | deals (median) | deals for 90 % of weight (median) | deals solved (median) | s a position median / mean / max |
|---|---|---|---|---|
| up to 12 | 105 | 4 | 9 | 0.09 / 0.45 / 10.2 |
| 13-16 | 2,520 | 28 | 81 | 2.14 / 14.4 / 62.6 |

13-16: 43 of 300 positions hit the 60 s cap (then the sampled tail). Job 450 took 11.5 min wall
on the cpu lane for all 300.

Pilot, 13-16 (6 positions): 0.0-1.5 s to solve one deal (all moves); one position (84,084 deals,
222 for 90 % of the weight) reached 61 % in 60 s and needed the sampled tail.

## 3. 17-20 cards: cost only

Pilot of 6 positions (`runs/p6_endgame/pilot/exact-17-20.jsonl`, 240 s budget each):

| position | cards left | deals | deals for 90 % | s to solve one deal | solved in 240 s (weight) | est. hours for 90 % |
|---|---|---|---|---|---|---|
| 1255300001-35 | 17 | 1,260 | 67 | 4.1 | 59 (88 %) | 0.08 |
| 1255300002-34 | 18 | 9,240 | 145 | 13.3 | 19 (37 %) | 0.53 |
| 1255300003-43 | 18 | 72,072 | 259 | 19.9 | 13 (62 %) | 1.4 |
| 1255300002-31 | 19 | 1,441,440 | 13,457 | 27.0 | 9 (2 %) | 101 |
| 1255300002-33 | 19 | 360,360 | 744 | 32.0 | 8 (15 %) | 6.6 |
| 1255300003-42 | 19 | 6,930 | 3 | 44.8 | 6 (98 %) | 0.04 |

One exact deal costs 4-45 s at 17-20 cards (B3-02, 20 cards: 25-50 s a move). Exact truth is
0.04 to 100 CPU-hours a position; with 40 sampled deals instead, about 15 min a position, so
300 positions ≈ 75-100 CPU-hours. Up to 16 cards exact truth costs seconds a position.

## 4. Certain spots (plan Task 55)

Brian (2026-11-29): on the spots where the hidden cards cannot change the answer, does the bot
pick the right move and give the right EV? Same 300 positions a band as §1. For each, every
split of the cards the mover cannot see that is consistent with the history (every earlier
move legal with those cards) is solved face up, every legal move (Task 53's solver).

* **A, move-certain:** some move is best (or tied best) in every split. Right move: the bot's
  move is one of those.
* **B, move-and-score certain** (part of A): every legal move has one score in every split, so
  its value is exact with no weighting. EV error: the bot's EV of its move minus that score.
* **C, the rest.** Points lost in A use the history-weighted value over all splits; in C,
  Task 54's value (§1).

A position stops at the first split that leaves no move best in every split (class C); 13-16
positions still move-certain after 240 s are left out (26 "open"). The all-split weighted
values agree with Task 54's to within 0.02 points on every A position.

| cards left | n | A (incl. B) | of which B | C | open |
|---|---|---|---|---|---|
| up to 12 | 300 | 200 | 26 | 100 | 0 |
| 13-16 | 300 | 68 | 2 | 206 | 26 |

| cards left | class | bot | right move | mean loss | EV error (mean) | EV error (mean abs) |
|---|---|---|---|---|---|---|
| up to 12 | A (200) | network | 95.5 % | 0.01 ± 0.02 | | |
| up to 12 | A (200) | puct2000 | 98.5 % | 0.01 ± 0.01 | | |
| up to 12 | B (26) | network | 100 % | 0 | -0.26 ± 0.38 | 0.41 |
| up to 12 | B (26) | puct2000 | 100 % | 0 | 0.00 | 0.00 |
| up to 12 | C (100) | network | 69.0 % | 0.39 ± 0.18 | | |
| up to 12 | C (100) | puct2000 | 80.0 % | 0.21 ± 0.12 | | |
| 13-16 | A (68) | network | 98.5 % | 0.00 | | |
| 13-16 | A (68) | puct2000 | 98.5 % | 0.00 | | |
| 13-16 | B (2) | network | 100 % | 0 | 0.00 | 0.00 |
| 13-16 | B (2) | puct2000 | 100 % | 0 | 0.00 | 0.00 |
| 13-16 | C (206) | network | 71.8 % | 0.25 ± 0.12 | | |
| 13-16 | C (206) | puct2000 | 75.7 % | 0.18 ± 0.10 | | |

Reading: two thirds of the up-to-12 spots (and a quarter of 13-16) have one answer whatever
the hidden cards, and there both bots nearly always find it; the few misses cost almost
nothing (they are best in all but a few unlikely splits). The losses of §1 come almost all
from class C, where the answer depends on who holds what. In B, PUCT's EV is exact (its exact
endgame applies); the network's value head is off by 0.41 points on average, up to 4.1.

B positions where a bot errs (no wrong move; EV off by 1 point or more, all the network):

- `1255300210-58`, 11 cards left, seat 2 leads holding 3♥ 5♦ 6♦ 6♣ 10♦ J♦ Q♣ (seat 0 6♠ 9♦,
  seat 1 5♣, seat 3 8♣). Every move scores 0. The network leads 6♦ 6♣ and thinks it is worth
  -4.1: nobody can beat the pair, seat 2 runs Q♣, J♦, 10♦, 5♦, seat 3 beats 5♦ with 8♣ and
  goes out; seat 2 is left with 3♥.
- `1255300210-54`, the same deal a turn earlier (12 cards left), seat 2 to beat 7♣: the network
  plays A♦ (EV -2.2, exact 0); same ending, seat 3 goes out with 8♣.
- `1255300050-45`, 9 cards left, seat 0 to beat Q♠ holding 6♦ 6♠ 9♣ 10♥ 2♣ (seat 1 6♣, seat 2
  A♣, seat 3 10♠ 2♦). The network plays 2♣ (EV -2.0, exact 0), then 6♦ 6♠ and 10♥; seat 2 beats
  10♥ with A♣ and goes out.

Program: `crates/search/examples/certain_spots.rs` (`lines` mode for the solved lines);
report: `experiments/certain_spots.py`; data `runs/p6_certain/`. Cost: 4.5 thread-min up to 12
cards, 3.2 thread-h at 13-16 (26 minutes on 8 threads, run directly). No paid API spend.
