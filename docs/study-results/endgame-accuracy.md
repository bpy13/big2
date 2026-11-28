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
`experiments/endgame_accuracy.py`; data `runs/p6_endgame/`.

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
| 13-16 | 300 | network | queue job 450 | | | | |
| 13-16 | 300 | puct2000 | queue job 450 | | | | |

Up to 12 cards: PUCT used its exact endgame in 56 % of these decisions and still picks a wrong
move in 7.7 %: its endgame weights the deals by the belief net, not by the history.

The 5 worst positions per band and bot, in plain words: `runs/p6_endgame/report.md`. Worst
for both bots (up to 12): `1255300271-42`, 9 cards left, seat 2 leads holding 8♥ 10♦ J♥
(seat 0 5♣, seat 1 4♣ 10♥, seat 3 4♦ 9♠ 10♣): both lead 10♦ (exact -1.9; network EV +5.0,
PUCT EV +3.0); J♥ is best (+1.0), loss 2.9.

## 2. Timing (one thread a position)

| cards left | deals (median) | deals for 90 % of weight (median) | deals solved (median) | s a position median / mean / max |
|---|---|---|---|---|
| up to 12 | 105 | 4 | 9 | 0.09 / 0.45 / 10.2 |
| 13-16 | queue job 450 | | | |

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
