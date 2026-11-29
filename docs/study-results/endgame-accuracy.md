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

## 5. History weighting (plan Task 56)

The PUCT-2000 grader with the history rule in place of the belief network: every deal of the
cards the mover cannot see weighs the product, over every earlier decision of the other seats,
of the hour-24 network's prior (temperature 1) of the move actually played with that deal's
cards; a move the deal makes illegal weighs 0; no tempering. `analyze(..., belief="history")`
(PUCT only; the PUCT network is the policy): every deal is listed when there are at most
`history_max_deals` (default 200,000; always the case here), else `belief_candidates` uniform
deals are drawn and weighted. The same weights go into the exact information-set endgame.
Everything else as Task 42 graded: 2,000 simulations per option, c_puct 2.5, exact endgame at
<= 12 hidden and <= 10 cards in all hands, same options and seed per decision.

Same 300 positions a band and truth as §1. Right move and loss are against the
history-weighted exact values of §1 for every class (so class A differs a little from §4,
which counted a move right if it was best in every split). EV error as §1.

| cards left | spots | n | grader | right move | mean loss | EV error (mean) | EV error (mean abs) | s a decision (median / mean) |
|---|---|---|---|---|---|---|---|---|
| up to 12 | all | 300 | belief net | 92.3 % | 0.07 ± 0.04 | +0.07 ± 0.14 | 0.71 | 0.05 / 0.09 |
| up to 12 | all | 300 | history | 94.3 % | 0.03 ± 0.03 | +0.01 ± 0.04 | 0.10 | 0.13 / 0.40 |
| up to 12 | split does not matter (A) | 200 | belief net | 98.5 % | 0.01 ± 0.01 | +0.05 ± 0.13 | 0.43 | 0.03 / 0.06 |
| up to 12 | split does not matter (A) | 200 | history | 97.5 % | 0.01 ± 0.01 | -0.03 ± 0.04 | 0.06 | 0.08 / 0.33 |
| up to 12 | split matters (C) | 100 | belief net | 80.0 % | 0.21 ± 0.12 | +0.09 ± 0.34 | 1.28 | 0.13 / 0.15 |
| up to 12 | split matters (C) | 100 | history | **88.0 %** | 0.08 ± 0.07 | +0.09 ± 0.09 | 0.19 | 0.21 / 0.54 |
| 13-16 | all | 300 | belief net | 83.0 % | 0.13 ± 0.07 | +0.02 ± 0.24 | 1.42 | 0.27 / 0.33 |
| 13-16 | all | 300 | history | 86.7 % | 0.07 ± 0.05 | +0.10 ± 0.14 | 0.60 | 4.26 / 6.39 |
| 13-16 | split does not matter (A) | 68 | belief net | 98.5 % | 0.00 | -0.52 ± 0.47 | 1.00 | 0.15 / 0.20 |
| 13-16 | split does not matter (A) | 68 | history | 98.5 % | 0.00 | -0.02 ± 0.15 | 0.25 | 2.34 / 5.59 |
| 13-16 | split matters (C) | 206 | belief net | 75.7 % | 0.18 ± 0.10 | +0.25 ± 0.30 | 1.64 | 0.32 / 0.38 |
| 13-16 | split matters (C) | 206 | history | **81.1 %** | 0.10 ± 0.07 | +0.15 ± 0.19 | 0.76 | 4.26 / 5.82 |
| 13-16 | open (§4) | 26 | belief net | 100 % | 0.00 | -0.35 ± 0.67 | 0.73 | 0.26 / 0.26 |
| 13-16 | open (§4) | 26 | history | 100 % | 0.00 | +0.01 ± 0.18 | 0.21 | 9.93 / 13.01 |

Paired, where the split matters: up to 12, the history grader is right where the belief net was
wrong on 13 positions and the reverse on 5 (sign test p ≈ 0.10); loss cut 0.13 ± 0.11 a
decision, mean absolute EV error cut 1.09 ± 0.22. At 13-16: 25 against 14 (p ≈ 0.11), loss cut
0.09 ± 0.12, EV error cut 0.88 ± 0.25. Every wrong move left (17 up to 12, 40 at 13-16) comes
from the search, none from the exact endgame (with history weights it reproduces the truth);
5 and 11 of them lose more than 0.5 points, worst 2.7 and 7.0.

**B3-02** (10 seeds, 2,000 simulations a move): Q♥ - J♣ = **+0.97 ± 0.03** (J♣ -39.97,
Q♥ -39.00, pass -45.95; exact +1.0, belief net -12.5); 0.53 s a move, ESS 5.1 deals.

**Time.** Weighing the deals costs 0.33 s median (0.56 mean) a position at 13-16 and almost
nothing up to 12. The grader rebuilds the weights in each of its root-fixed searches (one per
graded option, about 9 a decision), which makes up most of the 4.3 s median; built once per
decision it would cost about 0.3 s more than today's grader.

**Verdict.** Pass. Where the split matters, up to 12 cards the right-move rate rises from 80 %
to 88 % and the loss falls by 60 %; B3-02 puts Q♥ 1.0 point above J♣, as the exact answer.
The EV error falls by a factor 3-7 in every class. The 13-16 band gains less (76 % to 81 %).

Program: `analyze(belief="history")` (`crates/pybind/src/lib.rs`, `HistoryLik`), driver and
report `experiments/history_belief.py`, data `runs/p6_history/`. Cost: 4.6 min on 8 workers
(run directly), about 0.6 thread-hours. No paid API spend.

## 6. Head to head (plan Task 57)

**Setting.** The candidate is PUCT-2000 with `belief="history"` (§5; hour-24 network, 2,000
simulations, c_puct 2.5, exact information-set endgame at 12 or fewer hidden cards, 2,048
candidate deals, the weights built once per decision). Duplicate deals with seats rotated,
match rules (last-card duty on), seed 7. Points a deal are the candidate's minus the
opponent's, paired by deal, 95 % bootstrap range.

**History search vs PUCT-2000 with the belief net** (job 459; Brian stopped the extension, so
it stays at 625 deals a lineup):

| lineup | deals | history - belief net, points a deal (95 %) | win rate history / net | s a move history / net |
|---|---:|---:|---:|---:|
| 1+3 | 625 | +0.32 [-0.11, +0.73] | 25.6 % / 24.8 % | 0.57 / 0.08 |
| ABAB | 625 | -0.19 [-0.62, +0.24] | 25.1 % / 24.9 % | 0.88 / 0.12 |
| pooled | 1,250 | +0.07 [-0.26, +0.36] | | |

No measurable difference. The match logs keep per-deal scores only, so the gain cannot be
split by cards left.

**History search vs the raw hour-24 network** (headline; the prior's top move, no search; ABAB
only, Brian's change; cpu job 465). 200 deals first gave +0.38 [-0.72, +1.56] (sd 8.2 a deal);
±0.25 would need about 4,100 deals (85 thread-hours), so the run stopped at the 25 thread-hour
cap: 1,200 deals, 18.4 thread-hours of agent time.

| match | lineup | deals | candidate - opponent, points a deal (95 %) | win rate candidate / opponent | s a move candidate / opponent |
|---|---|---:|---:|---:|---:|
| **history search vs raw network** (job 465) | ABAB | 1,200 | **+0.78 [+0.30, +1.25]** | 25.2 % / 24.8 % | 0.65 / 0.00 |
| history search vs PUCT-2000 belief net (job 459) | ABAB | 625 | -0.19 [-0.62, +0.24] | 25.1 % / 24.9 % | 0.88 / 0.12 |
| history search vs PUCT-2000 belief net (job 459, not extended) | 1+3 | 625 | +0.32 [-0.11, +0.73] | 25.6 % / 24.8 % | 0.57 / 0.08 |
| PUCT-2000 `belief=rules` vs raw network (Task 39) | ABAB | 2,000 | +0.41 [+0.07, +0.75] | | |
| PUCT-2000 `belief=rules` vs raw network (Task 39) | both | 4,000 | +0.34 [+0.10, +0.57] | | |

History search beats the raw network by about 0.8 points a deal, a clear gain (range above
zero). Its edge over Task 39's PUCT-2000 vs the same network (+0.41 in ABAB) is within the
ranges, as the direct match against PUCT-2000 also found. The win rate barely moves (each seat
wins about a quarter of deals), so most of the gain comes from smaller losses. Not split by cards
left: the match logs keep per-deal scores only. Task 39's gain is the same measure (paired by
deal, `paired_diff`).

Program: `experiments/history_h2h.py` (`--opponent net|raw`, `--lineup`), job script
`experiments/history_h2h_job.ps1`; data `runs/p6_history_h2h/` and `runs/p6_history_h2h_raw/`.
No paid API spend.

## 7. EV heads from history search (plan Task 58)

**Setting.** 200,000 non-forced decisions from 40,000 new hour-24 self-play deals, 40,000 a
band (early 37-52 cards, middle 21-36, 17-20, 13-16, up to 12), each labelled by one PUCT-2000
history search (§5 settings, 256 candidate deals; EV only, since the search does not report
cards left per seat). Only the 56 cards-left rows of the head's last layer were trained (policy
row and shared layers frozen, KL pull 0.05 to the old distributions), 10 % of deals held out.
Saved as `runs/p6_net/selfplay-h24-evh.pt` / `.pknn` beside the old network.

**Result.** On held-out labels the new heads track history search better: mean abs error
3.51 → 2.63 points. Against the exact answers on Task 54's 600 positions they gain nothing:

| cards left | spots | n | heads | EV error (mean) | mean abs | all moves (mean abs) |
|---|---|---:|---|---:|---:|---:|
| up to 12 | all | 300 | old | +0.02 | 0.96 | 1.26 |
| up to 12 | all | 300 | new | +0.06 | 0.96 | 1.25 |
| up to 12 | split does not matter (A) | 200 | old / new | -0.09 / -0.06 | 0.67 / 0.64 | 1.16 / 1.13 |
| up to 12 | split matters (C) | 100 | old / new | +0.23 / +0.30 | 1.53 / 1.60 | 1.46 / 1.50 |
| 13-16 | all | 300 | old | -0.07 | 1.61 | 1.87 |
| 13-16 | all | 300 | new | -0.10 | 1.69 | 1.95 |
| 13-16 | split does not matter (A) | 68 | old / new | -0.77 / -0.89 | 1.52 / 1.61 | 2.32 / 2.38 |
| 13-16 | split matters (C) | 206 | old / new | +0.25 / +0.25 | 1.74 / 1.79 | 1.80 / 1.88 |

Raw network top move, old vs new: identical on 600 of 600 positions.

PUCT-2000 with `belief="history"` (the §5 grader), old vs new network: the same to two
decimals in every row (up to 12: 94.3 % right, loss 0.03, EV abs error 0.10; 13-16: 86.7 %,
0.07, 0.60 old / 0.59 new). Up to 12 the exact endgame decides; at 13-16 the leaf value
barely moves the search.

**B3-02** (network alone, EV a move): old J♣ -37.0, Q♥ -35.6, pass -45.1; new -36.9, -35.2,
-42.7; exact -40.0, -39.0, -46.0. The gap stays: the plays that place A♠ are older than the
network's 12-action history, so no head training can see them.

Program: `experiments/ev_heads.py` (`ev_heads_job.ps1 -Stage all`), cpu job 460, labels 29.8
thread-hours; data and `report.md` in `runs/p6_evheads/`. No paid API spend.
