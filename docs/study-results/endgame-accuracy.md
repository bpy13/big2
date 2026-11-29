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

## 8. Cheap history search (plan Task 60)

**What changed.** `big2_big2::history::HistoryWeights` keeps one seat's history weights across
the moves of a deal. A seat's factor depends only on its own hand, so the weights are kept per
seat and hand: each new action of seat q multiplies in one prior for each kept hand of q (one
network call each; hands that cannot have made the play drop out, and the other seats' hands
that held a played card drop out). Only a hand never weighed before is replayed in full.
`prepare` weighs ahead between the seat's turns. It brings the weights up to date and weighs
every hand of each seat that has at most 3,003 possible hands (5 cards out of 15, the largest
seat when the deals first number about 200,000), so the switch to listing every deal finds them
ready. Above 200,000 deals it draws and weighs the candidates. With more than 200,000 deals,
the drawn candidates carry to the next decision while still possible and are topped up to 2,048
with fresh draws at every decision. Threshold: none (always top up). The candidates carried
across the opponents' moves keep an ESS of 2.7 (median, p95 31.7) of 2,048, against 9.9 after
the top-up (977 earlier decisions), so any ESS threshold would top up almost every time.
Python: `big2._core.HistoryWeights(net, seat)`, `analyze(..., belief="history", history=w)`,
`w.prepare(state, ...)`. The app engine (`crates/app-api`) is not wired: it runs no policy
network today (see the inbox).

**Accuracy.** Where every deal is listed, the weights are bit for bit those of a fresh replay
(the log-likelihoods are summed in the same order): Rust test
`carried_weights_are_a_fresh_replay_where_every_deal_is_listed`, Python test
`test_history_weights.py`. On Task 54's 600 positions (the seat's earlier decisions replayed
with carried weights and with weighing ahead): 597 listed, **597 identical** (the other 3 have
more than 200,000 deals and are drawn, as in §5). The search then draws from the same weights
with the same seed, so §5's table holds unchanged. B3-02 with carried weights: the same three
values as fresh weights on all 10 seeds, Q♥ - J♣ = **+0.97** (sd 0.01).

**Time a move.** Grader settings (PUCT-2000, c_puct 2.5, 2,048 candidates, exact endgame at
12 or fewer hidden cards and 10 in all hands, listing up to 200,000 deals), one thread a
position. 40 positions a band natively, 12 in Node WebAssembly (evenly spread through Task
54's files). Phone = 3 x Node, assumed as in Task 39. Weights today = built afresh at the
decision. Carried = brought up from the seat's last decision. Carried + ahead = also weighed at
every opponent turn. Search = exact endgame or PUCT on top. Move = weights + search.
Milliseconds, median / p95:

| cards left | where | n | listed | weights today | carried | carried + ahead | search | move today | move carried + ahead | ahead work a deal so far (largest call, p95) |
|---|---|---:|---:|---|---|---|---|---|---|---|
| up to 12 | PC native | 40 | 40 | 94 / 491 | 1.2 / 46 | 0.2 / 22 | 46 / 547 | 154 / 798 | **51** / 547 | 21,744 (14,234) |
| up to 12 | phone | 12 | 12 | 1,400 / 9,131 | 3.3 / 451 | 0.5 / 99 | 277 / 1,273 | 1,714 / 9,141 | **319** / 1,287 | 223,998 (688,944) |
| 13-16 | PC native | 40 | 40 | 778 / 7,239 | 21 / 5,034 | 6.6 / 327 | 110 / 773 | 838 / 9,058 | **136** / 1,100 | 27,031 (11,622) |
| 13-16 | phone | 12 | 12 | 10,950 / 108,285 | 303 / 156,435 | 87 / 106,463 | 2,346 / 68,496 | 12,477 / 176,781 | **2,657** / 174,959 | 441,898 (165,653) |
| 17-20 | PC native | 40 | 31 | 3,826 / 9,113 | 325 / 6,335 | 67 / 5,948 | 280 / 1,372 | 3,974 / 9,545 | **463** / 6,083 | 29,054 (25,941) |
| 17-20 | phone | 12 | 10 | 41,981 / 88,775 | 10,811 / 78,932 | 8,685 / 169,273 | 5,058 / 165,181 | 55,809 / 253,956 | **13,355** / 334,453 | 296,473 (120,455) |
| 21-24 | PC native | 40 | 6 | 4,978 / 9,560 | 2,265 / 8,216 | 168 / 6,100 | 210 / 551 | 5,156 / 9,644 | **437** / 6,577 | 18,016 (10,727) |
| 21-24 | phone | 12 | 2 | 32,196 / 55,181 | 22,514 / 47,934 | 9,564 / 61,897 | 1,728 / 82,529 | 33,284 / 116,671 | **12,369** / 144,426 | 135,724 (55,837) |

Reading:
- **At the median, carried + ahead cuts the move 3-12 times** (PC: 0.15 → 0.05 s up to 12
  cards, 0.84 → 0.14 s at 13-16, 4.0 → 0.46 s at 17-20). Where every deal is listed, the
  decision's weights fall to milliseconds and the search is most of what is left.
- **The tails stay.** When the switch to listing lands on the decision itself, or the last
  opponent play rules out most drawn candidates (17+ cards: they are redrawn and weighed in
  full), the decision pays the full cost: p95 1.1 s on the PC at 13-16, 6 s at 17+.
- **Weighing ahead is a lot of work.** It moves the cost into the opponents' turns but does
  not remove it: 18-29 s of PC CPU a deal so far (median), single calls up to ~26 s at p95.
  On the phone stand-in that is 2-7 minutes of CPU a deal, with single calls of 1-11 minutes.
  The phone cannot weigh that much ahead between turns.
- Phone stand-in, move carried + ahead: **0.3 s up to 12 cards, 2.7 s at 13-16, 12-13 s from
  17 cards** (median; today 1.7 / 12.5 / 33-56 s).

The timings ran 8 threads at once on a 16-thread PC shared with other work, and "today" at
13-16 (0.78 s median weights) is higher than §5's 0.33 s, which was measured on all 300
positions with the grader's per-option rebuilds and a quieter machine. The ratios between the
columns come from the same runs and positions.

Program: `crates/big2/src/history.rs`, `analyze(history=)` and `HistoryWeights` in
`crates/pybind/src/lib.rs`, harness step `history` in `crates/search-wasm`, driver
`experiments/history_cheap.py` (`time`, `b302`, `report`); data `runs/p6_cheap/`. Cost about
2.5 thread-hours, run directly (no queue job, no GPU). No paid API spend.

## 9. Resampled history search (plan Task 61)

**What changed.** `big2_big2::history::Resample` (on `HistoryWeights`; Python
`HistoryWeights(net, seat, resample=True)`). When the deals are drawn (more than
`history_max_deals`), the drawn set is improved in rounds: every deal more than e^-5 below the
likeliest is replaced (once none is, the least likely quarter) by a variation of a deal drawn in
proportion to its weight (one free card of each of two opponents traded: hand sizes and known
cards stay); the new deals are weighed against the history exactly as before; rounds stop at an
effective sample size of 100, when a round adds less than 1 % to the set's total weight, or after
20 rounds or 100,000 network calls. The deals stay distinct and each keeps its exact history
weight, so the belief is the listing restricted to the deals found (no importance correction is
needed), and a set that keeps every deal is the listing unchanged. Population 512 deals; listing
only up to 512 deals (so resampling replaces the listing at 13-16 and the blind draws at 17+). The
drawn set carries to the next decision (Task 60) and is resampled again there; weighing ahead
(`prepare`) resamples between turns too. Tests: Rust
`resampled_deals_stay_legal_distinct_and_exactly_weighed`,
`resampling_a_listing_that_keeps_every_deal_changes_nothing`; Python
`test_resampled_weights_report_and_match_the_listing`.

**Settings.** Target ESS 100: a mean over 100 effective deals has a tenth of the deal-to-deal
spread as its error, below what 2,000 simulations leave anyway. Where every deal can be listed,
the history itself leaves a median ESS of only about 15 at 13-16 and 29 at 17-20 (the posterior
is that narrow), so there the target is out of reach and the 1 % gain stop ends the rounds
(median 3 rounds at 13-16, 5 at 17-20); 21-24 reaches it (median 7 rounds). Chosen on 24
positions of 17-20 (weights only, ESS median): blind 2,048 draws 11; 512 resampled, drop below
e^-10: 52, e^-5: 83, e^-3: 61; at e^-10, two cards traded: 35, 1,024 deals: 82 at 1.7 times the
time; at e^-5, 40 rounds: 87.

**Accuracy at 13-16** (Task 56's grader: PUCT-2000 per option, root fixed, same seed, exact
endgame at 12 or fewer hidden cards; one weights object a decision shared by its searches; Task
54's 300 positions and exact answers; "listing" is §5):

| spots | n | grader | right move | mean loss | EV error (mean) | EV error (mean abs) | same move as listing | abs EV gap to listing | s a decision (median / mean) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| all | 300 | listing | 86.7 % | 0.07 ± 0.05 | +0.10 ± 0.14 | 0.60 |  |  | 4.26 / 6.39 |
| all | 300 | resample | 86.0 % | 0.06 ± 0.05 | +0.09 ± 0.13 | 0.56 | 94.0 % | 0.12 | 0.80 / 1.07 |
| split does not matter (A) | 68 | listing | 98.5 % | 0.00 ± 0.00 | -0.02 ± 0.15 | 0.25 |  |  | 2.33 / 5.59 |
| split does not matter (A) | 68 | resample | 98.5 % | 0.00 ± 0.00 | -0.01 ± 0.15 | 0.26 | 98.5 % | 0.01 | 0.43 / 0.80 |
| split matters (C) | 206 | listing | 81.1 % | 0.10 ± 0.07 | +0.15 ± 0.19 | 0.76 |  |  | 4.25 / 5.82 |
| split matters (C) | 206 | resample | 80.1 % | 0.09 ± 0.07 | +0.14 ± 0.18 | 0.71 | 92.7 % | 0.16 | 0.87 / 1.07 |
| drawn (more than 512 deals) | 208 | listing | 85.1 % | 0.05 ± 0.03 | +0.08 ± 0.14 | 0.57 |  |  | 5.86 / 8.54 |
| drawn (more than 512 deals) | 208 | resample | 84.1 % | 0.05 ± 0.03 | +0.07 ± 0.12 | 0.51 | 91.3 % | 0.17 | 1.16 / 1.38 |

Resampling scores as the full listing: the right-move rate and the loss are level, the EV error
is the same or a little smaller (mean abs 0.56 against 0.60), and the pick is the listing's on
94 % of positions (the EV within 0.12 a position on average). Times in this table are the grader's
(§5 rebuilt the weights for each option); the move times are below.

**Stability at 17+** (one PUCT-2000 search a seed, 5 seeds, 40 positions a band; "blind" = today
above 200,000 deals: 2,048 uniform draws; c1024 / c4096 = 1,024 / 4,096 draws, c1024 about the
resampled time; "listing" = today's 17-20 search, every deal listed where there are at most
200,000; seconds are Python runs, 8 at once on a busy PC):

| cards left | method | positions | EV sd over seeds (median / mean) | best move same on all seeds | modal move share | ESS (median) | s a move (median / p90) |
|---|---|---:|---:|---:|---:|---:|---:|
| 17-20 | blind-c1024 | 40 | 0.38 / 0.80 | 95 % | 98 % | 6.1 | 1.92 / 3.29 |
| 17-20 | blind-c4096 | 40 | 0.25 / 0.45 | 98 % | 99 % | 17.1 | 4.06 / 8.39 |
| 17-20 | blind | 40 | 0.24 / 0.56 | 95 % | 99 % | 8.8 | 2.91 / 5.33 |
| 17-20 | listing | 40 | 0.15 / 0.27 | 98 % | 99 % | 28.2 | 3.26 / 16.51 |
| 17-20 | resample | 40 | 0.12 / 0.24 | 98 % | 99 % | 72.9 | 2.18 / 3.82 |
| 21-24 | blind-c1024 | 40 | 1.20 / 1.67 | 90 % | 98 % | 4.4 | 3.33 / 5.37 |
| 21-24 | blind-c4096 | 40 | 0.83 / 1.08 | 98 % | 99 % | 8.1 | 10.70 / 19.05 |
| 21-24 | blind | 40 | 1.31 / 1.53 | 90 % | 98 % | 5.7 | 6.55 / 10.93 |
| 21-24 | resample | 40 | 0.41 / 0.88 | 95 % | 98 % | 104.0 | 4.04 / 7.56 |

On the 31 positions of 17-20 that can be listed (the exact history posterior), each method's EV
(mean of its 5 seeds) and its most frequent best move against the listing's:

| method | positions | EV gap to listing (mean / mean abs) | same best move as listing |
|---|---:|---:|---:|
| blind-c1024 | 31 | +0.13 / 0.36 | 97 % |
| blind-c4096 | 31 | +0.15 / 0.26 | 97 % |
| blind | 31 | +0.22 / 0.37 | 97 % |
| resample | 31 | +0.06 / 0.16 | 97 % |

At equal time the resampled search's EV moves half as much from seed to seed as blind draws at
17-20 (sd 0.12 against 0.24-0.38) and a third as much at 21-24 (0.41 against 1.20-1.31); even 4,096
blind draws at twice the time stay behind. Its EV is closer to the listing's (mean abs gap 0.16
against 0.26-0.37). The best move barely moves with any method (95-98 % of positions pick the same
move on all seeds).

**Time a move** (as §8: one thread a position; PC native 40 positions a band, Node WebAssembly
12 a band; phone = 3 x Node). Today = Task 60's search with weights built
afresh (listing up to 200,000 deals, else 2,048 blind draws); resampled = fresh at the decision,
carried from the seat's last decision, and carried + weighed and resampled ahead at every opponent
turn. Milliseconds, median / p95:

| cards left | where | n | listed today / resampled | ESS today / resampled (median) | weights today | weights resampled | carried | carried + ahead | search | move today | move resampled, carried + ahead | ahead work a deal (largest call) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 13-16 | PC native | 40 | 40 / 13 | 15.6 / 15.4 | 685 / 6,643 | 608 / 2,459 | 17 / 2,053 | 1 / 215 | 72 / 381 | 799 / 7,035 | **99 / 395** | 14,090 (8,329) |
| 13-16 | phone (3 x Node) | 12 | 12 / 2 | 14.1 / 13.8 | 8,548 / 153,199 | 5,797 / 76,762 | 1,236 / 26,307 | 102 / 15,570 | 727 / 4,434 | 8,912 / 268,049 | **1,242 / 17,333** | 201,058 (86,233) |
| 17-20 | PC native | 40 | 31 / 2 | 29.4 / 73.4 | 4,157 / 8,174 | 2,103 / 4,127 | 473 / 2,632 | 51 / 1,503 | 263 / 535 | 4,561 / 8,398 | **372 / 1,838** | 11,721 (9,280) |
| 17-20 | phone (3 x Node) | 12 | 10 / 0 | 34.5 / 78.3 | 24,617 / 144,997 | 14,973 / 31,109 | 1,748 / 13,179 | 360 / 8,505 | 2,082 / 4,242 | 25,704 / 259,810 | **2,558 / 8,509** | 86,018 (44,866) |
| 21-24 | PC native | 40 | 6 / 0 | 6.3 / 102.6 | 5,627 / 10,646 | 3,456 / 7,372 | 1,209 / 4,892 | 454 / 2,817 | 314 / 555 | 5,832 / 11,017 | **665 / 3,250** | 8,136 (8,558) |
| 21-24 | phone (3 x Node) | 12 | 2 / 0 | 10.1 / 109.2 | 48,296 / 264,029 | 31,601 / 48,828 | 19,166 / 44,454 | 9,658 / 31,015 | 1,761 / 3,357 | 49,072 / 406,241 | **12,390 / 32,619** | 92,109 (53,097) |

Reading:
- **At 13-16 resampling costs what the listing does or less** (PC fresh 0.61 s against 0.69 s
  median, p95 2.5 s against 6.6 s): it weighs at most 512 deals plus the variations, where the
  listing weighs up to 200,000. Carried + ahead, the move drops to 0.10 s on the PC and 1.2 s
  on the phone (Task 60's carried + ahead listing: 0.14 s and 2.7 s; today 0.80 s and 8.9 s).
- **At 17+ the resampled set is cheaper than today's weights** (listing where there are at most
  200,000 deals, else 2,048 blind draws; fresh 2.1 / 3.5 s against 4.2 / 5.6 s at 17-20 / 21-24)
  and holds 2.5-16 times the ESS. At 17-20 that is above the listing's own ESS: the set misses
  some of the likeliest deals, yet its EV is the closest to the listing's of all the drawn
  methods (above). Carried + ahead: 0.37 / 0.67 s on the PC, 2.6 / 12.4 s on the phone (today
  4.6 / 5.8 s and 26 / 49 s).
- **Weighing ahead** stays the big cost (8-14 s of PC CPU a deal so far, median; 1.4-3.4
  minutes on the phone), as in §8, and the p95 tails stay long (phone 8.5-33 s a move at 17+).
- Timings ran 6-8 at once on a 16-thread PC shared with other work, as §8.

**Not done.** The plan's optional sampler from "the hour-24 network's guess of the hidden hands":
that network has no hidden-hands output (only the separate belief network, which §5 found worse
than the history weights), so fresh deals stay uniform draws.

Program: `Resample` and `HistoryWeights::resample_move` in `crates/big2/src/history.rs`,
`HistoryWeights(resample=...)` in `crates/pybind/src/lib.rs`, harness step `resample` in
`crates/search-wasm`, driver `experiments/history_resample.py` (`probe`, `accuracy`, `stability`,
`time`, `report` via `history_resample_report.py`); data `runs/p6_resample/`. Cost about
11 thread-hours (most of it the Node timing and the 17+ seeds), run directly (no queue job, no GPU). No paid API spend.
