# Mistakes and their EV distributions per Elo band (plan Tasks 42a, 42)

## 0. Pilot (Task 42a)

Driver `experiments/mine_mistakes.py`, queue script `experiments/mine_mistakes_job.ps1`, tests
`python/tests/test_mine_mistakes.py`. Same-rung deals (all four seats one rung of
`runs/p6_ladder/ladder.json`), bands `net-t4.34` (1096), `easy` (1161), `net-t1` (1230), `net`
(1248); 100 deals per band. Every non-forced decision is searched by the provisional reference
(`netsearch k=8, n=256, depth=full`, widened to every move with prior >= 1 % plus the move
played) and the provisional knee (`k=3, n=64, depth=full`); the knee's pick is scored by the
reference's paired loss. Lines are D102 (0.2 / 0.69 / 2.75 / 6.86) read as upper limits of
great / good / inaccuracy / mistake. A puzzle candidate is a non-flat decision whose played
move lost at least 2.75, whose second-best move also loses at least 2.75 with its lead's 95 %
range above 0; `reasons` are empty (the theme comes from the structural rules of
`skill_for`), and no deeper confirmation solve yet (Task 44 does that).

**Cost, measured on a 1-deal-per-band smoke run (4 workers, one search thread each):**
reference 4.5-5.2 s and knee 0.5-0.9 s per non-forced decision; 42-57 % of decisions forced
(skipped). That is about 140 thread-s a deal, so 400 deals is about 15 thread-h, not the ~3
planned. Task 42 at 300 deals per band for ~6 bands with the deeper reference would be
several times that; its budget needs revisiting (cut deals per band or `n` first).

**Result (job 416, 100 deals per band, 40 min wall on 8 threads; `runs/p6_mistakes_pilot/summary.json`):**

| band (rung Elo) | decisions | forced | flat | played-move loss mean / p50 / p90 / p97 | share above 0.2 / 0.69 / 2.75 / 6.86 | knee picks a different best move | knee mean loss | ref s / knee s per decision |
|---|---|---|---|---|---|---|---|---|
| net-t4.34 (1096) | 5,729 | 46.5 % | 11.6 % | 2.22 / 0.26 / 6.35 / 13.48 | 51.2 / 43.6 / 24.5 / 8.7 % | 26.4 % | 0.218 | 1.65 / 0.23 |
| easy (1161) | 4,249 | 45.1 % | 6.6 % | 2.12 / 0.00 / 5.95 / 15.55 | 40.0 / 33.0 / 19.5 / 8.6 % | 25.3 % | 0.216 | 1.68 / 0.22 |
| net-t1 (1230) | 4,325 | 47.3 % | 9.4 % | 0.64 / 0.00 / 2.07 / 4.50 | 30.0 / 22.2 / 7.2 / 1.2 % | 26.6 % | 0.258 | 1.77 / 0.25 |
| net (1248) | 4,401 | 46.1 % | 9.8 % | 0.45 / 0.00 / 1.32 / 3.51 | 22.9 / 15.6 / 4.5 / 0.7 % | 24.1 % | 0.220 | 1.68 / 0.24 |

(Shares and losses are over non-forced decisions; seconds are per non-forced decision per
search thread.) Cost: the measured 140 thread-s a deal held up at about 1.7 s reference + 0.24 s
knee per labelled decision, so the 400 deals took about 11 thread-h on 8 threads, not the ~3
planned: Task 42 at 300 deals per band for ~6 bands with a deeper reference needs its budget cut
(200 deals per band first, as its notes say). Reading: the knee (k=3, n=64) names a different
best move than the reference on about a quarter of the non-forced decisions but costs only
0.22-0.26 points on average; about 46 % of decisions are forced and 7-12 % flat. The bands order
as expected on played-move loss (the 1096 and 1161 bands lose about 2.1-2.2 points a decision,
the 1230 and 1248 bands 0.45-0.64).

**Puzzle candidates** (`runs/p6_mistakes_pilot/candidates.json`, 60, 15 per band; every one has
theme, the bot's move, its loss and every answer's loss): themes `skill.b2_mixed` 20,
`skill.b2_stop_runner` 11, `skill.b2_singles_order` 11, `skill.saving_twos` 10,
`skill.b2_break_five` 5, `skill.when_to_pass` 3. `runs/` is git-ignored: `candidates.json` and
`summary.json` are committed with `git add -f`; `decisions.jsonl` (13.8 MB) stays in the
`big2-2` worktree's `runs/p6_mistakes_pilot/` and in this one, uncommitted.

## 1. Task 42: method (PUCT-2,000 reference, decisions 0010 and 0011)

- **Reference.** PUCT at 2,000 simulations on the hour-24 network, `c_puct` 2.5 (Task 52 has
  not ticked). Hidden cards come from the phase 3 belief network (`belief="net"`,
  `runs/p6_mistakes/belief-r1.pknn`, 2,048 candidate deals), which reads the play history.
  The exact information-set endgame applies at 12 or fewer hidden cards and 10 or fewer in all
  hands, with deals weighed by the same network. Each move graded gets its own search with the
  root fixed to that move (`analyze(root_move=...)`), with the same seed for each. The moves
  graded are those with prior at least 1 %, the top 8 by prior, and the move played. Loss =
  EV(best) - EV(move); loss SE = `hypot(se_best, se_move)`. `flat` = every move's loss is below
  0.2 or its 95 % range covers 0. There is no knee scoring (decision 0010).
- **Bands.** Every rung of Task 40's ladder except `random`, each table being four seats of
  one rung: `net-t4.34` (1096), `easy` (1161), `medium` (1200), `hard` (1222), `net-t1` (1230),
  `expert` (1236), `net` (1248).
- **File.** `runs/p6_mistakes/decisions-<band>.jsonl` uses the plan's shape (`game`, `deal_id`,
  `seat`, `band`, `rung_elo`, `position`, `legal_count`, `moves` = `[{action, ev, se, prior,
  loss, loss_se, rung_prob}]` best first, `played`, `loss`, `loss_se`, `forced`, `flat`,
  `reference`, `seed`). It also carries `turn`, `best`, `exact` and `seconds`, and the deal's
  full action history (`history`) on the deal's first line. `rung_prob` is exact for the
  network-prior rungs and is the network prior at τ = 1 for the others (`rung_prob_kind`).
- **Checks.** One decision in 20 is labelled again with a new seed (`repeat`) and with
  `belief="rules"` (`rules`); the report gives the share whose D102 word stays the same.
- **Cost.** A root-fixed search takes 0.17-0.34 s on one thread while the queue's other jobs
  run, so one graded decision is about 1.2-2.1 s. A deal is 27-89 s with labelling (about 60 s
  on average), so 7 bands x 300 deals is about 35 thread-h.

### 1.1 The 36 review puzzles regraded (hk-games review 2026-11-27)

`runs/p6_mistakes/review36-regraded.json` (`mine_mistakes.py review36`). Each puzzle's source
position was replayed from its deal with the full history, and every answer was graded by the
reference above.

- **B3-02** (deal 5574300040, turn 41; to beat 10♠, player 4 holds 4♠ A♠): J♣ stays best. Q♥
  loses 12.5 ± 0.5 points (was 19.0) and pass loses 7.6 (was 8.5); both are still blunders.
  Over 6 seeds Q♥'s loss ranged 11.6-14.7 at 2,048 belief candidates, and 8.4-16.2 at the
  default 256.
- **Best answer changes** in 8 of 36: B1-06, B1-09, B3-05, B3-08, B4-01, B4-05, B4-06, B4-09.
- **The bot's move is no longer a mistake** (loss under the 2.75 inaccuracy line) in 6:
  B3-07, B3-08, B4-01, B4-05, B4-06, B4-09. Under this reference these are not puzzles.
- **Grade words** change for 46 of the 194 answers. The reference's best move is always among
  the listed answers.
- **None used the exact endgame:** each puzzle has more than 10 cards in all hands.

### 1.2 The 36 review puzzles regraded with hour 36 and history search (Task 62, job 504)

`docs/study-results/review36-h36-history.json` (also `runs/p6_mistakes/`; `experiments/review36_h36.py`,
cpu job 504, 52 s wall on 8 threads). Same puzzles, positions, listed answers and seeds as §1.1,
same grader (`mine_mistakes.label_puct`: PUCT-2000 per answer with the root fixed, c_puct 2.5,
exact endgame at 12 or fewer hidden cards), with three changes: the hour-36 self-play network
(`runs/selfplay_luck/hour_36.pt`, exported with `big2 rl export` to
`runs/p6_net/selfplay-h36.pknn`) for priors, search and the history rule; `belief="history"` in
place of the belief network; the seat's `HistoryWeights` carried through the deal (`prepare` at
each of its earlier turns, Task 60) and resampled as Task 61 tested it (512 deals, every deal
listed when there are at most 512, else drawn and resampled to an ESS of 100, drop below e^-5, one
card traded). Every puzzle has 16 or more cards left: B1-07 listed its deals, the other 35 drew
512; 29 of those already had an ESS of 100 or more, and the 6 below it (B1-04, B2-07, B3-02,
B3-04, B3-08, B4-07; ESS 3-69) ran one resampling round that gained under 1 %, so the history
leaves them that narrow. None reached the exact endgame. File format as §1.1's: `old_*` are the hour-24 regrade (§1.1), `review_*` the
2026-11-27 review page, `new_*` this run. B3-02 ran on 6 seeds (§1.1's seed, then +1 to +5).

| puzzle | cards left | best (hour 24) | best (hour 36 + history) | bot's move | bot loss h24 | bot loss h36 | words changed | puzzle? |
|---|---:|---|---|---|---:|---:|---:|---|
| B1-01 | 36 | 3h 4h 5h 6d 7h | 3h 4h 5h 6d 7h | 4h | 74.9 | 76.1 | 0 of 6 | yes |
| B1-02 | 32 | 2d | 2d | pass | 61.8 | 59.4 | 0 of 2 | yes |
| B1-03 | 52 | 3d 3h 7d 7h 7s | 3d 3h 7d 7h 7s | 3d 5d 7d 9d Ad | 22.7 | 28.0 | 0 of 9 | yes |
| B1-04 | 31 | Td Tc Th | Td Tc Th | Tc | 47.2 | 49.1 | 0 of 8 | yes |
| B1-05 | 37 | 5h | 5h | 2s | 23.7 | 20.4 | 0 of 9 | yes |
| B1-06 | 42 | 6c 6s Jd Jc Jh | **9d** | Jd Jc | 25.2 | 16.0 | 6 of 9 | yes |
| B1-07 | 16 | Kd | Kd | pass | 36.3 | 33.9 | 0 of 2 | yes |
| B1-08 | 33 | Jc Js | Jc Js | pass | 23.5 | 19.4 | 0 of 2 | yes |
| B1-09 | 42 | Tc Th 2d 2h 2s | Tc Th 2d 2h 2s | 9c 9h 2d 2h 2s | 3.7 | 0.7 | 4 of 5 | **stops** |
| B2-01 | 42 | Jc Jh Js | Jc Jh Js | Jh Js | 121.9 | 127.9 | 0 of 7 | yes |
| B2-02 | 47 | Jc Jh Js | Jc Jh Js | 3h Th Qh Ah 2h | 87.6 | 8.5 | 0 of 8 | yes |
| B2-03 | 36 | Qc Qh Qs | Qc Qh Qs | 3s 4d 5s 6c 7s | 54.0 | 58.2 | 0 of 8 | yes |
| B2-04 | 38 | 2d | 2d | 5c 6c 7c 9c 2c | 54.3 | 0.1 | 1 of 8 | **stops** |
| B2-05 | 44 | Jc Jh | Jc Jh | 6d 7h 8d 9h Tc | 54.0 | 63.9 | 0 of 8 | yes |
| B2-06 | 37 | 3h 5h 6h 8h Th | 3h 5h 6h 8h Th | 3h 4h 5h As 2s | 20.6 | 27.5 | 1 of 9 | yes |
| B2-07 | 24 | Kd Kc | Kd Kc | pass | 39.0 | 44.7 | 0 of 2 | yes |
| B2-08 | 37 | 3c 7c 8c Kc Ac | 3c 7c 8c Kc Ac | 3c 4d 5d Ad 2d | 19.4 | 18.9 | 1 of 9 | yes |
| B2-09 | 52 | 3d 4d 6d Td Qd | 3d 4d 6d Td Qd | 3d 3c | 16.4 | 12.5 | 0 of 3 | yes |
| B3-01 | 42 | Jd Js | Jd Js | 6c | 12.5 | 13.1 | 0 of 8 | yes |
| B3-02 | 20 | Jc | **Qh** | Qh | 12.5 | 0.0 | 2 of 3 | **stops** |
| B3-03 | 26 | pass | pass | 2s | 7.5 | 21.1 | 0 of 2 | yes |
| B3-04 | 24 | pass | pass | As | 8.2 | 12.5 | 0 of 2 | yes |
| B3-05 | 52 | 3d Ad Ac Ah As | 3d Ad Ac Ah As | 3d 3h | 8.8 | 7.7 | 2 of 7 | yes |
| B3-06 | 22 | Kc | **Ac** | pass | 4.2 | 4.6 | 2 of 3 | yes |
| B3-07 | 47 | 2c | 2c | Kd | 0.1 | 15.0 | 4 of 5 | **becomes** |
| B3-08 | 34 | 2h | 2h | 2h | 0.0 | 0.0 | 1 of 2 | no |
| B3-09 | 32 | 3c 4c 5c 6c Tc | 3c 4c 5c 6c Tc | 4c 5c 6c Tc Jc | 4.2 | 8.8 | 10 of 11 | yes |
| B4-01 | 45 | 2s | 2s | 2s | 0.0 | 0.0 | 0 of 2 | no |
| B4-02 | 46 | Ah | Ah | pass | 6.5 | 8.6 | 3 of 4 | yes |
| B4-03 | 46 | 2s | 2s | pass | 13.1 | 14.1 | 0 of 5 | yes |
| B4-04 | 42 | 2s | 2s | pass | 13.9 | 36.8 | 0 of 2 | yes |
| B4-05 | 27 | 2c | 2c | 2c | 0.0 | 0.0 | 0 of 2 | no |
| B4-06 | 40 | 3c 3h Ad Ac Ah | 3c 3h Ad Ac Ah | 3c 3h Ad Ac Ah | 0.0 | 0.0 | 0 of 8 | no |
| B4-07 | 16 | pass | **Kh** | Kh | 6.2 | 0.0 | 2 of 2 | **stops** |
| B4-08 | 30 | Tc Ts | Tc Ts | 4d 4s | 11.9 | 9.0 | 0 of 8 | yes |
| B4-09 | 22 | Kc | Kc | Kh | 0.3 | 0.1 | 0 of 4 | no |

"Puzzle?" uses §1.1's rule: a puzzle while the bot's move loses at least 2.75 points.

- **B3-02** (deal 5574300040, turn 41, 20 cards left): **Q♥ is now best**, J♣ loses 0.96,
  pass 6.96 (hour 24 + belief network: J♣ best, Q♥ 12.55, pass 7.56). Over 6 seeds the losses
  move by under 0.02. This agrees with the exact answer of Task 53 (Q♥ -39 vs J♣ -40, history
  weighted; `docs/study-results/b3-02-exact.md`) and with Brian's reading. The history leaves an
  ESS of only 2.7 here (9 deals carry 90 % in Task 53), so the seeds agree because the belief is
  narrow, not because the search is long. Q♥ was the bot's move, so B3-02 stops being a puzzle.
- **Best answer changes in 4 of 36:** B1-06 (6♣ 6♠ J♦ J♣ J♥ → 9♦; the old best loses 0.80 ± 0.52,
  inside noise), B3-02 (J♣ → Q♥), B3-06 (K♣ → A♣, K♣ loses 3.06 ± 0.31), B4-07 (pass → K♥, pass loses
  2.34 ± 0.15). The best move is always among the listed answers.
- **Stop being puzzles (4):** B1-09 (3.7 → 0.7), B2-04 (the flush 5♣ 6♣ 7♣ 9♣ 2♣: 54.3 → 0.15 ± 0.08),
  B3-02, B4-07. **Become a puzzle (1):** B3-07 (K♦: 0.1 → 15.0 ± 0.9). Puzzles: 30 → 27.
- **Large moves in the bot's loss** otherwise: B2-02 (flush 3♥ T♥ Q♥ A♥ 2♥: 87.6 → 8.5 ± 0.8, still
  a puzzle), B4-04 (pass: 13.9 → 36.8), B3-03 (2♠: 7.5 → 21.1). Flushes held back early score far
  better under hour 36 with the history belief; each figure is one seed with the standard errors
  in the file (0.1-0.9), so these are network and belief changes, not search noise.
- **Grade words** change for 39 of 194 answers against the hour-24 regrade (8 to or from "best", the
  rest by losses crossing a D102 line).
- **Cost:** 2.1 s a puzzle median on one thread (one seed), 42 s for B3-02's 6 seeds.

## 2. Task 42: losses per band (jobs 439, 440, 441)

Seven bands, 300 same-rung deals each, every decision labelled by the §1 reference
(`runs/p6_mistakes/decisions-<band>.jsonl`, `report.md`, `table.json`). Every line passes
`mine_mistakes.validate42`, every deal's history is stored once, and every graded option carries
`rung_prob`. "Graded" = neither forced nor flat. Losses are in points, against the reference's best.

| band (rung Elo) | deals | decisions | forced | flat | graded | loss mean / p50 / p75 / p90 / p97 / p99 | share above 0.2 / 0.69 / 2.75 / 6.86 | same word: new seed / rules belief |
|---|---|---|---|---|---|---|---|---|
| net-t4.34 (1096) | 300 | 16,952 | 47.1 % | 3.2 % | 8,689 | 1.92 / 0.27 / 2.25 / 5.67 / 11.40 / 18.49 | 51.5 % / 42.2 % / 21.5 % / 7.4 % | 82.3 % (424) / 80.9 % (424) |
| easy (1161) | 300 | 13,159 | 46.4 % | 2.7 % | 6,858 | 1.49 / 0.00 / 1.27 / 4.39 / 9.84 / 19.70 | 40.0 % / 31.1 % / 15.5 % / 5.3 % | 86.3 % (350) / 83.1 % (350) |
| medium (1200) | 300 | 13,844 | 43.0 % | 2.9 % | 7,663 | 1.47 / 0.06 / 1.64 / 4.29 / 9.73 / 15.74 | 45.3 % / 36.1 % / 16.5 % / 5.4 % | 82.1 % (368) / 79.9 % (368) |
| hard (1222) | 300 | 13,096 | 41.5 % | 3.0 % | 7,435 | 1.33 / 0.00 / 1.25 / 4.01 / 9.21 / 14.82 | 40.8 % / 31.9 % / 14.8 % / 4.9 % | 83.5 % (399) / 81.2 % (399) |
| net-t1 (1230) | 300 | 13,472 | 47.3 % | 2.9 % | 6,889 | 1.00 / 0.00 / 0.74 / 2.92 / 7.75 / 13.49 | 34.2 % / 25.7 % / 10.6 % / 3.6 % | 88.1 % (369) / 82.9 % (369) |
| expert (1236) | 300 | 12,543 | 43.6 % | 2.2 % | 6,922 | 1.02 / 0.00 / 0.91 / 3.45 / 7.02 / 11.40 | 35.2 % / 27.5 % / 12.5 % / 3.2 % | 84.4 % (378) / 81.2 % (378) |
| net (1248) | 300 | 13,138 | 46.1 % | 3.0 % | 6,875 | 0.89 / 0.00 / 0.51 / 2.72 / 6.99 / 11.96 | 30.4 % / 22.9 % / 9.9 % / 3.1 % | 83.4 % (308) / 85.1 % (308) |

Pooled: the D102 word stays the same with a new seed in 84.2 % of relabelled decisions, and
with `belief="rules"` in 81.9 %. Cost: 1.26 s per graded decision on one thread; the exact
endgame answered 3.0 % of graded decisions. Neither the deal count nor the reference was cut.

- **Losses fall with rung Elo.** Mean loss goes from 1.92 (net-t4.34) to 0.89 (net), and the
  share above the 2.75 inaccuracy line from 21.5 % to 9.9 %. The order breaks only where the
  ladder's own Elo gaps are inside its noise: `easy` vs `medium` (1.49 vs 1.47 mean, but medium
  has more losses above 0.2) and `net-t1` vs `expert` (1.00 vs 1.02).
- **About 45 % of decisions are forced** (only one legal move, mostly pass) and 2-3 % are
  flat. Task 43's trivial rule removes roughly half of all decisions.
- **Even the top rung loses more than 2.75 points on about 10 % of graded decisions** under
  D102. That points to D102's lines being too tight for this reference; Task 43 fits new ones.
- **Repeatability is about 84 %.** One graded decision in six changes its D102 word on a new
  seed: the reference's own noise moves losses near a line across it. The rules-belief check changes the word in 18 %, only slightly
  more than reseeding does, so the history-aware belief moves single grades but not the band
  distributions much.
- **B3-02** is not in these deals. §1.1 stands: J♣ best, Q♥ loses 12.5.
- **Re-grade?** Task 52 kept `c_puct` 2.5, the weight used here, so it gives no reason to
  re-grade. Task 51 has not reported yet.

Histograms (loss of the move played, share of graded decisions, bins split at the D102 lines):

![net-t4.34](../img/mistakes/hist-net-t4.34.png)
![easy](../img/mistakes/hist-easy.png)
![medium](../img/mistakes/hist-medium.png)
![hard](../img/mistakes/hist-hard.png)
![net-t1](../img/mistakes/hist-net-t1.png)
![expert](../img/mistakes/hist-expert.png)
![net](../img/mistakes/hist-net.png)

## 3. Task 49: sharp-decision pass rate

Run on Task 42's relabel (`experiments/sharp_pass.py`; 7 bands x 300 same-rung deals x 4 seats,
reference of §1; this replaces the 4-band, 100-deal pilot of §0). A decision is **sharp** when it
is not forced, not flat, and the second-best graded move loses at least 2.75 (D102's inaccuracy
line; Task 43 may move it). A deal-seat **passes** with at least 3 sharp decisions.

| band (rung Elo) | deal-seats | sharp decisions | seats with >=1 / >=2 sharp | **pass (>=3)** | pass rate | >=4 / >=5 | deals with a passing seat | passing seats, at most 2 per deal |
|---|---|---|---|---|---|---|---|---|
| net-t4.34 (1096) | 1,200 | 2,447 | 1,001 / 692 | **414** | 34.5 % | 216 / 84 | 255 | 375 |
| easy (1161) | 1,200 | 1,887 | 930 / 544 | **262** | 21.8 % | 99 / 37 | 182 | 248 |
| medium (1200) | 1,200 | 2,090 | 960 / 586 | **308** | 25.7 % | 141 / 67 | 211 | 291 |
| hard (1222) | 1,200 | 2,139 | 950 / 582 | **306** | 25.5 % | 154 / 76 | 212 | 291 |
| net-t1 (1230) | 1,200 | 2,082 | 953 / 596 | **302** | 25.2 % | 147 / 56 | 210 | 289 |
| expert (1236) | 1,200 | 1,962 | 917 / 563 | **281** | 23.4 % | 125 / 52 | 191 | 258 |
| net (1248) | 1,200 | 2,127 | 950 / 594 | **312** | 26.0 % | 155 / 76 | 214 | 294 |
| **all** | 8,400 | 14,734 | 6,661 / 4,157 | **2,185** | 26.0 % | 1,037 / 448 | 1,475 | **2,046** |

- **Projection to 300 deals a band: it is the measurement.** Task 42 already has 300 deals a
  band, so no scaling is needed: 2,185 deal-seats pass (2,046 when at most 2 seats per deal are
  kept, the sharp rule of Task E10), against the bar of 2,000. The bar is met, with only 2.3 %
  to spare on the capped count.
- **Per band the bar of 150 is met everywhere**: the lowest band (`easy`, 248 capped) has 1.65 times it.
  The share of passing seats is 22-35 %, highest in the weakest band.
- **Little headroom.** Task 50 will drop some of these (theme coverage needs 30 a theme on the
  headline decision, and positions must give a clean tree). If it cuts more than about 2 % of the
  capped count, 2,000 is missed: plan 100 more deals a band as a reserve (7 x 100 deals at about
  60 s a deal = 11.7 thread-h), rather than lowering the bar.
- Grade noise (§2: 84 % repeatability) moves some seats across the line; the count is stable to
  a few percent, not to the exact seat.

## 4. Task 50: branch exploration (jobs 444-447)

Driver `experiments/branch_explore.py`, explorer `python/big2/teach/grading/branches.py`
(game-agnostic), queue script `experiments/branch_explore_job.ps1`.

- **Deal-seats.** §3's rule: 2,046 (at most 2 a deal).
- **Stand-in player.** The band rung's own move probabilities over every legal move: exact
  for `net-t4.34` and `net-t1` (softmax of log prior / τ); the network prior at τ = 1 for
  the search rungs and for `net` (τ = 0 would be deterministic, so the main line alone
  would cover everything; orchestrator's call, 2026-11-28).
- **Growing the tree.** First the main line (the source deal; its grades are §2's, they
  count toward the cap). Then, best first, the unexplored own move with the highest path
  probability is played. The band's bots answer it (a fresh agent seeded from the deal seed,
  seat and number of actions, so a branch replays from its history alone) up to the seat's
  next decision, which is graded by §1's reference. Forced decisions are free and outside
  the cap. The run stops at 90 % coverage or at the cap.
- **Coverage.** The probability that a stand-in player's whole path, from the seat's first
  decision to the deal's end, meets only graded decisions. The order does not depend on
  the cap, so the pilot at cap 80 also gives caps 20 and 40 (its prefix).
- **File.** `runs/p6_branches/<run>/trees.jsonl`, one deal-seat a line: `coverage`,
  `coverage_main`, `curve` (graded, coverage), `graded`, `seconds`, and `nodes` keyed by
  hk-games `deal_puzzles.history_hash` (checked equal on a real tree). Each node holds
  `turn`, `history`, `path_p`, `main_line`, `children` (own move -> key or `end`),
  `trivial`, `theme` (the existing tagger), `exact`, `elo: null` (Task 44 fits it,
  orchestrator's call 2026-11-28), and `options` (app action, `loss`, `loss_se`, `grade`
  under D102, `ev`, `se`, `prior`, `rung_prob` of the stand-in, `rung_probs` for τ 4.34 and 1).
- **Smoke** (2 deal-seats, cap 12): 1.5 s a new grade on one thread. The `expert` band's
  bots took about 6 s a deal-seat. The `expert` seat went from 0.3 % coverage on the main
  line (its bot took a 1 %-prior move early) to 62 % at 9 grades. The `net-t4.34` seat
  stayed at 0 %: at τ 4.34 the stand-in is close to uniform over dozens of legal moves, so
  that band cannot reach 90 % at any practical cap.
- **Jobs** (cpu, run from the big2-2 worktree): 444 pilot (100 deal-seats, cap 80), 445 its report
  (`runs/p6_branches/pilot/report.md`), 446 full run at cap 40, 447 its report.

### Pilot (job 444: 100 deal-seats, cap 80; report job 445)

Coverage a deal-seat: mean / 10th percentile / share reaching 90 % / mean graded decisions.
Caps 20 and 40 are prefixes of the cap-80 run.

| band | deal-seats | main line: coverage / graded | cap 20 | cap 40 | cap 80 | s a deal-seat (bots) |
|---|---|---|---|---|---|---|
| net-t4.34 | 15 | 0.2 % / 8.5 | 2.4 % / 0.0 % / 0.0 % / 20.0 | 3.3 % / 0.0 % / 0.0 % / 40.0 | 5.3 % / 0.0 % / 0.0 % / 80.0 | 87 (0) |
| easy | 15 | 3.6 % / 7.6 | 32.4 % / 0.0 % / 0.0 % / 20.0 | 52.3 % / 13.9 % / 0.0 % / 38.7 | 63.8 % / 22.9 % / 0.0 % / 70.7 | 56 (0) |
| medium | 14 | 1.0 % / 8.1 | 34.1 % / 0.0 % / 0.0 % / 18.0 | 54.3 % / 6.7 % / 0.0 % / 32.7 | 62.0 % / 6.7 % / 0.0 % / 55.6 | 42 (1) |
| hard | 14 | 5.2 % / 9.9 | 28.1 % / 0.0 % / 0.0 % / 18.7 | 49.9 % / 15.7 % / 0.0 % / 35.9 | 64.8 % / 43.1 % / 0.0 % / 68.8 | 57 (1) |
| net-t1 | 14 | 11.9 % / 8.5 | 38.0 % / 0.3 % / 0.0 % / 19.4 | 54.4 % / 6.4 % / 0.0 % / 36.1 | 68.0 % / 20.5 % / 0.0 % / 64.9 | 45 (0) |
| expert | 14 | 17.4 % / 6.9 | 43.5 % / 0.1 % / 0.0 % / 17.6 | 49.8 % / 4.4 % / 0.0 % / 29.1 | 55.6 % / 7.7 % / 0.0 % / 46.6 | 57 (17) |
| net | 14 | 29.5 % / 7.9 | 37.7 % / 1.9 % / 21.4 % / 16.6 | 51.9 % / 2.9 % / 21.4 % / 32.3 | 61.5 % / 13.2 % / 21.4 % / 61.4 | 46 (0) |
| all | 100 | 9.7 % / 8.2 | 30.6 % / 0.0 % / 3.0 % / 18.6 | 44.8 % / 0.0 % / 3.0 % / 35.1 | 54.0 % / 2.4 % / 3.0 % / 64.2 | 56 (3) |

Invalid trees 0; 0.95 s a new grade.

**Cap: 40.** 90 % coverage is out of reach at any of the three caps (3 % of deal-seats reach
it, all in bands where the main line alone nearly covers). Each doubling buys less: mean
coverage 31 % -> 45 % (cap 20 -> 40, +14 points) -> 54 % (cap 80, +9 points for twice the
grades). At 40 every band but `net-t4.34` covers about half of a bracket player's paths;
`net-t4.34` (τ 4.34, near uniform over dozens of moves) stays under 10 % at any cap.

### Full run (job 446: 2,046 deal-seats, cap 40; report job 447)

| band | deal-seats | main line: coverage / graded | cap 40: mean / p10 / >= 90 % / graded | s a deal-seat (bots) |
|---|---|---|---|---|
| net-t4.34 | 375 | 0.6 % / 9.2 | 7.4 % / 0.0 % / 0.0 % / 40.0 | 42 (0) |
| easy | 248 | 4.6 % / 7.4 | 52.4 % / 7.1 % / 0.8 % / 35.5 | 26 (0) |
| medium | 291 | 6.2 % / 8.4 | 49.5 % / 4.8 % / 2.1 % / 35.0 | 27 (0) |
| hard | 291 | 5.9 % / 8.6 | 55.5 % / 12.5 % / 0.7 % / 34.6 | 29 (1) |
| net-t1 | 289 | 13.9 % / 7.8 | 53.7 % / 8.0 % / 1.0 % / 34.5 | 25 (0) |
| expert | 258 | 8.9 % / 7.6 | 56.6 % / 10.4 % / 1.9 % / 33.6 | 33 (10) |
| net | 294 | 21.7 % / 8.0 | 54.0 % / 9.8 % / 1.7 % / 35.9 | 27 (0) |
| all | 2,046 | 8.6 % / 8.2 | 45.1 % / 0.0 % / 1.1 % / 35.8 | 30 (1) |

At cap 20 (prefix) the bands sit at 31-39 % (net-t4.34 4.4 %). `trees.jsonl`: 2,046 lines,
one per (band, deal, seat), 126,563 nodes, every tree passes `validate_tree`. 1.05 s a new
grade; the run took 2.2 h on 8 threads (17 thread-hours, under the 75 estimated: about 28
new grades a deal-seat, not 40, since main-line grades are reused and forced decisions are free).
The file lives in the big2-2 worktree's `runs/p6_branches/full/` and is copied to the
big2-workers worktree (gitignored, 152 MB). Task 44 fits `elo` on its nodes.

## 5. Task 63: the mistakes regraded with hour 36 and history search (job 505)

Same 7 bands x 300 deals and same played moves as §2, every decision relabelled with Task 62's
grader: hour-36 network (`runs/p6_net/selfplay-h36.pknn`), PUCT-2,000 per option with the root
fixed (c_puct 2.5), `belief="history"` with weights carried through the deal (Task 60) and
resampled from 13 hidden cards up (Task 61), exact endgame at 12 or fewer hidden cards.
Files: `runs/p6_mistakes/decisions-<band>-h36.jsonl` (Task 42's format, old labels as `old_*`),
`report-h36.md`, `table-h36.json` (gitignored). Every line passes `mine_mistakes.validate42`
(the `invalid` column). Figures in brackets are §2's (hour 24, belief net).

| band (rung Elo) | deals | decisions | invalid | forced | flat (Task 42) | mean loss (Task 42) | above 2.75 (Task 42) | grade word changed | best move changed | same word, new seed | thread-h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| net-t4.34 (1096) | 300 | 16,952 | 0 | 47.1 % | 3.2 % (3.2 %) | 2.51 (1.92) | 26.2 % (21.5 %) | 3,464 of 8,972 (38.6 %) | 3,111 (34.7 %) | 80.0 % (424) | 4.5 |
| easy (1161) | 300 | 13,159 | 0 | 46.4 % | 2.4 % (2.7 %) | 1.85 (1.49) | 18.5 % (15.5 %) | 2,317 of 7,050 (32.9 %) | 2,404 (34.1 %) | 83.4 % (350) | 4.8 |
| medium (1200) | 300 | 13,844 | 0 | 43.0 % | 2.4 % (2.9 %) | 1.84 (1.47) | 20.1 % (16.5 %) | 2,933 of 7,892 (37.2 %) | 2,682 (34.0 %) | 78.8 % (368) | 5.2 |
| hard (1222) | 300 | 13,096 | 0 | 41.5 % | 2.8 % (3.0 %) | 1.72 (1.33) | 18.1 % (14.8 %) | 2,781 of 7,666 (36.3 %) | 2,561 (33.4 %) | 78.7 % (399) | 5.4 |
| net-t1 (1230) | 300 | 13,472 | 0 | 47.3 % | 2.8 % (2.9 %) | 1.29 (1.00) | 14.0 % (10.6 %) | 2,314 of 7,096 (32.6 %) | 2,241 (31.6 %) | 85.6 % (369) | 4.3 |
| expert (1236) | 300 | 12,543 | 0 | 43.6 % | 2.4 % (2.2 %) | 1.33 (1.02) | 14.9 % (12.5 %) | 2,333 of 7,080 (33.0 %) | 2,315 (32.7 %) | 76.5 % (378) | 4.4 |
| net (1248) | 300 | 13,138 | 0 | 46.1 % | 2.7 % (3.0 %) | 1.17 (0.89) | 12.7 % (9.9 %) | 2,196 of 7,084 (31.0 %) | 2,220 (31.3 %) | 82.1 % (308) | 4.5 |

All bands: 96,204 decisions, 52,840 graded, 0 invalid lines; grade word changed on 18,338
(34.7 %), best move changed on 17,534 (33.2 %). Cost: 33.2 thread-hours on 8 threads (4.2 h
wall), 1.53 s a graded decision (estimate was 35-70 thread-h). Mean loss and the share above
2.75 are over graded, non-flat decisions, as in §2.

- **One graded decision in three gets a new best move.** Mostly between near-equal options:
  the grade word changes about as often (34.7 %) as the best move (33.2 %).
- **Losses are 24-31 % higher in every band** (net 0.89 → 1.17, net-t4.34 1.92 → 2.51),
  so the bots' moves look worse to the stronger grader; the band order is the same as §2,
  including the same two near-ties (`easy` / `medium`, `net-t1` / `expert`).
- **Forced and flat shares barely move** (flat 2.4-3.2 %, forced unchanged by definition).
- **Repeatability on a new seed is 76-86 %**, about §2's 82-88 %: the history grader with
  resampling is not noisier per decision than the belief-net grader.
- Task 44 reads these files; its deal part reads Task 63b's rebuilt trees (§6).

## 6. Task 63b: the branch trees regraded with hour 36 and history search (jobs 506, 507)

Task 50's 2,046 deal-seat trees (§4; same deal-seats, branch paths and stand-in moves) with every
node regraded by §5's grader. Main-line nodes take Task 63's labels
(`decisions-<band>-h36.jsonl`); every branch node is graded here with history weights built
along its own path (a `HistoryWeights.copy()` of its parent's; on a 4-tree pilot, 139 nodes,
identical to a full replay from the deal's start). Files: `runs/p6_branches/full/trees-h36.jsonl`
(Task 50's shape, old grades as `old_*`), `report-h36.md`, `report-h36.json` (gitignored).
Every tree passes `branch_explore.validate_tree` (the `invalid` column; checked again
separately after the job). Figures in brackets: of the graded nodes, those on the main line; flat
nodes as Task 50 had them.

| band | trees | invalid | nodes | graded (main line) | flat (Task 50) | best move changed | grade word changed | thread-h |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| net-t4.34 | 375 | 0 | 25,355 | 14,994 (3,443) | 370 (361) | 5,177 (34.5 %) | 30,927 of 66,851 (46.3 %) | 10.8 |
| easy | 248 | 0 | 14,802 | 8,808 (1,846) | 204 (187) | 2,484 (28.2 %) | 14,608 of 36,580 (39.9 %) | 5.5 |
| medium | 291 | 0 | 17,611 | 10,172 (2,445) | 294 (308) | 3,156 (31.0 %) | 18,025 of 41,502 (43.4 %) | 6.2 |
| hard | 291 | 0 | 17,943 | 10,067 (2,494) | 286 (317) | 3,143 (31.2 %) | 17,360 of 40,423 (42.9 %) | 6.3 |
| net-t1 | 289 | 0 | 17,299 | 9,964 (2,252) | 252 (257) | 2,911 (29.2 %) | 16,706 of 40,627 (41.1 %) | 5.2 |
| expert | 258 | 0 | 15,730 | 8,680 (1,948) | 207 (236) | 2,493 (28.7 %) | 14,663 of 35,346 (41.5 %) | 3.5 |
| net | 294 | 0 | 17,823 | 10,546 (2,353) | 303 (320) | 3,088 (29.3 %) | 17,483 of 42,578 (41.1 %) | 3.4 |
| all | 2,046 | 0 | 126,563 | 73,231 (16,781) | 1,916 (1,986) | 22,452 (30.7 %) | 129,772 of 303,907 (42.7 %) | 40.9 |

Graded: non-forced nodes. Grade words are compared per option, on the options both grades list.
Cost: 56,450 new branch-node grades at 2.61 s each, 40.9 thread-hours on 8 threads (job 506
crashed after 96 trees on a chunk-loop bug, fixed; job 507 resumed the other 1,950 in 5.0 h
wall). The estimate was ~155 thread-h: the pilot's ~10 s a node ran beside job 505.

- **Three in ten graded nodes get a new best move** (28-35 % a band), as on the main line
  (§5: 33 %); the weakest band (`net-t4.34`) changes most.
- **Grade words change on 43 % of the options compared**, more than §5's 35 % per decision
  because every option is compared here, not only the bot's move.
- **Flat nodes barely move** (1,916 against 1,986).
- Task 44's deal part reads `trees-h36.jsonl`.

## 7. Task 44: puzzles from the mistakes (jobs 509-511, hour-36 labels)

Deal puzzles (`drills/big2-deals-v1.json.gz`, 11.9 MB; the plain file was 78.1 MB; same compact JSON, no field dropped, gzip level 9; load with gzip then JSON, or split per band if the page prefers): 2,380 deal-seats (3+ sharp decisions, at most 2 seats a
deal), trees from `trees-h36.jsonl` (1,519) and `trees-h36-new.jsonl` (861 new trees, job 509 crashed
on the q-net path after 240, job 511 resumed; 0 invalid).

| band | deal puzzles |
|---|---|
| net-t4.34 | 419 |
| medium | 359 |
| hard | 349 |
| net-t1 | 346 |
| net | 320 |
| expert | 303 |
| easy | 284 |

Every band is over 150. Headline themes: `b2_mixed` 927, `b2_stop_runner` 834, `b2_break_five` 337,
`saving_twos` 134, `b2_singles_order` 106, `when_to_pass` 42. **Shortfall:** `finish_in_two`,
`endgame_counting`, `b2_take_control`, `b2_penalty` have none as a headline (the tagger gives them
on no sharp decision here), so their 30 are not met. Puzzle Elo: logistic slope 0.00976 a point.

Spot puzzles (`drills/big2-puzzles-v2.json`, 4,199): 4,984 candidates solved deeper (2 seeds, 8,000
simulations), 3,990 agree on the best, 3,092 kept as new; old pool of 2,187: keep 1,053, re-answer
54, drop 1,080 (1,107 kept). Bands: net-t4.34 800, medium 536, hard 458, easy 398, expert 319,
net-t1 305, net 276. Themes all at least 30 except `endgame_counting` 23 (7 short). No duplicate
position keys. `pytest python/tests/test_drills.py` and the 22 puzzle tests pass.

## 8. Task 66: every shipped puzzle regraded under the 2026-12-01 rules (jobs 636-638, 包 hour 72)

Rules: the engine defaults after Task 65 (頂大 optional, 包 winner-takes-all from the 上家 with
liability `duty`, A-2-3-4-5 the top straight). Grader: Task 62/63's (PUCT-2000 per option with the
root fixed, c_puct 2.5, history belief carried through the deal and resampled, exact endgame at 12
or fewer hidden cards) with the 包-trained network at hour 72 (`runs/p6_net/selfplay-bao2-h72.pknn`).
`experiments/regrade_bao.py` (stages `review36`, `pool`, `spot`, `trees`, then `build`, `report`);
cpu jobs 636 (review 36, old pool, hand drills; 3 min), 637 (spot puzzles; 1 h), 638 (trees; 7.1 h
wall, 56.9 thread-h); all exit 0. Scope: what ships (orchestrator, option a). No paid API spend.

| set | before | kept | re-answered | dropped | after |
|---|---:|---:|---:|---:|---:|
| deal puzzles | 2,380 | 253 | 1,570 | 557 | 1,823 (refills 0) |
| spot, bot mistakes | 3,092 | 2,245 | 13 | 834 | |
| spot, old pool | 1,107 | 992 | 9 | 106 | |
| spot puzzles, total | 4,199 | 3,237 | 22 | 940 | 3,259 |
| hk-games hand drills | 10 | 4 | 6 | 0 | 10 |

Deal puzzles, per band (every band stays over 150, so no refill from Task 44's spares):

| band | kept | re-answered | dropped | after |
|---|---:|---:|---:|---:|
| net-t4.34 | 29 | 303 | 87 | 332 |
| easy | 31 | 170 | 83 | 201 |
| medium | 53 | 220 | 86 | 273 |
| hard | 35 | 238 | 76 | 273 |
| net-t1 | 25 | 252 | 69 | 277 |
| expert | 42 | 172 | 89 | 214 |
| net | 38 | 215 | 67 | 253 |

- "Re-answered" for a deal puzzle means at least one of its sharp main-line decisions has a new
  best move. Counted per decision, 11,084 of the 15,104 old sharp decisions (73 %) keep their best
  move; 439 re-answered deals differ in one decision only. Dropped deals no longer have 3 sharp
  decisions; none dropped for an illegal main line (100 off-main-line tree nodes became illegal and
  were pruned). 187 surviving deals moved to another 400-point Elo bracket; puzzle-Elo slope 0.00947
  a point (was 0.00976).
- **Opened 頂大 spots:** 711 tree nodes that were forced under the old rules now have options (pass
  or a lower single); 160 are on a main line, 86 have a new best move other than the old forced
  card, 29 are flat. They have no tree children for the new options (the trees were not re-expanded).
  No node became newly forced.
- Deal puzzles' headline themes: `b2_mixed` 719, `b2_stop_runner` 633, `b2_break_five` 250,
  `saving_twos` 102, `b2_singles_order` 87, `when_to_pass` 32; `finish_in_two`,
  `endgame_counting`, `b2_take_control`, `b2_penalty` still have none (as in §7).
- Spot puzzles: 834 bot-mistake spots dropped (668 no longer a clear mistake, 164 where the two
  seeds disagree on the best, 2 illegal under the new rules); old pool: 106 dropped (forced, unclear
  or illegal). Bands: net-t4.34 612, medium 390, hard 336, easy 295, net-t1 216, expert 213, net 196.
  Themes all 30 or more except `endgame_counting` 22 (8 short). No duplicate positions. Every spot
  puzzle now carries the true deal start (`start`, 13 cards a seat) and `history`, and every answer
  an `ev` (hk-games E16 fix); deal-puzzle options carry `ev` too.

hk-games hand drills (`runs/p6_bao72/hand-drills.json`; gap = loss of the second-best move):

| drill | best (old) | best (hour 72, new rules) | gap (old) | gap now (se) | verdict |
|---|---|---|---:|---:|---|
| big2-0001 | pass | Kd | 0.82 | 0.25 (0.05) | re-answer |
| big2-0002 | pass | As | 0.69 | 0.74 (0.07) | re-answer |
| big2-0003 | Tc | Ac | 1.45 | 0.43 (0.14) | re-answer |
| big2-0004 | Kd Ks | 3d 3s | 3.12 | 0.81 (0.07) | re-answer |
| big2-0005 | Ah As | Ah As | 2.4 | 1.01 (0.06) | keep |
| big2-0006 | Jd Js | Jd Js | 7.47 | 8.14 (0.12) | keep |
| big2-0007 | 6c | 7s | 0.81 | 0.56 (0.12) | re-answer |
| big2-0008 | Js | 2d | 1.68 | 0.08 (0.09) | re-answer |
| big2-0009 | 8d 8c | 8d 8c | 5.03 | 5.16 (0.07) | keep |
| big2-0010 | 9c 9s | 9c 9s | 2.33 | 3.97 (0.16) | keep |

big2-0008's gap (0.08, se 0.09) is within noise: it no longer has a clear best move.

The review 36 (`runs/p6_bao72/review36-bao72.md`; "old" = §1.2's hour-36 regrade under the old
rules): the best answer changes in 6 of 36 (B1-09, B2-04, B3-04, B3-08, B4-06, B4-09); B3-04 stops
being a puzzle (bot's loss under 2.75), B3-08 becomes one; 42 of 194 answers change grade word; all
36 replay legally.

Files: `drills/big2-deals-v2.json.gz` (1,823 deal puzzles, 10.8 MB, gzip of compact JSON as v1;
`prev_elo` = v1's Elo) and `drills/big2-puzzles-v3.json` (3,259 spot puzzles, 6.6 MB; `prev_rating`
on re-graded bot-mistake spots). Counts: `runs/p6_bao72/counts.json`.

**Task 66b (2026-12-03): why v2 failed the server replay, and the fix.** The lab deals a seed with
`SmallRng` (`Big2State.new_deal`) but the app engine's `new_game` deals it with `ChaCha8Rng`, so one
seed gives two different deals (same first mover in about 25 % of rows). The deals cannot be redealt
(the trees were graded on the lab's hands), so every row of `drills/big2-deals-v2.json.gz` now also
carries `position.initial_hands` (4 x 13 cards in seat order; added by
`experiments/deals_initial_hands.py write`). All 1,823 rows replay through the engine's `restore`
with those hands (`deals_initial_hands.py verify`, hk-games env). The server's `replay_problem` must
restore from `position.initial_hands` when present instead of `new_game(seed)`.
