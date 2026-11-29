# Expert search budget (Phase 6, Tasks 37-39, 51, 52)

## 0. The self-play network in Rust (Task 37)

Network: `runs/selfplay_luck/hour_24.pt` (Task 36, hour 24; `qnet_v2`, state 512/256, action 128,
head 256), exported with `big2 rl export` to `runs/p6_net/selfplay-h24.pknn` (mixed int8/f16,
1.17 MB, gitignored, not shipped). The self-play trainer's checkpoint keys (`arch`, `model`,
`net_config`, plus `train_config`, `info`) match r3's, so `export.py` needed no mapping.

**Agreement with PyTorch** (`python/tests/test_export.py::test_selfplay_h24_network_in_rust_matches_pytorch`,
1,000 positions from greedy-prior self-play, seed 0, 5.3 legal moves on average):

| measure | result | bar |
|---|---|---|
| Rust prior top move = PyTorch's | 99.8 % | >= 99 % |
| value outputs (each seat's expected cards left), RMS difference | 0.0081 | <= 0.01 |
| per-seat cards-left distribution, L1 mean / p99 / max | 0.0024 / 0.0116 / 0.113 | (info) |

**Speed of one forward pass** (all legal moves of one position, prior and cards-left heads),
1,400 positions (seed 7, after 100 warm-up positions), one thread, this machine, release build:

| where | median ms | 95th percentile ms |
|---|---|---|
| native (`puct_timing` example, step `forward`) | 0.059 | 0.126 |
| Node 22 WebAssembly (`experiments/forward_timing.mjs`) | 0.246 | 0.553 |

WebAssembly is about 4x slower than native. Sources: `runs/p6_net/forward_native.json`, step
`forward 1500 7` of `crates/search-wasm`.

## 1. The depth and budget study: method (Task 39)

Run as queue jobs 409-415 (2026-11-27 to 2026-11-30; the first jobs 391-397 and 402-407 were
cancelled before any ran, while Brian picked the expert network; decision 0007 picked hour 24,
the network this study already used). Outputs `runs/p6_budget/report.md`, `report.json`,
`curve.svg`, `curve.png`; the table, curve and knee are §2-§4. Decision
[0006](../decisions/0006-task-39-budget-study-method.md) records the orchestrator's call to run
the study as planned (about 125 CPU-h) with the assumptions below.

Driver `experiments/expert_search_budget.py` (stages `screen`, `timing`, `finalists`, `confirm`,
`report`), queue script `experiments/expert_search_budget_job.ps1`; timing steps `netsearch` and
`netpuct` in `crates/search-wasm` (the same code natively and in Node WebAssembly, as Task 37's
`forward`).

- **Network**: `runs/p6_net/selfplay-h24.pknn` (§0). **Raw network** = its prior's top move,
  played in Rust from the same file (`netsearch` with `k = 1, n = 1, depth = 0`: one candidate,
  so no play-out can change the move; about 0.15 ms a move natively).
- **Settings (18)**: play-outs (`crates/search/src/netsearch.rs`, rules mask on) from
  `k 3, n 64, depth full`, one knob at a time: `k` in {2, 3, 5, 8}; `n` in {16, 32, 64, 128, 256};
  `depth` in {0, 4, 8, 16, full} plies; `value_mix` 0.5 at depths 8 and 16 (orchestrator,
  2026-11-27; `value_mix` 0 equals `full`). PUCT with the network at {200, 500, 1,000, 2,000}
  simulations, `c_puct` 2.5, no rollout, `belief=rules` (phase 3's settings). A quick check on 40
  positions from the network's own games: PUCT-200 never changed the raw network's move,
  PUCT-2,000 changed 2, `k 3 n 64 full` 13, `k 3 n 64 depth 0` 19; PUCT-200's gain is therefore
  0 by construction.
- **Matches**: every setting against the raw network on the same deals (seed 7, Task 36b's
  deals), lineups `1+3` and `ABAB`, duplicate seats, tiered scoring, last-card duty on, no
  four-card plays. **Gain** = the setting's score minus the raw network's, paired by deal,
  averaged over the two lineups; 95 % bootstrap range over deals. Screen 300 deals per lineup
  (jobs 410, 411; the one-at-a-time grid halves). **Finalists** (job 412): the efficient
  frontier of (native median ms, gain) — no cheaper setting gains at least as much — taking the
  five with the highest gain (filled from the next-best gains if the frontier is short).
  **Confirm** (job 413): finalists at 2,000 deals against the raw network (the screen's 300 are
  reused) and 1,000 deals against the app's `expert` (`ismcts:iterations=10000`, as Task 36b);
  the raw network's own `expert` result is Task 36b's hour-24 row (job 365, same deals, the same
  network in PyTorch) when it exists.
- **Time**: one thread, 300 positions (after 30 warm-up) drawn one per game from games the
  network plays against itself (`network_positions`, seed 7): native (`puct_timing` example,
  job 409, quiet lane) for every setting; Node 20 WebAssembly (`runs/p6_budget/pkg`,
  `experiments/search_budget_timing.mjs`, job 414, quiet lane) for the finalists. **Phone** =
  3 x Node, assumed: hk-games has no phone timing (`docs/bot-speed.md`: a real phone comes with
  Task P2; its browser worker read 123 ms median for the ISMCTS-10,000 `expert` where Node read
  113 ms, so browser and Node are alike). Non-finalists get a phone estimate from native x the
  finalists' median Node/native factor.
- **Knee rule** (orchestrator's default): among settings whose phone 95th percentile is at most
  500 ms for a bot move, the cheapest (native median) whose gain is within 0.2 points a deal of
  the best measured gain or whose 95 % range overlaps the best's. The same rule at 600 ms gives
  the `grade` setting. Gain per doubling of time: the least-squares slope of gain against
  log2(native ms) along the frontier, plus each frontier step's slope.
- **Build note**: `big2._core` with `net_search` was built in the frozen snapshot worktree
  `.worktrees/big2-p6budget` (`maturin build`, the wheel's `_core.pyd` copied in); the jobs'
  `PYTHONPATH` points there, so this worktree's `_core` stays as the Task 36 jobs loaded it.
  First probe on a loaded PC (one GPU and one cpu job running): `k 3 n 64 full` 220 ms median,
  2.4 s p95 a move; `depth 0` 80 / 200 ms, of which the network's 193 forward passes are about
  12 ms — the rest is the rules-mask determinizer (rejection sampling), which sets a floor
  under every shallow setting.

## 2. The table (Task 39, jobs 409-415)

Every setting against the raw hour-24 network on the same deals (seed 7), 1+3 and ABAB,
duplicate seats, paired by deal; gain = points a deal over the raw network, averaged over the
two lineups, 95 % bootstrap range over deals. Screen rows 300 deals a lineup; finalists 2,000.
Time: one thread, 300 positions from the network's own games; native = release build on this
PC, Node = Node 20 WebAssembly (finalists only), phone = 3 x Node (assumed; hk-games has no
phone timing yet). Non-finalists' phone column = native x 12.7 (the finalists' median
Node/native factor 4.23, times 3). The last two columns are 1,000 deals a lineup against the
app's `expert` (ISMCTS-10,000); the raw network's own row there is Task 36b's. Sorted by native
median ms. Source: `runs/p6_budget/report.md`, `report.json` (job 415).

| Setting | Deals | Gain over raw network (both lineups) | 1+3 | ABAB | native ms median / p95 | Node ms median / p95 | phone ms median / p95 (est.) | vs `expert` 1+3 | vs `expert` ABAB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| raw network | 1,000 | (0) | | | 0.15 / 0.3 | | | +3.62 [+3.02, +4.24] | +3.25 [+2.47, +4.06] |
| k3-n64-d0 | 300 | -9.44 [-10.67, -8.23] | -8.87 [-10.13, -7.64] | -10.01 [-11.84, -8.20] | 6 / 12 |  | 70 / 148 |  |  |
| puct200 (finalist) | 2,000 | +0.11 [-0.06, +0.28] | +0.07 [-0.08, +0.21] | +0.16 [-0.10, +0.43] | 11 / 18 | 51 / 109 | 152 / 326 | +3.60 [+2.99, +4.21] | +3.29 [+2.53, +4.10] |
| k3-n16-dfull | 300 | -2.16 [-3.04, -1.26] | -2.40 [-3.56, -1.26] | -1.91 [-3.18, -0.65] | 26 / 109 |  | 326 / 1386 |  |  |
| k3-n64-d4 | 300 | -5.65 [-6.75, -4.59] | -4.96 [-6.13, -3.71] | -6.35 [-7.90, -4.86] | 27 / 71 |  | 340 / 903 |  |  |
| puct500 (finalist) | 2,000 | +0.18 [-0.02, +0.36] | +0.10 [-0.07, +0.26] | +0.25 [-0.03, +0.53] | 39 / 90 | 116 / 187 | 347 / 561 | +3.71 [+3.11, +4.33] | +3.40 [+2.66, +4.19] |
| k3-n64-d8 | 300 | -3.53 [-4.62, -2.42] | -3.14 [-4.33, -1.93] | -3.92 [-5.60, -2.29] | 47 / 119 |  | 599 / 1507 |  |  |
| k3-n32-dfull | 300 | -1.32 [-2.21, -0.40] | -1.37 [-2.51, -0.20] | -1.27 [-2.55, +0.05] | 52 / 191 |  | 665 / 2419 |  |  |
| puct1000 (finalist) | 2,000 | +0.17 [-0.06, +0.39] | +0.11 [-0.08, +0.29] | +0.23 [-0.10, +0.54] | 62 / 163 | 234 / 401 | 701 / 1204 | +3.78 [+3.18, +4.40] | +3.47 [+2.70, +4.27] |
| k3-n64-d16 | 300 | -1.09 [-2.14, +0.01] | -1.07 [-2.25, +0.16] | -1.10 [-2.50, +0.33] | 69 / 188 |  | 876 / 2383 |  |  |
| k2-n64-dfull | 300 | -0.40 [-1.33, +0.51] | -0.76 [-1.89, +0.41] | -0.05 [-1.24, +1.12] | 81 / 239 |  | 1027 / 3039 |  |  |
| k3-n64-d16-mix0.5 | 300 | +0.33 [-0.60, +1.29] | -0.13 [-1.25, +1.00] | +0.80 [-0.43, +2.09] | 93 / 184 |  | 1177 / 2343 |  |  |
| k3-n64-d8-mix0.5 | 300 | -0.05 [-0.93, +0.83] | +0.20 [-0.79, +1.22] | -0.30 [-1.58, +0.93] | 94 / 189 |  | 1191 / 2403 |  |  |
| k3-n64-dfull | 300 | -0.70 [-1.64, +0.25] | -0.87 [-2.02, +0.29] | -0.53 [-1.79, +0.69] | 94 / 189 |  | 1194 / 2394 |  |  |
| puct2000 (finalist) | 2,000 | +0.34 [+0.10, +0.57] | +0.26 [+0.05, +0.47] | +0.41 [+0.07, +0.75] | 109 / 192 | 463 / 854 | 1390 / 2563 | +3.86 [+3.25, +4.45] | +3.52 [+2.74, +4.35] |
| k8-n64-dfull | 300 | -1.32 [-2.29, -0.34] | -1.40 [-2.63, -0.21] | -1.24 [-2.52, -0.01] | 122 / 471 |  | 1553 / 5979 |  |  |
| k5-n64-dfull | 300 | -1.22 [-2.19, -0.25] | -1.24 [-2.39, -0.13] | -1.19 [-2.44, +0.04] | 149 / 440 |  | 1895 / 5591 |  |  |
| k3-n128-dfull | 300 | +0.09 [-0.90, +1.03] | +0.03 [-1.18, +1.17] | +0.15 [-1.14, +1.40] | 187 / 387 |  | 2373 / 4919 |  |  |
| k3-n256-dfull (finalist) | 2,000 | +0.04 [-0.35, +0.42] | -0.01 [-0.45, +0.42] | +0.09 [-0.41, +0.58] | 381 / 789 | 1639 / 3361 | 4916 / 10082 | +3.90 [+3.27, +4.57] | +3.34 [+2.57, +4.11] |

Beyond 2,000 simulations (Task 51, same measure, 2,000 deals a lineup; stopped by Brian
2026-11-29 after 8,000, the report job cancelled, so the rows come from
`runs/p6_budget/beyond/puct<N>/results_2000.json`; ms = the run's own mean wall time a move,
not the one-thread timing above): 4,000 +0.28 [+0.00, +0.55] (1+3 +0.27, ABAB +0.28; 240 ms),
8,000 +0.12 [-0.20, +0.41] (1+3 +0.15, ABAB +0.08; 590 ms). Task 52 (section 5) tried smaller
exploration weights at 2,000: both lose to the raw network.

What the rows say:

- **Play-outs never beat the raw network.** Every `k, n, depth` setting from the plan's grid is
  at or below zero; the two with `value_mix 0.5` and `n 128` sit at +0.1 to +0.3 with ranges of
  about ±1 (300 deals). Shallow cut-offs scored by the value head are the worst (`depth 0` -9.4,
  `depth 4` -5.7, `depth 8` -3.5): the value head alone misorders moves, and paired play-outs
  over 64 sampled deals cannot repair that. Full play-outs with the network playing every seat
  lose 0.4-1.3 points: the deals are drawn uniformly (rules mask only), and the move that is
  best against the uniform deal is not the best against the real one. More candidates (`k` 5,
  8) hurt; more deals (`n` 128, 256) only bring the result back to zero.
- **PUCT gains, but little.** 200 to 1,000 simulations are within noise of zero (+0.11 to
  +0.18, every range covers 0). Only 2,000 is measurably above the raw network: +0.34
  [+0.10, +0.57]; 4,000 (+0.28) and 8,000 (+0.12) give no more. On the benchmark Brian trusts,
  the old `expert`, every finalist and the raw network win by 3.3-3.9 points a deal and all
  their ranges overlap: the search's share of that is at most 0.3 points.
- **Time.** The raw network costs 0.15 ms a move natively (about 1 ms on the phone estimate).
  PUCT costs 55 µs a simulation natively (11 ms at 200, 109 ms at 2,000), 4.2x that in Node,
  and about 13x on the phone estimate: puct200 326 ms p95, puct500 561 ms, puct1000 1.2 s,
  puct2000 2.6 s. The rules-mask determinizer (rejection sampling) puts a floor of about 6 ms
  under every play-out setting, so even `depth 0` costs 40x the raw network.

## 3. The curve and the gain per doubling

![gain against ms per move](../img/expert-search-budget/curve.png)

(`runs/p6_budget/curve.svg` is the same figure as vector. Filled = finalist, diamond = knee,
dashed = the efficient frontier: no cheaper setting gains as much.)

The frontier runs k3-n64-d0 (6 ms, -9.4), puct200 (11 ms, +0.11), puct500 (39 ms, +0.18),
k3-n64-d16-mix0.5 (93 ms, +0.33, a 300-deal row), puct2000 (109 ms, +0.34). Gain per
doubling of time along it:

| Step | Doublings of time | Gain per doubling (points a deal) |
|---|---:|---:|
| k3-n64-d0 → puct200 | 0.99 | +9.7 (leaving the value-head-only setting, not a search gain) |
| puct200 → puct500 | 1.83 | +0.03 |
| puct500 → k3-n64-d16-mix0.5 | 1.25 | +0.13 |
| k3-n64-d16-mix0.5 → puct2000 | 0.23 | +0.01 |
| puct200 → puct2000 (the PUCT family alone) | 3.31 | +0.07 |
| puct2000 → puct8000 (Task 51) | 2.0 | -0.11 |

From the first searching setting onward a doubling of time buys about 0.07 points a deal,
and the curve is flat within its ranges from puct500 to puct8000. The least-squares slope
over the whole frontier (1.68 a doubling, `report.json`) is set by the first step and says
nothing about the bend. The bend, such as it is, lies between the raw network and puct200:
after that the return per doubling is under a tenth of a point.

## 4. The knee

**By the rule** (the cheapest setting whose gain is within 0.2 points of the best measured
gain or whose range overlaps the best's, phone p95 at most 500 ms for a bot move): the best
measured gain is puct2000, +0.34 [+0.10, +0.57]. Only one setting fits the 500 ms budget,
**puct200** (phone p95 326 ms, native median 11 ms); its gain +0.11 [-0.06, +0.28] is 0.22
below the best (just outside the 0.2) but its range overlaps the best's, so it qualifies and
is the knee. For `grade` (600 ms) the candidates are puct200 and puct500, and the same rule
again names puct200 as the cheapest.

**What the numbers mean.** puct200's gain over the raw network is not distinguishable from
zero (the range covers 0; against the old `expert` it is +3.60 / +3.29 against the raw
network's +3.62 / +3.25). In §1's quick check it never changed the raw network's move on 40
positions. So within the phone budget the rule picks a setting that plays the raw network's
move at 150 times its cost. The one setting with a measured gain, puct2000, needs 2.6 s p95
on the phone estimate, five times the budget, for +0.34 points a deal (about 3 % of the
10-point standard deviation of a deal's score).

**The verdict I argue for.** The study's question was where the return on search time bends;
the answer is that it bends at once. Below 2,000 simulations search buys nothing measurable,
and from 2,000 on it buys a third of a point at a cost the phone cannot pay. So:

- **Bot move on the phone: the raw network (prior top move), no search.** 1 ms a move, the
  same strength as puct200 within ±0.2, +3.6 / +3.3 a deal over today's `expert`. If a search
  is wanted for its own sake, puct200 is the rule's answer and costs nothing in strength, but
  gains nothing either.
- **Reference for grades and reviews (offline or server, no 500 ms limit): PUCT-2000**, the
  only budget with a gain outside noise, and the one Tasks 42-43 and 53-61 have measured and
  built on since (with the history-weighted belief of Task 56 in place of `belief=rules`: it
  fixes the late-deal errors Brian found on B3-02 and costs about 0.3 s more a decision; in
  play it beats the raw network by 0.78 a deal, Task 57).
- **The phone number is an estimate.** Node is 4.2x native; the phone factor 3 x Node is
  assumed (§1). A real phone timing (hk-games Task P2) moves every phone column by the same
  factor; the ranking and the verdict do not depend on it, since no setting above puct200
  gains measurably until 2,000 simulations.

Cost: jobs 409-415 ran about 125 thread-hours on the cpu and quiet lanes (decision 0006's
estimate), no paid API spend.

## 5. Exploration weight (Task 52)

Question (Brian, 2026-11-28): on his deal 23 (hk-games `deal_logs` id 23, seat 0's first
decision, copied to `experiments/data/hkgames_deal23.json`), PUCT picks the flush
3s 6s 7s 8s Js although his straight 3h 4c 5c 6s 2d scores higher. Is `c_puct` 2.5 too large
for utilities that are scores divided by the largest possible score (tiered: 52 x 3 = 156)?
Script: `experiments/puct_exploration.py` (`root`, `hand`), hour-24 network, `belief=rules`,
one thread.

**(1) The root at 32,000 simulations (c_puct 2.5, seed 301).** The reading holds. Q is
mean score / 156, the prior term is c·P·√(N+1)/(1+n) at the end of the search:

| Move | Visits | Share | Mean score | Q | Prior P | c·P·√N/(1+n) | Q + term |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3s 6s 7s 8s Js | 18,790 | 58.7% | -0.39 | -0.0025 | 0.633 | 0.0151 | +0.0126 |
| 3h 4c 5c 6s 2d | 5,289 | 16.5% | +0.37 | +0.0024 | 0.121 | 0.0102 | +0.0126 |
| 7s 8s 9h Td Js | 3,733 | 11.7% | +0.34 | +0.0022 | 0.087 | 0.0104 | +0.0126 |
| 7s 8s 9h Tc Js | 1,589 | 5.0% | -0.82 | -0.0053 | 0.063 | 0.0178 | +0.0126 |

A 0.76-point lead is 0.005 in Q, smaller than the prior term's spread (0.008); the four moves
sit level at Q + term = 0.0126, so the visits are where the prior puts them, and "most visited"
returns the network's favourite.

**(2) The hand: c_puct x simulations, 10 seeds each (1000-1009).** Picked, visit share and mean
score (points) of the three most visited moves:

| c_puct | Sims | Picked (x/10) | Visit share | Mean score |
|---:|---:|---|---|---|
| 0.1 | 2,000 | flush 8, straight-2d 1, 3s 4c 5c 6s 2d 1 | 66 % / 14 % / 11 % | +0.33 / -0.37 / -1.44 |
| 0.25 | 2,000 | flush 10 | 65 % / 15 % / 5 % | +0.19 / +0.20 / -0.64 |
| 0.5 | 2,000 | flush 10 | 64 % / 16 % / 5 % | +0.18 / +0.48 / +0.48 |
| 1 | 2,000 | flush 10 | 68 % / 13 % / 6 % | +0.36 / +0.13 / -1.18 |
| 2.5 | 2,000 | flush 10 | 65 % / 13 % / 8 % | +0.27 / +0.57 / -1.26 |
| 0.1 | 8,000 | flush 7, straight-2d 2, 3s 4c 5c 6s 2d 1 | 60 % / 25 % / 9 % | +0.07 / -0.00 / -1.05 |
| 0.25 | 8,000 | flush 8, 7s-Js(Td) 1, 3s 4c 5c 6s 2d 1 | 61 % / 18 % / 7 % | -0.03 / +0.03 / -1.16 |
| 0.5 | 8,000 | flush 10 | 67 % / 17 % / 4 % | +0.03 / +0.16 / -0.04 |
| 1 | 8,000 | flush 10 | 66 % / 15 % / 5 % | +0.04 / +0.23 / -1.26 |
| 2.5 | 8,000 | flush 10 | 65 % / 14 % / 7 % | -0.06 / +0.28 / -1.30 |

(flush = 3s 6s 7s 8s Js; straight-2d = Brian's 3h 4c 5c 6s 2d; the first two columns of share
and score are those two moves, the third is the next most visited.) No weight makes the search
pick the straight. At 2,000-8,000 simulations the gap between the two (0-0.4 points here) is
inside the noise: one simulation's score has an SD of about 9 points, so 5,000 visits give a
95 % range of about ±0.25 points per move. Lowering c_puct moves no visits to the straight;
at 0.1 the pick starts to wander (2-3 of 10 runs pick other moves, one a -1.4 move). So on this
hand the prior term does dominate at 2.5, but a smaller weight would not change the answer at
these budgets either: the flush and the straight are close to level under the search's own
estimate.

**(3) The match: c_puct 0.25 and 0.5 at 2,000 simulations against the raw network** (the
lowest weights that stay stable on the hand; same measure as Task 39's finalists: 2,000 deals,
1+3 and ABAB, paired, seed 7). Queue jobs 429 (c 0.25) and 430 (c 0.5), cpu lane, 8 threads;
results in `runs/p6_budget/cpuct/puct2000-c0.25/results_2000.json` and `-c0.5`.

| Setting | Gain over raw network [95 %] | 1+3 | ABAB |
|---|---|---|---|
| puct2000, c 2.5 (Task 39) | +0.34 [+0.10, +0.57] | +0.26 [+0.05, +0.47] | +0.41 [+0.07, +0.75] |
| puct2000, c 0.5 | -0.84 [-1.19, -0.49] | -0.65 [-1.00, -0.29] | -1.04 [-1.52, -0.53] |
| puct2000, c 0.25 | -1.35 [-1.72, -0.98] | -1.22 [-1.63, -0.81] | -1.48 [-1.99, -1.01] |

Both smaller weights lose to the raw network, and the loss grows as the weight drops: c 0.5 is
1.2 points a deal below c 2.5, c 0.25 is 1.7 below, both well outside the 95 % ranges, in both
lineups. With little exploration the search locks onto noisy early scores (one simulation's SD
is about 9 points) and drops the network's prior, which is the better guide at this budget.
So the reading in (1) is right about the mechanism, but leaning on the prior is what makes
c 2.5 the best of the weights tried; the weight stays at 2.5. No weight won, so Task 51's 4,000-16,000 runs need not be
redone. (Weights above 2.5 were not tried.)
