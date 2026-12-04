# The 包 (liability) rule, and Brian's rules of 2026-12-01 (plan Task 65)

**Brian's words, 2026-12-01 (decision 0015 and its addendum):**
- "Yes, add 包".
- "stop the currently running training and replace one with the new rule for 包贏 rule if no 頂大".
- On Task 65a's audit:
  - "you should be able to play any card you want, with a last card warning";
  - "A2345 is top straight";
  - "follow our way, more intuitively", meaning the offender pays the winner everything;
  - "頂大 liability is only to 上家, not to all players";
  - "that's correct. please go ahead and fix rules, and resume training under new rules".

The spec is `docs/rules/big2.md` §3.1, §5 and §7.3. The point-by-point audit against the Hong Kong apps is `docs/rules/big2-audit.md` (Task 65a).

## 1. The rules as built (commit 028314d; these are the engine defaults)

| point | before | now |
|---|---|---|
| 頂大 (last-card duty) | forced: a single before a one-card player must be your highest | **optional**: any card is legal (`last_card_duty` off); the app shows a last-card warning |
| 包 | none | **on** (`liability = duty`) |
| 包 payment | — | the 上家 at fault pays the winner every loser's share, their own included; **nobody else pays or is paid**. §7.3 example: 0, −7, +7, 0 |
| top straight | 2-3-4-5-6 | **A-2-3-4-5**, then 2-3-4-5-6, then T-J-Q-K-A |

**When 包 is owed.** The seat just before a one-card player is at fault if it:
- passes on a single that its highest card beats, or
- plays a single that is not its highest card.

It owes 包 if the one-card player then goes out on their very next turn. The variant `duty_and_lead` also counts leading a single while holding a lead of two or more cards. That is pagat's wording; it is not the default.

**Engine API:**
- `RuleSet::default()` holds the new rules.
- `RuleSet::forced_duty()` gives the old defaults: duty forced and no 包. Every network up to hour 40 was trained under them, and recorded test results use them.
- `State::liable()`, `pending_liability()` (part of the `PositionKey`) and `liability_risk(action)`, the last-card warning.
- Python: `Big2State(..., liability=)`, `.liable`, `.liability_risk(cards)`.
- App API: `variants.liability`, and per legal move a `liability_risk` list in the view. The Python server view has the same list.

**The server's model catalogue:**
- Old networks are pinned to the rules they were trained under: `FORCED_DUTY`, and `NO_DUTY` with no 包.
- `distilled-duty` is also offered for the new defaults until a 包-trained network replaces it.

**Tests:**
- `crates/big2/tests/liability.rs`, 13 cases:
  - pass with a blocker;
  - nothing beats the single;
  - highest card played;
  - a lower single;
  - a single led beside a pair, under each variant;
  - the one-card player not going out at once;
  - a pass that ends the trick on the one-card player's own single;
  - passing under the locked-out pass rule;
  - win/loss scoring;
  - the position key;
  - the warning;
  - random deals replayed.
- The Python oracle (`python/tests/reference/big2_reference.py`) agrees with the engine on 150 random games under each 包 variant (`test_differential.py`).
- Combo test: the A-2-3-4-5 order.
- `cargo test --workspace --release` and `pytest` (645 passed) both pass.
- One recorded fingerprint, the ISMCTS single-thread test, was re-recorded. Its greedy rollouts rank straights, so the new straight order changes it. With the old order it still gives the old value.

**Limitations:**
- The policy-value network predicts each seat's cards left. The scores it derives from them, and so PUCT's leaf values, cannot express 包.
- A network trained under 包 learns 包 through self-play's real scores. The network's own value head stays blind to it.

## 2. How often 包 bites with today's network

Setup: the hour-40 network, four copies playing their prior's top move, 10,000 deals, seed 65. This network was trained with 頂大 forced and no 包. The script is `experiments/bao_rule.py`; output goes to `runs/p6_bao/selfplay_h40_*.json`; each run takes 2 minutes.

| | **new rules** (頂大 optional, 包) | 頂大 forced + 包 `duty` | 頂大 forced + 包 `duty_and_lead` |
|---|---|---|---|
| deals ending in 包 | **1,455 (14.6 %)** | 128 (1.3 %) | 175 (1.8 %) |
| extra points paid by the liable seat, mean (the first column against the same moves with no 包) | 16.8 | 28.8* | 29.8* |
| duty spots a deal (next seat on 1 card, a single on the table that your highest card beats) | 0.37 | 0.38 | 0.38 |
| in a duty spot: pass | 2.7 % | 4.4 % | 4.4 % |
| in a duty spot: a lower single | **34.1 %** | (illegal) | (illegal) |
| leading with the next seat on 1 card: a lower single / the highest single / two or more cards | 1,020 / 1,011 / 1,076 | — / 2,430 / 1,258 | same |

\* These two columns were measured under the first spec, before the payment was changed. In that spec the liable seat paid the winner the other losers' shares and the losers still settled among themselves.

**Reading:**
- The hour-40 network never had the choice of a lower single in a duty spot.
- Given the choice, it takes it a third of the time. Its scores do not reflect 包.
- So under the new rules today's network pays 包 in about one deal in seven.
- That is why the network has to be retrained under these rules, not just played under them.

**Next measurement.** Rerun `bao_rule.py selfplay --net runs/selfplay_bao2/hour_44.pt --duty off` once job 537 has written that checkpoint. It shows how a network trained under 包 plays.

## 3. Puzzle 47 under the new rules

Task 64's computation:
- every one of the 105 splits is solved exactly with every hand open (max^n);
- the splits are weighed uniformly and by the hour-36 history weights.

The program is `crates/search/examples/puzzle47_exact.rs`. Its third argument picks the rules: none for Task 64's, `duty` for 頂大 forced plus 包, `default` for the new rules.

Check: with Task 64's rules the program reproduces Task 64's `splits.csv`. Every score is equal. One log-likelihood differs in the 6th decimal, from the new straight order changing the order of a float sum. The CSVs are `runs/p6_puzzle47/splits-default.csv` and `splits-duty.csv`.

| move | uniform, Task 64 | uniform, new rules | history, Task 64 | history, new rules |
|---|---|---|---|---|
| 8♦ | -5.19 | -1.11 | +1.99 | **+2.86** |
| Q♦ | **+0.41** | **+0.50** | -0.78 | -0.55 |
| pass | -8.91 | -5.11 | -1.94 | -1.12 |
| 9♦ | -4.28 | -3.73 | -6.53 | -3.58 |
| 9♠ | -4.06 | -3.78 | -5.35 | -5.26 |

**The split Brian asked about.** Seat 2 holds 7♣ 9♥, seat 3 holds 8♥, and seat 4 holds 4♣ 7♦ 8♣ J♦; this split carries 5.1 % of the history weight. There, 8♦ goes from -12 to **+5**. Seat 3 could pass for free before; under 包 that pass is a fault, so the best line no longer lets the one-card seat out. In the same split pass goes from -15 to +1 and Q♦ from 0 to +4.

**When the 2-card seat holds J♦** (uniform weights), 8♦ goes from -3.70 to +4.57, and Q♦ stays at +0.53.

**The answer.**
- With history weights, 8♦ is still best and by more than before: 3.4 points over Q♦, against 2.8 before.
- With uniform weights, Q♦ is still best, but its lead over 8♦ shrinks from 5.6 points to 1.6.

## 4. Training under the new rules

**Run 1 (cancelled).** Jobs 512-536 trained under the first spec: 頂大 still forced, and 包 paid the winner's share only. Brian then fixed the rules, so job 512 was cancelled after 38 minutes. Its folder is kept aside and not used: `runs/selfplay_bao_v1-forced-duty`.

**Run 2 (queued 2026-12-01 06:50, running).**
- Starting point: Task 59's newest state, `runs/selfplay_luck/latest.pt`, at 2,430 minutes (40.5 h).
  - The network, critic and optimizer all come from it.
  - The frozen opponent pool is hours 37-40, which were trained under the old rules.
  - The settings are Task 59's.
- Run folder: `runs/selfplay_bao2`, with rules `{"last_card_duty": false, "liability": "duty"}` plus the new straight order. It imports the separate build `runs/p6_bao/site2`.

| | GPU-hours | jobs |
|---|---|---|
| **Fine-tune from 40.5 h to hour 72** (running) | **~31.5** (8 jobs of 4 h) | gpu 537 (to h44), 541, 544, 547, 550, 553, 556, 559 (to h72) |
| checks after each 4 h (cpu, 8 threads) | — | head-to-head, ABAB, 2,000 deals, against N-4 and against the old-rules hour 40: 539, 542, 545, 548, 551, 554, 557, 560. Against `expert` under the new rules, 1,000 deals a lineup: 538 (hour 40 and r3), 540, 543, 546, 549, 552, 555, 558, 561 |
| From scratch instead: self-play from r3 to hour 72 | ~72 | not queued |
| From scratch including the r3 distillation (labels from ISMCTS) | ~72 plus the round 1-3 label and distil jobs (days of CPU) | not queued |

- Fine-tuning keeps the 40 GPU-hours already spent.
- What changes is narrow: the spots where the next seat holds one card (0.37 duty spots a deal), and straights that hold an A and a 2.

**What must be redone once the 包-trained network is ready:**
- the vs-expert and head-to-head tables (the jobs above);
- Task 63's relabelled decisions, Task 63b's trees, Task 44's puzzle sets and the hk-games puzzle pool. Their grades were computed under the old rules. Decisions with a one-card next seat, and those with A-2 straights, can change.
- the app's bot networks (`models/`);
- the puzzle-47 entry.

## 包 run to hour 96 (Task 69, 2026-12-05)

Jobs 594-602, 708-711 and 766-771 trained `runs/selfplay_bao2` on from hour 72 to hour 96 (4-hour steps). Numbers below are points a deal, 95 % ranges, network alone (no search).

**Against `expert` (1,000 deals a lineup)** (`runs/selfplay_bao2/table_expert.md`). The gain over r3 against `expert` (both lineups, paired):

| Hour | 40 | 44 | 48 | 52 | 56 | 60 | 64 | 68 | 72 | 76 | 80 | 84 | 88 | 92 | 96 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| gain | +2.86 | +3.65 | +3.80 | +3.88 | +3.86 | +3.86 | +3.88 | +3.74 | +3.95 | +3.92 | +3.93 | +3.91 | +4.01 | +3.92 | +3.90 |

Ranges are about ±0.45 throughout (hour 96: +3.90 [+3.45, +4.37]; hour 72: +3.95 [+3.49, +4.43]). Hour 96 vs `expert`: +2.94 (1+3), +3.13 (ABAB).

**Head to head, ABAB, 2,000 deals** (`table_h2h.md`):

| Hour | vs hour 40 (old-rules) | vs hour 72 |
|---|---|---|
| 76 | +1.46 [+0.92, +2.01] | +0.17 [-0.30, +0.63] |
| 80 | +1.30 [+0.74, +1.81] | +0.27 [-0.24, +0.75] |
| 84 | +1.07 [+0.55, +1.60] | -0.16 [-0.69, +0.34] |
| 88 | +1.39 [+0.87, +1.92] | +0.44 [-0.04, +0.94] |
| 92 | +1.08 [+0.56, +1.62] | -0.23 [-0.73, +0.28] |
| 96 | +1.56 [+1.03, +2.11] | -0.06 [-0.54, +0.42] |

Reading: the curve is flat from about hour 52. No step after hour 72 beats hour 72 beyond its range, so 24 more GPU-hours bought nothing measurable. (`experiments/selfplay_luck.py table` now lists every hour that has an eval folder, not only 0-24.)
