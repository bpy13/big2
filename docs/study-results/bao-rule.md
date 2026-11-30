# The 包 (liability) rule (plan Task 65)

Brian, 2026-12-01: "Yes, add 包" (decision 0015), then "stop the currently running training and
replace one with the new rule for 包贏 rule if no 頂大". The spec is `docs/rules/big2.md` §7.3.
The rule-by-rule audit against Hong Kong apps is Task 65a (`docs/rules/big2-audit.md`).

## 1. The rule as built

- **Engine option:** `RuleSet.liability`, one of `off` (the default until Brian approves), `duty`, `duty_and_lead`.
- **Who is at fault:** the seat just before a player who holds one card. It is at fault if it:
  - passes on a single that its highest card beats, or
  - plays a single that is not its highest card. This can only happen when the last-card duty is off.
- **`duty_and_lead` adds one more fault:** leading a single while holding a lead of two or more cards. This is pagat's wording.
- **When 包 is owed:** the one-card player goes out on their very next turn. That turn always comes before the faulty seat acts again (§7.3), so "on that trick" and "before you play again" mean the same thing.
- **Payment:** the liable seat pays the winner what each other loser owed the winner. The losers still settle among themselves. The liable seat's score becomes −3 × its own penalty.
- **Code:**
  - `State::liable()` and `State::pending_liability()`. The pending value is part of the `PositionKey`, so solvers' transposition tables keep the two positions apart.
  - Python: `Big2State(..., liability=)`, `.liable`, `.pending_liability`.
  - App API: `variants.liability`, and `liable` in the view.
- **Tests:**
  - `crates/big2/tests/liability.rs` has 12 cases: pass with a blocker; nothing beats the single; highest played; a lower single with duty off; a single led beside a pair under each variant; the one-card player not going out at once; a pass that ends the trick on the one-card player's own single; locked-out passing; win/loss scoring; the position key; random deals replayed.
  - The Python oracle `python/tests/reference/big2_reference.py` writes the settlement out payment by payment. The engine and the oracle agree on 150 random games under 包 (`test_differential.py`).
  - Results: `cargo test --workspace --release` and `pytest` pass. One older test, `history::tests::resampling_a_listing_that_keeps_every_deal_changes_nothing`, fails in debug builds on main before this change as well. It does not fail in release builds.

## 2. How often 包 bites with today's network

The setup:
- Network: the hour-40 network, the newest finished one (Task 59 stopped at 40.5 h, so there is no hour 44).
- Four copies play themselves, each taking the prior's top move.
- 10,000 deals, seed 65, under 包.
- This network was trained without 包, so this measures how often today's play would be punished. It does not show how a network trained under 包 plays.
- Script: `experiments/bao_rule.py`. Output: `runs/p6_bao/selfplay_h40_*_10000.json`. Run time: 2 minutes on 4 processes.

| | `duty` | `duty_and_lead` |
|---|---|---|
| deals ending in 包 | **128 (1.28 %)** | 175 (1.75 %) |
| points the liable seat pays on top, mean | 28.8 | 29.8 |
| duty spots (next seat on 1 card, a single on the table that the highest card beats), a deal | 0.38 | 0.38 |
| the duty-holder passes in a duty spot | **4.4 %** (167 of 3,789) | same |

Other turns with the next seat on one card, out of 10,000 deals:
- A single on the table that the highest card cannot beat: 9,314 turns, all passes.
- A pair or bigger on the table: 6,048 passes and 894 plays.
- Leading: 1,258 multi-card leads and 2,430 single leads.

Under `duty_and_lead`, some of those 2,430 single leads become faults. The extra 47 deals with 包 come from them.

Today's network already blocks 95.6 % of the time when it can. 包 makes the other 4.4 % expensive: in those deals the passer pays about 29 extra points.

Not measured yet: how often a network trained under 包 passes. A later run gets it by running `bao_rule.py selfplay --net runs/selfplay_bao/hour_44.pt` once job 512 has written that checkpoint.

## 3. Puzzle 47 under 包

Task 64's computation is unchanged except for the rule:
- every one of the 105 splits is solved exactly with every hand open (max^n);
- splits are weighted uniformly and by the hour-36 history weights;
- the program is `crates/search/examples/puzzle47_exact.rs` with a new third argument, the liability variant;
- the history is the same either way.

Check: run with the rule off, the program reproduces Task 64's `splits.csv` byte for byte. The new files are `runs/p6_puzzle47/splits-duty.csv` and `splits-duty_and_lead.csv`.

EV per move, your points:

| move | uniform, old rules | uniform, 包 | history, old rules | history, 包 |
|---|---|---|---|---|
| 8♦ | -5.19 | -1.14 | +1.99 | **+2.86** |
| Q♦ | **+0.41** | **+0.49** | -0.78 | -0.58 |
| pass | -8.91 | -5.11 | -1.94 | -1.12 |
| 9♠ | -4.06 | -4.00 | -5.35 | -5.15 |
| 9♦ | -4.28 | -4.30 | -6.53 | -6.53 |

The `duty_and_lead` figures are the same, except 9♦ uniform is -4.21.

- **The split Brian asked about:**
  - The split: seat 2 holds 7♣ 9♥, seat 3 holds 8♥, seat 4 holds 4♣ 7♦ 8♣ J♦. It carries 5.1 % of the history weight.
  - Under the old rules, 8♦ scored -12 there. Under 包 it scores **+5**.
  - The reason: seat 3's passing for free is now what 包 punishes, so the best line no longer lets the one-card seat out.
  - In the same split, pass goes from -15 to +1, Q♦ from 0 to +4, and 9♠ from 0 to +4.
- **8♦ against Q♦:**
  - Over the splits where the 2-card seat holds J♦ (uniform), 8♦ goes from -3.70 to +4.57. Q♦ stays at +0.53.
  - So the case Brian reasoned about now favours 8♦ as well.
- **The answer:**
  - With history weights, 8♦ is still best and by more than before: +2.86 against Q♦'s -0.58, a 3.4-point gap that was 2.8.
  - With uniform weights, Q♦ is still best, but the gap shrinks from 5.6 to 1.6 points.

## 4. Training under 包: what is running, and the alternative

Brian chose to retrain now (2026-12-01) and the orchestrator queued it on his word. The training starts from Task 59's newest state:
- `runs/selfplay_luck/latest.pt`, at 2,430 minutes (40.5 h);
- the network, the critic and the optimizer state all come from it;
- the frozen opponent pool is hours 37 to 40, trained under the old rules;
- training settings are the same as Task 59's.

It runs in `runs/selfplay_bao` under `liability="duty"`, from the separate build `runs/p6_bao/site`.

| | GPU-hours | jobs |
|---|---|---|
| **Fine-tune, running:** 40.5 h → hour 72 under 包 | **~31.5** (8 jobs of 4 h) | gpu 512 (to h44), 516, 519, 522, 525, 528, 531, 534 (to h72) |
| checks after each 4 h (cpu, 8 threads) | — | h2h, ABAB, 2,000 deals, against N-4 and against the old-rules hour 40: 514, 517, …, 535; vs `expert` under 包, 1,000 deals a lineup: 513 (hour 40 and r3), 515, 518, …, 536 |
| From scratch instead: self-play from r3 under 包 to hour 72 | ~72 | not queued |
| From scratch, including the r3 distillation (labels from ISMCTS under the old rules) | ~72 plus the round 1-3 label and distil jobs, days of CPU | not queued |

Notes:
- Fine-tuning reuses the 40 GPU-hours already spent. The play the network learned only changes in the spots shown in §2: a duty spot comes up 0.38 times a deal, and 1.3 % of deals end in 包.
- Training from scratch would only pay off if Task 65a's audit changes more rules than 包 does. The candidates are the A-2-3-4-5 order, a free lead in later deals, and an optional 頂大. In that case one retrain from r3 could cover every change.
- The network gets no explicit 包 flag as input; it has to learn the rule from the scores.

What must be redone if 包 becomes the default:
- the vs-expert and head-to-head tables (the jobs above redo them under 包);
- Task 63's relabelled decisions and Task 63b's trees: only the decisions where the next seat holds one card change;
- Task 44's puzzle sets and the hk-games puzzle pool, regraded with a 包-trained network;
- the app engine's default rule, the bots' networks (`models/`), and the puzzle-47 entry.
