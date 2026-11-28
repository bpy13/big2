# B3-02: is Q♥ really 12.5 points worse than J♣? (plan Task 53)

Review puzzle B3-02: deal 5574300040 (`big2-mnet-t1-5574300040-41`, every seat net-t1), turn 41.
Seat 3 has led 10♠ and seat 0 is to play: J♣, Q♥ or pass. The PUCT-2000 grade
(`runs/p6_mistakes/review36-regraded.json`) gives J♣ -13.66, pass -21.22, Q♥ -26.20, so Q♥
"loses 12.5".

Hands at the decision (20 cards left):

| seat | cards |
|---|---|
| 0 (to play) | 3♣ 4♣ 5♣ 6♦ 7♦ 9♠ 10♣ J♣ Q♥ (9) |
| 1 | 3♥ 4♥ 5♠ 6♣ J♠ Q♦ (6) |
| 2 | 8♣ 8♥ 8♠ (3) |
| 3 (led 10♠) | 4♠ A♠ (2) |

**Method.** Exact max^n solve: from the move on, every player sees every card and plays to
maximise their own settlement score (`state.rs` `outcome()`, tiered: 7 cards cost 7, 8 cost 16,
9 cost 18). Ties: the first best move in the engine's legal-move order (same as
`big2_search::endgame`). Program: `crates/search/examples/b3_02_exact.rs`. A lighter copy of the
library solver (compact table, fast hash, a move that goes out is taken at once) agrees with
the library's `Endgame` on all 9 checks (3 deals × 3 moves, `runs/p6_b302/check.txt`) and runs
about 8× faster. Data: `runs/p6_b302/` (`line.txt`, `weights.csv`, `deals.csv`, `puct_diag.json`).

**Answer: the grade does not stand.** With the cards seat 0 can infer from the history, Q♥ is
**1 point better** than J♣, not 12.5 worse. The 12.5 comes from the grading belief, which puts
A♠ in the wrong hand.

## 1. Every hand open (the real deal)

| move | seat 0 | who goes out | line in plain words |
|---|---|---|---|
| J♣ | **-40** | seat 3 | Seat 1 overtakes with J♠ (5 cards left), seat 2 passes, seat 3 plays A♠, everyone passes, seat 3 goes out with 4♠. Seat 0 keeps 8 cards (3♣ 4♣ 5♣ 6♦ 7♦ 9♠ 10♣ Q♥), seat 1 5, seat 2 3. |
| Q♥ | **-39** | seat 3 | Seat 1 cannot beat Q♥ (its Q♦ is lower) and passes, seat 2 passes, seat 3 plays A♠, then goes out with 4♠. Seat 0 keeps 8 cards (with J♣ instead of Q♥), seat 1 keeps all 6, seat 2 3. |
| pass | **-46** | seat 3 | Seat 1 plays J♠, seat 3 A♠, then 4♠ out. Seat 0 keeps all 9 cards. |

Seat 3 goes out within two plays whatever seat 0 does; seat 0 is stuck at 8 cards either way.
Q♥ is 1 point better only because it stops seat 1 from shedding J♠ (seat 1 keeps 6 cards).
Pass is 6 worse because seat 0 keeps 9 cards.

## 2. Seat 0's view: every deal of the hidden cards

Seat 0 cannot see 11 cards (seat 1 holds 6, seat 2 3, seat 3 2): 11!/(6!·3!·2!) = **4,620 deals**,
all consistent with the history (no deal breaks the last-card duty). Each deal is solved exactly
for every move. Three weightings:

- **History (main answer).** A deal weighs the probability that net-t1, the policy all four
  seats played, makes every earlier move of seats 1-3 with that deal's cards (forced moves
  count 1, seat 0's moves are the same in every deal). This is exact Bayes for this game.
  Bias: it assumes the players really were net-t1, which they were.
- **Uniform.** Every deal the same. Bias: it ignores everything the earlier plays reveal.
- **Belief net.** `belief-r1.pknn`'s exact Bayes weight, the one the PUCT grade uses. Bias:
  only as good as that network (Task 19: barely better than uniform on held-out data).

| weighting | deals for 90 % of weight | J♣ | Q♥ | pass | Q♥ vs J♣ | pass vs J♣ |
|---|---|---|---|---|---|---|
| history (99.96 % of weight solved) | 9 | -40.0 [-40, -40] | **-39.0** [-39, -39] | -46.0 [-46, -46] | **+1.0** [+1, +1] | -6.0 |
| uniform (random 100 of 4,620) | 4,158 | -20.7 [-43, +5] | -35.6 [-45, -4] | -40.3 [-49, -14] | -14.9 ± 2.7 | -19.6 ± 2.5 |
| belief net (same 100, reweighted; ESS 16) | 1,482 | -16.8 [-43, +6] | -30.8 [-45, 0] | -38.8 [-49, +4] | -14.0 ± 6.4 | -22.0 ± 8.8 |

Brackets: 2.5-97.5 % of the per-deal scores. ± is the 95 % range of the sample mean (the
history row has no sampling: all its weight is solved). The uniform and belief rows come from
100 deals drawn at random; queue job 449 solves all 4,620 and writes the exact means to
`runs/p6_b302/report.md`.

**Where A♠ is** (share of weight):

| | A♠ with seat 1 | seat 2 | seat 3 |
|---|---|---|---|
| uniform | 55 % | 27 % | 18 % |
| belief net | 63 % | 29 % | **7 %** |
| history | 0 % | 0 % | **100 %** |

When seat 3 holds A♠ (every deal that matters under the history), Q♥ is 1 point better in
every solved deal. When seat 1 holds A♠ and seat 3 holds J♠, J♣ is about 30 points better:
seat 0 keeps Q♥ to beat J♠, sheds 9♠ and gets down to 7 cards (7 points instead of 16), or even
goes out with the 3♣-7♦ straight (deal 3395). After Q♥ the J♣ cannot beat J♠ and seat 0 is
stuck at 8 cards.

**What reveals A♠** (net-t1 probability of the move actually played, real deal vs a deal with
A♠ in seat 1's hand, `runs/p6_b302/why_ll.py`):
- turn 14, seat 1 passes on seat 0's A♥: 0.996 vs 0.093 (with A♠ it nearly always beats it);
- turn 40, seat 3 leads 10♠ with three cards: 0.963 vs 0.109 (with A♠ it can lead low and
  win the lead back);
- turn 34, seat 1 leads 10♦ 10♥: 0.323 vs 0.028.

## 3. Why the PUCT-2000 grade differs

The search is not the problem; the belief is. Root-fixed PUCT, same network and settings
(`experiments/b3_02_puct_diag.py`, `runs/p6_b302/puct_diag.json`):

| PUCT run | J♣ | Q♥ | pass | Q♥ vs J♣ |
|---|---|---|---|---|
| reference as graded (belief net, 2,000 sims; review36 file) | -13.7 | -26.2 | -21.2 | -12.5 |
| same, rerun here | -13.1 | -25.8 | -22.6 | -12.7 |
| belief net, seed 1 | -13.4 | -25.1 | -22.5 | -11.6 |
| belief net, 20,000 sims | -10.5 | -27.0 | -19.9 | -16.5 |
| uniform belief, 2,000 sims | -15.1 | -29.0 | -27.4 | -13.9 |
| uniform belief, 20,000 sims | -14.2 | -30.9 | -27.7 | -16.8 |

More simulations widen the gap rather than closing it. Uniform PUCT (-16.8) matches the exact uniform answer (-14.9 ± 2.7). PUCT is right for the
deals it believes in. Those deals mostly give A♠ to seat 1 or 2, and the history rules them out.
The belief network makes it worse than uniform here (7 % for A♠ with seat 3 against 18 %).
It does not read seat 1's pass on A♥ or seat 3's low lead.

Not the cause: the 12-card endgame cut-off (the exact solve covers 20 cards and agrees with
PUCT under the same belief), c_puct (Task 52 kept 2.5; uniform PUCT already matches the exact
answer), the per-move root (all three moves use the same belief), or seeds (spread about 1.2).

**Brian's club flush** (Q♥ keeps 3♣ 4♣ 5♣ 10♣ J♣; J♣ breaks it). In the exact lines seat 0
never plays a flush, and it never gets the lead after J♣ or Q♥ in the deals the history allows:
seat 3 goes out within two plays. Over all 200 solved deals Q♥ beats J♣ by at most 2 points
(2 deals, both won by seat 3, no flush). Seat 0 goes out in 6 deals after J♣ (the 3♣-7♦ straight,
with Q♥ kept to win the lead) and in 1 after Q♥. So keeping the flush is worth about 0 here. The
grade does not miss a flush; it misses where A♠ is.

**Other review puzzles.** Any puzzle whose answer turns on one hidden card that the earlier plays
give away has the same weakness: late-deal positions with few hidden cards, where a pass over
a high card or a low lead on few cards shows who holds the top card. This was not measured for
the other 35. That needs each puzzle reweighted by its own history likelihood (the policy that
played each seat). The inbox asks Brian whether to run that check.
