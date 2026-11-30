# Puzzle big2-easy-6579700035-47, solved over every split (plan Task 64)

This puzzle comes from deal 6579700035, which the `easy` band bots played. You (seat 1) are to
play over seat 4's 7♠, holding 3♣ 4♦ 4♠ 8♦ 9♦ 9♠ Q♦. Seats 2, 3 and 4 hold 2, 1 and 4 of the
7 cards you cannot see: 4♣ 7♣ 7♦ 8♣ 8♥ 9♥ J♦. That gives 7!/(2!·1!·4!) = **105 splits**.
Engine seats are app seats minus 1. Brian's "seat 1" (the 2-card seat) is app seat 2.

## Method

- **Every split solved exactly with every hand open.** For each of the 105 splits and each
  legal move (pass, 8♦, 9♦, 9♠, Q♦), the rest of the deal is solved by max^n: every player
  sees every card and plays for their own settlement score. The solver is the library's
  `Endgame`, which is the same one `infoset_endgame` uses for each deal.
- **Then averaged over the splits** (PIMC-style), two ways:
  - **Uniform:** every split counts the same.
  - **History weights:** the `belief="history"` rule with the hour-36 network. A split's
    weight is the product, over every earlier decision of seats 2-4, of the network's prior
    for the move actually played with that split's cards. Forced moves count 1. No split is
    ruled out by the history or the last-card duty.
- **This is what `infoset_endgame` computes.** Its uniform run with `infoset_max_cards`
  raised gives the same numbers. The default limit is 10 and this position has 14 cards in
  hands, which is why the puzzle search did not use it.
- **What "exact" means here.** It is exact for the open-card game. It is not the hidden-card
  game the players actually face:
  - Every player is assumed to see all cards after this move.
  - You get to play each split as if you knew it, so your value is overstated wherever the
    right follow-up depends on the split.
  - The opponents play perfectly against cards they could not see.
  - Solving the true hidden-card game exactly for 4 players is not feasible here.
- **Caveat on the history weights.** They assume the other seats played the hour-36
  network. The deal was in fact played by `easy` band bots, so the weights are only
  approximately right.
- **Checks.**
  - The weights from `HistoryWeights.log_lik` equal a plain replay of the history on all 105
    splits.
  - The orchestrator got the same EVs with `analyze(..., infoset_endgame=12,
    infoset_max_cards=14)`.
  - The program is `crates/search/examples/puzzle47_exact.rs`. It runs in 9 s and writes one
    row per split to `runs/p6_puzzle47/splits.csv`.

## EV per move (your points)

| move | uniform | history weights | search (PUCT, puzzle file) |
|---|---|---|---|
| 8♦ | -5.19 | **+1.99** | +3.15 |
| pass | -8.91 | -1.94 | |
| Q♦ | **+0.41** | -0.79 | -1.06 |
| 9♠ | -4.06 | -5.35 | |
| 9♦ | -4.28 | -6.53 | |

With uniform weights, Q♦ is best. With history weights, 8♦ is best by 2.8 points over Q♦,
which agrees with the search's pick and roughly with its numbers.

## Who holds J♦

| | seat 2 (2 cards) | seat 3 (1 card) | seat 4 (4 cards) |
|---|---|---|---|
| uniform | 28.6 % (2/7) | 14.3 % | 57.1 % |
| history weights | **0.02 %** | 0.4 % | **99.6 %** |

Brian's reasoning holds when seat 2 has J♦. Among those splits, history-weighted, Q♦
scores +0.08 and 8♦ -3.81. But the history all but rules that case out.

## The heaviest splits (history weights)

The weights are concentrated: 3 splits carry 90 % of the weight, and the effective sample
size is 1.8.

| weight | seat 2 | seat 3 | seat 4 | 8♦ | Q♦ | pass | 9♠ | 9♦ |
|---|---|---|---|---|---|---|---|---|
| 71.3 % (real deal) | 7♣ 9♥ | 7♦ | 4♣ 8♣ 8♥ J♦ | +3 | -1 | -1 | -6 | -7 |
| 18.4 % | 4♣ 9♥ | 7♦ | 7♣ 8♣ 8♥ J♦ | +3 | -1 | -1 | -6 | -7 |
| 5.1 % | 7♣ 9♥ | 8♥ | 4♣ 7♦ 8♣ J♦ | -12 | 0 | -15 | 0 | -3 |
| 2.8 % | 8♣ 9♥ | 7♦ | 4♣ 7♣ 8♥ J♦ | +5 | +3 | +1 | +4 | -1 |
