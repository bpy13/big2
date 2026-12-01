# Grade lines, the trivial flag and a performance measure (plan Task 43)

Status 2026-11-28: built on Task 42's labels (7 bands x 300 same-rung deals, every decision
graded by PUCT-2,000 with the belief network, decision 0010), Task 40's ladder games (38,400
games on 9,600 deals) and 4,000 new games of the network-plus-search expert (queue job 442). The
proposal is `runs/p6_grading/proposal.json`; the question to Brian is in `docs/inbox.md`. Code:
`python/big2/teach/grading/lines.py`, `accuracy.py`, `rating.py` (game-agnostic), driver
`experiments/grading_rating.py` (+ `grading_rating_job.ps1`), report `experiments/grading_report.py`
(writes `runs/p6_grading/report.md`, `tables.json`, `proposal.json`), tests
`python/tests/test_grading_lines.py` (8).

Brian, 2026-11-27: "re-adjust what moves should qualify as good or inaccurate or bad or etc." and
"we should have a better representation of the performance rather than using how often the
best/good is played, as a lot of the moves are trivial". Decision 0008 (amended): the rating is
points won with the luck subtracted, on a chess-like 0 to 3000+ scale; grade lines for single
moves stay EV loss against the expert.

## 1. Method

- **Reference.** A decision's loss is the EV of the reference's best move minus the EV of the
  move played, in points, from PUCT-2,000 (`c_puct` 2.5, belief network, exact endgame at 12 or
  fewer hidden cards); `docs/study-results/mistakes.md` §1. A deal's score has SD 27.6 points
  per seat (ladder games), so 0.25 SD, the "decides the deal" mark, is 6.9 points.
- **Trivial** (`lines.trivial`): a decision is *forced* (one legal move, usually a pass) or
  *flat* (Task 42's rule: every evaluated move's loss is under 0.2 points or its 95 % range covers
  0). Trivial decisions get no grade word and count in no score.
- **Lines** (`lines.derive_lines`): upper limits of great / good / inaccuracy / mistake, beyond
  the last a blunder. Rule: great = the reference's noise (median 95 % half-width of a paired
  loss, at least 0.2); good = the loss the top rung (`net`, the raw hour-24 network) exceeds on
  10 % of its graded decisions; inaccuracy = the loss it exceeds on 3 %; mistake = the loss the
  app's `medium` rung exceeds on 3 %. Values are rounded to the nearest half point; a line under
  1.5x the one below is lifted to 1.5x.
- **APL** (`accuracy.apl`): mean points lost per graded decision. **Accuracy**: mean over graded
  decisions of `100 * exp(-loss / s)`, `s` such that a loss on the inaccuracy line scores 50.
  **Rating from APL**: least squares of the rungs' luck-removed rating against `ln(APL)`.
- **Luck-removed rating** (`rating.py`): the luck of a deal is the score each seat gets when the
  hour-24 network plays all four seats of that deal, averaged over `m` sampled games at
  temperature 1 (`m = 16` here; one top-move game for `m = 0`). A seat's *margin* is its score
  minus its luck. Strengths `s` (points a deal) are the least-squares fit of margin =
  `s_seat - mean(s at the table)` (additive, zero-sum). Rating = `3000 * (s - s_random) /
  (s_net - s_random)`: random play is 0, the raw network 3000, and the expert with search lands
  wherever its margin puts it. 95 % ranges by bootstrap over deals. The luck term depends on the
  deal alone, so every player at the table is corrected by the same rule (no cap at the expert).

## 2. Trivial decisions

| band (rung Elo) | decisions | forced | flat | trivial | graded |
|---|---:|---:|---:|---:|---:|
| net-t4.34 (1096) | 16,952 | 47.1 % | 1.7 % | 48.7 % | 8,689 |
| easy (1161) | 13,159 | 46.4 % | 1.5 % | 47.9 % | 6,858 |
| medium (1200) | 13,844 | 43.0 % | 1.7 % | 44.6 % | 7,663 |
| hard (1222) | 13,096 | 41.5 % | 1.8 % | 43.2 % | 7,435 |
| net-t1 (1230) | 13,472 | 47.3 % | 1.5 % | 48.9 % | 6,889 |
| expert (1236) | 12,543 | 43.6 % | 1.3 % | 44.8 % | 6,922 |
| net (1248) | 13,138 | 46.1 % | 1.6 % | 47.7 % | 6,875 |

Almost half of all decisions are trivial, nearly all of them forced passes. The rule is Task 42's
(default 1 of the task); nothing argued for a change: flat decisions are only 1.3-1.8 %, and the
proposed great line (0.5) already absorbs small differences on the graded ones.

## 3. Lines

Noise: the median 95 % half-width of a graded, non-best move's loss is 0.483 points (0.44-0.53 by
band). Loss exceeded on a share of each band's graded decisions:

| band | 10 % | 5 % | 3 % | 1 % |
|---|---:|---:|---:|---:|
| net-t4.34 | 5.67 | 8.72 | 11.40 | 18.49 |
| easy | 4.39 | 7.11 | 9.84 | 19.70 |
| medium | 4.29 | 7.18 | **9.73** | 15.74 |
| hard | 4.01 | 6.70 | 9.21 | 14.82 |
| net-t1 | 2.92 | 5.44 | 7.75 | 13.49 |
| expert | 3.45 | 5.44 | 7.02 | 11.40 |
| net | **2.72** | 5.08 | **6.99** | 11.96 |

The rule gives 0.48 / 2.72 / 6.99 / 9.73. Rounded to the half point: 0.5 / 2.5 / 7.0 / 9.5; the
mistake line is under 1.5 x 7.0, so it is lifted to **10.5**.

**Proposed lines: great <= 0.5, good <= 2.5, inaccuracy <= 7.0, mistake <= 10.5, blunder above**
(D102: 0.2 / 0.69 / 2.75 / 6.86). Reasons: 0.5 is the reference's own noise, so "great" means
"not distinguishable from the best"; 2.5 is what the strongest bot without search exceeds on
one graded decision in nine; 7.0 is both the top rung's 3 % tail and the old "decides the deal"
mark (0.25 SD of a deal's score, D102's blunder line); 10.5 keeps the 1.5x spacing (0.38 SD of a
deal). Compared with D102 every line but the first moves up by 2-4x: under the new reference even
the raw network loses more than D102's 2.75 on 10 % of graded decisions, so D102's words were
calling a tenth of the expert's own moves mistakes.

Word shares over graded decisions, D102 lines:

| band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| net-t4.34 | 48.5 % | 9.3 % | 20.6 % | 14.1 % | 7.4 % |
| easy | 60.0 % | 8.9 % | 15.6 % | 10.2 % | 5.3 % |
| medium | 54.7 % | 9.2 % | 19.7 % | 11.0 % | 5.4 % |
| hard | 59.2 % | 8.9 % | 17.1 % | 10.0 % | 4.9 % |
| net-t1 | 65.8 % | 8.5 % | 15.1 % | 7.0 % | 3.6 % |
| expert | 64.8 % | 7.6 % | 15.1 % | 9.3 % | 3.2 % |
| net | 69.6 % | 7.5 % | 13.0 % | 6.8 % | 3.1 % |

Proposed lines:

| band | great | good | inaccuracy | mistake | blunder |
|---|---:|---:|---:|---:|---:|
| net-t4.34 | 54.6 % | 22.2 % | 16.0 % | 3.5 % | 3.6 % |
| easy | 66.0 % | 17.0 % | 11.8 % | 2.4 % | 2.7 % |
| medium | 60.8 % | 21.0 % | 12.9 % | 2.8 % | 2.5 % |
| hard | 65.1 % | 18.7 % | 11.5 % | 2.5 % | 2.1 % |
| net-t1 | 71.4 % | 17.1 % | 7.9 % | 1.7 % | 1.8 % |
| expert | 69.9 % | 16.5 % | 10.5 % | 1.7 % | 1.3 % |
| net | 74.9 % | 14.2 % | 8.0 % | 1.6 % | 1.4 % |

Repeatability (Task 42's relabels of 2,522 graded decisions): the same word on a new seed 84.6 %
under D102, **88.1 %** under the proposed lines; under the rules-only belief 82.2 % and 87.5 %.
Most remaining changes are moves that were best on one seed and lost a little on the other.

## 4. Accuracy, APL and today's best-or-good share

`s` = 7.0 / ln 2 = 10.1, so a move's accuracy is 100 at loss 0, 78 at the good line, 50 at the
inaccuracy line, 35 at the mistake line, 14 at a 20-point blunder. A game is one seat of one deal.

| band | rung Elo (Task 40) | luck-removed rating | graded decisions | APL | per-game APL SD | accuracy | per-game SD | best-or-good share (loss <= 2.5) | games for +-100 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| net-t4.34 | 1096 | 1557 | 8,689 | 1.919 | 1.98 | 87.2 | 9.4 | 76.9 % | 1,350 |
| easy | 1161 | 1989 | 6,858 | 1.489 | 2.23 | 90.1 | 9.5 | 83.0 % | 2,857 |
| medium | 1200 | 2305 | 7,663 | 1.467 | 1.46 | 90.5 | 8.5 | 81.8 % | 1,259 |
| hard | 1222 | 2425 | 7,435 | 1.326 | 1.61 | 91.5 | 8.7 | 83.9 % | 1,867 |
| net-t1 | 1230 | 2871 | 6,889 | 1.004 | 1.31 | 93.5 | 7.5 | 88.5 % | 2,160 |
| expert | 1236 | 2712 | 6,922 | 1.017 | 1.21 | 93.0 | 7.7 | 86.4 % | 1,806 |
| net | 1248 | 3000 | 6,875 | 0.886 | 1.13 | 94.2 | 7.0 | 89.0 % | 2,068 |

- **Rating from APL**: rating = 2828 - 1818 x ln(APL), RMS residual 103 rating points over the
  seven rungs. The per-game spread of APL is larger than its mean, so an APL-based estimate
  needs 1,300-2,900 games for +-100 (95 %); about 150-300 games for +-300.
- **Ordering.** Spearman rank correlation with the rungs' order, over the seven rungs: APL and
  accuracy 0.964 against Task 40's per-deal Elo and 1.000 against the luck-removed rating;
  today's best-or-good share 0.929 and 0.964. Over single games (one seat of one deal, 28,000
  games, against the seat's rung rating): APL and accuracy 0.295, best-or-good share 0.247. APL
  and accuracy order the rungs perfectly and single games a little better than the share does;
  a single game is a noisy measure under any of them.
- The APL-based estimate caps at the expert (its APL is 0 by construction), which is why it is a
  secondary "performance" number, not the rating (decision 0008 amended).

## 5. Luck-removed rating

Luck = mean score of each seat over 16 sampled games of the hour-24 network playing all four
seats (26 ms a game; 12,700 deals in 9 minutes on 8 threads, queue job 443). Games: Task 40's
38,400 ladder games plus 4,000 new games of `puct2000` (PUCT-2,000 with the belief network,
Task 42's reference, standing in for Task 39's unpicked budget) against `net` and `expert`,
ABAB, 500 duplicate deals each (job 442). 42,400 games on 10,600 deals.

| bot | strength (points a deal) | **rating** | 95 % range | half A | half B |
|---|---:|---:|---:|---:|---:|
| random | -20.74 | **0** | (anchor) | -62 | 62 |
| net-t7.07 (ladder probe) | -9.48 | 1149 | [1049, 1240] | 1092 | 1205 |
| net-t4.34 | -5.48 | 1557 | [1470, 1637] | 1518 | 1596 |
| greedy (`easy`) | -1.24 | **1989** | [1936, 2046] | 2016 | 1962 |
| net-t2.66 (ladder probe) | +1.02 | 2220 | [2088, 2352] | 2142 | 2298 |
| Q-network (`medium`) | +1.85 | **2305** | [2252, 2360] | 2355 | 2254 |
| ISMCTS-500 (`hard`) | +3.03 | **2425** | [2346, 2518] | 2518 | 2331 |
| ISMCTS-10,000 (old `expert`) | +5.85 | **2712** | [2661, 2767] | 2743 | 2682 |
| net-t1 | +7.41 | 2871 | [2815, 2925] | 2860 | 2883 |
| hour-24 network, top move (`net`) | +8.67 | **3000** | (anchor) | 3025 | 2975 |
| network + PUCT-2,000 (new expert) | +9.13 | **3047** | [2981, 3111] | 3066 | 3029 |

`c` = 102 rating points per point of margin a deal (the 29.4-point gap between random and the
network spans 3000). Where the six bots sit: random 0, easy 1989, medium 2305, hard 2425, old
expert 2712, raw network 3000; the new expert 3047 (it beats the raw network by 0.27 +-0.19 a
deal in direct play, Task 52 measured +0.34). `net-t1` (2871) rates above the old `expert`
(2712) on points although Task 40's per-deal Elo had them level (1230 vs 1236): the two measures
differ (points vs who finishes ahead), and the direct pairing is -0.95 +-0.21 a deal for `expert`.

**Unbiased.** (1) The luck term is a function of the deal alone. In a duplicate design (every name
in every seat of the deal once) the luck terms of one name sum to exactly zero over the deal, so
the fitted strengths with luck removed equal the raw-points fit to the last digit (checked:
`m = 0`, `m = 4` and `m = 16` give the same ratings); only the per-game noise changes. (2) Equal
players come out equal: each name split into halves A and B by rotation parity rates the same
within noise (columns above; the widest gap, `hard`, is 187 points on 800+800 games, 1.5 SE).
(3) Same-rung tables (Task 42's deals, four equal seats): the mean margin by seat is within
+-2.7 points of 0 everywhere, inside 2 SE except `easy` seats 0/1 (-2.65 / +2.56, SE 1.3). (4) A
player stronger than the network rates above it: `puct2000` at 3047.

**Variance cut.** Over every seat of every game, score SD 27.6 -> margin SD 22.2, a 35.3 % cut
of the variance; the duplicate leave-one-out baseline (same hand, the deal's other three games)
cuts 32.9 %. One sampled self-play game varies with SD 16.0 around the deal's expectation, so the
cut is 3.6 % with one top-move game, 29.0 % with 4 samples, 35.3 % with 16, and at most 37.4 %
with the exact expectation: **the cards decide a bit over a third of a seat's score variance;
the rest is play.** On same-rung tables the cut is 12 % for the weakest band and 44-74 % for
`medium` and above (weak players' own randomness dominates their results).

**Additive model.** Observed vs predicted margin over the 29 pairings (two seats of `a` per game):
25 agree within 1.5 SE; `easy`-`hard` (-1.30 vs -2.14, SE 0.41), `hard`-`net-t1` (-1.50 vs -2.19,
0.36) and `expert`-`hard` (+0.94 vs +1.41, 0.39) are off by 1.2-2 SE; a 1-point margin is 100
rating points.

**A player's rating after each deal.** `R <- R + K * c * (margin - expected margin)` with
expected margin = `(R - mean of the four seats' ratings) / c` and `K = max(1 / (n + 21), 1 / 400)`
(the start rating counts as 20 deals; after 400 deals a fixed step). Precision of a rating that
is the mean margin of n deals (95 % half-width, margin SD 21.1 against the model):

| deals | 10 | 50 | 100 | 400 | 2,000 |
|---|---:|---:|---:|---:|---:|
| +- rating | 1,335 | 597 | 422 | 211 | 94 |

So +-100 needs about 1,800 deals, +-300 about 200. The fixed step 1/400 leaves a jitter SD of 76
points on a player whose strength does not change and follows a changed strength within a few
hundred deals. The app should show the half-width beside the rating (or hide the rating until
about 50 deals).

## 6. Proposal (in `runs/p6_grading/proposal.json`) and hand-over

1. Trivial = forced or flat (Task 42's rule); no grade word, in no score.
2. Lines great / good / inaccuracy / mistake = 0.5 / 2.5 / 7.0 / 10.5 points, blunder above.
3. Accuracy = mean of `100 * exp(-loss / 10.1)` over graded decisions; APL beside it; the
   APL-based rating (2828 - 1818 ln APL) shown as "performance this game" if at all.
4. Rating = points won minus luck (16 self-play samples of the expert's network on the deal),
   additive model, random 0 / raw network 3000, `c` = 102 a point, update with K = max(1/(n+21),
   1/400); show the +- half-width.

Hand-over for hk-games plan Tasks E2 and E3: `runs/p6_grading/proposal.json` (keys `trivial`,
`lines`, `accuracy_s`, `elo_from_apl`, `rating`) and Brian's answer in `docs/inbox.md`. The luck
term needs the hour-24 network on the device (16 forward-pass games of about 40 decisions, about
0.2 s in WebAssembly at 0.25 ms a pass).

## 7. Chess-style rating on a luck-adjusted win chance (plan Tasks 68, 68b)

Status 2026-12-02 (Task 68b refit of Task 68). Brian, 2026-12-01: "I'd like it to match the chess
one, so it becomes intuitive to people", "all 4 games should use the same config, meaning the
best bot probably at slightly different elos", "you can't win 10 out of 11 with these cards game
unlike chess, so still need adjustment". Brian, 2026-12-02: "should subtract as much luck as
possible. It's fine for weaker tables to be noisier", "I insist that players should sit near 1500,
or at least below 2000", "maybe 0 elo shouldn't be random (so random probably negative ...)",
"don't pin the best bot at 3000", "elo should be set above 0 (meaning your real elo can be
negative but display can never drop below 0)", and, on where the 1500 point goes: "it doesn't
matter, decision is irrelevant without real player data. Just pick b for now".

§5's rating is linear in points a deal; this section turns the same games into a **win chance**,
the way chess ratings read. Code: `python/big2/teach/grading/chess.py` (game-agnostic), driver
`experiments/chess_rating.py` (writes `runs/p6_chess/refit/report.md`, `report.json` and the
graph; Task 68's run stays in `runs/p6_chess/report.*`), tests `python/tests/test_grading_chess.py`
(10). No new games: Task 40's 38,400 ladder games and Task 43's 4,000 games of `puct2000`, 10,600
deals, with Task 43's luck terms (16 sampled self-play games of the hour-24 network a deal).
**These games were played under the rules before 2026-12-01** (Task 65 changed the defaults: 包
on, 頂大 optional, A-2-3-4-5 top); the ladder should be replayed under the new rules before the
numbers go into the app (cheap except the ISMCTS-10,000 games, about 4 thread-h).

### 7.1 The shared config (one for all four games)

1. **Adjusted score of a seat** = its score - its luck (`LUCK_WEIGHT` = 1 at every table). Luck =
   the deal's expected score for that seat when the game's reference bot plays every seat (§5).
   Task 68's weight `min(1, 0.25 + R / 4000)` is dropped (Brian: subtract as much luck as
   possible); 7.3 shows what that costs at weak tables.
2. **Win.** Two seats of a table: the one with the higher adjusted score wins the deal (equal:
   half). Over a **session of 265 deals** (`SESSION_DEALS`), the one with the higher summed
   adjusted score wins the session.
3. **Scale.** Elo's own normal model: a gap of `D` points means the stronger side wins a session
   with chance `Phi(D / 299.6)`, so **400 points = 10 : 1 (90.9 %) over 265 deals**, 200 points
   = 74.8 %. The anchor is **random play = -750** (`RANDOM_RATING`) in every game; **the best bot
   is not pinned**: it lands where its results put it (Big 2: 2995). Ratings may be negative;
   **the app shows `max(0, rating)`** (`chess.display_rating`).
4. **Fit** (bots): for each pairing, the per-deal adjusted difference has mean `mu` and SD
   `sigma`; the session's win chance is `Phi(sqrt(265) x mu / sigma)`, so the target gap is
   `299.6 x sqrt(265) x mu / sigma`. Ratings are the weighted least-squares fit of every
   pairing's target gap (inverse-variance weights from the per-deal means), random pinned at
   -750. Weak and strong bots are chained through the probes between them, and no pair's chance
   is estimated from win counts, so none saturates. 95 % ranges: 100 bootstrap resamples over
   deals.
5. **Per deal (the app's gain/loss, hk-games E22).** One deal is a session of 1: a seat of rating
   `R` beats a seat of `R'` on adjusted score with chance `E = Phi((R - R') / (299.6 x
   sqrt(265)))`. After a deal, `R <- R + (K / sqrt(265)) x sum over the other three seats of
   (result - E)`, `K = 20` (1.23 a deal and opponent): 265 deals move a rating about as much as
   one chess game. `chess.deal_update` implements it; the app stores the raw rating and shows the
   floor.

**Why 265 deals and -750.** Ratings scale with the square root of the session length (every gap
doubles at four times the deals), and the anchor shifts them all, so the two together set where
two bots land. Brian asked for the best bot near 3000 and players near 1500 (at least below
2000). Nobody knows yet where players sit, so two readings were put to him, both with Big 2's best
bot near 3000: (a) the `medium` bot near 1500 (random -2000, 470 deals), (b) the `easy` bot near
1500 (random -750, 265 deals). He picked (b) "for now". Both are settings (`RANDOM_RATING`,
`SESSION_DEALS`); the other three games copy them unchanged and their best bots land where their
results put them. For any anchor `A`, the session that puts Big 2's best bot at exactly 3000 is
`((3000 - A) / 230.0)^2` deals: A = -2500: 572, -2000: 472, -1500: 383, -1000: 302, -750: 266.

**What a gap means** (win chance of the stronger side, model):

| gap | per deal (b) | per 150 deals (b) | per 265-deal session (b) | per deal (a) | per 470-deal session (a) |
|---:|---:|---:|---:|---:|---:|
| 100 | 50.8 % | 59.9 % | 63.1 % | 50.6 % | 63.1 % |
| 200 | 51.6 % | 69.2 % | 74.8 % | 51.2 % | 74.8 % |
| 400 | 53.3 % | 84.2 % | 90.9 % | 52.5 % | 90.9 % |
| 800 | 56.5 % | 97.8 % | 99.6 % | 54.9 % | 99.6 % |

So a 400-point gap is chess's 10 : 1 only over a 265-deal session (about a dozen evenings of
play); over one deal it is 53 %, over 150 deals 84 %. Weaker than chess per game, as accepted in
the plan.

### 7.2 The Big 2 ladder on the new scale

| bot | **rating (b)**, 265 deals, random -750 | 95 % range | shown in app | (a) 470 deals, random -2000 | Task 68 (random 0, luck weight by rating, 150 deals) | points rating (§5) |
|---|---:|---:|---:|---:|---:|---:|
| random | **-750** | (anchor) | 0 | -2000 | 0 | 0 |
| probe: network τ 7.07 | 434 | [334, 557] | 434 | -424 | 1060 | 1149 |
| probe: network τ 4.34 | 965 | [846, 1091] | 965 | 284 | 1516 | 1557 |
| `easy` (greedy) | **1489** | [1409, 1564] | 1489 | 981 | 1916 | 1989 |
| probe: network τ 2.66 | 1834 | [1680, 2002] | 1834 | 1441 | 2232 | 2220 |
| `medium` (Q-network) | **1882** | [1800, 1949] | 1882 | 1506 | 2218 | 2305 |
| `hard` (ISMCTS-500) | **2050** | [1929, 2191] | 2050 | 1729 | 2347 | 2425 |
| old `expert` (ISMCTS-10,000) | **2440** | [2376, 2526] | 2440 | 2249 | 2629 | 2712 |
| probe: network τ 1 | 2717 | [2640, 2799] | 2717 | 2617 | 2845 | 2871 |
| hour-24 network, top move | **2888** | [2805, 2984] | 2888 | 2846 | 2965 | 3000 (anchor) |
| network + PUCT-2,000 | **2995** | [2870, 3114] | 2995 | 2987 | 3045 | 3047 |

(a)'s 95 % ranges are (b)'s stretched by `sqrt(470 / 265)` = 1.33 about random; both are in
`runs/p6_chess/refit/report.md`.

![Big 2 ladder on the chess-style scale](../img/chess-rating/ladder.png)

How the ladder changes with the session length, random fixed at -750 (every gap scales by
`sqrt(N / 265)`):

| session (deals) | easy | medium | hard | old expert | network | network + PUCT-2,000 |
|---:|---:|---:|---:|---:|---:|---:|
| 50 | 222 | 393 | 466 | 636 | 830 | 877 |
| 150 | 934 | 1230 | 1357 | 1650 | 1987 | 2067 |
| **265** | **1489** | **1882** | **2050** | **2440** | **2888** | **2995** |
| 470 | 2231 | 2756 | 2979 | 3499 | 4096 | 4237 |

Removing the whole luck term instead of Task 68's weighted share lowers every bot's gap to
random (random's results follow the cards least, 7.3), so with Task 68's 150 deals the best bot
would sit at 2067; the longer session puts it back near 3000.

**Checks of the model** (`runs/p6_chess/refit/report.md`, every pairing):
- *Session model*: sessions drawn from each pairing's deals (one seat pair a deal, 1,000 draws)
  against `Phi`: within 0.05 on 26 of 29 pairings at 265 deals (25 at 150); the 3 misses are
  `hard`'s (200 deals each): `easy`-`hard` 0.030 model vs 0.122 drawn, `hard`-`medium`
  0.713 vs 0.598, `expert`-`hard` 0.904 vs 0.834.
- *Additivity*: fitted gaps agree with each pairing's own target within 2 SE on 28 of 29
  pairings; the miss is network vs random (fitted 3638, own target 3394 ± 84): the normal model
  treats random's skewed results (it rarely wins, and loses big) as if spread like the others'.
  Random's place therefore carries more doubt than its zero-width range suggests; that is why the
  anchor is a setting and only the gaps between sensible players matter for the app.
- *Per deal*: within 0.035 of the observed deal win rate for every pairing less than about 660
  points apart; too low for far pairings (network vs random: 0.77 model, 0.84 observed).

**Where players would fall: a guess until real players have ratings.** The app's dev database has
5 rated Big 2 deals from 2 players (Task 68), so there is no histogram. On (b), a player as good as
`easy` reads about 1500, one as good as `medium` 1880, `hard` 2050; 1500 is a beginner who plays
sensibly but greedily. **How to check it later:** once rated players exist (hk-games E22, a few
hundred deals each for a few dozen players), fit their ratings with the same method (their deals
against the bots, luck subtracted) and histogram them. If the median is far from 1500, move both
settings together so the best bot stays near 3000: pick the anchor `A` and set `SESSION_DEALS =
((3000 - A) / 230)^2` (the 230 is Big 2's best bot's one-deal gap to random; refit it on the new
rules first). Each game's best bot then lands where its own results put it; nothing else changes.

### 7.3 Luck adjustment and variance

Variance of the per-deal adjusted difference between two seats, relative to raw points (`cut` =
1 - Var(adjusted) / Var(raw)), whole luck term, selected pairings of the 29 (Task 68's weighted
share for comparison):

| table | whole luck term (Task 68b) | Task 68's weight `0.25 + R / 4000` |
|---|---:|---:|
| random vs τ 7.07 | **-67 %** | +15 % |
| random vs τ 4.34 | -23 % | +20 % |
| random vs `easy` | -12 % | +21 % |
| τ 4.34 vs τ 7.07 | -29 % | +23 % |
| `easy` vs τ 7.07 | -5 % | +23 % |
| `easy` vs `medium` | +25 % | +37 % |
| `expert` vs `hard` | +50 % | +52 % |
| `net` vs PUCT-2,000 | +74 % | +74 % |

With the whole network luck term, 5 of 29 pairings get **more** variance, all with random or the
τ 7.07 / 4.34 probes (below `easy`, under 1500 on the new scale): weak players' results follow
the cards less than the network's do, so subtracting the network's expectation adds noise there.
From `easy` upward every pairing gains (cut +24 % to +74 %). Brian accepted the noise at weak
tables ("It's fine for weaker tables to be noisier"): it makes a beginner's rating move about
the right amount on average but jump more deal to deal. Each game checks the cut on its own
ladder.
