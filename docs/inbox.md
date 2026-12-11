# Inbox

Questions only Brian can answer. Format: a bold title that is the question itself, then What it is,
Example, Why it matters, Options with the Default marked. The orchestrator turns each into a card.

## Open

**Big 2 hint score: retraining the position judge did not reach the mark either; ship today's build, or keep paying for fixes?** (Task 77, 2026-12-12)
- What it is: you funded a bigger fix, and the position judge (the bot's network that scores a
  position) was retrained first. Two retrainings ran, a gentle one and one ten times stronger,
  on 50,000 checker-scored positions. Neither helps on fresh decisions. The shown scores'
  gaps still mislead often, and the hint's first move is the checker's best no more often.
- Example: share is how much of the true gaps between moves the shown scores carry (1 is
  perfect, the mark 0.70), on 1,008 / 504 test decisions. Today's build: 0.38 / 0.16, first
  move best 70 % / 65 %. Perfect hidden cards and four times the thinking: 0.68 / 0.52,
  71 % / 67 %. The stronger retraining with perfect hidden cards: 0.72 on the first set but
  0.30 on the fresh one, 70 % / 67 %. The first set's gain does not carry to new decisions.
  The hand from the last card (J♣ picked, 2.8 points lost) is unchanged.
- Why it matters: option 1 stops here: the hint keeps today's error 4.5 points (was 6.7) and
  share 0.38, and hk-games can pin it now. Option 2 retrains the hidden-card guesser, but
  even perfect hidden cards stay under the mark (0.68 / 0.52), so it cannot pass alone.
  Option 3 builds a much larger training set (about 300,000 positions at 128 hidden-card
  spreads each, against 50,000 at 32 now): about 110 CPU thread-hours (some 14 hours on 8
  threads) and about an hour of GPU, estimated, with no evidence yet that it passes.
- Options: (1) ship today's build (Task 76) and close this fix; (2) retrain the hidden-card
  guesser; (3) the larger position-judge training. Default: (1).
- Note that Task 77 has cost about 20 CPU thread-hours and under a minute of GPU so far; no
  paid API. Details: `docs/study-results/2026-12-10-hint-ev-range-check.md` §13.
- Card sent 2026-12-12 (orchestrator, in chat; its pick: 1 and 3 together).

**Big 2 hint score: better guesses of the hidden cards cannot reach the mark; retrain the bot's position judge on the GPU next?** (Task 77, 2026-12-10)
- What it is: you funded a bigger fix. Its first step tested the best case for free: the hint
  was given the true spread of hidden cards the play so far allows (the checker's own). Even
  then it misses the mark. So retraining the hidden-card guesser, the planned fix, cannot pass
  alone. What is left is the bot's own judge of a position (the "value network").
- Example: you hold 3♥ 5♦ 6♣ 7♣ 8♠ T♦ T♥ J♣ K♦ K♠ A♠ 2♣ 2♥ and must beat T♠; the others
  hold 7, 8 and 8 cards. The checker says A♠ -9.4 points, 2♣ -9.5, 2♥ -9.9, J♣ -12.2. Given
  the perfect hidden cards and four times the thinking, the hint still picks J♣ and shows J♣
  -9.4, 2♣ -9.0, A♠ -8.9: the checker's order reversed, and J♣ loses 2.8 points. Over 1,008
  and 504 test decisions the best case reaches share 0.68 / 0.52 (how much of the true gaps
  between moves the shown scores carry; 1 is perfect, the mark 0.70) and best move
  71 % / 67 % (today 70 % / 65 %). Four times as many hidden-card spreads add nothing.
- Why it matters: option 1 targets what the numbers point at, but is the least proven: it costs
  GPU hours and may still miss 0.70. Option 2 follows the plan's order but, by these numbers,
  can at best reach the figures above. Option 3 ships today's build (share 0.38, best move 70 %).
- Options: (1) retrain the position judge first on the GPU, on checker-style scores from the
  mover's side, then gate again, and retrain the hidden-card guesser after if needed;
  (2) retrain the hidden-card guesser first, as planned; (3) stop here and ship today's build.
  Default: (1).
- Note that no training has run yet; cost so far is about 13 CPU thread-hours, no GPU, no paid
  API. Details: `docs/study-results/2026-12-10-hint-ev-range-check.md` §13.
- Card sent 2026-12-10 (orchestrator, in chat).
- Answer (orchestrator, 2026-12-10 ~22:10, default used): option 1, the value-network fine-tune first. Brian already chose "let's fund a bigger fix then" (GPU allowed), and stage 1 shows perfect hidden cards cannot reach the mark, so the position judge is the lever. Brian was told and can still pick 2 or 3.

**Big 2 hint score: the full fix does not fit the phone; ship what is built, or pay for a bigger fix?** (Task 76, 2026-12-10)
- What it is: you chose to wait for the full fix. Its last part was dealing the hidden cards so
  they agree with the play so far, within the phone's 800 ms. Every phone-sized way of doing
  that was tried, and none helps. So the full fix, as planned, cannot ship on the phone.
- Example: on 1,008 decisions, the build as it stands (judging from your side, and hiding the
  scores of moves tried under 30 times) cuts the score's error from 6.7 to 4.5 points. The gaps
  between serious moves go from misleading (share -0.81) to mildly helpful (0.38; 1 would be
  perfect, the proposed mark is 0.70). The best of the history-dealing tries: 64 dealt hands,
  about a quarter of the phone's 800 ms, gives error 4.9 and share -0.05, worse than the build.
  256 hands give error 4.2 but share -0.09, and cost over the phone's budget.
- Why it matters: option 1 stops short of the full fix you asked for. The hint's pick stays as
  good (best move 70 %), but its scores still compare moves only loosely (0.38 against 0.70).
  Option 2 costs a new piece of work and GPU time, with no promise it reaches 0.70.
- Options: (1) ship the build as it stands, one pin for hk-games, and accept share 0.38;
  (2) fund a bigger fix: retrain the network that guesses the hidden cards on the play so far,
  then gate again; the app waits. Default: (1).
- Note that the 504 fresh decisions (queue job 1471) were still running; the next run adds them
  here. Details: `docs/study-results/2026-12-10-hint-ev-range-check.md` §12.
- Card sent 2026-12-10 (orchestrator, in chat).
- Answer (Brian, 2026-12-10 ~20:20, in chat, after seeing a hand where the hint ranks the three moves in reverse): "let's fund a bigger fix then". So option 2: a bigger fix (retrain the hidden-card belief network, or more layouts), not phone-sized first; it should also aim to lift the best-move pick (70 %), not only the shown scores. Option 1 (ship the current build) was not chosen.
- Fresh decisions (job 1471, added 2026-12-10, slot 1): the same verdict. The build: error 4.70, share 0.16; best variant (256 layouts, too slow for the phone) 4.02, share 0.24. The bigger fix is plan Task 77.

**Big 2 hint score: should the first half of the fix go into the app now?** (Task 76, 2026-12-10)
- What it is: the engine now judges each position after a move from your side, not the next
  player's. It is built, tested and pushed in big2 (commit in the board file
  `docs/board/2026-12-10-76.md`), but hk-games does not use it yet.
- Example: before and after, on the same 1,008 decisions. The score beside the hint's move was
  6.7 points from the true EV; now 4.5. The gaps between serious moves (30 or more tries) were
  worse than useless (share -0.81: a player did better ignoring them); now they help a little
  (0.38; 1 would be perfect). The hint's pick is the same quality (best move 70 %). Deal
  `g202612100001169`: before "pass -1.5, 2♦ +4.2, 2♠ +4.5"; after "pass +5.8, 2♦ +4.2, 2♠ +4.9";
  truth +7.4, +5.7, +5.6.
- Why it matters: a hint now takes about 1.75 times as long on this PC (0.24 s to 0.42 s). On
  the phone the hint still stops at 800 ms but searches about a third less (median 1,192 to 776
  tries in the phone stand-in). Untried and few-try moves still show numbers; that part waits on
  the question below.
- Options: (1) hk-games pins the new commit now; (2) wait until the score hiding and the history
  dealing are in too, and ship once. Default: (1).
- Note that the checker's proposed pass mark (share 0.70) is not met and is not yours; set one
  if you want. Details: `docs/study-results/2026-12-10-hint-ev-range-check.md` §12.
- Card sent 2026-12-10 (orchestrator, in chat, together with the Task 75 question).
- Brian (2026-12-10 ~13:40): "let's wait for the full fix". So hk-games does not pin the first half; Task 76 goes on to the full fix (hidden cards dealt to agree with the play so far, made to fit the phone's 800 ms, and few-try moves' scores hidden), shipped once.

**Big 2 hint score: should the fix (Task 76) start with the cheap half now, and the full fix only once it fits the phone's 800 ms?** (Task 75, 2026-12-10)
- What it is: the score the Big 2 hint shows beside a move is 6.7 points from the true EV, and
  the gaps it shows between moves mislead. Task 75 found why: (a) the search judges each
  position after a move from the next player's point of view, who cannot see your cards; and
  (b) it guesses the hidden cards with the belief network, whose guesses disagree with how the
  other players have played. Fixing both brings the error to 2.2 points. Fixing (a) alone
  brings it to 4.5 and costs no extra time. Fixing (b) as tested needs about 2 seconds a
  decision on this PC, far beyond the phone's 800 ms.
- Example: deal `g202612100001169`, you hold 11 cards and must answer K♥. Today the hint says
  "pass -1.5, 2♦ +4.2", so passing looks 5.7 points worse; in truth passing is 1.6 better.
  On 1,008 such decisions the test build of both fixes gets the order of serious moves right
  where today's numbers get it backwards (share of the true differences 0.57, today -0.81).
- Why it matters: players read the scores to compare moves. Today a lower line often shows a
  higher score than the hint's pick, and an untried move shows "0.0". The hint's pick itself is
  good either way (best move 70 %), so this is about the numbers, not the advice.
- Options: (1) Task 76 builds (a) and hides scores of moves with under 30 tries now, then (b)
  once a faster way to weigh the hidden cards fits 800 ms; (2) wait and ship both together;
  (3) also show no number at all until both are in. Default: (1).
- Note that Task 76's proposed pass mark (share 0.70) is the checker's, not yours; even both
  fixes reach 0.57. Details: `docs/study-results/2026-12-10-hint-ev-range-check.md` §9-11.
- Card sent 2026-12-10 (orchestrator, in chat).
- Brian (2026-12-10 ~13:40): "let's wait for the full fix". So hk-games does not pin the first half; Task 76 goes on to the full fix (hidden cards dealt to agree with the play so far, made to fit the phone's 800 ms, and few-try moves' scores hidden), shipped once.

## Answered

**Grade words, accuracy and the luck-removed rating: do these settings go into the app?** (Task 43)
- What it is: how the app grades one move, scores one game, and rates a player. (1) A move's loss
  is the points the expert's search says it gave away. Trivial moves (only one legal move, or
  every move worth the same within noise) get no word and count in nothing; that is about half
  of all moves. (2) Words by loss in points: great up to 0.5, good up to 2.5, inaccuracy up to
  7, mistake up to 10.5, blunder above (today: 0.2 / 0.69 / 2.75 / 6.86). (3) A game's accuracy
  (0-100) is the average of `100 x exp(-loss / 10.1)` over its non-trivial moves, so a loss of 7
  scores 50; the average points lost (APL) is shown beside it. (4) The rating is points won
  minus the luck of the cards: the luck of a deal is what the expert's network scores when it
  plays all four seats of that deal (16 sampled games). Random play is 0, the raw network 3000,
  and the network with search lands at 3047. A player's rating moves after each deal by
  `K x 102 x (points minus luck minus what the table's ratings predict)`, K = 1/(deals + 21)
  until it reaches 1/400. Details: `docs/study-results/grading-template.md`,
  `runs/p6_grading/proposal.json`.
- Example: in Task 42's games the raw network (the best bot without search) loses more than 2.75
  points on 10 % of its non-trivial moves, so today's lines call a tenth of the expert's own moves
  mistakes; under the new lines it plays 75 % great, 14 % good, 8 % inaccuracy, 3 % mistake or
  blunder. Where the six bots sit on the new scale: random 0, easy (greedy) 1989, medium
  (Q-network) 2305, hard (ISMCTS-500) 2425, old expert (ISMCTS-10,000) 2712, raw hour-24 network
  3000; new expert (network + PUCT-2,000) 3047 [2981, 3111]. A player who has played 100 deals
  has a rating known to about +-420; after 400 deals +-210; after 2,000 deals +-95 (the cards
  decide about a third of a deal's score; the luck term removes 35 % of the variance, the most the
  method can reach is 37 %).
- Why it matters: every grade word players see, the accuracy number on each game, and the rating
  shown on the ladder and used to match puzzles; hk-games Tasks E2 and E3 build from this file.
- Options: (a) take the proposal as it stands (lines 0.5 / 2.5 / 7 / 10.5, accuracy as above,
  rating with the raw network at 3000 and the new expert at 3047, show the APL-based estimate
  only as "performance this game"); (b) same, but pin the new expert at 3000 (then the raw network
  is 2954, old expert 2670, medium 2270); (c) keep today's lines (0.2 / 0.69 / 2.75 / 6.86) and
  take only the trivial rule, accuracy and rating. Default: (a).
- Card sent 2026-11-28 (orchestrator).
- Closed 2026-12-08 (orchestrator, on Brian's "most questions should be answered by the progress we made over the time, please check accordingly"): rating part overtaken by the chess-style scale (Tasks 68/68b, Brian 2026-12-02 "Just pick b for now"; levels 2026-12-07 "big2 (a) is fine"). Grade words and accuracy: the lab's lines go into the app for now (orchestrator's call, the same answer Brian gave for 13 cards on 2026-12-03 and Dou Dizhu on 2026-12-06, "yes, use them for now"); told Brian, he can change it.

**Late in the deal the bot is mostly right but not exact. Train on exact endgame answers?** (Task 54)
Card sent 2026-11-29 (with the B3-02 card; Task 56 since tests the history weighting first)
- What it is: 300 late decisions per band from the hour-24 network's own games, each checked
  against the exact answer (every hidden-hand deal solved, weighted by how likely it makes the
  plays so far). Up to 12 cards left in all hands: the raw network picks a best move 87.7 % of
  the time and loses 0.14 points a decision; PUCT-2000 (the new expert) 92.3 %, 0.07. At 13-16
  cards: network 80.7 %, 0.17; PUCT 83.0 %, 0.13. EV error is near zero on average (within
  ±0.3) but off by 1.0-1.6 points per position (mean absolute; network 0.96 / 1.61, PUCT
  0.71 / 1.42). Details: `docs/study-results/endgame-accuracy.md`.
- Example: 15 cards left, you hold 3♣ 4♦ 9♣ J♦ J♣ and must beat 3♥. J♦ is best (+2.9). The
  network plays 9♣ (-3.0) and thinks it is worth +5.0; PUCT plays 4♦ (-4.0).
- Why it matters: exact answers are cheap here (0.45 s a position up to 12 cards, 14 s at
  13-16, one thread), so about 100,000 exact training positions cost ~12 CPU-hours up to 12
  cards, ~400 at 13-16; from 17 cards they cost 0.04-100 CPU-hours each, so exact labels stop at
  16. The gain on offer is small (0.1-0.2 points a late decision); whether better late values
  carry back to earlier play is untested. The truth credits the mover with seeing the cards
  later in the deal, so it is slightly optimistic.
- Options: (a) a task that fine-tunes the network on exact labels up to 12 cards (~12 CPU-h,
  plus a few GPU-h) and checks its play against today's network; (b) the same up to 16 cards
  (~400 CPU-h); (c) no training on exact endgames for now. Default: (a).
- Closed 2026-12-08 (orchestrator, on Brian's "most questions should be answered by the progress we made over the time, please check accordingly"): overtaken: it concerned the hour-24 network; Tasks 55 to 61 took the history-search route instead and decision 0012 records the extra training as not started. Reopen only if Brian asks.

**B3-02: Q♥ is not a blunder. Drop it from the puzzles, or keep it with J♣ and Q♥ both graded good?** (Task 53)
- What it is: an exact solve of B3-02 (seat 0 to beat 10♠, holding 3♣ 4♣ 5♣ 6♦ 7♦ 9♠ 10♣ J♣ Q♥).
  With the real hands: J♣ -40, Q♥ **-39**, pass -46. Over all 4,620 possible deals of the hidden
  cards, weighted by how likely each makes the earlier plays (the net-t1 policy all seats used):
  J♣ -40.0, Q♥ **-39.0**, pass -46.0. So Q♥ is 1 point better, not 12.5 worse.
- Example: why the grade said -12.5. Its belief network puts A♠ with seat 3 only 7 % of the time
  (uniform would give 18 %). The history makes it certain: seat 1 passed on your A♥ (with A♠ it
  almost always beats it), and seat 3 led 10♠ with three cards left. With A♠ in seat 1's hand
  instead, J♣ would be about 30 points better, because Q♥ is needed later to beat seat 3's J♠.
  The grade's search is fine: with the same belief the exact answer is also about -15.
  Your club-flush point: the flush is never played in any exact line, because seat 3 goes out
  within two plays (A♠, then 4♠). Q♥'s edge is only that seat 1 cannot overtake it with J♠
  (Q♦ is lower), so seat 1 keeps 6 cards. Details: `docs/study-results/b3-02-exact.md`.
- Why it matters: the puzzle teaches the wrong answer, and other late-deal puzzles where a pass
  or a low lead gives away the top card may share the flaw.
- Options: (a) drop B3-02 (J♣ and Q♥ are 1 point apart: no clear answer); (b) keep it with Q♥
  best and J♣ "good"; (c) as (a), plus a task that reweights the other 35 puzzles by their own
  history likelihood to find the ones with the same flaw. Default: (c).
- Card sent 2026-11-29.
- Closed 2026-12-08 (orchestrator, on Brian's "most questions should be answered by the progress we made over the time, please check accordingly"): settled: Task 62 regraded it (Q♥ is best, J♣ loses 0.96) and hk-games no longer uses it as a puzzle.

**Weighing the hidden cards by the history fixes most grading errors late in the deal. Regrade offline with it (research step 2)?** (Task 56)
Card sent 2026-11-29
- What it is: the PUCT-2000 grader now has `belief="history"`: each possible split of the
  hidden cards counts as much as it explains the earlier plays. On Task 54's spots where the
  split matters, up to 12 cards: right move 80 % → 88 %, loss 0.21 → 0.08 a decision, EV off by
  0.19 instead of 1.28. At 13-16 cards: 76 % → 81 %, EV off 0.76 instead of 1.64.
- Example: B3-02: Q♥ now 0.97 ± 0.03 points above J♣ (exact +1.0; before -12.5).
- Why it matters: grades and puzzles built on today's belief network carry these errors; the
  cost is about 0.3 s more a decision. Details: `docs/study-results/endgame-accuracy.md` §5.
- Options: (a) a task for step 2: regrade Task 42's decisions and the puzzles with the history
  rule (exact answers up to 16 cards), 35-50 thread-hours; (b) not now. Default: (a).
- Closed 2026-12-08 (orchestrator, on Brian's "most questions should be answered by the progress we made over the time, please check accordingly"): settled: done by Tasks 62, 63, 63b and 66 (Brian 2026-11-30 "Both, then deploy").

**Training the network's EV toward history search made it no more accurate. Drop the new heads?** (Task 58)
- What it is: the hour-24 network's cards-left heads were retrained on 200,000 decisions
  labelled by the history search, move choice frozen. On held-out labels they track the search
  better (off by 2.63 points instead of 3.51), but against the exact answers on Task 54's 600
  late positions they are no better: EV off by 0.96 both up to 12 cards, 1.69 vs 1.61 at 13-16.
  The grader with the new network scores the same to two decimals. Top move identical on all 600.
- Example: B3-02, network alone: Q♥ -35.2 (old -35.6, exact -39.0); the plays that place A♠ are
  older than the network's 12-action history, so the heads cannot see them.
- Why it matters: decides whether `selfplay-h24-evh` replaces anything. Details:
  `docs/study-results/endgame-accuracy.md` §7.
- Options: (a) keep the old network everywhere, file the new one as a negative result; (b) use
  the new heads anyway; (c) a follow-up giving the network a longer history. Default: (a).
Card sent 2026-11-29, card 1
- Closed 2026-12-08 (orchestrator, on Brian's "most questions should be answered by the progress we made over the time, please check accordingly"): overtaken: it concerned the hour-24 network and its variant; the app's network is now hour 88 (Brian 2026-12-05 "let's go with hour 88") and nothing uses the new heads.

**History search beats the raw network by 0.8 points a deal, but not PUCT-2000. Anything to do with it?** (Task 57)
- What it is: your head-to-head. History search (PUCT-2000, `belief="history"`) vs the raw
  hour-24 network, ABAB, 1,200 duplicate deals (stopped at the 25 thread-hour cap; ±0.25 would
  need ~4,100): +0.78 [+0.30, +1.25] points a deal, win rate 25.2 % / 24.8 %. Against PUCT-2000
  with the belief net (625 deals a lineup, stopped on your call): ABAB -0.19 [-0.62, +0.24],
  1+3 +0.32 [-0.11, +0.73], no measurable difference.
- Example: Task 39's plain PUCT-2000 vs the same raw network made +0.41 [+0.07, +0.75] in ABAB;
  history search's +0.78 is within that range. It costs 0.65 s a move vs 0.0 for the network.
- Why it matters: the history rule fixes late grading errors (§5) but does not win measurably
  more in play than today's search. Details: `docs/study-results/endgame-accuracy.md` §6.
- Options: (a) information only, keep the play bot as is; (b) a longer match vs PUCT-2000 to
  settle a smaller gap (~±0.25 needs ~85 thread-hours). Default: (a).
Card sent 2026-11-29, told in chat (information only)
- Closed 2026-12-08 (orchestrator, on Brian's "most questions should be answered by the progress we made over the time, please check accordingly"): settled: the expert is the raw hour-88 network (Brian 2026-12-06 "yes, go ahead"), hints and reviews keep today's search (Task 60, Brian 2026-11-30 "c: no switch yet"), history search stays for offline grading (decision 0012).

**Big 2 ladder on the refitted chess-style scale: easy 1489, medium 1882, hard 2050, best bot 2995, random -750 (shown as 0). Keep this as the shared config for now?** (Task 68b, checkpoint)
- Card sent 2026-12-02 (orchestrator chat). ANSWER: Brian, 2026-12-02: "it doesn't matter, decision is irrelevant without real player data. Just pick b for now" = keep it for now; revisit with real players' ratings.
- What it is: the refit with your answers: the whole luck term at every table, random fixed at -750 in all four games, a win = more luck-adjusted points over a 265-deal session (400 points = 10 : 1 over a session, 53 % on one deal, 84 % over 150 deals), best bot not pinned, the app shows max(0, rating). Option (b) as you picked; (a) (random -2000, 470 deals) puts `medium` at 1506 and `easy` at 981 instead. Table, ranges and graph: `docs/study-results/grading-template.md` §7, `docs/img/chess-rating/ladder.png`; decision 0016.
- Example: probe τ 7.07 434, τ 4.34 965, `easy` 1489 [1409, 1564], `medium` 1882 [1800, 1949], `hard` 2050 [1929, 2191], old `expert` 2440 [2376, 2526], raw network 2888 [2805, 2984], network + PUCT-2,000 2995 [2870, 3114].
- Why it matters: Dou Dizhu, 13 cards, mahjong and hk-games E22 copy these settings. Where players sit is a guess until real players have ratings; then histogram them and move the anchor and session length together if the median is far from 1500 (§7.2 says how). The games behind these numbers are under the old rules (before 2026-12-01): replay the ladder under the new rules before the app uses them (about 4 thread-h).
- Options: (a) keep this config for now, re-check with real players (default). (b) switch to the (a) setting (`medium` near 1500). (c) replay the ladder under the new rules now and refit before anything ships.
- Default: (a).
- Moved to Answered 2026-12-08 (orchestrator housekeeping): answered: Brian 2026-12-02 "Just pick b for now"

**Chess-style Big 2 ratings: random 0, best bot 3045, but easy lands at 1916, so players would bunch near 2000, not 1500. Keep it, or let one of the three fixed points give?** (Task 68)
- What it is: rating = chess Elo on a luck-adjusted win chance. A seat's adjusted score = score
  minus (a share of) its luck; two players' win = higher summed adjusted score over a 150-deal
  session; 400 points = wins 10 times in 11, 200 = 75 %. One config for all four games; 150 deals
  is the length that puts Big 2's best bot near 3000 (ratings scale with the square root of the
  session length). Ladder: random 0, `easy` 1916, `medium` 2218, `hard` 2347, old `expert` 2629,
  raw network 2965, network + PUCT-2,000 3045 (95 % ranges ±50-90). Table and graph:
  `docs/study-results/grading-template.md` §7, `docs/img/chess-rating/ladder.png`.
- Example: a player as good as `easy` would read 1916, like a strong club chess player. Random
  play is so bad in Big 2 (throws 2s, breaks five-card hands) that it takes 2 / 3 of the scale
  below `easy`. There are no real players to histogram yet (5 rated deals from 2 players in the
  dev database).
- Why it matters: hk-games E22 (rated play) and the other three games copy this config. With
  random = 0, chess odds and best near 3000 all fixed, nothing else can move the bell.
- Options: (a) keep as is (random 0, 400 = 10 : 1 over 150 deals, best ~3000); players will
  likely centre near 2000-2300; revisit once real players have ratings. (b) shorter session (50
  deals): best bot ~1760, `easy` 1106, `medium` 1280, players likely near 1100-1400; chess odds
  and random 0 kept, best bot not 3000. (c) anchor `easy` (or a beginner-like bot) at 1000
  instead of random at 0, best still ~3000 by stretching the top: chess odds would then hold only
  above `easy`. Default: (a).
- Card sent 2026-12-02 ~02:00 (orchestrator chat).
- Brian answered in part: Brian, 2026-12-02: "I insist that players should sit near 1500, or at least below 2000". So not (a); orchestrator asked him which of (b) / (c) gives.
- ANSWER: Brian, 2026-12-02: "should subtract as much luck as possible. It's fine for weaker tables to be noisier", "I insist that players should sit near 1500, or at least below 2000", "well maybe 0 elo shouldn't be random (so random probably negative. is it possible to get negative elo in chess for example?)", then "best bot stays 3000, so yea likely 400 points difference means weaker players win more often". -> plan Task 68b (refit).
- Then Brian, 2026-12-02: "don't pin the best bot at 3000 as I've already previously requested", "elo should be set above 0 (meaning your real elo can be negative but display can never drop below 0)", and "perhaps still need real data later on as it's not clear what people's performances are". -> CHANGE note on Task 68b.
- Moved to Answered 2026-12-08 (orchestrator housekeeping): answered: Brian 2026-12-02 (see his lines above)

**Luck weight: subtracting the bot's whole luck term makes weak tables noisier (up to 67 % more variance). Scale it by the table's rating?** (Task 68)
- What it is: the luck term is the deal's expected score for a seat when the network plays every
  seat. Weak players' results follow the cards less than the network's, so subtracting all of it
  adds noise there: on 5 of 29 bot pairings (all with random or near-random probes) variance went
  up, by 5-67 %. Subtracting `min(1, 0.25 + table rating / 4000)` of it (0.25 at 0, 0.63 at
  1500, 1 at 3000) cuts variance on every pairing, by 15-74 %, and stays unbiased (the weight
  depends on ratings, not cards).
- Example: random vs τ 7.07 probe: whole luck term -67 % (worse than no adjustment), weighted
  +15 %. Network vs PUCT-2,000: +74 % either way.
- Why it matters: this is what makes a lucky win gain less and a bad-cards loss cost less in the
  app (hk-games E22); the rule goes to all four games. Dou Dizhu Task 38b saw the same problem.
- Options: (a) the rating-scaled weight above, one rule for all games. (b) luck from a mix of
  reference bots (strong bot for strong tables, weak for weak): needs new self-play of every
  deal, not measured. (c) whole luck term always, accepting more noise for beginners.
  Default: (a).
- Card sent 2026-12-02 ~02:00 (orchestrator chat).
- ANSWER: Brian, 2026-12-02: "should subtract as much luck as possible. It's fine for weaker tables to be noisier". = option (c): the whole luck term (weight 1) at every table. Orchestrator applies it after the bell question is settled (one refit for both).
- Moved to Answered 2026-12-08 (orchestrator housekeeping): answered: Brian 2026-12-02, option (c)

**Where the hidden cards cannot change the answer, the bot is right. Anything to do with that?** (Task 55)
Card sent 2026-11-29 (information only, relayed in chat)
- What it is: your question on Task 54's positions: where the best move is the same in every
  possible split of the hidden cards, does the bot get it right, and its EV? Every split was
  solved. Up to 12 cards: 200 of 300 spots have one best move in every split; the raw network
  finds it 95.5 % of the time, PUCT-2000 98.5 %, losing 0.01 points a decision. 26 of them have
  every move's score fixed too: both bots pick right every time; PUCT's EV is exact, the
  network's is off by 0.41 points on average. At 13-16 cards: 68 of 300 certain (26 not
  resolved in 4 minutes), right 98.5 % for both; 2 fully fixed. The rest (100 and 206 spots)
  are where Task 54's losses come from: right move 69-80 %, loss 0.2-0.4.
- Example: 11 cards left, seat 2 leads holding 3♥ 5♦ 6♦ 6♣ 10♦ J♦ Q♣; every move scores 0
  (seat 3 goes out with 8♣ whatever happens). The network leads the pair, right, but expects -4.1.
- Why it matters: errors late in the deal are about reading the hidden cards, not about
  playing out a known position; the Task 54 question (train on exact endgames) would mostly
  teach the uncertain spots. Details: `docs/study-results/endgame-accuracy.md` §4.
- Options: (a) nothing more, for information; (b) a follow-up on the uncertain spots (how
  much a better read of the hidden cards would gain). Default: (a).
- Moved to Answered 2026-12-08 (orchestrator housekeeping): information only, relayed in chat 2026-11-29

**Big 2 app levels = random, easy (network tau 4.34), medium (old `easy`), hard (ISMCTS-500), expert (raw hour-88 network) at 0 / 862 / 1411 / 2311 / 3022; OK?** (Task 41, checkpoint)
- What it is: the five difficulty levels the app offers, picked from the final ladder (job 961, today's rules, ratings from decisions, luck removed). Table and ranges: `docs/study-results/elo-ladder.md` section 6; data `runs/p6_ladder/ladder.json` under `final`.
- Example: easy 862 [766, 988], medium 1411 [1287, 1554], hard 2311 [2108, 2523], expert 3022 [2779, 3295]; steps 862, 549, 900, 711. Phone time a move about 1 / 1 / 13 / 1 ms (estimated). Rungs left as mining bands: tau 7.07 (245), old `medium` (1648), tau 2.66 (1677), tau 1 (2754).
- Why it matters: Task 45 builds the app engine on these settings, and Dou Dizhu, 13 cards and hk-games copy the shape. The old `medium` (qnet) is dropped from the levels because it sits level with tau 2.66 and is not in an even step.
- Options: (a) these five (default). (b) `hard` = network tau 1 (2754): steps 862, 549, 1343, 268, so `hard` is no longer a search. (c) another set; name the rungs.
- Default: (a).
- Card sent 2026-12-06 (orchestrator chat; verdict (a)).
- ANSWER: Brian, 2026-12-07: "big2 (a) is fine" -> option (a): random / easy (network tau 4.34) / medium (old `easy`) / hard (ISMCTS-500) / expert (raw hour-88 network) at 0 / 862 / 1411 / 2311 / 3022.

**Expert search budget: search under 2,000 simulations gains nothing measurable over the raw network, and 2,000 costs 2.6 s on the phone. Expert = raw network for the bot move, PUCT-2000 for grades; OK?** (Task 39)
- What it is: 18 search settings on top of the hour-24 network, each against the raw network
  (its top move, no search) on the same deals, both lineups, paired; time a move native, in
  Node WebAssembly and a phone estimate (3 x Node, assumed). Every play-out setting (`k`
  candidates, `n` sampled deals, `depth` plies) is at or below the raw network (-9.4 for the
  value head at depth 0, -0.7 for full play-outs). PUCT gains: 200 / 500 / 1,000 simulations
  +0.11 / +0.18 / +0.17 a deal, every range covering 0; 2,000 +0.34 [+0.10, +0.57]; 4,000
  +0.28, 8,000 +0.12 (Task 51). Against the old `expert`, the raw network and every finalist
  win by 3.3-3.9 a deal with overlapping ranges.
- Example: knee by the plan's rule (phone p95 under 500 ms, gain within 0.2 of the best or
  ranges overlap): puct200, 11 ms native, 326 ms phone p95, gain +0.11 [-0.06, +0.28]: the raw
  network's move at 150 times its cost. puct2000: 109 ms native, 463 ms Node, 1.4 s phone
  median, 2.6 s p95. Raw network: 0.15 ms native. Curve: `docs/img/expert-search-budget/curve.png`.
- Why it matters: sets the app's `expert` (Task 45) and the top rung of the ladder (Task 41),
  and the reference every grade is measured against. Details:
  `docs/study-results/expert-search-budget.md` §2-§4.
- Options: (a) `expert` bot move = the raw network (no search, ~1 ms on the phone); the
  reference for grades and reviews = PUCT-2000 with the history belief (offline or server, as
  Tasks 56-61 built it); (b) `expert` bot move = puct200 (the rule's knee; same strength as
  the raw network, 150 ms median on the phone); reference as in (a); (c) `expert` = PUCT-2000
  everywhere and accept 1.4 s median / 2.6 s p95 a bot move on the phone estimate.
  Default: (a).
- Brian (2026-12-06), shown the question again (expert = the raw hour-88 network for the bot move, the 2,000-simulation search for hints and grades; orchestrator's verdict yes): "yes, go ahead".

**Our Big 2 rules differ from Hong Kong apps on 5 points: which way should each go?** (Task 65a)
- What it is: every rule in `docs/rules/big2.md` checked against HK apps (Gamesofa 神來也鋤大D, Funtown 戲谷), the CUHK tournament rules, zh-yue Wikipedia and pagat; table with sources in `docs/rules/big2-audit.md`. 18 points match (suit and rank order, straights allowed, flush by rank, five-card order, four of a kind with kicker, no bombs, pass and re-enter, 8/10/13 multipliers, pairwise settlement). These differ:
  1. 頂大: apps make it optional and charge 包 instead (Funtown "頂大並不是強制的"); ours forces the highest single. (a) optional + 包 on any non-頂大; (b) keep it forced, 包 only for passing.
  2. Straights: apps rank A-2-3-4-5 highest, then 2-3-4-5-6 (Gamesofa "A2345> 23456>10JQKA"); ours the reverse. (a) A2345 highest; (b) keep ours.
  3. Later deals: the previous winner leads with any play (zh-yue "由上局贏家行頭"); ours opens every deal on 3♦. (a) keep 3♦ every deal; (b) winner leads freely from deal 2.
  4. 一條龍 (13 different ranks) wins at once in some apps; ours none (about 1 deal in 4,000). (a) leave out; (b) add.
  5. 包 itself (Task 65's spec card).
- Example: before a one-card player, Funtown lets you play a low single; if that player then goes out, you pay every loser's share. Ours forbids the low single but lets you pass for free.
- Why it matters: point 1 changes which moves are legal, so it must be fixed before the 包 retraining starts or that training is partly wasted; 2 and 4 are small engine changes with no retraining; 3 matters only if the app plays deals in a series.
- Options: per point as above. Default: 1 (a), 2 (a), 3 (a), 4 (a).
- Answered in part 2026-12-01 (Brian, relayed by the orchestrator): "1. you should be able to play any card you want, with a last card warning", "2. how should the liability be calculated? I am surprised it works this way, please check with existing app, I kind of expect 0 -7 +7 0", "3. see above", "4. A2345 is top straight, update that please"; then "follow our way, more intuitively", "頂大 liability is only to 上家, not to all players", "that's correct. please go ahead and fix rules, and resume training under new rules". Built in Task 65 (commit 028314d): 頂大 optional with a last-card warning, 包 = offender pays the winner everything (0 -7 +7 0), A-2-3-4-5 top straight; training restarted (jobs 537-561). Still open: later-deal lead (point 3) and 一條龍 (point 4): the orchestrator said both wait on Brian.
- Card sent 2026-12-01 (orchestrator, in chat).
- Brian (2026-12-01): "1. you should be able to play any card you want, with a last card warning 2. how should the liability be calculated? I am surprised it works this way, please check with existing app, I kind of expect 0 -7 +7 0 3. see above 4. A2345 is top straight, update that please"; then "follow our way, more intuitively"; then "that's correct. please go ahead and fix rules, and resume training under new rules".
- Done: big2 028314d (頂大 optional + liability_risk, 包 winner-takes-all from the 上家, A-2-3-4-5 top straight); training jobs 537-561.
- Brian (2026-12-01), the last two points: "big2: always 3d go first, and dragon needs to play". So every deal opens on 3♦ (point 3 here, audit point 4) and 一條龍 has no instant win (point 4 here, audit point 20): both stay as the engine has them; no change.

**包 under the new rules: count leading a single while holding a pair or bigger as not 頂大 too?** (Task 65)
- What it is: 包 is on by default since 2026-12-01 (`docs/rules/big2.md` §7.3). It triggers when the 上家 passes on a single they could beat, or plays a lower single, and the one-card player then goes out at once. pagat also counts leading a single while you hold a pair, triple or five-card play ("lead a combination more than one card if possible; otherwise ... your highest card"). The engine has that as the variant `duty_and_lead`.
- Example: the next player holds one card and you lead. You hold 4♣ 4♥ K♠ and lead K♠, your highest card. They beat it with A♠ and go out. Under `duty` that is free; under `duty_and_lead` you pay everything, because you could have led the pair.
- Why it matters: the running training (jobs 537-561) uses `duty`. With the old network, `duty_and_lead` adds about a third more 包 deals (175 against 128 in 10,000, measured with 頂大 forced; `docs/study-results/bao-rule.md` §2). Changing it means one more restart.
- Options: (a) keep `duty`: leading your highest single is always free; (b) `duty_and_lead`. Default: (a).
- Card sent 2026-12-01 (orchestrator, in chat).
- Brian (2026-12-01): "no, pairs trips 5-combo are all fine because there is no risk for the last card player to play cards, so no need to be responsible"
- Liability stays `duty` (option (a)).

**Rebuild Task 50's branch trees with the hour-36 history-search grader too, or let Task 44's deal puzzles use the old trees?** (Task 63)
- What it is: Task 50 grew, for 2,046 deal-seats, a tree of the seat's other likely moves (126,563 nodes), each graded by the old reference (hour 24, belief network). Task 63 now regrades the main line of every deal (job 505); the off-line branches would need their own history weights per path, so it needs code changes in `experiments/branch_explore.py` plus about 40-100 thread-hours on the queue.
- Example: the pilot of the relabel changed the best move on 37-51 % of graded decisions; branch nodes graded the old way would disagree with their own main line about as often.
- Why it matters: Task 44 builds the deal puzzles from these trees; old trees mean old grades off the main line.
- Options: (a) Task 44 uses the old trees now, and a later task rebuilds them; (b) rebuild them in Task 63 before Task 44's deal part. Default: (a).
- Answered 2026-11-30 (Brian): "of course needs regrading with new solver and new EV estimation, otherwise what's the point? I don't understand, am I missing something trivial?" -> (b), rebuild; new Task 63b.


**Task 63's relabel (hour 36 + history search, ~35-70 thread-h) or the Task 59 evaluation checks first on the CPU?** (Task 63)
- What it is: the relabel of Task 42's 7 bands x 300 deals and the Task 59 checks after each 4-hour training block both need 8 of the queue's 16 threads beside the GPU job.
- Example: relabel as one job now holds the checks back about 5-9 h; waiting for the checks puts the relabel after hour 72 (~36 h).
- Why it matters: Task 44's new puzzle set starts from the relabel.
- Options: (a) relabel first; (b) the checks first. Default: (a).
- Answer (2026-11-30): Brian: "evaluation can run anytime, puzzle go first". Job 505, decision 0014.

**The 36 puzzles regraded with hour 36 + PUCT-2000 + history search: B3-02 now says Q♥ is best (J♣ loses 0.96), 4 best answers and 39 of 194 grade words change. Use these grades on the dev site?** (Task 62)
- What it is: the 36 review puzzles graded again exactly as on 28 Nov (PUCT-2000 per answer,
  same seeds), but with the hour-36 network and the history search (every hidden deal weighed by
  how likely the plays so far were with it; weights carried through the deal and resampled, Tasks
  60-61) in place of the hour-24 network and the belief network.
- Example: B3-02 (to beat 10♠, 20 cards left): Q♥ best, J♣ loses 0.96, pass 6.96 (was J♣ best,
  Q♥ 12.5); 6 seeds agree within 0.02, and it matches the exact answer (Q♥ -39 vs J♣ -40). Best
  answer changes in B1-06, B3-02, B3-06, B4-07. No longer puzzles (the bot's move loses under
  2.75): B1-09, B2-04, B3-02, B4-07; new puzzle: B3-07. B2-04's flush goes from 54.3 to 0.15.
- Why it matters: dev mode shows the hour-24 figures now; these are closer to the truth where it
  can be checked (B3-02, Task 61's accuracy) but hour 36 is mid-training and hour 72 may move
  them again. Table: `docs/study-results/mistakes.md` §1.2.
- Options: (a) use these grades on the dev site now (hk-games merges the file as in Task E1c);
  (b) keep the hour-24 grades and regrade again after hour 72. Default: (a).
- Answer (2026-11-30): Brian: "Both, then deploy" (the new grades and hk-games Task E1d's history page on the dev site, then deploy).

**Resampled history search matches the full listing at 13-16 cards and is steadier from 17 up, at a fraction of the time. Use it for offline grading from 13 cards up?** (Task 61)
- What it is: with many cards left, the deals far below the likeliest are replaced by
  variations of the likely ones (one card traded between two opponents) until they carry
  enough weight (ESS 100, or when a round adds under 1 %). 512 deals in place of the full
  listing at 13-16 and of the 2,048 blind draws at 17+. At 13-16, against Task 54's exact
  answers: EV off by 0.56 a position (listing 0.60), right move 86.0 % (86.7 %), same pick as
  the listing 94 %. At 17+ (no exact answers), over 5 seeds the EV moves by 0.12 (17-20) and
  0.41 (21-24) against 0.24 and 1.31 with today's blind draws, and sits closer to the full
  listing where one exists (0.16 off against 0.37).
- Example: a move, carried + ahead, median: PC 0.10 s at 13-16 (today 0.80 s), 0.37 s at
  17-20 (4.6 s), 0.67 s at 21-24 (5.8 s); phone stand-in 1.2 / 2.6 / 12.4 s (today 8.9 / 26 / 49 s).
- Why it matters: history search is the offline grader (your Task 60 answer: no switch for
  hints yet). This makes it cheaper with no loss at 13-16 and more stable at 17+. I changed no
  grade, puzzle or app default. Details: `docs/study-results/endgame-accuracy.md` §9.
- Options: (a) a task makes resampling the offline grader's setting from 13 cards up;
  (b) information only, keep the listing and blind draws; (c) also revisit history-search
  hints on the phone with these times. Default: (a).
- Answer (2026-11-30): Brian: "will use resampling eventually but wait for big2 training". No task yet; revisit after Task 59 training.

**History search now costs 0.3 s a move on the phone up to 12 cards, 2.7 s at 13-16, 12 s from 17 cards. Switch hints and reviews to it, and where?** (Task 60)
- What it is: the history weights now carry from move to move and can be weighed while the
  opponents play. Same answers as before wherever every deal is listed (597 of 597 of Task 54's
  positions identical; B3-02 still Q♥ - J♣ +0.97). Move time with carried + ahead weights, phone
  stand-in (3 x Node), median: 0.3 s up to 12 cards, 2.7 s at 13-16, 12-13 s from 17 cards
  (today 1.7 / 12.5 / 33-56 s). PC: 0.05 / 0.14 / 0.46 s. Tails stay long (phone p95 1.3 s
  up to 12, ~3 min at 13-16), and weighing ahead costs 2-7 minutes of phone CPU a deal.
- Example: a 13-16-card hint on the PC drops from 0.84 s to 0.14 s at the median.
- Why it matters: hints and reviews now use ISMCTS with no policy network in the app engine
  (`crates/app-api`). Moving them to history search needs the hour-24 network inside the app
  (+1.2 MB, not in the repo's `models/` yet), PUCT in app-api, and then this weigh-ahead
  call behind a flag. I built the weights and the weigh-ahead call in the engine core and
  Python, not in app-api. Details: `docs/study-results/endgame-accuracy.md` §8.
- Options: (a) on the phone, use history search only up to 12 cards (0.3 s) for hints and
  reviews, keep today's search above 12; a task wires the network, PUCT and the flag into
  app-api; (b) run history-search hints and reviews on the server (PC: under 0.5 s a move
  at the median in every band), so the phone app stays as is; (c) no switch for now, keep
  history search for offline grading. Default: (c), because the phone tails and the CPU spent
  weighing ahead are too high for live hints today.
- Brian (2026-11-30): "c: no switch yet". Hints and reviews keep today's search; history search stays for offline grading. Task 60 closed.

**Keep the hour-24 self-play network for `expert`, or keep the old one?** (Task 36)
- What it is: Task 36's self-play from r3 ran 24 GPU-hours. The network alone (no search) beats the app's `expert` (ISMCTS-10,000) by +3.62 / +3.25 a deal (1+3 / ABAB) at hour 24, +3.39 [+2.96, +3.84] over r3. Hours 8-24 are level head to head (all ranges cover 0). Details in `docs/study-results/selfplay-luck.md`.
- Example: hour 24 vs hour 20 +0.07 / +0.40, vs hour 8 +0.25 / +0.38 (2,000 deals per lineup).
- Why it matters: the network inside the new expert (Tasks 38-41, 45) and every grade built on it.
- Options: (a) hour 24 for the expert; (b) keep the old ISMCTS-10,000 `expert`. Default: (a).
- Brian (2026-11-27): "agree, use hour 24 as the expert" (decision 0007). Recorded by Task 36, which the question closes.

**Which search do `hard` and `expert` ship in the app?**
- What it is: Task 29's ladder run: with `hard` = ISMCTS-2,000 and `expert` = ISMCTS-10,000, expert vs hard is -0.03; `hard` = ISMCTS-500 gives a strict order with a top gap of +1.02 (bar 1.5).
- Example: `hard` at 500 simulations is weaker but visibly below `expert`.
- Why it matters: A23 (strict ordering, gaps of 1.5) cannot be met as configured; Task 29 stays unticked. Details in `docs/open-items.md`.
- Options: (a) `hard` = ISMCTS-500, `expert` = ISMCTS-10,000 + exact endgame, record the short gap; (b) keep the app's current budgets. Default: (a).
- Card sent 2026-11-29.
- Orchestrator (2026-11-10): default (a) taken; Brian may change it.

**The 包 network stopped improving at hour 52-72 (flat to hour 96). Queue more training, or stop?** (Task 69)
- What it is: `runs/selfplay_bao2` now has hours up to 96. Gain over r3 against `expert` is +3.9 from hour 52 on; hours 76-96 vs hour 72 head to head are all within ±0.5 (every range covers 0).
- Example: hour 72 +3.95 [+3.49, +4.43], hour 96 +3.90 [+3.45, +4.37] over r3 vs `expert`; hour 96 vs hour 72 -0.06 [-0.54, +0.42].
- Why it matters: it decides whether the GPU keeps training big2 (the "keep training while the GPU is idle" rule of 2026-12-02) or is left to mahjong. Curve: `docs/study-results/bao-rule.md`, last section.
- Options: (a) stop big2 self-play here; the hour-72 or hour-96 network is the one the app uses. (b) queue 24 more GPU-hours (to hour 120) in case of a slow rise. (c) change the recipe (larger network or different pull) instead of more of the same.
- Default: (a).
Card sent 2026-12-05 (orchestrator, in chat)
- Brian (2026-12-05): "show me the graph for big2's training progress, for the time being, let the GPU be busy with mahjong training" (option a for now: no more big2 self-play queued; the GPU goes to mahjong. Orchestrator's note.)
- Brian (2026-12-05), after seeing hours 72-96 with ranges and against each opponent: "let's go with hour 88" (the app's network expert = `runs/selfplay_bao2/hour_88.pt`; it had the best point against `expert` (+4.01 [+3.54, +4.48]) and against hour 72 (+0.44 [-0.04, +0.94]), all ranges overlapping.)
