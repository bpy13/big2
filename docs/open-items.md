# Open items (big2 bot stream)

Pending work and questions for Brian. Newest first. The plan is
`docs/plans/2026-10-29-big2-bot-build.md`; results are in `docs/study-results/`.

## 2026-12-06 · Phase 6 end review (Task 46)

**Where things stand.** Phase 6 is built: the app engine plays the hour-88 network as `expert`
and judges hint, review and grade with PUCT-2,000 (Task 45, levels from Task 41). This
replaces the 2026-11-01 note below that ISMCTS ships as `expert`. Puzzles ship as
`drills/big2-deals-v2.json.gz` (1,823 deal puzzles) and `drills/big2-puzzles-v3.json`
(3,259 spot puzzles) (Task 66). Open questions on Tasks 41-68 are in `docs/inbox.md`.

**Fixed by the review:** review used a different seed from hint and grade, so a decision near a
grade line could get two different words (`crates/app-api/src/api.rs`, test added); the local
web UI found no network for today's default rules (the server now sends `also`) and could not
choose the 包 rule; clippy, ruff and nine mypy errors from this phase.

**Questions (non-blocking; defaults apply):**

**Should the spot-puzzle notes say that 992 of the 3,259 puzzles start mid-deal?**
- What it is: `docs/study-results/mistakes.md` §8 says every spot puzzle carries the deal's
  start (13 cards a seat) and its history. Only the 2,267 newly mined ones do. The 992 kept
  from the old pool start mid-deal with an empty history.
- Example: a kept puzzle starts with 8 / 13 / 13 / 13 cards and `history: []`.
- Why it matters: hk-games code that expects a full deal start (E16) fails on those 992 rows.
- Options: (a) correct §8 and tell hk-games, so it handles both shapes (default); (b) drop the
  992 old-pool puzzles; (c) re-mine them with their full deal.

**Should puzzle ratings use the same scale as the app's bot levels?**
- What it is: puzzle ratings (`python/big2/teach/puzzle_elo.py`) use Task 44's ladder. The
  app's levels (`crates/app-api` `solver::LEVELS`) use the final ladder of Task 41.
- Example: the same bot (`easy`, network at temperature 4.34) is 1,096 for puzzles and 862 for
  the app's levels. Shipped puzzles run 787 to 1,542.
- Why it matters: if the app matches a player's rating against puzzle ratings, puzzles come
  out about 230 points too hard or too easy.
- Options: (a) re-anchor puzzle ratings to the Task 41 ladder (estimated an hour; no new games)
  (default); (b) keep both and state that the scales differ.

**Should the local web UI offer the old straight order for new games?**
- What it is: the server's new-game rules list offers `with_low_twos_old`. The rules spec says
  it exists only to replay old deals.
- Example: a player can start a new game where 2-3-4-5-6 is the highest straight.
- Why it matters: it shows a rule the app does not use.
- Options: (a) keep it, labelled "(old order)" as now (default); (b) remove it from new games.

**Should the local web UI warn before a move that would make the player owe 包?**
- What it is: the server sends `liability_risk` per legal move and `liable` at the end. The web
  UI shows neither.
- Example: the next player holds one card and you are about to pass while holding a bigger single.
- Why it matters: only the local study UI is affected; the phone app is hk-games' code.
- Options: (a) leave the local UI as it is (default); (b) add the warning and the result line.

**Not fixed (outside this phase):** `mypy python/big2` reports 11 errors in
`agents/external/charlesworth.py`, `agents/external/safe_pickle.py` and `rl/belief.py`. These
files have not changed since 2026-11-10; the errors come from newer numpy and torch type stubs.

## 2026-11-01 · Round 3 done; WebAssembly timing done; Tasks 22–24 run as one job

**Where things stand.**
- Task 17 (`build-phase3.md` §1): r3 PUCT-2000 λ = 0.5 vs ISMCTS-1000 at 1,000 deals: +1.06
  [+0.46, +1.67] (1+3, passes), +0.66 [+0.08, +1.28] (ABAB, fails). r3 vs ISMCTS-5000: +0.04,
  −0.00. The teacher stays, and no network ships. Default answer to question 3 of the item below
  stands: stop after round 3, ISMCTS ships as `expert`. No round 4 runs without Brian.
- Task 29 (`build-phase4.md` §3): `hard` = ISMCTS-250 gives +2.17 over `medium`, and `expert`
  leads it by +1.16 ± 0.45. The order is strict; the top gap still misses 1.5.
- Task 16 (`build-phase2.md` §5): PUCT-2000 in Node WebAssembly at the opening takes 0.83 s with
  the app's build flags (bar 0.6 s) and 0.28 s with SIMD. The move after 100 ms changes in 3.0 %
  of positions (bar < 15 %). ISMCTS-10,000 takes 0.19 s at the opening, 0.07 s in the midgame.
- Task 20 (`build-phase3.md` §4): at 10 cards in play the exact endgame takes at most 0.36 s in
  Node WebAssembly, so the time bar is met. The 94.2 % agreement still misses 95 %.
- Tasks 22–24 run as one detached job (`runs\b25_tasks22_24\run.ps1`; plan Task 24 status has the
  check and resume commands). About 2 days.

**Choices made without Brian (non-blocking; `build-phase3.md` §6–§8 gives the reasons):**
- Task 24 plays `expert` (ISMCTS-10,000 + exact endgame) vs ISMCTS-1000, not PUCT: ISMCTS ships
  by default.
- Task 22's third candidate is `expert`, not the network. Every probe starts from the distilled
  duty network, because a search allows only about 88,000 games in 10 h. The evaluation also
  compares the probes at equal games.
- Task 23's seed B trains on the existing labels from fresh weights, not on new labels.

**Questions for Brian (defaults apply; nothing blocks on them).**
1. **Answered (Brian, 2026-11-05: yes, local only).** *May we run Charlesworth's released
   weights as a local benchmark?* His repo has no licence
   file. Task 21 needs this, a hidden four-card rule flag in the engine (plan open question 6),
   and a download of his checkpoint. It decides A16 and the second half of A19. *Default until you
   answer: Task 21 stays skipped.* The plan's default would be "yes, local only", and this
   run does not take it, because a download needs your yes. Example: say yes, and a helper builds
   the flag and plays 1,000 deals in about 1 hour of CPU.
2. *If PUCT ever ships, may we ask the app stream for a SIMD build?* SIMD lets WebAssembly compute
   on several numbers at once, and PUCT needs it to meet the 0.6 s bar. It affects only the build
   flags. *Default: no request, because ISMCTS ships.* Example: 0.83 s becomes 0.28 s per call.

## 2026-10-31 · Round 2 beats ISMCTS-1000 but misses A9's bar; round 3 runs; ladder probes

**Where things stand.**
- Task 17 round 2 (`build-phase3.md` §1): r2 PUCT-2000 λ = 0.5 vs ISMCTS-1000 at 1,000 deals:
  +0.76 [+0.13, +1.37] (1+3), +0.86 [+0.29, +1.50] (ABAB). The intervals sit above 0 for the
  first time, but A9 needs ≥ +1.0. Trend r0 → r1 → r2 (ABAB): −1.78 → +0.16 → +0.86.
  Calibration slope 1.05.
- Round 3, the last approved round, runs now (`runs\b25_round3\run.ps1`; plan Task 17 status
  has the check and resume commands). The teacher stays ISMCTS-5000: no r2-vs-ISMCTS-5000
  match exists, so Brian's rule keeps it. Round 3 also plays r3 against ISMCTS-5000 at 1,000
  deals (`runs\round3\vs_teacher\`), so the teacher rule can be checked directly.
- Task 29 probes (`build-phase4.md` §3): `hard` = ISMCTS-500 gives a strict order; `expert`
  (ISMCTS-10,000 + endgame) leads it by +1.02 ± 0.40, short of 1.5. With `hard` =
  ISMCTS-1,000 the lead is +0.31 ± 0.40, so the order is not strict.

**Questions for Brian (defaults apply; nothing blocks on them).** These replace questions 1, 2
and 4 of the 2026-10-30 (evening) item below.
1. *What should `hard` and `expert` use in the app?* The app uses ISMCTS-2,000 and
   ISMCTS-10,000 today; `expert` does not beat `hard` there (−0.03). No probed `hard` budget
   reaches A23's 1.5-point gap below `expert`. *Default:* `hard` = ISMCTS-500, `expert` =
   ISMCTS-10,000 + exact endgame, and A23's top gap counts as met when the interval is above 0.
   Example: `expert` beats `hard` by +1.02 ± 0.40; `hard` beats `medium` by +2.72 ± 0.49.
   The ISMCTS-250 probe is done (item above): it gains only 0.14 on the top gap and loses 0.55
   on the gap below, so the default stays.
2. *If round 3 reaches A9's +1.0 bar, does PUCT replace ISMCTS as `expert`?* PUCT needs the
   network on the phone and costs about 18× ISMCTS-1000's time per move. *Default:* yes, if it
   also passes A12 (r3 beats r2) and the phone timing allows it (Task 16); otherwise ISMCTS
   ships. Example: r3 at +1.1 [+0.5, +1.7] in both lineups, beating r2: PUCT-2000 r3 ships.
3. *Stop expert iteration after round 3 if A9 still fails?* *Default:* yes; ISMCTS ships as
   `expert` and the GPU moves on. Example: r3 at +0.9 [+0.3, +1.5] ends the loop, even though
   it beats ISMCTS-1000. The other option is a round 4 (about 6–8 hours, mostly CPU), most
   useful if r3 also beats ISMCTS-5000 and can become the teacher.

## 2026-10-30 (evening) · Round 1 fails A9; round 2 queued; Phase 4 runs done

**Where things stand.**
- Task 17 round 1 (`build-phase3.md` §1): r1 PUCT-2000 λ = 0.5 vs ISMCTS-1000 at 1,000 deals:
  +0.46 [−0.18, +1.13] (1+3), +0.16 [−0.47, +0.81] (ABAB). A9 fails, but it is up from round
  0 (−0.12 / −1.78). The value calibration slope is now 1.03 (round 0: 0.86).
- Round 2 runs now as one detached job (`runs\b25_round2\run.ps1`; plan Task 17 status has
  the check and resume commands). Teacher stays ISMCTS-5000 (Brian's rule: "use teacher
  unless distilled model wins significantly"; r1 does not beat it).
- Task 28 (`build-phase4.md` §2): 502 drills, shape checked; rating spread 548 points, A22
  needs 600 (question 3).
- Task 29 (`build-phase4.md` §3): easy, medium, hard order with gaps of 3+ points; `expert`
  (ISMCTS-10,000 + endgame) vs `hard` (ISMCTS-2,000) is −0.03 ± 0.38 (question 4).

**Questions for Brian (defaults apply; nothing blocks on them):**
1. *Which search do the `hard` and `expert` levels ship?* PUCT needs the network and costs
   about 17× ISMCTS's time per move. *Default:* both stay ISMCTS unless a PUCT round passes
   A9. Example: if round 2 gives +0.8 [+0.1, +1.5], that is not ≥ +1.0, so ISMCTS ships.
2. *Stop expert iteration after round 3 if A9 still fails?* Each round costs about 6–7 hours
   of CPU and 1 GPU-hour. *Default:* yes; ship ISMCTS-5000 as `expert` and move the GPU to
   the next phase. Example: round 3 at +0.7 [−0.0, +1.4] ends the loop.
3. *Change the drill rating formula to reach the 600-point spread (A22)?* Today
   `1000 + 400·share − 100·log2(gap)` gives 645–1,193. *Default:* rate by the value gap
   within each band of "share of levels wrong", stretched to 600–1,400; the drills
   themselves stay the same. Example: the hardest drill would rate about 1,400 instead of
   1,193, the easiest about 600 instead of 645.
4. *How should `expert` get ahead of `hard`?* ISMCTS-10,000 does not beat ISMCTS-2,000
   (−0.03 ± 0.38 at 500 deals), and the app uses those two budgets today. Probes with
   `hard` = ISMCTS-500 and 1,000 run in the round-2 job (`runs\p4_ladder_h500`,
   `runs\p4_ladder_h1000`). *Default:* keep the app's budgets until the probes report, then
   propose the largest `hard` budget that is ≥ 1.5 below `expert` and ≥ 1.5 above `medium`.
   Example: if ISMCTS-500 gives +1.6 to `expert` and +2.0 over `medium`, `hard` becomes
   ISMCTS-500.

## 2026-10-30 · Phase 4 full runs (Tasks 28, 29): done, see the item above

Both ran in `runs\p4_queue\run.ps1` after the round-1 job (mine 185 s, ladder 777 s).

Two choices were made without Brian (non-blocking, easy to change):
- The ladder's `hard` and `expert` are ISMCTS-2,000 and ISMCTS-10,000 + exact endgame, not
  the plan's PUCT-300 / PUCT-2,000, following the 2026-10-30 item below ("bot levels stay on
  ISMCTS"). Drill positions come from ISMCTS self-play for the same reason.
- The ladder lives in `crates/teach/src/ladder.rs`, not `crates/big2/src/bots/ladder.rs`:
  `big2-big2` cannot depend on `big2-search`.

Risk for A22: the seed rating `1000 + 400·share − 100·log2(gap)` may not spread over 600
points, because a candidate already has easy and medium wrong and expert right (share about
0.4–0.8). If the full run shows a narrow spread, the default fix is to rate by the gap alone
within each share band; that is a formula change for Brian to accept.

## 2026-10-30 · Grade repeatability misses the 95 % bar (Task 27)

The paired grader gives the same grade word on a re-grade with a new seed on 90.2 % of 1,386
decisions (300 deals, doubled while `unclear` up to 1,200; `build-phase4.md` §1). The plan's
bar A21 is 95 %. Even 4,800 deals (16× the app's review budget) reach only 93.8 %. The rest
are grades on opposite sides of a line, each run sure of its side. Counting an `unclear`
range that covers the other run's grade as agreement gives 97.6 %. The phone grader also
agrees with a 10× grader on 87.2 % (bar 90 %; compatible 94.9 %).

**Question for Brian (default applies):** Which measure should A21 use?
1. *Default:* "compatible" agreement (≥ 95 %: met, 97.6 %), and ship 300 deals doubled up to
   1,200 while `unclear`. Example: run A says "mistake", run B says "between inaccuracy and
   mistake"; that counts as agreeing.
2. Strict agreement, with a larger budget or a stronger evaluator in the tables (more time per
   reviewed decision on the phone).

Also non-blocking: the luck ledger's residual (mean 15.7 points per seat-deal) is larger than
the score itself (13.8). The terms sum exactly, but with greedy rollouts they explain little of
a deal. A stronger evaluator would shrink it.

## 2026-10-30 · Exact endgame is slow beyond 10 cards in play (Task 20)

The information-set endgame solves each deal with plain max^n, which prunes nothing (about
1 M positions per second natively under load). Positions with more than about 10 cards in all
hands often need over 5 M positions (`build-phase3.md` §4), so the default `max_cards` is 10
and the hook only fires in the last few tricks. Options, none started: (1) "paranoid" search
(the observer against the other three as one side), which allows alpha-beta pruning but
changes the model; (2) solve a random sample of deals once more than ~2,000 exist; (3) better
move ordering plus a shared table across deals keyed on the observer's view. Non-blocking:
the queued A15 run measures what the current solver does.

## 2026-10-30 · Next step after Task 15's fallback (PUCT ties ISMCTS)

**Where things stand.** PUCT-2000 with the round-0 network fails A9 (`build-phase2.md` §1–§2).
The fallback of proposal §10 row 2 also fails the bar (§6): the prior is well calibrated, the
value is over-spread and optimistic, and a leaf value `0.5·network + 0.5·rollout` brings PUCT
to a tie with ISMCTS-1000 (+0.30 and +0.61 at 300 deals, intervals covering 0). It costs about
19× the time per move of ISMCTS-1000.

**Proposal §10 row 2 says:** if PUCT still ties after one more round, ship ISMCTS as `expert`
and move the GPU to phase 5. So the next step is one more round, not more tuning of round 0:

1. **Bot levels stay on ISMCTS.** `hard` and `expert` keep today's ISMCTS (the app stream's
   ISMCTS 2,000 / 10,000). The proposal's `hard` → PUCT-300, `expert` → PUCT-2000 mapping is
   **not** sent to the app stream. Task 16's bot-notes entry says so.
2. **Task 17, round 1 of expert iteration**, with three changes the results point to:
   - Label with the stronger search: ISMCTS (greedy rollout) at a larger budget than round 0's
     1,000 iterations, or PUCT λ = 0.5 if a 1,000-deal check shows it beats ISMCTS-1000. Round
     0's labels only copy ISMCTS-1000, so a network trained on them cannot beat it.
   - Train the value on every candidate's search score directly (as Task 7's mean-score
     network did, which beat the distribution head in §3), keeping the distributions as an
     auxiliary head; then check that the slope in §6.1 is near 1.
   - Measure the new network inside PUCT with λ = 0.5 and λ = 1, 300 deals each, then 1,000.
3. **Stop rule.** If round 1's PUCT still does not beat ISMCTS-1000 by +1.0 at 1,000 deals,
   ship ISMCTS-5000 as `expert` (or the app's ISMCTS-10,000 if the phone timing allows), and
   move the GPU to phase 5. The network still serves the teaching layer (`plays_to_out`,
   `lead_value`) and cheap hints.
4. **Cheaper simulations** (only if PUCT is kept): PUCT spends about 90 µs per simulation
   against ISMCTS's 14 µs per iteration. A cache of network outputs per position key, or
   fewer evaluations at opponent nodes, would narrow the equal-time gap of §2.

**Not done yet:** a 1,000-deal
confirmation of λ = 0.5 against ISMCTS-1000 is optional (~2 h at 6 workers under load).

**Question for Brian (default applies):** Accept "one more round, then ISMCTS ships as
`expert` if PUCT still ties"? *Default: yes, as proposal §10 row 2 says.*
- 2026-12-02 (orchestrator): the big2-workers checkout's python/big2/_core.pyd predates the 2026-12-01 rules (152 engine tests fail there, Task 68 report). Queue jobs import runs\p6_bao\site2, not this _core, so rebuilding it is safe: the next task that needs the engine rebuilds it first (maturin develop --release).
