# 0016: the shared chess-style rating config (random -750, 265-deal sessions, whole luck term)

Date: 2026-12-02. Decided by Brian (plan Tasks 68, 68b). Builds on 0008 (rating = points won
with the luck removed).

Context: Task 68 put random at 0 and Big 2's best bot near 3000 on a chess win-chance scale, which
left `easy` at 1916, so players would bunch near 2000. Brian wanted players near 1500 and as much
luck removed as possible.

Brian's words: "should subtract as much luck as possible. It's fine for weaker tables to be
noisier"; "I insist that players should sit near 1500, or at least below 2000"; "maybe 0 elo
shouldn't be random (so random probably negative ...)"; "don't pin the best bot at 3000 as I've
already previously requested"; "elo should be set above 0 (meaning your real elo can be negative
but display can never drop below 0)"; asked whether `medium` (a) or `easy` (b) should sit near
1500: "it doesn't matter, decision is irrelevant without real player data. Just pick b for now".

Decision: one config for all four games (`python/big2/teach/grading/chess.py`):
- adjusted score = score minus the reference bot's whole luck term (`LUCK_WEIGHT` = 1);
- a win = higher summed adjusted score over a 265-deal session (`SESSION_DEALS`); 400 points =
  10 : 1 over a session (53 % a deal);
- random play = -750 in every game (`RANDOM_RATING`); the best bot is not pinned (Big 2: 2995);
- ratings may be negative; the app shows `max(0, rating)`.
Big 2 on the pre-2026-12-01 rules: `easy` 1489, `medium` 1882, `hard` 2050, old expert 2440,
network 2888, PUCT-2000 2995 (`docs/study-results/grading-template.md` §7).

Revisit once real players have ratings: histogram them, and if the median is far from 1500 move
the anchor and the session length together (`SESSION_DEALS = ((3000 - A) / 230)^2` keeps Big 2's
best bot near 3000). Option (a) (random -2000, 470 deals, `medium` near 1500) is the recorded
alternative.
