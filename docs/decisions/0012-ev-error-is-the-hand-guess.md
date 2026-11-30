# 0012: the grading error is the guess of the hidden cards; test the history weighting

Date: 2026-11-29

Settled with Brian on 2026-11-29. These points are closed; don't re-ask them.
- **PUCT-2000's B3-02 grade (Q-heart 12.5 worse) is wrong** (Task 53). Weighted by the history, Q-heart is 1 point better. The search computes correctly for the deals it believes in. The belief network puts A-spade with seat 3 at 7 %, though the earlier plays make it certain, because it reads only the last 12 actions (`crates/big2/src/features.rs:49`).
- **More simulations don't fix it** (Task 51: gain over the raw network +0.34 at 2,000, +0.28 at 4,000, +0.12 at 8,000). Brian stopped the search-budget work: "we already know the puct fails our task".
- **The EV is inaccurate where the hidden cards matter, not elsewhere** (Task 55, 12 or fewer cards left). Where every hidden split gives the same best move, PUCT picks it 98.5 % of the time and its EV is exact where scores are fixed. Where the split matters, it picks the right move 80 % of the time.
- **Face-up averaging is not the true hidden-card EV** (each deal is solved with every hand open). It is exact only where the hidden split can't change the result. Brian: "So even endgame solutions aren't exact" (agreed).
- **Why J-club looked 15 points better without the history:** in deals where seat 1 holds A-spade and seat 3 holds J-spade, keeping Q-heart beats J-spade and saves about 30 points (deal 706: -14 vs -44). Those deals are ruled out by the earlier plays. Brian: "That actually makes a lot of sense".

Next: Task 56 replaces the belief network with the history weighting (each hidden deal weighs how likely the earlier plays are under the playing policy) and tests it against the exact answers. The research is in `C:\Users\brian\.orchestrator\out\ev-research.md`. The regrade (35-50 thread-hours) and the phone version wait on its result. (Brian, 2026-11-29: "Go ahead")

Head to head (2026-11-29): Task 56 passed. Brian asked "how does it compete, as in the EV between the two", then "yes" (to: a head-to-head match of history search against PUCT-2000); plan Task 57.

EV heads (2026-11-29): train the network's cards-left heads on history-search labels, move training unchanged. Brian: "its preference for the best move still the same way, based on its matches performance, but the EV estimation or the cards left estimation based on how closely it matches the history search method", then "yes, let's go"; plan Task 58.

Cheap history search (2026-11-29): the network cannot learn the history weighting (Fable research, out/ev-embed-research.md); make the weighting cheap instead (incremental, and ahead of the decision). Brian: "make history search cheap first"; plan Task 60. The quick network gain (extra training on real endings) is not started.

Where to use cheap history search (2026-11-30): Task 60 cut it to 0.3 s a move on the phone up to 12 cards (2.7 s at 13-16, ~12 s from 17), same answers on 597 of 597 listed positions. Brian: "c: no switch yet"; hints and reviews keep today's search, history search stays for offline grading.

Resampled history search (2026-11-30): for many cards left, replace low-weight deals with variations of high-weight ones until enough carry weight. Brian: "for many cards left, should keep replacing those low weight with new ones higher weight until it's reasonably good enough", then "yes"; plan Task 61.

Task 61 answer (2026-11-30): Brian: "will use resampling eventually but wait for big2 training". Resampling is not the grader's setting yet; it comes back after Task 59's training.

Task 62 answer (2026-11-30): the 36 review puzzles regraded with hour 36 + PUCT-2000 + history search go on the dev site. Brian: "Both, then deploy".
