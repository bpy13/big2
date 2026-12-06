## 2026-12-07 · bot stream · big2: network expert, one reference for hint, review and grade (plan Task 45)
- **What changed (big2 `crates/app-api`):** the five bot levels are Task 41's option (a), which
  Brian approved on 2026-12-07: `random` (0), `easy` = the self-play network's prior at
  temperature 4.34 (862), `medium` = structured greedy with 10 % random moves, the old `easy`
  (1411), `hard` = ISMCTS-500 (2311), `expert` = the network's top move, no search (3022).
  Level names are unchanged. The ratings are luck-removed, from the final ladder.
  The network is the hour-88 包-rules network (`models/big2-selfplay.pknn`, 1.17 MB, int8 with
  f16 scales). It is embedded in place of the old `medium` Q-network. The web `.wasm` is
  1.72 MB before gzip (was 1.57 MB).
- **One reference** for `hint`, `review` and `grade` (D139, D163): PUCT at 2,000 simulations on
  that network, `c_puct` 2.5, one thread. Hidden cards are weighed by the belief network once the
  app has loaded it and the position has a history; otherwise by the rules alone. With 12 or fewer
  hidden cards (and 10 or fewer in all hands) every deal is solved exactly.
  A graded decision costs two searches: a free one for the best move, and one fixed on the
  played move.
- **New fields** (beside the old ones; no key changed meaning or shape):
  - On `ReviewItem` and `Grade`: `loss_se` (standard error of `loss`, points), `trivial`
    (`"forced"`, `"flat"` or `null`) and `quality` =
    `{reference, exact, stopped, graded}`. `numbers` gains `played_simulations`;
    `numbers.deals` appears only for an exact answer.
  - On `Hint`: `trivial` and `quality`, plus `loss` and `loss_se` on each move.
  - `graded: false` means the budget cut the search before its word could be trusted: show
    "not graded", not the word (the same shape as doudizhu Task 45b).
  - A forced decision returns `trivial: "forced"`, grade `best`, `loss` 0, and no search runs.
  - Trivial decisions keep their grade word. Leave them out of accuracy and scores (Task 43).
- **New calls:**
  - `load_belief(bytes)`: the bytes of `models/big2-belief.pknn` (0.95 MB, not embedded).
    Fetch it when hint, review or grade is first needed, and pass it once per `Big2Api`.
  - `review_decision(game_id, turn, budget_ms)`: one review item with the whole budget, so the
    app reviews one decision at a time in a worker, as the deal goes. To cancel, stop asking.
  - New errors: `error.bad_turn` and `error.bad_network`.
- **Budgets:** `budget_ms` is a hard stop for the whole call. Node WebAssembly, 300 real
  decisions, measured: wall time p99 = 1.08 x the budget at 200 ms (phone 600 ms), 1.02 x at 500 ms,
  1.01 x at 1,000 ms. `0` = no limit. `expert` takes 0.31 ms median and 0.71 ms p95 in Node.
- **Cost of a full grade** (the background run), per non-trivial decision: native median 0.22 s
  (p95 0.56 s); Node median 0.73 s (p95 2.0 s). Phone, estimated at 3 x Node: median 2.2 s,
  p95 6.0 s. That is about 15 s per deal for one seat's review (estimated, about 6 searched
  decisions per seat per deal).
- **Share of real (non-trivial) decisions graded at a phone budget** (measured in Node at a third of it; phone = 3 x Node is assumed):
  600 ms 47 %, 1,500 ms 56 %, 3,000 ms 77 %. Graded words that differ from the full search:
  3 of 131, 4 of 156 and 0 of 213. So a grade at the 600 ms fallback is "not graded" about half
  the time. The background run (no budget) grades every decision.
- **Action for you:** the hk-games plan Task E2 pins the commit below. Also:
  - show "not graded" when `quality.graded` is false;
  - run `review_decision` per decision in the background, and the hint from the start of the
    player's turn;
  - fetch `models/big2-belief.pknn` on first use and call `load_belief` with it;
  - dictionary entries are not needed (no new reason keys).
  Details: `crates/app-api/README.md` "The reference" in big2.
- **Commit to pin:** big2 `4b93b97` (main).
