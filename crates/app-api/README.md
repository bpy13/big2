# big2-app-api

The app-facing adapter over the Big Two engine. It implements the calls of hk-games
`docs/engine-interface.md` (contract v0) as JSON strings in and out, and builds to
WebAssembly with `wasm-bindgen`. It holds no game logic of its own: rules, move
generation, bots and solvers come from `crates/big2` and `crates/search`.

Every response carries `"api": 0`. Every error is
`{"api": 0, "error": {"code": "error.*", "detail": "<developer text>"}}`.
The engine returns keys and numbers only, never display text: cards are ids such as `"3d"`,
combinations are `combo.*`, actions `action.*`, reasons `reason.*`, events `event.*`.

## Optional contract fields

`quality` is emitted on `Hint`, `ReviewItem` and `Grade` since plan Task 45 (see "The reference"
below). `interval` (on `ReviewItem` and `Grade`) and the `unclear` grade are optional fields of the
contract (`docs/engine-interface.md` in hk-games) that this crate does not emit: the app treats a
missing `interval` as "no information" and never sees `unclear`; `loss_se` (below) is the error bar
instead. `API_VERSION` (in `shapes.rs`, now `0`) is the `"api"` number in every response.

## The reference: one search for hint, review and grade (plan Task 45)

Hint, review and grade ask the same reference (`solver::judge`), so they agree (hk-games D139,
D163; big2 decision 0009):

- **Search.** PUCT at 2,000 simulations on the hour-88 self-play network (the network `expert`
  plays), `c_puct` 2.5, one thread, no rollouts. Each new position in the search is valued from the
  side of the player asking: the other seats play the network's top move until that player is to
  move again, and the network values that position (Task 76; before, the next player's view was
  read, which put the shown scores 6.7 points off; now 4.5). Hidden cards: drawn from 2,048 candidate deals
  weighed by the belief network when the app has loaded it (`load_belief`) and the position has a
  history; otherwise uniform deals minus those the rules exclude (the rules mask).
- **Exact endgame.** With at most 12 cards hidden from the player and at most 10 in all hands,
  every deal of the hidden cards is solved instead (weighed the same way): every move's value with
  no sampling error (`quality.exact: true`, `loss_se: 0`, `numbers.deals`).
- **Two searches per graded decision.** A free search finds the best move and values the others;
  when the move played is another move, a second search with the root fixed to it values that
  move with the same seed. `loss` = best's expected score minus the played move's, `loss_se` =
  the two standard errors combined (`hypot`). When the played move is the best, the time kept for
  its own search goes to a second free search, merged into the first. (Task 42's offline grading
  ran one search per candidate move; the app keeps it to two.)
- **Trivial.** `trivial` is `"forced"` (one legal move: no search, grade `best`, `loss` 0),
  `"flat"` (every legal move was valued and none loses 0.2 points or more outside its 95 % range;
  Task 42's rule, Task 43's trivial flag) or `null`. A trivial decision keeps its grade word; the
  app leaves it out of accuracy and scores (Task 43).
- **Budget.** `budget_ms` is a hard stop for the whole call, belief setup and exact endgame
  included (the clock is read every 16 simulations and before every deal of the exact endgame).
  The free search gets half the time when a second search may follow. `0` = no limit (both
  searches run their 2,000 simulations).
- **`quality`** = `{"reference": true, "exact": false, "stopped": false, "graded": true}`.
  `stopped`: the budget cut a search short. `graded: false`: it was cut before its word was
  trustworthy, so the app shows "not graded" instead of a word. A stopped result is graded only
  when each search ran at least 200 simulations and the grade word is the same at both ends of the
  loss's 95 % range (`loss` ± 1.96 `loss_se`); when the played move is the best (or for a hint),
  when every other valued move's loss range lies above 0. A result that was not stopped is always
  graded. Same shape as doudizhu Task 45b.
- **Run it in the background.** A full reference grade takes a median 0.22 s natively and 0.73 s in Node per
  decision (phone 2.2 s median, 6 s p95, estimated; "Measured timings" below). The app reviews a deal one
  decision at a time (`review_decision`) as the deal goes or right after, and starts a hint at the
  start of the player's turn; to cancel, it stops asking (or terminates its worker) and keeps the
  answers it has.

Native and WebAssembly runs draw the same random numbers (Task 72): every draw on the bots' and
the searches' path uses `big2_games::PortableRng` (`SmallRng`'s 64-bit generator on every target)
and `random_index` (64-bit index draws). So a seed gives the same bot moves on a phone and on the
server, which replays rated deals; `tests/cross_platform.rs` checks every level (budget 0). Hint,
review and grade were not compared across builds; with a budget, the clock decides where a search
stops, so those results (and a `hard` bot with a budget) can still differ.

A search's word near a line is its own noise, which `loss_se` understates (it counts only the
visits' spread).

## Build and test

```powershell
cargo test -p big2-app-api                       # the JSON calls end to end, and native vs wasm bot moves
cargo test -p big2-app-api --release -- --ignored --nocapture timing   # the timings below
cargo clippy -p big2-app-api --all-targets -- -D warnings
wasm-pack build crates/app-api --target web --release                   # -> crates/app-api/pkg (gitignored)
wasm-pack build crates/app-api --target nodejs --release --out-dir <dir>  # for a Node smoke run
```

On this PC the wasm build needs rustup's toolchain first on `PATH` (`$env:Path =
"$HOME\.cargo\bin;" + $env:Path`): the `big2` conda env's `rustc` has no `wasm32` standard library.

Timing on real decisions (Task 45): `cargo run -p big2-app-api --release --example app_timing --
positions 300 1001 <file>`, then `run` natively and `experiments/app_timing.mjs` in Node (queue
script `experiments/app_timing_job.ps1`).

The WebAssembly class is `Big2Api` (`new Big2Api()`); its methods are the calls below with
the same names. Strings in, strings out; `seat`, `budget_ms` and `iterations` are plain
numbers. Native Rust uses `big2_app_api::Api` with the same methods.

## Calls

| Call | Input | Output |
|---|---|---|
| `meta()` | — | `GameMeta` |
| `new_game(config)` | `GameConfig` | `{game_id}` |
| `view(game_id, seat)` | — | `SeatView` |
| `legal_actions(game_id)` | — | `{actions: [Action], seat}` for the seat to act (empty once the deal is over) |
| `apply(game_id, action)` | `Action` | `{events: [Event], view: SeatView}` (the view is for the seat that acted) |
| `bot_action(game_id, level, budget_ms)` | level from `bot_levels` | `Action` plus `budget_used_ms` (not applied: call `apply` with it) |
| `hint(game_id, seat, budget_ms)` | seat must be to move | `Hint` |
| `hint_with_iterations(game_id, seat, budget_ms, iterations)` | as `hint` | `Hint` with an explicit simulation count (measurements, drills) |
| `review(game_id, seat, budget_ms)` | — | `{items: [ReviewItem], seat, budget_used_ms}` |
| `review_decision(game_id, turn, budget_ms)` | `turn` indexes `history` | one `ReviewItem` plus `budget_used_ms`, with the whole budget (`error.bad_turn` past the history) |
| `load_belief(bytes)` | the bytes of `models/big2-belief.pknn` (a `Uint8Array` in JavaScript) | `{}`, or `error.bad_network`; from then on the reference weighs hidden cards by the history |
| `grade(position, action, budget_ms)` | `Position`, `Action` | `Grade` |
| `review_ev(position, action, options, budget_ms)` | `Position`, `Action`, options JSON (`""` for the defaults) | `ReviewEv`: the move against the best-EV move, for the review after the game (below) |
| `review_queue_start(options)` | options as `review_ev`'s, plus `carry` | the settings in force; starts the deal's review queue (below) |
| `review_queue_push(position, action)` | `Position`, `Action` | `{item, source, left}`: the human's decision joins the queue |
| `review_queue_next()` | — | `{job, left}`: the next job for a worker, or `job: null` |
| `review_job(job)` | a job from `review_queue_next` | the job's result (any `Big2Api`; a worker thread's whole task) |
| `review_queue_done(result)` | a result from `review_job` | `{finished, left}` |
| `review_queue_status()` | — | `{left, items: [{review, calls, carried}]}` |
| `snapshot(game_id)` | — | `Position` |
| `restore(position)` | `Position` | `{game_id}` |
| `drop_game(game_id)` | — | `{}` |

Two shapes differ from the contract's table because every response must be an object with
`api`: `legal_actions` wraps the list in `{actions}` and `review` wraps it in `{items}`.

`budget_ms` is a ceiling in milliseconds; `0` means no limit. ISMCTS (`hard`) checks the clock
every 64 simulations; the reference's hard stop is above. Every search runs with one thread (the
engine's `threads = 1` path), so nothing here needs a thread pool.

The belief network (`models/big2-belief.pknn`, 0.95 MB) is not embedded: the app fetches it
when it first needs a hint, review or grade and passes it to `load_belief` once per `Big2Api`.

### Randomness

Everything is seeded. `new_game` deals from `seed`. Each decision draws its own generator from
`(seed, number of actions so far, call)`, so a game restored from a snapshot continues
exactly as the original would: the random bot picks the same move, the solver runs the same
search.

## Shapes

### GameMeta

```json
{ "api": 0, "game": "big2", "seats": [4, 4],
  "variants": { "straights": ["with_low_twos", "no_twos"], "flush_order": ["rank_first", "suit_first"],
                "pass_rule": ["may_reenter", "locked_out"], "scoring": ["tiered", "original", "win_loss"],
                "last_card_duty": ["on", "off"] },
  "bot_levels": ["random", "novice", "beginner", "easy", "casual", "medium", "skilled", "strong", "hard", "master", "expert"],
  "has_hint": true, "has_review": true, "has_grade": true }
```

Each variant lists its options default first. See `docs/rules/big2.md` for what they mean.

### GameConfig

```json
{ "seats": 4, "variants": { "straights": "no_twos", "last_card_duty": "off" }, "seed": 12345, "human_seats": [0] }
```

`seats` must be 4 (`error.bad_config` otherwise). Variants left out keep the default; an
unknown key or value is `error.unknown_variant`. `last_card_duty` also accepts `true`/`false`.
`human_seats` is stored and echoed; the engine does not act on it.

### Action

```json
{ "type": "action.play", "cards": ["3d", "3s"], "combo": "combo.pair" }
{ "type": "action.pass" }
```

Cards are listed weakest first. On input `combo` is ignored (the engine classifies the
cards); `type` may be left out, and an empty card list then means pass.

Combo keys: `combo.single`, `combo.pair`, `combo.triple`, `combo.straight`, `combo.flush`,
`combo.full_house`, `combo.four_of_a_kind`, `combo.straight_flush`.

### SeatView

Only what `seat` may see. Other hands appear only once the deal is over.

```json
{ "api": 0, "game_id": "g1", "seat": 0,
  "rules": { "straights": "with_low_twos", "flush_order": "rank_first", "pass_rule": "may_reenter",
             "scoring": "tiered", "last_card_duty": "on" },
  "seed": 12345, "human_seats": [0],
  "hand": ["3d", "5c", "..."], "hand_sizes": [13, 13, 13, 13],
  "current_player": 0, "your_turn": true, "is_opening": true,
  "current_play": null,
  "trick": [], "history": [], "trick_starts": [0],
  "legal": [ Action, "..." ],
  "locked_out": [false, false, false, false],
  "over": false, "winner": null, "scores": null, "penalties": null,
  "final_hands": null, "initial_hands": null }
```

- `current_play`: `{player, cards, combo}` of the play to beat, or `null` when leading.
- `history`: `[{player, action}]`, every action so far. `trick` is the part of it since the
  current trick began; `trick_starts` holds the history index where each trick began.
- `legal` is filled only when it is this seat's turn.
- When `over`: `winner`, `scores` (pairwise settlement or win/loss, per the scoring rule),
  `penalties` (penalty points per seat), `final_hands` and, for a game that began with a
  full deal, `initial_hands`.

### Event

`apply` returns the events in order:

```json
{ "type": "event.play", "player": 2, "action": Action, "cards_left": 11 }
{ "type": "event.pass", "player": 3 }
{ "type": "event.trick_won", "player": 2 }
{ "type": "event.deal_over", "winner": 1, "scores": [-13, 39, -13, -13], "penalties": [5, 0, 4, 4] }
```

`event.trick_won` follows the pass that ends a trick; `player` leads the next one.
`event.deal_over` follows the play that empties a hand.

### Position

The whole hidden state. The start plus `history` rebuilds the game; the other fields describe
the resulting position and are ignored by `restore`.

```json
{ "api": 0, "game": "big2",
  "rules": { "...": "..." }, "seed": 12345, "human_seats": [0],
  "initial_hands": [["3d", "..."], ["..."], ["..."], ["..."]],
  "history": [ { "player": 0, "action": Action }, "..." ],
  "hands": [["..."], ["..."], ["..."], ["..."]],
  "current_player": 1, "current_play": { "player": 0, "cards": ["3d", "3s"], "combo": "combo.pair" },
  "trick_starts": [0], "winner": null }
```

A hand-written drill position starts mid-game instead of from a deal: give `start` and no
`initial_hands`.

```json
{ "game": "big2", "seed": 0,
  "start": { "hands": [["3d", "3c"], ["4d", "5d", "6d"], ["7d", "8d"], ["9d", "Td"]],
             "current_player": 0, "current_play": null },
  "history": [] }
```

Hands may hold 0 to 13 cards; cards in no hand count as already played; such a position is
never an opening position. A bad start or a history that does not replay is
`error.bad_position`.

### Hint

Top 3 moves, best first (the reference's free search, 2,000 simulations within the budget; most
visited first). `loss` and `loss_se` compare each move with the first; `trivial` and `quality`
are the decision's (see "The reference").

```json
{ "api": 0, "seat": 0, "simulations": 2000, "budget_used_ms": 258,
  "trivial": null, "quality": { "reference": true, "exact": false, "stopped": false, "graded": true },
  "moves": [
    { "action": Action, "score": 2.27, "win_rate": 0.293, "loss": 0.0, "loss_se": 0.0,
      "numbers": { "cards_left_after": 11, "visits": 1938, "share": 0.969, "score_ci95": 0.15, "win_ci95": 0.006 },
      "reasons": [ { "key": "reason.cards_left", "args": { "cards_left": 11 } },
                   { "key": "reason.sheds_weakest", "args": { "card": "3d" } },
                   { "key": "reason.score_margin", "args": { "points": 4.89 } } ] } ] }
```

`score` is the expected final score (points under the scoring rule); `win_rate` the chance of
going out first; `share` the fraction of simulations spent on the move; the `ci95` figures
are 95% confidence half-widths.

### ReviewItem

One per decision the seat has made so far (the review may run before the deal ends).

```json
{ "turn": 3, "player": 0, "played": Action, "best": Action,
  "loss": 1.2, "loss_se": 0.31, "grade": "inaccuracy", "trivial": null,
  "quality": { "reference": true, "exact": false, "stopped": false, "graded": true },
  "reasons": [ "..." ], "best_reasons": [ "..." ],
  "numbers": { "played_score": -6.6, "best_score": -5.4, "played_win_rate": 0.05, "best_win_rate": 0.06,
               "simulations": 2000, "played_simulations": 2000 } }
```

`turn` indexes `history`. `reasons` explain the move played (position facts, plus
`reason.score_loss` and the causes of "Causes and merits" when it lost points);
`best_reasons` explain the best move (position facts plus its merits). The review uses the
reference (above): `simulations` is the free search's count, `played_simulations` the played
move's own search (0 when it was the best), `deals` (exact endgame only) the deals solved. A
forced move (one legal action) gets `grade: "best"`, `loss: 0`, `trivial: "forced"`,
`reasons: [reason.forced]`, empty `numbers` and no search. In `review` the budget is shared
equally among the decisions still to review; `review_decision` gives one decision the whole
budget.

### ReviewEv

The review after the game (plan Task 78; `docs/study-results/2026-12-13-review-ev.md`). Every
candidate is played out to the end, every seat playing the network's top move, on hidden hands
that agree with the play so far: every deal the history allows when there are at most 20,000
(`list`: the 256 heaviest, weights renormalised), else four cold-start walks (`walk`: each from
its own uniformly drawn deal the history allows, never the real one; a hand every 32 steps, 256
hands in all). Live play does not use it. No error bar.

Options (all optional): `candidates` (`[Action]`; default the bot's three first choices; the
played move is always added), `hands` (256), `chains` (4), `spacing` (32), `burn_in` (0),
`seed` (default: the game's seed and the turn). `budget_ms` stops the work between two hands:
with 64 hands or more played the answer comes from those, with fewer it is the bot's liking
(`ln(prior)` in points, source `network`).

```json
{"api": 0, "seat": 1, "played": Action, "best": Action, "gap": 1.42, "percent": 69.9,
 "grade": "inaccuracy", "source": "walk", "hands": 256, "trivial": null,
 "moves": [{"action": Action, "ev": 6.21, "percent": 100.0}, ...], "budget_used_ms": 2710}
```

`ev` is the candidate's mean final score in points; `gap` the played move's EV below the best;
`percent` = `100 x exp(-gap / 3.97)` (gap in tiered points; 100 for the best move), per move
and for the played move. `grade` is on today's lines: 0.69 / 2.75 / 6.86 points are 84 / 50 /
18 %. `source` is `list`, `walk`, `network` or `forced` (one legal move: `trivial: "forced"`,
grade `best`, 100 %, no EVs). Errors: `error.bad_options` (a count of 0), `error.bad_json`
(an unknown option).

### The review queue (worker threads)

The review of a whole deal in the background (plan Task 79), for the app's worker threads. One
`Big2Api` (the coordinator, on the main thread) holds the deal's queue; every worker thread
holds its own `Big2Api` and runs one job at a time with `review_job`. The coordinator passes
job and result strings between them untouched.

1. `review_queue_start(options)` when the deal starts (it drops any earlier queue).
2. `review_queue_push(position, action)` when the human's move is known: `position` is the
   decision before the move. A forced move is reviewed at once (`source: "forced"`).
3. While a worker is idle: `review_queue_next()`; send `job` to the worker; the worker returns
   `review_job(job)`; give that to `review_queue_done(result)`. `job: null` means nothing can
   start now: every piece is out, or a carried chain waits for its earlier piece. Ask again
   after the next `review_queue_done` or `review_queue_push`.
4. `review_queue_status()` gives each decision's `ReviewEv` once done (`null` before), in the
   order pushed, and `left`, the decisions not reviewed yet. The queue does not stop when the
   deal ends: decisions still running keep running.

A walked decision is cut into `chains` jobs, one walk chain each, `hands / chains` hands per
chain; a listed one into a listing job, then `chains` slices of the listed hands. The oldest
decision's jobs go out first. With `carry` (default `true`), chain `c` of a decision starts
where chain `c` ended at the same seat's latest earlier walked decision: each seat keeps the
cards it held there that are still hidden, gives back cards it no longer has room for, and the
cards left over are dealt at random to the seats short of cards; if the history rules that
out, the chain starts cold. A cold chain pays `burn_in` steps. The answer does not depend on
the number of workers or on timing: every chain has its own seed.

`calls` in the status counts the network calls of each decision: `weigh` (the walk's steps,
its starts, the listing) and `play` (the play-outs); `carried` counts the chains that started
from a carried hand.

### Grade

```json
{ "api": 0, "seat": 0, "played": Action, "grade": "good", "loss": 0.4, "loss_se": 0.28, "best": Action,
  "trivial": null, "quality": { "reference": true, "exact": false, "stopped": false, "graded": true },
  "reasons": [ "..." ], "best_reasons": [ "..." ],
  "numbers": { "played_score": 1.9, "best_score": 2.3, "played_win_rate": 0.27, "best_win_rate": 0.29,
               "simulations": 2000, "played_simulations": 2000 },
  "budget_used_ms": 310 }
```

`grade` asks the reference (above) about the position and compares `action` with its best
move, the same fields as a review item; `reasons` and `best_reasons` carry the causes and
merits as in the review. A position with a history (a snapshot of a game) weighs the hidden
cards by it once the belief network is loaded; a drill position without history uses the
rules mask. An illegal `action` is `error.illegal_action`. The position is not registered as a
game.

## Grade thresholds

`loss` is the best move's expected score minus the played move's, in points. One card left at
the end costs 3 points under pairwise settlement (`tiered`, `original`: a player's score is
`total − 4 × own penalty`), and 1 point is the unit under `win_loss`.

| Grade | Condition |
|---|---|
| `best` | the solver's first choice, or no loss |
| `good` | loss under 0.69 points tiered/original (0.23 win_loss) |
| `inaccuracy` | loss under 2.75 points (0.92 win_loss) |
| `mistake` | loss under 6.86 points (2.29 win_loss) |
| `blunder` | 6.86 points or more (2.29 win_loss) |

The lines are 0.025σ, 0.1σ and 0.25σ of one deal's score, σ = 27.45 points in expert self-play
(`big2-teach`'s `Thresholds::from_sigma`). Brian chose them over ⅓ / 1 / 3 cards on 2026-11-02.
Under `win_loss` they shrink by the same 3 : 1 as the card unit.

The solver's numbers are estimates with sampling error (`score_ci95`); a `good` at the margin
may be noise.

## Bot levels

Random plus ten levels about 300 rating points apart (plan Task 73; Brian, 2026-12-08). The
first five are plan Task 41's option (a) (Brian, 2026-12-07: "big2 (a) is fine"), and keep their
names. Ratings are luck-removed, on the shared chess-style scale (random -750, shown as 0), from
the final ladder (job 961) and Task 73's probes (job 1211), which held Task 41's numbers fixed;
`docs/study-results/elo-ladder.md` §6-7. `bot_levels` lists them weakest first. The table is
`solver::LEVELS`, in the order the levels were added: a level's place there salts its random
draws, so it never moves and an old rated deal replays the same.

| Level | Rating (95 % range) | What it plays |
|---|---|---|
| `random` | 0 | a uniformly random legal move |
| `novice` | 245 [152, 379] | the self-play network's prior raised to 1 / 7.07 and sampled (temperature 7.07), no search |
| `beginner` | 486 [370, 599] | the same at temperature 5.5 |
| `easy` | 862 [766, 988] | the same at temperature 4.34 |
| `casual` | 1114 [996, 1206] | the same at temperature 3.73 |
| `medium` | 1411 [1287, 1554] | `StructuredGreedy` (greedy play that keeps the hand's best decomposition into combinations), with 10% random moves (`epsilon = 0.1`); the old `easy` |
| `skilled` | 1677 [1512, 1853] | the network's prior at temperature 2.66 |
| `strong` | 2081 [1866, 2274] | the network's prior at temperature 2 |
| `hard` | 2311 [2108, 2523] | ISMCTS, 500 simulations, one thread, greedy rollouts with 10% noise; stops early at `budget_ms` |
| `master` | 2754 [2546, 3010] | the network's prior at temperature 1 |
| `expert` | 3022 [2779, 3295] | the self-play network's top move, no search (Task 39's verdict: search below 2,000 simulations gains nothing measurable) |

The network is `models/big2-selfplay.pknn`: the hour-88 network of the 包-rules self-play run
(`runs/selfplay_bao2/hour_88.pt`, Brian 2026-12-05), exported with `big2 rl export` (int8
weights with f16 scales, 1,173,982 bytes), embedded with `include_bytes!` and parsed once on
first use. It replaced the Q-network of the old `medium` (`models/big2-qnet-duty.pknn`, no longer
embedded). Only `hard` reads `budget_ms`; the others answer in about a millisecond or less. All
levels draw their randomness from the decision seed, so a snapshot restored later continues
identically.

## Reason keys

Every reason is a fact the code checks on the position; none is guessed.

| Key | Args | Means |
|---|---|---|
| `reason.forced` | — | the only legal move |
| `reason.pass_holds` | `playable` | passing although `playable` plays were legal: the cards stay for later |
| `reason.goes_out` | — | the play empties the hand |
| `reason.cards_left` | `cards_left` | cards left after the play |
| `reason.keeps_control` | — | no combination among the unseen cards beats this play, so the player leads again |
| `reason.lowest_beating` | — | the weakest combination that still beats the current play (others were legal) |
| `reason.sheds_weakest` | `card` | leading with the hand's weakest card, the hardest to shed later |
| `reason.saves_two` | `twos_kept` | keeps every 2 while another legal play would spend one |
| `reason.saves_high_card` | `card` | keeps the hand's highest card (not a 2) while another legal play would spend it |
| `reason.opponent_nearly_out` | `player`, `cards_left` | an opponent has 2 cards or fewer |
| `reason.score_margin` | `points` | the best move's expected score lead over the runner-up |
| `reason.score_loss` | `points` | how many points this move loses against the best |

### Causes and merits

Added 2026-11-17 (plan Task 35, hk-games D115): why the best move is better, beside the
points. They compare the played move with the best move and appear only when the move is not
the best (review, grade, and the hint's other moves). A **cause** is in the played move's
`reasons` only when its fact is true of the played move and false of the best move; a
**merit** is in `best_reasons` only when its fact is true of the best move and false of the
played one. So the app never states a fact both moves share. Causes come strongest first: the
first one can be the headline. The keys above are unchanged.

*Unseen* cards are those neither played nor in the player's hand; "beaten" means some
combination among the unseen cards beats the play (they may be split between opponents, so
it means "could be beaten"). A *loose single* is a single of the hand's fewest-plays plan
that an unseen single beats. Card arguments are card ids; `group` is
`{"cards": ["Kd", "Kh"], "combo": "combo.pair"}`; seats are absolute.

| Key | Kind | Args | True of the move when | English sentence |
|---|---|---|---|---|
| `reason.lets_opponent_out` | cause | `player`, `cards_left` | it is a beatable play of exactly `cards_left` cards and `player` holds that many (they could go out on it), or a pass while `player` could beat the table with their whole hand or gets the lead back with one card; the best move does not | "Player {player} has {cards_left} cards and could go out on this." |
| `reason.breaks_group` | cause | `group`, `extra_plays` | it takes part of `group` from the hand's best plan and needs `extra_plays` more plays to go out than the best move | "This breaks up your {group}: {extra_plays} more play(s) to go out." |
| `reason.more_plays_to_out` | cause | `extra_plays` | it needs more plays to go out than the best move and no single group explains it (rare) | "This leaves you {extra_plays} more play(s) to go out." |
| `reason.can_be_beaten` | cause | `beaters` | it is a play that cards still out can beat (`beaters` combinations), while the best move cannot be beaten or goes out | "Cards still out can beat this, so you may lose the lead." |
| `reason.misses_sure_out` | cause | `plays` | the best move starts a line of `plays` plays to go out that nobody can beat (each but the last unbeatable), and this move does not | "The best move goes out in {plays} plays nobody can stop; this one gives that up." |
| `reason.spends_two` | cause | `cards` | it spends the 2s in `cards` and the best move spends none | "This spends your {cards}." |
| `reason.spends_high_card` | cause | `card` | it spends the hand's highest card `card` and the best move keeps it (a top 2 is left to `spends_two`) | "This spends your highest card, {card}." |
| `reason.leaves_loose_singles` | cause | `singles`, `best_singles` | it leaves more loose singles than the best move (`singles` against `best_singles`) | "This leaves {singles} loose singles, against {best_singles} after the best move." |
| `reason.keeps_low_single` | cause | `card` | it leaves `card` as a loose single lower than any the best move leaves | "This leaves {card} on its own, a single that is hard to get rid of." |
| `reason.pass_returns_lead` | cause | `player`, `cards_left` | it is a pass, the best move is a play, and `player` (holding `cards_left`) made the play on the table, so they lead again if nobody beats it | "Passing lets player {player} keep the lead with {cards_left} cards left." |
| `reason.sure_out` | merit | `plays` | the best move goes out in `plays` plays nobody can beat, and the played move does not | "This goes out in {plays} plays nobody can stop." |
| `reason.fewer_plays_to_out` | merit | `plays`, `played_plays` | the best move needs `plays` plays to go out, fewer than the played move's `played_plays` | "This needs {plays} plays to go out, against {played_plays}." |

The sure-out line is searched only when 10 cards or fewer are left after the move; the slowest
call on the 200 graded drill decisions took 3.9 ms (release build), well inside `grade`'s
600 ms. Coverage on those decisions: `docs/study-results/build-phase4.md` §4 in big2.

## Error codes

| Code | When |
|---|---|
| `error.bad_json` | the input string is not valid JSON of the expected shape |
| `error.bad_config` | `seats` is not 4 |
| `error.bad_seat` | a seat outside 0–3 |
| `error.unknown_game` | no game with that `game_id` |
| `error.unknown_variant` | an unknown rule key or value |
| `error.unknown_level` | a bot level not in `bot_levels` |
| `error.bad_card` | a malformed or repeated card id |
| `error.bad_action` | an unknown `type`, or `action.play` without cards |
| `error.illegal_action` | a legal shape the rules reject (not in hand, does not beat the table, pass when leading, 3♦ missing, last-card duty) |
| `error.game_over` | acting, hinting or asking a bot after the deal ended |
| `error.not_your_turn` | `hint` for a seat that is not to move |
| `error.bad_position` | a `Position` that cannot be rebuilt |
| `error.bad_turn` | `review_decision` for a turn past the history |
| `error.bad_network` | `load_belief` with bytes that are not a belief network |

## Measured timings

**Plan Task 45 (2026-12-06), the current engine.** 300 real decisions with a choice: one per
game from games of `expert`, `hard`, `medium` and `easy` seats (positions seed 1001), the move
played there graded with the belief network loaded. Release builds, one thread, Windows 11
desktop beside other queue jobs (queue job 980); Node 20 WebAssembly from `wasm-pack --release`.
Phone = 3 x Node, assumed (Task 39; no phone timing yet). Raw rows: `runs/p6_app45/` (not committed);
summary: `python experiments/app_timing_report.py runs/p6_app45`.

| Call | Native | Node | Phone (estimated) |
|---|---|---|---|
| `bot_action` `expert`, median / p95 | 0.12 / 0.23 ms | 0.31 / 0.71 ms | 0.9 / 2.1 ms |
| full `grade` (no budget), median / p95 / mean, per non-trivial decision | 222 / 564 / 257 ms | 728 / 2,004 / 848 ms | 2.2 / 6.0 / 2.5 s |

A deal's review for one seat is about 15 s on the phone (estimated: mean 2.5 s for each of
about 6 decisions with a choice; Task 42 found 46 % of decisions forced).

`grade` under a budget (Node; the time as a multiple of the budget; graded = share of the
non-trivial decisions whose word was shown; "differs" = graded words unlike the same build's
full grade):

| Node budget | Phone budget | wall median / p99 / max | stopped | graded | differs |
|---|---|---|---|---|---|
| 200 ms | 600 ms | 1.01 / 1.08 / 1.11 | 87 % | 47 % | 3 of 131 |
| 500 ms | 1,500 ms | 1.00 / 1.02 / 1.13 | 75 % | 56 % | 4 of 156 |
| 1,000 ms | 3,000 ms | 0.78 / 1.01 / 1.01 | 36 % | 77 % | 0 of 213 |

Of the 300 decisions, 22 were flat and 11 were answered exactly (Node build).

The `.wasm` is 1,719,985 bytes (1.7 MB) before gzip (2026-12-06). It was 1,572,286 bytes with the Q-network embedded for the old `medium`.

**Earlier timings (2026-10-28 and 10-30, the ISMCTS hint and PIMC review that Task 45 replaced).**
Opening position of seed 100, Node 22.

| Call | Native | WebAssembly (Node) |
|---|---|---|
| `hint`, 5,000 simulations | 67 ms | 72 ms |
| `hint`, 20,000 simulations | 318 ms | 258 ms |
| `bot_action` expert (10,000) | 152 ms | 113 ms |
| `review`, 300 deals per decision | 16 decisions: 141 ms | 11 decisions: 25 ms |

Per-move time of the new levels in WebAssembly (Node 22, one 25-move and one 22-move game, seed 11, 2026-10-30): `easy` mean 0.10 ms, first move 2.1 ms; `medium` mean 0.54 ms, first move 7.9 ms (the first move parses the network).

Rayon in the engine's search crate compiles for `wasm32-unknown-unknown`; with `threads = 1`
the single-thread path runs on the calling thread and no worker is spawned (checked by the
Node smoke run of `hint`, `bot_action` and `review`).
