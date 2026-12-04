# Plan: big2 bot build run (B25)

**Date:** 2026-10-29. **Repo:** `C:\Users\brian\OneDrive\Documents\workspace\repo\big2` (standalone
checkout, branch `main`). **Scope:** item 2 of `bot-stream\docs\plans\HANDOFF.md`: move the staged
reports, then phases 1–4 of `docs/research/strategy-proposal.md` (after Task 1 moves it there).
Phase 5 (the B4 research bar) is not in this plan.

Written for someone who has not seen the chat. Read first: `CLAUDE.md`, `docs/solver.md`,
`docs/rl.md`, `docs/research/strategy-proposal.md` (§2, §4–§7), `crates/app-api/README.md`,
`bot-stream\docs\decisions.md`, and `hk-games\docs\streams\bot-notes.md`.

## Goal

One Big Two brain in four layers, all Rust, all on the phone: a search (ISMCTS now, PUCT with a
network inside later), a network distilled from that search, a belief layer (rules first), and a
teaching layer (reason keys, grades, drills, levels). Measured against today's ISMCTS expert and
Charlesworth's network, with duplicate deals and 95 % intervals.

## Approach

Expert iteration. Round 0 is today's ISMCTS with a structured rollout. Each round labels
self-play decisions with the current search, trains the network on them, and puts the network
back inside the search as prior and leaf value (PUCT). A round ships only if it beats the previous
round on 1,000 duplicate deals. Phase 4 builds the teaching layer on the search's own move table.

## Constraints (copied from `bot-stream\docs\decisions.md`)

- **B5 Compute and outside code as in holdem:** local PC only; no commercial solvers; open
  source agents (e.g. DouZero, Mortal, RLCard) may be read and run as benchmarks, never
  linked or shipped.
- **B7 App first.** Mahjong and big2 ship `bot_action`, `hint`, `review`, `grade` with reason
  keys from today's bots before training; 13 cards and Dou Dizhu do the same once their rules
  engines exist.
- **B14 Outside code as local test opponents only** (Charlesworth's big2 network, the 13
  cards repos without licence, PerfectDou and AlphaDou through WSL2); never copied or
  shipped.
- **B18 Scope.** Dou Dizhu up to release 2a (beat DouZero, approach PerfectDou; no 2b, no
  full belief net). Mahjong, big2 and 13 cards follow their proposals (mahjong plus B15).
  Holdem follows the fix-and-retrain plan once Brian restarts it.
- **B19 Compute on this PC only.** No cloud, no new hardware for now.
- **B20 `quality` and `interval` fields** are requested from the app stream.
- **B22 Big2:** no four-card plays. Bots play for their own score; the only table obligation
  is the last-card duty (block when the next player holds one card), already the rules'
  default `last_card_duty = on`. Scoring for Elo, drills and training: `tiered`, as
  originally planned.

Rules of this run (from HANDOFF.md and the hk-games CLAUDE.md):
- **Never edit `crates/app-api/`.** The app stream owns it. Where a new bot or key must reach the
  app, the task says what to write in `hk-games\docs\streams\bot-notes.md`; commit that file alone
  in the hk-games checkout. If a public engine item used by `crates/app-api/src/` changes shape,
  do not change it: add a new item beside it and ask the app stream in bot-notes to switch.
- **Never stage `web/package-lock.json` or `models/big2-distilled-duty.pt`** (Brian's). Commit per
  task with `git add <named files>`; never `git add -A`.
- **Keep a path that never needs a rayon thread pool.** Every search entry point runs on the
  calling thread when `threads == 1` (Task 2 makes this explicit). The app calls with
  `threads = 1` in WebAssembly.
- Pull first: `git -C <repo> pull --rebase --autostash` (Brian's two files stay unstaged).
- Fable helpers only on tasks marked `(fable)`; opus otherwise (B1 amended). At most 4 helpers.

## Test and lint commands (run 2026-10-29, all from `C:\Users\brian\OneDrive\Documents\workspace\repo\big2`)

| Command | Time | State today |
|---|---|---|
| `cargo test --workspace` | 12 s | pass (89 tests, 1 ignored) |
| `C:\Users\brian\miniconda3\envs\big2\python.exe -m pytest -q` | 47 s | 196 passed, 1 skipped |
| `...\python.exe -m ruff check python experiments` + `ruff format --check` + `mypy python/big2` | 2 s | pass |
| `cargo clippy --workspace --all-targets -- -D warnings` | 4 s (cached; ~2 min cold) | pass |
| `cargo fmt --all --check` | 1 s | **fails** in `crates/app-api/src/lib.rs` (pyo3 block, app stream's file). Not ours to fix: Task 10 reports it in bot-notes. Until then check our crates only: `cargo fmt -p big2-cards -p big2-games -p big2-nn -p big2-big2 -p big2-search -p big2-pybind -p big2-teach --check` |
| `make test-web`, `make test-e2e` | not run | `web/` is outside this plan |

Python runs from the `big2` conda env: `C:\Users\brian\miniconda3\envs\big2\python.exe`. The `big2`
CLI is `...\envs\big2\Scripts\big2.exe`. After any Rust change under `crates/pybind`, `crates/big2`
or `crates/search`, rebuild the extension: `...\python.exe -m pip install -e ".[dev,rl]"` from the
repo root (not while a training job runs: CLAUDE.md).

## Environment facts found on 2026-10-29

- PyTorch in the `big2` env is `2.14.1+cpu`; `torch.cuda.is_available()` is **False**. Task 3
  installs the CUDA build. GPU driver 610.88.
- Two `stock_advisor` Python jobs have been running since 2026-10-28 (`backfill_news.py`,
  `news_backtest_cli`) and use CPU heavily. Before any CPU job here, run
  `Get-Process python | Select-Object Id,CPU,StartTime` and use `--workers 14` (not 20) while
  they run. The GPU showed 1.6 GB used and 64 % load from another process at planning time;
  check `nvidia-smi` before every GPU job and wait if load is over 20 %.
- `models/big2-dmc-selfplay-10h.pt` exists on disk (gitignored). It is the "DMC-10h" opponent.
  `models/big2-distilled-duty.pt` is the duty-on distilled network (Brian's file, read-only here).
- `wasm-pack` is at `C:\Users\brian\.cargo\bin\wasm-pack.exe`; target `wasm32-unknown-unknown` is
  installed; Node is v22. WebAssembly timings here are measured in Node (the app stream's method);
  phone timings (bar B6) come from the app stream on the benchmark phones (B12).

## Long-job conventions (every task marked **[long]** or **[GPU]**)

- Launch headless and detached so it outlives this session:
  ```powershell
  Invoke-CimMethod -ClassName Win32_Process -MethodName Create -Arguments @{
    CommandLine = 'conhost.exe --headless powershell.exe -NoProfile -File "C:\Users\brian\OneDrive\Documents\workspace\repo\big2\runs\<job>\run.ps1"';
    CurrentDirectory = 'C:\Users\brian\OneDrive\Documents\workspace\repo\big2' }
  ```
  `run.ps1` activates nothing: it calls `C:\Users\brian\miniconda3\envs\big2\python.exe` by absolute
  path and writes stdout to `runs\<job>\console.log`.
- Every job writes `runs\<job>\progress.json` at least every 30 minutes (what is done, what is
  next) and `runs\<job>\results.json` at the end. **Check command:**
  `Get-Content C:\Users\brian\OneDrive\Documents\workspace\repo\big2\runs\<job>\progress.json`.
- Every job resumes from its own checkpoint or shard list; the task names its resume command.
  Trainers already take `--resume`; `distill-gen` appends shards, so rerunning it resumes.
- `runs/` is gitignored. Results that matter go into `docs/study-results/build-*.md` as tables.
- Announce in the hand-back any job over 12 hours before starting it (none planned; the probes are
  10 h each).
- Do not run `pip install -e .` while a job runs (the job holds the old `_core`).

## Acceptance criteria (measurable on this PC)

Match format everywhere: duplicate deals (each deal 4×, seats rotated), **last-card duty on,
tiered scoring, no four-card plays** (B22), two lineups ("1 + 3" and "A B A B"), mean points per
deal with a 95 % interval over deals, win rate beside it. Sizes: 300 deals for go/no-go on a cheap
idea (±0.9), 1,000 deals for every "beats" claim (±0.5), 10,000 deals for final numbers (±0.15).

| # | Criterion | Task |
|---|---|---|
| A1 | The three reports live in `docs/research/` with working links | 1 |
| A2 | `PimcConfig` has `time_limit`; `ismcts`/`pimc`/PUCT with `threads = 1` never touch rayon; a test proves the single-thread path gives the same result as before | 2 |
| A3 | The min-plays planner agrees with brute force on 10,000 random hands; the decomposition list has ≤ 20 candidates on 95 % of 13-card hands | 4 |
| A4 | Structured rollout inside ISMCTS-1000 vs today's rollout: ≥ +1.0 at 300 deals, or the shortfall is recorded and the planner stays for keys only | 5 |
| A5 | Re-baseline under duty-on: ISMCTS-1000 vs 3 greedy and vs DMC-10h, 1,000 deals each, intervals recorded; σ of one deal's score in ISMCTS self-play measured | 6 |
| A6 | Distilled Q-network runs in Rust (`.pknn` v2): ≥ 99 % move agreement with PyTorch on 1,000 positions; < 1 ms per decision native | 7 |
| A7 | B1: win rate vs 3 Patwa-greedy and vs 3 Patwa-smart under `sum_of_others` scoring, 10,000 games × 3 seeds, interval recorded against 64.8 % and 43.5 % | 8 |
| A8 | Ladder v0 orders strictly, gaps ≥ 1.5 points over 500 deals, with intervals excluding each other | 9 |
| A9 | PUCT-2000 beats ISMCTS-1000 by ≥ +1.0 (interval excluding 0) at 1,000 deals, and beats ISMCTS at equal wall time on one thread | 15 |
| A10 | Distribution head loses ≤ 0.5 to the mean-score head under tiered and wins under `win_loss` (500 deals each) | 15 |
| A11 | PUCT-2000 in Node WebAssembly: ≤ 0.6 s per `bot_action`-sized call at the opening position; move changes after 100 ms in < 15 % of 300 positions | 16 |
| A12 | Each expert-iteration round beats the previous at 1,000 deals, or the loop stops and the last winner ships; result table in docs | 17 |
| A13 | Hard-constraint belief rejects a reported share of deals and loses nothing at 300 deals | 18 |
| A14 | Learned belief: log-likelihood per round reported; kept only if ≥ +0.5 at 300 deals | 19 |
| A15 | Information-set exact endgame agrees with a 100,000-simulation ISMCTS on ≥ 95 % of 300 late positions; ≤ 1 s in Node WebAssembly at its threshold | 20 |
| A16 | B2: mean score > 0 with interval excluding 0 vs Charlesworth's network in both lineups, 1,000 deals, under his rules | 21 |
| A17 | B3b: the 10-GPU-hour probe gains less against the final network than against ISMCTS-1000 and DMC-10h; validated by gaining more against greedy than against ISMCTS | 22 |
| A18 | Two training seeds do not lose to each other (interval covers 0 at 1,000 deals) | 23 |
| A19 | 10,000-deal final matches vs ISMCTS-1000 and vs Charlesworth recorded | 24 |
| A20 | Every reason key is a unit-tested fact; 50-position audit file produced for Brian | 26 |
| A21 | Re-grading the same deal with new seeds agrees on ≥ 95 % of decisions; luck-ledger terms sum to the outcome on every reviewed deal (exact to 1e-9) | 27 |
| A22 | Drill file in the engine-interface `Drill` shape, ≥ 300 drills, tag audit file of 50 for Brian | 28 |
| A23 | Error model and ladder v2: five levels order strictly with gaps ≥ 1.5 at 500 deals | 29 |
| A24 | bot-notes carries every new public item, key and request; docs synced | 10, 16, 25, 31 |

Totals **(estimate)**: GPU ≈ 51 GPU-hours ≈ **2.1 GPU-days** (budget 3). CPU long jobs ≈ 55
CPU-hours ≈ 2.3 days on 14 workers; they run beside the GPU jobs. Per-task times are in the task
headers.

---

## Phase 0 – Reports (opus)

- [x] **Task 1: Move the three staged reports into `docs/research/`** `[parallel-ok]`
  - Files: create `docs/research/strategy-proposal.md`, `docs/research/survey.md`,
    `docs/research/hard-problems.md` (copies of
    `C:\Users\brian\OneDrive\Documents\workspace\repo\bot-stream\staging\big2\*.md`); modify
    `README.md` (documentation table: three rows); modify `docs/research/prior-work.md` (one
    "see also" line at the top).
  - Done when: `rg -n '\]\((\.\./)+' docs/research/*.md` lists only links that resolve. Check with a
    script in the scratchpad that opens every relative link target from `docs/research/` and prints
    `MISSING <path>` for each miss; expected output: no `MISSING` lines. Links to
    `big2\docs\...` become `../...`; links to `bot-stream\docs\research\teaching-and-deployment.md`
    and to holdem/doudizhu proposals become absolute `file:///C:/Users/brian/OneDrive/Documents/workspace/repo/...`
    links (those repos are siblings, not inside this repo). `git status` shows only the four
    changed/added paths staged.
  - Notes: do not delete the staging copies; the coordinator removes them in bot-stream. Keep the
    files' text unchanged apart from links. Commit: "docs: research reports from the bot stream
    (survey, hard problems, strategy proposal)".

## Phase 1 – The four calls from the existing solver: what is still ours (opus; Task 4 fable)

The app stream has built `crates/app-api` (bot_action, hint, review, grade, WebAssembly, pyo3).
What remains ours: the engine-side upgrades the proposal's phase 1 lists, the re-baseline, B1,
the Rust runtime for the distilled network, and the eval harness. Everything the app must switch
to goes through bot-notes (Task 10).

- [x] **Task 2: `PimcConfig.time_limit` and an explicit single-thread path** `[parallel-ok]`
  - Files: modify `crates/search/src/pimc.rs` (add `pub time_limit: Option<Duration>`, default
    `None`; stop between determinizations when past the deadline; count what ran), modify
    `crates/search/src/ismcts.rs` and `pimc.rs` (when `cfg.threads <= 1`, call `search_tree` /
    the per-thread body directly on the calling thread; `into_par_iter` only for `threads >= 2`),
    test in `crates/search/src/pimc.rs` and `ismcts.rs`.
  - Done when: `cargo test -p big2-search` passes with two new tests: (a) `pimc` with
    `time_limit = Some(50 ms)` and `determinizations = 1_000_000` returns in under 200 ms with
    `simulations > 0`; (b) `ismcts` and `pimc` with `threads = 1` give byte-identical `Analysis`
    (same visits and sums) before and after the change on seed 7 (record the expected numbers in
    the test from a run on the parent commit). `cargo test -p big2-app-api` still passes (the app
    crate constructs `PimcConfig` with `..Default::default()`, so the new field is additive).
  - Notes: this answers the app stream's request of 2026-10-28. The single-thread path matters
    because rayon's global pool must never be built in WebAssembly. Do not add a `rayon` feature
    flag in this task; a feature flag is an open item if the app stream asks.

- [x] **Task 3: PyTorch with CUDA in the `big2` env** `[parallel-ok]` **[~10 min download]**
  (done 2026-10-29 by the coordinator: torch 2.14.1+cu130 from the `cu130` index; CUDA True on
  the RTX 4060 Ti; `test_rl.py` 18 passed in 105 s)
  - Files: none in the repo (environment only); `docs/rl.md` §6 unchanged unless the CUDA tag
    differs from `cu128`.
  - Done when: from the repo root, `C:\Users\brian\miniconda3\envs\big2\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/<tag>`
    with the tag pytorch.org lists for driver 610.88, then
    `...\python.exe -c "import torch;print(torch.cuda.is_available())"` prints `True`, and
    `...\python.exe -m pytest python/tests/test_rl.py -q` passes (it runs the trainers on every
    device present).
  - Notes: `make` is not on the PATH outside the env, so run the pip command directly. Do not
    rebuild the extension while any `big2` job runs (none should at this point).

- [x] **Task 4: Min-plays planner and decomposition enumerator** `(fable)` `[parallel-ok]`
  - Files: create `crates/big2/src/plan.rs` (`min_plays(hand, rules) -> u32`;
    `decompositions(hand, rules, max: usize) -> Vec<Decomposition>` where a `Decomposition` is a
    list of `Combo`s covering the hand with the fewest plays, ordered by a fixed tiebreak (fewest
    singles, then highest kept five-card hand first); `candidates(state, decomps) -> Vec<Candidate>`
    where a `Candidate` is a legal action plus the index of the decomposition it keeps and the
    combo it breaks, if any); modify `crates/big2/src/lib.rs` (`pub mod plan`); test module in
    `plan.rs`; modify `crates/pybind/src/lib.rs` (`min_plays(hand)` and `decompositions(hand)` for
    Python) and `python/big2/_core.pyi`.
  - Done when: `cargo test -p big2-big2 plan` passes: (a) `min_plays` equals a brute-force
    minimum-set-cover over all legal combos on 10,000 random hands of 1–13 cards under default
    rules (brute force may use a bitmask DP over subsets; cap at 13 cards); (b) rules §3 examples
    (a full house, a straight, a flush) are decomposed as expected; (c) on 1,000 random 13-card
    hands, `decompositions(hand, 8)` has ≤ 20 entries for ≥ 95 % of hands and `candidates` has
    ≤ 24 entries at the opening position. `cargo bench -p big2-big2 --bench engine` gains a
    `min_plays` row; record its time in `docs/study-results/build-phase1.md` (target < 50 µs
    per 13-card hand).
  - Notes: the DP is over per-rank suit sets, as `movegen.rs` builds combos. Both `tiered` and
    `original` scoring count cards, so "fewest plays" is the right first objective; break ties as
    above and say so in rustdoc. This module becomes the `shedding-core` seed (proposal §8); keep
    it free of `State` apart from `candidates`.

- [x] **Task 5: Structured rollout policy, and its test inside ISMCTS** **[long: ~20 min CPU]**
  (done 2026-10-29: A4 fails, +0.07 ± 0.58 at 300 deals; planner kept for keys and candidates;
  Task 11 uses the greedy rollout)
  - Files: create `crates/big2/src/bots/structured.rs` (`StructuredGreedy { epsilon, plan_depth }`
    implementing `Policy<State>`: never break a pair, triple or five-card group of the best
    decomposition to beat a single unless the planner says the hand's min-plays does not rise;
    otherwise as `Greedy`); move `bots.rs` to `bots/mod.rs` keeping every public path
    (`big2_big2::bots::Greedy` must still resolve: the app crate imports it); modify
    `python/big2/agents/__init__.py` (`greedy:structured=1` and `ismcts:rollout=structured`);
    modify `crates/pybind/src/lib.rs` for the `rollout` option; create
    `experiments/build_phase1.py` subcommand `structured-rollout`; create
    `docs/study-results/build-phase1.md` §1.
  - Done when: `cargo test -p big2-big2 structured` passes (a hand with a pair and a lone higher
    single beats a low single with the lone single, not the pair's card); then
    `big2 tournament "ismcts:iterations=1000,rollout=structured" ismcts:iterations=1000 "ismcts:iterations=1000,rollout=structured" ismcts:iterations=1000 --deals 300 --workers 14 --out runs/p1_structured/results.json`
    runs in ~15–20 min and the structured side's mean score and 95 % interval are in
    `build-phase1.md` §1 with the verdict against the +1.0 bar (A4). If it fails the bar, say so
    there and keep the planner for keys and candidates only (proposal §10).
  - Notes: duty on and tiered are the CLI defaults; keep them. `epsilon = 0.1` as today. Run
    `Get-Process python` first (environment facts).

- [x] **Task 6: Re-baseline under duty-on, and σ** **[long: ~45 min CPU]** `[parallel-ok after 5]`
  (done: vs 3 greedy +7.40 ± 0.45; vs DMC-10h +0.17 ± 0.37; σ = 27.45 points per seat-game)
  - Files: create `experiments/build_phase1.py` subcommand `rebaseline`; modify
    `docs/study-results/build-phase1.md` §2.
  - Done when: three tournaments finish with results in `runs/p1_rebaseline/*.json` and a table in
    `build-phase1.md` §2: (a) ISMCTS-1000 (best rollout from Task 5) vs 3 greedy, 1,000 deals;
    (b) ISMCTS-1000 vs `dmc:checkpoint=models/big2-dmc-selfplay-10h.pt` in the A B A B lineup,
    1,000 deals; (c) ISMCTS-1000 in all four seats, 1,000 deals, reporting the standard deviation
    σ of one seat's score per deal (this σ feeds the grade thresholds, proposal §9). Each table row
    has mean ± 95 % and win rate.
  - Notes: workers 14. The DMC-10h network was trained with duty **off**; note that beside its row.
    Note: one tournament of 1,000 deals with four searching seats is 4,000 games × ~45 decisions ×
    15 ms ≈ 45 min on 14 workers; (a) is faster.

- [x] **Task 7: The distilled Q-network in Rust (`.pknn` v2)** `[parallel-ok]`
  (done af571df: 99.9 % same move, 0.030 points RMS, 1.16 MB, 33 µs per decision; int8 only on
  the first state layer (grouped scales + bias correction), f16 elsewhere: per-row int8 gave 93 % / 0.75)
  - Files: modify `crates/nn/src/lib.rs` (format v2: a `graph` of named towers so one file holds
    the state tower, the move tower and the head; int8 weights with per-row scales, f32 bias;
    `from_bytes`; v1 still loads); create `crates/big2/src/qnet.rs` (`QNet::from_bytes`,
    `score_moves(state, legal) -> Vec<(score, win_logit)>`, and `impl Policy<State>` with a
    temperature, `QNetPolicy { temperature }`); create `python/big2/rl/export.py`
    (`export_qnet_pknn(checkpoint, out)`), CLI `big2 rl export --checkpoint ... --out ...`;
    tests in `qnet.rs` and `python/tests/test_export.py`; modify `docs/rl.md` §4 (the export).
  - Done when: `big2 rl export --checkpoint models/big2-distilled-duty.pt --out runs/p1_qnet/distilled-duty.pknn`
    writes a file under 1.2 MB; `pytest python/tests/test_export.py` passes: on 1,000 positions
    from seeded games, the Rust `score_moves` picks the same move as PyTorch on ≥ 99 % and the
    scores differ by < 0.05 points RMS; `cargo test -p big2-big2 qnet` passes (loads a tiny
    synthetic v2 file, checks the hidden-card invariance test from `features.rs` still holds);
    `cargo bench` gains a `qnet_decision` row < 1 ms (record it).
  - Notes: `models/big2-distilled-duty.pt` is Brian's: read it, never write or stage it. The
    exported `.pknn` for shipping lives at `models/big2-qnet-duty.pknn` later (Task 9 decides and
    adds the gitignore exception). Keep `crates/nn` free of big2 types.

- [x] **Task 8: B1 — Patwa's bots and scoring** `[parallel-ok]` **[~15 min CPU]**
  (done: 69.0 % ± 0.5 % vs 3 patwa-greedy (his 64.8 %); 31.2 % ± 0.5 % vs 3 patwa-smart (his
  43.5 %; our smart bot is a tuned approximation))
  - Files: create `python/big2/agents/patwa.py` (`PatwaGreedy`, `PatwaSmart` as described in
    `docs/research/survey.md` §2.4: keep 2s, avoid orphan singles by hand-written penalties);
    modify `python/big2/agents/__init__.py` (specs `patwa-greedy`, `patwa-smart`); modify
    `python/big2/eval/tournament.py` (option `score_as="sum_of_others"`: winner takes the sum of
    the others' cards left, computed from penalties after the deal, no engine change; and a
    `seat_random=True` mode for Patwa's protocol); modify `python/big2/cli/main.py` (`--score-as`,
    `--seat-random`); tests in `python/tests/test_agents.py` and `test_tournament.py`; create
    `experiments/build_phase1.py` subcommand `b1`; `build-phase1.md` §3.
  - Done when: `pytest python/tests/test_agents.py python/tests/test_tournament.py` passes (a
    hand-made deal where `sum_of_others` and tiered disagree is asserted); `b1` runs ISMCTS-1000
    vs 3 patwa-greedy and vs 3 patwa-smart, 10,000 games per cell, 3 seeds, and writes the win rate
    with a 95 % interval per cell to `build-phase1.md` §3 against 64.8 % and 43.5 %.
  - Notes: Patwa's bots are re-implemented from his text (B14 allows reading; nothing is copied).
    Say in the doc that his agents are approximations.

- [x] **Task 9: Eval harness and ladder v0** **[long: ~30 min CPU]** (after 5, 7)
  (done: order strict; A8 fails only at ISMCTS-1000 → 5000, gap +0.55 [+0.16, +0.94] < 1.5;
  Task 29 retunes)
  - Files: create `python/big2/eval/harness.py` (both lineups, bootstrap 95 % intervals over
    deals, paired differences, one JSON report shape `{"candidate", "opponent", "lineup", "deals",
    "mean", "ci95", "win_rate", "win_ci95", "seconds_per_move"}`), CLI `big2 match <cand> <opp>
    --deals N --lineups both`; create `experiments/build_phase1.py` subcommand `ladder`; modify
    `.gitignore` (`!/models/big2-qnet-duty.pknn`) and add that file from Task 7's export;
    `build-phase1.md` §4.
  - Done when: `pytest python/tests/test_harness.py` passes (a two-seat synthetic result gives the
    expected paired mean and an interval that shrinks with √N); `ladder` runs the five levels
    random / `greedy:structured=1,epsilon=0.1` / `qnet:temperature=1.0` / ISMCTS-1000 /
    ISMCTS-5000 in a round-robin of 500 deals and writes the ordering, the gaps and their intervals
    to `build-phase1.md` §4 against the 1.5-point bar (A8).
  - Notes: this is the `eval-harness` seed (proposal §8). If a gap is under 1.5, report it; Task 29
    retunes the ladder. Ladder v0 does not change the app's levels: Task 10 proposes the switch.

- [x] **Task 10: bot-notes entry for phase 1** (after 2–9)
  (done: hk-games 23c381e (items, level switch, numbers, fmt) and 5342a50 (time_limit). The B20
  reminder was dropped: the app stream accepted `quality`/`interval` on 2026-10-29.)
  - Files: modify `C:\Users\brian\OneDrive\Documents\workspace\repo\hk-games\docs\streams\bot-notes.md`
    only (newest entry first; commit it alone in that checkout with `git add docs/streams/bot-notes.md`);
    modify `docs/study-results/build-phase1.md` (summary table at the top).
  - Done when: the entry lists: (1) `PimcConfig.time_limit` done (their request), with the commit;
    (2) new public items and that no existing item changed shape: `big2_big2::plan`,
    `bots::StructuredGreedy`, `qnet::{QNet, QNetPolicy}`, `big2_nn` v2; (3) the proposal to
    switch levels: `easy` → `StructuredGreedy { epsilon: 0.1 }`, `medium` → `QNetPolicy` from
    `models/big2-qnet-duty.pknn` (bytes handed to the engine), `hard`/`expert` unchanged until
    phase 2; (4) the measured numbers (A4, A5, A8) in three lines; (5) `cargo fmt --all --check`
    fails in `crates/app-api/src/lib.rs` (theirs); (6) B20 reminder: `quality` and `interval`
    fields still await their answer. `git -C hk-games log -1 --stat` shows only bot-notes.md.
  - Notes: the app stream edits the hk-games checkout; pull with `--rebase` before editing.

## Phase 2 – The network inside the search (opus; Task 14 fable)

- [x] **Task 11: Relabel round 0 with the structured ISMCTS** **[long: ~3 h CPU, headless]**
  (done bd179ec; job finished 2026-10-29 11:35: greedy rollout (Task 5), 2,740,296 searched
  decisions, 13,800,253 candidate rows, 5,030 shards in `runs/round0/data`. "≥ 5 M" read as
  candidate rows; rerun `runs\round0\run.ps1` to add decisions if Task 12 needs more.)
  - Files: modify `python/big2/rl/distill.py` (`distill-gen` stores per decision: the candidate
    list from `plan::candidates`, each candidate's visits, mean score, win rate; the final cards
    left of all four seats relative to the actor; who leads the next trick); modify
    `crates/pybind/src/lib.rs` if the generator needs the candidate list from Rust; test
    `python/tests/test_rl.py::test_distill_gen_round0_fields`; create `runs/round0/run.ps1`.
  - Done when: the test passes on a 2-game run (shards hold the new arrays with the right shapes);
    then the job runs headless: `big2 rl distill-gen --out-dir runs/round0/data --workers 14 --iterations 1000 --rollout structured --minutes 200`
    and `progress.json` reports ≥ 5 M decisions (`sum of shard rows`). Check:
    `(Get-ChildItem runs\round0\data\*.npz | Measure-Object).Count` and `progress.json`. Resume:
    rerun the same command (shards append).
  - Notes: duty on, tiered, default rules. Use the rollout that won Task 5. 25 % of the time the
    generator plays a random top-3 move (today's behaviour), keep that.

- [x] **Task 12: Network v2: cards-left distribution, all-seat and prior heads** **[GPU: 2–4 h]**
  (code dfef495, `pytest -k v2` passes. Adds a 0.5-weight auxiliary loss: tiered score from the
  distributions vs the search's mean score per candidate, since cards-left targets exist only for
  the played move. Done 2026-10-29 14:10: patience stop after 50 min (62,398 steps; no better
  validation loss in 6 evaluations); `best.pt` is step 21,049 at 20 min. Validation loss per head
  on 55,046 held-out decisions: actor 1.576, seats 1.818, prior 1.259, score 0.0083 (total 4.657);
  prior top-1 68.5 %, score RMS 4.56 points. `test_export.py -k v2` on the final `best.pt`: prior
  argmax 99.9 %, distributions L1 mean 0.0013 (99th percentile 0.0068) on 1,000 positions. Export:
  `runs/net_r0/pvnet-r0.pknn` (1.17 MB). Extension rebuilt (`pip install -e ".[dev,rl]"`).)
  - Files: modify `python/big2/rl/model.py` (`QNetV2`: shared state tower; per candidate a
    14-way cards-left distribution for the actor and for each of the three opponents (4 × 14),
    plus a policy logit; the mean-score output is `distribution · payoff(scoring)` computed in the
    model for any `scoring`); modify `python/big2/rl/distill.py` (`distill-train --model v2`:
    cross-entropy for the distributions and the prior from visit shares, weighted by visits);
    tests in `python/tests/test_rl.py`; `docs/rl.md` §2 and §3.3; create `runs/net_r0/run.ps1`.
  - Done when: `pytest python/tests/test_rl.py -q -k v2` passes (shapes; the tiered payoff vector
    reproduces rules §7.1 exactly for 0–13 cards: `[0,1,…,7,16,18,30,33,36,52]` as penalties, then
    the pairwise settlement); the headless job
    `big2 rl distill-train --model v2 --data-dir runs/round0/data --run-dir runs/net_r0 --device cuda --minutes 180`
    ends with `results.json` holding validation loss per head and `best.pt`. Check:
    `progress.json`. Resume: `--resume runs/net_r0/latest.pt`.
  - Notes: ≈ 0.8–1.0 M parameters; keep the state tower 512–256 as today so Task 7's export path
    stays. Three heads' loss weights 1 : 1 : 1 (open question 3 for Brian lists the alternative).

- [x] **Task 13: Policy-value network in Rust** `[parallel-ok with 12 once the v2 shapes are fixed]`
  (done: on `runs/net_r0/best.pt` at 5 min of training, prior argmax 99.9 %, distributions L1 mean
  0.0016 (99th percentile 0.007) on 1,000 positions; `pvnet_evaluate_opening` 39 µs native, recorded in
  `docs/rl.md` §4.1. Rerun `pytest python/tests/test_export.py -k v2` on the final `best.pt`.
  `lead_value` rebuilds positions with `State::from_position` (no history); an additive `State`
  method would keep the history.)
  - Files: create `crates/big2/src/pvnet.rs` (`PvNet::from_bytes`, `evaluate(state, candidates)
    -> PvOutput { prior: Vec<f32>, dist: [[f32; 14]; 4], score: f32 }`, `score_for(scoring)`,
    `plays_to_out` passthrough from the planner, `lead_value` = score if actor leads next minus
    score if not, from two evaluations); modify `python/big2/rl/export.py` (v2 export);
    tests; `cargo bench` row `pvnet_evaluate`.
  - Done when: `pytest python/tests/test_export.py -k v2` passes (Rust vs PyTorch: prior argmax
    agrees ≥ 99 %, distributions within 0.01 L1 on 1,000 positions); `cargo bench` row shows
    < 0.3 ms per evaluation at the opening (record it: the PUCT budget rests on this number).
  - Notes: the file goes to `models/big2-pvnet-r0.pknn` with a gitignore exception once Task 15
    picks a winner; until then under `runs/`.

- [x] **Task 14: PUCT with the network inside** `(fable)` (after 13)
  (done 2026-10-29: `big2_search::puct` (`puct`, `puct_with`, `PuctConfig`, `PuctAnalysis { analysis,
  first_answer }`, generic `PuctPolicy`), trait `big2_games::PriorValue` implemented by `PvNet`;
  `analyze(algorithm="puct", net=…, c_puct=…, anytime_first_ms=…)` and spec `puct:net=…,simulations=…`
  (pybind not rebuilt: the trainer runs). Scoring comes from the state's rules, not a `scoring_payoff`
  field (the search crate knows no game). Quick check with the 15-minute `best.pt`
  (`runs/p2_puct/pvnet-r0-early.pknn`), 60 deals vs 3 greedy, one thread under a CPU job: PUCT-300
  +0.6 ± 5.0 at 15 ms per move; PUCT-2000 −1.0 ± 5.8 at 100 ms per move. Task 15 measures properly.)
  - Files: create `crates/search/src/puct.rs` (`PuctConfig { simulations, time_limit, c_puct,
    threads, seed, objective, scoring_payoff, endgame_threshold, endgame_max_nodes,
    anytime_first_ms }`; information-set tree over public actions as `ismcts.rs`, but the
    expansion uses the network's prior over `candidates`, no rollouts: the leaf value is the
    network's per-seat score; multi-player: each node's value is for the player who chose it;
    returns `Analysis` plus `first_answer: Option<Action>` taken at `anytime_first_ms`); modify
    `crates/search/src/lib.rs` (export); `crates/big2/src/bots/puct.rs` or a `PuctPolicy` in
    `pvnet.rs` implementing `Policy<State>`; pybind `analyze(..., method="puct", net=...)`;
    Python agent spec `puct:simulations=2000,net=PATH`; tests.
  - Done when: `cargo test -p big2-search puct` passes: (a) with `threads = 1` and a seed, two runs
    are identical; (b) the hidden-card invariance test from `ismcts.rs` holds for PUCT; (c) on a
    position with one immediately winning move, PUCT-100 picks it; (d) `time_limit = 50 ms` returns
    in < 120 ms. `cargo test -p big2-app-api` still passes (nothing of theirs changed).
  - Notes: the leaf value comes from the network's distribution dotted with the payoff vector of
    the game's scoring, so one model serves `tiered`, `original` and `win_loss`. Keep the
    `threads == 1` path on the calling thread (Task 2's rule). `c_puct` default 1.5; Task 15 tries
    1.0 and 2.5 on 300 deals and keeps the best.

- [x] **Task 15: Phase 2 matches** **[long: ~4 h CPU, headless]** (after 14) (Brian 2026-11-11, D95: a recorded miss counts as done for milestone 1)
  (**results in, bars failed; fallback running.** Job finished 2026-10-29 19:47; tables and
  verdicts in `build-phase2.md` §1–§4. A9 fails: PUCT-2000 vs ISMCTS-1000 at 1,000 deals −0.12
  [−0.78, +0.56] in `1+3`, −1.78 [−2.42, −1.13] in `ABAB`; at 0.5 s per move −1.81 and −2.44.
  A10 fails: distribution head vs Task 7 qnet −1.34 (`ABAB`, tiered), −0.21 (`ABAB`, win_loss).
  `c_puct` 2.5 best, all negative. Fallback (proposal §10 row 2): calibration check and
  `leaf = λ·network + (1−λ)·rollout` at 300 deals, `build-phase2.md` §6. Calibration done
  2026-10-30 (§6.1): prior calibrated (ECE 0.005), value over-spread (slope 0.86) and +0.8
  optimistic. `PuctConfig { leaf_network_weight, rollout_moves }` and `puct_with_rollout`
  added; λ = 1 bit-identical to before (golden-fingerprint test). Fallback match done
  2026-10-30 03:07 (`runs\p2_fallback`, §6.2): PUCT-2000, c_puct 2.5, λ = 0.5 vs ISMCTS-1000 at
  300 deals +0.30 [−0.84, +1.41] `1+3`, +0.61 [−0.56, +1.73] `ABAB` (λ = 1: −1.28, −1.39);
  λ = 0 −0.65, +0.62. Fallback fails the bar too: a tie. Next step (one more round, then
  ISMCTS ships as `expert` if PUCT still ties) in `docs/open-items.md`. Task 15 stays open
  only for A9; Task 16's WebAssembly timing waits for a free CPU.)
  (job started 2026-10-29 14:43, headless, 8 workers (13 cards and mahjong jobs share the CPU),
  `runs\p2_matches\run.ps1` = `experiments/build_phase2.py all --workers 8`, order a, d, c, b;
  expected end ≈ 19:00 (b, 0.5 s per move, is ~3.5 h of it). The script opts out of Windows power
  throttling: a detached headless launch otherwise gave each worker ~0.15 of a core. Check:
  `Get-Content C:\Users\brian\OneDrive\Documents\workspace\repo\big2\runs\p2_matches\progress.json`
  (moves every 100-deal block; `runs\p2_matches\results.json` appears at the end). Resume: rerun
  `run.ps1` (finished subcommands skipped, saved blocks read back). Then copy the four
  `runs\p2_matches\*\table.md` into `build-phase2.md` §1–§4 with verdicts. New agent
  `pvnet:checkpoint=…` (v2 network played greedily, game's scoring) for (c); search agents now
  play a forced move without searching (same seeds as before).)
  - Files: create `experiments/build_phase2.py` (subcommands `puct-vs-ismcts`, `equal-time`,
    `heads`); create `docs/study-results/build-phase2.md`; `runs/p2_matches/run.ps1`.
  - Done when: `build-phase2.md` holds, each with mean ± 95 % and win rate in both lineups:
    (a) PUCT-2000 vs ISMCTS-1000, 1,000 deals (A9 bar: ≥ +1.0, interval excluding 0);
    (b) PUCT vs ISMCTS at equal wall time on one thread (0.5 s per move each), 1,000 deals;
    (c) the v2 network's distribution head vs the Task 7 mean-score network as `qnet` policies,
    500 deals under tiered and 500 under `win_loss` (A10); (d) `c_puct` in {1.0, 1.5, 2.5} on 300
    deals each. Check: `progress.json`. Resume: the script skips a subcommand whose `results.json`
    exists.
  - Notes: if (a) fails the bar, follow proposal §10 row 2: check the prior's calibration (log
    loss on held-out round-0 data) and try `leaf = 0.5·network + 0.5·short rollout`; record both.

- [x] **Task 16: Ladder v1, WebAssembly timing, bot-notes for phase 2** (after 15)
  (Bot-notes entry posted 2026-11-01. Not ticked: A11's time part is unmet in the app build, and
  `pvnet::teaching_numbers` does not exist; build it only if a PUCT level is proposed.)
  (**Timing done 2026-11-01** (`build-phase2.md` §5, r3's network, a 13 cards probe beside it):
  PUCT-2000 λ 0.5 at the opening 0.83 s with the app's build flags (A11 bar 0.6 s: not met), 0.28
  s with SIMD; PUCT-300 0.14 s and 0.05 s; move changes after 100 ms in 3.0 % of 300 positions
  (bar < 15 %: met). Harness: `crates/search-wasm` (example `puct_timing`),
  `experiments/wasm_timing.mjs`. **Not ticked:** the bot-notes entry is drafted, not posted, and
  says PUCT does not ship: the done-when's `hard` → PUCT-300 proposal and `models/big2-pvnet-r0.pknn`
  no longer apply. Tick when the entry is in bot-notes.)
  - Files: create `crates/search/examples/puct_timing.rs` (times PUCT-300 and PUCT-2000 at the
    opening position and the anytime move-change share over 300 positions) plus
    `experiments/wasm_timing.mjs` that runs it in Node after
    `wasm-pack build crates/search --example`-style packaging (a tiny `crates/search-wasm` crate
    with `wasm-bindgen` is acceptable if `wasm-pack` cannot build an example directly); modify
    `crates/big2/src/bots/ladder.rs` later (Task 29) not here; `build-phase2.md` §5; bot-notes
    entry. If the app stream has already wired PUCT into `crates/app-api`, time through their
    Node build instead (read-only use of their crate).
  - Done when: `build-phase2.md` §5 records PUCT-2000 and PUCT-300 time per call in Node
    WebAssembly at the opening position (A11 bar: ≤ 0.6 s for 2,000) and the share of 300
    positions where the move changes after `anytime_first_ms = 100` (bar: < 15 %). The bot-notes
    entry lists: new items `big2_search::puct`, `PvNet`, `PuctPolicy`, the model file
    `models/big2-pvnet-r0.pknn` and its size; the proposal `hard` → PUCT-300, `expert` → PUCT-2000;
    `numbers.plays_to_out`, `numbers.lead_value` and `reason.helps_seat {seat, delta}` as functions
    the engine offers (`pvnet::teaching_numbers(state, analysis)`); the measured A9–A11 numbers;
    the request for phone timings on the benchmark phones (B6).
  - Notes: phone measurements are the app stream's; ask, do not wait.

## Phase 3 – Iterate, belief, exact endgames, external bars (opus; Tasks 19, 20 fable)

- [x] **Task 17: Expert-iteration rounds 1–3** **[long: per round ~6 h CPU labelling + 2–4 GPU-h + 2 h CPU eval; headless]** (closed 2026-11-11 by Brian: "For now ship the search bot as expert and queue the round 4 task as Milestone 2"; ISMCTS ships as `expert`, D97 in hk-games; round 4 is Task 17b)
  (**All three rounds done 2026-11-01; not ticked: A9 is not met in both lineups, so no network
  ships** (`build-phase3.md` §1). r3 PUCT-2000 λ 0.5 vs ISMCTS-1000 at 1,000 deals +1.06
  [+0.46, +1.67] 1+3 (passes), +0.66 [+0.08, +1.28] ABAB (fails); r3 vs the teacher ISMCTS-5000
  +0.04 [−0.52, +0.57], −0.00 [−0.62, +0.58], so the teacher stays; calibration slope 1.06; A12
  not run. The done-when names a shipped `models/big2-pvnet-final.pknn`; none exists. The open
  items' default stands until Brian answers: stop after round 3, ISMCTS ships as `expert`. A
  round 4 is not approved. History follows.)
  (**Round 1 done 2026-10-30, A9 fails** (`build-phase3.md` §1): r1 PUCT-2000 λ 0.5 vs
  ISMCTS-1000 at 1,000 deals +0.46 [−0.18, +1.13] 1+3, +0.16 [−0.47, +0.81] ABAB (round 0:
  −0.12 / −1.78); calibration slope 1.03; A12 not run. **Round 2 done 2026-10-31, A9 fails
  the +1.0 bar but is significant** (`build-phase3.md` §1): r2 λ 0.5 vs ISMCTS-1000 at 1,000
  deals +0.76 [+0.13, +1.37] 1+3, +0.86 [+0.29, +1.50] ABAB; calibration slope 1.05; A12 not
  run; no r2-vs-ISMCTS-5000 number, so the teacher stays. **Round 3 running** (the last
  approved round): teacher ISMCTS-5000; r3 from r2's weights on round-1 + 2 + 3 labels;
  calibration; λ screen; A9 at 1,000 deals; A12 (r3 vs r2) only if A9 passes; then r3 vs
  ISMCTS-5000 at 1,000 deals (`expert_iteration.py --stages teacher`, `runs\round3\vs_teacher`)
  for Brian's teacher rule. Job `runs\b25_round3\run.ps1`, launched 2026-10-31 02:50 detached,
  PowerShell PID 2632 (conhost 18520), CPUs 4–19, Normal priority; labelling at ~6,200
  decisions/min on 8 workers after 9 min (other games' jobs share the CPU). Expected end
  ≈ 09:00–10:00 on 2026-10-31 (≈ 12:00 if A12 runs). Check: `Get-Content
  C:\Users\brian\OneDrive\Documents\workspace\repo\big2\runs\b25_round3\progress.json` and
  `run.log` (details `runs\round3\label\progress.json`, `runs\net_r3\progress.json`,
  `runs\round3\progress.json`, `runs\round3\vs_teacher\progress.json`). Resume: relaunch the
  same `run.ps1` detached (command in its header); every step skips finished work. Then copy
  `runs\round3\table.md` and `runs\round3\vs_teacher\table.md` into §1 and apply the stop
  rule (open items). Round-2 history follows.)
  (**Round 2** (rounds 1–3
  approved): same teacher ISMCTS-5000 (Brian 2026-10-30: "use teacher unless distilled model
  wins significantly"; r1 does not beat it); r2 from r1's weights on round-1 + round-2 labels
  (`DistillV2Config.extra_data_dirs`, `expert_iteration.py --extra-data`, default rounds
  1..N−1; test `test_distill_v2_trains_on_several_folders`); calibration; λ 0.5 / 1 screen at
  300 deals, the better at 1,000 (A9); r2 vs r1 (A12) only if A9 passes. Plus two Task 29
  ladder probes (hard ISMCTS-500 / 1,000) in the training window. Job
  `runs\b25_round2\run.ps1`, launched 20:58 detached, PowerShell PID 33548 (conhost 33200),
  CPUs 4–19, Normal priority; labelling at ~4,800 decisions/min on 8 workers. Expected end
  ≈ 03:00–04:00 on 2026-10-31 (≈ 06:00 if A12 runs). Check: `Get-Content
  C:\Users\brian\OneDrive\Documents\workspace\repo\big2\runs\b25_round2\progress.json` and
  `run.log` (details `runs\round2\label\progress.json`, `runs\net_r2\progress.json`,
  `runs\round2\progress.json`). Resume: relaunch the same `run.ps1` detached (command in its
  header); every step skips finished work. Then copy `runs\round2\table.md` into §1.
  Round-1 history follows.)
  (**round 1 prepared and queued 2026-10-30.** Per `docs/open-items.md`: teacher ISMCTS-5000
  (beat ISMCTS-1000 +1.09 [+0.35, +1.87] in ladder v0; PUCT λ 0.5 only tied it at ~4× the
  cost), 800,000 decisions (12 h cap; ~107 ms per decision per worker measured under load);
  `train_v2` gains `init` (round 0's weights) and round 1 trains with score weight 100, prior
  1, distributions 0.25 each (value on every candidate's search score); calibration slope check
  (`build_phase2.py calibration --data-dir`); PUCT-2000 c 2.5 at λ 1 and 0.5 vs ISMCTS-1000,
  300 deals each, the better λ at 1,000 (A9), r1 vs r0 at 1,000 only if A9 passes (A12).
  `experiments/expert_iteration.py round 1`; tiny end-to-end run (tag `_tiny`) passed and was
  deleted. **Queued job** `runs\b25_round1\run.ps1`, launched 04:24, PowerShell PID 29832
  (conhost 9176), CPUs 4–19, Normal priority: waits for the mahjong Task 11 job (PID 10588),
  then labels on 8 workers (~4–6 h with the 13 cards job beside it), then trains r1 on the GPU
  while the CPU plays Tasks 18 and 20 (`build_phase3.py all`, ~4 h), then round 1's matches
  (~3.5 h; ~8.5 h if A12 runs). Expected end ≈ 12–19 h after the mahjong job ends (≈ 05:00–
  12:00 on 2026-10-31 if it ends at 17:00). Check: `Get-Content
  C:\Users\brian\OneDrive\Documents\workspace\repo\big2\runs\b25_round1\progress.json` (and
  `run.log`; details in `runs\round1\label\progress.json`, `runs\net_r1\progress.json`,
  `runs\p3_matches\progress.json`, `runs\round1\progress.json`). Resume: relaunch the same
  `run.ps1` detached (command in its header); every step skips finished work. Then copy
  `runs\round1\table.md` into `build-phase3.md` §1 and the two `runs\p3_matches\*\table.md` into
  §2 and §4.)
  - Files: create `experiments/expert_iteration.py` (`round N`: label 4 M decisions with
    PUCT-500 using net r(N−1) on 14 workers → train net rN with `--resume` from r(N−1) → match
    PUCT-2000(rN) vs PUCT-2000(r(N−1)), 1,000 deals, both lineups → write
    `runs/round{N}/results.json` and a row in `docs/study-results/build-phase3.md` §1; stop rule:
    if the interval does not exclude 0 on the positive side, mark "stopped" and exit 0);
    `runs/round{N}/run.ps1`.
  - Done when: `build-phase3.md` §1 has one row per round run (at most three) with the verdict, and
    names the shipped network (`models/big2-pvnet-final.pknn`, gitignore exception). Check:
    `Get-Content runs\round1\progress.json`. Resume: `expert_iteration.py round 1 --resume`
    (skips labelling if the shard count is reached, resumes training from `latest.pt`, skips the
    match if `results.json` exists).
  - Notes: 25 % random top-3 moves in labelling stay. GPU per round 2–4 h; check `nvidia-smi` first.
    If round 1 loses to round 0, do not run rounds 2–3; record it (proposal §10 row 3).

- [x] **Task 18: Hard-constraint belief from the rules** `[parallel-ok]`
  (**done 2026-10-30.** `RulesMask` in `belief.rs` (rejection sampler,
  counters, `Sampler::weight`), `Rewind::history_consistent` (State: one backward pass over
  the history, tested equal to a full replay); `analyze(belief="rules")` for ISMCTS and PUCT
  with `belief_rejection_share`/`belief_fallbacks`; spec `belief=rules`. `cargo test -p
  big2-search rules_mask` passes (3 tests). Full run (`runs/p3_matches/a_rules_mask/`,
  `build-phase3.md` §2): mean rejection share 0.5 % of draws per decision (1.0 % of decisions
  reject any); PUCT-2000 with vs without, 300 deals: +0.20 [−0.40, +0.82] 1+3, +0.08
  [−0.47, +0.65] ABAB. A13 met (loses nothing). Play changes in only a few deals.)
  - Files: modify `crates/search/src/belief.rs` (`RulesMask`: a `Sampler` that rejects a sampled
    deal if replaying the history under it makes any observed action illegal: last-card duty
    singles, a `locked_out` pass, a play of cards the deal gives to someone else; counts
    rejections); pybind option `belief=rules`; agent spec option; tests; `build-phase3.md` §2.
  - Done when: `cargo test -p big2-search rules_mask` passes (a constructed history where seat 1
    played a single below their highest card while seat 2 held one card is rejected for every deal
    that gives seat 1 a higher card); a 300-deal match PUCT-2000 with `belief=rules` vs without,
    both lineups, is in `build-phase3.md` §2 with the mean rejection share per decision (A13: the
    interval includes or exceeds 0).
  - Notes: `belief.rs` already rejects illegal plays inside `log_likelihood`; this task makes the
    hard mask a sampler of its own, cheap enough for the phone (no greedy model). Each rule is a
    future reason key (`reason.control.safe_single`, Task 26).

- [x] **Task 19: Learned belief per round, kept only if it pays** `(fable)` **[GPU: ~2 h per round; CPU 1 h]** `[parallel-ok]` (beside earlier phases: job 46 already ran; recording its numbers needs no Task 15 or 17 result) (**done 2026-11-10:** round 1 recorded in `build-phase3.md` §3; A14 missed, teaching only)
  (**code done 2026-11-10 (slot 2); job running, not ticked.** Python `python/big2/rl/belief.py`
  (`big2 rl belief-gen`, `belief-train --export`; 476 k parameters; the net corrects the
  hand-size baseline), Rust `big2_big2::belief_net::BeliefNet`, `big2_search::NetSampler` +
  `DealPrior`, `analyze(belief="net", belief_net=…)` for ISMCTS and PUCT, match command
  `experiments/build_phase3.py belief`; tests pass (3 + 2 Rust, 4 Python). Data comes from
  self-play of round 1's network by its prior, not PUCT self-play (PUCT: ~0.2 s per move,
  1 M positions would be ~50 CPU-hours). **Round 1 only** (the plan says once per round at most).
  Queue job 46 (`hkq.ps1 status`; `hkq.ps1 log 46`; `runs\belief\run.log` in the slot-2
  worktree `.worktrees\.worktrees\big2-2`): generate 1 M positions, train, export
  `runs\belief\belief-r1.pknn`, 300-deal match PUCT-2000 net vs rules mask →
  `runs\belief_r1\results.json`. Then: copy the numbers into `build-phase3.md` §3 (held-out
  log-likelihood from `runs\belief\v1\results.json`), apply the A14 rule, tick.)
  - Files: create `python/big2/rl/belief.py` (small net ≤ 0.5 M parameters: from the actor's view
    predict, for each unseen card, which of the three opponents holds it; trained on 1 M positions
    from PUCT self-play of the current round; `big2 rl belief-train`); `.pknn` export; create
    `crates/search/src/belief_net.rs` (`NetSampler`: draw candidates uniformly, weight by the
    net's log-likelihood, tempered as `Belief` does today); tests; `build-phase3.md` §3.
  - Done when: `build-phase3.md` §3 reports, per round trained: held-out log-likelihood per card
    vs the uniform baseline (today's measurement was 0.37 → 0.40), and a 300-deal match PUCT-2000
    with `NetSampler` vs `RulesMask`. Rule: keep the sampler in the ladder only if the gain is
    ≥ +0.5 with the interval excluding 0 (A14); otherwise record "teaching only".
  - Notes: the net's per-card posterior feeds `reason.control.highest_out` even when strength
    gains nothing. Run after Task 17's round 1 exists; once per round at most.

- [x] **Task 20: Information-set exact endgame with forced proofs** `(fable)` `[parallel-ok]`
  (**done 2026-11-01:** everything in the done-when is recorded (`build-phase3.md` §4). Node
  WebAssembly: no hidden-card threshold stays under 1 s; 10 cards in play does (95th percentile
  0.10 s, slowest 0.36 s), so `max_cards` 10 stays. A15: time met, agreement missed at 94.2 %
  against 95 %. History follows.)
  (**code done 2026-10-30, full run queued.** `infoset_endgame.rs` (`InfosetConfig { threshold
  12, max_cards 10, max_nodes 1 M }`, `InfosetResult { exact, forced, deals, excluded }`,
  `Forced { winner, plays }`), `Game::hidden_count`/`for_each_deal` (State enumerates every
  split), hook at the root of ISMCTS and PUCT (`infoset_endgame` setting; golden fingerprints
  unchanged), `analyze(infoset_endgame=…)` returns `exact`/`forced`. `cargo test -p
  big2-search infoset` passes (6 tests incl. the hand-provable forced win and the 13-hidden
  refusal). Finding: cost follows cards in play, not hidden cards (§4 probe; open item), hence
  `max_cards`. **Full run done 2026-10-30** (`runs/p3_matches/b_endgame/`, `build-phase3.md`
  §4): 240 of 300 positions solved within 20 M nodes; same move as ISMCTS-100,000 85.8 %,
  same exact value 94.2 % (A15 bar 95 %: missed); native 95th percentile under 1 s only up to
  10 cards in play (hidden-card thresholds 8/10/12 are all over 1 s), so `max_cards` 10 stays;
  300-deal match with vs without: +0.19 [−0.40, +0.82] 1+3, +0.07 [−0.49, +0.65] ABAB.)
  - Files: create `crates/search/src/infoset_endgame.rs` (when unseen cards ≤ `threshold`
    (default 12): enumerate every consistent deal (≤ 34,650), solve each by `Endgame::solve_actions`
    under a shared node cap, average per action by the sampler's weights; `forced: Option<Forced
    { result, plays }>` when every deal agrees on the winner for the best move); hook into PUCT and
    ISMCTS as the leaf when the threshold is met (`cfg.infoset_endgame: bool`); pybind option;
    tests; `build-phase3.md` §4.
  - Done when: `cargo test -p big2-search infoset` passes (a 3-card endgame where the forced win
    is provable by hand is reported as `forced`; a position with 13 unseen cards is not solved);
    `experiments/build_phase3.py endgame` writes to §4: agreement with ISMCTS-100,000 on 300 late
    positions sampled from PUCT self-play (A15 bar ≥ 95 %), time per call native and in Node
    WebAssembly at thresholds 8, 10, 12 (pick the largest under 1 s and record it), and a 300-deal
    match PUCT-2000 with vs without the endgame against PUCT-2000 opponents (not greedy ones).
  - Notes: the node cap is per call, shared across deals; when it is hit, fall back to the network
    leaf and say so in the result (`exact: false`). This is `quality: {"exact": true}` later.

- [x] **Task 21: B2 — Charlesworth's network as a local opponent** **[~1 h CPU]** (needs open question 1)
  (**Done 2026-11-05** after Brian's yes: no difference detected, paired diff +0.06 ± 0.26
  (1+3) and +0.04 ± 0.30 (ABAB), 1,000 deals each, so A16 is missed; `build-phase3.md` §5.)
  (Earlier: **Skipped until Brian answers 2026-11-01:** open question 1 has no answer in `docs/open-items.md`
  or `bot-stream\docs\decisions.md` beyond B14's general rule; question 1 of the open items'
  2026-11-01 item asks it.)
  - Files: modify `crates/big2/src/rules.rs` (`four_card_plays: bool`, default `false`, not in
    `names!`, so the app's `meta()` does not list it); modify `combo.rs`/`movegen.rs` (two pairs
    and four of a kind as four-card plays when the flag is on; ordering per Charlesworth's rules as
    read in `survey.md` §2.1); differential test rows; create `python/big2/agents/external/charlesworth.py`
    (NumPy forward pass of his released checkpoint: 412 features, 1,695-action head, our own code
    from his published description; weights under `runs/external/charlesworth/`, gitignored, never
    committed); create `experiments/build_phase3.py b2`; `build-phase3.md` §5.
  - Done when: `cargo test -p big2-big2` and `pytest python/tests/test_differential.py` pass with
    the flag off (unchanged behaviour: the differential test still agrees on 5,000 games) and new
    unit tests with the flag on; `b2` plays PUCT-2000 (final net) vs Charlesworth under his rules
    and his scoring (via `--score-as`), 1,000 deals, both lineups, and §5 records mean ± 95 %
    (A16) and the licence state.
  - Notes: `RuleSet` is constructed in `crates/app-api` via `RuleSet::default()` plus field sets
    (shapes.rs:157), so an added field with a default breaks nothing; verify with
    `cargo test -p big2-app-api`. The network trained without four-card plays plays under them
    here; report that handicap. If Brian answers "no" to open question 1, skip the Python agent and
    record B2 as "not run".

- [x] **Task 22: B3b — the best-response probe** **[GPU: 3 × 10 h, three separate headless jobs]** (after 17)
  (**Code done and queued 2026-11-01** in the one job of Task 24's status: `--opponents`,
  `test_dmc_frozen_opponents`, `build_phase3.py probe`, `probe-eval`. Third candidate is
  `expert`, not the network; every probe starts from the distilled duty network; the evaluation
  also compares at equal games (`build-phase3.md` §6).)
  - Files: modify `python/big2/rl/dmc.py` (`--opponents <spec>`: three frozen seats play the given
    agent spec; the learner holds one seat, rotated per game); CLI flag; tests
    (`test_rl.py::test_dmc_frozen_opponents` on a 1-minute run); `experiments/build_phase3.py probe`;
    `build-phase3.md` §6; `runs/probe_{ismcts,dmc10h,final}/run.ps1`.
  - Done when: §6 holds, for each of the three candidates (ISMCTS-1000, DMC-10h, the final PUCT
    network as a `qnet`-style policy), the probe's final gain against the candidate at 1,000 deals
    with intervals, plus the validation run (a 2-hour probe gains more against 3 greedy than
    against 3 ISMCTS-1000). A17: the gain against the final network is the smallest. Check:
    `progress.json` per job. Resume: `--resume runs/probe_<x>/latest.pt`.
  - Notes: 10 GPU-hours each; run them one at a time; check `nvidia-smi` and the GPU queue
    (HANDOFF: big2 is first) before each. Announce each in the hand-back. The probe plays against
    a Rust policy for ISMCTS; for the network candidates it plays against the exported `.pknn`
    through the pybind, so the frozen seats stay on the CPU.

- [x] **Task 23: Cross-play of two seeds** **[GPU: 2–4 h; CPU 2 h]** (after 17)
  (**Queued 2026-11-01** in the one job of Task 24's status: seed B from fresh weights on rounds
  1–3's labels, then PUCT-2000 r3 vs seed B, `build_phase3.py seeds-train`, `seeds-match`,
  `build-phase3.md` §7.)
  - Files: `experiments/expert_iteration.py round 1 --seed 1 --tag seedB` (reuse); `build-phase3.md` §7.
  - Done when: §7 records PUCT-2000(seed 0) vs PUCT-2000(seed 1), 1,000 deals, both lineups; A18:
    the interval covers 0. If it does not, record it as a risk (proposal §10 row 4).

- [x] **Task 24: Final 10,000-deal matches** **[long: ~9 h CPU each, headless]** (after 17, 21)
  (**Queued 2026-11-01:** `expert` (ISMCTS-10,000 + exact endgame) vs ISMCTS-1000, the bot that
  ships by default, not PUCT-2000 (`build-phase3.md` §8); Charlesworth ran in Task 21 (§5).
  One job for Tasks 24, 23 and 22: `runs\b25_tasks22_24\run.ps1`, launched 2026-11-01 06:05
  detached, PowerShell PID 26572 (conhost 23152), CPUs 4–19, Normal priority; 8 workers at about
  92 % of a core each. Order: Task 24 with seed B's training beside it, Task 23's match, the five
  probes (34 h), the probe evaluation. Expected end ≈ 02:00–08:00 on 2026-11-03. Check:
  `Get-Content C:\Users\brian\OneDrive\Documents\workspace\repo\big2\runs\b25_tasks22_24\progress.json`
  and `run.log` beside it (details: `runs\final_matches`, `runs\net_seedB`, `runs\seed_crossplay`,
  `runs\probe_<name>`, `runs\probe_eval`, `progress.json` in each). Resume, also after a Windows
  Update restart: relaunch the same `run.ps1` detached (command in its header); every step skips
  finished work. Don't edit `experiments/build_phase3.py` or `python/big2/rl/dmc.py` while it
  runs: each step reads them when it starts. Then copy the three `table.md` files into
  `build-phase3.md` §6–§9.)
  - Files: `experiments/build_phase3.py final`; `build-phase3.md` §8; `runs/final_matches/run.ps1`.
  - Done when: §8 holds PUCT-2000(final) vs ISMCTS-1000 and vs Charlesworth (if run), 10,000
    deals each, both lineups, mean ± 95 % and win rate (A19). Check: `progress.json`. Resume: the
    script resumes from the last saved deal index in `progress.json`.

- [x] **Task 25: Phase 3 docs and bot-notes** (after 17–24) (Brian 2026-11-17: "yes"; the orchestrator added the entry to hk-games `docs/streams/bot-notes.md`, hk-games 877b6f9; every other Task 25 file was done 2026-11-17: check and tick)
  (**Started 2026-11-01:** `docs/solver.md` §6.3–6.5, `docs/rl.md` §3.3, `docs/architecture.md`,
  and a summary table with sources (`build-phase3.md` §9) cover what is known. Left: the job's
  results in that table, the README findings table, and the bot-notes entry.)
  - Files: `docs/study-results/build-phase3.md` summary table; `docs/solver.md` §6 (PUCT, rules
    mask, information-set endgame); `docs/rl.md` (v2 net, expert iteration loop, belief net);
    `docs/architecture.md` (new modules); `README.md` findings table; hk-games bot-notes entry.
  - Done when: every number in the summary table has a source `runs/<job>/results.json` named
    beside it; bot-notes lists the shipped model file name and size, the new public items
    (`RulesMask`, `NetSampler`, `infoset_endgame`), what `quality` would carry (`{"samples": n}` or
    `{"exact": true}`) once they accept B20, and the B2/B3 results in three lines.

- [x] **Task 32: Rollout best response against the shipped `expert`** `[parallel-ok]` **[long: 1–2 CPU-days, job queue cpu lane]** (beside earlier phases: it tests the bot that ships now and needs no Task 15 or 17 result) (job 88 ended 2026-11-11 11:54 with exit 0, a 4.8 h run, checked by the orchestrator: a full run, 120 of 120 deals in runs\rollout_br_full (progress.json), so the estimate below was too high; full run, cpu lane; est. ~37 h wall on 8 threads (60 deals x 2 lineups, 8 rollouts, rollout iterations 10,000, ~17,700 CPU-s per deal pair from the pilot); output runs
ollout_br_full in the big2-workers worktree (needs its copied pythonbig2_core.pyd); resume: rerun runs
ollout_br
un.ps1 through the queue, raise --deals in it to add deals (same seeds, same deals.jsonl); a worker then records pilot and run in §7a and ticks)
  (Job 47 is a pilot, not the run: it took 17 minutes, not 1–2 CPU-days, and its rollouts
  played ISMCTS-100, not `expert`'s ISMCTS-10,000. Pilot results, 40 deals each: 1+3 −1.35 ± 3.75,
  ABAB −0.59 ± 1.92, 2.6 s per searched decision; files in
  `.worktrees\.worktrees\big2-2\runs\rollout_br\`. Orchestrator 2026-11-10: rerun with
  `--rollout-iterations` as close to 10,000 as the 2-CPU-day budget allows, timed from the
  pilot, with a new `--out` folder; record the pilot and the run in §7a, then tick.)
  (Added 2026-11-10 on Brian's word "Yes, add all three", from the strength-check research: no
  outside test of `expert` exists, and Charlesworth's network only ties it, A16.)
  - What: one seat plays a best response found by rollouts. At each decision it tries every legal
    move and plays each out many times, with the other three seats played by `expert`'s own code
    (ISMCTS-10,000 + exact endgame). It keeps the move with the best mean. No training.
  - Files: create `experiments/rollout_br.py` and a test that runs it on a few deals; add a
    section to `docs/study-results/build-phase3.md`; `runs/rollout_br/run.ps1` (job queue,
    `hkq.ps1 add -Lane cpu`, reads `$env:HKQ_THREADS`, resumes from `progress.json`).
  - Done when: the section records the attacker's mean score per deal against three `expert`,
    with a 95 % interval, in both lineups, and the deal count. Choose the deal count so the run
    fits 2 CPU-days. No bar is set: a gain whose interval excludes 0 goes to `docs/inbox.md` as
    a question for Brian.

- [x] **Task 33: Best-response probe trained from scratch** `[parallel-ok]` **[GPU: 10 h, job queue gpu lane]** (beside earlier phases: it tests the bot that ships now and needs no Task 15 or 17 result) (ready 2026-11-14: queue job 69 finished 11:19, exit 0; training 600 min, 98,176 games, last learner score -3.86 (`runs\probe_scratch_expert\progress.json`); the 1,000-deal match is in `runs\probe_scratch\` of `C:\Users\brian\OneDrive\Documents\workspace\repo\.worktrees\big2-workers`; a worker records the numbers in §6.1 and ticks)
  (Added 2026-11-10 on Brian's word "Yes, add all three". Task 22's probes start from the
  distilled network, so they may share the teacher's blind spots.)
  - What: Task 22's probe (`dmc.py --opponents`, `build_phase3.py probe`), but from fresh
    weights, with three `expert` seats frozen. Reuse Task 22's code; add only a from-scratch flag
    if the code lacks one.
  - Files: `runs/probe_scratch_expert/run.ps1` (job queue, `jobq.ps1 add -Lane gpu`); the probe
    section (§6) of `docs/study-results/build-phase3.md`.
  - Done when: §6 records the probe's gain against `expert` at 1,000 deals with a 95 % interval,
    beside Task 22's distilled-start probes. Check: `progress.json`. Resume: `--resume
    runs/probe_scratch_expert/latest.pt`. A gain whose interval excludes 0 goes to the inbox.

## Phase 4 – Teaching depth (opus; Task 27 fable)

The teaching code lives in a new crate we own, `crates/teach` (package `big2-teach`), so the app
stream can call it from `crates/app-api` without us touching their crate.

- [x] **Task 26: `big2-teach`: reason keys from the move table** `[parallel-ok]`
  (done 2026-10-30, opus: `crates/teach` is a workspace member; `MoveTable` (from the paired
  evaluator or any `Analysis`), `reasons_for`/`reasons` with the 11 keys, rules in rustdoc and
  `crates/teach/README.md`; `reason.helps_seat` (the proposal's spelling, not `reason.value.*`)
  needs the gain's paired interval to exclude 0; `reason.plan.keeps` only names a group the
  chosen play leaves whole. `cargo test -p big2-teach reasons` 25 tests (fire / must-not per
  key); clippy clean. Audit: `build_phase4.py audit` → `runs/p4_audit/hints-50.json`, 50 entries
  (counts in `build-phase4.md` §0). The audit runs the native `big2-teach` program, so no
  extension rebuild was needed.)
  - Files: create `crates/teach/` (`Cargo.toml`, `src/lib.rs`, `src/reasons.rs`): `Reason { key:
    &'static str, args: serde_json::Value }`, `reasons_for(state, analysis, candidates, chosen)
    -> Vec<Reason>` with the proposal's keys: `reason.plan.keeps {combo}`, `reason.plan.breaks
    {combo, cost}`, `reason.control.pass_to_keep {card}`, `reason.value.score_vs_win
    {score_delta, win_delta}`, `reason.tempo.plays_to_out {mine, theirs: [3]}`,
    `reason.control.safe_single {card}` (no unseen card beats it), `reason.control.highest_out
    {card}`, `reason.value.gap {points}`, `reason.counterfactual.outcomes {best, played,
    deals}`, `reason.helps_seat {seat, delta}`, `reason.counterfactual.forced {result, plays}`;
    each key's rule in rustdoc and in `crates/teach/README.md` (the table the app stream copies
    into their README); add to workspace members; tests; `experiments/build_phase4.py audit`
    writes `runs/p4_audit/hints-50.json` (50 positions, hint, reasons, for Brian's audit, B11).
  - Done when: `cargo test -p big2-teach` passes with one test per key that constructs a position
    where the key must fire and one where it must not; `cargo clippy -p big2-teach --all-targets
    -- -D warnings` clean; the audit file exists with 50 entries (A20).
  - Notes: keys are true by construction: each is a feature difference between two candidates plus
    the solver's value gap, never a guess (hard-problems §8). Keep the app's existing keys
    (`reason.keeps_control` etc.) untouched; ours are additions. serde_json is already a workspace
    dependency through app-api; add it to `crates/teach` directly.

- [x] **Task 27: Paired grader, σ thresholds with "unclear", luck ledger** `(fable)` `[parallel-ok]` (beside earlier phases: orchestrator's call 2026-11-10, since Tasks 26 and 30 of this phase were built while phase 3 ran) (inbox default taken: A21 uses compatible agreement; orchestrator's call 2026-11-10, Brian may change it)
  (**code done 2026-10-30 by opus (not fable: B25 helper brief); repeatability bar not met.**
  `grade.rs` (`evaluate_paired`, `grade_from_table`, `grade_paired`/`grade_paired_table` with
  doubling while `unclear` up to `max_deals`, `Thresholds { from_sigma, APP }`, σ 27.45 →
  0.69 / 2.75 / 6.86), `ledger.rs` (`luck_ledger`, `Ledger::from_tables`, exact by
  construction). `cargo test -p big2-teach -- grade ledger` passes (11 tests: ledger sums to
  1e-9 on 200 random deals, a forced move grades `best`). `build_phase4.py regrade`
  (`build-phase4.md` §1, 52 s): same grade with a new seed 90.2 % (A21 bar 95 %: not met;
  compatible 97.6 %), `unclear` 13.4 %, phone vs 10× 87.2 % (bar 90 %: not met; compatible
  94.9 %), ledger error 4e-15 (met). Budget probe up to 4,800 deals: 93.8 % strict. Open item:
  which agreement measure A21 uses. Orchestrator's call 2026-11-10: the default, compatible agreement (97.6 %, met); a worker ticks it after recording this in decisions.md.)
  - Files: create `crates/teach/src/grade.rs` (`grade_paired(position, played, cfg) -> Graded {
    loss, interval, grade, seed }`: every legal move evaluated on the same sampled deals so noise
    cancels; thresholds as multiples of σ from Task 6 (`good < 0.025σ`, `inaccuracy < 0.1σ`,
    `mistake < 0.25σ`, `blunder ≥ 0.25σ`, written as a `Thresholds` struct with those defaults
    and a constructor from σ; `"unclear"` when the 95 % interval crosses a line); create
    `src/ledger.rs` (`luck_ledger(deal) -> Ledger { deal_strength, opponents_errors, own_errors,
    residual }` whose terms sum to the seat's final score); tests; `experiments/build_phase4.py
    regrade`; `docs/study-results/build-phase4.md` §1.
  - Done when: `cargo test -p big2-teach grade ledger` passes (ledger sums exactly on 200 random
    deals; a forced move grades `best`); `regrade` re-grades 50 self-play deals twice with
    different seeds and writes the agreement share to §1 (A21 bar ≥ 95 %) and the share of
    `"unclear"` grades; and the phone-sized grader (300 deals) agrees with a 10× grader on ≥ 90 %.
  - Notes: σ comes from Task 6 (expected ≈ 20 points; then the lines are 0.5 / 2 / 5 points). The
    app's current lines are 1 / 3 / 9 points; open question 3 asks Brian which to ship. Both
    tables are in `crates/teach/README.md`.

- [x] **Task 28: Drill miner, seed ratings, mistake clustering** **[long: ~3 h CPU]** (after 26, 27)
  (**code done 2026-10-30, tiny run only; the full run is pending.** Miner in Rust:
  `big2-teach mine` (self-play by easy, medium, hard, hard; paired table of 600 deals per
  decision; candidate = gap ≥ 2 with interval above 0, easy and medium wrong on ≥ half of 16
  samples, expert right; every graded mistake with the best move's keys; `raw.jsonl`,
  resumes from `progress.json`). Python: `big2/teach/drills.py` (Drill shape, rating formula,
  skill from keys, validation, audit sample), `big2/teach/cluster.py`, CLI `big2 teach
  mine-drills` / `big2 teach cluster`; `pytest python/tests/test_drills.py` 7 passed
  (incl. a native 4-deal run validated against the §6 shape). Positions come from ISMCTS
  self-play, not PUCT (open items). **Full run done 2026-10-30** (700 deals in 185 s;
  `build-phase4.md` §2): 502 drills, every §6 field present, 50-drill audit file, 55 mistake
  clusters beside the app's skill list. **Ticked 2026-11-10 (slot 3):** the seed formula spread 548 points (A22 needs ≥ 600), so the
  inbox default is applied (orchestrator's call 2026-11-10; Brian may change it): rank by share wrong, then
  by gap, stretched over 600–1,400 (`RATING_FORMULA = "bands"` in `big2/teach/drills.py`; `"seed"` restores the old formula; decision 0004). Re-run: 553 drills, ratings 600–1,400, `drills/big2.json` committed.)
  - Files: create `python/big2/teach/drills.py` (mine positions from PUCT self-play where the
    ladder disagrees: `easy` and `medium` wrong, `expert` right, value gap ≥ 2 points; rating =
    1000 + 400 × (share of levels wrong) − 100 × log2(gap); emit the engine-interface `Drill`
    shape with `source: "solver"`, `solver: {samples, gap}`, `skill` from the reason keys of the
    best move); `python/big2/teach/cluster.py` (group graded mistakes by their key sets; print the
    clusters as the `skill.*` candidates); CLI `big2 teach mine-drills`, `big2 teach cluster`;
    tests; output `drills/big2.json` (≥ 300 drills) and `runs/p4_audit/drills-50.json`;
    `build-phase4.md` §2.
  - Done when: `pytest python/tests/test_drills.py` passes (the output validates against the shape
    in `hk-games\docs\engine-interface.md` §6: every drill has `id`, `game`, `skill`, `prompt`,
    `position`, `seat`, `rating`, `answers`, `source`); `drills/big2.json` has ≥ 300 entries with
    ratings spread over at least 600 points; `cluster` output is in §2 next to the skill list in
    `hk-games\app\src\drills\big2.json` (A22). Hand the file over in Task 31's bot-notes entry.
  - Notes: the Miro "Frame 7" curriculum is read-only (D30) and not reachable from here; compare
    with the app's skill list instead and name the unmatched clusters as new-skill candidates.
    Human solve rates (Spearman) arrive only after release: open item, not a task.

- [x] **Task 29: Error model and ladder v2** **[long: ~45 min CPU]** (after 26) (beside earlier phases: orchestrator's call 2026-11-10, since Tasks 26 and 30 of this phase were built while phase 3 ran) (inbox default taken: hard = ISMCTS-500, expert = ISMCTS-10,000 + exact endgame, short top gap recorded; orchestrator's call 2026-11-10, Brian may change it)
  (**Ticked 2026-11-10 (slot 3): inbox default (a) applied: `hard` = ISMCTS-500 (`ladder.rs`, app preset, UI text, docs/ui.md); `expert` = ISMCTS-10,000 + exact endgame; top gap +1.02 recorded short of A23 bar 1.5. `cargo test -p big2-teach ladder` 2 passed.** Earlier: **code done 2026-10-30, tiny run only; the 500-deal round is pending.**
  `crates/big2/src/bots/error_model.rs` (`ErrorModel<P>`, `Mistake` with keys
  `mistake.hold_two_too_long`, `mistake.break_pair_for_single`, `mistake.miss_safe_single`,
  `choose_explained` returns the mistake). `cargo test -p big2-big2 error_model` 6 passed
  (each rate ± 1 % over 100,000 draws; 300 noisy deals, every move legal, every mistake
  fires). Ladder in `crates/teach/src/ladder.rs`, not `crates/big2` (`hard`/`expert` need
  `big2-search`, which `big2-big2` cannot depend on): `random`, `easy` (StructuredGreedy ε 0.1
  + rates 0.5), `medium` (Q-net T 1.0 + rates 0.15), `hard` ISMCTS-2,000, `expert`
  ISMCTS-10,000 + exact endgame (ISMCTS, not PUCT, per open items). `cargo test -p big2-teach
  ladder` 2 passed. `big2-teach ladder` / `build_phase4.py ladder`. Tiny run (8 deals, small
  searches): every upper level ahead of the one below (+3.97, +2.56, +1.41, +0.34), intervals
  about ± 3, so nothing is decided yet. **Full run done 2026-10-30** (500 deals per pair,
  777 s; `build-phase4.md` §3): easy vs random +6.56 ± 0.50, medium vs easy +3.15 ± 0.56,
  hard vs medium +3.08 ± 0.46, **expert vs hard −0.03 ± 0.38**. A23 not met at the top; the
  plan's knobs (temperature, rates) only reach easy and medium. **Probes done 2026-10-30**
  (round-2 job; `build-phase4.md` §3): `hard` = ISMCTS-1,000: hard vs medium +2.76 ± 0.46,
  expert vs hard +0.31 ± 0.40 (order not strict); `hard` = ISMCTS-500: +2.72 ± 0.49 and
  **+1.02 ± 0.40** (strict order, top gap short of 1.5). Which `hard`/`expert` ship is Brian's
  call (`docs/open-items.md`). **Not ticked.**)
  - Files: create `crates/big2/src/bots/error_model.rs` (`ErrorModel { hold_two_too_long,
    break_pair_for_single, miss_safe_single }` rates; wraps any `Policy<State>` and applies a
    named mistake with its rate, returning which key fired so review can show it); the five
    levels as named constructors in `crates/big2/src/bots/ladder.rs` (`random`, `easy =
    StructuredGreedy + ErrorModel(hand-set rates)`, `medium = QNetPolicy { temperature } + thin
    ErrorModel`, `hard = PUCT-300`, `expert = PUCT-2000 + infoset endgame`); `experiments/build_phase4.py ladder`;
    `build-phase4.md` §3.
  - Done when: `cargo test -p big2-big2 error_model ladder` passes (each mistake fires at its rate
    ± 1 % over 100,000 draws, and never produces an illegal move); the ladder round-robin of 500
    deals is in §3 with strict ordering and gaps ≥ 1.5 points (A23); if a gap is short, the
    task tunes `temperature` and the rates and records the final values in `ladder.rs` rustdoc.
  - Notes: the blind ranking by a strong player (proposal §7, phase 4) needs Brian's time: open
    question 5; the measured gaps are the evidence this plan can give.

- [x] **Task 30: Convention-gap check (scaffold)** `[parallel-ok]`
  (done 2026-10-30: `python/big2/teach/convention_gap.py` (key set per decision, 200-point
  rating bands, weighted slope of the disagreement rate per 100 points; tags `convention`
  (flat, rate ≥ 15 %), `skill` (falls ≥ 1 point per 100), `rare`, `too_few`), CLI
  `big2 teach convention-gap <log>`; `pytest python/tests/test_convention_gap.py` 4 passed
  (the synthetic log's flat set is `convention`, the falling one `skill`). Waits for real logs
  (B13).)
  - Files: create `python/big2/teach/convention_gap.py` (reads a game log in the hk-games review
    shape: list of `{position, played, best, loss, rating}`; groups disagreements by reason-key set
    and by player rating band; prints the sets whose disagreement rate does not fall with rating,
    tagged "convention"); test on a synthetic log; CLI `big2 teach convention-gap <log>`.
  - Done when: `pytest python/tests/test_convention_gap.py` passes (a synthetic log with one
    rating-independent disagreement and one rating-dependent one is split correctly).
  - Notes: real logs exist only after release with consent (B13); the script waits for them.

- [x] **Task 31: Phase 4 docs, handover, bot-notes** (after 26–30)
  (done 2026-11-17: summary in build-phase4.md, README synced, entry in hk-games bot-notes (387544e). Rust tests, fmt, clippy pass; the Python tests were NOT run: no `big2._core` is built in this worktree. Third audit file named in the plan has no source: two exist.)
  - Files: `docs/study-results/build-phase4.md` summary; `crates/teach/README.md` (keys, grades,
    thresholds, ledger, drills); `docs/architecture.md`, `README.md`, `docs/ui.md` if the web UI
    changed (it should not); hk-games bot-notes entry.
  - Done when: bot-notes lists: `big2-teach` and how to call `reasons_for`, `grade_paired`,
    `luck_ledger`; the full key table; the two threshold tables and which one Brian chose (or
    "pending, open question 3"); `drills/big2.json` as the handover (≥ 300 drills, shape checked)
    and where it lives; the ladder v2 constructors to switch the five levels to; the three audit
    files for Brian. Full tests and lint pass (the table at the top, minus the app crate's fmt).

---

## Phase 5 - A win-chance bot (milestone 2)

Task 17b was moved here from Phase 3 on 2026-11-17 by the orchestrator: it waits for milestone 2, and under the phase rule it held Tasks 22 to 25 and 31, whose job ended on 2026-11-03 (`runs\b25_tasks22_24\progress.json`: step done) and which only need their results written up.

- [ ] **Task 17b: Expert-iteration round 4** (waiting: milestone 2, Brian 2026-11-11: "For now ship the search bot as expert and queue the round 4 task as Milestone 2") <!-- task id=17b wait=inbox -->
  - Why: r3 PUCT-2000 vs ISMCTS-1000 at 1,000 deals: +1.06 (1+3, passes A9) and +0.66 (ABAB, fails);
    r1 +0.46 / +0.16, r2 +0.76 / +0.86 (`docs/study-results/build-phase3.md`).
  - Files and done when: as Task 17 for one more round, labelled by ISMCTS-5000, network from r3.
  - Brian 2026-11-11 (hidden-card network, answer "(a)"): the round's hidden-card network also guesses each
    opponent's hand shape (five-card hands, pairs, triples, 2s and aces held) beside the per-card guess;
    the search weights imagined deals by both; compare against the card-only network on the same test.
    The round's labelling and opponent model are still to be settled with Brian before this task starts.

- [x] **Task 35: a reason for every move the coach can only price today** (opus) `[parallel-ok]`
  (done 2026-11-17: `contrast_reasons` in `crates/app-api/src/reasons.rs`, 10 cause keys and 2 merit keys added to `reasons`/`best_reasons` in review, grade and hint; 200 graded losses from `drills/big2.json`: 0 % before, 90.0 % now; all 8 coach examples get a cause; slowest call 3.9 ms. `cargo test --workspace --release` passes; Python tests 418 passed, 6 skipped (run against a locally unpacked `_core` wheel, shared env untouched); wasm-pack web build and the `python`-feature wheel build. Entry for hk-games bot-notes: `docs/bot-notes-reasons-entry.md` (the orchestrator pastes it). build-phase4.md §4.)
  - Why: hk-games D115 and `docs/decisions/0005-reasons-and-bot-notes.md` (Brian, 2026-11-17: "yes"). In the app's 10 Big2 coach examples (hk-games `docs/coach-voice-examples.md`), 8 headlines are the points sentence alone (examples 2-8 and 10), because `reasons` gives only `cards_left`, `lowest_beating`, `saves_high_card` and the points, none of which says why the best move is better.
  - What: for the played move and for the best move, `crates/app-api/src/reasons.rs` adds causes and merits that the search already knows or can compute cheaply, each a key with numbers the app can print. First list, for the 8 examples and for 200 graded decisions from stored games, what truly separates the best move from the played one; then cover the most common cases. Candidates to check, not a fixed list: the play gives up the lead when a control card was held; it breaks a five-card hand, a pair or a triple that was needed later; it spends a 2 or the top card of a kind too early; it leaves an opponent with few cards a free play; it keeps a single low card that cannot be shed later; passing here lets the next player go out; the best move keeps the lead to the end (exact endgame). A key only when the fact is true for this move and false for the other (played against best), so the app never states a cause both share.
  - Files: `crates/app-api/src/reasons.rs`, its tests, `crates/app-api/README.md` (each new key: meaning, numbers, an English sentence), `crates/teach` if the facts belong there, `docs/study-results/build-phase4.md` (a short section), `docs/bot-notes-reasons-entry.md` (the entry for hk-games bot-notes: new keys, their numbers, example sentences; the orchestrator pastes it).
  - Done when: on the 200 graded decisions that lost points, at least 80 % carry a cause that is true of the played move and not of the best move (state the share before and the share now); on the 8 examples each has one; no existing key changes meaning or shape; `cargo test` and the Python tests pass; the wasm and server modules build; the notes entry file exists.
  - Notes: no model training, CPU only, minutes per run. Keep move time inside the app's budget (`grade` 600 ms). The hk-games side is coach-voice plan Task 17, which the orchestrator releases when this task and thirteen-cards Task 6.1 are ticked.

- [x] **Task 34: Train a model that maximises the chance of going out first, and match it against the best bot** (opus) `[parallel-ok]` (Brian 2026-11-11: "Add new task for Big2, at milestone 2, train a new model that only optimizes changes of winning (instead of EV) and have it compete against our best bot"; Brian 2026-11-17: "big2 highest-winrate bot can start now, since we've not decided what to do with mahjong and doudizhu. It can come before poker") **[GPU: hours, job queue gpu lane]**
  - Why: every bot today maximises expected points (the cards-left penalty). Brian wants to see
    a bot whose only goal is to win the deal (go out first), and how it fares against `expert`.
  - What: the same training pipeline as today's best network, with the value target changed to
    1 when the seat goes out first and 0 otherwise; the search uses that value too. Train it to the
    same budget as the network it is compared with, so the objective is the only difference.
  - Files: the training and search code the current network uses (a config switch, not a copy),
    their tests, `docs/research/results/` (a new results file), `docs/bot-notes` if the stream uses it.
  - Done when: a duplicate match (10,000 deals, seats rotated, same deals for both) of the win-chance
    bot against `expert` reports both the share of deals each wins and the points per deal, each with
    a 95 % interval; the GPU training goes through `jobq.ps1` in the gpu lane.
  - Queue (2026-11-17): the gpu lane is free. Poker job 181 (cpu lane, river data, ends about 18 Nov 17:30) is running; Brian allows this task ahead of poker. Queue the CPU labelling through `jobq.ps1` (cpu lane, at most 8 threads). If it cannot start beside job 181, send the orchestrator a QUESTION; never cancel or reorder another project's job yourself. Long jobs: end the turn with the task marked waiting on the job number.
  - Queue order (orchestrator, 2026-11-17 14:36; Brian: "swap so big2 gets second priority", "swap so test runs get third priority"): this task's jobs were re-queued ahead of the Dou Dizhu test jobs, same script and arguments: label = job 193 (cpu, no wait), train = 194 (gpu, after 193), match = 195 (cpu, after 194). Jobs 187, 188, 190 are cancelled; read 193/194/195 wherever a line says otherwise.
  - Queue order, later the same day (15:35): the Dou Dizhu search jobs 201-208 go first (Brian's order: search first, big2 second), so train = job 209 (gpu, after 193) and match = job 210 (cpu, after 209); 194 and 195 are cancelled. Label job 193 is unchanged and running.
  - Expected play (Brian, 2026-11-11: "It should pass greedily to optimize late game dominance"): the bot should learn to pass often and keep its strongest cards to control the end of the deal. The win-only target is meant to teach this, not a hand-written rule. Report how often each bot passes when it could play, and how many of its 2s and five-card hands it still holds when an opponent is down to 3 cards or fewer, for both bots.
  - Orchestrator's calls (2026-11-17, Brian may change them): the win pipeline relabels its own round 0 (ISMCTS-1000, objective win, 2,740,296 decisions, fresh weights), so the objective is the only difference from r3; λ = 0.5 and `c_puct` 2.5 are fixed, with no per-round matches; only the final 10,000-deal match vs `expert` and a 1,000-deal habits pass are played.
  - Built 2026-11-17 (slot 1, 5d02d6d): `--objective win` in `experiments/expert_iteration.py` (rounds 0-3 into `runs/round<N>_win`, `runs/net_r<N>_win`); `generate(objective=)` and `DistillV2Config.value_target="win"` in `python/big2/rl/distill.py` (CLI `distill-gen --objective`, `distill-train --value-target`); `experiments/win_chance.py` (final match, habits, table); `experiments/win_chance_job.ps1 -Stage label|train|match`; test `test_rl.py::test_win_objective_labels_trains_and_plays`; results file `docs/research/results/win-chance-bot.md` (method written, numbers pending). Smoke run of the whole chain at tiny sizes passed.
  - Queue (all in the big2-workers worktree; they import big2 from it through PYTHONPATH, so do not rebuild its `_core` while one runs): job 193 cpu labels rounds 0-3 (~12 h on 8 threads), job 194 gpu trains r0-r3 (after 193), job 195 cpu final match + habits (after 194; ~16 h); the orchestrator set this order, Dou Dizhu jobs 196-198 follow. Check: `jobq.ps1 status`; the files `runs/round<N>_win/label/progress.json`, `runs/net_r<N>_win/progress.json`, `runs/win_chance/progress.json`. Jobs 184, 187, 188 and 190 (earlier copies) were cancelled by the orchestrator (184 after five minutes); its shards in `runs/round0_win/data` are valid and count toward the target. A failed job resumes when added again with the same script and args.
  - Then: copy `runs/win_chance/table.md` and the calibration lines (`runs/round<N>_win/f_calibration/`) into `docs/research/results/win-chance-bot.md`, add a bot-notes line only if the bot is to ship, and tick.
  - Done 2026-11-18 (slot 1): job 210 ended. Win-chance bot vs `expert`, 10,000 duplicate deals: deals won 27.5 % vs 24.2 % (`1+3`, diff +3.3 % [+2.9, +3.8]) and 26.8 % vs 23.2 % (`ABAB`, +3.5 % [+3.1, +4.0]); points per deal paired −19.24 [−19.59, −18.89] (`1+3`) and −18.36 [−18.72, −18.01] (`ABAB`). It passes 39 % vs 21 % when it could play and holds more 2s and five-card hands late. Does not ship (no bot-notes line). Results: `docs/research/results/win-chance-bot.md`.
- [x] **Task 36: self-play pilot with the luck taken out (the mahjong method)** (opus) `[parallel-ok]` (checkpoint) (beside earlier phases)
  - Why: Brian, 2026-11-26: "try the self-play luck removal approach with big2 to utilize the currently idle GPU".
  - What worked elsewhere, and what did not: mahjong lab Task 29 (`hk-mahjong-lab/docs/plans/2026-11-16-self-play-network.md`, setting `oracle`): a value head that sees every hidden hand, used only for the advantage; it went from -0.40 to +1.21 a hand above its hand-written benchmark bots in 24 GPU-h, two thirds of the gain by hour 4. Dou Dizhu Task 26/27 (`doudizhu` repo, `docs/study-results/self-play-gap.md`): from a start already level with its benchmark, self-play beat its own copies (+0.036 a deal) but not the outside benchmark (-0.025), and without the KL pull it got worse within an hour. Read both before designing.
  - Build: from the current best network (the one inside `expert`'s search, or say which and why), self-play with (1) the luck removed: each deal replayed with the seats rotated, the advantage measured against the other replays of the same deal (duplicate), plus the oracle value head as in mahjong if it fits the trainer (`python/big2/rl/dmc.py` or a new trainer; say which); (2) a small constant KL pull to the start network, weight picked by a 30-minute smoke run; (3) because of Dou Dizhu's lesson, a share of seats played by frozen opponents (earlier checkpoints and the start network), not only the latest copy.
  - Queue: gpu lane, training in 4-hour jobs (so Dou Dizhu Task 28's short checks can run between them), at most 24 GPU-h in all, a checkpoint every hour. Measuring (cpu lane or gpu, whichever is free): each 4-hour checkpoint against the start network and against a fixed outside opponent that self-play never trains against (ISMCTS-1000, or PUCT with the start network; same fixed deals each time, duplicate seating, 95 % ranges). Stop rule: if hour 8 is not better than the start against the outside opponent by more than its 95 % range, stop and report.
  - Done when: the smoke run trains without error; the queue holds the jobs (ids in this task); after the run or the stop, a table (start, each 4 h checkpoint; vs start and vs the outside opponent) in `docs/study-results/` and an inbox question to Brian: keep the new network for `expert` / keep the old one. Never start a second long run without his word.
  - Notes: CPUs 4-19 only; no sound; local only, no paid API; the shipped `expert` and the hk-games app are not changed by this task.
  - Built 2026-11-26 (slot 1): trainer `python/big2/rl/selfplay.py` (new: `dmc.py` learns move values, not a policy), driver `experiments/selfplay_luck.py`, queue script `experiments/selfplay_luck_job.ps1`, test `python/tests/test_selfplay.py`, method in `docs/study-results/selfplay-luck.md`. **Start network r3** (`runs/net_r3/best.pt`, copied read-only from the standalone checkout, orchestrator 2026-11-26): `expert` is ISMCTS-10,000 with no network inside; r3 is the best network and has the prior head a policy method needs. PPO on r3's prior; duplicate baseline (each deal 4 rotations x 2 copies, leave-one-out mean of the same hand against the same lineup); oracle critic (full features) logged beside it, and the smoke run picks duplicate / critic / mix by residual variance; constant pull `KL(start || policy)`, smoke picks 0.02 / 0.1 / 0.5 by Dou Dizhu's rule; half the deals learner/frozen/learner/frozen with the start or one of the last 4 hourly snapshots. Tiny CPU dry run of smoke -> train -> eval -> stop rule -> table passed.
  - Queue (2026-11-26, all from the big2-workers worktree; do not rebuild its `_core` while one runs): smoke 343 (gpu) -> `runs/selfplay_luck/choice.json`; train to hour 4/8/12/16/20/24 = 344, 346, 348, 350, 352, 354 (gpu); eval hour 4/8/12/16/20/24 = 345, 347, 349, 351, 353, 355 (cpu; hour 0 is measured with hour 4). Eval 347 applies the stop rule to `runs/selfplay_luck/stop.json`; after a stop, the later train jobs exit at once and the evals find no network. Check: `jobq.ps1 status`, `runs/selfplay_luck/progress.json`, `runs/selfplay_luck/table.md`.
  - Changed 2026-11-27 (Task 36b; Brian: "it probably should only be matched against expert for real benchmark purposes"): `expert` as the app runs it is the only benchmark. Evals 347/349/351/353/355 were cancelled before they ran (the queue then skipped 348-355); jobs 344-346 (hour 4 and 8 training, eval 345) ran as built. Requeued: eval hour 8 = 356 (cpu, 16 threads; r3 and hour 8 vs `expert`, 1,000 deals per lineup, then the stop rule: hour 8's gain over r3, both vs `expert`, paired by deal, whole 95 % range above 0), eval hour 4 = 357; train to hour 12/16/20/24 = 358, 360, 362, 364 (gpu; 358 waits on 356's stop rule); eval hour 12/16/20/24 = 359, 361, 363, 365 (cpu); final 366 (the last trained checkpoint and r3 at 2,000 deals). Check: `jobq.ps1 status`, `runs/selfplay_luck/table_expert.md`, `runs/selfplay_luck/stop.json`.
  - Then (a later run, once 366 has ended): copy `choice.json` (smoke) and `table_expert.md` into `docs/study-results/selfplay-luck.md`, write the inbox question (keep the new network for `expert` / keep the old one; compare both against `expert`), tick. Never start a second long run without Brian's word.
  - Done 2026-11-27 (slot 1): smoke choice (pull 0.02, mix baseline), the vs-`expert` table for hours 0-24 with KL per checkpoint, the head-to-head table (Task 36c's jobs 367-370, 401) and a verdict in `docs/study-results/selfplay-luck.md`. Hour 24 vs `expert` +3.62 / +3.25 (1+3 / ABAB), +3.39 [+2.96, +3.84] over r3; hours 8-24 level. The keep-or-not question was answered before it was asked (Brian: "agree, use hour 24 as the expert", decision 0007); recorded under Answered in `docs/inbox.md`. No second long run started.

- [x] **Task 36b: the self-play checkpoints against the app's `expert`** (opus) `[parallel-ok]` (checkpoint)
  - Why: Brian, 2026-11-27, on Task 36's hour-4 figures (measured only against the start network r3 and ISMCTS-1000): "big2 I still don't understand which bot you've matched the new luck removal self-play against. Out best network? I thought that's the one with search?" and "what's the point of matching against these much weaker opponents? it needs to beat our strongest?".
  - What: match each Task 36 checkpoint against the app's `expert` exactly as the app runs it (ISMCTS-10,000, no network inside; say how you load it), on fixed deals, both lineups (1+3 and ABAB) as Task 36's eval, points a deal with 95 % range, and also the start network r3 against `expert` on the same deals as the baseline. Hour 4 now (its checkpoint exists); then add the same match to each later Task 36 eval (hour 8 onward) as extra cpu queue jobs after the existing eval job of that hour, or fold it into `experiments/selfplay_luck_job.ps1` without disturbing jobs already queued. Estimate the CPU-hours per match first (ISMCTS-10,000 is slow) and pick the deal count that gives a range of about +-0.5 a deal or better within about 3 CPU-h per checkpoint; say the range you got. Also measure the checkpoint WITH search if the code allows a network-guided ISMCTS at app speed; if not, say so in one line.
  - Done when: a table (start r3, h4, ... vs `expert`, both lineups, range) in `docs/study-results/selfplay-luck.md`; the queue holds the later-hour expert matches (ids in this task); Task 36's final inbox question compares against `expert`. Pushed. Do not change Task 36's training jobs, the stop rule or the shipped `expert`.
  - Notes: CPUs 4-19 only; do not rebuild `_core` in the big2-workers worktree while a Task 36 job runs; no sound; local only.
  - Scope widened 2026-11-27 (orchestrator, relaying Brian: "not just add expert, it probably should only be matched against expert"): `expert` replaces the r3 and ISMCTS-1000 evals and judges the hour-8 stop rule; check that `expert` is the strongest bot.
  - Built 2026-11-27 (slot 1): `experiments/selfplay_luck.py eval` now plays only `expert` = `ismcts:iterations=10000` (the app's settings, no wall-clock cap); `-Threads` and `-Final` in `selfplay_luck_job.ps1`. Measured cost: 25 / 16 CPU-s a deal (1+3 / ABAB), so ±0.5 in 3 CPU-h cannot be met; orchestrator's call: 1,000 deals per lineup (about 11 CPU-h, about ±0.66 per lineup, about ±0.3 on the gain over r3), the last checkpoint again at 2,000. Jobs: 356 (r3 and hour 8, stop rule, 16 threads), 357 (hour 4), then the Task 36 chain 358-366 above. The strongest-bot check and the with-search line are in `docs/study-results/selfplay-luck.md` (`expert` is the strongest measured; it ties ISMCTS-2,000; network PUCT costs 2× a move, not measured).
  - Then (a later run, once 357 has ended): copy `runs/selfplay_luck/table_expert.md` (r3, h4, h8) into `docs/study-results/selfplay-luck.md` and tick; the later hours arrive with Task 36.
  - Done 2026-11-27 (slot 1): table (r3, h4, h8) in `docs/study-results/selfplay-luck.md`. vs `expert`: r3 -1.93 / -1.99, hour 4 +3.21 / +2.59, hour 8 +3.47 / +3.05 (1+3 / ABAB, ranges about ±0.6-0.8); gain over r3 at hour 8 +3.29 [+2.87, +3.72], stop rule passed. Later hours: jobs 359, 361, 363, 365, 366 (Task 36 copies them).

- [x] **Task 36c: each self-play checkpoint against its older self** (sonnet) `[parallel-ok]`
  - Why: Brian, 2026-11-27, after hour 8 beat `expert` by +3.29: "perfect, keep training and observe the progress. It probably should match against older version of itself?".
  - What: now that the network is above `expert`, progress shows best head to head: each checkpoint (hour 12, 16, 20, 24) plays the previous 4-hour checkpoint and hour 8 (the first one above `expert`), networks only, no search, same fixed deals and both lineups (1+3, ABAB) as the expert matches, 1,000 deals (more if cheap: these need no ISMCTS). Also hour 8 vs hour 4 now. Queue them as cpu jobs after each training job, beside the expert matches (do not change jobs 357-366 or the training).
  - Done when: the queue holds the jobs (ids here); each result goes into the table in `docs/study-results/selfplay-luck.md` (new columns: vs previous, vs hour 8, with 95 % ranges) as the jobs end; the final inbox question uses both the expert and the head-to-head figures. Pushed.
  - Notes: CPUs 4-19 only; do not rebuild `_core` in the big2-workers worktree while a Task 36 job runs; no sound; local only.
  - Built 2026-11-27 (slot 1): `experiments/selfplay_luck.py h2h --hour N` (stage `h2h` in `selfplay_luck_job.ps1`): hour N against hour N-4, and for hours 16-24 also against hour 8; networks only (prior top move), 2,000 deals per lineup (first 1,000 are the expert matches' deals), seed 7, 95 % paired ranges; writes `runs/selfplay_luck/table_h2h.md`. Jobs (cpu): 367 = hour 8 vs hour 4 (runs now), 368 = hour 12 (after 358), 369 = hour 16 (after 360), 370 = hour 20 (after 362), 371 = hour 24 (after 364). Check: `jobq.ps1 status`, `runs/selfplay_luck/table_h2h.md`.
  - Then (a later run, as jobs end): copy `table_h2h.md` into `docs/study-results/selfplay-luck.md`; the final inbox question of Task 36 uses expert and head-to-head figures; tick.

- [x] **Task 36d: the same short self-play from r3 without luck removal** (sonnet) `[parallel-ok]` (checkpoint)
  - Why: Brian asked whether self-play works now "mainly due to luck removal?"; the orchestrator offered a check of the same 10-minute smoke run with luck removal off. Brian, 2026-11-27: "yes, run it, from r3 without luck removal to see if it gains the same or more".
  - What: repeat Task 36's chosen smoke setting (`runs/selfplay_luck/choice.json`: pull 0.02, 10 minutes, same seeds, same frozen-opponent mix, same network r3) with the luck removal switched off: no duplicate rotations and no leave-one-out baseline, and no oracle critic (plain PPO advantage from the game score, the way the earlier PPO runs did it; say exactly what was turned off). If cheap, also a second arm with the oracle critic but no duplicate, to split the two. Measure each end network exactly like the smoke run (vs r3, 2,000 duplicate deals per lineup, paired, 95 % ranges) and against `expert` with the 1,000 deals of Task 36b, beside the luck-removed 10-minute network measured the same way.
  - Done when: a table (arm, games played, KL at end, vs r3 1+3/ABAB, vs expert 1+3/ABAB, ranges) and a two-line verdict (does luck removal account for the gain, part of it, or none) in `docs/study-results/selfplay-luck.md` under "Task 36d"; pushed; result reported in the end message. Queue the GPU part as short jobs between Task 36's training jobs or on the cpu lane; never stop or reorder jobs 357-371.
  - Notes: CPUs 4-19 only; do not rebuild `_core` in the big2-workers worktree while a Task 36 job runs; no sound; local only.
  - Built 2026-11-27 (slot 1): `SelfPlayConfig.duplicate=False` (no rotations or copies: the same 2,048 games per iteration, each its own fresh deal; baseline = batch-mean return, mixed with the oracle critic by `oracle_weight`). Arms from r3, pull 0.02, seed 0, 10 minutes: `plain` (no duplicate, no critic: plain advantage = score minus batch mean, divided by its sd) and `oracle` (no duplicate, critic only). The luck-removed arm `dup` is Task 36's own smoke network (`runs/selfplay_luck_smoke/pull_0.02`: duplicate baseline, oracle_weight 0). Jobs: 372 (gpu, `nodup-train`, after 358; the orchestrator had job 360 also wait on 372, so both arms run right after hour-12 training and delay hour 16 by about 25 minutes), 373 (cpu, `nodup-eval`: each arm vs r3 at 2,000 deals and vs `expert` at 1,000 deals, both lineups; about 3 x 11 CPU-h). Check: `jobq.ps1 status`, `runs/selfplay_luck_nodup/table.md`.
  - Done 2026-11-27 (slot 1): table and verdict in `docs/study-results/selfplay-luck.md`; jobs 372 and 373 finished.

- [x] **Task 62: regrade the 36 review puzzles with the hour-36 network, PUCT-2000 and history search** (opus) `[parallel-ok]` (beside earlier phases) (checkpoint) needs: Task 61
  - Why: Brian, 2026-11-30, after hour 36 beat hour 24 (+0.57 [+0.03, +1.08] head to head; vs `expert` +4.02 / +3.90 against hour 24's +3.62 / +3.24): "maybe redo big2 puzzle with the 36 hr with puct2000 with history search", then, asked now or wait for hour 72: "Now with hour 36". This brings the resampling grader forward for the puzzles only (his Task 61 answer was "will use resampling eventually but wait for big2 training").
  - What: regrade the 36 review puzzles (the set behind `runs/p6_mistakes/review36-regraded.json`, 2026-11-28, which used the hour-24 network, PUCT-2000 and the belief network) with: the network `runs/selfplay_luck/hour_36.pt` (exported the way the hour-24 `.pknn` was), PUCT-2000 (c_puct 2.5, as decision 0010), `belief="history"` with Task 60's carried weights and Task 61's resampling from 13 hidden cards up (listing at 12 or fewer, exact endgame at 12 or fewer hidden cards as now). Same seeds; several seeds where the old run used them. Output `runs/p6_mistakes/review36-h36-history.json` in the same format as review36-regraded.json, plus a comparison table: per puzzle old best / new best, old and new EV loss of the player's move, changed grade, puzzles that stop being puzzles or become puzzles; B3-02 called out. Run as queue jobs (cpu lane, 8 threads), not in the worker process.
  - Done when: the new file and the table are in `docs/study-results/` (a new section in the puzzle/grading results doc), the inbox has one question for Brian: use these grades on the dev site (default yes), with the count of changed answers; the hk-games hand-over text (which file to copy, which commit) is written in the plan entry. No change to the app or the dev site in this task.
  - Notes: CPU only; hour 36 is mid-training (Task 59 keeps the GPU) and later hours may supersede it; do not touch queue jobs 470-503.
  - Done 2026-11-30 (slot 1): cpu job 504 (52 s wall, 8 threads), `experiments/review36_h36.py` + `_job.ps1`; hour 36 exported to `runs/p6_net/selfplay-h36.pknn` (gitignored). B3-02: Q♥ now best, J♣ 0.96, pass 6.96 (6 seeds within 0.02; agrees with Task 53's exact). Best changes in 4 of 36 (B1-06, B3-02, B3-06, B4-07); stop being puzzles 4 (B1-09, B2-04, B3-02, B4-07), become 1 (B3-07); 39 of 194 grade words change vs the hour-24 regrade. `docs/study-results/mistakes.md` §1.2; inbox question (dev site, default yes).
  - Hand-over to hk-games (for the orchestrator, once Brian says yes): copy `docs/study-results/review36-h36-history.json` from big2 commit e64a6f2 (on origin/main; same file at `runs/p6_mistakes/review36-h36-history.json` in the big2-workers worktree) and merge it with `app/scripts/puzzle-review-regrade.mjs` (Task E1c) in place of `review36-regraded.json`. Same shape (`options[]` with `new_loss`, `new_loss_se`, `new_word`, `new_ev`; `new_best`, `best_changed`, `bot_new_loss`); in this file `old_*` are the hour-24 regrade's figures (what dev mode shows now) and `review_*` the 2026-11-27 page's, so the 舊 (old) column should take `old_*`. New fields: `cards_left`, `seeds`, `resample`, B3-02 `seed_losses`. 4 puzzles stop being puzzles (B1-09, B2-04, B3-02, B4-07) and B3-07 becomes one: whether dev mode hides or adds them is hk-games' call.
- [x] **Task 63: re-mine the mistakes with the hour-36 network and the history-search grader** (opus) `[parallel-ok]` (beside earlier phases) needs: Task 62
  - Why: Brian, 2026-11-30: "I thought we're supposed to get a new problem set for big2 with the new solvers and everything", then "yes" to starting the new puzzle set now with hour 36 and the history-search grader. Task 62 showed the grader fixes B3-02 (Q♥ best, matching Task 53's exact answer).
  - What: relabel the decisions of Task 42's 7 bands x 300 deals (`runs/p6_mistakes/decisions-<band>.jsonl`, same deals, same played moves) with Task 62's grader: priors/search/history rule from `runs/p6_net/selfplay-h36.pknn`, PUCT-2000 per option with the root fixed (c_puct 2.5), `belief="history"` with carried weights (Task 60) and resampling from 13 hidden cards up (Task 61), exact endgame at 12 or fewer hidden cards. Write `runs/p6_mistakes/decisions-<band>-h36.jsonl` in Task 42's format (old labels kept as `old_*`). Then, if the cost allows (state it), rebuild Task 50's trees with the same grader (`runs/p6_branches/full/trees-h36.jsonl`), else say Task 44's deal part uses the old trees. Run as queue jobs (cpu lane, 8 threads, after the Task 59 checks; never touch jobs 470-503), resumable by band.
  - Done when: every band file validates (`validate42`), per-band table (mean loss, forced share, how many grade words changed vs Task 42, how many best moves changed) in `docs/study-results/mistakes.md` §4; tests pass; queue ids here; Task 44 can start from these files.
  - Notes: estimate first from Task 62's speed (52 s for 36 positions on 8 threads) and Task 42 (~45 % forced); report the thread-hours in the hand-back. No GPU (Task 59 holds it). No paid API spend.
  - Run 1 (slot 1, 2026-11-30): `experiments/remine_h36.py` (+ `_job.ps1`, `python/tests/test_remine_h36.py`); pilot 4 deals: 44 s a deal (`net`), 119 s (`net-t4.34`), so ~35-70 thread-h. Brian: "evaluation can run anytime, puzzle go first" (decision 0014): one cpu job 505 for all 7 bands then the report (check: `jobq.ps1 log 505`; output `runs/p6_mistakes/report-h36.md`, `table-h36.json`). Next run: copy the table into `docs/study-results/mistakes.md` as §5 (§4 is Task 50's), state the thread-hours, tick. Trees: Brian chose the rebuild, see Task 63b.
  - Done 2026-11-30 (slot 1, run 2): job 505 exit 0 (18:25-22:38, 33.2 thread-h, 1.53 s a graded decision). All 7 band files validate (0 invalid of 96,204 lines); best move changed on 17,534 of 52,840 graded (33.2 %), grade word on 18,338 (34.7 %); mean loss up 24-31 % in every band, band order as Task 42. Table in `docs/study-results/mistakes.md` §5 (§4 is Task 50's). Queue ids: 505 (bands + report). Task 44 can read `decisions-<band>-h36.jsonl` now; its deal part waits on Task 63b (job 507).
- [x] **Task 63b: rebuild Task 50's branch trees with the hour-36 history-search grader** (opus) `[parallel-ok]` (beside earlier phases) needs: Task 62
  - FIXED 2026-11-30 (orchestrator asked; slot 1 run 2): job 506 failed at 19:22 after 90/2,046 trees (~11 s a tree, so the full run is ~7 h wall, not 20): `branch_regrade_h36.py` line 282 `took = {id(t) for t, _ in ready}` raises "ValueError: too many values to unpack (expected 2)" (`jobq.ps1 log 506`). Fix it with a test that covers that path, check the run resumes from the trees already done, re-queue (same rules: core63b build, puzzle jobs ahead of the Task 59 checks), write the new job id here.
  - Why: asked whether to rebuild the trees or let Task 44 use the old ones, Brian, 2026-11-30: "of course needs regrading with new solver and new EV estimation, otherwise what's the point? I don't understand, am I missing something trivial?"
  - What: regrade every node of Task 50's 2,046 trees (`runs/p6_branches/full/trees.jsonl`, same deal-seats, same branch paths and stand-in moves) with Task 63's grader (hour 36, PUCT-2000 root fixed, `belief="history"` with carried weights, resampling from 13 hidden cards, exact at 12 or fewer). Off the main line the history differs, so compute the history weights along each branch path (code change in `experiments/branch_explore.py` / `python/big2/teach/grading/branches.py`; reuse `experiments/remine_h36.py`). Write `runs/p6_branches/full/trees-h36.jsonl` in Task 50's shape (old grades kept as `old_*`), passing `validate_tree`.
  - Done when: tests pass (a branch node's history weights differ from the main line's where the history differs); a pilot of a few deal-seats with its thread-hours; the queue job(s) for all 2,046 trees, queued so they do not hold up job 505 (Brian: "evaluation can run anytime, puzzle go first": puzzle jobs go ahead of the Task 59 checks); then every tree validates and a per-band table (nodes, best moves changed, grade words changed vs the old trees) in `docs/study-results/mistakes.md` §6.
  - Notes: estimate ~40-100 thread-h (Task 63's 44-119 s a deal). No GPU. Do not cancel or edit other jobs.
  - Orchestrator's call (2026-11-30): a branch node's weights come from a `HistoryWeights.copy()` of its parent's (new binding) instead of a replay from the deal's start; the checkout's `python/big2/_core.pyd` is never rebuilt (jobs 472-505 load it): the job runs on a separate build under `runs/p6_branches/core63b/site` (`BIG2_SITE`). Then, at ~155 thread-h: one resumable 8-thread cpu job now ("puzzle go first").
  - Run 1 (slot 1, 2026-11-30): `experiments/branch_regrade_h36.py` (+ `_job.ps1`, `python/tests/test_branch_regrade_h36.py`; `HistoryWeights.copy` in `crates/big2/src/history.rs`, `crates/pybind/src/lib.rs`). Main-line nodes take Task 63's labels (job 505's `decisions-<band>-h36.jsonl`, re-read per chunk; 16,781 of 73,231 graded nodes); ~56,400 branch nodes graded here, weights along each node's own path. Pilot, 4 trees (expert, net-t4.34, net, medium; 139 graded nodes): copy-from-parent vs full replay identical on every node (same best, every EV equal, max |dEV| 0.0000); 9.6-11.6 s a node beside job 505 (full replay 10.8-17.9 s), so ~155 thread-h (~20 h wall). Cpu job 506 (check: `jobq.ps1 log 506`; output `runs/p6_branches/full/trees-h36.jsonl`, `report-h36.md`, `report-h36.json`). Next run: check every tree validates (report's `invalid` column 0), copy the per-band table into `docs/study-results/mistakes.md` §6, state the thread-hours, tick.
  - Run 2 (slot 1, 2026-11-30): the chunk loop's tuple unpack fixed (`still_to_do`, `next_chunk`, `remaining` split out; test `test_chunks_cover_every_tree_once_and_resume`); a rerun resumes: 96 of 2,046 trees already in `trees-h36.jsonl` (all valid), 1,950 left. Re-queued as cpu job 507 (started 19:25 beside job 505, ahead of the Task 59 checks; check: `jobq.ps1 log 507`), ~11 s a tree, so ~6 h wall. Next run: as run 1's "Next run".
  - Done 2026-12-01 (slot 1, run 3): job 507 exit 0 (19:25-00:27, 1,950 trees resumed after job 506's 96). All 2,046 trees validate (0 invalid, checked again after the job); 126,563 nodes, 73,231 graded (16,781 main line from Task 63); best move changed on 22,452 (30.7 %), grade word on 42.7 % of options compared. 56,450 new branch grades, 40.9 thread-h (2.61 s a node; the 155 estimate came from a pilot beside job 505). Table in `docs/study-results/mistakes.md` §6. Queue ids: 506 (crashed, fixed), 507. Task 44's deal part can read `runs/p6_branches/full/trees-h36.jsonl` now.
- [x] **Task 66: regrade every Big 2 puzzle and drill under the 2026-12-01 rules** (opus) `[parallel-ok]` (beside earlier phases)
  - Why: Brian, 2026-12-01: "I assume all puzzles need re-scoring after the rule change" (頂大 optional, 包 winner-takes-all from the 上家, A-2-3-4-5 top; Task 65, decision 0015). Brian also: "no, pairs trips 5-combo are all fine because there is no risk for the last card player to play cards, so no need to be responsible" (liability stays `duty`, not `duty_and_lead`).
  - What: once the 包-trained network reaches hour 72 (gpu job 559), re-solve and regrade every puzzle set under the new defaults with it: the review 36, the Task 63/63b trees, Task 44's deal and spot puzzles, and the hk-games pool (incl. drills big2-0001/0002 marked it.fails in hk-games E17). Drop or re-mine puzzles whose best move or band no longer holds; same file shapes as Task 44, with the deal-start fix noted after hk-games E16 (true deal starts, EVs in the file). Queue the CPU work as jobs.
  - Done when: counts kept/changed/dropped per set in `docs/study-results/mistakes.md`; new files for hk-games; the orchestrator has the hand-over.
  - Orchestrator's call (2026-12-03, option a): regrade what ships (the 2,380 deal puzzles of `big2-deals-v1.json.gz` with their trees, the 4,199 spot puzzles of `big2-puzzles-v2.json`, the review 36, hk-games' 10 hand drills), not all 96k decisions and 2,907 trees; keep / re-answer / drop each; refill a band from Task 44's unshipped qualifying seats only if it falls under 150 (`trees --spares <band>`). The report lists the old 頂大 spots that were forced and now have options (pass / lower single), which have no tree children for the new options.
  - Run 1 (slot 1, 2026-12-03): hour 72 exported to `runs/p6_net/selfplay-bao2-h72.pknn` (gitignored). `experiments/regrade_bao.py` (+ `_job.ps1`, `python/tests/test_regrade_bao.py`): Task 62/63's grader with hour 72 (PUCT-2000, history belief carried and resampled, exact at 12 or fewer) under the engine defaults (build `runs/p6_bao/site2`); every node with 2+ legal moves under the new rules is graded, main line included (`was_forced` marks old forced spots); puzzles whose actions are illegal under the new rules drop. Spot puzzles get the E16 deal-start fix (`start` = true deal start, `history` every action before) and every option an `ev`; deal-puzzle options carry `ev` too. Pilot: review 36 all replay legally; drills big2-0001/0002 now best Kd / As (pass loses 1.8 / 2.2), big2-0003 Ac (was Tc), big2-0004 3d 3s (was Kd Ks); 4 trees ~330 s each under load (~6.5-13 s a node), 4 spot puzzles ~30 s each. Estimate ~100 thread-h in all. Queue (cpu, 8 threads, resumable): 636 `big2-66-small` (review 36, pool 1,107, hand drills), 637 `big2-66-spot` (3,092), 638 `big2-66-trees` (2,380). Check: `jobq.ps1 status`, `jobq.ps1 log 638`; outputs in `runs/p6_bao72/`.
  - Next run (once 636-638 have ended, exit 0): `python experiments/regrade_bao.py build` then `report` (PYTHONPATH=python, BIG2_SITE=runs/p6_bao/site2); if a band of deal puzzles is under 150, queue `-Stage trees -Spares <band>` and build again. Write the counts (per set and per band, the opened duty spots, the hand-drill table, review 36 from `runs/p6_bao72/review36-bao72.md`) as a new section of `docs/study-results/mistakes.md`; commit `drills/big2-deals-v2.json.gz` and `drills/big2-puzzles-v3.json` (check sizes); hand-over text for hk-games (E5/E14 files, E17 drills 0001/0002 from `runs/p6_bao72/hand-drills.json`, review 36), tick.
  - DONE (slot 1, 2026-12-03): jobs 636-638 exit 0; `build` + `report` run; mistakes.md §8. Deal puzzles 2,380 -> 1,823 (keep 253, re-answer 1,570, drop 557; per decision 73 % keep their best; every band over 150, no refill); spot 4,199 -> 3,259 (keep 3,237, re-answer 22, drop 940); hand drills: 0001 Kd, 0002 As, 0003 Ac, 0004 3d 3s, 0007 7s, 0008 2d (gap 0.08, within noise) re-answered, 0005/0006/0009/0010 kept; 711 opened 頂大 nodes (160 on a main line) without tree children for the new options. Files `drills/big2-deals-v2.json.gz` (10.8 MB), `drills/big2-puzzles-v3.json` (6.6 MB); hand-drill answers `runs/p6_bao72/hand-drills.json`.

- [x] **Task 66b: make Task 66's deal puzzles (`drills/big2-deals-v2.json.gz`) replay in the hk-games server** (sonnet) `[parallel-ok]` needs: Task 66
  - Why: Brian, 2026-12-01: "I assume all puzzles need re-scoring after the rule change"; Task 66 regraded them, and hk-games Task E23 ships them. hk-games slot 1 (2026-12-03) found every one of the 1,823 v2 rows fails the server replay ("seat 2 is to act, not 1" at main_line 0) with big2 pinned at 18304c9 and the wasm and python engine rebuilt; the same seed gives the same first mover in only about 25 % of rows (any variants). v1 and v2 share ids, seeds and main_lines; spot v3 and the hand drills import fine. So the lab deals a different hand from a seed than the engine the app uses.
  - What: find where the regrade dealt the hands (lab python shuffle vs the engine's seeded deal) and fix the file, not the server: either rebuild v2 so every row's seed deals its hands through the engine's own seed path, or add the four start hands (and first mover) to each row in the shape hk-games' `import-deals` accepts. Check with hk-games' importer (read-only use of its script from the hk-games checkout; no edits there) that all rows replay.
  - Done when: a new `drills/big2-deals-v2.json.gz` (or v2.1) on main, all 1,823 rows replay in the engine at big2 main, the cause in one line in `docs/study-results/mistakes.md` §8; hand-over to the orchestrator for hk-games E23. Done 2026-12-03: cause = lab SmallRng vs engine ChaCha8Rng deal; v2 rows now carry `position.initial_hands`, 1,823 of 1,823 replay via the engine `restore` (`experiments/deals_initial_hands.py verify`). hk-games `replay_problem` must restore from `initial_hands` (new_game(seed) still deals other hands) -- hk-games E23.

- [x] **Task 67: a straights variant for the old order (2-3-4-5-6 on top), for replaying old deals** (sonnet) `[parallel-ok]` (beside earlier phases)
  - Why: Brian, 2026-12-01: "yes of course, go ahead with big2" (old saved deals replay under the rules they were played with; hk-games E20). Task 65 made A-2-3-4-5 the top straight; `Straights` has only `with_low_twos` (now A-2-3-4-5 top) and `no_twos`, so deals saved before the change cannot replay with the order they were scored under.
  - What: add a `Straights` value for the old order (2-3-4-5-6 highest, then A-2-3-4-5, then T-J-Q-K-A), named e.g. `with_low_twos_old`, not the default and not first in `VARIANTS` (the app takes the first value as its default). Engine, oracle, app-api meta, tests, `docs/rules/big2.md` variant table.
  - Done when: tests pass (both orders compared on the same pair of straights); the commit id is in this note for hk-games E20b. Done 2026-12-01: commit df5bd11 (`Straights::WithLowTwosOld`, name `with_low_twos_old`; cargo test + differential 128 pass).

- [x] **Task 68: a chess-style rating scale (random 0, best bot 3000, bell curve near 1500), the template for all four games** (opus) `[parallel-ok]` (beside earlier phases) (checkpoint)
  - CHANGE 4 (orchestrator 2026-12-02): Brian, 2026-12-02: "should subtract as much luck as possible. It's fine for weaker tables to be noisier". The luck weight is 1 at every table (the whole reference-bot luck term), not big2 §7's min(1, 0.25 + R/4000). Also Brian, 2026-12-02: "I insist that players should sit near 1500, or at least below 2000". (how the scale gives is still open with Brian; big2 Task 68's refit follows).
  - CHANGE 3 (orchestrator 2026-12-01, replaces CHANGE 2's "no luck adjustment"): Brian, 2026-12-01 (after "that flat elo is fine"): "you can't win 10 out of 11 with these cards game unlike chess, so still need adjustment". Card luck keeps raw win rates near 50 %, so a chess-style scale on raw wins squeezes everyone together. Use a luck-adjusted result for win/loss: a seat's result minus its luck (the deal's expected score for that seat from the reference bot), turned into a win chance; the same adjustment drives the ladder and players' Elo gain/loss in the app (hk-games E22). Calibrate the shared config so a 400-point gap means the stronger side wins about 10 of 11 adjusted results, random = 0, best bot near 3000, one config for all four games. Report how much the adjustment lowers variance per game (Dou Dizhu Task 38b found the PerfectDou luck term lowered it on PerfectDou-family tables but raised it 21 % on mixed tables): if it raises variance anywhere, propose a fix (e.g. luck from a mix of reference bots) and ask Brian.
  - CHANGE 2 (orchestrator 2026-12-01): Brian, 2026-12-01: "elo gain / loss I mean", "or do you think it's not necessary?", then "that flat elo is fine". His "adjusted win rate" was about players' Elo gain/loss, and plain (flat) Elo is fine. So no luck adjustment is required: the bot ladder's win = finishing a session ahead on duplicate deals (duplicate seating already cancels luck); use a luck term only if it lowers variance, and say so. Everything else in CHANGE above stands (one shared config, random 0, chess 400-point odds, best bot lands near 3000).
  - CHANGE (orchestrator 2026-12-01): Brian, 2026-12-01 (later): "also all 4 games should use the same config, meaning the best bot probably at slightly different elos" and "I suppose the elo should use some form of adjusted win rate". So: ONE config for all four games, not a per-game anchor. Random = 0 in every game; the scale factor is the chess one (400 points = 10:1 odds) on the same win definition in every game; the best bot is NOT pinned to 3000 and lands where its results put it in each game (expected near 3000, slightly different per game). A "win" uses a luck-adjusted win rate: the session result after subtracting each seat's luck (expected score of the deal for that seat), on duplicate deals. Propose the one shared session length/config so the best bots land near 3000 and players spread like a bell near 1500; write the config once (grading-template.md) so the other three games copy it unchanged.
  - Why: Brian, 2026-12-01: "lol easy is 2000? in chess that is excellent level already", "I'd like it to match the chess one, so it becomes intuitive to people", "it should be like bell curve, peaked at around 1500. random is 0 and best bot is 3000". Today's §5 rating is linear in points a deal, so easy sits at 1989 and medium 2305, which reads like a chess expert. Chess and Go ratings mean a win chance (200 apart = about 76 %, 400 apart = about 91 %).
  - What: define the rating as chess Elo on a win chance. A "win" = finishing a short session ahead in points (propose the session length, e.g. 10 deals, and show how the ladder changes with it). Fit a logistic (Bradley-Terry) Elo over the ladder bots on duplicate deals with luck removed, chaining through intermediate probes (e.g. softmax temperatures, random-share mixes) so no pair is near 100 % and the fit stays stable. Anchor random = 0 and the best bot = 3000; report how many rating points then mean 76 % and 91 %, and if they are far from 200/400 say so. Brian wants players to spread like a bell curve peaked near 1500: report where easy, medium and hard land, and where the app's rated players (hk-games rated deals) would fall, as a histogram if there is data; if the result is far from a bell near 1500, say what would move it (session length, anchor choice) and ask Brian. Keep the current points-a-deal rating as a secondary column.
  - Done when: `docs/study-results/grading-template.md` gets a new section with the method, tests for the fit and the mapping, the Big 2 ladder table on the new scale (with 95 % ranges), a graph of the ladder on a 0-3000 axis, and an inbox question to Brian with the table (checkpoint). Dou Dizhu, 13 cards and mahjong copy this method (their plans carry a note).

- [x] **Task 68b: refit the chess-style scale: whole luck term, best bot 3000, players near 1500, random free** (opus) `[parallel-ok]` (checkpoint) needs: Task 68
  - CHANGE (orchestrator 2026-12-02, replaces "pinned at 3000" in What (2)): Brian, 2026-12-02: "don't pin the best bot at 3000 as I've already previously requested", "elo should be set above 0 (meaning your real elo can be negative but display can never drop below 0)", and "perhaps still need real data later on as it's not clear what people's performances are". So: do NOT pin the best bot. One shared config for all four games, including one anchor rule that is the same in every game and is not the best bot (e.g. random at a fixed value, which may be negative, about -1000 if easy should sit near 1500); choose the scale so Big 2's best bot lands near 3000 and other games' best bots land where their results put them. Ratings may be negative internally; the app displays max(0, rating). Say in the report that player placement is a guess until real players' ratings exist, and how to re-check it then.
  - Why: Brian, 2026-12-02: "should subtract as much luck as possible. It's fine for weaker tables to be noisier", "I insist that players should sit near 1500, or at least below 2000", "well maybe 0 elo shouldn't be random (so random probably negative. is it possible to get negative elo in chess for example?)", then "best bot stays 3000, so yea likely 400 points difference means weaker players win more often".
  - What: redo §7's fit from the same games with these changes, one config for all four games: (1) luck weight 1 at every table (drop min(1, 0.25 + R/4000)); (2) the best bot is pinned at 3000 in each game; random is no longer 0 and may be negative; (3) one shared scale (session length or points-per-odds factor) chosen so Big 2's `easy` lands well below 2000 and a medium-like player near 1500; report what 200 and 400 points then mean as a win chance per deal and per session (weaker than chess's 10:1 is accepted). Keep §7's tests passing or update them; keep the old §7 table as a secondary column. Note the games are under the old rules, as §7 says.
  - Done when: grading-template.md §7 updated (method, the new config, the ladder table with 95 % ranges, the graph), tests pass, and an inbox line to Brian with the new ladder (checkpoint). Then message the orchestrator so the notes on Dou Dizhu 39, 13 cards 7.5, mahjong 40 and hk-games E22 get the new config.
  - DONE (slot 1, 2026-12-02): Brian picked (b), "Just pick b for now": random -750, 265-deal sessions, whole luck term, display max(0, R). Big 2 (old rules): easy 1489, medium 1882, hard 2050, old expert 2440, network 2888, PUCT-2000 2995; (a) random -2000 / 470 deals kept as the alternative. §7, decision 0016, inbox checkpoint. Shared settings: `chess.RANDOM_RATING`, `chess.SESSION_DEALS`, `chess.LUCK_WEIGHT`.

- [ ] **Task 69: keep training past hour 72 while the GPU is free** (sonnet) `[parallel-ok]` (waiting: jobs 594-602, 708, 710, 711, 750-755) <!-- task id=69 wait=job:594 parallel=1 -->
  - Orchestrator 2026-12-04: R13b re-added queued jobs on snapshots: 712->750, 713->751, 714->752, 715->753, 716->754, 729->755.
  - Why: Brian, 2026-12-02: "should keep both big2 and mahjong training while GPU is idle".
  - What: queue the 包 run (`runs/selfplay_bao2`, same script and rules as jobs 547-561) on from hour 72 in 4-hour gpu steps to hour 96 (6 steps), each step after the previous one (the first after job 559), each with its h2h (vs N-4 and vs hour 40) and vs-expert eval jobs like 560/561. Queue only; the dispatcher's lane priority decides the order against mahjong's chain. Append each step's numbers to the run's table as they land; when hour 96 lands, ask Brian (inbox) whether to queue more, with the curve.
  - Done when: jobs queued (ids written here), a dry check that the first step resumes from hour 72's checkpoint.
  - Queued 2026-12-02 (slot 2): train 594 (to h76, after 559), 597 (h80), 600 (h84), 603 (h88), 606 (h92), 609 (h96), each after the previous train; h2h (vs 72,40, ABAB, 2000 deals) 595/598/601/604/607/610; eval 596/599/602/605/608/611. Check: `jobq.ps1 status`. Resume check (read from code): `train_stage` resumes `runs/selfplay_bao2` to `until_minutes = hours*60`, so job 594 continues from job 559's latest.pt; the old `MAX_HOURS = 72` cap in `experiments/selfplay_luck.py` is now 96. The jobs run from the big2-workers checkout's copy, which must be pulled to main before job 594 starts. Still to do when the jobs land: append each step's numbers to the run's table; at hour 96 ask Brian (inbox) whether to queue more, with the curve.
  - Orchestrator 2026-12-03: train 603 (h88) died at launch (queue file-lock bug, fixed .claude c60d1b7) and 604-611 were skipped; re-queued as train 708 (h88, after 600), 711 (h92), 714 (h96); h2h 709/712/715; eval 710/713/716. h2h88 job 709 died when the PC ran out of memory at 20:56; re-queued as job 729 after 710.

## Self-review

- Every acceptance criterion A1–A24 maps to a task (table above). Every task has a "Done when"
  with a command and an expected result.
- Shared files: `crates/big2/src/lib.rs` (Tasks 4, 5, 7, 13: add `pub mod` lines; run these
  helpers in sequence or in separate worktrees and merge), `python/big2/agents/__init__.py`
  (Tasks 5, 8, 14: spec parsing; same rule), `crates/pybind/src/lib.rs` (Tasks 4, 5, 7, 14, 18,
  20), `experiments/build_phase*.py` (one file per phase; tasks in the same phase add
  subcommands: sequence them or use worktrees), `docs/study-results/build-phase*.md` (same).
  `[parallel-ok]` marks tasks that do not touch those files at the same time as another marked
  task in the same phase.
- Shared resources: the GPU (one job at a time; check `nvidia-smi`), the CPU (two `stock_advisor`
  jobs run now; use 14 workers), the `big2` conda env (never `pip install -e .` while a job
  runs), `runs/` directories named per job. No ports, no databases.
- Nothing edits `crates/app-api/`, `web/`, `models/big2-distilled-duty.pt` or
  `web/package-lock.json`.

## Open questions for Brian (defaults apply; nothing blocks on them)

1. **Charlesworth's checkpoint (B2, Task 21).** His repo has no licence file. May we run his
   released weights locally as a benchmark opponent, never shipping or linking them? *Default:
   yes, local measurement only, recorded in `bot-stream\docs\decisions.md`.*
2. **Shared crates now or later (B9, proposal §8).** Create `hk-bot-core` now and build
   `shedding-core`, `eval-harness`, `teach-core` there, or build them as modules inside big2's
   crates with the boundaries named and extract them when Dou Dizhu needs them? *Default: inside
   big2 now (`plan.rs`, `harness.py`, `crates/teach`); extract when Dou Dizhu's engine lands.*
3. **Grade thresholds (Task 27).** The app's current lines are 1 / 3 / 9 points (⅓, 1, 3 cards).
   The proposal's are 0.5 / 1.5 / 4 points, then σ-scaled once σ is measured (≈ 0.5 / 2 / 5 at
   σ = 20). Which ships? *Default: the σ-scaled lines with the "unclear" grade, once Task 6
   measures σ; the app keeps its lines until the app stream switches.*
4. **Audits (B11).** Tasks 26 and 28 produce `hints-50.json` and `drills-50.json` for you to rate
   "right / irrelevant / wrong". When do you want them: after each phase, or once at the end?
   *Default: produced per phase, rated whenever you have time; not blocking.*
5. **Blind level ranking (Task 29).** The proposal's phase 4 asks a strong player to play ten
   deals per level and rank the levels blind. Will you do it, or do the measured gaps stand in?
   *Default: the measured gaps stand in; the blind test is optional.*
6. **Four-card plays as an engine flag (Task 21).** The B2 benchmark needs Charlesworth's rule.
   Keep it as a hidden `RuleSet` field (default off, not listed in `meta()`), or keep it out of
   the engine and play him under our rules only? *Default: hidden flag, off, benchmark only.*
7. **Three 10-hour probes (Task 22, 30 GPU-hours).** Run all three (ISMCTS-1000, DMC-10h, the
   final network), or only the final network plus one reference? *Default: all three, one at a
   time, each announced; it is what makes "hard to exploit" a comparison.*
8. **Loss weights in the v2 network (Task 12).** Distribution, all-seat and prior heads at
   1 : 1 : 1, or weight the actor's distribution higher? *Default: 1 : 1 : 1; Task 15's matches
   decide if a retune is needed.*

## Phase 6 - The expert solver's budget, an Elo ladder, graded mistakes and puzzles (the template for the other three games) (sonnet unless marked)

Brian, 2026-11-27 (all of it, the Why of every task below quotes the line it serves): "few things to do
for big2 [...] this will serve as a template for the other 3 games as well".

Facts this phase builds on (checked 2026-11-27):
- The self-play network (Task 36, `runs/selfplay_luck/hour_NN.pt` in this worktree, about 0.85 M
  parameters, r3's architecture with prior and cards-left heads) beats the app's `expert`
  (ISMCTS-10,000, no network, `crates/app-api/src/solver.rs`) by about +3.3 points a deal with no
  search (`docs/study-results/selfplay-luck.md`). Training ends with job 364 (hour 24, about 19:20
  on 2026-11-27); evals 365, 366, 371 follow. "The network" below is `hour_24.pt` unless Task 36's
  inbox answer picks another checkpoint; swapping it later is a file change, not a re-plan.
- Brian's playground test on 2026-11-27: the network's top move can be wrong where play-outs with
  the network find a better one (a 3-to-2 straight against a flush). So "expert solver" means
  network + search, and the study compares search settings on top of the network.
- App budgets: a bot move about 500 ms on a phone, a background `grade` 600 ms
  (hk-games `docs/architecture.md` 2a). Grade lines today: great 0.2, good 0.69, inaccuracy 2.75,
  mistake 6.86 points (hk-games D102; 0.025σ / 0.1σ / 0.25σ, σ 27.45). App levels today:
  random, easy (StructuredGreedy ε), medium (Q-net at a temperature), hard (ISMCTS-500),
  expert (ISMCTS-10,000) (`crates/app-api/src/api.rs`, `solver.rs`); hidden ratings 600 / 900 /
  1200 / 1500 / 1800 (hk-games `shared/ratings.json`, guesses, D63).
- The app's Elo is per deal, pairwise by final score against every other seat
  (hk-games `server/hkgames/elo.py` `pairwise_results`). The ladder fit uses the same rule, so a
  bot's Elo means what a player's Elo means.

Rules for this phase:
- Every task carries `(beside earlier phases)` (the project has `phaseOrder`); Task 17b's wait does not hold them.
- Match format as the plan's acceptance section: duplicate deals, seats rotated, last-card duty on,
  tiered scoring, no four-card plays (B22); paired differences with 95 % bootstrap ranges over deals.
- CPU work goes through the queue, cpu lane: `powershell -NoProfile -File
  C:\Users\brian\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Script <job.ps1> -ScriptArgs "..."`;
  timing runs in the `quiet` lane. Job scripts read `$env:HKQ_THREADS`, save progress at least
  every 30 minutes, resume when added again. CPUs 4-19 only; no sound; local only.
- Do not rebuild `_core` in this worktree while a Task 36 job (364-371) runs; build in your own
  worktree and point jobs at it, as Task 36 did.
- Shared files in this phase: `crates/search/src/lib.rs` (Task 38 only), `crates/app-api/` (Task 45
  only), `python/big2/teach/grading/` (created by Task 40; Tasks 42, 43, 44 add files beside it,
  never edit each other's), `docs/study-results/` (one file per task, named in the task).
- The game-agnostic part (Elo fit, loss distributions, line derivation, accuracy mapping, puzzle
  selection) lives in `python/big2/teach/grading/` and imports nothing from `big2`: it reads one
  file shape, `decisions.jsonl` (below), so the other three games only write that shape.

`decisions.jsonl` (one line per decision, written by Task 42, read by 43 and 44): `game`, `deal_id`,
`seat`, `band` (rung name), `rung_elo`, `position` (engine JSON), `legal_count`, `moves`
(`[{action, ev, se, prior}]`, every evaluated move, best first), `played`, `loss` (EV(best) -
EV(played), points), `loss_se`, `forced` (one legal move), `flat` (every evaluated move within the
noise band), `reference` (settings string), `seed`.

- [x] **Task 37: the self-play network in Rust** (sonnet) `[parallel-ok]` (beside earlier phases)
  - Why: Brian, 2026-11-27: "find out the optimal search depth that should be done for the expert solver" (the search runs in Rust and WebAssembly, so the network must too).
  - What: export `runs/selfplay_luck/hour_24.pt` with `big2 rl export` to `.pknn` v2 (prior and cards-left heads). If the self-play trainer's checkpoint keys differ from r3's, add the mapping in the exporter, not a copy of it.
  - Files: `python/big2/rl/export.py` (only if needed), `python/tests/test_export.py` (a case for a self-play checkpoint), `runs/p6_net/selfplay-h24.pknn` (gitignored), `docs/study-results/expert-search-budget.md` §0 (agreement and speed lines).
  - Done when: `python -m pytest python/tests/test_export.py -q` passes; on 1,000 positions from fixed seeds the Rust prior's top move equals PyTorch's on at least 99 % and the value outputs differ by at most 0.01 RMS; one forward pass timed native and in Node WebAssembly (median and 95th percentile ms) and written in §0.
  - Notes: ~0.5 CPU-h. The file is not shipped by this task.

- [x] **Task 38: search on top of the network (play-outs and PUCT), one settings struct** (opus) `[parallel-ok]` (beside earlier phases)
  - Why: Brian, 2026-11-27: "find out the optimal search depth that should be done for the expert solver. weigh the time taken to make decisions, as well as the diminishing return for increasing the depth".
  - What: in `crates/search`, a network play-out search: at the root take the top `k` legal moves by the network's prior (plus any forced-in move, e.g. the move being graded), sample `n` deals of the hidden hands consistent with what the seat knows (the existing determinizer, rules mask on), and for each deal play every candidate followed by `d` plies of every seat playing the network's top move; then score the position with the cards-left value head (`d = full` plays to the end and uses the real score). The same deals for every candidate (paired), so the result carries each candidate's mean, its standard error and the paired difference to the best. Settings struct `NetSearch { k, n, depth, value_mix, threads, seed, time_limit }`; `threads = 1` never touches rayon (plan rule). PUCT with this network (`puct.rs`, existing) stays as the second family, reachable with the same `.pknn`. Python binding through `big2._core` for matches; a CLI `big2 search --net <pknn> --k --n --depth` for one position.
  - Files: `crates/search/src/netsearch.rs` (new), `crates/search/src/lib.rs` (one `pub mod` line), `crates/pybind/src/lib.rs` (binding), `python/big2/agents/` (an agent spec `netsearch:k=..,n=..,depth=..`), tests beside them.
  - Done when: `cargo test -p big2-search netsearch` passes, including: with `k = 1` it plays the network's top move; with a fixed seed two runs give the same result; `threads = 1` gives the same result as before any rayon path; paired standard errors shrink about as `1/sqrt(n)` on a fixed position. If the orchestrator has put Brian's 2026-11-27 playground position (3-to-2 straight against a flush) in this task as position JSON, it is a test: the network's top move is the flush play and `k >= 2, n >= 64, depth = full` picks the move Brian's play-outs found. Otherwise say so in one line in the hand-back.
  - Notes: ~1 CPU-h of tests. No app change here. Orchestrator's call (2026-11-27): `value_mix` = weight of the value head at the depth cutoff, the rest the real score of playing on with the network (mirrors PUCT's `leaf_network_weight`), default 1, ignored at `depth = full`; Task 39 should sweep `value_mix < 1` too (the value head undervalued some moves by about 2 points in Brian's deal 23, `docs/solver.md` §6.6).
  - Done (slot 1, 2026-11-27): `crates/search/src/netsearch.rs`, `big2._core.net_search`, agent spec `netsearch:net=…,k=..,n=..,depth=..|full`, `big2 search`. `cargo test -p big2-search netsearch` 8 passed (k = 1 top move; seed reproducible; `threads = 1` matches the recorded result and 2, 3, 8 threads give the same numbers; 16× deals shrink the standard and paired errors 3-5.3×; depth 0 = value head; `value_mix = 0` = full play-out); Python 426 passed, 6 skipped. Brian's playground position (3-to-2 straight against a flush) was not given as position JSON here, so that test is not in.

- [x] **Task 39: the depth and budget study: where the curve bends** (fable: picks the knee; that verdict sets the app's expert and every grade) `[parallel-ok]` (checkpoint) (beside earlier phases) needs: Task 37, Task 38
  - Done (slot 1, 2026-11-30): jobs 409-415 ended (415 exit 0). Table, curve (`docs/img/expert-search-budget/curve.png`), gain per doubling and knee in `docs/study-results/expert-search-budget.md` §2-§4. Every play-out setting at or below the raw network; PUCT 200-1,000 within noise of 0, 2,000 +0.34 [+0.10, +0.57], 4,000 / 8,000 no more (Task 51). Knee by the rule: puct200 (phone p95 326 ms, gain +0.11 [-0.06, +0.28], range overlaps the best's); argued verdict: raw network for the phone bot move, PUCT-2000 (history belief) as the offline reference. Inbox question written. No paid API spend.
  - Expert network: hour 24 (decision 0007). Brian (2026-11-27), after the vs-expert table (hours 4-20 all about +3 a deal over the old ISMCTS-10000 expert) and the head-to-heads (hour 24 vs hour 20 +0.07/+0.40, vs hour 8 +0.25/+0.38, all ranges include zero): "agree, use hour 24 as the expert"
  - Why: Brian, 2026-11-27: "find out the optimal search depth that should be done for the expert solver. weigh the time taken to make decisions, as well as the diminishing return for increasing the depth".
  - What: every setting plays the raw network (top prior move, no search) on the same fixed deals, ABAB lineup (two seats each) and 1+3, duplicate seats; points a deal paired with 95 % range; and the time a move. Grid (screen): play-outs `k` in {2, 3, 5, 8}, `n` in {16, 32, 64, 128, 256}, `depth` in {0 (value head only), 4, 8, 16 plies, full}, not the full product: start at `k 3, n 64, depth full` and move one knob at a time (about 15 settings); PUCT with the network at {200, 500, 1,000, 2,000} simulations. Screen at 300 deals; the 5 best per unit of time go to 2,000 deals. Time: native one-thread ms per move (median, 95th percentile) on 300 positions from real games, and Node WebAssembly for the finalists (quiet lane), converted to phone time with the factor the app's own phone timings give (hk-games `docs/architecture.md`, the app-api README); if none is recorded, use 3× Node and say it is assumed. Also each finalist against the app's `expert` (1,000 deals, both lineups) so the gain is on the benchmark Brian trusts.
  - Knee rule (orchestrator's default, the task may argue for another in its report): the cheapest setting whose gain over the raw network is within 0.2 points a deal of the best measured gain (or whose 95 % range overlaps the best's), among settings whose phone 95th percentile is at most 500 ms for a bot move. Also report the cheapest setting within 600 ms for `grade`, and the gain per doubling of time so the bend is visible.
  - Files: `experiments/expert_search_budget.py` (driver, subcommands `screen`, `confirm`, `timing`), `experiments/expert_search_budget_job.ps1`, `docs/study-results/expert-search-budget.md` (method, the table, a curve of gain against ms per move as a PNG beside it, the knee and why), `runs/p6_budget/` (gitignored).
  - Done when: the table in the results file lists every setting with deals, gain over the raw network with 95 % range, ms per move native (median, p95) and, for finalists, Node and phone-estimate; the finalists' rows also show points against `expert`; the knee is named with the rule's numbers; an inbox question to Brian: "expert = <setting> (gain, ms); OK?" with the curve. The queue held the jobs (ids written here).
  - Notes: ~65 CPU-h (screen ~20, confirm ~45), cpu lane behind evals 365/366/371. A raw network move costs about a millisecond, so the cost is the searcher's seat.
  - Built 2026-11-27 (slot 1): `experiments/expert_search_budget.py` (`screen`, `timing`, `finalists`, `confirm`, `report`), `expert_search_budget_job.ps1`, `search_budget_timing.mjs`; `netsearch`/`netpuct` timing steps and `network_positions` in `crates/search-wasm`; method in `docs/study-results/expert-search-budget.md` §1; decision 0006 (run as planned, ~125 CPU-h measured, not ~65; raw network = the `.pknn` top move in Rust; PUCT `c_puct` 2.5 `belief=rules`; phone = 3 x Node assumed; `_core` built in the snapshot worktree `.worktrees/big2-p6budget`). Jobs (first set 391-397 and the Task 47 re-queue 402-407 were cancelled before any ran while Brian picked the network; re-queued 2026-11-27 23:05 by slot 1 after decision 0007, same script and arguments): 409 (quiet, native timing, all settings), 410-411 (cpu, screen halves, 300 deals, after the hour-24 eval 399), 412 (finalists), 413 (confirm: 2,000 deals vs raw, 1,000 vs `expert`), 414 (quiet, Node timing of the finalists), 415 (report). Check: `jobq.ps1 status`, `jobq.ps1 log 415`, `runs/p6_budget/report.md`.
  - Then (a later run, once 415 has ended): copy `runs/p6_budget/report.md` and `curve.png` into `docs/study-results/expert-search-budget.md` §2-§4 (table, curve, knee with the rule's numbers, gain per doubling, finalists vs `expert`), write the inbox question "expert = <setting> (gain, ms); OK?" with the curve, tick.

- [x] **Task 40: ladder rungs below the expert and their Elo** (fable: the Elo fit from four-player deals and the rung calibration) `[parallel-ok]` (beside earlier phases) needs: Task 37
  - Expert network: hour 24 (decision 0007). Brian (2026-11-27), after the vs-expert table (hours 4-20 all about +3 a deal over the old ISMCTS-10000 expert) and the head-to-heads (hour 24 vs hour 20 +0.07/+0.40, vs hour 8 +0.25/+0.38, all ranges include zero): "agree, use hour 24 as the expert"
  - Built (slot 3, 2026-11-27): `python/big2/teach/grading/elo.py` (Bradley-Terry MM fit, draws as half, bootstrap over deals, gap ranges), `python/tests/test_grading_elo.py` (6 tests pass), agent kind `netprior:net=…,temperature=τ` (`python/big2/agents/netprior.py`, `test_netprior.py`), `experiments/elo_ladder.py` (stages span, rungs, fit, report, `--quick`), `experiments/elo_ladder_job.ps1`, `docs/study-results/elo-ladder.md` §1-2, §5 (method, cost, pilot). Full run: queue job 398 (cancelled by Task 47 pending the expert pick), re-queued as job 408 (slot 2, 2026-11-27; cpu lane, `jobq.ps1 log 408`, est. 13-15 thread-h, resumes if re-added), writes `runs/p6_ladder/ladder.json` and `ladder.md` in the big2-3 worktree. Then: paste the tables into §3-4, check the done-when, tick. The pilot's span random→raw network was only ~300 Elo: expect few rungs (the task's narrow-span clause).
  - Done (slot 1, 2026-11-27): job 408 ran every stage (exit 0, 4.15 thread-h). Span `random` → raw network 291 Elo; one interior target, rung τ = 4.34 (1096). Ladder `random` 955, `net-t4.34` 1096, `net-t1` 1230, `net` 1248; old levels `easy` 1161, `medium` 1200 (anchor), `hard` 1222, `expert` 1236; strict order, every adjacent gap's half-width ≤ 7.4 Elo. `ladder.json` and `ladder.md` committed under `runs/p6_ladder/`; §3-4 of `docs/study-results/elo-ladder.md` hold the tables and the reading for Task 41.
  - Why: Brian, 2026-11-27: "re-adjust our options for other bots and lower difficulties so they span a reasonable distribution in the elo-space".
  - What: candidate rungs: `random`; today's `easy`, `medium`, `hard` exactly as the app runs them (so the old ladder maps onto the new scale); the network's prior sampled at temperature τ (softmax over legal moves) for several τ; the raw network (top move). Step 1, span: play `random`, `easy`, `network τ=1`, raw network and today's `expert` against each other (ABAB, 500 duplicate deals per pair) and fit; report the whole span in Elo. Step 2, rungs: choose τ values by bisection so the rungs sit at equal Elo steps over the span, aiming at 150-250 Elo apart (fewer, wider rungs if the span is narrow; see open question 1 in the notes). Step 3, fit: every rung plays the rung one and two above it (ABAB, duplicate deals, seats rotated); each deal gives the pairwise results of the app's rule (higher final score = 1, equal = 0.5, against every seat of the other rung); maximum-likelihood Bradley-Terry with ties counted as half, on the Elo scale (400 log10), anchored so the rung that becomes the app's `medium` is 1200 (D98; until Task 41 picks it, today's `medium` = 1200); 95 % range per rung by bootstrap over deals. Size each pairing to a 95 % range of at most ±25 Elo on each adjacent gap (measure 200 deals first, then size).
  - Files: `python/big2/teach/grading/elo.py` (game-agnostic: reads pairwise records, fits, bootstraps), `python/big2/teach/grading/__init__.py`, `python/tests/test_grading_elo.py` (a synthetic ladder with known Elo is recovered within its range), `experiments/elo_ladder.py`, `experiments/elo_ladder_job.ps1`, `docs/study-results/elo-ladder.md` (span, rungs, settings, fitted Elo with ranges, deals per pairing, thread-hours), `runs/p6_ladder/ladder.json`.
  - Done when: the test passes; `ladder.json` holds every rung's setting, Elo and 95 % range, each adjacent gap's range at most ±25 Elo (or the width reached and why); the rungs order strictly; the old app levels' Elo on the new scale are in the results file.
  - Notes: ~15 CPU-h (network-only rungs cost milliseconds a move; `hard` and today's `expert` dominate). The expert rung comes in Task 41.

- [ ] **Task 41: the expert rung, the final ladder and the app's levels** (sonnet) (checkpoint) (beside earlier phases) needs: Task 39, Task 40 (waiting: Task 39 inbox answer, orchestrator 2026-11-30) <!-- task id=41 needs=39,40 wait=inbox beside=1 -->
  - Why: Brian, 2026-11-27: "re-adjust our options for other bots and lower difficulties so they span a reasonable distribution in the elo-space".
  - What: add the knee setting from Task 39 (network + search) as the top rung: it plays the two rungs below it with the same method and the fit is redone over all rungs. Then propose the app's five levels (random, easy, medium, hard, expert) as five rungs at near-equal Elo steps, `expert` = the knee setting, `medium` anchored at 1200; list the rungs not used by the app (they stay as mining bands).
  - Files: `experiments/elo_ladder.py` (subcommand `top`), `docs/study-results/elo-ladder.md` (final table; the five proposed app levels with setting, Elo, range, ms a move on the phone estimate), `runs/p6_ladder/ladder.json` (final).
  - Done when: the final table holds every rung including the expert rung, each adjacent gap with its range; an inbox question to Brian: "app levels = <five rungs> at <Elo>; OK?" The queue held the jobs (ids here).
  - Notes: ~10 CPU-h. Hand-over (text for the hk-games plan, Task E4): the final `ladder.json` path and the five levels.
  - CHANGE 2026-11-28 (decision 0008, Brian): ratings come from decisions, not points won, on a chess-like 0 to 3000+ scale (random near 0, expert 3000+). Pick the five levels by the ordering here; the Elo shown for each comes from Task 43's decision-based rating, not this per-deal fit. Brian: "again, I've mentioned that elo should be luck removal. The change in elo should be based on decision, not point won".

- [x] **Task 42a: mistake-mining pilot (two bands, 100 deals each)** (sonnet) `[parallel-ok]` (beside earlier phases) needs: Task 38, Task 40
  - Why: Brian, 2026-11-27: "have bots at various elos play against each others to find out the mistakes and their EV distributions" and "show me a few tens of puzzles for my review".
  - What: the Task 42 pipeline at small size, with a provisional reference that is already the network plus search (`netsearch k=8, n=256, depth=full`, offline, no time limit, standing in for Task 39's deeper setting) and a provisional in-game setting (`k=3, n=64, depth=full`) scored beside it, so the disagreement share is measured from the start and four bands from Task 40's rungs (lowest non-random, two middle, raw network): 100 same-rung deals per band, every non-forced decision labelled into `decisions.jsonl`; then the 60 strongest puzzle candidates (rules in Task 44, provisional lines D102) spread over the four bands, with theme tags from the existing tagger (`big2-teach` theme code used by plan Task 5). Measure the cost per labelled decision to size Task 42.
  - Files: `experiments/mine_mistakes.py` (shared with Task 42), `experiments/mine_mistakes_job.ps1`, `runs/p6_mistakes_pilot/decisions.jsonl`, `runs/p6_mistakes_pilot/candidates.json` (Drill shape plus `band`, `rung_elo`, the bot's move and its loss), `docs/study-results/mistakes.md` §0 (pilot counts, cost per decision, share forced and flat).
  - Done when: `candidates.json` has at least 40 puzzles, at least 8 per band, each with its theme, the bot's wrong move and every answer's loss; `decisions.jsonl` validates against the shape above (a pytest in `python/tests/test_mine_mistakes.py`); §0 has the cost per decision. Hand-over (text for hk-games plan Task E1): the path of `candidates.json`.
  - Notes: ~3 CPU-h.
  - Built 2026-11-27 (slot 2): driver, job script, tests (4 pass), §0 stub with measured cost (~5 s per labelled decision, so ~15 thread-h, not 3). Job 416 writes `runs/p6_mistakes_pilot/decisions.jsonl`, `candidates.json`, `summary.json`. Done 2026-11-28 (slot 1): job 416 ended exit 0; 60 candidates, 15 per band; §0 filled; ~1.7 s reference + 0.24 s knee per decision.

- [x] **Task 42: mistakes and their EV distributions per Elo band** (opus) `[parallel-ok]` (beside earlier phases) needs: Task 42a
  - Why: Brian, 2026-11-27: "have bots at various elos play against each others to find out the mistakes and their EV distributions, to re-adjust what moves should qualify as good or inaccurate or bad or etc.".
  - What: for every rung of the final ladder except `random`, same-rung tables (four seats of that rung, so the positions are the ones that band's games produce), 300 deals per band (more if Task 42a's cost allows within the budget below). Every decision of every seat is labelled against the strongest expert, which is the network plus search (Brian, 2026-11-27: "you have not specified but I assume that strongest expert includes search (with our decided optimal depth)"). The reference is the deeper of two settings: the knee setting of Task 39 (the in-game budget) is the floor, and offline the reference is the largest setting Task 39 measured (most candidates, most deals, full depth; time does not matter offline), unless that setting measured no stronger than the knee, in which case it is the knee with 4× its deals. Every decision is also scored at the knee setting, and the results file reports how often the two disagree on the best move, overall and per band, and the mean loss of the knee's pick under the deeper reference. EV and standard error of each legal move with prior at least 1 % plus the top 8 and the move played; `forced` if one legal move; `flat` if every evaluated move's paired loss is inside the noise band (95 % range of the best's lead covers 0 for all) or below 0.2 points. Per band: the loss distribution over non-forced, non-flat decisions (mean, median, 75/90/97/99th percentiles, share of losses above each D102 line), the share forced and flat. Repeatability: 5 % of decisions labelled again with a new seed; report the share whose word (D102 lines) is unchanged. The thresholds (Task 43) and the puzzles (Task 44) use the deeper reference's losses only.
  - Files: `experiments/mine_mistakes.py`, `experiments/mine_mistakes_job.ps1`, `python/big2/teach/grading/losses.py` (game-agnostic distributions from `decisions.jsonl`), `python/tests/test_grading_losses.py`, `runs/p6_mistakes/decisions-<band>.jsonl`, `docs/study-results/mistakes.md` (per-band table and a histogram PNG per band).
  - Done when: `decisions-<band>.jsonl` for every band, each at least 300 deals, every line carrying both the deeper reference's moves and the knee's pick (`knee_best`, `knee_loss`); the per-band table and histograms in the results file; the repeatability share and the knee-vs-deeper disagreement share (overall and per band) stated; tests pass; queue ids written here.
  - Notes: ~40 CPU-h (the deeper reference at roughly 2-4× the knee's cost a decision, about 48 decisions a deal, about a third forced and skipped by the search); if Task 42a's cost says the budget is exceeded, cut deals per band to 200 before cutting the reference.
  - CHANGE 2026-11-28 (hk-games D160/D161, design `hk-games/docs/design/big2-deal-puzzles.md`, written by hk-games Task E10): label every decision from the seat's own knowledge: `net_search` with `belief="net"` (the phase 3 belief network), not the default `"rules"` mask (`mine_mistakes.py:98`, which in effect dealt hidden cards uniformly). Use the information-set exact endgame (phase 3 §4) when at most 12 cards are hidden. Relabel 5 % of decisions with `belief="rules"` and report how often the grade word changes. Write the full action history once per deal in the file. Also store per option the rung policy's probability (exact for temperature rungs, the network prior at τ=1 for search rungs); Task 50 needs it. Re-read the B3-02 audit (Q♥ 19.0 vs J♣, `orchestrator-session/out/b3-02-audit/`) under the new labels before Task 43 fits lines. Task 43 runs on the relabelled decisions.
  - CHANGE 2026-11-28 (decision 0010, Brian: "you don't need that restriction for puzzle rating, it does not affect UX. Just regrade directly with puct2000"): start now; no wait on Task 39's report or Task 41. The reference for every label is PUCT at 2,000 simulations (c_puct 2.5 unless Task 52 has ticked with a better weight; then that weight) with `belief="net"` and the exact endgame at 12 or fewer hidden cards. No knee scoring and no knee-vs-deeper comparison (drop those fields from Done when). Bands = the rungs of Task 40's ladder (random excluded) until Task 41 names the final ones. FIRST, before the full run: re-grade the 36 puzzles of the hk-games review (`hk-games/docs/reviews/2026-11-27-big2-puzzle-review.html`, ids B1-01 to B4-09, their source positions with full history) with this reference, write `runs/p6_mistakes/review36-regraded.json` (per puzzle: every option's loss and grade word, old vs new best), push, and report the B3-02 result; the orchestrator hands it to hk-games to update dev mode. If Task 51 or 52 later finds a clearly better setting, say whether to re-grade (do not re-run unasked).
  - Built 2026-11-28 (slot 1): review36 done and pushed (`runs/p6_mistakes/review36-regraded.json`, 9886db8; B3-02: J♣ still best, Q♥ 19.0 -> 12.5, pass 8.5 -> 7.6; best answer changes in 8 of 36, the bot's move falls under 2.75 in 6; `docs/study-results/mistakes.md` §1.1). Method (decision 0011, orchestrator's call): one PUCT-2,000 search per graded move with the root fixed (`analyze(root_move=)`, `big2_search::puct_from_move`), belief net `runs/p6_mistakes/belief-r1.pknn` (copied from the slot-2 worktree's `runs/belief/belief-r1.pknn`, gitignored) at 2,048 candidates (256 left a 2.6-point seed SD on B3-02), exact endgame weighed by the belief net (it had weighed every deal the same). Driver stages `label42`, `report42`, `review36`; `python/big2/teach/grading/losses.py`; tests `test_grading_losses.py`, `test_label_reference.py`, `test_mine_mistakes.py` pass, Python suite 443 passed. Jobs (cpu, from this worktree's `_core.pyd`: do not rebuild it in big2-workers while they run): 439 (`label42 -Deals 200`, ~23 thread-h), 440 (`label42 -Deals 300`, after 439, adds the last 100 a band, ~12 thread-h; cancel it to stop at 200 if the budget says so), 441 (`report42`, after 440). Check: `jobq.ps1 status`, `jobq.ps1 log 441`, `runs/p6_mistakes/report.md`.
  - Then (a later run, once 441 has ended): copy `report.md`'s table and `hist-<band>.png` into `docs/study-results/mistakes.md` §2 (per band, the repeatability and rules-belief shares), check every band file holds 300 deals and validates (`mine_mistakes.validate42`), re-read B3-02 under the new labels (done in §1.1, restate if the run differs), tick.
  - Done 2026-11-28 (slot 1): jobs 439-441 exit 0; 7 bands x 300 deals, every line validates (`validate42`), history on every deal, `rung_prob` on every graded option; table + histograms in `docs/study-results/mistakes.md` §2 (`docs/img/mistakes/`). Mean loss 1.92 (net-t4.34) to 0.89 (net); ~45 % forced, 2-3 % flat; same D102 word on a new seed 84.2 %, under `belief="rules"` 81.9 %. No re-grade: Task 52 kept c_puct 2.5; Task 51 not reported.

- [x] **Task 43: grade lines, the trivial flag and a performance measure from the distributions** (fable: derives the lines and the accuracy and Elo mappings; an unchecked number here changes every grade players see) (checkpoint) `[parallel-ok]` (beside earlier phases) needs: Task 42
  - Why: Brian, 2026-11-27: "re-adjust what moves should qualify as good or inaccurate or bad or etc." and "we should have a better representation of the performance rather than using how often the best/good is played, as a lot of the moves are trivial (e.g. you can only pass in certain spot)".
  - What, defaults the task may improve with reasons:
    1. Trivial: a decision is `forced` (one legal move, e.g. only pass) or `flat` (Task 42's rule). Trivial decisions get no grade word in the summary and count in no score.
    2. Lines (points lost, tiered, from the deeper reference's losses, never the knee's): great = the reference's noise (95 % half-width of a paired loss at the app budget, median over decisions), at least 0.2; good = the loss the top rung exceeds on 10 % of its non-trivial decisions; inaccuracy = the loss the top rung exceeds on 3 %; mistake = the loss the app's `medium` rung exceeds on 3 %; above that blunder. Lines must rise, each at least 1.5× the one below; compare with D102 (0.2 / 0.69 / 2.75 / 6.86) and with 0.25σ for "decides the deal". Table: each band's share of each word under D102 and under the new lines.
    3. Performance: average points lost per non-trivial decision (APL, like chess's average centipawn loss); a 0-100 accuracy per game = the mean over non-trivial decisions of `100 * exp(-loss / s)`, `s` set so a loss at the inaccuracy line scores 50; and an Elo estimate from APL, fitted across the rungs (Elo against log APL, with the per-game spread so the app knows how many games an estimate needs to reach ±100). Show each rung's mean accuracy and how well accuracy and APL order the rungs compared with today's best/good share (Spearman over rungs and over single games).
  - Files: `python/big2/teach/grading/lines.py`, `python/big2/teach/grading/accuracy.py` (game-agnostic), `python/tests/test_grading_lines.py`, `docs/study-results/grading-template.md` (method, tables, proposal), `runs/p6_grading/proposal.json` (`lines`, `trivial` rule, `accuracy_s`, `elo_from_apl` coefficients, games needed for ±100).
  - Done when: tests pass (lines are monotone; a synthetic set with known percentiles gives them back); the results file has the proposed lines next to D102 with per-band word shares, the per-rung accuracy and APL, and the ordering comparison; an inbox question to Brian with the proposal (lines, trivial rule, accuracy formula, whether to show the Elo estimate). Hand-over (text for hk-games plan Tasks E2, E3): `proposal.json` path and Brian's answer.
  - Notes: ~2 CPU-h (a small held-out set of games per rung for the per-game spread).
  - CHANGE 2026-11-28 (decision 0008, Brian: "I want it to be something like chess, spanning 0 to 3000+ for superhuman level (our expert)" and "elo should be luck removal. The change in elo should be based on decision, not point won"): also derive the rating itself from decisions: each rung's (and later each player's) non-trivial decisions scored by EV loss against the expert on the same positions, mapped onto a 0 to 3000+ scale with random play near 0 and the expert at 3000 or above; say the mapping, how many decisions a stable rating needs, and how a player's rating updates after each deal. Put the five levels' ratings on this scale in the proposal and in the inbox question; Task 40's per-deal Elo stays only as an ordering check.
  - AMENDED 2026-11-28 (decision 0008 amended, Brian: "should be b"): the rating is points won with the luck subtracted (AIVAT-style, the expert's network as the luck estimate: chance terms for the deal and hidden cards removed), NOT EV loss against the expert, which would cap players at the expert. Show it is unbiased (a synthetic or seat-swapped check: equal players come out equal, a player stronger than the network can rate above it), the variance cut against raw points, the mapping to 0 to 3000+ (random near 0, expert wherever it lands, aim 3000+), and how a player's rating updates after each deal. Grade lines for single moves stay EV loss against the expert.
  - ALSO 2026-11-28 (Brian: "ok, after the task is finished, report to me where each of the 6 bot should sit on the ladder"): the results file and the inbox question give the luck-removed rating, with range, of each of the six bots: random, greedy (`easy`), Q-network (`medium`), ISMCTS-500 (`hard`), ISMCTS-10,000 (old `expert`), the hour-24 network's top move; plus the network with search at Task 39's chosen budget (the new expert).

  - Built 2026-11-28 (slot 1): `python/big2/teach/grading/lines.py`, `accuracy.py`, `rating.py` (game-agnostic), `python/tests/test_grading_lines.py` (8 pass; monotone lines, a synthetic set with known percentiles gives them back, a synthetic ladder's strengths are recovered and a player above the network rates above it), driver `experiments/grading_rating.py` + `grading_rating_job.ps1` (queue jobs 442: puct2000 vs net / expert 4,000 games; 443: 16-sample luck of 12,700 deals), report `experiments/grading_report.py`. Results `docs/study-results/grading-template.md`, proposal `runs/p6_grading/proposal.json`, inbox question posted. Lines 0.5 / 2.5 / 7.0 / 10.5 (the rule's 9.73 mistake line lifted to 1.5x); same word on a new seed 88.1 % (D102 84.6 %). Accuracy s = 10.1. Luck-removed rating (random 0, raw network 3000): easy 1989, medium 2305, hard 2425, old expert 2712, net-t1 2871, new expert (PUCT-2000) 3047 [2981, 3111]; c = 102 a point, +-100 needs ~1,800 deals; luck term cuts 35 % of score variance (limit 37 %). APL orders the rungs perfectly (Spearman 1.0). Hand-over for hk-games E2/E3: `runs/p6_grading/proposal.json` + Brian's answer.
- [x] **Task 44: puzzles from the mistakes, by Elo band and theme** (sonnet) `[parallel-ok]` (beside earlier phases) needs: Task 42, Task 50, Task 63, Task 63b
  - CHANGE 2026-11-30 (Brian picked the grader): asked "I thought we're supposed to get a new problem set for big2 with the new solvers and everything", then to "start the new Big 2 puzzle set now with hour 36 and the history-search grader?": "yes". Read the labels from Task 63's files (`decisions-<band>-h36.jsonl`, and its trees if it rebuilt them) in place of Task 42's.
  - CHANGE 2026-11-28 (hk-games D160, Brian): puzzles become whole deals with branches, still picked from bot-vs-bot games at several levels; grading must use only what the player could know (own hand, play history), not the uniform 'rules' belief that ignores history (`experiments/mine_mistakes.py:98` calls net_search with the default belief; B3-02 audit, `orchestrator-session/out/b3-02-audit/`: Q♥ 19.0 under guessed hands vs equal on the real hands). Wait for hk-games Task E9's approved design before mining; Task 42 also re-mines with the history-aware belief.
  - Why: Brian, 2026-11-27: "the mistakes should be used to enrich the puzzle reservoir, as well as being separated in elos given how different bots at different elos perform".
  - What: from `decisions-<band>.jsonl`: keep a decision when it is not trivial, the band's bot lost at least the inaccuracy line (D102 until Brian answers Task 43, then his lines), the best move is clear (second-best loses at least the inaccuracy line and the best's lead has a 95 % range above 0), and a deeper solve (2 new seeds, 4× deals) agrees on the best. Tag: `band` (where the mistake happened), theme by the existing tagger (one key per puzzle, `skill.b2_mixed` when none fits), and a puzzle Elo = the Elo at which a rung picks a good-or-better answer half the time (logistic fit over the rungs: exact probabilities for the temperature rungs from the softmax, 16 samples for search rungs), so puzzles match players on the play-Elo scale (the app maps it to its puzzle rating, hk-games Task E5). Dedupe on a position key (own hand, cards on the table and who played them, cards already played, cards left per seat, seat to move) within the new set and against `drills/big2-puzzles.json`. Also re-solve the existing 2,152 pool puzzles with the reference: keep, re-answer (best changed), or drop (no longer clear), with counts.
  - Files: `python/big2/teach/grading/puzzles.py` (selection and dedupe, game-agnostic), `python/big2/teach/puzzle_elo.py` (big2 rung probabilities), `python/tests/test_grading_puzzles.py`, `experiments/mistake_puzzles.py`, `experiments/mistake_puzzles_job.ps1`, `drills/big2-puzzles-v2.json` (Drill shape plus `band`, `elo`, `origin: "bot_mistake" | "pool"`, the bot's move), `docs/study-results/mistakes.md` §3 (counts per band and theme, kept/re-answered/dropped of the old pool).
  - Done when: tests pass; `drills/big2-puzzles-v2.json` validates with the plan Task 5 shape test (`pytest python/tests/test_drills.py`) plus the new fields; at least 2,000 puzzles in all, at least 150 per band, every theme at least 30 (or the shortfall per theme stated); no two share a position key; counts in §3. Hand-over (text for hk-games plan Task E5): the file path and counts.
  - Notes: ~10 CPU-h (deeper solve of candidates ~7, old pool ~3).
  - CHANGE 2026-11-28 (D161, from hk-games Task E10): select deal-seats by the sharp rule of Task 49 (at most 2 seats per deal, the two with the most sharp decisions). Keep the per-decision Elo fit, including flat decisions, because D161 choice 4 rates every decision with 2+ legal moves. Give each deal an Elo (the median of its sharp decisions' Elo). Write `drills/big2-deals-v1.json` in the shape of hk-games `docs/design/big2-deal-puzzles.md` §7, plus the `tree` from Task 50; needs: Task 50 for that part. KEEP the spot-puzzle part (D161 choice 3: old spot puzzles stay): `big2-puzzles-v2.json` and the re-solve of the 2,152 old puzzles, with history in each position. The bars apply to deal puzzles: 2,000 in all, 150 per band, 30 per theme on the headline decision. Hand-over (hk-games Task E14): the file path and counts.
  - Orchestrator's call (2026-11-28, Task 50): Task 50's tree nodes carry `elo: null`; this task fits elo for the main line and the tree nodes alike (`runs/p6_branches/full/trees.jsonl`, options carry `loss`, `prior`, `rung_probs`).
  - ALSO 2026-11-28 (hk-games Task E11, the server's import reads these): in `big2-deals-v1.json`, `decisions[].turn` is the index in `main_line` of the seat's own action; a decision key is the SHA-256 of the action list before it; Task 50's `tree` is keyed the same way.
  - Built 2026-12-01 (slot 1, run 1; orchestrator's call B: do not ship the 1,616 hour-36 seats that already had trees, build trees for the rest): under the hour-36 labels 2,380 deal-seats qualify (3+ sharp, 2 a deal), 1,519 have a tree in `trees-h36.jsonl`, 861 need one. Code: `python/big2/teach/puzzle_elo.py` (Elo at which a rung picks good-or-better half the time: the three rungs with exact probabilities, net-t4.34, net-t1, net at temperature 0, a common logistic slope, clamp 700-1700; search rungs not sampled), `python/big2/teach/grading/puzzles.py` (sharp rule, 2 seats a deal, headline theme, deal Elo = median, counts against the bars), `experiments/branch_new_h36.py` (+ `_job.ps1`: trees for the 861 new seats: Task 50's explorer with a stub grade, then Task 63b's `regrade_tree`; output `runs/p6_branches/full/trees-h36-new.jsonl`, resumable, 2-seat pilot validates), `experiments/mistake_puzzles.py` (+ `_job.ps1`; stages `deals` (writes `drills/big2-deals-v1.json`), `pool` (old 2,187-puzzle pool re-solved at hour 36, PUCT-2000, belief net: those puzzles keep no history), `spot` (4,984 candidate spot decisions after dedupe: deeper solve with 2 new seeds at 8,000 simulations, history weights; keeps those agreeing on the best), `build-spot` (writes `drills/big2-puzzles-v2.json`)), tests `test_puzzle_elo.py`, `test_grading_puzzles.py`, `test_mistake_puzzles.py`. Dry run of `deals` on the 2,048 trees read so far: 1,618 deal puzzles, every band over 150; headline themes only `b2_mixed`, `b2_stop_runner`, `b2_break_five`, `saving_twos`, `b2_singles_order`, `when_to_pass` (the tagger gives none of `finish_in_two`, `endgame_counting`, `b2_take_control`, `b2_penalty` on these decisions, so those themes' 30 stay a stated shortfall).
  - Queue jobs (cpu, 8 threads each, from this checkout with BIG2_SITE = core63b, never touch jobs 470-503 or 474): 509 `big2-44-trees` (861 trees, about 38 thread-h, resumable), 510 `big2-44-spot` (pool re-solve, then the deeper solve of the spot candidates, about 14 thread-h, resumable). Check: `jobq.ps1 status`; logs `jobq.ps1 log 509`, `log 510`.
  - Then (a later run, once 509 and 510 have ended): `python experiments/branch_new_h36.py report` (0 invalid, 861 trees); `python experiments/mistake_puzzles.py deals` (writes `drills/big2-deals-v1.json`, counts in `runs/p6_mistakes/deals-counts.json`; check the file size against the repo's rule, it was 52 MB for 1,618 puzzles); `python experiments/mistake_puzzles.py build-spot`; `pytest python/tests/test_drills.py` on the v2 file; counts as a new section 7 of `docs/study-results/mistakes.md` (section 3 is Task 49's), hand-over text for hk-games E5/E14, tick, remove the waiting mark.

  - FIX (orchestrator, 2026-12-01 01:4x): job 509 (`experiments/branch_new_h36.py`) FAILED at 01:35 after 240/859 trees: FileNotFoundError `runs/p6_branches/core63b/models/big2-qnet-duty.pknn` (`qnet.py:29` DEFAULT_QNET = ROOT/models resolves inside the core63b site copy, where there is no models folder; the real file is `models/big2-qnet-duty.pknn`). Some tree reaches an agent that loads the default q-net. Fix the path (pass it explicitly, do not copy models around), check that this agent is meant to use the duty q-net at all (63b never hit it: say why), then re-queue resuming from the trees already written (cpu lane, 8 threads; never touch jobs 470-503 or 474). Job 510 keeps running.
  - FIX done 2026-12-01 (slot 1, run 2): the 4 qnet rungs (easy, medium, hard, expert: `qnet:temperature=...`, the duty q-net is the old medium bot, so the off-line bots do need it) built the default path under BIG2_SITE, i.e. inside `runs/p6_branches/core63b`; Task 63b never played a bot move, so never loaded it. `branch_new_h36._pin_qnet()` now points `DEFAULT_QNET` at `models/big2-qnet-duty.pknn` (checked: a qnet agent acts under the site build). 248 trees were kept; job 511 `big2-44-trees2` (cpu, 8 threads) resumes the rest. The `Then` list above still applies once 510 and 511 have ended.
  - Done 2026-12-01 (slot 1, run 3): jobs 509 (crashed, 240 trees), 511 (rest) built 861 trees, 0 invalid; jobs 510/511 exit 0. `drills/big2-deals-v1.json.gz` 2,380 deal puzzles, every band 284-419, themes: 4 of 10 headline themes have none (stated shortfall, §7). Orchestrator's size call: 78.1 MB plain -> 11.9 MB gzip (compact JSON already; no field dropped because the page's field list was not available to me); hk-games reads it with gunzip then JSON.parse, or ask for a per-band split. `drills/big2-puzzles-v2.json` 4,199 spot puzzles (9 MB; pool: keep 1,053, re-answer 54, drop 1,080). Counts in `docs/study-results/mistakes.md` §7. Hand-over for hk-games E5/E14: those two paths and the counts.

- [ ] **Task 45: the app's engine: network expert, one reference for hint, review and grade, the trivial flag** (opus) (beside earlier phases) needs: Task 39, Task 41, Task 43 <!-- task id=45 needs=39,41,43 model=opus beside=1 -->
  - Why: Brian, 2026-11-27: "find out the optimal search depth that should be done for the expert solver" and "a lot of the moves are trivial (e.g. you can only pass in certain spot)". As mahjong did (hk-games D139: hint, review and `expert` agree).
  - What: in `crates/app-api` (the app stream's crate; as Task 35 did, with a bot-notes entry): the network `.pknn` embedded beside the Q-net (f16 if the format allows, say the size); `expert` = the knee setting within `budget_ms`; the other levels = the rungs Brian approved in Task 41; `hint`, `review`, `grade` rank moves with the same network search (budget-capped), keep the current reasons (Task 35) and add per decision `trivial: "forced" | "flat" | null` and the paired `loss_se`. Existing keys keep their meaning and shape; new fields are added beside them. `bot_levels` names unchanged.
  - Files: `crates/app-api/src/solver.rs`, `crates/app-api/src/api.rs`, `crates/app-api/README.md` (new fields, budgets, the levels' settings), their tests, `models/big2-selfplay.pknn` (committed if under the repo's size rule, else say where), `docs/bot-notes-grading-entry.md` (the entry for hk-games bot-notes; the orchestrator pastes it).
  - Done when: `cargo test --workspace --release` passes; Python tests pass; the wasm web build succeeds and in Node WebAssembly `bot_action` at `expert` takes at most the phone budget's Node equivalent (Task 39's factor) at the 95th percentile over 300 positions, `grade` at most 600 ms on the same scale; a test shows a one-legal-move decision returns `trivial: "forced"` and a grade of `best`; the notes entry exists. Hand-over (text for hk-games plan Task E2): the commit to pin.
  - Notes: ~1 CPU-h plus builds.
  - CHANGE 2026-11-28 (D160/D161, from hk-games Task E10): `grade` samples hidden cards with the belief network (and uses the exact endgame at 12 or fewer hidden cards) when given a position with history. Expose the belief `.pknn` for lazy loading. Hand-over (hk-games Tasks E2, E12, E13): the commit.
  - CHANGE 2026-11-28 (decision 0009, Brian: "since the analysis is buffered, maybe can use deeper depth than 200 on phone", then "yes"): `expert` bot moves keep the in-game budget (puct200, or Task 39's knee); `hint`, `review` and `grade` use PUCT at 2,000 simulations (or Task 51's flattening point if higher and a phone finishes it in the background) and are written to run in the background: review per decision as the deal goes or right after, hint from the start of the player's turn, each cancellable and returning the best so far when stopped. Done when changes: the 600 ms `grade` limit applies only to the cancelled-early fallback; state the phone time per decision and per deal at the chosen setting (Node timing x Task 39's factor).

- [ ] **Task 46: end-of-phase review** (opus) (beside earlier phases) needs: Task 44, Task 45 <!-- task id=46 needs=44,45 model=opus beside=1 -->
  - Why: write-plan: the pre-release-reviewer at the end of every run.
  - What: pre-release-reviewer on this phase's commit range plus the paths it touches; fix plain bugs; judgment calls to `docs/open-items.md` (by report).
  - Done when: the review's findings are fixed or recorded; full tests and lint pass (the plan's table).

- [x] **Task 64: one puzzle solved exactly, deal by deal (big2-easy-6579700035-47)** (opus) `[parallel-ok]` (beside earlier phases) needs: Task 44
  - Why: Brian, 2026-12-01, on puzzle big2-easy-6579700035-47 (seat 0 to move: 3c 4d 4s 8d 9d 9s Qd over seat 3's 7s; seats 1/2/3 hold 2/1/4 of the unseen 4c 7c 7d 8c 8h 9h Jd), after the orchestrator explained the search's EVs (8d +3.15, Qd -1.06, sampled PUCT with history weights, not exact because 14 cards are in hands > infoset_max_cards 10): "there should be a definitive answer", then "show me how EV is calculated for playing 8d vs Qd", then "Yes, solve it". His own reasoning: if seat 1 holds Jd, 8d loses with 6 cards, while Qd, 99, 44 always loses with 1-2 cards; he asked how likely seat 1 holds Jd, with and without history.
  - What: list all 105 splits of the 7 hidden cards. Per split: (1) its history weight (the `belief="history"` rule: product over the other seats' earlier decisions of the hour-36 net's prior of the move played with that split's cards; 0 where the last-card duty or the history makes it impossible), normalised; (2) the score of every legal move (pass, 8d, 9d, 9s, Qd) solved exactly with the same engine as `infoset_endgame` (raise `infoset_max_cards` / `infoset_max_nodes` for this one position, or solve each split exactly). Say plainly what "exact" means here: the infoset game (players don't see the split) or a perfect-information solve per split averaged (PIMC-style), and which the engine's `infoset_endgame` is; if only the second is feasible, say what it over- or under-states. Then the EV per move: uniform weights and history weights; P(seat 1 holds Jd) uniform (2/7) and under history weights; compare with the search's +3.15 / -1.06.
  - Output: `docs/study-results/puzzle-47-exact.md` (method in plain words; the per-move EV table; a 105-row table: split, weight, score per move, sorted by weight) and a small HTML page `out/puzzle-47-exact.html` Brian can open (same tables, rows sortable, the Jd-at-seat-1 rows marked). Seats named as in the app: the player = seat 1, then seats 2, 3, 4 (engine seats 0-3).
  - Done when: the tables are in both files, numbers checked by a second run, tests pass for any code added. CPU: one process on CPUs 4-19 (or a queue job if over ~10 thread-minutes); never touch jobs 474-503.
  - Done 2026-12-01 (slot 1): orchestrator cut it to the EV numbers and the md (no HTML, no 105-row table, no second run; the second check is the orchestrator's own `analyze(infoset_max_cards=14)` run, same numbers). Open-card max^n per split, averaged (what `infoset_endgame` does). Uniform: Q♦ +0.41, 9♠ -4.06, 9♦ -4.28, 8♦ -5.19, pass -8.91. History (hour 36): 8♦ +1.99, pass -1.94, Q♦ -0.79, 9♠ -5.35, 9♦ -6.53. P(J♦ with the 2-card seat) 28.6 % uniform, 0.02 % history (99.6 % with the 4-card seat; 3 splits carry 90 %). `docs/study-results/puzzle-47-exact.md`, `crates/search/examples/puzzle47_exact.rs` (9 s, one thread).
- [x] **Task 65: the 包 (liability) rule in the engine, and a plan to retrain under it** (opus) `[parallel-ok]` (beside earlier phases) (checkpoint) needs: Task 64
  - Why: Brian, 2026-12-01, on puzzle 47 (the exact solve's -12 split is seat 1 passing for free so the one-card seat goes out over 8d): "seat 2 forced to play the biggest card by rule", then, told the engine lets that player pass: "so no 包贏 rule if no 頂大？", then "Yes, add 包".
  - What: (1) Spec: the Hong Kong 包 rule as commonly played: when the next player has one card and a single is on the table (or the player leads), the player who does not play their highest single (passes, or plays a lower single) and the one-card player then goes out on that trick (or before the duty-holder plays again: say which), pays the winner the whole settlement of every loser (the others pay nothing). List the variants found (when it triggers, who pays what, interaction with Tiered multipliers and with leading) in `docs/rules.md` with sources, pick the most common as default and mark the open choices for Brian. (2) Engine: a `RuleSet` option (e.g. `liability`), scoring that settles 包 pairwise as specified, the history needed to know who owes it, `from_position`/replay and the app API kept consistent; tests for each case. Default stays off until Brian approves the spec. (3) Measure under the new rule with the current hour-44 network: how often 包 triggers in 10,000 self-play deals, and how often the duty-holder now passes. Re-run puzzle 47 exact (Task 64's way) under 包 and give 8d/Qd/pass EVs.
  - (4) Training plan, not run: fine-tune the newest network under 包 vs train from scratch: GPU-hours each, what happens to the running Task 59 chain (jobs 474-503, old rules), which evals and puzzle sets (Tasks 63, 63b, 44, hk-games pool) must be redone. Card to Brian with the choices; no queue changes, never touch jobs 474-503.
  - Done when: spec in `docs/rules.md`, engine option + tests pass (cargo test, pytest), the measurements and puzzle-47 numbers in `docs/study-results/bao-rule.md`, and the training plan with costs there; inbox question for Brian (spec choices + training plan).
  - Orchestrator's changes (2026-12-01): the rules audit went to Task 65a (slot 2). Brian: "stop the currently running training and replace one with the new rule for 包贏 rule if no 頂大": so (4) is no longer a plan only: train under 包 now (Task 59's settings, fine-tuned from the newest state), queue ids here, say what training from scratch would cost instead.
  - Run 1 (slot 1, 2026-12-01): engine done, commit 30140e4: `RuleSet.liability` = `off` (default) | `duty` | `duty_and_lead`, spec `docs/rules/big2.md` §7.3 (the rules doc is `docs/rules/big2.md`, there is no `docs/rules.md`); `State::liable()`, `pending_liability()` (in `PositionKey`), Python `Big2State(..., liability=)`, `.liable`, app API `variants.liability` and view `liable`; oracle + differential test; tests `crates/big2/tests/liability.rs`. Training under `duty` (runs/selfplay_bao, forked from `runs/selfplay_luck/latest.pt` = 40.5 h with critic and optimizer, pool h37-h40 under old rules; imports the separate build `runs/p6_bao/site`): gpu train 512 (h44), 516, 519, 522, 525, 528, 531, 534 (h72), each after the previous, ~31.5 GPU-h; cpu h2h (ABAB, 2,000 deals, vs N-4 and vs the old-rules h40) 514, 517, 520, 523, 526, 529, 532, 535; cpu vs `expert` under 包 (1,000 deals a lineup) 513 (h40 and r3), 515, 518, 521, 524, 527, 530, 533, 536. Check: `jobq.ps1 status`, `jobq.ps1 log 512`; tables `runs/selfplay_bao/table_h2h.md`, `table_expert.md`.
  - Done 2026-12-01 (slot 1), after Brian's rules of the same day (decision 0015 addendum): commit 028314d makes the engine defaults 頂大 optional (`last_card_duty` off) with a last-card warning (`liability_risk` in the app API, Python view and `Big2State`), 包 `duty` on where the 上家 at fault pays the winner everything and nobody else pays (§7.3 example 0 −7 +7 0; Gamesofa's 收Place form +1 −8 +7 0 was offered, Brian chose this), and A-2-3-4-5 the top straight; `RuleSet::forced_duty()` keeps the old defaults for the old networks and recorded tests; cargo test --workspace --release and pytest (645) pass. Measurements and puzzle 47 in `docs/study-results/bao-rule.md`: under the new rules the hour-40 network (trained with 頂大 forced) plays a lower single in 34 % of duty spots and pays 包 in 14.6 % of 10,000 deals (1.3 % with 頂大 forced); puzzle 47, history weights: 8♦ +2.86, Q♦ −0.55, pass −1.12 (the −12 split becomes +5). Training: jobs 512-536 (first spec) cancelled after 38 min (kept aside in `runs/selfplay_bao_v1-forced-duty`); restarted from the same 40.5 h state in `runs/selfplay_bao2` (build `runs/p6_bao/site2`): gpu 537 (h44), 541, 544, 547, 550, 553, 556, 559 (h72), ~31.5 GPU-h; cpu h2h (vs N-4 and the old-rules h40) 539, 542, 545, 548, 551, 554, 557, 560; cpu vs `expert` 538 (h40, r3), 540, 543, 546, 549, 552, 555, 558, 561; from scratch would be ~72 GPU-h. Inbox: `duty` vs `duty_and_lead`. A later task tabulates the training's checks (`runs/selfplay_bao2/table_h2h.md`, `table_expert.md`) and reruns `experiments/bao_rule.py selfplay --net runs/selfplay_bao2/hour_44.pt --duty off`.
- [x] **Task 65a: Big 2 rules audit against Hong Kong apps, point by point** (opus) `[parallel-ok]` (beside earlier phases) (checkpoint) needs: Task 64
  - Why: Brian, 2026-12-01: "I thought we already checked the rules to match existing apps after the same problems we found with mahjong", "how did you miss this", then "the rule check doesn't block anything or get blocked by anything, you totally can ask the worker to check concurrently". Mahjong had this audit (lab Task 32, 20 rule points); Big 2 never did; 包 was missing (Task 65 adds it).
  - What: read-only research and a table; no engine changes (Task 65 owns the engine and the 包 option, in another slot: do not touch `crates/big2`). For every point in `docs/rules/big2.md`, compare with common Hong Kong Big 2 apps and sources (cite each): the opening (3d, who leads), which straights exist and their order (A-2-3-4-5, 2-3-4-5-6, J-Q-K-A-2), flush order (suit vs rank), full house / four of a kind / straight flush as plays and their order, four of a kind with a kicker, pass and re-enter, the last-card duty (highest single; may one pass), 包 (when it triggers, who pays: Task 65's default spec), end of deal, penalty multipliers (card counts, 13 cards, holding 2s), settlement. Table: point | our engine | HK apps/sources | same/differs; for each difference what changing it costs (retrain? regrade?) and Brian's choice to make.
  - Done when: `docs/rules/big2-audit.md` holds the table with sources; inbox question for Brian listing only the differences (a/b per point, default = most common HK practice); message the orchestrator the differences the moment the table is done.
  - Done 2026-12-01 (slot 2): `docs/rules/big2-audit.md`, 23 points, 9 sources (Gamesofa and Funtown apps, CUHK tournament, zh-yue Wikipedia, pagat, others). Differs: 頂大 optional with 包 in the apps (ours compulsory), passing free (ours) vs 包, 包 itself (Task 65), A-2-3-4-5 above 2-3-4-5-6 in the apps (ours the reverse), later deals led freely by the previous winner (ours 3♦ every deal), 一條龍 instant win (some apps). Everything else matches. Inbox question with defaults; differences sent to the orchestrator.
- [x] **Task 47: fix the failed hour-24 evaluation jobs and run them first** (sonnet) `[parallel-ok]` (beside earlier phases)
  - Why: queue jobs 365 (big2-36b-expert24) and 371 (big2-36c-h2h24) failed in 5 s at 22:14 on 2026-11-27, and 366 (expert-final) was skipped. Cause (checked, `jobq.ps1 log 371`): `ImportError: cannot import name 'net_search' from 'big2._core'` in `.worktrees/big2-workers`: Task 38 added `net_search` to `python/big2/agents/__init__.py` but that worktree's `_core.pyd` was not rebuilt. Brian (2026-11-27): "how long would it take to evaluate the training progress of the Big2 20-24hr" and "Big2 now has higher priority".
  - What: rebuild `_core` for the worktree the jobs use (or point the jobs at a checkout whose `_core` matches its Python, as Task 39 did with `.worktrees/big2-p6budget`), without breaking running job 393 or the Task 39/40 jobs' snapshot. Re-queue the three jobs (hour 24 vs expert 1,000 deals; final vs expert 2,000 deals; hour 24 head-to-head) so they run BEFORE the queued Task 39 and Task 40 cpu jobs (use `after` dependencies on the new jobs, or re-queue the 39/40 jobs after them; do not cancel running job 393). Also check job 392 (big2-39-screen-a), which reported done after 6 s: if it did not really run, re-queue it.
  - Done when: the new hour-24 jobs are running or done with exit 0 and real results in `docs/study-results/selfplay-luck.md` (fill hour 24 vs expert, hour 24 vs h20/h16/h8, the final 2,000-deal line); 392's result checked. Report the hour-24 numbers.

- [x] **Task 48: hour 24 against hour 16, head to head** (sonnet) `[parallel-ok]` (beside earlier phases)
  - Why: Brian (2026-11-27), after the head-to-head table (hour 24 vs hour 20 and vs hour 8 only): "what about hour 24 vs 16".
  - What: the same measure as Task 36c (networks only, prior top move, 2,000 deals per lineup, 1+3 and ABAB, seed 7, paired with 95 % range), hour 24 vs hour 16. `experiments/selfplay_luck.py h2h` only plays hour N vs N-4 and hour 8: add an option (e.g. `--against 16`) rather than changing the default, and run it at once on the PC (about 3 minutes, 8 threads, CPUs 4-19 only: it is short, so run it directly or as a cpu queue job with `-Threads 8`). Use the import setup Task 47 fixed (the big2-p6budget snapshot) so `_core` matches.
  - Done when: the hour 24 vs hour 16 row (both lineups, ranges) is in `docs/study-results/selfplay-luck.md`'s head-to-head table; report the row.

- [x] **Task 49: sharp-decision pass rate** (sonnet) `[parallel-ok]` (beside earlier phases) needs: Task 42
  - Why: hk-games D161 choice 5 (Brian, 2026-11-28: "Let's try that one first"): a deal becomes a puzzle when the seat has at least 3 sharp decisions. Text from hk-games Task E10.
  - What: on Task 42's relabel of the pilot, a decision is sharp when it is not forced, not flat, and the second-best move loses at least the inaccuracy line (D102 2.75 until Task 43). A deal-seat qualifies with at least 3 sharp decisions. Count passing deal-seats per band on the pilot's 400 deals. If under 2,000 deal-seats would pass over all bands at 300 deals a band, report it and plan more deals rather than lowering the bar.
  - Done when: per-band pass counts and the projection to 300 deals a band in `docs/study-results/mistakes.md`.
  - Notes: about 1 thread-hour.

- [x] **Task 50: branch exploration with reasonable coverage** (opus) `[parallel-ok]` (beside earlier phases) needs: Task 42, Task 49
  - Why: hk-games D161 choice 2 (Brian, 2026-11-28: "The puzzle should have explored a reasonable coverage of branches"). Text from hk-games Task E10.
  - What: for each qualifying deal-seat, stand in for a player of the deal's bracket with the bracket rung's policy. Expand the most likely unexplored own decision first (by path probability), grade every legal option at the reference, and let the seeded band bots play on to the next own decision. Stop at 90 % path-probability coverage or 40 graded decisions per deal-seat, main line included. Pilot first: 100 deal-seats, report coverage at caps 20/40/80, then fix the cap. Output per node: history key, turn, trivial, elo, theme, options, path_p; per deal-seat: coverage.
  - Done when: the pilot's coverage table at caps 20/40/80 and the chosen cap in `docs/study-results/mistakes.md`; the tree file for every qualifying deal-seat; queue ids written here.
  - Notes: about 2 s a grade (1.7 s measured on the pilot with the rules belief; the belief network adds some), plus about 1.5 s a decision of bot moves on search-rung bands: 80-140 s per deal-seat, about 75 thread-hours for 2,400 deal-seats; the pilot about 3 thread-hours. cpu lane.
  - Orchestrator's calls (2026-11-28): (1) tree nodes carry `elo: null`; Task 44 fits elo once, for main line and tree nodes alike, with its `puzzle_elo.py`; Task 50 stores what the fit needs (each option's reference loss, the network prior, the temperature rungs' exact probabilities `rung_probs`). (2) For the `net` band (τ = 0, deterministic) the stand-in policy is the network prior at τ = 1, as for the search rungs. Also agreed: keys are hk-games `deal_puzzles.history_hash`; forced decisions are free and outside the cap; off-line bot moves come from a fresh agent seeded from (deal seed, seat, actions so far).
  - Built 2026-11-28 (slot 2): `python/big2/teach/grading/branches.py` (game-agnostic best-first explorer, coverage, cap prefix), `experiments/branch_explore.py` (stages `explore`, `report`, `count`; selection reproduces Task 49's 2,046 deal-seats), `experiments/branch_explore_job.ps1`, tests `test_grading_branches.py`, `test_branch_explore.py`; Python suite 460 passed. Keys checked equal to hk-games `history_hash` on a real tree. Smoke (2 seats, cap 12): 1.5 s a new grade, expert-band bots about 6 s a deal-seat; the `net-t4.34` stand-in (τ 4.34, near uniform) leaves coverage near 0 at any cap, so 90 % will not be reached in that band. Jobs (cpu, from the big2-2 worktree's `_core.pyd`, rebuilt 2026-11-28 18:32: do not rebuild it while they run): 444 pilot (100 deal-seats, cap 80, `runs/p6_branches/pilot/trees.jsonl`), 445 pilot report (`runs/p6_branches/pilot/report.md`), 446 full run at cap 40 (after 444; resumable, a later job with a larger `-Cap` in a new `-Out` reproduces the same order), 447 full report.
  - Then (a later run, once 445 has ended): copy the pilot table into `docs/study-results/mistakes.md` §4 and fix the cap (if not 40, cancel 446/447 and re-queue at the chosen cap); once 447 has ended: every band's coverage and counts into §4, check every tree validates (`validate_tree`) and 2,046 lines, tick.
  - Done 2026-11-29 (slot 1): pilot table and cap 40 in `docs/study-results/mistakes.md` §4 (mean coverage 31 / 45 / 54 % at caps 20 / 40 / 80; 90 % is out of reach, 3 % of pilot seats). Full run: 2,046 trees, 126,563 nodes, all pass `validate_tree`; mean coverage 45 % (bands 50-57 %, `net-t4.34` 7 %). Tree file `runs/p6_branches/full/trees.jsonl` (big2-2 worktree, copied to big2-workers). Jobs 444-447.

- [x] **Task 51: PUCT beyond 2,000 simulations: where the gain flattens** (sonnet) `[parallel-ok]` (beside earlier phases)
  - STOPPED 2026-11-29 on Brian's word: job 427 (16,000 simulations, ABAB half) and 428 (report) cancelled. Results kept: 2,000 +0.34, 4,000 +0.28 [0.00, +0.55], 8,000 +0.12 [-0.20, +0.41]; more simulations do not help. (Brian, 2026-11-29: "first of all, we already know the puct fails our task. Second of all, we already see that increasing the simulations does to yield better result. Please stop the task at once and re-evaluate solutions to properly solve the problem.")
  - Why: Brian, 2026-11-28: "please also try puct2000+, no need test time, I just want to see when is diminishing return". Task 39's confirm (job 413) gave over the raw hour-24 network: puct200 +0.11 [-0.06, +0.28], puct500 +0.18, puct1000 +0.17, puct2000 +0.34 [+0.10, +0.57] points a deal (2,000 deals, 1+3 and ABAB).
  - What: the same measure and spec as Task 39's finalists (`experiments/expert_search_budget.py`, `puct:net=...,c_puct=2.5,belief=rules`, against the raw network, 2,000 deals, 1+3 and ABAB, paired, seed as Task 39) at 4,000, 8,000 and 16,000 simulations; add 32,000 only if 16,000 still beats 8,000 by more than its 95 % range. No phone or Node timing (Brian); report the native median ms a move from the run itself only. Queue as cpu jobs (8 threads, CPUs 4-19), one per setting, each after the previous so the smaller results come first. Use the import setup Task 47 fixed (the big2-p6budget snapshot) so `_core` matches.
  - Done when: a table in `docs/study-results/expert-search-budget.md` (new section "Beyond 2,000") with puct200 to puct16000 (or 32000): gain over the raw network with 95 % range, both lineups, native ms a move, and gain per doubling of simulations; one chart PNG (gain against simulations, log scale, ranges as bars), readable on a phone; one line naming where the gain stops rising beyond noise; queue ids written here.
  - Notes: estimate from job 413 (about 9 h at 8 threads for 2,000 deals each of puct200-2000 plus k3-n256): puct4000 about 4 h, 8000 about 7 h, 16000 about 14 h at 8 threads. If Task 39's report job (415) is still queued, do not touch it.
  - Built 2026-11-28 (slot 1): `experiments/expert_search_budget.py` stages `beyond --simulations N` (same spec, seed and 2,000 deals as the confirm; cache `runs/p6_budget/beyond/`) and `beyond-report` (table + chart `runs/p6_budget/beyond/table.md`, `beyond.png`); `expert_search_budget_job.ps1 -Stage beyond -Simulations N`. Queue (cpu, 8 threads, each after the previous): 425 puct4000, 426 puct8000 (after 425), 427 puct16000 (after 426), 428 beyond-report (after 427). ms a move is the run's own mean wall time a move. The table already matches job 413 for puct200-2000. Then (a later run): add a puct32000 job only if puct16000 beats puct8000 by more than its 95 % range (rerun `beyond-report` after); copy `table.md` and `beyond.png` into `docs/study-results/expert-search-budget.md` as section "Beyond 2,000" with the one-line verdict where the gain stops rising beyond noise; tick.

- [x] **Task 52: the PUCT exploration weight (c_puct): does the search use its scores?** (opus) `[parallel-ok]` (beside earlier phases)
  - Why: Brian, 2026-11-28, "yes" to the orchestrator's proposal: at 32,000 simulations on his deal (hk-games `data/dev.db` deal_logs id 23, first decision, read-only) PUCT still picked the flush 3s 6s 7s 8s Js in 10/10 runs (58 % of visits, mean score -0.50) although his straight 3h 4c 5c 6s 2d scored +0.28 (17 % of visits). Orchestrator's reading (inferred from `crates/search/src/puct.rs`, untested): utilities are scores divided by the game's largest possible score, so a 0.8-point lead is a few hundredths, while `c_puct` 2.5 (sized for utilities in [-1, 1]) lets the prior term dominate; visits then follow the network prior (74 % for the flush) whatever the scores say. Scripts from that check: `C:\Users\brian\AppData\Local\Temp\claude\af14292d534b5825\abb9ef4f-736c-4b0f-b872-8249dc30abbb\scratchpad\puct-flush\` (run.py, pos.py, db.py).
  - What: (1) confirm or refute the reading: print the root's Q (in utility units) and the prior term c·P·sqrt(N)/(1+n) for the top 4 moves at 32,000 simulations. (2) The hand: c_puct 0.1, 0.25, 0.5, 1 and 2.5 at 2,000 and 8,000 simulations, 10 runs each: picked x/10, visit share, mean score. (3) The match: the best one or two weights (by the hand and by (1); if (1) refutes the reading, say so and stop after (2) with an inbox line) at 2,000 simulations against the raw hour-24 network, the same measure as Task 39's finalists (2,000 deals, 1+3 and ABAB, paired, seed as Task 39), as cpu queue jobs (8 threads, CPUs 4-19). Compare with puct2000 at c_puct 2.5 (+0.34 [+0.10, +0.57]). If a weight wins clearly, add one line: should Task 51's 4,000-16,000 runs be redone at that weight (do not cancel them).
  - Done when: a section "Exploration weight" in `docs/study-results/expert-search-budget.md` with (1), the hand table and the match rows with 95 % ranges; queue ids written here. Report in under 120 words.
  - Notes: no phone timing (Brian, Task 51). The hand runs are seconds each (32,000 simulations about 3.5 s on one thread); the matches about 2 h each at 8 threads (estimate from job 413). Use the import setup of Task 47 (big2-p6budget snapshot) with the hour-24 network.
  - Built 2026-11-28 (slot 1): `experiments/puct_exploration.py` (`root`, `hand`; position in `experiments/data/hkgames_deal23.json`), stage `cpuct --c-puct W [--simulations N]` in `experiments/expert_search_budget.py` / `expert_search_budget_job.ps1 -Stage cpuct -CPuct W`. (1) confirms the reading: at 32,000 simulations Q spans 0.005 (a 0.76-point lead) while the prior term spans 0.008, and the top four moves sit level at Q + term 0.0126. (2) no weight picks the straight (flush 10/10 at 0.25-2.5, 7-8/10 at 0.1, which starts to wander); the two moves are within noise (SD about 9 points a simulation). Both in `docs/study-results/expert-search-budget.md` "Exploration weight". (3) queued, cpu, 8 threads: 429 puct2000 c 0.25, 430 puct2000 c 0.5 (results `runs/p6_budget/cpuct/puct2000-c<W>/results_2000.json`; `jobq.ps1 log 429`).
  - Then (a later run, once 429 and 430 have ended): fill the match rows (gain [95 %], 1+3, ABAB) in "Exploration weight", compare with c 2.5 (+0.34 [+0.10, +0.57]), add the one line on whether Task 51's 4,000-16,000 runs should be redone at the winning weight (only if a weight wins clearly), report in under 120 words, tick.
  - Done 2026-11-28 (slot 1): jobs 429/430 ended. Gain over the raw network at puct2000: c 0.5 -0.84 [-1.19, -0.49], c 0.25 -1.35 [-1.72, -0.98], both lineups negative, against +0.34 [+0.10, +0.57] at c 2.5. c_puct stays 2.5; Task 51's runs need not be redone. Rows and reading in `docs/study-results/expert-search-budget.md` "Exploration weight".
- [x] **Task 53: B3-02, is Q♥ really 12.5 points worse than J♣? An exact check** (opus) `[parallel-ok]` (beside earlier phases) (checkpoint)
  - Why: Brian, 2026-11-29: "we already went over it and there is no way playing Qh costs that much, and it possibly might as well be the best move". The puct2000 regrade (`runs/p6_mistakes/review36-regraded.json`, B3-02: seat 0, turn 41, after Ts) gives J♣ 0 (EV -13.66), pass 7.56, Q♥ 12.55 (EV -26.20), `exact: false`. On 27 Nov the 19.0 figure came from a uniform belief, and the explanation given then made no sense to Brian.
  - What: (1) Perfect information: with every hand as dealt (source `big2-mnet-t1-5574300040-41`), solve the rest of the deal exactly for J♣, Q♥ and pass (each player maximises their own settlement score, state.rs outcome(); write down the tie rule) and print seat 0's score and the principal line for each. (2) Seat 0's view: the same exact solve over ALL 4,620 hidden-hand deals consistent with the history (the other seats hold 6, 3 and 2 of the 11 unseen cards: 11!/(6!3!2!) = 4,620; Brian, 2026-11-29, asked how many there are), averaged three ways: uniformly; weighted by the net belief; and (the main answer) weighted by the likelihood of the history: the game was played by the net at temperature 1 in every seat, so each deal's weight is the product, over every earlier decision by the three other seats, of the probability that same policy gives the move actually played with that deal's cards (Brian, 2026-11-29: "you should be able to check if the combination should make sense"); report how many deals carry 90 % of that weight; mean and 95 % range per move. (3) If either (1) or (2) puts Q♥ within 2 points of J♣ or ahead, find why the puct2000 grade differs (net belief, per-move root, the 12-card endgame cut-off, the c_puct finding of Task 52) and say whether other review puzzles share the cause. Plain words for every line: which cards each player holds after the move, who goes out, how many cards are left.
  - Done when: `docs/study-results/b3-02-exact.md` holds the three answers with the lines; one inbox entry for Brian stating the numbers per move and whether the grade stands. No grade or puzzle is changed until Brian answers. Report in under 150 words.
  - Result (slot 1, 2026-11-29): Q♥ is 1 point better. Exact, every hand open: J♣ -40, Q♥ -39, pass -46; history-weighted over the 4,620 deals (99.96 % of weight solved): -40.0 / -39.0 / -46.0. Uniform (random 100-deal sample) -14.9 ± 2.7 for Q♥ vs J♣, matching uniform PUCT. Cause: belief net puts A♠ with seat 3 at 7 %, the history makes it certain. Queue job 449 (cpu, `jobq.ps1 log 449`) solves all 4,620 for exact uniform and belief rows in `runs/p6_b302/report.md`; a later run may paste them into `docs/study-results/b3-02-exact.md` §2. Inbox entry added. No paid API spend.
- [x] **Task 54: late in the deal, where the answer can be computed exactly, does the bot pick the right move and give the right EV?** (opus) `[parallel-ok]` (beside earlier phases) needs: Task 53 (job 450 done 2026-11-29; copy the 13-16 rows from `runs/p6_endgame/report.md` in the big2-2 worktree, inbox entry, tick))
  - Why: Brian, 2026-11-29: "well, can we please check if situations with certainty, the bot is getting the right move / EV or not?" The idea (Brian): if the EV is near perfect when few cards are left, training can carry that accuracy back to earlier positions; first measure how right it is there today.
  - What: reuse Task 53's exact solver and its history-likelihood weighting. Take decisions from net-t1 self-play games (the same source as the review puzzles; different deals from them), 300 per band of cards left in all four hands: up to 12, 13-16, 17-20 (more bands only if solving stays under ~1 minute a position). Truth for each: the exact value of every legal move from the mover's view, averaged over all hidden-hand deals consistent with the history, weighted by the likelihood of the history under the playing policy; also the perfect-information value with the real hands. Compare against: (a) the raw network (its top move; its value head's EV), (b) puct2000 as grading runs it (its pick; its EV per move).
  - Report per band and per bot: % of decisions where it picks an exactly-best move (ties count); mean points lost against the best; EV error (mean and mean absolute, in points) against the exact value; the 5 worst positions with their plays in plain words. Also how long one exact position takes per band (this feeds a training-cost estimate).
  - Done when: `docs/study-results/endgame-accuracy.md` holds the table and the timing; one inbox entry for Brian with the headline (per band: right-move %, EV error) and what it means for training on exact endgames. No grade, puzzle or network changes. Report in under 150 words.
  - Scope (orchestrator's call, 2026-11-29; Brian: "Taking this much resource is unrealistic", CPU full): bands up to 12 and 13-16 only (13-16: exact head within 60 s plus a paired importance-sampled tail of 30 deals, with its 95 % range); 17-20 reported as timing and cost per position only.
  - Progress (slot 2, 2026-11-29): up to 12 done in-session (300 positions, 40 s): network right move 87.7 %, loss 0.14, EV error +0.02 (abs 0.96); puct2000 92.3 %, 0.07, +0.07 (abs 0.71). 17-20 cost table from a 6-position pilot (4-45 s a deal, 0.04-100 CPU-h a position). All in `docs/study-results/endgame-accuracy.md`. Then (later run): when job 450 ends, `python experiments/endgame_accuracy.py report` (the job runs it), copy the 13-16 rows of `runs/p6_endgame/report.md` and its timing into the study doc §1-§2, add the inbox entry (headline per band and what it means for training on exact endgames), tick.
- [x] **Task 55: certain spots only: on the Task 54 positions where every hidden split agrees, does the bot pick the right move and give the right EV?** (opus) `[parallel-ok]` (beside earlier phases) needs: Task 54
  - Why: Brian, 2026-11-29, on testing only the spots where the answer is certain: "so for scenarios where the best move is the same in every possible split, is it possible to test if the model gives correct answer and correct EV?", then "sure, go ahead" (to: a task on the Task 54 positions). A face-up solve is exact only when the hidden cards cannot change the answer; Task 54's averages mix certain and uncertain spots.
  - What: take Task 54's 300 positions with up to 12 cards left (`runs/p6_endgame/` in the big2-2 worktree; 13-16 too where every split was solved, not the sampled tail). For each, solve every split of the hidden cards consistent with the history face up (Task 53's solver; all four players hold cards until the first goes out). Sort each position into: (A) move-certain: the same move (or tie set) is best in every split; (B) move-and-score certain: also every legal move's final score for the mover is the same in every split, so its EV is exact with no weighting; (C) the rest. Report per class and per bot (raw network; puct2000 as grading runs it): count, % right move (A and B), points lost, and in B only the EV error (mean and mean absolute) against the exact score. List up to 5 B positions where a bot errs, in plain words (who holds what after the move, who goes out).
  - Done when: a section "Certain spots" in `docs/study-results/endgame-accuracy.md` with the per-class table; one inbox entry for Brian with the headline (how many spots are certain; right-move % and EV error there). No grade, puzzle or network changes. CPU queue jobs at most 8 threads on CPUs 4-19 if over ~30 min. Report in under 120 words.
- [x] **Task 56: weigh hidden deals by the history in the PUCT grader, and test it against the exact answers** (opus) `[parallel-ok]` (beside earlier phases) (checkpoint) needs: Task 54 (done 2026-11-29: §5 of endgame-accuracy.md, inbox entry)
  - Why: B3-02 and Task 55 show that the error comes from the guess of the hidden cards, not from the search. The belief network reads only the last 12 actions (`crates/big2/src/features.rs:49`, HISTORY_LEN 12) and gave seat 3 the A-spade at 7 % when the history made it certain. Research (Fable, 2026-11-29, `C:\Users\brian\.orchestrator\out\ev-research.md`, step 1) recommends replacing it with the history rule: each possible deal of the hidden cards weighs the product, over every earlier move by the other seats, of the probability the playing policy gives the move actually played with that deal's cards (Task 53's weighting, `seat_log_lik` in the Task 54 example). Brian, 2026-11-29: "Go ahead" (to: add the test task).
  - What: (1) join the history weighting to the PUCT-2000 grader as a belief option (`belief="history"`; reuse `Belief`/`PolicyModel` and `seat_log_lik`), sampling deals by that weight wherever listing every deal is too slow. (2) Rerun Task 54's 600 positions (12 or fewer and 13-16 cards) and B3-02 with it, against the exact answers already computed. Report per band, and separately for Task 55's classes (best move the same in every split vs not): right-move %, points lost, EV error (mean and mean absolute), beside today's `belief="net"` rows. B3-02: Q-heart minus J-club with its 95 % range. Also the time per graded decision.
  - Done when: a section "History weighting" in `docs/study-results/endgame-accuracy.md` with the table; pass if, where the split matters, the right-move rate rises clearly above today's 80 % and B3-02 puts Q-heart within 2 points of J-club; one inbox entry for Brian with the headline and whether to do step 2 (offline regrade, 35-50 thread-hours). No grade, puzzle or network changes. Queue jobs at most 8 threads on CPUs 4-19 if over ~30 min. Report in under 150 words.

- [x] **Task 57: history search against PUCT-2000, head to head** (opus) `[parallel-ok]` (beside earlier phases) needs: Task 56
  - Why: Task 56 measured accuracy on single positions only; the points one gains over the other in play were never measured. Orchestrator's estimate from Task 56's loss rows: about 0.04-0.06 points per late-game decision. Brian, 2026-11-29, asked "how does it compete, as in the EV between the two", then "yes" (to: set up a head-to-head match).
  - What: a match between PUCT-2000 with `belief="history"` (Task 56) and PUCT-2000 with today's `belief="net"`, everything else as grading runs it (2,000 simulations, c_puct 2.5, exact endgame at 12 or fewer hidden cards). Each plays its own move with one search (build the history weights once per decision, not once per option). Duplicate deals with seats rotated, both 1+3 and ABAB lineups, the project's match rules (last-card duty on), seed 7. Play 200 deals first, then size the run so the 95 % range on points per deal is at most ±0.3 if that fits in ~40 thread-hours; otherwise stop there and report the range reached.
  - Done when: a section "Head to head" in `docs/study-results/endgame-accuracy.md`: points per deal for history search minus PUCT-2000 with its 95 % range, per lineup and pooled; win rate; seconds per move for each; also the gain split by cards left (17+, 13-16, 12 or fewer) if the match logs allow it. One inbox entry for Brian with the headline. No grade, puzzle or network changes. Queue jobs at most 8 threads on CPUs 4-19. Report in under 150 words.
  - Status (slot 1, 2026-11-29): driver `experiments/history_h2h.py` (+ `history_h2h_job.ps1`, stage `auto`: 200 deals a lineup, sizes to pooled ±0.3 within 40 thread-h, plays on, writes `runs/p6_history_h2h/results.json` and the table in the log). Smoke: history 0.6-0.8 s a move, belief net 0.07-0.10 s; ~1-2 thread-min a deal. Cpu job 459 (`jobq.ps1 log 459`). Then: `history_h2h.py report` for the table; split by cards left is not in the harness logs (per-deal scores only), say so; section "Head to head", inbox entry, tick.
  - CHANGE 2026-11-29 (Brian: "extend the current match to more deals please", then "no need to run AAAB", "AAAB is 1+3", "so only need 1 lineup"): job 459 ended (625 deals a lineup: 1+3 +0.32 [-0.11, +0.73], ABAB -0.19 [-0.62, +0.24], pooled +0.07 [-0.26, +0.36]); the orchestrator cancelled its both-lineup extension (461, 462). Now: add a lineup option to `experiments/history_h2h.py` (`play`, `report`; default both, unchanged), extend ABAB ONLY to as many deals as about 25 thread-hours allow (measure from 459's ABAB time; about 1,700-1,900 deals a lineup), then report. The section's headline is ABAB alone with its 95 % range; keep 459's 1+3 row (625 deals) in the table, marked as not extended; no pooled headline.
  - Status (slot 1, 2026-11-29 17:00): `--lineup {1+3,ABAB,both}` added to `play` and `report` (default both, output unchanged; the pooled row now only prints when the lineups have equal deal counts). 459's ABAB: 14.6 thread-h agent time for 625 deals (0.0233 thread-h a deal), so 25 thread-h is ~1,075 more: ABAB to 1,700 deals. Cpu job 463 (`jobq.ps1 log 463`; play ABAB 1,700, resumes from the 625 cached), then job 464 (`jobq.ps1 log 464`; `report --lineup both`: 1+3 625 and ABAB 1,700 rows, no pooled; `runs/p6_history_h2h/results.json`). Then: section "Head to head" (ABAB headline, 1+3 row marked not extended, split by cards left not in the logs), inbox entry, tick.
  - CHANGE 2026-11-29 (Brian: "actually stop the history vs puct, and replace with history vs 24hr"): the orchestrator cancelled the ABAB extension (463, 464) after about 6 minutes; history vs PUCT-2000 stays at job 459's 625 deals a lineup (1+3 +0.32 [-0.11, +0.73], ABAB -0.19 [-0.62, +0.24]) and is reported as is. NEW MATCH: history search (same setting as 459's candidate) against the raw hour-24 network (`selfplay-h24.pknn`, its prior's top move, no search; the "raw network" of Task 39). ABAB only (Brian: "so only need 1 lineup"), duplicate deals, seed 7: 200 deals first, then size to a 95 % range of at most +-0.25 within about 25 thread-hours (orchestrator's call). Add an opponent option to `experiments/history_h2h.py` rather than changing its default; output in its own folder. Done when: the "Head to head" section shows both matches (history vs PUCT-2000 at 625 deals; history vs raw network, headline) beside Task 39's PUCT-2000 vs raw network (+0.34 [+0.10, +0.57], belief=rules); one inbox entry for Brian.
  - Status (slot 1, 2026-11-29 17:30): `--opponent {net,raw}` added to `experiments/history_h2h.py` (default `net`, output unchanged; `raw` = Task 39's `netsearch:net=selfplay-h24.pknn,k=1,n=1,depth=0`, folder `runs/p6_history_h2h_raw/`, target +-0.25, cap 25 thread-h, one lineup sized on its own range). Smoke (4 deals): history 0.79 s a move, raw 0.00; ~1.2 thread-min a deal, so the cap allows ~1,200 deals (Task 39's ABAB spread suggests +-0.25 needs ~3,700: expect to stop at the cap, ~+-0.45). Cpu job 465 (`jobq.ps1 log 465`; `-Stage auto -Lineup ABAB -Opponent raw`: 200 deals, size, play on, table in the log, `runs/p6_history_h2h_raw/results.json`). Section 6 "Head to head" of `docs/study-results/endgame-accuracy.md` already holds 459's table and Task 39's row (stray block d625-650 from cancelled 463 moved to `runs/p6_history_h2h/cancelled-463/`). Then: add job 465's row and headline to section 6, inbox entry, tick.
  - Done (slot 1, 2026-11-29): job 465 ended at the 25 thread-h cap (1,200 ABAB deals, 18.4 thread-h; +-0.25 would need ~4,100): history search vs raw network +0.78 [+0.30, +1.25], win rate 25.2 % / 24.8 %, 0.65 s a move. Beside 459 (ABAB -0.19, 1+3 +0.32, both ranges across zero) and Task 39 (ABAB +0.41 [+0.07, +0.75]). `docs/study-results/endgame-accuracy.md` §6, inbox entry (default: information only).
- [x] **Task 58: train the hour-24 network's EV heads to match history search** (opus) `[parallel-ok]` (beside earlier phases) (checkpoint) needs: Task 56
  - Why: the network's cards-left heads (its EV estimate, PUCT's leaf value) learn in self-play from each deal's single real ending (`python/big2/rl/selfplay.py`, `dist_weight` 0.1), with no luck removal. Brian, 2026-11-29: "its preference for the best move still the same way, based on its matches performance, but the EV estimation or the cards left estimation based on how closely it matches the history search method", then "yes, let's go".
  - What: (1) Labels: about 200,000 non-forced decisions from hour-24 self-play deals, spread over cards left (early, middle, 17-20, 13-16, 12 or fewer), different deals from Task 54's positions. Label each with PUCT-2000 `belief="history"` (Task 56; same settings as grading): its EV of the position and, if the search can report it, its expected cards left per seat. (2) Fine-tune only the cards-left heads of `selfplay-h24` toward those labels (loss on the implied EV, plus the cards-left distributions if labelled); freeze the shared layers and the policy head, so the raw network's move choice is unchanged. Hold out 10 % of labels. (3) Test against the exact answers on Task 54's 600 positions: network-only EV error (mean, mean absolute) per band and per Task 55 class, old heads vs new; then PUCT-2000 `belief="history"` with the new heads vs the old: right-move %, points lost, EV error. Note where old plays beyond the network's 12-action history make the gap (B3-02 among them).
  - Done when: a section "EV heads from history search" in `docs/study-results/endgame-accuracy.md` with those tables; a check that the raw network's top move is identical on all 600 positions; the new network saved beside the old (`runs/p6_net/`, not replacing it); one inbox entry for Brian with the headline and whether to use it. No grade, puzzle or app changes. Labelling at most ~40 thread-hours: cpu queue jobs, at most 8 threads, CPUs 4-19 (the gpu lane is mahjong's until job 448 ends). Report in under 150 words.
  - Status (slot 1, 2026-11-29): driver `experiments/ev_heads.py` (+ `ev_heads_job.ps1`, stage `all`): 40,000 net-t1 deals (new seeds), 40,000 decisions a band (early 37-52, middle 21-36, 17-20, 13-16, up to 12), one PUCT-2000 history search a decision (Task 56's settings, 256 candidate deals; one search per move would cost 3-8x the cap), capped at 38 thread-h (~0.36 s a label in the smoke, so ~20 thread-h). The search reports no per-seat cards left, so labels are EV only (exact endgame moves, else moves with >= 20 visits, weighed by visits). Trains only the 56 distribution rows of the head's last Linear (orchestrator's option 1), KL pull to the old distributions, 10 % of deals held out; saves `runs/p6_net/selfplay-h24-evh.pt/.pknn`; tests network-only and Task 56's grader on the 600 positions; `runs/p6_evheads/report.md`. Smoke: old rows reproduce Task 54/56, top move identical 600/600. Cpu job 460 (`jobq.ps1 log 460`). Then: copy `report.md` into a section "EV heads from history search" in `docs/study-results/endgame-accuracy.md`, inbox entry (headline, use it or not), tick.
  - Done (slot 1, 2026-11-29): job 460 ended (labels 29.8 thread-h). Held-out error vs history labels 3.51 → 2.63, but vs exact on the 600 positions no gain (EV abs error up to 12: 0.96 / 0.96; 13-16: 1.61 old / 1.69 new); the history grader is unchanged to two decimals; top move identical 600/600. `docs/study-results/endgame-accuracy.md` §7, inbox entry (default: keep the old network).

- [x] **Task 59: continue Big 2 self-play past hour 24 on the GPU once mahjong's training ends** (sonnet) `[parallel-ok]` (beside earlier phases)
  - ENDED EARLY (orchestrator, 2026-12-01): stopped at hour 40 on Brian's word, "stop the currently running training and replace one with the new rule for 包贏 rule if no 頂大" (decision 0015). Job 474 (h44) cancelled; 475-489 and 496-503 skipped by the dispatcher. Training continues under the 包 rule in Task 65. The h28-h40 results (h2h, vs expert) stay as recorded under the old rules.
  - Why: Brian, 2026-11-29: "Continue to train Big2 after mahjong done training so GPU not idling". Mahjong's long run kept improving slowly (hour 56 beat hour 24 by +0.82 ± 0.27 a hand); Big 2's run stopped at hour 24 with hour 24 vs hour 8 at +0.25 / +0.38, ranges including zero (`docs/study-results/selfplay-luck.md`).
  - What: resume `runs/selfplay_luck` from its latest checkpoint with Task 36's settings unchanged (`experiments/selfplay_luck_job.ps1 -Stage train -Hours N`, 4-hour gpu jobs, hourly checkpoints), the first one queued `-After 448` (mahjong job 448 hk-luckless, ends about 02:20 on 30 Nov). Train to hour 72 (orchestrator's call, as mahjong; Brian may stop or extend it). If `stop.json` blocks training, set it aside for this run, without deleting it. After each 4-hour job, a cpu job (at most 8 threads) plays the new snapshot against the one 4 hours earlier and against hour 24: networks only, ABAB, duplicate deals, seed 7, 2,000 deals (orchestrator's call: one lineup, as Brian chose for Task 57). Extend `-Stage h2h` with an option rather than changing its default.
  - Done when: hourly checkpoints to hour 72; a table in `docs/study-results/selfplay-luck.md` (a section "Past hour 24") with every snapshot vs the one 4 hours earlier and vs hour 24, each with its 95 % range; one inbox entry for Brian with the headline (is hour 72 above hour 24 beyond noise). Queue jobs only; never run training outside the queue; mahjong jobs keep priority.
  - Status (slot 1, 2026-11-29): code done: `selfplay_luck.py` MAX_HOURS 24 -> 72; `h2h` takes `--against H..` and `--lineups`, job script `-Against 36,24 -Lineups ABAB -Deals 2000` (results to `h2h/hNN_vs_hMM/results_2000_ABAB.json`, `table_h2h.md`). stop.json says go on (stop false), so left alone. Queued: gpu train jobs 466 (hour 28, `-After 448`), 468, 470, ... 488 (hour 72), each after the previous train; cpu h2h jobs 467, 469, ... 489 (hour N vs N-4 and vs 24; hour 28 vs 24 only), each after its train. Check: `jobq.ps1 status`, `jobq.ps1 log 466`. Then: section "Past hour 24" in `docs/study-results/selfplay-luck.md` from `runs/selfplay_luck/table_h2h.md`, inbox entry, tick.
  - ALSO 2026-11-30 (Brian: "can you also benchmark against old expert bot for the new checkpoints?"): orchestrator queued jobs 492-503, `-Stage eval -Hours N` for hours 28-72 (vs `expert` ISMCTS-10,000, 1,000 deals a lineup, as hours 0-24), each after its training job; add the rows to the results table with the head-to-head rows. The h2h check jobs 471-489 had `-Against` unquoted (job 469 failed, re-run as 491); quoted 2026-11-30.

- [x] **Task 60: make history search cheap: weights carried from move to move, and weighed ahead of the decision** (opus) `[parallel-ok]` (beside earlier phases) (checkpoint) needs: Task 57
  - Why: history search plays +0.78 [+0.30, +1.25] a deal above the raw network (Task 57) and cuts the EV error 3-7 times (Task 56), but costs 0.57-0.88 s a move against 0.08-0.12 s for PUCT-2000; the cost is the weighing of the hidden deals, not the search (0.33 s median at 13-16 cards, `docs/study-results/endgame-accuracy.md` §5-6). A network cannot learn the weighting (Fable research 2026-11-29, `C:\Users\brian\.orchestrator\out\ev-embed-research.md`, option 7). Brian, 2026-11-29: "make history search cheap first".
  - What: (1) Incremental weights: keep each seat's candidate deals and their log-weights across moves; each new opponent action multiplies in one more policy probability (zero when illegal) instead of replaying the whole history; when too few candidates keep weight (effective sample size below a threshold you set and justify), top up with fresh deals consistent with the history and weigh only those in full. Identical results to today's `belief="history"` where every deal is listed (test). (2) Weigh ahead: an API so the weights can be updated while the opponents play (between the player's turns), so the decision itself starts from ready weights; in the app engine (`crates/app-api`), behind a flag, existing keys unchanged. (3) Measure: time a move, today vs incremental vs incremental + ahead (PC native, and Node/WASM as the phone stand-in, as Task 39 timed), per band of cards left; accuracy on Task 54's 600 positions and B3-02 must match §5 within noise.
  - Done when: a section "Cheap history search" in `docs/study-results/endgame-accuracy.md` with the time table and the accuracy check; tests for (1) pass; one inbox entry for Brian with the headline (seconds a move on the phone stand-in) and whether to switch hints and reviews to it. No grade, puzzle or app default changes. Queue jobs at most 8 threads; no GPU (Task 59 trains on it).
  - Status (slot 1, 2026-11-30): (1) and (3) built and measured, §8 of `docs/study-results/endgame-accuracy.md`, tests pass, inbox entry written. Not built: the app-api flag in (2). The app engine runs no policy network or PUCT, so the weigh-ahead call has nothing to feed there yet (the orchestrator could not be reached). It is built in `big2_big2::history` and pybind `HistoryWeights.prepare`. The inbox entry asks where hints and reviews should run; tick once Brian answers (option (c): tick as is; (a): a follow-up task wires app-api).

- [x] **Task 61: history search for many cards left: replace low-weight deals with variations of high-weight ones until enough carry weight** (opus) `[parallel-ok]` (beside earlier phases) (checkpoint) needs: Task 60
  - Why: above 16 cards history search samples 2,048 deals blind to the play history, and only a few keep real weight (effective sample size about 3 in one Task 60 measurement, `docs/study-results/endgame-accuracy.md` §8), so the EV rests on a handful of deals; at 13-16 it lists ~2,000 deals (median) and pays for all of them. Brian, 2026-11-30: "yes but you don't need to solve all deals"; "for many cards left, should keep replacing those low weight with new ones higher weight until it's reasonably good enough"; then "yes" (to: add it to the Big 2 plan as a task and start it).
  - What: (1) Resample-move on top of Task 60's carried weights (`big2_big2::history`): drop deals with near-zero weight, replace them with variations of high-weight deals (copy, then swap a few cards between opponents, keeping hand sizes and every known card legal), weigh the new deals against the history, repeat until the effective sample size reaches a target (you set and justify it, e.g. 100 of 2,048) or a time cap. Optionally the hour-24 network's guess of the hidden hands as the sampler for fresh deals; report both. (2) Use it at 13-16 cards in place of the full listing, and at 17+ in place of blind sampling. (3) Measure per band (13-16, 17-20, 21+): time a move (PC native and Node/WASM as the phone stand-in, as Task 60 did), effective sample size, and EV error against Task 54's exact answers at 13-16 (vs full listing); at 17+ (no exact answers) the run-to-run spread of the EV and of the best move over 5 seeds, vs today's blind sampling at equal time.
  - Done when: a section "Resampled history search" in `docs/study-results/endgame-accuracy.md` with the time, ESS, accuracy and stability tables; tests for (1) (deals stay legal; identical to full listing when every deal is kept); one inbox entry for Brian with the headline (EV error and seconds a move at 13-16 and 17+, against today). No grade, puzzle or app default changes. Queue jobs at most 8 threads; no GPU (Task 59 trains on it).
  - Status (slot 1, 2026-11-30): built and measured, §9 of `docs/study-results/endgame-accuracy.md`; Rust and Python tests pass; inbox entry written. 13-16: EV abs error 0.56 (listing 0.60), right move 86.0 % (86.7 %); 17+: EV sd over 5 seeds 0.12 / 0.41 (blind 0.24 / 1.31); move carried + ahead PC 0.10 / 0.37 / 0.67 s, phone stand-in 1.2 / 2.6 / 12.4 s. Not done: the optional network sampler (the hour-24 network has no hidden-hands output). No defaults changed. ~11 thread-hours run directly, no GPU, no paid API spend.

- [x] **Task 70 (dropped): one shared grading package for Big 2, Mahjong and Dou Dizhu (review rec 1)** (opus) `[parallel-ok]` (beside earlier phases (taken: slot 1, 2026-12-04 16:27)
  - Dropped: Brian, 2026-12-04: "Then can duplicate modules, they are slightly different anyways". Each game keeps its own grading code.
  - Why: Brian, 2026-12-04, on the Fable review (`orchestrator-session\reviews\2026-12-04-fable-review.md`): "If implement all changes, how would you arrange and in what order? You may pause all tasks in the queue" / "Please work as concurrently as possible to not waste time". Rec 1: `python/big2/teach/grading` (1,669 lines), hk-mahjong-lab's `python/mahjong/teach/grading` (1,686) and doudizhu's `python/ddzbot/grading` (1,528) are 98-100 % the same after renaming, and already differ (Dou Dizhu lacks `chess.py`, the 2 Dec scale).
  - What: a small public Python package `game-grading` (its own repo under bpy13; big2 is public already, so the code is public today) with the game-neutral code and its tests; each game keeps only its adapter. Pin by git tag in each `environment.yml`. Move big2 onto it first (behaviour unchanged: same grades on the existing tests and puzzle set). Then add one request task each in hk-mahjong-lab and doudizhu (through their -orch checkouts) to move onto it, Dou Dizhu also gaining `chess.py`. Add a shared test file of inputs and expected numbers that thirteen-cards' Rust port can also run (one request task there). Do not touch running queue jobs (they use frozen copies).
  - Done when: package repo with tests and a tag; big2 on it, full test suite green, grades unchanged; three request tasks added; pushed.
