//! The calls of `docs/engine-interface.md` §3, over the Big Two engine.
//!
//! [`Api`] holds the running games by `game_id`. Every call takes and returns
//! JSON strings; see `README.md` for the shapes. Errors come back as
//! `{"api": 0, "error": {"code": "error.*", "detail": "..."}}`.

use crate::reasons::{contrast_reasons, position_reasons, solver_reasons};
use crate::review_ev::{
    grade as review_grade, percent, review_ev, run_job, Calls, Job, JobResult, Part, Piece,
    ReviewEv, ReviewQueue, Settings as ReviewSettings, Source,
};
use crate::shapes::{
    action_from_json, action_to_json, cards_to_json, current_play_to_json, hands_from_json, round2,
    rules_from_json, rules_to_json, variants_meta, ActionJson, ApiError, ApiResult,
    CurrentPlayJson, Event, GameConfig, PositionJson, Reason, StartJson, TurnJson, API_VERSION,
};
use crate::solver::{
    bot_move, grade_for, judge, loss_of, Judgement, EVALUATED_VISITS, LEVELS, REFERENCE_SIMULATIONS,
};
use big2_big2::belief_net::BeliefNet;
use big2_big2::{Action, RuleSet, Scoring, State, NUM_PLAYERS};
use big2_games::Game;
use big2_search::MoveStats;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;
use serde::Serialize;
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Duration;
use web_time::Instant;

/// Bot levels, weakest first by rating (`GameMeta.bot_levels`); what each plays is
/// [`crate::solver::LEVELS`].
pub const BOT_LEVELS: [&str; 11] = [
    "random", "novice", "beginner", "easy", "casual", "medium", "skilled", "strong", "hard",
    "master", "expert",
];

/// Seed salt shared by hint, review and grade, so they judge a decision alike.
const REFERENCE_SALT: u64 = 0xA1;

/// Where a game started: a full deal, or a mid-game position (a drill).
#[derive(Clone, Debug)]
enum Start {
    Deal([u64; NUM_PLAYERS]),
    Position {
        hands: [u64; NUM_PLAYERS],
        current: usize,
        current_play: Option<(usize, u64)>,
    },
}

impl Start {
    fn state(&self, rules: RuleSet) -> ApiResult<State> {
        match self {
            Start::Deal(hands) => State::from_hands(rules, *hands),
            Start::Position {
                hands,
                current,
                current_play,
            } => State::from_position(rules, *hands, *current, *current_play),
        }
        .map_err(|e| ApiError::new("error.bad_position", e))
    }
}

/// One game: its start, its current state, and the settings the app gave it.
#[derive(Clone, Debug)]
struct GameEntry {
    start: Start,
    state: State,
    seed: u64,
    human_seats: Vec<usize>,
    /// Index in the history where each trick began (the first is 0).
    trick_starts: Vec<usize>,
}

impl GameEntry {
    /// Applies a legal action, keeping `trick_starts` in step.
    fn apply(&mut self, action: Action) {
        self.state.apply(action);
        // Everyone else passed: the next action opens a new trick.
        if self.state.current_play().is_none() && !self.state.is_terminal() {
            self.trick_starts.push(self.state.history().len());
        }
    }

    /// Replays `history` from the start (each turn is validated).
    fn replay(&mut self, history: &[TurnJson]) -> ApiResult<()> {
        for (i, turn) in history.iter().enumerate() {
            let Some(player) = self.state.current_player() else {
                return Err(ApiError::new(
                    "error.bad_position",
                    format!("history continues after the deal ended (turn {i})"),
                ));
            };
            if turn.player != player {
                return Err(ApiError::new(
                    "error.bad_position",
                    format!(
                        "turn {i}: player {} acted but player {player} was to move",
                        turn.player
                    ),
                ));
            }
            let action = action_from_json(&self.state, &turn.action).map_err(|e| {
                ApiError::new("error.bad_position", format!("turn {i}: {}", e.detail))
            })?;
            self.apply(action);
        }
        Ok(())
    }

    fn history_json(&self) -> Vec<TurnJson> {
        self.state
            .history()
            .iter()
            .map(|t| TurnJson {
                player: t.player as usize,
                action: action_to_json(t.action),
            })
            .collect()
    }

    /// The states before each decision of `seat`, with the history index of each.
    fn decisions_of(&self, seat: usize) -> ApiResult<Vec<(usize, State, Action)>> {
        let mut s = self.start.state(*self.state.rules())?;
        let mut out = Vec::new();
        for (i, t) in self.state.history().iter().enumerate() {
            if t.player as usize == seat {
                out.push((i, s.clone(), t.action));
            }
            s.apply(t.action);
        }
        Ok(out)
    }

    /// A seed for the decision at this point of the game: the same position always
    /// draws the same numbers, so a restored game continues exactly as the original
    /// would have.
    fn decision_seed(&self, salt: u64) -> u64 {
        self.decision_seed_at(self.state.history().len(), salt)
    }

    /// `decision_seed` for the decision at history index `turn` (review uses it,
    /// so a reviewed decision and a hint or grade at that point draw the same numbers).
    fn decision_seed_at(&self, turn: usize, salt: u64) -> u64 {
        self.seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(turn as u64)
            .wrapping_mul(0xD1B5_4A32_D192_ED03)
            .wrapping_add(salt)
    }
}

/// The engine as the app sees it: games by id, JSON in and out.
#[derive(Default, Debug)]
pub struct Api {
    games: HashMap<String, GameEntry>,
    next_id: u64,
    /// The belief network once the app has loaded it ([`Api::load_belief`]).
    belief: Option<Arc<BeliefNet>>,
    /// The deal's review queue ([`Api::review_queue_start`]) and each decision's
    /// position text, which its jobs carry to the workers.
    review_queue: Option<(ReviewQueue, Vec<Value>)>,
}

/// Serializes a successful result with `"api": 0`, or the error.
fn respond(result: ApiResult<Value>) -> String {
    let mut v = match result {
        Ok(v) => v,
        Err(e) => e.to_json(),
    };
    if let Value::Object(m) = &mut v {
        m.insert("api".into(), json!(API_VERSION));
    }
    v.to_string()
}

fn parse_json<T: serde::de::DeserializeOwned>(what: &str, text: &str) -> ApiResult<T> {
    serde_json::from_str(text).map_err(|e| ApiError::new("error.bad_json", format!("{what}: {e}")))
}

fn check_seat(seat: usize) -> ApiResult<()> {
    if seat < NUM_PLAYERS {
        Ok(())
    } else {
        Err(ApiError::new("error.bad_seat", format!("no seat {seat}")))
    }
}

fn budget(ms: u32) -> Option<Duration> {
    (ms > 0).then(|| Duration::from_millis(u64::from(ms)))
}

fn deadline(start: Instant, ms: u32) -> Option<Instant> {
    budget(ms).map(|b| start + b)
}

fn elapsed_ms(start: Instant) -> u64 {
    start.elapsed().as_millis() as u64
}

fn to_value<T: Serialize>(t: &T) -> Value {
    serde_json::to_value(t).expect("our shapes always serialize")
}

impl Api {
    pub fn new() -> Api {
        Api::default()
    }

    // -- the calls ------------------------------------------------------------

    /// `GameMeta` (§4).
    pub fn meta(&self) -> String {
        respond(Ok(json!({
            "game": "big2",
            "seats": [NUM_PLAYERS, NUM_PLAYERS],
            "variants": variants_meta(),
            "bot_levels": BOT_LEVELS,
            "has_hint": true,
            "has_review": true,
            "has_grade": true,
        })))
    }

    /// Deals a new game from `GameConfig` JSON; returns `{game_id}`.
    pub fn new_game(&mut self, config: &str) -> String {
        respond(self.new_game_inner(config))
    }

    fn new_game_inner(&mut self, config: &str) -> ApiResult<Value> {
        let cfg: GameConfig = parse_json("config", config)?;
        if cfg.seats != NUM_PLAYERS {
            return Err(ApiError::new(
                "error.bad_config",
                format!("big2 is played by {NUM_PLAYERS} seats, not {}", cfg.seats),
            ));
        }
        for &s in &cfg.human_seats {
            check_seat(s)?;
        }
        let rules = rules_from_json(cfg.variants.as_ref())?;
        let mut rng = ChaCha8Rng::seed_from_u64(cfg.seed);
        let state = State::new_deal(rules, &mut rng);
        let entry = GameEntry {
            start: Start::Deal(state.hands()),
            state,
            seed: cfg.seed,
            human_seats: cfg.human_seats,
            trick_starts: vec![0],
        };
        let id = self.register(entry);
        Ok(json!({ "game_id": id }))
    }

    fn register(&mut self, entry: GameEntry) -> String {
        self.next_id += 1;
        let id = format!("g{}", self.next_id);
        self.games.insert(id.clone(), entry);
        id
    }

    fn game(&self, game_id: &str) -> ApiResult<&GameEntry> {
        self.games
            .get(game_id)
            .ok_or_else(|| ApiError::new("error.unknown_game", format!("no game {game_id:?}")))
    }

    fn game_mut(&mut self, game_id: &str) -> ApiResult<&mut GameEntry> {
        self.games
            .get_mut(game_id)
            .ok_or_else(|| ApiError::new("error.unknown_game", format!("no game {game_id:?}")))
    }

    /// `SeatView`: what `seat` may see.
    pub fn view(&self, game_id: &str, seat: usize) -> String {
        respond((|| {
            check_seat(seat)?;
            Ok(seat_view(game_id, self.game(game_id)?, seat))
        })())
    }

    /// `{actions: [Action]}` for the seat to act (empty once the deal is over).
    pub fn legal_actions(&self, game_id: &str) -> String {
        respond((|| {
            let g = self.game(game_id)?;
            let actions: Vec<ActionJson> = g
                .state
                .legal_actions_vec()
                .into_iter()
                .map(action_to_json)
                .collect();
            Ok(json!({ "actions": actions, "seat": g.state.current_player() }))
        })())
    }

    /// Applies an `Action` for the seat to act; returns `{events, view}` where
    /// `view` is for the seat that acted.
    pub fn apply(&mut self, game_id: &str, action: &str) -> String {
        respond(self.apply_inner(game_id, action))
    }

    fn apply_inner(&mut self, game_id: &str, action: &str) -> ApiResult<Value> {
        let a: ActionJson = parse_json("action", action)?;
        let g = self.game_mut(game_id)?;
        let seat = g
            .state
            .current_player()
            .ok_or_else(|| ApiError::new("error.game_over", "the deal is already over"))?;
        let act = action_from_json(&g.state, &a)?;
        let events = apply_with_events(g, act);
        Ok(json!({ "events": events, "view": seat_view(game_id, g, seat) }))
    }

    /// The bot's move for the seat to act, at `level`, within `budget_ms`.
    /// The move is not applied; call `apply` with it.
    pub fn bot_action(&self, game_id: &str, level: &str, budget_ms: u32) -> String {
        respond(self.bot_action_inner(game_id, level, budget_ms))
    }

    fn bot_action_inner(&self, game_id: &str, level: &str, budget_ms: u32) -> ApiResult<Value> {
        let g = self.game(game_id)?;
        let legal = g.state.legal_actions_vec();
        if legal.is_empty() {
            return Err(ApiError::new("error.game_over", "the deal is already over"));
        }
        let unknown = || {
            ApiError::new(
                "error.unknown_level",
                format!("unknown bot level {level:?}"),
            )
        };
        let what = crate::solver::level(level).ok_or_else(unknown)?;
        // the level's place in LEVELS, not in BOT_LEVELS: it never moves
        let level_index = LEVELS
            .iter()
            .position(|(l, _)| *l == level)
            .ok_or_else(unknown)? as u64;
        let start = Instant::now();
        let action = bot_move(
            &g.state,
            &legal,
            what,
            budget(budget_ms),
            g.decision_seed(level_index),
        );
        let mut v = to_value(&action_to_json(action));
        v["budget_used_ms"] = json!(elapsed_ms(start));
        Ok(v)
    }

    /// Loads the belief network (`models/big2-belief.pknn`, the bytes of the file) so
    /// hint, review and grade weigh the hidden cards by the play history. Until then
    /// they use the rules alone. Returns `{}` or `error.bad_network`.
    pub fn load_belief(&mut self, bytes: &[u8]) -> String {
        respond(match BeliefNet::from_bytes(bytes) {
            Ok(net) => {
                self.belief = Some(Arc::new(net));
                Ok(json!({}))
            }
            Err(e) => Err(ApiError::new("error.bad_network", e)),
        })
    }

    /// Whether [`Api::load_belief`] has succeeded.
    pub fn has_belief(&self) -> bool {
        self.belief.is_some()
    }

    /// `Hint` (§5) for `seat`, who must be the player to act.
    pub fn hint(&self, game_id: &str, seat: usize, budget_ms: u32) -> String {
        respond(self.hint_inner(game_id, seat, budget_ms, REFERENCE_SIMULATIONS))
    }

    /// [`Api::hint`] with an explicit simulation count (for measurements).
    pub fn hint_with_iterations(
        &self,
        game_id: &str,
        seat: usize,
        budget_ms: u32,
        iterations: u64,
    ) -> String {
        respond(self.hint_inner(game_id, seat, budget_ms, iterations))
    }

    fn hint_inner(
        &self,
        game_id: &str,
        seat: usize,
        budget_ms: u32,
        iterations: u64,
    ) -> ApiResult<Value> {
        check_seat(seat)?;
        let g = self.game(game_id)?;
        must_be_to_move(&g.state, seat)?;
        let start = Instant::now();
        let j = judge(
            &g.state,
            None,
            iterations,
            deadline(start, budget_ms),
            g.decision_seed(REFERENCE_SALT),
            self.belief.as_deref(),
        );
        let legal = g.state.legal_actions_vec();
        // A searched move below the first is listed only with enough visits for its score
        // to mean something (Task 75: 12-18 points off under 30, 0.00 when never tried).
        // The exact endgame's scores are exact at any count.
        let moves: Vec<Value> = j
            .analysis
            .moves
            .iter()
            .enumerate()
            .filter(|(i, m)| *i == 0 || j.exact || m.visits >= EVALUATED_VISITS)
            .take(3)
            .map(|(_, m)| move_json(&g.state, &legal, m, &j))
            .collect();
        Ok(json!({
            "seat": seat,
            "moves": moves,
            "simulations": j.analysis.simulations,
            "trivial": j.trivial,
            "quality": quality(&j),
            "budget_used_ms": elapsed_ms(start),
        }))
    }

    /// One `ReviewItem` (§5): the decision at history index `turn`, with the whole
    /// `budget_ms`. The app reviews a deal one decision at a time with this call (in
    /// the background, as the deal goes), so it can stop between decisions.
    pub fn review_decision(&self, game_id: &str, turn: usize, budget_ms: u32) -> String {
        respond((|| {
            let g = self.game(game_id)?;
            let start = Instant::now();
            let mut s = g.start.state(*g.state.rules())?;
            let history = g.state.history();
            let Some(t) = history.get(turn) else {
                return Err(ApiError::new(
                    "error.bad_turn",
                    format!("no turn {turn}: the history has {} actions", history.len()),
                ));
            };
            for h in &history[..turn] {
                s.apply(h.action);
            }
            let mut item = self.review_item(g, turn, &s, t.action, deadline(start, budget_ms));
            item["budget_used_ms"] = json!(elapsed_ms(start));
            Ok(item)
        })())
    }

    /// The review of one decision: the state before it and the move played.
    fn review_item(
        &self,
        g: &GameEntry,
        turn: usize,
        state: &State,
        played: Action,
        deadline: Option<Instant>,
    ) -> Value {
        let j = judge(
            state,
            Some(played),
            REFERENCE_SIMULATIONS,
            deadline,
            g.decision_seed_at(turn, REFERENCE_SALT),
            self.belief.as_deref(),
        );
        let mut item = judgement_json(state, played, &j);
        item["turn"] = json!(turn);
        item["player"] = json!(state.current_player());
        item
    }

    /// `{items: [ReviewItem]}` (§5): one item per decision `seat` has made so far,
    /// forced moves included (they carry `reason.forced` and no search).
    pub fn review(&self, game_id: &str, seat: usize, budget_ms: u32) -> String {
        respond(self.review_inner(game_id, seat, budget_ms))
    }

    fn review_inner(&self, game_id: &str, seat: usize, budget_ms: u32) -> ApiResult<Value> {
        check_seat(seat)?;
        let g = self.game(game_id)?;
        let start = Instant::now();
        let deadline = budget(budget_ms).map(|b| start + b);
        let decisions = g.decisions_of(seat)?;
        let mut open = decisions
            .iter()
            .filter(|(_, s, _)| s.legal_actions_vec().len() > 1)
            .count() as u32;
        let mut items = Vec::with_capacity(decisions.len());
        for (turn, state, played) in &decisions {
            // Share the remaining time equally among the decisions still to review.
            let forced = state.legal_actions_vec().len() == 1;
            let item_deadline = deadline.filter(|_| !forced).map(|d| {
                let left = d.saturating_duration_since(Instant::now());
                Instant::now() + left / open.max(1)
            });
            if !forced {
                open -= 1;
            }
            items.push(self.review_item(g, *turn, state, *played, item_deadline));
        }
        Ok(json!({
            "seat": seat,
            "items": items,
            "budget_used_ms": elapsed_ms(start),
        }))
    }

    /// `Grade` (§6): how `action` compares with the solver's best move in
    /// `position`, for the player to act there.
    pub fn grade(&self, position: &str, action: &str, budget_ms: u32) -> String {
        respond(grade_inner(
            position,
            action,
            budget_ms,
            self.belief.as_deref(),
        ))
    }

    /// `ReviewEv` (plan Task 78): `action` in `position` against the best-EV move, by
    /// play-outs on hidden hands that agree with the play so far
    /// ([`crate::review_ev`]). `options` is JSON (`""` or `{}` for the defaults):
    /// `candidates` (a list of `Action`; else the bot's three first choices), `hands`,
    /// `chains`, `spacing`, `burn_in`, `seed`. `budget_ms` (0 = none) stops the work
    /// early: under 64 hands the answer is the bot's liking (source `network`).
    pub fn review_ev(&self, position: &str, action: &str, options: &str, budget_ms: u32) -> String {
        respond(review_ev_inner(position, action, options, budget_ms))
    }

    /// Starts the deal's review queue (plan Task 79; [`ReviewQueue`]), dropping any
    /// earlier one. `options` as [`Api::review_ev`]'s (`hands`, `chains`, `spacing`,
    /// `burn_in`; `chains` is the number of pieces a walked decision is cut into), plus
    /// `carry` (default true): a decision's walk chains carry on from the same seat's
    /// earlier decision. Returns the settings in force.
    pub fn review_queue_start(&mut self, options: &str) -> String {
        respond((|| {
            let o = review_options(options)?;
            let settings = settings_from(&o)?;
            let carry = o.carry.unwrap_or(true);
            self.review_queue = Some((ReviewQueue::new(settings, carry), Vec::new()));
            Ok(json!({
                "hands": settings.hands, "chains": settings.chains, "spacing": settings.spacing,
                "burn_in": settings.burn_in, "carry": carry,
            }))
        })())
    }

    /// Adds the decision `position` where the human played `action` to the queue,
    /// once the move is known. Returns `{item, source, left}`: `source` is `forced`
    /// (reviewed at once), `list` or `walk`; `left` counts decisions not reviewed yet.
    pub fn review_queue_push(&mut self, position: &str, action: &str) -> String {
        respond((|| {
            let g = entry_from_position(position)?;
            if g.state.current_player().is_none() {
                return Err(ApiError::new(
                    "error.game_over",
                    "the position is a finished deal",
                ));
            }
            let a: ActionJson = parse_json("action", action)?;
            let played = action_from_json(&g.state, &a)?;
            let seed = g.decision_seed(REVIEW_EV_SALT);
            let pos: Value = parse_json("position", position)?;
            let (q, positions) = self.queue_mut()?;
            let i = q.push(&crate::solver::network(), g.state, played, None, seed);
            positions.push(pos);
            let source = match &q.items[i].review {
                Some(_) => "forced",
                None if crate::review_ev::uses_list(&q.items[i].state, &q.settings) => "list",
                None => "walk",
            };
            Ok(json!({ "item": i, "source": source, "left": q.left() }))
        })())
    }

    /// The next job for a worker, oldest decision first: `{job}` with a job for
    /// [`Api::review_job`], or `{job: null}` when nothing can start now (all handed
    /// out, or a carried chain waits for its earlier piece). Also `left`.
    pub fn review_queue_next(&mut self) -> String {
        respond((|| {
            let (q, positions) = self.queue_mut()?;
            let job = q.next_job().map(|j| {
                let it = &q.items[j.item];
                job_json(&j, &positions[j.item], it, &q.settings)
            });
            Ok(json!({ "job": job, "left": q.left() }))
        })())
    }

    /// A worker's whole task: runs one job from [`Api::review_queue_next`] (any
    /// `Api`, no queue needed) and returns the result for [`Api::review_queue_done`].
    pub fn review_job(&self, job: &str) -> String {
        respond(review_job_inner(job))
    }

    /// Takes a worker's result. Returns `{finished, left}`: `finished` when it
    /// completed its decision's review.
    pub fn review_queue_done(&mut self, result: &str) -> String {
        respond((|| {
            let r: Value = parse_json("result", result)?;
            let (job, res) = result_from_json(&r)?;
            let (q, _) = self.queue_mut()?;
            if job.item >= q.items.len() {
                return Err(ApiError::new(
                    "error.bad_options",
                    "no such queued decision",
                ));
            }
            let finished = q.done(&crate::solver::network(), &job, res);
            Ok(json!({ "finished": finished, "left": q.left() }))
        })())
    }

    /// The queue's reviews in the order the decisions were pushed (`null` while one is
    /// still running), `left`, and each decision's network calls (`weigh`, `play`,
    /// with how many walk chains started from a carried hand).
    pub fn review_queue_status(&self) -> String {
        respond((|| {
            let Some((q, _)) = &self.review_queue else {
                return Err(ApiError::new(
                    "error.bad_options",
                    "no review queue started",
                ));
            };
            let reviews: Vec<Value> = q
                .items
                .iter()
                .map(|it| {
                    let calls = it.parts().fold(
                        Calls {
                            weigh: it.list_calls,
                            play: 0,
                        },
                        |c, p| Calls {
                            weigh: c.weigh + p.calls.weigh,
                            play: c.play + p.calls.play,
                        },
                    );
                    let carried = it.parts().filter(|p| p.carried).count();
                    json!({
                        "review": it.review.as_ref().map(|r| review_json(r, &it.state)),
                        "calls": { "weigh": calls.weigh, "play": calls.play },
                        "carried": carried,
                    })
                })
                .collect();
            Ok(json!({ "left": q.left(), "items": reviews }))
        })())
    }

    fn queue_mut(&mut self) -> ApiResult<(&mut ReviewQueue, &mut Vec<Value>)> {
        self.review_queue
            .as_mut()
            .map(|(q, p)| (q, p))
            .ok_or_else(|| ApiError::new("error.bad_options", "no review queue started"))
    }

    /// `Position`: the whole hidden state, enough to `restore` an identical game.
    pub fn snapshot(&self, game_id: &str) -> String {
        respond(self.game(game_id).map(|g| to_value(&position_json(g))))
    }

    /// Rebuilds a game from a `Position`; returns `{game_id}`.
    pub fn restore(&mut self, position: &str) -> String {
        respond((|| {
            let entry = entry_from_position(position)?;
            let id = self.register(entry);
            Ok(json!({ "game_id": id }))
        })())
    }

    /// Forgets a game. Dropping an unknown id is not an error.
    pub fn drop_game(&mut self, game_id: &str) -> String {
        self.games.remove(game_id);
        respond(Ok(json!({})))
    }

    /// Number of games held (for tests).
    pub fn len(&self) -> usize {
        self.games.len()
    }

    pub fn is_empty(&self) -> bool {
        self.games.is_empty()
    }
}

fn must_be_to_move(state: &State, seat: usize) -> ApiResult<()> {
    match state.current_player() {
        None => Err(ApiError::new("error.game_over", "the deal is already over")),
        Some(p) if p == seat => Ok(()),
        Some(p) => Err(ApiError::new(
            "error.not_your_turn",
            format!("seat {seat} asked but seat {p} is to move"),
        )),
    }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

/// One hint move with its numbers and reasons.
fn move_json(state: &State, legal: &[Action], m: &MoveStats<Action>, j: &Judgement) -> Value {
    let analysis = &j.analysis;
    let best = &analysis.moves[0];
    let mut reasons = position_reasons(state, m.action, legal);
    reasons.extend(solver_reasons(m, best, analysis.moves.get(1)));
    reasons.extend(contrast_reasons(state, m.action, best.action).0);
    let hand = state.hand(analysis.player);
    let (loss, loss_se) = loss_of(best, m);
    json!({
        "action": action_to_json(m.action),
        "score": round2(m.mean_score),
        "win_rate": round3(m.win_rate),
        "loss": round2(loss),
        "loss_se": round2(loss_se),
        "numbers": {
            "cards_left_after": hand.count_ones() - m.action.cards().count_ones(),
            "visits": m.visits,
            "share": round3(m.visits as f64 / analysis.simulations.max(1) as f64),
            "score_ci95": round2(m.score_ci95),
            "win_ci95": round3(m.win_ci95),
        },
        "reasons": reasons,
    })
}

/// Applies `action` and reports what happened.
fn apply_with_events(g: &mut GameEntry, action: Action) -> Vec<Event> {
    let player = g.state.current_player().expect("checked by the caller");
    g.apply(action);
    let mut events = vec![match action {
        Action::Pass => Event::Pass { player },
        Action::Play(_) => Event::Play {
            player,
            action: action_to_json(action),
            cards_left: g.state.hand_sizes()[player],
        },
    }];
    if let Some(winner) = g.state.winner() {
        let outcome = g.state.outcome().expect("finished deal");
        events.push(Event::DealOver {
            winner,
            scores: outcome.scores,
            penalties: g.state.penalties().to_vec(),
        });
    } else if g.state.current_play().is_none() {
        events.push(Event::TrickWon {
            player: g.state.current_player().expect("not over"),
        });
    }
    events
}

/// What `seat` may see of the game.
fn seat_view(game_id: &str, g: &GameEntry, seat: usize) -> Value {
    let s = &g.state;
    let over = s.is_terminal();
    let history = g.history_json();
    let trick_start = *g.trick_starts.last().unwrap_or(&0);
    let your_turn = s.current_player() == Some(seat);
    let legal_actions = if your_turn {
        s.legal_actions_vec()
    } else {
        Vec::new()
    };
    // The last-card warning (rules §7.3): per legal action, would it leave this seat
    // owing 包 if the one-card next player goes out on their next turn?
    let liability_risk: Vec<bool> = legal_actions.iter().map(|a| s.liability_risk(a)).collect();
    let legal: Vec<ActionJson> = legal_actions.into_iter().map(action_to_json).collect();
    let outcome = s.outcome();
    json!({
        "game_id": game_id,
        "seat": seat,
        "rules": rules_to_json(s.rules()),
        "seed": g.seed,
        "human_seats": g.human_seats,
        "hand": cards_to_json(s.hand(seat)),
        "hand_sizes": s.hand_sizes(),
        "current_player": s.current_player(),
        "your_turn": your_turn,
        "is_opening": s.is_opening(),
        "current_play": current_play_to_json(s),
        "trick": history[trick_start..].to_vec(),
        "history": history,
        "trick_starts": g.trick_starts,
        "legal": legal,
        "liability_risk": liability_risk,
        "locked_out": s.locked_out(),
        "over": over,
        "winner": s.winner(),
        "scores": outcome.map(|o| o.scores),
        "liable": s.liable(),
        "penalties": over.then(|| s.penalties()),
        "final_hands": over.then(|| s.hands().iter().map(|&h| cards_to_json(h)).collect::<Vec<_>>()),
        "initial_hands": match (&g.start, over) {
            (Start::Deal(hands), true) => Some(hands.iter().map(|&h| cards_to_json(h)).collect::<Vec<_>>()),
            _ => None,
        },
    })
}

fn position_json(g: &GameEntry) -> PositionJson {
    let s = &g.state;
    let (initial_hands, start) = match &g.start {
        Start::Deal(hands) => (
            Some(hands.iter().map(|&h| cards_to_json(h)).collect()),
            None,
        ),
        Start::Position {
            hands,
            current,
            current_play,
        } => (
            None,
            Some(StartJson {
                hands: hands.iter().map(|&h| cards_to_json(h)).collect(),
                current_player: *current,
                current_play: current_play.map(|(p, c)| CurrentPlayJson {
                    player: p,
                    cards: cards_to_json(c),
                    combo: None,
                }),
            }),
        ),
    };
    PositionJson {
        api: API_VERSION,
        game: "big2".into(),
        rules: Some(rules_to_json(s.rules())),
        seed: g.seed,
        human_seats: g.human_seats.clone(),
        initial_hands,
        start,
        history: g.history_json(),
        hands: s.hands().iter().map(|&h| cards_to_json(h)).collect(),
        current_player: s.current_player(),
        current_play: current_play_to_json(s),
        trick_starts: g.trick_starts.clone(),
        winner: s.winner(),
    }
}

/// The game state a `Position` JSON describes (start plus history replayed),
/// for tools that explain stored positions (drills, examples) without a search.
pub fn state_from_position(position: &str) -> ApiResult<State> {
    entry_from_position(position).map(|g| g.state)
}

fn entry_from_position(position: &str) -> ApiResult<GameEntry> {
    let p: PositionJson = parse_json("position", position)?;
    if p.game != "big2" {
        return Err(ApiError::new(
            "error.bad_position",
            format!("this engine plays big2, not {:?}", p.game),
        ));
    }
    for &s in &p.human_seats {
        check_seat(s)?;
    }
    let rules = rules_from_json(p.rules.as_ref())?;
    let start = match (&p.initial_hands, &p.start) {
        (Some(hands), None) => Start::Deal(hands_from_json(hands)?),
        (None, Some(st)) => {
            check_seat(st.current_player)?;
            let current_play = match &st.current_play {
                None => None,
                Some(cp) => {
                    check_seat(cp.player)?;
                    Some((cp.player, crate::shapes::cards_from_json(&cp.cards)?))
                }
            };
            Start::Position {
                hands: hands_from_json(&st.hands)?,
                current: st.current_player,
                current_play,
            }
        }
        _ => {
            return Err(ApiError::new(
                "error.bad_position",
                "a position has exactly one of initial_hands and start",
            ))
        }
    };
    let state = start.state(rules)?;
    let mut entry = GameEntry {
        start,
        state,
        seed: p.seed,
        human_seats: p.human_seats,
        trick_starts: vec![0],
    };
    entry.replay(&p.history)?;
    Ok(entry)
}

fn grade_inner(
    position: &str,
    action: &str,
    budget_ms: u32,
    belief: Option<&BeliefNet>,
) -> ApiResult<Value> {
    let start = Instant::now();
    let g = entry_from_position(position)?;
    let a: ActionJson = parse_json("action", action)?;
    let seat = g
        .state
        .current_player()
        .ok_or_else(|| ApiError::new("error.game_over", "the position is a finished deal"))?;
    let played = action_from_json(&g.state, &a)?;
    let j = judge(
        &g.state,
        Some(played),
        REFERENCE_SIMULATIONS,
        deadline(start, budget_ms),
        g.decision_seed(REFERENCE_SALT),
        belief,
    );
    let mut v = judgement_json(&g.state, played, &j);
    v["seat"] = json!(seat);
    v["budget_used_ms"] = json!(elapsed_ms(start));
    Ok(v)
}

/// The options of [`Api::review_ev`]; a missing field takes [`ReviewSettings`]' default.
#[derive(serde::Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct ReviewEvOptions {
    candidates: Option<Vec<ActionJson>>,
    hands: Option<usize>,
    chains: Option<usize>,
    spacing: Option<usize>,
    burn_in: Option<usize>,
    seed: Option<u64>,
    /// The queue only ([`Api::review_queue_start`]).
    carry: Option<bool>,
}

fn review_options(options: &str) -> ApiResult<ReviewEvOptions> {
    if options.trim().is_empty() {
        Ok(ReviewEvOptions::default())
    } else {
        parse_json("options", options)
    }
}

fn settings_from(o: &ReviewEvOptions) -> ApiResult<ReviewSettings> {
    let d = ReviewSettings::default();
    let settings = ReviewSettings {
        hands: o.hands.unwrap_or(d.hands),
        chains: o.chains.unwrap_or(d.chains),
        spacing: o.spacing.unwrap_or(d.spacing),
        burn_in: o.burn_in.unwrap_or(d.burn_in),
        ..d
    };
    if settings.hands == 0 || settings.chains == 0 || settings.spacing == 0 {
        return Err(ApiError::new(
            "error.bad_options",
            "hands, chains and spacing must be above 0",
        ));
    }
    Ok(settings)
}

/// The review's JSON (without `budget_used_ms`).
fn review_json(r: &ReviewEv, state: &State) -> Value {
    let scoring = state.rules().scoring;
    let played = r.moves[r.played].0;
    let moves: Vec<Value> = r
        .moves
        .iter()
        .map(|&(m, ev)| {
            let gap = ev.map(|e| r.moves[r.best].1.unwrap_or(e) - e);
            json!({
                "action": action_to_json(m),
                "ev": ev.map(round2),
                "percent": gap.map_or(100.0, |g| (percent(g, scoring) * 10.0).round() / 10.0),
            })
        })
        .collect();
    json!({
        "seat": state.current_player(),
        "played": action_to_json(played),
        "best": action_to_json(r.moves[r.best].0),
        "gap": round2(r.gap),
        "percent": (percent(r.gap, scoring) * 10.0).round() / 10.0,
        "grade": review_grade(r, scoring),
        "source": r.source.name(),
        "hands": r.hands,
        "trivial": (r.source == Source::Forced).then_some("forced"),
        "moves": moves,
    })
}

/// A queue job as JSON: everything a worker needs, the position included. Seeds are
/// strings (JavaScript numbers hold 53 bits); hands are card masks (52 bits).
fn job_json(j: &Job, position: &Value, it: &crate::review_ev::Item, s: &ReviewSettings) -> Value {
    let mut v = json!({
        "item": j.item,
        "piece": j.piece,
        "position": position,
        "moves": it.moves.iter().map(|&m| action_to_json(m)).collect::<Vec<_>>(),
        "seed": it.seed.to_string(),
        "options": {
            "hands": s.hands, "chains": s.chains, "spacing": s.spacing, "burn_in": s.burn_in,
        },
    });
    match &j.what {
        Piece::List => v["kind"] = json!("list"),
        Piece::Slice(deals) => {
            v["kind"] = json!("slice");
            v["deals"] = deals_json(deals);
        }
        Piece::Chain { chain, kept } => {
            v["kind"] = json!("chain");
            v["chain"] = json!(chain);
            v["kept"] = json!(kept);
        }
    }
    v
}

fn deals_json(deals: &[(crate::review_ev::Hands, f64)]) -> Value {
    json!(deals
        .iter()
        .map(|(h, p)| json!([h[0], h[1], h[2], h[3], p]))
        .collect::<Vec<_>>())
}

fn deals_from_json(v: &Value) -> ApiResult<Vec<(crate::review_ev::Hands, f64)>> {
    let bad = || ApiError::new("error.bad_options", "deals: a list of [mask x 4, weight]");
    v.as_array()
        .ok_or_else(bad)?
        .iter()
        .map(|d| {
            let a = d
                .as_array()
                .filter(|a| a.len() == NUM_PLAYERS + 1)
                .ok_or_else(bad)?;
            let mut h = [0u64; NUM_PLAYERS];
            for (q, x) in h.iter_mut().enumerate() {
                *x = a[q].as_u64().ok_or_else(bad)?;
            }
            Ok((h, a[NUM_PLAYERS].as_f64().ok_or_else(bad)?))
        })
        .collect()
}

fn hands_mask_from_json(v: &Value) -> ApiResult<Option<crate::review_ev::Hands>> {
    if v.is_null() {
        return Ok(None);
    }
    let bad = || ApiError::new("error.bad_options", "kept: four card masks");
    let a = v
        .as_array()
        .filter(|a| a.len() == NUM_PLAYERS)
        .ok_or_else(bad)?;
    let mut h = [0u64; NUM_PLAYERS];
    for (q, x) in h.iter_mut().enumerate() {
        *x = a[q].as_u64().ok_or_else(bad)?;
    }
    Ok(Some(h))
}

fn piece_from_json(v: &Value) -> ApiResult<Piece> {
    match v["kind"].as_str() {
        Some("list") => Ok(Piece::List),
        Some("slice") => Ok(Piece::Slice(deals_from_json(&v["deals"])?)),
        Some("chain") => Ok(Piece::Chain {
            chain: v["chain"]
                .as_u64()
                .ok_or_else(|| ApiError::new("error.bad_options", "chain: a number"))?
                as usize,
            kept: hands_mask_from_json(&v["kept"])?,
        }),
        _ => Err(ApiError::new(
            "error.bad_options",
            "kind: list, slice or chain",
        )),
    }
}

fn review_job_inner(job: &str) -> ApiResult<Value> {
    let start = Instant::now();
    let v: Value = parse_json("job", job)?;
    let g = entry_from_position(&v["position"].to_string())?;
    if g.state.current_player().is_none() {
        return Err(ApiError::new(
            "error.game_over",
            "the position is a finished deal",
        ));
    }
    let moves: Vec<Action> = v["moves"]
        .as_array()
        .ok_or_else(|| ApiError::new("error.bad_options", "moves: a list of Action"))?
        .iter()
        .map(|m| {
            let a: ActionJson = serde_json::from_value(m.clone())
                .map_err(|e| ApiError::new("error.bad_action", e.to_string()))?;
            action_from_json(&g.state, &a)
        })
        .collect::<ApiResult<_>>()?;
    let seed: u64 = v["seed"]
        .as_str()
        .and_then(|s| s.parse().ok())
        .ok_or_else(|| ApiError::new("error.bad_options", "seed: a number as a string"))?;
    let settings = settings_from(
        &serde_json::from_value(v["options"].clone())
            .map_err(|e| ApiError::new("error.bad_options", e.to_string()))?,
    )?;
    let what = piece_from_json(&v)?;
    let r = run_job(
        &crate::solver::network(),
        &g.state,
        &moves,
        &settings,
        seed,
        &what,
    );
    let mut out = json!({ "item": v["item"], "piece": v["piece"], "kind": v["kind"] });
    match r {
        JobResult::Listed(deals, calls) => {
            out["deals"] = deals_json(&deals);
            out["calls"] = json!({ "weigh": calls, "play": 0 });
        }
        JobResult::Part(p) => {
            out["part"] = json!({
                "sum": p.sum, "weight": p.weight, "hands": p.hands, "end": p.end,
                "carried": p.carried,
            });
            out["calls"] = json!({ "weigh": p.calls.weigh, "play": p.calls.play });
        }
        JobResult::Failed => out["failed"] = json!(true),
    }
    out["ms"] = json!(start.elapsed().as_secs_f64() * 1e3);
    Ok(out)
}

/// A worker's result back into the job it answers (the piece itself is not needed).
fn result_from_json(r: &Value) -> ApiResult<(Job, JobResult)> {
    let bad = |w: &str| ApiError::new("error.bad_options", format!("result: {w}"));
    let job = Job {
        item: r["item"].as_u64().ok_or_else(|| bad("item"))? as usize,
        piece: r["piece"].as_u64().ok_or_else(|| bad("piece"))? as usize,
        what: Piece::List,
    };
    let res = if r["failed"].as_bool() == Some(true) {
        JobResult::Failed
    } else if r["kind"] == "list" {
        let calls = r["calls"]["weigh"].as_u64().ok_or_else(|| bad("calls"))?;
        JobResult::Listed(deals_from_json(&r["deals"])?, calls)
    } else {
        let p = &r["part"];
        JobResult::Part(Part {
            sum: p["sum"]
                .as_array()
                .ok_or_else(|| bad("sum"))?
                .iter()
                .map(|x| x.as_f64().ok_or_else(|| bad("sum")))
                .collect::<ApiResult<_>>()?,
            weight: p["weight"].as_f64().ok_or_else(|| bad("weight"))?,
            hands: p["hands"].as_u64().ok_or_else(|| bad("hands"))? as usize,
            end: hands_mask_from_json(&p["end"])?,
            carried: p["carried"].as_bool().unwrap_or(false),
            calls: Calls {
                weigh: r["calls"]["weigh"].as_u64().unwrap_or(0),
                play: r["calls"]["play"].as_u64().unwrap_or(0),
            },
        })
    };
    Ok((job, res))
}

/// Seed salt of the review's walks.
const REVIEW_EV_SALT: u64 = 0xE7;

fn review_ev_inner(
    position: &str,
    action: &str,
    options: &str,
    budget_ms: u32,
) -> ApiResult<Value> {
    let start = Instant::now();
    let g = entry_from_position(position)?;
    let a: ActionJson = parse_json("action", action)?;
    let o = review_options(options)?;
    if g.state.current_player().is_none() {
        return Err(ApiError::new(
            "error.game_over",
            "the position is a finished deal",
        ));
    }
    let played = action_from_json(&g.state, &a)?;
    let list: Option<Vec<Action>> = o
        .candidates
        .as_ref()
        .map(|c| c.iter().map(|m| action_from_json(&g.state, m)).collect())
        .transpose()?;
    let settings = settings_from(&o)?;
    let seed = o.seed.unwrap_or_else(|| g.decision_seed(REVIEW_EV_SALT));
    let end = deadline(start, budget_ms);
    let r = review_ev(
        &crate::solver::network(),
        &g.state,
        played,
        list.as_deref(),
        &settings,
        seed,
        &mut |_| end.is_some_and(|e| Instant::now() >= e),
    );
    let mut out = review_json(&r, &g.state);
    out["budget_used_ms"] = json!(elapsed_ms(start));
    Ok(out)
}
/// `quality` of a hint, review item or grade: the reference answered (`exact`: by the
/// exact endgame), the budget cut it (`stopped`), and whether its word can be shown
/// (`graded: false` = show "not graded").
fn quality(j: &Judgement) -> Value {
    json!({ "reference": true, "exact": j.exact, "stopped": j.stopped, "graded": j.graded })
}

/// The fields a review item and a grade share: the move played against the best,
/// the grade word, the loss with its standard error, the trivial flag and the reasons.
fn judgement_json(state: &State, played: Action, j: &Judgement) -> Value {
    let scoring: Scoring = state.rules().scoring;
    let legal = state.legal_actions_vec();
    if j.trivial == Some("forced") {
        let played_json = to_value(&action_to_json(played));
        return json!({
            "played": played_json,
            "best": played_json,
            "loss": 0.0,
            "loss_se": 0.0,
            "grade": "best",
            "trivial": "forced",
            "quality": quality(j),
            "reasons": [Reason::new("reason.forced")],
            "numbers": {},
        });
    }
    let best = j.best();
    let mine = j.mine();
    let (causes, merits) = contrast_reasons(state, played, best.action);
    let mut reasons = position_reasons(state, played, &legal);
    reasons.extend(solver_reasons(mine, best, j.analysis.moves.get(1)));
    reasons.extend(causes);
    let mut best_reasons = position_reasons(state, best.action, &legal);
    best_reasons.extend(merits);
    let mut numbers = json!({
        "played_score": round2(mine.mean_score),
        "best_score": round2(best.mean_score),
        "played_win_rate": round3(mine.win_rate),
        "best_win_rate": round3(best.win_rate),
        "simulations": j.analysis.simulations,
        "played_simulations": j.played_simulations,
    });
    if j.exact {
        // The exact endgame: every possible deal of the hidden cards was solved.
        numbers["deals"] = json!(best.visits);
    }
    json!({
        "played": action_to_json(played),
        "best": action_to_json(best.action),
        "loss": round2(j.loss),
        "loss_se": round2(j.loss_se),
        "grade": grade_for(j.is_best(), j.loss, scoring),
        "trivial": j.trivial,
        "quality": quality(j),
        "reasons": reasons,
        "best_reasons": best_reasons,
        "numbers": numbers,
    })
}
