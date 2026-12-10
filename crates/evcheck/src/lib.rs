//! The range-EV check of the app hint (`docs/study-results/2026-12-10-hint-ev-range-check.md`).
//!
//! * Positions: [`find_position`] plays a fresh deal with the policy network sampled at
//!   temperature 1 in all four seats and stops at the first decision of a seat drawn
//!   beforehand that falls in a [`Cell`] chosen beforehand (stage of the deal, leading or
//!   following). Whether a decision is taken depends only on what its mover sees, so the
//!   real hidden cards are an exact draw from the mover's posterior under that model.
//! * Benchmark: [`benchmark`] draws layouts of the hidden cards from that posterior
//!   (`big2_big2::range`: the exact listing when there are few layouts, else a Metropolis
//!   walk from the real deal) and plays every kept move out to the end in every layout
//!   with the network's top move in all seats ([`play_out`]); the same layouts for every
//!   move.
//!
//! The command-line runner is `src/main.rs` (`range-ev`).

pub mod variant;

use big2_big2::card::{format_mask, parse_mask};
use big2_big2::history::{deal_count, HistoryWeights};
use big2_big2::pvnet::PvNet;
use big2_big2::range::{list_posterior, Hands, Walk};
use big2_big2::{Action, RuleSet, State, NUM_PLAYERS};
use big2_games::{random_index, Game, PortableRng, PriorValue};
use big2_search::{infoset_endgame, InfosetConfig, Objective, Sampler};
use rand::{Rng, SeedableRng};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::Arc;
use std::time::Instant;

/// Stages of a deal by the cards left in all four hands, first to last: `(low, high)`.
pub const BANDS: [(u32, u32); 6] = [(45, 52), (37, 44), (29, 36), (21, 28), (13, 20), (2, 12)];

/// Layouts are listed (and drawn independently) up to this many deals; above, the walk.
pub const MAX_LISTED: usize = 200_000;

/// Batches of consecutive layouts whose means give a move's standard error.
pub const BATCHES: usize = 16;

/// The stage of a position with `cards_left` cards in all hands (index into [`BANDS`]).
pub fn band_of(cards_left: u32) -> usize {
    BANDS
        .iter()
        .position(|&(lo, hi)| (lo..=hi).contains(&cards_left))
        .unwrap_or(BANDS.len() - 1)
}

/// A kind of decision: the stage of the deal and whether the mover leads a trick.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Cell {
    /// Index into [`BANDS`].
    pub band: usize,
    /// The mover starts a trick (nothing to beat); else it answers a play.
    pub lead: bool,
}

/// All twelve cells, in a fixed order.
pub fn cells() -> Vec<Cell> {
    (0..BANDS.len())
        .flat_map(|band| [true, false].map(|lead| Cell { band, lead }))
        .collect()
}

/// A move as text: `pass`, or its cards (`3d 3c`).
pub fn move_name(a: Action) -> String {
    match a {
        Action::Pass => "pass".into(),
        Action::Play(c) => format_mask(c.cards),
    }
}

/// The legal move at `s` that `text` names ([`move_name`]).
pub fn move_from_name(s: &State, text: &str) -> Result<Action, String> {
    let cards = if text == "pass" {
        0
    } else {
        parse_mask(text).map_err(|e| format!("{text}: {e:?}"))?
    };
    s.action_for_cards(cards)
        .map_err(|e| format!("{text}: {e:?}"))
}

/// The network's top move among `legal` (the first of equal priors, as the app's
/// `expert` level).
pub fn top_move(net: &PvNet, s: &State, legal: &[Action]) -> Action {
    if legal.len() == 1 {
        return legal[0];
    }
    let prior = net.evaluate(s, legal).prior;
    let mut best = 0;
    for (i, p) in prior.iter().enumerate() {
        if *p > prior[best] {
            best = i;
        }
    }
    legal[best]
}

/// A move drawn from the network's prior at temperature 1 (the model of the hidden
/// players: the probabilities [`HistoryWeights`] multiplies).
pub fn sampled_move<R: Rng + ?Sized>(
    net: &PvNet,
    s: &State,
    legal: &[Action],
    rng: &mut R,
) -> Action {
    if legal.len() == 1 {
        return legal[0];
    }
    let prior = net.evaluate(s, legal).prior;
    let total: f64 = prior.iter().map(|&p| f64::from(p)).sum();
    let mut u = rng.gen::<f64>() * total;
    for (i, &p) in prior.iter().enumerate() {
        if u < f64::from(p) {
            return legal[i];
        }
        u -= f64::from(p);
    }
    legal[legal.len() - 1]
}

/// `s` played to the end with the network's top move in every seat.
pub fn play_out(net: &PvNet, mut s: State) -> State {
    let mut legal = Vec::with_capacity(64);
    while s.current_player().is_some() {
        s.legal_actions(&mut legal);
        let a = top_move(net, &s, &legal);
        s.apply(a);
    }
    s
}

/// `s` played to the end with every seat's move drawn from the network's prior at
/// temperature 1 (the other convention of [`BenchConfig::sampled_play`]).
pub fn play_out_sampled<R: Rng + ?Sized>(net: &PvNet, mut s: State, rng: &mut R) -> State {
    let mut legal = Vec::with_capacity(64);
    while s.current_player().is_some() {
        s.legal_actions(&mut legal);
        let a = sampled_move(net, &s, &legal, rng);
        s.apply(a);
    }
    s
}

/// One decision to value.
#[derive(Clone, Debug)]
pub struct Position {
    /// `g<game seed>`.
    pub id: String,
    /// The seed of the deal and of its play.
    pub game_seed: u64,
    /// The mover.
    pub seat: usize,
    /// The cell it was taken for.
    pub cell: Cell,
    /// The full state at the decision (real hidden cards included).
    pub state: State,
}

/// Deal `game_seed` played by the network at temperature 1 in all seats, up to the first
/// decision with a choice of a seat drawn from the seed that falls in `cell`. `None` when
/// the deal passes the cell's stage without one.
///
/// The seat and the cell are fixed before any card is seen and the stop depends only on
/// the public record and the mover's own hand, so given everything the mover sees at the
/// decision, the hidden hands are distributed exactly as the history posterior.
pub fn find_position(net: &PvNet, game_seed: u64, cell: Cell) -> Option<Position> {
    let mut rng = PortableRng::seed_from_u64(game_seed);
    let seat = random_index(&mut rng, NUM_PLAYERS);
    let mut s = State::new_deal(RuleSet::default(), &mut rng);
    let mut legal = Vec::with_capacity(64);
    while let Some(p) = s.current_player() {
        let left: u32 = s.hand_sizes().iter().sum();
        if left < BANDS[cell.band].0 {
            return None;
        }
        s.legal_actions(&mut legal);
        if p == seat
            && legal.len() > 1
            && band_of(left) == cell.band
            && s.current_play().is_none() == cell.lead
        {
            return Some(Position {
                id: format!("g{game_seed}"),
                game_seed,
                seat,
                cell,
                state: s,
            });
        }
        let a = sampled_move(net, &s, &legal, &mut rng);
        s.apply(a);
    }
    None
}

/// The position as one JSON row: the deal, the history, and the app's `Position` (what
/// `Api::restore` takes).
pub fn position_to_json(p: &Position) -> Value {
    use big2_app_api::shapes::{action_to_json, cards_to_json};
    use big2_games::Rewind;
    let (start, actions) = p.state.rewind().expect("a position from a deal");
    let dealt = start.hands();
    let turns: Vec<Value> = p
        .state
        .history()
        .iter()
        .map(|t| json!({ "player": t.player, "action": action_to_json(t.action) }))
        .collect();
    let sizes = p.state.hand_sizes();
    json!({
        "id": p.id,
        "game_seed": p.game_seed,
        "seat": p.seat,
        "band": p.cell.band,
        "lead": p.cell.lead,
        "cards_left": sizes.iter().sum::<u32>(),
        "sizes": sizes,
        "legal": p.state.legal_actions_vec().len(),
        "dealt": dealt.iter().map(|&h| format_mask(h)).collect::<Vec<_>>(),
        "history": actions.iter().map(|&a| move_name(a)).collect::<Vec<_>>(),
        "position": {
            "api": big2_app_api::API_VERSION,
            "game": "big2",
            "seed": p.game_seed,
            "initial_hands": dealt.iter().map(|&h| cards_to_json(h)).collect::<Vec<_>>(),
            "history": turns,
        },
    })
}

/// The position a row of [`position_to_json`] describes (the deal replayed).
pub fn position_from_json(v: &Value) -> Result<Position, String> {
    let text = |k: &str| -> Result<Vec<String>, String> {
        v[k].as_array()
            .ok_or(format!("no {k}"))?
            .iter()
            .map(|x| x.as_str().map(str::to_string).ok_or(format!("bad {k}")))
            .collect()
    };
    let dealt = text("dealt")?;
    if dealt.len() != NUM_PLAYERS {
        return Err("dealt: four hands".into());
    }
    let mut hands = [0u64; NUM_PLAYERS];
    for (h, t) in hands.iter_mut().zip(&dealt) {
        *h = parse_mask(t).map_err(|e| format!("{t}: {e:?}"))?;
    }
    let mut s = State::from_hands(RuleSet::default(), hands)?;
    for t in text("history")? {
        let a = move_from_name(&s, &t)?;
        s.apply(a);
    }
    let num = |k: &str| v[k].as_u64().ok_or(format!("no {k}"));
    Ok(Position {
        id: v["id"].as_str().ok_or("no id")?.to_string(),
        game_seed: num("game_seed")?,
        seat: num("seat")? as usize,
        cell: Cell {
            band: num("band")? as usize,
            lead: v["lead"].as_bool().ok_or("no lead")?,
        },
        state: s,
    })
}

/// The seed the app gives the reference search at a decision (`Api::hint`: the game's
/// seed and the history length, `crates/app-api/src/api.rs` `decision_seed`). Copied
/// here because it is private there; `range-ev stated` checks on every position that
/// `judge` with this seed returns the hint's own moves and numbers.
pub fn reference_seed(game_seed: u64, turn: usize) -> u64 {
    game_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(turn as u64)
        .wrapping_mul(0xD1B5_4A32_D192_ED03)
        .wrapping_add(0xA1)
}

/// How [`benchmark`] draws its layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The listing when there are at most [`MAX_LISTED`] deals, else the walk from the
    /// real deal.
    Auto,
    /// Always the walk from the real deal (to check it against the listing).
    Walk,
    /// The walk from a uniformly random layout, after a burn-in (to check that the walk
    /// does not owe its answer to starting at the real deal).
    RandomStart,
}

/// Settings of one benchmark run.
#[derive(Clone, Copy, Debug)]
pub struct BenchConfig {
    /// Layouts per position.
    pub layouts: usize,
    /// Walk steps between two kept layouts.
    pub thin: usize,
    /// Walk steps before the first kept layout ([`Mode::RandomStart`] only: a walk from
    /// the real deal starts in its long-run distribution).
    pub burn: usize,
    /// Seed of the run (mixed with the position's own).
    pub seed: u64,
    /// See [`Mode`].
    pub mode: Mode,
    /// At most this many moves are valued (the must-keep moves first).
    pub cap: usize,
    /// Also solve the listed layouts open-hand (max^n) when all hands hold at most this
    /// many cards (0: never).
    pub open_hand_cards: usize,
    /// Play out with every seat's move drawn at temperature 1 instead of the top move (a
    /// second convention, to see how much the benchmark depends on its own). Each move
    /// of a layout is played with the same random numbers.
    pub sampled_play: bool,
}

/// A move's benchmark numbers.
#[derive(Clone, Debug)]
pub struct MoveValue {
    /// The move.
    pub action: Action,
    /// The network's prior of it.
    pub prior: f64,
    /// The network's own expected score after it (the value head, no search).
    pub net_value: f64,
    /// Mean final score of the mover over the layouts.
    pub mean: f64,
    /// Mean over the layouts of the network's estimate of the mover's score right after
    /// the move, read as the search reads a leaf: from the next player's side of the table
    /// (the network then sees the next player's hand, not the mover's).
    pub next_view: f64,
    /// Share of layouts in which the mover goes out first.
    pub win: f64,
    /// Share of layouts that end with a 包 payment (anyone liable).
    pub bao: f64,
    /// Share of layouts in which the mover is the liable seat.
    pub bao_mine: f64,
    /// Mean score of each batch of consecutive layouts.
    pub batch_score: Vec<f64>,
    /// Share won in each batch.
    pub batch_win: Vec<f64>,
    /// The same play-out on the real deal alone: score, and whether the mover won.
    pub real: (f64, bool),
    /// Weighted mean of the exact open-hand (max^n) score over every layout, when solved.
    pub open_hand: Option<f64>,
}

/// What one benchmark run of one position found.
#[derive(Clone, Debug)]
pub struct BenchResult {
    /// `listed`, `walk` or `walk-random-start`.
    pub mode: &'static str,
    /// Ways to split the hidden cards.
    pub deal_count: f64,
    /// Listed: layouts of non-zero weight, and their effective number `(Σw)² / Σw²`.
    pub listed: Option<(usize, f64)>,
    /// Log-weight of the real deal.
    pub real_log_lik: f64,
    /// Walk: steps, accepted steps, steps the history ruled out.
    pub proposals: u64,
    /// See `proposals`.
    pub accepted: u64,
    /// See `proposals`.
    pub impossible: u64,
    /// Different layouts among those kept.
    pub distinct: usize,
    /// Legal moves at the position.
    pub legal: usize,
    /// The valued moves, in the engine's legal-move order.
    pub moves: Vec<MoveValue>,
    /// The network's top move.
    pub net_top: Action,
    /// Network calls spent weighing hands.
    pub weigh_evals: u64,
    /// Seconds drawing layouts, playing out, and solving open-hand.
    pub seconds: (f64, f64, f64),
}

/// How one play-out ended for the mover: score, went out first, a 包 payment was made, the
/// mover made it; and the network's estimate of the mover's score right after the move, as
/// the next player sees the position.
type End = (f64, bool, bool, bool, f64);

/// A sampler whose weight is a listed posterior (for the open-hand solve).
struct Posterior(HashMap<Hands, f64>);

impl Sampler<State> for Posterior {
    fn sample(&self, root: &State, observer: usize, rng: &mut PortableRng) -> State {
        root.determinize(observer, rng)
    }
    fn weight(&self, deal: &State) -> f64 {
        self.0.get(&deal.hands()).copied().unwrap_or(0.0)
    }
}

/// The moves to value at `s`: every legal move when there are at most `cap`; else `keep`
/// (the hint's listed moves, the network's top move), then the rest in the order of
/// `rank` (highest first), up to `cap`. Returned in the engine's legal-move order.
pub fn choose_moves(legal: &[Action], keep: &[Action], rank: &[f64], cap: usize) -> Vec<Action> {
    if legal.len() <= cap {
        return legal.to_vec();
    }
    let mut chosen: Vec<bool> = legal.iter().map(|a| keep.contains(a)).collect();
    let mut order: Vec<usize> = (0..legal.len()).collect();
    order.sort_by(|&a, &b| rank[b].total_cmp(&rank[a]).then(a.cmp(&b)));
    let mut n = chosen.iter().filter(|&&c| c).count();
    for i in order {
        if n >= cap {
            break;
        }
        if !chosen[i] {
            chosen[i] = true;
            n += 1;
        }
    }
    legal
        .iter()
        .zip(chosen)
        .filter_map(|(a, c)| c.then_some(*a))
        .collect()
}

/// The benchmark EV of `moves` at `pos` (see the module doc and [`BenchConfig`]).
pub fn benchmark(
    net: &Arc<PvNet>,
    pos: &Position,
    moves: &[Action],
    cfg: &BenchConfig,
) -> BenchResult {
    let root = &pos.state;
    let seat = pos.seat;
    assert_eq!(root.current_player(), Some(seat));
    let legal = root.legal_actions_vec();
    let eval = net.evaluate(root, &legal);
    let prior = &eval.prior;
    let scoring = root.rules().scoring;
    let net_top = top_move(net, root, &legal);
    let mut rng = PortableRng::seed_from_u64(
        cfg.seed
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(pos.game_seed),
    );
    let count = deal_count(root, seat);

    // The layouts.
    let t0 = Instant::now();
    let mut weights = HistoryWeights::new(net.clone(), seat);
    weights.sync(root);
    let real_log_lik = weights.log_lik(root);
    let mut kept: Vec<Hands> = Vec::with_capacity(cfg.layouts);
    let mut listed = None;
    let mut listing_weights = None;
    let (mut proposals, mut accepted, mut impossible) = (0, 0, 0);
    let weigh_evals;
    let mode = match cfg.mode {
        Mode::Auto if count <= MAX_LISTED as f64 => {
            let l =
                list_posterior(&mut weights, root, MAX_LISTED).expect("the real deal is listed");
            for _ in 0..cfg.layouts {
                kept.push(l.hands[l.draw(&mut rng)]);
            }
            let p = l.probabilities();
            let ess = 1.0 / p.iter().map(|x| x * x).sum::<f64>();
            listed = Some((l.hands.len(), ess));
            listing_weights = Some(l.hands.iter().copied().zip(p).collect::<HashMap<_, _>>());
            let s = weights.stats();
            weigh_evals = s.replay_evals + s.update_evals;
            "listed"
        }
        m => {
            let mut walk = Walk::new(net.clone(), root, seat).expect("the real deal has weight");
            if m == Mode::RandomStart {
                loop {
                    let d = root.determinize(seat, &mut rng);
                    if walk.jump(&d.hands()) {
                        break;
                    }
                }
                for _ in 0..cfg.burn {
                    walk.step(&mut rng);
                }
            }
            for i in 0..cfg.layouts {
                // The start itself is the first layout of a walk from the real deal.
                if i > 0 || m == Mode::RandomStart {
                    for _ in 0..cfg.thin {
                        walk.step(&mut rng);
                    }
                }
                kept.push(walk.state().hands());
            }
            let st = walk.stats();
            (proposals, accepted, impossible) = (st.proposals, st.accepted, st.impossible);
            weigh_evals = walk.evals();
            if m == Mode::RandomStart {
                "walk-random-start"
            } else {
                "walk"
            }
        }
    };
    let t_sample = t0.elapsed().as_secs_f64();

    // The play-outs: each distinct layout once, every move in it.
    let t1 = Instant::now();
    let run = |hands: &Hands| -> Vec<End> {
        let mut d = root.clone();
        for q in (0..NUM_PLAYERS).filter(|&q| q != seat) {
            d.set_hand(q, hands[q]);
        }
        moves
            .iter()
            .map(|&a| {
                let mut s = d.clone();
                s.apply(a);
                let next_view = match s.outcome() {
                    Some(o) => o.scores[seat],
                    None => {
                        let legal = s.legal_actions_vec();
                        PriorValue::prior_value(net.as_ref(), &s, &legal).1.scores[seat]
                    }
                };
                let end = if cfg.sampled_play {
                    let seed = hands.iter().fold(cfg.seed, |a, &h| {
                        (a ^ h).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29)
                    });
                    play_out_sampled(net, s, &mut PortableRng::seed_from_u64(seed))
                } else {
                    play_out(net, s)
                };
                let o = end.outcome().expect("played to the end");
                (
                    o.scores[seat],
                    o.winner == Some(seat),
                    end.liable().is_some(),
                    end.liable() == Some(seat),
                    next_view,
                )
            })
            .collect()
    };
    let mut cache: HashMap<Hands, Vec<End>> = HashMap::new();
    for h in &kept {
        if !cache.contains_key(h) {
            cache.insert(*h, run(h));
        }
    }
    let real = run(&root.hands());
    let t_play = t1.elapsed().as_secs_f64();

    // Open-hand exact values over the whole listing (late positions only).
    let t2 = Instant::now();
    let open: Option<HashMap<Action, f64>> = listing_weights
        .filter(|_| root.endgame_size() <= cfg.open_hand_cards)
        .and_then(|w| {
            let ic = InfosetConfig {
                threshold: 39,
                max_cards: cfg.open_hand_cards,
                max_nodes: 200_000_000,
                deadline: None,
            };
            let r = infoset_endgame(root, seat, &ic, Objective::Score, &Posterior(w))?;
            r.exact.then(|| {
                r.analysis
                    .moves
                    .iter()
                    .map(|m| (m.action, m.mean_score))
                    .collect()
            })
        });
    let t_open = t2.elapsed().as_secs_f64();

    let n = kept.len();
    let per_batch = (n / BATCHES).max(1);
    let values = moves
        .iter()
        .enumerate()
        .map(|(k, &a)| {
            let rows: Vec<End> = kept.iter().map(|h| cache[h][k]).collect();
            let share = |f: &dyn Fn(&End) -> f64| rows.iter().map(f).sum::<f64>() / n as f64;
            let batches = |f: &dyn Fn(&End) -> f64| -> Vec<f64> {
                rows.chunks(per_batch)
                    .map(|c| c.iter().map(f).sum::<f64>() / c.len() as f64)
                    .collect()
            };
            let i = legal.iter().position(|&x| x == a).expect("a legal move");
            MoveValue {
                action: a,
                prior: f64::from(prior[i]),
                net_value: f64::from(eval.candidate_score(i, scoring)),
                mean: share(&|r| r.0),
                next_view: share(&|r| r.4),
                win: share(&|r| f64::from(u8::from(r.1))),
                bao: share(&|r| f64::from(u8::from(r.2))),
                bao_mine: share(&|r| f64::from(u8::from(r.3))),
                batch_score: batches(&|r| r.0),
                batch_win: batches(&|r| f64::from(u8::from(r.1))),
                real: (real[k].0, real[k].1),
                open_hand: open.as_ref().and_then(|o| o.get(&a).copied()),
            }
        })
        .collect();
    BenchResult {
        mode,
        deal_count: count,
        listed,
        real_log_lik,
        proposals,
        accepted,
        impossible,
        distinct: cache.len(),
        legal: legal.len(),
        moves: values,
        net_top,
        weigh_evals,
        seconds: (t_sample, t_play, t_open),
    }
}

/// A benchmark result as one JSON row.
pub fn bench_to_json(pos: &Position, cfg: &BenchConfig, r: &BenchResult) -> Value {
    let moves: Vec<Value> = r
        .moves
        .iter()
        .map(|m| {
            json!({
                "move": move_name(m.action),
                "prior": m.prior,
                "net_value": m.net_value,
                "mean": m.mean,
                "next_view": m.next_view,
                "win": m.win,
                "bao": m.bao,
                "bao_mine": m.bao_mine,
                "batch_score": m.batch_score,
                "batch_win": m.batch_win,
                "real": m.real.0,
                "real_win": m.real.1,
                "open_hand": m.open_hand,
                "risk": pos.state.liability_risk(&m.action),
            })
        })
        .collect();
    json!({
        "id": pos.id,
        "seed": cfg.seed,
        "mode": r.mode,
        "layouts": cfg.layouts,
        "thin": cfg.thin,
        "burn": cfg.burn,
        "play": if cfg.sampled_play { "t1" } else { "top" },
        "deal_count": r.deal_count,
        "listed": r.listed.map(|l| l.0),
        "listed_ess": r.listed.map(|l| l.1),
        "real_log_lik": r.real_log_lik,
        "proposals": r.proposals,
        "accepted": r.accepted,
        "impossible": r.impossible,
        "distinct": r.distinct,
        "legal": r.legal,
        "net_top": move_name(r.net_top),
        "weigh_evals": r.weigh_evals,
        "s_sample": r.seconds.0,
        "s_play": r.seconds.1,
        "s_open": r.seconds.2,
        "moves": moves,
    })
}

/// One move's training label from [`range_labels`].
#[derive(Clone, Debug)]
pub struct Label {
    /// The move.
    pub action: Action,
    /// The network's prior of it.
    pub prior: f64,
    /// The mover's mean final score over the layouts (包 included, as the engine scores).
    pub mean: f64,
    /// Per seat (relative to the mover: the mover, next, across, previous), how many
    /// layouts ended with that seat holding 0..=13 cards: the value head's target.
    pub left: [[u32; 14]; NUM_PLAYERS],
}

/// Value-head training labels at `pos` (plan Task 77, stage 3): the benchmark's
/// convention at a small size. `layouts` layouts of the hidden cards from a Metropolis
/// walk over the history posterior that starts at the real deal (`thin` steps apart;
/// the real deal is an exact draw, so every kept layout is one too), and in each the
/// move played out to the end with the network's top move in every seat. The moves are
/// every legal move when there are at most `cap`, else the `cap` with the highest prior
/// (in the engine's legal-move order either way).
pub fn range_labels(
    net: &Arc<PvNet>,
    pos: &Position,
    layouts: usize,
    thin: usize,
    cap: usize,
    seed: u64,
) -> Vec<Label> {
    let root = &pos.state;
    let seat = pos.seat;
    let legal = root.legal_actions_vec();
    let prior = net.evaluate(root, &legal).prior;
    let rank: Vec<f64> = prior.iter().map(|&p| f64::from(p)).collect();
    let moves = choose_moves(&legal, &[], &rank, cap);
    let mut rng = PortableRng::seed_from_u64(
        seed.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(pos.game_seed),
    );
    let mut walk = Walk::new(net.clone(), root, seat).expect("the real deal has weight");
    let mut kept: Vec<Hands> = Vec::with_capacity(layouts);
    for i in 0..layouts {
        if i > 0 {
            for _ in 0..thin {
                walk.step(&mut rng);
            }
        }
        kept.push(walk.state().hands());
    }
    // Each distinct layout is played once: (score, cards left by relative seat) per move.
    let mut cache: HashMap<Hands, Vec<(f64, [u32; NUM_PLAYERS])>> = HashMap::new();
    for h in &kept {
        cache.entry(*h).or_insert_with(|| {
            let mut d = root.clone();
            for q in (0..NUM_PLAYERS).filter(|&q| q != seat) {
                d.set_hand(q, h[q]);
            }
            moves
                .iter()
                .map(|&a| {
                    let mut s = d.clone();
                    s.apply(a);
                    let end = play_out(net, s);
                    let sizes = end.hand_sizes();
                    (
                        end.outcome().expect("played to the end").scores[seat],
                        std::array::from_fn(|k| sizes[(seat + k) % NUM_PLAYERS]),
                    )
                })
                .collect()
        });
    }
    moves
        .iter()
        .enumerate()
        .map(|(k, &a)| {
            let mut left = [[0u32; 14]; NUM_PLAYERS];
            let mut total = 0.0;
            for h in &kept {
                let (score, sizes) = cache[h][k];
                total += score;
                for (rel, &n) in sizes.iter().enumerate() {
                    left[rel][n as usize] += 1;
                }
            }
            let i = legal.iter().position(|&x| x == a).expect("a legal move");
            Label {
                action: a,
                prior: rank[i],
                mean: total / kept.len() as f64,
                left,
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn net() -> Arc<PvNet> {
        big2_app_api::solver::network()
    }

    #[test]
    fn labels_count_every_layout_repeat_and_agree_with_the_engine() {
        let net = net();
        let p = (9_100u64..9_200)
            .find_map(|s| {
                find_position(
                    &net,
                    s,
                    Cell {
                        band: 3,
                        lead: true,
                    },
                )
            })
            .unwrap();
        let legal = p.state.legal_actions_vec();
        let cap = 3.min(legal.len() - 1);
        let a = range_labels(&net, &p, 16, 4, cap, 1);
        assert_eq!(a.len(), cap);
        // The capped menu holds the highest priors.
        let mut priors: Vec<f64> = net
            .evaluate(&p.state, &legal)
            .prior
            .iter()
            .map(|&x| f64::from(x))
            .collect();
        priors.sort_by(|x, y| y.total_cmp(x));
        let low = a.iter().map(|l| l.prior).fold(f64::INFINITY, f64::min);
        assert!((low - priors[cap - 1]).abs() < 1e-12);
        for l in &a {
            for seat in &l.left {
                assert_eq!(seat.iter().sum::<u32>(), 16);
            }
            // Someone goes out in every layout, and no hand grows.
            assert!(l.left.iter().any(|s| s[0] > 0));
            assert!((-117.0..=117.0).contains(&l.mean));
        }
        let b = range_labels(&net, &p, 16, 4, cap, 1);
        assert!(a
            .iter()
            .zip(&b)
            .all(|(x, y)| x.mean == y.mean && x.left == y.left));
        // One layout with no steps is the real deal itself: the engine's own play-out.
        for l in range_labels(&net, &p, 1, 0, cap, 1) {
            let mut s = p.state.clone();
            s.apply(l.action);
            let end = play_out(&net, s);
            assert_eq!(end.outcome().unwrap().scores[p.seat], l.mean);
            let mover_left = end.hand_sizes()[p.seat] as usize;
            assert_eq!(l.left[0][mover_left], 1);
        }
    }

    #[test]
    fn bands_cover_every_count_once() {
        for left in 2..=52 {
            let b = band_of(left);
            assert!((BANDS[b].0..=BANDS[b].1).contains(&left));
        }
        assert_eq!(cells().len(), 12);
    }

    #[test]
    fn a_position_is_in_its_cell_repeats_from_its_seed_and_round_trips() {
        let net = net();
        let mut found = 0;
        for (i, seed) in (9_000u64..9_060).enumerate() {
            let cell = cells()[i % 12];
            let Some(p) = find_position(&net, seed, cell) else {
                continue;
            };
            found += 1;
            let s = &p.state;
            assert_eq!(s.current_player(), Some(p.seat));
            assert!(s.legal_actions_vec().len() > 1);
            assert_eq!(band_of(s.hand_sizes().iter().sum()), cell.band);
            assert_eq!(s.current_play().is_none(), cell.lead);
            let again = find_position(&net, seed, cell).unwrap();
            assert_eq!(again.state.hands(), s.hands());
            assert_eq!(again.state.history(), s.history());
            let row = position_to_json(&p);
            let back = position_from_json(&row).unwrap();
            assert_eq!(back.state.hands(), s.hands());
            assert_eq!(back.state.history(), s.history());
            assert_eq!(
                (back.seat, back.cell, back.game_seed),
                (p.seat, p.cell, p.game_seed)
            );
            // The app restores the same position from the row's `position`.
            let app = big2_app_api::api::state_from_position(&row["position"].to_string()).unwrap();
            assert_eq!(app.hands(), s.hands());
            assert_eq!(app.history(), s.history());
        }
        assert!(found >= 20, "only {found} positions");
    }

    #[test]
    fn the_capped_menu_keeps_the_must_keep_moves() {
        let net = net();
        let cell = Cell {
            band: 0,
            lead: true,
        };
        let p = (9_000u64..9_200)
            .filter_map(|s| find_position(&net, s, cell))
            .find(|p| p.state.legal_actions_vec().len() > 6)
            .unwrap();
        let legal = p.state.legal_actions_vec();
        assert!(legal.len() > 6);
        let keep = [legal[legal.len() - 1], legal[2]];
        let rank: Vec<f64> = (0..legal.len()).map(|i| -(i as f64)).collect();
        let chosen = choose_moves(&legal, &keep, &rank, 5);
        assert_eq!(chosen.len(), 5);
        assert!(keep.iter().all(|k| chosen.contains(k)));
        // The rest by rank: the first moves here.
        assert!(chosen.contains(&legal[0]) && chosen.contains(&legal[1]));
        assert_eq!(choose_moves(&legal, &keep, &rank, 999), legal);
    }

    #[test]
    fn the_benchmark_is_paired_repeats_and_scores_as_the_engine_does() {
        let net = net();
        let p = (9_100u64..9_200)
            .find_map(|s| {
                find_position(
                    &net,
                    s,
                    Cell {
                        band: 4,
                        lead: false,
                    },
                )
            })
            .unwrap();
        let legal = p.state.legal_actions_vec();
        let cfg = BenchConfig {
            layouts: 64,
            thin: 4,
            burn: 50,
            seed: 1,
            mode: Mode::Walk,
            cap: 16,
            open_hand_cards: 0,
            sampled_play: false,
        };
        let a = benchmark(&net, &p, &legal, &cfg);
        let b = benchmark(&net, &p, &legal, &cfg);
        assert_eq!(a.mode, "walk");
        assert_eq!(a.proposals, 63 * 4);
        assert!(a.real_log_lik.is_finite());
        for (x, y) in a.moves.iter().zip(&b.moves) {
            assert_eq!(x.mean.to_bits(), y.mean.to_bits());
            assert_eq!(x.batch_score.len(), BATCHES);
            let m = x.batch_score.iter().sum::<f64>() / BATCHES as f64;
            assert!((m - x.mean).abs() < 1e-9);
            assert!((0.0..=1.0).contains(&x.win));
            // The real deal alone: the engine's own play-out and score.
            let mut s = p.state.clone();
            s.apply(x.action);
            let end = play_out(&net, s);
            assert_eq!(end.outcome().unwrap().scores[p.seat], x.real.0);
        }
        // Another seed: other layouts. A random start: its own mode.
        let c = benchmark(&net, &p, &legal, &BenchConfig { seed: 2, ..cfg });
        assert!(a.moves.iter().zip(&c.moves).any(|(x, y)| x.mean != y.mean));
        let d = benchmark(
            &net,
            &p,
            &legal,
            &BenchConfig {
                mode: Mode::RandomStart,
                ..cfg
            },
        );
        assert_eq!(d.mode, "walk-random-start");
        assert_eq!(d.proposals, 50 + 64 * 4);
        // The other convention: sampled play-outs, repeatable, other values.
        let t1 = BenchConfig {
            sampled_play: true,
            ..cfg
        };
        let (e, f) = (
            benchmark(&net, &p, &legal, &t1),
            benchmark(&net, &p, &legal, &t1),
        );
        assert!(e.moves.iter().zip(&f.moves).all(|(x, y)| x.mean == y.mean));
        assert!(a.moves.iter().zip(&e.moves).any(|(x, y)| x.mean != y.mean));
        // Listed where the deals are few: independent draws, no walk.
        let l = benchmark(
            &net,
            &p,
            &legal,
            &BenchConfig {
                mode: Mode::Auto,
                ..cfg
            },
        );
        if l.deal_count <= MAX_LISTED as f64 {
            assert_eq!((l.mode, l.proposals), ("listed", 0));
            assert!(l.listed.unwrap().1 >= 1.0);
        }
    }
}
