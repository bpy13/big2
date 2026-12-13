//! The review's EV after the game (plan Task 78; study
//! `docs/study-results/2026-12-13-review-ev.md`): every candidate move played out on
//! hidden hands that agree with the play so far, so the review can rate the human's
//! move against the best-EV move with a percentage.
//!
//! * Candidates: the bot's three first choices plus the human's move, or the caller's
//!   list (the human's move is always added).
//! * Hands: every deal the history allows when there are at most
//!   [`Settings::max_listed`] of them (`list`: the heaviest [`Settings::hands`] of the
//!   listing, weights renormalised, as the study scored it); else cold-start walks
//!   (`walk`: [`Settings::chains`] Metropolis chains over the hidden hands, each
//!   started at its own uniformly drawn deal the history allows, never the real deal;
//!   one hand kept every [`Settings::spacing`] steps after [`Settings::burn_in`]).
//! * Play-outs: every seat plays the network's top move to the end of the deal (the
//!   benchmark's play-out, `crates/evcheck/src/bin/evbudget.rs`); a candidate's EV is
//!   the weighted mean of the mover's final score.
//! * A stop: the caller may end the work between two hands. With
//!   [`Settings::min_hands`] or more played the answer comes from those; with fewer it
//!   is the bot's liking, `ln(prior)` in points (source `network`; the study fitted a
//!   scale of 0.99 to 1.07 on it, so 1 is used).

use crate::solver::{grade_for, score_unit};
use big2_big2::history::{deal_count, HistoryWeights};
use big2_big2::pvnet::PvNet;
use big2_big2::range::{Hands, Walk};
use big2_big2::{Action, Scoring, State};
use big2_games::{Game, PortableRng};
use rand::SeedableRng;
use std::collections::HashMap;
use std::sync::Arc;

/// The percentage's scale in tiered points: `100 x exp(-gap / 3.97)`, so a loss on the
/// line where "mistake" begins (2.75 points) shows 50 % (2.75 / ln 2).
pub const PERCENT_SCALE: f64 = 3.97;

/// Tries at a uniformly drawn deal before a chain gives up on a cold start (the walk
/// then has no hands and the answer falls back to the network).
const START_TRIES: u32 = 100_000;

/// How many hands, and how they are drawn. The defaults are the study's.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Settings {
    /// Hands to play out (listed or walked).
    pub hands: usize,
    /// Walk: chains, each from its own cold start.
    pub chains: usize,
    /// Walk: steps between two kept hands.
    pub spacing: usize,
    /// Walk: steps before a chain's first step counted towards the spacing.
    pub burn_in: usize,
    /// List every deal when there are at most this many.
    pub max_listed: usize,
    /// An early stop with fewer hands than this answers from the network.
    pub min_hands: usize,
}

impl Default for Settings {
    fn default() -> Self {
        Settings {
            hands: 256,
            chains: 4,
            spacing: 32,
            burn_in: 0,
            max_listed: 20_000,
            min_hands: 64,
        }
    }
}

/// Where the EVs came from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    /// One legal move: nothing to rate.
    Forced,
    /// Every deal listed, the heaviest played out with their weights.
    List,
    /// Cold-start walks.
    Walk,
    /// The bot's liking (an early stop under [`Settings::min_hands`] hands).
    Network,
}

impl Source {
    /// The name the JSON call returns.
    pub fn name(self) -> &'static str {
        match self {
            Source::Forced => "forced",
            Source::List => "list",
            Source::Walk => "walk",
            Source::Network => "network",
        }
    }
}

/// The review of one decision.
#[derive(Clone, Debug)]
pub struct ReviewEv {
    /// The candidates in order, each with its EV in points (`None` when forced).
    pub moves: Vec<(Action, Option<f64>)>,
    /// Index in `moves` of the best-EV move (the first of equals).
    pub best: usize,
    /// Index in `moves` of the human's move.
    pub played: usize,
    /// The human's gap to the best move, in points (0 for the best move).
    pub gap: f64,
    pub source: Source,
    /// Hands played out (0 for `network` and `forced`).
    pub hands: usize,
}

/// `100 x exp(-gap / 3.97)` with the gap in tiered points (100 for the best move).
pub fn percent(gap: f64, scoring: Scoring) -> f64 {
    let points = gap.max(0.0) * score_unit(Scoring::Tiered) / score_unit(scoring);
    100.0 * (-points / PERCENT_SCALE).exp()
}

/// The grade of the human's move: today's lines, 0.69 / 2.75 / 6.86 tiered points,
/// which are 84 / 50 / 18 % of [`percent`].
pub fn grade(r: &ReviewEv, scoring: Scoring) -> &'static str {
    grade_for(r.best == r.played, r.gap, scoring)
}

/// The network's top move among `legal` (the first of equal priors), as the
/// benchmark's play-outs and the app's `expert` level play.
fn top_move(net: &PvNet, s: &State, legal: &[Action]) -> Action {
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

/// The mover's final score after each candidate in the deal `d`, every seat then
/// playing the network's top move.
fn play_row(net: &PvNet, seat: usize, moves: &[Action], d: &State) -> Vec<f64> {
    let mut legal = Vec::with_capacity(64);
    moves
        .iter()
        .map(|&a| {
            let mut s = d.clone();
            s.apply(a);
            while s.current_player().is_some() {
                s.legal_actions(&mut legal);
                let m = top_move(net, &s, &legal);
                s.apply(m);
            }
            s.outcome().expect("played to the end").scores[seat]
        })
        .collect()
}

/// The random numbers of walk chain `c` from the call's seed (the same salt as
/// `evbudget`'s walk source, so the same seed walks the same hands).
fn chain_rng(seed: u64, c: usize) -> PortableRng {
    let salt = (100 + c as u64 + 11).wrapping_mul(0xD1B5_4A32_D192_ED03);
    PortableRng::seed_from_u64(seed ^ salt)
}

/// The candidates: the caller's list, or the network's three first choices; the
/// human's move is added when missing.
fn candidates(net: &PvNet, state: &State, played: Action, list: Option<&[Action]>) -> Vec<Action> {
    let mut out = match list {
        Some(l) => {
            let mut v: Vec<Action> = Vec::with_capacity(l.len() + 1);
            for &a in l {
                if !v.contains(&a) {
                    v.push(a);
                }
            }
            v
        }
        None => {
            let legal = state.legal_actions_vec();
            let prior = net.evaluate(state, &legal).prior;
            let mut order: Vec<usize> = (0..legal.len()).collect();
            order.sort_by(|&a, &b| prior[b].total_cmp(&prior[a]).then(a.cmp(&b)));
            order.iter().take(3).map(|&i| legal[i]).collect()
        }
    };
    if !out.contains(&played) {
        out.push(played);
    }
    out
}

/// The listed source: the heaviest `n` deals the history allows, heaviest first, with
/// their weights renormalised over those `n`.
fn listed(net: &Arc<PvNet>, state: &State, seat: usize, s: &Settings) -> Vec<(State, f64)> {
    let mut w = HistoryWeights::new(net.clone(), seat);
    // The listing draws nothing; the generator only fills the signature.
    let hd = w.deals(state, s.max_listed, 0, &mut PortableRng::seed_from_u64(0));
    debug_assert!(hd.listed);
    let mx = hd
        .log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let p: Vec<f64> = hd
        .log_weights
        .iter()
        .map(|&l| {
            if l == f64::NEG_INFINITY {
                0.0
            } else {
                (l - mx).exp()
            }
        })
        .collect();
    let total: f64 = p.iter().sum();
    let p: Vec<f64> = p.iter().map(|x| x / total).collect();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    order.truncate(s.hands);
    order
        .into_iter()
        .map(|i| (hd.deals[i].clone(), p[i]))
        .collect()
}

/// Rates `played` (a legal move of the player to act in `state`, the real hands known)
/// against the best-EV candidate. `stop(k)` is asked before the `k`-th hand is played
/// out; `true` ends the work there. `seed` fixes the walks.
pub fn review_ev(
    net: &Arc<PvNet>,
    state: &State,
    played: Action,
    list: Option<&[Action]>,
    settings: &Settings,
    seed: u64,
    stop: &mut dyn FnMut(usize) -> bool,
) -> ReviewEv {
    let seat = state
        .current_player()
        .expect("a decision, not a finished deal");
    if state.legal_actions_vec().len() == 1 {
        return ReviewEv {
            moves: vec![(played, None)],
            best: 0,
            played: 0,
            gap: 0.0,
            source: Source::Forced,
            hands: 0,
        };
    }
    let moves = candidates(net, state, played, list);
    let mut sum = vec![0.0; moves.len()];
    let mut weight = 0.0;
    let mut hands = 0;
    let mut complete = true;
    let source = if deal_count(state, seat) <= settings.max_listed as f64 {
        for (d, p) in listed(net, state, seat, settings) {
            if stop(hands) {
                complete = false;
                break;
            }
            for (t, v) in sum.iter_mut().zip(play_row(net, seat, &moves, &d)) {
                *t += p * v;
            }
            weight += p;
            hands += 1;
        }
        Source::List
    } else {
        complete = walked(net, state, seat, &moves, settings, seed, stop, &mut |row| {
            for (t, v) in sum.iter_mut().zip(row) {
                *t += v;
            }
            weight += 1.0;
            hands += 1;
        });
        Source::Walk
    };
    let (evs, source, hands) = if hands > 0 && (complete || hands >= settings.min_hands) {
        (sum.iter().map(|t| t / weight).collect(), source, hands)
    } else {
        (liking(net, state, &moves), Source::Network, 0)
    };
    finish(moves, evs, played, source, hands)
}

/// The walk source: hands from the chains in turn (chain 0's first, chain 1's first,
/// ...), each played out once even when met again. `false` when stopped early or no
/// chain found a cold start.
#[allow(clippy::too_many_arguments)]
fn walked(
    net: &Arc<PvNet>,
    state: &State,
    seat: usize,
    moves: &[Action],
    s: &Settings,
    seed: u64,
    stop: &mut dyn FnMut(usize) -> bool,
    add: &mut dyn FnMut(&[f64]),
) -> bool {
    let chains = s.chains.max(1);
    let mut walks = Vec::with_capacity(chains);
    for c in 0..chains {
        let mut rng = chain_rng(seed, c);
        let Some(mut walk) = Walk::new(net.clone(), state, seat) else {
            return false;
        };
        let mut started = false;
        for _ in 0..START_TRIES {
            let d = state.determinize(seat, &mut rng);
            if walk.jump(&d.hands()) {
                started = true;
                break;
            }
        }
        if !started {
            return false;
        }
        for _ in 0..s.burn_in {
            walk.step(&mut rng);
        }
        walks.push((walk, rng));
    }
    let mut cache: HashMap<Hands, Vec<f64>> = HashMap::new();
    let mut done = 0;
    while done < s.hands {
        for (walk, rng) in walks.iter_mut() {
            if done == s.hands {
                break;
            }
            if stop(done) {
                return false;
            }
            for _ in 0..s.spacing {
                walk.step(rng);
            }
            let d = walk.state();
            let row = cache
                .entry(d.hands())
                .or_insert_with(|| play_row(net, seat, moves, d));
            add(row);
            done += 1;
        }
    }
    true
}

/// The bot's liking as an EV: `ln(prior)` in tiered points, the prior over every
/// legal move (floored at 1e-6).
fn liking(net: &PvNet, state: &State, moves: &[Action]) -> Vec<f64> {
    let legal = state.legal_actions_vec();
    let prior = net.evaluate(state, &legal).prior;
    let unit = score_unit(state.rules().scoring) / score_unit(Scoring::Tiered);
    moves
        .iter()
        .map(|a| {
            let i = legal.iter().position(|l| l == a).expect("a legal move");
            unit * f64::from(prior[i]).max(1e-6).ln()
        })
        .collect()
}

fn finish(
    moves: Vec<Action>,
    evs: Vec<f64>,
    played: Action,
    source: Source,
    hands: usize,
) -> ReviewEv {
    let mut best = 0;
    for (i, e) in evs.iter().enumerate() {
        if *e > evs[best] {
            best = i;
        }
    }
    let p = moves.iter().position(|&a| a == played).expect("added");
    ReviewEv {
        gap: (evs[best] - evs[p]).max(0.0),
        best: if evs[p] >= evs[best] { p } else { best },
        played: p,
        moves: moves.into_iter().zip(evs.into_iter().map(Some)).collect(),
        source,
        hands,
    }
}
