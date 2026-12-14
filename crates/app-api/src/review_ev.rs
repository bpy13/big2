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
pub use big2_big2::range::Hands;
use big2_big2::range::Walk;
use big2_big2::{Action, Scoring, State};
use big2_games::{random_index, Game, PortableRng};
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
/// playing the network's top move. `calls` counts the network calls (forced moves
/// need none).
fn play_row(net: &PvNet, seat: usize, moves: &[Action], d: &State, calls: &mut u64) -> Vec<f64> {
    let mut legal = Vec::with_capacity(64);
    moves
        .iter()
        .map(|&a| {
            let mut s = d.clone();
            s.apply(a);
            while s.current_player().is_some() {
                s.legal_actions(&mut legal);
                *calls += u64::from(legal.len() > 1);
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
/// The second value is the network calls the listing cost.
fn listed(net: &Arc<PvNet>, state: &State, seat: usize, s: &Settings) -> (Vec<(State, f64)>, u64) {
    let mut w = HistoryWeights::new(net.clone(), seat);
    // The listing draws nothing; the generator only fills the signature.
    let hd = w.deals(state, s.max_listed, 0, &mut PortableRng::seed_from_u64(0));
    debug_assert!(hd.listed);
    let calls = w.stats().replay_evals + w.stats().update_evals;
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
    let deals = order
        .into_iter()
        .map(|i| (hd.deals[i].clone(), p[i]))
        .collect();
    (deals, calls)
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
    let mut calls = 0;
    let source = if deal_count(state, seat) <= settings.max_listed as f64 {
        for (d, p) in listed(net, state, seat, settings).0 {
            if stop(hands) {
                complete = false;
                break;
            }
            for (t, v) in sum
                .iter_mut()
                .zip(play_row(net, seat, &moves, &d, &mut calls))
            {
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
        match Chain::new(net, state, seat, s, seed, c, None) {
            Some(ch) => walks.push(ch),
            None => return false,
        }
    }
    let mut cache: HashMap<Hands, Vec<f64>> = HashMap::new();
    let mut calls = 0;
    let mut done = 0;
    while done < s.hands {
        for ch in walks.iter_mut() {
            if done == s.hands {
                break;
            }
            if stop(done) {
                return false;
            }
            let d = ch.next_hand(s.spacing);
            let row = cache
                .entry(d.hands())
                .or_insert_with(|| play_row(net, seat, moves, d, &mut calls));
            add(row);
            done += 1;
        }
    }
    true
}

/// One walk chain of a decision with its own random numbers.
struct Chain {
    walk: Walk,
    rng: PortableRng,
    /// It started from a hand carried from the observer's earlier decision.
    carried: bool,
}

impl Chain {
    /// Chain `c` of the call's `seed`: from `kept` repaired for this decision
    /// ([`repair`]) when given and the history allows it, else a cold start (a uniformly
    /// drawn deal the history allows) followed by [`Settings::burn_in`] steps. `None`
    /// when no start is found.
    fn new(
        net: &Arc<PvNet>,
        state: &State,
        seat: usize,
        s: &Settings,
        seed: u64,
        c: usize,
        kept: Option<&Hands>,
    ) -> Option<Chain> {
        let mut rng = chain_rng(seed, c);
        let mut walk = Walk::new(net.clone(), state, seat)?;
        if let Some(k) = kept {
            let h = repair(k, state, seat, &mut rng);
            if walk.jump(&h) {
                return Some(Chain {
                    walk,
                    rng,
                    carried: true,
                });
            }
        }
        let started = (0..START_TRIES).any(|_| {
            let d = state.determinize(seat, &mut rng);
            walk.jump(&d.hands())
        });
        if !started {
            return None;
        }
        for _ in 0..s.burn_in {
            walk.step(&mut rng);
        }
        Some(Chain {
            walk,
            rng,
            carried: false,
        })
    }

    /// The next kept hand: `spacing` steps on.
    fn next_hand(&mut self, spacing: usize) -> &State {
        for _ in 0..spacing {
            self.walk.step(&mut self.rng);
        }
        self.walk.state()
    }
}

/// A hand kept at the observer's earlier decision, made to fit `state`: each other
/// seat keeps the cards it held there that are still hidden (the cards played since
/// drop out), a seat with more cards than it now holds gives back randomly chosen
/// ones, and the cards left over are dealt at random to the seats short of cards.
/// The observer's own hand is the real one. The history may still rule the result
/// out ([`Walk::jump`] says).
pub fn repair(kept: &Hands, state: &State, observer: usize, rng: &mut PortableRng) -> Hands {
    let others: Vec<usize> = (0..big2_big2::NUM_PLAYERS)
        .filter(|&q| q != observer)
        .collect();
    // The hidden cards: what the other seats hold between them.
    let unknown = others.iter().fold(0u64, |m, &q| m | state.hand(q));
    let mut out: Hands = [0; big2_big2::NUM_PLAYERS];
    out[observer] = state.hand(observer);
    for &q in &others {
        let mut h = kept[q] & unknown;
        let size = state.hand(q).count_ones();
        while h.count_ones() > size {
            h &= !nth_card(h, random_index(rng, h.count_ones() as usize));
        }
        out[q] = h;
    }
    let mut pool = unknown & !others.iter().fold(0u64, |m, &q| m | out[q]);
    for &q in &others {
        while out[q].count_ones() < state.hand(q).count_ones() {
            let c = nth_card(pool, random_index(rng, pool.count_ones() as usize));
            out[q] |= c;
            pool &= !c;
        }
    }
    out
}

/// The `i`-th lowest card of `mask`, as a mask.
fn nth_card(mut mask: u64, i: usize) -> u64 {
    for _ in 0..i {
        mask &= mask - 1;
    }
    mask.isolate_lowest_one()
}

/// Network calls of a piece of work, by what they paid for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Calls {
    /// Weighing hands: the walk's steps, its start, or the listing.
    pub weigh: u64,
    /// The play-outs (and nothing else).
    pub play: u64,
}

/// One worker's share of a decision's review: the candidates' summed final scores over
/// its hands, with the weight they carry.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Part {
    /// Per candidate, the weighted sum of the mover's final scores.
    pub sum: Vec<f64>,
    /// The weights' total (one a walked hand; the listing's weights otherwise).
    pub weight: f64,
    /// Hands played out.
    pub hands: usize,
    /// Where a walk chain ended, for the observer's next decision to carry on from.
    pub end: Option<Hands>,
    /// The chain started from a carried hand, not cold.
    pub carried: bool,
    pub calls: Calls,
}

/// How many of the decision's hands walk chain `c` keeps: the hands split as evenly as
/// they go, the first chains taking one more.
pub fn chain_hands(s: &Settings, c: usize) -> usize {
    let chains = s.chains.max(1);
    s.hands / chains + usize::from(c < s.hands % chains)
}

/// Walk chain `c` of a decision (one worker's piece, [`Settings::chains`] in all):
/// [`chain_hands`] hands, each played out after every candidate in `moves` (none: the
/// chain only walks, for a later decision to carry on from it). `kept` is where the
/// same chain ended at the observer's earlier decision. `None` when the chain finds no
/// start.
#[allow(clippy::too_many_arguments)]
pub fn walk_part(
    net: &Arc<PvNet>,
    state: &State,
    moves: &[Action],
    s: &Settings,
    seed: u64,
    c: usize,
    kept: Option<&Hands>,
) -> Option<Part> {
    let seat = state.current_player()?;
    let mut ch = Chain::new(net, state, seat, s, seed, c, kept)?;
    let mut part = Part {
        sum: vec![0.0; moves.len()],
        carried: ch.carried,
        ..Part::default()
    };
    let mut cache: HashMap<Hands, Vec<f64>> = HashMap::new();
    for _ in 0..chain_hands(s, c) {
        let d = ch.next_hand(s.spacing);
        let row = cache
            .entry(d.hands())
            .or_insert_with(|| play_row(net, seat, moves, d, &mut part.calls.play));
        for (t, v) in part.sum.iter_mut().zip(row.iter()) {
            *t += v;
        }
        part.weight += 1.0;
        part.hands += 1;
    }
    part.end = Some(ch.walk.state().hands());
    part.calls.weigh = ch.walk.evals();
    Some(part)
}

/// The listed hands of a decision (the heaviest [`Settings::hands`], their weights
/// summing to one) and the calls the listing cost. Only for positions with at most
/// [`Settings::max_listed`] deals ([`uses_list`]).
pub fn list_hands(net: &Arc<PvNet>, state: &State, s: &Settings) -> (Vec<(Hands, f64)>, u64) {
    let seat = state.current_player().expect("a decision");
    let (deals, calls) = listed(net, state, seat, s);
    (
        deals.into_iter().map(|(d, p)| (d.hands(), p)).collect(),
        calls,
    )
}

/// Whether the review lists every deal at `state` (else it walks).
pub fn uses_list(state: &State, s: &Settings) -> bool {
    let seat = state.current_player().expect("a decision");
    deal_count(state, seat) <= s.max_listed as f64
}

/// Plays out a slice of the listed hands (one worker's piece of a listed decision).
pub fn list_part(net: &PvNet, state: &State, moves: &[Action], deals: &[(Hands, f64)]) -> Part {
    let seat = state.current_player().expect("a decision");
    let mut part = Part {
        sum: vec![0.0; moves.len()],
        ..Part::default()
    };
    for (h, p) in deals {
        let mut d = state.clone();
        for q in (0..big2_big2::NUM_PLAYERS).filter(|&q| q != seat) {
            d.set_hand(q, h[q]);
        }
        for (t, v) in part
            .sum
            .iter_mut()
            .zip(play_row(net, seat, moves, &d, &mut part.calls.play))
        {
            *t += p * v;
        }
        part.weight += p;
        part.hands += 1;
    }
    part
}

/// The review from its pieces (in any order): the EVs over every hand, or the bot's
/// liking when no hand was played out.
pub fn combine(
    net: &PvNet,
    state: &State,
    moves: Vec<Action>,
    played: Action,
    source: Source,
    parts: &[Part],
) -> ReviewEv {
    let mut sum = vec![0.0; moves.len()];
    let mut weight = 0.0;
    let mut hands = 0;
    for p in parts {
        for (t, v) in sum.iter_mut().zip(&p.sum) {
            *t += v;
        }
        weight += p.weight;
        hands += p.hands;
    }
    if hands == 0 || weight <= 0.0 {
        let evs = liking(net, state, &moves);
        return finish(moves, evs, played, Source::Network, 0);
    }
    let evs = sum.iter().map(|t| t / weight).collect();
    finish(moves, evs, played, source, hands)
}

/// The candidates [`review_ev`] plays out (the human's move always among them).
pub fn review_candidates(
    net: &PvNet,
    state: &State,
    played: Action,
    list: Option<&[Action]>,
) -> Vec<Action> {
    candidates(net, state, played, list)
}

/// A piece of work the queue hands to a worker.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    /// List the decision's deals ([`list_hands`]); one worker, before the play-outs.
    List,
    /// Play out these listed hands ([`list_part`]).
    Slice(Vec<(Hands, f64)>),
    /// Walk chain `chain` and play out its hands ([`walk_part`]), from `kept` when the
    /// observer's earlier decision left one.
    Chain { chain: usize, kept: Option<Hands> },
}

/// One job: decision `item` of the queue, its piece number `piece`, and what to do.
#[derive(Clone, Debug, PartialEq)]
pub struct Job {
    pub item: usize,
    pub piece: usize,
    pub what: Piece,
}

/// What a worker hands back for a [`Job`].
#[derive(Clone, Debug, PartialEq)]
pub enum JobResult {
    /// The listing: the hands and the calls it cost.
    Listed(Vec<(Hands, f64)>, u64),
    /// A slice or chain's play-outs.
    Part(Part),
    /// A chain found no start.
    Failed,
}

/// Runs one job of decision `state` (a worker's whole task; no shared state).
pub fn run_job(
    net: &Arc<PvNet>,
    state: &State,
    moves: &[Action],
    s: &Settings,
    seed: u64,
    what: &Piece,
) -> JobResult {
    match what {
        Piece::List => {
            let (h, calls) = list_hands(net, state, s);
            JobResult::Listed(h, calls)
        }
        Piece::Slice(deals) => JobResult::Part(list_part(net, state, moves, deals)),
        Piece::Chain { chain, kept } => {
            match walk_part(net, state, moves, s, seed, *chain, kept.as_ref()) {
                Some(p) => JobResult::Part(p),
                None => JobResult::Failed,
            }
        }
    }
}

/// Where a queued decision stands.
#[derive(Clone, Debug, PartialEq)]
enum Stage {
    /// Waiting for its listing.
    Listing,
    /// Listed, the hands cut into slices.
    Listed(Vec<Vec<(Hands, f64)>>),
    Walk,
    /// Reviewed.
    Done,
}

/// A decision in the queue.
#[derive(Clone, Debug)]
pub struct Item {
    pub state: State,
    pub played: Action,
    pub moves: Vec<Action>,
    pub seed: u64,
    stage: Stage,
    /// Per piece: handed out, and what came back.
    given: Vec<bool>,
    parts: Vec<Option<Part>>,
    /// The review once every piece is back.
    pub review: Option<ReviewEv>,
    /// Calls of the listing, when listed.
    pub list_calls: u64,
}

/// The review of a whole deal in the background (plan Task 79): the human's decisions
/// in the order they were made, each cut into pieces for worker threads. A decision
/// joins the queue once the human's move is known; [`ReviewQueue::next_job`] hands out the
/// oldest decision's pieces first. With `carry`, walk chain `c` of a decision starts
/// where chain `c` ended at the same seat's latest earlier walked decision ([`repair`]),
/// so it waits for that piece; a cold start pays [`Settings::burn_in`] again. The
/// queue runs nothing itself: the caller's workers run [`run_job`] and hand the
/// results to [`ReviewQueue::done`].
#[derive(Clone, Debug)]
pub struct ReviewQueue {
    pub settings: Settings,
    pub carry: bool,
    pub items: Vec<Item>,
}

impl ReviewQueue {
    pub fn new(settings: Settings, carry: bool) -> ReviewQueue {
        ReviewQueue {
            settings,
            carry,
            items: Vec::new(),
        }
    }

    /// Adds the decision `state` where the human played `played` (candidates as
    /// [`review_ev`] picks them, or `list`); returns its number. A forced move is
    /// reviewed at once.
    pub fn push(
        &mut self,
        net: &PvNet,
        state: State,
        played: Action,
        list: Option<&[Action]>,
        seed: u64,
    ) -> usize {
        let forced = state.legal_actions_vec().len() == 1;
        let (stage, moves, review) = if forced {
            let r = ReviewEv {
                moves: vec![(played, None)],
                best: 0,
                played: 0,
                gap: 0.0,
                source: Source::Forced,
                hands: 0,
            };
            (Stage::Done, vec![played], Some(r))
        } else {
            let moves = candidates(net, &state, played, list);
            let stage = if uses_list(&state, &self.settings) {
                Stage::Listing
            } else {
                Stage::Walk
            };
            (stage, moves, None)
        };
        let pieces = match stage {
            Stage::Walk => self.settings.chains.max(1),
            Stage::Listing => 1,
            _ => 0,
        };
        self.items.push(Item {
            state,
            played,
            moves,
            seed,
            stage,
            given: vec![false; pieces],
            parts: vec![None; pieces],
            review,
            list_calls: 0,
        });
        self.items.len() - 1
    }

    /// The latest walked decision before `item` of the same seat in the same deal.
    fn earlier_walk(&self, item: usize) -> Option<usize> {
        let it = &self.items[item];
        let seat = it.state.current_player();
        (0..item).rev().find(|&j| {
            let e = &self.items[j];
            e.stage_is_walk()
                && e.state.current_player() == seat
                && it.state.history().starts_with(e.state.history())
        })
    }

    /// The next job, oldest decision first; `None` when nothing can start now (every
    /// piece handed out, or a carried chain waits for its earlier piece).
    pub fn next_job(&mut self) -> Option<Job> {
        for i in 0..self.items.len() {
            match &self.items[i].stage {
                Stage::Done => continue,
                Stage::Listing => {
                    if !self.items[i].given[0] {
                        self.items[i].given[0] = true;
                        return Some(Job {
                            item: i,
                            piece: 0,
                            what: Piece::List,
                        });
                    }
                }
                Stage::Listed(slices) => {
                    if let Some(p) = self.items[i].given.iter().position(|g| !g) {
                        let what = Piece::Slice(slices[p].clone());
                        self.items[i].given[p] = true;
                        return Some(Job {
                            item: i,
                            piece: p,
                            what,
                        });
                    }
                }
                Stage::Walk => {
                    let earlier = if self.carry {
                        self.earlier_walk(i)
                    } else {
                        None
                    };
                    for c in 0..self.items[i].given.len() {
                        if self.items[i].given[c] {
                            continue;
                        }
                        let kept = match earlier {
                            None => None,
                            Some(j) => match self.items[j].parts.get(c) {
                                // That chain is still running: this one waits.
                                Some(None) => continue,
                                Some(Some(p)) => p.end,
                                None => None,
                            },
                        };
                        self.items[i].given[c] = true;
                        return Some(Job {
                            item: i,
                            piece: c,
                            what: Piece::Chain { chain: c, kept },
                        });
                    }
                }
            }
        }
        None
    }

    /// Takes a worker's result for `job`; returns `true` when that finished the
    /// decision's review.
    pub fn done(&mut self, net: &PvNet, job: &Job, result: JobResult) -> bool {
        let chains = self.settings.chains.max(1);
        let it = &mut self.items[job.item];
        match result {
            JobResult::Listed(hands, calls) => {
                it.list_calls = calls;
                let size = hands.len().div_ceil(chains).max(1);
                let slices: Vec<Vec<(Hands, f64)>> =
                    hands.chunks(size).map(|c| c.to_vec()).collect();
                it.given = vec![false; slices.len()];
                it.parts = vec![None; slices.len()];
                it.stage = Stage::Listed(slices);
                if it.given.is_empty() {
                    return self.finish_item(net, job.item);
                }
                false
            }
            JobResult::Part(p) => {
                it.parts[job.piece] = Some(p);
                if it.parts.iter().all(Option::is_some) {
                    return self.finish_item(net, job.item);
                }
                false
            }
            JobResult::Failed => {
                it.parts[job.piece] = Some(Part {
                    sum: vec![0.0; it.moves.len()],
                    ..Part::default()
                });
                if it.parts.iter().all(Option::is_some) {
                    return self.finish_item(net, job.item);
                }
                false
            }
        }
    }

    fn finish_item(&mut self, net: &PvNet, i: usize) -> bool {
        let it = &mut self.items[i];
        let source = match it.stage {
            Stage::Walk => Source::Walk,
            _ => Source::List,
        };
        let parts: Vec<Part> = it.parts.iter().flatten().cloned().collect();
        it.review = Some(combine(
            net,
            &it.state,
            it.moves.clone(),
            it.played,
            source,
            &parts,
        ));
        if source == Source::List {
            it.stage = Stage::Done;
        }
        true
    }

    /// Decisions not reviewed yet.
    pub fn left(&self) -> usize {
        self.items.iter().filter(|i| i.review.is_none()).count()
    }
}

impl Item {
    /// The pieces that came back (calls and carried starts).
    pub fn parts(&self) -> impl Iterator<Item = &Part> {
        self.parts.iter().flatten()
    }

    /// A walked decision (finished or not): its chains' ends are what a later decision
    /// of the same seat carries on from.
    fn stage_is_walk(&self) -> bool {
        self.stage == Stage::Walk
    }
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
