//! A test copy of the app hint's search with switches, to take its shown score apart
//! (plan Task 75; `docs/study-results/2026-12-10-hint-ev-range-check.md`, "Cause").
//!
//! [`search`] is `big2_search::puct`'s one-thread search as `solver::judge` runs it
//! (no rollouts, no endgame solver inside the tree, utilities = score / the largest
//! possible score), written out here so each part can be swapped without touching the
//! app. With [`VariantConfig::app`] (leaf [`Leaf::Mover`] since Task 76) and
//! [`app_sampler`] it returns the app's own moves, visits and scores, number for number
//! (`tests::the_copy_reproduces_judge`). The switches:
//!
//! * [`Leaf`]: whose side a new node's value is read from. Before Task 76 the app read it
//!   from the player to move at the new node (usually the next opponent, who sees their
//!   own cards and not the mover's); [`Leaf::Mover`] (the app since Task 76) lets the opponents play the network's
//!   top move up to the mover's next turn and reads the value from the mover's side.
//! * The sampler: the belief network's layouts ([`app_sampler`]) or layouts drawn from
//!   the history posterior, the benchmark's own distribution ([`Layouts`]).
//! * `c_puct`: the exploration constant (the app's 2.5 on utilities in units of 117
//!   points makes visits follow the prior closely).
//!
//! Besides each root move's average (what the app shows), [`search`] reports the value
//! of its most-visited line ([`VariantMove::line`]).

use big2_big2::belief_net::BeliefNet;
use big2_big2::pvnet::PvNet;
use big2_big2::range::Hands;
use big2_big2::{Action, State, NUM_PLAYERS};
use big2_games::{Estimate, Game, PortableRng, PriorValue};
use big2_search::{BeliefConfig, DealPrior, NetSampler, Sampler};
use rand::{Rng, SeedableRng};

/// Whose side a new node's value is read from.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Leaf {
    /// The app: the network's estimate from the side of the player to move at the node.
    Next,
    /// The opponents play the network's top move until the mover is to move again (or
    /// the deal ends); the network's estimate from the mover's side there.
    Mover,
}

/// Settings of one [`search`].
#[derive(Clone, Copy, Debug)]
pub struct VariantConfig {
    /// Simulations (one leaf each).
    pub simulations: u64,
    /// Exploration constant of `Q + c · P · √N / (1 + n)` (utilities in `[-1, 1]`).
    pub c_puct: f64,
    /// Seed of the tree's random numbers.
    pub seed: u64,
    /// See [`Leaf`].
    pub leaf: Leaf,
}

impl VariantConfig {
    /// The app's reference search (`solver::judge`) with `seed` as Task 75 measured it,
    /// before Task 76 (the app now reads leaves as [`Leaf::Mover`]).
    pub fn app(seed: u64) -> Self {
        VariantConfig {
            simulations: big2_app_api::solver::REFERENCE_SIMULATIONS,
            c_puct: big2_app_api::solver::C_PUCT,
            seed,
            leaf: Leaf::Next,
        }
    }
}

/// One root move's numbers.
#[derive(Clone, Debug)]
pub struct VariantMove {
    /// The move.
    pub action: Action,
    /// Simulations that started with it.
    pub visits: u64,
    /// The mover's mean score over those simulations (the number the app shows).
    pub mean: f64,
    /// The mover's mean win chance over them.
    pub win: f64,
    /// The mover's mean score at the end of the move's most-visited line: from the
    /// move's node, step to the most visited child while it has at least
    /// [`LINE_VISITS`] visits.
    pub line: f64,
    /// Depth of that line below the move (0: the move's own node).
    pub line_depth: u32,
}

/// A line goes one step deeper only to a child with at least this many visits.
pub const LINE_VISITS: u64 = 30;

struct Node {
    action: Option<Action>,
    player: usize,
    children: Vec<usize>,
    visits: u64,
    /// Sum of `player`'s utility.
    utility: f64,
    /// Sums of the mover's (observer's) score and win chance.
    mover_score: f64,
    mover_win: f64,
    priors: Vec<(Action, f64)>,
    value_to_move: f64,
}

impl Node {
    fn new(action: Option<Action>, player: usize) -> Self {
        Node {
            action,
            player,
            children: Vec::new(),
            visits: 0,
            utility: 0.0,
            mover_score: 0.0,
            mover_win: 0.0,
            priors: Vec::new(),
            value_to_move: 0.0,
        }
    }
}

/// The search at `root` for `observer` (the player to move). Moves come most visited
/// first, ties by mean (as the app lists them); every legal move is present.
pub fn search<S: Sampler<State> + ?Sized>(
    root: &State,
    observer: usize,
    cfg: &VariantConfig,
    net: &PvNet,
    sampler: &S,
) -> Vec<VariantMove> {
    assert_eq!(root.current_player(), Some(observer));
    let scale = root.max_abs_score();
    let mut rng = PortableRng::seed_from_u64(cfg.seed);
    let mut tree = vec![Node::new(None, observer)];
    let mut legal = Vec::new();
    let mut path: Vec<usize> = Vec::new();
    for _ in 0..cfg.simulations {
        let mut s = sampler.sample(root, observer, &mut rng);
        let mut node = 0usize;
        path.clear();
        let value: Estimate = loop {
            let Some(to_move) = s.current_player() else {
                break Estimate::from(&s.outcome().expect("a finished game has an outcome"));
            };
            s.legal_actions(&mut legal);
            ensure_priors(&mut tree[node], &s, &legal, net, scale, to_move);
            let best = select(&tree, node, &legal, cfg.c_puct);
            let existing = tree[node]
                .children
                .iter()
                .copied()
                .find(|&c| tree[c].action == Some(best));
            s.apply(best);
            match existing {
                Some(c) => {
                    path.push(c);
                    node = c;
                }
                None => {
                    let child = tree.len();
                    tree.push(Node::new(Some(best), to_move));
                    tree[node].children.push(child);
                    path.push(child);
                    break evaluate_leaf(&mut tree[child], &s, net, scale, observer, cfg.leaf);
                }
            }
        };
        for &n in &path {
            let node = &mut tree[n];
            node.visits += 1;
            node.utility += value.scores[node.player] / scale;
            node.mover_score += value.scores[observer];
            node.mover_win += value.wins[observer];
        }
    }
    let mut moves: Vec<VariantMove> = root
        .legal_actions_vec()
        .into_iter()
        .map(|a| {
            let c = tree[0]
                .children
                .iter()
                .copied()
                .find(|&c| tree[c].action == Some(a));
            match c {
                Some(c) => {
                    let n = tree[c].visits.max(1) as f64;
                    let (line, line_depth) = line_value(&tree, c);
                    VariantMove {
                        action: a,
                        visits: tree[c].visits,
                        mean: tree[c].mover_score / n,
                        win: tree[c].mover_win / n,
                        line,
                        line_depth,
                    }
                }
                None => VariantMove {
                    action: a,
                    visits: 0,
                    mean: 0.0,
                    win: 0.0,
                    line: 0.0,
                    line_depth: 0,
                },
            }
        })
        .collect();
    moves.sort_by(|x, y| y.visits.cmp(&x.visits).then(y.mean.total_cmp(&x.mean)));
    moves
}

fn line_value(tree: &[Node], mut node: usize) -> (f64, u32) {
    let mut depth = 0;
    loop {
        let next = tree[node]
            .children
            .iter()
            .copied()
            .filter(|&c| tree[c].visits >= LINE_VISITS)
            .max_by_key(|&c| tree[c].visits);
        match next {
            Some(c) => {
                node = c;
                depth += 1;
            }
            None => break,
        }
    }
    let n = tree[node].visits.max(1) as f64;
    (tree[node].mover_score / n, depth)
}

fn ensure_priors(
    node: &mut Node,
    s: &State,
    legal: &[Action],
    net: &PvNet,
    scale: f64,
    to_move: usize,
) {
    if legal
        .iter()
        .all(|a| node.priors.iter().any(|(b, _)| b == a))
    {
        return;
    }
    let first = node.priors.is_empty();
    let (prior, est) = net.prior_value(s, legal);
    for (&a, &p) in legal.iter().zip(&prior) {
        if !node.priors.iter().any(|(b, _)| *b == a) {
            node.priors.push((a, p));
        }
    }
    if first {
        node.value_to_move = est.scores[to_move] / scale;
    }
}

fn select(tree: &[Node], node: usize, legal: &[Action], c: f64) -> Action {
    let n = &tree[node];
    let child_of = |a: Action| {
        n.children
            .iter()
            .copied()
            .find(|&c| tree[c].action == Some(a))
    };
    let prior_of = |a: Action| {
        n.priors
            .iter()
            .find(|(b, _)| *b == a)
            .map_or(0.0, |(_, p)| *p)
    };
    let mass: f64 = legal.iter().map(|&a| prior_of(a)).sum();
    let mass = if mass > 0.0 { mass } else { 1.0 };
    let total: u64 = legal
        .iter()
        .filter_map(|&a| child_of(a))
        .map(|c| tree[c].visits)
        .sum();
    let sqrt_total = ((total + 1) as f64).sqrt();
    let mut best = legal[0];
    let mut best_score = f64::NEG_INFINITY;
    for &a in legal {
        let (q, visits) = match child_of(a) {
            Some(c) if tree[c].visits > 0 => {
                (tree[c].utility / tree[c].visits as f64, tree[c].visits)
            }
            _ => (n.value_to_move, 0),
        };
        let score = q + c * (prior_of(a) / mass) * sqrt_total / (1.0 + visits as f64);
        if score > best_score {
            best_score = score;
            best = a;
        }
    }
    best
}

fn evaluate_leaf(
    node: &mut Node,
    s: &State,
    net: &PvNet,
    scale: f64,
    observer: usize,
    leaf: Leaf,
) -> Estimate {
    let Some(to_move) = s.current_player() else {
        return Estimate::from(&s.outcome().expect("a finished game has an outcome"));
    };
    let legal = s.legal_actions_vec();
    let (prior, est) = net.prior_value(s, &legal);
    node.priors = legal.iter().copied().zip(prior).collect();
    node.value_to_move = est.scores[to_move] / scale;
    if leaf == Leaf::Next || to_move == observer {
        return est;
    }
    mover_view(net, s.clone(), observer)
}

/// `s` played on with the network's top move until `observer` is to move (or the deal
/// ends), then the network's estimate from there (from `observer`'s side).
pub fn mover_view(net: &PvNet, mut s: State, observer: usize) -> Estimate {
    let mut legal = Vec::with_capacity(64);
    loop {
        match s.current_player() {
            None => return Estimate::from(&s.outcome().expect("a finished game has an outcome")),
            Some(p) => {
                s.legal_actions(&mut legal);
                if p == observer {
                    return net.prior_value(&s, &legal).1;
                }
                let a = crate::top_move(net, &s, &legal);
                s.apply(a);
            }
        }
    }
}

/// The belief network as the app weighs layouts with it (`solver.rs`'s private `NetPrior`).
pub struct BeliefPrior<'a>(pub &'a BeliefNet);

impl DealPrior<State> for BeliefPrior<'_> {
    fn log_weights(&self, root: &State, observer: usize, deals: &[State]) -> Vec<f64> {
        let lp = self.0.card_log_probs(root);
        deals
            .iter()
            .map(|d| BeliefNet::deal_log_weight(&lp, observer, d))
            .collect()
    }
}

/// The salt `solver::judge` mixes into its seed for the belief sampler's random numbers.
pub const BELIEF_SALT: u64 = 0xB3_11EF;

/// The layouts the app's search draws from (`solver::judge`: 2,048 uniform candidates
/// weighed by the belief network, the same random numbers). `None` without a history.
pub fn app_sampler(
    root: &State,
    observer: usize,
    belief: &BeliefNet,
    seed: u64,
) -> Option<NetSampler<State>> {
    if root.history().is_empty() {
        return None;
    }
    let mut rng = PortableRng::seed_from_u64(seed ^ BELIEF_SALT);
    let cfg = BeliefConfig {
        candidates: big2_app_api::solver::BELIEF_CANDIDATES,
        ..BeliefConfig::default()
    };
    NetSampler::new(root, observer, &BeliefPrior(belief), &cfg, &mut rng)
}

/// How the app's layouts compare with the history posterior, on the app's own 2,048
/// candidates (the same random numbers as [`app_sampler`]).
#[derive(Clone, Debug)]
pub struct BeliefCheck {
    /// Candidates the rules allow.
    pub possible: usize,
    /// The app's tempering exponent (1 = the belief network as is).
    pub tempering: f64,
    /// Effective number of candidates under the app's weights.
    pub belief_ess: f64,
    /// Effective number of candidates under the history posterior (how many of the
    /// candidates the play so far leaves with real weight).
    pub history_ess: f64,
    /// Overlap of the two weightings, `Σ √(p q)` (1 = the same, 0 = disjoint).
    pub overlap: f64,
    /// The history posterior's share of weight on the candidates that carry the top
    /// half of the app's weight.
    pub history_on_belief_half: f64,
}

/// `exp(t · l)` scaled to sum to 1 (`-inf` gets 0).
fn normalise(l: &[f64], t: f64) -> Vec<f64> {
    let mx = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = l
        .iter()
        .map(|&x| {
            if x == f64::NEG_INFINITY {
                0.0
            } else {
                (t * (x - mx)).exp()
            }
        })
        .collect();
    let s: f64 = w.iter().sum();
    w.iter().map(|x| x / s).collect()
}

/// The app's 2,048 candidate layouts (the same random numbers as [`app_sampler`]) with
/// the belief network's log-weight and the history posterior's log-weight of each
/// (`-inf` for a layout the rules exclude). `None` without a history.
pub fn candidates(
    net: &std::sync::Arc<PvNet>,
    root: &State,
    observer: usize,
    belief: &BeliefNet,
    seed: u64,
) -> Option<(Vec<State>, Vec<f64>, Vec<f64>)> {
    if root.history().is_empty() {
        return None;
    }
    let mut rng = PortableRng::seed_from_u64(seed ^ BELIEF_SALT);
    let n = big2_app_api::solver::BELIEF_CANDIDATES;
    let deals: Vec<State> = (0..n)
        .map(|_| root.determinize(observer, &mut rng))
        .collect();
    let mut lb = BeliefPrior(belief).log_weights(root, observer, &deals);
    let mut weights = big2_big2::history::HistoryWeights::new(net.clone(), observer);
    weights.sync(root);
    let mut lh = Vec::with_capacity(n);
    for (d, b) in deals.iter().zip(lb.iter_mut()) {
        if !big2_games::Rewind::history_consistent(d) {
            *b = f64::NEG_INFINITY;
            lh.push(f64::NEG_INFINITY);
        } else {
            lh.push(weights.log_lik(d));
        }
    }
    Some((deals, lb, lh))
}

/// The app's own 2,048 candidates weighed by the history posterior instead of the belief
/// network (a fix the phone could afford: no walk). `None` without a history.
pub fn history_sampler(
    net: &std::sync::Arc<PvNet>,
    root: &State,
    observer: usize,
    belief: &BeliefNet,
    seed: u64,
) -> Option<Layouts> {
    let (deals, _, lh) = candidates(net, root, observer, belief, seed)?;
    let p = normalise(&lh, 1.0);
    Some(Layouts::new(deals.iter().map(|d| d.hands()).collect(), &p))
}

/// A phone-sized history weighing (Task 76, option 2): `k` layouts drawn from the app's
/// candidates by the app's own belief weights, each then weighed by the history and
/// divided by the chance it was drawn (importance weights), so the draws aim at the
/// history posterior while only `k` layouts are weighed. Returns the layouts and the
/// network calls a fresh weighing of the distinct drawn layouts makes (the phone's cost).
/// `None` without a history.
pub fn sir_sampler(
    net: &std::sync::Arc<PvNet>,
    cands: &(Vec<State>, Vec<f64>, Vec<f64>),
    root: &State,
    observer: usize,
    tempering: f64,
    k: usize,
    seed: u64,
) -> Option<(Layouts, u64)> {
    let (deals, lb, lh) = cands;
    let q = normalise(lb, tempering);
    let cum: Vec<f64> = q
        .iter()
        .scan(0.0, |a, &x| {
            *a += x;
            Some(*a)
        })
        .collect();
    let mut rng = PortableRng::seed_from_u64(seed ^ 0x51_4B);
    let mut drawn = Vec::with_capacity(k);
    for _ in 0..k {
        let u = rng.gen::<f64>() * cum[cum.len() - 1];
        drawn.push(cum.partition_point(|&c| c <= u).min(cum.len() - 1));
    }
    let mx = drawn
        .iter()
        .map(|&i| lh[i])
        .fold(f64::NEG_INFINITY, f64::max);
    if mx == f64::NEG_INFINITY {
        return None; // no drawn layout explains the play: the caller falls back
    }
    let w: Vec<f64> = drawn.iter().map(|&i| (lh[i] - mx).exp() / q[i]).collect();
    // What the phone would pay: one fresh weighing of the distinct drawn layouts.
    let mut fresh = big2_big2::history::HistoryWeights::new(net.clone(), observer);
    fresh.sync(root);
    let mut seen = std::collections::HashSet::new();
    for &i in &drawn {
        if seen.insert(i) {
            fresh.log_lik(&deals[i]);
        }
    }
    let calls = fresh.stats().replay_evals;
    let hands = drawn.iter().map(|&i| deals[i].hands()).collect();
    Some((Layouts::new(hands, &w), calls))
}

/// The app's own 2,048 candidates weighed by the belief network raised to the fixed power
/// `t` (Task 76: the app tempers to `t` ≤ 1 so that a quarter of the candidates count;
/// the history leaves about 15). No history weighing, so no extra cost on the phone.
/// `None` without a history.
pub fn belief_power_sampler(
    root: &State,
    observer: usize,
    belief: &BeliefNet,
    seed: u64,
    t: f64,
) -> Option<Layouts> {
    if root.history().is_empty() {
        return None;
    }
    let mut rng = PortableRng::seed_from_u64(seed ^ BELIEF_SALT);
    let deals: Vec<State> = (0..big2_app_api::solver::BELIEF_CANDIDATES)
        .map(|_| root.determinize(observer, &mut rng))
        .collect();
    let lb: Vec<f64> = BeliefPrior(belief)
        .log_weights(root, observer, &deals)
        .into_iter()
        .zip(&deals)
        .map(|(l, d)| {
            if big2_games::Rewind::history_consistent(d) {
                l
            } else {
                f64::NEG_INFINITY
            }
        })
        .collect();
    let p = normalise(&lb, t);
    Some(Layouts::new(deals.iter().map(|d| d.hands()).collect(), &p))
}

/// See [`BeliefCheck`]. `None` without a history (the app then draws by the rules).
pub fn belief_check(
    net: &std::sync::Arc<PvNet>,
    root: &State,
    observer: usize,
    belief: &BeliefNet,
    seed: u64,
) -> Option<BeliefCheck> {
    let (deals, lb, lh) = candidates(net, root, observer, belief, seed)?;
    let n = deals.len();
    // The app's tempering (rebuilt with the same random numbers).
    let ns = app_sampler(root, observer, belief, seed)?;
    let tau = ns.tempering();
    let (q, p) = (normalise(&lb, tau), normalise(&lh, 1.0));
    let ess = |w: &[f64]| 1.0 / w.iter().map(|x| x * x).sum::<f64>();
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| q[b].total_cmp(&q[a]));
    let (mut acc, mut on_half) = (0.0, 0.0);
    for i in order {
        if acc >= 0.5 {
            break;
        }
        acc += q[i];
        on_half += p[i];
    }
    Some(BeliefCheck {
        possible: lh.iter().filter(|x| **x > f64::NEG_INFINITY).count(),
        tempering: tau,
        belief_ess: ess(&q),
        history_ess: ess(&p),
        overlap: q.iter().zip(&p).map(|(a, b)| (a * b).sqrt()).sum(),
        history_on_belief_half: on_half,
    })
}

/// A fixed list of layouts with weights; a draw takes one in proportion to its weight.
pub struct Layouts {
    hands: Vec<Hands>,
    cum: Vec<f64>,
}

impl Layouts {
    /// `hands` with `weights` (not necessarily normalised; at least one positive).
    pub fn new(hands: Vec<Hands>, weights: &[f64]) -> Self {
        assert_eq!(hands.len(), weights.len());
        let cum: Vec<f64> = weights
            .iter()
            .scan(0.0, |a, &w| {
                *a += w;
                Some(*a)
            })
            .collect();
        assert!(cum.last().is_some_and(|&t| t > 0.0), "no weight");
        Layouts { hands, cum }
    }

    /// Layouts drawn equally often.
    pub fn equal(hands: Vec<Hands>) -> Self {
        let w = vec![1.0; hands.len()];
        Layouts::new(hands, &w)
    }
}

impl Sampler<State> for Layouts {
    fn sample(&self, root: &State, observer: usize, rng: &mut PortableRng) -> State {
        let u = rng.gen::<f64>() * self.cum.last().unwrap();
        let i = self
            .cum
            .partition_point(|&c| c <= u)
            .min(self.cum.len() - 1);
        let mut d = root.clone();
        for q in (0..NUM_PLAYERS).filter(|&q| q != observer) {
            d.set_hand(q, self.hands[i][q]);
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{find_position, reference_seed, Cell};
    use big2_app_api::solver::{judge, network, REFERENCE_SIMULATIONS};

    fn belief() -> BeliefNet {
        let path =
            std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../models/big2-belief.pknn");
        BeliefNet::from_bytes(&std::fs::read(path).unwrap()).unwrap()
    }

    /// The copy with the app's settings returns `judge`'s moves, visits and scores exactly,
    /// so a change of one switch measures that switch alone.
    #[test]
    fn the_copy_reproduces_judge() {
        let net = network();
        let b = belief();
        let mut checked = 0;
        for (i, seed) in (9_300u64..9_340).enumerate() {
            let cell = Cell {
                band: i % 4,
                lead: i % 2 == 0,
            };
            let Some(p) = find_position(&net, seed, cell) else {
                continue;
            };
            let s = &p.state;
            let rs = reference_seed(p.game_seed, s.history().len());
            let j = judge(s, None, REFERENCE_SIMULATIONS, None, rs, Some(&b));
            if j.exact {
                continue;
            }
            // No history (the opening play): the app draws by the rules alone.
            let sampler: Box<dyn Sampler<State>> = match app_sampler(s, p.seat, &b, rs) {
                Some(ns) => Box::new(ns),
                None => Box::new(big2_search::RulesMask::default()),
            };
            // Since Task 76 the app reads each leaf from the mover's side.
            let app = VariantConfig {
                leaf: Leaf::Mover,
                ..VariantConfig::app(rs)
            };
            let v = search(s, p.seat, &app, &net, sampler.as_ref());
            assert_eq!(v.len(), j.analysis.moves.len());
            for (x, y) in v.iter().zip(&j.analysis.moves) {
                assert_eq!(x.action, y.action, "{}", p.id);
                assert_eq!(x.visits, y.visits, "{}", p.id);
                assert!(
                    (x.mean - y.mean_score).abs() < 1e-9,
                    "{}: {} vs {}",
                    p.id,
                    x.mean,
                    y.mean_score
                );
                assert!((x.win - y.win_rate).abs() < 1e-9);
            }
            checked += 1;
            if checked == 4 {
                break;
            }
        }
        assert_eq!(checked, 4);
    }

    #[test]
    fn the_belief_check_matches_the_apps_sampler() {
        let net = network();
        let b = belief();
        let p = (9_600u64..9_700)
            .find_map(|s| {
                find_position(
                    &net,
                    s,
                    Cell {
                        band: 3,
                        lead: false,
                    },
                )
            })
            .unwrap();
        let s = &p.state;
        let c = belief_check(&net, s, p.seat, &b, 77).unwrap();
        let ns = app_sampler(s, p.seat, &b, 77).unwrap();
        assert_eq!(c.tempering, ns.tempering());
        assert!(
            (c.belief_ess - ns.ess()).abs() < 1e-6 * ns.ess(),
            "{} {}",
            c.belief_ess,
            ns.ess()
        );
        assert!(c.possible > 0 && c.possible <= big2_app_api::solver::BELIEF_CANDIDATES);
        assert!(c.history_ess >= 1.0 && c.history_ess <= c.possible as f64 + 1e-9);
        assert!((0.0..=1.0 + 1e-9).contains(&c.overlap));
        assert!((0.0..=1.0 + 1e-9).contains(&c.history_on_belief_half));
        // The history-weighted sampler draws the app's candidates, each with weight under
        // the play so far, and never changes the mover's hand.
        let h = history_sampler(&net, s, p.seat, &b, 77).unwrap();
        let mut w = big2_big2::history::HistoryWeights::new(net.clone(), p.seat);
        w.sync(s);
        let mut rng = PortableRng::seed_from_u64(3);
        let mut seen = std::collections::HashSet::new();
        for _ in 0..200 {
            let d = h.sample(s, p.seat, &mut rng);
            assert_eq!(d.hand(p.seat), s.hand(p.seat));
            assert!(w.log_lik(&d) > f64::NEG_INFINITY);
            seen.insert(d.hands());
        }
        // A few layouts carry the weight (the history's effective number, not 2,048).
        assert!(seen.len() < 200, "{}", seen.len());
    }

    #[test]
    fn the_switches_change_the_search_and_repeat() {
        let net = network();
        let p = (9_400u64..9_500)
            .find_map(|s| {
                find_position(
                    &net,
                    s,
                    Cell {
                        band: 2,
                        lead: false,
                    },
                )
            })
            .unwrap();
        let s = &p.state;
        let layouts = Layouts::equal(vec![s.hands()]);
        let cfg = VariantConfig {
            simulations: 300,
            ..VariantConfig::app(5)
        };
        let a = search(s, p.seat, &cfg, &net, &layouts);
        let a2 = search(s, p.seat, &cfg, &net, &layouts);
        let m = search(
            s,
            p.seat,
            &VariantConfig {
                leaf: Leaf::Mover,
                ..cfg
            },
            &net,
            &layouts,
        );
        let c = search(
            s,
            p.seat,
            &VariantConfig {
                c_puct: 0.25,
                ..cfg
            },
            &net,
            &layouts,
        );
        assert_eq!(a.iter().map(|x| x.visits).sum::<u64>(), 300);
        assert!(a
            .iter()
            .zip(&a2)
            .all(|(x, y)| x.mean == y.mean && x.visits == y.visits));
        let means = |v: &[VariantMove]| {
            let mut x: Vec<(String, u64)> = v
                .iter()
                .map(|m| (crate::move_name(m.action), m.mean.to_bits()))
                .collect();
            x.sort();
            x
        };
        assert_ne!(means(&a), means(&m));
        assert_ne!(means(&a), means(&c));
        // A move with too few visits has no line below it; the most visited one does.
        for x in &a {
            if x.visits < LINE_VISITS {
                assert_eq!(x.line_depth, 0);
            }
        }
        assert!(a[0].line_depth > 0);
    }

    #[test]
    fn the_mover_view_is_read_on_the_movers_turn_and_layouts_draw_by_weight() {
        let net = network();
        let p = (9_500u64..9_600)
            .find_map(|s| {
                find_position(
                    &net,
                    s,
                    Cell {
                        band: 1,
                        lead: true,
                    },
                )
            })
            .unwrap();
        let s = p.state.clone();
        // On the mover's own turn the mover's view is the network's estimate itself.
        let legal = s.legal_actions_vec();
        let direct = net.prior_value(&s, &legal).1;
        let read = mover_view(&net, s.clone(), p.seat);
        assert_eq!(direct.scores, read.scores);
        // Another layout (one card traded between two hidden hands): drawn by weight,
        // never at weight 0, and the mover's own hand never changes.
        let unknown = (0..NUM_PLAYERS)
            .filter(|&q| q != p.seat)
            .fold(0, |m, q| m | s.hand(q));
        let mut rng = PortableRng::seed_from_u64(1);
        let other = big2_big2::range::propose(&s.hands(), p.seat, unknown, 1, &mut rng);
        assert_ne!(other, s.hands());
        let never = Layouts::new(vec![s.hands(), other], &[1.0, 0.0]);
        let third = Layouts::new(vec![s.hands(), other], &[1.0, 2.0]);
        let mut hits = 0;
        for _ in 0..3000 {
            assert_eq!(never.sample(&s, p.seat, &mut rng).hands(), s.hands());
            let d = third.sample(&s, p.seat, &mut rng);
            assert_eq!(d.hand(p.seat), s.hand(p.seat));
            hits += usize::from(d.hands() == other);
        }
        assert!((1850..2150).contains(&hits), "{hits}");
    }
}
