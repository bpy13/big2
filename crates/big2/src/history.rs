//! The history rule for the hidden cards, carried from move to move (plan Tasks 56 and 60).
//!
//! A deal of the cards the observer cannot see weighs the product, over every earlier
//! decision of the other seats with more than one legal move, of the policy network's
//! prior (temperature 1) of the move actually played with that deal's cards; a move the
//! deal makes illegal (the last-card duty) gives 0. Exact Bayes when every seat played
//! that network, with no tempering.
//!
//! A seat's factor depends only on its own hand (the network sees the mover's hand and
//! the public record, [`crate::features`]), so [`HistoryWeights`] keeps, per seat, the
//! log-likelihood of each hand it has weighed so far, keyed by the hand *now*. Each new
//! action of seat `q` then costs one network call per kept hand of `q` (the prior of that
//! action with that hand; hands that cannot have made it drop out) instead of a replay of
//! the whole history, and the other seats' hands that held a card just played drop out.
//! A hand never weighed before is replayed in full, once.
//!
//! The update runs whenever the caller hands it a later position ([`HistoryWeights::sync`]),
//! so an app can call it while the opponents play (between its own turns) and start its
//! decision from ready weights ([`HistoryWeights::prepare`]).
//!
//! The log-likelihoods are summed in the order of the history either way, so the weights
//! are bit for bit those of a fresh replay (`tests` below; the old per-decision rebuild is a
//! fresh [`HistoryWeights`]).

use crate::pvnet::PvNet;
use crate::state::{for_each_subset, Action, State, NUM_PLAYERS};
use big2_games::{Game, Rewind};
use rand::Rng;
use std::collections::HashMap;
use std::sync::Arc;

/// Deals more than `e^-PRUNE` below the likeliest are left out of a listed belief.
const PRUNE: f64 = 50.0;

/// Default [`HistoryWeights::max_hands`].
pub const DEFAULT_MAX_HANDS: usize = 3_003;

/// What a [`HistoryWeights`] has done so far (summed over its life).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct HistoryStats {
    /// Network calls made by full replays (hands weighed for the first time).
    pub replay_evals: u64,
    /// Network calls made by the move-by-move updates.
    pub update_evals: u64,
    /// Hands weighed in full.
    pub replays: u64,
    /// Drawn candidates that carried over to a later decision.
    pub carried: u64,
    /// Candidates drawn fresh.
    pub drawn: u64,
}

/// The deals a search draws from under the history rule, with their log-likelihoods.
#[derive(Clone, Debug)]
pub struct HistoryDeals {
    /// Full states the observer cannot tell apart from the root.
    pub deals: Vec<State>,
    /// Log-likelihood of the history under each deal (`-inf` = impossible).
    pub log_weights: Vec<f64>,
    /// Every deal was listed (else `deals` are uniform draws).
    pub listed: bool,
    /// Drawn regime: candidates carried from the last decision, and their effective
    /// sample size before any top-up (0 when listed).
    pub carried: usize,
    /// See `carried`.
    pub carried_ess: f64,
}

/// The history weights of one observer, kept across the moves of one deal.
pub struct HistoryWeights {
    net: Arc<PvNet>,
    observer: usize,
    /// Drawn regime: the carried candidates are topped up with fresh draws (back to the
    /// number asked for) only once their effective sample size falls below this; `None`
    /// tops up at every decision, so each decision weighs as many draws as a fresh replay.
    pub min_ess: Option<f64>,
    /// [`HistoryWeights::prepare`] weighs every hand a seat can hold once there are at
    /// most this many (default 3,003 = 5 cards out of 15: the largest seat when the deals
    /// first number about 200,000, so listing starts from ready weights).
    pub max_hands: usize,
    /// The history the weights stand at (player, action).
    seen: Vec<(u8, Action)>,
    /// The observer's hand at the start of the deal the weights belong to.
    key: Option<u64>,
    /// Per seat: its hand now -> log-likelihood of its decisions so far.
    memo: [HashMap<u64, f64>; NUM_PLAYERS],
    /// Drawn candidates (hidden hands now); empty while every deal is listed.
    candidates: Vec<[u64; NUM_PLAYERS]>,
    stats: HistoryStats,
}

impl HistoryWeights {
    /// Fresh weights for `observer`, nothing weighed yet (`min_ess` `None`).
    pub fn new(net: Arc<PvNet>, observer: usize) -> Self {
        HistoryWeights {
            net,
            observer,
            min_ess: None,
            max_hands: DEFAULT_MAX_HANDS,
            seen: Vec::new(),
            key: None,
            memo: Default::default(),
            candidates: Vec::new(),
            stats: HistoryStats::default(),
        }
    }

    /// The seat whose view this is.
    pub fn observer(&self) -> usize {
        self.observer
    }

    /// Counters so far.
    pub fn stats(&self) -> HistoryStats {
        self.stats
    }

    /// Hands kept per seat.
    pub fn kept(&self) -> [usize; NUM_PLAYERS] {
        std::array::from_fn(|q| self.memo[q].len())
    }

    fn reset(&mut self) {
        self.seen.clear();
        self.key = None;
        self.memo = Default::default();
        self.candidates.clear();
    }

    /// Brings the weights up to `s` (a later position of the same deal, as the observer
    /// sees it: only its own hand and the public record are read): every action since the
    /// last call multiplies in its prior. A position of another deal, or an earlier one,
    /// starts afresh. Returns the network calls made.
    pub fn sync(&mut self, s: &State) -> u64 {
        let Some((mut pos, actions)) = s.rewind() else {
            self.reset();
            return 0;
        };
        let start = pos.hand(self.observer);
        let same_deal = self.key == Some(start)
            && self.seen.len() <= actions.len()
            && self
                .seen
                .iter()
                .zip(s.history())
                .all(|(a, t)| a.0 == t.player && a.1 == t.action);
        if !same_deal {
            self.reset();
            self.key = Some(start);
            self.seen = s.history().iter().map(|t| (t.player, t.action)).collect();
            return 0; // nothing weighed yet: hands are replayed in full when asked for
        }
        let before = self.stats.update_evals;
        for (i, &a) in actions.iter().enumerate() {
            if i >= self.seen.len() {
                self.update(&pos, a);
                let p = pos
                    .current_player()
                    .expect("history ends before the game does");
                self.seen.push((p as u8, a));
            }
            pos.apply(a);
        }
        self.stats.update_evals - before
    }

    /// One action `a` at `pos` (the position before it).
    fn update(&mut self, pos: &State, a: Action) {
        let q = pos
            .current_player()
            .expect("history ends before the game does");
        let c = a.cards();
        if q != self.observer {
            let old = std::mem::take(&mut self.memo[q]);
            let mut new = HashMap::with_capacity(old.len());
            let mut probe = pos.clone();
            for (h, l) in old {
                if c & !h != 0 {
                    continue; // this hand did not hold the cards played
                }
                let l = if l == f64::NEG_INFINITY {
                    l
                } else {
                    probe.set_hand(q, h);
                    l + self.factor(&probe, a, false)
                };
                new.insert(h & !c, l);
            }
            self.memo[q] = new;
            if c != 0 {
                for r in (0..NUM_PLAYERS).filter(|&r| r != q && r != self.observer) {
                    self.memo[r].retain(|h, _| h & c == 0);
                }
            }
        }
        if c != 0 || q != self.observer {
            self.candidates.retain_mut(|d| {
                if d[q] & c != c {
                    return false;
                }
                d[q] &= !c;
                true
            });
        }
    }

    /// Log-prior of `a` for the player to move at `s` (0 when it is forced, `-inf` when
    /// illegal).
    fn factor(&mut self, s: &State, a: Action, replay: bool) -> f64 {
        let legal = s.legal_actions_vec();
        let Some(i) = legal.iter().position(|&x| x == a) else {
            return f64::NEG_INFINITY;
        };
        if legal.len() == 1 {
            return 0.0;
        }
        if replay {
            self.stats.replay_evals += 1;
        } else {
            self.stats.update_evals += 1;
        }
        let prior = self.net.evaluate(s, &legal).prior;
        f64::from(prior[i].max(1e-30)).ln()
    }

    /// Seat `q`'s log-likelihood with `d`'s hand; replayed in full the first time.
    fn seat(&mut self, d: &State, q: usize) -> f64 {
        let h = d.hand(q);
        if let Some(&v) = self.memo[q].get(&h) {
            return v;
        }
        let Some((mut s, actions)) = d.rewind() else {
            return 0.0;
        };
        self.stats.replays += 1;
        let mut total = 0.0f64;
        for a in actions {
            if s.current_player() == Some(q) {
                let f = self.factor(&s, a, true);
                if f == f64::NEG_INFINITY {
                    total = f;
                    break;
                }
                total += f;
            }
            s.apply(a);
        }
        self.memo[q].insert(h, total);
        total
    }

    /// Log-likelihood of the whole history with `d`'s hands (the other three seats).
    /// `d` must stand where the weights were last synced.
    pub fn log_lik(&mut self, d: &State) -> f64 {
        let observer = self.observer;
        let mut total = 0.0;
        for q in (0..NUM_PLAYERS).filter(|&q| q != observer) {
            total += self.seat(d, q);
        }
        total
    }

    /// Weighs ahead: syncs to `s`, then weighs every hand a seat can hold for each seat
    /// with at most [`HistoryWeights::max_hands`] of them (so the switch to listing every
    /// deal, and the drawn candidates' lookups, find them ready), and when every deal
    /// would be listed (at most `max_deals`) every hand any deal gives; else it draws and
    /// weighs the `candidates` drawn deals now ([`HistoryWeights::deals`]), so the decision
    /// draws only those the moves since rule out. Call it while the opponents play; the
    /// decision at `s`, or after more opponent moves, then costs one network call per kept
    /// hand of each seat that moved since. Returns the network calls made.
    pub fn prepare<R: Rng + ?Sized>(
        &mut self,
        s: &State,
        max_deals: usize,
        candidates: usize,
        rng: &mut R,
    ) -> u64 {
        let before = self.stats.update_evals + self.stats.replay_evals;
        self.sync(s);
        let observer = self.observer;
        let (unknown, fixed) = s.hidden_pool(observer);
        let others: Vec<usize> = (0..NUM_PLAYERS).filter(|&q| q != observer).collect();
        let need = |p: usize| s.hand(p).count_ones() - fixed[p].count_ones();
        for &q in &others {
            if choose(unknown.count_ones(), need(q)) > self.max_hands as f64 {
                continue;
            }
            let mut probe = s.clone();
            for_each_subset(unknown, need(q), &mut |a| {
                if self.memo[q].contains_key(&(a | fixed[q])) {
                    return;
                }
                // The other seats get the rest in any split: q's factor ignores them.
                let mut rest = unknown & !a;
                for &r in others.iter().filter(|&&r| r != q) {
                    let mut h = fixed[r];
                    for _ in 0..need(r) {
                        let low = rest.isolate_lowest_one();
                        h |= low;
                        rest &= !low;
                    }
                    probe.set_hand(r, h);
                }
                probe.set_hand(q, a | fixed[q]);
                self.seat(&probe, q);
            });
        }
        if deal_count(s, observer) <= max_deals as f64 {
            s.for_each_deal(observer, &mut |d: &State| {
                self.log_lik(d);
            });
        } else {
            self.deals(s, max_deals, candidates, rng);
        }
        self.stats.update_evals + self.stats.replay_evals - before
    }

    /// The deals at `root` (the observer to move or not) and their log-likelihoods: every
    /// deal when there are at most `max_deals` of them (deals more than e^-50 below the
    /// likeliest left out), else uniform draws: those drawn at earlier calls are carried
    /// while still possible (a uniform draw that the cards played since did not rule out is
    /// still a uniform draw), and topped up with fresh draws (weighed in full) back to
    /// `candidates` when [`HistoryWeights::min_ess`] says so.
    pub fn deals<R: Rng + ?Sized>(
        &mut self,
        root: &State,
        max_deals: usize,
        candidates: usize,
        rng: &mut R,
    ) -> HistoryDeals {
        self.sync(root);
        let observer = self.observer;
        if deal_count(root, observer) <= max_deals as f64 {
            self.candidates.clear();
            let mut mx = f64::NEG_INFINITY;
            root.for_each_deal(observer, &mut |d: &State| mx = mx.max(self.log_lik(d)));
            let (mut deals, mut lw) = (Vec::new(), Vec::new());
            root.for_each_deal(observer, &mut |d: &State| {
                let l = self.log_lik(d);
                if l > mx - PRUNE {
                    deals.push(d.clone());
                    lw.push(l);
                }
            });
            return HistoryDeals {
                deals,
                log_weights: lw,
                listed: true,
                carried: 0,
                carried_ess: 0.0,
            };
        }
        let n = candidates.max(1);
        let mut kept: Vec<[u64; NUM_PLAYERS]> = std::mem::take(&mut self.candidates);
        kept.truncate(n);
        let mut deals: Vec<State> = kept
            .iter()
            .map(|h| {
                let mut d = root.clone();
                for q in (0..NUM_PLAYERS).filter(|&q| q != observer) {
                    d.set_hand(q, h[q]);
                }
                d
            })
            .collect();
        let mut lw: Vec<f64> = deals.iter().map(|d| self.log_lik(d)).collect();
        let possible: Vec<bool> = lw.iter().map(|&l| l > f64::NEG_INFINITY).collect();
        let mut i = 0;
        deals.retain(|_| (possible[i], i += 1).0);
        lw.retain(|&l| l > f64::NEG_INFINITY);
        self.stats.carried += deals.len() as u64;
        let (carried, carried_ess) = (deals.len(), ess(&lw));
        let top_up = match self.min_ess {
            None => true,
            Some(m) => deals.is_empty() || ess(&lw) < m,
        };
        while top_up && deals.len() < n {
            let d = root.determinize(observer, rng);
            lw.push(self.log_lik(&d));
            deals.push(d);
            self.stats.drawn += 1;
        }
        self.candidates = deals.iter().map(State::hands).collect();
        // Only the candidates' hands are carried on (a hand no candidate holds would cost a
        // network call at every later move of its seat), except for seats few enough hands
        // to keep them all (`prepare`).
        let (unknown, fixed) = root.hidden_pool(observer);
        for q in (0..NUM_PLAYERS).filter(|&q| q != observer) {
            let free = root.hand(q).count_ones() - fixed[q].count_ones();
            if choose(unknown.count_ones(), free) <= self.max_hands as f64 {
                continue;
            }
            let held: std::collections::HashSet<u64> =
                self.candidates.iter().map(|d| d[q]).collect();
            self.memo[q].retain(|h, _| held.contains(h));
        }
        HistoryDeals {
            deals,
            log_weights: lw,
            listed: false,
            carried,
            carried_ess,
        }
    }
}

/// Effective sample size `(Σw)² / Σw²` of log-weights.
pub fn ess(log_weights: &[f64]) -> f64 {
    let mx = log_weights
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    if mx == f64::NEG_INFINITY {
        return 0.0;
    }
    let (s, s2) = log_weights.iter().fold((0.0, 0.0), |(s, s2), &l| {
        let w = (l - mx).exp();
        (s + w, s2 + w * w)
    });
    s * s / s2
}

/// `n` choose `k`.
fn choose(n: u32, k: u32) -> f64 {
    (1..=k).fold(1.0, |c, i| c * f64::from(n + 1 - i) / f64::from(i))
}

/// Number of ways to split the cards `observer` cannot see among the other hands (an
/// upper bound on [`Game::for_each_deal`]'s count).
pub fn deal_count(s: &State, observer: usize) -> f64 {
    let mut n = 1.0f64;
    let mut k = 0u32;
    for q in (0..NUM_PLAYERS).filter(|&q| q != observer) {
        for i in 1..=s.hand(q).count_ones() {
            k += 1;
            n = n * f64::from(k) / f64::from(i);
        }
    }
    n
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pvnet::synthetic_graph;
    use crate::rules::RuleSet;
    use big2_nn::Precision;
    use rand::rngs::SmallRng;
    use rand::SeedableRng;

    fn net() -> Arc<PvNet> {
        let bytes = synthetic_graph(16, 8, 8, 16, 3).to_bytes(Precision::F32);
        Arc::new(PvNet::from_bytes(&bytes).unwrap())
    }

    /// Plan Task 56's rule as `analyze(belief="history")` computed it before Task 60: every
    /// seat's decisions replayed from the start.
    fn replayed(net: &PvNet, d: &State, observer: usize) -> f64 {
        let mut total = 0.0;
        for q in (0..NUM_PLAYERS).filter(|&q| q != observer) {
            let (mut s, actions) = d.rewind().unwrap();
            let mut t = 0.0f64;
            for a in actions {
                if s.current_player() == Some(q) {
                    let legal = s.legal_actions_vec();
                    let Some(i) = legal.iter().position(|&x| x == a) else {
                        t = f64::NEG_INFINITY;
                        break;
                    };
                    if legal.len() > 1 {
                        let prior = net.evaluate(&s, &legal).prior;
                        t += f64::from(prior[i].max(1e-30)).ln();
                    }
                }
                s.apply(a);
            }
            total += t;
        }
        total
    }

    /// Plays deal `seed` with random legal moves, calling `at` before every move.
    fn play(seed: u64, mut at: impl FnMut(&State)) {
        let mut rng = SmallRng::seed_from_u64(seed);
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        while s.current_player().is_some() {
            at(&s);
            let legal = s.legal_actions_vec();
            s.apply(legal[rng.gen_range(0..legal.len())]);
        }
    }

    fn hands(d: &HistoryDeals) -> Vec<[u64; NUM_PLAYERS]> {
        d.deals.iter().map(State::hands).collect()
    }

    #[test]
    fn carried_weights_are_a_fresh_replay_where_every_deal_is_listed() {
        let net = net();
        let observer = 2;
        let mut listed = 0;
        for seed in 0..6 {
            let mut carried = HistoryWeights::new(net.clone(), observer);
            let mut ahead = HistoryWeights::new(net.clone(), observer);
            let mut rng = SmallRng::seed_from_u64(seed);
            play(seed, |s| {
                if s.current_player() != Some(observer) {
                    ahead.prepare(s, 3_000, 64, &mut rng);
                    return;
                }
                let mut fresh = HistoryWeights::new(net.clone(), observer);
                let f = fresh.deals(s, 3_000, 64, &mut SmallRng::seed_from_u64(1));
                let c = carried.deals(s, 3_000, 64, &mut rng);
                let a = ahead.deals(s, 3_000, 64, &mut rng);
                if f.listed {
                    listed += 1;
                    assert!(c.listed && a.listed);
                    assert_eq!(hands(&f), hands(&c));
                    assert_eq!(hands(&f), hands(&a));
                    // Bit for bit, not within a tolerance.
                    assert_eq!(f.log_weights, c.log_weights);
                    assert_eq!(f.log_weights, a.log_weights);
                    for (d, &l) in f.deals.iter().zip(&f.log_weights).take(50) {
                        assert_eq!(l, replayed(&net, d, observer));
                    }
                } else {
                    // Drawn: carried candidates keep the weight a full replay gives them.
                    for (d, &l) in c.deals.iter().zip(&c.log_weights) {
                        assert_eq!(l, replayed(&net, d, observer));
                    }
                    assert_eq!(c.deals.len(), 64);
                }
            });
            assert!(carried.stats().carried > 0, "seed {seed}: nothing carried");
        }
        assert!(listed >= 6, "only {listed} listed decisions");
    }

    #[test]
    fn a_new_deal_or_an_earlier_position_starts_afresh() {
        let net = net();
        let mut w = HistoryWeights::new(net.clone(), 0);
        let mut first = Vec::new();
        play(3, |s| first.push(s.clone()));
        let late = first[first.len() - 2].clone();
        let early = first[first.len() / 2].clone();
        let mut rng = SmallRng::seed_from_u64(0);
        let l1 = w.deals(&late, 1_000_000, 16, &mut rng);
        let back = w.deals(&early, 3_000, 16, &mut rng);
        let fresh = HistoryWeights::new(net.clone(), 0).deals(&early, 3_000, 16, &mut rng);
        if back.listed {
            assert_eq!(back.log_weights, fresh.log_weights);
        }
        let mut other = Vec::new();
        play(4, |s| other.push(s.clone()));
        let o = &other[other.len() - 2];
        let a = w.deals(o, 1_000_000, 16, &mut rng);
        let b = HistoryWeights::new(net, 0).deals(o, 1_000_000, 16, &mut rng);
        assert!(l1.listed && a.listed);
        assert_eq!(a.log_weights, b.log_weights);
    }
}
