//! Layouts of the hidden cards drawn from the history posterior (the range-EV check of
//! the app hint, `docs/study-results/2026-12-10-hint-ev-range-check.md`).
//!
//! A *layout* is one way to give the cards the observer cannot see to the other three
//! seats. Its weight is the probability, under the policy network at temperature 1, of
//! every play and pass those seats made ([`HistoryWeights::log_lik`]); every layout has
//! the same prior weight (hand sizes are public), so the weight is the posterior up to a
//! constant. Two ways to draw from it:
//!
//! * [`Listing`]: every layout with its weight, when there are few enough
//!   ([`list_posterior`]); draws are then independent and exact.
//! * [`Walk`]: a Metropolis walk. A step proposes trading one card (sometimes two)
//!   between two hidden hands ([`propose`]) and accepts with probability
//!   `min(1, weight ratio)`. The proposal is symmetric: the pair of seats is drawn
//!   uniformly and one card uniformly from each, and a trade keeps both hand sizes, so
//!   the way back has the same probability (`tests::the_proposal_is_symmetric`). The
//!   walk's long-run frequencies are therefore the posterior
//!   (`tests::the_walk_visits_layouts_as_often_as_the_listing_says`).

use crate::history::{deal_count, HistoryWeights};
use crate::pvnet::PvNet;
use crate::state::{State, NUM_PLAYERS};
use big2_games::{random_index, Game};
use rand::Rng;
use std::sync::Arc;

/// The four hands of a layout (the observer's own hand included, unchanged).
pub type Hands = [u64; NUM_PLAYERS];

/// Every layout the history allows, with its log-weight.
#[derive(Clone, Debug)]
pub struct Listing {
    /// The layouts of non-zero weight.
    pub hands: Vec<Hands>,
    /// Their log-weights (same order).
    pub log_weights: Vec<f64>,
    /// Running sum of the weights relative to the largest (for drawing).
    cum: Vec<f64>,
}

impl Listing {
    /// One independent draw: the index of a layout, in proportion to its weight.
    pub fn draw<R: Rng + ?Sized>(&self, rng: &mut R) -> usize {
        let total = *self.cum.last().expect("a listing is never empty");
        let u = rng.gen::<f64>() * total;
        self.cum
            .partition_point(|&c| c <= u)
            .min(self.cum.len() - 1)
    }

    /// The posterior probability of each layout (sums to 1).
    pub fn probabilities(&self) -> Vec<f64> {
        let total = *self.cum.last().expect("a listing is never empty");
        let mut prev = 0.0;
        self.cum
            .iter()
            .map(|&c| {
                let p = (c - prev) / total;
                prev = c;
                p
            })
            .collect()
    }
}

/// Lists every layout at `root` for the weights' observer when there are at most
/// `max_deals` of them (`None` otherwise, or when no layout has weight). Unlike
/// [`HistoryWeights::deals`] it keeps only the hands, not a full state per layout, and
/// leaves nothing out.
pub fn list_posterior(w: &mut HistoryWeights, root: &State, max_deals: usize) -> Option<Listing> {
    let observer = w.observer();
    if deal_count(root, observer) > max_deals as f64 {
        return None;
    }
    w.sync(root);
    let (mut hands, mut lw) = (Vec::new(), Vec::new());
    root.for_each_deal(observer, &mut |d: &State| {
        let l = w.log_lik(d);
        if l > f64::NEG_INFINITY {
            hands.push(d.hands());
            lw.push(l);
        }
    });
    let mx = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if hands.is_empty() {
        return None;
    }
    let cum = lw
        .iter()
        .scan(0.0, |acc, &l| {
            *acc += (l - mx).exp();
            Some(*acc)
        })
        .collect();
    Some(Listing {
        hands,
        log_weights: lw,
        cum,
    })
}

/// `hands` after `swaps` trades of one card between two hidden seats. Each trade draws
/// an unordered pair of the seats other than `observer` that hold a card of `unknown`
/// uniformly, then one such card uniformly from each, and exchanges them. Hand sizes
/// stay, so a trade and its reverse are equally likely: the proposal is symmetric, for
/// one trade and for any fixed number of them.
pub fn propose<R: Rng + ?Sized>(
    hands: &Hands,
    observer: usize,
    unknown: u64,
    swaps: usize,
    rng: &mut R,
) -> Hands {
    fn pick<R: Rng + ?Sized>(mut m: u64, rng: &mut R) -> u64 {
        for _ in 0..random_index(rng, m.count_ones() as usize) {
            m &= m - 1;
        }
        m.isolate_lowest_one()
    }
    let mut h = *hands;
    for _ in 0..swaps {
        let seats: Vec<usize> = (0..NUM_PLAYERS)
            .filter(|&q| q != observer && h[q] & unknown != 0)
            .collect();
        if seats.len() < 2 {
            break;
        }
        let i = random_index(rng, seats.len());
        let mut j = random_index(rng, seats.len() - 1);
        if j >= i {
            j += 1;
        }
        let (a, b) = (seats[i], seats[j]);
        let (ca, cb) = (pick(h[a] & unknown, rng), pick(h[b] & unknown, rng));
        h[a] = h[a] & !ca | cb;
        h[b] = h[b] & !cb | ca;
    }
    h
}

/// Counters of a [`Walk`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct WalkStats {
    /// Steps taken.
    pub proposals: u64,
    /// Steps that moved to the proposed layout.
    pub accepted: u64,
    /// Proposals the history rules out (weight 0; never accepted).
    pub impossible: u64,
}

/// A Metropolis walk over the layouts of one decision, with the history posterior as
/// its long-run distribution.
pub struct Walk {
    weights: HistoryWeights,
    root: State,
    cur: State,
    ll: f64,
    unknown: u64,
    /// Share of the steps that trade two cards instead of one.
    pub two_swaps: f64,
    stats: WalkStats,
}

impl Walk {
    /// A walk for `observer` at `start` (a full state: the public position plus the
    /// layout the walk starts from, e.g. the real deal). `None` when the history rules
    /// that layout out.
    pub fn new(net: Arc<PvNet>, start: &State, observer: usize) -> Option<Walk> {
        let mut weights = HistoryWeights::new(net, observer);
        weights.sync(start);
        let ll = weights.log_lik(start);
        let (unknown, _) = start.hidden_pool(observer);
        (ll > f64::NEG_INFINITY).then(|| Walk {
            weights,
            root: start.clone(),
            cur: start.clone(),
            ll,
            unknown,
            two_swaps: 0.25,
            stats: WalkStats::default(),
        })
    }

    /// Whether `hands` is a layout the observer cannot tell from the start: its own
    /// hand, the other hand sizes and the cards a seat is known to hold are the same, and
    /// the hidden cards are the same set.
    pub fn is_layout(&self, hands: &Hands) -> bool {
        let observer = self.weights.observer();
        let (unknown, fixed) = self.root.hidden_pool(observer);
        let mut seen = 0u64;
        for q in 0..NUM_PLAYERS {
            if seen & hands[q] != 0 || hands[q].count_ones() != self.root.hand(q).count_ones() {
                return false;
            }
            seen |= hands[q];
            if q == observer {
                if hands[q] != self.root.hand(q) {
                    return false;
                }
            } else if hands[q] & fixed[q] != fixed[q] || hands[q] & !(unknown | fixed[q]) != 0 {
                return false;
            }
        }
        true
    }

    /// The log-weight of any layout (`-inf` = ruled out by the history, or not a layout).
    pub fn log_weight(&mut self, hands: &Hands) -> f64 {
        if !self.is_layout(hands) {
            return f64::NEG_INFINITY;
        }
        let d = self.with_hands(hands);
        self.weights.log_lik(&d)
    }

    /// Moves the walk to `hands` without a step; refused (`false`, the walk stays) when
    /// it is not a layout of this decision or the history rules it out.
    pub fn jump(&mut self, hands: &Hands) -> bool {
        let l = self.log_weight(hands);
        if l == f64::NEG_INFINITY {
            return false;
        }
        self.cur = self.with_hands(hands);
        self.ll = l;
        true
    }

    fn with_hands(&self, hands: &Hands) -> State {
        let mut d = self.root.clone();
        for q in (0..NUM_PLAYERS).filter(|&q| q != self.weights.observer()) {
            d.set_hand(q, hands[q]);
        }
        d
    }

    /// One Metropolis step; `true` when the walk moved.
    pub fn step<R: Rng + ?Sized>(&mut self, rng: &mut R) -> bool {
        let swaps = if rng.gen::<f64>() < self.two_swaps {
            2
        } else {
            1
        };
        let h = propose(
            &self.cur.hands(),
            self.weights.observer(),
            self.unknown,
            swaps,
            rng,
        );
        // Drawn before the weight is known, so the stream of random numbers (and with it
        // the whole walk) is a function of the seed alone.
        let u = rng.gen::<f64>();
        self.stats.proposals += 1;
        let d = self.with_hands(&h);
        let l = self.weights.log_lik(&d);
        if l == f64::NEG_INFINITY {
            self.stats.impossible += 1;
            return false;
        }
        if l >= self.ll || u < (l - self.ll).exp() {
            let moved = h != self.cur.hands();
            self.cur = d;
            self.ll = l;
            self.stats.accepted += u64::from(moved);
            return moved;
        }
        false
    }

    /// The layout the walk stands at, as a full state.
    pub fn state(&self) -> &State {
        &self.cur
    }

    /// Its log-weight.
    pub fn log_lik(&self) -> f64 {
        self.ll
    }

    /// Counters so far.
    pub fn stats(&self) -> WalkStats {
        self.stats
    }

    /// Network calls made so far (weighing hands).
    pub fn evals(&self) -> u64 {
        let s = self.weights.stats();
        s.replay_evals + s.update_evals
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pvnet::synthetic_graph;
    use crate::rules::RuleSet;
    use big2_games::PortableRng;
    use big2_nn::Precision;
    use rand::SeedableRng;
    use std::collections::HashMap;

    fn net() -> Arc<PvNet> {
        let bytes = synthetic_graph(16, 8, 8, 16, 3).to_bytes(Precision::F32);
        Arc::new(PvNet::from_bytes(&bytes).unwrap())
    }

    /// Deal `seed` played with random legal moves up to the first decision of `observer`
    /// with at most `max_hidden` hidden cards (`None` if the deal ends first).
    fn late_position(rules: RuleSet, seed: u64, observer: usize, max_hidden: u32) -> Option<State> {
        let mut rng = PortableRng::seed_from_u64(seed);
        let mut s = State::new_deal(rules, &mut rng);
        while let Some(p) = s.current_player() {
            let hidden: u32 = (0..NUM_PLAYERS)
                .filter(|&q| q != observer)
                .map(|q| s.hand(q).count_ones())
                .sum();
            if p == observer && hidden <= max_hidden {
                return Some(s);
            }
            let legal = s.legal_actions_vec();
            s.apply(legal[random_index(&mut rng, legal.len())]);
        }
        None
    }

    #[test]
    fn the_proposal_is_symmetric() {
        // Unequal hand sizes, where a careless proposal (say, a card drawn from the whole
        // pool and handed to another seat) would favour one direction.
        let observer = 1;
        let x: Hands = [0b111, 0b1_1000_0000_0000, 0b1_1000, 0b1111_0000_0000];
        let unknown = x[0] | x[2] | x[3];
        let mut rng = PortableRng::seed_from_u64(7);
        let n = 400_000;
        let mut out: HashMap<Hands, u32> = HashMap::new();
        for _ in 0..n {
            *out.entry(propose(&x, observer, unknown, 1, &mut rng))
                .or_default() += 1;
        }
        // 3·2 + 3·4 + 2·4 single trades, none of them the layout itself.
        assert_eq!(out.len(), 26);
        assert!(!out.contains_key(&x));
        for (y, &forth) in &out {
            assert_eq!(y[observer], x[observer]);
            assert_eq!(y[0] | y[2] | y[3], unknown);
            let mut back = 0u32;
            for _ in 0..n / 10 {
                back += u32::from(propose(y, observer, unknown, 1, &mut rng) == x);
            }
            let (p, q) = (
                f64::from(forth) / n as f64,
                f64::from(back) / (n / 10) as f64,
            );
            // q has standard error about 0.001 here (p between 0.028 and 0.056).
            assert!((p - q).abs() < 0.006, "{y:?}: forth {p:.4}, back {q:.4}");
        }
        // Two trades: still symmetric (checked on the returns to x from a two-trade layout).
        let y = propose(&x, observer, unknown, 2, &mut rng);
        let (mut forth, mut back) = (0u32, 0u32);
        for _ in 0..n {
            forth += u32::from(propose(&x, observer, unknown, 2, &mut rng) == y);
            back += u32::from(propose(&y, observer, unknown, 2, &mut rng) == x);
        }
        let (p, q) = (f64::from(forth) / n as f64, f64::from(back) / n as f64);
        assert!(
            (p - q).abs() < 0.002 + 0.2 * p,
            "two trades: {p:.5} against {q:.5}"
        );
    }

    #[test]
    fn the_walk_visits_layouts_as_often_as_the_listing_says() {
        let net = net();
        let observer = 2;
        let mut checked = 0;
        for seed in 0..40 {
            let Some(s) = late_position(RuleSet::default(), seed, observer, 7) else {
                continue;
            };
            let mut w = HistoryWeights::new(net.clone(), observer);
            let Some(listing) = list_posterior(&mut w, &s, 5_000) else {
                continue;
            };
            if listing.hands.len() < 20 || listing.hands.len() > 700 {
                continue;
            }
            let exact = listing.probabilities();
            let mut walk = Walk::new(net.clone(), &s, observer).expect("the real deal");
            let mut rng = PortableRng::seed_from_u64(100 + seed);
            let steps = 300_000u32;
            let mut seen: HashMap<Hands, u32> = HashMap::new();
            for _ in 0..steps {
                walk.step(&mut rng);
                *seen.entry(walk.state().hands()).or_default() += 1;
            }
            // Total variation distance between the walk's frequencies and the posterior.
            let tv: f64 = listing
                .hands
                .iter()
                .zip(&exact)
                .map(|(h, p)| (f64::from(*seen.get(h).unwrap_or(&0)) / f64::from(steps) - p).abs())
                .sum::<f64>()
                / 2.0;
            assert!(tv < 0.04, "seed {seed}: distance {tv:.3}");
            // And the posterior is not flat here, so the accept rule was exercised.
            let flat = 1.0 / exact.len() as f64;
            let tv_flat: f64 = exact.iter().map(|p| (p - flat).abs()).sum::<f64>() / 2.0;
            assert!(walk.stats().accepted < walk.stats().proposals);
            checked += usize::from(tv_flat > 2.0 * tv);
        }
        assert!(
            checked >= 3,
            "only {checked} positions with a posterior far from flat"
        );
    }

    #[test]
    fn listing_draws_follow_the_weights() {
        let net = net();
        let s = (0..40)
            .find_map(|seed| late_position(RuleSet::default(), seed, 0, 6))
            .unwrap();
        let mut w = HistoryWeights::new(net, 0);
        let listing = list_posterior(&mut w, &s, 5_000).unwrap();
        let p = listing.probabilities();
        assert!((p.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        let mut rng = PortableRng::seed_from_u64(1);
        let n = 200_000;
        let mut count = vec![0u32; p.len()];
        for _ in 0..n {
            count[listing.draw(&mut rng)] += 1;
        }
        let tv: f64 = count
            .iter()
            .zip(&p)
            .map(|(&c, p)| (f64::from(c) / f64::from(n) - p).abs())
            .sum::<f64>()
            / 2.0;
        assert!(tv < 0.03, "distance {tv:.3}");
        // The real deal is among the listed layouts.
        assert!(listing.hands.contains(&s.hands()));
        // Too many deals: not listed.
        assert!(list_posterior(&mut w, &s, 1).is_none());
    }

    #[test]
    fn the_real_deal_has_weight_and_the_walk_repeats_from_its_seed() {
        let net = net();
        for seed in 0..6 {
            let observer = (seed % 4) as usize;
            let s = late_position(RuleSet::default(), seed, observer, 30).unwrap();
            let run = |walk_seed: u64| {
                let mut walk = Walk::new(net.clone(), &s, observer).expect("the real deal");
                assert!(walk.log_lik().is_finite());
                let mut rng = PortableRng::seed_from_u64(walk_seed);
                let path: Vec<Hands> = (0..300)
                    .map(|_| {
                        walk.step(&mut rng);
                        walk.state().hands()
                    })
                    .collect();
                for h in &path {
                    assert!(walk.is_layout(h));
                }
                (path, walk.stats(), walk.log_lik())
            };
            let (a, b, c) = (run(5), run(5), run(6));
            assert_eq!(a.0, b.0);
            assert_eq!(a.1, b.1);
            assert_eq!(a.2.to_bits(), b.2.to_bits());
            assert_ne!(a.0, c.0, "seed {seed}: another seed walks the same path");
            assert!(a.1.accepted > 0 && a.1.proposals == 300);
        }
    }

    #[test]
    fn a_layout_the_observer_can_rule_out_is_refused() {
        let net = net();
        let observer = 0;
        let s = late_position(RuleSet::default(), 3, observer, 30).unwrap();
        let mut walk = Walk::new(net, &s, observer).unwrap();
        let real = s.hands();
        // The observer's own card handed to another seat.
        let own = real[0] & real[0].wrapping_neg();
        let theirs = real[1] & real[1].wrapping_neg();
        let mut bad = real;
        bad[0] = bad[0] & !own | theirs;
        bad[1] = bad[1] & !theirs | own;
        assert!(!walk.jump(&bad));
        // A card moved, not traded: the hand sizes are public.
        let mut bad = real;
        bad[1] &= !theirs;
        bad[2] |= theirs;
        assert!(!walk.jump(&bad));
        // A card already played put back into a hand.
        if let Some(played) = (0..52).map(|c| 1u64 << c).find(|c| s.played() & c != 0) {
            let mut bad = real;
            bad[1] = bad[1] & !theirs | played;
            assert!(!walk.jump(&bad));
        }
        assert_eq!(walk.state().hands(), real);
        // A real trade is accepted by `jump`.
        let other = real[2] & real[2].wrapping_neg();
        let mut good = real;
        good[1] = good[1] & !theirs | other;
        good[2] = good[2] & !other | theirs;
        assert!(walk.jump(&good));
        assert_eq!(walk.state().hands(), good);
    }

    #[test]
    fn a_layout_the_history_rules_out_is_refused_and_never_visited() {
        // With the last-card duty on, a single played before a one-card player must have
        // been the player's highest card: layouts that give them a higher one are impossible.
        let rules = RuleSet {
            last_card_duty: true,
            ..RuleSet::default()
        };
        let net = net();
        let observer = 1;
        let mut found = 0;
        for seed in 0..300 {
            let Some(s) = late_position(rules, seed, observer, 8) else {
                continue;
            };
            let Some(mut walk) = Walk::new(net.clone(), &s, observer) else {
                panic!("seed {seed}: the real deal is ruled out");
            };
            let mut bad = None;
            s.for_each_deal(observer, &mut |d: &State| {
                if bad.is_none() && walk.log_weight(&d.hands()) == f64::NEG_INFINITY {
                    bad = Some(d.hands());
                }
            });
            let Some(bad) = bad else { continue };
            found += 1;
            assert!(walk.is_layout(&bad));
            assert!(
                !walk.jump(&bad),
                "seed {seed}: an impossible layout accepted"
            );
            let mut rng = PortableRng::seed_from_u64(seed);
            for _ in 0..2_000 {
                walk.step(&mut rng);
                assert!(walk.log_lik().is_finite());
                let h = walk.state().hands();
                assert!(walk.log_weight(&h).is_finite());
            }
            if found >= 5 {
                break;
            }
        }
        assert!(
            found >= 3,
            "only {found} positions with an impossible layout"
        );
    }
}
