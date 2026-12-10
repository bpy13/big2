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
//!
//! With many cards left the deals are drawn, and uniform draws blind to the history keep
//! little weight (an effective sample size of a few deals out of 2,048). [`Resample`] (plan
//! Task 61) then replaces the deals far below the likeliest with variations of the likely
//! ones (a few cards swapped between two opponents) until the weight spreads over enough
//! deals: [`HistoryWeights::resample_move`]. The deals stay distinct and each keeps its
//! exact history weight, so the result is the listed belief restricted to the deals found.

use crate::pvnet::PvNet;
use crate::state::{for_each_subset, Action, State, NUM_PLAYERS};
use big2_games::{Game, Rewind};
use rand::Rng;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Deals more than `e^-PRUNE` below the likeliest are left out of a listed belief.
const PRUNE: f64 = 50.0;

/// Default [`HistoryWeights::max_hands`].
pub const DEFAULT_MAX_HANDS: usize = 3_003;

/// Resample-move settings for drawn deals (plan Task 61; [`HistoryWeights::resample_move`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Resample {
    /// Stop once the deals' effective sample size reaches this.
    pub target_ess: f64,
    /// Deals more than `e^-drop` below the likeliest are replaced each round.
    pub drop: f64,
    /// Swaps of one card between two opponents that make a variation.
    pub swaps: usize,
    /// Once no deal is that far below, the least likely share of the deals is replaced
    /// instead (0: stop there, every deal kept).
    pub refresh: f64,
    /// Stop once a round raises the deals' total weight by less than this share (the deals
    /// found already carry most of the weight there is: a history that points to few deals
    /// never reaches the target).
    pub min_gain: f64,
    /// Stop after this many rounds.
    pub max_rounds: usize,
    /// Stop once the rounds have made this many network calls (the time cap: counted in
    /// calls so that a run gives the same deals on every machine).
    pub max_evals: u64,
}

impl Default for Resample {
    /// Target ESS 100, drop below `e^-5` (else the least likely quarter), one swap, stop
    /// below 1 % gain, 20 rounds, 100,000 network calls.
    fn default() -> Self {
        Resample {
            target_ess: 100.0,
            drop: 5.0,
            swaps: 1,
            refresh: 0.25,
            min_gain: 0.01,
            max_rounds: 20,
            max_evals: 100_000,
        }
    }
}

/// What one [`HistoryWeights::resample_move`] did.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResampleReport {
    /// Rounds run.
    pub rounds: usize,
    /// Deals replaced by variations.
    pub replaced: usize,
    /// Network calls made.
    pub evals: u64,
    /// Effective sample size before and after.
    pub ess_before: f64,
    /// See `ess_before`.
    pub ess_after: f64,
}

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
    /// What [`HistoryWeights::resample`] did at this call (`None` when off or listed).
    pub resample: Option<ResampleReport>,
}

/// The history weights of one observer, kept across the moves of one deal. A clone
/// carries on independently (e.g. down each branch of a tree of the deal).
#[derive(Clone)]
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
    /// Drawn regime: resample-move the candidates after the top-up (plan Task 61); `None`
    /// keeps the weighted uniform draws as they are. Fresh draws are then kept distinct.
    pub resample: Option<Resample>,
    /// The history the weights stand at (player, action).
    seen: Vec<(u8, Action)>,
    /// The observer's hand at the start of the deal the weights belong to.
    key: Option<u64>,
    /// Per seat: its hand now -> log-likelihood of its decisions so far.
    memo: [HashMap<u64, f64>; NUM_PLAYERS],
    /// Drawn candidates (hidden hands now); empty while every deal is listed.
    candidates: Vec<[u64; NUM_PLAYERS]>,
    stats: HistoryStats,
    last: Option<ResampleReport>,
}

impl HistoryWeights {
    /// Fresh weights for `observer`, nothing weighed yet (`min_ess` `None`).
    pub fn new(net: Arc<PvNet>, observer: usize) -> Self {
        HistoryWeights {
            net,
            observer,
            min_ess: None,
            max_hands: DEFAULT_MAX_HANDS,
            resample: None,
            seen: Vec::new(),
            key: None,
            memo: Default::default(),
            candidates: Vec::new(),
            stats: HistoryStats::default(),
            last: None,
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

    /// What the resampling did at the last call of [`HistoryWeights::deals`] (`None` when
    /// off or listed).
    pub fn last_resample(&self) -> Option<ResampleReport> {
        self.last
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
            // Another seat's move may be illegal with the hand this layout gives it (that
            // seat's own weight is then 0); seat q's weight only needs the public record,
            // so the move is applied unchecked (release builds never check anyway).
            s.apply_unchecked(a);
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
            self.last = None;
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
                resample: None,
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
        let distinct = self.resample.is_some();
        let mut seen: HashSet<[u64; NUM_PLAYERS]> = if distinct {
            deals.iter().map(State::hands).collect()
        } else {
            HashSet::new()
        };
        let mut misses = 0;
        while top_up && deals.len() < n && misses < 64 {
            let d = root.determinize(observer, rng);
            if distinct && !seen.insert(d.hands()) {
                misses += 1; // few deals left to find: the rounds below look for them
                continue;
            }
            lw.push(self.log_lik(&d));
            deals.push(d);
            self.stats.drawn += 1;
        }
        // Impossible fresh draws carry nothing (they would be replaced first anyway).
        if distinct {
            let mut i = 0;
            let possible: Vec<bool> = lw.iter().map(|&l| l > f64::NEG_INFINITY).collect();
            deals.retain(|_| (possible[i], i += 1).0);
            lw.retain(|&l| l > f64::NEG_INFINITY);
        }
        let resample = self
            .resample
            .map(|cfg| self.resample_move(root, &mut deals, &mut lw, n, &cfg, rng));
        self.last = resample;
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
            let held: HashSet<u64> = self.candidates.iter().map(|d| d[q]).collect();
            self.memo[q].retain(|h, _| held.contains(h));
        }
        HistoryDeals {
            deals,
            log_weights: lw,
            listed: false,
            carried,
            carried_ess,
            resample,
        }
    }

    /// Resample-move (plan Task 61): while the effective sample size of `log_weights` is
    /// below `cfg.target_ess`, replaces every deal more than `e^-cfg.drop` below the
    /// likeliest (if none, the least likely `cfg.refresh` share; and until a round adds
    /// less than `cfg.min_gain` to their total weight), and fills up to `size`
    /// deals, with variations of deals drawn in
    /// proportion to their weight from those kept: `cfg.swaps` times, one card each of two
    /// opponents trade places (hand sizes and the cards a seat is known to hold stay; a
    /// variation already among the deals is drawn again, and one the history rules out
    /// drops). Each new deal gets its exact history weight, so the deals stay distinct
    /// and, if every deal is kept, they and their weights stay as given (a listed belief
    /// stays listed). Stops at the target, at `cfg.max_rounds`, or once `cfg.max_evals`
    /// network calls are spent. The weights must stand at `root` (as after
    /// [`HistoryWeights::deals`]); the deals must be distinct.
    pub fn resample_move<R: Rng + ?Sized>(
        &mut self,
        root: &State,
        deals: &mut Vec<State>,
        log_weights: &mut Vec<f64>,
        size: usize,
        cfg: &Resample,
        rng: &mut R,
    ) -> ResampleReport {
        let evals = |w: &Self| w.stats.update_evals + w.stats.replay_evals;
        let start = evals(self);
        let mut rep = ResampleReport {
            ess_before: ess(log_weights),
            ..ResampleReport::default()
        };
        let observer = self.observer;
        let (unknown, _) = root.hidden_pool(observer);
        let mut seen: HashSet<[u64; NUM_PLAYERS]> = deals.iter().map(State::hands).collect();
        while rep.rounds < cfg.max_rounds
            && evals(self) - start < cfg.max_evals
            && ess(log_weights) < cfg.target_ess
        {
            let mx = log_weights
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            if mx == f64::NEG_INFINITY {
                break;
            }
            let mut keep: Vec<usize> = (0..deals.len())
                .filter(|&i| log_weights[i] > mx - cfg.drop)
                .collect();
            if keep.len() >= size && cfg.refresh > 0.0 && size > 1 {
                // Every deal is near the likeliest: the least likely share makes room.
                let out = ((cfg.refresh * size as f64).ceil() as usize).clamp(1, size - 1);
                keep.sort_by(|&a, &b| log_weights[b].total_cmp(&log_weights[a]));
                keep.truncate(size - out);
                keep.sort_unstable();
            }
            let room = size.saturating_sub(keep.len());
            if room == 0 {
                break; // every deal kept
            }
            rep.rounds += 1;
            let mut kept = vec![false; deals.len()];
            for &i in &keep {
                kept[i] = true;
            }
            for i in (0..deals.len()).filter(|&i| !kept[i]) {
                seen.remove(&deals[i].hands());
            }
            let cum: Vec<f64> = keep
                .iter()
                .scan(0.0, |acc, &i| {
                    *acc += (log_weights[i] - mx).exp();
                    Some(*acc)
                })
                .collect();
            let total = *cum.last().expect("the likeliest is kept");
            let mut new_deals: Vec<State> = keep.iter().map(|&i| deals[i].clone()).collect();
            let mut new_lw: Vec<f64> = keep.iter().map(|&i| log_weights[i]).collect();
            let mut added = 0;
            for _ in 0..room {
                if evals(self) - start >= cfg.max_evals {
                    break;
                }
                let mut child = None;
                for _ in 0..8 {
                    let u = rng.gen::<f64>() * total;
                    let k = cum.partition_point(|&c| c < u).min(keep.len() - 1);
                    let d = vary(&new_deals[k], observer, unknown, cfg.swaps, rng);
                    if seen.insert(d.hands()) {
                        child = Some(d);
                        break;
                    }
                }
                let Some(d) = child else { continue };
                let l = self.log_lik(&d);
                if l == f64::NEG_INFINITY {
                    continue;
                }
                new_deals.push(d);
                new_lw.push(l);
                added += 1;
            }
            rep.replaced += added;
            let mass = |lw: &[f64]| lw.iter().map(|&l| (l - mx).exp()).sum::<f64>();
            let gain = mass(&new_lw) / mass(log_weights) - 1.0;
            *deals = new_deals;
            *log_weights = new_lw;
            if added == 0 || gain < cfg.min_gain {
                break; // no new deal near the likely ones, or little weight left to find
            }
        }
        rep.evals = evals(self) - start;
        rep.ess_after = ess(log_weights);
        rep
    }
}

/// `d` with `swaps` trades of one free card (in `unknown`) between two random opponents
/// of `observer` that hold one.
fn vary<R: Rng + ?Sized>(
    d: &State,
    observer: usize,
    unknown: u64,
    swaps: usize,
    rng: &mut R,
) -> State {
    fn pick<R: Rng + ?Sized>(m: u64, rng: &mut R) -> u64 {
        let mut m = m;
        for _ in 0..rng.gen_range(0..m.count_ones()) {
            m &= m - 1;
        }
        m.isolate_lowest_one()
    }
    let mut h = d.hands();
    for _ in 0..swaps {
        let seats: Vec<usize> = (0..NUM_PLAYERS)
            .filter(|&q| q != observer && h[q] & unknown != 0)
            .collect();
        if seats.len() < 2 {
            break;
        }
        let a = seats[big2_games::random_index(rng, seats.len())];
        let b = loop {
            let b = seats[big2_games::random_index(rng, seats.len())];
            if b != a {
                break b;
            }
        };
        let (ca, cb) = (pick(h[a] & unknown, rng), pick(h[b] & unknown, rng));
        h[a] = h[a] & !ca | cb;
        h[b] = h[b] & !cb | ca;
    }
    let mut out = d.clone();
    for q in (0..NUM_PLAYERS).filter(|&q| q != observer) {
        out.set_hand(q, h[q]);
    }
    out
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

    /// The deal `d` is one the observer cannot tell from `root`: its own hand, the other
    /// hand sizes and the cards a seat is known to hold are the same, and the four hands
    /// split the cards not yet played.
    fn legal_at(root: &State, d: &State, observer: usize) -> bool {
        let (unknown, fixed) = root.hidden_pool(observer);
        let h = d.hands();
        let all = h.iter().fold(0u64, |a, &x| a | x);
        let disjoint = h.iter().map(|x| x.count_ones()).sum::<u32>() == all.count_ones();
        disjoint
            && all == root.hands().iter().fold(0u64, |a, &x| a | x)
            && h[observer] == root.hand(observer)
            && (0..NUM_PLAYERS).all(|q| {
                h[q].count_ones() == root.hand(q).count_ones()
                    && h[q] & fixed[q] == fixed[q]
                    && (q == observer || h[q] & !(unknown | fixed[q]) == 0)
            })
            && d.history().len() == root.history().len()
    }

    #[test]
    fn resampled_deals_stay_legal_distinct_and_exactly_weighed() {
        let net = net();
        let observer = 1;
        let mut resampled = 0;
        for seed in 10..14 {
            let mut w = HistoryWeights::new(net.clone(), observer);
            w.resample = Some(Resample {
                target_ess: 1e9, // never reached: every round runs
                drop: 2.0,
                swaps: 2,
                refresh: 0.25,
                min_gain: -1.0,
                max_rounds: 3,
                max_evals: 5_000,
            });
            let mut rng = SmallRng::seed_from_u64(seed);
            play(seed, |s| {
                if s.current_player() != Some(observer) {
                    return;
                }
                let d = w.deals(s, 50, 32, &mut rng);
                if d.listed {
                    return;
                }
                let r = d.resample.expect("resample on");
                resampled += usize::from(r.replaced > 0);
                let distinct: HashSet<_> = d.deals.iter().map(State::hands).collect();
                assert_eq!(distinct.len(), d.deals.len());
                assert!(d.deals.len() <= 32);
                for (x, &l) in d.deals.iter().zip(&d.log_weights) {
                    assert!(legal_at(s, x, observer), "seed {seed}: illegal deal");
                    assert!(l > f64::NEG_INFINITY);
                    assert_eq!(l, replayed(&net, x, observer));
                }
                // After a round, nothing is left far below the likeliest unless the
                // rounds ran out of variations or budget.
                assert!((r.ess_after - ess(&d.log_weights)).abs() < 1e-9);
            });
        }
        assert!(resampled >= 4, "only {resampled} decisions resampled");
    }

    #[test]
    fn resampling_a_listing_that_keeps_every_deal_changes_nothing() {
        let net = net();
        let observer = 3;
        let mut checked = 0;
        for seed in 20..24 {
            let mut rng = SmallRng::seed_from_u64(seed);
            play(seed, |s| {
                if s.current_player() != Some(observer) || checked >= 12 {
                    return;
                }
                let mut w = HistoryWeights::new(net.clone(), observer);
                let listed = w.deals(s, 3_000, 64, &mut rng);
                if !listed.listed || listed.deals.len() < 2 {
                    return;
                }
                // Drop only below the listing's own cut: every deal is kept.
                let cfg = Resample {
                    target_ess: 1e9,
                    drop: PRUNE,
                    refresh: 0.0,
                    ..Resample::default()
                };
                let (mut deals, mut lw) = (listed.deals.clone(), listed.log_weights.clone());
                let n = deals.len();
                let r = w.resample_move(s, &mut deals, &mut lw, n, &cfg, &mut rng);
                assert_eq!(r.rounds, 0);
                assert_eq!(r.evals, 0);
                assert_eq!(lw, listed.log_weights);
                assert_eq!(
                    deals.iter().map(State::hands).collect::<Vec<_>>(),
                    hands(&listed)
                );
                // And the target already met: nothing either, whatever the cut.
                let met = Resample {
                    target_ess: 0.0,
                    drop: 0.0,
                    ..Resample::default()
                };
                let n = deals.len();
                let r = w.resample_move(s, &mut deals, &mut lw, n, &met, &mut rng);
                assert_eq!((r.rounds, r.evals), (0, 0));
                assert_eq!(lw, listed.log_weights);
                checked += 1;
            });
        }
        assert!(checked >= 6, "only {checked} listed decisions");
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

    #[test]
    fn a_clone_carries_on_as_the_original_would() {
        let net = net();
        let mut states = Vec::new();
        play(5, |s| states.push(s.clone()));
        let (mid, late) = (&states[states.len() / 3], &states[states.len() - 6]);
        let mut w = HistoryWeights::new(net, 0);
        w.prepare(mid, 3_000, 64, &mut SmallRng::seed_from_u64(1));
        let mut c = w.clone();
        let a = w.deals(late, 3_000, 64, &mut SmallRng::seed_from_u64(2));
        let b = c.deals(late, 3_000, 64, &mut SmallRng::seed_from_u64(2));
        assert_eq!(a.log_weights, b.log_weights);
        assert_eq!(w.stats(), c.stats());
        // and independently: the clone moved on, the original did not
        let mut d = c.clone();
        d.deals(
            &states[states.len() - 2],
            3_000,
            64,
            &mut SmallRng::seed_from_u64(3),
        );
        assert_ne!(d.stats(), c.stats());
    }
}
