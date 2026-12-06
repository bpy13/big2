//! Timing harness for the search, the same code in Node WebAssembly and natively.
//!
//! One entry point, [`Harness::run`]: it takes a step as a line of text and returns a
//! JSON array with one row per position. `experiments/wasm_timing.mjs` sends the same
//! steps to the WebAssembly build and to the native example `puct_timing`, so the two
//! columns of a table come from identical code and identical positions. The rows are
//! built by hand: this crate wants as little in its `.wasm` as the timing allows.
//!
//! Steps (`seed` picks the deals; the search seed of position `i` is `i`):
//!
//! * `opening puct <simulations> <lambda> <count> <seed>`: PUCT on the first decision of
//!   `count` deals.
//! * `opening ismcts <iterations> <count> <seed>`: the same with ISMCTS.
//! * `midgame ismcts <iterations> <count> <seed>`: ISMCTS on `anytime`'s positions.
//! * `anytime <simulations> <lambda> <first_ms> <count> <seed>`: PUCT on `count` positions
//!   from greedy self-play, recording whether the move changes after `first_ms`.
//! * `forward <count> <seed>`: one network forward pass (all legal moves) on `count`
//!   positions of `anytime`'s kind; `ms` is that pass alone.
//! * `endgame <threshold> <max_cards> <max_nodes> <position>`: the information-set exact
//!   endgame on one position (a line of `parse_position`).
//! * `netsearch <k> <n> <depth|full> <value_mix> <count> <seed>`: the network play-out
//!   search (`big2_search::netsearch`, rules mask on) on `count` positions from games the
//!   network plays against itself (plan Task 39; `network_positions`).
//! * `netpuct <simulations> <lambda> <count> <seed>`: PUCT with the network (`c_puct` 2.5,
//!   rules mask on) on the same positions as `netsearch`.
//! * `history <simulations> <max_deals> <candidates> <threshold> <min_ess|none> <search 0|1>
//!   <position>` (plan Task 60): one decision with the history rule's weights
//!   ([`big2_big2::history`]) three ways: built afresh (`today`), carried from the seat's
//!   earlier decisions (`incremental`), and carried plus weighed ahead at every opponent
//!   turn (`ahead`); then, with `search 1`, the move itself (the exact information-set
//!   endgame at `threshold` hidden cards and 10 in all hands, else PUCT, from today's
//!   weights). The earlier decisions' weights and the weighing ahead are not timed in the
//!   decision (`ahead_ms` is the second, summed over the deal so far).
//! * `resample <simulations> <size> <candidates> <threshold> <target_ess> <drop> <swaps>
//!   <refresh> <min_gain> <rounds> <max_evals> <position>` (plan Task 61): one decision
//!   today (every deal listed up to 200,000, else `candidates` blind draws, weights built
//!   afresh) against the resampled deals ([`big2_big2::history::Resample`], listing only up
//!   to `size` deals, else `size` deals resampled) built afresh (`fresh`), carried from the
//!   seat's earlier decisions (`incremental`), and carried plus weighed and resampled ahead
//!   at every opponent turn (`ahead`); then the move on top of each (the exact endgame at
//!   `threshold` hidden cards, else PUCT on today's or the carried + ahead deals).

use big2_big2::bots::Greedy;
use big2_big2::history::{ess, HistoryDeals, HistoryWeights, Resample};
use big2_big2::pvnet::PvNet;
use big2_big2::{RuleSet, State};
use big2_games::PortableRng;
use big2_games::{Game, Policy, PriorValue, Rewind};
use big2_search::{
    infoset_endgame, ismcts, net_search, puct_with_rollout, Belief, Depth, InfosetConfig,
    IsmctsConfig, NetSearch, Objective, PuctConfig, RulesMask, Sampler, UniformSampler,
};
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use std::sync::{Arc, Mutex};
use web_time::Instant;

/// PUCT's exploration constant in every match of `build-phase3.md`.
const C_PUCT: f64 = 2.5;
/// The rollout's random-move share in every match (pybind's default).
const ROLLOUT_EPSILON: f64 = 0.1;

/// The first decision of `count` deals.
pub fn opening_positions(count: usize, seed: u64) -> Vec<State> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    (0..count)
        .map(|_| State::new_deal(RuleSet::default(), &mut rng))
        .collect()
}

/// One random decision with a choice from each of `count` greedy self-play games.
/// Forced moves are left out: no search runs for them.
pub fn midgame_positions(count: usize, seed: u64) -> Vec<State> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let bot = Greedy { epsilon: 0.1 };
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let mut choices = Vec::new();
        while s.current_player().is_some() {
            let legal = s.legal_actions_vec();
            if legal.len() > 1 {
                choices.push(s.clone());
            }
            let a = bot.choose(&s, &legal, &mut rng);
            s.apply(a);
        }
        if !choices.is_empty() {
            let i = rng.gen_range(0..choices.len() as u32) as usize;
            out.push(choices.swap_remove(i));
        }
    }
    out
}

/// One random decision with a choice from each of `count` games in which every seat
/// plays the network's top move (the raw network of plan Task 39): the positions the
/// network's own games produce. Forced moves are left out.
pub fn network_positions(count: usize, seed: u64, net: &PvNet) -> Vec<State> {
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let mut s = State::new_deal(RuleSet::default(), &mut rng);
        let mut choices = Vec::new();
        while s.current_player().is_some() {
            let legal = s.legal_actions_vec();
            let a = if legal.len() == 1 {
                legal[0]
            } else {
                choices.push(s.clone());
                let (prior, _) = net.prior_value(&s, &legal);
                let mut best = 0;
                for (i, p) in prior.iter().enumerate() {
                    if *p > prior[best] {
                        best = i;
                    }
                }
                legal[best]
            };
            s.apply(a);
        }
        if !choices.is_empty() {
            let i = rng.gen_range(0..choices.len() as u32) as usize;
            out.push(choices.swap_remove(i));
        }
    }
    out
}

/// A position as text: the four starting hands, then every action so far, all as
/// decimal card masks (`experiments/wasm_positions.py` writes them).
pub fn parse_position(words: &[&str]) -> Result<State, String> {
    let n: Vec<u64> = words
        .iter()
        .map(|w| w.parse::<u64>().map_err(|e| format!("{w:?}: {e}")))
        .collect::<Result<_, _>>()?;
    if n.len() < 4 {
        return Err(format!("{} numbers, need at least 4 hands", n.len()));
    }
    let mut s = State::from_hands(RuleSet::default(), [n[0], n[1], n[2], n[3]])?;
    for &cards in &n[4..] {
        let a = s
            .action_for_cards(cards)
            .map_err(|e| format!("{cards}: {e:?}"))?;
        s.apply(a);
    }
    Ok(s)
}

fn number<T: std::str::FromStr>(words: &[&str], i: usize) -> Result<T, String> {
    words
        .get(i)
        .and_then(|w| w.parse().ok())
        .ok_or_else(|| format!("argument {i} missing or not a number"))
}

/// The network the search runs with; the steps run on the calling thread.
pub struct Harness {
    net: PvNet,
    /// The same network, shared with the history weights.
    shared: Arc<PvNet>,
}

impl Harness {
    /// `pknn`: a policy-value network file (`big2 rl export`).
    pub fn new(pknn: &[u8]) -> Result<Harness, String> {
        Ok(Harness {
            net: PvNet::from_bytes(pknn)?,
            shared: Arc::new(PvNet::from_bytes(pknn)?),
        })
    }

    /// Runs one step (module docs); the JSON text of its rows.
    pub fn run(&self, step: &str) -> Result<String, String> {
        let words: Vec<&str> = step.split_whitespace().collect();
        let rows: Vec<String> = match words.as_slice() {
            ["opening", "puct", ..] => {
                let (sims, lambda) = (number(&words, 2)?, number(&words, 3)?);
                let (count, seed) = (number(&words, 4)?, number(&words, 5)?);
                opening_positions(count, seed)
                    .iter()
                    .enumerate()
                    .map(|(i, s)| self.puct_row(s, sims, lambda, None, i as u64, &UniformSampler))
                    .collect()
            }
            ["opening", "ismcts", ..] => {
                let (iterations, count) = (number(&words, 2)?, number(&words, 3)?);
                let seed = number(&words, 4)?;
                opening_positions(count, seed)
                    .iter()
                    .enumerate()
                    .map(|(i, s)| ismcts_row(s, iterations, i as u64))
                    .collect()
            }
            ["midgame", "ismcts", ..] => {
                let (iterations, count) = (number(&words, 2)?, number(&words, 3)?);
                let seed = number(&words, 4)?;
                midgame_positions(count, seed)
                    .iter()
                    .enumerate()
                    .map(|(i, s)| ismcts_row(s, iterations, i as u64))
                    .collect()
            }
            ["anytime", ..] => {
                let (sims, lambda) = (number(&words, 1)?, number(&words, 2)?);
                let first_ms: u64 = number(&words, 3)?;
                let (count, seed) = (number(&words, 4)?, number(&words, 5)?);
                midgame_positions(count, seed)
                    .iter()
                    .enumerate()
                    .map(|(i, s)| {
                        self.puct_row(s, sims, lambda, Some(first_ms), i as u64, &UniformSampler)
                    })
                    .collect()
            }
            ["forward", ..] => {
                let (count, seed) = (number(&words, 1)?, number(&words, 2)?);
                midgame_positions(count, seed)
                    .iter()
                    .map(|s| self.forward_row(s))
                    .collect()
            }
            ["netsearch", ..] => {
                let (k, n) = (number(&words, 1)?, number(&words, 2)?);
                let depth = match words.get(3) {
                    Some(&"full") => Depth::Full,
                    _ => Depth::Plies(number(&words, 3)?),
                };
                let value_mix = number(&words, 4)?;
                let (count, seed) = (number(&words, 5)?, number(&words, 6)?);
                let cfg = NetSearch {
                    k,
                    n,
                    depth,
                    value_mix,
                    ..NetSearch::default()
                };
                network_positions(count, seed, &self.net)
                    .iter()
                    .enumerate()
                    .map(|(i, s)| self.netsearch_row(s, &cfg, i as u64))
                    .collect()
            }
            ["netpuct", ..] => {
                let (sims, lambda) = (number(&words, 1)?, number(&words, 2)?);
                let (count, seed) = (number(&words, 3)?, number(&words, 4)?);
                let mask = RulesMask::default();
                network_positions(count, seed, &self.net)
                    .iter()
                    .enumerate()
                    .map(|(i, s)| self.puct_row(s, sims, lambda, None, i as u64, &mask))
                    .collect()
            }
            ["endgame", ..] if words.len() >= 8 => {
                let cfg = InfosetConfig {
                    threshold: number(&words, 1)?,
                    max_cards: number(&words, 2)?,
                    max_nodes: number(&words, 3)?,
                    deadline: None,
                };
                vec![endgame_row(&parse_position(&words[4..])?, &cfg)]
            }
            ["history", ..] if words.len() >= 11 => {
                let min_ess = match words[5] {
                    "none" => None,
                    _ => Some(number(&words, 5)?),
                };
                vec![self.history_row(
                    &parse_position(&words[7..])?,
                    number(&words, 1)?,
                    number(&words, 2)?,
                    number(&words, 3)?,
                    number(&words, 4)?,
                    min_ess,
                    words[6] == "1",
                )]
            }
            ["resample", ..] if words.len() >= 16 => {
                let cfg = Resample {
                    target_ess: number(&words, 5)?,
                    drop: number(&words, 6)?,
                    swaps: number(&words, 7)?,
                    refresh: number(&words, 8)?,
                    min_gain: number(&words, 9)?,
                    max_rounds: number(&words, 10)?,
                    max_evals: number(&words, 11)?,
                };
                vec![self.resample_row(
                    &parse_position(&words[12..])?,
                    number(&words, 1)?,
                    number(&words, 2)?,
                    number(&words, 3)?,
                    number(&words, 4)?,
                    cfg,
                )]
            }
            _ => return Err(format!("unknown step {step:?}")),
        };
        Ok(format!("[{}]", rows.join(",")))
    }

    /// The `history` step (module docs).
    #[allow(clippy::too_many_arguments)]
    fn history_row(
        &self,
        state: &State,
        simulations: u64,
        max_deals: usize,
        candidates: usize,
        threshold: usize,
        min_ess: Option<f64>,
        search: bool,
    ) -> String {
        let seat = state.current_player().expect("a decision");
        let (mut pos, actions) = state.rewind().expect("a position from a deal");
        let mut carried = HistoryWeights::new(self.shared.clone(), seat);
        let mut ahead = HistoryWeights::new(self.shared.clone(), seat);
        carried.min_ess = min_ess;
        ahead.min_ess = min_ess;
        let mut r1 = ChaCha8Rng::seed_from_u64(1);
        let mut r2 = ChaCha8Rng::seed_from_u64(1);
        let (mut ahead_ms, mut ahead_max_ms) = (0.0f64, 0.0f64);
        // The seat's earlier decisions: [cards left, listed, carried ms, ahead ms, carried
        // candidates, their ESS, ESS after the top-up].
        let mut earlier = Vec::new();
        for &a in &actions {
            if pos.current_player() == Some(seat) {
                let t = Instant::now();
                let c = carried.deals(&pos, max_deals, candidates, &mut r1);
                let c_ms = t.elapsed().as_secs_f64() * 1e3;
                let t = Instant::now();
                ahead.deals(&pos, max_deals, candidates, &mut r2);
                let a_ms = t.elapsed().as_secs_f64() * 1e3;
                let cards: u32 = pos.hand_sizes().iter().sum();
                earlier.push(format!(
                    "[{cards},{},{c_ms:.3},{a_ms:.3},{},{:.2},{:.2}]",
                    c.listed,
                    c.carried,
                    c.carried_ess,
                    ess(&c.log_weights)
                ));
            } else {
                let t = Instant::now();
                ahead.prepare(&pos, max_deals, candidates, &mut r2);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                ahead_ms += ms;
                ahead_max_ms = ahead_max_ms.max(ms);
            }
            pos.apply(a);
        }
        let evals = |w: &HistoryWeights| {
            let s = w.stats();
            s.replay_evals + s.update_evals
        };
        let timed = |w: &mut HistoryWeights, rng: &mut ChaCha8Rng| {
            let before = evals(w);
            let t = Instant::now();
            let d = w.deals(state, max_deals, candidates, rng);
            (d, t.elapsed().as_secs_f64() * 1e3, evals(w) - before)
        };
        let mut fresh = HistoryWeights::new(self.shared.clone(), seat);
        let (f, today_ms, today_evals) = timed(&mut fresh, &mut ChaCha8Rng::seed_from_u64(2));
        let (c, incr_ms, incr_evals) = timed(&mut carried, &mut r1);
        let (h, ahead_dec_ms, ahead_evals) = timed(&mut ahead, &mut r2);
        let same_as = |x: &HistoryDeals| {
            x.listed
                && f.listed
                && x.log_weights == f.log_weights
                && x.deals
                    .iter()
                    .map(State::hands)
                    .eq(f.deals.iter().map(State::hands))
        };
        let same = same_as(&c) && same_as(&h);
        let mut search_ms = 0.0;
        let mut how = "none";
        if search {
            let t = Instant::now();
            let ic = InfosetConfig {
                threshold,
                max_cards: 10,
                max_nodes: 1_000_000,
                deadline: None,
            };
            let w = Mutex::new(fresh);
            let offset = w.lock().unwrap().log_lik(state);
            let sampler = Weighed { w: &w, offset };
            let solved = infoset_endgame(state, seat, &ic, Objective::Score, &sampler)
                .is_some_and(|r| r.exact);
            how = "endgame";
            if !solved {
                how = "puct";
                let cfg = PuctConfig {
                    simulations,
                    c_puct: C_PUCT,
                    seed: 0,
                    ..PuctConfig::default()
                };
                let rollout = Greedy {
                    epsilon: ROLLOUT_EPSILON,
                };
                if let Some(b) = Belief::from_log_weights(f.deals.clone(), &f.log_weights, 0.0) {
                    puct_with_rollout(state, seat, &cfg, &self.net, &b, &rollout);
                }
            }
            search_ms = t.elapsed().as_secs_f64() * 1e3;
        }
        let cards: u32 = state.hand_sizes().iter().sum();
        let hidden = cards - state.hand(seat).count_ones();
        format!(
            concat!(
                r#"{{"cards":{},"hidden":{},"listed":{},"deals":{},"ess":{:.2},"#,
                r#""incr_ess":{:.2},"incr_deals":{},"today_ms":{:.3},"incr_ms":{:.3},"#,
                r#""ahead_dec_ms":{:.3},"ahead_ms":{:.3},"ahead_max_ms":{:.3},"#,
                r#""today_evals":{},"incr_evals":{},"ahead_evals":{},"same":{},"#,
                r#""search":"{}","search_ms":{:.3},"earlier":[{}]}}"#
            ),
            cards,
            hidden,
            f.listed,
            f.deals.len(),
            ess(&f.log_weights),
            ess(&c.log_weights),
            c.deals.len(),
            today_ms,
            incr_ms,
            ahead_dec_ms,
            ahead_ms,
            ahead_max_ms,
            today_evals,
            incr_evals,
            ahead_evals,
            same,
            how,
            search_ms,
            earlier.join(","),
        )
    }

    /// The `resample` step (module docs).
    fn resample_row(
        &self,
        state: &State,
        simulations: u64,
        size: usize,
        candidates: usize,
        threshold: usize,
        cfg: Resample,
    ) -> String {
        const TODAY_MAX_DEALS: usize = 200_000;
        let seat = state.current_player().expect("a decision");
        let (mut pos, actions) = state.rewind().expect("a position from a deal");
        let new = |net: &Arc<PvNet>| {
            let mut w = HistoryWeights::new(net.clone(), seat);
            w.resample = Some(cfg);
            w
        };
        let mut carried = new(&self.shared);
        let mut ahead = new(&self.shared);
        let mut r1 = ChaCha8Rng::seed_from_u64(1);
        let mut r2 = ChaCha8Rng::seed_from_u64(1);
        let (mut ahead_ms, mut ahead_max_ms) = (0.0f64, 0.0f64);
        for &a in &actions {
            if pos.current_player() == Some(seat) {
                carried.deals(&pos, size, size, &mut r1);
                ahead.deals(&pos, size, size, &mut r2);
            } else {
                let t = Instant::now();
                ahead.prepare(&pos, size, size, &mut r2);
                let ms = t.elapsed().as_secs_f64() * 1e3;
                ahead_ms += ms;
                ahead_max_ms = ahead_max_ms.max(ms);
            }
            pos.apply(a);
        }
        let evals = |w: &HistoryWeights| {
            let s = w.stats();
            s.replay_evals + s.update_evals
        };
        let timed = |w: &mut HistoryWeights, max: usize, n: usize, rng: &mut ChaCha8Rng| {
            let before = evals(w);
            let t = Instant::now();
            let d = w.deals(state, max, n, rng);
            (d, t.elapsed().as_secs_f64() * 1e3, evals(w) - before)
        };
        let mut today = HistoryWeights::new(self.shared.clone(), seat);
        let (f, today_ms, today_evals) = timed(
            &mut today,
            TODAY_MAX_DEALS,
            candidates,
            &mut ChaCha8Rng::seed_from_u64(2),
        );
        let mut fresh = new(&self.shared);
        let (g, fresh_ms, fresh_evals) =
            timed(&mut fresh, size, size, &mut ChaCha8Rng::seed_from_u64(2));
        let (_, incr_ms, incr_evals) = timed(&mut carried, size, size, &mut r1);
        let (h, ahead_dec_ms, ahead_evals) = timed(&mut ahead, size, size, &mut r2);
        let rounds = g.resample.map_or(0, |r| r.rounds);
        // The move: the exact endgame (same for both), else PUCT on each set of deals.
        let ic = InfosetConfig {
            threshold,
            max_cards: 10,
            max_nodes: 1_000_000,
            deadline: None,
        };
        let t = Instant::now();
        let w = Mutex::new(today);
        let offset = w.lock().unwrap().log_lik(state);
        let solved = infoset_endgame(
            state,
            seat,
            &ic,
            Objective::Score,
            &Weighed { w: &w, offset },
        )
        .is_some_and(|r| r.exact);
        let endgame_ms = t.elapsed().as_secs_f64() * 1e3;
        let puct = |d: &HistoryDeals| {
            let t = Instant::now();
            let cfg = PuctConfig {
                simulations,
                c_puct: C_PUCT,
                seed: 0,
                ..PuctConfig::default()
            };
            let rollout = Greedy {
                epsilon: ROLLOUT_EPSILON,
            };
            if let Some(b) = Belief::from_log_weights(d.deals.clone(), &d.log_weights, 0.0) {
                puct_with_rollout(state, seat, &cfg, &self.net, &b, &rollout);
            }
            t.elapsed().as_secs_f64() * 1e3
        };
        let (search_today_ms, search_ms) = if solved {
            (endgame_ms, endgame_ms)
        } else {
            (endgame_ms + puct(&f), endgame_ms + puct(&h))
        };
        let cards: u32 = state.hand_sizes().iter().sum();
        let hidden = cards - state.hand(seat).count_ones();
        format!(
            concat!(
                r#"{{"cards":{},"hidden":{},"listed_today":{},"listed":{},"deals_today":{},"#,
                r#""deals":{},"ess_today":{:.2},"ess_fresh":{:.2},"ess":{:.2},"rounds":{},"#,
                r#""today_ms":{:.3},"fresh_ms":{:.3},"incr_ms":{:.3},"ahead_dec_ms":{:.3},"#,
                r#""ahead_ms":{:.3},"ahead_max_ms":{:.3},"today_evals":{},"fresh_evals":{},"#,
                r#""incr_evals":{},"ahead_evals":{},"search":"{}","search_today_ms":{:.3},"#,
                r#""search_ms":{:.3}}}"#
            ),
            cards,
            hidden,
            f.listed,
            h.listed,
            f.deals.len(),
            h.deals.len(),
            ess(&f.log_weights),
            ess(&g.log_weights),
            ess(&h.log_weights),
            rounds,
            today_ms,
            fresh_ms,
            incr_ms,
            ahead_dec_ms,
            ahead_ms,
            ahead_max_ms,
            today_evals,
            fresh_evals,
            incr_evals,
            ahead_evals,
            if solved { "endgame" } else { "puct" },
            search_today_ms,
            search_ms,
        )
    }

    /// One network forward pass over all legal moves of `state` (prior and distributions).
    fn forward_row(&self, state: &State) -> String {
        let legal = state.legal_actions_vec();
        let start = Instant::now();
        let out = self.net.evaluate(state, &legal);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        format!(
            r#"{{"ms":{ms:.4},"legal":{},"prior":{}}}"#,
            legal.len(),
            out.prior.len()
        )
    }

    /// The network play-out search on `state` (rules mask on), one thread.
    fn netsearch_row(&self, state: &State, cfg: &NetSearch, seed: u64) -> String {
        let seat = state.current_player().expect("a decision");
        let cfg = NetSearch {
            seed,
            ..cfg.clone()
        };
        let mask = RulesMask::default();
        let start = Instant::now();
        let r = net_search(state, seat, &cfg, &self.net, &mask, &[]);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        format!(
            r#"{{"ms":{ms:.3},"legal":{},"candidates":{},"deals":{},"net_calls":{}}}"#,
            state.legal_actions_vec().len(),
            r.candidates.len(),
            r.deals,
            r.net_calls
        )
    }

    fn puct_row<S: Sampler<State>>(
        &self,
        state: &State,
        simulations: u64,
        lambda: f64,
        first_ms: Option<u64>,
        seed: u64,
        sampler: &S,
    ) -> String {
        let seat = state.current_player().expect("a decision");
        let cfg = PuctConfig {
            simulations,
            c_puct: C_PUCT,
            seed,
            leaf_network_weight: lambda,
            anytime_first_ms: first_ms,
            ..PuctConfig::default()
        };
        let rollout = Greedy {
            epsilon: ROLLOUT_EPSILON,
        };
        let start = Instant::now();
        let r = puct_with_rollout(state, seat, &cfg, &self.net, sampler, &rollout);
        let ms = start.elapsed().as_secs_f64() * 1e3;
        let best = r.analysis.best();
        // No first answer: the whole search ended before `first_ms`, so nothing can change.
        let changed = r.first_answer.is_some_and(|a| a != best);
        format!(
            r#"{{"ms":{ms:.3},"legal":{},"simulations":{},"reached_first_ms":{},"first_simulations":{},"changed":{changed}}}"#,
            state.legal_actions_vec().len(),
            r.analysis.simulations,
            r.first_answer.is_some(),
            r.first_answer_simulations,
        )
    }
}

/// History weights as the exact endgame's deal weights (relative to the true deal).
struct Weighed<'a> {
    w: &'a Mutex<HistoryWeights>,
    offset: f64,
}

impl Sampler<State> for Weighed<'_> {
    fn sample(&self, root: &State, observer: usize, rng: &mut PortableRng) -> State {
        root.determinize(observer, rng)
    }

    fn weight(&self, deal: &State) -> f64 {
        (self.w.lock().unwrap().log_lik(deal) - self.offset).exp()
    }
}

fn ismcts_row(state: &State, iterations: u64, seed: u64) -> String {
    let seat = state.current_player().expect("a decision");
    let cfg = IsmctsConfig {
        iterations,
        seed,
        ..IsmctsConfig::default()
    };
    let rollout = Greedy {
        epsilon: ROLLOUT_EPSILON,
    };
    let start = Instant::now();
    let r = ismcts(state, seat, &cfg, &rollout);
    let ms = start.elapsed().as_secs_f64() * 1e3;
    format!(
        r#"{{"ms":{ms:.3},"legal":{},"simulations":{}}}"#,
        state.legal_actions_vec().len(),
        r.simulations
    )
}

fn endgame_row(state: &State, cfg: &InfosetConfig) -> String {
    let seat = state.current_player().expect("a decision");
    let start = Instant::now();
    let r = infoset_endgame(state, seat, cfg, Objective::Score, &UniformSampler);
    let ms = start.elapsed().as_secs_f64() * 1e3;
    let (applies, exact) = match &r {
        Some(r) => (true, r.exact),
        None => (false, false),
    };
    format!(r#"{{"ms":{ms:.3},"applies":{applies},"exact":{exact}}}"#)
}

#[cfg(target_arch = "wasm32")]
mod bindings {
    use wasm_bindgen::prelude::*;

    /// [`crate::Harness`] for Node.
    #[wasm_bindgen]
    pub struct Harness(crate::Harness);

    #[wasm_bindgen]
    impl Harness {
        #[wasm_bindgen(constructor)]
        pub fn new(pknn: &[u8]) -> Result<Harness, JsError> {
            crate::Harness::new(pknn)
                .map(Harness)
                .map_err(|e| JsError::new(&e))
        }

        pub fn run(&self, step: &str) -> Result<String, JsError> {
            self.0.run(step).map_err(|e| JsError::new(&e))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn positions_are_repeatable_decisions_with_a_choice() {
        let a = midgame_positions(5, 3);
        let b = midgame_positions(5, 3);
        assert_eq!(a.len(), 5);
        for (x, y) in a.iter().zip(&b) {
            assert_eq!(x.hands(), y.hands());
            assert!(x.legal_actions_vec().len() > 1);
        }
    }

    #[test]
    fn a_position_line_replays_to_the_same_state() {
        let s = opening_positions(1, 9).remove(0);
        let h = s.hands();
        let a = s.legal_actions_vec()[0];
        let line = format!("{} {} {} {} {}", h[0], h[1], h[2], h[3], a.cards());
        let words: Vec<&str> = line.split_whitespace().collect();
        let got = parse_position(&words).unwrap();
        let mut want = s.clone();
        want.apply(a);
        assert_eq!(got.hands(), want.hands());
        assert_eq!(got.current_player(), want.current_player());
    }

    #[test]
    fn a_bad_step_is_an_error_not_a_panic() {
        // parse_position runs before any network is needed.
        assert!(parse_position(&["1", "2"]).is_err());
        assert!(number::<u64>(&["x"], 0).is_err());
    }
}
