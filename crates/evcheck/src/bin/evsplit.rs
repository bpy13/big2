//! `evsplit`: the benchmark's valuation (play-outs) on three sources of layouts, to split
//! the gap between the hint's shown EV and the range-EV benchmark into the hand guess and
//! the valuation (`docs/study-results/2026-12-10-hint-ev-range-check.md`, "Cause":
//! `range-ev cause` ran the hint's tree search on the benchmark's layouts; this is the
//! other cell, the benchmark's play-outs on the app's layouts).
//!
//! ```text
//! evsplit <positions.jsonl> <stated.jsonl> <bench.jsonl> <belief.pknn> <out.jsonl>
//!     [--layouts 64] [--sources app,hist,range] [--threads 2] [--first N] [--seed 1]
//!     [--max-listed 20000] [--kept 512] [--thin 16]
//! ```
//!
//! Sources of layouts, per position:
//!
//! * `app`: the app's sampler as the hint's search uses it (`variant::app_sampler` with
//!   the hint's seed, `reference_seed`; the rules mask when there is no history, as
//!   `range-ev cause` does).
//! * `hist`: the app's same 2,048 candidates weighed by the history posterior (as
//!   `range-ev cause` builds `Layout::Hist`).
//! * `range`: the benchmark's own distribution (`range-ev cause`'s `Layout::Range`): the
//!   listed posterior up to `--max-listed` layouts, else `--kept` layouts of a walk from
//!   the real deal, `--thin` steps apart. A control: its means must agree with the bench.
//!
//! Each source draws `--layouts` layouts with its own random numbers:
//! `PortableRng::seed_from_u64(mix(seed, game seed) ^ salt(source))` ([`source_rng`]).
//! In every layout every move of the position's bench record (the bench's order, rebuilt
//! from the stated record as `range-ev bench` does) is played, then all four seats play
//! the network's top move to the end ([`play_out`]); the value is the mover's final score.
//! The same layouts serve every move (paired).
//!
//! Appends one JSON row per position to the output and skips ids already in it.

use big2_big2::belief_net::BeliefNet;
use big2_big2::history::deal_count;
use big2_big2::pvnet::PvNet;
use big2_big2::range::Hands;
use big2_big2::{Action, State};
use big2_evcheck::variant::{app_sampler, candidates, Layouts};
use big2_evcheck::{
    choose_moves, move_from_name, move_name, play_out, position_from_json, reference_seed,
    top_move, Position,
};
use big2_games::{Game, PortableRng};
use big2_search::Sampler;
use rand::SeedableRng;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// The sources in output order.
const SOURCES: [&str; 3] = ["app", "hist", "range"];

/// The bench's move cap (`range-ev bench --cap`, default 16).
const BENCH_CAP: usize = 16;

// Copied from `src/main.rs` (`read_rows`), private there.
fn read_rows(path: &str) -> Vec<Value> {
    std::fs::read_to_string(path)
        .map(|t| {
            t.lines()
                .filter(|l| !l.trim().is_empty())
                .filter_map(|l| serde_json::from_str(l).ok())
                .collect()
        })
        .unwrap_or_default()
}

// Copied from `src/main.rs` (`appender`), private there.
fn appender(path: &str) -> Mutex<std::fs::File> {
    Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap_or_else(|e| panic!("{path}: {e}")),
    )
}

// Copied from `src/main.rs` (`put`), private there.
fn put(out: &Mutex<std::fs::File>, row: &Value) {
    let mut f = out.lock().unwrap();
    writeln!(f, "{row}").unwrap();
    f.flush().unwrap();
}

// Copied from `src/main.rs` (`flag`), private there.
fn flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().unwrap_or_else(|_| panic!("bad {name}")))
        .unwrap_or(default)
}

/// Copied from `src/main.rs` (`posterior_layouts`, `range-ev cause`'s `Layout::Range`),
/// private there. Layouts from the history posterior: every layout with its weight when
/// there are at most `max_listed`, else `kept` layouts of a walk from the real deal,
/// `thin` steps apart. Returns the sampler, how it was made and how many layouts.
fn posterior_layouts(
    net: &Arc<PvNet>,
    pos: &Position,
    max_listed: usize,
    kept: usize,
    thin: usize,
) -> (Layouts, &'static str, usize) {
    let s = &pos.state;
    if deal_count(s, pos.seat) <= max_listed as f64 {
        let mut w = big2_big2::history::HistoryWeights::new(net.clone(), pos.seat);
        let l = big2_big2::range::list_posterior(&mut w, s, max_listed)
            .expect("the real deal is listed");
        let n = l.hands.len();
        let p = l.probabilities();
        return (Layouts::new(l.hands, &p), "listed", n);
    }
    let mut rng = PortableRng::seed_from_u64(pos.game_seed ^ 0x7A5E);
    let mut walk =
        big2_big2::range::Walk::new(net.clone(), s, pos.seat).expect("the real deal has weight");
    let mut hands = Vec::with_capacity(kept);
    for i in 0..kept {
        if i > 0 {
            for _ in 0..thin {
                walk.step(&mut rng);
            }
        }
        hands.push(walk.state().hands());
    }
    (Layouts::equal(hands), "walk", kept)
}

/// The app's 2,048 candidates weighed by the history posterior (`range-ev cause`'s
/// `Layout::Hist`, `variant::history_sampler`, rebuilt here from `variant::candidates`
/// so a position whose candidates all have zero history weight gives `None` instead of a
/// panic) and the effective number of candidates under those weights.
fn hist_layouts(
    net: &Arc<PvNet>,
    pos: &Position,
    belief: &BeliefNet,
    seed: u64,
) -> Option<(Layouts, f64)> {
    let (deals, _, lh) = candidates(net, &pos.state, pos.seat, belief, seed)?;
    // `variant::normalise(lh, 1.0)` (private there): `exp(l - max)` scaled to sum to 1.
    let mx = lh.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    if mx == f64::NEG_INFINITY {
        return None;
    }
    let w: Vec<f64> = lh
        .iter()
        .map(|&x| {
            if x == f64::NEG_INFINITY {
                0.0
            } else {
                (x - mx).exp()
            }
        })
        .collect();
    let total: f64 = w.iter().sum();
    let p: Vec<f64> = w.iter().map(|x| x / total).collect();
    let ess = 1.0 / p.iter().map(|x| x * x).sum::<f64>();
    let hands = deals.iter().map(|d| d.hands()).collect();
    Some((Layouts::new(hands, &p), ess))
}

/// The random numbers of source number `k` (0 = app, 1 = hist, 2 = range) at a position:
/// the run's seed mixed with the game seed as `benchmark` does, then a salt per source.
fn source_rng(seed: u64, game_seed: u64, k: usize) -> PortableRng {
    let base = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(game_seed);
    let salt = (k as u64 + 1).wrapping_mul(0xD1B5_4A32_D192_ED03);
    PortableRng::seed_from_u64(base ^ salt)
}

/// The moves `range-ev bench` valued at `pos` (its own code, `src/main.rs` `bench`): the
/// hint's listed moves and the network's top move kept, then the moves the app's search
/// visited most, up to `cap`, in the engine's legal-move order.
fn bench_moves(net: &PvNet, pos: &Position, stated: &Value, cap: usize) -> Vec<Action> {
    let s = &pos.state;
    let legal = s.legal_actions_vec();
    let named = |v: &Value| -> Action { move_from_name(s, v["move"].as_str().unwrap()).unwrap() };
    let mut keep: Vec<Action> = stated["hint"]
        .as_array()
        .unwrap()
        .iter()
        .map(named)
        .collect();
    keep.push(top_move(net, s, &legal));
    let visits: HashMap<Action, f64> = stated["judge"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| (named(m), m["visits"].as_f64().unwrap()))
        .collect();
    let rank: Vec<f64> = legal
        .iter()
        .map(|a| visits.get(a).copied().unwrap_or(0.0))
        .collect();
    choose_moves(&legal, &keep, &rank, cap)
}

/// The mover's final score after each of `moves` in `n` layouts drawn from `sampler`, every
/// seat then playing the network's top move: `[layout][move]`, and how many of the drawn
/// layouts are distinct. Each distinct layout is played once (the play-out is
/// deterministic).
fn values<S: Sampler<State> + ?Sized>(
    net: &PvNet,
    pos: &Position,
    moves: &[Action],
    sampler: &S,
    n: usize,
    rng: &mut PortableRng,
) -> (Vec<Vec<f64>>, usize) {
    let root = &pos.state;
    let seat = pos.seat;
    let mut cache: HashMap<Hands, Vec<f64>> = HashMap::new();
    let mut rows = Vec::with_capacity(n);
    for _ in 0..n {
        let d = sampler.sample(root, seat, rng);
        let h = d.hands();
        let row = cache.entry(h).or_insert_with(|| {
            moves
                .iter()
                .map(|&a| {
                    let mut s = d.clone();
                    s.apply(a);
                    play_out(net, s)
                        .outcome()
                        .expect("played to the end")
                        .scores[seat]
                })
                .collect()
        });
        rows.push(row.clone());
    }
    (rows, cache.len())
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 5 || args[..5].iter().any(|a| a.starts_with("--")) {
        eprintln!("usage: evsplit <positions.jsonl> <stated.jsonl> <bench.jsonl> <belief.pknn> <out.jsonl> [flags] (see the top of src/bin/evsplit.rs)");
        std::process::exit(2);
    }
    let (pos_path, stated_path, bench_path, belief_path, out_path) =
        (&args[0], &args[1], &args[2], &args[3], &args[4]);
    let n_layouts: usize = flag(&args, "--layouts", 64);
    let sources: String = flag(&args, "--sources", "app,hist,range".to_string());
    let first: usize = flag(&args, "--first", usize::MAX);
    let seed: u64 = flag(&args, "--seed", 1);
    let max_listed: usize = flag(&args, "--max-listed", 20_000);
    let kept: usize = flag(&args, "--kept", 512);
    let thin: usize = flag(&args, "--thin", 16);
    for s in sources.split(',') {
        assert!(SOURCES.contains(&s), "unknown source {s}");
    }
    let wanted = |name: &str| sources.split(',').any(|s| s == name);
    rayon::ThreadPoolBuilder::new()
        .num_threads(flag(&args, "--threads", 2))
        .build_global()
        .unwrap();
    let net = big2_app_api::solver::network();
    let belief = BeliefNet::from_bytes(&std::fs::read(belief_path).unwrap()).unwrap();
    let stated: HashMap<String, Value> = read_rows(stated_path)
        .into_iter()
        .map(|r| (r["id"].as_str().unwrap().to_string(), r))
        .collect();
    let bench: HashMap<String, Value> = read_rows(bench_path)
        .into_iter()
        .map(|r| (r["id"].as_str().unwrap().to_string(), r))
        .collect();
    let done: HashSet<String> = read_rows(out_path)
        .iter()
        .filter_map(|r| r["id"].as_str().map(str::to_string))
        .collect();
    let rows: Vec<Value> = read_rows(pos_path).into_iter().take(first).collect();
    let todo: Vec<(Position, u64)> = rows
        .iter()
        .map(|r| {
            let p = position_from_json(r).unwrap();
            let left = r["cards_left"]
                .as_u64()
                .unwrap_or_else(|| p.state.hand_sizes().iter().map(|&x| u64::from(x)).sum());
            (p, left)
        })
        .filter(|(p, _)| !done.contains(&p.id))
        .collect();
    eprintln!("{} positions to do, {} done", todo.len(), done.len());
    let out = appender(out_path);
    todo.par_iter().for_each(|(pos, cards_left)| {
        let Some(b) = bench.get(&pos.id) else {
            eprintln!("{}: no bench row, skipped", pos.id);
            return;
        };
        let st = stated.get(&pos.id);
        let s = &pos.state;
        let bench_names: Vec<String> = b["moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["move"].as_str().unwrap().to_string())
            .collect();
        // The bench's own move list, rebuilt from the stated row; the bench row's names
        // are the reference (a mismatch is reported and the bench row's moves are used).
        let rebuilt = st.map(|st| bench_moves(&net, pos, st, BENCH_CAP));
        let moves: Vec<Action> = match rebuilt {
            Some(r)
                if r.iter()
                    .map(|&a| move_name(a))
                    .eq(bench_names.iter().cloned()) =>
            {
                r
            }
            _ => {
                eprintln!(
                    "{}: move list not rebuilt from the stated row; the bench row's names used",
                    pos.id
                );
                bench_names
                    .iter()
                    .map(|t| move_from_name(s, t).unwrap())
                    .collect()
            }
        };
        let rs = reference_seed(pos.game_seed, s.history().len());
        let mut out_sources = serde_json::Map::new();
        let mut seconds = serde_json::Map::new();
        for (k, name) in SOURCES.iter().enumerate() {
            if !wanted(name) {
                continue;
            }
            let t = Instant::now();
            let mut rng = source_rng(seed, pos.game_seed, k);
            let v = match *name {
                "app" => {
                    // As `range-ev cause` and `solver::judge`: the rules mask without a history.
                    let (sampler, kind): (Box<dyn Sampler<State>>, &str) =
                        match app_sampler(s, pos.seat, &belief, rs) {
                            Some(ns) => (Box::new(ns), "belief"),
                            None => (Box::new(big2_search::RulesMask::default()), "rules-mask"),
                        };
                    let (v, distinct) =
                        values(&net, pos, &moves, sampler.as_ref(), n_layouts, &mut rng);
                    json!({ "kind": kind, "distinct": distinct, "v": v })
                }
                "hist" => match hist_layouts(&net, pos, &belief, rs) {
                    Some((l, ess)) => {
                        let (v, distinct) = values(&net, pos, &moves, &l, n_layouts, &mut rng);
                        json!({ "distinct": distinct, "ess": ess, "v": v })
                    }
                    None => Value::Null,
                },
                _ => {
                    let (l, kind, n) = posterior_layouts(&net, pos, max_listed, kept, thin);
                    let (v, distinct) = values(&net, pos, &moves, &l, n_layouts, &mut rng);
                    json!({ "kind": kind, "n": n, "distinct": distinct, "v": v })
                }
            };
            out_sources.insert(name.to_string(), v);
            seconds.insert(name.to_string(), json!(t.elapsed().as_secs_f64()));
        }
        let names: Vec<String> = moves.iter().map(|&a| move_name(a)).collect();
        put(
            &out,
            &json!({
                "id": pos.id, "cards_left": cards_left,
                "exact": st.and_then(|r| r["exact"].as_bool()),
                "moves": names, "sources": out_sources, "s": seconds,
            }),
        );
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use big2_evcheck::{find_position, Cell};

    fn position() -> Position {
        let net = big2_app_api::solver::network();
        (9_100u64..9_300)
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
            .unwrap()
    }

    /// Layouts that are all the real deal give, for every move, the score of one direct
    /// play-out of the real deal; one distinct layout.
    #[test]
    fn the_real_deal_alone_gives_the_direct_play_out() {
        let net = big2_app_api::solver::network();
        let p = position();
        let moves = p.state.legal_actions_vec();
        let l = Layouts::equal(vec![p.state.hands(); 3]);
        let mut rng = source_rng(1, p.game_seed, 0);
        let (v, distinct) = values(&net, &p, &moves, &l, 5, &mut rng);
        assert_eq!(distinct, 1);
        assert_eq!(v.len(), 5);
        for (k, &a) in moves.iter().enumerate() {
            let mut s = p.state.clone();
            s.apply(a);
            let direct = play_out(&net, s).outcome().unwrap().scores[p.seat];
            assert!(v.iter().all(|row| row[k] == direct));
        }
    }

    /// Every legal move's name reads back as the same move, and the bench's move list
    /// holds every legal move when the cap allows.
    #[test]
    fn move_names_round_trip() {
        let net = big2_app_api::solver::network();
        let p = position();
        let legal = p.state.legal_actions_vec();
        for &a in &legal {
            assert_eq!(move_from_name(&p.state, &move_name(a)).unwrap(), a);
        }
        let stated = json!({ "hint": [], "judge": [] });
        assert_eq!(bench_moves(&net, &p, &stated, legal.len()), legal);
    }

    /// The sources draw different random numbers.
    #[test]
    fn sources_have_their_own_random_numbers() {
        use rand::Rng;
        let x: Vec<u64> = (0..3).map(|k| source_rng(1, 7, k).gen()).collect();
        assert!(x[0] != x[1] && x[1] != x[2] && x[0] != x[2]);
    }
}
