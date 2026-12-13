//! `evbudget`: what hands that agree with the play cost, and what they buy. For each
//! benchmark position it values every benchmark move by play-outs (every seat plays the
//! network's top move, as the benchmark does) on two kinds of hidden hands:
//!
//! * `uni`: `--uniform` deals drawn uniformly among those the rules allow
//!   (`big2_search::RulesMask`: no history weighing, the cheapest hand guess);
//! * one weighted set per `--variants` entry `name:pop:listed:evals:ess`: the repo's own
//!   history weighing started fresh at the decision (`HistoryWeights::deals`): every deal
//!   with its exact history weight when there are at most `listed` of them, else `pop`
//!   uniform draws improved by resample-move (plan Task 61) until their effective sample
//!   size reaches `ess` or `evals` network calls are spent. The set's `--heaviest`
//!   heaviest deals are played out, heaviest first, and each keeps its share of the whole
//!   set's weight (so a prefix of them, renormalised, is the answer a search stopped
//!   early would give);
//! * `walk` (with `--walk chains:base:kept`): `chains` Metropolis walks over the hidden
//!   hands (`big2_big2::range::Walk`, the benchmark's own walk), each started cold at its
//!   own uniformly drawn deal that the history allows, so nothing of the real deal is
//!   used. A chain keeps one layout every `base` steps, `kept` of them, with the running
//!   count of its network calls at each. Any shorter walk (a burn-in, a wider spacing,
//!   fewer layouts, fewer chains) is read from the row with its cost.
//!
//! Every cost is counted in network calls: weighing from `HistoryStats`, play-outs one
//! call per decision with a choice (a forced move takes none). A run gives the same
//! counts on every machine, and a phone time is calls times the phone's time a call.
//!
//! ```text
//! evbudget <positions.jsonl> <bench.jsonl> <out.jsonl>
//!     [--uniform 256] [--heaviest 256] [--threads 2] [--first N] [--seed 1]
//!     [--variants a:512:20000:100000:100,b:256:20000:20000:50,c:2048:20000:400000:400,d:128:20000:5000:30]
//!     [--walk none]
//! ```
//!
//! `--uniform 0 --variants none --walk 4:16:512` runs the walks alone.
//!
//! The default variants list every deal when there are at most 20,000 (listing costs no
//! more than drawing there, since a seat's hand is weighed once however many deals hold
//! it), and differ in the drawn case: `d` 128 deals to an effective 30, `b` 256 to 50,
//! `a` 512 to 100 (the engine's own target), `c` 2,048 to 400.
//!
//! Appends one JSON row per position to the output and skips ids already in it:
//! `{id, cards_left, deal_count, moves, uni: {n, distinct, v[layout][move], calls, s},
//! sets: {name: {listed, n, ess, evals, rounds, replaced, ess_before, covered, p[layout],
//! v[layout][move], calls, s_weigh, s_play}}}`. `calls` are the play-outs' network calls
//! for every move listed; `evals` the weighing's; `covered` the share of the set's weight
//! on the layouts played. With `--walk` the row also has `walk: {base, kept, chains:
//! [{tries, start_evals, evals[layout], accepted[layout], impossible, distinct,
//! v[layout][move]}], calls, distinct, s_walk, s_play}`: `evals` and `accepted` are running
//! totals at each kept layout (`evals` with the cold start's `start_evals` in it), and
//! `calls` the play-outs' calls for the `distinct` layouts of all chains.

use big2_big2::history::{deal_count, HistoryWeights, Resample};
use big2_big2::pvnet::PvNet;
use big2_big2::range::{Hands, Walk};
use big2_big2::State;
use big2_evcheck::{move_from_name, position_from_json, top_move, Position};
use big2_games::{Game, PortableRng};
use big2_search::Sampler;
use rand::SeedableRng;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// One weighted set to build: see the top of the file.
#[derive(Clone, Debug, PartialEq)]
struct Variant {
    name: String,
    pop: usize,
    listed: usize,
    evals: u64,
    ess: f64,
}

/// `name:pop:listed:evals:ess,...` read into variants.
fn parse_variants(text: &str) -> Result<Vec<Variant>, String> {
    text.split(',')
        .filter(|t| !t.is_empty() && *t != "none")
        .map(|t| {
            let f: Vec<&str> = t.split(':').collect();
            if f.len() != 5 {
                return Err(format!("variant '{t}': want name:pop:listed:evals:ess"));
            }
            let num = |k: usize| f[k].parse::<f64>().map_err(|_| format!("variant '{t}'"));
            Ok(Variant {
                name: f[0].to_string(),
                pop: num(1)? as usize,
                listed: num(2)? as usize,
                evals: num(3)? as u64,
                ess: num(4)?,
            })
        })
        .collect()
}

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

// Copied from `src/main.rs` (`flag`), private there.
fn flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().unwrap_or_else(|_| panic!("bad {name}")))
        .unwrap_or(default)
}

/// The random numbers of source number `k` at a position (0 = `uni`, then the variants
/// in order): the run's seed mixed with the game seed, then a salt per source.
fn source_rng(seed: u64, game_seed: u64, k: usize) -> PortableRng {
    let base = seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(game_seed);
    let salt = (k as u64 + 11).wrapping_mul(0xD1B5_4A32_D192_ED03);
    PortableRng::seed_from_u64(base ^ salt)
}

/// `s` played to the end with every seat's top move; `calls` grows by one for every
/// decision with a choice (the network is not asked about a forced move).
fn play_out_counted(net: &PvNet, mut s: State, calls: &mut u64) -> State {
    let mut legal = Vec::with_capacity(64);
    while s.current_player().is_some() {
        s.legal_actions(&mut legal);
        *calls += u64::from(legal.len() > 1);
        let a = top_move(net, &s, &legal);
        s.apply(a);
    }
    s
}

/// The mover's final score after each of `moves` in the deal `d`, and the calls spent.
fn row_of(net: &PvNet, pos: &Position, moves: &[big2_big2::Action], d: &State) -> (Vec<f64>, u64) {
    let mut calls = 0;
    let row = moves
        .iter()
        .map(|&a| {
            let mut s = d.clone();
            s.apply(a);
            play_out_counted(net, s, &mut calls)
                .outcome()
                .expect("played to the end")
                .scores[pos.seat]
        })
        .collect();
    (row, calls)
}

/// `exp(l - max)` scaled to sum to 1 (`-inf` gives 0).
fn normalise(lw: &[f64]) -> Vec<f64> {
    let mx = lw.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = lw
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
    w.iter().map(|x| x / total).collect()
}

/// The `uni` source: `n` uniform possible deals (drawn with replacement; a deal drawn
/// again is played once but its calls are counted once too, as a phone would cache it).
fn uniform_rows(
    net: &PvNet,
    pos: &Position,
    moves: &[big2_big2::Action],
    n: usize,
    rng: &mut PortableRng,
) -> Value {
    let t = Instant::now();
    let sampler = big2_search::RulesMask::default();
    let mut cache: HashMap<Hands, Vec<f64>> = HashMap::new();
    let (mut rows, mut calls) = (Vec::with_capacity(n), 0u64);
    for _ in 0..n {
        let d = sampler.sample(&pos.state, pos.seat, rng);
        let row = cache.entry(d.hands()).or_insert_with(|| {
            let (row, c) = row_of(net, pos, moves, &d);
            calls += c;
            row
        });
        rows.push(row.clone());
    }
    json!({ "n": n, "distinct": cache.len(), "v": rows, "calls": calls,
            "s": t.elapsed().as_secs_f64() })
}

/// One weighted set: built fresh, its `heaviest` heaviest deals played out.
fn weighted_set(
    net: &Arc<PvNet>,
    pos: &Position,
    moves: &[big2_big2::Action],
    v: &Variant,
    heaviest: usize,
    rng: &mut PortableRng,
) -> Value {
    let t = Instant::now();
    let mut w = HistoryWeights::new(net.clone(), pos.seat);
    w.resample = Some(Resample {
        target_ess: v.ess,
        max_evals: v.evals,
        ..Resample::default()
    });
    let hd = w.deals(&pos.state, v.listed, v.pop, rng);
    let st = w.stats();
    let evals = st.replay_evals + st.update_evals;
    let s_weigh = t.elapsed().as_secs_f64();
    let p = normalise(&hd.log_weights);
    let ess = 1.0 / p.iter().map(|x| x * x).sum::<f64>();
    let mut order: Vec<usize> = (0..p.len()).collect();
    order.sort_by(|&a, &b| p[b].total_cmp(&p[a]).then(a.cmp(&b)));
    order.truncate(heaviest);
    let t = Instant::now();
    let (mut rows, mut calls) = (Vec::with_capacity(order.len()), 0u64);
    for &i in &order {
        let (row, c) = row_of(net, pos, moves, &hd.deals[i]);
        calls += c;
        rows.push(row);
    }
    let kept: Vec<f64> = order.iter().map(|&i| p[i]).collect();
    let rep = hd.resample.unwrap_or_default();
    json!({
        "listed": hd.listed, "n": hd.deals.len(), "ess": ess, "evals": evals,
        "rounds": rep.rounds, "replaced": rep.replaced, "ess_before": rep.ess_before,
        "covered": kept.iter().sum::<f64>(), "p": kept, "v": rows, "calls": calls,
        "s_weigh": s_weigh, "s_play": t.elapsed().as_secs_f64(),
    })
}

/// The cold-start walks of `--walk chains:base:kept`: see the top of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct WalkSpec {
    chains: usize,
    base: usize,
    kept: usize,
}

/// `chains:base:kept` read into a spec; `none` (or nothing) is no walk.
fn parse_walk(text: &str) -> Result<Option<WalkSpec>, String> {
    if text.is_empty() || text == "none" {
        return Ok(None);
    }
    let f: Vec<usize> = text.split(':').map(|x| x.parse().unwrap_or(0)).collect();
    match f[..] {
        [chains, base, kept] if chains > 0 && base > 0 && kept > 0 => {
            Ok(Some(WalkSpec { chains, base, kept }))
        }
        _ => Err(format!("walk '{text}': want chains:base:kept, all above 0")),
    }
}

/// The `walk` source: see the top of the file. A layout met again (in any chain) is
/// played once and its calls are counted once, as a phone would cache it.
fn walk_rows(
    net: &Arc<PvNet>,
    pos: &Position,
    moves: &[big2_big2::Action],
    spec: WalkSpec,
    seed: u64,
) -> Value {
    let mut cache: HashMap<Hands, Vec<f64>> = HashMap::new();
    let (mut calls, mut s_walk, mut s_play) = (0u64, 0.0, 0.0);
    let mut chains = Vec::with_capacity(spec.chains);
    for c in 0..spec.chains {
        let mut rng = source_rng(seed, pos.game_seed, 100 + c);
        let t = Instant::now();
        let mut walk =
            Walk::new(net.clone(), &pos.state, pos.seat).expect("the real deal has weight");
        // The real deal only builds the walk: weighing it is no cost of a cold walk.
        let evals0 = walk.evals();
        let mut tries = 0u32;
        loop {
            let d = pos.state.determinize(pos.seat, &mut rng);
            tries += 1;
            if walk.jump(&d.hands()) {
                break;
            }
        }
        let start_evals = walk.evals() - evals0;
        let mut evals = Vec::with_capacity(spec.kept);
        let mut accepted = Vec::with_capacity(spec.kept);
        let mut layouts = Vec::with_capacity(spec.kept);
        for _ in 0..spec.kept {
            for _ in 0..spec.base {
                walk.step(&mut rng);
            }
            evals.push(walk.evals() - evals0);
            accepted.push(walk.stats().accepted);
            layouts.push(walk.state().clone());
        }
        s_walk += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let mut distinct = HashSet::new();
        let rows: Vec<Vec<f64>> = layouts
            .iter()
            .map(|d| {
                distinct.insert(d.hands());
                cache
                    .entry(d.hands())
                    .or_insert_with(|| {
                        let (row, k) = row_of(net, pos, moves, d);
                        calls += k;
                        row
                    })
                    .clone()
            })
            .collect();
        s_play += t.elapsed().as_secs_f64();
        chains.push(json!({
            "tries": tries, "start_evals": start_evals, "evals": evals,
            "accepted": accepted, "impossible": walk.stats().impossible,
            "distinct": distinct.len(), "v": rows,
        }));
    }
    json!({
        "base": spec.base, "kept": spec.kept, "chains": chains, "calls": calls,
        "distinct": cache.len(), "s_walk": s_walk, "s_play": s_play,
    })
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 || args[..3].iter().any(|a| a.starts_with("--")) {
        eprintln!("usage: evbudget <positions.jsonl> <bench.jsonl> <out.jsonl> [flags] (see the top of crates/evcheck/src/bin/evbudget.rs)");
        std::process::exit(2);
    }
    let (pos_path, bench_path, out_path) = (&args[0], &args[1], &args[2]);
    let n_uniform: usize = flag(&args, "--uniform", 256);
    let heaviest: usize = flag(&args, "--heaviest", 256);
    let first: usize = flag(&args, "--first", usize::MAX);
    let seed: u64 = flag(&args, "--seed", 1);
    let variants = parse_variants(&flag(
        &args,
        "--variants",
        "a:512:20000:100000:100,b:256:20000:20000:50,c:2048:20000:400000:400,d:128:20000:5000:30"
            .to_string(),
    ))
    .unwrap_or_else(|e| panic!("{e}"));
    let walk =
        parse_walk(&flag(&args, "--walk", "none".to_string())).unwrap_or_else(|e| panic!("{e}"));
    rayon::ThreadPoolBuilder::new()
        .num_threads(flag(&args, "--threads", 2))
        .build_global()
        .unwrap();
    let net = big2_app_api::solver::network();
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
    let out = Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out_path)
            .unwrap_or_else(|e| panic!("{out_path}: {e}")),
    );
    todo.par_iter().for_each(|(pos, cards_left)| {
        let Some(b) = bench.get(&pos.id) else {
            eprintln!("{}: no bench row, skipped", pos.id);
            return;
        };
        let names: Vec<String> = b["moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["move"].as_str().unwrap().to_string())
            .collect();
        let moves: Vec<big2_big2::Action> = names
            .iter()
            .map(|t| move_from_name(&pos.state, t).unwrap())
            .collect();
        let uni = uniform_rows(
            &net,
            pos,
            &moves,
            n_uniform,
            &mut source_rng(seed, pos.game_seed, 0),
        );
        let mut sets = serde_json::Map::new();
        for (k, v) in variants.iter().enumerate() {
            let mut rng = source_rng(seed, pos.game_seed, k + 1);
            sets.insert(
                v.name.clone(),
                weighted_set(&net, pos, &moves, v, heaviest, &mut rng),
            );
        }
        let mut row = json!({
            "id": pos.id, "cards_left": cards_left,
            "deal_count": deal_count(&pos.state, pos.seat),
            "moves": names, "uni": uni, "sets": sets,
        });
        if let Some(spec) = walk {
            row["walk"] = walk_rows(&net, pos, &moves, spec, seed);
        }
        let mut f = out.lock().unwrap();
        writeln!(f, "{row}").unwrap();
        f.flush().unwrap();
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use big2_evcheck::{find_position, play_out, Cell};

    fn position(band: usize) -> Position {
        let net = big2_app_api::solver::network();
        (9_100u64..9_400)
            .find_map(|s| find_position(&net, s, Cell { band, lead: false }))
            .unwrap()
    }

    #[test]
    fn variants_parse() {
        let v = parse_variants("a:512:512:100000:100,d:128:64:5000:50").unwrap();
        assert_eq!(v.len(), 2);
        assert_eq!(
            v[1],
            Variant {
                name: "d".into(),
                pop: 128,
                listed: 64,
                evals: 5000,
                ess: 50.0
            }
        );
        assert!(parse_variants("a:1:2:3").is_err());
    }

    #[test]
    fn walks_parse() {
        assert_eq!(parse_walk("none"), Ok(None));
        assert_eq!(
            parse_walk("4:16:512"),
            Ok(Some(WalkSpec {
                chains: 4,
                base: 16,
                kept: 512
            }))
        );
        assert!(parse_walk("4:16").is_err());
        assert!(parse_walk("4:0:8").is_err());
        assert_eq!(parse_variants("none"), Ok(vec![]));
    }

    /// The walk source keeps the layouts asked for in every chain, its running counts
    /// only grow, a kept layout is one the history allows and its row is the play-out of
    /// that layout, and the same seed gives the same row again.
    #[test]
    fn a_cold_walk_keeps_possible_layouts_and_counts_its_calls() {
        let net = big2_app_api::solver::network();
        let p = position(3);
        let moves: Vec<_> = p.state.legal_actions_vec().into_iter().take(2).collect();
        let spec = WalkSpec {
            chains: 2,
            base: 4,
            kept: 6,
        };
        let w = walk_rows(&net, &p, &moves, spec, 1);
        let chains = w["chains"].as_array().unwrap();
        assert_eq!(chains.len(), 2);
        for c in chains {
            let evals: Vec<u64> = c["evals"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap())
                .collect();
            assert_eq!(evals.len(), 6);
            assert!(evals.windows(2).all(|w| w[0] <= w[1]));
            assert!(evals[0] >= c["start_evals"].as_u64().unwrap());
            assert!(c["start_evals"].as_u64().unwrap() > 0);
            assert!(c["tries"].as_u64().unwrap() >= 1);
            let v = c["v"].as_array().unwrap();
            assert_eq!(v.len(), 6);
            assert!(v.iter().all(|r| r.as_array().unwrap().len() == 2));
            let d = c["distinct"].as_u64().unwrap();
            assert!((1..=6).contains(&d));
        }
        assert!(w["calls"].as_u64().unwrap() > 0);
        assert!(w["distinct"].as_u64().unwrap() <= 12);
        // The same walk by hand: the first chain's first kept layout and its row.
        let mut rng = source_rng(1, p.game_seed, 100);
        let mut walk = Walk::new(net.clone(), &p.state, p.seat).unwrap();
        loop {
            let d = p.state.determinize(p.seat, &mut rng);
            if walk.jump(&d.hands()) {
                break;
            }
        }
        for _ in 0..4 {
            walk.step(&mut rng);
        }
        assert!(walk.log_lik() > f64::NEG_INFINITY);
        let (row, _) = row_of(&net, &p, &moves, walk.state());
        let got: Vec<f64> = chains[0]["v"][0]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert_eq!(got, row);
        let again = walk_rows(&net, &p, &moves, spec, 1);
        assert_eq!(again["chains"][1]["v"], w["chains"][1]["v"]);
        assert_eq!(again["chains"][1]["evals"], w["chains"][1]["evals"]);
    }

    /// The counted play-out ends where the crate's own play-out ends, and counts a call
    /// for every decision with a choice.
    #[test]
    fn the_counted_play_out_is_the_play_out() {
        let net = big2_app_api::solver::network();
        let p = position(4);
        let mut calls = 0;
        let a = play_out_counted(&net, p.state.clone(), &mut calls);
        let b = play_out(&net, p.state.clone());
        assert_eq!(a.outcome().unwrap().scores, b.outcome().unwrap().scores);
        let mut s = p.state.clone();
        let (mut legal, mut want) = (Vec::new(), 0u64);
        while s.current_player().is_some() {
            s.legal_actions(&mut legal);
            want += u64::from(legal.len() > 1);
            let m = top_move(&net, &s, &legal);
            s.apply(m);
        }
        assert!(calls > 0);
        assert_eq!(calls, want);
    }

    /// A late position whose deals are all listed: the set is the whole listing, its
    /// weights sum to 1 heaviest first, the weighing made network calls, and the weighted
    /// mean of the rows is the mean over the listing computed directly.
    #[test]
    fn a_listed_set_is_the_whole_listing() {
        let net = big2_app_api::solver::network();
        let p = position(5);
        let n = deal_count(&p.state, p.seat);
        assert!(n <= 200_000.0, "the test position has {n} deals");
        let moves = p.state.legal_actions_vec();
        let v = Variant {
            name: "t".into(),
            pop: 64,
            listed: 200_000,
            evals: 1_000,
            ess: 100.0,
        };
        let mut rng = source_rng(1, p.game_seed, 1);
        let set = weighted_set(&net, &p, &moves, &v, usize::MAX, &mut rng);
        assert_eq!(set["listed"], true);
        let pr: Vec<f64> = set["p"]
            .as_array()
            .unwrap()
            .iter()
            .map(|x| x.as_f64().unwrap())
            .collect();
        assert!(pr.windows(2).all(|w| w[0] >= w[1]));
        assert!((pr.iter().sum::<f64>() - 1.0).abs() < 1e-9);
        assert!((set["covered"].as_f64().unwrap() - 1.0).abs() < 1e-9);
        // Directly: every deal the history allows, weighed, the first move played out.
        let mut w = HistoryWeights::new(net.clone(), p.seat);
        let hd = w.deals(&p.state, 200_000, 64, &mut source_rng(1, p.game_seed, 9));
        assert_eq!(hd.deals.len(), pr.len());
        let q = normalise(&hd.log_weights);
        let direct: f64 = hd
            .deals
            .iter()
            .zip(&q)
            .map(|(d, &q)| {
                let mut s = d.clone();
                s.apply(moves[0]);
                q * play_out(&net, s).outcome().unwrap().scores[p.seat]
            })
            .sum();
        let got: f64 = set["v"]
            .as_array()
            .unwrap()
            .iter()
            .zip(&pr)
            .map(|(row, &q)| q * row[0].as_f64().unwrap())
            .sum();
        assert!((got - direct).abs() < 1e-9, "{got} against {direct}");
    }

    /// A drawn set keeps to its budget of network calls (within one round's overshoot),
    /// its deals are possible, and the uniform source returns the layouts asked for.
    #[test]
    fn a_drawn_set_keeps_to_its_budget() {
        let net = big2_app_api::solver::network();
        let p = position(1);
        let moves: Vec<_> = p.state.legal_actions_vec().into_iter().take(2).collect();
        let v = Variant {
            name: "t".into(),
            pop: 64,
            listed: 16,
            evals: 2_000,
            ess: 1e9,
        };
        let set = weighted_set(&net, &p, &moves, &v, 8, &mut source_rng(1, p.game_seed, 1));
        assert_eq!(set["listed"], false);
        assert_eq!(set["v"].as_array().unwrap().len(), 8);
        let evals = set["evals"].as_u64().unwrap();
        assert!(evals > 0 && evals < 2_000 + 64 * 64, "{evals} calls");
        assert!(set["covered"].as_f64().unwrap() <= 1.0 + 1e-9);
        let uni = uniform_rows(&net, &p, &moves, 12, &mut source_rng(1, p.game_seed, 0));
        assert_eq!(uni["v"].as_array().unwrap().len(), 12);
        assert!(uni["calls"].as_u64().unwrap() > 0);
    }
}
