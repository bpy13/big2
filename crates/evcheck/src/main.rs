//! `range-ev`: the runner of the range-EV check
//! (`docs/study-results/2026-12-10-hint-ev-range-check.md`).
//!
//! ```text
//! range-ev positions <per-cell> <seed> <positions.jsonl>
//! range-ev subset <positions.jsonl> <per-cell> <subset.jsonl>
//! range-ev stated <positions.jsonl> <belief.pknn> <stated.jsonl> [seed-shift]
//! range-ev bench <positions.jsonl> <stated.jsonl> <out.jsonl> [--layouts 1024] [--thin 16]
//!     [--burn 4096] [--seed 1] [--mode auto|walk|random-start] [--cap 16] [--open-hand 10] [--play top|t1]
//!     [--threads 2] [--only listed|unlisted] [--first N]
//! range-ev cause <positions.jsonl> <stated.jsonl> <belief.pknn> <out.jsonl> [--threads 2]
//!     [--only <variant>,<variant>] [--first N] [--max-listed 20000] [--kept 512] [--thin 16]
//!     [--tag <suffix>] [--no-check] [--net <search network.pknn>]
//! range-ev labels <deals> <seed> <labels.jsonl> [--layouts 32] [--thin 8] [--cap 8] [--threads 2]
//! ```
//!
//! `labels`: value-head training labels (Task 77): the benchmark's convention, small.
//!
//! `cause`: the hint's search taken apart (Task 75): the test copy of the search
//! (`variant.rs`) with one switch changed at a time ([`VARIANTS`]), how the app's
//! layouts compare with the history posterior, on every position the search answered.
//!
//! `positions`: decisions from fresh deals played by the app's network at temperature 1
//! in all seats, `per-cell` for each of the twelve cells (six stages, leading or
//! following). `subset`: the first `per-cell` positions of each cell (for the check
//! runs). `stated`: what the app shows there: `Api::hint` (belief network loaded,
//! no time budget) and `solver::judge`'s value of every move from the same search.
//! (`seed-shift`: the same with another game seed, so the search draws other random
//! numbers: how far the hint repeats). `bench`: the benchmark EV of every kept move. Every
//! command appends to its output and
//! skips the positions already in it, so a stopped run carries on when started again.
//! The network is the one embedded in the app (`big2_app_api::solver::network`).

use big2_app_api::shapes::{action_from_json, ActionJson};
use big2_app_api::solver::{judge, network, REFERENCE_SIMULATIONS};
use big2_app_api::Api;
use big2_big2::belief_net::BeliefNet;
use big2_big2::history::deal_count;
use big2_big2::Action;
use big2_evcheck::variant::{
    self, app_sampler, belief_check, belief_power_sampler, candidates, history_sampler,
    sir_sampler, Layouts, Leaf, VariantConfig,
};
use big2_evcheck::*;
use big2_games::Game;
use rand::SeedableRng;
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::io::Write;
use std::sync::Mutex;
use std::time::Instant;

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

fn appender(path: &str) -> Mutex<std::fs::File> {
    Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(path)
            .unwrap_or_else(|e| panic!("{path}: {e}")),
    )
}

fn put(out: &Mutex<std::fs::File>, row: &Value) {
    let mut f = out.lock().unwrap();
    writeln!(f, "{row}").unwrap();
    f.flush().unwrap();
}

fn parse(s: &str) -> Value {
    let v: Value = serde_json::from_str(s).expect("JSON");
    assert!(v.get("error").is_none(), "error: {v}");
    v
}

fn positions(per_cell: usize, seed: u64, path: &str) {
    let net = network();
    let all = cells();
    let mut have: HashMap<Cell, usize> = HashMap::new();
    let mut rows = Vec::new();
    let (mut game, mut tried) = (0u64, 0u64);
    loop {
        // The cell is chosen from the earlier games alone, never from this deal's cards.
        let open: Vec<Cell> = all
            .iter()
            .copied()
            .filter(|c| have.get(c).copied().unwrap_or(0) < per_cell)
            .collect();
        if open.is_empty() {
            break;
        }
        let cell = open[game as usize % open.len()];
        let game_seed = seed * 10_000_000 + game;
        game += 1;
        tried += 1;
        if let Some(p) = find_position(&net, game_seed, cell) {
            *have.entry(cell).or_default() += 1;
            rows.push(position_to_json(&p));
        }
    }
    let text: String = rows.iter().map(|r| format!("{r}\n")).collect();
    std::fs::write(path, text).unwrap();
    eprintln!("{} positions from {tried} deals", rows.len());
}

fn subset(pos_path: &str, per_cell: usize, out_path: &str) {
    let mut have: HashMap<(u64, bool), usize> = HashMap::new();
    let mut text = String::new();
    for row in read_rows(pos_path) {
        let n = have
            .entry((
                row["band"].as_u64().unwrap(),
                row["lead"].as_bool().unwrap(),
            ))
            .or_default();
        if *n < per_cell {
            *n += 1;
            text += &format!("{row}\n");
        }
    }
    std::fs::write(out_path, text).unwrap();
}

fn stated(pos_path: &str, belief_path: &str, out_path: &str, seed_shift: u64) {
    let bytes = std::fs::read(belief_path).unwrap();
    let belief = BeliefNet::from_bytes(&bytes).unwrap();
    let mut api = Api::new();
    parse(&api.load_belief(&bytes));
    assert!(api.has_belief());
    let done: HashSet<String> = read_rows(out_path)
        .iter()
        .filter_map(|r| r["id"].as_str().map(str::to_string))
        .collect();
    let out = appender(out_path);
    for mut row in read_rows(pos_path) {
        let mut pos = position_from_json(&row).unwrap();
        if done.contains(&pos.id) {
            continue;
        }
        // Another game seed gives the search other random numbers (the repeat run).
        pos.game_seed += seed_shift;
        row["position"]["seed"] = json!(pos.game_seed);
        // Exactly the app's call: restore the position, ask for the hint, no time budget.
        let id = parse(&api.restore(&row["position"].to_string()))["game_id"]
            .as_str()
            .unwrap()
            .to_string();
        let t = Instant::now();
        let hint = parse(&api.hint(&id, pos.seat, 0));
        let hint_s = t.elapsed().as_secs_f64();
        api.drop_game(&id);
        // The same search again for every move's value (the hint lists three).
        let state = &pos.state;
        let j = judge(
            state,
            None,
            REFERENCE_SIMULATIONS,
            None,
            reference_seed(pos.game_seed, state.history().len()),
            Some(&belief),
        );
        let round2 = |x: f64| (x * 100.0).round() / 100.0;
        let same = hint["moves"]
            .as_array()
            .unwrap()
            .iter()
            .zip(&j.analysis.moves)
            .all(|(h, m)| {
                let a: ActionJson = serde_json::from_value(h["action"].clone()).unwrap();
                action_from_json(state, &a).ok() == Some(m.action)
                    && h["score"].as_f64() == Some(round2(m.mean_score))
                    && h["numbers"]["visits"].as_u64() == Some(m.visits)
            });
        let listed: Vec<Value> = hint["moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|h| {
                let a: ActionJson = serde_json::from_value(h["action"].clone()).unwrap();
                json!({
                    "move": move_name(action_from_json(state, &a).unwrap()),
                    "score": h["score"], "win_rate": h["win_rate"], "loss": h["loss"],
                    "loss_se": h["loss_se"], "visits": h["numbers"]["visits"],
                    "share": h["numbers"]["share"], "score_ci95": h["numbers"]["score_ci95"],
                })
            })
            .collect();
        let moves: Vec<Value> = j
            .analysis
            .moves
            .iter()
            .map(|m| {
                json!({ "move": move_name(m.action), "visits": m.visits, "score": m.mean_score,
                        "score_ci95": m.score_ci95, "win_rate": m.win_rate })
            })
            .collect();
        put(
            &out,
            &json!({
                "id": pos.id, "belief_loaded": true, "hint": listed,
                "quality": hint["quality"], "trivial": hint["trivial"],
                "simulations": hint["simulations"], "hint_s": hint_s,
                "judge_matches_hint": same, "exact": j.exact, "judge": moves,
            }),
        );
    }
}

fn flag<T: std::str::FromStr>(args: &[String], name: &str, default: T) -> T {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .map(|v| v.parse().unwrap_or_else(|_| panic!("bad {name}")))
        .unwrap_or(default)
}

fn bench(args: &[String]) {
    let (pos_path, stated_path, out_path) = (&args[0], &args[1], &args[2]);
    let cfg = BenchConfig {
        layouts: flag(args, "--layouts", 1024),
        thin: flag(args, "--thin", 16),
        burn: flag(args, "--burn", 4096),
        seed: flag(args, "--seed", 1),
        mode: match flag(args, "--mode", "auto".to_string()).as_str() {
            "auto" => Mode::Auto,
            "walk" => Mode::Walk,
            "random-start" => Mode::RandomStart,
            m => panic!("unknown mode {m}"),
        },
        cap: flag(args, "--cap", 16),
        open_hand_cards: flag(args, "--open-hand", 10),
        sampled_play: flag(args, "--play", "top".to_string()) == "t1",
    };
    let only = flag(args, "--only", String::new());
    let first: usize = flag(args, "--first", usize::MAX);
    rayon::ThreadPoolBuilder::new()
        .num_threads(flag(args, "--threads", 2))
        .build_global()
        .unwrap();
    let net = network();
    let hints: HashMap<String, Value> = read_rows(stated_path)
        .into_iter()
        .map(|r| (r["id"].as_str().unwrap().to_string(), r))
        .collect();
    let done: HashSet<String> = read_rows(out_path)
        .iter()
        .filter_map(|r| r["id"].as_str().map(str::to_string))
        .collect();
    let todo: Vec<Position> = read_rows(pos_path)
        .iter()
        .map(|r| position_from_json(r).unwrap())
        .filter(|p| {
            let few = deal_count(&p.state, p.seat) <= MAX_LISTED as f64;
            match only.as_str() {
                "listed" => few,
                "unlisted" => !few,
                _ => true,
            }
        })
        .take(first)
        .filter(|p| !done.contains(&p.id))
        .collect();
    eprintln!("{} positions to do, {} done", todo.len(), done.len());
    let out = appender(out_path);
    todo.par_iter().for_each(|pos| {
        let s = &pos.state;
        let legal = s.legal_actions_vec();
        let h = hints
            .get(&pos.id)
            .unwrap_or_else(|| panic!("{}: no stated row", pos.id));
        let named =
            |v: &Value| -> Action { move_from_name(s, v["move"].as_str().unwrap()).unwrap() };
        // Always kept: the hint's listed moves and the network's top move. Then the
        // moves the app's search visited most.
        let mut keep: Vec<Action> = h["hint"].as_array().unwrap().iter().map(named).collect();
        keep.push(top_move(&net, s, &legal));
        let visits: HashMap<Action, f64> = h["judge"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| (named(m), m["visits"].as_f64().unwrap()))
            .collect();
        let rank: Vec<f64> = legal
            .iter()
            .map(|a| visits.get(a).copied().unwrap_or(0.0))
            .collect();
        let moves = choose_moves(&legal, &keep, &rank, cfg.cap);
        let r = benchmark(&net, pos, &moves, &cfg);
        put(&out, &bench_to_json(pos, &cfg, &r));
    });
}

/// Where a variant's search draws its layouts.
#[derive(Clone, Copy, PartialEq)]
enum Layout {
    /// The app's: the belief network's weights on 2,048 candidates.
    App,
    /// The history posterior (the benchmark's distribution): listed, or a walk.
    Range,
    /// The app's 2,048 candidates weighed by the history posterior.
    Hist,
    /// The app's 2,048 candidates weighed by the belief network to this fixed power
    /// (Task 76: the app tempers to at most 1).
    Power(f64),
    /// This many layouts drawn by the app's belief weights, weighed by the history
    /// (importance weights; Task 76's phone-sized history weighing).
    Sir(usize),
}

/// The variants of `cause`: name, leaf, layouts, c_puct, simulations.
const VARIANTS: [(&str, Leaf, Layout, f64, u64); 20] = [
    ("app", Leaf::Next, Layout::App, 2.5, 2000),
    ("mover", Leaf::Mover, Layout::App, 2.5, 2000),
    ("range", Leaf::Next, Layout::Range, 2.5, 2000),
    ("range_mover", Leaf::Mover, Layout::Range, 2.5, 2000),
    ("c025", Leaf::Next, Layout::App, 0.25, 2000),
    ("mover_c025", Leaf::Mover, Layout::App, 0.25, 2000),
    ("sims250", Leaf::Next, Layout::App, 2.5, 250),
    ("sims500", Leaf::Next, Layout::App, 2.5, 500),
    ("sims1000", Leaf::Next, Layout::App, 2.5, 1000),
    ("hist", Leaf::Next, Layout::Hist, 2.5, 2000),
    ("hist_mover", Leaf::Mover, Layout::Hist, 2.5, 2000),
    // About the app's search time: the mover's-side leaf costs about 1.7 times a simulation.
    ("mover_sims1000", Leaf::Mover, Layout::App, 2.5, 1000),
    ("hist_mover_sims1000", Leaf::Mover, Layout::Hist, 2.5, 1000),
    // Task 76: the belief network's weights untempered, and sharpened.
    ("mover_pow1", Leaf::Mover, Layout::Power(1.0), 2.5, 2000),
    ("mover_pow2", Leaf::Mover, Layout::Power(2.0), 2.5, 2000),
    ("mover_pow4", Leaf::Mover, Layout::Power(4.0), 2.5, 2000),
    ("mover_sir16", Leaf::Mover, Layout::Sir(16), 2.5, 2000),
    ("mover_sir64", Leaf::Mover, Layout::Sir(64), 2.5, 2000),
    ("mover_sir256", Leaf::Mover, Layout::Sir(256), 2.5, 2000),
    // Task 77's ceiling: the benchmark's own layouts with four times the simulations.
    (
        "range_mover_sims8000",
        Leaf::Mover,
        Layout::Range,
        2.5,
        8000,
    ),
];

/// Layouts from the history posterior: every layout with its weight when there are at
/// most `max_listed`, else `kept` layouts of a walk from the real deal, `thin` steps
/// apart. Returns the sampler and how it was made.
fn posterior_layouts(
    net: &std::sync::Arc<big2_big2::pvnet::PvNet>,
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
    let mut rng = big2_games::PortableRng::seed_from_u64(pos.game_seed ^ 0x7A5E);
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

fn cause(args: &[String]) {
    let (pos_path, stated_path, belief_path, out_path) = (&args[0], &args[1], &args[2], &args[3]);
    rayon::ThreadPoolBuilder::new()
        .num_threads(flag(args, "--threads", 2))
        .build_global()
        .unwrap();
    let only: String = flag(args, "--only", String::new());
    let first: usize = flag(args, "--first", usize::MAX);
    let max_listed: usize = flag(args, "--max-listed", 20_000);
    let kept: usize = flag(args, "--kept", 512);
    let thin: usize = flag(args, "--thin", 16);
    // Appended to every variant's name in the output, so a pass with other flags (say
    // `--kept 2048`) sits beside the first pass under its own names.
    let tag: String = flag(args, "--tag", String::new());
    let net = network();
    // Task 77: the search's own network (`--net`, a retrained file); the layouts and the
    // history weights stay the app's network, the model of how the others played.
    let search_net = match flag(args, "--net", String::new()) {
        p if p.is_empty() => net.clone(),
        p => std::sync::Arc::new(
            big2_big2::pvnet::PvNet::from_bytes(&std::fs::read(&p).unwrap()).unwrap(),
        ),
    };
    let belief = BeliefNet::from_bytes(&std::fs::read(belief_path).unwrap()).unwrap();
    let stated: HashMap<String, Value> = read_rows(stated_path)
        .into_iter()
        .map(|r| (r["id"].as_str().unwrap().to_string(), r))
        .collect();
    let done: HashSet<String> = read_rows(out_path)
        .iter()
        .filter_map(|r| r["id"].as_str().map(str::to_string))
        .collect();
    let todo: Vec<Position> = read_rows(pos_path)
        .iter()
        .map(|r| position_from_json(r).unwrap())
        .take(first)
        .filter(|p| !done.contains(&p.id))
        .collect();
    eprintln!("{} positions to do, {} done", todo.len(), done.len());
    let out = appender(out_path);
    todo.par_iter().for_each(|pos| {
        let st = &stated[&pos.id];
        let s = &pos.state;
        let rs = reference_seed(pos.game_seed, s.history().len());
        if st["exact"].as_bool() == Some(true) {
            put(&out, &json!({ "id": pos.id, "exact": true }));
            return;
        }
        let t = Instant::now();
        let app: Box<dyn big2_search::Sampler<big2_big2::State>> = match app_sampler(s, pos.seat, &belief, rs) {
            Some(ns) => Box::new(ns),
            None => Box::new(big2_search::RulesMask::default()),
        };
        // The history check weighs every candidate (2 s a position): skipped with --no-check.
        let check = (!args.iter().any(|a| a == "--no-check"))
            .then(|| belief_check(&net, s, pos.seat, &belief, rs))
            .flatten();
        let wanted = |name: &str| only.is_empty() || only.split(',').any(|o| o == name);
        let needs = |l: Layout| VARIANTS.iter().any(|v| v.2 == l && wanted(v.0));
        let range = needs(Layout::Range).then(|| posterior_layouts(&net, pos, max_listed, kept, thin));
        let t_layouts = t.elapsed().as_secs_f64();
        let th = Instant::now();
        let hist = if needs(Layout::Hist) { history_sampler(&net, s, pos.seat, &belief, rs) } else { None };
        let t_hist = th.elapsed().as_secs_f64();
        let needs_sir = VARIANTS.iter().any(|v| matches!(v.2, Layout::Sir(_)) && wanted(v.0));
        let cands = needs_sir.then(|| candidates(&net, s, pos.seat, &belief, rs)).flatten();
        let tempering = app_sampler(s, pos.seat, &belief, rs).map_or(1.0, |ns| ns.tempering());
        let mut sir_calls = serde_json::Map::new();
        let mut variants = serde_json::Map::new();
        let mut seconds = serde_json::Map::new();
        for (name, leaf, layout, c_puct, simulations) in VARIANTS {
            if !wanted(name) {
                continue;
            }
            let cfg = VariantConfig { simulations, c_puct, seed: rs, leaf };
            let tv = Instant::now();
            let power = match layout {
                Layout::Power(t) => belief_power_sampler(s, pos.seat, &belief, rs, t),
                Layout::Sir(k) => cands
                    .as_ref()
                    .and_then(|c| sir_sampler(&net, c, s, pos.seat, tempering, k, rs))
                    .map(|(l, calls)| {
                        sir_calls.insert(name.to_string(), json!(calls));
                        l
                    }),
                _ => None,
            };
            let sn = &search_net;
            let moves = match (layout, &range, &hist) {
                (Layout::Range, Some(r), _) => variant::search(s, pos.seat, &cfg, sn, &r.0),
                (Layout::Hist, _, Some(h)) => variant::search(s, pos.seat, &cfg, sn, h),
                (Layout::Power(_) | Layout::Sir(_), _, _) if power.is_some() => {
                    variant::search(s, pos.seat, &cfg, sn, power.as_ref().unwrap())
                }
                _ => variant::search(s, pos.seat, &cfg, sn, app.as_ref()),
            };
            let name = format!("{name}{tag}");
            seconds.insert(name.clone(), json!(tv.elapsed().as_secs_f64()));
            let rows: Vec<Value> = moves
                .iter()
                .map(|m| {
                    json!({ "move": move_name(m.action), "visits": m.visits, "score": m.mean,
                            "win_rate": m.win, "line": m.line, "line_depth": m.line_depth })
                })
                .collect();
            variants.insert(name, Value::Array(rows));
        }
        // The copy with the app's settings must give the app's own numbers.
        let same = variants.get("app").map(|v| {
            v.as_array().unwrap().iter().zip(st["judge"].as_array().unwrap()).all(|(a, b)| {
                a["move"] == b["move"]
                    && a["visits"] == b["visits"]
                    && (a["score"].as_f64().unwrap() - b["score"].as_f64().unwrap()).abs() < 1e-9
            })
        });
        put(
            &out,
            &json!({
                "id": pos.id, "exact": false, "app_matches_judge": same,
                "belief": check.map(|c| json!({
                    "possible": c.possible, "tempering": c.tempering, "belief_ess": c.belief_ess,
                    "history_ess": c.history_ess, "overlap": c.overlap,
                    "history_on_belief_half": c.history_on_belief_half })),
                "range_mode": range.as_ref().map(|r| r.1), "range_layouts": range.as_ref().map(|r| r.2),
                "s_layouts": t_layouts, "s_hist": t_hist, "s_variant": seconds, "sir_calls": sir_calls, "s_total": t.elapsed().as_secs_f64(),
                "variants": variants,
            }),
        );
    });
}

/// Value-head training labels (Task 77, stage 3): deal `games` fresh deals of seed
/// `seed` (cells taken in turn, as `positions` but never the check's seeds), and at each
/// position found, [`range_labels`]. A deal without a position in its cell writes a
/// `none` row, so a restarted run skips it too.
fn labels(args: &[String]) {
    let (games, seed, out_path): (u64, u64, &String) =
        (args[0].parse().unwrap(), args[1].parse().unwrap(), &args[2]);
    let layouts: usize = flag(args, "--layouts", 32);
    let thin: usize = flag(args, "--thin", 8);
    let cap: usize = flag(args, "--cap", 8);
    rayon::ThreadPoolBuilder::new()
        .num_threads(flag(args, "--threads", 2))
        .build_global()
        .unwrap();
    let net = network();
    let all = cells();
    let done: HashSet<String> = read_rows(out_path)
        .iter()
        .filter_map(|r| r["id"].as_str().map(str::to_string))
        .collect();
    eprintln!("{} deals, {} done", games, done.len());
    let out = appender(out_path);
    (0..games).into_par_iter().for_each(|g| {
        let game_seed = seed * 10_000_000 + g;
        let id = format!("g{game_seed}");
        if done.contains(&id) {
            return;
        }
        let t = Instant::now();
        let Some(p) = find_position(&net, game_seed, all[(g % all.len() as u64) as usize]) else {
            put(&out, &json!({ "id": id, "none": true }));
            return;
        };
        let labels: Vec<Value> = range_labels(&net, &p, layouts, thin, cap, seed)
            .iter()
            .map(|l| json!({ "move": move_name(l.action), "prior": l.prior, "mean": l.mean, "left": l.left }))
            .collect();
        let mut row = position_to_json(&p);
        let o = row.as_object_mut().unwrap();
        o.remove("position");
        o.insert("layouts".into(), json!(layouts));
        o.insert("thin".into(), json!(thin));
        o.insert("labels".into(), json!(labels));
        o.insert("s".into(), json!(t.elapsed().as_secs_f64()));
        put(&out, &row);
    });
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("positions") => {
            positions(args[1].parse().unwrap(), args[2].parse().unwrap(), &args[3])
        }
        Some("subset") => subset(&args[1], args[2].parse().unwrap(), &args[3]),
        Some("stated") => stated(
            &args[1],
            &args[2],
            &args[3],
            args.get(4).map_or(0, |s| s.parse().unwrap()),
        ),
        Some("bench") => bench(&args[1..]),
        Some("cause") => cause(&args[1..]),
        Some("labels") => labels(&args[1..]),
        _ => eprintln!(
            "usage: range-ev positions|subset|stated|bench ... (see the top of src/main.rs)"
        ),
    }
}
