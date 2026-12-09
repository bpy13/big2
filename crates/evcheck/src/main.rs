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
//! ```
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
use big2_evcheck::*;
use big2_games::Game;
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
        _ => eprintln!(
            "usage: range-ev positions|subset|stated|bench ... (see the top of src/main.rs)"
        ),
    }
}
