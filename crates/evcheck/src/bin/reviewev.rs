//! `reviewev`: the review call's answers (`Api::review_ev`, plan Task 78) on benchmark
//! positions, for the study's scorer (`review_measure.py big2 ... --extra
//! name=<out.jsonl>`, in the Dou Dizhu repo). Every move the benchmark values is the
//! caller's list; the human's move is the first of them (any listed move gives the same
//! EVs). One row a position: `{id, moves: [{move, ev}], source, hands, s}`.
//!
//! ```text
//! reviewev <positions.jsonl> <bench.jsonl> <out.jsonl> [--threads 2] [--first N] [--options '{}']
//!     [--evbudget-seed S]
//! ```
//!
//! `--evbudget-seed S` walks the hands `evbudget --seed S` walks at each position (its
//! walk source's seed: `S x 0x9E3779B97F4A7C15 + game seed`), to check the two agree.
//!
//! Appends to the output and skips ids already in it, so a stopped run carries on.

use big2_app_api::shapes::action_to_json;
use big2_app_api::Api;
use big2_evcheck::{move_from_name, position_from_json};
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

fn flag(args: &[String], name: &str, default: &str) -> String {
    args.iter()
        .position(|a| a == name)
        .and_then(|i| args.get(i + 1))
        .cloned()
        .unwrap_or_else(|| default.to_string())
}

/// The review of one benchmark position with `names` as the caller's list: the call's
/// response, after checking that the call's position is the benchmark's.
pub fn review_row(row: &Value, names: &[String], options: &Value) -> Result<Value, String> {
    let pos = position_from_json(row)?;
    let position = row["position"].to_string();
    let state = big2_app_api::api::state_from_position(&position).map_err(|e| e.detail)?;
    if state.hands() != pos.state.hands() || state.history() != pos.state.history() {
        return Err(format!("{}: the position JSON is another state", pos.id));
    }
    let moves: Vec<Value> = names
        .iter()
        .map(|t| move_from_name(&pos.state, t).map(|a| json!(action_to_json(a))))
        .collect::<Result<_, _>>()?;
    let mut o = options.clone();
    o["candidates"] = json!(moves);
    let r: Value = serde_json::from_str(&Api::new().review_ev(
        &position,
        &moves[0].to_string(),
        &o.to_string(),
        0,
    ))
    .map_err(|e| e.to_string())?;
    if r.get("error").is_some() {
        return Err(format!("{}: {r}", pos.id));
    }
    Ok(r)
}

/// The seed `evbudget --seed run_seed` gives its walk source at a position.
pub fn evbudget_walk_seed(run_seed: u64, game_seed: u64) -> u64 {
    run_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(game_seed)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    if args.len() < 3 || args[..3].iter().any(|a| a.starts_with("--")) {
        eprintln!("usage: reviewev <positions.jsonl> <bench.jsonl> <out.jsonl> [--threads 2] [--first N] [--options '{{}}']");
        std::process::exit(2);
    }
    let (pos_path, bench_path, out_path) = (&args[0], &args[1], &args[2]);
    let first: usize = flag(&args, "--first", &usize::MAX.to_string())
        .parse()
        .expect("bad --first");
    let options: Value =
        serde_json::from_str(&flag(&args, "--options", "{}")).expect("bad --options");
    let evbudget_seed: Option<u64> = args.iter().any(|a| a == "--evbudget-seed").then(|| {
        flag(&args, "--evbudget-seed", "")
            .parse()
            .expect("bad --evbudget-seed")
    });
    rayon::ThreadPoolBuilder::new()
        .num_threads(
            flag(&args, "--threads", "2")
                .parse()
                .expect("bad --threads"),
        )
        .build_global()
        .unwrap();
    let bench: HashMap<String, Value> = read_rows(bench_path)
        .into_iter()
        .map(|r| (r["id"].as_str().unwrap().to_string(), r))
        .collect();
    let done: HashSet<String> = read_rows(out_path)
        .iter()
        .filter_map(|r| r["id"].as_str().map(str::to_string))
        .collect();
    let todo: Vec<Value> = read_rows(pos_path)
        .into_iter()
        .take(first)
        .filter(|r| !done.contains(r["id"].as_str().unwrap_or("")))
        .collect();
    eprintln!("{} positions to do, {} done", todo.len(), done.len());
    let out = Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out_path)
            .unwrap_or_else(|e| panic!("{out_path}: {e}")),
    );
    todo.par_iter().for_each(|row| {
        let id = row["id"].as_str().unwrap();
        let Some(b) = bench.get(id) else {
            eprintln!("{id}: no bench row, skipped");
            return;
        };
        let names: Vec<String> = b["moves"]
            .as_array()
            .unwrap()
            .iter()
            .map(|m| m["move"].as_str().unwrap().to_string())
            .collect();
        let t = Instant::now();
        let mut options = options.clone();
        if let Some(s) = evbudget_seed {
            options["seed"] = json!(evbudget_walk_seed(s, row["game_seed"].as_u64().unwrap()));
        }
        let r = match review_row(row, &names, &options) {
            Ok(r) => r,
            Err(e) => {
                eprintln!("{e}");
                return;
            }
        };
        // The call returns the candidates in the list's order.
        let moves: Vec<Value> = names
            .iter()
            .zip(r["moves"].as_array().unwrap())
            .map(|(n, m)| json!({ "move": n, "ev": m["ev"] }))
            .collect();
        let line = json!({
            "id": id, "moves": moves, "source": r["source"], "hands": r["hands"],
            "s": t.elapsed().as_secs_f64(),
        });
        let mut f = out.lock().unwrap();
        writeln!(f, "{line}").unwrap();
        f.flush().unwrap();
    });
}
