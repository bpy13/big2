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
//! `--hands`, `--chains`, `--spacing` and `--burn-in N` set those options too.
//!
//! `--pieces` reviews as the background queue does (plan Task 79): one piece a walk
//! chain (`chains` in `--options`), each with its network calls, which the row adds as
//! `calls: {weigh, play}`. `--carry D` (implies `--pieces`) also carries the chains: it
//! walks the same seat's last `D` earlier decisions of the deal with a choice (cold at
//! the first of them, no play-outs) and starts each chain of the position from where
//! that chain ended, repaired for the cards played since; `carried` counts the chains
//! that started so. The seeds are the queue's (`Api::review_queue_push`).
//!
//! Appends to the output and skips ids already in it, so a stopped run carries on.

use big2_app_api::review_ev::{
    combine, list_hands, list_part, uses_list, walk_part, Hands, Part, Settings, Source,
};
use big2_app_api::shapes::action_to_json;
use big2_app_api::Api;
use big2_big2::{Action, State};
use big2_evcheck::{move_from_name, position_from_json};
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

/// The queue's seed of the review at history length `turn` (`Api::review_queue_push`:
/// the game's decision seed with the review's salt 0xE7).
fn queue_seed(game_seed: u64, turn: usize) -> u64 {
    game_seed
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_add(turn as u64)
        .wrapping_mul(0xD1B5_4A32_D192_ED03)
        .wrapping_add(0xE7)
}

/// The settings `--options` gives (the call's defaults otherwise).
fn settings_of(o: &Value) -> Settings {
    let d = Settings::default();
    let n = |k: &str, v: usize| o[k].as_u64().map_or(v, |x| x as usize);
    Settings {
        hands: n("hands", d.hands),
        chains: n("chains", d.chains),
        spacing: n("spacing", d.spacing),
        burn_in: n("burn_in", d.burn_in),
        ..d
    }
}

/// EVs, source, hands, calls weighing, calls playing out, chains carried.
type PiecesRow = (Vec<f64>, Source, usize, u64, u64, usize);

/// The review in pieces, as the queue runs it: `(EVs in the order of `moves`, source,
/// hands, calls weigh, calls play, chains carried)`. With `carry` > 0 the chains first
/// walk the seat's last `carry` earlier decisions with a choice.
fn pieces_row(
    row: &Value,
    state: &State,
    moves: &[Action],
    s: &Settings,
    carry: usize,
) -> Result<PiecesRow, String> {
    let net = big2_app_api::solver::network();
    let seat = state.current_player().ok_or("no decision")?;
    let game_seed = row["game_seed"].as_u64().ok_or("no game_seed")?;
    let played = moves[0];
    if state.legal_actions_vec().len() == 1 {
        return Ok((vec![0.0], Source::Forced, 0, 0, 0, 0));
    }
    if uses_list(state, s) {
        let (deals, weigh) = list_hands(&net, state, s);
        let p = list_part(&net, state, moves, &deals);
        let play = p.calls.play;
        let r = combine(&net, state, moves.to_vec(), played, Source::List, &[p]);
        let evs = r.moves.iter().map(|m| m.1.unwrap()).collect();
        return Ok((evs, r.source, r.hands, weigh, play, 0));
    }
    // The seat's earlier decisions with a choice that the walk reviews, newest last.
    let history = row["history"].as_array().ok_or("no history")?;
    let mut earlier: Vec<(usize, State)> = Vec::new();
    if carry > 0 {
        for l in 0..history.len() {
            let mut r = row.clone();
            r["history"] = Value::Array(history[..l].to_vec());
            let e = position_from_json(&r)?.state;
            if e.current_player() == Some(seat) && e.legal_actions_vec().len() > 1 {
                earlier.push((l, e));
            }
        }
        let skip = earlier.len().saturating_sub(carry);
        earlier.drain(..skip);
    }
    let mut kept: Vec<Option<Hands>> = vec![None; s.chains.max(1)];
    for (l, e) in &earlier {
        if uses_list(e, s) {
            kept.iter_mut().for_each(|k| *k = None);
            continue;
        }
        for (c, k) in kept.iter_mut().enumerate() {
            *k = walk_part(&net, e, &[], s, queue_seed(game_seed, *l), c, k.as_ref())
                .and_then(|p| p.end);
        }
    }
    let seed = queue_seed(game_seed, history.len());
    let parts: Vec<Part> = kept
        .iter()
        .enumerate()
        .filter_map(|(c, k)| walk_part(&net, state, moves, s, seed, c, k.as_ref()))
        .collect();
    let weigh = parts.iter().map(|p| p.calls.weigh).sum();
    let play = parts.iter().map(|p| p.calls.play).sum();
    let carried = parts.iter().filter(|p| p.carried).count();
    let r = combine(&net, state, moves.to_vec(), played, Source::Walk, &parts);
    let evs = r.moves.iter().map(|m| m.1.unwrap()).collect();
    Ok((evs, r.source, r.hands, weigh, play, carried))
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
    let mut options: Value =
        serde_json::from_str(&flag(&args, "--options", "{}")).expect("bad --options");
    // The same settings as plain flags (a job script's command line keeps no quotes).
    for key in ["hands", "chains", "spacing", "burn_in"] {
        let name = format!("--{}", key.replace('_', "-"));
        if args.contains(&name) {
            let v: u64 = flag(&args, &name, "").parse().expect("bad number");
            options[key] = json!(v);
        }
    }
    let evbudget_seed: Option<u64> = args.iter().any(|a| a == "--evbudget-seed").then(|| {
        flag(&args, "--evbudget-seed", "")
            .parse()
            .expect("bad --evbudget-seed")
    });
    let carry: usize = flag(&args, "--carry", "0").parse().expect("bad --carry");
    let pieces = carry > 0 || args.iter().any(|a| a == "--pieces");
    let settings = settings_of(&options);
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
        if pieces {
            let pos = match position_from_json(row) {
                Ok(p) => p,
                Err(e) => {
                    eprintln!("{id}: {e}");
                    return;
                }
            };
            let moves: Result<Vec<Action>, String> = names
                .iter()
                .map(|n| move_from_name(&pos.state, n))
                .collect();
            let got = moves.and_then(|m| pieces_row(row, &pos.state, &m, &settings, carry));
            let (evs, source, hands, weigh, play, carried) = match got {
                Ok(x) => x,
                Err(e) => {
                    eprintln!("{id}: {e}");
                    return;
                }
            };
            let moves: Vec<Value> = names
                .iter()
                .zip(&evs)
                .map(|(n, e)| json!({ "move": n, "ev": (e * 100.0).round() / 100.0 }))
                .collect();
            let line = json!({
                "id": id, "moves": moves, "source": source.name(), "hands": hands,
                "calls": { "weigh": weigh, "play": play }, "carried": carried,
                "s": t.elapsed().as_secs_f64(),
            });
            let mut f = out.lock().unwrap();
            writeln!(f, "{line}").unwrap();
            f.flush().unwrap();
            return;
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
