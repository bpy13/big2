//! Timing of the app's calls on real decisions (plan Task 45), natively; the same
//! steps run in Node WebAssembly with `experiments/app_timing.mjs`.
//!
//! ```text
//! cargo run -p big2-app-api --release --example app_timing -- positions 300 1001 <positions.json>
//! cargo run -p big2-app-api --release --example app_timing -- run <positions.json> <out.json> <belief.pknn> [budget_ms ...]
//! ```
//!
//! `positions`: games in which the seats play `expert`, `hard`, `medium` and `easy`
//! (rotating with the game), one decision with a choice drawn from each game: the
//! position (`snapshot`) and the move played there. `run`: per position, the `expert`
//! bot's move and `grade` of the played move with no budget, then at each budget;
//! one JSON row per position.

use big2_app_api::Api;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;
use serde_json::{json, Value};
use std::time::Instant;

const LEVELS: [&str; 4] = ["expert", "hard", "medium", "easy"];

fn parse(s: &str) -> Value {
    let v: Value = serde_json::from_str(s).expect("JSON");
    assert!(v.get("error").is_none(), "error: {v}");
    v
}

fn positions(count: usize, seed: u64) -> Vec<Value> {
    let mut api = Api::new();
    let mut rng = ChaCha8Rng::seed_from_u64(seed);
    let mut out = Vec::with_capacity(count);
    let mut game = 0u64;
    while out.len() < count {
        let cfg = json!({ "seats": 4, "seed": seed * 1_000_000 + game });
        let id = parse(&api.new_game(&cfg.to_string()))["game_id"]
            .as_str()
            .unwrap()
            .to_string();
        let mut choices = Vec::new();
        loop {
            let legal = parse(&api.legal_actions(&id));
            let Some(seat) = legal["seat"].as_u64() else {
                break;
            };
            let level = LEVELS[(seat + game) as usize % 4];
            let mut a = parse(&api.bot_action(&id, level, 0));
            a.as_object_mut().unwrap().remove("budget_used_ms");
            a.as_object_mut().unwrap().remove("api");
            if legal["actions"].as_array().unwrap().len() > 1 {
                choices.push(json!({
                    "position": parse(&api.snapshot(&id)),
                    "action": a.clone(),
                    "level": level,
                }));
            }
            parse(&api.apply(&id, &a.to_string()));
        }
        api.drop_game(&id);
        if !choices.is_empty() {
            let i = rng.gen_range(0..choices.len());
            out.push(choices.swap_remove(i));
        }
        game += 1;
    }
    out
}

fn run(rows: &[Value], belief: &[u8], budgets: &[u32]) -> Vec<Value> {
    let mut api = Api::new();
    parse(&api.load_belief(belief));
    rows.iter()
        .map(|r| {
            let pos = r["position"].to_string();
            let action = r["action"].to_string();
            let id = parse(&api.restore(&pos))["game_id"]
                .as_str()
                .unwrap()
                .to_string();
            let t = Instant::now();
            parse(&api.bot_action(&id, "expert", 0));
            let expert_ms = t.elapsed().as_secs_f64() * 1e3;
            api.drop_game(&id);
            let t = Instant::now();
            let full = parse(&api.grade(&pos, &action, 0));
            let full_ms = t.elapsed().as_secs_f64() * 1e3;
            let cut: Vec<Value> = budgets
                .iter()
                .map(|&b| {
                    let t = Instant::now();
                    let g = parse(&api.grade(&pos, &action, b));
                    json!({ "budget": b, "ms": t.elapsed().as_secs_f64() * 1e3,
                            "grade": g["grade"], "quality": g["quality"], "numbers": g["numbers"] })
                })
                .collect();
            json!({ "expert_ms": expert_ms, "grade_ms": full_ms, "grade": full["grade"],
                    "trivial": full["trivial"], "quality": full["quality"],
                    "loss": full["loss"], "loss_se": full["loss_se"], "numbers": full["numbers"],
                    "budgets": cut })
        })
        .collect()
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.first().map(String::as_str) {
        Some("positions") => {
            let rows = positions(args[1].parse().unwrap(), args[2].parse().unwrap());
            std::fs::write(&args[3], serde_json::to_string(&rows).unwrap()).unwrap();
        }
        Some("run") => {
            let rows: Vec<Value> =
                serde_json::from_str(&std::fs::read_to_string(&args[1]).unwrap()).unwrap();
            let belief = std::fs::read(&args[3]).unwrap();
            let budgets: Vec<u32> = args[4..].iter().map(|b| b.parse().unwrap()).collect();
            let out = run(&rows, &belief, &budgets);
            std::fs::write(&args[2], serde_json::to_string(&out).unwrap()).unwrap();
        }
        _ => eprintln!(
            "usage: positions <n> <seed> <out> | run <positions> <out> <belief> [budgets]"
        ),
    }
}
