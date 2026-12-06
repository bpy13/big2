//! The bots pick the same moves on a phone (32-bit WebAssembly) as on the server (64-bit),
//! so the server can replay a rated deal (plan Task 72). Plays fixed seeds at every level
//! natively and in the WebAssembly build (built here with `wasm-pack`, run in Node by
//! `bot_trace.mjs`) and compares every move.
//!
//! Needs `wasm-pack`, the `wasm32-unknown-unknown` target and `node`; without them the test
//! says so and passes. On this PC rustup's toolchain must come first on `PATH` (the `big2`
//! conda env's `rustc` has no wasm32 standard library; README "Build and test").
//! `CROSS_PLATFORM_DEALS` sets the deals per level (default 4).

use big2_app_api::{Api, BOT_LEVELS};
use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::process::Command;

const FIRST_SEED: u64 = 1;

fn parse(s: &str) -> Value {
    serde_json::from_str(s).unwrap_or_else(|e| panic!("bad JSON {e}: {s}"))
}

/// Every bot move of each deal, as `bot_trace.mjs` plays them.
fn native_deals(level: &str, count: u64) -> Vec<Vec<Value>> {
    let mut api = Api::new();
    (FIRST_SEED..FIRST_SEED + count)
        .map(|seed| {
            let config = json!({
                "seats": 4, "seed": seed, "human_seats": [], "variants": { "scoring": "tiered" }
            });
            let id = parse(&api.new_game(&config.to_string()))["game_id"]
                .as_str()
                .unwrap()
                .to_string();
            let mut moves = Vec::new();
            while !parse(&api.legal_actions(&id))["seat"].is_null() {
                let mut action = parse(&api.bot_action(&id, level, 0));
                let m = action.as_object_mut().unwrap();
                m.remove("budget_used_ms");
                m.remove("api");
                api.apply(&id, &action.to_string());
                moves.push(action);
            }
            api.drop_game(&id);
            moves
        })
        .collect()
}

fn found(tool: &str) -> bool {
    Command::new(tool).arg("--version").output().is_ok()
}

/// Builds this crate for Node into its own target directory (a nested build in the test's
/// own target directory would wait on `cargo test`'s lock) and returns the package folder.
fn build_wasm(crate_dir: &Path) -> PathBuf {
    let target = crate_dir.join("../../target/wasm-cross");
    let pkg = target.join("pkg");
    let status = Command::new("wasm-pack")
        .args([
            "build",
            "--target",
            "nodejs",
            "--release",
            "--no-typescript",
            "--out-dir",
        ])
        .arg(&pkg)
        .arg(crate_dir)
        .env("CARGO_TARGET_DIR", &target)
        .status()
        .expect("wasm-pack runs");
    assert!(status.success(), "wasm-pack build failed");
    pkg
}

#[test]
fn bots_play_the_same_moves_natively_and_in_webassembly() {
    if !found("wasm-pack") || !found("node") {
        eprintln!("SKIPPED: needs wasm-pack and node on PATH");
        return;
    }
    let count: u64 = std::env::var("CROSS_PLATFORM_DEALS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let crate_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let pkg = build_wasm(crate_dir);
    let mut differ = Vec::new();
    for level in BOT_LEVELS {
        let out = Command::new("node")
            .arg(crate_dir.join("tests/bot_trace.mjs"))
            .arg(&pkg)
            .args([level.to_string(), FIRST_SEED.to_string(), count.to_string()])
            .output()
            .expect("node runs");
        assert!(
            out.status.success(),
            "bot_trace.mjs failed: {}",
            String::from_utf8_lossy(&out.stderr)
        );
        let wasm: Vec<Vec<Value>> = serde_json::from_slice(&out.stdout).expect("trace JSON");
        let native = native_deals(level, count);
        for (i, (n, w)) in native.iter().zip(&wasm).enumerate() {
            if n != w {
                let first = n.iter().zip(w).position(|(a, b)| a != b);
                differ.push(format!(
                    "{level}, seed {}: first different move #{}",
                    FIRST_SEED + i as u64,
                    first.unwrap_or(n.len().min(w.len()))
                ));
            }
        }
        eprintln!("{level}: {count} deals compared");
    }
    assert!(differ.is_empty(), "native and wasm differ: {differ:?}");
}
