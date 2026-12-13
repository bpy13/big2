//! The review's EV call (`Api::review_ev`, plan Task 78).

use big2_app_api::api::state_from_position;
use big2_app_api::review_ev::{percent, review_ev, Settings, Source};
use big2_app_api::shapes::action_to_json;
use big2_app_api::Api;
use big2_big2::Scoring;
use big2_games::Game;
use serde_json::{json, Value};

fn parse(s: &str) -> Value {
    let v: Value = serde_json::from_str(s).unwrap_or_else(|e| panic!("bad JSON {e}: {s}"));
    assert!(v.get("error").is_none(), "unexpected error: {v}");
    v
}

/// A move in the benchmark's text (`pass`, `9h 9s`) as an `Action` JSON.
fn action(text: &str) -> Value {
    if text == "pass" {
        json!({ "type": "action.pass" })
    } else {
        json!({ "type": "action.play", "cards": text.split(' ').collect::<Vec<_>>() })
    }
}

/// On 10 recorded positions of `runs/range_ev_fix` the call plays out the hands
/// `evbudget` played for the same seed (the walk's first hand of each of its four
/// chains, 8 steps from a cold start; the listing's 4 heaviest deals) and returns the
/// EVs `evbudget` recorded (`experiments/review_ev_fixture.py` wrote them). One test a
/// position, so a debug build runs them side by side.
fn same_as_evbudget(i: usize) {
    let line = include_str!("data/review_ev_evbudget.jsonl")
        .lines()
        .nth(i)
        .unwrap();
    let r: Value = serde_json::from_str(line).unwrap();
    let moves: Vec<Value> = r["moves"]
        .as_array()
        .unwrap()
        .iter()
        .map(|m| action(m.as_str().unwrap()))
        .collect();
    let options = json!({ "candidates": moves, "hands": 4, "spacing": 8, "seed": r["seed"] });
    let got = parse(&Api::new().review_ev(
        &r["position"].to_string(),
        &moves[0].to_string(),
        &options.to_string(),
        0,
    ));
    // Positions 0, 2, 6, 7 and 9 are walked, the others listed.
    let want_source = if [0, 2, 6, 7, 9].contains(&i) {
        "walk"
    } else {
        "list"
    };
    assert_eq!(r["source"], want_source);
    assert_eq!(got["source"], r["source"], "{}", r["id"]);
    assert_eq!(got["hands"], 4, "{}", r["id"]);
    for (k, want) in r["ev"].as_array().unwrap().iter().enumerate() {
        let (g, w) = (
            got["moves"][k]["ev"].as_f64().unwrap(),
            want.as_f64().unwrap(),
        );
        // The call rounds to 0.01 points.
        assert!(
            (g - w).abs() <= 0.0051,
            "{} move {k}: {g} against {w}",
            r["id"]
        );
    }
}

#[test]
fn same_as_evbudget_0() {
    same_as_evbudget(0);
}
#[test]
fn same_as_evbudget_1() {
    same_as_evbudget(1);
}
#[test]
fn same_as_evbudget_2() {
    same_as_evbudget(2);
}
#[test]
fn same_as_evbudget_3() {
    same_as_evbudget(3);
}
#[test]
fn same_as_evbudget_4() {
    same_as_evbudget(4);
}
#[test]
fn same_as_evbudget_5() {
    same_as_evbudget(5);
}
#[test]
fn same_as_evbudget_6() {
    same_as_evbudget(6);
}
#[test]
fn same_as_evbudget_7() {
    same_as_evbudget(7);
}
#[test]
fn same_as_evbudget_8() {
    same_as_evbudget(8);
}
#[test]
fn same_as_evbudget_9() {
    same_as_evbudget(9);
}

/// The first position of a fresh deal where the player to act has one legal move.
fn forced_position() -> String {
    let mut api = Api::new();
    for seed in 1..50u64 {
        let id = parse(&api.new_game(&json!({ "seats": 4, "seed": seed }).to_string()))["game_id"]
            .as_str()
            .unwrap()
            .to_string();
        loop {
            let legal = parse(&api.legal_actions(&id))["actions"].clone();
            let legal = legal.as_array().unwrap();
            if legal.is_empty() {
                break;
            }
            if legal.len() == 1 {
                return api.snapshot(&id);
            }
            // The first legal move: plays on quickly to a position that must pass.
            parse(&api.apply(&id, &legal[0].to_string()));
        }
    }
    panic!("no forced position in 50 deals");
}

#[test]
fn a_one_move_position_is_forced() {
    let position = forced_position();
    let state = state_from_position(&position).unwrap();
    let only = state.legal_actions_vec()[0];
    let r =
        parse(&Api::new().review_ev(&position, &json!(action_to_json(only)).to_string(), "", 0));
    assert_eq!(r["trivial"], "forced");
    assert_eq!(r["source"], "forced");
    assert_eq!(r["grade"], "best");
    assert_eq!(r["percent"], 100.0);
    assert_eq!(r["hands"], 0);
}

/// Stopped before 64 hands, the answer is the bot's liking: `ln(prior)` of each
/// candidate, the bot's three first choices plus the human's move, no hands.
#[test]
fn an_early_stop_under_64_hands_answers_from_the_liking() {
    let line = include_str!("data/review_ev_evbudget.jsonl")
        .lines()
        .next()
        .unwrap();
    let r: Value = serde_json::from_str(line).unwrap();
    let state = state_from_position(&r["position"].to_string()).unwrap();
    let legal = state.legal_actions_vec();
    let net = big2_app_api::solver::network();
    let prior = net.evaluate(&state, &legal).prior;
    // The human plays the move the bot likes least.
    let worst = (0..legal.len())
        .min_by(|&a, &b| prior[a].total_cmp(&prior[b]))
        .unwrap();
    let mut asked = 0;
    let out = review_ev(
        &net,
        &state,
        legal[worst],
        None,
        &Settings::default(),
        1,
        &mut |k| {
            asked = k;
            k >= 10
        },
    );
    assert_eq!(asked, 10, "stopped at the tenth hand");
    assert_eq!(out.source, Source::Network);
    assert_eq!(out.hands, 0);
    assert_eq!(out.moves.len(), 4.min(legal.len()));
    assert_eq!(out.moves.last().unwrap().0, legal[worst]);
    for (m, ev) in &out.moves {
        let i = legal.iter().position(|l| l == m).unwrap();
        let want = f64::from(prior[i]).max(1e-6).ln();
        assert!((ev.unwrap() - want).abs() < 1e-9);
    }
    // The bot's first choice (listed first) is the best-EV move.
    assert_eq!(out.best, 0);
    assert!(out.gap > 0.0);
}

#[test]
fn the_percentage_is_the_ratio_to_the_best_move() {
    let t = Scoring::Tiered;
    assert!((percent(0.0, t) - 100.0).abs() < 1e-12);
    // Today's grade lines 0.69 / 2.75 / 6.86 points are 84 / 50 / 18 %.
    assert!((percent(0.69, t) - 84.0).abs() < 0.1);
    assert!((percent(2.75, t) - 50.0).abs() < 0.1);
    assert!((percent(6.86, t) - 17.8).abs() < 0.1);
    // Under win/loss scoring a point is worth three tiered points.
    assert!((percent(2.75 / 3.0, Scoring::WinLoss) - 50.0).abs() < 0.1);
}

#[test]
fn bad_options_are_refused() {
    let line = include_str!("data/review_ev_evbudget.jsonl")
        .lines()
        .next()
        .unwrap();
    let r: Value = serde_json::from_str(line).unwrap();
    let pos = r["position"].to_string();
    let played = action(r["moves"][0].as_str().unwrap()).to_string();
    let api = Api::new();
    for (options, code) in [
        (r#"{"hands": 0}"#, "error.bad_options"),
        (r#"{"handz": 4}"#, "error.bad_json"),
    ] {
        let v: Value = serde_json::from_str(&api.review_ev(&pos, &played, options, 0)).unwrap();
        assert_eq!(v["error"]["code"], code, "{options}");
    }
}
