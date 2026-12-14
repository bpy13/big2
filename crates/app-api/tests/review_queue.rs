//! The review queue for worker threads (plan Task 79): the deal's decisions cut into
//! pieces, oldest first, walk chains carried from the seat's earlier decision.

use big2_app_api::api::state_from_position;
use big2_app_api::review_ev::{
    repair, review_ev, run_job, JobResult, Piece, ReviewQueue, Settings, Source,
};
use big2_app_api::Api;
use big2_big2::range::Walk;
use big2_big2::{Action, State, NUM_PLAYERS};
use big2_games::{Game, PortableRng};
use rand::SeedableRng;
use serde_json::{json, Value};

fn parse(s: &str) -> Value {
    let v: Value = serde_json::from_str(s).unwrap_or_else(|e| panic!("bad JSON {e}: {s}"));
    assert!(v.get("error").is_none(), "unexpected error: {v}");
    v
}

/// Small settings so a debug build runs the tests quickly: 6 hands, 3 chains.
fn small() -> Settings {
    Settings {
        hands: 6,
        chains: 3,
        spacing: 2,
        ..Settings::default()
    }
}

/// Seat 0's first `n` decisions with a choice in one deal (every seat playing its
/// first legal move): each position as JSON, with the move played there.
fn seat0_decisions(n: usize) -> Vec<(String, Value)> {
    let mut api = Api::new();
    let id = parse(&api.new_game(&json!({ "seats": 4, "seed": 5 }).to_string()))["game_id"]
        .as_str()
        .unwrap()
        .to_string();
    let mut out = Vec::new();
    while out.len() < n {
        let legal = parse(&api.legal_actions(&id))["actions"].clone();
        let legal = legal.as_array().unwrap().clone();
        assert!(!legal.is_empty(), "the deal ended first");
        let position = api.snapshot(&id);
        let state = state_from_position(&position).unwrap();
        // The last legal move plays cards when it can, so the deal moves on.
        let a = legal.last().unwrap().clone();
        if state.current_player() == Some(0) && legal.len() > 1 {
            out.push((position, a.clone()));
        }
        parse(&api.apply(&id, &a.to_string()));
    }
    out
}

fn state_and_move(d: &(String, Value)) -> (State, Action) {
    let state = state_from_position(&d.0).unwrap();
    let a: big2_app_api::shapes::ActionJson = serde_json::from_value(d.1.clone()).unwrap();
    let played = big2_app_api::shapes::action_from_json(&state, &a).unwrap();
    (state, played)
}

/// Runs every job of `q` one at a time, as one worker would.
fn pump(q: &mut ReviewQueue) {
    let net = big2_app_api::solver::network();
    while let Some(job) = q.next_job() {
        let it = &q.items[job.item];
        let r = run_job(&net, &it.state, &it.moves, &q.settings, it.seed, &job.what);
        q.done(&net, &job, r);
    }
}

#[test]
fn without_carrying_the_queue_answers_as_the_single_call() {
    let net = big2_app_api::solver::network();
    let (state, played) = state_and_move(&seat0_decisions(1)[0]);
    let mut q = ReviewQueue::new(small(), false);
    let i = q.push(&net, state.clone(), played, None, 7);
    pump(&mut q);
    let got = q.items[i].review.clone().expect("reviewed");
    let want = review_ev(&net, &state, played, None, &small(), 7, &mut |_| false);
    assert_eq!(got.source, Source::Walk);
    assert_eq!(got.source, want.source);
    assert_eq!(got.hands, 6);
    assert_eq!(got.best, want.best);
    for ((a, x), (b, y)) in got.moves.iter().zip(&want.moves) {
        assert_eq!(a, b);
        assert!(
            (x.unwrap() - y.unwrap()).abs() < 1e-9,
            "{x:?} against {y:?}"
        );
    }
}

#[test]
fn the_queue_hands_out_the_oldest_decision_first_and_carried_chains_wait() {
    let net = big2_app_api::solver::network();
    let ds = seat0_decisions(2);
    let mut q = ReviewQueue::new(small(), true);
    for d in &ds {
        let (s, p) = state_and_move(d);
        q.push(&net, s, p, None, 11);
    }
    assert_eq!(q.left(), 2);
    // Decision 0's three chains first, cold.
    let first: Vec<_> = (0..3).map(|_| q.next_job().unwrap()).collect();
    for (c, j) in first.iter().enumerate() {
        assert_eq!((j.item, j.piece), (0, c));
        assert_eq!(
            j.what,
            Piece::Chain {
                chain: c,
                kept: None
            }
        );
    }
    // Decision 1's chains wait for decision 0's.
    assert_eq!(q.next_job(), None);
    let run = |q: &ReviewQueue, j: &big2_app_api::review_ev::Job| {
        let it = &q.items[j.item];
        run_job(&net, &it.state, &it.moves, &q.settings, it.seed, &j.what)
    };
    let r1 = run(&q, &first[1]);
    let end1 = match &r1 {
        JobResult::Part(p) => p.end.unwrap(),
        other => panic!("{other:?}"),
    };
    assert!(!q.done(&net, &first[1], r1));
    // Chain 1 of decision 1 may start now, from where chain 1 ended.
    let j = q.next_job().unwrap();
    assert_eq!((j.item, j.piece), (1, 1));
    assert_eq!(
        j.what,
        Piece::Chain {
            chain: 1,
            kept: Some(end1)
        }
    );
    assert_eq!(q.next_job(), None);
    // Decision 0 finishes first, then decision 1.
    for job in [&first[0], &first[2]] {
        let r = run(&q, job);
        q.done(&net, job, r);
    }
    assert!(q.items[0].review.is_some());
    assert!(q.items[1].review.is_none());
    assert_eq!(q.left(), 1);
    let r = run(&q, &j);
    q.done(&net, &j, r);
    pump(&mut q);
    assert_eq!(q.left(), 0);
    let r = q.items[1].review.as_ref().unwrap();
    assert_eq!((r.source, r.hands), (Source::Walk, 6));
    // Every chain of decision 1 started from a carried hand.
    assert_eq!(q.items[1].parts().filter(|p| p.carried).count(), 3);
}

#[test]
fn carried_chains_hold_only_hands_the_history_allows() {
    let net = big2_app_api::solver::network();
    let ds = seat0_decisions(3);
    let mut q = ReviewQueue::new(small(), true);
    for d in &ds {
        let (s, p) = state_and_move(d);
        q.push(&net, s, p, None, 3);
    }
    pump(&mut q);
    let mut rng = PortableRng::seed_from_u64(1);
    for i in 1..ds.len() {
        let later = &q.items[i].state;
        let mut walk = Walk::new(net.clone(), later, 0).unwrap();
        for (p, kept) in q.items[i].parts().zip(q.items[i - 1].parts()) {
            assert!(p.carried);
            // Where the carried chain ended is a layout the history allows.
            assert!(walk.log_weight(&p.end.unwrap()) > f64::NEG_INFINITY);
            // The repair keeps every card a seat still may hold, drops the played ones,
            // and fills each hand to its size from the cards left over.
            let k = kept.end.unwrap();
            let h = repair(&k, later, 0, &mut rng);
            let unknown: u64 = (1..NUM_PLAYERS).fold(0, |m, s| m | later.hand(s));
            assert_eq!(h[0], later.hand(0));
            let mut seen = h[0];
            for s in 1..NUM_PLAYERS {
                assert_eq!(h[s].count_ones(), later.hand(s).count_ones());
                assert_eq!(h[s] & seen, 0);
                assert_eq!(h[s] & !unknown, 0, "a played card stayed");
                if (k[s] & unknown).count_ones() <= later.hand(s).count_ones() {
                    assert_eq!(h[s] & k[s] & unknown, k[s] & unknown, "a kept card moved");
                }
                seen |= h[s];
            }
            assert_eq!(seen & unknown, unknown);
        }
    }
}

#[test]
fn the_json_queue_reviews_a_deal_through_workers() {
    let ds = seat0_decisions(3);
    let mut coordinator = Api::new();
    let worker = Api::new();
    let started = parse(
        &coordinator
            .review_queue_start(&json!({ "hands": 6, "chains": 3, "spacing": 2 }).to_string()),
    );
    assert_eq!(started["carry"], true);
    for (k, (pos, a)) in ds.iter().enumerate() {
        let r = parse(&coordinator.review_queue_push(pos, &a.to_string()));
        assert_eq!(r["item"], k);
        assert_eq!(r["source"], "walk");
    }
    let mut jobs = 0;
    loop {
        let n = parse(&coordinator.review_queue_next());
        if n["job"].is_null() {
            break;
        }
        let r = parse(&worker.review_job(&n["job"].to_string()));
        parse(&coordinator.review_queue_done(&r.to_string()));
        jobs += 1;
    }
    assert_eq!(jobs, 9);
    let s = parse(&coordinator.review_queue_status());
    assert_eq!(s["left"], 0);
    let items = s["items"].as_array().unwrap();
    assert_eq!(items.len(), 3);
    for (k, it) in items.iter().enumerate() {
        assert_eq!(it["review"]["source"], "walk");
        assert_eq!(it["review"]["hands"], 6);
        assert!(it["calls"]["weigh"].as_u64().unwrap() > 0);
        assert!(it["calls"]["play"].as_u64().unwrap() > 0);
        assert_eq!(it["carried"], if k == 0 { 0 } else { 3 });
    }
    // No queue: a clear error.
    let v: Value = serde_json::from_str(&Api::new().review_queue_next()).unwrap();
    assert_eq!(v["error"]["code"], "error.bad_options");
}
