//! Task 64: puzzle big2-easy-6579700035-47 solved over every split of the hidden cards.
//!
//! `cargo run --release -p big2-search --example puzzle47_exact -- <policy.pknn> <out.csv> [liability]`
//!
//! The optional third argument plays the rest of the deal under the 包 rule (`duty` or
//! `duty_and_lead`, rules §7.3; Task 65) with the duty still forced, or under the
//! 2026-12-01 defaults (`default`: any card, 包). The history is the same either way.
//!
//! Seat 0 is to move over seat 3's 7♠ with 3♣ 4♦ 4♠ 8♦ 9♦ 9♠ Q♦; seats 1/2/3 hold 2/1/4
//! of the 7 cards seat 0 cannot see: 7!/(2!·1!·4!) = 105 splits. For each split:
//! * the history weight: log-likelihood of every earlier decision of seats 1-3 under the
//!   policy network's prior (temperature 1, forced moves count 1, a move the split makes
//!   illegal gives -inf), by [`HistoryWeights::log_lik`] (the `belief="history"` rule) and
//!   by a plain replay here (they must agree);
//! * seat 0's score after every legal move, solved exactly with every hand open
//!   ([`Endgame`], max^n, the library solver `infoset_endgame` uses per deal).
//!
//! Also prints [`infoset_endgame`]'s uniform average with its card limit raised, which
//! must equal the uniform mean of the per-split scores.
use big2_big2::card::{format_mask, parse_mask};
use big2_big2::history::HistoryWeights;
use big2_big2::pvnet::PvNet;
use big2_big2::{Action, RuleSet, State};
use big2_games::{Game, Rewind};
use big2_search::endgame::Endgame;
use big2_search::infoset_endgame::{infoset_endgame, InfosetConfig};
use big2_search::{Objective, UniformSampler};
use std::fmt::Write as _;
use std::sync::Arc;

const HANDS: [&str; 4] = [
    "3c 4d 4s 8d 9d 9s Qd 7h Tc Ah 5c 5s Kd",
    "7c 9h 3d 4h 5h Ad 2d 6c 6h 8s Qs Jh Js",
    "7d Th Ts 2c 2s 5d 9c As Qc Qh Jc Kh 6d",
    "4c 8c 8h Jd Kc Ks 6s Td Ac 2h 3h 3s 7s",
];

const HISTORY: [&str; 47] = [
    "3d 4h 5h Ad 2d",
    "pass",
    "pass",
    "pass",
    "6c 6h",
    "Th Ts",
    "Kc Ks",
    "pass",
    "pass",
    "2c 2s",
    "pass",
    "pass",
    "pass",
    "5d",
    "6s",
    "7h",
    "8s",
    "9c",
    "Td",
    "Tc",
    "Qs",
    "pass",
    "Ac",
    "Ah",
    "pass",
    "As",
    "2h",
    "pass",
    "pass",
    "pass",
    "3h 3s",
    "5c 5s",
    "Jh Js",
    "Qc Qh",
    "pass",
    "pass",
    "pass",
    "Jc",
    "pass",
    "Kd",
    "pass",
    "Kh",
    "pass",
    "pass",
    "pass",
    "6d",
    "7s",
];

fn find(s: &State, text: &str) -> Action {
    let want = if text == "pass" {
        0
    } else {
        parse_mask(text).unwrap()
    };
    s.legal_actions_vec()
        .into_iter()
        .find(|a| a.cards() == want && (text == "pass") == matches!(a, Action::Pass))
        .unwrap_or_else(|| panic!("{text} is not legal"))
}

fn name(a: Action) -> String {
    match a {
        Action::Pass => "pass".into(),
        Action::Play(c) => format_mask(c.cards),
    }
}

/// Plain replay of the history rule (the check on [`HistoryWeights::log_lik`]).
fn replay_log_lik(net: &PvNet, d: &State) -> f64 {
    let (mut s, actions) = d.rewind().expect("from a deal");
    let mut total = 0.0f64;
    for a in actions {
        let p = s.current_player().unwrap();
        if p != 0 {
            let legal = s.legal_actions_vec();
            let Some(i) = legal.iter().position(|&x| x == a) else {
                return f64::NEG_INFINITY;
            };
            if legal.len() > 1 {
                let prior = net.evaluate(&s, &legal).prior;
                total += f64::from(prior[i].max(1e-30)).ln();
            }
        }
        s.apply(a);
    }
    total
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let net = Arc::new(PvNet::from_bytes(&std::fs::read(&args[1]).unwrap()).unwrap());
    let hands = HANDS.map(|h| parse_mask(h).unwrap());
    // Task 64's rules (last-card duty forced, no 包) unless a 包 variant is given; with
    // "default", the project defaults of 2026-12-01 (no forced duty, 包 `duty`).
    let rules = match args.get(3).map(String::as_str) {
        None => RuleSet::forced_duty(),
        Some("default") => RuleSet::default(),
        Some(v) => RuleSet {
            liability: v.parse().unwrap(),
            ..RuleSet::forced_duty()
        },
    };
    let mut root = State::from_hands(rules, hands).unwrap();
    for h in HISTORY {
        let a = find(&root, h);
        root.apply(a);
    }
    assert_eq!(root.current_player(), Some(0));
    let moves = root.legal_actions_vec();
    let mut hw = HistoryWeights::new(net.clone(), 0);
    hw.sync(&root);
    let mut deals = Vec::new();
    root.for_each_deal(0, &mut |d: &State| deals.push(d.clone()));
    let mut csv = String::from("split,h1,h2,h3,real,consistent,loglik,loglik_replay");
    for &a in &moves {
        let _ = write!(
            csv,
            ",s_{},win_{}",
            name(a).replace(' ', ""),
            name(a).replace(' ', "")
        );
    }
    csv.push('\n');
    let mut eg = Endgame::<State>::new(Objective::Score);
    let t0 = std::time::Instant::now();
    for (k, d) in deals.iter().enumerate() {
        let real = (1..4).all(|q| d.hand(q) == root.hand(q));
        let _ = write!(
            csv,
            "{k},{},{},{},{},{},{:.6},{:.6}",
            format_mask(d.hand(1)),
            format_mask(d.hand(2)),
            format_mask(d.hand(3)),
            real as u8,
            d.history_consistent() as u8,
            hw.log_lik(d),
            replay_log_lik(&net, d)
        );
        for &a in &moves {
            let mut c = d.clone();
            c.apply(a);
            let o = eg.solve(&c, u64::MAX).unwrap();
            let _ = write!(csv, ",{},{}", o.scores[0], o.winner.unwrap());
        }
        csv.push('\n');
    }
    eprintln!(
        "{} splits solved in {:.1} s",
        deals.len(),
        t0.elapsed().as_secs_f64()
    );
    std::fs::write(&args[2], csv).unwrap();
    let cfg = InfosetConfig {
        threshold: 12,
        max_cards: 52,
        max_nodes: u64::MAX,
        deadline: None,
    };
    let r = infoset_endgame(&root, 0, &cfg, Objective::Score, &UniformSampler).unwrap();
    println!(
        "infoset_endgame uniform: exact={} deals={}",
        r.exact, r.deals
    );
    for m in &r.analysis.moves {
        println!("  {}: {:.4}", name(m.action), m.mean_score);
    }
}
