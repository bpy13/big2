//! Task 53: exact check of review puzzle B3-02 (deal 5574300040, seat 0, turn 41, to beat 10♠).
//!
//! `cargo run --release -p big2-search --example b3_02_exact -- <mode> ...` with mode
//! * `line [deal]`: part 1 below (or the same for deal number `deal` of the listing);
//! * `weights <belief.pknn> <policy.pknn> <weights.csv>`: every deal and its weights;
//! * `solve <weights.csv> <out.csv> [limit]`: solves the deals heaviest history weight
//!   first, appending to `out.csv` and skipping deals already in it (resumable);
//! * `check <n>`: the fast solver against the library's `Endgame` on `n` deals.
//!
//! 1. With every hand as dealt, solves the rest of the deal exactly (max^n, each player
//!    maximises their own settlement score; ties go to the first best move in the engine's
//!    legal-move order) after each of seat 0's moves and prints the principal line.
//! 2. Lists every split of the 11 cards seat 0 cannot see among the other three seats
//!    (sizes 6, 3, 2: 4,620 deals), solves each move exactly in each deal and writes one CSV
//!    row per deal: seat 0's score per move and who goes out. Weights: rules mask (last-card
//!    duty), belief network exact Bayes as in `analyze(belief="net")`, and the
//!    log-likelihood of the history under the net-t1 policy that played the deal.
//!
//! The solver here is [`big2_search::endgame::Endgame`]'s max^n with the same tie rule,
//! made lighter for 20-card positions: compact table entries, a fast hash, and a move
//! that goes out is taken at once (it is the mover's best: penalties only fall, so no
//! later finish can pay them more, and an equal payoff means the same outcome). `check`
//! confirms the two agree.

use big2_big2::belief_net::BeliefNet;
use big2_big2::card::{format_mask, parse_mask};
use big2_big2::pvnet::PvNet;
use big2_big2::{Action, RuleSet, State};
use big2_games::{Game, Rewind, Transposable};
use big2_search::endgame::Endgame;
use big2_search::Objective;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Write as _;
use std::sync::Mutex;

const HANDS: [&str; 4] = [
    "3c 4d 4c 5c 6d 7d 9s Tc Jc Qh Ks Ah 2d",
    "3h 3s 4h 5s 6c 8d Td Th Js Qd Kh 2c 2h",
    "6h 6s 7c 7h 7s 8c 8h 8s Jd Jh Qc Kc 2s",
    "3d 4s 5d 5h 9d 9c 9h Ts Qs Kd Ad Ac As",
];

const HISTORY: [&str; 41] = [
    "3d",
    "4d",
    "8d",
    "Qc",
    "Kd",
    "Ks",
    "2c",
    "pass",
    "pass",
    "pass",
    "3s",
    "Kc",
    "pass",
    "Ah",
    "pass",
    "2s",
    "pass",
    "pass",
    "pass",
    "6h 6s 7c 7h 7s",
    "5d 5h 9d 9c 9h",
    "pass",
    "pass",
    "pass",
    "Qs",
    "pass",
    "Kh",
    "pass",
    "pass",
    "2d",
    "2h",
    "pass",
    "pass",
    "pass",
    "Td Th",
    "Jd Jh",
    "Ad Ac",
    "pass",
    "pass",
    "pass",
    "Ts",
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

/// FxHash (rustc's): one multiply per word.
#[derive(Default)]
struct Fx(u64);

impl Hasher for Fx {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_u64(u64::from(b));
        }
    }
    fn write_u8(&mut self, i: u8) {
        self.write_u64(u64::from(i));
    }
    fn write_usize(&mut self, i: usize) {
        self.write_u64(i as u64);
    }
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

/// Seat scores and the winner of a solved position.
type Val = ([i16; 4], u8);

/// Max^n with a transposition table (see the module docs).
struct Solver {
    table: HashMap<<State as Transposable>::Key, Val, BuildHasherDefault<Fx>>,
}

impl Solver {
    fn new() -> Self {
        Solver {
            table: HashMap::default(),
        }
    }

    fn terminal(s: &State) -> Option<Val> {
        s.outcome().map(|o| {
            (
                std::array::from_fn(|i| o.scores[i] as i16),
                o.winner.unwrap() as u8,
            )
        })
    }

    fn solve(&mut self, s: &State) -> Val {
        if let Some(v) = Self::terminal(s) {
            return v;
        }
        let key = s.position_key();
        if let Some(v) = self.table.get(&key) {
            return *v;
        }
        let p = s.current_player().unwrap();
        let mut best: Option<Val> = None;
        for a in s.legal_actions_vec() {
            let mut c = s.clone();
            c.apply(a);
            if let Some(v) = Self::terminal(&c) {
                if v.1 as usize == p {
                    best = Some(v);
                    break;
                }
            }
            let v = self.solve(&c);
            if best.is_none_or(|b| v.0[p] > b.0[p]) {
                best = Some(v);
            }
        }
        let v = best.unwrap();
        self.table.insert(key, v);
        v
    }

    /// The max^n line from `s` to the end (first best move on ties, as `solve`).
    fn line(&mut self, s: &State) -> String {
        let mut s = s.clone();
        let mut out = String::new();
        while let Some(p) = s.current_player() {
            let mut best: Option<(i16, Action)> = None;
            for a in s.legal_actions_vec() {
                let mut c = s.clone();
                c.apply(a);
                let u = self.solve(&c).0[p];
                if best.is_none_or(|(bu, _)| u > bu) {
                    best = Some((u, a));
                }
            }
            let a = best.unwrap().1;
            s.apply(a);
            let hands: Vec<String> = (0..4).map(|q| format_mask(s.hand(q))).collect();
            let _ = writeln!(
                out,
                "    seat {p}: {:<16} hands after: {}",
                name(a),
                hands.join(" | ")
            );
        }
        out
    }
}

/// Log-likelihood of the history under the net-t1 policy (the network's prior over the
/// legal moves at temperature 1) for the decisions of seats 1-3, with `d`'s hidden cards.
/// Forced moves (one legal move) count 1; seat 0's own moves are the same in every deal.
fn history_log_lik(net: &PvNet, d: &State) -> f64 {
    let (mut s, actions) = d.rewind().expect("from a deal");
    let mut total = 0.0f64;
    for a in actions {
        let p = s.current_player().unwrap();
        if p != 0 {
            let legal = s.legal_actions_vec();
            if legal.len() > 1 {
                let i = legal
                    .iter()
                    .position(|&x| x == a)
                    .expect("played move is legal");
                let prior = net.evaluate(&s, &legal).prior;
                total += f64::from(prior[i].max(1e-30)).ln();
            }
        }
        s.apply(a);
    }
    total
}

fn root() -> State {
    let hands = HANDS.map(|h| parse_mask(h).unwrap());
    let mut root = State::from_hands(RuleSet::default(), hands).unwrap();
    for h in HISTORY {
        let a = find(&root, h);
        root.apply(a);
    }
    assert_eq!(root.current_player(), Some(0));
    root
}

fn all_deals(root: &State) -> Vec<State> {
    let mut deals = Vec::new();
    root.for_each_deal(0, &mut |d: &State| deals.push(d.clone()));
    deals
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let root = root();
    let moves = root.legal_actions_vec();
    match args[1].as_str() {
        "line" => {
            // `line [deal]`: the real deal, or deal number `deal` of the listing.
            let root = match args.get(2) {
                Some(k) => all_deals(&root)[k.parse::<usize>().unwrap()].clone(),
                None => root,
            };
            println!("rules {:?}", root.rules());
            for p in 0..4 {
                println!("  seat {p}: {}", format_mask(root.hand(p)));
            }
            println!(
                "legal: {:?}",
                moves.iter().map(|&a| name(a)).collect::<Vec<_>>()
            );
            let mut sv = Solver::new();
            for &a in &moves {
                let t0 = std::time::Instant::now();
                let mut c = root.clone();
                c.apply(a);
                let v = sv.solve(&c);
                println!(
                    "{}: scores {:?}, winner seat {} ({:.1} s)\n{}",
                    name(a),
                    v.0,
                    v.1,
                    t0.elapsed().as_secs_f64(),
                    sv.line(&c)
                );
            }
        }
        "weights" => {
            let belief = BeliefNet::from_bytes(&std::fs::read(&args[2]).unwrap()).unwrap();
            let net = PvNet::from_bytes(&std::fs::read(&args[3]).unwrap()).unwrap();
            let lp = belief.card_log_probs(&root);
            let offset = BeliefNet::deal_log_weight(&lp, 0, &root);
            let rows: Vec<String> = all_deals(&root)
                .par_iter()
                .enumerate()
                .map(|(k, d)| {
                    let w = (BeliefNet::deal_log_weight(&lp, 0, d) - offset).exp();
                    format!(
                        "{k},{},{},{},{},{w:.6e},{:.6}",
                        format_mask(d.hand(1)),
                        format_mask(d.hand(2)),
                        format_mask(d.hand(3)),
                        d.history_consistent() as u8,
                        history_log_lik(&net, d)
                    )
                })
                .collect();
            let mut csv = String::from("deal,h1,h2,h3,consistent,w_net,loglik_t1\n");
            for r in rows {
                csv.push_str(&r);
                csv.push('\n');
            }
            std::fs::write(&args[4], csv).unwrap();
        }
        "solve" => {
            let deals = all_deals(&root);
            let mut order: Vec<(usize, f64)> = std::fs::read_to_string(&args[2])
                .unwrap()
                .lines()
                .skip(1)
                .map(|l| {
                    let f: Vec<&str> = l.split(',').collect();
                    (f[0].parse().unwrap(), f[6].parse().unwrap())
                })
                .collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1));
            let out = &args[3];
            let done: HashSet<usize> = std::fs::read_to_string(out)
                .map(|t| {
                    t.lines()
                        .skip(1)
                        .map(|l| l.split(',').next().unwrap().parse().unwrap())
                        .collect()
                })
                .unwrap_or_default();
            if done.is_empty() {
                let mut h = String::from("deal");
                for &a in &moves {
                    let n = name(a).replace(' ', "");
                    let _ = write!(h, ",s_{n},win_{n}");
                }
                std::fs::write(out, h + "\n").unwrap();
            }
            let limit: usize = args.get(4).map_or(usize::MAX, |x| x.parse().unwrap());
            let todo: Vec<usize> = order
                .iter()
                .map(|o| o.0)
                .filter(|k| !done.contains(k))
                .take(limit)
                .collect();
            let file = Mutex::new(std::fs::OpenOptions::new().append(true).open(out).unwrap());
            let (total, t0) = (todo.len(), std::time::Instant::now());
            let n_done = std::sync::atomic::AtomicUsize::new(0);
            eprintln!(
                "{} done before, {total} to solve on {} threads",
                done.len(),
                rayon::current_num_threads()
            );
            todo.par_iter().for_each(|&k| {
                let mut sv = Solver::new();
                let mut row = format!("{k}");
                for &a in &moves {
                    let mut c = deals[k].clone();
                    c.apply(a);
                    let v = sv.solve(&c);
                    let _ = write!(row, ",{},{}", v.0[0], v.1);
                }
                let mut f = file.lock().unwrap();
                writeln!(f, "{row}").unwrap();
                f.flush().unwrap();
                let n = n_done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
                let el = t0.elapsed().as_secs_f64();
                eprintln!(
                    "{n}/{total} deals, {el:.0} s, about {:.1} h left",
                    el / n as f64 * (total - n) as f64 / 3600.0
                );
            });
        }
        "check" => {
            let n: usize = args[2].parse().unwrap();
            let deals = all_deals(&root);
            let step = deals.len() / n;
            for i in 0..n {
                let d = &deals[i * step];
                let (mut sv, mut eg) = (Solver::new(), Endgame::<State>::new(Objective::Score));
                for &a in &moves {
                    let mut c = d.clone();
                    c.apply(a);
                    let t0 = std::time::Instant::now();
                    let v = sv.solve(&c);
                    let t1 = t0.elapsed().as_secs_f64();
                    let o = eg.solve(&c, u64::MAX).unwrap();
                    let t2 = t0.elapsed().as_secs_f64() - t1;
                    let same = (0..4).all(|j| f64::from(v.0[j]) == o.scores[j])
                        && Some(v.1 as usize) == o.winner;
                    println!(
                        "deal {} {}: fast {:?} {} ({t1:.1} s), library {:?} {:?} ({t2:.1} s) same={same}",
                        i * step,
                        name(a),
                        v.0,
                        v.1,
                        o.scores,
                        o.winner
                    );
                    assert!(same);
                }
            }
        }
        m => panic!("unknown mode {m}"),
    }
}
