//! Task 55: which late-deal positions are certain, whatever the hidden cards?
//!
//! `cargo run --release -p big2-search --example certain_spots -- <policy.pknn>
//! <positions.txt> <out.jsonl> [budget_s]`
//!
//! Same positions file as `endgame_accuracy.rs` (Task 54). For each position, with `p` the
//! player to act, every split of the cards `p` cannot see that is consistent with the
//! history (every earlier move legal with those cards; the last-card duty is the only rule
//! that can exclude a split) is solved face up by exact max^n, every legal move of `p`
//! (Task 53's solver). Splits go heaviest first by the likelihood of the history under the
//! network's prior at temperature 1 (Task 54's weight). Per move it keeps the lowest and
//! highest score over the splits and the weighted mean, and whether the move is best (or
//! tied best) in every split so far.
//!
//! A position stops as soon as no move is best in every split (class C: not certain); else
//! all splits are solved, or `budget_s` seconds pass (`complete: false`, unresolved). Class
//! A: some move is best in every split; class B: also every move has one score in every
//! split (min = max), so its value needs no weighting.
//!
//! One JSON line per position to `out.jsonl`; positions already in it are skipped.
//!
//! `certain_spots lines <positions.txt> <id,id,...>` prints, for each named position and
//! each legal move, the solved line with the real hands (each play as `seat:cards`), to
//! show in words who holds what and who goes out.

use big2_big2::card::{format_mask, parse_mask};
use big2_big2::pvnet::PvNet;
use big2_big2::{Action, RuleSet, State};
use big2_games::{Game, Rewind, Transposable};
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{BuildHasherDefault, Hasher};
use std::io::Write as _;
use std::sync::Mutex;
use std::time::Instant;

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

/// Max^n with a transposition table (Task 53's solver).
struct Solver {
    table: HashMap<<State as Transposable>::Key, Val, BuildHasherDefault<Fx>>,
}

impl Solver {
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
}

/// The line the solver plays from `s` to the end (its own tie rule), as `seat:cards`.
fn line(sv: &mut Solver, s: &State) -> Vec<String> {
    let mut s = s.clone();
    let mut out = Vec::new();
    while Solver::terminal(&s).is_none() {
        let p = s.current_player().unwrap();
        let mut pick: Option<(Action, i16)> = None;
        for a in s.legal_actions_vec() {
            let mut c = s.clone();
            c.apply(a);
            if Solver::terminal(&c).is_some() {
                pick = Some((a, 0));
                break;
            }
            let v = sv.solve(&c).0[p];
            if pick.is_none_or(|b| v > b.1) {
                pick = Some((a, v));
            }
        }
        let a = pick.unwrap().0;
        out.push(format!("{p}:{}", name(a)));
        s.apply(a);
    }
    out
}

/// `lines` mode: the solved line of every legal move with the real hands.
fn lines(text: &str, ids: &str) {
    let want: HashSet<&str> = ids.split(',').collect();
    for l in text
        .lines()
        .filter(|l| want.contains(l.split('|').next().unwrap()))
    {
        let (id, root) = parse_line(l);
        let p = root.current_player().unwrap();
        let mut sv = Solver {
            table: HashMap::default(),
        };
        let mut js = format!("{{\"id\":\"{id}\",\"moves\":[");
        for (i, a) in root.legal_actions_vec().into_iter().enumerate() {
            let mut c = root.clone();
            c.apply(a);
            let score = sv.solve(&c).0[p];
            let rest = line(&mut sv, &c);
            if i > 0 {
                js.push(',');
            }
            let _ = write!(
                js,
                "{{\"action\":\"{}\",\"score\":{score},\"line\":[{}]}}",
                name(a),
                rest.iter()
                    .map(|x| format!("\"{x}\""))
                    .collect::<Vec<_>>()
                    .join(",")
            );
        }
        js.push_str("]}");
        println!("{js}");
    }
}

/// Mover's score per legal move in one deal (one table shared by the moves).
fn solve_moves(d: &State, moves: &[Action]) -> Vec<i16> {
    let p = d.current_player().unwrap();
    let mut sv = Solver {
        table: HashMap::default(),
    };
    moves
        .iter()
        .map(|&a| {
            let mut c = d.clone();
            c.apply(a);
            sv.solve(&c).0[p]
        })
        .collect()
}

/// Log-likelihood of seat `q`'s earlier decisions under the network's prior (only `q`'s
/// hand matters); `-inf` if a played move is illegal with these cards.
fn seat_log_lik(net: &PvNet, d: &State, q: usize) -> f64 {
    let (mut s, actions) = d.rewind().expect("from a deal");
    let mut total = 0.0f64;
    for a in actions {
        if s.current_player() == Some(q) {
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

/// `root` with the hidden hands of a deal: dealt again with those cards, history replayed.
fn with_hands(root: &State, hands: &[u64; 4]) -> State {
    let mut dealt = *hands;
    for t in root.history() {
        dealt[t.player as usize] |= t.action.cards();
    }
    let mut s = State::from_hands(*root.rules(), dealt).unwrap();
    for t in root.history() {
        s.apply(t.action);
    }
    s
}

fn parse_line(line: &str) -> (String, State) {
    let f: Vec<&str> = line.split('|').collect();
    let hands: [u64; 4] = std::array::from_fn(|i| parse_mask(f[1 + i]).unwrap());
    let mut s = State::from_hands(RuleSet::default(), hands).unwrap();
    if !f[5].is_empty() {
        for h in f[5].split(',') {
            let a = find(&s, h);
            s.apply(a);
        }
    }
    (f[0].to_string(), s)
}

fn run(net: &PvNet, id: &str, root: &State, budget: f64) -> String {
    let t0 = Instant::now();
    let p = root.current_player().unwrap();
    let moves = root.legal_actions_vec();
    let cards_left: u32 = (0..4).map(|q| root.hand(q).count_ones()).sum();

    // Every split consistent with the history, and its log-likelihood.
    let mut memo: [HashMap<u64, f64>; 4] = Default::default();
    let mut deals: Vec<([u64; 4], f64)> = Vec::new();
    let mut n_all = 0usize;
    root.for_each_deal(p, &mut |d: &State| {
        n_all += 1;
        let mut ll = 0.0;
        for (q, m) in memo.iter_mut().enumerate() {
            if q != p {
                ll += *m
                    .entry(d.hand(q))
                    .or_insert_with(|| seat_log_lik(net, d, q));
            }
        }
        if ll > f64::NEG_INFINITY {
            deals.push((std::array::from_fn(|q| d.hand(q)), ll));
        }
    });
    deals.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mx = deals[0].1;

    // Solve until no move is best in every split, or all are solved, or out of time.
    let k = moves.len();
    let (mut lo, mut hi) = (vec![i16::MAX; k], vec![i16::MIN; k]);
    let mut best_all = vec![true; k];
    let (mut sum, mut wsum) = (vec![0.0f64; k], 0.0f64);
    let mut solved = 0usize;
    for (hands, ll) in &deals {
        if solved > 0 && (!best_all.contains(&true) || t0.elapsed().as_secs_f64() >= budget) {
            break;
        }
        let v = solve_moves(&with_hands(root, hands), &moves);
        let top = *v.iter().max().unwrap();
        let w = (ll - mx).exp();
        for i in 0..k {
            lo[i] = lo[i].min(v[i]);
            hi[i] = hi[i].max(v[i]);
            best_all[i] &= v[i] == top;
            sum[i] += w * f64::from(v[i]);
        }
        wsum += w;
        solved += 1;
    }
    let complete = solved == deals.len();
    let certain_move = best_all.contains(&true);
    let class = if !certain_move {
        "C"
    } else if !complete {
        "open"
    } else if (0..k).all(|i| lo[i] == hi[i]) {
        "B"
    } else {
        "A"
    };

    let out = net.evaluate(root, &moves);
    let scoring = root.rules().scoring;
    let mut js = String::new();
    let _ = write!(
        js,
        "{{\"id\":\"{id}\",\"cards_left\":{cards_left},\"mover\":{p},\"splits_all\":{n_all},\
         \"splits\":{},\"solved\":{solved},\"complete\":{complete},\"class\":\"{class}\",\
         \"secs\":{:.3},\"moves\":[",
        deals.len(),
        t0.elapsed().as_secs_f64(),
    );
    for (i, &a) in moves.iter().enumerate() {
        if i > 0 {
            js.push(',');
        }
        let _ = write!(
            js,
            "{{\"action\":\"{}\",\"min\":{},\"max\":{},\"mean\":{:.4},\"best_all\":{},\
             \"prior\":{:.6},\"net\":{:.4}}}",
            name(a),
            lo[i],
            hi[i],
            sum[i] / wsum,
            best_all[i],
            out.prior[i],
            out.candidate_score(i, scoring)
        );
    }
    js.push_str("]}");
    js
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args[1] == "lines" {
        lines(&std::fs::read_to_string(&args[2]).unwrap(), &args[3]);
        return;
    }
    let net = PvNet::from_bytes(&std::fs::read(&args[1]).unwrap()).unwrap();
    let text = std::fs::read_to_string(&args[2]).unwrap();
    let out = &args[3];
    let budget: f64 = args.get(4).map_or(f64::INFINITY, |x| x.parse().unwrap());
    let done: HashSet<String> = std::fs::read_to_string(out)
        .map(|t| {
            t.lines()
                .filter_map(|l| l.split('"').nth(3).map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let todo: Vec<&str> = text
        .lines()
        .filter(|l| !l.is_empty() && !done.contains(l.split('|').next().unwrap()))
        .collect();
    let file = Mutex::new(
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(out)
            .unwrap(),
    );
    let (total, t0) = (todo.len(), Instant::now());
    let n_done = std::sync::atomic::AtomicUsize::new(0);
    eprintln!(
        "{} done before, {total} to solve on {} threads",
        done.len(),
        rayon::current_num_threads()
    );
    todo.par_iter().with_max_len(1).for_each(|line| {
        let (id, state) = parse_line(line);
        let js = run(&net, &id, &state, budget);
        let mut f = file.lock().unwrap();
        writeln!(f, "{js}").unwrap();
        f.flush().unwrap();
        let n = n_done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        eprintln!("{n}/{total} ({id}), {:.0} s", t0.elapsed().as_secs_f64());
    });
}
