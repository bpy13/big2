//! Task 54: late-deal positions solved exactly, to measure how right the network and
//! PUCT-2000 are there.
//!
//! `cargo run --release -p big2-search --example endgame_accuracy -- <policy.pknn>
//! <positions.txt> <out.jsonl> [coverage] [max_deals] [budget_s] [tail_n] [tail_budget_s]`
//!
//! `positions.txt` (from `experiments/endgame_accuracy.py prep`) holds one position per
//! line: `id|h0|h1|h2|h3|history`, the four hands as dealt and the moves played so far,
//! comma separated (`pass` or cards like `Td Th`). For each position, with `p` the player
//! to act:
//!
//! 1. Every deal of the cards `p` cannot see (`for_each_deal`) gets the likelihood of the
//!    history under the network's prior at temperature 1 (the policy that played every
//!    seat): the product, over every earlier decision of the other seats with more than one
//!    legal move, of the prior of the move played. A seat's factor depends only on that
//!    seat's hand, so it is computed once per (seat, hand) and the deal's log-likelihood
//!    is the sum of the three. A move that would have been illegal with the deal's cards
//!    (the last-card duty) gives weight 0.
//! 2. Deals are solved heaviest first, every legal move of `p` in each, by exact max^n
//!    (each player maximises their own settlement score; ties go to the first best move in
//!    the engine's legal-move order), until the solved deals hold `coverage` (default 0.99)
//!    of the weight, or `max_deals` are solved, or `budget_s` seconds have passed (at least
//!    one deal is always solved). If weight is left over, `tail_n` deals are drawn from the
//!    rest in proportion to their weight (with replacement; at least 2, then until
//!    `tail_budget_s`) and solved the same way: a move's value is (the weighted sum over
//!    the head + the left-over weight × the sample's mean) / the total weight, with the
//!    sample's standard error (`se`); the sampled scores go out too, so losses can be
//!    paired. The real deal is also solved on its own (perfect information).
//! 3. The network's prior and per-move expected score (value head) for each move.
//!
//! One JSON line per position goes to `out.jsonl`; positions already in it are skipped
//! (resumable). Positions run in parallel, one thread each.
//!
//! The solver is Task 53's (`b3_02_exact.rs`, checked there against
//! [`big2_search::endgame::Endgame`]).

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
}

/// Mover's score per legal move in one deal (one table shared by the moves).
fn solve_moves(d: &State, moves: &[Action]) -> Vec<i16> {
    let p = d.current_player().unwrap();
    let mut sv = Solver::new();
    moves
        .iter()
        .map(|&a| {
            let mut c = d.clone();
            c.apply(a);
            sv.solve(&c).0[p]
        })
        .collect()
}

/// Log-likelihood of seat `q`'s earlier decisions with the hands of deal `d` (only `q`'s
/// hand matters): the sum of log prior of the move played over `q`'s decisions with more
/// than one legal move; `-inf` if a played move is illegal with these cards.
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

struct Pos {
    id: String,
    state: State,
}

fn parse_line(line: &str) -> Pos {
    let f: Vec<&str> = line.split('|').collect();
    let hands: [u64; 4] = std::array::from_fn(|i| parse_mask(f[1 + i]).unwrap());
    let mut s = State::from_hands(RuleSet::default(), hands).unwrap();
    if !f[5].is_empty() {
        for h in f[5].split(',') {
            let a = find(&s, h);
            s.apply(a);
        }
    }
    Pos {
        id: f[0].to_string(),
        state: s,
    }
}

/// SplitMix64: a small seeded generator for the tail sample.
fn splitmix(x: &mut u64) -> u64 {
    *x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *x;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Stopping rules for one position.
#[derive(Clone, Copy)]
struct Limits {
    coverage: f64,
    max_deals: usize,
    budget: f64,
    tail_samples: usize,
    tail_budget: f64,
}

fn run(net: &PvNet, pos: &Pos, lim: Limits) -> String {
    let Limits {
        coverage,
        max_deals,
        budget,
        tail_samples,
        tail_budget,
    } = lim;
    let root = &pos.state;
    let p = root.current_player().unwrap();
    let moves = root.legal_actions_vec();
    let cards_left: u32 = (0..4).map(|q| root.hand(q).count_ones()).sum();

    // 1. Every deal and its history log-likelihood.
    let t0 = Instant::now();
    let mut memo: [HashMap<u64, f64>; 4] = Default::default();
    let mut deals: Vec<([u64; 4], f64)> = Vec::new();
    root.for_each_deal(p, &mut |d: &State| {
        let mut ll = 0.0;
        for (q, m) in memo.iter_mut().enumerate() {
            if q == p {
                continue;
            }
            let h = d.hand(q);
            ll += *m.entry(h).or_insert_with(|| seat_log_lik(net, d, q));
        }
        deals.push((std::array::from_fn(|q| d.hand(q)), ll));
    });
    let n_deals = deals.len();
    let mx = deals.iter().map(|x| x.1).fold(f64::NEG_INFINITY, f64::max);
    let mut w: Vec<([u64; 4], f64)> = deals
        .into_iter()
        .map(|(h, ll)| (h, (ll - mx).exp()))
        .filter(|x| x.1 > 0.0)
        .collect();
    w.sort_by(|a, b| b.1.total_cmp(&a.1));
    let total: f64 = w.iter().map(|x| x.1).sum();
    let ess = total * total / w.iter().map(|x| x.1 * x.1).sum::<f64>();
    let n90 = {
        let mut acc = 0.0;
        w.iter()
            .position(|x| {
                acc += x.1;
                acc >= 0.9 * total
            })
            .unwrap()
            + 1
    };
    let secs_lik = t0.elapsed().as_secs_f64();

    // 2. Exact solves, heaviest deal first.
    let t1 = Instant::now();
    let mut sum = vec![0.0f64; moves.len()];
    let (mut got, mut solved, mut deal_secs) = (0.0f64, 0usize, Vec::new());
    let mut real_rank = None;
    for (k, (hands, wt)) in w.iter().enumerate() {
        if solved > 0
            && (got >= coverage * total
                || solved >= max_deals
                || t1.elapsed().as_secs_f64() >= budget)
        {
            break;
        }
        let d = with_hands(root, hands);
        let td = Instant::now();
        let v = solve_moves(&d, &moves);
        deal_secs.push(td.elapsed().as_secs_f64());
        for (s, x) in sum.iter_mut().zip(&v) {
            *s += wt * f64::from(*x);
        }
        got += wt;
        solved += 1;
        if (0..4).all(|q| hands[q] == root.hand(q)) {
            real_rank = Some(k);
        }
    }
    let head = solved;
    let secs_solve = t1.elapsed().as_secs_f64();

    // 2b. The weight left after the head: an importance sample, deals drawn with
    // probability proportional to their weight (with replacement), the same deals for
    // every move. Estimate: (head sum + tail weight x sample mean) / total weight.
    let tail_w = total - got;
    let mut tail_vals: Vec<Vec<i16>> = Vec::new();
    let t2 = Instant::now();
    if tail_w > 1e-12 * total && tail_samples > 0 {
        let rest = &w[head..];
        let mut cum = Vec::with_capacity(rest.len());
        let mut acc = 0.0;
        for x in rest {
            acc += x.1;
            cum.push(acc);
        }
        let mut seed = pos
            .id
            .bytes()
            .fold(54u64, |h, b| h.wrapping_mul(31).wrapping_add(u64::from(b)));
        let mut cache: HashMap<usize, Vec<i16>> = HashMap::new();
        while tail_vals.len() < tail_samples
            && (tail_vals.len() < 2 || t2.elapsed().as_secs_f64() < tail_budget)
        {
            let u = (splitmix(&mut seed) >> 11) as f64 / (1u64 << 53) as f64 * acc;
            let k = cum.partition_point(|&c| c <= u).min(rest.len() - 1);
            let v = cache
                .entry(k)
                .or_insert_with(|| {
                    let td = Instant::now();
                    let v = solve_moves(&with_hands(root, &rest[k].0), &moves);
                    deal_secs.push(td.elapsed().as_secs_f64());
                    v
                })
                .clone();
            tail_vals.push(v);
        }
    }
    let secs_tail = t2.elapsed().as_secs_f64();
    let n_tail = tail_vals.len();
    // Per move: the estimate and its standard error (tail sampling only).
    let est: Vec<(f64, f64)> = (0..moves.len())
        .map(|i| {
            if n_tail == 0 {
                return (sum[i] / got, 0.0);
            }
            let xs: Vec<f64> = tail_vals.iter().map(|v| f64::from(v[i])).collect();
            let m = xs.iter().sum::<f64>() / n_tail as f64;
            let var = xs.iter().map(|x| (x - m).powi(2)).sum::<f64>() / (n_tail - 1).max(1) as f64;
            (
                (sum[i] + tail_w * m) / total,
                tail_w / total * (var / n_tail as f64).sqrt(),
            )
        })
        .collect();
    // Paired tail sample values, for the loss ranges in the report.
    let tail_json: Vec<String> = tail_vals
        .iter()
        .map(|v| {
            format!(
                "[{}]",
                v.iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(",")
            )
        })
        .collect();
    let real_in = w
        .iter()
        .position(|x| (0..4).all(|q| x.0[q] == root.hand(q)));

    // The real deal, every hand open.
    let real = solve_moves(root, &moves);

    // 3. The network.
    let out = net.evaluate(root, &moves);
    let scoring = root.rules().scoring;

    let mut js = String::new();
    let _ = write!(
        js,
        "{{\"id\":\"{}\",\"cards_left\":{cards_left},\"mover\":{p},\"deals\":{n_deals},\
         \"deals_weighted\":{},\"ess\":{ess:.2},\"deals_90\":{n90},\"solved\":{solved},\
         \"coverage\":{:.6},\"real_rank\":{},\"real_solved\":{},\"secs_lik\":{secs_lik:.3},\
         \"secs_solve\":{secs_solve:.3},\"head\":{head},\"tail_weight\":{:.6},\"tail_n\":{n_tail},\"secs_tail\":{secs_tail:.3},\"tail\":[{}],\"secs_deal_max\":{:.3},\"net_value\":{:.4},\"moves\":[",
        pos.id,
        w.len(),
        got / total,
        real_in.map_or("null".into(), |k| k.to_string()),
        real_rank.is_some(),
        tail_w / total,
        tail_json.join(","),
        deal_secs.iter().copied().fold(0.0, f64::max),
        out.score_for(scoring),
    );
    for (i, &a) in moves.iter().enumerate() {
        if i > 0 {
            js.push(',');
        }
        let _ = write!(
            js,
            "{{\"action\":\"{}\",\"exact\":{:.4},\"se\":{:.4},\"real\":{},\"prior\":{:.6},\"net\":{:.4}}}",
            name(a),
            est[i].0,
            est[i].1,
            real[i],
            out.prior[i],
            out.candidate_score(i, scoring)
        );
    }
    js.push_str("]}");
    js
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let net = PvNet::from_bytes(&std::fs::read(&args[1]).unwrap()).unwrap();
    let text = std::fs::read_to_string(&args[2]).unwrap();
    let out = &args[3];
    let coverage: f64 = args.get(4).map_or(0.99, |x| x.parse().unwrap());
    let max_deals: usize = args.get(5).map_or(usize::MAX, |x| x.parse().unwrap());
    let budget: f64 = args.get(6).map_or(f64::INFINITY, |x| x.parse().unwrap());
    let lim = Limits {
        coverage,
        max_deals,
        budget,
        tail_samples: args.get(7).map_or(0, |x| x.parse().unwrap()),
        tail_budget: args.get(8).map_or(f64::INFINITY, |x| x.parse().unwrap()),
    };
    let done: HashSet<String> = std::fs::read_to_string(out)
        .map(|t| {
            t.lines()
                .filter_map(|l| l.split('"').nth(3).map(str::to_string))
                .collect()
        })
        .unwrap_or_default();
    let todo: Vec<&str> = text
        .lines()
        .filter(|l| !l.is_empty())
        .filter(|l| !done.contains(l.split('|').next().unwrap()))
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
        let pos = parse_line(line);
        let js = run(&net, &pos, lim);
        let mut f = file.lock().unwrap();
        writeln!(f, "{js}").unwrap();
        f.flush().unwrap();
        let n = n_done.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
        eprintln!(
            "{n}/{total} positions ({}), {:.0} s",
            pos.id,
            t0.elapsed().as_secs_f64()
        );
    });
}
