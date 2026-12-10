//! The app's bots and its one reference for hint, review and grade (plan Task 45).
//!
//! * **Bots.** Random plus ten levels about 300 rating points apart ([`LEVELS`], Task 73):
//!   the self-play network's prior at seven temperatures (4.34 is `easy`), structured
//!   greedy (`medium`), ISMCTS-500 (`hard`) and the network's top move (`expert`, Task
//!   39's verdict).
//! * **Reference.** Hint, review and grade all ask [`judge`]: PUCT at 2,000
//!   simulations on the same network (`c_puct` 2.5), each new position valued from the
//!   asking player's side (`LeafView::Observer`, Task 76), hidden cards drawn from the
//!   belief network when the app has loaded it and the position has a history, else
//!   the rules mask; the exact information-set endgame at 12 or fewer hidden cards.
//!   This is Task 42's reference (decision 0009: deeper search in the background),
//!   with two searches per graded decision instead of one per candidate move.
//!
//! Every search runs on one thread (WebAssembly has no thread pool) and stops hard at
//! its deadline; a result cut short says so (`stopped`) and whether its word can still
//! be trusted (`graded`).
//!
//! Grade thresholds live here too (`grade_for`), so hint, review and grade agree on
//! what a "mistake" is.

use big2_big2::belief_net::{BeliefNet, CardLogProbs};
use big2_big2::bots::{Greedy, StructuredGreedy};
use big2_big2::pvnet::PvNet;
use big2_big2::{Action, Scoring, State};
use big2_games::PortableRng;
use big2_games::{Game, Policy, PriorValue};
use big2_search::{
    infoset_endgame, ismcts, puct_from_move, puct_with, Analysis, BeliefConfig, DealPrior,
    InfosetConfig, IsmctsConfig, LeafView, MoveStats, NetSampler, Objective, PuctConfig, RulesMask,
    Sampler,
};
use rand::{Rng, SeedableRng};
use std::sync::{Arc, OnceLock};
use std::time::Duration;
use web_time::Instant;

/// Exploration noise of the greedy rollout policy inside ISMCTS (`hard`), as in the
/// existing CLI and server (`rollout_epsilon=0.1`).
pub const ROLLOUT_EPSILON: f64 = 0.1;

/// Simulations of each reference search (Task 39: the only budget with a measured gain).
pub const REFERENCE_SIMULATIONS: u64 = 2_000;

/// PUCT's exploration constant in every study the reference comes from.
pub const C_PUCT: f64 = 2.5;

/// Candidate deals weighed by the belief network (decision 0011: 2,048, not 256).
pub const BELIEF_CANDIDATES: usize = 2_048;

/// The exact endgame's limits (phase 3 §4): hidden cards, cards in all hands, nodes.
pub const EXACT_HIDDEN: usize = 12;
pub const EXACT_MAX_CARDS: usize = 10;
pub const EXACT_MAX_NODES: u64 = 1_000_000;

/// A decision is *flat* when every evaluated move loses less than this many points or
/// its 95 % range covers 0 (Task 42's rule, Task 43's trivial flag).
pub const FLAT_LOSS: f64 = 0.2;

/// A free-search move counts as evaluated (for the flat test and for "the best move is
/// clear") only with at least this many visits; fewer give no usable standard error.
pub const EVALUATED_VISITS: u64 = 30;

/// A search cut by the budget is never graded below this many simulations.
pub const SETTLE_SIMULATIONS: u64 = 200;

/// A bot level: what it plays.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Level {
    /// A uniformly random legal move.
    Random,
    /// The network's prior raised to `1 / temperature`, sampled.
    NetPrior(f64),
    /// Structured greedy play with this share of random moves.
    Greedy(f64),
    /// ISMCTS with this many simulations (one thread, greedy rollouts).
    Ismcts(u64),
    /// The network's top move, no search.
    NetTop,
}

/// The bot levels with what each plays, in the order they were added: a level's place
/// here salts its random draws, so it never changes (an old rated deal replays the same).
/// The first five are Task 41's option (a) (the owner, 2026-12-07: "big2 (a) is fine"); the
/// rest are Task 73's ladder (the owner, 2026-12-08: a level about every 300 points). The
/// weakest-first list is [`crate::BOT_LEVELS`]; ratings are in the README.
pub const LEVELS: [(&str, Level); 11] = [
    ("random", Level::Random),
    ("easy", Level::NetPrior(4.34)),
    ("medium", Level::Greedy(0.1)),
    ("hard", Level::Ismcts(500)),
    ("expert", Level::NetTop),
    ("novice", Level::NetPrior(7.07)),
    ("beginner", Level::NetPrior(5.5)),
    ("casual", Level::NetPrior(3.73)),
    ("skilled", Level::NetPrior(2.66)),
    ("strong", Level::NetPrior(2.0)),
    ("master", Level::NetPrior(1.0)),
];

/// What `name` plays, or `None` for an unknown level.
pub fn level(name: &str) -> Option<Level> {
    LEVELS.iter().find(|(n, _)| *n == name).map(|(_, l)| *l)
}

/// The hour-88 self-play network (`runs/selfplay_bao2/hour_88.pt`, the owner 2026-12-05),
/// exported to `.pknn` (int8 weights, f16 scales: 1.17 MB). Embedded because
/// WebAssembly has no file I/O.
static NETWORK_BYTES: &[u8] = include_bytes!("../../../models/big2-selfplay.pknn");

/// The network, parsed once on first use and shared by all games.
pub fn network() -> Arc<PvNet> {
    static NET: OnceLock<Arc<PvNet>> = OnceLock::new();
    NET.get_or_init(|| {
        Arc::new(PvNet::from_bytes(NETWORK_BYTES).expect("the embedded network is valid"))
    })
    .clone()
}

/// The bot's move at `level`; `budget` stops `hard`'s search early.
pub fn bot_move(
    state: &State,
    legal: &[Action],
    level: Level,
    budget: Option<Duration>,
    seed: u64,
) -> Action {
    let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(seed);
    match level {
        Level::Random => legal[rng.gen_range(0..legal.len() as u32) as usize],
        Level::Greedy(epsilon) => StructuredGreedy {
            epsilon,
            ..StructuredGreedy::default()
        }
        .choose(state, legal, &mut rng),
        Level::Ismcts(iterations) => ismcts_analysis(state, iterations, budget, seed).best(),
        Level::NetTop | Level::NetPrior(_) if legal.len() == 1 => legal[0],
        Level::NetTop => {
            let (prior, _) = network().prior_value(state, legal);
            // The first of equal priors, as the Python ladder's stable sort.
            let mut best = 0;
            for (i, p) in prior.iter().enumerate() {
                if *p > prior[best] {
                    best = i;
                }
            }
            legal[best]
        }
        Level::NetPrior(temperature) => {
            let (prior, _) = network().prior_value(state, legal);
            let logits: Vec<f64> = prior
                .iter()
                .map(|p| p.max(1e-300).ln() / temperature)
                .collect();
            let top = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = logits.iter().map(|l| (l - top).exp()).collect();
            let mut u = rng.gen::<f64>() * weights.iter().sum::<f64>();
            for (i, w) in weights.iter().enumerate() {
                if u < *w {
                    return legal[i];
                }
                u -= w;
            }
            legal[legal.len() - 1]
        }
    }
}

/// ISMCTS for the player to move, at most `iterations` simulations and at most
/// `budget` of wall-clock time (checked every 64 simulations by the engine).
pub fn ismcts_analysis(
    state: &State,
    iterations: u64,
    budget: Option<Duration>,
    seed: u64,
) -> Analysis<Action> {
    let seat = state.current_player().expect("the deal is not over");
    let cfg = IsmctsConfig {
        iterations,
        time_limit: budget,
        threads: 1,
        seed,
        objective: Objective::Score,
        ..IsmctsConfig::default()
    };
    ismcts(
        state,
        seat,
        &cfg,
        &Greedy {
            epsilon: ROLLOUT_EPSILON,
        },
    )
}

/// The belief network as a [`DealPrior`]: the sum of the log-probabilities it gives
/// each hidden card's true holder in a candidate deal (as `big2._core`).
struct NetPrior<'a>(&'a BeliefNet);

impl DealPrior<State> for NetPrior<'_> {
    fn log_weights(&self, root: &State, observer: usize, deals: &[State]) -> Vec<f64> {
        let lp = self.0.card_log_probs(root);
        deals
            .iter()
            .map(|d| BeliefNet::deal_log_weight(&lp, observer, d))
            .collect()
    }
}

/// How the hidden cards are weighed: the belief network (for the exact endgame each
/// listed deal by its weight, for PUCT drawn from weighed candidates) or the rules mask.
enum Hidden {
    /// Exact-endgame weights from the belief network, relative to the true deal.
    NetWeight {
        lp: Box<CardLogProbs>,
        observer: usize,
        offset: f64,
    },
    /// PUCT draws from candidates weighed by the belief network.
    NetDraw(NetSampler<State>),
    /// Uniform deals minus those the rules exclude.
    Rules(RulesMask),
}

impl Sampler<State> for Hidden {
    fn sample(&self, root: &State, observer: usize, rng: &mut PortableRng) -> State {
        match self {
            Hidden::NetWeight { .. } => root.determinize(observer, rng),
            Hidden::NetDraw(s) => s.sample(root, observer, rng),
            Hidden::Rules(m) => m.sample(root, observer, rng),
        }
    }

    fn weight(&self, deal: &State) -> f64 {
        match self {
            Hidden::NetWeight {
                lp,
                observer,
                offset,
            } => {
                if !big2_games::Rewind::history_consistent(deal) {
                    return 0.0;
                }
                (BeliefNet::deal_log_weight(lp, *observer, deal) - offset).exp()
            }
            Hidden::NetDraw(s) => s.weight(deal),
            Hidden::Rules(m) => m.weight(deal),
        }
    }
}

/// What the reference found for one decision.
#[derive(Clone, Debug)]
pub struct Judgement {
    /// The free search (or the exact endgame): every legal move, best first.
    pub analysis: Analysis<Action>,
    /// The move played, valued by its own search when it was not the free search's
    /// best (`None` for a hint).
    pub played: Option<MoveStats<Action>>,
    /// Points the played move loses against the best (0 for the best), and its
    /// standard error (`hypot` of the two moves' errors; 0 when exact).
    pub loss: f64,
    pub loss_se: f64,
    /// `Some("forced")` (one legal move), `Some("flat")` (no evaluated move loses
    /// measurably) or `None`.
    pub trivial: Option<&'static str>,
    /// The exact endgame answered.
    pub exact: bool,
    /// The budget cut a search short.
    pub stopped: bool,
    /// The word is trustworthy (always, unless `stopped`; see [`judge`]).
    pub graded: bool,
    /// Simulations of the played move's own search (0 when none ran).
    pub played_simulations: u64,
}

impl Judgement {
    /// The best move's statistics.
    pub fn best(&self) -> &MoveStats<Action> {
        &self.analysis.moves[0]
    }

    /// The played move's statistics (the best's for a hint).
    pub fn mine(&self) -> &MoveStats<Action> {
        self.played.as_ref().unwrap_or(self.best())
    }

    /// Whether the played move is the best.
    pub fn is_best(&self) -> bool {
        self.played
            .as_ref()
            .is_none_or(|p| p.action == self.best().action)
    }
}

/// Standard error of a move's mean score.
pub fn se(m: &MoveStats<Action>) -> f64 {
    m.score_ci95 / 1.96
}

/// `m`'s loss against `best` and that loss's standard error.
pub fn loss_of(best: &MoveStats<Action>, m: &MoveStats<Action>) -> (f64, f64) {
    if best.action == m.action {
        return (0.0, 0.0);
    }
    (
        (best.mean_score - m.mean_score).max(0.0),
        se(best).hypot(se(m)),
    )
}

/// The reference's verdict on the decision at `state` (the player to move), and on
/// `played` when given. `deadline` is a hard stop for everything, the belief setup
/// included; `belief` is used when given and the position has a history.
///
/// Steps: (1) one legal move: forced, no search. (2) The exact endgame when it applies
/// and finishes in time. (3) A free PUCT search: the best move and the other moves'
/// values. (4) When `played` is another move, a PUCT search with the root fixed to it,
/// with the rest of the time (the free search gets half when (4) may follow), the same
/// seed. A result cut by the deadline is `graded` only when both searches ran at least
/// [`SETTLE_SIMULATIONS`] and the word is the same at both ends of the loss's 95 %
/// range (for the best move: every other evaluated move's range lies above 0).
pub fn judge(
    state: &State,
    played: Option<Action>,
    simulations: u64,
    deadline: Option<Instant>,
    seed: u64,
    belief: Option<&BeliefNet>,
) -> Judgement {
    let seat = state.current_player().expect("the deal is not over");
    let legal = state.legal_actions_vec();
    let scoring = state.rules().scoring;
    if legal.len() == 1 {
        let m = MoveStats {
            action: legal[0],
            visits: 0,
            mean_score: 0.0,
            score_ci95: 0.0,
            win_rate: 0.0,
            win_ci95: 0.0,
        };
        return Judgement {
            analysis: Analysis {
                player: seat,
                moves: vec![m],
                simulations: 0,
                elapsed: Duration::ZERO,
            },
            played: None,
            loss: 0.0,
            loss_se: 0.0,
            trivial: Some("forced"),
            exact: false,
            stopped: false,
            graded: true,
            played_simulations: 0,
        };
    }
    let use_belief = belief.filter(|_| !state.history().is_empty());

    // (2) The exact endgame: every move's value at once, no sampling error.
    let exact_hidden = match use_belief {
        Some(net) => {
            let lp = net.card_log_probs(state);
            let offset = BeliefNet::deal_log_weight(&lp, seat, state);
            Hidden::NetWeight {
                lp: Box::new(lp),
                observer: seat,
                offset,
            }
        }
        None => Hidden::Rules(RulesMask::default()),
    };
    let ic = InfosetConfig {
        threshold: EXACT_HIDDEN,
        max_cards: EXACT_MAX_CARDS,
        max_nodes: EXACT_MAX_NODES,
        deadline,
    };
    let mut stopped = false;
    if let Some(r) = infoset_endgame(state, seat, &ic, Objective::Score, &exact_hidden) {
        if r.exact {
            return finish_exact(r.analysis, played);
        }
        stopped = deadline.is_some_and(|d| Instant::now() >= d);
    }

    // (3) The free search.
    let mut rng = PortableRng::seed_from_u64(seed ^ 0xB3_11EF);
    let hidden = use_belief
        .filter(|_| !past(deadline))
        .and_then(|net| {
            let cfg = BeliefConfig {
                candidates: BELIEF_CANDIDATES,
                ..BeliefConfig::default()
            };
            NetSampler::new(state, seat, &NetPrior(net), &cfg, &mut rng)
        })
        .map(Hidden::NetDraw)
        .unwrap_or_else(|| Hidden::Rules(RulesMask::default()));
    let cfg = |limit: Option<Duration>| PuctConfig {
        simulations,
        time_limit: limit,
        c_puct: C_PUCT,
        threads: 1,
        seed,
        objective: Objective::Score,
        // The shown score is the mover's: value each leaf from the mover's side (Task 76).
        leaf_view: LeafView::Observer,
        ..PuctConfig::default()
    };
    let left = || deadline.map(|d| d.saturating_duration_since(Instant::now()));
    let free_limit = left().map(|l| if played.is_some() { l / 2 } else { l });
    let mut analysis = puct_with(state, seat, &cfg(free_limit), &*network(), &hidden).analysis;
    if played == Some(analysis.moves[0].action) && analysis.simulations < simulations {
        // The played move is the best: the half kept for its own search goes to a
        // second free tree (another seed), merged into the first.
        let more = PuctConfig {
            simulations: simulations - analysis.simulations,
            seed: seed ^ 0x005E_C04D,
            ..cfg(left())
        };
        let second = puct_with(state, seat, &more, &*network(), &hidden).analysis;
        analysis = merge(analysis, &second);
    }
    stopped |= analysis.simulations < simulations;
    let best = analysis.moves[0].clone();

    // (4) The played move's own search.
    let (mine, played_simulations) = match played {
        Some(a) if a != best.action => {
            let r = puct_from_move(
                state,
                seat,
                &cfg(left()),
                &*network(),
                &hidden,
                &Greedy { epsilon: 0.0 }, // never played: no rollouts (λ = 1)
                a,
            )
            .analysis;
            stopped |= r.simulations < simulations;
            // Cut before it valued the move better than the free search did: keep the
            // free search's value (an estimate, never graded; see below).
            let free = analysis.moves.iter().find(|m| m.action == a);
            match free.filter(|f| f.visits > r.moves[0].visits) {
                Some(f) => (Some(f.clone()), r.simulations),
                None => (Some(r.moves[0].clone()), r.simulations),
            }
        }
        Some(_) => (Some(best.clone()), 0),
        None => (None, 0),
    };
    // A played move no search reached (the budget ran out first) has no value: loss 0,
    // never graded.
    let (loss, loss_se) = mine
        .as_ref()
        .filter(|m| m.visits > 0)
        .map_or((0.0, 0.0), |m| loss_of(&best, m));

    // Every other move's loss and its error: the played move from its own search, the
    // rest from the free search when it visited them enough (`None` = not evaluated).
    let others: Vec<Option<(f64, f64)>> = analysis
        .moves
        .iter()
        .skip(1)
        .map(|m| {
            if Some(m.action) == played {
                Some((loss, loss_se))
            } else {
                (m.visits >= EVALUATED_VISITS).then(|| loss_of(&best, m))
            }
        })
        .collect();
    let clear = |(l, s): &(f64, f64)| *l - 1.96 * s > 0.0;
    // Flat: every move is evaluated and none loses measurably (an unevaluated move
    // may lose a lot, so it never makes a decision flat).
    let flat = others
        .iter()
        .all(|o| o.is_some_and(|o| o.0 < FLAT_LOSS || !clear(&o)));
    let others: Vec<(f64, f64)> = others.into_iter().flatten().collect();
    let graded = !stopped || {
        let settled = analysis.simulations >= SETTLE_SIMULATIONS
            && (played.is_none_or(|a| a == best.action)
                || played_simulations >= SETTLE_SIMULATIONS);
        let word_holds = match &mine {
            Some(m) if m.action != best.action => {
                let lo = grade_for(false, (loss - 1.96 * loss_se).max(0.0), scoring);
                let hi = grade_for(false, loss + 1.96 * loss_se, scoring);
                lo == hi
            }
            // The best move (or a hint): clear when every other evaluated move is.
            _ => others.iter().all(clear),
        };
        settled && word_holds
    };
    Judgement {
        analysis,
        played: mine,
        loss,
        loss_se,
        trivial: flat.then_some("flat"),
        exact: false,
        stopped,
        graded,
        played_simulations,
    }
}

fn past(deadline: Option<Instant>) -> bool {
    deadline.is_some_and(|d| Instant::now() >= d)
}

/// Two searches of the same position as one: per move, visits added, means weighed by
/// visits, standard errors pooled; most visited first (as the search orders them).
fn merge(a: Analysis<Action>, b: &Analysis<Action>) -> Analysis<Action> {
    let pool = |x: f64, nx: f64, y: f64, ny: f64, n: f64| {
        ((nx * x / 1.96).powi(2) + (ny * y / 1.96).powi(2)).sqrt() / n * 1.96
    };
    let mut moves: Vec<MoveStats<Action>> = a
        .moves
        .into_iter()
        .map(|m| {
            let Some(o) = b.moves.iter().find(|o| o.action == m.action) else {
                return m;
            };
            let (nm, no) = (m.visits as f64, o.visits as f64);
            let n = (nm + no).max(1.0);
            MoveStats {
                action: m.action,
                visits: m.visits + o.visits,
                mean_score: (nm * m.mean_score + no * o.mean_score) / n,
                score_ci95: pool(m.score_ci95, nm, o.score_ci95, no, n),
                win_rate: (nm * m.win_rate + no * o.win_rate) / n,
                win_ci95: pool(m.win_ci95, nm, o.win_ci95, no, n),
            }
        })
        .collect();
    moves.sort_by(|x, y| {
        y.visits
            .cmp(&x.visits)
            .then(y.mean_score.total_cmp(&x.mean_score))
    });
    Analysis {
        player: a.player,
        moves,
        simulations: a.simulations + b.simulations,
        elapsed: a.elapsed + b.elapsed,
    }
}

/// A [`Judgement`] from the exact endgame: every move valued, no sampling error.
fn finish_exact(analysis: Analysis<Action>, played: Option<Action>) -> Judgement {
    let best = analysis.moves[0].clone();
    let mine = played.map(|a| {
        analysis
            .moves
            .iter()
            .find(|m| m.action == a)
            .expect("the played move is legal")
            .clone()
    });
    let loss = mine
        .as_ref()
        .map_or(0.0, |m| (best.mean_score - m.mean_score).max(0.0));
    let flat = analysis
        .moves
        .iter()
        .all(|m| best.mean_score - m.mean_score < FLAT_LOSS);
    Judgement {
        analysis,
        played: mine,
        loss,
        loss_se: 0.0,
        trivial: flat.then_some("flat"),
        exact: true,
        stopped: false,
        graded: true,
        played_simulations: 0,
    }
}

/// Score points that one card left at the end is worth under `scoring`: the
/// unit the grade thresholds are expressed in.
///
/// With pairwise settlement (`tiered`, `original`) a player's score is
/// `total − 4·penalty`, so one more penalty point costs 3 points. Under
/// `win_loss` scores run from −1 to 3 and the unit is 1 point.
pub fn score_unit(scoring: Scoring) -> f64 {
    match scoring {
        Scoring::WinLoss => 1.0,
        Scoring::Tiered | Scoring::Original => 3.0,
    }
}

/// Grade buckets, in score points under `tiered`/`original`: `good` under
/// 0.69, `inaccuracy` under 2.75, `mistake` under 6.86, `blunder` from 6.86.
/// `best` is the solver's own first choice. The lines are 0.025σ, 0.1σ and
/// 0.25σ of one deal's score (σ = 27.45 in expert self-play, `big2-teach`'s
/// `Thresholds::from_sigma`); the owner chose them over ⅓ / 1 / 3 cards on
/// 2026-11-02. Under `win_loss` they shrink by the same 3 : 1 as
/// [`score_unit`].
pub const GRADE_THRESHOLDS: [(&str, f64); 3] =
    [("good", 0.69), ("inaccuracy", 2.75), ("mistake", 6.86)];

/// The grade of a move that loses `loss` score points against the best move.
pub fn grade_for(is_best: bool, loss: f64, scoring: Scoring) -> &'static str {
    if is_best || loss <= 0.0 {
        return "best";
    }
    // Express the loss in tiered points, the unit of the thresholds.
    let points = loss * score_unit(Scoring::Tiered) / score_unit(scoring);
    for (grade, limit) in GRADE_THRESHOLDS {
        if points < limit {
            return grade;
        }
    }
    "blunder"
}

#[cfg(test)]
mod tests {
    use super::*;
    use big2_big2::RuleSet;

    #[test]
    fn grades_follow_the_thresholds() {
        let t = Scoring::Tiered;
        assert_eq!(grade_for(true, 5.0, t), "best");
        assert_eq!(grade_for(false, 0.0, t), "best");
        assert_eq!(grade_for(false, 0.5, t), "good");
        assert_eq!(grade_for(false, 2.0, t), "inaccuracy");
        assert_eq!(grade_for(false, 5.0, t), "mistake");
        assert_eq!(grade_for(false, 9.0, t), "blunder");
        assert_eq!(grade_for(false, 0.5, Scoring::WinLoss), "inaccuracy");
    }

    #[test]
    fn grades_change_at_the_statistics_based_lines() {
        let t = Scoring::Tiered;
        assert_eq!(grade_for(false, 0.68, t), "good");
        assert_eq!(grade_for(false, 0.69, t), "inaccuracy");
        assert_eq!(grade_for(false, 2.74, t), "inaccuracy");
        assert_eq!(grade_for(false, 2.75, t), "mistake");
        assert_eq!(grade_for(false, 6.85, t), "mistake");
        assert_eq!(grade_for(false, 6.86, t), "blunder");
        // win_loss: a third of the tiered lines.
        assert_eq!(grade_for(false, 0.2, Scoring::WinLoss), "good");
        assert_eq!(grade_for(false, 2.3, Scoring::WinLoss), "blunder");
    }

    #[test]
    fn the_levels_are_task_41s_proposal() {
        assert_eq!(level("random"), Some(Level::Random));
        assert_eq!(level("easy"), Some(Level::NetPrior(4.34)));
        assert_eq!(level("medium"), Some(Level::Greedy(0.1)));
        assert_eq!(level("hard"), Some(Level::Ismcts(500)));
        assert_eq!(level("expert"), Some(Level::NetTop));
        assert_eq!(level("grandmaster"), None);
    }

    #[test]
    fn the_old_levels_keep_their_place_and_the_list_names_every_level() {
        // the place salts the bot's draws: old rated deals replay only if it never moves
        let old = ["random", "easy", "medium", "hard", "expert"];
        assert_eq!(LEVELS[..5].iter().map(|(n, _)| *n).collect::<Vec<_>>(), old);
        let mut listed = crate::BOT_LEVELS.to_vec();
        let mut table: Vec<&str> = LEVELS.iter().map(|(n, _)| *n).collect();
        listed.sort_unstable();
        table.sort_unstable();
        assert_eq!(listed, table);
    }

    #[test]
    fn expert_plays_the_networks_top_move() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(3);
        let s = State::new_deal(RuleSet::default(), &mut rng);
        let legal = s.legal_actions_vec();
        let (prior, _) = network().prior_value(&s, &legal);
        let top = prior.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let a = bot_move(&s, &legal, Level::NetTop, None, 0);
        let i = legal.iter().position(|x| *x == a).unwrap();
        assert_eq!(prior[i], top);
    }

    #[test]
    fn a_zero_deadline_stops_at_once_and_is_not_graded() {
        let mut rng = rand_chacha::ChaCha8Rng::seed_from_u64(5);
        let s = State::new_deal(RuleSet::default(), &mut rng);
        let j = judge(
            &s,
            None,
            REFERENCE_SIMULATIONS,
            Some(Instant::now()),
            1,
            None,
        );
        assert!(j.stopped);
        assert!(!j.graded);
        assert!(j.analysis.simulations < SETTLE_SIMULATIONS);
    }
}
