//! Does the belief network (trained 2026-11-28, before the 2026-12-01 rules) still read
//! today's games? (plan Task 45, orchestrator's question 5.)
//!
//! ```text
//! cargo run -p big2-app-api --release --example belief_rules_check -- <belief.pknn> [games]
//! ```
//!
//! Games of four `expert` bots under the old rules (頂大 compulsory, no 包, the old low
//! straights) and under today's defaults. At each decision with hidden cards and a history,
//! the gain = the belief network's log weight of the true deal minus its mean over 64
//! uniform deals of the same hidden cards (nats; 0 = no better than uniform). Same deals
//! for both rule sets.

use big2_app_api::solver::{bot_move, Level};
use big2_big2::belief_net::BeliefNet;
use big2_big2::{RuleSet, State};
use big2_games::Game;
use big2_games::PortableRng;
use rand::SeedableRng;
use rand_chacha::ChaCha8Rng;

fn old_rules() -> RuleSet {
    RuleSet {
        last_card_duty: true,
        liability: big2_big2::Liability::Off,
        straights: big2_big2::Straights::WithLowTwosOld,
        ..RuleSet::default()
    }
}

fn gains(net: &BeliefNet, rules: RuleSet, games: u64) -> (f64, usize) {
    let (mut sum, mut n) = (0.0, 0usize);
    for g in 0..games {
        let mut deal_rng = ChaCha8Rng::seed_from_u64(g);
        let mut s = State::new_deal(rules, &mut deal_rng);
        let mut rng = PortableRng::seed_from_u64(g);
        while let Some(seat) = s.current_player() {
            if !s.history().is_empty() && s.hidden_count(seat).unwrap_or(0) > 0 {
                let lp = net.card_log_probs(&s);
                let truth = BeliefNet::deal_log_weight(&lp, seat, &s);
                let base: f64 = (0..64)
                    .map(|_| BeliefNet::deal_log_weight(&lp, seat, &s.determinize(seat, &mut rng)))
                    .sum::<f64>()
                    / 64.0;
                sum += truth - base;
                n += 1;
            }
            let legal = s.legal_actions_vec();
            let a = bot_move(&s, &legal, Level::NetTop, None, g);
            s.apply(a);
        }
    }
    (sum / n as f64, n)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let net = BeliefNet::from_bytes(&std::fs::read(&args[0]).unwrap()).unwrap();
    let games = args.get(1).map_or(200, |g| g.parse().unwrap());
    for (name, rules) in [
        ("old rules", old_rules()),
        ("today's rules", RuleSet::default()),
    ] {
        let (gain, n) = gains(&net, rules, games);
        println!("{name}: {n} decisions, mean gain {gain:.3} nats over uniform deals");
    }
}
