//! Big Two rules engine.
//!
//! The rules implemented here are specified in `docs/rules/big2.md`; section
//! numbers in comments (e.g. "rules §4.2") refer to that document.
//!
//! * [`card`] — card indices and hands as `u64` masks.
//! * [`rules`] — the [`RuleSet`] of table variants.
//! * [`combo`] — classifying cards into a [`Combo`] and comparing combos.
//! * [`movegen`] — generating legal plays.
//! * [`state`] — the [`State`] of a deal, implementing [`big2_games::Game`].
//! * [`plan`] — fewest plays to shed a hand, its decompositions, labelled candidates.
//! * [`bots`] — simple rule-based policies used as baselines and search rollouts.
//! * [`features`] — neural-network input encoding (Phase 3).
//! * [`qnet`] — the distilled Q-network read from a `.pknn` v2 file, and its policy.
//! * [`range`] — layouts of the hidden cards drawn from the history posterior (listing, Metropolis walk).
//! * [`pvnet`] — the policy-value network (network v2): prior and cards-left distributions.
//!
//! ```
//! use big2_big2::{State, RuleSet};
//! use big2_games::{Game, UniformRandom, play_out};
//! use rand::SeedableRng;
//!
//! let mut rng = rand::rngs::SmallRng::seed_from_u64(1);
//! let mut game = State::new_deal(RuleSet::default(), &mut rng);
//! let outcome = play_out(&mut game, &UniformRandom, &mut rng);
//! assert_eq!(outcome.scores.iter().sum::<f64>(), 0.0);
//! ```

pub mod belief_net;
pub mod bots;
pub mod card;
pub mod combo;
pub mod features;
pub mod history;
pub mod movegen;
pub mod plan;
pub mod pvnet;
pub mod qnet;
pub mod range;
pub mod rules;
pub mod state;
pub mod value;

pub use combo::{classify, Combo, Kind};
pub use rules::{FlushOrder, Liability, PassRule, RuleSet, Scoring, Straights};
pub use state::{Action, IllegalAction, State, Turn, HAND_SIZE, NUM_PLAYERS};
