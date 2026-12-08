//! Rule variants. See `docs/rules/big2.md` for what each one means.

use std::fmt;
use std::str::FromStr;

/// Which five-card rank sequences count as straights (rules §3.1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Straights {
    /// `3-4-5-6-7 … T-J-Q-K-A`, plus `2-3-4-5-6` and `A-2-3-4-5` as the two highest
    /// (`A-2-3-4-5` on top).
    #[default]
    WithLowTwos,
    /// Only `3-4-5-6-7 … T-J-Q-K-A`; a 2 can never be in a straight.
    NoTwos,
    /// The order used before 2026-12-01, for replaying old deals: as `WithLowTwos` but
    /// `2-3-4-5-6` on top, `A-2-3-4-5` just below it.
    WithLowTwosOld,
}

/// How two flushes compare (rules §4.2).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum FlushOrder {
    /// Ranks high to low first; suit only breaks a full tie.
    #[default]
    RankFirst,
    /// Suit first, then ranks high to low.
    SuitFirst,
}

/// What passing means for the rest of the trick (rules §5).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum PassRule {
    /// A player who passed may play again later in the same trick.
    #[default]
    MayReenter,
    /// A player who passed sits out the rest of the trick.
    LockedOut,
}

/// How a finished deal is scored (rules §7).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Scoring {
    /// Penalty multipliers 1–7 ×1, 8–9 ×2, 10–12 ×3, 13 ×4; pairwise settlement.
    #[default]
    Tiered,
    /// Penalty multipliers 1–9 ×1, 10–12 ×2, 13 ×3; pairwise settlement.
    Original,
    /// Winner +3, everyone else −1.
    WinLoss,
}

/// The 包 (liability) rule (rules §7.3): who pays when the player before a
/// one-card player fails to block and that player goes out at once.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub enum Liability {
    /// Liable for passing on a single their highest card beats, or for playing a
    /// single that is not their highest. The default since 2026-12-01 (the owner).
    #[default]
    Duty,
    /// No liability: every loser settles their own penalty.
    Off,
    /// As `Duty`, and also for leading a single while holding a legal lead of
    /// two or more cards (pagat's "lead a combination more than one card if possible").
    DutyAndLead,
}

impl Scoring {
    /// Penalty for finishing with `cards_left` cards. Zero for `WinLoss`.
    pub fn penalty(self, cards_left: u32) -> u32 {
        let multiplier = match (self, cards_left) {
            (Scoring::WinLoss, _) | (_, 0) => return 0,
            (Scoring::Tiered, 1..=7) => 1,
            (Scoring::Tiered, 8..=9) => 2,
            (Scoring::Tiered, 10..=12) => 3,
            (Scoring::Tiered, _) => 4,
            (Scoring::Original, 1..=9) => 1,
            (Scoring::Original, 10..=12) => 2,
            (Scoring::Original, _) => 3,
        };
        cards_left * multiplier
    }
}

/// The full set of rule variants for a game. `RuleSet::default()` is the
/// project's default table rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct RuleSet {
    pub straights: Straights,
    pub flush_order: FlushOrder,
    pub pass_rule: PassRule,
    pub scoring: Scoring,
    /// When the next player holds one card, any single played must be the
    /// player's highest card (rules §5). Off by default since 2026-12-01: any card
    /// may be played and 包 ([`Liability`]) prices a failure to block.
    pub last_card_duty: bool,
    /// Charlesworth's four-card plays (survey §2.1): two pairs, or four of a kind
    /// without a kicker, may be played as four cards. Off by default and not in
    /// `names!`, so the app's `meta()` never lists it; it exists for the B2 benchmark.
    /// When on, four of a kind plus a kicker is no longer a five-card play.
    pub four_card_plays: bool,
    /// The 包 rule (rules §7.3). `Duty` by default since 2026-12-01.
    pub liability: Liability,
}

impl Default for RuleSet {
    fn default() -> Self {
        RuleSet {
            straights: Straights::default(),
            flush_order: FlushOrder::default(),
            pass_rule: PassRule::default(),
            scoring: Scoring::default(),
            last_card_duty: false,
            four_card_plays: false,
            liability: Liability::Duty,
        }
    }
}

impl RuleSet {
    /// The project defaults before 2026-12-01: the last-card duty forced and no 包.
    /// Every network up to Task 59's hour 40 was trained under these, and recorded
    /// results in tests use them.
    pub fn forced_duty() -> RuleSet {
        RuleSet {
            last_card_duty: true,
            liability: Liability::Off,
            ..RuleSet::default()
        }
    }
}

/// Error for an unknown rule-variant name.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UnknownVariant(pub String);

impl fmt::Display for UnknownVariant {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "unknown rule variant {:?}", self.0)
    }
}

impl std::error::Error for UnknownVariant {}

macro_rules! names {
    ($ty:ty { $($variant:ident => $name:literal),+ $(,)? }) => {
        impl $ty {
            /// The snake_case name used in config files, the CLI and Python.
            pub fn name(self) -> &'static str {
                match self { $(<$ty>::$variant => $name),+ }
            }
            /// All variants, default first.
            pub const ALL: &'static [$ty] = &[$(<$ty>::$variant),+];
        }
        impl FromStr for $ty {
            type Err = UnknownVariant;
            fn from_str(s: &str) -> Result<Self, UnknownVariant> {
                match s { $($name => Ok(<$ty>::$variant),)+ _ => Err(UnknownVariant(s.to_string())) }
            }
        }
        impl fmt::Display for $ty {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result { f.write_str(self.name()) }
        }
    };
}

names!(Straights { WithLowTwos => "with_low_twos", NoTwos => "no_twos", WithLowTwosOld => "with_low_twos_old" });
names!(FlushOrder { RankFirst => "rank_first", SuitFirst => "suit_first" });
names!(PassRule { MayReenter => "may_reenter", LockedOut => "locked_out" });
names!(Liability { Duty => "duty", Off => "off", DutyAndLead => "duty_and_lead" });
names!(Scoring { Tiered => "tiered", Original => "original", WinLoss => "win_loss" });

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn defaults_match_rules_doc() {
        let r = RuleSet::default();
        assert_eq!(r.straights, Straights::WithLowTwos);
        assert_eq!(r.flush_order, FlushOrder::RankFirst);
        assert_eq!(r.pass_rule, PassRule::MayReenter);
        assert_eq!(r.scoring, Scoring::Tiered);
        assert!(!r.last_card_duty);
        assert!(!r.four_card_plays);
        assert_eq!(r.liability, Liability::Duty);
    }

    #[test]
    fn penalty_tables_match_rules_doc() {
        let tiered: Vec<u32> = (0..=13).map(|n| Scoring::Tiered.penalty(n)).collect();
        assert_eq!(tiered, [0, 1, 2, 3, 4, 5, 6, 7, 16, 18, 30, 33, 36, 52]);
        let original: Vec<u32> = (0..=13).map(|n| Scoring::Original.penalty(n)).collect();
        assert_eq!(original, [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 20, 22, 24, 39]);
    }

    #[test]
    fn names_round_trip() {
        for s in Scoring::ALL {
            assert_eq!(s.name().parse::<Scoring>().unwrap(), *s);
        }
        assert!("bogus".parse::<PassRule>().is_err());
    }
}
