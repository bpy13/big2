//! The 包 (liability) rule, `docs/rules/big2.md` §7.3. Seat 1 sits before seat 2,
//! who holds one card in every position below.

use big2_big2::card::parse_mask;
use big2_big2::{Action, Liability, PassRule, RuleSet, Scoring, State};
use big2_games::{play_out, Game, Rewind, Transposable, UniformRandom};
use rand::{rngs::SmallRng, SeedableRng};

fn rules(liability: Liability) -> RuleSet {
    RuleSet {
        liability,
        ..RuleSet::default()
    }
}

/// A mid-game position: four hands as text, the seat to act, and the play to beat.
fn position(
    rules: RuleSet,
    hands: [&str; 4],
    current: usize,
    play: Option<(usize, &str)>,
) -> State {
    State::from_position(
        rules,
        hands.map(|h| parse_mask(h).unwrap()),
        current,
        play.map(|(p, c)| (p, parse_mask(c).unwrap())),
    )
    .unwrap()
}

fn play(s: &mut State, cards: &str) {
    let a = s.action_for_cards(parse_mask(cards).unwrap()).unwrap();
    s.apply(a);
}

fn pass(s: &mut State) {
    s.apply(Action::Pass);
}

/// Seat 0 played 8d; seat 1 holds Ks (beats it); seat 2 holds only Ah.
const HANDS: [&str; 4] = ["5d 9s", "Ks 4c", "Ah", "3c 6h 7h"];

#[test]
fn passing_when_the_highest_card_beats_the_single_is_liable() {
    let mut s = position(rules(Liability::Duty), HANDS, 1, Some((0, "8d")));
    pass(&mut s);
    assert_eq!(s.pending_liability(), Some(1));
    play(&mut s, "Ah");
    assert_eq!(s.liable(), Some(1));
    // Penalties: seat 0 2, seat 1 2, seat 3 3 (total 7). Plain scores -1, -1, 7, -5;
    // with 包 seat 1 pays the winner all 7 and nobody else pays or is paid.
    assert_eq!(s.outcome().unwrap().scores, vec![0.0, -7.0, 7.0, 0.0]);
}

#[test]
fn rule_off_settles_as_before() {
    let mut s = position(rules(Liability::Off), HANDS, 1, Some((0, "8d")));
    pass(&mut s);
    assert_eq!(s.pending_liability(), None);
    play(&mut s, "Ah");
    assert_eq!(s.liable(), None);
    assert_eq!(s.outcome().unwrap().scores, vec![-1.0, -1.0, 7.0, -5.0]);
}

#[test]
fn passing_when_nothing_beats_the_single_is_free() {
    let hands = ["5d 9s", "Qs 4c", "Ah", "3c 6h 7h"];
    let mut s = position(rules(Liability::Duty), hands, 1, Some((0, "Kh")));
    pass(&mut s);
    assert_eq!(s.pending_liability(), None);
    play(&mut s, "Ah");
    assert_eq!(s.liable(), None);
}

#[test]
fn playing_the_highest_single_is_free() {
    let hands = ["5d 9s", "Ks 4c", "As", "3c 6h 7h"];
    let mut s = position(rules(Liability::Duty), hands, 1, Some((0, "8d")));
    play(&mut s, "Ks");
    play(&mut s, "As");
    assert_eq!(s.liable(), None);
}

#[test]
fn a_lower_single_is_liable_when_the_duty_is_off() {
    let r = RuleSet {
        last_card_duty: false,
        ..rules(Liability::Duty)
    };
    let hands = ["5d 9s", "Ks 9c", "Ah", "3c 6h 7h"];
    let mut s = position(r, hands, 1, Some((0, "8d")));
    play(&mut s, "9c");
    play(&mut s, "Ah");
    assert_eq!(s.liable(), Some(1));
}

#[test]
fn leading_a_single_while_holding_a_pair_depends_on_the_variant() {
    let hands = ["5d 9s", "4c 4h Ks", "As", "3c 6h 7h"];
    for (variant, expected) in [(Liability::Duty, None), (Liability::DutyAndLead, Some(1))] {
        let mut s = position(rules(variant), hands, 1, None);
        play(&mut s, "Ks");
        play(&mut s, "As");
        assert_eq!(s.liable(), expected, "{variant:?}");
    }
    // Leading the highest single with no multi-card lead is free under both.
    let hands = ["5d 9s", "4c Ks", "As", "3c 6h 7h"];
    let mut s = position(rules(Liability::DutyAndLead), hands, 1, None);
    play(&mut s, "Ks");
    play(&mut s, "As");
    assert_eq!(s.liable(), None);
}

#[test]
fn the_one_card_player_must_go_out_on_their_very_next_turn() {
    // Seat 1 passes with a blocker, seat 2 cannot beat 8d and passes: no 包 later.
    let hands = ["5d 9s", "Ks 4c", "7h", "3c 6h 2c"];
    let mut s = position(rules(Liability::Duty), hands, 1, Some((0, "8d")));
    pass(&mut s);
    assert_eq!(s.pending_liability(), Some(1));
    pass(&mut s); // seat 2 cannot beat 8d
    assert_eq!(s.pending_liability(), None);
}

#[test]
fn a_pass_that_ends_the_trick_on_the_one_card_players_own_single() {
    // Seat 2 played 5h and holds Ah; seats 3, 0 and 1 pass, seat 2 leads Ah.
    let hands = ["5d 9s", "Ks 4c", "Ah", "3c 6h 7h"];
    let mut s = position(rules(Liability::Duty), hands, 3, Some((2, "5h")));
    pass(&mut s);
    pass(&mut s);
    pass(&mut s); // seat 1 could have played Ks
    assert_eq!(s.current_play(), None);
    assert_eq!(s.pending_liability(), Some(1));
    play(&mut s, "Ah");
    assert_eq!(s.liable(), Some(1));
}

#[test]
fn locked_out_one_card_player_owes_nothing_pending() {
    let r = RuleSet {
        pass_rule: PassRule::LockedOut,
        last_card_duty: false,
        ..rules(Liability::Duty)
    };
    // Seat 2 is locked out when seat 1 passes with a blocker later in the trick.
    let hands = ["5c 9s 3s", "6c Ks 4c", "4h", "3c 6h 2c"];
    let mut s = position(r, hands, 1, Some((0, "5d")));
    play(&mut s, "6c");
    pass(&mut s); // seat 2 cannot beat 6c: locked out
    pass(&mut s); // seat 3 locked out
    play(&mut s, "9s");
    assert_eq!(s.current_player(), Some(1));
    pass(&mut s); // seat 1 could beat 9s; the trick ends, seat 0 leads
    assert_eq!(s.current_player(), Some(0));
    assert_eq!(s.pending_liability(), None);
}

#[test]
fn win_loss_scoring_moves_the_losers_point() {
    let r = RuleSet {
        scoring: Scoring::WinLoss,
        ..rules(Liability::Duty)
    };
    let mut s = position(r, HANDS, 1, Some((0, "8d")));
    pass(&mut s);
    play(&mut s, "Ah");
    assert_eq!(s.outcome().unwrap().scores, vec![0.0, -3.0, 3.0, 0.0]);
}

#[test]
fn position_key_tells_a_pending_liability_apart() {
    let mut after_pass = position(rules(Liability::Duty), HANDS, 1, Some((0, "8d")));
    pass(&mut after_pass);
    // Same cards and turn, but no faulty pass behind it.
    let fresh = position(rules(Liability::Duty), HANDS, 2, Some((0, "8d")));
    assert_eq!(after_pass.hands(), fresh.hands());
    assert_ne!(after_pass.position_key(), fresh.position_key());
}

#[test]
fn liable_seat_pays_the_winners_whole_take_and_replays_the_same() {
    // Random full deals: the 包 payer scores minus the winner's score, everyone else 0,
    // scores sum to zero, and a replay from the deal reaches the same payer and scores.
    let mut rng = SmallRng::seed_from_u64(65);
    let mut seen = 0;
    for _ in 0..3000 {
        let r = rules(Liability::DutyAndLead);
        let mut s = State::new_deal(r, &mut rng);
        let out = play_out(&mut s, &UniformRandom, &mut rng);
        assert_eq!(out.scores.iter().sum::<f64>(), 0.0);
        let (mut start, actions) = s.rewind().unwrap();
        for a in actions {
            start.apply(a);
        }
        assert_eq!(start.liable(), s.liable());
        assert_eq!(start.outcome().unwrap().scores, out.scores);
        if let Some(b) = s.liable() {
            seen += 1;
            let w = s.winner().unwrap();
            assert_eq!(w, (b + 1) % 4);
            let total: u32 = s.penalties().iter().sum();
            assert_eq!(out.scores[w], total as f64);
            assert_eq!(out.scores[b], -(total as f64));
            assert_eq!(out.scores.iter().filter(|&&x| x == 0.0).count(), 2);
        }
    }
    assert!(seen > 0, "no 包 in 3,000 random deals");
}

#[test]
fn liability_risk_warns_before_the_move() {
    // Default rules (2026-12-01): no forced highest card, 包 on.
    let s = position(
        RuleSet::default(),
        ["5d 9s", "Ks 9c", "Ah", "3c 6h 7h"],
        1,
        Some((0, "8d")),
    );
    let risk = |cards: &str| {
        let a = if cards == "pass" {
            Action::Pass
        } else {
            s.action_for_cards(parse_mask(cards).unwrap()).unwrap()
        };
        s.liability_risk(&a)
    };
    assert!(risk("pass"));
    assert!(risk("9c"), "a lower single is legal now, and risky");
    assert!(!risk("Ks"));
    // Nobody holds one card after seat 1: no warning.
    let calm = position(
        RuleSet::default(),
        ["5d 9s", "Ks 9c", "Ah Ad", "3c 6h 7h"],
        1,
        Some((0, "8d")),
    );
    assert!(!calm.liability_risk(&Action::Pass));
}
