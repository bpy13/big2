"""Differential test: the Rust engine vs the independent Python reference.

Random games are played under random rule variants. At every step both engines
must agree on the exact set of legal actions; at the end, on the scores.

Default: 150 games (~30 s). For a long run: ``BIG2_DIFF_GAMES=20000 pytest -k differential``.
"""

from __future__ import annotations

import os
import random

import pytest
from big2._core import Big2State

from tests.reference.big2_reference import RefGame, cards_from_mask

GAMES = int(os.environ.get("BIG2_DIFF_GAMES", "150"))

VARIANTS = {
    "straights": ["with_low_twos", "no_twos", "with_low_twos_old"],
    "flush_order": ["rank_first", "suit_first"],
    "pass_rule": ["may_reenter", "locked_out"],
    "scoring": ["tiered", "original", "win_loss"],
    "last_card_duty": [False, True],
}


@pytest.mark.parametrize("seed", range(GAMES))
def test_engines_agree(seed: int) -> None:
    _play_and_compare(seed, {})


@pytest.mark.parametrize("seed", range(GAMES))
def test_engines_agree_with_four_card_plays(seed: int) -> None:
    """Charlesworth's four-card plays (Task 21): the engine flag against the oracle."""
    _play_and_compare(seed + 1_000_000, {"four_card_plays": True})


@pytest.mark.parametrize("seed", range(GAMES))
def test_engines_agree_with_liability(seed: int) -> None:
    """The 包 rule (Task 65): who owes it and the scores, engine against the oracle."""
    liability = ["duty", "duty_and_lead"][seed % 2]
    _play_and_compare(seed + 2_000_000, {"liability": liability})


def test_liability_triggers_in_the_differential_games() -> None:
    """The games above do reach 包, so the comparison is not empty."""
    hits = sum(
        _play_and_compare(seed + 2_000_000, {"liability": ["duty", "duty_and_lead"][seed % 2]})
        for seed in range(GAMES)
    )
    assert hits > 0


def _play_and_compare(seed: int, extra: dict[str, object]) -> bool:
    rng = random.Random(seed)
    rules = {k: rng.choice(v) for k, v in VARIANTS.items()} | extra
    state = Big2State.new_deal(seed=seed, **rules)
    ref = RefGame(hands=[set(cards_from_mask(h)) for h in state.hands], **rules)  # type: ignore[arg-type]
    assert ref.current == state.current_player

    while not state.is_terminal:
        rust_legal = set(state.legal_actions())
        assert rust_legal == ref.legal_actions(), (
            f"legal actions differ (seed {seed}, rules {rules})"
        )
        # Bias toward playing (not passing) so games are not all passes.
        plays = sorted(a for a in rust_legal if a)
        action = (
            rng.choice(plays) if plays and rng.random() < 0.8 else rng.choice(sorted(rust_legal))
        )
        state.apply(action)
        ref.apply(action)
        assert state.current_player == (None if ref.winner is not None else ref.current)

    assert state.winner == ref.winner
    assert state.liable == ref.liable
    assert state.scores == ref.scores()
    return ref.liable is not None
