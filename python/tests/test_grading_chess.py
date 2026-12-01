"""Tests for the chess-style rating (plan Task 68): mapping, per-deal update and the fit."""

from __future__ import annotations

import math

import numpy as np
import pytest
from big2.teach.grading import chess as C


def test_mapping_matches_chess_odds() -> None:
    assert C.win_chance(0) == pytest.approx(0.5)
    assert C.win_chance(400) == pytest.approx(10 / 11)
    assert C.win_chance(-400) == pytest.approx(1 / 11)
    assert C.win_chance(200) == pytest.approx(0.748, abs=0.001)
    assert C.gap_for(10 / 11) == pytest.approx(400)
    assert C.gap_for(C.win_chance(123.0)) == pytest.approx(123.0)


def test_deal_expected_is_a_session_of_one() -> None:
    n = 100
    gap = 400 * math.sqrt(n)  # a 10:1 favourite over a single deal
    assert C.deal_expected(gap, 0, n) == pytest.approx(10 / 11)
    assert C.deal_expected(1500, 1500, n) == pytest.approx(0.5)
    assert C.deal_expected(1900, 1500, n) < 0.6  # 400 points is a small edge on one deal


def test_deal_update_moves_toward_results() -> None:
    r = 1500.0
    win = C.deal_update(r, [(1500, 1.0), (1500, 1.0), (1500, 1.0)], k=20, session=100)
    loss = C.deal_update(r, [(1500, 0.0), (1500, 0.0), (1500, 0.0)], k=20, session=100)
    assert win == pytest.approx(1500 + 3 * 2 * 0.5)
    assert loss == pytest.approx(1500 - 3)
    # beating a much stronger table gains more than beating an equal one
    assert C.deal_update(r, [(2500, 1.0)] * 3, session=100) > win


def test_luck_weight() -> None:
    assert C.luck_weight(0) == pytest.approx(0.25)
    assert C.luck_weight(-500) == pytest.approx(0.25)
    assert C.luck_weight(1500) == pytest.approx(0.625)
    assert C.luck_weight(3000) == pytest.approx(1.0)
    assert C.luck_weight(5000) == pytest.approx(1.0)


def test_adjusted_result_removes_luck() -> None:
    # the lucky seat wins on raw score, the skilled seat on adjusted score
    adj = C.adjusted_scores([20.0, 10.0, -10.0, -20.0], [30.0, 0.0, -10.0, -20.0], 1.0)
    assert adj[1] > adj[0]


def _synthetic(strength: dict[str, float], pairs, deals: int, sd: float, seed: int = 0):
    """Duplicate-style games: two seats each of a and b; each seat's score is its strength edge
    plus the deal's seat luck plus noise; the luck term is known exactly."""
    rng = np.random.default_rng(seed)
    games, luck = [], {}
    d = 0
    for a, b in pairs:
        for _ in range(deals):
            lk = rng.normal(0, 20, 4)
            lk -= lk.mean()
            luck[d] = lk.tolist()
            for players in ([a, b, a, b], [b, a, b, a]):
                s = np.array([strength[p] for p in players])
                sc = s - s.mean() + lk + rng.normal(0, sd, 4)
                games.append({"deal": d, "players": players, "scores": sc.tolist()})
            d += 1
    return games, luck


def test_fit_recovers_a_chain() -> None:
    strength = {"z": 0.0, "m": 6.0, "t": 12.0}
    games, luck = _synthetic(strength, [("z", "m"), ("m", "t")], 800, 15.0)
    pairs = C.pair_diffs(games, luck, 1.0)
    for n in (1, 50):
        r = C.fit_ratings(pairs, "z", n)
        assert r["z"] == pytest.approx(0.0, abs=1e-6)
        # expected gap per pair: POINTS_PER_Z * sqrt(n) * mu / sigma, mu = 6, sigma = sd*sqrt(2)
        want = C.POINTS_PER_Z * math.sqrt(n) * 6.0 / (15.0 * math.sqrt(2))
        assert r["m"] == pytest.approx(want, rel=0.12)
        assert r["t"] == pytest.approx(2 * want, rel=0.12)
    # ratings scale with sqrt(session)
    r1, r4 = C.fit_ratings(pairs, "z", 1), C.fit_ratings(pairs, "z", 4)
    assert r4["t"] == pytest.approx(2 * r1["t"])


def test_luck_removal_cuts_variance_and_session_model_holds() -> None:
    strength = {"a": 0.0, "b": 2.0}
    games, luck = _synthetic(strength, [("a", "b")], 1500, 10.0, seed=3)
    raw = C.pair_diffs(games, luck, 0.0)[("a", "b")]
    adj = C.pair_diffs(games, luck, 1.0)[("a", "b")]
    assert C.variance_cut(raw, adj) > 0.5
    mu, sigma, _ = adj.stats()
    model = C.win_chance(C.POINTS_PER_Z * math.sqrt(25) * mu / sigma)
    assert C.session_win_rate(adj, 25, 4000, seed=1) == pytest.approx(model, abs=0.03)


def test_fit_with_luck_weight_and_bootstrap() -> None:
    strength = {"z": 0.0, "m": 5.0, "t": 10.0}
    games, luck = _synthetic(strength, [("z", "m"), ("m", "t"), ("z", "t")], 200, 12.0, seed=5)
    r, pairs = C.fit_with_luck_weight(games, luck, "z", 25)
    assert r["z"] == pytest.approx(0.0, abs=1e-6) and 0 < r["m"] < r["t"]
    # partial luck removal leaves more noise, so the same edge rates lower than with all of it
    full = C.fit_ratings(C.pair_diffs(games, luck, 1.0), "z", 25)
    assert r["t"] < full["t"]
    ci = C.bootstrap(games, luck, "z", 25, 1.0, resamples=30)
    assert ci["t"][0] < full["t"] < ci["t"][1]
    with pytest.raises(KeyError):
        C.fit_ratings(pairs, "nobody", 25)


def test_task68b_config_and_display_floor() -> None:
    assert C.LUCK_WEIGHT == 1.0
    assert C.RANDOM_RATING < 0
    assert C.display_rating(-750.0) == 0.0
    assert C.display_rating(1489.4) == pytest.approx(1489.4)


def test_anchor_value_shifts_every_rating() -> None:
    strength = {"z": 0.0, "m": 6.0, "t": 12.0}
    games, luck = _synthetic(strength, [("z", "m"), ("m", "t")], 300, 15.0, seed=7)
    pairs = C.pair_diffs(games, luck, 1.0)
    r0 = C.fit_ratings(pairs, "z", 100)
    ra = C.fit_ratings(pairs, "z", 100, zero_value=-750.0)
    assert ra["z"] == pytest.approx(-750.0, abs=1e-6)
    for k in strength:
        assert ra[k] - r0[k] == pytest.approx(-750.0, abs=1e-6)
    ci = C.bootstrap(games, luck, "z", 100, 1.0, resamples=20, zero_value=-750.0)
    assert ci["t"][0] < ra["t"] < ci["t"][1]
