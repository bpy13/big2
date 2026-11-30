"""Puzzle Elo of a decision (plan Task 44)."""

from __future__ import annotations

from big2.teach import puzzle_elo as pe


def opts(good_t434: float, good_t1: float, net_good: bool) -> list[dict]:
    return [
        {
            "grade": "best",
            "prior": 0.5 if net_good else 0.1,
            "rung_probs": {"net-t4.34": good_t434, "net-t1": good_t1},
        },
        {
            "grade": "blunder",
            "prior": 0.1 if net_good else 0.5,
            "rung_probs": {"net-t4.34": 1 - good_t434, "net-t1": 1 - good_t1},
        },
    ]


def test_net_rung_plays_the_top_prior() -> None:
    assert pe.good_probability(opts(0.4, 0.7, True), "net") == 1.0
    assert pe.good_probability(opts(0.4, 0.7, False), "net") == 0.0
    assert pe.good_probability(opts(0.4, 0.7, True), "net-t1") == 0.7


def test_harder_decisions_get_higher_elo() -> None:
    easy = pe.decision_elo(opts(0.8, 0.95, True))
    hard = pe.decision_elo(opts(0.1, 0.2, False))
    assert hard > easy
    lo, hi = pe.ELO_RANGE
    assert lo <= easy <= hi and lo <= hard <= hi


def test_half_probability_everywhere_gives_the_rung_mean() -> None:
    o = [
        {"grade": "best", "prior": 0.5, "rung_probs": {"net-t4.34": 0.5, "net-t1": 0.5}},
        {"grade": "mistake", "prior": 0.4, "rung_probs": {"net-t4.34": 0.5, "net-t1": 0.5}},
    ]
    rungs = {"net-t4.34": 1000.0, "net-t1": 1200.0}
    assert pe.decision_elo(o, rungs) == 1100.0


def test_fit_slope_positive_and_defaults() -> None:
    assert pe.fit_slope([]) == pe.SLOPE
    assert pe.fit_slope([opts(0.3, 0.6, True), opts(0.2, 0.5, True)]) > 0
