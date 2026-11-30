"""Deal-seat selection (plan Task 44)."""

from __future__ import annotations

from big2.teach.grading import puzzles as P


def dec(loss2: float, trivial: str | None = None, theme: str = "skill.a") -> dict:
    return {"trivial": trivial, "theme": theme, "options": [{"loss": 0.0}, {"loss": loss2}]}


def test_sharp_needs_a_clear_second_best() -> None:
    assert P.is_sharp(dec(3.0))
    assert not P.is_sharp(dec(2.0))
    assert not P.is_sharp(dec(9.0, "flat"))
    assert not P.is_sharp({"trivial": "forced"})


def test_headline_is_the_sharpest_decisions_theme() -> None:
    sharp = [dec(3.0, theme="skill.a"), dec(8.0, theme="skill.b"), dec(5, theme="skill.a")]
    h, themes = P.headline(sharp)
    assert h == "skill.b"
    assert themes == ["skill.b", "skill.a"]


def test_two_seats_a_deal_most_sharp_first() -> None:
    seats = [
        {"band": "x", "deal_id": 1, "seat": s, "sharp": n} for s, n in enumerate([3, 5, 4, 3])
    ] + [{"band": "x", "deal_id": 2, "seat": 0, "sharp": 3}]
    kept = P.keep_top_seats(seats)
    assert [(s["deal_id"], s["seat"]) for s in kept] == [(1, 1), (1, 2), (2, 0)]


def test_deal_elo_is_the_median() -> None:
    assert P.deal_elo([1000, 1200, 1500]) == 1200.0


def test_shortfalls() -> None:
    ps = [{"band": "a", "themes": ["t1"]}] * 3
    c = P.count_shortfalls(ps, ["a", "b"], ["t1", "t2"], per_band=2, per_theme=2)
    assert c["bands_short"] == {"b": 2}
    assert c["themes_short"] == {"t2": 2}
