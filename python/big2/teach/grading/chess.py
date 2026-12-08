"""Chess-style rating on a luck-adjusted win chance (plan Tasks 68, 68b), game-agnostic.

One config for every game (Big 2, Dou Dizhu, 13 cards, mahjong):

* **Adjusted result.** A seat's adjusted score on one deal is its score minus ``beta`` times its
  luck (the deal's expected score for that seat when the game's reference bot plays every
  seat; :mod:`big2.teach.grading.rating`). ``beta`` is the *luck weight*: the config uses
  ``LUCK_WEIGHT = 1`` (the whole luck term) at every table (the owner, 2026-12-02: "subtract as
  much luck as possible. It's fine for weaker tables to be noisier"). Task 68's rule
  :func:`luck_weight` (less weight at weak tables) stays for comparison.
* **Win.** Seat ``i`` beats seat ``j`` (any two seats of one table) over a *session* of
  ``SESSION_DEALS`` deals if its summed adjusted score is higher. The two players' adjusted
  difference on one deal has mean ``mu`` and SD ``sigma``; over ``N`` deals the session
  difference is close to normal, so the session win chance is ``Phi(sqrt(N) * mu / sigma)``.
* **Scale.** Elo's original normal model: ``R_a - R_b = (400 / Z10) * z`` with ``z`` the
  session win chance's normal quantile and ``Z10 = Phi^-1(10/11)``, so a 400-point gap is a
  10 : 1 favourite (91 %), as in chess; 200 points is 74.8 % (chess's logistic table: 76 %).
  Random play is pinned at ``RANDOM_RATING`` (negative) in every game; the best bot is not
  pinned. Ratings may be negative; the app shows :func:`display_rating`, never below 0.
  Ratings are fitted by weighted least squares over every pairing that was played
  (:func:`fit_ratings`), so weak and strong bots are chained through the probes between them;
  no pairing's win chance is estimated from win counts, so none saturates near 100 %.
* **Per deal** (the app's gain/loss, :func:`deal_expected` and :func:`deal_update`): one deal
  is a session of 1, so the same gap means ``Phi(Z10 * gap / (400 * sqrt(N)))``; the step
  ``K / sqrt(N)`` a deal makes ``N`` deals move a rating like one chess game with ``K``.

Ratings scale with ``sqrt(N)``: a longer session spreads every rating apart by the same factor.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from statistics import NormalDist
from typing import Any

import numpy as np

Game = Mapping[str, Any]
Luck = Mapping[Any, Sequence[float]]

_N = NormalDist()

Z10 = _N.inv_cdf(10 / 11)
"""Normal quantile of a 10 : 1 favourite (1.335)."""

POINTS_PER_Z = 400.0 / Z10
"""Rating points per unit of the session win chance's normal quantile (299.6)."""

SESSION_DEALS = 265
"""Deals in a session (the shared config, Task 68b): with :data:`RANDOM_RATING` it puts Big 2's
`easy` bot near 1500 and its best bot (network + PUCT-2,000) near 3000 (the owner, 2026-12-02:
"just pick b for now"; to be checked again once real players have ratings)."""

RANDOM_RATING = -750.0
"""Rating of uniform random play in every game (the shared anchor, Task 68b)."""

LUCK_WEIGHT = 1.0
"""Share of the reference bot's luck term subtracted at every table (Task 68b)."""

LUCK_WEIGHT_BASE = 0.25
"""Task 68's rule (secondary): luck weight of a table whose mean rating is 0 (random players)."""

LUCK_WEIGHT_SLOPE = 1 / 4000
"""Task 68's rule (secondary): weight added per rating point of the table's mean (1 at 3000)."""


def luck_weight(
    mean_rating: float, base: float = LUCK_WEIGHT_BASE, slope: float = LUCK_WEIGHT_SLOPE
) -> float:
    """The share of the reference bot's luck term to subtract at a table of this mean rating,
    ``min(1, max(base, base + slope * mean_rating))``."""
    return float(min(1.0, max(base, base + slope * mean_rating)))


def display_rating(rating: float) -> float:
    """The rating the app shows: ``max(0, rating)`` (the rating itself may be negative)."""
    return max(0.0, float(rating))


def win_chance(gap: float) -> float:
    """Chance that the higher-rated side wins a session, for a rating gap ``gap``."""
    return _N.cdf(gap / POINTS_PER_Z)


def gap_for(chance: float) -> float:
    """The rating gap that gives this session win chance."""
    return POINTS_PER_Z * _N.inv_cdf(chance)


def deal_expected(rating: float, opponent: float, session: int = SESSION_DEALS) -> float:
    """The chance that a seat of ``rating`` finishes one deal ahead of a seat of ``opponent`` on
    adjusted score (draws half), under the session model."""
    return _N.cdf((rating - opponent) / (POINTS_PER_Z * math.sqrt(session)))


def deal_update(
    rating: float,
    results: Sequence[tuple[float, float]],
    k: float = 20.0,
    session: int = SESSION_DEALS,
) -> float:
    """A player's rating after one deal. ``results`` holds ``(opponent rating, result)`` for each
    other seat, result 1 / 0.5 / 0 if the player's adjusted score was higher / equal / lower.
    The step ``k / sqrt(session)`` a deal moves the rating over ``session`` deals about as
    much as one chess game with ``k`` does."""
    step = k / math.sqrt(session)
    return rating + step * sum(s - deal_expected(rating, o, session) for o, s in results)


def adjusted_scores(scores: Sequence[float], luck: Sequence[float], beta: float) -> list[float]:
    """Each seat's score minus ``beta`` times its luck."""
    return [float(s) - beta * float(lk) for s, lk in zip(scores, luck, strict=True)]


@dataclass
class PairDiffs:
    """Adjusted differences of every seat pair of two names, ``a < b``: one value per (game, seat
    of ``a``, seat of ``b``), grouped by deal so a bootstrap moves a deal's games together."""

    a: str
    b: str
    by_deal: dict[Any, list[float]]

    def values(self) -> np.ndarray:
        return np.array([x for v in self.by_deal.values() for x in v])

    def stats(self) -> tuple[float, float, float]:
        """``(mu, sigma, se_mu)``: mean and SD of one seat pair's difference on one deal, and
        the standard error of the mean from the per-deal means (deals are independent)."""
        x = self.values()
        per_deal = np.array([np.mean(v) for v in self.by_deal.values()])
        se = (
            float(per_deal.std(ddof=1) / math.sqrt(len(per_deal)))
            if len(per_deal) > 1
            else math.inf
        )
        return float(x.mean()), float(x.std(ddof=1)), se


def pair_diffs(
    games: Iterable[Game],
    luck: Luck,
    beta: Callable[[Sequence[str]], float] | float = 1.0,
) -> dict[tuple[str, str], PairDiffs]:
    """The adjusted differences of every pairing in ``games`` (games without a luck estimate are
    skipped). ``beta`` is a luck weight, or a function of the table's player names giving one."""
    out: dict[tuple[str, str], PairDiffs] = {}
    for g in games:
        lk = luck.get(g["deal"])
        if lk is None:
            continue
        players = list(g["players"])
        w = beta(players) if callable(beta) else float(beta)
        adj = adjusted_scores(g["scores"], lk, w)
        for i in range(len(players)):
            for j in range(len(players)):
                if players[i] < players[j]:
                    key = (players[i], players[j])
                    if key not in out:
                        out[key] = PairDiffs(key[0], key[1], {})
                    out[key].by_deal.setdefault(g["deal"], []).append(adj[i] - adj[j])
    return out


def fit_ratings(
    pairs: Mapping[tuple[str, str], PairDiffs],
    zero: str,
    session: int = SESSION_DEALS,
    zero_value: float = 0.0,
) -> dict[str, float]:
    """Ratings by weighted least squares: for each pairing, ``R_a - R_b`` should equal
    ``POINTS_PER_Z * sqrt(session) * mu / sigma``, weighted by the inverse variance of that
    target (``se_mu / sigma`` per deal). ``zero`` is pinned at ``zero_value``."""
    names = sorted({n for k in pairs for n in k})
    if zero not in names:
        raise KeyError(f"{zero!r} played no game")
    idx = {n: i for i, n in enumerate(names)}
    rows, y, w = [], [], []
    scale = POINTS_PER_Z * math.sqrt(session)
    for (a, b), p in pairs.items():
        mu, sigma, se = p.stats()
        if not math.isfinite(se) or sigma <= 0:
            continue
        row = np.zeros(len(names))
        row[idx[a]], row[idx[b]] = 1.0, -1.0
        rows.append(row)
        y.append(scale * mu / sigma)
        w.append(1.0 / max(scale * se / sigma, 1e-9) ** 2)
    # pin zero with one heavy row
    row = np.zeros(len(names))
    row[idx[zero]] = 1.0
    rows.append(row)
    y.append(float(zero_value))
    w.append(max(w, default=1.0) * 1e6)
    sw = np.sqrt(np.array(w))
    sol, *_ = np.linalg.lstsq(np.array(rows) * sw[:, None], np.array(y) * sw, rcond=None)
    return {n: float(sol[idx[n]]) for n in names}


def fit_with_luck_weight(
    games: Sequence[Game],
    luck: Luck,
    zero: str,
    session: int = SESSION_DEALS,
    weight: Callable[[float], float] = luck_weight,
    start: Mapping[str, float] | None = None,
    rounds: int = 4,
) -> tuple[dict[str, float], dict[tuple[str, str], PairDiffs]]:
    """Ratings with the luck weight set from each table's mean rating, iterated: start from
    ``start`` (default: every name at 1500), fit, recompute the weights, refit."""
    ratings = dict(start) if start else {n: 1500.0 for g in games for n in g["players"]}
    pairs: dict[tuple[str, str], PairDiffs] = {}
    for _ in range(rounds):
        r = ratings

        def beta(ps: Sequence[str], r: dict[str, float] = r) -> float:
            return weight(sum(r.get(n, 1500.0) for n in ps) / len(ps))

        pairs = pair_diffs(games, luck, beta)
        ratings = fit_ratings(pairs, zero, session)
    return ratings, pairs


def bootstrap(
    games: Sequence[Game],
    luck: Luck,
    zero: str,
    session: int = SESSION_DEALS,
    beta: Callable[[Sequence[str]], float] | float = 1.0,
    resamples: int = 200,
    seed: int = 0,
    zero_value: float = 0.0,
) -> dict[str, tuple[float, float]]:
    """95 % percentile ranges of every rating by a bootstrap over deals (a deal's games move
    together), with the luck weight held as given."""
    by_deal: dict[Any, list[Game]] = {}
    for g in games:
        if g["deal"] in luck:
            by_deal.setdefault(g["deal"], []).append(g)
    deals = list(by_deal)
    rng = np.random.default_rng(seed)
    samples: dict[str, list[float]] = {}
    for _ in range(resamples):
        pick = rng.integers(0, len(deals), len(deals))
        gs: list[Game] = []
        for n, k in enumerate(pick):
            # a deal drawn twice gets a fresh id so its copies count as two deals
            gs.extend({**g, "deal": (deals[k], n)} for g in by_deal[deals[k]])
        lk = {(deals[k], n): luck[deals[k]] for n, k in enumerate(pick)}
        try:
            r = fit_ratings(pair_diffs(gs, lk, beta), zero, session, zero_value)
        except KeyError:
            continue
        for name, v in r.items():
            samples.setdefault(name, []).append(v)
    return {
        n: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for n, v in samples.items()
    }


def session_win_rate(p: PairDiffs, session: int, sessions: int = 2000, seed: int = 0) -> float:
    """Observed share of sessions ``a`` wins (draws half) when ``session`` deals are drawn with
    replacement from the pairing's deals and one seat pair of one game is taken per deal: the
    check on the normal model."""
    rng = np.random.default_rng(seed)
    deals = list(p.by_deal.values())
    width = max(len(v) for v in deals)
    vals = np.zeros((len(deals), width))
    counts = np.array([len(v) for v in deals])
    for i, v in enumerate(deals):
        vals[i, : len(v)] = v
    k = rng.integers(0, len(deals), (sessions, session))
    j = (rng.random((sessions, session)) * counts[k]).astype(int)
    tot = vals[k, j].sum(axis=1)
    return float(np.mean((tot > 0) + 0.5 * (tot == 0)))


def variance_cut(p_raw: PairDiffs, p_adj: PairDiffs) -> float:
    """``1 - Var(adjusted difference) / Var(raw difference)`` of one pairing."""
    return 1.0 - float(np.var(p_adj.values())) / float(np.var(p_raw.values()))


__all__ = [
    "LUCK_WEIGHT",
    "LUCK_WEIGHT_BASE",
    "LUCK_WEIGHT_SLOPE",
    "POINTS_PER_Z",
    "RANDOM_RATING",
    "SESSION_DEALS",
    "Z10",
    "PairDiffs",
    "adjusted_scores",
    "bootstrap",
    "deal_expected",
    "deal_update",
    "display_rating",
    "fit_ratings",
    "fit_with_luck_weight",
    "gap_for",
    "luck_weight",
    "pair_diffs",
    "session_win_rate",
    "variance_cut",
    "win_chance",
]
