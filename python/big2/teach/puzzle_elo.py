"""Puzzle Elo of a graded Big 2 decision (plan Task 44): the Elo at which a rung picks a
good-or-better answer half the time, on the play-Elo scale of the ladder.

Each option of a graded decision carries ``prior`` (the hour-24 network's probability) and
``rung_probs`` (the exact move probabilities of the temperature rungs, softmax of log prior
over temperature). The rungs with exact probabilities are the two temperature rungs plus the
raw network (``net``, temperature 0: it plays the highest-prior move). For each such rung the
probability of a good-or-better pick is the sum of the probabilities of the options whose
grade is ``best`` or ``good``; a logistic curve in Elo with a common slope through those
points gives the Elo of probability 1/2. The search rungs (easy, medium, hard, expert) have no
exact probabilities and are not sampled: the fit uses the three network rungs only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

GOOD = ("best", "good")
#: Rungs with exact probabilities and their ladder Elo (runs/p6_ladder/ladder.json).
RUNG_ELO = {"net-t4.34": 1095.6, "net-t1": 1230.0, "net": 1247.7}
#: Fitted Elo is kept inside this range (the fit extrapolates beyond the rungs).
ELO_RANGE = (700.0, 1700.0)
#: Default logistic slope per Elo point (1 logit per 60 Elo).
SLOPE = 1.0 / 60.0
EPS = 0.02


def good_probability(options: Sequence[Mapping[str, Any]], rung: str) -> float:
    """Probability that ``rung`` picks a good-or-better option among ``options``."""
    if rung == "net":  # temperature 0: the highest-prior move, first on ties
        top = max(range(len(options)), key=lambda i: (options[i]["prior"], -i))
        return 1.0 if options[top]["grade"] in GOOD else 0.0
    return float(sum(o["rung_probs"][rung] for o in options if o["grade"] in GOOD))


def logit(p: float) -> float:
    """Log odds, with ``p`` kept away from 0 and 1."""
    p = min(1 - EPS, max(EPS, p))
    return math.log(p / (1 - p))


def decision_elo(
    options: Sequence[Mapping[str, Any]],
    rungs: Mapping[str, float] = RUNG_ELO,
    slope: float = SLOPE,
) -> float:
    """The puzzle Elo of one decision: each rung's good-or-better probability gives an Elo
    at which the logistic of slope ``slope`` would read 1/2 (``elo - logit(p) / slope``); the
    mean over the rungs, kept inside :data:`ELO_RANGE`."""
    pts = [elo - logit(good_probability(options, r)) / slope for r, elo in rungs.items()]
    lo, hi = ELO_RANGE
    return round(min(hi, max(lo, sum(pts) / len(pts))), 1)


def fit_slope(
    decisions: Sequence[Sequence[Mapping[str, Any]]], rungs: Mapping[str, float] = RUNG_ELO
) -> float:
    """The common slope per Elo point: the pooled within-decision least-squares slope of the
    rungs' logits on their Elo (decisions whose probabilities are all at the clamp add
    nothing). Falls back to :data:`SLOPE` when the pooled slope is not positive."""
    names = list(rungs)
    xs = [rungs[r] for r in names]
    mx = sum(xs) / len(xs)
    num = den = 0.0
    for opts in decisions:
        ys = [logit(good_probability(opts, r)) for r in names]
        if max(ys) - min(ys) < 1e-9:
            continue
        my = sum(ys) / len(ys)
        num += sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True))
        den += sum((x - mx) ** 2 for x in xs)
    return num / den if den and num > 0 else SLOPE
