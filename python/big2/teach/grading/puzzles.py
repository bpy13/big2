"""Selection of puzzle deal-seats (plan Task 44), game-agnostic.

A deal-seat is a *deal puzzle* when the seat has enough sharp decisions (not trivial and the
second-best option loses at least the inaccuracy line) and it is one of the two sharpest seats
of its deal. Decisions are mappings with ``options`` (best first, each with ``loss``) and
``trivial`` (``"forced"``, ``"flat"`` or ``None``).
"""

from __future__ import annotations

import statistics
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

INACCURACY_LINE = 2.75


def is_sharp(decision: Mapping[str, Any], line: float = INACCURACY_LINE) -> bool:
    """Not trivial, and the second-best option loses at least ``line`` points."""
    opts = decision.get("options") or []
    return decision.get("trivial") is None and len(opts) >= 2 and opts[1]["loss"] >= line


def sharpness(decision: Mapping[str, Any]) -> float:
    """How much a wrong second choice costs: the second-best option's loss."""
    return float(decision["options"][1]["loss"])


def deal_elo(sharp_elos: Sequence[float]) -> float:
    """The deal's Elo: the median of its sharp decisions' Elo."""
    return round(statistics.median(sharp_elos), 1)


def headline(sharp: Sequence[Mapping[str, Any]]) -> tuple[str, list[str]]:
    """``(headline theme, themes)``: the sharpest decision's theme first, then the others in
    order of sharpness, each once."""
    ordered = sorted(sharp, key=sharpness, reverse=True)
    themes = list(dict.fromkeys(d["theme"] for d in ordered))
    return themes[0], themes


def keep_top_seats(
    seats: Iterable[Mapping[str, Any]], per_deal: int = 2
) -> list[Mapping[str, Any]]:
    """At most ``per_deal`` seats of each ``(band, deal_id)``: most sharp decisions first,
    then larger summed sharpness; the result keeps the input order."""
    seats = list(seats)
    by: dict[tuple[Any, Any], list[Mapping[str, Any]]] = {}
    for s in seats:
        by.setdefault((s["band"], s["deal_id"]), []).append(s)
    keep: set[int] = set()
    for group in by.values():
        group.sort(key=lambda s: (-s["sharp"], -s.get("sharp_total", 0.0), s["seat"]))
        keep.update(id(s) for s in group[:per_deal])
    return [s for s in seats if id(s) in keep]


def count_shortfalls(
    puzzles: Iterable[Mapping[str, Any]],
    bands: Sequence[str],
    themes: Sequence[str],
    per_band: int = 150,
    per_theme: int = 30,
) -> dict[str, Any]:
    """Counts per band and per headline theme, and where the bars are missed."""
    ps = list(puzzles)
    band_n = Counter(p["band"] for p in ps)
    theme_n = Counter(p["themes"][0] for p in ps)
    return {
        "total": len(ps),
        "bands": {b: band_n.get(b, 0) for b in bands},
        "themes": dict(sorted(theme_n.items(), key=lambda kv: -kv[1])),
        "bands_short": {
            b: per_band - band_n.get(b, 0) for b in bands if band_n.get(b, 0) < per_band
        },
        "themes_short": {
            t: per_theme - theme_n.get(t, 0) for t in themes if theme_n.get(t, 0) < per_theme
        },
    }
