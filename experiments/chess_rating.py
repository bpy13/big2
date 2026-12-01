"""Chess-style rating of the Big 2 ladder on a luck-adjusted win chance (plan Task 68).

    python experiments/chess_rating.py        # runs/p6_chess/{report.md,report.json} + the graph
    python experiments/chess_rating.py plot   # redraws docs/img/chess-rating/ladder.{svg,png}

Reads Task 40's ladder games (``runs/p6_ladder/pairs``), Task 43's games of the new expert
(``runs/p6_grading/pairs``) and Task 43's luck terms (``runs/p6_grading/luck-m16.jsonl``: 16
sampled self-play games of the hour-24 network a deal). No game is played; a few minutes on one
core. Method: :mod:`big2.teach.grading.chess`.
"""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments"))

import numpy as np  # noqa: E402
from big2.teach.grading import chess as C  # noqa: E402
from big2.teach.grading import rating as R  # noqa: E402
from grading_rating import OUT as GRADING  # noqa: E402
from grading_rating import ladder_games, read_luck  # noqa: E402

OUT = ROOT / "runs" / "p6_chess"
IMG = ROOT / "docs" / "img" / "chess-rating"
ZERO = "random"
LABELS = {
    "random": "random",
    "net-t7.07": "probe: network τ 7.07",
    "net-t4.34": "probe: network τ 4.34",
    "easy": "easy (greedy)",
    "net-t2.66": "probe: network τ 2.66",
    "medium": "medium (Q-network)",
    "hard": "hard (ISMCTS-500)",
    "expert": "old expert (ISMCTS-10,000)",
    "net-t1": "probe: network τ 1",
    "net": "hour-24 network, top move",
    "puct2000": "network + PUCT-2,000",
}
SESSIONS = (1, 10, 25, 50, 100, 150, 200)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    games = ladder_games() + ladder_games(GRADING / "pairs")
    luck = {d: r["mean"] for d, r in read_luck(GRADING / "luck-m16.jsonl").items()}
    n = C.SESSION_DEALS

    ratings, pairs = C.fit_with_luck_weight(games, luck, ZERO, n)
    weight_of = {k: None for k in pairs}
    table_beta = lambda ps: C.luck_weight(sum(ratings[x] for x in ps) / len(ps))  # noqa: E731
    pairs = C.pair_diffs(games, luck, table_beta)
    for a, b in pairs:
        weight_of[(a, b)] = C.luck_weight((ratings[a] + ratings[b]) / 2)
    ci = C.bootstrap(games, luck, ZERO, n, table_beta, resamples=100)

    raw_pairs = C.pair_diffs(games, luck, 0.0)
    full_pairs = C.pair_diffs(games, luck, 1.0)
    by_session = {}
    for s in SESSIONS:
        by_session[s] = {
            "luck_weight": C.fit_ratings(pairs, ZERO, s),
            "raw": C.fit_ratings(raw_pairs, ZERO, s),
            "full_luck": C.fit_ratings(full_pairs, ZERO, s),
        }

    # the points-a-deal rating (§5) as a secondary column
    strengths = R.fit_strengths(games, luck)
    points, c = R.to_rating(strengths, ZERO, "net")

    # checks of the normal model and the fit, per pairing
    checks = []
    for (a, b), p in sorted(pairs.items(), key=lambda kv: ratings[kv[0][0]] + ratings[kv[0][1]]):
        mu, sigma, se = p.stats()
        fitted = ratings[a] - ratings[b]
        target = C.POINTS_PER_Z * math.sqrt(n) * mu / sigma
        x = p.values()
        checks.append(
            {
                "a": a,
                "b": b,
                "deals": len(p.by_deal),
                "table_mean": (ratings[a] + ratings[b]) / 2,
                "luck_weight": weight_of[(a, b)],
                "mu": mu,
                "sigma": sigma,
                "target_gap": target,
                "target_se": C.POINTS_PER_Z * math.sqrt(n) * se / sigma,
                "fitted_gap": fitted,
                "deal_model": C.deal_expected(ratings[a], ratings[b], n),
                "deal_observed": float(np.mean((x > 0) + 0.5 * (x == 0))),
                "s10_model": C.win_chance(fitted * math.sqrt(10 / n)),
                "s10_observed": C.session_win_rate(p, 10, 2000, seed=1),
                "sN_model": C.win_chance(fitted),
                "sN_observed": C.session_win_rate(p, n, 1000, seed=2),
                "cut_full": C.variance_cut(raw_pairs[(a, b)], full_pairs[(a, b)]),
                "cut_weighted": C.variance_cut(raw_pairs[(a, b)], p),
            }
        )

    order = sorted(ratings, key=ratings.get)
    report = {
        "session_deals": n,
        "points_per_z": C.POINTS_PER_Z,
        "luck_weight": {"base": C.LUCK_WEIGHT_BASE, "slope": C.LUCK_WEIGHT_SLOPE},
        "ratings": {k: ratings[k] for k in order},
        "ci95": {k: ci.get(k) for k in order},
        "points_rating": {k: points[k] for k in order},
        "by_session": {str(s): v for s, v in by_session.items()},
        "pairs": checks,
        "games": len(games),
        "deals": len({g["deal"] for g in games}),
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    lines = [f"Session {n} deals; {len(games)} games on {report['deals']} deals.", ""]
    lines += ["| bot | rating | 95 % | points rating (§5) |", "|---|---:|---:|---:|"]
    for k in order:
        lo, hi = ci.get(k, (0.0, 0.0))
        lines.append(f"| {k} | {ratings[k]:.0f} | [{lo:.0f}, {hi:.0f}] | {points[k]:.0f} |")
    lines += ["", "| N | " + " | ".join(order) + " |", "|---" * (len(order) + 1) + "|"]
    for s in SESSIONS:
        for kind in ("luck_weight", "full_luck", "raw"):
            v = by_session[s][kind]
            lines.append(f"| {s} {kind} | " + " | ".join(f"{v[k]:.0f}" for k in order) + " |")
    lines += [
        "",
        "| pair | deals | mean R | beta | mu | sigma | target | se | fitted | deal m/o | 10 m/o"
        f" | {n} m/o | cut full | cut beta |",
        "|---" * 14 + "|",
    ]
    for ch in checks:
        lines.append(
            f"| {ch['a']}-{ch['b']} | {ch['deals']} | {ch['table_mean']:.0f} | "
            f"{ch['luck_weight']:.2f} | {ch['mu']:+.2f} | {ch['sigma']:.1f} | "
            f"{ch['target_gap']:+.0f} | {ch['target_se']:.0f} | {ch['fitted_gap']:+.0f} | "
            f"{ch['deal_model']:.3f}/{ch['deal_observed']:.3f} | "
            f"{ch['s10_model']:.3f}/{ch['s10_observed']:.3f} | "
            f"{ch['sN_model']:.3f}/{ch['sN_observed']:.3f} | {ch['cut_full']:+.2f} | "
            f"{ch['cut_weighted']:+.2f} |"
        )
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(order, ratings, ci, points)
    print("\n".join(lines))


def plot(order: list[str], ratings: dict, ci: dict, points: dict) -> None:
    """The ladder on a 0-3000 axis: an SVG drawn by hand, screenshotted to PNG (the project's
    route, ``expert_search_budget.svg_to_png``; the ``big2`` env has no matplotlib)."""
    from expert_search_budget import svg_to_png

    IMG.mkdir(parents=True, exist_ok=True)
    ink, muted, grid, mark, probe = "#1f2328", "#59636e", "#d8dee4", "#2f6fdb", "#8c959f"
    w, h, left, right, top, row = 900, 560, 30, 560, 70, 40
    x = lambda v: left + (right - left) * (v + 100) / 3300  # noqa: E731
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        'font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        f'<text x="{left}" y="30" font-size="17" fill="{ink}">Big 2 bots on the chess-style '
        "scale (95 % ranges)</text>",
        f'<text x="{left}" y="52" font-size="12" fill="{muted}">random 0; 400 points = wins '
        f"{C.SESSION_DEALS}-deal sessions 10 times in 11 on luck-adjusted points; grey = "
        "probes</text>",
    ]
    base = top + row * len(order)
    dash = ' stroke-dasharray="4 3"'
    for t in range(0, 3001, 500):
        out.append(
            f'<line x1="{x(t):.1f}" y1="{top - 10}" x2="{x(t):.1f}" y2="{base}" '
            f'stroke="{grid}" stroke-width="{1.5 if t == 1500 else 0.8}"'
            f"{dash if t == 1500 else ''}/>"
        )
        out.append(
            f'<text x="{x(t):.1f}" y="{base + 18}" font-size="12" fill="{muted}" '
            f'text-anchor="middle">{t}</text>'
        )
    for i, k in enumerate(order):
        y = top + row * i + row / 2 - 10
        lo, hi = ci.get(k) or (ratings[k], ratings[k])
        col = probe if k.startswith("net-t") else mark
        out.append(
            f'<line x1="{x(lo):.1f}" y1="{y}" x2="{x(hi):.1f}" y2="{y}" stroke="{col}" '
            'stroke-width="2" stroke-linecap="round"/>'
        )
        out.append(
            f'<circle cx="{x(ratings[k]):.1f}" cy="{y}" r="5" fill="{col}" '
            'stroke="white" stroke-width="2"/>'
        )
        out.append(
            f'<text x="{right + 20}" y="{y + 4}" font-size="13" '
            f'fill="{ink if col == mark else muted}">{LABELS.get(k, k)}  '
            f'<tspan font-weight="600">{ratings[k]:.0f}</tspan></text>'
        )
    out.append("</svg>")
    svg = IMG / "ladder.svg"
    svg.write_text("\n".join(out), encoding="utf-8")
    svg_to_png(svg, IMG / "ladder.png")


def replot() -> None:
    """Redraws the graph from ``runs/p6_chess/report.json``."""
    rep = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
    order = list(rep["ratings"])
    plot(order, rep["ratings"], rep["ci95"], rep["points_rating"])


if __name__ == "__main__":
    replot() if sys.argv[1:] == ["plot"] else main()
