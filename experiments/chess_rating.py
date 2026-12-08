"""Chess-style rating of the Big 2 ladder on a luck-adjusted win chance (plan Tasks 68, 68b).

    python experiments/chess_rating.py        # runs/p6_chess/refit/{report.md,report.json} + graph
    python experiments/chess_rating.py plot   # redraws docs/img/chess-rating/ladder.{svg,png}

Reads Task 40's ladder games (``runs/p6_ladder/pairs``), Task 43's games of the new expert
(``runs/p6_grading/pairs``) and Task 43's luck terms (``runs/p6_grading/luck-m16.jsonl``: 16
sampled self-play games of the hour-24 network a deal). No game is played; a few minutes on one
core. Method: :mod:`big2.teach.grading.chess`.

Task 68b's config: the whole luck term at every table, random pinned at ``C.RANDOM_RATING``,
``C.SESSION_DEALS`` deals a session, the best bot not pinned. Task 68's ratings (random 0, luck
weight by table rating, 150 deals; ``runs/p6_chess/report.json``) are kept as a secondary column.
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

OUT68 = ROOT / "runs" / "p6_chess"
OUT = OUT68 / "refit"
IMG = ROOT / "docs" / "img" / "chess-rating"
ZERO = "random"
BEST = "puct2000"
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
# The two settings put to the owner (plan Task 68b): (a) `medium` near 1500, (b) `easy` near 1500;
# both with the best bot near 3000. (b) is the config in chess.py (the owner, 2026-12-02).
OPTIONS = {
    "a": {"random": -2000.0, "session": 470, "near_1500": "medium"},
    "b": {"random": C.RANDOM_RATING, "session": C.SESSION_DEALS, "near_1500": "easy"},
}
SESSIONS = (1, 10, 50, 150, 265, 470, 1000)


def ratings_for(per_deal: dict[str, float], random: float, session: int) -> dict[str, float]:
    """Ratings under an anchor and session length from the one-deal fit (random at 0): every
    gap scales by ``sqrt(session)``, then random moves to ``random``."""
    s = math.sqrt(session)
    return {k: random + v * s for k, v in per_deal.items()}


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    games = ladder_games() + ladder_games(GRADING / "pairs")
    luck = {d: r["mean"] for d, r in read_luck(GRADING / "luck-m16.jsonl").items()}
    n, anchor = C.SESSION_DEALS, C.RANDOM_RATING

    pairs = C.pair_diffs(games, luck, C.LUCK_WEIGHT)
    raw_pairs = C.pair_diffs(games, luck, 0.0)
    ratings = C.fit_ratings(pairs, ZERO, n, anchor)
    per_deal = C.fit_ratings(pairs, ZERO, 1)
    ci = C.bootstrap(games, luck, ZERO, n, C.LUCK_WEIGHT, resamples=100, zero_value=anchor)

    # what the knobs give: the session that puts the best bot at exactly 3000 for each anchor,
    # and each option's ladder with its 95 % ranges (ranges scale like the ratings)
    exact = {
        a: ((3000 - a) / per_deal[BEST]) ** 2 for a in (-2500.0, -2000.0, -1500.0, -1000.0, -750.0)
    }
    options = {}
    for key, o in OPTIONS.items():
        r = ratings_for(per_deal, o["random"], o["session"])
        f = math.sqrt(o["session"] / n)
        lo_hi = {
            k: (o["random"] + (lo - anchor) * f, o["random"] + (hi - anchor) * f)
            for k, (lo, hi) in ci.items()
        }
        options[key] = {**o, "ratings": r, "ci95": lo_hi}
    by_session = {s: ratings_for(per_deal, anchor, s) for s in SESSIONS}

    # what a gap means: per deal, per 150-deal session, per session of the config
    meaning = {}
    for key, o in OPTIONS.items():
        meaning[key] = {
            str(gap): {
                "deal": C.deal_expected(gap, 0, o["session"]),
                "150 deals": C.deal_expected(gap, 0, o["session"] / 150),
                "session": C.win_chance(gap),
            }
            for gap in (100, 200, 400, 800)
        }

    # Task 68's ratings (secondary column) and the points-a-deal rating (§5)
    old = json.loads((OUT68 / "report.json").read_text(encoding="utf-8"))["ratings"]
    strengths = R.fit_strengths(games, luck)
    points, _ = R.to_rating(strengths, ZERO, "net")

    checks = []
    for (a, b), p in sorted(pairs.items(), key=lambda kv: ratings[kv[0][0]] + ratings[kv[0][1]]):
        mu, sigma, se = p.stats()
        fitted = ratings[a] - ratings[b]
        x = p.values()
        checks.append(
            {
                "a": a,
                "b": b,
                "deals": len(p.by_deal),
                "table_mean": (ratings[a] + ratings[b]) / 2,
                "mu": mu,
                "sigma": sigma,
                "target_gap": C.POINTS_PER_Z * math.sqrt(n) * mu / sigma,
                "target_se": C.POINTS_PER_Z * math.sqrt(n) * se / sigma,
                "fitted_gap": fitted,
                "deal_model": C.deal_expected(ratings[a], ratings[b], n),
                "deal_observed": float(np.mean((x > 0) + 0.5 * (x == 0))),
                "s150_model": C.win_chance(fitted * math.sqrt(150 / n)),
                "s150_observed": C.session_win_rate(p, 150, 1000, seed=1),
                "sN_model": C.win_chance(fitted),
                "sN_observed": C.session_win_rate(p, n, 1000, seed=2),
                "cut_full": C.variance_cut(raw_pairs[(a, b)], p),
            }
        )

    order = sorted(ratings, key=ratings.get)
    report = {
        "session_deals": n,
        "random_rating": anchor,
        "luck_weight": C.LUCK_WEIGHT,
        "points_per_z": C.POINTS_PER_Z,
        "ratings": {k: ratings[k] for k in order},
        "display": {k: C.display_rating(ratings[k]) for k in order},
        "ci95": {k: ci.get(k) for k in order},
        "per_deal_fit": {k: per_deal[k] for k in order},
        "session_for_best_3000": exact,
        "options": options,
        "gap_meaning": meaning,
        "task68_ratings": {k: old.get(k) for k in order},
        "points_rating": {k: points[k] for k in order},
        "by_session": {str(s): v for s, v in by_session.items()},
        "pairs": checks,
        "games": len(games),
        "deals": len({g["deal"] for g in games}),
    }
    (OUT / "report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")

    lines = [
        f"Session {n} deals, random {anchor:.0f}, luck weight {C.LUCK_WEIGHT}; {len(games)} games"
        f" on {report['deals']} deals.",
        "",
        "| bot | (a) rating | 95 % | (b) rating | 95 % | Task 68 | points (§5) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for k in order:
        ra, rb = options["a"], options["b"]
        la, ha = ra["ci95"].get(k, (ra["ratings"][k],) * 2)
        lb, hb = rb["ci95"].get(k, (rb["ratings"][k],) * 2)
        lines.append(
            f"| {k} | {ra['ratings'][k]:.0f} | [{la:.0f}, {ha:.0f}] | {rb['ratings'][k]:.0f} | "
            f"[{lb:.0f}, {hb:.0f}] | {old.get(k, float('nan')):.0f} | {points[k]:.0f} |"
        )
    lines += ["", "Session for the best bot at 3000, by random's anchor:", ""]
    lines += [f"- random {a:.0f}: {s:.0f} deals" for a, s in exact.items()]
    lines += [
        "",
        "| gap | option | per deal | per 150 deals | per session |",
        "|---|---|---:|---:|---:|",
    ]
    for key, m in meaning.items():
        for gap, v in m.items():
            lines.append(
                f"| {gap} | ({key}) | {v['deal']:.3f} | {v['150 deals']:.3f} | {v['session']:.3f} |"
            )
    lines += ["", "| N | " + " | ".join(order) + " |", "|---" * (len(order) + 1) + "|"]
    for s in SESSIONS:
        v = by_session[s]
        lines.append(f"| {s} | " + " | ".join(f"{v[k]:.0f}" for k in order) + " |")
    lines += [
        "",
        "| pair | deals | mean R | mu | sigma | target | se | fitted | deal m/o | 150 m/o"
        f" | {n} m/o | cut |",
        "|---" * 12 + "|",
    ]
    for ch in checks:
        lines.append(
            f"| {ch['a']}-{ch['b']} | {ch['deals']} | {ch['table_mean']:.0f} | "
            f"{ch['mu']:+.2f} | {ch['sigma']:.1f} | {ch['target_gap']:+.0f} | "
            f"{ch['target_se']:.0f} | {ch['fitted_gap']:+.0f} | "
            f"{ch['deal_model']:.3f}/{ch['deal_observed']:.3f} | "
            f"{ch['s150_model']:.3f}/{ch['s150_observed']:.3f} | "
            f"{ch['sN_model']:.3f}/{ch['sN_observed']:.3f} | {ch['cut_full']:+.2f} |"
        )
    (OUT / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    plot(order, ratings, ci)
    print("\n".join(lines))


def plot(order: list[str], ratings: dict, ci: dict) -> None:
    """The ladder from below random to 3,500, the display floor at 0 shaded: an SVG drawn by hand,
    screenshotted to PNG (the project's route, ``expert_search_budget.svg_to_png``; the ``big2``
    env has no matplotlib)."""
    from expert_search_budget import svg_to_png

    IMG.mkdir(parents=True, exist_ok=True)
    ink, muted, grid, mark, probe = "#1f2328", "#59636e", "#d8dee4", "#2f6fdb", "#8c959f"
    w, h, left, right, top, row = 900, 560, 30, 560, 70, 40
    lo_ax, hi_ax = min(-1100, min(ratings.values()) - 300), 3500
    x = lambda v: left + (right - left) * (v - lo_ax) / (hi_ax - lo_ax)  # noqa: E731
    out = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" '
        'font-family="Segoe UI, Arial, sans-serif">',
        f'<rect width="{w}" height="{h}" fill="white"/>',
        f'<text x="{left}" y="30" font-size="17" fill="{ink}">Big 2 bots on the chess-style '
        "scale (95 % ranges)</text>",
        f'<text x="{left}" y="52" font-size="12" fill="{muted}">random {C.RANDOM_RATING:.0f}; '
        f"400 points = wins {C.SESSION_DEALS}-deal sessions 10 times in 11 on luck-adjusted "
        "points; shaded = shown as 0; grey = probes</text>",
    ]
    base = top + row * len(order)
    out.append(
        f'<rect x="{x(lo_ax):.1f}" y="{top - 10}" width="{x(0) - x(lo_ax):.1f}" '
        f'height="{base - top + 10}" fill="#f3f4f6"/>'
    )
    dash = ' stroke-dasharray="4 3"'
    for t in range(-500 * int(-lo_ax // 500), 3001, 500):
        out.append(
            f'<line x1="{x(t):.1f}" y1="{top - 10}" x2="{x(t):.1f}" y2="{base}" '
            f'stroke="{grid}" stroke-width="{1.5 if t in (0, 1500) else 0.8}"'
            f"{dash if t == 1500 else ''}/>"
        )
        if t % 1000 == 0 or t == 1500:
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
    """Redraws the graph from ``runs/p6_chess/refit/report.json``."""
    rep = json.loads((OUT / "report.json").read_text(encoding="utf-8"))
    order = list(rep["ratings"])
    plot(order, rep["ratings"], rep["ci95"])


if __name__ == "__main__":
    replot() if sys.argv[1:] == ["plot"] else main()
