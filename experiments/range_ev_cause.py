"""Why the hint's shown EV is far from the range-EV benchmark: the tables of the "Cause"
section of docs/study-results/2026-12-10-hint-ev-range-check.md (plan Task 75).

Reads the first check's files (positions, stated, bench-main) and the rows of
`range-ev cause` (cause/cause-*.jsonl: the test copy of the hint's search with one switch
changed at a time), scores every variant against the same benchmark with the first check's
own functions (`range_ev_report.py`), and prints Markdown.

    python experiments/range_ev_cause.py runs/range_ev runs/range_ev/cause/tables.md

A variant's "shown" numbers are built as the app would show them: its moves most visited
first, the first three listed. On the positions the exact endgame answered the variants
change nothing (the search does not run there), so those keep the hint's own numbers.
"""

# ruff: noqa: E501  (Markdown table headers and the variants' descriptions read better unbroken)
from __future__ import annotations

import math
import sys
from collections.abc import Sequence
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import range_ev_report as r  # noqa: E402

NL = chr(10)

# Variant name in the cause rows, what was changed, the candidate it tests.
VARIANTS = [
    ("app", "Nothing: the copy with the app's settings (the hint as shown)", "-"),
    (
        "mover",
        "Leaf value read from the mover's side (opponents play the network's top move to the mover's next turn)",
        "(a)",
    ),
    (
        "range",
        "Layouts drawn from the history posterior (the benchmark's own distribution) instead of the belief network's",
        "(b)",
    ),
    ("range_mover", "Both of the above", "(a)+(b)"),
    ("c025", "Exploration constant 0.25 instead of 2.5 (utilities are points / 117)", "(e)"),
    ("mover_c025", "Mover's-side leaf and exploration 0.25", "(a)+(e)"),
    (
        "hist",
        "The app's own 2,048 candidate layouts weighed by the play history instead of the belief network",
        "(b)",
    ),
    (
        "hist_mover",
        "That and the mover's-side leaf (a fix the phone could afford: no walk)",
        "(a)+(b)",
    ),
    ("mover_sims1000", "Mover's-side leaf at 1,000 simulations (about today's search time)", "(a)"),
    (
        "hist_mover_sims1000",
        "History-weighted candidates and mover's-side leaf at 1,000 simulations",
        "(a)+(b)",
    ),
    ("sims1000", "1,000 simulations instead of 2,000", "(4)"),
    ("sims500", "500 simulations", "(4)"),
    ("sims250", "250 simulations", "(4)"),
]


def load_cause(folder: Path) -> dict[str, dict]:
    """Every cause row by id (any part file; the last row of an id wins)."""
    rows: dict[str, dict] = {}
    for f in sorted((folder / "cause").glob("cause-*.jsonl")):
        rows.update(r.load(f))
    # The second pass (extra-*.jsonl): more variants of the same positions, merged in.
    for f in sorted((folder / "cause").glob("extra*-*.jsonl")):
        for pid, x in r.load(f).items():
            if pid in rows and not x.get("exact"):
                rows[pid]["variants"].update(x["variants"])
                rows[pid].setdefault("s_variant", {}).update(x.get("s_variant", {}))
                rows[pid]["s_hist"] = x.get("s_hist")
    return rows


def variant_stated(stated: dict, cause: dict, name: str, field: str = "score") -> dict:
    """A stated file as the app would show variant `name`'s numbers (`field`: the move's
    average `score`, or its most-visited `line`). Positions without a cause row are left out."""
    out = {}
    for pid, s in stated.items():
        c = cause.get(pid)
        if c is None:
            continue
        if c.get("exact"):
            out[pid] = s
            continue
        if name not in c["variants"]:
            continue
        moves = c["variants"][name]
        rows = [
            {"move": m["move"], "visits": m["visits"], "score": m[field], "win_rate": m["win_rate"]}
            for m in moves
        ]
        out[pid] = {"id": pid, "exact": False, "hint": rows[:3], "judge": rows}
    return out


def net_stated(stated: dict, bench: dict, cause: dict) -> dict:
    """The network's value head, no search, shown in the hint's own order and visits (so
    the first move and the 30-visit rule are the hint's)."""
    out = {}
    for pid, s in stated.items():
        if pid not in cause or pid not in bench:
            continue
        nv = {m["move"]: m["net_value"] for m in bench[pid]["moves"]}
        conv = lambda m, nv=nv: {**m, "score": nv.get(m["move"], m["score"])}  # noqa: E731
        out[pid] = {
            **s,
            "hint": [conv(m) for m in s["hint"]],
            "judge": [conv(m) for m in s["judge"]],
        }
    return out


def row(name: str, what: str, ps: Sequence[r.Pos], base: float) -> tuple[str, r.Scores, r.Scores]:
    """One line of the cause table: error of the first move, shares (as shown and with at
    least 30 visits), points lost, and the part of the hint's squared error it removes."""
    shown = r.scores(ps, r.app_value())
    evaluated = r.scores(ps, r.app_value(r.EVALUATED_VISITS))
    e = shown.rms_top[1]
    explained = 1 - (e / base) ** 2 if base > 0 else math.nan
    line = (
        f"| {name} | {what} | {r.f2(e)} | {r.f2(shown.share_all)} | {r.f2(evaluated.share_all)} "
        f"[{r.f2(evaluated.share_all_ci[0])}, {r.f2(evaluated.share_all_ci[1])}] "
        f"| {r.f2(shown.share_listed)} | {r.f2(evaluated.share_listed)} "
        f"| {r.pct(shown.agree)} | {r.f2(shown.loss_mean)} | {base - e:+.2f} ({r.pct(explained)}) |"
    )
    return line, shown, evaluated


HEAD = (
    "| Candidate | What was changed for the test | First move's score, RMS error (net) "
    "| Share, every valued move | Share, moves with ≥ 30 visits [95 %] | Share, listed moves "
    "| Share, listed moves with ≥ 30 visits | First move is the benchmark's best | Points lost a decision "
    "| Error removed (points; share of the squared error) |\n"
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|"
)


def stage_table(sets: dict[str, list[r.Pos]], names: Sequence[str]) -> str:
    """First move's error and the 30-visit share by stage, one column pair per source."""
    head = "| Cards left | " + " | ".join(f"{n}: error | {n}: share ≥ 30" for n in names) + " |"
    lines = [head, "|---|" + "---:|---:|" * len(names)]
    bands = [("All", None)] + [(r.BANDS[b], b) for b in range(len(r.BANDS))]
    bands += [("Leading", "lead"), ("Following", "follow")]
    for label, b in bands:
        cells = []
        for n in names:
            ps = sets[n]
            if b == "lead":
                ps = [p for p in ps if p.lead]
            elif b == "follow":
                ps = [p for p in ps if not p.lead]
            elif b is not None:
                ps = [p for p in ps if p.band == b]
            s = r.scores(ps, r.app_value(r.EVALUATED_VISITS))
            cells += [r.f2(s.rms_top[1]), r.f2(s.share_all)]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    return NL.join(lines)


def visits_table(ps: Sequence[r.Pos]) -> str:
    """(d): the hint's score against its visits, every valued move."""
    buckets = [
        ("0 (shows 0.00)", 0, 0),
        ("1-29", 1, 29),
        ("30-199", 30, 199),
        ("200 and more", 200, 10**9),
    ]
    lines = [
        "| Visits | Moves | Score error (RMS, net) | Mean of shown minus benchmark "
        "| Diff error (RMS) | Share of the real diffs (moves not first) |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for label, lo, hi in buckets:
        err, se, derr, num, den = [], [], [], 0.0, 0.0
        for p in ps:
            assert p.top is not None
            for m in p.moves:
                listed_zero = m.listed is not None and m.visits == 0
                v = 0.0 if listed_zero else m.stated
                if v is None or not (lo <= m.visits <= hi):
                    continue
                err.append(v - m.bench)
                se.append(m.bench_se)
                if m is not p.top and p.top.stated is not None:
                    d = v - p.top.stated
                    derr.append(d - m.diff)
                    num += (m.diff - d) ** 2
                    den += m.diff**2
        if not err:
            continue
        rms = r.rms_net(err, se)[1]
        dr = math.sqrt(float(np.mean(np.square(derr)))) if derr else math.nan
        lines.append(
            f"| {label} | {len(err)} | {r.f2(rms)} | {np.mean(err):+.2f} | {r.f2(dr)} "
            f"| {r.f2(1 - num / den if den > 0 else math.nan)} |"
        )
    return NL.join(lines)


def scale_table(ps: Sequence[r.Pos]) -> str:
    """(e): are the shown numbers the benchmark's in other units? Slope of shown on
    benchmark (levels, and diffs between moves with at least 30 visits), and the error by
    how often 包 ends the first move's play-outs."""
    lv = [(p.top.stated, p.top.bench) for p in ps if p.top is not None and p.top.stated is not None]
    x = np.array([b for _, b in lv])
    y = np.array([a for a, _ in lv])
    d = [
        (m.stated - p.top.stated, m.diff)
        for p in ps
        if p.top is not None and p.top.stated is not None
        for m in p.moves
        if m is not p.top and m.stated is not None and m.visits >= r.EVALUATED_VISITS
    ]
    dy = np.array([a for a, _ in d])
    dx = np.array([b for _, b in d])
    slope = float(np.polyfit(x, y, 1)[0])
    dslope = float(np.sum(dx * dy) / np.sum(dx * dx))
    corr = float(np.corrcoef(x, y)[0, 1])
    dcorr = float(np.corrcoef(dx, dy)[0, 1])
    lines = [
        "| Measure | Value |",
        "|---|---:|",
        f"| Slope of the first move's shown score on its benchmark EV (1 = same units) | {slope:.2f} |",
        f"| Their correlation | {corr:.2f} |",
        f"| Slope of a shown diff on the benchmark diff, moves with ≥ 30 visits (through 0) | {dslope:.2f} |",
        f"| Their correlation | {dcorr:.2f} |",
        f"| Largest shown score, in points (the scale is 117: no clipping is reached) | {max(abs(a) for a, _ in lv):.1f} |",
    ]
    for label, lo, hi in [
        ("包 in no play-out of the first move", 0.0, 0.0),
        ("包 in under 10 %", 1e-9, 0.1),
        ("包 in 10 % or more", 0.1, 1.01),
    ]:
        sub = [
            p
            for p in ps
            if p.top is not None and lo <= p.top.bao <= hi and not (hi == 0.1 and p.top.bao >= 0.1)
        ]
        if sub:
            s = r.scores(sub, r.app_value())
            lines.append(
                f"| First move's score error, {label} ({len(sub)} positions) | {r.f2(s.rms_top[1])} |"
            )
    return NL.join(lines)


def belief_table(cause: dict, positions: dict) -> str:
    """(b): the app's layouts against the history posterior, on the app's own candidates."""
    lines = [
        "| Cards left | Positions | App's weights: effective layouts of 2,048 | History posterior: effective layouts of the same 2,048 "
        "| Overlap of the two (1 = same) | Posterior weight on the layouts carrying the app's top half | Tempering (1 = belief as is) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for label, b in [("All", None)] + [(r.BANDS[i], i) for i in range(len(r.BANDS))]:
        rows = [
            c["belief"]
            for pid, c in cause.items()
            if not c.get("exact") and c.get("belief") and (b is None or positions[pid]["band"] == b)
        ]
        if not rows:
            continue
        med = lambda k, rows=rows: float(np.median([x[k] for x in rows]))  # noqa: E731
        lines.append(
            f"| {label} | {len(rows)} | {med('belief_ess'):.0f} | {med('history_ess'):.0f} | {med('overlap'):.2f} "
            f"| {med('history_on_belief_half'):.2f} | {med('tempering'):.2f} |"
        )
    return NL.join(lines) + NL + NL + "(Medians over positions.)"


def main(folder: Path, out: Path) -> None:
    """Builds every table and writes them to `out`."""
    positions = r.load(folder / "positions.jsonl")
    stated = r.load(folder / "stated.jsonl")
    bench = r.load(folder / "bench-main.jsonl")
    cause = load_cause(folder)
    ids = {pid for pid in cause if pid in bench}
    stated = {pid: s for pid, s in stated.items() if pid in ids}
    searched = [pid for pid in ids if not cause[pid].get("exact")]
    same = sum(1 for pid in searched if cause[pid].get("app_matches_judge"))
    parts = [
        f"Positions: {len(ids)} ({len(searched)} answered by the search). "
        f"The copy with the app's settings gives the app's own numbers on {same} of {len(searched)}.",
        "",
    ]
    hint_ps = r.build(positions, stated, bench)
    base = r.scores(hint_ps, r.app_value()).rms_top[1]
    sets: dict[str, list[r.Pos]] = {"hint": hint_ps}
    lines = [HEAD]
    for name, what, cand in VARIANTS:
        ps = r.build(positions, variant_stated(stated, cause, name), bench)
        sets[name] = ps
        lines.append(row(f"{cand} {name}", what, ps, base)[0])
    for name, field, what, cand in [
        ("app", "line", "The value of each move's most-visited line instead of its average", "(c)"),
        ("mover", "line", "Mover's-side leaf, and the most-visited line's value", "(a)+(c)"),
    ]:
        ps = r.build(positions, variant_stated(stated, cause, name, field), bench)
        sets[f"{name}_line"] = ps
        lines.append(row(f"{cand} {name} line", what, ps, base)[0])
    ps = r.build(positions, net_stated(stated, bench, cause), bench)
    sets["net"] = ps
    lines.append(
        row(
            "(c) value head",
            "The network's value of the position after the move (mover's side), no search; the hint's order",
            ps,
            base,
        )[0]
    )
    parts += ["## Cause table (all positions)", "", NL.join(lines), ""]
    srch = lambda k: [p for p in sets[k] if not p.exact]  # noqa: E731
    lines = [HEAD]
    sbase = r.scores(srch("hint"), r.app_value()).rms_top[1]
    for k in [
        "app",
        "mover",
        "range",
        "range_mover",
        "hist",
        "hist_mover",
        "c025",
        "mover_c025",
        "app_line",
        "mover_line",
        "net",
    ]:
        lines.append(row(k, "", srch(k), sbase)[0])
    parts += ["## The same, positions answered by the search only", "", NL.join(lines), ""]
    parts += [
        "## By stage (moves with at least 30 visits)",
        "",
        stage_table(sets, ["hint", "mover", "range", "range_mover", "hist_mover", "net"]),
        "",
    ]
    parts += ["## (d) Score against visits (the hint as shown)", "", visits_table(hint_ps), ""]
    parts += ["## (e) Units and 包", "", scale_table(hint_ps), ""]
    parts += [
        "## (b) The app's layouts against the history posterior",
        "",
        belief_table(cause, positions),
        "",
    ]
    modes: dict[str, int] = {}
    for pid in searched:
        modes[cause[pid]["range_mode"]] = modes.get(cause[pid]["range_mode"], 0) + 1
    secs = sorted(cause[pid]["s_total"] for pid in searched)
    parts += [
        f"Posterior layouts for the search: {modes}; time a position (all variants): median "
        f"{secs[len(secs) // 2]:.1f} s, total {sum(secs) / 3600:.2f} thread-hours.",
        "",
    ]
    # Cost: each variant's search time against the app's (one thread, this PC), and the time
    # to weigh the app's 2,048 candidates by the history.
    lines = [
        "| Variant | Positions | Mean search time (s) | Against the app's search |",
        "|---|---:|---:|---:|",
    ]
    app_t = [
        cause[pid]["s_variant"]["app"]
        for pid in searched
        if "app" in cause[pid].get("s_variant", {})
    ]
    for name, _, _ in VARIANTS:
        ts = [
            cause[pid]["s_variant"][name]
            for pid in searched
            if name in cause[pid].get("s_variant", {})
        ]
        if ts and app_t:
            lines.append(
                f"| {name} | {len(ts)} | {np.mean(ts):.2f} | {np.mean(ts) / np.mean(app_t):.1f}x |"
            )
    hs = [cause[pid]["s_hist"] for pid in searched if cause[pid].get("s_hist") is not None]
    if hs:
        lines.append(
            f"| weighing the 2,048 candidates by the history (once a decision) | {len(hs)} | {np.mean(hs):.2f} | {np.mean(hs) / np.mean(app_t):.1f}x |"
        )
    parts += ["## Cost", "", NL.join(lines), ""]
    out.write_text(NL.join(parts), encoding="utf-8")
    print(NL.join(parts))


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
