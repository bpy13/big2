"""Task 76's gate: the hint's shown score before and after the fix, against the range-EV benchmark.

    python experiments/range_ev_fix_report.py <dir> <out.md> [positions bench before after]

Reads, in `<dir>`, the positions, one benchmark file and two `range-ev stated` files (before
and after the fix; defaults positions.jsonl, bench-main.jsonl, stated-before.jsonl,
stated.jsonl), and prints the gate table (before, after, target, 95 % interval) and the
share by stage. Scores as in experiments/range_ev_report.py. A position whose new first
move the benchmark did not value (its menu was built from the old hint) is left out of both
columns, and counted.
"""

from __future__ import annotations

import sys
from pathlib import Path

from range_ev_report import (
    BANDS,
    EVALUATED_VISITS,
    Pos,
    app_value,
    build,
    f2,
    load,
    net_value,
    pct,
    scores,
)

NL = chr(10)


def benched_top(stated: dict, bench: dict) -> set[str]:
    """Ids whose hint's first move the benchmark valued."""
    out = set()
    for pid, s in stated.items():
        b = bench.get(pid)
        if b is not None and s["hint"][0]["move"] in {m["move"] for m in b["moves"]}:
            out.add(pid)
    return out


def few_listed(ps: list[Pos]) -> int:
    """Listed moves (not first) whose shown score rests on fewer than 30 visits."""
    return sum(
        1 for p in ps for m in p.moves if m.listed not in (None, 0) and m.visits < EVALUATED_VISITS
    )


def gate(before: list[Pos], after: list[Pos]) -> str:
    """The gate table."""
    serious = app_value(EVALUATED_VISITS)
    b, a, v = scores(before, serious), scores(after, serious), scores(after, net_value)
    lines = [
        "| Measure | Before | After [95 %] | Value head alone | Target |",
        "|---|---:|---:|---:|---|",
        f"| Positions | {b.n} | {a.n} | {v.n} | |",
        f"| First move's score error, RMS (net of the benchmark's own) | {f2(b.rms_top[1])} "
        f"| {f2(a.rms_top[1])} | {f2(v.rms_top[1])} | at most 4.7 |",
        f"| Share, every move with 30 or more visits | {f2(b.share_all)} "
        f"| {f2(a.share_all)} [{f2(a.share_all_ci[0])}, {f2(a.share_all_ci[1])}] "
        f"| {f2(v.share_all)} | at least 0.70 |",
        f"| Share, the hint's listed moves with 30 or more visits | {f2(b.share_listed)} "
        f"| {f2(a.share_listed)} [{f2(a.share_listed_ci[0])}, {f2(a.share_listed_ci[1])}] "
        f"| – | at least 0.60 |",
        f"| Listed moves (not first) shown from fewer than 30 visits | {few_listed(before)} "
        f"| {few_listed(after)} | – | 0 (score hiding: waits on the owner) |",
        f"| First move is the benchmark's best | {pct(b.agree)} | {pct(a.agree)} | – "
        f"| at least 69 % |",
        f"| Points lost a decision | {f2(b.loss_mean)} | {f2(a.loss_mean)} | – | at most 0.55 |",
        f"| Bias of the first move's score | {b.bias_top[0]:+.2f} ± {f2(b.bias_top[1])} "
        f"| {a.bias_top[0]:+.2f} ± {f2(a.bias_top[1])} | – | within ±0.5 |",
    ]
    return NL.join(lines)


def by_band(before: list[Pos], after: list[Pos]) -> str:
    """First move's error and the share on serious moves, by cards left."""
    serious = app_value(EVALUATED_VISITS)
    lines = [
        "| Cards left | n | Before: error | After: error | Before: share | After: share [95 %] |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i, name in enumerate(BANDS):
        pb = [p for p in before if p.band == i]
        pa = [p for p in after if p.band == i]
        if not pa:
            continue
        b, a = scores(pb, serious), scores(pa, serious)
        lines.append(
            f"| {name} | {a.n} | {f2(b.rms_top[1])} | {f2(a.rms_top[1])} | {f2(b.share_all)} "
            f"| {f2(a.share_all)} [{f2(a.share_all_ci[0])}, {f2(a.share_all_ci[1])}] |"
        )
    return NL.join(lines)


def main(folder: Path, names: list[str]) -> None:
    """Prints the report for the files in `folder`."""
    pos_n, bench_n, before_n, after_n = names
    positions = load(folder / pos_n)
    bench = load(folder / bench_n)
    sb, sa = load(folder / before_n), load(folder / after_n)
    keep = benched_top(sb, bench) & benched_top(sa, bench)
    dropped = len(set(sa) & set(bench)) - len(keep)
    before = build(positions, {k: sb[k] for k in keep}, bench)
    after = build(positions, {k: sa[k] for k in keep}, bench)
    print(f"Positions scored: {len(keep)} ({dropped} left out: the new first move unvalued).")
    print()
    print(gate(before, after))
    print()
    print(by_band(before, after))
    # No time line: `hint_s` from runs made at different hours are not comparable
    # (docs/known-issues.md); time the two builds side by side instead.


if __name__ == "__main__":
    rest = sys.argv[3:] or [
        "positions.jsonl",
        "bench-main.jsonl",
        "stated-before.jsonl",
        "stated.jsonl",
    ]
    if len(sys.argv) > 2:
        sys.stdout = open(sys.argv[2], "w", encoding="utf-8")  # noqa: SIM115
    main(Path(sys.argv[1]), rest)
