"""Task 76: which hidden-card layouts make the hint's shown score match the range-EV benchmark.

    python experiments/range_ev_layouts_report.py [--ceiling | --rangefit] <dir> [<dir> ...]

Each `<dir>` holds a position set as `experiments/range_ev_fix_job.ps1` leaves it
(positions.jsonl, bench-main.jsonl, stated-before.jsonl, stated.jsonl) plus `cause/cause-*.jsonl`
from `range-ev cause --only mover,mover_pow1,...` (`experiments/range_ev_cause_job.ps1`). For
each variant it prints Task 76's gate measures, with the hint listing a lower move only from
30 visits (the score hiding), the lowest share among the 21-52 card bands, and the network
calls the phone would make to weigh the layouts (the `sir` variants). `--ceiling`: Task 77's
rows instead (the benchmark's own layouts, more simulations, more layouts; second passes in
`cause/extra-ceil*-*.jsonl`). `--rangefit`: stage 3's rows (the fine-tuned network).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from range_ev_cause import load_cause, variant_stated
from range_ev_fix_report import benched_top, few_listed
from range_ev_report import BANDS, EVALUATED_VISITS, app_value, build, f2, load, pct, scores

NL = chr(10)

VARIANTS = [
    ("mover", "the value-side half as built: belief weights tempered so a quarter of 2,048 count"),
    ("mover_pow1", "belief weights untempered (power 1)"),
    ("mover_pow2", "belief weights squared"),
    ("mover_pow4", "belief weights to the 4th power"),
    ("mover_sir16", "16 layouts drawn by the belief weights, weighed by the history"),
    ("mover_sir64", "64 layouts, weighed by the history"),
    ("mover_sir256", "256 layouts, weighed by the history"),
]

# Task 77, stage 1: how far the layouts alone can take the hint (no training).
CEILING = [
    ("mover", "the build as it stands (belief weights tempered)"),
    ("mover_sir256", "256 layouts drawn by the belief weights, weighed by the history"),
    ("hist_mover", "all 2,048 candidates weighed by the history"),
    ("range_mover", "the benchmark's own layouts (listed, else a walk keeping 512), 2,000 simulations"),
    ("range_mover_sims8000", "the same with 8,000 simulations"),
    ("range_mover_k2048", "the benchmark's own layouts, the walk keeping 2,048, 2,000 simulations"),
    ("range_mover_sims8000_k2048", "the same with 8,000 simulations"),
]

# Task 77, stage 3: the search with the value head fine-tuned on range-EV labels
# (experiments/rangefit_job.ps1; cause pass `-Net ... -Tag _rf1`, rows extra-rf1-*.jsonl).
RANGEFIT = [
    ("mover", "the build as it stands (belief weights tempered), the app's network"),
    ("mover_rf1", "the same layouts, the fine-tuned network"),
    ("range_mover", "the benchmark's own layouts, the app's network"),
    ("range_mover_rf1", "the benchmark's own layouts, the fine-tuned network"),
    # fit2: the stronger fit (learning rate 3e-4, 30 passes), cause pass `-Tag _rf2`.
    ("mover_rf2", "the build's layouts, the stronger fit"),
    ("range_mover_rf2", "the benchmark's own layouts, the stronger fit"),
]

# The 21-52 card bands of Task 76's gate.
EARLY = {"45-52", "37-44", "29-36", "21-28"}


def hide_few(stated: dict) -> dict:
    """The hint as the app now lists it: a lower move only with 30 or more visits."""
    out = {}
    for pid, s in stated.items():
        if s.get("exact"):
            out[pid] = s
            continue
        rows = s["judge"]
        hint = [m for i, m in enumerate(rows) if i == 0 or m["visits"] >= EVALUATED_VISITS][:3]
        out[pid] = {**s, "hint": hint}
    return out


def table(folder: Path, variants: list[tuple[str, str]] = VARIANTS) -> str:
    """One set's table, the hint before Task 76 first."""
    positions = load(folder / "positions.jsonl")
    bench = load(folder / "bench-main.jsonl")
    before = load(folder / "stated-before.jsonl")
    cause = load_cause(folder)
    sets = {"before Task 76": before}
    for name, _ in variants:
        shown = hide_few(variant_stated(before, cause, name))
        if any(not s.get("exact") for s in shown.values()):  # skip a variant not run
            sets[name] = shown
    keep = set.intersection(*(benched_top(s, bench) for s in sets.values()))
    serious = app_value(EVALUATED_VISITS)
    lines = [
        f"{folder.name}: {len(keep)} positions whose first move the benchmark valued under every "
        "variant.",
        "",
        "| Layouts | First move's error (RMS) | Share, moves with ≥ 30 visits [95 %] "
        "| Share, listed moves | Lowest share, 21-52 card bands | Listed under 30 visits "
        "| First move is best | Points lost | Bias of the first move | Phone's network calls "
        "(median / p95) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, stated in sets.items():
        ps = build(positions, {k: stated[k] for k in keep}, bench)
        a = scores(ps, serious)
        bands = [
            scores([p for p in ps if p.band == i], serious).share_all
            for i, b in enumerate(BANDS)
            if b in EARLY and any(p.band == i for p in ps)
        ]
        calls = [
            c["sir_calls"][name]
            for pid, c in cause.items()
            if pid in keep and name in c.get("sir_calls", {})
        ]
        cost = f"{np.median(calls):.0f} / {np.percentile(calls, 95):.0f}" if calls else "0"
        low = f2(min(bands)) if bands else "–"
        lines.append(
            f"| {name} | {f2(a.rms_top[1])} | {f2(a.share_all)} "
            f"[{f2(a.share_all_ci[0])}, {f2(a.share_all_ci[1])}] | {f2(a.share_listed)} "
            f"| {low} | {few_listed(ps)} | {pct(a.agree)} | {f2(a.loss_mean)} "
            f"| {a.bias_top[0]:+.2f} ± {f2(a.bias_top[1])} | {cost} |"
        )
    return NL.join(lines)


def main(args: list[str]) -> None:
    """Prints one table per position set."""
    flags = {"--ceiling": CEILING, "--rangefit": RANGEFIT}
    variants = next((v for k, v in flags.items() if k in args), VARIANTS)
    print(NL.join(f"- {n}: {w}" for n, w in variants))
    for f in (Path(a) for a in args if a not in flags):
        print()
        print(table(f, variants))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    main(sys.argv[1:])
