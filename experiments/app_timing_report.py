"""Summary of plan Task 45's timing job (``experiments/app_timing_job.ps1``).

    python experiments/app_timing_report.py runs/p6_app45

Reads ``native.json`` and ``node.json`` (one row per decision, see
``crates/app-api/examples/app_timing.rs``) and prints: the ``expert`` bot's time, the full
reference grade's time per decision (native, Node, phone = 3 x Node, Task 39), and per Node
budget the time as a share of the budget, the share stopped, the share of non-trivial decisions
graded, and how often a graded word differs from the same build's full grade.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

PHONE_PER_NODE = 3.0  # Task 39's assumption (expert-search-budget.md §1)


def pct(xs: list[float], q: float) -> float:
    return float(np.percentile(np.asarray(xs, dtype=float), q))


def main() -> None:
    d = Path(sys.argv[1])
    for name in ("native", "node"):
        rows = json.loads((d / f"{name}.json").read_text())
        trivial = [r for r in rows if r["trivial"]]
        real = [r for r in rows if not r["trivial"]]
        ex = [r["expert_ms"] for r in rows]
        g = [r["grade_ms"] for r in real]
        print(
            f"## {name}: {len(rows)} decisions, {len(trivial)} trivial "
            f"({sum(r['trivial'] == 'flat' for r in rows)} flat), "
            f"{sum(bool(r['quality']['exact']) for r in rows)} exact"
        )
        print(f"expert bot ms: median {pct(ex, 50):.2f}, p95 {pct(ex, 95):.2f}, max {max(ex):.2f}")
        print(
            f"full grade ms (non-trivial): median {pct(g, 50):.0f}, p95 {pct(g, 95):.0f}, "
            f"max {max(g):.0f}, mean {np.mean(g):.0f}"
        )
        if name == "node":
            print(
                f"phone estimate per decision: median {PHONE_PER_NODE * pct(g, 50) / 1e3:.1f} s, "
                f"p95 {PHONE_PER_NODE * pct(g, 95) / 1e3:.1f} s"
            )
        print(
            "| budget ms | phone ms | wall median / p99 / max (x budget) | CPU p99 / max"
            " | stopped | graded (non-trivial) | graded word differs from full |"
        )
        print("|---|---|---|---|---|---|---|")
        budgets = [b["budget"] for b in rows[0]["budgets"]]
        for i, b in enumerate(budgets):
            cut = [r["budgets"][i] for r in rows]
            wall = [c["ms"] / b for c in cut]
            cpu = [c.get("cpu_ms", c["ms"]) / b for c in cut]
            stopped = np.mean([bool(c["quality"]["stopped"]) for c in cut])
            graded_real = [r["budgets"][i]["quality"]["graded"] for r in real]
            differs = [
                r["budgets"][i]["grade"] != r["grade"]
                for r in real
                if r["budgets"][i]["quality"]["graded"]
            ]
            phone = f"{PHONE_PER_NODE * b:.0f}" if name == "node" else "-"
            print(
                f"| {b} | {phone} | {pct(wall, 50):.2f} / {pct(wall, 99):.2f} / {max(wall):.2f} | "
                f"{pct(cpu, 99):.2f} / {max(cpu):.2f} | {100 * stopped:.0f} % | "
                f"{100 * np.mean(graded_real):.0f} % | {sum(differs)} of {len(differs)} |"
            )
        print()


if __name__ == "__main__":
    main()
