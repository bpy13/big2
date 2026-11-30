"""Plan Task 44 (orchestrator's call B, 2026-12-01): branch trees for the deal-seats that qualify
under the hour-36 labels but had no tree in Task 50 (which picked its seats with hour-24 labels).

    python experiments/branch_new_h36.py build  [--bands ...] [--workers 8] [--pilot N]
    python experiments/branch_new_h36.py report

``build`` selects deal-seats with Task 49's sharp rule on ``decisions-<band>-h36.jsonl`` (at
least 3 sharp decisions, at most 2 seats a deal), drops those already in
``runs/p6_branches/full/trees-h36.jsonl`` and grows each one's tree exactly as Task 50 did
(``branch_explore.explore_seat``: same stand-in policy, same best-first order, cap 40, target
0.9; the order depends on path probabilities only, not on grades), with the branch grade left
as a stub that only names the stand-in's top move; then ``branch_regrade_h36.regrade_tree``
grades every non-forced node with Task 63's grader (main line from Task 63's labels, branches
with weights carried along their own path). Output ``runs/p6_branches/full/trees-h36-new.jsonl``
in Task 63b's shape (without the ``old_*`` grades: there are none). Resumable by deal-seat.
Import ``big2`` from ``BIG2_SITE`` (the build with ``HistoryWeights.copy``), as Task 63b.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "python"))
if os.environ.get("BIG2_SITE"):
    sys.path.insert(0, os.environ["BIG2_SITE"])
    import big2._core  # noqa: E402,F401

OUT = ROOT / "runs/p6_branches/full"
OLD = OUT / "trees-h36.jsonl"
NEW = OUT / "trees-h36-new.jsonl"
LABELS = ROOT / "runs/p6_mistakes"
BANDS = ["net-t4.34", "easy", "medium", "hard", "net-t1", "expert", "net"]


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def new_seats(bands: list[str]) -> list[dict[str, Any]]:
    """Qualifying deal-seats under the hour-36 labels that Task 63b's trees do not cover."""
    import branch_explore as BE

    have = {(t["band"], t["deal_id"], t["seat"]) for t in read(OLD)}
    return [
        s
        for s in BE.select_seats(LABELS, bands, "-h36")
        if (s["band"], s["deal_id"], s["seat"]) not in have
    ]


def _stub_label(state: Any, top: int, seed: int, *_: Any, **__: Any) -> dict[str, Any]:
    """Branch grade placeholder: the stand-in's top move only (the real grade follows)."""
    import mine_mistakes as MM

    return {
        "moves": [{"action": MM._cards(top), "loss": 0.0, "loss_se": 0.0, "ev": 0.0, "se": 0.0}],
        "flat": False,
        "exact": False,
    }


def _pin_qnet() -> None:
    """The rungs easy/medium/hard/expert play the duty q-net (``qnet:temperature=...``) and the
    off-line bots of ``explore_seat`` build them with the default path. Under BIG2_SITE the module
    sits in ``runs/p6_branches/core63b`` where ``ROOT/models`` does not exist (job 509 failed on
    it at tree 240); point the default at this checkout's file. (Task 63b only regraded, it never
    played a bot move, so it never loaded the q-net.)"""
    import big2.agents.qnet as Q

    Q.DEFAULT_QNET = ROOT / "models" / "big2-qnet-duty.pknn"


def build_tree(job: dict[str, Any]) -> str:
    """One deal-seat: explore with the stub, grade every node with Task 63's grader."""
    import branch_explore as BE
    import branch_regrade_h36 as RG
    import mine_mistakes as MM

    _pin_qnet()
    t0 = time.perf_counter()
    real = MM.label_puct
    MM.label_puct = _stub_label  # type: ignore[assignment]
    try:
        tree = BE.explore_seat(job)
    finally:
        MM.label_puct = real  # the hour-36 grader calls it too
    main = {r["turn"]: r for r in job["decisions"]}
    out = RG.regrade_tree(tree, main)
    for n in out["nodes"].values():
        for k in ("old_options", "old_trivial", "old_exact", "old_theme"):
            n.pop(k, None)
    for k in ("old_reference", "old_seconds", "old_grade_s"):
        out.pop(k, None)
    out["built"] = "task44"
    out["seconds"] = round(time.perf_counter() - t0, 2)
    return json.dumps(out)


def build(a: argparse.Namespace) -> None:
    import branch_explore as BE

    bands = a.bands.split(",")
    seats = new_seats(bands)
    if a.pilot:
        seats = BE.pilot_pick(seats, a.pilot, bands)
    done = {(t["band"], t["deal_id"], t["seat"]) for t in read(NEW)}
    seats = [s for s in seats if (s["band"], s["deal_id"], s["seat"]) not in done]
    BE.log(f"build: {len(seats)} deal-seats to do ({len(done)} done), {a.workers} workers")
    jobs = BE.jobs_for(LABELS, seats, 40, 0.9, "-h36")
    t0 = time.perf_counter()
    with NEW.open("a", encoding="utf-8") as f, Pool(a.workers) as pool:
        for n, text in enumerate(pool.imap_unordered(build_tree, jobs), 1):
            f.write(text + "\n")
            f.flush()
            if n % 10 == 0 or n == len(jobs):
                BE.log(f"  {n}/{len(jobs)} trees, {time.perf_counter() - t0:.0f} s")


def report(a: argparse.Namespace) -> None:
    import branch_explore as BE

    trees = read(NEW)
    bad = {(t["band"], t["deal_id"], t["seat"]): e for t in trees if (e := BE.validate_tree(t))}
    want = new_seats(a.bands.split(",")) + [
        {"band": t["band"], "deal_id": t["deal_id"], "seat": t["seat"]} for t in trees
    ]
    print(f"trees {len(trees)}, invalid {len(bad)}, first errors {list(bad.items())[:3]}")
    print(f"still to do {len(new_seats(a.bands.split(',')))} of {len(want)}")
    by: dict[str, list[dict[str, Any]]] = {}
    for t in trees:
        by.setdefault(t["band"], []).append(t)
    for b, ts in by.items():
        nodes = sum(len(t["nodes"]) for t in ts)
        cov = sum(t["coverage"] for t in ts) / len(ts)
        print(f"{b}: {len(ts)} trees, {nodes} nodes, mean coverage {cov:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["build", "report"])
    ap.add_argument("--bands", default=",".join(BANDS))
    ap.add_argument("--pilot", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HKQ_THREADS", "8")))
    a = ap.parse_args()
    {"build": build, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
