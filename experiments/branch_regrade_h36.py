# ruff: noqa: E501  (markdown table rows in report)
"""Plan Task 63b: Task 50's branch trees regraded with Task 63's grader (hour 36, PUCT-2000
per option with the root fixed, ``belief="history"`` with carried, resampled weights, exact
endgame at 12 or fewer hidden cards).

    python experiments/branch_regrade_h36.py regrade [--bands ...] [--pilot N] [--workers 8]
    python experiments/branch_regrade_h36.py report  [--out runs/p6_branches/full]

``regrade`` reads ``<out>/trees.jsonl`` (Task 50: 2,046 deal-seats) and writes
``<out>/trees-h36.jsonl`` in the same shape: same deal-seats, nodes, keys, paths, children,
path probabilities and stand-in probabilities (``prior``, ``rung_prob``, ``rung_probs`` stay
the hour-24 policy the tree was grown with). Every non-forced node is graded again:

- **Main line**: Task 63's label of that decision (``runs/p6_mistakes/decisions-<band>-h36.jsonl``),
  so the tree's main line and Task 44's decisions agree. Trees go in chunks whose deals Task 63
  has labelled (its file is re-read before each chunk, as its job may still be writing it); with
  none ready the run waits, and after ``--max-wait`` hours of waiting a main line still missing
  is graded here as the branches are (``main_source: "regraded"``).
- **Branches**: the seat's history weights are built along the node's **own** path, as
  ``review36_h36.replay`` does (one ``HistoryWeights`` for the seat, ``prepare`` at each of its
  earlier turns on that path, seed ``deal * 1000 + turn``), so off the main line the weights
  follow the branch's history, not the source deal's. Each prepared step is kept per tree and
  a node starts from a ``copy()`` of its parent's (``HistoryWeights.copy``, plan Task 63b):
  the same calls in the same order as the full replay (``--full-replay``), one step a node.
  Then ``review36_h36.grade`` on a copy, with the stand-in's top move as the played move,
  Task 50's best as an extra option, and Task 50's seed (CRC-32 of the key).

``copy()`` is newer than the ``_core`` that queue jobs 472-505 load from this checkout, which
must not be rebuilt while they run: set ``BIG2_SITE`` to a separately built package
(``runs/p6_branches/core63b/site``, unpacked from ``maturin build``); it is imported first.

Old grades stay on each node as ``old_options``, ``old_trivial``, ``old_exact``, ``old_theme``;
the tree's old ``reference``, ``seconds`` and ``grade_s`` as ``old_*``. Resumable: a deal-seat
already in the output is skipped. ``report`` validates every tree (``validate_tree``) and writes
``<out>/report-h36.md`` and ``report-h36.json``: per band nodes, graded nodes, best moves and
grade words changed vs Task 50, thread-hours.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "python"))
if os.environ.get("BIG2_SITE"):  # the separate build with HistoryWeights.copy (docstring)
    sys.path.insert(0, os.environ["BIG2_SITE"])
    import big2._core  # noqa: E402,F401  (pinned before other modules put python/ first)

OUT = "runs/p6_branches/full"
LABELS = ROOT / "runs/p6_mistakes"
BANDS = ["net-t4.34", "easy", "medium", "hard", "net-t1", "expert", "net"]  # Task 63's order


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def main_labels(band: str) -> dict[int, dict[int, dict[str, Any]]]:
    """Task 63's labels of ``band``: deal -> turn -> line."""
    by: dict[int, dict[int, dict[str, Any]]] = {}
    for r in read(LABELS / f"decisions-{band}-h36.jsonl"):
        by.setdefault(r["deal_id"], {})[r["turn"]] = r
    return by


def path_turns(ds: int, history: list[str]) -> tuple[int, list[int]]:
    """The seat to move after ``history`` and the indexes of its earlier turns on that path
    (where :func:`review36_h36.replay` brings its weights forward)."""
    import mine_mistakes as M
    from big2.games.big2 import Rules

    s = Rules().new_deal(ds)
    seats = []
    for a in history:
        seats.append(s.current_player)
        s.apply(M._mask(a))
    seat = s.current_player
    return seat, [i for i, p in enumerate(seats) if p == seat]


class Carried:
    """One seat's history weights over a deal's tree: the weights prepared at each own turn
    of any path, kept by the path's history, so a node continues from its parent's."""

    def __init__(self, ds: int, seat: int) -> None:
        self.ds, self.seat = ds, seat
        self.at: dict[tuple[int, ...], Any] = {}

    def weights(self, history: list[str]) -> Any:
        """Weights for the decision after ``history``: what ``review36_h36.replay`` returns,
        a fresh copy the caller may use up."""
        import mine_mistakes as M
        import review36_h36 as R
        from big2._core import HistoryWeights
        from big2.games.big2 import Rules

        seat, turns = path_turns(self.ds, history)
        assert seat == self.seat
        h = tuple(M._mask(a) for a in history)
        k = len(turns)
        while k and h[: turns[k - 1]] not in self.at:
            k -= 1
        w = (
            self.at[h[: turns[k - 1]]].copy()
            if k
            else HistoryWeights(str(ROOT / R.NET), seat, **R.RESAMPLE)
        )
        for i in turns[k:]:
            s = Rules().new_deal(self.ds)
            for a in h[:i]:
                s.apply(a)
            w.prepare(s, max_deals=R.SIZE, candidates=R.SIZE, seed=self.ds * 1000 + i)
            self.at[h[:i]] = w.copy()
        return w


def grade_node(
    ds: int,
    history: list[str],
    top: str,
    extra: list[str],
    seed: int,
    carried: Carried | None = None,
) -> dict[str, Any]:
    """One node graded with Task 63's grader, weights carried along its own path (from
    ``carried`` when given, else replayed from the deal's start)."""
    import mine_mistakes as M
    import review36_h36 as R

    if carried is None:
        s, w, _ = R.replay(ds, history)
    else:
        w = carried.weights(history)
        from big2.games.big2 import Rules

        s = Rules().new_deal(ds)
        for a in history:
            s.apply(M._mask(a))
    lab = R.grade(s, w, M._mask(top), seed, [M._mask(x) for x in extra])
    lab["resample"] = w.stats()["last_resample"]
    return lab


def regrade_tree(
    t: dict[str, Any], main: dict[int, dict[str, Any]] | None, full_replay: bool = False
) -> dict[str, Any]:
    """Task 50's tree ``t`` with every non-forced node graded again (module docstring).
    ``main``: Task 63's lines of this deal by turn, or None to grade the main line here;
    ``full_replay``: weights replayed from the deal's start for every node (no copies)."""
    import branch_explore as BE
    import mine_mistakes as M
    import review36_h36 as R
    from big2.games.big2 import Rules

    t0 = time.perf_counter()
    ds, seat = t["deal_id"], t["seat"]
    nodes = {}
    grade_s = 0.0
    fresh = 0
    carried = None if full_replay else Carried(ds, seat)
    # parents before children, so a node's path is mostly prepared already
    for k, n in sorted(t["nodes"].items(), key=lambda kv: kv[1]["turn"]):
        if n["trivial"] == "forced":
            nodes[k] = n
            continue
        old = n["options"]
        s = Rules().new_deal(ds)
        for a in n["history"]:
            s.apply(M._mask(a))
        assert s.current_player == seat, (ds, seat, k)
        tg = time.perf_counter()
        lab = main.get(n["turn"]) if (n["main_line"] and main is not None) else None
        if lab is not None:
            assert lab["seat"] == seat and not lab["forced"], (ds, n["turn"])
            src = "task63"
        else:
            top = max(old, key=lambda o: o["rung_prob"])["cards"]
            lab = grade_node(
                ds, n["history"], top, [old[0]["cards"]], zlib.crc32(k.encode()), carried
            )
            src = "regraded"
            fresh += 1
        grade_s += time.perf_counter() - tg
        hour24 = _hour24_policy(t, s)
        rec = {kk: v for kk, v in n.items() if kk not in ("options", "trivial", "exact", "theme")}
        rec.update(
            old_options=old,
            old_trivial=n["trivial"],
            old_exact=n.get("exact", False),
            old_theme=n.get("theme"),
            trivial="flat" if lab["flat"] else None,
            theme=BE.theme(s, lab["moves"], seat),
            exact=lab["exact"],
            options=BE.options_out(lab["moves"], *hour24),
            reference=lab["reference"],
            main_source=src if n["main_line"] else None,
            seconds=lab.get("seconds"),
        )
        if lab.get("resample") is not None:
            rec["resample"] = lab["resample"]
        nodes[k] = rec
    nodes = {k: nodes[k] for k in t["nodes"]}  # the old order
    out = {kk: v for kk, v in t.items() if kk not in ("nodes", "reference", "seconds", "grade_s")}
    out.update(
        old_reference=t["reference"],
        old_seconds=t["seconds"],
        old_grade_s=t["grade_s"],
        reference=R.reference(),
        regraded=fresh,
        weights="full_replay" if full_replay else "carried_copy",
        grade_s=round(grade_s, 2),
        seconds=round(time.perf_counter() - t0, 2),
        nodes=nodes,
    )
    return out


def _hour24_policy(t: dict[str, Any], s: Any) -> tuple[dict[int, float], dict[int, float]]:
    """The hour-24 prior and stand-in probabilities over every legal move at ``s`` (the
    policy the tree was grown with), so options new to the hour-36 grade get theirs too."""
    import branch_explore as BE
    import mine_mistakes as M

    legal = [int(a) for a in s.legal_actions()]
    full = M.priors(s)  # mine_mistakes.NET is hour 24 outside review36_h36.grade
    assert len(full) == len(legal)
    return full, BE.stand_in(t["band"], t["spec"], full)


def _worker(args: tuple[dict[str, Any], dict[int, dict[str, Any]] | None, bool]) -> str:
    return json.dumps(regrade_tree(*args))


def still_to_do(trees: list[dict[str, Any]], done: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The trees whose deal-seat is not in ``done`` yet (the output so far): a rerun resumes."""
    seen = {(t["band"], t["deal_id"], t["seat"]) for t in done}
    return [t for t in trees if (t["band"], t["deal_id"], t["seat"]) not in seen]


def next_chunk(
    todo: list[dict[str, Any]],
    labels: dict[str, dict[int, dict[str, Any]]],
    give_up: bool,
    size: int,
    full_replay: bool,
) -> list[tuple[dict[str, Any], dict[int, dict[str, Any]] | None, bool]]:
    """The next ``size`` worker jobs ``(tree, Task 63's labels of its deal or None, full_replay)``:
    trees whose deal Task 63 has labelled, or any tree once ``give_up``."""
    return [
        (t, labels[t["band"]].get(t["deal_id"]), full_replay)
        for t in todo
        if give_up or t["deal_id"] in labels[t["band"]]
    ][:size]


def remaining(
    todo: list[dict[str, Any]], ready: list[tuple[dict[str, Any], Any, bool]]
) -> list[dict[str, Any]]:
    """``todo`` without the trees of the chunk ``ready`` just graded (jobs are 3-tuples)."""
    took = {id(job[0]) for job in ready}
    return [t for t in todo if id(t) not in took]


def regrade(a: argparse.Namespace) -> None:
    import branch_explore as BE

    out = ROOT / a.out
    src, dst = out / "trees.jsonl", out / a.name
    bands = a.bands.split(",")
    trees = [t for t in read(src) if t["band"] in bands]
    trees.sort(key=lambda t: bands.index(t["band"]))
    if a.pilot:
        trees = BE.pilot_pick(trees, a.pilot, bands)
    done = list(read(dst))
    todo = still_to_do(trees, done)
    BE.log(f"regrade: {len(todo)} trees to do ({len(done)} done), {a.workers} workers")
    t0 = time.perf_counter()
    n = 0
    total, waited = len(todo), 0.0
    with dst.open("a", encoding="utf-8") as f, Pool(a.workers) as pool:
        while todo:
            # Task 63's labels are re-read before every chunk: its job may still be writing them
            labels = {b: main_labels(b) for b in bands}
            give_up = a.no_wait or waited >= a.max_wait * 3600
            ready = next_chunk(todo, labels, give_up, a.chunk, a.full_replay)
            if not ready:
                BE.log(f"  no Task 63 labels for the {len(todo)} trees left: waiting 5 min")
                time.sleep(300)
                waited += 300
                continue
            for text in pool.imap_unordered(_worker, ready):
                f.write(text + "\n")
                f.flush()
                n += 1
                if n % 10 == 0:
                    BE.log(f"  {n}/{total} trees, {time.perf_counter() - t0:.0f} s")
            todo = remaining(todo, ready)
    BE.log(f"regrade done: {n} trees in {time.perf_counter() - t0:.0f} s")


def summarize(trees: list[dict[str, Any]]) -> dict[str, Any]:
    import branch_explore as BE

    nodes = [n for t in trees for n in t["nodes"].values()]
    graded = [n for n in nodes if n["trivial"] != "forced"]
    best = words = pairs = flat_new = flat_old = 0
    for n in graded:
        old = {o["cards"]: o["grade"] for o in n["old_options"]}
        new = {o["cards"]: o["grade"] for o in n["options"]}
        best += n["options"][0]["cards"] != n["old_options"][0]["cards"]
        common = old.keys() & new.keys()
        pairs += len(common)
        words += sum(old[c] != new[c] for c in common)
        flat_new += n["trivial"] == "flat"
        flat_old += n["old_trivial"] == "flat"
    return {
        "trees": len(trees),
        "invalid": sum(1 for t in trees if BE.validate_tree(t)),
        "nodes": len(nodes),
        "graded": len(graded),
        "main_line": sum(n["main_line"] for n in graded),
        "regraded": sum(t["regraded"] for t in trees),
        "exact": sum(bool(n["exact"]) for n in graded),
        "flat": flat_new,
        "old_flat": flat_old,
        "best_changed": best,
        "options_compared": pairs,
        "words_changed": words,
        "thread_hours": sum(t["seconds"] for t in trees) / 3600,
        "s_per_regrade": sum(t["grade_s"] for t in trees)
        / max(1, sum(t["regraded"] for t in trees)),
    }


def report(a: argparse.Namespace) -> str:
    out = ROOT / a.out
    trees = read(out / a.name)
    groups = {b: [t for t in trees if t["band"] == b] for b in a.bands.split(",")}
    rows = {b: summarize(ts) for b, ts in groups.items() if ts}
    rows["all"] = summarize(trees)
    (out / "report-h36.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    pct = lambda x, n: f"{x:,} ({100 * x / max(1, n):.1f} %)"  # noqa: E731
    md = [
        "| band | trees | invalid | nodes | graded (main line) | flat (Task 50) | best move changed | grade word changed | thread-h |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for b, r in rows.items():
        md.append(
            f"| {b} | {r['trees']:,} | {r['invalid']} | {r['nodes']:,} | {r['graded']:,} ({r['main_line']:,}) | "
            f"{r['flat']:,} ({r['old_flat']:,}) | {pct(r['best_changed'], r['graded'])} | "
            f"{r['words_changed']:,} of {r['options_compared']:,} ({100 * r['words_changed'] / max(1, r['options_compared']):.1f} %) | "
            f"{r['thread_hours']:.1f} |"
        )
    al = rows["all"]
    md += [
        "",
        "Graded: non-forced nodes; main-line nodes take Task 63's labels. Grade words compared on "
        "the options both grades list.",
        f"New grades here: {al['regraded']:,} ({al['s_per_regrade']:.2f} s each, history weights "
        "built along each node's own path included).",
    ]
    text = "\n".join(md) + "\n"
    (out / "report-h36.md").write_text(text, encoding="utf-8")
    print(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["regrade", "report"])
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--name", default="trees-h36.jsonl")
    ap.add_argument("--bands", default=",".join(BANDS))
    ap.add_argument("--pilot", type=int, default=0, help="only this many trees (0 = all)")
    ap.add_argument(
        "--no-wait", action="store_true", help="grade a main line Task 63 lacks at once"
    )
    ap.add_argument(
        "--max-wait", type=float, default=8.0, help="hours to wait for Task 63's labels"
    )
    ap.add_argument("--full-replay", action="store_true", help="no copies (the comparison)")
    ap.add_argument("--chunk", type=int, default=96, help="trees between re-reads of the labels")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HKQ_THREADS", "8")))
    a = ap.parse_args()
    {"regrade": regrade, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
