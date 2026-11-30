# ruff: noqa: E501  (markdown table rows in report)
"""Plan Task 63: Task 42's decisions relabelled with the hour-36 network and the history-search
grader of Task 62.

    python experiments/remine_h36.py label  --bands net,easy [--deals 300] [--workers 8]
    python experiments/remine_h36.py report [--bands ...]

``label`` reads ``runs/p6_mistakes/decisions-<band>.jsonl`` (Task 42: 300 same-rung deals a
band), replays each deal from its seed with the moves played there, and grades every
non-forced decision with ``review36_h36.grade`` (PUCT-2000 per option with the root fixed,
c_puct 2.5, the same seed as Task 42, hour-36 priors / search / history rule, ``belief=
"history"`` with one ``HistoryWeights`` per seat carried through the deal and resampled from
13 hidden cards up, exact endgame at 12 or fewer hidden cards). A seat's weights are brought
forward at each of its turns: by the grading itself, or by ``prepare`` at a forced turn (as
Task 62 replays a puzzle). Options: Task 42's (prior >= 1 %, top 8, the move played) under
the hour-36 prior, plus Task 42's best. One decision in 20 (Task 42's) is graded again on a
new seed (``repeat``). Writes ``runs/p6_mistakes/decisions-<band>-h36.jsonl`` in Task 42's
format; Task 42's labels stay on each line as ``old_*``. ``rung_prob`` stays the band's own
policy (hour-24 prior). Resumable: a deal already written is not graded again.

``report`` validates every line (``mine_mistakes.validate42``) and writes the per-band
comparison to ``runs/p6_mistakes/report-h36.md`` and ``table-h36.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "python"))

DIR = ROOT / "runs/p6_mistakes"
BANDS = ["net-t4.34", "easy", "medium", "hard", "net-t1", "expert", "net"]
OLD_KEYS = (
    "exact", "flat", "moves", "best", "loss", "loss_se", "reference", "seconds",
    "rung_prob_kind", "repeat", "rules",
)  # fmt: skip
REPEAT_SEED = 7_919


def src(band: str) -> Path:
    return DIR / f"decisions-{band}.jsonl"


def dst(band: str) -> Path:
    return DIR / f"decisions-{band}-h36.jsonl"


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def deals_of(band: str) -> dict[int, list[dict[str, Any]]]:
    """Task 42's decisions of ``band`` by deal, in turn order."""
    by: dict[int, list[dict[str, Any]]] = {}
    for r in read(src(band)):
        by.setdefault(r["deal_id"], []).append(r)
    for v in by.values():
        v.sort(key=lambda r: r["turn"])
    return by


def relabel_deal(recs: list[dict[str, Any]], spec: str) -> list[dict[str, Any]]:
    """One deal of Task 42 graded again (the lines of ``recs``, turn order)."""
    import mine_mistakes as M
    import review36_h36 as R
    from big2._core import HistoryWeights
    from big2.games.big2 import Rules

    ds = recs[0]["deal_id"]
    s = Rules().new_deal(ds)
    ws = [HistoryWeights(str(ROOT / R.NET), seat, **R.RESAMPLE) for seat in range(4)]
    out = []
    for r in recs:
        assert M.position(s) == r["position"], (ds, r["turn"])
        seat, played = s.current_player, M._mask(r["played"])
        assert seat == r["seat"]
        new = {k: v for k, v in r.items() if k not in OLD_KEYS}
        for k in OLD_KEYS:
            if k in r:
                new["old_" + k] = r[k]
        new["cards_left"] = sum(int(h).bit_count() for h in s.hands)
        w = ws[seat]
        if r["forced"]:
            w.prepare(s, max_deals=R.SIZE, candidates=R.SIZE, seed=ds * 1000 + r["turn"])
        else:
            extra = [M._mask(r["best"])]
            lab = R.grade(s, w, played, r["seed"], extra)
            new.update(
                {
                    k: lab[k]
                    for k in (
                        "exact",
                        "flat",
                        "moves",
                        "best",
                        "loss",
                        "loss_se",
                        "reference",
                        "seconds",
                    )
                }
            )
            new["resample"] = w.stats()["last_resample"]
            new["rung_prob_kind"] = M.rung_probs(spec, new["moves"], M.priors(s))
            if M.recheck(ds, r["turn"]):
                again = R.grade(
                    s,
                    w,
                    played,
                    r["seed"] + REPEAT_SEED,
                    [M._mask(m["action"]) for m in new["moves"]],
                )
                new["repeat"] = {k: again[k] for k in ("best", "loss", "loss_se", "flat")}
        out.append(new)
        s.apply(played)
    assert s.is_terminal, ds
    return out


def _worker(args: tuple[list[dict[str, Any]], str]) -> str:
    t0 = time.perf_counter()
    recs = relabel_deal(*args)
    recs[0]["deal_seconds"] = round(time.perf_counter() - t0, 2)
    return "\n".join(json.dumps(r) for r in recs)


def label(a: argparse.Namespace) -> None:
    import mine_mistakes as M

    rungs = {
        r["name"]: r for r in json.loads((ROOT / M.LADDER).read_text(encoding="utf-8"))["rungs"]
    }
    for band in a.bands.split(","):
        by = deals_of(band)
        done = {r["deal_id"] for r in read(dst(band))}
        ids = sorted(by, key=lambda d: d % 100_000)[: a.deals]
        todo = [(by[d], rungs[band]["spec"]) for d in ids if d not in done]
        M.log(f"{band}: {len(done)} deals done, {len(todo)} to grade, {a.workers} workers")
        t0 = time.perf_counter()
        with dst(band).open("a", encoding="utf-8") as f, Pool(a.workers) as pool:
            for n, text in enumerate(pool.imap_unordered(_worker, todo), 1):
                f.write(text + "\n")
                f.flush()
                if n % 10 == 0 or n == len(todo):
                    M.log(f"  {band}: {n}/{len(todo)} deals, {time.perf_counter() - t0:.0f} s")


def summarize(band: str) -> dict[str, Any]:
    """One band's row: validation, mean loss, forced share, words and best moves changed."""
    import mine_mistakes as M

    rs = read(dst(band))
    errors = [(r["deal_id"], r["turn"], e) for r in rs for e in M.validate42(r)]
    graded = [r for r in rs if not r["forced"]]
    scored = [r for r in graded if not r["flat"]]
    old_scored = [r for r in graded if not r["old_flat"]]
    words = sum(M.word(r["loss"]) != M.word(r["old_loss"]) for r in graded)
    best = sum(r["best"] != r["old_best"] for r in graded)
    rep = [r for r in graded if "repeat" in r]
    return {
        "band": band,
        "rung_elo": rs[0]["rung_elo"] if rs else None,
        "deals": len({r["deal_id"] for r in rs}),
        "decisions": len(rs),
        "errors": len(errors),
        "first_errors": errors[:5],
        "forced_share": sum(r["forced"] for r in rs) / max(1, len(rs)),
        "graded": len(graded),
        "flat_share": sum(r["flat"] for r in graded) / max(1, len(graded)),
        "old_flat_share": sum(r["old_flat"] for r in graded) / max(1, len(graded)),
        "mean_loss": statistics.mean(r["loss"] for r in scored) if scored else None,
        "old_mean_loss": statistics.mean(r["old_loss"] for r in old_scored) if old_scored else None,
        "above_2_75": sum(r["loss"] > 2.75 for r in scored) / max(1, len(scored)),
        "old_above_2_75": sum(r["old_loss"] > 2.75 for r in old_scored) / max(1, len(old_scored)),
        "words_changed": words,
        "best_changed": best,
        "exact": sum(bool(r["exact"]) for r in graded),
        "repeat_checked": len(rep),
        "repeat_same_word": sum(M.word(r["repeat"]["loss"]) == M.word(r["loss"]) for r in rep)
        / max(1, len(rep)),
        "thread_hours": sum(r.get("deal_seconds", 0.0) for r in rs) / 3600,
        "seconds_per_graded": sum(r["seconds"] for r in graded) / max(1, len(graded)),
    }


def report(a: argparse.Namespace) -> str:
    rows = [summarize(b) for b in a.bands.split(",") if dst(b).exists()]
    (DIR / "table-h36.json").write_text(json.dumps(rows, indent=1), encoding="utf-8")
    pct = lambda x: f"{100 * x:.1f} %"  # noqa: E731
    lines = [
        "| band (rung Elo) | deals | decisions | invalid | forced | flat (Task 42) | mean loss (Task 42) | above 2.75 (Task 42) | grade word changed | best move changed | same word, new seed | thread-h |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for t in rows:
        lines.append(
            f"| {t['band']} ({t['rung_elo']:.0f}) | {t['deals']} | {t['decisions']:,} | {t['errors']} | "
            f"{pct(t['forced_share'])} | {pct(t['flat_share'])} ({pct(t['old_flat_share'])}) | "
            f"{t['mean_loss']:.2f} ({t['old_mean_loss']:.2f}) | {pct(t['above_2_75'])} ({pct(t['old_above_2_75'])}) | "
            f"{t['words_changed']:,} of {t['graded']:,} ({pct(t['words_changed'] / max(1, t['graded']))}) | "
            f"{t['best_changed']:,} ({pct(t['best_changed'] / max(1, t['graded']))}) | "
            f"{pct(t['repeat_same_word'])} ({t['repeat_checked']}) | {t['thread_hours']:.1f} |"
        )
    g = sum(t["graded"] for t in rows)
    lines += [
        "",
        f"All bands: {sum(t['decisions'] for t in rows):,} decisions, {g:,} graded, "
        f"{sum(t['errors'] for t in rows)} invalid lines; grade word changed "
        f"{sum(t['words_changed'] for t in rows):,}, best move changed {sum(t['best_changed'] for t in rows):,}; "
        f"{sum(t['thread_hours'] for t in rows):.1f} thread-hours "
        f"({sum(t['seconds_per_graded'] * t['graded'] for t in rows) / max(1, g):.2f} s a graded decision).",
        "Mean loss and the share above 2.75 are over graded, non-flat decisions (as Task 42's table).",
    ]
    text = "\n".join(lines) + "\n"
    (DIR / "report-h36.md").write_text(text, encoding="utf-8")
    print(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["label", "report"])
    ap.add_argument("--bands", default=",".join(BANDS))
    ap.add_argument("--deals", type=int, default=300)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HKQ_THREADS", "8")))
    a = ap.parse_args()
    {"label": label, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
