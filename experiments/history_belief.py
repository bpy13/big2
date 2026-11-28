"""Plan Task 56: the PUCT-2000 grader with the history rule for the hidden cards, tested
against Task 54's exact answers.

Stages (``python experiments/history_belief.py <stage>``, ``PYTHONPATH=python``):

* ``run --band le12|13-16 [--workers N]``: Task 54's 300 positions of the band
  (``runs/p6_endgame/positions-<band>.txt``) labelled by the grader exactly as Task 42 ran it
  (``mine_mistakes.label_puct``, same seed per decision) but with ``belief="history"``: every
  deal of the hidden cards weighed by the hour-24 network's prior (temperature 1) of every
  earlier move of the other seats, no tempering, in the search and in the exact endgame.
  Writes ``runs/p6_history/puct-<band>.jsonl`` (resumable).
* ``b302 [--seeds N]``: B3-02 (deal 5574300040, turn 41), J♣, Q♥ and pass valued the same way
  on N seeds; ``runs/p6_history/b302.json``.
* ``report``: joins both bands with the exact truth (``runs/p6_endgame/exact-<band>.jsonl``),
  today's labels (``belief="net"``, from ``decisions-net-t1.jsonl``) and Task 55's classes
  (``runs/p6_certain/certain-<band>.jsonl``); writes ``runs/p6_history/report.md`` and
  ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import endgame_accuracy as E  # noqa: E402
import mine_mistakes as M  # noqa: E402

OUT = ROOT / "runs/p6_history"
BANDS = ("le12", "13-16")
BAND_NAME = {"le12": "up to 12", "13-16": "13-16"}


def state_of(d: dict[str, Any]) -> Any:
    """The position before the decision: the deal replayed from its seed."""
    from big2.games.big2 import Rules

    s = Rules().new_deal(d["rec"]["deal_id"])
    for a in d["history"]:
        s.apply(M._mask(a))
    assert s.current_player == d["rec"]["seat"]
    return s


def _label(args: tuple[str, dict[str, Any]]) -> str:
    pid, d = args
    t0 = time.perf_counter()
    rec = M.label_puct(state_of(d), M._mask(d["rec"]["played"]), d["rec"]["seed"], belief="history")
    rec["id"] = pid
    rec["wall"] = round(time.perf_counter() - t0, 4)
    return json.dumps(rec)


def run(band: str, workers: int) -> None:
    """Labels the band's positions with ``belief="history"``."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"puct-{band}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines()}
    dec = E.decisions()
    ids = [
        x.split("|")[0]
        for x in (ROOT / f"runs/p6_endgame/positions-{band}.txt").read_text().splitlines()
        if x
    ]
    todo = [(i, dec[i]) for i in ids if i not in done]
    print(f"{band}: {len(done)} done, {len(todo)} to label on {workers} workers", flush=True)
    t0 = time.perf_counter()
    with path.open("a", encoding="utf-8") as f, Pool(workers) as pool:
        for k, line in enumerate(pool.imap_unordered(_label, todo), 1):
            f.write(line + "\n")
            f.flush()
            if k % 25 == 0:
                print(f"{k}/{len(todo)}, {time.perf_counter() - t0:.0f} s", flush=True)


def b302(seeds: int) -> None:
    """B3-02's three moves under the history rule, one root-fixed PUCT-2000 search each."""
    import b3_02_puct_diag as D
    from big2._core import analyze

    s = D.position()
    rows = []
    for seed in range(seeds):
        r: dict[str, Any] = {"seed": seed}
        t0 = time.perf_counter()
        for m in D.MOVES:
            a = analyze(
                s,
                algorithm="puct",
                net=str(ROOT / M.NET),
                c_puct=2.5,
                seed=seed,
                infoset_endgame=12,
                belief="history",
                iterations=2000,
                root_move=M._mask(m),
            )
            r[m] = float(a["moves"][0]["mean_score"])
            r[m + "_se"] = float(a["moves"][0]["score_ci95"]) / 1.96
            r["ess"] = a["belief_ess"]
        r["secs"] = time.perf_counter() - t0
        rows.append(r)
    diff = [r["Qh"] - r["Jc"] for r in rows]
    se = [math.hypot(r["Qh_se"], r["Jc_se"]) for r in rows]
    res = {
        "rows": rows,
        "qh_minus_jc": statistics.fmean(diff),
        # The 95 % range: the larger of the seed spread and one search's own error.
        "qh_minus_jc_ci95": 1.96 * max(statistics.stdev(diff), statistics.fmean(se)),
        "secs_per_move": statistics.fmean(r["secs"] for r in rows) / len(D.MOVES),
        "exact_history": {"Jc": -40.0, "Qh": -39.0, "pass": -46.0},
        "net_belief_ref": {"Qh_minus_Jc": -12.5},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "b302.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


def classes(band: str) -> dict[str, str]:
    """Task 55's class per position: A/B (one best move in every split), C, open."""
    path = ROOT / f"runs/p6_certain/certain-{band}.jsonl"
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        out[c["id"]] = c["class"]
    return out


def joined(band: str) -> list[dict[str, Any]]:
    """Per position: Task 54's comparison for today's grader (``net``) and the new one."""
    dec = E.decisions()
    new = {
        r["id"]: r for r in map(json.loads, (OUT / f"puct-{band}.jsonl").read_text().splitlines())
    }
    cls = classes(band)
    rows = []
    for line in (ROOT / f"runs/p6_endgame/exact-{band}.jsonl").read_text().splitlines():
        ex = json.loads(line)
        if ex["id"] not in new:
            continue
        old = E.row(ex, dec[ex["id"]]["rec"])
        hist = E.row(ex, new[ex["id"]])
        rows.append(
            {
                "id": ex["id"],
                "class": cls.get(ex["id"], "open"),
                "net": old["puct"],
                "history": hist["puct"],
                "network": old["net"],
                "exact_endgame_net": old["puct_exact_endgame"],
                "exact_endgame_history": new[ex["id"]]["exact"],
                "secs_net": dec[ex["id"]]["rec"]["seconds"],
                "secs_history": new[ex["id"]]["seconds"],
            }
        )
    return rows


def stats(rows: list[dict[str, Any]], bot: str) -> dict[str, float]:
    r = [x[bot] for x in rows]
    return {
        "n": len(r),
        "right": E.mean([float(x["right"]) for x in r]),
        "loss": E.mean([x["loss"] for x in r]),
        "loss_ci": E.ci([x["loss"] for x in r]),
        "ev_err": E.mean([x["ev_err"] for x in r]),
        "ev_err_ci": E.ci([x["ev_err"] for x in r]),
        "ev_abs": E.mean([abs(x["ev_err"]) for x in r]),
    }


def report() -> None:
    """The table (per band, per class) and B3-02."""
    summary: dict[str, Any] = {}
    lines = [
        "| cards left | spots | n | grader | right move | mean loss | EV error (mean) "
        "| EV error (mean abs) | s a decision (median / mean) |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for band in BANDS:
        rows = joined(band)
        groups = {
            "all": rows,
            "split does not matter (A)": [r for r in rows if r["class"] in ("A", "B")],
            "split matters (C)": [r for r in rows if r["class"] == "C"],
        }
        if any(r["class"] == "open" for r in rows):
            groups["open"] = [r for r in rows if r["class"] == "open"]
        summary[band] = {}
        for g, sub in groups.items():
            summary[band][g] = {}
            for bot, label in (
                ("network", "network"),
                ("net", "belief net"),
                ("history", "history"),
            ):
                s = stats(sub, bot)
                if bot != "network":
                    secs = sorted(x[f"secs_{bot}"] for x in sub)
                    s["secs_median"] = secs[len(secs) // 2]
                    s["secs_mean"] = E.mean(secs)
                summary[band][g][bot] = s
                t = f"{s['secs_median']:.2f} / {s['secs_mean']:.2f}" if "secs_mean" in s else ""
                lines.append(
                    f"| {BAND_NAME[band]} | {g} | {s['n']} | {label} | {100 * s['right']:.1f} % "
                    f"| {s['loss']:.2f} ± {s['loss_ci']:.2f} | {s['ev_err']:+.2f} ± "
                    f"{s['ev_err_ci']:.2f} | {s['ev_abs']:.2f} | {t} |"
                )
        summary[band]["exact_endgame_share"] = {
            "net": E.mean([float(r["exact_endgame_net"]) for r in rows]),
            "history": E.mean([float(r["exact_endgame_history"]) for r in rows]),
        }
        worse = [r for r in rows if r["history"]["loss"] > r["net"]["loss"] + 1e-6]
        better = [r for r in rows if r["history"]["loss"] + 1e-6 < r["net"]["loss"]]
        summary[band]["changed"] = {"better": len(better), "worse": len(worse)}
    b = OUT / "b302.json"
    if b.exists():
        summary["b302"] = {k: v for k, v in json.loads(b.read_text()).items() if k != "rows"}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = "# Task 56: history weighting in the PUCT grader\n\n" + "\n".join(lines) + "\n"
    for band in BANDS:
        c, e = summary[band]["changed"], summary[band]["exact_endgame_share"]
        text += (
            f"\n{BAND_NAME[band]}: history loses less on {c['better']} positions, more on "
            f"{c['worse']}; exact endgame used {100 * e['net']:.0f} % (net) / "
            f"{100 * e['history']:.0f} % (history).\n"
        )
    if "b302" in summary:
        s = summary["b302"]
        text += (
            f"\nB3-02: Q♥ - J♣ = {s['qh_minus_jc']:+.2f} ± {s['qh_minus_jc_ci95']:.2f} "
            f"(exact +1.0, belief net -12.5), {s['secs_per_move']:.2f} s a move.\n"
        )
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["run", "b302", "report"])
    ap.add_argument("--band", choices=BANDS)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--seeds", type=int, default=10)
    a = ap.parse_args()
    if a.stage == "run":
        run(a.band, a.workers)
    elif a.stage == "b302":
        b302(a.seeds)
    else:
        report()


if __name__ == "__main__":
    main()
