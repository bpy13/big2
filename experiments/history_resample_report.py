"""Plan Task 61's tables from ``runs/p6_resample/`` (``history_resample.py report``)."""

from __future__ import annotations

import json
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import endgame_accuracy as E  # noqa: E402
import history_belief as H  # noqa: E402

OUT = ROOT / "runs" / "p6_resample"
#: Phone time per Node time (assumed, as Tasks 39 and 60).
PHONE_PER_NODE = 3.0


def _jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x]


def _q(xs: list[float], q: float) -> float:
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


def accuracy() -> tuple[list[str], dict[str, Any]]:
    """13-16: the grader with resampled deals vs the full listing, both against the exact
    answers (Task 54), per Task 55 class."""
    res = {r["id"]: r for r in _jsonl(OUT / "puct-13-16.jsonl")}
    lst = {r["id"]: r for r in _jsonl(ROOT / "runs/p6_history/puct-13-16.jsonl")}
    cls = H.classes("13-16")
    rows = []
    for ex in _jsonl(ROOT / "runs/p6_endgame/exact-13-16.jsonl"):
        i = ex["id"]
        if i not in res or i not in lst:
            continue
        a, b = E.row(ex, res[i])["puct"], E.row(ex, lst[i])["puct"]
        rows.append(
            {
                "id": i,
                "class": cls.get(i, "open"),
                "resample": a,
                "listing": b,
                "same_pick": a["pick"] == b["pick"],
                "ev_gap": a["ev"] - b["ev"],
                "secs_resample": res[i].get("seconds", 0.0),
                "secs_listing": lst[i].get("seconds", 0.0),
                "drawn": res[i].get("first_resample") is not None,
            }
        )
    groups = {
        "all": rows,
        "split does not matter (A)": [r for r in rows if r["class"] in ("A", "B")],
        "split matters (C)": [r for r in rows if r["class"] == "C"],
        "drawn (more than 512 deals)": [r for r in rows if r["drawn"]],
    }
    lines = [
        "| spots | n | grader | right move | mean loss | EV error (mean) | EV error (mean abs) "
        "| same move as listing | abs EV gap to listing | s a decision (median / mean) |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    out: dict[str, Any] = {}
    for g, rs in groups.items():
        if not rs:
            continue
        out[g] = {}
        for bot in ("listing", "resample"):
            x = [r[bot] for r in rs]
            secs = [r[f"secs_{bot}"] for r in rs]
            st = {
                "n": len(rs),
                "right": E.mean([float(v["right"]) for v in x]),
                "loss": E.mean([v["loss"] for v in x]),
                "loss_ci": E.ci([v["loss"] for v in x]),
                "ev_err": E.mean([v["ev_err"] for v in x]),
                "ev_err_ci": E.ci([v["ev_err"] for v in x]),
                "ev_abs": E.mean([abs(v["ev_err"]) for v in x]),
                "secs_median": statistics.median(secs),
                "secs_mean": statistics.fmean(secs),
            }
            if bot == "resample":
                st["same_pick"] = E.mean([float(r["same_pick"]) for r in rs])
                st["ev_gap_abs"] = E.mean([abs(r["ev_gap"]) for r in rs])
            out[g][bot] = st
            same = f"{100 * st['same_pick']:.1f} %" if bot == "resample" else ""
            gap = f"{st['ev_gap_abs']:.2f}" if bot == "resample" else ""
            lines.append(
                f"| {g} | {st['n']} | {bot} | {100 * st['right']:.1f} % "
                f"| {st['loss']:.2f} ± {st['loss_ci']:.2f} "
                f"| {st['ev_err']:+.2f} ± {st['ev_err_ci']:.2f} | {st['ev_abs']:.2f} "
                f"| {same} | {gap} | {st['secs_median']:.2f} / {st['secs_mean']:.2f} |"
            )
    return lines, out


def stability() -> tuple[list[str], dict[str, Any]]:
    """17+: run-to-run spread over 5 seeds of the EV and of the best move, per method."""
    lines = [
        "| cards left | method | positions | EV sd over seeds (median / mean) "
        "| best move same on all seeds | modal move share | ESS (median) "
        "| s a move (median / p90) |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    out: dict[str, Any] = {}
    for band in ("17-20", "21-24"):
        out[band] = {}
        for path in sorted(OUT.glob(f"stab-{band}-*.jsonl")):
            tag = path.stem.removeprefix(f"stab-{band}-")
            rows = _jsonl(path)
            if not rows:
                continue
            sd = [statistics.stdev(s["ev"] for s in r["seeds"]) for r in rows]
            agree = [len({s["best"] for s in r["seeds"]}) == 1 for r in rows]
            modal = [
                Counter(s["best"] for s in r["seeds"]).most_common(1)[0][1] / len(r["seeds"])
                for r in rows
            ]
            ess = [s["ess"] for r in rows for s in r["seeds"] if s["ess"] is not None]
            secs = [s["secs"] for r in rows for s in r["seeds"]]
            st = {
                "n": len(rows),
                "ev_sd_median": statistics.median(sd),
                "ev_sd_mean": statistics.fmean(sd),
                "all_agree": statistics.fmean(map(float, agree)),
                "modal_share": statistics.fmean(modal),
                "ess_median": statistics.median(ess) if ess else None,
                "secs_median": statistics.median(secs),
                "secs_p90": _q(secs, 0.9),
            }
            out[band][tag] = st
            e = f"{st['ess_median']:.1f}" if ess else "-"
            lines.append(
                f"| {band} | {tag} | {st['n']} | {st['ev_sd_median']:.2f} / "
                f"{st['ev_sd_mean']:.2f} | {100 * st['all_agree']:.0f} % "
                f"| {100 * st['modal_share']:.0f} % | {e} "
                f"| {st['secs_median']:.2f} / {st['secs_p90']:.2f} |"
            )
    return lines, out


def timing() -> tuple[list[str], dict[str, Any]]:
    """Per band and machine: the decision's weights (today; resampled fresh, carried,
    carried + ahead), ESS, the move, and the work done ahead; ms median / p95."""
    lines = [
        "| cards left | where | n | listed today / resampled | ESS today / resampled (median) "
        "| weights today | weights resampled | carried | carried + ahead | search "
        "| move today | move resampled, carried + ahead | ahead work a deal (largest call) |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    out: dict[str, Any] = {}
    for band in ("13-16", "17-20", "21-24"):
        for where in ("native", "node"):
            rows = _jsonl(OUT / f"{where}-{band}.jsonl")
            if not rows:
                continue
            k = PHONE_PER_NODE if where == "node" else 1.0

            def ms(key: str, rs: list[dict[str, Any]] = rows, k: float = k) -> str:
                xs = [r[key] * k for r in rs]
                return f"{statistics.median(xs):,.0f} / {_q(xs, 0.95):,.0f}"

            for r in rows:
                r["move_today"] = r["today_ms"] + r["search_today_ms"]
                r["move_new"] = r["ahead_dec_ms"] + r["search_ms"]
            st: dict[str, Any] = {
                "n": len(rows),
                "listed_today": sum(r["listed_today"] for r in rows),
                "listed": sum(r["listed"] for r in rows),
                "ess_today": statistics.median(r["ess_today"] for r in rows),
                "ess_resampled": statistics.median(r["ess"] for r in rows),
            }
            keys = ("today_ms", "fresh_ms", "incr_ms", "ahead_dec_ms", "search_ms")
            for key in (*keys, "move_today", "move_new", "ahead_ms", "ahead_max_ms"):
                xs = [r[key] * k for r in rows]
                st[key] = (statistics.median(xs), _q(xs, 0.95))
            out[f"{band}-{where}"] = st
            name = "PC native" if where == "native" else "phone (3 x Node)"
            lines.append(
                f"| {band} | {name} | {st['n']} | {st['listed_today']} / {st['listed']} "
                f"| {st['ess_today']:.1f} / {st['ess_resampled']:.1f} | {ms('today_ms')} "
                f"| {ms('fresh_ms')} | {ms('incr_ms')} | {ms('ahead_dec_ms')} | {ms('search_ms')} "
                f"| {ms('move_today')} | **{ms('move_new')}** "
                f"| {st['ahead_ms'][0]:,.0f} ({st['ahead_max_ms'][1]:,.0f}) |"
            )
    return lines, out


def report() -> None:
    summary: dict[str, Any] = {}
    for name, fn in (
        ("accuracy", accuracy),
        ("stability", stability),
        ("against_listing", against_listing),
        ("timing", timing),
    ):
        lines, summary[name] = fn()
        print(f"\n### {name}\n")
        print("\n".join(lines))
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")


def against_listing() -> tuple[list[str], dict[str, Any]]:
    """17-20, positions with at most 200,000 deals (listed today, the exact history
    posterior): each method's EV (mean of 5 seeds) and modal best move against the
    listing's."""
    listed = {r["id"] for r in _jsonl(OUT / "native-17-20.jsonl") if r["listed_today"]}
    ref = {r["id"]: r for r in _jsonl(OUT / "stab-17-20-listing.jsonl") if r["id"] in listed}

    def summary(r: dict[str, Any]) -> tuple[float, int]:
        ev = statistics.fmean(s["ev"] for s in r["seeds"])
        return ev, Counter(s["best"] for s in r["seeds"]).most_common(1)[0][0]

    lines = [
        "| method | positions | EV gap to listing (mean / mean abs) | same best move as listing |",
        "|---|---:|---:|---:|",
    ]
    out: dict[str, Any] = {}
    for path in sorted(OUT.glob("stab-17-20-*.jsonl")):
        tag = path.stem.removeprefix("stab-17-20-")
        if tag == "listing":
            continue
        rows = [r for r in _jsonl(path) if r["id"] in ref]
        if not rows:
            continue
        gap, same = [], []
        for r in rows:
            (ev, best), (ev0, best0) = summary(r), summary(ref[r["id"]])
            gap.append(ev - ev0)
            same.append(float(best == best0))
        st = {
            "n": len(rows),
            "gap_mean": statistics.fmean(gap),
            "gap_abs": statistics.fmean(map(abs, gap)),
            "same_best": statistics.fmean(same),
        }
        out[tag] = st
        lines.append(
            f"| {tag} | {st['n']} | {st['gap_mean']:+.2f} / {st['gap_abs']:.2f} "
            f"| {100 * st['same_best']:.0f} % |"
        )
    return lines, out
