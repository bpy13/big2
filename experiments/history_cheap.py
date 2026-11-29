"""Plan Task 60: cheap history search. Times the history rule's weights three ways (built
afresh at each decision as today, carried from move to move, and carried plus weighed ahead
at every opponent turn) and the move on top, natively and in Node WebAssembly (the phone
stand-in, as Task 39 timed), on Task 54's positions per band of cards left.

Stages (``python experiments/history_cheap.py <stage>``, ``PYTHONPATH=python``):

* ``time --where native|node --band le12|13-16|17-20|21-24 [--count N] [--min-ess X]``: one
  ``history`` step of ``crates/search-wasm`` per position (the first N of
  ``runs/p6_endgame/positions-<band>.txt``); rows to ``runs/p6_cheap/<where>-<band>.jsonl``.
  Native needs ``cargo build --release -p big2-search-wasm --example puct_timing``; Node needs
  ``wasm-pack build crates/search-wasm --target nodejs --release --out-dir
  ../../runs/p6_cheap/pkg``.
* ``b302``: B3-02 (deal 5574300040, turn 41) valued by ``analyze(belief="history")`` with the
  weights carried from the seat's earlier decisions against fresh ones, same seeds.
* ``report``: the time table (markdown) to stdout and ``runs/p6_cheap/summary.json``.

Settings are Task 57's: PUCT-2000, c_puct 2.5, 2,048 candidates, exact endgame at 12 or
fewer hidden cards (10 in all hands), every deal listed up to 200,000.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "p6_cheap"
NET = ROOT / "runs" / "p6_net" / "selfplay-h24.pknn"
POS = ROOT / "runs" / "p6_endgame"
BANDS = ("le12", "13-16", "17-20", "21-24")
BAND_NAME = {"le12": "up to 12", "13-16": "13-16", "17-20": "17-20", "21-24": "21-24"}
SIMS, MAX_DEALS, CANDIDATES, THRESHOLD = 2000, 200_000, 2048, 12
#: Phone time per Node time (assumed, as Task 39: hk-games has no phone timing yet).
PHONE_PER_NODE = 3.0


def masks(line: str) -> str:
    """A positions line (``id|hand0|..|hand3|action,action,...``) as ``parse_position`` words."""
    from big2._core import parse_cards

    parts = line.split("|")
    hands = [parse_cards(h) for h in parts[1:5]]
    acts = [0 if a == "pass" else parse_cards(a) for a in parts[5].split(",") if a]
    return " ".join(str(x) for x in (*hands, *acts))


def steps(
    band: str, count: int | None, min_ess: str, search: bool, candidates: int
) -> list[tuple[str, str]]:
    """The first ``count`` positions of the band, evenly spread over the file's order."""
    lines = [x for x in (POS / f"positions-{band}.txt").read_text().splitlines() if x]
    if count is not None and count < len(lines):
        lines = [lines[i * len(lines) // count] for i in range(count)]
    out = []
    for line in lines:
        head = f"history {SIMS} {MAX_DEALS} {candidates} {THRESHOLD} {min_ess} {int(search)}"
        out.append((line.split("|")[0], f"{head} {masks(line)}"))
    return out


def _run(job: tuple[str, int, list[tuple[str, str]]]) -> list[str]:
    """Runs a chunk of steps in one process (native example or Node); JSON lines with ids."""
    where, k, part = job
    sf = OUT / f"steps-{where}-{k}.txt"
    sf.write_text("".join(s + "\n" for _, s in part), encoding="utf-8")
    if where == "native":
        exe = ROOT / "target" / "release" / "examples" / "puct_timing.exe"
        cmd = [str(exe), str(NET), str(sf)]
    else:
        mjs = ROOT / "experiments" / "search_budget_timing.mjs"
        cmd = ["node", str(mjs), str(OUT / "pkg"), str(NET), str(sf)]
    text = subprocess.run(cmd, check=True, capture_output=True, text=True, cwd=ROOT).stdout
    sf.unlink()
    rows = [json.loads(x)[0] for x in text.strip().splitlines()]
    return [json.dumps({"id": pid, **r}) for (pid, _), r in zip(part, rows, strict=True)]


def time_stage(args: argparse.Namespace) -> None:
    from multiprocessing import Pool

    OUT.mkdir(parents=True, exist_ok=True)
    todo = steps(args.band, args.count, args.min_ess, not args.no_search, args.candidates)
    tag = "" if args.min_ess == "none" else f"-ess{args.min_ess}"
    if args.candidates != CANDIDATES:
        tag += f"-c{args.candidates}"
    if args.no_search:
        tag += "-nosearch"
    path = OUT / f"{args.where}-{args.band}{tag}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x}
    todo = [t for t in todo if t[0] not in done]
    print(f"{args.where} {args.band}: {len(done)} done, {len(todo)} to time", flush=True)
    chunks = [(args.where, k, todo[k : k + 2]) for k in range(0, len(todo), 2)]
    with path.open("a", encoding="utf-8") as f, Pool(args.workers) as pool:
        for n, lines in enumerate(pool.imap_unordered(_run, chunks), 1):
            f.write("".join(x + "\n" for x in lines))
            f.flush()
            if n % 10 == 0:
                print(f"  {2 * n}/{len(todo)}", flush=True)


def b302_stage(args: argparse.Namespace) -> None:
    """B3-02 valued with carried weights and with fresh ones (Task 56's settings)."""
    import time

    import b3_02_puct_diag as D  # Task 56's position and moves
    import mine_mistakes as M
    from big2._core import HistoryWeights, analyze

    s = D.position()
    seat = s.current_player
    # The seat's weights carried through the deal: weighed ahead at every opponent turn and
    # brought up to date at each of its own decisions, as an app would.
    w = HistoryWeights(str(NET), seat)
    from big2.games.big2 import Rules

    p = Rules().new_deal(D.DEAL)
    for _player, cards in s.history:
        w.prepare(p, MAX_DEALS)
        p.apply(cards)
    t0 = time.perf_counter()
    w.prepare(p, MAX_DEALS)
    last_ms = (time.perf_counter() - t0) * 1e3
    assert p.history == s.history
    rows = []
    for seed in range(args.seeds):
        r: dict[str, Any] = {"seed": seed}
        for m in D.MOVES:
            kw: dict[str, Any] = dict(
                algorithm="puct",
                net=str(NET),
                c_puct=2.5,
                seed=seed,
                infoset_endgame=THRESHOLD,
                belief="history",
                iterations=SIMS,
                root_move=M._mask(m),
            )
            fresh = analyze(s, **kw)["moves"][0]
            carried = analyze(s, history=w, **kw)["moves"][0]
            r[m] = (float(fresh["mean_score"]), float(carried["mean_score"]))
        rows.append(r)
    same = all(r[m][0] == r[m][1] for r in rows for m in D.MOVES)
    diff = [r["Qh"][1] - r["Jc"][1] for r in rows]
    res = {
        "same": same,
        "qh_minus_jc_carried": statistics.fmean(diff),
        "qh_minus_jc_sd": statistics.stdev(diff) if len(diff) > 1 else 0.0,
        "last_prepare_ms": last_ms,
        "stats": w.stats(),
        "rows": rows,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "b302.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "rows"}, indent=1))


def quant(v: list[float], p: float) -> float:
    v = sorted(v)
    return v[min(len(v) - 1, int(p * len(v)))]


def report_stage(args: argparse.Namespace) -> None:
    """Time table per band and where; identity counts; drawn-regime ESS of earlier decisions."""
    summary: dict[str, Any] = {}
    out = [
        "| cards left | where | n | listed | weights today | carried | carried + ahead | "
        "search | move today | move carried + ahead | ahead work a deal (largest call p95) |",
        "|---|---|---:|---:|---|---|---|---|---|---|---|",
    ]
    ms = lambda v: f"{v:.0f}" if v >= 10 else f"{v:.1f}"  # noqa: E731
    for band in BANDS:
        for where in ("native", "node"):
            p = OUT / f"{where}-{band}.jsonl"
            if not p.exists():
                continue
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]
            if not rows:
                continue
            f = PHONE_PER_NODE if where == "node" else 1.0
            col = {
                "today": [r["today_ms"] for r in rows],
                "carried": [r["incr_ms"] for r in rows],
                "ahead": [r["ahead_dec_ms"] for r in rows],
                "search": [r["search_ms"] for r in rows],
                "move_today": [r["today_ms"] + r["search_ms"] for r in rows],
                "move_ahead": [r["ahead_dec_ms"] + r["search_ms"] for r in rows],
                "ahead_work": [r["ahead_ms"] for r in rows],
                "ahead_call": [r["ahead_max_ms"] for r in rows],
            }
            s = {
                k: {"median": statistics.median(v) * f, "p95": quant(v, 0.95) * f}
                for k, v in col.items()
            }
            s["n"] = len(rows)
            s["listed"] = sum(r["listed"] for r in rows)
            s["same"] = sum(r["same"] for r in rows)
            summary[f"{where}-{band}"] = s
            mp = lambda k, s=s: f"{ms(s[k]['median'])} / {ms(s[k]['p95'])}"  # noqa: E731
            label = "phone (3 x Node)" if where == "node" else "PC native"
            out.append(
                f"| {BAND_NAME[band]} | {label} | {len(rows)} | {s['listed']} | {mp('today')} | "
                f"{mp('carried')} | {mp('ahead')} | {mp('search')} | {mp('move_today')} | "
                f"{mp('move_ahead')} | {ms(s['ahead_work']['median'])} "
                f"({ms(s['ahead_call']['p95'])}) |"
            )
    out.append("")
    out.append("ms median / p95 a decision. Identity (final decision, every deal listed):")
    for band in ("le12", "13-16"):
        p = OUT / f"native-{band}-c64-nosearch.jsonl"
        if p.exists():
            rows = [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x]
            n, listed = len(rows), sum(r["listed"] for r in rows)
            same = sum(r["same"] for r in rows)
            summary[f"identity-{band}"] = {"n": n, "listed": listed, "same": same}
            out.append(f"- {BAND_NAME[band]}: {n} positions, {listed} listed, {same} identical")
    drawn = []
    for band in BANDS:
        p = OUT / f"native-{band}.jsonl"
        if p.exists():
            for x in p.read_text(encoding="utf-8").splitlines():
                for e in json.loads(x)["earlier"]:
                    if not e[1] and e[4] > 0:
                        drawn.append(e)
    if drawn:
        summary["drawn"] = {
            "decisions": len(drawn),
            "carried_median": statistics.median(e[4] for e in drawn),
            "carried_ess_median": statistics.median(e[5] for e in drawn),
            "carried_ess_p95": quant([e[5] for e in drawn], 0.95),
            "topped_ess_median": statistics.median(e[6] for e in drawn),
        }
        d = summary["drawn"]
        out.append(
            f"- drawn regime, earlier decisions with carried candidates: {d['decisions']}; "
            f"carried {d['carried_median']:.0f} of {CANDIDATES} (median), their ESS "
            f"{d['carried_ess_median']:.1f} (p95 {d['carried_ess_p95']:.1f}), after the top-up "
            f"{d['topped_ess_median']:.1f}"
        )
    text = "\n".join(out)
    print(text)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    (OUT / "table.md").write_text(text + "\n", encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="stage", required=True)
    t = sub.add_parser("time")
    t.add_argument("--where", choices=("native", "node"), required=True)
    t.add_argument("--band", choices=BANDS, required=True)
    t.add_argument("--count", type=int)
    t.add_argument("--min-ess", default="none")
    t.add_argument("--no-search", action="store_true")
    t.add_argument("--candidates", type=int, default=CANDIDATES)
    t.add_argument("--workers", type=int, default=4)
    b = sub.add_parser("b302")
    b.add_argument("--seeds", type=int, default=10)
    sub.add_parser("report")
    args = p.parse_args()
    sys.path.insert(0, str(ROOT / "experiments"))
    {"time": time_stage, "b302": b302_stage, "report": report_stage}[args.stage](args)


if __name__ == "__main__":
    main()
