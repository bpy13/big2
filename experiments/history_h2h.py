"""Head to head: PUCT-2000 with the history rule against PUCT-2000 with the belief net
(plan Task 57). Results: ``docs/study-results/endgame-accuracy.md`` ("Head to head").

Usage::

    python experiments/history_h2h.py play --deals 200 --workers 8
    python experiments/history_h2h.py size              # deals needed for +-0.3 pooled
    python experiments/history_h2h.py report            # table (markdown) to stdout + json
    python experiments/history_h2h.py auto --workers 8  # 200 deals, size, play on, report
    python experiments/history_h2h.py play --lineup ABAB --deals 1700   # one lineup only
    python experiments/history_h2h.py report --lineup both              # default: both
    python experiments/history_h2h.py auto --opponent raw --lineup ABAB  # vs the raw network

``--opponent raw`` (Task 57's second match) replaces the belief-net PUCT with the raw hour-24
network (the prior's top move, no search; Task 39's ``RAW``), output in
``runs/p6_history_h2h_raw/``, sized to +-0.25 within 25 thread-hours (one lineup: that
lineup's range). The default (``--opponent net``) is unchanged.

Both bots are the grader's setting (Task 42 / 56): hour-24 network, 2,000 simulations,
c_puct 2.5, exact information-set endgame at <= 12 hidden cards (<= 10 in all hands),
2,048 candidate deals. The candidate weighs them by the history rule (``belief="history"``,
built once per decision: one ``analyze`` call per move), the opponent by the belief network.
Duplicate deals with seats rotated (:func:`big2.eval.harness.play_match`), both lineups,
match rules (last-card duty on), seed 7. Blocks of ``--block`` deals are cached under
``runs/p6_history_h2h/<lineup>/`` and resumed. Threads: ``--workers`` (default
``HKQ_THREADS`` or 8), one search thread each.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_phase2 import no_power_throttling  # noqa: E402  (also opts workers out of EcoQoS)

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "p6_history_h2h"
NET = "runs/p6_net/selfplay-h24.pknn"
BELIEF_NET = "runs/p6_mistakes/belief-r1.pknn"
BASE = f"puct:net={NET},simulations=2000,c_puct=2.5,belief_candidates=2048,infoset_endgame=12"
HISTORY = f"{BASE},belief=history"
BELIEFNET = f"{BASE},belief=net,belief_net={BELIEF_NET}"
#: The raw network: one candidate, so no play-out can change the move (Task 39's ``RAW``).
RAW = f"netsearch:net={NET},k=1,n=1,depth=0"
LINEUPS = ("1+3", "ABAB")
SEED = 7
#: Target half-width of the pooled 95 % range on points per deal (plan Task 57).
TARGET = 0.3
#: Thread-hour cap for the sized run (plan Task 57).
CAP_THREAD_H = 40.0
#: Opponent spec in use; :func:`_configure` switches it (and OUT, TARGET, CAP_THREAD_H).
OPPONENT = BELIEFNET
#: ``--opponent``: spec, output folder, target half-width, thread-hour cap, short name.
OPPONENTS = {
    "net": (BELIEFNET, OUT, 0.3, 40.0, "net"),
    "raw": (RAW, ROOT / "runs" / "p6_history_h2h_raw", 0.25, 25.0, "raw"),
}
SHORT = "net"


def _configure(opponent: str) -> None:
    """Point the module at one opponent (``net``, the default, or ``raw``)."""
    global OPPONENT, OUT, TARGET, CAP_THREAD_H, SHORT
    OPPONENT, OUT, TARGET, CAP_THREAD_H, SHORT = OPPONENTS[opponent]


def _workers(arg: int | None) -> int:
    return arg or int(os.environ.get("HKQ_THREADS", "8"))


def _lineups(arg: str | None) -> tuple[str, ...]:
    """``--lineup``: ``1+3``, ``ABAB`` or ``both`` (default)."""
    return LINEUPS if arg in (None, "both") else (arg,)


def _cache(lineup: str) -> Path:
    return OUT / lineup.replace("+", "p")


def play(args: argparse.Namespace) -> None:
    from big2.eval.harness import play_match

    os.chdir(ROOT)  # the specs hold paths relative to the repo
    for lu in _lineups(getattr(args, "lineup", None)):
        r = play_match(
            HISTORY,
            OPPONENT,
            lu,
            args.deals,
            seed=SEED,
            workers=_workers(args.workers),
            cache_dir=_cache(lu),
            block=args.block,
        )
        print(
            f"{lu}: {r.deals} deals, history - {SHORT} {r.paired_diff:+.2f} "
            f"[{r.paired_ci95[0]:+.2f}, {r.paired_ci95[1]:+.2f}], "
            f"s/move {r.seconds_per_move:.3f} / {r.opponent_seconds_per_move:.3f}",
            flush=True,
        )


def _records(lu: str) -> tuple[list[dict], float]:
    recs: list[dict] = []
    secs = 0.0
    blocks = sorted(
        _cache(lu).glob(f"block_s{SEED}_d*.json"),
        key=lambda p: int(p.stem.split("_d")[1].split("-")[0]),
    )
    for p in blocks:
        saved = json.loads(p.read_text())
        recs += saved["records"]
        secs += saved["seconds"]
    return recs, secs


def _diffs(recs: list[dict]) -> np.ndarray:
    def mean(r: dict, key: str) -> float:
        return sum(r[key]) / len(r[key])

    return np.array([mean(r, f"score|{HISTORY}") - mean(r, f"score|{OPPONENT}") for r in recs])


def summary(lineups: tuple[str, ...] = LINEUPS) -> dict:
    from big2.eval.harness import bootstrap_ci, summarise_match

    out: dict = {"candidate": HISTORY, "opponent": OPPONENT, "seed": SEED, "lineups": {}}
    pooled = []
    worker_seconds = 0.0
    for lu in lineups:
        recs, secs = _records(lu)
        if not recs:
            continue
        r = summarise_match(HISTORY, OPPONENT, lu, recs, secs).to_dict()
        d = _diffs(recs)
        r["sd"] = float(d.std(ddof=1))
        r["thread_seconds"] = sum(
            sum(x[f"time|{HISTORY}"]) + sum(x[f"time|{OPPONENT}"]) for x in recs
        )
        out["lineups"][lu] = r
        pooled.append(d)
        worker_seconds += r["thread_seconds"]
    # Pooled: every deal of both lineups one sample, only when the lineups have equal deal
    # counts (otherwise the longer lineup would weigh more; no pooled row then).
    if len(pooled) > 1 and len({len(x) for x in pooled}) == 1:
        d = np.concatenate(pooled)
        out["pooled"] = {
            "deals": int(len(d)),
            "paired_diff": float(d.mean()),
            "paired_ci95": bootstrap_ci(d, seed=3),
            "sd": float(d.std(ddof=1)),
        }
    out["thread_hours"] = worker_seconds / 3600
    return out


def sizing(lineups: tuple[str, ...] = LINEUPS) -> dict:
    """Deals a lineup for a pooled 95 % half-width of ``TARGET`` (normal approximation from
    the deals so far), and the most the ``CAP_THREAD_H`` budget allows (agent time). With one
    lineup, that lineup's own range."""
    s = summary(lineups)
    if len(s["lineups"]) == 1:
        (r,) = s["lineups"].values()
        p = {"deals": r["deals"], "sd": r["sd"]}
    else:
        p = s["pooled"]
    per_lineup = p["deals"] // len(s["lineups"])
    need = math.ceil((1.96 * p["sd"] / TARGET) ** 2 / len(s["lineups"]))
    h_per_deal = s["thread_hours"] / per_lineup  # one deal in both lineups
    cap = int(CAP_THREAD_H / h_per_deal)
    return {
        "deals_so_far": per_lineup,
        "pooled_sd": p["sd"],
        "need": need,
        "thread_h_per_deal": h_per_deal,
        "cap": cap,
        "fits": need <= cap,
        "deals": max(per_lineup, min(need, cap)),
    }


def size(args: argparse.Namespace) -> None:
    z = sizing(_lineups(getattr(args, "lineup", None)))
    (OUT / "sizing.json").write_text(json.dumps(z, indent=2), encoding="utf-8")
    print(
        f"sd {z['pooled_sd']:.2f} after {z['deals_so_far']} deals a lineup; +-{TARGET} "
        f"needs {z['need']} deals a lineup ({z['need'] * z['thread_h_per_deal']:.1f} thread-h at "
        f"{z['thread_h_per_deal'] * 60:.1f} thread-min a deal); cap {CAP_THREAD_H} thread-h "
        f"allows {z['cap']}; plays to {z['deals']}",
        flush=True,
    )


def auto(args: argparse.Namespace) -> None:
    """``--deals`` first (200), then sized to ``TARGET`` within the cap, then the report."""
    play(args)
    size(args)
    z = json.loads((OUT / "sizing.json").read_text(encoding="utf-8"))
    if z["deals"] > args.deals:
        args.deals = math.ceil(z["deals"] / args.block) * args.block
        play(args)
    report(args)


def report(args: argparse.Namespace) -> None:
    s = summary(_lineups(getattr(args, "lineup", None)))
    (OUT / "results.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    rows = [
        f"| lineup | deals | history - {SHORT}, points a deal (95 %) | "
        f"win rate history / {SHORT} | s a move history / {SHORT} |",
        "|---|---:|---:|---:|---:|",
    ]
    for lu, r in s["lineups"].items():
        rows.append(
            f"| {lu} | {r['deals']:,} | {r['paired_diff']:+.2f} [{r['paired_ci95'][0]:+.2f}, "
            f"{r['paired_ci95'][1]:+.2f}] | {r['win_rate']:.1%} / {r['opponent_win_rate']:.1%} "
            f"| {r['seconds_per_move']:.2f} / {r['opponent_seconds_per_move']:.2f} |"
        )
    if "pooled" in s:
        p = s["pooled"]
        rows.append(
            f"| pooled | {p['deals']:,} | {p['paired_diff']:+.2f} [{p['paired_ci95'][0]:+.2f}, "
            f"{p['paired_ci95'][1]:+.2f}] | | |"
        )
    print("\n".join(rows))
    print(f"\n{s['thread_hours']:.1f} thread-hours (agent time)")


def main() -> None:
    no_power_throttling()
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("play")
    p.add_argument("--deals", type=int, default=200)
    p.add_argument("--block", type=int, default=25)
    p.add_argument("--workers", type=int, default=None)
    p.set_defaults(fn=play)
    a = sub.add_parser("auto")
    a.add_argument("--deals", type=int, default=200)
    a.add_argument("--block", type=int, default=25)
    a.add_argument("--workers", type=int, default=None)
    a.set_defaults(fn=auto)
    z = sub.add_parser("size")
    z.set_defaults(fn=size)
    r = sub.add_parser("report")
    r.set_defaults(fn=report)
    for sp in (p, a, z, r):
        sp.add_argument("--lineup", choices=(*LINEUPS, "both"), default="both")
        sp.add_argument("--opponent", choices=tuple(OPPONENTS), default="net")
    args = ap.parse_args()
    _configure(args.opponent)
    OUT.mkdir(parents=True, exist_ok=True)
    args.fn(args)


if __name__ == "__main__":
    main()
