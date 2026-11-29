"""Plan Task 61: resampled history search for many cards left. The drawn deals far below the
likeliest are replaced by variations of the likely ones (cards traded between two opponents)
until their effective sample size reaches a target (``big2_big2::history::Resample``), and the
resampled deals take the place of the full listing at 13-16 cards and of the blind draws at 17+.

Stages (``python experiments/history_resample.py <stage>``, ``PYTHONPATH=python``):

* ``probe --band B [--count N] [--size S] [--target T] [--evals E]``: the weights alone (one
  simulation, no exact endgame) on N positions: ESS and time, blind draws vs resampled.
* ``accuracy --band 13-16 [--workers W]``: Task 56's grader (``mine_mistakes.label_puct``:
  PUCT-2000 per option, root fixed, same seed, exact endgame at 12 hidden cards) with the
  resampled deals in place of the full listing; one ``HistoryWeights`` a decision, shared by
  its root-fixed searches. ``runs/p6_resample/puct-13-16.jsonl``; compared in ``report``
  with the listing (``runs/p6_history/puct-13-16.jsonl``) and Task 54's exact answers.
* ``stability --band 17-20|21-24 --mode resample|blind|listing [--candidates C] [--count N]``: one
  PUCT-2000 search a seed (5 seeds) on N positions; EV and best move per seed.
  ``runs/p6_resample/stab-<band>-<mode>[-c<C>].jsonl``.
* ``time --where native|node --band B``: ``crates/search-wasm``'s ``resample`` step (as Task
  60's ``history`` step, with resampling); ``runs/p6_resample/<where>-<band>.jsonl``.
* ``report``: the tables (markdown) to stdout and ``runs/p6_resample/summary.json``.

Settings (``RESAMPLE``): population 512 deals, target ESS 100, drop below e^-10, one card
traded, at most 20 rounds and 100,000 network calls a decision.
"""

from __future__ import annotations

import argparse
import json
import statistics
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

OUT = ROOT / "runs" / "p6_resample"
NET = ROOT / "runs" / "p6_net" / "selfplay-h24.pknn"
POS = ROOT / "runs" / "p6_endgame"
SIZE = 512
RESAMPLE: dict[str, Any] = dict(
    resample=True,
    resample_target_ess=100.0,
    resample_drop=5.0,
    resample_swaps=1,
    resample_refresh=0.25,
    resample_min_gain=0.01,
    resample_rounds=20,
    resample_max_evals=100_000,
)
SIMS, SEEDS = 2000, 5


def ids(band: str, count: int | None) -> list[str]:
    """The band's position ids, ``count`` of them evenly spread over the file's order."""
    lines = [x for x in (POS / f"positions-{band}.txt").read_text().splitlines() if x]
    if count is not None and count < len(lines):
        lines = [lines[i * len(lines) // count] for i in range(count)]
    return [x.split("|")[0] for x in lines]


_DEC: dict[str, Any] = {}


def decision(pid: str) -> dict[str, Any]:
    if not _DEC:
        import endgame_accuracy as E

        _DEC.update(E.decisions())
    return _DEC[pid]


def state(pid: str) -> Any:
    import history_belief as H

    return H.state_of(decision(pid))


def weights(seat: int, resample: bool, **kw: Any) -> Any:
    from big2._core import HistoryWeights

    if not resample:
        return HistoryWeights(str(NET), seat)
    return HistoryWeights(str(NET), seat, **{**RESAMPLE, **kw})


# ---------------------------------------------------------------------------- probe


def _probe(job: tuple[str, int, float, int]) -> str:
    from big2._core import analyze

    pid, size, target, evals = job
    s = state(pid)
    seat = s.current_player
    out: dict[str, Any] = {"id": pid, "cards": sum(int(h).bit_count() for h in s.hands)}
    for mode in ("blind", "resample"):
        w = weights(seat, mode == "resample", resample_target_ess=target, resample_max_evals=evals)
        t0 = time.perf_counter()
        a = analyze(
            s,
            algorithm="puct",
            net=str(NET),
            belief="history",
            history=w,
            iterations=1,
            history_max_deals=size,
            belief_candidates=size,
            c_puct=2.5,
        )
        st = w.stats()
        out[mode] = {
            "ess": a["belief_ess"],
            "secs": round(time.perf_counter() - t0, 4),
            "evals": st["replay_evals"] + st["update_evals"],
            "last": st["last_resample"],
        }
    return json.dumps(out)


def probe(a: argparse.Namespace) -> None:
    jobs = [(p, a.size, a.target, a.evals) for p in ids(a.band, a.count)]
    with Pool(a.workers) as pool:
        rows = [json.loads(x) for x in pool.imap(_probe, jobs)]
    for r in rows:
        b, s = r["blind"], r["resample"]
        print(
            f"{r['id']:>16} {r['cards']:>2}  blind ess {b['ess']:7.1f} {b['secs']:6.2f}s"
            f"  resample ess {s['ess']:7.1f} {s['secs']:6.2f}s evals {s['evals']:>7} {s['last']}"
        )
    for m in ("blind", "resample"):
        e = [r[m]["ess"] for r in rows]
        t = [r[m]["secs"] for r in rows]
        print(
            f"{m}: ESS median {statistics.median(e):.1f}, secs median {statistics.median(t):.2f}"
            f" p90 {sorted(t)[int(0.9 * len(t))]:.2f}"
        )


# ---------------------------------------------------------------------------- accuracy


def _accuracy(pid: str) -> str:
    import mine_mistakes as M
    from big2._core import analyze

    d = decision(pid)
    s = state(pid)
    w = weights(s.current_player, True)
    # The grader's searches, sharing one resampled set (built at the first call).
    orig = M.puct_values

    def puct_values(st: Any, options: list[int], seed: int, belief: str = "net") -> Any:
        kw: dict[str, Any] = dict(
            algorithm="puct",
            net=M.NET,
            c_puct=M.PUCT_REF["c_puct"],
            belief="history",
            seed=seed,
            history=w,
            history_max_deals=SIZE,
            belief_candidates=SIZE,
        )
        probe = analyze(st, iterations=1, infoset_endgame=M.PUCT_REF["infoset_endgame"], **kw)
        if probe["exact"]:
            return {int(m["cards"]): (float(m["mean_score"]), 0.0) for m in probe["moves"]}, True
        out = {}
        for a in options:
            m = analyze(st, iterations=M.PUCT_REF["iterations"], root_move=int(a), **kw)
            m = m["moves"][0]
            out[int(a)] = (float(m["mean_score"]), float(m["score_ci95"]) / 1.96)
        return out, False

    M.puct_values = puct_values
    try:
        t0 = time.perf_counter()
        rec = M.label_puct(s, M._mask(d["rec"]["played"]), d["rec"]["seed"], belief="history")
    finally:
        M.puct_values = orig
    st = w.stats()
    rec.update(
        id=pid,
        wall=round(time.perf_counter() - t0, 4),
        evals=st["replay_evals"] + st["update_evals"],
        first_resample=st["last_resample"],
    )
    return json.dumps(rec)


def accuracy(a: argparse.Namespace) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"puct-{a.band}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x}
    todo = [p for p in ids(a.band, a.count) if p not in done]
    print(f"{a.band}: {len(done)} done, {len(todo)} to label", flush=True)
    t0 = time.perf_counter()
    with path.open("a", encoding="utf-8") as f, Pool(a.workers) as pool:
        for k, line in enumerate(pool.imap_unordered(_accuracy, todo), 1):
            f.write(line + "\n")
            f.flush()
            if k % 25 == 0:
                print(f"{k}/{len(todo)}, {time.perf_counter() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------- stability


def _stability(job: tuple[str, str, int]) -> str:
    from big2._core import analyze

    pid, mode, cand = job
    s = state(pid)
    out: dict[str, Any] = {
        "id": pid,
        "cards": sum(int(h).bit_count() for h in s.hands),
        "seeds": [],
    }
    for seed in range(SEEDS):
        w = weights(s.current_player, mode == "resample")
        t0 = time.perf_counter()
        r = analyze(
            s,
            algorithm="puct",
            net=str(NET),
            belief="history",
            history=w,
            iterations=SIMS,
            c_puct=2.5,
            seed=seed,
            infoset_endgame=12,
            history_max_deals=200_000 if mode == "listing" else SIZE,
            belief_candidates=cand,
        )
        best = r["moves"][0]
        st = w.stats()
        out["seeds"].append(
            {
                "best": int(best["cards"]),
                "ev": float(best["mean_score"]),
                "ess": r["belief_ess"],
                "exact": r["exact"],
                "secs": round(time.perf_counter() - t0, 4),
                "evals": st["replay_evals"] + st["update_evals"],
            }
        )
    return json.dumps(out)


def stability(a: argparse.Namespace) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    cand = a.candidates or (SIZE if a.mode == "resample" else 2048)
    tag = f"{a.band}-{a.mode}" + ("" if a.candidates is None else f"-c{a.candidates}")
    path = OUT / f"stab-{tag}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x}
    todo = [(p, a.mode, cand) for p in ids(a.band, a.count) if p not in done]
    print(f"{tag}: {len(done)} done, {len(todo)} to run", flush=True)
    t0 = time.perf_counter()
    with path.open("a", encoding="utf-8") as f, Pool(a.workers) as pool:
        for k, line in enumerate(pool.imap_unordered(_stability, todo), 1):
            f.write(line + "\n")
            f.flush()
            if k % 10 == 0:
                print(f"{k}/{len(todo)}, {time.perf_counter() - t0:.0f} s", flush=True)


# ---------------------------------------------------------------------------- time


def masks(line: str) -> str:
    """A positions line as ``parse_position`` words (Task 60's helper)."""
    import history_cheap as C

    return C.masks(line)


def _time(job: tuple[str, int, list[tuple[str, str]]]) -> list[str]:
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


def time_stage(a: argparse.Namespace) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    lines = {
        x.split("|")[0]: x for x in (POS / f"positions-{a.band}.txt").read_text().splitlines() if x
    }
    r = RESAMPLE
    head = (
        f"resample {SIMS} {SIZE} {a.candidates} 12 {r['resample_target_ess']} "
        f"{r['resample_drop']} {r['resample_swaps']} {r['resample_refresh']} "
        f"{r['resample_min_gain']} {r['resample_rounds']} {r['resample_max_evals']}"
    )
    todo = [(p, f"{head} {masks(lines[p])}") for p in ids(a.band, a.count)]
    path = OUT / f"{a.where}-{a.band}.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x}
    todo = [t for t in todo if t[0] not in done]
    print(f"{a.where} {a.band}: {len(done)} done, {len(todo)} to time", flush=True)
    chunks = [(a.where, k, todo[k : k + 2]) for k in range(0, len(todo), 2)]
    with path.open("a", encoding="utf-8") as f, Pool(a.workers) as pool:
        for n, out in enumerate(pool.imap_unordered(_time, chunks), 1):
            f.write("".join(x + "\n" for x in out))
            f.flush()
            if n % 5 == 0:
                print(f"  {2 * n}/{len(todo)}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="stage", required=True)
    for name in ("probe", "accuracy", "stability", "time"):
        q = sub.add_parser(name)
        q.add_argument("--band", required=True)
        q.add_argument("--count", type=int, default=None)
        q.add_argument("--workers", type=int, default=8)
        if name == "probe":
            q.add_argument("--size", type=int, default=SIZE)
            q.add_argument("--target", type=float, default=100.0)
            q.add_argument("--evals", type=int, default=100_000)
        if name == "stability":
            q.add_argument("--mode", choices=("resample", "blind", "listing"), required=True)
            q.add_argument("--candidates", type=int, default=None)
        if name == "time":
            q.add_argument("--where", choices=("native", "node"), required=True)
            q.add_argument("--candidates", type=int, default=2048)
    sub.add_parser("report")
    a = p.parse_args()
    if a.stage == "report":
        import history_resample_report as R

        R.report()
        return
    {"probe": probe, "accuracy": accuracy, "stability": stability, "time": time_stage}[a.stage](a)


if __name__ == "__main__":
    main()
