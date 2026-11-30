# ruff: noqa: E501  (markdown table rows in report)
"""Plan Task 62: the 36 review puzzles regraded with the hour-36 network, PUCT-2000 and history
search (Task 60's carried weights, Task 61's resampling).

    python experiments/review36_h36.py run    [--workers 8] [--only B3-02]
    python experiments/review36_h36.py report

``run`` takes the puzzles of ``runs/p6_mistakes/review36-regraded.json`` (2026-11-28: hour-24
network, PUCT-2000, belief network), replays each deal from its seed and grades every listed
answer with the reference of ``mine_mistakes.label_puct`` (PUCT-2000 per option with the root
fixed, c_puct 2.5, same seed per puzzle, exact endgame at 12 or fewer hidden cards) but with
the hour-36 network (``runs/p6_net/selfplay-h36.pknn``) for the priors, the search and the
history rule, and ``belief="history"``: one ``HistoryWeights`` for the puzzle's seat, carried
through the deal (``prepare`` at each of the seat's earlier turns, as in play) and resampled
as in Task 61 (512 deals, listing up to 512, target ESS 100, drop below e^-5, one card
traded). B3-02 is graded on 6 seeds (the old run's seed, then +1 to +5). Writes
``runs/p6_mistakes/review36-h36-history.json`` in the old file's format: ``old_*`` fields are
the hour-24 regrade's, ``review_*`` the 2026-11-27 review page's, ``new_*`` this run's.

``report`` writes the comparison table to ``runs/p6_mistakes/review36-h36-history.md`` and
stdout. A puzzle is a puzzle while the bot's move loses at least 2.75 points (D102's
inaccuracy line, as in ``docs/study-results/mistakes.md`` §1.1).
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

OLD = ROOT / "runs/p6_mistakes/review36-regraded.json"
OUT = ROOT / "runs/p6_mistakes/review36-h36-history.json"
REPORT = ROOT / "runs/p6_mistakes/review36-h36-history.md"
CANDIDATES = ROOT / "runs/p6_mistakes_pilot/candidates.json"
NET = "runs/p6_net/selfplay-h36.pknn"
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
PUZZLE_LINE = 2.75
MULTI_SEED = {"B3-02": 6}


def reference() -> str:
    return (
        f"puct:sims=2000,c_puct=2.5,belief=history,history=carried,resample=512/ess100/drop5,"
        f"listing<={SIZE},root=per-move,infoset_endgame=12,net={Path(NET).name}"
    )


def replay(ds: int, history: list[str]) -> tuple[Any, Any, int]:
    """The puzzle's state and its seat's history weights, carried through the deal."""
    import mine_mistakes as M
    from big2._core import HistoryWeights
    from big2.games.big2 import Rules

    s = Rules().new_deal(ds)
    seats = [None] * len(history)
    probe = Rules().new_deal(ds)
    for i, a in enumerate(history):
        seats[i] = probe.current_player
        probe.apply(M._mask(a))
    seat = probe.current_player
    w = HistoryWeights(str(ROOT / NET), seat, **RESAMPLE)
    for i, a in enumerate(history):
        if seats[i] == seat:
            w.prepare(s, max_deals=SIZE, candidates=SIZE, seed=ds * 1000 + i)
        s.apply(M._mask(a))
    return s, w, seat


def grade(s: Any, w: Any, played: int, seed: int, extra: list[int]) -> dict[str, Any]:
    """``mine_mistakes.label_puct`` with hour 36 and the carried, resampled history weights."""
    import mine_mistakes as M
    from big2._core import analyze

    def puct_values(st: Any, options: list[int], sd: int, belief: str = "net") -> Any:
        kw: dict[str, Any] = dict(
            algorithm="puct",
            net=M.NET,
            c_puct=M.PUCT_REF["c_puct"],
            belief="history",
            seed=sd,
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
            out[int(a)] = (
                float(m["moves"][0]["mean_score"]),
                float(m["moves"][0]["score_ci95"]) / 1.96,
            )
        return out, False

    orig_net, orig_pv = M.NET, M.puct_values
    M.NET, M.puct_values = str(ROOT / NET), puct_values
    try:
        rec = M.label_puct(s, played, seed, extra, belief="history")
    finally:
        M.NET, M.puct_values = orig_net, orig_pv
    rec["reference"] = reference()
    return rec


def _puzzle(old: dict[str, Any]) -> str:
    import mine_mistakes as M

    cands = {c["id"]: c for c in json.loads(CANDIDATES.read_text(encoding="utf-8"))}
    c = cands[old["source"]]
    ds, turn = c["position"]["seed"], old["turn"]
    assert len(old["history"]) == turn, old["id"]
    answers = [o["move"] for o in old["options"]]
    base_seed = ds * 1000 + turn * 2
    t0 = time.perf_counter()
    runs = []
    for k in range(MULTI_SEED.get(old["id"], 1)):
        s, w, seat = replay(ds, old["history"])
        assert seat == c["seat"], old["id"]
        lab = grade(s, w, M._mask(old["bot_move"]), base_seed + k, [M._mask(x) for x in answers])
        st = w.stats()
        lab["resample"] = st["last_resample"]
        lab["cards_left"] = sum(int(h).bit_count() for h in s.hands)
        runs.append(lab)
    lab = runs[0]
    new = {m["action"]: m for m in lab["moves"]}
    ranked = sorted(answers, key=lambda x: (new[x]["loss"], -new[x]["prior"]))
    base = new[ranked[0]]["loss"]
    options = []
    for o in old["options"]:
        x = o["move"]
        to_best = round(new[x]["loss"] - base, 4)
        row = {
            "move": x,
            "old_loss": o["new_loss"],
            "old_word": o["new_word"],
            "new_loss": to_best,
            "new_loss_se": new[x]["loss_se"],
            "new_word": M.grade_word(ranked.index(x), to_best),
            "new_ev": new[x]["ev"],
            "review_loss": o["old_loss"],
            "review_word": o["old_word"],
        }
        if len(runs) > 1:
            evs = []
            for r in runs:
                by = {m["action"]: m for m in r["moves"]}
                evs.append(by[x]["ev"])
            row["seed_evs"] = evs
        options.append(row)
    if len(runs) > 1:
        bests = []
        for i in range(len(runs)):
            evs = {o["move"]: o["seed_evs"][i] for o in options}
            b = max(evs.values())
            bests.append(b)
            for o in options:
                o.setdefault("seed_losses", []).append(round(b - o["seed_evs"][i], 4))
    rec = {
        "id": old["id"],
        "source": old["source"],
        "band": old["band"],
        "seat": old["seat"],
        "turn": turn,
        "history": old["history"],
        "bot_move": old["bot_move"],
        "old_best": old["new_best"],
        "new_best": ranked[0],
        "best_changed": ranked[0] != old["new_best"],
        "best_outside_answers": lab["best"] if lab["best"] not in answers else None,
        "bot_old_loss": old["bot_new_loss"],
        "bot_new_loss": round(new[old["bot_move"]]["loss"] - base, 4),
        "exact": lab["exact"],
        "flat": lab["flat"],
        "options": options,
        "reference": lab["reference"],
        "review_best": old["old_best"],
        "bot_review_loss": old["bot_old_loss"],
        "cards_left": lab["cards_left"],
        "resample": lab["resample"],
        "seeds": [base_seed + k for k in range(len(runs))],
        "seconds": round(time.perf_counter() - t0, 2),
    }
    return json.dumps(rec)


def run(a: argparse.Namespace) -> None:
    olds = json.loads(OLD.read_text(encoding="utf-8"))
    if a.only:
        olds = [o for o in olds if o["id"] in a.only]
    done: dict[str, Any] = {}
    part = OUT.with_suffix(".jsonl")
    if part.exists():
        done = {
            json.loads(x)["id"]: json.loads(x)
            for x in part.read_text(encoding="utf-8").splitlines()
            if x
        }
    todo = [o for o in olds if o["id"] not in done]
    print(f"{len(done)} done, {len(todo)} to grade, {a.workers} workers", flush=True)
    with part.open("a", encoding="utf-8") as f, Pool(a.workers) as pool:
        for line in pool.imap_unordered(_puzzle, todo):
            r = json.loads(line)
            done[r["id"]] = r
            f.write(line + "\n")
            f.flush()
            print(
                f"{r['id']}: best {r['old_best']} -> {r['new_best']}; bot {r['bot_move']} "
                f"{r['bot_old_loss']:.1f} -> {r['bot_new_loss']:.1f} ({r['seconds']} s)",
                flush=True,
            )
    if not a.only:
        order = [o["id"] for o in json.loads(OLD.read_text(encoding="utf-8"))]
        OUT.write_text(json.dumps([done[i] for i in order], indent=1), encoding="utf-8")
        print(f"wrote {OUT}")


def report(_: argparse.Namespace) -> str:
    rs = json.loads(OUT.read_text(encoding="utf-8"))
    lines = [
        "| puzzle | cards left | best (hour 24) | best (hour 36 + history) | bot's move | bot loss h24 | bot loss h36 | words changed | puzzle? |",
        "|---|---:|---|---|---|---:|---:|---:|---|",
    ]
    changed_best, stop, become, words, answers = [], [], [], 0, 0
    for r in rs:
        was = r["bot_old_loss"] >= PUZZLE_LINE
        now = r["bot_new_loss"] >= PUZZLE_LINE
        wc = [o for o in r["options"] if o["new_word"] != o["old_word"]]
        words += len(wc)
        answers += len(r["options"])
        if r["best_changed"]:
            changed_best.append(r["id"])
        if was and not now:
            stop.append(r["id"])
        if now and not was:
            become.append(r["id"])
        tag = {
            (True, True): "yes",
            (False, False): "no",
            (True, False): "**stops**",
            (False, True): "**becomes**",
        }[(was, now)]
        best_new = r["new_best"] if not r["best_changed"] else f"**{r['new_best']}**"
        lines.append(
            f"| {r['id']} | {r['cards_left']} | {r['old_best']} | {best_new} | {r['bot_move']} | "
            f"{r['bot_old_loss']:.1f} | {r['bot_new_loss']:.1f} | {len(wc)} of {len(r['options'])} | {tag} |"
        )
    secs = [r["seconds"] for r in rs]
    summary = [
        "",
        f"- Best answer changes in {len(changed_best)} of {len(rs)}: {', '.join(changed_best) or 'none'}.",
        f"- Stop being puzzles (bot's loss falls under {PUZZLE_LINE}): {', '.join(stop) or 'none'}.",
        f"- Become puzzles (bot's loss rises to {PUZZLE_LINE} or more): {', '.join(become) or 'none'}.",
        f"- Grade words change for {words} of {answers} answers (vs the hour-24 regrade).",
        f"- Best move outside the listed answers: "
        f"{', '.join(r['id'] + ' (' + r['best_outside_answers'] + ')' for r in rs if r['best_outside_answers']) or 'none'}.",
        f"- Exact endgame used: {sum(r['exact'] for r in rs)}; flat: {sum(r['flat'] for r in rs)}.",
        f"- Seconds a puzzle (one seed): median {statistics.median(secs):.1f}, max {max(secs):.1f}.",
    ]
    for r in rs:
        if "seed_losses" in r["options"][0]:
            summary.append(
                f"- {r['id']} over {len(r['seeds'])} seeds (loss to the best of each seed):"
            )
            for o in r["options"]:
                ls = o["seed_losses"]
                summary.append(
                    f"  - {o['move']}: mean {statistics.mean(ls):.2f}, range {min(ls):.2f}-{max(ls):.2f} "
                    f"(hour 24: {o['old_loss']:.2f}, review: {o['review_loss']:.2f})"
                )
    text = "\n".join(lines + summary) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text)
    return text


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["run", "report"])
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HKQ_THREADS", "8")))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    {"run": run, "report": report}[a.stage](a)


if __name__ == "__main__":
    main()
