# ruff: noqa: E501  (markdown table rows in report)
"""Plan Task 66: every shipped Big 2 puzzle regraded under the rules of 2026-12-01 (頂大
optional, 包 ``duty``, A-2-3-4-5 the top straight: the engine defaults since 028314d) with the
包-trained network at hour 72 (``runs/selfplay_bao2/hour_72.pt``, exported to
``runs/p6_net/selfplay-bao2-h72.pknn``).

    python experiments/regrade_bao.py review36            # the 36 review puzzles
    python experiments/regrade_bao.py trees [--spares B]  # the deal puzzles' trees
    python experiments/regrade_bao.py spot                # bot-mistake spot puzzles
    python experiments/regrade_bao.py pool                # pool spot puzzles + hk-games hand drills
    python experiments/regrade_bao.py build               # the new files and the counts
    python experiments/regrade_bao.py report              # markdown tables (stdout + file)

The grader is Task 62/63's with hour 72 in place of hour 36 (``review36_h36.NET`` is set here,
at import, so spawned workers see it too): PUCT-2000 per option with the root fixed, c_puct
2.5, ``belief="history"`` with carried and resampled weights, exact endgame at 12 or fewer
hidden cards. The positions stay the source games' positions (bot games played under the old
rules); a puzzle whose actions are not legal under the new rules is dropped. Scope
(orchestrator, 2026-12-03, option a): what ships, not every decision behind it.

- ``trees``: the trees behind ``drills/big2-deals-v1.json.gz`` (2,380 deal-seats; from
  ``trees-h36.jsonl`` and ``trees-h36-new.jsonl``). Every node with two or more legal moves
  under the new rules is graded here, the main line included; nodes forced under the old rules
  that now have a choice (the old 頂大 spots: pass or a lower single) are graded too and
  marked ``was_forced`` (they have no tree children for the new options). Played move: the
  main line's, or the tree's stand-in top move; extra options: the old options and children.
  ``--spares <bands>`` also grades the qualifying deal-seats Task 44 did not ship, for refills.
- ``spot``: the 3,092 ``bot_mistake`` spot puzzles of ``drills/big2-puzzles-v2.json``, solved
  as Task 44 did (two new seeds at 8,000 simulations, carried history weights).
- ``pool``: the 1,107 ``pool`` spot puzzles of v2 (no history: belief network, PUCT-2000) and
  the 10 hand drills of hk-games (``app/src/drills/big2.json``, copied to
  ``runs/p6_bao72/hand-drills-in.json``), the drills on 3 seeds.
- ``build``: ``drills/big2-deals-v2.json.gz``, ``drills/big2-puzzles-v3.json``,
  ``runs/p6_bao72/hand-drills.json`` and ``runs/p6_bao72/counts.json``. Spot puzzles get
  the deal-start fix (hk-games E16): ``position.start`` is the true deal start (13 cards each,
  the 3♦ holder to lead) and ``history`` every action before the spot; every option carries
  its ``ev``. A puzzle is kept (same best), re-answered (best changed, still clear) or dropped.

``BIG2_REGRADE=88`` (hk-games Task R67) runs the same stages on what Task 66 shipped instead
(``drills/big2-deals-v2.json.gz`` seats, ``drills/big2-puzzles-v3.json``) with the app's
hour-88 network (``runs/p6_net/selfplay-bao2-h88.pknn``, the bytes of
``models/big2-selfplay.pknn``), every legal move graded at each spot and tree node (so the app
grades any answer from stored data), into ``runs/p6_bao88``; ``build`` writes
``drills/big2-deals-v3.json.gz`` and ``drills/big2-puzzles-v4.json``. The hand drills' input
there is the hk-games pool's 10 ``hand`` rows. Unset, everything is Task 66's.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import zlib
from collections import Counter
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "python"))
if os.environ.get("BIG2_SITE"):  # a separate build, so a rebuild of this checkout never hits a job
    sys.path.insert(0, os.environ["BIG2_SITE"])
    import big2._core  # noqa: E402,F401

import review36_h36 as R  # noqa: E402

H88 = os.environ.get("BIG2_REGRADE") == "88"  # hk-games Task R67 (module docstring)
TAG = "88" if H88 else "72"
ALL_LEGAL = H88  # every legal move graded, not only the old options and the top priors
R.NET = f"runs/p6_net/selfplay-bao2-h{TAG}.pknn"  # the grader's network (module docstring)
OUT = ROOT / f"runs/p6_bao{TAG}"
R.OLD = ROOT / "runs/p6_mistakes/review36-h36-history.json"  # the hour-36 regrade is "old" now
R.OUT = OUT / f"review36-bao{TAG}.json"
R.REPORT = OUT / f"review36-bao{TAG}.md"

# the shipped files regraded ("V1"/"V2" are Task 66's names; with H88 they are v2 and v3)
DEALS_V1 = ROOT / ("drills/big2-deals-v2.json.gz" if H88 else "drills/big2-deals-v1.json.gz")
SPOT_V2 = ROOT / ("drills/big2-puzzles-v3.json" if H88 else "drills/big2-puzzles-v2.json")
SPOT_DEEP = ROOT / "runs/p6_mistakes/spot-deep.jsonl"
HAND_IN = OUT / "hand-drills-in.json"
TREES_IN = [
    ROOT / "runs/p6_branches/full/trees-h36.jsonl",
    ROOT / "runs/p6_branches/full/trees-h36-new.jsonl",
]
TREES_OUT = OUT / f"trees-bao{TAG}.jsonl"
SPOT_OUT = OUT / f"spot-bao{TAG}.jsonl"
POOL_OUT = OUT / f"pool-bao{TAG}.jsonl"
DEALS_OUT = ROOT / ("drills/big2-deals-v3.json.gz" if H88 else "drills/big2-deals-v2.json.gz")
SPOT_FILE = ROOT / ("drills/big2-puzzles-v4.json" if H88 else "drills/big2-puzzles-v3.json")
HAND_OUT = OUT / "hand-drills.json"
COUNTS = OUT / "counts.json"
REPORT = OUT / "report.md"
BANDS = ["net-t4.34", "easy", "medium", "hard", "net-t1", "expert", "net"]
HAND_SEEDS = 3


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def log(msg: str) -> None:
    print(f"{time.strftime('%H:%M:%S')} {msg}", flush=True)


def cards_of(action: dict[str, Any]) -> str:
    """``"pass"`` or the card string of an app action."""
    return "pass" if action["type"] == "action.pass" else " ".join(action["cards"])


def legal_prefix(ds: int, actions: list[str]) -> int:
    """How many of ``actions`` replay legally from deal ``ds`` under the current rules."""
    import mine_mistakes as M
    from big2.games.big2 import Rules

    s = Rules().new_deal(ds)
    for i, a in enumerate(actions):
        if s.is_terminal or M._mask(a) not in {int(x) for x in s.legal_actions()}:
            return i
        s.apply(M._mask(a))
    return len(actions)


def state_after(ds: int, actions: list[str]) -> Any:
    import mine_mistakes as M
    from big2.games.big2 import Rules

    s = Rules().new_deal(ds)
    for a in actions:
        s.apply(M._mask(a))
    return s


def deal_start(ds: int) -> dict[str, Any]:
    """The true deal start in the drill ``start`` shape (13 cards each, the leader to act)."""
    import mine_mistakes as M
    from big2.games.big2 import Rules

    p = M.position(Rules().new_deal(ds))
    return {"current_player": p["current_player"], "hands": p["hands"]}


# -- trees (deal puzzles) ----------------------------------------------------------------


def shipped_seats() -> list[tuple[str, int, int]]:
    ps = json.loads(gzip.decompress(DEALS_V1.read_bytes()).decode("utf-8"))
    return [(p["band"], p["position"]["seed"], p["seat"]) for p in ps]


def prune(t: dict[str, Any], nodes: dict[str, Any]) -> dict[str, Any]:
    """``nodes`` without the ones the root no longer reaches, children pointing only at nodes
    kept (or the end)."""
    import branch_explore as BE

    keep: dict[str, Any] = {}
    stack = [t["root"]]
    while stack:
        k = stack.pop()
        if k in keep or k not in nodes:
            continue
        n = nodes[k]
        n["children"] = {c: v for c, v in n["children"].items() if v == BE.B.END or v in nodes}
        keep[k] = n
        stack.extend(v for v in n["children"].values() if v != BE.B.END)
    return {k: keep[k] for k in nodes if k in keep}


def regrade_tree(job: tuple[dict[str, Any], list[str]]) -> str:
    """One deal-seat's tree graded under the new rules with hour 72 (module docstring)."""
    import branch_explore as BE
    import branch_regrade_h36 as BR
    import mine_mistakes as M

    t, main = job
    t0 = time.perf_counter()
    ds, seat = t["deal_id"], t["seat"]
    base = {k: v for k, v in t.items() if k not in ("nodes", "reference", "seconds", "grade_s")}
    ok = legal_prefix(ds, main)
    if ok < len(main) or not state_after(ds, main).is_terminal:
        return json.dumps({**base, "dropped": f"main line illegal at action {ok}", "nodes": {}})
    carried = BR.Carried(ds, seat)
    nodes: dict[str, Any] = {}
    illegal = opened = graded = 0
    grade_s = 0.0
    for k, n in sorted(t["nodes"].items(), key=lambda kv: kv[1]["turn"]):
        if legal_prefix(ds, n["history"]) < len(n["history"]):
            illegal += 1
            continue
        s = state_after(ds, n["history"])
        assert s.current_player == seat, (ds, seat, k)
        legal = [int(a) for a in s.legal_actions()]
        old_forced = n["trivial"] == "forced"
        if len(legal) == 1:
            nodes[k] = (
                {**n, "trivial": "forced"}
                if old_forced
                else {
                    **{kk: v for kk, v in n.items() if kk not in ("options", "exact", "theme")},
                    "old_options": n.get("options"),
                    "old_trivial": n["trivial"],
                    "trivial": "forced",
                }
            )
            continue
        if n["main_line"]:
            top = main[n["turn"]]
        elif old_forced:
            top = next(iter(n["children"]))
        else:
            top = max(n["options"], key=lambda o: o["rung_prob"])["cards"]
        extra = [o["cards"] for o in n.get("options") or []] + list(n["children"])
        extra = [x for x in dict.fromkeys(extra) if M._mask(x) in legal]
        tg = time.perf_counter()
        w = carried.weights(n["history"])
        opts = [M._mask(x) for x in extra] + (legal if ALL_LEGAL else [])
        lab = R.grade(s, w, M._mask(top), zlib.crc32(k.encode()), opts)
        grade_s += time.perf_counter() - tg
        graded += 1
        opened += old_forced
        hour24 = BR._hour24_policy(t, s)
        rec = {kk: v for kk, v in n.items() if kk not in ("options", "trivial", "exact", "theme")}
        rec.update(
            old_options=n.get("options"),
            old_trivial=n["trivial"],
            was_forced=old_forced,
            legal_count=len(legal),
            trivial="flat" if lab["flat"] else None,
            theme=BE.theme(s, lab["moves"], seat),
            exact=lab["exact"],
            options=BE.options_out(lab["moves"], *hour24),
            resample=w.stats()["last_resample"],
            seconds=lab.get("seconds"),
        )
        nodes[k] = rec
    out = {
        **base,
        "reference": R.reference() + ",rules=2026-12-01",
        "graded_bao": graded,
        "opened": opened,
        "illegal_nodes": illegal,
        "grade_s": round(grade_s, 2),
        "seconds": round(time.perf_counter() - t0, 2),
        "nodes": prune(t, nodes),
    }
    return json.dumps(out)


def tree_jobs(spare_bands: list[str]) -> list[tuple[dict[str, Any], list[str]]]:
    """``(tree, main line cards)`` for the shipped deal-seats (and spares of ``spare_bands``)."""
    import mistake_puzzles as MP

    ship = set(shipped_seats())
    trees = {(t["band"], t["deal_id"], t["seat"]): t for p in TREES_IN for t in read(p)}
    keys = [k for k in trees if k in ship]
    if spare_bands:
        infos = [MP.seat_info(t) for k, t in trees.items() if k[0] in spare_bands and k not in ship]
        keys += [(i["band"], i["deal_id"], i["seat"]) for i in infos if i["sharp"] >= 3]
    lines = {b: MP.deal_lines(b) for b in {k[0] for k in keys}}
    return [(trees[k], [r["played"] for r in lines[k[0]][k[1]]]) for k in keys]


def trees(a: argparse.Namespace) -> None:
    jobs = tree_jobs([b for b in a.spares.split(",") if b])
    done = {(t["band"], t["deal_id"], t["seat"]) for t in read(TREES_OUT)}
    todo = [j for j in jobs if (j[0]["band"], j[0]["deal_id"], j[0]["seat"]) not in done]
    if a.limit:
        todo = todo[:: max(1, len(todo) // a.limit)][: a.limit]
    log(f"trees: {len(todo)} to grade ({len(done)} done), {a.workers} workers")
    t0 = time.perf_counter()
    with TREES_OUT.open("a", encoding="utf-8") as f, Pool(a.workers) as pl:
        for n, text in enumerate(pl.imap_unordered(regrade_tree, todo), 1):
            f.write(text + "\n")
            f.flush()
            if n % 10 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)} trees, {time.perf_counter() - t0:.0f} s")


# -- spot puzzles ------------------------------------------------------------------------


def solve_spot(c: dict[str, Any]) -> str:
    """One bot-mistake spot re-solved as Task 44's deeper solve, under the new rules."""
    import branch_explore as BE
    import mine_mistakes as M
    import mistake_puzzles as MP

    t0 = time.perf_counter()
    ds, turn, hist = c["deal_id"], c["turn"], c["history"]
    base = {"id": c["id"], "band": c["band"], "deal_id": ds, "turn": turn, "seat": c["seat"],
            "played": c["played"], "old_best": c["moves"][0]["action"], "history": hist}  # fmt: skip
    if legal_prefix(ds, hist + [c["played"]]) < len(hist) + 1:
        return json.dumps({**base, "dropped": "illegal under the new rules"})
    s, w, seat = R.replay(ds, hist)
    assert seat == c["seat"], c["id"]
    legal = {int(x) for x in s.legal_actions()}
    if len(legal) == 1:
        return json.dumps({**base, "dropped": "forced under the new rules"})
    extra = [M._mask(m["action"]) for m in c["moves"] if M._mask(m["action"]) in legal]
    extra += sorted(legal) if ALL_LEGAL else []
    pri24 = M.priors(s)
    seed = ds * 1000 + turn * 2
    M.PUCT_REF["iterations"] = MP.DEEP_ITERATIONS
    try:
        runs = [R.grade(s, w, M._mask(c["played"]), seed + off, extra) for off in MP.SEED_OFFSETS]
    finally:
        M.PUCT_REF["iterations"] = 2000
    rows = merge(runs, pri24)
    return json.dumps(
        {
            **base,
            "deep_bests": [r["best"] for r in runs],
            "agree": all(r["best"] == rows[0]["action"] for r in runs),
            "moves": rows,
            "theme": BE.theme(s, rows, seat),
            "position": M.position(s),
            "legal_count": len(legal),
            "exact": bool(runs[0]["exact"]),
            "seconds": round(time.perf_counter() - t0, 2),
        }
    )


def merge(runs: list[dict[str, Any]], pri24: dict[int, float]) -> list[dict[str, Any]]:
    """Moves best first: mean EV over the seeds, loss to the best mean, the hour-24 rungs'
    probabilities (Task 44's ``solve_spot``)."""
    import branch_explore as BE
    import mine_mistakes as M

    ev: dict[str, list[tuple[float, float]]] = {}
    for r in runs:
        for m in r["moves"]:
            ev.setdefault(m["action"], []).append((m["ev"], m["se"]))
    mean = {a: sum(v for v, _ in x) / len(x) for a, x in ev.items()}
    se = {a: (sum(e * e for _, e in x) ** 0.5) / len(x) for a, x in ev.items()}
    top = max(mean, key=lambda a: mean[a])
    rungs = {name: BE.softmax_t(pri24, t) for name, t in BE.TEMPS.items()}
    rows = []
    for a in sorted(mean, key=lambda a: -mean[a]):
        m = M._mask(a)
        rows.append(
            {
                "action": a,
                "ev": round(mean[a], 4),
                "loss": round(mean[top] - mean[a], 4),
                "loss_se": 0.0 if a == top else round((se[a] ** 2 + se[top] ** 2) ** 0.5, 4),
                "prior": round(pri24.get(m, 0.0), 6),
                "rung_probs": {k: round(v.get(m, 0.0), 6) for k, v in rungs.items()},
            }
        )
    return rows


def spot(a: argparse.Namespace) -> None:
    ship = {
        d["id"]
        for d in json.loads(SPOT_V2.read_text(encoding="utf-8"))
        if d["origin"] == "bot_mistake"
    }
    done = {r["id"] for r in read(SPOT_OUT)}
    cands = [r for r in read(SPOT_DEEP) if r["id"] in ship and r["id"] not in done]
    if a.limit:
        cands = cands[:: max(1, len(cands) // a.limit)][: a.limit]
    log(f"spot: {len(cands)} to solve ({len(done)} done), {a.workers} workers")
    t0 = time.perf_counter()
    with SPOT_OUT.open("a", encoding="utf-8") as f, Pool(a.workers) as pl:
        for n, text in enumerate(pl.imap_unordered(solve_spot, cands, chunksize=2), 1):
            f.write(text + "\n")
            f.flush()
            if n % 50 == 0 or n == len(cands):
                log(f"  {n}/{len(cands)}, {time.perf_counter() - t0:.0f} s")


# -- pool spot puzzles and hand drills (positions without history) ------------------------


def solve_position(job: tuple[dict[str, Any], int]) -> str:
    """A puzzle stored as a mid-deal ``start`` (no history) re-solved at PUCT-2000 with the
    belief network, on ``seeds`` seeds (EVs averaged)."""
    import mine_mistakes as M
    from big2._core import Big2State
    from big2.games.big2 import Rules

    p, seeds = job
    t0 = time.perf_counter()
    st = p["position"]["start"]
    cp = st.get("current_play")
    cur = None if cp is None else (cp["player"], M._mask(" ".join(cp["cards"])))
    hands = [M._mask(" ".join(h)) for h in st["hands"]]
    s = Big2State.from_position(hands, st["current_player"], cur, **Rules().kwargs())
    for h in p["position"].get("history") or []:
        s.apply(M._mask(cards_of(h["action"])))
    legal = {int(x) for x in s.legal_actions()}
    old = [cards_of(x["action"]) for x in p["answers"]]
    base = {"id": p["id"], "old_best": old[0], "old_answers": old}
    if any(M._mask(x) not in legal for x in old):
        return json.dumps({**base, "dropped": "an answer is illegal under the new rules"})
    if len(legal) == 1:
        return json.dumps({**base, "forced": True})
    orig = M.NET
    M.NET = str(ROOT / R.NET)
    try:
        runs = [
            M.label_puct(
                s,
                M._mask(old[0]),
                zlib.crc32(p["id"].encode()) + k,
                [M._mask(x) for x in old] + (sorted(legal) if ALL_LEGAL else []),
                belief="net",
            )  # fmt: skip
            for k in range(seeds)
        ]
    finally:
        M.NET = orig
    pri24 = M.priors(s)
    rows = merge(runs, pri24)
    second = rows[1] if len(rows) > 1 else None
    return json.dumps(
        {
            **base,
            "forced": False,
            "new_best": rows[0]["action"],
            "seed_bests": [r["best"] for r in runs],
            "flat": runs[0]["flat"],
            "moves": rows,
            "legal_count": len(legal),
            "clear": second is not None
            and second["loss"] >= 2.75
            and second["loss"] - 1.96 * second["loss_se"] > 0,
            "seconds": round(time.perf_counter() - t0, 2),
        }
    )


def pool(a: argparse.Namespace) -> None:
    v2 = [d for d in json.loads(SPOT_V2.read_text(encoding="utf-8")) if d["origin"] == "pool"]
    hand = json.loads(HAND_IN.read_text(encoding="utf-8"))
    done = {r["id"] for r in read(POOL_OUT)}
    todo = [(d, HAND_SEEDS) for d in hand if d["id"] not in done]
    todo += [(d, 1) for d in v2 if d["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    log(f"pool: {len(todo)} to solve ({len(done)} done), {a.workers} workers")
    with POOL_OUT.open("a", encoding="utf-8") as f, Pool(a.workers) as pl:
        for n, text in enumerate(pl.imap_unordered(solve_position, todo, chunksize=4), 1):
            f.write(text + "\n")
            f.flush()
            if n % 100 == 0 or n == len(todo):
                log(f"  {n}/{len(todo)}")


# -- the files ---------------------------------------------------------------------------


def with_ev(options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Deal-puzzle options in design §7's shape plus each option's ``ev`` (hk-games E16)."""
    return [
        {
            "action": o["action"],
            "ev": o["ev"],
            "loss": o["loss"],
            "loss_se": o["loss_se"],
            "grade": o["grade"],
            "reasons": [],
        }  # fmt: skip
        for o in options
    ]


def deal_verdict(old: dict[str, Any] | None, new: dict[str, Any] | None) -> str:
    """keep (every main-line decision keeps its best move), reanswer (some best changed),
    drop (no longer 3 sharp decisions or not legal), new (a refill)."""
    if new is None:
        return "drop"
    if old is None:
        return "new"
    ob = {
        d["turn"]: d["options"][0]["action"] for d in old["decisions"] if d["trivial"] != "forced"
    }
    nb = {
        d["turn"]: d["options"][0]["action"] for d in new["decisions"] if d["trivial"] != "forced"
    }
    return "keep" if all(nb.get(t) == b for t, b in ob.items()) else "reanswer"


def build_deals() -> dict[str, Any]:
    import mistake_puzzles as MP
    from big2.teach import drills
    from big2.teach.grading import puzzles as P

    old = {p["id"]: p for p in json.loads(gzip.decompress(DEALS_V1.read_bytes()).decode("utf-8"))}
    ts = [t for t in read(TREES_OUT) if "dropped" not in t]
    dropped_illegal = sum("dropped" in t for t in read(TREES_OUT))
    lines = {b: MP.deal_lines(b) for b in BANDS}
    MP.clean_options = with_ev  # the options keep their EVs
    res = MP.build_deals(ts, lines)
    ps = res["puzzles"]
    from big2._core import format_cards
    from big2.games.big2 import Rules

    for p in ps:
        if p["id"] in old:
            p["prev_elo"] = old[p["id"]]["elo"]
        # The app engine deals a seed differently (Task 66b, experiments/deals_initial_hands.py):
        # without the lab's hands, hk-games' import-deals rejects every row (hk-games Task R67b).
        hands = Rules().new_deal(p["position"]["seed"]).hands
        p["position"]["initial_hands"] = [format_cards(h).split() for h in hands]
    bad = {p["id"]: e for p in ps if (e := MP.validate_deal(p))}
    if bad:
        raise SystemExit(f"invalid deal puzzles: {dict(list(bad.items())[:3])}")
    new = {p["id"]: p for p in ps}
    verdicts = Counter(deal_verdict(old.get(i), new.get(i)) for i in set(old) | set(new))
    text = json.dumps(ps, separators=(",", ":")) + "\n"
    DEALS_OUT.write_bytes(gzip.compress(text.encode("utf-8"), 9, mtime=0))
    c = P.count_shortfalls(ps, BANDS, drills.THEMES)
    nodes = [n for t in ts for n in t["nodes"].values()]
    opened = [n for n in nodes if n.get("was_forced")]
    c.update(
        verdicts=dict(verdicts),
        dropped_illegal_main_line=dropped_illegal,
        illegal_nodes=sum(t["illegal_nodes"] for t in ts),
        slope_per_elo=res["slope"],
        trees=len(ts),
        graded=sum(t["graded_bao"] for t in ts),
        opened=len(opened),
        opened_main_line=sum(n["main_line"] for n in opened),
        opened_best_changed=sum(
            n["options"][0]["cards"] != next(iter(n["children"])) for n in opened
        ),
        opened_flat=sum(n["trivial"] == "flat" for n in opened),
        newly_forced=sum(
            n["trivial"] == "forced" and n.get("old_trivial") not in (None, "forced") for n in nodes
        ),
        thread_hours=sum(t["seconds"] for t in ts) / 3600,
        file_mb=round(DEALS_OUT.stat().st_size / 1e6, 1),
        by_band={
            b: dict(
                Counter(
                    deal_verdict(old.get(i), new.get(i))
                    for i in set(old) | set(new)
                    if (old.get(i) or new.get(i))["band"] == b
                )
            )  # fmt: skip
            for b in BANDS
        },
        elo_bracket_changed=sum(
            int(p["elo"] // 400) != int(p["prev_elo"] // 400) for p in ps if "prev_elo" in p
        ),
    )
    return c


def answers_of(moves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    import mistake_puzzles as MP

    return [
        {"action": MP.drill_action(o["action"]), "grade": o["grade"], "ev": o["ev"], "reasons": []}
        for o in MP.words(moves)
    ]


def check_drill(d: dict[str, Any], at: dict[str, Any]) -> list[str]:
    """``drills.validate_drill`` on the drill as seen at the spot (``at``: the position after
    the history), plus: the deal start holds 13 cards a seat."""
    from big2.teach import drills

    seen = {**d, "position": {**d["position"], "start": at}}
    err = drills.validate_drill(seen)
    if d["position"]["history"] and any(len(h) != 13 for h in d["position"]["start"]["hands"]):
        err.append("the start is not a deal start")
    return err


def build_spot() -> dict[str, Any]:
    import mistake_puzzles as MP
    from big2.teach import drills, puzzle_elo
    from big2.teach.grading import puzzles as P

    v2 = {d["id"]: d for d in json.loads(SPOT_V2.read_text(encoding="utf-8"))}
    spots = read(SPOT_OUT)
    pools = {r["id"]: r for r in read(POOL_OUT)}
    verdicts: dict[str, Counter] = {"bot_mistake": Counter(), "pool": Counter()}
    ok = [
        r for r in spots
        if "dropped" not in r and r["agree"] and MP.is_clear(r["moves"], r["played"])
    ]  # fmt: skip
    slope = puzzle_elo.fit_slope([MP.words(r["moves"]) for r in ok])
    out = []
    for r in spots:
        if r not in ok:
            verdicts["bot_mistake"]["drop"] += 1
            continue
        verdicts["bot_mistake"][
            "keep" if r["moves"][0]["action"] == r["old_best"] else "reanswer"
        ] += 1
        d = MP.spot_drill(r, slope)
        d["answers"] = answers_of(r["moves"])
        d["position"]["start"] = deal_start(r["deal_id"])
        d["prev_rating"] = v2[r["id"]]["rating"]
        at = {k: v for k, v in r["position"].items() if v is not None}
        out.append((d, at))
    for i, d0 in v2.items():
        if d0["origin"] != "pool":
            continue
        r = pools[i]
        if r.get("dropped") or r["forced"] or not r["clear"]:
            verdicts["pool"]["drop"] += 1
            continue
        verdicts["pool"]["keep" if r["new_best"] == r["old_best"] else "reanswer"] += 1
        d = {**d0, "answers": answers_of(r["moves"]), "brilliant_answers": []}
        out.append((d, d0["position"]["start"]))
    seen: set[str] = set()
    final = []
    for d, at in out:
        k = MP.position_key(
            {"hands": at["hands"], "current_play": at.get("current_play")}, d["seat"]
        )
        if k in seen:
            continue
        seen.add(k)
        if e := check_drill(d, at):
            raise SystemExit(f"invalid drill {d['id']}: {e}")
        final.append(d)
    final.sort(key=lambda d: (d["rating"], d["id"]))
    SPOT_FILE.write_text(json.dumps(final, separators=(",", ":")) + "\n", encoding="utf-8")
    c = P.count_shortfalls([{**d, "themes": [d["skill"]]} for d in final], BANDS, drills.THEMES)
    c.update(
        verdicts={k: dict(v) for k, v in verdicts.items()},
        dropped_reasons=dict(Counter(r["dropped"] for r in spots if "dropped" in r)),
        disagree=sum(1 for r in spots if "dropped" not in r and not r["agree"]),
        deduped=len(out) - len(final),
        slope_per_elo=slope,
        thread_hours=(
            sum(r.get("seconds", 0) for r in spots)
            + sum(r.get("seconds", 0) for r in pools.values())
        )
        / 3600,
    )
    return c


def build_hand() -> dict[str, Any]:
    import mistake_puzzles as MP

    hand = json.loads(HAND_IN.read_text(encoding="utf-8"))
    pools = {r["id"]: r for r in read(POOL_OUT)}
    rows = []
    for d in hand:
        r = pools[d["id"]]
        row = {"id": d["id"], "old_best": r["old_best"], "old_gap": d.get("solver", {}).get("gap")}
        if r.get("dropped") or r["forced"]:
            row["verdict"] = "drop"
        else:
            ms = MP.words(r["moves"])
            row.update(
                new_best=r["new_best"],
                gap=ms[1]["loss"] if len(ms) > 1 else None,
                gap_se=ms[1]["loss_se"] if len(ms) > 1 else None,
                seed_bests=r["seed_bests"],
                answers=answers_of(r["moves"]),
                verdict="keep" if r["new_best"] == r["old_best"] else "reanswer",
            )
        rows.append(row)
    HAND_OUT.write_text(json.dumps(rows, indent=1, ensure_ascii=False), encoding="utf-8")
    return {"verdicts": dict(Counter(r["verdict"] for r in rows)), "rows": [
        {k: r.get(k) for k in ("id", "old_best", "new_best", "old_gap", "gap", "gap_se", "verdict")} for r in rows
    ]}  # fmt: skip


def build(a: argparse.Namespace) -> None:
    c = {"deals": build_deals(), "spot": build_spot(), "hand": build_hand()}
    COUNTS.write_text(json.dumps(c, indent=1), encoding="utf-8")
    print(json.dumps(c, indent=1))


def report(a: argparse.Namespace) -> None:
    c = json.loads(COUNTS.read_text(encoding="utf-8"))
    d, s, h = c["deals"], c["spot"], c["hand"]
    md = [
        "| set | before | kept | re-answered | dropped | after |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    v = d["verdicts"]
    md.append(
        f"| deal puzzles | {v.get('keep', 0) + v.get('reanswer', 0) + v.get('drop', 0):,} | {v.get('keep', 0):,} | {v.get('reanswer', 0):,} | {v.get('drop', 0):,} | {d['total']:,} (refills {v.get('new', 0)}) |"
    )
    for k, name in (("bot_mistake", "spot, bot mistakes"), ("pool", "spot, old pool")):
        x = s["verdicts"][k]
        md.append(
            f"| {name} | {sum(x.values()):,} | {x.get('keep', 0):,} | {x.get('reanswer', 0):,} | {x.get('drop', 0):,} | |"
        )
    hv = h["verdicts"]
    md.append(
        f"| hk-games hand drills | {sum(hv.values())} | {hv.get('keep', 0)} | {hv.get('reanswer', 0)} | {hv.get('drop', 0)} | |"
    )
    md += ["", "| band | kept | re-answered | dropped | refills |", "|---|---:|---:|---:|---:|"]
    for b, x in d["by_band"].items():
        md.append(
            f"| {b} | {x.get('keep', 0)} | {x.get('reanswer', 0)} | {x.get('drop', 0)} | {x.get('new', 0)} |"
        )
    md += [
        "",
        "| drill | best (old) | best (hour 72, new rules) | gap (old) | gap now (se) | verdict |",
        "|---|---|---|---:|---:|---|",
    ]
    for r in h["rows"]:
        gap = "" if r["gap"] is None else f"{r['gap']:.2f} ({r['gap_se']:.2f})"
        md.append(
            f"| {r['id']} | {r['old_best']} | {r['new_best']} | {r['old_gap']} | {gap} | {r['verdict']} |"
        )
    text = "\n".join(md) + "\n"
    REPORT.write_text(text, encoding="utf-8")
    print(text)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument(
        "stage", choices=["review36", "review36-report", "trees", "spot", "pool", "build", "report"]
    )
    ap.add_argument(
        "--spares", default="", help="bands whose unshipped qualifying seats to grade too"
    )
    ap.add_argument("--limit", type=int, default=0, help="pilot: only this many items")
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HKQ_THREADS", "8")))
    ap.add_argument("--only", nargs="*")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    stages = {"review36": R.run, "review36-report": R.report, "trees": trees, "spot": spot,
              "pool": pool, "build": build, "report": report}  # fmt: skip
    stages[a.stage](a)


if __name__ == "__main__":
    main()
