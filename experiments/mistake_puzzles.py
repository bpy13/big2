# ruff: noqa: E501
"""Plan Task 44: the puzzles from the bots' mistakes.

    python experiments/mistake_puzzles.py deals [--out drills/big2-deals-v1.json.gz]

``deals``: deal puzzles (hk-games D160/D161, design ``big2-deal-puzzles.md`` §7) from the
hour-36 branch trees (Task 63b's ``trees-h36.jsonl`` plus Task 44's ``trees-h36-new.jsonl``,
both with Task 63's grader). A deal-seat is a puzzle when its main line has at least 3 sharp
decisions (not forced, not flat, second-best loses at least 2.75) and it is one of the two
sharpest seats of its deal. Each non-forced decision (flat ones too: D161 choice 4) gets a
puzzle Elo (``big2.teach.puzzle_elo``); the deal's Elo is the median over its sharp decisions;
the headline theme is the sharpest decision's theme. The file carries the main line (every
action of the source deal), the seat's decisions on it, and the explored ``tree`` of the
other branches keyed by the SHA-256 of the action list before the decision.
"""

from __future__ import annotations

import argparse
import gzip
import json
import os
import sys
import time
import zlib
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))
sys.path.insert(0, str(ROOT / "experiments"))

from big2.teach import drills, puzzle_elo  # noqa: E402
from big2.teach.grading import puzzles as P  # noqa: E402

TREES = [
    ROOT / "runs/p6_branches/full/trees-h36.jsonl",
    ROOT / "runs/p6_branches/full/trees-h36-new.jsonl",
]
LABELS = ROOT / "runs/p6_mistakes"
BANDS = ["net-t4.34", "easy", "medium", "hard", "net-t1", "expert", "net"]


def read(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def app_action(cards: str) -> dict[str, Any]:
    """The app action of ``"pass"`` or a card string."""
    import branch_explore as BE

    return BE.app_action(cards)


def deal_lines(band: str) -> dict[int, list[dict[str, Any]]]:
    """Task 63's decision lines of ``band`` by deal, in turn order (all four seats)."""
    by: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for r in read(LABELS / f"decisions-{band}-h36.jsonl"):
        by[r["deal_id"]].append(r)
    for v in by.values():
        v.sort(key=lambda r: r["turn"])
    return by


def clean_options(options: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Options in the shape of design §7: the reference's losses and grade words."""
    return [
        {
            "action": o["action"],
            "loss": o["loss"],
            "loss_se": o["loss_se"],
            "grade": o["grade"],
            "reasons": [],
        }
        for o in options
    ]


def node_out(n: dict[str, Any], slope: float) -> dict[str, Any]:
    """One decision as the file carries it (forced ones only ``turn`` and ``trivial``)."""
    out: dict[str, Any] = {"turn": n["turn"], "trivial": n["trivial"]}
    if n["trivial"] == "forced":
        return out
    out.update(
        elo=puzzle_elo.decision_elo(n["options"], slope=slope),
        theme=n["theme"],
        options=clean_options(n["options"]),
    )
    return out


def seat_info(t: dict[str, Any]) -> dict[str, Any]:
    """Sharp count and total sharpness of a tree's main line."""
    sharp = [
        n
        for n in t["nodes"].values()
        if n["main_line"] and n["trivial"] != "forced" and P.is_sharp(n)
    ]
    return {
        "band": t["band"],
        "deal_id": t["deal_id"],
        "seat": t["seat"],
        "sharp": len(sharp),
        "sharp_total": sum(P.sharpness(n) for n in sharp),
    }


def build_deals(trees: list[dict[str, Any]], lines: dict[str, dict[int, list]]) -> dict[str, Any]:
    """The deal puzzles of ``trees`` (module docstring); ``lines``: band -> deal -> lines."""
    # one slope for the whole file: pooled over every graded node of the qualifying trees
    infos = {(i["band"], i["deal_id"], i["seat"]): i for i in map(seat_info, trees)}
    chosen = P.keep_top_seats([i for i in infos.values() if i["sharp"] >= 3])
    keys = {(i["band"], i["deal_id"], i["seat"]) for i in chosen}
    sel = [t for t in trees if (t["band"], t["deal_id"], t["seat"]) in keys]
    pool = [
        n["options"]
        for t in sel
        for n in t["nodes"].values()
        if n["trivial"] != "forced" and len(n["options"]) >= 2
    ]
    slope = puzzle_elo.fit_slope(pool)
    out = []
    for t in sel:
        recs = lines[t["band"]][t["deal_id"]]
        main_line = [{"player": r["seat"], "action": app_action(r["played"])} for r in recs]
        nodes = sorted(t["nodes"].items(), key=lambda kv: kv[1]["turn"])
        decisions, tree, sharp_nodes = [], {}, []
        for k, n in nodes:
            rec = node_out(n, slope)
            if n["main_line"]:
                rec["key"] = k
                if n["trivial"] != "forced":
                    rec["bot_move"] = main_line[n["turn"]]["action"]
                    if P.is_sharp(n):
                        sharp_nodes.append((n, rec))
                decisions.append(rec)
            else:
                rec["path_p"] = n["path_p"]
                tree[k] = rec
        head, themes = P.headline([n for n, _ in sharp_nodes])
        out.append(
            {
                "id": f"big2-deal-{t['band']}-{t['deal_id']}-s{t['seat']}",
                "game": "big2",
                "band": t["band"],
                "elo": P.deal_elo([r["elo"] for _, r in sharp_nodes]),
                "seat": t["seat"],
                "position": {"game": "big2", "seed": t["deal_id"], "history": []},
                "themes": themes,
                "main_line": main_line,
                "decisions": decisions,
                "tree": tree,
                "root": t["root"],
                "coverage": t["coverage"],
                "sharp": len(sharp_nodes),
                "source": "solver",
                "origin": "bot_mistake",
                "reference": t["reference"],
            }
        )
        assert themes[0] == head
    out.sort(key=lambda p: (BANDS.index(p["band"]), p["id"]))
    return {"slope": slope, "puzzles": out}


def validate_deal(p: dict[str, Any]) -> list[str]:
    """Problems with one deal puzzle (empty when valid)."""
    err = [
        f"missing {k}"
        for k in (
            "id",
            "band",
            "elo",
            "seat",
            "position",
            "themes",
            "main_line",
            "decisions",
            "tree",
        )
        if k not in p
    ]
    if err:
        return err
    if p["sharp"] < 3:
        err.append("fewer than 3 sharp decisions")
    if p["themes"][0] not in drills.THEMES:
        err.append(f"unknown theme {p['themes'][0]}")
    for d in p["decisions"]:
        if d["trivial"] == "forced":
            continue
        if p["main_line"][d["turn"]]["player"] != p["seat"]:
            err.append(f"decision at {d['turn']} is not the seat's")
        if len(d["options"]) < 2 or d["options"][0]["loss"] != 0:
            err.append(f"decision at {d['turn']}: options must start with the best")
        if d["theme"] not in drills.THEMES:
            err.append(f"unknown theme {d['theme']}")
    for k, d in p["tree"].items():
        if len(k) != 64:
            err.append("tree key is not a SHA-256")
        if d["trivial"] != "forced" and len(d["options"]) < 2:
            err.append(f"tree node {k[:8]}: fewer than two options")
    return err


def deals(a: argparse.Namespace) -> None:
    trees = [t for path in TREES for t in read(path)]
    lines = {b: deal_lines(b) for b in BANDS}
    res = build_deals(trees, lines)
    ps = res["puzzles"]
    bad = {p["id"]: e for p in ps if (e := validate_deal(p))}
    if bad:
        raise SystemExit(f"invalid deal puzzles: {dict(list(bad.items())[:3])}")
    if len({p["id"] for p in ps}) != len(ps):
        raise SystemExit("duplicate ids")
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(ps, separators=(",", ":")) + "\n"
    if out.suffix == ".gz":  # compact JSON, gzip level 9, mtime 0: reproducible bytes
        out.write_bytes(gzip.compress(text.encode("utf-8"), 9, mtime=0))
    else:
        out.write_text(text, encoding="utf-8")
    c = P.count_shortfalls(ps, BANDS, drills.THEMES)
    c["slope_per_elo"] = res["slope"]
    c["trees_read"] = len(trees)
    print(json.dumps(c, indent=1))
    (ROOT / "runs/p6_mistakes/deals-counts.json").write_text(
        json.dumps(c, indent=1), encoding="utf-8"
    )


# -- spot puzzles ------------------------------------------------------------------------

SPOT_LINE = 2.75  # D102 inaccuracy line
DEEP_ITERATIONS = 8_000  # 4x the reference's 2,000 simulations
SEED_OFFSETS = (101_003, 202_007)  # two seeds not used by Task 42, 63 (+7919) or 63b
POOL_OUT = LABELS / "pool-h36.jsonl"
SPOT_OUT = LABELS / "spot-deep.jsonl"
ALL_CARDS = [r + s for r in "3456789TJQKA2" for s in "dchs"]


def position_key(pos: dict[str, Any], seat: int) -> str:
    """Own hand, the play to beat and who played it, cards played so far, cards left per seat,
    seat to move."""
    hands = pos["hands"]
    cp = pos["current_play"]
    left = {c for h in hands for c in h}
    played = [c for c in ALL_CARDS if c not in left]
    return json.dumps(
        [
            sorted(hands[seat]),
            None if cp is None else [cp["player"], sorted(cp["cards"])],
            played,
            [len(h) for h in hands],
            seat,
        ]
    )


def is_clear(moves: list[dict[str, Any]], played: str, line: float = SPOT_LINE) -> bool:
    """Task 44's rule on graded ``moves`` (best first): the bot's move loses at least ``line``,
    the second-best loses at least ``line`` and the best's lead has a 95 % range above 0."""
    by = {m["action"]: m for m in moves}
    if len(moves) < 2 or played not in by or by[played]["loss"] < line:
        return False
    second = moves[1]
    return second["loss"] >= line and second["loss"] - 1.96 * second["loss_se"] > 0


def spot_id(band: str, deal_id: int, turn: int) -> str:
    return f"big2-{band}-{deal_id}-{turn:02d}"


def spot_candidates() -> list[dict[str, Any]]:
    """Task 63's decisions the bot got wrong by the line with a clear best move, deduped on the
    position key (the first of each key in band order)."""
    out, seen = [], set()
    for band in BANDS:
        hist: dict[int, list[str]] = {}
        recs = read(LABELS / f"decisions-{band}-h36.jsonl")
        for r in recs:
            if "history" in r:
                hist[r["deal_id"]] = r["history"]
        for r in recs:
            if r["forced"] or r["flat"] or not is_clear(r["moves"], r["played"]):
                continue
            key = position_key(r["position"], r["seat"])
            if key in seen:
                continue
            seen.add(key)
            out.append({**r, "full_history": hist[r["deal_id"]]})
    return out


def solve_spot(c: dict[str, Any]) -> str:
    """The deeper solve of one candidate: two new seeds at 4x the simulations, the carried,
    resampled history weights as Task 63; one line for ``spot-deep.jsonl``."""
    import branch_explore as BE
    import mine_mistakes as M
    import review36_h36 as R

    t0 = time.perf_counter()
    ds, turn = c["deal_id"], c["turn"]
    hist = c["full_history"][:turn]
    assert len(hist) == turn
    s, w, seat = R.replay(ds, hist)
    assert seat == c["seat"] and M.position(s) == c["position"], (ds, turn)
    played = M._mask(c["played"])
    extra = [M._mask(m["action"]) for m in c["moves"]]
    pri24 = M.priors(s)  # hour 24: the rungs' policy (outside R.grade)
    M.PUCT_REF["iterations"] = DEEP_ITERATIONS
    try:
        runs = [R.grade(s, w, played, c["seed"] + off, extra) for off in SEED_OFFSETS]
    finally:
        M.PUCT_REF["iterations"] = 2000
    # merge: mean EV over the seeds per move, loss against the best mean EV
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
    theme = BE.theme(s, [{"action": r["action"], "loss": r["loss"]} for r in rows], seat)
    bests = [r["best"] for r in runs]
    return json.dumps(
        {
            "id": spot_id(c["band"], ds, turn),
            "band": c["band"],
            "deal_id": ds,
            "turn": turn,
            "seat": seat,
            "played": c["played"],
            "orig_best": c["best"],
            "deep_bests": bests,
            "agree": all(b == c["best"] for b in bests) and rows[0]["action"] == c["best"],
            "moves": rows,
            "theme": theme,
            "position": c["position"],
            "history": hist,
            "exact": bool(runs[0]["exact"]),
            "seconds": round(time.perf_counter() - t0, 2),
        }
    )


def spot(a: argparse.Namespace) -> None:
    import branch_explore as BE

    done = {r["id"] for r in read(SPOT_OUT)}
    cands = [
        c for c in spot_candidates() if spot_id(c["band"], c["deal_id"], c["turn"]) not in done
    ]
    if a.limit:
        cands = cands[: a.limit]
    BE.log(f"spot: {len(cands)} candidates to solve ({len(done)} done), {a.workers} workers")
    t0 = time.perf_counter()
    with SPOT_OUT.open("a", encoding="utf-8") as f, Pool(a.workers) as pl:
        for n, text in enumerate(pl.imap_unordered(solve_spot, cands, chunksize=4), 1):
            f.write(text + "\n")
            f.flush()
            if n % 50 == 0 or n == len(cands):
                BE.log(f"  {n}/{len(cands)}, {time.perf_counter() - t0:.0f} s")


def solve_pool(p: dict[str, Any]) -> str:
    """One old pool puzzle re-solved at the reference (hour-36 network, PUCT-2000). The old
    puzzles keep no deal history, so the belief is the belief network's, not the history rule."""
    import mine_mistakes as M
    import review36_h36 as R
    from big2._core import Big2State
    from big2.games.big2 import Rules

    st = p["position"]["start"]
    cp = st.get("current_play")
    cur = None if cp is None else (cp["player"], M._mask(" ".join(cp["cards"])))
    hands = [M._mask(" ".join(h)) for h in st["hands"]]
    s = Big2State.from_position(hands, st["current_player"], cur, **Rules().kwargs())
    masks = [
        0 if a["action"]["type"] == "action.pass" else M._mask(" ".join(a["action"]["cards"]))
        for a in p["answers"]
    ]
    old_best = masks[0]
    orig_net = M.NET
    M.NET = str(ROOT / R.NET)
    try:
        lab = M.label_puct(s, old_best, zlib.crc32(p["id"].encode()), masks, belief="net")
    finally:
        M.NET = orig_net
    out = {"id": p["id"], "old_best": M._cards(old_best), "forced": lab["forced"]}
    if not lab["forced"]:
        out.update(
            new_best=lab["best"],
            flat=lab["flat"],
            moves=lab["moves"],
            clear=len(lab["moves"]) >= 2
            and lab["moves"][1]["loss"] >= SPOT_LINE
            and lab["moves"][1]["loss"] - 1.96 * lab["moves"][1]["loss_se"] > 0,
        )
    return json.dumps(out)


def pool(a: argparse.Namespace) -> None:
    import branch_explore as BE

    old = json.loads((ROOT / "drills/big2-puzzles.json").read_text(encoding="utf-8"))
    done = {r["id"] for r in read(POOL_OUT)}
    todo = [p for p in old if p["id"] not in done]
    if a.limit:
        todo = todo[: a.limit]
    BE.log(f"pool: {len(todo)} old puzzles to solve ({len(done)} done), {a.workers} workers")
    with POOL_OUT.open("a", encoding="utf-8") as f, Pool(a.workers) as pl:
        for n, text in enumerate(pl.imap_unordered(solve_pool, todo, chunksize=4), 1):
            f.write(text + "\n")
            f.flush()
            if n % 100 == 0 or n == len(todo):
                BE.log(f"  {n}/{len(todo)}")


# -- the final spot-puzzle file ----------------------------------------------------------


def words(moves: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Moves (best first) as options with grade words by rank and loss (D102 lines)."""
    import branch_explore as BE

    return [{**m, "grade": BE.grade_word(i, m["loss"])} for i, m in enumerate(moves)]


def drill_action(cards: str) -> dict[str, Any]:
    return app_action(cards)


def spot_history(deal_id: int, history: list[str]) -> list[dict[str, Any]]:
    """The actions before the decision as ``{"player", "action"}`` (as ``main_line``)."""
    import mine_mistakes as M
    from big2.games.big2 import Rules

    s = Rules().new_deal(deal_id)
    out = []
    for h in history:
        out.append({"player": s.current_player, "action": app_action(h)})
        s.apply(M._mask(h))
    return out


def spot_drill(r: dict[str, Any], slope: float) -> dict[str, Any]:
    """One deep-solved candidate as a drill (``drills.validate_drill`` shape plus ``band``,
    ``elo``, ``origin``, ``bot_move``)."""
    opts = words(r["moves"])
    pos = r["position"]
    start: dict[str, Any] = {"current_player": pos["current_player"], "hands": pos["hands"]}
    if pos["current_play"] is not None:
        start["current_play"] = pos["current_play"]
    elo = puzzle_elo.decision_elo(opts, slope=slope)
    following = pos["current_play"] is not None
    answers = [
        {"action": drill_action(o["action"]), "grade": o["grade"], "reasons": []} for o in opts
    ]
    cand = {"following": following, "answers": [{"action": o["action"]} for o in opts]}
    return {
        "id": r["id"],
        "game": "big2",
        "skill": r["theme"],
        "prompt": drills.prompt_for(cand, r["theme"]),
        "position": {
            "game": "big2",
            "seed": r["deal_id"],
            "history": spot_history(r["deal_id"], r["history"]),
            "start": start,
        },
        "seat": r["seat"],
        "rating": int(round(elo)),
        "elo": elo,
        "band": r["band"],
        "origin": "bot_mistake",
        "bot_move": drill_action(r["played"]),
        "answers": answers,
        "brilliant_answers": [],
        "source": "solver",
        "solver": {"simulations": DEEP_ITERATIONS, "seeds": 2, "gap": opts[1]["loss"]},
    }


def pool_drill(p: dict[str, Any], r: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
    """``(verdict, drill)`` of an old pool puzzle against its re-solve ``r``: ``keep`` (same
    best, still clear), ``reanswer`` (best changed, clear: answers regraded), ``drop``."""
    if r["forced"] or not r.get("clear"):
        return "drop", None
    d = {k: v for k, v in p.items()}
    d["origin"] = "pool"
    d["band"] = None
    if r["new_best"] == r["old_best"]:
        return "keep", d
    opts = words(r["moves"])
    d["answers"] = [
        {"action": drill_action(o["action"]), "grade": o["grade"], "reasons": []} for o in opts
    ]
    d["brilliant_answers"] = []
    return "reanswer", d


def build_spot(a: argparse.Namespace) -> None:
    """``drills/big2-puzzles-v2.json``: deep-solved candidates that agree on the best move and
    stay clear, plus the old pool as kept / re-answered, deduped on the position key."""
    deep = read(SPOT_OUT)
    ok = [r for r in deep if r["agree"] and is_clear(r["moves"], r["played"])]
    slope = puzzle_elo.fit_slope([words(r["moves"]) for r in ok])
    new = [spot_drill(r, slope) for r in ok]
    old = {
        p["id"]: p
        for p in json.loads((ROOT / "drills/big2-puzzles.json").read_text(encoding="utf-8"))
    }
    verdicts: dict[str, int] = defaultdict(int)
    pool_out = []
    for r in read(POOL_OUT):
        v, d = pool_drill(old[r["id"]], r)
        verdicts[v] += 1
        if d is not None:
            pool_out.append(d)

    def key_of(d: dict[str, Any]) -> str:
        st = d["position"]["start"]
        pos = {"hands": st["hands"], "current_play": st.get("current_play")}
        return position_key(pos, d["seat"])

    seen: set[str] = set()
    out = []
    for d in pool_out + new:
        k = key_of(d)
        if k in seen:
            continue
        seen.add(k)
        out.append(d)
    for d in out:
        if e := drills.validate_drill(d):
            raise SystemExit(f"invalid drill {d['id']}: {e}")
    out.sort(key=lambda d: (d["rating"], d["id"]))
    path = ROOT / a.out
    path.write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    c = P.count_shortfalls([{**d, "themes": [d["skill"]]} for d in out], BANDS, drills.THEMES)
    c.update(
        candidates_solved=len(deep),
        agree=sum(r["agree"] for r in deep),
        new_kept=len(new),
        pool=dict(verdicts),
        pool_kept=sum(d["origin"] == "pool" for d in out),
        deduped=len(pool_out) + len(new) - len(out),
        slope_per_elo=slope,
    )
    print(json.dumps(c, indent=1))
    (LABELS / "spot-counts.json").write_text(json.dumps(c, indent=1), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["deals", "spot", "pool", "build-spot"])
    ap.add_argument("--out", default=None)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HKQ_THREADS", "8")))
    a = ap.parse_args()
    a.out = a.out or (
        "drills/big2-puzzles-v2.json" if a.stage == "build-spot" else "drills/big2-deals-v1.json.gz"
    )
    {"deals": deals, "spot": spot, "pool": pool, "build-spot": build_spot}[a.stage](a)


if __name__ == "__main__":
    main()
