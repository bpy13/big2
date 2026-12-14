"""Points a decision given up against the reference's best move (plan Task 80): the expert bot's
first choice, the review's best move and the in-app hint. Reads stored data only; no reference run.

usage: python expert_vs_review_loss.py <big2 runs dir> [--out table.md]
Positions: both range-EV sets, kept as the review study kept them (no exact endgame, all legal
moves benchmarked, at least 2 moves). Reference EV: the benchmark's 16 batches of play-outs per
move, split in halves a (0-7) and b (8-15). The best move is picked on one half and the loss read
on the other (and the reverse), so the pick's luck does not inflate the loss. 90 % range:
positions drawn again (2,000x).
"""

import argparse
import json
import pathlib

import numpy as np

BANDS = ("45-52", "37-44", "29-36", "21-28", "13-20", "2-12")


def rows(p):
    p = pathlib.Path(p)
    return (
        [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
        if p.exists()
        else []
    )


def band(c):
    for i, lo in enumerate((45, 37, 29, 21, 13)):
        if c >= lo:
            return i
    return 5


def load(runs):
    review = {
        r["id"]: {m["move"]: m["ev"] for m in r["moves"]}
        for r in rows(runs / "evgap/score78/reviewev-both.jsonl")
    }
    out = []
    for run in ("range_ev_fix", "range_ev_fresh"):
        d = runs / run
        stated = {r["id"]: r for r in rows(d / "stated.jsonl")}
        posr = {r["id"]: r for r in rows(d / "positions.jsonl")}
        for b in rows(d / "bench-main.jsonl"):
            pid = b["id"]
            st, pr = stated.get(pid), posr.get(pid)
            mv = [m["move"] for m in b["moves"]]
            if st is None or pr is None or st.get("exact") or len(mv) != pr["legal"] or len(mv) < 2:
                continue
            rv = review.get(pid)
            if (
                not rv
                or not set(mv) <= set(rv)
                or not st["hint"]
                or st["hint"][0]["move"] not in mv
            ):
                continue
            bs = np.array([m["batch_score"] for m in b["moves"]], float)
            a, bb = bs[:, :8].mean(1), bs[:, 8:].mean(1)
            prior = np.array([m["prior"] for m in b["moves"]])

            def loss(i, a=a, bb=bb):  # cross-fitted loss of move i against the best move
                return (bb[np.argmax(a)] - bb[i] + a[np.argmax(bb)] - a[i]) / 2

            out.append(
                (
                    band(pr["cards_left"]),
                    [
                        loss(int(np.argmax(prior))),
                        loss(max(range(len(mv)), key=lambda i: rv[mv[i]])),
                        loss(mv.index(st["hint"][0]["move"])),
                    ],
                )
            )
    return out


def cell(x, rng):
    m = x.mean(0)
    boot = np.array([x[rng.integers(0, len(x), len(x))].mean(0) for _ in range(2000)])
    lo, hi = np.percentile(boot, [5, 95], axis=0)
    return [f"{m[j]:.2f} [{lo[j]:.2f}, {hi[j]:.2f}]" for j in range(x.shape[1])]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs")
    ap.add_argument("--out")
    a = ap.parse_args()
    data = load(pathlib.Path(a.runs))
    rng = np.random.default_rng(1)
    lines = [
        "| cards left | positions | expert bot's first choice | review's best move | in-app hint |",
        "|---|---|---|---|---|",
    ]
    for name, sel in [("all", lambda b: True)] + [
        (BANDS[i], (lambda b, i=i: b == i)) for i in range(6)
    ]:
        x = np.array([v for b, v in data if sel(b)])
        lines.append(f"| {name} | {len(x)} | " + " | ".join(cell(x, rng)) + " |")
    text = "\n".join(lines)
    print(text)
    if a.out:
        pathlib.Path(a.out).write_text(text + "\n", encoding="utf-8")


main()
