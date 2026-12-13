"""Writes crates/app-api/tests/data/review_ev_evbudget.jsonl (plan Task 78): 10 positions of
runs/range_ev_fix with the EVs evbudget recorded for them (runs/evgap/fix), so the review
call's test can check it plays out the same seeded hands without the runs folder.

Small on purpose (the test runs in a debug build): 5 walked positions, 4 hands (one a chain,
8 steps from the cold start, evwalk8.jsonl), and 5 listed positions, their 4 heaviest deals
(evbudget.jsonl, set a), each with the benchmark's first two moves.

  python -I experiments/review_ev_fixture.py
"""

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
RUN = REPO / "runs" / "range_ev_fix"
EV = REPO / "runs" / "evgap" / "fix"
OUT = REPO / "crates" / "app-api" / "tests" / "data" / "review_ev_evbudget.jsonl"
HANDS = 4
SEED_MUL = 0x9E3779B97F4A7C15  # evbudget's walk seed: run seed (1) x this + game seed


def rows(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


positions = {r["id"]: r for r in rows(RUN / "positions.jsonl")}
walk = {r["id"]: r for r in rows(EV / "evwalk8.jsonl")}
budget = {r["id"]: r for r in rows(EV / "evbudget.jsonl")}
out, n_walk, n_list = [], 0, 0
for pid, b in budget.items():
    moves = b["moves"][:2]
    listed = float(b["deal_count"]) <= 20000
    if listed and n_list < 5 and len(b["moves"]) >= 2:
        s = b["sets"]["a"]
        V = np.array(s["v"], float)[:HANDS, :2]
        p = np.array(s["p"], float)[:HANDS]
        ev = (p @ V / p.sum()).tolist()
        n_list += 1
        src = "list"
    elif not listed and n_walk < 5 and pid in walk and len(b["moves"]) >= 2:
        w = walk[pid]
        assert w["walk"]["base"] == 8 and w["moves"][:2] == moves
        V = np.array([c["v"][0][:2] for c in w["walk"]["chains"]], float)
        ev = V.mean(0).tolist()
        n_walk += 1
        src = "walk"
    else:
        continue
    pos = positions[pid]
    out.append(
        {
            "id": pid,
            "position": pos["position"],
            "seed": (SEED_MUL + pos["game_seed"]) % 2**64,
            "moves": moves,
            "source": src,
            "ev": ev,
        }
    )
    if n_walk == 5 and n_list == 5:
        break
OUT.parent.mkdir(parents=True, exist_ok=True)
with open(OUT, "w", encoding="utf-8", newline="\n") as f:
    for r in out:
        f.write(json.dumps(r) + "\n")
print(f"{len(out)} positions to {OUT}")
