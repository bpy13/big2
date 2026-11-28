"""Plan Task 53 (3): why does the PUCT-2000 grade put Q♥ 12.5 points behind J♣ on B3-02?

Replays the puzzle position (deal 5574300040, turn 41) and values J♣, Q♥ and pass with one
root-fixed PUCT search each, changing one thing at a time against the reference
(``mine_mistakes.PUCT_REF``): the belief (net / uniform / the true hands), the number of
simulations, and the seed. Also prints the network's own prior and value of each move.
Writes ``runs/p6_b302/puct_diag.json``.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

import mine_mistakes as M  # noqa: E402
from big2._core import analyze, net_search  # noqa: E402
from big2.games.big2 import Rules  # noqa: E402

DEAL, TURN = 5574300040, 41
MOVES = ["Jc", "Qh", "pass"]


def position():
    """The B3-02 position, history replayed from the review file."""
    rec = next(
        r
        for r in json.loads((ROOT / "runs/p6_mistakes/review36-regraded.json").read_text())
        if r["id"] == "B3-02"
    )
    s = Rules().new_deal(DEAL)
    for a in rec["history"]:
        s.apply(M._mask(a))
    return s


def values(s, belief: str | None, sims: int, seed: int) -> dict[str, float]:
    """Seat 0's PUCT mean score per move, root fixed to each move."""
    kw = dict(algorithm="puct", net=str(ROOT / M.NET), c_puct=2.5, seed=seed, infoset_endgame=12)
    if belief == "net":
        kw.update(belief="net", belief_net=str(ROOT / M.BELIEF_NET), belief_candidates=2048)
    elif belief is not None:
        kw["belief"] = belief
    out = {}
    for m in MOVES:
        r = analyze(s, iterations=sims, root_move=M._mask(m), **kw)["moves"][0]
        out[m] = round(float(r["mean_score"]), 2)
    return out


def main() -> None:
    """Runs the variants and writes the JSON."""
    s = position()
    res = net_search(s, net=str(ROOT / M.NET), k=M.ALL_LEGAL, n=1, depth=0, seed=0)
    prior = {M._cards(int(c["cards"])): round(float(c["prior"]), 4) for c in res["candidates"]}
    rows = {"network prior": prior}
    # PUCT does not take belief="oracle", so the true-hands variant is left out.
    variants = [
        ("reference: net belief, 2000 sims, seed 0", "net", 2000, 0),
        ("net belief, seed 1", "net", 2000, 1),
        ("net belief, 20000 sims", "net", 20000, 0),
        ("uniform belief (rules mask), 2000 sims", "rules", 2000, 0),
        ("uniform belief (rules mask), 20000 sims", "rules", 20000, 0),
    ]
    for label, belief, sims, seed in variants:
        rows[label] = values(s, belief, sims, seed)
        print(label, rows[label], flush=True)
    (ROOT / "runs/p6_b302/puct_diag.json").write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
