"""Plan Task 53: summary of the exact B3-02 solves (``runs/p6_b302/report.md``).

Reads ``weights.csv`` (every split of seat 0's 11 unseen cards, with its weights) and
``deals.csv`` (seat 0's exact max^n score after J♣, Q♥ and pass in each solved deal), both
written by ``crates/search/examples/b3_02_exact.rs``, and gives per weighting the mean per
move, the 2.5-97.5 % spread of the per-deal scores, and the paired difference to J♣.

Weightings: ``history`` = likelihood of the earlier plays of seats 1-3 under the net-t1
policy that played the game (the main answer); ``uniform`` = every deal the same (equal to
the rules mask here: no deal breaks the last-card duty); ``belief`` = the belief network's
exact Bayes weight, as ``analyze(belief="net")`` uses in its information-set endgame.
"""

from __future__ import annotations

import csv
import math
import sys
from pathlib import Path

import numpy as np

RUN = Path(__file__).resolve().parent.parent / "runs" / "p6_b302"
MOVES = ["Jc", "Qh", "pass"]


def wquant(x: np.ndarray, w: np.ndarray, q: float) -> float:
    """Weighted quantile ``q`` of ``x`` (weights ``w``, summing to 1)."""
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][min(int(np.searchsorted(c, q)), len(x) - 1)])


def main() -> None:
    """Writes ``report.md`` and prints it."""
    wrows = {int(r["deal"]): r for r in csv.DictReader((RUN / "weights.csv").open())}
    srows = {int(r["deal"]): r for r in csv.DictReader((RUN / "deals.csv").open())}
    ids_all = sorted(wrows)
    ll = np.array([float(wrows[k]["loglik_t1"]) for k in ids_all])
    cons = np.array([int(wrows[k]["consistent"]) for k in ids_all], dtype=float)
    wnet = np.array([float(wrows[k]["w_net"]) for k in ids_all])
    full = {
        "history": np.exp(ll - ll.max()) * cons,
        "uniform": cons.copy(),
        "belief": wnet * cons,
    }
    for v in full.values():
        v /= v.sum()
    solved = np.array([k in srows for k in ids_all])
    idx = np.flatnonzero(solved)
    sc = {m: np.array([float(srows[ids_all[i]][f"s_{m}"]) for i in idx]) for m in MOVES}
    win = {m: np.array([int(srows[ids_all[i]][f"win_{m}"]) for i in idx]) for m in MOVES}

    out = [
        "# B3-02 exact solves (plan Task 53)",
        "",
        f"Deals listed: {len(ids_all)}; consistent with the history (last-card duty): "
        f"{int(cons.sum())}; solved: {len(idx)}.",
        "Score = seat 0's settlement points under max^n play with every card open from the "
        "move on. Spread = 2.5-97.5 % of the per-deal scores under the weighting (every deal "
        "is solved, so the mean itself has no sampling error).",
        "",
        "| weighting | weight solved | deals for 90 % | move | mean | spread | vs J♣ mean | "
        "vs J♣ spread | deals worse than J♣ by > 2 | seat 0 goes out |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for wname, wf in full.items():
        cover = float(wf[idx].sum())
        n90 = int((np.cumsum(np.sort(wf)[::-1]) < 0.9).sum() + 1)
        w = wf[idx] / cover
        for m in MOVES:
            mean = float(w @ sc[m])
            d = sc[m] - sc["Jc"]
            out.append(
                f"| {wname} | {cover:.4f} | {n90} | {m} | {mean:+.2f} | "
                f"[{wquant(sc[m], w, 0.025):+.0f}, {wquant(sc[m], w, 0.975):+.0f}] | "
                f"{float(w @ d):+.2f} | [{wquant(d, w, 0.025):+.0f}, {wquant(d, w, 0.975):+.0f}] | "
                f"{float(w[d < -2].sum()) * 100:.1f} % | "
                f"{float(w[win[m] == 0].sum()) * 100:.1f} % |"
            )
    hw = full["history"]
    top = np.argsort(-hw)[:12]
    out += [
        "",
        "Heaviest deals under the history weighting (seat 1 | seat 2 | seat 3; seat 0's score "
        "and who goes out per move):",
        "",
        "| deal | weight | seat 1 | seat 2 | seat 3 | J♣ | Q♥ | pass |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for i in top:
        k = ids_all[i]
        r, s = wrows[k], srows.get(k)
        cells = [f"{s[f's_{m}']} (seat {s[f'win_{m}']})" for m in MOVES] if s else ["?"] * 3
        out.append(
            f"| {k} | {hw[i]:.3f} | {r['h1']} | {r['h2']} | {r['h3']} | " + " | ".join(cells) + " |"
        )
    ess = {n: 1.0 / float((v**2).sum()) for n, v in full.items()}
    out += [
        "",
        "Effective deals (1 / sum w²): " + ", ".join(f"{n} {e:.0f}" for n, e in ess.items()) + ".",
    ]
    text = "\n".join(out) + "\n"
    (RUN / "report.md").write_text(text, encoding="utf-8")
    sys.stdout.buffer.write(text.encode("utf-8"))
    assert all(math.isfinite(x) for x in ess.values())


if __name__ == "__main__":
    main()
