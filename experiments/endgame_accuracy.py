"""Plan Task 54: late in the deal, does the bot pick the right move and give the right EV?

Stages (``python experiments/endgame_accuracy.py <stage>``):

* ``prep [--per-band N]``: picks N non-forced decisions per band of cards left in all four
  hands (up to 12, 13-16, 17-20, 21-24) from Task 42's net-t1 self-play deals
  (``runs/p6_mistakes/decisions-net-t1.jsonl``: every seat net-t1, every decision already
  labelled by PUCT-2000 as grading runs it). Writes ``runs/p6_endgame/positions-<band>.txt``
  for ``crates/search/examples/endgame_accuracy.rs``. Seeded, so reruns pick the same.
* ``report``: joins the exact results (``runs/p6_endgame/exact-<band>.jsonl``) with the
  PUCT-2000 labels and writes ``runs/p6_endgame/report.md`` and ``summary.json``.

Truth for a decision: the exact max^n value of every legal move from the mover's view,
averaged over the hidden-hand deals weighted by the likelihood of the history under net-t1
(Task 53's method). Compared: (a) the raw network, its top-prior move and its value head's
expected score per move; (b) PUCT-2000 as grading ran it, its pick (``moves[0]``) and its EV
per move.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "runs/p6_mistakes/decisions-net-t1.jsonl"
OUT = ROOT / "runs/p6_endgame"
BANDS = {"le12": (0, 12), "13-16": (13, 16), "17-20": (17, 20), "21-24": (21, 24)}
REVIEW = ROOT / "runs/p6_mistakes/review36-regraded.json"
TIE = 1e-6


def band_of(n: int) -> str | None:
    """The band of ``n`` cards left in all four hands."""
    return next((b for b, (lo, hi) in BANDS.items() if lo <= n <= hi), None)


def read_deals() -> dict[int, list[dict[str, Any]]]:
    """Decisions grouped by deal, in turn order."""
    deals: dict[int, list[dict[str, Any]]] = {}
    for line in SRC.read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        deals.setdefault(r["deal_id"], []).append(r)
    for rs in deals.values():
        rs.sort(key=lambda r: r["turn"])
    return deals


def decisions() -> dict[str, dict[str, Any]]:
    """Every non-forced decision by id (``deal-turn``), with its band, the deal's dealt hands
    and the history before it."""
    out = {}
    for ds, rs in read_deals().items():
        assert rs[0]["turn"] == 0 and "history" in rs[0], ds
        dealt = [" ".join(h) for h in rs[0]["position"]["hands"]]
        hist = rs[0]["history"]
        for r in rs:
            n = sum(len(h) for h in r["position"]["hands"])
            b = band_of(n)
            if b is None or r["forced"]:
                continue
            assert hist[r["turn"]] == r["played"], (ds, r["turn"])
            rid = f"{ds}-{r['turn']}"
            out[rid] = {"band": b, "dealt": dealt, "history": hist[: r["turn"]], "rec": r}
    return out


def prep(per_band: int) -> None:
    """Writes ``positions-<band>.txt``: ``per_band`` decisions a band, drawn at random."""
    OUT.mkdir(parents=True, exist_ok=True)
    review = {int(r["source"].split("-")[-2]) for r in json.loads(REVIEW.read_text())}
    dec = decisions()
    rng = random.Random(54)
    for b in BANDS:
        ids = sorted(k for k, v in dec.items() if v["band"] == b)
        assert not {int(k.split("-")[0]) for k in ids} & review, "a review deal"
        pick = sorted(rng.sample(ids, min(per_band, len(ids))))
        lines = ["|".join([k, *dec[k]["dealt"], ",".join(dec[k]["history"])]) for k in pick]
        (OUT / f"positions-{b}.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"{b}: {len(pick)} of {len(ids)} non-forced decisions")


def _best(vals: dict[str, float]) -> float:
    return max(vals.values())


def row(ex: dict[str, Any], rec: dict[str, Any]) -> dict[str, Any]:
    """One decision's comparison."""
    exact = {m["action"]: m["exact"] for m in ex["moves"]}
    real = {m["action"]: float(m["real"]) for m in ex["moves"]}
    net = {m["action"]: m["net"] for m in ex["moves"]}
    prior = {m["action"]: m["prior"] for m in ex["moves"]}
    # Ties in the prior keep the engine order (the order of ``moves``), as the agent.
    net_pick = max(ex["moves"], key=lambda m: m["prior"])["action"]
    puct = {m["action"]: m["ev"] for m in rec["moves"]}
    puct_pick = rec["moves"][0]["action"]
    best = _best(exact)
    out: dict[str, Any] = {
        "id": ex["id"],
        "cards_left": ex["cards_left"],
        "legal": len(exact),
        "coverage": ex["coverage"],
        "solved": ex["solved"],
        "deals": ex["deals"],
        "deals_90": ex["deals_90"],
        "ess": ex["ess"],
        "secs": ex["secs_lik"] + ex["secs_solve"],
        "puct_exact_endgame": rec["exact"],
        "best": [a for a, v in exact.items() if v >= best - TIE],
        "best_ev": best,
        "real_best": _best(real),
    }
    for bot, pick, ev in (("net", net_pick, net), ("puct", puct_pick, puct)):
        out[bot] = {
            "pick": pick,
            "right": exact[pick] >= best - TIE,
            "loss": best - exact[pick],
            "ev": ev[pick],
            "ev_err": ev[pick] - exact[pick],
            "real_loss": _best(real) - real[pick],
            "all_abs_err": statistics.fmean(abs(ev[a] - exact[a]) for a in ev),
        }
    out["net"]["prior_of_best"] = sum(prior[a] for a in out["best"])
    out["moves"] = {
        a: {
            "exact": exact[a],
            "real": real[a],
            "net": net[a],
            "prior": prior[a],
            "puct": puct.get(a),
        }
        for a in exact
    }
    return out


def load_rows(b: str) -> list[dict[str, Any]]:
    """The joined rows of band ``b`` (exact results that exist so far)."""
    path = OUT / f"exact-{b}.jsonl"
    if not path.exists():
        return []
    dec = decisions()
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        ex = json.loads(line)
        rows.append(row(ex, dec[ex["id"]]["rec"]))
    return sorted(rows, key=lambda r: r["id"])


def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


def ci(xs: list[float]) -> float:
    """Half-width of the 95 % range of the mean."""
    return 1.96 * statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan")


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Per bot: right-move %, mean loss, EV error; the band's timing and coverage."""
    s: dict[str, Any] = {"n": len(rows)}
    for bot in ("net", "puct"):
        r = [x[bot] for x in rows]
        s[bot] = {
            "right": mean([float(x["right"]) for x in r]),
            "loss": mean([x["loss"] for x in r]),
            "loss_ci": ci([x["loss"] for x in r]),
            "ev_err": mean([x["ev_err"] for x in r]),
            "ev_err_ci": ci([x["ev_err"] for x in r]),
            "ev_abs": mean([abs(x["ev_err"]) for x in r]),
            "all_abs": mean([x["all_abs_err"] for x in r]),
            "real_right": mean([float(x["real_loss"] <= TIE) for x in r]),
        }
    secs = sorted(x["secs"] for x in rows)
    s["secs_median"] = secs[len(secs) // 2] if secs else None
    s["secs_mean"] = mean(secs)
    s["secs_max"] = secs[-1] if secs else None
    s["coverage_min"] = min((x["coverage"] for x in rows), default=None)
    s["coverage_mean"] = mean([x["coverage"] for x in rows])
    s["deals_median"] = sorted(x["deals"] for x in rows)[len(rows) // 2] if rows else None
    s["solved_median"] = sorted(x["solved"] for x in rows)[len(rows) // 2] if rows else None
    s["deals90_median"] = sorted(x["deals_90"] for x in rows)[len(rows) // 2] if rows else None
    s["puct_exact"] = mean([float(x["puct_exact_endgame"]) for x in rows])
    return s


def plain(dec: dict[str, Any], r: dict[str, Any], bot: str) -> str:
    """One worst position in plain words."""
    pos = dec["rec"]["position"]
    p = pos["current_player"]
    hands = "; ".join(
        f"seat {i}{' (to play)' if i == p else ''}: {' '.join(h)}"
        for i, h in enumerate(pos["hands"])
    )
    cp = pos["current_play"]
    beat = "leads" if cp is None else f"to beat {' '.join(cp['cards'])} (seat {cp['player']})"
    b = r[bot]
    best = r["best"][0]
    return (
        f"`{r['id']}`, {r['cards_left']} cards left, seat {p} {beat}. {hands}. "
        f"{bot} plays **{b['pick']}** (exact {r['moves'][b['pick']]['exact']:+.1f}, "
        f"its EV {b['ev']:+.1f}); best **{best}** (exact {r['best_ev']:+.1f}); "
        f"loses {b['loss']:.1f}. Every hand open: "
        f"{b['pick']} {r['moves'][b['pick']]['real']:+.0f}, "
        f"{best} {r['moves'][best]['real']:+.0f}."
    )


def report() -> None:
    """Writes ``report.md`` and ``summary.json``."""
    dec = decisions()
    summ, md = (
        {},
        ["# Task 54: endgame accuracy (generated by experiments/endgame_accuracy.py)", ""],
    )
    md += [
        "| band | n | bot | right move % | mean loss | EV error (mean) | EV error (mean abs) "
        "| all-moves abs error | right vs open hands % |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    all_rows = {}
    for b in BANDS:
        rows = load_rows(b)
        if not rows:
            continue
        all_rows[b] = rows
        s = summ[b] = summarize(rows)
        for bot, label in (("net", "network"), ("puct", "puct2000")):
            x = s[bot]
            md.append(
                f"| {b} | {s['n']} | {label} | {100 * x['right']:.1f} | {x['loss']:.2f} "
                f"± {x['loss_ci']:.2f} | {x['ev_err']:+.2f} ± {x['ev_err_ci']:.2f} "
                f"| {x['ev_abs']:.2f} | {x['all_abs']:.2f} | {100 * x['real_right']:.1f} |"
            )
    md += [
        "",
        "| band | deals (median) | deals for 90 % (median) | solved (median) "
        "| coverage min / mean | puct used its exact endgame | s a position median / mean / max |",
        "|---|---|---|---|---|---|---|",
    ]
    for b, s in summ.items():
        md.append(
            f"| {b} | {s['deals_median']} | {s['deals90_median']} | {s['solved_median']} "
            f"| {s['coverage_min']:.3f} / {s['coverage_mean']:.3f} | {100 * s['puct_exact']:.0f} % "
            f"| {s['secs_median']:.2f} / {s['secs_mean']:.2f} / {s['secs_max']:.1f} |"
        )
    for b, rows in all_rows.items():
        for bot in ("net", "puct"):
            md += ["", f"## {b}: the 5 worst for {bot}", ""]
            for r in sorted(rows, key=lambda r: -r[bot]["loss"])[:5]:
                md.append("- " + plain(dec[r["id"]], r, bot))
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    (OUT / "rows.json").write_text(json.dumps(all_rows, indent=0), encoding="utf-8")
    print("\n".join(md[:20]))


def main() -> None:
    """Command line."""
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["prep", "report"])
    ap.add_argument("--per-band", type=int, default=300)
    a = ap.parse_args()
    if a.stage == "prep":
        prep(a.per_band)
    else:
        report()


if __name__ == "__main__":
    main()
