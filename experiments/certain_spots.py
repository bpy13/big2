"""Plan Task 55: on Task 54's late-deal positions, the spots where the hidden cards cannot
change the answer. Does the bot pick the right move and give the right EV there?

``python experiments/certain_spots.py`` reads ``runs/p6_certain/certain-<band>.jsonl``
(from ``crates/search/examples/certain_spots.rs``: every split of the hidden cards
consistent with the history solved face up), joins Task 54's rows (its exact values for
class C, PUCT-2000's labels from ``runs/p6_mistakes/decisions-net-t1.jsonl``) and writes
``runs/p6_certain/report.md`` and ``summary.json``.

Classes: A, move-certain: some move is best (or tied best) in every split; B, also move-and-
score certain: every legal move has one score in every split (B is part of A); C the rest;
``open``: still move-certain when the time ran out (left out). Right move in A: the bot's
move is best in every split. Points lost: the history-weighted exact value (all splits for A,
Task 54's value for C). EV error in B: the bot's EV of its move minus its one exact score.
"""

from __future__ import annotations

import json
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
import endgame_accuracy as ea  # noqa: E402

ROOT = ea.ROOT
OUT = ROOT / "runs/p6_certain"
EXE = (
    ROOT / "target/release/examples/certain_spots.exe"
)  # cargo build --release -p big2-search --example certain_spots
BANDS = ("le12", "13-16")
BOTS = (("net", "network"), ("puct", "puct2000"))
ERR = 1.0  # an EV off by this many points counts as an error in the B list


def rows(band: str) -> list[dict[str, Any]]:
    """One row per position: class, and per bot the pick, right, loss and EV error."""
    dec = ea.decisions()
    t54 = {r["id"]: r for r in ea.load_rows(band)}
    out = []
    for line in (OUT / f"certain-{band}.jsonl").read_text(encoding="utf-8").splitlines():
        c = json.loads(line)
        rec = dec[c["id"]]["rec"]
        mv = {m["action"]: m for m in c["moves"]}
        net_pick = max(c["moves"], key=lambda m: m["prior"])["action"]
        picks = {"net": net_pick, "puct": rec["moves"][0]["action"]}
        evs = {
            "net": {a: m["net"] for a, m in mv.items()},
            "puct": {m["action"]: m["ev"] for m in rec["moves"]},
        }
        r: dict[str, Any] = {
            "id": c["id"],
            "class": c["class"],
            "cards_left": c["cards_left"],
            "splits": c["splits"],
            "solved": c["solved"],
            "secs": c["secs"],
            "best": [a for a, m in mv.items() if m["best_all"]],
        }
        if c["class"] in ("A", "B"):
            val = {a: m["mean"] for a, m in mv.items()}
            r["t54_gap"] = max(abs(val[a] - t54[c["id"]]["moves"][a]["exact"]) for a in val)
        else:
            val = {a: m["exact"] for a, m in t54[c["id"]]["moves"].items()}
        top = max(val.values())
        for bot, _ in BOTS:
            pk = picks[bot]
            b = {"pick": pk, "loss": top - val[pk], "ev": evs[bot][pk]}
            b["right"] = (
                (pk in r["best"]) if c["class"] in ("A", "B") else t54[c["id"]][bot]["right"]
            )
            if c["class"] == "B":
                b["exact"] = mv[pk]["min"]
                b["ev_err"] = b["ev"] - mv[pk]["min"]
                b["all_abs"] = statistics.fmean(abs(evs[bot][a] - mv[a]["min"]) for a in mv)
            r[bot] = b
        r["exact_moves"] = {a: (mv[a]["min"], mv[a]["max"]) for a in mv}
        out.append(r)
    return sorted(out, key=lambda r: r["id"])


def mean(xs: list[float]) -> float:
    return statistics.fmean(xs) if xs else float("nan")


def ci(xs: list[float]) -> float:
    return 1.96 * statistics.stdev(xs) / len(xs) ** 0.5 if len(xs) > 1 else float("nan")


def plain(band: str, r: dict[str, Any], bot: str, lines: dict[str, Any]) -> str:
    """A B position where ``bot`` errs, in words: hands, the two lines, who goes out."""
    pos = ea.decisions()[r["id"]]["rec"]["position"]
    p = pos["current_player"]
    hands = "; ".join(
        f"seat {i}{' (to play)' if i == p else ''}: {' '.join(h)}"
        for i, h in enumerate(pos["hands"])
    )
    cp = pos["current_play"]
    beat = "leads" if cp is None else f"to beat {' '.join(cp['cards'])} (seat {cp['player']})"
    b = r[bot]
    best = r["best"][0]
    ln = {m["action"]: m for m in lines[r["id"]]["moves"]}

    def story(a: str) -> str:
        seq = ln[a]["line"]
        winner = seq[-1].split(":")[0] if seq else str(p)
        shown = ", ".join("seat " + x.replace(":", " ") for x in seq if not x.endswith("pass"))
        out = f"seat {winner} goes out, seat {p} scores {ln[a]['score']:+d}"
        return f"then {shown or 'nothing'}; {out}"

    return (
        f"`{r['id']}` ({band}, {r['cards_left']} cards left), seat {p} {beat}. {hands}. "
        f"{bot} plays **{b['pick']}** (its EV {b['ev']:+.1f}, exact {b['exact']:+d}): "
        f"{story(b['pick'])}."
        + ("" if b["right"] else f" Best **{best}** (exact {ln[best]['score']:+d}): {story(best)}.")
    )


def main() -> None:
    """Writes the report."""
    md = ["# Task 55: certain spots (generated by experiments/certain_spots.py)", ""]
    md += [
        "| cards left | class | n | bot | right move | mean loss | EV error (mean) "
        "| EV error (mean abs) | all-moves abs error |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    summ: dict[str, Any] = {}
    errs = []
    for band in BANDS:
        rs = rows(band)
        s = summ[band] = {"n": len(rs)}
        s["t54_gap_max"] = max(r["t54_gap"] for r in rs if "t54_gap" in r)
        s["open"] = sum(r["class"] == "open" for r in rs)
        for cls, keep in (("A (incl. B)", ("A", "B")), ("B", ("B",)), ("C", ("C",))):
            sub = [r for r in rs if r["class"] in keep]
            s[cls] = {"n": len(sub)}
            for bot, label in BOTS:
                x = [r[bot] for r in sub]
                d = s[cls][bot] = {
                    "right": mean([float(y["right"]) for y in x]),
                    "loss": mean([y["loss"] for y in x]),
                    "loss_ci": ci([y["loss"] for y in x]),
                }
                ev = abs_ = all_ = "-"
                if cls == "B":
                    d["ev_err"] = mean([y["ev_err"] for y in x])
                    d["ev_err_ci"] = ci([y["ev_err"] for y in x])
                    d["ev_abs"] = mean([abs(y["ev_err"]) for y in x])
                    d["all_abs"] = mean([y["all_abs"] for y in x])
                    ev = f"{d['ev_err']:+.2f} ± {d['ev_err_ci']:.2f}"
                    abs_, all_ = f"{d['ev_abs']:.2f}", f"{d['all_abs']:.2f}"
                md.append(
                    f"| {band} | {cls} | {len(sub)} | {label} | {100 * d['right']:.1f} % "
                    f"| {d['loss']:.2f} ± {d['loss_ci']:.2f} | {ev} | {abs_} | {all_} |"
                )
        errs += [
            (band, r, bot)
            for r in rs
            if r["class"] == "B"
            for bot, _ in BOTS
            if not r[bot]["right"] or abs(r[bot]["ev_err"]) >= ERR
        ]
    md += [
        "",
        "| cards left | n | A | of which B | C | open (out of time) "
        "| max gap to Task 54 value (A, B) |",
        "|---|---|---|---|---|---|---|",
    ]
    for band, s in summ.items():
        md.append(
            f"| {band} | {s['n']} | {s['A (incl. B)']['n']} | {s['B']['n']} "
            f"| {s['C']['n']} | {s['open']} | {s['t54_gap_max']:.3f} |"
        )
    errs.sort(key=lambda e: (-e[1][e[2]]["loss"], -abs(e[1][e[2]]["ev_err"])))
    errs = errs[:5]
    md += [
        "",
        f"## B positions where a bot errs (wrong move, or EV off by >= {ERR:.0f} point; "
        f"{len(errs)} shown, worst first)",
        "",
    ]
    if errs:
        lines = {}
        for band in {e[0] for e in errs}:
            ids = ",".join(sorted({e[1]["id"] for e in errs if e[0] == band}))
            res = subprocess.run(
                [str(EXE), "lines", str(ea.OUT / f"positions-{band}.txt"), ids],
                capture_output=True,
                text=True,
                check=True,
            )
            lines |= {j["id"]: j for j in map(json.loads, res.stdout.splitlines())}
        md += ["- " + plain(*e, lines) for e in errs]
    (OUT / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    (OUT / "summary.json").write_text(json.dumps(summ, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
