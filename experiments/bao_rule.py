"""How often the 包 rule bites in self-play (plan Task 65, part 3).

Four copies of one network (prior top move, no search) play ``--deals`` deals under the 包
rule (``liability="duty"``, ``docs/rules/big2.md`` §7.3). For every turn where the next seat
holds one card, the turn is classed as:

* ``face_beatable``: a single is on the table and the player's highest card beats it (the
  duty spot: pass here is a fault);
* ``face_unbeatable``: a single is on the table that the highest card does not beat;
* ``face_multi``: a pair or bigger is on the table;
* ``lead``: the player leads.

and the move as ``pass``, ``single`` (the highest card), ``low_single`` (legal only with
the duty off, the default since 2026-12-01) or ``multi``.
Per deal it records whether 包 was owed and how many points moved to the liable seat.

Usage::

    python experiments/bao_rule.py selfplay --net runs/selfplay_luck/hour_40.pt --deals 10000

Writes ``runs/p6_bao/selfplay_<tag>.json``. The network was trained without 包, so this is how
often today's play would trigger it, not how a 包-trained network plays.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "runs" / "p6_bao"
SEED = 65


def classify_turn(state: Any) -> str | None:
    """The spot class of the player to act when the next seat holds one card, else None."""
    p = state.current_player
    hands = state.hands
    if bin(hands[(p + 1) % 4]).count("1") != 1:
        return None
    cp = state.current_play
    if cp is None:
        return "lead"
    cards = cp[1]
    if bin(cards).count("1") != 1:
        return "face_multi"
    top = 1 << (hands[p].bit_length() - 1)
    return "face_beatable" if top > cards else "face_unbeatable"


def move_class(action: int, hand: int) -> str:
    """``pass``, ``single`` (the highest card), ``low_single`` or ``multi``."""
    if action == 0:
        return "pass"
    if bin(action).count("1") > 1:
        return "multi"
    return "single" if action == 1 << (hand.bit_length() - 1) else "low_single"


def play_chunk(spec: str, seeds: list[int], liability: str, duty: bool) -> dict[str, Any]:
    from big2.agents import make_agent
    from big2.games.big2 import Rules

    rules = Rules(liability=liability, last_card_duty=duty)
    spots: Counter[str] = Counter()
    deals = bao = 0
    moved = 0.0
    for ds in seeds:
        agents = [make_agent(spec, seed=ds * 4 + k) for k in range(4)]
        s = rules.new_deal(ds)
        actions = []
        while not s.is_terminal:
            kind = classify_turn(s)
            a = agents[s.current_player].act(s)
            if kind is not None:
                spots[f"{kind}|{move_class(a, s.hands[s.current_player])}"] += 1
            actions.append(a)
            s.apply(a)
        deals += 1
        if s.liable is not None:
            bao += 1
            # The same moves under the old rule: what the liable seat pays extra.
            old = Rules(liability="off", last_card_duty=duty).new_deal(ds)
            for a in actions:
                old.apply(a)
            moved += old.scores[s.liable] - s.scores[s.liable]
    return {"deals": deals, "bao": bao, "moved": moved, "spots": dict(spots)}


def selfplay(args: argparse.Namespace) -> None:
    spec = f"pvnet:checkpoint={args.net},mode=prior"
    seeds = [SEED * 1_000_000 + d for d in range(args.deals)]
    workers = max(1, args.workers)
    chunks = [seeds[i::workers] for i in range(workers)]
    t0 = time.time()
    with ProcessPoolExecutor(workers) as pool:
        parts = list(
            pool.map(
                play_chunk,
                [spec] * workers,
                chunks,
                [args.liability] * workers,
                [args.duty == "on"] * workers,
            )
        )
    spots: Counter[str] = Counter()
    for p in parts:
        spots.update(p["spots"])
    deals = sum(p["deals"] for p in parts)
    bao = sum(p["bao"] for p in parts)
    moved = sum(p["moved"] for p in parts)
    beat = {k.split("|")[1]: v for k, v in spots.items() if k.startswith("face_beatable|")}
    n_beat = sum(beat.values())
    res = {
        "net": args.net,
        "liability": args.liability,
        "last_card_duty": args.duty,
        "deals": deals,
        "seed": SEED,
        "bao_deals": bao,
        "bao_rate": bao / deals,
        "mean_points_paid_by_liable": moved / bao if bao else 0.0,
        "duty_spots": n_beat,
        "duty_spots_per_deal": n_beat / deals,
        "duty_pass_rate": beat.get("pass", 0) / n_beat if n_beat else 0.0,
        "duty_low_single_rate": beat.get("low_single", 0) / n_beat if n_beat else 0.0,
        "spots": dict(sorted(spots.items())),
        "seconds": round(time.time() - t0, 1),
    }
    OUT.mkdir(parents=True, exist_ok=True)
    tag = args.tag or Path(args.net).stem
    path = OUT / f"selfplay_{tag}_{args.liability}_duty-{args.duty}_{deals}.json"
    path.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("selfplay")
    s.add_argument("--net", required=True)
    s.add_argument("--deals", type=int, default=10_000)
    s.add_argument("--liability", default="duty")
    s.add_argument("--duty", choices=("on", "off"), default="off", help="last-card duty")
    s.add_argument("--workers", type=int, default=int(os.environ.get("HKQ_THREADS", "4")))
    s.add_argument("--tag", default="")
    args = p.parse_args()
    {"selfplay": selfplay}[args.cmd](args)


if __name__ == "__main__":
    main()
