"""Task 66b: give every deal puzzle in ``drills/big2-deals-v2.json.gz`` its true start hands.

The lab deals a seed with ``SmallRng`` (``Big2State.new_deal``); the app engine (``big2_app_api``
``new_game``) deals the same seed with ``ChaCha8Rng``, so a seed alone gives different hands. The
deals cannot be redealt (the trees were graded on the lab's hands), so each row carries
``position.initial_hands`` (4 x 13 cards, seat order), which the engine's ``restore`` takes.

    python experiments/deals_initial_hands.py write            # big2 env: add initial_hands
    python experiments/deals_initial_hands.py verify           # needs big2_app_api (hk-games env)
"""

from __future__ import annotations

import gzip
import json
import sys
from pathlib import Path

PATH = Path(__file__).resolve().parents[1] / "drills/big2-deals-v2.json.gz"


def load() -> list[dict]:
    with gzip.open(PATH, "rt", encoding="utf-8") as f:
        return json.load(f)


def write() -> None:
    from big2._core import format_cards
    from big2.games.big2 import Rules

    rows = load()
    for r in rows:
        s = Rules().new_deal(r["position"]["seed"])
        r["position"]["initial_hands"] = [format_cards(h).split() for h in s.hands]
    with gzip.open(PATH, "wt", encoding="utf-8") as f:
        json.dump(rows, f, ensure_ascii=False, separators=(",", ":"))
    print(f"{len(rows)} rows now carry position.initial_hands")


def verify() -> None:
    import big2_app_api

    api = big2_app_api.Big2Api()
    bad = []
    rows = load()
    for r in rows:
        p = r["position"]
        pos = {
            "game": "big2",
            "seed": p["seed"],
            "initial_hands": p["initial_hands"],
            "human_seats": [r["seat"]],
            "history": [],
        }
        gid = json.loads(api.restore(json.dumps(pos)))["game_id"]
        err = None
        for i, m in enumerate(r["main_line"]):
            legal = json.loads(api.legal_actions(gid))
            if legal.get("seat") != m["player"]:
                err = f"main_line {i}: seat {legal.get('seat')} is to act, not {m['player']}"
                break
            res = json.loads(
                api.apply(gid, json.dumps({k: v for k, v in m["action"].items() if k != "api"}))
            )
            if "error" in res:
                err = f"main_line {i}: {res['error']}"
                break
        else:
            if json.loads(api.legal_actions(gid)).get("seat") is not None:
                err = "the deal does not end with the last main_line action"
        api.drop_game(gid)
        if err:
            bad.append((r["id"], err))
    print(f"{len(rows) - len(bad)} of {len(rows)} rows replay")
    for b in bad[:10]:
        print(b)
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    {"write": write, "verify": verify}[sys.argv[1]]()
