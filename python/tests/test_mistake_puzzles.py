"""Tests for experiments/mistake_puzzles.py (plan Task 44)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
spec = importlib.util.spec_from_file_location(
    "mistake_puzzles", ROOT / "experiments/mistake_puzzles.py"
)
mp = importlib.util.module_from_spec(spec)
sys.modules["mistake_puzzles"] = mp
spec.loader.exec_module(mp)  # type: ignore[union-attr]


def move(action: str, loss: float, se: float = 0.2) -> dict:
    return {"action": action, "loss": loss, "loss_se": se}


def test_clear_needs_bot_loss_second_best_loss_and_a_lead() -> None:
    moves = [move("a", 0.0, 0.0), move("b", 3.5), move("c", 6.0)]
    assert mp.is_clear(moves, "c")
    assert not mp.is_clear(moves, "a")  # the bot played the best move
    assert not mp.is_clear([move("a", 0.0, 0.0), move("b", 1.0), move("c", 6.0)], "c")
    assert not mp.is_clear([move("a", 0.0, 0.0), move("b", 3.0, 2.0), move("c", 6.0)], "c")
    assert not mp.is_clear([move("a", 0.0, 0.0)], "a")


def test_position_key_ignores_other_hands_order_and_separates_positions() -> None:
    pos = {
        "hands": [["3d", "4c"], ["5d"], ["6d", "7d"], ["8d"]],
        "current_player": 0,
        "current_play": {"player": 3, "cards": ["8c"], "combo": "combo.single"},
    }
    k = mp.position_key(pos, 0)
    pos2 = {**pos, "hands": [["4c", "3d"], *pos["hands"][1:]]}
    assert mp.position_key(pos2, 0) == k
    pos3 = {**pos, "current_play": None}
    assert mp.position_key(pos3, 0) != k
    assert mp.position_key(pos, 1) != k


def test_validate_deal_flags_a_bad_puzzle() -> None:
    good_opts = [
        {"action": {}, "loss": 0.0, "loss_se": 0.0, "grade": "best", "reasons": []},
        {"action": {}, "loss": 5.0, "loss_se": 0.3, "grade": "blunder", "reasons": []},
    ]
    p = {
        "id": "x",
        "band": "easy",
        "elo": 1200.0,
        "seat": 0,
        "position": {},
        "themes": ["skill.b2_mixed"],
        "main_line": [{"player": 0, "action": {}}],
        "decisions": [
            {"turn": 0, "trivial": None, "theme": "skill.b2_mixed", "options": good_opts}
        ],
        "tree": {},
        "sharp": 3,
    }
    assert mp.validate_deal(p) == []
    p["sharp"] = 2
    p["decisions"][0]["options"] = good_opts[::-1]
    errs = mp.validate_deal(p)
    assert any("fewer than 3" in e for e in errs)
    assert any("start with the best" in e for e in errs)


def test_deals_file_is_gzip_and_meets_the_counts() -> None:
    """drills/big2-deals-v1.json.gz loads and holds 2,380 unique deal puzzles, 150+ a band."""
    import gzip
    import json
    from collections import Counter

    path = ROOT / "drills/big2-deals-v1.json.gz"
    ps = json.loads(gzip.decompress(path.read_bytes()))
    assert len(ps) >= 2000
    assert len({p["id"] for p in ps}) == len(ps)
    assert all(not mp.validate_deal(p) for p in ps)
    bands = Counter(p["band"] for p in ps)
    assert len(bands) == 7 and min(bands.values()) >= 150
    assert path.stat().st_size < 50_000_000
