"""Tests for experiments/regrade_bao.py (plan Task 66): the pure parts (no network needed)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "python"))


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / f"experiments/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


R = _load("review36_h36")
_saved = {k: getattr(R, k) for k in ("NET", "OLD", "OUT", "REPORT")}
G = _load("regrade_bao")
for _k, _v in _saved.items():  # the module points the grader at hour 72; other tests expect hour 36
    setattr(R, _k, _v)


def test_cards_of_app_actions() -> None:
    assert G.cards_of({"type": "action.pass"}) == "pass"
    assert G.cards_of({"type": "action.play", "cards": ["3d", "3s"]}) == "3d 3s"


def test_deal_start_is_thirteen_cards_each_and_replays() -> None:
    st = G.deal_start(12345)
    assert [len(h) for h in st["hands"]] == [13, 13, 13, 13]
    assert "3d" in st["hands"][st["current_player"]]


def test_legal_prefix_stops_at_an_illegal_action() -> None:
    from big2.games.big2 import Rules

    s = Rules().new_deal(12345)
    hand = G.deal_start(12345)["hands"][s.current_player]
    # leading with a card that is not 3d is illegal on the first play
    other = next(c for c in hand if c != "3d")
    assert G.legal_prefix(12345, ["3d"]) == 1
    assert G.legal_prefix(12345, [other]) == 0
    assert G.legal_prefix(12345, []) == 0


def test_with_ev_keeps_the_ev_and_the_design_shape() -> None:
    o = {"action": {"type": "action.pass"}, "cards": "pass", "ev": 1.5, "loss": 0.0,
         "loss_se": 0.0, "grade": "best", "prior": 0.3}  # fmt: skip
    (out,) = G.with_ev([o])
    assert out == {"action": {"type": "action.pass"}, "ev": 1.5, "loss": 0.0, "loss_se": 0.0,
                   "grade": "best", "reasons": []}  # fmt: skip


def _deal(bests: dict[int, str]) -> dict:
    return {
        "decisions": [{"turn": 0, "trivial": "forced"}]
        + [
            {"turn": t, "trivial": None, "options": [{"action": {"cards": [b]}}]}
            for t, b in bests.items()
        ]
    }


def test_deal_verdicts() -> None:
    old = _deal({4: "2s", 8: "3d"})
    assert G.deal_verdict(old, _deal({4: "2s", 8: "3d"})) == "keep"
    assert G.deal_verdict(old, _deal({4: "2s", 8: "4d"})) == "reanswer"
    assert G.deal_verdict(old, None) == "drop"
    assert G.deal_verdict(None, old) == "new"


def test_prune_drops_unreachable_nodes_and_dangling_children() -> None:
    import branch_explore as BE

    end = BE.B.END
    t = {"root": "a"}
    nodes = {
        "a": {"children": {"x": "b", "y": "gone", "z": end}},
        "b": {"children": {"x": "c"}},
        "c": {"children": {}},
        "orphan": {"children": {}},
    }
    out = G.prune(t, {k: dict(v) for k, v in nodes.items()})
    assert list(out) == ["a", "b", "c"]
    assert out["a"]["children"] == {"x": "b", "z": end}


def test_check_drill_reads_the_spot_not_the_deal_start() -> None:
    start = G.deal_start(12345)
    seat = (start["current_player"] + 1) % 4
    at = {"current_player": seat, "hands": [h[:12] for h in start["hands"]]}
    first = {"type": "action.play", "cards": ["3d"]}
    history = [{"player": start["current_player"], "action": first}]
    answer = {"action": {"type": "action.pass"}, "grade": "best", "reasons": []}
    d = {
        "id": "x",
        "game": "big2",
        "skill": "skill.b2_mixed",
        "prompt": "drill.play_or_pass",
        "position": {"game": "big2", "seed": 12345, "start": start, "history": history},
        "seat": seat,
        "rating": 900,
        "answers": [answer],
        "brilliant_answers": [],
        "source": "solver",
    }
    assert G.check_drill(d, at) == []
    bad = {**d, "position": {**d["position"], "start": at}}
    assert "the start is not a deal start" in G.check_drill(bad, at)
