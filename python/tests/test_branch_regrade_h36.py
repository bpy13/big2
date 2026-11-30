"""Tests for experiments/branch_regrade_h36.py (plan Task 63b)."""

from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "python"))
if os.environ.get("BIG2_SITE"):  # a separately built big2 (experiments/branch_regrade_h36.py)
    sys.path.insert(0, os.environ["BIG2_SITE"])


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / f"experiments/{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)  # type: ignore[union-attr]
    return mod


mm = _load("mine_mistakes")
rv = _load("review36_h36")
be = _load("branch_explore")
rg = _load("branch_regrade_h36")

needs_nets = pytest.mark.skipif(
    not ((ROOT / mm.NET).exists() and (ROOT / rv.NET).exists()), reason="network files missing"
)


def _small(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mm, "PUCT_REF", {**mm.PUCT_REF, "iterations": 16, "belief_candidates": 64})
    monkeypatch.setattr(rv, "SIZE", 64)


def _tree(monkeypatch: pytest.MonkeyPatch) -> tuple[dict[str, Any], list[str]]:
    """A small Task 50 tree (cap 4) on a ``net-t1`` deal labelled as Task 42 labels."""
    _small(monkeypatch)
    spec = "netprior:net=runs/p6_net/selfplay-h24.pknn,temperature=1"
    recs = mm.play_deal42("net-t1", spec, 1230.0, 11)
    seat = next(r["seat"] for r in recs if not r["forced"])
    job = {
        "band": "net-t1",
        "deal_id": 11,
        "seat": seat,
        "sharp": 3,
        "spec": spec,
        "rung_elo": 1230.0,
        "history": recs[0]["history"],
        "seats_by_turn": [r["seat"] for r in recs],
        "decisions": [r for r in recs if r["seat"] == seat],
        "cap": 4,
        "target": 0.99,
    }
    t = be.explore_seat(job)
    assert be.validate_tree(t) == []
    return t, recs[0]["history"]


try:
    from big2._core import HistoryWeights as _REAL
except ImportError:  # pragma: no cover (no extension built)
    _REAL = None


class _Recorder:
    """Wraps ``HistoryWeights``: records the history at each ``prepare``."""

    seen: list[list[int]] = []

    def __init__(self, *a: Any, **k: Any) -> None:
        self.w = _REAL(*a, **k)
        _Recorder.seen = []

    def prepare(self, state: Any, **k: Any) -> int:
        _Recorder.seen.append([int(a) for _, a in state.history])
        return self.w.prepare(state, **k)

    def __getattr__(self, name: str) -> Any:
        return getattr(self.w, name)


@needs_nets
def test_branch_weights_follow_the_branch_history(monkeypatch: pytest.MonkeyPatch) -> None:
    import big2._core as core

    t, main_hist = _tree(monkeypatch)
    branch = [n for n in t["nodes"].values() if not n["main_line"] and n["trivial"] != "forced"]
    assert branch, "the tree grew no graded branch node"
    n = branch[0]
    split = next(i for i, (a, b) in enumerate(zip(n["history"], main_hist, strict=False)) if a != b)

    monkeypatch.setattr(core, "HistoryWeights", _Recorder)
    seat, turns = rg.path_turns(t["deal_id"], n["history"])
    assert seat == t["seat"]
    s, w, _ = rv.replay(t["deal_id"], n["history"])
    hist = [mm._mask(a) for a in n["history"]]
    # the weights were brought forward at the seat's turns on the branch's own path
    assert _Recorder.seen == [hist[:i] for i in turns]
    after = [h for h in _Recorder.seen if len(h) > split]
    assert after, "no turn of the seat after the branch point"
    main_masks = [mm._mask(a) for a in main_hist]
    assert all(h != main_masks[: len(h)] for h in after)
    # the main line's weights at the same turn are another seat's view of another history
    _, wm, _ = rv.replay(t["deal_id"], main_hist[: len(hist)])
    assert _Recorder.seen != [hist[:i] for i in turns]
    assert w.stats() != wm.stats()


@needs_nets
def test_regrade_tree_keeps_shape_and_old_grades(monkeypatch: pytest.MonkeyPatch) -> None:
    from big2._core import HistoryWeights

    t, _ = _tree(monkeypatch)
    new = rg.regrade_tree(t, None, full_replay=not hasattr(HistoryWeights, "copy"))
    assert be.validate_tree(new) == []
    assert new["nodes"].keys() == t["nodes"].keys()
    assert "selfplay-h36" in new["reference"] and "belief=history" in new["reference"]
    assert new["old_reference"] == t["reference"]
    for k, n in t["nodes"].items():
        m = new["nodes"][k]
        for f in ("turn", "history", "path_p", "main_line", "children"):
            assert m[f] == n[f]
        if n["trivial"] == "forced":
            assert m == n
            continue
        assert m["old_options"] == n["options"] and m["old_trivial"] == n["trivial"]
        assert m["main_source"] == ("regraded" if n["main_line"] else None)
        assert {o["cards"] for o in m["options"]} >= {n["options"][0]["cards"]}
        assert all(0 <= o["rung_prob"] <= 1 for o in m["options"])
    rows = rg.summarize([new])
    assert rows["invalid"] == 0 and rows["graded"] == rows["regraded"]


@needs_nets
def test_carried_copies_grade_as_the_full_replay(monkeypatch: pytest.MonkeyPatch) -> None:
    from big2._core import HistoryWeights

    if not hasattr(HistoryWeights, "copy"):
        pytest.skip("this _core has no HistoryWeights.copy (Task 63b build)")
    t, _ = _tree(monkeypatch)
    a = rg.regrade_tree(t, None, full_replay=True)
    b = rg.regrade_tree(t, None)
    assert b["weights"] == "carried_copy"
    for k, n in a["nodes"].items():
        if n["trivial"] == "forced":
            continue
        m = b["nodes"][k]
        assert [(o["cards"], o["ev"], o["se"]) for o in n["options"]] == [
            (o["cards"], o["ev"], o["se"]) for o in m["options"]
        ]
        assert n.get("resample") == m.get("resample")


def test_chunks_cover_every_tree_once_and_resume() -> None:
    """The chunk loop of ``regrade`` (job 506 crashed in ``remaining`` on its 3-tuple jobs)."""
    trees = [
        {"band": b, "deal_id": d, "seat": s}
        for b in ("easy", "net")
        for d in range(5)
        for s in (0, 2)
    ]
    labels = {"easy": {0: {}, 1: {}, 3: {}}, "net": {4: {}}}
    todo = rg.still_to_do(trees, trees[:3])
    assert todo == trees[3:]
    graded = []
    while True:
        ready = rg.next_chunk(todo, labels, False, 4, False)
        if not ready:
            break
        assert all(len(job) == 3 and job[2] is False for job in ready)
        assert all(job[1] is labels[job[0]["band"]][job[0]["deal_id"]] for job in ready)
        graded += [job[0] for job in ready]
        todo = rg.remaining(todo, ready)
    assert [(t["band"], t["deal_id"]) for t in graded] == [
        ("easy", 1),
        ("easy", 3),
        ("easy", 3),
        ("net", 4),
        ("net", 4),
    ]
    ready = rg.next_chunk(todo, labels, True, 100, True)  # give up waiting: unlabelled ones too
    assert len(ready) == len(todo) and all(job[1] is None for job in ready)
    assert rg.remaining(todo, ready) == []
    assert rg.still_to_do(trees, trees) == []
