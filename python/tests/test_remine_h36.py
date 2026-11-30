"""Tests for experiments/remine_h36.py (plan Task 63)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "experiments"))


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
rm = _load("remine_h36")

needs_nets = pytest.mark.skipif(
    not ((ROOT / mm.NET).exists() and (ROOT / rv.NET).exists()), reason="network files missing"
)


@needs_nets
def test_relabel_deal_keeps_task42_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(mm, "PUCT_REF", {**mm.PUCT_REF, "iterations": 16, "belief_candidates": 64})
    monkeypatch.setattr(mm, "RECHECK_EVERY", 3)
    monkeypatch.setattr(rv, "SIZE", 64)
    spec = f"netprior:net={mm.NET},temperature=0"
    old = mm.play_deal42("net", spec, 1247.7, 5)
    new = rm.relabel_deal(old, spec)
    assert len(new) == len(old)
    assert new[0]["history"] == old[0]["history"]
    for o, n in zip(old, new, strict=True):
        assert mm.validate42(n) == []
        assert (n["turn"], n["played"], n["seed"], n["forced"]) == (
            o["turn"], o["played"], o["seed"], o["forced"]
        )  # fmt: skip
        if n["forced"]:
            continue
        assert n["old_loss"] == o["loss"] and n["old_moves"] == o["moves"]
        assert "selfplay-h36" in n["reference"] and "belief=history" in n["reference"]
        assert o["best"] in {m["action"] for m in n["moves"]}
        assert n["rung_prob_kind"] == "exact"
    assert any("repeat" in n for n in new if not n["forced"])
