"""Tests for experiments/range_ev_cause.py (plan Task 75: the hint's EV taken apart)."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _load(name: str):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / f"experiments/{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


C = _load("range_ev_cause")


def _moves(*rows: tuple[str, int, float, float]) -> list[dict]:
    return [
        {"move": m, "visits": v, "score": s, "win_rate": 0.3, "line": ln, "line_depth": 1}
        for m, v, s, ln in rows
    ]


def test_a_variant_is_shown_as_the_app_would_list_it() -> None:
    stated = {
        "a": {"id": "a", "exact": False, "hint": [], "judge": []},
        "b": {"id": "b", "exact": True, "hint": [{"move": "pass"}], "judge": []},
        "c": {"id": "c", "exact": False, "hint": [], "judge": []},
    }
    moves = _moves(
        ("3d", 900, 1.0, 2.0), ("4d", 50, -1.0, 0.5), ("5d", 30, 0.2, 0.1), ("pass", 0, 0.0, 0.0)
    )
    cause = {
        "a": {"exact": False, "variants": {"mover": moves}},
        "b": {"exact": True},
        "c": {"exact": False, "variants": {}},  # the variant not run here: left out
    }
    out = C.variant_stated(stated, cause, "mover")
    assert set(out) == {"a", "b"}
    # The exact endgame's own numbers stay.
    assert out["b"] is stated["b"]
    # Most visited first (as the search returns them), three listed, every move valued.
    assert [m["move"] for m in out["a"]["hint"]] == ["3d", "4d", "5d"]
    assert len(out["a"]["judge"]) == 4
    assert out["a"]["hint"][0]["score"] == 1.0
    # The most-visited line's value instead of the average.
    line = C.variant_stated(stated, cause, "mover", field="line")
    assert [m["score"] for m in line["a"]["hint"]] == [2.0, 0.5, 0.1]


def test_the_second_pass_is_merged_into_the_first(tmp_path: Path) -> None:
    folder = tmp_path / "cause"
    folder.mkdir()
    first = {
        "id": "a",
        "exact": False,
        "variants": {"app": _moves(("3d", 1, 0.0, 0.0))},
        "s_variant": {"app": 0.2},
    }
    extra = {
        "id": "a",
        "exact": False,
        "variants": {"hist": _moves(("4d", 1, 0.0, 0.0))},
        "s_variant": {"hist": 0.1},
        "s_hist": 1.5,
    }
    (folder / "cause-0.jsonl").write_text(json.dumps(first) + "\n", encoding="utf-8")
    (folder / "extra-0.jsonl").write_text(json.dumps(extra) + "\n", encoding="utf-8")
    # Task 77: a pass with other flags (`--kept 2048 --tag _k2048`, job -Name extra-ceilk)
    # sits beside the others under its tagged names.
    tagged = {
        "id": "a",
        "exact": False,
        "variants": {"range_mover_k2048": _moves(("5d", 1, 0.0, 0.0))},
        "s_variant": {"range_mover_k2048": 0.3},
        "s_hist": 0.0,
    }
    (folder / "extra-ceilk-0.jsonl").write_text(json.dumps(tagged) + "\n", encoding="utf-8")
    rows = C.load_cause(tmp_path)
    assert set(rows["a"]["variants"]) == {"app", "hist", "range_mover_k2048"}
    assert rows["a"]["s_variant"] == {"app": 0.2, "hist": 0.1, "range_mover_k2048": 0.3}
