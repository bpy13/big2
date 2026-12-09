"""Tests for experiments/range_ev_report.py (the range-EV check of the app hint)."""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load():
    name = "range_ev_report"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, ROOT / f"experiments/{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


R = _load()


def test_batch_se_is_the_standard_error_of_the_batch_means() -> None:
    # Means 1, 3: sample sd sqrt(2), over sqrt(2 batches) = 1.
    assert R.batch_se([1.0, 3.0]) == pytest.approx(1.0)
    assert R.batch_se([5.0]) == 0.0
    assert R.batch_se([2.0] * 16) == 0.0


def test_rms_net_takes_the_benchmarks_own_error_off() -> None:
    raw, net = R.rms_net([3.0, -4.0], [1.0, 1.0])
    assert raw == pytest.approx(math.sqrt(12.5))
    assert net == pytest.approx(math.sqrt(11.5))
    # Never below zero when the errors are smaller than the noise.
    assert R.rms_net([0.1], [1.0])[1] == 0.0


def test_share_is_one_for_the_same_diffs_and_zero_for_no_diffs() -> None:
    bench = [2.0, -3.0, 5.0]
    den = [d * d for d in bench]
    assert R.share([0.0, 0.0, 0.0], den) == 1.0  # stated diffs equal the benchmark's
    assert R.share(den, den) == 0.0  # the same number shown for every move
    assert R.share([4 * d for d in den], den) == -3.0  # diffs of the wrong sign, same size
    assert math.isnan(R.share([1.0], [0.0]))


def test_bootstrap_interval_holds_the_share_and_repeats() -> None:
    num = [0.5, 1.0, 0.2, 3.0, 0.1, 0.7] * 5
    den = [4.0, 2.0, 1.0, 5.0, 3.0, 2.5] * 5
    lo, hi = R.bootstrap_share(num, den)
    assert lo < R.share(num, den) < hi
    assert (lo, hi) == R.bootstrap_share(num, den)
    assert all(math.isnan(x) for x in R.bootstrap_share([1.0], [1.0]))


def _rows():
    """Two positions. g1: the hint's first move A is not the benchmark's best (B is, by 2);
    the third listed move C was never visited (shown as 0.00); D is valued by the search
    only (5 visits). g2: the hint's first move is the best."""

    def bm(mean: float, real: float, value: float) -> dict:
        return {
            "mean": mean,
            "win": 0.25,
            "batch_score": [mean - 1.0, mean + 1.0] * 8,
            "batch_win": [0.25] * 16,
            "real": real,
            "real_win": False,
            "open_hand": None,
            "bao": 0.0,
            "net_value": value,
        }

    def bench(moves: dict) -> dict:
        return {
            "mode": "walk",
            "legal": len(moves),
            "moves": [{"move": k, **v} for k, v in moves.items()],
        }

    def hint(name: str, score: float, visits: int) -> dict:
        return {"move": name, "score": score, "visits": visits, "win_rate": 0.5}

    positions = {
        "g1": {"band": 2, "lead": True, "sizes": [5, 1, 7, 8]},
        "g2": {"band": 5, "lead": False, "sizes": [3, 3, 2, 2]},
    }
    stated = {
        "g1": {
            "exact": False,
            "hint": [hint("A", 10.0, 1500), hint("B", 9.0, 400), hint("C", 0.0, 0)],
            "judge": [
                {"move": "A", "visits": 1500, "score": 10.0, "win_rate": 0.5},
                {"move": "B", "visits": 400, "score": 9.0, "win_rate": 0.4},
                {"move": "D", "visits": 5, "score": 1.0, "win_rate": 0.1},
                {"move": "C", "visits": 0, "score": 0.0, "win_rate": 0.0},
            ],
        },
        "g2": {
            "exact": True,
            "hint": [hint("X", 4.0, 60), hint("pass", 1.0, 60)],
            "judge": [
                {"move": "X", "visits": 60, "score": 4.0, "win_rate": 1.0},
                {"move": "pass", "visits": 60, "score": 1.0, "win_rate": 0.0},
            ],
        },
    }
    bench_rows = {
        "g1": bench(
            {
                "A": bm(6.0, 20.0, 5.0),
                "B": bm(8.0, -10.0, 9.0),
                "C": bm(1.0, 0.0, 0.0),
                "D": bm(2.0, 30.0, 1.0),
            }
        ),
        "g2": bench({"X": bm(4.0, 4.0, 3.0), "pass": bm(1.0, 1.0, 2.0)}),
    }
    return positions, stated, bench_rows


def test_build_joins_the_files_and_marks_what_the_app_shows() -> None:
    ps = R.build(*_rows())
    assert [p.id for p in ps] == ["g1", "g2"]
    g1 = ps[0]
    assert g1.top is not None and g1.top.name == "A"
    assert g1.one_card and g1.lead and not g1.exact and ps[1].exact
    by = {m.name: m for m in g1.moves}
    assert by["B"].diff == pytest.approx(2.0) and by["B"].listed == 1
    # The batches of every move move together here: paired, so the diff has no error.
    assert by["B"].diff_se == pytest.approx(0.0)
    assert by["A"].bench_se == pytest.approx(batch_se := R.batch_se([5.0, 7.0] * 8))
    assert batch_se > 0
    assert by["C"].stated == 0.0 and by["C"].visits == 0 and by["C"].listed == 2
    assert by["D"].stated == 1.0 and by["D"].listed is None


def test_scores_of_the_hint_as_shown_and_with_a_visit_floor() -> None:
    ps = R.build(*_rows())
    s = R.scores(ps, R.app_value())
    # First moves: stated 10 against 6, and 4 against 4.
    assert s.bias_top[0] == pytest.approx(2.0)
    assert s.rms_top[0] == pytest.approx(math.sqrt(8.0))
    # Diffs against the first move. g1: B bench +2, stated -1; C bench -5, stated -10;
    # D bench -4, stated -9. g2: pass bench -3, stated -3.
    num = 9.0 + 25.0 + 25.0
    den = 4.0 + 25.0 + 16.0 + 9.0
    assert s.share_all == pytest.approx(1 - num / den)
    assert s.moves_all == 4
    # Listed moves only: B and C in g1, pass in g2.
    assert s.share_listed == pytest.approx(1 - (9.0 + 25.0) / (4.0 + 25.0 + 9.0))
    assert s.moves_listed == 3
    # The first move is the benchmark's best in g2 only; g1 loses 2 points, clearly.
    assert s.agree == pytest.approx(0.5)
    assert s.loss_when_not == pytest.approx(2.0)
    assert s.loss_mean == pytest.approx(1.0)
    assert s.clear_miss == pytest.approx(0.5)
    # With the app's own floor of 30 visits C (never visited) and D (5 visits) drop out.
    s30 = R.scores(ps, R.app_value(R.EVALUATED_VISITS))
    assert s30.moves_all == 2 and s30.moves_listed == 2
    assert s30.share_all == pytest.approx(1 - 9.0 / (4.0 + 9.0))


def test_baselines_pick_their_own_best_move() -> None:
    ps = R.build(*_rows())
    real = R.scores(ps, R.real_value)
    # One play-out on the real deal likes D in g1 (30 points): 6 below the best, B.
    assert real.agree == pytest.approx(0.5)
    assert real.loss_when_not == pytest.approx(6.0)
    assert real.moves_all == 4
    # The value head likes B in g1 and X in g2: both the benchmark's best.
    net = R.scores(ps, R.net_value)
    assert net.agree == 1.0 and net.loss_mean == 0.0


def test_tables_render() -> None:
    positions, stated, bench = _rows()
    ps = R.build(positions, stated, bench)
    table = R.score_table(ps, R.app_value())
    assert "| All | 2 |" in table and "2-12 cards" in table and "29-36 cards" in table
    assert "| All | 2 |" in R.win_table(ps)
    only = R.score_table(ps, R.app_value(), [("These", ps[:1])])
    assert "| These | 1 |" in only and "| All |" not in only
    assert "| All | 2 | 6 |" in R.rerun_table(bench, bench, positions, stated, "t")


def test_repeat_table_compares_two_runs_of_the_hint() -> None:
    positions, stated, _ = _rows()
    again = {
        k: {"hint": list(v["hint"]), "judge": [dict(m) for m in v["judge"]]}
        for k, v in stated.items()
    }
    # The same numbers: everything repeats.
    assert "| All | 2 | 100 % | 0.00 | 2 | 0.00 | 1.00 |" in R.repeat_table(
        stated, again, positions
    )
    # g1's B now 3 points higher: its diff moves by 3 (first run's diff -1), the first move stays.
    again["g1"]["judge"][1]["score"] = 12.0
    line = R.repeat_table(stated, again, positions).splitlines()[2]
    assert line.startswith("| All | 2 | 100 % | 0.00 | 2 |")
    assert "| 2.12 |" in line  # sqrt((9 + 0) / 2)
    assert line.endswith("| 0.10 |")  # 1 - 9 / (1 + 9)
