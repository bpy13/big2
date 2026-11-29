"""Plan Task 60: the history rule's weights carried from move to move give the same search
as weights built afresh, wherever every deal is listed."""

from __future__ import annotations

import random
from dataclasses import asdict
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from big2._core import Big2State, HistoryWeights, analyze  # noqa: E402
from big2.rl.export import export_pknn  # noqa: E402
from big2.rl.model import NetConfigV2, QNetV2  # noqa: E402


@pytest.fixture(scope="module")
def pknn(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small untrained policy-value network, exported."""
    d = tmp_path_factory.mktemp("history")
    torch.manual_seed(0)
    cfg = NetConfigV2(state_hidden=32, state_out=16, action_out=16, head_hidden=32)
    ckpt = d / "small-v2.pt"
    torch.save(
        {"arch": "qnet_v2", "net_config": asdict(cfg), "model": QNetV2(cfg).state_dict()}, ckpt
    )
    return export_pknn(ckpt, d / "small-v2.pknn", precision="f32")


def test_carried_weights_search_like_fresh_ones(pknn: Path) -> None:
    rng = random.Random(3)
    seat = 1
    checked = 0
    for deal in range(3):
        s = Big2State.new_deal(seed=deal)
        w = HistoryWeights(str(pknn), seat)
        while not s.is_terminal:
            if s.current_player != seat:
                w.prepare(s, 200_000, 32, seed=deal)
            else:
                kw = dict(
                    algorithm="puct",
                    net=str(pknn),
                    iterations=50,
                    seed=5,
                    belief="history",
                    belief_candidates=32,
                    history_max_deals=200_000,
                )
                carried = analyze(s, history=w, **kw)
                fresh = analyze(s, **kw)
                if carried["belief_ess"] is not None and sum(s.hand_sizes) < 14:
                    # Late: every deal is listed, so the two searches are the same.
                    assert carried["moves"] == fresh["moves"]
                    checked += 1
            s.apply(rng.choice(s.legal_actions()))
    assert checked >= 3
    assert w.stats()["update_evals"] > 0


def test_history_weights_belong_to_one_seat(pknn: Path) -> None:
    s = Big2State.new_deal(seed=1)
    other = HistoryWeights(str(pknn), (s.current_player + 1) % 4)
    with pytest.raises(ValueError, match="another seat"):
        analyze(s, algorithm="puct", net=str(pknn), iterations=5, belief="history", history=other)
    with pytest.raises(ValueError, match="only used with"):
        analyze(s, algorithm="puct", net=str(pknn), iterations=5, history=other)


def test_resampled_weights_report_and_match_the_listing(pknn: Path) -> None:
    """Plan Task 61: resampling reports its rounds where the deals are drawn, and changes
    nothing where every deal is listed."""
    rng = random.Random(4)
    seat = 2
    drawn = listed = 0
    for deal in range(3):
        s = Big2State.new_deal(seed=deal)
        w = HistoryWeights(str(pknn), seat, resample=True, resample_rounds=3)
        while not s.is_terminal:
            if s.current_player == seat:
                kw = dict(
                    algorithm="puct",
                    net=str(pknn),
                    iterations=30,
                    seed=1,
                    belief="history",
                    belief_candidates=32,
                    history_max_deals=50_000,
                )
                a = analyze(s, history=w, **kw)
                last = w.stats()["last_resample"]
                if last is None:
                    assert a["moves"] == analyze(s, **kw)["moves"]  # listed: as without
                    listed += 1
                else:
                    rounds, replaced, evals, before, after = last
                    assert rounds <= 3 and replaced >= 0 and evals >= 0
                    assert after == pytest.approx(a["belief_ess"])
                    drawn += 1
            s.apply(rng.choice(s.legal_actions()))
    assert drawn >= 1 and listed >= 1
