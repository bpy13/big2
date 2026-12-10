"""The range-EV fine-tune of the cards-left heads (plan Task 77, stage 3)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from big2._core import Big2State, format_cards
from big2.rl.model import NetConfigV2, QNetV2
from big2.rl.rangefit import FitConfig, fit, held_out, load_labels


def _name(mask: int) -> str:
    return "pass" if mask == 0 else format_cards(mask)


def _rows(n: int) -> list[dict]:
    """``range-ev labels``-shaped rows: positions after one or two plays of fresh deals,
    three moves each, with made-up cards-left counts over 4 layouts."""
    rng = np.random.default_rng(1)
    rows = []
    for g in range(n):
        s = Big2State.new_deal(100 + g)
        dealt = [_name(h) for h in s.hands]
        history = []
        for _ in range(1 + g % 2):
            m = s.legal_actions()[0]
            s.apply(m)
            history.append(_name(m))
        labels = []
        for m in s.legal_actions()[:3]:
            # Learnable: seat k always ends with 2k + 1 cards in 3 layouts of 4.
            left = [[3 if c == 2 * k + 1 else int(c == 0) for c in range(14)] for k in range(4)]
            labels.append(
                {
                    "move": _name(m),
                    "prior": float(rng.random()),
                    "mean": float(rng.normal()),
                    "left": left,
                }
            )
        rows.append(
            {
                "id": f"g{g}",
                "seat": s.current_player,
                "band": 0,
                "dealt": dealt,
                "history": history,
                "labels": labels,
            }
        )
    rows.append({"id": "gnone", "none": True})
    return rows


def _write(tmp: Path, rows: list[dict]) -> Path:
    p = tmp / "labels.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def test_labels_point_at_their_moves(tmp_path: Path) -> None:
    rows = _rows(6)
    data = load_labels([str(_write(tmp_path, rows))], chunk=4)
    assert len(data.ids) == 6  # the "none" row is skipped
    assert len(data.lab_row) == sum(len(r["labels"]) for r in rows[:6])
    k = 0
    for p, r in enumerate(rows[:6]):
        for lab in r["labels"]:
            assert data.lab_pos[k] == p
            assert data.lo[p] <= data.lab_row[k] < data.hi[p]
            # The first 52 move features are its cards.
            bits = np.flatnonzero(data.actions[data.lab_row[k], :52])
            mask = sum(1 << int(b) for b in bits)
            assert _name(mask) == lab["move"]
            assert np.allclose(data.lab_left[k].sum(-1), 1.0)
            k += 1
    assert data.lab_top.sum() == 6  # one top-prior move a position
    assert held_out(data.ids, 0.5).tolist() == held_out(data.ids, 0.5).tolist()


def test_fit_moves_the_heads_toward_the_labels_and_exports(tmp_path: Path) -> None:
    init = tmp_path / "init.pt"
    torch.manual_seed(0)
    net = QNetV2(NetConfigV2(state_hidden=32, state_out=16, action_out=16, head_hidden=32))
    torch.save(
        {
            "arch": "qnet_v2",
            "model": net.state_dict(),
            "net_config": net.config_dict(),
            "train_config": {"rules": {}},
        },
        init,
    )
    cfg = FitConfig(
        labels=str(_write(tmp_path, _rows(8))),
        init=str(init),
        out=str(tmp_path / "run"),
        epochs=20,
        batch=4,
        lr=3e-3,
        holdout=0.0,
        device="cpu",
        export=True,
    )
    run = fit(cfg, log=lambda _: None)
    log = [json.loads(x) for x in (run / "log.jsonl").read_text().splitlines()]
    assert [r["epoch"] for r in log] == list(range(21))
    assert log[0]["kl"] == 0.0  # the start is the init network itself
    assert min(r["ce"] for r in log[1:]) < log[0]["ce"] - 0.5
    best = torch.load(run / "best.pt", weights_only=False)
    assert best["arch"] == "qnet_v2" and best["info"]["ce"] == min(r["ce"] for r in log)
    assert (run / "best.pknn").read_bytes()[:4] == b"PKNN"
