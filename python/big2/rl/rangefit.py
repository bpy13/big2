"""Fine-tune a network v2's cards-left heads on range-EV labels (plan Task 77, stage 3).

The hint's search reads each new position's value from the network's cards-left
distributions. Those were trained on one real outcome of the move played, under sampled
play. The range-EV check (``docs/study-results/2026-12-10-hint-ev-range-check.md``) scores
the hint against another convention: every move played out with the network's top move in
all seats, averaged over the layouts of the hidden cards that agree with the play so far.

``range-ev labels`` (``crates/evcheck``) writes such labels for fresh positions: per move,
how many of the layouts ended with each seat (relative to the mover) holding 0..13 cards.
This module fits the distributions of the labelled moves to those counts (soft
cross-entropy) and holds the policy where it was with a KL pull on every move's prior, so
the bots' play and the search's prior stay as they are.

Run: ``python -m big2.rl.rangefit --labels <labels.jsonl> --init <hour_88.pt> --out <run dir>``.
Output: ``best.pt`` (lowest held-out loss), ``log.jsonl``, and ``best.pknn`` when
``--export`` is given.
"""

from __future__ import annotations

import argparse
import json
import zlib
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from big2._core import Big2State, Big2VecEnv, parse_cards
from big2.rl.device import resolve_device
from big2.rl.dmc import _to_float
from big2.rl.model import (
    ACTION_LEN,
    STATE_LEN,
    NetConfigV2,
    QNetV2,
    seat_scores,
    segment_log_softmax,
)


@dataclass
class FitConfig:
    labels: str = ""
    init: str = "runs/selfplay_bao2/hour_88.pt"
    out: str = "runs/rangefit/default"
    epochs: int = 6
    #: Positions per minibatch.
    batch: int = 256
    lr: float = 3e-5
    #: Weight of KL(start prior || prior) over every candidate.
    pull: float = 1.0
    #: Share of positions held out (chosen by a hash of the position's id).
    holdout: float = 0.1
    seed: int = 0
    device: str = "auto"
    #: Write ``best.pknn`` (mixed precision, as the app's file) at the end.
    export: bool = False


@dataclass
class LabelData:
    """Labelled positions, encoded as the network sees them."""

    ids: list[str]
    band: np.ndarray  # [P] stage of the deal (0 = 45-52 cards left ... 5 = 2-12)
    states: np.ndarray  # [P, STATE_LEN] uint8
    actions: np.ndarray  # [M, ACTION_LEN] uint8, every legal move of every position
    lo: np.ndarray  # [P] first candidate row of each position
    hi: np.ndarray  # [P] one past its last
    lab_pos: np.ndarray  # [K] position of each labelled move
    lab_row: np.ndarray  # [K] its candidate row
    lab_left: np.ndarray  # [K, 4, 14] float32: share of layouts ending with k cards
    lab_mean: np.ndarray  # [K] float32: the mover's mean final score, points
    lab_top: np.ndarray  # [K] bool: the labelled move with the highest prior


def _cards(text: str) -> int:
    return 0 if text == "pass" else int(parse_cards(text))


def load_labels(paths: list[str], chunk: int = 2048) -> LabelData:
    """Reads ``range-ev labels`` rows (skipping ``none`` rows), rebuilds each position with
    the default rules, and encodes it with the self-play environment's features."""
    rows: list[dict[str, Any]] = []
    for p in paths:
        with open(p, encoding="utf-8") as f:
            rows.extend(r for r in (json.loads(x) for x in f if x.strip()) if r.get("labels"))
    st_parts, ac_parts, counts_all = [], [], []
    lab_pos, lab_row, lab_left, lab_mean, lab_top = [], [], [], [], []
    row_base = 0
    for c0 in range(0, len(rows), chunk):
        part = rows[c0 : c0 + chunk]
        states = []
        for r in part:
            s = Big2State.from_hands([int(parse_cards(h)) for h in r["dealt"]])
            for m in r["history"]:
                s.apply(_cards(m))
            if s.current_player != r["seat"]:
                raise ValueError(f"{r['id']}: seat {r['seat']} is not to move")
            states.append(s)
        env = Big2VecEnv.from_states(states)
        st_b, ac_b, counts_l, ids_l, _ = env.observe()
        if list(ids_l) != list(range(len(part))):
            raise ValueError("every labelled position must be waiting on a decision")
        st_parts.append(np.frombuffer(st_b, dtype=np.uint8).reshape(len(part), STATE_LEN))
        ac_parts.append(np.frombuffer(ac_b, dtype=np.uint8).reshape(-1, ACTION_LEN))
        for j, r in enumerate(part):
            legal = list(env.legal_cards(j))
            top = max(range(len(r["labels"])), key=lambda i: r["labels"][i]["prior"])
            for i, lab in enumerate(r["labels"]):
                left = np.asarray(lab["left"], dtype=np.float32)
                lab_pos.append(c0 + j)
                lab_row.append(row_base + legal.index(_cards(lab["move"])))
                lab_left.append(left / left[0].sum())
                lab_mean.append(lab["mean"])
                lab_top.append(i == top)
            row_base += len(legal)
            counts_all.append(len(legal))
    counts = np.asarray(counts_all, dtype=np.int64)
    lo = np.concatenate([[0], np.cumsum(counts)[:-1]]).astype(np.int64)
    return LabelData(
        ids=[r["id"] for r in rows],
        band=np.asarray([r["band"] for r in rows], dtype=np.int64),
        states=np.concatenate(st_parts),
        actions=np.concatenate(ac_parts),
        lo=lo,
        hi=lo + counts,
        lab_pos=np.asarray(lab_pos, dtype=np.int64),
        lab_row=np.asarray(lab_row, dtype=np.int64),
        lab_left=np.stack(lab_left),
        lab_mean=np.asarray(lab_mean, dtype=np.float32),
        lab_top=np.asarray(lab_top, dtype=bool),
    )


def held_out(ids: list[str], share: float) -> np.ndarray:
    """Positions held out for validation: a fixed hash of the id, so reruns agree."""
    return np.asarray([zlib.crc32(i.encode()) % 10_000 < share * 10_000 for i in ids])


def _batch(
    net: QNetV2, start: QNetV2, data: LabelData, pos: np.ndarray, lab_of: list[np.ndarray], dev: str
) -> dict[str, torch.Tensor]:
    """Losses and predictions on positions ``pos``."""
    cnt = data.hi[pos] - data.lo[pos]
    rows = np.concatenate([np.arange(data.lo[p], data.hi[p]) for p in pos])
    seg = torch.from_numpy(np.repeat(np.arange(len(pos)), cnt)).to(dev)
    states = _to_float(data.states[pos], dev)
    actions = _to_float(data.actions[rows], dev)
    dist, prior = net(states, actions, seg)
    with torch.no_grad():
        _, start_prior = start(states, actions, seg)
    logp = segment_log_softmax(prior.float(), seg, len(pos))
    slp = segment_log_softmax(start_prior.float(), seg, len(pos))
    kl = torch.zeros(len(pos), device=dev).index_add(0, seg, slp.exp() * (slp - logp)).mean()
    # Labelled moves: their rows inside this batch's candidate list.
    first = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    labs = np.concatenate([lab_of[p] for p in pos])
    local = np.repeat(first, [len(lab_of[p]) for p in pos]) + (
        data.lab_row[labs] - np.repeat(data.lo[pos], [len(lab_of[p]) for p in pos])
    )
    logits = dist[torch.from_numpy(local).to(dev)].float()
    target = torch.from_numpy(data.lab_left[labs]).to(dev)
    ce = -(target * torch.log_softmax(logits, dim=-1)).sum(-1).mean()
    score = seat_scores(logits.softmax(-1))[:, 0]
    return {"ce": ce, "kl": kl, "score": score, "labs": torch.from_numpy(labs)}


def _metrics(data: LabelData, labs: np.ndarray, score: np.ndarray) -> dict[str, float]:
    """Score RMS error (points) against the labels' means, and the share of the labels'
    differences from each position's top-prior move that the predictions reproduce."""
    mean = data.lab_mean[labs]
    out = {"rmse": float(np.sqrt(np.mean((score - mean) ** 2)))}
    top_pred: dict[int, float] = {}
    top_mean: dict[int, float] = {}
    for k, lab in enumerate(labs):
        if data.lab_top[lab]:
            top_pred[int(data.lab_pos[lab])] = float(score[k])
            top_mean[int(data.lab_pos[lab])] = float(mean[k])
    num = den = 0.0
    for k, lab in enumerate(labs):
        p = int(data.lab_pos[lab])
        if data.lab_top[lab] or p not in top_pred:
            continue
        dl = mean[k] - top_mean[p]
        dp = score[k] - top_pred[p]
        num += (dl - dp) ** 2
        den += dl**2
    out["share"] = float(1.0 - num / den) if den > 0 else float("nan")
    return out


def evaluate(
    net: QNetV2, start: QNetV2, data: LabelData, pos: np.ndarray, lab_of: list[np.ndarray], dev: str
) -> dict[str, float]:
    """Held-out losses and metrics, overall and by stage."""
    net.eval()
    ce = kl = 0.0
    labs_all, score_all = [], []
    with torch.no_grad():
        for b0 in range(0, len(pos), 1024):
            r = _batch(net, start, data, pos[b0 : b0 + 1024], lab_of, dev)
            n = len(pos[b0 : b0 + 1024])
            ce += r["ce"].item() * n
            kl += r["kl"].item() * n
            labs_all.append(r["labs"].numpy())
            score_all.append(r["score"].cpu().numpy())
    labs, score = np.concatenate(labs_all), np.concatenate(score_all)
    out = {"ce": ce / len(pos), "kl": kl / len(pos), **_metrics(data, labs, score)}
    band = data.band[data.lab_pos[labs]]
    for b in range(6):
        sel = band == b
        if sel.any():
            m = _metrics(data, labs[sel], score[sel])
            out[f"rmse_b{b}"], out[f"share_b{b}"] = m["rmse"], m["share"]
    return out


def _load(path: str, dev: str) -> tuple[QNetV2, dict[str, Any]]:
    ckpt = torch.load(path, map_location=dev, weights_only=False)
    if ckpt.get("arch") != "qnet_v2":
        raise ValueError(f"{path} is not a network v2 checkpoint")
    net = QNetV2(NetConfigV2(**ckpt["net_config"])).to(dev)
    net.load_state_dict(ckpt["model"])
    return net, ckpt


def fit(cfg: FitConfig, data: LabelData | None = None, log: Any = print) -> Path:
    """Fine-tunes ``cfg.init`` on ``cfg.labels``; returns the run folder."""
    dev = resolve_device(cfg.device)
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    run = Path(cfg.out)
    run.mkdir(parents=True, exist_ok=True)
    data = data or load_labels(cfg.labels.split(","))
    order = np.argsort(data.lab_pos, kind="stable")
    bounds = np.searchsorted(data.lab_pos[order], np.arange(len(data.ids) + 1))
    lab_of: list[np.ndarray] = [order[bounds[p] : bounds[p + 1]] for p in range(len(data.ids))]
    hold = held_out(data.ids, cfg.holdout)
    train_pos, val_pos = np.flatnonzero(~hold), np.flatnonzero(hold)
    if len(val_pos) == 0:  # holdout 0 (tests): judge on the training positions
        val_pos = train_pos
    net, ckpt = _load(cfg.init, dev)
    start, _ = _load(cfg.init, dev)
    start.eval()
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr)

    def save(info: dict[str, Any]) -> None:
        payload = {
            "arch": "qnet_v2",
            "model": {k: v.detach().cpu() for k, v in net.state_dict().items()},
            "net_config": net.config_dict(),
            # The rules travel on to the export's metadata.
            "train_config": {**(ckpt.get("train_config") or {}), "rangefit": asdict(cfg)},
            "info": info,
        }
        torch.save(payload, run / "best.pt")

    def record(row: dict[str, Any]) -> None:
        with open(run / "log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(row) + "\n")
        log(json.dumps(row))

    best = evaluate(net, start, data, val_pos, lab_of, dev)
    record({"epoch": 0, "train": len(train_pos), "val": len(val_pos), **best})
    save({"epoch": 0, **best})
    for epoch in range(1, cfg.epochs + 1):
        # No dropout: the fine-tune starts from exactly the app's function.
        net.eval()
        perm = rng.permutation(train_pos)
        sums = {"ce": 0.0, "kl": 0.0}
        n = 0
        for b0 in range(0, len(perm), cfg.batch):
            r = _batch(net, start, data, perm[b0 : b0 + cfg.batch], lab_of, dev)
            loss = r["ce"] + cfg.pull * r["kl"]
            opt.zero_grad()
            loss.backward()  # type: ignore[no-untyped-call]
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sums["ce"] += r["ce"].item()
            sums["kl"] += r["kl"].item()
            n += 1
        val = evaluate(net, start, data, val_pos, lab_of, dev)
        record({"epoch": epoch, "train_ce": sums["ce"] / n, "train_kl": sums["kl"] / n, **val})
        if val["ce"] < best["ce"]:
            best = val
            save({"epoch": epoch, **val})
    if cfg.export:
        from big2.rl.export import export_pvnet_pknn

        export_pvnet_pknn(run / "best.pt", run / "best.pknn")
    return run


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    for f, v in asdict(FitConfig()).items():
        if isinstance(v, bool):
            p.add_argument(f"--{f}", action="store_true", default=v)
        else:
            p.add_argument(f"--{f}", type=type(v), default=v)
    fit(FitConfig(**vars(p.parse_args(argv))))


if __name__ == "__main__":
    main()
