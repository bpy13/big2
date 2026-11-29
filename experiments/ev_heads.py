"""Plan Task 58: train the hour-24 network's EV heads (its cards-left distributions) to match
PUCT-2000 with the history rule, leaving its move choice unchanged.

Stages (``python experiments/ev_heads.py <stage>``, ``PYTHONPATH=python``):

* ``deals [--deals N]``: N hour-24 self-play deals (every seat ``net-t1``: the hour-24
  network's prior at temperature 1, the source of Task 42/54's positions), new seeds
  (``evheads58|<i>``; none is a Task 42 deal). Writes ``runs/p6_evheads/deals.jsonl``: per
  deal the action list and its non-forced decisions with their band of cards left.
* ``pick [--per-band N]``: N non-forced decisions a band (early 37-52 cards in all hands,
  middle 21-36, 17-20, 13-16, 12 or fewer), at random, seeded; ``picked.txt``, in a shuffled
  order so a partial labelling covers every band.
* ``label [--workers W] [--cap-hours H]``: each picked decision labelled by one PUCT-2000
  search as the history grader runs it (Task 56: hour-24 network, c_puct 2.5,
  ``belief="history"``, 256 candidate deals when there are too many to list, exact
  information-set endgame at 12 or fewer hidden cards). One search a decision, not one a
  move (that would cost 3-8 times the cap): every move's EV and visits come from it.
  Resumable; stops when the thread-hours spent reach ``--cap-hours``. ``labels.jsonl``.
* ``train``: fine-tunes only the 56 distribution rows of the head's last layer (weights and
  biases). The shared towers, the head's hidden layers and the policy row are frozen, so
  the prior, and the move the raw network picks, are unchanged bit for bit (the export
  stores each head row at f16 on its own). Loss: Huber on the implied EV of each labelled
  move (moves an exact endgame valued, or with at least ``MIN_VISITS`` visits, weighed by
  visits) plus a KL pull to the old distributions. 10 % of deals held out. Saves
  ``runs/p6_net/selfplay-h24-evh.pt`` and ``.pknn``.
* ``test [--workers W]``: on Task 54's 600 positions: (a) network-only EV error, old heads
  vs new, per band and per Task 55 class, and the raw top move of old vs new ``.pknn``;
  (b) the Task 56 grader (``belief="history"``, one root-fixed search per option) with the
  new network, beside Task 56's rows with the old (``runs/p6_history/puct-<band>.jsonl``).
  Also B3-02's two moves through both networks.
* ``report``: ``runs/p6_evheads/report.md`` and ``summary.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
import zlib
from multiprocessing import Pool
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "experiments"))

OUT = Path(os.environ.get("EVHEADS_OUT", ROOT / "runs/p6_evheads"))
NET = "runs/p6_net/selfplay-h24.pknn"
CKPT = ROOT / "runs/selfplay_luck/hour_24.pt"
NEW_PT = ROOT / (os.environ.get("EVHEADS_NEW", "runs/p6_net/selfplay-h24-evh") + ".pt")
NEW_NET = os.environ.get("EVHEADS_NEW", "runs/p6_net/selfplay-h24-evh") + ".pknn"
SPEC = f"netprior:net={NET},temperature=1"
BANDS = {
    "early": (37, 52),
    "middle": (21, 36),
    "17-20": (17, 20),
    "13-16": (13, 16),
    "le12": (0, 12),
}
SEARCH = {
    "algorithm": "puct",
    "c_puct": 2.5,
    "belief": "history",
    "infoset_endgame": 12,
    "iterations": 2000,
}
#: Moves the search visited fewer times than this get no EV label (their mean is noise).
MIN_VISITS = 20
#: Visits at which a move's label weighs half of an exact one.
HALF_VISITS = 100
HOLDOUT = 10  # percent of deals
TEST_BANDS = ("le12", "13-16")


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def band_of(n: int) -> str:
    return next(b for b, (lo, hi) in BANDS.items() if lo <= n <= hi)


def deal_seed(i: int) -> int:
    return (zlib.crc32(b"evheads58") % 100_000) * 100_000 + i


def held_out(deal_id: int) -> bool:
    return zlib.crc32(f"holdout|{deal_id}".encode()) % 100 < HOLDOUT


def cards_left(state: Any) -> int:
    return sum(bin(h).count("1") for h in state.hands)


def replay(deal_id: int, actions: list[int]) -> Any:
    from big2.games.big2 import Rules

    s = Rules().new_deal(deal_id)
    for a in actions:
        s.apply(a)
    return s


# --------------------------------------------------------------------------- deals


def _play(ds: int) -> str:
    from big2.agents import make_agent
    from big2.games.big2 import Rules

    os.chdir(ROOT)
    s = Rules().new_deal(ds)
    agents = [make_agent(SPEC, seed=ds * 4 + k) for k in range(4)]
    actions, dec = [], []
    while not s.is_terminal:
        if len(s.legal_actions()) > 1:
            dec.append([len(actions), band_of(cards_left(s))])
        a = int(agents[s.current_player].act(s))
        actions.append(a)
        s.apply(a)
    return json.dumps({"deal_id": ds, "actions": actions, "decisions": dec})


def stage_deals(n: int, workers: int) -> None:
    import mine_mistakes as M

    OUT.mkdir(parents=True, exist_ok=True)
    old = {M.deal_seed42(b, i) for b in M.BANDS42 for i in range(1000)}
    old |= {M.deal_seed(b, i) for b in M.BANDS for i in range(1000)}
    seeds = [deal_seed(i) for i in range(n)]
    assert not old & set(seeds), "a Task 42 deal"
    path = OUT / "deals.jsonl"
    done = set()
    if path.exists():
        done = {json.loads(x)["deal_id"] for x in path.read_text().splitlines()}
    todo = [s for s in seeds if s not in done]
    log(f"deals: {len(done)} done, {len(todo)} to play on {workers} workers")
    with path.open("a", encoding="utf-8") as f, Pool(workers) as pool:
        for k, line in enumerate(pool.imap_unordered(_play, todo, chunksize=8), 1):
            f.write(line + "\n")
            if k % 1000 == 0:
                log(f"{k}/{len(todo)}")


def read_deals() -> dict[int, dict[str, Any]]:
    return {
        d["deal_id"]: d for d in map(json.loads, (OUT / "deals.jsonl").read_text().splitlines())
    }


def stage_pick(per_band: int) -> None:
    deals = read_deals()
    by: dict[str, list[str]] = {b: [] for b in BANDS}
    for ds, d in sorted(deals.items()):
        for turn, b in d["decisions"]:
            by[b].append(f"{ds}-{turn}")
    rng = random.Random(58)
    pick = []
    for b, ids in by.items():
        got = rng.sample(ids, min(per_band, len(ids)))
        log(f"{b}: {len(got)} of {len(ids)} non-forced decisions")
        pick += [f"{i}|{b}" for i in got]
    rng.shuffle(pick)
    (OUT / "picked.txt").write_text("\n".join(pick) + "\n", encoding="utf-8")


# --------------------------------------------------------------------------- label

_DEALS: dict[int, dict[str, Any]] = {}


def _init() -> None:
    global _DEALS
    from build_phase2 import no_power_throttling

    no_power_throttling()
    os.chdir(ROOT)
    _DEALS = read_deals()
    try:
        import torch

        torch.set_num_threads(1)
    except ImportError:
        pass


def _label(item: str) -> str:
    from big2._core import analyze

    pid, band = item.split("|")
    ds, turn = map(int, pid.split("-"))
    s = replay(ds, _DEALS[ds]["actions"][:turn])
    t0 = time.perf_counter()
    seed = zlib.crc32(pid.encode())
    a = analyze(s, net=NET, seed=seed, **SEARCH)
    moves = [
        [
            int(m["cards"]),
            int(m["visits"]),
            round(float(m["mean_score"]), 4),
            round(float(m["score_ci95"]), 4),
        ]
        for m in a["moves"]
    ]
    return json.dumps(
        {
            "id": pid,
            "band": band,
            "exact": bool(a.get("exact")),
            "secs": round(time.perf_counter() - t0, 4),
            "moves": moves,
        }
    )


def stage_label(workers: int, cap_hours: float) -> None:
    path = OUT / "labels.jsonl"
    done, spent = set(), 0.0
    if path.exists():
        for r in map(json.loads, path.read_text().splitlines()):
            done.add(r["id"])
            spent += r["secs"]
    todo = [x for x in (OUT / "picked.txt").read_text().split() if x.split("|")[0] not in done]
    log(
        f"label: {len(done)} done ({spent / 3600:.2f} thread-h), {len(todo)} to go, "
        f"cap {cap_hours} thread-h, {workers} workers"
    )
    if spent >= cap_hours * 3600 or not todo:
        return
    t0 = time.perf_counter()
    with path.open("a", encoding="utf-8") as f, Pool(workers, initializer=_init) as pool:
        for k, line in enumerate(pool.imap_unordered(_label, todo, chunksize=4), 1):
            f.write(line + "\n")
            spent += json.loads(line)["secs"]
            if k % 2000 == 0:
                f.flush()
                log(
                    f"{k}/{len(todo)}, {spent / 3600:.2f} thread-h, "
                    f"{time.perf_counter() - t0:.0f} s wall"
                )
            if spent >= cap_hours * 3600:
                log(f"cap reached after {k} labels")
                pool.terminate()
                break
    log(f"label: {len(done) + k} labelled, {spent / 3600:.2f} thread-h")


# --------------------------------------------------------------------------- features


def load_net() -> tuple[Any, dict[str, Any]]:
    from big2.rl.selfplay import load_v2

    return load_v2(CKPT, "cpu")


def encode_state(s: Any) -> tuple[Any, Any, list[int]]:
    import numpy as np
    import torch
    from big2._core import encode
    from big2.rl.model import ACTION_LEN, STATE_LEN

    sb, ab, legal = encode(s)
    st = torch.tensor(
        np.frombuffer(sb, dtype=np.uint8).reshape(1, STATE_LEN).copy(), dtype=torch.float32
    )
    ac = torch.tensor(
        np.frombuffer(ab, dtype=np.uint8).reshape(-1, ACTION_LEN).copy(), dtype=torch.float32
    )
    return st, ac, [int(c) for c in legal]


def penultimate(net: Any, st: Any, ac: Any) -> Any:
    """The head's last hidden layer for every candidate (the input of the 57-output row)."""
    import torch

    idx = torch.zeros(len(ac), dtype=torch.long)
    hand_left = st[idx, :52] - ac[:, :52]
    h = net.state_tower(st)[idx]
    a = net.action_tower(torch.cat([ac, hand_left], dim=1))
    return net.head[:-1](torch.cat([h, a], dim=1))


def _features(lines: list[str]) -> list[tuple[Any, ...]]:
    import torch

    net, _ = load_net()
    out = []
    with torch.no_grad():
        for line in lines:
            r = json.loads(line)
            ds, turn = map(int, r["id"].split("-"))
            st, ac, legal = encode_state(replay(ds, _DEALS[ds]["actions"][:turn]))
            pos = {c: i for i, c in enumerate(legal)}
            rows, ys, ws = [], [], []
            for cards, visits, mean, _ci in r["moves"]:
                if r["exact"]:
                    w = 1.0
                elif visits >= MIN_VISITS:
                    w = visits / (visits + HALF_VISITS)
                else:
                    continue
                rows.append(pos[cards])
                ys.append(mean)
                ws.append(w)
            if not rows:
                continue
            h = penultimate(net, st, ac)[rows]
            out.append((r["id"], r["band"], held_out(ds), h.half(), ys, ws))
    return out


def build_features() -> dict[str, Any]:
    """Frozen features and labels of every labelled move (cached in ``features.pt``)."""
    import torch

    cache = OUT / "features.pt"
    lab = OUT / "labels.jsonl"
    if cache.exists() and cache.stat().st_mtime > lab.stat().st_mtime:
        return torch.load(cache, weights_only=False)
    lines = lab.read_text().splitlines()
    chunks = [lines[i::32] for i in range(32)]
    with Pool(min(8, os.cpu_count() or 1), initializer=_init) as pool:
        parts = pool.map(_features, chunks)
    rows = [x for p in parts for x in p]
    h = torch.cat([x[3] for x in rows]).float()
    n = [len(x[4]) for x in rows]
    d = {
        "h": h,
        "y": torch.tensor([y for x in rows for y in x[4]]),
        "w": torch.tensor([w for x in rows for w in x[5]]),
        "hold": torch.tensor([x[2] for x, k in zip(rows, n, strict=True) for _ in range(k)]),
        "band": [x[1] for x, k in zip(rows, n, strict=True) for _ in range(k)],
        "decisions": len(rows),
    }
    torch.save(d, cache)
    return d


# --------------------------------------------------------------------------- train


def implied_ev(logits: Any) -> Any:
    from big2.rl.model import MAX_CARDS, SEATS, seat_scores

    return seat_scores(logits.reshape(-1, SEATS, MAX_CARDS + 1).softmax(-1))[:, 0]


def stage_train(epochs: int, kl_weight: float, lr: float) -> None:
    import torch
    from big2.rl.export import export_pknn
    from big2.rl.model import DIST_LEN, MAX_CARDS, SEATS

    torch.manual_seed(58)
    d = build_features()
    net, ckpt = load_net()
    last = net.head[-1]
    w0 = last.weight[:DIST_LEN].detach().clone()
    b0 = last.bias[:DIST_LEN].detach().clone()
    W = torch.nn.Parameter(w0.clone())
    B = torch.nn.Parameter(b0.clone())
    h, y, wt, hold = d["h"], d["y"], d["w"], d["hold"]
    tr, te = (~hold).nonzero().squeeze(1), hold.nonzero().squeeze(1)
    with torch.no_grad():
        old_logits = h @ w0.T + b0
        old_lp = old_logits.reshape(-1, SEATS, MAX_CARDS + 1).log_softmax(-1)
    opt = torch.optim.Adam([W, B], lr=lr)

    def losses(idx: Any) -> tuple[Any, Any, Any]:
        lg = h[idx] @ W.T + B
        ev = implied_ev(lg)
        hub = torch.nn.functional.huber_loss(ev / 10, y[idx] / 10, reduction="none", delta=1.0)
        lp = lg.reshape(-1, SEATS, MAX_CARDS + 1).log_softmax(-1)
        kl = (old_lp[idx].exp() * (old_lp[idx] - lp)).sum(-1).mean(-1)
        return (wt[idx] * hub).sum() / wt[idx].sum(), (wt[idx] * kl).sum() / wt[idx].sum(), ev

    def held() -> dict[str, float]:
        with torch.no_grad():
            hub, kl, ev = losses(te)
            err = ev - y[te]
            e0 = implied_ev(old_logits[te]) - y[te]
            ww = wt[te]
            return {
                "huber": float(hub),
                "kl": float(kl),
                "abs_err": float((ww * err.abs()).sum() / ww.sum()),
                "abs_err_old": float((ww * e0.abs()).sum() / ww.sum()),
            }

    hist = [{"epoch": 0, **held()}]
    log(
        f"train: {d['decisions']} decisions, {len(tr)} train moves, {len(te)} held out; "
        f"start {hist[0]}"
    )
    best, best_state = hist[0]["abs_err"], (w0.clone(), b0.clone())
    for ep in range(1, epochs + 1):
        perm = tr[torch.randperm(len(tr))]
        for i in range(0, len(perm), 4096):
            hub, kl, _ = losses(perm[i : i + 4096])
            loss = hub + kl_weight * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        r = {"epoch": ep, **held()}
        hist.append(r)
        log(f"epoch {ep}: {r}")
        if r["abs_err"] < best:
            best, best_state = r["abs_err"], (W.detach().clone(), B.detach().clone())
    with torch.no_grad():
        last.weight[:DIST_LEN] = best_state[0]
        last.bias[:DIST_LEN] = best_state[1]
    ckpt = dict(ckpt)
    ckpt["model"] = {k: v.detach().cpu() for k, v in net.state_dict().items()}
    ckpt["info"] = {
        **(ckpt.get("info") or {}),
        "task58": {
            "source": CKPT.name,
            "kl_weight": kl_weight,
            "lr": lr,
            "epochs": epochs,
            "trained": "head[-1] rows 0-55 only",
        },
    }
    NEW_PT.parent.mkdir(parents=True, exist_ok=True)
    tmp = NEW_PT.with_suffix(".tmp")
    torch.save(ckpt, tmp)
    tmp.replace(NEW_PT)
    export_pknn(NEW_PT, ROOT / NEW_NET)
    (OUT / "train.json").write_text(
        json.dumps(
            {
                "decisions": d["decisions"],
                "train_moves": len(tr),
                "held_moves": len(te),
                "history": hist,
                "best_abs_err": best,
                "kl_weight": kl_weight,
                "lr": lr,
            },
            indent=1,
        ),
        encoding="utf-8",
    )
    log(
        f"saved {NEW_PT.name} and {Path(NEW_NET).name}; held-out abs err "
        f"{hist[0]['abs_err_old']:.3f} -> {best:.3f}"
    )


# --------------------------------------------------------------------------- test


def _new_net_label(args: tuple[str, dict[str, Any]]) -> str:
    """Task 56's grader call with the new network."""
    import history_belief as H
    import mine_mistakes as M

    pid, d = args
    M.NET = NEW_NET
    rec = M.label_puct(
        H.state_of(d), M._mask(d["rec"]["played"]), d["rec"]["seed"], belief="history"
    )
    rec["id"] = pid
    return json.dumps(rec)


def _test_init() -> None:
    from build_phase2 import no_power_throttling

    no_power_throttling()
    os.chdir(ROOT)


def network_rows(band: str) -> list[dict[str, Any]]:
    """Per position: old and new network EV of every move, and both ``.pknn`` top moves."""
    import endgame_accuracy as E
    import history_belief as H
    import torch
    from big2._core import format_cards, net_search
    from big2.rl.selfplay import load_v2

    old, _ = load_v2(CKPT, "cpu")
    new, _ = load_v2(NEW_PT, "cpu")
    dec = E.decisions()
    cls = H.classes(band)
    rows = []
    for line in (ROOT / f"runs/p6_endgame/exact-{band}.jsonl").read_text().splitlines():
        ex = json.loads(line)
        s = H.state_of(dec[ex["id"]])
        st, ac, legal = encode_state(s)
        idx = torch.zeros(len(ac), dtype=torch.long)
        with torch.no_grad():
            ev_old = implied_ev(old(st, ac, idx)[0].reshape(len(ac), -1))
            ev_new = implied_ev(new(st, ac, idx)[0].reshape(len(ac), -1))
        name = {c: (format_cards(c) if c else "pass") for c in legal}
        tops = []
        for path in (NET, NEW_NET):
            cands = net_search(s, net=str(ROOT / path), k=10**6, n=1, depth=0, seed=0)
            tops.append(max(cands["candidates"], key=lambda c: c["prior"])["cards"])
        exact = {m["action"]: m["exact"] for m in ex["moves"]}
        best = max(exact.values())
        pick = max(ex["moves"], key=lambda m: m["prior"])["action"]
        e_old = {name[c]: float(ev_old[i]) for i, c in enumerate(legal)}
        e_new = {name[c]: float(ev_new[i]) for i, c in enumerate(legal)}
        rows.append(
            {
                "id": ex["id"],
                "class": cls.get(ex["id"], "open"),
                "same_top": tops[0] == tops[1],
                "pick_right": exact[pick] >= best - E.TIE,
                "old": {
                    "ev_err": e_old[pick] - exact[pick],
                    "all_abs": sum(abs(e_old[a] - exact[a]) for a in exact) / len(exact),
                },
                "new": {
                    "ev_err": e_new[pick] - exact[pick],
                    "all_abs": sum(abs(e_new[a] - exact[a]) for a in exact) / len(exact),
                },
            }
        )
    return rows


def b302_rows() -> dict[str, Any]:
    import b3_02_puct_diag as D
    import torch
    from big2._core import format_cards
    from big2.rl.selfplay import load_v2

    s = D.position()
    st, ac, legal = encode_state(s)
    idx = torch.zeros(len(ac), dtype=torch.long)
    out = {}
    for tag, path in (("old", CKPT), ("new", NEW_PT)):
        net, _ = load_v2(path, "cpu")
        with torch.no_grad():
            ev = implied_ev(net(st, ac, idx)[0].reshape(len(ac), -1))
        out[tag] = {
            (format_cards(c) if c else "pass"): round(float(ev[i]), 2)
            for i, c in enumerate(legal)
            if (format_cards(c) if c else "pass") in ("Jc", "Qh", "pass")
        }
    out["exact"] = {"Jc": -40.0, "Qh": -39.0, "pass": -46.0}
    return out


def stage_test(workers: int) -> None:
    import endgame_accuracy as E

    os.chdir(ROOT)
    res: dict[str, Any] = {"network": {b: network_rows(b) for b in TEST_BANDS}}
    res["b302"] = b302_rows()
    (OUT / "test-network.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    log("network test written; grading with the new network")
    dec = E.decisions()
    for band in TEST_BANDS:
        path = OUT / f"puct-new-{band}.jsonl"
        done = set()
        if path.exists():
            done = {json.loads(x)["id"] for x in path.read_text().splitlines()}
        ids = [
            x.split("|")[0]
            for x in (ROOT / f"runs/p6_endgame/positions-{band}.txt").read_text().splitlines()
            if x
        ]
        todo = [(i, dec[i]) for i in ids if i not in done]
        with path.open("a", encoding="utf-8") as f, Pool(workers, initializer=_test_init) as p:
            for line in p.imap_unordered(_new_net_label, todo):
                f.write(line + "\n")
                f.flush()
        log(f"{band}: graded")


# --------------------------------------------------------------------------- report


def _m(xs: list[float]) -> float:
    return sum(xs) / len(xs) if xs else float("nan")


def stage_report() -> None:
    import endgame_accuracy as E
    import history_belief as H

    net = json.loads((OUT / "test-network.json").read_text())
    tr = json.loads((OUT / "train.json").read_text())
    summary: dict[str, Any] = {"train": {k: v for k, v in tr.items() if k != "history"}}
    lab = [json.loads(x) for x in (OUT / "labels.jsonl").read_text().splitlines()]
    summary["labels"] = {b: sum(r["band"] == b for r in lab) for b in BANDS}
    summary["label_thread_h"] = sum(r["secs"] for r in lab) / 3600
    L = [
        "### Network alone: EV error against the exact answer (the network's own pick)",
        "",
        "| cards left | spots | n | heads | EV error (mean) | EV error (mean abs) "
        "| all moves (mean abs) |",
        "|---|---|---|---|---|---|---|",
    ]
    same = 0
    total = 0
    summary["network"] = {}
    for band in TEST_BANDS:
        rows = net["network"][band]
        same += sum(r["same_top"] for r in rows)
        total += len(rows)
        groups = {
            "all": rows,
            "split does not matter (A)": [r for r in rows if r["class"] in ("A", "B")],
            "split matters (C)": [r for r in rows if r["class"] == "C"],
        }
        for g, sub in groups.items():
            for tag in ("old", "new"):
                e = [r[tag]["ev_err"] for r in sub]
                s = {
                    "n": len(sub),
                    "ev_err": _m(e),
                    "ev_abs": _m([abs(x) for x in e]),
                    "all_abs": _m([r[tag]["all_abs"] for r in sub]),
                }
                summary["network"].setdefault(band, {}).setdefault(g, {})[tag] = s
                L.append(
                    f"| {H.BAND_NAME[band]} | {g} | {s['n']} | {tag} | "
                    f"{s['ev_err']:+.2f} | {s['ev_abs']:.2f} | {s['all_abs']:.2f} |"
                )
    summary["same_top"] = [same, total]
    L += [
        "",
        f"Raw network top move (old vs new `.pknn` prior): identical on {same} of "
        f"{total} positions.",
        "",
    ]
    L += [
        "### PUCT-2000 with the history rule (Task 56's grader), old network vs new",
        "",
        "| cards left | spots | n | network | right move | mean loss | EV error (mean) "
        "| EV error (mean abs) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    summary["puct"] = {}
    for band in TEST_BANDS:
        cls = H.classes(band)
        oldr = {
            r["id"]: r
            for r in map(json.loads, (H.OUT / f"puct-{band}.jsonl").read_text().splitlines())
        }
        newr = {
            r["id"]: r
            for r in map(json.loads, (OUT / f"puct-new-{band}.jsonl").read_text().splitlines())
        }
        rows = []
        for line in (ROOT / f"runs/p6_endgame/exact-{band}.jsonl").read_text().splitlines():
            ex = json.loads(line)
            if ex["id"] in oldr and ex["id"] in newr:
                rows.append(
                    {
                        "class": cls.get(ex["id"], "open"),
                        "old": E.row(ex, oldr[ex["id"]])["puct"],
                        "new": E.row(ex, newr[ex["id"]])["puct"],
                    }
                )
        groups = {
            "all": rows,
            "split does not matter (A)": [r for r in rows if r["class"] in ("A", "B")],
            "split matters (C)": [r for r in rows if r["class"] == "C"],
        }
        for g, sub in groups.items():
            for tag in ("old", "new"):
                x = [r[tag] for r in sub]
                s = {
                    "n": len(x),
                    "right": _m([float(v["right"]) for v in x]),
                    "loss": _m([v["loss"] for v in x]),
                    "ev_err": _m([v["ev_err"] for v in x]),
                    "ev_abs": _m([abs(v["ev_err"]) for v in x]),
                }
                summary["puct"].setdefault(band, {}).setdefault(g, {})[tag] = s
                L.append(
                    f"| {H.BAND_NAME[band]} | {g} | {s['n']} | {tag} | "
                    f"{100 * s['right']:.1f} % | {s['loss']:.2f} | {s['ev_err']:+.2f} | "
                    f"{s['ev_abs']:.2f} |"
                )
    summary["b302"] = net["b302"]
    b = net["b302"]
    L += [
        "",
        "B3-02 (network alone, EV per move): "
        + "; ".join(
            f"{k} " + ", ".join(f"{m} {v:+.1f}" for m, v in b[k].items())
            for k in ("old", "new", "exact")
        ),
    ]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    text = "# Task 58: EV heads from history search\n\n" + "\n".join(L) + "\n"
    (OUT / "report.md").write_text(text, encoding="utf-8")
    print(text)
    print(json.dumps({k: summary[k] for k in ("labels", "label_thread_h", "train")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("stage", choices=["deals", "pick", "label", "train", "test", "report"])
    ap.add_argument("--deals", type=int, default=40000)
    ap.add_argument("--per-band", type=int, default=40000)
    ap.add_argument("--workers", type=int, default=int(os.environ.get("HKQ_THREADS", "8")))
    ap.add_argument("--cap-hours", type=float, default=38.0)
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--kl-weight", type=float, default=0.05)
    ap.add_argument("--lr", type=float, default=1e-3)
    a = ap.parse_args()
    os.chdir(ROOT)
    if a.stage in ("train", "test"):
        import torch

        torch.set_num_threads(a.workers)
    if a.stage == "deals":
        stage_deals(a.deals, a.workers)
    elif a.stage == "pick":
        stage_pick(a.per_band)
    elif a.stage == "label":
        stage_label(a.workers, a.cap_hours)
    elif a.stage == "train":
        stage_train(a.epochs, a.kl_weight, a.lr)
    elif a.stage == "test":
        stage_test(a.workers)
    else:
        stage_report()


if __name__ == "__main__":
    main()
