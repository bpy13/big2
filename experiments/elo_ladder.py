"""Elo ladder of the bots below the expert (plan Task 40).

    python experiments/elo_ladder.py span     # step 1: random, easy, medium, net t=1, net, expert
    python experiments/elo_ladder.py rungs    # step 2: temperatures at equal Elo steps (bisection)
    python experiments/elo_ladder.py fit      # step 3: each rung vs the one and two above, sized
    python experiments/elo_ladder.py report   # ladder.json and ladder.md from everything played
    python experiments/elo_ladder.py all      # the four in order (each stage resumes)
    python experiments/elo_ladder.py top      # Task 41: hour-88 network on top, today's rules,
                                              # luck-removed ratings -> runs/p6_ladder_top/top.json
    python experiments/elo_ladder.py probes   # Task 73: three more temperatures in that match,
                                              # Task 41's levels held -> .../probes.json
    python experiments/elo_ladder.py all --quick   # a 1/25-size run with cheap searches

Every pairing is an ABAB duplicate match (both rungs hold two seats; four rotations per
deal; last-card duty on, tiered scoring, no four-card plays: the engine's defaults). Each
game is one record ``{"deal", "players", "scores", "seconds"}`` in
``runs/p6_ladder/pairs/<a>__<b>/block_*.json``; the fit (:mod:`big2.teach.grading.elo`)
reads only those records, so the other games can reuse it by writing the same shape.

Ratings: maximum-likelihood Bradley-Terry on the app's pairwise rule (higher final score
wins, equal draws, every seat of one rung against every seat of the other), 400 log10 scale,
anchored so today's ``medium`` is 1200 (hk-games D98, until Task 41 picks the app's medium),
95 % ranges by bootstrap over deals.

Runs from this checkout with ``PYTHONPATH=python`` (the job script sets it); worker
processes come from ``HKQ_THREADS`` (default 8). Deterministic: pairing seeds come from the
rung names, agents from the deal seed and rotation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "python"))

from big2.teach.grading import elo  # noqa: E402

NET = "runs/p6_net/selfplay-h24.pknn"
"""The self-play network (Task 37's export of hour 24), relative to the checkout."""
ANCHOR = ("medium", 1200.0)
SEED = 11
#: Today's app levels exactly as crates/app-api runs them (api.rs, solver.rs): the
#: structured greedy with 10 % random moves, the Q-network at temperature 1, ISMCTS-500 and
#: ISMCTS-10,000 (exploration 0.25, greedy rollout epsilon 0.1, one thread).
OLD_LEVELS = {
    "random": "random",
    "easy": "greedy:structured=1,epsilon=0.1",
    "medium": "qnet:temperature=1.0",
    "hard": "ismcts:iterations=500",
    "expert": "ismcts:iterations=10000",
}
SLOW = {"hard", "expert"}
SPAN_RUNGS = ["random", "easy", "medium", "net-t1", "net"]
"""Step 1 plays these against each other and all but ``medium`` against ``expert``
(``medium`` is in for the anchor; it is cheap)."""
SPAN_DEALS = 500
PROBE_DEALS = 200
FIT_DEALS = 200
TARGET_HALF_WIDTH = 25.0
STEP_RANGE = (150.0, 250.0)
CAP_DEALS = 3000
CAP_DEALS_SLOW = 500
TAU_RANGE = (0.02, 50.0)
MAX_BISECTIONS = 8
BLOCK = 50
RESAMPLES = 1000


def log(msg: str) -> None:
    print(f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}", flush=True)


def write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2), encoding="utf-8")
    tmp.replace(path)


def net_spec(temperature: float) -> str:
    return f"netprior:net={NET},temperature={temperature:g}"


def tau_name(temperature: float) -> str:
    return "net" if temperature == 0 else f"net-t{temperature:g}"


class Ladder:
    """The study's state on disk: rung specs, played games, fitted ratings."""

    def __init__(self, out: Path, quick: bool, threads: int) -> None:
        self.out = out
        self.quick = quick
        self.threads = threads
        self.scale = 1 / 25 if quick else 1.0
        self.rungs: dict[str, str] = {}  # name -> spec (rungs, old levels and probes)
        self.kinds: dict[str, str] = {}  # name -> "ladder" | "old-level" | "probe"
        self.rules_kwargs: dict[str, Any] = {}
        self.load()
        for name, spec in OLD_LEVELS.items():
            if quick and name == "hard":
                spec = "ismcts:iterations=100"
            if quick and name == "expert":
                spec = "ismcts:iterations=300"
            self.add(name, spec, "ladder" if name == "random" else "old-level")
        self.add("net", net_spec(0.0), "ladder")
        self.add("net-t1", net_spec(1.0), "ladder")

    # -- registry -------------------------------------------------------------------------
    def load(self) -> None:
        p = self.out / "rungs.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            self.rungs, self.kinds = d["specs"], d["kinds"]

    def save(self) -> None:
        write_json(self.out / "rungs.json", {"specs": self.rungs, "kinds": self.kinds})

    def add(self, name: str, spec: str, kind: str) -> None:
        if name not in self.rungs:
            self.rungs[name] = spec
            self.kinds[name] = kind
            self.save()
        elif kind == "ladder" and self.kinds[name] != "ladder":
            self.kinds[name] = kind
            self.save()

    def deals(self, n: int) -> int:
        return max(BLOCK if not self.quick else 10, int(round(n * self.scale)))

    # -- games ----------------------------------------------------------------------------
    def pair_dir(self, a: str, b: str) -> Path:
        a, b = sorted((a, b))
        return self.out / "pairs" / f"{a}__{b}"

    def pair_seed(self, a: str, b: str) -> int:
        a, b = sorted((a, b))
        return (zlib.crc32(f"{a}|{b}".encode()) % 100_000) * 100_000

    def played(self, a: str, b: str) -> int:
        """Deals played so far between ``a`` and ``b`` (whole blocks)."""
        return sum(self._block_range(p)[1] - self._block_range(p)[0] for p in self._blocks(a, b))

    def _blocks(self, a: str, b: str) -> list[Path]:
        return sorted(
            self.pair_dir(a, b).glob("block_d*.json"), key=lambda p: self._block_range(p)[0]
        )

    @staticmethod
    def _block_range(p: Path) -> tuple[int, int]:
        lo, hi = p.stem[len("block_d") :].split("-")
        return int(lo), int(hi)

    def play(self, a: str, b: str, deals: int) -> None:
        """Brings the pairing up to ``deals`` deals (ABAB, four rotations each)."""
        have = self.played(a, b)
        if have >= deals:
            return
        block = BLOCK if not self.quick else 10
        base = self.pair_seed(a, b)
        names = [a, b, a, b]
        specs = {a: self.rungs[a], b: self.rungs[b]}
        log(f"play {a} vs {b}: {have} -> {deals} deals ({self.threads} workers)")
        t0 = time.perf_counter()
        for lo in range(have, deals, block):
            hi = min(lo + block, deals)
            seeds = [base + d for d in range(lo, hi)]
            games = play_deals(names, specs, seeds, self.threads)
            write_json(self.pair_dir(a, b) / f"block_d{lo}-{hi}.json", {"games": games})
        log(f"  done in {time.perf_counter() - t0:.0f} s")

    def games(self) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        for d in sorted((self.out / "pairs").glob("*__*")) if (self.out / "pairs").exists() else []:
            for p in sorted(d.glob("block_d*.json")):
                out.extend(json.loads(p.read_text(encoding="utf-8"))["games"])
        return out

    def pairings(self) -> list[dict[str, Any]]:
        """Every pairing with its deals and the thread-seconds its moves took."""
        rows = []
        if not (self.out / "pairs").exists():
            return rows
        for d in sorted((self.out / "pairs").glob("*__*")):
            a, b = d.name.split("__")
            secs = 0.0
            n = 0
            for p in d.glob("block_d*.json"):
                for g in json.loads(p.read_text(encoding="utf-8"))["games"]:
                    secs += sum(g["seconds"])
                n += self._block_range(p)[1] - self._block_range(p)[0]
            rows.append({"a": a, "b": b, "deals": n, "thread_seconds": round(secs, 1)})
        return rows

    # -- fits -----------------------------------------------------------------------------
    def fit(self) -> dict[str, float]:
        return elo.fit_elo(self.games(), anchor=ANCHOR)

    def report(
        self, order: list[str] | None = None, resamples: int = RESAMPLES
    ) -> elo.LadderReport:
        return elo.ladder_report(
            self.games(), anchor=ANCHOR, resamples=resamples, seed=SEED, order=order
        )

    def ladder_names(self) -> list[str]:
        return [n for n, k in self.kinds.items() if k == "ladder"]

    def level_names(self) -> list[str]:
        return [n for n, k in self.kinds.items() if k in ("ladder", "old-level")]


def _play_block(
    names: list[str], specs: dict[str, str], seeds: list[int], rules_kwargs: dict[str, Any]
) -> list[dict[str, Any]]:
    """Worker: plays the deals in duplicate, one record per game."""
    from big2.agents import make_agent
    from big2.eval.tournament import _seatings, play_game
    from big2.games.big2 import Rules

    rules = Rules(**rules_kwargs)
    out = []
    for ds in seeds:
        deal = rules.new_deal(ds)
        for rot, seat_names in enumerate(_seatings(names, ds, False)):
            agents = [make_agent(specs[nm], seed=ds * 4 + rot) for nm in seat_names]
            move_time = [0.0] * 4
            final = play_game(deal.copy(), agents, move_time)
            assert final.scores is not None
            out.append(
                {
                    "deal": ds,
                    "players": seat_names,
                    "scores": [float(x) for x in final.scores],
                    "seconds": [round(t, 4) for t in move_time],
                }
            )
    return out


def play_deals(
    names: list[str], specs: dict[str, str], seeds: list[int], workers: int
) -> list[dict[str, Any]]:
    if workers <= 1 or len(seeds) <= 1:
        return _play_block(names, specs, seeds, {})
    workers = min(workers, len(seeds))
    chunks = [seeds[i::workers] for i in range(workers)]
    with ProcessPoolExecutor(workers) as pool:
        parts = list(
            pool.map(_play_block, [names] * workers, [specs] * workers, chunks, [{}] * workers)
        )
    by_seed = {g["deal"]: [] for g in (x for part in parts for x in part)}
    for part in parts:
        for g in part:
            by_seed[g["deal"]].append(g)
    return [g for s in seeds for g in by_seed[s]]


# -- stages -------------------------------------------------------------------------------


def stage_span(lad: Ladder) -> dict[str, Any]:
    pairs = [(a, b) for i, a in enumerate(SPAN_RUNGS) for b in SPAN_RUNGS[i + 1 :]]
    pairs += [(r, "expert") for r in SPAN_RUNGS if r != "medium"]
    for a, b in pairs:
        lad.play(a, b, lad.deals(SPAN_DEALS))
    rep = lad.report(order=None, resamples=RESAMPLES // 4)
    span = rep.elo["net"] - rep.elo["random"]
    res = {
        "deals_per_pairing": lad.deals(SPAN_DEALS),
        "elo": rep.elo,
        "range95": rep.range95,
        "order": rep.order,
        "span_random_to_net": span,
        "pairings": lad.pairings(),
    }
    write_json(lad.out / "span.json", res)
    log(
        f"span: {json.dumps({k: round(v) for k, v in rep.elo.items()})}; random->net {span:.0f} Elo"
    )
    return res


def targets_for(span_lo: float, span_hi: float) -> list[float]:
    """Equal Elo steps over the span, 150-250 apart (fewer, wider steps when it is narrow)."""
    span = span_hi - span_lo
    if span < STEP_RANGE[0]:
        return []
    n = max(1, round(span / 200.0))
    while n > 1 and span / n < STEP_RANGE[0]:
        n -= 1
    while span / n > STEP_RANGE[1]:
        n += 1
    step = span / n
    return [span_lo + step * k for k in range(1, n)]


def nearest_known(elo_by: dict[str, float], known: list[str], target: float) -> list[str]:
    """The two known rungs nearest to ``target`` in Elo (one below and one above if both exist)."""
    below = [n for n in known if elo_by[n] <= target]
    above = [n for n in known if elo_by[n] > target]
    picks = []
    if below:
        picks.append(max(below, key=lambda n: elo_by[n]))
    if above:
        picks.append(min(above, key=lambda n: elo_by[n]))
    if len(picks) < 2:
        rest = sorted((n for n in known if n not in picks), key=lambda n: abs(elo_by[n] - target))
        picks += rest[: 2 - len(picks)]
    return picks


def stage_rungs(lad: Ladder) -> dict[str, Any]:
    """Step 2: a temperature per target Elo, by bisection on log(temperature)."""
    fit = lad.fit()
    lo, hi = fit["random"], fit["net"]
    targets = targets_for(lo, hi)
    log(f"rungs: span {lo:.0f} -> {hi:.0f}, targets {[round(t) for t in targets]}")
    cheap = [n for n in lad.level_names() if n not in SLOW and n in fit]
    chosen: dict[str, Any] = {}
    probes: dict[float, str] = {0.0: "net", 1.0: "net-t1"}
    for name, spec in lad.rungs.items():
        if spec.startswith("netprior:"):
            probes[float(spec.rsplit("temperature=", 1)[1])] = name
    for target in targets:
        fit = lad.fit()
        known = [n for n in cheap + list(probes.values()) if n in fit]
        close = min(known, key=lambda n: abs(fit[n] - target))
        if abs(fit[close] - target) <= TARGET_HALF_WIDTH and lad.rungs[close].startswith(
            "netprior:"
        ):
            log(f"  target {target:.0f}: {close} already at {fit[close]:.0f}")
            lad.add(close, lad.rungs[close], "ladder")
            chosen[close] = {
                "target": target,
                "elo": fit[close],
                "temperature": float(lad.rungs[close].rsplit("=", 1)[1]),
            }
            continue
        # Bracket: Elo falls as the temperature rises.
        lo_t, hi_t = math.log(TAU_RANGE[0]), math.log(TAU_RANGE[1])
        for t, nm in probes.items():
            if t <= 0 or nm not in fit:
                continue
            if fit[nm] > target:
                lo_t = max(lo_t, math.log(t))
            else:
                hi_t = min(hi_t, math.log(t))
        best: tuple[float, str, float] | None = None
        for _ in range(MAX_BISECTIONS):
            tau = float(f"{math.exp((lo_t + hi_t) / 2):.3g}")
            name = tau_name(tau)
            lad.add(name, net_spec(tau), "probe")
            probes[tau] = name
            opponents = nearest_known(fit, [n for n in known if n != name], target)
            for opp in opponents:
                lad.play(name, opp, lad.deals(PROBE_DEALS))
            fit = lad.fit()
            known = [n for n in cheap + list(probes.values()) if n in fit]
            e = fit[name]
            log(f"  target {target:.0f}: t={tau:g} -> {e:.0f} Elo (vs {', '.join(opponents)})")
            if best is None or abs(e - target) < abs(best[2] - target):
                best = (tau, name, e)
            if abs(e - target) <= TARGET_HALF_WIDTH:
                break
            if e > target:
                lo_t = math.log(tau)
            else:
                hi_t = math.log(tau)
        assert best is not None
        tau, name, e = best
        lad.add(name, net_spec(tau), "ladder")
        chosen[name] = {"target": target, "elo": e, "temperature": tau}
    res = {"span": [lo, hi], "targets": targets, "chosen": chosen, "elo": lad.fit()}
    write_json(lad.out / "rungs_stage.json", res)
    return res


def required_pairs(order: list[str]) -> list[tuple[str, str]]:
    """Each rung with the one and two above it."""
    pairs = []
    for i, a in enumerate(order):
        for b in order[i + 1 : i + 3]:
            pairs.append((a, b))
    return pairs


def cap_for(lad: Ladder, a: str, b: str) -> int:
    return lad.deals(CAP_DEALS_SLOW if a in SLOW or b in SLOW else CAP_DEALS)


def stage_fit(lad: Ladder) -> dict[str, Any]:
    """Step 3: every rung (and old level) plays the one and two above; then each adjacent
    gap's pairing grows until its 95 % half-width is at most 25 Elo or its cap is reached."""
    names = lad.level_names()
    fit = lad.fit()
    for n in names:
        if n not in fit:  # hard has not played yet: start it between medium and expert
            fit[n] = (fit.get("medium", 1200.0) + fit.get("expert", 1500.0)) / 2
    for round_ in range(6):
        order = sorted(names, key=lambda n: fit[n])
        todo = [(a, b) for a, b in required_pairs(order) if lad.played(a, b) < lad.deals(FIT_DEALS)]
        log(
            f"fit round {round_}: order {order}; {len(todo)} pairings to bring to "
            f"{lad.deals(FIT_DEALS)} deals"
        )
        for a, b in todo:
            lad.play(a, b, lad.deals(FIT_DEALS))
        fit = lad.fit()
        if sorted(names, key=lambda n: fit[n]) == order and not todo:
            break
    notes: dict[str, str] = {}
    for _ in range(5):
        order = sorted(names, key=lambda n: fit[n])
        rep = lad.report(order=order, resamples=RESAMPLES // 4)
        grew = False
        for g in rep.gaps:
            a, b = g["lower"], g["upper"]
            have = lad.played(a, b)
            if have == 0:
                lad.play(a, b, lad.deals(FIT_DEALS))
                grew = True
                continue
            if g["half_width"] <= TARGET_HALF_WIDTH:
                continue
            need = elo.deals_for_half_width(have, g["half_width"], TARGET_HALF_WIDTH)
            need = int(math.ceil(need / BLOCK) * BLOCK)
            cap = cap_for(lad, a, b)
            if need > cap:
                need = cap
            if need > have:
                log(
                    f"  gap {a} -> {b}: half-width {g['half_width']:.0f} on {have} deals; to {need}"
                )
                lad.play(a, b, need)
                grew = True
            elif g["half_width"] > TARGET_HALF_WIDTH:
                notes[f"{a}->{b}"] = (
                    f"half-width {g['half_width']:.0f} Elo at the cap of {cap} deals"
                    + (" (a search bot: 0.26 s a move)" if a in SLOW or b in SLOW else "")
                )
        fit = lad.fit()
        if not grew:
            break
    # The ladder's own adjacent gaps (old levels sit between some rungs): direct pairings,
    # grown the same way. These rungs are all network or random players, so this is cheap.
    for _ in range(5):
        ladder = sorted(lad.ladder_names(), key=lambda n: fit[n])
        rep = lad.report(order=ladder, resamples=RESAMPLES // 4)
        grew = False
        for g in rep.gaps:
            a, b = g["lower"], g["upper"]
            have = lad.played(a, b)
            need = lad.deals(FIT_DEALS) if have == 0 else have
            if g["half_width"] > TARGET_HALF_WIDTH and have > 0:
                need = elo.deals_for_half_width(have, g["half_width"], TARGET_HALF_WIDTH)
                need = min(int(math.ceil(need / BLOCK) * BLOCK), cap_for(lad, a, b))
            if need > have:
                log(f"  ladder gap {a} -> {b}: half-width {g['half_width']:.0f}; to {need} deals")
                lad.play(a, b, need)
                grew = True
            elif g["half_width"] > TARGET_HALF_WIDTH:
                notes[f"{a}->{b}"] = (
                    f"half-width {g['half_width']:.0f} Elo at the cap of {cap_for(lad, a, b)} deals"
                )
        fit = lad.fit()
        if not grew:
            break
    res = {"order": sorted(names, key=lambda n: fit[n]), "elo": fit, "notes": notes}
    write_json(lad.out / "fit_stage.json", res)
    return res


def stage_report(lad: Ladder) -> dict[str, Any]:
    names = lad.level_names()
    fit = lad.fit()
    names = [n for n in names if n in fit]
    order = sorted(names, key=lambda n: fit[n])
    rep = lad.report(order=order, resamples=RESAMPLES if not lad.quick else 200)
    pairings = lad.pairings()
    deals_of = {n: 0 for n in rep.elo}
    for p in pairings:
        deals_of[p["a"]] += p["deals"]
        deals_of[p["b"]] += p["deals"]
    ladder = [n for n in order if lad.kinds[n] == "ladder"]
    rungs = []
    for n in order:
        spec = lad.rungs[n]
        rungs.append(
            {
                "name": n,
                "kind": lad.kinds[n],
                "spec": spec,
                "temperature": float(spec.rsplit("temperature=", 1)[1])
                if spec.startswith("netprior:")
                else None,
                "elo": round(rep.elo[n], 1),
                "range95": [round(x, 1) for x in rep.range95[n]],
                "deals": deals_of[n],
            }
        )
    gaps = [
        {
            **g,
            "gap": round(g["gap"], 1),
            "range95": [round(x, 1) for x in g["range95"]],
            "half_width": round(g["half_width"], 1),
            "deals": lad.played(g["lower"], g["upper"]),
            "within_25": g["half_width"] <= TARGET_HALF_WIDTH,
        }
        for g in rep.gaps
    ]
    ladder_gaps = [
        {
            **g,
            "gap": round(g["gap"], 1),
            "range95": [round(x, 1) for x in g["range95"]],
            "half_width": round(g["half_width"], 1),
            "deals": lad.played(g["lower"], g["upper"]),
            "within_25": g["half_width"] <= TARGET_HALF_WIDTH,
        }
        for g in lad.report(order=ladder, resamples=rep.resamples).gaps
    ]
    fit_notes = {}
    p = lad.out / "fit_stage.json"
    if p.exists():
        fit_notes = json.loads(p.read_text(encoding="utf-8")).get("notes", {})
    thread_hours = sum(p["thread_seconds"] for p in pairings) / 3600
    res = {
        "task": "Task 40: ladder rungs below the expert and their Elo",
        "network": NET,
        "anchor": {
            "rung": ANCHOR[0],
            "elo": ANCHOR[1],
            "why": "hk-games D98: today's medium = 1200 until Task 41 picks the app's medium",
        },
        "quick": lad.quick,
        "settings": {
            "lineup": "ABAB, four rotations per deal (duplicate), duty on, tiered scoring",
            "pairwise_rule": "higher final score = 1, equal = 0.5, every seat of one rung "
            "vs every seat of the other",
            "fit": "maximum-likelihood Bradley-Terry, draws as half, 400 log10 scale",
            "ranges": f"95 % percentile bootstrap over deals, {rep.resamples} resamples",
            "span_deals": lad.deals(SPAN_DEALS),
            "probe_deals": lad.deals(PROBE_DEALS),
            "fit_deals_first": lad.deals(FIT_DEALS),
            "target_gap_half_width": TARGET_HALF_WIDTH,
            "caps": {
                "network rungs": lad.deals(CAP_DEALS),
                "hard/expert": lad.deals(CAP_DEALS_SLOW),
            },
            "seed": SEED,
        },
        "rungs": rungs,
        "ladder": ladder,
        "ladder_gaps": ladder_gaps,
        "adjacent_gaps_all": gaps,
        "strict_order": all(g["gap"] > 0 for g in gaps),
        "ladder_gaps_within_25": all(g["within_25"] for g in ladder_gaps),
        "old_levels": {
            n: {"elo": round(rep.elo[n], 1), "range95": [round(x, 1) for x in rep.range95[n]]}
            for n in OLD_LEVELS
            if n in rep.elo
        },
        "gap_notes": fit_notes,
        "pairings": pairings,
        "thread_hours": round(thread_hours, 2),
        "games": rep.games,
        "deals": rep.deals,
    }
    write_json(lad.out / "ladder.json", res)
    (lad.out / "ladder.md").write_text(markdown(res), encoding="utf-8")
    log(
        f"report: {len(rungs)} rungs, strict order {res['strict_order']}, ladder gaps within "
        f"25: {res['ladder_gaps_within_25']}, {thread_hours:.1f} thread-hours"
    )
    return res


def markdown(res: dict[str, Any]) -> str:
    lines = [
        "| rung | kind | setting | Elo | 95 % range | deals |",
        "|---|---|---|---|---|---|",
    ]
    for r in res["rungs"]:
        lines.append(
            f"| `{r['name']}` | {r['kind']} | `{r['spec'].replace(NET, '<net>')}` | "
            f"{r['elo']:.0f} | [{r['range95'][0]:.0f}, {r['range95'][1]:.0f}] | {r['deals']} |"
        )
    lines += [
        "",
        "| lower | upper | gap | 95 % range | deals | within ±25 |",
        "|---|---|---|---|---|---|",
    ]
    for g in res["adjacent_gaps_all"]:
        lines.append(
            f"| `{g['lower']}` | `{g['upper']}` | {g['gap']:+.0f} | "
            f"[{g['range95'][0]:.0f}, {g['range95'][1]:.0f}] | "
            f"{g['deals']} | {'yes' if g['within_25'] else 'no'} |"
        )
    lines += ["", "| pairing | deals | thread-h |", "|---|---|---|"]
    for p in res["pairings"]:
        lines.append(
            f"| `{p['a']}` vs `{p['b']}` | {p['deals']} | {p['thread_seconds'] / 3600:.2f} |"
        )
    lines.append(
        f"\nTotal: {res['thread_hours']:.1f} thread-hours, {res['games']} games "
        f"on {res['deals']} deals."
    )
    return "\n".join(lines) + "\n"


# -- Task 41: the final ladder with the hour-88 network on top, under today's rules ------------

TOP_NET = "runs/p6_net/selfplay-bao2-h88.pknn"
"""The expert network (the owner, 2026-12-05: hour 88 of the 包 run), exported by `big2 rl export`."""
TOP_ORDER = [
    "random",
    "n88-t7.07",
    "n88-t4.34",
    "easy",
    "n88-t2.66",
    "medium",
    "hard",
    "n88-t1",
    "n88",
]
"""Expected order, weakest first (Task 68b's ladder; the per-deal fit below checks it). Each rung
plays the one and two above it."""
TOP_DEALS = 250
TOP_DEALS_SLOW = 150
TOP_LUCK_M = 8
"""Sampled self-plays (hour-88 network, tau 1) a deal for the luck term (Task 43 used 16; 8 halves
the ~9 thread-hours of luck games a full run would cost)."""


def top_specs() -> dict[str, str]:
    specs = {n: OLD_LEVELS[n] for n in ("random", "easy", "medium", "hard")}
    for t in (7.07, 4.34, 2.66, 1.0, 0.0):
        name = "n88" if t == 0 else f"n88-t{t:g}"
        specs[name] = f"netprior:net={TOP_NET},temperature={t:g}"
    return specs


def _top_luck_block(seeds: list[int]) -> list[dict[str, Any]]:
    """Worker: the hour-88 network plays each deal ``TOP_LUCK_M`` times in all four seats
    (temperature 1); returns each seat's mean score."""
    import numpy as np
    from big2.agents import make_agent
    from big2.eval.tournament import play_game
    from big2.games.big2 import Rules

    rules = Rules()
    out = []
    for ds in seeds:
        deal = rules.new_deal(ds)
        scores = np.zeros((TOP_LUCK_M, 4))
        for i in range(TOP_LUCK_M):
            agents = [
                make_agent(f"netprior:net={TOP_NET},temperature=1", seed=ds * 64 + i * 4 + s)
                for s in range(4)
            ]
            scores[i] = play_game(deal.copy(), agents).scores
        out.append({"deal": ds, "mean": [round(float(x), 4) for x in scores.mean(0)]})
    return out


def top_luck(lad: Ladder, games: list[dict[str, Any]]) -> dict[int, list[float]]:
    path = lad.out / "luck-m16.jsonl"
    have: dict[int, list[float]] = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                have[r["deal"]] = r["mean"]
    todo = sorted({g["deal"] for g in games} - set(have))
    log(f"top luck: {len(have)} deals done, {len(todo)} to play")
    chunk = lad.threads * 25
    with path.open("a", encoding="utf-8") as f:
        for lo in range(0, len(todo), chunk):
            part = todo[lo : lo + chunk]
            pieces = [p for p in (part[i :: lad.threads] for i in range(lad.threads)) if p]
            with ProcessPoolExecutor(len(pieces)) as pool:
                for recs in pool.map(_top_luck_block, pieces):
                    for r in recs:
                        have[r["deal"]] = r["mean"]
                        f.write(json.dumps(r) + "\n")
            f.flush()
    return have


def stage_top(lad: Ladder) -> dict[str, Any]:
    """Plays the ladder again under today's rules with the hour-88 network on top, rates it on
    the shared luck-removed scale (:mod:`big2.teach.grading.chess`, Task 68b's config) and
    writes ``top.json``; the per-deal Bradley-Terry fit is only the ordering check."""
    from big2.teach.grading import chess as C

    specs = top_specs()
    for name, spec in specs.items():
        lad.rungs[name] = spec
        lad.kinds[name] = "ladder"
    lad.save()
    for i, a in enumerate(TOP_ORDER):
        for b in TOP_ORDER[i + 1 : i + 3]:
            slow = "hard" in (a, b)
            lad.play(a, b, lad.deals(TOP_DEALS_SLOW if slow else TOP_DEALS))
    games = lad.games()
    luck = top_luck(lad, games)

    n = C.SESSION_DEALS
    pairs = C.pair_diffs(games, luck, C.LUCK_WEIGHT)
    ratings = C.fit_ratings(pairs, "random", n, C.RANDOM_RATING)
    ci = C.bootstrap(
        games, luck, "random", n, C.LUCK_WEIGHT, resamples=100, zero_value=C.RANDOM_RATING
    )
    per_deal = elo.fit_elo(games, anchor=("medium", 1200.0))
    order = sorted(ratings, key=ratings.get)

    # five app levels: random, expert = the top rung, three rungs nearest equal steps between
    rungs_ok = [r for r in order if r not in ("random", "n88")]
    lo, hi = C.display_rating(ratings["random"]), ratings["n88"]
    chosen = ["random"]
    for k in (1, 2, 3):
        target = lo + (hi - lo) * k / 4
        chosen.append(
            min((r for r in rungs_ok if r not in chosen), key=lambda r: abs(ratings[r] - target))
        )
    chosen.append("n88")

    secs: dict[str, list[float]] = {}
    for g in games:
        for nm, t in zip(g["players"], g["seconds"], strict=True):
            secs.setdefault(nm, []).append(t)
    res = {
        "net": TOP_NET,
        "session_deals": n,
        "random_rating": C.RANDOM_RATING,
        "luck_weight": C.LUCK_WEIGHT,
        "order_expected": TOP_ORDER,
        "order_fitted_luck_removed": order,
        "order_fitted_per_deal": sorted(per_deal, key=per_deal.get),
        "rungs": {
            r: {
                "spec": specs.get(r),
                "rating": round(ratings[r], 1),
                "shown": round(C.display_rating(ratings[r]), 1),
                "range95": [round(x, 1) for x in ci.get(r, (float("nan"),) * 2)],
                "per_deal_elo": round(per_deal[r], 1),
                "seconds_per_game_seat_mean": round(sum(secs[r]) / len(secs[r]), 4),
            }
            for r in order
        },
        "app_levels_proposed": dict(
            zip(["random", "easy", "medium", "hard", "expert"], chosen, strict=True)
        ),
        "pairings": lad.pairings(),
        "games": len(games),
        "deals": len({g["deal"] for g in games}),
    }
    write_json(lad.out / "top.json", res)
    log("top: " + json.dumps({r: round(ratings[r]) for r in order}))
    log("top app levels: " + json.dumps(res["app_levels_proposed"]))
    return res


# -- Task 73: three more temperatures, rated against Task 41's levels held at their numbers -----

PROBE_TARGETS = [
    # (target rating, first tau, the two rated levels around the target that the probe plays)
    (550.0, 5.5, ("n88-t7.07", "n88-t4.34")),
    (1150.0, 3.5, ("n88-t4.34", "easy")),
    (2000.0, 2.0, ("n88-t2.66", "hard")),
]
"""The owner, 2026-12-08 (hk-games `docs/design/bot-ladder.md` section 4): a level about every 300
points; these fill the gaps 245-862, 862-1,411 and 1,677-2,311."""
PROBE_TOLERANCE = 100.0
PROBE_TRIES = 4
T73_DEALS = (500, 300)
"""Deals per probe pairing (against ``hard``: the second); network games cost milliseconds."""


def fit_fixed(pairs: dict[tuple[str, str], Any], name: str, fixed: dict[str, float]) -> float:
    """``name``'s rating with every opponent held at its ``fixed`` rating: the inverse-variance
    weighted mean over its pairings of (opponent + the pairing's gap), as in
    :func:`big2.teach.grading.chess.fit_ratings`."""
    from big2.teach.grading import chess as C

    scale = C.POINTS_PER_Z * math.sqrt(C.SESSION_DEALS)
    num = den = 0.0
    for (a, b), p in pairs.items():
        if name not in (a, b) or (b if a == name else a) not in fixed:
            continue
        mu, sigma, se = p.stats()
        gap = scale * mu / sigma if a == name else -scale * mu / sigma
        w = 1.0 / max(scale * se / sigma, 1e-9) ** 2
        num += w * (fixed[b if a == name else a] + gap)
        den += w
    return num / den


def next_tau(known: dict[float, float], target: float) -> float:
    """The temperature whose rating should be ``target``: linear in log tau between the two
    measured temperatures around it (rating falls as tau rises), or past the nearest two."""
    pts = sorted(known.items())  # tau ascending, rating descending
    steps = list(zip(pts, pts[1:], strict=False))
    around = [s for s in steps if s[1][1] <= target <= s[0][1]]
    (t1, r1), (t2, r2) = around[0] if around else steps[0 if target > pts[0][1] else -1]
    f = (target - r1) / (r2 - r1) if r2 != r1 else 0.5
    return round(math.exp(math.log(t1) + f * (math.log(t2) - math.log(t1))), 2)


def stage_probes(lad: Ladder) -> dict[str, Any]:
    """Rates three new hour-88 temperatures near 550, 1,150 and 2,000 points in Task 41's match
    (same pairs folder, luck games and scale). Task 41's ratings stay as they are; each probe
    plays the two rated levels around its target and is rated with those held fixed, moving its
    tau until it lands within ``PROBE_TOLERANCE``. Writes ``probes.json``."""
    from big2.teach.grading import chess as C

    top = json.loads((lad.out / "top.json").read_text(encoding="utf-8"))
    fixed = {r: v["rating"] for r, v in top["rungs"].items()}
    known = {
        float(v["spec"].rsplit("=", 1)[1]): v["rating"]
        for r, v in top["rungs"].items()
        if r.startswith("n88-t")
    }
    found: dict[float, tuple[float, str]] = {}  # target -> the closest try (tau, name)
    tries: list[dict[str, Any]] = []
    for target, tau, around in PROBE_TARGETS:
        for _ in range(PROBE_TRIES):
            name = f"n88-t{tau:g}"
            lad.add(name, f"netprior:net={TOP_NET},temperature={tau:g}", "probe")
            for b in around:
                lad.play(name, b, lad.deals(T73_DEALS[b == "hard"]))
            games = [g for g in lad.games() if name in g["players"]]
            luck = top_luck(lad, games)
            rating = fit_fixed(C.pair_diffs(games, luck, C.LUCK_WEIGHT), name, fixed)
            known[tau] = rating
            tries.append({"target": target, "tau": tau, "rating": round(rating, 1)})
            log(f"probe {name}: {rating:.0f} (target {target:.0f})")
            best = found.get(target)
            if best is None or abs(rating - target) < abs(known[best[0]] - target):
                found[target] = (tau, name)
            if abs(rating - target) <= PROBE_TOLERANCE:
                break
            tau = next_tau(known, target)
            if tau in known:  # already measured (or one of Task 41's levels): nothing new to try
                break

    # shared-scale 95 % ranges: a bootstrap of the joint fit over every game of the match, each
    # probe's range moved to its fixed-neighbour rating (the old levels keep Task 41's ranges)
    games = lad.games()
    luck = top_luck(lad, games)
    pairs = C.pair_diffs(games, luck, C.LUCK_WEIGHT)
    joint = C.fit_ratings(pairs, "random", C.SESSION_DEALS, C.RANDOM_RATING)
    ci = C.bootstrap(
        games,
        luck,
        "random",
        C.SESSION_DEALS,
        C.LUCK_WEIGHT,
        resamples=100,
        zero_value=C.RANDOM_RATING,
    )
    levels: dict[str, dict[str, Any]] = {}
    for r, v in top["rungs"].items():
        levels[r] = {
            "spec": v["spec"],
            "rating": v["rating"],
            "range95": v["range95"],
            "joint_fit": round(joint[r], 1),
            "source": "Task 41",
        }
    for target, (_, name) in found.items():
        rating = fit_fixed(pairs, name, fixed)
        shift = rating - joint[name]
        levels[name] = {
            "spec": lad.rungs[name],
            "rating": round(rating, 1),
            "range95": [round(x + shift, 1) for x in ci[name]],
            "joint_fit": round(joint[name], 1),
            "source": "Task 73",
            "target": target,
        }
    order = sorted(levels, key=lambda r: levels[r]["rating"])
    res = {
        "net": TOP_NET,
        "session_deals": C.SESSION_DEALS,
        "random_rating": C.RANDOM_RATING,
        "luck_weight": C.LUCK_WEIGHT,
        "tolerance": PROBE_TOLERANCE,
        "tries": tries,
        "levels": {r: levels[r] for r in order},
        "pairings": lad.pairings(),
    }
    write_json(lad.out / "probes.json", res)
    log("probes: " + json.dumps({r: levels[r]["rating"] for r in order}))
    return res


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("stage", choices=["span", "rungs", "fit", "report", "all", "top", "probes"])
    ap.add_argument(
        "--quick",
        action="store_true",
        help="1/25 of the deals, cheap searches, runs/p6_ladder_quick",
    )
    ap.add_argument("--threads", type=int, default=int(os.environ.get("HKQ_THREADS", "8")))
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    os.chdir(ROOT)
    default = "p6_ladder_top" if args.stage in ("top", "probes") else "p6_ladder"
    out = (
        Path(args.out) if args.out else ROOT / "runs" / (default + ("_quick" if args.quick else ""))
    )
    lad = Ladder(out, args.quick, args.threads)
    stages = ["span", "rungs", "fit", "report"] if args.stage == "all" else [args.stage]
    for st in stages:
        log(f"== stage {st} ({'quick' if args.quick else 'full'}) -> {out}")
        {
            "span": stage_span,
            "rungs": stage_rungs,
            "fit": stage_fit,
            "report": stage_report,
            "top": stage_top,
            "probes": stage_probes,
        }[st](lad)


if __name__ == "__main__":
    main()
