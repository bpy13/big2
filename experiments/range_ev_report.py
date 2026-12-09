"""Range-EV check of the app hint: the tables of the study result 2026-12-10-hint-ev-range-check.md.

Reads the rows written by `range-ev` (crates/evcheck): the positions, the hint's stated EV
(`stated`), the benchmark (`bench`), and the benchmark's check runs, and prints the tables
as Markdown.

    python experiments/range_ev_report.py runs/range_ev runs/range_ev/tables.md

Terms (the doc explains each with an example):

* stated EV: the `score` the app shows for a move (`Api::hint`), or `solver::judge`'s value
  of a move the hint does not list (same search).
* benchmark EV: the move's mean final score over the layouts drawn from the history
  posterior, every seat playing the network's top move afterwards.
* diff: a move's EV minus the EV of the hint's first move, in the same column.
* share: 1 - sum((bench diff - stated diff)^2) / sum(bench diff^2): the part of the real
  differences between moves that the stated numbers reproduce (1 = all, 0 = none, below 0 =
  worse than showing the same number for every move).
"""

from __future__ import annotations

import json
import math
import sys
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

NL = chr(10)
BANDS = ["45-52", "37-44", "29-36", "21-28", "13-20", "2-12"]
EVALUATED_VISITS = 30  # the app's own line for "evaluated" (crates/app-api/src/solver.rs)


def load(path: Path) -> dict[str, dict]:
    """Rows of a JSON-lines file by `id` (the last row of an id wins); {} when missing."""
    if not path.exists():
        return {}
    rows = (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line)
    return {r["id"]: r for r in rows}


def batch_se(batches: Sequence[float]) -> float:
    """Standard error of a mean from the means of equal batches of consecutive draws."""
    n = len(batches)
    if n < 2:
        return 0.0
    return float(np.std(np.asarray(batches, dtype=float), ddof=1) / math.sqrt(n))


@dataclass
class Move:
    """One valued move of one position."""

    name: str
    bench: float  # benchmark EV
    bench_se: float
    diff: float  # benchmark EV minus the reference move's
    diff_se: float
    bench_win: float
    stated: float | None = None  # the app's number (None: not valued)
    visits: int = 0
    stated_win: float | None = None
    listed: int | None = None  # place in the hint's list (0 = first)
    real: float = 0.0  # one play-out on the real deal
    real_win: float = 0.0
    open_hand: float | None = None
    bao: float = 0.0
    net_value: float | None = None  # the network's value head for the move, no search
    next_view: float | None = None  # the same read from the next player's side (a search leaf)


@dataclass
class Pos:
    """One position with its moves; `top` is the hint's first move."""

    id: str
    band: int
    lead: bool
    exact: bool
    one_card: bool
    mode: str
    moves: list[Move] = field(default_factory=list)
    top: Move | None = None


def build(positions: dict, stated: dict, bench: dict) -> list[Pos]:
    """Joins the three files into one record per position present in all of them."""
    out = []
    for pid, b in sorted(bench.items()):
        if pid not in stated or pid not in positions:
            continue
        p, s = positions[pid], stated[pid]
        judge = {m["move"]: m for m in s["judge"]}
        hint = [m["move"] for m in s["hint"]]
        hint_rows = {m["move"]: m for m in s["hint"]}
        by_name = {m["move"]: m for m in b["moves"]}
        ref = np.asarray(by_name[hint[0]]["batch_score"], dtype=float)
        pos = Pos(
            id=pid,
            band=p["band"],
            lead=p["lead"],
            exact=bool(s["exact"]),
            one_card=1 in p["sizes"],
            mode=b["mode"],
        )
        for name, m in by_name.items():
            j = judge.get(name)
            mv = Move(
                name=name,
                bench=m["mean"],
                bench_se=batch_se(m["batch_score"]),
                diff=m["mean"] - by_name[hint[0]]["mean"],
                diff_se=batch_se(np.asarray(m["batch_score"], dtype=float) - ref),
                bench_win=m["win"],
                real=m["real"],
                real_win=float(m["real_win"]),
                open_hand=m.get("open_hand"),
                bao=m.get("bao", 0.0),
                net_value=m.get("net_value"),
                next_view=m.get("next_view"),
            )
            if name in hint_rows:  # exactly what the app shows
                h = hint_rows[name]
                mv.stated, mv.visits = float(h["score"]), int(h["visits"])
                mv.stated_win, mv.listed = float(h["win_rate"]), hint.index(name)
            elif j is not None and j["visits"] > 0:
                mv.stated, mv.visits = float(j["score"]), int(j["visits"])
                mv.stated_win = float(j["win_rate"])
            pos.moves.append(mv)
            if name == hint[0]:
                pos.top = mv
        out.append(pos)
    return out


def rms_net(errors: Iterable[float], ses: Iterable[float]) -> tuple[float, float]:
    """RMS of `errors`, and the same net of the benchmark's own error (mean se² taken off)."""
    e = np.asarray(list(errors), dtype=float)
    s = np.asarray(list(ses), dtype=float)
    if len(e) == 0:
        return (math.nan, math.nan)
    raw = float(np.mean(e**2))
    return (math.sqrt(raw), math.sqrt(max(0.0, raw - float(np.mean(s**2)))))


def share(num: Sequence[float], den: Sequence[float]) -> float:
    """1 - sum(num) / sum(den) (nan when no real difference to explain)."""
    d = float(np.sum(den))
    return math.nan if d <= 0 else 1.0 - float(np.sum(num)) / d


def bootstrap_share(
    num: Sequence[float], den: Sequence[float], draws: int = 2000, seed: int = 1
) -> tuple[float, float]:
    """95 % interval of `share` when the positions are drawn again with replacement."""
    n, d = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    if len(n) < 2 or d.sum() <= 0:
        return (math.nan, math.nan)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(n), size=(draws, len(n)))
    dn, dd = n[idx].sum(axis=1), d[idx].sum(axis=1)
    vals = 1.0 - dn[dd > 0] / dd[dd > 0]
    return (float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


Value = Callable[[Pos, Move], float | None]


def app_value(min_visits: int = 0) -> Value:
    """The app's number for a move: as shown (0: every listed move, and every other move the
    search visited), or only moves with at least `min_visits` visits (the first move always)."""

    def f(_p: Pos, m: Move) -> float | None:
        if m.stated is None or (m.listed != 0 and m.visits < min_visits):
            return None
        return m.stated

    return f


def real_value(_p: Pos, m: Move) -> float | None:
    """The baseline: one play-out on the real deal."""
    return m.real


def net_value(_p: Pos, m: Move) -> float | None:
    """A second baseline: the network's own value of the move (its value head, no search)."""
    return m.net_value


def next_view(_p: Pos, m: Move) -> float | None:
    """The network's value of the move read as a search leaf: from the next player's side,
    averaged over the benchmark's layouts."""
    return m.next_view


def share_terms(
    ps: Sequence[Pos], value: Value, listed_only: bool = False
) -> tuple[list[float], list[float], list[float], int]:
    """Per position: sum of (bench diff - stated diff)², of bench diff², of the benchmark's
    own diff variance, over the valued moves other than the hint's first; and the move count."""
    num, den, noise, count = [], [], [], 0
    for p in ps:
        assert p.top is not None
        t = value(p, p.top)
        a = b = c = 0.0
        if t is not None:
            for m in p.moves:
                v = value(p, m)
                if m is p.top or v is None:
                    continue
                if listed_only and m.listed is None:
                    continue
                a += (m.diff - (v - t)) ** 2
                b += m.diff**2
                c += m.diff_se**2
                count += 1
        num.append(a)
        den.append(b)
        noise.append(c)
    return num, den, noise, count


@dataclass
class Scores:
    """The scores of one set of positions for one source of stated values."""

    n: int
    rms_top: tuple[float, float]
    bias_top: tuple[float, float]  # mean, 95 % half-width
    rms_all: tuple[float, float]
    share_all: float
    share_all_ci: tuple[float, float]
    share_all_net: float
    moves_all: int
    share_listed: float
    share_listed_ci: tuple[float, float]
    moves_listed: int
    agree: float
    loss_when_not: float
    loss_mean: float
    clear_miss: float


def pick(p: Pos, value: Value) -> Move:
    """The move the source recommends: the hint's first for the app, else the highest value."""
    if value is real_value:
        return max(p.moves, key=lambda m: m.real)
    if value is net_value:
        return max(p.moves, key=lambda m: m.net_value if m.net_value is not None else -1e9)
    if value is next_view:
        return max(p.moves, key=lambda m: m.next_view if m.next_view is not None else -1e9)
    assert p.top is not None
    return p.top


def scores(ps: Sequence[Pos], value: Value) -> Scores:
    """All the scores of point 6 for `ps`."""
    tops = [(p, p.top) for p in ps if p.top is not None and value(p, p.top) is not None]
    err = [value(p, t) - t.bench for p, t in tops]  # type: ignore[operator]
    alls = [
        (value(p, m) - m.bench, m.bench_se)  # type: ignore[operator]
        for p in ps
        for m in p.moves
        if value(p, m) is not None
    ]
    num, den, noise, k = share_terms(ps, value)
    lnum, lden, _, lk = share_terms(ps, value, listed_only=True)
    losses, clear = [], 0
    for p in ps:
        best = max(p.moves, key=lambda m: m.bench)
        chosen = pick(p, value)
        loss = best.bench - chosen.bench
        losses.append(loss)
        # The best move's lead over the chosen one, against its own paired error.
        if chosen is not best:
            se = best.diff_se if chosen is p.top else math.hypot(best.diff_se, chosen.diff_se)
            clear += loss > 2 * se
    miss = [x for x in losses if x > 0]
    half = 1.96 * float(np.std(err, ddof=1)) / math.sqrt(len(err)) if len(err) > 1 else math.nan
    return Scores(
        n=len(ps),
        rms_top=rms_net(err, [t.bench_se for _, t in tops]),
        bias_top=(float(np.mean(err)) if err else math.nan, half),
        rms_all=rms_net([a for a, _ in alls], [s for _, s in alls]),
        share_all=share(num, den),
        share_all_ci=bootstrap_share(num, den),
        share_all_net=share(np.subtract(num, noise), np.subtract(den, noise)),
        moves_all=k,
        share_listed=share(lnum, lden),
        share_listed_ci=bootstrap_share(lnum, lden),
        moves_listed=lk,
        agree=1 - len(miss) / len(ps) if ps else math.nan,
        loss_when_not=float(np.mean(miss)) if miss else 0.0,
        loss_mean=float(np.mean(losses)) if losses else math.nan,
        clear_miss=clear / len(ps) if ps else math.nan,
    )


def f2(x: float) -> str:
    """Two decimals, a dash for nan."""
    return "–" if x is None or math.isnan(x) else f"{x:.2f}"


def pct(x: float) -> str:
    """A share as a whole percentage."""
    return "–" if math.isnan(x) else f"{100 * x:.0f} %"


def groups(ps: Sequence[Pos]) -> list[tuple[str, list[Pos]]]:
    """The position sets of the tables."""
    g: list[tuple[str, list[Pos]]] = [("All", list(ps))]
    g += [(f"{BANDS[b]} cards", [p for p in ps if p.band == b]) for b in range(len(BANDS))]
    g += [
        ("Leading", [p for p in ps if p.lead]),
        ("Following", [p for p in ps if not p.lead]),
        ("A seat holds one card (包 near)", [p for p in ps if p.one_card]),
        ("No seat holds one card", [p for p in ps if not p.one_card]),
        ("Hint from the exact endgame", [p for p in ps if p.exact]),
        ("Hint from the search", [p for p in ps if not p.exact]),
    ]
    return [(name, rows) for name, rows in g if rows]


def score_table(
    ps: Sequence[Pos], value: Value, sets: list[tuple[str, list[Pos]]] | None = None
) -> str:
    """The main table: one line per position set (`sets`, else the usual groups of `ps`)."""
    lines = [
        "| Positions | n | EV error of the first move (RMS, net) | Bias of the first move "
        "| EV error, every valued move (RMS, net) | Share, every valued move [95 %] (moves) "
        "| Share, listed moves [95 %] (moves) | First move is the benchmark's best "
        "| Lost when not | Lost on average | Clearly not the best |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, rows in sets if sets is not None else groups(ps):
        s = scores(rows, value)
        lines.append(
            f"| {name} | {s.n} | {f2(s.rms_top[1])} | {s.bias_top[0]:+.2f} ± {f2(s.bias_top[1])} "
            f"| {f2(s.rms_all[1])} "
            f"| {f2(s.share_all)} [{f2(s.share_all_ci[0])}, {f2(s.share_all_ci[1])}] "
            f"({s.moves_all}) "
            f"| {f2(s.share_listed)} [{f2(s.share_listed_ci[0])}, {f2(s.share_listed_ci[1])}] "
            f"({s.moves_listed}) "
            f"| {pct(s.agree)} | {f2(s.loss_when_not)} | {f2(s.loss_mean)} | {pct(s.clear_miss)} |"
        )
    return "\n".join(lines)


def win_table(ps: Sequence[Pos]) -> str:
    """The hint's win_rate against the benchmark's share of layouts the mover wins."""
    lines = [
        "| Positions | n | First move: RMS error | First move: bias | Listed moves: RMS error |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, rows in groups(ps):
        top = [p.top.stated_win - p.top.bench_win for p in rows if p.top and p.top.visits > 0]  # type: ignore[operator]
        listed = [
            m.stated_win - m.bench_win  # type: ignore[operator]
            for p in rows
            for m in p.moves
            if m.listed is not None and m.visits > 0
        ]
        lines.append(
            f"| {name} | {len(rows)} | {100 * rms_net(top, [0.0])[0]:.1f} pts "
            f"| {100 * float(np.mean(top)):+.1f} pts | {100 * rms_net(listed, [0.0])[0]:.1f} pts |"
        )
    return "\n".join(lines)


def rerun_table(a: dict, b: dict, positions: dict, stated: dict, title: str) -> str:
    """Two benchmark runs of the same positions: per-move RMS difference by stage."""
    lines = [
        f"**{title}**",
        "",
        "| Stage | Positions | Moves | RMS difference of a move's EV | Expected from the batch "
        "means | RMS difference of a move's diff | Expected | Mean difference (first move) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    ids = sorted(set(a) & set(b) & set(positions) & set(stated))
    for label, band in [("All", None)] + [(BANDS[i] + " cards", i) for i in range(len(BANDS))]:
        sel = [i for i in ids if band is None or positions[i]["band"] == band]
        dv, ev, dd, ed, bias = [], [], [], [], []
        for i in sel:
            top = stated[i]["hint"][0]["move"]
            ma = {m["move"]: m for m in a[i]["moves"]}
            mb = {m["move"]: m for m in b[i]["moves"]}
            ra = np.asarray(ma[top]["batch_score"], dtype=float)
            rb = np.asarray(mb[top]["batch_score"], dtype=float)
            bias.append(ma[top]["mean"] - mb[top]["mean"])
            for name in ma.keys() & mb.keys():
                x, y = ma[name], mb[name]
                dv.append(x["mean"] - y["mean"])
                ev.append(batch_se(x["batch_score"]) ** 2 + batch_se(y["batch_score"]) ** 2)
                if name != top:
                    dd.append((x["mean"] - ma[top]["mean"]) - (y["mean"] - mb[top]["mean"]))
                    ed.append(
                        batch_se(np.asarray(x["batch_score"]) - ra) ** 2
                        + batch_se(np.asarray(y["batch_score"]) - rb) ** 2
                    )
        if not sel:
            continue
        half = 1.96 * float(np.std(bias, ddof=1)) / math.sqrt(len(bias)) if len(bias) > 1 else 0.0
        lines.append(
            f"| {label} | {len(sel)} | {len(dv)} | {f2(rms_net(dv, [0])[0])} "
            f"| {f2(math.sqrt(float(np.mean(ev))))} | {f2(rms_net(dd, [0])[0]) if dd else '–'} "
            f"| {f2(math.sqrt(float(np.mean(ed)))) if ed else '–'} "
            f"| {float(np.mean(bias)):+.2f} ± {half:.2f} |"
        )
    return "\n".join(lines)


def repeat_table(a: dict, b: dict, positions: dict, min_visits: int = EVALUATED_VISITS) -> str:
    """The hint asked twice with another search seed: how far its own numbers repeat."""
    lines = [
        "| Stage | Positions | Same first move | RMS difference of the first move's score "
        f"| Moves with at least {min_visits} visits both times | RMS difference of their diff "
        "| Share of the first run's diffs the second reproduces |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    ids = sorted(set(a) & set(b) & set(positions))
    for label, band in [("All", None)] + [(BANDS[i] + " cards", i) for i in range(len(BANDS))]:
        sel = [i for i in ids if band is None or positions[i]["band"] == band]
        if not sel:
            continue
        same, top, dd, den = 0, [], [], []
        for i in sel:
            ja = {m["move"]: m for m in a[i]["judge"]}
            jb = {m["move"]: m for m in b[i]["judge"]}
            first = a[i]["hint"][0]["move"]
            same += first == b[i]["hint"][0]["move"]
            if jb[first]["visits"] > 0:
                top.append(ja[first]["score"] - jb[first]["score"])
            for name, x in ja.items():
                y = jb[name]
                if name == first or min(x["visits"], y["visits"]) < min_visits:
                    continue
                if jb[first]["visits"] < min_visits:
                    continue
                d1 = x["score"] - ja[first]["score"]
                d2 = y["score"] - jb[first]["score"]
                dd.append(d1 - d2)
                den.append(d1)
        lines.append(
            f"| {label} | {len(sel)} | {pct(same / len(sel))} | {f2(rms_net(top, [0])[0])} "
            f"| {len(dd)} | {f2(rms_net(dd, [0])[0])} "
            f"| {f2(share(np.square(dd), np.square(den))) if dd else '–'} |"
        )
    return NL.join(lines)


def sampler_table(bench: dict, positions: dict) -> str:
    """How the layouts were drawn, by stage."""
    lines = [
        "| Stage | Positions | Listed (exact draws) | Median layouts listed | Median effective "
        "layouts of a listing | Walked | Median share of steps accepted | Median distinct "
        "layouts of 1,024 (walk) | Lowest | Median se of a move's EV | Median se of a diff |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, band in [("All", None)] + [(BANDS[i] + " cards", i) for i in range(len(BANDS))]:
        rows = [r for i, r in bench.items() if band is None or positions[i]["band"] == band]
        if not rows:
            continue
        listed = [r for r in rows if r["mode"] == "listed"]
        walked = [r for r in rows if r["mode"] != "listed"]
        se, sd = [], []
        for r in rows:
            first = np.asarray(r["moves"][0]["batch_score"], dtype=float)
            for k, m in enumerate(r["moves"]):
                se.append(batch_se(m["batch_score"]))
                if k:
                    sd.append(batch_se(np.asarray(m["batch_score"], dtype=float) - first))
        med = lambda xs: float(np.median(xs)) if len(xs) else math.nan  # noqa: E731
        lines.append(
            f"| {label} | {len(rows)} | {len(listed)} "
            f"| {med([r['listed'] for r in listed]):,.0f} "
            f"| {med([r['listed_ess'] for r in listed]):,.0f} | {len(walked)} "
            f"| {pct(med([r['accepted'] / max(1, r['proposals']) for r in walked]))} "
            f"| {med([r['distinct'] for r in walked]):,.0f} "
            f"| {min([r['distinct'] for r in walked], default=math.nan):,.0f} "
            f"| {f2(med(se))} | {f2(med(sd))} |"
        )
    return "\n".join(lines).replace("nan", "–")


def convention_table(ps: Sequence[Pos]) -> str:
    """Late positions: the benchmark against the open-hand exact value over the same posterior."""
    rows = [p for p in ps if p.top is not None and p.top.open_hand is not None]
    lines = [
        "| Positions | n | Open-hand exact minus benchmark, first move (mean) | RMS "
        "| RMS of the two diffs' difference (moves) | Share of the benchmark's diffs the "
        "open-hand diffs reproduce | Hint against open-hand exact: RMS, first move "
        "| Hint against open-hand: share, every valued move |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name, sel in [
        ("All solved", rows),
        ("Hint from the exact endgame", [p for p in rows if p.exact]),
        ("Hint from the search", [p for p in rows if not p.exact]),
    ]:
        if not sel:
            continue
        gap = [p.top.open_hand - p.top.bench for p in sel]  # type: ignore[union-attr,operator]
        dd, num, den, hnum, hden, herr = [], [], [], [], [], []
        for p in sel:
            t = p.top
            assert t is not None and t.open_hand is not None
            if t.stated is not None:
                herr.append(t.stated - t.open_hand)
            for m in p.moves:
                if m is t or m.open_hand is None:
                    continue
                od = m.open_hand - t.open_hand
                dd.append(od - m.diff)
                num.append((m.diff - od) ** 2)
                den.append(m.diff**2)
                if m.stated is not None and t.stated is not None:
                    hnum.append((od - (m.stated - t.stated)) ** 2)
                    hden.append(od**2)
        lines.append(
            f"| {name} | {len(sel)} | {float(np.mean(gap)):+.2f} | {f2(rms_net(gap, [0])[0])} "
            f"| {f2(rms_net(dd, [0])[0])} ({len(dd)}) | {f2(share(num, den))} "
            f"| {f2(rms_net(herr, [0])[0])} | {f2(share(hnum, hden))} |"
        )
    return "\n".join(lines)


def facts(ps: Sequence[Pos], positions: dict, stated: dict, bench: dict) -> str:
    """Counts the doc quotes."""
    ids = [p.id for p in ps]
    zero = sum(1 for p in ps for m in p.moves if m.listed is not None and m.visits == 0)
    thin = sum(
        1 for p in ps for m in p.moves if m.listed is not None and 0 < m.visits < EVALUATED_VISITS
    )
    listed = sum(1 for p in ps for m in p.moves if m.listed is not None)
    order = sum(
        1
        for p in ps
        if any(
            m.listed and m.visits > 0 and m.stated > p.top.stated  # type: ignore[operator,union-attr]
            for m in p.moves
        )
    )
    capped = sum(1 for i in ids if bench[i]["legal"] > len(bench[i]["moves"]))
    secs = [bench[i]["s_sample"] + bench[i]["s_play"] + bench[i]["s_open"] for i in ids]
    bao = sum(1 for p in ps if p.top is not None and p.top.bao >= 0.1)

    def lost(choose: Callable[[Pos], Move]) -> str:
        loss = [max(m.bench for m in p.moves) - choose(p).bench for p in ps]
        return f"{float(np.mean(loss)):.2f} (best in {pct(float(np.mean([x == 0 for x in loss])))})"

    by_name = {p.id: {m.name: m for m in p.moves} for p in ps}
    shown = [m for p in ps for m in p.moves if m.listed is not None and m.visits > 0]
    gaps = np.asarray([abs(m.stated - m.bench) for m in shown])  # type: ignore[operator]
    return "\n".join(
        [
            f"- positions scored: {len(ps)}; hint equal to `judge` on "
            f"{sum(bool(stated[i]['judge_matches_hint']) for i in ids)}; belief network loaded "
            f"on {sum(bool(stated[i]['belief_loaded']) for i in ids)}; hint from the exact "
            f"endgame on {sum(p.exact for p in ps)}",
            f"- listed moves: {listed}; with no visit (shown as score 0.00): {zero}; with 1 to "
            f"{EVALUATED_VISITS - 1} visits: {thin}",
            f"- positions where a listed move shows a higher score than the first: {order}",
            f"- positions with more legal moves than valued (menu capped): {capped}",
            f"- positions with a one-card seat: {sum(p.one_card for p in ps)}; where 包 ends at "
            f"least 10 % of the first move's play-outs: {bao}",
            "- benchmark points lost on average by: the hint's first move "
            f"{lost(lambda p: p.top)}; the network's top move "  # type: ignore[arg-type,return-value]
            f"{lost(lambda p: by_name[p.id][bench[p.id]['net_top']])}; the listed move with the "
            "highest shown score "
            f"{lost(lambda p: max((m for m in p.moves if m.listed is not None and m.visits > 0), key=lambda m: m.stated))}",  # type: ignore[arg-type,return-value]  # noqa: E501
            f"- shown scores of visited listed moves ({len(shown)}): within 2 points of the "
            f"benchmark {pct(float(np.mean(gaps <= 2)))}, within 5 "
            f"{pct(float(np.mean(gaps <= 5)))}, "
            f"off by more than 10 {pct(float(np.mean(gaps > 10)))}; median gap "
            f"{float(np.median(gaps)):.2f}",
            f"- benchmark seconds (one thread each, summed): {sum(secs):,.0f} "
            f"({sum(secs) / 3600:.1f} h); hint seconds: "
            f"{sum(stated[i]['hint_s'] for i in ids):,.0f}",
        ]
    )


def main(folder: Path) -> None:
    """Prints every table for the run in `folder`."""
    positions = load(folder / "positions.jsonl")
    stated = load(folder / "stated.jsonl")
    bench = load(folder / "bench-main.jsonl")
    ps = build(positions, stated, bench)
    print("## Facts\n")
    print(facts(ps, positions, stated, bench))
    print("\n## The hint as shown (every move the search visited)\n")
    print(score_table(ps, app_value()))
    print(f"\n## The hint, moves with at least {EVALUATED_VISITS} visits only\n")
    print(score_table(ps, app_value(EVALUATED_VISITS)))
    print("\n## Baseline: one play-out on the real deal\n")
    print(score_table(ps, real_value))
    print("\n## Second baseline: the network's value head, no search\n")
    print(score_table(ps, net_value))
    again = load(folder / "stated-seed2.jsonl")
    if again:
        print("\n## The hint asked twice (another search seed)\n")
        print(repeat_table(stated, again, positions))
    print("\n## Win rate\n")
    print(win_table(ps))
    print("\n## The sampler\n")
    print(sampler_table({p.id: bench[p.id] for p in ps}, positions))
    print("\n## The benchmark's own error\n")
    for name, title in [
        ("bench-rerun.jsonl", "A second run, another seed (same method)"),
        ("bench-random.jsonl", "Walk from a random layout (after a burn-in) against the main run"),
        ("bench-walk.jsonl", "Walk from the real deal against the exact listing"),
    ]:
        other = load(folder / name)
        if other:
            print(rerun_table(bench, other, positions, stated, title))
            print()
    sampled = load(folder / "bench-t1.jsonl")
    if sampled:
        print("## Convention: play-outs sampled at temperature 1 instead of the top move" + NL)
        title = "Sampled play-outs against the main run (the same layouts)"
        print(rerun_table(bench, sampled, positions, stated, title))
        print()
        both = [
            (
                "Benchmark as designed (top move), these positions",
                [p for p in ps if p.id in sampled],
            ),
            ("Benchmark with sampled play-outs", build(positions, stated, sampled)),
        ]
        print(score_table(ps, app_value(), both))
        print()
        print(
            "## Diagnosis: the value head read from the mover's side and from the next player's"
            + NL
        )
        sub = build(positions, stated, sampled)
        ids = {p.id for p in sub}
        main_sub = build(positions, stated, {i: r for i, r in bench.items() if i in ids})
        top = {p.id: {m.name: m.next_view for m in p.moves} for p in sub}
        for p in main_sub:  # the leaf-side values were computed in the sampled run (same layouts)
            for m in p.moves:
                m.next_view = top[p.id].get(m.name)
        print(
            "Against the benchmark as designed, these positions. "
            "One line per source of the stated value." + NL
        )
        lines = score_table(main_sub, app_value(), [("The hint", main_sub)]).splitlines()
        lines += score_table(
            main_sub, net_value, [("Value head, mover's side", main_sub)]
        ).splitlines()[2:]
        lines += score_table(
            main_sub, next_view, [("Value head, next player's side", main_sub)]
        ).splitlines()[2:]
        print(NL.join(lines))
        print()
        print(
            "How close the hint's numbers are to each reading of the value head (share of the "
            "reading's diffs the hint's diffs reproduce; RMS gap of the first move):" + NL
        )
        for label, get in [("mover's side", "net_value"), ("next player's side", "next_view")]:
            num, den, gap = [], [], []
            for p in main_sub:
                t = p.top
                if t is None or t.stated is None or getattr(t, get) is None:
                    continue
                gap.append(t.stated - getattr(t, get))
                for m in p.moves:
                    if m is t or m.stated is None or getattr(m, get) is None:
                        continue
                    d = getattr(m, get) - getattr(t, get)
                    num.append((d - (m.stated - t.stated)) ** 2)
                    den.append(d**2)
            print(f"- {label}: share {f2(share(num, den))}, RMS gap {f2(rms_net(gap, [0])[0])}")
        print()
    print("## Convention: the open-hand exact value on late positions\n")
    print(convention_table(ps))


if __name__ == "__main__":
    if len(sys.argv) > 2:  # write the file here: a shell pipe may not keep UTF-8
        sys.stdout = open(sys.argv[2], "w", encoding="utf-8")  # noqa: SIM115
    else:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "runs/range_ev"))
