"""Plan Task 79's tables: the review in the background on a phone.

Three inputs, three tables (docs/study-results/2026-12-13-review-ev.md, "Workers' note:
Task 79"):

* ``share <scorer .txt>``: the share of each scored method (club-level human, the bot's
  three first choices and the human's move) on both sets, each set, and each band of
  cards left, read from the study scorer's full tables.
* ``calls <name>=<fix.jsonl>,<fresh.jsonl> ...``: network calls a decision from
  ``reviewev --pieces/--carry`` rows. Every benchmark move was played out there; the
  play-outs are scaled to the queue's candidates (at most four). A deal is 10.5
  decisions at the mean, as the study counted.
* ``time <timing .json> ...``: ``experiments/review_queue_timing.mjs`` runs. Per thread:
  milliseconds a weighing call and a play-out call (least squares over the jobs) and the
  expert move's. Phone time two ways, both estimates: ``count``, every call 1 ms (the
  expert move measured on the owner's phone, 8 Dec); ``scaled``, the job's measured
  milliseconds times 1 ms over the expert move's milliseconds in the same run. A
  decision: its jobs scheduled on the threads, oldest first. A deal: every human
  decision joins the queue when its move is played, the deal lasting 74 s with the
  turns evenly spread; ``ready`` is when the last review finishes, from the deal's start.

Run with any Python 3 with numpy: ``python -I experiments/review_queue_report.py share ...``.
"""

import json
import re
import sys

import numpy as np

BANDS = ["45-52", "37-44", "29-36", "21-28", "13-20", "2-12"]
PHONE_MS = 1.0  # the expert move on the owner's phone (hk-games docs/bot-speed.md, 8 Dec)
DEAL_S = 74.0  # the shortest deal of the app's stored deals (74 to 85 s)
DECISIONS_A_DEAL = 10.5


def share(path):
    row = re.compile(
        r"^  (\S+)\s+club\s+3\s+(all|cards left \S+|set \S+)\s+(\d+)\s+([+-]\d+\.\d+) \[([+-]\d+\.\d+),([+-]\d+\.\d+)\]"
    )
    out = {}
    for line in open(path, encoding="utf-8"):
        m = row.match(line)
        if m:
            name, stage = m.group(1), m.group(2).replace("cards left ", "").replace("set ", "")
            out.setdefault(name, {})[stage] = (float(m.group(4)), float(m.group(5)), float(m.group(6)))
    cols = ["all", "tuning", "fresh"] + BANDS
    print("| method | " + " | ".join(cols) + " |")
    print("|---" * (len(cols) + 1) + "|")
    for name, s in out.items():
        if name.startswith(("net", "judge", "play-outs", "policy")):
            continue
        cells = []
        for c in cols:
            if c not in s:
                cells.append("")
            elif c in ("all", "tuning", "fresh"):
                v, lo, hi = s[c]
                cells.append(f"{v:.2f} [{lo:.2f}, {hi:.2f}]")
            else:
                cells.append(f"{s[c][0]:.2f}")
        print(f"| {name} | " + " | ".join(cells) + " |")


def calls(args):
    print("| setting | decisions | weighing, median | play-outs, median | a decision, median (9 in 10) | a deal (10.5 decisions at the mean) | chains carried |")
    print("|---|---|---|---|---|---|---|")
    for a in args:
        name, files = a.split("=", 1)
        rows = [json.loads(l) for f in files.split(",") for l in open(f, encoding="utf-8") if l.strip()]
        rows = [r for r in rows if r["source"] != "forced"]
        w = np.array([r["calls"]["weigh"] for r in rows], float)
        n = np.array([len(r["moves"]) for r in rows], float)
        p = np.array([r["calls"]["play"] for r in rows], float) * np.minimum(4, n) / n
        t = w + p
        walked = [r for r in rows if r["source"] == "walk"]
        carried = np.mean([r.get("carried", 0) for r in walked]) if walked else 0
        print(
            f"| {name} | {len(rows)} | {np.median(w):,.0f} | {np.median(p):,.0f} | "
            f"{np.median(t):,.0f} ({np.percentile(t, 90):,.0f}) | {DECISIONS_A_DEAL * t.mean():,.0f} | {carried:.1f} a walked decision |"
        )


def job_ms(job, how, scale):
    """A job's phone milliseconds (an estimate either way)."""
    if how == "count":
        return (job["calls"]["weigh"] + job["calls"]["play"]) * PHONE_MS
    return job["ms"] * scale


def schedule(jobs, threads, ready_at, after):
    """List scheduling, oldest decision first: `ready_at(job)` is when the job may start
    at the earliest, `after(job)` the jobs it waits for. Returns each job's end."""
    end = {}
    free = [0.0] * threads
    todo = sorted(jobs, key=lambda j: (j["item"], j["kind"] != "list", j["piece"]))
    while todo:
        t = min(free)
        k = free.index(t)
        best = None
        for j in todo:
            deps = after(j)
            if any(id(d) not in end for d in deps):
                continue
            start = max([t, ready_at(j)] + [end[id(d)] for d in deps])
            if best is None or start < best[0] - 1e-9:
                best = (start, j)
                if start <= t:
                    break
        start, j = best
        end[id(j)] = start + j["dur"]
        free[k] = end[id(j)]
        todo.remove(j)
    return end


def deps_of(jobs, carry):
    """The jobs each job waits for: a slice its listing, a carried chain the same chain
    of the latest earlier walked decision."""
    by = {}
    for j in jobs:
        by.setdefault(j["item"], []).append(j)
    walk_items = sorted(i for i, js in by.items() if any(x["kind"] == "chain" for x in js))
    dep = {}
    for j in jobs:
        d = []
        if j["kind"] == "slice":
            d = [x for x in by[j["item"]] if x["kind"] == "list"]
        elif j["kind"] == "chain" and carry:
            earlier = [i for i in walk_items if i < j["item"]]
            if earlier:
                d = [x for x in by[earlier[-1]] if x["kind"] == "chain" and x["piece"] == j["piece"]]
        dep[id(j)] = d
    return lambda j: dep[id(j)]


def pct(xs):
    return f"{np.median(xs):.1f} ({np.percentile(xs, 90):.1f})"


def time(paths):
    print("| setting | build | threads | ms a weighing call | ms a play-out call | ms an expert move, alone / all threads | a decision, count | a decision, scaled | a deal: work / threads, count | a deal: ready after its start, count | ready, scaled | decisions left when the deal ends, scaled | PC wall: a deal |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for path in paths:
        dec = json.load(open(path, encoding="utf-8"))
        deals = json.load(open(path.replace("-decisions.json", "-deals.json"), encoding="utf-8"))
        T = dec["threads"]
        carry = dec["options"].get("carry", True)
        base = np.mean(dec["baseline"]["together_ms"])
        scale = PHONE_MS / base
        jobs = [j for r in dec["rows"] for j in r["jobs"]] + [j for r in deals["rows"] for j in r["jobs"]]
        X = np.array([[j["calls"]["weigh"], j["calls"]["play"]] for j in jobs], float)
        y = np.array([j["ms"] for j in jobs], float)
        (aw, ap), *_ = np.linalg.lstsq(X, y, rcond=None)
        one = {"count": [], "scaled": []}
        for r in dec["rows"]:
            for how in one:
                js = [dict(j, dur=job_ms(j, how, scale), item=0) for j in r["jobs"]]
                if js:
                    end = schedule(js, T, lambda j: 0.0, deps_of(js, False))
                    one[how].append(max(end.values()) / 1e3)
        work, ready, left, ready_s, wall = [], [], [], [], []
        for r in deals["rows"]:
            arrive = {d["item"]: DEAL_S * 1e3 * (d["turn"] + 1) / r["turns"] for d in r["decisions"]}
            for how in ("count", "scaled"):
                js = [dict(j, dur=job_ms(j, how, scale)) for j in r["jobs"]]
                end = schedule(js, T, lambda j: arrive[j["item"]], deps_of(js, carry))
                fin = max(end.values()) / 1e3 if end else 0.0
                if how == "count":
                    work.append(sum(j["dur"] for j in js) / T / 1e3)
                    ready.append(fin)
                else:
                    ready_s.append(fin)
                    done_by = {}
                    for j in js:
                        done_by[j["item"]] = max(done_by.get(j["item"], 0), end[id(j)])
                    left.append(sum(1 for v in done_by.values() if v > DEAL_S * 1e3))
            wall.append(r["wall"] / 1e3)
        name = ",".join(f"{k}={v}" for k, v in dec["options"].items())
        build = "SIMD" if "simd" in dec["pkg"] else "plain"
        together = "/".join(f"{x:.2f}" for x in dec["baseline"]["together_ms"])
        print(
            f"| {name} | {build} | {T} | {aw:.3f} | {ap:.3f} | {dec['baseline']['alone_ms']:.2f} / {base:.2f} | "
            f"{pct(one['count'])} s | {pct(one['scaled'])} s | {pct(work)} s | {pct(ready)} s | {pct(ready_s)} s | "
            f"{np.median(left):.0f} ({np.percentile(left, 90):.0f}) | {pct(wall)} s |"
        )
        print(f"<!-- {path}: expert ms on each worker together {together} -->")


if __name__ == "__main__":
    cmd, *rest = sys.argv[1:]
    {"share": lambda: share(rest[0]), "calls": lambda: calls(rest), "time": lambda: time(rest)}[cmd]()
