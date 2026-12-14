// The review queue in Node WebAssembly on worker threads (plan Task 79): one coordinator
// holds the deal's queue (`review_queue_*`), each worker thread its own engine instance
// running one job at a time (`review_job`), as the phone app would with Web Workers.
//
//   wasm-pack build crates/app-api --target nodejs --release --out-dir <pkg>
//     (SIMD: RUSTFLAGS="-C target-feature=+simd128" and its own CARGO_TARGET_DIR)
//   node experiments/review_queue_timing.mjs <pkg> <threads> <options> <mode> <positions.jsonl> <out.json> [count]
//   (options: JSON as review_queue_start takes it, or hands=256,chains=12,spacing=16,carry=true)
//
// Modes (positions: a benchmark set's positions.jsonl, runs/range_ev_fresh):
// * decisions: `count` positions a band of cards left (45-52, 37-44, 29-36, 21-28,
//   13-20, 2-12; default 10), in file order. With `carry` on, the seat's two earlier
//   decisions with a choice are reviewed first (their chains carry on), then the
//   position alone is timed. The human's move is the `hard` level's.
// * deals: `count` deals (default 10, from every 7th position's deal), played from the
//   first card: the position's seat as the human (`hard` level), the others `expert`.
//   Every human decision joins the queue, then the queue runs on `threads` workers.
//
// Output: one row a decision (deals: a deal) with every job's kind, calls and
// milliseconds (inside the worker), and the wall time. Phone time is not measured here:
// tools/review_queue_report.py turns the counted calls into the estimates.
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";
import { Worker, isMainThread, parentPort, workerData } from "node:worker_threads";
import { fileURLToPath } from "node:url";

const require = createRequire(import.meta.url);

function parse(s) {
  const v = JSON.parse(s);
  if (v.error) throw new Error(s);
  return v;
}


/** Milliseconds a call of the expert bot's move (not applied), over `positions`. */
function expertMs(api, positions, n) {
  const ids = positions.map((p) => parse(api.restore(p)).game_id);
  for (const id of ids) parse(api.bot_action(id, "expert", 0)); // warm-up
  const t0 = performance.now();
  for (let i = 0; i < n; i++) for (const id of ids) parse(api.bot_action(id, "expert", 0));
  const ms = (performance.now() - t0) / (n * ids.length);
  for (const id of ids) api.drop_game(id);
  return ms;
}

/** A bare Action from a bot_action answer. */
function bare(a) {
  const { api, budget_used_ms, ...rest } = a;
  return rest;
}

const BANDS = [[45, 52], [37, 44], [29, 36], [21, 28], [13, 20], [2, 12]];
function band(cardsLeft) {
  return BANDS.findIndex(([lo, hi]) => cardsLeft >= lo && cardsLeft <= hi);
}

async function main() {
  const [pkg, threadsArg, optionsArg, mode, positionsFile, outFile, countArg] = process.argv.slice(2);
  const threads = Number(threadsArg);
  const { Big2Api } = require(resolve(pkg, "big2_app_api.js"));
  // JSON, or `key=value,...` (a job script's command line keeps no quotes).
  const options = optionsArg.trim().startsWith("{")
    ? JSON.parse(optionsArg)
    : Object.fromEntries(optionsArg.split(",").map((kv) => {
        const [k, v] = kv.split("=");
        return [k, v === "true" ? true : v === "false" ? false : Number(v)];
      }));
  const rows = readFileSync(positionsFile, "utf8").split("\n").filter((l) => l.trim()).map((l) => JSON.parse(l));
  const self = fileURLToPath(import.meta.url);
  const workers = Array.from({ length: threads }, () => new Worker(self, { workerData: { pkg } }));
  const coord = new Big2Api();
  const helper = new Big2Api(); // plays the deals and picks the human's moves

  /** Runs the queue on the workers until every decision is reviewed; the jobs it ran. */
  async function pump() {
    const jobs = [];
    const t0 = performance.now();
    await new Promise((done, fail) => {
      let running = 0;
      const idle = [...workers];
      const feed = () => {
        while (idle.length) {
          const n = parse(coord.review_queue_next());
          if (!n.job) break;
          const w = idle.pop();
          running += 1;
          const start = performance.now() - t0;
          w.once("message", ({ result, wall }) => {
            const r = parse(result);
            parse(coord.review_queue_done(result));
            jobs.push({ item: r.item, piece: r.piece, kind: r.kind, calls: r.calls, ms: r.ms, wall, start, end: performance.now() - t0 });
            running -= 1;
            idle.push(w);
            feed();
          });
          w.postMessage(JSON.stringify(n.job));
        }
        const left = parse(coord.review_queue_status()).left;
        if (running === 0) {
          if (left === 0) done();
          else fail(new Error(`queue stuck with ${left} decisions left`));
        }
      };
      feed();
    });
    return { jobs, wall: performance.now() - t0 };
  }

  /** The human's move at `position` (the `hard` level). */
  function humanMove(position) {
    const id = parse(helper.restore(JSON.stringify(position))).game_id;
    const a = bare(parse(helper.bot_action(id, "hard", 0)));
    helper.drop_game(id);
    return a;
  }

  // The expert move's cost on one worker alone, then on every worker at once (the load
  // of the review): the yardstick that turns these milliseconds into phone time.
  const basePositions = rows.filter((_, i) => i % 50 === 0).slice(0, 12).map((r) => JSON.stringify(r.position));
  const ask = (w) => new Promise((ok) => { w.once("message", (m) => ok(m.baseline)); w.postMessage({ positions: basePositions, n: 40 }); });
  const alone = await ask(workers[0]);
  const together = await Promise.all(workers.map(ask));
  const baseline = { alone_ms: alone, together_ms: together };
  console.error(`expert move: ${alone.toFixed(3)} ms alone, ${together.map((x) => x.toFixed(3)).join(" ")} together`);

  const out = [];
  if (mode === "decisions") {
    const per = Number(countArg ?? 10);
    const picked = [];
    const taken = BANDS.map(() => 0);
    for (const r of rows) {
      const b = band(r.cards_left);
      if (b >= 0 && taken[b] < per) {
        taken[b] += 1;
        picked.push(r);
      }
    }
    for (const r of picked) {
      parse(coord.review_queue_start(JSON.stringify(options)));
      const pos = r.position;
      // The seat's two earlier decisions with a choice, for the chains to carry on from.
      const earlier = [];
      if (options.carry !== false) {
        for (let l = 0; l < pos.history.length; l++) {
          if (pos.history[l].player !== r.seat) continue;
          const p = { ...pos, history: pos.history.slice(0, l) };
          const id = parse(helper.restore(JSON.stringify(p))).game_id;
          const n = parse(helper.legal_actions(id)).actions.length;
          helper.drop_game(id);
          if (n > 1) earlier.push([p, pos.history[l].action]);
        }
      }
      for (const [p, a] of earlier.slice(-2)) parse(coord.review_queue_push(JSON.stringify(p), JSON.stringify(a)));
      const before = earlier.length ? await pump() : null;
      const pushed = parse(coord.review_queue_push(JSON.stringify(pos), JSON.stringify(humanMove(pos))));
      const run = await pump();
      const st = parse(coord.review_queue_status());
      const item = st.items[pushed.item];
      out.push({
        id: r.id, cards_left: r.cards_left, band: band(r.cards_left), source: pushed.source,
        candidates: item.review.moves.length, carried: item.carried,
        jobs: run.jobs.filter((j) => j.item === pushed.item), wall: run.wall,
        earlier_wall: before ? before.wall : 0,
      });
      console.error(`${out.length}/${picked.length} ${r.id} ${pushed.source} ${run.wall.toFixed(0)} ms`);
    }
  } else if (mode === "deals") {
    const count = Number(countArg ?? 10);
    for (let d = 0; d < count; d++) {
      const r = rows[(d * 7) % rows.length];
      const start = { api: 0, game: "big2", history: [], initial_hands: r.position.initial_hands, seed: r.position.seed };
      const id = parse(helper.restore(JSON.stringify(start))).game_id;
      parse(coord.review_queue_start(JSON.stringify(options)));
      const decisions = [];
      let turn = 0;
      for (;;) {
        const legal = parse(helper.legal_actions(id));
        if (!legal.actions.length) break;
        const human = legal.seat === r.seat;
        const a = bare(parse(helper.bot_action(id, human ? "hard" : "expert", 0)));
        if (human) {
          const position = parse(helper.snapshot(id));
          const played = position.history.reduce((n, h) => n + (h.action.cards ? h.action.cards.length : 0), 0);
          const p = parse(coord.review_queue_push(JSON.stringify(position), JSON.stringify(a)));
          decisions.push({ item: p.item, turn, source: p.source, cards_left: 52 - played });
        }
        parse(helper.apply(id, JSON.stringify(a)));
        turn += 1;
      }
      helper.drop_game(id);
      const run = await pump();
      const st = parse(coord.review_queue_status());
      for (const dd of decisions) {
        const it = st.items[dd.item];
        dd.carried = it.carried;
        dd.calls = it.calls;
        dd.candidates = it.review.moves.length;
      }
      out.push({ id: r.id, seat: r.seat, turns: turn, decisions, jobs: run.jobs, wall: run.wall });
      console.error(`deal ${d + 1}/${count} ${r.id}: ${decisions.length} decisions, ${run.jobs.length} jobs, ${run.wall.toFixed(0)} ms`);
    }
  } else {
    throw new Error(`unknown mode ${mode}`);
  }
  writeFileSync(outFile, JSON.stringify({ threads, options, mode, pkg, baseline, rows: out }));
  for (const w of workers) await w.terminate();
}

if (!isMainThread) {
  // A worker: its own engine, one job at a time.
  const { Big2Api } = require(resolve(workerData.pkg, "big2_app_api.js"));
  const api = new Big2Api();
  parentPort.on("message", (job) => {
    if (typeof job !== "string") {
      // The baseline: the expert bot's move (one network call), `n` times on each position.
      parentPort.postMessage({ baseline: expertMs(api, job.positions, job.n) });
      return;
    }
    const t0 = performance.now();
    const r = api.review_job(job);
    parentPort.postMessage({ result: r, wall: performance.now() - t0 });
  });
} else {
  await main();
}
