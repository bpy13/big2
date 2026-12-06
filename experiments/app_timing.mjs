// Timing of the app's calls in Node WebAssembly (plan Task 45): the `run` step of
// crates/app-api/examples/app_timing.rs, on the same positions.
//
//   wasm-pack build crates/app-api --target nodejs --release --out-dir <pkg>
//   node experiments/app_timing.mjs <pkg> <positions.json> <out.json> <belief.pknn> [budget_ms ...]
//
// One row per position: the `expert` bot's move, `grade` of the played move with no
// budget, then at each budget (wall and CPU milliseconds).
import { readFileSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const [pkg, positionsFile, outFile, beliefFile, ...budgetArgs] = process.argv.slice(2);
const require = createRequire(import.meta.url);
const { Big2Api } = require(resolve(pkg, "big2_app_api.js"));
const budgets = budgetArgs.map(Number);

function parse(s) {
  const v = JSON.parse(s);
  if (v.error) throw new Error(s);
  return v;
}

function timed(f) {
  const c0 = process.cpuUsage();
  const t0 = performance.now();
  const v = f();
  const ms = performance.now() - t0;
  const c = process.cpuUsage(c0);
  return [v, ms, (c.user + c.system) / 1e3];
}

const api = new Big2Api();
parse(api.load_belief(readFileSync(beliefFile)));
const rows = JSON.parse(readFileSync(positionsFile, "utf8"));
const out = [];
for (const r of rows) {
  const pos = JSON.stringify(r.position);
  const action = JSON.stringify(r.action);
  const id = parse(api.restore(pos)).game_id;
  const [, expertMs] = timed(() => parse(api.bot_action(id, "expert", 0)));
  api.drop_game(id);
  const [full, gradeMs, gradeCpu] = timed(() => parse(api.grade(pos, action, 0)));
  const cut = budgets.map((b) => {
    const [g, ms, cpu] = timed(() => parse(api.grade(pos, action, b)));
    return { budget: b, ms, cpu_ms: cpu, grade: g.grade, quality: g.quality, numbers: g.numbers };
  });
  out.push({
    expert_ms: expertMs, grade_ms: gradeMs, grade_cpu_ms: gradeCpu, grade: full.grade,
    trivial: full.trivial, quality: full.quality, loss: full.loss, loss_se: full.loss_se, numbers: full.numbers,
    budgets: cut,
  });
  if (out.length % 25 === 0) console.error(`${out.length}/${rows.length}`);
}
writeFileSync(outFile, JSON.stringify(out));
