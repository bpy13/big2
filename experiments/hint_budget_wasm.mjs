// The hint at the app's 800 ms budget in Node WebAssembly (the phone stand-in; plan Task 76):
// simulations done and wall time a position, for two builds side by side.
//
//   wasm-pack build crates/app-api --target nodejs --release --out-dir <pkg>
//   node experiments/hint_budget_wasm.mjs <positions.jsonl> <belief.pknn> <first-n> <budget_ms> <pkg> [<pkg> ...]
//
// Prints one JSON line a position: its id, then for each package the simulations and ms.
// The packages take turns on each position, so both see the same load on the PC.
import { readFileSync } from "node:fs";
import { createRequire } from "node:module";
import { resolve } from "node:path";

const [positionsFile, beliefFile, firstN, budgetArg, ...pkgs] = process.argv.slice(2);
const require = createRequire(import.meta.url);
const budget = Number(budgetArg);

function parse(s) {
  const v = JSON.parse(s);
  if (v.error) throw new Error(s);
  return v;
}

const belief = readFileSync(beliefFile);
const apis = pkgs.map((p) => {
  const { Big2Api } = require(resolve(p, "big2_app_api.js"));
  const api = new Big2Api();
  parse(api.load_belief(belief));
  return api;
});
const rows = readFileSync(positionsFile, "utf8")
  .split("\n")
  .filter((l) => l.trim())
  .slice(0, Number(firstN))
  .map((l) => JSON.parse(l));
for (const r of rows) {
  const out = { id: r.id };
  apis.forEach((api, i) => {
    const id = parse(api.restore(JSON.stringify(r.position))).game_id;
    const t0 = performance.now();
    const h = parse(api.hint(id, r.seat, budget));
    out[`p${i}`] = { simulations: h.simulations, ms: Math.round(performance.now() - t0) };
    api.drop_game(id);
  });
  console.log(JSON.stringify(out));
}
