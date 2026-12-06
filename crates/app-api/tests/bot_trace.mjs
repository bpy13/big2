// Plays seeded deals through the WebAssembly build (wasm-pack --target nodejs) with bots at
// one level in every seat, budget 0 as the phone's rated deals, and prints every deal's bot
// moves as JSON. tests/cross_platform.rs plays the same deals natively and compares (plan
// Task 72: the server replays rated deals, so both builds must play identically).
// Usage: node bot_trace.mjs <pkg dir> <level> <first seed> <count>
import { createRequire } from 'node:module'
import { join, resolve } from 'node:path'

const [pkg, level, first, count] = [process.argv[2], process.argv[3], Number(process.argv[4]), Number(process.argv[5])]
const { Big2Api } = createRequire(import.meta.url)(join(resolve(pkg), 'big2_app_api.js'))
const api = new Big2Api()
const call = (text) => JSON.parse(text)

const deals = []
for (let seed = first; seed < first + count; seed++) {
  const config = { seats: 4, seed, human_seats: [], variants: { scoring: 'tiered' } }
  const id = call(api.new_game(JSON.stringify(config))).game_id
  const moves = []
  while (call(api.legal_actions(id)).seat != null) {
    const { budget_used_ms: _b, api: _a, ...action } = call(api.bot_action(id, level, 0))
    moves.push(action)
    api.apply(id, JSON.stringify(action))
  }
  deals.push(moves)
  api.drop_game(id)
}
console.log(JSON.stringify(deals))
