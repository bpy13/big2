# 0015: add the 包 (liability) rule

Date: 2026-12-01. Decided by Brian.

Context: on puzzle big2-easy-6579700035-47 the exact solve's worst split for 8d comes from the
player before the one-card seat passing at no cost (the engine's last-card duty only forces the
highest single if a single is played; passing stays free, and scoring has no liability).

Brian's words: "seat 2 forced to play the biggest card by rule"; "so no 包贏 rule if no 頂大？";
"Yes, add 包".

Decision: add the 包 rule to the engine (plan Task 65): spec with variants, engine option,
measurements, then a retraining plan for Brian to choose (fine-tune vs from scratch). The running
Task 59 training chain (old rules) is not touched until he decides.

Addendum 2026-12-01: Brian "stop the currently running training and replace one with the new rule
for 包贏 rule if no 頂大". The orchestrator cancelled job 474 (h44, old rules); the dispatcher
skipped the rest of the Task 59 chain (475-489, 496-503). Task 65 now builds the 包 engine option
first and queues GPU training under it (fine-tune from the newest finished checkpoint by default;
the cost of training from scratch is stated), before the full rule audit.

Addendum 2026-12-01 (later), Brian on Task 65a's audit and Task 65's first spec: "1. you should
be able to play any card you want, with a last card warning", "2. how should the liability be
calculated? I am surprised it works this way, please check with existing app, I kind of expect
0 -7 +7 0", "4. A2345 is top straight, update that please"; told that Gamesofa's pairwise 收Place
gives +1 -8 +7 0 and the winner-only 獨贏 reading gives 0 -7 +7 0: "follow our way, more
intuitively", "頂大 liability is only to 上家, not to all players", "that's correct. please go
ahead and fix rules, and resume training under new rules".

Decided (commit 028314d, now the engine defaults): the last-card duty is off (any card legal),
with a last-card warning in the API (`liability_risk`); 包 `duty` is on: the 上家 who passes on a
beatable single or plays a lower single, when the next player then goes out at once, pays the
winner every loser's share, their own included, and nobody else pays or is paid (§7.3 example
0, -7, +7, 0); A-2-3-4-5 is the top straight. The first 包 training (jobs 512-536) was cancelled
and restarted under these rules from the same 40.5 h state (jobs 537-561, runs/selfplay_bao2).
