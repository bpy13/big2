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
