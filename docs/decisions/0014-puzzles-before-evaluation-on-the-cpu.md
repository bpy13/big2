# 0014: the puzzle relabel goes ahead of the self-play evaluation checks on the CPU

Date: 2026-11-30

Brian, 2026-11-30, asked whether Task 63's relabel should wait for the Task 59 checks
(the h2h and vs-expert jobs after each 4-hour training block, jobs 473-489 and 495-503):
"evaluation can run anytime, puzzle go first".

So Task 63 runs as one cpu job (505, 8 threads, all 7 bands, then the report) queued now.
While it runs, the GPU training job (2 threads of the budget) plus job 505 (8) leave no room for
an 8-thread check (16-thread budget), so the checks wait until it ends and then run in their own
order. No job was cancelled or edited, and the GPU training chain is untouched. Re-pointing the
checks' `-After` to job 505 was not done: if job 505 failed, the queue would mark every check
`skipped`.

Trees, 2026-11-30: asked whether to rebuild Task 50's branch trees with the new grader or let Task 44 use the old ones, Brian: "of course needs regrading with new solver and new EV estimation, otherwise what's the point? I don't understand, am I missing something trivial?" So the trees are rebuilt with the hour-36 history-search grader (plan Task 63b) before Task 44 uses them.
