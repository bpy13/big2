# Queue job: what hands that agree with the play cost and what they buy, for the review
# after the game (crates/evcheck/src/bin/evbudget.rs;
# docs/study-results/2026-12-13-review-ev.md). For every benchmark position it plays out
# every benchmark move on uniform possible deals and on history-weighted deals built at
# several budgets, and counts every cost in network calls.
#
#   cargo build --release -p big2-evcheck --bin evbudget
#   copy target\release\evbudget.exe runs\evgap\evbudget.exe          (the frozen copy)
#   jobq.ps1 add -Lane cpu -Threads 6 -Label big2-evbudget -Script experiments\evbudget_job.ps1 `
#       -ScriptArgs "-Exe '<repo>\runs\evgap\evbudget.exe' -Dir '<Dir>' -Out '<repo>\runs\evgap\<set>\evbudget.jsonl'"
#
# <Dir> holds positions.jsonl and bench-main.jsonl (runs\range_ev_fix, runs\range_ev_fresh).
# The exe appends to -Out and skips the positions already there, so adding the job again
# carries on. -Extra is appended to the command line (say "--first 24" or
# "--variants d:128:128:5000:100"). Progress lines go to the queue's job log.
#
# The study (docs/study-results/2026-12-13-review-ev.md) ran three jobs for each set: the default
# command into evbudget.jsonl; -Extra "--uniform 0 --variants none --walk 4:32:256" into
# evwalk.jsonl (cold-start walks, a hand kept every 32 steps); and the same with
# "--walk 4:8:256" into evwalk8.jsonl (a hand kept every 8 steps).
param([string]$Exe = '', [string]$Dir = '', [string]$Out = '', [string]$Extra = '')
. "$env:USERPROFILE/OneDrive/Documents/workspace/repo/.claude/job-queue/job-prelude.ps1"
foreach ($p in @($Exe, $Dir)) {
    if (-not $p -or -not (Test-Path $p)) { throw "missing: '$p'" }
}
if (-not $Out) { throw 'missing: -Out' }
$null = New-Item -ItemType Directory -Force (Split-Path $Out -Parent)
# Not named $extra: PowerShell names ignore case, so that would be the [string] parameter.
$extraArgs = @(if ($Extra) { $Extra -split '\s+' | Where-Object { $_ } })
# The exe reports progress on stderr: let it pass as text, not as an error. The exit code decides.
$ErrorActionPreference = 'Continue'
& $Exe (Join-Path $Dir 'positions.jsonl') (Join-Path $Dir 'bench-main.jsonl') $Out `
    --threads $HkqThreads @extraArgs 2>&1 | ForEach-Object { "$_" }
exit $LASTEXITCODE
