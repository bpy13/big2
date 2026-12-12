# Queue job: the benchmark's valuation (play-outs, every seat the network's top move) on
# three sources of hidden hands: the hint's own belief sampler, the hint's candidates weighed
# by the history, and the benchmark's own range (the control). It splits the gap between the
# hint's shown EV and the range-EV benchmark into the hand guess and the valuation
# (crates/evcheck/src/bin/evsplit.rs; docs/study-results/2026-12-12-ev-gap-split.md).
#
#   cargo build --release -p big2-evcheck --bin evsplit
#   copy target\release\evsplit.exe runs\evgap\evsplit.exe          (the frozen copy)
#   jobq.ps1 add -Lane cpu -Threads 6 -Label big2-evgap-split -Script experiments\evsplit_job.ps1 `
#       -ScriptArgs "-Exe '<repo>\runs\evgap\evsplit.exe' -Dir '<Dir>' -Out '<repo>\runs\evgap\<set>\evsplit.jsonl'"
#
# <Dir> holds positions.jsonl, stated.jsonl and bench-main.jsonl (runs\range_ev_fix,
# runs\range_ev_fresh). The exe appends to -Out and skips the positions already there, so
# adding the job again carries on. -Extra is appended to the command line (say "--first 24"
# or "--sources app,range --layouts 128"). Progress lines go to the queue's job log.
param([string]$Exe = '', [string]$Dir = '', [string]$Belief = '', [string]$Out = '', [string]$Extra = '')
. "$env:USERPROFILE/OneDrive/Documents/workspace/repo/.claude/job-queue/job-prelude.ps1"
$repo = Split-Path $PSScriptRoot -Parent
if (-not $Belief) { $Belief = Join-Path $repo 'models\big2-belief.pknn' }
foreach ($p in @($Exe, $Dir, $Belief)) {
    if (-not $p -or -not (Test-Path $p)) { throw "missing: '$p'" }
}
if (-not $Out) { throw 'missing: -Out' }
$null = New-Item -ItemType Directory -Force (Split-Path $Out -Parent)
# Not named $extra: PowerShell names ignore case, so that would be the [string] parameter.
$extraArgs = @(if ($Extra) { $Extra -split '\s+' | Where-Object { $_ } })
# The exe reports progress on stderr: let it pass as text, not as an error. The exit code decides.
$ErrorActionPreference = 'Continue'
& $Exe (Join-Path $Dir 'positions.jsonl') (Join-Path $Dir 'stated.jsonl') (Join-Path $Dir 'bench-main.jsonl') `
    $Belief $Out --threads $HkqThreads @extraArgs 2>&1 | ForEach-Object { "$_" }
exit $LASTEXITCODE
