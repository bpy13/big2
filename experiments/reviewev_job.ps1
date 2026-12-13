# Queue job: the review call's answers (Api::review_ev, plan Task 78) on one benchmark set, for
# the study's scorer (docs/study-results/2026-12-13-review-ev.md; crates/evcheck/src/bin/reviewev.rs).
#
#   cargo build --release -p big2-evcheck --bin reviewev
#   copy target\release\reviewev.exe runs\evgap\reviewev.exe          (the frozen copy)
#   jobq.ps1 add -Lane cpu -Threads 6 -Label big2-reviewev -Script experiments\reviewev_job.ps1 `
#       -ScriptArgs "-Exe '<repo>\runs\evgap\reviewev.exe' -Dir '<Dir>' -Out '<repo>\runs\evgap\<set>\reviewev.jsonl'"
#
# <Dir> holds positions.jsonl and bench-main.jsonl (runs\range_ev_fix, runs\range_ev_fresh).
# The exe appends to -Out and skips the positions already there, so adding the job again
# carries on. -Extra is appended to the command line (say "--first 24" or
# "--options {""hands"":128}").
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
