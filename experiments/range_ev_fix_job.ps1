# Queue job: Task 76's gate on a fresh set of positions the fix was not tuned on
# (docs/study-results/2026-12-10-hint-ev-range-check.md, "Fix").
#
#   cargo build --release -p big2-evcheck --bin range-ev        # with the fix
#   copy target\release\range-ev.exe <Dir>\range-ev-fix.exe
#   copy <a build without the fix>\range-ev.exe <Dir>\range-ev-before.exe
#   jobq.ps1 add -Lane cpu -Threads 2 -Label big2-range-ev-fresh -Script <this file> -ScriptArgs "-Dir '<Dir>'"
#
# Every step appends and skips what is done, so the job carries on when added again. Steps:
#   1. positions.jsonl      42 decisions for each of the 12 cells, a new seed
#   2. stated-before.jsonl  today's hint; stated.jsonl the fixed hint
#   3. bench-main.jsonl     the benchmark (menu from the fixed hint, as in the main run)
#   4. gate.md              experiments/range_ev_fix_report.py
param([int]$PerCell = 42, [int]$Seed = 20261211, [int]$Layouts = 1024, [int]$Thin = 64,
      [string]$Dir = '')
. "$env:USERPROFILE/OneDrive/Documents/workspace/repo/.claude/job-queue/job-prelude.ps1"
$repo = Split-Path $PSScriptRoot -Parent
if (-not $Dir) { $Dir = Join-Path $repo 'runs\range_ev_fresh' }
$fix = Join-Path $Dir 'range-ev-fix.exe'
$old = Join-Path $Dir 'range-ev-before.exe'
$belief = Join-Path $repo 'models\big2-belief.pknn'
$pos = Join-Path $Dir 'positions.jsonl'
$stated = Join-Path $Dir 'stated.jsonl'

if (-not (Test-Path $pos)) { Invoke-Native $fix positions $PerCell $Seed $pos }
Invoke-Native $old stated $pos $belief (Join-Path $Dir 'stated-before.jsonl')
Invoke-Native $fix stated $pos $belief $stated
Invoke-Native $fix bench $pos $stated (Join-Path $Dir 'bench-main.jsonl') --seed 1 --layouts $Layouts --thin $Thin --open-hand 12 --threads $HkqThreads
$py = Resolve-HkqPython 'big2'
Invoke-Native $py (Join-Path $repo 'experiments/range_ev_fix_report.py') $Dir (Join-Path $Dir 'gate.md')
exit 0
