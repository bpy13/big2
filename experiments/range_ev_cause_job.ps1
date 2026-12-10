# Queue job: why the hint's shown EV is far from the range-EV benchmark (plan Task 75; the
# "Cause" section of docs/study-results/2026-12-10-hint-ev-range-check.md).
#
#   cargo build --release -p big2-evcheck
#   copy target\release\range-ev.exe <Dir>\cause\range-ev-cause.exe
#   jobq.ps1 add -Lane cpu -Threads 2 -Label big2-range-ev-cause -Script <this file> -ScriptArgs "-Dir '<Dir>' -Part 0 -Parts 4"
#   (one job per part; the tables come from experiments/range_ev_cause.py once all are in)
#
# <Dir> holds the check's positions.jsonl and stated.jsonl (the 1,008 positions of the first
# run; they are reused, not redone). Part k of n takes every n-th position from the k-th.
# Runs the frozen copy cause\range-ev-cause.exe; appends to cause\<Name>-<k>.jsonl and skips
# the positions already there, so adding the job again carries on. A second pass with other
# variants: -Only 'hist,hist_mover' -Name extra (exe cause\range-ev-extra.exe, rows extra-<k>.jsonl).
# -Kept 2048 -Tag _k2048: the history walk keeps 2,048 layouts, and the variants are saved
# under their names plus the tag (Task 77's ceiling). -Net <file.pknn>: the search runs that
# network (Task 77's fine-tuned value head); layouts and history weights stay the app's.
param([string]$Dir = '', [int]$Part = 0, [int]$Parts = 1, [string]$Only = '', [string]$Name = 'cause',
    [int]$Kept = 0, [string]$Tag = '', [switch]$NoCheck, [string]$Net = '')
. "$env:USERPROFILE/OneDrive/Documents/workspace/repo/.claude/job-queue/job-prelude.ps1"
$repo = Split-Path $PSScriptRoot -Parent
if (-not $Dir) { $Dir = Join-Path $repo 'runs\range_ev' }
$exe = Join-Path $Dir "cause\range-ev-$Name.exe"
$belief = Join-Path $repo 'models\big2-belief.pknn'
$lines = [IO.File]::ReadAllLines((Join-Path $Dir 'positions.jsonl'))
$mine = for ($i = $Part; $i -lt $lines.Count; $i += $Parts) { $lines[$i] }
# Named by the pass too, so two passes on one folder never write the same file at once.
$pos = Join-Path $Dir "cause\positions-$Name-$Part.jsonl"
[IO.File]::WriteAllLines($pos, [string[]]$mine)
$out = Join-Path $Dir "cause\$Name-$Part.jsonl"
# Not named $only: PowerShell names ignore case, so that is the [string] parameter $Only and
# the flags would be joined into one string (before 2026-12-10 every pass ran all variants
# with the default flags).
$flags = @()
if ($Only) { $flags += @('--only', $Only) }
# -NoCheck skips the history check of the app's layouts (2 s a position; Task 76's passes).
if ($NoCheck) { $flags += '--no-check' }
if ($Kept) { $flags += @('--kept', "$Kept") }
if ($Tag) { $flags += @('--tag', $Tag) }
if ($Net) { $flags += @('--net', $Net) }
Invoke-Native $exe cause $pos (Join-Path $Dir 'stated.jsonl') $belief $out --threads $HkqThreads @flags
exit 0
