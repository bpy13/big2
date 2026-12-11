# Queue jobs: Task 77 stage 3, the value-head fine-tune on range-EV labels
# (docs/study-results/2026-12-10-hint-ev-range-check.md, "Bigger fix (plan Task 77)").
#
#   cargo build --release -p big2-evcheck --bin range-ev
#   copy target\release\range-ev.exe <Dir>\range-ev-labels.exe
#   jobq.ps1 add -Lane cpu -Threads 8 -Label big2-t77-labels -Script <this file> -ScriptArgs "-Step labels"
#   jobq.ps1 add -Lane gpu -Label big2-t77-fit -After <labels job> -Script <this file> -ScriptArgs "-Step fit"
#
# labels: `range-ev labels` on -Deals fresh deals of seed -Seed (never the check's seeds),
#   32 layouts a position, up to 8 moves; appends to <Dir>\labels.jsonl and skips the deals
#   already there, so adding the job again carries on.
# fit: python -m big2.rl.rangefit from the app's network's checkpoint (hour_88, which exports
#   to models\big2-selfplay.pknn up to the rounding of 11 bytes); writes <Dir>\<Run>\best.pt,
#   best.pknn and log.jsonl. The search with best.pknn is then measured by
#   experiments\range_ev_cause_job.ps1 -Net <Dir>\<Run>\best.pknn.
param([ValidateSet('labels', 'fit')][string]$Step = 'labels', [int]$Deals = 140000, [int]$Seed = 77,
    [string]$Dir = '', [string]$Run = 'fit1', [int]$Epochs = 6, [double]$Lr = 3e-5, [double]$Pull = 1.0,
    [ValidateSet('auto', 'cpu', 'cuda')][string]$Device = 'auto')  # cpu: run in the cpu lane, beside GPU jobs
. "$env:USERPROFILE/OneDrive/Documents/workspace/repo/.claude/job-queue/job-prelude.ps1"
$repo = Split-Path $PSScriptRoot -Parent
if (-not $Dir) { $Dir = Join-Path $repo 'runs\rangefit' }
$labels = Join-Path $Dir 'labels.jsonl'
if ($Step -eq 'labels') {
    Invoke-Native (Join-Path $Dir 'range-ev-labels.exe') labels $Deals $Seed $labels --threads $HkqThreads
    exit 0
}
$python = Resolve-HkqPython big2
$env:PYTHONPATH = Join-Path $repo 'python'
Invoke-Native $python -m big2.rl.rangefit --labels $labels --init (Join-Path $repo 'runs\selfplay_bao2\hour_88.pt') `
    --out (Join-Path $Dir $Run) --epochs $Epochs --lr $Lr --pull $Pull --device $Device --export
exit 0
