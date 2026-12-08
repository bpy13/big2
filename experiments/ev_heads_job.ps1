# Queue job for plan Task 58: hour-24 network's EV heads trained on history-search labels.
# -Stage all: 40,000 net-t1 self-play deals, 40,000 decisions a band (5 bands), one PUCT-2000
# history search each (stops at 38 thread-hours), trains the 56 cards-left rows only, saves
# runs\p6_net\selfplay-h24-evh.pt/.pknn, tests on Task 54's 600 positions, writes
# runs\p6_evheads\report.md. Every stage resumes (labels.jsonl, puct-new-*.jsonl).
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-58-evheads -Script <this file> -ScriptArgs "-Stage all"
# Imports big2 from THIS checkout (PYTHONPATH): do not rebuild python\big2\_core.pyd while it runs.
# Needs runs\p6_net\selfplay-h24.pknn, runs\selfplay_luck\hour_24.pt, runs\p6_endgame,
# runs\p6_certain, runs\p6_history, runs\p6_mistakes\decisions-net-t1.jsonl (gitignored).
param(
    [ValidateSet('all', 'deals', 'pick', 'label', 'train', 'test', 'report')][string]$Stage = 'all'
)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
$env:PYTHONIOENCODING = 'utf-8'
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
$stages = if ($Stage -eq 'all') { @('deals', 'pick', 'label', 'train', 'test', 'report') } else { @($Stage) }
foreach ($s in $stages) {
    if ($s -eq 'pick' -and (Test-Path "$repo\runs\p6_evheads\picked.txt")) { continue }  # keep the order on resume
    & $py "$repo\experiments\ev_heads.py" $s
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
exit 0
