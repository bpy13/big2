# Queue job for plan Task 57: PUCT-2000 with the history rule vs PUCT-2000 with the belief net,
# duplicate deals, both lineups, seed 7. -Stage auto plays 200 deals a lineup, sizes the run to
# a pooled 95 % range of +-0.3 points a deal within 40 thread-hours, plays on, and writes
# runs\p6_history_h2h\results.json (table in the job log). Resumes from its saved blocks.
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-57-h2h -Script <this file> -ScriptArgs "-Stage auto"
# One lineup only: -Stage play -Lineup ABAB -Deals 1700 (Task 57 extension), then -Stage report.
# Against the raw hour-24 network (Task 57's second match, runs\p6_history_h2h_raw, +-0.25 within
# 25 thread-hours): -Stage auto -Lineup ABAB -Opponent raw.
# Imports big2 from THIS checkout (PYTHONPATH): do not rebuild python\big2\_core.pyd while it runs.
# Needs runs\p6_net\selfplay-h24.pknn and runs\p6_mistakes\belief-r1.pknn (gitignored).
param(
    [ValidateSet('auto', 'play', 'size', 'report')][string]$Stage = 'auto',
    [int]$Deals = 200,
    [ValidateSet('1+3', 'ABAB', 'both')][string]$Lineup = 'both',
    [ValidateSet('net', 'raw')][string]$Opponent = 'net'
)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
$env:PYTHONIOENCODING = 'utf-8'
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
if ($Stage -eq 'play') {
    & $py "$repo\experiments\history_h2h.py" play --deals $Deals --lineup $Lineup --opponent $Opponent
} elseif ($Stage -eq 'auto') {
    & $py "$repo\experiments\history_h2h.py" auto --deals $Deals --lineup $Lineup --opponent $Opponent
} elseif ($Stage -eq 'report') {
    & $py "$repo\experiments\history_h2h.py" report --lineup $Lineup --opponent $Opponent
} else {
    & $py "$repo\experiments\history_h2h.py" $Stage --lineup $Lineup --opponent $Opponent
}
exit $LASTEXITCODE
