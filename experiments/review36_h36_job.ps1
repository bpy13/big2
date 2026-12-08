# Queue job for plan Task 62: the 36 review puzzles regraded with the hour-36 network, PUCT-2000
# and history search (carried, resampled weights): runs\p6_mistakes\review36-h36-history.json
# and .md (comparison table, also in the job log). Resumes from review36-h36-history.jsonl.
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-62-review36 -Script <this file>
# Imports big2 from THIS checkout (PYTHONPATH): do not rebuild python\big2\_core.pyd while it runs.
# Needs runs\p6_net\selfplay-h36.pknn (big2 rl export of runs\selfplay_luck\hour_36.pt; gitignored).
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
$env:PYTHONIOENCODING = 'utf-8'
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
& $py "$repo\experiments\review36_h36.py" run
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $py "$repo\experiments\review36_h36.py" report
exit $LASTEXITCODE
