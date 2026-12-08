# Queue job for plan Task 73: three more hour-88 temperatures (targets 550, 1,150, 2,000) rated in
# Task 41's match with Task 41's levels held at their numbers: runs\p6_ladder_top\probes.json.
# Resumes (played blocks and luck deals are cached on disk). Needs runs\p6_ladder_top from job 961.
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Script <this file>
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
& "$env:USERPROFILE\miniconda3\envs\big2\python.exe" -I "$repo\experiments\elo_ladder.py" probes
exit $LASTEXITCODE
