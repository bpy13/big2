# Queue job for plan Task 41: the final ladder with the hour-88 network on top, under today's rules.
# Plays each rung against the one and two above it, then the luck games, then rates everything on
# the luck-removed scale: runs\p6_ladder_top\top.json. Resumes (played blocks and luck deals are
# cached on disk). Needs runs\p6_net\selfplay-bao2-h88.pknn (big2 rl export from hour_88.pt).
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Script <this file>
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
& "$env:USERPROFILE\miniconda3\envs\big2\python.exe" -I "$repo\experiments\elo_ladder.py" top
exit $LASTEXITCODE
