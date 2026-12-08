# Queue job for plan Task 54: exact endgame truth for the 13-16 cards band (300 positions).
#
#   powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-54-endgame -Script $env:USERPROFILE\OneDrive\Documents\workspace\repo\.worktrees\.worktrees\big2-2\experiments\endgame_accuracy_job.ps1
#
# Runs the prebuilt runs\p6_endgame\endgame_accuracy.exe (copy of
# crates/search/examples/endgame_accuracy.rs built in release): heaviest deals exactly for up
# to 60 s a position (or 99 % of the history weight), then 30 sampled deals of the rest (up to
# 120 s). Resumable: positions already in exact-13-16.jsonl are skipped. Then writes
# runs\p6_endgame\report.md. Check: jobq.ps1 log <id>.

$repo = "$env:USERPROFILE\OneDrive\Documents\workspace\repo\.worktrees\.worktrees\big2-2"
$threads = if ($env:HKQ_THREADS) { [int]$env:HKQ_THREADS } else { 8 }
Set-Location $repo
$env:RAYON_NUM_THREADS = "$threads"
& "$repo\runs\p6_endgame\endgame_accuracy.exe" runs/p6_net/selfplay-h24.pknn runs/p6_endgame/positions-13-16.txt runs/p6_endgame/exact-13-16.jsonl 0.99 100000 60 30 120
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& "$env:USERPROFILE\miniconda3\envs\big2\python.exe" "$repo\experiments\endgame_accuracy.py" report
exit $LASTEXITCODE
