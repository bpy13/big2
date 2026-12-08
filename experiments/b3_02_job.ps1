# Queue job for plan Task 53: exact solve of B3-02 over every hidden-hand deal (4,620).
#
#   powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-53-b302 -Script $env:USERPROFILE\OneDrive\Documents\workspace\repo\.worktrees\big2-workers\experiments\b3_02_job.ps1
#
# Runs the prebuilt runs\p6_b302\b3_02_exact.exe (copy of crates/search/examples/b3_02_exact.rs
# built in release). Resumable: deals already in runs\p6_b302\deals.csv are skipped, so rerun
# after a restart. Then writes runs\p6_b302\report.md. Check: jobq.ps1 log <id>.

$repo = "$env:USERPROFILE\OneDrive\Documents\workspace\repo\.worktrees\big2-workers"
$threads = if ($env:HKQ_THREADS) { [int]$env:HKQ_THREADS } else { 8 }
Set-Location $repo
$env:RAYON_NUM_THREADS = "$threads"
& "$repo\runs\p6_b302\b3_02_exact.exe" solve runs/p6_b302/weights.csv runs/p6_b302/deals.csv
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& "$env:USERPROFILE\miniconda3\envs\big2\python.exe" "$repo\experiments\b3_02_report.py"
exit $LASTEXITCODE
