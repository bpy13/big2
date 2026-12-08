# Queue job for plan Task 63b: Task 50's branch trees regraded with Task 63's grader (hour 36,
# PUCT-2000, carried and resampled history search; runs\p6_branches\full\trees-h36.jsonl), then
# the report (runs\p6_branches\full\report-h36.md, report-h36.json, also in the job log).
#   -Bands <a,b>: bands to regrade (default: all seven, in Task 63's order); -Stage regrade|report|all
# Main-line nodes take Task 63's labels (runs\p6_mistakes\decisions-<band>-h36.jsonl, job 505); a
# deal not labelled yet waits (up to 8 h of waiting), then is graded here.
# Resumes: a deal-seat already in trees-h36.jsonl is not graded again.
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-63b-trees -Script <this file>
# Imports big2 from runs\p6_branches\core63b\site (BIG2_SITE): a separate build with
# HistoryWeights.copy (maturin build -o runs\p6_branches\core63b\wheel, unpacked there), because
# queue jobs 472-505 load this checkout's python\big2\_core.pyd, which must not be rebuilt.
# Needs runs\p6_net\selfplay-h36.pknn, selfplay-h24.pknn and runs\p6_branches\full\trees.jsonl (gitignored).
param(
    [string]$Bands = 'net-t4.34,easy,medium,hard,net-t1,expert,net',
    [ValidateSet('regrade', 'report', 'all')][string]$Stage = 'all'
)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
$env:PYTHONIOENCODING = 'utf-8'
$env:BIG2_SITE = "$repo\runs\p6_branches\core63b\site"
if (-not (Test-Path "$env:BIG2_SITE\big2\_core.pyd")) { Write-Output "missing $env:BIG2_SITE"; exit 2 }
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
if ($Stage -ne 'report') {
    & $py "$repo\experiments\branch_regrade_h36.py" regrade --bands $Bands
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Stage -ne 'regrade') {
    & $py "$repo\experiments\branch_regrade_h36.py" report
}
exit $LASTEXITCODE
