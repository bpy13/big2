# Queue job for plan Task 44: branch trees for the deal-seats that qualify under the hour-36
# labels but had no tree (861 deal-seats; runs\p6_branches\full\trees-h36-new.jsonl), then the report.
# Resumes: a deal-seat already in the output is not built again.
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-44-trees -Script <this file>
# Imports big2 from runs\p6_branches\core63b\site (BIG2_SITE), as Task 63b: do not rebuild this checkout's _core.
param([ValidateSet('build', 'report', 'all')][string]$Stage = 'all')
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
$env:PYTHONIOENCODING = 'utf-8'
$env:BIG2_SITE = "$repo\runs\p6_branches\core63b\site"
if (-not (Test-Path "$env:BIG2_SITE\big2\_core.pyd")) { Write-Output "missing $env:BIG2_SITE"; exit 2 }
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
if ($Stage -ne 'report') {
    & $py "$repo\experiments\branch_new_h36.py" build
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Stage -ne 'build') { & $py "$repo\experiments\branch_new_h36.py" report }
exit $LASTEXITCODE
