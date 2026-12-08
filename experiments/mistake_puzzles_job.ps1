# Queue job for plan Task 44: the spot-puzzle part. Stage pool: the old 2,187-puzzle pool
# re-solved (runs\p6_mistakes\pool-h36.jsonl); stage spot: the candidate spot puzzles from Task 63's
# decisions solved again deeper, 2 new seeds at 4x the simulations (runs\p6_mistakes\spot-deep.jsonl).
# Resumable by puzzle id. Imports big2 from runs\p6_branches\core63b\site (BIG2_SITE), as Task 63b.
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-44-spot -Script <this file>
param([ValidateSet('pool', 'spot', 'all')][string]$Stage = 'all')
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
$env:PYTHONIOENCODING = 'utf-8'
$env:BIG2_SITE = "$repo\runs\p6_branches\core63b\site"
if (-not (Test-Path "$env:BIG2_SITE\big2\_core.pyd")) { Write-Output "missing $env:BIG2_SITE"; exit 2 }
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
if ($Stage -ne 'spot') {
    & $py "$repo\experiments\mistake_puzzles.py" pool
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Stage -ne 'pool') { & $py "$repo\experiments\mistake_puzzles.py" spot }
exit $LASTEXITCODE
