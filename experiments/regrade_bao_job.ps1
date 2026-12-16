# Queue job for plan Task 66: every shipped Big 2 puzzle regraded under the rules of 2026-12-01
# with the 包-trained hour-72 network (experiments\regrade_bao.py; outputs in runs\p6_bao72).
#   -Stage trees   the deal puzzles' trees (2,380 deal-seats; resumable)
#   -Stage spot    the 3,092 bot-mistake spot puzzles (deeper solve; resumable)
#   -Stage small   the 36 review puzzles, the 1,107 pool spot puzzles and the 10 hk-games hand drills
#   -Spares <bands> (with trees): also the unshipped qualifying deal-seats of those bands (refills)
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-66-<stage> -Script <this file> -ScriptArgs "-Stage <stage>"
# Imports big2 from runs\p6_bao\site2 (BIG2_SITE: commit 028314d, the new rules as defaults,
# HistoryWeights.copy), so a rebuild of this checkout's _core never touches the job.
# Needs runs\p6_net\selfplay-bao2-h72.pknn, selfplay-h24.pknn and the Task 44/63/63b run files (gitignored).
#   -Net 88        hk-games Task R67: what Task 66 shipped, on the hour-88 network, every legal move
#                  graded (BIG2_REGRADE=88, outputs in runs\p6_bao88); small = pool and hand drills
#                  only (runs\p6_bao88\hand-drills-in.json). Label big2-r67-<stage>.
param(
    [Parameter(Mandatory = $true)][ValidateSet('trees', 'spot', 'small')][string]$Stage,
    [string]$Spares = '',
    [ValidateSet('72', '88')][string]$Net = '72'
)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
$env:PYTHONIOENCODING = 'utf-8'
$env:BIG2_SITE = "$repo\runs\p6_bao\site2"
if (-not (Test-Path "$env:BIG2_SITE\big2\_core.pyd")) { Write-Output "missing $env:BIG2_SITE"; exit 2 }
$env:BIG2_REGRADE = $Net
if (-not (Test-Path "$repo\runs\p6_net\selfplay-bao2-h$Net.pknn")) { Write-Output "missing hour-$Net network"; exit 2 }
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
$s = "$repo\experiments\regrade_bao.py"
switch ($Stage) {
    'trees' { if ($Spares) { & $py $s trees --spares $Spares } else { & $py $s trees } }
    'spot' { & $py $s spot }
    'small' {
        if ($Net -eq '88') { & $py $s pool; exit $LASTEXITCODE }
        & $py $s review36
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $py $s review36-report
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
        & $py $s pool
    }
}
exit $LASTEXITCODE
