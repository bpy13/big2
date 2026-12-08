# Queue job for plan Task 65: Task 59's self-play, forked at hour 40.5 and trained under
# The owner's rules of 2026-12-01 (any card legal, 包 "duty" where the offender pays the winner
# everything, A-2-3-4-5 the top straight: docs/rules/big2.md §3.1, §5, §7.3), in
# runs\selfplay_bao2. (runs\selfplay_bao_v1-forced-duty: job 512's 38 minutes under the first
# spec, cancelled; kept aside, not used.)
#   -Stage train -Hours <N> (gpu lane): trains runs\selfplay_bao2 up to hour N (4-hour jobs)
#   -Stage h2h -Hours <N> [-Against 40,44] [-Lineups ABAB] [-Deals 2000] (cpu lane): hour N
#                against older hours, networks only, under 包; hours <= 40 are the old-rules run's
#   -Stage eval -Hours <N> (cpu lane): hour N (and r3) vs `expert` (ISMCTS-10,000) under 包
# Set up once (done 2026-12-01): runs\selfplay_bao2\latest.pt and choice.json copied from
# runs\selfplay_luck (latest.pt = 2,430 minutes, the newest state when job 474 was cancelled).
# Imports big2 from runs\p6_bao\site2: a separate build of commit 028314d (maturin build -o
# runs\p6_bao\wheel2, unpacked there), so rebuilding this checkout's _core never touches a
# running job.
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane <lane> -Script <this file> -ScriptArgs "-Stage <stage> -Hours <N>" [-After '<ids>']
param(
    [Parameter(Mandatory = $true)][ValidateSet('train', 'eval', 'h2h')][string]$Stage,
    [int]$Hours = 0,
    [string]$Against = '',
    [string]$Lineups = '',
    [int]$Deals = 0,
    [int]$Threads = 0
)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\runs\p6_bao\site2"
if (-not (Test-Path "$env:PYTHONPATH\big2\_core.pyd")) { Write-Output "missing $env:PYTHONPATH"; exit 2 }
$env:PYTHONIOENCODING = 'utf-8'
$env:BIG2_LUCK_RUN = 'selfplay_bao2'
$env:BIG2_LUCK_RULES = '{"last_card_duty": false, "liability": "duty"}'
$env:BIG2_LUCK_BASE_HOUR = '40'
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
if ($Threads -gt 0) { $env:HKQ_THREADS = "$Threads" }
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
$script = "$repo\experiments\selfplay_luck.py"
switch ($Stage) {
    'train' { & $py $script train --until-hours $Hours }
    'h2h' {
        $a = @('h2h', '--hour', $Hours)
        if ($Against) { $a += '--against'; $a += ($Against -split '[,; ]+' | Where-Object { $_ }) }
        if ($Lineups) { $a += '--lineups'; $a += ($Lineups -split '[,; ]+' | Where-Object { $_ }) }
        if ($Deals -gt 0) { $a += '--deals'; $a += $Deals }
        & $py $script @a
    }
    'eval' { & $py $script eval --hour $Hours }
}
exit $LASTEXITCODE
