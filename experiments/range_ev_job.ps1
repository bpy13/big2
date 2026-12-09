# Queue job: the range-EV check of the app hint (docs/study-results/2026-12-10-hint-ev-range-check.md).
#
#   cargo build --release -p big2-evcheck
#   mkdir runs\range_ev; copy target\release\range-ev.exe runs\range_ev\
#   jobq.ps1 add -Lane cpu -Threads 2 -Label big2-range-ev -Script <this file>
#
# Runs the frozen copy runs\range_ev\range-ev.exe (a rebuild of the checkout cannot change a
# running job). Every step appends to its file and skips the positions already in it, so the
# job carries on where it stopped when it is added again. Steps:
#   1. positions.jsonl   84 decisions for each of the 12 cells (6 stages x leading/following)
#   2. stated.jsonl      the app's hint and every move's value from the same search
#   3. bench-main.jsonl  the benchmark, 1,024 layouts a position
#   4. bench-rerun.jsonl the same with another seed, 15 positions a cell
#      bench-random.jsonl the walk from a random layout (burn-in 8,192 steps), same positions
#        where the main run walked
#      bench-walk.jsonl  the walk where the main run listed every layout (all such positions)
#   5. tables.md         experiments/range_ev_report.py
param([int]$PerCell = 84, [int]$Seed = 20261210, [int]$Layouts = 1024, [int]$Thin = 64,
      [int]$CheckPerCell = 15, [string]$Dir = '')
$threads = if ($env:HKQ_THREADS) { [int]$env:HKQ_THREADS } else { 2 }
# Runs a program and ends the job with a failure when it fails (its own messages go to the job's log).
function Invoke-Native {
    $program = $args[0]
    $rest = @($args | Select-Object -Skip 1)
    & $program @rest
    if ($LASTEXITCODE -ne 0) { Write-Output "failed ($LASTEXITCODE): $rest"; exit 1 }
}
$repo = Split-Path $PSScriptRoot -Parent
if (-not $Dir) { $Dir = Join-Path $repo 'runs\range_ev' }
$exe = Join-Path $Dir 'range-ev.exe'
$belief = Join-Path $repo 'models\big2-belief.pknn'
$pos = Join-Path $Dir 'positions.jsonl'
$check = Join-Path $Dir 'positions-check.jsonl'
$stated = Join-Path $Dir 'stated.jsonl'
$common = @("--layouts", $Layouts, "--thin", $Thin, "--open-hand", 12, "--threads", $threads)

if (-not (Test-Path $pos)) { Invoke-Native $exe positions $PerCell $Seed $pos }
Invoke-Native $exe subset $pos $CheckPerCell $check
Invoke-Native $exe stated $pos $belief $stated
Invoke-Native $exe bench $pos $stated (Join-Path $Dir 'bench-main.jsonl') --seed 1 @common
Invoke-Native $exe bench $check $stated (Join-Path $Dir 'bench-rerun.jsonl') --seed 2 @common
Invoke-Native $exe bench $check $stated (Join-Path $Dir 'bench-random.jsonl') --seed 3 --mode random-start --burn 8192 --only unlisted @common
Invoke-Native $exe bench $pos $stated (Join-Path $Dir 'bench-walk.jsonl') --seed 4 --mode walk --only listed @common
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
& $py (Join-Path $repo 'experiments\range_ev_report.py') $Dir | Out-File -Encoding utf8 (Join-Path $Dir 'tables.md')
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
exit 0
