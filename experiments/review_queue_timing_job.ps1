# Queue job: the review queue timed in Node WebAssembly on worker threads (plan Task 79;
# experiments/review_queue_timing.mjs), one setting at one thread count: 60 decisions (10 a
# band of cards left) and 10 whole deals of the fresh benchmark set.
#
#   wasm-pack build crates/app-api --target nodejs --release --out-dir runs\t79\pkg-simd
#     (with RUSTFLAGS="-C target-feature=+simd128" and CARGO_TARGET_DIR=target\wasm-simd)
#   jobq.ps1 add -Lane cpu -Threads <workers + 1> -Label big2-t79-time -Script experiments\review_queue_timing_job.ps1 `
#       -ScriptArgs "-Pkg '<repo>\runs\t79\pkg-simd' -Workers 6 -Options 'hands=256,chains=12,spacing=32,carry=false' -Out '<repo>\runs\t79\time\c32-6'"
#
# Writes <Out>-decisions.json and <Out>-deals.json. Node runs from the big2 conda env.
param([string]$Pkg = '', [int]$Workers = 6, [string]$Options = '', [string]$Out = '', [int]$Deals = 10)
. "$env:USERPROFILE/OneDrive/Documents/workspace/repo/.claude/job-queue/job-prelude.ps1"
$repo = Split-Path $PSScriptRoot -Parent
if (-not $Pkg -or -not (Test-Path $Pkg)) { throw "missing: '$Pkg'" }
if (-not $Options -or -not $Out) { throw 'missing: -Options or -Out' }
$node = "$env:USERPROFILE\miniconda3\envs\big2\node.exe"
$null = New-Item -ItemType Directory -Force (Split-Path $Out -Parent)
$script = Join-Path $repo 'experiments\review_queue_timing.mjs'
$positions = Join-Path $repo 'runs\range_ev_fresh\positions.jsonl'
$ErrorActionPreference = 'Continue'
foreach ($mode in 'decisions', 'deals') {
    $count = if ($mode -eq 'deals') { $Deals } else { 10 }
    & $node $script $Pkg $Workers $Options $mode $positions "$Out-$mode.json" $count 2>&1 | ForEach-Object { "$_" }
    if ($LASTEXITCODE) { exit $LASTEXITCODE }
}
exit 0
