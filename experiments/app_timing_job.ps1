# Queue job (cpu lane, 1 thread): plan Task 45's timing of the app engine on 300 real
# decisions, natively and in Node WebAssembly. Inputs are frozen copies in -Dir (the
# native example `app_timing.exe`, the Node package `pkg`, `positions.json`), so a rebuild
# of the checkout cannot change a running job.
#   jobq.ps1 add -Lane cpu -Threads 1 -Script <this> -ScriptArgs "-Dir <runs\p6_app45>"
param([Parameter(Mandatory)][string]$Dir)
$ErrorActionPreference = 'Stop'
(Get-Process -Id $PID).ProcessorAffinity = [IntPtr]0xFFFF0
$env:Path = "$env:USERPROFILE\miniconda3\envs\big2;" + $env:Path
$repo = Split-Path $PSScriptRoot -Parent
$belief = Join-Path $repo 'models\big2-belief.pknn'
# Node budgets 200 / 500 / 1,000 ms = phone 600 / 1,500 / 3,000 ms (phone = 3 x Node, Task 39).
& (Join-Path $Dir 'app_timing.exe') run (Join-Path $Dir 'positions.json') (Join-Path $Dir 'native.json') $belief 200 500 1000
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& node (Join-Path $repo 'experiments\app_timing.mjs') (Join-Path $Dir 'pkg') (Join-Path $Dir 'positions.json') (Join-Path $Dir 'node.json') $belief 200 500 1000
exit $LASTEXITCODE
