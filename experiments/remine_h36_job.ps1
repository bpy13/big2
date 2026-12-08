# Queue job for plan Task 63: Task 42's decisions relabelled with the hour-36 network and the
# history-search grader of Task 62 (runs\p6_mistakes\decisions-<band>-h36.jsonl), then the
# per-band report (runs\p6_mistakes\report-h36.md, table-h36.json, also in the job log).
#   -Bands <a,b>: bands to label (default: all seven); -Stage label|report|all (default all)
# Resumes: a deal already in decisions-<band>-h36.jsonl is not graded again.
# Add with: powershell -NoProfile -File $env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1 add -Lane cpu -Label big2-63-<band> -Script <this file> -ScriptArgs "-Bands <band>"
# Imports big2 from THIS checkout (PYTHONPATH): do not rebuild python\big2\_core.pyd while it runs.
# Needs runs\p6_net\selfplay-h36.pknn and runs\p6_mistakes\decisions-<band>.jsonl (gitignored).
param(
    [string]$Bands = 'net-t4.34,easy,medium,hard,net-t1,expert,net',
    [ValidateSet('label', 'report', 'all')][string]$Stage = 'all'
)
$repo = Split-Path -Parent $PSScriptRoot
Set-Location $repo
$env:PYTHONPATH = "$repo\python"
$env:PYTHONIOENCODING = 'utf-8'
if (-not $env:HKQ_THREADS) { $env:HKQ_THREADS = '8' }
$py = "$env:USERPROFILE\miniconda3\envs\big2\python.exe"
if ($Stage -ne 'report') {
    & $py "$repo\experiments\remine_h36.py" label --bands $Bands
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
}
if ($Stage -ne 'label') {
    & $py "$repo\experiments\remine_h36.py" report
}
exit $LASTEXITCODE
