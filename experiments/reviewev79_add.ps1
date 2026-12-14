# Queues plan Task 79's scoring runs: the review in pieces (12 chains, the background
# queue's cut) at each setting, on both benchmark sets (crates/evcheck/src/bin/reviewev.rs,
# --pieces / --carry). Outputs runs\evgap\<set>\rev79-<name>.jsonl, scored with the study's
# scorer (docs/study-results/2026-12-13-review-ev.md, "Workers' note: Task 79").
#
#   cargo build --release -p big2-evcheck --bin reviewev
#   copy target\release\reviewev.exe runs\evgap\reviewev79.exe
#   powershell -File experiments\reviewev79_add.ps1 [-Only k16,c32] [-Threads 8]
param([string[]]$Only = @(), [int]$Threads = 8)
# -Only takes names comma-separated (one string when run with -File).
$Only = @($Only | ForEach-Object { $_ -split ',' } | Where-Object { $_ })
$repo = Split-Path $PSScriptRoot -Parent
$jobq = "$env:USERPROFILE\OneDrive\Documents\workspace\repo\.claude\job-queue\jobq.ps1"
$exe = Join-Path $repo 'runs\evgap\reviewev79.exe'
if (-not (Test-Path $exe)) { throw "missing $exe" }
# name -> reviewev flags (no quotes: Windows PowerShell drops them on the way to the exe).
$settings = [ordered]@{
    'c32'  = '--pieces --chains 12 --spacing 32'
    'c16b' = '--pieces --chains 12 --spacing 16 --burn-in 256'
    'k32'  = '--carry 2 --chains 12 --spacing 32'
    'k16'  = '--carry 2 --chains 12 --spacing 16'
    'k8'   = '--carry 2 --chains 12 --spacing 8'
}
$sets = [ordered]@{ 'fix' = 'runs\range_ev_fix'; 'fresh' = 'runs\range_ev_fresh' }
foreach ($name in $settings.Keys) {
    if ($Only.Count -and $Only -notcontains $name) { continue }
    foreach ($set in $sets.Keys) {
        $dir = Join-Path $repo $sets[$set]
        $out = Join-Path $repo "runs\evgap\$set\rev79-$name.jsonl"
        $sargs = "-Exe '$exe' -Dir '$dir' -Out '$out' -Extra '$($settings[$name])'"
        & powershell -NoProfile -File $jobq add -Lane cpu -Threads $Threads -Label "big2-rev79-$name-$set" `
            -Script (Join-Path $repo 'experiments\reviewev_job.ps1') -ScriptArgs $sargs
    }
}
