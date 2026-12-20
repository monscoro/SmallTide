# A/B bench: baseline (default: origin/main worktree) vs candidate (branch HEAD), Qwen4 server on 7606.
# Usage: .\run_ab.ps1 -Workload prose -First base|cand [-Greedy] [-Runs 7] [-Prefix abm]
# Expects: baseline binary in $BaseDir\target\release, candidate in .\target\release.
param(
    [Parameter(Mandatory = $true)][string]$Workload,
    [ValidateSet("base", "cand")][string]$First = "base",
    [string]$SeedSalt = "ab1",
    [switch]$Greedy,
    [int]$Runs = 0,
    [int]$Warmup = -1,
    [ValidateSet("base", "cand", "both")][string]$Only = "both",
    [string]$BaseDir = "C:\Users\krone\git\SmallTide-main-wt",
    [string]$Prefix = ""
)
$ErrorActionPreference = "Continue"
$Root = (Resolve-Path (Join-Path $PSScriptRoot "..\..")).Path
$BaseExe = Join-Path $BaseDir "target\release\smalltide-cli.exe"
$CandExe = Join-Path $Root "target\release\smalltide-cli.exe"
foreach ($e in @($BaseExe, $CandExe)) { if (-not (Test-Path $e)) { throw "missing binary: $e" } }
foreach ($v in @("SMALLTIDE_HIP_GRAPH","SMALLTIDE_QWEN4_SEGPROF","SMALLTIDE_PERF_STATS","SMALLTIDE_MOE_V4","SMALLTIDE_MOE_V3","SMALLTIDE_DOORBELL_PROF","SMALLTIDE_DRAFTER")) {
    Remove-Item "Env:$v" -ErrorAction SilentlyContinue
}

function Invoke-One([string]$Tag, [string]$Exe) {
    $outLog = Join-Path $Root "bench\rdna4\ab_server_${Workload}_${Tag}.log"
    $errLog = Join-Path $Root "bench\rdna4\ab_server_${Workload}_${Tag}_err.log"
    $p = Start-Process -FilePath $Exe -ArgumentList "serve", "-e", ".env.qwen4" -WorkingDirectory $Root `
        -RedirectStandardOutput $outLog -RedirectStandardError $errLog -PassThru -NoNewWindow
    try {
        $ready = $false
        $deadline = (Get-Date).AddSeconds(240)
        while ((Get-Date) -lt $deadline) {
            if ($p.HasExited) { break }
            try {
                $r = Invoke-WebRequest -Uri "http://127.0.0.1:7606/v1/models" -TimeoutSec 5 -UseBasicParsing
                if ($r.StatusCode -eq 200) { $ready = $true; break }
            } catch {}
            Start-Sleep -Seconds 3
        }
        if (-not $ready) { throw "server ($Tag) not ready; see $errLog" }
        $prefix = if ($Prefix) { $Prefix } elseif ($Runs -gt 0) { "ab7" } elseif ($Greedy) { "ab0" } else { "ab" }
        $json = "results\${prefix}_${Workload}_${Tag}.json"
        $extra = ""
        if ($Greedy) { $extra += " --temperature 0 --seed 42" }
        if ($Runs -gt 0) { $extra += " --runs $Runs" }
        if ($Warmup -ge 0) { $extra += " --warmup $Warmup" }
        cmd /c ".\smalltide.cmd bench --base http://127.0.0.1:7606 --workload $Workload --label $Tag --seed-salt $SeedSalt$extra --out $json"
        "=== $Workload $Tag ($LASTEXITCODE)"
    } finally {
        if (-not $p.HasExited) { Stop-Process -Id $p.Id -Force -ErrorAction SilentlyContinue; $p.WaitForExit(15000) | Out-Null }
        Start-Sleep -Seconds 3
    }
}

$order = if ($Only -ne "both") { @($Only) } elseif ($First -eq "base") { @("base", "cand") } else { @("cand", "base") }
foreach ($tag in $order) {
    Invoke-One $tag $(if ($tag -eq "base") { $BaseExe } else { $CandExe })
}
