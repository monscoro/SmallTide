# Alternating E2E A/B for HIP feature flags on Qwen4 (gfx1200).
# Usage: .\run_e2e_ab.ps1 -EnvName SMALLTIDE_HIP_GRAPH -Tokens 192 -Runs 2
# Builds nothing; expects target\release\smalltide-cli.exe (SMALLTIDE_HIP_ARCH=gfx1200).
param(
    [string]$EnvName = "SMALLTIDE_HIP_GRAPH",
    [int]$Tokens = 192,
    [int]$Runs = 2,
    [string]$Prompt = "Die Hauptstadt von Frankreich ist"
)
$ErrorActionPreference = "Continue"
$exe = "target\release\smalltide-cli.exe"
if (-not (Test-Path $exe)) { throw "missing $exe - build release first (see docs/rdna4/benchmark-methodology.md)" }
foreach ($i in 1..$Runs) {
    foreach ($v in @("0", "1")) {
        Set-Item -Path "Env:$EnvName" -Value $v
        $env:SMALLTIDE_DRAFTER = "none"
        $log = "bench\rdna4\ab_${EnvName}_${v}_$i.log"
        cmd /c "$exe run -e .env.qwen4 -p `"$Prompt`" -n $Tokens --temp 0 > $log 2>&1"
        "=== $EnvName=$v run $i"
        Get-Content $log | Select-String "Decode:|auto graphs"
    }
}
