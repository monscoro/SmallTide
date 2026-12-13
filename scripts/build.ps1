<#
.SYNOPSIS
    Build SmallTide (smalltide-cli.exe) cleanly on Windows.

.DESCRIPTION
    Locates cargo.exe (including %USERPROFILE%\.cargo\bin), optionally stops any
    running smalltide-cli.exe that would lock the output binary, runs tests if
    requested, builds smalltide-cli.exe, and can relaunch the server right away.

.EXAMPLE
    .\scripts\build.ps1
    .\scripts\build.ps1 -Test
    .\scripts\build.ps1 -Stop -Serve
    .\scripts\build.ps1 -Offline -Test
#>
param(
    [switch]$Test,
    [switch]$Offline,
    [switch]$DebugBuild,
    [switch]$Stop,
    [switch]$Serve,
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$CargoArgs = @()
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot

function Find-Cargo {
    $cmd = Get-Command cargo -ErrorAction SilentlyContinue
    if ($cmd) { return $cmd.Source }
    $fallback = Join-Path $env:USERPROFILE ".cargo\bin\cargo.exe"
    if (Test-Path $fallback) { return $fallback }
    throw "cargo.exe not found on PATH or at $fallback. Install Rust from https://rustup.rs"
}

function Ensure-MsvcEnv {
    # ROCm's clang/hipcc on Windows needs MSVC C++ stdlib headers (e.g. cmath/cstdlib).
    # If the VS dev environment isn't active, try to load vcvars64.bat automatically.
    if ($env:VCToolsInstallDir -or (Get-Command cl.exe -ErrorAction SilentlyContinue)) {
        return
    }

    $vcvars = $null
    $vswhere = Join-Path ${env:ProgramFiles(x86)} "Microsoft Visual Studio\Installer\vswhere.exe"
    if (Test-Path $vswhere) {
        $vsPath = & $vswhere -products * -requires Microsoft.VisualStudio.Component.VC.Tools.x86.x64 -property installationPath -latest 2>$null | Select-Object -First 1
        if ($vsPath) {
            $candidate = Join-Path $vsPath "VC\Auxiliary\Build\vcvars64.bat"
            if (Test-Path $candidate) { $vcvars = $candidate }
        }
    }
    if (-not $vcvars) {
        foreach ($candidate in @(
            "C:\Program Files (x86)\Microsoft Visual Studio\2022\BuildTools\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files\Microsoft Visual Studio\2022\Enterprise\VC\Auxiliary\Build\vcvars64.bat",
            "C:\Program Files (x86)\Microsoft Visual Studio\2019\BuildTools\VC\Auxiliary\Build\vcvars64.bat"
        )) {
            if (Test-Path $candidate) { $vcvars = $candidate; break }
        }
    }
    if (-not $vcvars) { return }

    Write-Host "[build] Loading MSVC environment (needed for ROCm/HIP on Windows): $vcvars" -ForegroundColor Cyan
    $tmpCmd = Join-Path $env:TEMP "smalltide-vcvars-$PID.cmd"
    Set-Content -Path $tmpCmd -Encoding Ascii -Value "@echo off`r`ncall `"$vcvars`" >nul 2>&1`r`nset"
    $output = & cmd.exe /c $tmpCmd
    Remove-Item $tmpCmd -ErrorAction SilentlyContinue
    foreach ($line in $output) {
        if ($line -match '^([^=]+)=(.*)$') {
            [System.Environment]::SetEnvironmentVariable($matches[1], $matches[2], 'Process')
        }
    }
}

$cargo = Find-Cargo
Ensure-MsvcEnv
$profileArgs = @()
if (-not $DebugBuild) { $profileArgs = @("--release") }
$offlineArgs = @()
if ($Offline) { $offlineArgs = @("--offline") }
$profileDir = if ($DebugBuild) { "debug" } else { "release" }
$exePath = Join-Path $Root "target\$profileDir\smalltide-cli.exe"

Push-Location $Root
try {
    if ($Test) {
        Write-Host "[build] Running workspace tests..." -ForegroundColor Cyan
        & $cargo test @offlineArgs @profileArgs --workspace
        if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
    }

    # Check if a running smalltide-cli.exe locks the target binary
    $running = @(Get-Process -Name "smalltide-cli" -ErrorAction SilentlyContinue)
    if ($running.Count -gt 0) {
        if ($Stop -or $Serve) {
            Write-Host "[build] Stopping $($running.Count) running smalltide-cli process(es)..." -ForegroundColor Yellow
            $running | Stop-Process -Force
            Start-Sleep -Milliseconds 400
        } else {
            Write-Warning "smalltide-cli.exe is currently running (PID $($running.Id -join ', ')) and may lock $exePath. Re-run with -Stop (or -Serve) to stop it automatically."
        }
    }

    $t0 = Get-Date
    Write-Host "[build] Building smalltide-cli ($profileDir)..." -ForegroundColor Cyan
    & $cargo build @offlineArgs @profileArgs -p smalltide-cli @CargoArgs
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    $elapsed = ((Get-Date) - $t0).TotalSeconds
    $sizeMb = if (Test-Path $exePath) { [math]::Round((Get-Item $exePath).Length / 1MB, 2) } else { 0 }
    Write-Host ("[build] Ready: {0} ({1} MB) in {2:F2}s" -f $exePath, $sizeMb, $elapsed) -ForegroundColor Green

    # Keep the repo-root binary in sync: Resolve-SmallTideExe checks
    # .\smalltide-cli.exe (release layout), so copying here avoids leaving a
    # stale pre-built binary at the root after a rebuild.
    if (-not $DebugBuild) {
        $rootExe = Join-Path $Root "smalltide-cli.exe"
        try {
            Copy-Item $exePath $rootExe -Force
            Write-Host "[build] Copied fresh binary to $rootExe" -ForegroundColor Cyan
        } catch {
            Write-Warning "Could not copy fresh binary to $rootExe (server still running and locking it?): $($_.Exception.Message) Re-run with -Stop to stop a running server first."
        }
    }

    if ($Serve) {
        Write-Host "[build] Starting smalltide-cli serve..." -ForegroundColor Cyan
        & $exePath serve
        exit $LASTEXITCODE
    }
} finally {
    Pop-Location
}
