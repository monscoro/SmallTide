<#
.SYNOPSIS
    Builds a self-contained Windows GitHub Release zip for SmallTide (no Rust, CUDA Toolkit, or ROCm SDK needed by end users).

.EXAMPLE
    .\scripts\package-release.ps1 -Backend cuda
    .\scripts\package-release.ps1 -Backend hip
    .\scripts\package-release.ps1 -Backend cuda -SkipBuild
#>
[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$NoProbe,
    # Target release flavor: "cuda" (NVIDIA RTX 30/40/50 & RTX PRO) or "hip" (AMD RDNA 4).
    [ValidateSet("cuda", "hip")]
    [string]$Backend = "cuda",
    # AMD HIP kernel builds to embed (used when -Backend hip).
    [string]$Arch = "gfx1201,gfx1200",
    # NVIDIA CUDA kernel builds to embed (used when -Backend cuda).
    [string]$CudaArch = "sm_120,sm_89,sm_86,sm_80",
    [string]$TargetDir = ""
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
$repoRoot = Split-Path -Parent $PSScriptRoot
Push-Location $repoRoot

try {
    $version = (Get-Content (Join-Path $repoRoot "VERSION") -Raw).Trim()
    if ([string]::IsNullOrWhiteSpace($version)) {
        throw "VERSION file is empty."
    }

    $cargoArgs = @("build", "--release", "-p", "smalltide-cli")
    if (-not [string]::IsNullOrWhiteSpace($TargetDir)) {
        $cargoArgs += @("--target-dir", $TargetDir)
    }

    if (-not $SkipBuild) {
        if ($Backend -eq "cuda") {
            Write-Host "[package] Building CUDA release binary for $CudaArch ..."
            $env:SMALLTIDE_CUDA_ARCH = $CudaArch
        } else {
            Write-Host "[package] Building HIP release binary for $Arch ..."
            $env:SMALLTIDE_HIP_ARCH = $Arch
        }
        & cargo @cargoArgs
        if ($LASTEXITCODE -ne 0) {
            throw "cargo build --release failed (exit $LASTEXITCODE). If smalltide-cli.exe is currently running, stop the server first, pass -TargetDir target\pkg-build, or pass -SkipBuild."
        }
    }

    $baseTarget = if ([string]::IsNullOrWhiteSpace($TargetDir)) { Join-Path $repoRoot "target" } elseif ([System.IO.Path]::IsPathRooted($TargetDir)) { $TargetDir } else { Join-Path $repoRoot $TargetDir }
    $exePath = Join-Path $baseTarget "release\smalltide-cli.exe"
    if (-not (Test-Path $exePath)) {
        throw "Release binary not found at $exePath"
    }

    if (-not $NoProbe) {
        if ($Backend -eq "cuda") {
            Write-Host "[package] Verifying embedded .cubin kernels via probe..."
            $probeOut = & $exePath probe 2>&1
            if ($LASTEXITCODE -ne 0) {
                throw "smalltide-cli.exe probe failed:`n$($probeOut -join "`n")"
            }
            $cubinLine = $probeOut | Where-Object { $_ -match "Embedded CUBIN\s*:\s*sm_\d+" }
            if (-not $cubinLine) {
                throw "Embedded CUBIN is missing or 0 bytes! Rebuild with NVIDIA CUDA Toolkit (nvcc) installed before releasing."
            }
            Write-Host "[package] $cubinLine"
        } else {
            Write-Host "[package] Verifying embedded .hsaco kernels via probe..."
            $probeOut = & $exePath probe 2>&1
            if ($LASTEXITCODE -ne 0) {
                throw "smalltide-cli.exe probe failed:`n$($probeOut -join "`n")"
            }
            $hsacoLine = $probeOut | Where-Object { $_ -match "Embedded HSACO\s*:\s*(\d+)\s*bytes" }
            if (-not $hsacoLine -or ([int]$Matches[1] -le 0)) {
                throw "Embedded HSACO is 0 bytes! Rebuild with AMD ROCm HIP SDK (hipcc) installed before releasing."
            }
            Write-Host "[package] $hsacoLine"
        }
    }

    $pkgTag = if ($Backend -eq "cuda") { "cuda" } else { ($Arch -split ",")[0].Trim() }
    $pkgName = "smalltide-v$version-windows-x64-$pkgTag"
    $distDir = Join-Path $repoRoot "dist"
    $stageDir = Join-Path $distDir $pkgName
    $zipPath = Join-Path $distDir "$pkgName.zip"
    $shaPath = "$zipPath.sha256"

    if (Test-Path $stageDir) { Remove-Item -Recurse -Force $stageDir }
    if (Test-Path $zipPath)  { Remove-Item -Force $zipPath }
    if (Test-Path $shaPath)  { Remove-Item -Force $shaPath }

    New-Item -ItemType Directory -Force -Path $stageDir | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "scripts") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "profiles") | Out-Null
    New-Item -ItemType Directory -Force -Path (Join-Path $stageDir "bench") | Out-Null

    # Core binary (self-contained, with embedded CUDA cubins and/or HIP hsaco kernels)
    Copy-Item $exePath (Join-Path $stageDir "smalltide-cli.exe")

    # Launcher, config templates, docs & license
    foreach ($f in @(
        "smalltide.cmd",
        "smalltide.ps1",
        ".env.inkling2.cuda-16gb-headless.example",
        ".env.inkling2.cuda-16gb-monitor.example",
        ".env.inkling2.cuda-24gb.example",
        ".env.inkling2.rtx-5090.example",
        ".env.inkling2.rtx-pro-6000.example",
        ".env.inkling2.dgx-spark.example",
        ".env.inkling2.headless.example",
        ".env.inkling2.monitor.example",
        ".env.qwen4.cuda-16gb-headless.example",
        ".env.qwen4.cuda-16gb-monitor.example",
        ".env.qwen4.cuda-24gb.example",
        ".env.qwen4.rtx-5090.example",
        ".env.qwen4.rtx-pro-6000.example",
        ".env.qwen4.dgx-spark.example",
        ".env.qwen4.headless.example",
        ".env.qwen4.monitor.example",
        ".env.nemochonk.16gb-headless.example",
        ".env.nemochonk.16gb-monitor.example",
        ".env.nemochonk.24gb.example",
        ".env.nemochonk.32gb.example",
        ".env.nemochonk.rtx-pro-6000.example",
        ".env.nemochonk.dgx-spark.example",
        ".env.nemochonk.full.example",
        "README.md",
        "LICENSE",
        "LIMITATIONS.md",
        "CREDITS.md",
        "VERSION"
    )) {
        $src = Join-Path $repoRoot $f
        if (-not (Test-Path $src)) { throw "Missing required release file: $f" }
        Copy-Item $src (Join-Path $stageDir $f)
    }

    # Resumable model downloaders (zero external dependencies, uses Windows curl.exe)
    Copy-Item (Join-Path $repoRoot "scripts\download_inkling2.ps1") (Join-Path $stageDir "scripts\download_inkling2.ps1")
    Copy-Item (Join-Path $repoRoot "scripts\download_qwen4.ps1") (Join-Path $stageDir "scripts\download_qwen4.ps1")
    Copy-Item (Join-Path $repoRoot "scripts\download_nemochonk.ps1") (Join-Path $stageDir "scripts\download_nemochonk.ps1")

    # Fresh-start aggregate routing priors (floats only, no user data)
    Copy-Item (Join-Path $repoRoot "profiles\inkling2-mini-priors.json") (Join-Path $stageDir "profiles\inkling2-mini-priors.json")
    Copy-Item (Join-Path $repoRoot "profiles\nemochonk-nano-priors.json") (Join-Path $stageDir "profiles\nemochonk-nano-priors.json")
    $qwen4Priors = Join-Path $repoRoot "profiles\qwen4-35b-a3b-priors.json"
    if (Test-Path $qwen4Priors) {
        Copy-Item $qwen4Priors (Join-Path $stageDir "profiles\qwen4-35b-a3b-priors.json")
    }

    # Benchmark harness
    Copy-Item (Join-Path $repoRoot "bench\bench.py") (Join-Path $stageDir "bench\bench.py")
    Copy-Item (Join-Path $repoRoot "bench\edit_source.py.txt") (Join-Path $stageDir "bench\edit_source.py.txt")

    Write-Host "[package] Creating $zipPath ..."
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::CreateFromDirectory(
        $stageDir,
        $zipPath,
        [System.IO.Compression.CompressionLevel]::Optimal,
        $true
    )

    $hash = (Get-FileHash -Algorithm SHA256 $zipPath).Hash.ToLowerInvariant()
    "$hash  $pkgName.zip" | Set-Content -Encoding Ascii $shaPath

    $sizeMb = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
    Write-Host ""
    Write-Host "[package] Release bundle ready!"
    Write-Host "  Archive : $zipPath ($sizeMb MB)"
    Write-Host "  SHA256  : $hash"
    Write-Host "  Staging : $stageDir"
} finally {
    Pop-Location
}
