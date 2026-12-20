<#
.SYNOPSIS
    One-line Windows installer for SmallTide (Qwen4-35B-A3B-NVFP4).
.DESCRIPTION
    Detects your GPU (NVIDIA CUDA vs AMD Radeon RDNA 4), downloads the matching pre-built
    Windows release from GitHub Releases, probes GPU/VRAM/RAM to auto-generate an optimal
    .env.qwen4, downloads Qwen4-35B-A3B-NVFP4 + DFlash 2 if missing, and starts the server
    (packing experts_nvfp4.stide automatically on first launch).
.EXAMPLE
    irm https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-qwen4.ps1 | iex
#>
param(
    [string]$Dir = "",
    [string]$VramHeadroomGb = "",
    [switch]$NoServe,
    [switch]$Force,
    [switch]$SkipDFlash2
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Dir)) {
    $Dir = if ($env:SMALLTIDE_DIR) { $env:SMALLTIDE_DIR } else { Join-Path (Get-Location) "SmallTide" }
}
if ([string]::IsNullOrWhiteSpace($VramHeadroomGb) -and $env:SMALLTIDE_VRAM_HEADROOM_GB) {
    $VramHeadroomGb = $env:SMALLTIDE_VRAM_HEADROOM_GB.Trim()
}
if (-not $NoServe -and $env:SMALLTIDE_NO_SERVE -eq "1") {
    $NoServe = $true
}
if (-not $SkipDFlash2 -and $env:SMALLTIDE_SKIP_DFLASH2 -eq "1") {
    $SkipDFlash2 = $true
}

$Repo = "raspy135/SmallTide"

function Detect-GpuVendor {
    $pref = if ($env:SMALLTIDE_BACKEND) { $env:SMALLTIDE_BACKEND.Trim().ToLowerInvariant() } else { "auto" }
    if ($pref -in @("cuda", "nvidia")) { return "cuda" }
    if ($pref -in @("hip", "amd", "rocm")) { return "hip" }

    $names = @()
    try {
        $names = @(Get-CimInstance Win32_VideoController -ErrorAction SilentlyContinue | ForEach-Object { $_.Name })
    } catch {}

    foreach ($n in $names) {
        if ($n -match "(?i)NVIDIA|GeForce|RTX|Quadro|Tesla") { return "cuda" }
    }
    if (Get-Command nvidia-smi -ErrorAction SilentlyContinue) {
        try {
            & nvidia-smi -L 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) { return "cuda" }
        } catch {}
    }
    foreach ($n in $names) {
        if ($n -match "(?i)Radeon.*(9070|9060|R9700)|AMD") { return "hip" }
    }
    throw "No supported NVIDIA CUDA or AMD Radeon RDNA 4 GPU detected. Set `$env:SMALLTIDE_BACKEND='cuda' or 'hip' to override."
}

$vendor = Detect-GpuVendor
Write-Host "[install-qwen4] Detected GPU backend: $vendor"
Write-Host "[install-qwen4] Install directory   : $Dir"

$existingCli = Join-Path $Dir "smalltide-cli.exe"
$existingPs1 = Join-Path $Dir "smalltide.ps1"

if (-not ((Test-Path $existingCli) -and (Test-Path $existingPs1)) -or $Force) {
    Write-Host "[install-qwen4] Fetching latest release metadata from github.com/$Repo ..."
    $headers = @{ "User-Agent" = "SmallTide-Installer" }
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers $headers
    $tag = $release.tag_name
    $pattern = if ($vendor -eq "cuda") { "*windows*cuda*.zip" } else { "*windows*gfx1201*.zip" }
    $asset = $release.assets | Where-Object { $_.name -like $pattern } | Select-Object -First 1
    if (-not $asset) {
        throw "No Windows $vendor release asset matching '$pattern' found in release $tag. Check https://github.com/$Repo/releases"
    }

    $tmpZip = Join-Path ([System.IO.Path]::GetTempPath()) $asset.name
    Write-Host "[install-qwen4] Downloading $($asset.name) ($tag)..."
    $curl = Get-Command curl.exe -ErrorAction SilentlyContinue
    if ($curl) {
        & $curl.Source -fL --retry 3 --retry-delay 2 $asset.browser_download_url -o $tmpZip
        if ($LASTEXITCODE -ne 0) { throw "Download failed (exit $LASTEXITCODE)" }
    } else {
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $tmpZip -UseBasicParsing
    }

    $tmpExtract = Join-Path ([System.IO.Path]::GetTempPath()) ("smalltide_extract_" + [guid]::NewGuid().ToString("N"))
    New-Item -ItemType Directory -Force -Path $tmpExtract | Out-Null
    Expand-Archive -Path $tmpZip -DestinationPath $tmpExtract -Force

    # Unwrap single top-level directory if the archive contains one
    $entries = @(Get-ChildItem -Path $tmpExtract)
    $srcRoot = if ($entries.Count -eq 1 -and $entries[0].PSIsContainer) { $entries[0].FullName } else { $tmpExtract }

    New-Item -ItemType Directory -Force -Path $Dir | Out-Null
    Copy-Item -Path (Join-Path $srcRoot "*") -Destination $Dir -Recurse -Force
    Remove-Item -Path $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -Path $tmpZip -Force -ErrorAction SilentlyContinue
    Write-Host "[install-qwen4] Extracted $tag into $Dir"
} else {
    Write-Host "[install-qwen4] Existing SmallTide installation found in $Dir (pass -Force to update binaries)"
}

$setupArgs = @("setup-qwen4")
if (-not $NoServe) { $setupArgs += "--serve" }
if ($Force) { $setupArgs += "--force" }
if ($SkipDFlash2) { $setupArgs += "--skip-dflash2" }
if (-not [string]::IsNullOrWhiteSpace($VramHeadroomGb)) { $setupArgs += @("--vram-headroom-gb", $VramHeadroomGb.Trim()) }

Write-Host "[install-qwen4] Running SmallTide Qwen4 auto-setup..."
& (Join-Path $Dir "smalltide.ps1") @setupArgs
exit $LASTEXITCODE
