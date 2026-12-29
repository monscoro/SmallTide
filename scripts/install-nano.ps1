<#
.SYNOPSIS
    One-line Windows installer for SmallTide (Mistral 5 Nano, NemoChonk-Nano-95B-A7B-Preview).
.DESCRIPTION
    Detects your GPU (NVIDIA CUDA vs AMD Radeon RDNA 4), downloads the matching pre-built
    Windows release from GitHub Releases, probes GPU/VRAM/RAM to auto-generate an optimal
    .env.nemochonk, downloads Mistral 5 Nano if missing (~63 GB), packs experts_mxfp4.stide
    (~46 GiB) once, and starts the server. Plan ~115 GB of free disk space.
.EXAMPLE
    irm https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-nano.ps1 | iex
#>
param(
    [string]$Dir = "",
    [string]$ModelDir = "",
    [string]$VramHeadroomGb = "",
    [switch]$NoServe,
    [switch]$Force
)

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($Dir)) {
    $Dir = if ($env:SMALLTIDE_DIR) { $env:SMALLTIDE_DIR } else { Join-Path (Get-Location) "SmallTide" }
}
if ([string]::IsNullOrWhiteSpace($ModelDir) -and $env:SMALLTIDE_NANO_MODEL_DIR) {
    $ModelDir = $env:SMALLTIDE_NANO_MODEL_DIR
}
if ([string]::IsNullOrWhiteSpace($VramHeadroomGb) -and $env:SMALLTIDE_VRAM_HEADROOM_GB) {
    $VramHeadroomGb = $env:SMALLTIDE_VRAM_HEADROOM_GB.Trim()
}
if (-not $NoServe -and $env:SMALLTIDE_NO_SERVE -eq "1") {
    $NoServe = $true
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

# True when the SmallTide folder's launcher knows the setup-nano command (releases before
# Mistral 5 Nano support do not).
function Test-NanoSupport {
    param([string]$Folder)
    $ps1 = Join-Path $Folder "smalltide.ps1"
    return (Test-Path $ps1) -and (Select-String -Path $ps1 -Pattern '"setup-nano"' -SimpleMatch -Quiet)
}

$vendor = Detect-GpuVendor
Write-Host "[install-nano] Detected GPU backend: $vendor"
Write-Host "[install-nano] Install directory   : $Dir"

$existingCli = Join-Path $Dir "smalltide-cli.exe"
$existingPs1 = Join-Path $Dir "smalltide.ps1"
$haveInstall = (Test-Path $existingCli) -and (Test-Path $existingPs1)
$needBinaries = $Force -or -not $haveInstall
if ($haveInstall -and -not $Force -and -not (Test-NanoSupport $Dir)) {
    Write-Host "[install-nano] Existing SmallTide in $Dir predates Mistral 5 Nano support; updating binaries..."
    $needBinaries = $true
}

if ($needBinaries) {
    Write-Host "[install-nano] Fetching latest release metadata from github.com/$Repo ..."
    $headers = @{ "User-Agent" = "SmallTide-Installer" }
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/$Repo/releases/latest" -Headers $headers
    $tag = $release.tag_name
    $pattern = if ($vendor -eq "cuda") { "*windows*cuda*.zip" } else { "*windows*gfx1201*.zip" }
    $asset = $release.assets | Where-Object { $_.name -like $pattern } | Select-Object -First 1
    if (-not $asset) {
        throw "No Windows $vendor release asset matching '$pattern' found in release $tag. Check https://github.com/$Repo/releases"
    }

    $tmpZip = Join-Path ([System.IO.Path]::GetTempPath()) $asset.name
    Write-Host "[install-nano] Downloading $($asset.name) ($tag)..."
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

    if (-not (Test-NanoSupport $srcRoot)) {
        Remove-Item -Path $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue
        Remove-Item -Path $tmpZip -Force -ErrorAction SilentlyContinue
        throw "The latest SmallTide release ($tag) does not include Mistral 5 Nano support yet. Watch https://github.com/$Repo/releases for the next release, or build from source (git clone, then .\smalltide.cmd build and .\smalltide.cmd setup-nano --serve)."
    }

    New-Item -ItemType Directory -Force -Path $Dir | Out-Null
    Copy-Item -Path (Join-Path $srcRoot "*") -Destination $Dir -Recurse -Force
    Remove-Item -Path $tmpExtract -Recurse -Force -ErrorAction SilentlyContinue
    Remove-Item -Path $tmpZip -Force -ErrorAction SilentlyContinue
    Write-Host "[install-nano] Extracted $tag into $Dir"
} else {
    Write-Host "[install-nano] Existing SmallTide installation found in $Dir (pass -Force to update binaries)"
}

$setupArgs = @("setup-nano")
if (-not $NoServe) { $setupArgs += "--serve" }
if ($Force) { $setupArgs += "--force" }
if ($ModelDir -ne "") { $setupArgs += @("--model-dir", $ModelDir) }
if (-not [string]::IsNullOrWhiteSpace($VramHeadroomGb)) { $setupArgs += @("--vram-headroom-gb", $VramHeadroomGb.Trim()) }

Write-Host "[install-nano] Running SmallTide Mistral 5 Nano auto-setup..."
& (Join-Path $Dir "smalltide.ps1") @setupArgs
exit $LASTEXITCODE
