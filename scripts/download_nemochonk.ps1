[CmdletBinding()]
param(
    [string]$OutDir = "",
    [string]$Repo = "",
    [string]$HfToken = "",
    [int]$Parallel = 4
)
# Resumable Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) download for Windows.
# Same conventions as download_qwen4.ps1 / download_nemochonk.sh: curl.exe only, optional HF token,
# parallel shards, and the whole batch re-run on failure (every file resumes where it stopped).
#
#   HF_TOKEN                     optional, for higher Hugging Face rate limits and faster downloads
#   SMALLTIDE_NEMOCHONK_HF_REPO  Hugging Face repo (default: mistralai/NemoChonk-Nano-95B-A7B-Preview)
#   SMALLTIDE_MODEL_DIR          default output directory (relative to the SmallTide folder)
#   SMALLTIDE_DOWNLOAD_ATTEMPTS  how many times to re-run the batch before giving up (default 10)
#
# After downloading, pack the MXFP4 experts once: smalltide-cli pack-nemochonk <out-dir>
# Keep the consolidated-*.safetensors shards: the dense weights are loaded from them at runtime.

$ErrorActionPreference = "Stop"

if ([string]::IsNullOrWhiteSpace($HfToken)) {
    if ($env:HF_TOKEN) {
        $HfToken = $env:HF_TOKEN
    } elseif ($env:HUGGING_FACE_HUB_TOKEN) {
        $HfToken = $env:HUGGING_FACE_HUB_TOKEN
    }
}
$HfToken = $HfToken.Trim()
if ($Parallel -lt 1) { $Parallel = 1 }

if ([string]::IsNullOrWhiteSpace($Repo)) {
    $Repo = if ($env:SMALLTIDE_NEMOCHONK_HF_REPO) { $env:SMALLTIDE_NEMOCHONK_HF_REPO } else { "mistralai/NemoChonk-Nano-95B-A7B-Preview" }
}
$leaf = ($Repo -split "/")[-1]

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = if ($env:SMALLTIDE_MODEL_DIR) { $env:SMALLTIDE_MODEL_DIR } else { "models\NemoChonk-Nano-95B-A7B-Preview" }
}
if (-not [System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir = Join-Path $repoRoot $OutDir
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curlCmd) {
    throw "curl.exe was not found on PATH (built into Windows 10/11)."
}
# --retry-all-errors needs curl 7.71+; older Windows 10 builds ship an older curl.exe.
$retryAll = ((& $curlCmd.Source --help all 2>$null) -join "`n") -match "--retry-all-errors"

$base = "https://huggingface.co/$Repo/resolve/main"
$files = @(
    "params.json",
    "tekken.json",
    "consolidated.safetensors.index.json",
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors"
)

$tokenSafe = $HfToken -replace '\\', '\\' -replace '"', '\"'

function Get-CurlConfig {
    param([hashtable]$Item, [string]$AuthToken)
    $urlSafe = $Item.Url -replace '"', '\"'
    $outSafe = ($Item.Out -replace '\\', '/') -replace '"', '\"'
    $lines = @(
        "url = `"$urlSafe`"",
        "output = `"$outSafe`"",
        "location",
        "fail",
        "continue-at = -",
        "retry = 5",
        "retry-delay = 5"
    )
    if ($retryAll) { $lines += "retry-all-errors" }
    if ($AuthToken -ne "") { $lines += "header = `"Authorization: Bearer $AuthToken`"" }
    return $lines
}

function Invoke-CurlBatch {
    param([array]$Items, [int]$MaxParallel, [string]$AuthToken)
    if ($MaxParallel -gt 1 -and $Items.Count -gt 1) {
        $lines = New-Object System.Collections.Generic.List[string]
        for ($i = 0; $i -lt $Items.Count; $i++) {
            if ($i -gt 0) { $lines.Add("next") }
            foreach ($l in (Get-CurlConfig -Item $Items[$i] -AuthToken $AuthToken)) { $lines.Add($l) }
        }
        ($lines -join "`n") | & $curlCmd.Source -Z --parallel-max $MaxParallel -K -
        return $LASTEXITCODE
    }
    foreach ($it in $Items) {
        Write-Host "[Download] $($it.Name) -> $($it.Out)"
        ((Get-CurlConfig -Item $it -AuthToken $AuthToken) -join "`n") | & $curlCmd.Source -K -
        if ($LASTEXITCODE -ne 0) { return $LASTEXITCODE }
    }
    return 0
}

# Written only after every file finished, so callers can tell a complete download from a
# partially resumed one (curl continue-at writes straight into the final file names).
$marker = Join-Path $OutDir ".smalltide-download-complete"
Remove-Item -Path $marker -Force -ErrorAction SilentlyContinue

Write-Host "[Download] Target directory: $OutDir"
Write-Host "[Download] Source: https://huggingface.co/$Repo (4 consolidated shards, resumable, parallel=$Parallel)"
Write-Host "[Download] Disk: plan ~115 GB for the shards plus the packed experts_mxfp4.stide (46.3 GiB)."
if ($tokenSafe -ne "") {
    Write-Host "[Download] Auth: using Hugging Face token (higher rate limits & faster downloads)"
} else {
    Write-Host "[Download] Tip: no HF token set; Hugging Face throttles unauthenticated downloads."
    Write-Host "[Download]      Pass -HfToken hf_... (or set `$env:HF_TOKEN) and re-run to resume much faster."
}

$batch = @()
foreach ($f in $files) {
    $batch += @{ Name = $f; Url = "$base/$f"; Out = (Join-Path $OutDir $f) }
}

# A long download can still die past curl's own retries (e.g. exit 92: an HTTP/2 stream reset by the
# CDN). Every file resumes with continue-at and finished ones return 416 (treated as done), so re-run
# the whole batch a few times before giving up.
$attempts = 10
if ($env:SMALLTIDE_DOWNLOAD_ATTEMPTS -match '^\d+$' -and [int]$env:SMALLTIDE_DOWNLOAD_ATTEMPTS -ge 1) {
    $attempts = [int]$env:SMALLTIDE_DOWNLOAD_ATTEMPTS
}
$rc = 1
for ($attempt = 1; $attempt -le $attempts; $attempt++) {
    $rc = Invoke-CurlBatch -Items $batch -MaxParallel $Parallel -AuthToken $tokenSafe
    if ($rc -eq 0) { break }
    Write-Warning "[Download] curl.exe exited $rc (attempt $attempt/$attempts); resuming in 15 s..."
    Start-Sleep -Seconds 15
}
if ($rc -ne 0) {
    throw "curl.exe failed while downloading $Repo (exit $rc after $attempts attempts)"
}

foreach ($f in $files) {
    $p = Join-Path $OutDir $f
    if (-not (Test-Path $p) -or (Get-Item $p).Length -eq 0) {
        throw "$f is missing or empty after download"
    }
}
(Get-Date).ToUniversalTime().ToString("yyyy-MM-ddTHH:mm:ssZ") | Set-Content -Path $marker -Encoding ascii

Write-Host "[Download] All $leaf files completed!"
Write-Host "[Download] Next: smalltide-cli pack-nemochonk `"$OutDir`"  (writes experts_mxfp4.stide; keep the safetensors)"
exit 0
