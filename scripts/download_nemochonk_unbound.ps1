[CmdletBinding()]
param(
    [string]$OutDir = "",
    [string]$Repo = "",
    [string]$HfToken = "",
    [int]$Parallel = 8
)
# Resumable Mistral 5 Nano Unbound (Mistral-5-Nano-95B-A7B-Unbound) download for Windows,
# via the Hugging Face `hf` CLI (huggingface_hub). `hf download` resumes incomplete files,
# so simply re-run this script after an interruption.
# The Unbound repo is a drop-in native MXFP4/MXFP8 checkpoint with the same file layout as the
# stock mistralai/NemoChonk-Nano-95B-A7B-Preview (params.json, tekken.json, 4 consolidated shards),
# so no conversion is needed - SmallTide loads it with the normal nemochonk engine. Do NOT use the
# GGUF sibling (Mistral-5-Nano-95B-A7B-Unbound-GGUF): SmallTide does not read GGUF for this model.
#
#   HF_TOKEN                           optional, for higher Hugging Face rate limits and faster downloads
#   SMALLTIDE_NEMOCHONK_UNBOUND_HF_REPO  Hugging Face repo (default: nokeepai/Mistral-5-Nano-95B-A7B-Unbound)
#   SMALLTIDE_MODEL_DIR                default output directory (relative to the SmallTide folder)
#   SMALLTIDE_DOWNLOAD_ATTEMPTS        how many times to re-run the download before giving up (default 10)
#
# After downloading, pack the MXFP4 experts once: smalltide-cli pack-nemochonk <out-dir>
# Keep the consolidated-*.safetensors shards: the dense weights are loaded from them at runtime.
# Use a separate output directory from the stock checkpoint: the shard file names are identical,
# so mixing both in one folder (and resuming) would corrupt the weights.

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
# Pass the token via the environment (hf reads HF_TOKEN), never as a command-line argument.
if ($HfToken -ne "") { $env:HF_TOKEN = $HfToken }

if ([string]::IsNullOrWhiteSpace($Repo)) {
    $Repo = if ($env:SMALLTIDE_NEMOCHONK_UNBOUND_HF_REPO) { $env:SMALLTIDE_NEMOCHONK_UNBOUND_HF_REPO } else { "nokeepai/Mistral-5-Nano-95B-A7B-Unbound" }
}
$leaf = ($Repo -split "/")[-1]

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = if ($env:SMALLTIDE_MODEL_DIR) { $env:SMALLTIDE_MODEL_DIR } else { "models\$leaf" }
}
if (-not [System.IO.Path]::IsPathRooted($OutDir)) {
    $OutDir = Join-Path $repoRoot $OutDir
}
New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

# `hf` (huggingface_hub >= 1.x CLI) is preferred; fall back to the deprecated huggingface-cli,
# whose `download` subcommand takes the same arguments.
$hfCmd = Get-Command hf -ErrorAction SilentlyContinue
if (-not $hfCmd) { $hfCmd = Get-Command huggingface-cli -ErrorAction SilentlyContinue }
if (-not $hfCmd) {
    throw "Neither 'hf' nor 'huggingface-cli' was found on PATH. Install it with: pip install -U `"huggingface_hub[cli]`""
}

# Explicit file list (not a whole-repo snapshot): skips the repo's README, charts and LICENSE files,
# which SmallTide does not need at runtime.
$files = @(
    "params.json",
    "tekken.json",
    "consolidated.safetensors.index.json",
    "consolidated-00001-of-00004.safetensors",
    "consolidated-00002-of-00004.safetensors",
    "consolidated-00003-of-00004.safetensors",
    "consolidated-00004-of-00004.safetensors"
)

# Written only after every file finished, so callers can tell a complete download from a
# partially resumed one (hf writes straight into the final file names with --local-dir).
$marker = Join-Path $OutDir ".smalltide-download-complete"
Remove-Item -Path $marker -Force -ErrorAction SilentlyContinue

Write-Host "[Download] Target directory: $OutDir"
Write-Host "[Download] Source: https://huggingface.co/$Repo (4 consolidated shards via $($hfCmd.Name), resumable, max-workers=$Parallel)"
Write-Host "[Download] Disk: plan ~115 GB for the shards plus the packed experts_mxfp4.stide (46.3 GiB)."
if ($HfToken -ne "") {
    Write-Host "[Download] Auth: using Hugging Face token (higher rate limits & faster downloads)"
} else {
    Write-Host "[Download] Tip: no HF token set; Hugging Face throttles unauthenticated downloads."
    Write-Host "[Download]      Pass -HfToken hf_... (or set `$env:HF_TOKEN) and re-run to resume much faster."
}

# hf download resumes incomplete files on re-run, so retry the whole download a few times
# if it dies mid-transfer before giving up.
$attempts = 10
if ($env:SMALLTIDE_DOWNLOAD_ATTEMPTS -match '^\d+$' -and [int]$env:SMALLTIDE_DOWNLOAD_ATTEMPTS -ge 1) {
    $attempts = [int]$env:SMALLTIDE_DOWNLOAD_ATTEMPTS
}
$hfArgs = @("download", $Repo) + $files + @("--local-dir", $OutDir, "--max-workers", "$Parallel")
$rc = 1
for ($attempt = 1; $attempt -le $attempts; $attempt++) {
    & $hfCmd.Source @hfArgs
    $rc = $LASTEXITCODE
    if ($rc -eq 0) { break }
    Write-Warning "[Download] $($hfCmd.Name) exited $rc (attempt $attempt/$attempts); resuming in 15 s..."
    Start-Sleep -Seconds 15
}
if ($rc -ne 0) {
    throw "$($hfCmd.Name) failed while downloading $Repo (exit $rc after $attempts attempts)"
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
