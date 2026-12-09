[CmdletBinding()]
param(
    [string]$OutDir = "",
    [string]$Repo = "",
    [string]$HfToken = "",
    [int]$Parallel = 4,
    [switch]$SkipDFlash2
)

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
    $Repo = if ($env:SMALLTIDE_QWEN4_HF_REPO) { $env:SMALLTIDE_QWEN4_HF_REPO } else { "nokeepai/Qwen4-35B-A3B-Unbound-NVFP4" }
}
$defaultLeaf = ($Repo -split "/")[-1]

$repoRoot = Split-Path -Parent $PSScriptRoot
if ([string]::IsNullOrWhiteSpace($OutDir)) {
    if ($env:SMALLTIDE_MODEL_DIR) {
        $OutDir = $env:SMALLTIDE_MODEL_DIR
        if (-not [System.IO.Path]::IsPathRooted($OutDir)) {
            $OutDir = Join-Path $repoRoot $OutDir
        }
    } else {
        $OutDir = Join-Path $repoRoot "models\$defaultLeaf"
    }
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$base = "https://huggingface.co/$Repo/resolve/main"
$files = @(
    "config.json",
    "generation_config.json",
    "hf_quant_config.json",
    "model.safetensors.index.json",
    "preprocessor_config.json",
    "processor_config.json",
    "video_preprocessor_config.json",
    "tokenizer_config.json",
    "tiktoken.model",
    "tokenizer-compat/tokenizer.json",
    "model-00001-of-00011.safetensors",
    "model-00002-of-00011.safetensors",
    "model-00003-of-00011.safetensors",
    "model-00004-of-00011.safetensors",
    "model-00005-of-00011.safetensors",
    "model-00006-of-00011.safetensors",
    "model-00007-of-00011.safetensors",
    "model-00008-of-00011.safetensors",
    "model-00009-of-00011.safetensors",
    "model-00010-of-00011.safetensors",
    "model-00011-of-00011.safetensors"
)

$curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
if (-not $curlCmd) {
    throw "curl.exe was not found on PATH (built into Windows 10/11)."
}

$tokenSafe = $HfToken -replace '\\', '\\' -replace '"', '\"'

function Invoke-CurlBatch {
    param(
        [array]$Items,
        [int]$MaxParallel,
        [string]$AuthToken
    )
    if ($MaxParallel -gt 1 -and $Items.Count -gt 1) {
        $lines = New-Object System.Collections.Generic.List[string]
        for ($i = 0; $i -lt $Items.Count; $i++) {
            if ($i -gt 0) { $lines.Add("next") }
            $urlSafe = $Items[$i].Url -replace '"', '\"'
            $outSafe = ($Items[$i].Out -replace '\\', '/') -replace '"', '\"'
            $lines.Add("url = `"$urlSafe`"")
            $lines.Add("output = `"$outSafe`"")
            $lines.Add("location")
            $lines.Add("fail")
            $lines.Add("continue-at = -")
            $lines.Add("retry = 3")
            $lines.Add("retry-delay = 2")
            if ($AuthToken -ne "") {
                $lines.Add("header = `"Authorization: Bearer $AuthToken`"")
            }
        }
        ($lines -join "`n") | & $curlCmd.Source -Z --parallel-max $MaxParallel -K -
        return $LASTEXITCODE
    }
    foreach ($it in $Items) {
        Write-Host "[Download] $($it.Name) -> $($it.Out)"
        $urlSafe = $it.Url -replace '"', '\"'
        $outSafe = ($it.Out -replace '\\', '/') -replace '"', '\"'
        $lines = @(
            "url = `"$urlSafe`"",
            "output = `"$outSafe`"",
            "location",
            "fail",
            "continue-at = -",
            "retry = 3",
            "retry-delay = 2"
        )
        if ($AuthToken -ne "") {
            $lines += "header = `"Authorization: Bearer $AuthToken`""
        }
        ($lines -join "`n") | & $curlCmd.Source -K -
        if ($LASTEXITCODE -ne 0) { return $LASTEXITCODE }
    }
    return 0
}

Write-Host "[Download] Target directory: $OutDir"
Write-Host "[Download] Source: https://huggingface.co/$Repo (~46.9 GB across 11 shards, resumable, parallel=$Parallel)"
if ($tokenSafe -ne "") {
    Write-Host "[Download] Auth: using Hugging Face token (higher rate limits & faster downloads)"
} else {
    Write-Host "[Download] Tip: no HF token set — Hugging Face throttles unauthenticated downloads."
    Write-Host "[Download]      Pass -HfToken hf_... (or set `$env:HF_TOKEN) and re-run to resume much faster."
}

$batch = @()
foreach ($f in $files) {
    $out = Join-Path $OutDir ($f -replace "/", "\")
    $outParent = Split-Path -Parent $out
    if ($outParent) { New-Item -ItemType Directory -Force -Path $outParent | Out-Null }
    $batch += @{ Name = $f; Url = "$base/$f"; Out = $out }
}
$rc = Invoke-CurlBatch -Items $batch -MaxParallel $Parallel -AuthToken $tokenSafe
if ($rc -ne 0) {
    throw "curl.exe failed while downloading $Repo (exit code $rc)"
}

Write-Host "[Download] All $defaultLeaf files completed!"

if (-not $SkipDFlash2) {
    $dflash2Repo = if ($env:SMALLTIDE_QWEN4_DFLASH2_REPO) { $env:SMALLTIDE_QWEN4_DFLASH2_REPO } else { "RadixArk/Qwen4-35B-A3B-Dflash2" }
    $dflash2Dir = if ($env:SMALLTIDE_DFLASH2_DIR) {
        if ([System.IO.Path]::IsPathRooted($env:SMALLTIDE_DFLASH2_DIR)) { $env:SMALLTIDE_DFLASH2_DIR } else { Join-Path $repoRoot $env:SMALLTIDE_DFLASH2_DIR }
    } else {
        Join-Path (Split-Path -Parent $OutDir) "Qwen4-35B-A3B-Dflash2"
    }
    New-Item -ItemType Directory -Force -Path $dflash2Dir | Out-Null
    $dflash2Base = "https://huggingface.co/$dflash2Repo/resolve/main"
    Write-Host ""
    Write-Host "[Download] DFlash 2 drafter: https://huggingface.co/$dflash2Repo (~790 MB, resumable) -> $dflash2Dir"
    $dfBatch = @(
        @{ Name = "config.json"; Url = "$dflash2Base/config.json"; Out = (Join-Path $dflash2Dir "config.json") },
        @{ Name = "model.safetensors"; Url = "$dflash2Base/model.safetensors"; Out = (Join-Path $dflash2Dir "model.safetensors") }
    )
    $dfRc = Invoke-CurlBatch -Items $dfBatch -MaxParallel ([math]::Min($Parallel, 2)) -AuthToken $tokenSafe
    if ($dfRc -ne 0) {
        Write-Warning "[Download] Could not download DFlash 2 (exit $dfRc); SmallTide will fall back to Qwen4's built-in MTP drafter."
    }
}
