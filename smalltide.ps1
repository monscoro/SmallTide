<#
.SYNOPSIS
    SmallTide launcher for Windows (works with pre-built release binaries or a source checkout).

.DESCRIPTION
    Commands:
      setup       Copy .env.*.example -> local .env files, verify GPU (CUDA / HIP), download Inkling-2-Mini-Unbound-noloop, pack experts.stide
      serve       Start the OpenAI-compatible HTTP server and /expert-map dashboard
      run ...     Run one-shot generation (forwards all flags to `smalltide-cli run`)
      probe       Verify GPU driver (CUDA / HIP), device, embedded kernels, and PCIe DMA bandwidth
      vram-probe  Measure on-card resident VRAM vs Windows system-memory spillover
      bench-gpu   Verify the GPU kernels and run GPU microbenchmarks
      bench ...   Run bench/bench.py against the running server (auto-detects the port from .env/.env.qwen4, default http://127.0.0.1:8000)
      test ...    Headless-check the built-in chat page against the running server (tools/test_chat_page_headless.py)
      pack        Pack model-00001-of-00001.safetensors into 4KB-aligned experts.stide
      build       Build smalltide-cli.exe from source (requires Rust + CUDA Toolkit or AMD ROCm HIP SDK)
      help        Show this help text

.EXAMPLE
    .\smalltide.ps1 setup
    .\smalltide.ps1 serve
    .\smalltide.ps1 run -p "Explain speculative decoding in 3 bullet points." -n 256
    .\smalltide.ps1 bench --workload code --runs 2
#>
# No param() block on purpose: an advanced script's parameter binder tries to
# match forwarded flags such as bench.py's --out against the implicit common
# parameters (-OutVariable/-OutBuffer) and fails with AmbiguousParameter
# before ValueFromRemainingArguments ever sees them. Plain $args (like
# smalltide.sh's "$@") forwards every token verbatim to the subcommand.
$Command = "help"
if ($args.Count -ge 1) { $Command = [string]$args[0] }
[string[]]$Rest = @()
if ($args.Count -ge 2) { $Rest = @($args[1..($args.Count - 1)]) }

$ErrorActionPreference = "Stop"
$Root = $PSScriptRoot

function Read-DotEnvValue {
    param([string]$EnvPath, [string]$Key, [string]$Default)
    if (-not (Test-Path $EnvPath)) { return $Default }
    foreach ($line in Get-Content $EnvPath) {
        $t = $line.Trim()
        if ($t -eq "" -or $t.StartsWith("#")) { continue }
        if ($t -match "^(?:export\s+)?$([regex]::Escape($Key))\s*=\s*(.+)$") {
            $v = $Matches[1].Trim()
            if (($v.StartsWith('"') -and $v.EndsWith('"')) -or ($v.StartsWith("'") -and $v.EndsWith("'"))) {
                $v = $v.Substring(1, $v.Length - 2)
            } elseif ($v -match "^(.*?)\s+#") {
                $v = $Matches[1].Trim()
            }
            if ($v -ne "") { return $v }
        }
    }
    return $Default
}

function Resolve-SmallTideExe {
    # 1. Pre-built release layout: smalltide-cli.exe right next to smalltide.ps1
    # 2. Source checkout release build under target\release. When both exist
    #    (source checkout after `build`), the newer binary wins, so a fresh
    #    build is never shadowed by a stale copied root binary.
    $prebuilt = Join-Path $Root "smalltide-cli.exe"
    $cargoRelease = Join-Path $Root "target\release\smalltide-cli.exe"
    if ((Test-Path $prebuilt) -and (Test-Path $cargoRelease)) {
        if ((Get-Item $cargoRelease).LastWriteTime -gt (Get-Item $prebuilt).LastWriteTime) { return $cargoRelease }
        return $prebuilt
    }
    if (Test-Path $prebuilt) { return $prebuilt }
    if (Test-Path $cargoRelease) { return $cargoRelease }

    # 3. Offer to build from source if Cargo.toml is present
    if (Test-Path (Join-Path $Root "Cargo.toml")) {
        $cargo = Get-Command cargo -ErrorAction SilentlyContinue
        if ($cargo) {
            Write-Host "[smalltide] No binary found; building smalltide-cli.exe from source..."
            Push-Location $Root
            try {
                & cargo build --release -p smalltide-cli
                if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
            } finally {
                Pop-Location
            }
            return $cargoRelease
        }
    }

    throw "smalltide-cli.exe not found. Download the pre-built Windows release zip from GitHub Releases, or install Rust + AMD ROCm HIP SDK and run '.\smalltide.ps1 build'."
}

function Find-Python {
    foreach ($candidate in @("py", "python", "python3")) {
        $cmd = Get-Command $candidate -ErrorAction SilentlyContinue
        if ($cmd -and $cmd.Source -notlike "*WindowsApps*") {
            return $cmd.Source
        }
    }
    $localPy = Join-Path $env:LOCALAPPDATA "Python\bin\python.exe"
    if (Test-Path $localPy) { return $localPy }
    throw "Python 3 not found on PATH (needed only for bench/bench.py)."
}

function Show-Help {
    Write-Host "SmallTide - Adaptive native-weight MoE inference for Qwen4-35B-A3B & Inkling-2-Mini (NVIDIA CUDA & AMD RDNA 4, Windows)"
    Write-Host ""
    Write-Host "Usage: .\smalltide.cmd <command> [args...]"
    Write-Host ""
    Write-Host "Commands:"
    Write-Host "  setup [--serve] [--force] [--stock] [--hf-token <tok>] Auto-detect GPU/VRAM/RAM -> .env, download Inkling-2-Mini, pack experts.stide"
    Write-Host "  setup-qwen4 [--serve] [--force] [--stock] [--skip-dflash2] [--hf-token <tok>] Auto-detect GPU/VRAM/RAM -> .env.qwen4, download Qwen4-35B-A3B-Unbound-NVFP4 (+ DFlash 2)"
    Write-Host "  auto-profile [--qwen4] [--force] [--dry-run] Probe GPU/VRAM/RAM and generate an optimal .env"
    Write-Host "  serve [env-file]                             Start OpenAI-compatible server (http://127.0.0.1:8000) + /expert-map"
    Write-Host "  run ...     Generate from the CLI (e.g. .\smalltide.cmd run -p `"Hello`" -n 256)"
    Write-Host "  probe       Verify GPU driver (CUDA / HIP), device, embedded kernels, and DMA bandwidth"
    Write-Host "  vram-probe  Measure on-card resident VRAM vs Windows system-memory spillover"
    Write-Host "  bench-gpu   Run GPU kernel verification and GPU microbenchmarks"
    Write-Host "  bench ...   Run bench/bench.py against the running server"
    Write-Host "  test ...    Headless-check the built-in chat page against the running server"
    Write-Host "  pack        Build 4KB-aligned experts.stide from model-00001-of-00001.safetensors"
    Write-Host "  build       Compile smalltide-cli.exe from source (requires Rust + CUDA Toolkit or AMD ROCm HIP SDK)"
    Write-Host ""
}

Push-Location $Root
try {
    switch ($Command.ToLowerInvariant()) {
        "help" { Show-Help }
        "-h"   { Show-Help }
        "--help" { Show-Help }

        "build" {
            if (-not (Test-Path (Join-Path $Root "Cargo.toml"))) {
                throw "Cargo.toml not found here. This looks like a pre-built release package (no build needed!)."
            }
            $buildScript = Join-Path $Root "scripts\build.ps1"
            if (Test-Path $buildScript) {
                & $buildScript @Rest
            } else {
                & cargo build --release -p smalltide-cli @Rest
            }
            exit $LASTEXITCODE
        }

        "setup" {
            $exe = Resolve-SmallTideExe
            $serveAfter = $false
            $forceProfile = $false
            $useStock = $false
            $customRepo = ""
            $hfToken = ""
            for ($i = 0; $i -lt $Rest.Count; $i++) {
                switch ($Rest[$i].ToLowerInvariant()) {
                    "--serve"    { $serveAfter = $true }
                    "-serve"     { $serveAfter = $true }
                    "--force"    { $forceProfile = $true }
                    "-force"     { $forceProfile = $true }
                    "--stock"    { $useStock = $true }
                    "--repo"     { if ($i + 1 -lt $Rest.Count) { $i++; $customRepo = $Rest[$i] } }
                    "-repo"      { if ($i + 1 -lt $Rest.Count) { $i++; $customRepo = $Rest[$i] } }
                    "--hf-token" { if ($i + 1 -lt $Rest.Count) { $i++; $hfToken = $Rest[$i] } }
                    "-hftoken"   { if ($i + 1 -lt $Rest.Count) { $i++; $hfToken = $Rest[$i] } }
                    "-hf-token"  { if ($i + 1 -lt $Rest.Count) { $i++; $hfToken = $Rest[$i] } }
                }
            }

            Write-Host ""
            Write-Host "[setup] 1/3 Probing GPU, free VRAM, and host RAM to generate .env..."
            $apArgs = @("auto-profile", "--out", (Join-Path $Root ".env"))
            if ($forceProfile) { $apArgs += "--force" }
            if ($useStock) { $apArgs += "--stock" }
            & $exe @apArgs
            if ($LASTEXITCODE -ne 0) {
                throw "GPU probe / auto-profile failed. SmallTide needs an NVIDIA CUDA GPU (RTX 30/40/50 or RTX PRO, 16 GB+, standard GeForce driver) or an AMD Radeon RDNA 4 card (RX 9070 / RX 9060 16 GB, Adrenalin 26.10.44+)."
            }

            $envPath = Join-Path $Root ".env"
            $defaultModelRel = if ($useStock) { "models/Inkling-2-Mini" } else { "models/Inkling-2-Mini-Unbound-noloop" }
            $modelDirRel = if ($env:SMALLTIDE_MODEL_DIR) { $env:SMALLTIDE_MODEL_DIR } else { Read-DotEnvValue -EnvPath $envPath -Key "SMALLTIDE_MODEL_DIR" -Default $defaultModelRel }
            $modelDir = if ([System.IO.Path]::IsPathRooted($modelDirRel)) { $modelDirRel } else { Join-Path $Root $modelDirRel }
            $dflash2Dir = if ($env:SMALLTIDE_DFLASH2_DIR) {
                if ([System.IO.Path]::IsPathRooted($env:SMALLTIDE_DFLASH2_DIR)) { $env:SMALLTIDE_DFLASH2_DIR } else { Join-Path $Root $env:SMALLTIDE_DFLASH2_DIR }
            } else {
                Join-Path (Split-Path -Parent $modelDir) "Inkling-2-Mini-DFlash2"
            }

            $stPath = Join-Path $modelDir "model-00001-of-00001.safetensors"
            $tokPath = Join-Path $modelDir "tokenizer.json"
            $dfPath = Join-Path $dflash2Dir "model.safetensors"
            $haveBase = (Test-Path $stPath) -and ((Get-Item $stPath).Length -gt 15GB) -and (Test-Path $tokPath)
            $haveDf = (Test-Path $dfPath) -and ((Get-Item $dfPath).Length -gt 500MB)

            Write-Host ""
            if ($haveBase -and $haveDf) {
                Write-Host "[setup] 2/3 Checkpoint and DFlash 2 drafter already present in $modelDir (skipping download)"
            } else {
                $repoArg = if ($customRepo -ne "") { $customRepo } elseif ($useStock) { "thinkingmachines/Inkling-2-Mini" } else { "" }
                Write-Host "[setup] 2/3 Downloading Inkling-2-Mini weights into $modelDir ..."
                $dlScript = Join-Path $Root "scripts\download_inkling2.ps1"
                $dlParams = @{ OutDir = $modelDir }
                if ($repoArg -ne "") { $dlParams["Repo"] = $repoArg }
                if ($hfToken -ne "") { $dlParams["HfToken"] = $hfToken }
                & $dlScript @dlParams
                if ($LASTEXITCODE -ne 0) { throw "Download failed with exit code $LASTEXITCODE" }
            }

            $packPath = Join-Path $modelDir "experts.stide"
            Write-Host ""
            if (Test-Path $packPath) {
                $packGb = [math]::Round((Get-Item $packPath).Length / 1GB, 2)
                Write-Host "[setup] 3/3 Packed expert store already exists: $packPath ($packGb GB)"
            } else {
                Write-Host "[setup] 3/3 Packing 3,072 routed experts into 4KB-aligned $packPath (~15s)..."
                & $exe pack $stPath $packPath
                if ($LASTEXITCODE -ne 0) { throw "Packing experts.stide failed with exit code $LASTEXITCODE" }
            }

            Write-Host ""
            if ($serveAfter) {
                Write-Host "[setup] Starting SmallTide server using .env ..."
                & $exe serve
                exit $LASTEXITCODE
            } else {
                Write-Host "[setup] Done! Start SmallTide anytime with:"
                Write-Host "  .\smalltide.cmd serve"
                Write-Host "Then open http://127.0.0.1:8000/expert-map or connect any OpenAI client to http://127.0.0.1:8000/v1"
            }
        }

        "setup-qwen4" {
            $exe = Resolve-SmallTideExe
            $serveAfter = $false
            $forceProfile = $false
            $useStock = $false
            $skipDFlash2 = $false
            $customRepo = ""
            $hfToken = ""
            $customModelDir = ""
            $customDflash2Dir = ""
            for ($i = 0; $i -lt $Rest.Count; $i++) {
                switch ($Rest[$i].ToLowerInvariant()) {
                    "--serve"        { $serveAfter = $true }
                    "-serve"         { $serveAfter = $true }
                    "--force"        { $forceProfile = $true }
                    "-force"         { $forceProfile = $true }
                    "--stock"        { $useStock = $true }
                    "-stock"         { $useStock = $true }
                    "--skip-dflash2" { $skipDFlash2 = $true }
                    "-skip-dflash2"  { $skipDFlash2 = $true }
                    "--repo"         { if ($i + 1 -lt $Rest.Count) { $i++; $customRepo = $Rest[$i] } }
                    "-repo"          { if ($i + 1 -lt $Rest.Count) { $i++; $customRepo = $Rest[$i] } }
                    "--hf-token"     { if ($i + 1 -lt $Rest.Count) { $i++; $hfToken = $Rest[$i] } }
                    "-hftoken"       { if ($i + 1 -lt $Rest.Count) { $i++; $hfToken = $Rest[$i] } }
                    "-hf-token"      { if ($i + 1 -lt $Rest.Count) { $i++; $hfToken = $Rest[$i] } }
                    "--model-dir"    { if ($i + 1 -lt $Rest.Count) { $i++; $customModelDir = $Rest[$i] } }
                    "-model-dir"     { if ($i + 1 -lt $Rest.Count) { $i++; $customModelDir = $Rest[$i] } }
                    "--dflash2-dir"  { if ($i + 1 -lt $Rest.Count) { $i++; $customDflash2Dir = $Rest[$i] } }
                    "-dflash2-dir"   { if ($i + 1 -lt $Rest.Count) { $i++; $customDflash2Dir = $Rest[$i] } }
                }
            }

            $qwenEnvPath = Join-Path $Root ".env.qwen4"
            Write-Host ""
            Write-Host "[setup-qwen4] 1/3 Probing GPU, free VRAM, and host RAM to generate .env.qwen4..."
            $apArgs = @("auto-profile", "--qwen4", "--out", $qwenEnvPath)
            if ($forceProfile) { $apArgs += "--force" }
            if ($useStock)     { $apArgs += "--stock" }
            if ($skipDFlash2)  { $apArgs += "--skip-dflash2" }
            if ($customModelDir -ne "")    { $apArgs += @("--model-dir", $customModelDir) }
            if ($customDflash2Dir -ne "")  { $apArgs += @("--dflash2-dir", $customDflash2Dir) }
            & $exe @apArgs
            if ($LASTEXITCODE -ne 0) {
                throw "GPU probe / auto-profile failed. SmallTide needs an NVIDIA CUDA GPU (RTX 30/40/50 or RTX PRO, 16 GB+, standard GeForce driver) or an AMD Radeon RDNA 4 card (RX 9070 / RX 9060 16 GB, Adrenalin 26.10.44+)."
            }

            # For fresh Qwen4 installs (no existing .env), copy .env.qwen4 -> .env so plain `.\smalltide.cmd serve` works too.
            $defaultEnvPath = Join-Path $Root ".env"
            if (-not (Test-Path $defaultEnvPath)) {
                Copy-Item -Path $qwenEnvPath -Destination $defaultEnvPath -Force
                Write-Host "[setup-qwen4] Also copied .env.qwen4 -> .env (default profile)"
            }

            $defaultQwenModelRel = if ($useStock) { "models/Qwen4-35B-A3B-NVFP4" } else { "models/Qwen4-35B-A3B-Unbound-NVFP4" }
            $modelDirRel = if ($customModelDir -ne "") { $customModelDir } elseif ($env:SMALLTIDE_MODEL_DIR) { $env:SMALLTIDE_MODEL_DIR } else { Read-DotEnvValue -EnvPath $qwenEnvPath -Key "SMALLTIDE_MODEL_DIR" -Default $defaultQwenModelRel }
            $modelDir = if ([System.IO.Path]::IsPathRooted($modelDirRel)) { $modelDirRel } else { Join-Path $Root $modelDirRel }
            $defaultDflash2 = Join-Path (Split-Path -Parent $modelDir) "Qwen4-35B-A3B-Dflash2"
            $dflash2DirRel = if ($customDflash2Dir -ne "") { $customDflash2Dir } elseif ($env:SMALLTIDE_DFLASH2_DIR) { $env:SMALLTIDE_DFLASH2_DIR } else { Read-DotEnvValue -EnvPath $qwenEnvPath -Key "SMALLTIDE_DFLASH2_DIR" -Default $defaultDflash2 }
            $dflash2Dir = if ([System.IO.Path]::IsPathRooted($dflash2DirRel)) { $dflash2DirRel } else { Join-Path $Root $dflash2DirRel }

            $haveTok = (Test-Path (Join-Path $modelDir "tokenizer.json")) -or (Test-Path (Join-Path $modelDir "tokenizer-compat\tokenizer.json"))
            $haveBase = (Test-Path (Join-Path $modelDir "config.json")) -and $haveTok -and (Test-Path (Join-Path $modelDir "model.safetensors.index.json"))
            if ($haveBase) {
                for ($s = 1; $s -le 11; $s++) {
                    $shard = Join-Path $modelDir ("model-{0:D5}-of-00011.safetensors" -f $s)
                    if (-not (Test-Path $shard) -or ((Get-Item $shard).Length -lt 100MB)) {
                        $haveBase = $false
                        break
                    }
                }
            }
            $dfPath = Join-Path $dflash2Dir "model.safetensors"
            $haveDf = $skipDFlash2 -or ((Test-Path $dfPath) -and ((Get-Item $dfPath).Length -gt 500MB))

            Write-Host ""
            if ($haveBase -and $haveDf) {
                Write-Host "[setup-qwen4] 2/3 Qwen4 checkpoint and DFlash 2 drafter already present in $modelDir (skipping download)"
            } else {
                $repoArg = if ($customRepo -ne "") { $customRepo } elseif ($useStock) { "RadixArk/Qwen4-35B-A3B-NVFP4" } else { "" }
                Write-Host "[setup-qwen4] 2/3 Downloading Qwen4 NVFP4 weights into $modelDir ..."
                $dlScript = Join-Path $Root "scripts\download_qwen4.ps1"
                $dlParams = @{ OutDir = $modelDir }
                if ($repoArg -ne "") { $dlParams["Repo"] = $repoArg }
                if ($hfToken -ne "") { $dlParams["HfToken"] = $hfToken }
                if ($skipDFlash2) { $dlParams["SkipDFlash2"] = $true }
                & $dlScript @dlParams
                if ($LASTEXITCODE -ne 0) { throw "Download failed with exit code $LASTEXITCODE" }
            }

            Write-Host ""
            if ($serveAfter) {
                Write-Host "[setup-qwen4] 3/3 Starting SmallTide Qwen4 server using .env.qwen4 (first launch auto-packs experts_nvfp4.stide)..."
                & $exe serve $qwenEnvPath
                exit $LASTEXITCODE
            } else {
                Write-Host "[setup-qwen4] 3/3 Done! Start SmallTide Qwen4 anytime with:"
                Write-Host "  .\smalltide.cmd serve .env.qwen4"
                Write-Host "Then open http://127.0.0.1:8000/expert-map or connect any OpenAI client to http://127.0.0.1:8000/v1"
            }
        }

        "pack" {
            $exe = Resolve-SmallTideExe
            if ($Rest.Count -ge 2) {
                & $exe pack @Rest
            } else {
                $envPath = Join-Path $Root ".env"
                $modelDirRel = if ($env:SMALLTIDE_MODEL_DIR) { $env:SMALLTIDE_MODEL_DIR } else { Read-DotEnvValue -EnvPath $envPath -Key "SMALLTIDE_MODEL_DIR" -Default "models/Inkling-2-Mini-Unbound-noloop" }
                $modelDir = if ([System.IO.Path]::IsPathRooted($modelDirRel)) { $modelDirRel } else { Join-Path $Root $modelDirRel }
                & $exe pack (Join-Path $modelDir "model-00001-of-00001.safetensors") (Join-Path $modelDir "experts.stide")
            }
            exit $LASTEXITCODE
        }

        "serve" {
            $exe = Resolve-SmallTideExe
            & $exe serve @Rest
            exit $LASTEXITCODE
        }

        "run" {
            $exe = Resolve-SmallTideExe
            & $exe run @Rest
            exit $LASTEXITCODE
        }

        "probe" {
            $exe = Resolve-SmallTideExe
            & $exe probe @Rest
            exit $LASTEXITCODE
        }

        "vram-probe" {
            $exe = Resolve-SmallTideExe
            & $exe vram-probe @Rest
            exit $LASTEXITCODE
        }

        "bench-gpu" {
            $exe = Resolve-SmallTideExe
            & $exe bench-gpu @Rest
            exit $LASTEXITCODE
        }

        "update" {
            # In-place update from the latest GitHub Release zip (or local zip via --from <zip>).
            # Replaces smalltide-cli.exe, scripts, profiles, bench, and .env.*.example while keeping
            # models/, .env, .env.qwen4, .env.inkling2, and tide_priors.json untouched!
            $backend = ""
            $localZip = ""
            for ($i = 0; $i -lt $Rest.Count; $i++) {
                $arg = $Rest[$i]
                if (($arg -eq "--backend" -or $arg -eq "-Backend") -and ($i + 1) -lt $Rest.Count) {
                    $backend = $Rest[$i + 1].ToLowerInvariant()
                    $i++
                } elseif (($arg -eq "--from" -or $arg -eq "--zip" -or $arg -eq "-From") -and ($i + 1) -lt $Rest.Count) {
                    $localZip = $Rest[$i + 1]
                    $i++
                }
            }
            if ([string]::IsNullOrWhiteSpace($localZip) -and [string]::IsNullOrWhiteSpace($backend)) {
                foreach ($ef in @(".env.qwen4", ".env")) {
                    $ep = Join-Path $Root $ef
                    if (Test-Path $ep) {
                        $b = Read-DotEnvValue -EnvPath $ep -Key "SMALLTIDE_BACKEND" -Default ""
                        if ($b -eq "cuda" -or $b -eq "hip") { $backend = $b; break }
                    }
                }
                if ([string]::IsNullOrWhiteSpace($backend)) {
                    $nv = Get-Command nvidia-smi -ErrorAction SilentlyContinue
                    $backend = if ($nv) { "cuda" } else { "hip" }
                }
            }

            $tmpDir = Join-Path ([System.IO.Path]::GetTempPath()) ("smalltide-update-" + [System.Guid]::NewGuid().ToString("N"))
            New-Item -ItemType Directory -Force -Path $tmpDir | Out-Null
            try {
                $zipFile = $localZip
                if ([string]::IsNullOrWhiteSpace($zipFile)) {
                    $pattern = if ($backend -eq "cuda") { "windows-x64-cuda\.zip$" } else { "windows-x64-gfx.*\.zip$" }
                    Write-Host "[update] Checking latest SmallTide release on GitHub (backend=$backend)..."
                    $rel = Invoke-RestMethod -Uri "https://api.github.com/repos/raspy135/SmallTide/releases/latest" -Headers @{ "User-Agent" = "SmallTide-Updater" }
                    $asset = $rel.assets | Where-Object { $_.name -match $pattern } | Select-Object -First 1
                    if (-not $asset) {
                        throw "No matching Windows release zip found for backend=$backend in $($rel.tag_name)."
                    }
                    $zipFile = Join-Path $tmpDir $asset.name
                    Write-Host "[update] Downloading $($asset.name) ($($rel.tag_name))..."
                    $curlCmd = Get-Command curl.exe -ErrorAction SilentlyContinue
                    if ($curlCmd) {
                        & $curlCmd.Source -fL $asset.browser_download_url -o $zipFile
                        if ($LASTEXITCODE -ne 0) { throw "Download failed (exit $LASTEXITCODE)" }
                    } else {
                        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipFile -UseBasicParsing
                    }
                } else {
                    if (-not (Test-Path $zipFile)) { throw "Zip file not found: $zipFile" }
                    Write-Host "[update] Updating from local archive: $zipFile"
                }

                $extDir = Join-Path $tmpDir "extracted"
                Expand-Archive -Path $zipFile -DestinationPath $extDir -Force
                $srcRoot = $extDir
                $sub = Get-ChildItem $extDir -Directory | Select-Object -First 1
                if ($sub -and (Test-Path (Join-Path $sub.FullName "smalltide-cli.exe"))) {
                    $srcRoot = $sub.FullName
                }
                if (-not (Test-Path (Join-Path $srcRoot "smalltide-cli.exe"))) {
                    throw "Archive does not contain smalltide-cli.exe"
                }

                try {
                    Copy-Item -Force (Join-Path $srcRoot "smalltide-cli.exe") (Join-Path $Root "smalltide-cli.exe")
                } catch {
                    throw "Could not overwrite smalltide-cli.exe — stop any running SmallTide server first and re-run update."
                }
                foreach ($item in Get-ChildItem $srcRoot) {
                    if ($item.Name -eq "smalltide-cli.exe") { continue }
                    if ($item.PSIsContainer) {
                        Copy-Item -Recurse -Force $item.FullName $Root
                    } else {
                        Copy-Item -Force $item.FullName (Join-Path $Root $item.Name)
                    }
                }
                $newVer = if (Test-Path (Join-Path $Root "VERSION")) { (Get-Content (Join-Path $Root "VERSION") -Raw).Trim() } else { "unknown" }
                Write-Host "[update] Updated SmallTide cleanly to v$newVer (models/ and .env* preserved)."
            } finally {
                if (Test-Path $tmpDir) { Remove-Item -Recurse -Force $tmpDir -ErrorAction SilentlyContinue }
            }
        }

        "bench" {
            $py = Find-Python
            $benchPy = Join-Path $Root "bench\bench.py"
            if (-not (Test-Path $benchPy)) { throw "bench/bench.py not found." }
            & $py $benchPy @Rest
            exit $LASTEXITCODE
        }

        "test" {
            $py = Find-Python
            $testPy = Join-Path $Root "tools\test_chat_page_headless.py"
            if (-not (Test-Path $testPy)) { throw "tools/test_chat_page_headless.py not found." }
            & $py $testPy @Rest
            exit $LASTEXITCODE
        }

        default {
            # Pass unknown commands directly to smalltide-cli.exe if valid
            $exe = Resolve-SmallTideExe
            & $exe $Command @Rest
            exit $LASTEXITCODE
        }
    }
} finally {
    Pop-Location
}
