#!/usr/bin/env bash
# SmallTide launcher for Linux (works with a pre-built release or a source checkout).
# Linux counterpart of smalltide.ps1 / smalltide.cmd: same commands, same .env files.
#
#   setup       Copy .env.*.example -> local .env files, verify AMD HIP GPU, download Inkling-2-Mini, pack experts.stide
#   serve       Start the OpenAI-compatible HTTP server and /expert-map dashboard
#   run ...     Run one-shot generation (forwards all flags to `smalltide-cli run`)
#   probe       Verify the HIP runtime library, GPU device, embedded kernels, and PCIe DMA bandwidth
#   vram-probe  Measure VRAM allocation bandwidth chunk by chunk
#   bench-gpu   Verify the GPU kernels and run GPU microbenchmarks
#   bench ...   Run bench/bench.py against the running server (auto-detects the port from .env/.env.qwen4, default http://127.0.0.1:8000)
#   test ...    Headless-check the built-in chat page against the running server (tools/test_chat_page_headless.py)
#   pack        Pack model-00001-of-00001.safetensors into 4KB-aligned experts.stide
#   build       Build smalltide-cli from source (requires Rust + ROCm hipcc)
#   help        Show this help text
#
# Examples:
#   ./smalltide.sh setup
#   ./smalltide.sh serve .env.headless
#   ./smalltide.sh run -p "Explain speculative decoding in 3 bullet points." -n 256
#   ./smalltide.sh bench --workload code --runs 2

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

die() { echo "[smalltide] error: $*" >&2; exit 1; }

# read_dotenv_value <env-file> <key> <default>: first non-empty `KEY=value` (optionally
# `export`ed, quoted, or followed by an inline `# comment`), like Read-DotEnvValue in smalltide.ps1.
read_dotenv_value() {
    local env_path="$1" key="$2" default="$3" v
    if [[ -f "$env_path" ]]; then
        v="$(awk -v key="$key" '
            { sub(/\r$/, ""); t = $0; gsub(/^[ \t]+|[ \t]+$/, "", t) }
            t == "" || substr(t, 1, 1) == "#" { next }
            {
                sub(/^export[ \t]+/, "", t)
                if (index(t, key) != 1) next
                rest = substr(t, length(key) + 1)
                if (rest !~ /^[ \t]*=/) next
                sub(/^[ \t]*=[ \t]*/, "", rest)
                q = substr(rest, 1, 1)
                if ((q == "\"" || q == "'\''") && length(rest) >= 2 && substr(rest, length(rest), 1) == q) {
                    rest = substr(rest, 2, length(rest) - 2)
                } else {
                    sub(/[ \t]+#.*$/, "", rest)
                }
                if (rest != "") { print rest; exit }
            }' "$env_path")"
        if [[ -n "$v" ]]; then
            printf '%s\n' "$v"
            return
        fi
    fi
    printf '%s\n' "$default"
}

# Absolute model directory: $SMALLTIDE_MODEL_DIR, else SMALLTIDE_MODEL_DIR from .env, else the default.
resolve_model_dir() {
    local rel="${SMALLTIDE_MODEL_DIR:-}"
    [[ -n "$rel" ]] || rel="$(read_dotenv_value "$ROOT/.env" SMALLTIDE_MODEL_DIR models/Inkling-2-Mini-Unbound-noloop)"
    if [[ "$rel" == /* ]]; then printf '%s\n' "$rel"; else printf '%s\n' "$ROOT/$rel"; fi
}

resolve_exe() {
    # 1. Pre-built release layout: smalltide-cli right next to smalltide.sh
    if [[ -x "$ROOT/smalltide-cli" ]]; then printf '%s\n' "$ROOT/smalltide-cli"; return; fi
    # 2. Source checkout release build
    local cargo_release="$ROOT/target/release/smalltide-cli"
    if [[ -x "$cargo_release" ]]; then printf '%s\n' "$cargo_release"; return; fi
    # 3. Build from source if this is a checkout and cargo is available
    if [[ -f "$ROOT/Cargo.toml" ]] && command -v cargo >/dev/null 2>&1; then
        echo "[smalltide] No binary found; building smalltide-cli from source..." >&2
        (cd "$ROOT" && cargo build --release -p smalltide-cli) >&2 || die "cargo build failed"
        printf '%s\n' "$cargo_release"
        return
    fi
    die "smalltide-cli not found. Download the pre-built Linux release, or install Rust + ROCm (hipcc) and run './smalltide.sh build'."
}

find_python() {
    local c
    for c in python3 python; do
        if command -v "$c" >/dev/null 2>&1; then command -v "$c"; return; fi
    done
    die "Python 3 not found on PATH (needed only for bench/bench.py)."
}

show_help() {
    cat <<'EOF'
SmallTide - Adaptive native-weight MoE inference for Qwen4-35B-A3B & Inkling-2-Mini (NVIDIA CUDA & AMD RDNA 4, Linux)

Usage: ./smalltide.sh <command> [args...]

Commands:
  setup [--serve] [--force] [--stock] [--vram-headroom-gb GB] [--no-prompt] [--hf-token TOKEN]      Auto-detect GPU/VRAM/RAM -> .env, download Inkling-2-Mini, pack experts.stide
  setup-qwen4 [--serve] [--force] [--stock] [--skip-dflash2] [--vram-headroom-gb GB] [--no-prompt] [--hf-token TOKEN] Auto-detect GPU/VRAM/RAM -> .env.qwen4, download Qwen4-35B-A3B-Unbound-NVFP4 (+ DFlash 2)
  setup-nano [--serve] [--force] [--repack] [--model-dir DIR] [--vram-headroom-gb GB] [--no-prompt] [--hf-token TOKEN] Auto-detect GPU/VRAM/RAM -> .env.nemochonk, download Mistral 5 Nano, pack experts_mxfp4.stide
  auto-profile [--qwen4 | --nemochonk] [--vram-headroom-gb GB] [--prompt-headroom] [--no-prompt] [--force] [--dry-run]   Probe GPU/VRAM/RAM and generate an optimal .env
  serve [env-file]                               Start OpenAI-compatible server (http://127.0.0.1:8000) + /expert-map
  run ...     Generate from the CLI (e.g. ./smalltide.sh run -p "Hello" -n 256)
  probe       Verify GPU driver (CUDA / HIP), device, embedded kernels, and DMA bandwidth
  vram-probe  Measure VRAM allocation bandwidth chunk by chunk
  bench-gpu   Run GPU kernel verification and GPU microbenchmarks
  bench ...   Run bench/bench.py against the running server
  test ...    Headless-check the built-in chat page against the running server
  pack        Build 4KB-aligned experts.stide from model-00001-of-00001.safetensors
  build       Compile smalltide-cli from source (requires Rust + CUDA Toolkit nvcc or ROCm hipcc)
EOF
}

cmd_setup() {
    local exe serve_after=0 force_profile=0 use_stock=0 custom_repo="" hf_token="" vram_headroom_gb="${SMALLTIDE_VRAM_HEADROOM_GB:-}" no_prompt=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --serve)             serve_after=1 ;;
            --force)             force_profile=1 ;;
            --stock)             use_stock=1 ;;
            --no-prompt|--non-interactive|-y|--yes) no_prompt=1 ;;
            --vram-headroom-gb)  shift; vram_headroom_gb="${1:?--vram-headroom-gb needs a value in GiB}" ;;
            --vram-headroom-gb=*) vram_headroom_gb="${1#*=}" ;;
            --repo)              shift; custom_repo="${1:-}" ;;
            --hf-token)          shift; hf_token="${1:-}" ;;
            --hf-token=*)        hf_token="${1#*=}" ;;
            *) die "unknown setup option: $1" ;;
        esac
        shift
    done

    exe="$(resolve_exe)"
    echo
    echo "[setup] 1/3 Probing GPU, free VRAM, and host RAM to generate .env..."
    local ap_args=(auto-profile --out "$ROOT/.env")
    [[ "$force_profile" -eq 1 ]] && ap_args+=(--force)
    [[ "$use_stock" -eq 1 ]] && ap_args+=(--stock)
    if [[ -n "$vram_headroom_gb" ]]; then
        ap_args+=(--vram-headroom-gb "$vram_headroom_gb")
    elif [[ "$no_prompt" -eq 1 ]]; then
        ap_args+=(--non-interactive)
    else
        ap_args+=(--prompt-headroom)
    fi
    "$exe" "${ap_args[@]}" || die "GPU probe / auto-profile failed. SmallTide needs an NVIDIA CUDA GPU (RTX 30/40/50 or RTX PRO, 16 GB+, libcuda.so.1) or an AMD Radeon RDNA 4 card (RX 9070 / RX 9060 16 GB, ROCm HIP runtime)."

    local model_dir dflash2_dir st_path tok_path df_path
    model_dir="$(resolve_model_dir)"
    if [[ -n "${SMALLTIDE_DFLASH2_DIR:-}" ]]; then
        if [[ "$SMALLTIDE_DFLASH2_DIR" == /* ]]; then dflash2_dir="$SMALLTIDE_DFLASH2_DIR"; else dflash2_dir="$ROOT/$SMALLTIDE_DFLASH2_DIR"; fi
    else
        dflash2_dir="$(dirname "$model_dir")/Inkling-2-Mini-DFlash2"
    fi

    st_path="$model_dir/model-00001-of-00001.safetensors"
    tok_path="$model_dir/tokenizer.json"
    df_path="$dflash2_dir/model.safetensors"
    local have_base=0 have_df=0
    if [[ -f "$st_path" && -f "$tok_path" ]] && [[ "$(stat -c %s "$st_path")" -gt 16106127360 ]]; then
        have_base=1
    fi
    if [[ -f "$df_path" ]] && [[ "$(stat -c %s "$df_path")" -gt 524288000 ]]; then
        have_df=1
    fi

    echo
    if [[ "$have_base" -eq 1 && "$have_df" -eq 1 ]]; then
        echo "[setup] 2/3 Checkpoint and DFlash 2 drafter already present in $model_dir (skipping download)"
    else
        local dl_args=(--out-dir "$model_dir")
        if [[ -n "$custom_repo" ]]; then
            dl_args+=(--repo "$custom_repo")
        elif [[ "$use_stock" -eq 1 ]]; then
            dl_args+=(--repo thinkingmachines/Inkling-2-Mini)
        fi
        [[ -n "$hf_token" ]] && dl_args+=(--hf-token "$hf_token")
        echo "[setup] 2/3 Downloading Inkling-2-Mini weights into $model_dir ..."
        "$ROOT/scripts/download_inkling2.sh" "${dl_args[@]}" || die "Download failed"
    fi

    local pack_path="$model_dir/experts.stide"
    echo
    if [[ -f "$pack_path" ]]; then
        local pack_gb
        pack_gb="$(awk -v b="$(stat -c %s "$pack_path")" 'BEGIN { printf "%.2f", b / 1073741824 }')"
        echo "[setup] 3/3 Packed expert store already exists: $pack_path ($pack_gb GB)"
    else
        echo "[setup] 3/3 Packing 3,072 routed experts into 4KB-aligned $pack_path (~15s)..."
        "$exe" pack "$st_path" "$pack_path" || die "Packing experts.stide failed"
    fi

    echo
    if [[ "$serve_after" -eq 1 ]]; then
        echo "[setup] Starting SmallTide server using .env ..."
        exec "$exe" serve
    else
        echo "[setup] Done! Start SmallTide anytime with:"
        echo "  ./smalltide.sh serve"
        echo "Then open http://127.0.0.1:8000/expert-map or connect any OpenAI client to http://127.0.0.1:8000/v1"
    fi
}

cmd_setup_qwen4() {
    local exe serve_after=0 force_profile=0 use_stock=0 skip_dflash2=0 custom_repo="" hf_token="" vram_headroom_gb="${SMALLTIDE_VRAM_HEADROOM_GB:-}" no_prompt=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --serve)             serve_after=1 ;;
            --force)             force_profile=1 ;;
            --stock)             use_stock=1 ;;
            --skip-dflash2)      skip_dflash2=1 ;;
            --no-prompt|--non-interactive|-y|--yes) no_prompt=1 ;;
            --vram-headroom-gb)  shift; vram_headroom_gb="${1:?--vram-headroom-gb needs a value in GiB}" ;;
            --vram-headroom-gb=*) vram_headroom_gb="${1#*=}" ;;
            --repo)              shift; custom_repo="${1:-}" ;;
            --hf-token)          shift; hf_token="${1:-}" ;;
            --hf-token=*)        hf_token="${1#*=}" ;;
            *) die "unknown setup-qwen4 option: $1" ;;
        esac
        shift
    done

    exe="$(resolve_exe)"
    local qwen_env="$ROOT/.env.qwen4"
    echo
    echo "[setup-qwen4] 1/3 Probing GPU, free VRAM, and host RAM to generate .env.qwen4..."
    local ap_args=(auto-profile --qwen4 --out "$qwen_env")
    [[ "$force_profile" -eq 1 ]] && ap_args+=(--force)
    [[ "$use_stock" -eq 1 ]] && ap_args+=(--stock)
    [[ "$skip_dflash2" -eq 1 ]] && ap_args+=(--skip-dflash2)
    if [[ -n "$vram_headroom_gb" ]]; then
        ap_args+=(--vram-headroom-gb "$vram_headroom_gb")
    elif [[ "$no_prompt" -eq 1 ]]; then
        ap_args+=(--non-interactive)
    else
        ap_args+=(--prompt-headroom)
    fi
    "$exe" "${ap_args[@]}" || die "GPU probe / auto-profile failed. SmallTide needs an NVIDIA CUDA GPU (RTX 30/40/50 or RTX PRO, 16 GB+, libcuda.so.1) or an AMD Radeon RDNA 4 card (RX 9070 / RX 9060 16 GB, ROCm HIP runtime)."

    if [[ ! -f "$ROOT/.env" ]]; then
        cp -p "$qwen_env" "$ROOT/.env"
        echo "[setup-qwen4] Also copied .env.qwen4 -> .env (default profile)"
    fi

    local default_qwen_rel="models/Qwen4-35B-A3B-Unbound-NVFP4"
    [[ "$use_stock" -eq 1 ]] && default_qwen_rel="models/Qwen4-35B-A3B-NVFP4"
    local model_rel dflash2_rel model_dir dflash2_dir
    model_rel="${SMALLTIDE_MODEL_DIR:-$(read_dotenv_value "$qwen_env" SMALLTIDE_MODEL_DIR "$default_qwen_rel")}"
    if [[ "$model_rel" == /* ]]; then model_dir="$model_rel"; else model_dir="$ROOT/$model_rel"; fi
    dflash2_rel="${SMALLTIDE_DFLASH2_DIR:-$(read_dotenv_value "$qwen_env" SMALLTIDE_DFLASH2_DIR models/Qwen4-35B-A3B-Dflash2)}"
    if [[ "$dflash2_rel" == /* ]]; then dflash2_dir="$dflash2_rel"; else dflash2_dir="$ROOT/$dflash2_rel"; fi

    local have_base=1 have_df=0 s shard
    if [[ ! -f "$model_dir/config.json" || ! -f "$model_dir/model.safetensors.index.json" ]] || { [[ ! -f "$model_dir/tokenizer.json" && ! -f "$model_dir/tokenizer-compat/tokenizer.json" ]]; }; then
        have_base=0
    else
        for s in 01 02 03 04 05 06 07 08 09 10 11; do
            shard="$model_dir/model-000${s}-of-00011.safetensors"
            if [[ ! -f "$shard" ]] || [[ "$(stat -c %s "$shard")" -lt 104857600 ]]; then
                have_base=0
                break
            fi
        done
    fi
    if [[ "$skip_dflash2" -eq 1 ]] || ([[ -f "$dflash2_dir/model.safetensors" ]] && [[ "$(stat -c %s "$dflash2_dir/model.safetensors")" -gt 524288000 ]]); then
        have_df=1
    fi

    echo
    if [[ "$have_base" -eq 1 && "$have_df" -eq 1 ]]; then
        echo "[setup-qwen4] 2/3 Qwen4 checkpoint and DFlash 2 drafter already present in $model_dir (skipping download)"
    else
        local dl_args=(--out-dir "$model_dir")
        if [[ -n "$custom_repo" ]]; then
            dl_args+=(--repo "$custom_repo")
        elif [[ "$use_stock" -eq 1 ]]; then
            dl_args+=(--repo RadixArk/Qwen4-35B-A3B-NVFP4)
        fi
        [[ -n "$hf_token" ]] && dl_args+=(--hf-token "$hf_token")
        [[ "$skip_dflash2" -eq 1 ]] && dl_args+=(--skip-dflash2)
        echo "[setup-qwen4] 2/3 Downloading Qwen4 NVFP4 weights into $model_dir ..."
        "$ROOT/scripts/download_qwen4.sh" "${dl_args[@]}" || die "Download failed"
    fi

    echo
    if [[ "$serve_after" -eq 1 ]]; then
        echo "[setup-qwen4] 3/3 Starting SmallTide Qwen4 server using .env.qwen4 (first launch auto-packs experts_nvfp4.stide)..."
        exec "$exe" serve "$qwen_env"
    else
        echo "[setup-qwen4] 3/3 Done! Start SmallTide Qwen4 anytime with:"
        echo "  ./smalltide.sh serve .env.qwen4"
        echo "Then open http://127.0.0.1:8000/expert-map or connect any OpenAI client to http://127.0.0.1:8000/v1"
    fi
}

cmd_setup_nano() {
    local exe serve_after=0 force_profile=0 repack=0 no_space_check=0 custom_repo="" hf_token="" custom_model_dir="" vram_headroom_gb="${SMALLTIDE_VRAM_HEADROOM_GB:-}" no_prompt=0
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --serve)             serve_after=1 ;;
            --force)             force_profile=1 ;;
            --repack)            repack=1 ;;
            --no-space-check)    no_space_check=1 ;;
            --no-prompt|--non-interactive|-y|--yes) no_prompt=1 ;;
            --vram-headroom-gb)  shift; vram_headroom_gb="${1:?--vram-headroom-gb needs a value in GiB}" ;;
            --vram-headroom-gb=*) vram_headroom_gb="${1#*=}" ;;
            --repo)              shift; custom_repo="${1:?--repo needs a value}" ;;
            --hf-token)          shift; hf_token="${1:?--hf-token needs a value}" ;;
            --hf-token=*)        hf_token="${1#*=}" ;;
            --model-dir)         shift; custom_model_dir="${1:?--model-dir needs a path}" ;;
            --model-dir=*)       custom_model_dir="${1#*=}" ;;
            *) die "unknown setup-nano option: $1" ;;
        esac
        shift
    done

    exe="$(resolve_exe)"
    local nano_env="$ROOT/.env.nemochonk"
    echo
    echo "[setup-nano] 1/4 Probing GPU, free VRAM, and host RAM to generate .env.nemochonk..."
    local ap_args=(auto-profile --nemochonk --out "$nano_env")
    [[ "$force_profile" -eq 1 ]] && ap_args+=(--force)
    [[ -n "$custom_model_dir" ]] && ap_args+=(--model-dir "$custom_model_dir")
    if [[ -n "$vram_headroom_gb" ]]; then
        ap_args+=(--vram-headroom-gb "$vram_headroom_gb")
    elif [[ "$no_prompt" -eq 1 ]]; then
        ap_args+=(--non-interactive)
    else
        ap_args+=(--prompt-headroom)
    fi
    "$exe" "${ap_args[@]}" || die "GPU probe / auto-profile failed. SmallTide needs an NVIDIA CUDA GPU (RTX 30/40/50 or RTX PRO, 16 GB+, libcuda.so.1) or an AMD Radeon RDNA 4 card (RX 9070 / RX 9060 16 GB, ROCm HIP runtime)."

    # An existing .env.nemochonk is kept as is; regenerate it when --model-dir names another folder,
    # so `serve .env.nemochonk` loads the checkpoint this setup prepares.
    if [[ -n "$custom_model_dir" && "$force_profile" -eq 0 && "$(read_dotenv_value "$nano_env" SMALLTIDE_MODEL_DIR "")" != "$custom_model_dir" ]]; then
        echo "[setup-nano] --model-dir differs from .env.nemochonk; regenerating it..."
        "$exe" "${ap_args[@]}" --force || die "auto-profile failed"
    fi

    if [[ ! -f "$ROOT/.env" ]]; then
        cp -p "$nano_env" "$ROOT/.env"
        echo "[setup-nano] Also copied .env.nemochonk -> .env (default profile)"
    fi

    local model_rel model_dir
    model_rel="${custom_model_dir:-$(read_dotenv_value "$nano_env" SMALLTIDE_MODEL_DIR models/NemoChonk-Nano-95B-A7B-Preview)}"
    if [[ "$model_rel" == /* ]]; then model_dir="$model_rel"; else model_dir="$ROOT/$model_rel"; fi
    mkdir -p "$model_dir"

    local stide="$model_dir/experts_mxfp4.stide" all_present=1 f have_base=0 have_pack=0
    for f in params.json tekken.json consolidated.safetensors.index.json \
        consolidated-00001-of-00004.safetensors consolidated-00002-of-00004.safetensors \
        consolidated-00003-of-00004.safetensors consolidated-00004-of-00004.safetensors; do
        [[ -s "$model_dir/$f" ]] || { all_present=0; break; }
    done
    # The download script writes the marker only once every file finished. A checkpoint fetched some
    # other way counts as complete when it was already packed (packing reads every shard).
    if [[ "$all_present" -eq 1 ]] && [[ -f "$model_dir/.smalltide-download-complete" || -f "$stide" ]]; then
        have_base=1
    fi
    [[ -f "$stide" && "$repack" -eq 0 ]] && have_pack=1

    # Shards (~63.3 GB) + experts_mxfp4.stide (~49.7 GB) + ~2 GB slack, minus what is already there.
    if [[ "$no_space_check" -eq 0 && ! ( "$have_base" -eq 1 && "$have_pack" -eq 1 ) ]]; then
        local free_b have_b need_b
        free_b="$(df -PB1 "$model_dir/" 2>/dev/null | awk 'NR==2 {print $4}')"
        local skip_name="/"
        [[ "$repack" -eq 1 ]] && skip_name="experts_mxfp4.stide"
        have_b="$(find -L "$model_dir" -maxdepth 1 -type f ! -name "$skip_name" -printf '%s\n' 2>/dev/null | awk '{s+=$1} END {print s+0}')"
        if [[ "$free_b" =~ ^[0-9]+$ ]]; then
            need_b=$((115000000000 - have_b))
            [[ "$need_b" -lt 0 ]] && need_b=0
            [[ "$repack" -eq 1 && "$need_b" -lt 50000000000 ]] && need_b=50000000000
            if [[ "$free_b" -lt "$need_b" ]]; then
                die "$(printf 'Not enough free disk space for %s: %.1f GB free, about %.1f GB more needed for Mistral 5 Nano (shards + packed experts). Free some space or pass --model-dir DIR on another disk (or --no-space-check to skip this check).' "$model_dir" "$(awk "BEGIN {print $free_b/1e9}")" "$(awk "BEGIN {print $need_b/1e9}")")"
            fi
        else
            echo "[setup-nano] warning: could not check free disk space for $model_dir; continuing." >&2
        fi
    fi

    echo
    if [[ "$have_base" -eq 1 ]]; then
        echo "[setup-nano] 2/4 Mistral 5 Nano checkpoint already present in $model_dir (skipping download)"
    else
        [[ -f "$ROOT/scripts/download_nemochonk.sh" ]] || die "scripts/download_nemochonk.sh not found. This SmallTide folder predates Mistral 5 Nano support; update it (re-run the installer with --force)."
        local dl_args=(--out-dir "$model_dir")
        [[ -n "$custom_repo" ]] && dl_args+=(--repo "$custom_repo")
        [[ -n "$hf_token" ]] && dl_args+=(--hf-token "$hf_token")
        echo "[setup-nano] 2/4 Downloading Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview, ~63 GB) into $model_dir ..."
        bash "$ROOT/scripts/download_nemochonk.sh" "${dl_args[@]}" || die "Download failed"
    fi

    echo
    if [[ "$have_pack" -eq 1 ]]; then
        echo "[setup-nano] 3/4 Checking packed expert store $stide ..."
    else
        echo "[setup-nano] 3/4 Packing 14,848 MXFP4 routed experts into 4KB-aligned $stide (~46 GiB, a few minutes)..."
    fi
    local pack_args=(pack-nemochonk "$model_dir")
    [[ "$repack" -eq 1 ]] && pack_args+=(--force)
    "$exe" "${pack_args[@]}" || die "Packing experts_mxfp4.stide failed"

    echo
    if [[ "$serve_after" -eq 1 ]]; then
        echo "[setup-nano] 4/4 Starting SmallTide Mistral 5 Nano server using .env.nemochonk ..."
        exec "$exe" serve "$nano_env"
    else
        echo "[setup-nano] 4/4 Done! Start SmallTide Mistral 5 Nano anytime with:"
        echo "  ./smalltide.sh serve .env.nemochonk"
        echo "Then open http://127.0.0.1:8000/expert-map or connect any OpenAI client to http://127.0.0.1:8000/v1 (model: mistral-nano)"
    fi
}

cmd_update() {
    local local_tar=""
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --from | --tar) [[ $# -ge 2 ]] || die "$1 needs a path"; local_tar="$2"; shift 2 ;;
            --from=* | --tar=*) local_tar="${1#*=}"; shift ;;
            *) shift ;;
        esac
    done

    local tmp_dir
    tmp_dir="$(mktemp -d)"
    trap 'rm -rf "$tmp_dir"' RETURN

    local tar_file="$local_tar"
    if [[ -z "$tar_file" ]]; then
        echo "[update] Checking latest SmallTide Linux release on GitHub..."
        local url
        url="$(curl -fsSL -H 'User-Agent: SmallTide-Updater' https://api.github.com/repos/raspy135/SmallTide/releases/latest \
            | grep -oE 'https://[^"]+linux-x64[^"]+\.tar\.gz' | head -n1 || true)"
        [[ -n "$url" ]] || die "No Linux .tar.gz asset found in the latest GitHub Release."
        tar_file="$tmp_dir/smalltide-linux.tar.gz"
        echo "[update] Downloading $(basename "$url")..."
        curl -fL "$url" -o "$tar_file" || die "Download failed"
    else
        [[ -f "$tar_file" ]] || die "Archive not found: $tar_file"
        echo "[update] Updating from local archive: $tar_file"
    fi

    mkdir -p "$tmp_dir/extracted"
    tar -xzf "$tar_file" -C "$tmp_dir/extracted"
    local src_root="$tmp_dir/extracted"
    local first_sub
    first_sub="$(find "$tmp_dir/extracted" -mindepth 1 -maxdepth 1 -type d | head -n1 || true)"
    if [[ -n "$first_sub" && -f "$first_sub/smalltide-cli" ]]; then
        src_root="$first_sub"
    fi
    [[ -f "$src_root/smalltide-cli" ]] || die "Archive does not contain smalltide-cli"

    cp -a "$src_root/." "$ROOT/"
    chmod 755 "$ROOT/smalltide-cli" "$ROOT/smalltide.sh" 2>/dev/null || true
    local new_ver="unknown"
    [[ -f "$ROOT/VERSION" ]] && new_ver="$(tr -d '[:space:]' < "$ROOT/VERSION")"
    echo "[update] Updated SmallTide cleanly to v$new_ver (models/ and .env* preserved)."
}

main() {
    local command="${1:-help}"
    [[ $# -gt 0 ]] && shift
    cd "$ROOT"

    case "${command,,}" in
        help | -h | --help)
            show_help
            ;;
        build)
            [[ -f "$ROOT/Cargo.toml" ]] || die "Cargo.toml not found here. This looks like a pre-built release package (no build needed!)."
            if [[ -x "$ROOT/scripts/build.sh" ]]; then
                exec "$ROOT/scripts/build.sh" "$@"
            fi
            exec cargo build --release -p smalltide-cli "$@"
            ;;
        setup)
            cmd_setup "$@"
            ;;
        setup-qwen4)
            cmd_setup_qwen4 "$@"
            ;;
        setup-nano | setup-nemochonk | setup-mistral5)
            cmd_setup_nano "$@"
            ;;
        update)
            cmd_update "$@"
            ;;
        pack)
            local exe
            exe="$(resolve_exe)"
            if [[ $# -ge 2 ]]; then
                exec "$exe" pack "$@"
            fi
            local model_dir
            model_dir="$(resolve_model_dir)"
            exec "$exe" pack "$model_dir/model-00001-of-00001.safetensors" "$model_dir/experts.stide"
            ;;
        bench)
            local py
            py="$(find_python)"
            [[ -f "$ROOT/bench/bench.py" ]] || die "bench/bench.py not found."
            exec "$py" "$ROOT/bench/bench.py" "$@"
            ;;
        test)
            local py
            py="$(find_python)"
            [[ -f "$ROOT/tools/test_chat_page_headless.py" ]] || die "tools/test_chat_page_headless.py not found."
            exec "$py" "$ROOT/tools/test_chat_page_headless.py" "$@"
            ;;
        *)
            # serve, run, probe, vram-probe, bench-gpu and any other smalltide-cli command
            local exe
            exe="$(resolve_exe)"
            exec "$exe" "$command" "$@"
            ;;
    esac
}

main "$@"
