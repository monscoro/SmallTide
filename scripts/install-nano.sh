#!/usr/bin/env bash
# One-line Linux installer for SmallTide (Mistral 5 Nano, NemoChonk-Nano-95B-A7B-Preview).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-nano.sh | bash
# Options (via `bash -s -- ...` or env vars SMALLTIDE_DIR, SMALLTIDE_NANO_MODEL_DIR, SMALLTIDE_VRAM_HEADROOM_GB, SMALLTIDE_NO_SERVE=1, SMALLTIDE_BACKEND, HF_TOKEN):
#   --dir <path>             Install directory (default: ./SmallTide)
#   --model-dir <path>       Where to keep the checkpoint (default: <dir>/models/NemoChonk-Nano-95B-A7B-Preview)
#   --vram-headroom-gb <gb>  Reserve VRAM free for OS/apps/games (skip interactive prompt)
#   --no-serve               Stop after setup without launching the server
#   --force                  Re-download release binaries and overwrite an existing .env.nemochonk
# Plan ~115 GB of free disk space: ~63 GB of shards plus the packed experts_mxfp4.stide (~46 GiB).

set -euo pipefail

REPO="raspy135/SmallTide"
DIR="${SMALLTIDE_DIR:-$PWD/SmallTide}"
MODEL_DIR="${SMALLTIDE_NANO_MODEL_DIR:-}"
VRAM_HEADROOM_GB="${SMALLTIDE_VRAM_HEADROOM_GB:-}"
NO_SERVE="${SMALLTIDE_NO_SERVE:-0}"
FORCE=0

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)                shift; DIR="${1:?--dir requires a path}" ;;
        --model-dir)          shift; MODEL_DIR="${1:?--model-dir requires a path}" ;;
        --vram-headroom-gb)   shift; VRAM_HEADROOM_GB="${1:?--vram-headroom-gb requires a value in GiB}" ;;
        --vram-headroom-gb=*) VRAM_HEADROOM_GB="${1#*=}" ;;
        --no-serve)           NO_SERVE=1 ;;
        --force)              FORCE=1 ;;
        -h|--help)
            sed -n '2,12p' "$0"
            exit 0
            ;;
        *) echo "[install-nano] unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

die() { echo "[install-nano] error: $*" >&2; exit 1; }

# True when the SmallTide folder's launcher knows setup-nano (releases before Mistral 5 Nano support do not).
has_nano_support() { [[ -f "$1/smalltide.sh" ]] && grep -q 'cmd_setup_nano' "$1/smalltide.sh"; }

detect_vendor() {
    local pref="${SMALLTIDE_BACKEND:-auto}"
    case "${pref,,}" in
        cuda|nvidia) echo "cuda"; return ;;
        hip|amd|rocm) echo "hip"; return ;;
    esac
    if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
        echo "cuda"; return
    fi
    if command -v lspci >/dev/null 2>&1 && lspci | grep -iE 'VGA|3D|Display' | grep -qi 'NVIDIA'; then
        echo "cuda"; return
    fi
    if [[ -e /dev/kfd ]]; then
        echo "hip"; return
    fi
    if command -v lspci >/dev/null 2>&1 && lspci | grep -iE 'VGA|3D|Display' | grep -qiE 'AMD|ATI|Radeon'; then
        echo "hip"; return
    fi
    die "No supported NVIDIA CUDA or AMD Radeon RDNA 4 GPU detected. Set SMALLTIDE_BACKEND=cuda or hip to override."
}

VENDOR="$(detect_vendor)"
ARCH_TAG="$(uname -m)"
IS_DGX_SPARK=0
if [[ "$VENDOR" == "cuda" ]] && command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | grep -qiE 'GB10|DGX Spark'; then
    IS_DGX_SPARK=1
fi
echo "[install-nano] Detected GPU backend: $VENDOR ($ARCH_TAG)"
[[ "$IS_DGX_SPARK" -eq 1 ]] && echo "[install-nano] Detected NVIDIA GB10 (DGX Spark, sm_121, 128 GB unified memory)"
echo "[install-nano] Install directory   : $DIR"

NEED_BINARIES=0
if [[ ! -x "$DIR/smalltide-cli" || ! -x "$DIR/smalltide.sh" || "$FORCE" -eq 1 ]]; then
    NEED_BINARIES=1
elif ! has_nano_support "$DIR"; then
    echo "[install-nano] Existing SmallTide in $DIR predates Mistral 5 Nano support; updating..."
    NEED_BINARIES=1
fi

build_from_source() {
    chmod +x "$DIR/smalltide.sh"
    if [[ "$IS_DGX_SPARK" -eq 1 && -z "${SMALLTIDE_CUDA_ARCH:-}" ]]; then
        echo "[install-nano] Building specifically for DGX Spark (SMALLTIDE_CUDA_ARCH=sm_121)..."
        SMALLTIDE_CUDA_ARCH=sm_121 "$DIR/smalltide.sh" build
    else
        "$DIR/smalltide.sh" build
    fi
}

if [[ "$NEED_BINARIES" -eq 1 ]]; then
    if [[ -d "$DIR/.git" ]]; then
        # A source checkout: update it and rebuild instead of mixing in release binaries.
        echo "[install-nano] Source checkout found in $DIR; pulling the latest main and rebuilding..."
        git -C "$DIR" pull --ff-only || die "git pull failed in $DIR (commit or stash local changes first)"
        build_from_source
    else
        echo "[install-nano] Checking latest release at github.com/$REPO ..."
        RELEASE_JSON="$(curl -fsSL -H 'User-Agent: SmallTide-Installer' "https://api.github.com/repos/$REPO/releases/latest" || true)"
        ASSET_URL=""
        if [[ -n "$RELEASE_JSON" ]]; then
            case "$ARCH_TAG" in
                aarch64|arm64) ARCH_RE='(aarch64|arm64)' ;;
                *)             ARCH_RE='(x86_64|x64|amd64)' ;;
            esac
            if [[ "$VENDOR" == "cuda" ]]; then
                ASSET_URL="$(printf '%s\n' "$RELEASE_JSON" | grep -oE "https://[^\"]+linux[^\"]*${ARCH_RE}[^\"]*cuda[^\"]*\.tar\.gz" | head -n1 || true)"
            else
                ASSET_URL="$(printf '%s\n' "$RELEASE_JSON" | grep -oE "https://[^\"]+linux[^\"]*${ARCH_RE}[^\"]*(gfx1201|hip|rocm)[^\"]*\.tar\.gz" | head -n1 || true)"
                [[ -n "$ASSET_URL" ]] || ASSET_URL="$(printf '%s\n' "$RELEASE_JSON" | grep -oE "https://[^\"]+linux[^\"]*${ARCH_RE}[^\"]*\.tar\.gz" | grep -vi cuda | head -n1 || true)"
            fi
        fi

        SRC_ROOT=""
        if [[ -n "$ASSET_URL" ]]; then
            TMP_DIR="$(mktemp -d)"
            trap 'rm -rf "$TMP_DIR"' EXIT
            echo "[install-nano] Downloading $ASSET_URL ..."
            curl -fL --retry 3 --retry-delay 2 "$ASSET_URL" -o "$TMP_DIR/smalltide.tar.gz"
            mkdir -p "$TMP_DIR/out"
            tar -xzf "$TMP_DIR/smalltide.tar.gz" -C "$TMP_DIR/out"
            SUBDIRS=("$TMP_DIR/out"/*)
            if [[ "${#SUBDIRS[@]}" -eq 1 && -d "${SUBDIRS[0]}" ]]; then SRC_ROOT="${SUBDIRS[0]}"; else SRC_ROOT="$TMP_DIR/out"; fi
            if ! has_nano_support "$SRC_ROOT"; then
                echo "[install-nano] The latest release does not include Mistral 5 Nano support yet; building from source instead..."
                SRC_ROOT=""
            fi
        else
            echo "[install-nano] No pre-built Linux $ARCH_TAG $VENDOR tarball in latest release; building from source..."
        fi

        if [[ -n "$SRC_ROOT" ]]; then
            mkdir -p "$DIR"
            cp -a "$SRC_ROOT/." "$DIR/"
            chmod +x "$DIR/smalltide.sh" "$DIR/smalltide-cli" "$DIR/scripts/"*.sh 2>/dev/null || true
            rm -rf "$TMP_DIR"  # the EXIT trap never runs past the final exec
        else
            command -v git >/dev/null 2>&1 || die "git is required to build from source"
            if [[ -e "$DIR" && -n "$(ls -A "$DIR" 2>/dev/null)" ]]; then
                die "$DIR already holds an older SmallTide release. Move it aside (keep its models/ folder) or pass --dir <new folder>, then re-run."
            fi
            git clone "https://github.com/$REPO.git" "$DIR"
            build_from_source
        fi
    fi
else
    echo "[install-nano] Existing SmallTide installation found in $DIR (pass --force to update)"
fi

SETUP_ARGS=(setup-nano)
[[ "$NO_SERVE" -eq 0 ]] && SETUP_ARGS+=(--serve)
[[ "$FORCE" -eq 1 ]] && SETUP_ARGS+=(--force)
[[ -n "$MODEL_DIR" ]] && SETUP_ARGS+=(--model-dir "$MODEL_DIR")
[[ -n "$VRAM_HEADROOM_GB" ]] && SETUP_ARGS+=(--vram-headroom-gb "$VRAM_HEADROOM_GB")

echo "[install-nano] Running SmallTide Mistral 5 Nano auto-setup..."
exec "$DIR/smalltide.sh" "${SETUP_ARGS[@]}"
