#!/usr/bin/env bash
# One-line Linux installer for SmallTide (Qwen4-35B-A3B-NVFP4).
# Usage:
#   curl -fsSL https://raw.githubusercontent.com/raspy135/SmallTide/main/scripts/install-qwen4.sh | bash
# Options (via `bash -s -- ...` or env vars SMALLTIDE_DIR, SMALLTIDE_VRAM_HEADROOM_GB, SMALLTIDE_NO_SERVE=1, SMALLTIDE_BACKEND, SMALLTIDE_SKIP_DFLASH2=1):
#   --dir <path>             Install directory (default: ./SmallTide)
#   --vram-headroom-gb <gb>  Reserve VRAM free for OS/apps/games (skip interactive prompt)
#   --no-serve               Stop after setup without launching the server
#   --force                  Re-download release binaries and overwrite existing .env.qwen4
#   --skip-dflash2           Skip DFlash 2 drafter download and use Qwen4's built-in MTP drafter

set -euo pipefail

REPO="raspy135/SmallTide"
DIR="${SMALLTIDE_DIR:-$PWD/SmallTide}"
VRAM_HEADROOM_GB="${SMALLTIDE_VRAM_HEADROOM_GB:-}"
NO_SERVE="${SMALLTIDE_NO_SERVE:-0}"
FORCE=0
SKIP_DFLASH2="${SMALLTIDE_SKIP_DFLASH2:-0}"

while [[ $# -gt 0 ]]; do
    case "$1" in
        --dir)                shift; DIR="${1:?--dir requires a path}" ;;
        --vram-headroom-gb)   shift; VRAM_HEADROOM_GB="${1:?--vram-headroom-gb requires a value in GiB}" ;;
        --vram-headroom-gb=*) VRAM_HEADROOM_GB="${1#*=}" ;;
        --no-serve)           NO_SERVE=1 ;;
        --force)              FORCE=1 ;;
        --skip-dflash2)       SKIP_DFLASH2=1 ;;
        -h|--help)
            sed -n '2,11p' "$0"
            exit 0
            ;;
        *) echo "[install-qwen4] unknown option: $1" >&2; exit 2 ;;
    esac
    shift
done

die() { echo "[install-qwen4] error: $*" >&2; exit 1; }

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
echo "[install-qwen4] Detected GPU backend: $VENDOR ($ARCH_TAG)"
[[ "$IS_DGX_SPARK" -eq 1 ]] && echo "[install-qwen4] Detected NVIDIA GB10 (DGX Spark, sm_121 — 128 GB unified memory)"
echo "[install-qwen4] Install directory   : $DIR"

if [[ ! -x "$DIR/smalltide-cli" || ! -x "$DIR/smalltide.sh" || "$FORCE" -eq 1 ]]; then
    echo "[install-qwen4] Checking latest release at github.com/$REPO ..."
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

    if [[ -n "$ASSET_URL" ]]; then
        TMP_DIR="$(mktemp -d)"
        trap 'rm -rf "$TMP_DIR"' EXIT
        echo "[install-qwen4] Downloading $ASSET_URL ..."
        curl -fL --retry 3 --retry-delay 2 "$ASSET_URL" -o "$TMP_DIR/smalltide.tar.gz"
        mkdir -p "$TMP_DIR/out" "$DIR"
        tar -xzf "$TMP_DIR/smalltide.tar.gz" -C "$TMP_DIR/out"
        SUBDIRS=("$TMP_DIR/out"/*)
        if [[ "${#SUBDIRS[@]}" -eq 1 && -d "${SUBDIRS[0]}" ]]; then
            cp -a "${SUBDIRS[0]}/." "$DIR/"
        else
            cp -a "$TMP_DIR/out/." "$DIR/"
        fi
        chmod +x "$DIR/smalltide.sh" "$DIR/smalltide-cli" 2>/dev/null || true
    else
        echo "[install-qwen4] No pre-built Linux $ARCH_TAG $VENDOR tarball in latest release; falling back to source clone..."
        if [[ ! -d "$DIR/.git" ]]; then
            command -v git >/dev/null 2>&1 || die "git is required for source fallback"
            git clone "https://github.com/$REPO.git" "$DIR"
        fi
        chmod +x "$DIR/smalltide.sh"
        if [[ "$IS_DGX_SPARK" -eq 1 && -z "${SMALLTIDE_CUDA_ARCH:-}" ]]; then
            echo "[install-qwen4] Building specifically for DGX Spark (SMALLTIDE_CUDA_ARCH=sm_121)..."
            SMALLTIDE_CUDA_ARCH=sm_121 "$DIR/smalltide.sh" build
        else
            "$DIR/smalltide.sh" build
        fi
    fi
else
    echo "[install-qwen4] Existing SmallTide installation found in $DIR (pass --force to update)"
fi

SETUP_ARGS=(setup-qwen4)
[[ "$NO_SERVE" -eq 0 ]] && SETUP_ARGS+=(--serve)
[[ "$FORCE" -eq 1 ]] && SETUP_ARGS+=(--force)
[[ "$SKIP_DFLASH2" -eq 1 ]] && SETUP_ARGS+=(--skip-dflash2)
[[ -n "$VRAM_HEADROOM_GB" ]] && SETUP_ARGS+=(--vram-headroom-gb "$VRAM_HEADROOM_GB")

echo "[install-qwen4] Running SmallTide Qwen4 auto-setup..."
exec "$DIR/smalltide.sh" "${SETUP_ARGS[@]}"
