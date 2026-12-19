#!/usr/bin/env bash
# Builds a self-contained Linux release archive for SmallTide (no Rust, CUDA Toolkit, or ROCm SDK
# needed by end users). Linux counterpart of package-release.ps1.
#
# Usage:
#   scripts/package-release.sh --backend cuda [--cuda-arch sm_121,sm_120,sm_89,sm_86,sm_80] [--skip-build] [--no-probe] [--target-dir DIR]
#   scripts/package-release.sh --backend hip  [--arch gfx1201,gfx1200] [--skip-build] [--no-probe] [--target-dir DIR]

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() { echo "[package] error: $*" >&2; exit 1; }

SKIP_BUILD=0
NO_PROBE=0
BACKEND="cuda"
BACKEND_EXPLICIT=0
ARCH="gfx1201,gfx1200"
HOST_ARCH="$(uname -m)"
if [[ "$HOST_ARCH" == "aarch64" || "$HOST_ARCH" == "arm64" ]]; then
    CUDA_ARCH="sm_121,sm_120,sm_89,sm_86,sm_80"
    PKG_CPU="aarch64"
else
    CUDA_ARCH="sm_120,sm_89,sm_86,sm_80"
    PKG_CPU="x86_64"
fi
TARGET_DIR=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --skip-build) SKIP_BUILD=1; shift ;;
        --no-probe) NO_PROBE=1; shift ;;
        --backend) [[ $# -ge 2 ]] || die "--backend needs cuda or hip"; BACKEND="${2,,}"; BACKEND_EXPLICIT=1; shift 2 ;;
        --arch) [[ $# -ge 2 ]] || die "--arch needs a value"; ARCH="$2"; [[ "$BACKEND_EXPLICIT" -eq 0 ]] && BACKEND="hip"; shift 2 ;;
        --cuda-arch) [[ $# -ge 2 ]] || die "--cuda-arch needs a value"; CUDA_ARCH="$2"; shift 2 ;;
        --target-dir) [[ $# -ge 2 ]] || die "--target-dir needs a value"; TARGET_DIR="$2"; shift 2 ;;
        -h | --help) sed -n '2,8p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done

[[ "$BACKEND" == "cuda" || "$BACKEND" == "hip" ]] || die "unsupported --backend '$BACKEND' (expected cuda or hip)"

cd "$REPO_ROOT"

VERSION="$(tr -d '[:space:]' < VERSION)"
[[ -n "$VERSION" ]] || die "VERSION file is empty."

CARGO_ARGS=(build --release -p smalltide-cli)
[[ -n "$TARGET_DIR" ]] && CARGO_ARGS+=(--target-dir "$TARGET_DIR")

if [[ "$SKIP_BUILD" -eq 0 ]]; then
    if [[ "$BACKEND" == "cuda" ]]; then
        echo "[package] Building CUDA ($PKG_CPU) release binary for $CUDA_ARCH ..."
        SMALLTIDE_CUDA_ARCH="$CUDA_ARCH" cargo "${CARGO_ARGS[@]}" || die "cargo build --release failed."
    else
        echo "[package] Building HIP ($PKG_CPU) release binary for $ARCH ..."
        SMALLTIDE_HIP_ARCH="$ARCH" cargo "${CARGO_ARGS[@]}" || die "cargo build --release failed."
    fi
fi

if [[ -z "$TARGET_DIR" ]]; then
    BASE_TARGET="$REPO_ROOT/target"
elif [[ "$TARGET_DIR" == /* ]]; then
    BASE_TARGET="$TARGET_DIR"
else
    BASE_TARGET="$REPO_ROOT/$TARGET_DIR"
fi
EXE_PATH="$BASE_TARGET/release/smalltide-cli"
[[ -x "$EXE_PATH" ]] || die "Release binary not found at $EXE_PATH"

if [[ "$NO_PROBE" -eq 0 ]]; then
    if [[ "$BACKEND" == "cuda" ]]; then
        echo "[package] Verifying embedded .cubin kernels via probe..."
        probe_out="$("$EXE_PATH" probe 2>&1)" || die "smalltide-cli probe failed:"$'\n'"$probe_out"
        cubin_line="$(grep -E 'Embedded CUBIN[[:space:]]*:[[:space:]]*sm_[0-9]+' <<<"$probe_out" | head -n1 || true)"
        [[ -n "$cubin_line" ]] || die "Embedded CUBIN is missing or 0 bytes! Rebuild with NVIDIA CUDA Toolkit (nvcc) installed."
        echo "[package] $cubin_line"
    else
        echo "[package] Verifying embedded .hsaco kernels via probe..."
        probe_out="$("$EXE_PATH" probe 2>&1)" || die "smalltide-cli probe failed:"$'\n'"$probe_out"
        hsaco_line="$(grep -E 'Embedded HSACO[[:space:]]*:[[:space:]]*[0-9]+[[:space:]]*bytes' <<<"$probe_out" | head -n1 || true)"
        hsaco_bytes="$(grep -oE '[0-9]+' <<<"$hsaco_line" | head -n1 || true)"
        if [[ -z "$hsaco_bytes" || "$hsaco_bytes" -le 0 ]]; then
            die "Embedded HSACO is 0 bytes! Rebuild with ROCm hipcc installed before releasing."
        fi
        echo "[package] $hsaco_line"
    fi
fi

if [[ "$BACKEND" == "cuda" ]]; then
    PKG_TAG="cuda"
else
    PKG_TAG="$(cut -d, -f1 <<<"$ARCH" | tr -d '[:space:]')"
fi
PKG_NAME="smalltide-v$VERSION-linux-$PKG_CPU-$PKG_TAG"
DIST_DIR="$REPO_ROOT/dist"
STAGE_DIR="$DIST_DIR/$PKG_NAME"
TAR_PATH="$DIST_DIR/$PKG_NAME.tar.gz"
SHA_PATH="$TAR_PATH.sha256"

rm -rf "$STAGE_DIR"
rm -f "$TAR_PATH" "$SHA_PATH"
mkdir -p "$STAGE_DIR/scripts" "$STAGE_DIR/profiles" "$STAGE_DIR/bench"

# Core binary (self-contained, with embedded CUDA cubins and/or HIP hsaco kernels)
install -m 755 "$EXE_PATH" "$STAGE_DIR/smalltide-cli"

# Launcher, config templates, docs & license
for f in smalltide.sh .env.inkling2.cuda-16gb-headless.example .env.inkling2.cuda-16gb-monitor.example .env.inkling2.cuda-24gb.example .env.inkling2.rtx-5090.example .env.inkling2.rtx-pro-6000.example .env.inkling2.dgx-spark.example .env.inkling2.headless.example .env.inkling2.monitor.example .env.qwen4.cuda-16gb-headless.example .env.qwen4.cuda-16gb-monitor.example .env.qwen4.cuda-24gb.example .env.qwen4.rtx-5090.example .env.qwen4.rtx-pro-6000.example .env.qwen4.dgx-spark.example .env.qwen4.headless.example .env.qwen4.monitor.example .env.nemochonk.16gb-headless.example .env.nemochonk.16gb-monitor.example .env.nemochonk.24gb.example .env.nemochonk.32gb.example .env.nemochonk.rtx-pro-6000.example .env.nemochonk.dgx-spark.example .env.nemochonk.full.example README.md LICENSE LIMITATIONS.md CREDITS.md VERSION; do
    [[ -f "$f" ]] || die "Missing required release file: $f"
    cp -p "$f" "$STAGE_DIR/$f"
done
chmod 755 "$STAGE_DIR/smalltide.sh"

# Build provenance, so a downloaded bundle says which toolchain produced its kernels
commit="$(git -C "$REPO_ROOT" rev-parse HEAD 2>/dev/null || true)"
[[ -n "$commit" ]] || commit="${GITHUB_SHA:-unknown}"
{
    echo "SmallTide v$VERSION"
    echo "Commit       : $commit"
    echo "Built        : $(date -u +%Y-%m-%dT%H:%M:%SZ)"
    echo "Platform     : linux-$PKG_CPU ($BACKEND)"
    if [[ "$BACKEND" == "cuda" ]]; then
        nvcc_version="$(nvcc --version 2>/dev/null | grep -oE 'release [0-9]+\.[0-9]+, V[0-9.]+' | head -n1 || true)"
        echo "GPU kernels  : $CUDA_ARCH"
        echo "CUDA (nvcc)  : ${nvcc_version:-unknown}"
    else
        hip_version="$(hipcc --version 2>/dev/null | sed -n 's/^HIP version: //p' | head -n1 || true)"
        echo "GPU kernels  : $ARCH"
        echo "HIP (hipcc)  : ${hip_version:-not found, kernels may be empty}"
    fi
    echo "Rust         : $(rustc --version 2>/dev/null || echo unknown)"
    echo
    if [[ "$BACKEND" == "cuda" ]]; then
        echo "Runtime needs: an NVIDIA CUDA GPU and driver (libcuda.so.1 — no CUDA Toolkit required)."
    else
        echo "Runtime needs: an AMD RDNA 4 GPU and the ROCm HIP runtime (libamdhip64.so)."
    fi
    echo "Check with   : ./smalltide.sh probe"
} > "$STAGE_DIR/BUILD_INFO"

# Resumable model downloaders (curl only)
install -m 755 scripts/download_inkling2.sh "$STAGE_DIR/scripts/download_inkling2.sh"
install -m 755 scripts/download_qwen4.sh "$STAGE_DIR/scripts/download_qwen4.sh"
install -m 755 scripts/download_nemochonk.sh "$STAGE_DIR/scripts/download_nemochonk.sh"

# Fresh-start aggregate routing priors (floats only, no user data)
cp profiles/inkling2-mini-priors.json "$STAGE_DIR/profiles/"
cp profiles/nemochonk-nano-priors.json "$STAGE_DIR/profiles/"
if [[ -f profiles/qwen4-35b-a3b-priors.json ]]; then
    cp profiles/qwen4-35b-a3b-priors.json "$STAGE_DIR/profiles/"
fi

# Benchmark harness
cp bench/bench.py bench/edit_source.py.txt "$STAGE_DIR/bench/"

echo "[package] Creating $TAR_PATH ..."
tar -C "$DIST_DIR" -czf "$TAR_PATH" "$PKG_NAME"

hash="$(sha256sum "$TAR_PATH" | cut -d' ' -f1)"
echo "$hash  $PKG_NAME.tar.gz" > "$SHA_PATH"

size_mb="$(awk -v b="$(stat -c %s "$TAR_PATH")" 'BEGIN { printf "%.2f", b / 1048576 }')"
echo
echo "[package] Release bundle ready!"
echo "  Archive : $TAR_PATH ($size_mb MB)"
echo "  SHA256  : $hash"
echo "  Staging : $STAGE_DIR"
