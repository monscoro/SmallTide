#!/usr/bin/env bash
# Resumable Mistral 5 Nano Unbound (Mistral-5-Nano-95B-A7B-Unbound) download for Linux,
# via the Hugging Face `hf` CLI (huggingface_hub). `hf download` resumes incomplete files,
# so simply re-run this script after an interruption.
# The Unbound repo is a drop-in native MXFP4/MXFP8 checkpoint with the same file layout as the
# stock mistralai/NemoChonk-Nano-95B-A7B-Preview (params.json, tekken.json, 4 consolidated shards),
# so no conversion is needed - SmallTide loads it with the normal nemochonk engine. Do NOT use the
# GGUF sibling (Mistral-5-Nano-95B-A7B-Unbound-GGUF): SmallTide does not read GGUF for this model.
#
# Usage: scripts/download_nemochonk_unbound.sh [--out-dir DIR] [--repo HF_REPO] [--hf-token TOKEN] [--parallel N]
#   HF_TOKEN                           optional, for higher Hugging Face rate limits and faster downloads
#   SMALLTIDE_NEMOCHONK_UNBOUND_HF_REPO  Hugging Face repo (default: nokeepai/Mistral-5-Nano-95B-A7B-Unbound)
#   SMALLTIDE_MODEL_DIR                default output directory (relative to the repository root)
#   SMALLTIDE_KEEP_COMPRESSION=1       keep btrfs compression on the model directory
#
# After downloading, pack the MXFP4 experts once: smalltide-cli pack-nemochonk <out-dir>
# Keep the consolidated-*.safetensors shards: the dense weights are loaded from them at runtime.
# Use a separate output directory from the stock checkpoint: the shard file names are identical,
# so mixing both in one folder (and resuming) would corrupt the weights.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() { echo "[Download] error: $*" >&2; exit 1; }
abs_path() { if [[ "$1" == /* ]]; then printf '%s\n' "$1"; else printf '%s\n' "$REPO_ROOT/$1"; fi; }

OUT_DIR=""
HF_REPO="${SMALLTIDE_NEMOCHONK_UNBOUND_HF_REPO:-nokeepai/Mistral-5-Nano-95B-A7B-Unbound}"
HF_TOKEN_VAL="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
PARALLEL=8
while [[ $# -gt 0 ]]; do
    case "$1" in
        --out-dir) [[ $# -ge 2 ]] || die "--out-dir needs a value"; OUT_DIR="$2"; shift 2 ;;
        --out-dir=*) OUT_DIR="${1#*=}"; shift ;;
        --repo) [[ $# -ge 2 ]] || die "--repo needs a value"; HF_REPO="$2"; shift 2 ;;
        --repo=*) HF_REPO="${1#*=}"; shift ;;
        --hf-token) [[ $# -ge 2 ]] || die "--hf-token needs a value"; HF_TOKEN_VAL="$2"; shift 2 ;;
        --hf-token=*) HF_TOKEN_VAL="${1#*=}"; shift ;;
        --parallel) [[ $# -ge 2 ]] || die "--parallel needs a value"; PARALLEL="$2"; shift 2 ;;
        --parallel=*) PARALLEL="${1#*=}"; shift ;;
        -h | --help) sed -n '2,18p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done
[[ "$PARALLEL" =~ ^[0-9]+$ && "$PARALLEL" -ge 1 ]] || die "--parallel must be a positive integer"

# Pass the token via the environment (hf reads HF_TOKEN), never as a command-line argument.
[[ -n "$HF_TOKEN_VAL" ]] && export HF_TOKEN="$HF_TOKEN_VAL"

if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="$(abs_path "${SMALLTIDE_MODEL_DIR:-models/${HF_REPO##*/}}")"
fi

# `hf` (huggingface_hub >= 1.x CLI) is preferred; fall back to the deprecated huggingface-cli,
# whose `download` subcommand takes the same arguments.
HF_CMD=""
if command -v hf >/dev/null 2>&1; then
    HF_CMD="hf"
elif command -v huggingface-cli >/dev/null 2>&1; then
    HF_CMD="huggingface-cli"
else
    die "neither 'hf' nor 'huggingface-cli' was found on PATH (install it with: pip install -U 'huggingface_hub[cli]')."
fi

# SmallTide streams experts with O_DIRECT so they bypass the page cache.
# On btrfs, compressed files are always read through the page cache; disable compression first.
prepare_dir() {
    local dir="$1"
    mkdir -p "$dir"
    [[ "${SMALLTIDE_KEEP_COMPRESSION:-0}" == "1" ]] && return 0
    command -v findmnt >/dev/null 2>&1 || return 0
    [[ "$(findmnt -no FSTYPE -T "$dir" 2>/dev/null)" == "btrfs" ]] || return 0
    if command -v btrfs >/dev/null 2>&1 && btrfs property set "$dir" compression none 2>/dev/null; then
        echo "[Download] btrfs: compression disabled on $dir (new files are stored uncompressed)"
    else
        echo "[Download] warning: $dir is on btrfs and compression could not be disabled;" >&2
        echo "[Download]          run 'btrfs property set \"$dir\" compression none' before downloading." >&2
    fi
}
prepare_dir "$OUT_DIR"

# Explicit file list (not a whole-repo snapshot): skips the repo's README, charts and LICENSE files,
# which SmallTide does not need at runtime.
FILES=(
    params.json
    tekken.json
    consolidated.safetensors.index.json
    consolidated-00001-of-00004.safetensors
    consolidated-00002-of-00004.safetensors
    consolidated-00003-of-00004.safetensors
    consolidated-00004-of-00004.safetensors
)

# Written only after every file finished, so callers can tell a complete download from a
# partially resumed one (hf writes straight into the final file names with --local-dir).
MARKER="$OUT_DIR/.smalltide-download-complete"
rm -f "$MARKER"

echo "[Download] Target directory: $OUT_DIR"
echo "[Download] Source: https://huggingface.co/$HF_REPO (4 consolidated shards via $HF_CMD, resumable, max-workers=$PARALLEL)"
echo "[Download] Disk: plan ~115 GB for the shards plus the packed experts_mxfp4.stide (46.3 GiB)."
if [[ -n "$HF_TOKEN_VAL" ]]; then
    echo "[Download] Auth: using Hugging Face token (higher rate limits & faster downloads)"
else
    echo "[Download] Tip: no HF token set; Hugging Face throttles unauthenticated downloads."
    echo "[Download]      Pass --hf-token hf_... (or set HF_TOKEN) and re-run to resume much faster."
fi

# hf download resumes incomplete files on re-run, so retry the whole download a few times
# if it dies mid-transfer before giving up.
ATTEMPTS="${SMALLTIDE_DOWNLOAD_ATTEMPTS:-10}"
rc=1
for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
    rc=0
    "$HF_CMD" download "$HF_REPO" "${FILES[@]}" --local-dir "$OUT_DIR" --max-workers "$PARALLEL" || rc=$?
    [[ "$rc" -eq 0 ]] && break
    echo "[Download] $HF_CMD exited $rc (attempt $attempt/$ATTEMPTS); resuming in 15 s..." >&2
    sleep 15
done
[[ "$rc" -eq 0 ]] || die "$HF_CMD failed while downloading $HF_REPO (exit $rc after $ATTEMPTS attempts)"

for f in "${FILES[@]}"; do
    [[ -s "$OUT_DIR/$f" ]] || die "$f is missing or empty after download"
done
date -u +%Y-%m-%dT%H:%M:%SZ > "$MARKER"

echo "[Download] All ${HF_REPO##*/} files completed!"
echo "[Download] Next: smalltide-cli pack-nemochonk \"$OUT_DIR\"  (writes experts_mxfp4.stide; keep the safetensors)"
