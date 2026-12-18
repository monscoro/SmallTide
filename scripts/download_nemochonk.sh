#!/usr/bin/env bash
# Resumable Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) download for Linux.
# Same conventions as download_qwen4.sh: resumable curl, optional HF token, parallel shards.
#
# Usage: scripts/download_nemochonk.sh [--out-dir DIR] [--repo HF_REPO] [--hf-token TOKEN] [--parallel N]
#   HF_TOKEN                     optional, for higher Hugging Face rate limits and faster downloads
#   SMALLTIDE_NEMOCHONK_HF_REPO  Hugging Face repo (default: mistralai/NemoChonk-Nano-95B-A7B-Preview)
#   SMALLTIDE_MODEL_DIR          default output directory (relative to the repository root)
#   SMALLTIDE_KEEP_COMPRESSION=1 keep btrfs compression on the model directory
#
# After downloading, pack the MXFP4 experts once: smalltide-cli pack-nemochonk <out-dir>
# Keep the consolidated-*.safetensors shards: the dense weights are loaded from them at runtime.

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

die() { echo "[Download] error: $*" >&2; exit 1; }
abs_path() { if [[ "$1" == /* ]]; then printf '%s\n' "$1"; else printf '%s\n' "$REPO_ROOT/$1"; fi; }

OUT_DIR=""
HF_REPO="${SMALLTIDE_NEMOCHONK_HF_REPO:-mistralai/NemoChonk-Nano-95B-A7B-Preview}"
HF_TOKEN_VAL="${HF_TOKEN:-${HUGGING_FACE_HUB_TOKEN:-}}"
PARALLEL=4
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
        -h | --help) sed -n '2,12p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 0 ;;
        *) die "unknown argument: $1" ;;
    esac
done
[[ "$PARALLEL" =~ ^[0-9]+$ && "$PARALLEL" -ge 1 ]] || die "--parallel must be a positive integer"

if [[ -z "$OUT_DIR" ]]; then
    OUT_DIR="$(abs_path "${SMALLTIDE_MODEL_DIR:-models/NemoChonk-Nano-95B-A7B-Preview}")"
fi

command -v curl >/dev/null 2>&1 || die "curl was not found on PATH (install it with your package manager)."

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

CURL_ARGS=(-fL -C - --retry 5 --retry-delay 5 --retry-all-errors)

fetch() {
    if [[ -n "$HF_TOKEN_VAL" ]]; then
        curl "${CURL_ARGS[@]}" -H @- "$1" -o "$2" <<<"Authorization: Bearer $HF_TOKEN_VAL"
    else
        curl "${CURL_ARGS[@]}" "$1" -o "$2"
    fi
}

fetch_batch() {
    local base_url="$1"
    local dst_dir="$2"
    local max_par="$3"
    shift 3
    local files=("$@")

    local f out
    for f in "${files[@]}"; do
        mkdir -p "$(dirname "$dst_dir/$f")"
    done

    if [[ "$max_par" -gt 1 && "${#files[@]}" -gt 1 ]] && curl --help all 2>/dev/null | grep -q -- '--parallel'; then
        local first=1
        {
            for f in "${files[@]}"; do
                out="$dst_dir/$f"
                if [[ "$first" -eq 0 ]]; then printf 'next\n'; fi
                first=0
                printf 'url = "%s/%s"\n' "$base_url" "$f"
                printf 'output = "%s"\n' "${out//\"/\\\"}"
                printf 'location\nfail\ncontinue-at = -\nretry = 5\nretry-delay = 5\nretry-all-errors\n'
                if [[ -n "$HF_TOKEN_VAL" ]]; then
                    printf 'header = "Authorization: Bearer %s"\n' "${HF_TOKEN_VAL//\"/\\\"}"
                fi
            done
        } | curl -Z --parallel-max "$max_par" -K -
        return $?
    fi

    for f in "${files[@]}"; do
        out="$dst_dir/$f"
        echo "[Download] $f -> $out"
        fetch "$base_url/$f" "$out" || return $?
    done
}

prepare_dir "$OUT_DIR"

BASE="https://huggingface.co/$HF_REPO/resolve/main"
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
# partially resumed one (curl -C - writes straight into the final file names).
MARKER="$OUT_DIR/.smalltide-download-complete"
rm -f "$MARKER"

echo "[Download] Target directory: $OUT_DIR"
echo "[Download] Source: https://huggingface.co/$HF_REPO (4 consolidated shards, resumable, parallel=$PARALLEL)"
echo "[Download] Disk: plan ~115 GB for the shards plus the packed experts_mxfp4.stide (46.3 GiB)."
if [[ -n "$HF_TOKEN_VAL" ]]; then
    echo "[Download] Auth: using Hugging Face token (higher rate limits & faster downloads)"
else
    echo "[Download] Tip: no HF token set; Hugging Face throttles unauthenticated downloads."
    echo "[Download]      Pass --hf-token hf_... (or set HF_TOKEN) and re-run to resume much faster."
fi

# A long download can still die past curl's own retries (e.g. exit 92: an HTTP/2 stream reset by the
# CDN). Every file resumes with `-C -` and finished ones return 416 (treated as done), so re-run the
# whole batch a few times before giving up.
ATTEMPTS="${SMALLTIDE_DOWNLOAD_ATTEMPTS:-10}"
rc=1
for ((attempt = 1; attempt <= ATTEMPTS; attempt++)); do
    rc=0
    fetch_batch "$BASE" "$OUT_DIR" "$PARALLEL" "${FILES[@]}" || rc=$?
    [[ "$rc" -eq 0 ]] && break
    echo "[Download] curl exited $rc (attempt $attempt/$ATTEMPTS); resuming in 15 s..." >&2
    sleep 15
done
[[ "$rc" -eq 0 ]] || die "curl failed while downloading $HF_REPO (exit $rc after $ATTEMPTS attempts)"

for f in "${FILES[@]}"; do
    [[ -s "$OUT_DIR/$f" ]] || die "$f is missing or empty after download"
done
date -u +%Y-%m-%dT%H:%M:%SZ > "$MARKER"

echo "[Download] All ${HF_REPO##*/} files completed!"
echo "[Download] Next: smalltide-cli pack-nemochonk \"$OUT_DIR\"  (writes experts_mxfp4.stide; keep the safetensors)"
