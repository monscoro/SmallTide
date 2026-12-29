#!/usr/bin/env bash
# AMD smoke test for Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) on RDNA 4. Not a benchmark: it
# checks that the HIP build works on a real card, then exits (or holds a status page, see below).
#
#   1. GPU fingerprint + `smalltide-cli probe`.
#   2. `smalltide-cli smoke-kernels`: vision kernels vs CPU references (seconds, no model).
#   3. auto-profile, download (~63 GB, resumable), pack experts_mxfp4.stide (46.3 GiB), serve.
#   4. Three requests: a text answer (17 x 3 = 51), an image (red left half / blue right half) and
#      a 256-token generation for a rough decode speed.
#   5. PASS / FAIL summary in /data/results/smoke.txt (+ server.log, tide_stats.json).
#
# Env (all optional):
#   SMOKE_KERNELS_ONLY=1   stop after step 2 (no download)
#   SMOKE_KEEP_ALIVE=1     after finishing, serve /data/results on :8000 (default 1 in the container,
#                          so a cloud scheduler does not restart-loop it); 0 = exit with the result code
#   SMOKE_READY_TIMEOUT    seconds to wait for /health (default 1800)
#   HF_TOKEN               optional Hugging Face token
#   SMALLTIDE_*            appended to the generated .env (e.g. SMALLTIDE_MAX_SEQ=32768)

set -uo pipefail

APP="${SMALLTIDE_APP_DIR:-/opt/smalltide}"
CLI="$APP/smalltide-cli"
DATA="${SMOKE_DATA_DIR:-/data}"
OUT="$DATA/results"
MODEL_DIR="${SMALLTIDE_MODEL_DIR:-$DATA/models/NemoChonk-Nano-95B-A7B-Preview}"
ENV_FILE="$DATA/.env.smoke.nemochonk"
LOG="$OUT/server.log"
SUMMARY="$OUT/smoke.txt"
PORT=8000
SRV_PID=""

mkdir -p "$OUT"
: > "$SUMMARY"

log() { echo "[amd-smoke $(date +%H:%M:%S)] $*"; }
result() { # result PASS|FAIL name detail
    printf '%-4s  %-14s %s\n' "$1" "$2" "$3" | tee -a "$SUMMARY"
    [[ "$1" == PASS ]] || FAILED=$((FAILED + 1))
}
FAILED=0

stop_server() {
    if [[ -n "$SRV_PID" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill "$SRV_PID" 2>/dev/null
        wait "$SRV_PID" 2>/dev/null
    fi
    SRV_PID=""
}
trap stop_server EXIT

finish() {
    stop_server
    echo "======================================================================"
    if [[ "$FAILED" -eq 0 ]]; then
        echo "AMD SMOKE: PASS" | tee -a "$SUMMARY"
    else
        echo "AMD SMOKE: FAIL ($FAILED failed)" | tee -a "$SUMMARY"
    fi
    echo "======================================================================"
    cat "$SUMMARY"
    if [[ "${SMOKE_KEEP_ALIVE:-0}" == "1" ]]; then
        log "Serving $OUT on :$PORT (stop the container when done)."
        cd "$OUT" && exec python3 -m http.server "$PORT"
    fi
    [[ "$FAILED" -eq 0 ]] && exit 0 || exit 1
}

# Run on AMD only: no silent fallback to another GPU backend.
export SMALLTIDE_BACKEND="${SMALLTIDE_BACKEND:-hip}"

# WSL2 hosts expose the GPU as /dev/dxg instead of /dev/kfd.
if [[ ! -e /dev/kfd && -e /dev/dxg ]]; then
    export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
    export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    log "WSL2 /dev/dxg detected; HSA_ENABLE_DXG_DETECTION=$HSA_ENABLE_DXG_DETECTION"
fi

# ---------------------------------------------------------------------------------------------
log "SmallTide $(cat "$APP/VERSION" 2>/dev/null || echo '?') AMD smoke test"
[[ -f "$APP/BUILD_INFO" ]] && sed 's/^/  /' "$APP/BUILD_INFO"
log "CPU: $(grep -m1 'model name' /proc/cpuinfo | cut -d: -f2- | sed 's/^ //') ($(nproc) threads)"
log "RAM: $(awk '/MemTotal/ {printf "%.1f GiB total", $2/1048576} /MemAvailable/ {printf ", %.1f GiB available", $2/1048576}' /proc/meminfo)"
[[ -r /sys/fs/cgroup/memory.max ]] && log "cgroup memory.max: $(cat /sys/fs/cgroup/memory.max)"
log "Disk free on $DATA: $(df -h "$DATA" | awk 'NR==2 { print $4 " / " $2 }')"

run_probe() {
    "$CLI" probe 2>&1 | tee "$OUT/probe.txt"
    rc=${PIPESTATUS[0]}
    hip_idx="$(sed -n '/=== AMD HIP/,/===/ s/^Device\[\([0-9]*\)\] *: .*/\1/p' "$OUT/probe.txt" | head -n 1)"
    hip_dev="$(sed -n '/=== AMD HIP/,/===/ s/^Device\[[0-9]*\] *: *//p' "$OUT/probe.txt" | head -n 1)"
    hip_arch="$(sed -n '/=== AMD HIP/,/===/ s/^Device arch *: *//p' "$OUT/probe.txt" | head -n 1)"
    hip_skip="$(sed -n 's/^HIP status *: *skipped *//p' "$OUT/probe.txt" | head -n 1)"
}

log "1/4 GPU probe"
run_probe
# Hosts with an integrated Radeon can list the discrete card second. A kernel fault on a device
# other than 0 (seen on WSL2 /dev/dxg nodes) is retried once with only that card visible, so it
# becomes device 0.
if [[ "$rc" -ne 0 && -n "$hip_idx" && "$hip_idx" != 0 && -z "${HIP_VISIBLE_DEVICES:-}" ]]; then
    log "probe failed on Device[$hip_idx] ($hip_dev); retrying with HIP_VISIBLE_DEVICES=$hip_idx"
    export HIP_VISIBLE_DEVICES="$hip_idx"
    run_probe
    [[ "$rc" -eq 0 ]] && log "probe passed with HIP_VISIBLE_DEVICES=$HIP_VISIBLE_DEVICES; keeping it for the rest of the test"
fi
if [[ "$rc" -ne 0 ]]; then
    result FAIL probe "smalltide-cli probe exited $rc (amdgpu driver? --device /dev/kfd --device /dev/dri?)"
    finish
elif [[ -z "$hip_dev" || -n "$hip_skip" ]]; then
    result FAIL probe "HIP backend unavailable ${hip_skip:-(no HIP device; --device /dev/kfd --device /dev/dri?)}"
    finish
fi
result PASS probe "$hip_dev ($hip_arch)"

log "2/4 Kernel checks"
"$CLI" smoke-kernels 2>&1 | tee "$OUT/kernels.txt"
rc=${PIPESTATUS[0]}
if [[ "$rc" -eq 0 ]]; then
    result PASS kernels "$(grep -m1 'kernels:' "$OUT/kernels.txt" | sed 's/.*kernels: //')"
else
    result FAIL kernels "$(grep -m1 'kernels:' "$OUT/kernels.txt" | sed 's/.*kernels: //') (exit $rc, see kernels.txt)"
fi
[[ "${SMOKE_KERNELS_ONLY:-0}" == "1" ]] && finish

# ---------------------------------------------------------------------------------------------
log "3/4 Model: auto-profile, download, pack, serve"
"$CLI" auto-profile --nemochonk --force --model-dir "$MODEL_DIR" --out "$ENV_FILE" \
    || { result FAIL profile "auto-profile --nemochonk failed"; finish; }
{
    echo ""
    echo "# amd_smoke overrides"
    echo "SMALLTIDE_ENGINE=nemochonk"
    echo "SMALLTIDE_HOST=127.0.0.1"
    echo "SMALLTIDE_PORT=$PORT"
    echo "SMALLTIDE_MODEL_DIR=$MODEL_DIR"
    env | grep -E '^SMALLTIDE_[A-Z0-9_]+=' | grep -vE '^SMALLTIDE_(ENGINE|HOST|PORT|MODEL_DIR|APP_DIR)=' || true
} >> "$ENV_FILE"
echo "--- $ENV_FILE ---"; grep -v '^#' "$ENV_FILE" | sed '/^$/d'; echo "------------------"
result PASS profile "$(sed -n 's/^# Profile tier *: *//p' "$ENV_FILE" | head -n 1 | cut -c1-90)"

if [[ ! -f "$MODEL_DIR/experts_mxfp4.stide" ]]; then
    if [[ ! -f "$MODEL_DIR/.smalltide-download-complete" ]]; then
        log "Downloading Mistral 5 Nano into $MODEL_DIR (~63 GB, resumable) ..."
        bash "$APP/scripts/download_nemochonk.sh" --out-dir "$MODEL_DIR" \
            || { result FAIL download "download_nemochonk.sh failed (restart to resume)"; finish; }
    fi
    log "Packing experts_mxfp4.stide (46.3 GiB) ..."
    "$CLI" pack-nemochonk "$MODEL_DIR" || { result FAIL pack "pack-nemochonk failed"; finish; }
fi
result PASS weights "$MODEL_DIR"

log "Starting smalltide-cli serve ..."
"$CLI" serve "$ENV_FILE" > "$LOG" 2>&1 &
SRV_PID=$!
ready=0
t0=$(date +%s)
for i in $(seq 1 "${SMOKE_READY_TIMEOUT:-1800}"); do
    if ! kill -0 "$SRV_PID" 2>/dev/null; then
        log "Server exited during load. Last 60 lines:"; tail -n 60 "$LOG"
        SRV_PID=""
        result FAIL load "server exited during load (see server.log)"
        finish
    fi
    curl -fsS "http://127.0.0.1:$PORT/health" >/dev/null 2>&1 && { ready=1; break; }
    (( i % 15 == 0 )) && log "Waiting for ready (${i}s): $(tail -n 1 "$LOG" | cut -c1-160)"
    sleep 1
done
if [[ "$ready" -ne 1 ]]; then
    tail -n 60 "$LOG"; result FAIL load "not ready within ${SMOKE_READY_TIMEOUT:-1800}s"; finish
fi
grep -E "Loading experts|Ready in|Experts resident|Loaded " "$LOG" | head -n 8
result PASS load "ready in $(( $(date +%s) - t0 ))s; $(grep -m1 -o 'total VRAM = [0-9]* MiB' "$LOG")"

# ---------------------------------------------------------------------------------------------
log "4/4 Requests"
python3 - "$PORT" "$OUT" <<'PY' | tee "$OUT/requests.txt"
import base64, json, struct, sys, time, urllib.request, zlib

port, out = sys.argv[1], sys.argv[2]
URL = f"http://127.0.0.1:{port}/v1/chat/completions"

def chat(content, max_tokens, timeout=600):
    body = {"model": "mistral-nano", "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0.0, "reasoning_effort": "none", "stream": False}
    req = urllib.request.Request(URL, json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            j = json.loads(r.read())
    except urllib.error.HTTPError as e:
        return None, f"HTTP {e.code}: {e.read()[:300]!r}", 0.0, 0
    dt = time.time() - t
    msg = j["choices"][0]["message"]
    text = (msg.get("content") or "") + " " + (msg.get("reasoning_content") or msg.get("reasoning") or "")
    return text.strip(), None, dt, j.get("usage", {}).get("completion_tokens", 0)

def png(w, h, px):  # px(x, y) -> (r, g, b)
    raw = b"".join(b"\x00" + bytes(c for x in range(w) for c in px(x, y)) for y in range(h))
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 9)) + chunk(b"IEND", b""))

def report(ok, name, detail):
    print(f"{'PASS' if ok else 'FAIL'}  {name:<14} {detail}")

# text
txt, err, dt, n = chat("What is 17 times 3? Reply with only the number.", 64)
report(err is None and "51" in (txt or ""), "text", err or f"{txt[:80]!r} ({dt:.1f}s)")

# image: left half red, right half blue
img = png(336, 224, lambda x, y: (220, 30, 30) if x < 168 else (30, 60, 220))
url = "data:image/png;base64," + base64.b64encode(img).decode()
txt, err, dt, n = chat([{"type": "text", "text": "This image has two colored halves. Name the color of the left half and the color of the right half."},
                        {"type": "image_url", "image_url": {"url": url}}], 96)
low = (txt or "").lower()
report(err is None and "red" in low and "blue" in low, "vision", err or f"{txt[:100]!r} ({dt:.1f}s)")

# decode speed (rough: includes prefill of a short prompt)
txt, err, dt, n = chat("Write a long, detailed story about a lighthouse keeper.", 256)
ok = err is None and n >= 64 and dt > 0
report(ok, "generate", err or f"{n} tokens in {dt:.1f}s = {n / dt:.1f} tok/s (incl. prefill)")
PY
grep -E '^(PASS|FAIL)  ' "$OUT/requests.txt" >> "$SUMMARY"
FAILED=$((FAILED + $(grep -c '^FAIL  ' "$OUT/requests.txt")))

curl -fsS "http://127.0.0.1:$PORT/v1/tide/stats" -o "$OUT/tide_stats.json" 2>/dev/null \
    && log "Saved tide stats -> $OUT/tide_stats.json"
grep -iE "error|panic|nan" "$LOG" | grep -v "^$" | head -n 10 | sed 's/^/  server: /'
finish
