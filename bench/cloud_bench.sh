#!/usr/bin/env bash
# One-shot cloud GPU benchmark runner for SmallTide (SaladCloud / Vast.ai / RunPod / any Linux GPU host).
#
# What it does:
#   1. Prints GPU / PCIe / RAM / disk fingerprint + `smalltide-cli probe`.
#   2. For each requested engine (qwen4, inkling2, both, or nemochonk):
#        a. Auto-generates `.env` via `auto-profile` (with any user SMALLTIDE_* overrides preserved).
#        b. Downloads weights + DFlash 2 (and packs `experts.stide` for Inkling-2-Mini) if missing;
#           for nemochonk downloads the consolidated shards and packs `experts_mxfp4.stide`.
#        c. Starts `smalltide-cli serve`, logs real VRAM usage + Tier-0/Tier-1/Tier-2 residency & doorbell.
#        d. Runs `bench/bench.py` across BENCH_WORKLOADS and writes per-engine JSON results.
#        e. Stops the server cleanly and (when running multiple engines with BENCH_CLEANUP_MODELS=1)
#           frees the finished engine's weights before downloading the next engine so both Qwen4 and
#           Inkling-2-Mini fit comfortably inside an 80 GB SaladCloud container disk.
#   3. Aggregates all engines into ready-to-paste README.md Markdown rows + combined report.txt / report.json.
#   4. If BENCH_KEEP_ALIVE=1 (default in Docker / SaladCloud), serves the results on HTTP :8000 so
#      SaladCloud does not restart-loop the container when benchmarking finishes.
#
# Key env knobs (all optional):
#   BENCH_ENGINE         both | qwen4 | inkling2 | nemochonk | "qwen4 inkling2" (default: qwen4 standalone, both in
#                        CUDA Docker, nemochonk in the CUDA Mistral Docker image). "both"/"all" = qwen4 + inkling2 only;
#                        nemochonk (aliases: mistral, mistral5) = Mistral 5 Nano, NemoChonk-Nano-95B-A7B-Preview.
#   BENCH_READY_TIMEOUT  seconds to wait for /health after `serve` (default: 900; 1800 for nemochonk)
#   BENCH_CLEAN_SAFETENSORS_AFTER_PACK
#                        ignored for nemochonk (logged as a warning): its dense weights are loaded from
#                        consolidated-*.safetensors at runtime, so the shards must stay next to
#                        experts_mxfp4.stide. Budget ~115 GB of disk for nemochonk.
#   BENCH_WORKLOADS      "prose code edit thinking random angry-birds mario"
#   BENCH_RUNS           override runs per workload (default: bench.py defaults: 3 / 1 for games)
#   BENCH_CLEANUP_MODELS 1 = delete each engine's downloaded weights after benchmarking it when running >1 engine
#                        (default: 1 for multi-engine, 0 for single-engine)
#   BENCH_KEEP_ALIVE     1 = hold HTTP status server after finish (default: 0 standalone, 1 in Docker)
#   BENCH_PORT           port for post-bench status server (default: 8000)
#   BENCH_DATA_DIR       where models + results live (default: /data if writable, else $PWD)
#   HF_TOKEN             optional Hugging Face token for faster downloads
#   SMALLTIDE_*          any SmallTide override (e.g. SMALLTIDE_MAX_SEQ, SMALLTIDE_RESCUE_MODE)

set -euo pipefail

APP_DIR="${SMALLTIDE_APP_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
if [[ -n "${BENCH_DATA_DIR:-}" ]]; then
    DATA_DIR="$BENCH_DATA_DIR"
elif [[ -d /data && -w /data ]]; then
    DATA_DIR="/data"
else
    DATA_DIR="$APP_DIR"
fi

RAW_ENGINE="${BENCH_ENGINE:-qwen4}"
WORKLOADS="${BENCH_WORKLOADS:-prose code edit thinking angry-birds mario random}"
KEEP_ALIVE="${BENCH_KEEP_ALIVE:-0}"
STATUS_PORT="${BENCH_PORT:-8000}"
OUT_DIR="$DATA_DIR/results"
REPORT_TXT="$OUT_DIR/report.txt"
REPORT_JSON="$OUT_DIR/report.json"

# Expand BENCH_ENGINE ("both", "all", "qwen4,inkling2", "qwen4 inkling2", etc.) into ENGINES array.
ENGINES=()
for tok in $(echo "$RAW_ENGINE" | tr ',;' ' '); do
    case "$tok" in
        both|all)
            ENGINES+=(qwen4 inkling2)
            ;;
        qwen4|inkling2)
            ENGINES+=("$tok")
            ;;
        nemochonk|mistral|mistral5)
            ENGINES+=(nemochonk)
            ;;
        "")
            ;;
        *)
            echo "[cloud-bench] ERROR: unknown BENCH_ENGINE token '$tok' (expected qwen4, inkling2, nemochonk, or both)" >&2
            exit 1
            ;;
    esac
done
if [[ "${#ENGINES[@]}" -eq 0 ]]; then
    ENGINES=(qwen4)
fi

if [[ -n "${BENCH_CLEANUP_MODELS:-}" ]]; then
    CLEANUP_MODELS="$BENCH_CLEANUP_MODELS"
elif [[ "${#ENGINES[@]}" -gt 1 ]]; then
    CLEANUP_MODELS="1"
else
    CLEANUP_MODELS="0"
fi

# Snapshot user-supplied SMALLTIDE_* env overrides before we run multiple engines so per-engine
# model paths never leak from one engine into the next.
USER_SMALLTIDE_OVERRIDES=()
while IFS='=' read -r k v; do
    case "$k" in
        SMALLTIDE_APP_DIR|SMALLTIDE_ENGINE|SMALLTIDE_MODEL_DIR|SMALLTIDE_DFLASH2_DIR) ;;
        SMALLTIDE_*) USER_SMALLTIDE_OVERRIDES+=("$k=$v") ;;
    esac
done < <(env | sort)
USER_MODEL_DIR="${SMALLTIDE_MODEL_DIR:-}"
USER_DFLASH2_DIR="${SMALLTIDE_DFLASH2_DIR:-}"

mkdir -p "$OUT_DIR" "$DATA_DIR/models"

# Find smalltide-cli
if [[ -x "$APP_DIR/smalltide-cli" ]]; then
    EXE="$APP_DIR/smalltide-cli"
elif [[ -x "$APP_DIR/target/release/smalltide-cli" ]]; then
    EXE="$APP_DIR/target/release/smalltide-cli"
else
    echo "[cloud-bench] ERROR: smalltide-cli not found under $APP_DIR" >&2
    exit 1
fi

# Make profiles/ visible from DATA_DIR so warm-start priors load cleanly on Turn 1.
if [[ -d "$APP_DIR/profiles" && ! -e "$DATA_DIR/profiles" ]]; then
    ln -s "$APP_DIR/profiles" "$DATA_DIR/profiles"
fi

cd "$DATA_DIR"

log() { echo "[cloud-bench $(date -u +%H:%M:%S)] $*"; }

# On WSL2 / SaladCloud AMD nodes, /dev/kfd is absent and ROCm routes via /dev/dxg + /usr/lib/wsl/lib.
if [[ ! -e /dev/kfd && -e /dev/dxg ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1 || ! nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
        export HSA_ENABLE_DXG_DETECTION="${HSA_ENABLE_DXG_DETECTION:-1}"
        if [[ -d /usr/lib/wsl/lib && ":${LD_LIBRARY_PATH:-}:" != *":/usr/lib/wsl/lib:"* ]]; then
            export LD_LIBRARY_PATH="/usr/lib/wsl/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
        fi
        log "WSL2 /dev/dxg detected for AMD HIP; enabled HSA_ENABLE_DXG_DETECTION=$HSA_ENABLE_DXG_DETECTION"
    fi
fi

# ---------------------------------------------------------------------------
# 1. Hardware Fingerprint (NVIDIA CUDA or AMD ROCm HIP)
# ---------------------------------------------------------------------------
BACKEND_LABEL="CUDA"
GPU_NAME="unknown"
GPU_VRAM_MIB="0"
GPU_DRIVER="unknown"
PCIE_INFO="unknown"
read_vram_used_mib() {
    if command -v nvidia-smi >/dev/null 2>&1; then
        local v
        v="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -n1 | xargs || true)"
        if [[ "$v" =~ ^[0-9]+$ ]]; then
            echo "$v"
        else
            # WSL2 (SaladCloud Windows nodes) often reports "[N/A]" for memory.used.
            echo 0
        fi
        return
    fi
    local f
    for f in /sys/class/drm/card*/device/mem_info_vram_used; do
        if [[ -r "$f" ]]; then
            awk '{ printf "%d", $1 / 1048576 }' "$f"
            return
        fi
    done
    echo 0
}

serve_status_http() {
    local txt_file="$1"
    local json_file="$2"
    local port="$3"
    local health_state="$4"
    exec python3 - "$txt_file" "$json_file" "$port" "$health_state" <<'PYEOF'
import http.server, json, os, socket, socketserver, sys
txt_path, json_path, port, health_state = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]

class Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"status": health_state}).encode("utf-8")
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(body); return
        if self.path == "/results.json" and os.path.exists(json_path):
            data = open(json_path, "rb").read()
            self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers(); self.wfile.write(data); return
        data = open(txt_path, "rb").read() if os.path.exists(txt_path) else b"(no report yet)\n"
        self.send_response(200); self.send_header("Content-Type", "text/plain; charset=utf-8"); self.end_headers(); self.wfile.write(data)
    def log_message(self, *args): pass

class ReuseTCPServerV6(socketserver.TCPServer):
    address_family = socket.AF_INET6
    allow_reuse_address = True
    def server_bind(self):
        try:
            self.socket.setsockopt(socket.IPPROTO_IPV6, socket.IPV6_V6ONLY, 0)
        except OSError:
            pass
        super().server_bind()

class ReuseTCPServerV4(socketserver.TCPServer):
    allow_reuse_address = True

try:
    httpd = ReuseTCPServerV6(("::", port), Handler)
except OSError:
    httpd = ReuseTCPServerV4(("0.0.0.0", port), Handler)

with httpd:
    httpd.serve_forever()
PYEOF
}

PROBE_RC=0
PROBE_OUT="$("$EXE" probe 2>&1)" || PROBE_RC=$?

if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi --query-gpu=name --format=csv,noheader >/dev/null 2>&1; then
    BACKEND_LABEL="CUDA"
    GPU_NAME="$(nvidia-smi --query-gpu=name --format=csv,noheader | head -n1 | xargs)"
    GPU_VRAM_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n1 | xargs || true)"
    [[ "$GPU_VRAM_MIB" =~ ^[0-9]+$ ]] || GPU_VRAM_MIB="0"
    GPU_DRIVER="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -n1 | xargs || echo unknown)"
    PCIE_GEN="$(nvidia-smi --query-gpu=pcie.link.gen.current --format=csv,noheader 2>/dev/null | head -n1 | xargs || true)"
    PCIE_W="$(nvidia-smi --query-gpu=pcie.link.width.current --format=csv,noheader 2>/dev/null | head -n1 | xargs || true)"
    if [[ "$PCIE_GEN" =~ ^[0-9]+$ && "$PCIE_W" =~ ^[0-9]+$ ]]; then
        PCIE_INFO="PCIe Gen${PCIE_GEN} x${PCIE_W}"
    else
        PCIE_INFO="WSL2/virtualized PCIe"
    fi
else
    BACKEND_LABEL="HIP"
    GPU_NAME="$(printf '%s\n' "$PROBE_OUT" | sed -n 's/^Device\[0\][[:space:]]*:[[:space:]]*//p' | head -n1 | xargs || true)"
    [[ -n "$GPU_NAME" ]] || GPU_NAME="AMD Radeon"
    GPU_DRIVER="$(printf '%s\n' "$PROBE_OUT" | sed -n 's/^HIP Runtime[[:space:]]*:[[:space:]]*//p' | head -n1 | xargs || true)"
    [[ -n "$GPU_DRIVER" ]] || GPU_DRIVER="ROCm"
    for f in /sys/class/drm/card*/device/mem_info_vram_total; do
        if [[ -r "$f" ]]; then
            GPU_VRAM_MIB="$(awk '{ printf "%d", $1 / 1048576 }' "$f")"
            break
        fi
    done
    PCIE_INFO="$(printf '%s\n' "$PROBE_OUT" | sed -n 's/^Device arch[[:space:]]*:[[:space:]]*//p' | head -n1 | xargs || true)"
    [[ -n "$PCIE_INFO" ]] || PCIE_INFO="ROCm HIP"
fi
RAM_TOTAL_GB="$(awk '/MemTotal:/ { printf "%.1f", $2 / 1048576 }' /proc/meminfo 2>/dev/null || echo "?")"
RAM_AVAIL_GB="$(awk '/MemAvailable:/ { printf "%.1f", $2 / 1048576 }' /proc/meminfo 2>/dev/null || echo "?")"

DEV_INFO="$(ls -ld /dev/kfd /dev/dri /dev/dxg /usr/lib/wsl/lib 2>&1 || true)"
WSL_LIBS=""
if [[ -d /usr/lib/wsl/lib ]]; then
    WSL_LIBS="$(ls /usr/lib/wsl/lib 2>/dev/null | tr '\n' ' ' || true)"
fi

ENGINES_STR="${ENGINES[*]}"
PREFLIGHT_REPORT="$(cat <<EOF
================================================================================
SMALLTIDE PRE-FLIGHT DRIVER & KERNEL CHECK (before model download)
================================================================================
Kernel      : $(uname -srm)
Engines     : $ENGINES_STR ($BACKEND_LABEL) [cleanup_models=$CLEANUP_MODELS]
GPU         : $GPU_NAME (${GPU_VRAM_MIB} MiB, driver ${GPU_DRIVER}, ${PCIE_INFO})
RAM         : ${RAM_AVAIL_GB} GiB avail / ${RAM_TOTAL_GB} GiB total
Disk        : $(df -h "$DATA_DIR" | awk 'NR==2 { print $4 " free / " $2 " total (" $1 ")" }')
Env         : HSA_ENABLE_DXG_DETECTION=${HSA_ENABLE_DXG_DETECTION:-<unset>} LD_LIBRARY_PATH=${LD_LIBRARY_PATH:-<unset>}
Devices     :
$DEV_INFO
WSL libs    : ${WSL_LIBS:-<none>}

--- smalltide-cli probe (exit=$PROBE_RC) ---
$PROBE_OUT
--------------------------------------------
DRIVER / KERNEL MATCH : $( [[ "$PROBE_RC" -eq 0 ]] && echo "OK (proceeding to auto-profile & model download)" || echo "FAILED (aborting BEFORE model download!)" )
================================================================================
EOF
)"
printf '%s\n' "$PREFLIGHT_REPORT"
printf '%s\n' "$PREFLIGHT_REPORT" > "$REPORT_TXT"

if [[ "$PROBE_RC" -ne 0 ]]; then
    python3 - "$REPORT_JSON" "$PROBE_RC" "$BACKEND_LABEL" "$GPU_NAME" "$GPU_DRIVER" "$PROBE_OUT" <<'PYEOF'
import json, sys
p, rc, backend, gpu, drv, out = sys.argv[1:7]
with open(p, "w", encoding="utf-8") as f:
    json.dump({"status": "probe_failed", "probe_exit_code": int(rc), "backend": backend, "gpu": gpu, "driver": drv, "probe_output": out}, f, indent=2)
PYEOF
    log "Driver/kernel probe failed (exit=$PROBE_RC) — skipping model download."
    if [[ "$KEEP_ALIVE" == "1" ]]; then
        log "Serving pre-flight diagnostic report on :$STATUS_PORT (open Gateway URL or check logs, then stop container)."
        serve_status_http "$REPORT_TXT" "$REPORT_JSON" "$STATUS_PORT" "probe_failed"
    fi
    exit "$PROBE_RC"
fi

SRV_PID=""
stop_server() {
    if [[ -n "$SRV_PID" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
        kill "$SRV_PID" 2>/dev/null || true
        wait "$SRV_PID" 2>/dev/null || true
    fi
    SRV_PID=""
}
trap stop_server EXIT

APP_VER=""
if [[ -f "$APP_DIR/VERSION" ]]; then
    APP_VER="$(tr -d '[:space:]' < "$APP_DIR/VERSION")"
fi

# ---------------------------------------------------------------------------
# 2..5. Run each requested engine sequentially
# ---------------------------------------------------------------------------
ENGINES_DONE=()

run_engine_bench() {
    local eng="$1"
    local eng_idx="$2"
    local eng_total="$3"
    local eng_out_dir="$OUT_DIR/$eng"
    local env_file="$DATA_DIR/.env.bench.${eng}"
    local log_file="$eng_out_dir/server.log"
    local vram_meta="$eng_out_dir/vram_delta.txt"

    mkdir -p "$eng_out_dir"
    log "======================================================================"
    log "ENGINE [$eng_idx/$eng_total]: $eng ($BACKEND_LABEL)"
    log "Disk free: $(df -h "$DATA_DIR" | awk 'NR==2 { print $4 " / " $2 }')"
    log "======================================================================"

    # Clean per-engine environment before auto-profile + download.
    unset SMALLTIDE_MODEL_DIR SMALLTIDE_DFLASH2_DIR SMALLTIDE_ENGINE || true

    local model_dir=""
    local dflash2_dir=""
    if [[ "$eng" == "qwen4" ]]; then
        model_dir="$DATA_DIR/models/Qwen4-35B-A3B-Unbound-NVFP4"
        dflash2_dir="$DATA_DIR/models/Qwen4-35B-A3B-Dflash2"
        if [[ "$eng_total" -eq 1 && -n "$USER_MODEL_DIR" ]]; then model_dir="$USER_MODEL_DIR"; fi
        if [[ "$eng_total" -eq 1 && -n "$USER_DFLASH2_DIR" ]]; then dflash2_dir="$USER_DFLASH2_DIR"; fi
        "$EXE" auto-profile --qwen4 --force --out "$env_file"
    elif [[ "$eng" == "nemochonk" ]]; then
        # Mistral 5 Nano has no DFlash 2 drafter (it uses its built-in MTP head), so dflash2_dir stays empty.
        model_dir="$DATA_DIR/models/NemoChonk-Nano-95B-A7B-Preview"
        if [[ "$eng_total" -eq 1 && -n "$USER_MODEL_DIR" ]]; then model_dir="$USER_MODEL_DIR"; fi
        rm -f "$eng_out_dir/tide_stats.json"
        "$EXE" auto-profile --nemochonk --force --model-dir "$model_dir" --out "$env_file"
    else
        model_dir="$DATA_DIR/models/Inkling-2-Mini-Unbound-noloop"
        dflash2_dir="$DATA_DIR/models/Inkling-2-Mini-DFlash2"
        if [[ "$eng_total" -eq 1 && -n "$USER_MODEL_DIR" ]]; then model_dir="$USER_MODEL_DIR"; fi
        if [[ "$eng_total" -eq 1 && -n "$USER_DFLASH2_DIR" ]]; then dflash2_dir="$USER_DFLASH2_DIR"; fi
        "$EXE" auto-profile --force --out "$env_file"
    fi

    # Append local bind + per-engine model paths + user overrides cleanly.
    {
        echo ""
        echo "# cloud_bench overrides ($eng)"
        echo "SMALLTIDE_ENGINE=$eng"
        echo "SMALLTIDE_HOST=127.0.0.1"
        echo "SMALLTIDE_PORT=8000"
        echo "SMALLTIDE_MODEL_DIR=$model_dir"
        if [[ -n "$dflash2_dir" ]]; then
            echo "SMALLTIDE_DFLASH2_DIR=$dflash2_dir"
        fi
        for kv in "${USER_SMALLTIDE_OVERRIDES[@]}"; do
            echo "$kv"
        done
    } >> "$env_file"

    echo "--- Active $env_file ---"
    grep -v '^#' "$env_file" | sed '/^$/d'
    echo "------------------------"

    # Download weights (resumable; skipped automatically if already complete)
    if [[ "$eng" == "qwen4" ]]; then
        log "Ensuring Qwen4-35B-A3B-Unbound-NVFP4 + DFlash 2 weights in $model_dir ..."
        SMALLTIDE_MODEL_DIR="$model_dir" SMALLTIDE_DFLASH2_DIR="$dflash2_dir" \
            bash "$APP_DIR/scripts/download_qwen4.sh" --out-dir "$model_dir"
    elif [[ "$eng" == "nemochonk" ]]; then
        # Disk budget: 4 consolidated-*.safetensors shards + experts_mxfp4.stide (46.3 GiB) ~= 115 GB.
        local free_gb
        free_gb="$(df -Pk "$DATA_DIR" | awk 'NR==2 { printf "%d", $4 / 1048576 }')"
        if [[ ! -f "$model_dir/experts_mxfp4.stide" && "${free_gb:-0}" -lt 115 ]]; then
            log "WARNING: only ${free_gb} GB free on $DATA_DIR; Mistral 5 Nano needs ~115 GB (safetensors + experts_mxfp4.stide). Use a 150 GB+ disk."
        fi

        # The download writes .smalltide-download-complete only after every shard finished, so an
        # interrupted (partially resumed) download is detected and resumed here.
        if [[ ! -f "$model_dir/consolidated-00004-of-00004.safetensors" ]] \
            || [[ ! -f "$model_dir/.smalltide-download-complete" && ! -f "$model_dir/experts_mxfp4.stide" ]]; then
            log "Ensuring Mistral 5 Nano (NemoChonk-Nano-95B-A7B-Preview) weights in $model_dir ..."
            # run_engine_bench runs inside `if`, so set -e is inactive here: fail explicitly.
            SMALLTIDE_MODEL_DIR="$model_dir" \
                bash "$APP_DIR/scripts/download_nemochonk.sh" --out-dir "$model_dir" \
                || { log "ERROR: Mistral 5 Nano download failed (re-run to resume)"; return 1; }
        else
            log "Mistral 5 Nano weights already present in $model_dir"
        fi

        if [[ ! -f "$model_dir/experts_mxfp4.stide" ]]; then
            log "Packing Mistral 5 Nano MXFP4 experts into $model_dir/experts_mxfp4.stide (46.3 GiB) ..."
            "$EXE" pack-nemochonk "$model_dir" \
                || { log "ERROR: pack-nemochonk failed for $model_dir"; return 1; }
        fi

        if [[ "${BENCH_CLEAN_SAFETENSORS_AFTER_PACK:-0}" == "1" ]]; then
            # Deliberately NOT deleting anything: the dense (attention / shared / embedding / MTP) weights are
            # read from consolidated-*.safetensors at every start; only the routed experts live in the .stide.
            log "WARNING: BENCH_CLEAN_SAFETENSORS_AFTER_PACK=1 ignored for nemochonk: dense weights load from consolidated-*.safetensors, so the shards are kept (~115 GB total disk)."
        fi
    else
        log "Ensuring Inkling-2-Mini + DFlash 2 weights in $model_dir ..."
        SMALLTIDE_MODEL_DIR="$model_dir" SMALLTIDE_DFLASH2_DIR="$dflash2_dir" \
            bash "$APP_DIR/scripts/download_inkling2.sh" --out-dir "$model_dir"
        if [[ ! -f "$model_dir/experts.stide" ]]; then
            log "Packing Inkling-2-Mini experts into $model_dir/experts.stide ..."
            "$EXE" pack "$model_dir/model-00001-of-00001.safetensors" "$model_dir/experts.stide"
        fi
    fi

    # Launch server and wait for /health (allows time for first-boot Qwen4 packing)
    local base_vram_mib
    base_vram_mib="$(read_vram_used_mib)"

    log "Starting smalltide-cli serve $env_file ..."
    "$EXE" serve "$env_file" > "$log_file" 2>&1 &
    SRV_PID=$!

    local ready_timeout="${BENCH_READY_TIMEOUT:-}"
    if [[ -z "$ready_timeout" ]]; then
        if [[ "$eng" == "nemochonk" ]]; then ready_timeout=1800; else ready_timeout=900; fi
    fi
    local ready=0
    for i in $(seq 1 "$ready_timeout"); do
        if ! kill -0 "$SRV_PID" 2>/dev/null; then
            log "ERROR: smalltide-cli ($eng) exited prematurely! Last 60 lines of $log_file:"
            tail -n 60 "$log_file" || true
            SRV_PID=""
            return 1
        fi
        if curl -fsS http://127.0.0.1:8000/health >/dev/null 2>&1; then
            ready=1
            break
        fi
        if (( i % 15 == 0 )); then
            log "Waiting for $eng server ready (${i}s)... latest log: $(tail -n 1 "$log_file")"
        fi
        sleep 1
    done

    if [[ "$ready" -ne 1 ]]; then
        log "ERROR: $eng server did not become ready within ${ready_timeout}s"
        tail -n 60 "$log_file" || true
        stop_server
        return 1
    fi

    local loaded_vram_mib vram_delta_mib vram_delta_gib
    loaded_vram_mib="$(read_vram_used_mib)"
    vram_delta_mib=$(( loaded_vram_mib - base_vram_mib ))
    vram_delta_gib="$(awk -v m="$vram_delta_mib" 'BEGIN { printf "%.2f", m / 1024.0 }')"
    printf '%s\n' "$vram_delta_gib" > "$vram_meta"

    echo "--- Server Startup Summary ($eng) ---"
    grep -E "\[smalltide\] build |Loaded |Runtime VRAM|VRAM residency|Loading experts|Ready in|Listening on|doorbell|In-Place LRU" "$log_file" | head -n 20 || true
    log "Measured VRAM delta ($eng): ${vram_delta_mib} MiB (${vram_delta_gib} GiB) [base=${base_vram_mib}, loaded=${loaded_vram_mib}]"
    echo "-------------------------------------"

    # Run bench.py across all requested workloads
    for w in $WORKLOADS; do
        local extra=()
        local wl="$w"
        if [[ "$w" == "thinking" ]]; then
            wl="code"
            extra+=(--thinking)
        fi
        if [[ -n "${BENCH_RUNS:-}" ]]; then
            extra+=(--runs "$BENCH_RUNS")
        fi
        local out_json="$eng_out_dir/${w}.json"
        log "[$eng] Running workload=$w ..."
        python3 -u "$APP_DIR/bench/bench.py" \
            --base http://127.0.0.1:8000 \
            --workload "$wl" \
            --label "${eng}_${w}" \
            --no-save-oneshot \
            --out "$out_json" \
            "${extra[@]}" || {
                log "WARNING: [$eng] workload=$w failed — recent server log ($log_file):"
                tail -n 30 "$log_file" || true
            }
    done

    # Log any doorbell / runtime lines printed during inference
    grep -E "doorbell|mapped coherent" "$log_file" | head -n 10 || true

    # Snapshot cumulative TideLM telemetry (expert residency / hit rates / VRAM) before shutdown.
    if [[ "$eng" == "nemochonk" ]]; then
        if curl -fsS --max-time 15 http://127.0.0.1:8000/v1/tide/stats -o "$eng_out_dir/tide_stats.json" 2>/dev/null; then
            log "[$eng] Saved /v1/tide/stats -> $eng_out_dir/tide_stats.json"
        else
            rm -f "$eng_out_dir/tide_stats.json"
            log "WARNING: [$eng] could not fetch /v1/tide/stats"
        fi
    fi

    # Stop server cleanly before optional disk cleanup or next engine
    stop_server
    sleep 2

    if [[ "$CLEANUP_MODELS" == "1" && "$eng_idx" -lt "$eng_total" ]]; then
        log "Cleaning up $eng weights ($model_dir${dflash2_dir:+, $dflash2_dir}) to free disk space for next engine ..."
        rm -rf "$model_dir" ${dflash2_dir:+"$dflash2_dir"} || true
        log "Disk free after cleanup: $(df -h "$DATA_DIR" | awk 'NR==2 { print $4 " / " $2 }')"
    fi
    return 0
}

eng_idx=0
eng_total="${#ENGINES[@]}"
for eng in "${ENGINES[@]}"; do
    eng_idx=$(( eng_idx + 1 ))
    if run_engine_bench "$eng" "$eng_idx" "$eng_total"; then
        ENGINES_DONE+=("$eng")
    else
        log "WARNING: engine=$eng failed (continuing so remaining engines and partial report are preserved)"
        ENGINES_DONE+=("$eng")
    fi
done

# ---------------------------------------------------------------------------
# 6. Aggregate all engines into ready-to-paste README Markdown rows + JSON
# ---------------------------------------------------------------------------
ENGINES_CSV="$(IFS=,; echo "${ENGINES_DONE[*]}")"

python3 - "$OUT_DIR" "$REPORT_TXT" "$REPORT_JSON" "$ENGINES_CSV" "$BACKEND_LABEL" "$GPU_NAME" "$GPU_VRAM_MIB" "$GPU_DRIVER" "$PCIE_INFO" "$RAM_TOTAL_GB" "$APP_VER" <<'PYEOF'
import json, os, sys

out_dir, report_txt, report_json, engines_csv, backend_label, gpu_name, vram_mib, driver, pcie, ram_gb, app_ver = sys.argv[1:12]
engines = [e for e in engines_csv.split(",") if e]
order = ["prose", "code", "edit", "thinking", "random", "angry-birds", "mario"]

vram_gb_round = round(float(vram_mib) / 1024.0) if vram_mib.isdigit() and int(vram_mib) > 0 else 0
vram_str = f"{vram_gb_round} GB, " if vram_gb_round else ""
setup = f"**{gpu_name}** ({vram_str}{backend_label}, {pcie}, {ram_gb} GB RAM)"

all_rows = []
engine_reports = {}
lines = [
    "=" * 80,
    "SMALLTIDE CLOUD BENCHMARK REPORT",
    "=" * 80,
    f"Engines     : {', '.join(engines)}",
    f"GPU         : {gpu_name} ({vram_mib} MiB, driver {driver}, {pcie})",
    f"System RAM  : {ram_gb} GiB total",
    "",
]

for eng in engines:
    eng_dir = os.path.join(out_dir, eng)
    log_file = os.path.join(eng_dir, "server.log")
    vram_meta = os.path.join(eng_dir, "vram_delta.txt")
    vram_delta = open(vram_meta).read().strip() if os.path.exists(vram_meta) else "0.00"

    results = {}
    for w in order:
        p = os.path.join(eng_dir, f"{w}.json")
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8") as f:
                results[w] = json.load(f)

    def fmt_cell(w):
        d = results.get(w)
        if not d:
            return "—"
        tps = d.get("decode_tok_s_median")
        if tps is None:
            raw = d.get("raw", [])
            if raw:
                tps = raw[0].get("decode_tok_s")
        return f"**{tps:.1f}**" if tps is not None else "—"

    loading_lines = []
    if os.path.exists(log_file):
        with open(log_file, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                if any(k in line for k in ("Loading experts:", "Runtime VRAM:", "VRAM residency", "Ready in ", "doorbell", "In-Place LRU")):
                    loading_lines.append(line.strip())

    eng_cell = f"⚡ `{eng}` (`v{app_ver}`)" if app_ver else f"`{eng}`"
    row = f"| {eng_cell} | {setup} | " + " | ".join(fmt_cell(w) for w in order) + " |"
    all_rows.append(row)

    lines += [
        "-" * 80,
        f"ENGINE: {eng}  (VRAM delta: {vram_delta} GiB)",
        "-" * 80,
        "Startup lines:",
        "\n".join(loading_lines[:15]) or "(none)",
        "",
        "Per-workload medians:",
    ]
    for w in order:
        d = results.get(w)
        if not d:
            continue
        tps = d.get("decode_tok_s_median") or 0.0
        ttft = d.get("ttft_ms_median") or 0.0
        em = d.get("engine_median") or {}
        hit = em.get("expert_hit_rate")
        skip = em.get("skipped_weight_pct")
        disk = em.get("disk_reads")
        extra = []
        if hit is not None:
            extra.append(f"hit={hit*100:.1f}%")
        if skip is not None:
            extra.append(f"skip_w={skip:.2f}%")
        if disk is not None:
            extra.append(f"disk={disk}")
        lines.append(f"  {w:12s}  decode={tps:6.1f} tok/s  ttft={ttft:7.1f} ms  {' '.join(extra)}")

    # Optional end-of-run /v1/tide/stats snapshot (captured for nemochonk only).
    tide_stats = None
    tide_path = os.path.join(eng_dir, "tide_stats.json")
    if os.path.exists(tide_path):
        try:
            with open(tide_path, "r", encoding="utf-8") as f:
                tide_stats = json.load(f)
        except (OSError, ValueError) as e:
            tide_stats = {"error": f"unreadable tide_stats.json: {e}"}
    if tide_stats is not None:
        lines += ["", "Final /v1/tide/stats (scalar fields):"]
        flat = []
        def walk(prefix, obj, depth=0):
            if isinstance(obj, dict) and depth < 2:
                for k, v in obj.items():
                    walk(f"{prefix}.{k}" if prefix else str(k), v, depth + 1)
            elif isinstance(obj, (int, float, str, bool)) or obj is None:
                flat.append(f"  {prefix} = {obj}")
        walk("", tide_stats)
        lines += flat[:60] or ["  (no scalar fields)"]
    lines.append("")

    engine_reports[eng] = {
        "engine": eng,
        "vram_delta_gib": vram_delta,
        "markdown_row": row,
        "workloads": results,
    }
    if tide_stats is not None:
        engine_reports[eng]["tide_stats"] = tide_stats

lines += [
    "=" * 80,
    "Ready-to-paste README.md rows:",
    "| Engine (ver) | GPU / Setup | `prose` | `code` | `edit` | `thinking` | `random` (8K) | `angry-birds` | `mario` |",
    "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
] + all_rows + [
    "=" * 80,
]

text = "\n".join(lines) + "\n"
with open(report_txt, "w", encoding="utf-8") as f:
    f.write(text)

payload = {
    "engines": engines,
    "gpu": gpu_name,
    "vram_mib": vram_mib,
    "driver": driver,
    "pcie": pcie,
    "ram_gb": ram_gb,
    "markdown_rows": all_rows,
    "by_engine": engine_reports,
}
# Backward-compatible top-level keys when running a single engine.
if len(engines) == 1:
    e0 = engine_reports[engines[0]]
    payload["engine"] = engines[0]
    payload["vram_delta_gib"] = e0["vram_delta_gib"]
    payload["markdown_row"] = e0["markdown_row"]
    payload["workloads"] = e0["workloads"]

with open(report_json, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print(text, flush=True)
PYEOF

stop_server

if [[ "$KEEP_ALIVE" == "1" ]]; then
    log "Benchmark complete! Serving $REPORT_TXT and $REPORT_JSON on :$STATUS_PORT (stop container in SaladCloud when done)."
    serve_status_http "$REPORT_TXT" "$REPORT_JSON" "$STATUS_PORT" "done"
fi
