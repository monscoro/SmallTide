#!/usr/bin/env python3
"""Automate the community bench workflow around bench/bench.py.

The SmallTide server is started separately by you (this script never
starts or stops it); it only preflights /health, runs the workloads
through bench/bench.py, and prints a median summary.

    python tools/bench_run.py --env-file .env.qwen4
    python tools/bench_run.py --env-file .env.qwen4 --compare-baseline
    python tools/bench_run.py --workloads prose code mario --dry-run
    python tools/bench_run.py --base http://127.0.0.1:7606

Defaults mirror the community runs: all six workloads (prose, code, edit,
random, angry-birds, mario), bench.py defaults otherwise (temp 0.6,
effort none, 1 warmup + 3 runs; one-shots single run), output JSON to
results/<workload>.json. Exit 0 = all workloads ran and were summarized.
"""
import argparse
import json
import os
import subprocess
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
BENCH_PY = REPO_ROOT / "bench" / "bench.py"
ALL_WORKLOADS = ["prose", "code", "edit", "random", "angry-birds", "mario"]
# Recommended medians from the 2026-12-14 RX 9060 XT community sessions
# (bench_logs/COMMUNITY_MEASUREMENT_QWEN4_RX9060XT.md), for delta display.
BASELINE_RX9060_20261214 = {"prose": 48.0, "code": 76.0, "edit": 118.0,
                            "random": 62.0, "angry-birds": 87.0, "mario": 90.0}


def parse_dotenv(path):
    values = {}
    try:
        lines = Path(path).read_text(encoding="utf-8-sig").splitlines()
    except OSError:
        return values
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export "):]
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        elif " #" in v:
            v = v.split(" #", 1)[0].rstrip()
        values[k] = v
    return values


def base_from(host, port):
    host = (host or "").strip().strip("[]")
    if host in ("", "0.0.0.0", "::"):
        host = "127.0.0.1"
    elif ":" in host:
        host = f"[{host}]"
    return f"http://{host}:{port}"


def candidate_bases(args):
    """Yield (base, source) in the same priority spirit as bench.py."""
    if args.base:  # explicit address: no silent fallback to other candidates
        yield args.base.rstrip("/"), "--base"
        return
    if os.environ.get("BENCH_BASE"):
        yield os.environ["BENCH_BASE"].rstrip("/"), "$BENCH_BASE"
    env_file = args.env_file
    if env_file is None and (REPO_ROOT / ".env.qwen4").is_file():
        env_file = ".env.qwen4"
    if env_file:
        path = Path(env_file) if os.path.isabs(env_file) else REPO_ROOT / env_file
        vals = parse_dotenv(path)
        try:
            port = int(vals.get("SMALLTIDE_PORT") or 8000)
        except ValueError:
            port = 0
        if port:
            yield base_from(vals.get("SMALLTIDE_HOST"), port), f"--env-file {env_file}"
    for name in (".env", ".env.qwen4"):
        path = REPO_ROOT / name
        if path.is_file():
            vals = parse_dotenv(path)
            try:
                port = int(vals.get("SMALLTIDE_PORT") or 8000)
            except ValueError:
                continue
            yield base_from(vals.get("SMALLTIDE_HOST"), port), f"{name} (probe)"
    yield "http://127.0.0.1:8000", "default"


def health_ok(base, timeout=3):
    req = urllib.request.Request(base.rstrip("/") + "/health")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            body = json.loads(r.read().decode("utf-8", "replace"))
            return isinstance(body, dict) and body.get("status") == "ok", body.get("model")
    except Exception:
        return False, None


def preflight(args):
    for base, source in candidate_bases(args):
        ok, model = health_ok(base)
        if ok:
            print(f"note: server healthy at {base} (from {source}), model={model!r}", flush=True)
            return base
    print("error: no healthy SmallTide server found on any candidate address.", file=sys.stderr)
    print("       start one separately first, e.g. in another terminal:", file=sys.stderr)
    print("         .\\smalltide.cmd serve --env-file .env.qwen4", file=sys.stderr)
    print("       (this script never starts or stops the server)", file=sys.stderr)
    return None


def compile_activity():
    """Best-effort notice if a build is competing for CPU right now."""
    try:
        if sys.platform.startswith("win"):
            out = subprocess.run(["tasklist", "/FI", "IMAGENAME eq cargo.exe", "/FO", "CSV"],
                                 capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10).stdout
            return "cargo.exe" in out and "No tasks" not in out
        out = subprocess.run(["pgrep", "-x", "cargo"], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=10)
        return out.returncode == 0
    except Exception:
        return False


def bench_cmd(args, workload, out_path):
    cmd = [sys.executable, str(BENCH_PY), "--workload", workload, "--out", str(out_path)]
    if args.base:
        cmd += ["--base", args.base]
    elif args.env_file:
        cmd += ["--env-file", args.env_file]
    if args.api_key:
        cmd += ["--api-key", args.api_key]
    if args.runs is not None:
        cmd += ["--runs", str(args.runs)]
    if args.warmup is not None:
        cmd += ["--warmup", str(args.warmup)]
    if args.temperature is not None:
        cmd += ["--temperature", str(args.temperature)]
    if args.thinking:
        cmd.append("--thinking")
    if args.seed_salt:
        cmd += ["--seed-salt", args.seed_salt]
    if args.label:
        cmd += ["--label", args.label]
    return cmd


def summarize(workloads, out_dir, compare_baseline):
    print("\n=== summary (medians from results JSON) ===")
    header = f"{'workload':12s} {'tok/s':>8s} {'TTFT':>8s} {'hit':>6s} {'skip':>5s}  runs (tok/s / tok-step)"
    if compare_baseline:
        header += f" {'delta vs 2026-12-14':>18s}"
    print(header)
    missing = []
    for w in workloads:
        p = Path(out_dir) / f"{w}.json"
        if not p.is_file():
            missing.append(w)
            print(f"{w:12s} MISSING ({p})")
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        em = d.get("engine_median") or {}
        runs = []
        for r in d.get("raw", []):
            lr = (r.get("x_engine_stats") or {}).get("last_req") or {}
            tps = lr.get("tokens_per_step")
            runs.append(f"{r.get('decode_tok_s', 0):.1f}/{tps:.2f}" if tps else f"{r.get('decode_tok_s', 0):.1f}")
        line = (f"{w:12s} {d.get('decode_tok_s_median', 0):8.1f} {d.get('ttft_ms_median', 0):7.0f}m "
                f"{(em.get('expert_hit_rate') or 0):6.3f} {(em.get('skipped_weight_pct') or 0):5.1f}  " + ", ".join(runs))
        if compare_baseline and w in BASELINE_RX9060_20261214:
            old = BASELINE_RX9060_20261214[w]
            line += f"   {old:.0f} -> {d.get('decode_tok_s_median', 0):.1f} ({(d.get('decode_tok_s_median', 0) / old - 1) * 100:+.0f}%)"
        print(line)
    return missing


def main():
    ap = argparse.ArgumentParser(description="Run the community bench suite against an already-running SmallTide server.")
    ap.add_argument("--base", default=None, help="server base URL (priority over --env-file)")
    ap.add_argument("--env-file", default=None, help="derive address from .env file (default: .env.qwen4 if present)")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--workloads", nargs="+", choices=ALL_WORKLOADS, default=ALL_WORKLOADS)
    ap.add_argument("--out-dir", default="results", help="where <workload>.json goes (default: results)")
    ap.add_argument("--runs", type=int, default=None, help="measured runs per workload (bench default: 3, one-shot 1)")
    ap.add_argument("--warmup", type=int, default=None, help="unmeasured warmup runs (bench default: 1, one-shot 0)")
    ap.add_argument("--temperature", type=float, default=None)
    ap.add_argument("--thinking", action="store_true", help="enable thinking mode (default off)")
    ap.add_argument("--seed-salt", default=None)
    ap.add_argument("--label", default=None, help="bench label (used in one-shot artifact filenames)")
    ap.add_argument("--compare-baseline", action="store_true",
                    help="show deltas vs the 2026-12-14 RX 9060 XT recommended medians")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and exit without running anything")
    args = ap.parse_args()

    out_dir = Path(args.out_dir) if os.path.isabs(args.out_dir) else REPO_ROOT / args.out_dir
    cmds = [(w, bench_cmd(args, w, out_dir / f"{w}.json")) for w in args.workloads]

    if args.dry_run:
        print("dry run — would execute:")
        for _w, cmd in cmds:
            print("  " + " ".join(cmd))
        return 0

    if not BENCH_PY.is_file():
        print(f"error: {BENCH_PY} not found", file=sys.stderr)
        return 2
    if preflight(args) is None:
        return 2
    if compile_activity():
        print("WARN  a cargo build seems to be running in parallel — medians/TTFT may be depressed; prefer an idle machine for submitted numbers")

    out_dir.mkdir(parents=True, exist_ok=True)
    failures = []
    for w, cmd in cmds:
        print(f"\n--- workload {w} ---", flush=True)
        proc = subprocess.run(cmd)
        if proc.returncode != 0:
            failures.append(w)
            print(f"WARN  workload {w} failed (bench.py exit {proc.returncode}); continuing")
    missing = summarize(args.workloads, out_dir, args.compare_baseline)
    if failures or missing:
        print(f"\ncompleted with gaps: failed={failures or '-'} missing={missing or '-'}")
        return 1
    print("\nall workloads done; JSON in", out_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
