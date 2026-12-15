#!/usr/bin/env python3
"""Headless check of the built-in chat page against a running SmallTide server.

    python tools/test_chat_page_headless.py [--env-file .env.qwen4]
    python tools/test_chat_page_headless.py --base http://127.0.0.1:7606
    python tools/test_chat_page_headless.py --port 7606 --no-generate
    python tools/test_chat_page_headless.py --browser       # also render in headless Edge/Chrome

Checks (exit 0 = all pass, 1 = any failure; browser absence is a SKIP):
  1. GET /chat and GET / serve the single-file chat page (markers, HTML content type)
  2. GET /expert-map serves the dashboard and links back to /chat
  3. GET /health answers status ok; GET /v1/models lists a model
  4. POST /v1/chat/completions (streaming, tiny) yields content/reasoning deltas,
     a final usage chunk and data: [DONE] -- unless --no-generate
  5. With --browser: headless Edge/Chrome renders the page, actually executes its
     script (model name + "ready" status appear in the dumped DOM)
  6. With --browser (and node available): CDP-driven web-tool workflow against a
     mock model inside the page — defaults off, standard group (web_search,
     web_fetch, web_image_fetch), deep group (research_request incl. wikipedia),
     image staging/attach, parallel batch calls, the enough button, and the
     tool-round limit. No real generation or external network is used; the
     mock intercepts fetch in-page.

Server address resolution: --base > --port > $BENCH_BASE > $SMALLTIDE_PORT/$SMALLTIDE_HOST
> --env-file > probe .env/.env.qwen4 candidates (identified via /health) > http://127.0.0.1:8000.
"""
import argparse
import json
import os
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
KNOWN_MODELS = {"inkling-2-mini", "qwen4-35b-a3b", "glm-5.3-flash"}
CHAT_MARKERS = ["<title>Chat</title>", "smalltide-chat", "/v1/chat/completions",
                'id="input"', 'id="send"', "sandbox", "importfile", "texRender",
                'id="webtools"', 'id="deeptools"', 'id="toolLogList"', "web_image_fetch",
                "research_request", "what the controls do"]

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))
    return ok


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


def http_get(base, path, api_key=None, timeout=10):
    """(status, headers, body_bytes); HTTP errors return their status instead of raising."""
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    req = urllib.request.Request(base.rstrip("/") + path, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.status, r.headers, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.headers, e.read()
    except urllib.error.URLError:
        return 0, None, b""  # unreachable: checks report FAIL instead of a traceback


def get_json(base, path, api_key=None, timeout=10):
    status, _headers, body = http_get(base, path, api_key, timeout)
    try:
        return status, json.loads(body.decode("utf-8", "replace"))
    except Exception:
        return status, None


def candidate_from_env_file(path):
    if not Path(path).is_file():
        return None
    values = parse_dotenv(path)
    try:
        port = int(values.get("SMALLTIDE_PORT") or 8000)
    except ValueError:
        return None
    if not 1 <= port <= 65535:
        return None
    return base_from(values.get("SMALLTIDE_HOST"), port), str(path)


def resolve_base(args):
    if args.base:
        return args.base, "--base"
    if args.port:
        return f"http://127.0.0.1:{args.port}", "--port"
    if os.environ.get("BENCH_BASE"):
        return os.environ["BENCH_BASE"], "$BENCH_BASE"
    if os.environ.get("SMALLTIDE_PORT"):
        try:
            return base_from(os.environ.get("SMALLTIDE_HOST"), int(os.environ["SMALLTIDE_PORT"])), "$SMALLTIDE_PORT"
        except ValueError:
            pass
    if args.env_file:
        path = args.env_file if os.path.isabs(args.env_file) else REPO_ROOT / args.env_file
        cand = candidate_from_env_file(path)
        if cand is None:
            raise SystemExit(f"error: --env-file {args.env_file}: no readable .env file with a valid SMALLTIDE_PORT there")
        return cand[0], f"--env-file {cand[1]}"
    candidates = []
    for name in [".env", ".env.qwen4"]:
        cand = candidate_from_env_file(REPO_ROOT / name)
        if cand and cand[0] not in [c[0] for c in candidates]:
            candidates.append(cand)
    for base, source in candidates:
        _status, health = get_json(base, "/health", args.api_key, timeout=2)
        if isinstance(health, dict) and health.get("status") == "ok" and health.get("model") in KNOWN_MODELS:
            return base, source
    if candidates:
        return candidates[0]
    return "http://127.0.0.1:8000", "default"


def find_browser():
    env = os.environ.get("SMALLTIDE_BROWSER")
    candidates = [env] if env else []
    for name in ("msedge", "chrome", "google-chrome", "chromium", "chromium-browser"):
        found = shutil.which(name)
        if found:
            candidates.append(found)
    candidates += [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    ]
    return next((c for c in candidates if c and os.path.isfile(c)), None)


def browser_check(base, model):
    exe = find_browser()
    if not exe:
        print("SKIP  browser render (no Edge/Chrome/Chromium found; set SMALLTIDE_BROWSER to force one)")
        return True
    url = base.rstrip("/") + "/chat"
    try:
        proc = subprocess.run(
            [exe, "--headless", "--disable-gpu", "--no-sandbox", "--dump-dom",
             "--virtual-time-budget=8000", url],
            capture_output=True, timeout=60)
    except Exception as e:
        return check("browser renders /chat (script executed)", False, f"{e}")
    dom = proc.stdout.decode("utf-8", "replace")
    ok = 'id="input"' in dom and "smalltide-chat" in dom
    if model:
        ok = ok and model in dom
    ok = ok and ">ready<" in dom
    return check("browser renders /chat (script executed, model + ready status in DOM)", ok,
                 f"{Path(exe).name}, {len(dom)} bytes of DOM")


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def browser_webtools_check(base):
    exe = find_browser()
    if not exe:
        print("SKIP  browser web-tools workflow (no Edge/Chrome/Chromium found)")
        results.append(True)
        return True
    node = shutil.which("node")
    if not node:
        print("SKIP  browser web-tools workflow (node not found; needed for the CDP driver)")
        results.append(True)
        return True
    helper = REPO_ROOT / "tools" / "test_chat_page_webtools_cdp.js"
    if not helper.is_file():
        return check("browser web-tools workflow (CDP mock model)", False, f"helper missing: {helper}")
    try:
        proc = subprocess.run([node, str(helper), base.rstrip("/"), str(free_port()), exe],
                              capture_output=True, timeout=300)
        out = (proc.stdout.decode("utf-8", "replace") + proc.stderr.decode("utf-8", "replace")).strip()
        for line in out.splitlines():
            print("  | " + (line if len(line) <= 220 else line[:217] + "…"))
        return check("browser web-tools workflow (CDP mock model)", proc.returncode == 0,
                     f"node exit={proc.returncode}")
    except Exception as e:
        return check("browser web-tools workflow (CDP mock model)", False, f"{type(e).__name__}: {e}")


def main():
    ap = argparse.ArgumentParser(description="Headless-check the built-in SmallTide chat page against a running server.")
    ap.add_argument("--base", default=None, help="server base URL, e.g. http://127.0.0.1:7606")
    ap.add_argument("--port", type=int, default=None, help="shorthand for --base http://127.0.0.1:<port>")
    ap.add_argument("--env-file", default=None, help="derive the address from this .env file (e.g. .env.qwen4)")
    ap.add_argument("--api-key", default=None)
    ap.add_argument("--prompt", default="Say hi in five words or fewer.")
    ap.add_argument("--max-tokens", type=int, default=16)
    ap.add_argument("--timeout", type=int, default=180, help="generation timeout in seconds")
    ap.add_argument("--no-generate", action="store_true", help="skip the tiny streaming generation check")
    ap.add_argument("--browser", action="store_true", help="also render the page in headless Edge/Chrome and inspect the DOM")
    args = ap.parse_args()

    base, source = resolve_base(args)
    print(f"note: checking {base} (from {source})")

    # 1. chat page at /chat and /
    for path in ("/chat", "/"):
        status, headers, body = http_get(base, path, args.api_key)
        text = body.decode("utf-8", "replace")
        missing = [mk for mk in CHAT_MARKERS if mk not in text]
        ctype = (headers.get_content_type() if headers else "") or ""
        check(f"GET {path} serves chat page", status == 200 and ctype == "text/html" and not missing,
              f"status={status} type={ctype}" + (f" missing={missing}" if missing else ""))

    # 2. expert map + cross-link (GLM-5 server has no expert map: report, don't fail the page check)
    status, _h, body = http_get(base, "/expert-map", args.api_key)
    text = body.decode("utf-8", "replace")
    if status == 200:
        check("GET /expert-map links to /chat", 'href="/chat"' in text)
    else:
        print(f"SKIP  GET /expert-map (status={status}; GLM-5 server has no expert map)")
        results.append(True)

    # 3. health + models
    status, health = get_json(base, "/health", args.api_key)
    model_name = health.get("model") if isinstance(health, dict) else None
    check("GET /health", status == 200 and isinstance(health, dict) and health.get("status") == "ok",
          f"model={model_name!r}")
    status, models = get_json(base, "/v1/models", args.api_key)
    served = None
    if isinstance(models, dict) and models.get("data"):
        served = models["data"][0].get("id")
    check("GET /v1/models", status == 200 and bool(served), f"served model={served!r}")

    # 4. tiny streaming generation (what the page itself does)
    if not args.no_generate:
        payload = {
            "messages": [{"role": "user", "content": args.prompt}],
            "stream": True,
            "max_tokens": args.max_tokens,
            "temperature": 0.0,
            "reasoning_effort": "none",
        }
        if served:
            payload["model"] = served
        req = urllib.request.Request(
            base.rstrip("/") + "/v1/chat/completions",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json", **({"Authorization": f"Bearer {args.api_key}"} if args.api_key else {})})
        chunks, saw_done, saw_usage, saw_timings, saw_content = 0, False, False, False, False
        t0 = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=args.timeout) as resp:
                for raw in resp:
                    line = raw.decode("utf-8", "replace").strip()
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        saw_done = True
                        break
                    try:
                        obj = json.loads(data)
                    except ValueError:
                        continue
                    chunks += 1
                    if obj.get("usage"):
                        saw_usage = True
                    if obj.get("timings"):
                        saw_timings = True
                    delta = ((obj.get("choices") or [{}])[0] or {}).get("delta") or {}
                    if delta.get("content") or delta.get("reasoning_content"):
                        saw_content = True
            elapsed = time.perf_counter() - t0
            check("POST /v1/chat/completions streams", saw_done and saw_content and saw_usage,
                  f"{chunks} chunks, usage={'yes' if saw_usage else 'no'}, timings={'yes' if saw_timings else 'no'}, {elapsed:.1f}s")
        except urllib.error.HTTPError as e:
            check("POST /v1/chat/completions streams", False, f"HTTP {e.code}: {e.read()[:200]!r}")
        except Exception as e:
            check("POST /v1/chat/completions streams", False, f"{type(e).__name__}: {e}")

    # 5. optional real browser render + CDP web-tools workflow (mock model)
    if args.browser:
        browser_check(base, served)
        browser_webtools_check(base)

    passed = sum(results)
    print(f"\n{passed}/{len(results)} checks passed")
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    sys.exit(main())
