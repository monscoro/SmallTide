// Headless-Edge CDP test for the chat page's browser web tools, against a mock model.
//
// Usage: node tools/test_chat_page_webtools_cdp.js <base-url> <cdp-port> <edge-or-chrome-exe>
// The page's own fetch is intercepted inside the page: /v1/chat/completions is answered
// by a deterministic mock model, and the public tool endpoints (DuckDuckGo, Wikipedia,
// OpenAlex, a PNG, a quick page) return canned responses — no real network, no real
// SmallTide generation needed beyond serving the page. Invoked by
// tools/test_chat_page_headless.py --browser (smalltide.cmd test ... --browser).
"use strict";
const { spawn } = require("child_process");
const fs = require("fs"), os = require("os"), path = require("path");

const base = (process.argv[2] || "http://127.0.0.1:8000").replace(/\/$/, "");
const CDP_PORT = parseInt(process.argv[3] || "19265", 10);
const EXE = process.argv[4];
const sleep = ms => new Promise(r => setTimeout(r, ms));
const results = [];
function record(name, ok, detail) {
  results.push(ok);
  console.log((ok ? "PASS" : "FAIL") + "  " + name + (detail ? "  (" + detail + ")" : ""));
}

// Runs inside the page: replaces window.fetch with mock-model + canned tool endpoints.
function installMocks() {
  const orig = window.fetch.bind(window);
  window.__posts = [];
  function sse(content, finish) {
    const chunk = (delta, fin, extra) => {
      const o = { choices: [{ delta, finish_reason: fin || null }] };
      if (extra) Object.assign(o, extra);
      return "data: " + JSON.stringify(o) + "\n\n";
    };
    return chunk({ content }) +
      chunk({}, "stop", { usage: { prompt_tokens: 20, completion_tokens: 5, total_tokens: 25 }, timings: { predicted_per_second: 40 } }) +
      "data: [DONE]\n\n";
  }
  function toolSse(name, args, id) {
    let s = "data: " + JSON.stringify({ choices: [{ delta: { tool_calls: [{ index: 0, id, type: "function", function: { name, arguments: JSON.stringify(args) } }] }, finish_reason: null }] }) + "\n\n";
    s += "data: " + JSON.stringify({ choices: [{ delta: {}, finish_reason: "tool_calls" }] }) + "\n\n";
    return s + "data: [DONE]\n\n";
  }
  function toolSseMulti(calls) {
    const tcs = calls.map((c, i) => ({ index: i, id: c[2], type: "function", function: { name: c[0], arguments: JSON.stringify(c[1]) } }));
    let s = "data: " + JSON.stringify({ choices: [{ delta: { tool_calls: tcs }, finish_reason: null }] }) + "\n\n";
    s += "data: " + JSON.stringify({ choices: [{ delta: {}, finish_reason: "tool_calls" }] }) + "\n\n";
    return s + "data: [DONE]\n\n";
  }
  function lastUser(msgs) {
    for (let i = msgs.length - 1; i >= 0; i--) {
      const m = msgs[i];
      if (m.role !== "user") continue;
      if (typeof m.content === "string") return m.content;
      if (Array.isArray(m.content)) { const t = m.content.find(p => p && p.type === "text"); if (t) return t.text || ""; }
    }
    return "";
  }
  function hasImage(msgs) {
    return msgs.some(m => Array.isArray(m.content) && m.content.some(p => p && p.type === "image_url"));
  }
  window.fetch = function (input, init) {
    const url = String((input && input.url) || input);
    const opts = init || {};
    if (url.includes("/v1/chat/completions")) {
      let payload = {};
      try { payload = JSON.parse(opts.body || "{}"); } catch (e) {}
      window.__posts.push(payload);
      const msgs = payload.messages || [];
      const toolMsgs = msgs.filter(m => m.role === "tool");
      const user = lastUser(msgs);
      let body;
      if (toolMsgs.length && !payload.tools) body = sse("final-no-tools");
      else if (toolMsgs.length) {
        const c = String(toolMsgs[toolMsgs.length - 1].content || "");
        if (c.includes("== wikipedia ==") && c.includes("== papers ==")) body = sse("done-deep");
        else if (c.includes("Bing Paper")) body = sse("done-bing");
        else if (c.includes("Duck canned abstract")) body = sse("done-websearch");
        else if (c.includes("Fallback Paper")) body = sse("done-fallback");
        else if (c.includes("NOT been sent")) body = sse("staged-answer");
        else if (c.includes("delayed")) body = sse("done-parallel");
        else if (c.includes("quick page text")) body = toolSse("web_fetch", { url: "https://quick.example/page" }, "call_loop_" + window.__posts.length);
        else body = sse("unexpected tool result");
      } else if (hasImage(msgs) && user.includes("what is it")) body = sse("image-answer");
      else if (user.includes("parallel please")) body = toolSseMulti([
        ["web_fetch", { url: "https://delay.example/first" }, "call_p1"],
        ["web_fetch", { url: "https://delay.example/second" }, "call_p2"]]);
      else if (user.includes("enough please")) body = toolSse("web_fetch", { url: "https://hang.example/page" }, "call_hang");
      else if (user.includes("loop please")) body = toolSse("web_fetch", { url: "https://quick.example/page" }, "call_loop0");
      else if (user.includes("fetch image")) body = toolSse("web_image_fetch", { url: "https://img.example/pic.png" }, "call_img");
      else if (user.includes("deep please")) body = toolSse("research_request", { query: "llm serving", sources: ["wikipedia", "papers"] }, "call_deep");
      else if (user.includes("bing search")) body = toolSse("web_search", { query: "bingterm" }, "call_bing");
      else if (user.includes("fallback search")) body = toolSse("web_search", { query: "fallbackterm" }, "call_fb");
      else if (user.includes("std search")) body = toolSse("web_search", { query: "cats" }, "call_std");
      else body = sse("plain-answer");
      return Promise.resolve(new Response(body, { headers: { "Content-Type": "text/event-stream" } }));
    }
    const json = o => Promise.resolve(new Response(JSON.stringify(o), { headers: { "Content-Type": "application/json" } }));
    if (url.includes("r.jina.ai/https://www.bing.com/search")) {
      const md = "1.   ## [**Bing** Paper](https://www.bing.com/ck/a?!&&p=abc&u=a1aHR0cHM6Ly9leGFtcGxlLm9yZy9wYXBlcg&ntb=1)\n\nBing snippet here.";
      return Promise.resolve(new Response(md, { headers: { "Content-Type": "text/plain" } }));
    }
    if (url.includes("r.jina.ai/https://html.duckduckgo.com/html/")) {
      if (url.includes("bingterm")) return Promise.resolve(new Response("No results found.", { headers: { "Content-Type": "text/plain" } }));
      const md = [
        "Title: q at DuckDuckGo", "", "Markdown Content:", "",
        "## [[2505.09388] Fallback Paper - arXiv.org](https://duckduckgo.com/l/?uddg=https%3A%2F%2Farxiv.org%2Fabs%2F2505.09388&rut=abc)", "",
        "[![Image 1](https://external-content.duckduckgo.com/ip3/arxiv.org.ico)](https://duckduckgo.com/l/?uddg=https%3A%2F%2Farxiv.org%2Fabs%2F2505.09388&rut=abc)", "",
        "[**Fallback** snippet text here.](https://duckduckgo.com/l/?uddg=https%3A%2F%2Farxiv.org%2Fabs%2F2505.09388&rut=abc)"
      ].join("\n");
      return Promise.resolve(new Response(md, { headers: { "Content-Type": "text/plain" } }));
    }
    if (url.includes("api.duckduckgo.com")) {
      const q = new URL(url).searchParams.get("q") || "";
      if (q.includes("fallbackterm") || q.includes("bingterm")) return json({ AbstractText: "", AbstractURL: "", RelatedTopics: [] });  // empty Instant Answer
      return json({ AbstractText: "Duck canned abstract", AbstractURL: "https://example.com/a", RelatedTopics: [] });
    }
    if (url.includes("en.wikipedia.org")) return json({ query: { search: [{ title: "Serving (computing)", snippet: "<span>Wiki snippet</span>" }] } });
    if (url.includes("api.openalex.org")) return json({ meta: { count: 1 }, results: [{ title: "Deep Paper", publication_year: 2025, doi: "https://doi.org/10.1/x", open_access: { oa_url: null }, authorships: [{ author: { display_name: "Ada Lovelace" } }], primary_location: null }] });
    if (url.includes("img.example/pic.png")) {
      const bytes = Uint8Array.from(atob("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8DwHwAFAAH/q842iQAAAABJRU5ErkJggg=="), c => c.charCodeAt(0));
      return Promise.resolve(new Response(bytes, { headers: { "Content-Type": "image/png" } }));
    }
    if (url.includes("delay.example/")) {
      const first = url.includes("/first");
      const ms = first ? 900 : 100;
      return new Promise((resolve, reject) => {
        const to = setTimeout(() => resolve(new Response("<html><body>delayed " + (first ? "first" : "second") + " text</body></html>", { headers: { "Content-Type": "text/html" } })), ms);
        const sig = opts.signal;
        if (sig) sig.addEventListener("abort", () => { clearTimeout(to); reject(new DOMException("Aborted", "AbortError")); }, { once: true });
      });
    }
    if (url.includes("quick.example/page")) return Promise.resolve(new Response("<html><body>quick page text</body></html>", { headers: { "Content-Type": "text/html" } }));
    if (url.includes("hang.example/page")) return new Promise((_, rej) => {
      const sig = opts.signal;
      if (sig) {
        if (sig.aborted) rej(new DOMException("Aborted", "AbortError"));
        else sig.addEventListener("abort", () => rej(new DOMException("Aborted", "AbortError")), { once: true });
      }
    });
    return orig(input, opts);
  };
  return true;
}

async function main() {
  if (!EXE || !fs.existsSync(EXE)) { console.log("FAIL  browser exe not found: " + EXE); process.exit(1); }
  const profile = fs.mkdtempSync(path.join(os.tmpdir(), "edge-webtools-"));
  const edge = spawn(EXE, ["--headless", "--disable-gpu", "--no-sandbox",
    `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${profile}`, "--window-size=1400,900", "about:blank"], { stdio: "ignore" });
  try {
    let targets = null;
    for (let i = 0; i < 75 && !targets; i++) {
      try { const r = await fetch(`http://127.0.0.1:${CDP_PORT}/json/list`); targets = (await r.json()).filter(t => t.type === "page"); if (!targets.length) targets = null; } catch (e) {}
      if (!targets) await sleep(200);
    }
    if (!targets) throw new Error("CDP endpoint never came up");
    const ws = new WebSocket(targets[0].webSocketDebuggerUrl);
    await new Promise((res, rej) => { ws.onopen = res; ws.onerror = rej; });
    let id = 0; const pending = new Map();
    ws.onmessage = e => { const m = JSON.parse(e.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } };
    const send = (method, params = {}) => new Promise(res => { const i = ++id; pending.set(i, res); ws.send(JSON.stringify({ id: i, method, params })); });
    const ev = async expr => {
      const r = await send("Runtime.evaluate", { expression: expr, returnByValue: true, awaitPromise: true });
      if (r.result && r.result.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 400));
      return r.result && r.result.result && r.result.result.value;
    };
    await send("Page.enable"); await send("Runtime.enable");
    await send("Page.navigate", { url: base + "/chat" });
    await sleep(1000);
    await ev("(" + installMocks.toString() + ")()");

    const snap = () => ev(`(() => {
      const as = document.querySelectorAll('.msg.assistant'); const last = as[as.length - 1];
      const entry = document.querySelector('#toolLogList .tl-item.image');
      const chip = document.querySelector('#attachTray .chip');
      const posts = (window.__posts || []).map(p => ({
        names: (p.tools || []).map(t => t.function.name),
        hasTools: !!p.tools,
        deepEnum: (() => { const t = (p.tools || []).find(t => t.function.name === 'research_request');
          return t ? t.function.parameters.properties.sources.items.enum : null; })(),
        hasImage: (p.messages || []).some(m => Array.isArray(m.content) && m.content.some(x => x && x.type === 'image_url')),
        dateSys: (p.messages || []).some(m => m.role === 'system' && String(m.content || '').includes('Current date:')),
        toolText: (p.messages || []).filter(m => m.role === 'tool').map(m => String(m.content || '')).join('\\n'),
        toolIds: (p.messages || []).filter(m => m.role === 'tool').map(m => m.tool_call_id)
      }));
      const det = document.getElementById('toolLogDetails'), guide = document.getElementById('guide');
      return { idle: document.getElementById('stop').hidden,
               logAfterGuide: !!(det && guide && (guide.compareDocumentPosition(det) & 4)),
               text: last ? last.querySelector('.text').textContent : "",
               note: last ? last.querySelector('.toolnote').textContent : "",
               web: document.getElementById('webtools').checked, deep: document.getElementById('deeptools').checked,
               hasThumb: !!document.querySelector('#toolLogList .tl-thumb'),
               entryText: entry ? entry.textContent : "",
               chipText: chip ? chip.textContent : "", chipTitle: chip ? chip.title : "",
               chips: document.querySelectorAll('#attachTray .chip').length,
               log: [...document.querySelectorAll('#toolLogList .tl-item')].map(li => li.textContent),
               posts };
    })()`);
    const waitFor = async pred => { let s; for (let i = 0; i < 200; i++) { s = await snap(); if (pred(s)) return s; await sleep(150); } return s; };
    const ask = txt => ev(`document.getElementById('input').value=${JSON.stringify(txt)}; document.getElementById('send').click();`);
    const setToggles = (w, d) => ev(`(() => { const a = document.getElementById('webtools'), b = document.getElementById('deeptools');
      a.checked = ${w}; b.checked = ${d}; a.dispatchEvent(new Event('change')); b.dispatchEvent(new Event('change')); return true; })()`);

    // 1. Defaults off: no tool definitions leave the page.
    let s = await snap();
    record("web tools default off", s.web === false && s.deep === false);
    record("tool activity panel sits below the guide", s.logAfterGuide === true);
    let mark = s.posts.length;
    await ask("plain hello");
    s = await waitFor(x => x.idle && x.text.includes("plain-answer"));
    record("no tools defined by default", s.posts.slice(mark).every(p => !p.hasTools));
    record("requests carry the current date as system context", s.posts.slice(mark).every(p => p.dateSys));

    // 2. Standard group: web_search + web_fetch + web_image_fetch; DuckDuckGo executes.
    await setToggles(true, false);
    mark = (await snap()).posts.length;
    await ask("std search");
    s = await waitFor(x => x.idle && x.text.includes("done-websearch"));
    record("standard group defines web_search/web_fetch/web_image_fetch",
      s.posts.slice(mark).every(p => JSON.stringify(p.names) === JSON.stringify(["web_search", "web_fetch", "web_image_fetch"])));
    record("web_search executes (DuckDuckGo result reaches the model)",
      s.posts.slice(mark).some(p => p.toolText.includes("Duck canned abstract")));
    record("web_search always fetches DDG HTML and combines it with the IA abstract",
      s.posts.slice(mark).some(p => p.toolText.includes("Duck canned abstract") && p.toolText.includes("Fallback Paper")));

    // 3. Deep group alone: research_request with the deep enum (incl. wikipedia, excl. web).
    await setToggles(false, true);
    mark = (await snap()).posts.length;
    await ask("deep please");
    s = await waitFor(x => x.idle && x.text.includes("done-deep"));
    const deepPosts = s.posts.slice(mark);
    record("deep group defines only research_request",
      deepPosts.length === 2 && deepPosts.every(p => JSON.stringify(p.names) === JSON.stringify(["research_request"])));
    record("research_request enum is hn/papers/archive/wikipedia (no web)",
      deepPosts.every(p => JSON.stringify(p.deepEnum) === JSON.stringify(["hn", "papers", "archive", "wikipedia"])));
    record("deep sources execute in parallel sections (wikipedia + papers)",
      deepPosts.some(p => p.toolText.includes("== wikipedia ==") && p.toolText.includes("Wiki snippet") && p.toolText.includes("== papers ==")));

    // 4. web_image_fetch staging: preview in log, nothing sent, attach copies source into tray.
    await setToggles(true, false);
    mark = (await snap()).posts.length;
    await ask("fetch image");
    s = await waitFor(x => x.idle && x.text.includes("staged-answer"));
    record("web_image_fetch stages preview in log with source named",
      s.hasThumb && s.entryText.includes("source: https://img.example/pic.png"));
    record("staged image is not sent (no tray chip, no image part yet)",
      s.chips === 0 && s.posts.every(p => !p.hasImage));
    await ev(`(() => { [...document.querySelector('#toolLogList .tl-item.image').querySelectorAll('button')].find(b => b.textContent === 'attach').click(); return true; })()`);
    s = await waitFor(x => x.chipText.includes("img.example"));
    record("attach puts source-labelled chip in tray (host + full URL tooltip)",
      s.chips === 1 && s.chipText.includes("pic.png") && s.chipText.includes("img.example") &&
      s.chipTitle === "Fetched from https://img.example/pic.png");
    mark = s.posts.length;
    await ask("what is it");
    s = await waitFor(x => x.idle && x.text.includes("image-answer"));
    record("attached image travels with the next user message only",
      s.posts.slice(mark).length === 1 && s.posts.slice(mark)[0].hasImage);

    // 5. Round limit: endless tool demands end in a final no-tools request, logged.
    await setToggles(true, false);
    mark = (await snap()).posts.length;
    await ask("loop please");
    s = await waitFor(x => x.idle && x.text.includes("final-no-tools"));
    const loopPosts = s.posts.slice(mark);
    record("round limit falls back to a final answer without tools",
      loopPosts.length === 44 && loopPosts.slice(0, 43).every(p => p.hasTools) && !loopPosts[43].hasTools,
      "posts=" + loopPosts.length + " (43 with tools, last without)");
    record("tool activity log shows rounds and the limit",
      s.log.join("\n").includes("web_fetch") && s.log.join("\n").includes("final answer without tools"),
      "last: " + (s.log[s.log.length - 1] || "").slice(-60));

    // 6. Enough button: abort a hanging tool fetch, finish the turn without tools.
    await setToggles(true, false);
    mark = (await snap()).posts.length;
    await ask("enough please");
    s = await waitFor(x => !x.idle && x.log.join("\n").includes("hang.example/page"));
    await ev(`document.getElementById('toolLogEnough').click()`);
    s = await waitFor(x => x.idle && x.text.includes("final-no-tools"));
    const enoughPosts = s.posts.slice(mark);
    record("enough button stops tool use and finishes without tools",
      enoughPosts.length === 2 && enoughPosts[0].hasTools && !enoughPosts[1].hasTools &&
      enoughPosts[1].toolText.includes("tool use stopped by user"),
      "posts=" + enoughPosts.length + " text=" + JSON.stringify(s.text) + " note=" + JSON.stringify(s.note));
    record("enough is logged in the tool activity log",
      s.log.join("\n").includes("enough — tool use stopped by user"));

    // 7. Parallel batch: two fetches in one response run concurrently (fast finishes first).
    await setToggles(true, false);
    const beforePar = await snap();
    mark = beforePar.posts.length;
    const logMark = beforePar.log.length;
    await ask("parallel please");
    s = await waitFor(x => x.idle && x.text.includes("done-parallel"));
    const parPosts = s.posts.slice(mark);
    const doneMs = [...s.log.slice(-10).join("\n").matchAll(/round (\d+): web_fetch done \(\d+ chars, (\d+) ms\)/g)]
      .filter(m => +m[1] === 1).map(m => +m[2]);
    record("batch tool calls run in parallel (fast call finishes first)",
      doneMs.length === 2 && doneMs[0] < 450 && doneMs[1] > 700,
      "done ms order=" + doneMs.join(","));
    record("parallel results are appended in call order",
      parPosts.length === 2 && JSON.stringify(parPosts[1].toolIds) === JSON.stringify(["call_p1", "call_p2"]));

    // 8. DDG fallback: empty Instant Answer -> HTML results via the reader proxy, redirects decoded.
    await setToggles(true, false);
    mark = (await snap()).posts.length;
    await ask("fallback search");
    s = await waitFor(x => x.idle && x.text.includes("done-fallback"));
    const fbText = s.posts.slice(mark).map(p => p.toolText).join("\n");
    record("web_search falls back to DDG HTML via reader when Instant Answer is empty",
      fbText.includes("Fallback Paper") && fbText.includes("https://arxiv.org/abs/2505.09388") && !fbText.includes("duckduckgo.com/l/"),
      "toolText head=" + JSON.stringify(fbText.slice(0, 120)));

    // 9. Bing last resort: Instant Answer and DDG HTML both empty -> Bing via reader.
    await setToggles(true, false);
    mark = (await snap()).posts.length;
    await ask("bing search");
    s = await waitFor(x => x.idle && x.text.includes("done-bing"));
    const bingText = s.posts.slice(mark).map(p => p.toolText).join("\n");
    record("web_search falls back to Bing via reader when DuckDuckGo returns nothing",
      bingText.includes("Bing web results") && bingText.includes("Bing Paper") &&
      bingText.includes("https://example.org/paper") && !bingText.includes("bing.com/ck/"),
      "toolText head=" + JSON.stringify(bingText.slice(0, 120)));

    console.log(results.filter(Boolean).length + "/" + results.length + " web-tool checks passed");
    ws.close();
    process.exitCode = results.every(Boolean) ? 0 : 1;
  } finally { try { edge.kill(); } catch (e) {} }
}
main().catch(e => { console.error("ERROR:", e.message); process.exit(2); });
