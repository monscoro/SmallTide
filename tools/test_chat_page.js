#!/usr/bin/env node
// Unit tests for the built-in chat page (crates/smalltide-cli/src/chat.html).
//
// No dependencies and no build step (Node >= 18): the inline <script> is extracted,
// syntax-checked as a whole, and its DOM-free segment (markdown, the TeX-subset
// renderer, attachment/payload builders, perf/context text, import normalization)
// is executed in a vm context and exercised directly. DOM wiring (streaming,
// buttons, presets) is covered by the Rust structural tests in
// crates/smalltide-cli/src/expert_map.rs and by manual checks against a live server.
//
// Run:  node tools/test_chat_page.js
"use strict";

const assert = require("assert");
const fs = require("fs");
const path = require("path");
const vm = require("vm");

const htmlPath = path.join(__dirname, "..", "crates", "smalltide-cli", "src", "chat.html");
const html = fs.readFileSync(htmlPath, "utf8");

let passed = 0;
function t(name, fn) {
  fn();
  passed++;
  console.log("ok - " + name);
}
// deepStrictEqual would fail on vm-realm prototypes; compare structurally via JSON.
const eqJson = (a, b) => assert.strictEqual(JSON.stringify(a), JSON.stringify(b));

// ---------------------------------------------------------------- extraction
const match = html.match(/<script>([\s\S]*)<\/script>/);
assert(match, "inline <script> block not found in chat.html");
const script = match[1];

t("script compiles (syntax)", () => {
  new vm.Script(script);
});

t("page is self-contained (no external assets)", () => {
  assert(!html.includes("<script src"), "no external script");
  assert(!html.includes("<link"), "no external stylesheet");
  assert(!/(src|href)\s*=\s*"https?:/.test(html), "no external assets loaded (fetch targets for opt-in web tools are fine)");
  assert(html.includes('id="input"') && html.includes('id="send"'), "core elements present");
});

const PURE_START = script.indexOf("const esc =");
const PURE_END = script.indexOf("// ------------------------------------------------------------- state");
assert(PURE_START >= 0 && PURE_END > PURE_START, "pure-segment markers (esc .. state) not found in chat.html");
const ctx = { TextDecoder, TextEncoder, URL, atob };  // vm contexts don't inherit Node globals
vm.createContext(ctx);
vm.runInContext(
  script.slice(PURE_START, PURE_END) +
    "\n;globalThis.__api = { esc, inline, md, mdBlock, texRender, withTextAttachments, payloadMessage, payloadMessages, dateContextLine, fmtTok, perfText, headlineRate, contextText, importNormalize, modelDefaults, modelPreset, outlineLabel, decodeTextBytes, isFetchableUrl, isNonPublicHost, webImageType, webImageName, webSourceHost, iaAbstractText, ddgHtmlMarkdownText, bingHtmlMarkdownText, parseSearchResults, gdeltNewsText, stripHtmlText, parseToolArgs, toolArgSummary, webToolDefs, archiveSearchText, jinaFallbackUrl, hnFormat, openAlexText, normSources, combineResearch };",
  ctx
);
const { md, texRender, withTextAttachments, payloadMessage, payloadMessages, dateContextLine, fmtTok, perfText, headlineRate, contextText, importNormalize, modelDefaults, modelPreset, outlineLabel, decodeTextBytes, isFetchableUrl, isNonPublicHost, webImageType, webImageName, webSourceHost, iaAbstractText, ddgHtmlMarkdownText, bingHtmlMarkdownText, parseSearchResults, gdeltNewsText, stripHtmlText, parseToolArgs, toolArgSummary, webToolDefs, archiveSearchText, jinaFallbackUrl, hnFormat, openAlexText, normSources, combineResearch } = ctx.__api;

// ---------------------------------------------------------------- markdown
t("markdown: headings, bold, lists, inline code", () => {
  const out = md("# Title\n\nHello **bold** and `x<y`.\n\n- one\n- two");
  assert(out.includes("<h1>Title</h1>"), out);
  assert(out.includes("<strong>bold</strong>"), out);
  assert(out.includes("<code>x&lt;y</code>"), out);
  assert(out.includes("<li>one</li>") && out.includes("<li>two</li>"), out);
  assert(md("this is *italic* done").includes("<em>italic</em>"), "italic without lookbehind");
});

t("markdown: fenced code is escaped and stays code", () => {
  const out = md("```python\n<script>alert(1)</script>\n```");
  assert(out.includes("<pre><code>"), out);
  assert(out.includes("&lt;script&gt;") && !out.includes("<script>alert"), out);
});

t("markdown: GFM tables with alignment; pipe text is not a table", () => {
  const out = md("| A | B |\n|---|:---:|\n| 1 | **x** |\n| 2 | 3 |");
  assert(out.includes("<table>") && out.includes("<th>A</th>"), out);
  assert(out.includes('style="text-align:center"'), out);
  assert(out.includes("<strong>x</strong>") && out.includes("<td>2</td>"), out);
  assert(!md("a | b\njust a paragraph").includes("<table>"), "no separator row -> no table");
  const spaced = md("| A | B |\n| : --- | --- : |\n| 1 | 2 |");
  assert(spaced.includes("<table>") && spaced.includes('style="text-align:left"'), spaced);
});

t("markdown: raw HTML in prose is escaped", () => {
  const out = md("plain <img src=x onerror=alert(1)> text");
  assert(!out.includes("<img") && out.includes("&lt;img"), out);
});

// ---------------------------------------------------------------- TeX subset
t("tex: fractions, nesting, scripts, sqrt, binom", () => {
  const frac = texRender("\\frac{a+b}{2}");
  assert(frac.includes("mx-frac") && frac.includes("<i>a</i>"), frac);
  assert((texRender("\\frac{\\frac{1}{2}}{3}").match(/mx-frac/g) || []).length >= 2, "nested frac");
  assert(texRender("x^2").includes("<sup>2</sup>"), "superscript");
  assert(texRender("x_i").includes("<sub><i>i</i></sub>"), "subscript");
  const both = texRender("x_{i}^{2}");
  assert(both.includes("<sub>") && both.includes("<sup>2</sup>"), both);
  assert(texRender("\\sqrt{x+1}").includes("mx-rad"), "sqrt");
  assert(texRender("\\sqrt[3]{8}").includes("mx-rootidx"), "root index");
  assert(texRender("\\binom{n}{k}").includes("mx-binom"), "binom");
});

t("tex: big operators with limits, greek, functions, fonts, accents", () => {
  const sum = texRender("\\sum_{i=1}^{n} i");
  assert(sum.includes("mx-bigopwrap") && sum.includes("<i>i</i>=1"), sum);
  const lim = texRender("\\lim_{x\\to 0} f(x)");
  assert(lim.includes("mx-bigopwrap") && lim.includes("→") && lim.includes(">lim<"), lim);
  assert(texRender("\\alpha+\\beta=\\pi").includes("α"), "greek");
  assert(texRender("\\sin^2\\theta=1").includes("mx-fn"), "upright function name");
  assert(texRender("\\text{hello world}").includes("hello world"), "\\text keeps spaces");
  assert(texRender("\\mathbb{R}").includes("ℝ"), "double-struck");
  assert(texRender("\\hat{x}").includes("x\u0302"), "accent combining char on the letter");
  assert(texRender("\\left(\\frac{a}{b}\\right)").includes("mx-frac"), "\\left..\\right");
});

t("tex: unsupported input returns null (raw fallback upstream)", () => {
  for (const bad of ["\\begin{matrix}a\\end{matrix}", "\\frac{a}", "{a", "a}", "\\sqrt", "x^^2"])
    assert.strictEqual(texRender(bad), null, "expected null for: " + bad);
});

t("tex: boxed/braces/arrows/stacks + unknown command literal passthrough", () => {
  assert(texRender("\\boxed{x+1}").includes("mx-box"), "boxed");
  assert(texRender("\\underbrace{a+b}_{i}").includes("mx-underbrace"), "underbrace (script attaches)");
  assert(texRender("\\xrightarrow{f}").includes("mx-xarrow"), "xrightarrow");
  assert(texRender("\\overset{\\alpha}{x}").includes("mx-stack"), "overset");
  const unk = texRender("\\badcmd x+1");
  assert(unk !== null && unk.includes("\\badcmd") && unk.includes("<i>x</i>"), "unknown literal, rest renders: " + unk);
});

t("decodeTextBytes: utf-16 BOM, utf-8, binary probe", () => {
  assert.strictEqual(decodeTextBytes(new Uint8Array([0xff, 0xfe, 0x68, 0, 0x69, 0])).text, "hi");
  assert.strictEqual(decodeTextBytes(new Uint8Array([0x41, 0, 0x42, 0])).binary, true);
  assert.strictEqual(decodeTextBytes(new TextEncoder().encode("héllo")).text, "héllo");
});

t("tex integration: inline/display delimiters, currency is not math, structural errors fall back raw", () => {
  const inlineMath = md("inline $x^2$ done");
  assert(inlineMath.includes('<span class="mx">') && inlineMath.includes("<sup>2</sup>"), inlineMath);
  assert(md("disp:\n\n$$\\frac{1}{2}$$\n\nend").includes('<div class="mx-display mx">'), "display block");
  assert(md("\\(\\alpha\\)").includes('<span class="mx">'), "\\(...\\)");
  assert(md("\\[y=1\\]").includes('<div class="mx-display mx">'), "\\[...\\]");
  assert(!md("It cost $5 and $10 today").includes('class="mx"'), "currency pair stays text");
  assert(!md("```\n$x^2$\n```").includes('class="mx"'), "no math inside code fences");
  const raw = md("$$\\unknown{x}$$");
  assert(raw.includes('<div class="mx-display mx">') && raw.includes("\\unknown"), raw);
  assert(md("$$\\frac{a}$$").includes('<div class="mx-raw">'), "structural error still falls back raw");
});

// ---------------------------------------------------------------- attachments & payloads
t("attachments: text files embed into the prompt, images do not", () => {
  assert.strictEqual(withTextAttachments("hi", []), "hi");
  assert.strictEqual(
    withTextAttachments("hi", [
      { kind: "text", name: "a.txt", text: "DATA" },
      { kind: "image", name: "i.png", dataUrl: "x" },
    ]),
    "hi\n\n--- attached file: a.txt ---\nDATA\n\n--- end attached files ---"
  );
});

t("payload: plain string vs vision content parts; assistant prefix unchanged", () => {
  eqJson(payloadMessage({ role: "user", content: "x" }), { role: "user", content: "x" });
  eqJson(
    payloadMessage({ role: "user", content: "look", images: ["data:image/png;base64,AA"] }),
    {
      role: "user",
      content: [
        { type: "text", text: "look" },
        { type: "image_url", image_url: { url: "data:image/png;base64,AA" } },
      ],
    }
  );
  eqJson(
    payloadMessage({ role: "assistant", content: "partial ans" }),
    { role: "assistant", content: "partial ans" }
  );
  const hist = [
    { role: "user", content: "q" },
    { role: "assistant", content: "a", reasoning: "old think" },
  ];
  eqJson(payloadMessages(hist, "sys", ""), [
    { role: "system", content: "sys" },
    { role: "user", content: "q" },
    { role: "assistant", content: "a" },
  ]);
  eqJson(payloadMessages(hist.slice(0, 1), "", "old think"), [
    { role: "user", content: "q" },
    { role: "assistant", content: "", reasoning_content: "old think" },
  ]);
  assert(hist[1].reasoning === "old think" && hist[1].content === "a", "regenerate prefill is request-only");
  assert.strictEqual(dateContextLine(new Date(2026, 11, 15)), "Current date: 2026-12-15 (Tuesday).");
  eqJson(payloadMessages([], "sys", "", "Current date: 2026-12-15 (Tuesday)."), [
    { role: "system", content: "sys" },
    { role: "system", content: "Current date: 2026-12-15 (Tuesday)." },
  ]);
});

// ---------------------------------------------------------------- perf / context / import
t("perfText and contextText formatting", () => {
  assert.strictEqual(
    perfText({ ttft_s: 0.84, decode_tok_s: 31.6, prompt_tok_s: 1234.4, cached: 512 }),
    "0.8s TTFT · 32 tok/s · 1.2k/s prefill · 512 cached"
  );
  assert.strictEqual(perfText(null), "");
  assert.strictEqual(perfText({ completion_tokens: 1234 }), "1.2k tok");
  assert.strictEqual(headlineRate({ decode_tok_s: 42.7 }), "43 tok/s");
  assert.strictEqual(headlineRate(null), "");
  assert.strictEqual(headlineRate({ ttft_s: 1 }), "");
  assert.strictEqual(contextText({ prompt_tokens: 26214 }, 262144), "26.2k prompt tok · 10% of 262,144");
  assert.strictEqual(contextText({ prompt_tokens: 500 }, null), "500 prompt tok");
  assert.strictEqual(fmtTok(999), "999");
  assert.strictEqual(fmtTok(1000), "1k");
});

t("modelDefaults: Qwen4 temp 0.8, Mistral 5 Nano temp/top_p 1.0, others 0.6; effort empty = server default (thinking on)", () => {
  eqJson(modelDefaults("qwen4-35b-a3b"), { system: "", temp: "0.8", topp: "0.95", maxtok: "", effort: "", thinking: "auto" });
  eqJson(modelDefaults("mistral-nano"), { system: "", temp: "1.0", topp: "1.0", maxtok: "", effort: "", thinking: "auto" });
  eqJson(modelDefaults("inkling-2-mini"), { system: "", temp: "0.6", topp: "0.95", maxtok: "", effort: "", thinking: "auto" });
  eqJson(modelDefaults(null), { system: "", temp: "0.6", topp: "0.95", maxtok: "", effort: "", thinking: "auto" });
});

t("modelPreset: per-model sampling for built-in presets; null = unchanged", () => {
  eqJson(modelPreset("builtin:code", "mistral-nano"), { temp: "1.0", topp: "1.0", effort: "low" });
  eqJson(modelPreset("builtin:code", "qwen4-35b-a3b"), { temp: "0.6", topp: "0.95", effort: "low" });
  eqJson(modelPreset("builtin:concise", "mistral-nano"), { temp: "1.0", topp: "1.0", effort: "none" });
  eqJson(modelPreset("builtin:concise", "qwen4-35b-a3b"), { temp: "0.6", topp: "0.95", effort: "none" });
  eqJson(modelPreset("builtin:deep", "mistral-nano"), { temp: "1.0", topp: "1.0", effort: "max" });
  eqJson(modelPreset("builtin:deep", "qwen4-35b-a3b"), { temp: "0.93", topp: "0.95", effort: "xhigh" });
  eqJson(modelPreset("builtin:deep", "inkling-2-mini"), { effort: "high" });
  assert.strictEqual(modelPreset("builtin:deep", "glm-5.3-flash"), null);
  assert.strictEqual(modelPreset("builtin:code", "glm-5.3-flash"), null);
  assert.strictEqual(modelPreset("builtin:code", null), null);
  assert.strictEqual(modelPreset("user:123", "mistral-nano"), null);
  assert.strictEqual(modelPreset("builtin:default", "mistral-nano"), null);
});

t("tex: sized delimiters \\big family (zeta functional equation)", () => {
  const fe = "\\zeta(s) \\;=\\; 2^{s}\\,\\pi^{s-1}\\,\\sin\\!\\Big(\\frac{\\pi s}{2}\\Big)\\,\\Gamma(1-s)\\,\\zeta(1-s)";
  const h = texRender(fe);
  assert(h !== null, "functional equation must not fall back to raw");
  assert(h.includes("mx-del2"), "\\Big maps to mx-del2: " + h);
  assert(h.includes("mx-frac") && h.includes("mx-fn") && h.includes("Γ") && h.includes("ζ"), h);
  const out = md("$$" + fe + "$$");
  assert(out.includes('<div class="mx-display mx">') && !out.includes("mx-raw"), out);
  assert(texRender("\\bigl\\langle x\\bigr\\rangle").includes("mx-del1"), "\\bigl");
  assert(texRender("\\Bigg[\\frac{1}{2}\\Bigg]").includes("mx-del4"), "\\Bigg");
});

t("outlineLabel: whitespace, truncation, attached files, images", () => {
  assert.strictEqual(outlineLabel({ content: "  hello\n  world " }), "hello world");
  assert.strictEqual(outlineLabel({ content: "x".repeat(70) }).length, 57, "56 chars + ellipsis");
  assert.strictEqual(outlineLabel({ content: "--- attached file: notes.txt ---\nDATA" }), "[file: notes.txt]");
  assert.strictEqual(outlineLabel({ content: "question\n\n--- attached file: a.py ---\ncode" }), "question");
  assert.strictEqual(outlineLabel({ content: "", images: ["data:x"] }), "[image]");
  assert.strictEqual(outlineLabel({ content: "look", images: ["data:x", "data:y"] }), "look [2 image]");
});

t("web tool helpers: URL validation, HTML stripping, args parsing, definitions", () => {
  assert(isFetchableUrl("https://example.com/a") && isFetchableUrl("http://example.org:8080/x"), "public http(s) allowed");
  assert(!isFetchableUrl("javascript:alert(1)") && !isFetchableUrl("ftp://x") && !isFetchableUrl("not a url"), "non-http(s) rejected");
  for (const bad of ["http://127.0.0.1:7606/x", "http://localhost/x", "http://localhost./x", "http://foo.localhost./",
                     "http://10.0.0.1/", "http://172.16.0.1/", "http://192.168.1.1/",
                     "http://169.254.169.254/latest/meta-data", "http://[::1]/",
                     "http://[fd00::1]/", "http://[fe80::1]/", "http://100.64.0.1/",
                     "http://[::ffff:127.0.0.1]/", "http://[::ffff:7f00:1]/", "http://[::ffff:a00:1]/"]) {
    assert(!isFetchableUrl(bad) && isNonPublicHost(new URL(bad).hostname), "local/private blocked: " + bad);
  }
  assert(isFetchableUrl("http://[::ffff:808:808]/") && isFetchableUrl("http://[::ffff:8.8.8.8]/"), "public IPv4-mapped IPv6 allowed");
  assert.strictEqual(jinaFallbackUrl("http://127.0.0.1/"), null, "no Jina fallback for a blocked local target");
  assert.strictEqual(stripHtmlText("<style>x{}</style><p>Hello <b>World</b> &amp; friends</p><script>bad()</script>", 100), "Hello World & friends");
  assert(stripHtmlText("<p>" + "a".repeat(50) + "</p>", 10).endsWith("…[truncated]"), "length cap");
  eqJson(parseToolArgs('{"url":"https://example.com"}'), { url: "https://example.com" });
  assert.strictEqual(parseToolArgs("not json"), null);
  assert.strictEqual(toolArgSummary({ function: { arguments: '{"query":"llm serving","sources":["hn","papers"]}' } }), "query=llm serving sources=hn,papers");
  assert.strictEqual(toolArgSummary({ function: { arguments: "not json" } }), "(invalid arguments)");
  assert(toolArgSummary({ function: { arguments: JSON.stringify({ q: "x".repeat(300) }) } }).length <= 140, "arg summary capped");
  eqJson(webToolDefs(true, true).map(d => d.function.name), ["web_search", "web_fetch", "web_image_fetch", "research_request"]);
  eqJson(webToolDefs(true, false).map(d => d.function.name), ["web_search", "web_fetch", "web_image_fetch"]);
  eqJson(webToolDefs(false, true).map(d => d.function.name), ["research_request"]);
  eqJson(webToolDefs(false, false).map(d => d.function.name), []);
  assert.strictEqual(webImageType("image/png"), "image/png");
  assert.strictEqual(webImageType("IMAGE/JPEG; charset=binary"), "image/jpeg");
  assert.strictEqual(webImageType("image/svg+xml"), null, "SVG excluded");
  assert.strictEqual(webImageType("text/html"), null);
  assert.strictEqual(webImageName("https://example.com/a/b/pic%20one.png?x=1"), "pic_one.png");
  assert.strictEqual(webImageName("https://example.com/"), "web-image");
  assert.strictEqual(webSourceHost("https://img.example/a/pic.png"), "img.example");
  assert.strictEqual(webSourceHost("not a url"), "web");
  const ddgMd = [
    "Title: q at DuckDuckGo", "", "Markdown Content:", "",
    "## [[2505.09388] Fallback Paper - arXiv.org](https://duckduckgo.com/l/?uddg=https%3A%2F%2Farxiv.org%2Fabs%2F2505.09388&rut=abc)", "",
    "[![Image 1](https://external-content.duckduckgo.com/ip3/arxiv.org.ico)](https://duckduckgo.com/l/?uddg=https%3A%2F%2Farxiv.org%2Fabs%2F2505.09388&rut=abc)", "",
    "[**Fallback** snippet text here.](https://duckduckgo.com/l/?uddg=https%3A%2F%2Farxiv.org%2Fabs%2F2505.09388&rut=abc)", "",
    "## [Second Result](https://example.org/second)", "",
    "Second snippet."
  ].join("\n");
  const ddgOut = ddgHtmlMarkdownText(ddgMd);
  assert(ddgOut.includes("[2505.09388] Fallback Paper - arXiv.org — https://arxiv.org/abs/2505.09388"), ddgOut);
  assert(ddgOut.includes("Fallback snippet text here."), ddgOut);
  assert(ddgOut.includes("https://example.org/second"), ddgOut);
  assert(!ddgOut.includes("duckduckgo.com/l/"), "redirect URLs decoded: " + ddgOut);
  assert.strictEqual(ddgHtmlMarkdownText("no results here"), "");
  assert.strictEqual(iaAbstractText({ AbstractText: "Long text", AbstractURL: "https://en.wikipedia.org/wiki/X", RelatedTopics: [{ Text: "noise" }] }), "Long text (https://en.wikipedia.org/wiki/X)");
  assert.strictEqual(iaAbstractText({ Answer: "42" }), "42");
  assert.strictEqual(iaAbstractText({ RelatedTopics: [{ Text: "only noise" }] }), "", "related topics alone yield nothing");
  assert.strictEqual(iaAbstractText(null), "");
  const bingMd = [
    "1.   ## [**Bing** Paper](https://www.bing.com/ck/a?!&&p=abc&u=a1aHR0cHM6Ly9leGFtcGxlLm9yZy9wYXBlcg&ntb=1)", "",
    "Bing snippet here."
  ].join("\n");
  const bingOut = bingHtmlMarkdownText(bingMd);
  assert(bingOut.includes("Bing web results (via reader fallback)"), bingOut);
  assert(bingOut.includes("Bing Paper — https://example.org/paper"), bingOut);
  assert(bingOut.includes("Bing snippet here."), bingOut);
  assert(!bingOut.includes("bing.com/ck/"), "bing redirect decoded: " + bingOut);
  const datedMd = [
    "## [Dated Result](https://example.org/dated)", "",
    "2 January 2026 · Dated snippet here."
  ].join("\n");
  const datedParsed = parseSearchResults(datedMd);
  assert.strictEqual(datedParsed.length, 1);
  assert.strictEqual(datedParsed[0].date, "2 January 2026");
  assert(datedParsed[0].snippet.startsWith("Dated snippet here."), datedParsed[0].snippet);
  assert(ddgHtmlMarkdownText(datedMd).includes("https://example.org/dated (example.org · 2 January 2026)"));
  const gdeltOut = gdeltNewsText({ articles: [
    { title: "Gulf talks resume", domain: "reuters.com", seendate: "20270102T120000Z", url: "https://reuters.com/world/x" },
    { title: "No date item", domain: "apnews.com", seendate: "", url: "https://apnews.com/y" }
  ] });
  assert(gdeltOut.includes("Gulf talks resume (reuters.com · 2027-01-02) — https://reuters.com/world/x"), gdeltOut);
  assert(gdeltOut.includes("No date item (apnews.com) — https://apnews.com/y"), gdeltOut);
  assert.strictEqual(gdeltNewsText({}), "No GDELT news articles found.");
  eqJson(webToolDefs(false, true)[0].function.parameters.properties.sources.items.enum, ["hn", "papers", "archive", "wikipedia", "news"]);
  eqJson(normSources(["papers", "hn", "papers", "bogus", "web"]), ["papers", "hn"]);
  eqJson(normSources([]), ["hn", "papers", "archive", "wikipedia", "news"]);
  eqJson(normSources(undefined), ["hn", "papers", "archive", "wikipedia", "news"]);
  eqJson(normSources(["news"]), ["news"]);
  const wsProps = webToolDefs(true, false)[0].function.parameters.properties;
  assert(wsProps.queries && wsProps.freshness && wsProps.fetch_top, "web_search gained queries/freshness/fetch_top params");
  eqJson(wsProps.freshness.enum, ["any", "day", "week", "month"]);
  assert(combineResearch([{ source: "hn", text: "H" }, { source: "papers", text: "P" }]) === "== hn ==\nH\n\n== papers ==\nP", "combined sections labelled");
  assert.strictEqual(jinaFallbackUrl("https://example.com/a"), "https://r.jina.ai/https://example.com/a");
  assert.strictEqual(jinaFallbackUrl("javascript:alert(1)"), null);
});

t("archive helpers: search result formatting", () => {
  const txt = archiveSearchText({ response: { numFound: 2, docs: [{ identifier: "abc", title: "Apollo 11", date: "2019", mediatype: "texts", description: "<p>Landing</p>" }] } });
  assert(txt.includes("2 found") && txt.includes("Apollo 11") && txt.includes("https://archive.org/details/abc") && txt.includes("Landing"), txt);
  assert.strictEqual(archiveSearchText({}), "No archive.org results.");
});

t("hnFormat/openAlexText: structured current rankings + scholarly metadata", () => {
  const hn = hnFormat([{ id: 42, title: "Some Story", url: "https://example.com/s", score: 123, by: "alice", time: 1700000000 }], "top");
  assert(hn.includes("Hacker News top stories") && hn.includes("Some Story (123 pts, by alice, 2023-11-14)") && hn.includes("https://example.com/s"), hn);
  const oa = openAlexText({ meta: { count: 7 }, results: [{ title: "Deep Paper", publication_year: 2024, doi: "https://doi.org/10.1/x", open_access: { oa_url: "https://oa.example/x.pdf" }, authorships: [{ author: { display_name: "Ada Lovelace" } }, { author: { display_name: "Alan Turing" } }] }] });
  assert(oa.includes("7 works found") && oa.includes("Deep Paper (2024)") && oa.includes("Ada Lovelace") && oa.includes("doi.org/10.1/x") && oa.includes("oa.example"), oa);
  assert.strictEqual(openAlexText({ results: [] }), "No OpenAlex works found.");
});

t("importNormalize: OpenAI style, system dropped, only data: images kept", () => {
  const imp = importNormalize([
    { role: "system", content: "s" },
    {
      role: "user",
      content: [
        { type: "text", text: "hi " },
        { type: "image_url", image_url: { url: "data:image/png;base64,AA" } },
        { type: "image_url", image_url: { url: "https://example.com/x.png" } },
      ],
    },
    { role: "assistant", content: "yo", reasoning_content: "think" },
  ]);
  assert.strictEqual(imp.length, 2);
  assert.strictEqual(imp[0].content, "hi ");
  eqJson(imp[0].images, ["data:image/png;base64,AA"]);
  assert.strictEqual(imp[1].reasoning, "think");
});

console.log("\n" + passed + " tests passed");
