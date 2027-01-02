//! Mistral v15 (NemoChonk-Nano-95B) Tekken chat formatter and streaming reasoning + tool-call
//! parser, implementing [`crate::serving_core::ChatFormatter`] and [`ChatResponseParser`].
//!
//! Control token IDs match `D:\models\NemoChonk-Nano-95B-A7B-Preview\tekken.json` (`version: v15`)
//! and `Mistral-v15-Reasoning.jinja`:
//! - `<s>` = 1, `</s>` = 2
//! - `[INST]` = 3, `[/INST]` = 4
//! - `[AVAILABLE_TOOLS]` = 5, `[/AVAILABLE_TOOLS]` = 6
//! - `[TOOL_RESULTS]` = 7, `[/TOOL_RESULTS]` = 8, `[TOOL_CALLS]` = 9
//! - `[IMG]` = 10, `[IMG_BREAK]` = 12, `[IMG_END]` = 13
//! - `[SYSTEM_PROMPT]` = 17, `[/SYSTEM_PROMPT]` = 18, `[TOOL_CONTENT]` = 19
//! - `[ARGS]` = 32, `[CALL_ID]` = 33
//! - `[THINK]` = 34, `[/THINK]` = 35 (`is_control: false`)
//! - `[MODEL_SETTINGS]` = 36, `[/MODEL_SETTINGS]` = 37

use crate::chat_format::{parse_json, parse_json_lenient, py_dumps, OJson};
use crate::image::Prepared as PreparedImage;
use crate::serving_core::{
    ChatEncodeOptions, ChatFormatter, ChatMessage, ChatParseEvent, ChatResponseParser,
    ContentPart, DefaultSampling, EncodedPrompt, ThinkTokenIds, ToolCallInput,
};
use serde_json::Value as JsonValue;
use smalltide_io::tokenizer::{BpeTokenizer, Utf8Stream};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

pub const NC_UNK: u32 = 0;
pub const NC_BOS: u32 = 1;
pub const NC_EOS: u32 = 2;
pub const NC_INST: u32 = 3;
pub const NC_INST_END: u32 = 4;
pub const NC_AVAIL_TOOLS: u32 = 5;
pub const NC_AVAIL_TOOLS_END: u32 = 6;
pub const NC_TOOL_RESULTS: u32 = 7;
pub const NC_TOOL_RESULTS_END: u32 = 8;
pub const NC_TOOL_CALLS: u32 = 9;
pub const NC_IMG: u32 = 10;
pub const NC_PAD: u32 = 11;
pub const NC_IMG_BREAK: u32 = 12;
pub const NC_IMG_END: u32 = 13;
pub const NC_PREFIX: u32 = 14;
pub const NC_MIDDLE: u32 = 15;
pub const NC_SUFFIX: u32 = 16;
pub const NC_SYSTEM_PROMPT: u32 = 17;
pub const NC_SYSTEM_PROMPT_END: u32 = 18;
pub const NC_TOOL_CONTENT: u32 = 19;
pub const NC_AUDIO: u32 = 24;
pub const NC_BEGIN_AUDIO: u32 = 25;
pub const NC_ARGS: u32 = 32;
pub const NC_CALL_ID: u32 = 33;
pub const NC_THINK: u32 = 34;
pub const NC_THINK_END: u32 = 35;
pub const NC_MODEL_SETTINGS: u32 = 36;
pub const NC_MODEL_SETTINGS_END: u32 = 37;

pub const DEFAULT_NEMOCHONK_MODEL_ID: &str = "mistral-nano";

static NC_TOOL_CALL_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_nc_tool_call_id() -> String {
    let n = NC_TOOL_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("call_nc_{n:08x}")
}

pub type NemoChonkContentPart = ContentPart;
pub type NemoChonkToolCall = ToolCallInput;
pub type NemoChonkChatMessage = ChatMessage;
pub type NemoChonkEncodeOptions<'a> = ChatEncodeOptions<'a>;
pub type NemoChonkEncodedPrompt = EncodedPrompt;
pub type NemoChonkParseEvent = ChatParseEvent;

/// Loads `tekken.json` (or `tokenizer.json`) from `model_dir`.
pub fn load_nemochonk_tokenizer(model_dir: &Path) -> smalltide_core::Result<BpeTokenizer> {
    let tekken = model_dir.join("tekken.json");
    if tekken.exists() {
        return BpeTokenizer::from_tekken_json(&tekken);
    }
    BpeTokenizer::from_model_dir(model_dir)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum EffortPref {
    Unspecified,
    Level(&'static str),
    Off,
}

/// Resolves `(enable_thinking, reasoning_effort)` -> `Some("low" | "high" | "max")` or `None` when
/// thinking is explicitly disabled (`enable_thinking=false` or `reasoning_effort="none"/"off"`).
pub fn resolve_nemochonk_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> Option<&'static str> {
    let pref = match reasoning_effort.map(|s| s.trim().to_ascii_lowercase()) {
        None => EffortPref::Unspecified,
        Some(s) if s.is_empty() => EffortPref::Unspecified,
        Some(s) => match s.as_str() {
            "low" => EffortPref::Level("low"),
            "medium" | "high" => EffortPref::Level("high"),
            "max" | "xhigh" | "x-high" | "extra_high" => EffortPref::Level("max"),
            "none" | "off" | "disabled" => EffortPref::Off,
            _ => EffortPref::Unspecified,
        },
    };
    match (enable_thinking, pref) {
        (Some(false), _) => None,
        (Some(true), EffortPref::Level(l)) => Some(l),
        (Some(true), EffortPref::Unspecified | EffortPref::Off) => Some("high"),
        (None, EffortPref::Off) => None,
        (None, EffortPref::Level(l)) => Some(l),
        (None, EffortPref::Unspecified) => Some("high"),
    }
}

fn normalize_tool_spec(t: &JsonValue) -> Option<JsonValue> {
    let obj = t.as_object()?;
    if obj.get("type").and_then(|v| v.as_str()) == Some("function") && obj.contains_key("function") {
        Some(t.clone())
    } else if let Some(f) = obj.get("function") {
        Some(serde_json::json!({"type": "function", "function": f}))
    } else {
        Some(serde_json::json!({"type": "function", "function": t}))
    }
}

fn format_tool_call_arguments(arguments: &JsonValue) -> String {
    match arguments {
        JsonValue::Null => "{}".to_string(),
        JsonValue::String(s) => {
            if s.trim().is_empty() {
                "{}".to_string()
            } else {
                s.clone()
            }
        }
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
    }
}

/// `serde_json::Value` -> insertion-ordered `OJson` (keys come out sorted: `Value` has already lost
/// the client's order).
fn value_to_ojson(v: &JsonValue) -> OJson {
    serde_json::to_string(v)
        .ok()
        .and_then(|s| parse_json(&s).ok())
        .unwrap_or(OJson::Null)
}

fn ojson_get<'a>(o: &'a OJson, key: &str) -> Option<&'a OJson> {
    match o {
        OJson::Obj(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
        _ => None,
    }
}

/// The `function` object of an OpenAI tool (`{"type":"function","function":{..}}` or a bare one).
fn ojson_tool_function(t: &OJson) -> &OJson {
    ojson_get(t, "function").filter(|f| matches!(f, OJson::Obj(_))).unwrap_or(t)
}

/// `[AVAILABLE_TOOLS]` body exactly as mistral-common writes it: `json.dumps([tool.model_dump()
/// for tool in tools], ensure_ascii=False)` with `Tool(type, function=Function(name, description,
/// parameters))` and `strict` excluded. Python's `", "` / `": "` spacing, `description` defaulting
/// to `""`, and `parameters` in the client's own key order (re-read from `raw_body`, since
/// `serde_json::Value` sorts keys).
fn mistral_tools_json(tools: &[JsonValue], raw_body: Option<&[u8]>) -> String {
    let raw_tools: Vec<OJson> = raw_body
        .and_then(|b| std::str::from_utf8(b).ok())
        .and_then(|s| parse_json(s).ok())
        .and_then(|body| match ojson_get(&body, "tools") {
            Some(OJson::Arr(a)) => Some(a.clone()),
            _ => None,
        })
        .unwrap_or_default();
    let raw_fn_by_name = |name: &str| -> Option<&OJson> {
        raw_tools.iter().map(ojson_tool_function).find(|f| {
            matches!(ojson_get(f, "name"), Some(OJson::Str(n)) if n == name)
        })
    };
    let mut out = Vec::with_capacity(tools.len());
    for t in tools {
        let Some(norm) = normalize_tool_spec(t) else { continue };
        let f = &norm["function"];
        let name = f.get("name").and_then(|v| v.as_str()).unwrap_or("");
        let fallback = value_to_ojson(f);
        let func = raw_fn_by_name(name).unwrap_or(&fallback);
        let description = match ojson_get(func, "description") {
            Some(OJson::Str(s)) => OJson::Str(s.clone()),
            _ => OJson::Str(String::new()),
        };
        let parameters = ojson_get(func, "parameters").cloned().unwrap_or(OJson::Obj(Vec::new()));
        out.push(OJson::Obj(vec![
            ("type".into(), OJson::Str("function".into())),
            (
                "function".into(),
                OJson::Obj(vec![
                    ("name".into(), OJson::Str(name.to_string())),
                    ("description".into(), description),
                    ("parameters".into(), parameters),
                ]),
            ),
        ]));
    }
    py_dumps(&OJson::Arr(out), false, false)
}

/// A history call's arguments as mistral-common writes them: `json.dumps(json.loads(arguments),
/// ensure_ascii=False)`, keeping the client's key order. Text that is not JSON stays as sent.
fn mistral_history_arguments(arguments: &JsonValue) -> String {
    match arguments {
        JsonValue::String(s) if !s.trim().is_empty() => match parse_json(s.trim()) {
            Ok(v) => py_dumps(&v, false, false),
            Err(_) => s.clone(),
        },
        JsonValue::Null | JsonValue::String(_) => "{}".to_string(),
        other => py_dumps(&value_to_ojson(other), false, false),
    }
}

/// Reorders consecutive `role == "tool"` runs to match the preceding assistant's `tool_calls[].id`.
fn reorder_tool_results(messages: &[ChatMessage]) -> Vec<ChatMessage> {
    let mut out: Vec<ChatMessage> = Vec::with_capacity(messages.len());
    let mut id_index: HashMap<String, usize> = HashMap::new();
    let mut i = 0usize;
    let n = messages.len();
    while i < n {
        let m = &messages[i];
        if m.role.eq_ignore_ascii_case("assistant") || m.role.eq_ignore_ascii_case("model") {
            id_index.clear();
            for (pos, tc) in m.tool_calls.iter().enumerate() {
                if let Some(ref cid) = tc.id {
                    id_index.entry(cid.clone()).or_insert(pos);
                }
            }
            out.push(m.clone());
            i += 1;
            continue;
        }
        if !m.role.eq_ignore_ascii_case("tool") && !m.role.eq_ignore_ascii_case("function") {
            out.push(m.clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, &ChatMessage)> = Vec::new();
        let mut off = 0usize;
        let mut unresolved = false;
        while i < n
            && (messages[i].role.eq_ignore_ascii_case("tool")
                || messages[i].role.eq_ignore_ascii_case("function"))
        {
            let tm = &messages[i];
            if tm.parts.iter().any(|p| matches!(p, ContentPart::Image)) {
                unresolved = true;
            }
            let matched = tm
                .tool_call_id
                .as_deref()
                .and_then(|cid| id_index.get(cid).copied());
            if matched.is_none() {
                unresolved = true;
            }
            run.push((matched, off, tm));
            off += 1;
            i += 1;
        }
        if !unresolved {
            run.sort_by_key(|(pos, orig, _)| (pos.unwrap_or(usize::MAX), *orig));
        }
        for (_, _, tm) in run {
            out.push(tm.clone());
        }
    }
    out
}

fn push_text_or_images(tok: &BpeTokenizer, ids: &mut Vec<u32>, msg: &ChatMessage) {
    if msg.parts.is_empty() {
        if !msg.content.is_empty() {
            ids.extend_from_slice(&tok.encode_ordinary(&msg.content));
        }
        return;
    }
    for part in &msg.parts {
        match part {
            ContentPart::Text(s) => {
                if !s.is_empty() {
                    ids.extend_from_slice(&tok.encode_ordinary(s));
                }
            }
            ContentPart::Thinking(s) => {
                if !s.is_empty() {
                    ids.push(NC_THINK);
                    ids.extend_from_slice(&tok.encode_ordinary(s));
                    ids.push(NC_THINK_END);
                }
            }
            ContentPart::Image => ids.push(NC_IMG),
        }
    }
}

fn extract_json_schema(response_format: Option<&JsonValue>) -> Option<JsonValue> {
    let rf = response_format?.as_object()?;
    let ty = rf.get("type").and_then(|v| v.as_str())?;
    if ty != "json_schema" {
        return None;
    }
    let js = rf.get("json_schema")?;
    Some(js.get("schema").cloned().unwrap_or_else(|| js.clone()))
}

fn build_model_settings_json(
    effort: Option<&'static str>,
    json_schema: Option<&JsonValue>,
) -> Option<String> {
    match (effort, json_schema) {
        (Some(eff), None) => Some(format!("{{\"reasoning_effort\": \"{eff}\"}}")),
        (Some(eff), Some(schema)) => {
            let s = serde_json::to_string(schema).ok()?;
            Some(format!("{{\"reasoning_effort\": \"{eff}\", \"json_schema\": {s}}}"))
        }
        (None, Some(schema)) => {
            let s = serde_json::to_string(schema).ok()?;
            Some(format!("{{\"json_schema\": {s}}}"))
        }
        (None, None) => None,
    }
}

/// Full Mistral v15 (NemoChonk) chat + tools + reasoning_effort prompt encoder.
pub fn encode_nemochonk_chat_full(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    opts: &ChatEncodeOptions<'_>,
) -> Result<EncodedPrompt, String> {
    let effort = resolve_nemochonk_effort(opts.enable_thinking, opts.reasoning_effort);
    let json_schema = extract_json_schema(opts.response_format);

    let mut ids: Vec<u32> = Vec::with_capacity(512);
    ids.push(NC_BOS);

    // 1. Merge consecutive leading `system` / `developer` messages into `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`.
    let mut body_start = 0usize;
    let mut sys_msgs: Vec<&ChatMessage> = Vec::new();
    while body_start < messages.len() {
        let role = messages[body_start].role.trim().to_ascii_lowercase();
        if role == "system" || role == "developer" {
            sys_msgs.push(&messages[body_start]);
            body_start += 1;
        } else {
            break;
        }
    }
    let tool_choice_hint = if opts.tools.is_empty() {
        None
    } else if let Some(forced) = opts.forced_tool {
        Some(format!("You MUST call the function `{forced}` to answer the user."))
    } else if opts.require_tool {
        Some("You MUST call at least one of the provided functions to answer the user.".to_string())
    } else {
        None
    };

    if !sys_msgs.is_empty() || tool_choice_hint.is_some() {
        ids.push(NC_SYSTEM_PROMPT);
        for (idx, sm) in sys_msgs.iter().enumerate() {
            if idx > 0 {
                ids.extend_from_slice(&tok.encode_ordinary("\n\n"));
            }
            if let Some(ref r) = sm.reasoning_content {
                if !r.is_empty() {
                    ids.push(NC_THINK);
                    ids.extend_from_slice(&tok.encode_ordinary(r));
                    ids.push(NC_THINK_END);
                }
            }
            push_text_or_images(tok, &mut ids, sm);
        }
        if let Some(ref hint) = tool_choice_hint {
            if !sys_msgs.is_empty() {
                ids.extend_from_slice(&tok.encode_ordinary("\n\n"));
            }
            ids.extend_from_slice(&tok.encode_ordinary(hint));
        }
        ids.push(NC_SYSTEM_PROMPT_END);
    }

    // 2. `[AVAILABLE_TOOLS]<json_array>[/AVAILABLE_TOOLS]`, written like mistral-common.
    if opts.tools.iter().any(|t| normalize_tool_spec(t).is_some()) {
        ids.push(NC_AVAIL_TOOLS);
        let js = mistral_tools_json(opts.tools, opts.raw_body);
        ids.extend_from_slice(&tok.encode_ordinary(&js));
        ids.push(NC_AVAIL_TOOLS_END);
    }

    // 3. `[MODEL_SETTINGS]{"reasoning_effort": "<low|high|max>"}[/MODEL_SETTINGS]` (omitted if none).
    if let Some(settings_json) = build_model_settings_json(effort, json_schema.as_ref()) {
        ids.push(NC_MODEL_SETTINGS);
        ids.extend_from_slice(&tok.encode_ordinary(&settings_json));
        ids.push(NC_MODEL_SETTINGS_END);
    }

    // 4. Conversation turns (`user`, `assistant`, `tool`).
    let ordered = reorder_tool_results(&messages[body_start..]);
    let last_user_idx = if opts.preserve_thinking {
        None
    } else {
        ordered
            .iter()
            .rposition(|m| m.role.eq_ignore_ascii_case("user") || m.role.eq_ignore_ascii_case("human"))
    };

    let mut ended_with_assistant = false;
    for (idx, msg) in ordered.iter().enumerate() {
        let role = msg.role.trim().to_ascii_lowercase();
        match role.as_str() {
            "user" | "human" => {
                ended_with_assistant = false;
                ids.push(NC_INST);
                push_text_or_images(tok, &mut ids, msg);
                ids.push(NC_INST_END);
            }
            "system" | "developer" => {
                // Mid-conversation system messages are wrapped in `[INST]` so the stream stays valid.
                ended_with_assistant = false;
                ids.push(NC_INST);
                push_text_or_images(tok, &mut ids, msg);
                ids.push(NC_INST_END);
            }
            "assistant" | "model" => {
                ended_with_assistant = true;
                let keep_think = last_user_idx.map_or(true, |lu| idx >= lu);
                if keep_think {
                    if let Some(ref r) = msg.reasoning_content {
                        if !r.is_empty() {
                            ids.push(NC_THINK);
                            ids.extend_from_slice(&tok.encode_ordinary(r));
                            ids.push(NC_THINK_END);
                        }
                    }
                }
                push_text_or_images(tok, &mut ids, msg);
                // Mistral v13+ (mistral-common `InstructTokenizerV13`, inherited by V15) never tokenizes
                // call IDs: a history call is `[TOOL_CALLS]name[ARGS]json`. Writing `[CALL_ID]id` here
                // teaches the model in-context to emit an ID it was not trained on, and it then garbles
                // the marker into the name (`run_on_machine$rescall_nc_0000003d`).
                for tc in &msg.tool_calls {
                    ids.push(NC_TOOL_CALLS);
                    ids.extend_from_slice(&tok.encode_ordinary(&tc.name));
                    ids.push(NC_ARGS);
                    let args_str = mistral_history_arguments(&tc.arguments);
                    ids.extend_from_slice(&tok.encode_ordinary(&args_str));
                }
                ids.push(NC_EOS);
            }
            "tool" | "function" => {
                ended_with_assistant = false;
                // v13+: `[TOOL_RESULTS]content[/TOOL_RESULTS]`, no call ID; results are matched by order
                // (`reorder_tool_results` lines them up with the preceding calls).
                ids.push(NC_TOOL_RESULTS);
                push_text_or_images(tok, &mut ids, msg);
                ids.push(NC_TOOL_RESULTS_END);
            }
            other => {
                return Err(format!(
                    "Only system, user, assistant and tool roles are supported in Mistral v15 chat, got '{other}'"
                ));
            }
        }
    }

    // 5. When thinking is explicitly disabled (`enable_thinking=false` or `reasoning_effort=none`),
    // append `[THINK][/THINK]` so the model begins directly in answer / tool-call generation.
    let mut prefilled_tool_prefix = None;
    if effort.is_none() && !ended_with_assistant {
        ids.push(NC_THINK);
        ids.push(NC_THINK_END);
        if let Some(forced) = opts.forced_tool {
            ids.push(NC_TOOL_CALLS);
            ids.extend_from_slice(&tok.encode_ordinary(forced));
            ids.push(NC_ARGS);
            prefilled_tool_prefix = Some(forced.to_string());
        }
    }

    Ok(EncodedPrompt {
        token_ids: ids,
        started_in_think: false,
        prefilled_tool_prefix,
    })
}

/// Convenience wrapper for simple text/vision prompts without tools.
pub fn encode_nemochonk_chat(
    tok: &BpeTokenizer,
    messages: &[ChatMessage],
    reasoning_effort: Option<&str>,
) -> Vec<u32> {
    let opts = ChatEncodeOptions {
        reasoning_effort,
        ..Default::default()
    };
    encode_nemochonk_chat_full(tok, messages, &opts)
        .map(|p| p.token_ids)
        .unwrap_or_default()
}

/// Expands each `NC_IMG` placeholder (`10`) into rows of digest-keyed synthetic token IDs
/// separated by `NC_IMG_BREAK` (`12`) and terminated by `NC_IMG_END` (`13`), matching
/// Mistral v15 (`tekken.json`: `image_patch_size=14, spatial_merge_size=2`).
pub fn expand_nemochonk_images(
    raw_ids: Vec<u32>,
    images: Vec<PreparedImage>,
) -> (Vec<u32>, Vec<(usize, PreparedImage)>) {
    if images.is_empty() {
        return (raw_ids, Vec::new());
    }
    let extra: usize = images
        .iter()
        .map(|im| im.rows * (im.cols + 1))
        .sum();
    let mut out = Vec::with_capacity(raw_ids.len() + extra);
    let mut placed = Vec::with_capacity(images.len());
    let mut it = images.into_iter();
    for id in raw_ids {
        if id == NC_IMG {
            if let Some(im) = it.next() {
                let start = out.len();
                let lo = im.digest as u64;
                let hi = (im.digest >> 64) as u64;
                let mut idx = 0u64;
                for r in 0..im.rows {
                    for _c in 0..im.cols {
                        let mut h = lo
                            ^ hi.rotate_left(17)
                            ^ idx.wrapping_mul(0x9E37_79B9_7F4A_7C15);
                        h ^= h >> 30;
                        h = h.wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        out.push(0x8000_0000u32 | ((h as u32) & 0x7FFF_FFFFu32));
                        idx += 1;
                    }
                    out.push(if r + 1 < im.rows { NC_IMG_BREAK } else { NC_IMG_END });
                }
                placed.push((start, im));
                continue;
            }
        }
        out.push(id);
    }
    (out, placed)
}

/// Decodes, resizes and cuts a PNG/JPEG into Pixtral patches (`crate::image::prepare_nemochonk`):
/// a `rows x cols` grid of 28 x 28 cells (`patch_size = 14`, `spatial_merge_size = 2`, `max_image_size = 1540`)
/// ready for `NC_IMG` expansion and the vision tower.
pub fn prepare_nemochonk_image(bytes: &[u8], max_tokens: usize) -> Result<PreparedImage, String> {
    crate::image::prepare_nemochonk(bytes, max_tokens)
}

// -----------------------------------------------------------------------------------------------
// NemoChonk Streaming Response Parser (`[THINK]...[/THINK]` & `[TOOL_CALLS]...[CALL_ID]...[ARGS]`)
// -----------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum NcParseState {
    IdleOrContent,
    Thinking,
    ToolName,
    ToolCallId,
    ToolArgs,
}

fn partial_suffix_len_any(text: &str, needles: &[&str]) -> usize {
    let mut hold = 0usize;
    for &needle in needles {
        let max_len = text.len().min(needle.len().saturating_sub(1));
        for size in (1..=max_len).rev() {
            let start = text.len() - size;
            if text.is_char_boundary(start) && needle.starts_with(&text[start..]) {
                hold = hold.max(size);
                break;
            }
        }
    }
    hold
}

fn find_earliest_marker<'a>(haystack: &str, markers: &[&'a str]) -> Option<(usize, &'a str)> {
    let mut best: Option<(usize, &'a str)> = None;
    for &m in markers {
        if let Some(pos) = haystack.find(m) {
            if best.map_or(true, |(bp, bm)| pos < bp || (pos == bp && m.len() > bm.len())) {
                best = Some((pos, m));
            }
        }
    }
    best
}

fn try_repair_json_args(raw: &str, allow_close_braces: bool) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if serde_json::from_str::<JsonValue>(trimmed).is_ok() {
        return Some(trimmed.to_string());
    }
    if let Ok(v) = parse_json_lenient(trimmed) {
        if matches!(v, OJson::Obj(_)) {
            return Some(py_dumps(&v, true, false));
        }
    }
    if allow_close_braces && (trimmed.starts_with('{') || trimmed.starts_with('[')) {
        // Count unclosed `{` / `[` outside strings and try closing them cleanly.
        let mut stack: Vec<char> = Vec::new();
        let mut in_str = false;
        let mut esc = false;
        for ch in trimmed.chars() {
            if in_str {
                if esc {
                    esc = false;
                } else if ch == '\\' {
                    esc = true;
                } else if ch == '"' {
                    in_str = false;
                }
            } else {
                match ch {
                    '"' => in_str = true,
                    '{' => stack.push('}'),
                    '[' => stack.push(']'),
                    '}' | ']' => {
                        if stack.last().copied() == Some(ch) {
                            stack.pop();
                        }
                    }
                    _ => {}
                }
            }
        }
        if !stack.is_empty() {
            let mut closed = trimmed.to_string();
            if in_str {
                closed.push('"');
            }
            while let Some(c) = stack.pop() {
                closed.push(c);
            }
            if serde_json::from_str::<JsonValue>(&closed).is_ok() {
                return Some(closed);
            }
            if let Ok(v) = parse_json_lenient(&closed) {
                if matches!(v, OJson::Obj(_)) {
                    return Some(py_dumps(&v, true, false));
                }
            }
        }
    }
    None
}

fn try_parse_json_tool_array(raw: &str) -> Option<Vec<(Option<String>, String, String)>> {
    let trimmed = raw.trim();
    if !trimmed.starts_with('[') && !trimmed.starts_with('{') {
        return None;
    }
    let val: JsonValue = serde_json::from_str(trimmed)
        .ok()
        .or_else(|| parse_json_lenient(trimmed).ok().and_then(|o| serde_json::from_str(&py_dumps(&o, true, false)).ok()))?;
    let items: Vec<&JsonValue> = match &val {
        JsonValue::Array(arr) => arr.iter().collect(),
        obj @ JsonValue::Object(_) => vec![obj],
        _ => return None,
    };
    let mut out = Vec::new();
    for item in items {
        let name = item
            .get("name")
            .or_else(|| item.get("function").and_then(|f| f.get("name")))
            .and_then(|v| v.as_str())?
            .to_string();
        if name.is_empty() {
            return None;
        }
        let id = item
            .get("id")
            .and_then(|v| v.as_str())
            .filter(|s| !s.is_empty())
            .map(str::to_string);
        let args_val = item
            .get("arguments")
            .or_else(|| item.get("args"))
            .or_else(|| item.get("function").and_then(|f| f.get("arguments")))
            .unwrap_or(&JsonValue::Null);
        let arguments = format_tool_call_arguments(args_val);
        out.push((id, name, arguments));
    }
    if out.is_empty() { None } else { Some(out) }
}

/// Streaming token-ID + UTF-8 parser for Mistral v15 (`[THINK]...[/THINK]`, regular text, and
/// `[TOOL_CALLS]<name>[CALL_ID]<id>[ARGS]<json>` including multiple calls and lenient JSON repair).
pub struct NemoChonkResponseParser {
    state: NcParseState,
    utf8: Utf8Stream,
    literal_pending: String,
    cur_name: String,
    cur_id: String,
    cur_args: String,
    has_seen_args: bool,
    tool_index: usize,
    pub emitted_tool_calls: usize,
    /// Names from the request's `tools`, used to repair a garbled name (see `repair_tool_name`).
    tool_names: Vec<String>,
}

/// Cuts a garbled tool name back to the declared one it starts with, when the rest cannot be part
/// of a name or carries a call ID: `run_on_machine$rescall_nc_0000003d` and
/// `run_python_ecall_nc_00000019` -> the declared name. Picks the longest such declared name; a
/// name that is declared, or starts with none, is returned unchanged.
fn repair_tool_name(name: &str, tool_names: &[String]) -> String {
    if tool_names.is_empty() || tool_names.iter().any(|t| t == name) {
        return name.to_string();
    }
    let is_name_char = |c: char| c.is_alphanumeric() || c == '_' || c == '-' || c == '.';
    tool_names
        .iter()
        .filter(|t| !t.is_empty() && name.starts_with(t.as_str()))
        .filter(|t| {
            let rest = &name[t.len()..];
            rest.chars().next().map_or(false, |c| !is_name_char(c)) || looks_like_call_id(rest)
        })
        .max_by_key(|t| t.len())
        .map_or_else(|| name.to_string(), |t| t.clone())
}

/// A leftover that carries a call ID: contains `call`, or ends in `_` + 6 or more hex digits
/// (`call_nc_0000003d`, `icast_nc_0000005a`).
fn looks_like_call_id(rest: &str) -> bool {
    if rest.contains("call") {
        return true;
    }
    let hex = rest.chars().rev().take_while(|c| c.is_ascii_hexdigit()).count();
    hex >= 6 && rest[..rest.len() - hex].ends_with('_')
}

impl NemoChonkResponseParser {
    pub fn new(
        started_in_think: bool,
        tools: Vec<JsonValue>,
        prefilled_tool_prefix: Option<String>,
    ) -> Self {
        let tool_names: Vec<String> = tools
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .and_then(|f| f.get("name"))
                    .or_else(|| t.get("name"))
                    .and_then(|v| v.as_str())
                    .map(str::to_string)
            })
            .collect();
        if let Some(name) = prefilled_tool_prefix {
            Self {
                state: NcParseState::ToolArgs,
                utf8: Utf8Stream::default(),
                literal_pending: String::new(),
                cur_name: name,
                cur_id: String::new(),
                cur_args: String::new(),
                has_seen_args: true,
                tool_index: 0,
                emitted_tool_calls: 0,
                tool_names,
            }
        } else {
            Self {
                state: if started_in_think {
                    NcParseState::Thinking
                } else {
                    NcParseState::IdleOrContent
                },
                utf8: Utf8Stream::default(),
                literal_pending: String::new(),
                cur_name: String::new(),
                cur_id: String::new(),
                cur_args: String::new(),
                has_seen_args: false,
                tool_index: 0,
                emitted_tool_calls: 0,
                tool_names,
            }
        }
    }

    fn clear_tool_buffers(&mut self) {
        self.cur_name.clear();
        self.cur_id.clear();
        self.cur_args.clear();
        self.has_seen_args = false;
    }

    /// Splits inline `[CALL_ID]` / `[ARGS]` markers out of `cur_name` / `cur_id` if emitted literally.
    fn unpack_inline_tool_markers(&mut self) {
        if self.state == NcParseState::ToolName || !self.has_seen_args {
            if let Some(cid_pos) = self.cur_name.find("[CALL_ID]") {
                let after = self.cur_name[cid_pos + "[CALL_ID]".len()..].to_string();
                self.cur_name.truncate(cid_pos);
                self.cur_id.push_str(&after);
                if self.state == NcParseState::ToolName {
                    self.state = NcParseState::ToolCallId;
                }
            }
            if let Some(args_pos) = self.cur_name.find("[ARGS]") {
                let after = self.cur_name[args_pos + "[ARGS]".len()..].to_string();
                self.cur_name.truncate(args_pos);
                self.cur_args.push_str(&after);
                self.has_seen_args = true;
                self.state = NcParseState::ToolArgs;
            }
            if let Some(args_pos) = self.cur_id.find("[ARGS]") {
                let after = self.cur_id[args_pos + "[ARGS]".len()..].to_string();
                self.cur_id.truncate(args_pos);
                self.cur_args.push_str(&after);
                self.has_seen_args = true;
                self.state = NcParseState::ToolArgs;
            }
        }
    }

    fn finalize_pending_tool_call(&mut self, truncated_eof: bool, out: &mut Vec<ChatParseEvent>) {
        self.unpack_inline_tool_markers();
        let raw_name = self.cur_name.trim();
        let name = repair_tool_name(raw_name, &self.tool_names);
        if name != raw_name {
            eprintln!("[nemochonk-chat] WARNING: repaired garbled tool name {raw_name:?} -> {name:?}");
        }
        let id_raw = self.cur_id.trim().to_string();
        let args_raw = self.cur_args.trim().to_string();
        let seen_args = self.has_seen_args;

        if !seen_args && name.is_empty() {
            self.clear_tool_buffers();
            return;
        }

        // JSON array/object fallback if model wrote `[TOOL_CALLS][{...}]` without `[ARGS]`.
        if !seen_args {
            if let Some(calls) = try_parse_json_tool_array(&name) {
                for (cid, cname, cargs) in calls {
                    let index = self.tool_index;
                    self.tool_index += 1;
                    self.emitted_tool_calls += 1;
                    out.push(ChatParseEvent::ToolCall {
                        index,
                        id: cid.unwrap_or_else(next_nc_tool_call_id),
                        name: cname,
                        arguments: cargs,
                    });
                }
                self.clear_tool_buffers();
                return;
            }
            if !truncated_eof && !name.is_empty() {
                // Model emitted `[TOOL_CALLS]no_arg_fn` directly to EOS: assume empty JSON object `{}`.
                let index = self.tool_index;
                self.tool_index += 1;
                self.emitted_tool_calls += 1;
                out.push(ChatParseEvent::ToolCall {
                    index,
                    id: if id_raw.is_empty() {
                        next_nc_tool_call_id()
                    } else {
                        id_raw
                    },
                    name,
                    arguments: "{}".to_string(),
                });
            }
            self.clear_tool_buffers();
            return;
        }

        if name.is_empty() {
            self.clear_tool_buffers();
            return;
        }

        if args_raw.is_empty() {
            if !truncated_eof {
                let index = self.tool_index;
                self.tool_index += 1;
                self.emitted_tool_calls += 1;
                out.push(ChatParseEvent::ToolCall {
                    index,
                    id: if id_raw.is_empty() {
                        next_nc_tool_call_id()
                    } else {
                        id_raw
                    },
                    name,
                    arguments: "{}".to_string(),
                });
            }
            self.clear_tool_buffers();
            return;
        }

        if let Some(repaired) = try_repair_json_args(&args_raw, !truncated_eof) {
            let index = self.tool_index;
            self.tool_index += 1;
            self.emitted_tool_calls += 1;
            out.push(ChatParseEvent::ToolCall {
                index,
                id: if id_raw.is_empty() {
                    next_nc_tool_call_id()
                } else {
                    id_raw
                },
                name,
                arguments: repaired,
            });
        } else {
            let head_end = args_raw.floor_char_boundary(args_raw.len().min(120));
            let tail_start = args_raw.ceil_char_boundary(args_raw.len().saturating_sub(120));
            eprintln!(
                "[nemochonk-chat] WARNING: invalid/truncated tool arguments for {name:?} ({} bytes) head={:?} tail={:?}",
                args_raw.len(),
                &args_raw[..head_end],
                &args_raw[tail_start..],
            );
        }
        self.clear_tool_buffers();
    }

    fn flush_current_stream(&mut self, tail: String, out: &mut Vec<ChatParseEvent>) {
        match self.state {
            NcParseState::IdleOrContent => {
                let mut s = std::mem::take(&mut self.literal_pending);
                s.push_str(&tail);
                if !s.is_empty() {
                    out.push(ChatParseEvent::Content(s));
                }
            }
            NcParseState::Thinking => {
                let mut s = std::mem::take(&mut self.literal_pending);
                s.push_str(&tail);
                if !s.is_empty() {
                    out.push(ChatParseEvent::Reasoning(s));
                }
            }
            NcParseState::ToolName => self.cur_name.push_str(&tail),
            NcParseState::ToolCallId => self.cur_id.push_str(&tail),
            NcParseState::ToolArgs => self.cur_args.push_str(&tail),
        }
    }

    /// Feeds one generated token ID and its raw bytes, returning 0+ parsed OpenAI delta events.
    pub fn feed(&mut self, tid: u32, token_bytes: &[u8]) -> Vec<ChatParseEvent> {
        let mut out = Vec::new();
        match tid {
            NC_THINK => {
                let tail = self.utf8.finish();
                self.flush_current_stream(tail, &mut out);
                if matches!(
                    self.state,
                    NcParseState::ToolName | NcParseState::ToolCallId | NcParseState::ToolArgs
                ) {
                    self.finalize_pending_tool_call(false, &mut out);
                }
                self.state = NcParseState::Thinking;
                return out;
            }
            NC_THINK_END => {
                let tail = self.utf8.finish();
                if self.state == NcParseState::Thinking {
                    self.flush_current_stream(tail, &mut out);
                    self.state = NcParseState::IdleOrContent;
                } else {
                    self.flush_current_stream(tail, &mut out);
                }
                return out;
            }
            NC_TOOL_CALLS => {
                let tail = self.utf8.finish();
                self.flush_current_stream(tail, &mut out);
                if matches!(
                    self.state,
                    NcParseState::ToolName | NcParseState::ToolCallId | NcParseState::ToolArgs
                ) {
                    self.finalize_pending_tool_call(false, &mut out);
                }
                self.clear_tool_buffers();
                self.state = NcParseState::ToolName;
                return out;
            }
            NC_CALL_ID => {
                let tail = self.utf8.finish();
                self.flush_current_stream(tail, &mut out);
                if self.state == NcParseState::ToolName {
                    self.state = NcParseState::ToolCallId;
                }
                return out;
            }
            NC_ARGS => {
                let tail = self.utf8.finish();
                self.flush_current_stream(tail, &mut out);
                self.has_seen_args = true;
                self.state = NcParseState::ToolArgs;
                return out;
            }
            NC_EOS => {
                let tail = self.utf8.finish();
                self.flush_current_stream(tail, &mut out);
                if matches!(
                    self.state,
                    NcParseState::ToolName | NcParseState::ToolCallId | NcParseState::ToolArgs
                ) {
                    self.finalize_pending_tool_call(false, &mut out);
                }
                self.state = NcParseState::IdleOrContent;
                return out;
            }
            tid if tid <= NC_MODEL_SETTINGS_END || token_bytes.starts_with(b"<SPECIAL_") => {
                return out;
            }
            _ => {}
        }

        let piece = self.utf8.push(token_bytes);
        if piece.is_empty() {
            return out;
        }
        self.process_text(piece, &mut out);
        out
    }

    fn process_text(&mut self, piece: String, out: &mut Vec<ChatParseEvent>) {
        match self.state {
            NcParseState::IdleOrContent => {
                self.literal_pending.push_str(&piece);
                const MARKERS: [&str; 3] = ["[THINK]", "[/THINK]", "[TOOL_CALLS]"];
                if let Some((pos, marker)) = find_earliest_marker(&self.literal_pending, &MARKERS) {
                    let before = self.literal_pending[..pos].to_string();
                    let after = self.literal_pending[pos + marker.len()..].to_string();
                    self.literal_pending.clear();
                    if !before.is_empty() {
                        out.push(ChatParseEvent::Content(before));
                    }
                    match marker {
                        "[THINK]" => self.state = NcParseState::Thinking,
                        "[/THINK]" => {}
                        "[TOOL_CALLS]" => {
                            self.clear_tool_buffers();
                            self.state = NcParseState::ToolName;
                        }
                        _ => {}
                    }
                    if !after.is_empty() {
                        self.process_text(after, out);
                    }
                } else {
                    let hold = partial_suffix_len_any(&self.literal_pending, &MARKERS);
                    let emit_len = self.literal_pending.len() - hold;
                    if emit_len > 0 {
                        let emit = self.literal_pending[..emit_len].to_string();
                        self.literal_pending.drain(..emit_len);
                        out.push(ChatParseEvent::Content(emit));
                    }
                }
            }
            NcParseState::Thinking => {
                self.literal_pending.push_str(&piece);
                const MARKERS: [&str; 2] = ["[/THINK]", "[TOOL_CALLS]"];
                if let Some((pos, marker)) = find_earliest_marker(&self.literal_pending, &MARKERS) {
                    let before = self.literal_pending[..pos].to_string();
                    let after = self.literal_pending[pos + marker.len()..].to_string();
                    self.literal_pending.clear();
                    if !before.is_empty() {
                        out.push(ChatParseEvent::Reasoning(before));
                    }
                    match marker {
                        "[/THINK]" => self.state = NcParseState::IdleOrContent,
                        "[TOOL_CALLS]" => {
                            self.clear_tool_buffers();
                            self.state = NcParseState::ToolName;
                        }
                        _ => {}
                    }
                    if !after.is_empty() {
                        self.process_text(after, out);
                    }
                } else {
                    let hold = partial_suffix_len_any(&self.literal_pending, &MARKERS);
                    let emit_len = self.literal_pending.len() - hold;
                    if emit_len > 0 {
                        let emit = self.literal_pending[..emit_len].to_string();
                        self.literal_pending.drain(..emit_len);
                        out.push(ChatParseEvent::Reasoning(emit));
                    }
                }
            }
            NcParseState::ToolName => {
                self.cur_name.push_str(&piece);
                self.unpack_inline_tool_markers();
            }
            NcParseState::ToolCallId => {
                self.cur_id.push_str(&piece);
                self.unpack_inline_tool_markers();
            }
            NcParseState::ToolArgs => {
                self.cur_args.push_str(&piece);
            }
        }
    }

    pub fn finish(&mut self) -> Vec<ChatParseEvent> {
        let mut out = Vec::new();
        let tail = self.utf8.finish();
        self.flush_current_stream(tail, &mut out);
        if matches!(
            self.state,
            NcParseState::ToolName | NcParseState::ToolCallId | NcParseState::ToolArgs
        ) {
            self.finalize_pending_tool_call(true, &mut out);
        }
        self.state = NcParseState::IdleOrContent;
        out
    }
}

impl ChatResponseParser for NemoChonkResponseParser {
    fn feed(&mut self, tid: u32, token_bytes: &[u8]) -> Vec<ChatParseEvent> {
        NemoChonkResponseParser::feed(self, tid, token_bytes)
    }

    fn finish(&mut self) -> Vec<ChatParseEvent> {
        NemoChonkResponseParser::finish(self)
    }

    fn emitted_tool_calls(&self) -> usize {
        self.emitted_tool_calls
    }
}

// -----------------------------------------------------------------------------------------------
// `ChatFormatter` Implementation for NemoChonk
// -----------------------------------------------------------------------------------------------

pub struct NemoChonkFormatter {
    pub model_id: String,
}

impl Default for NemoChonkFormatter {
    fn default() -> Self {
        Self {
            model_id: DEFAULT_NEMOCHONK_MODEL_ID.to_string(),
        }
    }
}

impl ChatFormatter for NemoChonkFormatter {
    type Image = PreparedImage;

    fn bos_token_id(&self) -> Option<u32> {
        Some(NC_BOS)
    }

    fn model_id(&self) -> &str {
        &self.model_id
    }

    fn engine_tag(&self) -> &str {
        "nemochonk"
    }

    fn id_prefix(&self) -> &str {
        "nc"
    }

    fn think_tokens(&self) -> ThinkTokenIds {
        ThinkTokenIds {
            start: NC_THINK,
            end: NC_THINK_END,
            early_close: Some(NC_TOOL_CALLS),
            // Unlike Qwen4, Mistral v15 uses `</s>` (NC_EOS = 2) as its normal stop token.
            warn_eos: None,
        }
    }

    fn default_sampling(&self) -> DefaultSampling {
        DefaultSampling {
            max_tokens: 131_072,
            temperature: 1.0,
            thinking_temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.005,
            repetition_penalty: 1.0,
        }
    }

    fn detect_prompt_in_think(&self, prompt_ids: &[u32]) -> bool {
        let mut in_think = false;
        for &id in prompt_ids {
            if id == NC_THINK {
                in_think = true;
            } else if id == NC_THINK_END || id == NC_TOOL_CALLS || id == NC_EOS {
                in_think = false;
            }
        }
        in_think
    }

    fn prepare_image(&self, bytes: &[u8], max_tokens: usize) -> Result<PreparedImage, String> {
        prepare_nemochonk_image(bytes, max_tokens)
    }

    fn encode_chat(
        &self,
        tok: &BpeTokenizer,
        messages: &[ChatMessage],
        opts: &ChatEncodeOptions<'_>,
    ) -> Result<EncodedPrompt, String> {
        encode_nemochonk_chat_full(tok, messages, opts)
    }

    fn expand_images(
        &self,
        raw_ids: Vec<u32>,
        images: Vec<PreparedImage>,
    ) -> Result<(Vec<u32>, Vec<(usize, PreparedImage)>), String> {
        Ok(expand_nemochonk_images(raw_ids, images))
    }

    fn checkpoint_cuts(&self, prompt_ids: &[u32]) -> Vec<usize> {
        let mut cuts = Vec::new();
        // 1. After `[SYSTEM_PROMPT]...[/SYSTEM_PROMPT]`, `[AVAILABLE_TOOLS]...[/AVAILABLE_TOOLS]`,
        //    and `[MODEL_SETTINGS]...[/MODEL_SETTINGS]` preamble blocks.
        for &sep in &[NC_SYSTEM_PROMPT_END, NC_AVAIL_TOOLS_END, NC_MODEL_SETTINGS_END] {
            if let Some(pos) = prompt_ids.iter().position(|&id| id == sep) {
                let cut = pos + 1;
                if cut >= 64 && cut < prompt_ids.len() {
                    cuts.push(cut);
                }
            }
        }
        // 2. After the final `[/INST]` or `[/TOOL_RESULTS]` so multi-turn follow-ups reuse 100% of prompt!
        if let Some(pos) = prompt_ids
            .iter()
            .rposition(|&id| id == NC_INST_END || id == NC_TOOL_RESULTS_END)
        {
            let cut = pos + 1;
            if cut >= 64 && cut < prompt_ids.len() {
                cuts.push(cut);
            }
        }
        cuts.sort_unstable();
        cuts.dedup();
        cuts
    }

    fn new_response_parser(
        &self,
        started_in_think: bool,
        tools: Vec<JsonValue>,
        prefilled_tool_prefix: Option<String>,
    ) -> Box<dyn ChatResponseParser> {
        Box::new(NemoChonkResponseParser::new(
            started_in_think,
            tools,
            prefilled_tool_prefix,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::Path;

    fn sample_tools() -> Vec<JsonValue> {
        vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get current weather.",
                "parameters": {
                    "type": "object",
                    "properties": { "city": {"type": "string"} },
                    "required": ["city"]
                }
            }
        })]
    }

    #[test]
    fn resolves_reasoning_effort_variants() {
        assert_eq!(resolve_nemochonk_effort(None, None), Some("high"));
        assert_eq!(resolve_nemochonk_effort(None, Some("low")), Some("low"));
        assert_eq!(resolve_nemochonk_effort(None, Some("medium")), Some("high"));
        assert_eq!(resolve_nemochonk_effort(None, Some("high")), Some("high"));
        assert_eq!(resolve_nemochonk_effort(None, Some("xhigh")), Some("max"));
        assert_eq!(resolve_nemochonk_effort(None, Some("max")), Some("max"));
        assert_eq!(resolve_nemochonk_effort(None, Some("none")), None);
        assert_eq!(resolve_nemochonk_effort(None, Some("off")), None);
        assert_eq!(resolve_nemochonk_effort(Some(false), Some("max")), None);
        assert_eq!(resolve_nemochonk_effort(Some(true), Some("none")), Some("high"));
    }

    #[test]
    fn encodes_mistral_v15_chat_and_tools_with_real_tekken_when_present() {
        let dir = Path::new(r"D:\models\NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("tekken.json").exists() {
            return;
        }
        let tok = load_nemochonk_tokenizer(dir).unwrap();
        let tools = sample_tools();

        let mut asst = ChatMessage::simple("assistant", "");
        asst.reasoning_content = Some("Checking both cities.".into());
        asst.tool_calls = vec![
            ToolCallInput {
                id: Some("call_1".into()),
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Paris"}),
            },
            ToolCallInput {
                id: Some("call_2".into()),
                name: "get_weather".into(),
                arguments: serde_json::json!({"city": "Tokyo"}),
            },
        ];
        let mut t2 = ChatMessage::simple("tool", "Sunny 20C");
        t2.tool_call_id = Some("call_2".into());
        let mut t1 = ChatMessage::simple("tool", "Cloudy 15C");
        t1.tool_call_id = Some("call_1".into());

        let msgs = vec![
            ChatMessage::simple("system", "Be concise."),
            ChatMessage::simple("user", "Weather in Paris and Tokyo?"),
            asst,
            t2,
            t1,
        ];
        let opts = ChatEncodeOptions {
            reasoning_effort: Some("max"),
            preserve_thinking: true,
            tools: &tools,
            // Key order as a client sends it; `serde_json::Value` would sort these.
            raw_body: Some(br#"{"tools":[{"type":"function","function":{"name":"get_weather","description":"Get current weather.","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}}]}"#),
            ..Default::default()
        };
        let enc = encode_nemochonk_chat_full(&tok, &msgs, &opts).unwrap();
        let rendered = tok.decode(&enc.token_ids);
        let expected_prefix = concat!(
            "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]",
            // Python's `json.dumps(tools, ensure_ascii=False)`, as mistral-common writes it.
            "[AVAILABLE_TOOLS][{\"type\": \"function\", \"function\": {\"name\": \"get_weather\", \"description\": \"Get current weather.\", \"parameters\": {\"type\": \"object\", \"properties\": {\"city\": {\"type\": \"string\"}}, \"required\": [\"city\"]}}}][/AVAILABLE_TOOLS]",
            "[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS]",
            "[INST]Weather in Paris and Tokyo?[/INST]",
            "[THINK]Checking both cities.[/THINK]",
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Paris\"}",
            "[TOOL_CALLS]get_weather[ARGS]{\"city\": \"Tokyo\"}</s>",
            "[TOOL_RESULTS]Cloudy 15C[/TOOL_RESULTS]",
            "[TOOL_RESULTS]Sunny 20C[/TOOL_RESULTS]",
        );
        assert_eq!(rendered, expected_prefix);
        assert_eq!(enc.token_ids[0], NC_BOS);
        assert_eq!(enc.token_ids[1], NC_SYSTEM_PROMPT);
        assert!(enc.token_ids.contains(&NC_AVAIL_TOOLS));
        assert!(enc.token_ids.contains(&NC_MODEL_SETTINGS));
        // Mistral v13+ never tokenizes call IDs in history (mistral-common `InstructTokenizerV13`).
        assert!(!enc.token_ids.contains(&NC_CALL_ID));
        assert!(!enc.token_ids.contains(&NC_TOOL_CONTENT));
        assert!(!enc.started_in_think);

        // Disabled thinking (`reasoning_effort: "none"`) omits `[MODEL_SETTINGS]` & appends `[THINK][/THINK]`.
        let no_think_opts = ChatEncodeOptions {
            reasoning_effort: Some("none"),
            ..Default::default()
        };
        let nt_msgs = vec![ChatMessage::simple("user", "Hi")];
        let nt = encode_nemochonk_chat_full(&tok, &nt_msgs, &no_think_opts).unwrap();
        assert_eq!(
            tok.decode(&nt.token_ids),
            "<s>[INST]Hi[/INST][THINK][/THINK]"
        );
        let n = nt.token_ids.len();
        assert_eq!(&nt.token_ids[n - 2..], &[NC_THINK, NC_THINK_END]);
    }

    #[test]
    fn expands_nemochonk_images_with_break_and_end_tokens() {
        let im = PreparedImage {
            rows: 2,
            cols: 3,
            patches: Vec::new(),
            digest: 0x0123_4567_89AB_CDEF_FEDC_BA98_7654_3210,
        };
        let raw = vec![NC_BOS, NC_INST, NC_IMG, 1050, NC_INST_END];
        let (expanded, placed) = expand_nemochonk_images(raw, vec![im]);
        assert_eq!(placed.len(), 1);
        assert_eq!(placed[0].0, 2);
        // 2 rows * (3 patches + 1 break/end) = 8 vision tokens + 4 non-image tokens = 12.
        assert_eq!(expanded.len(), 12);
        assert_eq!(expanded[0], NC_BOS);
        assert_eq!(expanded[1], NC_INST);
        assert_eq!(expanded[5], NC_IMG_BREAK);
        assert_eq!(expanded[9], NC_IMG_END);
        assert_eq!(expanded[10], 1050);
        assert_eq!(expanded[11], NC_INST_END);
        assert!(expanded[2..5].iter().all(|&id| id & 0x8000_0000 != 0));
    }

    #[test]
    fn streaming_parser_handles_self_initiated_think_utf8_and_multi_tools() {
        let mut p = NemoChonkResponseParser::new(false, sample_tools(), None);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<(usize, String, String, String)> = Vec::new();

        let stream: Vec<(u32, &[u8])> = vec![
            (NC_THINK, b"[THINK]"),
            (1001, b"Think "),
            (1002, &[0xF0, 0x9F]),
            (1003, &[0xA6]),
            (1004, &[0x80]), // 🦀
            (NC_THINK_END, b"[/THINK]"),
            (1005, b"Calling tools now. "),
            (1006, &[0xF0, 0x9F, 0x8C]),
            (1007, &[0x8A]), // 🌊
            (NC_TOOL_CALLS, b"[TOOL_CALLS]"),
            (1008, b"get_weather"),
            (NC_CALL_ID, b"[CALL_ID]"),
            (1009, b"call_a1"),
            (NC_ARGS, b"[ARGS]"),
            (1010, br#"{"city": "Seoul",}"#), // malformed trailing comma -> lenient repair!
            (NC_TOOL_CALLS, b"[TOOL_CALLS]"),
            (1011, b"get_weather"),
            (NC_ARGS, b"[ARGS]"),
            (1012, br#"{"city": "Tok\"}"#), // malformed escaped trailing quote -> lenient repair!
            (NC_EOS, b"</s>"),
        ];

        for (tid, bytes) in stream {
            for ev in p.feed(tid, bytes) {
                match ev {
                    ChatParseEvent::Reasoning(s) => reasoning.push_str(&s),
                    ChatParseEvent::Content(s) => content.push_str(&s),
                    ChatParseEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    } => calls.push((index, id, name, arguments)),
                }
            }
        }
        for ev in p.finish() {
            match ev {
                ChatParseEvent::Reasoning(s) => reasoning.push_str(&s),
                ChatParseEvent::Content(s) => content.push_str(&s),
                ChatParseEvent::ToolCall {
                    index,
                    id,
                    name,
                    arguments,
                } => calls.push((index, id, name, arguments)),
            }
        }

        assert_eq!(reasoning, "Think 🦀");
        assert_eq!(content, "Calling tools now. 🌊");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, 0);
        assert_eq!(calls[0].1, "call_a1");
        assert_eq!(calls[0].2, "get_weather");
        let a0: JsonValue = serde_json::from_str(&calls[0].3).unwrap();
        assert_eq!(a0["city"], "Seoul");
        assert_eq!(calls[1].0, 1);
        assert!(calls[1].1.starts_with("call_nc_"));
        assert_eq!(calls[1].2, "get_weather");
        let a1: JsonValue = serde_json::from_str(&calls[1].3).unwrap();
        assert_eq!(a1["city"], "Tok");
    }

    #[test]
    fn streaming_parser_handles_direct_answer_without_think_and_literal_tags() {
        let mut p = NemoChonkResponseParser::new(false, Vec::new(), None);
        let mut reasoning = String::new();
        let mut content = String::new();
        // Low-effort model goes straight into answer `[1]` brackets without emitting `[THINK]`,
        // OR later emits split literal `[THINK]...[/THINK]`.
        for chunk in ["See [", "1] ", "[", "THI", "NK]", "plan", "[/TH", "INK]ok"] {
            for ev in p.feed(2000, chunk.as_bytes()) {
                match ev {
                    ChatParseEvent::Reasoning(s) => reasoning.push_str(&s),
                    ChatParseEvent::Content(s) => content.push_str(&s),
                    ChatParseEvent::ToolCall { .. } => panic!("unexpected tool call"),
                }
            }
        }
        for ev in p.finish() {
            match ev {
                ChatParseEvent::Reasoning(s) => reasoning.push_str(&s),
                ChatParseEvent::Content(s) => content.push_str(&s),
                ChatParseEvent::ToolCall { .. } => panic!("unexpected tool call"),
            }
        }
        assert_eq!(content, "See [1] ok");
        assert_eq!(reasoning, "plan");
    }

    #[test]
    fn streaming_parser_handles_empty_tail_inline_call_id_and_stray_controls() {
        let mut p = NemoChonkResponseParser::new(false, sample_tools(), None);
        let mut content = String::new();
        let mut calls = Vec::new();
        let stream: Vec<(u32, &[u8])> = vec![
            (NC_BOS, b"<s>"),
            (NC_PAD, b"[PAD]"),
            (2000, b"hi"),
            (NC_TOOL_CALLS, b"[TOOL_CALLS]"),
            (2001, b"fn[CALL_ID]"),
            (2002, b"call_9"),
            (2003, b"[ARGS]"),
            (2004, b"{}"),
            (NC_EOS, b"</s>"),
        ];
        for (tid, bytes) in stream {
            for ev in p.feed(tid, bytes) {
                match ev {
                    ChatParseEvent::Content(s) => content.push_str(&s),
                    ChatParseEvent::ToolCall { id, name, arguments, .. } => {
                        calls.push((id, name, arguments))
                    }
                    ChatParseEvent::Reasoning(_) => {}
                }
            }
        }
        assert_eq!(content, "hi");
        assert_eq!(calls, vec![("call_9".to_string(), "fn".to_string(), "{}".to_string())]);
    }

    #[test]
    fn mistral_tools_and_arguments_match_python_json_dumps() {
        // No raw body: keys come from `serde_json::Value` (sorted), but the layout, the spacing,
        // the dropped `strict` and the `""` description default still match mistral-common.
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {"name": "ping", "strict": true, "parameters": {"type": "object", "properties": {}}}
        })];
        assert_eq!(
            mistral_tools_json(&tools, None),
            r#"[{"type": "function", "function": {"name": "ping", "description": "", "parameters": {"properties": {}, "type": "object"}}}]"#
        );
        // Raw body: the client's key order and non-ASCII text survive (`ensure_ascii=False`).
        let raw = r#"{"model":"x","tools":[{"type":"function","function":{"name":"ping","description":"東京 ✓","parameters":{"type":"object","required":["b","a"],"properties":{"b":{"type":"number"},"a":{"type":"string"}}}}}]}"#;
        assert_eq!(
            mistral_tools_json(&tools, Some(raw.as_bytes())),
            r#"[{"type": "function", "function": {"name": "ping", "description": "東京 ✓", "parameters": {"type": "object", "required": ["b", "a"], "properties": {"b": {"type": "number"}, "a": {"type": "string"}}}}}]"#
        );
        // History arguments: `json.dumps(json.loads(args))`, client order kept, non-JSON untouched.
        let args = JsonValue::String(r#"{"z":1,"a":[1.5,true,null],"t":"é"}"#.into());
        assert_eq!(mistral_history_arguments(&args), r#"{"z": 1, "a": [1.5, true, null], "t": "é"}"#);
        assert_eq!(mistral_history_arguments(&JsonValue::String("not json".into())), "not json");
        assert_eq!(mistral_history_arguments(&JsonValue::Null), "{}");
    }

    #[test]
    fn repairs_garbled_tool_names_against_declared_tools() {
        let names: Vec<String> = ["run_on_machine", "run", "use_tool"].iter().map(|s| s.to_string()).collect();
        assert_eq!(repair_tool_name("run_on_machine$rescall_nc_0000003d", &names), "run_on_machine");
        assert_eq!(repair_tool_name("run_on_machine irrescall_nc_00000040", &names), "run_on_machine");
        assert_eq!(repair_tool_name("run_on_machine:selfcall_nc_00000045", &names), "run_on_machine");
        assert_eq!(repair_tool_name("run_on_machineicast_nc_0000005a", &names), "run_on_machine");
        assert_eq!(repair_tool_name("run_on_machine\u{1d2}ngcall_nc_00000056", &names), "run_on_machine");
        assert_eq!(repair_tool_name("run_ecall_nc_00000019", &names), "run");
        assert_eq!(repair_tool_name("run_on_machine", &names), "run_on_machine");
        assert!(!looks_like_call_id("_other"));
        assert!(!looks_like_call_id("_v2"));
        // A longer real-looking name is not cut: `run_other` stays (unknown, but not garbled).
        assert_eq!(repair_tool_name("run_other", &names), "run_other");
        assert_eq!(repair_tool_name("fn", &names), "fn");
        assert_eq!(repair_tool_name("anything", &[]), "anything");
    }

    #[test]
    fn structured_thinking_parts_encode_as_think_blocks() {
        let dir = Path::new(r"D:\models\NemoChonk-Nano-95B-A7B-Preview");
        if !dir.join("tekken.json").exists() {
            return;
        }
        let tok = load_nemochonk_tokenizer(dir).unwrap();
        let mut sys = ChatMessage::simple("system", "");
        sys.parts = vec![
            ContentPart::Thinking("rules".into()),
            ContentPart::Text("be brief".into()),
        ];
        let msgs = vec![sys, ChatMessage::simple("user", "ok")];
        let enc = encode_nemochonk_chat_full(&tok, &msgs, &ChatEncodeOptions::default()).unwrap();
        assert_eq!(
            tok.decode(&enc.token_ids),
            "<s>[SYSTEM_PROMPT][THINK]rules[/THINK]be brief[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS][INST]ok[/INST]"
        );
    }
}
