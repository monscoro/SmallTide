//! Qwen4 ChatML template formatter (`<|im_start|>` / `<|im_end|>` / `<think>` / `<tool_call>`)
//! and streaming reasoning + XML tool-call parser matching official `encoding_qwen4.py` and
//! `qwen4_detector.py`.

use serde_json::{Map as JsonMap, Value as JsonValue};
use smalltide_io::tokenizer::{BpeTokenizer, Utf8Stream};
use std::collections::HashMap;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};

#[allow(dead_code)]
pub const QWEN4_ENDOFTEXT: u32 = 248044;
pub const QWEN4_IM_START: u32 = 248045;
pub const QWEN4_IM_END: u32 = 248046;
pub const QWEN4_VISION_START: u32 = 248053;
pub const QWEN4_VISION_END: u32 = 248054;
pub const QWEN4_IMAGE_PAD: u32 = 248056;
pub const QWEN4_VIDEO_PAD: u32 = 248057;
pub const QWEN4_TOOL_CALL_START: u32 = 248058;
pub const QWEN4_TOOL_CALL_END: u32 = 248059;
pub const QWEN4_THINK_START: u32 = 248068;
pub const QWEN4_THINK_END: u32 = 248069;

static TOOL_CALL_COUNTER: AtomicU64 = AtomicU64::new(1);

fn next_tool_call_id() -> String {
    let n = TOOL_CALL_COUNTER.fetch_add(1, Ordering::Relaxed);
    format!("call_q4_{n:08x}")
}

#[derive(Debug, Clone)]
pub enum Qwen4ContentPart {
    Text(String),
    Image,
    VideoFrame { timestamp_sec: f32 },
}

#[derive(Debug, Clone)]
pub struct Qwen4ToolCall {
    pub id: Option<String>,
    pub name: String,
    /// Raw JSON value (Object, String containing JSON, or Array of Objects) from OpenAI history.
    pub arguments: JsonValue,
}

#[derive(Debug, Clone)]
pub struct Qwen4ChatMessage {
    pub role: String,
    pub content: String,
    /// When non-empty, encodes interleaved text & `<|vision_start|><|image_pad|><|vision_end|>` parts.
    pub parts: Vec<Qwen4ContentPart>,
    /// Optional prior thinking trace (`reasoning_content` or `reasoning`).
    pub reasoning_content: Option<String>,
    /// Historical assistant tool calls (`role == "assistant"`).
    pub tool_calls: Vec<Qwen4ToolCall>,
    /// Associated call ID (`role == "tool"`), used to reorder consecutive tool results.
    pub tool_call_id: Option<String>,
}

impl Qwen4ChatMessage {
    pub fn simple(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            parts: Vec::new(),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
        }
    }
}

/// Options for encoding a Qwen4 chat conversation.
#[derive(Debug, Clone)]
pub struct Qwen4EncodeOptions<'a> {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub preserve_thinking: bool,
    pub tools: &'a [JsonValue],
    /// Forced function name from `tool_choice: {"type": "function", "function": {"name": ...}}`.
    pub forced_tool: Option<&'a str>,
    /// True when `tool_choice == "required"`.
    pub require_tool: bool,
}

impl Default for Qwen4EncodeOptions<'_> {
    fn default() -> Self {
        Self {
            enable_thinking: None,
            reasoning_effort: None,
            preserve_thinking: true,
            tools: &[],
            forced_tool: None,
            require_tool: false,
        }
    }
}

/// Output of encoding a Qwen4 chat request.
#[derive(Debug, Clone)]
pub struct Qwen4EncodedPrompt {
    pub token_ids: Vec<u32>,
    /// Effective thinking state (`true` if `<think>` was left open for reasoning).
    pub started_in_think: bool,
    /// When a forced tool call prefilled `<tool_call>\n<function=NAME>\n`, holds the inner prefix
    /// so `Qwen4ResponseParser` starts directly inside that tool call.
    pub prefilled_tool_prefix: Option<String>,
}

/// Loads `tokenizer.json` from `<model_dir>` or `<model_dir>/tokenizer-compat/tokenizer.json`.
pub fn load_qwen4_tokenizer(model_dir: &Path) -> smalltide_core::Result<BpeTokenizer> {
    let direct = model_dir.join("tokenizer.json");
    if direct.exists() {
        return BpeTokenizer::from_file(&direct);
    }
    let compat = model_dir.join("tokenizer-compat").join("tokenizer.json");
    if compat.exists() {
        return BpeTokenizer::from_file(&compat);
    }
    Err(smalltide_core::SmallTideError::InvalidModel(format!(
        "could not find tokenizer.json or tokenizer-compat/tokenizer.json in {}",
        model_dir.display()
    )))
}

/// Resolves `(enable_thinking, reasoning_effort)` -> effective Qwen4 effort (`xhigh|high|low|off`).
pub fn resolve_reasoning_effort(
    enable_thinking: Option<bool>,
    reasoning_effort: Option<&str>,
) -> &'static str {
    let norm_eff = reasoning_effort.and_then(|s| match s.trim().to_ascii_lowercase().as_str() {
        "xhigh" | "x-high" | "extra_high" | "max" => Some("xhigh"),
        "high" | "medium" => Some("high"),
        "low" => Some("low"),
        "off" | "none" | "disabled" => Some("off"),
        _ => None,
    });
    match (enable_thinking, norm_eff) {
        (Some(false), _) => "off",
        (Some(true), Some("off")) => "high",
        (Some(true), Some(e)) => e,
        (Some(true), None) => "high",
        (None, Some(e)) => e,
        (None, None) => "high",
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

fn value_as_param_text(v: &JsonValue) -> String {
    match v {
        JsonValue::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn normalize_tool_call_args(arguments: &JsonValue) -> Vec<(String, JsonValue)> {
    match arguments {
        JsonValue::Null => Vec::new(),
        JsonValue::String(s) => {
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Vec::new();
            }
            match serde_json::from_str::<JsonValue>(trimmed) {
                Ok(parsed) => normalize_tool_call_args(&parsed),
                Err(_) => vec![(String::new(), JsonValue::String(s.clone()))],
            }
        }
        JsonValue::Object(map) => map.iter().map(|(k, v)| (k.clone(), v.clone())).collect(),
        JsonValue::Array(arr) => {
            let mut out = Vec::new();
            for item in arr {
                if let Some(map) = item.as_object() {
                    for (k, v) in map {
                        out.push((k.clone(), v.clone()));
                    }
                }
            }
            out
        }
        other => vec![(String::new(), other.clone())],
    }
}

/// Reorders consecutive `role == "tool"` runs to match the preceding assistant's `tool_calls[].id`,
/// matching `encoding_qwen4.py::_reorder_tool_results`.
fn reorder_tool_results(messages: &[Qwen4ChatMessage]) -> Vec<Qwen4ChatMessage> {
    let mut out: Vec<Qwen4ChatMessage> = Vec::with_capacity(messages.len());
    let mut id_index: HashMap<String, usize> = HashMap::new();
    let mut i = 0usize;
    let n = messages.len();
    while i < n {
        let m = &messages[i];
        if m.role == "assistant" {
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
        if m.role != "tool" {
            out.push(m.clone());
            i += 1;
            continue;
        }
        let mut run: Vec<(Option<usize>, usize, &Qwen4ChatMessage)> = Vec::new();
        let mut off = 0usize;
        let mut unresolved = false;
        while i < n && messages[i].role == "tool" {
            let tm = &messages[i];
            // Do not reorder media tool results independently of extracted images/videos.
            let has_media = tm
                .parts
                .iter()
                .any(|p| matches!(p, Qwen4ContentPart::Image | Qwen4ContentPart::VideoFrame { .. }));
            if has_media {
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

fn push_content_tokens(tok: &BpeTokenizer, ids: &mut Vec<u32>, msg: &Qwen4ChatMessage, trim: bool) {
    if msg.parts.is_empty() {
        let s = if trim { msg.content.trim() } else { msg.content.as_str() };
        if !s.is_empty() {
            ids.extend_from_slice(&tok.encode_ordinary(s));
        }
        return;
    }
    let last_idx = msg.parts.len().saturating_sub(1);
    for (idx, part) in msg.parts.iter().enumerate() {
        match part {
            Qwen4ContentPart::Text(s) => {
                let mut slice = s.as_str();
                if trim && idx == 0 {
                    slice = slice.trim_start();
                }
                if trim && idx == last_idx {
                    slice = slice.trim_end();
                }
                if !slice.is_empty() {
                    ids.extend_from_slice(&tok.encode_ordinary(slice));
                }
            }
            Qwen4ContentPart::Image => {
                ids.push(QWEN4_VISION_START);
                ids.push(QWEN4_IMAGE_PAD);
                ids.push(QWEN4_VISION_END);
            }
            Qwen4ContentPart::VideoFrame { timestamp_sec } => {
                ids.extend_from_slice(&tok.encode_ordinary(&format!("<{timestamp_sec:.1} seconds>")));
                ids.push(QWEN4_VISION_START);
                ids.push(QWEN4_VIDEO_PAD);
                ids.push(QWEN4_VISION_END);
            }
        }
    }
}

fn push_tools_block(tok: &BpeTokenizer, ids: &mut Vec<u32>, tools: &[JsonValue]) {
    let norm: Vec<JsonValue> = tools.iter().filter_map(normalize_tool_spec).collect();
    if norm.is_empty() {
        return;
    }
    ids.extend_from_slice(&tok.encode_ordinary(
        "\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
         You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
    ));
    for t in &norm {
        let js = serde_json::to_string(t).unwrap_or_default();
        ids.extend_from_slice(&tok.encode_ordinary(&js));
        ids.extend_from_slice(&tok.encode_ordinary("\n"));
    }
    ids.extend_from_slice(&tok.encode_ordinary(
        "</tools>\n\nIf you choose to call a function, use exactly this format:\n",
    ));
    ids.push(QWEN4_TOOL_CALL_START);
    ids.extend_from_slice(&tok.encode_ordinary("\n"));
    ids.extend_from_slice(&tok.encode_ordinary(
        "<function={function-name}>\n\
         <parameter={parameter-name}>\n\
         {parameter-value}\n\
         </parameter>\n\
         </function>\n",
    ));
    ids.push(QWEN4_TOOL_CALL_END);
}

fn push_tool_call_tokens(tok: &BpeTokenizer, ids: &mut Vec<u32>, tc: &Qwen4ToolCall) {
    let pairs = normalize_tool_call_args(&tc.arguments);
    let mut body = String::with_capacity(64);
    body.push_str("<function=");
    body.push_str(&tc.name);
    body.push_str(">\n");
    for (k, v) in &pairs {
        body.push_str("<parameter=");
        body.push_str(k);
        body.push_str(">\n");
        body.push_str(&value_as_param_text(v));
        body.push_str("\n</parameter>\n");
    }
    body.push_str("</function>\n");
    ids.push(QWEN4_TOOL_CALL_START);
    ids.extend_from_slice(&tok.encode_ordinary("\n"));
    ids.extend_from_slice(&tok.encode_ordinary(&body));
    ids.push(QWEN4_TOOL_CALL_END);
}

/// Full official Qwen4 chat + tools encoder matching `encoding_qwen4.py`.
pub fn encode_qwen4_chat_full(
    tok: &BpeTokenizer,
    messages: &[Qwen4ChatMessage],
    opts: &Qwen4EncodeOptions<'_>,
) -> Qwen4EncodedPrompt {
    let effort = resolve_reasoning_effort(opts.enable_thinking, opts.reasoning_effort);
    let started_in_think = effort != "off";
    let nl = tok.encode_ordinary("\n");

    let mut ids: Vec<u32> = Vec::with_capacity(512);

    // 1. Leading system turn: `Reasoning effort is set to {effort}.` + optional `<tools>` block.
    ids.push(QWEN4_IM_START);
    ids.extend_from_slice(&tok.encode_ordinary(&format!(
        "system\nReasoning effort is set to {effort}."
    )));
    if !opts.tools.is_empty() {
        push_tools_block(tok, &mut ids, opts.tools);
        if let Some(forced) = opts.forced_tool {
            ids.extend_from_slice(&tok.encode_ordinary(&format!(
                "\n\nYou MUST call the function `{forced}` to answer the user."
            )));
        } else if opts.require_tool {
            ids.extend_from_slice(&tok.encode_ordinary(
                "\n\nYou MUST call at least one of the provided functions to answer the user.",
            ));
        }
    }
    ids.push(QWEN4_IM_END);
    ids.extend_from_slice(&nl);

    // 2. Reorder consecutive tool results and determine `preserve_thinking` cutoff.
    let ordered = reorder_tool_results(messages);
    let last_user_idx = if opts.preserve_thinking {
        None
    } else {
        ordered.iter().rposition(|m| m.role == "user")
    };

    for (idx, msg) in ordered.iter().enumerate() {
        let role_lc = msg.role.trim().to_ascii_lowercase();
        let role = match role_lc.as_str() {
            "developer" | "system" => "system",
            "user" | "human" => "user",
            "assistant" | "model" => "assistant",
            "tool" | "function" => "tool",
            _ => role_lc.as_str(),
        };
        match role {
            "system" | "user" => {
                ids.push(QWEN4_IM_START);
                ids.extend_from_slice(&tok.encode_ordinary(&format!("{role}\n")));
                push_content_tokens(tok, &mut ids, msg, false);
                ids.push(QWEN4_IM_END);
                ids.extend_from_slice(&nl);
            }
            "assistant" => {
                ids.push(QWEN4_IM_START);
                ids.extend_from_slice(&tok.encode_ordinary("assistant\n"));
                ids.push(QWEN4_THINK_START);
                let keep_think = last_user_idx.map_or(true, |lu| idx >= lu);
                if keep_think {
                    if let Some(ref r) = msg.reasoning_content {
                        let rt = r.trim();
                        if !rt.is_empty() {
                            ids.extend_from_slice(&tok.encode_ordinary(rt));
                        }
                    }
                }
                ids.push(QWEN4_THINK_END);
                push_content_tokens(tok, &mut ids, msg, true);
                for tc in &msg.tool_calls {
                    push_tool_call_tokens(tok, &mut ids, tc);
                }
                ids.push(QWEN4_IM_END);
                ids.extend_from_slice(&nl);
            }
            "tool" => {
                ids.push(QWEN4_IM_START);
                ids.extend_from_slice(&tok.encode_ordinary("tool\n"));
                push_content_tokens(tok, &mut ids, msg, false);
                ids.extend_from_slice(&nl);
                ids.push(QWEN4_IM_END);
                ids.extend_from_slice(&nl);
            }
            other => {
                // Defensive fallback for non-standard roles.
                ids.push(QWEN4_IM_START);
                ids.extend_from_slice(&tok.encode_ordinary(&format!("{other}\n")));
                push_content_tokens(tok, &mut ids, msg, false);
                ids.push(QWEN4_IM_END);
                ids.extend_from_slice(&nl);
            }
        }
    }

    // 3. Generation prompt: `<|im_start|>assistant\n<think>` (or `<think></think>` when effort=off).
    ids.push(QWEN4_IM_START);
    ids.extend_from_slice(&tok.encode_ordinary("assistant\n"));
    ids.push(QWEN4_THINK_START);
    let mut prefilled_tool_prefix = None;
    if !started_in_think {
        ids.push(QWEN4_THINK_END);
        if let Some(forced) = opts.forced_tool {
            // Structurally prefill `<tool_call>\n<function=NAME>\n` when thinking is disabled.
            ids.push(QWEN4_TOOL_CALL_START);
            let prefix = format!("\n<function={forced}>\n");
            ids.extend_from_slice(&tok.encode_ordinary(&prefix));
            prefilled_tool_prefix = Some(prefix);
        }
    }

    Qwen4EncodedPrompt {
        token_ids: ids,
        started_in_think,
        prefilled_tool_prefix,
    }
}

/// Convenience wrapper for simple text/vision prompts without tools (CLI `run` & tests).
pub fn encode_qwen4_chat(
    tok: &BpeTokenizer,
    messages: &[Qwen4ChatMessage],
    enable_thinking: bool,
    reasoning_effort: Option<&str>,
) -> Vec<u32> {
    let opts = Qwen4EncodeOptions {
        enable_thinking: Some(enable_thinking),
        reasoning_effort,
        ..Default::default()
    };
    encode_qwen4_chat_full(tok, messages, &opts).token_ids
}

// -----------------------------------------------------------------------------------------------
// Qwen4 XML Tool-Call & Reasoning Parser (matches official `qwen4_detector.py`)
// -----------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Qwen4ParseEvent {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ParseState {
    Thinking,
    Content,
    ToolCall,
}

/// Infers JSON Schema parameter type matching `qwen4_detector.py::_schema_type`.
fn schema_type(schema: Option<&JsonValue>) -> Option<&'static str> {
    let obj = schema?.as_object()?;
    if let Some(direct) = obj.get("type") {
        if let Some(s) = direct.as_str() {
            return match s.to_ascii_lowercase().as_str() {
                "string" => Some("string"),
                "integer" => Some("integer"),
                "number" => Some("number"),
                "boolean" => Some("boolean"),
                "object" => Some("object"),
                "array" => Some("array"),
                "null" => Some("null"),
                _ => None,
            };
        }
        if let Some(arr) = direct.as_array() {
            for item in arr {
                if let Some(s) = item.as_str() {
                    if !s.eq_ignore_ascii_case("null") {
                        return match s.to_ascii_lowercase().as_str() {
                            "string" => Some("string"),
                            "integer" => Some("integer"),
                            "number" => Some("number"),
                            "boolean" => Some("boolean"),
                            "object" => Some("object"),
                            "array" => Some("array"),
                            _ => None,
                        };
                    }
                }
            }
            return Some("null");
        }
    }
    for key in ["anyOf", "oneOf"] {
        if let Some(choices) = obj.get(key).and_then(|v| v.as_array()) {
            for choice in choices {
                if let Some(t) = schema_type(Some(choice)) {
                    if t != "null" {
                        return Some(t);
                    }
                }
            }
        }
    }
    if obj.contains_key("properties") {
        return Some("object");
    }
    if obj.contains_key("items") {
        return Some("array");
    }
    if let Some(en) = obj.get("enum").and_then(|v| v.as_array()) {
        let non_null: Vec<&JsonValue> = en.iter().filter(|v| !v.is_null()).collect();
        if non_null.is_empty() {
            return Some("null");
        }
        if non_null.iter().all(|v| v.is_string()) {
            return Some("string");
        }
        if non_null.iter().all(|v| v.is_boolean()) {
            return Some("boolean");
        }
        if non_null.iter().all(|v| v.is_i64() || v.is_u64()) {
            return Some("integer");
        }
        if non_null.iter().all(|v| v.is_number()) {
            return Some("number");
        }
    }
    None
}

/// Decodes a raw XML `<parameter>` value according to its JSON Schema, matching
/// `qwen4_detector.py::_decode_value`.
fn decode_param_value(raw: &str, schema: Option<&JsonValue>) -> JsonValue {
    let kind = schema_type(schema);
    if kind == Some("string") {
        return JsonValue::String(raw.to_string());
    }
    let trimmed = raw.trim();
    if kind == Some("boolean") {
        if trimmed.eq_ignore_ascii_case("true") {
            return JsonValue::Bool(true);
        }
        if trimmed.eq_ignore_ascii_case("false") {
            return JsonValue::Bool(false);
        }
    }
    if kind == Some("null") && (trimmed.eq_ignore_ascii_case("null") || trimmed == "None") {
        return JsonValue::Null;
    }
    let Ok(val) = serde_json::from_str::<JsonValue>(trimmed) else {
        if kind.is_none() {
            if trimmed == "True" {
                return JsonValue::Bool(true);
            }
            if trimmed == "False" {
                return JsonValue::Bool(false);
            }
            if trimmed == "None" {
                return JsonValue::Null;
            }
        }
        return JsonValue::String(raw.to_string());
    };
    match kind {
        Some("integer") => {
            if val.is_i64() || val.is_u64() {
                val
            } else if let Some(f) = val.as_f64() {
                if f.fract() == 0.0 && f >= i64::MIN as f64 && f <= i64::MAX as f64 {
                    JsonValue::from(f as i64)
                } else {
                    JsonValue::String(raw.to_string())
                }
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some("number") => {
            if val.is_number() {
                val
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some("boolean") => {
            if val.is_boolean() {
                val
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some("object") => {
            if val.is_object() {
                val
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some("array") => {
            if val.is_array() {
                val
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        Some("null") => {
            if val.is_null() {
                val
            } else {
                JsonValue::String(raw.to_string())
            }
        }
        _ => val,
    }
}

fn tool_param_schemas<'a>(
    function_name: &str,
    tools: &'a [JsonValue],
) -> Option<&'a JsonMap<String, JsonValue>> {
    for tool in tools {
        let obj = tool.as_object()?;
        let func = if obj.get("type").and_then(|v| v.as_str()) == Some("function") {
            obj.get("function").and_then(|v| v.as_object())
        } else if let Some(f) = obj.get("function").and_then(|v| v.as_object()) {
            Some(f)
        } else {
            Some(obj)
        };
        let Some(f) = func else { continue };
        if f.get("name").and_then(|v| v.as_str()) == Some(function_name) {
            return f
                .get("parameters")
                .and_then(|p| p.get("properties"))
                .and_then(|p| p.as_object());
        }
    }
    None
}

/// Parses the inner body between `<tool_call>` and `</tool_call>`:
/// `\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n</function>\n`
/// (and also gracefully accepts JSON fallback `{"name": ..., "arguments": ...}`).
pub fn parse_qwen4_tool_call_body(body_raw: &str, tools: &[JsonValue]) -> Option<(String, String)> {
    let body = body_raw.replace("\r\n", "\n");
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Primary official Qwen4 XML format: `<function=NAME>\n... </function>`
    if let Some(fn_start) = body.find("<function=") {
        let after_fn = &body[fn_start + "<function=".len()..];
        let gt = after_fn.find('>')?;
        let name = after_fn[..gt].trim().to_string();
        if name.is_empty() {
            return None;
        }
        let mut rest = &after_fn[gt + 1..];
        if let Some(stripped) = rest.strip_prefix('\n') {
            rest = stripped;
        }
        let inner = if let Some(end_fn) = rest.rfind("</function>") {
            &rest[..end_fn]
        } else {
            rest
        };
        let schemas = tool_param_schemas(&name, tools);
        let mut args = JsonMap::new();
        let mut pos = 0usize;
        while let Some(rel) = inner[pos..].find("<parameter=") {
            let p_start = pos + rel + "<parameter=".len();
            let Some(p_gt_rel) = inner[p_start..].find('>') else {
                break;
            };
            let key = inner[p_start..p_start + p_gt_rel].to_string();
            let mut val_start = p_start + p_gt_rel + 1;
            if inner[val_start..].starts_with('\n') {
                val_start += 1;
            }
            let Some(close_rel) = inner[val_start..].find("</parameter>") else {
                break;
            };
            let mut val_end = val_start + close_rel;
            if val_end > val_start && inner.as_bytes()[val_end - 1] == b'\n' {
                val_end -= 1;
            }
            let raw_val = &inner[val_start..val_end];
            let schema = schemas.and_then(|m| m.get(&key));
            args.insert(key, decode_param_value(raw_val, schema));
            pos = val_start + close_rel + "</parameter>".len();
        }
        let args_json = serde_json::to_string(&JsonValue::Object(args)).unwrap_or_else(|_| "{}".into());
        return Some((name, args_json));
    }

    // 2. Graceful JSON fallback (in case a prompt nudged JSON tool-call syntax):
    if trimmed.starts_with('{') {
        if let Ok(v) = serde_json::from_str::<JsonValue>(trimmed) {
            if let Some(name) = v.get("name").and_then(|s| s.as_str()) {
                let args_val = v.get("arguments").cloned().unwrap_or_else(|| serde_json::json!({}));
                let args_json = match args_val {
                    JsonValue::String(s) => s,
                    other => serde_json::to_string(&other).unwrap_or_else(|_| "{}".into()),
                };
                return Some((name.to_string(), args_json));
            }
        }
    }

    None
}

/// Streaming token-ID + UTF-8 parser for Qwen4 `<think>...</think>`, content, and `<tool_call>...</tool_call>`.
pub struct Qwen4ResponseParser {
    state: ParseState,
    utf8: Utf8Stream,
    tool_buf: String,
    tools: Vec<JsonValue>,
    tool_index: usize,
    /// Pending partial match buffer in `Content` state in case literal `<tool_call>` text is emitted.
    literal_pending: String,
    /// Tracks whether we saw any completed tool calls (for OpenAI `finish_reason = "tool_calls"`).
    pub emitted_tool_calls: usize,
}

impl Qwen4ResponseParser {
    pub fn new(
        started_in_think: bool,
        tools: Vec<JsonValue>,
        prefilled_tool_prefix: Option<String>,
    ) -> Self {
        if let Some(prefix) = prefilled_tool_prefix {
            Self {
                state: ParseState::ToolCall,
                utf8: Utf8Stream::default(),
                tool_buf: prefix,
                tools,
                tool_index: 0,
                literal_pending: String::new(),
                emitted_tool_calls: 0,
            }
        } else {
            Self {
                state: if started_in_think {
                    ParseState::Thinking
                } else {
                    ParseState::Content
                },
                utf8: Utf8Stream::default(),
                tool_buf: String::new(),
                tools,
                tool_index: 0,
                literal_pending: String::new(),
                emitted_tool_calls: 0,
            }
        }
    }

    /// Feeds one generated token ID and its raw bytes, returning 0+ parsed OpenAI delta events.
    pub fn feed(&mut self, tid: u32, token_bytes: &[u8]) -> Vec<Qwen4ParseEvent> {
        let mut out = Vec::new();
        match tid {
            QWEN4_THINK_START => {
                // Ignore spurious `<think>` reopen if already thinking.
                return out;
            }
            QWEN4_THINK_END => {
                if self.state == ParseState::Thinking {
                    let tail = self.utf8.finish();
                    if !tail.is_empty() {
                        out.push(Qwen4ParseEvent::Reasoning(tail));
                    }
                    self.state = ParseState::Content;
                }
                return out;
            }
            QWEN4_TOOL_CALL_START => {
                let tail = self.utf8.finish();
                match self.state {
                    ParseState::Thinking => {
                        if !tail.is_empty() {
                            out.push(Qwen4ParseEvent::Reasoning(tail));
                        }
                    }
                    ParseState::Content => {
                        let mut flushed = std::mem::take(&mut self.literal_pending);
                        flushed.push_str(&tail);
                        if !flushed.is_empty() {
                            out.push(Qwen4ParseEvent::Content(flushed));
                        }
                    }
                    ParseState::ToolCall => {}
                }
                self.tool_buf.clear();
                self.state = ParseState::ToolCall;
                return out;
            }
            QWEN4_TOOL_CALL_END => {
                if self.state == ParseState::ToolCall {
                    let tail = self.utf8.finish();
                    self.tool_buf.push_str(&tail);
                    if let Some((name, arguments)) =
                        parse_qwen4_tool_call_body(&self.tool_buf, &self.tools)
                    {
                        let index = self.tool_index;
                        self.tool_index += 1;
                        self.emitted_tool_calls += 1;
                        out.push(Qwen4ParseEvent::ToolCall {
                            index,
                            id: next_tool_call_id(),
                            name,
                            arguments,
                        });
                    }
                    self.tool_buf.clear();
                    self.state = ParseState::Content;
                }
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

    fn process_text(&mut self, piece: String, out: &mut Vec<Qwen4ParseEvent>) {
        match self.state {
            ParseState::Thinking => {
                // Defensive check in case literal `</think>` text appeared.
                if let Some(pos) = piece.find("</think>") {
                    let r = &piece[..pos];
                    let c = &piece[pos + "</think>".len()..];
                    if !r.is_empty() {
                        out.push(Qwen4ParseEvent::Reasoning(r.to_string()));
                    }
                    self.state = ParseState::Content;
                    if !c.is_empty() {
                        self.process_text(c.to_string(), out);
                    }
                } else {
                    out.push(Qwen4ParseEvent::Reasoning(piece));
                }
            }
            ParseState::Content => {
                // Also detect literal `<tool_call>` text if tools are active (fallback when
                // model emits plaintext tags instead of the control token).
                if self.tools.is_empty() {
                    out.push(Qwen4ParseEvent::Content(piece));
                    return;
                }
                self.literal_pending.push_str(&piece);
                const OPEN: &str = "<tool_call>";
                if let Some(pos) = self.literal_pending.find(OPEN) {
                    let before = self.literal_pending[..pos].to_string();
                    let after = self.literal_pending[pos + OPEN.len()..].to_string();
                    self.literal_pending.clear();
                    if !before.is_empty() {
                        out.push(Qwen4ParseEvent::Content(before));
                    }
                    self.tool_buf.clear();
                    self.state = ParseState::ToolCall;
                    if !after.is_empty() {
                        self.process_text(after, out);
                    }
                } else {
                    let hold = partial_suffix_len(&self.literal_pending, OPEN);
                    let emit_len = self.literal_pending.len() - hold;
                    if emit_len > 0 {
                        let emit = self.literal_pending[..emit_len].to_string();
                        self.literal_pending.drain(..emit_len);
                        out.push(Qwen4ParseEvent::Content(emit));
                    }
                }
            }
            ParseState::ToolCall => {
                self.tool_buf.push_str(&piece);
                const CLOSE: &str = "</tool_call>";
                if let Some(pos) = self.tool_buf.find(CLOSE) {
                    let body = self.tool_buf[..pos].to_string();
                    let after = self.tool_buf[pos + CLOSE.len()..].to_string();
                    self.tool_buf.clear();
                    if let Some((name, arguments)) = parse_qwen4_tool_call_body(&body, &self.tools) {
                        let index = self.tool_index;
                        self.tool_index += 1;
                        self.emitted_tool_calls += 1;
                        out.push(Qwen4ParseEvent::ToolCall {
                            index,
                            id: next_tool_call_id(),
                            name,
                            arguments,
                        });
                    }
                    self.state = ParseState::Content;
                    if !after.is_empty() {
                        self.process_text(after, out);
                    }
                }
            }
        }
    }

    /// Flushes any held-back UTF-8 or partial buffer at end of generation.
    pub fn finish(&mut self) -> Vec<Qwen4ParseEvent> {
        let mut out = Vec::new();
        let tail = self.utf8.finish();
        match self.state {
            ParseState::Thinking => {
                if !tail.is_empty() {
                    out.push(Qwen4ParseEvent::Reasoning(tail));
                }
            }
            ParseState::Content => {
                let mut rem = std::mem::take(&mut self.literal_pending);
                rem.push_str(&tail);
                if !rem.is_empty() {
                    out.push(Qwen4ParseEvent::Content(rem));
                }
            }
            ParseState::ToolCall => {
                self.tool_buf.push_str(&tail);
                // If the stream ended cleanly right after `</function>` without `</tool_call>`,
                // salvage the completed call if parseable.
                let mut salvaged = false;
                if self.tool_buf.contains("</function>") {
                    if let Some((name, arguments)) =
                        parse_qwen4_tool_call_body(&self.tool_buf, &self.tools)
                    {
                        let index = self.tool_index;
                        self.tool_index += 1;
                        self.emitted_tool_calls += 1;
                        out.push(Qwen4ParseEvent::ToolCall {
                            index,
                            id: next_tool_call_id(),
                            name,
                            arguments,
                        });
                        salvaged = true;
                    }
                }
                if !salvaged && !self.tool_buf.is_empty() {
                    let head_end = self.tool_buf.floor_char_boundary(self.tool_buf.len().min(160));
                    let tail_start = self
                        .tool_buf
                        .ceil_char_boundary(self.tool_buf.len().saturating_sub(240));
                    eprintln!(
                        "[qwen4-chat] WARNING: stream ended inside incomplete <tool_call> ({} bytes) head={:?} tail={:?}",
                        self.tool_buf.len(),
                        &self.tool_buf[..head_end],
                        &self.tool_buf[tail_start..],
                    );
                }
                self.tool_buf.clear();
            }
        }
        out
    }
}

fn partial_suffix_len(text: &str, needle: &str) -> usize {
    let max_len = text.len().min(needle.len().saturating_sub(1));
    for size in (1..=max_len).rev() {
        let start = text.len() - size;
        if text.is_char_boundary(start) && needle.starts_with(&text[start..]) {
            return size;
        }
    }
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_tools() -> Vec<JsonValue> {
        vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather for a city",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "days": {"type": "integer"},
                        "metric": {"type": "boolean"}
                    },
                    "required": ["city"]
                }
            }
        })]
    }

    #[test]
    fn parses_xml_tool_call_with_schema_types() {
        let tools = sample_tools();
        let body = "\n<function=get_weather>\n<parameter=city>\nSeattle\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=metric>\ntrue\n</parameter>\n</function>\n";
        let (name, args_str) = parse_qwen4_tool_call_body(body, &tools).expect("parse");
        assert_eq!(name, "get_weather");
        let v: JsonValue = serde_json::from_str(&args_str).unwrap();
        assert_eq!(v["city"], "Seattle");
        assert_eq!(v["days"], 3);
        assert_eq!(v["metric"], true);

        // Also accept Python-capitalized True/False when schema is boolean.
        let py_body = "\n<function=get_weather>\n<parameter=city>\nBoston\n</parameter>\n<parameter=metric>\nTrue\n</parameter>\n</function>\n";
        let (_, py_args) = parse_qwen4_tool_call_body(py_body, &tools).expect("parse py bool");
        let pv: JsonValue = serde_json::from_str(&py_args).unwrap();
        assert_eq!(pv["city"], "Boston");
        assert_eq!(pv["metric"], true);
    }

    #[test]
    fn preserves_numeric_string_parameter_when_schema_is_string() {
        let tools = vec![serde_json::json!({
            "type": "function",
            "function": {
                "name": "lookup_zip",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "zip": {"type": "string"}
                    }
                }
            }
        })];
        let body = "\n<function=lookup_zip>\n<parameter=zip>\n02138\n</parameter>\n</function>\n";
        let (name, args_str) = parse_qwen4_tool_call_body(body, &tools).unwrap();
        assert_eq!(name, "lookup_zip");
        let v: JsonValue = serde_json::from_str(&args_str).unwrap();
        assert_eq!(v["zip"], JsonValue::String("02138".into()));
    }

    #[test]
    fn streaming_parser_handles_think_utf8_emoji_and_parallel_tools() {
        let tools = sample_tools();
        let mut p = Qwen4ResponseParser::new(true, tools, None);
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut calls: Vec<(usize, String, String)> = Vec::new();

        // Feed thinking + split 4-byte emoji (🌊 = F0 9F 8C 8A)
        let stream: Vec<(u32, &[u8])> = vec![
            (1, b"Checking "),
            (2, &[0xF0, 0x9F]),
            (3, &[0x8C]),
            (4, &[0x8A]),
            (QWEN4_THINK_END, b"</think>"),
            (5, b"Sure! "),
            (6, &[0xF0, 0x9F, 0x8C]),
            (7, &[0x8A]),
            (QWEN4_TOOL_CALL_START, b"<tool_call>"),
            (8, b"\n<function=get_weather>\n<parameter=city>\nSeoul\n</parameter>\n<parameter=days>\n2\n</parameter>\n</function>\n"),
            (QWEN4_TOOL_CALL_END, b"</tool_call>"),
            (QWEN4_TOOL_CALL_START, b"<tool_call>"),
            (9, b"\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=metric>\nfalse\n</parameter>\n</function>\n"),
            (QWEN4_TOOL_CALL_END, b"</tool_call>"),
        ];
        for (tid, bytes) in stream {
            for ev in p.feed(tid, bytes) {
                match ev {
                    Qwen4ParseEvent::Reasoning(s) => reasoning.push_str(&s),
                    Qwen4ParseEvent::Content(s) => content.push_str(&s),
                    Qwen4ParseEvent::ToolCall { index, name, arguments, .. } => {
                        calls.push((index, name, arguments));
                    }
                }
            }
        }
        for ev in p.finish() {
            match ev {
                Qwen4ParseEvent::Reasoning(s) => reasoning.push_str(&s),
                Qwen4ParseEvent::Content(s) => content.push_str(&s),
                Qwen4ParseEvent::ToolCall { index, name, arguments, .. } => {
                    calls.push((index, name, arguments));
                }
            }
        }
        assert_eq!(reasoning, "Checking 🌊");
        assert_eq!(content, "Sure! 🌊");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0].0, 0);
        assert_eq!(calls[0].1, "get_weather");
        let a0: JsonValue = serde_json::from_str(&calls[0].2).unwrap();
        assert_eq!(a0["city"], "Seoul");
        assert_eq!(a0["days"], 2);
        assert_eq!(calls[1].0, 1);
        let a1: JsonValue = serde_json::from_str(&calls[1].2).unwrap();
        assert_eq!(a1["city"], "Tokyo");
        assert_eq!(a1["metric"], false);
    }

    #[test]
    fn reorders_tool_results_to_match_call_ids() {
        let mut asst = Qwen4ChatMessage::simple("assistant", "");
        asst.tool_calls = vec![
            Qwen4ToolCall { id: Some("c1".into()), name: "f1".into(), arguments: serde_json::json!({}) },
            Qwen4ToolCall { id: Some("c2".into()), name: "f2".into(), arguments: serde_json::json!({}) },
        ];
        let mut t2 = Qwen4ChatMessage::simple("tool", "second");
        t2.tool_call_id = Some("c2".into());
        let mut t1 = Qwen4ChatMessage::simple("tool", "first");
        t1.tool_call_id = Some("c1".into());
        let out = reorder_tool_results(&[asst, t2, t1]);
        assert_eq!(out[1].content, "first");
        assert_eq!(out[2].content, "second");
    }
}
