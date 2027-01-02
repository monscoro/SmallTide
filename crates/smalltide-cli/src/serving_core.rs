//! Shared OpenAI-compatible HTTP/SSE serving runtime, multi-lane concurrent scheduler,
//! paged prefix cache orchestration, OS VRAM-pressure hysteresis, speculative/batched decode
//! loop, and KL-divergence + speculative-throughput evaluation harness.
//!
//! Designed so hybrid MoE + recurrent/linear-attention engines (`qwen4`, `nemochonk`, and future
//! models) plug into one zero-duplication runtime via [`HybridServingEngine`] and [`ChatFormatter`].

use crate::chat_format::StopMatcher;
use crate::gpu::GpuBackend;
use crate::image::load_url as load_image_url;
use crate::lane_prefix_cache::{
    best_checkpoint_in, common_prefix_len, select_idle_lane, KvSnapshotLike, LanePrefixState,
    ParkedConv, ParkedConvPool, PrefixCheckpointLike,
};
use smalltide_core::backend::{ComputeBackend, QueueKind};
use smalltide_io::tokenizer::{BpeTokenizer, Utf8Stream};
use smalltide_tide::expert_map::ExpertMap;
use smalltide_tide::sampling::{
    argmax_logits, finalize_scaled_probs, sample_from_logits_penalized, sample_from_probs,
    BatchDecodeReq, PhaseTempConfig, SpecStats,
};
use smalltide_tide::vram_pressure::VramPressureStats;
use std::collections::VecDeque;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

// -----------------------------------------------------------------------------------------------
// Shared Chat Formatting & Streaming Parser Traits
// -----------------------------------------------------------------------------------------------

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ContentPart {
    Text(String),
    Thinking(String),
    Image,
}

#[derive(Debug, Clone)]
pub struct ToolCallInput {
    pub id: Option<String>,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub parts: Vec<ContentPart>,
    pub reasoning_content: Option<String>,
    pub tool_calls: Vec<ToolCallInput>,
    pub tool_call_id: Option<String>,
}

impl ChatMessage {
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

#[derive(Debug, Clone, Default)]
pub struct ChatEncodeOptions<'a> {
    pub enable_thinking: Option<bool>,
    pub reasoning_effort: Option<&'a str>,
    pub preserve_thinking: bool,
    pub tools: &'a [serde_json::Value],
    pub forced_tool: Option<&'a str>,
    pub require_tool: bool,
    pub response_format: Option<&'a serde_json::Value>,
    /// The request body as received. `serde_json::Value` sorts object keys, so a formatter that
    /// must reproduce the client's key order (Mistral's `[AVAILABLE_TOOLS]`) re-reads it from here.
    pub raw_body: Option<&'a [u8]>,
}

#[derive(Debug, Clone)]
pub struct EncodedPrompt {
    pub token_ids: Vec<u32>,
    pub started_in_think: bool,
    pub prefilled_tool_prefix: Option<String>,
}

#[derive(Debug, Clone, Copy)]
pub struct ThinkTokenIds {
    pub start: u32,
    pub end: u32,
    /// Token ID (e.g. `<tool_call>` / `[TOOL_CALLS]`) that immediately exits any active think phase.
    pub early_close: Option<u32>,
    /// Optional EOS ID whose unexpected emission logs trailing token context for diagnostics.
    pub warn_eos: Option<u32>,
}

#[derive(Debug, Clone, Copy)]
pub struct DefaultSampling {
    pub max_tokens: usize,
    pub temperature: f32,
    pub thinking_temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub min_p: f32,
    pub repetition_penalty: f32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ChatParseEvent {
    Reasoning(String),
    Content(String),
    ToolCall {
        index: usize,
        id: String,
        name: String,
        arguments: String,
    },
}

pub trait ChatResponseParser: Send {
    fn feed(&mut self, tid: u32, token_bytes: &[u8]) -> Vec<ChatParseEvent>;
    fn finish(&mut self) -> Vec<ChatParseEvent>;
    fn emitted_tool_calls(&self) -> usize;
}

pub trait ChatFormatter: Send + Sync + 'static {
    type Image: Clone + Send + 'static;

    fn model_id(&self) -> &str;
    /// Optional BOS token ID prepended when `add_special_tokens: true` on raw text prompts.
    fn bos_token_id(&self) -> Option<u32> {
        None
    }
    /// Short engine identifier for `/v1/expert-map` and log lines (e.g. `"qwen4"`, `"nemochonk"`).
    fn engine_tag(&self) -> &str;
    /// Short ID prefix for OpenAI chunk IDs (`"q4"` -> `"chatcmpl-q4"`, `"nc"` -> `"chatcmpl-nc"`).
    fn id_prefix(&self) -> &str;
    fn think_tokens(&self) -> ThinkTokenIds;
    fn default_sampling(&self) -> DefaultSampling;
    fn detect_prompt_in_think(&self, prompt_ids: &[u32]) -> bool;

    fn prepare_image(&self, bytes: &[u8], max_tokens: usize) -> Result<Self::Image, String>;

    fn encode_chat(
        &self,
        tok: &BpeTokenizer,
        messages: &[ChatMessage],
        opts: &ChatEncodeOptions<'_>,
    ) -> Result<EncodedPrompt, String>;

    fn expand_images(
        &self,
        raw_ids: Vec<u32>,
        images: Vec<Self::Image>,
    ) -> Result<(Vec<u32>, Vec<(usize, Self::Image)>), String>;

    fn checkpoint_cuts(&self, prompt_ids: &[u32]) -> Vec<usize>;

    fn new_response_parser(
        &self,
        started_in_think: bool,
        tools: Vec<serde_json::Value>,
        prefilled_tool_prefix: Option<String>,
    ) -> Box<dyn ChatResponseParser>;
}

// -----------------------------------------------------------------------------------------------
// Shared Engine Trait
// -----------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, Default)]
pub struct TideServingMetrics {
    pub vram_hits: u64,
    pub ram_rescues: u64,
    pub nvme_rescues: u64,
    pub rescues_skipped: u64,
    pub routed_weight_total: f64,
    pub routed_weight_skipped: f64,
    pub slab_bytes: usize,
    pub vram_cap: usize,
    pub total_experts: usize,
    pub all_resident: bool,
    /// True when mapped-doorbell / CPU-miss adaptive windowing already rebalances per step.
    pub auto_window_active: bool,
}

#[derive(Debug, Clone, Copy, Default)]
pub struct RebalanceSummary {
    pub promoted: usize,
    pub from_ram: usize,
    pub from_nvme: usize,
    pub elapsed_ms: f64,
}

#[derive(Debug, Clone, Default)]
pub struct OverlayReloadSummary {
    pub overlay_path: Option<String>,
    pub applied: usize,
    pub total_keys: usize,
    pub reloaded_targets: usize,
    pub elapsed_ms: f64,
}

pub type HostJobFn<E> = Box<dyn FnMut(&mut E, &str) -> String>;

pub trait HybridServingEngine {
    type Checkpoint: PrefixCheckpointLike + Clone;
    type KvSnapshot: KvSnapshotLike;
    type Image: Clone + Send + 'static;

    // --- Identity & capabilities ---
    fn engine_name(&self) -> &str;
    fn model_dir(&self) -> &Path;
    fn vocab_size(&self) -> usize;
    fn num_lanes(&self) -> usize;
    fn max_seq(&self) -> usize;
    fn prefill_chunk(&self) -> usize;
    fn is_stop_token(&self, id: u32) -> bool;
    fn has_drafter(&self) -> bool;
    fn drafter_block_len(&self) -> usize;
    fn supports_vision(&self) -> bool;
    fn vision_max_tokens(&self) -> usize;
    /// Optional handle to start the headless HIP idle keepalive (`spawn_idle_gpu_heartbeat`).
    fn gpu_backend(&self) -> Option<&Arc<GpuBackend>> {
        None
    }

    // --- Lane & shared paged KV pool ---
    fn lane_pos(&self, lane: usize) -> usize;
    fn lane_allocated_pages(&self, lane: usize) -> usize;
    fn kv_page_tokens(&self) -> usize {
        64
    }
    fn kv_pool_tokens(&self) -> usize;
    fn kv_pool_free_pages(&self) -> usize;
    fn kv_pool_max_pages(&self) -> usize;
    fn is_kv_elastic(&self) -> bool;
    fn kv_is_expanded(&self) -> bool;
    fn elastic_kv_growable_pages(&self) -> usize;
    fn kv_lanes_blocking_shrink(&self) -> Vec<usize>;
    fn maybe_shrink_kv_pool(&mut self) -> smalltide_core::Result<bool>;
    fn reserve_kv_for_prompt(
        &mut self,
        lane: usize,
        target_len: usize,
    ) -> smalltide_core::Result<bool>;
    fn reset_lane(&mut self, lane: usize) -> smalltide_core::Result<()>;

    // --- Prefix cache & host-RAM parking ---
    fn capture_checkpoint_lane(
        &self,
        lane: usize,
        tokens: Vec<u32>,
        logits: Option<Vec<f32>>,
    ) -> smalltide_core::Result<Self::Checkpoint>;
    fn restore_checkpoint_lane(
        &mut self,
        lane: usize,
        cp: &Self::Checkpoint,
    ) -> smalltide_core::Result<()>;
    fn capture_kv_snapshot_lane(&self, lane: usize) -> smalltide_core::Result<Self::KvSnapshot>;
    fn restore_kv_snapshot_lane(
        &mut self,
        lane: usize,
        snap: &Self::KvSnapshot,
    ) -> smalltide_core::Result<()>;
    fn kv_snapshot_pages(snap: &Self::KvSnapshot) -> usize;
    fn checkpoint_logits(cp: &Self::Checkpoint) -> Option<&[f32]>;

    // --- Vision ---
    fn prepare_lane_images(
        &mut self,
        lane: usize,
        images: &[(usize, Self::Image)],
        start_off: usize,
    ) -> smalltide_core::Result<()>;
    fn clear_lane_images(&mut self, lane: usize);

    // --- Prefill, single-lane decode, speculative decode, multi-lane batched decode ---
    fn prefill_chunk_lane(
        &mut self,
        lane: usize,
        chunk: &[u32],
        return_logits: bool,
    ) -> smalltide_core::Result<Option<Vec<f32>>>;
    /// Maximum combined rows (`sum(len)`) accepted by [`Self::prefill_short_batch`]
    /// (`0` disables batched short-prompt prefill).
    fn short_prefill_batch_max_rows(&self) -> usize {
        0
    }
    /// Returns `true` if `lane` with remaining prompt chunk length `chunk_len` is eligible for
    /// batched short-prompt prefill.
    fn can_batch_short_prefill(&self, lane: usize, chunk_len: usize) -> bool {
        let _ = (lane, chunk_len);
        false
    }
    /// Prefills `B >= 2` simultaneous short prompts in one batched call, returning one final-token
    /// logits vector per item in order. Default implementation falls back to serial
    /// [`Self::prefill_chunk_lane`].
    fn prefill_short_batch(
        &mut self,
        items: &[(usize, &[u32])],
    ) -> smalltide_core::Result<Vec<Vec<f32>>> {
        let mut out = Vec::with_capacity(items.len());
        for &(lane, toks) in items {
            let lg = self
                .prefill_chunk_lane(lane, toks, true)?
                .ok_or_else(|| {
                    smalltide_core::SmallTideError::InvalidModel(
                        "empty prompt passed to prefill_short_batch".into(),
                    )
                })?;
            out.push(lg);
        }
        Ok(out)
    }
    fn prefill_prompt_logprobs_lane(
        &mut self,
        lane: usize,
        tokens: &[u32],
    ) -> smalltide_core::Result<Option<(Vec<Option<f32>>, Vec<f32>)>> {
        let _ = (lane, tokens);
        Ok(None)
    }
    fn decode_step_lane(&mut self, lane: usize, token: u32) -> smalltide_core::Result<Vec<f32>>;
    fn decode_step_greedy_lane(&mut self, lane: usize, token: u32) -> smalltide_core::Result<u32>;
    fn speculative_step_greedy_lane(
        &mut self,
        lane: usize,
        anchor: u32,
    ) -> smalltide_core::Result<Vec<u32>>;
    #[allow(clippy::too_many_arguments)]
    fn speculative_step_phase_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        phase: PhaseTempConfig,
        top_p: f32,
        top_k: usize,
        min_p: f32,
        rng: &mut u64,
    ) -> smalltide_core::Result<Vec<u32>>;
    fn decode_step_batch(
        &mut self,
        reqs: &mut [BatchDecodeReq<'_>],
        min_ps: &[f32],
    ) -> smalltide_core::Result<Vec<u32>>;
    fn supports_batched_speculative(&self) -> bool {
        false
    }
    fn batched_spec_depth(&self, batch_len: usize) -> usize {
        let _ = batch_len;
        0
    }
    fn speculative_step_batch(
        &mut self,
        reqs: &mut [BatchDecodeReq<'_>],
        phases: &[PhaseTempConfig],
        min_ps: &[f32],
    ) -> smalltide_core::Result<Vec<Vec<u32>>> {
        let _ = phases;
        self.decode_step_batch(reqs, min_ps)
            .map(|toks| toks.into_iter().map(|t| vec![t]).collect())
    }

    // --- Telemetry, TideLM paging, OS VRAM pressure, Expert Map, Overlays ---
    fn spec_stats(&self) -> SpecStats;
    fn reset_spec_stats(&mut self);
    fn tide_metrics(&self) -> TideServingMetrics;
    fn reset_tide_eval_counters(&mut self);
    fn adaptive_rebalance(
        &mut self,
        max_swaps: usize,
    ) -> smalltide_core::Result<RebalanceSummary>;
    fn vram_pressure_enabled(&self) -> bool;
    fn vram_pressure_stats(&self) -> VramPressureStats;
    fn maybe_adapt_vram_pressure(&mut self, is_idle: bool) -> smalltide_core::Result<bool>;
    fn set_watch_routes(&mut self, watch: bool);
    fn expert_map(&self, busy: bool, since: u64, events_since: u64) -> ExpertMap;
    fn reload_overlay(
        &mut self,
        overlay_spec: Option<&str>,
    ) -> smalltide_core::Result<OverlayReloadSummary> {
        let _ = overlay_spec;
        Err(smalltide_core::SmallTideError::InvalidModel(
            "hot overlay reload is not supported by this engine".into(),
        ))
    }
}

// -----------------------------------------------------------------------------------------------
// GPU Watchdog, Idle Keepalive, Sampling (`min_p`), Thermal Kick
// -----------------------------------------------------------------------------------------------

/// Detects sticky lost GPU context errors (HIP `719`/`700`/`999`, CUDA `719`/`700`), where
/// every subsequent kernel launch, copy, and free on the context will fail until process restart.
pub fn is_gpu_context_lost(msg: &str) -> bool {
    [
        "hipError_t=719",
        "hipError_t=700",
        "hipError_t=999",
        "CUDA_ERROR_LAUNCH_FAILED",
        "CUDA_ERROR_ILLEGAL_ADDRESS",
        "CUresult=719",
        "CUresult=700",
    ]
    .iter()
    .any(|c| msg.contains(c))
}

/// Logs the fatal lost-context failure, waits 50ms for SSE/HTTP error frames to flush, and exits
/// with status code `2` so the supervisor / proxy can respawn cleanly instead of staying wedged.
pub fn exit_if_gpu_context_lost(msg: &str) {
    if is_gpu_context_lost(msg) {
        eprintln!(
            "[serving-core] [fatal] GPU context is lost ({msg}); exiting so the server does not remain wedged"
        );
        std::thread::sleep(Duration::from_millis(50));
        std::process::exit(2);
    }
}

/// Keeps headless AMD HIP GPUs awake across idle periods (`SMALLTIDE_IDLE_HEARTBEAT_MS`, default
/// `1000`, `0 = off`) so Adrenalin 26.5.1+ never migrates VRAM allocations to host RAM.
pub fn spawn_idle_gpu_heartbeat(backend: &Arc<GpuBackend>) {
    static STARTED: AtomicBool = AtomicBool::new(false);
    if !backend.needs_idle_heartbeat() {
        return;
    }
    let ms = std::env::var("SMALLTIDE_IDLE_HEARTBEAT_MS")
        .ok()
        .and_then(|s| s.trim().parse::<u64>().ok())
        .unwrap_or(1000);
    if ms == 0 || STARTED.swap(true, Ordering::AcqRel) {
        return;
    }
    const WORDS: usize = 4 << 20; // 16 MiB of f32
    let (stream, buf) = match (
        backend.create_stream(QueueKind::Compute),
        backend.alloc_device(WORDS * 4),
    ) {
        (Ok(s), Ok(b)) => (s, b),
        _ => {
            eprintln!("[heartbeat] could not initialize idle GPU keepalive");
            return;
        }
    };
    let b = Arc::clone(backend);
    std::thread::spawn(move || {
        let mut seen = b.launch_epoch();
        loop {
            std::thread::sleep(Duration::from_millis(ms));
            let now = b.launch_epoch();
            if now != seen {
                seen = now;
                continue;
            }
            let beat = (0..16)
                .try_for_each(|_| b.zero_f32(buf, WORDS, stream))
                .and_then(|_| b.sync_stream(stream));
            if let Err(e) = beat {
                eprintln!("[heartbeat] stopped: {e}");
                return;
            }
            seen = b.launch_epoch();
        }
    });
}

/// Non-blocking check for whether the HTTP peer has closed the TCP connection.
pub fn peer_disconnected(stream: &TcpStream) -> bool {
    let mut b = [0u8; 1];
    let _ = stream.set_nonblocking(true);
    let closed = match stream.peek(&mut b) {
        Ok(0) => true,
        Ok(_) => false,
        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(_) => true,
    };
    let _ = stream.set_nonblocking(false);
    closed
}

/// Applies repetition penalty + `min_p` relative threshold + `top_k` + `top_p` sampling.
///
/// When `min_p <= 1e-6`, delegates directly to `sample_from_logits_penalized` for bit-identical
/// behavior with existing models (Inkling2, Qwen4, GLM5).
#[allow(clippy::too_many_arguments)]
pub fn sample_from_logits_full(
    logits: &[f32],
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    repetition_penalty: f32,
    recent_tokens: &[u32],
    rng_state: &mut u64,
) -> u32 {
    if min_p <= 1e-6 || temperature <= 1e-4 {
        return sample_from_logits_penalized(
            logits,
            temperature,
            top_p,
            top_k,
            repetition_penalty,
            recent_tokens,
            rng_state,
        );
    }

    let adjusted: Option<Vec<f32>> =
        if (repetition_penalty - 1.0).abs() > 1e-4 && !recent_tokens.is_empty() {
            let mut adj = logits.to_vec();
            let p = repetition_penalty.max(1e-3);
            let win = if recent_tokens.len() > 256 {
                &recent_tokens[recent_tokens.len() - 256..]
            } else {
                recent_tokens
            };
            let mut seen: Vec<u32> = win.to_vec();
            seen.sort_unstable();
            seen.dedup();
            for id in seen {
                let idx = id as usize;
                if idx < adj.len() {
                    let v = adj[idx];
                    adj[idx] = if v > 0.0 { v / p } else { v * p };
                }
            }
            Some(adj)
        } else {
            None
        };
    let slice = adjusted.as_deref().unwrap_or(logits);
    let mut max_raw = f32::NEG_INFINITY;
    let mut max_id = 0u32;
    for (i, &v) in slice.iter().enumerate() {
        if v > max_raw {
            max_raw = v;
            max_id = i as u32;
        }
    }
    if !max_raw.is_finite() {
        return max_id;
    }

    let inv_t = 1.0 / temperature;
    // Token survives min_p iff exp((v - max_raw) / T) >= min_p  <=>  (v - max_raw) / T >= ln(min_p).
    let min_p_log_cutoff = min_p.clamp(1e-9, 1.0).ln().max(-18.0);
    let cutoff = max_raw + min_p_log_cutoff * temperature;
    let mut pairs: Vec<(u32, f32)> = Vec::with_capacity(128);
    for (i, &v) in slice.iter().enumerate() {
        if v >= cutoff {
            pairs.push((i as u32, (v - max_raw) * inv_t));
        }
    }
    if pairs.is_empty() {
        return max_id;
    }
    let probs = finalize_scaled_probs(pairs, top_p, top_k);
    sample_from_probs(&probs, rng_state)
}

pub fn thermal_kick_enabled() -> bool {
    std::env::var("SMALLTIDE_THERMAL_KICK")
        .map(|v| {
            let s = v.trim();
            s != "0" && !s.eq_ignore_ascii_case("false") && !s.eq_ignore_ascii_case("off")
        })
        .unwrap_or(false)
}

pub fn thermal_kick_tokens() -> usize {
    std::env::var("SMALLTIDE_THERMAL_KICK_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(12)
}

pub fn thermal_kick_delta() -> f32 {
    std::env::var("SMALLTIDE_THERMAL_KICK_DELTA")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0)
        .unwrap_or(0.22)
}

/// Per-lane Adaptive Thermal-Kick state inside `<think>` / `[THINK]`.
#[derive(Default)]
pub struct ThermalKickState {
    pub think_window: Vec<u32>,
    pub kick_left: usize,
    pub kick_temp: f32,
    pub cooldown: usize,
    pub kick_count: u32,
}

impl ThermalKickState {
    pub fn reset_think(&mut self) {
        self.think_window.clear();
        self.kick_left = 0;
        self.cooldown = 0;
    }

    pub fn effective_temp(&self, in_think: bool, base_think_temp: f32, answer_temp: f32) -> f32 {
        if !in_think {
            return answer_temp;
        }
        if self.kick_left > 0 && base_think_temp > 1e-4 {
            self.kick_temp
        } else {
            base_think_temp
        }
    }

    /// Detects an exact 3x periodic motif (`p in 4..=128`) or a fuzzy 8-gram spiral inside think.
    pub fn detect_think_loop(window: &[u32]) -> Option<&'static str> {
        let n = window.len();
        let max_p = (n / 3).min(128);
        for p in 4..=max_p {
            let a = &window[n - p..n];
            let b = &window[n - 2 * p..n - p];
            if a == b && a == &window[n - 3 * p..n - 2 * p] {
                return Some("periodic");
            }
        }
        if n >= 256 {
            let tail_len = 48usize;
            let tail = &window[n - tail_len..n];
            let prior_start = n.saturating_sub(tail_len + 768);
            let prior = &window[prior_start..n - tail_len];
            if prior.len() >= 16 {
                let mut counts: std::collections::HashMap<[u32; 8], u16> =
                    std::collections::HashMap::with_capacity(prior.len().min(512));
                for gram in prior.windows(8) {
                    let key: [u32; 8] = gram.try_into().unwrap();
                    *counts.entry(key).or_insert(0) += 1;
                }
                let total = tail.len() - 7;
                let hits = tail
                    .windows(8)
                    .filter(|g| {
                        let key: [u32; 8] = (*g).try_into().unwrap();
                        counts.get(&key).copied().unwrap_or(0) >= 2
                    })
                    .count();
                if hits * 100 >= total * 65 {
                    return Some("8gram-spiral");
                }
            }
        }
        None
    }

    /// Advances state by one emitted token inside `<think>` / `[THINK]`.
    pub fn on_think_token(
        &mut self,
        tid: u32,
        base_think_temp: f32,
        enabled: bool,
        kick_len: usize,
        kick_delta: f32,
    ) -> Option<(&'static str, f32, u32)> {
        if self.think_window.len() >= 1024 {
            self.think_window.remove(0);
        }
        self.think_window.push(tid);
        if self.kick_left > 0 {
            self.kick_left -= 1;
            if self.kick_left == 0 {
                self.cooldown = 48;
            }
            return None;
        }
        if self.cooldown > 0 {
            self.cooldown -= 1;
            return None;
        }
        if !enabled || base_think_temp <= 1e-4 || self.think_window.len() < 12 {
            return None;
        }
        if self.think_window.len() % 8 != 0 {
            return None;
        }
        if let Some(reason) = Self::detect_think_loop(&self.think_window) {
            self.kick_count += 1;
            let escal = 0.05 * self.kick_count.saturating_sub(1).min(3) as f32;
            self.kick_temp = (base_think_temp + kick_delta + escal).clamp(base_think_temp, 0.98);
            self.kick_left = kick_len;
            return Some((reason, self.kick_temp, self.kick_count));
        }
        None
    }
}

// -----------------------------------------------------------------------------------------------
// OpenAI Request Parsing Helpers
// -----------------------------------------------------------------------------------------------

pub fn parse_thinking_controls(
    json: &serde_json::Value,
) -> (Option<bool>, Option<String>, bool) {
    let kwargs = json.get("chat_template_kwargs");
    let enable_thinking = json
        .get("enable_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("enable_thinking"))
                .and_then(|v| v.as_bool())
        });
    let reasoning_effort = json
        .get("reasoning_effort")
        .and_then(|v| v.as_str())
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("reasoning_effort"))
                .and_then(|v| v.as_str())
        })
        .or_else(|| {
            json.get("reasoning")
                .and_then(|r| r.get("effort"))
                .and_then(|v| v.as_str())
        })
        .map(|s| s.to_string());
    let preserve_thinking = json
        .get("preserve_thinking")
        .and_then(|v| v.as_bool())
        .or_else(|| {
            kwargs
                .and_then(|k| k.get("preserve_thinking"))
                .and_then(|v| v.as_bool())
        })
        .unwrap_or(true);
    (enable_thinking, reasoning_effort, preserve_thinking)
}

pub fn parse_stop_strings(json: &serde_json::Value) -> Vec<String> {
    match json.get("stop") {
        Some(serde_json::Value::String(s)) if !s.is_empty() => vec![s.clone()],
        Some(serde_json::Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_str().filter(|s| !s.is_empty()).map(str::to_string))
            .collect(),
        _ => Vec::new(),
    }
}

/// Parses OpenAI `tools` + `tool_choice` + `parallel_tool_calls`.
/// Returns `(effective_tools, forced_tool, require_tool, single_tool_call)`.
pub fn parse_tools_and_choice(
    json: &serde_json::Value,
) -> (Vec<serde_json::Value>, Option<String>, bool, bool) {
    let raw_tools: Vec<serde_json::Value> = json
        .get("tools")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    if raw_tools.is_empty() {
        return (Vec::new(), None, false, false);
    }
    let parallel = json
        .get("parallel_tool_calls")
        .and_then(|v| v.as_bool())
        .unwrap_or(true);
    match json.get("tool_choice") {
        Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("none") => {
            (Vec::new(), None, false, false)
        }
        Some(serde_json::Value::String(s)) if s.eq_ignore_ascii_case("required") => {
            (raw_tools, None, true, !parallel)
        }
        Some(serde_json::Value::Object(obj)) => {
            let name = obj
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(|v| v.as_str())
                .or_else(|| obj.get("name").and_then(|v| v.as_str()))
                .map(str::to_string);
            if let Some(fname) = name {
                let filtered: Vec<serde_json::Value> = raw_tools
                    .iter()
                    .filter(|t| {
                        t.get("function")
                            .and_then(|f| f.get("name"))
                            .or_else(|| t.get("name"))
                            .and_then(|v| v.as_str())
                            == Some(fname.as_str())
                    })
                    .cloned()
                    .collect();
                let eff = if filtered.is_empty() {
                    raw_tools
                } else {
                    filtered
                };
                (eff, Some(fname), true, true)
            } else {
                (raw_tools, None, false, !parallel)
            }
        }
        _ => (raw_tools, None, false, !parallel),
    }
}

pub fn parse_optional_temperature(
    json: &serde_json::Value,
    key: &str,
) -> Result<Option<f32>, String> {
    match json.get(key) {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && (0.0..=2.0).contains(&f) => Ok(Some(f as f32)),
            _ => Err(format!(
                "invalid `{key}`: expected a number in [0.0, 2.0] or null"
            )),
        },
    }
}

pub fn parse_optional_unit_f32(
    json: &serde_json::Value,
    key: &str,
) -> Result<Option<f32>, String> {
    let raw = json
        .get(key)
        .or_else(|| json.get("extra_body").and_then(|e| e.get(key)));
    match raw {
        None | Some(serde_json::Value::Null) => Ok(None),
        Some(v) => match v.as_f64() {
            Some(f) if f.is_finite() && (0.0..=1.0).contains(&f) => Ok(Some(f as f32)),
            _ => Err(format!(
                "invalid `{key}`: expected a number in [0.0, 1.0] or null"
            )),
        },
    }
}

pub fn parse_reasoning_budget(json: &serde_json::Value) -> Option<usize> {
    let kwargs = json.get("chat_template_kwargs");
    let extract = |obj: &serde_json::Value| {
        obj.get("reasoning_budget")
            .or_else(|| obj.get("thinking_budget"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize)
    };
    extract(json)
        .or_else(|| kwargs.and_then(extract))
        .or_else(|| {
            std::env::var("SMALLTIDE_REASONING_BUDGET")
                .ok()
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
}

fn effective_default_sampling(base: DefaultSampling) -> DefaultSampling {
    let max_tokens = std::env::var("SMALLTIDE_MAX_TOKENS")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(base.max_tokens);
    let temperature = std::env::var("SMALLTIDE_TEMPERATURE")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(base.temperature);
    let thinking_temperature = std::env::var("SMALLTIDE_THINKING_TEMPERATURE")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v >= 0.0)
        .unwrap_or(base.thinking_temperature);
    let min_p = std::env::var("SMALLTIDE_MIN_P")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && (0.0..=1.0).contains(v))
        .unwrap_or(base.min_p);
    let top_p = std::env::var("SMALLTIDE_TOP_P")
        .ok()
        .and_then(|v| v.trim().parse::<f32>().ok())
        .filter(|v| v.is_finite() && *v > 0.0 && *v <= 1.0)
        .unwrap_or(base.top_p);
    let top_k = std::env::var("SMALLTIDE_TOP_K")
        .ok()
        .and_then(|v| v.trim().parse::<usize>().ok())
        .unwrap_or(base.top_k);
    DefaultSampling {
        max_tokens,
        temperature,
        thinking_temperature,
        top_p,
        top_k,
        min_p,
        repetition_penalty: base.repetition_penalty,
    }
}

fn extract_image_bytes(part: &serde_json::Value) -> Result<Vec<u8>, String> {
    if let Some(u) = part.get("image_url").and_then(|v| {
        v.as_str()
            .or_else(|| v.get("url").and_then(|x| x.as_str()))
    }) {
        return load_image_url(u);
    }
    if let Some(u) = part
        .get("url")
        .or_else(|| part.get("image"))
        .and_then(|v| v.as_str())
    {
        return load_image_url(u);
    }
    if let Some(src) = part.get("source") {
        if let Some(data) = src.get("data").and_then(|v| v.as_str()) {
            return crate::image::b64(data);
        }
        if let Some(u) = src.get("url").and_then(|v| v.as_str()) {
            return load_image_url(u);
        }
    }
    Err("image part missing image_url / data".into())
}

fn extract_reasoning_text(val: &serde_json::Value) -> Option<String> {
    match val {
        serde_json::Value::Null => None,
        serde_json::Value::String(s) => Some(s.clone()),
        serde_json::Value::Array(items) => {
            let mut out = String::new();
            for item in items {
                if let Some(s) = item.as_str() {
                    out.push_str(s);
                } else if let Some(s) = item.get("text").and_then(|v| v.as_str()) {
                    out.push_str(s);
                } else {
                    out.push_str(&item.to_string());
                }
            }
            Some(out)
        }
        other => Some(other.to_string()),
    }
}

pub fn parse_messages_and_images<F: ChatFormatter>(
    json: &serde_json::Value,
    formatter: &F,
    vision_enabled: bool,
    vision_max_tokens: usize,
) -> Result<(Vec<ChatMessage>, Vec<F::Image>), String> {
    let mut messages = Vec::new();
    let mut images = Vec::new();
    let Some(arr) = json.get("messages").and_then(|v| v.as_array()) else {
        return Ok((messages, images));
    };
    for m in arr {
        let role = m
            .get("role")
            .and_then(|v| v.as_str())
            .unwrap_or("user")
            .to_string();
        let reasoning_content = m
            .get("reasoning_content")
            .or_else(|| m.get("reasoning"))
            .and_then(extract_reasoning_text);
        let tool_call_id = m
            .get("tool_call_id")
            .or_else(|| m.get("id"))
            .and_then(|v| match v {
                serde_json::Value::String(s) => Some(s.clone()),
                serde_json::Value::Null => None,
                other => Some(other.to_string()),
            });
        let mut tool_calls = Vec::new();
        if let Some(tcs) = m.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in tcs {
                let id = tc.get("id").and_then(|v| match v {
                    serde_json::Value::String(s) => Some(s.clone()),
                    serde_json::Value::Null => None,
                    other => Some(other.to_string()),
                });
                let (name, arguments) = if let Some(f) = tc.get("function") {
                    (
                        f.get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        f.get("arguments")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null),
                    )
                } else {
                    (
                        tc.get("name")
                            .and_then(|v| v.as_str())
                            .unwrap_or("")
                            .to_string(),
                        tc.get("arguments")
                            .cloned()
                            .unwrap_or(serde_json::Value::Null),
                    )
                };
                if !name.is_empty() {
                    tool_calls.push(ToolCallInput {
                        id,
                        name,
                        arguments,
                    });
                }
            }
        }
        match m.get("content") {
            Some(serde_json::Value::String(s)) => {
                messages.push(ChatMessage {
                    role,
                    content: s.clone(),
                    parts: Vec::new(),
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
            Some(serde_json::Value::Array(items)) => {
                let mut parts = Vec::with_capacity(items.len());
                for item in items {
                    if let Some(s) = item.as_str() {
                        parts.push(ContentPart::Text(s.to_string()));
                        continue;
                    }
                    let ty = item.get("type").and_then(|v| v.as_str()).unwrap_or("");
                    match ty {
                        "text" | "input_text" => {
                            let s = item
                                .get("text")
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            parts.push(ContentPart::Text(s));
                        }
                        "thinking" | "reasoning" => {
                            let s = item
                                .get("thinking")
                                .or_else(|| item.get("text"))
                                .and_then(|v| v.as_str())
                                .unwrap_or("")
                                .to_string();
                            parts.push(ContentPart::Thinking(s));
                        }
                        "image_url" | "image" | "input_image" => {
                            if !vision_enabled {
                                return Err("vision is disabled on this server".into());
                            }
                            let bytes = extract_image_bytes(item)?;
                            let prep = formatter.prepare_image(&bytes, vision_max_tokens)?;
                            images.push(prep);
                            parts.push(ContentPart::Image);
                        }
                        _ => {
                            if let Some(s) = item.get("text").and_then(|v| v.as_str()) {
                                parts.push(ContentPart::Text(s.to_string()));
                            }
                        }
                    }
                }
                messages.push(ChatMessage {
                    role,
                    content: String::new(),
                    parts,
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
            Some(serde_json::Value::Null) | None => {
                messages.push(ChatMessage {
                    role,
                    content: String::new(),
                    parts: Vec::new(),
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
            Some(other) => {
                messages.push(ChatMessage {
                    role,
                    content: other.to_string(),
                    parts: Vec::new(),
                    reasoning_content,
                    tool_calls,
                    tool_call_id,
                });
            }
        }
    }
    Ok((messages, images))
}

// -----------------------------------------------------------------------------------------------
// Server Messaging, Scheduler State & HTTP Handlers
// -----------------------------------------------------------------------------------------------

#[derive(Debug)]
enum TokEvent {
    PrefillDone {
        prompt_tokens: usize,
        cached_tokens: usize,
        prompt_ms: f64,
    },
    PromptLogprobs(Vec<Option<f32>>),
    GenLogprob(f32),
    Token(u32),
    /// Periodic liveness ping emitted during long prefills or every 64 decoded tokens so dropped
    /// TCP peers abort immediately instead of running until `max_tokens`.
    Heartbeat,
    Done {
        prompt_tokens: usize,
        cached_tokens: usize,
        completion_tokens: usize,
        prompt_ms: f64,
        predicted_ms: f64,
        draft_n: u64,
        draft_n_accepted: u64,
        finish_reason: &'static str,
    },
    Error(String),
}

enum ServerMsg<Img> {
    Job(ChatJob<Img>),
    ExpertMap {
        ask: crate::expert_map::Ask,
        include_text: bool,
        reply: mpsc::Sender<String>,
    },
    TideConfig {
        req: serde_json::Value,
        reply: mpsc::Sender<String>,
    },
    ReloadOverlay {
        overlay: Option<String>,
        reply: mpsc::Sender<String>,
    },
    HostJob {
        body: String,
        reply: mpsc::Sender<String>,
    },
}

struct ChatJob<Img> {
    prompt_ids: Vec<u32>,
    images: Vec<(usize, Img)>,
    checkpoint_cuts: Vec<usize>,
    max_tokens: usize,
    max_tokens_from_client: bool,
    temperature: f32,
    thinking_temperature: f32,
    reasoning_budget: Option<usize>,
    started_in_think: bool,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    repetition_penalty: f32,
    cache_prompt: bool,
    cache_salt: Option<String>,
    ignore_eos: bool,
    want_prompt_logprobs: bool,
    rng: u64,
    tx: mpsc::Sender<TokEvent>,
    submitted_at: Instant,
}

enum LanePhase {
    Prefill {
        off: usize,
        cached_tokens: usize,
        exact_logits: Option<Vec<f32>>,
        chunk_count: usize,
    },
    Decode {
        cur: u32,
        generated: usize,
        cached_tokens: usize,
        pf_ms: f64,
        t_dec: Instant,
        spec_drafted0: u64,
        spec_accepted0: u64,
        recent_tokens: Vec<u32>,
        in_think: bool,
        think_tokens: usize,
        thermal: ThermalKickState,
    },
}

struct ActiveJob<Img> {
    job: ChatJob<Img>,
    phase: LanePhase,
}

#[derive(Default)]
struct PrefixStats {
    live_hits: u64,
    park_hits: u64,
    misses: u64,
    cached_tokens_total: u64,
}

const CORS_HEADERS: &str = "Access-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n";

struct RequestSampling {
    max_tokens: usize,
    max_tokens_from_client: bool,
    temperature: f32,
    thinking_temperature: f32,
    reasoning_budget: Option<usize>,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    repetition_penalty: f32,
    cache_prompt: bool,
    cache_salt: Option<String>,
    ignore_eos: bool,
    stop_strings: Vec<String>,
    is_stream: bool,
    created: u64,
    rng: u64,
}

fn parse_bool_extra(json: &serde_json::Value, key: &str, default: bool) -> bool {
    json.get(key)
        .or_else(|| json.get("extra_body").and_then(|e| e.get(key)))
        .and_then(|v| v.as_bool())
        .unwrap_or(default)
}

fn parse_cache_salt(json: &serde_json::Value) -> Option<String> {
    json.get("cache_salt")
        .or_else(|| json.get("extra_body").and_then(|e| e.get("cache_salt")))
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn parse_logprobs_param(
    json: &serde_json::Value,
    key: &str,
    allow_zero: bool,
) -> Option<usize> {
    match json.get(key) {
        Some(serde_json::Value::Number(n)) => n
            .as_u64()
            .map(|v| v as usize)
            .filter(|&v| allow_zero || v > 0),
        Some(serde_json::Value::Bool(true)) => Some(if allow_zero { 0 } else { 1 }),
        _ => None,
    }
}

fn resolve_resp_model<'a>(json: &'a serde_json::Value, model_id: &'a str) -> &'a str {
    json.get("model")
        .and_then(|v| v.as_str())
        .filter(|s| !s.is_empty())
        .unwrap_or(model_id)
}

fn encode_prompt_text<F: ChatFormatter>(
    tok: &BpeTokenizer,
    formatter: &F,
    s: &str,
    add_special_tokens: bool,
) -> Vec<u32> {
    if add_special_tokens {
        let mut ids = tok.encode(s);
        if let Some(bos) = formatter.bos_token_id() {
            if ids.first() != Some(&bos) {
                ids.insert(0, bos);
            }
        }
        ids
    } else {
        tok.encode_ordinary(s)
    }
}

/// Parses `prompt` for `POST /v1/completions`:
/// - string -> encoded honoring `add_special_tokens` (and `formatter.bos_token_id()` when `true`)
/// - integer array -> validated `< tok.vocab_size()` and used verbatim without prepending BOS
/// - string array -> legacy first-string behavior
fn parse_completion_prompt<F: ChatFormatter>(
    json: &serde_json::Value,
    tok: &BpeTokenizer,
    formatter: &F,
    add_special_tokens: bool,
) -> Result<(Vec<u32>, Option<String>), String> {
    match json.get("prompt") {
        Some(serde_json::Value::String(s)) => {
            let ids = encode_prompt_text(tok, formatter, s, add_special_tokens);
            Ok((ids, Some(s.clone())))
        }
        Some(serde_json::Value::Array(arr)) => {
            if arr.is_empty() {
                return Ok((Vec::new(), Some(String::new())));
            }
            if arr[0].is_number() {
                let vocab = tok.vocab_size() as u64;
                let mut ids = Vec::with_capacity(arr.len());
                for (i, v) in arr.iter().enumerate() {
                    let Some(id) = v.as_u64() else {
                        return Err(bad_param_json(
                            &format!("invalid token ID at prompt[{i}]: expected non-negative integer"),
                            "prompt",
                        ));
                    };
                    if id >= vocab {
                        return Err(bad_param_json(
                            &format!("token ID {id} at prompt[{i}] exceeds vocab_size {vocab}"),
                            "prompt",
                        ));
                    }
                    ids.push(id as u32);
                }
                Ok((ids, None))
            } else if arr[0].is_string() {
                let s = arr[0].as_str().unwrap_or("").to_string();
                let ids = encode_prompt_text(tok, formatter, &s, add_special_tokens);
                Ok((ids, Some(s)))
            } else {
                Err(bad_param_json(
                    "invalid `prompt` array: expected integers or strings",
                    "prompt",
                ))
            }
        }
        _ => Ok((Vec::new(), None)),
    }
}

fn log_softmax_f32(logits: &[f32], target_idx: usize) -> f32 {
    let mut max_v = f64::NEG_INFINITY;
    for &x in logits {
        let xd = x as f64;
        if xd > max_v {
            max_v = xd;
        }
    }
    let mut sum_exp = 0.0f64;
    for &x in logits {
        sum_exp += ((x as f64) - max_v).exp();
    }
    let lse = max_v + sum_exp.ln();
    ((logits[target_idx] as f64) - lse) as f32
}

fn build_completion_logprobs_json(
    tok: &BpeTokenizer,
    prompt_ids: &[u32],
    prompt_lps: Option<&[Option<f32>]>,
    gen_tids: &[u32],
    gen_lps: &[f32],
    echo: bool,
) -> serde_json::Value {
    let mut tokens_out: Vec<serde_json::Value> = Vec::new();
    let mut token_lps_out: Vec<serde_json::Value> = Vec::new();
    let mut offsets_out: Vec<usize> = Vec::new();
    let mut top_lps_out: Vec<serde_json::Value> = Vec::new();
    let mut offset = 0usize;

    let mut push_tok = |tid: u32, lp_opt: Option<f32>| {
        let piece = String::from_utf8_lossy(tok.token_bytes(tid)).into_owned();
        offsets_out.push(offset);
        offset += piece.len();
        tokens_out.push(serde_json::Value::String(piece.clone()));
        match lp_opt {
            Some(lp) => {
                token_lps_out.push(serde_json::json!(lp));
                let mut m = serde_json::Map::new();
                m.insert(piece, serde_json::json!(lp));
                top_lps_out.push(serde_json::Value::Object(m));
            }
            None => {
                token_lps_out.push(serde_json::Value::Null);
                top_lps_out.push(serde_json::Value::Null);
            }
        }
    };

    if echo {
        for (i, &tid) in prompt_ids.iter().enumerate() {
            let lp_opt = prompt_lps.and_then(|s| s.get(i).copied().flatten());
            push_tok(tid, lp_opt);
        }
    }
    for (i, &tid) in gen_tids.iter().enumerate() {
        let lp_opt = gen_lps.get(i).copied();
        push_tok(tid, lp_opt);
    }

    serde_json::json!({
        "tokens": tokens_out,
        "token_logprobs": token_lps_out,
        "text_offset": offsets_out,
        "top_logprobs": top_lps_out,
    })
}

/// Builds `choices[0].prompt_logprobs` matching SparkModelBench/vLLM: element 0 is `null` and
/// every element `i >= 1` is a SINGLE-ENTRY object `{"<token_id>": {"logprob": lp, "rank": 1, "decoded_token": s}}`.
fn build_prompt_logprobs_json(
    tok: &BpeTokenizer,
    prompt_ids: &[u32],
    prompt_lps: &[Option<f32>],
) -> serde_json::Value {
    let mut out = Vec::with_capacity(prompt_ids.len());
    for (i, &tid) in prompt_ids.iter().enumerate() {
        if i == 0 {
            out.push(serde_json::Value::Null);
            continue;
        }
        match prompt_lps.get(i).copied().flatten() {
            Some(lp) => {
                let mut obj = serde_json::Map::new();
                let decoded_tok = String::from_utf8_lossy(tok.token_bytes(tid)).into_owned();
                obj.insert(
                    tid.to_string(),
                    serde_json::json!({
                        "logprob": lp,
                        "rank": 1,
                        "decoded_token": decoded_tok,
                    }),
                );
                out.push(serde_json::Value::Object(obj));
            }
            None => out.push(serde_json::Value::Null),
        }
    }
    serde_json::Value::Array(out)
}

fn bad_param_json(msg: &str, param: &str) -> String {
    serde_json::json!({
        "error": { "message": msg, "type": "invalid_request_error", "param": param }
    })
    .to_string()
}

fn parse_request_sampling(
    json: &serde_json::Value,
    defaults: DefaultSampling,
    use_default_think_temp: bool,
) -> Result<RequestSampling, String> {
    let raw_max_tokens = json
        .get("max_completion_tokens")
        .or_else(|| json.get("max_tokens"))
        .and_then(|v| v.as_u64())
        .map(|v| v as usize);
    let max_tokens = raw_max_tokens.unwrap_or_else(|| defaults.max_tokens.max(1));
    let client_temp =
        parse_optional_temperature(json, "temperature").map_err(|m| bad_param_json(&m, "temperature"))?;
    let client_think_temp = parse_optional_temperature(json, "thinking_temperature")
        .map_err(|m| bad_param_json(&m, "thinking_temperature"))?;
    let client_min_p =
        parse_optional_unit_f32(json, "min_p").map_err(|m| bad_param_json(&m, "min_p"))?;
    let temperature = client_temp.unwrap_or(defaults.temperature);
    let thinking_temperature = match client_think_temp {
        Some(t) => t,
        None if use_default_think_temp => client_temp.unwrap_or(defaults.thinking_temperature),
        None => temperature,
    };
    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let rng = json
        .get("seed")
        .and_then(|v| v.as_u64())
        .unwrap_or_else(|| {
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0xCAFE_BABE)
        })
        ^ 0x9E37_79B9_7F4A_7C15;
    Ok(RequestSampling {
        max_tokens,
        max_tokens_from_client: raw_max_tokens.is_some(),
        temperature,
        thinking_temperature,
        reasoning_budget: parse_reasoning_budget(json),
        top_p: json
            .get("top_p")
            .and_then(|v| v.as_f64())
            .unwrap_or(defaults.top_p as f64) as f32,
        top_k: json
            .get("top_k")
            .and_then(|v| v.as_u64())
            .unwrap_or(defaults.top_k as u64) as usize,
        min_p: client_min_p.unwrap_or(defaults.min_p),
        repetition_penalty: json
            .get("repetition_penalty")
            .and_then(|v| v.as_f64())
            .unwrap_or(defaults.repetition_penalty as f64) as f32,
        cache_prompt: json
            .get("cache_prompt")
            .and_then(|v| v.as_bool())
            .unwrap_or(true),
        cache_salt: parse_cache_salt(json),
        ignore_eos: parse_bool_extra(json, "ignore_eos", false),
        stop_strings: parse_stop_strings(json),
        is_stream: json.get("stream").and_then(|v| v.as_bool()).unwrap_or(false),
        created,
        rng,
    })
}

fn validate_prompt_len(
    stream: &mut TcpStream,
    prompt_len: usize,
    max_seq: usize,
    engine_tag: &str,
    param_name: &str,
) -> bool {
    if prompt_len == 0 {
        let payload = serde_json::json!({
            "error": {
                "message": "empty prompt",
                "type": "invalid_request_error",
                "param": param_name,
                "code": "invalid_request_error"
            }
        })
        .to_string();
        write_http_json(stream, "400 Bad Request", &payload);
        return false;
    }
    if prompt_len + 2 > max_seq {
        let msg = format!(
            "This model's maximum context length is {max_seq} tokens. However, your {param_name} resulted in {prompt_len} tokens. Please reduce the length of the {param_name}."
        );
        eprintln!(
            "[{engine_tag}-server] rejected (400 context_length_exceeded): prompt={prompt_len} > max_seq={max_seq}"
        );
        let payload = serde_json::json!({
            "error": {
                "message": msg,
                "type": "invalid_request_error",
                "param": param_name,
                "code": "context_length_exceeded"
            }
        })
        .to_string();
        write_http_json(stream, "400 Bad Request", &payload);
        return false;
    }
    true
}

fn write_http_json(stream: &mut TcpStream, status: &str, payload: &str) {
    let resp = format!(
        "HTTP/1.1 {status}\r\n{CORS_HEADERS}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        payload.len(),
        payload
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Both);
}

fn write_http_html(stream: &mut TcpStream, html: &str) {
    let resp = format!(
        "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/html; charset=utf-8\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
        html.len(),
        html
    );
    let _ = stream.write_all(resp.as_bytes());
    let _ = stream.flush();
    let _ = stream.shutdown(Shutdown::Both);
}

#[allow(clippy::too_many_arguments)]
fn handle_http_client<F: ChatFormatter>(
    mut stream: TcpStream,
    tok: Arc<BpeTokenizer>,
    formatter: Arc<F>,
    msg_tx: mpsc::Sender<ServerMsg<F::Image>>,
    stats_json: Arc<Mutex<String>>,
    vision_enabled: bool,
    vision_max_tokens: usize,
    max_seq: usize,
) {
    let is_loopback = stream
        .peer_addr()
        .map(|a| a.ip().is_loopback())
        .unwrap_or(false);
    let Ok(cloned) = stream.try_clone() else {
        return;
    };
    let mut reader = BufReader::new(cloned);
    let mut req_line = String::new();
    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
        return;
    }
    let mut content_len = 0usize;
    loop {
        let mut line = String::new();
        if reader.read_line(&mut line).unwrap_or(0) == 0 || line == "\r\n" || line == "\n" {
            break;
        }
        if let Some(v) = line.to_ascii_lowercase().strip_prefix("content-length:") {
            content_len = v.trim().parse().unwrap_or(0);
        }
    }
    let mut body = vec![0u8; content_len];
    if content_len > 0 && reader.read_exact(&mut body).is_err() {
        return;
    }

    let mut req_parts = req_line.split_whitespace();
    let method = req_parts.next().unwrap_or("");
    let raw_target = req_parts.next().unwrap_or("");
    let (path, query) = raw_target.split_once('?').unwrap_or((raw_target, ""));

    let model_id = formatter.model_id();
    let id_prefix = formatter.id_prefix();
    let engine_tag = formatter.engine_tag();
    let defaults = effective_default_sampling(formatter.default_sampling());

    if method == "OPTIONS" {
        let resp = format!(
            "HTTP/1.1 204 No Content\r\n{CORS_HEADERS}Access-Control-Max-Age: 86400\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
        );
        let _ = stream.write_all(resp.as_bytes());
        let _ = stream.flush();
        let _ = stream.shutdown(Shutdown::Both);
        return;
    }

    if method == "GET" && path == "/health" {
        let payload = serde_json::json!({
            "status": "ok",
            "model": model_id,
        })
        .to_string();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }
    if method == "GET" && path == "/v1/models" {
        let payload = serde_json::json!({
            "object": "list",
            "data": [{
                "id": model_id,
                "object": "model",
                "max_model_len": max_seq,
                "context_length": max_seq,
            }]
        })
        .to_string();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }
    if method == "GET" && (path == "/chat" || path == "/") {
        write_http_html(&mut stream, crate::expert_map::CHAT_PAGE);
        return;
    }
    if method == "GET" && path == "/expert-map" {
        write_http_html(&mut stream, crate::expert_map::PAGE);
        return;
    }
    if method == "GET" && path == "/v1/expert-map" {
        let ask = crate::expert_map::Ask::parse(query);
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::ExpertMap {
                ask,
                include_text: is_loopback,
                reply: tx,
            })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv_timeout(Duration::from_secs(10)) {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => {
                write_http_json(&mut stream, "504 Gateway Timeout", r#"{"error":"expert-map timeout"}"#)
            }
        }
        return;
    }
    if method == "GET" && path == "/v1/tide/stats" {
        let payload = stats_json.lock().unwrap().clone();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }
    if method == "POST" && path == "/v1/tide/config" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::TideConfig {
                req: json,
                reply: tx,
            })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv_timeout(Duration::from_secs(30)) {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => {
                write_http_json(&mut stream, "504 Gateway Timeout", r#"{"error":"config timeout"}"#)
            }
        }
        return;
    }
    if method == "POST" && path == "/v1/overlay/reload" {
        let overlay = if body.is_empty() {
            Some("auto".to_string())
        } else {
            let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
                write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
                return;
            };
            match json.get("overlay_path").or_else(|| json.get("overlay")) {
                None => Some("auto".to_string()),
                Some(serde_json::Value::Null) => None,
                Some(v) => v.as_str().map(|s| s.to_string()),
            }
        };
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::ReloadOverlay {
                overlay,
                reply: tx,
            })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv_timeout(Duration::from_secs(120)) {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => write_http_json(
                &mut stream,
                "504 Gateway Timeout",
                r#"{"error":"overlay reload timeout"}"#,
            ),
        }
        return;
    }
    if path == "/v1/host/job" && (method == "POST" || method == "GET") {
        let body_s = if method == "GET" {
            r#"{"probe":true}"#.to_string()
        } else {
            String::from_utf8_lossy(&body).into_owned()
        };
        let (tx, rx) = mpsc::channel::<String>();
        if msg_tx
            .send(ServerMsg::HostJob {
                body: body_s,
                reply: tx,
            })
            .is_err()
        {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        match rx.recv() {
            Ok(payload) => write_http_json(&mut stream, "200 OK", &payload),
            Err(_) => write_http_json(
                &mut stream,
                "500 Internal Server Error",
                r#"{"ok":false,"error":"host job aborted"}"#,
            ),
        }
        return;
    }
    if method == "POST" && path == "/v1/debug/prompt" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let (messages, raw_images) =
            match parse_messages_and_images(&json, formatter.as_ref(), vision_enabled, vision_max_tokens) {
                Ok(v) => v,
                Err(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "400 Bad Request", &payload);
                    return;
                }
            };
        let (enable_thinking, reasoning_effort, preserve_thinking) = parse_thinking_controls(&json);
        let (tools, forced_tool, require_tool, _) = parse_tools_and_choice(&json);
        let opts = ChatEncodeOptions {
            enable_thinking,
            reasoning_effort: reasoning_effort.as_deref(),
            preserve_thinking,
            tools: &tools,
            forced_tool: forced_tool.as_deref(),
            require_tool,
            response_format: json.get("response_format"),
            raw_body: Some(&body),
        };
        let enc = match formatter.encode_chat(&tok, &messages, &opts) {
            Ok(v) => v,
            Err(e) => {
                let payload = serde_json::json!({"error": e}).to_string();
                write_http_json(&mut stream, "400 Bad Request", &payload);
                return;
            }
        };
        let (prompt_ids, _) = match formatter.expand_images(enc.token_ids, raw_images) {
            Ok(v) => v,
            Err(e) => {
                let payload = serde_json::json!({"error": e}).to_string();
                write_http_json(&mut stream, "400 Bad Request", &payload);
                return;
            }
        };
        let payload = serde_json::json!({"prompt_tokens": prompt_ids.len()}).to_string();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }

    // ---- POST /tokenize ----
    if method == "POST" && path == "/tokenize" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let add_special_tokens = json
            .get("add_special_tokens")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let ids = if let Some(s) = json.get("prompt").and_then(|v| v.as_str()) {
            encode_prompt_text(&tok, formatter.as_ref(), s, add_special_tokens)
        } else if json.get("messages").is_some_and(|v| v.is_array()) {
            let (messages, raw_images) = match parse_messages_and_images(
                &json,
                formatter.as_ref(),
                vision_enabled,
                vision_max_tokens,
            ) {
                Ok(v) => v,
                Err(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "400 Bad Request", &payload);
                    return;
                }
            };
            let (enable_thinking, reasoning_effort, preserve_thinking) =
                parse_thinking_controls(&json);
            let (tools, forced_tool, require_tool, _) = parse_tools_and_choice(&json);
            let opts = ChatEncodeOptions {
                enable_thinking,
                reasoning_effort: reasoning_effort.as_deref(),
                preserve_thinking,
                tools: &tools,
                forced_tool: forced_tool.as_deref(),
                require_tool,
                response_format: json.get("response_format"),
                raw_body: Some(&body),
            };
            let enc = match formatter.encode_chat(&tok, &messages, &opts) {
                Ok(v) => v,
                Err(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "400 Bad Request", &payload);
                    return;
                }
            };
            match formatter.expand_images(enc.token_ids, raw_images) {
                Ok((ids, _)) => ids,
                Err(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "400 Bad Request", &payload);
                    return;
                }
            }
        } else {
            let payload = bad_param_json("expected `prompt` string or `messages` array", "prompt");
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        };
        let payload = serde_json::json!({
            "tokens": ids,
            "count": ids.len(),
            "max_model_len": max_seq,
        })
        .to_string();
        write_http_json(&mut stream, "200 OK", &payload);
        return;
    }

    // ---- POST /v1/completions ----
    if method == "POST" && path == "/v1/completions" {
        let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
            write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
            return;
        };
        let resp_model = resolve_resp_model(&json, model_id);
        let add_special_tokens = json
            .get("add_special_tokens")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);
        let echo = json.get("echo").and_then(|v| v.as_bool()).unwrap_or(false);
        let req_logprobs = parse_logprobs_param(&json, "logprobs", false);
        let req_prompt_logprobs = parse_logprobs_param(&json, "prompt_logprobs", true);
        let want_prompt_logprobs = (echo && req_logprobs.is_some()) || req_prompt_logprobs.is_some();

        let (prompt_ids, orig_prompt_str) =
            match parse_completion_prompt(&json, &tok, formatter.as_ref(), add_special_tokens) {
                Ok(v) => v,
                Err(payload) => {
                    write_http_json(&mut stream, "400 Bad Request", &payload);
                    return;
                }
            };
        let samp = match parse_request_sampling(&json, defaults, false) {
            Ok(s) => s,
            Err(payload) => {
                write_http_json(&mut stream, "400 Bad Request", &payload);
                return;
            }
        };
        let started_in_think = if samp.reasoning_budget.is_some()
            || (samp.thinking_temperature - samp.temperature).abs() > 1e-6
        {
            formatter.detect_prompt_in_think(&prompt_ids)
        } else {
            false
        };
        if !validate_prompt_len(&mut stream, prompt_ids.len(), max_seq, engine_tag, "prompt") {
            return;
        }
        let created = samp.created;
        let is_stream = samp.is_stream;
        let prompt_ids_for_resp = if echo || req_prompt_logprobs.is_some() {
            prompt_ids.clone()
        } else {
            Vec::new()
        };

        let (ev_tx, ev_rx) = mpsc::channel::<TokEvent>();
        let job = ChatJob {
            prompt_ids,
            images: Vec::new(),
            checkpoint_cuts: Vec::new(),
            max_tokens: samp.max_tokens,
            max_tokens_from_client: samp.max_tokens_from_client,
            temperature: samp.temperature,
            thinking_temperature: samp.thinking_temperature,
            reasoning_budget: samp.reasoning_budget,
            started_in_think,
            top_p: samp.top_p,
            top_k: samp.top_k,
            min_p: samp.min_p,
            repetition_penalty: samp.repetition_penalty,
            cache_prompt: samp.cache_prompt && !want_prompt_logprobs,
            cache_salt: samp.cache_salt,
            ignore_eos: samp.ignore_eos,
            want_prompt_logprobs,
            rng: samp.rng,
            tx: ev_tx,
            submitted_at: Instant::now(),
        };
        if msg_tx.send(ServerMsg::Job(job)).is_err() {
            write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
            return;
        }
        let cmpl_id = format!("cmpl-{id_prefix}");
        let mut utf8 = Utf8Stream::default();
        let mut stopper = StopMatcher::new(samp.stop_strings);
        if is_stream {
            let hdr = format!(
                "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
            );
            if stream.write_all(hdr.as_bytes()).is_err() {
                return;
            }
            let mut prompt_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut completion_tokens = 0usize;
            let mut prompt_ms = 0.0f64;
            let mut predicted_ms = 0.0f64;
            let mut draft_n = 0u64;
            let mut draft_n_accepted = 0u64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason = "stop";
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    TokEvent::PrefillDone {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        prompt_ms: pm,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        prompt_ms = pm;
                    }
                    TokEvent::PromptLogprobs(_) | TokEvent::GenLogprob(_) => {}
                    TokEvent::Heartbeat => {
                        if write!(stream, ": keepalive\n\n").is_err() || stream.flush().is_err() {
                            return;
                        }
                    }
                    TokEvent::Token(tid) => {
                        if t_first_tok.is_none() {
                            t_first_tok = Some(Instant::now());
                        }
                        completion_tokens += 1;
                        let piece = utf8.push(tok.token_bytes(tid));
                        if !piece.is_empty() {
                            let (out, stopped) = stopper.push(&piece);
                            if !out.is_empty() {
                                let chunk = serde_json::json!({
                                    "id": cmpl_id,
                                    "object": "text_completion",
                                    "created": created,
                                    "model": resp_model,
                                    "choices": [{"index": 0, "text": out, "finish_reason": null}]
                                });
                                if write!(stream, "data: {}\n\n", chunk).is_err()
                                    || stream.flush().is_err()
                                {
                                    return;
                                }
                            }
                            if stopped {
                                if let Some(t0) = t_first_tok {
                                    predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                finish_reason = "stop";
                                break;
                            }
                        }
                    }
                    TokEvent::Done {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        completion_tokens: comp,
                        prompt_ms: pm,
                        predicted_ms: dm,
                        draft_n: dn,
                        draft_n_accepted: da,
                        finish_reason: fr,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        completion_tokens = comp;
                        prompt_ms = pm;
                        predicted_ms = dm;
                        draft_n = dn;
                        draft_n_accepted = da;
                        finish_reason = fr;
                        let tail = utf8.finish();
                        let (out1, stopped) = stopper.push(&tail);
                        let mut rem = out1;
                        if !stopped {
                            rem.push_str(&stopper.finish());
                        }
                        if !rem.is_empty() {
                            let chunk = serde_json::json!({
                                "id": cmpl_id,
                                "object": "text_completion",
                                "created": created,
                                "model": resp_model,
                                "choices": [{"index": 0, "text": rem, "finish_reason": null}]
                            });
                            let _ = write!(stream, "data: {}\n\n", chunk);
                        }
                        break;
                    }
                    TokEvent::Error(_) => {
                        let _ = stream.shutdown(Shutdown::Both);
                        return;
                    }
                }
            }
            let timings = crate::server::build_timings_json(
                prompt_tokens,
                cached_tokens,
                prompt_ms,
                completion_tokens,
                completion_tokens.saturating_sub(1),
                predicted_ms,
                draft_n,
                draft_n_accepted,
                None,
            );
            let done = serde_json::json!({
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": resp_model,
                "choices": [{"index": 0, "text": "", "finish_reason": finish_reason}],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "timings": timings,
            });
            let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", done);
            let _ = stream.flush();
            let _ = stream.shutdown(Shutdown::Both);
        } else {
            let mut text = String::new();
            let mut prompt_tokens = 0usize;
            let mut cached_tokens = 0usize;
            let mut completion_tokens = 0usize;
            let mut prompt_ms = 0.0f64;
            let mut predicted_ms = 0.0f64;
            let mut draft_n = 0u64;
            let mut draft_n_accepted = 0u64;
            let mut t_first_tok: Option<Instant> = None;
            let mut finish_reason = "stop";
            let mut prompt_lps_opt: Option<Vec<Option<f32>>> = None;
            let mut gen_tids: Vec<u32> = Vec::new();
            let mut gen_lps: Vec<f32> = Vec::new();
            while let Ok(ev) = ev_rx.recv() {
                match ev {
                    TokEvent::PrefillDone {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        prompt_ms: pm,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        prompt_ms = pm;
                    }
                    TokEvent::PromptLogprobs(plps) => {
                        prompt_lps_opt = Some(plps);
                    }
                    TokEvent::GenLogprob(lp) => {
                        gen_lps.push(lp);
                    }
                    TokEvent::Heartbeat => {
                        if peer_disconnected(&stream) {
                            return;
                        }
                    }
                    TokEvent::Token(tid) => {
                        if t_first_tok.is_none() {
                            t_first_tok = Some(Instant::now());
                        }
                        completion_tokens += 1;
                        if req_logprobs.is_some() {
                            gen_tids.push(tid);
                        }
                        let piece = utf8.push(tok.token_bytes(tid));
                        if !piece.is_empty() {
                            let (out, stopped) = stopper.push(&piece);
                            text.push_str(&out);
                            if stopped {
                                if let Some(t0) = t_first_tok {
                                    predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                finish_reason = "stop";
                                break;
                            }
                        }
                    }
                    TokEvent::Done {
                        prompt_tokens: pt,
                        cached_tokens: ct,
                        completion_tokens: comp,
                        prompt_ms: pm,
                        predicted_ms: dm,
                        draft_n: dn,
                        draft_n_accepted: da,
                        finish_reason: fr,
                    } => {
                        prompt_tokens = pt;
                        cached_tokens = ct;
                        completion_tokens = comp;
                        prompt_ms = pm;
                        predicted_ms = dm;
                        draft_n = dn;
                        draft_n_accepted = da;
                        finish_reason = fr;
                        let tail = utf8.finish();
                        let (out1, stopped) = stopper.push(&tail);
                        text.push_str(&out1);
                        if !stopped {
                            text.push_str(&stopper.finish());
                        }
                        break;
                    }
                    TokEvent::Error(e) => {
                        let payload = serde_json::json!({"error": e}).to_string();
                        write_http_json(&mut stream, "500 Internal Server Error", &payload);
                        return;
                    }
                }
            }
            if echo {
                let prompt_echo = orig_prompt_str
                    .unwrap_or_else(|| tok.decode(&prompt_ids_for_resp));
                text = format!("{prompt_echo}{text}");
            }
            let mut choice = serde_json::json!({
                "index": 0,
                "text": text,
                "finish_reason": finish_reason,
            });
            if req_logprobs.is_some() && (!echo || prompt_lps_opt.is_some()) {
                choice["logprobs"] = build_completion_logprobs_json(
                    &tok,
                    &prompt_ids_for_resp,
                    prompt_lps_opt.as_deref(),
                    &gen_tids,
                    &gen_lps,
                    echo,
                );
            }
            if req_prompt_logprobs.is_some() {
                if let Some(ref plps) = prompt_lps_opt {
                    choice["prompt_logprobs"] =
                        build_prompt_logprobs_json(&tok, &prompt_ids_for_resp, plps);
                }
            }
            let timings = crate::server::build_timings_json(
                prompt_tokens,
                cached_tokens,
                prompt_ms,
                completion_tokens,
                completion_tokens.saturating_sub(1),
                predicted_ms,
                draft_n,
                draft_n_accepted,
                None,
            );
            let payload = serde_json::json!({
                "id": cmpl_id,
                "object": "text_completion",
                "created": created,
                "model": resp_model,
                "choices": [choice],
                "usage": {
                    "prompt_tokens": prompt_tokens,
                    "prompt_tokens_details": {"cached_tokens": cached_tokens},
                    "completion_tokens": completion_tokens,
                    "total_tokens": prompt_tokens + completion_tokens,
                },
                "timings": timings,
            })
            .to_string();
            write_http_json(&mut stream, "200 OK", &payload);
        }
        return;
    }

    if !(method == "POST" && path == "/v1/chat/completions") {
        write_http_json(&mut stream, "404 Not Found", r#"{"error":"not found"}"#);
        return;
    }

    let Ok(json) = serde_json::from_slice::<serde_json::Value>(&body) else {
        write_http_json(&mut stream, "400 Bad Request", r#"{"error":"invalid json"}"#);
        return;
    };
    let resp_model = resolve_resp_model(&json, model_id);
    let (messages, raw_images) =
        match parse_messages_and_images(&json, formatter.as_ref(), vision_enabled, vision_max_tokens)
        {
            Ok(v) => v,
            Err(e) => {
                let payload = serde_json::json!({"error": e}).to_string();
                write_http_json(&mut stream, "400 Bad Request", &payload);
                return;
            }
        };
    let samp = match parse_request_sampling(&json, defaults, true) {
        Ok(s) => s,
        Err(payload) => {
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        }
    };
    let (mut enable_thinking, reasoning_effort, preserve_thinking) = parse_thinking_controls(&json);
    if samp.reasoning_budget == Some(0) && enable_thinking.is_none() {
        enable_thinking = Some(false);
    }
    let (tools, forced_tool, require_tool, single_tool_call) = parse_tools_and_choice(&json);
    let created = samp.created;
    let is_stream = samp.is_stream;

    let opts = ChatEncodeOptions {
        enable_thinking,
        reasoning_effort: reasoning_effort.as_deref(),
        preserve_thinking,
        tools: &tools,
        forced_tool: forced_tool.as_deref(),
        require_tool,
        response_format: json.get("response_format"),
        raw_body: Some(&body),
    };
    let enc = match formatter.encode_chat(&tok, &messages, &opts) {
        Ok(v) => v,
        Err(e) => {
            let payload = serde_json::json!({"error": e}).to_string();
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        }
    };
    let (prompt_ids, images) = match formatter.expand_images(enc.token_ids, raw_images) {
        Ok(v) => v,
        Err(e) => {
            let payload = serde_json::json!({"error": e}).to_string();
            write_http_json(&mut stream, "400 Bad Request", &payload);
            return;
        }
    };
    let checkpoint_cuts = formatter.checkpoint_cuts(&prompt_ids);

    let (ev_tx, ev_rx) = mpsc::channel::<TokEvent>();
    let trace_file_path = std::env::var("SMALLTIDE_TRACE_FILE")
        .ok()
        .filter(|s| !s.trim().is_empty());
    let mut trace_f: Option<std::fs::File> = trace_file_path.as_ref().and_then(|p| {
        std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(p)
            .ok()
    });
    if let Some(ref mut f) = trace_f {
        let tool_names: Vec<&str> = tools
            .iter()
            .filter_map(|t| {
                t.get("function")
                    .and_then(|fn_obj| fn_obj.get("name"))
                    .or_else(|| t.get("name"))
                    .and_then(|v| v.as_str())
            })
            .collect();
        let _ = writeln!(
            f,
            "\n==================== REQ created={created} stream={is_stream} prompt_tok={} max_tokens={} ({}) temp={:.2} min_p={:.4} top_p={:.2} top_k={} tools={} ({tool_names:?}) ====================",
            prompt_ids.len(),
            samp.max_tokens,
            if samp.max_tokens_from_client { "client" } else { "default" },
            samp.temperature,
            samp.min_p,
            samp.top_p,
            samp.top_k,
            tools.len(),
        );
        let _ = f.flush();
    }
    let budget_str = match samp.reasoning_budget {
        Some(b) => format!(" budget={b}"),
        None => String::new(),
    };
    eprintln!(
        "[{engine_tag}-server] req stream={is_stream} prompt_tok={} max_tokens={} ({}) temp={:.2} think_temp={:.2}{budget_str} top_p={:.2} top_k={} min_p={:.4} stop={}",
        prompt_ids.len(),
        samp.max_tokens,
        if samp.max_tokens_from_client { "client" } else { "default" },
        samp.temperature,
        samp.thinking_temperature,
        samp.top_p,
        samp.top_k,
        samp.min_p,
        samp.stop_strings.len(),
    );
    if !validate_prompt_len(&mut stream, prompt_ids.len(), max_seq, engine_tag, "messages") {
        return;
    }

    let job = ChatJob {
        prompt_ids,
        images,
        checkpoint_cuts,
        max_tokens: samp.max_tokens,
        max_tokens_from_client: samp.max_tokens_from_client,
        temperature: samp.temperature,
        thinking_temperature: samp.thinking_temperature,
        reasoning_budget: samp.reasoning_budget,
        started_in_think: enc.started_in_think,
        top_p: samp.top_p,
        top_k: samp.top_k,
        min_p: samp.min_p,
        repetition_penalty: samp.repetition_penalty,
        cache_prompt: samp.cache_prompt,
        cache_salt: samp.cache_salt,
        ignore_eos: samp.ignore_eos,
        want_prompt_logprobs: false,
        rng: samp.rng,
        tx: ev_tx,
        submitted_at: Instant::now(),
    };
    if msg_tx.send(ServerMsg::Job(job)).is_err() {
        write_http_json(&mut stream, "503 Service Unavailable", r#"{"error":"worker stopped"}"#);
        return;
    }

    let chat_id = format!("chatcmpl-{id_prefix}");
    let mut parser =
        formatter.new_response_parser(enc.started_in_think, tools, enc.prefilled_tool_prefix);
    let mut stopper = StopMatcher::new(samp.stop_strings);

    if is_stream {
        let hdr = format!(
            "HTTP/1.1 200 OK\r\n{CORS_HEADERS}Content-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
        );
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let emit_events = |stream: &mut TcpStream,
                           evs: Vec<ChatParseEvent>,
                           stopper: &mut StopMatcher,
                           single_tool: bool|
         -> Result<bool, ()> {
            let mut should_stop = false;
            for ev in evs {
                match ev {
                    ChatParseEvent::Reasoning(r) => {
                        let chunk = serde_json::json!({
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{"index": 0, "delta": {"reasoning_content": r}, "finish_reason": null}]
                        });
                        if write!(stream, "data: {}\n\n", chunk).is_err() {
                            return Err(());
                        }
                    }
                    ChatParseEvent::Content(c) => {
                        let (safe, stopped) = stopper.push(&c);
                        if !safe.is_empty() {
                            let chunk = serde_json::json!({
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": resp_model,
                                "choices": [{"index": 0, "delta": {"content": safe}, "finish_reason": null}]
                            });
                            if write!(stream, "data: {}\n\n", chunk).is_err() {
                                return Err(());
                            }
                        }
                        if stopped {
                            should_stop = true;
                            break;
                        }
                    }
                    ChatParseEvent::ToolCall {
                        index,
                        id,
                        name,
                        arguments,
                    } => {
                        let rem = stopper.finish();
                        if !rem.is_empty() {
                            let chunk = serde_json::json!({
                                "id": chat_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": resp_model,
                                "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": null}]
                            });
                            if write!(stream, "data: {}\n\n", chunk).is_err() {
                                return Err(());
                            }
                        }
                        let chunk = serde_json::json!({
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{
                                "index": 0,
                                "delta": {
                                    "tool_calls": [{
                                        "index": index,
                                        "id": id,
                                        "type": "function",
                                        "function": {
                                            "name": name,
                                            "arguments": arguments
                                        }
                                    }]
                                },
                                "finish_reason": null
                            }]
                        });
                        if write!(stream, "data: {}\n\n", chunk).is_err() {
                            return Err(());
                        }
                        if single_tool {
                            should_stop = true;
                            break;
                        }
                    }
                }
            }
            if stream.flush().is_err() {
                return Err(());
            }
            Ok(should_stop)
        };

        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut prompt_ms = 0.0f64;
        let mut predicted_ms = 0.0f64;
        let mut draft_n = 0u64;
        let mut draft_n_accepted = 0u64;
        let mut t_first_tok: Option<Instant> = None;
        let mut finish_reason = "stop";
        let mut trace_utf8 = Utf8Stream::default();

        while let Ok(ev) = ev_rx.recv() {
            match ev {
                TokEvent::PrefillDone {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    prompt_ms: pm,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    prompt_ms = pm;
                }
                TokEvent::PromptLogprobs(_) | TokEvent::GenLogprob(_) => {}
                TokEvent::Heartbeat => {
                    if write!(stream, ": keepalive\n\n").is_err() || stream.flush().is_err() {
                        eprintln!(
                            "[{engine_tag}-server] sse keepalive failed (client closed) at gen={completion_tokens}"
                        );
                        return;
                    }
                }
                TokEvent::Token(tid) => {
                    if t_first_tok.is_none() {
                        t_first_tok = Some(Instant::now());
                    }
                    completion_tokens += 1;
                    if let Some(ref mut f) = trace_f {
                        if tok.is_special(tid) {
                            let rem = trace_utf8.finish();
                            if !rem.is_empty() {
                                let _ = f.write_all(rem.as_bytes());
                            }
                            let _ = write!(f, "<<TOK:{tid}>>");
                            let _ = f.flush();
                        } else {
                            let piece = trace_utf8.push(tok.token_bytes(tid));
                            if !piece.is_empty() {
                                let _ = f.write_all(piece.as_bytes());
                            }
                            if completion_tokens % 64 == 0 {
                                let _ = f.flush();
                            }
                        }
                    }
                    let evs = parser.feed(tid, tok.token_bytes(tid));
                    if let Some(ref mut f) = trace_f {
                        for e in &evs {
                            if let ChatParseEvent::ToolCall {
                                index,
                                name,
                                arguments,
                                ..
                            } = e
                            {
                                let _ = writeln!(
                                    f,
                                    "\n[PARSED_TOOL_CALL idx={index} name={name} args_len={}]",
                                    arguments.len()
                                );
                                let _ = f.flush();
                            }
                        }
                    }
                    if !evs.is_empty() {
                        match emit_events(&mut stream, evs, &mut stopper, single_tool_call) {
                            Ok(true) => {
                                if let Some(t0) = t_first_tok {
                                    predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                                }
                                finish_reason = if parser.emitted_tool_calls() > 0 {
                                    "tool_calls"
                                } else {
                                    "stop"
                                };
                                eprintln!(
                                    "[{engine_tag}-server] sse early stop: reason={finish_reason} gen={completion_tokens}"
                                );
                                break;
                            }
                            Ok(false) => {}
                            Err(()) => {
                                eprintln!(
                                    "[{engine_tag}-server] sse write failed (client closed) at gen={completion_tokens}"
                                );
                                if let Some(ref mut f) = trace_f {
                                    let _ = writeln!(
                                        f,
                                        "\n[END: sse write failed at gen={completion_tokens}]"
                                    );
                                    let _ = f.flush();
                                }
                                return;
                            }
                        }
                    }
                }
                TokEvent::Done {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                    prompt_ms: pm,
                    predicted_ms: dm,
                    draft_n: dn,
                    draft_n_accepted: da,
                    finish_reason: fr,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = comp;
                    prompt_ms = pm;
                    predicted_ms = dm;
                    draft_n = dn;
                    draft_n_accepted = da;
                    let tail = parser.finish();
                    if let Some(ref mut f) = trace_f {
                        let rem = trace_utf8.finish();
                        if !rem.is_empty() {
                            let _ = f.write_all(rem.as_bytes());
                        }
                        for e in &tail {
                            if let ChatParseEvent::ToolCall {
                                index,
                                name,
                                arguments,
                                ..
                            } = e
                            {
                                let _ = writeln!(
                                    f,
                                    "\n[PARSED_TOOL_CALL_ON_FINISH idx={index} name={name} args_len={}]",
                                    arguments.len()
                                );
                            }
                        }
                        let _ = writeln!(
                            f,
                            "\n[END: finish_reason={fr} prompt={pt} cached={ct} gen={comp} emitted_tool_calls={}]",
                            parser.emitted_tool_calls()
                        );
                        let _ = f.flush();
                    }
                    if !tail.is_empty() {
                        let _ = emit_events(&mut stream, tail, &mut stopper, false);
                    }
                    let rem = stopper.finish();
                    if !rem.is_empty() {
                        let chunk = serde_json::json!({
                            "id": chat_id,
                            "object": "chat.completion.chunk",
                            "created": created,
                            "model": resp_model,
                            "choices": [{"index": 0, "delta": {"content": rem}, "finish_reason": null}]
                        });
                        let _ = write!(stream, "data: {}\n\n", chunk);
                    }
                    finish_reason = if parser.emitted_tool_calls() > 0 && fr != "length" {
                        "tool_calls"
                    } else {
                        fr
                    };
                    break;
                }
                TokEvent::Error(_) => {
                    let _ = stream.shutdown(Shutdown::Both);
                    return;
                }
            }
        }
        let timings = crate::server::build_timings_json(
            prompt_tokens,
            cached_tokens,
            prompt_ms,
            completion_tokens,
            completion_tokens.saturating_sub(1),
            predicted_ms,
            draft_n,
            draft_n_accepted,
            None,
        );
        let done = serde_json::json!({
            "id": chat_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": resp_model,
            "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": timings,
        });
        let _ = write!(stream, "data: {}\n\ndata: [DONE]\n\n", done);
        let _ = stream.flush();
        let _ = stream.shutdown(Shutdown::Both);
    } else {
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut tool_calls: Vec<serde_json::Value> = Vec::new();
        let mut prompt_tokens = 0usize;
        let mut cached_tokens = 0usize;
        let mut completion_tokens = 0usize;
        let mut prompt_ms = 0.0f64;
        let mut predicted_ms = 0.0f64;
        let mut draft_n = 0u64;
        let mut draft_n_accepted = 0u64;
        let mut t_first_tok: Option<Instant> = None;
        let mut finish_reason = "stop";

        let mut apply_events = |evs: Vec<ChatParseEvent>, stopper: &mut StopMatcher| -> bool {
            for ev in evs {
                match ev {
                    ChatParseEvent::Reasoning(r) => reasoning.push_str(&r),
                    ChatParseEvent::Content(c) => {
                        let (safe, stopped) = stopper.push(&c);
                        content.push_str(&safe);
                        if stopped {
                            return true;
                        }
                    }
                    ChatParseEvent::ToolCall {
                        id,
                        name,
                        arguments,
                        ..
                    } => {
                        content.push_str(&stopper.finish());
                        tool_calls.push(serde_json::json!({
                            "id": id,
                            "type": "function",
                            "function": {
                                "name": name,
                                "arguments": arguments,
                            }
                        }));
                        if single_tool_call {
                            return true;
                        }
                    }
                }
            }
            false
        };

        while let Ok(ev) = ev_rx.recv() {
            match ev {
                TokEvent::PrefillDone {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    prompt_ms: pm,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    prompt_ms = pm;
                }
                TokEvent::PromptLogprobs(_) | TokEvent::GenLogprob(_) => {}
                TokEvent::Heartbeat => {
                    if peer_disconnected(&stream) {
                        eprintln!(
                            "[{engine_tag}-server] non-stream client disconnected at gen={completion_tokens}"
                        );
                        return;
                    }
                }
                TokEvent::Token(tid) => {
                    if t_first_tok.is_none() {
                        t_first_tok = Some(Instant::now());
                    }
                    completion_tokens += 1;
                    let evs = parser.feed(tid, tok.token_bytes(tid));
                    if !evs.is_empty() && apply_events(evs, &mut stopper) {
                        if let Some(t0) = t_first_tok {
                            predicted_ms = t0.elapsed().as_secs_f64() * 1000.0;
                        }
                        finish_reason = if !tool_calls.is_empty() {
                            "tool_calls"
                        } else {
                            "stop"
                        };
                        break;
                    }
                }
                TokEvent::Done {
                    prompt_tokens: pt,
                    cached_tokens: ct,
                    completion_tokens: comp,
                    prompt_ms: pm,
                    predicted_ms: dm,
                    draft_n: dn,
                    draft_n_accepted: da,
                    finish_reason: fr,
                } => {
                    prompt_tokens = pt;
                    cached_tokens = ct;
                    completion_tokens = comp;
                    prompt_ms = pm;
                    predicted_ms = dm;
                    draft_n = dn;
                    draft_n_accepted = da;
                    let tail = parser.finish();
                    if !tail.is_empty() {
                        apply_events(tail, &mut stopper);
                    }
                    content.push_str(&stopper.finish());
                    finish_reason = if !tool_calls.is_empty() && fr != "length" {
                        "tool_calls"
                    } else {
                        fr
                    };
                    break;
                }
                TokEvent::Error(e) => {
                    let payload = serde_json::json!({"error": e}).to_string();
                    write_http_json(&mut stream, "500 Internal Server Error", &payload);
                    return;
                }
            }
        }
        let mut msg = serde_json::json!({
            "role": "assistant",
            "content": if content.is_empty() && !tool_calls.is_empty() {
                serde_json::Value::Null
            } else {
                serde_json::Value::String(content)
            }
        });
        if !reasoning.is_empty() {
            msg["reasoning_content"] = serde_json::Value::String(reasoning);
        }
        if !tool_calls.is_empty() {
            msg["tool_calls"] = serde_json::Value::Array(tool_calls);
        }
        let timings = crate::server::build_timings_json(
            prompt_tokens,
            cached_tokens,
            prompt_ms,
            completion_tokens,
            completion_tokens.saturating_sub(1),
            predicted_ms,
            draft_n,
            draft_n_accepted,
            None,
        );
        let payload = serde_json::json!({
            "id": chat_id,
            "object": "chat.completion",
            "created": created,
            "model": resp_model,
            "choices": [{"index": 0, "message": msg, "finish_reason": finish_reason}],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "prompt_tokens_details": {"cached_tokens": cached_tokens},
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
            "timings": timings,
        })
        .to_string();
        write_http_json(&mut stream, "200 OK", &payload);
    }
}

// -----------------------------------------------------------------------------------------------
// Shared Telemetry, Prefix Parking, KV Admission Backpressure & Batch Scheduler
// -----------------------------------------------------------------------------------------------

fn format_tide_stats<E: HybridServingEngine>(
    engine: &E,
    pstats: &PrefixStats,
    parked: &ParkedConvPool<E::Checkpoint, E::KvSnapshot>,
) -> String {
    let tm = engine.tide_metrics();
    let tot = tm.vram_hits + tm.ram_rescues + tm.nvme_rescues + tm.rescues_skipped;
    let hit_pct = if tot > 0 {
        100.0 * tm.vram_hits as f64 / tot as f64
    } else {
        100.0
    };
    let rescues = tm.ram_rescues + tm.nvme_rescues;
    let bytes_xferred = rescues * tm.slab_bytes as u64;
    let st = engine.spec_stats();
    let steps = st.steps.max(1) as f64;
    let wt_total = if tm.routed_weight_total > 0.0 {
        tm.routed_weight_total
    } else {
        tot as f64
    };
    let vp = engine.vram_pressure_stats();
    serde_json::json!({
        "vram_hit_rate_pct": hit_pct,
        "prelude_hit_rate_pct": hit_pct,
        "loop_core_hit_rate_pct": hit_pct,
        "coda_hit_rate_pct": hit_pct,
        "routed_weight_total": wt_total,
        "routed_weight_skipped": tm.routed_weight_skipped,
        "rescues_skipped": tm.rescues_skipped,
        "stage1_sync_rescues": rescues,
        "stage1_bytes_transferred": bytes_xferred,
        "stage2_disk_reads": tm.nvme_rescues,
        "rescue_disk_reads": tm.nvme_rescues,
        "lanes": engine.num_lanes(),
        "max_seq": engine.max_seq(),
        "kv_pool_tokens": engine.kv_pool_tokens(),
        "kv_elastic": engine.is_kv_elastic(),
        "kv_expanded": engine.kv_is_expanded(),
        "vram_resident_experts": tm.vram_cap,
        "total_experts": tm.total_experts,
        "vram_pressure": {
            "enabled": vp.enabled,
            "baseline_pool_slots": vp.baseline_pool_slots,
            "current_pool_slots": vp.current_pool_slots,
            "yielded_slots": vp.yielded_slots,
            "shrinks": vp.shrinks,
            "regrows": vp.regrows,
            "usage_mib": vp.last_usage_mib,
            "budget_mib": vp.last_budget_mib,
        },
        "prefix_cache": {
            "live_hits": pstats.live_hits,
            "park_hits": pstats.park_hits,
            "misses": pstats.misses,
            "cached_tokens_total": pstats.cached_tokens_total,
            "parked_convs": parked.entries.len(),
            "parked_mib": parked.total_bytes() as f64 / (1024.0 * 1024.0),
        },
        "last_req": {
            "spec_steps": st.steps,
            "drafted": st.drafted,
            "accepted": st.accepted,
            "tokens_per_step": st.avg_accept_len(),
            "draft_ms": st.draft_ms / steps,
            "verify_ms": st.verify_ms / steps,
        }
    })
    .to_string()
}

fn park_lane_if_eligible<E: HybridServingEngine>(
    engine: &E,
    lane: usize,
    lm: &mut LanePrefixState<E::Checkpoint>,
    parked: &mut ParkedConvPool<E::Checkpoint, E::KvSnapshot>,
    max_checkpoints: usize,
    tag: &str,
) {
    if lm.pre_parked || !lm.cacheable || lm.cached_tokens.len() < parked.min_tokens || parked.budget_bytes == 0 {
        return;
    }
    let pos = engine.lane_pos(lane);
    if pos == 0 || pos != lm.cached_tokens.len() {
        return;
    }
    let est_min_bytes = lm.checkpoints.iter().map(|c| c.host_bytes()).sum::<usize>()
        + pos * 4
        + engine.lane_allocated_pages(lane) * 262_144;
    if !parked.would_keep(est_min_bytes, lm.live_resumes) {
        return;
    }
    if lm.checkpoints.last().map_or(0, |c| c.pos()) < pos {
        if let Ok(cp) = engine.capture_checkpoint_lane(lane, lm.cached_tokens.clone(), None) {
            lm.store_checkpoint(cp, max_checkpoints);
        }
    }
    if lm.checkpoints.is_empty() {
        return;
    }
    if let Ok(kv) = engine.capture_kv_snapshot_lane(lane) {
        let cp_bytes: usize = lm.checkpoints.iter().map(|c| c.host_bytes()).sum();
        let bytes = kv.host_bytes() + cp_bytes + lm.cached_tokens.len() * 4;
        let conv = ParkedConv {
            tokens: std::mem::take(&mut lm.cached_tokens),
            checkpoints: std::mem::take(&mut lm.checkpoints),
            kv,
            prompt_end: lm.live_prompt_end,
            resumes: lm.live_resumes,
            cache_salt: lm.cache_salt.clone(),
            tick: 0,
            bytes,
        };
        let (kept, evicted) = parked.insert(conv);
        if kept {
            eprintln!(
                "[{tag}-prefix] Parked lane {lane} ({pos} tok, {:.1} MiB; pool={}/{} convs, {:.1} MiB, evicted={evicted})",
                bytes as f64 / (1024.0 * 1024.0),
                parked.entries.len(),
                parked.max_convs,
                parked.total_bytes() as f64 / (1024.0 * 1024.0),
            );
        }
    }
}

/// Wave 5E.5: Pre-park an idle lane in Host RAM while the engine is idle, keeping the live GPU
/// lane intact for zero-copy warm hits so future eviction suffers 0 ms D2H copy stall on TTFT.
fn pre_park_idle_lane<E: HybridServingEngine>(
    engine: &E,
    lane: usize,
    lm: &mut LanePrefixState<E::Checkpoint>,
    parked: &mut ParkedConvPool<E::Checkpoint, E::KvSnapshot>,
    max_checkpoints: usize,
    tag: &str,
) {
    if lm.pre_parked || !lm.cacheable || lm.cached_tokens.len() < parked.min_tokens || parked.budget_bytes == 0 {
        return;
    }
    let pos = engine.lane_pos(lane);
    if pos == 0 || pos != lm.cached_tokens.len() {
        return;
    }
    let est_min_bytes = lm.checkpoints.iter().map(|c| c.host_bytes()).sum::<usize>()
        + pos * 4
        + engine.lane_allocated_pages(lane) * 262_144;
    if !parked.would_keep(est_min_bytes, lm.live_resumes) {
        return;
    }
    if lm.checkpoints.last().map_or(0, |c| c.pos()) < pos {
        if let Ok(cp) = engine.capture_checkpoint_lane(lane, lm.cached_tokens.clone(), None) {
            lm.store_checkpoint(cp, max_checkpoints);
        }
    }
    if lm.checkpoints.is_empty() {
        return;
    }
    if let Ok(kv) = engine.capture_kv_snapshot_lane(lane) {
        let cp_bytes: usize = lm.checkpoints.iter().map(|c| c.host_bytes()).sum();
        let bytes = kv.host_bytes() + cp_bytes + lm.cached_tokens.len() * 4;
        let conv = ParkedConv {
            tokens: lm.cached_tokens.clone(),
            checkpoints: lm.checkpoints.clone(),
            kv,
            prompt_end: lm.live_prompt_end,
            resumes: lm.live_resumes,
            cache_salt: lm.cache_salt.clone(),
            tick: 0,
            bytes,
        };
        let (kept, evicted) = parked.insert(conv);
        lm.pre_parked = true;
        if kept {
            eprintln!(
                "[{tag}-prefix] Pre-parked idle lane {lane} ({pos} tok, {:.1} MiB; pool={}/{} convs, {:.1} MiB, evicted={evicted})",
                bytes as f64 / (1024.0 * 1024.0),
                parked.entries.len(),
                parked.max_convs,
                parked.total_bytes() as f64 / (1024.0 * 1024.0),
            );
        }
    }
}

pub const KV_DECODE_HEADROOM_PAGES: usize = 32; // 2,048 tokens @ 64 tok/page

/// Returns `true` if a queued request requiring `job_prompt_pages` KV pages fits alongside already
/// active lanes inside `kv_pool_max_pages` (never deadlocks when `active_count == 0`).
pub fn kv_admission_fits(
    active_count: usize,
    active_committed_pages: usize,
    job_prompt_pages: usize,
    decode_headroom_pages: usize,
    kv_pool_max_pages: usize,
) -> bool {
    if active_count == 0 {
        return true;
    }
    active_committed_pages
        .saturating_add(job_prompt_pages)
        .saturating_add(decode_headroom_pages)
        <= kv_pool_max_pages
}

/// Returns `true` when cold idle lanes should be reclaimed (parked to Host RAM and reset)
/// to satisfy `needed_additional` pages from the current KV+IK pool BEFORE allowing elastic
/// pool growth (`nemochonk-kv-elastic`).
const SHORT_PREFILL_MAX_LANE_ROWS: usize = 512;
const SHORT_PREFILL_COALESCE_MAX_LANES: usize = 8;
#[cfg(target_os = "linux")]
const SHORT_PREFILL_COALESCE_DEFAULT_IDLE_MS: u64 = 4;
#[cfg(not(target_os = "linux"))]
const SHORT_PREFILL_COALESCE_DEFAULT_IDLE_MS: u64 = 0;
const SHORT_PREFILL_COALESCE_DEFAULT_MAX_MS: u64 = 20;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ShortPrefillCoalesceCfg {
    idle_ms: u64,
    gap_ms: u64,
    max_ms: u64,
}

impl ShortPrefillCoalesceCfg {
    fn from_env() -> Self {
        let idle_ms = match std::env::var("SMALLTIDE_SHORT_PREFILL_COALESCE_MS") {
            Ok(v) => {
                let s = v.trim().to_ascii_lowercase();
                if matches!(s.as_str(), "0" | "false" | "off" | "no") {
                    0
                } else {
                    s.parse::<u64>()
                        .unwrap_or(SHORT_PREFILL_COALESCE_DEFAULT_IDLE_MS)
                }
            }
            Err(_) => SHORT_PREFILL_COALESCE_DEFAULT_IDLE_MS,
        };
        if idle_ms == 0 {
            return Self {
                idle_ms: 0,
                gap_ms: 0,
                max_ms: 0,
            };
        }
        let gap_ms = std::env::var("SMALLTIDE_SHORT_PREFILL_COALESCE_GAP_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(idle_ms);
        let max_ms = std::env::var("SMALLTIDE_SHORT_PREFILL_COALESCE_MAX_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(SHORT_PREFILL_COALESCE_DEFAULT_MAX_MS.max(idle_ms))
            .max(idle_ms);
        Self {
            idle_ms,
            gap_ms,
            max_ms,
        }
    }
}

/// Returns `true` when the server should briefly wait for additional short prompts to coalesce
/// into one batched short-prefill wave before admitting from idle.
fn short_prefill_coalesce_should_wait(
    pending_lens: &[(usize, bool, bool)],
    max_lanes: usize,
    max_total_rows: usize,
) -> bool {
    if max_total_rows == 0 || max_lanes < 2 || pending_lens.is_empty() {
        return false;
    }
    let target_lanes = max_lanes.min(SHORT_PREFILL_COALESCE_MAX_LANES);
    if pending_lens.len() >= target_lanes {
        return false;
    }
    let mut total_rows = 0usize;
    for &(len, has_images, want_prompt_logprobs) in pending_lens {
        if len == 0 || len > SHORT_PREFILL_MAX_LANE_ROWS || has_images || want_prompt_logprobs {
            return false;
        }
        total_rows = total_rows.saturating_add(len);
        if total_rows >= max_total_rows {
            return false;
        }
    }
    true
}

/// Greedily packs eligible `(lane, rem_prompt)` short-prefill candidates (already in SRPF order)
/// into one batch of at most `max_lanes` lanes and at most `max_total_rows` combined tokens.
/// Returns an empty vector when fewer than 2 lanes can be batched together.
fn select_short_prefill_batch(
    candidates: &[(usize, usize)],
    max_lanes: usize,
    max_total_rows: usize,
) -> Vec<usize> {
    if candidates.len() < 2 || max_lanes < 2 || max_total_rows < 2 {
        return Vec::new();
    }
    let mut picked = Vec::with_capacity(candidates.len().min(max_lanes));
    let mut total_rows = 0usize;
    for &(lane, rem) in candidates {
        if picked.len() >= max_lanes {
            break;
        }
        if rem == 0 || rem > SHORT_PREFILL_MAX_LANE_ROWS {
            continue;
        }
        if total_rows + rem <= max_total_rows {
            picked.push(lane);
            total_rows += rem;
        }
    }
    if picked.len() >= 2 {
        picked
    } else {
        Vec::new()
    }
}

#[inline]
fn should_reclaim_idle_before_grow(needed_additional: usize, free_pages: usize) -> bool {
    needed_additional > free_pages
}

#[allow(clippy::too_many_arguments)]
fn reclaim_idle_kv_pages<E: HybridServingEngine>(
    engine: &mut E,
    active: &[Option<ActiveJob<E::Image>>],
    lane_meta: &mut [LanePrefixState<E::Checkpoint>],
    parked: &mut ParkedConvPool<E::Checkpoint, E::KvSnapshot>,
    prefix_cache_enabled: bool,
    max_checkpoints: usize,
    protected_lane: Option<usize>,
    needed_additional: usize,
    tag: &str,
) {
    // Evict cold (unreferenced/idle) cached lanes LRU into Host RAM BEFORE triggering
    // elastic KV+IK pool growth, so stale parked prefixes never cause mid-benchmark stalls.
    if !should_reclaim_idle_before_grow(needed_additional, engine.kv_pool_free_pages()) {
        return;
    }
    let n_lanes = engine.num_lanes();
    let mut idle_others: Vec<usize> = (0..n_lanes)
        .filter(|&l| {
            Some(l) != protected_lane && active[l].is_none() && engine.lane_allocated_pages(l) > 0
        })
        .collect();
    idle_others.sort_by_key(|&l| lane_meta[l].last_used_tick);
    for other in idle_others {
        if !should_reclaim_idle_before_grow(needed_additional, engine.kv_pool_free_pages()) {
            break;
        }
        let freed_tok = engine.lane_pos(other);
        if prefix_cache_enabled {
            park_lane_if_eligible(
                engine,
                other,
                &mut lane_meta[other],
                parked,
                max_checkpoints,
                tag,
            );
        }
        let _ = engine.reset_lane(other);
        lane_meta[other].clear();
        if freed_tok > 0 {
            eprintln!(
                "[{tag}-kv] Reclaimed idle lane {other} ({freed_tok} tok) for KV page demand (free={} pages)",
                engine.kv_pool_free_pages()
            );
        }
    }
}

/// Runs the shared multi-lane concurrent OpenAI HTTP/SSE server for any [`HybridServingEngine`] and
/// matching [`ChatFormatter`].
pub fn run_hybrid_serve<E, F>(
    mut engine: E,
    tok: BpeTokenizer,
    formatter: Arc<F>,
    host: &str,
    port: u16,
    mut host_job: Option<HostJobFn<E>>,
) where
    E: HybridServingEngine,
    F: ChatFormatter<Image = E::Image>,
{
    if let Some(b) = engine.gpu_backend() {
        spawn_idle_gpu_heartbeat(b);
    }

    let model_dir = engine.model_dir().to_path_buf();
    let model_id = formatter.model_id().to_string();
    let tag = formatter.engine_tag().to_string();
    let think_ids = formatter.think_tokens();
    let n_lanes = engine.num_lanes();
    let max_seq = engine.max_seq();
    let page_tok = engine.kv_page_tokens().max(1);
    let headroom_pages = 2048usize.div_ceil(page_tok);
    let vision_enabled = engine.supports_vision();
    let vision_max_tokens = engine.vision_max_tokens();

    let periodic_rebalance_swaps: usize = std::env::var("SMALLTIDE_PERIODIC_REBALANCE_SWAPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32);
    let mut decode_steps_since_rebalance: usize = 0;

    let prefix_cache_on = std::env::var("SMALLTIDE_PREFIX_CACHE")
        .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
        .unwrap_or(true);
    let cache_mib: usize = std::env::var("SMALLTIDE_PREFIX_CACHE_MIB")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4096);
    let cache_convs: usize = std::env::var("SMALLTIDE_PREFIX_CACHE_CONVS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let park_min_tok: usize = std::env::var("SMALLTIDE_PREFIX_CACHE_MIN_TOK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1024);
    let max_checkpoints: usize = std::env::var("SMALLTIDE_PREFIX_CHECKPOINTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(6);

    let mut parked: ParkedConvPool<E::Checkpoint, E::KvSnapshot> =
        ParkedConvPool::new(cache_mib * 1024 * 1024, cache_convs, park_min_tok);
    let mut pstats = PrefixStats::default();
    let stats_json = Arc::new(Mutex::new(format_tide_stats(&engine, &pstats, &parked)));

    let listener = TcpListener::bind((host, port)).expect("bind HTTP listener");
    eprintln!(
        "[{tag}-server] Listening on http://{host}:{port} (model={model_id}, lanes={n_lanes}, max_seq={max_seq}, kv_pool={}, vision={vision_enabled}, prefix_cache={prefix_cache_on} [{cache_mib} MiB / {cache_convs} convs])",
        engine.kv_pool_tokens(),
    );
    eprintln!("  GET  http://127.0.0.1:{port}/chat");
    eprintln!("  GET  http://127.0.0.1:{port}/expert-map");
    eprintln!("  GET  http://127.0.0.1:{port}/health");
    eprintln!("  GET  http://127.0.0.1:{port}/v1/models");
    eprintln!("  POST http://127.0.0.1:{port}/v1/completions");
    eprintln!("  POST http://127.0.0.1:{port}/v1/chat/completions");
    eprintln!("  GET  http://127.0.0.1:{port}/v1/tide/stats");
    eprintln!("  POST http://127.0.0.1:{port}/v1/tide/config");
    eprintln!("  POST http://127.0.0.1:{port}/v1/overlay/reload");

    let (msg_tx, msg_rx) = mpsc::channel::<ServerMsg<E::Image>>();
    let tok_arc = Arc::new(tok);
    let tok_worker = Arc::clone(&tok_arc);
    let stats_clone = Arc::clone(&stats_json);
    let fmt_http = Arc::clone(&formatter);
    std::thread::spawn(move || {
        for incoming in listener.incoming() {
            let Ok(stream) = incoming else { continue };
            let t = Arc::clone(&tok_arc);
            let f = Arc::clone(&fmt_http);
            let tx = msg_tx.clone();
            let st = Arc::clone(&stats_clone);
            std::thread::spawn(move || {
                handle_http_client(
                    stream,
                    t,
                    f,
                    tx,
                    st,
                    vision_enabled,
                    vision_max_tokens,
                    max_seq,
                )
            });
        }
    });

    let mut pending: VecDeque<ChatJob<E::Image>> = VecDeque::new();
    let mut active: Vec<Option<ActiveJob<E::Image>>> = (0..n_lanes).map(|_| None).collect();
    let mut lane_meta: Vec<LanePrefixState<E::Checkpoint>> =
        (0..n_lanes).map(|_| LanePrefixState::default()).collect();
    let mut tick: u64 = 0;
    let mut rebalanced_since_work = true;
    let mut use_drafter = engine.has_drafter();
    let mut prefix_cache_enabled = prefix_cache_on;
    let mut last_map_poll: Option<Instant> = None;
    let mut last_prefill_info: Option<(usize, f64, f64)> = None;
    let mut decoded_tokens_total: u64 = 0;
    let idle_shrink_secs: u64 = std::env::var("SMALLTIDE_KV_IDLE_SHRINK_SECS")
        .ok()
        .and_then(|v| v.trim().parse().ok())
        .unwrap_or(300);
    let mut idle_since: Option<Instant> = None;
    let mut last_kv_defer_log: Option<Instant> = None;
    let mut pending_reload: Option<(Option<String>, mpsc::Sender<String>)> = None;
    let pending_host_job: std::cell::RefCell<Option<(String, mpsc::Sender<String>)>> =
        std::cell::RefCell::new(None);
    let host_job_enabled = host_job.is_some();
    if host_job_enabled {
        eprintln!(
            "  POST http://127.0.0.1:{port}/v1/host/job   (exclusive host job on live engine)"
        );
    }

    let handle_admin = |msg: ServerMsg<E::Image>,
                        engine: &mut E,
                        pending: &mut VecDeque<ChatJob<E::Image>>,
                        active: &[Option<ActiveJob<E::Image>>],
                        use_drafter: &mut bool,
                        prefix_cache_enabled: &mut bool,
                        last_map_poll: &mut Option<Instant>,
                        last_prefill_info: Option<(usize, f64, f64)>,
                        decoded_tokens_total: u64,
                        pending_reload: &mut Option<(Option<String>, mpsc::Sender<String>)>| {
        match msg {
            ServerMsg::Job(j) => pending.push_back(j),
            ServerMsg::ExpertMap {
                ask,
                include_text,
                reply,
            } => {
                *last_map_poll = Some(Instant::now());
                engine.set_watch_routes(true);
                let busy = !pending.is_empty() || active.iter().any(|a| a.is_some());
                let m = engine.expert_map(busy, ask.since, ask.events_since);
                let text = |id: u32| tok_worker.decode(&[id]);
                let mut v = crate::expert_map::json(
                    &m,
                    &model_id,
                    &tag,
                    &ask,
                    include_text.then_some(&text as &dyn Fn(u32) -> String),
                );
                v["decoded_tokens"] = serde_json::json!(decoded_tokens_total);
                if let Some((toks, tps, pure_tps)) = last_prefill_info {
                    v["prefill"] = serde_json::json!({
                        "tokens": toks,
                        "tok_s": tps,
                        "pure_tok_s": pure_tps
                    });
                }
                let _ = reply.send(v.to_string());
            }
            ServerMsg::TideConfig { req, reply } => {
                if let Some(b) = req
                    .get("dflash2")
                    .or_else(|| req.get("speculative"))
                    .and_then(|v| v.as_bool())
                {
                    *use_drafter = b && engine.has_drafter();
                }
                if let Some(b) = req.get("prefix_cache").and_then(|v| v.as_bool()) {
                    *prefix_cache_enabled = b;
                }
                let mut rebalanced = 0usize;
                if req.get("rebalance").and_then(|v| v.as_bool()).unwrap_or(false)
                    && !engine.tide_metrics().all_resident
                {
                    let swaps = req
                        .get("max_swaps")
                        .and_then(|v| v.as_u64())
                        .unwrap_or(64) as usize;
                    if let Ok(rep) = engine.adaptive_rebalance(swaps) {
                        rebalanced = rep.promoted;
                    }
                }
                let resp = serde_json::json!({
                    "ok": true,
                    "dflash2": *use_drafter,
                    "speculative": *use_drafter,
                    "prefix_cache": *prefix_cache_enabled,
                    "rebalanced": rebalanced,
                    "lanes": n_lanes,
                    "max_seq": max_seq,
                })
                .to_string();
                let _ = reply.send(resp);
            }
            ServerMsg::ReloadOverlay { overlay, reply } => {
                if let Some((_, old_reply)) = pending_reload.replace((overlay, reply)) {
                    let _ = old_reply
                        .send(r#"{"ok":false,"error":"superseded by newer reload request"}"#.into());
                }
            }
            ServerMsg::HostJob { body, reply } => {
                let is_probe = serde_json::from_str::<serde_json::Value>(&body)
                    .ok()
                    .and_then(|v| v.get("probe").and_then(|p| p.as_bool()))
                    .unwrap_or(false);
                if !host_job_enabled {
                    let _ = reply.send(
                        r#"{"ok":false,"host_job":false,"error":"this server has no host job handler"}"#
                            .to_string(),
                    );
                } else if is_probe {
                    let _ = reply.send(
                        serde_json::json!({
                            "ok": true,
                            "host_job": true,
                            "busy": pending_host_job.borrow().is_some(),
                            "model_dir": std::fs::canonicalize(&model_dir).unwrap_or_else(|_| model_dir.clone()).to_string_lossy(),
                            "lanes": n_lanes,
                            "max_seq": max_seq,
                        })
                        .to_string(),
                    );
                } else if pending_host_job.borrow().is_some() {
                    let _ = reply
                        .send(r#"{"ok":false,"error":"another host job is already queued"}"#.into());
                } else {
                    *pending_host_job.borrow_mut() = Some((body, reply));
                }
            }
        }
    };

    loop {
        if let Some(t_poll) = last_map_poll {
            if t_poll.elapsed() > Duration::from_secs(10) {
                engine.set_watch_routes(false);
                last_map_poll = None;
            }
        }

        // 1. Drain newly arrived HTTP requests & admin queries (blocking when idle).
        let any_active = active.iter().any(|a| a.is_some());
        let woke_from_idle = !any_active
            && pending.is_empty()
            && pending_reload.is_none()
            && pending_host_job.borrow().is_none();
        if woke_from_idle {
            if !rebalanced_since_work && !engine.tide_metrics().all_resident {
                if let Ok(rep) = engine.adaptive_rebalance(256) {
                    if rep.promoted > 0 {
                        eprintln!(
                            "[{tag}-tide] Rebalanced +{} experts ({} ram, {} nvme) in {:.1} ms",
                            rep.promoted, rep.from_ram, rep.from_nvme, rep.elapsed_ms
                        );
                    }
                }
                rebalanced_since_work = true;
            }
            match engine.maybe_adapt_vram_pressure(true) {
                Ok(_) => {
                    *stats_json.lock().unwrap() = format_tide_stats(&engine, &pstats, &parked);
                }
                Err(e) => {
                    eprintln!("[{tag}-pressure] idle adapt failed: {e}");
                    exit_if_gpu_context_lost(&e.to_string());
                }
            }
            let mut pre_park_woke_work = false;
            if prefix_cache_enabled && parked.budget_bytes > 0 {
                if let Some(idle_lane) = (0..n_lanes).find(|&l| {
                    let lm = &lane_meta[l];
                    if lm.pre_parked
                        || !lm.cacheable
                        || lm.cached_tokens.len() < parked.min_tokens
                        || engine.lane_pos(l) != lm.cached_tokens.len()
                    {
                        return false;
                    }
                    let est_min_bytes = lm.checkpoints.iter().map(|c| c.host_bytes()).sum::<usize>()
                        + lm.cached_tokens.len() * 4
                        + engine.lane_allocated_pages(l) * 262_144;
                    parked.would_keep(est_min_bytes, lm.live_resumes)
                }) {
                    match msg_rx.recv_timeout(Duration::from_millis(500)) {
                        Ok(m) => {
                            handle_admin(
                                m,
                                &mut engine,
                                &mut pending,
                                &active,
                                &mut use_drafter,
                                &mut prefix_cache_enabled,
                                &mut last_map_poll,
                                last_prefill_info,
                                decoded_tokens_total,
                                &mut pending_reload,
                            );
                            while let Ok(m2) = msg_rx.try_recv() {
                                handle_admin(
                                    m2,
                                    &mut engine,
                                    &mut pending,
                                    &active,
                                    &mut use_drafter,
                                    &mut prefix_cache_enabled,
                                    &mut last_map_poll,
                                    last_prefill_info,
                                    decoded_tokens_total,
                                    &mut pending_reload,
                                );
                            }
                            if pending.is_empty() && pending_reload.is_none() && pending_host_job.borrow().is_none() {
                                continue;
                            }
                            pre_park_woke_work = true;
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            pre_park_idle_lane(
                                &engine,
                                idle_lane,
                                &mut lane_meta[idle_lane],
                                &mut parked,
                                max_checkpoints,
                                &tag,
                            );
                            *stats_json.lock().unwrap() = format_tide_stats(&engine, &pstats, &parked);
                            while let Ok(m) = msg_rx.try_recv() {
                                handle_admin(
                                    m,
                                    &mut engine,
                                    &mut pending,
                                    &active,
                                    &mut use_drafter,
                                    &mut prefix_cache_enabled,
                                    &mut last_map_poll,
                                    last_prefill_info,
                                    decoded_tokens_total,
                                    &mut pending_reload,
                                );
                            }
                            if pending.is_empty() && pending_reload.is_none() && pending_host_job.borrow().is_none() {
                                continue;
                            }
                            pre_park_woke_work = true;
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            }
            if pre_park_woke_work {
                // Fall straight through to 1.25 short-prefill-coalesce with woke_from_idle == true.
            } else if idle_shrink_secs > 0 && engine.kv_is_expanded() {
                let since = *idle_since.get_or_insert_with(Instant::now);
                let full_wait =
                    Duration::from_secs(idle_shrink_secs).saturating_sub(since.elapsed());
                let wait = if engine.vram_pressure_enabled() {
                    full_wait.min(Duration::from_secs(2))
                } else {
                    full_wait
                };
                let timed_out = if full_wait.is_zero() {
                    true
                } else {
                    match msg_rx.recv_timeout(wait) {
                        Ok(m) => {
                            handle_admin(
                                m,
                                &mut engine,
                                &mut pending,
                                &active,
                                &mut use_drafter,
                                &mut prefix_cache_enabled,
                                &mut last_map_poll,
                                last_prefill_info,
                                decoded_tokens_total,
                                &mut pending_reload,
                            );
                            false
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            since.elapsed() >= Duration::from_secs(idle_shrink_secs)
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                };
                if timed_out {
                    while let Ok(m) = msg_rx.try_recv() {
                        handle_admin(
                            m,
                            &mut engine,
                            &mut pending,
                            &active,
                            &mut use_drafter,
                            &mut prefix_cache_enabled,
                            &mut last_map_poll,
                            last_prefill_info,
                            decoded_tokens_total,
                            &mut pending_reload,
                        );
                    }
                    if pending.is_empty() {
                        let mut blocking = engine.kv_lanes_blocking_shrink();
                        blocking.sort_by_key(|&l| lane_meta[l].last_used_tick);
                        for l in blocking {
                            let pos = engine.lane_pos(l);
                            if prefix_cache_enabled {
                                park_lane_if_eligible(
                                    &engine,
                                    l,
                                    &mut lane_meta[l],
                                    &mut parked,
                                    max_checkpoints,
                                    &tag,
                                );
                            }
                            let _ = engine.reset_lane(l);
                            lane_meta[l].clear();
                            if pos > 0 {
                                eprintln!(
                                    "[{tag}-kv-elastic] idle shrink: released lane {l} ({pos} tokens)"
                                );
                            }
                        }
                        match engine.maybe_shrink_kv_pool() {
                            Ok(true) => {
                                *stats_json.lock().unwrap() =
                                    format_tide_stats(&engine, &pstats, &parked);
                            }
                            Ok(false) => {}
                            Err(e) => {
                                eprintln!("[{tag}-kv-elastic] idle shrink failed: {e}");
                                exit_if_gpu_context_lost(&e.to_string());
                            }
                        }
                        idle_since = Some(Instant::now());
                        continue;
                    }
                } else if pending.is_empty() {
                    continue;
                }
            } else {
                idle_since = None;
                let recv_res = if engine.vram_pressure_enabled() {
                    match msg_rx.recv_timeout(Duration::from_secs(2)) {
                        Ok(m) => Some(m),
                        Err(mpsc::RecvTimeoutError::Timeout) => continue,
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                } else {
                    match msg_rx.recv() {
                        Ok(m) => Some(m),
                        Err(_) => break,
                    }
                };
                if let Some(m) = recv_res {
                    handle_admin(
                        m,
                        &mut engine,
                        &mut pending,
                        &active,
                        &mut use_drafter,
                        &mut prefix_cache_enabled,
                        &mut last_map_poll,
                        last_prefill_info,
                        decoded_tokens_total,
                        &mut pending_reload,
                    );
                }
            }
        } else {
            idle_since = None;
            match engine.maybe_adapt_vram_pressure(false) {
                Ok(true) => {
                    *stats_json.lock().unwrap() = format_tide_stats(&engine, &pstats, &parked);
                }
                Ok(false) => {}
                Err(e) => {
                    eprintln!("[{tag}-pressure] active adapt failed: {e}");
                    exit_if_gpu_context_lost(&e.to_string());
                }
            }
        }
        while let Ok(m) = msg_rx.try_recv() {
            handle_admin(
                m,
                &mut engine,
                &mut pending,
                &active,
                &mut use_drafter,
                &mut prefix_cache_enabled,
                &mut last_map_poll,
                last_prefill_info,
                decoded_tokens_total,
                &mut pending_reload,
            );
        }

        // 1.25. Wave 20E: Adaptive arrival coalescing when waking from idle on a short prompt so
        // concurrent C=2 / C=4 / C=8 bursts enter one batched short-prefill wave instead of
        // splitting into 1+1 / 1+3 / 1+7 waves.
        if woke_from_idle
            && pending_reload.is_none()
            && pending_host_job.borrow().is_none()
            && !pending.is_empty()
        {
            let coalesce_cfg = ShortPrefillCoalesceCfg::from_env();
            let short_batch_max_rows = engine.short_prefill_batch_max_rows();
            if coalesce_cfg.idle_ms > 0 && short_batch_max_rows > 0 && n_lanes >= 2 {
                let start = Instant::now();
                let mut last_arrival = start;
                let idle_dur = Duration::from_millis(coalesce_cfg.idle_ms);
                let gap_dur = Duration::from_millis(coalesce_cfg.gap_ms);
                let max_dur = Duration::from_millis(coalesce_cfg.max_ms);
                let mut disconnected = false;
                loop {
                    if pending_reload.is_some() || pending_host_job.borrow().is_some() {
                        break;
                    }
                    let summary: Vec<(usize, bool, bool)> = pending
                        .iter()
                        .map(|j| {
                            (
                                j.prompt_ids.len(),
                                !j.images.is_empty(),
                                j.want_prompt_logprobs,
                            )
                        })
                        .collect();
                    if !short_prefill_coalesce_should_wait(&summary, n_lanes, short_batch_max_rows)
                    {
                        break;
                    }
                    let elapsed_total = start.elapsed();
                    if elapsed_total >= max_dur {
                        break;
                    }
                    let win = if pending.len() == 1 {
                        idle_dur
                    } else {
                        gap_dur
                    };
                    let elapsed_gap = last_arrival.elapsed();
                    if elapsed_gap >= win {
                        break;
                    }
                    let wait = (win - elapsed_gap).min(max_dur - elapsed_total);
                    match msg_rx.recv_timeout(wait) {
                        Ok(m) => {
                            let before = pending.len();
                            handle_admin(
                                m,
                                &mut engine,
                                &mut pending,
                                &active,
                                &mut use_drafter,
                                &mut prefix_cache_enabled,
                                &mut last_map_poll,
                                last_prefill_info,
                                decoded_tokens_total,
                                &mut pending_reload,
                            );
                            if pending.len() > before {
                                last_arrival = Instant::now();
                            }
                            while let Ok(m2) = msg_rx.try_recv() {
                                let b2 = pending.len();
                                handle_admin(
                                    m2,
                                    &mut engine,
                                    &mut pending,
                                    &active,
                                    &mut use_drafter,
                                    &mut prefix_cache_enabled,
                                    &mut last_map_poll,
                                    last_prefill_info,
                                    decoded_tokens_total,
                                    &mut pending_reload,
                                );
                                if pending.len() > b2 {
                                    last_arrival = Instant::now();
                                }
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => break,
                        Err(mpsc::RecvTimeoutError::Disconnected) => {
                            disconnected = true;
                            break;
                        }
                    }
                }
                if pending.len() >= 2 {
                    eprintln!(
                        "[{tag}-server] short-prefill-coalesce n={} wait_ms={:.1}",
                        pending.len(),
                        start.elapsed().as_secs_f64() * 1000.0
                    );
                }
                if disconnected {
                    break;
                }
            }
        }

        // 1.5. Atomic hot overlay reload between batches once all lanes drain.
        if pending_reload.is_some() && active.iter().all(|a| a.is_none()) {
            let (overlay_spec, reply) = pending_reload.take().unwrap();
            let resp = match engine.reload_overlay(overlay_spec.as_deref()) {
                Ok(rep) => {
                    for lm in &mut lane_meta {
                        lm.clear();
                    }
                    parked =
                        ParkedConvPool::new(cache_mib * 1024 * 1024, cache_convs, park_min_tok);
                    serde_json::json!({
                        "ok": true,
                        "overlay_path": rep.overlay_path,
                        "applied": rep.applied,
                        "total_keys": rep.total_keys,
                        "reloaded_targets": rep.reloaded_targets,
                        "elapsed_ms": rep.elapsed_ms.round(),
                    })
                    .to_string()
                }
                Err(e) => serde_json::json!({
                    "ok": false,
                    "error": format!("{e}"),
                })
                .to_string(),
            };
            let _ = reply.send(resp);
        }

        // 1.6. Exclusive host job once all lanes finish.
        if pending_reload.is_none()
            && pending_host_job.borrow().is_some()
            && active.iter().all(|a| a.is_none())
        {
            let (body, reply) = pending_host_job.borrow_mut().take().unwrap();
            for lm in &mut lane_meta {
                lm.clear();
            }
            parked = ParkedConvPool::new(cache_mib * 1024 * 1024, cache_convs, park_min_tok);
            let t_job = Instant::now();
            eprintln!("[{tag}-host] Host job started on the live engine");
            let resp = match host_job.as_mut() {
                Some(job) => job(&mut engine, &body),
                None => r#"{"ok":false,"error":"no host job handler"}"#.to_string(),
            };
            for lm in &mut lane_meta {
                lm.clear();
            }
            eprintln!(
                "[{tag}-host] Host job finished in {:.1}s ({} queued)",
                t_job.elapsed().as_secs_f64(),
                pending.len()
            );
            let _ = reply.send(resp);
        }

        // 2. Admit queued requests into idle lanes using live + parked prefix cache.
        while pending_reload.is_none() && pending_host_job.borrow().is_none() && !pending.is_empty()
        {
            let lane_busy: Vec<bool> = active.iter().map(|a| a.is_some()).collect();
            if lane_busy.iter().all(|&b| b) {
                break;
            }
            {
                let active_count = lane_busy.iter().filter(|&&b| b).count();
                if active_count > 0 {
                    let mut active_committed_pages = 0usize;
                    for (l, slot) in active.iter().enumerate() {
                        if let Some(ref act) = slot {
                            let cur_pages = engine.lane_allocated_pages(l);
                            let need_pages = match act.phase {
                                LanePhase::Prefill { .. } => cur_pages
                                    .max(act.job.prompt_ids.len().min(max_seq).div_ceil(page_tok)),
                                LanePhase::Decode { .. } => cur_pages,
                            };
                            active_committed_pages = active_committed_pages
                                .saturating_add(need_pages)
                                .saturating_add(headroom_pages);
                        }
                    }
                    let front_len = pending.front().unwrap().prompt_ids.len();
                    if front_len > 0 && front_len + 2 <= max_seq {
                        let job_prompt_pages = front_len.div_ceil(page_tok);
                        let pool_max_pages = engine.kv_pool_max_pages();
                        if !kv_admission_fits(
                            active_count,
                            active_committed_pages,
                            job_prompt_pages,
                            headroom_pages,
                            pool_max_pages,
                        ) {
                            let should_log = last_kv_defer_log
                                .map_or(true, |t| t.elapsed() >= Duration::from_secs(10));
                            if should_log {
                                eprintln!(
                                    "[{tag}-kv] Deferring queued prompt ({front_len} tok = {job_prompt_pages} pages): active lanes hold {active_committed_pages}/{pool_max_pages} pages (pool={} tok)",
                                    pool_max_pages * page_tok,
                                );
                                last_kv_defer_log = Some(Instant::now());
                            }
                            break;
                        }
                    }
                }
            }
            let job = pending.pop_front().unwrap();
            if job.prompt_ids.is_empty() {
                let _ = job.tx.send(TokEvent::Error("empty prompt".into()));
                continue;
            }
            if job.prompt_ids.len() + 2 > max_seq {
                let _ = job.tx.send(TokEvent::Error(format!(
                    "prompt {} exceeds max_seq {}",
                    job.prompt_ids.len(),
                    max_seq
                )));
                continue;
            }
            tick += 1;
            rebalanced_since_work = false;
            let use_pc = prefix_cache_enabled && job.cache_prompt && !job.want_prompt_logprobs;

            let Some((lane, live_reuse)) = select_idle_lane(
                &lane_meta,
                &lane_busy,
                &job.prompt_ids,
                use_pc,
                job.cache_salt.as_deref(),
            ) else {
                pending.push_front(job);
                break;
            };

            let park_hit = if use_pc {
                parked.find_best(&job.prompt_ids, live_reuse, job.cache_salt.as_deref())
            } else {
                None
            };

            let mut start_off = 0usize;
            let mut cached_tokens = 0usize;
            let mut exact_logits: Option<Vec<f32>> = None;

            if let Some((park_idx, park_reuse)) = park_hit {
                // Take the hit out BEFORE parking this lane: parking can evict entries and shift indices.
                let mut conv = parked.take(park_idx);
                park_lane_if_eligible(
                    &engine,
                    lane,
                    &mut lane_meta[lane],
                    &mut parked,
                    max_checkpoints,
                    &tag,
                );
                let _ = engine.reset_lane(lane);
                lane_meta[lane].clear();

                let lcp = common_prefix_len(&job.prompt_ids, &conv.tokens);
                if let Some(cp_idx) = best_checkpoint_in(&job.prompt_ids, lcp, &conv.checkpoints) {
                    let cp_pos = conv.checkpoints[cp_idx].pos();
                    let snap_pages = E::kv_snapshot_pages(&conv.kv);
                    reclaim_idle_kv_pages(
                        &mut engine,
                        &active,
                        &mut lane_meta,
                        &mut parked,
                        prefix_cache_enabled,
                        max_checkpoints,
                        Some(lane),
                        snap_pages,
                        &tag,
                    );
                    let ok_kv = engine.restore_kv_snapshot_lane(lane, &conv.kv).is_ok();
                    let ok_cp = ok_kv
                        && engine
                            .restore_checkpoint_lane(lane, &conv.checkpoints[cp_idx])
                            .is_ok();
                    if ok_cp {
                        if cp_pos == job.prompt_ids.len() {
                            exact_logits =
                                E::checkpoint_logits(&conv.checkpoints[cp_idx]).map(|s| s.to_vec());
                        }
                        conv.tokens.truncate(cp_pos);
                        conv.checkpoints.retain(|c| c.pos() <= cp_pos);
                        lane_meta[lane].cached_tokens = conv.tokens;
                        lane_meta[lane].checkpoints = conv.checkpoints;
                        lane_meta[lane].live_prompt_end = conv.prompt_end.min(cp_pos);
                        lane_meta[lane].live_resumes = conv.resumes + 1;
                        lane_meta[lane].cacheable = true;
                        lane_meta[lane].pre_parked = false;
                        lane_meta[lane].cache_salt = conv.cache_salt;
                        start_off = cp_pos;
                        cached_tokens = cp_pos;
                        pstats.park_hits += 1;
                        pstats.cached_tokens_total += cached_tokens as u64;
                        eprintln!(
                            "[{tag}-prefix] Unparked onto lane {lane}: reused {park_reuse}/{} tok",
                            job.prompt_ids.len()
                        );
                    } else {
                        let _ = engine.reset_lane(lane);
                        lane_meta[lane].clear();
                        pstats.misses += 1;
                    }
                } else {
                    pstats.misses += 1;
                }
            } else if live_reuse > 0 && lane_meta[lane].cache_salt == job.cache_salt {
                let lm = &mut lane_meta[lane];
                let lcp = common_prefix_len(&job.prompt_ids, &lm.cached_tokens);
                if lcp == lm.cached_tokens.len()
                    && lcp < job.prompt_ids.len()
                    && engine.lane_pos(lane) == lcp
                {
                    start_off = lcp;
                    cached_tokens = lcp;
                    lm.live_resumes += 1;
                    pstats.live_hits += 1;
                    pstats.cached_tokens_total += cached_tokens as u64;
                } else if let Some(cp_idx) = lm.best_checkpoint(&job.prompt_ids, lcp) {
                    let cp_pos = lm.checkpoints[cp_idx].pos();
                    let cp_clone = lm.checkpoints[cp_idx].clone();
                    if engine.restore_checkpoint_lane(lane, &cp_clone).is_ok() {
                        if cp_pos == job.prompt_ids.len() {
                            exact_logits = E::checkpoint_logits(&cp_clone).map(|s| s.to_vec());
                        }
                        lm.cached_tokens.truncate(cp_pos);
                        lm.pre_parked = false;
                        lm.checkpoints.retain(|c| c.pos() <= cp_pos);
                        lm.live_resumes += 1;
                        start_off = cp_pos;
                        cached_tokens = cp_pos;
                        pstats.live_hits += 1;
                        pstats.cached_tokens_total += cached_tokens as u64;
                    } else {
                        let _ = engine.reset_lane(lane);
                        lm.clear();
                        pstats.misses += 1;
                    }
                } else {
                    if prefix_cache_enabled {
                        park_lane_if_eligible(
                            &engine,
                            lane,
                            lm,
                            &mut parked,
                            max_checkpoints,
                            &tag,
                        );
                    }
                    let _ = engine.reset_lane(lane);
                    lm.clear();
                    pstats.misses += 1;
                }
            } else {
                if prefix_cache_enabled {
                    park_lane_if_eligible(
                        &engine,
                        lane,
                        &mut lane_meta[lane],
                        &mut parked,
                        max_checkpoints,
                        &tag,
                    );
                }
                let _ = engine.reset_lane(lane);
                lane_meta[lane].clear();
                pstats.misses += 1;
            }

            lane_meta[lane].last_used_tick = tick;
            lane_meta[lane].cacheable = use_pc;
            lane_meta[lane].pre_parked = false;
            lane_meta[lane].cache_salt = job.cache_salt.clone();
            {
                let target_len = (job.prompt_ids.len() + 2048).min(max_seq);
                let need_add = target_len
                    .div_ceil(page_tok)
                    .saturating_sub(engine.lane_allocated_pages(lane));
                reclaim_idle_kv_pages(
                    &mut engine,
                    &active,
                    &mut lane_meta,
                    &mut parked,
                    prefix_cache_enabled,
                    max_checkpoints,
                    Some(lane),
                    need_add,
                    &tag,
                );
                match engine.reserve_kv_for_prompt(lane, target_len) {
                    Ok(true) => {}
                    Ok(false) => {
                        let _ = job
                            .tx
                            .send(TokEvent::Error("KV pool exhausted before prefill".into()));
                        let _ = engine.reset_lane(lane);
                        lane_meta[lane].clear();
                        continue;
                    }
                    Err(e) => {
                        let msg = format!("{e}");
                        let _ = job.tx.send(TokEvent::Error(msg.clone()));
                        exit_if_gpu_context_lost(&msg);
                        let _ = engine.reset_lane(lane);
                        lane_meta[lane].clear();
                        continue;
                    }
                }
            }

            if !job.images.is_empty() && start_off < job.prompt_ids.len() {
                if let Err(e) = engine.prepare_lane_images(lane, &job.images, start_off) {
                    let msg = format!("{e}");
                    eprintln!("[{tag}-vision] lane={lane} encode error: {msg}");
                    let _ = job.tx.send(TokEvent::Error(msg.clone()));
                    exit_if_gpu_context_lost(&msg);
                    engine.clear_lane_images(lane);
                    let _ = engine.reset_lane(lane);
                    lane_meta[lane].clear();
                    continue;
                }
            }

            active[lane] = Some(ActiveJob {
                job,
                phase: LanePhase::Prefill {
                    off: start_off,
                    cached_tokens,
                    exact_logits,
                    chunk_count: 0,
                },
            });
        }

        // 3a. Step one chunk of Prefill on prefilling lanes using SRPF (Shortest Remaining Prefill First)
        // order, breaking ties FIFO by `submitted_at` then lane index.
        // When any lane is already decoding, cap long-prompt prefill to `SMALLTIDE_INTERLEAVE_PREFILL_CHUNK`
        // (default 4096) and step at most ONE long prefill chunk per tick so active decode streams
        // never hit multi-second visible gaps (e.g. staggered 4x16K C4), while short prompts (<= 512 tok)
        // still admit together cleanly for batched C=2..8 decode and pure cold prefill keeps full `pf_chunk_sz`.
        let pf_chunk_sz = engine.prefill_chunk().max(1);
        let interleave_chunk_cap = std::env::var("SMALLTIDE_INTERLEAVE_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .filter(|&v| v > 0)
            .unwrap_or_else(|| pf_chunk_sz.min(16384));
        let mut has_decoding_lane = active
            .iter()
            .any(|a| matches!(a, Some(ActiveJob { phase: LanePhase::Decode { .. }, .. })));
        let mut did_long_prefill_this_tick = false;
        let mut prefill_order: Vec<(usize, Instant, usize)> = (0..n_lanes)
            .filter_map(|lane| {
                if let Some(ActiveJob {
                    ref job,
                    phase: LanePhase::Prefill { off, .. },
                }) = active[lane]
                {
                    let rem_prompt = job.prompt_ids.len().saturating_sub(off);
                    Some((rem_prompt, job.submitted_at, lane))
                } else {
                    None
                }
            })
            .collect();
        prefill_order.sort_unstable();
        let finish_prefill =
            |lane: usize,
             n: usize,
             cached_tokens: usize,
             use_pc: bool,
             logits: &[f32],
             job: &mut ChatJob<E::Image>,
             engine: &E,
             lm: &mut LanePrefixState<E::Checkpoint>,
             last_pf: &mut Option<(usize, f64, f64)>|
             -> Option<LanePhase> {
                let pf_ms = job.submitted_at.elapsed().as_secs_f64() * 1000.0;
                let computed = n.saturating_sub(cached_tokens);
                if computed > 0 && pf_ms > 0.0 {
                    let tps = computed as f64 / (pf_ms / 1000.0);
                    *last_pf = Some((computed, tps, tps));
                }
                lm.live_prompt_end = n;
                if use_pc && n >= 64 {
                    if let Ok(cp) = engine.capture_checkpoint_lane(
                        lane,
                        lm.cached_tokens.clone(),
                        Some(logits.to_vec()),
                    ) {
                        lm.store_checkpoint(cp, max_checkpoints);
                    }
                }
                let first_temp = if job.started_in_think {
                    job.thinking_temperature
                } else {
                    job.temperature
                };
                let _ = job.tx.send(TokEvent::PrefillDone {
                    prompt_tokens: n,
                    cached_tokens,
                    prompt_ms: pf_ms,
                });
                if job.max_tokens == 0 {
                    let pf_eval = n.saturating_sub(cached_tokens);
                    let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                        pf_eval as f64 * 1000.0 / pf_ms
                    } else {
                        0.0
                    };
                    let _ = job.tx.send(TokEvent::Done {
                        prompt_tokens: n,
                        cached_tokens,
                        completion_tokens: 0,
                        prompt_ms: pf_ms,
                        predicted_ms: 0.0,
                        draft_n: 0,
                        draft_n_accepted: 0,
                        finish_reason: "length",
                    });
                    eprintln!(
                        "[{tag}-server] lane={lane} prompt={n} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen=0 (max_tokens=0)"
                    );
                    return None;
                }
                let first_tok = if job.started_in_think && job.reasoning_budget == Some(0) {
                    think_ids.end
                } else {
                    sample_from_logits_full(
                        logits,
                        first_temp,
                        job.top_p,
                        job.top_k,
                        job.min_p,
                        job.repetition_penalty,
                        &[],
                        &mut job.rng,
                    )
                };
                let is_stop = !job.ignore_eos && engine.is_stop_token(first_tok);
                if !is_stop {
                    if job.want_prompt_logprobs {
                        let lp = log_softmax_f32(logits, first_tok as usize);
                        if job.tx.send(TokEvent::GenLogprob(lp)).is_err() {
                            return None;
                        }
                    }
                    if job.tx.send(TokEvent::Token(first_tok)).is_err() {
                        return None;
                    }
                }
                if is_stop || job.max_tokens <= 1 {
                    let pf_eval = n.saturating_sub(cached_tokens);
                    let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                        pf_eval as f64 * 1000.0 / pf_ms
                    } else {
                        0.0
                    };
                    let _ = job.tx.send(TokEvent::Done {
                        prompt_tokens: n,
                        cached_tokens,
                        completion_tokens: usize::from(!is_stop),
                        prompt_ms: pf_ms,
                        predicted_ms: 0.0,
                        draft_n: 0,
                        draft_n_accepted: 0,
                        finish_reason: if is_stop { "stop" } else { "length" },
                    });
                    eprintln!(
                        "[{tag}-server] lane={lane} prompt={n} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen={}",
                        usize::from(!is_stop)
                    );
                    return None;
                }
                let mut in_think = job.started_in_think;
                if first_tok == think_ids.start {
                    in_think = true;
                } else if first_tok == think_ids.end
                    || think_ids.early_close == Some(first_tok)
                {
                    in_think = false;
                }
                let think_tokens = usize::from(in_think && first_tok != think_ids.start);
                let mut thermal = ThermalKickState::default();
                if in_think && first_tok != think_ids.start {
                    thermal.think_window.push(first_tok);
                }
                let st0 = engine.spec_stats();
                Some(LanePhase::Decode {
                    cur: first_tok,
                    generated: 1,
                    cached_tokens,
                    pf_ms,
                    t_dec: Instant::now(),
                    spec_drafted0: st0.drafted,
                    spec_accepted0: st0.accepted,
                    recent_tokens: vec![first_tok],
                    in_think,
                    think_tokens,
                    thermal,
                })
            };

        // Wave 15A: Batch simultaneous short prompts (`<= 512` tok, `2..=8` lanes, no images,
        // no logprobs, no intermediate checkpoint cuts) in one forward pass per group so C=4 / C=8
        // bursts avoid serial `8 x 180 ms` prefill stalls!
        let short_batch_max_rows = engine.short_prefill_batch_max_rows();
        let mut batched_done = vec![false; n_lanes];
        if short_batch_max_rows > 0 && prefill_order.len() >= 2 {
            loop {
                let mut candidates: Vec<(usize, usize)> = Vec::new();
                for &(_, _, lane) in &prefill_order {
                    if batched_done[lane] {
                        continue;
                    }
                    if let Some(ActiveJob {
                        ref job,
                        phase:
                            LanePhase::Prefill {
                                off,
                                exact_logits: None,
                                ..
                            },
                    }) = active[lane]
                    {
                        let n = job.prompt_ids.len();
                        let rem = n.saturating_sub(off);
                        let use_pc =
                            prefix_cache_enabled && job.cache_prompt && !job.want_prompt_logprobs;
                        let has_mid_cut = use_pc
                            && job.checkpoint_cuts.iter().any(|&c| c > off && c < n);
                        if rem >= 1
                            && rem <= SHORT_PREFILL_MAX_LANE_ROWS
                            && job.images.is_empty()
                            && !job.want_prompt_logprobs
                            && !has_mid_cut
                            && engine.can_batch_short_prefill(lane, rem)
                        {
                            candidates.push((lane, rem));
                        }
                    }
                }
                let batch_lanes =
                    select_short_prefill_batch(&candidates, 8, short_batch_max_rows);
                if batch_lanes.len() < 2 {
                    break;
                }
                for &lane in &batch_lanes {
                    batched_done[lane] = true;
                }
                let mut acts: Vec<(usize, ActiveJob<E::Image>, usize, usize)> =
                    Vec::with_capacity(batch_lanes.len());
                for &lane in &batch_lanes {
                    let Some(act) = active[lane].take() else {
                        continue;
                    };
                    let (off, cached_tokens) = match act.phase {
                        LanePhase::Prefill {
                            off, cached_tokens, ..
                        } => (off, cached_tokens),
                        _ => unreachable!(),
                    };
                    let rem = act.job.prompt_ids.len() - off;
                    let target_len = (engine.lane_pos(lane) + rem + page_tok).min(max_seq);
                    let need_add = target_len
                        .div_ceil(page_tok)
                        .saturating_sub(engine.lane_allocated_pages(lane));
                    reclaim_idle_kv_pages(
                        &mut engine,
                        &active,
                        &mut lane_meta,
                        &mut parked,
                        prefix_cache_enabled,
                        max_checkpoints,
                        Some(lane),
                        need_add,
                        &tag,
                    );
                    acts.push((lane, act, off, cached_tokens));
                }
                let t_short_batch = Instant::now();
                let batch_rows: usize = acts
                    .iter()
                    .map(|(_, act, off, _)| act.job.prompt_ids.len() - *off)
                    .sum();
                let batch_lanes_n = acts.len();
                let batch_res = {
                    let items: Vec<(usize, &[u32])> = acts
                        .iter()
                        .map(|(lane, act, off, _)| (*lane, &act.job.prompt_ids[*off..]))
                        .collect();
                    engine.prefill_short_batch(&items)
                };
                match batch_res {
                    Ok(logits_list) => {
                        eprintln!(
                            "[{tag}-server] short-prefill-batch lanes={batch_lanes_n} rows={batch_rows} ({:.1} ms)",
                            t_short_batch.elapsed().as_secs_f64() * 1000.0
                        );
                        for ((lane, mut act, off, cached_tokens), lg) in
                            acts.into_iter().zip(logits_list.into_iter())
                        {
                            let n = act.job.prompt_ids.len();
                            let use_pc = prefix_cache_enabled
                                && act.job.cache_prompt
                                && !act.job.want_prompt_logprobs;
                            lane_meta[lane]
                                .cached_tokens
                                .extend_from_slice(&act.job.prompt_ids[off..]);
                            engine.clear_lane_images(lane);
                            match finish_prefill(
                                lane,
                                n,
                                cached_tokens,
                                use_pc,
                                &lg,
                                &mut act.job,
                                &engine,
                                &mut lane_meta[lane],
                                &mut last_prefill_info,
                            ) {
                                Some(next_phase) => {
                                    if matches!(next_phase, LanePhase::Decode { .. }) {
                                        has_decoding_lane = true;
                                    }
                                    act.phase = next_phase;
                                    active[lane] = Some(act);
                                }
                                None => {
                                    lane_meta[lane].last_used_tick = tick;
                                }
                            }
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e}");
                        eprintln!("[{tag}-server] batched short prefill error: {msg}");
                        for (lane, act, _, _) in acts {
                            let _ = act.job.tx.send(TokEvent::Error(msg.clone()));
                            engine.clear_lane_images(lane);
                            let _ = engine.reset_lane(lane);
                            lane_meta[lane].clear();
                            lane_meta[lane].last_used_tick = tick;
                        }
                        exit_if_gpu_context_lost(&msg);
                    }
                }
            }
        }

        for (_, _, lane) in prefill_order {
            if batched_done[lane] {
                continue;
            }
            if has_decoding_lane && did_long_prefill_this_tick {
                break;
            }
            let Some(mut act) = active[lane].take() else {
                continue;
            };
            let mut keep_active = true;
            if let LanePhase::Prefill {
                off,
                cached_tokens,
                ref mut exact_logits,
                ref mut chunk_count,
            } = act.phase
            {
                let n = act.job.prompt_ids.len();
                let rem_prompt = n.saturating_sub(off);
                if has_decoding_lane && did_long_prefill_this_tick && rem_prompt > 512 {
                    active[lane] = Some(act);
                    break;
                }
                let use_pc =
                    prefix_cache_enabled && act.job.cache_prompt && !act.job.want_prompt_logprobs;

                if let Some(lg) = exact_logits.take() {
                    engine.clear_lane_images(lane);
                    match finish_prefill(
                        lane,
                        n,
                        cached_tokens,
                        use_pc,
                        &lg,
                        &mut act.job,
                        &engine,
                        &mut lane_meta[lane],
                        &mut last_prefill_info,
                    ) {
                        Some(next_phase) => act.phase = next_phase,
                        None => keep_active = false,
                    }
                } else {
                    *chunk_count += 1;
                    let next_chunk_count = *chunk_count;
                    if next_chunk_count > 1 && next_chunk_count % 4 == 0 && act.job.tx.send(TokEvent::Heartbeat).is_err() {
                        engine.clear_lane_images(lane);
                        let _ = engine.reset_lane(lane);
                        lane_meta[lane].clear();
                        lane_meta[lane].last_used_tick = tick;
                        continue;
                    }
                    let mut handled_prompt_lps = false;
                    if act.job.want_prompt_logprobs && off == 0 {
                        let target_len = (engine.lane_pos(lane) + n + page_tok).min(max_seq);
                        let need_add = target_len
                            .div_ceil(page_tok)
                            .saturating_sub(engine.lane_allocated_pages(lane));
                        reclaim_idle_kv_pages(
                            &mut engine,
                            &active,
                            &mut lane_meta,
                            &mut parked,
                            prefix_cache_enabled,
                            max_checkpoints,
                            Some(lane),
                            need_add,
                            &tag,
                        );
                        match engine.prefill_prompt_logprobs_lane(lane, &act.job.prompt_ids) {
                            Ok(Some((prompt_lps, last_logits))) => {
                                lane_meta[lane]
                                    .cached_tokens
                                    .extend_from_slice(&act.job.prompt_ids);
                                let _ = act.job.tx.send(TokEvent::PromptLogprobs(prompt_lps));
                                engine.clear_lane_images(lane);
                                match finish_prefill(
                                    lane,
                                    n,
                                    cached_tokens,
                                    use_pc,
                                    &last_logits,
                                    &mut act.job,
                                    &engine,
                                    &mut lane_meta[lane],
                                    &mut last_prefill_info,
                                ) {
                                    Some(next_phase) => act.phase = next_phase,
                                    None => keep_active = false,
                                }
                                handled_prompt_lps = true;
                            }
                            Ok(None) => {
                                // Engine does not implement prompt logprobs; fall through to normal prefill.
                            }
                            Err(e) => {
                                let msg = format!("{e}");
                                eprintln!(
                                    "[{tag}-server] lane={lane} prompt-logprobs prefill error: {msg}"
                                );
                                let _ = act.job.tx.send(TokEvent::Error(msg.clone()));
                                exit_if_gpu_context_lost(&msg);
                                engine.clear_lane_images(lane);
                                let _ = engine.reset_lane(lane);
                                lane_meta[lane].clear();
                                keep_active = false;
                                handled_prompt_lps = true;
                            }
                        }
                    }
                    if handled_prompt_lps {
                        // Already finished or errored above.
                    } else {
                        let chunk_limit = if has_decoding_lane && rem_prompt > 512 {
                            pf_chunk_sz.min(interleave_chunk_cap)
                        } else {
                            pf_chunk_sz
                        };
                        let mut take = rem_prompt.min(chunk_limit);
                        if take > 512 {
                            did_long_prefill_this_tick = true;
                        }
                        let mut hit_cut = false;
                        if use_pc {
                            if let Some(&next_cut) =
                                act.job.checkpoint_cuts.iter().find(|&&c| c > off && c < n)
                            {
                                if off + take >= next_cut {
                                    take = next_cut - off;
                                    hit_cut = true;
                                }
                            }
                        }
                        let is_last = off + take == n;
                        let chunk = &act.job.prompt_ids[off..off + take];
                        {
                            let target_len =
                                (engine.lane_pos(lane) + chunk.len() + page_tok).min(max_seq);
                            let need_add = target_len
                                .div_ceil(page_tok)
                                .saturating_sub(engine.lane_allocated_pages(lane));
                            reclaim_idle_kv_pages(
                                &mut engine,
                                &active,
                                &mut lane_meta,
                                &mut parked,
                                prefix_cache_enabled,
                                max_checkpoints,
                                Some(lane),
                                need_add,
                                &tag,
                            );
                        }
                        match engine.prefill_chunk_lane(lane, chunk, is_last) {
                            Ok(opt_logits) => {
                                lane_meta[lane].cached_tokens.extend_from_slice(chunk);
                                lane_meta[lane].pre_parked = false;
                                if hit_cut && !is_last {
                                    if let Ok(cp) = engine.capture_checkpoint_lane(
                                        lane,
                                        lane_meta[lane].cached_tokens.clone(),
                                        None,
                                    ) {
                                        lane_meta[lane].store_checkpoint(cp, max_checkpoints);
                                    }
                                }
                                if is_last {
                                    engine.clear_lane_images(lane);
                                    let lg = opt_logits.unwrap();
                                    match finish_prefill(
                                        lane,
                                        n,
                                        cached_tokens,
                                        use_pc,
                                        &lg,
                                        &mut act.job,
                                        &engine,
                                        &mut lane_meta[lane],
                                        &mut last_prefill_info,
                                    ) {
                                        Some(next_phase) => {
                                            if matches!(next_phase, LanePhase::Decode { .. }) {
                                                has_decoding_lane = true;
                                            }
                                            act.phase = next_phase;
                                        }
                                        None => keep_active = false,
                                    }
                                } else {
                                    act.phase = LanePhase::Prefill {
                                        off: off + take,
                                        cached_tokens,
                                        exact_logits: None,
                                        chunk_count: next_chunk_count,
                                    };
                                }
                            }
                            Err(e) => {
                                let msg = format!("{e}");
                                eprintln!("[{tag}-server] lane={lane} prefill error: {msg}");
                                let _ = act.job.tx.send(TokEvent::Error(msg.clone()));
                                exit_if_gpu_context_lost(&msg);
                                engine.clear_lane_images(lane);
                                let _ = engine.reset_lane(lane);
                                lane_meta[lane].clear();
                                keep_active = false;
                            }
                        }
                    }
                }
            }
            if keep_active {
                active[lane] = Some(act);
            } else {
                lane_meta[lane].last_used_tick = tick;
            }
        }

        // 3b. Step all Decode lanes (1-lane speculative or 2..=8-lane batched decode).
        let decode_lanes: Vec<usize> = (0..n_lanes)
            .filter(|&l| matches!(active[l], Some(ActiveJob { phase: LanePhase::Decode { .. }, .. })))
            .collect();

        let mut finalize_emitted_lane = |lane: usize,
                                         mut act: ActiveJob<E::Image>,
                                         emitted: &[u32],
                                         emitted_lps: Option<&[f32]>,
                                         engine: &E,
                                         lm: &mut LanePrefixState<E::Checkpoint>|
         -> Option<ActiveJob<E::Image>> {
            decoded_tokens_total += emitted.len() as u64;
            let LanePhase::Decode {
                mut cur,
                mut generated,
                cached_tokens,
                pf_ms,
                t_dec,
                spec_drafted0,
                spec_accepted0,
                mut recent_tokens,
                mut in_think,
                mut think_tokens,
                mut thermal,
            } = act.phase
            else {
                return Some(act);
            };
            let tk_enabled = thermal_kick_enabled();
            let tk_tokens = thermal_kick_tokens();
            let tk_delta = thermal_kick_delta();
            lm.cached_tokens.push(cur);
            lm.pre_parked = false;
            if emitted.len() > 1 {
                lm.cached_tokens.extend_from_slice(&emitted[..emitted.len() - 1]);
            }
            debug_assert_eq!(lm.cached_tokens.len(), engine.lane_pos(lane));

            let mut finished = false;
            let mut finish_reason = "length";
            let mut finish_detail = "max_tokens";
            let mut disconnected = false;

            for (emit_idx, &tid) in emitted.iter().enumerate() {
                if generated >= act.job.max_tokens {
                    finished = true;
                    finish_reason = "length";
                    finish_detail = "max_tokens";
                    break;
                }
                cur = tid;
                if tid == think_ids.start {
                    in_think = true;
                    think_tokens = 0;
                    thermal.reset_think();
                } else if tid == think_ids.end || think_ids.early_close == Some(tid) {
                    in_think = false;
                    thermal.reset_think();
                } else if in_think {
                    think_tokens += 1;
                    if let Some((reason, ktemp, kcnt)) = thermal.on_think_token(
                        tid,
                        act.job.thinking_temperature,
                        tk_enabled,
                        tk_tokens,
                        tk_delta,
                    ) {
                        eprintln!(
                            "[{tag}-server] lane={lane} thermal-kick #{kcnt} ({reason}): temp {:.2} -> {ktemp:.2} for {tk_tokens} tok",
                            act.job.thinking_temperature
                        );
                    }
                }
                if !act.job.ignore_eos && engine.is_stop_token(tid) {
                    finished = true;
                    finish_reason = "stop";
                    finish_detail = "eos_token";
                    break;
                }
                generated += 1;
                if recent_tokens.len() >= 256 {
                    recent_tokens.remove(0);
                }
                recent_tokens.push(tid);
                if let Some(lp) = emitted_lps.and_then(|s| s.get(emit_idx).copied()) {
                    if act.job.tx.send(TokEvent::GenLogprob(lp)).is_err() {
                        disconnected = true;
                        break;
                    }
                }
                if act.job.tx.send(TokEvent::Token(tid)).is_err()
                    || (generated % 64 == 0 && act.job.tx.send(TokEvent::Heartbeat).is_err())
                {
                    disconnected = true;
                    break;
                }
                if generated >= act.job.max_tokens {
                    finished = true;
                    finish_reason = "length";
                    finish_detail = "max_tokens";
                    break;
                }
            }

            if !finished && engine.lane_pos(lane) + 2 >= max_seq {
                finished = true;
                finish_reason = "length";
                finish_detail = "max_seq";
            }

            if disconnected {
                let dec_s = t_dec.elapsed().as_secs_f64();
                let dec_n = generated.saturating_sub(1);
                let pf_eval = act.job.prompt_ids.len().saturating_sub(cached_tokens);
                let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                    pf_eval as f64 * 1000.0 / pf_ms
                } else {
                    0.0
                };
                eprintln!(
                    "[{tag}-server] lane={lane} prompt={} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen={generated} ({:.1} tok/s) finish=disconnected pos={}/{max_seq} max_tokens={} ({})",
                    act.job.prompt_ids.len(),
                    dec_n as f64 / dec_s.max(1e-6),
                    engine.lane_pos(lane),
                    act.job.max_tokens,
                    if act.job.max_tokens_from_client { "client" } else { "default" },
                );
                None
            } else if finished {
                let use_pc = prefix_cache_enabled && act.job.cache_prompt;
                if use_pc
                    && engine.lane_pos(lane) > lm.live_prompt_end
                    && engine.lane_pos(lane) == lm.cached_tokens.len()
                {
                    if let Ok(cp) =
                        engine.capture_checkpoint_lane(lane, lm.cached_tokens.clone(), None)
                    {
                        lm.store_checkpoint(cp, max_checkpoints);
                    }
                }
                let dec_s = t_dec.elapsed().as_secs_f64();
                let dec_n = generated.saturating_sub(1);
                let pf_eval = act.job.prompt_ids.len().saturating_sub(cached_tokens);
                let pf_tps = if pf_eval > 0 && pf_ms > 0.0 {
                    pf_eval as f64 * 1000.0 / pf_ms
                } else {
                    0.0
                };
                let st_now = engine.spec_stats();
                let draft_n = st_now.drafted.saturating_sub(spec_drafted0);
                let draft_n_accepted = st_now.accepted.saturating_sub(spec_accepted0);
                let _ = act.job.tx.send(TokEvent::Done {
                    prompt_tokens: act.job.prompt_ids.len(),
                    cached_tokens,
                    completion_tokens: generated,
                    prompt_ms: pf_ms,
                    predicted_ms: dec_s * 1000.0,
                    draft_n,
                    draft_n_accepted,
                    finish_reason,
                });
                eprintln!(
                    "[{tag}-server] lane={lane} prompt={} (cached={cached_tokens}, {pf_ms:.0} ms, {pf_tps:.1} tok/s) gen={generated} ({:.1} tok/s) finish={finish_reason}({finish_detail}, last_tok={cur}) pos={}/{max_seq} max_tokens={} ({})",
                    act.job.prompt_ids.len(),
                    dec_n as f64 / dec_s.max(1e-6),
                    engine.lane_pos(lane),
                    act.job.max_tokens,
                    if act.job.max_tokens_from_client { "client" } else { "default" },
                );
                if think_ids.warn_eos == Some(cur) {
                    let tail_n = recent_tokens.len().min(24);
                    let tail_ids = &recent_tokens[recent_tokens.len() - tail_n..];
                    let mut tail_bytes = Vec::new();
                    for &t in tail_ids {
                        tail_bytes.extend_from_slice(tok_worker.token_bytes(t));
                    }
                    eprintln!(
                        "[{tag}-server] WARNING: unexpected stop token ({cur}) after gen={generated}: last_{tail_n}_ids={tail_ids:?} text={:?}",
                        String::from_utf8_lossy(&tail_bytes),
                    );
                }
                None
            } else {
                act.phase = LanePhase::Decode {
                    cur,
                    generated,
                    cached_tokens,
                    pf_ms,
                    t_dec,
                    spec_drafted0,
                    spec_accepted0,
                    recent_tokens,
                    in_think,
                    think_tokens,
                    thermal,
                };
                Some(act)
            }
        };

        let spec_blk = engine.drafter_block_len().max(1);
        if decode_lanes.len() == 1 {
            let lane = decode_lanes[0];
            if let Some(mut act) = active[lane].take() {
                {
                    let target_len = (engine.lane_pos(lane) + spec_blk + 2).min(max_seq);
                    let need_add = target_len
                        .div_ceil(page_tok)
                        .saturating_sub(engine.lane_allocated_pages(lane));
                    reclaim_idle_kv_pages(
                        &mut engine,
                        &active,
                        &mut lane_meta,
                        &mut parked,
                        prefix_cache_enabled,
                        max_checkpoints,
                        Some(lane),
                        need_add,
                        &tag,
                    );
                }
                let step_res = if let LanePhase::Decode {
                    cur,
                    ref recent_tokens,
                    in_think,
                    think_tokens,
                    ref thermal,
                    ..
                } = act.phase
                {
                    let force_close_think =
                        in_think && act.job.reasoning_budget.is_some_and(|b| think_tokens >= b);
                    let near_budget = in_think
                        && act
                            .job
                            .reasoning_budget
                            .is_some_and(|b| think_tokens + spec_blk >= b);
                    let active_think_temp = thermal.effective_temp(
                        true,
                        act.job.thinking_temperature,
                        act.job.temperature,
                    );
                    let step_temp = thermal.effective_temp(
                        in_think,
                        act.job.thinking_temperature,
                        act.job.temperature,
                    );
                    let has_rep = (act.job.repetition_penalty - 1.0).abs() > 1e-4;
                    if force_close_think {
                        engine
                            .decode_step_greedy_lane(lane, cur)
                            .map(|_| (vec![think_ids.end], None))
                    } else if act.job.want_prompt_logprobs {
                        let recent = recent_tokens.clone();
                        engine.decode_step_lane(lane, cur).map(|lg| {
                            let tid = sample_from_logits_full(
                                &lg,
                                step_temp,
                                act.job.top_p,
                                act.job.top_k,
                                act.job.min_p,
                                act.job.repetition_penalty,
                                &recent,
                                &mut act.job.rng,
                            );
                            let lp = log_softmax_f32(&lg, tid as usize);
                            (vec![tid], Some(vec![lp]))
                        })
                    } else if use_drafter && !has_rep && !near_budget {
                        let phase = PhaseTempConfig {
                            in_think,
                            think_temp: active_think_temp,
                            answer_temp: act.job.temperature,
                            think_start_id: think_ids.start,
                            think_end_id: think_ids.end,
                            early_close_id: think_ids.early_close,
                        };
                        engine
                            .speculative_step_phase_lane(
                                lane,
                                cur,
                                phase,
                                act.job.top_p,
                                act.job.top_k,
                                act.job.min_p,
                                &mut act.job.rng,
                            )
                            .map(|v| (v, None))
                    } else if step_temp <= 1e-4 && !has_rep {
                        engine
                            .decode_step_greedy_lane(lane, cur)
                            .map(|t| (vec![t], None))
                    } else {
                        let recent = recent_tokens.clone();
                        engine.decode_step_lane(lane, cur).map(|lg| {
                            (
                                vec![sample_from_logits_full(
                                    &lg,
                                    step_temp,
                                    act.job.top_p,
                                    act.job.top_k,
                                    act.job.min_p,
                                    act.job.repetition_penalty,
                                    &recent,
                                    &mut act.job.rng,
                                )],
                                None,
                            )
                        })
                    }
                } else {
                    Ok((Vec::new(), None))
                };
                match step_res {
                    Ok((emitted, emitted_lps)) => {
                        if let Some(next_act) = finalize_emitted_lane(
                            lane,
                            act,
                            &emitted,
                            emitted_lps.as_deref(),
                            &engine,
                            &mut lane_meta[lane],
                        ) {
                            active[lane] = Some(next_act);
                        } else {
                            lane_meta[lane].last_used_tick = tick;
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e}");
                        eprintln!("[{tag}-server] lane={lane} decode error: {msg}");
                        let _ = act.job.tx.send(TokEvent::Error(msg.clone()));
                        exit_if_gpu_context_lost(&msg);
                        let _ = engine.reset_lane(lane);
                        lane_meta[lane].clear();
                        lane_meta[lane].last_used_tick = tick;
                    }
                }
            }
        } else if decode_lanes.len() >= 2 {
            for chunk_lanes in decode_lanes.chunks(8) {
                let mut taken: Vec<(usize, ActiveJob<E::Image>)> =
                    Vec::with_capacity(chunk_lanes.len());
                for &lane in chunk_lanes {
                    if let Some(act) = active[lane].take() {
                        taken.push((lane, act));
                    }
                }
                if taken.is_empty() {
                    continue;
                }
                let spec_d = if use_drafter && engine.supports_batched_speculative() {
                    engine.batched_spec_depth(taken.len())
                } else {
                    0
                };
                let all_spec_eligible = spec_d > 0
                    && taken.iter().all(|(lane, act)| {
                        let LanePhase::Decode {
                            generated,
                            in_think,
                            think_tokens,
                            ..
                        } = act.phase
                        else {
                            return false;
                        };
                        let near_budget = in_think
                            && act
                                .job
                                .reasoning_budget
                                .is_some_and(|b| think_tokens + spec_d + 1 >= b);
                        !act.job.want_prompt_logprobs
                            && (act.job.repetition_penalty - 1.0).abs() <= 1e-4
                            && !near_budget
                            && generated + spec_d + 1 <= act.job.max_tokens
                            && engine.lane_pos(*lane) + spec_d + 2 <= max_seq
                    });

                let mut use_batch_spec = false;
                if all_spec_eligible {
                    let spec_need_pages: usize = taken
                        .iter()
                        .map(|(l, _)| {
                            (engine.lane_pos(*l) + spec_d + 2)
                                .min(max_seq)
                                .div_ceil(page_tok)
                                .saturating_sub(engine.lane_allocated_pages(*l))
                        })
                        .sum();
                    reclaim_idle_kv_pages(
                        &mut engine,
                        &active,
                        &mut lane_meta,
                        &mut parked,
                        prefix_cache_enabled,
                        max_checkpoints,
                        None,
                        spec_need_pages,
                        &tag,
                    );
                    if spec_need_pages
                        <= engine.kv_pool_free_pages() + engine.elastic_kv_growable_pages()
                    {
                        use_batch_spec = true;
                    }
                }

                if use_batch_spec {
                    let min_ps: Vec<f32> = taken.iter().map(|(_, act)| act.job.min_p).collect();
                    let phases: Vec<PhaseTempConfig> = taken
                        .iter()
                        .map(|(_, act)| {
                            let LanePhase::Decode {
                                in_think,
                                ref thermal,
                                ..
                            } = act.phase
                            else {
                                unreachable!()
                            };
                            let active_think_temp = thermal.effective_temp(
                                true,
                                act.job.thinking_temperature,
                                act.job.temperature,
                            );
                            PhaseTempConfig {
                                in_think,
                                think_temp: active_think_temp,
                                answer_temp: act.job.temperature,
                                think_start_id: think_ids.start,
                                think_end_id: think_ids.end,
                                early_close_id: think_ids.early_close,
                            }
                        })
                        .collect();
                    let mut reqs: Vec<BatchDecodeReq<'_>> = taken
                        .iter()
                        .map(|(lane, act)| {
                            let LanePhase::Decode {
                                cur,
                                ref recent_tokens,
                                in_think,
                                ref thermal,
                                ..
                            } = act.phase
                            else {
                                unreachable!()
                            };
                            let step_temp = thermal.effective_temp(
                                in_think,
                                act.job.thinking_temperature,
                                act.job.temperature,
                            );
                            BatchDecodeReq {
                                lane: *lane,
                                token: cur,
                                temperature: step_temp,
                                top_p: act.job.top_p,
                                top_k: act.job.top_k,
                                repetition_penalty: act.job.repetition_penalty,
                                recent_tokens: recent_tokens.as_slice(),
                                rng_state: act.job.rng,
                            }
                        })
                        .collect();
                    let batch_res = engine.speculative_step_batch(&mut reqs, &phases, &min_ps);
                    let updated_rngs: Vec<u64> = reqs.iter().map(|r| r.rng_state).collect();
                    drop(reqs);

                    match batch_res {
                        Ok(emitted_all) => {
                            for ((lane, mut act), (emitted, new_rng)) in
                                taken.into_iter().zip(emitted_all.into_iter().zip(updated_rngs))
                            {
                                act.job.rng = new_rng;
                                if let Some(next_act) = finalize_emitted_lane(
                                    lane,
                                    act,
                                    &emitted,
                                    None,
                                    &engine,
                                    &mut lane_meta[lane],
                                ) {
                                    active[lane] = Some(next_act);
                                } else {
                                    lane_meta[lane].last_used_tick = tick;
                                }
                            }
                        }
                        Err(e) => {
                            let msg = format!("{e}");
                            eprintln!("[{tag}-server] batched speculative decode error: {msg}");
                            for (lane, act) in taken {
                                let _ = act.job.tx.send(TokEvent::Error(msg.clone()));
                                if !is_gpu_context_lost(&msg) {
                                    let _ = engine.reset_lane(lane);
                                }
                                lane_meta[lane].clear();
                                lane_meta[lane].last_used_tick = tick;
                            }
                            exit_if_gpu_context_lost(&msg);
                        }
                    }
                    continue;
                }

                let total_need_pages: usize = taken
                    .iter()
                    .map(|(l, _)| {
                        (engine.lane_pos(*l) + 1)
                            .min(max_seq)
                            .div_ceil(page_tok)
                            .saturating_sub(engine.lane_allocated_pages(*l))
                    })
                    .sum();
                reclaim_idle_kv_pages(
                    &mut engine,
                    &active,
                    &mut lane_meta,
                    &mut parked,
                    prefix_cache_enabled,
                    max_checkpoints,
                    None,
                    total_need_pages,
                    &tag,
                );
                if total_need_pages
                    > engine.kv_pool_free_pages() + engine.elastic_kv_growable_pages()
                {
                    let mut avail =
                        engine.kv_pool_free_pages() + engine.elastic_kv_growable_pages();
                    let mut kept: Vec<(usize, ActiveJob<E::Image>)> =
                        Vec::with_capacity(taken.len());
                    let st_now = engine.spec_stats();
                    for (lane, act) in taken {
                        let need = (engine.lane_pos(lane) + 1)
                            .min(max_seq)
                            .div_ceil(page_tok)
                            .saturating_sub(engine.lane_allocated_pages(lane));
                        if need <= avail {
                            avail -= need;
                            kept.push((lane, act));
                        } else {
                            let (generated, cached_tokens, pf_ms, t_dec, spec_d0, spec_a0) =
                                match act.phase {
                                    LanePhase::Decode {
                                        generated,
                                        cached_tokens,
                                        pf_ms,
                                        t_dec,
                                        spec_drafted0,
                                        spec_accepted0,
                                        ..
                                    } => (
                                        generated,
                                        cached_tokens,
                                        pf_ms,
                                        t_dec,
                                        spec_drafted0,
                                        spec_accepted0,
                                    ),
                                    LanePhase::Prefill { .. } => (0, 0, 0.0, Instant::now(), 0, 0),
                                };
                            let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
                            let draft_n = st_now.drafted.saturating_sub(spec_d0);
                            let draft_n_accepted = st_now.accepted.saturating_sub(spec_a0);
                            eprintln!(
                                "[{tag}-kv] lane={lane} reached shared KV pool limit ({} tok); finishing gracefully (gen={generated})",
                                engine.kv_pool_tokens()
                            );
                            let _ = act.job.tx.send(TokEvent::Done {
                                prompt_tokens: act.job.prompt_ids.len(),
                                cached_tokens,
                                completion_tokens: generated,
                                prompt_ms: pf_ms,
                                predicted_ms: dec_ms,
                                draft_n,
                                draft_n_accepted,
                                finish_reason: "length",
                            });
                            let _ = engine.reset_lane(lane);
                            lane_meta[lane].clear();
                            lane_meta[lane].last_used_tick = tick;
                            avail = engine.kv_pool_free_pages() + engine.elastic_kv_growable_pages();
                        }
                    }
                    taken = kept;
                    if taken.is_empty() {
                        continue;
                    }
                }
                let min_ps: Vec<f32> = taken.iter().map(|(_, act)| act.job.min_p).collect();
                let mut reqs: Vec<BatchDecodeReq<'_>> = taken
                    .iter()
                    .map(|(lane, act)| {
                        let LanePhase::Decode {
                            cur,
                            ref recent_tokens,
                            in_think,
                            ref thermal,
                            ..
                        } = act.phase
                        else {
                            unreachable!()
                        };
                        let step_temp = thermal.effective_temp(
                            in_think,
                            act.job.thinking_temperature,
                            act.job.temperature,
                        );
                        BatchDecodeReq {
                            lane: *lane,
                            token: cur,
                            temperature: step_temp,
                            top_p: act.job.top_p,
                            top_k: act.job.top_k,
                            repetition_penalty: act.job.repetition_penalty,
                            recent_tokens: recent_tokens.as_slice(),
                            rng_state: act.job.rng,
                        }
                    })
                    .collect();
                let batch_res = engine.decode_step_batch(&mut reqs, &min_ps);
                let updated_rngs: Vec<u64> = reqs.iter().map(|r| r.rng_state).collect();
                drop(reqs);

                match batch_res {
                    Ok(next_toks) => {
                        for ((lane, mut act), (tok_id, new_rng)) in
                            taken.into_iter().zip(next_toks.into_iter().zip(updated_rngs))
                        {
                            act.job.rng = new_rng;
                            let force_close_think = matches!(
                                act.phase,
                                LanePhase::Decode { in_think: true, think_tokens, .. }
                                    if act.job.reasoning_budget.is_some_and(|b| think_tokens >= b)
                            );
                            let out_tok = if force_close_think {
                                think_ids.end
                            } else {
                                tok_id
                            };
                            if let Some(next_act) = finalize_emitted_lane(
                                lane,
                                act,
                                &[out_tok],
                                None,
                                &engine,
                                &mut lane_meta[lane],
                            ) {
                                active[lane] = Some(next_act);
                            } else {
                                lane_meta[lane].last_used_tick = tick;
                            }
                        }
                    }
                    Err(e) => {
                        let msg = format!("{e}");
                        eprintln!("[{tag}-server] batched decode error: {msg}");
                        for (lane, act) in taken {
                            let _ = act.job.tx.send(TokEvent::Error(msg.clone()));
                            if !is_gpu_context_lost(&msg) {
                                let _ = engine.reset_lane(lane);
                            }
                            lane_meta[lane].clear();
                            lane_meta[lane].last_used_tick = tick;
                        }
                        exit_if_gpu_context_lost(&msg);
                    }
                }
            }
        }

        // Periodic mid-stream rebalance on paged 16 GB GPUs (skipped when doorbell/CPU-miss windowing
        // already adapts continuously inside the pager).
        let tm = engine.tide_metrics();
        if !tm.all_resident
            && !tm.auto_window_active
            && periodic_rebalance_swaps > 0
            && !decode_lanes.is_empty()
        {
            decode_steps_since_rebalance += 1;
            if decode_steps_since_rebalance >= 64 {
                decode_steps_since_rebalance = 0;
                if let Err(e) = engine.adaptive_rebalance(periodic_rebalance_swaps) {
                    eprintln!("[{tag}-server] periodic rebalance error: {e}");
                    exit_if_gpu_context_lost(&e.to_string());
                }
            }
        }

        *stats_json.lock().unwrap() = format_tide_stats(&engine, &pstats, &parked);
    }
}

// -----------------------------------------------------------------------------------------------
// Shared KL-Divergence & Speculative Speed Evaluation Harness
// -----------------------------------------------------------------------------------------------

fn prefill_prompt_lane0<E: HybridServingEngine>(
    engine: &mut E,
    ids: &[u32],
) -> smalltide_core::Result<Vec<f32>> {
    let chunk_sz = engine.prefill_chunk().max(1);
    let mut off = 0usize;
    loop {
        let take = (ids.len() - off).min(chunk_sz);
        let is_last = off + take == ids.len();
        let out = engine.prefill_chunk_lane(0, &ids[off..off + take], is_last)?;
        off += take;
        if is_last {
            return Ok(out.unwrap_or_default());
        }
    }
}

/// Teacher-forced exact full-vocabulary KL divergence, Top-1/Top-5 agreement, Perplexity, and
/// real speculative decode throughput benchmark across multi-domain passages.
pub fn run_kl_eval<E: HybridServingEngine, F: ChatFormatter>(
    engine: &mut E,
    tok: &BpeTokenizer,
    formatter: &F,
    kl_dump: Option<&str>,
    kl_eval: Option<&str>,
    kl_corpus: Option<&str>,
) {
    let raw_corpus = if let Some(path) = kl_corpus {
        std::fs::read_to_string(path).expect("read --kl-corpus file")
    } else {
        concat!(
            "Explain how a lock-free single-producer single-consumer ring buffer works in Rust with Acquire and Release memory ordering, 64-byte cache-line padding to prevent false sharing between producer and consumer cores, power-of-two index masking, and zero heap allocation after initialization. Include an example struct layout using CachePadded<AtomicUsize> and unsafe UnsafeCell slots, and explain why relaxed loads of the local shadow cursor avoid unnecessary cache-coherence traffic on x86_64 and aarch64.",
            "\n===PASSAGE===\n",
            "現代の大規模MoE（Mixture-of-Experts）言語モデル推論において、VRAM・ホストDRAM・NVMe Direct I/Oを組み合わせた3階層エキスパートページングと、64トークン単位のElastic Paged KVキャッシュを統合することで、32GBクラスのコンシューマGPUでも95B〜120B規模のモデルを高スループットかつ低KLダイバージェンスでストリーミング実行できる理由を、PCIe帯域幅と計算オーバーラップの観点から詳しく解説してください。",
            "\n===PASSAGE===\n",
            "Consider a hybrid sequence model combining Gated DeltaProduct linear recurrence with multi-Householder orthogonal state transitions and Sparse Multi-Query Attention driven by a low-dimensional Lightning Indexer selecting the top-2048 historical keys. Derive the asymptotic per-token memory footprint and arithmetic intensity during prefill versus autoregressive speculative verification of depth three."
        ).to_string()
    };
    let passages: Vec<Vec<u32>> = raw_corpus
        .split("\n===PASSAGE===\n")
        .map(|p| tok.encode(p.trim()))
        .filter(|ids| ids.len() >= 48)
        .collect();
    assert!(
        !passages.is_empty(),
        "kl corpus must contain at least one passage >= 48 tokens"
    );

    let vocab = engine.vocab_size();
    let total_eval_tokens: usize = passages.iter().map(|ids| ids.len() - 32).sum();
    eprintln!(
        "[kl-eval] Corpus: {} passages, {} teacher-forced decode tokens (vocab={vocab})",
        passages.len(),
        total_eval_tokens
    );

    let log_softmax_stats = |logits: &[f32]| -> (f64, u32, [u32; 5]) {
        let mut max_v = f32::NEG_INFINITY;
        let mut top5 = [(f32::NEG_INFINITY, 0u32); 5];
        for (i, &v) in logits.iter().enumerate() {
            if v > max_v {
                max_v = v;
            }
            if v > top5[4].0 {
                top5[4] = (v, i as u32);
                let mut j = 4usize;
                while j > 0 && top5[j].0 > top5[j - 1].0 {
                    top5.swap(j, j - 1);
                    j -= 1;
                }
            }
        }
        let m = max_v as f64;
        let mut sum = 0.0f64;
        for &v in logits {
            sum += ((v as f64) - m).exp();
        }
        let lse = m + sum.ln();
        let top5_ids = [top5[0].1, top5[1].1, top5[2].1, top5[3].1, top5[4].1];
        (lse, top5_ids[0], top5_ids)
    };

    if let Some(dump_path) = kl_dump {
        let file = std::fs::File::create(dump_path).expect("create --kl-dump file");
        let mut w = std::io::BufWriter::with_capacity(8 * 1024 * 1024, file);
        w.write_all(&(total_eval_tokens as u32).to_le_bytes()).unwrap();
        w.write_all(&(vocab as u32).to_le_bytes()).unwrap();

        let mut nll_sum = 0.0f64;
        let mut n_tok = 0usize;
        let t0 = Instant::now();
        for (pi, ids) in passages.iter().enumerate() {
            engine.reset_lane(0).expect("reset kl dump");
            let mut logits = prefill_prompt_lane0(engine, &ids[..32]).expect("prefill kl");
            for pos in 32..ids.len() {
                let target = ids[pos];
                let (lse, top1, _) = log_softmax_stats(&logits);
                let lp_target = (logits[target as usize] as f64) - lse;
                nll_sum -= lp_target;
                n_tok += 1;

                w.write_all(&target.to_le_bytes()).unwrap();
                w.write_all(&top1.to_le_bytes()).unwrap();
                let raw_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(logits.as_ptr() as *const u8, vocab * 4)
                };
                w.write_all(raw_bytes).unwrap();

                if pos + 1 < ids.len() {
                    logits = engine.decode_step_lane(0, target).expect("decode kl");
                }
            }
            eprintln!(
                "[kl-dump] passage {}/{} ({} tok) done ({:.2}s)",
                pi + 1,
                passages.len(),
                ids.len() - 32,
                t0.elapsed().as_secs_f64()
            );
        }
        w.flush().unwrap();
        let ref_ppl = (nll_sum / (n_tok.max(1) as f64)).exp();
        let tm = engine.tide_metrics();
        let (speed_tps, spec_al) = bench_spec_speed(engine, tok, formatter);
        let j = serde_json::json!({
            "mode": "reference",
            "vram_experts": tm.vram_cap,
            "total_experts": tm.total_experts,
            "eval_tokens": n_tok,
            "ref_ppl": ref_ppl,
            "cand_ppl": ref_ppl,
            "kl_mean": 0.0,
            "kl_median": 0.0,
            "kl_p95": 0.0,
            "top1_pct": 100.0,
            "top5_pct": 100.0,
            "vram_hit_pct": 100.0,
            "skipped_weight_pct": 0.0,
            "ram_rescues": 0,
            "nvme_rescues": 0,
            "dflash_tok_s": speed_tps,
            "dflash_al": spec_al,
        });
        println!("[kl-eval-json] {j}");
        return;
    }

    if let Some(eval_path) = kl_eval {
        let file = std::fs::File::open(eval_path).expect("open --kl-eval file");
        let mut r = std::io::BufReader::with_capacity(8 * 1024 * 1024, file);
        let mut hdr = [0u8; 8];
        r.read_exact(&mut hdr).unwrap();
        let ref_n = u32::from_le_bytes(hdr[0..4].try_into().unwrap()) as usize;
        let ref_vocab = u32::from_le_bytes(hdr[4..8].try_into().unwrap()) as usize;
        assert_eq!(
            ref_n, total_eval_tokens,
            "corpus token count mismatch vs ref dump"
        );
        assert_eq!(ref_vocab, vocab, "vocab mismatch vs ref dump");

        let mut ref_logits = vec![0.0f32; vocab];
        let mut kl_vals: Vec<f64> = Vec::with_capacity(ref_n);
        let mut ref_nll_sum = 0.0f64;
        let mut cand_nll_sum = 0.0f64;
        let mut top1_hits = 0usize;
        let mut top5_hits = 0usize;
        let mut n_tok = 0usize;
        let mut steps_since_reb = 0usize;

        engine.reset_tide_eval_counters();

        let t0 = Instant::now();
        for (pi, ids) in passages.iter().enumerate() {
            engine.reset_lane(0).expect("reset kl eval");
            let mut logits = prefill_prompt_lane0(engine, &ids[..32]).expect("prefill kl");
            for pos in 32..ids.len() {
                let target = ids[pos];
                let mut rec_hdr = [0u8; 8];
                r.read_exact(&mut rec_hdr).unwrap();
                let ref_target = u32::from_le_bytes(rec_hdr[0..4].try_into().unwrap());
                let ref_top1 = u32::from_le_bytes(rec_hdr[4..8].try_into().unwrap());
                assert_eq!(ref_target, target);
                let ref_bytes: &mut [u8] = unsafe {
                    std::slice::from_raw_parts_mut(ref_logits.as_mut_ptr() as *mut u8, vocab * 4)
                };
                r.read_exact(ref_bytes).unwrap();

                let (lse_r, _, _) = log_softmax_stats(&ref_logits);
                let (lse_c, cand_top1, cand_top5) = log_softmax_stats(&logits);
                if cand_top1 == ref_top1 {
                    top1_hits += 1;
                }
                if cand_top5.contains(&ref_top1) {
                    top5_hits += 1;
                }
                ref_nll_sum -= (ref_logits[target as usize] as f64) - lse_r;
                cand_nll_sum -= (logits[target as usize] as f64) - lse_c;

                let mut kl = 0.0f64;
                for v in 0..vocab {
                    let lpr = (ref_logits[v] as f64) - lse_r;
                    let pr = lpr.exp();
                    if pr > 1e-12 {
                        let lpc = (logits[v] as f64) - lse_c;
                        kl += pr * (lpr - lpc);
                    }
                }
                kl_vals.push(kl.max(0.0));
                n_tok += 1;

                if pos + 1 < ids.len() {
                    logits = engine.decode_step_lane(0, target).expect("decode kl");
                    steps_since_reb += 1;
                    if !engine.tide_metrics().all_resident && steps_since_reb >= 64 {
                        steps_since_reb = 0;
                        let _ = engine.adaptive_rebalance(32);
                    }
                }
            }
            if !engine.tide_metrics().all_resident {
                let _ = engine.adaptive_rebalance(128);
            }
            eprintln!(
                "[kl-eval] passage {}/{} ({} tok) done ({:.2}s)",
                pi + 1,
                passages.len(),
                ids.len() - 32,
                t0.elapsed().as_secs_f64()
            );
        }

        let tm = engine.tide_metrics();
        let tot_routes = tm.vram_hits + tm.ram_rescues + tm.nvme_rescues + tm.rescues_skipped;
        let vram_hit_pct = if tot_routes > 0 {
            100.0 * (tm.vram_hits as f64) / (tot_routes as f64)
        } else {
            100.0
        };
        let skipped_wt_pct = if tm.routed_weight_total > 0.0 {
            100.0 * tm.routed_weight_skipped / tm.routed_weight_total
        } else {
            0.0
        };

        kl_vals.sort_by(|a, b| a.total_cmp(b));
        let kl_mean = kl_vals.iter().sum::<f64>() / (kl_vals.len().max(1) as f64);
        let kl_median = kl_vals[kl_vals.len() / 2];
        let kl_p95 = kl_vals[(kl_vals.len() * 95 / 100).min(kl_vals.len() - 1)];
        let ref_ppl = (ref_nll_sum / (n_tok as f64)).exp();
        let cand_ppl = (cand_nll_sum / (n_tok as f64)).exp();

        let (speed_tps, spec_al) = bench_spec_speed(engine, tok, formatter);
        let j = serde_json::json!({
            "mode": "paged",
            "vram_experts": tm.vram_cap,
            "total_experts": tm.total_experts,
            "eval_tokens": n_tok,
            "ref_ppl": ref_ppl,
            "cand_ppl": cand_ppl,
            "kl_mean": kl_mean,
            "kl_median": kl_median,
            "kl_p95": kl_p95,
            "top1_pct": 100.0 * (top1_hits as f64) / (n_tok as f64),
            "top5_pct": 100.0 * (top5_hits as f64) / (n_tok as f64),
            "vram_hit_pct": vram_hit_pct,
            "skipped_weight_pct": skipped_wt_pct,
            "ram_rescues": tm.ram_rescues,
            "nvme_rescues": tm.nvme_rescues,
            "dflash_tok_s": speed_tps,
            "dflash_al": spec_al,
        });
        println!("[kl-eval-json] {j}");
    }
}

/// Runs 2 realistic 256-token greedy generations (code + prose) and returns `(tok/s, avg_accept_len)`.
pub fn bench_spec_speed<E: HybridServingEngine, F: ChatFormatter>(
    engine: &mut E,
    tok: &BpeTokenizer,
    formatter: &F,
) -> (f64, f64) {
    let prompts = [
        "Write a concise Rust function implementing Dijkstra's shortest path algorithm with BinaryHeap, including a brief usage example.",
        "Explain how modern NVMe SSDs manage wear leveling, garbage collection, and write amplification in clear technical prose.",
    ];
    engine.reset_spec_stats();
    let mut total_gen = 0usize;
    let mut total_secs = 0.0f64;
    let no_think_opts = ChatEncodeOptions {
        enable_thinking: Some(false),
        ..Default::default()
    };
    for p in prompts {
        let msgs = vec![ChatMessage::simple("user", p)];
        let enc = formatter
            .encode_chat(tok, &msgs, &no_think_opts)
            .expect("encode speed prompt");
        engine.reset_lane(0).expect("reset speed bench");
        let lg = prefill_prompt_lane0(engine, &enc.token_ids).expect("prefill speed");
        let mut cur = argmax_logits(&lg);
        let mut gen = 1usize;
        let t0 = Instant::now();
        while gen < 256 && !engine.is_stop_token(cur) {
            let em = if engine.has_drafter() {
                engine.speculative_step_greedy_lane(0, cur).expect("spec speed")
            } else {
                vec![engine.decode_step_greedy_lane(0, cur).expect("dec speed")]
            };
            for &t in &em {
                if gen >= 256 {
                    break;
                }
                gen += 1;
                cur = t;
                if engine.is_stop_token(t) {
                    break;
                }
            }
        }
        total_secs += t0.elapsed().as_secs_f64();
        total_gen += gen.saturating_sub(1);
    }
    (
        total_gen as f64 / total_secs.max(1e-6),
        engine.spec_stats().avg_accept_len(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_varied_tokens_never_kick() {
        let mut st = ThermalKickState::default();
        for tid in 100u32..600 {
            assert!(
                st.on_think_token(tid, 0.93, true, 12, 0.22).is_none(),
                "false positive kick on varied token {tid}"
            );
        }
        assert_eq!(st.kick_count, 0);
        assert!((st.effective_temp(true, 0.93, 0.6) - 0.93).abs() < 1e-6);
        assert!((st.effective_temp(false, 0.93, 0.6) - 0.6).abs() < 1e-6);
    }

    #[test]
    fn exact_periodic_loop_triggers_and_recovers() {
        let mut st = ThermalKickState::default();
        let motif = [11u32, 22, 33, 44, 55, 66];
        let mut fired = None;
        for step in 0..32 {
            let tid = motif[step % motif.len()];
            if let Some(ev) = st.on_think_token(tid, 0.60, true, 12, 0.22) {
                fired = Some(ev);
                break;
            }
        }
        let (reason, ktemp, kcnt) = fired.expect("periodic loop should trigger thermal kick");
        assert_eq!(reason, "periodic");
        assert_eq!(kcnt, 1);
        assert!((ktemp - 0.82).abs() < 1e-4);
        assert!((st.effective_temp(true, 0.60, 0.6) - 0.82).abs() < 1e-4);
        assert!((st.effective_temp(false, 0.60, 0.6) - 0.6).abs() < 1e-6);
        for tid in 1000u32..1012 {
            assert!(st.on_think_token(tid, 0.60, true, 12, 0.22).is_none());
        }
        assert!((st.effective_temp(true, 0.60, 0.6) - 0.60).abs() < 1e-6);
        let mut hi = ThermalKickState::default();
        let mut hi_temp = None;
        for step in 0..32 {
            if let Some((_, t, _)) = hi.on_think_token(motif[step % motif.len()], 0.93, true, 12, 0.22) {
                hi_temp = Some(t);
                break;
            }
        }
        assert!((hi_temp.unwrap() - 0.98).abs() < 1e-4);
    }

    #[test]
    fn greedy_and_disabled_never_kick() {
        let mut st = ThermalKickState::default();
        let motif = [1u32, 2, 3, 4, 5, 6];
        for step in 0..48 {
            assert!(st.on_think_token(motif[step % 6], 0.0, true, 12, 0.22).is_none());
            assert!(st.on_think_token(motif[step % 6], 0.93, false, 12, 0.22).is_none());
        }
        assert_eq!(st.kick_count, 0);
    }

    #[test]
    fn kv_admission_backpressure_never_deadlocks_and_defers_overflow() {
        let pool_1m = 1_048_576 / 64;
        let pool_2m = 2_097_152 / 64;
        let p_514k = 514_320usize.div_ceil(64);
        let p_369k = 369_000usize.div_ceil(64);
        let p_600k = 600_000usize.div_ceil(64);

        assert!(kv_admission_fits(0, 0, pool_1m, KV_DECODE_HEADROOM_PAGES, pool_1m));
        assert!(kv_admission_fits(
            1,
            p_369k + KV_DECODE_HEADROOM_PAGES,
            p_514k,
            KV_DECODE_HEADROOM_PAGES,
            pool_1m,
        ));
        assert!(!kv_admission_fits(
            1,
            p_514k + KV_DECODE_HEADROOM_PAGES,
            p_600k,
            KV_DECODE_HEADROOM_PAGES,
            pool_1m,
        ));
        assert!(kv_admission_fits(
            1,
            p_514k + KV_DECODE_HEADROOM_PAGES,
            p_600k,
            KV_DECODE_HEADROOM_PAGES,
            pool_2m,
        ));
    }

    #[test]
    fn parse_request_parameters_and_min_p_filtering() {
        let j_null = serde_json::json!({"temperature": null, "thinking_temperature": null, "min_p": null});
        assert_eq!(parse_optional_temperature(&j_null, "temperature").unwrap(), None);
        assert_eq!(parse_optional_unit_f32(&j_null, "min_p").unwrap(), None);

        let j_extra = serde_json::json!({"extra_body": {"min_p": 0.005}});
        assert!((parse_optional_unit_f32(&j_extra, "min_p").unwrap().unwrap() - 0.005).abs() < 1e-6);
        assert!(parse_optional_unit_f32(&serde_json::json!({"min_p": 1.2}), "min_p").is_err());

        // High `min_p = 0.5` filters out tokens with < 50% of max prob even at T=1.0, top_p=1.0.
        let logits = vec![10.0f32, 9.9, 5.0, 0.0, -5.0];
        let mut rng = 42u64;
        for _ in 0..64 {
            let pick = sample_from_logits_full(&logits, 1.0, 1.0, 0, 0.5, 1.0, &[], &mut rng);
            assert!(pick == 0 || pick == 1, "min_p=0.5 let low-prob token {pick} through");
        }
    }

    struct DummyFormatter;
    impl ChatFormatter for DummyFormatter {
        type Image = ();
        fn model_id(&self) -> &str {
            "default-model"
        }
        fn bos_token_id(&self) -> Option<u32> {
            Some(1)
        }
        fn engine_tag(&self) -> &str {
            "dummy"
        }
        fn id_prefix(&self) -> &str {
            "dm"
        }
        fn think_tokens(&self) -> ThinkTokenIds {
            ThinkTokenIds {
                start: 34,
                end: 35,
                early_close: None,
                warn_eos: None,
            }
        }
        fn default_sampling(&self) -> DefaultSampling {
            DefaultSampling {
                max_tokens: 128,
                temperature: 0.0,
                thinking_temperature: 0.0,
                top_p: 1.0,
                top_k: 0,
                min_p: 0.0,
                repetition_penalty: 1.0,
            }
        }
        fn detect_prompt_in_think(&self, _: &[u32]) -> bool {
            false
        }
        fn prepare_image(&self, _: &[u8], _: usize) -> Result<(), String> {
            Ok(())
        }
        fn encode_chat(
            &self,
            _: &BpeTokenizer,
            _: &[ChatMessage],
            _: &ChatEncodeOptions<'_>,
        ) -> Result<EncodedPrompt, String> {
            Ok(EncodedPrompt {
                token_ids: vec![1, 2],
                started_in_think: false,
                prefilled_tool_prefix: None,
            })
        }
        fn expand_images(
            &self,
            ids: Vec<u32>,
            _: Vec<()>,
        ) -> Result<(Vec<u32>, Vec<(usize, ())>), String> {
            Ok((ids, Vec::new()))
        }
        fn checkpoint_cuts(&self, _: &[u32]) -> Vec<usize> {
            Vec::new()
        }
        fn new_response_parser(
            &self,
            _: bool,
            _: Vec<serde_json::Value>,
            _: Option<String>,
        ) -> Box<dyn ChatResponseParser> {
            struct Noop;
            impl ChatResponseParser for Noop {
                fn feed(&mut self, _: u32, _: &[u8]) -> Vec<ChatParseEvent> {
                    Vec::new()
                }
                fn finish(&mut self) -> Vec<ChatParseEvent> {
                    Vec::new()
                }
                fn emitted_tool_calls(&self) -> usize {
                    0
                }
            }
            Box::new(Noop)
        }
    }

    fn make_test_tokenizer() -> BpeTokenizer {
        static NEXT_ID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "smalltide_serving_core_test_tok_{}_{}",
            std::process::id(),
            id
        ));
        let _ = std::fs::create_dir_all(&dir);
        let path = dir.join("tokenizer.json");
        let mut vocab = serde_json::Map::new();
        for b in 0u8..=255 {
            let ch = match b {
                b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => char::from(b),
                _ => {
                    let mut idx = 0u32;
                    for prev in 0..b {
                        let visible =
                            matches!(prev, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
                        if !visible {
                            idx += 1;
                        }
                    }
                    char::from_u32(256 + idx).unwrap()
                }
            };
            vocab.insert(ch.to_string(), serde_json::json!(b as u32 + 2));
        }
        vocab.insert("<s>".into(), serde_json::json!(1));
        vocab.insert("</s>".into(), serde_json::json!(0));
        let json = serde_json::json!({
            "added_tokens": [
                {"id": 0, "content": "</s>", "special": true},
                {"id": 1, "content": "<s>", "special": true}
            ],
            "model": {
                "vocab": vocab,
                "merges": []
            }
        });
        std::fs::write(&path, json.to_string()).unwrap();
        let tok = BpeTokenizer::from_file(&path).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        tok
    }

    #[test]
    fn parses_max_tokens_zero_ignore_eos_cache_salt_and_resp_model() {
        let defaults = DummyFormatter.default_sampling();
        let j = serde_json::json!({
            "model": "custom-bench-model",
            "max_tokens": 0,
            "extra_body": {
                "ignore_eos": true,
                "cache_salt": "run-42"
            }
        });
        let samp = parse_request_sampling(&j, defaults, false).unwrap();
        assert_eq!(samp.max_tokens, 0);
        assert!(samp.max_tokens_from_client);
        assert!(samp.ignore_eos);
        assert_eq!(samp.cache_salt.as_deref(), Some("run-42"));
        assert_eq!(resolve_resp_model(&j, "default-model"), "custom-bench-model");
        assert_eq!(
            resolve_resp_model(&serde_json::json!({"model": ""}), "default-model"),
            "default-model"
        );

        // Top-level overrides / works without extra_body; omitted defaults cleanly.
        let j2 = serde_json::json!({"ignore_eos": true, "cache_salt": "top"});
        let s2 = parse_request_sampling(&j2, defaults, false).unwrap();
        assert_eq!(s2.max_tokens, 128);
        assert!(!s2.max_tokens_from_client);
        assert!(s2.ignore_eos);
        assert_eq!(s2.cache_salt.as_deref(), Some("top"));

        let s3 = parse_request_sampling(&serde_json::json!({}), defaults, false).unwrap();
        assert!(!s3.ignore_eos);
        assert_eq!(s3.cache_salt, None);

        // logprobs / prompt_logprobs parsing.
        assert_eq!(parse_logprobs_param(&serde_json::json!({"logprobs": 1}), "logprobs", false), Some(1));
        assert_eq!(parse_logprobs_param(&serde_json::json!({"logprobs": 0}), "logprobs", false), None);
        assert_eq!(parse_logprobs_param(&serde_json::json!({"logprobs": true}), "logprobs", false), Some(1));
        assert_eq!(parse_logprobs_param(&serde_json::json!({"logprobs": false}), "logprobs", false), None);
        assert_eq!(parse_logprobs_param(&serde_json::json!({"prompt_logprobs": 0}), "prompt_logprobs", true), Some(0));
        assert_eq!(parse_logprobs_param(&serde_json::json!({"prompt_logprobs": true}), "prompt_logprobs", true), Some(0));
        assert_eq!(parse_logprobs_param(&serde_json::json!({"prompt_logprobs": false}), "prompt_logprobs", true), None);
    }

    #[test]
    fn parses_completion_prompt_ids_and_add_special_tokens() {
        let tok = make_test_tokenizer();
        let fmt = DummyFormatter;

        // String prompt with add_special_tokens=true prepends BOS (1).
        let (ids_bos, txt) = parse_completion_prompt(
            &serde_json::json!({"prompt": "hi"}),
            &tok,
            &fmt,
            true,
        )
        .unwrap();
        assert_eq!(ids_bos.first(), Some(&1));
        assert_eq!(txt.as_deref(), Some("hi"));

        // String prompt with add_special_tokens=false does NOT prepend BOS and keeps raw specials ordinary.
        let (ids_no_bos, _) = parse_completion_prompt(
            &serde_json::json!({"prompt": "<s>hi"}),
            &tok,
            &fmt,
            false,
        )
        .unwrap();
        assert_ne!(ids_no_bos.first(), Some(&1));

        // Token-ID array is used verbatim without prepending BOS even when add_special_tokens=true.
        let (ids_arr, txt_arr) = parse_completion_prompt(
            &serde_json::json!({"prompt": [10, 20, 30]}),
            &tok,
            &fmt,
            true,
        )
        .unwrap();
        assert_eq!(ids_arr, vec![10, 20, 30]);
        assert!(txt_arr.is_none());

        // Out-of-range and negative token IDs fail with 400 error JSON.
        let oob = tok.vocab_size() as u64;
        assert!(parse_completion_prompt(
            &serde_json::json!({"prompt": [10, oob]}),
            &tok,
            &fmt,
            true,
        )
        .is_err());
        assert!(parse_completion_prompt(
            &serde_json::json!({"prompt": [-1, 2]}),
            &tok,
            &fmt,
            true,
        )
        .is_err());
        assert!(parse_completion_prompt(
            &serde_json::json!({"prompt": [1.5, 2]}),
            &tok,
            &fmt,
            true,
        )
        .is_err());
    }

    #[test]
    fn prompt_logprobs_json_uses_single_entry_dicts_and_log_softmax_is_finite() {
        let tok = make_test_tokenizer();
        let prompt_ids = vec![1u32, b'a' as u32 + 2, b'b' as u32 + 2];
        let prompt_lps = vec![None, Some(-0.5f32), Some(-1.25f32)];

        let pl = build_prompt_logprobs_json(&tok, &prompt_ids, &prompt_lps);
        let arr = pl.as_array().unwrap();
        assert_eq!(arr.len(), 3);
        assert!(arr[0].is_null());
        for i in 1..arr.len() {
            let obj = arr[i].as_object().expect("entry >= 1 must be object");
            assert_eq!(obj.len(), 1, "SparkModelBench requires single-entry dicts");
            let key = prompt_ids[i].to_string();
            let entry = obj.get(&key).expect("key must be stringified token id");
            assert_eq!(entry["rank"], 1);
            assert!(entry["logprob"].as_f64().unwrap().is_finite());
            assert!(entry["decoded_token"].is_string());
        }

        let lp = build_completion_logprobs_json(
            &tok,
            &prompt_ids,
            Some(&prompt_lps),
            &[b'c' as u32 + 2],
            &[-0.25f32],
            true,
        );
        let tlps = lp["token_logprobs"].as_array().unwrap();
        assert_eq!(tlps.len(), 4);
        assert!(tlps[0].is_null());
        assert!(tlps[1].as_f64().unwrap().is_finite());
        assert!(tlps[2].as_f64().unwrap().is_finite());
        assert!((tlps[3].as_f64().unwrap() + 0.25).abs() < 1e-6);

        let logits = [500.0f32, 501.0, 499.0];
        let v = log_softmax_f32(&logits, 1);
        assert!(v.is_finite() && v <= 0.0);
    }

    #[test]
    fn reclaim_idle_triggers_before_elastic_grow() {
        // Enough free pages in current pool -> keep idle cached lanes intact.
        assert!(!should_reclaim_idle_before_grow(0, 0));
        assert!(!should_reclaim_idle_before_grow(1024, 1024));
        assert!(!should_reclaim_idle_before_grow(1024, 4096));

        // 262K prompt needing 4096 pages when only 2000 are free in the current pool ->
        // MUST reclaim idle cached lanes FIRST (even if elastic grow headroom exists!).
        assert!(should_reclaim_idle_before_grow(4096, 2000));
        assert!(should_reclaim_idle_before_grow(1, 0));
    }

    #[test]
    fn select_short_prefill_batch_packs_and_caps_correctly() {
        // 8 simultaneous 130-token prompts with 2048-row budget -> single batch of all 8 (1040 rows).
        let c8: Vec<(usize, usize)> = (0..8).map(|l| (l, 130)).collect();
        assert_eq!(select_short_prefill_batch(&c8, 8, 2048), vec![0, 1, 2, 3, 4, 5, 6, 7]);

        // With 512-row budget -> packs 3 lanes (390 rows <= 512; 4th would be 520).
        assert_eq!(select_short_prefill_batch(&c8, 8, 512), vec![0, 1, 2]);

        // Single candidate or oversized (> 512) candidate -> empty (serial path).
        assert!(select_short_prefill_batch(&[(0, 130)], 8, 2048).is_empty());
        assert!(select_short_prefill_batch(&[(0, 513), (1, 130)], 8, 2048).is_empty());

        // Mixed lengths: skips one that would overflow total budget if a later shorter one fits.
        assert_eq!(
            select_short_prefill_batch(&[(0, 200), (1, 250), (2, 100)], 8, 512),
            vec![0, 1]
        );
        assert_eq!(
            select_short_prefill_batch(&[(0, 300), (1, 300), (2, 150)], 8, 512),
            vec![0, 2]
        );

        // Respects max_lanes cap.
        assert_eq!(select_short_prefill_batch(&c8, 4, 2048), vec![0, 1, 2, 3]);
    }

    #[test]
    fn short_prefill_coalesce_eligibility_and_exit() {
        // Single short prompt -> wait.
        assert!(short_prefill_coalesce_should_wait(&[(130, false, false)], 8, 2048));
        // Partial short burst (4 of 8) -> keep waiting.
        let c4: Vec<(usize, bool, bool)> = vec![(130, false, false); 4];
        assert!(short_prefill_coalesce_should_wait(&c4, 8, 2048));
        // Full 8-lane burst -> exit immediately.
        let c8: Vec<(usize, bool, bool)> = vec![(130, false, false); 8];
        assert!(!short_prefill_coalesce_should_wait(&c8, 8, 2048));
        // Respects smaller n_lanes (e.g. 4).
        assert!(!short_prefill_coalesce_should_wait(&c4, 4, 2048));
        // Stops if a long prompt, image prompt, or prompt-logprobs request is present.
        assert!(!short_prefill_coalesce_should_wait(
            &[(130, false, false), (513, false, false)],
            8,
            2048
        ));
        assert!(!short_prefill_coalesce_should_wait(&[(130, true, false)], 8, 2048));
        assert!(!short_prefill_coalesce_should_wait(&[(130, false, true)], 8, 2048));
        // Stops when total rows reach or exceed max_total_rows, or when disabled.
        assert!(!short_prefill_coalesce_should_wait(
            &[(300, false, false), (250, false, false)],
            8,
            512
        ));
        assert!(!short_prefill_coalesce_should_wait(&[(130, false, false)], 8, 0));
        assert!(!short_prefill_coalesce_should_wait(&[(130, false, false)], 1, 2048));
        assert!(!short_prefill_coalesce_should_wait(&[], 8, 2048));
    }
}
