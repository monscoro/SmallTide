//! CLI runner, Golden/KL evaluation harness, and OpenAI-compatible multi-lane HTTP/SSE server for
//! Mistral 5 Nano (`mistralai/NemoChonk-Nano-95B-A7B-Preview`), powered by [`crate::serving_core`]
//! and supporting both NVIDIA CUDA (`sm_80..sm_121`) and AMD ROCm HIP (`gfx1200, gfx1201`).

use crate::gpu::GpuBackend;
use crate::image::Prepared as PreparedImage;
use crate::lane_prefix_cache::{KvSnapshotLike, PrefixCheckpointLike};
use crate::nemochonk_chat::{
    load_nemochonk_tokenizer, NemoChonkFormatter, DEFAULT_NEMOCHONK_MODEL_ID, NC_THINK,
    NC_THINK_END, NC_TOOL_CALLS,
};
use crate::serving_core::{
    bench_spec_speed, run_hybrid_serve, run_kl_eval, ChatEncodeOptions, ChatFormatter, ChatMessage,
    HybridServingEngine, RebalanceSummary, TideServingMetrics,
};
use smalltide_io::tokenizer::Utf8Stream;
use smalltide_model_nemochonk::{
    is_nemochonk_model_dir as detect_nc_dir, pack_nemochonk_model, DensePrecision, NemoChonkEngine,
    NemoChonkEngineConfig, NemoChonkImageSpan, NemoChonkKvSnapshot, NemoChonkPrefixCheckpoint,
    NemoChonkVisionTower,
};
use smalltide_tide::expert_map::ExpertMap;
use smalltide_tide::fp8_kv_pool::FP8_KV_PAGE_POS;
use smalltide_tide::moe_pager::{TidePagerConfig, TideRescueMode};
use smalltide_tide::sampling::{
    argmax_logits, sample_from_logits_min_p, BatchDecodeReq, PhaseTempConfig, SpecStats,
};
use smalltide_tide::vram_pressure::VramPressureStats;
use std::io::Write;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

pub fn is_nemochonk_model_dir(dir: &Path) -> bool {
    detect_nc_dir(dir)
}

impl PrefixCheckpointLike for NemoChonkPrefixCheckpoint {
    fn pos(&self) -> usize {
        self.pos
    }
    fn tokens(&self) -> &[u32] {
        &self.tokens
    }
    fn has_logits(&self) -> bool {
        self.logits.is_some()
    }
    fn host_bytes(&self) -> usize {
        NemoChonkPrefixCheckpoint::host_bytes(self)
    }
}

impl KvSnapshotLike for NemoChonkKvSnapshot {
    fn host_bytes(&self) -> usize {
        NemoChonkKvSnapshot::host_bytes(self)
    }
}

/// Thin adapter connecting [`NemoChonkEngine<GpuBackend>`] to the shared [`HybridServingEngine`] runtime.
pub struct NemoChonkServingAdapter {
    pub engine: NemoChonkEngine<GpuBackend>,
    /// Pixtral tower (0 VRAM at rest: streamed from the page cache / Host RAM per image).
    pub vision: Option<NemoChonkVisionTower>,
    pub vision_max_tokens: usize,
}

impl NemoChonkServingAdapter {
    /// Text-only adapter (bench paths).
    pub fn text_only(engine: NemoChonkEngine<GpuBackend>) -> Self {
        Self { engine, vision: None, vision_max_tokens: 1024 }
    }

    /// Adapter with the vision tower unless `SMALLTIDE_VISION=0` or the checkpoint has none.
    pub fn with_vision(engine: NemoChonkEngine<GpuBackend>) -> Self {
        let vision_on = std::env::var("SMALLTIDE_VISION")
            .map(|v| v != "0" && !v.eq_ignore_ascii_case("false"))
            .unwrap_or(true);
        let vision_max_tokens: usize = std::env::var("SMALLTIDE_VISION_MAX_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .filter(|&v| v > 0)
            .unwrap_or(1024);
        let vision = if vision_on {
            match NemoChonkVisionTower::open(&engine.model_dir, engine.cfg.hidden_size) {
                Ok(vt) => {
                    eprintln!(
                        "[nemochonk-vision] Offloaded 30L BF16 Pixtral ViT ready (0 MiB VRAM at rest, {:.2} GiB Host RAM cache, max_tokens={vision_max_tokens}, {:.0} MiB transient VRAM at max)",
                        vt.ram_bytes() as f64 / (1u64 << 30) as f64,
                        vt.device_bytes(vision_max_tokens) as f64 / (1u64 << 20) as f64,
                    );
                    Some(vt)
                }
                Err(e) => {
                    eprintln!("[nemochonk-vision] Vision tower unavailable ({e}); text-only mode");
                    None
                }
            }
        } else {
            None
        };
        Self { engine, vision, vision_max_tokens }
    }
}

impl HybridServingEngine for NemoChonkServingAdapter {
    type Checkpoint = NemoChonkPrefixCheckpoint;
    type KvSnapshot = NemoChonkKvSnapshot;
    type Image = PreparedImage;

    fn engine_name(&self) -> &str {
        "nemochonk"
    }

    fn model_dir(&self) -> &Path {
        &self.engine.model_dir
    }

    fn vocab_size(&self) -> usize {
        self.engine.cfg.vocab_size
    }

    fn num_lanes(&self) -> usize {
        self.engine.num_lanes()
    }

    fn max_seq(&self) -> usize {
        self.engine.lanes.first().map_or(32768, |l| l.max_seq)
    }

    fn prefill_chunk(&self) -> usize {
        self.engine.effective_prefill_chunk()
    }

    fn is_stop_token(&self, id: u32) -> bool {
        self.engine.is_stop_token(id)
    }

    fn has_drafter(&self) -> bool {
        self.engine.mtp_depth > 0 && self.engine.weights.mtp.is_some()
    }

    fn drafter_block_len(&self) -> usize {
        let base = self.engine.mtp_depth + 1;
        if self.has_drafter() && smalltide_model_nemochonk::engine::suffix_spec_enabled() {
            base.max(smalltide_model_nemochonk::engine::suffix_max_draft() + 1)
        } else {
            base
        }
    }

    fn supports_vision(&self) -> bool {
        self.vision.is_some()
    }

    fn vision_max_tokens(&self) -> usize {
        self.vision_max_tokens
    }

    fn gpu_backend(&self) -> Option<&Arc<GpuBackend>> {
        Some(&self.engine.backend)
    }

    fn lane_pos(&self, lane: usize) -> usize {
        self.engine.lane_pos(lane)
    }

    fn lane_allocated_pages(&self, lane: usize) -> usize {
        self.engine.lanes[lane].pages.len()
    }

    fn kv_page_tokens(&self) -> usize {
        FP8_KV_PAGE_POS
    }

    fn kv_pool_tokens(&self) -> usize {
        self.engine.kv_pool.total_pages * FP8_KV_PAGE_POS
    }

    fn kv_pool_free_pages(&self) -> usize {
        self.engine.kv_pool.free_page_count()
    }

    fn kv_pool_max_pages(&self) -> usize {
        self.engine.kv_pool.total_pages + self.engine.elastic_kv_growable_pages()
    }

    fn is_kv_elastic(&self) -> bool {
        self.engine.is_kv_elastic()
    }

    fn kv_is_expanded(&self) -> bool {
        self.engine.kv_is_expanded()
    }

    fn elastic_kv_growable_pages(&self) -> usize {
        self.engine.elastic_kv_growable_pages()
    }

    fn kv_lanes_blocking_shrink(&self) -> Vec<usize> {
        self.engine.kv_lanes_blocking_shrink()
    }

    fn maybe_shrink_kv_pool(&mut self) -> smalltide_core::Result<bool> {
        self.engine.maybe_shrink_kv_pool()
    }

    fn reserve_kv_for_prompt(
        &mut self,
        lane: usize,
        target_len: usize,
    ) -> smalltide_core::Result<bool> {
        self.engine.reserve_kv_for_prompt(lane, target_len)
    }

    fn reset_lane(&mut self, lane: usize) -> smalltide_core::Result<()> {
        self.engine.reset_lane(lane)
    }

    fn capture_checkpoint_lane(
        &self,
        lane: usize,
        tokens: Vec<u32>,
        logits: Option<Vec<f32>>,
    ) -> smalltide_core::Result<Self::Checkpoint> {
        self.engine.capture_checkpoint_lane(lane, tokens, logits)
    }

    fn restore_checkpoint_lane(
        &mut self,
        lane: usize,
        cp: &Self::Checkpoint,
    ) -> smalltide_core::Result<()> {
        self.engine.restore_checkpoint_lane(lane, cp)
    }

    fn capture_kv_snapshot_lane(&self, lane: usize) -> smalltide_core::Result<Self::KvSnapshot> {
        self.engine.capture_kv_snapshot_lane(lane)
    }

    fn restore_kv_snapshot_lane(
        &mut self,
        lane: usize,
        snap: &Self::KvSnapshot,
    ) -> smalltide_core::Result<()> {
        self.engine.restore_kv_snapshot_lane(lane, snap)
    }

    fn kv_snapshot_pages(snap: &Self::KvSnapshot) -> usize {
        snap.pages_snap.num_pages
    }

    fn checkpoint_logits(cp: &Self::Checkpoint) -> Option<&[f32]> {
        cp.logits.as_deref()
    }

    fn prepare_lane_images(
        &mut self,
        lane: usize,
        images: &[(usize, Self::Image)],
        start_off: usize,
    ) -> smalltide_core::Result<()> {
        if images.is_empty() {
            return Ok(());
        }
        let Some(ref vt) = self.vision else {
            return Err(smalltide_core::SmallTideError::Unsupported(
                "vision is disabled on this server".into(),
            ));
        };
        let mut spans = Vec::with_capacity(images.len());
        for (start, im) in images {
            // Fully inside the reused (prefix-cached) part of the prompt: nothing to prefill.
            if start + im.rows * (im.cols + 1) <= start_off {
                continue;
            }
            let (emb, st) = self.engine.vision_encode(vt, &im.patches, im.rows, im.cols)?;
            eprintln!(
                "[nemochonk-vision] lane={lane} encoded {}x{} ({} tok) in {:.1} ms ({:.1} MiB transient VRAM, freed)",
                im.rows,
                im.cols,
                st.tokens,
                st.ms,
                st.device_bytes as f64 / (1u64 << 20) as f64,
            );
            spans.push(NemoChonkImageSpan { start: *start, rows: im.rows, cols: im.cols, emb });
        }
        self.engine.set_lane_images(lane, spans);
        Ok(())
    }

    fn clear_lane_images(&mut self, lane: usize) {
        self.engine.clear_lane_images(lane);
    }

    fn prefill_chunk_lane(
        &mut self,
        lane: usize,
        chunk: &[u32],
        return_logits: bool,
    ) -> smalltide_core::Result<Option<Vec<f32>>> {
        self.engine.prefill_chunk_lane(lane, chunk, return_logits)
    }

    fn short_prefill_batch_max_rows(&self) -> usize {
        self.engine.short_prefill_batch_max_rows()
    }

    fn can_batch_short_prefill(&self, lane: usize, chunk_len: usize) -> bool {
        self.engine.can_batch_short_prefill(lane, chunk_len)
    }

    fn prefill_short_batch(
        &mut self,
        items: &[(usize, &[u32])],
    ) -> smalltide_core::Result<Vec<Vec<f32>>> {
        self.engine.prefill_short_batch(items)
    }

    fn prefill_prompt_logprobs_lane(
        &mut self,
        lane: usize,
        tokens: &[u32],
    ) -> smalltide_core::Result<Option<(Vec<Option<f32>>, Vec<f32>)>> {
        self.engine.prefill_prompt_logprobs_lane(lane, tokens).map(Some)
    }

    fn decode_step_lane(&mut self, lane: usize, token: u32) -> smalltide_core::Result<Vec<f32>> {
        self.engine.decode_step_lane(lane, token)
    }

    fn decode_step_greedy_lane(&mut self, lane: usize, token: u32) -> smalltide_core::Result<u32> {
        self.engine.decode_step_greedy_lane(lane, token)
    }

    fn speculative_step_greedy_lane(
        &mut self,
        lane: usize,
        anchor: u32,
    ) -> smalltide_core::Result<Vec<u32>> {
        self.engine.speculative_step_greedy_lane(lane, anchor)
    }

    fn speculative_step_phase_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        phase: PhaseTempConfig,
        top_p: f32,
        top_k: usize,
        min_p: f32,
        rng: &mut u64,
    ) -> smalltide_core::Result<Vec<u32>> {
        self.engine
            .speculative_step_phase_lane(lane, anchor, phase, top_p, top_k, min_p, rng)
    }

    fn decode_step_batch(
        &mut self,
        reqs: &mut [BatchDecodeReq<'_>],
        min_ps: &[f32],
    ) -> smalltide_core::Result<Vec<u32>> {
        self.engine.decode_step_batch(reqs, min_ps)
    }

    fn supports_batched_speculative(&self) -> bool {
        self.engine.supports_batched_speculative()
    }

    fn batched_spec_depth(&self, batch_len: usize) -> usize {
        self.engine.batched_spec_depth(batch_len)
    }

    fn speculative_step_batch(
        &mut self,
        reqs: &mut [BatchDecodeReq<'_>],
        phases: &[PhaseTempConfig],
        min_ps: &[f32],
    ) -> smalltide_core::Result<Vec<Vec<u32>>> {
        self.engine.decode_speculative_batch(reqs, phases, min_ps)
    }

    fn spec_stats(&self) -> SpecStats {
        self.engine.spec_stats.clone()
    }

    fn reset_spec_stats(&mut self) {
        self.engine.spec_stats = SpecStats::default();
    }

    fn tide_metrics(&self) -> TideServingMetrics {
        let st = &self.engine.pager.stats;
        TideServingMetrics {
            vram_hits: st.vram_hits,
            ram_rescues: st.ram_rescues,
            nvme_rescues: st.nvme_rescues,
            rescues_skipped: st.rescues_skipped,
            routed_weight_total: st.routed_weight_total,
            routed_weight_skipped: st.routed_weight_skipped,
            slab_bytes: self.engine.pager.slab_bytes,
            vram_cap: self.engine.pager.vram_cap,
            total_experts: st.total_experts,
            all_resident: self.engine.pager.all_resident,
            auto_window_active: self.engine.pager.doorbell_enabled()
                || self.engine.pager.cpu_miss_enabled(),
        }
    }

    fn reset_tide_eval_counters(&mut self) {
        self.engine.pager.stats.vram_hits = 0;
        self.engine.pager.stats.ram_rescues = 0;
        self.engine.pager.stats.gpu_rescue_pairs = 0;
        self.engine.pager.stats.nvme_rescues = 0;
        self.engine.pager.stats.rescues_skipped = 0;
        self.engine.pager.stats.routed_weight_total = 0.0;
        self.engine.pager.stats.routed_weight_skipped = 0.0;
    }

    fn adaptive_rebalance(
        &mut self,
        max_swaps: usize,
    ) -> smalltide_core::Result<RebalanceSummary> {
        let r = self.engine.adaptive_rebalance(max_swaps)?;
        Ok(RebalanceSummary {
            promoted: r.promoted,
            from_ram: r.from_ram,
            from_nvme: r.from_nvme,
            elapsed_ms: r.elapsed_ms,
        })
    }

    fn vram_pressure_enabled(&self) -> bool {
        self.engine.vram_pressure_enabled()
    }

    fn vram_pressure_stats(&self) -> VramPressureStats {
        self.engine.vram_pressure_stats()
    }

    fn maybe_adapt_vram_pressure(&mut self, is_idle: bool) -> smalltide_core::Result<bool> {
        self.engine.maybe_adapt_vram_pressure(is_idle)
    }

    fn set_watch_routes(&mut self, watch: bool) {
        self.engine.pager.watch_routes = watch;
    }

    fn expert_map(&self, busy: bool, since: u64, events_since: u64) -> ExpertMap {
        self.engine.expert_map(busy, since, events_since)
    }
}

pub fn run_nemochonk_pack(model_dir: &Path, force: bool) {
    match pack_nemochonk_model(model_dir, force) {
        Ok(stats) => {
            println!(
                "Packed NemoChonk MXFP4 experts in {:.2}s:\n  layers : {} ({} experts/layer = {} slabs)\n  slab   : {} B ({:.3} MiB)\n  file   : {:.2} GiB",
                stats.elapsed_secs,
                stats.moe_layers_packed,
                stats.experts_per_layer,
                stats.experts_packed,
                stats.slab_bytes,
                stats.slab_bytes as f64 / (1024.0 * 1024.0),
                stats.stide_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            );
        }
        Err(e) => {
            eprintln!("error: pack-nemochonk failed: {e}");
            std::process::exit(1);
        }
    }
}

struct ParsedNemoChonkCli {
    model_dir: String,
    ecfg: NemoChonkEngineConfig,
    prompt: String,
    raw_prompt: bool,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    effort: Option<String>,
    enable_thinking: Option<bool>,
    kl_dump: Option<String>,
    kl_eval: Option<String>,
    kl_corpus: Option<String>,
    bench_spec: bool,
    dump_golden_json: Option<String>,
    full_bench_json: Option<String>,
}

fn parse_rescue_mode(s: &str) -> TideRescueMode {
    match s.trim().to_ascii_lowercase().as_str() {
        "exact" | "lossless" => TideRescueMode::Exact,
        "disabled" | "off" | "none" | "0" => TideRescueMode::Disabled,
        _ => TideRescueMode::Threshold,
    }
}

fn resolve_nemochonk_model_dir(raw: String) -> String {
    if Path::new(&raw).exists() {
        return raw;
    }
    if let Some(leaf) = Path::new(&raw).file_name().and_then(|s| s.to_str()) {
        #[cfg(windows)]
        {
            let d_cand = Path::new(r"D:\models").join(leaf);
            if d_cand.exists() {
                eprintln!(
                    "[nemochonk] '{}' not found; resolved to '{}'",
                    raw,
                    d_cand.display()
                );
                return d_cand.to_string_lossy().into_owned();
            }
        }
        if let Ok(home) = std::env::var("HOME").or_else(|_| std::env::var("USERPROFILE")) {
            let h_cand = Path::new(&home).join("models").join(leaf);
            if h_cand.exists() {
                eprintln!(
                    "[nemochonk] '{}' not found; resolved to '{}'",
                    raw,
                    h_cand.display()
                );
                return h_cand.to_string_lossy().into_owned();
            }
        }
    }
    raw
}

fn parse_nemochonk_cli(args: &[String]) -> ParsedNemoChonkCli {
    let mut model_dir = std::env::var("SMALLTIDE_MODEL_DIR")
        .unwrap_or_else(|_| r"D:\models\NemoChonk-Nano-95B-A7B-Preview".to_string());
    let mut max_seq: usize = std::env::var("SMALLTIDE_MAX_SEQ")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32_768);
    let mut kv_pool_tokens: usize = std::env::var("SMALLTIDE_KV_INITIAL_TOKENS")
        .or_else(|_| std::env::var("SMALLTIDE_KV_POOL_TOKENS"))
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let mut kv_elastic: bool = std::env::var("SMALLTIDE_KV_ELASTIC")
        .ok()
        .map(|v| !matches!(v.trim(), "0" | "false" | "off"))
        .unwrap_or(kv_pool_tokens > 0 && kv_pool_tokens < max_seq);
    let mut prefill_chunk: usize = std::env::var("SMALLTIDE_PREFILL_CHUNK")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(512);
    let mut lanes: usize = std::env::var("SMALLTIDE_LANES")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(1);
    let mut mtp_depth: usize = std::env::var("SMALLTIDE_MTP_DEPTH")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    if let Ok(dr) = std::env::var("SMALLTIDE_DRAFTER") {
        if matches!(dr.trim().to_ascii_lowercase().as_str(), "none" | "off" | "0") {
            mtp_depth = 0;
        }
    }
    let mut dense_precision = match std::env::var("SMALLTIDE_NEMOCHONK_DENSE")
        .or_else(|_| std::env::var("SMALLTIDE_DENSE"))
        .unwrap_or_else(|_| "fp8".to_string())
        .trim()
        .to_ascii_lowercase()
        .as_str()
    {
        "bf16" => DensePrecision::Bf16,
        _ => DensePrecision::Fp8,
    };

    let mut pager = TidePagerConfig::default();
    if let Some(v) = std::env::var("SMALLTIDE_EXPERT_VRAM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        pager.vram_budget_mb = v;
    }
    if let Some(v) = std::env::var("SMALLTIDE_EXPERT_RAM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        pager.ram_budget_mb = v;
    }
    if let Some(v) = std::env::var("SMALLTIDE_VRAM_HEADROOM_MB")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        pager.vram_headroom_mb = v;
    }
    if let Ok(v) = std::env::var("SMALLTIDE_RESCUE_MODE") {
        pager.rescue_mode = parse_rescue_mode(&v);
    }
    if let Some(v) = std::env::var("SMALLTIDE_RESCUE_THRESHOLD")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        pager.rescue_threshold = v;
    }
    if let Some(v) = std::env::var("SMALLTIDE_RESCUE_MUST_THRESHOLD")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        pager.rescue_must_threshold = v;
    }
    if let Some(v) = std::env::var("SMALLTIDE_RESCUE_BUDGET")
        .ok()
        .and_then(|s| s.parse().ok())
    {
        pager.rescue_budget = v;
    }
    if let Ok(v) = std::env::var("SMALLTIDE_PRIORS_UPDATE") {
        pager.priors_update = matches!(v.trim(), "1" | "true" | "yes" | "on");
    }

    let mut prompt =
        "Write a concise Rust function that computes the Fibonacci sequence iteratively.".to_string();
    let mut raw_prompt = false;
    let mut max_tokens = 256usize;
    let mut temperature = 0.0f32;
    let mut top_p = 1.0f32;
    let mut top_k = 0usize;
    let mut min_p = 0.005f32;
    let mut effort: Option<String> = None;
    let mut enable_thinking: Option<bool> = None;
    let mut kl_dump: Option<String> = None;
    let mut kl_eval: Option<String> = None;
    let mut kl_corpus: Option<String> = None;
    let mut bench_spec = false;
    let mut dump_golden_json: Option<String> = None;
    let mut full_bench_json: Option<String> = None;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "-m" | "--model" if i + 1 < args.len() => {
                model_dir = args[i + 1].clone();
                i += 2;
            }
            "-p" | "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--raw-prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                raw_prompt = true;
                i += 2;
            }
            "--prompt-file" if i + 1 < args.len() => {
                prompt = std::fs::read_to_string(&args[i + 1]).expect("read --prompt-file");
                i += 2;
            }
            "-n" | "--max-tokens" if i + 1 < args.len() => {
                max_tokens = args[i + 1].parse().unwrap_or(max_tokens);
                i += 2;
            }
            "--temp" | "--temperature" if i + 1 < args.len() => {
                temperature = args[i + 1].parse().unwrap_or(temperature);
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                top_p = args[i + 1].parse().unwrap_or(top_p);
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                top_k = args[i + 1].parse().unwrap_or(top_k);
                i += 2;
            }
            "--min-p" if i + 1 < args.len() => {
                min_p = args[i + 1].parse().unwrap_or(min_p);
                i += 2;
            }
            "--mtp-depth" if i + 1 < args.len() => {
                mtp_depth = args[i + 1].parse().unwrap_or(mtp_depth);
                i += 2;
            }
            "--no-mtp" => {
                mtp_depth = 0;
                i += 1;
            }
            "--dense" if i + 1 < args.len() => {
                dense_precision = if args[i + 1].eq_ignore_ascii_case("bf16") {
                    DensePrecision::Bf16
                } else {
                    DensePrecision::Fp8
                };
                i += 2;
            }
            "--max-seq" if i + 1 < args.len() => {
                max_seq = args[i + 1].parse().unwrap_or(max_seq);
                i += 2;
            }
            "--kv-pool-tokens" | "--kv-initial-tokens" if i + 1 < args.len() => {
                kv_pool_tokens = args[i + 1].parse().unwrap_or(kv_pool_tokens);
                i += 2;
            }
            "--kv-elastic" => {
                kv_elastic = true;
                i += 1;
            }
            "--prefill-chunk" if i + 1 < args.len() => {
                prefill_chunk = args[i + 1].parse().unwrap_or(prefill_chunk);
                i += 2;
            }
            "--lanes" if i + 1 < args.len() => {
                lanes = args[i + 1].parse().unwrap_or(lanes);
                i += 2;
            }
            "--vram-mb" if i + 1 < args.len() => {
                pager.vram_budget_mb = args[i + 1].parse().unwrap_or(pager.vram_budget_mb);
                i += 2;
            }
            "--ram-mb" if i + 1 < args.len() => {
                pager.ram_budget_mb = args[i + 1].parse().unwrap_or(pager.ram_budget_mb);
                i += 2;
            }
            "--rescue-mode" if i + 1 < args.len() => {
                pager.rescue_mode = parse_rescue_mode(&args[i + 1]);
                i += 2;
            }
            "--priors-update" => {
                pager.priors_update = true;
                i += 1;
            }
            "--no-think" => {
                enable_thinking = Some(false);
                i += 1;
            }
            "--effort" if i + 1 < args.len() => {
                effort = Some(args[i + 1].clone());
                i += 2;
            }
            "--kl-dump" if i + 1 < args.len() => {
                kl_dump = Some(args[i + 1].clone());
                i += 2;
            }
            "--kl-eval" if i + 1 < args.len() => {
                kl_eval = Some(args[i + 1].clone());
                i += 2;
            }
            "--kl-corpus" if i + 1 < args.len() => {
                kl_corpus = Some(args[i + 1].clone());
                i += 2;
            }
            "--bench-spec" => {
                bench_spec = true;
                i += 1;
            }
            "--dump-golden-json" if i + 1 < args.len() => {
                dump_golden_json = Some(args[i + 1].clone());
                i += 2;
            }
            "--full-bench-json" if i + 1 < args.len() => {
                full_bench_json = Some(args[i + 1].clone());
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let model_dir = resolve_nemochonk_model_dir(model_dir);

    ParsedNemoChonkCli {
        model_dir,
        ecfg: NemoChonkEngineConfig {
            max_seq,
            kv_pool_tokens,
            kv_elastic,
            prefill_chunk,
            num_lanes: lanes,
            dense_precision,
            mtp_depth,
            pager,
        },
        prompt,
        raw_prompt,
        max_tokens,
        temperature,
        top_p,
        top_k,
        min_p,
        effort,
        enable_thinking,
        kl_dump,
        kl_eval,
        kl_corpus,
        bench_spec,
        dump_golden_json,
        full_bench_json,
    }
}

fn build_numeric_token_map(
    tok: &smalltide_io::tokenizer::BpeTokenizer,
) -> smalltide_model_nemochonk::suffix_spec::NumericTokenMap {
    let vocab_size = tok.vocab_size() as u32;
    smalltide_model_nemochonk::suffix_spec::NumericTokenMap::from_vocab_pieces(
        (0..vocab_size).filter_map(|id| {
            if tok.is_special(id) {
                return None;
            }
            std::str::from_utf8(tok.token_bytes(id))
                .ok()
                .map(|s| (id, s))
        }),
    )
}

pub fn run_nemochonk_generate(args: &[String]) {
    let cli = parse_nemochonk_cli(args);
    let model_path = Path::new(&cli.model_dir);
    let tok = load_nemochonk_tokenizer(model_path).unwrap_or_else(|e| {
        eprintln!(
            "error: failed to load NemoChonk tokenizer from '{}': {e}\n  hint: set SMALLTIDE_MODEL_DIR in your .env or pass -m <model_dir>",
            model_path.display()
        );
        std::process::exit(1);
    });
    let backend = Arc::new(GpuBackend::new_auto().unwrap_or_else(|e| {
        eprintln!("error: failed to initialize GPU backend (CUDA/HIP): {e}");
        std::process::exit(1);
    }));
    let mut engine = NemoChonkEngine::load(Arc::clone(&backend), model_path, cli.ecfg).unwrap_or_else(|e| {
        eprintln!("error: failed to load NemoChonkEngine from '{}': {e}", model_path.display());
        std::process::exit(1);
    });
    let nmap = build_numeric_token_map(&tok);
    eprintln!("[nemochonk-suffix] NumericTokenMap ready: {} numeric tokens", nmap.len());
    engine.set_numeric_token_map(nmap);
    let mut adapter = NemoChonkServingAdapter::text_only(engine);
    let formatter = NemoChonkFormatter {
        model_id: std::env::var("SMALLTIDE_MODEL_ID")
            .unwrap_or_else(|_| DEFAULT_NEMOCHONK_MODEL_ID.to_string()),
    };

    if cli.kl_dump.is_some() || cli.kl_eval.is_some() {
        run_kl_eval(
            &mut adapter,
            &tok,
            &formatter,
            cli.kl_dump.as_deref(),
            cli.kl_eval.as_deref(),
            cli.kl_corpus.as_deref(),
        );
        adapter.engine.pager.maybe_save_priors(1);
        if cli.full_bench_json.is_none() {
            return;
        }
    }

    if let Some(ref out_bench_path) = cli.full_bench_json {
        run_nemochonk_full_bench_suite(&mut adapter, &tok, &formatter, out_bench_path);
        adapter.engine.pager.maybe_save_priors(1);
        return;
    }

    if cli.bench_spec {
        let (tps, al) = bench_spec_speed(&mut adapter, &tok, &formatter);
        adapter.engine.pager.maybe_save_priors(1);
        println!(
            "[nemochonk-bench-spec] mtp_depth={} | {:.2} tok/s | avg_accept_len={:.3}",
            adapter.engine.mtp_depth, tps, al
        );
        return;
    }

    let prompt_ids = if cli.raw_prompt {
        tok.encode(&cli.prompt)
    } else {
        let msgs = vec![ChatMessage::simple("user", &cli.prompt)];
        let opts = ChatEncodeOptions {
            enable_thinking: cli.enable_thinking,
            reasoning_effort: cli.effort.as_deref(),
            ..Default::default()
        };
        formatter
            .encode_chat(&tok, &msgs, &opts)
            .expect("encode NemoChonk chat prompt")
            .token_ids
    };

    let t_pf = Instant::now();
    let logits = adapter
        .engine
        .prefill(&prompt_ids)
        .expect("NemoChonk prefill");
    let pf_secs = t_pf.elapsed().as_secs_f64();
    eprintln!(
        "[nemochonk] Prefilled {} tokens in {:.2} ms ({:.1} tok/s)",
        prompt_ids.len(),
        pf_secs * 1000.0,
        prompt_ids.len() as f64 / pf_secs.max(1e-6)
    );

    if let Some(ref out_json) = cli.dump_golden_json {
        let mut indexed: Vec<(usize, f32)> = logits.iter().copied().enumerate().collect();
        indexed.sort_by(|a, b| b.1.total_cmp(&a.1));
        let top10: Vec<serde_json::Value> = indexed
            .iter()
            .take(10)
            .enumerate()
            .map(|(rank, &(id, v))| {
                serde_json::json!({
                    "rank": rank,
                    "token_id": id,
                    "token_str": tok.decode(&[id as u32]),
                    "logit": v,
                })
            })
            .collect();
        let top1_id = indexed[0].0 as u32;
        let mtp_drafts = if adapter.engine.mtp_depth > 0 {
            if let Some(ref mtp_w) = adapter.engine.weights.mtp {
                smalltide_model_nemochonk::mtp::nemochonk_mtp_draft_greedy(
                    &*adapter.engine.backend,
                    &adapter.engine.cfg,
                    &adapter.engine.weights,
                    mtp_w,
                    &mut adapter.engine.pager,
                    &mut adapter.engine.kv_pool,
                    &adapter.engine.ik_pool,
                    &mut adapter.engine.lanes[0],
                    &adapter.engine.sc,
                    top1_id,
                    adapter.engine.mtp_depth,
                    true,
                    adapter.engine.compute_stream,
                )
                .unwrap_or_default()
            } else {
                Vec::new()
            }
        } else {
            Vec::new()
        };
        let payload = serde_json::json!({
            "prompt_ids": prompt_ids,
            "top1_id": top1_id,
            "top10": top10,
            "mtp_drafts": mtp_drafts,
            "mtp_draft_text": tok.decode(&mtp_drafts),
        });
        std::fs::write(out_json, serde_json::to_string_pretty(&payload).unwrap())
            .expect("write --dump-golden-json");
        println!("[nemochonk-golden] top1={top1_id} mtp_drafts={mtp_drafts:?} -> {out_json}");
        if cli.max_tokens == 0 {
            return;
        }
        // Reset & re-prefill cleanly if continuing to decode after standalone draft probe.
        let _ = adapter.engine.prefill(&prompt_ids).unwrap();
    }

    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut cur = if cli.temperature <= 1e-4 {
        argmax_logits(&logits)
    } else {
        sample_from_logits_min_p(&logits, cli.temperature, cli.top_p, cli.top_k, cli.min_p, &mut rng)
    };

    let mut utf8 = Utf8Stream::default();
    let mut emitted_ids = Vec::with_capacity(cli.max_tokens);
    let mut in_think = prompt_ids.last().copied() == Some(NC_THINK);

    if !adapter.is_stop_token(cur) && cli.max_tokens > 0 {
        emitted_ids.push(cur);
        if cur == NC_THINK {
            in_think = true;
            print!("[THINK]");
        } else if cur == NC_THINK_END {
            in_think = false;
            print!("[/THINK]");
        } else {
            print!("{}", utf8.push(tok.token_bytes(cur)));
        }
        let _ = std::io::stdout().flush();
    }

    let t_dec = Instant::now();
    while emitted_ids.len() < cli.max_tokens && !adapter.is_stop_token(cur) {
        let batch = if adapter.has_drafter() {
            if cli.temperature <= 1e-4 {
                adapter
                    .speculative_step_greedy_lane(0, cur)
                    .expect("NemoChonk MTP greedy step")
            } else {
                let phase = PhaseTempConfig {
                    in_think,
                    think_temp: cli.temperature,
                    answer_temp: cli.temperature,
                    think_start_id: NC_THINK,
                    think_end_id: NC_THINK_END,
                    early_close_id: Some(NC_TOOL_CALLS),
                };
                adapter
                    .speculative_step_phase_lane(
                        0,
                        cur,
                        phase,
                        cli.top_p,
                        cli.top_k,
                        cli.min_p,
                        &mut rng,
                    )
                    .expect("NemoChonk MTP sampled step")
            }
        } else if cli.temperature <= 1e-4 {
            vec![adapter
                .decode_step_greedy_lane(0, cur)
                .expect("NemoChonk greedy step")]
        } else {
            let lg = adapter
                .decode_step_lane(0, cur)
                .expect("NemoChonk decode step");
            vec![sample_from_logits_min_p(
                &lg,
                cli.temperature,
                cli.top_p,
                cli.top_k,
                cli.min_p,
                &mut rng,
            )]
        };

        for &tid in &batch {
            cur = tid;
            if adapter.is_stop_token(tid) || emitted_ids.len() >= cli.max_tokens {
                break;
            }
            emitted_ids.push(tid);
            if tid == NC_THINK {
                in_think = true;
                print!("[THINK]");
            } else if tid == NC_THINK_END {
                in_think = false;
                print!("[/THINK]");
            } else {
                print!("{}", utf8.push(tok.token_bytes(tid)));
            }
            let _ = std::io::stdout().flush();
        }
    }
    println!();

    let dec_secs = t_dec.elapsed().as_secs_f64();
    let dec_toks = emitted_ids.len().saturating_sub(1);
    let tm = adapter.tide_metrics();
    let tot_routes = tm.vram_hits + tm.ram_rescues + tm.nvme_rescues + tm.rescues_skipped;
    let hit_pct = if tot_routes > 0 {
        100.0 * tm.vram_hits as f64 / tot_routes as f64
    } else {
        100.0
    };
    adapter.engine.pager.maybe_save_priors(1);
    eprintln!(
        "[nemochonk] Decoded {} tokens in {:.2}s ({:.2} tok/s) | mtp_depth={} (steps={}, acc={}/{} = {:.1}%, al={:.2}) | TideLM hit={:.1}% (ram_rescues={}, gpu_rescue_pairs={}, nvme_rescues={}, skipped_wt={:.2}%)",
        dec_toks,
        dec_secs,
        dec_toks as f64 / dec_secs.max(1e-6),
        adapter.engine.mtp_depth,
        adapter.engine.spec_stats.steps,
        adapter.engine.spec_stats.accepted,
        adapter.engine.spec_stats.drafted,
        if adapter.engine.spec_stats.drafted > 0 {
            100.0 * adapter.engine.spec_stats.accepted as f64
                / adapter.engine.spec_stats.drafted as f64
        } else {
            0.0
        },
        adapter.engine.spec_stats.avg_accept_len(),
        hit_pct,
        tm.ram_rescues,
        adapter.engine.pager.stats.gpu_rescue_pairs,
        tm.nvme_rescues,
        if tm.routed_weight_total > 0.0 {
            100.0 * tm.routed_weight_skipped / tm.routed_weight_total
        } else {
            0.0
        }
    );
}

pub fn run_nemochonk_serve(args: &[String]) {
    let cli = parse_nemochonk_cli(args);
    let host = std::env::var("SMALLTIDE_HOST").unwrap_or_else(|_| "127.0.0.1".to_string());
    let port: u16 = std::env::var("SMALLTIDE_PORT")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(8000);
    let model_path = Path::new(&cli.model_dir);
    let tok = load_nemochonk_tokenizer(model_path).unwrap_or_else(|e| {
        eprintln!(
            "error: failed to load NemoChonk tokenizer from '{}': {e}\n  hint: set SMALLTIDE_MODEL_DIR in your .env or pass -m <model_dir>",
            model_path.display()
        );
        std::process::exit(1);
    });
    let backend = Arc::new(GpuBackend::new_auto().unwrap_or_else(|e| {
        eprintln!("error: failed to initialize GPU backend (CUDA/HIP): {e}");
        std::process::exit(1);
    }));
    let mut engine = NemoChonkEngine::load(Arc::clone(&backend), model_path, cli.ecfg).unwrap_or_else(|e| {
        eprintln!("error: failed to load NemoChonkEngine from '{}': {e}", model_path.display());
        std::process::exit(1);
    });
    let nmap = build_numeric_token_map(&tok);
    eprintln!("[nemochonk-suffix] NumericTokenMap ready: {} numeric tokens", nmap.len());
    engine.set_numeric_token_map(nmap);
    // `serve` learns routing priors by default (saved to `tide_priors.json` next to the experts file,
    // loaded ahead of the bundled seed on the next start), like qwen4. With every expert in VRAM the
    // placement never changes and recording would read the routes back after every layer, so it stays
    // off there unless `SMALLTIDE_PRIORS_UPDATE=1` / `--priors-update` asks for it.
    let explicit_priors = std::env::var_os("SMALLTIDE_PRIORS_UPDATE").is_some()
        || args.iter().any(|a| a == "--priors-update");
    if !explicit_priors {
        engine.pager.priors_update = !engine.pager.all_resident;
    }
    if engine.pager.priors_update {
        eprintln!("[nemochonk-tide] Learning routing priors (saved to tide_priors.json next to the experts file)");
    }
    let adapter = NemoChonkServingAdapter::with_vision(engine);
    let formatter = Arc::new(NemoChonkFormatter {
        model_id: std::env::var("SMALLTIDE_MODEL_ID")
            .unwrap_or_else(|_| DEFAULT_NEMOCHONK_MODEL_ID.to_string()),
    });
    run_hybrid_serve(adapter, tok, formatter, &host, port, None);
}

fn run_nemochonk_full_bench_suite(
    adapter: &mut NemoChonkServingAdapter,
    tok: &smalltide_io::tokenizer::BpeTokenizer,
    formatter: &NemoChonkFormatter,
    out_path: &str,
) {
    // 1. Multi-domain calibration passes to warm learned priors across English, Japanese, Rust,
    // Python, math, SQL, and tool-calling patterns.
    let calib_prompts = [
        "Implement a lock-free work-stealing deque in Rust with atomic epoch reclamation.",
        "現代のLLM推論における3階層MoEページングとElastic Paged KVキャッシュの設計を日本語で詳しく解説してください。",
        "Prove by induction that the sum of the first n cubes equals (n(n+1)/2)^2 and give a Python verification script.",
        "Write an ANSI SQL window query computing rolling 7-day p95 latency and anomaly flags per region.",
        "Explain Gated DeltaProduct linear attention vs Sparse MQA with Lightning Indexer in Transformer architectures.",
        "Design a JSON-RPC tool invocation schema for a distributed GPU cluster telemetry service.",
    ];
    let no_think_opts = ChatEncodeOptions {
        enable_thinking: Some(false),
        ..Default::default()
    };
    for p in calib_prompts {
        let msgs = vec![ChatMessage::simple("user", p)];
        let enc = formatter.encode_chat(tok, &msgs, &no_think_opts).unwrap();
        adapter.reset_lane(0).unwrap();
        let lg = adapter.engine.prefill(&enc.token_ids).unwrap();
        let mut cur = argmax_logits(&lg);
        for _ in 0..32 {
            if adapter.is_stop_token(cur) {
                break;
            }
            cur = adapter.decode_step_greedy_lane(0, cur).unwrap();
        }
    }
    adapter.engine.pager.maybe_save_priors(1);

    // 2. Chunked prefill throughput at 512 and 2048 tokens.
    let base_text = "The Gated DeltaProduct recurrence maintains a 3-Householder orthogonal transition state while Sparse MQA selects top-2048 Lightning Indexer keys. ";
    let base_ids = tok.encode(base_text);
    let make_len = |n: usize| -> Vec<u32> {
        let mut v = vec![1u32];
        while v.len() < n {
            v.extend_from_slice(&base_ids);
        }
        v.truncate(n);
        v
    };
    let ids_512 = make_len(512);
    let ids_2048 = make_len(2048);

    adapter.reset_lane(0).unwrap();
    let _ = adapter.engine.prefill(&ids_512[..64]).unwrap(); // warmup
    adapter.reset_lane(0).unwrap();
    let t_pf512 = Instant::now();
    let _ = adapter.engine.prefill(&ids_512).unwrap();
    let pf512_s = t_pf512.elapsed().as_secs_f64();

    adapter.reset_lane(0).unwrap();
    let t_pf2048 = Instant::now();
    let _ = adapter.engine.prefill(&ids_2048).unwrap();
    let pf2048_s = t_pf2048.elapsed().as_secs_f64();

    // 3. Exact 128-token greedy lossless MTP verification & speed sweep (d = 0, 1, 2, 3).
    let verify_msgs = vec![ChatMessage::simple(
        "user",
        "Write an iterative merge sort implementation in Rust with clear comments and complexity analysis.",
    )];
    let verify_ids = formatter
        .encode_chat(tok, &verify_msgs, &no_think_opts)
        .unwrap()
        .token_ids;
    let orig_depth = adapter.engine.mtp_depth;
    let target_gen = 128usize;

    let mut ref_tokens: Vec<u32> = Vec::new();
    let mut depth_results = Vec::new();

    for depth in [0usize, 1, 2, 3] {
        if depth > 0 && adapter.engine.weights.mtp.is_none() {
            continue;
        }
        adapter.engine.mtp_depth = depth;
        adapter.reset_spec_stats();
        adapter.reset_tide_eval_counters();
        adapter.reset_lane(0).unwrap();
        let lg = adapter.engine.prefill(&verify_ids).unwrap();
        let mut cur = argmax_logits(&lg);
        let mut seq = vec![cur];
        let t0 = Instant::now();
        while seq.len() < target_gen && !adapter.is_stop_token(cur) {
            let batch = if depth == 0 {
                vec![adapter.decode_step_greedy_lane(0, cur).unwrap()]
            } else {
                adapter.speculative_step_greedy_lane(0, cur).unwrap()
            };
            for &t in &batch {
                if seq.len() >= target_gen {
                    break;
                }
                seq.push(t);
                cur = t;
                if adapter.is_stop_token(t) {
                    break;
                }
            }
        }
        let secs = t0.elapsed().as_secs_f64();
        let dec_n = seq.len().saturating_sub(1);
        let tps = dec_n as f64 / secs.max(1e-6);
        let mismatches = if depth == 0 {
            ref_tokens = seq.clone();
            0usize
        } else {
            let cmp_len = ref_tokens.len().min(seq.len());
            let mut mm = ref_tokens[..cmp_len]
                .iter()
                .zip(&seq[..cmp_len])
                .filter(|(a, b)| a != b)
                .count();
            mm += ref_tokens.len().abs_diff(seq.len());
            mm
        };
        let st = adapter.spec_stats();
        depth_results.push(serde_json::json!({
            "mtp_depth": depth,
            "tokens_generated": seq.len(),
            "decode_tok_s": (tps * 100.0).round() / 100.0,
            "greedy_mismatches_vs_d0": mismatches,
            "spec_steps": st.steps,
            "drafted": st.drafted,
            "accepted": st.accepted,
            "accept_rate_pct": if st.drafted > 0 { (1000.0 * st.accepted as f64 / st.drafted as f64).round() / 10.0 } else { 0.0 },
            "avg_accept_len": (st.avg_accept_len() * 1000.0).round() / 1000.0,
        }));
        eprintln!(
            "[nemochonk-suite] depth={depth} | {tps:.2} tok/s | mismatches={mismatches} | al={:.3}",
            st.avg_accept_len()
        );
    }

    adapter.engine.mtp_depth = orig_depth.max(3).min(if adapter.engine.weights.mtp.is_some() { 3 } else { 0 });
    let (bench256_tps, bench256_al) = bench_spec_speed(adapter, tok, formatter);

    let report = serde_json::json!({
        "dense_precision": format!("{:?}", adapter.engine.weights.precision),
        "prefill_512_ms": (pf512_s * 10000.0).round() / 10.0,
        "prefill_512_tok_s": ((512.0 / pf512_s) * 10.0).round() / 10.0,
        "prefill_2048_ms": (pf2048_s * 10000.0).round() / 10.0,
        "prefill_2048_tok_s": ((2048.0 / pf2048_s) * 10.0).round() / 10.0,
        "mtp_depth_sweep_128tok": depth_results,
        "bench_spec_2x256_d3_tok_s": (bench256_tps * 100.0).round() / 100.0,
        "bench_spec_2x256_d3_avg_accept_len": (bench256_al * 1000.0).round() / 1000.0,
        "sample_output_preview": tok.decode(&ref_tokens),
    });
    std::fs::write(out_path, serde_json::to_string_pretty(&report).unwrap())
        .expect("write --full-bench-json");
    println!("[nemochonk-full-bench] wrote {out_path}");
}

/// Zero-file, low-DRAM synthetic Mistral 5 Nano benchmark (`smalltide-cli bench-nemochonk-synth`).
///
/// Designed for performance tuning on 16 GB VRAM + 16 GB DRAM PCs (e.g. AMD RX 9070 XT):
/// - Requires ZERO model checkpoint files on disk
/// - Uses `< 256 MiB` host DRAM and `~8–10 GiB` VRAM (configurable via `--vram-mb`)
/// - Runs full 40-block Mistral 5 Nano prefill + decode (with optional `--mtp-depth 0..3`)
///   against aliased neuron-major MXFP4 slabs with 100% VRAM hit and realistic ~15% ReLU^2 sparsity.
pub fn run_nemochonk_bench_synth(args: &[String]) {
    let mut prefill_len = 2048usize;
    let mut decode_steps = 64usize;
    let mut prefill_chunk = 512usize;
    let mut mtp_depth = 0usize;
    let mut vram_mb = 4096usize;
    let mut ktiming = false;
    let mut segtime = false;
    let mut suite = false;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--prefill" if i + 1 < args.len() => {
                prefill_len = args[i + 1].parse().expect("invalid --prefill");
                i += 2;
            }
            "--decode" if i + 1 < args.len() => {
                decode_steps = args[i + 1].parse().expect("invalid --decode");
                i += 2;
            }
            "--chunk" if i + 1 < args.len() => {
                prefill_chunk = args[i + 1].parse().expect("invalid --chunk");
                i += 2;
            }
            "--mtp-depth" if i + 1 < args.len() => {
                mtp_depth = args[i + 1].parse().expect("invalid --mtp-depth");
                i += 2;
            }
            "--vram-mb" if i + 1 < args.len() => {
                vram_mb = args[i + 1].parse().expect("invalid --vram-mb");
                i += 2;
            }
            "--ktiming" => {
                ktiming = true;
                i += 1;
            }
            "--segtime" => {
                segtime = true;
                i += 1;
            }
            "--suite" => {
                suite = true;
                ktiming = true;
                i += 1;
            }
            "--help" | "-h" => {
                println!("Usage: smalltide-cli bench-nemochonk-synth [options]");
                println!("  --prefill <N>     Prompt length to prefill (default: 2048; 0 skips prefill)");
                println!("  --decode <N>      Number of decode steps to measure (default: 64)");
                println!("  --chunk <N>       Prefill chunk size (default: 512)");
                println!("  --mtp-depth <0-3> MTP speculative depth (default: 0 = spec off)");
                println!("  --vram-mb <N>     Synthetic MXFP4 expert pool VRAM in MiB (default: 4096)");
                println!("  --ktiming         Print per-kernel GPU timing breakdown for prefill & decode");
                println!("  --segtime         Print per-segment GPU timing breakdown for decode");
                println!("  --suite           Run 512 + 2048 prefill + 64-step decode + ktiming in one pass");
                return;
            }
            other => {
                eprintln!("Unknown option '{other}' (pass --help for usage)");
                std::process::exit(1);
            }
        }
    }

    let backend = Arc::new(GpuBackend::new_auto().expect("GPU backend required"));
    if let Ok(info) = smalltide_core::ComputeBackend::device_info(&*backend) {
        println!(
            "=== SmallTide Synthetic NemoChonk-Nano Benchmark ===\nGPU: {} ({}) | VRAM: {:.1} GiB total, {:.1} GiB free",
            info.device_name,
            info.backend_name,
            info.total_vram_bytes as f64 / (1u64 << 30) as f64,
            info.free_vram_bytes as f64 / (1u64 << 30) as f64,
        );
    }

    let max_seq = (prefill_len + decode_steps * (mtp_depth + 1) + 256).max(2048);
    let ecfg = NemoChonkEngineConfig {
        max_seq,
        kv_pool_tokens: max_seq,
        kv_elastic: false,
        prefill_chunk: prefill_chunk.min(backend.max_prefill_chunk()).max(16),
        num_lanes: 1,
        dense_precision: DensePrecision::Fp8,
        mtp_depth,
        pager: TidePagerConfig {
            vram_budget_mb: vram_mb,
            ram_budget_mb: 0,
            rescue_ring_slots: 0,
            rescue_mode: TideRescueMode::Disabled,
            ..TidePagerConfig::default()
        },
    };
    let mut engine = NemoChonkEngine::load_synthetic(Arc::clone(&backend), ecfg)
        .expect("NemoChonkEngine::load_synthetic");

    // 1. Prefill benchmark (warmup 1 short call + optional suite 512 + measured prefill_len)
    let mut cur_tok: u32;
    if prefill_len > 0 {
        let warm_ids: Vec<u32> = (0..64u32).map(|i| 10 + (i % 1000)).collect();
        let _ = engine.prefill(&warm_ids).expect("warmup prefill");
        engine.reset_lane(0).expect("reset lane");

        if suite && prefill_len != 512 {
            let p512: Vec<u32> = (0..512u32).map(|i| 10 + ((i * 17) % 4000)).collect();
            let t512 = Instant::now();
            let _ = engine.prefill(&p512).expect("suite prefill 512");
            let s512 = t512.elapsed().as_secs_f64();
            println!(
                "[synth-prefill] 512 tok (chunk={}) in {:.2} ms -> {:.1} tok/s",
                engine.prefill_chunk,
                s512 * 1e3,
                512.0 / s512.max(1e-6),
            );
            engine.reset_lane(0).expect("reset lane");
        }

        let prompt: Vec<u32> = (0..prefill_len as u32).map(|i| 10 + ((i * 17) % 4000)).collect();
        if ktiming {
            let _ = backend.set_kernel_timing(true);
            let _ = backend.take_kernel_times();
        }
        let t0 = Instant::now();
        let logits = engine.prefill(&prompt).expect("measured prefill");
        let pf_s = t0.elapsed().as_secs_f64();
        cur_tok = argmax_logits(&logits);
        println!(
            "[synth-prefill] {} tok (chunk={}) in {:.2} ms -> {:.1} tok/s",
            prefill_len,
            engine.prefill_chunk,
            pf_s * 1e3,
            prefill_len as f64 / pf_s.max(1e-6),
        );
        if ktiming {
            let mut kt = backend.take_kernel_times();
            let _ = backend.set_kernel_timing(false);
            kt.sort_by(|a, b| b.2.total_cmp(&a.2));
            let tot: f64 = kt.iter().map(|x| x.2).sum();
            println!("  [prefill ktiming] total GPU kernel time = {tot:.2} ms (top 15):");
            for (nm, cnt, ms) in kt.iter().take(15) {
                println!("    {nm:40} {cnt:5}x  {ms:7.2} ms ({:5.1}%)", 100.0 * ms / tot.max(1e-9));
            }
        }
    } else {
        let _ = engine.prefill(&[1u32, 42, 77, 128]).expect("seed prefill");
        cur_tok = 42;
    }

    // 2. Decode warmup (4 steps so AutoGraph captures & compiles steady-state graph)
    for _ in 0..4 {
        if mtp_depth == 0 {
            cur_tok = engine.decode_step_greedy_lane(0, cur_tok).expect("warmup decode");
        } else {
            let out = engine.speculative_step_greedy_lane(0, cur_tok).expect("warmup spec");
            if let Some(&last) = out.last() {
                cur_tok = last;
            }
        }
    }

    // 3. Measured decode steps
    if ktiming {
        let _ = backend.set_kernel_timing(true);
        let _ = backend.take_kernel_times();
    }
    if segtime {
        let _ = backend.set_segment_timing(true);
        let _ = backend.take_segment_times();
    }
    let _ = backend.take_host_stats();
    let ag_before = backend.auto_graph_stats();
    let t_dec = Instant::now();
    let mut emitted = 0usize;
    for _ in 0..decode_steps {
        if mtp_depth == 0 {
            cur_tok = engine.decode_step_greedy_lane(0, cur_tok).expect("decode step");
            emitted += 1;
        } else {
            let out = engine.speculative_step_greedy_lane(0, cur_tok).expect("spec step");
            emitted += out.len();
            if let Some(&last) = out.last() {
                cur_tok = last;
            }
        }
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    let ag_after = backend.auto_graph_stats();
    println!(
        "[synth-decode]  {} steps ({} tok, mtp_depth={}) in {:.2} ms -> {:.2} tok/s ({:.2} ms/step)",
        decode_steps,
        emitted,
        mtp_depth,
        dec_s * 1e3,
        emitted as f64 / dec_s.max(1e-6),
        dec_s * 1e3 / decode_steps.max(1) as f64,
    );
    if let (Some(b), Some(a)) = (ag_before, ag_after) {
        println!(
            "  [autograph] replays={} kernels_replayed={} arg_updates={} eager={} graphs_built={}",
            a.0 - b.0,
            a.1 - b.1,
            a.2 - b.2,
            a.3 - b.3,
            a.4 - b.4,
        );
    }
    {
        let hs = backend.take_host_stats();
        let steps = decode_steps.max(1) as f64;
        println!(
            "  [host-stats] launches={} ({:.1}/step) launch_ms={:.2} ({:.3} ms/step) syncs={} ({:.1}/step) sync_wait_ms={:.2} ({:.3} ms/step)",
            hs.launches,
            hs.launches as f64 / steps,
            hs.launch_ms,
            hs.launch_ms / steps,
            hs.syncs,
            hs.syncs as f64 / steps,
            hs.sync_wait_ms,
            hs.sync_wait_ms / steps,
        );
    }
    if segtime {
        let mut st = backend.take_segment_times();
        let _ = backend.set_segment_timing(false);
        st.sort_by(|a, b| b.2.total_cmp(&a.2));
        let tot: f64 = st.iter().map(|x| x.2).sum();
        println!("  [decode segtime] total = {tot:.2} ms ({:.2} ms/step):", tot / decode_steps.max(1) as f64);
        for (nm, cnt, ms) in &st {
            println!("    {nm:36} {cnt:5}x  {:6.3} ms/step ({:5.1}%)", ms / decode_steps.max(1) as f64, 100.0 * ms / tot.max(1e-9));
        }
    }
    if ktiming {
        let mut kt = backend.take_kernel_times();
        let _ = backend.set_kernel_timing(false);
        kt.sort_by(|a, b| b.2.total_cmp(&a.2));
        let tot: f64 = kt.iter().map(|x| x.2).sum();
        println!("  [decode ktiming] total GPU kernel time = {tot:.2} ms ({:.2} ms/step, top 20):", tot / decode_steps.max(1) as f64);
        for (nm, cnt, ms) in kt.iter().take(20) {
            println!(
                "    {nm:40} {cnt:5}x  {:6.3} ms/step ({:5.1}%)",
                ms / decode_steps.max(1) as f64,
                100.0 * ms / tot.max(1e-9)
            );
        }
    }
}
