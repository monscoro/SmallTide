//! High-level Qwen4-35B-A3B Inference Engine (CUDA & ROCm HIP!) with:
//! - Chunked prefill + TideLM 3-tier Adaptive NVFP4 Expert Loading
//! - NVMe PLE N-gram store (0 GiB VRAM, tiny hot-row RAM LRU)
//! - Single-token decode & DFlash2 block-diffusion speculative decoding (exact rollback!)
//! - Prefix checkpointing for fast multi-turn TTFT

use crate::config::Qwen4Config;
use crate::dflash2::{Qwen4DFlash2Drafter, QWEN4_DFLASH_BLOCK, QWEN4_DFLASH_TAP_LAYERS};
use crate::forward::{qwen4_forward_decode_batch, qwen4_forward_rows, DFlashTapMode};
use crate::kv_pager::{Qwen4KvPool, QWEN4_KV_PAGE_POS};
use crate::mtp::Qwen4MtpDrafter;
use crate::packer::{
    detect_qwen4_expert_dtype, pack_qwen4_model, qwen4_slab_layout, qwen4_stide_filename,
};
use crate::pager::{Qwen4BulkRebalanceReport, Qwen4TidePager, Qwen4TidePagerConfig};
use crate::ple::PleNgramStore;
use crate::state::{Qwen4KvSnapshot, Qwen4PrefixCheckpoint, Qwen4Scratch, Qwen4SeqState};
use crate::vision::{Qwen4ImageSpan, Qwen4VisionEncodeStats, Qwen4VisionTower};
use crate::weights::{DensePrecision, Qwen4DenseWeights, Qwen4OverlayReloadReport};
use smalltide_core::{ComputeBackend, DeviceBuf, Event, QueueKind, Result, Stream};
use smalltide_tide::expert_map::ExpertMap;
use smalltide_tide::sampling::{
    finalize_scaled_probs, sample_from_probs, truncated_target_probs,
};
pub use smalltide_tide::sampling::{
    argmax_logits, finalize_scaled_probs as finalize_scaled_probs_pub, resolve_kv_pool_tokens,
    sample_from_logits, sample_from_logits_penalized, sample_from_probs as sample_from_probs_pub,
    truncated_target_probs as truncated_target_probs_pub, verify_speculative_window_with_phase,
    BatchDecodeReq, PhaseTempConfig, SpecStats as Qwen4SpecStats,
};
pub use smalltide_tide::vram_pressure::{
    VramPoolSnapshot, VramPressureAction, VramPressureController,
    VramPressureStats as Qwen4VramPressureStats,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

#[derive(Debug, Clone)]
pub struct Qwen4EngineConfig {
    pub model_dir: PathBuf,
    pub dflash2_dir: Option<PathBuf>,
    /// Enable Qwen4's built-in 1-layer QSA+MoE MTP drafter (uses `mtp.*` inside `model_dir`).
    pub enable_mtp: bool,
    /// Maximum number of speculative tokens drafted per step by MTP (`1..=7`, default `5`).
    pub mtp_k: usize,
    /// Cumulative probability floor for Adaptive-K MTP early stopping (`0.0` = fixed `mtp_k`,
    /// e.g. `0.40` stops drafting early when `prod(p_draft) < 0.40`).
    pub mtp_conf: f32,
    pub max_seq: usize,
    /// Maximum shared KV pool capacity in tokens across all concurrent lanes (`0` = same as `max_seq`).
    /// Setting this larger than `max_seq` (e.g. `max_seq=1048576`, `kv_pool_tokens=2097152`) lets
    /// multiple long-context conversations run concurrently without increasing per-lane `ik_comp`
    /// or `qsa_scores` scratch VRAM!
    pub kv_pool_tokens: usize,
    /// Initial shared KV pool capacity in tokens for Elastic KV (`0` = static full pool).
    /// When `< kv_pool_tokens` and VRAM cannot hold 100% experts + full KV pool simultaneously,
    /// starts compact so TideLM holds more resident experts, then dynamically grows up to
    /// `kv_pool_tokens` by borrowing tail VRAM expert slots and shrinks back when idle.
    pub kv_initial_tokens: usize,
    pub lanes: usize,
    pub prefill_chunk: usize,
    pub dense_precision: DensePrecision,
    pub lm_head_precision: DensePrecision,
    pub ple_ram_cache_mb: usize,
    pub pager: Qwen4TidePagerConfig,
}

impl Qwen4EngineConfig {
    pub fn new(model_dir: impl Into<PathBuf>) -> Self {
        Self {
            model_dir: model_dir.into(),
            dflash2_dir: None,
            enable_mtp: false,
            mtp_k: 6,
            mtp_conf: 0.35,
            max_seq: 32_768,
            kv_pool_tokens: 0,
            kv_initial_tokens: 32_768,
            lanes: 1,
            prefill_chunk: 256,
            dense_precision: DensePrecision::Fp8,
            lm_head_precision: DensePrecision::Fp8,
            ple_ram_cache_mb: 64,
            pager: Qwen4TidePagerConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ElasticKvState {
    init_pages: usize,
    max_pages: usize,
    /// Baseline `vram_cap + ring_cap` at `init_pages` so shrink restores exact slot count without drift.
    max_pool_slots: usize,
    vram_headroom_bytes: usize,
}

pub struct Qwen4Engine<B: ComputeBackend> {
    pub backend: Arc<B>,
    pub model_dir: PathBuf,
    pub cfg: Qwen4Config,
    pub weights: Qwen4DenseWeights<B>,
    pub ple: Option<PleNgramStore>,
    pub pager: Qwen4TidePager<B>,
    pub kv_pool: Qwen4KvPool<B>,
    elastic_kv: Option<ElasticKvState>,
    vram_pressure: VramPressureController,
    pub lanes: Vec<Qwen4SeqState<B>>,
    pub sc: Qwen4Scratch<B>,
    pub dflash2: Option<Qwen4DFlash2Drafter<B>>,
    pub mtp: Option<Qwen4MtpDrafter<B>>,
    pub tap_mode: DFlashTapMode,
    pub compute_stream: Stream,
    pub copy_stream: Stream,
    /// Side compute stream for overlapping target GDN/QSA/PLE rollback concurrently with DFlash2
    /// `commit_context` + `draft_tokens` (adapted from Basalt `session_decode.cpp` side stream!).
    rollback_stream: Stream,
    rollback_fork_ev: Event,
    rollback_done_ev: Event,
    dflash_commit_ev: Event,
    rollback_pending: AtomicBool,
    pub prefill_chunk: usize,
    pub spec_stats: Qwen4SpecStats,
    /// Host logits buffer reused across decode/sample calls.
    logits_host: Vec<f32>,
    /// Tracks whether `dflash2` context KV is synced up to `lanes[lane].pos`.
    dflash_ctx_pos: Vec<usize>,
    /// Rolling EMA of accepted DFlash2 drafts per step (used to adapt draft width on 16 GB paged GPUs).
    dflash_al_ema: f64,
    /// Optional explicit DFlash2 draft length override (`SMALLTIDE_SPEC_DRAFT_LEN`, `1..=7`).
    dflash_draft_override: Option<usize>,
    /// Fused FP8 LM-head chunked greedy argmax (no `[rows, vocab]` logits materialization).
    /// Default ON for HIP backends (`SMALLTIDE_LMHEAD_ARGMAX=0` disables, `=1` enables on CUDA).
    lmhead_fused_argmax: bool,
    /// `Some` while a Tsuki dream runs on this (live serving) engine: see `hosted_dream_begin`.
    pub hosted_dream: Option<crate::dream_tap::Qwen4HostedDream>,
}

impl<B: ComputeBackend> Qwen4Engine<B> {
    pub fn load(backend: Arc<B>, ecfg: Qwen4EngineConfig) -> Result<Self> {
        let cfg = Qwen4Config::from_model_dir(&ecfg.model_dir)?;
        let compute_stream = backend.create_stream(QueueKind::Compute)?;
        let copy_stream = backend.create_stream(QueueKind::AsyncCopyH2D)?;
        let rollback_stream = backend.create_stream(QueueKind::Compute)?;
        let rollback_fork_ev = backend.create_event()?;
        let rollback_done_ev = backend.create_event()?;
        let dflash_commit_ev = backend.create_event()?;
        let num_lanes = ecfg.lanes.max(1);

        // Auto-detect routed expert format (`FP8B128` vs `NVFP4`) and pack `.stide` if missing.
        let expert_dtype = detect_qwen4_expert_dtype(&ecfg.model_dir)?;
        let stide_path = ecfg.model_dir.join(qwen4_stide_filename(expert_dtype));
        if !stide_path.exists() {
            let stats = pack_qwen4_model(&ecfg.model_dir, false)?;
            eprintln!(
                "[qwen4] Packed {} {:?} experts ({:.2} GiB) in {:.1}s",
                stats.experts_packed,
                expert_dtype,
                stats.stide_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                stats.elapsed_secs,
            );
        }

        // 1. Load dense weights first (so auto-sizing the TideLM expert pool sees exact remaining VRAM!).
        let weights = Qwen4DenseWeights::load(
            Arc::clone(&backend),
            &cfg,
            &ecfg.model_dir,
            ecfg.dense_precision,
            ecfg.lm_head_precision,
            compute_stream,
        )?;

        // 2. Open NVMe PLE store (0 GiB VRAM, small RAM cache; zero-copy direct safetensors or ple_ngram.bin).
        let ple = if !cfg.ple_layer_indices.is_empty() {
            Some(PleNgramStore::open_auto(&ecfg.model_dir, &cfg, ecfg.ple_ram_cache_mb)?)
        } else {
            None
        };

        // 3. Allocate multi-lane states, shared scratch (incl. verify buffers), DFlash2/MTP, and
        //    shared KV pool BEFORE TideLM expert pool so TideLM's auto-budget sees exact remaining VRAM!
        let has_dflash = ecfg.dflash2_dir.as_ref().is_some_and(|d| d.exists());
        let has_mtp = ecfg.enable_mtp && Qwen4MtpDrafter::<B>::has_mtp_weights(&ecfg.model_dir);
        let mut lanes = Vec::with_capacity(num_lanes);
        let mut lanes_vram = 0usize;
        for _ in 0..num_lanes {
            let st = Qwen4SeqState::allocate(Arc::clone(&backend), &cfg, ecfg.max_seq)?;
            lanes_vram += st.vram_bytes;
            lanes.push(st);
        }
        let sc = Qwen4Scratch::allocate(
            Arc::clone(&backend),
            &cfg,
            ecfg.prefill_chunk.max(16),
            ecfg.max_seq,
            has_dflash || has_mtp,
        )?;

        let dflash2 = match &ecfg.dflash2_dir {
            Some(dir) if dir.exists() => Some(Qwen4DFlash2Drafter::load(
                Arc::clone(&backend),
                dir,
                &weights,
                cfg.vocab_size,
                ecfg.prefill_chunk.max(16),
                num_lanes,
                compute_stream,
            )?),
            _ => None,
        };
        let mtp = if has_mtp {
            Some(Qwen4MtpDrafter::load(
                Arc::clone(&backend),
                &cfg,
                &ecfg.model_dir,
                num_lanes,
                ecfg.max_seq,
                ecfg.prefill_chunk.max(16),
                ecfg.dense_precision,
                ecfg.mtp_k,
                ecfg.mtp_conf,
                compute_stream,
            )?)
        } else {
            None
        };

        // Decide Elastic KV vs static full KV pool:
        // On 48-96 GB cards where full KV pool + 100% resident experts already fit comfortably,
        // allocate static full KV upfront (zero resize overhead ever). Otherwise, start at
        // `kv_initial_tokens` (e.g. 32K = 0.32 GiB) so TideLM claims +2.2 to +9.8 GiB more VRAM
        // experts for everyday turns, growing up to `kv_pool_cap_tokens` on demand and shrinking back when idle!
        let kv_pool_cap_tokens = resolve_kv_pool_tokens(ecfg.kv_pool_tokens, ecfg.max_seq)?;
        let max_pages = kv_pool_cap_tokens.div_ceil(QWEN4_KV_PAGE_POS).max(16);
        let bpp = Qwen4KvPool::<B>::bytes_per_page_for(
            cfg.num_full_layers(),
            cfg.num_key_value_heads,
            cfg.head_dim,
        );
        let full_kv_bytes = max_pages * bpp;
        let slab_bytes = qwen4_slab_layout(&cfg, expert_dtype).aligned_slab_bytes;
        let all_experts_bytes = cfg.num_hidden_layers * cfg.num_experts * slab_bytes;
        let headroom_bytes = ecfg.pager.vram_headroom_mb * 1024 * 1024;
        let free_vram_before_kv = backend.device_info().map_or(0, |i| i.free_vram_bytes);
        let fits_full_static = ecfg.pager.vram_budget_mb == 0
            && free_vram_before_kv >= full_kv_bytes + all_experts_bytes + headroom_bytes;
        let use_elastic = !fits_full_static
            && ecfg.kv_initial_tokens > 0
            && ecfg.kv_initial_tokens < kv_pool_cap_tokens;
        let init_tokens = if use_elastic {
            ecfg.kv_initial_tokens.min(kv_pool_cap_tokens)
        } else {
            kv_pool_cap_tokens
        };
        let kv_pool = Qwen4KvPool::allocate(
            Arc::clone(&backend),
            cfg.num_full_layers(),
            cfg.num_key_value_heads,
            cfg.head_dim,
            init_tokens,
        )?;
        let init_pages = kv_pool.total_pages;

        eprintln!(
            "[qwen4] Runtime VRAM: kv_pool={:.2} GiB ({} tok{}{}), {} lane(s)={:.2} GiB, scratch={:.2} GiB",
            kv_pool.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            kv_pool.total_pages * QWEN4_KV_PAGE_POS,
            if use_elastic {
                format!(" elastic -> {} tok", max_pages * QWEN4_KV_PAGE_POS)
            } else {
                String::new()
            },
            if use_elastic { "" } else { " shared" },
            num_lanes,
            lanes_vram as f64 / (1024.0 * 1024.0 * 1024.0),
            sc.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
        );

        // 4. Initialize 3-Tier TideLM Expert Pager (NVFP4 or FP8B128)!
        let pager = crate::pager::init_qwen4_pager(
            Arc::clone(&backend),
            &cfg,
            &stide_path,
            expert_dtype,
            &ecfg.pager,
            copy_stream,
        )?;

        let elastic_kv = if use_elastic && max_pages > init_pages {
            let max_pool_slots = pager.vram_cap + pager.ring_cap;
            eprintln!(
                "[qwen4-kv-elastic] Active: {} -> {} pages ({:.2} -> {:.2} GiB), baseline expert pool={} slots",
                init_pages,
                max_pages,
                (init_pages * bpp) as f64 / (1024.0 * 1024.0 * 1024.0),
                (max_pages * bpp) as f64 / (1024.0 * 1024.0 * 1024.0),
                max_pool_slots,
            );
            Some(ElasticKvState {
                init_pages,
                max_pages,
                max_pool_slots,
                vram_headroom_bytes: headroom_bytes,
            })
        } else {
            None
        };

        let baseline_pool_slots = pager.vram_cap + pager.ring_cap;
        let total_vram_bytes = backend.device_info().map_or(0, |i| i.total_vram_bytes);
        let vram_pressure = VramPressureController::from_env(
            backend.resident_vram_info().is_some(),
            total_vram_bytes,
            baseline_pool_slots,
            pager.vram_cap,
            cfg.num_hidden_layers,
        );
        if vram_pressure.enabled {
            if let Some((u, c)) = backend.resident_vram_info() {
                eprintln!(
                    "[qwen4-pressure] Active (half-aware): usage={:.2} GiB / budget={:.2} GiB, baseline={} slots, trigger={} MiB, step={} MiB, regrow={}s",
                    u as f64 / (1024.0 * 1024.0 * 1024.0),
                    c as f64 / (1024.0 * 1024.0 * 1024.0),
                    baseline_pool_slots,
                    vram_pressure.shrink_trigger_bytes / (1024 * 1024),
                    vram_pressure.step_bytes / (1024 * 1024),
                    vram_pressure.regrow_delay.as_secs(),
                );
            }
        }

        let backend_is_hip = backend.device_info().map_or(false, |i| i.backend_name == "hip");
        let lmhead_fused_argmax = match std::env::var("SMALLTIDE_LMHEAD_ARGMAX") {
            Ok(v) => {
                let s = v.trim().to_ascii_lowercase();
                !(s.is_empty() || matches!(s.as_str(), "0" | "false" | "off" | "no"))
            }
            Err(_) => backend_is_hip,
        };
        let mut engine = Self {
            backend,
            model_dir: ecfg.model_dir.clone(),
            cfg,
            weights,
            ple,
            pager,
            kv_pool,
            elastic_kv,
            vram_pressure,
            lanes,
            sc,
            dflash2,
            mtp,
            tap_mode: DFlashTapMode::from_env(),
            compute_stream,
            copy_stream,
            rollback_stream,
            rollback_fork_ev,
            rollback_done_ev,
            dflash_commit_ev,
            rollback_pending: AtomicBool::new(false),
            prefill_chunk: ecfg.prefill_chunk.max(16),
            spec_stats: Qwen4SpecStats::default(),
            logits_host: vec![0.0f32; 0],
            dflash_ctx_pos: vec![0usize; num_lanes],
            dflash_al_ema: 3.0,
            dflash_draft_override: std::env::var("SMALLTIDE_SPEC_DRAFT_LEN")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map(|k| k.clamp(1, QWEN4_DFLASH_BLOCK - 1)),
            lmhead_fused_argmax,
            hosted_dream: None,
        };
        engine.logits_host.resize(engine.cfg.vocab_size, 0.0);
        for l in 0..num_lanes {
            engine.reset_lane(l)?;
        }
        Ok(engine)
    }

    pub fn num_lanes(&self) -> usize {
        self.lanes.len()
    }

    /// Hot-reloads a Tsuki BF16 LoRA overlay in-place on GPU (`Some("auto")` / `Some(path)` / `None` for clean base)
    /// without evicting MoE experts, KV pool, or DFlash2 drafter. Resets all lane KV states for weight consistency.
    pub fn reload_overlay(&mut self, overlay_spec: Option<&str>) -> Result<Qwen4OverlayReloadReport> {
        let rep = self
            .weights
            .reload_overlay(&self.cfg, &self.model_dir, self.compute_stream, overlay_spec)?;
        for l in 0..self.lanes.len() {
            self.reset_lane(l)?;
        }
        Ok(rep)
    }

    pub fn max_seq(&self) -> usize {
        self.lanes.first().map_or(0, |l| l.max_seq)
    }

    pub fn reset(&mut self) -> Result<()> {
        self.reset_lane(0)
    }

    /// GPU-side join (0 ns CPU stall!) for any asynchronous target GDN/QSA/PLE rollback running
    /// on `self.rollback_stream` concurrently with DFlash2 context commit & drafting.
    #[inline]
    fn join_pending_rollback(&self) -> Result<()> {
        if self.rollback_pending.swap(false, Ordering::AcqRel) {
            self.backend
                .stream_wait_event(self.compute_stream, self.rollback_done_ev)?;
        }
        Ok(())
    }

    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        self.join_pending_rollback()?;
        self.lanes[lane].reset(&self.cfg, &mut self.kv_pool, self.compute_stream)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.reset_lane(&self.cfg, lane, self.compute_stream)?;
        }
        self.backend.sync_stream(self.compute_stream)?;
        self.dflash_ctx_pos[lane] = 0;
        Ok(())
    }

    pub fn pos(&self) -> usize {
        self.lanes[0].pos
    }

    pub fn lane_pos(&self, lane: usize) -> usize {
        self.lanes[lane].pos
    }

    pub fn is_kv_elastic(&self) -> bool {
        self.elastic_kv.is_some()
    }

    /// Current shared KV pool capacity in tokens.
    pub fn kv_pool_tokens(&self) -> usize {
        self.kv_pool.total_pages * QWEN4_KV_PAGE_POS
    }

    /// Maximum shared KV pool capacity in pages (including elastic KV growth headroom).
    pub fn kv_pool_max_pages(&self) -> usize {
        self.elastic_kv
            .map_or(self.kv_pool.total_pages, |e| e.max_pages)
    }

    /// True if elastic KV is enabled and currently expanded past its compact baseline.
    pub fn kv_is_expanded(&self) -> bool {
        self.elastic_kv
            .is_some_and(|e| self.kv_pool.total_pages > e.init_pages)
    }

    /// Additional pages the elastic KV pool can still grow by before hitting `max_seq`.
    pub fn elastic_kv_growable_pages(&self) -> usize {
        self.elastic_kv
            .map_or(0, |e| e.max_pages.saturating_sub(self.kv_pool.total_pages))
    }

    /// Lanes currently holding any physical KV page `>= init_pages` (preventing shrink back to baseline).
    pub fn kv_lanes_blocking_shrink(&self) -> Vec<usize> {
        let Some(e) = self.elastic_kv else {
            return Vec::new();
        };
        if self.kv_pool.total_pages <= e.init_pages {
            return Vec::new();
        }
        let limit = e.init_pages as u32;
        (0..self.lanes.len())
            .filter(|&l| self.lanes[l].pages.iter().any(|&p| p >= limit))
            .collect()
    }

    /// Shrinks the elastic KV pool back to its baseline `init_pages` if no lane holds pages `>= init_pages`,
    /// returning borrowed VRAM slots to `Qwen4TidePager`.
    pub fn maybe_shrink_kv_pool(&mut self) -> Result<bool> {
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        if self.kv_pool.total_pages <= e.init_pages {
            return Ok(false);
        }
        if !self.kv_lanes_blocking_shrink().is_empty() {
            return Ok(false);
        }
        self.resize_kv_pool(e.init_pages)
    }

    /// Upfront reservation before a long prompt so elastic KV grows in ONE step instead of per-chunk.
    pub fn reserve_kv_for_prompt(&mut self, lane: usize, target_len: usize) -> Result<bool> {
        let clamped = target_len.min(self.lanes[lane].max_seq);
        let need_total = clamped.div_ceil(QWEN4_KV_PAGE_POS);
        let additional = need_total.saturating_sub(self.lanes[lane].pages.len());
        if additional <= self.kv_pool.free_page_count() {
            return Ok(true);
        }
        let deficit = additional - self.kv_pool.free_page_count();
        self.try_grow_elastic_kv(deficit)
    }

    fn ensure_kv_pages_for(&mut self, lane: usize, target_len: usize) -> Result<()> {
        let need_total = target_len.div_ceil(QWEN4_KV_PAGE_POS);
        let additional = need_total.saturating_sub(self.lanes[lane].pages.len());
        if additional > self.kv_pool.free_page_count() {
            let deficit = additional - self.kv_pool.free_page_count();
            let _ = self.try_grow_elastic_kv(deficit)?;
        }
        Ok(())
    }

    fn try_grow_elastic_kv(&mut self, deficit_pages: usize) -> Result<bool> {
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        let old_pages = self.kv_pool.total_pages;
        if old_pages >= e.max_pages || deficit_pages == 0 {
            return Ok(false);
        }
        // Coarse step: 512 pages (32K tok = 325 MiB) below 128K, 1024 pages (64K tok) above 128K.
        let step = if old_pages >= 2048 { 1024 } else { 512 };
        let min_target = old_pages + deficit_pages;
        let stepped = min_target.div_ceil(step) * step;
        let new_pages = stepped.min(e.max_pages);
        self.resize_kv_pool(new_pages)
    }

    /// Resizes the shared QSA FP8 KV pool to `new_pages`, trading VRAM with `Qwen4TidePager`
    /// while preserving all live KV pages with zero peak VRAM spike (releases `expert_pool` first,
    /// stages + frees + reallocates `kv_pool`, then restores `expert_pool` last).
    fn resize_kv_pool(&mut self, new_pages: usize) -> Result<bool> {
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        let old_pages = self.kv_pool.total_pages;
        let new_pages = new_pages.clamp(e.init_pages, e.max_pages);
        if new_pages == old_pages {
            return Ok(true);
        }
        if new_pages < old_pages {
            let limit = new_pages as u32;
            let blocked = self
                .lanes
                .iter()
                .any(|l| l.pages.iter().any(|&p| p >= limit));
            if blocked {
                return Ok(false);
            }
        }

        let total_experts = self.cfg.num_hidden_layers * self.cfg.num_experts;
        let bpp = self.kv_pool.bytes_per_page();
        let slab_bytes = self.pager.slab_bytes;
        let cur_vram_cap = self.pager.vram_cap;
        let cur_ring_cap = self.pager.ring_cap;
        let cur_pool_slots = cur_vram_cap + cur_ring_cap;
        let ring_when_paged = self.pager.cfg_rescue_ring_slots.max(16);
        let min_vram_cap = self.cfg.num_hidden_layers * 8;

        let new_vram_cap = if new_pages > old_pages {
            let delta_bytes = (new_pages - old_pages) * bpp;
            // If currently 100% resident with spare free VRAM (e.g. 32 GB GPU growing 32K -> 256K),
            // spend spare free VRAM first before borrowing tail expert slots!
            let spare_vram = if cur_vram_cap >= total_experts {
                self.backend
                    .device_info()
                    .map_or(0, |i| i.free_vram_bytes.saturating_sub(e.vram_headroom_bytes))
            } else {
                0
            };
            let need_from_experts = delta_bytes.saturating_sub(spare_vram);
            if need_from_experts == 0 {
                cur_vram_cap
            } else {
                let shrink_slots = need_from_experts.div_ceil(slab_bytes);
                let target_pool_slots = cur_pool_slots.saturating_sub(shrink_slots);
                if target_pool_slots >= total_experts {
                    total_experts
                } else {
                    let cap = target_pool_slots.saturating_sub(ring_when_paged);
                    if cap < min_vram_cap {
                        return Ok(false);
                    }
                    cap
                }
            }
        } else if new_pages == e.init_pages {
            // Returning all the way to baseline: restore exact initial slot count (zero rounding drift!).
            if e.max_pool_slots >= total_experts {
                total_experts
            } else {
                e.max_pool_slots.saturating_sub(ring_when_paged).max(min_vram_cap)
            }
        } else {
            let delta_bytes = (old_pages - new_pages) * bpp;
            let grow_slots = delta_bytes / slab_bytes;
            let target_pool_slots = (cur_pool_slots + grow_slots).min(e.max_pool_slots);
            if target_pool_slots >= total_experts {
                total_experts
            } else {
                target_pool_slots.saturating_sub(ring_when_paged).max(min_vram_cap)
            }
        };

        // If shrinking KV while OS VRAM pressure is currently active, avoid expanding experts back
        // into WDDM spillover; `maybe_adapt_vram_pressure` will regrow them once pressure clears.
        let new_vram_cap = if new_pages < old_pages && new_vram_cap > cur_vram_cap {
            if let Some((used, cap)) = self.query_pressure_vram() {
                let headroom = (cap as i64) - (used as i64);
                if headroom < self.vram_pressure.target_margin_bytes {
                    cur_vram_cap
                } else {
                    new_vram_cap
                }
            } else {
                new_vram_cap
            }
        } else {
            new_vram_cap
        };

        let live_pages_bound = self
            .lanes
            .iter()
            .flat_map(|l| l.pages.iter().copied())
            .map(|p| p as usize + 1)
            .max()
            .unwrap_or(0);

        let t0 = std::time::Instant::now();
        // Drain any asynchronous speculative rollback before resizing KV or unmapping expert VMM chunks.
        self.join_pending_rollback()?;
        self.backend.sync_stream(self.rollback_stream)?;
        if self.pager.supports_fast_vmm_resize() {
            if new_vram_cap < cur_vram_cap {
                // Shrink tail VMM expert chunks in-place first so KV growth has zero peak VRAM spike.
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
                self.kv_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
            } else {
                // Shrink KV pool first to free VRAM, then regrow tail VMM expert chunks in-place.
                self.kv_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
            }
        } else {
            // Fallback (non-VMM): release expert pool first, resize KV, then restore expert pool.
            let ranked = self.pager.release_pool_for_resize(self.compute_stream)?;
            self.kv_pool
                .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
            self.pager.restore_pool_after_resize(new_vram_cap, &ranked)?;
        }

        eprintln!(
            "[qwen4-kv-elastic] {} KV pool: {} -> {} pages ({} -> {} tok, {:.0} -> {:.0} MiB), experts {} -> {} ({:.0} ms)",
            if new_pages > old_pages { "grew" } else { "shrank" },
            old_pages,
            new_pages,
            old_pages * QWEN4_KV_PAGE_POS,
            new_pages * QWEN4_KV_PAGE_POS,
            (old_pages * bpp) as f64 / (1024.0 * 1024.0),
            (new_pages * bpp) as f64 / (1024.0 * 1024.0),
            cur_vram_cap,
            self.pager.vram_cap,
            t0.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(true)
    }

    pub fn vram_pressure_enabled(&self) -> bool {
        self.vram_pressure.enabled
    }

    fn query_pressure_vram(&self) -> Option<(u64, u64)> {
        let (used, cap) = self.backend.resident_vram_info()?;
        Some((used, self.vram_pressure.effective_budget(cap)))
    }

    /// Maximum expert pool slots (`vram_cap + ring_cap`) allowed by the startup baseline minus
    /// any slots currently borrowed by Elastic KV expansion.
    fn configured_max_pool_slots(&self) -> usize {
        let kv_extra_bytes = self
            .elastic_kv
            .map(|e| {
                self.kv_pool
                    .total_pages
                    .saturating_sub(e.init_pages)
                    * self.kv_pool.bytes_per_page()
            })
            .unwrap_or(0);
        let kv_borrowed_slots = kv_extra_bytes.div_ceil(self.pager.slab_bytes.max(1));
        self.vram_pressure
            .baseline_pool_slots
            .saturating_sub(kv_borrowed_slots)
    }

    pub fn vram_pressure_stats(&self) -> Qwen4VramPressureStats {
        let cur_pool_slots = self.pager.vram_cap + self.pager.ring_cap;
        let max_allowed = self.configured_max_pool_slots();
        self.vram_pressure.stats(cur_pool_slots, max_allowed)
    }

    /// Half-aware OS VRAM-pressure monitor (delegated to shared `VramPressureController`).
    pub fn maybe_adapt_vram_pressure(&mut self, is_idle: bool) -> Result<bool> {
        let now = std::time::Instant::now();
        if !self.vram_pressure.should_poll(now) {
            return Ok(false);
        }
        let Some((used, cap)) = self.query_pressure_vram() else {
            return Ok(false);
        };
        let slab_bytes = self.pager.slab_bytes.max(1);
        let cur_vram_cap = self.pager.vram_cap;
        let cur_pool_slots = cur_vram_cap + self.pager.ring_cap;
        let snap = VramPoolSnapshot {
            total_experts: self.cfg.num_hidden_layers * self.cfg.num_experts,
            slab_bytes,
            cur_vram_cap,
            cur_ring_cap: self.pager.ring_cap,
            ring_when_paged: self.pager.cfg_rescue_ring_slots.max(16),
            max_allowed_pool_slots: self.configured_max_pool_slots(),
        };
        match self.vram_pressure.evaluate(now, used, cap, is_idle, snap) {
            VramPressureAction::None => Ok(false),
            VramPressureAction::Shrink { new_vram_cap } => {
                let t0 = std::time::Instant::now();
                self.join_pending_rollback()?;
                self.backend.sync_stream(self.rollback_stream)?;
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
                self.vram_pressure.record_shrink();
                eprintln!(
                    "[qwen4-pressure] OS VRAM pressure (usage={:.2} GiB > budget={:.2} GiB): yielded experts {} -> {} ({:.2} -> {:.2} GiB pool, {:.0} ms)",
                    used as f64 / (1024.0 * 1024.0 * 1024.0),
                    cap as f64 / (1024.0 * 1024.0 * 1024.0),
                    cur_vram_cap,
                    self.pager.vram_cap,
                    (cur_pool_slots * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                    ((self.pager.vram_cap + self.pager.ring_cap) * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
                Ok(true)
            }
            VramPressureAction::Regrow { new_vram_cap } => {
                let t0 = std::time::Instant::now();
                self.join_pending_rollback()?;
                self.backend.sync_stream(self.rollback_stream)?;
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
                self.vram_pressure.record_regrow();
                eprintln!(
                    "[qwen4-pressure] OS VRAM pressure cleared (usage={:.2} GiB / budget={:.2} GiB): regrew experts {} -> {} ({:.2} -> {:.2} GiB pool, {:.0} ms)",
                    used as f64 / (1024.0 * 1024.0 * 1024.0),
                    cap as f64 / (1024.0 * 1024.0 * 1024.0),
                    cur_vram_cap,
                    self.pager.vram_cap,
                    (cur_pool_slots * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                    ((self.pager.vram_cap + self.pager.ring_cap) * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
                    t0.elapsed().as_secs_f64() * 1000.0,
                );
                Ok(true)
            }
        }
    }

    /// Runs the RAM/file-offloaded vision tower on the engine's compute stream (0 VRAM at rest;
    /// frees all transient device/pinned buffers before returning).
    pub fn vision_encode(
        &self,
        tower: &Qwen4VisionTower,
        patches: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, Qwen4VisionEncodeStats)> {
        self.backend.sync_stream(self.compute_stream)?;
        tower.encode(&*self.backend, self.compute_stream, patches, rows, cols)
    }

    /// Installs temporary prefill image embeddings and sorted M-RoPE image spans for `lane`.
    pub fn set_lane_images(
        &mut self,
        lane: usize,
        image_rows: Vec<(usize, Vec<f32>)>,
        image_spans: Vec<Qwen4ImageSpan>,
    ) {
        self.lanes[lane].image_rows = image_rows;
        self.lanes[lane].image_spans = image_spans;
    }

    /// Clears temporary prefill image embedding buffers on `lane` once prefill finishes
    /// (retains `rope_delta` for subsequent decode steps!).
    pub fn clear_lane_image_rows(&mut self, lane: usize) {
        self.lanes[lane].image_rows.clear();
        self.lanes[lane].image_spans.clear();
    }

    /// Captures a recurrent+PLE+QSA-tail+DFlash2 prefix checkpoint for `lane` into Host RAM (`~69 MiB`).
    pub fn capture_checkpoint_lane(
        &self,
        lane: usize,
        tokens: Vec<u32>,
        logits: Option<Vec<f32>>,
    ) -> Result<Qwen4PrefixCheckpoint> {
        self.join_pending_rollback()?;
        self.sc.wait_pinned_uploads()?;
        let df_snap = match &self.dflash2 {
            Some(df) => Some(df.capture_kv_lane(lane, self.sc.pinned_in, self.compute_stream)?),
            None => None,
        };
        self.lanes[lane].capture_checkpoint(
            tokens,
            df_snap,
            logits,
            self.sc.pinned_in,
            self.compute_stream,
        )
    }

    /// Restores a prefix checkpoint onto `lane` (rewinds `pos` & frees excess KV pages).
    pub fn restore_checkpoint_lane(
        &mut self,
        lane: usize,
        cp: &Qwen4PrefixCheckpoint,
    ) -> Result<()> {
        self.join_pending_rollback()?;
        self.sc.wait_pinned_uploads()?;
        self.lanes[lane].restore_checkpoint(
            cp,
            &mut self.kv_pool,
            self.sc.pinned_in,
            self.compute_stream,
        )?;
        if let (Some(ref df), Some(ref df_snap)) = (&self.dflash2, &cp.dflash_kv) {
            df.restore_kv_lane(lane, df_snap, self.sc.pinned_in, self.compute_stream)?;
        }
        self.dflash_ctx_pos[lane] = cp.pos;
        if let Some(ref mut mtp) = self.mtp {
            mtp.invalidate_lane(lane);
        }
        Ok(())
    }

    /// Captures `lane`'s active paged FP8 KV cache + QSA compressed indexer keys to Host RAM (`~11 KiB/tok`).
    pub fn capture_kv_snapshot_lane(&self, lane: usize) -> Result<Qwen4KvSnapshot> {
        self.join_pending_rollback()?;
        self.sc.wait_pinned_uploads()?;
        self.lanes[lane].capture_kv_snapshot(
            &self.cfg,
            &self.kv_pool,
            self.sc.pinned_in,
            self.compute_stream,
        )
    }

    /// Restores a host-RAM KV snapshot onto `lane` (allocates fresh pages in the shared KV pool).
    pub fn restore_kv_snapshot_lane(
        &mut self,
        lane: usize,
        snap: &Qwen4KvSnapshot,
    ) -> Result<()> {
        self.join_pending_rollback()?;
        self.sc.wait_pinned_uploads()?;
        let target_len = snap.pages_snap.num_pages * QWEN4_KV_PAGE_POS;
        self.ensure_kv_pages_for(lane, target_len)?;
        self.lanes[lane].restore_kv_snapshot(
            snap,
            &mut self.kv_pool,
            self.sc.pinned_in,
            self.compute_stream,
        )
    }

    /// Runs a single prefill chunk (`<= self.prefill_chunk` tokens) on `lane`.
    /// When `need_logits == true`, reads back the final token's `[vocab_size]` logits into `logits_host`.
    pub fn prefill_chunk_lane(
        &mut self,
        lane: usize,
        chunk_tokens: &[u32],
        need_logits: bool,
    ) -> Result<Option<&[f32]>> {
        if chunk_tokens.is_empty() {
            return Ok(if need_logits { Some(&self.logits_host) } else { None });
        }
        let pos0 = self.lanes[lane].pos;
        self.join_pending_rollback()?;
        self.ensure_kv_pages_for(lane, pos0 + chunk_tokens.len())?;
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };
        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            chunk_tokens,
            if need_logits { 1 } else { 0 },
            tap_layers,
            self.tap_mode,
            false,
            self.compute_stream,
        )?;
        if let Some(ref mut df) = self.dflash2 {
            df.commit_context_lane(
                lane,
                &self.sc.dflash_taps,
                pos0,
                chunk_tokens.len(),
                self.compute_stream,
            )?;
            self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.on_target_chunk(
                &self.cfg,
                &self.weights,
                &self.sc,
                lane,
                chunk_tokens,
                self.lanes[lane].pos,
                self.compute_stream,
            )?;
        }
        if need_logits {
            let nbytes = self.cfg.vocab_size * 4;
            let dst = unsafe {
                std::slice::from_raw_parts_mut(self.logits_host.as_mut_ptr() as *mut u8, nbytes)
            };
            self.backend
                .memcpy_d2h_sync(dst, self.sc.logits, 0, self.compute_stream)?;
            // Seed adaptive usage counts from prompt routing histogram and promote hottest prompt experts.
            self.pager.on_prompt_finished(self.compute_stream)?;
            Ok(Some(&self.logits_host))
        } else {
            Ok(None)
        }
    }

    /// Prefills `tokens` in chunks on lane `0` and returns a slice of the final token's `[vocab_size]` logits.
    pub fn prefill(&mut self, tokens: &[u32]) -> Result<&[f32]> {
        self.prefill_lane(0, tokens)
    }

    /// Prefills `tokens` in chunks on `lane` and returns a slice of the final token's `[vocab_size]` logits.
    pub fn prefill_lane(&mut self, lane: usize, tokens: &[u32]) -> Result<&[f32]> {
        if tokens.is_empty() {
            return Ok(&self.logits_host);
        }
        let _ = self.reserve_kv_for_prompt(lane, self.lanes[lane].pos + tokens.len())?;
        let n = tokens.len();
        let mut off = 0usize;
        while off < n {
            let take = (n - off).min(self.prefill_chunk);
            let is_last = off + take == n;
            let _ = self.prefill_chunk_lane(lane, &tokens[off..off + take], is_last)?;
            off += take;
        }
        Ok(&self.logits_host)
    }

    /// Single-token autoregressive decode step on lane `0`.
    pub fn decode_step(&mut self, token: u32) -> Result<&[f32]> {
        self.decode_step_lane(0, token)
    }

    /// Single-token autoregressive decode step on `lane`. Returns `[vocab_size]` logits for `token`.
    pub fn decode_step_lane(&mut self, lane: usize, token: u32) -> Result<&[f32]> {
        let pos0 = self.lanes[lane].pos;
        self.join_pending_rollback()?;
        self.ensure_kv_pages_for(lane, pos0 + 1)?;
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };
        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &[token],
            1,
            tap_layers,
            self.tap_mode,
            false,
            self.compute_stream,
        )?;
        if let Some(ref mut df) = self.dflash2 {
            df.commit_context_lane(lane, &self.sc.dflash_taps, pos0, 1, self.compute_stream)?;
            self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.on_target_chunk(
                &self.cfg,
                &self.weights,
                &self.sc,
                lane,
                &[token],
                self.lanes[lane].pos,
                self.compute_stream,
            )?;
        }
        let nbytes = self.cfg.vocab_size * 4;
        let dst = unsafe {
            std::slice::from_raw_parts_mut(self.logits_host.as_mut_ptr() as *mut u8, nbytes)
        };
        self.backend
            .memcpy_d2h_sync(dst, self.sc.logits, 0, self.compute_stream)?;
        Ok(&self.logits_host)
    }

    fn lmhead_fp8_bufs(&self) -> Option<(DeviceBuf, DeviceBuf, usize, usize)> {
        match &self.weights.lm_head {
            crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                Some((*w, *scales, *n_rows, *k_cols))
            }
            _ => None,
        }
    }

    fn lmhead_fused_usable(&self, rows: usize) -> bool {
        if !self.lmhead_fused_argmax || rows == 0 || rows > 8 {
            return false;
        }
        self.lmhead_fp8_bufs()
            .map_or(false, |(_, _, vocab, k_cols)| {
                vocab > 0 && k_cols > 0 && k_cols <= 2048 && k_cols % 16 == 0
            })
    }

    /// Fused FP8 LM-head chunked greedy argmax over `sc.x_mixed[0..rows]`.
    /// Reuses the head of `sc.logits` for chunk partials + per-row winning values,
    /// returning the `[rows] f32` winning-value buffer for optional mapped-ring publish.
    fn fused_lmhead_argmax(&self, rows: usize) -> Result<DeviceBuf> {
        let (w, scales, vocab, k_cols) = self.lmhead_fp8_bufs().ok_or_else(|| {
            smalltide_core::SmallTideError::Unsupported("fused lm_head argmax requires FP8 lm_head".into())
        })?;
        let n_chunks = vocab.div_ceil(128);
        let part_bytes = rows * n_chunks * 4;
        let part_val = self.sc.logits.slice(0, part_bytes);
        let part_idx = self.sc.logits.slice(part_bytes, part_bytes);
        let out_val = self.sc.logits.slice(part_bytes * 2, rows * 4);
        self.backend.qwen4_lmhead_argmax(
            self.sc.argmax_ids,
            out_val,
            part_val,
            part_idx,
            self.sc.x_mixed,
            w,
            scales,
            rows,
            vocab,
            k_cols,
            128,
            self.compute_stream,
        )?;
        Ok(out_val)
    }

    /// Fast GPU-side greedy argmax decode step on lane `0`.
    pub fn decode_step_greedy(&mut self, token: u32) -> Result<u32> {
        self.decode_step_greedy_lane(0, token)
    }

    /// Fast GPU-side greedy argmax decode step on `lane` (reads back ONLY 4 bytes!).
    pub fn decode_step_greedy_lane(&mut self, lane: usize, token: u32) -> Result<u32> {
        let pos0 = self.lanes[lane].pos;
        self.join_pending_rollback()?;
        self.ensure_kv_pages_for(lane, pos0 + 1)?;
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };
        let fused_lm = self.lmhead_fused_usable(1);
        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &[token],
            if fused_lm { 0 } else { 1 },
            tap_layers,
            self.tap_mode,
            false,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, token);
        self.backend.seg_mark("engine_lmhead", self.compute_stream);
        // Run fused LM-head BEFORE `mtp.on_target_chunk`, because `mtp` reuses `sc.x_mixed`!
        let mut ring_token_seq: Option<u64> = None;
        if fused_lm {
            let out_val = self.fused_lmhead_argmax(1)?;
            if let Some((seq, final_dev)) = self.pager.ring_final_slot() {
                if self
                    .backend
                    .qwen4_publish_tokens_mapped(
                        self.sc.argmax_ids,
                        out_val,
                        final_dev,
                        1,
                        seq,
                        self.compute_stream,
                    )
                    .is_ok()
                {
                    if self.backend.record_event(self.pager.route_ready_event, self.compute_stream).is_ok() {
                        ring_token_seq = Some(seq);
                    }
                }
            }
        }
        if let Some(ref mut df) = self.dflash2 {
            df.commit_context_lane(lane, &self.sc.dflash_taps, pos0, 1, self.compute_stream)?;
            self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
        }
        if let Some(ref mut mtp) = self.mtp {
            mtp.on_target_chunk(
                &self.cfg,
                &self.weights,
                &self.sc,
                lane,
                &[token],
                self.lanes[lane].pos,
                self.compute_stream,
            )?;
        }
        if !fused_lm {
            self.backend.argmax_rows_fast(
                self.sc.argmax_ids,
                self.sc.argmax_scratch,
                self.sc.logits,
                1,
                self.cfg.vocab_size,
                self.compute_stream,
            )?;
        }
        self.backend.seg_mark("engine_tail", self.compute_stream);
        if let Some(seq) = ring_token_seq {
            if let Some((ids, _)) = self.pager.ring_poll_tokens(1, seq) {
                if let Some(&id) = ids.first() {
                    return Ok(id);
                }
            }
        }
        let mut out_id = [0u8; 4];
        self.backend
            .memcpy_d2h_sync(&mut out_id, self.sc.argmax_ids, 0, self.compute_stream)?;
        Ok(u32::from_le_bytes(out_id))
    }

    /// DFlash2 block-diffusion speculative step (greedy lossless verification) on lane `0`.
    /// Calibrated cumulative draft-length rule for DFlash2 (adapted from Basalt `draft_cum.hpp`):
    /// keeps draft `j` while `prod_{i <= j} acc(conf[i]) >= th` (always keeping at least 1 draft).
    /// 100% lossless: only trims low-probability tail drafts before target verification!
    #[inline]
    fn draft_cum_keep_len(&self, confs: &[f32]) -> usize {
        if self.dflash_draft_override.is_some() || confs.is_empty() {
            return confs.len().max(1);
        }
        static TH_OVERRIDE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let th = TH_OVERRIDE
            .get_or_init(|| {
                std::env::var("SMALLTIDE_DRAFT_CUM_TH")
                    .ok()
                    .and_then(|s| s.trim().parse::<f32>().ok())
            })
            .unwrap_or_else(|| {
                if self.pager.all_resident {
                    0.30
                } else {
                    let frac = self.pager.stats.vram_resident as f32
                        / self.pager.stats.total_experts.max(1) as f32;
                    if frac >= 0.60 {
                        0.35
                    } else {
                        0.42
                    }
                }
            });
        if th <= 0.0 {
            return confs.len();
        }
        let mut prod = 1.0f32;
        let mut keep = 1usize;
        for (j, &p) in confs.iter().enumerate() {
            let acc = if p < 0.30 {
                0.12
            } else if p < 0.50 {
                0.32
            } else if p < 0.70 {
                0.50
            } else if p < 0.80 {
                0.64
            } else if p < 0.90 {
                0.75
            } else if p < 0.95 {
                0.85
            } else if p < 0.99 {
                0.93
            } else {
                0.99
            };
            prod *= acc;
            if prod >= th {
                keep = j + 1;
            } else {
                break;
            }
        }
        keep.clamp(1, confs.len())
    }

    #[inline]
    fn effective_dflash_draft_len(&self) -> usize {
        if let Some(k) = self.dflash_draft_override {
            return k;
        }
        // Always draft all 7 positions (5-layer DFlash2 runs all 8 rows regardless!) and let
        // per-step `draft_cum_keep_len` prune low-confidence tails dynamically!
        QWEN4_DFLASH_BLOCK - 1
    }

    pub fn speculative_step_greedy(&mut self, anchor: u32) -> Result<Vec<u32>> {
        self.speculative_step_greedy_lane(0, anchor)
    }

    /// Speculative greedy step on `lane` (uses native MTP if active & synced, else DFlash2).
    pub fn speculative_step_greedy_lane(&mut self, lane: usize, anchor: u32) -> Result<Vec<u32>> {
        let pos0 = self.lanes[lane].pos;
        if let Some(n_draft) = self
            .mtp
            .as_ref()
            .filter(|m| m.is_lane_synced(lane, pos0) && pos0 + m.draft_k + 1 < self.lanes[lane].max_seq)
            .map(|m| m.draft_k)
        {
            if self.sc.verify.is_some() {
                return self.speculative_step_mtp_greedy_lane(lane, anchor, n_draft);
            }
        }
        if self.dflash2.is_none()
            || self.sc.verify.is_none()
            || self.lanes[lane].pos + QWEN4_DFLASH_BLOCK >= self.lanes[lane].max_seq
        {
            let next = self.decode_step_greedy_lane(lane, anchor)?;
            return Ok(vec![next]);
        }

        let pos0 = self.lanes[lane].pos;
        let max_draft = self.effective_dflash_draft_len();
        let t_draft = std::time::Instant::now();
        let (mut drafts, confs) = self.dflash2.as_mut().unwrap().draft_tokens_lane(
            lane,
            &self.weights,
            anchor,
            pos0,
            max_draft,
            self.compute_stream,
        )?;
        let n_draft = self.draft_cum_keep_len(&confs);
        drafts.truncate(n_draft);
        let m = n_draft + 1;
        self.ensure_kv_pages_for(lane, pos0 + m)?;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let t_ver = std::time::Instant::now();
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        let fused_lm = self.lmhead_fused_usable(m);
        self.join_pending_rollback()?;
        self.pager.defer_doorbell_finish = true;
        let fwd_res = qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &block,
            if fused_lm { 0 } else { m },
            Some(&QWEN4_DFLASH_TAP_LAYERS),
            self.tap_mode,
            true,
            self.compute_stream,
        );
        self.pager.defer_doorbell_finish = false;
        fwd_res?;
        self.pager.commit_watched_route(lane, pos0, anchor);

        let mut mapped_ids: Option<Vec<u32>> = None;
        if fused_lm {
            let out_val = self.fused_lmhead_argmax(m)?;
            if let Some((seq, final_dev)) = self.pager.ring_final_slot() {
                if self
                    .backend
                    .qwen4_publish_tokens_mapped(
                        self.sc.argmax_ids,
                        out_val,
                        final_dev,
                        m,
                        seq,
                        self.compute_stream,
                    )
                    .is_ok()
                {
                    self.pager.flush_pending_doorbell(self.compute_stream)?;
                    if self.backend.record_event(self.pager.route_ready_event, self.compute_stream).is_ok() {
                        mapped_ids = self.pager.ring_poll_tokens(m, seq).map(|(ids, _)| ids);
                    }
                } else {
                    self.pager.flush_pending_doorbell(self.compute_stream)?;
                }
            } else {
                self.pager.flush_pending_doorbell(self.compute_stream)?;
            }
        } else {
            self.backend.argmax_rows_fast(
                self.sc.argmax_ids,
                self.sc.argmax_scratch,
                self.sc.logits,
                m,
                self.cfg.vocab_size,
                self.compute_stream,
            )?;
            self.pager.flush_pending_doorbell(self.compute_stream)?;
        }
        let mut target_preds = [0u32; QWEN4_DFLASH_BLOCK];
        if let Some(ids) = mapped_ids {
            for i in 0..m {
                target_preds[i] = ids[i];
            }
        } else {
            let mut raw_ids = [0u8; QWEN4_DFLASH_BLOCK * 4];
            self.backend
                .memcpy_d2h_sync(&mut raw_ids[..m * 4], self.sc.argmax_ids, 0, self.compute_stream)?;
            for i in 0..m {
                target_preds[i] = u32::from_le_bytes(raw_ids[i * 4..i * 4 + 4].try_into().unwrap());
            }
        }
        self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

        let mut accepted_drafts = 0usize;
        let mut emitted = Vec::with_capacity(m);
        for i in 0..n_draft {
            let pred = target_preds[i];
            emitted.push(pred);
            if pred == drafts[i] {
                accepted_drafts += 1;
            } else {
                break;
            }
        }
        if accepted_drafts == n_draft {
            emitted.push(target_preds[n_draft]);
        }

        let keep = 1 + accepted_drafts;
        self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = std::time::Instant::now();
        self.finalize_speculative_rollback_lane(lane, pos0, &block, keep)?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    /// Lossless DFlash2 speculative step on lane `0` supporting any `(temperature, top_p, top_k)`.
    pub fn speculative_step_sampled(
        &mut self,
        anchor: u32,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        self.speculative_step_sampled_lane(0, anchor, temperature, top_p, top_k, rng_state)
    }

    /// Lossless speculative step on `lane` supporting any `(temperature, top_p, top_k)` (native MTP or DFlash2).
    pub fn speculative_step_sampled_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        temperature: f32,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        self.speculative_step_phase_lane(
            lane,
            anchor,
            PhaseTempConfig::constant(temperature),
            top_p,
            top_k,
            rng_state,
        )
    }

    /// Lossless phase-aware speculative step on `lane` (native MTP or DFlash2).
    ///
    /// Switches temperature immediately on the next verification row when `</think>` (or optional
    /// `<tool_call>` early-close) is emitted inside the draft window, supporting `warm -> cool`,
    /// `warm -> greedy`, and `greedy -> warm` transitions with exact target distribution parity.
    pub fn speculative_step_phase_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        mut phase: PhaseTempConfig,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let draft_temp = phase.effective_temp();
        if phase.max_temp() <= 1e-4 || (!phase.has_phase_split() && draft_temp <= 1e-4) {
            return self.speculative_step_greedy_lane(lane, anchor);
        }
        let pos0 = self.lanes[lane].pos;
        if let Some(n_draft) = self
            .mtp
            .as_ref()
            .filter(|m| m.is_lane_synced(lane, pos0) && pos0 + m.draft_k + 1 < self.lanes[lane].max_seq)
            .map(|m| m.draft_k)
        {
            if self.sc.verify.is_some() {
                return self.speculative_step_mtp_phase_lane(
                    lane,
                    anchor,
                    n_draft,
                    phase,
                    top_p,
                    top_k,
                    rng_state,
                );
            }
        }
        if self.dflash2.is_none()
            || self.sc.verify.is_none()
            || self.lanes[lane].pos + QWEN4_DFLASH_BLOCK >= self.lanes[lane].max_seq
        {
            if draft_temp <= 1e-4 {
                let next = self.decode_step_greedy_lane(lane, anchor)?;
                return Ok(vec![next]);
            }
            let lg = self.decode_step_lane(lane, anchor)?;
            let next = sample_from_logits(lg, draft_temp, top_p, top_k, rng_state);
            return Ok(vec![next]);
        }

        let pos0 = self.lanes[lane].pos;
        let max_draft = self.effective_dflash_draft_len();
        let t_draft = std::time::Instant::now();
        let (mut drafts, mut q_dists, confs) = if draft_temp <= 1e-4 {
            let (d, c) = self.dflash2.as_mut().unwrap().draft_tokens_lane(
                lane,
                &self.weights,
                anchor,
                pos0,
                max_draft,
                self.compute_stream,
            )?;
            let q = d.iter().map(|&tok| vec![(tok, 1.0f32)]).collect();
            (d, q, c)
        } else {
            self.dflash2.as_mut().unwrap().draft_tokens_sampled_lane(
                lane,
                &self.weights,
                anchor,
                pos0,
                max_draft,
                draft_temp,
                top_p,
                top_k,
                rng_state,
                self.compute_stream,
            )?
        };
        let n_draft = self.draft_cum_keep_len(&confs);
        drafts.truncate(n_draft);
        q_dists.truncate(n_draft);
        let m = n_draft + 1;
        self.ensure_kv_pages_for(lane, pos0 + m)?;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let t_ver = std::time::Instant::now();
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        self.join_pending_rollback()?;
        self.pager.defer_doorbell_finish = true;
        let fwd_res = qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &block,
            m,
            Some(&QWEN4_DFLASH_TAP_LAYERS),
            self.tap_mode,
            true,
            self.compute_stream,
        );
        self.pager.defer_doorbell_finish = false;
        fwd_res?;
        self.pager.commit_watched_route(lane, pos0, anchor);

        // GPU `logits_filter_rows`: captured inside the SAME 40-layer AutoGraph as `lm_head`!
        // Extracts logits within `20 * filter_temp` of row_max (~16.5 KiB D2H instead of 8 MiB D2H).
        const FILTER_CAP: usize = 256;
        let vocab = self.cfg.vocab_size;
        let fbuf = self.sc.logits_filter_buf;
        let row_max = fbuf.slice(0, m * 4);
        let scratch = fbuf.slice(m * 4, m * 32 * 4);
        let d2h_base = (m + m * 32) * 4;
        let counts = fbuf.slice(d2h_base, m * 4);
        let out_idx = fbuf.slice(d2h_base + m * 4, m * FILTER_CAP * 4);
        let out_val = fbuf.slice(d2h_base + m * 4 + m * FILTER_CAP * 4, m * FILTER_CAP * 4);
        let filter_temp = if phase.has_phase_split() {
            phase.max_temp()
        } else {
            draft_temp
        };
        let margin = 20.0 * filter_temp;
        self.backend.logits_filter_rows(
            out_idx,
            out_val,
            counts,
            row_max,
            scratch,
            self.sc.logits,
            m,
            vocab,
            margin,
            FILTER_CAP,
            self.compute_stream,
        )?;
        // Launch the unified 40-layer + lm_head + logits_filter_rows AutoGraph, wait for Layer 39
        // CPU misses, and overlap heat harvesting + async swaps with GPU `lm_head + logits_filter`!
        self.pager.flush_pending_doorbell(self.compute_stream)?;
        let d2h_bytes = (m + 2 * m * FILTER_CAP) * 4;
        let mut raw_filter = [0u8; (QWEN4_DFLASH_BLOCK + 2 * QWEN4_DFLASH_BLOCK * FILTER_CAP) * 4];
        self.backend.memcpy_d2h_sync(
            &mut raw_filter[..d2h_bytes],
            fbuf.slice(d2h_base, d2h_bytes),
            0,
            self.compute_stream,
        )?;
        self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

        let word = |w: usize| u32::from_le_bytes(raw_filter[w * 4..(w + 1) * 4].try_into().unwrap());
        let idx_base = m;
        let val_base = m + m * FILTER_CAP;

        let row_probs_at = |r: usize, row_temp: f32| -> Result<Vec<(u32, f32)>> {
            let cnt = word(r) as usize;
            if cnt > 0 && cnt <= FILTER_CAP {
                if row_temp <= 1e-4 {
                    let mut best_id = word(idx_base + r * FILTER_CAP);
                    let mut best_v = f32::from_bits(word(val_base + r * FILTER_CAP));
                    for j in 1..cnt {
                        let id = word(idx_base + r * FILTER_CAP + j);
                        let v = f32::from_bits(word(val_base + r * FILTER_CAP + j));
                        if v > best_v {
                            best_v = v;
                            best_id = id;
                        }
                    }
                    return Ok(vec![(best_id, 1.0)]);
                }
                let inv_t = 1.0 / row_temp;
                let mut cands = Vec::with_capacity(cnt);
                for j in 0..cnt {
                    let id = word(idx_base + r * FILTER_CAP + j);
                    let v = f32::from_bits(word(val_base + r * FILTER_CAP + j));
                    cands.push((id, v * inv_t));
                }
                Ok(finalize_scaled_probs(cands, top_p, top_k))
            } else {
                // Rare overflow (>256 tokens within 20*T): read just this single row.
                let mut row = vec![0.0f32; vocab];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(row.as_mut_ptr() as *mut u8, vocab * 4)
                };
                self.backend.memcpy_d2h_sync(
                    bytes,
                    self.sc.logits.slice(r * vocab * 4, vocab * 4),
                    0,
                    self.compute_stream,
                )?;
                if row_temp <= 1e-4 {
                    Ok(vec![(argmax_logits(&row), 1.0)])
                } else {
                    Ok(truncated_target_probs(&row, row_temp, top_p, top_k))
                }
            }
        };

        let (emitted, accepted_drafts) = verify_speculative_window_with_phase(
            &drafts,
            &q_dists,
            &mut phase,
            row_probs_at,
            rng_state,
        )?;

        let keep = 1 + accepted_drafts;
        self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = std::time::Instant::now();
        self.finalize_speculative_rollback_lane(lane, pos0, &block, keep)?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    /// Enables or disables live route capture for `GET /v1/expert-map` (0 overhead when `false`).
    pub fn set_watch_routes(&mut self, watch: bool) {
        self.pager.watch_routes = watch;
    }

    /// Returns a host-only `ExpertMap` snapshot for `GET /v1/expert-map`.
    pub fn expert_map(&self, busy: bool, since: u64, events_since: u64) -> ExpertMap {
        let mut extra = Vec::new();
        if self.spec_stats.steps > 0 {
            extra.push(("spec_tok_per_step", (self.spec_stats.avg_accept_len() * 100.0).round() / 100.0));
        }
        self.pager.snapshot_expert_map(busy, since, events_since, extra)
    }

    /// True hardware-batched multi-lane decode step (`1 <= reqs.len() <= 8`).
    ///
    /// Runs ONE shared GPU forward pass for all active lanes (reading dense + MoE + `lm_head`
    /// weights ONCE across all lanes!), commits each lane's DFlash2 tap slice so DFlash2 stays
    /// synced if concurrency drops back to 1, and samples each lane's next token using GPU
    /// `argmax_rows_fast` / `logits_filter_rows` (`~16 KiB` D2H) or penalized host sampling when
    /// `repetition_penalty != 1.0`.
    pub fn decode_step_batch(&mut self, reqs: &mut [BatchDecodeReq<'_>]) -> Result<Vec<u32>> {
        let n = reqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        assert!(n <= 8, "decode_step_batch supports up to 8 lanes per batch");

        let mut batch = [(0usize, 0u32); 8];
        let mut pos0 = [0usize; 8];
        let mut total_additional_pages = 0usize;
        for (i, r) in reqs.iter().enumerate() {
            batch[i] = (r.lane, r.token);
            pos0[i] = self.lanes[r.lane].pos;
            let need = (pos0[i] + 1).div_ceil(QWEN4_KV_PAGE_POS);
            total_additional_pages += need.saturating_sub(self.lanes[r.lane].pages.len());
        }
        if total_additional_pages > self.kv_pool.free_page_count() {
            let deficit = total_additional_pages - self.kv_pool.free_page_count();
            let _ = self.try_grow_elastic_kv(deficit)?;
        }
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };

        self.join_pending_rollback()?;
        qwen4_forward_decode_batch(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes,
            &self.sc,
            &batch[..n],
            tap_layers,
            self.tap_mode,
            self.compute_stream,
        )?;

        // Keep DFlash2 context KV 100% in sync for every lane so dropping back to c=1 resumes
        // speculative decoding immediately with zero stall!
        if let Some(ref mut df) = self.dflash2 {
            let row_bytes = self.cfg.hidden_size * 4;
            for (i, r) in reqs.iter().enumerate() {
                let lane_taps = [
                    self.sc.dflash_taps[0].slice(i * row_bytes, row_bytes),
                    self.sc.dflash_taps[1].slice(i * row_bytes, row_bytes),
                    self.sc.dflash_taps[2].slice(i * row_bytes, row_bytes),
                    self.sc.dflash_taps[3].slice(i * row_bytes, row_bytes),
                    self.sc.dflash_taps[4].slice(i * row_bytes, row_bytes),
                ];
                df.commit_context_lane(r.lane, &lane_taps, pos0[i], 1, self.compute_stream)?;
                self.dflash_ctx_pos[r.lane] = self.lanes[r.lane].pos;
            }
        }

        if let Some(ref mut mtp) = self.mtp {
            for r in reqs.iter() {
                mtp.invalidate_lane(r.lane);
            }
        }
        let vocab = self.cfg.vocab_size;
        let all_greedy_unpen = reqs
            .iter()
            .all(|r| r.temperature <= 1e-4 && (r.repetition_penalty - 1.0).abs() <= 1e-4);
        if all_greedy_unpen {
            self.backend.argmax_rows_fast(
                self.sc.argmax_ids,
                self.sc.argmax_scratch,
                self.sc.logits,
                n,
                vocab,
                self.compute_stream,
            )?;
            let mut raw = [0u8; 8 * 4];
            self.backend.memcpy_d2h_sync(
                &mut raw[..n * 4],
                self.sc.argmax_ids.slice(0, n * 4),
                0,
                self.compute_stream,
            )?;
            return Ok((0..n)
                .map(|i| u32::from_le_bytes(raw[i * 4..i * 4 + 4].try_into().unwrap()))
                .collect());
        }

        // Fast GPU `logits_filter_rows` for all unpenalized rows (single ~16 KiB D2H!).
        const FILTER_CAP: usize = 256;
        let mut max_temp = 0.0f32;
        let mut any_fast_sampled = false;
        for r in reqs.iter() {
            if (r.repetition_penalty - 1.0).abs() <= 1e-4 {
                any_fast_sampled = true;
                if r.temperature > max_temp {
                    max_temp = r.temperature;
                }
            }
        }
        let mut raw_filter = vec![0u8; (n + 2 * n * FILTER_CAP) * 4];
        if any_fast_sampled {
            let fbuf = self.sc.logits_filter_buf;
            let row_max = fbuf.slice(0, n * 4);
            let scratch = fbuf.slice(n * 4, n * 32 * 4);
            let d2h_base = (n + n * 32) * 4;
            let counts = fbuf.slice(d2h_base, n * 4);
            let out_idx = fbuf.slice(d2h_base + n * 4, n * FILTER_CAP * 4);
            let out_val = fbuf.slice(d2h_base + n * 4 + n * FILTER_CAP * 4, n * FILTER_CAP * 4);
            let margin = (20.0 * max_temp.max(0.05)).max(1.0);
            self.backend.logits_filter_rows(
                out_idx,
                out_val,
                counts,
                row_max,
                scratch,
                self.sc.logits,
                n,
                vocab,
                margin,
                FILTER_CAP,
                self.compute_stream,
            )?;
            let d2h_bytes = raw_filter.len();
            self.backend.memcpy_d2h_sync(
                &mut raw_filter,
                fbuf.slice(d2h_base, d2h_bytes),
                0,
                self.compute_stream,
            )?;
        }

        let word = |w: usize| u32::from_le_bytes(raw_filter[w * 4..(w + 1) * 4].try_into().unwrap());
        let idx_base = n;
        let val_base = n + n * FILTER_CAP;
        let mut out = Vec::with_capacity(n);

        for (i, r) in reqs.iter_mut().enumerate() {
            let has_rep = (r.repetition_penalty - 1.0).abs() > 1e-4 && !r.recent_tokens.is_empty();
            if !has_rep {
                let cnt = word(i) as usize;
                if cnt > 0 && cnt <= FILTER_CAP {
                    if r.temperature <= 1e-4 {
                        // Max entry from filtered candidates (all within margin of max).
                        let mut best_id = word(idx_base + i * FILTER_CAP);
                        let mut best_v = f32::from_bits(word(val_base + i * FILTER_CAP));
                        for j in 1..cnt {
                            let v = f32::from_bits(word(val_base + i * FILTER_CAP + j));
                            if v > best_v {
                                best_v = v;
                                best_id = word(idx_base + i * FILTER_CAP + j);
                            }
                        }
                        out.push(best_id);
                        continue;
                    }
                    let inv_t = 1.0 / r.temperature;
                    let mut cands = Vec::with_capacity(cnt);
                    for j in 0..cnt {
                        let id = word(idx_base + i * FILTER_CAP + j);
                        let v = f32::from_bits(word(val_base + i * FILTER_CAP + j));
                        cands.push((id, v * inv_t));
                    }
                    let probs = finalize_scaled_probs(cands, r.top_p, r.top_k);
                    out.push(sample_from_probs(&probs, &mut r.rng_state));
                    continue;
                }
            }
            // Fallback for repetition_penalty != 1.0 or rare >256 filter overflow: copy just this row.
            let bytes = unsafe {
                std::slice::from_raw_parts_mut(self.logits_host.as_mut_ptr() as *mut u8, vocab * 4)
            };
            self.backend.memcpy_d2h_sync(
                bytes,
                self.sc.logits.slice(i * vocab * 4, vocab * 4),
                0,
                self.compute_stream,
            )?;
            let tok = sample_from_logits_penalized(
                &self.logits_host,
                r.temperature,
                r.top_p,
                r.top_k,
                r.repetition_penalty,
                r.recent_tokens,
                &mut r.rng_state,
            );
            out.push(tok);
        }
        Ok(out)
    }

    fn speculative_step_mtp_greedy_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        max_draft: usize,
    ) -> Result<Vec<u32>> {
        let pos0 = self.lanes[lane].pos;
        let hc_h = self.cfg.hc_hidden_size();
        self.join_pending_rollback()?;
        self.ensure_kv_pages_for(lane, pos0 + max_draft + 1)?;

        let t_draft = std::time::Instant::now();
        let drafts = self.mtp.as_mut().unwrap().draft_greedy_lane(
            &self.cfg,
            &self.weights,
            &self.sc,
            lane,
            anchor,
            max_draft,
            self.compute_stream,
        )?;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let n_draft = drafts.len();
        let m = n_draft + 1;
        let t_ver = std::time::Instant::now();
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &block,
            m,
            None,
            self.tap_mode,
            true,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, anchor);
        // Save post-layer-39 widened hidden states `sc.hyper[0..m]` -> `mtp.verify_widened`
        let vw = self.mtp.as_ref().unwrap().verify_widened;
        self.backend
            .vec_copy(vw, self.sc.hyper, m * hc_h, self.compute_stream)?;

        self.backend.argmax_rows_fast(
            self.sc.argmax_ids,
            self.sc.argmax_scratch,
            self.sc.logits,
            m,
            self.cfg.vocab_size,
            self.compute_stream,
        )?;
        let mut raw_ids = [0u8; 8 * 4];
        self.backend.memcpy_d2h_sync(
            &mut raw_ids[..m * 4],
            self.sc.argmax_ids.slice(0, m * 4),
            0,
            self.compute_stream,
        )?;
        self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

        let mut target_preds = [0u32; 8];
        for i in 0..m {
            target_preds[i] = u32::from_le_bytes(raw_ids[i * 4..i * 4 + 4].try_into().unwrap());
        }
        let mut accepted_drafts = 0usize;
        let mut emitted = Vec::with_capacity(m);
        for i in 0..n_draft {
            let pred = target_preds[i];
            emitted.push(pred);
            if pred == drafts[i] {
                accepted_drafts += 1;
            } else {
                break;
            }
        }
        if accepted_drafts == n_draft {
            emitted.push(target_preds[n_draft]);
        }
        let keep = 1 + accepted_drafts;
        self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = std::time::Instant::now();
        self.finalize_speculative_rollback_lane(lane, pos0, &block, keep)?;
        self.mtp.as_mut().unwrap().finalize_after_verify(
            &self.cfg,
            &self.weights,
            &self.sc,
            lane,
            pos0,
            &block,
            accepted_drafts,
            self.compute_stream,
        )?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    #[allow(clippy::too_many_arguments)]
    fn speculative_step_mtp_phase_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        max_draft: usize,
        mut phase: PhaseTempConfig,
        top_p: f32,
        top_k: usize,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let pos0 = self.lanes[lane].pos;
        let hc_h = self.cfg.hc_hidden_size();
        let vocab = self.cfg.vocab_size;
        let draft_temp = phase.effective_temp();
        self.join_pending_rollback()?;
        self.ensure_kv_pages_for(lane, pos0 + max_draft + 1)?;

        let t_draft = std::time::Instant::now();
        let (drafts, q_dists) = if draft_temp <= 1e-4 {
            let d = self.mtp.as_mut().unwrap().draft_greedy_lane(
                &self.cfg,
                &self.weights,
                &self.sc,
                lane,
                anchor,
                max_draft,
                self.compute_stream,
            )?;
            let q = d.iter().map(|&tok| vec![(tok, 1.0f32)]).collect();
            (d, q)
        } else {
            self.mtp.as_mut().unwrap().draft_sampled_lane(
                &self.cfg,
                &self.weights,
                &self.sc,
                lane,
                anchor,
                max_draft,
                draft_temp,
                top_p,
                top_k,
                rng_state,
                self.compute_stream,
            )?
        };
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let n_draft = drafts.len();
        let m = n_draft + 1;
        let t_ver = std::time::Instant::now();
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        qwen4_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &self.sc,
            &block,
            m,
            None,
            self.tap_mode,
            true,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, anchor);
        let vw = self.mtp.as_ref().unwrap().verify_widened;
        self.backend
            .vec_copy(vw, self.sc.hyper, m * hc_h, self.compute_stream)?;

        const FILTER_CAP: usize = 256;
        let fbuf = self.sc.logits_filter_buf;
        let row_max = fbuf.slice(0, m * 4);
        let scratch = fbuf.slice(m * 4, m * 32 * 4);
        let d2h_base = (m + m * 32) * 4;
        let counts = fbuf.slice(d2h_base, m * 4);
        let out_idx = fbuf.slice(d2h_base + m * 4, m * FILTER_CAP * 4);
        let out_val = fbuf.slice(d2h_base + m * 4 + m * FILTER_CAP * 4, m * FILTER_CAP * 4);
        let filter_temp = if phase.has_phase_split() {
            phase.max_temp()
        } else {
            draft_temp
        };
        let margin = 20.0 * filter_temp;
        self.backend.logits_filter_rows(
            out_idx,
            out_val,
            counts,
            row_max,
            scratch,
            self.sc.logits,
            m,
            vocab,
            margin,
            FILTER_CAP,
            self.compute_stream,
        )?;
        let d2h_bytes = (m + 2 * m * FILTER_CAP) * 4;
        let mut raw_filter = vec![0u8; d2h_bytes];
        self.backend.memcpy_d2h_sync(
            &mut raw_filter,
            fbuf.slice(d2h_base, d2h_bytes),
            0,
            self.compute_stream,
        )?;
        self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

        let word = |w: usize| u32::from_le_bytes(raw_filter[w * 4..(w + 1) * 4].try_into().unwrap());
        let idx_base = m;
        let val_base = m + m * FILTER_CAP;

        let row_probs_at = |r: usize, row_temp: f32| -> Result<Vec<(u32, f32)>> {
            let cnt = word(r) as usize;
            if cnt > 0 && cnt <= FILTER_CAP {
                if row_temp <= 1e-4 {
                    let mut best_id = word(idx_base + r * FILTER_CAP);
                    let mut best_v = f32::from_bits(word(val_base + r * FILTER_CAP));
                    for j in 1..cnt {
                        let id = word(idx_base + r * FILTER_CAP + j);
                        let v = f32::from_bits(word(val_base + r * FILTER_CAP + j));
                        if v > best_v {
                            best_v = v;
                            best_id = id;
                        }
                    }
                    return Ok(vec![(best_id, 1.0)]);
                }
                let inv_t = 1.0 / row_temp;
                let mut cands = Vec::with_capacity(cnt);
                for j in 0..cnt {
                    let id = word(idx_base + r * FILTER_CAP + j);
                    let v = f32::from_bits(word(val_base + r * FILTER_CAP + j));
                    cands.push((id, v * inv_t));
                }
                Ok(finalize_scaled_probs(cands, top_p, top_k))
            } else {
                let mut row = vec![0.0f32; vocab];
                let bytes = unsafe {
                    std::slice::from_raw_parts_mut(row.as_mut_ptr() as *mut u8, vocab * 4)
                };
                self.backend.memcpy_d2h_sync(
                    bytes,
                    self.sc.logits.slice(r * vocab * 4, vocab * 4),
                    0,
                    self.compute_stream,
                )?;
                if row_temp <= 1e-4 {
                    Ok(vec![(argmax_logits(&row), 1.0)])
                } else {
                    Ok(truncated_target_probs(&row, row_temp, top_p, top_k))
                }
            }
        };

        let (emitted, accepted_drafts) = verify_speculative_window_with_phase(
            &drafts,
            &q_dists,
            &mut phase,
            row_probs_at,
            rng_state,
        )?;

        let keep = 1 + accepted_drafts;
        self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = std::time::Instant::now();
        self.finalize_speculative_rollback_lane(lane, pos0, &block, keep)?;
        self.mtp.as_mut().unwrap().finalize_after_verify(
            &self.cfg,
            &self.weights,
            &self.sc,
            lane,
            pos0,
            &block,
            accepted_drafts,
            self.compute_stream,
        )?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    fn finalize_speculative_rollback_lane(
        &mut self,
        lane: usize,
        pos0: usize,
        block: &[u32],
        keep: usize,
    ) -> Result<()> {
        let did_rb = keep < block.len();
        let st = &mut self.lanes[lane];
        if did_rb {
            let mut prev = st.ple.prev_tokens_snap;
            for &tok in &block[..keep] {
                prev[0] = prev[1];
                prev[1] = tok;
            }
            st.ple.prev_tokens = prev;
            if let Some(ref v) = self.sc.verify {
                // Fork target PLE/GDN/QSA rollback onto `self.rollback_stream` so it executes
                // 100% concurrently with DFlash2 `commit_context` + next step's `draft_tokens`!
                // Joined GPU-side (0 CPU stall) by `join_pending_rollback()` right before next verify.
                let rb_stream = self.rollback_stream;
                self.backend
                    .record_event(self.rollback_fork_ev, self.compute_stream)?;
                self.backend
                    .stream_wait_event(rb_stream, self.rollback_fork_ev)?;
                self.backend.tag_auto_graph(
                    rb_stream,
                    0x5157_5242_0000_0000u64 | ((lane as u64) << 16) | ((keep as u64) << 8) | 1u64,
                );

                // Batch ALL 41 rollback buffer copies (1 PLE + 30 GDN conv + 10 QSA ik_tail) into 1 launch!
                let mut copies = Vec::with_capacity(1 + st.gdn.len() + st.qsa.len());
                let row_bytes = self.cfg.hc_hidden_size() * 4;
                let n_bytes = st.ple.conv.size_bytes;
                copies.push((
                    st.ple.conv,
                    v.ple_conv_hist.slice(keep * row_bytes, n_bytes),
                    n_bytes / 4,
                ));

                let gdn_conv_row_bytes = self.cfg.gdn_conv_dim() * 4;
                let gdn_conv_bytes = (self.cfg.linear_conv_kernel_dim - 1) * gdn_conv_row_bytes;
                let mut gdn_layers = Vec::with_capacity(st.gdn.len());
                for (gi, g) in st.gdn.iter().enumerate() {
                    copies.push((
                        g.conv,
                        v.gdn_conv_hist[gi].slice(keep * gdn_conv_row_bytes, gdn_conv_bytes),
                        gdn_conv_bytes / 4,
                    ));
                    gdn_layers.push((
                        g.ssm,
                        v.gdn_verify_qkv[gi],
                        v.gdn_verify_beta[gi],
                        v.gdn_verify_g[gi],
                    ));
                }
                for (qi, qs) in st.qsa.iter().enumerate() {
                    copies.push((qs.ik_tail, v.qsa_ik_tail_snap[qi], qs.ik_tail.size_bytes / 4));
                }
                self.backend.vec_copy_batch(&copies, rb_stream)?;

                // Batch ALL 30 GDN recurrent rollback replays into 1 launch (skips q norm + out store)!
                self.backend.qwen4_gdn_recurrent_rollback_batch(
                    self.sc.gdn_out,
                    &gdn_layers,
                    self.cfg.linear_num_key_heads,
                    self.cfg.linear_num_value_heads,
                    keep,
                    rb_stream,
                )?;

                let mut qi = 0usize;
                for lw in &self.weights.layers {
                    if let crate::weights::Qwen4AttnWeights::Qsa(ref qw) = lw.attn {
                        let qs = &st.qsa[qi];
                        self.backend.qwen4_qsa_indexer(
                            self.sc.qsa_iq,
                            self.sc.qsa_scores,
                            self.sc.qsa_topk,
                            qs.ik_comp,
                            qs.ik_tail,
                            v.qsa_verify_idx_qk[qi],
                            qw.index_q_ln,
                            qw.index_k_ln,
                            pos0,
                            keep,
                            self.sc.max_groups,
                            usize::MAX / 2,
                            self.cfg.rope_theta,
                            self.cfg.rms_norm_eps,
                            None,
                            st.rope_delta,
                            rb_stream,
                        )?;
                        qi += 1;
                    }
                }
                // Recording `rollback_done_ev` flushes `rb_stream`'s AutoGraph so rollback starts immediately!
                self.backend
                    .record_event(self.rollback_done_ev, rb_stream)?;
                self.rollback_pending.store(true, Ordering::Release);
            }
            st.pos = pos0 + keep;
        } else if let Some(ref mut v) = self.sc.verify {
            // All 7 drafts accepted (`keep == 8`): commit ping-pong GDN SSM states via O(1) handle swap!
            for (gi, g) in st.gdn.iter_mut().enumerate() {
                std::mem::swap(&mut g.ssm, &mut v.gdn_ssm_snap[gi]);
            }
        }

        if let Some(ref mut df) = self.dflash2 {
            self.backend.tag_auto_graph(
                self.compute_stream,
                0x4446_4354_0000_0000u64 | ((lane as u64) << 16) | (keep as u64),
            );
            df.commit_context_lane(lane, &self.sc.dflash_taps, pos0, keep, self.compute_stream)?;
            // Flush `commit_context_lane`'s AutoGraph IMMEDIATELY so it executes on GPU concurrently
            // with `rollback_stream` AND CPU SSE/tokenizer work between steps!
            self.backend
                .record_event(self.dflash_commit_ev, self.compute_stream)?;
            self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
        }
        Ok(())
    }

    pub fn adaptive_rebalance(&mut self, max_swaps: usize) -> Result<Qwen4BulkRebalanceReport> {
        if self.pager.doorbell_enabled() || self.pager.cpu_miss_enabled() {
            return self
                .pager
                .adaptive_global_rebalance_fast(max_swaps, 0.85, self.compute_stream);
        }
        self.pager
            .adaptive_bulk_rebalance(max_swaps, 1.25, 0.85, self.copy_stream)
    }

    pub fn is_stop_token(&self, id: u32) -> bool {
        self.cfg.stop_token_ids.contains(&id)
    }

    pub fn model_dir_exists(dir: &Path) -> bool {
        dir.join("config.json").exists()
    }
}

impl<B: ComputeBackend> Drop for Qwen4Engine<B> {
    fn drop(&mut self) {
        let _ = self.join_pending_rollback();
        let _ = self.backend.sync_stream(self.rollback_stream);
        let _ = self.backend.destroy_event(self.rollback_fork_ev);
        let _ = self.backend.destroy_event(self.rollback_done_ev);
        let _ = self.backend.destroy_event(self.dflash_commit_ev);
    }
}

// Sampling, phase-aware speculative verification, and KV pool sizing now live in
// `smalltide_tide::sampling` and are re-exported at the top of this module.
