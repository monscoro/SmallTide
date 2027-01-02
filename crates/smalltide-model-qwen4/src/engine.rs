//! High-level Qwen4-35B-A3B Inference Engine (CUDA & ROCm HIP!) with:
//! - Chunked prefill + TideLM 3-tier Adaptive NVFP4 Expert Loading
//! - NVMe PLE N-gram store (0 GiB VRAM, tiny hot-row RAM LRU)
//! - Single-token decode & DFlash2 block-diffusion speculative decoding (exact rollback!)
//! - Prefix checkpointing for fast multi-turn TTFT

use crate::config::Qwen4Config;
use crate::dflash2::{Qwen4DFlash2Drafter, QWEN4_DFLASH_BLOCK, QWEN4_DFLASH_TAP_LAYERS};
use crate::forward::{qwen4_forward_decode_batch, qwen4_forward_prefill_short_batch, qwen4_forward_rows, qwen4_forward_rows_prefill, qwen4_forward_verify_batch_ex, Qwen4GdnLazyPrev, DFlashTapMode};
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
    /// When `true`, allocate QSA KV cache in strict native BF16 (2 B/elem, zero scales).
    pub kv_bf16: bool,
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
            kv_bf16: false,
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


/// Env gate for Zero-VRAM CPU Suffix + Hybrid DFlash2+Suffix speculative decoding (`SMALLTIDE_SUFFIX_SPEC`, default ON).
#[inline]
pub fn suffix_spec_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("SMALLTIDE_SUFFIX_SPEC")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true)
    })
}

const SUFFIX_MAX_SPEC_BLOCK: usize = 32;
const SUFFIX_MAX_DRAFT: usize = SUFFIX_MAX_SPEC_BLOCK - 1;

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
    rb_table_dev: Option<DeviceBuf>,
    rb_params_dev: Option<DeviceBuf>,
    rb_params_pinned: Option<smalltide_core::PinnedBuf>,
    rb_params_dev_alt: Option<DeviceBuf>,
    rb_params_pinned_alt: Option<smalltide_core::PinnedBuf>,
    gdn_cur_buf_idx: usize,
    gdn_lazy_pending: AtomicBool,
    gdn_lazy_buf_idx: std::sync::atomic::AtomicUsize,
    gdn_lazy_bs: std::sync::atomic::AtomicUsize,
    gdn_lazy_lanes_packed: std::sync::atomic::AtomicU64,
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
    /// Optional vocabulary integer map for structural template suffix extrapolation.
    numeric_token_map: Option<Arc<crate::suffix_spec::NumericTokenMap>>,
    /// Per-lane cooldown steps after low-yield suffix jumps (`accepted < 4`).
    suffix_cooldown: Vec<u8>,
    suffix_template_cooldown: Vec<u8>,
    pub suffix_steps: u64,
    pub suffix_template_steps: u64,
    pub suffix_drafted: u64,
    pub suffix_accepted: u64,
    pub suffix_ext_steps: u64,
    pub suffix_ext_drafted: u64,
    pub suffix_ext_accepted: u64,
    /// `Some` while a Tsuki dream runs on this (live serving) engine: see `hosted_dream_begin`.
    pub hosted_dream: Option<crate::dream_tap::Qwen4HostedDream>,
}

impl<B: ComputeBackend> Qwen4Engine<B> {
    pub fn load(backend: Arc<B>, ecfg: Qwen4EngineConfig) -> Result<Self> {
        let cfg = Qwen4Config::from_model_dir(&ecfg.model_dir)?;
        let compute_stream = backend.create_stream_with_priority(QueueKind::Compute, false)?;
        let copy_stream = backend.create_stream(QueueKind::AsyncCopyH2D)?;
        let rollback_stream = backend.create_stream_with_priority(QueueKind::Compute, true)?;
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
        let mut weights = Qwen4DenseWeights::load(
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
        let num_verify_lanes = if has_dflash && num_lanes > 1 {
            let total_b = backend.resident_vram_info().map(|(_, t)| t).unwrap_or(0);
            if total_b >= 32 * 1024 * 1024 * 1024 {
                num_lanes.min(8)
            } else {
                1
            }
        } else if has_dflash || has_mtp {
            1
        } else {
            0
        };
        let can_subchunk_nvfp4 = ecfg.dense_precision == DensePrecision::Fp8
            && expert_dtype == smalltide_core::DType::NVFP4
            && std::env::var("SMALLTIDE_HC_NO_BF16").is_err()
            && std::env::var("SMALLTIDE_MOE_NATIVE").map_or(true, |v| v.trim() != "0");
        let can_subchunk_strict = ecfg.dense_precision == DensePrecision::Bf16
            && expert_dtype == smalltide_core::DType::FP8B128
            && std::env::var("SMALLTIDE_HC_NO_BF16").is_err()
            && std::env::var("SMALLTIDE_STRICT_BF16_HC").map_or(true, |v| v.trim() != "0")
            && std::env::var("SMALLTIDE_STRICT_FP8_MOE").map_or(true, |v| v.trim() != "0");
        let can_subchunk = can_subchunk_nvfp4 || can_subchunk_strict;
        let eff_prefill_chunk = if ecfg.prefill_chunk == 0 {
            let total_b = backend.device_info().map(|i| i.total_vram_bytes).unwrap_or(0);
            let is_cuda = backend.device_info().map(|i| i.backend_name.eq_ignore_ascii_case("cuda")).unwrap_or(false);
            if is_cuda && total_b >= 80 * 1024 * 1024 * 1024 && can_subchunk {
                eprintln!("[qwen4] High-VRAM CUDA detected ({:.1} GiB); defaulting prefill_chunk to 8192", total_b as f64 / (1024.0 * 1024.0 * 1024.0));
                8192
            } else if is_cuda && total_b >= 48 * 1024 * 1024 * 1024 {
                eprintln!("[qwen4] High-VRAM CUDA detected ({:.1} GiB); defaulting prefill_chunk to 4096", total_b as f64 / (1024.0 * 1024.0 * 1024.0));
                4096
            } else {
                512
            }
        } else {
            ecfg.prefill_chunk
        };
        let sc = Qwen4Scratch::allocate(
            Arc::clone(&backend),
            &cfg,
            eff_prefill_chunk.max(16),
            ecfg.max_seq,
            has_dflash || has_mtp,
            num_verify_lanes,
            can_subchunk,
        )?;

        let dflash2 = match &ecfg.dflash2_dir {
            Some(dir) if dir.exists() => Some(Qwen4DFlash2Drafter::load(
                Arc::clone(&backend),
                dir,
                &weights,
                cfg.vocab_size,
                eff_prefill_chunk.max(16),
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
                eff_prefill_chunk.max(16),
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
        if ecfg.kv_bf16 && !backend.supports_qwen4_kv_bf16() {
            return Err(smalltide_core::SmallTideError::Unsupported(
                "strict BF16 QSA KV cache requested, but this backend does not provide qwen4_qsa_*_bf16 kernels".into(),
            ));
        }
        let kv_pool_cap_tokens = resolve_kv_pool_tokens(ecfg.kv_pool_tokens, ecfg.max_seq)?;
        let max_pages = kv_pool_cap_tokens.div_ceil(QWEN4_KV_PAGE_POS).max(16);
        let bpp = Qwen4KvPool::<B>::bytes_per_page_for_mode(
            cfg.num_full_layers(),
            cfg.num_key_value_heads,
            cfg.head_dim,
            ecfg.kv_bf16,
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
        let kv_pool = Qwen4KvPool::allocate_with_mode(
            Arc::clone(&backend),
            cfg.num_full_layers(),
            cfg.num_key_value_heads,
            cfg.head_dim,
            init_tokens,
            ecfg.kv_bf16,
        )?;
        let init_pages = kv_pool.total_pages;

        eprintln!(
            "[qwen4] Runtime VRAM: kv_pool={:.2} GiB ({} tok {}{}{}), {} lane(s)={:.2} GiB, scratch={:.2} GiB",
            kv_pool.vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            kv_pool.total_pages * QWEN4_KV_PAGE_POS,
            if kv_pool.bf16_mode { "bf16" } else { "fp8" },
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
        weights.build_lm_head_q4_cert(pager.all_resident, compute_stream);
        weights.try_build_gpu_embed_and_ple(pager.all_resident, ple.as_ref(), compute_stream);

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
            rb_table_dev: None,
            rb_params_dev: None,
            rb_params_pinned: None,
            rb_params_dev_alt: None,
            rb_params_pinned_alt: None,
            gdn_cur_buf_idx: 0,
            gdn_lazy_pending: AtomicBool::new(false),
            gdn_lazy_buf_idx: std::sync::atomic::AtomicUsize::new(0),
            gdn_lazy_bs: std::sync::atomic::AtomicUsize::new(0),
            gdn_lazy_lanes_packed: std::sync::atomic::AtomicU64::new(0),
            prefill_chunk: eff_prefill_chunk.max(16),
            spec_stats: Qwen4SpecStats::default(),
            logits_host: vec![0.0f32; 0],
            dflash_ctx_pos: vec![0usize; num_lanes],
            dflash_al_ema: 3.0,
            dflash_draft_override: std::env::var("SMALLTIDE_SPEC_DRAFT_LEN")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .map(|k| k.clamp(1, QWEN4_DFLASH_BLOCK - 1)),
            lmhead_fused_argmax,
            numeric_token_map: None,
            suffix_cooldown: vec![0; num_lanes],
            suffix_template_cooldown: vec![0; num_lanes],
            suffix_steps: 0,
            suffix_template_steps: 0,
            suffix_drafted: 0,
            suffix_accepted: 0,
            suffix_ext_steps: 0,
            suffix_ext_drafted: 0,
            suffix_ext_accepted: 0,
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

    pub fn set_numeric_token_map(&mut self, map: crate::suffix_spec::NumericTokenMap) {
        self.numeric_token_map = Some(Arc::new(map));
    }

    pub fn reset_suffix_stats(&mut self) {
        self.suffix_steps = 0;
        self.suffix_template_steps = 0;
        self.suffix_drafted = 0;
        self.suffix_accepted = 0;
        self.suffix_ext_steps = 0;
        self.suffix_ext_drafted = 0;
        self.suffix_ext_accepted = 0;
    }

    /// Hot-reloads a Tsuki BF16 LoRA overlay in-place on GPU (`Some("auto")` / `Some(path)` / `None` for clean base)
    /// without evicting MoE experts, KV pool, or DFlash2 drafter. Resets all lane KV states for weight consistency.
    pub fn reload_overlay(&mut self, overlay_spec: Option<&str>) -> Result<Qwen4OverlayReloadReport> {
        let rep = self
            .weights
            .reload_overlay(&self.cfg, &self.model_dir, self.compute_stream, overlay_spec)?;
        self.weights.repack_lm_head_q4_cert(self.compute_stream)?;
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

    #[inline]
    fn flush_pending_gdn_commit(&self) -> Result<()> {
        self.join_pending_rollback()?;
        if self.gdn_lazy_pending.swap(false, Ordering::AcqRel) {
            let bi = self.gdn_lazy_buf_idx.load(Ordering::Acquire);
            let bs = self.gdn_lazy_bs.load(Ordering::Acquire);
            if let (Some(td), Some(pd)) = (
                self.rb_table_dev,
                if bi == 0 { self.rb_params_dev } else { self.rb_params_dev_alt },
            ) {
                let _ = self.backend.qwen4_gdn_commit_pending_dev(
                    td,
                    pd,
                    bs,
                    bi,
                    self.cfg.linear_num_key_heads,
                    self.cfg.linear_num_value_heads,
                    self.compute_stream,
                )?;
            }
        }
        Ok(())
    }

    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        self.flush_pending_gdn_commit()?;
        self.lanes[lane].reset(&self.cfg, &mut self.kv_pool, self.compute_stream)?;
        if let Some(ref mut mtp) = self.mtp {
            mtp.reset_lane(&self.cfg, lane, self.compute_stream)?;
        }
        self.backend.sync_stream(self.compute_stream)?;
        self.dflash_ctx_pos[lane] = 0;
        self.suffix_cooldown[lane] = 0;
        self.suffix_template_cooldown[lane] = 0;
        Ok(())
    }

    pub fn pos(&self) -> usize {
        self.lanes[0].pos
    }

    pub fn lane_pos(&self, lane: usize) -> usize {
        self.lanes[lane].pos
    }

    #[inline]
    pub fn dflash_ctx_pos(&self, lane: usize) -> usize {
        self.dflash_ctx_pos[lane]
    }

    #[inline]
    pub fn max_verify_lanes(&self) -> usize {
        self.sc.verify.as_ref().map_or(0, |v| v.max_verify_lanes)
    }

    /// Wave 5B: batch verify width schedule for `B = 2..=8` concurrent lanes.
    pub fn batch_spec_width(batch_size: usize) -> usize {
        Self::batch_spec_width_for_dtype(batch_size, false)
    }

    /// Wave S2A: dtype-aware batch verify width schedule.
    /// Official FP8 experts (2x expert bytes of NVFP4) peak at M_B2=5, M_B4=5, M_B8=3; NVFP4 stays 5/4/4!
    pub fn batch_spec_width_for_dtype(batch_size: usize, is_fp8_b128: bool) -> usize {
        let (def_b2, def_b4, def_b8) = if is_fp8_b128 { (5usize, 5usize, 3usize) } else { (5usize, 4usize, 4usize) };
        let raw = match batch_size {
            2 => std::env::var("SMALLTIDE_BATCH_SPEC_M_B2").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(def_b2),
            3..=4 => std::env::var("SMALLTIDE_BATCH_SPEC_M_B4").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(def_b4),
            5..=8 => std::env::var("SMALLTIDE_BATCH_SPEC_M_B8").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(def_b8),
            _ => 1usize,
        };
        raw.clamp(1, (48 / batch_size.max(1)).min(QWEN4_DFLASH_BLOCK))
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
        self.flush_pending_gdn_commit()?;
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
                self.flush_pending_gdn_commit()?;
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
                self.flush_pending_gdn_commit()?;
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
        self.flush_pending_gdn_commit()?;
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
        self.flush_pending_gdn_commit()?;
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
        self.flush_pending_gdn_commit()?;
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
        self.flush_pending_gdn_commit()?;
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
        self.prefill_chunk_lane_with_dflash_ctx(lane, chunk_tokens, need_logits, false)
    }

    /// Runs a single prefill chunk; when `skip_dflash_ctx == true`, skips DFlash2 tap capture
    /// and context commit (used for chunks strictly before `total_prompt_end.saturating_sub(2048)`
    /// that would be immediately overwritten in DFlash2's 2064-slot ring!).
    pub fn prefill_chunk_lane_with_dflash_ctx(
        &mut self,
        lane: usize,
        chunk_tokens: &[u32],
        need_logits: bool,
        skip_dflash_ctx: bool,
    ) -> Result<Option<&[f32]>> {
        if chunk_tokens.is_empty() {
            return Ok(if need_logits { Some(&self.logits_host) } else { None });
        }
        let pos0 = self.lanes[lane].pos;
        if self.lanes[lane].suffix.len() == pos0 {
            self.lanes[lane].suffix.extend(chunk_tokens);
        }
        self.flush_pending_gdn_commit()?;
        self.ensure_kv_pages_for(lane, pos0 + chunk_tokens.len())?;
        let tap_layers = if self.dflash2.is_some() && !skip_dflash_ctx {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };
        qwen4_forward_rows_prefill(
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
        if !skip_dflash_ctx {
            if let Some(ref mut df) = self.dflash2 {
                let df_n = chunk_tokens.len();
                let df_cap = 2048usize;
                if df_n > df_cap {
                    let skip = df_n - df_cap;
                    let d_bytes = self.cfg.hidden_size * 4;
                    let sub_taps: [DeviceBuf; 5] = std::array::from_fn(|i| {
                        self.sc.dflash_taps[i].slice(skip * d_bytes, df_cap * d_bytes)
                    });
                    df.commit_context_lane(
                        lane,
                        &sub_taps,
                        pos0 + skip,
                        df_cap,
                        self.compute_stream,
                    )?;
                } else {
                    df.commit_context_lane(
                        lane,
                        &self.sc.dflash_taps,
                        pos0,
                        df_n,
                        self.compute_stream,
                    )?;
                }
                self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
            }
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

    /// Wave 11A.4: Batched short-prompt prefill across `2..=8` text-only lanes in ONE shared 40-layer pass!
    /// Returns `[B][vocab_size]` exact final-token logits.
    pub fn prefill_short_batch(&mut self, items: &[(usize, &[u32])]) -> Result<Vec<Vec<f32>>> {
        let bs = items.len();
        if bs == 0 {
            return Ok(Vec::new());
        }
        self.flush_pending_gdn_commit()?;
        for &(lane, toks) in items {
            let pos0 = self.lanes[lane].pos;
            if self.lanes[lane].suffix.len() == pos0 {
                self.lanes[lane].suffix.extend(toks);
            }
            self.ensure_kv_pages_for(lane, pos0 + toks.len())?;
        }
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };
        let slices = qwen4_forward_prefill_short_batch(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes,
            &self.sc,
            items,
            tap_layers,
            self.tap_mode,
            self.compute_stream,
        )?;
        let h = self.cfg.hidden_size;
        if let Some(ref mut df) = self.dflash2 {
            for &(lane, pos0_b, ro, len_b) in &slices {
                let lane_taps = [
                    self.sc.dflash_taps[0].slice(ro * h * 4, len_b * h * 4),
                    self.sc.dflash_taps[1].slice(ro * h * 4, len_b * h * 4),
                    self.sc.dflash_taps[2].slice(ro * h * 4, len_b * h * 4),
                    self.sc.dflash_taps[3].slice(ro * h * 4, len_b * h * 4),
                    self.sc.dflash_taps[4].slice(ro * h * 4, len_b * h * 4),
                ];
                df.commit_context_lane(lane, &lane_taps, pos0_b, len_b, self.compute_stream)?;
                self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
            }
        }
        let vocab = self.cfg.vocab_size;
        let total_floats = bs * vocab;
        let mut flat = vec![0.0f32; total_floats];
        let dst = unsafe {
            std::slice::from_raw_parts_mut(flat.as_mut_ptr() as *mut u8, total_floats * 4)
        };
        self.backend
            .memcpy_d2h_sync(dst, self.sc.logits.slice(0, total_floats * 4), 0, self.compute_stream)?;
        self.pager.on_prompt_finished(self.compute_stream)?;
        let mut out = Vec::with_capacity(bs);
        for b in 0..bs {
            out.push(flat[b * vocab..(b + 1) * vocab].to_vec());
        }
        Ok(out)
    }

    /// Wave 12B-P2.1: Greedy batched short-prompt prefill using Q4-cert (`32 B` D2H vs `7.95 MiB`!).
    pub fn prefill_short_batch_greedy(&mut self, items: &[(usize, &[u32])]) -> Result<Vec<u32>> {
        let bs = items.len();
        if bs == 0 {
            return Ok(Vec::new());
        }
        let use_q4_cert = self.q4_cert_usable(bs);
        if !use_q4_cert {
            let lgs = self.prefill_short_batch(items)?;
            return Ok(lgs
                .into_iter()
                .map(|row| {
                    let mut best_i = 0u32;
                    let mut best_v = f32::NEG_INFINITY;
                    for (i, &v) in row.iter().enumerate() {
                        if v > best_v { best_v = v; best_i = i as u32; }
                    }
                    best_i
                })
                .collect());
        }
        self.flush_pending_gdn_commit()?;
        for &(lane, toks) in items {
            let pos0 = self.lanes[lane].pos;
            if self.lanes[lane].suffix.len() == pos0 {
                self.lanes[lane].suffix.extend(toks);
            }
            self.ensure_kv_pages_for(lane, pos0 + toks.len())?;
        }
        let tap_layers = if self.dflash2.is_some() { Some(&QWEN4_DFLASH_TAP_LAYERS) } else { None };
        let slices = crate::forward::qwen4_forward_prefill_short_batch_ext(
            &*self.backend, &self.cfg, &self.weights, self.ple.as_ref(),
            &mut self.pager, &mut self.kv_pool, &mut self.lanes, &self.sc,
            items, tap_layers, self.tap_mode, false, self.compute_stream,
        )?;
        let h = self.cfg.hidden_size;
        if let Some(ref mut df) = self.dflash2 {
            for &(lane, pos0_b, ro, len_b) in &slices {
                let lane_taps = [
                    self.sc.dflash_taps[0].slice(ro * h * 4, len_b * h * 4),
                    self.sc.dflash_taps[1].slice(ro * h * 4, len_b * h * 4),
                    self.sc.dflash_taps[2].slice(ro * h * 4, len_b * h * 4),
                    self.sc.dflash_taps[3].slice(ro * h * 4, len_b * h * 4),
                    self.sc.dflash_taps[4].slice(ro * h * 4, len_b * h * 4),
                ];
                df.commit_context_lane(lane, &lane_taps, pos0_b, len_b, self.compute_stream)?;
                self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
            }
        }
        let done = self.run_lmhead_q4_cert_greedy_argmax(self.sc.hc_up, bs)?;
        if !done {
            self.backend.argmax_rows_fast(
                self.sc.argmax_ids, self.sc.argmax_scratch, self.sc.logits,
                bs, self.cfg.vocab_size, self.compute_stream,
            )?;
        }
        let mut raw = [0u8; 64 * 4];
        self.backend.memcpy_d2h_sync(
            &mut raw[..bs * 4], self.sc.argmax_ids.slice(0, bs * 4), 0, self.compute_stream,
        )?;
        self.pager.on_prompt_finished(self.compute_stream)?;
        Ok((0..bs).map(|b| u32::from_le_bytes(raw[b * 4..b * 4 + 4].try_into().unwrap())).collect())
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
        let dflash_win_start = n.saturating_sub(2048);
        let mut off = 0usize;
        while off < n {
            let take = (n - off).min(self.prefill_chunk);
            let is_last = off + take == n;
            let skip_df = !is_last && (off + take <= dflash_win_start);
            let _ = self.prefill_chunk_lane_with_dflash_ctx(lane, &tokens[off..off + take], is_last, skip_df)?;
            off += take;
        }
        Ok(&self.logits_host)
    }

    /// Exact full-vocab `f64` log-softmax at `target_idx`.
    fn log_softmax_exact_f32(logits: &[f32], target_idx: usize) -> f32 {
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

    /// Chunked prefill returning exact per-token prompt logprobs and final-position logits
    /// (`[vocab_size]` f32), reusing only existing `sc.x_mixed` and `sc.logits` (`verify_rows = 8`)
    /// so peak VRAM is unchanged even at 32K+ contiguous tokens.
    pub fn prefill_prompt_logprobs_lane(
        &mut self,
        lane: usize,
        tokens: &[u32],
    ) -> Result<(Vec<Option<f32>>, Vec<f32>)> {
        if tokens.is_empty() {
            return Err(smalltide_core::SmallTideError::InvalidModel(
                "empty prompt passed to prefill_prompt_logprobs_lane".into(),
            ));
        }
        let h = self.cfg.hidden_size;
        let vocab = self.cfg.vocab_size;
        let step_cap = self.prefill_chunk.min(self.sc.max_rows).max(1);
        let logit_batch = (self.sc.logits.size_bytes / (vocab * 4)).clamp(1, 8);
        let mut prompt_lps: Vec<Option<f32>> = vec![None; tokens.len()];
        let mut last_logits: Vec<f32> = Vec::new();
        let mut logits_host: Vec<f32> = vec![0.0f32; logit_batch * vocab];

        let _ = self.reserve_kv_for_prompt(lane, self.lanes[lane].pos + tokens.len())?;
        let mut off = 0usize;
        while off < tokens.len() {
            let take = (tokens.len() - off).min(step_cap);
            let chunk = &tokens[off..off + take];
            let pos0 = self.lanes[lane].pos;
            self.flush_pending_gdn_commit()?;
            self.ensure_kv_pages_for(lane, pos0 + take)?;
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
                chunk,
                0,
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
                    chunk.len(),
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
                    chunk,
                    self.lanes[lane].pos,
                    self.compute_stream,
                )?;
            }

            // Compute full-vocab logits in micro-batches of `logit_batch` (`<= 8`) from `sc.x_mixed`.
            for r0 in (0..take).step_by(logit_batch) {
                let lr = (take - r0).min(logit_batch);
                let x_slice = self.sc.x_mixed.slice(r0 * h * 4, lr * h * 4);
                self.weights.lm_head.matmul_rows(
                    &*self.backend,
                    self.sc.logits,
                    x_slice,
                    lr,
                    self.compute_stream,
                )?;
                let byte_len = lr * vocab * 4;
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(logits_host.as_mut_ptr() as *mut u8, byte_len)
                };
                self.backend.memcpy_d2h_sync(
                    dst,
                    self.sc.logits.slice(0, byte_len),
                    0,
                    self.compute_stream,
                )?;
                let rows_slice = &logits_host[..lr * vocab];
                let mut row_lps: Vec<Option<f32>> = vec![None; lr];
                std::thread::scope(|s| {
                    let mut handles = Vec::with_capacity(lr);
                    for j in 0..lr {
                        let abs_pos = off + r0 + j;
                        if abs_pos + 1 < tokens.len() {
                            let target = tokens[abs_pos + 1] as usize;
                            if target < vocab {
                                let row = &rows_slice[j * vocab..(j + 1) * vocab];
                                handles.push((
                                    j,
                                    s.spawn(move || Self::log_softmax_exact_f32(row, target)),
                                ));
                            }
                        }
                    }
                    for (j, hdl) in handles {
                        row_lps[j] = Some(hdl.join().unwrap_or(f32::NAN));
                    }
                });
                for j in 0..lr {
                    let abs_pos = off + r0 + j;
                    if abs_pos + 1 < tokens.len() {
                        prompt_lps[abs_pos + 1] = row_lps[j];
                    } else {
                        last_logits = rows_slice[j * vocab..(j + 1) * vocab].to_vec();
                    }
                }
            }
            off += take;
        }
        if last_logits.len() == vocab {
            self.logits_host.copy_from_slice(&last_logits);
        }
        self.pager.on_prompt_finished(self.compute_stream)?;
        Ok((prompt_lps, last_logits))
    }

    /// Single-token autoregressive decode step on lane `0`.
    pub fn decode_step(&mut self, token: u32) -> Result<&[f32]> {
        self.decode_step_lane(0, token)
    }

    /// Single-token autoregressive decode step on `lane`. Returns `[vocab_size]` logits for `token`.
    pub fn decode_step_lane(&mut self, lane: usize, token: u32) -> Result<&[f32]> {
        let pos0 = self.lanes[lane].pos;
        if self.lanes[lane].suffix.len() == pos0 {
            self.lanes[lane].suffix.push(token);
        }
        self.flush_pending_gdn_commit()?;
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

    fn q4_cert_usable(&self, rows: usize) -> bool {
        if rows == 0 || rows > crate::weights::Qwen4LmHeadQ4Cert::<B>::MAX_ROWS {
            return false;
        }
        let forced = std::env::var("SMALLTIDE_LM_HEAD_Q4_CERT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"));
        if !forced && self.backend.is_wide_discrete_gpu() {
            return false;
        }
        self.weights.lm_head_q4_cert.is_some()
            && matches!(
                self.weights.lm_head,
                crate::weights::Qwen4LinearWeight::Fp8 { .. } | crate::weights::Qwen4LinearWeight::Bf16 { .. }
            )
    }

    fn run_lmhead_q4_cert_margin(&self, x_src: DeviceBuf, rows: usize, margin: f32) -> Result<()> {
        let cert = self.weights.lm_head_q4_cert.as_ref().unwrap();
        let max_chunk = crate::weights::Qwen4LmHeadQ4Cert::<B>::MAX_ROWS;
        let vocab = self.cfg.vocab_size;
        let k_h = self.cfg.hidden_size;
        let mut off = 0usize;
        while off < rows {
            let take = (rows - off).min(max_chunk);
            let x_c = x_src.slice(off * k_h * 4, take * k_h * 4);
            let lg_c = self.sc.logits.slice(off * vocab * 4, take * vocab * 4);
            match self.weights.lm_head {
                crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                    self.backend.lmhead_q4_cert_rows(
                        lg_c, x_c, w, scales,
                        cert.q4_w, cert.q4_meta, cert.q4_row_norms,
                        cert.cand_ids, cert.cand_count, cert.best_lb_bits,
                        take, n_rows, k_cols, cert.max_cand, margin, self.compute_stream,
                    )?;
                }
                crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } => {
                    self.backend.lmhead_q4_cert_rows_bf16(
                        lg_c, x_c, w,
                        cert.q4_w, cert.q4_meta, cert.q4_row_norms,
                        cert.cand_ids, cert.cand_count, cert.best_lb_bits,
                        take, n_rows, k_cols, cert.max_cand, margin, self.compute_stream,
                    )?;
                }
                _ => unreachable!(),
            }
            off += take;
        }
        Ok(())
    }

    #[inline]
    fn run_lmhead_q4_cert_greedy(&self, x_src: DeviceBuf, rows: usize) -> Result<()> {
        self.run_lmhead_q4_cert_margin(x_src, rows, 0.0)
    }

    /// Wave 11A.2.3: Direct-argmax greedy Q4-Cert (skips -INFINITY mask fill & argmax_rows_fast).
    /// Returns `Ok(true)` if `self.sc.argmax_ids[0..rows]` is already populated.
    fn run_lmhead_q4_cert_greedy_argmax(&self, x_src: DeviceBuf, rows: usize) -> Result<bool> {
        let cert = self.weights.lm_head_q4_cert.as_ref().unwrap();
        let max_chunk = crate::weights::Qwen4LmHeadQ4Cert::<B>::MAX_ROWS;
        if rows > max_chunk {
            self.run_lmhead_q4_cert_greedy(x_src, rows)?;
            return Ok(false);
        }
        match self.weights.lm_head {
            crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                let ok = self.backend.lmhead_q4_cert_greedy_argmax(
                    self.sc.argmax_ids,
                    self.sc.argmax_scratch,
                    self.sc.logits,
                    x_src,
                    w,
                    scales,
                    cert.q4_w,
                    cert.q4_meta,
                    cert.q4_row_norms,
                    cert.cand_ids,
                    cert.cand_count,
                    cert.best_lb_bits,
                    rows,
                    n_rows,
                    k_cols,
                    cert.max_cand,
                    self.compute_stream,
                )?;
                if ok {
                    return Ok(true);
                }
            }
            crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } => {
                let ok = self.backend.lmhead_q4_cert_greedy_argmax_bf16(
                    self.sc.argmax_ids,
                    self.sc.argmax_scratch,
                    self.sc.logits,
                    x_src,
                    w,
                    cert.q4_w,
                    cert.q4_meta,
                    cert.q4_row_norms,
                    cert.cand_ids,
                    cert.cand_count,
                    cert.best_lb_bits,
                    rows,
                    n_rows,
                    k_cols,
                    cert.max_cand,
                    self.compute_stream,
                )?;
                if ok {
                    return Ok(true);
                }
            }
            _ => {}
        }
        self.run_lmhead_q4_cert_greedy(x_src, rows)?;
        Ok(false)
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
        if self.lanes[lane].suffix.len() == pos0 {
            self.lanes[lane].suffix.push(token);
        }
        self.flush_pending_gdn_commit()?;
        self.ensure_kv_pages_for(lane, pos0 + 1)?;
        let tap_layers = if self.dflash2.is_some() {
            Some(&QWEN4_DFLASH_TAP_LAYERS)
        } else {
            None
        };
        let use_q4_cert = self.q4_cert_usable(1);
        let fused_lm = !use_q4_cert && self.lmhead_fused_usable(1);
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
            if fused_lm || use_q4_cert { 0 } else { 1 },
            tap_layers,
            self.tap_mode,
            false,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, token);
        self.backend.seg_mark("engine_lmhead", self.compute_stream);
        // Run Q4-Cert or fused LM-head BEFORE `mtp.on_target_chunk`, because `mtp` reuses `sc.x_mixed`!
        let mut ring_token_seq: Option<u64> = None;
        let mut q4_direct_done = false;
        if use_q4_cert {
            q4_direct_done = self.run_lmhead_q4_cert_greedy_argmax(self.sc.x_mixed, 1)?;
        } else if fused_lm {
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
        if !fused_lm && !q4_direct_done {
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
        self.draft_cum_keep_len_bs(confs, 1)
    }

    #[inline]
    fn draft_cum_keep_len_bs(&self, confs: &[f32], bs: usize) -> usize {
        if self.dflash_draft_override.is_some() || confs.is_empty() {
            return confs.len().max(1);
        }
        static TH_OVERRIDE: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        static TH_B2: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        static TH_B4: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        static TH_B8: std::sync::OnceLock<Option<f32>> = std::sync::OnceLock::new();
        let bs_override = match bs {
            2 => *TH_B2.get_or_init(|| std::env::var("SMALLTIDE_DRAFT_CUM_TH_B2").ok().and_then(|s| s.trim().parse::<f32>().ok())),
            3..=4 => *TH_B4.get_or_init(|| std::env::var("SMALLTIDE_DRAFT_CUM_TH_B4").ok().and_then(|s| s.trim().parse::<f32>().ok())),
            5..=8 => *TH_B8.get_or_init(|| std::env::var("SMALLTIDE_DRAFT_CUM_TH_B8").ok().and_then(|s| s.trim().parse::<f32>().ok())),
            _ => None,
        };
        let th = bs_override
            .or_else(|| {
                *TH_OVERRIDE.get_or_init(|| {
                    std::env::var("SMALLTIDE_DRAFT_CUM_TH")
                        .ok()
                        .and_then(|s| s.trim().parse::<f32>().ok())
                })
            })
            .unwrap_or_else(|| {
                if self.pager.all_resident {
                    static ADAPT_TH: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                    if *ADAPT_TH.get_or_init(|| std::env::var("SMALLTIDE_ADAPTIVE_TH").map_or(false, |v| v.trim() == "1")) {
                        // Light EMA-adaptive threshold (0.18..0.38): lower TH when accept rate is high!
                        let al = self.dflash_al_ema as f32;
                        (0.38 - 0.04 * (al - 1.5)).clamp(0.18, 0.38)
                    } else if self.backend.is_wide_discrete_gpu() {
                        0.26
                    } else {
                        0.07
                    }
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
        static FLOOR_OVERRIDE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let pos_floor = *FLOOR_OVERRIDE.get_or_init(|| {
            std::env::var("SMALLTIDE_DRAFT_POS_FLOOR")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.0)
        });
        static SCALE_OVERRIDE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let draft_scale = *SCALE_OVERRIDE.get_or_init(|| {
            std::env::var("SMALLTIDE_DRAFT_SCALE")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(1.0)
        });
        let mut prod = 1.0f32;
        let mut keep = 1usize;
        for (j, &p) in confs.iter().enumerate() {
            if j > 0 && pos_floor > 0.0 && p < pos_floor {
                break;
            }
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
            let acc = (acc * draft_scale).min(0.99);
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
        let verify_cap = self.sc.verify.as_ref().map_or(QWEN4_DFLASH_BLOCK, |v| v.max_verify_rows.min(SUFFIX_MAX_SPEC_BLOCK));
        let max_spec_draft = verify_cap
            .min(self.sc.max_rows)
            .min(self.lanes[lane].max_seq.saturating_sub(pos0 + 1))
            .saturating_sub(1);
        let use_suffix = suffix_spec_enabled() && max_spec_draft >= 5 && self.lanes[lane].suffix.len() == pos0;
        let mut sbuf = [0u32; SUFFIX_MAX_DRAFT];
        let mut used_suffix = false;
        let mut used_suffix_template = false;
        let mut used_suffix_ext = 0usize;
        let mut drafts: Vec<u32>;
        let t_draft = std::time::Instant::now();
        if use_suffix {
            static SUF_TMPL_MD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            static SUF_BUCKET_M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static SUF_DEEP_CAP: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let tmpl_md = *SUF_TMPL_MD.get_or_init(|| {
                std::env::var("SMALLTIDE_SUFFIX_TMPL_MD").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(5)
            });
            let bucket_m = *SUF_BUCKET_M.get_or_init(|| {
                std::env::var("SMALLTIDE_SUFFIX_BUCKET_M").map_or(true, |v| v.trim() != "0")
            });
            let deep_cap = *SUF_DEEP_CAP.get_or_init(|| {
                std::env::var("SMALLTIDE_SUFFIX_DEEP_CAP").map_or(false, |v| v.trim() == "1")
            });
            let bucket_drafts = |ke: usize, cap: usize| -> usize {
                if !bucket_m || ke <= 7 {
                    return ke;
                }
                let m_raw = ke + 1;
                let mb = if m_raw <= 16 { 16 } else { 32 };
                ke.min(mb.min(cap + 1) - 1)
            };
            if self.suffix_template_cooldown[lane] == 0 {
                let kt = self.lanes[lane].suffix.match_template_drafts(
                    anchor,
                    self.numeric_token_map.as_deref(),
                    tmpl_md,
                    max_spec_draft,
                    &mut sbuf,
                );
                if kt >= tmpl_md {
                    let eff_kt = bucket_drafts(kt, max_spec_draft);
                    drafts = sbuf[..eff_kt].to_vec();
                    used_suffix = true;
                    used_suffix_template = true;
                } else {
                    drafts = Vec::new();
                }
            } else {
                drafts = Vec::new();
            }
            if !used_suffix && self.suffix_cooldown[lane] == 0 {
                static SUF_MIN_KEY: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                static SUF_MIN_DRAFT: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let suf_mk = *SUF_MIN_KEY.get_or_init(|| {
                    std::env::var("SMALLTIDE_SUFFIX_MIN_KEY").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(6)
                });
                let suf_md = *SUF_MIN_DRAFT.get_or_init(|| {
                    std::env::var("SMALLTIDE_SUFFIX_MIN_DRAFT").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(8)
                });
                let (ke, key_len) = self.lanes[lane].suffix.match_drafts_confirmed(
                    anchor,
                    suf_mk,
                    suf_md,
                    max_spec_draft,
                    &mut sbuf,
                );
                let eff_ke = if deep_cap {
                    let capped = if key_len >= 8 {
                        ke.min(23)
                    } else if key_len >= 5 {
                        ke.min(15)
                    } else {
                        ke.min(15)
                    };
                    if key_len >= 12 { ke } else { capped }
                } else {
                    if key_len >= 12 { ke } else { ke.min(15) }
                };
                if eff_ke >= suf_md || (key_len < 6 && eff_ke >= 5) {
                    let take_ke = bucket_drafts(eff_ke, max_spec_draft);
                    drafts = sbuf[..take_ke].to_vec();
                    used_suffix = true;
                }
            }
        } else {
            drafts = Vec::new();
        }
        if !used_suffix {
            if self.suffix_template_cooldown[lane] > 0 {
                self.suffix_template_cooldown[lane] -= 1;
            }
            if self.suffix_cooldown[lane] > 0 {
                self.suffix_cooldown[lane] -= 1;
            }
            let (mut df_drafts, confs) = self.dflash2.as_mut().unwrap().draft_tokens_lane(
                lane,
                &self.weights,
                anchor,
                pos0,
                max_draft,
                self.compute_stream,
            )?;
            let mut keep_df = self.draft_cum_keep_len(&confs);
            static DF_BUCKET_M: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let df_bucket = *DF_BUCKET_M.get_or_init(|| {
                std::env::var("SMALLTIDE_SUFFIX_BUCKET_M")
                    .map_or(!self.backend.is_wide_discrete_gpu(), |v| v.trim() != "0")
            });
            if df_bucket && !df_drafts.is_empty() {
                static TH_M8: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
                let th_m8 = *TH_M8.get_or_init(|| {
                    std::env::var("SMALLTIDE_DRAFT_TH_M8").ok().and_then(|s| s.trim().parse::<f32>().ok()).unwrap_or(0.07)
                });
                // Wave 22B.2 A/B proven: round m=5->6 for free (+9.5 code, +2.5 struct), DO NOT round m=3->4 (preserves prose=110.7!).
                let m_raw = keep_df + 1;
                let mb = if m_raw <= 4 {
                    m_raw
                } else if m_raw <= 6 {
                    6usize
                } else {
                    // Check calibrated th_m8 before paying the m=6->8 cliff!
                    let mut prod = 1.0f32;
                    for &p in confs.iter().take(7.min(confs.len())) {
                        let acc = if p < 0.30 { 0.12 } else if p < 0.50 { 0.32 } else if p < 0.70 { 0.50 }
                            else if p < 0.80 { 0.64 } else if p < 0.90 { 0.75 } else if p < 0.95 { 0.85 }
                            else if p < 0.99 { 0.93 } else { 0.99 };
                        prod *= acc;
                    }
                    if confs.len() >= 7 && prod >= th_m8 { 8usize } else { 6usize }
                };
                keep_df = (mb - 1).min(df_drafts.len());
            }
            df_drafts.truncate(keep_df);
            if use_suffix && !df_drafts.is_empty() && df_drafts.len() < max_spec_draft {
                let room = max_spec_draft - df_drafts.len();
                let mut tail = Vec::with_capacity(1 + df_drafts.len());
                tail.push(anchor);
                tail.extend_from_slice(&df_drafts);
                static PREF_SCAN: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
                let pref_mode = *PREF_SCAN.get_or_init(|| {
                    match std::env::var("SMALLTIDE_SUFFIX_PREFIX_SCAN").ok().as_deref().map(str::trim) {
                        Some("1") => 1u8,
                        Some("2") => 2u8,
                        _ => 0u8,
                    }
                });
                static SUF_TAIL_MK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                static SUF_TAIL_MD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                let t_mk = *SUF_TAIL_MK.get_or_init(|| {
                    std::env::var("SMALLTIDE_SUFFIX_TAIL_MIN_KEY").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(6)
                });
                let t_md = *SUF_TAIL_MD.get_or_init(|| {
                    std::env::var("SMALLTIDE_SUFFIX_TAIL_MIN_DRAFT").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(4)
                });
                if pref_mode == 1 {
                    let (keep_t, kx) = self.lanes[lane].suffix.match_after_tail_prefix(&tail, t_mk, 5, room.max(5), &mut sbuf);
                    if kx >= 5 {
                        df_drafts.truncate(keep_t.saturating_sub(1));
                        let take_x = kx.min(max_spec_draft.saturating_sub(df_drafts.len()));
                        df_drafts.extend_from_slice(&sbuf[..take_x]);
                        used_suffix_ext = take_x;
                    }
                } else if pref_mode == 2 {
                    // Confidence-gated prefix scan: never clobber high-confidence DFlash2 tokens!
                    let kx_full = self.lanes[lane].suffix.match_after_tail(&tail, t_mk, t_md, room, &mut sbuf);
                    if kx_full >= t_md {
                        df_drafts.extend_from_slice(&sbuf[..kx_full]);
                        used_suffix_ext = kx_full;
                    } else {
                        let (keep_t, kx) = self.lanes[lane].suffix.match_after_tail_prefix(&tail, t_mk, 5, room.max(5), &mut sbuf);
                        if kx >= 5 && keep_t < tail.len() {
                            let trunc_idx = keep_t.saturating_sub(1);
                            let tail_conf = confs.get(trunc_idx).copied().unwrap_or(0.0);
                            let mut cum = 1.0f32;
                            for &c in confs.iter().take(keep_t.min(confs.len())) {
                                cum *= c;
                            }
                            if tail_conf < 0.55 || cum < 0.35 {
                                df_drafts.truncate(trunc_idx);
                                let take_x = kx.min(max_spec_draft.saturating_sub(df_drafts.len()));
                                df_drafts.extend_from_slice(&sbuf[..take_x]);
                                used_suffix_ext = take_x;
                            }
                        }
                    }
                } else {
                    let kx = self.lanes[lane].suffix.match_after_tail(&tail, t_mk, t_md, room, &mut sbuf);
                    if kx >= t_md {
                        df_drafts.extend_from_slice(&sbuf[..kx]);
                        used_suffix_ext = kx;
                    } else if self.suffix_template_cooldown[lane] == 0 {
                        let kxt = self.lanes[lane].suffix.match_template_after_tail(
                            &tail,
                            self.numeric_token_map.as_deref(),
                            t_md,
                            room,
                            &mut sbuf,
                        );
                        if kxt >= t_md {
                            df_drafts.extend_from_slice(&sbuf[..kxt]);
                            used_suffix_ext = kxt;
                            used_suffix_template = true;
                        }
                    }
                }
            }
            drafts = df_drafts;
        }
        let n_draft = drafts.len();
        let m = n_draft + 1;
        self.ensure_kv_pages_for(lane, pos0 + m)?;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let t_ver = std::time::Instant::now();
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        let use_q4_cert = self.q4_cert_usable(m);
        let fused_lm = !use_q4_cert && self.lmhead_fused_usable(m);
        self.flush_pending_gdn_commit()?;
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
            if fused_lm || use_q4_cert { 0 } else { m },
            Some(&QWEN4_DFLASH_TAP_LAYERS),
            self.tap_mode,
            true,
            self.compute_stream,
        );
        self.pager.defer_doorbell_finish = false;
        fwd_res?;
        self.pager.commit_watched_route(lane, pos0, anchor);

        let mut mapped_ids: Option<Vec<u32>> = None;
        if use_q4_cert {
            if !self.run_lmhead_q4_cert_greedy_argmax(self.sc.x_mixed, m)? {
                self.backend.argmax_rows_fast(
                    self.sc.argmax_ids,
                    self.sc.argmax_scratch,
                    self.sc.logits,
                    m,
                    self.cfg.vocab_size,
                    self.compute_stream,
                )?;
            }
            self.pager.flush_pending_doorbell(self.compute_stream)?;
        } else if fused_lm {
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
        let mut target_preds = [0u32; SUFFIX_MAX_SPEC_BLOCK];
        if let Some(ids) = mapped_ids {
            for i in 0..m {
                target_preds[i] = ids[i];
            }
        } else {
            let mut raw_ids = [0u8; SUFFIX_MAX_SPEC_BLOCK * 4];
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
        if self.lanes[lane].suffix.len() == pos0 {
            self.lanes[lane].suffix.push(anchor);
            if accepted_drafts > 0 {
                self.lanes[lane].suffix.extend(&drafts[..accepted_drafts]);
            }
        }
        if used_suffix {
            self.suffix_steps += 1;
            if used_suffix_template {
                self.suffix_template_steps += 1;
                self.suffix_template_cooldown[lane] = if accepted_drafts < 4 { 3 } else { 0 };
            } else {
                self.suffix_cooldown[lane] = if accepted_drafts < 4 { 2 } else { 0 };
            }
            self.suffix_drafted += n_draft as u64;
            self.suffix_accepted += accepted_drafts as u64;
        } else {
            self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
            if used_suffix_ext > 0 {
                let df_len = n_draft - used_suffix_ext;
                let ext_acc = accepted_drafts.saturating_sub(df_len);
                self.suffix_ext_steps += 1;
                self.suffix_ext_drafted += used_suffix_ext as u64;
                self.suffix_ext_accepted += ext_acc as u64;
            }
        }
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
        let verify_cap = self.sc.verify.as_ref().map_or(QWEN4_DFLASH_BLOCK, |v| v.max_verify_rows.min(SUFFIX_MAX_SPEC_BLOCK));
        let max_spec_draft = verify_cap
            .min(self.sc.max_rows)
            .min(self.lanes[lane].max_seq.saturating_sub(pos0 + 1))
            .saturating_sub(1);
        let use_suffix = suffix_spec_enabled() && max_spec_draft >= 5 && self.lanes[lane].suffix.len() == pos0;
        let mut sbuf = [0u32; SUFFIX_MAX_DRAFT];
        let mut used_suffix = false;
        let mut used_suffix_template = false;
        let mut used_suffix_ext = 0usize;
        let mut drafts: Vec<u32> = Vec::new();
        let mut q_dists: Vec<Vec<(u32, f32)>> = Vec::new();
        let t_draft = std::time::Instant::now();
        if use_suffix {
            if self.suffix_template_cooldown[lane] == 0 {
                let kt = self.lanes[lane].suffix.match_template_drafts(
                    anchor,
                    self.numeric_token_map.as_deref(),
                    5,
                    max_spec_draft,
                    &mut sbuf,
                );
                if kt >= 5 {
                    drafts = sbuf[..kt].to_vec();
                    q_dists = drafts.iter().map(|&tok| vec![(tok, 1.0f32)]).collect();
                    used_suffix = true;
                    used_suffix_template = true;
                }
            }
            if !used_suffix && self.suffix_cooldown[lane] == 0 {
                let ke = self.lanes[lane].suffix.match_drafts(
                    anchor,
                    6,
                    8,
                    max_spec_draft,
                    &mut sbuf,
                );
                if ke >= 8 {
                    drafts = sbuf[..ke].to_vec();
                    q_dists = drafts.iter().map(|&tok| vec![(tok, 1.0f32)]).collect();
                    used_suffix = true;
                }
            }
        }
        if !used_suffix {
            if self.suffix_template_cooldown[lane] > 0 {
                self.suffix_template_cooldown[lane] -= 1;
            }
            if self.suffix_cooldown[lane] > 0 {
                self.suffix_cooldown[lane] -= 1;
            }
            let (mut d, mut q, confs) = if draft_temp <= 1e-4 {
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
            let keep_df = self.draft_cum_keep_len(&confs);
            d.truncate(keep_df);
            q.truncate(keep_df);
            if use_suffix && !d.is_empty() && d.len() < max_spec_draft {
                let room = max_spec_draft - d.len();
                let mut tail = Vec::with_capacity(1 + d.len());
                tail.push(anchor);
                tail.extend_from_slice(&d);
                static PREF_SCAN_P: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                if *PREF_SCAN_P.get_or_init(|| std::env::var("SMALLTIDE_SUFFIX_PREFIX_SCAN").map_or(false, |v| v.trim() == "1")) {
                    let (keep_t, kx) = self.lanes[lane].suffix.match_after_tail_prefix(&tail, 6, 5, room, &mut sbuf);
                    if kx >= 5 {
                        let trunc = keep_t.saturating_sub(1);
                        d.truncate(trunc);
                        q.truncate(trunc);
                        let take_x = kx.min(max_spec_draft.saturating_sub(d.len()));
                        for &tok in &sbuf[..take_x] {
                            d.push(tok);
                            q.push(vec![(tok, 1.0f32)]);
                        }
                        used_suffix_ext = take_x;
                    }
                } else {
                    static SUF_TAIL_MK: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    static SUF_TAIL_MD: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
                    let t_mk = *SUF_TAIL_MK.get_or_init(|| {
                        std::env::var("SMALLTIDE_SUFFIX_TAIL_MIN_KEY").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(6)
                    });
                    let t_md = *SUF_TAIL_MD.get_or_init(|| {
                        std::env::var("SMALLTIDE_SUFFIX_TAIL_MIN_DRAFT").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(4)
                    });
                    let kx = self.lanes[lane].suffix.match_after_tail(&tail, t_mk, t_md, room, &mut sbuf);
                    if kx >= t_md {
                        for &tok in &sbuf[..kx] {
                            d.push(tok);
                            q.push(vec![(tok, 1.0f32)]);
                        }
                        used_suffix_ext = kx;
                    } else if self.suffix_template_cooldown[lane] == 0 {
                        let kxt = self.lanes[lane].suffix.match_template_after_tail(
                            &tail,
                            self.numeric_token_map.as_deref(),
                            t_md,
                            room,
                            &mut sbuf,
                        );
                        if kxt >= t_md {
                            for &tok in &sbuf[..kxt] {
                                d.push(tok);
                                q.push(vec![(tok, 1.0f32)]);
                            }
                            used_suffix_ext = kxt;
                            used_suffix_template = true;
                        }
                    }
                }
            }
            drafts = d;
            q_dists = q;
        }
        let n_draft = drafts.len();
        let m = n_draft + 1;
        self.ensure_kv_pages_for(lane, pos0 + m)?;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        let t_ver = std::time::Instant::now();
        static VER_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let vprof = *VER_PROF.get_or_init(|| std::env::var("SMALLTIDE_VER_PROF").map_or(false, |v| v.trim() == "1"));
        let mut block = Vec::with_capacity(m);
        block.push(anchor);
        block.extend_from_slice(&drafts);

        let filter_temp = if phase.has_phase_split() {
            phase.max_temp()
        } else {
            draft_temp
        };
        let margin = 20.0 * filter_temp;
        let q4_cert_forced = std::env::var("SMALLTIDE_LM_HEAD_Q4_CERT")
            .ok()
            .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"));
        let use_q4_cert = (q4_cert_forced || !self.backend.is_wide_discrete_gpu()) && self.q4_cert_usable(m);
        let tv0 = std::time::Instant::now();
        self.flush_pending_gdn_commit()?;
        let tv1 = std::time::Instant::now();

        const FILTER_CAP: usize = 256;
        let vocab = self.cfg.vocab_size;
        let fbuf = self.sc.logits_filter_buf;
        let row_max = fbuf.slice(0, m * 4);
        let scratch = fbuf.slice(m * 4, m * 32 * 4);
        let d2h_base = (m + m * 32) * 4;
        let counts = fbuf.slice(d2h_base, m * 4);
        let out_idx = fbuf.slice(d2h_base + m * 4, m * FILTER_CAP * 4);
        let out_val = fbuf.slice(d2h_base + m * 4 + m * FILTER_CAP * 4, m * FILTER_CAP * 4);

        // Wave 5A: Universal Fast-Path Graph Replay (bypasses 40-layer Rust loop in ~8us when graph is cached!)
        let want_ple = self.ple.is_some() && !self.cfg.ple_layer_indices.is_empty();
        let ple_nh = self.ple.as_ref().map_or(0, |s| s.meta.num_heads);
        let ple_hd = self.ple.as_ref().map_or(0, |s| s.meta.head_dim);
        let ple_rel_off = (m * 4).next_multiple_of(16);
        let gpu_slot_stride = (ple_rel_off + m * ple_nh.max(1) * 4).next_multiple_of(256);
        let can_fast_ver = self.pager.all_resident
            && !self.pager.watch_routes
            && !use_q4_cert
            && !self.kv_pool.bf16_mode
            && m <= 8
            && self.lanes[lane].image_rows.is_empty()
            && self.weights.embed_tokens_gpu.is_some()
            && (!want_ple || (self.weights.ple_gpu_table.is_some() && ple_hd == 128 && ple_nh <= 64))
            && gpu_slot_stride * 8 <= self.sc.pinned_ple.size_bytes
            && gpu_slot_stride <= self.sc.d_tok_ple_ids.size_bytes
            && std::env::var("SMALLTIDE_POS0_DEV").map_or(true, |v| v.trim() != "0")
            && std::env::var("SMALLTIDE_PIPE_GRAPH_SINGLE").map_or(true, |v| v.trim() != "1");
        let max_cg = (pos0 + m) / self.cfg.indexer_compress_ratio;
        let topk_on = max_cg > self.cfg.budget_groups();
        let n_eff_keys = if topk_on { self.cfg.indexer_budget + 3 } else { pos0 + m };
        let qsa_splits = if n_eff_keys >= 64 && self.cfg.num_attention_heads == 16 && self.cfg.num_key_value_heads == 2 {
            16.min(self.sc.max_splits)
        } else {
            1
        };
        let gx_bucket = if topk_on {
            (max_cg as u32).div_ceil(8).next_power_of_two().max(128).min((self.sc.max_groups as u32).div_ceil(8).max(1))
        } else {
            0
        };
        let gdn_ssm_id = self.lanes[lane].gdn.first().map_or(0u64, |g| g.ssm.id);
        let pt_id = self.lanes[lane].page_table_gpu.id;
        let ver_fast_key = 0x5645_5246_0000_0000u64
            ^ ((m as u64) << 56)
            ^ ((lane as u64) << 48)
            ^ ((qsa_splits as u64) << 40)
            ^ ((topk_on as u64) << 39)
            ^ ((gx_bucket as u64) << 24)
            ^ (margin.to_bits() as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ gdn_ssm_id.wrapping_mul(0xbf58_476d_1ce4_e5b9)
            ^ pt_id.wrapping_mul(0x94d0_49bb_1331_11eb)
            ^ (self.lanes[lane].rope_delta as u32 as u64);

        let mut fast_hit = false;
        if can_fast_ver {
            let mut real_toks = [0u32; 8];
            for (i, &t) in block.iter().enumerate() {
                real_toks[i] = if (t & 0xC000_0000) == 0xC000_0000 {
                    crate::vision::QWEN4_VIDEO_PAD
                } else if (t & 0x8000_0000) != 0 {
                    crate::vision::QWEN4_IMAGE_PAD
                } else {
                    t
                };
            }
            self.lanes[lane].ple.prev_tokens_snap = self.lanes[lane].ple.prev_tokens;
            let ring_slot = self.sc.tok_ple_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 7;
            let base_off = ring_slot * gpu_slot_stride;
            let gpu_upload_bytes = unsafe {
                let sl = &mut self.backend.pinned_as_mut_slice(self.sc.pinned_ple)?[base_off..base_off + gpu_slot_stride];
                std::ptr::copy_nonoverlapping(real_toks.as_ptr() as *const u8, sl.as_mut_ptr(), m * 4);
                if want_ple {
                    let store = self.ple.as_ref().unwrap();
                    let ple_u32 = std::slice::from_raw_parts_mut(sl.as_mut_ptr().add(ple_rel_off) as *mut u32, m * ple_nh);
                    store.meta.compute_ngram_ids_u32_into(&mut self.lanes[lane].ple.prev_tokens, &real_toks[..m], ple_u32);
                    ple_rel_off + m * ple_nh * 4
                } else {
                    m * 4
                }
            };
            let pos_off = ring_slot * 128;
            unsafe {
                let sl = self.backend.pinned_as_mut_slice(self.sc.pinned_batch_pos)?;
                sl[pos_off..pos_off + 4].copy_from_slice(&(pos0 as u32).to_le_bytes());
            }
            self.backend.memcpy_h2d_async(self.sc.d_tok_ple_ids, 0, self.sc.pinned_ple, base_off, gpu_upload_bytes, self.compute_stream)?;
            self.backend.memcpy_h2d_async(self.sc.d_batch_pos, 0, self.sc.pinned_batch_pos, pos_off, 4, self.compute_stream)?;
            if self.backend.try_replay_fast_graph(self.compute_stream, ver_fast_key)? {
                self.lanes[lane].pos = pos0 + m;
                self.pager.stats.vram_hits += (m * 8 * self.cfg.num_hidden_layers) as u64;
                fast_hit = true;
            } else {
                // Restore PLE state before falling through to full forward capture
                self.lanes[lane].ple.prev_tokens = self.lanes[lane].ple.prev_tokens_snap;
            }
        }
        let tv2;
        if !fast_hit {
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
                if use_q4_cert { 0 } else { m },
                Some(&QWEN4_DFLASH_TAP_LAYERS),
                self.tap_mode,
                true,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;
            tv2 = std::time::Instant::now();
            self.pager.commit_watched_route(lane, pos0, anchor);
            if use_q4_cert {
                self.run_lmhead_q4_cert_margin(self.sc.x_mixed, m, margin)?;
            }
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
            if can_fast_ver {
                self.backend.bind_fast_graph_key(self.compute_stream, ver_fast_key);
            }
            self.pager.flush_pending_doorbell(self.compute_stream)?;
        } else {
            tv2 = std::time::Instant::now();
        }
        let tv3 = std::time::Instant::now();
        let d2h_bytes = (m + 2 * m * FILTER_CAP) * 4;
        let mut raw_filter = [0u8; (SUFFIX_MAX_SPEC_BLOCK + 2 * SUFFIX_MAX_SPEC_BLOCK * FILTER_CAP) * 4];
        self.backend.memcpy_d2h_sync(
            &mut raw_filter[..d2h_bytes],
            fbuf.slice(d2h_base, d2h_bytes),
            0,
            self.compute_stream,
        )?;
        let tv4 = std::time::Instant::now();
        if vprof && self.spec_stats.steps % 40 == 10 {
            eprintln!(
                "[vprof] m={m} gdn_flush={:.3}ms fwd_rust={:.3}ms tail_rust={:.3}ms d2h_gpu_sync={:.3}ms | TOT={:.3}ms",
                (tv1 - tv0).as_secs_f64() * 1000.0,
                (tv2 - tv1).as_secs_f64() * 1000.0,
                (tv3 - tv2).as_secs_f64() * 1000.0,
                (tv4 - tv3).as_secs_f64() * 1000.0,
                (tv4 - t_ver).as_secs_f64() * 1000.0,
            );
        }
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
        if self.lanes[lane].suffix.len() == pos0 {
            self.lanes[lane].suffix.push(anchor);
            if accepted_drafts > 0 {
                self.lanes[lane].suffix.extend(&drafts[..accepted_drafts]);
            }
        }
        if used_suffix {
            self.suffix_steps += 1;
            if used_suffix_template {
                self.suffix_template_steps += 1;
                self.suffix_template_cooldown[lane] = if accepted_drafts < 4 { 3 } else { 0 };
            } else {
                self.suffix_cooldown[lane] = if accepted_drafts < 4 { 2 } else { 0 };
            }
            self.suffix_drafted += n_draft as u64;
            self.suffix_accepted += accepted_drafts as u64;
        } else {
            self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted_drafts as f64);
            if used_suffix_ext > 0 {
                let df_len = n_draft - used_suffix_ext;
                let ext_acc = accepted_drafts.saturating_sub(df_len);
                self.suffix_ext_steps += 1;
                self.suffix_ext_drafted += used_suffix_ext as u64;
                self.suffix_ext_accepted += ext_acc as u64;
            }
        }
        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = std::time::Instant::now();
        self.finalize_speculative_rollback_lane(lane, pos0, &block, keep)?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    /// Wave 5B: multi-lane batched greedy DFlash2 speculative decoding (`B = 2..=8`, `B * m <= 32`).
    /// Shares 100% of drafter weights, target dense weights, MoE experts, and Q4-cert head across lanes!
    pub fn speculative_step_greedy_batch(
        &mut self,
        lanes: &[usize],
        anchors: &[u32],
    ) -> Result<Vec<Vec<u32>>> {
        let bs = lanes.len();
        debug_assert!(bs >= 2 && bs <= 8 && anchors.len() == bs);
        static USE_RAGGED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_ragged = *USE_RAGGED.get_or_init(|| {
            std::env::var("SMALLTIDE_BATCH_SPEC_RAGGED").map_or(false, |v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
        });
        let mut draft_m = if use_ragged {
            match bs {
                2 => 8usize,
                3..=4 => 7usize, // n_draft = 6 (4 * 7 = 28 rows drafted)
                _ => 6usize,     // n_draft = 5 (8 * 6 = 48 rows drafted)
            }
        } else {
            Self::batch_spec_width_for_dtype(bs, self.pager.expert_dtype == smalltide_core::DType::FP8B128)
        };
        let mut n_draft_all = draft_m - 1;

        let mut pos0s = [0usize; 8];
        let mut max_pos = 0usize;
        for (b, &lane) in lanes.iter().enumerate() {
            let p = self.lanes[lane].pos;
            pos0s[b] = p;
            if p > max_pos {
                max_pos = p;
            }
        }
        // Wave 22C: Short-context (max_pos <= 2048) gate for bs >= 4: use M=5 (B=4 -> R=20, B=8 -> R=40),
        // keeping M=4 for max_pos > 2048 so long-context C4 stays fast. Explicit env vars still override.
        if !use_ragged && max_pos <= 2048 && bs >= 4 && draft_m == 4 {
            static HAS_M_B4_OVERRIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            static HAS_M_B8_OVERRIDE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let has_override = if bs <= 4 {
                *HAS_M_B4_OVERRIDE.get_or_init(|| std::env::var("SMALLTIDE_BATCH_SPEC_M_B4").is_ok())
            } else {
                *HAS_M_B8_OVERRIDE.get_or_init(|| std::env::var("SMALLTIDE_BATCH_SPEC_M_B8").is_ok())
            };
            if !has_override {
                draft_m = 5usize.min((48 / bs.max(1)).min(QWEN4_DFLASH_BLOCK));
                n_draft_all = draft_m - 1;
            }
        }
        let mut total_add_pages = 0usize;
        for (b, &lane) in lanes.iter().enumerate() {
            let need = (pos0s[b] + draft_m).div_ceil(QWEN4_KV_PAGE_POS);
            total_add_pages += need.saturating_sub(self.lanes[lane].pages.len());
        }
        if total_add_pages > self.kv_pool.free_page_count() {
            let deficit = total_add_pages - self.kv_pool.free_page_count();
            let _ = self.try_grow_elastic_kv(deficit)?;
        }

        // 1. Wave 12B-P0: Pre-DFlash2 suffix check (both ragged AND rectangular modes; skips GPU DFlash2 when ALL lanes hit!).
        let t_draft = std::time::Instant::now();
        static BATCH_SUF_EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let batch_suf_en = *BATCH_SUF_EN.get_or_init(|| {
            std::env::var("SMALLTIDE_BATCH_SUFFIX_COPY")
                .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
                .unwrap_or(true)
        });
        let suf_on = suffix_spec_enabled() && batch_suf_en && n_draft_all > 0;
        let mut pre_suf_hit = [0usize; 8];
        let mut pre_suf_key_len = [0usize; 8];
        let mut pre_suf_is_tmpl = [false; 8];
        let mut pre_suf_buf = [[0u32; SUFFIX_MAX_DRAFT]; 8];
        let mut all_pre_suf = suf_on;
        let mut suf_hits_3 = 0usize;
        if suf_on {
            let tmpl_min = n_draft_all.max(4);
            let tmpl_max = n_draft_all.max(8).min(SUFFIX_MAX_DRAFT);
            for b in 0..bs {
                let lane = lanes[b];
                if self.lanes[lane].suffix.len() != pos0s[b] {
                    all_pre_suf = false;
                    continue;
                }
                let mut kt = 0usize;
                if self.suffix_template_cooldown[lane] == 0 {
                    kt = self.lanes[lane].suffix.match_template_drafts(
                        anchors[b],
                        self.numeric_token_map.as_deref(),
                        tmpl_min,
                        tmpl_max,
                        &mut pre_suf_buf[b],
                    );
                }
                if kt >= n_draft_all && kt >= tmpl_min {
                    pre_suf_hit[b] = kt.min(n_draft_all);
                    pre_suf_is_tmpl[b] = true;
                    pre_suf_key_len[b] = 8;
                    if kt >= 3 { suf_hits_3 += 1; }
                } else if self.suffix_cooldown[lane] == 0 {
                    // min_key=6 (exact 1-hit), k=4..5 strictly 2-hit confirmed; max_draft=8 >= min_draft=4!
                    let (kh, kl) = self.lanes[lane].suffix.match_drafts_confirmed(
                        anchors[b],
                        6,
                        4,
                        8,
                        &mut pre_suf_buf[b],
                    );
                    if kh >= n_draft_all {
                        pre_suf_hit[b] = kh.min(n_draft_all);
                        pre_suf_key_len[b] = kl;
                        if kh >= 3 { suf_hits_3 += 1; }
                    } else {
                        all_pre_suf = false;
                    }
                } else {
                    all_pre_suf = false;
                }
            }
        } else {
            all_pre_suf = false;
        }
        // Wave 12B-P0 / Wave 25G: Context-Aware M_B4 (B=3..4 rectangular): drop to M=3 (R=12) at long context (>4096)
        // unless >=2 lanes have active copy runs, keeping M=5 at short context (<=2048) and M=4 at mid context!
        static CTX_M_B4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        static HAS_EXPLICIT_M_B4: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let ctx_m_b4 = *CTX_M_B4.get_or_init(|| {
            std::env::var("SMALLTIDE_CTX_AWARE_M_B4")
                .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
                .unwrap_or(true)
        });
        let explicit_m_b4 = *HAS_EXPLICIT_M_B4.get_or_init(|| std::env::var("SMALLTIDE_BATCH_SPEC_M_B4").is_ok());
        if !use_ragged && ctx_m_b4 && !explicit_m_b4 && (3..=4).contains(&bs) && draft_m == 4 {
            let max_pos = pos0s[..bs].iter().copied().max().unwrap_or(0);
            if max_pos > 4096 && suf_hits_3 < 2 {
                draft_m = 3;
                n_draft_all = 2;
                for b in 0..bs {
                    pre_suf_hit[b] = pre_suf_hit[b].min(n_draft_all);
                }
            }
        }
        let (mut drafts, confs) = if all_pre_suf {
            let mut d = vec![vec![0u32; n_draft_all]; bs];
            let mut c = vec![vec![1.0f32; n_draft_all]; bs];
            for b in 0..bs {
                let h = pre_suf_hit[b];
                d[b][..h].copy_from_slice(&pre_suf_buf[b][..h]);
                c[b].truncate(h);
                self.suffix_steps += 1;
                self.suffix_drafted += h as u64;
            }
            (d, c)
        } else {
            self.dflash2.as_mut().unwrap().draft_tokens_batch(
                lanes,
                &self.weights,
                anchors,
                &pos0s[..bs],
                draft_m,
                self.compute_stream,
            )?
        };
        // Wave 7B.3 / 11A.5.2: Prune each lane individually via DFlash2 cumulative confidence + suffix extension!
        let mut m_widths = [draft_m; 8];
        let mut row_offsets = [0usize; 8];
        if use_ragged {
            static RAGGED_MAX_SUM: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
            let max_sum = *RAGGED_MAX_SUM.get_or_init(|| {
                std::env::var("SMALLTIDE_BATCH_SPEC_RAGGED_MAX_SUM")
                    .ok()
                    .and_then(|v| v.trim().parse().ok())
                    .filter(|&v| v >= 4 && v <= 48)
                    .unwrap_or(32usize)
            });
            for b in 0..bs {
                let cap_b = n_draft_all.min(self.lanes[lanes[b]].max_seq.saturating_sub(pos0s[b] + 1));
                if pre_suf_hit[b] >= cap_b.max(1) && cap_b > 0 {
                    m_widths[b] = (1 + cap_b).min(draft_m);
                } else {
                    let kb = self.draft_cum_keep_len_bs(&confs[b], bs).clamp(1, cap_b.max(1));
                    m_widths[b] = (1 + kb).min(draft_m);
                }
            }
            // Post-DFlash2 prefix-scan suffix extension for lanes with room < draft_m - 1.
            if suf_on && !all_pre_suf {
                let mut sbuf = [0u32; SUFFIX_MAX_DRAFT];
                for b in 0..bs {
                    let lane = lanes[b];
                    if pre_suf_hit[b] > 0 || self.lanes[lane].suffix.len() != pos0s[b] {
                        continue;
                    }
                    let cur_nd = m_widths[b] - 1;
                    let cap_b = n_draft_all.min(self.lanes[lane].max_seq.saturating_sub(pos0s[b] + 1));
                    if cur_nd < cap_b {
                        let room = cap_b - cur_nd;
                        let mut tail = Vec::with_capacity(1 + cur_nd);
                        tail.push(anchors[b]);
                        tail.extend_from_slice(&drafts[b][..cur_nd]);
                        let (keep_t, kx) = self.lanes[lane].suffix.match_after_tail_prefix(&tail, 6, 4, room, &mut sbuf);
                        if kx >= 4 {
                            let base_nd = keep_t.saturating_sub(1);
                            let take_x = kx.min(cap_b.saturating_sub(base_nd));
                            for i in 0..take_x {
                                drafts[b][base_nd + i] = sbuf[i];
                            }
                            m_widths[b] = (1 + base_nd + take_x).min(draft_m);
                            self.suffix_ext_steps += 1;
                            self.suffix_ext_drafted += take_x as u64;
                        }
                    }
                }
            }
            // Enforce sum_b m_b <= max_sum by trimming the widest lanes first.
            let mut sum_m: usize = m_widths[..bs].iter().sum();
            while sum_m > max_sum {
                let mut best_b = 0usize;
                for b in 1..bs {
                    if m_widths[b] > m_widths[best_b] {
                        best_b = b;
                    }
                }
                if m_widths[best_b] <= 2 {
                    break;
                }
                m_widths[best_b] -= 1;
                sum_m -= 1;
            }
        }
        let mut suf_used_lane = [false; 8];
        let mut suf_used_tmpl = [false; 8];
        if all_pre_suf {
            for b in 0..bs {
                suf_used_lane[b] = true;
                suf_used_tmpl[b] = pre_suf_is_tmpl[b];
            }
        } else if suf_on {
            // Wave 12B-P0: Slot-level rectangular hybrid fill (never clobber high-conf DFlash2 tokens!).
            let mut sbuf = [0u32; SUFFIX_MAX_DRAFT];
            for b in 0..bs {
                let lane = lanes[b];
                let nd_b = m_widths[b] - 1;
                if nd_b == 0 {
                    continue;
                }
                let conf0 = confs[b].first().copied().unwrap_or(0.0);
                if pre_suf_hit[b] >= nd_b && (pre_suf_key_len[b] >= 8 || pre_suf_is_tmpl[b] || conf0 < 0.85) {
                    drafts[b][..nd_b].copy_from_slice(&pre_suf_buf[b][..nd_b]);
                    self.suffix_steps += 1;
                    self.suffix_drafted += nd_b as u64;
                    suf_used_lane[b] = true;
                    suf_used_tmpl[b] = pre_suf_is_tmpl[b];
                    continue;
                }
                if !use_ragged && self.lanes[lane].suffix.len() == pos0s[b] {
                    // Keep high-confidence DFlash2 prefix (conf >= 0.55 & cum >= 0.35), fill remainder via suffix!
                    let mut k_df = 0usize;
                    let mut prod = 1.0f32;
                    for j in 0..nd_b.min(confs[b].len()) {
                        let c = confs[b][j];
                        if c < 0.55 {
                            break;
                        }
                        prod *= c;
                        if prod < 0.35 {
                            break;
                        }
                        k_df = j + 1;
                    }
                    if k_df < nd_b && k_df >= 1 {
                        let mut tail = Vec::with_capacity(1 + k_df);
                        tail.push(anchors[b]);
                        tail.extend_from_slice(&drafts[b][..k_df]);
                        // CRITICAL: max_draft=8 >= min_draft=4 so match_after_tail_prefix never rejects!
                        let (keep_t, kx) = self.lanes[lane].suffix.match_after_tail_prefix(&tail, 6, 4, 8, &mut sbuf);
                        if kx >= 4 {
                            let base_nd = keep_t.saturating_sub(1);
                            let allow_overwrite = base_nd >= k_df || confs[b].get(base_nd).copied().unwrap_or(0.0) < 0.85;
                            let take_x = kx.min(nd_b.saturating_sub(base_nd));
                            if allow_overwrite && take_x > 0 && base_nd < nd_b {
                                for r in 0..take_x {
                                    drafts[b][base_nd + r] = sbuf[r];
                                }
                                self.suffix_ext_steps += 1;
                                self.suffix_ext_drafted += take_x as u64;
                                suf_used_lane[b] = true;
                            }
                        }
                    }
                }
            }
        }
        let mut raw_sum = 0usize;
        let mut max_m = 0usize;
        for b in 0..bs {
            row_offsets[b] = raw_sum;
            raw_sum += m_widths[b];
            if m_widths[b] > max_m {
                max_m = m_widths[b];
            }
        }
        let is_ragged = (0..bs).any(|b| m_widths[b] != max_m);
        let total_rows = if is_ragged {
            match raw_sum {
                0..=8 => 8,
                9..=12 => 12,
                13..=16 => 16,
                17..=20 => 20,
                21..=24 => 24,
                25..=32 => 32,
                33..=40 => 40,
                _ => 48,
            }
        } else {
            bs * max_m
        };
        let m = max_m;
        self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

        // 2. Build verify blocks [anchor_b, drafts_b...] for all B lanes.
        let t_ver = std::time::Instant::now();
        let mut flat_blocks = [[0u32; QWEN4_DFLASH_BLOCK]; 8];
        for b in 0..bs {
            flat_blocks[b][0] = anchors[b];
            for r in 0..(m_widths[b] - 1) {
                flat_blocks[b][1 + r] = drafts[b][r];
            }
        }
        let mut batch_slices: Vec<(usize, &[u32])> = Vec::with_capacity(bs);
        for b in 0..bs {
            batch_slices.push((lanes[b], &flat_blocks[b][..m_widths[b]]));
        }

        let use_q4_cert = self.q4_cert_usable(total_rows);
        let mut cur_lanes_packed = 0u64;
        for (b, &ln) in lanes.iter().enumerate() {
            cur_lanes_packed |= ((ln as u64) & 0xFFu64) << (b * 8);
        }
        // Wave S2A: `RB_DEV_GRAPH` causes ~5% intermittent width=4 rollback corruption; keep host-launched
        // rollback on Strict BF16 KV (160/160 exact & +20 tok/s faster at C4/C8), leaving NVFP4 untouched.
        let can_lazy_gdn = self.backend.supports_qwen4_gdn_lazy_commit()
            && !self.kv_pool.bf16_mode
            && self.lanes.len() <= 8
            && bs <= 8
            && self.lanes[lanes[0]].gdn.len() == 30
            && self.lanes[lanes[0]].qsa.len() == 10
            && self.sc.verify.as_ref().map_or(false, |v| v.max_verify_lanes >= bs && v.gdn_verify_qkv_prev.len() == 30);
        self.join_pending_rollback()?;
        let lazy_prev = if self.gdn_lazy_pending.load(Ordering::Acquire) {
            let p_bi = self.gdn_lazy_buf_idx.load(Ordering::Acquire);
            let p_bs = self.gdn_lazy_bs.load(Ordering::Acquire);
            let p_lanes = self.gdn_lazy_lanes_packed.load(Ordering::Acquire);
            if can_lazy_gdn && p_bs == bs && p_lanes == cur_lanes_packed {
                if let (Some(td), Some(pp_d)) = (
                    self.rb_table_dev,
                    if p_bi == 0 { self.rb_params_dev } else { self.rb_params_dev_alt },
                ) {
                    Some(Qwen4GdnLazyPrev {
                        rb_table: td,
                        prev_prm: pp_d,
                        prev_buf_idx: p_bi,
                    })
                } else {
                    self.flush_pending_gdn_commit()?;
                    None
                }
            } else {
                self.flush_pending_gdn_commit()?;
                None
            }
        } else {
            None
        };
        let cur_buf_idx = if can_lazy_gdn { self.gdn_cur_buf_idx } else { 0 };
        qwen4_forward_verify_batch_ex(
            &*self.backend,
            &self.cfg,
            &self.weights,
            self.ple.as_ref(),
            &mut self.pager,
            &mut self.kv_pool,
            &mut self.lanes,
            &self.sc,
            &batch_slices,
            m,
            Some(&QWEN4_DFLASH_TAP_LAYERS),
            self.tap_mode,
            !use_q4_cert,
            cur_buf_idx,
            lazy_prev,
            self.compute_stream,
        )?;
        if lazy_prev.is_some() {
            self.gdn_lazy_pending.store(false, Ordering::Release);
        }
        let q4_direct_done = if use_q4_cert {
            self.run_lmhead_q4_cert_greedy_argmax(self.sc.x_mixed, total_rows)?
        } else {
            false
        };
        if !q4_direct_done {
            self.backend.argmax_rows_fast(
                self.sc.argmax_ids,
                self.sc.argmax_scratch,
                self.sc.logits,
                total_rows,
                self.cfg.vocab_size,
                self.compute_stream,
            )?;
        }
        let mut raw_ids = [0u8; 64 * 4];
        self.backend.memcpy_d2h_sync(
            &mut raw_ids[..total_rows * 4],
            self.sc.argmax_ids.slice(0, total_rows * 4),
            0,
            self.compute_stream,
        )?;
        self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

        // 3. Per-lane greedy accept/reject!
        let mut all_emitted = Vec::with_capacity(bs);
        let mut keeps = [0usize; 8];
        for b in 0..bs {
            let base = row_offsets[b];
            let nd_b = m_widths[b] - 1;
            let mut accepted = 0usize;
            let mut emitted = Vec::with_capacity(m_widths[b]);
            for r in 0..nd_b {
                let off = (base + r) * 4;
                let pred = u32::from_le_bytes(raw_ids[off..off + 4].try_into().unwrap());
                emitted.push(pred);
                if pred == drafts[b][r] {
                    accepted += 1;
                } else {
                    break;
                }
            }
            if accepted == nd_b {
                let off = (base + nd_b) * 4;
                let pred = u32::from_le_bytes(raw_ids[off..off + 4].try_into().unwrap());
                emitted.push(pred);
            }
            keeps[b] = 1 + accepted;
            let lane_b = lanes[b];
            if suf_used_lane[b] {
                if suf_used_tmpl[b] {
                    self.suffix_template_cooldown[lane_b] = if accepted == 0 { 3 } else { 0 };
                } else {
                    self.suffix_cooldown[lane_b] = if accepted == 0 { 2 } else { 0 };
                }
            } else {
                if self.suffix_template_cooldown[lane_b] > 0 {
                    self.suffix_template_cooldown[lane_b] -= 1;
                }
                if self.suffix_cooldown[lane_b] > 0 {
                    self.suffix_cooldown[lane_b] -= 1;
                }
            }
            if self.lanes[lane_b].suffix.len() == pos0s[b] {
                self.lanes[lane_b].suffix.push(anchors[b]);
                if accepted > 0 {
                    self.lanes[lane_b].suffix.extend(&drafts[b][..accepted]);
                }
            }
            self.dflash_al_ema = 0.85 * self.dflash_al_ema + 0.15 * (accepted as f64);
            self.spec_stats.steps += 1;
            self.spec_stats.drafted += nd_b as u64;
            self.spec_stats.accepted += accepted as u64;
            all_emitted.push(emitted);
        }

        // 4. CPU metadata update for rolled-back lanes (prev_tokens & pos).
        let t_rb = std::time::Instant::now();
        for b in 0..bs {
            let lane = lanes[b];
            let keep = keeps[b];
            let mb = m_widths[b];
            if keep != mb {
                let st = &mut self.lanes[lane];
                let mut prev = st.ple.prev_tokens_snap;
                for &tok in &flat_blocks[b][..keep] {
                    prev[0] = prev[1];
                    prev[1] = tok;
                }
                st.ple.prev_tokens = prev;
                st.pos = pos0s[b] + keep;
            }
        }

        // 5. Commit accepted DFlash2 tap rows FIRST (unblocked!) on high-priority compute_stream!
        if let Some(ref mut df) = self.dflash2 {
            self.backend.tag_auto_graph(
                self.compute_stream,
                0x4446_43B0_0000_0000u64 ^ ((bs as u64) << 44) ^ ((total_rows as u64) << 36) ^ ((m as u64) << 32) ^ ((is_ragged as u64) << 48),
            );
            if is_ragged {
                df.commit_context_batch_ragged(
                    lanes,
                    &self.sc.dflash_taps,
                    &pos0s[..bs],
                    &keeps[..bs],
                    m,
                    total_rows,
                    self.sc.d_batch_pos,
                    self.compute_stream,
                )?;
            } else {
                df.commit_context_batch(
                    lanes,
                    &self.sc.dflash_taps,
                    &pos0s[..bs],
                    &keeps[..bs],
                    m,
                    self.compute_stream,
                )?;
            }
            self.backend.record_event(self.dflash_commit_ev, self.compute_stream)?;
            for &lane in lanes.iter() {
                self.dflash_ctx_pos[lane] = self.lanes[lane].pos;
            }
        } else {
            self.backend.record_event(self.dflash_commit_ev, self.compute_stream)?;
        }

        // 6. Wave 11A.3: Static 1-graph device-indexed rollback on low-priority rollback_stream,
        // waiting on dflash_commit_ev so DFlash2 L0 never stalls!
        let n_gdn = self.lanes[lanes[0]].gdn.len();
        let n_qsa = self.lanes[lanes[0]].qsa.len();
        let can_dev_rb = self.backend.supports_qwen4_rollback_dev()
            && !self.kv_pool.bf16_mode
            && self.lanes.len() <= 8
            && bs <= 8
            && n_gdn == 30
            && n_qsa == 10
            && self.sc.verify.as_ref().map_or(false, |v| v.max_verify_lanes >= bs);
        let rb_stream = self.rollback_stream;
        self.backend.stream_wait_event(rb_stream, self.dflash_commit_ev)?;
        if can_dev_rb {
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct RbTableC {
                ple_conv: [u64; 8],
                gdn_conv: [[u64; 30]; 8],
                gdn_ssm: [[u64; 30]; 8],
                qsa_ik_comp: [[u64; 10]; 8],
                qsa_ik_tail: [[u64; 10]; 8],
                ple_hist: [u64; 8],
                gdn_conv_hist: [[u64; 30]; 8],
                ik_tail_snap: [[u64; 10]; 8],
                gdn_verify_qkv: [u64; 30],
                gdn_verify_beta: [u64; 30],
                gdn_verify_g: [u64; 30],
                qsa_idx_qk: [u64; 10],
                qsa_k_ln: [u64; 10],
                gdn_verify_qkv_prev: [u64; 30],
                gdn_verify_beta_prev: [u64; 30],
                gdn_verify_g_prev: [u64; 30],
            }
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct RbParamsC {
                lanes: [u32; 8],
                rope_deltas: [i32; 8],
                pos0s: [u32; 8],
                roffs: [u32; 8],
                mws: [u32; 8],
                keeps: [u32; 8],
            }
            if self.rb_table_dev.is_none() {
                let mut tbl = Box::new(RbTableC {
                    ple_conv: [0; 8],
                    gdn_conv: [[0; 30]; 8],
                    gdn_ssm: [[0; 30]; 8],
                    qsa_ik_comp: [[0; 10]; 8],
                    qsa_ik_tail: [[0; 10]; 8],
                    ple_hist: [0; 8],
                    gdn_conv_hist: [[0; 30]; 8],
                    ik_tail_snap: [[0; 10]; 8],
                    gdn_verify_qkv: [0; 30],
                    gdn_verify_beta: [0; 30],
                    gdn_verify_g: [0; 30],
                    qsa_idx_qk: [0; 10],
                    qsa_k_ln: [0; 10],
                    gdn_verify_qkv_prev: [0; 30],
                    gdn_verify_beta_prev: [0; 30],
                    gdn_verify_g_prev: [0; 30],
                });
                let v = self.sc.verify.as_ref().unwrap();
                for li in 0..self.lanes.len().min(8) {
                    let st = &self.lanes[li];
                    tbl.ple_conv[li] = self.backend.device_addr(st.ple.conv)?;
                    for gi in 0..30 {
                        tbl.gdn_conv[li][gi] = self.backend.device_addr(st.gdn[gi].conv)?;
                        tbl.gdn_ssm[li][gi] = self.backend.device_addr(st.gdn[gi].ssm)?;
                    }
                    for qi in 0..10 {
                        tbl.qsa_ik_comp[li][qi] = self.backend.device_addr(st.qsa[qi].ik_comp)?;
                        tbl.qsa_ik_tail[li][qi] = self.backend.device_addr(st.qsa[qi].ik_tail)?;
                    }
                }
                for slot in 0..v.max_verify_lanes.min(8) {
                    tbl.ple_hist[slot] = self.backend.device_addr(v.ple_hist(slot))?;
                    for gi in 0..30 {
                        tbl.gdn_conv_hist[slot][gi] = self.backend.device_addr(v.conv_hist(slot, gi))?;
                    }
                    for qi in 0..10 {
                        tbl.ik_tail_snap[slot][qi] = self.backend.device_addr(v.ik_tail_snap(slot, qi))?;
                    }
                }
                for gi in 0..30 {
                    tbl.gdn_verify_qkv[gi] = self.backend.device_addr(v.gdn_verify_qkv[gi])?;
                    tbl.gdn_verify_beta[gi] = self.backend.device_addr(v.gdn_verify_beta[gi])?;
                    tbl.gdn_verify_g[gi] = self.backend.device_addr(v.gdn_verify_g[gi])?;
                    if gi < v.gdn_verify_qkv_prev.len() {
                        tbl.gdn_verify_qkv_prev[gi] = self.backend.device_addr(v.gdn_verify_qkv_prev[gi])?;
                        tbl.gdn_verify_beta_prev[gi] = self.backend.device_addr(v.gdn_verify_beta_prev[gi])?;
                        tbl.gdn_verify_g_prev[gi] = self.backend.device_addr(v.gdn_verify_g_prev[gi])?;
                    }
                }
                let mut qi = 0usize;
                for lw in &self.weights.layers {
                    if let crate::weights::Qwen4AttnWeights::Qsa(ref qw) = lw.attn {
                        if qi < 10 {
                            tbl.qsa_idx_qk[qi] = self.backend.device_addr(v.qsa_verify_idx_qk[qi])?;
                            tbl.qsa_k_ln[qi] = self.backend.device_addr(qw.index_k_ln)?;
                            qi += 1;
                        }
                    }
                }
                let t_bytes = std::mem::size_of::<RbTableC>();
                let p_bytes = std::mem::size_of::<RbParamsC>();
                let td = self.backend.alloc_device(t_bytes)?;
                let pd = self.backend.alloc_device(p_bytes)?;
                let pp = self.backend.alloc_pinned(p_bytes)?;
                let pd_alt = self.backend.alloc_device(p_bytes)?;
                let pp_alt = self.backend.alloc_pinned(p_bytes)?;
                let t_pin = self.backend.alloc_pinned(t_bytes)?;
                unsafe {
                    let src = std::slice::from_raw_parts(&*tbl as *const RbTableC as *const u8, t_bytes);
                    self.backend.pinned_as_mut_slice(t_pin)?[..t_bytes].copy_from_slice(src);
                }
                self.backend.memcpy_h2d_async(td, 0, t_pin, 0, t_bytes, rb_stream)?;
                self.backend.sync_stream(rb_stream)?;
                let _ = self.backend.free_pinned(t_pin);
                self.rb_table_dev = Some(td);
                self.rb_params_dev = Some(pd);
                self.rb_params_pinned = Some(pp);
                self.rb_params_dev_alt = Some(pd_alt);
                self.rb_params_pinned_alt = Some(pp_alt);
            }
            let td = self.rb_table_dev.unwrap();
            let (pd, pp) = if cur_buf_idx == 0 {
                (self.rb_params_dev.unwrap(), self.rb_params_pinned.unwrap())
            } else {
                (self.rb_params_dev_alt.unwrap(), self.rb_params_pinned_alt.unwrap())
            };
            let mut prm = RbParamsC {
                lanes: [0; 8], rope_deltas: [0; 8], pos0s: [0; 8], roffs: [0; 8], mws: [0; 8], keeps: [0; 8],
            };
            for b in 0..bs {
                prm.lanes[b] = lanes[b] as u32;
                prm.rope_deltas[b] = self.lanes[lanes[b]].rope_delta;
                prm.pos0s[b] = pos0s[b] as u32;
                prm.roffs[b] = row_offsets[b] as u32;
                prm.mws[b] = m_widths[b] as u32;
                prm.keeps[b] = keeps[b] as u32;
            }
            let p_bytes = std::mem::size_of::<RbParamsC>();
            unsafe {
                let src = std::slice::from_raw_parts(&prm as *const RbParamsC as *const u8, p_bytes);
                self.backend.pinned_as_mut_slice(pp)?[..p_bytes].copy_from_slice(src);
            }
            self.backend.memcpy_h2d_async(pd, 0, pp, 0, p_bytes, rb_stream)?;
            let gdn_row_f4 = self.cfg.gdn_conv_dim() / 4;
            let gdn_conv_f4 = (self.cfg.linear_conv_kernel_dim - 1) * gdn_row_f4;
            let ple_row_f4 = self.cfg.hc_hidden_size() / 4;
            let ple_conv_f4 = self.lanes[lanes[0]].ple.conv.size_bytes / 16;
            if can_lazy_gdn {
                self.backend.tag_auto_graph(
                    rb_stream,
                    0x5157_5242_B5EC_0000u64 ^ (bs as u64) ^ ((cur_buf_idx as u64) << 16) ^ (1u64 << 20),
                );
                self.backend.qwen4_rollback_batch_dev_no_gdn(
                    td,
                    pd,
                    bs,
                    gdn_conv_f4,
                    gdn_row_f4,
                    ple_conv_f4,
                    ple_row_f4,
                    self.cfg.linear_num_key_heads,
                    self.cfg.linear_num_value_heads,
                    self.cfg.rope_theta,
                    self.cfg.rms_norm_eps,
                    rb_stream,
                )?;
                self.gdn_lazy_buf_idx.store(cur_buf_idx, Ordering::Release);
                self.gdn_lazy_bs.store(bs, Ordering::Release);
                self.gdn_lazy_lanes_packed.store(cur_lanes_packed, Ordering::Release);
                self.gdn_lazy_pending.store(true, Ordering::Release);
                self.gdn_cur_buf_idx ^= 1;
            } else {
                self.backend.tag_auto_graph(rb_stream, 0x5157_5242_B5EC_0000u64 ^ (bs as u64));
                self.backend.qwen4_rollback_batch_dev(
                    td,
                    pd,
                    bs,
                    gdn_conv_f4,
                    gdn_row_f4,
                    ple_conv_f4,
                    ple_row_f4,
                    self.cfg.linear_num_key_heads,
                    self.cfg.linear_num_value_heads,
                    self.cfg.rope_theta,
                    self.cfg.rms_norm_eps,
                    rb_stream,
                )?;
            }
            self.backend.record_event(self.rollback_done_ev, rb_stream)?;
            self.rollback_pending.store(true, Ordering::Release);
        } else {
            let mut sig = 0u64;
            for b in 0..bs {
                sig ^= (keeps[b] as u64) << (b * 4);
                sig ^= ((lanes[b] as u64) & 0xFu64) << (32 + b * 4);
            }
            self.backend.tag_auto_graph(rb_stream, 0x5157_5242_B5EC_0000u64 ^ sig);
            let gdn_conv_row_bytes = self.cfg.gdn_conv_dim() * 4;
            let gdn_conv_bytes = (self.cfg.linear_conv_kernel_dim - 1) * gdn_conv_row_bytes;
            let ple_row_bytes = self.cfg.hc_hidden_size() * 4;
            let mut all_gdn_rb: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, usize)> = Vec::new();
            let mut all_copies: Vec<(DeviceBuf, DeviceBuf, usize)> = Vec::new();
            let mut rb_lanes: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
            for b in 0..bs {
                let lane = lanes[b];
                let keep = keeps[b];
                let mb = m_widths[b];
                let ro = row_offsets[b];
                let qkv_off = ro * self.cfg.gdn_conv_dim() * 4;
                let bg_off = ro * self.cfg.linear_num_value_heads * 4;
                let st = &self.lanes[lane];
                let v = self.sc.verify.as_ref().unwrap();
                if keep == mb {
                    for (gi, g) in st.gdn.iter().enumerate() {
                        all_gdn_rb.push((
                            g.ssm,
                            v.gdn_verify_qkv[gi].slice(qkv_off, mb * self.cfg.gdn_conv_dim() * 4),
                            v.gdn_verify_beta[gi].slice(bg_off, mb * self.cfg.linear_num_value_heads * 4),
                            v.gdn_verify_g[gi].slice(bg_off, mb * self.cfg.linear_num_value_heads * 4),
                            keep,
                        ));
                    }
                } else {
                    let ple_bytes = st.ple.conv.size_bytes;
                    all_copies.push((st.ple.conv, v.ple_hist(b).slice(keep * ple_row_bytes, ple_bytes), ple_bytes / 4));
                    for (gi, g) in st.gdn.iter().enumerate() {
                        all_copies.push((
                            g.conv,
                            v.conv_hist(b, gi).slice(keep * gdn_conv_row_bytes, gdn_conv_bytes),
                            gdn_conv_bytes / 4,
                        ));
                        all_gdn_rb.push((
                            g.ssm,
                            v.gdn_verify_qkv[gi].slice(qkv_off, mb * self.cfg.gdn_conv_dim() * 4),
                            v.gdn_verify_beta[gi].slice(bg_off, mb * self.cfg.linear_num_value_heads * 4),
                            v.gdn_verify_g[gi].slice(bg_off, mb * self.cfg.linear_num_value_heads * 4),
                            keep,
                        ));
                    }
                    for (qi, qs) in st.qsa.iter().enumerate() {
                        all_copies.push((qs.ik_tail, v.ik_tail_snap(b, qi), qs.ik_tail.size_bytes / 4));
                    }
                    rb_lanes.push((b, lane, keep, mb, ro));
                }
            }
            if !all_copies.is_empty() {
                self.backend.vec_copy_batch(&all_copies, rb_stream)?;
            }
            for (b, lane, keep, mb, ro) in rb_lanes {
                let v = self.sc.verify.as_ref().unwrap();
                let st = &self.lanes[lane];
                let mut qi = 0usize;
                let idx_qk_row_bytes = (self.cfg.indexer_n_heads + self.cfg.indexer_kv_heads) * self.cfg.indexer_head_dim * 4;
                for lw in &self.weights.layers {
                    if let crate::weights::Qwen4AttnWeights::Qsa(ref qw) = lw.attn {
                        let qs = &st.qsa[qi];
                        self.backend.qwen4_qsa_indexer(
                            self.sc.qsa_iq,
                            self.sc.qsa_scores,
                            self.sc.qsa_topk,
                            qs.ik_comp,
                            qs.ik_tail,
                            v.qsa_verify_idx_qk[qi].slice(ro * idx_qk_row_bytes, mb * idx_qk_row_bytes),
                            qw.index_q_ln,
                            qw.index_k_ln,
                            pos0s[b],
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
            }
            if !all_gdn_rb.is_empty() {
                self.backend.qwen4_gdn_recurrent_rollback_lanes(
                    self.sc.gdn_out,
                    &all_gdn_rb,
                    self.cfg.linear_num_key_heads,
                    self.cfg.linear_num_value_heads,
                    rb_stream,
                )?;
            }
            self.backend.record_event(self.rollback_done_ev, rb_stream)?;
            self.rollback_pending.store(true, Ordering::Release);
        }
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        static W5B_PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        if *W5B_PROF.get_or_init(|| std::env::var("SMALLTIDE_W5B_PROF").map_or(false, |v| v.trim() == "1")) {
            static BSTEP: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            static LAST_LANE_STEPS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let ls = self.spec_stats.steps;
            let prev_ls = LAST_LANE_STEPS.swap(ls, std::sync::atomic::Ordering::Relaxed);
            if ls <= prev_ls { BSTEP.store(0, std::sync::atomic::Ordering::Relaxed); }
            let bstep = BSTEP.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            if bstep % 25 == 0 {
                let st = &self.spec_stats;
                let sc = bstep.max(1) as f64;
                let d_ms = st.draft_ms / sc;
                let v_ms = st.verify_ms / sc;
                let r_ms = st.rollback_ms / sc;
                let ple_ms = self.ple.as_ref().map(|p| p.take_io_ms()).unwrap_or(0.0) / 25.0;
                let g = self.backend.auto_graph_stats();
                eprintln!(
                    "[w5b-prof] bstep={bstep} B={bs} m={m} draft={d_ms:.2}ms ver={v_ms:.2}ms rb={r_ms:.2}ms tot={:.2}ms ple={ple_ms:.2}ms/st | graph={g:?}",
                    d_ms + v_ms + r_ms
                );
            }
        }
        Ok(all_emitted)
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
            if self.lanes[r.lane].suffix.len() == pos0[i] {
                self.lanes[r.lane].suffix.push(r.token);
            }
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

        let all_greedy_unpen = reqs
            .iter()
            .all(|r| r.temperature <= 1e-4 && (r.repetition_penalty - 1.0).abs() <= 1e-4);
        let use_q4_cert = all_greedy_unpen && self.q4_cert_usable(n);
        self.flush_pending_gdn_commit()?;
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
            !use_q4_cert,
            self.compute_stream,
        )?;
        if use_q4_cert {
            self.run_lmhead_q4_cert_greedy(self.sc.x_mixed, n)?;
        }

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
        self.flush_pending_gdn_commit()?;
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
        self.flush_pending_gdn_commit()?;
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
                0x4446_4354_0000_0000u64 | (keep as u64),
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
        let _ = self.flush_pending_gdn_commit();
        let _ = self.backend.sync_stream(self.rollback_stream);
        let _ = self.backend.destroy_event(self.rollback_fork_ev);
        let _ = self.backend.destroy_event(self.rollback_done_ev);
        let _ = self.backend.destroy_event(self.dflash_commit_ev);
        if let Some(b) = self.rb_table_dev.take() { let _ = self.backend.free_device(b); }
        if let Some(b) = self.rb_params_dev.take() { let _ = self.backend.free_device(b); }
        if let Some(p) = self.rb_params_pinned.take() { let _ = self.backend.free_pinned(p); }
        if let Some(b) = self.rb_params_dev_alt.take() { let _ = self.backend.free_device(b); }
        if let Some(p) = self.rb_params_pinned_alt.take() { let _ = self.backend.free_pinned(p); }
    }
}

// Sampling, phase-aware speculative verification, and KV pool sizing now live in
// `smalltide_tide::sampling` and are re-exported at the top of this module.
