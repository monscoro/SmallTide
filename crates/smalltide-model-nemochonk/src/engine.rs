//! Complete end-to-end Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) inference engine:
//! - 3-Tier TideLM MXFP4 Adaptive Expert Paging (`VRAM -> Pinned/Pageable RAM -> NVMe Direct I/O`)
//!   with self-warming NVMe -> Tier-1 RAM LRU admission & Mapped Doorbell 768-dim CPU overlap
//! - Elastic Paged FP8 KV + FP16 DSA Indexer Pool (`6.82 KiB/token` across all 9 DSA layers)
//! - Built-in 1-Layer Multi-Token Prediction (`mtp_layers.0`, `depth = 0..=3`) lossless Leviathan
//!   speculative decoding (greedy fused `qwen4_lmhead_argmax` + phase-aware `min_p` stochastic)
//! - True `c=2..8` hardware-batched multi-lane concurrent decode + Host-RAM prefix/KV snapshots
//! - Live OS VRAM-pressure hysteresis (`DXGI` on Windows WDDM / `amdgpu` sysfs on Linux)

use crate::config::{NemoChonkConfig, NemoChonkDsaSharing};
use crate::forward::{
    nemochonk_commit_or_rollback_verify, nemochonk_forward_decode_batch, nemochonk_forward_rows,
    nemochonk_forward_rows_preloaded_emb, nemochonk_forward_super_chunk, SuperPrefillWorkspace,
};
use crate::mtp::{
    mtp_confidence, nemochonk_mtp_draft_greedy, nemochonk_mtp_draft_greedy_zero_sync,
    nemochonk_mtp_draft_sampled, nemochonk_mtp_draft_sampled_zero_sync, nemochonk_mtp_kv_sync_rows,
};
use crate::packer::NEMOCHONK_STIDE_FILENAME;
use crate::state::{
    NemoChonkIkPool, NemoChonkKvSnapshot, NemoChonkPrefixCheckpoint, NemoChonkScratch,
    NemoChonkSeqState, NC_VERIFY_MAX_ROWS,
};
use crate::weights::{DensePrecision, NemoChonkDenseWeights, NemoChonkLinearWeight};
use smalltide_core::{ComputeBackend, DType, QueueKind, Result, SmallTideError, Stream};
use smalltide_io::stide_pack::ExpertSlabLayout;
use smalltide_tide::cpu_moe::DoorbellGeometry;
use smalltide_tide::expert_map::ExpertMap;
use smalltide_tide::fp8_kv_pool::{Fp8KvPool, FP8_KV_PAGE_POS};
use smalltide_tide::moe_pager::{
    MoePagerGeometry, TideBulkRebalanceReport, TideExpertPager, TidePagerConfig,
};
use smalltide_tide::sampling::{
    argmax_logits, finalize_scaled_probs_min_p, sample_from_logits_min_p,
    sample_from_logits_penalized_min_p, sample_from_probs, truncated_target_probs_min_p,
    verify_speculative_window_with_phase, BatchDecodeReq, PhaseTempConfig, SpecStats,
};
use smalltide_tide::vram_pressure::{
    VramPoolSnapshot, VramPressureAction, VramPressureController, VramPressureStats,
};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

/// Mistral v15 stop token IDs (`</s> = 2`).
pub const NC_STOP_EOS: u32 = 2;

#[derive(Debug, Clone)]
pub struct NemoChonkEngineConfig {
    pub max_seq: usize,
    /// Shared paged KV pool capacity in tokens (`0` = `max_seq`).
    pub kv_pool_tokens: usize,
    /// Enable zero-spike Elastic KV expansion between `kv_pool_tokens` and `max_seq * num_lanes`.
    pub kv_elastic: bool,
    pub prefill_chunk: usize,
    pub num_lanes: usize,
    pub dense_precision: DensePrecision,
    /// Built-in MTP speculative draft depth (`0` = disabled, `1..=3` = active; default `3`).
    pub mtp_depth: usize,
    pub pager: TidePagerConfig,
}

impl Default for NemoChonkEngineConfig {
    fn default() -> Self {
        Self {
            max_seq: 32768,
            kv_pool_tokens: 0,
            kv_elastic: false,
            prefill_chunk: 512,
            num_lanes: 1,
            dense_precision: DensePrecision::Fp8,
            mtp_depth: 3,
            pager: TidePagerConfig::default(),
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct ElasticKvConfig {
    init_pages: usize,
    max_pages: usize,
    max_pool_slots: usize,
    vram_headroom_bytes: usize,
}

pub struct NemoChonkEngine<B: ComputeBackend> {
    pub backend: Arc<B>,
    pub model_dir: PathBuf,
    pub cfg: NemoChonkConfig,
    pub weights: NemoChonkDenseWeights<B>,
    pub pager: TideExpertPager<B>,
    pub kv_pool: Fp8KvPool<B>,
    pub ik_pool: NemoChonkIkPool<B>,
    pub lanes: Vec<NemoChonkSeqState<B>>,
    pub sc: NemoChonkScratch<B>,
    pub prefill_chunk: usize,
    pub mtp_depth: usize,
    pub spec_stats: SpecStats,
    pub compute_stream: Stream,
    pub copy_stream: Stream,
    elastic_kv: Option<ElasticKvConfig>,
    vram_pressure: VramPressureController,
    fused_lmhead_supported: bool,
}

impl<B: ComputeBackend> NemoChonkEngine<B> {
    pub fn load(
        backend: Arc<B>,
        model_dir: &Path,
        ecfg: NemoChonkEngineConfig,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let cfg = NemoChonkConfig::from_model_dir(model_dir)?;
        let stide_path = model_dir.join(NEMOCHONK_STIDE_FILENAME);
        if !stide_path.exists() {
            return Err(SmallTideError::InvalidModel(format!(
                "missing packed MXFP4 experts file '{}' — run `smalltide pack-nemochonk --model-dir \"{}\"` first",
                stide_path.display(),
                model_dir.display()
            )));
        }

        let compute_stream = backend.create_stream(QueueKind::Compute)?;
        let copy_stream = backend.create_stream(QueueKind::AsyncCopyH2D)?;

        // 1. Load dense projections + Wide Residual coefficients + optional MTP dense weights first
        // so `free_vram` reflects exact remaining capacity before sizing `TideExpertPager`!
        let load_mtp = cfg.has_mtp && ecfg.mtp_depth > 0;
        let weights = NemoChonkDenseWeights::load(
            Arc::clone(&backend),
            &cfg,
            model_dir,
            ecfg.dense_precision,
            load_mtp,
            compute_stream,
        )?;

        // 2. Allocate shared paged FP8 KV pool + FP16 DSA Indexer pool (`8` trunk + `1` MTP = `9` layers).
        let num_lanes = ecfg.num_lanes.clamp(1, 8);
        let max_seq = ecfg.max_seq.max(512);
        let total_dsa = cfg.total_dsa_layers();
        let init_kv_tokens = if ecfg.kv_pool_tokens > 0 {
            ecfg.kv_pool_tokens.max(512)
        } else {
            max_seq
        };
        let mut kv_pool = Fp8KvPool::allocate(
            Arc::clone(&backend),
            total_dsa,
            cfg.n_kv_heads,
            cfg.head_dim,
            init_kv_tokens,
        )?;
        let ik_pool = NemoChonkIkPool::allocate(
            Arc::clone(&backend),
            total_dsa,
            cfg.dsa_head_dim,
            kv_pool.total_pages,
        )?;

        // 3. Allocate per-lane GDP recurrent/conv state (`30.2 MiB`/lane) + shared activation scratch.
        let mut lanes = Vec::with_capacity(num_lanes);
        let mut lanes_vram = 0usize;
        for _ in 0..num_lanes {
            let l = NemoChonkSeqState::allocate(Arc::clone(&backend), &cfg, max_seq)?;
            lanes_vram += l.vram_bytes;
            lanes.push(l);
        }

        let mtp_depth = if cfg.has_mtp && weights.mtp.is_some() {
            ecfg.mtp_depth.min(NC_VERIFY_MAX_ROWS - 1)
        } else {
            0
        };
        let max_rows = ecfg.prefill_chunk.max(16);
        let sc = NemoChonkScratch::allocate(
            Arc::clone(&backend),
            &cfg,
            max_rows,
            max_seq,
            mtp_depth > 0,
        )?;
        for l in &mut lanes {
            l.reset(&cfg, &mut kv_pool, compute_stream)?;
        }
        backend.sync_stream(compute_stream)?;

        // 4. Initialize 3-Tier MXFP4 TideExpertPager across `29 x 512 = 14,848` experts (`46.30 GiB`).
        let geom = MoePagerGeometry {
            num_layers: cfg.total_packed_moe_layers(),
            num_experts: cfg.num_experts,
            top_k: cfg.num_experts_per_tok,
            expert_in_dim: cfg.moe_latent_dim,
            expert_inter_dim: cfg.moe_intermediate_size,
            layout: ExpertSlabLayout::for_mxfp4_two_mat(
                cfg.moe_latent_dim,
                cfg.moe_intermediate_size,
            ),
            doorbell_geom: DoorbellGeometry::nemochonk(),
            seed_priors_path: "profiles/nemochonk-nano-priors.json",
            log_tag: "nemochonk-tide",
        };
        let pager = TideExpertPager::initialize_with_geom(
            Arc::clone(&backend),
            geom,
            &stide_path,
            DType::MXFP4,
            &ecfg.pager,
            copy_stream,
        )?;

        let init_pages = kv_pool.total_pages;
        let max_elastic_tokens = max_seq.saturating_mul(num_lanes).max(init_kv_tokens);
        let max_pages = max_elastic_tokens.div_ceil(FP8_KV_PAGE_POS).max(init_pages);
        let baseline_pool_slots = pager.vram_cap + pager.ring_cap;
        let elastic_kv = if ecfg.kv_elastic && max_pages > init_pages {
            Some(ElasticKvConfig {
                init_pages,
                max_pages,
                max_pool_slots: baseline_pool_slots,
                vram_headroom_bytes: ecfg.pager.vram_headroom_mb * 1024 * 1024,
            })
        } else {
            None
        };

        let (has_res_info, total_vram_bytes) = match (
            backend.resident_vram_info().is_some(),
            backend.device_info().ok(),
        ) {
            (ok, Some(info)) => (ok, info.total_vram_bytes),
            (ok, None) => (ok, 0),
        };
        let vram_pressure = VramPressureController::from_env(
            has_res_info,
            total_vram_bytes,
            baseline_pool_slots,
            pager.vram_cap,
            cfg.total_packed_moe_layers(),
        );

        // Probe whether `qwen4_lmhead_argmax` (`k_cols = 3072`) is supported on this backend.
        let fused_lmhead_supported = matches!(weights.lm_head, NemoChonkLinearWeight::Fp8 { k_cols, .. } if k_cols <= 4096 && k_cols % 16 == 0)
            && std::env::var("SMALLTIDE_FUSED_LMHEAD")
                .map(|v| !matches!(v.trim(), "0" | "false" | "off"))
                .unwrap_or(true);

        let total_vram_mib = (weights.vram_bytes
            + kv_pool.vram_bytes
            + ik_pool.vram_bytes
            + lanes_vram
            + sc.vram_bytes
            + pager.vram_bytes) as f64
            / (1024.0 * 1024.0);
        eprintln!(
            "[nemochonk-engine] Ready in {:.2}s | total VRAM = {:.0} MiB (dense={:.0}, kv+ik={:.0}, lanes={}x{:.0}, scratch={:.0}, experts={:.0}) | mtp_depth={} | fused_lmhead={}",
            t0.elapsed().as_secs_f64(),
            total_vram_mib,
            weights.vram_bytes as f64 / (1024.0 * 1024.0),
            (kv_pool.vram_bytes + ik_pool.vram_bytes) as f64 / (1024.0 * 1024.0),
            num_lanes,
            (lanes_vram / num_lanes) as f64 / (1024.0 * 1024.0),
            sc.vram_bytes as f64 / (1024.0 * 1024.0),
            pager.vram_bytes as f64 / (1024.0 * 1024.0),
            mtp_depth,
            fused_lmhead_supported,
        );

        Ok(Self {
            backend,
            model_dir: model_dir.to_path_buf(),
            cfg,
            weights,
            pager,
            kv_pool,
            ik_pool,
            lanes,
            sc,
            prefill_chunk: ecfg.prefill_chunk.max(16),
            mtp_depth,
            spec_stats: SpecStats::default(),
            compute_stream,
            copy_stream,
            elastic_kv,
            vram_pressure,
            fused_lmhead_supported,
        })
    }

    #[inline]
    pub fn num_lanes(&self) -> usize {
        self.lanes.len()
    }

    #[inline]
    pub fn lane_pos(&self, lane: usize) -> usize {
        self.lanes[lane].pos
    }

    #[inline]
    pub fn is_stop_token(&self, id: u32) -> bool {
        id == NC_STOP_EOS
    }

    #[inline]
    pub fn combined_kv_bytes_per_page(&self) -> usize {
        self.kv_pool.bytes_per_page() + self.ik_pool.bytes_per_page()
    }

    #[inline]
    pub fn is_kv_elastic(&self) -> bool {
        self.elastic_kv.is_some()
    }

    #[inline]
    pub fn kv_is_expanded(&self) -> bool {
        self.elastic_kv
            .map_or(false, |e| self.kv_pool.total_pages > e.init_pages)
    }

    pub fn elastic_kv_growable_pages(&self) -> usize {
        let Some(e) = self.elastic_kv else {
            return 0;
        };
        e.max_pages.saturating_sub(self.kv_pool.total_pages)
    }

    pub fn kv_lanes_blocking_shrink(&self) -> Vec<usize> {
        let Some(e) = self.elastic_kv else {
            return Vec::new();
        };
        let limit = e.init_pages as u32;
        self.lanes
            .iter()
            .enumerate()
            .filter_map(|(idx, l)| {
                if l.pages.iter().any(|&p| p >= limit) {
                    Some(idx)
                } else {
                    None
                }
            })
            .collect()
    }

    pub fn maybe_shrink_kv_pool(&mut self) -> Result<bool> {
        let Some(e) = self.elastic_kv else {
            return Ok(false);
        };
        if self.kv_pool.total_pages <= e.init_pages || !self.kv_lanes_blocking_shrink().is_empty() {
            return Ok(false);
        }
        self.resize_kv_pool(e.init_pages)
    }

    pub fn reserve_kv_for_prompt(&mut self, lane: usize, target_len: usize) -> Result<bool> {
        let clamped = target_len.min(self.lanes[lane].max_seq);
        let need_total = clamped.div_ceil(FP8_KV_PAGE_POS);
        let additional = need_total.saturating_sub(self.lanes[lane].pages.len());
        if additional <= self.kv_pool.free_page_count() {
            return Ok(true);
        }
        let deficit = additional - self.kv_pool.free_page_count();
        self.try_grow_elastic_kv(deficit)
    }

    fn ensure_kv_pages_for(&mut self, lane: usize, target_len: usize) -> Result<()> {
        let need_total = target_len.div_ceil(FP8_KV_PAGE_POS);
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
        let step = if old_pages >= 2048 { 1024 } else { 512 };
        let new_pages = ((old_pages + deficit_pages).div_ceil(step) * step).min(e.max_pages);
        self.resize_kv_pool(new_pages)
    }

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
            if self.lanes.iter().any(|l| l.pages.iter().any(|&p| p >= limit)) {
                return Ok(false);
            }
        }

        let total_experts = self.cfg.total_packed_moe_layers() * self.cfg.num_experts;
        let bpp = self.combined_kv_bytes_per_page();
        let slab_bytes = self.pager.slab_bytes;
        let cur_vram_cap = self.pager.vram_cap;
        let cur_pool_slots = cur_vram_cap + self.pager.ring_cap;
        let ring_when_paged = self.pager.cfg_rescue_ring_slots.max(16);
        let min_vram_cap = self.cfg.total_packed_moe_layers() * 8;

        let new_vram_cap = if new_pages > old_pages {
            let delta_bytes = (new_pages - old_pages) * bpp;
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

        let new_vram_cap = if new_pages < old_pages && new_vram_cap > cur_vram_cap {
            if let Some((used, cap)) = self.query_pressure_vram() {
                if (cap as i64) - (used as i64) < self.vram_pressure.target_margin_bytes {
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

        let t0 = Instant::now();
        if self.pager.supports_fast_vmm_resize() {
            if new_vram_cap < cur_vram_cap {
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
                self.kv_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
                self.ik_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
            } else {
                self.kv_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
                self.ik_pool
                    .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
            }
        } else {
            let ranked = self.pager.release_pool_for_resize(self.compute_stream)?;
            self.kv_pool
                .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
            self.ik_pool
                .resize_buffers(new_pages, live_pages_bound, self.compute_stream)?;
            self.pager.restore_pool_after_resize(new_vram_cap, &ranked)?;
        }

        eprintln!(
            "[nemochonk-kv-elastic] {} KV+IK pool: {} -> {} pages ({} -> {} tok, {:.0} -> {:.0} MiB), experts {} -> {} ({:.0} ms)",
            if new_pages > old_pages { "grew" } else { "shrank" },
            old_pages,
            new_pages,
            old_pages * FP8_KV_PAGE_POS,
            new_pages * FP8_KV_PAGE_POS,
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

    fn configured_max_pool_slots(&self) -> usize {
        let kv_extra_bytes = self
            .elastic_kv
            .map(|e| {
                self.kv_pool
                    .total_pages
                    .saturating_sub(e.init_pages)
                    * self.combined_kv_bytes_per_page()
            })
            .unwrap_or(0);
        let kv_borrowed_slots = kv_extra_bytes.div_ceil(self.pager.slab_bytes.max(1));
        self.vram_pressure
            .baseline_pool_slots
            .saturating_sub(kv_borrowed_slots)
    }

    pub fn vram_pressure_stats(&self) -> VramPressureStats {
        let cur_pool_slots = self.pager.vram_cap + self.pager.ring_cap;
        let max_allowed = self.configured_max_pool_slots();
        self.vram_pressure.stats(cur_pool_slots, max_allowed)
    }

    pub fn maybe_adapt_vram_pressure(&mut self, is_idle: bool) -> Result<bool> {
        let now = Instant::now();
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
            total_experts: self.cfg.total_packed_moe_layers() * self.cfg.num_experts,
            slab_bytes,
            cur_vram_cap,
            cur_ring_cap: self.pager.ring_cap,
            ring_when_paged: self.pager.cfg_rescue_ring_slots.max(16),
            max_allowed_pool_slots: self.configured_max_pool_slots(),
        };
        match self.vram_pressure.evaluate(now, used, cap, is_idle, snap) {
            VramPressureAction::None => Ok(false),
            VramPressureAction::Shrink { new_vram_cap } => {
                let t0 = Instant::now();
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
                self.vram_pressure.record_shrink();
                eprintln!(
                    "[nemochonk-pressure] OS VRAM pressure (usage={:.2} GiB > budget={:.2} GiB): yielded experts {} -> {} ({:.2} -> {:.2} GiB pool, {:.0} ms)",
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
                let t0 = Instant::now();
                self.pager.resize_pool_fast(self.compute_stream, new_vram_cap)?;
                self.vram_pressure.record_regrow();
                eprintln!(
                    "[nemochonk-pressure] OS VRAM pressure cleared (usage={:.2} GiB / budget={:.2} GiB): regrew experts {} -> {} ({:.2} -> {:.2} GiB pool, {:.0} ms)",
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

    pub fn reset_lane(&mut self, lane: usize) -> Result<()> {
        self.lanes[lane].reset(&self.cfg, &mut self.kv_pool, self.compute_stream)
    }

    /// Runs the RAM/file-offloaded Pixtral tower on the compute stream (0 VRAM at rest; every
    /// transient device / pinned buffer is freed before returning). Refuses to start when free VRAM
    /// would not cover the transient buffers, so experts and KV pages are never evicted for vision.
    pub fn vision_encode(
        &self,
        tower: &crate::vision::NemoChonkVisionTower,
        patches: &[u16],
        rows: usize,
        cols: usize,
    ) -> Result<(Vec<f32>, crate::vision::NemoChonkVisionEncodeStats)> {
        self.backend.sync_stream(self.compute_stream)?;
        let need = tower.device_bytes(rows * cols);
        if let Ok(info) = self.backend.device_info() {
            // Keep a 64 MiB margin for the driver and other transient allocations.
            let margin = 64usize << 20;
            if info.free_vram_bytes > 0 && info.free_vram_bytes < need + margin {
                return Err(SmallTideError::Unsupported(format!(
                    "not enough free VRAM for the vision encode ({:.0} MiB needed, {:.0} MiB free); \
                     send a smaller image or lower SMALLTIDE_VISION_MAX_TOKENS",
                    (need + margin) as f64 / (1u64 << 20) as f64,
                    info.free_vram_bytes as f64 / (1u64 << 20) as f64,
                )));
            }
        }
        tower.encode(&*self.backend, self.compute_stream, patches, rows, cols)
    }

    /// Installs prefill image embeddings for `lane` (sorted by start position).
    pub fn set_lane_images(&mut self, lane: usize, mut images: Vec<crate::state::NemoChonkImageSpan>) {
        images.sort_by_key(|s| s.start);
        self.lanes[lane].images = images;
    }

    /// Drops `lane`'s prefill image embeddings (Host RAM) once its prompt is prefilled.
    pub fn clear_lane_images(&mut self, lane: usize) {
        self.lanes[lane].images.clear();
    }

    pub fn capture_checkpoint_lane(
        &self,
        lane: usize,
        tokens: Vec<u32>,
        logits: Option<Vec<f32>>,
    ) -> Result<NemoChonkPrefixCheckpoint> {
        self.lanes[lane].capture_checkpoint(
            tokens,
            logits,
            self.sc.pinned_kv_stage,
            self.compute_stream,
        )
    }

    pub fn restore_checkpoint_lane(
        &mut self,
        lane: usize,
        cp: &NemoChonkPrefixCheckpoint,
    ) -> Result<()> {
        self.lanes[lane].restore_checkpoint(
            cp,
            &mut self.kv_pool,
            self.sc.pinned_kv_stage,
            self.compute_stream,
        )
    }

    pub fn capture_kv_snapshot_lane(&self, lane: usize) -> Result<NemoChonkKvSnapshot> {
        self.lanes[lane].capture_kv_snapshot(
            &self.kv_pool,
            &self.ik_pool,
            self.sc.pinned_kv_stage,
            self.compute_stream,
        )
    }

    pub fn restore_kv_snapshot_lane(
        &mut self,
        lane: usize,
        snap: &NemoChonkKvSnapshot,
    ) -> Result<()> {
        self.lanes[lane].restore_kv_snapshot(
            snap,
            &mut self.kv_pool,
            &self.ik_pool,
            self.sc.pinned_kv_stage,
            self.compute_stream,
        )
    }

    #[inline]
    fn lmhead_fused_usable(&self, rows: usize) -> bool {
        // For `rows == 1` (single-token decode and each MTP draft step), fused `qwen4_lmhead_argmax`
        // avoids writing/reading 1 MiB of FP32 logits. For `rows >= 2` (speculative verify),
        // `gemm_fp8_rows_decode` + `argmax_rows_fast` streams `lm_head` (`805 MiB`) ONCE across all
        // `rows` instead of `rows` separate GEMV passes!
        self.fused_lmhead_supported && rows == 1
    }

    fn run_fused_lmhead_argmax(&self, h_src: smalltide_core::DeviceBuf, rows: usize) -> Result<()> {
        if let NemoChonkLinearWeight::Fp8 {
            w,
            scales,
            k_cols,
            ..
        } = self.weights.lm_head
        {
            let vocab = self.cfg.vocab_size;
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
                h_src,
                w,
                scales,
                rows,
                vocab,
                k_cols,
                128,
                self.compute_stream,
            )
        } else {
            Err(SmallTideError::Unsupported("lm_head is not FP8".into()))
        }
    }

    fn download_logits_row(&self, row: usize) -> Result<Vec<f32>> {
        let vocab = self.cfg.vocab_size;
        let mut out = vec![0.0f32; vocab];
        let dst =
            unsafe { std::slice::from_raw_parts_mut(out.as_mut_ptr() as *mut u8, vocab * 4) };
        self.backend.memcpy_d2h_sync(
            dst,
            self.sc.logits.slice(row * vocab * 4, vocab * 4),
            0,
            self.compute_stream,
        )?;
        Ok(out)
    }

    /// Effective prefill chunk size exposed to the server scheduler: on non-resident GPUs,
    /// returns the Wave 9B-v2 layer-wise super-chunk limit (up to `16384`, bounded by free VRAM)
    /// so long prompts stream each missing expert over PCIe ONCE instead of once per `1024` tokens!
    pub fn effective_prefill_chunk(&self) -> usize {
        let base = self.prefill_chunk.max(self.sc.max_rows);
        if self.pager.all_resident
            || self
                .cfg
                .blocks
                .iter()
                .any(|b| b.dsa_sharing == NemoChonkDsaSharing::Shared)
        {
            return base;
        }
        let super_wanted = std::env::var("SMALLTIDE_SUPER_PREFILL")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true);
        if !super_wanted {
            return base;
        }
        let max_super_env = std::env::var("SMALLTIDE_SUPER_PREFILL_TOKENS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(18432);
        max_super_env.max(base)
    }

    /// Prefills one chunk of tokens (`1 <= chunk.len() <= effective_prefill_chunk()`) on `lane`, automatically
    /// syncing `mtp_layers.0`'s paged KV cache (`mtp_pos == pos - 1`) when MTP is enabled!
    pub fn prefill_chunk_lane(
        &mut self,
        lane: usize,
        chunk: &[u32],
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        // Even a one-token prompt tail and its MTP sync stay on the original path.
        self.pager.set_decode_rescue_enabled(false);
        let result = self.prefill_chunk_inner(lane, chunk, return_logits);
        self.pager.set_decode_rescue_enabled(true);
        result
    }

    fn prefill_chunk_inner(
        &mut self,
        lane: usize,
        chunk: &[u32],
        return_logits: bool,
    ) -> Result<Option<Vec<f32>>> {
        if chunk.is_empty() {
            return Ok(None);
        }
        self.flush_pending_mtp_sync_lane(lane)?;
        let ktiming = chunk.len() >= 128
            && std::env::var("SMALLTIDE_PREFILL_KTIMING").is_ok_and(|v| v.trim() != "0");
        if ktiming {
            let _ = self.backend.set_kernel_timing(true);
            let _ = self.backend.take_kernel_times();
        }
        let h = self.cfg.hidden_size;
        let mut out_logits = None;
        let step_cap = self.sc.max_rows;
        let mut offset = 0usize;

        // Wave 9B-v2: On non-resident GPUs, when the prompt spans multiple chunks (`chunk.len() > step_cap`),
        // allocate a bounded transient `SuperPrefillWorkspace` (freed on drop, 0 persistent VRAM) and run
        // 1-Pass Layer-Wise Super-Chunk Prefill so each MoE layer streams missing experts ONCE per super-chunk!
        let super_wanted = std::env::var("SMALLTIDE_SUPER_PREFILL")
            .ok()
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true);
        let super_ws: Option<SuperPrefillWorkspace<B>> = if super_wanted
            && !self.pager.all_resident
            && chunk.len() > step_cap
            && !self.cfg.blocks.iter().any(|b| b.dsa_sharing == NemoChonkDsaSharing::Shared)
        {
            let latent = self.cfg.moe_latent_dim;
            let top_k = self.cfg.num_experts_per_tok;
            let per_tok_bytes = (self.cfg.num_residuals * h + latent + top_k * latent + 2 * top_k) * 4;
            let max_super_env = std::env::var("SMALLTIDE_SUPER_PREFILL_TOKENS")
                .ok()
                .and_then(|s| s.trim().parse::<usize>().ok())
                .unwrap_or(18432);
            let free_bytes = self
                .backend
                .device_info()
                .map(|d| d.free_vram_bytes)
                .unwrap_or(0);
            let avail_bytes = free_bytes.saturating_sub(512usize << 20);
            let max_by_vram = avail_bytes / per_tok_bytes;
            let super_cap = max_super_env.min(max_by_vram).min(chunk.len());
            if super_cap > step_cap {
                SuperPrefillWorkspace::allocate(Arc::clone(&self.backend), &self.cfg, super_cap).ok()
            } else {
                None
            }
        } else {
            None
        };

        while offset < chunk.len() {
            let rem = chunk.len() - offset;
            if let Some(ref ws) = super_ws {
                if rem > step_cap {
                    let take = rem.min(ws.max_rows);
                    let sub = &chunk[offset..offset + take];
                    let is_last = offset + take == chunk.len();
                    let pos0 = self.lanes[lane].pos;
                    self.ensure_kv_pages_for(lane, pos0 + take)?;
                    let can_sync_mtp = self.mtp_depth > 0
                        && self.weights.mtp.is_some()
                        && ((pos0 == 0 && self.lanes[lane].mtp_pos == 0)
                            || (pos0 > 0
                                && self.lanes[lane].has_last_trunk_h
                                && self.lanes[lane].mtp_pos + 1 == pos0));
                    let compute_lr = usize::from(is_last && return_logits);
                    nemochonk_forward_super_chunk(
                        &*self.backend,
                        &self.cfg,
                        &self.weights,
                        &mut self.pager,
                        &mut self.kv_pool,
                        &self.ik_pool,
                        &mut self.lanes[lane],
                        &self.sc,
                        ws,
                        sub,
                        compute_lr,
                        can_sync_mtp,
                        self.compute_stream,
                    )?;
                    if is_last && return_logits {
                        out_logits = Some(self.download_logits_row(0)?);
                    }
                    offset += take;
                    continue;
                }
            }

            let take = rem.min(step_cap);
            let sub = &chunk[offset..offset + take];
            let is_last = offset + take == chunk.len();

            let pos0 = self.lanes[lane].pos;
            self.ensure_kv_pages_for(lane, pos0 + take)?;

            let can_sync_mtp = self.mtp_depth > 0
                && self.weights.mtp.is_some()
                && ((pos0 == 0 && self.lanes[lane].mtp_pos == 0)
                    || (pos0 > 0
                        && self.lanes[lane].has_last_trunk_h
                        && self.lanes[lane].mtp_pos + 1 == pos0));

            // Save `prev_last_trunk_h` into `sc.mtp_h_in[0]` BEFORE trunk overwrites `last_trunk_h`!
            if can_sync_mtp && pos0 > 0 {
                self.backend.vec_copy(
                    self.sc.mtp_h_in.slice(0, h * 4),
                    self.lanes[lane].last_trunk_h,
                    h,
                    self.compute_stream,
                )?;
            }

            let compute_lr = usize::from(is_last && return_logits);
            nemochonk_forward_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                sub,
                compute_lr,
                false,
                self.compute_stream,
            )?;

            if can_sync_mtp {
                let mtp_w = self.weights.mtp.as_ref().unwrap();
                if pos0 == 0 {
                    if take > 1 {
                        let n_mtp = take - 1;
                        self.backend.vec_copy(
                            self.sc.mtp_h_in.slice(0, n_mtp * h * 4),
                            self.sc.final_h.slice(0, n_mtp * h * 4),
                            n_mtp * h,
                            self.compute_stream,
                        )?;
                        nemochonk_mtp_kv_sync_rows(
                            &*self.backend,
                            &self.cfg,
                            &self.weights,
                            mtp_w,
                            &mut self.kv_pool,
                            &self.ik_pool,
                            &mut self.lanes[lane],
                            &self.sc,
                            &sub[1..],
                            self.sc.mtp_h_in,
                            0,
                            self.compute_stream,
                        )?;
                    }
                } else {
                    if take > 1 {
                        self.backend.vec_copy(
                            self.sc.mtp_h_in.slice(h * 4, (take - 1) * h * 4),
                            self.sc.final_h.slice(0, (take - 1) * h * 4),
                            (take - 1) * h,
                            self.compute_stream,
                        )?;
                    }
                    let mtp_pos0 = self.lanes[lane].mtp_pos;
                    nemochonk_mtp_kv_sync_rows(
                        &*self.backend,
                        &self.cfg,
                        &self.weights,
                        mtp_w,
                        &mut self.kv_pool,
                        &self.ik_pool,
                        &mut self.lanes[lane],
                        &self.sc,
                        sub,
                        self.sc.mtp_h_in,
                        mtp_pos0,
                        self.compute_stream,
                    )?;
                }
            }

            if is_last && return_logits {
                out_logits = Some(self.download_logits_row(0)?);
            }
            offset += take;
        }
        drop(super_ws);
        if ktiming {
            let _ = self.backend.sync_stream(self.compute_stream);
            let kt = self.backend.take_kernel_times();
            let _ = self.backend.set_kernel_timing(false);
            let tot: f64 = kt.iter().map(|k| k.2).sum();
            eprintln!("[prefill-ktiming] chunk={} total={tot:.1} ms:", chunk.len());
            for (nm, c, ms) in kt.iter().take(24) {
                eprintln!("  {nm:<38} {c:>5}x  {ms:>7.2} ms  ({:>6.1} us avg)", ms * 1000.0 / (*c).max(1) as f64);
            }
        }
        Ok(out_logits)
    }

    /// Prefills a full prompt on lane `0` and returns the final position's logits (`[vocab_size]` f32).
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>> {
        self.reset_lane(0)?;
        let _ = self.reserve_kv_for_prompt(0, prompt.len())?;
        self.prefill_chunk_lane(0, prompt, true)?
            .ok_or_else(|| SmallTideError::InvalidModel("empty prompt passed to prefill".into()))
    }

    /// Single-token decode step returning full `[vocab_size]` f32 logits on `lane`.
    pub fn decode_step_lane(&mut self, lane: usize, token: u32) -> Result<Vec<f32>> {
        self.flush_pending_mtp_sync_lane(lane)?;
        let pos0 = self.lanes[lane].pos;
        let h = self.cfg.hidden_size;
        self.ensure_kv_pages_for(lane, pos0 + 1)?;

        let sync_mtp = self.mtp_depth > 0
            && self.weights.mtp.is_some()
            && pos0 > 0
            && self.lanes[lane].has_last_trunk_h
            && self.lanes[lane].mtp_pos + 1 == pos0;
        if sync_mtp {
            self.backend.vec_copy(
                self.sc.mtp_h_in.slice(0, h * 4),
                self.lanes[lane].last_trunk_h,
                h,
                self.compute_stream,
            )?;
        }

        nemochonk_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.pager,
            &mut self.kv_pool,
            &self.ik_pool,
            &mut self.lanes[lane],
            &self.sc,
            &[token],
            1,
            false,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, token);

        if sync_mtp {
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let mtp_pos0 = self.lanes[lane].mtp_pos;
            nemochonk_mtp_kv_sync_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &[token],
                self.sc.mtp_h_in,
                mtp_pos0,
                self.compute_stream,
            )?;
        }
        let out = self.download_logits_row(0)?;
        self.pager.sync_direct_pcie_hits_and_adapt(self.compute_stream, 1)?;
        Ok(out)
    }

    /// Fast GPU-side greedy argmax decode step on `lane` (`4`-byte D2H readback!).
    pub fn decode_step_greedy_lane(&mut self, lane: usize, token: u32) -> Result<u32> {
        self.flush_pending_mtp_sync_lane(lane)?;
        let pos0 = self.lanes[lane].pos;
        let h = self.cfg.hidden_size;
        self.ensure_kv_pages_for(lane, pos0 + 1)?;

        let sync_mtp = self.mtp_depth > 0
            && self.weights.mtp.is_some()
            && pos0 > 0
            && self.lanes[lane].has_last_trunk_h
            && self.lanes[lane].mtp_pos + 1 == pos0;
        if sync_mtp {
            self.backend.vec_copy(
                self.sc.mtp_h_in.slice(0, h * 4),
                self.lanes[lane].last_trunk_h,
                h,
                self.compute_stream,
            )?;
        }

        let use_fused = self.lmhead_fused_usable(1);
        nemochonk_forward_rows(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.pager,
            &mut self.kv_pool,
            &self.ik_pool,
            &mut self.lanes[lane],
            &self.sc,
            &[token],
            usize::from(!use_fused),
            false,
            self.compute_stream,
        )?;
        self.pager.commit_watched_route(lane, pos0, token);

        if use_fused {
            self.run_fused_lmhead_argmax(self.sc.final_h, 1)?;
        } else {
            self.backend.argmax_rows_fast(
                self.sc.argmax_ids,
                self.sc.argmax_scratch,
                self.sc.logits,
                1,
                self.cfg.vocab_size,
                self.compute_stream,
            )?;
        }

        if sync_mtp {
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let mtp_pos0 = self.lanes[lane].mtp_pos;
            nemochonk_mtp_kv_sync_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &[token],
                self.sc.mtp_h_in,
                mtp_pos0,
                self.compute_stream,
            )?;
        }

        let mut raw = [0u8; 4];
        self.backend
            .memcpy_d2h_sync(&mut raw, self.sc.argmax_ids.slice(0, 4), 0, self.compute_stream)?;
        self.pager.sync_direct_pcie_hits_and_adapt(self.compute_stream, 1)?;
        Ok(u32::from_le_bytes(raw))
    }

    #[inline]
    fn mtp_ready_for_lane(&self, lane: usize) -> bool {
        let st = &self.lanes[lane];
        self.mtp_depth > 0
            && self.weights.mtp.is_some()
            && self.sc.verify.is_some()
            && st.pos > 0
            && st.has_last_trunk_h
            && st.mtp_pos + st.pending_mtp_tokens.len() + 1 == st.pos
            && st.pos + self.mtp_depth + 1 < st.max_seq
    }

    /// Flushes any deferred accepted-draft MTP KV refresh on `lane` before a non-speculative step.
    fn flush_pending_mtp_sync_lane(&mut self, lane: usize) -> Result<()> {
        let n = self.lanes[lane].pending_mtp_tokens.len();
        if n == 0 {
            return Ok(());
        }
        let toks = std::mem::take(&mut self.lanes[lane].pending_mtp_tokens);
        if let Some(ref mtp_w) = self.weights.mtp {
            let mtp_pos0 = self.lanes[lane].mtp_pos;
            let h_in = self.lanes[lane]
                .pending_mtp_h
                .slice(0, n * self.cfg.hidden_size * 4);
            nemochonk_mtp_kv_sync_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &toks,
                h_in,
                mtp_pos0,
                self.compute_stream,
            )?;
        }
        Ok(())
    }

    /// Defers MTP KV refresh for `[pos0 .. pos0 + accepted_drafts)` into `state.pending_mtp_*`
    /// so it fuses directly with the next step's `draft d = 0` (`accepted_drafts + 1` batched rows),
    /// eliminating an entire redundant `mtp_layers.0` weight pass per accepted speculative step!
    fn finalize_speculative_verify_lane(
        &mut self,
        lane: usize,
        pos0: usize,
        drafts: &[u32],
        verify_rows: usize,
        accepted_drafts: usize,
    ) -> Result<()> {
        let keep_rows = 1 + accepted_drafts;
        nemochonk_commit_or_rollback_verify(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.kv_pool,
            &mut self.lanes[lane],
            &mut self.sc,
            pos0,
            verify_rows,
            keep_rows,
            self.compute_stream,
        )?;

        if accepted_drafts > 0 && self.weights.mtp.is_some() {
            let verify_trunk_h = self.sc.verify.as_ref().unwrap().verify_trunk_h;
            let h = self.cfg.hidden_size;
            self.backend.vec_copy(
                self.lanes[lane].pending_mtp_h,
                verify_trunk_h,
                keep_rows * h,
                self.compute_stream,
            )?;
            self.lanes[lane].pending_mtp_tokens.clear();
            self.lanes[lane]
                .pending_mtp_tokens
                .extend_from_slice(&drafts[..accepted_drafts]);
        } else {
            self.lanes[lane].pending_mtp_tokens.clear();
        }
        self.lanes[lane].mtp_pos = pos0;
        self.pager.sync_direct_pcie_hits_and_adapt(self.compute_stream, keep_rows)?;
        Ok(())
    }

    /// Lossless greedy MTP speculative step (`depth = 1..=3`) on `lane`, emitting `1..=depth+1` tokens.
    pub fn speculative_step_greedy_lane(&mut self, lane: usize, anchor: u32) -> Result<Vec<u32>> {
        if !self.mtp_ready_for_lane(lane) {
            return Ok(vec![self.decode_step_greedy_lane(lane, anchor)?]);
        }

        let pos0 = self.lanes[lane].pos;
        let depth = self.mtp_depth;
        self.ensure_kv_pages_for(lane, pos0 + depth + 1)?;

        let use_zero_sync = (self.pager.all_resident || self.pager.direct_pcie_mtp_draft_enabled())
            && self.weights.draft_emb_dev.is_some()
            && self.lanes[lane].images.is_empty()
            && self.backend.supports_nemochonk_zero_sync_draft();

        let (drafts, target_preds, m) = if use_zero_sync {
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            nemochonk_mtp_draft_greedy_zero_sync(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                anchor,
                depth,
                self.fused_lmhead_supported,
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            let m = 1 + depth;
            let t_ver = Instant::now();
            self.pager.defer_doorbell_finish = true;
            let fwd_res = nemochonk_forward_rows_preloaded_emb(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                m,
                m,
                true,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;
            self.backend.argmax_rows_fast(
                self.sc.spec_d2h_buf.slice(32, m * 4),
                self.sc.argmax_scratch,
                self.sc.logits,
                m,
                self.cfg.vocab_size,
                self.compute_stream,
            )?;
            self.pager.flush_pending_doorbell(self.compute_stream)?;
            let mut raw64 = [0u8; 64];
            self.backend.memcpy_d2h_sync(
                &mut raw64,
                self.sc.spec_d2h_buf.slice(0, 64),
                0,
                self.compute_stream,
            )?;
            self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

            let mut drafts = Vec::with_capacity(depth);
            for i in 0..depth {
                drafts.push(u32::from_le_bytes(raw64[i * 4..(i + 1) * 4].try_into().unwrap()));
            }
            let mut target_preds = [0u32; NC_VERIFY_MAX_ROWS];
            for i in 0..m {
                target_preds[i] = u32::from_le_bytes(
                    raw64[32 + i * 4..32 + (i + 1) * 4].try_into().unwrap(),
                );
            }
            (drafts, target_preds, m)
        } else {
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let drafts = nemochonk_mtp_draft_greedy(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                anchor,
                depth,
                self.fused_lmhead_supported,
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            let n_draft = drafts.len();
            let m = 1 + n_draft;
            let mut block = Vec::with_capacity(m);
            block.push(anchor);
            block.extend_from_slice(&drafts);

            let t_ver = Instant::now();
            let use_fused = self.lmhead_fused_usable(m);
            self.pager.defer_doorbell_finish = true;
            let fwd_res = nemochonk_forward_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &block,
                if use_fused { 0 } else { m },
                true,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;

            if use_fused {
                self.run_fused_lmhead_argmax(self.sc.final_h, m)?;
            } else {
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

            let mut raw_ids = [0u8; NC_VERIFY_MAX_ROWS * 4];
            self.backend.memcpy_d2h_sync(
                &mut raw_ids[..m * 4],
                self.sc.argmax_ids.slice(0, m * 4),
                0,
                self.compute_stream,
            )?;
            self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;

            let mut target_preds = [0u32; NC_VERIFY_MAX_ROWS];
            for i in 0..m {
                target_preds[i] = u32::from_le_bytes(raw_ids[i * 4..(i + 1) * 4].try_into().unwrap());
            }
            (drafts, target_preds, m)
        };
        let n_draft = drafts.len();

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

        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = Instant::now();
        self.finalize_speculative_verify_lane(lane, pos0, &drafts, m, accepted_drafts)?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    /// Lossless phase-aware stochastic MTP speculative step (`temperature, top_p, top_k, min_p`) on `lane`.
    #[allow(clippy::too_many_arguments)]
    pub fn speculative_step_phase_lane(
        &mut self,
        lane: usize,
        anchor: u32,
        mut phase: PhaseTempConfig,
        top_p: f32,
        top_k: usize,
        min_p: f32,
        rng_state: &mut u64,
    ) -> Result<Vec<u32>> {
        let draft_temp = phase.effective_temp();
        if phase.max_temp() <= 1e-4 || (!phase.has_phase_split() && draft_temp <= 1e-4) {
            return self.speculative_step_greedy_lane(lane, anchor);
        }
        if !self.mtp_ready_for_lane(lane) {
            if draft_temp <= 1e-4 {
                return Ok(vec![self.decode_step_greedy_lane(lane, anchor)?]);
            }
            let lg = self.decode_step_lane(lane, anchor)?;
            return Ok(vec![sample_from_logits_min_p(
                &lg, draft_temp, top_p, top_k, min_p, rng_state,
            )]);
        }

        let pos0 = self.lanes[lane].pos;
        let depth = self.mtp_depth;
        self.ensure_kv_pages_for(lane, pos0 + depth + 1)?;

        const FILTER_CAP: usize = 256;
        const Q_SLOT_WORDS: usize = 1 + 2 * FILTER_CAP;
        const Q_SLOT_BYTES: usize = Q_SLOT_WORDS * 4;
        let use_zero_sync = (self.pager.all_resident || self.pager.direct_pcie_mtp_draft_enabled())
            && self.weights.draft_emb_dev.is_some()
            && self.lanes[lane].images.is_empty()
            && self.backend.supports_nemochonk_zero_sync_draft()
            && draft_temp > 1e-4
            && mtp_confidence() == 0.0
            && depth <= 4;

        let mut raw_buf = [0u8; 24 * 1024];
        let (drafts, q_dists, m, ver_off) = if use_zero_sync {
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            nemochonk_mtp_draft_sampled_zero_sync(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                anchor,
                depth,
                draft_temp,
                top_p,
                top_k,
                min_p,
                rng_state,
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            let m = 1 + depth;
            let t_ver = Instant::now();
            self.pager.defer_doorbell_finish = true;
            let fwd_res = nemochonk_forward_rows_preloaded_emb(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                m,
                m,
                true,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;

            let vocab = self.cfg.vocab_size;
            let fbuf = self.sc.logits_filter_buf;
            let row_max = fbuf.slice(0, m * 4);
            let scratch = fbuf.slice(m * 4, m * 32 * 4);
            let ver_off = 32 + depth * Q_SLOT_BYTES;
            let counts = self.sc.spec_d2h_buf.slice(ver_off, m * 4);
            let out_idx = self.sc.spec_d2h_buf.slice(ver_off + m * 4, m * FILTER_CAP * 4);
            let out_val = self
                .sc
                .spec_d2h_buf
                .slice(ver_off + m * 4 + m * FILTER_CAP * 4, m * FILTER_CAP * 4);
            let margin = (20.0 * phase.max_temp().max(0.05)).max(1.0);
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
            let t_rec_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
            self.pager.flush_pending_doorbell(self.compute_stream)?;
            let t_fl_ms = t_ver.elapsed().as_secs_f64() * 1000.0;

            let total_d2h = ver_off + (m + 2 * m * FILTER_CAP) * 4;
            self.backend.memcpy_d2h_sync(
                &mut raw_buf[..total_d2h],
                self.sc.spec_d2h_buf.slice(0, total_d2h),
                0,
                self.compute_stream,
            )?;
            let t_tot_ms = t_ver.elapsed().as_secs_f64() * 1000.0;
            self.spec_stats.verify_ms += t_tot_ms;
            if std::env::var("SMALLTIDE_DOORBELL_PROF").is_ok_and(|v| v.trim() == "1")
                && (self.spec_stats.steps < 5 || self.spec_stats.steps % 16 == 0)
            {
                eprintln!(
                    "[ver-prof] step={} rec={:.2}ms flush_db={:.2}ms d2h={:.2}ms tot={:.2}ms",
                    self.spec_stats.steps,
                    t_rec_ms,
                    t_fl_ms - t_rec_ms,
                    t_tot_ms - t_fl_ms,
                    t_tot_ms
                );
            }

            let mut drafts = Vec::with_capacity(depth);
            let mut q_dists = Vec::with_capacity(depth);
            for d in 0..depth {
                drafts.push(u32::from_le_bytes(raw_buf[d * 4..(d + 1) * 4].try_into().unwrap()));
                let qb = 32 + d * Q_SLOT_BYTES;
                let qw = |w: usize| {
                    u32::from_le_bytes(raw_buf[qb + w * 4..qb + (w + 1) * 4].try_into().unwrap())
                };
                let cnt = (qw(0) as usize).min(FILTER_CAP);
                let mut q = Vec::with_capacity(cnt.max(1));
                for j in 0..cnt {
                    q.push((qw(1 + j), f32::from_bits(qw(1 + FILTER_CAP + j))));
                }
                if q.is_empty() {
                    q.push((drafts[d], 1.0));
                }
                q_dists.push(q);
            }
            (drafts, q_dists, m, ver_off)
        } else {
            let t_draft = Instant::now();
            let mtp_w = self.weights.mtp.as_ref().unwrap();
            let (drafts, q_dists) = nemochonk_mtp_draft_sampled(
                &*self.backend,
                &self.cfg,
                &self.weights,
                mtp_w,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                anchor,
                depth,
                draft_temp,
                top_p,
                top_k,
                min_p,
                self.fused_lmhead_supported,
                rng_state,
                self.compute_stream,
            )?;
            self.spec_stats.draft_ms += t_draft.elapsed().as_secs_f64() * 1000.0;

            let n_draft = drafts.len();
            let m = 1 + n_draft;
            let mut block = Vec::with_capacity(m);
            block.push(anchor);
            block.extend_from_slice(&drafts);

            let t_ver = Instant::now();
            self.pager.defer_doorbell_finish = true;
            let fwd_res = nemochonk_forward_rows(
                &*self.backend,
                &self.cfg,
                &self.weights,
                &mut self.pager,
                &mut self.kv_pool,
                &self.ik_pool,
                &mut self.lanes[lane],
                &self.sc,
                &block,
                m,
                true,
                self.compute_stream,
            );
            self.pager.defer_doorbell_finish = false;
            fwd_res?;

            let vocab = self.cfg.vocab_size;
            let fbuf = self.sc.logits_filter_buf;
            let row_max = fbuf.slice(0, m * 4);
            let scratch = fbuf.slice(m * 4, m * 32 * 4);
            let d2h_base = (m + m * 32) * 4;
            let counts = fbuf.slice(d2h_base, m * 4);
            let out_idx = fbuf.slice(d2h_base + m * 4, m * FILTER_CAP * 4);
            let out_val = fbuf.slice(d2h_base + m * 4 + m * FILTER_CAP * 4, m * FILTER_CAP * 4);
            let margin = (20.0 * phase.max_temp().max(0.05)).max(1.0);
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
            self.pager.flush_pending_doorbell(self.compute_stream)?;

            let d2h_bytes = (m + 2 * m * FILTER_CAP) * 4;
            self.backend.memcpy_d2h_sync(
                &mut raw_buf[..d2h_bytes],
                fbuf.slice(d2h_base, d2h_bytes),
                0,
                self.compute_stream,
            )?;
            self.spec_stats.verify_ms += t_ver.elapsed().as_secs_f64() * 1000.0;
            (drafts, q_dists, m, 0usize)
        };
        let n_draft = drafts.len();
        let raw = &raw_buf[ver_off..];

        let word = |w: usize| u32::from_le_bytes(raw[w * 4..(w + 1) * 4].try_into().unwrap());
        let idx_base = m;
        let val_base = m + m * FILTER_CAP;
        let row_p_dist = |row: usize, row_temp: f32| -> Result<Vec<(u32, f32)>> {
            let cnt = word(row) as usize;
            if cnt > 0 && cnt <= FILTER_CAP {
                if row_temp <= 1e-4 {
                    let mut best_id = word(idx_base + row * FILTER_CAP);
                    let mut best_v = f32::from_bits(word(val_base + row * FILTER_CAP));
                    for j in 1..cnt {
                        let v = f32::from_bits(word(val_base + row * FILTER_CAP + j));
                        if v > best_v {
                            best_v = v;
                            best_id = word(idx_base + row * FILTER_CAP + j);
                        }
                    }
                    return Ok(vec![(best_id, 1.0)]);
                }
                let inv_t = 1.0 / row_temp;
                let mut cands = Vec::with_capacity(cnt);
                for j in 0..cnt {
                    let id = word(idx_base + row * FILTER_CAP + j);
                    let v = f32::from_bits(word(val_base + row * FILTER_CAP + j));
                    cands.push((id, v * inv_t));
                }
                Ok(finalize_scaled_probs_min_p(cands, top_p, top_k, min_p))
            } else {
                let full = self.download_logits_row(row)?;
                if row_temp <= 1e-4 {
                    Ok(vec![(argmax_logits(&full), 1.0)])
                } else {
                    Ok(truncated_target_probs_min_p(
                        &full, row_temp, top_p, top_k, min_p,
                    ))
                }
            }
        };

        let (emitted, accepted_drafts) = verify_speculative_window_with_phase(
            &drafts,
            &q_dists,
            &mut phase,
            row_p_dist,
            rng_state,
        )?;

        self.spec_stats.steps += 1;
        self.spec_stats.drafted += n_draft as u64;
        self.spec_stats.accepted += accepted_drafts as u64;

        let t_rb = Instant::now();
        self.finalize_speculative_verify_lane(lane, pos0, &drafts, m, accepted_drafts)?;
        self.spec_stats.rollback_ms += t_rb.elapsed().as_secs_f64() * 1000.0;
        Ok(emitted)
    }

    /// True hardware-batched multi-lane decode step (`1 <= reqs.len() <= 8`), keeping MTP KV synced
    /// across all lanes so dropping back to `c = 1` resumes speculative decoding immediately!
    pub fn decode_step_batch(
        &mut self,
        reqs: &mut [BatchDecodeReq<'_>],
        min_ps: &[f32],
    ) -> Result<Vec<u32>> {
        let n = reqs.len();
        if n == 0 {
            return Ok(Vec::new());
        }
        assert!(n <= NC_VERIFY_MAX_ROWS, "decode_step_batch supports <= 8 lanes");

        for r in reqs.iter() {
            self.flush_pending_mtp_sync_lane(r.lane)?;
        }

        let h = self.cfg.hidden_size;
        let mut batch = [(0usize, 0u32); NC_VERIFY_MAX_ROWS];
        let mut pos0 = [0usize; NC_VERIFY_MAX_ROWS];
        let mut mtp_was_synced = [false; NC_VERIFY_MAX_ROWS];
        let mut total_additional_pages = 0usize;

        for (i, r) in reqs.iter().enumerate() {
            let l = r.lane;
            batch[i] = (l, r.token);
            pos0[i] = self.lanes[l].pos;
            let need = (pos0[i] + 1).div_ceil(FP8_KV_PAGE_POS);
            total_additional_pages += need.saturating_sub(self.lanes[l].pages.len());

            if self.mtp_depth > 0
                && self.weights.mtp.is_some()
                && pos0[i] > 0
                && self.lanes[l].has_last_trunk_h
                && self.lanes[l].mtp_pos + 1 == pos0[i]
            {
                mtp_was_synced[i] = true;
                self.backend.vec_copy(
                    self.sc.mtp_h_in.slice(i * h * 4, h * 4),
                    self.lanes[l].last_trunk_h,
                    h,
                    self.compute_stream,
                )?;
            }
        }

        if total_additional_pages > self.kv_pool.free_page_count() {
            let deficit = total_additional_pages - self.kv_pool.free_page_count();
            let _ = self.try_grow_elastic_kv(deficit)?;
        }

        nemochonk_forward_decode_batch(
            &*self.backend,
            &self.cfg,
            &self.weights,
            &mut self.pager,
            &mut self.kv_pool,
            &self.ik_pool,
            &mut self.lanes,
            &self.sc,
            &batch[..n],
            self.compute_stream,
        )?;

        if let Some(ref mtp_w) = self.weights.mtp {
            for i in 0..n {
                if mtp_was_synced[i] {
                    let (lane_idx, tok) = batch[i];
                    let mtp_pos0 = self.lanes[lane_idx].mtp_pos;
                    nemochonk_mtp_kv_sync_rows(
                        &*self.backend,
                        &self.cfg,
                        &self.weights,
                        mtp_w,
                        &mut self.kv_pool,
                        &self.ik_pool,
                        &mut self.lanes[lane_idx],
                        &self.sc,
                        &[tok],
                        self.sc.mtp_h_in.slice(i * h * 4, h * 4),
                        mtp_pos0,
                        self.compute_stream,
                    )?;
                }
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
            let mut raw = [0u8; NC_VERIFY_MAX_ROWS * 4];
            self.backend.memcpy_d2h_sync(
                &mut raw[..n * 4],
                self.sc.argmax_ids.slice(0, n * 4),
                0,
                self.compute_stream,
            )?;
            return Ok((0..n)
                .map(|i| u32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap()))
                .collect());
        }

        const FILTER_CAP: usize = 256;
        let mut max_temp = 0.0f32;
        let mut any_fast = false;
        for r in reqs.iter() {
            if (r.repetition_penalty - 1.0).abs() <= 1e-4 {
                any_fast = true;
                if r.temperature > max_temp {
                    max_temp = r.temperature;
                }
            }
        }
        let mut raw_filter = vec![0u8; (n + 2 * n * FILTER_CAP) * 4];
        if any_fast {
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
            let mp = min_ps.get(i).copied().unwrap_or(0.0);
            let has_rep = (r.repetition_penalty - 1.0).abs() > 1e-4 && !r.recent_tokens.is_empty();
            if !has_rep {
                let cnt = word(i) as usize;
                if cnt > 0 && cnt <= FILTER_CAP {
                    if r.temperature <= 1e-4 {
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
                    let probs = finalize_scaled_probs_min_p(cands, r.top_p, r.top_k, mp);
                    out.push(sample_from_probs(&probs, &mut r.rng_state));
                    continue;
                }
            }
            let row_logits = self.download_logits_row(i)?;
            out.push(sample_from_logits_penalized_min_p(
                &row_logits,
                r.temperature,
                r.top_p,
                r.top_k,
                mp,
                r.repetition_penalty,
                r.recent_tokens,
                &mut r.rng_state,
            ));
        }
        Ok(out)
    }

    pub fn adaptive_rebalance(&mut self, max_swaps: usize) -> Result<TideBulkRebalanceReport> {
        self.pager
            .adaptive_bulk_rebalance(max_swaps, 1.35, 0.75, self.compute_stream)
    }

    pub fn expert_map(&self, busy: bool, since: u64, events_since: u64) -> ExpertMap {
        let mut extra = vec![
            ("kv_pages", self.kv_pool.used_page_count() as f64),
            ("kv_cap", self.kv_pool.total_pages as f64),
            ("mtp_depth", self.mtp_depth as f64),
            ("mtp_confidence", crate::mtp::mtp_confidence() as f64),
        ];
        if self.vram_pressure.enabled {
            let ps = self.vram_pressure_stats();
            extra.push(("vram_yielded_slots", ps.yielded_slots as f64));
            extra.push(("vram_shrinks", ps.shrinks as f64));
            extra.push(("vram_regrows", ps.regrows as f64));
        }
        self.pager
            .snapshot_expert_map(busy, since, events_since, extra)
    }
}
