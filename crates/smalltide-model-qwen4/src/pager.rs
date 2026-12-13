//! 3-Tier TideLM Adaptive NVFP4 Expert Pager for Qwen4-35B-A3B (CUDA & ROCm HIP!).
//!
//! Tiers (`1,773,568 B` = `1.691 MiB` per NVFP4 expert slab; `10,240` experts = `16.91 GiB` total):
//! - **Tier-0a (VRAM Resident Pool)**: Fixed high-speed GPU pool holding `N_vram` hot experts
//!   (`10,240` = 100% resident on RTX PRO 6000 96 GB; `~7,000` = 68.4% on RX 9070 XT 16 GB!).
//! - **Tier-0b (VRAM Rescue Ring)**: `R` scratch slots (`R = 32` -> `54 MiB`) inside the SAME
//!   contiguous GPU `expert_pool` buffer so misses DMA straight from RAM/NVMe -> Rescue Ring
//!   and execute through the exact same `slot_table` indirection with **100% exact accuracy**!
//! - **Tier-1 (Host RAM Warm Pool)**: Configurable RAM cache (`ram_budget_mb`, e.g. `4096 MiB`
//!   = `~2,420` experts on a 16 GB RAM PC -> **92.7% combined VRAM+RAM**!).
//! - **Tier-2 (NVMe Cold Tail)**: `experts_nvfp4.stide` read via `StidePackReader` (`NO_BUFFERING`).
//! - **Adaptive Bulk Load**: Tracks exact EMA activation heat per `(layer, expert)` and promotes
//!   newly hot experts into Tier-0a VRAM during idle/post-prefill windows!

use crate::config::Qwen4Config;
use serde::{Deserialize, Serialize};
use smalltide_core::{
    ComputeBackend, DeviceBuf, DType, Event, ExpertId, PhysicalLayerId, PinnedBuf, Result,
    SmallTideError, Stream,
};
use smalltide_io::stide_pack::{ExpertSlabLayout, StidePackReader};
use smalltide_io::win_direct_io::AlignedBuffer;
use smalltide_tide::expert_map::{
    EventLog, ExpertMap, RouteLog, ABSENT, EV_ADAPT, EV_RESCUE, HOT, RESIDENT,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub const MISSING_SLOT: u32 = 0xFFFF_FFFF;

// ---- Mapped coherent route/token ring ----
// Zero-copy GPU->host transport replacing per-layer `memcpy_d2h_sync` route readbacks and
// final token-id D2H: GPU writes payload into mapped host memory, fences system-scope,
// then publishes a monotonic `ready_seq`; host waits on `route_ready_event` and verifies
// `ready_seq` (500 ms timeout fallback to the classic D2H sync path).
// Layout must match `smalltide_qwen4_{route,token}_publish_f32` in qwen4_ops.{hip,cuh}.
pub const MAPPED_RING_STEPS: usize = 8;
pub const MAPPED_LAYER_STRIDE: usize = 512;
pub const MAPPED_READY_OFF: usize = 448;
pub const MAPPED_FINAL_BYTES: usize = 128;
pub const MAPPED_FINAL_READY_OFF: usize = 64;

pub struct MappedRingState {
    pub dev: DeviceBuf,
    pub pinned: PinnedBuf,
    pub num_layers: usize,
    pub final_off: usize,
    pub step_stride: usize,
    pub seq: u64,
    pub timeouts: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Qwen4RescueMode {
    /// Rescue missed experts whose routing weight >= `rescue_threshold` (plus MUST >= `rescue_must_threshold`).
    Threshold,
    /// Rescue 100% of every missed expert (0% skipped routing weight).
    Exact,
    /// Never rescue inline (except safety floor if all 8 experts for a row missed); rely on adaptive promotion.
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct Qwen4PriorsFile {
    num_layers: usize,
    num_experts: usize,
    tokens: u64,
    weights: Vec<Vec<f32>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExpertTier {
    VramResident(u32),
    RamWarm(usize),
    NvmeCold,
}

#[derive(Debug, Clone)]
pub struct Qwen4TidePagerConfig {
    /// Maximum VRAM budget for the NVFP4 expert pool (in MiB). `0` = auto-fit (100% if fits,
    /// otherwise `free_vram - headroom`).
    pub vram_budget_mb: usize,
    /// Maximum System RAM budget for Tier-1 warm expert pool (in MiB). E.g. `6144` on 16 GB RAM PCs.
    pub ram_budget_mb: usize,
    /// Number of rescue-ring slots appended to the VRAM pool (default `48` = `81 MiB`).
    pub rescue_ring_slots: usize,
    /// Reserve headroom in VRAM when auto-sizing (in MiB, default `1024`).
    pub vram_headroom_mb: usize,
    /// Inline miss rescue policy on paged GPUs (default `Threshold`).
    pub rescue_mode: Qwen4RescueMode,
    /// Minimum routing weight to rescue a missed expert in `Threshold` mode (default `0.10`).
    pub rescue_threshold: f32,
    /// Always rescue dominant missed experts >= this routing weight regardless of budget (default `0.25`).
    pub rescue_must_threshold: f32,
    /// Max non-MUST inline rescues per forward step across all 40 layers (`0` = unlimited, default `160`).
    pub rescue_budget: usize,
    /// Persist learned routing priors to `<model_dir>/tide_priors.json` for warm starts.
    pub priors_update: bool,
}

impl Default for Qwen4TidePagerConfig {
    fn default() -> Self {
        Self {
            vram_budget_mb: 0,
            ram_budget_mb: 6144,
            rescue_ring_slots: 48,
            vram_headroom_mb: 1024,
            rescue_mode: Qwen4RescueMode::Threshold,
            rescue_threshold: 0.10,
            rescue_must_threshold: 0.25,
            rescue_budget: 160,
            priors_update: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4PagerStats {
    pub total_experts: usize,
    pub vram_resident: usize,
    pub ram_warm: usize,
    pub nvme_cold: usize,
    pub rescue_ring_slots: usize,
    pub slab_bytes: usize,
    pub vram_hits: u64,
    pub ram_rescues: u64,
    pub nvme_rescues: u64,
    pub rescues_skipped: u64,
    pub routed_weight_total: f64,
    pub routed_weight_skipped: f64,
    pub bulk_promotions: u64,
}

#[derive(Debug, Clone, Default)]
pub struct Qwen4BulkRebalanceReport {
    pub promoted: usize,
    pub from_ram: usize,
    pub from_nvme: usize,
    pub elapsed_ms: f64,
}

/// On-disk NVFP4 `.stide` reader wrapper.
pub struct Qwen4ExpertDatabase {
    pub reader: StidePackReader,
    pub layout: ExpertSlabLayout,
    pub num_layers: usize,
    pub num_experts: usize,
}

impl Qwen4ExpertDatabase {
    pub fn open(cfg: &Qwen4Config, stide_path: &Path) -> Result<Self> {
        let layout = ExpertSlabLayout::for_nvfp4(cfg.hidden_size, cfg.moe_intermediate_size);
        Self::open_with_layout(layout, cfg.num_hidden_layers, cfg.num_experts, stide_path)
    }

    pub fn open_with_layout(
        layout: ExpertSlabLayout,
        num_layers: usize,
        num_experts: usize,
        stide_path: &Path,
    ) -> Result<Self> {
        let reader = StidePackReader::open(stide_path)?;
        Ok(Self {
            reader,
            layout,
            num_layers,
            num_experts,
        })
    }

    pub fn read_slab(&self, layer: usize, expert: usize, dst: &mut AlignedBuffer) -> Result<()> {
        let id = ExpertId {
            layer: PhysicalLayerId(layer as u16),
            expert: expert as u16,
        };
        self.reader.read_expert_direct(id, dst)?;
        Ok(())
    }
}

/// Result of `try_stage_rescues_split` for one MoE layer.
#[derive(Debug, Clone, Copy, Default)]
pub struct StagedRescues {
    /// Total missed experts staged (in-place LRU admissions + temporary ring rescues).
    pub n_mapped: usize,
    /// Missed experts admitted permanently in-place into unused LRU VRAM slots.
    pub n_in_place: usize,
    /// Missed experts staged into temporary rescue ring slots (when misses exceed unused resident slots).
    pub n_ring_spill: usize,
}

/// 3-Tier TideLM Adaptive NVFP4 Expert Pager (generic over `B: ComputeBackend`).
pub struct Qwen4TidePager<B: ComputeBackend> {
    backend: Arc<B>,
    db: Option<Qwen4ExpertDatabase>,
    stide_path: PathBuf,
    layout: ExpertSlabLayout,
    pub expert_dtype: DType,
    pub cfg_rescue_ring_slots: usize,
    cfg_ram_budget_mb: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub slab_bytes: usize,
    /// Single contiguous VRAM pool: `[0..vram_cap]` resident + `[vram_cap..vram_cap+ring_cap]` rescue ring!
    pub expert_pool: DeviceBuf,
    pub vram_cap: usize,
    pub ring_cap: usize,
    /// Per-layer GPU `slot_table [num_experts]` (`u32`, `MISSING_SLOT` if not in VRAM).
    pub slot_tables_gpu: Vec<DeviceBuf>,
    /// Mirror of GPU slot tables on host (`[layer][expert] -> slot or MISSING_SLOT`).
    slot_tables_host: Vec<Vec<u32>>,
    /// Dedicated 1 KB GPU slot tables for 2-Pass Hit/Rescue compute-DMA overlap:
    /// - `rescue_only_st_gpu`: maps ONLY rescued misses -> target VRAM/ring slots (`MISSING_SLOT` elsewhere)
    /// - `merged_st_gpu`: union of resident hits + rescued misses (and swapped in 0 ns to `slot_tables_gpu[layer]` on in-place LRU!)
    pub rescue_only_st_gpu: DeviceBuf,
    pub merged_st_gpu: DeviceBuf,
    rescue_only_st_host: Vec<u32>,
    merged_st_host: Vec<u32>,
    /// True when ALL `num_layers * num_experts` have a permanent read-only backing copy in Tier-1 RAM,
    /// enabling zero-D2H, zero-throwaway In-Place Per-Layer LRU Paged Experts (like SGLang Paged Experts + 2-Pass overlap!).
    pub all_ram_backed: bool,
    /// Permanent Tier-1 RAM slot index per `(layer, expert)` (`MISSING_SLOT` if not RAM-backed).
    ram_backing: Vec<Vec<u32>>,
    /// Monotonic per-layer step clock + last-used timestamp per `(layer, expert)` for O(1) LRU victim selection.
    lru_clock: u64,
    last_used: Vec<Vec<u64>>,
    /// Reverse map of Tier-0a resident slots (`slot -> (layer, expert)`).
    vram_slot_owner: Vec<Option<(usize, usize)>>,
    /// Tier-1 Host RAM warm slabs: pinned chunks (zero-copy PCIe DMA!) + optional pageable overflow.
    ram_pinned_chunks: Vec<(PinnedBuf, usize)>,
    ram_pinned_cap: usize,
    ram_pageable: Vec<u8>,
    _ram_cap: usize,
    ram_slot_owner: Vec<Option<(usize, usize)>>,
    /// Location of every `(layer, expert)` across the 3 tiers.
    tier_map: Vec<Vec<ExpertTier>>,
    /// Exponential moving average heat score per `(layer, expert)` for TideLM adaptive loading.
    heat: Vec<Vec<f32>>,
    /// Persistent routing prior accumulator (saved to `<model_dir>/tide_priors.json`).
    priors_path: Option<PathBuf>,
    pub priors_update: bool,
    priors_tokens: u64,
    priors_dirty_tokens: u64,
    priors_weights: Vec<Vec<f64>>,
    /// Inline rescue policy (matching Inkling-2 TideLM streaming balance).
    pub rescue_mode: Qwen4RescueMode,
    pub rescue_threshold: f32,
    pub rescue_must_threshold: f32,
    pub rescue_budget: usize,
    step_rescues_used: usize,
    /// Per-step count of inline `Tier-2 NVMe` rescues (capped separately from fast pinned-RAM DMA rescues).
    nvme_step_rescues_used: usize,
    /// Dedicated async H2D copy stream + events for 2-stream compute/copy overlap (`shared_mlp` || rescue DMA).
    pub copy_stream: Stream,
    pub route_ready_event: Event,
    pub rescue_done_event: Event,
    /// Pinned DMA staging buffer for H2D NVMe rescue, pageable fallback & bulk loads.
    dma_pinned: PinnedBuf,
    dma_pinned_slots: usize,
    /// Double-buffered pinned buffer for slot_table updates (`2 * num_experts * 4`):
    /// slot 0 (`off = 0`) = `ensure_routed_in_vram`, slot 1 (`off = num_experts * 4`) = `clear_rescues`
    /// so `clear_rescues` NEVER overwrites an in-flight `ensure_routed_in_vram` H2D copy!
    slot_update_pinned: PinnedBuf,
    /// Dedicated pinned buffer for uploading per-row renormalized prefill routing weights (`4096 * 64` = 256 KiB).
    route_renorm_pinned: PinnedBuf,
    /// Scratch aligned buffer for `NO_BUFFERING` NVMe reads.
    nvme_buf: AlignedBuffer,
    /// True when 100% of experts fit in Tier-0a VRAM (fast static path: 0 rescue overhead!).
    pub all_resident: bool,
    pub stats: Qwen4PagerStats,
    pub vram_bytes: usize,
    /// Live `/expert-map` telemetry (routes captured ONLY when `watch_routes` is enabled).
    pub watch_routes: bool,
    /// Zero-copy mapped coherent route/token ring (default ON for HIP; `SMALLTIDE_MAPPED_RING=0` disables).
    pub mapped_ring: Option<MappedRingState>,
    /// `(seq, step-slot device slice)` of the in-flight forward pass, set by `ring_begin_step`.
    pub ring_current: Option<(u64, DeviceBuf)>,
    pub events: EventLog,
    pub routes: RouteLog,
    pending_route: Vec<(u16, f32, bool)>,
}

impl<B: ComputeBackend> Qwen4TidePager<B> {
    pub fn initialize(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        stide_path: &Path,
        expert_dtype: DType,
        pager_cfg: &Qwen4TidePagerConfig,
        copy_stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let layout = crate::packer::qwen4_slab_layout(cfg, expert_dtype);
        let num_layers = cfg.num_hidden_layers;
        let num_experts = cfg.num_experts;
        let total_experts = num_layers * num_experts;
        let slab_bytes = layout.aligned_slab_bytes;

        // Determine VRAM capacity for NVFP4 expert pool.
        let vram_budget_bytes = if pager_cfg.vram_budget_mb > 0 {
            pager_cfg.vram_budget_mb * 1024 * 1024
        } else {
            let info = backend.device_info()?;
            let headroom = pager_cfg.vram_headroom_mb * 1024 * 1024;
            info.free_vram_bytes.saturating_sub(headroom)
        };

        // Determine VRAM capacity for NVFP4 expert pool, with graceful OOM step-down backoff.
        // On Windows WDDM / WSL2 GPU-PV or display-attached 24 GB GPUs (e.g. RTX 3090/4090),
        // `cuMemGetInfo` can report enough free VRAM for a single 16.91 GiB contiguous pool
        // while `cuMemAlloc` fails with `CUDA_ERROR_OUT_OF_MEMORY` (`CUresult=2`) due to
        // host display/WDDM contiguous allocation limits or fragmentation. Stepping down by
        // 512 MiB per retry falls back smoothly to ~90-97% VRAM + Tier-1 In-Place LRU instead
        // of panicking at startup!
        let all_bytes = total_experts * slab_bytes;
        let min_vram_cap = num_layers * 8;
        let backoff_step_bytes: usize = 512 * 1024 * 1024;
        let mut budget_bytes = vram_budget_bytes;
        let (expert_pool, all_resident, vram_cap, ring_cap, pool_bytes) = loop {
            let all_res = budget_bytes >= all_bytes;
            let (cap, ring) = if all_res {
                (total_experts, 0usize)
            } else {
                let ring = pager_cfg.rescue_ring_slots.max(16);
                let ring_bytes = ring * slab_bytes;
                let avail_for_res = budget_bytes.saturating_sub(ring_bytes);
                let cap = (avail_for_res / slab_bytes)
                    .min(total_experts)
                    .max(min_vram_cap);
                (cap, ring)
            };
            let pool_slots = cap + ring;
            let pool_bytes = pool_slots * slab_bytes;
            match backend.alloc_device(pool_bytes) {
                Ok(buf) => break (buf, all_res, cap, ring, pool_bytes),
                Err(err) => {
                    if cap <= min_vram_cap {
                        return Err(err);
                    }
                    let next_budget = pool_bytes.saturating_sub(backoff_step_bytes);
                    eprintln!(
                        "[qwen4-tide] VRAM pool alloc ({:.2} GiB, {} slots) failed ({err}); stepping down to {:.2} GiB and retrying...",
                        pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                        pool_slots,
                        next_budget as f64 / (1024.0 * 1024.0 * 1024.0),
                    );
                    budget_bytes = next_budget;
                }
            }
        };
        let mut vram_bytes = pool_bytes;

        let mut slot_tables_gpu = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            slot_tables_gpu.push(backend.alloc_device(num_experts * 4)?);
            vram_bytes += num_experts * 4;
        }
        let rescue_only_st_gpu = backend.alloc_device(num_experts * 4)?;
        let merged_st_gpu = backend.alloc_device(num_experts * 4)?;
        vram_bytes += 2 * num_experts * 4;
        let rescue_only_st_host = vec![MISSING_SLOT; num_experts];
        let merged_st_host = vec![MISSING_SLOT; num_experts];

        // Tier-1 RAM warm pool: allocate pinned 128-slab chunks (~216 MiB each) for zero-copy PCIe DMA,
        // falling back to pageable RAM only if the OS pinned-memory cap is reached.
        // When `ram_budget_mb` can hold ALL `total_experts` (~17 GiB for NVFP4 on 32 GB+ RAM hosts),
        // we back EVERY expert in Tier-1 RAM (`all_ram_backed = true`), enabling zero-D2H In-Place
        // Per-Layer LRU Paged Experts directly inside the 2-Pass Compute-DMA overlap path!
        const RAM_CHUNK_SLOTS: usize = 128;
        let overflow = total_experts.saturating_sub(vram_cap);
        let max_by_budget = (pager_cfg.ram_budget_mb * 1024 * 1024) / slab_bytes;
        let all_ram_backed = !all_resident && max_by_budget >= total_experts;
        let ram_cap = if overflow == 0 || pager_cfg.ram_budget_mb == 0 {
            0
        } else if all_ram_backed {
            total_experts
        } else {
            max_by_budget.min(overflow)
        };
        let mut ram_backing = vec![vec![MISSING_SLOT; num_experts]; num_layers];
        let mut last_used = vec![vec![0u64; num_experts]; num_layers];
        let lru_clock: u64 = 1000;
        let mut ram_pinned_chunks: Vec<(PinnedBuf, usize)> = Vec::new();
        let mut ram_pinned_cap = 0usize;
        let mut rem_ram = ram_cap;
        while rem_ram > 0 {
            let take = rem_ram.min(RAM_CHUNK_SLOTS);
            match backend.alloc_pinned(take * slab_bytes) {
                Ok(pb) => {
                    ram_pinned_chunks.push((pb, take));
                    ram_pinned_cap += take;
                    rem_ram -= take;
                }
                Err(_) => break,
            }
        }
        let mut ram_pageable = vec![0u8; ram_cap.saturating_sub(ram_pinned_cap) * slab_bytes];
        let mut ram_slot_owner = vec![None; ram_cap];

        let dma_pinned_slots = 16usize.max(ring_cap.min(32));
        let dma_pinned = backend.alloc_pinned(dma_pinned_slots * slab_bytes)?;
        // 3x slots: [0] rescue_only_st_gpu, [1] merged_st_gpu, [2] commit_in_place_lru spillover (zero races!).
        let slot_update_pinned = backend.alloc_pinned(3 * num_experts * 4)?;
        let nvme_buf = AlignedBuffer::alloc(slab_bytes)?;

        let mut slot_tables_host = vec![vec![MISSING_SLOT; num_experts]; num_layers];
        let mut vram_slot_owner = vec![None; vram_cap];
        let mut tier_map = vec![vec![ExpertTier::NvmeCold; num_experts]; num_layers];
        let mut heat = vec![vec![0.0f32; num_experts]; num_layers];

        // Load persisted routing priors (`<model_dir>/tide_priors.json` or fallback `profiles/qwen4-35b-a3b-priors.json`)
        // so 16 GB startups begin ALREADY warmed up instead of cold uniform placement!
        let priors_path = stide_path.parent().map(|d| d.join("tide_priors.json"));
        let mut priors_tokens: u64 = 0;
        let mut priors_weights = vec![vec![0.0f64; num_experts]; num_layers];
        let mut loaded_priors = false;
        let candidate_paths: Vec<PathBuf> = [
            priors_path.clone(),
            Some(PathBuf::from("profiles/qwen4-35b-a3b-priors.json")),
        ]
        .into_iter()
        .flatten()
        .collect();
        // Load warm-start priors even when initially all_resident so elastic KV shrinks on
        // 24-32 GB cards immediately know which cold tail experts to evict first.
        for cand in candidate_paths {
            if let Ok(raw) = std::fs::read_to_string(&cand) {
                if let Ok(pf) = serde_json::from_str::<Qwen4PriorsFile>(&raw) {
                    if pf.num_layers == num_layers
                        && pf.num_experts == num_experts
                        && pf.weights.len() == num_layers
                        && pf.weights.iter().all(|r| r.len() == num_experts)
                        && pf.tokens > 0
                    {
                        priors_tokens = pf.tokens;
                        for l in 0..num_layers {
                            let max_w = pf.weights[l]
                                .iter()
                                .copied()
                                .fold(0.0f32, f32::max)
                                .max(1e-6);
                            for e in 0..num_experts {
                                let w = pf.weights[l][e].max(0.0);
                                priors_weights[l][e] = w as f64;
                                // Gentle initial heat seed so Turn 1 doesn't churn proven hot experts.
                                heat[l][e] = (w / max_w) * 4.0;
                            }
                        }
                        loaded_priors = true;
                        if !all_resident {
                            eprintln!(
                                "[qwen4-tide] Loaded warm-start routing priors from {} ({} tokens)",
                                cand.display(),
                                priors_tokens
                            );
                        }
                        break;
                    }
                }
            }
        }

        // Compute planned initial tier per `(layer, exp)`: 0 = VRAM, 1 = RAM, 2 = NVMe.
        let mut planned_tier = vec![vec![2u8; num_experts]; num_layers];
        if all_resident {
            for row in &mut planned_tier {
                row.fill(0);
            }
        } else if loaded_priors {
            // Guarantee top-8 hottest experts per layer in VRAM, then rank all remaining globally by prior weight!
            let mut vram_left = vram_cap;
            let mut ranked: Vec<(f64, usize, usize)> = Vec::with_capacity(total_experts);
            for l in 0..num_layers {
                let mut layer_ord: Vec<(f64, usize)> = (0..num_experts)
                    .map(|e| (priors_weights[l][e], e))
                    .collect();
                layer_ord.sort_by(|a, b| b.0.total_cmp(&a.0));
                for (rank, &(w, e)) in layer_ord.iter().enumerate() {
                    if rank < 8 && vram_left > 0 {
                        planned_tier[l][e] = 0;
                        vram_left -= 1;
                    } else {
                        ranked.push((w, l, e));
                    }
                }
            }
            ranked.sort_by(|a, b| b.0.total_cmp(&a.0));
            let mut ram_left = ram_cap;
            for &(_, l, e) in &ranked {
                if vram_left > 0 {
                    planned_tier[l][e] = 0;
                    vram_left -= 1;
                } else if ram_left > 0 {
                    planned_tier[l][e] = 1;
                    ram_left -= 1;
                } else {
                    break;
                }
            }
        } else {
            let per_layer_vram = vram_cap / num_layers;
            let extra_vram = vram_cap % num_layers;
            let per_layer_ram = if num_layers > 0 { ram_cap / num_layers } else { 0 };
            let extra_ram = if num_layers > 0 { ram_cap % num_layers } else { 0 };
            let mut v_rem = vram_cap;
            let mut r_rem = ram_cap;
            for l in 0..num_layers {
                let n_v = (per_layer_vram + usize::from(l < extra_vram)).min(v_rem);
                let n_r = (per_layer_ram + usize::from(l < extra_ram)).min(r_rem);
                for e in 0..n_v {
                    planned_tier[l][e] = 0;
                }
                for e in n_v..(n_v + n_r).min(num_experts) {
                    planned_tier[l][e] = 1;
                }
                v_rem -= n_v;
                r_rem -= n_r;
            }
        }

        let mut v_cursor = 0usize;
        let mut r_cursor = 0usize;

        eprintln!(
            "[qwen4-tide] Loading experts: Tier-0 VRAM = {}/{} ({:.1}%, {:.2} GiB{}) | Tier-1 RAM = {} ({:.2} GiB, {} pinned{}) | Tier-2 NVMe = {} | rescue={:?}(t={:.2}, must={:.2}, budget={})",
            vram_cap,
            total_experts,
            100.0 * vram_cap as f64 / total_experts as f64,
            pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if ring_cap > 0 { format!(" + {ring_cap} ring") } else { String::new() },
            ram_cap,
            (ram_cap * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            ram_pinned_cap,
            if all_ram_backed { ", in-place LRU" } else { "" },
            if all_ram_backed { 0 } else { total_experts.saturating_sub(vram_cap + ram_cap) },
            pager_cfg.rescue_mode,
            pager_cfg.rescue_threshold,
            pager_cfg.rescue_must_threshold,
            pager_cfg.rescue_budget,
        );

        // Seed initial LRU timestamps from prior heat so initial evictions always pick cold tail experts first.
        for l in 0..num_layers {
            for e in 0..num_experts {
                last_used[l][e] = (heat[l][e].max(0.0) * 100.0) as u64;
            }
        }

        // Stream in batches of `dma_pinned_slots` into VRAM using buffered sequential `std::fs::File`
        // (populates OS Standby RAM cache so repeat starts load in ~2-3s instead of re-reading slow USB/NVMe!).
        // On-demand Tier-2 rescues still use `db.reader` (`FILE_FLAG_NO_BUFFERING`) to keep 16 GB RAM PCs lean.
        use std::io::{Read as _, Seek as _, SeekFrom};
        let mut bulk_file = std::fs::File::open(stide_path)?;
        let mut toc_hdr = vec![0u8; 16 + total_experts * 16];
        bulk_file.read_exact(&mut toc_hdr)?;
        let slab_offset = |layer: usize, exp: usize| -> u64 {
            let idx = layer * num_experts + exp;
            let o = 16 + idx * 16;
            u64::from_le_bytes(toc_hdr[o..o + 8].try_into().unwrap())
        };
        let mut cur_file_pos = toc_hdr.len() as u64;

        let mut batch_slots: Vec<(usize, usize, usize)> = Vec::with_capacity(dma_pinned_slots);
        for layer in 0..num_layers {
            for exp in 0..num_experts {
                let target_tier = planned_tier[layer][exp];
                if all_ram_backed {
                    // Single 100% sequential pass: every expert lands in its permanent Tier-1 RAM backing slot,
                    // and hot `target_tier == 0` experts are also copied straight into Tier-0a VRAM!
                    let rslot = r_cursor;
                    r_cursor += 1;
                    let off = slab_offset(layer, exp);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    if rslot < ram_pinned_cap {
                        let ci = rslot / RAM_CHUNK_SLOTS;
                        let si = rslot % RAM_CHUNK_SLOTS;
                        unsafe {
                            let dst = backend.pinned_as_mut_slice(ram_pinned_chunks[ci].0)?;
                            bulk_file.read_exact(&mut dst[si * slab_bytes..(si + 1) * slab_bytes])?;
                        }
                    } else {
                        let pi = rslot - ram_pinned_cap;
                        bulk_file.read_exact(&mut ram_pageable[pi * slab_bytes..(pi + 1) * slab_bytes])?;
                    }
                    cur_file_pos += slab_bytes as u64;
                    ram_slot_owner[rslot] = Some((layer, exp));
                    ram_backing[layer][exp] = rslot as u32;

                    if target_tier == 0 && v_cursor < vram_cap {
                        let slot = v_cursor;
                        v_cursor += 1;
                        if rslot < ram_pinned_cap {
                            let ci = rslot / RAM_CHUNK_SLOTS;
                            let si = rslot % RAM_CHUNK_SLOTS;
                            backend.memcpy_h2d_async(
                                expert_pool,
                                slot * slab_bytes,
                                ram_pinned_chunks[ci].0,
                                si * slab_bytes,
                                slab_bytes,
                                copy_stream,
                            )?;
                        } else {
                            let bi = batch_slots.len();
                            let pi = rslot - ram_pinned_cap;
                            unsafe {
                                let dst = backend.pinned_as_mut_slice(dma_pinned)?;
                                dst[bi * slab_bytes..(bi + 1) * slab_bytes].copy_from_slice(
                                    &ram_pageable[pi * slab_bytes..(pi + 1) * slab_bytes],
                                );
                            }
                            batch_slots.push((layer, exp, slot));
                            if batch_slots.len() == dma_pinned_slots {
                                for (k, &(_l, _e, sl)) in batch_slots.iter().enumerate() {
                                    backend.memcpy_h2d_async(
                                        expert_pool,
                                        sl * slab_bytes,
                                        dma_pinned,
                                        k * slab_bytes,
                                        slab_bytes,
                                        copy_stream,
                                    )?;
                                }
                                backend.sync_stream(copy_stream)?;
                                batch_slots.clear();
                            }
                        }
                        slot_tables_host[layer][exp] = slot as u32;
                        vram_slot_owner[slot] = Some((layer, exp));
                        tier_map[layer][exp] = ExpertTier::VramResident(slot as u32);
                    } else {
                        tier_map[layer][exp] = ExpertTier::RamWarm(rslot);
                    }
                } else if target_tier == 0 && v_cursor < vram_cap {
                    let slot = v_cursor;
                    v_cursor += 1;
                    let off = slab_offset(layer, exp);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    let bi = batch_slots.len();
                    unsafe {
                        let dst = backend.pinned_as_mut_slice(dma_pinned)?;
                        bulk_file.read_exact(&mut dst[bi * slab_bytes..(bi + 1) * slab_bytes])?;
                    }
                    cur_file_pos += slab_bytes as u64;
                    batch_slots.push((layer, exp, slot));
                    slot_tables_host[layer][exp] = slot as u32;
                    vram_slot_owner[slot] = Some((layer, exp));
                    tier_map[layer][exp] = ExpertTier::VramResident(slot as u32);

                    if batch_slots.len() == dma_pinned_slots {
                        let first_slot = batch_slots[0].2;
                        let contiguous = batch_slots
                            .iter()
                            .enumerate()
                            .all(|(k, &(_, _, sl))| sl == first_slot + k);
                        if contiguous {
                            backend.memcpy_h2d_async(
                                expert_pool,
                                first_slot * slab_bytes,
                                dma_pinned,
                                0,
                                batch_slots.len() * slab_bytes,
                                copy_stream,
                            )?;
                        } else {
                            for (k, &(_l, _e, sl)) in batch_slots.iter().enumerate() {
                                backend.memcpy_h2d_async(
                                    expert_pool,
                                    sl * slab_bytes,
                                    dma_pinned,
                                    k * slab_bytes,
                                    slab_bytes,
                                    copy_stream,
                                )?;
                            }
                        }
                        backend.sync_stream(copy_stream)?;
                        batch_slots.clear();
                    }
                } else if target_tier == 1 && r_cursor < ram_cap {
                    let rslot = r_cursor;
                    r_cursor += 1;
                    let off = slab_offset(layer, exp);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    if rslot < ram_pinned_cap {
                        let ci = rslot / RAM_CHUNK_SLOTS;
                        let si = rslot % RAM_CHUNK_SLOTS;
                        unsafe {
                            let dst = backend.pinned_as_mut_slice(ram_pinned_chunks[ci].0)?;
                            bulk_file.read_exact(&mut dst[si * slab_bytes..(si + 1) * slab_bytes])?;
                        }
                    } else {
                        let pi = rslot - ram_pinned_cap;
                        bulk_file.read_exact(&mut ram_pageable[pi * slab_bytes..(pi + 1) * slab_bytes])?;
                    }
                    cur_file_pos += slab_bytes as u64;
                    ram_slot_owner[rslot] = Some((layer, exp));
                    tier_map[layer][exp] = ExpertTier::RamWarm(rslot);
                }
            }
        }
            if !batch_slots.is_empty() {
            for (k, &(_l, _e, sl)) in batch_slots.iter().enumerate() {
                backend.memcpy_h2d_async(
                    expert_pool,
                    sl * slab_bytes,
                    dma_pinned,
                    k * slab_bytes,
                    slab_bytes,
                    copy_stream,
                )?;
            }
            backend.sync_stream(copy_stream)?;
            batch_slots.clear();
        } else if all_ram_backed {
            backend.sync_stream(copy_stream)?;
        }

        // Upload all 40 slot tables to GPU.
        for layer in 0..num_layers {
            unsafe {
                let dst = backend.pinned_as_mut_slice(slot_update_pinned)?;
                let src = std::slice::from_raw_parts(
                    slot_tables_host[layer].as_ptr() as *const u8,
                    num_experts * 4,
                );
                dst[..num_experts * 4].copy_from_slice(src);
            }
            backend.memcpy_h2d_async(
                slot_tables_gpu[layer],
                0,
                slot_update_pinned,
                0,
                num_experts * 4,
                copy_stream,
            )?;
            backend.sync_stream(copy_stream)?;
        }

        let stats = Qwen4PagerStats {
            total_experts,
            vram_resident: v_cursor,
            ram_warm: r_cursor,
            nvme_cold: total_experts.saturating_sub(v_cursor + r_cursor),
            rescue_ring_slots: ring_cap,
            slab_bytes,
            ..Default::default()
        };
        eprintln!(
            "[qwen4-tide] Ready in {:.2}s (all_resident={}, in_place_lru={})",
            t0.elapsed().as_secs_f64(),
            all_resident,
            all_ram_backed
        );

        drop(bulk_file);
        // Only open `FILE_FLAG_NO_BUFFERING` direct NVMe reader when Tier-2 NVMe rescues are needed
        // (avoids invalidating Windows Standby RAM cache when `all_resident` or `all_ram_backed`!).
        let db = if all_resident || all_ram_backed {
            None
        } else {
            Some(Qwen4ExpertDatabase::open_with_layout(
                layout,
                num_layers,
                num_experts,
                stide_path,
            )?)
        };

        let route_ready_event = backend.create_event()?;
        let rescue_done_event = backend.create_event()?;
        let route_renorm_pinned = backend.alloc_pinned(4096 * 64)?;

        let backend_is_hip = backend.device_info().map_or(false, |i| i.backend_name == "hip");
        let ring_wanted = match std::env::var("SMALLTIDE_MAPPED_RING") {
            Ok(v) => {
                let s = v.trim().to_ascii_lowercase();
                !(s.is_empty() || matches!(s.as_str(), "0" | "false" | "off" | "no"))
            }
            Err(_) => backend_is_hip,
        };
        let mapped_ring = if ring_wanted {
            let final_off = num_layers * MAPPED_LAYER_STRIDE;
            let step_stride = final_off + MAPPED_FINAL_BYTES;
            let ring_bytes = step_stride * MAPPED_RING_STEPS;
            match backend.alloc_host_signal(ring_bytes) {
                Ok((dev, pinned)) => {
                    if let Ok(sl) = unsafe { backend.pinned_as_mut_slice(pinned) } {
                        sl.fill(0);
                    }
                    eprintln!(
                        "[qwen4-tide] mapped coherent route ring enabled ({} steps x {} B, {} layers)",
                        MAPPED_RING_STEPS, step_stride, num_layers
                    );
                    Some(MappedRingState {
                        dev,
                        pinned,
                        num_layers,
                        final_off,
                        step_stride,
                        seq: 0,
                        timeouts: 0,
                    })
                }
                Err(e) => {
                    eprintln!("[qwen4-tide] mapped ring alloc failed ({e}); falling back to D2H sync transport");
                    None
                }
            }
        } else {
            None
        };

        Ok(Self {
            backend,
            db,
            stide_path: stide_path.to_path_buf(),
            layout,
            expert_dtype,
            cfg_rescue_ring_slots: pager_cfg.rescue_ring_slots.max(16),
            cfg_ram_budget_mb: pager_cfg.ram_budget_mb,
            num_layers,
            num_experts,
            slab_bytes,
            expert_pool,
            vram_cap,
            ring_cap,
            slot_tables_gpu,
            slot_tables_host,
            rescue_only_st_gpu,
            merged_st_gpu,
            rescue_only_st_host,
            merged_st_host,
            all_ram_backed,
            ram_backing,
            lru_clock,
            last_used,
            vram_slot_owner,
            ram_pinned_chunks,
            ram_pinned_cap,
            ram_pageable,
            _ram_cap: ram_cap,
            ram_slot_owner,
            tier_map,
            heat,
            priors_path,
            priors_update: pager_cfg.priors_update,
            priors_tokens,
            priors_dirty_tokens: 0,
            priors_weights,
            rescue_mode: pager_cfg.rescue_mode,
            rescue_threshold: pager_cfg.rescue_threshold,
            rescue_must_threshold: pager_cfg.rescue_must_threshold,
            rescue_budget: pager_cfg.rescue_budget,
            step_rescues_used: 0,
            nvme_step_rescues_used: 0,
            copy_stream,
            route_ready_event,
            rescue_done_event,
            dma_pinned,
            dma_pinned_slots,
            slot_update_pinned,
            route_renorm_pinned,
            nvme_buf,
            all_resident,
            stats,
            vram_bytes,
            watch_routes: false,
            mapped_ring,
            ring_current: None,
            events: EventLog::default(),
            routes: RouteLog::default(),
            pending_route: Vec::new(),
        })
    }

    /// Starts collecting per-layer top-8 routing picks for a watched decode pass.
    #[inline]
    pub fn begin_watched_route(&mut self) {
        if self.watch_routes {
            self.pending_route.clear();
            self.pending_route.reserve(self.num_layers * 8);
        }
    }

    /// Appends one layer's row-0 top-8 routing picks `[id0..id7, w0..w7]` when watched.
    #[inline]
    pub fn record_layer_route(&mut self, layer: usize, r_host: &[u32; 16]) {
        if !self.watch_routes {
            return;
        }
        for k in 0..8usize {
            let id = r_host[k] as usize;
            let wt = f32::from_bits(r_host[8 + k]);
            if id < self.num_experts {
                self.heat[layer][id] += wt;
                self.pending_route.push((id as u16, wt, false));
            } else {
                self.pending_route.push((0, 0.0, false));
            }
        }
    }

    /// Commits the collected 40x8 picks to `RouteLog` after a watched decode pass.
    #[inline]
    pub fn commit_watched_route(&mut self, lane: usize, pos: usize, token: u32) {
        if self.watch_routes && !self.pending_route.is_empty() {
            let picks = std::mem::take(&mut self.pending_route);
            self.routes.push(lane, pos, token, 8, picks);
        }
    }

    #[inline]
    pub fn layer_slot_table(&self, layer: usize) -> DeviceBuf {
        self.slot_tables_gpu[layer]
    }

    /// Maps a Tier-1 pinned RAM slot index to its `(PinnedBuf, local_slot)` pair (supports
    /// arbitrary chunk sizes when Tier-1 RAM grows dynamically after a VRAM shrink).
    #[inline]
    fn pinned_ram_loc(&self, rslot: usize) -> Option<(PinnedBuf, usize)> {
        let mut off = rslot;
        for &(pb, cap) in &self.ram_pinned_chunks {
            if off < cap {
                return Some((pb, off));
            }
            off -= cap;
        }
        None
    }

    /// Writes `slab_bytes` into Tier-1 RAM slot `rslot` (pinned chunk or pageable fallback).
    fn write_ram_slot(&mut self, rslot: usize, src: &[u8]) -> Result<()> {
        if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(pb)?;
                dst[si * self.slab_bytes..(si + 1) * self.slab_bytes]
                    .copy_from_slice(&src[..self.slab_bytes]);
            }
        } else {
            let pi = rslot - self.ram_pinned_cap;
            self.ram_pageable[pi * self.slab_bytes..(pi + 1) * self.slab_bytes]
                .copy_from_slice(&src[..self.slab_bytes]);
        }
        Ok(())
    }

    /// Queues an async H2D DMA of Tier-1 RAM slot `rslot` -> `expert_pool[dst_vram_off]`.
    /// When `rslot` is in pinned memory (default), this is a **zero-copy direct PCIe DMA** with
    /// zero CPU memcpy and zero `dma_pinned` staging contention!
    fn dma_ram_slot_to_vram(
        &self,
        rslot: usize,
        dst_vram_off: usize,
        dma_used: &mut usize,
        stream: Stream,
    ) -> Result<()> {
        if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
            self.backend.memcpy_h2d_async(
                self.expert_pool,
                dst_vram_off,
                pb,
                si * self.slab_bytes,
                self.slab_bytes,
                stream,
            )
        } else {
            let p_idx = *dma_used % self.dma_pinned_slots;
            if *dma_used > 0 && p_idx == 0 {
                self.backend.sync_stream(stream)?;
            }
            *dma_used += 1;
            let pi = rslot - self.ram_pinned_cap;
            let src = &self.ram_pageable[pi * self.slab_bytes..(pi + 1) * self.slab_bytes];
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes].copy_from_slice(src);
            }
            self.backend.memcpy_h2d_async(
                self.expert_pool,
                dst_vram_off,
                self.dma_pinned,
                p_idx * self.slab_bytes,
                self.slab_bytes,
                stream,
            )
        }
    }

    /// Resets per-step inline rescue budget at the start of a decode / speculative verify pass.
    #[inline]
    pub fn begin_step_rescues(&mut self, rows: usize) {
        self.step_rescues_used = 0;
        self.nvme_step_rescues_used = 0;
        if self.priors_update {
            self.priors_tokens += rows as u64;
            self.priors_dirty_tokens += rows as u64;
        }
    }

    /// Starts a new mapped-ring step (monotonic seq, round-robin slot) and remembers the
    /// current `(seq, step_dev)` for publish/poll within this forward pass.
    pub fn ring_begin_step(&mut self) -> Option<(u64, DeviceBuf)> {
        let ring = self.mapped_ring.as_mut()?;
        ring.seq += 1;
        let seq = ring.seq;
        let slot = (seq as usize) % MAPPED_RING_STEPS;
        let dev = ring.dev.slice(slot * ring.step_stride, ring.step_stride);
        self.ring_current = Some((seq, dev));
        Some((seq, dev))
    }

    pub fn ring_current(&self) -> Option<(u64, DeviceBuf)> {
        self.ring_current
    }

    pub fn ring_final_slot(&self) -> Option<(u64, DeviceBuf)> {
        let ring = self.mapped_ring.as_ref()?;
        let (seq, step_dev) = self.ring_current?;
        Some((seq, step_dev.slice(ring.final_off, MAPPED_FINAL_BYTES)))
    }

    /// Waits (bounded, 500 ms) for `route_ready_event` recorded right after a publish kernel.
    /// Returns `false` on timeout so the caller falls back cleanly to `memcpy_d2h_sync`.
    fn ring_wait_event(&mut self) -> bool {
        let ev = self.route_ready_event;
        let start = Instant::now();
        let mut spins: u32 = 0;
        loop {
            if self.backend.query_event(ev).unwrap_or(false) {
                return true;
            }
            spins = spins.wrapping_add(1);
            if spins % 64 == 0 && start.elapsed().as_millis() > 500 {
                if let Some(r) = self.mapped_ring.as_mut() {
                    r.timeouts += 1;
                }
                return false;
            }
            std::hint::spin_loop();
        }
    }

    fn ring_check_flag(&self, off: usize, seq: u64) -> bool {
        use std::sync::atomic::Ordering;
        let pinned = match self.mapped_ring.as_ref() {
            Some(r) => r.pinned,
            None => return false,
        };
        let sl = match unsafe { self.backend.pinned_as_mut_slice(pinned) } {
            Ok(s) => s,
            Err(_) => return false,
        };
        if off + 8 > sl.len() {
            return false;
        }
        // SAFETY: offsets are 8-byte aligned by construction (512 B / 64 B strides).
        let flag = unsafe { &*(sl.as_ptr().add(off) as *const std::sync::atomic::AtomicU64) };
        flag.load(Ordering::Acquire) == seq
    }

    /// Polls one layer's route slot; returns `[rows, 16]` u32 route layout on success.
    pub fn ring_poll_route(&mut self, layer: usize, rows: usize, seq: u64) -> Option<Vec<u32>> {
        let (pinned, step_stride, num_layers) = {
            let r = self.mapped_ring.as_ref()?;
            (r.pinned, r.step_stride, r.num_layers)
        };
        if rows == 0 || rows > 8 || layer >= num_layers {
            return None;
        }
        let slot = (seq as usize) % MAPPED_RING_STEPS;
        let base = slot * step_stride + layer * MAPPED_LAYER_STRIDE;
        if !self.ring_wait_event() || !self.ring_check_flag(base + MAPPED_READY_OFF, seq) {
            return None;
        }
        let sl = unsafe { self.backend.pinned_as_mut_slice(pinned).ok()? };
        let ids_src = &sl[base..base + 128];
        let wts_src = &sl[base + 128..base + 128 + rows * 8 * 4];
        let mut out = vec![0u32; rows * 16];
        for r in 0..rows {
            for k in 0..8 {
                let id = u16::from_le_bytes([ids_src[(r * 8 + k) * 2], ids_src[(r * 8 + k) * 2 + 1]]);
                out[r * 16 + k] = id as u32;
                let wb = &wts_src[(r * 8 + k) * 4..(r * 8 + k) * 4 + 4];
                out[r * 16 + 8 + k] = u32::from_le_bytes([wb[0], wb[1], wb[2], wb[3]]);
            }
        }
        Some(out)
    }

    /// Polls the final-token slot; returns `(token_ids[..rows], max_logits[..rows])` on success.
    pub fn ring_poll_tokens(&mut self, rows: usize, seq: u64) -> Option<(Vec<u32>, Vec<f32>)> {
        let (pinned, step_stride, final_off) = {
            let r = self.mapped_ring.as_ref()?;
            (r.pinned, r.step_stride, r.final_off)
        };
        if rows == 0 || rows > 8 {
            return None;
        }
        let slot = (seq as usize) % MAPPED_RING_STEPS;
        let base = slot * step_stride + final_off;
        if !self.ring_wait_event() || !self.ring_check_flag(base + MAPPED_FINAL_READY_OFF, seq) {
            return None;
        }
        let sl = unsafe { self.backend.pinned_as_mut_slice(pinned).ok()? };
        let mut ids = Vec::with_capacity(rows);
        let mut vals = Vec::with_capacity(rows);
        for r in 0..rows {
            ids.push(u32::from_le_bytes([
                sl[base + r * 4],
                sl[base + r * 4 + 1],
                sl[base + r * 4 + 2],
                sl[base + r * 4 + 3],
            ]));
            let vb = &sl[base + 32 + r * 4..base + 32 + r * 4 + 4];
            vals.push(f32::from_le_bytes([vb[0], vb[1], vb[2], vb[3]]));
        }
        Some((ids, vals))
    }

    /// Atomically persists learned routing priors to `<model_dir>/tide_priors.json` when enough
    /// new tokens have accumulated (`min_delta_tokens`, e.g. 128).
    pub fn maybe_save_priors(&mut self, min_delta_tokens: u64) {
        if !self.priors_update || self.priors_dirty_tokens < min_delta_tokens {
            return;
        }
        let Some(ref path) = self.priors_path else {
            return;
        };
        let weights: Vec<Vec<f32>> = self
            .priors_weights
            .iter()
            .map(|row| row.iter().map(|&w| w as f32).collect())
            .collect();
        let pf = Qwen4PriorsFile {
            num_layers: self.num_layers,
            num_experts: self.num_experts,
            tokens: self.priors_tokens,
            weights,
        };
        let tmp = path.with_extension("json.tmp");
        if let Ok(json) = serde_json::to_string(&pf) {
            if std::fs::write(&tmp, json).is_ok() {
                if std::fs::rename(&tmp, path).is_ok() {
                    self.priors_dirty_tokens = 0;
                } else {
                    let _ = std::fs::remove_file(&tmp);
                }
            }
        }
    }

    /// Stages missed experts across `rows` rows (`route_host[r*16..r*16+16]`: 8 ids + 8 f32 weights)
    /// into the Tier-0b Rescue Ring on `stream` (`copy_stream`) WITHOUT mutating `slot_tables_gpu[layer]`,
    /// uploading:
    /// - `self.rescue_only_st_gpu` (ONLY rescued misses -> rescue ring slots) for Pass-2 Rescue MoE
    /// - `self.merged_st_gpu` (union of resident VRAM hits + rescued misses) for `moe_post_rows`
    ///
    /// Because `slot_tables_gpu[layer]` stays immutable, `compute_stream` can run Pass-1 VRAM-Hit MoE
    /// completely in parallel with `copy_stream` rescue DMAs, and zero `clear_rescues` H2D is needed!
    ///
    /// Returns `Ok(Some(n_rescued))` when all selected rescues fit in `ring_cap`, or `Ok(None)` if
    /// misses overflow `ring_cap` in `Exact` mode.
    pub fn try_stage_rescues_split(
        &mut self,
        layer: usize,
        route_host: &[u32],
        rows: usize,
        stream: Stream,
    ) -> Result<Option<StagedRescues>> {
        if self.all_resident {
            self.stats.vram_hits += (rows * 8) as u64;
            return Ok(Some(StagedRescues::default()));
        }

        // First pass: gather unique missed experts with their max routing weight across rows,
        // and check if any row has 0 resident hits (safety floor: never zero a row!).
        let mut miss_max_wt: Vec<(usize, f32)> = Vec::new();
        let mut hit_count = 0u64;
        let mut row_has_hit = vec![false; rows];
        let mut row_best_miss: Vec<Option<(usize, f32)>> = vec![None; rows];
        let mut total_wt_layer = 0.0f64;

        for r in 0..rows {
            for k in 0..8usize {
                let e = route_host[r * 16 + k] as usize;
                let wt = f32::from_bits(route_host[r * 16 + 8 + k]).max(0.0);
                if e >= self.num_experts {
                    continue;
                }
                total_wt_layer += wt as f64;
                if self.slot_tables_host[layer][e] != MISSING_SLOT {
                    hit_count += 1;
                    row_has_hit[r] = true;
                } else {
                    if let Some(entry) = miss_max_wt.iter_mut().find(|(id, _)| *id == e) {
                        if wt > entry.1 {
                            entry.1 = wt;
                        }
                    } else {
                        miss_max_wt.push((e, wt));
                    }
                    if row_best_miss[r].map_or(true, |(_, bw)| wt > bw) {
                        row_best_miss[r] = Some((e, wt));
                    }
                }
            }
        }

        // Pre-compute routed expert mask + LRU eviction candidates when `all_ram_backed` is active so
        // `max_stageable = victims.len() + ring_cap` (never prematurely overflows to prefill fallback!).
        let mut routed_mask = [false; 256];
        for r in 0..rows {
            for k in 0..8usize {
                let e = route_host[r * 16 + k] as usize;
                if e < self.num_experts && e < routed_mask.len() {
                    routed_mask[e] = true;
                }
            }
        }
        let mut victims: Vec<(u64, usize)> = Vec::new();
        if self.all_ram_backed && !miss_max_wt.is_empty() {
            let st_row = &self.slot_tables_host[layer];
            let lu_row = &self.last_used[layer];
            for ve in 0..self.num_experts {
                if st_row[ve] != MISSING_SLOT && (ve >= routed_mask.len() || !routed_mask[ve]) {
                    victims.push((lu_row[ve], ve));
                }
            }
            victims.sort_unstable_by_key(|&(ts, _)| ts);
        }
        let max_stageable = if self.all_ram_backed {
            victims.len() + self.ring_cap
        } else {
            self.ring_cap
        };

        // Select which missed experts to rescue according to `self.rescue_mode`.
        let mut selected: Vec<(usize, f32)> = Vec::new();
        match self.rescue_mode {
            Qwen4RescueMode::Exact => {
                if miss_max_wt.len() > max_stageable {
                    return Ok(None);
                }
                selected = miss_max_wt;
            }
            Qwen4RescueMode::Threshold => {
                // Sort misses highest-weight first so in-place/ring and NVMe caps always serve the heaviest experts.
                miss_max_wt.sort_by(|a, b| b.1.total_cmp(&a.1));
                // Tier-1 Pinned RAM DMA (~0.04 ms, overlapped with shared_mlp on a dedicated stream)
                // is practically free: ALWAYS rescue Tier-1 RAM misses up to `max_stageable` so systems
                // whose VRAM+RAM holds the active expert set achieve 100% lossless quality automatically.
                // Only gate slow (~1-2 ms) synchronous Tier-2 NVMe cold reads to prevent disk stalls.
                const NVME_STEP_CAP: usize = 6;
                const NVME_MUST_CAP: usize = 10;
                let mut nvme_selected = 0usize;
                for &(e, w) in &miss_max_wt {
                    if selected.len() >= max_stageable {
                        break;
                    }
                    let is_must = self.rescue_must_threshold > 0.0 && w >= self.rescue_must_threshold;
                    let is_nvme = matches!(self.tier_map[layer][e], ExpertTier::NvmeCold);
                    if is_nvme {
                        let used = self.nvme_step_rescues_used + nvme_selected;
                        let cap = if is_must { NVME_MUST_CAP } else { NVME_STEP_CAP };
                        if w >= self.rescue_threshold && used < cap {
                            selected.push((e, w));
                            nvme_selected += 1;
                        }
                    } else {
                        selected.push((e, w));
                    }
                }
                self.nvme_step_rescues_used += nvme_selected;
                // Safety floor: guarantee every row has at least 1 executed expert (never zeroed).
                for r in 0..rows {
                    if !row_has_hit[r] {
                        if let Some((be, bw)) = row_best_miss[r] {
                            let already = selected.iter().any(|&(id, _)| id == be);
                            if !already && selected.len() < max_stageable {
                                selected.push((be, bw));
                            }
                        }
                    }
                }
            }
            Qwen4RescueMode::Disabled => {
                for r in 0..rows {
                    if !row_has_hit[r] {
                        if let Some((be, bw)) = row_best_miss[r] {
                            let already = selected.iter().any(|&(id, _)| id == be);
                            if !already && selected.len() < max_stageable {
                                selected.push((be, bw));
                            }
                        }
                    }
                }
            }
        }

        // Record heat + priors + LRU timestamps + skipped routing weight telemetry for EVERY routed expert
        // (even skipped ones, so hot skipped experts still get promoted into VRAM!).
        self.lru_clock += 1;
        let now_tick = self.lru_clock;
        let mut skipped_wt_layer = 0.0f64;
        let mut skipped_slots = 0u64;
        for r in 0..rows {
            for k in 0..8usize {
                let e = route_host[r * 16 + k] as usize;
                let wt = f32::from_bits(route_host[r * 16 + 8 + k]).max(0.0);
                if e >= self.num_experts {
                    continue;
                }
                self.last_used[layer][e] = now_tick;
                self.heat[layer][e] += wt;
                if self.priors_update {
                    self.priors_weights[layer][e] += wt as f64;
                }
                if self.slot_tables_host[layer][e] == MISSING_SLOT
                    && !selected.iter().any(|&(id, _)| id == e)
                {
                    skipped_wt_layer += wt as f64;
                    skipped_slots += 1;
                }
            }
        }
        self.stats.vram_hits += hit_count;
        self.stats.routed_weight_total += total_wt_layer;
        self.stats.routed_weight_skipped += skipped_wt_layer;
        self.stats.rescues_skipped += skipped_slots;
        self.step_rescues_used += selected.len();

        if selected.is_empty() {
            return Ok(Some(StagedRescues::default()));
        }

        self.rescue_only_st_host.fill(MISSING_SLOT);

        let mut n_mapped = 0usize;
        let mut n_in_place = 0usize;
        let mut n_ring_spill = 0usize;
        let mut dma_used = 0usize;
        let mut ring_entries: Vec<(usize, u32)> = Vec::new();

        for &(e, wt) in &selected {
            let rslot_opt = match self.tier_map[layer][e] {
                ExpertTier::RamWarm(rslot) => Some(rslot),
                ExpertTier::NvmeCold => None,
                ExpertTier::VramResident(_) => continue,
            };

            if self.all_ram_backed && n_in_place < victims.len() {
                if let Some(rslot) = rslot_opt {
                    let (_, ve) = victims[n_in_place];
                    let vslot = self.slot_tables_host[layer][ve];
                    let dst_off = (vslot as usize) * self.slab_bytes;
                    self.stats.ram_rescues += 1;
                    self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;

                    // Evict victim `ve` back to its permanent Tier-1 RAM backing slot (0 D2H!) and admit `e`.
                    let ve_rslot = self.ram_backing[layer][ve] as usize;
                    self.slot_tables_host[layer][ve] = MISSING_SLOT;
                    self.tier_map[layer][ve] = ExpertTier::RamWarm(ve_rslot);

                    self.slot_tables_host[layer][e] = vslot;
                    self.vram_slot_owner[vslot as usize] = Some((layer, e));
                    self.tier_map[layer][e] = ExpertTier::VramResident(vslot);
                    self.rescue_only_st_host[e] = vslot;
                    self.events.push(layer, e, EV_RESCUE, wt, None);
                    n_in_place += 1;
                    n_mapped += 1;
                    continue;
                }
            }

            if n_ring_spill >= self.ring_cap {
                break;
            }
            let ring_slot = (self.vram_cap + n_ring_spill) as u32;
            let dst_off = (ring_slot as usize) * self.slab_bytes;
            if let Some(rslot) = rslot_opt {
                self.stats.ram_rescues += 1;
                self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;
            } else {
                self.stats.nvme_rescues += 1;
                let p_idx = dma_used % self.dma_pinned_slots;
                if dma_used > 0 && p_idx == 0 {
                    self.backend.sync_stream(stream)?;
                }
                dma_used += 1;
                self.db.as_ref().expect("nvme db").read_slab(layer, e, &mut self.nvme_buf)?;
                unsafe {
                    let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                    dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                        .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                }
                self.backend.memcpy_h2d_async(
                    self.expert_pool,
                    dst_off,
                    self.dma_pinned,
                    p_idx * self.slab_bytes,
                    self.slab_bytes,
                    stream,
                )?;
            }
            self.rescue_only_st_host[e] = ring_slot;
            ring_entries.push((e, ring_slot));
            self.events.push(layer, e, EV_RESCUE, wt, None);
            n_ring_spill += 1;
            n_mapped += 1;
        }

        if n_mapped == 0 {
            return Ok(Some(StagedRescues::default()));
        }

        // `merged_st_host` = updated permanent `slot_tables_host[layer]` (with hits + in-place admissions
        // and evicted victims removed) + any temporary ring spills for this step's `moe_post_rows`.
        self.merged_st_host
            .copy_from_slice(&self.slot_tables_host[layer]);
        for &(e, ring_slot) in &ring_entries {
            self.merged_st_host[e] = ring_slot;
        }

        // Upload `rescue_only_st_gpu` (slot 0) and `merged_st_gpu` (slot 1) on `copy_stream`.
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let r_src = std::slice::from_raw_parts(
                self.rescue_only_st_host.as_ptr() as *const u8,
                st_bytes,
            );
            let m_src = std::slice::from_raw_parts(
                self.merged_st_host.as_ptr() as *const u8,
                st_bytes,
            );
            dst[..st_bytes].copy_from_slice(r_src);
            dst[st_bytes..2 * st_bytes].copy_from_slice(m_src);
        }
        self.backend.memcpy_h2d_async(
            self.rescue_only_st_gpu,
            0,
            self.slot_update_pinned,
            0,
            st_bytes,
            stream,
        )?;
        self.backend.memcpy_h2d_async(
            self.merged_st_gpu,
            0,
            self.slot_update_pinned,
            st_bytes,
            st_bytes,
            stream,
        )?;
        Ok(Some(StagedRescues {
            n_mapped,
            n_in_place,
            n_ring_spill,
        }))
    }

    /// Commits permanent in-place LRU slot table updates after `moe_post_rows` finishes on `stream`:
    /// - Common case (`n_ring_spill == 0`): 0 ns / 0 byte `std::mem::swap` of `slot_tables_gpu[layer]`
    ///   and `merged_st_gpu` (100% race-free because Pass-1 already completed on `stream`!).
    /// - Rare spillover case (`n_ring_spill > 0`): 1 KB async H2D of clean `slot_tables_host[layer]`.
    #[inline]
    pub fn commit_in_place_lru(
        &mut self,
        layer: usize,
        staged: StagedRescues,
        stream: Stream,
    ) -> Result<()> {
        if staged.n_in_place == 0 {
            return Ok(());
        }
        if staged.n_ring_spill == 0 {
            std::mem::swap(&mut self.slot_tables_gpu[layer], &mut self.merged_st_gpu);
            return Ok(());
        }
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.slot_tables_host[layer].as_ptr() as *const u8,
                st_bytes,
            );
            dst[2 * st_bytes..3 * st_bytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(
            self.slot_tables_gpu[layer],
            0,
            self.slot_update_pinned,
            2 * st_bytes,
            st_bytes,
            stream,
        )
    }

    /// Records routing heat and ensures every unique routed expert in `expert_ids` is mapped in
    /// `slot_tables_gpu[layer]` (using the Tier-0b Rescue Ring for any miss on 16 GB cards!).
    /// Returns a list of temporary rescue-ring mappings `(expert_id)` that `clear_rescues` unmaps
    /// right after the MoE kernel finishes (so `slot_tables_host` stays exact!).
    pub fn ensure_routed_in_vram(
        &mut self,
        layer: usize,
        expert_ids: &[u32],
        stream: Stream,
    ) -> Result<Vec<usize>> {
        if self.all_resident {
            self.stats.vram_hits += expert_ids.len() as u64;
            return Ok(Vec::new());
        }

        let mut misses: Vec<usize> = Vec::new();
        for &eid in expert_ids {
            let e = eid as usize;
            if e >= self.num_experts {
                continue;
            }
            self.heat[layer][e] += 1.0;
            if self.slot_tables_host[layer][e] != MISSING_SLOT {
                self.stats.vram_hits += 1;
            } else if !misses.contains(&e) {
                misses.push(e);
            }
        }
        if misses.is_empty() {
            return Ok(Vec::new());
        }
        if misses.len() > self.ring_cap {
            return Err(SmallTideError::Backend {
                backend: "qwen4-tide",
                message: format!(
                    "layer {layer} has {} unique misses > rescue_ring_slots={}",
                    misses.len(),
                    self.ring_cap
                ),
            });
        }

        // Stage each missed expert from Tier-1 RAM (zero-copy pinned DMA!) or Tier-2 NVMe into rescue ring `[vram_cap + k]`.
        let mut temp_mapped = Vec::with_capacity(misses.len());
        let mut dma_used = 0usize;
        for (k, &e) in misses.iter().enumerate() {
            let ring_slot = (self.vram_cap + k) as u32;
            let dst_off = (ring_slot as usize) * self.slab_bytes;
            match self.tier_map[layer][e] {
                ExpertTier::RamWarm(rslot) => {
                    self.stats.ram_rescues += 1;
                    self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;
                }
                ExpertTier::NvmeCold => {
                    self.stats.nvme_rescues += 1;
                    let p_idx = dma_used % self.dma_pinned_slots;
                    if dma_used > 0 && p_idx == 0 {
                        self.backend.sync_stream(stream)?;
                    }
                    dma_used += 1;
                    self.db.as_ref().expect("nvme db").read_slab(layer, e, &mut self.nvme_buf)?;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        dst_off,
                        self.dma_pinned,
                        p_idx * self.slab_bytes,
                        self.slab_bytes,
                        stream,
                    )?;
                }
                ExpertTier::VramResident(_) => continue,
            }
            self.slot_tables_host[layer][e] = ring_slot;
            self.events.push(layer, e, EV_RESCUE, 0.0, None);
            temp_mapped.push(e);
        }

        // Upload updated slot table from slot 0 (`off = 0`) of `slot_update_pinned`.
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.slot_tables_host[layer].as_ptr() as *const u8,
                st_bytes,
            );
            dst[..st_bytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(
            self.slot_tables_gpu[layer],
            0,
            self.slot_update_pinned,
            0,
            st_bytes,
            stream,
        )?;
        Ok(temp_mapped)
    }

    /// Restores temporary rescue-ring entries back to `MISSING_SLOT` after the layer's MoE completes.
    /// Uses slot 1 (`off = num_experts * 4`) of `slot_update_pinned` so it NEVER overwrites the
    /// in-flight H2D copy queued by `ensure_routed_in_vram`!
    pub fn clear_rescues(&mut self, layer: usize, temp_mapped: &[usize], stream: Stream) -> Result<()> {
        if temp_mapped.is_empty() {
            return Ok(());
        }
        for &e in temp_mapped {
            self.slot_tables_host[layer][e] = MISSING_SLOT;
        }
        let st_bytes = self.num_experts * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.slot_tables_host[layer].as_ptr() as *const u8,
                st_bytes,
            );
            dst[2 * st_bytes..3 * st_bytes].copy_from_slice(src);
        }
        self.backend.memcpy_h2d_async(
            self.slot_tables_gpu[layer],
            0,
            self.slot_update_pinned,
            2 * st_bytes,
            st_bytes,
            stream,
        )
    }

    /// Builds a grouped `(work, pairs)` descriptor on host for chunked prefill (`rows > 16`),
    /// staging missed experts through the Rescue Ring using the active TideLM rescue policy
    /// (`Threshold` / `Disabled` with exact per-row weight renormalization, or `Exact` lossless).
    /// Calls `dispatch_fn(n_work, pairs_off)` for each batch (at most 1 ring batch in `Threshold` mode!).
    pub fn run_prefill_moe_grouped<F>(
        &mut self,
        layer: usize,
        route_host: &[u32], // [rows * 16]
        route_gpu: DeviceBuf,
        rows: usize,
        desc_gpu: DeviceBuf,
        desc_pinned: PinnedBuf,
        stream: Stream,
        dispatch_fn: F,
    ) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        let item_pairs = self
            .backend
            .moe_grouped_item_pairs(self.expert_dtype)
            .unwrap_or(64);
        self.run_prefill_moe_grouped_with_item_pairs(
            layer,
            route_host,
            route_gpu,
            rows,
            desc_gpu,
            desc_pinned,
            item_pairs,
            stream,
            dispatch_fn,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_moe_grouped_with_item_pairs<F>(
        &mut self,
        layer: usize,
        route_host: &[u32], // [rows * 16]
        route_gpu: DeviceBuf,
        rows: usize,
        desc_gpu: DeviceBuf,
        desc_pinned: PinnedBuf,
        item_pairs: usize,
        stream: Stream,
        mut dispatch_fn: F,
    ) -> Result<()>
    where
        F: FnMut(usize, usize) -> Result<()>,
    {
        // Group all (row, k) pairs by expert id (and accumulate routing heat + priors + weight stats!).
        // Tuple per expert: (pairs, max_wt, sum_wt)
        let mut by_exp: HashMap<usize, (Vec<u32>, f32, f32)> = HashMap::new();
        let mut row_has_hit = vec![false; rows];
        let mut row_best_miss: Vec<Option<(usize, f32)>> = vec![None; rows];
        for r in 0..rows {
            for k in 0..8usize {
                let e = route_host[r * 16 + k] as usize;
                let wt = f32::from_bits(route_host[r * 16 + 8 + k]).max(0.0);
                if e < self.num_experts {
                    self.heat[layer][e] += wt;
                    if self.priors_update {
                        self.priors_weights[layer][e] += wt as f64;
                    }
                    self.stats.routed_weight_total += wt as f64;
                    if self.slot_tables_host[layer][e] != MISSING_SLOT {
                        row_has_hit[r] = true;
                    } else if row_best_miss[r].map_or(true, |(_, bw)| wt > bw) {
                        row_best_miss[r] = Some((e, wt));
                    }
                    let entry = by_exp.entry(e).or_insert_with(|| (Vec::new(), 0.0f32, 0.0f32));
                    entry.0.push((r * 8 + k) as u32);
                    if wt > entry.1 {
                        entry.1 = wt;
                    }
                    entry.2 += wt;
                }
            }
        }

        // Partition into resident experts (Pass 0) and missed experts (gated by TideLM rescue policy).
        let mut resident: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut all_missed: Vec<(usize, Vec<u32>, f32, f32)> = Vec::new();
        for (e, (pairs, max_wt, sum_wt)) in by_exp {
            let sl = self.slot_tables_host[layer][e];
            if sl != MISSING_SLOT {
                self.stats.vram_hits += pairs.len() as u64;
                resident.push((sl, pairs));
            } else {
                all_missed.push((e, pairs, max_wt, sum_wt));
            }
        }

        let total_missed = all_missed.len();
        let can_renorm = rows * 64 <= self.route_renorm_pinned.size_bytes;
        let missed: Vec<(usize, Vec<u32>)> = if !can_renorm || self.rescue_mode == Qwen4RescueMode::Exact {
            all_missed.into_iter().map(|(e, p, _, _)| (e, p)).collect()
        } else {
            // Safety floor: any row with 0 resident hits MUST execute its heaviest missed expert.
            let mut floor_mask = vec![false; self.num_experts];
            for r in 0..rows {
                if !row_has_hit[r] {
                    if let Some((be, _)) = row_best_miss[r] {
                        floor_mask[be] = true;
                    }
                }
            }
            let mut kept: Vec<(usize, Vec<u32>)> = Vec::new();
            let mut ram_cands: Vec<(usize, Vec<u32>, f32, f32)> = Vec::new();
            let mut nvme_cands: Vec<(usize, Vec<u32>, f32, f32)> = Vec::new();
            for (e, pairs, max_wt, sum_wt) in all_missed {
                if floor_mask[e] {
                    kept.push((e, pairs));
                } else if self.rescue_mode == Qwen4RescueMode::Threshold {
                    match self.tier_map[layer][e] {
                        ExpertTier::RamWarm(_) => ram_cands.push((e, pairs, max_wt, sum_wt)),
                        ExpertTier::NvmeCold => nvme_cands.push((e, pairs, max_wt, sum_wt)),
                        ExpertTier::VramResident(_) => {}
                    }
                }
            }
            if self.rescue_mode == Qwen4RescueMode::Threshold {
                // ALWAYS keep all Tier-1 pinned-RAM misses (fast zero-copy PCIe DMA, chunked in
                // passes of `ring_cap`) so prefill KV caches remain 100% exact whenever VRAM+RAM
                // holds the active expert set!
                ram_cands.sort_by(|a, b| b.3.total_cmp(&a.3));
                for (e, pairs, _max_wt, _sum_wt) in ram_cands {
                    kept.push((e, pairs));
                }
                // Cap slow (~1-2 ms) synchronous Tier-2 NVMe prefill reads to dominant experts only.
                const PREFILL_NVME_PER_LAYER_CAP: usize = 8;
                nvme_cands.sort_by(|a, b| b.3.total_cmp(&a.3));
                let mut nvme_kept = 0usize;
                for (e, pairs, max_wt, sum_wt) in nvme_cands {
                    if nvme_kept >= PREFILL_NVME_PER_LAYER_CAP {
                        break;
                    }
                    if max_wt >= self.rescue_threshold || sum_wt >= 0.50 {
                        kept.push((e, pairs));
                        nvme_kept += 1;
                    }
                }
            }
            kept
        };

        // If any off-card experts were skipped, apply exact per-row weight renormalization
        // (`wt *= tot_wt / ex_wt`) into `route_gpu` BEFORE Pass 0 so `moe_grouped` scales cleanly!
        if missed.len() < total_missed {
            let mut executed = vec![false; self.num_experts];
            for e in 0..self.num_experts {
                if self.slot_tables_host[layer][e] != MISSING_SLOT {
                    executed[e] = true;
                }
            }
            for &(e, _) in &missed {
                executed[e] = true;
            }
            let mut renorm = route_host[..rows * 16].to_vec();
            let mut skipped_wt_layer = 0.0f64;
            let mut skipped_slots = 0u64;
            for r in 0..rows {
                let mut tot = 0.0f32;
                let mut ex = 0.0f32;
                for k in 0..8usize {
                    let e = route_host[r * 16 + k] as usize;
                    let wt = f32::from_bits(route_host[r * 16 + 8 + k]).max(0.0);
                    tot += wt;
                    if e < self.num_experts && executed[e] {
                        ex += wt;
                    } else if e < self.num_experts {
                        skipped_wt_layer += wt as f64;
                        skipped_slots += 1;
                    }
                }
                if ex > 1e-8 && ex < tot - 1e-7 {
                    let scale = tot / ex;
                    for k in 0..8usize {
                        let e = route_host[r * 16 + k] as usize;
                        if e < self.num_experts && executed[e] {
                            let wt = f32::from_bits(route_host[r * 16 + 8 + k]).max(0.0);
                            renorm[r * 16 + 8 + k] = (wt * scale).to_bits();
                        }
                    }
                }
            }
            self.stats.routed_weight_skipped += skipped_wt_layer;
            self.stats.rescues_skipped += skipped_slots;
            let r_bytes = rows * 64;
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.route_renorm_pinned)?;
                dst[..r_bytes].copy_from_slice(std::slice::from_raw_parts(
                    renorm.as_ptr() as *const u8,
                    r_bytes,
                ));
            }
            self.backend.memcpy_h2d_async(
                route_gpu,
                0,
                self.route_renorm_pinned,
                0,
                r_bytes,
                stream,
            )?;
        }

        let item_pairs = item_pairs.max(1);
        let pairs_off = 16384usize;

        let launch_batch = |backend: &B, items: &[(u32, &[u32])], dispatch: &mut F| -> Result<()> {
            if items.is_empty() {
                return Ok(());
            }
            let mut work: Vec<u32> = Vec::new();
            let mut flat_pairs: Vec<u32> = Vec::new();
            for &(slot, plist) in items {
                let mut idx = 0usize;
                while idx < plist.len() {
                    let take = (plist.len() - idx).min(item_pairs);
                    work.push(slot);
                    work.push(flat_pairs.len() as u32);
                    work.push(take as u32);
                    work.push(0);
                    flat_pairs.extend_from_slice(&plist[idx..idx + take]);
                    idx += take;
                }
            }
            let n_work = work.len() / 4;
            let w_bytes = work.len() * 4;
            let p_bytes = flat_pairs.len() * 4;
            if w_bytes > pairs_off || pairs_off + p_bytes > desc_gpu.size_bytes {
                return Err(SmallTideError::Backend {
                    backend: "qwen4-tide",
                    message: format!(
                        "prefill moe_desc too small: w={w_bytes} p={p_bytes} cap={}",
                        desc_gpu.size_bytes
                    ),
                });
            }
            unsafe {
                let dst = backend.pinned_as_mut_slice(desc_pinned)?;
                dst[..w_bytes].copy_from_slice(std::slice::from_raw_parts(
                    work.as_ptr() as *const u8,
                    w_bytes,
                ));
                dst[pairs_off..pairs_off + p_bytes].copy_from_slice(std::slice::from_raw_parts(
                    flat_pairs.as_ptr() as *const u8,
                    p_bytes,
                ));
            }
            backend.memcpy_h2d_async(desc_gpu, 0, desc_pinned, 0, pairs_off + p_bytes, stream)?;
            dispatch(n_work, pairs_off)
        };

        // Pass 0: all Tier-0a resident experts in one grouped launch!
        if !resident.is_empty() {
            let refs: Vec<(u32, &[u32])> = resident.iter().map(|(s, v)| (*s, v.as_slice())).collect();
            launch_batch(&self.backend, &refs, &mut dispatch_fn)?;
        }

        // Subsequent passes: stage missed experts in chunks of `ring_cap` into Rescue Ring!
        if !missed.is_empty() {
            let chunk_cap = self.ring_cap.max(1);
            let mut pos = 0usize;
            while pos < missed.len() {
                // Only wait for previous ring batch before reusing ring slots (`pos == 0` overlaps with Pass 0!).
                if pos > 0 {
                    self.backend.sync_stream(stream)?;
                }
                let end = (pos + chunk_cap).min(missed.len());
                let mut batch_refs: Vec<(u32, &[u32])> = Vec::with_capacity(end - pos);
                let mut dma_used = 0usize;
                for (k, (e, plist)) in missed[pos..end].iter().enumerate() {
                    let ring_slot = (self.vram_cap + k) as u32;
                    let dst_off = (ring_slot as usize) * self.slab_bytes;
                    match self.tier_map[layer][*e] {
                        ExpertTier::RamWarm(rslot) => {
                            self.stats.ram_rescues += plist.len() as u64;
                            self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;
                        }
                        ExpertTier::NvmeCold => {
                            self.stats.nvme_rescues += plist.len() as u64;
                            let p_idx = dma_used % self.dma_pinned_slots;
                            if dma_used > 0 && p_idx == 0 {
                                self.backend.sync_stream(stream)?;
                            }
                            dma_used += 1;
                            self.db.as_ref().expect("nvme db").read_slab(layer, *e, &mut self.nvme_buf)?;
                            unsafe {
                                let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                                dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                                    .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                            }
                            self.backend.memcpy_h2d_async(
                                self.expert_pool,
                                dst_off,
                                self.dma_pinned,
                                p_idx * self.slab_bytes,
                                self.slab_bytes,
                                stream,
                            )?;
                        }
                        ExpertTier::VramResident(_) => {}
                    }
                    batch_refs.push((ring_slot, plist.as_slice()));
                }
                if pos == 0 && !resident.is_empty() {
                    // Wait for Pass 0 to finish reading `desc_gpu` before Pass 1 reuses `desc_pinned`/`desc_gpu`
                    // (all Pass 1 RAM/NVMe staging + H2D expert transfers already overlapped with Pass 0!).
                    self.backend.sync_stream(stream)?;
                }
                launch_batch(&self.backend, &batch_refs, &mut dispatch_fn)?;
                pos = end;
            }
        }
        Ok(())
    }

    /// TideLM Adaptive Bulk Load: promotes hot non-resident experts into Tier-0a VRAM by evicting
    /// the coldest resident experts (moving evicted experts into Tier-1 RAM when available), then
    /// decays heat by `decay` (e.g. `0.85`).
    pub fn adaptive_bulk_rebalance(
        &mut self,
        max_swaps: usize,
        min_heat_ratio: f32,
        decay: f32,
        stream: Stream,
    ) -> Result<Qwen4BulkRebalanceReport> {
        let mut rep = Qwen4BulkRebalanceReport::default();
        if self.all_resident || max_swaps == 0 {
            return Ok(rep);
        }
        if self.all_ram_backed {
            // In-place per-layer LRU already promotes on every step with 0 D2H; just decay heat & persist priors.
            for row in &mut self.heat {
                for h in row.iter_mut() {
                    *h *= decay;
                }
            }
            self.maybe_save_priors(128);
            return Ok(rep);
        }
        let t0 = Instant::now();

        // Collect coldest resident slots and hottest non-resident experts globally.
        let mut res_list: Vec<(f32, usize, usize, usize)> = Vec::with_capacity(self.vram_cap);
        for (slot, owner) in self.vram_slot_owner.iter().enumerate() {
            if let Some((l, e)) = *owner {
                res_list.push((self.heat[l][e], slot, l, e));
            }
        }
        let mut cold_list: Vec<(f32, usize, usize)> = Vec::new();
        for l in 0..self.num_layers {
            for e in 0..self.num_experts {
                if !matches!(self.tier_map[l][e], ExpertTier::VramResident(_))
                    && self.heat[l][e] > 0.0
                {
                    cold_list.push((self.heat[l][e], l, e));
                }
            }
        }
        if res_list.is_empty() || cold_list.is_empty() {
            return Ok(rep);
        }

        res_list.sort_by(|a, b| a.0.total_cmp(&b.0)); // coldest first
        cold_list.sort_by(|a, b| b.0.total_cmp(&a.0)); // hottest first

        let mut dirty_layers = vec![false; self.num_layers];
        let limit = max_swaps.min(res_list.len()).min(cold_list.len());

        for i in 0..limit {
            let (ev_heat, vslot, ev_l, ev_e) = res_list[i];
            let (in_heat, in_l, in_e) = cold_list[i];
            if in_heat <= ev_heat * min_heat_ratio + 1.0 {
                break;
            }

            match self.tier_map[in_l][in_e] {
                ExpertTier::RamWarm(rslot) => {
                    rep.from_ram += 1;
                    // Copy evicted expert straight from VRAM -> `dma_pinned[0]` (0 NVMe IO!),
                    // DMA incoming expert directly from `rslot` -> VRAM `vslot`, then save evicted -> `rslot`.
                    unsafe {
                        let ev_dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        self.backend.memcpy_d2h_sync(
                            &mut ev_dst[..self.slab_bytes],
                            self.expert_pool,
                            vslot * self.slab_bytes,
                            stream,
                        )?;
                    }
                    let mut dma_used = 1usize; // slot 0 holds evicted slab
                    self.dma_ram_slot_to_vram(rslot, vslot * self.slab_bytes, &mut dma_used, stream)?;
                    self.backend.sync_stream(stream)?;
                    let ev_copy = unsafe {
                        let ev_src = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        ev_src[..self.slab_bytes].to_vec()
                    };
                    self.write_ram_slot(rslot, &ev_copy)?;
                    self.ram_slot_owner[rslot] = Some((ev_l, ev_e));
                    self.tier_map[ev_l][ev_e] = ExpertTier::RamWarm(rslot);
                }
                ExpertTier::NvmeCold => {
                    rep.from_nvme += 1;
                    self.db.as_ref().expect("nvme db").read_slab(in_l, in_e, &mut self.nvme_buf)?;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[..self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        vslot * self.slab_bytes,
                        self.dma_pinned,
                        0,
                        self.slab_bytes,
                        stream,
                    )?;
                    self.backend.sync_stream(stream)?;
                    self.tier_map[ev_l][ev_e] = ExpertTier::NvmeCold;
                }
                ExpertTier::VramResident(_) => continue,
            }

            self.slot_tables_host[ev_l][ev_e] = MISSING_SLOT;
            self.slot_tables_host[in_l][in_e] = vslot as u32;
            self.vram_slot_owner[vslot] = Some((in_l, in_e));
            self.tier_map[in_l][in_e] = ExpertTier::VramResident(vslot as u32);
            self.events.push(in_l, in_e, EV_ADAPT, 0.0, Some((ev_l, ev_e)));
            dirty_layers[ev_l] = true;
            dirty_layers[in_l] = true;
            rep.promoted += 1;
        }

        // Upload modified slot tables.
        for (l, &dirty) in dirty_layers.iter().enumerate() {
            if dirty {
                unsafe {
                    let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
                    let src = std::slice::from_raw_parts(
                        self.slot_tables_host[l].as_ptr() as *const u8,
                        self.num_experts * 4,
                    );
                    dst[..self.num_experts * 4].copy_from_slice(src);
                }
                self.backend.memcpy_h2d_async(
                    self.slot_tables_gpu[l],
                    0,
                    self.slot_update_pinned,
                    0,
                    self.num_experts * 4,
                    stream,
                )?;
                self.backend.sync_stream(stream)?;
            }
        }

        // Decay heat for next window.
        if decay < 1.0 {
            for row in &mut self.heat {
                for h in row.iter_mut() {
                    *h *= decay;
                }
            }
        }
        self.stats.bulk_promotions += rep.promoted as u64;
        self.maybe_save_priors(128);
        rep.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(rep)
    }

    /// Releases the VRAM expert pool (`expert_pool`) before an elastic KV pool resize so resized
    /// KV buffers are allocated in fast resident VRAM ahead of experts (zero peak VRAM spike &
    /// preserves the Windows WDDM allocation-order invariant). Leaves Tier-1 RAM intact.
    ///
    /// Returns all `(layer, expert)` pairs ranked hottest-first (top-8 per layer guaranteed first).
    /// Caller MUST follow with `restore_pool_after_resize`.
    pub fn release_pool_for_resize(&mut self, compute_stream: Stream) -> Result<Vec<(usize, usize)>> {
        self.backend.sync_stream(compute_stream)?;
        self.backend.sync_stream(self.copy_stream)?;

        let total_experts = self.num_layers * self.num_experts;
        let mut ranked = Vec::with_capacity(total_experts);
        let mut rest: Vec<(f32, u8, f64, usize, usize)> = Vec::with_capacity(total_experts);

        // Guarantee the top-8 hottest experts per layer stay at the front of the ranking.
        for l in 0..self.num_layers {
            let mut layer_ord: Vec<(f32, u8, f64, usize)> = (0..self.num_experts)
                .map(|e| {
                    let was_vram = u8::from(matches!(self.tier_map[l][e], ExpertTier::VramResident(_)));
                    (self.heat[l][e], was_vram, self.priors_weights[l][e], e)
                })
                .collect();
            layer_ord.sort_by(|a, b| {
                b.0.total_cmp(&a.0)
                    .then_with(|| b.1.cmp(&a.1))
                    .then_with(|| b.2.total_cmp(&a.2))
            });
            for (rank, &(h, wv, pw, e)) in layer_ord.iter().enumerate() {
                if rank < 8 {
                    ranked.push((l, e));
                } else {
                    rest.push((h, wv, pw, l, e));
                }
            }
        }
        rest.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| b.1.cmp(&a.1))
                .then_with(|| b.2.total_cmp(&a.2))
        });
        for &(_, _, _, l, e) in &rest {
            ranked.push((l, e));
        }

        // Clear VRAM mappings (Tier-1 RAM warm slabs stay untouched!).
        for l in 0..self.num_layers {
            for e in 0..self.num_experts {
                self.slot_tables_host[l][e] = MISSING_SLOT;
                if matches!(self.tier_map[l][e], ExpertTier::VramResident(_)) {
                    let rb = self.ram_backing[l][e];
                    self.tier_map[l][e] = if rb != MISSING_SLOT {
                        ExpertTier::RamWarm(rb as usize)
                    } else {
                        ExpertTier::NvmeCold
                    };
                }
            }
        }
        self.vram_slot_owner.clear();

        if self.expert_pool.id != 0 {
            self.backend.free_device(self.expert_pool)?;
            self.expert_pool = DeviceBuf {
                id: 0,
                offset_bytes: 0,
                size_bytes: 0,
            };
        }
        self.vram_cap = 0;
        self.ring_cap = 0;
        self.vram_bytes = self.num_layers * self.num_experts * 4;
        Ok(ranked)
    }

    /// Reallocates `expert_pool` for `new_vram_cap` resident slots (+ rescue ring if `< total_experts`),
    /// refills the hottest experts from `ranked` (zero-copy pinned RAM DMA first, then sequential file
    /// streaming), tops up any free Tier-1 RAM slots with overflow experts, and uploads GPU slot tables.
    pub fn restore_pool_after_resize(
        &mut self,
        new_vram_cap: usize,
        ranked: &[(usize, usize)],
    ) -> Result<()> {
        const RAM_CHUNK_SLOTS: usize = 128;
        let total_experts = self.num_layers * self.num_experts;
        let new_vram_cap = new_vram_cap.clamp(self.num_layers * 8, total_experts);
        let all_resident = new_vram_cap >= total_experts;
        let new_ring_cap = if all_resident {
            0
        } else {
            self.cfg_rescue_ring_slots.max(16)
        };

        let pool_slots = new_vram_cap + new_ring_cap;
        let pool_bytes = pool_slots * self.slab_bytes;
        self.expert_pool = self.backend.alloc_device(pool_bytes)?;
        self.vram_cap = new_vram_cap;
        self.ring_cap = new_ring_cap;
        self.all_resident = all_resident;
        self.vram_slot_owner = vec![None; new_vram_cap];
        self.vram_bytes = pool_bytes + self.num_layers * self.num_experts * 4;

        // Lazily initialize Tier-2 NVMe direct reader & Tier-1 RAM pool if transitioning
        // from an all-resident baseline (e.g. 24-32 GB GPU growing KV toward 1M).
        if !all_resident {
            if self.db.is_none() {
                self.db = Some(Qwen4ExpertDatabase::open_with_layout(
                    self.layout,
                    self.num_layers,
                    self.num_experts,
                    &self.stide_path,
                )?);
            }
            if self.cfg_ram_budget_mb > 0 {
                let overflow = total_experts.saturating_sub(new_vram_cap);
                let max_by_budget = (self.cfg_ram_budget_mb * 1024 * 1024) / self.slab_bytes;
                let desired_ram_cap = max_by_budget.min(overflow);
                if desired_ram_cap > self._ram_cap {
                    let add = desired_ram_cap - self._ram_cap;
                    if self.ram_pageable.is_empty() {
                        let mut rem = add;
                        while rem > 0 {
                            let take = rem.min(RAM_CHUNK_SLOTS);
                            match self.backend.alloc_pinned(take * self.slab_bytes) {
                                Ok(pb) => {
                                    self.ram_pinned_chunks.push((pb, take));
                                    self.ram_pinned_cap += take;
                                    rem -= take;
                                }
                                Err(_) => break,
                            }
                        }
                        if rem > 0 {
                            self.ram_pageable.resize(rem * self.slab_bytes, 0);
                        }
                    } else {
                        let new_pageable_slots =
                            desired_ram_cap.saturating_sub(self.ram_pinned_cap);
                        self.ram_pageable.resize(new_pageable_slots * self.slab_bytes, 0);
                    }
                    self.ram_slot_owner.resize(desired_ram_cap, None);
                    self._ram_cap = desired_ram_cap;
                }
            }
        }

        // Partition `ranked[..new_vram_cap]` into RAM hits (zero-copy DMA!) and disk loads.
        // Assign contiguous VRAM slots (`0..from_ram.len()` for RAM hits, then sorted file-order
        // slots for disk loads) so every disk batch transfers in ONE single ~54 MiB contiguous H2D DMA!
        let mut from_ram: Vec<(usize, usize, usize)> = Vec::new();
        let mut from_disk: Vec<(usize, usize)> = Vec::new();
        for &(l, e) in ranked.iter().take(new_vram_cap) {
            match self.tier_map[l][e] {
                ExpertTier::RamWarm(rslot) => from_ram.push((l, e, rslot)),
                _ => from_disk.push((l, e)),
            }
        }
        let mut next_vslot = 0usize;

        // 1. DMA experts already in Tier-1 RAM straight into VRAM, freeing their RAM slots.
        if !from_ram.is_empty() {
            let mut dma_used = 0usize;
            for &(l, e, rslot) in &from_ram {
                let vslot = next_vslot;
                next_vslot += 1;
                self.dma_ram_slot_to_vram(rslot, vslot * self.slab_bytes, &mut dma_used, self.copy_stream)?;
                self.ram_slot_owner[rslot] = None;
                self.slot_tables_host[l][e] = vslot as u32;
                self.vram_slot_owner[vslot] = Some((l, e));
                self.tier_map[l][e] = ExpertTier::VramResident(vslot as u32);
            }
            self.backend.sync_stream(self.copy_stream)?;
        }

        // 2. Stream remaining VRAM experts sequentially in file-offset order (`(layer, exp)`).
        let mut free_ram_slots: Vec<usize> = self
            .ram_slot_owner
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.is_none().then_some(i))
            .collect();
        let mut ram_fill: Vec<(usize, usize, usize)> = Vec::new();
        if !all_resident && !free_ram_slots.is_empty() {
            for &(l, e) in ranked.iter().skip(new_vram_cap) {
                if free_ram_slots.is_empty() {
                    break;
                }
                if matches!(self.tier_map[l][e], ExpertTier::NvmeCold) {
                    let rslot = free_ram_slots.pop().unwrap();
                    ram_fill.push((l, e, rslot));
                }
            }
        }

        if !from_disk.is_empty() || !ram_fill.is_empty() {
            use std::io::{Read as _, Seek as _, SeekFrom};
            let mut bulk_file = std::fs::File::open(&self.stide_path)?;
            let mut toc_hdr = vec![0u8; 16 + total_experts * 16];
            bulk_file.read_exact(&mut toc_hdr)?;
            let slab_offset = |layer: usize, exp: usize| -> u64 {
                let idx = layer * self.num_experts + exp;
                let o = 16 + idx * 16;
                u64::from_le_bytes(toc_hdr[o..o + 8].try_into().unwrap())
            };

            from_disk.sort_unstable();
            let slab_bytes = self.slab_bytes;
            let stide_path = &self.stide_path;
            let n_threads = 4usize.min(self.dma_pinned_slots.max(1));

            for chunk in from_disk.chunks(self.dma_pinned_slots) {
                let batch_start_vslot = next_vslot;
                let batch_len = chunk.len();
                let mut offsets = Vec::with_capacity(batch_len);
                for &(l, e) in chunk {
                    let vslot = next_vslot;
                    next_vslot += 1;
                    offsets.push(slab_offset(l, e));
                    self.slot_tables_host[l][e] = vslot as u32;
                    self.vram_slot_owner[vslot] = Some((l, e));
                    self.tier_map[l][e] = ExpertTier::VramResident(vslot as u32);
                }

                // Parallel 4-thread NVMe/OS-cache read into disjoint slices of `dma_pinned` for full queue depth.
                let per_t = batch_len.div_ceil(n_threads).max(1);
                let io_res: std::io::Result<()> = unsafe {
                    let dst_all = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                    let dst_active = &mut dst_all[..batch_len * slab_bytes];
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(n_threads);
                        for (t_idx, (dst_part, off_part)) in dst_active
                            .chunks_mut(per_t * slab_bytes)
                            .zip(offsets.chunks(per_t))
                            .enumerate()
                        {
                            let _ = t_idx;
                            handles.push(s.spawn(move || -> std::io::Result<()> {
                                let mut f = std::fs::File::open(stide_path)?;
                                let mut cur = u64::MAX;
                                for (k, &off) in off_part.iter().enumerate() {
                                    if cur != off {
                                        f.seek(SeekFrom::Start(off))?;
                                        cur = off;
                                    }
                                    f.read_exact(&mut dst_part[k * slab_bytes..(k + 1) * slab_bytes])?;
                                    cur += slab_bytes as u64;
                                }
                                Ok(())
                            }));
                        }
                        for h in handles {
                            h.join().expect("resize io thread panicked")?;
                        }
                        Ok(())
                    })
                };
                io_res?;

                self.backend.memcpy_h2d_async(
                    self.expert_pool,
                    batch_start_vslot * slab_bytes,
                    self.dma_pinned,
                    0,
                    batch_len * slab_bytes,
                    self.copy_stream,
                )?;
                self.backend.sync_stream(self.copy_stream)?;
            }

            // 3. Populate freed/new Tier-1 RAM slots sequentially so evicted hot experts stay warm!
            if !ram_fill.is_empty() {
                let mut cur_file_pos = toc_hdr.len() as u64;
                ram_fill.sort_unstable_by_key(|&(l, e, _)| (l, e));
                for &(l, e, rslot) in &ram_fill {
                    let off = slab_offset(l, e);
                    if cur_file_pos != off {
                        bulk_file.seek(SeekFrom::Start(off))?;
                        cur_file_pos = off;
                    }
                    if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
                        unsafe {
                            let dst = self.backend.pinned_as_mut_slice(pb)?;
                            bulk_file.read_exact(
                                &mut dst[si * self.slab_bytes..(si + 1) * self.slab_bytes],
                            )?;
                        }
                    } else {
                        let pi = rslot - self.ram_pinned_cap;
                        bulk_file.read_exact(
                            &mut self.ram_pageable[pi * self.slab_bytes..(pi + 1) * self.slab_bytes],
                        )?;
                    }
                    cur_file_pos += self.slab_bytes as u64;
                    self.ram_slot_owner[rslot] = Some((l, e));
                    self.tier_map[l][e] = ExpertTier::RamWarm(rslot);
                }
            }
        }

        // 4. Upload all layer slot tables to GPU.
        for l in 0..self.num_layers {
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
                let src = std::slice::from_raw_parts(
                    self.slot_tables_host[l].as_ptr() as *const u8,
                    self.num_experts * 4,
                );
                dst[..self.num_experts * 4].copy_from_slice(src);
            }
            self.backend.memcpy_h2d_async(
                self.slot_tables_gpu[l],
                0,
                self.slot_update_pinned,
                0,
                self.num_experts * 4,
                self.copy_stream,
            )?;
            self.backend.sync_stream(self.copy_stream)?;
        }

        // 5. Refresh residency stats.
        let ram_warm = self.ram_slot_owner.iter().filter(|o| o.is_some()).count();
        self.stats.vram_resident = new_vram_cap;
        self.stats.ram_warm = ram_warm;
        self.stats.nvme_cold = total_experts.saturating_sub(new_vram_cap + ram_warm);
        self.stats.rescue_ring_slots = new_ring_cap;
        Ok(())
    }

    /// Captures a host-only `ExpertMap` snapshot for `GET /v1/expert-map`.
    pub fn snapshot_expert_map(
        &self,
        busy: bool,
        since: u64,
        events_since: u64,
        extra_counters: Vec<(&'static str, f64)>,
    ) -> ExpertMap {
        let n_layers = self.num_layers;
        let n_exp = self.num_experts;
        let mut state = Vec::with_capacity(n_layers * n_exp);
        let mut demand = Vec::with_capacity(n_layers * n_exp);
        for l in 0..n_layers {
            for e in 0..n_exp {
                let s = match self.tier_map[l][e] {
                    ExpertTier::VramResident(_) => RESIDENT,
                    ExpertTier::RamWarm(_) => HOT,
                    ExpertTier::NvmeCold => ABSENT,
                };
                state.push(s);
                demand.push(self.heat[l][e] as f64);
            }
        }
        let tot = self.stats.vram_hits + self.stats.ram_rescues + self.stats.nvme_rescues;
        let hit_pct = if tot > 0 {
            100.0 * self.stats.vram_hits as f64 / tot as f64
        } else {
            100.0
        };
        let mut counters = vec![
            ("vram_hit_pct", (hit_pct * 10.0).round() / 10.0),
            ("vram_hits", self.stats.vram_hits as f64),
            ("ram_rescues", self.stats.ram_rescues as f64),
            ("nvme_rescues", self.stats.nvme_rescues as f64),
            ("promotions", self.stats.bulk_promotions as f64),
            ("disk reads", self.stats.nvme_rescues as f64),
            ("inline rescues", (self.stats.ram_rescues + self.stats.nvme_rescues) as f64),
            ("experts moved", self.stats.bulk_promotions as f64),
        ];
        counters.extend(extra_counters);

        let events = self
            .events
            .recent(60.0, 256)
            .into_iter()
            .filter(|e| e.seq > events_since)
            .collect();
        let routes = self
            .routes
            .recent(30.0, 64)
            .into_iter()
            .filter(|r| r.seq > since)
            .collect();

        ExpertMap {
            layers: (0..n_layers).collect(),
            physical: Vec::new(),
            experts: n_exp,
            state,
            demand: Some(demand),
            slots: self.vram_cap,
            spare: self.ring_cap,
            world: 1,
            busy,
            counters,
            events,
            routes,
            rescue: None,
        }
    }
}

impl<B: ComputeBackend> Drop for Qwen4TidePager<B> {
    fn drop(&mut self) {
        self.maybe_save_priors(1);
        let _ = self.backend.destroy_event(self.route_ready_event);
        let _ = self.backend.destroy_event(self.rescue_done_event);
        if self.expert_pool.id != 0 {
            let _ = self.backend.free_device(self.expert_pool);
        }
        for &b in &self.slot_tables_gpu {
            let _ = self.backend.free_device(b);
        }
        let _ = self.backend.free_device(self.rescue_only_st_gpu);
        let _ = self.backend.free_device(self.merged_st_gpu);
        if let Some(ring) = &self.mapped_ring {
            let _ = self.backend.free_device(ring.dev);
            let _ = self.backend.free_pinned(ring.pinned);
        }
        for &(pb, _) in &self.ram_pinned_chunks {
            let _ = self.backend.free_pinned(pb);
        }
        let _ = self.backend.free_pinned(self.dma_pinned);
        let _ = self.backend.free_pinned(self.slot_update_pinned);
        let _ = self.backend.free_pinned(self.route_renorm_pinned);
    }
}
