//! Unified 3-Tier TideLM Adaptive Expert Pager (`VRAM -> Pinned/Pageable RAM -> NVMe Direct I/O`)
//! shared across Qwen4 (`NVFP4`, `40x256`, `top_k=8`) and NemoChonk (`MXFP4`, `29x512`, `top_k=10`).
//!
//! Includes cascading 3-tier self-warming streaming optimizations for 32 GB GPUs with limited
//! system DRAM (`nvme_cold > 0`):
//! 1. **Zero-Extra-IO NVMe -> Tier-1 RAM LRU Admission**: Inline and prefill NVMe rescues admit the
//!    already-read 4 KB-aligned slab into the coldest unrouted `RamWarm` slot so subsequent accesses
//!    hit zero-copy pinned RAM (`~0.04 ms`) instead of re-reading NVMe.
//! 2. **Cascading 3-Tier Periodic Rebalance**: Periodic `RamWarm <-> VramResident` swaps and bounded
//!    (`<= 4`/window) `NvmeCold -> VramResident` promotions run even when `nvme_cold > 0`, cascading
//!    evicted VRAM slabs into Tier-1 RAM rather than dropping them cold.
//! 3. **Scale-Invariant Relative Rescue Thresholds**: `rescue_threshold` (`0.10`) and
//!    `rescue_must_threshold` (`0.25`) are evaluated against each expert's share of the token's
//!    total routed weight (`wt / sum_k wt_k`), preserving identical behavior on `sum=1.0` routers
//!    (Qwen4) and `sum=3.16` routers (NemoChonk).

use crate::cpu_moe::{CpuExpertJob, CpuMoePool, DoorbellCoordinator, DoorbellGeometry};
use crate::expert_map::{EventLog, ExpertMap, RouteLog, ABSENT, EV_ADAPT, EV_RESCUE, HOT, RESIDENT};
use serde::{Deserialize, Serialize};
use smalltide_core::{
    ComputeBackend, DeviceBuf, DType, Event, ExpertId, PhysicalLayerId, PinnedBuf, Result,
    SmallTideError, Stream,
};
use smalltide_io::stide_pack::{ExpertSlabHeader, ExpertSlabLayout, StidePackReader};
use smalltide_io::win_direct_io::AlignedBuffer;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

pub const MISSING_SLOT: u32 = 0xFFFF_FFFF;
/// First `slot_update_pinned` row used by `adaptive_global_rebalance_fast` (rows 0..3 are the
/// forward pass's rescue staging rows).
const ADAPT_ST_ROW0: usize = 3;
/// Number of expert slabs allocated per Tier-1 RAM chunk (~408 MiB for NemoChonk MXFP4).
const RAM_CHUNK_SLOTS: usize = 128;

/// Chunked pageable Tier-1 RAM slab storage.
///
/// Stores slabs in independent exact-sized chunks (at most `RAM_CHUNK_SLOTS` slabs each)
/// allocated via `try_reserve_exact`. Unlike a monolithic `Vec<u8>` grown with `Vec::resize`,
/// expanding Tier-1 RAM when VRAM shrinks (Elastic KV growth or OS VRAM-pressure shrink)
/// allocates only the delta slots — never doubling capacity (~2x, e.g. 41.8 GB -> 83.6 GB OOM
/// abort on Windows HIP), never moving existing slab pointers held by `DoorbellCoordinator`,
/// and spilling cleanly to Tier-2 NVMe if host RAM is exhausted.
struct PageableRamPool {
    slab_bytes: usize,
    chunks: Vec<(Vec<u8>, usize)>,
    total_slots: usize,
}

impl PageableRamPool {
    fn new(slab_bytes: usize) -> Self {
        Self {
            slab_bytes,
            chunks: Vec::new(),
            total_slots: 0,
        }
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.total_slots == 0
    }

    #[inline]
    fn total_slots(&self) -> usize {
        self.total_slots
    }

    /// Appends up to `add_slots` slots in `chunk_slots`-sized chunks using `try_reserve_exact`.
    /// Returns the number of slots actually allocated.
    fn grow(&mut self, add_slots: usize, chunk_slots: usize, log_tag: &str) -> usize {
        let chunk_slots = chunk_slots.max(1);
        let mut added = 0usize;
        let mut rem = add_slots;
        while rem > 0 {
            let take = rem.min(chunk_slots);
            let Some(bytes) = take.checked_mul(self.slab_bytes) else {
                break;
            };
            let mut buf = Vec::new();
            if buf.try_reserve_exact(bytes).is_err() {
                eprintln!(
                    "[{log_tag}] Pageable RAM chunk alloc ({:.2} MiB, {take} slots) failed after +{added}/{add_slots} slots; spilling remaining experts to NVMe",
                    bytes as f64 / (1024.0 * 1024.0),
                );
                break;
            }
            buf.resize(bytes, 0);
            self.chunks.push((buf, take));
            self.total_slots += take;
            added += take;
            rem -= take;
        }
        added
    }

    #[inline]
    fn locate(&self, pi: usize) -> (usize, usize) {
        let mut off = pi;
        for (ci, &(_, cap)) in self.chunks.iter().enumerate() {
            if off < cap {
                return (ci, off);
            }
            off -= cap;
        }
        panic!(
            "pageable RAM slot {pi} out of bounds (total_slots={})",
            self.total_slots
        );
    }

    #[inline]
    fn slot_slice(&self, pi: usize) -> &[u8] {
        let (ci, off) = self.locate(pi);
        let start = off * self.slab_bytes;
        &self.chunks[ci].0[start..start + self.slab_bytes]
    }

    #[inline]
    fn slot_slice_mut(&mut self, pi: usize) -> &mut [u8] {
        let (ci, off) = self.locate(pi);
        let start = off * self.slab_bytes;
        &mut self.chunks[ci].0[start..start + self.slab_bytes]
    }

    #[inline]
    fn slot_ptr(&self, pi: usize) -> *const u8 {
        self.slot_slice(pi).as_ptr()
    }
}

/// How many Tier-1 RAM slots may be pinned. Windows HIP defaults to 0 (WDDM pinned-memory
/// limits; `SMALLTIDE_RAM_PINNED_GB` up to 3 opts in); other backends pin all of `ram_cap`.
/// Setting `SMALLTIDE_RAM_PINNED_GB` on another backend caps it too, which reproduces the
/// Windows HIP pageable-staging paths on a CUDA card.
fn pinned_ram_slot_cap(is_windows_hip: bool, slab_bytes: usize, ram_cap: usize) -> usize {
    let gb = std::env::var("SMALLTIDE_RAM_PINNED_GB")
        .ok()
        .and_then(|v| v.trim().parse::<f64>().ok());
    match (is_windows_hip, gb) {
        (true, gb) => ((gb.unwrap_or(0.0).clamp(0.0, 3.0) * (1u64 << 30) as f64) as usize) / slab_bytes,
        (false, Some(gb)) => (((gb.max(0.0) * (1u64 << 30) as f64) as usize) / slab_bytes).min(ram_cap),
        (false, None) => ram_cap,
    }
}

// ---- Mapped coherent route/token ring ----
pub const MAPPED_RING_STEPS: usize = 8;
pub const MAPPED_LAYER_STRIDE: usize = 512;
pub const MAPPED_READY_OFF: usize = 448;
pub const MAPPED_FINAL_BYTES: usize = 128;
pub const MAPPED_FINAL_READY_OFF: usize = 64;

pub struct MappedRingState {
    pub dev: DeviceBuf,
    pub pinned: PinnedBuf,
    pub num_layers: usize,
    pub layer_stride: usize,
    pub ready_off: usize,
    pub wts_off: usize,
    pub final_off: usize,
    pub step_stride: usize,
    pub seq: u64,
    pub timeouts: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TideRescueMode {
    /// Rescue missed experts whose relative routing weight >= `rescue_threshold` (plus MUST >= `rescue_must_threshold`).
    Threshold,
    /// Rescue 100% of every missed expert (0% skipped routing weight).
    Exact,
    /// Never rescue inline (except safety floor if all `top_k` experts for a row missed); rely on adaptive promotion.
    Disabled,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct TidePriorsFile {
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
pub struct TidePagerConfig {
    /// Maximum VRAM budget for the expert pool (in MiB). `0` = auto-fit (`free_vram - headroom`).
    pub vram_budget_mb: usize,
    /// Maximum System RAM budget for Tier-1 warm expert pool (in MiB).
    pub ram_budget_mb: usize,
    /// Number of rescue-ring slots appended to the VRAM pool (default `48`).
    pub rescue_ring_slots: usize,
    /// Reserve headroom in VRAM when auto-sizing (in MiB, default `1024`).
    pub vram_headroom_mb: usize,
    /// Inline miss rescue policy on paged GPUs (default `Threshold`).
    pub rescue_mode: TideRescueMode,
    /// Minimum relative routing weight (`0..1`) to rescue a missed expert in `Threshold` mode (default `0.10`).
    pub rescue_threshold: f32,
    /// Always rescue dominant missed experts >= this relative routing weight (default `0.25`).
    pub rescue_must_threshold: f32,
    /// Max non-MUST inline rescues per forward step across all layers (`0` = unlimited, default `160`).
    pub rescue_budget: usize,
    /// Persist learned routing priors to `<model_dir>/tide_priors.json` for warm starts.
    pub priors_update: bool,
}

impl Default for TidePagerConfig {
    fn default() -> Self {
        Self {
            vram_budget_mb: 0,
            ram_budget_mb: 6144,
            rescue_ring_slots: 48,
            vram_headroom_mb: 1024,
            rescue_mode: TideRescueMode::Threshold,
            rescue_threshold: 0.10,
            rescue_must_threshold: 0.25,
            rescue_budget: 160,
            priors_update: false,
        }
    }
}

/// Model-specific MoE geometry passed to [`TideExpertPager::initialize`].
#[derive(Debug, Clone)]
pub struct MoePagerGeometry {
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub expert_in_dim: usize,
    pub expert_inter_dim: usize,
    pub layout: ExpertSlabLayout,
    pub doorbell_geom: DoorbellGeometry,
    pub seed_priors_path: &'static str,
    pub log_tag: &'static str,
}

#[derive(Debug, Clone, Default)]
pub struct TidePagerStats {
    pub total_experts: usize,
    pub vram_resident: usize,
    pub ram_warm: usize,
    pub nvme_cold: usize,
    pub rescue_ring_slots: usize,
    pub slab_bytes: usize,
    pub vram_hits: u64,
    pub ram_rescues: u64,
    /// Subset of doorbell RAM misses assigned to GPU execution.
    pub gpu_rescue_pairs: u64,
    pub nvme_rescues: u64,
    pub rescues_skipped: u64,
    pub routed_weight_total: f64,
    pub routed_weight_skipped: f64,
    pub bulk_promotions: u64,
}

#[derive(Debug, Clone, Default)]
pub struct TideBulkRebalanceReport {
    pub promoted: usize,
    pub from_ram: usize,
    pub from_nvme: usize,
    pub elapsed_ms: f64,
}

/// On-disk `.stide` reader wrapper (`FILE_FLAG_NO_BUFFERING` / `O_DIRECT`).
pub struct StideExpertDatabase {
    pub reader: StidePackReader,
    pub layout: ExpertSlabLayout,
    pub num_layers: usize,
    pub num_experts: usize,
}

impl StideExpertDatabase {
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

// Distribute the two remainders from opposite ends. Giving both to
// the first layers can leave an unused RAM slot and a cold NVMe expert.
fn tier_counts(layer: usize, layers: usize, vram: usize, ram: usize, experts: usize) -> (usize, usize) {
    let hot = vram / layers + usize::from(layer < vram % layers);
    let warm = ram / layers + usize::from(layer >= layers - ram % layers);
    (hot, warm.min(experts - hot))
}

struct DecodeRescue {
    percent: u32,
    enabled: bool,
    // Indexed by RAM slot. Unmapped and newly allocated slots stay CPU-only.
    addresses: Vec<u64>,
    // A GPU-readable per-expert pointer table appended to the mapped doorbell.
    table: DeviceBuf,
}

/// Result of `try_stage_rescues_split` for one MoE layer.
#[derive(Debug, Clone, Copy, Default)]
pub struct StagedRescues {
    pub n_mapped: usize,
    pub n_in_place: usize,
    pub n_ring_spill: usize,
}

struct VmmExpertPool {
    chunk_bytes: usize,
    handles: Vec<u64>,
}

/// 3-Tier TideLM Adaptive Expert Pager (generic over `B: ComputeBackend`).
pub struct TideExpertPager<B: ComputeBackend> {
    backend: Arc<B>,
    db: Option<StideExpertDatabase>,
    stide_path: PathBuf,
    layout: ExpertSlabLayout,
    doorbell_geom: DoorbellGeometry,
    log_tag: &'static str,
    pub expert_dtype: DType,
    pub cfg_rescue_ring_slots: usize,
    cfg_ram_budget_mb: usize,
    pub num_layers: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub slab_bytes: usize,
    /// Single contiguous VRAM pool: `[0..vram_cap]` resident + `[vram_cap..vram_cap+ring_cap]` rescue ring!
    pub expert_pool: DeviceBuf,
    vmm_pool: Option<VmmExpertPool>,
    pub vram_cap: usize,
    pub ring_cap: usize,
    /// Per-layer GPU `slot_table [num_experts]` (`u32`, `MISSING_SLOT` if not in VRAM).
    pub slot_tables_gpu: Vec<DeviceBuf>,
    slot_tables_host: Vec<Vec<u32>>,
    pub rescue_only_st_gpu: DeviceBuf,
    pub merged_st_gpu: DeviceBuf,
    pub all_present_st_gpu: DeviceBuf,
    rescue_only_st_host: Vec<u32>,
    merged_st_host: Vec<u32>,
    cpu_moe_pool: Option<CpuMoePool>,
    doorbell_ring_dev: Option<DeviceBuf>,
    doorbell_ring_pinned: Option<PinnedBuf>,
    doorbell_coord: Option<DoorbellCoordinator>,
    decode_rescue: Option<DecodeRescue>,
    direct_pcie_decode: bool,
    direct_pcie_mtp_draft: bool,
    direct_pcie_complete: bool,
    direct_hit_counts_dev: Option<DeviceBuf>,
    direct_hit_counts_host: Vec<u32>,
    direct_decode_tokens: usize,
    doorbell_seq: u64,
    doorbell_active_range: (usize, usize),
    pub defer_doorbell_finish: bool,
    pending_doorbell_step: Option<(u64, usize)>,
    cpu_x_pinned: Option<PinnedBuf>,
    cpu_out_pinned: Option<PinnedBuf>,
    prefill_cpu_x_pinned: Option<PinnedBuf>,
    prefill_cpu_out_pinned: Option<PinnedBuf>,
    cpu_hidden: usize,
    cpu_inter: usize,
    prompt_hist: Vec<u32>,
    prompt_hist_tokens: u64,
    pub adapt_every: usize,
    pub adapt_swaps: usize,
    decode_windows_since_adapt: usize,
    adapt_window_hits: u64,
    adapt_window_misses: u64,
    adapt_in_flight: bool,
    /// The last async rebalance's DMAs on `copy_stream` may still read its rows of
    /// `slot_update_pinned` (and `dma_pinned`, see `adapt_dma_live`): the CPU must not
    /// rewrite them until `adapt_done_event` has completed on the host.
    adapt_staging_live: bool,
    /// The last async rebalance staged pageable Tier-1 slabs through `dma_pinned`. The
    /// forward pass rewrites `dma_pinned` from the CPU (rescues), so `wait_pending_adapt`
    /// must wait on the host, not only on the GPU (#18: overwritten slabs -> NaN -> 719).
    adapt_dma_live: bool,
    adapt_done_event: Event,
    prefill_batch_events: [Event; 2],
    prefill_dma_events: [Event; 2],
    pub all_ram_backed: bool,
    ram_backing: Vec<Vec<u32>>,
    lru_clock: u64,
    last_used: Vec<Vec<u64>>,
    vram_slot_owner: Vec<Option<(usize, usize)>>,
    ram_pinned_chunks: Vec<(PinnedBuf, usize)>,
    ram_pinned_cap: usize,
    ram_pageable: PageableRamPool,
    _ram_cap: usize,
    ram_slot_owner: Vec<Option<(usize, usize)>>,
    /// Round-robin cursor for fast O(1) bounded-window LRU eviction in Tier-1 RAM when `nvme_cold > 0`.
    ram_evict_cursor: usize,
    tier_map: Vec<Vec<ExpertTier>>,
    heat: Vec<Vec<f32>>,
    priors_path: Option<PathBuf>,
    pub priors_update: bool,
    priors_tokens: u64,
    priors_dirty_tokens: u64,
    priors_weights: Vec<Vec<f64>>,
    pub rescue_mode: TideRescueMode,
    pub rescue_threshold: f32,
    pub rescue_must_threshold: f32,
    pub rescue_budget: usize,
    step_rescues_used: usize,
    nvme_step_rescues_used: usize,
    pub copy_stream: Stream,
    pub route_ready_event: Event,
    pub rescue_done_event: Event,
    dma_pinned: PinnedBuf,
    dma_pinned_slots: usize,
    slot_update_pinned: PinnedBuf,
    route_renorm_pinned: PinnedBuf,
    nvme_buf: AlignedBuffer,
    pub all_resident: bool,
    pub stats: TidePagerStats,
    pub vram_bytes: usize,
    pub watch_routes: bool,
    pub mapped_ring: Option<MappedRingState>,
    pub ring_current: Option<(u64, DeviceBuf)>,
    pub events: EventLog,
    pub routes: RouteLog,
    pending_route: Vec<(u16, f32, bool)>,
}

impl<B: ComputeBackend> TideExpertPager<B> {
    pub fn initialize_with_geom(
        backend: Arc<B>,
        geom: MoePagerGeometry,
        stide_path: &Path,
        expert_dtype: DType,
        pager_cfg: &TidePagerConfig,
        copy_stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let layout = geom.layout;
        let num_layers = geom.num_layers;
        let num_experts = geom.num_experts;
        let top_k = geom.top_k;
        let log_tag = geom.log_tag;
        let total_experts = num_layers * num_experts;
        let slab_bytes = layout.aligned_slab_bytes;

        let vram_budget_bytes = if pager_cfg.vram_budget_mb > 0 {
            pager_cfg.vram_budget_mb * 1024 * 1024
        } else {
            let info = backend.device_info()?;
            let headroom = pager_cfg.vram_headroom_mb * 1024 * 1024;
            info.free_vram_bytes.saturating_sub(headroom)
        };

        let all_bytes = total_experts * slab_bytes;
        let min_vram_cap = num_layers * top_k;
        let backoff_step_bytes: usize = 512 * 1024 * 1024;
        let mut budget_bytes = vram_budget_bytes;

        let is_windows_hip = cfg!(windows)
            && backend
                .device_info()
                .map(|d| d.backend_name.eq_ignore_ascii_case("hip"))
                .unwrap_or(false);
        let vmm_wanted = std::env::var("SMALLTIDE_VMM_EXPERTS")
            .ok()
            .map(|v| {
                let s = v.trim().to_ascii_lowercase();
                !(s == "0" || s == "false" || s == "off" || s == "no")
            })
            .unwrap_or(!is_windows_hip);
        let vmm_attempt: Option<(DeviceBuf, Option<VmmExpertPool>, bool, usize, usize, usize)> =
            if vmm_wanted {
                backend.vmm_granularity().and_then(|gran| {
                    let probe = backend.vmm_create(gran).ok()?;
                    if backend.vmm_release(probe).is_err() {
                        return None;
                    }
                    let chunk_bytes = (64 * 1024 * 1024usize).div_ceil(gran) * gran;
                    let ring_default = pager_cfg.rescue_ring_slots.max(16);
                    let max_va_bytes =
                        ((total_experts + ring_default) * slab_bytes).div_ceil(chunk_bytes) * chunk_bytes;
                    let va = backend.vmm_reserve(max_va_bytes).ok()?;

                    let all_res_target = budget_bytes >= all_bytes;
                    let (target_cap, target_ring) = if all_res_target {
                        (total_experts, 0usize)
                    } else {
                        let ring_bytes = ring_default * slab_bytes;
                        let avail_for_res = budget_bytes.saturating_sub(ring_bytes);
                        let cap = (avail_for_res / slab_bytes)
                            .min(total_experts)
                            .max(min_vram_cap);
                        (cap, ring_default)
                    };
                    let target_bytes = (target_cap + target_ring) * slab_bytes;
                    let target_chunks = target_bytes.div_ceil(chunk_bytes);
                    let mut handles = Vec::with_capacity(target_chunks);
                    let mut oom = false;
                    for i in 0..target_chunks {
                        match backend.vmm_create(chunk_bytes) {
                            Ok(h) => {
                                if let Err(e) = backend.vmm_map(va, i * chunk_bytes, h) {
                                    let _ = backend.vmm_release(h);
                                    eprintln!("[{log_tag}] VMM map failed at chunk {i} ({e}); falling back to alloc_device");
                                    for (j, old_h) in handles.drain(..).enumerate().rev() {
                                        let _ = backend.vmm_unmap(va, j * chunk_bytes, chunk_bytes);
                                        let _ = backend.vmm_release(old_h);
                                    }
                                    let _ = backend.free_device(va);
                                    return None;
                                }
                                handles.push(h);
                            }
                            Err(_) => {
                                oom = true;
                                break;
                            }
                        }
                    }
                    if oom && handles.len() > 2 {
                        if let Some(h) = handles.pop() {
                            let idx = handles.len();
                            let _ = backend.vmm_unmap(va, idx * chunk_bytes, chunk_bytes);
                            let _ = backend.vmm_release(h);
                        }
                    }
                    let mapped_bytes = handles.len() * chunk_bytes;
                    let mapped_slots = mapped_bytes / slab_bytes;
                    let (final_res, final_cap, final_ring) = if mapped_slots >= total_experts {
                        (true, total_experts, 0usize)
                    } else {
                        let cap = mapped_slots.saturating_sub(ring_default);
                        if cap < min_vram_cap {
                            for (j, old_h) in handles.drain(..).enumerate().rev() {
                                let _ = backend.vmm_unmap(va, j * chunk_bytes, chunk_bytes);
                                let _ = backend.vmm_release(old_h);
                            }
                            let _ = backend.free_device(va);
                            return None;
                        }
                        (false, cap.min(target_cap), ring_default)
                    };
                    let need_chunks = ((final_cap + final_ring) * slab_bytes).div_ceil(chunk_bytes);
                    while handles.len() > need_chunks {
                        if let Some(h) = handles.pop() {
                            let idx = handles.len();
                            let _ = backend.vmm_unmap(va, idx * chunk_bytes, chunk_bytes);
                            let _ = backend.vmm_release(h);
                        }
                    }
                    let final_bytes = handles.len() * chunk_bytes;
                    Some((
                        va,
                        Some(VmmExpertPool { chunk_bytes, handles }),
                        final_res,
                        final_cap,
                        final_ring,
                        final_bytes,
                    ))
                })
            } else {
                None
            };

        let (expert_pool, vmm_pool, all_resident, vram_cap, ring_cap, pool_bytes) =
            if let Some(v) = vmm_attempt {
                v
            } else {
                loop {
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
                        Ok(buf) => break (buf, None, all_res, cap, ring, pool_bytes),
                        Err(err) => {
                            if cap <= min_vram_cap {
                                return Err(err);
                            }
                            let next_budget = pool_bytes.saturating_sub(backoff_step_bytes);
                            eprintln!(
                                "[{log_tag}] VRAM pool alloc ({:.2} GiB, {} slots) failed ({err}); stepping down to {:.2} GiB and retrying...",
                                pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                                pool_slots,
                                next_budget as f64 / (1024.0 * 1024.0 * 1024.0),
                            );
                            budget_bytes = next_budget;
                        }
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
        let all_present_st_gpu = backend.alloc_device(num_experts * 4)?;
        vram_bytes += 3 * num_experts * 4;
        let rescue_only_st_host = vec![MISSING_SLOT; num_experts];
        let merged_st_host = vec![MISSING_SLOT; num_experts];
        {
            let zeros = vec![0u8; num_experts * 4];
            let p_tmp = backend.alloc_pinned(num_experts * 4)?;
            unsafe {
                backend.pinned_as_mut_slice(p_tmp)?.copy_from_slice(&zeros);
            }
            backend.memcpy_h2d_async(all_present_st_gpu, 0, p_tmp, 0, num_experts * 4, copy_stream)?;
            backend.sync_stream(copy_stream)?;
            let _ = backend.free_pinned(p_tmp);
        }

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
        let max_pinned_slots = pinned_ram_slot_cap(is_windows_hip, slab_bytes, ram_cap);
        let mut rem_ram = ram_cap.min(max_pinned_slots);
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
        let mut ram_pageable = PageableRamPool::new(slab_bytes);
        let want_pageable = ram_cap.saturating_sub(ram_pinned_cap);
        ram_pageable.grow(want_pageable, RAM_CHUNK_SLOTS, log_tag);
        let ram_cap = ram_pinned_cap + ram_pageable.total_slots();
        let all_ram_backed = all_ram_backed && ram_cap >= total_experts;
        let mut ram_slot_owner = vec![None; ram_cap];

        let dma_pinned_slots = 16usize.max(ring_cap.min(32));
        let dma_pinned = backend.alloc_pinned(dma_pinned_slots * slab_bytes)?;
        // Rows 0..3 belong to the forward pass (rescue / clear / commit); rows
        // `ADAPT_ST_ROW0 + l` belong to the async rebalance, which may still be reading them.
        let slot_update_pinned = backend.alloc_pinned((ADAPT_ST_ROW0 + num_layers) * num_experts * 4)?;
        let nvme_buf = AlignedBuffer::alloc(slab_bytes)?;

        let mut slot_tables_host = vec![vec![MISSING_SLOT; num_experts]; num_layers];
        let mut vram_slot_owner = vec![None; vram_cap];
        let mut tier_map = vec![vec![ExpertTier::NvmeCold; num_experts]; num_layers];
        let mut heat = vec![vec![0.0f32; num_experts]; num_layers];

        let priors_path = stide_path.parent().map(|d| d.join("tide_priors.json"));
        let mut priors_tokens: u64 = 0;
        let mut priors_weights = vec![vec![0.0f64; num_experts]; num_layers];
        let mut loaded_priors = false;
        let mut candidate_paths: Vec<PathBuf> = Vec::new();
        if let Some(ref p) = priors_path {
            candidate_paths.push(p.clone());
        }
        if !geom.seed_priors_path.is_empty() {
            candidate_paths.push(PathBuf::from(geom.seed_priors_path));
        }
        for cand in candidate_paths {
            if let Ok(raw) = std::fs::read_to_string(&cand) {
                if let Ok(pf) = serde_json::from_str::<TidePriorsFile>(&raw) {
                    // Also allow loading a 29-layer (trunk+MTP) priors file when running a 28-layer
                    // trunk-only instance (or vice versa, seeding the shared trunk prefix!).
                    let usable_layers = pf.num_layers.min(num_layers);
                    if (pf.num_layers == num_layers || (pf.num_layers >= 28 && num_layers >= 28))
                        && pf.num_experts == num_experts
                        && pf.weights.len() >= usable_layers
                        && pf.weights.iter().take(usable_layers).all(|r| r.len() == num_experts)
                        && pf.tokens > 0
                        && pf.weights.iter().take(usable_layers).flatten().any(|&w| w > 0.0)
                    {
                        priors_tokens = pf.tokens;
                        for l in 0..usable_layers {
                            let max_w = pf.weights[l]
                                .iter()
                                .copied()
                                .fold(0.0f32, f32::max)
                                .max(1e-6);
                            for e in 0..num_experts {
                                let w = pf.weights[l][e].max(0.0);
                                priors_weights[l][e] = w as f64;
                                heat[l][e] = (w / max_w) * 4.0;
                            }
                        }
                        loaded_priors = true;
                        if !all_resident {
                            eprintln!(
                                "[{log_tag}] Loaded warm-start routing priors from {} ({} tokens)",
                                cand.display(),
                                priors_tokens
                            );
                        }
                        break;
                    }
                }
            }
        }

        let mut planned_tier = vec![vec![2u8; num_experts]; num_layers];
        if all_resident {
            for row in &mut planned_tier {
                row.fill(0);
            }
        } else if loaded_priors {
            let mut vram_left = vram_cap;
            let mut ranked: Vec<(f64, usize, usize)> = Vec::with_capacity(total_experts);
            for l in 0..num_layers {
                let mut layer_ord: Vec<(f64, usize)> = (0..num_experts)
                    .map(|e| (priors_weights[l][e], e))
                    .collect();
                layer_ord.sort_by(|a, b| b.0.total_cmp(&a.0));
                for (rank, &(w, e)) in layer_ord.iter().enumerate() {
                    if rank < top_k && vram_left > 0 {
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
            for (l, row) in planned_tier.iter_mut().enumerate() {
                let (hot, warm) = tier_counts(l, num_layers, vram_cap, ram_cap, num_experts);
                row[..hot].fill(0);
                row[hot..hot + warm].fill(1);
            }
        }

        let mut v_cursor = 0usize;
        let mut r_cursor = 0usize;

        eprintln!(
            "[{log_tag}] Loading experts: Tier-0 VRAM = {}/{} ({:.1}%, {:.2} GiB{}{}) | Tier-1 RAM = {} ({:.2} GiB, {} pinned{}) | Tier-2 NVMe = {} | rescue={:?}(t={:.2}, must={:.2}, budget={})",
            vram_cap,
            total_experts,
            100.0 * vram_cap as f64 / total_experts as f64,
            pool_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if ring_cap > 0 { format!(" + {ring_cap} ring") } else { String::new() },
            if let Some(ref v) = vmm_pool { format!(", vmm={}MiB", v.chunk_bytes / (1024 * 1024)) } else { String::new() },
            ram_cap,
            (ram_cap * slab_bytes) as f64 / (1024.0 * 1024.0 * 1024.0),
            ram_pinned_cap,
            if all_ram_backed { ", in-place LRU" } else if ram_cap > 0 { ", cascading 3-tier LRU" } else { "" },
            if all_ram_backed { 0 } else { total_experts.saturating_sub(vram_cap + ram_cap) },
            pager_cfg.rescue_mode,
            pager_cfg.rescue_threshold,
            pager_cfg.rescue_must_threshold,
            pager_cfg.rescue_budget,
        );

        if !all_resident && ram_cap == 0 && vram_cap < total_experts {
            eprintln!(
                "[{log_tag}] WARNING: Only {}/{} ({:.1}%) experts fit in VRAM with Tier-1 RAM disabled (SMALLTIDE_EXPERT_RAM_MB=0) and rescue={:?}. \
                 Missing experts will fall back to NVMe or be skipped, which can severely degrade output quality. \
                 Raise SMALLTIDE_EXPERT_VRAM_MB, set SMALLTIDE_EXPERT_RAM_MB > 0, or reduce SMALLTIDE_LANES.",
                vram_cap,
                total_experts,
                100.0 * vram_cap as f64 / total_experts as f64,
                pager_cfg.rescue_mode,
            );
        }

        for l in 0..num_layers {
            for e in 0..num_experts {
                last_used[l][e] = (heat[l][e].max(0.0) * 100.0) as u64;
            }
        }

        use std::io::{Read as _, Seek as _, SeekFrom};
        let mut bulk_file = std::fs::File::open(stide_path)?;
        let mut header_16 = [0u8; 16];
        bulk_file.read_exact(&mut header_16)?;
        let file_total_slabs = u32::from_le_bytes(header_16[8..12].try_into().unwrap()) as usize;
        let toc_entries = file_total_slabs.max(total_experts);
        let mut toc_body = vec![0u8; toc_entries * 16];
        bulk_file.read_exact(&mut toc_body)?;
        let slab_offset = |layer: usize, exp: usize| -> u64 {
            let idx = layer * num_experts + exp;
            let o = idx * 16;
            u64::from_le_bytes(toc_body[o..o + 8].try_into().unwrap())
        };
        let mut cur_file_pos = (16 + toc_body.len()) as u64;

        let mut batch_slots: Vec<(usize, usize, usize)> = Vec::with_capacity(dma_pinned_slots);
        for layer in 0..num_layers {
            for exp in 0..num_experts {
                let target_tier = planned_tier[layer][exp];
                if all_ram_backed {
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
                        bulk_file.read_exact(ram_pageable.slot_slice_mut(pi))?;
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
                                dst[bi * slab_bytes..(bi + 1) * slab_bytes]
                                    .copy_from_slice(ram_pageable.slot_slice(pi));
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
                        bulk_file.read_exact(ram_pageable.slot_slice_mut(pi))?;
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

        let stats = TidePagerStats {
            total_experts,
            vram_resident: v_cursor,
            ram_warm: r_cursor,
            nvme_cold: total_experts.saturating_sub(v_cursor + r_cursor),
            rescue_ring_slots: ring_cap,
            slab_bytes,
            ..Default::default()
        };
        eprintln!(
            "[{log_tag}] Ready in {:.2}s (all_resident={}, in_place_lru={})",
            t0.elapsed().as_secs_f64(),
            all_resident,
            all_ram_backed
        );

        drop(bulk_file);
        let db = if all_resident || all_ram_backed {
            None
        } else {
            Some(StideExpertDatabase::open_with_layout(
                layout,
                num_layers,
                num_experts,
                stide_path,
            )?)
        };

        let route_ready_event = backend.create_event()?;
        let rescue_done_event = backend.create_event()?;
        let adapt_done_event = backend.create_event()?;
        let prefill_batch_events = [backend.create_event()?, backend.create_event()?];
        let prefill_dma_events = [backend.create_event()?, backend.create_event()?];
        let route_row_bytes = 2 * top_k * 4;
        let route_renorm_pinned = backend.alloc_pinned(4096 * route_row_bytes)?;

        let cpu_miss_wanted = match std::env::var("SMALLTIDE_CPU_MISS") {
            Ok(v) => {
                let s = v.trim().to_ascii_lowercase();
                !(s.is_empty() || matches!(s.as_str(), "0" | "false" | "off" | "no"))
            }
            Err(_) => false,
        };
        let cpu_miss_threads: Option<usize> = std::env::var("SMALLTIDE_CPU_MISS_THREADS")
            .ok()
            .and_then(|s| s.trim().parse().ok());
        let adapt_every: usize = std::env::var("SMALLTIDE_ADAPT_EVERY")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(64);
        let adapt_swaps: usize = std::env::var("SMALLTIDE_ADAPT_SWAPS")
            .ok()
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(96);
        let supports_cpu_fp4 = matches!(expert_dtype, DType::NVFP4 | DType::MXFP4);
        let (cpu_moe_pool, cpu_x_pinned, cpu_out_pinned) =
            if cpu_miss_wanted && all_ram_backed && !all_resident && supports_cpu_fp4 {
                let pool = CpuMoePool::new(cpu_miss_threads);
                let x_pin = backend.alloc_pinned(16 * geom.expert_in_dim * 4)?;
                let out_pin = backend.alloc_pinned(16 * top_k * geom.expert_in_dim * 4)?;
                eprintln!(
                    "[{log_tag}] CPU FP4 miss pool enabled ({} threads, simd={}, adapt_every={}, adapt_swaps={})",
                    pool.n_threads,
                    pool.simd.label(),
                    adapt_every,
                    adapt_swaps
                );
                (Some(pool), Some(x_pin), Some(out_pin))
            } else {
                (None, None, None)
            };

        let doorbell_wanted = match std::env::var("SMALLTIDE_DOORBELL") {
            Ok(v) => {
                let s = v.trim().to_ascii_lowercase();
                !(s.is_empty() || matches!(s.as_str(), "0" | "false" | "off" | "no"))
            }
            Err(_) => !cpu_miss_wanted,
        };
        let can_doorbell_ram = all_ram_backed || stats.nvme_cold == 0;
        let db_geom = geom.doorbell_geom;
        let mut decode_rescue = None;
        let mut direct_pcie_decode = false;
        let mut direct_pcie_mtp_draft = false;
        let mut direct_pcie_complete = false;
        let mut direct_hit_counts_dev: Option<DeviceBuf> = None;

        let legacy_gpu_rescue_pct = std::env::var("SMALLTIDE_NEMOCHONK_GPU_RESCUE_PCT")
            .ok()
            .and_then(|s| s.trim().parse::<u32>().ok())
            .unwrap_or(0)
            .min(100);
        // `SMALLTIDE_NEMOCHONK_DIRECT_PCIE`:
        // - default / `mtp` / `hybrid`: Direct GPU PCIe on MTP Draft (zero-sync 1-AutoGraph!) +
        //   CPU AVX-512-VNNI Doorbell on Trunk Verify (highest DDR5 bandwidth on Windows WDDM).
        // - `all` / `trunk` / `full`: Direct GPU PCIe on BOTH MTP and Trunk (0 CPU doorbell threads).
        // - `0` / `off` / `false`: Disable Direct GPU PCIe completely.
        let (direct_pcie_trunk_wanted, direct_pcie_mtp_wanted) =
            match std::env::var("SMALLTIDE_NEMOCHONK_DIRECT_PCIE") {
                Ok(v) => {
                    let s = v.trim().to_ascii_lowercase();
                    if s.is_empty() || matches!(s.as_str(), "0" | "false" | "off" | "no") {
                        (false, false)
                    } else if matches!(s.as_str(), "all" | "trunk" | "full") {
                        (true, true)
                    } else {
                        (false, true)
                    }
                }
                Err(_) => (false, true),
            };

        let can_direct_pcie_arch = backend.supports_nemochonk_direct_pcie_decode()
            && can_doorbell_ram
            && !all_resident
            && expert_dtype == DType::MXFP4
            && num_experts == 512
            && top_k == 10;

        let build_direct_addresses = || -> (Vec<u64>, bool) {
            let mut addresses = Vec::new();
            for &(pb, count) in &ram_pinned_chunks {
                let addr = backend.pinned_device_address(pb).unwrap_or(0);
                addresses.extend((0..count).map(|i| {
                    if addr == 0 { 0 } else { addr + (i * slab_bytes) as u64 }
                }));
            }
            let mut all_covered = !addresses.is_empty();
            if all_covered {
                'cov: for (l, layer) in tier_map.iter().enumerate() {
                    for (e, tier) in layer.iter().enumerate() {
                        if matches!(tier, ExpertTier::VramResident(_)) {
                            continue;
                        }
                        let rslot = if all_ram_backed {
                            ram_backing[l][e] as usize
                        } else if let ExpertTier::RamWarm(s) = tier {
                            *s
                        } else {
                            usize::MAX
                        };
                        if addresses.get(rslot).copied().unwrap_or(0) == 0 {
                            all_covered = false;
                            break 'cov;
                        }
                    }
                }
            }
            (addresses, all_covered)
        };

        let doorbell_eligible = doorbell_wanted
            && can_doorbell_ram
            && !all_resident
            && supports_cpu_fp4
            && geom.expert_in_dim <= db_geom.max_hidden;
        let try_full_direct_pcie = can_direct_pcie_arch
            && (direct_pcie_trunk_wanted || (direct_pcie_mtp_wanted && !doorbell_eligible));

        let mut direct_pair: Option<(DeviceBuf, PinnedBuf)> = None;
        if try_full_direct_pcie {
            let (addresses, all_covered) = build_direct_addresses();
            if all_covered {
                let table_bytes = total_experts * 8;
                if let Ok((dev, pin)) = backend.alloc_host_signal(table_bytes) {
                    if let Ok(hits_dev) = backend.alloc_device(total_experts * 4) {
                        let _ = backend.zero_f32(hits_dev, total_experts, copy_stream);
                        let _ = backend.sync_stream(copy_stream);
                        decode_rescue = Some(DecodeRescue {
                            percent: 0,
                            enabled: false,
                            addresses,
                            table: dev.slice(0, table_bytes),
                        });
                        direct_hit_counts_dev = Some(hits_dev);
                        direct_pcie_decode = true;
                        direct_pcie_mtp_draft = true;
                        direct_pcie_complete = true;
                        direct_pair = Some((dev, pin));
                        eprintln!(
                            "[{log_tag}] Direct GPU PCIe decode enabled (100% pinned RAM mapped, 0 CPU doorbell threads, mode={}, adapt_every={} tok, adapt_swaps={})",
                            if all_ram_backed { "all-ram" } else { "partitioned-vram+ram" },
                            adapt_every,
                            adapt_swaps,
                        );
                    }
                }
            }
        }

        let (doorbell_ring_dev, doorbell_ring_pinned, doorbell_coord) = if let Some((dev, pin)) = direct_pair {
            (Some(dev), Some(pin), None)
        } else if doorbell_eligible {
            let ring_bytes = db_geom.header_bytes + num_layers * db_geom.layer_stride;
            let percent = legacy_gpu_rescue_pct;
            let mut addresses = Vec::new();
            let mut hybrid_mtp_direct = false;
            if direct_pcie_mtp_wanted && can_direct_pcie_arch {
                let (addrs, all_covered) = build_direct_addresses();
                if all_covered {
                    addresses = addrs;
                    hybrid_mtp_direct = true;
                }
            }
            if addresses.is_empty() && percent > 0 && expert_dtype == DType::MXFP4 && num_experts == 512 && top_k == 10 {
                for &(pb, count) in &ram_pinned_chunks {
                    let addr = backend.pinned_device_address(pb).unwrap_or(0);
                    addresses.extend((0..count).map(|i| {
                        if addr == 0 { 0 } else { addr + (i * slab_bytes) as u64 }
                    }));
                }
                if !addresses.iter().any(|&a| a != 0) {
                    addresses.clear();
                    eprintln!("[{log_tag}] No GPU-mapped expert RAM, keeping CPU doorbell");
                }
            }
            let table_bytes = if addresses.is_empty() { 0 } else { total_experts * 8 };
            match backend.alloc_host_signal(ring_bytes + table_bytes) {
                Ok((dev, pin)) => {
                    let ring_host_ptr = unsafe {
                        let sl = backend.pinned_as_mut_slice(pin)?;
                        sl.fill(0);
                        sl.as_mut_ptr() as usize
                    };
                    let resolve_rslot = |rslot: usize| -> Result<usize> {
                        let mut off = rslot;
                        for &(pb, cap) in &ram_pinned_chunks {
                            if off < cap {
                                let sl = unsafe { backend.pinned_as_mut_slice(pb)? };
                                return Ok(unsafe { sl.as_ptr().add(off * slab_bytes) as usize });
                            }
                            off -= cap;
                        }
                        let pi = rslot - ram_pinned_cap;
                        Ok(ram_pageable.slot_ptr(pi) as usize)
                    };
                    let mut slab_ptrs = vec![0usize; total_experts];
                    for l in 0..num_layers {
                        for e in 0..num_experts {
                            if all_ram_backed {
                                slab_ptrs[l * num_experts + e] =
                                    resolve_rslot(ram_backing[l][e] as usize)?;
                            } else if let ExpertTier::RamWarm(rslot) = tier_map[l][e] {
                                slab_ptrs[l * num_experts + e] = resolve_rslot(rslot)?;
                            }
                        }
                    }
                    if table_bytes != 0 {
                        decode_rescue = Some(DecodeRescue {
                            percent,
                            enabled: percent > 0,
                            addresses,
                            table: dev.slice(ring_bytes, table_bytes),
                        });
                        if hybrid_mtp_direct {
                            if let Ok(hits_dev) = backend.alloc_device(total_experts * 4) {
                                let _ = backend.zero_f32(hits_dev, total_experts, copy_stream);
                                let _ = backend.sync_stream(copy_stream);
                                direct_hit_counts_dev = Some(hits_dev);
                            }
                            direct_pcie_mtp_draft = true;
                            direct_pcie_complete = true;
                        }
                        if percent > 0 {
                            eprintln!("[{log_tag}] Decode GPU rescue enabled ({percent}% of eligible unique misses)");
                        }
                    }
                    let coord = DoorbellCoordinator::spawn_with_geom(
                        ring_host_ptr,
                        slab_ptrs,
                        num_layers,
                        num_experts,
                        geom.expert_in_dim,
                        geom.expert_inter_dim,
                        slab_bytes,
                        db_geom,
                        cpu_miss_threads,
                    );
                    eprintln!(
                        "[{log_tag}] Graph-captured mapped doorbell enabled ({:.1} MiB coherent ring, {} CPU threads, simd={}, mode={}, direct_pcie_mtp_draft={}, adapt_every={} tok, adapt_swaps={})",
                        ring_bytes as f64 / (1024.0 * 1024.0),
                        coord.n_threads,
                        coord.simd.label(),
                        if all_ram_backed { "all-ram" } else { "partitioned-vram+ram" },
                        direct_pcie_mtp_draft,
                        adapt_every,
                        adapt_swaps,
                    );
                    (Some(dev), Some(pin), Some(coord))
                }
                Err(e) => {
                    eprintln!(
                        "[{log_tag}] Doorbell coherent ring alloc failed ({e}); falling back to 2-Pass GPU LRU"
                    );
                    (None, None, None)
                }
            }
        } else {
            (None, None, None)
        };

        let backend_is_hip = backend.device_info().map_or(false, |i| i.backend_name == "hip");
        let ring_wanted = match std::env::var("SMALLTIDE_MAPPED_RING") {
            Ok(v) => {
                let s = v.trim().to_ascii_lowercase();
                !(s.is_empty() || matches!(s.as_str(), "0" | "false" | "off" | "no"))
            }
            Err(_) => backend_is_hip,
        };
        let mapped_ring = if ring_wanted {
            let (layer_stride, ready_off, wts_off) = if top_k <= 8 {
                (MAPPED_LAYER_STRIDE, MAPPED_READY_OFF, 128usize)
            } else {
                (640usize, 576usize, 192usize)
            };
            let final_off = num_layers * layer_stride;
            let step_stride = final_off + MAPPED_FINAL_BYTES;
            let ring_bytes = step_stride * MAPPED_RING_STEPS;
            match backend.alloc_host_signal(ring_bytes) {
                Ok((dev, pinned)) => {
                    if let Ok(sl) = unsafe { backend.pinned_as_mut_slice(pinned) } {
                        sl.fill(0);
                    }
                    eprintln!(
                        "[{log_tag}] mapped coherent route ring enabled ({} steps x {} B, {} layers)",
                        MAPPED_RING_STEPS, step_stride, num_layers
                    );
                    Some(MappedRingState {
                        dev,
                        pinned,
                        num_layers,
                        layer_stride,
                        ready_off,
                        wts_off,
                        final_off,
                        step_stride,
                        seq: 0,
                        timeouts: 0,
                    })
                }
                Err(e) => {
                    eprintln!(
                        "[{log_tag}] mapped ring alloc failed ({e}); falling back to D2H sync transport"
                    );
                    None
                }
            }
        } else {
            None
        };

        let mut pager = Self {
            backend,
            db,
            stide_path: stide_path.to_path_buf(),
            layout,
            doorbell_geom: db_geom,
            log_tag,
            expert_dtype,
            cfg_rescue_ring_slots: pager_cfg.rescue_ring_slots.max(16),
            cfg_ram_budget_mb: pager_cfg.ram_budget_mb,
            num_layers,
            num_experts,
            top_k,
            slab_bytes,
            expert_pool,
            vmm_pool,
            vram_cap,
            ring_cap,
            slot_tables_gpu,
            slot_tables_host,
            rescue_only_st_gpu,
            merged_st_gpu,
            all_present_st_gpu,
            rescue_only_st_host,
            merged_st_host,
            cpu_moe_pool,
            doorbell_ring_dev,
            doorbell_ring_pinned,
            doorbell_coord,
            decode_rescue,
            direct_pcie_decode,
            direct_pcie_mtp_draft,
            direct_pcie_complete,
            direct_hit_counts_dev,
            direct_hit_counts_host: if direct_pcie_decode || direct_pcie_mtp_draft { vec![0u32; total_experts] } else { Vec::new() },
            direct_decode_tokens: 0,
            doorbell_seq: 0,
            doorbell_active_range: (0, num_layers),
            defer_doorbell_finish: false,
            pending_doorbell_step: None,
            cpu_x_pinned,
            cpu_out_pinned,
            prefill_cpu_x_pinned: None,
            prefill_cpu_out_pinned: None,
            cpu_hidden: geom.expert_in_dim,
            cpu_inter: geom.expert_inter_dim,
            prompt_hist: vec![0u32; total_experts],
            prompt_hist_tokens: 0,
            adapt_every,
            adapt_swaps,
            decode_windows_since_adapt: 0,
            adapt_window_hits: 0,
            adapt_window_misses: 0,
            adapt_in_flight: false,
            adapt_staging_live: false,
            adapt_dma_live: false,
            adapt_done_event,
            prefill_batch_events,
            prefill_dma_events,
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
            ram_evict_cursor: 0,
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
        };
        pager.refresh_rescue_table()?;
        Ok(pager)
    }

    /// Initializes a **zero-file, zero-RAM-pool** synthetic VRAM-only expert pool for performance
    /// benchmarking on low-DRAM machines (e.g. 16 GB VRAM + 16 GB system DRAM, no 60 GB model
    /// checkpoint required). Allocates `vram_budget_mb` of VRAM filled with valid neuron-major
    /// MXFP4 slabs (~15% ReLU^2 active sparsity) and aliases all `(layer, expert)` pairs across
    /// the VRAM pool with `all_resident = true` (100% VRAM hit, 0 MB Tier-1 RAM, 0 disk I/O).
    pub fn initialize_synthetic(
        backend: Arc<B>,
        geom: MoePagerGeometry,
        expert_dtype: DType,
        vram_budget_mb: usize,
        copy_stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let layout = geom.layout;
        let num_layers = geom.num_layers;
        let num_experts = geom.num_experts;
        let top_k = geom.top_k;
        let log_tag = geom.log_tag;
        let total_experts = num_layers * num_experts;
        let slab_bytes = layout.aligned_slab_bytes;

        let budget_bytes = if vram_budget_mb > 0 {
            vram_budget_mb * 1024 * 1024
        } else {
            let info = backend.device_info()?;
            let free = info.free_vram_bytes.saturating_sub(1536 * 1024 * 1024);
            free.min(4096 * 1024 * 1024)
        };
        let vram_cap = (budget_bytes / slab_bytes).clamp(32, total_experts);
        let pool_bytes = vram_cap * slab_bytes;
        let expert_pool = backend.alloc_device(pool_bytes)?;

        // Build 8 distinct realistic neuron-major MXFP4 slabs (~15% positive W1 rows -> realistic
        // ~85% ReLU^2 sparsity so sparse W2 bitmask timings match real Mistral 5 Nano workloads!)
        // and stream them across the VRAM pool via a tiny 8-slab pinned staging buffer (~26 MiB RAM).
        let dma_pinned_slots = 8usize.min(vram_cap);
        let dma_pinned = backend.alloc_pinned(dma_pinned_slots * slab_bytes)?;
        let latent = geom.expert_in_dim;
        let inter = geom.expert_inter_dim;
        unsafe {
            let dst = backend.pinned_as_mut_slice(dma_pinned)?;
            for s in 0..dma_pinned_slots {
                let base = s * slab_bytes;
                dst[base..base + slab_bytes].fill(0);
                let mut hdr = ExpertSlabHeader {
                    w13_outer_scale: 1.0,
                    w2_outer_scale: 1.0,
                    w13_weight_offset: layout.w13_weight_offset as u32,
                    w13_scale_offset: layout.w13_scale_offset as u32,
                    w2_weight_offset: layout.w2_weight_offset as u32,
                    w2_scale_offset: layout.w2_scale_offset as u32,
                    dtype_tag: 4,
                    _reserved: [0; 9],
                };
                hdr._reserved[0] = 1; // Neuron-major W2 (`nc_moe_w2_neuron_major_sparse` + bitmask!)
                let hdr_bytes = std::slice::from_raw_parts(
                    &hdr as *const ExpertSlabHeader as *const u8,
                    std::mem::size_of::<ExpertSlabHeader>(),
                );
                dst[base..base + hdr_bytes.len()].copy_from_slice(hdr_bytes);

                let w1_row_bytes = latent / 2;
                let w1_s_row = latent / 32;
                for n in 0..inter {
                    let active_row = (n + s) % 7 == 0; // ~14.3% active neurons
                    let sign_bit = if active_row { 0u8 } else { 8u8 };
                    let roff = base + layout.w13_weight_offset + n * w1_row_bytes;
                    let pat_lo = ((s * 3 + n) % 3) as u8 | sign_bit;
                    let pat_hi = ((s * 5 + n + 1) % 3) as u8 | sign_bit;
                    let bval = pat_lo | (pat_hi << 4);
                    dst[roff..roff + w1_row_bytes].fill(bval);
                    let soff = base + layout.w13_scale_offset + n * w1_s_row;
                    dst[soff..soff + w1_s_row].fill(119); // 2^-8 -> bounded activations
                }
                let w2_off = base + layout.w2_weight_offset;
                for (i, b) in dst[w2_off..w2_off + layout.w2_weight_bytes].iter_mut().enumerate() {
                    let lo = ((s * 7 + i) & 3) as u8 | if (i & 1) == 0 { 0 } else { 8 };
                    let hi = ((s * 11 + i) & 3) as u8 | if (i & 2) == 0 { 0 } else { 8 };
                    *b = lo | (hi << 4);
                }
                let s2_off = base + layout.w2_scale_offset;
                dst[s2_off..s2_off + layout.w2_scale_bytes].fill(119);
            }
        }
        let mut uploaded = 0usize;
        while uploaded < vram_cap {
            let take = (vram_cap - uploaded).min(dma_pinned_slots);
            backend.memcpy_h2d_async(
                expert_pool,
                uploaded * slab_bytes,
                dma_pinned,
                0,
                take * slab_bytes,
                copy_stream,
            )?;
            uploaded += take;
        }
        backend.sync_stream(copy_stream)?;

        let slot_update_pinned = backend.alloc_pinned(num_experts * 4)?;
        let mut slot_tables_gpu = Vec::with_capacity(num_layers);
        let mut slot_tables_host = Vec::with_capacity(num_layers);
        let mut vram_bytes = pool_bytes;
        for layer in 0..num_layers {
            let row: Vec<u32> = (0..num_experts)
                .map(|e| ((layer * num_experts + e) % vram_cap) as u32)
                .collect();
            let buf = backend.alloc_device(num_experts * 4)?;
            vram_bytes += num_experts * 4;
            unsafe {
                let dst = backend.pinned_as_mut_slice(slot_update_pinned)?;
                let src = std::slice::from_raw_parts(row.as_ptr() as *const u8, num_experts * 4);
                dst[..num_experts * 4].copy_from_slice(src);
            }
            backend.memcpy_h2d_async(buf, 0, slot_update_pinned, 0, num_experts * 4, copy_stream)?;
            backend.sync_stream(copy_stream)?;
            slot_tables_gpu.push(buf);
            slot_tables_host.push(row);
        }

        let rescue_only_st_gpu = backend.alloc_device(num_experts * 4)?;
        let merged_st_gpu = backend.alloc_device(num_experts * 4)?;
        let all_present_st_gpu = backend.alloc_device(num_experts * 4)?;
        vram_bytes += 3 * num_experts * 4;
        let all_present_host: Vec<u32> = (0..num_experts as u32).collect();
        unsafe {
            let dst = backend.pinned_as_mut_slice(slot_update_pinned)?;
            let src = std::slice::from_raw_parts(all_present_host.as_ptr() as *const u8, num_experts * 4);
            dst[..num_experts * 4].copy_from_slice(src);
        }
        backend.memcpy_h2d_async(all_present_st_gpu, 0, slot_update_pinned, 0, num_experts * 4, copy_stream)?;
        backend.sync_stream(copy_stream)?;

        let route_ready_event = backend.create_event()?;
        let rescue_done_event = backend.create_event()?;
        let adapt_done_event = backend.create_event()?;
        let prefill_batch_events = [backend.create_event()?, backend.create_event()?];
        let prefill_dma_events = [backend.create_event()?, backend.create_event()?];
        let route_renorm_pinned = backend.alloc_pinned(64 * 2 * top_k * 4)?;
        let nvme_buf = AlignedBuffer::alloc(4096)?;

        let stats = TidePagerStats {
            total_experts,
            vram_resident: vram_cap,
            ram_warm: 0,
            nvme_cold: 0,
            rescue_ring_slots: 0,
            slab_bytes,
            ..Default::default()
        };
        eprintln!(
            "[{log_tag}] Synthetic VRAM-only pool ready in {:.2}s: {vram_cap} unique MXFP4 slabs ({:.0} MiB VRAM, 0 MiB RAM pool, 100% VRAM hit)",
            t0.elapsed().as_secs_f64(),
            pool_bytes as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            backend,
            db: None,
            stide_path: PathBuf::new(),
            layout,
            doorbell_geom: geom.doorbell_geom,
            log_tag,
            expert_dtype,
            cfg_rescue_ring_slots: 0,
            cfg_ram_budget_mb: 0,
            num_layers,
            num_experts,
            top_k,
            slab_bytes,
            expert_pool,
            vmm_pool: None,
            vram_cap,
            ring_cap: 0,
            slot_tables_gpu,
            slot_tables_host,
            rescue_only_st_gpu,
            merged_st_gpu,
            all_present_st_gpu,
            rescue_only_st_host: vec![MISSING_SLOT; num_experts],
            merged_st_host: vec![MISSING_SLOT; num_experts],
            cpu_moe_pool: None,
            doorbell_ring_dev: None,
            doorbell_ring_pinned: None,
            doorbell_coord: None,
            decode_rescue: None,
            direct_pcie_decode: false,
            direct_pcie_mtp_draft: false,
            direct_pcie_complete: false,
            direct_hit_counts_dev: None,
            direct_hit_counts_host: Vec::new(),
            direct_decode_tokens: 0,
            doorbell_seq: 0,
            doorbell_active_range: (0, num_layers),
            defer_doorbell_finish: false,
            pending_doorbell_step: None,
            cpu_x_pinned: None,
            cpu_out_pinned: None,
            prefill_cpu_x_pinned: None,
            prefill_cpu_out_pinned: None,
            cpu_hidden: geom.expert_in_dim,
            cpu_inter: geom.expert_inter_dim,
            prompt_hist: vec![0u32; total_experts],
            prompt_hist_tokens: 0,
            adapt_every: 0,
            adapt_swaps: 0,
            decode_windows_since_adapt: 0,
            adapt_window_hits: 0,
            adapt_window_misses: 0,
            adapt_in_flight: false,
            adapt_staging_live: false,
            adapt_dma_live: false,
            adapt_done_event,
            prefill_batch_events,
            prefill_dma_events,
            all_ram_backed: false,
            ram_backing: Vec::new(),
            lru_clock: 0,
            last_used: vec![vec![0u64; num_experts]; num_layers],
            vram_slot_owner: vec![None; vram_cap],
            ram_pinned_chunks: Vec::new(),
            ram_pinned_cap: 0,
            ram_pageable: PageableRamPool::new(slab_bytes),
            _ram_cap: 0,
            ram_slot_owner: Vec::new(),
            ram_evict_cursor: 0,
            tier_map: (0..num_layers)
                .map(|l| {
                    (0..num_experts)
                        .map(|e| ExpertTier::VramResident(((l * num_experts + e) % vram_cap) as u32))
                        .collect()
                })
                .collect(),
            heat: vec![vec![0.0f32; num_experts]; num_layers],
            priors_path: None,
            priors_update: false,
            priors_tokens: 0,
            priors_dirty_tokens: 0,
            priors_weights: vec![vec![0.0f64; num_experts]; num_layers],
            rescue_mode: TideRescueMode::Disabled,
            rescue_threshold: 0.10,
            rescue_must_threshold: 0.25,
            rescue_budget: 0,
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
            all_resident: true,
            stats,
            vram_bytes,
            watch_routes: false,
            mapped_ring: None,
            ring_current: None,
            events: EventLog::default(),
            routes: RouteLog::default(),
            pending_route: Vec::new(),
        })
    }

    // Called at initialization, after synchronized partition swaps, and after a resize.
    // A full RAM mirror keeps a stable address for every expert even across LRU swaps.
    fn refresh_rescue_table(&mut self) -> Result<()> {
        let Some(split) = &self.decode_rescue else { return Ok(()) };
        let pin = self.doorbell_ring_pinned.expect("mapped doorbell");
        let bytes = unsafe { self.backend.pinned_as_mut_slice(pin)? };
        let table = &mut bytes[split.table.offset_bytes..][..split.table.size_bytes];
        let mut all_covered = true;
        for (l, layer) in self.tier_map.iter().enumerate() {
            for (e, tier) in layer.iter().enumerate() {
                let slot = if self.all_ram_backed {
                    self.ram_backing[l][e] as usize
                } else if let ExpertTier::RamWarm(slot) = tier {
                    *slot
                } else {
                    usize::MAX
                };
                let addr = split.addresses.get(slot).copied().unwrap_or(0);
                if !matches!(tier, ExpertTier::VramResident(_)) && addr == 0 {
                    all_covered = false;
                }
                let offset = (l * self.num_experts + e) * 8;
                table[offset..offset + 8].copy_from_slice(&addr.to_ne_bytes());
            }
        }
        if self.direct_pcie_decode || self.direct_pcie_mtp_draft {
            self.direct_pcie_complete = all_covered;
        }
        Ok(())
    }

    pub fn direct_pcie_decode_enabled(&self) -> bool {
        self.direct_pcie_decode && self.direct_pcie_complete
    }

    pub fn direct_pcie_mtp_draft_enabled(&self) -> bool {
        (self.direct_pcie_decode || self.direct_pcie_mtp_draft) && self.direct_pcie_complete
    }

    pub fn direct_pcie_layer_host_slabs(&self, layer: usize) -> Option<DeviceBuf> {
        if !self.direct_pcie_mtp_draft_enabled() {
            return None;
        }
        let split = self.decode_rescue.as_ref()?;
        let row_bytes = self.num_experts * 8;
        Some(split.table.slice(layer * row_bytes, row_bytes))
    }

    pub fn direct_pcie_layer_hit_counts(&self, layer: usize) -> Option<DeviceBuf> {
        if !self.direct_pcie_mtp_draft_enabled() {
            return None;
        }
        let dev = self.direct_hit_counts_dev?;
        let row_bytes = self.num_experts * 4;
        Some(dev.slice(layer * row_bytes, row_bytes))
    }

    /// Reads accumulated per-expert hit counts once every `adapt_every` tokens (after the step's
    /// D2H sync, outside AutoGraph!) to update telemetry + `heat` and trigger hot-expert promotions.
    pub fn sync_direct_pcie_hits_and_adapt(&mut self, stream: Stream, rows_done: usize) -> Result<()> {
        if !self.direct_pcie_decode_enabled() || rows_done == 0 {
            return Ok(());
        }
        let Some(hits_dev) = self.direct_hit_counts_dev else {
            return Ok(());
        };
        self.direct_decode_tokens += rows_done;
        let interval = if self.adapt_every > 0 { self.adapt_every } else { 256 };
        if self.direct_decode_tokens < interval {
            return Ok(());
        }
        self.direct_decode_tokens = 0;

        let total_experts = self.num_layers * self.num_experts;
        if self.direct_hit_counts_host.len() != total_experts {
            self.direct_hit_counts_host.resize(total_experts, 0);
        }
        let host_bytes = unsafe {
            std::slice::from_raw_parts_mut(
                self.direct_hit_counts_host.as_mut_ptr() as *mut u8,
                total_experts * 4,
            )
        };
        self.backend.memcpy_d2h_sync(host_bytes, hits_dev, 0, stream)?;
        self.backend.zero_f32(hits_dev, total_experts, stream)?;

        for l in 0..self.num_layers {
            let base = l * self.num_experts;
            for e in 0..self.num_experts {
                let cnt = self.direct_hit_counts_host[base + e];
                if cnt == 0 {
                    continue;
                }
                self.heat[l][e] += cnt as f32;
                let c64 = cnt as u64;
                if matches!(self.tier_map[l][e], ExpertTier::VramResident(_)) {
                    self.stats.vram_hits += c64;
                } else {
                    self.stats.ram_rescues += c64;
                    self.stats.gpu_rescue_pairs += c64;
                }
            }
        }
        if self.adapt_every > 0 && self.adapt_swaps > 0 {
            let _ = self.adaptive_global_rebalance_fast(self.adapt_swaps, 0.90, stream)?;
        }
        Ok(())
    }

    /// Short prompt chunks use the same doorbell as decode. Switch only
    /// between complete forward calls, never between planning and waiting.
    pub fn set_decode_rescue_enabled(&mut self, enabled: bool) {
        if let Some(split) = &mut self.decode_rescue {
            split.enabled = enabled;
        }
    }

    fn active_decode_rescue(&self) -> Option<&DecodeRescue> {
        self.decode_rescue
            .as_ref()
            .filter(|split| split.enabled && split.percent > 0 && !self.direct_pcie_decode)
    }

    pub fn decode_rescue_active(&self) -> bool {
        self.active_decode_rescue().is_some()
    }

    /// Launch staging before the mixer. Publish and grouped execution must use
    /// the same transient table so the CPU and GPU own disjoint routed pairs.
    pub fn plan_decode_rescue(
        &self, layer: usize, route: DeviceBuf, rows: usize, stream: Stream,
    ) -> Result<DeviceBuf> {
        let resident = self.layer_slot_table(layer);
        let Some(split) = self.active_decode_rescue() else { return Ok(resident) };
        let table_bytes = self.num_experts * 8;
        let params = smalltide_core::backend::NemoChonkRescue {
            route,
            resident,
            merged: self.merged_st_gpu,
            host_slabs: split.table.slice(layer * table_bytes, table_bytes),
            plan: self.rescue_only_st_gpu,
            ring: self.expert_pool.slice(self.vram_cap * self.slab_bytes, self.ring_cap * self.slab_bytes),
            first_slot: self.vram_cap,
            slab_bytes: self.slab_bytes,
            rows,
            percent: split.percent,
        };
        self.backend.nemochonk_plan_rescue(params, stream)?;
        self.backend.record_event(self.route_ready_event, stream)?;
        self.backend.stream_wait_event(self.copy_stream, self.route_ready_event)?;
        self.backend.nemochonk_stage_rescue(params, self.copy_stream)?;
        self.backend.record_event(self.rescue_done_event, self.copy_stream)?;
        Ok(params.merged)
    }

    pub fn wait_decode_rescue(&self, layer: usize, stream: Stream) -> Result<DeviceBuf> {
        if self.active_decode_rescue().is_none() {
            return Ok(self.layer_slot_table(layer));
        }
        self.backend.stream_wait_event(stream, self.rescue_done_event)?;
        Ok(self.merged_st_gpu)
    }

    #[inline]
    pub fn route_stride_words(&self) -> usize {
        self.top_k * 2
    }

    #[inline]
    pub fn begin_watched_route(&mut self) {
        if self.watch_routes {
            self.pending_route.clear();
            self.pending_route.reserve(self.num_layers * self.top_k);
        }
    }

    #[inline]
    pub fn record_layer_route(&mut self, layer: usize, r_host: &[u32]) {
        if !self.watch_routes || r_host.len() < self.top_k * 2 {
            return;
        }
        let tk = self.top_k;
        for k in 0..tk {
            let id = r_host[k] as usize;
            let wt = f32::from_bits(r_host[tk + k]);
            if id < self.num_experts {
                self.heat[layer][id] += wt;
                self.pending_route.push((id as u16, wt, false));
            } else {
                self.pending_route.push((0, 0.0, false));
            }
        }
    }

    #[inline]
    pub fn commit_watched_route(&mut self, lane: usize, pos: usize, token: u32) {
        if self.watch_routes && !self.pending_route.is_empty() {
            let picks = std::mem::take(&mut self.pending_route);
            self.routes.push(lane, pos, token, self.top_k, picks);
        }
    }

    #[inline]
    pub fn layer_slot_table(&self, layer: usize) -> DeviceBuf {
        self.slot_tables_gpu[layer]
    }

    #[inline]
    pub fn cpu_miss_enabled(&self) -> bool {
        !self.all_resident && self.all_ram_backed && self.cpu_moe_pool.is_some()
    }

    #[inline]
    pub fn doorbell_enabled(&self) -> bool {
        !self.all_resident
            && self.doorbell_ring_dev.is_some()
            && self.doorbell_coord.is_some()
    }

    #[inline]
    pub fn doorbell_begin_step(&mut self) -> Option<(u64, DeviceBuf)> {
        self.doorbell_begin_step_range(0, self.num_layers)
    }

    #[inline]
    pub fn doorbell_begin_step_range(
        &mut self,
        layer_begin: usize,
        layer_end: usize,
    ) -> Option<(u64, DeviceBuf)> {
        if !self.doorbell_enabled() || layer_begin >= layer_end || layer_end > self.num_layers {
            return None;
        }
        self.doorbell_seq += 1;
        let seq = self.doorbell_seq;
        let dev = self.doorbell_ring_dev?;
        self.doorbell_active_range = (layer_begin, layer_end);
        if let Some(ref coord) = self.doorbell_coord {
            coord.arm_step_range(seq, layer_begin, layer_end);
        }
        Some((seq, dev))
    }

    #[inline]
    pub fn set_pending_doorbell(&mut self, seq: u64, rows: usize) {
        self.pending_doorbell_step = Some((seq, rows));
    }

    #[inline]
    pub fn flush_pending_doorbell(&mut self, compute_stream: Stream) -> Result<()> {
        if let Some((seq, rows)) = self.pending_doorbell_step.take() {
            self.doorbell_finish_step(seq, rows, compute_stream)?;
        }
        Ok(())
    }

    pub fn doorbell_finish_step(&mut self, seq: u64, rows: usize, compute_stream: Stream) -> Result<()> {
        let prof = std::env::var("SMALLTIDE_DOORBELL_PROF").is_ok_and(|v| v.trim() == "1");
        let t0 = if prof { Some(Instant::now()) } else { None };
        self.backend.record_event(self.route_ready_event, compute_stream)?;
        let t_ev = t0.map(|s| s.elapsed().as_secs_f64() * 1000.0);
        if let Some(ref coord) = self.doorbell_coord {
            coord.wait_step_done(seq);
        }
        let t_wait = t0.map(|s| s.elapsed().as_secs_f64() * 1000.0);
        let g = self.doorbell_geom;
        if let Some(pin) = self.doorbell_ring_pinned {
            let sl = unsafe { self.backend.pinned_as_mut_slice(pin)? };
            let np = (rows * self.top_k).min(g.max_pairs);
            let mut total_hits = 0u64;
            let mut total_misses = 0u64;
            let mut total_wt = 0.0f64;
            let (l_beg, l_end) = self.doorbell_active_range;
            for l in l_beg..l_end.min(self.num_layers) {
                let base = g.header_bytes + l * g.layer_stride;
                let mc = u32::from_le_bytes(
                    sl[base + g.off_miss_cnt..base + g.off_miss_cnt + 4]
                        .try_into()
                        .unwrap(),
                ) as usize;
                let split = self.active_decode_rescue().is_some();
                let mut misses = if split { 0 } else { mc };
                let ids_base = base + g.off_ids;
                let wts_base = base + g.off_wts;
                for idx in 0..np {
                    let e = u16::from_le_bytes([sl[ids_base + idx * 2], sl[ids_base + idx * 2 + 1]]) as usize;
                    let wt = f32::from_le_bytes(
                        sl[wts_base + idx * 4..wts_base + idx * 4 + 4].try_into().unwrap(),
                    )
                    .max(0.0);
                    if e < self.num_experts {
                        if split && self.slot_tables_host[l][e] == MISSING_SLOT {
                            misses += 1;
                        }
                        total_wt += wt as f64;
                        self.heat[l][e] += 1.0;
                        if self.priors_update {
                            self.priors_weights[l][e] += wt as f64;
                        }
                    }
                }
                total_misses += misses as u64;
                total_hits += np.saturating_sub(misses) as u64;
                self.stats.gpu_rescue_pairs += misses.saturating_sub(mc) as u64;
            }
            self.stats.vram_hits += total_hits;
            self.stats.ram_rescues += total_misses;
            self.stats.routed_weight_total += total_wt;
            self.adapt_window_hits += total_hits;
            self.adapt_window_misses += total_misses;
        }
        let t_pre_adapt = t0.map(|s| s.elapsed().as_secs_f64() * 1000.0);
        self.maybe_adapt_after_decode_window(rows, compute_stream)?;
        if let Some(s) = t0 {
            let tot = s.elapsed().as_secs_f64() * 1000.0;
            let adapt_ms = tot - t_pre_adapt.unwrap_or(tot);
            if seq <= 5 || seq % 16 == 0 || adapt_ms >= 1.0 {
                let ev_ms = t_ev.unwrap_or(0.0);
                let wait_ms = t_wait.unwrap_or(ev_ms) - ev_ms;
                eprintln!(
                    "[db-finish] seq={seq} flush_graph={ev_ms:.2}ms wait_coord={wait_ms:.2}ms adapt={adapt_ms:.2}ms tot={tot:.2}ms"
                );
            }
        }
        Ok(())
    }

    #[inline]
    fn ram_slab_raw_ptr(&self, rslot: usize) -> Result<*const u8> {
        if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
            let sl = unsafe { self.backend.pinned_as_mut_slice(pb)? };
            Ok(unsafe { sl.as_ptr().add(si * self.slab_bytes) })
        } else {
            let pi = rslot - self.ram_pinned_cap;
            Ok(self.ram_pageable.slot_ptr(pi))
        }
    }

    /// Admits a newly read NVMe slab (or evicted VRAM slab) into Tier-1 RAM (`RamWarm`) when
    /// `!all_ram_backed && _ram_cap > 0`, picking either a free RAM slot or the coldest unrouted
    /// `RamWarm` slot across a fast 64-way clock sample (`0` extra disk I/O!).
    fn admit_bytes_to_ram_lru(
        &mut self,
        layer: usize,
        exp: usize,
        slab_src: &[u8],
        forbid_tick: u64,
    ) -> Result<Option<usize>> {
        if self.all_ram_backed || self._ram_cap == 0 {
            return Ok(None);
        }
        if let ExpertTier::RamWarm(existing) = self.tier_map[layer][exp] {
            return Ok(Some(existing));
        }

        // Scan up to 64 slots from `ram_evict_cursor` for an empty slot or coldest unrouted victim.
        let cap = self._ram_cap;
        let window = cap.min(64);
        let mut chosen: Option<usize> = None;
        let mut best_key = (u64::MAX, f32::INFINITY);
        for step in 0..window {
            let idx = (self.ram_evict_cursor + step) % cap;
            match self.ram_slot_owner[idx] {
                None => {
                    chosen = Some(idx);
                    self.ram_evict_cursor = (idx + 1) % cap;
                    break;
                }
                Some((vl, ve)) => {
                    let ts = self.last_used[vl][ve];
                    if ts >= forbid_tick {
                        continue;
                    }
                    let h = self.heat[vl][ve];
                    let key = (ts, h);
                    if key.0 < best_key.0 || (key.0 == best_key.0 && key.1 < best_key.1) {
                        best_key = key;
                        chosen = Some(idx);
                    }
                }
            }
        }
        let Some(rslot) = chosen else {
            return Ok(None);
        };
        self.ram_evict_cursor = (rslot + 1) % cap;

        if let Some((vl, ve)) = self.ram_slot_owner[rslot] {
            if matches!(self.tier_map[vl][ve], ExpertTier::RamWarm(_)) {
                self.tier_map[vl][ve] = ExpertTier::NvmeCold;
                if let Some(ref coord) = self.doorbell_coord {
                    coord.update_slab_ptr(vl, ve, 0);
                }
            }
        } else {
            self.stats.ram_warm += 1;
            self.stats.nvme_cold = self.stats.nvme_cold.saturating_sub(1);
        }

        self.write_ram_slot(rslot, slab_src)?;
        self.ram_slot_owner[rslot] = Some((layer, exp));
        self.tier_map[layer][exp] = ExpertTier::RamWarm(rslot);
        if let Some(ref coord) = self.doorbell_coord {
            let ptr = self.ram_slab_raw_ptr(rslot)? as usize;
            coord.update_slab_ptr(layer, exp, ptr);
        }
        Ok(Some(rslot))
    }

    pub fn run_cpu_misses_layer(
        &mut self,
        layer: usize,
        route_host: &[u32],
        rows: usize,
        x_mixed_gpu: DeviceBuf,
        moe_tmp_gpu: DeviceBuf,
    ) -> Result<usize> {
        let tk = self.top_k;
        let stride = tk * 2;
        let mut hit_count = 0u64;
        let mut total_wt_layer = 0.0f64;
        let mut jobs: Vec<CpuExpertJob> = Vec::new();
        let mut job_exp_ids: Vec<usize> = Vec::new();
        let mut total_miss_pairs = 0usize;

        for r in 0..rows {
            for k in 0..tk {
                let e = route_host[r * stride + k] as usize;
                let wt = f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                if e >= self.num_experts {
                    continue;
                }
                total_wt_layer += wt as f64;
                self.heat[layer][e] += 1.0;
                if self.priors_update {
                    self.priors_weights[layer][e] += wt as f64;
                }
                if self.slot_tables_host[layer][e] != MISSING_SLOT {
                    hit_count += 1;
                } else {
                    let dst_slot = (r * tk + k) as u16;
                    let out_idx = total_miss_pairs as u16;
                    total_miss_pairs += 1;
                    if let Some(ji) = job_exp_ids.iter().position(|&id| id == e) {
                        let j = &mut jobs[ji];
                        if j.n_rows < 16 {
                            let idx = j.n_rows;
                            j.row_indices[idx] = r as u16;
                            j.dst_slots[idx] = dst_slot;
                            j.out_indices[idx] = out_idx;
                            j.n_rows += 1;
                        }
                    } else {
                        let rslot = if self.all_ram_backed {
                            self.ram_backing[layer][e] as usize
                        } else if let ExpertTier::RamWarm(rs) = self.tier_map[layer][e] {
                            rs
                        } else {
                            continue;
                        };
                        let ptr = self.ram_slab_raw_ptr(rslot)? as usize;
                        let mut j = CpuExpertJob {
                            slab_ptr: ptr,
                            slab_len: self.slab_bytes,
                            row_indices: [0; 16],
                            dst_slots: [0; 16],
                            out_indices: [0; 16],
                            n_rows: 1,
                        };
                        j.row_indices[0] = r as u16;
                        j.dst_slots[0] = dst_slot;
                        j.out_indices[0] = out_idx;
                        jobs.push(j);
                        job_exp_ids.push(e);
                        self.events.push(layer, e, EV_RESCUE, wt, None);
                    }
                }
            }
        }

        self.stats.vram_hits += hit_count;
        self.stats.routed_weight_total += total_wt_layer;
        if total_miss_pairs == 0 {
            return Ok(0);
        }
        self.stats.ram_rescues += jobs.len() as u64;

        let hidden = self.cpu_hidden;
        let inter = self.cpu_inter;
        let x_bytes = rows * hidden * 4;
        let x_pin = self.cpu_x_pinned.expect("cpu_x_pinned");
        let out_pin = self.cpu_out_pinned.expect("cpu_out_pinned");

        self.backend
            .stream_wait_event(self.copy_stream, self.route_ready_event)?;
        let x_slice_f32: &[f32] = unsafe {
            let dst = self.backend.pinned_as_mut_slice(x_pin)?;
            self.backend
                .memcpy_d2h_sync(&mut dst[..x_bytes], x_mixed_gpu, 0, self.copy_stream)?;
            std::slice::from_raw_parts(dst.as_ptr() as *const f32, rows * hidden)
        };

        let out_slice_f32: &mut [f32] = unsafe {
            let dst = self.backend.pinned_as_mut_slice(out_pin)?;
            std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f32, total_miss_pairs * hidden)
        };
        let pool = self.cpu_moe_pool.as_mut().expect("cpu_moe_pool");
        pool.execute_batch(x_slice_f32, rows, hidden, inter, &jobs, out_slice_f32);

        let row_bytes = hidden * 4;
        for j in &jobs {
            for t in 0..j.n_rows {
                let dst_off = (j.dst_slots[t] as usize) * row_bytes;
                let src_off = (j.out_indices[t] as usize) * row_bytes;
                self.backend.memcpy_h2d_async(
                    moe_tmp_gpu,
                    dst_off,
                    out_pin,
                    src_off,
                    row_bytes,
                    self.copy_stream,
                )?;
            }
        }
        self.backend.record_event(self.rescue_done_event, self.copy_stream)?;
        Ok(total_miss_pairs)
    }

    pub fn seed_usage_from_prompt(&mut self) {
        if self.prompt_hist_tokens == 0 || self.all_resident {
            self.prompt_hist.fill(0);
            self.prompt_hist_tokens = 0;
            return;
        }
        const SEED_TOKENS: f64 = 64.0;
        const SEED_KEEP: f32 = 0.3;
        let seed_top: usize = if self.all_ram_backed {
            std::env::var("SMALLTIDE_SEED_TOP")
                .ok()
                .and_then(|s| s.trim().parse().ok())
                .unwrap_or_else(|| ((self.prompt_hist_tokens as usize) / 2).clamp(64, 256))
        } else if self.stats.nvme_cold == 0 {
            ((self.prompt_hist_tokens as usize) / 2).clamp(64, 160)
        } else {
            48
        };
        let total = self.num_layers * self.num_experts;
        let mut allow = vec![true; total];
        let mut missed_rank: Vec<(u32, usize)> = Vec::new();
        for l in 0..self.num_layers {
            let off = l * self.num_experts;
            for e in 0..self.num_experts {
                let c = self.prompt_hist[off + e];
                if c > 0 && self.slot_tables_host[l][e] == MISSING_SLOT {
                    allow[off + e] = false;
                    missed_rank.push((c, off + e));
                }
            }
        }
        if missed_rank.len() > seed_top {
            missed_rank.select_nth_unstable_by(seed_top, |a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
            missed_rank.truncate(seed_top);
        }
        for &(_, idx) in &missed_rank {
            allow[idx] = true;
        }
        let scale = (SEED_TOKENS / (self.prompt_hist_tokens as f64)) as f32;
        for l in 0..self.num_layers {
            let off = l * self.num_experts;
            for e in 0..self.num_experts {
                let idx = off + e;
                let add = if allow[idx] {
                    scale * (self.prompt_hist[idx] as f32)
                } else {
                    0.0
                };
                self.heat[l][e] = self.heat[l][e] * SEED_KEEP + add;
            }
        }
        self.prompt_hist.fill(0);
        self.prompt_hist_tokens = 0;
    }

    /// Promotes hottest prompt experts across all layers right after substantive prompts (`>= 256` tokens),
    /// including 3-tier (`nvme_cold > 0`) 32 GB GPU configurations!
    pub fn on_prompt_finished(&mut self, compute_stream: Stream) -> Result<()> {
        let min_prompt_toks = if self.all_ram_backed || self.stats.nvme_cold == 0 {
            32
        } else {
            256
        };
        if self.all_resident || self.prompt_hist_tokens < min_prompt_toks {
            self.prompt_hist.fill(0);
            self.prompt_hist_tokens = 0;
            return Ok(());
        }
        self.seed_usage_from_prompt();
        let swaps = if self.all_ram_backed {
            self.adapt_swaps.max(192)
        } else if self.stats.nvme_cold == 0 {
            self.adapt_swaps.min(128)
        } else {
            self.adapt_swaps.min(32)
        };
        let _ = self.adaptive_global_rebalance_fast(swaps, 1.0, compute_stream)?;
        Ok(())
    }

    /// Cross-layer adaptive swapper supporting:
    /// 1. `all_ram_backed == true`: zero-D2H async H2D swaps.
    /// 2. Partitioned VRAM+RAM (`nvme_cold == 0`): 1-for-1 `RamWarm <-> VramResident` swaps.
    /// 3. Cascading 3-tier 32 GB + limited DRAM (`nvme_cold > 0`): fast `RamWarm <-> VramResident`
    ///    swaps PLUS bounded (`<= 4`/window) hot `NvmeCold -> VramResident` promotions cascading
    ///    evicted VRAM slabs into Tier-1 RAM!
    pub fn adaptive_global_rebalance_fast(
        &mut self,
        max_swaps: usize,
        decay: f32,
        compute_stream: Stream,
    ) -> Result<TideBulkRebalanceReport> {
        let mut rep = TideBulkRebalanceReport::default();
        if self.all_resident || max_swaps == 0 {
            return Ok(rep);
        }
        let t0 = Instant::now();
        let min_per_layer = self.top_k;

        let mut layer_res_count = vec![0usize; self.num_layers];
        for owner in &self.vram_slot_owner {
            if let Some((l, _)) = *owner {
                layer_res_count[l] += 1;
            }
        }

        const MAIN_BAR: f32 = 1.5;
        const ONCE_BAR: f32 = 1.0;
        const ONCE_CAP: usize = 16;

        let mut cand: Vec<(f32, f64, usize, usize)> = Vec::new();
        let mut once: Vec<(f32, f64, usize, usize)> = Vec::new();
        let mut vict: Vec<(f32, f64, usize, usize, usize)> = Vec::with_capacity(self.vram_cap);

        for l in 0..self.num_layers {
            for e in 0..self.num_experts {
                let u = self.heat[l][e];
                let pw = self.priors_weights[l][e];
                let sl = self.slot_tables_host[l][e];
                if sl != MISSING_SLOT {
                    vict.push((u, pw, sl as usize, l, e));
                } else if u >= MAIN_BAR {
                    cand.push((u, pw, l, e));
                } else if u >= ONCE_BAR && (self.all_ram_backed || matches!(self.tier_map[l][e], ExpertTier::RamWarm(_))) {
                    once.push((u, pw, l, e));
                }
            }
        }

        let mut swaps: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
        if !vict.is_empty() && (!cand.is_empty() || !once.is_empty()) {
            cand.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));
            vict.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)));

            let sat_thresh = max_swaps.saturating_mul(2);
            let saturated = cand.len() >= sat_thresh
                && vict.len() >= sat_thresh
                && cand[sat_thresh - 1].0 >= vict[sat_thresh - 1].0 + MAIN_BAR;
            let effective_cap = if self.all_ram_backed && saturated {
                (max_swaps.saturating_mul(3)).min(288)
            } else if self.all_ram_backed {
                max_swaps
            } else if self.stats.nvme_cold == 0 {
                if saturated && max_swaps >= 64 {
                    (max_swaps.saturating_mul(2)).min(160)
                } else {
                    max_swaps.min(96)
                }
            } else {
                max_swaps.min(32)
            };

            let nvme_swap_cap = if !self.all_ram_backed && self.stats.nvme_cold > 0 { 4usize } else { 0usize };
            let mut nvme_queued = 0usize;
            let mut vi = 0usize;
            for &(in_u, _in_pw, in_l, in_e) in &cand {
                if swaps.len() >= effective_cap {
                    break;
                }
                let is_nvme = !self.all_ram_backed && matches!(self.tier_map[in_l][in_e], ExpertTier::NvmeCold);
                if is_nvme {
                    if nvme_queued >= nvme_swap_cap || in_u < MAIN_BAR * 1.5 {
                        continue;
                    }
                }
                while vi < vict.len() && layer_res_count[vict[vi].3] <= min_per_layer {
                    vi += 1;
                }
                if vi >= vict.len() {
                    break;
                }
                let (ev_u, _ev_pw, vslot, ev_l, ev_e) = vict[vi];
                if in_u < ev_u + MAIN_BAR {
                    break;
                }
                if is_nvme {
                    nvme_queued += 1;
                }
                layer_res_count[ev_l] -= 1;
                layer_res_count[in_l] += 1;
                swaps.push((vslot, ev_l, ev_e, in_l, in_e));
                vi += 1;
            }
            if swaps.len() < effective_cap && !once.is_empty() {
                once.sort_unstable_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));
                let room = (effective_cap - swaps.len()).min(ONCE_CAP);
                for &(in_u, _in_pw, in_l, in_e) in once.iter().take(room) {
                    while vi < vict.len() && layer_res_count[vict[vi].3] <= min_per_layer {
                        vi += 1;
                    }
                    if vi >= vict.len() {
                        break;
                    }
                    let (ev_u, _ev_pw, vslot, ev_l, ev_e) = vict[vi];
                    if ev_u >= (MAIN_BAR - ONCE_BAR) || in_u < ev_u + ONCE_BAR {
                        break;
                    }
                    layer_res_count[ev_l] -= 1;
                    layer_res_count[in_l] += 1;
                    swaps.push((vslot, ev_l, ev_e, in_l, in_e));
                    vi += 1;
                }
            }
        }

        if !swaps.is_empty() {
            if self.adapt_in_flight || self.adapt_staging_live {
                self.backend.sync_stream(self.copy_stream)?;
                self.clear_adapt_flags();
            }
            self.backend.record_event(self.route_ready_event, compute_stream)?;
            self.backend.stream_wait_event(self.copy_stream, self.route_ready_event)?;
            // The stream wait orders the GPU only. Before the CPU refills `dma_pinned` with
            // pageable slabs or NVMe reads, the compute stream's own queued copies out of
            // `dma_pinned` (this step's rescues) must have run.
            let cpu_stages = if self.all_ram_backed {
                swaps.iter().any(|&(_, _, _, in_l, in_e)| {
                    self.pinned_ram_loc(self.ram_backing[in_l][in_e] as usize).is_none()
                })
            } else {
                swaps
                    .iter()
                    .take(32)
                    .any(|&(_, _, _, in_l, in_e)| matches!(self.tier_map[in_l][in_e], ExpertTier::NvmeCold))
            };
            if cpu_stages {
                self.backend.sync_event(self.route_ready_event)?;
            }

            let mut dirty_layers = vec![false; self.num_layers];
            let mut dma_used = 0usize;
            if self.all_ram_backed {
                for &(vslot, ev_l, ev_e, in_l, in_e) in &swaps {
                    let rslot = self.ram_backing[in_l][in_e] as usize;
                    self.dma_ram_slot_to_vram(rslot, vslot * self.slab_bytes, &mut dma_used, self.copy_stream)?;
                    let ev_rslot = self.ram_backing[ev_l][ev_e] as usize;
                    self.slot_tables_host[ev_l][ev_e] = MISSING_SLOT;
                    self.tier_map[ev_l][ev_e] = ExpertTier::RamWarm(ev_rslot);

                    self.slot_tables_host[in_l][in_e] = vslot as u32;
                    self.vram_slot_owner[vslot] = Some((in_l, in_e));
                    self.tier_map[in_l][in_e] = ExpertTier::VramResident(vslot as u32);
                    self.events.push(in_l, in_e, EV_ADAPT, 0.0, Some((ev_l, ev_e)));
                    dirty_layers[ev_l] = true;
                    dirty_layers[in_l] = true;
                    rep.from_ram += 1;
                    rep.promoted += 1;
                }
            } else {
                let part_limit = if self.stats.nvme_cold == 0 {
                    swaps.len().min(160)
                } else {
                    swaps.len().min(32)
                };
                let all_tier1_pinned = self.ram_pinned_cap >= self._ram_cap;
                let batch_cap = if all_tier1_pinned {
                    self.dma_pinned_slots.max(1)
                } else {
                    (self.dma_pinned_slots / 2).max(1)
                };
                let mut ram_swaps: Vec<(usize, usize, usize, usize, usize, usize)> = Vec::new();
                let mut nvme_swaps: Vec<(usize, usize, usize, usize, usize)> = Vec::new();
                for &(vslot, ev_l, ev_e, in_l, in_e) in &swaps[..part_limit] {
                    match self.tier_map[in_l][in_e] {
                        ExpertTier::RamWarm(in_rslot) => {
                            ram_swaps.push((vslot, ev_l, ev_e, in_l, in_e, in_rslot));
                        }
                        ExpertTier::NvmeCold => {
                            nvme_swaps.push((vslot, ev_l, ev_e, in_l, in_e));
                        }
                        ExpertTier::VramResident(_) => {}
                    }
                }

                // 1. Batched async 1-for-1 `RamWarm <-> VramResident` swaps (0 NVMe reads, 1 sync/batch!).
                for chunk in ram_swaps.chunks(batch_cap) {
                    for (k, &(vslot, _, _, _, _, _)) in chunk.iter().enumerate() {
                        self.backend.memcpy_d2h_async(
                            self.dma_pinned,
                            k * self.slab_bytes,
                            self.expert_pool,
                            vslot * self.slab_bytes,
                            self.slab_bytes,
                            self.copy_stream,
                        )?;
                    }
                    let mut swap_dma = batch_cap;
                    for &(vslot, _, _, _, _, in_rslot) in chunk {
                        self.dma_ram_slot_to_vram(
                            in_rslot,
                            vslot * self.slab_bytes,
                            &mut swap_dma,
                            self.copy_stream,
                        )?;
                    }
                    self.backend.sync_stream(self.copy_stream)?;
                    let dma_base = unsafe { self.backend.pinned_as_mut_slice(self.dma_pinned)?.as_ptr() };
                    let slab_bytes = self.slab_bytes;
                    if all_tier1_pinned && chunk.len() >= 4 {
                        // All Tier-1 RAM slots are pinned and every `in_rslot` in `chunk` is distinct:
                        // copy evicted slabs from `dma_pinned` into their destination RAM slots in parallel!
                        let mut copy_pairs: Vec<(usize, usize)> = Vec::with_capacity(chunk.len());
                        for (k, &(_, _, _, _, _, in_rslot)) in chunk.iter().enumerate() {
                            let (pb, si) = self.pinned_ram_loc(in_rslot).unwrap();
                            let dst_ptr = unsafe {
                                self.backend.pinned_as_mut_slice(pb)?.as_mut_ptr().add(si * slab_bytes) as usize
                            };
                            let src_ptr = unsafe { dma_base.add(k * slab_bytes) as usize };
                            copy_pairs.push((dst_ptr, src_ptr));
                        }
                        let n_t = 4usize.min(copy_pairs.len());
                        let per_t = copy_pairs.len().div_ceil(n_t);
                        std::thread::scope(|s| {
                            for slice in copy_pairs.chunks(per_t) {
                                s.spawn(move || {
                                    for &(dst_p, src_p) in slice {
                                        unsafe {
                                            std::ptr::copy_nonoverlapping(
                                                src_p as *const u8,
                                                dst_p as *mut u8,
                                                slab_bytes,
                                            );
                                        }
                                    }
                                });
                            }
                        });
                    } else {
                        for (k, &(_, _, _, _, _, in_rslot)) in chunk.iter().enumerate() {
                            let ev_src = unsafe {
                                std::slice::from_raw_parts(
                                    dma_base.add(k * slab_bytes),
                                    slab_bytes,
                                )
                            };
                            self.write_ram_slot(in_rslot, ev_src)?;
                        }
                    }
                    for &(vslot, ev_l, ev_e, in_l, in_e, in_rslot) in chunk {
                        self.slot_tables_host[ev_l][ev_e] = MISSING_SLOT;
                        self.ram_slot_owner[in_rslot] = Some((ev_l, ev_e));
                        self.tier_map[ev_l][ev_e] = ExpertTier::RamWarm(in_rslot);

                        self.slot_tables_host[in_l][in_e] = vslot as u32;
                        self.vram_slot_owner[vslot] = Some((in_l, in_e));
                        self.tier_map[in_l][in_e] = ExpertTier::VramResident(vslot as u32);

                        let ev_ram_ptr = self.ram_slab_raw_ptr(in_rslot)? as usize;
                        if let Some(ref coord) = self.doorbell_coord {
                            coord.update_slab_ptr(ev_l, ev_e, ev_ram_ptr);
                            coord.update_slab_ptr(in_l, in_e, 0);
                        }
                        self.events.push(in_l, in_e, EV_ADAPT, 0.0, Some((ev_l, ev_e)));
                        dirty_layers[ev_l] = true;
                        dirty_layers[in_l] = true;
                        rep.from_ram += 1;
                        rep.promoted += 1;
                    }
                }

                // 2. Bounded `NvmeCold -> VramResident` promotions (cascading evicted VRAM slab into Tier-1 RAM!).
                let forbid_tick = self.lru_clock;
                for (vslot, ev_l, ev_e, in_l, in_e) in nvme_swaps {
                    let Some(ref db) = self.db else {
                        break;
                    };
                    db.read_slab(in_l, in_e, &mut self.nvme_buf)?;
                    // Cascade evicted VRAM victim into Tier-1 RAM if RAM cache is configured!
                    if self._ram_cap > 0 {
                        unsafe {
                            let ev_dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                            self.backend.memcpy_d2h_sync(
                                &mut ev_dst[..self.slab_bytes],
                                self.expert_pool,
                                vslot * self.slab_bytes,
                                self.copy_stream,
                            )?;
                        }
                        let ev_copy = unsafe {
                            std::slice::from_raw_parts(
                                self.backend.pinned_as_mut_slice(self.dma_pinned)?.as_ptr(),
                                self.slab_bytes,
                            )
                        };
                        self.slot_tables_host[ev_l][ev_e] = MISSING_SLOT;
                        self.tier_map[ev_l][ev_e] = ExpertTier::NvmeCold;
                        let _ = self.admit_bytes_to_ram_lru(ev_l, ev_e, ev_copy, forbid_tick)?;
                    } else {
                        self.slot_tables_host[ev_l][ev_e] = MISSING_SLOT;
                        self.tier_map[ev_l][ev_e] = ExpertTier::NvmeCold;
                    }

                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[self.slab_bytes..2 * self.slab_bytes]
                            .copy_from_slice(&self.nvme_buf.as_slice()[..self.slab_bytes]);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        vslot * self.slab_bytes,
                        self.dma_pinned,
                        self.slab_bytes,
                        self.slab_bytes,
                        self.copy_stream,
                    )?;
                    self.backend.sync_stream(self.copy_stream)?;

                    self.slot_tables_host[in_l][in_e] = vslot as u32;
                    self.vram_slot_owner[vslot] = Some((in_l, in_e));
                    self.tier_map[in_l][in_e] = ExpertTier::VramResident(vslot as u32);
                    self.events.push(in_l, in_e, EV_ADAPT, 0.0, Some((ev_l, ev_e)));
                    dirty_layers[ev_l] = true;
                    dirty_layers[in_l] = true;
                    rep.from_nvme += 1;
                    rep.promoted += 1;
                }
            }

            if !self.all_ram_backed {
                self.refresh_rescue_table()?;
            }
            let st_bytes = self.num_experts * 4;
            for (l, &dirty) in dirty_layers.iter().enumerate() {
                if !dirty {
                    continue;
                }
                let row = (ADAPT_ST_ROW0 + l) * st_bytes;
                unsafe {
                    let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
                    let src = std::slice::from_raw_parts(
                        self.slot_tables_host[l].as_ptr() as *const u8,
                        st_bytes,
                    );
                    dst[row..row + st_bytes].copy_from_slice(src);
                }
                self.backend.memcpy_h2d_async(
                    self.slot_tables_gpu[l],
                    0,
                    self.slot_update_pinned,
                    row,
                    st_bytes,
                    self.copy_stream,
                )?;
            }
            self.backend.record_event(self.adapt_done_event, self.copy_stream)?;
            self.adapt_in_flight = true;
            self.adapt_staging_live = true;
            self.adapt_dma_live = dma_used > 0;
            self.stats.bulk_promotions += rep.promoted as u64;
        }

        if decay < 1.0 {
            for row in &mut self.heat {
                for h in row.iter_mut() {
                    *h *= decay;
                }
            }
        }
        self.maybe_save_priors(128);
        rep.elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(rep)
    }

    #[inline]
    pub fn wait_pending_adapt(&mut self, compute_stream: Stream) -> Result<()> {
        if self.adapt_dma_live {
            // The forward pass is about to refill `dma_pinned` from the CPU while the rebalance
            // may still be copying out of it: wait on the host (only in pageable-staging setups,
            // e.g. Windows HIP with 0 pinned Tier-1 slots; at most ~32 slabs are still queued).
            self.settle_adapt_staging()?;
        } else if self.adapt_in_flight {
            self.backend
                .stream_wait_event(compute_stream, self.adapt_done_event)?;
            self.adapt_in_flight = false;
        }
        Ok(())
    }

    /// Host-waits for the last async rebalance, after which the CPU may rewrite any staging buffer.
    fn settle_adapt_staging(&mut self) -> Result<()> {
        if self.adapt_in_flight || self.adapt_staging_live {
            self.backend.sync_event(self.adapt_done_event)?;
            self.clear_adapt_flags();
        }
        Ok(())
    }

    #[inline]
    fn clear_adapt_flags(&mut self) {
        self.adapt_in_flight = false;
        self.adapt_staging_live = false;
        self.adapt_dma_live = false;
    }

    /// Triggers periodic cross-layer adaptive swaps every `adapt_every` decoded tokens across ALL
    /// non-resident paging modes (Doorbell, CPU Miss, Partitioned VRAM+RAM, and 3-tier NVMe!).
    pub fn maybe_adapt_after_decode_window(&mut self, rows: usize, compute_stream: Stream) -> Result<()> {
        if self.all_resident
            || self.all_ram_backed && !(self.doorbell_enabled() || self.cpu_miss_enabled())
            || self.adapt_every == 0
            || self.adapt_swaps == 0
        {
            return Ok(());
        }
        self.decode_windows_since_adapt += rows.max(1);
        if self.decode_windows_since_adapt >= self.adapt_every {
            // Miss-rate-gated swap throttling for partitioned VRAM+RAM (`!all_ram_backed && nvme_cold == 0`):
            // burst up to `128-160` swaps during domain shifts (`miss_rate >= 12%`), moderate `32` swaps
            // while warming (`6%-12%`), and avoid synchronous swap thrashing once hot (`miss_rate < 6%`)!
            let total_w = self.adapt_window_hits + self.adapt_window_misses;
            let miss_rate = if total_w > 0 {
                self.adapt_window_misses as f64 / total_w as f64
            } else {
                1.0
            };
            let swaps = if !self.all_ram_backed && self.stats.nvme_cold == 0 && total_w > 0 {
                if miss_rate >= 0.12 {
                    self.decode_windows_since_adapt = 0;
                    self.adapt_window_hits = 0;
                    self.adapt_window_misses = 0;
                    self.adapt_swaps.max(128)
                } else if miss_rate >= 0.06 {
                    if self.decode_windows_since_adapt < self.adapt_every.saturating_mul(2) {
                        return Ok(());
                    }
                    self.decode_windows_since_adapt = 0;
                    self.adapt_window_hits = 0;
                    self.adapt_window_misses = 0;
                    self.adapt_swaps.min(32)
                } else {
                    if self.decode_windows_since_adapt < self.adapt_every.saturating_mul(4) {
                        return Ok(());
                    }
                    self.decode_windows_since_adapt = 0;
                    self.adapt_window_hits = 0;
                    self.adapt_window_misses = 0;
                    self.adapt_swaps.min(16)
                }
            } else {
                self.decode_windows_since_adapt = 0;
                self.adapt_window_hits = 0;
                self.adapt_window_misses = 0;
                self.adapt_swaps
            };

            // In Hybrid mode (Direct PCIe MTP Draft + CPU Doorbell Trunk), fold the MTP layer's
            // GPU-accumulated hit counts into `self.heat` so MTP layer 28 adapts alongside trunk!
            if !self.direct_pcie_decode && self.direct_pcie_mtp_draft_enabled() {
                if let Some(hits_dev) = self.direct_hit_counts_dev {
                    let mtp_l = self.num_layers.saturating_sub(1);
                    let row_words = self.num_experts;
                    let row_bytes = row_words * 4;
                    if self.direct_hit_counts_host.len() < row_words {
                        self.direct_hit_counts_host.resize(row_words, 0);
                    }
                    let host_bytes = unsafe {
                        std::slice::from_raw_parts_mut(
                            self.direct_hit_counts_host.as_mut_ptr() as *mut u8,
                            row_bytes,
                        )
                    };
                    let layer_dev = hits_dev.slice(mtp_l * row_bytes, row_bytes);
                    self.backend.memcpy_d2h_sync(host_bytes, layer_dev, 0, compute_stream)?;
                    self.backend.zero_f32(layer_dev, row_words, compute_stream)?;
                    for e in 0..row_words {
                        let cnt = self.direct_hit_counts_host[e];
                        if cnt > 0 {
                            self.heat[mtp_l][e] += cnt as f32;
                        }
                    }
                }
            }
            let _ = self.adaptive_global_rebalance_fast(swaps, 0.70, compute_stream)?;
        }
        Ok(())
    }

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

    fn write_ram_slot(&mut self, rslot: usize, src: &[u8]) -> Result<()> {
        if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(pb)?;
                dst[si * self.slab_bytes..(si + 1) * self.slab_bytes]
                    .copy_from_slice(&src[..self.slab_bytes]);
            }
        } else {
            let pi = rslot - self.ram_pinned_cap;
            self.ram_pageable
                .slot_slice_mut(pi)
                .copy_from_slice(&src[..self.slab_bytes]);
        }
        Ok(())
    }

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
            let src = self.ram_pageable.slot_slice(pi);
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

    #[inline]
    pub fn begin_step_rescues(&mut self, rows: usize) {
        self.step_rescues_used = 0;
        self.nvme_step_rescues_used = 0;
        if self.priors_update {
            self.priors_tokens += rows as u64;
            self.priors_dirty_tokens += rows as u64;
        }
    }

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
        let flag = unsafe { &*(sl.as_ptr().add(off) as *const std::sync::atomic::AtomicU64) };
        flag.load(Ordering::Acquire) == seq
    }

    /// Polls one layer's route slot; returns `[rows, 2 * top_k]` u32 route layout on success.
    pub fn ring_poll_route(&mut self, layer: usize, rows: usize, seq: u64) -> Option<Vec<u32>> {
        let (pinned, step_stride, layer_stride, ready_off, wts_off, num_layers) = {
            let r = self.mapped_ring.as_ref()?;
            (r.pinned, r.step_stride, r.layer_stride, r.ready_off, r.wts_off, r.num_layers)
        };
        if rows == 0 || rows > 8 || layer >= num_layers {
            return None;
        }
        let tk = self.top_k;
        let stride = tk * 2;
        let slot = (seq as usize) % MAPPED_RING_STEPS;
        let base = slot * step_stride + layer * layer_stride;
        if !self.ring_wait_event() || !self.ring_check_flag(base + ready_off, seq) {
            return None;
        }
        let sl = unsafe { self.backend.pinned_as_mut_slice(pinned).ok()? };
        let ids_src = &sl[base..base + wts_off];
        let wts_src = &sl[base + wts_off..base + wts_off + rows * tk * 4];
        let mut out = vec![0u32; rows * stride];
        for r in 0..rows {
            for k in 0..tk {
                let p = r * tk + k;
                let id = u16::from_le_bytes([ids_src[p * 2], ids_src[p * 2 + 1]]);
                out[r * stride + k] = id as u32;
                let wb = &wts_src[p * 4..p * 4 + 4];
                out[r * stride + tk + k] = u32::from_le_bytes([wb[0], wb[1], wb[2], wb[3]]);
            }
        }
        Some(out)
    }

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
        let pf = TidePriorsFile {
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

    /// Stages missed experts across `rows` rows (`route_host[r*2*top_k ..]` = `top_k` ids + `top_k` f32 weights)
    /// into In-Place LRU slots (`all_ram_backed`) or the Tier-0b Rescue Ring (`copy_stream`) without
    /// mutating `slot_tables_gpu[layer]`, and admits any `NvmeCold` rescues into Tier-1 RAM LRU!
    pub fn try_stage_rescues_split(
        &mut self,
        layer: usize,
        route_host: &[u32],
        rows: usize,
        stream: Stream,
    ) -> Result<Option<StagedRescues>> {
        let tk = self.top_k;
        let stride = tk * 2;
        if self.all_resident {
            self.stats.vram_hits += (rows * tk) as u64;
            // Nothing to stage, but a resident card is where seed priors get recorded: without this
            // `begin_step_rescues` counted the tokens while no weight was ever added (an all-zero file).
            if self.priors_update {
                for r in 0..rows {
                    for k in 0..tk {
                        let e = route_host[r * stride + k] as usize;
                        if e < self.num_experts {
                            let wt = f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                            self.priors_weights[layer][e] += wt as f64;
                        }
                    }
                }
            }
            return Ok(Some(StagedRescues::default()));
        }

        // `(expert_id, max_raw_wt, max_rel_wt)` where `rel_wt = wt / row_sum` in `[0, 1]`.
        let mut miss_max_wt: Vec<(usize, f32, f32)> = Vec::new();
        let mut hit_count = 0u64;
        let mut row_has_hit = vec![false; rows];
        let mut row_best_miss: Vec<Option<(usize, f32)>> = vec![None; rows];
        let mut total_wt_layer = 0.0f64;

        for r in 0..rows {
            let mut row_sum = 0.0f32;
            for k in 0..tk {
                let e = route_host[r * stride + k] as usize;
                if e < self.num_experts {
                    row_sum += f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                }
            }
            let inv_row_sum = if row_sum > 1e-8 { 1.0 / row_sum } else { 1.0 };

            for k in 0..tk {
                let e = route_host[r * stride + k] as usize;
                let wt = f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                let rel_wt = wt * inv_row_sum;
                if e >= self.num_experts {
                    continue;
                }
                total_wt_layer += wt as f64;
                if self.slot_tables_host[layer][e] != MISSING_SLOT {
                    hit_count += 1;
                    row_has_hit[r] = true;
                } else {
                    if let Some(entry) = miss_max_wt.iter_mut().find(|(id, _, _)| *id == e) {
                        if wt > entry.1 {
                            entry.1 = wt;
                        }
                        if rel_wt > entry.2 {
                            entry.2 = rel_wt;
                        }
                    } else {
                        miss_max_wt.push((e, wt, rel_wt));
                    }
                    if row_best_miss[r].map_or(true, |(_, bw)| wt > bw) {
                        row_best_miss[r] = Some((e, wt));
                    }
                }
            }
        }

        let mut routed_mask = [false; 1024];
        for r in 0..rows {
            for k in 0..tk {
                let e = route_host[r * stride + k] as usize;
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

        let mut selected: Vec<(usize, f32)> = Vec::new();
        match self.rescue_mode {
            TideRescueMode::Exact => {
                if miss_max_wt.len() > max_stageable {
                    return Ok(None);
                }
                selected = miss_max_wt.into_iter().map(|(e, wt, _)| (e, wt)).collect();
            }
            TideRescueMode::Threshold => {
                miss_max_wt.sort_by(|a, b| b.2.total_cmp(&a.2));
                const NVME_STEP_CAP: usize = 6;
                const NVME_MUST_CAP: usize = 10;
                let mut nvme_selected = 0usize;
                for &(e, raw_wt, rel_wt) in &miss_max_wt {
                    if selected.len() >= max_stageable {
                        break;
                    }
                    let is_must =
                        self.rescue_must_threshold > 0.0 && rel_wt >= self.rescue_must_threshold;
                    let is_nvme = matches!(self.tier_map[layer][e], ExpertTier::NvmeCold);
                    if is_nvme {
                        let used = self.nvme_step_rescues_used + nvme_selected;
                        let cap = if is_must { NVME_MUST_CAP } else { NVME_STEP_CAP };
                        if rel_wt >= self.rescue_threshold && used < cap {
                            selected.push((e, raw_wt));
                            nvme_selected += 1;
                        }
                    } else {
                        selected.push((e, raw_wt));
                    }
                }
                self.nvme_step_rescues_used += nvme_selected;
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
            TideRescueMode::Disabled => {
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

        self.lru_clock += 1;
        let now_tick = self.lru_clock;
        let mut skipped_wt_layer = 0.0f64;
        let mut skipped_slots = 0u64;
        for r in 0..rows {
            let mut row_sum = 0.0f32;
            for k in 0..tk {
                let e = route_host[r * stride + k] as usize;
                if e < self.num_experts {
                    row_sum += f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                }
            }
            let inv_row_sum = if row_sum > 1e-8 { 1.0 / row_sum } else { 1.0 };
            for k in 0..tk {
                let e = route_host[r * stride + k] as usize;
                let wt = f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                if e >= self.num_experts {
                    continue;
                }
                self.last_used[layer][e] = now_tick;
                // Normalize heat increment by `inv_row_sum` * `tk` (~1.0 avg per picked expert) so
                // cross-layer `MAIN_BAR = 1.5` / `ONCE_BAR = 1.0` work identically across models!
                self.heat[layer][e] += wt * inv_row_sum * (tk as f32 * 0.25).max(1.0);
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
                self.db
                    .as_ref()
                    .expect("nvme db")
                    .read_slab(layer, e, &mut self.nvme_buf)?;
                // Self-warming 3-tier cache: admit the slab into Tier-1 RAM first (`0` extra disk IO!)
                // and if admitted into a pinned RAM chunk, DMA straight from that pinned chunk!
                let nvme_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(self.nvme_buf.as_slice().as_ptr(), self.slab_bytes)
                };
                if let Some(admitted_rslot) =
                    self.admit_bytes_to_ram_lru(layer, e, nvme_bytes, now_tick)?
                {
                    self.dma_ram_slot_to_vram(admitted_rslot, dst_off, &mut dma_used, stream)?;
                } else {
                    let p_idx = dma_used % self.dma_pinned_slots;
                    if dma_used > 0 && p_idx == 0 {
                        self.backend.sync_stream(stream)?;
                    }
                    dma_used += 1;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                            .copy_from_slice(nvme_bytes);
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

        self.merged_st_host
            .copy_from_slice(&self.slot_tables_host[layer]);
        for &(e, ring_slot) in &ring_entries {
            self.merged_st_host[e] = ring_slot;
        }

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

    /// Collects unique missing experts for a full prefill chunk (`rows > 16`), updates heat/stats,
    /// and returns the deduplicated missing expert IDs so the caller can stream each missing expert
    /// ONCE per chunk via double-buffered `stage_nemochonk_prefill_batch`.
    pub fn collect_prefill_misses(&mut self, layer: usize, route_host: &[u32], rows: usize) -> Vec<usize> {
        let tk = self.top_k;
        let stride = tk * 2;
        if layer == 0 {
            self.prompt_hist_tokens += rows as u64;
        }
        let hist_off = layer * self.num_experts;
        let mut seen_miss = vec![false; self.num_experts];
        let mut misses = Vec::new();
        for r in 0..rows {
            let base = r * stride;
            for k in 0..tk {
                let e = route_host[base + k] as usize;
                if e >= self.num_experts {
                    continue;
                }
                self.heat[layer][e] += 1.0;
                self.prompt_hist[hist_off + e] = self.prompt_hist[hist_off + e].saturating_add(1);
                if self.slot_tables_host[layer][e] != MISSING_SLOT {
                    self.stats.vram_hits += 1;
                } else if !seen_miss[e] {
                    seen_miss[e] = true;
                    misses.push(e);
                }
            }
        }
        misses
    }

    /// Stages one double-buffered batch (`<= ring_cap / 2` unique missing experts) into ring half
    /// `buf_idx` (`0` or `1`) on `self.copy_stream`, uploads its sparse slot table into
    /// `rescue_only_st_gpu` (`buf=0`) or `merged_st_gpu` (`buf=1`), and records
    /// `self.prefill_dma_events[buf_idx]`. Returns the GPU slot table buffer for compute.
    pub fn stage_prefill_miss_batch(
        &mut self,
        layer: usize,
        batch: &[usize],
        bi: usize,
        dma_used: &mut usize,
    ) -> Result<DeviceBuf> {
        let use_double_buf = self.ring_cap >= 4;
        let half = if use_double_buf {
            self.ring_cap / 2
        } else {
            self.ring_cap.max(1)
        };
        let buf = if use_double_buf { bi & 1 } else { 0 };
        let slot_base = self.vram_cap + buf * half;
        if use_double_buf && bi >= 2 {
            self.backend
                .stream_wait_event(self.copy_stream, self.prefill_batch_events[buf])?;
        }

        self.lru_clock += 1;
        let now_tick = self.lru_clock;
        self.rescue_only_st_host.fill(MISSING_SLOT);
        for (k, &e) in batch.iter().enumerate() {
            let ring_slot = (slot_base + k) as u32;
            let dst_off = (ring_slot as usize) * self.slab_bytes;
            let rslot_opt = if self.all_ram_backed {
                Some(self.ram_backing[layer][e] as usize)
            } else if let ExpertTier::RamWarm(rslot) = self.tier_map[layer][e] {
                Some(rslot)
            } else {
                None
            };
            if let Some(rslot) = rslot_opt {
                self.stats.ram_rescues += 1;
                self.dma_ram_slot_to_vram(rslot, dst_off, dma_used, self.copy_stream)?;
            } else {
                self.stats.nvme_rescues += 1;
                self.db
                    .as_ref()
                    .expect("nvme db")
                    .read_slab(layer, e, &mut self.nvme_buf)?;
                let nvme_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(self.nvme_buf.as_slice().as_ptr(), self.slab_bytes)
                };
                if let Some(admitted_rslot) =
                    self.admit_bytes_to_ram_lru(layer, e, nvme_bytes, now_tick)?
                {
                    self.dma_ram_slot_to_vram(admitted_rslot, dst_off, dma_used, self.copy_stream)?;
                } else {
                    let p_idx = *dma_used % self.dma_pinned_slots;
                    if *dma_used > 0 && p_idx == 0 {
                        self.backend.sync_stream(self.copy_stream)?;
                    }
                    *dma_used += 1;
                    unsafe {
                        let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                            .copy_from_slice(nvme_bytes);
                    }
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        dst_off,
                        self.dma_pinned,
                        p_idx * self.slab_bytes,
                        self.slab_bytes,
                        self.copy_stream,
                    )?;
                }
            }
            self.rescue_only_st_host[e] = ring_slot;
        }

        let st_bytes = self.num_experts * 4;
        // Use per-batch pinned row in `ADAPT_ST_ROW0..ADAPT_ST_ROW0+num_layers` (up to 29 rows;
        // a layer has at most ceil(512/24)=22 batches, so no CPU-vs-DMA overwrite race!).
        let pin_row = if self.num_layers > 0 {
            ADAPT_ST_ROW0 + (bi % self.num_layers)
        } else {
            buf
        };
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
            let src = std::slice::from_raw_parts(
                self.rescue_only_st_host.as_ptr() as *const u8,
                st_bytes,
            );
            dst[pin_row * st_bytes..(pin_row + 1) * st_bytes].copy_from_slice(src);
        }
        let st_gpu = if buf == 0 {
            self.rescue_only_st_gpu
        } else {
            self.merged_st_gpu
        };
        self.backend.memcpy_h2d_async(
            st_gpu,
            0,
            self.slot_update_pinned,
            pin_row * st_bytes,
            st_bytes,
            self.copy_stream,
        )?;
        let dma_ev = if use_double_buf {
            self.prefill_dma_events[buf]
        } else {
            self.rescue_done_event
        };
        self.backend.record_event(dma_ev, self.copy_stream)?;
        Ok(st_gpu)
    }

    pub fn prefill_dma_event(&self, bi: usize) -> Event {
        if self.ring_cap >= 4 {
            self.prefill_dma_events[bi & 1]
        } else {
            self.rescue_done_event
        }
    }

    pub fn prefill_batch_event(&self, bi: usize) -> Event {
        self.prefill_batch_events[bi & 1]
    }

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
                backend: self.log_tag,
                message: format!(
                    "layer {layer} has {} unique misses > rescue_ring_slots={}",
                    misses.len(),
                    self.ring_cap
                ),
            });
        }

        self.lru_clock += 1;
        let now_tick = self.lru_clock;
        let mut temp_mapped = Vec::with_capacity(misses.len());
        let mut dma_used = 0usize;
        for (k, &e) in misses.iter().enumerate() {
            self.last_used[layer][e] = now_tick;
            let ring_slot = (self.vram_cap + k) as u32;
            let dst_off = (ring_slot as usize) * self.slab_bytes;
            match self.tier_map[layer][e] {
                ExpertTier::RamWarm(rslot) => {
                    self.stats.ram_rescues += 1;
                    self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, stream)?;
                }
                ExpertTier::NvmeCold => {
                    self.stats.nvme_rescues += 1;
                    self.db
                        .as_ref()
                        .expect("nvme db")
                        .read_slab(layer, e, &mut self.nvme_buf)?;
                    let nvme_bytes: &[u8] = unsafe {
                        std::slice::from_raw_parts(self.nvme_buf.as_slice().as_ptr(), self.slab_bytes)
                    };
                    if let Some(admitted_rslot) =
                        self.admit_bytes_to_ram_lru(layer, e, nvme_bytes, now_tick)?
                    {
                        self.dma_ram_slot_to_vram(admitted_rslot, dst_off, &mut dma_used, stream)?;
                    } else {
                        let p_idx = dma_used % self.dma_pinned_slots;
                        if dma_used > 0 && p_idx == 0 {
                            self.backend.sync_stream(stream)?;
                        }
                        dma_used += 1;
                        unsafe {
                            let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                            dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                                .copy_from_slice(nvme_bytes);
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
                }
                ExpertTier::VramResident(_) => continue,
            }
            self.slot_tables_host[layer][e] = ring_slot;
            self.events.push(layer, e, EV_RESCUE, 0.0, None);
            temp_mapped.push(e);
        }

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

    pub fn run_prefill_moe_grouped<F>(
        &mut self,
        layer: usize,
        route_host: &[u32],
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
        route_host: &[u32],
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
        self.run_prefill_moe_grouped_inner(
            layer,
            route_host,
            route_gpu,
            rows,
            desc_gpu,
            desc_pinned,
            desc_gpu.size_bytes,
            item_pairs,
            None,
            stream,
            |_, n_work, pairs_off| dispatch_fn(n_work, pairs_off),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_prefill_moe_grouped_overlapped<F>(
        &mut self,
        layer: usize,
        route_host: &[u32],
        route_gpu: DeviceBuf,
        rows: usize,
        desc_gpu: DeviceBuf,
        desc_pinned: PinnedBuf,
        desc_stride: usize,
        x_mixed_gpu: DeviceBuf,
        moe_tmp_gpu: DeviceBuf,
        stream: Stream,
        dispatch_fn: F,
    ) -> Result<()>
    where
        F: FnMut(DeviceBuf, usize, usize) -> Result<()>,
    {
        let item_pairs = self
            .backend
            .moe_grouped_item_pairs(self.expert_dtype)
            .unwrap_or(64);
        self.run_prefill_moe_grouped_inner(
            layer,
            route_host,
            route_gpu,
            rows,
            desc_gpu,
            desc_pinned,
            desc_stride,
            item_pairs,
            Some((x_mixed_gpu, moe_tmp_gpu)),
            stream,
            dispatch_fn,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn run_prefill_moe_grouped_inner<F>(
        &mut self,
        layer: usize,
        route_host: &[u32],
        route_gpu: DeviceBuf,
        rows: usize,
        desc_gpu: DeviceBuf,
        desc_pinned: PinnedBuf,
        desc_stride: usize,
        item_pairs: usize,
        cpu_overlap_bufs: Option<(DeviceBuf, DeviceBuf)>,
        stream: Stream,
        mut dispatch_fn: F,
    ) -> Result<()>
    where
        F: FnMut(DeviceBuf, usize, usize) -> Result<()>,
    {
        let tk = self.top_k;
        let stride = tk * 2;
        if layer == 0 {
            self.prompt_hist_tokens += rows as u64;
        }
        self.lru_clock += 1;
        let now_tick = self.lru_clock;
        let hist_off = layer * self.num_experts;
        // Tuple per expert: `(pairs, max_rel_wt, sum_rel_wt)`
        let mut by_exp: HashMap<usize, (Vec<u32>, f32, f32)> = HashMap::new();
        let mut row_has_hit = vec![false; rows];
        let mut row_best_miss: Vec<Option<(usize, f32)>> = vec![None; rows];
        for r in 0..rows {
            let mut row_sum = 0.0f32;
            for k in 0..tk {
                let e = route_host[r * stride + k] as usize;
                if e < self.num_experts {
                    row_sum += f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                }
            }
            let inv_row_sum = if row_sum > 1e-8 { 1.0 / row_sum } else { 1.0 };

            for k in 0..tk {
                let e = route_host[r * stride + k] as usize;
                let wt = f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                let rel_wt = wt * inv_row_sum;
                if e < self.num_experts {
                    self.last_used[layer][e] = now_tick;
                    self.prompt_hist[hist_off + e] = self.prompt_hist[hist_off + e].saturating_add(1);
                    self.heat[layer][e] += rel_wt;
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
                    entry.0.push((r * tk + k) as u32);
                    if rel_wt > entry.1 {
                        entry.1 = rel_wt;
                    }
                    entry.2 += rel_wt;
                }
            }
        }

        let mut resident: Vec<(u32, Vec<u32>)> = Vec::new();
        let mut all_missed: Vec<(usize, Vec<u32>, f32, f32)> = Vec::new();
        for (e, (pairs, max_rel, sum_rel)) in by_exp {
            let sl = self.slot_tables_host[layer][e];
            if sl != MISSING_SLOT {
                self.stats.vram_hits += pairs.len() as u64;
                resident.push((sl, pairs));
            } else {
                all_missed.push((e, pairs, max_rel, sum_rel));
            }
        }

        let route_row_bytes = stride * 4;
        let total_missed = all_missed.len();
        let can_renorm = rows * route_row_bytes <= self.route_renorm_pinned.size_bytes;
        let missed: Vec<(usize, Vec<u32>)> = if !can_renorm || self.rescue_mode == TideRescueMode::Exact {
            all_missed.into_iter().map(|(e, p, _, _)| (e, p)).collect()
        } else {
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
            for (e, pairs, max_rel, sum_rel) in all_missed {
                if floor_mask[e] {
                    kept.push((e, pairs));
                } else if self.rescue_mode == TideRescueMode::Threshold {
                    match self.tier_map[layer][e] {
                        ExpertTier::RamWarm(_) => ram_cands.push((e, pairs, max_rel, sum_rel)),
                        ExpertTier::NvmeCold => nvme_cands.push((e, pairs, max_rel, sum_rel)),
                        ExpertTier::VramResident(_) => {}
                    }
                }
            }
            if self.rescue_mode == TideRescueMode::Threshold {
                ram_cands.sort_by(|a, b| b.3.total_cmp(&a.3));
                for (e, pairs, _max_rel, _sum_rel) in ram_cands {
                    kept.push((e, pairs));
                }
                const PREFILL_NVME_PER_LAYER_CAP: usize = 8;
                nvme_cands.sort_by(|a, b| b.3.total_cmp(&a.3));
                let mut nvme_kept = 0usize;
                for (e, pairs, max_rel, sum_rel) in nvme_cands {
                    if nvme_kept >= PREFILL_NVME_PER_LAYER_CAP {
                        break;
                    }
                    if max_rel >= self.rescue_threshold || sum_rel >= 0.50 {
                        kept.push((e, pairs));
                        nvme_kept += 1;
                    }
                }
            }
            kept
        };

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
            let mut renorm = route_host[..rows * stride].to_vec();
            let mut skipped_wt_layer = 0.0f64;
            let mut skipped_slots = 0u64;
            for r in 0..rows {
                let mut tot = 0.0f32;
                let mut ex = 0.0f32;
                for k in 0..tk {
                    let e = route_host[r * stride + k] as usize;
                    let wt = f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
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
                    for k in 0..tk {
                        let e = route_host[r * stride + k] as usize;
                        if e < self.num_experts && executed[e] {
                            let wt = f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                            renorm[r * stride + tk + k] = (wt * scale).to_bits();
                        }
                    }
                }
            }
            self.stats.routed_weight_skipped += skipped_wt_layer;
            self.stats.rescues_skipped += skipped_slots;
            let r_bytes = rows * route_row_bytes;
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
        let pairs_off = 32768usize.min(desc_stride / 2).max(16384);
        let desc_slots = (desc_gpu.size_bytes / desc_stride.max(1)).max(1);
        let log_tag = self.log_tag;

        let launch_batch =
            |backend: &B, slot_idx: usize, items: &[(u32, &[u32])], dispatch: &mut F| -> Result<()> {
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
                if w_bytes > pairs_off || pairs_off + p_bytes > desc_stride {
                    return Err(SmallTideError::Backend {
                        backend: log_tag,
                        message: format!(
                            "prefill moe_desc too small: w={w_bytes} p={p_bytes} cap={desc_stride}"
                        ),
                    });
                }
                let base_off = slot_idx * desc_stride;
                let slot_dev = desc_gpu.slice(base_off, desc_stride);
                unsafe {
                    let dst = backend.pinned_as_mut_slice(desc_pinned)?;
                    dst[base_off..base_off + w_bytes].copy_from_slice(std::slice::from_raw_parts(
                        work.as_ptr() as *const u8,
                        w_bytes,
                    ));
                    dst[base_off + pairs_off..base_off + pairs_off + p_bytes].copy_from_slice(
                        std::slice::from_raw_parts(flat_pairs.as_ptr() as *const u8, p_bytes),
                    );
                }
                backend.memcpy_h2d_async(
                    slot_dev,
                    0,
                    desc_pinned,
                    base_off,
                    pairs_off + p_bytes,
                    stream,
                )?;
                dispatch(slot_dev, n_work, pairs_off)
            };

        static PREFILL_CPU_SHARE: std::sync::OnceLock<f32> = std::sync::OnceLock::new();
        let cpu_share = *PREFILL_CPU_SHARE.get_or_init(|| {
            std::env::var("SMALLTIDE_PREFILL_CPU_SHARE")
                .ok()
                .and_then(|s| s.trim().parse::<f32>().ok())
                .unwrap_or(0.0)
                .clamp(0.0, 0.70)
        });
        let can_cpu_split = cpu_overlap_bufs.is_some()
            && cpu_share > 0.0
            && rows >= 32
            && self.all_ram_backed
            && (self.doorbell_coord.is_some() || self.cpu_moe_pool.is_some())
            && !missed.is_empty();

        const MAX_CPU_PREFILL_PAIRS: usize = 512;
        let (gpu_missed, cpu_missed): (Vec<(usize, Vec<u32>)>, Vec<(usize, Vec<u32>)>) =
            if can_cpu_split {
                let mut sorted = missed;
                sorted.sort_unstable_by_key(|(_, plist)| plist.len());
                let cpu_exp_cap = ((sorted.len() as f32) * cpu_share).round() as usize;
                let mut cpu_part = Vec::with_capacity(cpu_exp_cap);
                let mut gpu_part = Vec::with_capacity(sorted.len());
                let mut cpu_pairs = 0usize;
                for (e, plist) in sorted {
                    if cpu_part.len() < cpu_exp_cap
                        && !plist.is_empty()
                        && plist.len() <= 16
                        && cpu_pairs + plist.len() <= MAX_CPU_PREFILL_PAIRS
                        && matches!(self.tier_map[layer][e], ExpertTier::RamWarm(_))
                    {
                        cpu_pairs += plist.len();
                        cpu_part.push((e, plist));
                    } else {
                        gpu_part.push((e, plist));
                    }
                }
                (gpu_part, cpu_part)
            } else {
                (missed, Vec::new())
            };

        if !cpu_missed.is_empty() {
            self.backend.record_event(self.route_ready_event, stream)?;
        }

        if !resident.is_empty() {
            let refs: Vec<(u32, &[u32])> =
                resident.iter().map(|(s, v)| (*s, v.as_slice())).collect();
            launch_batch(&self.backend, 0, &refs, &mut dispatch_fn)?;
        }

        let mut cpu_x_bytes = 0usize;
        if let (Some((x_mixed_gpu, _)), false) = (cpu_overlap_bufs, cpu_missed.is_empty()) {
            let need_x = rows * self.cpu_hidden * 4;
            if self.prefill_cpu_x_pinned.map_or(true, |p| p.size_bytes < need_x) {
                if let Some(old) = self.prefill_cpu_x_pinned.take() {
                    let _ = self.backend.free_pinned(old);
                }
                self.prefill_cpu_x_pinned =
                    Some(self.backend.alloc_pinned(need_x.max(4 * 1024 * 1024))?);
            }
            if self.prefill_cpu_out_pinned.is_none() {
                self.prefill_cpu_out_pinned = Some(
                    self.backend
                        .alloc_pinned(MAX_CPU_PREFILL_PAIRS * self.cpu_hidden * 4)?,
                );
            }
            let x_pin = self.prefill_cpu_x_pinned.unwrap();
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(x_pin)?;
                self.backend
                    .memcpy_d2h_sync(&mut dst[..need_x], x_mixed_gpu, 0, self.copy_stream)?;
            }
            cpu_x_bytes = need_x;
        }

        if !gpu_missed.is_empty() {
            let use_double_buf = self.ring_cap >= 4;
            let chunk_cap = if use_double_buf {
                self.ring_cap / 2
            } else {
                self.ring_cap.max(1)
            };
            let rescue_desc_slots = desc_slots.saturating_sub(1);
            let mut pos = 0usize;
            let mut bi = 0usize;
            let mut dma_used = 0usize;
            while pos < gpu_missed.len() {
                let buf = if use_double_buf { bi & 1 } else { 0 };
                let slot_base = self.vram_cap + buf * chunk_cap;
                if use_double_buf && bi >= 2 {
                    self.backend
                        .stream_wait_event(self.copy_stream, self.prefill_batch_events[buf])?;
                } else if !use_double_buf && bi > 0 {
                    self.backend.sync_stream(stream)?;
                }

                let end = (pos + chunk_cap).min(gpu_missed.len());
                let mut batch_refs: Vec<(u32, &[u32])> = Vec::with_capacity(end - pos);
                for (k, (e, plist)) in gpu_missed[pos..end].iter().enumerate() {
                    let ring_slot = (slot_base + k) as u32;
                    let dst_off = (ring_slot as usize) * self.slab_bytes;
                    match self.tier_map[layer][*e] {
                        ExpertTier::RamWarm(rslot) => {
                            self.stats.ram_rescues += plist.len() as u64;
                            self.dma_ram_slot_to_vram(rslot, dst_off, &mut dma_used, self.copy_stream)?;
                        }
                        ExpertTier::NvmeCold => {
                            self.stats.nvme_rescues += plist.len() as u64;
                            self.db
                                .as_ref()
                                .expect("nvme db")
                                .read_slab(layer, *e, &mut self.nvme_buf)?;
                            let nvme_bytes: &[u8] = unsafe {
                                std::slice::from_raw_parts(
                                    self.nvme_buf.as_slice().as_ptr(),
                                    self.slab_bytes,
                                )
                            };
                            if let Some(admitted_rslot) =
                                self.admit_bytes_to_ram_lru(layer, *e, nvme_bytes, now_tick)?
                            {
                                self.dma_ram_slot_to_vram(
                                    admitted_rslot,
                                    dst_off,
                                    &mut dma_used,
                                    self.copy_stream,
                                )?;
                            } else {
                                let p_idx = dma_used % self.dma_pinned_slots;
                                if dma_used > 0 && p_idx == 0 {
                                    self.backend.sync_stream(self.copy_stream)?;
                                }
                                dma_used += 1;
                                unsafe {
                                    let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                                    dst[p_idx * self.slab_bytes..(p_idx + 1) * self.slab_bytes]
                                        .copy_from_slice(nvme_bytes);
                                }
                                self.backend.memcpy_h2d_async(
                                    self.expert_pool,
                                    dst_off,
                                    self.dma_pinned,
                                    p_idx * self.slab_bytes,
                                    self.slab_bytes,
                                    self.copy_stream,
                                )?;
                            }
                        }
                        ExpertTier::VramResident(_) => {}
                    }
                    batch_refs.push((ring_slot, plist.as_slice()));
                }
                let dma_ev = if use_double_buf {
                    self.prefill_dma_events[buf]
                } else {
                    self.rescue_done_event
                };
                self.backend.record_event(dma_ev, self.copy_stream)?;
                let desc_slot = if rescue_desc_slots > 0 {
                    if bi >= rescue_desc_slots {
                        self.backend.sync_stream(stream)?;
                    }
                    1 + (bi % rescue_desc_slots)
                } else {
                    if bi > 0 || !resident.is_empty() {
                        self.backend.sync_stream(stream)?;
                    }
                    0
                };
                self.backend.stream_wait_event(stream, dma_ev)?;
                launch_batch(&self.backend, desc_slot, &batch_refs, &mut dispatch_fn)?;
                if use_double_buf {
                    self.backend
                        .record_event(self.prefill_batch_events[buf], stream)?;
                }
                pos = end;
                bi += 1;
            }
        }

        if let (Some((_, moe_tmp_gpu)), false) = (cpu_overlap_bufs, cpu_missed.is_empty()) {
            let mut jobs: Vec<CpuExpertJob> = Vec::with_capacity(cpu_missed.len());
            let mut out_weights: Vec<f32> = Vec::new();
            let mut total_cpu_pairs = 0usize;
            for (e, plist) in &cpu_missed {
                let rslot = self.ram_backing[layer][*e] as usize;
                let ptr = self.ram_slab_raw_ptr(rslot)? as usize;
                let mut j = CpuExpertJob {
                    slab_ptr: ptr,
                    slab_len: self.slab_bytes,
                    row_indices: [0; 16],
                    dst_slots: [0; 16],
                    out_indices: [0; 16],
                    n_rows: plist.len(),
                };
                for (t, &pair) in plist.iter().enumerate() {
                    let r = (pair as usize) / tk;
                    let k = (pair as usize) % tk;
                    let wt = f32::from_bits(route_host[r * stride + tk + k]).max(0.0);
                    j.row_indices[t] = r as u16;
                    j.dst_slots[t] = pair as u16;
                    j.out_indices[t] = total_cpu_pairs as u16;
                    out_weights.push(wt);
                    total_cpu_pairs += 1;
                }
                jobs.push(j);
            }
            self.stats.ram_rescues += total_cpu_pairs as u64;

            let hidden = self.cpu_hidden;
            let inter = self.cpu_inter;
            let x_pin = self.prefill_cpu_x_pinned.unwrap();
            let out_pin = self.prefill_cpu_out_pinned.unwrap();
            let x_slice_f32: &[f32] = unsafe {
                let src = self.backend.pinned_as_mut_slice(x_pin)?;
                std::slice::from_raw_parts(src.as_ptr() as *const f32, cpu_x_bytes / 4)
            };
            let out_slice_f32: &mut [f32] = unsafe {
                let dst = self.backend.pinned_as_mut_slice(out_pin)?;
                std::slice::from_raw_parts_mut(dst.as_mut_ptr() as *mut f32, total_cpu_pairs * hidden)
            };
            if let Some(ref coord) = self.doorbell_coord {
                coord.run_prefill_batch_weighted(
                    x_slice_f32,
                    rows,
                    hidden,
                    inter,
                    &jobs,
                    &out_weights,
                    out_slice_f32,
                );
            } else if let Some(ref mut pool) = self.cpu_moe_pool {
                pool.begin_active_step();
                pool.execute_batch_weighted(
                    x_slice_f32,
                    rows,
                    hidden,
                    inter,
                    &jobs,
                    &out_weights,
                    out_slice_f32,
                );
                pool.end_active_step();
            }

            self.backend
                .stream_wait_event(self.copy_stream, self.route_ready_event)?;
            let row_bytes = hidden * 4;
            for j in &jobs {
                for t in 0..j.n_rows {
                    let dst_off = (j.dst_slots[t] as usize) * row_bytes;
                    let src_off = (j.out_indices[t] as usize) * row_bytes;
                    self.backend.memcpy_h2d_async(
                        moe_tmp_gpu,
                        dst_off,
                        out_pin,
                        src_off,
                        row_bytes,
                        self.copy_stream,
                    )?;
                }
            }
            self.backend
                .record_event(self.rescue_done_event, self.copy_stream)?;
            self.backend
                .stream_wait_event(stream, self.rescue_done_event)?;
        }
        Ok(())
    }

    pub fn adaptive_bulk_rebalance(
        &mut self,
        max_swaps: usize,
        min_heat_ratio: f32,
        decay: f32,
        stream: Stream,
    ) -> Result<TideBulkRebalanceReport> {
        let mut rep = TideBulkRebalanceReport::default();
        if self.all_resident || max_swaps == 0 {
            return Ok(rep);
        }
        self.settle_adapt_staging()?;
        if self.doorbell_enabled() || self.cpu_miss_enabled() || self._ram_cap > 0 {
            return self.adaptive_global_rebalance_fast(max_swaps, decay, stream);
        }
        if self.all_ram_backed {
            for row in &mut self.heat {
                for h in row.iter_mut() {
                    *h *= decay;
                }
            }
            self.maybe_save_priors(128);
            return Ok(rep);
        }
        let t0 = Instant::now();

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

        res_list.sort_by(|a, b| a.0.total_cmp(&b.0));
        cold_list.sort_by(|a, b| b.0.total_cmp(&a.0));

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
                    unsafe {
                        let ev_dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                        self.backend.memcpy_d2h_sync(
                            &mut ev_dst[..self.slab_bytes],
                            self.expert_pool,
                            vslot * self.slab_bytes,
                            stream,
                        )?;
                    }
                    let mut dma_used = 1usize;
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
                    self.db
                        .as_ref()
                        .expect("nvme db")
                        .read_slab(in_l, in_e, &mut self.nvme_buf)?;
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

    pub fn release_pool_for_resize(&mut self, compute_stream: Stream) -> Result<Vec<(usize, usize)>> {
        self.backend.sync_stream(compute_stream)?;
        self.backend.sync_stream(self.copy_stream)?;
        self.clear_adapt_flags();

        let total_experts = self.num_layers * self.num_experts;
        let mut ranked = Vec::with_capacity(total_experts);
        let mut rest: Vec<(f32, u8, f64, usize, usize)> = Vec::with_capacity(total_experts);
        let tk = self.top_k;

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
                if rank < tk {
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
            if let Some(vmm) = self.vmm_pool.take() {
                for (idx, h) in vmm.handles.into_iter().enumerate().rev() {
                    let _ = self.backend.vmm_unmap(
                        self.expert_pool,
                        idx * vmm.chunk_bytes,
                        vmm.chunk_bytes,
                    );
                    let _ = self.backend.vmm_release(h);
                }
            }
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

    pub fn restore_pool_after_resize(
        &mut self,
        new_vram_cap: usize,
        ranked: &[(usize, usize)],
    ) -> Result<()> {
        let total_experts = self.num_layers * self.num_experts;
        let new_vram_cap = new_vram_cap.clamp(self.num_layers * self.top_k, total_experts);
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

        if !all_resident {
            if self.db.is_none() {
                self.db = Some(StideExpertDatabase::open_with_layout(
                    self.layout,
                    self.num_layers,
                    self.num_experts,
                    &self.stide_path,
                )?);
            }
            if !self.all_ram_backed {
                let overflow = total_experts.saturating_sub(new_vram_cap);
                self.ensure_ram_tier_capacity(overflow)?;
            }
        }

        let mut from_ram: Vec<(usize, usize, usize)> = Vec::new();
        let mut from_disk: Vec<(usize, usize)> = Vec::new();
        for &(l, e) in ranked.iter().take(new_vram_cap) {
            match self.tier_map[l][e] {
                ExpertTier::RamWarm(rslot) => from_ram.push((l, e, rslot)),
                _ => from_disk.push((l, e)),
            }
        }
        let mut next_vslot = 0usize;

        if !from_ram.is_empty() {
            let mut dma_used = 0usize;
            for &(l, e, rslot) in &from_ram {
                let vslot = next_vslot;
                next_vslot += 1;
                self.dma_ram_slot_to_vram(
                    rslot,
                    vslot * self.slab_bytes,
                    &mut dma_used,
                    self.copy_stream,
                )?;
                if !self.all_ram_backed {
                    self.ram_slot_owner[rslot] = None;
                }
                self.slot_tables_host[l][e] = vslot as u32;
                self.vram_slot_owner[vslot] = Some((l, e));
                self.tier_map[l][e] = ExpertTier::VramResident(vslot as u32);
            }
            self.backend.sync_stream(self.copy_stream)?;
        }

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
            let mut header_16 = [0u8; 16];
            bulk_file.read_exact(&mut header_16)?;
            let file_total_slabs = u32::from_le_bytes(header_16[8..12].try_into().unwrap()) as usize;
            let toc_entries = file_total_slabs.max(total_experts);
            let mut toc_body = vec![0u8; toc_entries * 16];
            bulk_file.read_exact(&mut toc_body)?;
            let slab_offset = |layer: usize, exp: usize| -> u64 {
                let idx = layer * self.num_experts + exp;
                let o = idx * 16;
                u64::from_le_bytes(toc_body[o..o + 8].try_into().unwrap())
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

                let per_t = batch_len.div_ceil(n_threads).max(1);
                let io_res: std::io::Result<()> = unsafe {
                    let dst_all = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                    let dst_active = &mut dst_all[..batch_len * slab_bytes];
                    std::thread::scope(|s| {
                        let mut handles = Vec::with_capacity(n_threads);
                        for (dst_part, off_part) in dst_active
                            .chunks_mut(per_t * slab_bytes)
                            .zip(offsets.chunks(per_t))
                        {
                            handles.push(s.spawn(move || -> std::io::Result<()> {
                                let mut f = std::fs::File::open(stide_path)?;
                                let mut cur = u64::MAX;
                                for (k, &off) in off_part.iter().enumerate() {
                                    if cur != off {
                                        f.seek(SeekFrom::Start(off))?;
                                        cur = off;
                                    }
                                    f.read_exact(
                                        &mut dst_part[k * slab_bytes..(k + 1) * slab_bytes],
                                    )?;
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

            if !ram_fill.is_empty() {
                let mut cur_file_pos = (16 + toc_body.len()) as u64;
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
                        bulk_file.read_exact(self.ram_pageable.slot_slice_mut(pi))?;
                    }
                    cur_file_pos += self.slab_bytes as u64;
                    self.ram_slot_owner[rslot] = Some((l, e));
                    self.tier_map[l][e] = ExpertTier::RamWarm(rslot);
                }
            }
        }

        self.upload_slot_tables_and_sync_doorbell()?;
        Ok(())
    }

    pub fn supports_fast_vmm_resize(&self) -> bool {
        self.vmm_pool.is_some()
    }

    pub fn resize_pool_fast(&mut self, compute_stream: Stream, new_vram_cap: usize) -> Result<()> {
        let total_experts = self.num_layers * self.num_experts;
        let clamped = new_vram_cap.clamp(self.num_layers * self.top_k, total_experts);
        if clamped == self.vram_cap {
            return Ok(());
        }
        if self.vmm_pool.is_none() {
            let ranked = self.release_pool_for_resize(compute_stream)?;
            return self.restore_pool_after_resize(clamped, &ranked);
        }
        if clamped < self.vram_cap {
            self.shrink_pool_in_place(compute_stream, clamped)
        } else {
            self.grow_pool_in_place(compute_stream, clamped)
        }
    }

    fn ensure_ram_tier_capacity(&mut self, overflow_experts: usize) -> Result<()> {
        if self.cfg_ram_budget_mb == 0 {
            return Ok(());
        }
        let max_by_budget = (self.cfg_ram_budget_mb * 1024 * 1024) / self.slab_bytes;
        let desired_ram_cap = max_by_budget.min(overflow_experts);
        if desired_ram_cap <= self._ram_cap {
            return Ok(());
        }
        let is_windows_hip = cfg!(windows)
            && self
                .backend
                .device_info()
                .map(|d| d.backend_name.eq_ignore_ascii_case("hip"))
                .unwrap_or(false);
        let max_pinned_slots = pinned_ram_slot_cap(is_windows_hip, self.slab_bytes, desired_ram_cap);
        let pinned_room = max_pinned_slots.saturating_sub(self.ram_pinned_cap);
        let add = desired_ram_cap - self._ram_cap;
        if self.ram_pageable.is_empty() && pinned_room > 0 {
            let mut rem_pinned = add.min(pinned_room);
            while rem_pinned > 0 {
                let take = rem_pinned.min(RAM_CHUNK_SLOTS);
                match self.backend.alloc_pinned(take * self.slab_bytes) {
                    Ok(pb) => {
                        self.ram_pinned_chunks.push((pb, take));
                        self.ram_pinned_cap += take;
                        rem_pinned -= take;
                    }
                    Err(_) => break,
                }
            }
        }
        let target_pageable_slots = desired_ram_cap.saturating_sub(self.ram_pinned_cap);
        let add_pageable = target_pageable_slots.saturating_sub(self.ram_pageable.total_slots());
        if add_pageable > 0 {
            self.ram_pageable
                .grow(add_pageable, RAM_CHUNK_SLOTS, self.log_tag);
        }
        let actual_ram_cap = self.ram_pinned_cap + self.ram_pageable.total_slots();
        self.ram_slot_owner.resize(actual_ram_cap, None);
        self._ram_cap = actual_ram_cap;
        Ok(())
    }

    fn upload_slot_tables_and_sync_doorbell(&mut self) -> Result<()> {
        self.settle_adapt_staging()?;
        let total_experts = self.num_layers * self.num_experts;
        let row_bytes = self.num_experts * 4;
        // A resize can move any layer, even when the last doorbell covered only MTP.
        let total_st_bytes = self.num_layers * row_bytes;
        if total_st_bytes <= self.dma_pinned.size_bytes {
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                for l in 0..self.num_layers {
                    let src = std::slice::from_raw_parts(
                        self.slot_tables_host[l].as_ptr() as *const u8,
                        row_bytes,
                    );
                    dst[l * row_bytes..(l + 1) * row_bytes].copy_from_slice(src);
                }
            }
            for l in 0..self.num_layers {
                self.backend.memcpy_h2d_async(
                    self.slot_tables_gpu[l],
                    0,
                    self.dma_pinned,
                    l * row_bytes,
                    row_bytes,
                    self.copy_stream,
                )?;
            }
            self.backend.sync_stream(self.copy_stream)?;
        } else {
            for l in 0..self.num_layers {
                unsafe {
                    let dst = self.backend.pinned_as_mut_slice(self.slot_update_pinned)?;
                    let src = std::slice::from_raw_parts(
                        self.slot_tables_host[l].as_ptr() as *const u8,
                        row_bytes,
                    );
                    dst[..row_bytes].copy_from_slice(src);
                }
                self.backend.memcpy_h2d_async(
                    self.slot_tables_gpu[l],
                    0,
                    self.slot_update_pinned,
                    0,
                    row_bytes,
                    self.copy_stream,
                )?;
                self.backend.sync_stream(self.copy_stream)?;
            }
        }

        let ram_warm = self.ram_slot_owner.iter().filter(|o| o.is_some()).count();
        self.stats.vram_resident = self.vram_cap;
        self.stats.ram_warm = ram_warm;
        self.stats.nvme_cold = total_experts.saturating_sub(self.vram_cap + ram_warm);
        self.stats.rescue_ring_slots = self.ring_cap;
        if let Some(ref coord) = self.doorbell_coord {
            if !self.all_ram_backed {
                for l in 0..self.num_layers {
                    for e in 0..self.num_experts {
                        let ptr = match self.tier_map[l][e] {
                            ExpertTier::RamWarm(rs) => self.ram_slab_raw_ptr(rs)? as usize,
                            _ => 0,
                        };
                        coord.update_slab_ptr(l, e, ptr);
                    }
                }
            }
        }
        if !self.all_ram_backed && self.stats.nvme_cold > 0 {
            self.doorbell_coord.take();
        }
        self.refresh_rescue_table()
    }

    fn shrink_pool_in_place(&mut self, compute_stream: Stream, new_vram_cap: usize) -> Result<()> {
        let t_total = std::time::Instant::now();
        self.backend.sync_stream(compute_stream)?;
        self.backend.sync_stream(self.copy_stream)?;
        self.clear_adapt_flags();

        let total_experts = self.num_layers * self.num_experts;
        let cur_vram_cap = self.vram_cap;
        let new_ring_cap = self.cfg_rescue_ring_slots.max(16);
        let tk = self.top_k;

        if self.db.is_none() {
            self.db = Some(StideExpertDatabase::open_with_layout(
                self.layout,
                self.num_layers,
                self.num_experts,
                &self.stide_path,
            )?);
        }

        let mut by_layer: Vec<Vec<(f32, f64, usize, usize)>> = vec![Vec::new(); self.num_layers];
        for (slot, owner) in self.vram_slot_owner.iter().take(cur_vram_cap).enumerate() {
            if let Some((l, e)) = *owner {
                by_layer[l].push((self.heat[l][e], self.priors_weights[l][e], e, slot));
            }
        }
        let mut keep_mask = vec![false; cur_vram_cap];
        let mut keep_count = 0usize;
        let mut rest: Vec<(f32, f64, usize)> = Vec::with_capacity(cur_vram_cap);
        for l in 0..self.num_layers {
            by_layer[l].sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));
            for (rank, &(h, pw, _e, slot)) in by_layer[l].iter().enumerate() {
                if rank < tk && keep_count < new_vram_cap {
                    keep_mask[slot] = true;
                    keep_count += 1;
                } else {
                    rest.push((h, pw, slot));
                }
            }
        }
        rest.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));
        for &(_, _, slot) in &rest {
            if keep_count >= new_vram_cap {
                break;
            }
            keep_mask[slot] = true;
            keep_count += 1;
        }

        let mut low_evict: Vec<(usize, usize, usize)> = Vec::new();
        let mut free_low_slots: Vec<usize> = Vec::new();
        for slot in 0..new_vram_cap {
            if !keep_mask[slot] {
                if let Some((l, e)) = self.vram_slot_owner[slot] {
                    low_evict.push((l, e, slot));
                }
                free_low_slots.push(slot);
            }
        }
        let mut tail_keep: Vec<(usize, usize, usize)> = Vec::new();
        let mut tail_evict: Vec<(usize, usize, usize)> = Vec::new();
        for slot in new_vram_cap..cur_vram_cap {
            if let Some((l, e)) = self.vram_slot_owner[slot] {
                if keep_mask[slot] {
                    tail_keep.push((l, e, slot));
                } else {
                    tail_evict.push((l, e, slot));
                }
            }
        }
        debug_assert!(free_low_slots.len() >= tail_keep.len());

        let t_ram = std::time::Instant::now();
        if !self.all_ram_backed {
            let overflow = total_experts.saturating_sub(new_vram_cap);
            self.ensure_ram_tier_capacity(overflow)?;
        }
        let ram_alloc_ms = t_ram.elapsed().as_secs_f64() * 1000.0;

        let mut free_ram_slots: Vec<usize> = if self.all_ram_backed {
            Vec::new()
        } else {
            self.ram_slot_owner
                .iter()
                .enumerate()
                .filter_map(|(i, o)| o.is_none().then_some(i))
                .collect()
        };

        let t_dma = std::time::Instant::now();
        let slab_bytes = self.slab_bytes;

        let mut pageable_batch: Vec<(usize, usize)> = Vec::new();
        let flush_pageable = |this: &mut Self, batch: &mut Vec<(usize, usize)>| -> Result<()> {
            if batch.is_empty() {
                return Ok(());
            }
            this.backend.sync_stream(this.copy_stream)?;
            unsafe {
                let src = this.backend.pinned_as_mut_slice(this.dma_pinned)?;
                for &(di, pi) in batch.iter() {
                    this.ram_pageable
                        .slot_slice_mut(pi)
                        .copy_from_slice(&src[di * slab_bytes..(di + 1) * slab_bytes]);
                }
            }
            batch.clear();
            Ok(())
        };

        let mut d2h_count = 0usize;
        for &(l, e, old_slot) in &low_evict {
            self.slot_tables_host[l][e] = MISSING_SLOT;
            self.vram_slot_owner[old_slot] = None;
            if self.all_ram_backed {
                let rb = self.ram_backing[l][e];
                self.tier_map[l][e] = if rb != MISSING_SLOT {
                    ExpertTier::RamWarm(rb as usize)
                } else {
                    ExpertTier::NvmeCold
                };
            } else if let Some(rslot) = free_ram_slots.pop() {
                if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
                    self.backend.memcpy_d2h_async(
                        pb,
                        si * slab_bytes,
                        self.expert_pool,
                        old_slot * slab_bytes,
                        slab_bytes,
                        self.copy_stream,
                    )?;
                } else {
                    if pageable_batch.len() >= self.dma_pinned_slots {
                        flush_pageable(self, &mut pageable_batch)?;
                    }
                    let di = pageable_batch.len();
                    self.backend.memcpy_d2h_async(
                        self.dma_pinned,
                        di * slab_bytes,
                        self.expert_pool,
                        old_slot * slab_bytes,
                        slab_bytes,
                        self.copy_stream,
                    )?;
                    pageable_batch.push((di, rslot - self.ram_pinned_cap));
                }
                d2h_count += 1;
                self.ram_slot_owner[rslot] = Some((l, e));
                self.tier_map[l][e] = ExpertTier::RamWarm(rslot);
            } else {
                self.tier_map[l][e] = ExpertTier::NvmeCold;
            }
        }
        flush_pageable(self, &mut pageable_batch)?;

        let d2d_count = tail_keep.len();
        for (&dst_slot, &(l, e, src_slot)) in free_low_slots.iter().zip(tail_keep.iter()) {
            self.backend.memcpy_d2d_async(
                self.expert_pool,
                dst_slot * slab_bytes,
                self.expert_pool,
                src_slot * slab_bytes,
                slab_bytes,
                self.copy_stream,
            )?;
            self.vram_slot_owner[dst_slot] = Some((l, e));
            self.slot_tables_host[l][e] = dst_slot as u32;
            self.tier_map[l][e] = ExpertTier::VramResident(dst_slot as u32);
        }

        for &(l, e, old_slot) in &tail_evict {
            self.slot_tables_host[l][e] = MISSING_SLOT;
            if self.all_ram_backed {
                let rb = self.ram_backing[l][e];
                self.tier_map[l][e] = if rb != MISSING_SLOT {
                    ExpertTier::RamWarm(rb as usize)
                } else {
                    ExpertTier::NvmeCold
                };
            } else if let Some(rslot) = free_ram_slots.pop() {
                if let Some((pb, si)) = self.pinned_ram_loc(rslot) {
                    self.backend.memcpy_d2h_async(
                        pb,
                        si * slab_bytes,
                        self.expert_pool,
                        old_slot * slab_bytes,
                        slab_bytes,
                        self.copy_stream,
                    )?;
                } else {
                    if pageable_batch.len() >= self.dma_pinned_slots {
                        flush_pageable(self, &mut pageable_batch)?;
                    }
                    let di = pageable_batch.len();
                    self.backend.memcpy_d2h_async(
                        self.dma_pinned,
                        di * slab_bytes,
                        self.expert_pool,
                        old_slot * slab_bytes,
                        slab_bytes,
                        self.copy_stream,
                    )?;
                    pageable_batch.push((di, rslot - self.ram_pinned_cap));
                }
                d2h_count += 1;
                self.ram_slot_owner[rslot] = Some((l, e));
                self.tier_map[l][e] = ExpertTier::RamWarm(rslot);
            } else {
                self.tier_map[l][e] = ExpertTier::NvmeCold;
            }
        }
        flush_pageable(self, &mut pageable_batch)?;
        self.backend.sync_stream(self.copy_stream)?;
        let dma_ms = t_dma.elapsed().as_secs_f64() * 1000.0;

        let t_unmap = std::time::Instant::now();
        let needed_bytes = (new_vram_cap + new_ring_cap) * slab_bytes;
        let mapped_bytes = if let Some(ref mut vmm) = self.vmm_pool {
            let needed_chunks = needed_bytes.div_ceil(vmm.chunk_bytes);
            while vmm.handles.len() > needed_chunks {
                if let Some(h) = vmm.handles.pop() {
                    let idx = vmm.handles.len();
                    self.backend.vmm_unmap(
                        self.expert_pool,
                        idx * vmm.chunk_bytes,
                        vmm.chunk_bytes,
                    )?;
                    self.backend.vmm_release(h)?;
                }
            }
            vmm.handles.len() * vmm.chunk_bytes
        } else {
            needed_bytes
        };
        let unmap_ms = t_unmap.elapsed().as_secs_f64() * 1000.0;

        self.vram_cap = new_vram_cap;
        self.ring_cap = new_ring_cap;
        self.all_resident = false;
        self.vram_slot_owner.truncate(new_vram_cap);
        self.vram_bytes = mapped_bytes + self.num_layers * self.num_experts * 4;
        self.upload_slot_tables_and_sync_doorbell()?;

        eprintln!(
            "[{}] Fast VMM shrink {} -> {} slots ({:.2} GiB): ram_alloc={:.0} ms, d2h={} + d2d={} ({:.0} ms), unmap={:.1} ms, total={:.0} ms",
            self.log_tag,
            cur_vram_cap,
            new_vram_cap,
            mapped_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            ram_alloc_ms,
            d2h_count,
            d2d_count,
            dma_ms,
            unmap_ms,
            t_total.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(())
    }

    fn grow_pool_in_place(&mut self, compute_stream: Stream, target_vram_cap: usize) -> Result<()> {
        let t_total = std::time::Instant::now();
        self.backend.sync_stream(compute_stream)?;
        self.backend.sync_stream(self.copy_stream)?;
        self.clear_adapt_flags();

        let total_experts = self.num_layers * self.num_experts;
        let cur_vram_cap = self.vram_cap;
        let slab_bytes = self.slab_bytes;
        let ring_default = self.cfg_rescue_ring_slots.max(16);

        let target_all_res = target_vram_cap >= total_experts;
        let target_ring = if target_all_res { 0 } else { ring_default };
        let needed_bytes = (target_vram_cap + target_ring) * slab_bytes;

        let t_map = std::time::Instant::now();
        let (mapped_bytes, actual_vram_cap, actual_ring_cap, actual_all_res) =
            if let Some(ref mut vmm) = self.vmm_pool {
                let target_chunks = needed_bytes.div_ceil(vmm.chunk_bytes);
                let mut oom = false;
                while vmm.handles.len() < target_chunks {
                    let idx = vmm.handles.len();
                    match self.backend.vmm_create(vmm.chunk_bytes) {
                        Ok(h) => {
                            if let Err(e) =
                                self.backend.vmm_map(self.expert_pool, idx * vmm.chunk_bytes, h)
                            {
                                let _ = self.backend.vmm_release(h);
                                return Err(e);
                            }
                            vmm.handles.push(h);
                        }
                        Err(_) => {
                            oom = true;
                            break;
                        }
                    }
                }
                let mb = vmm.handles.len() * vmm.chunk_bytes;
                let max_slots = mb / slab_bytes;
                if !oom && target_all_res && max_slots >= total_experts {
                    (mb, total_experts, 0usize, true)
                } else {
                    let cap = max_slots
                        .saturating_sub(ring_default)
                        .min(target_vram_cap)
                        .max(cur_vram_cap);
                    (mb, cap, ring_default, false)
                }
            } else {
                return Ok(());
            };
        let map_ms = t_map.elapsed().as_secs_f64() * 1000.0;

        if actual_vram_cap <= cur_vram_cap {
            return Ok(());
        }

        self.vram_slot_owner.resize(actual_vram_cap, None);
        let free_vslots: Vec<usize> = self
            .vram_slot_owner
            .iter()
            .enumerate()
            .filter_map(|(i, o)| o.is_none().then_some(i))
            .collect();

        let mut ram_cands: Vec<(f32, f64, usize, usize, usize)> = Vec::new();
        let mut nvme_cands: Vec<(f32, f64, usize, usize)> = Vec::new();
        for l in 0..self.num_layers {
            for e in 0..self.num_experts {
                match self.tier_map[l][e] {
                    ExpertTier::VramResident(_) => {}
                    ExpertTier::RamWarm(rslot) => {
                        ram_cands.push((self.heat[l][e], self.priors_weights[l][e], l, e, rslot));
                    }
                    ExpertTier::NvmeCold => {
                        nvme_cands.push((self.heat[l][e], self.priors_weights[l][e], l, e));
                    }
                }
            }
        }
        ram_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));

        let t_dma = std::time::Instant::now();
        let mut dma_used = 0usize;
        let mut h2d_count = 0usize;
        let mut v_idx = 0usize;
        for &(_, _, l, e, rslot) in &ram_cands {
            if v_idx >= free_vslots.len() {
                break;
            }
            let vslot = free_vslots[v_idx];
            v_idx += 1;
            self.dma_ram_slot_to_vram(
                rslot,
                vslot * slab_bytes,
                &mut dma_used,
                self.copy_stream,
            )?;
            if !self.all_ram_backed {
                self.ram_slot_owner[rslot] = None;
            }
            self.vram_slot_owner[vslot] = Some((l, e));
            self.slot_tables_host[l][e] = vslot as u32;
            self.tier_map[l][e] = ExpertTier::VramResident(vslot as u32);
            h2d_count += 1;
        }
        self.backend.sync_stream(self.copy_stream)?;

        let mut disk_count = 0usize;
        if v_idx < free_vslots.len() && !nvme_cands.is_empty() {
            nvme_cands.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));
            let need = (free_vslots.len() - v_idx).min(nvme_cands.len());
            let mut from_disk: Vec<(usize, usize)> = nvme_cands[..need]
                .iter()
                .map(|&(_, _, l, e)| (l, e))
                .collect();
            from_disk.sort_unstable();

            use std::io::{Read as _, Seek as _, SeekFrom};
            let mut bulk_file = std::fs::File::open(&self.stide_path)?;
            let mut header_16 = [0u8; 16];
            bulk_file.read_exact(&mut header_16)?;
            let file_total_slabs = u32::from_le_bytes(header_16[8..12].try_into().unwrap()) as usize;
            let toc_entries = file_total_slabs.max(total_experts);
            let mut toc_body = vec![0u8; toc_entries * 16];
            bulk_file.read_exact(&mut toc_body)?;
            let slab_offset = |layer: usize, exp: usize| -> u64 {
                let idx = layer * self.num_experts + exp;
                let o = idx * 16;
                u64::from_le_bytes(toc_body[o..o + 8].try_into().unwrap())
            };
            let mut cur_off = (16 + toc_body.len()) as u64;
            for chunk in from_disk.chunks(self.dma_pinned_slots) {
                unsafe {
                    let dst_all = self.backend.pinned_as_mut_slice(self.dma_pinned)?;
                    for (k, &(l, e)) in chunk.iter().enumerate() {
                        let off = slab_offset(l, e);
                        if cur_off != off {
                            bulk_file.seek(SeekFrom::Start(off))?;
                            cur_off = off;
                        }
                        bulk_file.read_exact(&mut dst_all[k * slab_bytes..(k + 1) * slab_bytes])?;
                        cur_off += slab_bytes as u64;
                    }
                }
                for (k, &(l, e)) in chunk.iter().enumerate() {
                    let vslot = free_vslots[v_idx];
                    v_idx += 1;
                    self.backend.memcpy_h2d_async(
                        self.expert_pool,
                        vslot * slab_bytes,
                        self.dma_pinned,
                        k * slab_bytes,
                        slab_bytes,
                        self.copy_stream,
                    )?;
                    self.vram_slot_owner[vslot] = Some((l, e));
                    self.slot_tables_host[l][e] = vslot as u32;
                    self.tier_map[l][e] = ExpertTier::VramResident(vslot as u32);
                    disk_count += 1;
                }
                self.backend.sync_stream(self.copy_stream)?;
            }
        }
        let dma_ms = t_dma.elapsed().as_secs_f64() * 1000.0;

        self.vram_cap = actual_vram_cap;
        self.ring_cap = actual_ring_cap;
        self.all_resident = actual_all_res;
        self.vram_bytes = mapped_bytes + self.num_layers * self.num_experts * 4;
        self.upload_slot_tables_and_sync_doorbell()?;

        eprintln!(
            "[{}] Fast VMM regrow {} -> {} slots ({:.2} GiB): map={:.1} ms, h2d={} + nvme={} ({:.0} ms), total={:.0} ms",
            self.log_tag,
            cur_vram_cap,
            actual_vram_cap,
            mapped_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            map_ms,
            h2d_count,
            disk_count,
            dma_ms,
            t_total.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(())
    }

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

impl<B: ComputeBackend> Drop for TideExpertPager<B> {
    fn drop(&mut self) {
        self.doorbell_coord.take();
        self.maybe_save_priors(1);
        if let Some(d) = self.direct_hit_counts_dev.take() {
            let _ = self.backend.free_device(d);
        }
        if let Some(d) = self.doorbell_ring_dev.take() {
            let _ = self.backend.free_device(d);
        }
        if let Some(p) = self.doorbell_ring_pinned.take() {
            let _ = self.backend.free_pinned(p);
        }
        let _ = self.backend.destroy_event(self.route_ready_event);
        let _ = self.backend.destroy_event(self.rescue_done_event);
        let _ = self.backend.destroy_event(self.adapt_done_event);
        let _ = self.backend.destroy_event(self.prefill_batch_events[0]);
        let _ = self.backend.destroy_event(self.prefill_batch_events[1]);
        let _ = self.backend.destroy_event(self.prefill_dma_events[0]);
        let _ = self.backend.destroy_event(self.prefill_dma_events[1]);
        if self.expert_pool.id != 0 {
            if let Some(vmm) = self.vmm_pool.take() {
                for (idx, h) in vmm.handles.into_iter().enumerate().rev() {
                    let _ = self.backend.vmm_unmap(
                        self.expert_pool,
                        idx * vmm.chunk_bytes,
                        vmm.chunk_bytes,
                    );
                    let _ = self.backend.vmm_release(h);
                }
            }
            let _ = self.backend.free_device(self.expert_pool);
        }
        for &b in &self.slot_tables_gpu {
            let _ = self.backend.free_device(b);
        }
        let _ = self.backend.free_device(self.rescue_only_st_gpu);
        let _ = self.backend.free_device(self.merged_st_gpu);
        let _ = self.backend.free_device(self.all_present_st_gpu);
        if let Some(p) = self.cpu_x_pinned {
            let _ = self.backend.free_pinned(p);
        }
        if let Some(p) = self.cpu_out_pinned {
            let _ = self.backend.free_pinned(p);
        }
        if let Some(p) = self.prefill_cpu_x_pinned {
            let _ = self.backend.free_pinned(p);
        }
        if let Some(p) = self.prefill_cpu_out_pinned {
            let _ = self.backend.free_pinned(p);
        }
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

#[cfg(test)]
mod tests {
    use super::{tier_counts, PageableRamPool, RAM_CHUNK_SLOTS};

    #[test]
    fn unseeded_placement_uses_every_available_overflow_slot() {
        for (layers, experts) in [(4, 512), (29, 512), (40, 256)] {
            for vram in 0..=layers * experts {
                let overflow = layers * experts - vram;
                for ram in [overflow, overflow / 2, layers * experts] {
                    let mut used = (0, 0);
                    for l in 0..layers {
                        let (hot, warm) = tier_counts(l, layers, vram, ram, experts);
                        assert!(hot + warm <= experts);
                        used.0 += hot;
                        used.1 += warm;
                    }
                    assert_eq!(used, (vram, ram.min(overflow)));
                }
            }
        }
    }

    #[test]
    fn pageable_ram_pool_grows_without_doubling_or_moving_existing_slabs() {
        // Mirror the exact Issue #21 geometry ratio (12,490 initial slots + 62 delta slots on
        // Elastic KV growth) with a tiny slab size so the test runs in <1 ms.
        let slab_bytes = 64usize;
        let initial_slots = 12_490usize;
        let delta_slots = 62usize;
        let mut pool = PageableRamPool::new(slab_bytes);

        assert!(pool.is_empty());
        assert_eq!(pool.grow(initial_slots, RAM_CHUNK_SLOTS, "test"), initial_slots);
        assert_eq!(pool.total_slots(), initial_slots);
        assert_eq!(pool.chunks.len(), initial_slots.div_ceil(RAM_CHUNK_SLOTS));

        // Stamp every initial slot and record raw pointers to verify zero relocation on growth.
        let mut ptrs = Vec::with_capacity(initial_slots);
        for i in 0..initial_slots {
            pool.slot_slice_mut(i)[..8].copy_from_slice(&(i as u64).to_le_bytes());
            ptrs.push(pool.slot_ptr(i));
        }

        assert_eq!(pool.grow(delta_slots, RAM_CHUNK_SLOTS, "test"), delta_slots);
        assert_eq!(pool.total_slots(), initial_slots + delta_slots);
        // Only a single exact-sized delta chunk is appended (no 2x capacity doubling!).
        assert_eq!(pool.chunks.len(), initial_slots.div_ceil(RAM_CHUNK_SLOTS) + 1);
        let (last_buf, last_slots) = pool.chunks.last().unwrap();
        assert_eq!(*last_slots, delta_slots);
        assert_eq!(last_buf.len(), delta_slots * slab_bytes);
        assert_eq!(last_buf.capacity(), delta_slots * slab_bytes);

        // Every existing slot's address and payload remain untouched (doorbell slab_ptrs stay valid).
        for (i, &orig_ptr) in ptrs.iter().enumerate() {
            assert_eq!(pool.slot_ptr(i), orig_ptr);
            assert_eq!(&pool.slot_slice(i)[..8], &(i as u64).to_le_bytes());
        }
        // New delta slots are zero-initialized and writable.
        for i in initial_slots..initial_slots + delta_slots {
            assert!(pool.slot_slice(i).iter().all(|&b| b == 0));
            pool.slot_slice_mut(i)[0] = 0xAB;
            assert_eq!(pool.slot_slice(i)[0], 0xAB);
        }
    }

    #[test]
    fn pageable_ram_pool_handles_oom_without_aborting() {
        let mut pool = PageableRamPool::new(1024);
        assert_eq!(pool.grow(4, 2, "test"), 4);
        let p0 = pool.slot_ptr(0);
        pool.slot_slice_mut(0)[0] = 42;

        // Requesting an impossible single chunk fails cleanly via `try_reserve_exact` instead of aborting.
        let mut huge = PageableRamPool::new(usize::MAX / 4);
        assert_eq!(huge.grow(1, 1, "test"), 0);
        assert!(huge.is_empty());

        // Existing pool remains completely intact.
        assert_eq!(pool.slot_ptr(0), p0);
        assert_eq!(pool.slot_slice(0)[0], 42);
    }
}
