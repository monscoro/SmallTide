//! Backend-agnostic 2-stage runtime executor (`TideExecutor<B: ComputeBackend>`).
//!
//! Executes `TransferOp` plans emitted by `TideScheduler`:
//! - Stage 2 Async (`DiskToRam`): offloaded to dedicated `Stage2IoWorker` OS thread (`NO_BUFFERING`)
//!   so NVMe reads overlap with GPU decode compute without blocking the token loop.
//! - Stage 1 (`RamToVram`): copies RAM slab -> bounded pinned staging ring -> async H2D DMA -> VRAM
//! - Direct (`DiskToVramDirect`): blocking read via `Stage2IoWorker::read_sync` -> staging -> VRAM
//! - Transient (`ScratchRescue`): copies a cold 1-off sync miss into a tail Scratch Rescue Ring slot.
//!
//! ## Ordering invariants (the "async promotion race" fix)
//! 1. The GPU slot table is only ever written on the **compute stream** (stream-ordered with the
//!    MoE kernels that read it), from a small ring of dedicated pinned buffers.
//! 2. Before the copy stream overwrites any VRAM slot it waits on a compute-stream event recorded
//!    *after* the table upload that unmapped the slot's previous occupant, so no in-flight or
//!    later kernel can read a slot while it is being rewritten.
//! 3. A newly copied expert is published in the table only once its DMA is known complete:
//!    - sync path: the compute stream waits on the copy stream's event (GPU-side), then publishes;
//!    - async path: the CPU polls the batch's event (`poll_pending`) at the next token boundary.
//!    Until then the cache keeps it `vram_pending` and the scheduler never counts it as a hit.

use crate::cache::{ExpertClass, TransferOp};
use crate::io_worker::Stage2IoWorker;
use crate::scheduler::TideScheduler;
use smalltide_core::{
    ComputeBackend, DType, DeviceBuf, Event, ExpertId, Inkling2Config, PhysicalLayerId, PinnedBuf,
    QueueKind, RescuePolicy, Result, SlotIndex, SmallTideError, Stream, TideConfig,
};
use smalltide_io::stide_pack::{ExpertSlabLayout, StidePackReader};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::JoinHandle;

pub const DEFAULT_SCRATCH_RING_SLOTS: usize = 8;

/// Slots of the rescue ring of each pool, `(nvfp4, mxfp8)`: `SMALLTIDE_RESCUE_RING_NVFP4` and
/// `SMALLTIDE_RESCUE_RING_MXFP8`, 8 to 1024, default 8. An inline rescue copies its expert into
/// the next ring slot; the expert then counts as on the card until the ring has gone round, so a
/// larger ring saves the repeated rescues of the same experts at the cost of resident slots (a
/// ring slot is as large as a pool slot). Never below 8: a layer rescues up to 8 experts in a step.
pub fn rescue_ring_slots() -> (usize, usize) {
    static RING: std::sync::OnceLock<(usize, usize)> = std::sync::OnceLock::new();
    *RING.get_or_init(|| {
        let get = |k: &str| {
            std::env::var(k).ok().and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(DEFAULT_SCRATCH_RING_SLOTS).clamp(DEFAULT_SCRATCH_RING_SLOTS, 1024)
        };
        (get("SMALLTIDE_RESCUE_RING_NVFP4"), get("SMALLTIDE_RESCUE_RING_MXFP8"))
    })
}
const TABLE_UPLOAD_RING: usize = 16;

struct TableUploadBuf {
    pinned: PinnedBuf,
    done: Event,
    used: bool,
}

const STAGE_KICK_DEFAULT: bool = true;

/// Chunked page-locked RAM pool for one expert class (`NVFP4` or `MXFP8`).
/// Allocates multi-slab pinned chunks (~250-275 MiB each) instead of one `alloc_pinned` call per
/// expert, enabling zero-copy direct PCIe DMA across the entire Tier-1 RAM shadow (`all_ram_backed`)
/// with clean fallback to pageable `ram_slabs` if the OS pinned-memory cap is reached.
struct PinnedChunkPool {
    slab_bytes: usize,
    chunk_slots: usize,
    chunks: Vec<(PinnedBuf, usize)>,
    total_slots: usize,
    owners: Vec<Option<ExpertId>>,
    lens: Vec<usize>,
    upload_seq: Vec<u64>,
    alloc_failed: bool,
}

impl PinnedChunkPool {
    fn new(slab_bytes: usize, chunk_slots: usize) -> Self {
        Self {
            slab_bytes,
            chunk_slots: chunk_slots.max(1),
            chunks: Vec::new(),
            total_slots: 0,
            owners: Vec::new(),
            lens: Vec::new(),
            upload_seq: Vec::new(),
            alloc_failed: false,
        }
    }

    #[inline]
    fn locate(&self, slot: usize) -> Option<(PinnedBuf, usize)> {
        let mut off = slot;
        for &(buf, cap) in &self.chunks {
            if off < cap {
                return Some((buf, off * self.slab_bytes));
            }
            off -= cap;
        }
        None
    }

    fn ensure_slot<B: ComputeBackend>(
        &mut self,
        backend: &B,
        slot: usize,
        pinned_bytes: &mut usize,
        pinned_budget: usize,
    ) -> Option<(PinnedBuf, usize)> {
        if slot < self.total_slots {
            return self.locate(slot);
        }
        if self.alloc_failed || *pinned_bytes + self.slab_bytes > pinned_budget {
            return None;
        }
        while slot >= self.total_slots {
            let rem_bytes = pinned_budget.saturating_sub(*pinned_bytes);
            let max_slots = rem_bytes / self.slab_bytes;
            if max_slots == 0 {
                return None;
            }
            let take = self.chunk_slots.min(max_slots);
            match backend.alloc_pinned(take * self.slab_bytes) {
                Ok(buf) => {
                    self.chunks.push((buf, take));
                    self.total_slots += take;
                    self.owners.resize(self.total_slots, None);
                    self.lens.resize(self.total_slots, 0);
                    self.upload_seq.resize(self.total_slots, 0);
                    *pinned_bytes += take * self.slab_bytes;
                }
                Err(_) => {
                    self.alloc_failed = true;
                    return None;
                }
            }
        }
        self.locate(slot)
    }

    fn occupied_count(&self) -> usize {
        self.owners.iter().filter(|o| o.is_some()).count()
    }

    fn free_all<B: ComputeBackend>(&mut self, backend: &B) {
        for (buf, _) in self.chunks.drain(..) {
            let _ = backend.free_pinned(buf);
        }
        self.total_slots = 0;
        self.owners.clear();
        self.lens.clear();
        self.upload_seq.clear();
    }
}

/// Result of `stage_rescues_split_layer` for one MoE layer under 2-Pass Hit/Rescue overlap.
#[derive(Debug, Clone, Default)]
pub struct StagedSplitRescues {
    /// Total missed experts staged (in-place LRU admissions + temporary ring spills).
    pub n_mapped: usize,
    /// Missed experts admitted permanently in-place into unused LRU VRAM slots (0 D2H eviction).
    pub n_in_place: usize,
    /// Missed experts staged into transient scratch ring slots (when misses exceed layer victims).
    pub n_ring_spill: usize,
    /// True if any in-place victim came from another physical layer (requires immediate GPU table sync).
    pub cross_layer_evicted: bool,
    /// Expert IDs rescued in this layer (for committed-row telemetry / expert map).
    pub rescued_ids: Vec<ExpertId>,
}

/// Segmented VMM backing for `TideExecutor::vram_pool_nvfp4` (`64 MiB` physical chunks under
/// one contiguous VA so OS VRAM-pressure shrink / regrow and Elastic KV only unmap/map tail chunks).
struct VmmNvfp4Pool {
    chunk_bytes: usize,
    handles: Vec<u64>,
}

pub struct TideExecutor<B: ComputeBackend> {
    pub backend: Arc<B>,
    pub scheduler: TideScheduler,
    pub nvfp4_layout: ExpertSlabLayout,
    pub mxfp8_layout: ExpertSlabLayout,

    /// Tier 0 VRAM pools: `[0..resident_slots]` resident + `[resident_slots..+scratch]` transient scratch ring.
    pub vram_pool_nvfp4: DeviceBuf,
    vmm_nvfp4: Option<VmmNvfp4Pool>,
    pub vram_pool_mxfp8: DeviceBuf,
    /// GPU-side indirection table (`[num_physical_layers * n_routed_experts]` u32).
    pub gpu_slot_table: DeviceBuf,

    /// Dedicated per-layer (`n_routed_experts * 4` = 512 B) GPU slot tables for 2-Pass Hit/Rescue
    /// compute–DMA overlap (zero race with Pass-1 VRAM-Hit MoE reading `gpu_slot_table[layer]`!):
    /// - `rescue_only_st_gpu`: maps ONLY rescued misses -> target VRAM/ring slots (`u32::MAX` elsewhere)
    /// - `merged_st_gpu`: union of resident hits + rescued misses for `moe_post_*`
    pub rescue_only_st_gpu: DeviceBuf,
    pub merged_st_gpu: DeviceBuf,
    rescue_only_st_host: Vec<u32>,
    merged_st_host: Vec<u32>,
    split_st_pinned: PinnedBuf,
    pub route_ready_event: Event,
    pub rescue_done_event: Event,
    pub compute_kick_event: Event,
    split_nvme_step_rescues: usize,
    split_step_start_tick: u64,
    pub split_in_place_count: u64,
    pub split_ring_spill_count: u64,

    /// Bounded page-locked DMA staging ring (read only by the copy stream).
    pinned_staging: PinnedBuf,
    staging_cursor: usize,
    /// True when at least one DMA from `pinned_staging` on `copy_stream` has not yet been
    /// observed complete; false means `staging_cursor` can wrap to 0 without syncing `copy_stream`.
    staging_sync_needed: bool,

    /// Ring of dedicated pinned buffers for compute-stream slot-table uploads.
    table_ring: Vec<TableUploadBuf>,
    table_ring_cursor: usize,

    /// Tier 1 Host RAM warm expert slabs (pageable overflow when pinned budget is exceeded).
    ram_slabs: HashMap<(ExpertClass, SlotIndex), (ExpertId, Vec<u8>)>,
    /// Page-locked chunked RAM tier: byte budget, bytes allocated, per-class chunk pools.
    /// A RAM copy lives in its chunk pool or in `ram_slabs`, never both.
    ram_pinned_budget: usize,
    ram_pinned_bytes: usize,
    pinned_nvfp4: PinnedChunkPool,
    pinned_mxfp8: PinnedChunkPool,
    /// Uploads queued straight from page-locked RAM copies, and how many of them the host has
    /// since seen land (a copy-stream sync): a buffer with a later upload is not overwritten.
    uploads_issued: u64,
    uploads_synced: u64,
    /// Experts uploaded straight from a page-locked RAM copy.
    pub pinned_uploads: u64,
    /// Dev: (rescues, host ms issuing (RAM -> staging copies), ms waiting for the copy stream).
    pub rescue_stats: (u64, f64, f64),
    /// The last `execute_rescue_now`: ms filling the staging buffer (RAM / disk reads), ms waiting for the copies to land.
    pub last_rescue_ms: (f64, f64),
    /// Seconds spent copying experts from the RAM tier into the staging buffer, and how many
    /// (rescues, promotions and prefill staging alike): the largest host-side cost of a rescue.
    pub stage_copy: (f64, u64),
    /// Rescue batches by size (1, 2, 3, 4 or more experts): (batches, staging ms, wait ms).
    pub rescue_hist: [(u64, f64, f64); 4],
    /// Dev: (seconds, experts, of which had no RAM slot at all) read from disk while staging.
    pub stage_disk: (f64, u64, u64),
    /// Start a staged expert's transfer while the next one is staged (`SMALLTIDE_STAGE_KICK=0`
    /// turns it off), see `kick_copy_stream`.
    stage_kick: bool,
    kick_event: Event,
    /// Dedicated background Stage 2 NVMe I/O worker thread.
    stage2_worker: Option<Stage2IoWorker>,

    /// Async promotion batches whose DMA may still be in flight (copy-stream order).
    pending_batches: VecDeque<(Event, Vec<(ExpertId, SlotIndex)>)>,
    free_events: Vec<Event>,
    /// Longest an inline rescue keeps the GPU inside its wait kernel for the copy to land
    /// (`SMALLTIDE_RESCUE_HOLD_MS`, default 250). Windows resets a GPU whose engine does not
    /// answer for about 2 s (hipError_t=719), and a copy to VRAM has been seen to take 2.6 s.
    rescue_hold_limit: std::time::Duration,
    /// A copy on `copy_stream` did not finish within its wait limit (since when, event recorded
    /// behind it, whether to log recovery). Inline rescues pause until it lands.
    copy_stall: Option<(std::time::Instant, Event, bool)>,
    /// Rescues whose copy outlived the hold limit, since start.
    pub rescue_hold_timeouts: u64,

    pub compute_stream: Stream,
    pub copy_stream: Stream,
    pub dma_event: Event,
    /// Resident slots (excluding the scratch ring) the full pools are allocated with.
    doorbell: Option<Ink2Doorbell>,
    doorbell_init_tried: bool,
    pool_slots: (usize, usize),
    pools_allocated: bool,
    /// Measured copy bandwidth (GB/s) of the fast resident NVFP4 pool from the last residency check.
    pub last_pool_bw_gbs: f64,
    /// When set, the MXFP8 pool lives in pinned, device-mapped host memory (zero-copy over
    /// PCIe) and slabs are written by CPU copies instead of DMA.
    mxfp8_host_mapped: bool,
    mxfp8_host: Option<PinnedBuf>,
    /// Recorded on the compute stream after a table upload that unmaps slots about to be reused.
    compute_fence: Event,
}

impl<B: ComputeBackend> TideExecutor<B> {
    pub fn new(
        backend: Arc<B>,
        model_cfg: Inkling2Config,
        tide_cfg: TideConfig,
        nvfp4_vram_slots: usize,
        mxfp8_vram_slots: usize,
        ram_budget_bytes: usize,
        disk_pack: Option<StidePackReader>,
    ) -> Result<Self> {
        let nvfp4_layout = ExpertSlabLayout::for_inkling2(&model_cfg, DType::NVFP4);
        let mxfp8_layout = ExpertSlabLayout::for_inkling2(&model_cfg, DType::MXFP8);

        let resident_nvfp4 = nvfp4_vram_slots.max(1);
        let resident_mxfp8 = mxfp8_vram_slots.max(1);
        let (ring4, ring8) = rescue_ring_slots();

        // Resident budget excludes the tail Scratch Rescue Ring slots
        let unified_resident_vram_bytes = resident_nvfp4 * nvfp4_layout.aligned_slab_bytes
            + resident_mxfp8 * mxfp8_layout.aligned_slab_bytes;

        // Placeholder pools: the real ones are allocated by `allocate_pools` once the engine's
        // hot buffers (activations, KV, scratch) exist. On Windows the driver backs whatever does
        // not fit the resident local budget with system memory, in allocation order, so the
        // large expert pools must come last (and fill hottest experts first).
        let vram_pool_nvfp4 = backend.alloc_device((1 + ring4) * nvfp4_layout.aligned_slab_bytes)?;
        let vram_pool_mxfp8 = backend.alloc_device((1 + ring8) * mxfp8_layout.aligned_slab_bytes)?;

        let n_exp = model_cfg.n_routed_experts;
        let total_experts = model_cfg.num_physical_layers * n_exp;
        let gpu_slot_table = backend.alloc_device(total_experts * 4)?;
        let rescue_only_st_gpu = backend.alloc_device(n_exp * 4)?;
        let merged_st_gpu = backend.alloc_device(n_exp * 4)?;
        let split_st_pinned = backend.alloc_pinned(2 * n_exp * 4)?;

        let staging_bytes = tide_cfg.pinned_staging_mib * 1024 * 1024;
        let pinned_staging = backend.alloc_pinned(staging_bytes.max(16 * 1024 * 1024))?;

        let mut table_ring = Vec::with_capacity(TABLE_UPLOAD_RING);
        for _ in 0..TABLE_UPLOAD_RING {
            table_ring.push(TableUploadBuf {
                pinned: backend.alloc_pinned(total_experts * 4)?,
                done: backend.create_event()?,
                used: false,
            });
        }

        let compute_stream = backend.create_stream(QueueKind::Compute)?;
        let copy_stream = backend.create_stream(QueueKind::AsyncCopyH2D)?;
        let dma_event = backend.create_event()?;
        let kick_event = backend.create_event()?;
        let compute_fence = backend.create_event()?;
        let route_ready_event = backend.create_event()?;
        let rescue_done_event = backend.create_event()?;
        let compute_kick_event = backend.create_event()?;

        let max_slab = nvfp4_layout
            .aligned_slab_bytes
            .max(mxfp8_layout.aligned_slab_bytes);
        let stage2_worker = match disk_pack {
            Some(pack) => Some(Stage2IoWorker::spawn(pack, max_slab)?),
            None => None,
        };

        let mut scheduler =
            TideScheduler::new(model_cfg, tide_cfg, unified_resident_vram_bytes, ram_budget_bytes);
        scheduler.cache.configure_scratch_rings(resident_nvfp4 as u32, resident_mxfp8 as u32, ring4 as u32, ring8 as u32);

        let pinned_nvfp4 = PinnedChunkPool::new(nvfp4_layout.aligned_slab_bytes, 64);
        let pinned_mxfp8 = PinnedChunkPool::new(mxfp8_layout.aligned_slab_bytes, 32);

        let mut exec = Self {
            backend,
            scheduler,
            nvfp4_layout,
            mxfp8_layout,
            vram_pool_nvfp4,
            vmm_nvfp4: None,
            vram_pool_mxfp8,
            gpu_slot_table,
            rescue_only_st_gpu,
            merged_st_gpu,
            rescue_only_st_host: vec![u32::MAX; n_exp],
            merged_st_host: vec![u32::MAX; n_exp],
            split_st_pinned,
            route_ready_event,
            rescue_done_event,
            compute_kick_event,
            split_nvme_step_rescues: 0,
            split_step_start_tick: 0,
            split_in_place_count: 0,
            split_ring_spill_count: 0,
            pinned_staging,
            staging_cursor: 0,
            staging_sync_needed: false,
            table_ring,
            table_ring_cursor: 0,
            ram_slabs: HashMap::new(),
            ram_pinned_budget: 0,
            ram_pinned_bytes: 0,
            pinned_nvfp4,
            pinned_mxfp8,
            uploads_issued: 0,
            uploads_synced: 0,
            pinned_uploads: 0,
            rescue_stats: (0, 0.0, 0.0),
            last_rescue_ms: (0.0, 0.0),
            stage_copy: (0.0, 0),
            rescue_hist: [(0, 0.0, 0.0); 4],
            stage_disk: (0.0, 0, 0),
            stage_kick: std::env::var("SMALLTIDE_STAGE_KICK").map(|v| v.trim() != "0").unwrap_or(STAGE_KICK_DEFAULT),
            kick_event,
            stage2_worker,
            pending_batches: VecDeque::new(),
            free_events: Vec::new(),
            rescue_hold_limit: std::time::Duration::from_millis(
                std::env::var("SMALLTIDE_RESCUE_HOLD_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(250),
            ),
            copy_stall: None,
            rescue_hold_timeouts: 0,
            compute_stream,
            copy_stream,
            dma_event,
            compute_fence,
            pool_slots: (resident_nvfp4, resident_mxfp8),
            pools_allocated: false,
            last_pool_bw_gbs: 0.0,
            mxfp8_host_mapped: false,
            mxfp8_host: None,
            doorbell: None,
            doorbell_init_tried: false,
        };
        exec.upload_table_on_compute()?;
        Ok(exec)
    }

    /// Frees `vram_pool_nvfp4` cleanly (unmapping & releasing any VMM physical chunks first).
    fn free_nvfp4_pool(&mut self) -> Result<()> {
        if self.vram_pool_nvfp4.id != 0 {
            if let Some(vmm) = self.vmm_nvfp4.take() {
                for (idx, h) in vmm.handles.into_iter().enumerate().rev() {
                    let _ = self.backend.vmm_unmap(
                        self.vram_pool_nvfp4,
                        idx * vmm.chunk_bytes,
                        vmm.chunk_bytes,
                    );
                    let _ = self.backend.vmm_release(h);
                }
            }
            self.backend.free_device(self.vram_pool_nvfp4)?;
            self.vram_pool_nvfp4 = DeviceBuf { id: 0, offset_bytes: 0, size_bytes: 0 };
        }
        Ok(())
    }

    /// Allocates `vram_pool_nvfp4` for `slots_with_ring` NVFP4 slabs, preferring a 64 MiB segmented
    /// VMM pool (single contiguous VA across up to all NVFP4 experts) when the backend supports
    /// VMM create/map/unmap/release, falling back cleanly to `alloc_device` otherwise.
    fn alloc_nvfp4_pool(&mut self, slots_with_ring: usize) -> Result<()> {
        let s4 = self.nvfp4_layout.aligned_slab_bytes;
        let (ring4, _) = rescue_ring_slots();
        let bytes = slots_with_ring * s4;
        // Windows AMD HIP (WDDM PAL/CLR) has known stale-mapping / `hipError_t=719` issues
        // when unmapping, releasing, and later remapping VMM chunks onto the same VA range.
        // Default VMM expert pools off on Windows HIP (explicit `SMALLTIDE_VMM_EXPERTS=1` still opts in).
        let is_windows_hip = cfg!(windows)
            && self
                .backend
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
        if vmm_wanted {
            if let Some(gran) = self.backend.vmm_granularity() {
                let probe_ok = self
                    .backend
                    .vmm_create(gran)
                    .ok()
                    .is_some_and(|h| self.backend.vmm_release(h).is_ok());
                if probe_ok {
                    let chunk_bytes = (64 * 1024 * 1024usize).div_ceil(gran) * gran;
                    let total_nvfp4_experts = (0..self.scheduler.model_cfg.num_physical_layers)
                        .filter(|&l| !self.scheduler.model_cfg.is_mxfp8_layer(l))
                        .count()
                        * self.scheduler.model_cfg.n_routed_experts;
                    let max_slots = total_nvfp4_experts.max(slots_with_ring) + ring4;
                    let max_va_bytes = (max_slots * s4).div_ceil(chunk_bytes) * chunk_bytes;
                    if let Ok(va) = self.backend.vmm_reserve(max_va_bytes) {
                        let target_chunks = bytes.div_ceil(chunk_bytes);
                        let mut handles = Vec::with_capacity(target_chunks);
                        let mut ok = true;
                        for i in 0..target_chunks {
                            match self.backend.vmm_create(chunk_bytes) {
                                Ok(h) => {
                                    if self.backend.vmm_map(va, i * chunk_bytes, h).is_err() {
                                        let _ = self.backend.vmm_release(h);
                                        ok = false;
                                        break;
                                    }
                                    handles.push(h);
                                }
                                Err(_) => {
                                    ok = false;
                                    break;
                                }
                            }
                        }
                        if ok {
                            let mapped_bytes = handles.len() * chunk_bytes;
                            self.vram_pool_nvfp4 = DeviceBuf {
                                id: va.id,
                                offset_bytes: 0,
                                size_bytes: mapped_bytes,
                            };
                            self.vmm_nvfp4 = Some(VmmNvfp4Pool { chunk_bytes, handles });
                            return Ok(());
                        }
                        for (j, old_h) in handles.into_iter().enumerate().rev() {
                            let _ = self.backend.vmm_unmap(va, j * chunk_bytes, chunk_bytes);
                            let _ = self.backend.vmm_release(old_h);
                        }
                        let _ = self.backend.free_device(va);
                    }
                }
            }
        }
        self.vram_pool_nvfp4 = self.backend.alloc_device(bytes)?;
        self.vmm_nvfp4 = None;
        Ok(())
    }

    /// Allocates the full NVFP4 / MXFP8 expert pools (idempotent). Call after every other
    /// long-lived device buffer exists and before the first transfer.
    pub fn allocate_pools(&mut self) -> Result<()> {
        if self.pools_allocated {
            return Ok(());
        }
        let (ring4, ring8) = rescue_ring_slots();
        self.backend.sync_stream(self.compute_stream)?;
        self.free_nvfp4_pool()?;
        self.backend.free_device(self.vram_pool_mxfp8)?;
        // MXFP8 first: it is the smaller pool and (with priors) its experts carry the most
        // routing mass per byte. Windows places the first-allocated memory in VRAM; whatever
        // follows past the resident cap lands in system memory (see `fit_pools_to_resident`).
        let mx_bytes = (self.pool_slots.1 + ring8) * self.mxfp8_layout.aligned_slab_bytes;
        if self.mxfp8_host_mapped {
            let (view, host) = self.backend.alloc_host_mapped(mx_bytes)?;
            self.vram_pool_mxfp8 = view;
            self.mxfp8_host = Some(host);
        } else {
            self.vram_pool_mxfp8 = self.backend.alloc_device(mx_bytes)?;
        }
        self.alloc_nvfp4_pool(self.pool_slots.0 + ring4)?;
        self.pools_allocated = true;
        Ok(())
    }

    /// Re-sizes the expert pools. Only valid before the first expert transfer (pools empty).
    pub fn resize_pools(&mut self, nvfp4_slots: usize, mxfp8_slots: usize) -> Result<()> {
        let (pre, core, coda) = self.scheduler.cache.count_vram_resident();
        if pre + core + coda != 0 {
            return Err(smalltide_core::SmallTideError::Backend {
                backend: "tide",
                message: "resize_pools after experts were loaded".into(),
            });
        }
        let (n4, m8) = (nvfp4_slots.max(1), mxfp8_slots.max(1));
        let (ring4, ring8) = rescue_ring_slots();
        // Free the current pools first so the new ones can take their place.
        self.backend.sync_stream(self.compute_stream)?;
        self.free_nvfp4_pool()?;
        self.backend.free_device(self.vram_pool_mxfp8)?;
        self.vram_pool_nvfp4 = self.backend.alloc_device((1 + ring4) * self.nvfp4_layout.aligned_slab_bytes)?;
        self.vram_pool_mxfp8 = self.backend.alloc_device((1 + ring8) * self.mxfp8_layout.aligned_slab_bytes)?;
        self.pool_slots = (n4, m8);
        self.scheduler.cache.set_unified_vram_budget(
            n4 * self.nvfp4_layout.aligned_slab_bytes + m8 * self.mxfp8_layout.aligned_slab_bytes,
        );
        self.scheduler.cache.configure_scratch_rings(n4 as u32, m8 as u32, ring4 as u32, ring8 as u32);
        self.pools_allocated = false;
        self.allocate_pools()
    }

    pub fn pool_slots(&self) -> (usize, usize) {
        self.pool_slots
    }

    /// Bytes at the start of `pool` that read at VRAM speed, scanning `win`-sized windows
    /// (device copy of the first half of each window onto its second half).
    fn fast_prefix_bytes(&self, pool: DeviceBuf, win: usize) -> Result<(usize, f64, f64)> {
        const REPS: usize = 6;
        const SLOW_GBS: f64 = 100.0;
        let s = self.compute_stream;
        let half = win / 2;
        let (mut best, mut worst) = (0.0f64, f64::INFINITY);
        let mut off = 0usize;
        while off + win <= pool.size_bytes {
            let src = pool.slice(off, half);
            let dst = pool.slice(off + half, half);
            self.backend.vec_copy(dst, src, half / 4, s)?;
            self.backend.sync_stream(s)?;
            let t0 = std::time::Instant::now();
            for _ in 0..REPS {
                self.backend.vec_copy(dst, src, half / 4, s)?;
            }
            self.backend.sync_stream(s)?;
            let gbs = (2 * REPS * half) as f64 / t0.elapsed().as_secs_f64() / 1e9;
            best = best.max(gbs);
            worst = worst.min(gbs);
            if gbs < SLOW_GBS {
                return Ok((off, best, gbs));
            }
            off += win;
        }
        Ok((pool.size_bytes, best, worst))
    }

    /// Caps each device pool's usable slots to the part the OS keeps in VRAM (measured), so no
    /// expert ever lives in system-memory-backed "VRAM". The slow tail of an allocation is simply
    /// left unused; the scratch ring follows the usable slots and so stays fast too.
    /// Returns `(nvfp4_slots, mxfp8_slots, log line)`. Only valid before the first transfer.
    pub fn fit_pools_to_resident(&mut self) -> Result<(usize, usize, String)> {
        let (ring4, ring8) = rescue_ring_slots();
        let win = 256usize << 20;
        let (n4, m8) = self.pool_slots;
        let s4 = self.nvfp4_layout.aligned_slab_bytes;
        let s8 = self.mxfp8_layout.aligned_slab_bytes;
        let mut notes = Vec::new();
        let m8_fit = if self.mxfp8_host_mapped {
            m8
        } else {
            let (fast, _best, worst) = self.fast_prefix_bytes(self.vram_pool_mxfp8, win.min(self.vram_pool_mxfp8.size_bytes & !0xFFFF))?;
            let fit = (fast / s8).saturating_sub(ring8).min(m8);
            if fit < m8 {
                notes.push(format!("mxfp8 fast {:.2} GiB (then {worst:.0} GB/s)", fast as f64 / (1u64 << 30) as f64));
            }
            fit
        };
        let (fast4, best4, worst4) = self.fast_prefix_bytes(self.vram_pool_nvfp4, win)?;
        self.last_pool_bw_gbs = best4;
        let n4_fit = (fast4 / s4).saturating_sub(ring4).min(n4);
        if n4_fit < n4 {
            notes.push(format!("nvfp4 fast {:.2} GiB (then {worst4:.0} GB/s)", fast4 as f64 / (1u64 << 30) as f64));
        }
        let (n4_fit, m8_fit) = (n4_fit.max(1), m8_fit.max(1));
        let mut freed_bytes = 0usize;
        if (n4_fit, m8_fit) != (n4, m8) {
            // Reallocate trimmed pools to their exact fast size so Windows WDDM actually gets
            // the spilled slow-tail memory back instead of staying pinned at the eviction cliff.
            self.backend.sync_stream(self.compute_stream)?;
            if m8_fit < m8 && !self.mxfp8_host_mapped {
                let old_mx = self.vram_pool_mxfp8.size_bytes;
                let old_nv = self.vram_pool_nvfp4.size_bytes;
                self.free_nvfp4_pool()?;
                self.backend.free_device(self.vram_pool_mxfp8)?;
                let new_mx = (m8_fit + ring8) * s8;
                self.vram_pool_mxfp8 = self.backend.alloc_device(new_mx)?;
                self.alloc_nvfp4_pool(n4_fit + ring4)?;
                freed_bytes = (old_mx + old_nv).saturating_sub(new_mx + self.vram_pool_nvfp4.size_bytes);
            } else if n4_fit < n4 {
                let old_nv = self.vram_pool_nvfp4.size_bytes;
                let new_nv = (n4_fit + ring4) * s4;
                if let Some(ref mut vmm) = self.vmm_nvfp4 {
                    let keep_chunks = new_nv.div_ceil(vmm.chunk_bytes);
                    while vmm.handles.len() > keep_chunks {
                        if let Some(h) = vmm.handles.pop() {
                            let idx = vmm.handles.len();
                            self.backend.vmm_unmap(self.vram_pool_nvfp4, idx * vmm.chunk_bytes, vmm.chunk_bytes)?;
                            self.backend.vmm_release(h)?;
                        }
                    }
                    self.vram_pool_nvfp4.size_bytes = vmm.handles.len() * vmm.chunk_bytes;
                    freed_bytes = old_nv.saturating_sub(self.vram_pool_nvfp4.size_bytes);
                } else {
                    self.free_nvfp4_pool()?;
                    self.vram_pool_nvfp4 = self.backend.alloc_device(new_nv)?;
                    freed_bytes = old_nv.saturating_sub(new_nv);
                }
            }
            self.pool_slots = (n4_fit, m8_fit);
            self.scheduler.cache.set_unified_vram_budget(n4_fit * s4 + m8_fit * s8);
            self.scheduler.cache.configure_scratch_rings(n4_fit as u32, m8_fit as u32, ring4 as u32, ring8 as u32);
        }
        let line = if notes.is_empty() {
            format!("[pools] residency check: both pools fully at VRAM speed (~{best4:.0} GB/s copy)")
        } else {
            format!(
                "[pools] residency check: {} -> usable slots nvfp4 {n4} -> {n4_fit}, mxfp8 {m8} -> {m8_fit} (freed {:.0} MiB slow tail)",
                notes.join(", "),
                freed_bytes as f64 / (1u64 << 20) as f64
            )
        };
        Ok((n4_fit, m8_fit, line))
    }

    /// Places the MXFP8 expert pool in pinned, device-mapped host memory (call before
    /// `allocate_pools`). Useful when device memory beyond the resident budget is backed by
    /// system memory anyway: the pool can then hold every MXFP8 expert, so those layers never
    /// miss (no per-layer host sync, no rescue copies, exact routing).
    pub fn set_mxfp8_host_mapped(&mut self, on: bool) {
        assert!(!self.pools_allocated, "set_mxfp8_host_mapped after allocate_pools");
        self.mxfp8_host_mapped = on;
    }

    pub fn mxfp8_is_host_mapped(&self) -> bool {
        self.mxfp8_host_mapped
    }

    /// Writes one slab from the staging ring into its pool slot: async DMA on the copy stream
    /// for device pools, a CPU copy for the host-mapped MXFP8 pool.
    fn upload_slab(&mut self, expert: ExpertId, dst_pool: DeviceBuf, dst_off: usize, src_offset: usize, len: usize) -> Result<()> {
        if dst_off + len > dst_pool.size_bytes {
            return Err(SmallTideError::Backend {
                backend: "tide",
                message: format!(
                    "upload_slab OOB: expert={expert:?} dst_off={dst_off} len={len} pool_size={}",
                    dst_pool.size_bytes
                ),
            });
        }
        unsafe {
            let staging = self.backend.pinned_as_mut_slice(self.pinned_staging)?;
            if len >= 28 {
                let h = &staging[src_offset..src_offset + 28];
                let w13_w = u32::from_le_bytes(h[8..12].try_into().unwrap()) as usize;
                let w13_s = u32::from_le_bytes(h[12..16].try_into().unwrap()) as usize;
                let w2_w = u32::from_le_bytes(h[16..20].try_into().unwrap()) as usize;
                let w2_s = u32::from_le_bytes(h[20..24].try_into().unwrap()) as usize;
                let tag = u32::from_le_bytes(h[24..28].try_into().unwrap());
                if tag > 1 || w13_w >= len || w13_s >= len || w2_w >= len || w2_s >= len {
                    return Err(SmallTideError::Backend {
                        backend: "tide",
                        message: format!(
                            "upload_slab corrupt header for {expert:?}: tag={tag} w13=({w13_w},{w13_s}) w2=({w2_w},{w2_s}) len={len}"
                        ),
                    });
                }
            }
        }
        if self.mxfp8_host_mapped && self.scheduler.cache.expert_class(expert) == ExpertClass::Mxfp8 {
            let host = self.mxfp8_host.expect("mxfp8 host pool");
            unsafe {
                let staging = self.backend.pinned_as_mut_slice(self.pinned_staging)?;
                let src = staging[src_offset..src_offset + len].as_ptr();
                let dst = self.backend.pinned_as_mut_slice(host)?;
                std::ptr::copy_nonoverlapping(src, dst[dst_off..dst_off + len].as_mut_ptr(), len);
            }
            Ok(())
        } else {
            self.staging_sync_needed = true;
            self.backend.memcpy_h2d_async(dst_pool, dst_off, self.pinned_staging, src_offset, len, self.copy_stream)
        }
    }

    /// Makes the runtime hand the copy stream's queued transfers to the driver now. Without it
    /// they start only when something waits for the stream: the wait after a rescue batch of
    /// 1, 2, 3 experts was 0.25, 0.49, 0.81 ms, the full transfer time each. An event query
    /// flushes the queue; it costs about 0.05 ms, so it is used only when more experts follow.
    fn kick_copy_stream(&mut self) -> Result<()> {
        self.backend.record_event(self.kick_event, self.copy_stream)?;
        let _ = self.backend.query_event(self.kick_event)?;
        Ok(())
    }

    /// Non-blocking drain of completed background Stage 2 NVMe -> RAM reads.
    /// Call once per decode token before `scheduler.plan_async_step()`!
    pub fn poll_stage2_completions(&mut self) -> Result<usize> {
        let Some(worker) = self.stage2_worker.as_mut() else {
            return Ok(0);
        };
        let completed = worker.poll_completed();
        let count = completed.len();
        for item in completed {
            let bytes = item.payload?;
            // Only accept the read if the cache still assigns this RAM slot to this expert.
            let e = self.scheduler.cache.entry(item.expert);
            if e.ram_slot == item.ram_slot {
                self.ram_put(item.class, item.ram_slot, item.expert, bytes)?;
                self.scheduler.cache.mark_ram_ready(item.expert);
            }
        }
        Ok(count)
    }

    /// Number of async promotion batches whose DMA has not yet been observed complete.
    pub fn pending_batch_count(&self) -> usize {
        self.pending_batches.len()
    }

    /// Non-blocking: publishes async promotions whose DMA has completed. Call at token boundaries
    /// (before the next forward). Returns the number of experts published.
    pub fn poll_pending(&mut self) -> Result<usize> {
        let mut published = 0usize;
        while let Some((ev, _)) = self.pending_batches.front() {
            if !self.backend.query_event(*ev)? {
                break;
            }
            let (ev, ids) = self.pending_batches.pop_front().unwrap();
            for (id, slot) in ids {
                if self.scheduler.cache.publish_vram(id, slot) {
                    published += 1;
                }
            }
            self.free_events.push(ev);
        }
        if published > 0 {
            self.upload_table_on_compute()?;
        }
        Ok(published)
    }

    /// GPU-side wait for every outstanding copy, then publish all pending experts. Used when a
    /// layer needs an expert whose async DMA is still in flight (no CPU stall).
    pub fn wait_and_publish_all_pending(&mut self) -> Result<usize> {
        self.backend.record_event(self.dma_event, self.copy_stream)?;
        self.backend
            .stream_wait_event(self.compute_stream, self.dma_event)?;
        while let Some((ev, _)) = self.pending_batches.pop_front() {
            self.free_events.push(ev);
        }
        let n = self.scheduler.cache.publish_all_pending();
        if n > 0 || self.scheduler.cache.has_dirty_gpu_table() {
            self.upload_table_on_compute()?;
        }
        Ok(n)
    }

    /// Executes a batch of Stage 1 and Stage 2 `TransferOp` commands.
    ///
    /// * `sync_compute_after = true`: the compute stream waits (GPU-side) for the copies and the
    ///   experts are published immediately — the next kernel on the compute stream sees them.
    /// * `sync_compute_after = false`: experts stay pending and are published by `poll_pending`.
    ///
    /// When `async_disk_io` is true, `DiskToRam` ops are dispatched non-blocking to `Stage2IoWorker`.
    pub fn execute_transfers(
        &mut self,
        ops: &[TransferOp],
        sync_compute_after: bool,
        async_disk_io: bool,
    ) -> Result<()> {
        if ops.is_empty() {
            return Ok(());
        }
        self.allocate_pools()?;

        let writes_vram = ops
            .iter()
            .any(|op| !matches!(op, TransferOp::DiskToRam { .. }));
        if writes_vram {
            // Invariant 2: unmap evicted / replaced experts on the compute stream first, then make
            // the copy stream wait until every kernel that could read the old mappings is done.
            self.upload_table_on_compute()?;
            self.backend
                .record_event(self.compute_fence, self.compute_stream)?;
            self.backend
                .stream_wait_event(self.copy_stream, self.compute_fence)?;
        }

        let batch = self.issue_ops(ops, async_disk_io)?;

        if !writes_vram {
            return Ok(());
        }
        if sync_compute_after {
            // Copy stream is in-order: waiting on its latest event covers every earlier async batch
            // too, so everything pending can be published.
            self.backend.record_event(self.dma_event, self.copy_stream)?;
            self.backend
                .stream_wait_event(self.compute_stream, self.dma_event)?;
            while let Some((ev, _)) = self.pending_batches.pop_front() {
                self.free_events.push(ev);
            }
            self.scheduler.cache.publish_all_pending();
            self.upload_table_on_compute()?;
        } else if !batch.is_empty() {
            let ev = match self.free_events.pop() {
                Some(e) => e,
                None => self.backend.create_event()?,
            };
            self.backend.record_event(ev, self.copy_stream)?;
            self.pending_batches.push_back((ev, batch));
        }
        Ok(())
    }

    /// Issues the copies of `ops` (Stage 2 reads, slab uploads on the copy stream); returns the
    /// (expert, slot) pairs written into VRAM.
    fn issue_ops(&mut self, ops: &[TransferOp], async_disk_io: bool) -> Result<Vec<(ExpertId, SlotIndex)>> {
        let mut batch: Vec<(ExpertId, SlotIndex)> = Vec::new();
        for (op_i, op) in ops.iter().enumerate() {
            let more_follow = op_i + 1 < ops.len();
            match *op {
                TransferOp::DiskToRam {
                    expert,
                    ram_slot,
                    evicted_from_ram: _,
                } => {
                    let cls = self.scheduler.cache.expert_class(expert);
                    let slab_len = self.slab_len_for(expert);
                    if let Some(worker) = self.stage2_worker.as_mut() {
                        if async_disk_io {
                            worker.submit_async_read(expert, cls, ram_slot, slab_len);
                        } else {
                            let bytes = worker.read_sync(expert, slab_len)?;
                            self.ram_put(cls, ram_slot, expert, bytes)?;
                            self.scheduler.cache.mark_ram_ready(expert);
                        }
                    } else {
                        self.ram_put(cls, ram_slot, expert, vec![0u8; slab_len])?;
                        self.scheduler.cache.mark_ram_ready(expert);
                    }
                }
                TransferOp::RamToVram {
                    expert,
                    src_ram_slot,
                    dst_vram_slot,
                    evicted_from_vram: _,
                    release_ram_after_upload,
                } => {
                    let cls = self.scheduler.cache.expert_class(expert);
                    let slab_len = self.slab_len_for(expert);
                    let (dst_pool, dst_off) = self.vram_target(expert, dst_vram_slot);
                    self.stage_and_upload(expert, cls, Some(src_ram_slot), dst_pool, dst_off, slab_len, more_follow)?;
                    batch.push((expert, dst_vram_slot));
                    if release_ram_after_upload {
                        self.ram_drop(cls, src_ram_slot);
                    }
                }
                TransferOp::DiskToVramDirect {
                    expert,
                    dst_vram_slot,
                    also_keep_ram_slot,
                    evicted_from_vram: _,
                } => {
                    let cls = self.scheduler.cache.expert_class(expert);
                    let slab_len = self.slab_len_for(expert);
                    let bytes = self.read_disk_sync(expert, slab_len)?;
                    let src_offset = self.reserve_staging(slab_len)?;
                    unsafe {
                        let staging = self.backend.pinned_as_mut_slice(self.pinned_staging)?;
                        staging[src_offset..src_offset + slab_len].copy_from_slice(&bytes);
                    }
                    if let Some(rs) = also_keep_ram_slot {
                        self.ram_put(cls, rs, expert, bytes)?;
                    }
                    let (dst_pool, dst_off) = self.vram_target(expert, dst_vram_slot);
                    self.upload_slab(expert, dst_pool, dst_off, src_offset, slab_len)?;
                    batch.push((expert, dst_vram_slot));
                }
                TransferOp::ScratchRescue {
                    expert,
                    src_ram_slot,
                    scratch_vram_slot,
                } => {
                    let cls = self.scheduler.cache.expert_class(expert);
                    let slab_len = self.slab_len_for(expert);
                    let (dst_pool, dst_off) = self.vram_target(expert, scratch_vram_slot);
                    self.stage_and_upload(expert, cls, src_ram_slot, dst_pool, dst_off, slab_len, more_follow)?;
                    batch.push((expert, scratch_vram_slot));
                }
            }
        }
        Ok(batch)
    }

    /// Polls `ev` until it completes or `limit` elapses, without hammering `hipEventQuery` (which
    /// acquires HIP/WDDM driver locks and flushes queues on Windows). Issues one immediate query
    /// to kick/check the queue, then backs off to ~30 us local spin intervals (250 us + yield
    /// once stalled past 2 ms).
    fn poll_event_throttled(&self, ev: Event, limit: std::time::Duration) -> Result<bool> {
        if self.backend.query_event(ev)? {
            return Ok(true);
        }
        let start = std::time::Instant::now();
        let deadline = start + limit;
        let fast_phase = std::time::Duration::from_millis(2);
        let fast_step = std::time::Duration::from_micros(30);
        let slow_step = std::time::Duration::from_micros(250);
        loop {
            let now = std::time::Instant::now();
            if now >= deadline {
                return Ok(false);
            }
            let slow = now.saturating_duration_since(start) >= fast_phase;
            let step = if slow { slow_step } else { fast_step };
            let next_poll = (now + step).min(deadline);
            if slow {
                std::thread::yield_now();
            }
            while std::time::Instant::now() < next_poll {
                for _ in 0..64 {
                    std::hint::spin_loop();
                }
            }
            if self.backend.query_event(ev)? {
                return Ok(true);
            }
        }
    }

    /// Synchronous rescue while the compute stream is parked at a GPU-side wait right before the
    /// layer that needs it (every earlier kernel finished, no later one started): copies the slab(s)
    /// on the copy stream, waits for the copy stream, publishes pending entries in the host table
    /// mirror, and returns the dirty `(flat_idx, new_slot)` updates so the caller can apply them
    /// on the **compute stream** (preserving Invariant 1 and issuing a system-scope GL2 invalidate
    /// before the MoE kernels read the newly DMA'd slabs).
    pub fn execute_rescue_now(&mut self, ops: &[TransferOp]) -> Result<Vec<(usize, u32)>> {
        self.allocate_pools()?;
        let t0 = std::time::Instant::now();
        let batch = self.issue_ops(ops, false)?;
        let t1 = std::time::Instant::now();
        // The copy stream is in order: once an event recorded behind the copies is complete,
        // every slab DMA has landed in VRAM. The GPU sits in this layer's wait kernel meanwhile,
        // so the wait is bounded (see `rescue_hold_limit`).
        let ev = match self.free_events.pop() {
            Some(e) => e,
            None => self.backend.create_event()?,
        };
        self.backend.record_event(ev, self.copy_stream)?;
        let landed = self.poll_event_throttled(ev, self.rescue_hold_limit).map_err(|e| SmallTideError::Backend {
            backend: "tide",
            message: format!("execute_rescue_now wait for copy_stream ({} ops): {e}", ops.len()),
        })?;
        if !landed {
            // The copy is still on its way. Nothing of it is published: the experts stay pending
            // (`poll_pending` publishes them once the copy has landed) and this step skips them.
            // The returned table changes unmap what the copies overwrite, so no kernel reads a
            // slot that is being written. Inline rescues pause until the copy stream is clear.
            self.rescue_hold_timeouts += 1;
            if !batch.is_empty() {
                self.pending_batches.push_back((ev, batch));
            } else {
                self.free_events.push(ev);
            }
            let stall_ev = match self.copy_stall.take() {
                Some((_, e, _)) => e,
                None => match self.free_events.pop() {
                    Some(e) => e,
                    None => self.backend.create_event()?,
                },
            };
            self.backend.record_event(stall_ev, self.copy_stream)?;
            self.copy_stall = Some((t1, stall_ev, true));
            if self.rescue_hold_timeouts <= 5 || self.rescue_hold_timeouts % 100 == 0 {
                eprintln!(
                    "[rescue] a copy of {} expert(s) to VRAM did not land within {} ms: the GPU wait was released and \
                     those experts are skipped for this step; inline rescues pause until the copy lands ({} such stalls since start)",
                    ops.len(),
                    self.rescue_hold_limit.as_millis(),
                    self.rescue_hold_timeouts
                );
            }
            self.last_rescue_ms = ((t1 - t0).as_secs_f64() * 1000.0, t1.elapsed().as_secs_f64() * 1000.0);
            return Ok(self.scheduler.cache.take_dirty_gpu_updates());
        }
        self.free_events.push(ev);
        self.staging_sync_needed = false;
        self.uploads_synced = self.uploads_issued;
        self.rescue_stats.0 += 1;
        self.rescue_stats.1 += (t1 - t0).as_secs_f64() * 1000.0;
        self.rescue_stats.2 += t1.elapsed().as_secs_f64() * 1000.0;
        self.last_rescue_ms = ((t1 - t0).as_secs_f64() * 1000.0, t1.elapsed().as_secs_f64() * 1000.0);
        if !ops.is_empty() {
            let h = &mut self.rescue_hist[ops.len().min(4) - 1];
            h.0 += 1;
            h.1 += self.last_rescue_ms.0;
            h.2 += self.last_rescue_ms.1;
        }
        while let Some((ev, _)) = self.pending_batches.pop_front() {
            self.free_events.push(ev);
        }
        self.scheduler.cache.publish_all_pending();
        Ok(self.scheduler.cache.take_dirty_gpu_updates())
    }

    /// True when an inline rescue must not start now: a rescue's copy that outlived the hold limit
    /// is still on its way, or the staging buffer is full and cannot be reused yet. The engine
    /// then skips the layer's rescues (as when a block's budget is spent) instead of making the
    /// GPU wait behind copies with no time limit.
    pub fn copy_stalled(&mut self) -> bool {
        if let Some((since, ev, log_recovery)) = self.copy_stall {
            match self.backend.query_event(ev) {
                Ok(true) => {
                    if log_recovery && (self.rescue_hold_timeouts <= 5 || self.rescue_hold_timeouts % 100 == 0) {
                        eprintln!("[rescue] the stalled copy landed after {:.0} ms; inline rescues resume", since.elapsed().as_secs_f64() * 1000.0);
                    }
                    self.copy_stall = None;
                    self.free_events.push(ev);
                    self.staging_sync_needed = false;
                    self.uploads_synced = self.uploads_issued;
                }
                // An error here is the GPU context's: the next GPU call reports it.
                _ => return true,
            }
        }
        // The staging buffer must hold this layer's copies without wrapping: a wrap waits for
        // every copy still reading the buffer, with no time limit, and the GPU would be waiting
        // behind it (this lost the GPU context once the 250 ms limit above was in place). So wrap
        // here, before anything is planned, and only if the copy stream is idle.
        let need = (DEFAULT_SCRATCH_RING_SLOTS * self.nvfp4_layout.aligned_slab_bytes.max(self.mxfp8_layout.aligned_slab_bytes))
            .min(self.pinned_staging.size_bytes);
        if self.staging_cursor + need > self.pinned_staging.size_bytes {
            if self.staging_sync_needed {
                let ev = match self.free_events.pop() {
                    Some(e) => e,
                    None => match self.backend.create_event() {
                        Ok(e) => e,
                        Err(_) => return true,
                    },
                };
                if self.backend.record_event(ev, self.copy_stream).is_err() {
                    self.free_events.push(ev);
                    return true;
                }
                match self.poll_event_throttled(ev, std::time::Duration::from_millis(2)) {
                    Ok(true) => {
                        self.free_events.push(ev);
                        self.staging_sync_needed = false;
                        self.uploads_synced = self.uploads_issued;
                    }
                    Ok(false) => {
                        // Record the stall event so subsequent layers in this pass return immediately
                        // via one non-blocking query_event instead of burning another 2 ms each.
                        self.copy_stall = Some((std::time::Instant::now(), ev, false));
                        return true;
                    }
                    Err(_) => {
                        self.free_events.push(ev);
                        return true;
                    }
                }
            }
            self.staging_cursor = 0;
        }
        false
    }

    /// Frees the Scratch Rescue Ring for direct use (unmaps occupants on the compute stream).
    pub fn release_scratch_ring(&mut self) -> Result<()> {
        self.scheduler.cache.clear_scratch_ring();
        if self.scheduler.cache.has_dirty_gpu_table() {
            self.upload_table_on_compute()?;
        }
        Ok(())
    }

    /// Frees only one class's Scratch Rescue Ring (unmaps its occupants on the compute stream).
    pub fn release_scratch_ring_for_class(&mut self, cls: ExpertClass) -> Result<()> {
        self.scheduler.cache.clear_scratch_ring_class(cls);
        if self.scheduler.cache.has_dirty_gpu_table() {
            self.upload_table_on_compute()?;
        }
        Ok(())
    }

    /// Copies `experts` (all of one class, at most the ring size) into consecutive Scratch Rescue
    /// slots and makes the compute stream wait for them; returns their slots. The slots are NOT
    /// published in the GPU table: the caller addresses them directly (batched prefill MoE).
    /// Call `release_scratch_ring` once before a prefill that uses this.
    pub fn stage_into_scratch(&mut self, experts: &[ExpertId]) -> Result<Vec<SlotIndex>> {
        if experts.is_empty() {
            return Ok(Vec::new());
        }
        self.fence_scratch()?;
        self.stage_into_scratch_fenced(experts)
    }

    /// Marks the point on the compute stream after which nothing queued so far uses the scratch
    /// ring: a following `stage_into_scratch_fenced` copies as soon as that point is reached, so
    /// kernels queued in between (which must not touch the ring) overlap the copy.
    pub fn fence_scratch(&mut self) -> Result<()> {
        self.backend.record_event(self.compute_fence, self.compute_stream)
    }

    /// `stage_into_scratch` behind the fence set by the last `fence_scratch`.
    pub fn stage_into_scratch_fenced(&mut self, experts: &[ExpertId]) -> Result<Vec<SlotIndex>> {
        if experts.is_empty() {
            return Ok(Vec::new());
        }
        let cls = self.scheduler.cache.expert_class(experts[0]);
        let (base, size) = self.scheduler.cache.scratch_ring(cls);
        if experts.len() > size as usize {
            return Err(SmallTideError::Backend { backend: "tide", message: "too many experts for scratch ring".into() });
        }
        // Previous users of these slots (kernels on the compute stream before the fence) must be done.
        self.backend.stream_wait_event(self.copy_stream, self.compute_fence)?;
        let mut slots = Vec::with_capacity(experts.len());
        for (i, &id) in experts.iter().enumerate() {
            debug_assert_eq!(self.scheduler.cache.expert_class(id), cls);
            let slot = SlotIndex(base + i as u32);
            let slab_len = self.slab_len_for(id);
            let e = self.scheduler.cache.entry(id);
            let ram = if self.scheduler.cache.is_ram_ready(id) { Some(e.ram_slot) } else { None };
            let (dst_pool, dst_off) = self.vram_target(id, slot);
            self.stage_and_upload(id, cls, ram, dst_pool, dst_off, slab_len, i + 1 < experts.len())?;
            self.scheduler.telemetry.stage1_sync_rescues += 1;
            self.scheduler.telemetry.stage1_bytes_transferred += slab_len as u64;
            slots.push(slot);
        }
        self.backend.record_event(self.dma_event, self.copy_stream)?;
        self.backend.stream_wait_event(self.compute_stream, self.dma_event)?;
        Ok(slots)
    }

    /// Stages one expert (RAM, or the disk if it is not there) and queues its copy to the card.
    /// `more_follow`: further experts of the same batch are staged after this one, so its
    /// transfer is started now and runs while they are copied from RAM.
    fn stage_and_upload(
        &mut self,
        expert: ExpertId,
        cls: ExpertClass,
        ram_slot: Option<SlotIndex>,
        dst_pool: DeviceBuf,
        dst_off: usize,
        slab_len: usize,
        more_follow: bool,
    ) -> Result<()> {
        let host_pool = self.mxfp8_host_mapped && cls == ExpertClass::Mxfp8;
        if let (false, Some(rs)) = (host_pool, ram_slot) {
            let si = rs.0 as usize;
            let hit = {
                let pool = match cls {
                    ExpertClass::Nvfp4 => &self.pinned_nvfp4,
                    ExpertClass::Mxfp8 => &self.pinned_mxfp8,
                };
                if si < pool.total_slots
                    && pool.owners[si] == Some(expert)
                    && pool.lens[si] >= slab_len
                    && dst_off + slab_len <= dst_pool.size_bytes
                {
                    pool.locate(si)
                } else {
                    None
                }
            };
            if let Some((buf, off)) = hit {
                // Chunked page-locked RAM copy: direct zero-copy PCIe DMA into VRAM!
                self.backend.memcpy_h2d_async(dst_pool, dst_off, buf, off, slab_len, self.copy_stream)?;
                self.uploads_issued += 1;
                self.pinned_uploads += 1;
                let pool = match cls {
                    ExpertClass::Nvfp4 => &mut self.pinned_nvfp4,
                    ExpertClass::Mxfp8 => &mut self.pinned_mxfp8,
                };
                pool.upload_seq[si] = self.uploads_issued;
                return Ok(());
            }
        }
        let src_offset = self.reserve_staging(slab_len)?;
        self.fill_staging_from_ram_or_disk(expert, cls, ram_slot, src_offset, slab_len)?;
        self.upload_slab(expert, dst_pool, dst_off, src_offset, slab_len)?;
        if more_follow && self.stage_kick {
            self.kick_copy_stream()?;
        }
        Ok(())
    }

    /// Page-locked part of the RAM tier in bytes (`SMALLTIDE_RAM_PINNED_GB`, 0 = none). Call
    /// before any expert is loaded.
    pub fn set_ram_pinned_budget(&mut self, bytes: usize) {
        self.ram_pinned_budget = bytes;
    }

    /// (experts whose RAM copy is page-locked now, page-locked bytes allocated).
    pub fn ram_pinned_stats(&self) -> (usize, usize) {
        (
            self.pinned_nvfp4.occupied_count() + self.pinned_mxfp8.occupied_count(),
            self.ram_pinned_bytes,
        )
    }

    /// Stores `bytes` as `expert`'s RAM copy in slot `(cls, slot)`: in the chunked page-locked
    /// pool when it fits the pinned budget, else on the heap.
    fn ram_put(&mut self, cls: ExpertClass, slot: SlotIndex, expert: ExpertId, bytes: Vec<u8>) -> Result<()> {
        let key = (cls, slot);
        let si = slot.0 as usize;
        let cap = match cls {
            ExpertClass::Nvfp4 => self.nvfp4_layout.aligned_slab_bytes,
            ExpertClass::Mxfp8 => self.mxfp8_layout.aligned_slab_bytes,
        };
        let host_pool = self.mxfp8_host_mapped && cls == ExpertClass::Mxfp8;
        if bytes.len() <= cap && !host_pool {
            let loc = {
                let pool = match cls {
                    ExpertClass::Nvfp4 => &mut self.pinned_nvfp4,
                    ExpertClass::Mxfp8 => &mut self.pinned_mxfp8,
                };
                pool.ensure_slot(self.backend.as_ref(), si, &mut self.ram_pinned_bytes, self.ram_pinned_budget)
            };
            if let Some((buf, off)) = loc {
                let seq = match cls {
                    ExpertClass::Nvfp4 => self.pinned_nvfp4.upload_seq[si],
                    ExpertClass::Mxfp8 => self.pinned_mxfp8.upload_seq[si],
                };
                if seq > self.uploads_synced {
                    // An upload from this slot may still be in flight: it must land first.
                    self.backend.sync_stream(self.copy_stream)?;
                    self.uploads_synced = self.uploads_issued;
                }
                unsafe {
                    let dst = self.backend.pinned_as_mut_slice(buf)?;
                    dst[off..off + bytes.len()].copy_from_slice(&bytes);
                }
                let pool = match cls {
                    ExpertClass::Nvfp4 => &mut self.pinned_nvfp4,
                    ExpertClass::Mxfp8 => &mut self.pinned_mxfp8,
                };
                pool.owners[si] = Some(expert);
                pool.lens[si] = bytes.len();
                self.ram_slabs.remove(&key);
                return Ok(());
            }
        }
        let pool = match cls {
            ExpertClass::Nvfp4 => &mut self.pinned_nvfp4,
            ExpertClass::Mxfp8 => &mut self.pinned_mxfp8,
        };
        if si < pool.owners.len() {
            pool.owners[si] = None;
        }
        self.ram_slabs.insert(key, (expert, bytes));
        Ok(())
    }

    /// Forgets the RAM copy in slot `(cls, slot)`; a page-locked chunk stays for the slot's
    /// next occupant.
    fn ram_drop(&mut self, cls: ExpertClass, slot: SlotIndex) {
        self.ram_slabs.remove(&(cls, slot));
        let si = slot.0 as usize;
        let pool = match cls {
            ExpertClass::Nvfp4 => &mut self.pinned_nvfp4,
            ExpertClass::Mxfp8 => &mut self.pinned_mxfp8,
        };
        if si < pool.owners.len() {
            pool.owners[si] = None;
        }
    }

    /// True when the model is paged (not 100% VRAM resident) and every routed expert has a ready
    /// Tier-1 RAM backing copy, enabling zero-D2H In-Place Per-Layer LRU + 2-Pass Hit/Rescue overlap.
    #[inline]
    pub fn is_all_ram_backed(&self) -> bool {
        !self.scheduler.cache.is_all_vram_resident() && self.scheduler.cache.is_all_ram_ready()
    }

    /// Resets per-step counters at the start of a 2-Pass Hit/Rescue split-overlap step.
    pub fn begin_split_step(&mut self) -> Result<()> {
        if self.doorbell_is_armed() {
            let mut dummy = Vec::new();
            self.finish_doorbell_verify(&mut dummy)?;
        }
        self.split_nvme_step_rescues = 0;
        self.split_step_start_tick = self.scheduler.cache.lru_clock() + 1;
        // Clear any legacy transient scratch-ring entries left over from prefill/fallback paths.
        self.scheduler.cache.clear_scratch_ring();
        if self.scheduler.cache.has_dirty_gpu_table() {
            self.upload_table_on_compute()?;
        }
        Ok(())
    }

    /// Stages missed experts across `rows_ids[..m]` on `copy_stream` WITHOUT mutating
    /// `gpu_slot_table` on the GPU, uploading:
    /// - `self.rescue_only_st_gpu` (ONLY rescued misses -> target VRAM/ring slots) for Pass-2 MoE
    /// - `self.merged_st_gpu` (union of resident hits + rescued misses) for `moe_post_*`
    ///
    /// Caller invariant: `copy_stream` MUST already have waited on `route_ready_event` (recorded
    /// after router on `compute_stream` before Pass-1 VRAM-Hit MoE), guaranteeing every earlier
    /// layer finished and Pass-1 only reads slots of `routed_mask` experts.
    pub fn stage_rescues_split_layer(
        &mut self,
        phys: PhysicalLayerId,
        rows_ids: &[[u16; 8]],
        rows_ws: &[[f32; 8]],
        record_single_row: bool,
    ) -> Result<StagedSplitRescues> {
        let rows = rows_ids.len();
        let n_exp = self.scheduler.model_cfg.n_routed_experts;
        let base = (phys.0 as usize) * n_exp;
        let all_ram_backed = self.scheduler.cache.is_all_ram_ready();
        let tick = self.scheduler.cache.advance_lru_clock();

        // 1. Scan routed experts: mark `routed_mask`, gather unique misses + per-row safety floor.
        let mut routed_mask = [false; 128];
        let mut miss_stats: Vec<(usize, f32, f32)> = Vec::new(); // (expert, max_norm_wt, sum_norm_wt)
        let mut row_has_hit = vec![false; rows];
        let mut row_best_miss: Vec<Option<(usize, f32)>> = vec![None; rows];
        let mut hit_count = 0u64;
        let mut miss_count = 0u64;

        for r in 0..rows {
            let tot: f32 = rows_ws[r].iter().sum();
            let inv = if tot > 1e-8 { 1.0 / tot } else { 1.0 };
            for k in 0..8usize {
                let e = rows_ids[r][k] as usize;
                let nw = (rows_ws[r][k] * inv).max(0.0);
                if e >= n_exp {
                    continue;
                }
                if e < routed_mask.len() {
                    routed_mask[e] = true;
                }
                let id = ExpertId {
                    layer: phys,
                    expert: e as u16,
                };
                self.scheduler.cache.set_lru_tick(id, tick);
                if record_single_row {
                    self.scheduler.cache.touch_expert(id, nw);
                }
                if self.scheduler.cache.gpu_slot_table()[base + e] != u32::MAX {
                    hit_count += 1;
                    row_has_hit[r] = true;
                } else {
                    miss_count += 1;
                    if let Some(st) = miss_stats.iter_mut().find(|x| x.0 == e) {
                        st.1 = st.1.max(nw);
                        st.2 += nw;
                    } else {
                        miss_stats.push((e, nw, nw));
                    }
                    if row_best_miss[r].map_or(true, |(_, bw)| nw > bw) {
                        row_best_miss[r] = Some((e, nw));
                    }
                }
            }
        }

        if miss_stats.is_empty() {
            if record_single_row {
                self.scheduler.record_split_single_row(phys, hit_count, 0, 0, 0.0);
            }
            return Ok(StagedSplitRescues::default());
        }

        // 2. Collect per-layer In-Place LRU victims (not routed in this layer, RAM-backed, non-pinned).
        //    If a layer has more unique misses than `layer_victims + ring_cap` (rare, e.g. wide verify
        //    on a tight 10 GB card), extend with cross-layer same-class fallback victims (preferring
        //    non-Loop-Core layers) so zero misses are ever dropped due to ring overflow.
        let cls = self.scheduler.cache.expert_class(ExpertId { layer: phys, expert: 0 });
        let (ring_base, ring_cap) = self.scheduler.cache.scratch_ring(cls);
        let ring_cap = ring_cap as usize;
        let mut victims = if all_ram_backed {
            self.scheduler.cache.layer_lru_victims(phys, &routed_mask)
        } else {
            Vec::new()
        };
        if all_ram_backed && miss_stats.len() > victims.len() + ring_cap {
            let need_extra = miss_stats.len() - victims.len() - ring_cap;
            let fallback = self
                .scheduler
                .cache
                .class_lru_victims_fallback(cls, phys, self.split_step_start_tick);
            victims.extend(fallback.into_iter().take(need_extra));
        }
        let max_stageable = victims.len() + ring_cap;

        // 3. Select which misses to rescue: fast Tier-1 RAM hits ALWAYS rescue in Exact & Threshold
        //    (0.00% skipped weight when RAM-backed); only slow Tier-2 NVMe reads are threshold-gated.
        let policy = self.scheduler.tide_cfg.rescue_policy;
        let mut selected: Vec<(usize, f32)> = Vec::new();
        match policy {
            RescuePolicy::Exact => {
                miss_stats.sort_by(|a, b| b.2.total_cmp(&a.2));
                for &(e, max_w, _) in miss_stats.iter().take(max_stageable) {
                    selected.push((e, max_w));
                }
            }
            RescuePolicy::Threshold(tau) => {
                miss_stats.sort_by(|a, b| b.2.total_cmp(&a.2));
                const NVME_STEP_CAP: usize = 6;
                const NVME_MUST_CAP: usize = 10;
                let must_tau = self.scheduler.rescue_must_threshold.unwrap_or(0.25);
                let mut nvme_sel = 0usize;
                for &(e, max_w, _) in &miss_stats {
                    if selected.len() >= max_stageable {
                        break;
                    }
                    let id = ExpertId { layer: phys, expert: e as u16 };
                    if self.scheduler.cache.is_ram_ready(id) {
                        selected.push((e, max_w));
                    } else {
                        let is_must = must_tau > 0.0 && max_w >= must_tau;
                        let used = self.split_nvme_step_rescues + nvme_sel;
                        let cap = if is_must { NVME_MUST_CAP } else { NVME_STEP_CAP };
                        if max_w >= tau && used < cap {
                            selected.push((e, max_w));
                            nvme_sel += 1;
                        }
                    }
                }
                self.split_nvme_step_rescues += nvme_sel;
                // Per-row safety floor: guarantee every row executes >= 1 expert.
                for r in 0..rows {
                    if !row_has_hit[r] {
                        if let Some((be, bw)) = row_best_miss[r] {
                            if !selected.iter().any(|&(id, _)| id == be) && selected.len() < max_stageable {
                                selected.push((be, bw));
                            }
                        }
                    }
                }
            }
            RescuePolicy::Disabled => {
                for r in 0..rows {
                    if !row_has_hit[r] {
                        if let Some((be, bw)) = row_best_miss[r] {
                            if !selected.iter().any(|&(id, _)| id == be) && selected.len() < max_stageable {
                                selected.push((be, bw));
                            }
                        }
                    }
                }
            }
        }

        if record_single_row {
            let mut skipped_slots = 0u64;
            let mut skipped_wt = 0.0f64;
            for r in 0..rows {
                let tot: f32 = rows_ws[r].iter().sum();
                let inv = if tot > 1e-8 { 1.0 / tot } else { 1.0 };
                for k in 0..8usize {
                    let e = rows_ids[r][k] as usize;
                    if e >= n_exp {
                        continue;
                    }
                    if self.scheduler.cache.gpu_slot_table()[base + e] == u32::MAX
                        && !selected.iter().any(|&(id, _)| id == e)
                    {
                        skipped_slots += 1;
                        skipped_wt += (rows_ws[r][k] * inv).max(0.0) as f64;
                    }
                }
            }
            self.scheduler.record_split_single_row(phys, hit_count, miss_count, skipped_slots, skipped_wt);
        }

        if selected.is_empty() {
            return Ok(StagedSplitRescues::default());
        }

        // 4. DMA each selected miss on `copy_stream`: In-Place Per-Layer LRU first, scratch ring spill only if needed.
        self.rescue_only_st_host.fill(u32::MAX);
        let mut n_mapped = 0usize;
        let mut n_in_place = 0usize;
        let mut n_ring_spill = 0usize;
        let mut cross_layer_evicted = false;
        let mut ring_entries: Vec<(usize, u32)> = Vec::new();
        let mut rescued_ids: Vec<ExpertId> = Vec::with_capacity(selected.len());
        let slab_len = self.slab_len_for(ExpertId { layer: phys, expert: 0 });

        for (sel_i, &(e, wt)) in selected.iter().enumerate() {
            let more_follow = sel_i + 1 < selected.len();
            let id = ExpertId { layer: phys, expert: e as u16 };
            let ram_slot = {
                let entry = self.scheduler.cache.entry(id);
                if !entry.ram_slot.is_missing() && !entry.ram_in_flight {
                    Some(entry.ram_slot)
                } else {
                    None
                }
            };

            if all_ram_backed && n_in_place < victims.len() && ram_slot.is_some() {
                let (_, victim) = victims[n_in_place];
                if victim.layer != phys {
                    cross_layer_evicted = true;
                }
                let vslot = self.scheduler.cache.in_place_lru_evict_and_admit(victim, id);
                let (dst_pool, dst_off) = self.vram_target(id, vslot);
                self.stage_and_upload(id, cls, ram_slot, dst_pool, dst_off, slab_len, more_follow)?;
                self.rescue_only_st_host[e] = vslot.0;
                self.scheduler.record_split_rescue(id, wt, slab_len, Some(victim));
                rescued_ids.push(id);
                n_in_place += 1;
                n_mapped += 1;
                continue;
            }

            if n_ring_spill >= ring_cap {
                break;
            }
            let ring_slot = SlotIndex(ring_base + n_ring_spill as u32);
            let (dst_pool, dst_off) = self.vram_target(id, ring_slot);
            self.stage_and_upload(id, cls, ram_slot, dst_pool, dst_off, slab_len, more_follow)?;
            self.rescue_only_st_host[e] = ring_slot.0;
            ring_entries.push((e, ring_slot.0));
            self.scheduler.record_split_rescue(id, wt, slab_len, None);
            rescued_ids.push(id);
            n_ring_spill += 1;
            n_mapped += 1;
        }

        if n_mapped == 0 {
            return Ok(StagedSplitRescues::default());
        }
        self.split_in_place_count += n_in_place as u64;
        self.split_ring_spill_count += n_ring_spill as u64;

        // 5. Build `merged_st_host` = permanent updated layer table + transient ring spills.
        self.merged_st_host
            .copy_from_slice(&self.scheduler.cache.gpu_slot_table()[base..base + n_exp]);
        for &(e, ring_slot) in &ring_entries {
            self.merged_st_host[e] = ring_slot;
        }

        // 6. Upload `rescue_only_st_gpu` (slot 0) and `merged_st_gpu` (slot 1) on `copy_stream`.
        let st_bytes = n_exp * 4;
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.split_st_pinned)?;
            let r_src = std::slice::from_raw_parts(self.rescue_only_st_host.as_ptr() as *const u8, st_bytes);
            let m_src = std::slice::from_raw_parts(self.merged_st_host.as_ptr() as *const u8, st_bytes);
            dst[..st_bytes].copy_from_slice(r_src);
            dst[st_bytes..2 * st_bytes].copy_from_slice(m_src);
        }
        self.backend.memcpy_h2d_async(
            self.rescue_only_st_gpu,
            0,
            self.split_st_pinned,
            0,
            st_bytes,
            self.copy_stream,
        )?;
        self.backend.memcpy_h2d_async(
            self.merged_st_gpu,
            0,
            self.split_st_pinned,
            st_bytes,
            st_bytes,
            self.copy_stream,
        )?;

        Ok(StagedSplitRescues {
            n_mapped,
            n_in_place,
            n_ring_spill,
            cross_layer_evicted,
            rescued_ids,
        })
    }

    /// Commits permanent In-Place Per-Layer LRU updates for `phys`:
    /// - When a cross-layer fallback victim was evicted (`staged.cross_layer_evicted`), uploads the
    ///   full 12 KiB `gpu_slot_table` immediately on `compute_stream` so no later layer in this
    ///   pass can read the evicted victim's old slot.
    /// - In the common same-layer case (`!staged.cross_layer_evicted`), physical layer `phys` will
    ///   not execute again until the next Loop Core pass or next step, so the upload is deferred to
    ///   `flush_split_table_updates()` at pass/step boundaries (keeping CUDA AutoGraph unbroken
    ///   between Pass-2, `moe_post`, and the next layer's attention!).
    pub fn commit_split_layer_table(
        &mut self,
        _phys: PhysicalLayerId,
        staged: &StagedSplitRescues,
    ) -> Result<()> {
        if staged.cross_layer_evicted {
            self.upload_table_on_compute()?;
        }
        Ok(())
    }

    /// Flushes any deferred same-layer In-Place LRU table updates in one 12 KiB async H2D on
    /// `compute_stream` (called at Loop Core pass boundaries and at the end of a forward pass).
    pub fn flush_split_table_updates(&mut self) -> Result<()> {
        if self.scheduler.cache.has_dirty_gpu_table() {
            self.upload_table_on_compute()?;
        }
        Ok(())
    }

    /// Copies an expert's slab into the staging ring from its RAM slot, verifying the slot really
    /// holds this expert; falls back to a blocking NVMe read (counted in telemetry) otherwise.
    fn fill_staging_from_ram_or_disk(
        &mut self,
        expert: ExpertId,
        cls: ExpertClass,
        ram_slot: Option<SlotIndex>,
        src_offset: usize,
        slab_len: usize,
    ) -> Result<()> {
        let hit = ram_slot
            .and_then(|rs| self.ram_slabs.get(&(cls, rs)))
            .filter(|(owner, bytes)| *owner == expert && bytes.len() >= slab_len)
            .is_some();
        if hit {
            let (_, bytes) = self.ram_slabs.get(&(cls, ram_slot.unwrap())).unwrap();
            let t = std::time::Instant::now();
            unsafe {
                let staging = self.backend.pinned_as_mut_slice(self.pinned_staging)?;
                staging[src_offset..src_offset + slab_len].copy_from_slice(&bytes[..slab_len]);
            }
            self.stage_copy.0 += t.elapsed().as_secs_f64();
            self.stage_copy.1 += 1;
            return Ok(());
        }
        if ram_slot.is_some() {
            self.scheduler.telemetry.stage1_ram_fallback_reads += 1;
            self.scheduler.telemetry.rescue_disk_reads += 1;
        }
        let t = std::time::Instant::now();
        let bytes = self.read_disk_sync(expert, slab_len)?;
        unsafe {
            let staging = self.backend.pinned_as_mut_slice(self.pinned_staging)?;
            staging[src_offset..src_offset + slab_len].copy_from_slice(&bytes[..slab_len]);
        }
        self.stage_disk.0 += t.elapsed().as_secs_f64();
        self.stage_disk.1 += 1;
        if ram_slot.is_none() {
            self.stage_disk.2 += 1;
        }
        if let Some(rs) = ram_slot {
            // Repair the RAM tier so the next promotion of this expert is a real RAM hit.
            if self.scheduler.cache.entry(expert).ram_slot == rs {
                self.ram_put(cls, rs, expert, bytes)?;
            }
        } else if let Some(rs) = self.scheduler.adopt_disk_read_into_ram(expert) {
            // It was on the disk only, or its background read has not been collected yet. Keep
            // what was just read, or every later rescue of it reads the disk again (seen: 94
            // experts read 386 times in one 12K-token request).
            self.ram_put(cls, rs, expert, bytes)?;
        }
        Ok(())
    }

    fn read_disk_sync(&self, expert: ExpertId, slab_len: usize) -> Result<Vec<u8>> {
        match &self.stage2_worker {
            Some(worker) => worker.read_sync(expert, slab_len),
            None => Err(SmallTideError::Backend {
                backend: "tide",
                message: format!(
                    "expert {:?} is not in RAM and no Stage 2 disk pack is attached",
                    expert
                ),
            }),
        }
    }

    fn slab_len_for(&self, id: ExpertId) -> usize {
        match self.scheduler.cache.expert_class(id) {
            ExpertClass::Nvfp4 => self.nvfp4_layout.aligned_slab_bytes,
            ExpertClass::Mxfp8 => self.mxfp8_layout.aligned_slab_bytes,
        }
    }

    fn vram_target(&self, id: ExpertId, slot: SlotIndex) -> (DeviceBuf, usize) {
        match self.scheduler.cache.expert_class(id) {
            ExpertClass::Nvfp4 => (
                self.vram_pool_nvfp4,
                (slot.0 as usize) * self.nvfp4_layout.aligned_slab_bytes,
            ),
            ExpertClass::Mxfp8 => (
                self.vram_pool_mxfp8,
                (slot.0 as usize) * self.mxfp8_layout.aligned_slab_bytes,
            ),
        }
    }

    fn reserve_staging(&mut self, len: usize) -> Result<usize> {
        if self.staging_cursor + len > self.pinned_staging.size_bytes {
            if self.staging_sync_needed {
                self.backend.sync_stream(self.copy_stream).map_err(|e| SmallTideError::Backend {
                    backend: "tide",
                    message: format!(
                        "reserve_staging wrap sync copy_stream (cursor={}, len={}, cap={}): {e}",
                        self.staging_cursor, len, self.pinned_staging.size_bytes
                    ),
                })?;
                self.staging_sync_needed = false;
                self.uploads_synced = self.uploads_issued;
            }
            self.staging_cursor = 0;
        }
        let off = self.staging_cursor;
        self.staging_cursor += len;
        Ok(off)
    }

    /// Uploads the published 12 KB GPU indirection table on the **compute stream** from a
    /// dedicated pinned buffer (Invariant 1). Clears the cache's dirty set.
    pub fn upload_table_on_compute(&mut self) -> Result<()> {
        self.upload_table_on(self.compute_stream)
    }

    /// `upload_table_on_compute` on `stream`.
    pub fn upload_table_on(&mut self, stream: Stream) -> Result<()> {
        let _ = self.scheduler.cache.take_dirty_gpu_updates();
        let byte_len = self.scheduler.cache.gpu_slot_table().len() * 4;
        let i = self.table_ring_cursor;
        self.table_ring_cursor = (i + 1) % self.table_ring.len();
        if self.table_ring[i].used {
            // Practically always already complete (8 uploads ago); guards the pinned buffer reuse.
            self.backend.sync_event(self.table_ring[i].done)?;
        }
        let table = self.scheduler.cache.gpu_slot_table();
        let table_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(table.as_ptr() as *const u8, byte_len) };
        unsafe {
            let dst = self.backend.pinned_as_mut_slice(self.table_ring[i].pinned)?;
            dst[..byte_len].copy_from_slice(table_bytes);
        }
        self.backend.memcpy_h2d_async(
            self.gpu_slot_table,
            0,
            self.table_ring[i].pinned,
            0,
            byte_len,
            stream,
        )?;
        self.backend.record_event(self.table_ring[i].done, stream)?;
        self.table_ring[i].used = true;
        Ok(())
    }

    /// Releases the NVFP4 VRAM pool so an elastic KV resize can reallocate KV buffers in resident
    /// VRAM before reallocating NVFP4 last. Leaves MXFP8 VRAM and Tier 1 RAM untouched.
    /// Caller must follow with `restore_nvfp4_pool_after_resize`.
    pub fn release_nvfp4_pool_for_resize(&mut self) -> Result<Vec<ExpertId>> {
        self.wait_and_publish_all_pending()?;
        self.backend.sync_stream(self.compute_stream)?;
        self.backend.sync_stream(self.copy_stream)?;
        let ranked = self.scheduler.cache.clear_nvfp4_vram_for_resize();
        self.free_nvfp4_pool()?;
        Ok(ranked)
    }

    /// True when `vram_pool_nvfp4` is backed by segmented VMM chunks and supports fast in-place
    /// shrink/regrow (D2D compaction + optional D2H + tail unmap/map without reloading from NVMe).
    pub fn supports_fast_vmm_nvfp4_resize(&self) -> bool {
        self.vmm_nvfp4.is_some()
    }

    /// Resizes `vram_pool_nvfp4` to `new_n4` resident slots using fast in-place VMM shrink/regrow
    /// when available, falling back cleanly to `release + restore` on non-VMM backends.
    pub fn resize_nvfp4_pool_fast(&mut self, new_n4: usize) -> Result<()> {
        let total_nvfp4_experts = (0..self.scheduler.model_cfg.num_physical_layers)
            .filter(|&l| !self.scheduler.model_cfg.is_mxfp8_layer(l))
            .count()
            * self.scheduler.model_cfg.n_routed_experts;
        let clamped = new_n4.clamp(1, total_nvfp4_experts);
        if clamped == self.pool_slots.0 {
            return Ok(());
        }
        if self.vmm_nvfp4.is_none() {
            let ranked = self.release_nvfp4_pool_for_resize()?;
            return self.restore_nvfp4_pool_after_resize(clamped, &ranked);
        }
        if clamped < self.pool_slots.0 {
            self.shrink_nvfp4_pool_in_place(clamped)
        } else {
            self.grow_nvfp4_pool_in_place(clamped)
        }
    }

    /// Helper: async-D2H-copies an evicted NVFP4 expert from `old_vslot` in VRAM into a free
    /// pinned Tier-1 RAM slot (zero work when already RAM-backed, and skips slow pageable sync
    /// D2H or off-card RAM thrashing when Tier-1 RAM is already full). Returns `true` if a D2H
    /// copy was issued.
    fn d2h_evict_nvfp4_slot(&mut self, id: ExpertId, old_vslot: usize) -> Result<bool> {
        if self.scheduler.cache.is_ram_ready(id) || !self.scheduler.cache.ram_has_room_for(id) {
            return Ok(false);
        }
        let s4 = self.nvfp4_layout.aligned_slab_bytes;
        let Some(TransferOp::DiskToRam { ram_slot, .. }) =
            self.scheduler.cache.promote_to_ram_with_flag(id, false)
        else {
            return Ok(false);
        };
        let si = ram_slot.0 as usize;
        let loc = self.pinned_nvfp4.ensure_slot(
            self.backend.as_ref(),
            si,
            &mut self.ram_pinned_bytes,
            self.ram_pinned_budget,
        );
        if let Some((buf, off)) = loc {
            self.ram_drop(ExpertClass::Nvfp4, ram_slot);
            if self.pinned_nvfp4.upload_seq[si] > self.uploads_synced {
                self.backend.sync_stream(self.copy_stream)?;
                self.uploads_synced = self.uploads_issued;
            }
            self.backend.memcpy_d2h_async(
                buf,
                off,
                self.vram_pool_nvfp4,
                old_vslot * s4,
                s4,
                self.copy_stream,
            )?;
            self.pinned_nvfp4.owners[si] = Some(id);
            self.pinned_nvfp4.lens[si] = s4;
            return Ok(true);
        }
        // Pinned RAM pool is full: never stall an emergency VRAM shrink on slow synchronous
        // pageable D2H copies — roll back the metadata slot cleanly (expert remains on NVMe).
        self.scheduler.cache.drop_ram_slot(id);
        Ok(false)
    }

    /// Fast in-place VMM shrink of `vram_pool_nvfp4` (`new_n4 < self.pool_slots.0`).
    fn shrink_nvfp4_pool_in_place(&mut self, new_n4: usize) -> Result<()> {
        let t_total = std::time::Instant::now();
        self.wait_and_publish_all_pending()?;
        self.backend.sync_stream(self.compute_stream)?;
        self.backend.sync_stream(self.copy_stream)?;
        self.uploads_synced = self.uploads_issued;

        let cur_n4 = self.pool_slots.0;
        let m8 = self.pool_slots.1;
        let (ring4, _) = rescue_ring_slots();
        let s4 = self.nvfp4_layout.aligned_slab_bytes;
        let s8 = self.mxfp8_layout.aligned_slab_bytes;

        let plan = self
            .scheduler
            .cache
            .apply_in_place_nvfp4_shrink(new_n4, ring4, new_n4 * s4 + m8 * s8);

        let t_dma = std::time::Instant::now();
        let mut d2h_count = 0usize;
        // 1. Save LOW evicted slots via D2H before D2D moves overwrite them (FIFO on copy_stream).
        for &(id, old_vslot) in &plan.low_evict {
            if self.d2h_evict_nvfp4_slot(id, old_vslot)? {
                d2h_count += 1;
            }
        }
        // 2. Compact surviving hot TAIL experts into vacated LOW slots via D2D.
        let d2d_count = plan.d2d_moves.len();
        for &(_id, src_vslot, dst_vslot) in &plan.d2d_moves {
            self.backend.memcpy_d2d_async(
                self.vram_pool_nvfp4,
                dst_vslot * s4,
                self.vram_pool_nvfp4,
                src_vslot * s4,
                s4,
                self.copy_stream,
            )?;
        }
        // 3. Save TAIL evicted slots via D2H before unmapping tail VMM chunks.
        for &(id, old_vslot) in &plan.tail_evict {
            if self.d2h_evict_nvfp4_slot(id, old_vslot)? {
                d2h_count += 1;
            }
        }
        self.backend.sync_stream(self.copy_stream)?;
        let dma_ms = t_dma.elapsed().as_secs_f64() * 1000.0;

        // 4. Unmap & release ONLY tail VMM chunks past `(new_n4 + ring4) * s4`.
        let t_unmap = std::time::Instant::now();
        let needed_bytes = (new_n4 + ring4) * s4;
        if let Some(ref mut vmm) = self.vmm_nvfp4 {
            let keep_chunks = needed_bytes.div_ceil(vmm.chunk_bytes);
            while vmm.handles.len() > keep_chunks {
                if let Some(h) = vmm.handles.pop() {
                    let idx = vmm.handles.len();
                    self.backend.vmm_unmap(
                        self.vram_pool_nvfp4,
                        idx * vmm.chunk_bytes,
                        vmm.chunk_bytes,
                    )?;
                    self.backend.vmm_release(h)?;
                }
            }
            self.vram_pool_nvfp4.size_bytes = vmm.handles.len() * vmm.chunk_bytes;
        }
        let unmap_ms = t_unmap.elapsed().as_secs_f64() * 1000.0;

        self.pool_slots.0 = new_n4;
        self.upload_table_on_compute()?;
        self.backend.sync_stream(self.compute_stream)?;

        eprintln!(
            "[tide] Fast VMM NVFP4 shrink {} -> {} slots ({:.2} GiB): d2h={} + d2d={} ({:.0} ms), unmap={:.1} ms, total={:.0} ms",
            cur_n4,
            new_n4,
            self.vram_pool_nvfp4.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            d2h_count,
            d2d_count,
            dma_ms,
            unmap_ms,
            t_total.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(())
    }

    /// Fast in-place VMM regrow of `vram_pool_nvfp4` (`target_n4 > self.pool_slots.0`).
    fn grow_nvfp4_pool_in_place(&mut self, target_n4: usize) -> Result<()> {
        let t_total = std::time::Instant::now();
        self.wait_and_publish_all_pending()?;
        self.backend.sync_stream(self.compute_stream)?;
        self.backend.sync_stream(self.copy_stream)?;
        self.uploads_synced = self.uploads_issued;

        let cur_n4 = self.pool_slots.0;
        let m8 = self.pool_slots.1;
        let (ring4, _) = rescue_ring_slots();
        let s4 = self.nvfp4_layout.aligned_slab_bytes;
        let s8 = self.mxfp8_layout.aligned_slab_bytes;

        let t_map = std::time::Instant::now();
        let actual_n4 = if let Some(ref mut vmm) = self.vmm_nvfp4 {
            let needed_bytes = (target_n4 + ring4) * s4;
            let target_chunks = needed_bytes.div_ceil(vmm.chunk_bytes);
            while vmm.handles.len() < target_chunks {
                let idx = vmm.handles.len();
                match self.backend.vmm_create(vmm.chunk_bytes) {
                    Ok(h) => {
                        if let Err(e) =
                            self.backend
                                .vmm_map(self.vram_pool_nvfp4, idx * vmm.chunk_bytes, h)
                        {
                            let _ = self.backend.vmm_release(h);
                            return Err(e);
                        }
                        vmm.handles.push(h);
                    }
                    Err(_) => break,
                }
            }
            let mapped_bytes = vmm.handles.len() * vmm.chunk_bytes;
            self.vram_pool_nvfp4.size_bytes = mapped_bytes;
            (mapped_bytes / s4)
                .saturating_sub(ring4)
                .min(target_n4)
                .max(cur_n4)
        } else {
            return Ok(());
        };
        let map_ms = t_map.elapsed().as_secs_f64() * 1000.0;
        if actual_n4 <= cur_n4 {
            return Ok(());
        }

        self.pool_slots.0 = actual_n4;
        let cands = self
            .scheduler
            .cache
            .prepare_in_place_nvfp4_grow(actual_n4, ring4, actual_n4 * s4 + m8 * s8);

        let t_dma = std::time::Instant::now();
        let prev_no_ram = self.scheduler.cache.no_ram_copy_on_direct;
        self.scheduler.cache.no_ram_copy_on_direct = true;
        let has_priors = self.scheduler.cache.has_priors();
        let mut ops = Vec::with_capacity(actual_n4.saturating_sub(cur_n4));
        for id in cands {
            if !self.scheduler.cache.has_free_vram_room_for(id) {
                break;
            }
            let pin = !has_priors && self.scheduler.model_cfg.is_loop_core_layer(id.layer.0 as usize);
            if let Some(op) = self.scheduler.cache.promote_to_vram(id, pin, true) {
                ops.push(op);
            }
        }
        self.scheduler.cache.no_ram_copy_on_direct = prev_no_ram;
        let promoted = ops.len();
        if !ops.is_empty() {
            self.execute_transfers(&ops, true, false)?;
        } else {
            self.upload_table_on_compute()?;
            self.backend.sync_stream(self.compute_stream)?;
        }
        let dma_ms = t_dma.elapsed().as_secs_f64() * 1000.0;

        eprintln!(
            "[tide] Fast VMM NVFP4 regrow {} -> {} slots ({:.2} GiB): map={:.1} ms, h2d={} ({:.0} ms), total={:.0} ms",
            cur_n4,
            actual_n4,
            self.vram_pool_nvfp4.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            map_ms,
            promoted,
            dma_ms,
            t_total.elapsed().as_secs_f64() * 1000.0,
        );
        Ok(())
    }

    /// Reallocates the NVFP4 VRAM pool to `new_n4` resident slots (+ rescue ring) and refills it
    /// with the highest-value NVFP4 experts from `ranked_nvfp4`, then queues async RAM warm-up for
    /// experts just outside the new resident cutoff.
    pub fn restore_nvfp4_pool_after_resize(&mut self, new_n4: usize, ranked_nvfp4: &[ExpertId]) -> Result<()> {
        let mut new_n4 = new_n4.max(1);
        let (ring4, _) = rescue_ring_slots();
        let s4 = self.nvfp4_layout.aligned_slab_bytes;
        let s8 = self.mxfp8_layout.aligned_slab_bytes;
        let m8 = self.pool_slots.1;
        self.vram_pool_nvfp4 = self.backend.alloc_device((new_n4 + ring4) * s4)?;
        // Verify the reallocated NVFP4 pool stays 100% in fast GDDR6 VRAM (Windows WDDM can
        // silently spill the tail into ~27 GB/s system RAM after a dynamic reallocation).
        let win = (256usize << 20).min(self.vram_pool_nvfp4.size_bytes & !0xFFFF);
        if win >= (64 << 20) {
            if let Ok((fast4, best4, worst4)) = self.fast_prefix_bytes(self.vram_pool_nvfp4, win) {
                self.last_pool_bw_gbs = best4;
                let fit = (fast4 / s4).saturating_sub(ring4).min(new_n4).max(1);
                if fit < new_n4 {
                    eprintln!(
                        "[kv-elastic] residency guard: nvfp4 fast {:.2} GiB (then {worst4:.0} GB/s) -> trimmed {new_n4} -> {fit} slots",
                        fast4 as f64 / (1u64 << 30) as f64
                    );
                    self.backend.sync_stream(self.compute_stream)?;
                    self.backend.free_device(self.vram_pool_nvfp4)?;
                    self.vram_pool_nvfp4 = self.backend.alloc_device((fit + ring4) * s4)?;
                    new_n4 = fit;
                }
            }
        }
        self.pool_slots.0 = new_n4;
        self.scheduler
            .cache
            .reconfigure_nvfp4_capacity(new_n4 as u32, ring4 as u32, new_n4 * s4 + m8 * s8);

        let prev_no_ram = self.scheduler.cache.no_ram_copy_on_direct;
        self.scheduler.cache.no_ram_copy_on_direct = true;
        let mut ops = Vec::with_capacity(new_n4);
        let has_priors = self.scheduler.cache.has_priors();
        let mut loaded = 0usize;
        for &id in ranked_nvfp4 {
            if loaded >= new_n4 {
                break;
            }
            let pin = !has_priors && self.scheduler.model_cfg.is_loop_core_layer(id.layer.0 as usize);
            if let Some(op) = self.scheduler.cache.promote_to_vram(id, pin, true) {
                ops.push(op);
                loaded += 1;
            }
        }
        self.scheduler.cache.no_ram_copy_on_direct = prev_no_ram;
        if !ops.is_empty() {
            self.execute_transfers(&ops, true, false)?;
        } else {
            self.upload_table_on_compute()?;
        }
        // Keep experts displaced from VRAM warm in RAM in the background so rescues avoid disk reads.
        let mut ram_ops = Vec::new();
        for &id in ranked_nvfp4.iter().skip(new_n4).take(256) {
            if !self.scheduler.cache.is_ram_ready(id) {
                if let Some(op) = self.scheduler.cache.promote_to_ram_with_flag(id, true) {
                    ram_ops.push(op);
                }
            }
        }
        if !ram_ops.is_empty() {
            let _ = self.execute_transfers(&ram_ops, false, true);
        }
        Ok(())
    }

    /// Back-compat alias (now stream-ordered on the compute stream).
    pub fn sync_full_slot_table_to_gpu(&mut self) -> Result<()> {
        self.upload_table_on_compute()
    }

    /// True when every expert has a ready zero-copy page-locked RAM copy (required for graph-captured doorbell).
    pub fn all_experts_pinned(&self) -> bool {
        if !self.is_all_ram_backed() || self.mxfp8_host_mapped {
            return false;
        }
        let cfg = &self.scheduler.model_cfg;
        let total = cfg.num_physical_layers * cfg.n_routed_experts;
        let (pn, _) = self.ram_pinned_stats();
        pn >= total
    }

    /// Lazily initializes the graph-captured mapped doorbell worker when all experts are pinned in RAM
    /// and `SMALLTIDE_DOORBELL != 0`. Returns `true` if the doorbell is ready for graph-captured verify.
    pub fn ensure_doorbell_ready(&mut self) -> bool
    where
        B: 'static,
    {
        if self.doorbell.is_some() {
            return self.all_experts_pinned();
        }
        if self.doorbell_init_tried {
            return false;
        }
        if std::env::var("SMALLTIDE_DOORBELL")
            .map(|v| v.trim() == "0" || v.trim().eq_ignore_ascii_case("false"))
            .unwrap_or(false)
            || std::env::var_os("SMALLTIDE_GRAPH_KTIMING").is_some()
        {
            self.doorbell_init_tried = true;
            return false;
        }
        if !self.all_experts_pinned() || !self.pools_allocated {
            return false;
        }
        self.doorbell_init_tried = true;
        match Ink2Doorbell::start(self) {
            Ok(db) => {
                eprintln!(
                    "[inkling2-tide] Graph-captured mapped doorbell enabled ({} slots x {} B coherent ring, zero-PCIe hit fast-skip, overlapped In-Place LRU pinned DMA)",
                    INK2_DB_SLOTS,
                    std::mem::size_of::<Ink2DoorbellSlot>()
                );
                self.doorbell = Some(db);
                true
            }
            Err(e) => {
                eprintln!("[inkling2-tide] Mapped doorbell unavailable ({e}); using 2-pass host split overlap");
                false
            }
        }
    }

    /// Returns `(doorbell_dev, d_mc_vram, d_seq_vram)` when doorbell is initialized.
    pub fn doorbell_bufs(&self) -> Option<(DeviceBuf, DeviceBuf, DeviceBuf)> {
        self.doorbell.as_ref().map(|d| (d.dev_ring, d.d_mc_vram, d.d_seq_vram))
    }

    /// True if the doorbell worker is currently armed for an in-flight verify pass.
    pub fn doorbell_is_armed(&self) -> bool {
        self.doorbell.as_ref().is_some_and(|d| d.armed_by_main)
    }

    /// Arms the doorbell worker before launching a graph-captured verify pass (syncs the mirror
    /// slot table, LRU ticks, and VRAM pool handles while worker is `IDLE`).
    pub fn arm_doorbell_verify(&mut self) -> Result<()> {
        let Some(ref mut db) = self.doorbell else {
            return Ok(());
        };
        if db.armed_by_main {
            return Ok(());
        }
        let cfg = &self.scheduler.model_cfg;
        let n_phys = cfg.num_physical_layers;
        let n_exp = cfg.n_routed_experts;
        let mut st = db.shared.state.lock().unwrap();
        st.slot_table.clear();
        st.slot_table.extend_from_slice(self.scheduler.cache.gpu_slot_table());
        st.lru_clock = self.scheduler.cache.lru_clock();
        if st.lru_ticks.len() != n_phys * n_exp {
            st.lru_ticks.resize(n_phys * n_exp, 0);
        }
        for l in 0..n_phys {
            for e in 0..n_exp {
                let id = ExpertId { layer: PhysicalLayerId(l as u16), expert: e as u16 };
                st.lru_ticks[l * n_exp + e] = self.scheduler.cache.lru_tick_of(id);
            }
        }
        st.vram_pool_nvfp4 = self.vram_pool_nvfp4;
        st.vram_pool_mxfp8 = self.vram_pool_mxfp8;
        st.pending_admissions.clear();
        db.shared.phase.store(DB_ARMED, Ordering::Release);
        db.shared.arm_cvar.notify_one();
        drop(st);
        db.armed_by_main = true;
        Ok(())
    }

    /// Disarms the doorbell worker AFTER `compute_stream` has finished the verify pass, returning
    /// the ordered list of in-place LRU admissions without yet mutating `self.scheduler.cache`, so
    /// the caller can replay them layer-by-layer in exact temporal order for 100% accurate telemetry.
    pub fn disarm_doorbell_verify(&mut self) -> Result<Vec<DoorbellAdmission>> {
        let Some(ref mut db) = self.doorbell else {
            return Ok(Vec::new());
        };
        if !db.armed_by_main {
            return Ok(Vec::new());
        }
        // Caller already synced compute_stream (via verify_sample/read), but guarantee GPU idle
        // before disarming so no in-flight kernel can ring a doorbell after DISARMING.
        let _ = self.backend.sync_stream(self.compute_stream);
        db.disarm_and_wait_idle();
        let (admissions, new_clock, new_ticks) = {
            let mut st = db.shared.state.lock().unwrap();
            (std::mem::take(&mut st.pending_admissions), st.lru_clock, st.lru_ticks.clone())
        };
        self.scheduler.cache.sync_lru_state(new_clock, &new_ticks);
        Ok(admissions)
    }

    /// Applies one GPU-patched doorbell admission into `self.scheduler.cache` and telemetry.
    pub fn apply_doorbell_admission(&mut self, adm: &DoorbellAdmission) {
        if let Some(victim) = adm.victim {
            let actual = self.scheduler.cache.in_place_lru_evict_and_admit(victim, adm.admitted);
            debug_assert_eq!(actual.0, adm.slot);
            self.scheduler.cache.clear_layer_dirty(victim.layer);
            self.scheduler.cache.clear_layer_dirty(adm.admitted.layer);
            self.scheduler.record_split_rescue(adm.admitted, 0.125, adm.slab_len, Some(victim));
            self.split_in_place_count += 1;
            self.pinned_uploads += 1;
        }
    }

    /// Disarms the doorbell worker AFTER `compute_stream` has finished the verify pass, then
    /// immediately replays all GPU-patched In-Place LRU admissions into `self.scheduler.cache`.
    pub fn finish_doorbell_verify(&mut self, verify_rescued: &mut Vec<(usize, ExpertId)>) -> Result<()> {
        let admissions = self.disarm_doorbell_verify()?;
        for adm in &admissions {
            self.apply_doorbell_admission(adm);
            if adm.victim.is_some() {
                verify_rescued.push((adm.logical_layer, adm.admitted));
            }
        }
        Ok(())
    }
}

const INK2_DB_SLOTS: usize = 48;
const DB_IDLE: u8 = 0;
const DB_ARMED: u8 = 1;
const DB_DISARMING: u8 = 2;
const DB_SHUTDOWN: u8 = 3;

#[repr(C)]
struct Ink2DoorbellSlot {
    req_seq: u32,
    ack_seq: u32,
    phys_layer: u32,
    miss_count: u32,
    active: [u32; 4],
    miss_ids: [u32; 64],
    new_slots: [u32; 64],
    evict_ids: [u32; 64],
    evict_layers: [u32; 64],
    ring_flags: [u32; 8],
}
const _: () = assert!(std::mem::size_of::<Ink2DoorbellSlot>() == 1088);

pub struct DoorbellAdmission {
    pub logical_layer: usize,
    pub victim: Option<ExpertId>,
    pub admitted: ExpertId,
    pub slot: u32,
    pub slab_len: usize,
}

struct DoorbellWorkState {
    slot_table: Vec<u32>,
    lru_ticks: Vec<u64>,
    lru_clock: u64,
    vram_pool_nvfp4: DeviceBuf,
    vram_pool_mxfp8: DeviceBuf,
    pending_admissions: Vec<DoorbellAdmission>,
}

struct DoorbellShared {
    phase: AtomicU8,
    state: Mutex<DoorbellWorkState>,
    arm_cvar: Condvar,
    idle_cvar: Condvar,
}

struct Ink2Doorbell {
    dev_ring: DeviceBuf,
    host_ring: PinnedBuf,
    d_mc_vram: DeviceBuf,
    d_seq_vram: DeviceBuf,
    shared: Arc<DoorbellShared>,
    worker: Option<JoinHandle<()>>,
    armed_by_main: bool,
}

impl Ink2Doorbell {
    fn start<B: ComputeBackend + 'static>(exec: &TideExecutor<B>) -> Result<Self> {
        let ring_bytes = INK2_DB_SLOTS * std::mem::size_of::<Ink2DoorbellSlot>();
        let (dev_ring, host_ring) = exec.backend.alloc_host_signal(ring_bytes)?;
        let host_ptr_usize = unsafe {
            let s = exec.backend.pinned_as_mut_slice(host_ring)?;
            s.fill(0);
            s.as_mut_ptr() as usize
        };
        let d_mc_vram = exec.backend.alloc_device(INK2_DB_SLOTS * 4)?;
        let d_seq_vram = exec.backend.alloc_device(INK2_DB_SLOTS * 4)?;
        exec.backend.zero_f32(d_mc_vram, INK2_DB_SLOTS, exec.compute_stream)?;
        exec.backend.zero_f32(d_seq_vram, INK2_DB_SLOTS, exec.compute_stream)?;
        exec.backend.sync_stream(exec.compute_stream)?;

        let cfg = &exec.scheduler.model_cfg;
        let n_phys = cfg.num_physical_layers;
        let n_exp = cfg.n_routed_experts;
        let mut is_mx_layer = vec![false; n_phys];
        let mut is_core_layer = vec![false; n_phys];
        for l in 0..n_phys {
            is_mx_layer[l] = cfg.is_mxfp8_layer(l);
            is_core_layer[l] = cfg.is_loop_core_layer(l);
        }
        // Snapshot immutable pinned RAM `(PinnedBuf, src_off, slab_len)` for every expert.
        let mut pinned_locs: Vec<Option<(PinnedBuf, usize, usize)>> = vec![None; n_phys * n_exp];
        for l in 0..n_phys {
            let cls = if is_mx_layer[l] { ExpertClass::Mxfp8 } else { ExpertClass::Nvfp4 };
            let pool = match cls {
                ExpertClass::Nvfp4 => &exec.pinned_nvfp4,
                ExpertClass::Mxfp8 => &exec.pinned_mxfp8,
            };
            for e in 0..n_exp {
                let id = ExpertId { layer: PhysicalLayerId(l as u16), expert: e as u16 };
                let entry = exec.scheduler.cache.entry(id);
                if !entry.ram_slot.is_missing() {
                    let si = entry.ram_slot.0 as usize;
                    if si < pool.total_slots && pool.owners[si] == Some(id) {
                        if let Some((buf, off)) = pool.locate(si) {
                            pinned_locs[l * n_exp + e] = Some((buf, off, pool.lens[si]));
                        }
                    }
                }
            }
        }

        let shared = Arc::new(DoorbellShared {
            phase: AtomicU8::new(DB_IDLE),
            state: Mutex::new(DoorbellWorkState {
                slot_table: exec.scheduler.cache.gpu_slot_table().to_vec(),
                lru_ticks: vec![0; n_phys * n_exp],
                lru_clock: exec.scheduler.cache.lru_clock(),
                vram_pool_nvfp4: exec.vram_pool_nvfp4,
                vram_pool_mxfp8: exec.vram_pool_mxfp8,
                pending_admissions: Vec::with_capacity(64),
            }),
            arm_cvar: Condvar::new(),
            idle_cvar: Condvar::new(),
        });

        let backend = exec.backend.clone();
        let copy_stream = exec.copy_stream;
        let nvfp4_stride = exec.nvfp4_layout.aligned_slab_bytes;
        let mxfp8_stride = exec.mxfp8_layout.aligned_slab_bytes;
        let shared_w = shared.clone();

        let worker = std::thread::Builder::new()
            .name("inkling2-doorbell".into())
            .spawn(move || {
                let slots_ptr = host_ptr_usize as *mut Ink2DoorbellSlot;
                let mut last_seq = [0u32; INK2_DB_SLOTS];
                loop {
                    // Sleep cleanly while IDLE (0.0% CPU between requests/steps).
                    let mut st = shared_w.state.lock().unwrap();
                    while shared_w.phase.load(Ordering::Acquire) == DB_IDLE {
                        st = shared_w.arm_cvar.wait(st).unwrap();
                    }
                    if shared_w.phase.load(Ordering::Acquire) == DB_SHUTDOWN {
                        break;
                    }
                    // Armed: spin tightly across 48 slots until DISARMING or SHUTDOWN.
                    let mut spin_idle: u32 = 0;
                    loop {
                        let mut did_work = false;
                        for il in 0..INK2_DB_SLOTS {
                            let slot_p = unsafe { slots_ptr.add(il) };
                            let req = unsafe { std::ptr::read_volatile(&(*slot_p).req_seq) };
                            if req != last_seq[il] {
                                std::sync::atomic::fence(Ordering::Acquire);
                                did_work = true;
                                spin_idle = 0;
                                let phys = unsafe { std::ptr::read_volatile(&(*slot_p).phys_layer) } as usize;
                                let mc = (unsafe { std::ptr::read_volatile(&(*slot_p).miss_count) } as usize).min(64);
                                let mut active = [0u32; 4];
                                for w in 0..4 {
                                    active[w] = unsafe { std::ptr::read_volatile(&(*slot_p).active[w]) };
                                }
                                let is_active = |e: usize| -> bool {
                                    ((active[e >> 5] >> (e & 31)) & 1) != 0
                                };
                                st.lru_clock += 1;
                                let tick = st.lru_clock;
                                let base = phys * n_exp;
                                for e in 0..n_exp {
                                    if is_active(e) {
                                        st.lru_ticks[base + e] = tick;
                                    }
                                }
                                let is_mx = is_mx_layer[phys];
                                let dst_pool = if is_mx { st.vram_pool_mxfp8 } else { st.vram_pool_nvfp4 };
                                let stride = if is_mx { mxfp8_stride } else { nvfp4_stride };
                                let mut any_dma = false;
                                let mut ring_flags = [0u32; 8];

                                for i in 0..mc {
                                    let e = unsafe { std::ptr::read_volatile(&(*slot_p).miss_ids[i]) } as usize;
                                    if e >= n_exp {
                                        unsafe {
                                            std::ptr::write_volatile(&mut (*slot_p).new_slots[i], u32::MAX);
                                            std::ptr::write_volatile(&mut (*slot_p).evict_ids[i], u32::MAX);
                                            std::ptr::write_volatile(&mut (*slot_p).evict_layers[i], 0);
                                        }
                                        continue;
                                    }
                                    // If already admitted in an earlier logical pass of this step, reuse it.
                                    let cur_slot = st.slot_table[base + e];
                                    if cur_slot != u32::MAX {
                                        unsafe {
                                            std::ptr::write_volatile(&mut (*slot_p).new_slots[i], cur_slot);
                                            std::ptr::write_volatile(&mut (*slot_p).evict_ids[i], u32::MAX);
                                            std::ptr::write_volatile(&mut (*slot_p).evict_layers[i], 0);
                                        }
                                        continue;
                                    }
                                    // Pick coldest non-active same-layer LRU victim first (guaranteed zero race with Pass-1!).
                                    let mut best_v: Option<(usize, usize, u64)> = None;
                                    for ve in 0..n_exp {
                                        if st.slot_table[base + ve] != u32::MAX && !is_active(ve) {
                                            let t = st.lru_ticks[base + ve];
                                            if best_v.map_or(true, |b| t < b.2) {
                                                best_v = Some((phys, ve, t));
                                            }
                                        }
                                    }
                                    // Fallback: coldest cross-layer same-class victim (only from partially-resident layers, prefer non-LoopCore).
                                    if best_v.is_none() {
                                        let mut best_x: Option<(u8, u64, usize, usize)> = None;
                                        for l in 0..n_phys {
                                            if l == phys || is_mx_layer[l] != is_mx {
                                                continue;
                                            }
                                            let lb = l * n_exp;
                                            // Preserve layers that are 100% VRAM-resident (their graph path skips doorbell).
                                            if !st.slot_table[lb..lb + n_exp].iter().any(|&s| s == u32::MAX) {
                                                continue;
                                            }
                                            let tier = u8::from(is_core_layer[l]);
                                            for ve in 0..n_exp {
                                                if st.slot_table[lb + ve] != u32::MAX {
                                                    let t = st.lru_ticks[lb + ve];
                                                    if best_x.map_or(true, |b| (tier, t) < (b.0, b.1)) {
                                                        best_x = Some((tier, t, l, ve));
                                                    }
                                                }
                                            }
                                        }
                                        if let Some((_, t, vl, ve)) = best_x {
                                            best_v = Some((vl, ve, t));
                                        }
                                    }
                                    if let (Some((vl, ve, _)), Some((pbuf, src_off, slab_len))) =
                                        (best_v, pinned_locs[base + e])
                                    {
                                        let vslot = st.slot_table[vl * n_exp + ve];
                                        st.slot_table[vl * n_exp + ve] = u32::MAX;
                                        st.slot_table[base + e] = vslot;
                                        st.lru_ticks[base + e] = tick;
                                        let dst_off = (vslot as usize) * stride;
                                        let _ = backend.memcpy_h2d_async(
                                            dst_pool,
                                            dst_off,
                                            pbuf,
                                            src_off,
                                            slab_len,
                                            copy_stream,
                                        );
                                        any_dma = true;
                                        unsafe {
                                            std::ptr::write_volatile(&mut (*slot_p).new_slots[i], vslot);
                                            std::ptr::write_volatile(&mut (*slot_p).evict_ids[i], ve as u32);
                                            std::ptr::write_volatile(&mut (*slot_p).evict_layers[i], vl as u32);
                                        }
                                        st.pending_admissions.push(DoorbellAdmission {
                                            logical_layer: il,
                                            victim: Some(ExpertId {
                                                layer: PhysicalLayerId(vl as u16),
                                                expert: ve as u16,
                                            }),
                                            admitted: ExpertId {
                                                layer: PhysicalLayerId(phys as u16),
                                                expert: e as u16,
                                            },
                                            slot: vslot,
                                            slab_len,
                                        });
                                    } else {
                                        ring_flags[i >> 5] |= 1u32 << (i & 31);
                                        unsafe {
                                            std::ptr::write_volatile(&mut (*slot_p).new_slots[i], u32::MAX);
                                            std::ptr::write_volatile(&mut (*slot_p).evict_ids[i], u32::MAX);
                                            std::ptr::write_volatile(&mut (*slot_p).evict_layers[i], 0);
                                        }
                                    }
                                }
                                if any_dma {
                                    let _ = backend.sync_stream(copy_stream);
                                }
                                for w in 0..8 {
                                    unsafe { std::ptr::write_volatile(&mut (*slot_p).ring_flags[w], ring_flags[w]) };
                                }
                                std::sync::atomic::fence(Ordering::Release);
                                unsafe { std::ptr::write_volatile(&mut (*slot_p).ack_seq, req) };
                                last_seq[il] = req;
                            }
                        }
                        let ph = shared_w.phase.load(Ordering::Acquire);
                        if ph != DB_ARMED {
                            if ph == DB_DISARMING {
                                shared_w.phase.store(DB_IDLE, Ordering::Release);
                                shared_w.idle_cvar.notify_all();
                            }
                            break;
                        }
                        if !did_work {
                            spin_idle = spin_idle.saturating_add(1);
                            if spin_idle < 2048 {
                                std::hint::spin_loop();
                            } else {
                                std::thread::yield_now();
                                spin_idle = 0;
                            }
                        }
                    }
                    if shared_w.phase.load(Ordering::Acquire) == DB_SHUTDOWN {
                        break;
                    }
                }
            })
            .map_err(|e| SmallTideError::Backend {
                backend: "tide",
                message: format!("spawn inkling2-doorbell thread: {e}"),
            })?;

        Ok(Self {
            dev_ring,
            host_ring,
            d_mc_vram,
            d_seq_vram,
            shared,
            worker: Some(worker),
            armed_by_main: false,
        })
    }

    fn disarm_and_wait_idle(&mut self) {
        if !self.armed_by_main {
            return;
        }
        self.shared.phase.store(DB_DISARMING, Ordering::Release);
        let mut st = self.shared.state.lock().unwrap();
        while self.shared.phase.load(Ordering::Acquire) != DB_IDLE {
            st = self.shared.idle_cvar.wait(st).unwrap();
        }
        drop(st);
        self.armed_by_main = false;
    }

    fn shutdown<B: ComputeBackend>(mut self, backend: &B) {
        self.shared.phase.store(DB_SHUTDOWN, Ordering::Release);
        self.shared.arm_cvar.notify_all();
        if let Some(h) = self.worker.take() {
            let _ = h.join();
        }
        let _ = backend.free_device(self.d_seq_vram);
        let _ = backend.free_device(self.d_mc_vram);
        let _ = backend.free_device(self.dev_ring);
        let _ = backend.free_pinned(self.host_ring);
    }
}

impl<B: ComputeBackend> Drop for TideExecutor<B> {
    fn drop(&mut self) {
        let _ = self.backend.sync_stream(self.copy_stream);
        let _ = self.backend.sync_stream(self.compute_stream);
        if let Some(db) = self.doorbell.take() {
            db.shutdown(self.backend.as_ref());
        }
        for (ev, _) in self.pending_batches.drain(..) {
            let _ = self.backend.destroy_event(ev);
        }
        for ev in self.free_events.drain(..) {
            let _ = self.backend.destroy_event(ev);
        }
        for t in self.table_ring.drain(..) {
            let _ = self.backend.destroy_event(t.done);
            let _ = self.backend.free_pinned(t.pinned);
        }
        if let Some((_, ev, _)) = self.copy_stall.take() {
            let _ = self.backend.destroy_event(ev);
        }
        let _ = self.backend.destroy_event(self.compute_kick_event);
        let _ = self.backend.destroy_event(self.rescue_done_event);
        let _ = self.backend.destroy_event(self.route_ready_event);
        let _ = self.backend.destroy_event(self.kick_event);
        let _ = self.backend.destroy_event(self.compute_fence);
        let _ = self.backend.destroy_event(self.dma_event);
        let _ = self.backend.destroy_stream(self.copy_stream);
        let _ = self.backend.destroy_stream(self.compute_stream);
        self.pinned_nvfp4.free_all(self.backend.as_ref());
        self.pinned_mxfp8.free_all(self.backend.as_ref());
        let _ = self.backend.free_pinned(self.split_st_pinned);
        let _ = self.backend.free_pinned(self.pinned_staging);
        let _ = self.backend.free_device(self.merged_st_gpu);
        let _ = self.backend.free_device(self.rescue_only_st_gpu);
        let _ = self.backend.free_device(self.gpu_slot_table);
        let _ = self.backend.free_device(self.vram_pool_mxfp8);
        if let Some(h) = self.mxfp8_host.take() {
            let _ = self.backend.free_pinned(h);
        }
        let _ = self.free_nvfp4_pool();
    }
}
