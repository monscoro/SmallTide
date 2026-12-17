//! 3-Tier Expert Cache (Tier 0 VRAM <-> Tier 1 Host RAM <-> Tier 2 NVMe Disk)
//! with Elastic KV <-> Expert VRAM slab sharing and Exclusive Loop-Core Pinning.

use smalltide_core::{ExpertId, Inkling2Config, PhysicalLayerId, SlotIndex, TideConfig};
use std::collections::HashSet;

/// Current residency state of a single routed expert across the 3 memory tiers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExpertResidency {
    pub vram_slot: SlotIndex,
    pub ram_slot: SlotIndex,
    /// True while a background Stage 2 NVMe read into `ram_slot` is still in flight.
    pub ram_in_flight: bool,
    /// Permanently pinned in VRAM (e.g., Loop Core 6..17 when VRAM budget allows).
    /// When `exclusive_loop_pinning` is enabled, pinned VRAM experts do not occupy RAM slots.
    pub vram_pinned: bool,
    /// True if `vram_slot` currently points to a transient Scratch Rescue slot (not counted in resident bytes).
    pub is_scratch_slot: bool,
    /// True while the DMA into `vram_slot` may still be in flight: the slot is allocated but NOT yet
    /// published in the GPU indirection table, so the CPU must not count it as a hit and kernels
    /// never see it. Cleared by `publish_vram` once the executor knows the copy has landed.
    pub vram_pending: bool,
    /// Monotonic step when last activated.
    pub last_touch_step: u64,
    /// Loop-weighted EWMA activation heat score.
    pub heat: f32,
}

impl Default for ExpertResidency {
    fn default() -> Self {
        Self {
            vram_slot: SlotIndex::MISSING,
            ram_slot: SlotIndex::MISSING,
            ram_in_flight: false,
            vram_pinned: false,
            is_scratch_slot: false,
            vram_pending: false,
            last_touch_step: 0,
            heat: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExpertClass {
    Nvfp4,
    Mxfp8,
}

/// Transfer command emitted by the cache/scheduler to be executed by the I/O or GPU backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TransferOp {
    /// Stage 2: Read expert from Tier 2 NVMe Disk -> Tier 1 Host RAM slot.
    DiskToRam {
        expert: ExpertId,
        ram_slot: SlotIndex,
        evicted_from_ram: Option<ExpertId>,
    },
    /// Stage 1: DMA expert from Tier 1 Host RAM slot -> Tier 0 VRAM slot.
    RamToVram {
        expert: ExpertId,
        src_ram_slot: SlotIndex,
        dst_vram_slot: SlotIndex,
        evicted_from_vram: Option<ExpertId>,
        /// If true, caller may free `src_ram_slot` after DMA completes (Exclusive Loop Pinning).
        release_ram_after_upload: bool,
    },
    /// Cold-start / Rescue direct pipeline: Disk -> Staging -> VRAM (used when missing in both RAM & VRAM).
    DiskToVramDirect {
        expert: ExpertId,
        dst_vram_slot: SlotIndex,
        also_keep_ram_slot: Option<SlotIndex>,
        evicted_from_vram: Option<ExpertId>,
    },
    /// Transient Scratch Rescue Ring transfer: stages a cold 1-off sync miss into a scratch VRAM
    /// slot at the tail of the pool WITHOUT evicting any warm resident expert.
    ScratchRescue {
        expert: ExpertId,
        src_ram_slot: Option<SlotIndex>,
        scratch_vram_slot: SlotIndex,
    },
}

/// Physical GPU data-movement plan returned by `TideCache::apply_in_place_nvfp4_shrink`.
/// Ordering on `copy_stream`: D2H `low_evict` -> D2D `d2d_moves` -> D2H `tail_evict` -> sync -> unmap tail VMM.
#[derive(Debug, Default)]
pub struct Nvfp4ShrinkPlan {
    /// Cold experts evicted from low slots `[0..new_n4)` (must D2H before `d2d_moves` overwrite their slots).
    pub low_evict: Vec<(ExpertId, usize)>,
    /// Hot surviving experts compacted from tail slots `[new_n4..)` into vacated low slots `[0..new_n4)`.
    pub d2d_moves: Vec<(ExpertId, usize, usize)>,
    /// Cold experts evicted from tail slots `[new_n4..)` (must D2H before unmapping tail VMM chunks).
    pub tail_evict: Vec<(ExpertId, usize)>,
}

/// Manages Tier 0 (VRAM) and Tier 1 (Host RAM) slot tables with byte-exact budgeting
/// and Elastic KV <-> Expert Pool sharing.
pub struct TideCache {
    model_cfg: Inkling2Config,
    tide_cfg: TideConfig,

    /// Total unified VRAM budget shared between Paged KV Cache and Expert Pool.
    unified_vram_budget_bytes: usize,
    /// Bytes currently claimed by KV Cache (grows toward 327K+ context).
    kv_reserved_bytes: usize,
    /// Total Host RAM budget available for Tier 1 warm experts.
    ram_budget_bytes: usize,

    vram_used_bytes: usize,
    ram_used_bytes: usize,

    next_vram_slot_nvfp4: u32,
    next_vram_slot_mxfp8: u32,
    next_ram_slot_nvfp4: u32,
    next_ram_slot_mxfp8: u32,
    free_vram_slots_nvfp4: Vec<SlotIndex>,
    free_vram_slots_mxfp8: Vec<SlotIndex>,
    free_ram_slots_nvfp4: Vec<SlotIndex>,
    free_ram_slots_mxfp8: Vec<SlotIndex>,

    /// Flat table indexed by `layer * n_routed_experts + expert`.
    entries: Vec<ExpertResidency>,
    /// Mirror of the *published* GPU-side indirection table (`u32::MAX` = MISSING).
    /// An expert appears here only once its slab is fully resident (never while `vram_pending`).
    gpu_slot_table: Vec<u32>,
    /// Indices into `gpu_slot_table` modified since the last GPU sync.
    dirty_gpu_indices: HashSet<usize>,
    /// Flat indices that must not be evicted right now (e.g. the current layer's top-k during a
    /// sync rescue), so a rescue can never evict an expert the very same kernel is about to read.
    protected: Vec<usize>,
    /// Flat indices of Loop-Core experts used earlier in the current multi-pass step so Pass 0/1
    /// evictions prefer other victims before touching an expert Pass 1/2 is likely to reuse.
    step_protected: Vec<usize>,

    /// Transient Scratch Rescue Ring state (base slot index & ring cursor per class).
    scratch_base_nvfp4: u32,
    scratch_base_mxfp8: u32,
    /// Hard physical slot capacities of the allocated NVFP4 and MXFP8 VRAM pools (`None` = byte-only budget).
    max_vram_slots_nvfp4: Option<usize>,
    max_vram_slots_mxfp8: Option<usize>,
    /// When set, a disk -> VRAM load does not also keep a RAM copy (startup placement: RAM is
    /// filled afterwards, experts that are not in VRAM first).
    pub no_ram_copy_on_direct: bool,
    used_vram_slots_nvfp4: usize,
    used_vram_slots_mxfp8: usize,
    scratch_ring_nvfp4: u32,
    scratch_ring_mxfp8: u32,
    scratch_cursor_nvfp4: u32,
    scratch_cursor_mxfp8: u32,
    scratch_occupants_nvfp4: Vec<Option<ExpertId>>,
    scratch_occupants_mxfp8: Vec<Option<ExpertId>>,

    step: u64,
    /// Monotonic per-layer step clock + last-used tick per flat expert for O(1) In-Place LRU.
    lru_clock: u64,
    last_lru_tick: Vec<u64>,

    /// Raw routing demand of the current request (sum of normalized router shares per expert,
    /// one touch per logical pass), folded into `TidePriors` at request end.
    demand: Vec<f32>,
    /// Prior expected routing mass per token (`TidePriors::rates`), zero without priors.
    prior_rate: Vec<f32>,
    /// Weight of the prior in an expert's value, in steady-state heat units (see `value`).
    prior_heat_equiv: f32,
    /// Per-lane demand of the request in flight on that lane (conversation memory for
    /// prompt-aware loading); `current_lane` receives the touches.
    lane_demand: Vec<Vec<f32>>,
    /// Which lanes currently have an actively processing request (used to avoid unloading experts
    /// that another concurrent processing request is actively using).
    active_lanes: Vec<bool>,
    current_lane: usize,
    /// Hysteresis factor for resident swaps (rescue promotion, prefill swaps, post-prefill rebalance).
    pub swap_hysteresis: f64,
}

/// Per-token heat decay (half-life ~46 tokens).
pub const HEAT_DECAY: f32 = 0.985;
/// Default hysteresis: a candidate must beat the coldest resident of its class by this factor.
pub const SWAP_HYSTERESIS: f64 = 1.05;

impl TideCache {
    pub fn new(
        model_cfg: Inkling2Config,
        tide_cfg: TideConfig,
        unified_vram_budget_bytes: usize,
        ram_budget_bytes: usize,
    ) -> Self {
        let total = model_cfg.num_physical_layers * model_cfg.n_routed_experts;
        Self {
            model_cfg,
            tide_cfg,
            unified_vram_budget_bytes,
            kv_reserved_bytes: 0,
            ram_budget_bytes,
            vram_used_bytes: 0,
            ram_used_bytes: 0,
            next_vram_slot_nvfp4: 0,
            next_vram_slot_mxfp8: 0,
            next_ram_slot_nvfp4: 0,
            next_ram_slot_mxfp8: 0,
            free_vram_slots_nvfp4: Vec::new(),
            free_vram_slots_mxfp8: Vec::new(),
            free_ram_slots_nvfp4: Vec::new(),
            free_ram_slots_mxfp8: Vec::new(),
            entries: vec![ExpertResidency::default(); total],
            gpu_slot_table: vec![SlotIndex::MISSING.0; total],
            dirty_gpu_indices: HashSet::new(),
            protected: Vec::new(),
            step_protected: Vec::new(),
            scratch_base_nvfp4: 4096,
            scratch_base_mxfp8: 4096,
            max_vram_slots_nvfp4: None,
            max_vram_slots_mxfp8: None,
            no_ram_copy_on_direct: false,
            used_vram_slots_nvfp4: 0,
            used_vram_slots_mxfp8: 0,
            scratch_ring_nvfp4: 8,
            scratch_ring_mxfp8: 8,
            scratch_cursor_nvfp4: 0,
            scratch_cursor_mxfp8: 0,
            scratch_occupants_nvfp4: vec![None; 8],
            scratch_occupants_mxfp8: vec![None; 8],
            step: 0,
            lru_clock: 1000,
            last_lru_tick: vec![0; total],
            demand: vec![0.0; total],
            prior_rate: vec![0.0; total],
            prior_heat_equiv: 0.0,
            lane_demand: vec![vec![0.0; total]],
            active_lanes: vec![false],
            current_lane: 0,
            swap_hysteresis: SWAP_HYSTERESIS,
        }
    }

    /// Routing observations go to `lane`'s demand from now on.
    pub fn set_current_lane(&mut self, lane: usize) {
        let total = self.entries.len();
        while self.lane_demand.len() <= lane {
            self.lane_demand.push(vec![0.0; total]);
        }
        while self.active_lanes.len() <= lane {
            self.active_lanes.push(false);
        }
        self.current_lane = lane;
    }

    /// Marks whether `lane` currently has an actively processing request.
    pub fn set_lane_active(&mut self, lane: usize, active: bool) {
        let total = self.entries.len();
        while self.lane_demand.len() <= lane {
            self.lane_demand.push(vec![0.0; total]);
        }
        while self.active_lanes.len() <= lane {
            self.active_lanes.push(false);
        }
        self.active_lanes[lane] = active;
    }

    /// True if any currently active processing lane has routed to `idx` in its ongoing request.
    #[inline]
    fn used_by_active_lanes(&self, idx: usize) -> bool {
        self.active_lanes
            .iter()
            .enumerate()
            .any(|(l, &act)| act && self.lane_demand.get(l).is_some_and(|d| d[idx] > 0.0))
    }

    /// Records experts used earlier in this step (e.g. Loop Core Pass 0/1) so subsequent evictions
    /// in the same step prefer unloading experts not needed by later passes.
    pub fn add_step_protected(&mut self, ids: &[ExpertId]) {
        for &id in ids {
            let idx = self.flat_index(id);
            if !self.step_protected.contains(&idx) {
                self.step_protected.push(idx);
            }
        }
    }

    pub fn clear_step_protected(&mut self) {
        self.step_protected.clear();
    }

    /// `lane`'s demand since the last call (and resets it).
    pub fn take_lane_demand(&mut self, lane: usize) -> Vec<f32> {
        let total = self.entries.len();
        if lane >= self.lane_demand.len() {
            return vec![0.0; total];
        }
        std::mem::replace(&mut self.lane_demand[lane], vec![0.0; total])
    }

    /// Adds anticipated heat (expected routing shares of an upcoming request).
    pub fn add_heat(&mut self, id: ExpertId, h: f32) {
        let idx = self.flat_index(id);
        self.entries[idx].heat += h;
    }

    /// Installs prior per-token routing rates (`TidePriors::rates`). `prior_weight` is how many
    /// "heat half-lives" of observation the prior is worth (1.0 = as much as a steady stream).
    pub fn set_prior_rates(&mut self, rates: Vec<f32>, prior_weight: f32) {
        if rates.len() == self.prior_rate.len() {
            self.prior_rate = rates;
            self.prior_heat_equiv = prior_weight.max(0.0) / (1.0 - HEAT_DECAY);
        }
    }

    /// Changes the unified VRAM expert budget (pool re-sizing before any expert is resident).
    pub fn set_unified_vram_budget(&mut self, bytes: usize) {
        self.unified_vram_budget_bytes = bytes;
    }

    pub fn has_priors(&self) -> bool {
        self.prior_heat_equiv > 0.0
    }

    pub fn prior_rate(&self, id: ExpertId) -> f32 {
        self.prior_rate[self.flat_index(id)]
    }

    /// Demand of the current request (and resets it).
    pub fn take_demand(&mut self) -> Vec<f32> {
        let total = self.demand.len();
        std::mem::replace(&mut self.demand, vec![0.0; total])
    }

    /// Value of keeping an expert resident: (session heat + prior) per MiB. Heat is the decayed
    /// sum of routing shares; in steady state it is `rate / (1 - HEAT_DECAY)`, so the prior is
    /// expressed in the same units.
    pub fn value(&self, id: ExpertId) -> f64 {
        let idx = self.flat_index(id);
        let e = &self.entries[idx];
        let mib = self.expert_bytes(id) as f64 / (1u64 << 20) as f64;
        (e.heat as f64 + self.prior_heat_equiv as f64 * self.prior_rate[idx] as f64) / mib.max(1e-6)
    }

    fn class_full(&self, cls: ExpertClass) -> bool {
        match cls {
            ExpertClass::Nvfp4 => self.max_vram_slots_nvfp4.map_or(false, |cap| self.used_vram_slots_nvfp4 >= cap),
            ExpertClass::Mxfp8 => self.max_vram_slots_mxfp8.map_or(false, |cap| self.used_vram_slots_mxfp8 >= cap),
        }
    }

    /// Lowest-value evictable resident of `cls` (not pinned, pending, protected or scratch).
    /// Prefers unloading experts NOT used by any currently active processing lane (or current
    /// multi-pass Loop Core step) before ever touching an expert used by an ongoing request.
    fn coldest_in_class(&self, cls: ExpertClass) -> Option<(usize, f64)> {
        let mut best: Option<(usize, u8, f64)> = None;
        for (i, e) in self.entries.iter().enumerate() {
            if e.vram_slot.is_missing() || e.is_scratch_slot || e.vram_pinned || e.vram_pending {
                continue;
            }
            if self.protected.contains(&i) {
                continue;
            }
            let eid = self.expert_from_flat(i);
            if self.expert_class(eid) != cls {
                continue;
            }
            let tier: u8 = if self.step_protected.contains(&i) {
                2
            } else if self.used_by_active_lanes(i) {
                1
            } else {
                0
            };
            let age = self.step.saturating_sub(e.last_touch_step) as f64;
            let v = self.value(eid) - age * 1e-7;
            if best.map_or(true, |(_, bt, bv)| tier < bt || (tier == bt && v < bv)) {
                best = Some((i, tier, v));
            }
        }
        best.map(|(i, _, v)| (i, v))
    }

    /// True if `id` would get a resident slot without evicting anything, or is worth more than the
    /// coldest evictable resident of its pool by `self.swap_hysteresis`.
    pub fn worth_promoting(&self, id: ExpertId) -> bool {
        self.worth_promoting_with(id, self.swap_hysteresis)
    }

    /// `worth_promoting` with an explicit hysteresis factor.
    pub fn worth_promoting_with(&self, id: ExpertId, hysteresis: f64) -> bool {
        let cls = self.expert_class(id);
        let need = self.expert_bytes(id);
        if !self.class_full(cls) && self.vram_used_bytes + need <= self.vram_expert_budget_bytes() {
            return true;
        }
        match self.eviction_floor(cls) {
            None => false,
            Some(coldest) => self.value(id) > coldest * hysteresis + 1e-9,
        }
    }

    /// `None` if an expert of `cls` (of `need` bytes) fits without eviction, else the value floor
    /// it has to beat (before hysteresis). O(experts): compute once per planning pass and only
    /// recompute after a promotion changes the resident set.
    pub fn promotion_floor(&self, cls: ExpertClass, need: usize) -> Option<f64> {
        if !self.class_full(cls) && self.vram_used_bytes + need <= self.vram_expert_budget_bytes() {
            return None;
        }
        Some(self.eviction_floor(cls).unwrap_or(f64::INFINITY))
    }

    /// Value (per MiB) of what promoting an expert of `cls` would evict: the coldest of its own
    /// pool when that pool is slot-full, otherwise the coldest resident of any pool (byte budget).
    fn eviction_floor(&self, cls: ExpertClass) -> Option<f64> {
        if self.class_full(cls) {
            self.coldest_in_class(cls).map(|(_, v)| v)
        } else {
            self.pick_vram_victim(false, Some(cls)).map(|v| self.value(v))
        }
    }

    /// Configures the exact resident capacities and Scratch Rescue Ring base indices of each VRAM pool.
    pub fn configure_scratch_ring(
        &mut self,
        nvfp4_resident_capacity: u32,
        mxfp8_resident_capacity: u32,
        ring_size: u32,
    ) {
        self.configure_scratch_rings(nvfp4_resident_capacity, mxfp8_resident_capacity, ring_size, ring_size)
    }

    /// `configure_scratch_ring` with a ring size per pool. A rescued expert stays in its ring
    /// (and counts as on the card) until that many later rescues of its class have come in.
    pub fn configure_scratch_rings(
        &mut self,
        nvfp4_resident_capacity: u32,
        mxfp8_resident_capacity: u32,
        nvfp4_ring: u32,
        mxfp8_ring: u32,
    ) {
        self.scratch_base_nvfp4 = nvfp4_resident_capacity;
        self.scratch_base_mxfp8 = mxfp8_resident_capacity;
        self.max_vram_slots_nvfp4 = Some(nvfp4_resident_capacity as usize);
        self.max_vram_slots_mxfp8 = Some(mxfp8_resident_capacity as usize);
        self.scratch_ring_nvfp4 = nvfp4_ring.max(1);
        self.scratch_ring_mxfp8 = mxfp8_ring.max(1);
        self.scratch_cursor_nvfp4 = 0;
        self.scratch_cursor_mxfp8 = 0;
        self.scratch_occupants_nvfp4 = vec![None; self.scratch_ring_nvfp4 as usize];
        self.scratch_occupants_mxfp8 = vec![None; self.scratch_ring_mxfp8 as usize];
    }

    /// Clears all NVFP4 VRAM residency (both resident slots and scratch ring) without touching
    /// MXFP8 VRAM or Tier 1 RAM copies. Returns every NVFP4 expert sorted by `value(id)` descending
    /// so the caller can refill a resized NVFP4 pool with the hottest experts.
    pub fn clear_nvfp4_vram_for_resize(&mut self) -> Vec<ExpertId> {
        let mut ranked: Vec<(ExpertId, f64)> = Vec::new();
        for i in 0..self.entries.len() {
            let id = self.expert_from_flat(i);
            if self.expert_class(id) != ExpertClass::Nvfp4 {
                continue;
            }
            ranked.push((id, self.value(id)));
            let e = &mut self.entries[i];
            if !e.vram_slot.is_missing() {
                if !e.is_scratch_slot {
                    let bytes = self.model_cfg.expert_bytes(id.layer.0 as usize);
                    self.vram_used_bytes = self.vram_used_bytes.saturating_sub(bytes);
                }
                e.vram_slot = SlotIndex::MISSING;
                e.vram_pinned = false;
                e.vram_pending = false;
                e.is_scratch_slot = false;
                self.gpu_slot_table[i] = SlotIndex::MISSING.0;
                self.dirty_gpu_indices.insert(i);
            }
        }
        self.used_vram_slots_nvfp4 = 0;
        self.next_vram_slot_nvfp4 = 0;
        self.free_vram_slots_nvfp4.clear();
        self.scratch_cursor_nvfp4 = 0;
        self.scratch_occupants_nvfp4.fill(None);
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.into_iter().map(|(id, _)| id).collect()
    }

    /// Updates NVFP4 pool capacity and scratch ring without disturbing MXFP8 residency or ring.
    pub fn reconfigure_nvfp4_capacity(
        &mut self,
        nvfp4_resident_capacity: u32,
        nvfp4_ring: u32,
        unified_vram_budget_bytes: usize,
    ) {
        self.unified_vram_budget_bytes = unified_vram_budget_bytes;
        self.scratch_base_nvfp4 = nvfp4_resident_capacity;
        self.max_vram_slots_nvfp4 = Some(nvfp4_resident_capacity as usize);
        self.scratch_ring_nvfp4 = nvfp4_ring.max(1);
        self.scratch_cursor_nvfp4 = 0;
        self.scratch_occupants_nvfp4 = vec![None; self.scratch_ring_nvfp4 as usize];
    }

    /// Clears only transient NVFP4 scratch-ring entries (leaving resident NVFP4 slots and all MXFP8 untouched).
    fn clear_nvfp4_scratch_ring(&mut self) {
        for slot in 0..self.scratch_occupants_nvfp4.len() {
            if let Some(id) = self.scratch_occupants_nvfp4[slot].take() {
                let idx = self.flat_index(id);
                let e = &mut self.entries[idx];
                if e.is_scratch_slot && !e.vram_slot.is_missing() {
                    e.vram_slot = SlotIndex::MISSING;
                    e.vram_pending = false;
                    e.is_scratch_slot = false;
                    self.gpu_slot_table[idx] = SlotIndex::MISSING.0;
                    self.dirty_gpu_indices.insert(idx);
                }
            }
        }
        self.scratch_cursor_nvfp4 = 0;
    }

    /// Shrinks NVFP4 VRAM residency in-place from the current pool to `new_n4` slots:
    /// - Preserves every kept expert already in `[0..new_n4)` with zero data movement.
    /// - Packs kept tail experts `[new_n4..)` into vacated low slots via `d2d_moves`.
    /// - Preserves at least 8 experts per NVFP4 layer (when `new_n4` allows) for In-Place LRU.
    /// - Updates all `TideCache` slot tables, free lists, and scratch base atomically.
    pub fn apply_in_place_nvfp4_shrink(
        &mut self,
        new_n4: usize,
        ring4: usize,
        unified_vram_budget_bytes: usize,
    ) -> Nvfp4ShrinkPlan {
        self.clear_nvfp4_scratch_ring();

        // Gather all currently resident NVFP4 experts by physical layer.
        let n_phys = self.model_cfg.num_physical_layers;
        let mut by_layer: Vec<Vec<(usize, ExpertId, usize, bool, f64)>> = vec![Vec::new(); n_phys];
        for i in 0..self.entries.len() {
            let id = self.expert_from_flat(i);
            if self.expert_class(id) != ExpertClass::Nvfp4 {
                continue;
            }
            let e = self.entries[i];
            if !e.vram_slot.is_missing() && !e.is_scratch_slot {
                by_layer[id.layer.0 as usize].push((
                    i,
                    id,
                    e.vram_slot.0 as usize,
                    e.vram_pinned,
                    self.value(id),
                ));
            }
        }

        // Rank: keep top-8 per NVFP4 layer first, then highest (pinned, value) globally up to `new_n4`.
        let mut kept_flat = HashSet::with_capacity(new_n4);
        let mut rest: Vec<(usize, ExpertId, usize, bool, f64)> = Vec::new();
        for layer_list in &mut by_layer {
            if layer_list.is_empty() {
                continue;
            }
            layer_list.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| b.4.total_cmp(&a.4)));
            for (rank, &item) in layer_list.iter().enumerate() {
                if rank < 8 && kept_flat.len() < new_n4 {
                    kept_flat.insert(item.0);
                } else {
                    rest.push(item);
                }
            }
        }
        rest.sort_by(|a, b| b.3.cmp(&a.3).then_with(|| b.4.total_cmp(&a.4)));
        for item in rest {
            if kept_flat.len() >= new_n4 {
                break;
            }
            kept_flat.insert(item.0);
        }

        // Partition residents into low_keep, low_evict, tail_keep, tail_evict.
        let mut low_occupied = vec![false; new_n4];
        let mut low_evict: Vec<(ExpertId, usize)> = Vec::new();
        let mut tail_keep: Vec<(usize, ExpertId, usize)> = Vec::new();
        let mut tail_evict: Vec<(ExpertId, usize)> = Vec::new();

        for i in 0..self.entries.len() {
            let id = self.expert_from_flat(i);
            if self.expert_class(id) != ExpertClass::Nvfp4 {
                continue;
            }
            let e = self.entries[i];
            if e.vram_slot.is_missing() || e.is_scratch_slot {
                continue;
            }
            let slot = e.vram_slot.0 as usize;
            let is_keep = kept_flat.contains(&i);
            if slot < new_n4 {
                if is_keep {
                    low_occupied[slot] = true;
                } else {
                    low_evict.push((id, slot));
                }
            } else if is_keep {
                tail_keep.push((i, id, slot));
            } else {
                tail_evict.push((id, slot));
            }
        }

        let free_low_slots: Vec<usize> = low_occupied
            .iter()
            .enumerate()
            .filter_map(|(s, &occ)| (!occ).then_some(s))
            .collect();
        debug_assert!(free_low_slots.len() >= tail_keep.len());

        // Apply evictions in cache metadata.
        for &(id, _old_slot) in low_evict.iter().chain(tail_evict.iter()) {
            let idx = self.flat_index(id);
            let bytes = self.model_cfg.expert_bytes(id.layer.0 as usize);
            self.vram_used_bytes = self.vram_used_bytes.saturating_sub(bytes);
            self.used_vram_slots_nvfp4 = self.used_vram_slots_nvfp4.saturating_sub(1);
            let e = &mut self.entries[idx];
            e.vram_slot = SlotIndex::MISSING;
            e.vram_pinned = false;
            e.vram_pending = false;
            e.is_scratch_slot = false;
            self.gpu_slot_table[idx] = SlotIndex::MISSING.0;
            self.dirty_gpu_indices.insert(idx);
        }

        // Pair tail_keep into vacated low slots.
        let mut d2d_moves = Vec::with_capacity(tail_keep.len());
        for (&dst_slot, &(idx, id, src_slot)) in free_low_slots.iter().zip(tail_keep.iter()) {
            let e = &mut self.entries[idx];
            e.vram_slot = SlotIndex(dst_slot as u32);
            e.vram_pending = false;
            e.is_scratch_slot = false;
            self.gpu_slot_table[idx] = dst_slot as u32;
            self.dirty_gpu_indices.insert(idx);
            d2d_moves.push((id, src_slot, dst_slot));
        }

        // Rebuild exact free-slot list in `[0..new_n4)`.
        self.free_vram_slots_nvfp4.clear();
        for &slot in &free_low_slots[tail_keep.len()..] {
            self.free_vram_slots_nvfp4.push(SlotIndex(slot as u32));
        }
        self.next_vram_slot_nvfp4 = new_n4 as u32;
        self.reconfigure_nvfp4_capacity(new_n4 as u32, ring4 as u32, unified_vram_budget_bytes);

        Nvfp4ShrinkPlan {
            low_evict,
            d2d_moves,
            tail_evict,
        }
    }

    /// Expands NVFP4 capacity in-place to `new_n4` slots (keeping all existing resident slots
    /// untouched) and returns non-VRAM NVFP4 experts ranked RAM-warm first, then by `value(id)` desc.
    pub fn prepare_in_place_nvfp4_grow(
        &mut self,
        new_n4: usize,
        ring4: usize,
        unified_vram_budget_bytes: usize,
    ) -> Vec<ExpertId> {
        self.clear_nvfp4_scratch_ring();
        self.reconfigure_nvfp4_capacity(new_n4 as u32, ring4 as u32, unified_vram_budget_bytes);
        let mut cands: Vec<(bool, f64, ExpertId)> = Vec::new();
        for i in 0..self.entries.len() {
            let id = self.expert_from_flat(i);
            if self.expert_class(id) != ExpertClass::Nvfp4 {
                continue;
            }
            if self.entries[i].vram_slot.is_missing() {
                cands.push((self.is_ram_ready(id), self.value(id), id));
            }
        }
        cands.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| b.1.total_cmp(&a.1)));
        cands.into_iter().map(|(_, _, id)| id).collect()
    }

    pub fn has_free_vram_room_for(&self, id: ExpertId) -> bool {
        let need = self.expert_bytes(id);
        if self.vram_used_bytes + need > self.vram_expert_budget_bytes() {
            return false;
        }
        match self.expert_class(id) {
            ExpertClass::Nvfp4 => self
                .max_vram_slots_nvfp4
                .map_or(true, |cap| self.used_vram_slots_nvfp4 < cap),
            ExpertClass::Mxfp8 => self
                .max_vram_slots_mxfp8
                .map_or(true, |cap| self.used_vram_slots_mxfp8 < cap),
        }
    }

    /// Marks an expert's background Stage 2 NVMe -> RAM read as completed and ready for Stage 1 DMA.
    pub fn mark_ram_ready(&mut self, id: ExpertId) {
        let idx = self.flat_index(id);
        self.entries[idx].ram_in_flight = false;
    }

    /// Returns true if `id` is present in Tier 1 RAM and NOT still in-flight from NVMe.
    pub fn is_ram_ready(&self, id: ExpertId) -> bool {
        let e = self.entries[self.flat_index(id)];
        !e.ram_slot.is_missing() && !e.ram_in_flight
    }

    /// Exports a flat snapshot of live EWMA heat scores for `TidePriors::merge_session_heat`.
    pub fn export_heat_snapshot(&self) -> Vec<f32> {
        self.entries.iter().map(|e| e.heat).collect()
    }

    /// Value of the coldest evictable resident in `id`'s pool, or `None` if `id` fits for free.
    pub fn coldest_resident_value_for(&self, id: ExpertId) -> Option<f64> {
        let cls = self.expert_class(id);
        if !self.class_full(cls) && self.vram_used_bytes + self.expert_bytes(id) <= self.vram_expert_budget_bytes() {
            return None;
        }
        Some(self.eviction_floor(cls).unwrap_or(f64::INFINITY))
    }

    /// Returns true if a sync-rescued miss is hot enough to earn a resident VRAM slot,
    /// or false if it should run transiently in the Scratch Rescue Ring to avoid thrashing.
    pub fn should_promote_instead_of_scratch(&self, id: ExpertId) -> bool {
        // Cold 1-off misses run from the scratch ring instead of thrashing warm residents.
        self.worth_promoting(id)
    }

    /// Stages a cold 1-off sync miss into the transient Scratch Rescue Ring without evicting
    /// any resident VRAM expert. Never overwrites a slot occupied by a `protected` expert (an
    /// expert currently needed by any ongoing request in this layer): returns `None` if every
    /// ring slot is protected so in-use experts are always used before being unloaded.
    pub fn stage_scratch_rescue(&mut self, id: ExpertId) -> Option<TransferOp> {
        let cls = self.expert_class(id);
        let ring_size = match cls {
            ExpertClass::Nvfp4 => self.scratch_ring_nvfp4,
            ExpertClass::Mxfp8 => self.scratch_ring_mxfp8,
        } as usize;
        // Pick the best unprotected slot starting at cursor:
        // tier 0 = empty slot, tier 1 = unprotected & not step_protected, tier 2 = unprotected.
        let pick_slot = |cursor: usize, occupants: &[Option<ExpertId>]| -> Option<usize> {
            let mut best: Option<(usize, u8)> = None;
            for step in 0..ring_size {
                let r = (cursor + step) % ring_size;
                match occupants[r] {
                    None => return Some(r),
                    Some(occ) => {
                        let o_idx = self.flat_index(occ);
                        if self.protected.contains(&o_idx) {
                            continue;
                        }
                        let tier = if self.step_protected.contains(&o_idx) { 2 } else { 1 };
                        if best.map_or(true, |(_, bt)| tier < bt) {
                            best = Some((r, tier));
                            if tier == 1 {
                                break;
                            }
                        }
                    }
                }
            }
            best.map(|(r, _)| r)
        };
        let (base, prev_occupant, ring_idx) = match cls {
            ExpertClass::Nvfp4 => {
                let r = pick_slot(self.scratch_cursor_nvfp4 as usize % ring_size, &self.scratch_occupants_nvfp4)?;
                self.scratch_cursor_nvfp4 = ((r + 1) % ring_size) as u32;
                let prev = self.scratch_occupants_nvfp4[r].replace(id);
                (self.scratch_base_nvfp4, prev, r)
            }
            ExpertClass::Mxfp8 => {
                let r = pick_slot(self.scratch_cursor_mxfp8 as usize % ring_size, &self.scratch_occupants_mxfp8)?;
                self.scratch_cursor_mxfp8 = ((r + 1) % ring_size) as u32;
                let prev = self.scratch_occupants_mxfp8[r].replace(id);
                (self.scratch_base_mxfp8, prev, r)
            }
        };

        // Clear any previous transient occupant of this scratch slot
        if let Some(prev) = prev_occupant {
            let p_idx = self.flat_index(prev);
            if self.entries[p_idx].is_scratch_slot {
                self.entries[p_idx].vram_slot = SlotIndex::MISSING;
                self.entries[p_idx].is_scratch_slot = false;
                self.entries[p_idx].vram_pending = false;
                self.gpu_slot_table[p_idx] = SlotIndex::MISSING.0;
                self.dirty_gpu_indices.insert(p_idx);
            }
        }

        let scratch_slot = SlotIndex(base + ring_idx as u32);

        let idx = self.flat_index(id);
        self.entries[idx].vram_slot = scratch_slot;
        self.entries[idx].is_scratch_slot = true;
        self.entries[idx].vram_pending = true;
        // Protect this newly staged rescue so later rescues in the same layer cannot wrap and overwrite it.
        if !self.protected.contains(&idx) {
            self.protected.push(idx);
        }

        let src_ram = if self.is_ram_ready(id) {
            Some(self.entries[idx].ram_slot)
        } else {
            None
        };
        Some(TransferOp::ScratchRescue {
            expert: id,
            src_ram_slot: src_ram,
            scratch_vram_slot: scratch_slot,
        })
    }

    #[inline]
    pub fn flat_index(&self, id: ExpertId) -> usize {
        (id.layer.0 as usize) * self.model_cfg.n_routed_experts + (id.expert as usize)
    }

    #[inline]
    pub fn expert_from_flat(&self, idx: usize) -> ExpertId {
        let n = self.model_cfg.n_routed_experts;
        ExpertId {
            layer: PhysicalLayerId((idx / n) as u16),
            expert: (idx % n) as u16,
        }
    }

    #[inline]
    pub fn expert_class(&self, id: ExpertId) -> ExpertClass {
        if self.model_cfg.is_mxfp8_layer(id.layer.0 as usize) {
            ExpertClass::Mxfp8
        } else {
            ExpertClass::Nvfp4
        }
    }

    #[inline]
    pub fn expert_bytes(&self, id: ExpertId) -> usize {
        self.model_cfg.expert_bytes(id.layer.0 as usize)
    }

    #[inline]
    pub fn loop_priority_multiplier(&self, id: ExpertId) -> f32 {
        if self.model_cfg.is_loop_core_layer(id.layer.0 as usize) {
            self.model_cfg.loop_passes as f32
        } else {
            1.0
        }
    }

    pub fn vram_expert_budget_bytes(&self) -> usize {
        self.unified_vram_budget_bytes
            .saturating_sub(self.kv_reserved_bytes)
    }

    pub fn vram_used_bytes(&self) -> usize {
        self.vram_used_bytes
    }

    pub fn ram_used_bytes(&self) -> usize {
        self.ram_used_bytes
    }

    pub fn ram_budget_bytes(&self) -> usize {
        self.ram_budget_bytes
    }

    pub fn entry(&self, id: ExpertId) -> ExpertResidency {
        self.entries[self.flat_index(id)]
    }

    pub fn gpu_slot_table(&self) -> &[u32] {
        &self.gpu_slot_table
    }

    /// Returns `(flat_index, new_slot_u32)` updates to patch on the GPU indirection table.
    pub fn take_dirty_gpu_updates(&mut self) -> Vec<(usize, u32)> {
        let mut out = Vec::with_capacity(self.dirty_gpu_indices.len());
        for idx in self.dirty_gpu_indices.drain() {
            out.push((idx, self.gpu_slot_table[idx]));
        }
        out
    }

    pub fn advance_step(&mut self) {
        self.step += 1;
        // Mild global EWMA decay so heat adapts quickly to topic/domain shifts.
        for e in &mut self.entries {
            if e.heat > 1e-6 {
                e.heat *= HEAT_DECAY;
            }
        }
    }

    /// Records one routing observation with the expert's *normalized* share of its token's top-k
    /// (shares of one token's top-k sum to 1). Loop-core experts are touched once per pass, so
    /// their 3x use per token is counted naturally (no extra multiplier).
    pub fn touch_expert(&mut self, id: ExpertId, router_share: f32) {
        let idx = self.flat_index(id);
        self.demand[idx] += router_share;
        self.lane_demand[self.current_lane][idx] += router_share;
        let e = &mut self.entries[idx];
        e.heat += router_share;
        e.last_touch_step = self.step;
    }

    /// Elastic KV <-> Expert Pool: reserves `new_kv_bytes` out of the unified VRAM pool.
    /// Evicts coldest non-pinned outer-layer experts first (zero writeback since read-only!).
    /// Only unpins coldest Loop-Core experts if KV growth demands more than outer-layer VRAM.
    /// Returns the list of evicted experts.
    pub fn set_kv_reserved_bytes(&mut self, new_kv_bytes: usize) -> Vec<ExpertId> {
        self.kv_reserved_bytes = new_kv_bytes.min(self.unified_vram_budget_bytes);
        let budget = self.vram_expert_budget_bytes();
        let mut evicted = Vec::new();
        while self.vram_used_bytes > budget {
            if let Some(victim) = self.pick_vram_victim(false, None) {
                self.evict_from_vram(victim);
                evicted.push(victim);
            } else if let Some(victim) = self.pick_vram_victim(true, None) {
                // Only reached at extreme context (e.g., >327K FP8 KV) where KV eats into Loop Core.
                self.evict_from_vram(victim);
                evicted.push(victim);
            } else {
                break;
            }
        }
        evicted
    }

    fn pick_vram_victim(
        &self,
        allow_pinned: bool,
        prefer_class: Option<ExpertClass>,
    ) -> Option<ExpertId> {
        let mut best_idx: Option<usize> = None;
        let mut best_tier = u8::MAX;
        let mut best_score = f64::INFINITY;

        for (idx, e) in self.entries.iter().enumerate() {
            if e.vram_slot.is_missing() || e.is_scratch_slot || e.vram_pending {
                continue;
            }
            if e.vram_pinned && !allow_pinned {
                continue;
            }
            if self.protected.contains(&idx) {
                continue;
            }
            let id = self.expert_from_flat(idx);
            let tier: u8 = if self.step_protected.contains(&idx) {
                2
            } else if self.used_by_active_lanes(idx) {
                1
            } else {
                0
            };
            // Lower score = colder victim. Loop Core gets natural multiplier protection.
            // Prefer matching slot class ONLY as a tiny tie-breaker (never evict a hot
            // same-class expert over a cold other-class expert!).
            let age = self.step.saturating_sub(e.last_touch_step) as f64;
            let class_tiebreak = match prefer_class {
                Some(cls) if self.expert_class(id) == cls => -1e-9,
                _ => 0.0,
            };
            let score = self.value(id) - (age * 1e-7) + class_tiebreak;
            if tier < best_tier || (tier == best_tier && score < best_score) {
                best_tier = tier;
                best_score = score;
                best_idx = Some(idx);
            }
        }
        best_idx.map(|i| self.expert_from_flat(i))
    }

    fn pick_ram_victim(&self, prefer_class: Option<ExpertClass>) -> Option<ExpertId> {
        let mut best_idx: Option<usize> = None;
        let mut best_score = f64::INFINITY;

        for (idx, e) in self.entries.iter().enumerate() {
            if e.ram_slot.is_missing() || e.ram_in_flight {
                continue;
            }
            let id = self.expert_from_flat(idx);
            // Prefer the copy of an expert that is resident in VRAM (no immediate need for it),
            // and among those the MOST valuable one: it is the last to leave the card. Dropping
            // the copy of a cold resident loses it right before a swap evicts that resident,
            // which then sits on the disk only. Off the card: the coldest expert. Class match
            // only as a tiny tie-breaker.
            let age = self.step.saturating_sub(e.last_touch_step) as f64;
            let class_tiebreak = match prefer_class {
                Some(cls) if self.expert_class(id) == cls => -1e-6,
                _ => 0.0,
            };
            let on_card = !e.vram_slot.is_missing() && !e.is_scratch_slot;
            let score = if on_card { -1.0e9 - self.value(id) } else { self.value(id) - (age * 1e-7) } + class_tiebreak;
            if score < best_score {
                best_score = score;
                best_idx = Some(idx);
            }
        }
        best_idx.map(|i| self.expert_from_flat(i))
    }

    fn evict_from_vram(&mut self, id: ExpertId) -> SlotIndex {
        let idx = self.flat_index(id);
        let slot = self.entries[idx].vram_slot;
        debug_assert!(!slot.is_missing());
        self.entries[idx].vram_slot = SlotIndex::MISSING;
        self.entries[idx].vram_pinned = false;
        self.entries[idx].vram_pending = false;
        self.gpu_slot_table[idx] = SlotIndex::MISSING.0;
        self.dirty_gpu_indices.insert(idx);
        self.vram_used_bytes = self.vram_used_bytes.saturating_sub(self.expert_bytes(id));
        match self.expert_class(id) {
            ExpertClass::Nvfp4 => {
                self.used_vram_slots_nvfp4 = self.used_vram_slots_nvfp4.saturating_sub(1);
                self.free_vram_slots_nvfp4.push(slot);
            }
            ExpertClass::Mxfp8 => {
                self.used_vram_slots_mxfp8 = self.used_vram_slots_mxfp8.saturating_sub(1);
                self.free_vram_slots_mxfp8.push(slot);
            }
        }
        slot
    }

    fn evict_from_ram(&mut self, id: ExpertId) -> SlotIndex {
        let idx = self.flat_index(id);
        let slot = self.entries[idx].ram_slot;
        debug_assert!(!slot.is_missing());
        self.entries[idx].ram_slot = SlotIndex::MISSING;
        self.ram_used_bytes = self.ram_used_bytes.saturating_sub(self.expert_bytes(id));
        match self.expert_class(id) {
            ExpertClass::Nvfp4 => self.free_ram_slots_nvfp4.push(slot),
            ExpertClass::Mxfp8 => self.free_ram_slots_mxfp8.push(slot),
        }
        slot
    }

    /// Releases a previously allocated RAM slot (e.g. if an async pinned D2H could not acquire
    /// pinned backing during a fast VRAM shrink).
    pub fn drop_ram_slot(&mut self, id: ExpertId) {
        let idx = self.flat_index(id);
        if !self.entries[idx].ram_slot.is_missing() {
            self.entries[idx].ram_in_flight = false;
            self.evict_from_ram(id);
        }
    }

    fn alloc_vram_slot(&mut self, cls: ExpertClass) -> SlotIndex {
        let (free, next) = match cls {
            ExpertClass::Nvfp4 => (&mut self.free_vram_slots_nvfp4, &mut self.next_vram_slot_nvfp4),
            ExpertClass::Mxfp8 => (&mut self.free_vram_slots_mxfp8, &mut self.next_vram_slot_mxfp8),
        };
        if let Some(s) = free.pop() {
            s
        } else {
            let s = SlotIndex(*next);
            *next += 1;
            s
        }
    }

    fn alloc_ram_slot(&mut self, cls: ExpertClass) -> SlotIndex {
        let (free, next) = match cls {
            ExpertClass::Nvfp4 => (&mut self.free_ram_slots_nvfp4, &mut self.next_ram_slot_nvfp4),
            ExpertClass::Mxfp8 => (&mut self.free_ram_slots_mxfp8, &mut self.next_ram_slot_mxfp8),
        };
        if let Some(s) = free.pop() {
            s
        } else {
            let s = SlotIndex(*next);
            *next += 1;
            s
        }
    }

    /// Stage 2: Ensures `id` is allocated in Tier 1 Host RAM, evicting cold RAM experts if needed.
    /// When `mark_in_flight` is true, marks the slot pending until the background Stage 2 I/O thread completes.
    pub fn promote_to_ram_with_flag(&mut self, id: ExpertId, mark_in_flight: bool) -> Option<TransferOp> {
        let idx = self.flat_index(id);
        if !self.entries[idx].ram_slot.is_missing() {
            return None;
        }
        let need = self.expert_bytes(id);
        if need > self.ram_budget_bytes {
            return None;
        }
        let mut evicted_last = None;
        while self.ram_used_bytes + need > self.ram_budget_bytes {
            let victim = self
                .pick_ram_victim(Some(self.expert_class(id)))
                .or_else(|| self.pick_ram_victim(None))?;
            self.evict_from_ram(victim);
            evicted_last = Some(victim);
        }

        let slot = self.alloc_ram_slot(self.expert_class(id));
        self.entries[idx].ram_slot = slot;
        self.entries[idx].ram_in_flight = mark_in_flight;
        self.ram_used_bytes += need;

        Some(TransferOp::DiskToRam {
            expert: id,
            ram_slot: slot,
            evicted_from_ram: evicted_last,
        })
    }

    /// True when `id` can get a RAM slot without taking the copy of an expert that is off the
    /// card: enough free RAM, or at least two ready copies of on-card experts to give up (an
    /// MXFP8 slab is nearly twice an NVFP4 one). `pick_ram_victim` takes those copies first.
    pub fn ram_has_room_for(&self, id: ExpertId) -> bool {
        if self.ram_used_bytes + self.expert_bytes(id) <= self.ram_budget_bytes {
            return true;
        }
        self.entries
            .iter()
            .filter(|e| !e.ram_slot.is_missing() && !e.ram_in_flight && !e.vram_slot.is_missing() && !e.is_scratch_slot)
            .take(2)
            .count()
            == 2
    }

    pub fn promote_to_ram(&mut self, id: ExpertId) -> Option<TransferOp> {
        self.promote_to_ram_with_flag(id, false)
    }

    /// Stage 1 (or Direct Stage 2->0): Promotes `id` into Tier 0 VRAM, optionally pinning it.
    ///
    /// The new slot is left `vram_pending` (unpublished) until the executor knows its DMA landed.
    /// With `allow_disk_direct = false` (every path inside the decode loop except sync rescue) an
    /// expert that is not Ready in RAM is NOT promoted (returns `None`, nothing evicted); the caller
    /// should queue an async Disk->RAM read instead of blocking the token loop on NVMe.
    pub fn promote_to_vram(
        &mut self,
        id: ExpertId,
        pin_in_vram: bool,
        allow_disk_direct: bool,
    ) -> Option<TransferOp> {
        let idx = self.flat_index(id);
        if !self.entries[idx].vram_slot.is_missing() && !self.entries[idx].is_scratch_slot {
            if pin_in_vram {
                self.entries[idx].vram_pinned = true;
            }
            return None;
        }
        if !allow_disk_direct && !self.is_ram_ready(id) {
            return None;
        }

        let need = self.expert_bytes(id);
        let budget = self.vram_expert_budget_bytes();
        if need > budget {
            return None;
        }

        let mut evicted_last = None;
        let cls = self.expert_class(id);

        // First ensure physical slot capacity of this expert's pool (must evict same class!)
        while self.class_full(cls) {
            let (v_idx, _) = self.coldest_in_class(cls)?;
            let victim = self.expert_from_flat(v_idx);
            self.evict_from_vram(victim);
            evicted_last = Some(victim);
        }

        // Then ensure unified byte budget (accounting for Elastic KV reservation)
        while self.vram_used_bytes + need > budget {
            let victim = self
                .pick_vram_victim(false, Some(cls))
                .or_else(|| self.pick_vram_victim(false, None))?;
            self.evict_from_vram(victim);
            evicted_last = Some(victim);
        }

        let dst_slot = self.alloc_vram_slot(cls);
        match cls {
            ExpertClass::Nvfp4 => self.used_vram_slots_nvfp4 += 1,
            ExpertClass::Mxfp8 => self.used_vram_slots_mxfp8 += 1,
        }
        // A scratch occupant being promoted: drop its (published) scratch mapping first.
        if self.entries[idx].is_scratch_slot {
            self.clear_scratch_occupant(id);
        }
        self.entries[idx].vram_slot = dst_slot;
        self.entries[idx].is_scratch_slot = false;
        self.entries[idx].vram_pinned = pin_in_vram;
        self.entries[idx].vram_pending = true;
        self.gpu_slot_table[idx] = SlotIndex::MISSING.0;
        self.dirty_gpu_indices.insert(idx);
        self.vram_used_bytes += need;

        let src_ram = self.entries[idx].ram_slot;
        let ram_ready = !src_ram.is_missing() && !self.entries[idx].ram_in_flight;
        let release_ram = pin_in_vram && self.tide_cfg.exclusive_loop_pinning;

        if ram_ready {
            if release_ram {
                self.evict_from_ram(id);
            }
            Some(TransferOp::RamToVram {
                expert: id,
                src_ram_slot: src_ram,
                dst_vram_slot: dst_slot,
                evicted_from_vram: evicted_last,
                release_ram_after_upload: release_ram,
            })
        } else {
            // Not ready in RAM yet: optionally keep a RAM copy unless exclusive pinned.
            let keep_ram_slot = if !release_ram
                && !self.no_ram_copy_on_direct
                && src_ram.is_missing()
                && self.ram_used_bytes + need <= self.ram_budget_bytes
            {
                let rs = self.alloc_ram_slot(self.expert_class(id));
                self.entries[idx].ram_slot = rs;
                self.entries[idx].ram_in_flight = false;
                self.ram_used_bytes += need;
                Some(rs)
            } else {
                None
            };
            Some(TransferOp::DiskToVramDirect {
                expert: id,
                dst_vram_slot: dst_slot,
                also_keep_ram_slot: keep_ram_slot,
                evicted_from_vram: evicted_last,
            })
        }
    }

    /// True if `id` is published in the GPU table (kernels will compute it) — i.e. a real VRAM hit.
    #[inline]
    pub fn is_vram_hit(&self, id: ExpertId) -> bool {
        let e = &self.entries[self.flat_index(id)];
        !e.vram_slot.is_missing() && !e.vram_pending
    }

    /// True if `id` has a VRAM slot whose DMA may still be in flight.
    #[inline]
    pub fn is_vram_pending(&self, id: ExpertId) -> bool {
        let e = &self.entries[self.flat_index(id)];
        !e.vram_slot.is_missing() && e.vram_pending
    }

    /// Publishes a pending expert into the GPU table mirror (its DMA is known complete).
    /// `expected_slot` guards against publishing a slot that was since re-assigned.
    pub fn publish_vram(&mut self, id: ExpertId, expected_slot: SlotIndex) -> bool {
        let idx = self.flat_index(id);
        let e = &mut self.entries[idx];
        if e.vram_pending && e.vram_slot == expected_slot {
            e.vram_pending = false;
            self.gpu_slot_table[idx] = expected_slot.0;
            self.dirty_gpu_indices.insert(idx);
            true
        } else {
            false
        }
    }

    /// Publishes every pending expert (caller guarantees all outstanding DMAs are complete in
    /// compute-stream order, e.g. the compute stream waited on the copy stream's latest event).
    pub fn publish_all_pending(&mut self) -> usize {
        let mut n = 0;
        for idx in 0..self.entries.len() {
            let e = &mut self.entries[idx];
            if e.vram_pending && !e.vram_slot.is_missing() {
                e.vram_pending = false;
                self.gpu_slot_table[idx] = e.vram_slot.0;
                self.dirty_gpu_indices.insert(idx);
                n += 1;
            }
        }
        n
    }

    pub fn has_dirty_gpu_table(&self) -> bool {
        !self.dirty_gpu_indices.is_empty()
    }

    /// Marks experts that must not be evicted until `clear_protected`.
    pub fn set_protected(&mut self, ids: &[ExpertId]) {
        self.protected.clear();
        for &id in ids {
            let idx = self.flat_index(id);
            self.protected.push(idx);
        }
    }

    pub fn clear_protected(&mut self) {
        self.protected.clear();
    }

    fn clear_scratch_occupant(&mut self, id: ExpertId) {
        let occupants = match self.expert_class(id) {
            ExpertClass::Nvfp4 => &mut self.scratch_occupants_nvfp4,
            ExpertClass::Mxfp8 => &mut self.scratch_occupants_mxfp8,
        };
        for o in occupants.iter_mut() {
            if *o == Some(id) {
                *o = None;
            }
        }
    }

    /// Unmaps every transient Scratch Rescue occupant of `cls` (about to be reused by prefill).
    pub fn clear_scratch_ring_class(&mut self, cls: ExpertClass) {
        let occ: Vec<ExpertId> = match cls {
            ExpertClass::Nvfp4 => self.scratch_occupants_nvfp4.iter_mut().filter_map(|o| o.take()).collect(),
            ExpertClass::Mxfp8 => self.scratch_occupants_mxfp8.iter_mut().filter_map(|o| o.take()).collect(),
        };
        for id in occ {
            let idx = self.flat_index(id);
            if self.entries[idx].is_scratch_slot {
                self.entries[idx].vram_slot = SlotIndex::MISSING;
                self.entries[idx].is_scratch_slot = false;
                self.entries[idx].vram_pending = false;
                self.gpu_slot_table[idx] = SlotIndex::MISSING.0;
                self.dirty_gpu_indices.insert(idx);
            }
        }
    }

    /// Unmaps every transient Scratch Rescue occupant (their slots are about to be reused, e.g.
    /// by batched prefill). The caller must upload the table before overwriting the slots.
    pub fn clear_scratch_ring(&mut self) {
        self.clear_scratch_ring_class(ExpertClass::Nvfp4);
        self.clear_scratch_ring_class(ExpertClass::Mxfp8);
    }

    /// First Scratch Rescue slot index and ring size of a class.
    pub fn scratch_ring(&self, cls: ExpertClass) -> (u32, u32) {
        match cls {
            ExpertClass::Nvfp4 => (self.scratch_base_nvfp4, self.scratch_ring_nvfp4),
            ExpertClass::Mxfp8 => (self.scratch_base_mxfp8, self.scratch_ring_mxfp8),
        }
    }

    pub fn count_vram_resident(&self) -> (usize, usize, usize) {
        let (mut prelude, mut loop_core, mut coda) = (0, 0, 0);
        for (idx, e) in self.entries.iter().enumerate() {
            if e.vram_slot.is_missing() || e.is_scratch_slot {
                continue;
            }
            let layer = self.expert_from_flat(idx).layer.0 as usize;
            if layer < self.model_cfg.loop_start_layer {
                prelude += 1;
            } else if layer < self.model_cfg.loop_end_exclusive {
                loop_core += 1;
            } else {
                coda += 1;
            }
        }
        (prelude, loop_core, coda)
    }

    pub fn count_ram_resident(&self) -> usize {
        self.entries.iter().filter(|e| !e.ram_slot.is_missing()).count()
    }

    /// Returns `(disk_only, ram_in_flight, ram_duplicate_of_vram)` expert counts for RAM-tier diagnostics.
    pub fn ram_tier_breakdown(&self) -> (usize, usize, usize) {
        let (mut disk_only, mut in_flight, mut dup) = (0usize, 0usize, 0usize);
        for e in &self.entries {
            let on_card = !e.vram_slot.is_missing() && !e.is_scratch_slot;
            if e.ram_slot.is_missing() {
                if !on_card {
                    disk_only += 1;
                }
            } else if e.ram_in_flight {
                in_flight += 1;
            } else if on_card {
                dup += 1;
            }
        }
        (disk_only, in_flight, dup)
    }

    /// Total payload bytes across all routed experts in the model.
    pub fn total_all_experts_bytes(&self) -> usize {
        let n_exp = self.model_cfg.n_routed_experts;
        let mut total = 0usize;
        for l in 0..self.model_cfg.num_physical_layers {
            total += n_exp * self.model_cfg.expert_bytes(l);
        }
        total
    }

    /// True when the configured Tier-1 RAM budget can hold a permanent shadow copy of every expert.
    #[inline]
    pub fn has_full_ram_budget(&self) -> bool {
        self.ram_budget_bytes >= self.total_all_experts_bytes()
    }

    /// True when every expert in the model is currently resident in VRAM (no paging needed).
    pub fn is_all_vram_resident(&self) -> bool {
        self.entries
            .iter()
            .all(|e| !e.vram_slot.is_missing() && !e.is_scratch_slot && !e.vram_pending)
    }

    /// True when every evictable or off-card expert in the model has a ready (non-in-flight) copy
    /// in Tier-1 RAM (permanently VRAM-pinned experts are never evicted), enabling zero-D2H
    /// In-Place Per-Layer LRU admission directly into unused VRAM slots.
    pub fn is_all_ram_ready(&self) -> bool {
        self.entries
            .iter()
            .all(|e| e.vram_pinned || (!e.ram_slot.is_missing() && !e.ram_in_flight))
    }

    /// Advances and returns the monotonic LRU clock (once per layer dispatch).
    #[inline]
    pub fn advance_lru_clock(&mut self) -> u64 {
        self.lru_clock += 1;
        self.lru_clock
    }

    #[inline]
    pub fn lru_clock(&self) -> u64 {
        self.lru_clock
    }

    /// Updates an expert's LRU timestamp to `tick`.
    #[inline]
    pub fn set_lru_tick(&mut self, id: ExpertId, tick: u64) {
        let idx = self.flat_index(id);
        self.last_lru_tick[idx] = tick;
    }

    /// Reads an expert's current LRU timestamp.
    #[inline]
    pub fn lru_tick_of(&self, id: ExpertId) -> u64 {
        let idx = self.flat_index(id);
        self.last_lru_tick[idx]
    }

    /// Synchronizes LRU clock and timestamps back from the graph-captured doorbell worker.
    pub fn sync_lru_state(&mut self, clock: u64, ticks: &[u64]) {
        if clock > self.lru_clock {
            self.lru_clock = clock;
        }
        let n = self.last_lru_tick.len().min(ticks.len());
        self.last_lru_tick[..n].copy_from_slice(&ticks[..n]);
    }

    /// Collects resident, non-pinned, non-scratch, RAM-backed experts of `layer` that are NOT in
    /// `routed_mask`, sorted oldest-used first for O(1) In-Place Per-Layer LRU eviction.
    pub fn layer_lru_victims(&self, layer: PhysicalLayerId, routed_mask: &[bool]) -> Vec<(u64, ExpertId)> {
        let n_exp = self.model_cfg.n_routed_experts;
        let base = (layer.0 as usize) * n_exp;
        let mut victims = Vec::new();
        for e_id in 0..n_exp {
            if e_id < routed_mask.len() && routed_mask[e_id] {
                continue;
            }
            let idx = base + e_id;
            let e = &self.entries[idx];
            if e.vram_slot.is_missing() || e.is_scratch_slot || e.vram_pending || e.vram_pinned {
                continue;
            }
            if e.ram_slot.is_missing() || e.ram_in_flight {
                continue;
            }
            victims.push((
                self.last_lru_tick[idx],
                ExpertId {
                    layer,
                    expert: e_id as u16,
                },
            ));
        }
        victims.sort_unstable_by_key(|&(ts, _)| ts);
        victims
    }

    /// Fallback cross-layer LRU victims of the same `ExpertClass` (used only when a layer has more
    /// unique misses in a multi-row verify pass than `layer_lru_victims + ring_cap`). Prefers
    /// non-Loop-Core layers first so the 3x-executed Loop Core stays protected, oldest-used first.
    pub fn class_lru_victims_fallback(
        &self,
        cls: ExpertClass,
        exclude_layer: PhysicalLayerId,
        step_start_tick: u64,
    ) -> Vec<(u64, ExpertId)> {
        let n_exp = self.model_cfg.n_routed_experts;
        let mut victims: Vec<(u8, u64, ExpertId)> = Vec::new();
        for l in 0..self.model_cfg.num_physical_layers {
            if l == exclude_layer.0 as usize {
                continue;
            }
            let layer = PhysicalLayerId(l as u16);
            if self.expert_class(ExpertId { layer, expert: 0 }) != cls {
                continue;
            }
            let is_core = self.model_cfg.is_loop_core_layer(l);
            let base = l * n_exp;
            for e_id in 0..n_exp {
                let idx = base + e_id;
                let e = &self.entries[idx];
                if e.vram_slot.is_missing() || e.is_scratch_slot || e.vram_pending || e.vram_pinned {
                    continue;
                }
                if e.ram_slot.is_missing() || e.ram_in_flight {
                    continue;
                }
                let used_this_step = self.last_lru_tick[idx] >= step_start_tick;
                // Tier 0: non-Loop-Core unused this step; Tier 1: Loop-Core unused this step;
                // Tier 2: non-Loop-Core used this step; Tier 3: Loop-Core used this step.
                let tier = (u8::from(used_this_step) << 1) | u8::from(is_core);
                victims.push((
                    tier,
                    self.last_lru_tick[idx],
                    ExpertId {
                        layer,
                        expert: e_id as u16,
                    },
                ));
            }
        }
        victims.sort_unstable_by_key(|&(tier, ts, _)| (tier, ts));
        victims.into_iter().map(|(_, ts, id)| (ts, id)).collect()
    }

    /// Moves `victim`'s resident VRAM slot directly to `admitted` (same `ExpertClass`, zero D2H
    /// eviction because `victim` remains permanently backed in Tier-1 RAM) and publishes `admitted`
    /// in the host mirror of `gpu_slot_table`. Returns the reassigned VRAM slot.
    pub fn in_place_lru_evict_and_admit(&mut self, victim: ExpertId, admitted: ExpertId) -> SlotIndex {
        debug_assert_eq!(self.expert_class(victim), self.expert_class(admitted));
        let v_idx = self.flat_index(victim);
        let a_idx = self.flat_index(admitted);
        let slot = self.entries[v_idx].vram_slot;
        debug_assert!(!slot.is_missing() && !self.entries[v_idx].is_scratch_slot);

        // If `admitted` still occupied a transient scratch slot, release that scratch mapping first.
        if self.entries[a_idx].is_scratch_slot {
            self.clear_scratch_occupant(admitted);
        }

        // Evict victim -> remains in Tier-1 RAM (0 D2H).
        self.entries[v_idx].vram_slot = SlotIndex::MISSING;
        self.entries[v_idx].vram_pinned = false;
        self.entries[v_idx].vram_pending = false;
        self.gpu_slot_table[v_idx] = SlotIndex::MISSING.0;
        self.dirty_gpu_indices.insert(v_idx);

        // Admit missed expert into `slot`.
        self.entries[a_idx].vram_slot = slot;
        self.entries[a_idx].is_scratch_slot = false;
        self.entries[a_idx].vram_pinned = false;
        self.entries[a_idx].vram_pending = false;
        self.gpu_slot_table[a_idx] = slot.0;
        self.dirty_gpu_indices.insert(a_idx);
        self.last_lru_tick[a_idx] = self.lru_clock;
        slot
    }

    /// Clears dirty-table tracking flags for `layer` after its per-layer slice was uploaded to GPU.
    pub fn clear_layer_dirty(&mut self, layer: PhysicalLayerId) {
        let n_exp = self.model_cfg.n_routed_experts;
        let base = (layer.0 as usize) * n_exp;
        for idx in base..base + n_exp {
            self.dirty_gpu_indices.remove(&idx);
        }
    }
}
