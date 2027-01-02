//! Swappable GPU/CPU compute backend trait (HAL).
//!
//! Phase 1 implements this trait in `smalltide-backend-hip` (dynamic `amdhip64_7.dll` + `.hsaco`).
//! Future backends (`smalltide-backend-cuda`, `smalltide-backend-vulkan`) drop in behind this trait
//! without touching model, Tide, or server crates.

use crate::error::Result;
use crate::types::DType;

/// Opaque handle to a device-local buffer (VRAM), supporting zero-cost byte sub-slices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeviceBuf {
    pub id: u64,
    pub offset_bytes: usize,
    pub size_bytes: usize,
}

impl DeviceBuf {
    /// Returns a zero-cost sub-slice view into this device buffer.
    #[inline]
    pub fn slice(self, rel_offset_bytes: usize, size_bytes: usize) -> Self {
        debug_assert!(
            rel_offset_bytes + size_bytes <= self.size_bytes,
            "DeviceBuf::slice out of bounds ({} + {} > {})",
            rel_offset_bytes,
            size_bytes,
            self.size_bytes
        );
        Self {
            id: self.id,
            offset_bytes: self.offset_bytes + rel_offset_bytes,
            size_bytes,
        }
    }
}

/// Opaque handle to a page-locked host staging buffer (pinned RAM).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PinnedBuf {
    pub id: u64,
    pub size_bytes: usize,
}

/// Opaque handle to an execution or transfer stream/queue.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Stream(pub u64);

/// Opaque handle to a GPU synchronization event / timeline checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Event(pub u64);

/// Per-layer scratch for staging a subset of NemoChonk's CPU misses on the GPU.
#[derive(Debug, Clone, Copy)]
pub struct NemoChonkRescue {
    pub route: DeviceBuf,
    pub resident: DeviceBuf,
    pub merged: DeviceBuf,
    pub host_slabs: DeviceBuf,
    pub plan: DeviceBuf,
    pub ring: DeviceBuf,
    pub first_slot: usize,
    pub slab_bytes: usize,
    pub rows: usize,
    pub percent: u32,
}

/// Opaque handle to a captured GPU execution graph (e.g., `hipGraphExec_t` / CUDA Graph).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Graph(pub u64);

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueKind {
    Compute,
    AsyncCopyH2D,
}

#[derive(Debug, Clone)]
pub struct DeviceInfo {
    pub backend_name: &'static str,
    pub device_name: String,
    pub arch_name: String,
    pub total_vram_bytes: usize,
    pub free_vram_bytes: usize,
    pub supports_fp8_wmma: bool,
    pub supports_graphs: bool,
}

/// Parameters for indirect MoE SwiGLU/SiTU execution using the GPU slot indirection table.
#[derive(Debug, Clone, Copy)]
pub struct MoeDispatchParams {
    pub batch_size: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub top_k: usize,
    pub weight_dtype: DType,
    pub expert_stride_bytes: usize,
}

/// Parameters for Split-K FlashDecoding FP8 KV attention (local sliding-window or global 256K).
#[derive(Debug, Clone, Copy)]
pub struct FlashDecodeParams {
    /// Paged KV pool: the sequence's page table (`None`: the cache is the sequence's own).
    pub page_table: Option<DeviceBuf>,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub max_seq: usize,
    pub q_pos: usize,
    pub rel_extent: usize,
    pub is_local: bool,
    pub num_splits: usize,
    pub inv_sqrt_d: f32,
    /// Local layers: attention window when the ring (`max_seq`) is larger; 0 = `max_seq`.
    pub window: usize,
    /// True when V cache is packed Q4_asym32 (64B nibbles + 16B scales per head) instead of FP8.
    pub v_q4: bool,
}

/// Parameters for the multi-row causal prefill attention.
#[derive(Debug, Clone, Copy)]
pub struct PrefillAttnParams {
    /// Paged KV pool: the sequence's page table (`None`: the cache is the sequence's own).
    pub page_table: Option<DeviceBuf>,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    /// KV buffer length (ring size for local layers).
    pub max_seq: usize,
    /// Sliding window (local layers); 0 = global causal attention over `[0, pos]`.
    pub window: usize,
    pub pos0: usize,
    pub rows: usize,
    pub rel_extent: usize,
    pub inv_sqrt_d: f32,
    /// True when V cache is packed Q4_asym32 instead of FP8.
    pub v_q4: bool,
    /// Scratch for the pre-decoded key tiles of a many-row (prefill) pass:
    /// `attn_tile_bytes_per_key` bytes per key and KV head, indexed by ring slot / 16 (local)
    /// or position / 16 (global). `None`: the attention kernel decodes the keys itself (the
    /// same values).
    pub v_tiles: Option<DeviceBuf>,
    /// Rows of a decode / draft-verify pass. They need not round like a chunked prefill of the
    /// same tokens (they never did: such a pass also uses its own projection and MoE kernels),
    /// so the backend may pick the kernel that is fastest for a few rows.
    pub decode_rows: bool,
    /// The relative bias in its factors: the rows' clipped coefficients `[row][head][d_rel]` and
    /// the layer's `rel_proj` `[rel_extent][d_rel]`. A backend that said so with
    /// `prefill_attn_inline_rel` computes the bias from these and gets no `rel_table`.
    pub rel_factors: Option<(DeviceBuf, DeviceBuf)>,
    pub d_rel: usize,
    /// Optional `[rows][n_q_heads * 128]` output-gate logits to fuse `out *= sigmoid(gate)` inside
    /// `attn_prefill_wmma_reduce` (eliminates standalone `gate_attn_sigmoid_mul_f32` launch).
    pub gate_out: Option<DeviceBuf>,
}

/// Expert-grouped MoE launch for prefill (see `moe_grouped`).
#[derive(Debug, Clone, Copy)]
pub struct GroupedMoeParams {
    pub rows: usize,
    pub n_work: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub expert_stride_bytes: usize,
    /// Byte offset of the pair list inside the descriptor buffer.
    pub pairs_offset_bytes: usize,
    /// Format of the layer's expert slabs (`NVFP4` or `MXFP8`).
    pub weight_dtype: DType,
}

/// One output segment of `ComputeBackend::gemv_multi`: `y = W . x` with FP8 E4M3 row-scaled
/// weights (`row_scales = Some`, `is_bf16 = false`), native BF16 weights (`is_bf16 = true`),
/// or F32 weights (`row_scales = None`, `is_bf16 = false`).
#[derive(Debug, Clone, Copy)]
pub struct GemvSegment {
    pub w: DeviceBuf,
    pub row_scales: Option<DeviceBuf>,
    pub x: DeviceBuf,
    pub y: DeviceBuf,
    pub n_rows: usize,
    pub k_cols: usize,
    pub is_bf16: bool,
}

/// One segment of a zero-duplication NVFP4 dense projection (`w [N, K/2]`, `scales [N, K/16]`, `row_outer [N]` f32).
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4GemvSegment {
    pub w: DeviceBuf,
    pub scales: DeviceBuf,
    pub row_outer: DeviceBuf,
    pub x: DeviceBuf,
    pub y: DeviceBuf,
    pub n_rows: usize,
    pub k_cols: usize,
    pub y_stride: usize,
    pub y_bf16: bool,
}

/// One segment of a multi-projection lossless 12-bit BF16 (`pico12 v2`) decode/verify GEMV (`rows = 1..=16`).
/// Supports optional per-row 2-palette rescue (`row_pal_bits`) and fused 16-row-tile CSR outliers.
#[derive(Debug, Clone, Copy)]
pub struct Bf16Pico12Segment {
    pub lo_bytes: DeviceBuf,
    pub hi_nibs: DeviceBuf,
    pub row_pal_bits: Option<DeviceBuf>,
    pub tile_off: Option<DeviceBuf>,
    pub out_rc: Option<DeviceBuf>,
    pub out_val: Option<DeviceBuf>,
    pub n_outliers: usize,
    pub exp_lut0: [u8; 16],
    pub exp_lut1: [u8; 16],
    pub x: DeviceBuf,
    pub y: DeviceBuf,
    pub n_rows: usize,
    pub k_cols: usize,
}

/// Inputs/outputs of the fused decode attention prep (see `ComputeBackend::attn_prep_decode`).
#[derive(Debug, Clone, Copy)]
pub struct AttnPrepParams {
    /// Paged KV pool: the sequence's page table (`None`: the cache is the sequence's own).
    pub page_table: Option<DeviceBuf>,
    pub q: DeviceBuf,
    pub r: DeviceBuf,
    pub k_raw: DeviceBuf,
    pub v_raw: DeviceBuf,
    pub k_dyn: Option<DeviceBuf>,
    pub v_dyn: Option<DeviceBuf>,
    pub sconv_k: DeviceBuf,
    pub sconv_v: DeviceBuf,
    pub k_w: DeviceBuf,
    pub v_w: DeviceBuf,
    pub q_scale: DeviceBuf,
    pub r_scale: DeviceBuf,
    pub rel_proj: DeviceBuf,
    pub rel_table: DeviceBuf,
    pub k_cache: DeviceBuf,
    pub k_scales: DeviceBuf,
    pub v_cache: DeviceBuf,
    pub v_scales: DeviceBuf,
    pub n_q_heads: usize,
    pub n_kv_heads: usize,
    pub max_seq: usize,
    pub slot: usize,
    pub rel_extent: usize,
    pub qk_threshold: f32,
    pub rel_threshold: f32,
    pub tau: f32,
    pub eps: f32,
    /// True to store V in Q4_asym32 (64B nibbles + 16B scales per head) instead of FP8.
    pub v_q4: bool,
}

/// Rows residual / attention-residual mix / RMSNorm (see `ComputeBackend::mix_rows`).
#[derive(Debug, Clone, Copy)]
pub struct MixRowsParams {
    pub cur: DeviceBuf,
    pub add_src: Option<DeviceBuf>,
    pub residual: Option<DeviceBuf>,
    pub blocks: Option<DeviceBuf>,
    pub copy_out: Option<DeviceBuf>,
    pub queries: Option<DeviceBuf>,
    pub mix_out: Option<DeviceBuf>,
    pub norm_w: [Option<DeviceBuf>; 3],
    pub norm_out: Option<DeviceBuf>,
    pub nb: usize,
    pub boundary: bool,
    pub nq: usize,
    pub hidden: usize,
    pub rows: usize,
    pub eps: f32,
    /// Optional fused static causal K=4 short-conv on `add_src`:
    /// `(o_raw, sconv_state, sconv_weight, sconv_hist)`. When set, `smalltide_mix_rows` computes
    /// the K=4 static short-conv directly from `o_raw` + `sconv_state` (writing `sconv_hist`
    /// for unconditional `sconv_rewind`) instead of reading a precomputed `add_src` buffer.
    pub sconv: Option<(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)>,
}

/// Fused decode residual / attention-residual mix / RMSNorm (see `ComputeBackend::fused_mix_decode`).
#[derive(Debug, Clone, Copy)]
pub struct FusedMixParams {
    /// `[H]` current residual stream (read; written when `sconv` is set).
    pub cur: DeviceBuf,
    /// `(x, state [3*H], weight [H*4])`: `cur = (boundary ? 0 : residual) + sconv(x)`.
    pub sconv: Option<(DeviceBuf, DeviceBuf, DeviceBuf)>,
    pub residual: DeviceBuf,
    /// `[max_blocks][H]` block states; on a boundary `blocks[nb] = residual`.
    pub blocks: DeviceBuf,
    pub nb: usize,
    pub boundary: bool,
    /// Optional copy of the (updated) `cur`.
    pub copy_out: Option<DeviceBuf>,
    /// `[nq][H]` mix queries (None = identity mix).
    pub queries: Option<DeviceBuf>,
    pub nq: usize,
    /// `[nq][H]` mix outputs.
    pub mix_out: Option<DeviceBuf>,
    /// RMSNorm weights per query (norm skipped when `norm_w[0]` is None).
    pub norm_w: [Option<DeviceBuf>; 3],
    /// `[nq][H]` normed outputs.
    pub norm_out: DeviceBuf,
    pub hidden: usize,
    pub eps: f32,
}

/// Minimal backend-agnostic compute & async-transfer abstraction.
pub trait ComputeBackend: Send + Sync {
    fn device_info(&self) -> Result<DeviceInfo>;

    /// Returns `(current_usage_bytes, resident_budget_bytes)` from OS/WDDM/sysfs memory accounting,
    /// where `resident_budget_bytes` is the max physical VRAM usable before OS spillover to system
    /// RAM (`None` when unsupported).
    fn resident_vram_info(&self) -> Option<(u64, u64)> {
        None
    }

    // --- Memory management ---
    fn alloc_device(&self, size_bytes: usize) -> Result<DeviceBuf>;
    fn free_device(&self, buf: DeviceBuf) -> Result<()>;

    fn alloc_pinned(&self, size_bytes: usize) -> Result<PinnedBuf>;

    /// Pinned host memory that kernels can read/write directly over PCIe (zero-copy): returns a
    /// `DeviceBuf` view for kernels and the owning `PinnedBuf` for host access. Free the
    /// `PinnedBuf` (the `DeviceBuf` view is released with `free_device`).
    // ---- Virtual-memory paging (paged KV) ----
    /// Mapping granularity in bytes, or `None` when the backend cannot page memory.
    fn vmm_granularity(&self) -> Option<usize> {
        None
    }
    /// Reserves `size` bytes of device address space (nothing behind it until mapped).
    fn vmm_reserve(&self, _size: usize) -> Result<DeviceBuf> {
        Err(crate::SmallTideError::Unsupported("vmm".into()))
    }
    /// Creates a physical allocation of `size` bytes (a multiple of the granularity).
    fn vmm_create(&self, _size: usize) -> Result<u64> {
        Err(crate::SmallTideError::Unsupported("vmm".into()))
    }
    /// Maps physical allocation `handle` (all of it) at `va + offset`, read / write.
    fn vmm_map(&self, _va: DeviceBuf, _offset: usize, _handle: u64) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vmm".into()))
    }
    /// Unmaps `size` bytes at `va + offset`.
    fn vmm_unmap(&self, _va: DeviceBuf, _offset: usize, _size: usize) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vmm".into()))
    }
    /// Releases a physical allocation handle created by `vmm_create` (must be unmapped first).
    fn vmm_release(&self, _handle: u64) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vmm".into()))
    }

    /// GPU-side wait: `stream` stalls until the u32 at `flag` (device view of mapped host memory)
    /// is >= `value`. Unsupported backends return an error.
    fn stream_wait_value_ge(&self, _stream: Stream, _flag: DeviceBuf, _value: u32) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("stream wait value".into()))
    }

    /// Allocates coherent host-mapped memory suitable for CPU<->GPU signals and wait flags.
    fn alloc_host_signal(&self, size_bytes: usize) -> Result<(DeviceBuf, PinnedBuf)> {
        self.alloc_host_mapped(size_bytes)
    }

    /// Copies `n_words` u32 values from `src` to coherent host-mapped `dst[0..n_words]`, flushes
    /// system-scope stores, and publishes `ticket` to `dst[sentinel_idx]`.
    fn rescue_write_route(
        &self,
        _dst: DeviceBuf,
        _src: DeviceBuf,
        _n_words: usize,
        _sentinel_idx: usize,
        _ticket: u32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("rescue_write_route".into()))
    }

    /// Post-wait compute-stream rescue barrier: if `patch_hdr[0] != 0`, invalidates GPU L2
    /// (system-scope acquire) and applies slot-table updates on `stream`.
    #[allow(clippy::too_many_arguments)]
    fn rescue_apply_patch(
        &self,
        _slot_table: DeviceBuf,
        _patch_hdr: DeviceBuf,
        _full_table: DeviceBuf,
        _total_entries: usize,
        _probe: Option<DeviceBuf>,
        _layer_id: usize,
        _ticket: u32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("rescue_apply_patch".into()))
    }

    /// Fused GPU-side spin-wait (`*flag >= ticket`) + compute-stream slot-table patch + GL2
    /// invalidate. Replaces `stream_wait_value_ge` + `rescue_apply_patch` in one kernel launch.
    #[allow(clippy::too_many_arguments)]
    fn rescue_wait_and_patch(
        &self,
        _slot_table: DeviceBuf,
        _flag: DeviceBuf,
        _ticket: u32,
        _patch_hdr: DeviceBuf,
        _full_table: DeviceBuf,
        _total_entries: usize,
        _probe: Option<DeviceBuf>,
        _layer_id: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("rescue_wait_and_patch".into()))
    }

    fn alloc_host_mapped(&self, _size_bytes: usize) -> Result<(DeviceBuf, PinnedBuf)> {
        Err(crate::SmallTideError::Unsupported("host-mapped memory".into()))
    }
    fn free_pinned(&self, buf: PinnedBuf) -> Result<()>;

    /// Obtain a mutable host slice into a pinned staging buffer.
    ///
    /// # Safety
    /// Caller must ensure no in-flight async DMA overlaps the accessed byte range.
    unsafe fn pinned_as_mut_slice(&self, buf: PinnedBuf) -> Result<&mut [u8]>;

    // --- Streams, Async DMA & Synchronization ---
    fn create_stream(&self, kind: QueueKind) -> Result<Stream>;
    fn create_stream_with_priority(&self, kind: QueueKind, _low_priority: bool) -> Result<Stream> {
        self.create_stream(kind)
    }
    fn destroy_stream(&self, stream: Stream) -> Result<()>;

    fn create_event(&self) -> Result<Event>;
    fn destroy_event(&self, event: Event) -> Result<()>;

    fn record_event(&self, event: Event, stream: Stream) -> Result<()>;
    fn stream_wait_event(&self, stream: Stream, event: Event) -> Result<()>;
    fn sync_event(&self, event: Event) -> Result<()>;
    /// Non-blocking: true once all work captured by the last `record_event` has completed.
    fn query_event(&self, event: Event) -> Result<bool>;
    fn sync_stream(&self, stream: Stream) -> Result<()>;

    /// Dev profiling: marks the start of a GPU timeline segment named `label` on `stream`
    /// (the segment ends at the next mark). No-op unless the backend enabled segment timing.
    fn seg_mark(&self, _label: &'static str, _stream: Stream) {}

    /// Non-blocking D2H DMA from device buffer into a pinned host buffer (ordered on `stream`).
    fn memcpy_d2h_async(
        &self,
        dst: PinnedBuf,
        dst_offset: usize,
        src: DeviceBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()>;

    /// Non-blocking device-to-device copy (ordered on `stream`).
    fn memcpy_d2d_async(
        &self,
        dst: DeviceBuf,
        dst_offset: usize,
        src: DeviceBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()>;

    /// Non-blocking H2D DMA from pinned staging slice into device buffer at byte offsets.
    fn memcpy_h2d_async(
        &self,
        dst: DeviceBuf,
        dst_offset: usize,
        src: PinnedBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()>;

    /// Synchronous D2H readback for small metadata (e.g., router Top-K indices/weights, sampled token).
    fn memcpy_d2h_sync(
        &self,
        dst: &mut [u8],
        src: DeviceBuf,
        src_offset: usize,
        stream: Stream,
    ) -> Result<()>;

    // --- Graph Capture (optional fast path; returns Unsupported if unavailable) ---
    fn begin_graph_capture(&self, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("graph capture".into()))
    }
    fn end_graph_capture(&self, _stream: Stream) -> Result<Graph> {
        Err(crate::SmallTideError::Unsupported("graph capture".into()))
    }
    fn launch_graph(&self, _graph: Graph, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("graph capture".into()))
    }
    fn destroy_graph(&self, _graph: Graph) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("graph capture".into()))
    }

    /// Drains host-side launch/sync counters: `(launches, launch_ms, syncs, sync_wait_ms)`.
    /// Default: backend does not count (returns zeros).
    fn take_host_stats(&self) -> (u64, f64, u64, f64) {
        (0, 0.0, 0, 0.0)
    }

    /// Enables/disables per-kernel GPU event timing.
    fn set_kernel_timing(&self, _on: bool) -> Result<()> {
        Ok(())
    }

    /// Drains per-kernel GPU timings as `(kernel_name, launch_count, total_ms)`.
    fn take_kernel_times(&self) -> Vec<(&'static str, u64, f64)> {
        Vec::new()
    }

    /// Enables/disables coarse GPU segment timing.
    fn set_segment_timing(&self, _on: bool) -> Result<()> {
        Ok(())
    }

    /// Drains coarse GPU segment timings as `(label, count, total_ms)`.
    fn take_segment_times(&self) -> Vec<(&'static str, u64, f64)> {
        Vec::new()
    }

    /// Fused FP8 LM-head chunked greedy argmax (no `[rows, vocab]` logits materialization):
    /// writes the winning token id per row into `out_token` and winning logit per row into
    /// `out_val`. `part_val`/`part_idx` are caller scratch of `[rows, ceil(vocab/chunk_cols)]`.
    /// Default: Unsupported (caller falls back to `lm_head` + `argmax_rows_fast`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_lmhead_argmax(
        &self,
        _out_token: DeviceBuf,
        _out_val: DeviceBuf,
        _part_val: DeviceBuf,
        _part_idx: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _rows: usize,
        _vocab: usize,
        _k_cols: usize,
        _chunk_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_lmhead_argmax".into()))
    }

    /// Publishes one layer's routes (`route` = `[rows, 16]` ids + weight bits, `rows <= 8`)
    /// into a mapped coherent ring step slot (device view). Default: Unsupported.
    fn qwen4_publish_route_mapped(
        &self,
        _route: DeviceBuf,
        _mapped_step: DeviceBuf,
        _layer: usize,
        _rows: usize,
        _seq: u64,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_publish_route_mapped".into()))
    }

    /// Publishes final token ids + per-row max logits (`rows <= 8`) into the mapped ring's
    /// final slot. Default: Unsupported.
    fn qwen4_publish_tokens_mapped(
        &self,
        _argmax_ids: DeviceBuf,
        _argmax_vals: DeviceBuf,
        _mapped_final: DeviceBuf,
        _rows: usize,
        _seq: u64,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_publish_tokens_mapped".into()))
    }

    /// Device-side mapped doorbell publish (Basalt-style graph-captured CPU miss ring):
    /// writes routes + missed `(r, k)` pairs + GPU-quantized `Q8Row16` `x_mixed` into mapped
    /// host memory and release-stores `req_seq = step_seq` (or `done_seq` directly if 0 misses).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_doorbell_publish(
        &self,
        _mapped_ring: DeviceBuf,
        _route: DeviceBuf,
        _slot_table: DeviceBuf,
        _x_mixed: DeviceBuf,
        _d_mc_vram: Option<DeviceBuf>,
        _layer: usize,
        _rows: usize,
        _hidden: usize,
        _step_seq: u64,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_doorbell_publish".into()))
    }

    /// Device-side mapped doorbell wait + scatter: spins coherently until CPU writes
    /// `done_seq >= step_seq` (0 ns exit on 0 misses) and scatters computed 8 KB rows into `moe_tmp`.
    /// When `d_mc_vram` is provided (mirrored from `qwen4_router_doorbell_group_256` at `desc+4092`),
    /// zero-miss layers exit immediately from L2/VRAM with ZERO PCIe reads.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_doorbell_wait_scatter(
        &self,
        _moe_tmp: DeviceBuf,
        _mapped_ring: DeviceBuf,
        _d_mc_vram: Option<DeviceBuf>,
        _layer: usize,
        _hidden: usize,
        _step_seq: u64,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_doorbell_wait_scatter".into()))
    }

    /// Fused 256-expert `router_softmax_topk8` + `doorbell_publish` + `moe_group_rows_256` + `x->x16`
    /// in ONE 256-thread launch for `rows <= 8`. Rings the mapped CPU doorbell BEFORE `work`/`pairs`
    /// and `x->x16` writes, and mirrors `miss_count` to `desc + 4092` for zero-PCIe `wait_scatter`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_router_doorbell_group_256(
        &self,
        _desc: DeviceBuf,
        _route: DeviceBuf,
        _router_logits: DeviceBuf,
        _slot_table: DeviceBuf,
        _xscratch: DeviceBuf,
        _x: DeviceBuf,
        _mapped_ring: DeviceBuf,
        _num_experts: usize,
        _rows: usize,
        _hidden: usize,
        _norm_topk_prob: bool,
        _skip_x16: bool,
        _layer: usize,
        _step_seq: u64,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_router_doorbell_group_256".into()))
    }

    /// Dispatches ONLY `moe_w13_grouped_wmma2` + `moe_w2_grouped_wmma2` using pre-built `desc` and
    /// `xscratch` (populated by `qwen4_router_doorbell_group_256`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_moe_dispatch_grouped_256(
        &self,
        _mid: DeviceBuf,
        _tmp: DeviceBuf,
        _xscratch: DeviceBuf,
        _pool: DeviceBuf,
        _desc: DeviceBuf,
        _rows: usize,
        _params: MoeDispatchParams,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_moe_dispatch_grouped_256".into()))
    }

    // --- Core Neural Ops ---
    fn rms_norm(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()>;

    /// Linear projection `out = x @ weight^T` supporting BF16, FP8E4M3, MXFP8, NVFP4 weights.
    #[allow(clippy::too_many_arguments)]
    fn matmul(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        weight_dtype: DType,
        m: usize,
        n: usize,
        k: usize,
        stream: Stream,
    ) -> Result<()>;

    /// FP8 E4M3FN row-scaled GEMV: `out[n] = (W_fp8[n, :] · x) * row_scales[n]`.
    #[allow(clippy::too_many_arguments)]
    fn gemv_fp8(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()>;

    /// F32 GEMV for small high-precision projections (`attn_sink`, `k/v_sconv_dyn_proj`).
    #[allow(clippy::too_many_arguments)]
    fn gemv_f32(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        w_f32: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()>;

    /// Execute active MoE experts residing in `expert_pool` via GPU `slot_table` indirection.
    #[allow(clippy::too_many_arguments)]
    fn moe_swiglu_indirect(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        expert_pool: DeviceBuf,
        slot_table: DeviceBuf,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()>;

    /// Zero-allocation indirect MoE using caller-owned `mid_scratch` (`[top_k * intermediate_size * 4]`).
    #[allow(clippy::too_many_arguments)]
    fn moe_swiglu_indirect_with_scratch(
        &self,
        out: DeviceBuf,
        mid_scratch: DeviceBuf,
        x: DeviceBuf,
        expert_pool: DeviceBuf,
        slot_table: DeviceBuf,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()>;

    /// Sigmoid + bias-aided Top-8 MoE router.
    #[allow(clippy::too_many_arguments)]
    fn router_topk8(
        &self,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        x: DeviceBuf,
        gate_w: DeviceBuf,
        gate_b: Option<DeviceBuf>,
        hidden_size: usize,
        route_scale: f32,
        stream: Stream,
    ) -> Result<()>;

    /// Inkling-2-Mini causal short convolution (`k=4`) with residual + optional dynamic taps.
    #[allow(clippy::too_many_arguments)]
    fn sconv_k4_decode(
        &self,
        out: DeviceBuf,
        state: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        dyn_taps: Option<DeviceBuf>,
        dim: usize,
        head_dim: usize,
        stream: Stream,
    ) -> Result<()>;

    /// Per-head L2 clipping after optional per-channel scale `[n_heads, head_dim]`.
    #[allow(clippy::too_many_arguments)]
    fn head_l2_clip(
        &self,
        x: DeviceBuf,
        scale: Option<DeviceBuf>,
        n_heads: usize,
        head_dim: usize,
        threshold: f32,
        stream: Stream,
    ) -> Result<()>;

    /// Parameter-free per-head Value RMSNorm (`use_value_norm_no_gamma = true`).
    fn value_norm_no_gamma(
        &self,
        v: DeviceBuf,
        n_kv_heads: usize,
        head_dim: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()>;

    /// Relative position bias table: `table[qh, dist] = dot(r[qh], rel_proj[dist])`.
    #[allow(clippy::too_many_arguments)]
    fn rel_table(
        &self,
        table: DeviceBuf,
        r: DeviceBuf,
        rel_proj: DeviceBuf,
        n_heads: usize,
        rel_extent: usize,
        stream: Stream,
    ) -> Result<()>;

    /// Write one token's K/V into FP8 KV cache at `slot_pos`.
    #[allow(clippy::too_many_arguments)]
    fn kv_store_fp8_decode(
        &self,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        n_kv_heads: usize,
        max_seq: usize,
        head_dim: usize,
        slot_pos: usize,
        stream: Stream,
    ) -> Result<()>;

    /// Split-K FlashDecoding FP8 KV attention + reduce with relative bias table & sink logits.
    #[allow(clippy::too_many_arguments)]
    fn flash_decode_fp8(
        &self,
        out: DeviceBuf,
        partial_out: DeviceBuf,
        partial_m: DeviceBuf,
        partial_l: DeviceBuf,
        q: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        rel_table: Option<DeviceBuf>,
        sink_logit: Option<DeviceBuf>,
        params: FlashDecodeParams,
        stream: Stream,
    ) -> Result<()>;

    /// `out[i] = attn[i] * sigmoid(gate[i])`.
    fn gate_attn_sigmoid_mul(
        &self,
        out: DeviceBuf,
        attn: DeviceBuf,
        gate: DeviceBuf,
        n: usize,
        stream: Stream,
    ) -> Result<()>;

    /// Multi-query Attention Residuals mix over `[blocks[0..num_blocks], cur]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_res_mix(
        &self,
        out: DeviceBuf,
        blocks: Option<DeviceBuf>,
        cur: DeviceBuf,
        queries: DeviceBuf,
        num_blocks: usize,
        num_queries: usize,
        hidden: usize,
        eps: f32,
        normalize_values: bool,
        stream: Stream,
    ) -> Result<()>;

    /// Loop controller prep: `out[0..H] = rmsnorm(cur)`, `out[H..2H] = rmsnorm(msg)`.
    #[allow(clippy::too_many_arguments)]
    fn loop_control_prep(
        &self,
        out: DeviceBuf,
        cur: DeviceBuf,
        msg: DeviceBuf,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()>;

    /// Loop controller apply: `out = (1 - tanh(forget)) * cur + tanh(gain) * msg`.
    #[allow(clippy::too_many_arguments)]
    fn loop_control_apply(
        &self,
        out: DeviceBuf,
        cur: DeviceBuf,
        msg: DeviceBuf,
        gain_raw: DeviceBuf,
        forget_raw: DeviceBuf,
        n: usize,
        stream: Stream,
    ) -> Result<()>;

    fn vec_add(
        &self,
        out: DeviceBuf,
        a: DeviceBuf,
        b: DeviceBuf,
        n: usize,
        stream: Stream,
    ) -> Result<()>;

    fn vec_scale(&self, x: DeviceBuf, alpha: f32, n: usize, stream: Stream) -> Result<()>;

    fn vec_copy(&self, dst: DeviceBuf, src: DeviceBuf, n: usize, stream: Stream) -> Result<()>;

    fn zero_f32(&self, dst: DeviceBuf, n: usize, stream: Stream) -> Result<()>;

    fn final_logit_softcap(
        &self,
        logits: DeviceBuf,
        vocab_size: usize,
        cap: f32,
        stream: Stream,
    ) -> Result<()>;

    /// Parallel partial argmax (64 blocks -> 64 `(val, idx)` pairs in `out_vals`, `out_idx`).
    fn argmax_partial_f32(
        &self,
        out_vals: DeviceBuf,
        out_idx: DeviceBuf,
        x: DeviceBuf,
        n: usize,
        stream: Stream,
    ) -> Result<()>;

    // --- Rows-batched ops (chunked prefill; M = `rows`) ---

    /// `y[m, n] = (W_fp8[n, :] . x[m, :]) * row_scales[n]` for `rows` rows.
    #[allow(clippy::too_many_arguments)]
    /// `gemm_fp8_rows` for batched decode (<= 8 rows): a bandwidth-bound GEMV over all rows.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_rows_decode(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf,
        rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()>;

    fn gemm_fp8_rows(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf,
        rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()>;

    /// `out[n] = W_bf16[n, :] . x` (single-row decode / unembed with native BF16 weights).
    fn gemv_bf16(&self, _out: DeviceBuf, _x: DeviceBuf, _w_bf16: DeviceBuf,
        _n_rows: usize, _k_cols: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("gemv_bf16".into()))
    }

    /// `y[m, n] = W_bf16[n, :] . x[m, :]` (decode, verify, or prefill with native BF16 weights).
    fn gemm_bf16_rows(&self, _y: DeviceBuf, _x: DeviceBuf, _w_bf16: DeviceBuf,
        _rows: usize, _n_rows: usize, _k_cols: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("gemm_bf16_rows".into()))
    }

    /// `y[m, n] = W_f32[n, :] . x[m, :]`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_f32_rows(&self, y: DeviceBuf, x: DeviceBuf, w: DeviceBuf, rows: usize, n_rows: usize,
        k_cols: usize, stream: Stream) -> Result<()>;

    /// Attention-residual mix for `rows` rows: blocks `[nb][M][H]`, cur `[M][H]`, out `[nq][M][H]`.
    #[allow(clippy::too_many_arguments)]
    fn attn_res_mix_rows(&self, out: DeviceBuf, blocks: Option<DeviceBuf>, cur: DeviceBuf,
        queries: DeviceBuf, num_blocks: usize, num_queries: usize, hidden: usize, eps: f32,
        rows: usize, stream: Stream) -> Result<()>;

    /// Per-head L2 clip over `total_heads` (rows x heads_per_row) with optional scale and tau.
    #[allow(clippy::too_many_arguments)]
    fn head_l2_clip_rows(&self, x: DeviceBuf, scale: Option<DeviceBuf>, total_heads: usize,
        head_dim: usize, heads_per_row: usize, threshold: f32, tau: Option<(usize, f32, f32)>,
        stream: Stream) -> Result<()>;

    /// `sconv_k4_rows` that also writes `hist` = `[3 + rows][dim]` (old state, then the inputs).
    #[allow(clippy::too_many_arguments)]
    fn sconv_k4_rows_hist(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf,
        dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize,
        hist: Option<DeviceBuf>, stream: Stream) -> Result<()>;

    /// Rewinds short-conv states from their histories: `entries` = device `[n][4]` u64 (hist, state,
    /// dim, 0); every state becomes the history rows `keep..keep+3`.
    fn sconv_rewind(&self, entries: DeviceBuf, n: usize, max_dim: usize, keep: usize, stream: Stream) -> Result<()>;

    /// Grouped (WMMA) MoE for <= 8 decode / verify rows with the expert grouping built on the GPU:
    /// `desc` receives the plan (work at 0, pairs at 1024 bytes); `tmp` gets unweighted outputs
    /// (`moe_post_rows` / `moe_decode_post` apply weights + renorm). `xscratch` (>= rows * H f32) is
    /// clobbered (f16 activations).
    #[allow(clippy::too_many_arguments)]
    fn moe_rows_grouped(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf,
        slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, params: MoeDispatchParams,
        stream: Stream) -> Result<()>;

    /// Fused `router_topk8_rows` + `moe_rows_grouped` for fully-resident layers (no host rescue
    /// check between routing and MoE): defaults to calling the two separately.
    #[allow(clippy::too_many_arguments)]
    fn router_topk8_and_moe_rows_grouped(
        &self,
        route: DeviceBuf,
        logits: DeviceBuf,
        bias: Option<DeviceBuf>,
        route_scale: f32,
        row_stride_words: usize,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        x: DeviceBuf,
        xscratch: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        self.router_topk8_rows(route, logits, bias, route_scale, rows, row_stride_words, stream)?;
        self.moe_rows_grouped(mid, tmp, x, xscratch, route, slot_table, pool, desc, rows, params, stream)
    }

    /// Graph-captured mapped-doorbell Pass 1 for Inkling-2-Mini (`rows <= 8`, 128 experts):
    /// computes top-8 routing + `x -> x16` + Pass-1 VRAM-hit grouping, rings host-mapped doorbell
    /// ONLY when `miss_count > 0` (zero PCIe traffic when all routed experts hit VRAM), and
    /// immediately runs Pass-1 VRAM-hit MoE overlapped with background pinned DMA.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_router_doorbell_and_moe_pass1(
        &self,
        _route: DeviceBuf,
        _logits: DeviceBuf,
        _bias: Option<DeviceBuf>,
        _route_scale: f32,
        _row_stride_words: usize,
        _mid: DeviceBuf,
        _tmp: DeviceBuf,
        _x: DeviceBuf,
        _xscratch: DeviceBuf,
        _slot_table: DeviceBuf,
        _pool: DeviceBuf,
        _desc: DeviceBuf,
        _rows: usize,
        _params: MoeDispatchParams,
        _doorbell: DeviceBuf,
        _d_mc_vram: DeviceBuf,
        _d_seq_vram: DeviceBuf,
        _logical_layer: usize,
        _phys_layer: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("inkling2_router_doorbell_and_moe_pass1".into()))
    }

    /// Graph-captured mapped-doorbell Pass 2 for Inkling-2-Mini (`rows <= 8`, 128 experts):
    /// zero-PCIe fast-skip when `d_mc_vram[il] == 0`; otherwise waits for `ack_seq`, patches
    /// `full_slot_table` + `merged_st`, builds Pass-2 work items, and runs Pass-2 GPU MoE.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_doorbell_wait_and_moe_pass2(
        &self,
        _route: DeviceBuf,
        _mid: DeviceBuf,
        _tmp: DeviceBuf,
        _xscratch: DeviceBuf,
        _full_slot_table: DeviceBuf,
        _merged_st: DeviceBuf,
        _pool: DeviceBuf,
        _desc2: DeviceBuf,
        _rows: usize,
        _params: MoeDispatchParams,
        _doorbell: DeviceBuf,
        _d_mc_vram: DeviceBuf,
        _d_seq_vram: DeviceBuf,
        _logical_layer: usize,
        _phys_layer: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("inkling2_doorbell_wait_and_moe_pass2".into()))
    }

    /// `out[r] = sum_k w_rk * renorm_r * tmp[r*8+k]` for `rows` rows (no conv / residual).
    fn moe_post_rows(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf,
        rows: usize, hidden: usize, stream: Stream) -> Result<()>;

    /// Verify MoE epilogue: per row renormalized expert sum, MLP short conv row by row (+ history),
    /// residual `cur = ffn_inp + conv(sum)`.
    #[allow(clippy::too_many_arguments)]
    fn moe_post_sconv_rows(&self, cur: DeviceBuf, ffn_inp: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf,
        state: DeviceBuf, weight: DeviceBuf, hist: Option<DeviceBuf>, hidden: usize, rows: usize, stream: Stream) -> Result<()>;

    /// Rows (<= 8, one sequence or lanes) version of `fused_mix_decode` without the short conv:
    /// residual add / block boundary, copy, attention-residual mix, per-query RMSNorm.
    fn mix_rows(&self, p: MixRowsParams, stream: Stream) -> Result<()>;

    /// Loop-controller prep for up to 4 items `(out, cur, msg)` over the same `rows`.
    fn ctrl_prep_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf)], hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()>;
    /// Loop-controller apply for up to 4 items `(out, cur, msg, gain, forget, norm)` (`norm`:
    /// optional `(weight, norm_out)` RMSNorm of the result) over the same `rows`.
    #[allow(clippy::type_complexity)]
    fn ctrl_apply_norm_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<(DeviceBuf, DeviceBuf)>)],
        hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()>;

    /// `out` (f16) = `x` (f32) over `n` elements.
    fn f32_to_f16(&self, out: DeviceBuf, x: DeviceBuf, n: usize, stream: Stream) -> Result<()>;

    // ---- Vision tower (f32 activations, BF16 weights) ----
    /// `y[m][n]` (f32) = `x[m][k]` (f32, rounded to bf16) . `w[n][k]`^T (bf16); `k` a multiple of 32.
    #[allow(clippy::too_many_arguments)]
    fn vit_gemm_bf16(&self, _y: DeviceBuf, _x: DeviceBuf, _w: DeviceBuf, _m: usize, _n: usize, _k: usize,
        _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }
    /// A Linear's epilogue over `[m][n]`: `+ bias`, GELU when `gelu` (erf), `* gamma`, `+ residual`.
    #[allow(clippy::too_many_arguments)]
    fn vit_epilogue(&self, out: DeviceBuf, y: DeviceBuf, bias: Option<DeviceBuf>, gamma: Option<DeviceBuf>,
        residual: Option<DeviceBuf>, m: usize, n: usize, gelu: bool, stream: Stream) -> Result<()> {
        self.vit_epilogue_mode(out, y, bias, gamma, residual, m, n, if gelu { 1 } else { 0 }, stream)
    }
    /// Generalized ViT epilogue (`gelu_mode`: `0 = none`, `1 = gelu_erf`, `2 = gelu_pytorch_tanh`).
    #[allow(clippy::too_many_arguments)]
    fn vit_epilogue_mode(&self, _out: DeviceBuf, _y: DeviceBuf, _bias: Option<DeviceBuf>, _gamma: Option<DeviceBuf>,
        _residual: Option<DeviceBuf>, _m: usize, _n: usize, _gelu_mode: u32, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }
    /// LayerNorm over `rows` rows of `n` (weight / bias bf16 `[n]`). `out` may be `x`.
    #[allow(clippy::too_many_arguments)]
    fn vit_ln(&self, _out: DeviceBuf, _x: DeviceBuf, _w: DeviceBuf, _b: DeviceBuf, _rows: usize, _n: usize, _eps: f32,
        _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }
    /// Axial 2D RoPE on q and k of `qkv [rows][3][heads][64]` in place; `cs` / `sn` f32 `[rows][32]`.
    fn vit_rope(&self, _qkv: DeviceBuf, _rows: usize, _heads: usize, _cs: DeviceBuf, _sn: DeviceBuf,
        _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }
    /// NeoX half-split 2D RoPE on q and k of `qkv [rows][3][heads][head_dim]`; `cs` / `sn` f32 `[rows][head_dim/2]`.
    #[allow(clippy::too_many_arguments)]
    fn vit_rope_neox(&self, _qkv: DeviceBuf, _rows: usize, _heads: usize, _head_dim: usize,
        _cs: DeviceBuf, _sn: DeviceBuf, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }
    /// Full attention over `rows`: `qkv [rows][3][heads][64]` -> `out [rows][heads][64]`.
    fn vit_attn(&self, _out: DeviceBuf, _qkv: DeviceBuf, _rows: usize, _heads: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }
    /// Full attention over `rows` for `head_dim = 72`: `qkv [rows][3][heads][72]` -> `out [rows][heads][72]`.
    fn vit_attn_hd72(&self, _out: DeviceBuf, _qkv: DeviceBuf, _rows: usize, _heads: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }
    /// RMSNorm (no bias) over `rows` rows of `n`: f32 in / out, weight bf16 `[n]`. `out` may be `x`.
    #[allow(clippy::too_many_arguments)]
    fn vit_rms(&self, _out: DeviceBuf, _x: DeviceBuf, _w: DeviceBuf, _rows: usize, _n: usize, _eps: f32,
        _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }
    /// Interleaved-pair (complex) 2D RoPE on q and k of `qkv [rows][3][heads][head_dim]` in place
    /// (pair `j` = dims `2j, 2j+1`); `cs` / `sn` f32 `[rows][head_dim/2]`.
    #[allow(clippy::too_many_arguments)]
    fn vit_rope_il(&self, _qkv: DeviceBuf, _rows: usize, _heads: usize, _head_dim: usize,
        _cs: DeviceBuf, _sn: DeviceBuf, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }
    /// Full attention over `rows` for `head_dim = 128`: `qkv [rows][3][heads][128]` -> `out [rows][heads][128]`.
    fn vit_attn_hd128(&self, _out: DeviceBuf, _qkv: DeviceBuf, _rows: usize, _heads: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("vision".into()))
    }

    // ---- DSpark drafter ----
    /// `out[r] = RMSNorm(sum_t alpha[t] * taps[t][r]) * w` over `rows`; taps `[4][tap_stride][d]`.
    #[allow(clippy::too_many_arguments)]
    fn dspark_mix_rms(&self, out: DeviceBuf, taps: DeviceBuf, tap_stride: usize, alpha: [f32; 4], w: DeviceBuf,
        rows: usize, d: usize, eps: f32, stream: Stream) -> Result<()>;
    /// Per-head RMSNorm (w `[128]`) + neox RoPE at positions `pos0 + row`, in place on `[rows][nh][128]`.
    #[allow(clippy::too_many_arguments)]
    fn dspark_head_norm_rope(&self, x: DeviceBuf, w: DeviceBuf, nh: usize, rows: usize, pos0: usize, theta: f32,
        eps: f32, stream: Stream) -> Result<()>;
    /// f16 context K/V store of `rows` rows at positions `pos0..` (`ring` = 0: linear).
    #[allow(clippy::too_many_arguments)]
    fn dspark_ctx_store(&self, kc: DeviceBuf, vc: DeviceBuf, k: DeviceBuf, v: DeviceBuf, pos0: usize, rows: usize,
        ring: usize, dim: usize, stream: Stream) -> Result<()>;
    /// Drafter attention of `rows` query rows over context `[lo, p)` plus `nblk` block keys.
    #[allow(clippy::too_many_arguments)]
    fn dspark_attn(&self, out: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, vc: DeviceBuf,
        rows: usize, p: usize, lo: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32,
        stream: Stream) -> Result<()>;
    /// `out = silu(g) * u` over `n` elements.
    fn silu_mul(&self, out: DeviceBuf, g: DeviceBuf, u: DeviceBuf, n: usize, stream: Stream) -> Result<()>;
    /// One Markov-head step: z assembly, rnn GEMV, cell, folded logits + argmax into `drafts[step]`.
    #[allow(clippy::too_many_arguments)]
    fn dspark_markov_step(&self, z: DeviceBuf, raw: DeviceBuf, state: DeviceBuf, latent: DeviceBuf, w1: DeviceBuf,
        drafts: DeviceBuf, step: usize, anchor: u32, h: DeviceBuf, frnn: DeviceBuf, rnn_w: DeviceBuf, rnn_b: DeviceBuf,
        base: DeviceBuf, fold_b: DeviceBuf, fold16: DeviceBuf, pmax: DeviceBuf, pidx: DeviceBuf, r: usize, d: usize,
        v: usize, cap: f32, stream: Stream) -> Result<()>;

    /// Quantizes `[r][v]` f32 fold matrix -> `[r][v_pad]` FP8 E4M3FN + `[r]` f32 row scales.
    #[allow(clippy::too_many_arguments)]
    fn dspark_quant_fold_fp8(&self, _dst: DeviceBuf, _scales: DeviceBuf, _src: DeviceBuf,
        _r: usize, _v: usize, _v_pad: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dspark_quant_fold_fp8".into()))
    }

    /// Optimized Markov step: fused RNN step (f16 W_dyn + precomputed frnn_proj & hb_proj) +
    /// vectorized FP8 fold matvec + top-2 argmax into `drafts[step]` and `margins[step]`.
    #[allow(clippy::too_many_arguments)]
    fn dspark_markov_step_fast(&self, _state: DeviceBuf, _latent: DeviceBuf, _w1: DeviceBuf,
        _drafts: DeviceBuf, _margins: DeviceBuf, _step: usize, _anchor: u32, _w_dyn: DeviceBuf,
        _frnn_proj: DeviceBuf, _hb_proj: DeviceBuf, _rnn_b: DeviceBuf, _base: DeviceBuf,
        _fold_b: DeviceBuf, _fold_fp8: DeviceBuf, _fold_scales: DeviceBuf,
        _pmax: DeviceBuf, _pidx: DeviceBuf, _pmax2: DeviceBuf,
        _r: usize, _v: usize, _v_pad: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dspark_markov_step_fast".into()))
    }

    /// Parallel 2-pass greedy argmax of `rows` rows of `n` f32: `out[r]` u32 (`scratch` holds
    /// `rows * 16` f32 values + `rows * 16` u32 indices).
    fn argmax_rows_fast(&self, out: DeviceBuf, scratch: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> {
        let _ = scratch;
        self.argmax_rows(out, x, rows, n, stream)
    }

    /// Split-K WMMA causal attention for low-row speculative verify (`rows <= 8`). Falls back to
    /// `attn_prefill_fp8` when key count is short or backend lacks Split-K.
    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_fp8_split(&self, out: DeviceBuf, _part_o: DeviceBuf, _part_m: DeviceBuf, _part_l: DeviceBuf,
        q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf,
        rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>, params: PrefillAttnParams, stream: Stream) -> Result<()> {
        self.attn_prefill_fp8(out, q, k_cache, k_scales, v_cache, v_scales, rel_table, sinks, params, stream)?;
        if let Some(g) = params.gate_out {
            self.gate_attn_sigmoid_mul(out, out, g, params.rows * params.n_q_heads * 128, stream)?;
        }
        Ok(())
    }

    /// FP8/K8V4 context K/V store of `rows` rows at positions `pos0..` (`ring` = 0: linear;
    /// `page_table`: the sequence's pages when the cache is the shared paged KV pool).
    #[allow(clippy::too_many_arguments)]
    fn dspark_ctx_store_fp8(&self, _kc: DeviceBuf, _ks: DeviceBuf, _vc: DeviceBuf, _vs: DeviceBuf,
        _k: DeviceBuf, _v: DeviceBuf, _pos0: usize, _rows: usize, _ring: usize, _nkv: usize,
        _v_q4: bool, _page_table: Option<DeviceBuf>, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dspark_ctx_store_fp8".into()))
    }

    /// Grouped Split-K FP8/K8V4 drafter attention (`rows == nblk == 8`, `nh == 3 * nkv`).
    #[allow(clippy::too_many_arguments)]
    fn dspark_attn_fp8(&self, _out: DeviceBuf, _part_o: DeviceBuf, _part_m: DeviceBuf, _part_l: DeviceBuf,
        _q: DeviceBuf, _kb: DeviceBuf, _vb: DeviceBuf, _kc: DeviceBuf, _ks: DeviceBuf,
        _vc: DeviceBuf, _vs: DeviceBuf, _rows: usize, _p: usize, _lo: usize, _ring: usize,
        _nh: usize, _nkv: usize, _nblk: usize, _scale: f32, _v_q4: bool, _page_table: Option<DeviceBuf>, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dspark_attn_fp8".into()))
    }

    /// Fused drafter block input prep (`res[0]=rmsnorm(anchor_in, embed_norm)`, `res[1..8]=mask_embed`, `xn=rmsnorm(res, in_ln)`).
    #[allow(clippy::too_many_arguments)]
    fn dspark_embed_prep(&self, _res: DeviceBuf, _xn: DeviceBuf, _anchor_in: DeviceBuf,
        _embed_norm: DeviceBuf, _mask_embed: DeviceBuf, _in_ln: DeviceBuf, _d: usize, _eps: f32,
        _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dspark_embed_prep".into()))
    }

    /// Fused `res += tmp; xn = RMSNorm(res, w)` over `rows` rows.
    #[allow(clippy::too_many_arguments)]
    fn add_rmsnorm_rows(&self, _res: DeviceBuf, _xn: DeviceBuf, _tmp: DeviceBuf, _w: DeviceBuf,
        _rows: usize, _d: usize, _eps: f32, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("add_rmsnorm_rows".into()))
    }

    /// Fused Q + K per-head RMSNorm + neox RoPE in one launch.
    #[allow(clippy::too_many_arguments)]
    fn dspark_qk_norm_rope(&self, _q: DeviceBuf, _k: DeviceBuf, _qw: DeviceBuf, _kw: DeviceBuf,
        _hq: usize, _hk: usize, _rows: usize, _pos0: usize, _theta: f32, _eps: f32,
        _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dspark_qk_norm_rope".into()))
    }

    /// DFlash 2 grouped Split-K FP8/K8V4 sliding-window attention (`rows == nblk == 8`, `nh == 4 * nkv`).
    #[allow(clippy::too_many_arguments)]
    fn dflash2_attn_fp8(&self, _out: DeviceBuf, _part_o: DeviceBuf, _part_m: DeviceBuf, _part_l: DeviceBuf,
        _q: DeviceBuf, _kb: DeviceBuf, _vb: DeviceBuf, _kc: DeviceBuf, _ks: DeviceBuf,
        _vc: DeviceBuf, _vs: DeviceBuf, _rows: usize, _p: usize, _window: usize, _ring: usize,
        _nh: usize, _nkv: usize, _nblk: usize, _scale: f32, _v_q4: bool, _page_table: Option<DeviceBuf>,
        _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dflash2_attn_fp8".into()))
    }

    /// DFlash 2 grouped 2-tap dynamic causal convolution (prepare / side 0).
    #[allow(clippy::too_many_arguments)]
    fn dflash2_conv_prepare(&self, _out: DeviceBuf, _x: DeviceBuf, _coeff: DeviceBuf, _base: DeviceBuf,
        _rows: usize, _d: usize, _group_size: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dflash2_conv_prepare".into()))
    }

    /// DFlash 2 fused grouped 2-tap dynamic conv (finish / side 1) + residual add + RMSNorm.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_conv_finish_add_rmsnorm(&self, _res: DeviceBuf, _xn: DeviceBuf, _tmp: DeviceBuf,
        _coeff: DeviceBuf, _base: DeviceBuf, _w: DeviceBuf, _rows: usize, _d: usize,
        _group_size: usize, _eps: f32, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dflash2_conv_finish_add_rmsnorm".into()))
    }

    /// Wave 5B: fill batched DFlash2 input buffer `[batch_size * m_width, D]` with anchor[b] + mask rows.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_fill_input_batch(
        &self, _res: DeviceBuf, _anchors: DeviceBuf, _mask_emb: DeviceBuf,
        _batch_size: usize, _m_width: usize, _d: usize, _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dflash2_fill_input_batch".into()))
    }

    /// Wave 5B: batched DFlash2 conv prepare (2D grid `(m_width, batch_size)`).
    #[allow(clippy::too_many_arguments)]
    fn dflash2_conv_prepare_batch(
        &self, _out: DeviceBuf, _x: DeviceBuf, _coeff: DeviceBuf, _base: DeviceBuf,
        _batch_size: usize, _m_width: usize, _d: usize, _group_size: usize, _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dflash2_conv_prepare_batch".into()))
    }

    /// Wave 5B: batched DFlash2 conv finish + residual add + RMSNorm (2D grid `(m_width, batch_size)`).
    #[allow(clippy::too_many_arguments)]
    fn dflash2_conv_finish_add_rmsnorm_batch(
        &self, _res: DeviceBuf, _xn: DeviceBuf, _tmp: DeviceBuf, _coeff: DeviceBuf,
        _base: DeviceBuf, _w: DeviceBuf, _batch_size: usize, _m_width: usize, _d: usize,
        _group_size: usize, _eps: f32, _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dflash2_conv_finish_add_rmsnorm_batch".into()))
    }

    /// Wave 5B: batched DFlash2 Q/K RMSNorm + RoPE with per-lane `pos_list`.
    #[allow(clippy::too_many_arguments)]
    fn dspark_qk_norm_rope_batch(
        &self, _q: DeviceBuf, _k: DeviceBuf, _qw: DeviceBuf, _kw: DeviceBuf,
        _hq: usize, _hk: usize, _pos_list: &[usize], _m_width: usize,
        _theta: f32, _eps: f32, _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dspark_qk_norm_rope_batch".into()))
    }

    /// Wave 5B: batched DFlash2 sliding-window GQA-4 FP8 KV attention across `B <= 8` lanes.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_attn_fp8_batch(
        &self, _out: DeviceBuf, _part_o: DeviceBuf, _part_m: DeviceBuf, _part_l: DeviceBuf,
        _q: DeviceBuf, _kb: DeviceBuf, _vb: DeviceBuf,
        _kc: &[DeviceBuf], _ks: &[DeviceBuf], _vc: &[DeviceBuf], _vs: &[DeviceBuf],
        _pos_list: &[usize], _m_width: usize, _window: usize, _ring: usize,
        _nh: usize, _nkv: usize, _scale: f32, _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dflash2_attn_fp8_batch".into()))
    }

    /// Wave 5B: fused batched K RMSNorm+RoPE + FP8 KV ring store for `commit_context_batch`.
    #[allow(clippy::too_many_arguments)]
    fn dspark_head_norm_rope_ctx_store_fp8_batch(
        &self, _kc: &[DeviceBuf], _ks: &[DeviceBuf], _vc: &[DeviceBuf], _vs: &[DeviceBuf],
        _k: DeviceBuf, _v: DeviceBuf, _knorm: DeviceBuf, _nkv: usize,
        _pos0_list: &[usize], _keep_list: &[usize], _m_width: usize, _ring: usize,
        _theta: f32, _eps: f32, _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dspark_head_norm_rope_ctx_store_fp8_batch".into()))
    }

    /// Exact top-16 `(value, index)` per row over `x [rows, n]`.
    #[allow(clippy::too_many_arguments)]
    fn topk16_rows(&self, _out_val: DeviceBuf, _out_idx: DeviceBuf,
        _part_val: DeviceBuf, _part_idx: DeviceBuf, _x: DeviceBuf,
        _rows: usize, _n: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("topk16_rows".into()))
    }

    /// Sets optional per-lane ragged verify layout device buffer (`pos[8], roff[8], mw[8]`)
    /// for subsequent batched verify / DFlash2 commit launches (`None` = rectangular).
    fn qwen4_set_verify_layout(&self, _layout: Option<DeviceBuf>) {}
    fn qwen4_set_pos0_dev(&self, _pos0_dev: Option<DeviceBuf>) {}
    fn qwen4_set_qsa_qg_bf16(&self, _on: bool) {}
    fn dflash2_set_pos_dev(&self, _pos_dev: Option<DeviceBuf>) {}

    /// Device address of `buf` (for pointer tables consumed by kernels).
    fn device_address(&self, buf: DeviceBuf) -> Result<u64>;

    /// Greedy argmax of `rows` rows of `n` f32: `out[r]` u32.
    fn argmax_rows(&self, out: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()>;

    /// Causal k=4 short conv over `rows` consecutive tokens (continues and updates `state`).
    #[allow(clippy::too_many_arguments)]
    fn sconv_k4_rows(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf,
        dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize,
        stream: Stream) -> Result<()>;

    /// FP8/K8V4 KV store of `rows` tokens at positions `pos0..` (`is_local`: ring of `max_seq`).
    #[allow(clippy::too_many_arguments)]
    fn kv_store_fp8_rows(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf,
        v_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, n_kv_heads: usize, max_seq: usize,
        head_dim: usize, pos0: usize, rows: usize, is_local: bool, page_table: Option<DeviceBuf>,
        v_q4: bool, stream: Stream) -> Result<()>;

    /// Multi-row causal attention over the FP8 KV cache (relative bias + sinks).
    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_fp8(&self, out: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf,
        v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>,
        params: PrefillAttnParams, stream: Stream) -> Result<()>;

    /// Router top-8 for `rows` rows from logits `[M][128]`; writes route rows of 16 u32 words.
    #[allow(clippy::too_many_arguments)]
    fn router_topk8_rows(&self, route: DeviceBuf, logits: DeviceBuf, bias: Option<DeviceBuf>,
        route_scale: f32, rows: usize, row_stride_words: usize, stream: Stream) -> Result<()>;

    /// Loop controller prep for `rows` rows: out `[M][2H]`.
    fn loop_control_prep_rows(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, hidden: usize,
        eps: f32, rows: usize, stream: Stream) -> Result<()>;

    /// Expert-grouped MoE (w13+SiTU -> w2 -> fixed-order reduce) for prefill. `desc` holds
    /// `[n_work][4]` work items `(slot, pair_start, n_pairs, _)` then the pair list `row*8+k`.
    /// When `reduce` is false only the per-pair partials in `tmp` are written.
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped(&self, out: DeviceBuf, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, route: DeviceBuf,
        pool: DeviceBuf, desc: DeviceBuf, params: GroupedMoeParams, reduce: bool, stream: Stream) -> Result<()>;

    /// Whether `attn_prefill_fp8` / `attn_prefill_fp8_split` compute the relative bias of such
    /// a pass from `PrefillAttnParams::rel_factors`. The caller then skips `rel_table` (a table
    /// of rows x heads x rel_extent values per pass) and passes no table.
    fn prefill_attn_inline_rel(&self, _rows: usize, _decode_rows: bool, _d_rel: usize) -> bool {
        false
    }

    /// A hint that `bufs` (weights) are about to be read by kernels launched after a few more
    /// on this stream. A backend may start reading them beside the kernels in between; the
    /// default does nothing.
    fn prefetch_weights(&self, _bufs: &[DeviceBuf], _stream: Stream) -> Result<()> {
        Ok(())
    }

    /// Bytes per key and KV head of the prefill attention's tile scratch
    /// (`PrefillAttnParams::v_tiles`).
    fn attn_tile_bytes_per_key(&self) -> usize {
        256
    }

    /// Pairs per work item `moe_grouped` wants for experts of `weight_dtype` (`None`: the
    /// engine's default). A backend whose kernel multiplies more rows per pass of an expert's
    /// weights asks for larger items.
    fn moe_grouped_item_pairs(&self, _weight_dtype: DType) -> Option<usize> {
        None
    }

    /// Decode MoE (v2): `mid[k][I]` then unweighted per-expert outputs `tmp[k][H]` for the
    /// routed experts (skipped experts write 0).
    #[allow(clippy::too_many_arguments)]
    fn moe_decode_experts(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf,
        slot_table: DeviceBuf, topk_ids: DeviceBuf, params: MoeDispatchParams, stream: Stream) -> Result<()>;

    /// Batched decode MoE over `rows` independent rows (<= 8): `route` is `[rows][16]` (8 ids,
    /// 8 weights), `x` `[rows][H]`, `mid` `[rows*8][I]`, `tmp` `[rows*8][H]` (unweighted, 0 for
    /// missing experts). Experts routed by several rows are dequantized once for all of them.
    #[allow(clippy::too_many_arguments)]
    fn moe_decode_rows(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf,
        slot_table: DeviceBuf, route: DeviceBuf, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()>;

    /// `out = residual + sconv(sum_k w_k*renorm*tmp[k])` (or just the weighted sum when
    /// `sconv` is None), renormalized over the experts present in `slot_table`.
    #[allow(clippy::too_many_arguments)]
    fn moe_decode_post(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf,
        topk_weights: DeviceBuf, top_k: usize, sconv: Option<(DeviceBuf, DeviceBuf, DeviceBuf)>,
        hidden: usize, stream: Stream) -> Result<()>;

    /// One decode token's attention prep: K/V short convs (+dynamic taps), K L2 clip, V unit
    /// RMS norm, FP8 KV store at `slot`, Q/R scaled L2 clip (+tau) and the relative-bias table.
    fn attn_prep_decode(&self, p: AttnPrepParams, stream: Stream) -> Result<()>;

    /// `attn_prep_decode` over `rows` consecutive positions `pos0..` of one sequence (short convs
    /// row by row; `hist` = (k, v) verify histories `[3 + rows][dim]`; `tau` = (alpha, floor) for
    /// global layers; `p.slot` / `p.tau` unused).
    #[allow(clippy::too_many_arguments)]
    fn attn_prep_rows(&self, p: AttnPrepParams, hist: Option<(DeviceBuf, DeviceBuf)>, pos0: usize, is_local: bool,
        rows: usize, tau: Option<(f32, f32)>, stream: Stream) -> Result<()>;

    /// Multi-lane batched `attn_prep_rows` for concurrent speculative verify slices (`slices` share
    /// layer weights/shapes, each item is `(params, hist, pos0, rows)`). Defaults to calling
    /// `attn_prep_rows` sequentially.
    #[allow(clippy::too_many_arguments)]
    fn attn_prep_rows_multi(
        &self,
        items: &[(AttnPrepParams, Option<(DeviceBuf, DeviceBuf)>, usize, usize)],
        is_local: bool,
        tau: Option<(f32, f32)>,
        stream: Stream,
    ) -> Result<()> {
        for &(p, hist, pos0, rows) in items {
            self.attn_prep_rows(p, hist, pos0, is_local, rows, tau, stream)?;
        }
        Ok(())
    }

    /// Multi-lane batched `attn_prefill_fp8_split`: each item is `(out, q, k_cache, k_scales,
    /// v_cache, v_scales, rel_table, sinks, params, row_off)`. Defaults to sequential calls.
    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_fp8_split_multi(
        &self,
        part_o: DeviceBuf,
        part_m: DeviceBuf,
        part_l: DeviceBuf,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, Option<DeviceBuf>, PrefillAttnParams, usize)],
        stream: Stream,
    ) -> Result<()> {
        for &(out, q, kc, ks, vc, vs, rt, sk, pp, _) in items {
            self.attn_prefill_fp8_split(out, part_o, part_m, part_l, q, kc, ks, vc, vs, rt, sk, pp, stream)?;
        }
        Ok(())
    }

    /// Multi-lane batched static-weight `sconv_k4_rows_hist` (no dyn taps): each item is
    /// `(out, state, x, hist, rows)`. Defaults to sequential calls.
    #[allow(clippy::too_many_arguments)]
    fn sconv_k4_rows_multi(
        &self,
        weight: DeviceBuf,
        dim: usize,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize)],
        stream: Stream,
    ) -> Result<()> {
        for &(out, state, x, hist, rows) in items {
            self.sconv_k4_rows_hist(out, state, x, weight, None, dim, 0, rows, 0, hist, stream)?;
        }
        Ok(())
    }

    /// Multi-lane batched `moe_post_sconv_rows`: each item is `(cur, ffn_inp, tmp, route, state,
    /// hist, rows)`. Defaults to sequential calls.
    #[allow(clippy::too_many_arguments)]
    fn moe_post_sconv_rows_multi(
        &self,
        slot_table: DeviceBuf,
        weight: DeviceBuf,
        hidden: usize,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize)],
        stream: Stream,
    ) -> Result<()> {
        for &(cur, ffn_inp, tmp, route, state, hist, rows) in items {
            self.moe_post_sconv_rows(cur, ffn_inp, tmp, slot_table, route, state, weight, hist, hidden, rows, stream)?;
        }
        Ok(())
    }

    /// One-workgroup decode fusion of: attention-output short conv + residual / block boundary,
    /// copy of the residual, attention-residual mix with up to 3 queries, per-query RMSNorm.
    fn fused_mix_decode(&self, p: FusedMixParams, stream: Stream) -> Result<()>;

    /// `gemv_multi` over `rows` (<= 8) contiguous rows of every segment's x / y.
    fn gemv_multi_rows(&self, segs: &[GemvSegment], rows: usize, stream: Stream) -> Result<()>;

    /// Several independent GEMVs in as few launches as possible (8 segments per launch).
    fn gemv_multi(&self, segs: &[GemvSegment], stream: Stream) -> Result<()>;

    /// Final fixed-order reduce of `tmp[M*8][H]` into `out[M][H]`.
    fn moe_reduce_rows(&self, out: DeviceBuf, tmp: DeviceBuf, hidden: usize, rows: usize, stream: Stream) -> Result<()>;

    /// Extracts `(idx, val)` entries per row with `val >= row_max[r] - margin` into compact
    /// `[rows][cap]` buffers (for fast stochastic verify sampling: ~16 KB D2H instead of 6.4 MB).
    #[allow(clippy::too_many_arguments)]
    fn logits_filter_rows(
        &self,
        out_idx: DeviceBuf,
        out_val: DeviceBuf,
        counts: DeviceBuf,
        row_max: DeviceBuf,
        scratch: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        n: usize,
        margin: f32,
        cap: usize,
        stream: Stream,
    ) -> Result<()>;

    // ---- Qwen4-35B-A3B (`qwen4_moe`) ops ----

    /// Grouped zero-centered RMSNorm: `out = norm(x) * (1.0 + weight)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_rmsnorm_1plus(
        &self,
        _out: DeviceBuf,
        _x: DeviceBuf,
        _weight: DeviceBuf,
        _rows: usize,
        _groups: usize,
        _group_size: usize,
        _weight_per_group: bool,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_rmsnorm_1plus".into()))
    }

    /// Expands `[rows, H]` -> `[rows, hc_count, H]` by repeating each token embedding.
    fn qwen4_repeat_hc(
        &self,
        _out: DeviceBuf,
        _emb: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_repeat_hc".into()))
    }

    /// In-place `x[i] = silu(x[i] * scale)` over `n` floats.
    fn qwen4_scale_silu(
        &self,
        _x: DeviceBuf,
        _scale: f32,
        _n: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_scale_silu".into()))
    }

    /// `out[r, d] = mean_s(sigmoid(w_up[r, s, d]) * h_norm[r, s, d])`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_mix_reduce(
        &self,
        _out: DeviceBuf,
        _w_up: DeviceBuf,
        _h_norm: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_hc_mix_reduce".into()))
    }

    /// In-place `hyper[r, s, d] += y_eff[r, d] * (2.0 * sigmoid(inj_raw[r, s] / hc_count))`
    /// where `y_eff = y + sigmoid(shared_gate) * shared_out` when `shared_add` is `Some`,
    /// with optional fused next-subblock `rms_norm(1+w)` into `h_norm_out`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject(
        &self,
        _hyper: DeviceBuf,
        _y: DeviceBuf,
        _inj_raw: DeviceBuf,
        _next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        _shared_add: Option<(DeviceBuf, DeviceBuf)>,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_hc_inject".into()))
    }

    /// Layer-1 PLE gate: `gv[r, s, d] = sigmoid(sqrt(max(|dot(k,q)/sqrt(H)|, 1e-6))*sign) * value[r, d]`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_ple_gate(
        &self,
        _gv_out: DeviceBuf,
        _key_normed: DeviceBuf,
        _query_normed: DeviceBuf,
        _value: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_ple_gate".into()))
    }

    /// Wave 11C.2: Fused `rmsnorm(ple_key) + rmsnorm(hyper) + ple_gate + rmsnorm(gv)` (4 -> 1 launch).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_ple_norm_gate_norm(
        &self,
        _gv_out: DeviceBuf,
        _gv_norm_out: DeviceBuf,
        _ple_key: DeviceBuf,
        _hyper: DeviceBuf,
        _ple_val: DeviceBuf,
        _norm_key_w: DeviceBuf,
        _norm_query_w: DeviceBuf,
        _norm_conv_w: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 11C.2: Batched Layer-1 PLE conv_add + optional fused `attn_hc.rmsnorm` (`rows_b <= 16`).
    /// Each tuple is `(hyper, state, gv, gv_norm, hist, h_norm, rows_b)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_ple_conv_add_batch_norm(
        &self,
        _items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, Option<DeviceBuf>, usize)],
        _conv_w: DeviceBuf,
        _norm_w: Option<DeviceBuf>,
        _dim: usize,
        _hc_count: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Dilated causal depthwise conv1d (`k=4, d=3`, state `[9, dim]`) + SiLU + `hyper += gv + conv_out`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_ple_conv_add(
        &self,
        _hyper: DeviceBuf,
        _state: DeviceBuf,
        _gv: DeviceBuf,
        _gv_norm: DeviceBuf,
        _weight: DeviceBuf,
        _hist: Option<DeviceBuf>,
        _dim: usize,
        _rows: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_ple_conv_add".into()))
    }

    /// Prefill FP8 GEMM writing BF16 output directly (`y_bf16: [rows, n_rows] BF16`).
    /// Returns `Ok(false)` when unsupported so callers can fall back to FP32 output.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_rows_bf16_out(
        &self,
        _y_bf16: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// GDN causal depthwise conv1d (`k=4, d=1`, state `[3, dim]`) + SiLU.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv1d_silu(
        &self,
        _out: DeviceBuf,
        _state: DeviceBuf,
        _x: DeviceBuf,
        _weight: DeviceBuf,
        _hist: Option<DeviceBuf>,
        _dim: usize,
        _rows: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_gdn_conv1d_silu".into()))
    }

    /// BF16-IO 2D-parallel GDN causal depthwise conv1d (`k=4, d=1`, FP32 state `[3, dim]`) + SiLU.
    /// Returns `Ok(false)` when unsupported or ineligible (e.g. `rows < 128` or aliasing).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv1d_silu_prefill_bf16(
        &self,
        _out_bf16: DeviceBuf,
        _state: DeviceBuf,
        _x_bf16: DeviceBuf,
        _weight: DeviceBuf,
        _dim: usize,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Batched single-row GDN causal depthwise conv1d (`k=4, d=1`) + SiLU across `states.len()` lanes.
    /// `out` and `x` are `[batch_size, dim]` row-major (may alias); each `states[b]` is `[3, dim]`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv1d_silu_batch(
        &self,
        out: DeviceBuf,
        states: &[DeviceBuf],
        x: DeviceBuf,
        weight: DeviceBuf,
        dim: usize,
        stream: Stream,
    ) -> Result<()> {
        let row_bytes = dim * 4;
        for (b, &st) in states.iter().enumerate() {
            self.qwen4_gdn_conv1d_silu(
                out.slice(b * row_bytes, row_bytes),
                st,
                x.slice(b * row_bytes, row_bytes),
                weight,
                None,
                dim,
                1,
                stream,
            )?;
        }
        Ok(())
    }

    /// Fused batched single-row GDN `conv1d_silu` + `gdn_gate` across `batch_size <= 8` lanes.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv1d_silu_gate_batch(
        &self,
        out: DeviceBuf,
        states: &[DeviceBuf],
        x: DeviceBuf,
        weight: DeviceBuf,
        beta_out: DeviceBuf,
        g_out: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        dim: usize,
        num_v_heads: usize,
        stream: Stream,
    ) -> Result<()> {
        let rows = states.len();
        self.qwen4_gdn_gate(beta_out, g_out, a_raw, b_raw, a_log, dt_bias, num_v_heads, rows, stream)?;
        self.qwen4_gdn_conv1d_silu_batch(out, states, x, weight, dim, stream)
    }

    /// Batched single-row FP32 GDN recurrence across `batch_size <= 8` lanes (in-place state update).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_recurrent_batch(
        &self,
        out: DeviceBuf,
        states: &[DeviceBuf],
        qkv_conv: DeviceBuf,
        beta: DeviceBuf,
        g: DeviceBuf,
        num_k_heads: usize,
        num_v_heads: usize,
        stream: Stream,
    ) -> Result<()> {
        let qkv_stride = (2 * num_k_heads + num_v_heads) * 128 * 4;
        let out_stride = num_v_heads * 128 * 4;
        let g_stride = num_v_heads * 4;
        for (b, &st) in states.iter().enumerate() {
            self.qwen4_gdn_recurrent(
                out.slice(b * out_stride, out_stride),
                st,
                st,
                qkv_conv.slice(b * qkv_stride, qkv_stride),
                beta.slice(b * g_stride, g_stride),
                g.slice(b * g_stride, g_stride),
                num_k_heads,
                num_v_heads,
                1,
                stream,
            )?;
        }
        Ok(())
    }

    /// Batched single-row QSA prep (FP8 KV cache, device `pos_list [8] u32`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_prep_batch(
        &self,
        _q_out: DeviceBuf,
        _gate_out: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _qg_in: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _q_norm_w: DeviceBuf,
        _k_norm_w: DeviceBuf,
        _page_tables: &[DeviceBuf],
        _pos_list: DeviceBuf,
        _rope_deltas: &[i32],
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _rope_theta: f32,
        _eps: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_prep_batch_bf16(
        &self,
        _q_out: DeviceBuf,
        _gate_out: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _qg_in: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _q_norm_w: DeviceBuf,
        _k_norm_w: DeviceBuf,
        _page_tables: &[DeviceBuf],
        _pos_list: DeviceBuf,
        _rope_deltas: &[i32],
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _rope_theta: f32,
        _eps: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Batched single-row QSA indexer prep/score/topk (device `pos_list [8] u32`, static CUDA Graph grid).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_indexer_batch(
        &self,
        _iq_scratch: DeviceBuf,
        _scores_scratch: DeviceBuf,
        _topk_groups_out: DeviceBuf,
        _ik_comps: &[DeviceBuf],
        _ik_tails: &[DeviceBuf],
        _index_qk: DeviceBuf,
        _q_ln_w: DeviceBuf,
        _k_ln_w: DeviceBuf,
        _pos_list: DeviceBuf,
        _rope_deltas: &[i32],
        _score_stride: usize,
        _budget_groups: usize,
        _rope_theta: f32,
        _eps: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Batched single-row QSA Split-K GQA8 attention + reduce (FP8 KV cache, fixed `num_splits=16`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_attn_batch(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _gate: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _page_tables: &[DeviceBuf],
        _topk_groups: DeviceBuf,
        _pos_list: DeviceBuf,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _budget_groups: usize,
        _num_splits: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_attn_batch_bf16(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _gate: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _page_tables: &[DeviceBuf],
        _topk_groups: DeviceBuf,
        _pos_list: DeviceBuf,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _budget_groups: usize,
        _num_splits: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 5B: multi-row batched GDN `conv1d_silu_gate` with per-lane conv history snapshot.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv1d_silu_gate_verify_batch(
        &self,
        _out: DeviceBuf,
        _states: &[DeviceBuf],
        _hists: &[DeviceBuf],
        _x: DeviceBuf,
        _weight: DeviceBuf,
        _beta_out: DeviceBuf,
        _g_out: DeviceBuf,
        _a_raw: DeviceBuf,
        _b_raw: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _dim: usize,
        _num_v_heads: usize,
        _m_width: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 5B: multi-row batched GDN recurrence (reads `in_states`, writes `out_states`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_recurrent_verify_batch(
        &self,
        _out: DeviceBuf,
        _out_states: &[DeviceBuf],
        _in_states: &[DeviceBuf],
        _qkv_conv: DeviceBuf,
        _beta: DeviceBuf,
        _g: DeviceBuf,
        _num_k_heads: usize,
        _num_v_heads: usize,
        _m_width: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 5B: multi-row batched QSA prep (FP8 KV cache, per-lane `pos_list[b] + r`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_prep_verify_batch(
        &self,
        _q_out: DeviceBuf,
        _gate_out: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _qg_in: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _q_norm_w: DeviceBuf,
        _k_norm_w: DeviceBuf,
        _page_tables: &[DeviceBuf],
        _pos_list: DeviceBuf,
        _rope_deltas: &[i32],
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _m_width: usize,
        _rope_theta: f32,
        _eps: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_prep_verify_batch_bf16(
        &self,
        _q_out: DeviceBuf,
        _gate_out: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _qg_in: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _q_norm_w: DeviceBuf,
        _k_norm_w: DeviceBuf,
        _page_tables: &[DeviceBuf],
        _pos_list: DeviceBuf,
        _rope_deltas: &[i32],
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _m_width: usize,
        _rope_theta: f32,
        _eps: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 5B: multi-row batched QSA indexer (K, Q, score, top-k groups).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_indexer_verify_batch(
        &self,
        _iq_out: DeviceBuf,
        _scores_out: DeviceBuf,
        _topk_out: DeviceBuf,
        _ik_comps: &[DeviceBuf],
        _ik_tails: &[DeviceBuf],
        _index_qk: DeviceBuf,
        _q_ln_w: DeviceBuf,
        _k_ln_w: DeviceBuf,
        _pos_list: DeviceBuf,
        _rope_deltas: &[i32],
        _m_width: usize,
        _score_stride: usize,
        _budget_groups: usize,
        _rope_theta: f32,
        _eps: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 5B: multi-row batched QSA Split-K GQA8 attention (FP8 KV cache).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_attn_verify_batch(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _gate: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _page_tables: &[DeviceBuf],
        _topk_groups: DeviceBuf,
        _pos_list: DeviceBuf,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _m_width: usize,
        _budget_groups: usize,
        _num_splits: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_attn_verify_batch_bf16(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _gate: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _page_tables: &[DeviceBuf],
        _topk_groups: DeviceBuf,
        _pos_list: DeviceBuf,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _m_width: usize,
        _budget_groups: usize,
        _num_splits: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// GDN scalar-per-head `beta = sigmoid(b)` and `g = -exp(A_log) * softplus(a + dt_bias)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_gate(
        &self,
        _beta_out: DeviceBuf,
        _g_out: DeviceBuf,
        _a_raw: DeviceBuf,
        _b_raw: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _num_v_heads: usize,
        _rows: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_gdn_gate".into()))
    }

    /// GDN exact FP32 warp-only delta recurrence (`state [32, 128_v, 128_k]`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_recurrent(
        &self,
        _out: DeviceBuf,
        _state_out: DeviceBuf,
        _state_in: DeviceBuf,
        _qkv_conv: DeviceBuf,
        _beta: DeviceBuf,
        _g: DeviceBuf,
        _num_k_heads: usize,
        _num_v_heads: usize,
        _rows: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_gdn_recurrent".into()))
    }

    /// Per-head standard RMSNorm (1-centered `weight [128]`) * `sigmoid(z)` (or `silu(z)`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_rmsnorm_gated(
        &self,
        _out: DeviceBuf,
        _x: DeviceBuf,
        _z: DeviceBuf,
        _weight: DeviceBuf,
        _num_v_heads: usize,
        _rows: usize,
        _eps: f32,
        _use_silu: bool,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_rmsnorm_gated".into()))
    }

    /// QSA prep: split Q/gate, q_norm/k_norm (1+w), 64-dim partial NeoX RoPE, paged FP8 KV store.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_prep(
        &self,
        _q_out: DeviceBuf,
        _gate_out: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _qg_in: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _q_norm_w: DeviceBuf,
        _k_norm_w: DeviceBuf,
        _page_table: DeviceBuf,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _rope_theta: f32,
        _eps: f32,
        _pos_thw: Option<DeviceBuf>,
        _rope_delta: i32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_qsa_prep".into()))
    }

    /// QSA indexer prep + score + top-512 group select (when `complete_groups > budget_groups`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_indexer(
        &self,
        _iq_scratch: DeviceBuf,
        _scores_scratch: DeviceBuf,
        _topk_groups_out: DeviceBuf,
        _ik_comp: DeviceBuf,
        _ik_tail: DeviceBuf,
        _index_qk: DeviceBuf,
        _q_ln_w: DeviceBuf,
        _k_ln_w: DeviceBuf,
        _pos0: usize,
        _rows: usize,
        _score_stride: usize,
        _budget_groups: usize,
        _rope_theta: f32,
        _eps: f32,
        _pos_thw: Option<DeviceBuf>,
        _rope_delta: i32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_qsa_indexer".into()))
    }

    /// QSA Split-K / causal sparse GQA (`16Q / 2KV, D=256`) over paged FP8 KV + fused `* sigmoid(gate)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_attn(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _gate: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_groups: Option<DeviceBuf>,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _budget_groups: usize,
        _num_splits: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_qsa_attn".into()))
    }

    /// Wave 11B.1: Direct BF16-output GQA-8 FP8-k32 QSA prefill kernel (`kvh`-outer L2 grid).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_attn_prefill_gqa8_bf16(
        &self,
        _out_bf16: DeviceBuf,
        _q: DeviceBuf,
        _gate: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_groups: Option<DeviceBuf>,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _budget_groups: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Returns `true` when strict native BF16 QSA KV cache kernels are available.
    fn supports_qwen4_kv_bf16(&self) -> bool {
        false
    }

    /// Strict BF16 KV variant of [`Self::qwen4_qsa_prep`] (no scale buffers).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_prep_bf16(
        &self,
        _q_out: DeviceBuf,
        _gate_out: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _qg_in: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _q_norm_w: DeviceBuf,
        _k_norm_w: DeviceBuf,
        _page_table: DeviceBuf,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _rope_theta: f32,
        _eps: f32,
        _pos_thw: Option<DeviceBuf>,
        _rope_delta: i32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_qsa_prep_bf16".into()))
    }

    /// Strict BF16 KV variant of [`Self::qwen4_qsa_attn`] (no scale buffers).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_attn_bf16(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _gate: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_groups: Option<DeviceBuf>,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _budget_groups: usize,
        _num_splits: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_qsa_attn_bf16".into()))
    }

    /// Tsuki `--attn-value-targets` helper: causal attention probabilities
    /// `probs [rows * n_q_heads, n_cols]` (column = absolute KV position) over the same key set as
    /// [`Self::qwen4_qsa_attn`]. `probs` must be zeroed by the caller.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_attn_probs(
        &self,
        _probs: DeviceBuf,
        _q: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_groups: Option<DeviceBuf>,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _budget_groups: usize,
        _n_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_qsa_attn_probs".into()))
    }

    /// Tsuki `--attn-query-targets` helper: VJP of [`Self::qwen4_qsa_attn`] w.r.t. the normed + rotated
    /// query (K / V cache fixed). `u [rows, n_q_heads, 256]` = cotangent of the output before the gate.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_query_vjp(
        &self,
        _dq: DeviceBuf,
        _u: DeviceBuf,
        _q: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_groups: Option<DeviceBuf>,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _budget_groups: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_qsa_query_vjp".into()))
    }

    /// 256-expert Softmax Top-8 router writing `[rows, row_stride_words]` (`8 ids + 8 weights`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_router_softmax_topk8(
        &self,
        _route: DeviceBuf,
        _logits: DeviceBuf,
        _num_experts: usize,
        _rows: usize,
        _row_stride_words: usize,
        _norm_topk_prob: bool,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_router_softmax_topk8".into()))
    }

    /// 256-expert grouped NVFP4 MoE for `rows <= 64` (decode / verify), reusing WMMA2 / Blackwell native FP4!
    #[allow(clippy::too_many_arguments)]
    fn qwen4_moe_rows_grouped_256(
        &self,
        _mid: DeviceBuf,
        _tmp: DeviceBuf,
        _x: DeviceBuf,
        _xscratch: DeviceBuf,
        _route: DeviceBuf,
        _slot_table: DeviceBuf,
        _pool: DeviceBuf,
        _desc: DeviceBuf,
        _rows: usize,
        _params: MoeDispatchParams,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_moe_rows_grouped_256".into()))
    }

    /// `out[r, d] = routed[r, d] + sigmoid(gate_scalar[r]) * shared[r, d]`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_shared_gate_add(
        &self,
        _out: DeviceBuf,
        _routed: DeviceBuf,
        _shared: DeviceBuf,
        _gate_scalar: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_shared_gate_add".into()))
    }

    /// Optional backend hint: number of warps per split-K tile for small-row (`rows <= 8`) WMMA GEMMs.
    fn set_small_rows_split_warps(&self, _warps: u32) {}

    /// Optional backend hint: tags subsequent auto-captured CUDA/HIP graph launches by lane/key.
    fn tag_auto_graph(&self, _stream: Stream, _tag: u64) {}
    fn flush_auto_graph(&self, _stream: Stream) -> Result<()> { Ok(()) }
    fn bind_fast_graph_key(&self, _stream: Stream, _key: u64) {}
    fn try_replay_fast_graph(&self, _stream: Stream, _key: u64) -> Result<bool> { Ok(false) }

    /// Optional backend hint: disables automatic PDL edges in the current AutoGraph run
    /// (batched decode/verify graphs run faster without `LAUNCH_ORDER` PDL on GB10; env
    /// `SMALLTIDE_GRAPH_PDL=0|1|2` remains an explicit override).
    fn auto_graph_no_pdl(&self, _stream: Stream, _no_pdl: bool) {}

    /// Optional backend hint: starts a fork-join region in AutoGraph so independent branches can
    /// execute concurrently on the GPU. Strictly a no-op outside AutoGraph replay (eager mode runs
    /// branches sequentially on `stream`, so callers must only fork truly data-independent work).
    fn auto_graph_fork(&self, _stream: Stream) {}
    fn auto_graph_branch(&self, _stream: Stream) {}
    fn auto_graph_join(&self, _stream: Stream) {}

    /// Auto-graph counters `(graph replays, kernels replayed, argument updates, kernels
    /// launched eagerly, graphs built)`; `None` when the backend has no auto-graph.
    fn auto_graph_stats(&self) -> Option<(u64, u64, u64, u64, u64)> {
        None
    }

    /// GPU-side 256-expert prefill MoE grouper (`all_resident == true`, zero D2H route sync!).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_moe_group_prefill_256(
        &self,
        _desc: DeviceBuf,
        _route: DeviceBuf,
        _slot_table: DeviceBuf,
        _rows: usize,
        _item_pairs: usize,
        _pairs_off_bytes: usize,
        _max_work: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_moe_group_prefill_256".into()))
    }

    /// Fused `scale_silu(hc_down / hc_count)` + FP8 `hc.up [hc_count*H, 256]` + `hc_mix_reduce -> x_mixed`
    /// for `rows <= 16` (eliminates 162 launches/step & 21 MB `hc_up` DRAM traffic!).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_up_mix_reduce_fp8(
        &self,
        _x_mixed: DeviceBuf,
        _x16_out: Option<DeviceBuf>,
        _hc_down: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _h_norm: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_hc_up_mix_reduce_fp8".into()))
    }

    /// High-occupancy 272-block fused `hc.down [n_down, k_cols]` + `hc.inject [n_inj, k_cols]` FP8 (`rows <= 8`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_down_inj_fp8(
        &self,
        _y_down: DeviceBuf,
        _y_inj: DeviceBuf,
        _x: DeviceBuf,
        _w_down: DeviceBuf,
        _sc_down: DeviceBuf,
        _w_inj: DeviceBuf,
        _sc_inj: DeviceBuf,
        _rows: usize,
        _n_down: usize,
        _n_inj: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_hc_down_inj_fp8".into()))
    }

    /// Wave 2 universal Split-K FP8 TC `hc.down (+ optional hc.inject)` using pre-quantized `(x8, x_sc)`
    /// and pre-zeroed `(y_down, y_inj)`. Returns `Ok(false)` if unsupported or ineligible.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_down_inj_fp8_prequant_sk(
        &self,
        _y_down: DeviceBuf,
        _y_inj: DeviceBuf,
        _x8: DeviceBuf,
        _x_sc: DeviceBuf,
        _w_down: DeviceBuf,
        _sc_down: DeviceBuf,
        _w_inj: DeviceBuf,
        _sc_inj: DeviceBuf,
        _rows: usize,
        _n_down: usize,
        _n_inj: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Shared-input multi-projection FP8 GEMM with per-output BF16/F32 format (`out_bf16 = tuple.4`),
    /// sharing a single input FP8 quantization across all projections. Returns `Ok(false)` when unsupported.
    fn gemm_fp8_multi_rows_out_fmt(
        &self,
        _x: DeviceBuf,
        _outs: &[(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)], // (y, w_fp8, row_scales, n_rows, out_bf16)
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Shared-input multi-projection FP8 GEMM for `rows > 64`: converts `x` -> FP16 ONCE and runs
    /// staged Tensor Core GEMM for every `(y, w_fp8, row_scales, n_rows)` sharing `x`!
    fn gemm_fp8_multi_rows(
        &self,
        x: DeviceBuf,
        outs: &[(DeviceBuf, DeviceBuf, DeviceBuf, usize)], // (y, w_fp8, row_scales, n_rows)
        rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        for &(y, w, sc, n) in outs {
            self.gemm_fp8_rows(y, x, w, sc, rows, n, k_cols, stream)?;
        }
        Ok(())
    }

    /// Fused 256-expert router softmax+top-8 + `x -> x16` + grouped MoE (`2 <= rows <= 16`).
    /// Eliminates 40 router launches/step on full-resident GPUs!
    #[allow(clippy::too_many_arguments)]
    /// Wave 9.2: Compact `M_TILE=32` hardware `m16n8k64` NVFP4 grouped MoE (writes directly to `block_out`).
    /// Returns `Ok(true)` if executed, `Ok(false)` to fall back to `efl2` + `hc_inject_moe`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_router_moe_grouped_m32(
        &self,
        _block_out: DeviceBuf,
        _x: DeviceBuf,
        _route: DeviceBuf,
        _router_logits: DeviceBuf,
        _slot_table: DeviceBuf,
        _pool: DeviceBuf,
        _desc: DeviceBuf,
        _num_experts: usize,
        _rows: usize,
        _norm_topk_prob: bool,
        _mp: MoeDispatchParams,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 10.2: Hybrid `np==1` EFL2 SIMT / `np>=2..32` hardware `st_mma_nvf4` grouped MoE.
    /// Writes directly to `block_out` via L2 `red.relaxed.gpu.global.add.f32`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_router_moe_grouped_hybrid_m32(
        &self,
        _block_out: DeviceBuf,
        _mid16: DeviceBuf,
        _x: DeviceBuf,
        _x16: DeviceBuf,
        _route: DeviceBuf,
        _router_logits: DeviceBuf,
        _slot_table: DeviceBuf,
        _pool: DeviceBuf,
        _desc: DeviceBuf,
        _num_experts: usize,
        _rows: usize,
        _norm_topk_prob: bool,
        _skip_x16: bool,
        _mp: MoeDispatchParams,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn qwen4_router_moe_rows_grouped_256(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        x: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        router_logits: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        num_experts: usize,
        rows: usize,
        norm_topk_prob: bool,
        _skip_x16: bool,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        self.qwen4_router_softmax_topk8(route, router_logits, num_experts, rows, 16, norm_topk_prob, stream)?;
        self.qwen4_moe_rows_grouped_256(mid, tmp, x, xscratch, route, slot_table, pool, desc, rows, params, stream)
    }

    /// Wave 2 fused 1-CTA/row `hc_mix_reduce` (`hc_count=4, hidden=2048`) with optional FP8 E4M3FN
    /// output written directly into backend's reusable FP8 quant scratch buffer (`gemm_x16`).
    /// Returns `Some((x8, x_scales))` when fused FP8 quant succeeded!
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_mix_reduce_fp8(
        &self,
        out: DeviceBuf,
        w_up: DeviceBuf,
        h_norm: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        want_fp8: bool,
        stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        self.qwen4_hc_mix_reduce(out, w_up, h_norm, rows, hc_count, hidden, stream)?;
        let _ = want_fp8;
        Ok(None)
    }

    /// Wave 2 fused 1-CTA/row `hc_inject` (`hc_count=4, hidden=2048`) with optional FP8 E4M3FN
    /// quantization of `h_norm_out` directly out of registers into backend's FP8 quant scratch!
    /// Returns `Some((h_norm_fp8, h_norm_scales))` when fused FP8 quant succeeded!
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_fp8_norm(
        &self,
        hyper: DeviceBuf,
        y: DeviceBuf,
        inj_raw: DeviceBuf,
        next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        shared_add: Option<(DeviceBuf, DeviceBuf)>,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        want_fp8: bool,
        stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        self.qwen4_hc_inject(hyper, y, inj_raw, next_norm, shared_add, rows, hc_count, hidden, stream)?;
        let _ = want_fp8;
        Ok(None)
    }

    /// Wave 11C.1: Fused 1-CTA/row `hc_inject_4s_f32` with optional `next_hc.inject [4, 8192]` FP8 dots in registers.
    /// Returns `(h_norm_fp8_opt, next_inj_ready)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_fp8_norm_ni(
        &self,
        hyper: DeviceBuf,
        y: DeviceBuf,
        inj_raw: DeviceBuf,
        next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        shared_add: Option<(DeviceBuf, DeviceBuf)>,
        next_inj: Option<(DeviceBuf, DeviceBuf)>,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        want_fp8: bool,
        stream: Stream,
    ) -> Result<(Option<(DeviceBuf, DeviceBuf)>, bool)> {
        let _ = next_inj;
        let fp8 = self.qwen4_hc_inject_fp8_norm(hyper, y, inj_raw, next_norm, shared_add, rows, hc_count, hidden, want_fp8, stream)?;
        Ok((fp8, false))
    }

    /// Wave 2 fused 1-CTA/row prefill MoE reduce (prescaled `moe_tmp [rows, 8, 2048]`) + `shared_gate_add`
    /// + 4-stream `hc_inject` + `next_norm` + optional FP8 E4M3FN quant of `h_norm_out` in registers!
    /// Returns `Ok(Some((fused_ok, fp8_pair)))` — if unsupported returns `Ok(None)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_moe_prescaled_fp8(
        &self,
        _hyper: DeviceBuf,
        _moe_tmp: DeviceBuf,
        _inj_raw: DeviceBuf,
        _next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        _shared_add: Option<(DeviceBuf, DeviceBuf)>,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _want_fp8: bool,
        _stream: Stream,
    ) -> Result<Option<Option<(DeviceBuf, DeviceBuf)>>> {
        Ok(None)
    }

    /// Wave 11C.1: Fused 1-CTA/row prescaled MoE `hc_inject_4s_f32` with optional `next_hc.inject [4, 8192]` FP8 dots in registers.
    /// Returns `Ok(Some((h_norm_fp8_opt, next_inj_ready)))` or `Ok(None)` if unsupported.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_moe_prescaled_fp8_ni(
        &self,
        hyper: DeviceBuf,
        moe_tmp: DeviceBuf,
        inj_raw: DeviceBuf,
        next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        shared_add: Option<(DeviceBuf, DeviceBuf)>,
        next_inj: Option<(DeviceBuf, DeviceBuf)>,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        want_fp8: bool,
        stream: Stream,
    ) -> Result<Option<(Option<(DeviceBuf, DeviceBuf)>, bool)>> {
        let _ = next_inj;
        Ok(self.qwen4_hc_inject_moe_prescaled_fp8(hyper, moe_tmp, inj_raw, next_norm, shared_add, rows, hc_count, hidden, want_fp8, stream)?.map(|p| (p, false)))
    }

    /// Runs FP8 E4M3 multi-projection GEMM using an already-quantized `(x8, x_scales)` input buffer.
    /// Returns `Ok(false)` if unsupported or shape-ineligible.
    fn gemm_fp8_prequant_multi_rows(
        &self,
        _x8: DeviceBuf,
        _x_scales: DeviceBuf,
        _outs: &[(DeviceBuf, DeviceBuf, DeviceBuf, usize)],
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 2 universal 1-CTA/row `hc_inject_4s_f32` emitting `h_norm_fp8` + pre-zeroing `zero_hc_down` & `inj_raw`
    /// for `rows = 1..=16` (enables zero-quant, zero-clear Split-K FP8 TC `hc_down`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_fp8_norm_z(
        &self,
        hyper: DeviceBuf,
        y: DeviceBuf,
        inj_raw: DeviceBuf,
        next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        shared_add: Option<(DeviceBuf, DeviceBuf)>,
        zero_hc_down: Option<DeviceBuf>,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        let _ = zero_hc_down;
        self.qwen4_hc_inject_fp8_norm(hyper, y, inj_raw, next_norm, shared_add, rows, hc_count, hidden, false, stream)
    }

    /// Wave 2 universal 1-CTA/row fused MoE reduce + shared_add + 4-stream HC inject + `h_norm_fp8` + pre-zero `hc_down` & `inj_raw`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_moe_4s_fp8_z(
        &self,
        hyper: DeviceBuf,
        moe_tmp: DeviceBuf,
        slot_table: DeviceBuf,
        route: DeviceBuf,
        inj_raw: DeviceBuf,
        next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        shared_add: Option<(DeviceBuf, DeviceBuf)>,
        scratch_block_out: DeviceBuf,
        zero_hc_down: Option<DeviceBuf>,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        let _ = zero_hc_down;
        self.qwen4_hc_inject_moe(hyper, moe_tmp, slot_table, route, inj_raw, next_norm, shared_add, scratch_block_out, rows, hc_count, hidden, stream)?;
        Ok(None)
    }

    /// Fused `moe_post_rows` + gated `shared_out` + `qwen4_hc_inject` + `next_norm` in ONE kernel!
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_moe(
        &self,
        hyper: DeviceBuf,
        moe_tmp: DeviceBuf,
        slot_table: DeviceBuf,
        route: DeviceBuf,
        inj_raw: DeviceBuf,
        next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        shared_add: Option<(DeviceBuf, DeviceBuf)>,
        scratch_block_out: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        self.moe_post_rows(scratch_block_out, moe_tmp, slot_table, route, rows, hidden, stream)?;
        self.qwen4_hc_inject(hyper, scratch_block_out, inj_raw, next_norm, shared_add, rows, hc_count, hidden, stream)
    }

    /// Batched `vec_copy` for up to 48 small float buffers in ONE launch (eliminates 50+ rollback/snapshot launches/step!).
    fn vec_copy_batch(&self, items: &[(DeviceBuf, DeviceBuf, usize)], stream: Stream) -> Result<()> {
        for &(dst, src, n) in items {
            self.vec_copy(dst, src, n, stream)?;
        }
        Ok(())
    }

    /// Batched GDN recurrent rollback across all 30 layers in ONE launch (`state_in == state_out`, skips `q` & `out`!).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_recurrent_rollback_batch(
        &self,
        scratch_out: DeviceBuf,
        layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)], // (ssm, qkv, beta, g)
        num_k_heads: usize,
        num_v_heads: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        for &(ssm, qkv, beta, g) in layers {
            self.qwen4_gdn_recurrent(scratch_out, ssm, ssm, qkv, beta, g, num_k_heads, num_v_heads, rows, stream)?;
        }
        Ok(())
    }

    /// Wave 6A.4: Multi-lane GDN recurrent rollback in ONE launch across all lanes needing rollback.
    /// Each item is `(ssm, qkv, beta, g, rows)`.
    fn qwen4_gdn_recurrent_rollback_lanes(
        &self,
        scratch_out: DeviceBuf,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, usize)],
        num_k_heads: usize,
        num_v_heads: usize,
        stream: Stream,
    ) -> Result<()> {
        for &(ssm, qkv, beta, g, rows) in items {
            self.qwen4_gdn_recurrent(scratch_out, ssm, ssm, qkv, beta, g, num_k_heads, num_v_heads, rows, stream)?;
        }
        Ok(())
    }

    /// Fused `silu(g) * u` + FP8 GEMM (`y = W_fp8 @ (silu(g) * u)`), eliminating standalone `silu_mul`!
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_swiglu_rows(
        &self,
        y: DeviceBuf,
        g: DeviceBuf,
        u: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        self.silu_mul(g, g, u, rows * k_cols, stream)?;
        if rows == 1 {
            self.gemv_fp8(y, g, w_fp8, row_scales, n_rows, k_cols, stream)
        } else if rows <= 8 {
            self.gemm_fp8_rows_decode(y, g, w_fp8, row_scales, rows, n_rows, k_cols, stream)
        } else {
            self.gemm_fp8_rows(y, g, w_fp8, row_scales, rows, n_rows, k_cols, stream)
        }
    }

    /// Fused GDN `conv1d_silu` + `gdn_gate` in ONE launch (`rows <= 16`, kills 30 launches/step!).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv1d_silu_gate(
        &self,
        out: DeviceBuf,
        state: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        hist: Option<DeviceBuf>,
        beta_out: DeviceBuf,
        g_out: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        dim: usize,
        num_v_heads: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        self.qwen4_gdn_conv1d_silu(out, state, x, weight, hist, dim, rows, stream)?;
        self.qwen4_gdn_gate(beta_out, g_out, a_raw, b_raw, a_log, dt_bias, num_v_heads, rows, stream)
    }

    // --- Tsuki Pure-GPU Dreaming RL Kernels (optional; default Unsupported) ---

    #[allow(clippy::too_many_arguments)]
    fn tsuki_logits_logp_ent_top64(
        &self,
        _logits: DeviceBuf,
        _targets: DeviceBuf,
        _out_logp: DeviceBuf,
        _out_ent: Option<DeviceBuf>,
        _out_top_ids: Option<DeviceBuf>,
        _out_top_probs: Option<DeviceBuf>,
        _out_top_logits: Option<DeviceBuf>,
        _rows: usize,
        _vocab: usize,
        _need_top64: bool,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_logits_logp_ent_top64".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn tsuki_gemm_ab(
        &self,
        _c: DeviceBuf,
        _a: DeviceBuf,
        _b: DeviceBuf,
        _m: usize,
        _k: usize,
        _n: usize,
        _beta: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_gemm_ab".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn tsuki_gemm_atb_add(
        &self,
        _c: DeviceBuf,
        _a: DeviceBuf,
        _b: DeviceBuf,
        _m: usize,
        _k: usize,
        _n: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_gemm_atb_add".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn tsuki_gemm_abt_scale_add(
        &self,
        _c: DeviceBuf,
        _a: DeviceBuf,
        _b: DeviceBuf,
        _m: usize,
        _k: usize,
        _n: usize,
        _alpha: f32,
        _beta: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_gemm_abt_scale_add".into()))
    }

    fn tsuki_bf16_to_f32(
        &self,
        _out: DeviceBuf,
        _inp: DeviceBuf,
        _n: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_bf16_to_f32".into()))
    }

    /// Unpacks a row-scaled FP8 E4M3FN dense weight (`w [n_rows, k_cols]` u8 + `row_scales [n_rows]` f32)
    /// into F32 `out [n_rows, k_cols]`. Lets a Tsuki dream run on a live server's FP8 dense weights.
    fn tsuki_fp8_to_f32(
        &self,
        _out: DeviceBuf,
        _w: DeviceBuf,
        _row_scales: DeviceBuf,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_fp8_to_f32".into()))
    }

    /// Monotonic device-allocation watermark: every buffer allocated after this call has an id
    /// `>=` the returned value. `0` on backends that do not track it.
    fn alloc_mark(&self) -> u64 {
        0
    }

    /// Switches the opt-in native NVFP4 MoE prefill path (`SMALLTIDE_MOE_NATIVE=1`, which quantizes
    /// activations to 4 bits) on or off and returns the previous setting. A Tsuki dream needs the
    /// exact-activation path: with 4-bit activations a tiny weight update does not move the output
    /// smoothly, so neither its KL guard nor its gradients are meaningful.
    fn set_moe_native(&self, _on: bool) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn tsuki_elem_prep(
        &self,
        _out: DeviceBuf,
        _a: DeviceBuf,
        _b: Option<DeviceBuf>,
        _c: Option<DeviceBuf>,
        _row_scale: Option<DeviceBuf>,
        _rows: usize,
        _dim: usize,
        _scalar: f32,
        _mode: u32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_elem_prep".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn tsuki_moe_router_dy(
        &self,
        _dy_rt: DeviceBuf,
        _moe_tmp: DeviceBuf,
        _route: DeviceBuf,
        _dh_coda: DeviceBuf,
        _mlp_sconv: DeviceBuf,
        _row_sw: Option<DeviceBuf>,
        _rows: usize,
        _h: usize,
        _n_exp: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_moe_router_dy".into()))
    }

    /// Frozen-selection router: recomputes the 8 routing weights of each row for the expert ids
    /// in `fixed_ids [rows, 8]` (a recorded reference pass) instead of re-picking the Top-8.
    #[allow(clippy::too_many_arguments)]
    fn tsuki_router_fixed8_rows(
        &self,
        _route: DeviceBuf,
        _logits: DeviceBuf,
        _fixed_ids: DeviceBuf,
        _route_scale: f32,
        _rows: usize,
        _n_exp: usize,
        _row_stride_words: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_router_fixed8_rows".into()))
    }

    // --- Method-B relay (token-local VJP of one layer; kernels/tsuki_ops.cuh section 9) ---

    /// Raw (gate, up) pre-activations `gu[P, 2*inter]` of the routed experts for `x[rows, hidden]`.
    fn tsuki_moe_vjp_w13_fwd(&self, _gu: DeviceBuf, _x: DeviceBuf, _pool: DeviceBuf, _desc: DeviceBuf, _gp: GroupedMoeParams, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_moe_vjp_w13_fwd".into()))
    }

    /// `W2^T gy` per routed pair; writes the pair alignments and turns `gu` into the gradient of
    /// the W13 products.
    #[allow(clippy::too_many_arguments)]
    fn tsuki_moe_vjp_w2t(&self, _gu: DeviceBuf, _align: DeviceBuf, _gy: DeviceBuf, _route: DeviceBuf, _pool: DeviceBuf, _desc: DeviceBuf, _gp: GroupedMoeParams, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_moe_vjp_w2t".into()))
    }

    /// `gx_pair[P, hidden] = W13^T gu`.
    fn tsuki_moe_vjp_w13t(&self, _gx_pair: DeviceBuf, _gu: DeviceBuf, _pool: DeviceBuf, _desc: DeviceBuf, _gp: GroupedMoeParams, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_moe_vjp_w13t".into()))
    }

    /// Sums the 8 pair gradients of each row and adds the routing-weight term; optionally writes
    /// the router target `dy_rt[rows, n_exp]`.
    #[allow(clippy::too_many_arguments)]
    fn tsuki_moe_vjp_finish(
        &self,
        _out: Option<DeviceBuf>,
        _dy_rt: Option<DeviceBuf>,
        _gx_pair: DeviceBuf,
        _align: DeviceBuf,
        _route: DeviceBuf,
        _logits: DeviceBuf,
        _router_w: DeviceBuf,
        _row_sw: Option<DeviceBuf>,
        _rows: usize,
        _hidden: usize,
        _n_exp: usize,
        _n_strips: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_moe_vjp_finish".into()))
    }

    /// Transpose of `rms_norm` at input `x` with weight `w`.
    #[allow(clippy::too_many_arguments)]
    fn tsuki_rmsnorm_vjp(&self, _out: DeviceBuf, _g: DeviceBuf, _x: DeviceBuf, _w: DeviceBuf, _rows: usize, _hidden: usize, _eps: f32, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_rmsnorm_vjp".into()))
    }

    /// Residual mix over up to 5 separately addressed `[rows, hidden]` states (last = `cur`).
    #[allow(clippy::too_many_arguments)]
    fn tsuki_mix_ptrs_fwd(&self, _out: DeviceBuf, _states: &[DeviceBuf], _query: DeviceBuf, _rows: usize, _hidden: usize, _eps: f32, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_mix_ptrs_fwd".into()))
    }

    /// Transpose of `tsuki_mix_ptrs_fwd`: `grads[s] += d out / d states[s]^T g` (`None` skips).
    #[allow(clippy::too_many_arguments)]
    fn tsuki_mix_ptrs_vjp(&self, _g: DeviceBuf, _states: &[DeviceBuf], _grads: &[Option<DeviceBuf>], _query: DeviceBuf, _rows: usize, _hidden: usize, _eps: f32, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_mix_ptrs_vjp".into()))
    }

    /// Tsuki `--attn-query-targets` helper for Inkling-2-Mini: pulls `u [rows, n_q_heads, 128]` (cotangent of the
    /// attention output before the gate) back to the raw `wq` output `q_raw`, through the attention
    /// softmax, tau, the per-head L2 clip and `q_scale`. K / V cache, relative bias and sinks are fixed.
    #[allow(clippy::too_many_arguments)]
    fn inkling2_query_vjp(&self, _dq: DeviceBuf, _u: DeviceBuf, _q_raw: DeviceBuf, _q_scale: DeviceBuf, _k_cache: DeviceBuf, _k_scales: DeviceBuf, _v_cache: DeviceBuf, _v_scales: DeviceBuf, _rel_table: Option<DeviceBuf>, _sinks: Option<DeviceBuf>, _pp: PrefillAttnParams, _threshold: f32, _tau: Option<(f32, f32)>, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("inkling2_query_vjp".into()))
    }

    /// `y[i] += a * x[i]`.
    fn tsuki_axpy(&self, _y: DeviceBuf, _x: DeviceBuf, _a: f32, _n: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("tsuki_axpy".into()))
    }

    // --- NemoChonk (Mistral 5 Nano / Flash) kernels ---

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_rmsnorm(
        &self,
        _out: DeviceBuf,
        _streams: DeviceBuf,
        _alpha: [f32; 3],
        _norm_w: Option<DeviceBuf>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_read_rmsnorm".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_dual_rmsnorm(
        &self,
        _out_a: DeviceBuf,
        _out_b: DeviceBuf,
        _streams: DeviceBuf,
        _alpha_a: [f32; 3],
        _norm_w_a: DeviceBuf,
        _alpha_b: [f32; 3],
        _norm_w_b: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_read_dual_rmsnorm".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write(
        &self,
        _streams: DeviceBuf,
        _update: DeviceBuf,
        _add_update2: Option<DeviceBuf>,
        _gamma: [f32; 3],
        _w: [f32; 3],
        _rows: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_write".into()))
    }

    /// Fused `nemochonk_wide_write` + immediately following `nemochonk_wide_read_rmsnorm`.
    /// Default fallback issues the two ops sequentially (preserving HIP/CPU compatibility).
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_rmsnorm(
        &self,
        out: DeviceBuf,
        streams: DeviceBuf,
        update: DeviceBuf,
        add_update2: Option<DeviceBuf>,
        gamma: [f32; 3],
        w: [f32; 3],
        alpha: [f32; 3],
        norm_w: Option<DeviceBuf>,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        self.nemochonk_wide_write(streams, update, add_update2, gamma, w, rows, hidden, stream)?;
        self.nemochonk_wide_read_rmsnorm(out, streams, alpha, norm_w, rows, hidden, eps, stream)
    }

    /// Fused `nemochonk_wide_write` + immediately following `nemochonk_wide_read_dual_rmsnorm`.
    /// Default fallback issues the two ops sequentially (preserving HIP/CPU compatibility).
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_dual_rmsnorm(
        &self,
        out_a: DeviceBuf,
        out_b: DeviceBuf,
        streams: DeviceBuf,
        update: DeviceBuf,
        add_update2: Option<DeviceBuf>,
        gamma: [f32; 3],
        w: [f32; 3],
        alpha_a: [f32; 3],
        norm_w_a: DeviceBuf,
        alpha_b: [f32; 3],
        norm_w_b: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        self.nemochonk_wide_write(streams, update, add_update2, gamma, w, rows, hidden, stream)?;
        self.nemochonk_wide_read_dual_rmsnorm(
            out_a, out_b, streams, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream,
        )
    }

    /// True when the backend supports BF16 `streams` residual buffers for NemoChonk.
    fn supports_nemochonk_bf16_streams(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_repeat_hc_bf16(
        &self,
        _out_bf16: DeviceBuf,
        _emb: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_repeat_hc_bf16".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_rmsnorm_bf16s(
        &self,
        _out: DeviceBuf,
        _streams_bf16: DeviceBuf,
        _alpha: [f32; 3],
        _norm_w: Option<DeviceBuf>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_read_rmsnorm_bf16s".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_dual_rmsnorm_bf16s(
        &self,
        _out_a: DeviceBuf,
        _out_b: DeviceBuf,
        _streams_bf16: DeviceBuf,
        _alpha_a: [f32; 3],
        _norm_w_a: DeviceBuf,
        _alpha_b: [f32; 3],
        _norm_w_b: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_read_dual_rmsnorm_bf16s".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_rmsnorm_bf16s(
        &self,
        _out: DeviceBuf,
        _streams_bf16: DeviceBuf,
        _update: DeviceBuf,
        _add_update2: Option<DeviceBuf>,
        _gamma: [f32; 3],
        _w: [f32; 3],
        _alpha: [f32; 3],
        _norm_w: Option<DeviceBuf>,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_write_read_rmsnorm_bf16s".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_dual_rmsnorm_bf16s(
        &self,
        _out_a: DeviceBuf,
        _out_b: DeviceBuf,
        _streams_bf16: DeviceBuf,
        _update: DeviceBuf,
        _add_update2: Option<DeviceBuf>,
        _gamma: [f32; 3],
        _w: [f32; 3],
        _alpha_a: [f32; 3],
        _norm_w_a: DeviceBuf,
        _alpha_b: [f32; 3],
        _norm_w_b: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_write_read_dual_rmsnorm_bf16s".into()))
    }

    fn supports_lmhead_q4_cert(&self) -> bool {
        false
    }

    fn supports_lmhead_q4_cert_bf16(&self) -> bool {
        false
    }

    fn supports_bf16_pico12(&self) -> bool {
        false
    }

    /// Computes a 256-bin histogram of nonzero 8-bit exponents for a BF16 weight tensor.
    /// Caller must zero `hist256` (256 u32s) before launching.
    fn bf16_pico12_hist(
        &self,
        _hist256: DeviceBuf,
        _w_bf16: DeviceBuf,
        _n_elems: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("bf16_pico12_hist".into()))
    }

    /// Single-pass per-row palette classifier + 2x256-bin exponent histogram for `pico12 v2`.
    /// Rows whose max nonzero exponent `< exp_thresh` get bit `1` in `row_pal_bits` and use bins `[256..512)`.
    /// Caller must zero `hist512` (512 u32s) and `row_pal_bits` (`ceil(n_rows / 32)` u32s) before launch.
    #[allow(clippy::too_many_arguments)]
    fn bf16_pico12_row_classify_hist(
        &self,
        _hist512: DeviceBuf,
        _row_pal_bits: DeviceBuf,
        _w_bf16: DeviceBuf,
        _n_rows: usize,
        _k_cols: usize,
        _exp_thresh: u32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported(
            "bf16_pico12_row_classify_hist".into(),
        ))
    }

    /// Counts `nib == 15` outliers per 16-row tile into `tile_cnt[n_rows / 16]` for CSR packing.
    #[allow(clippy::too_many_arguments)]
    fn bf16_pico12_count_tile_outliers(
        &self,
        _tile_cnt: DeviceBuf,
        _row_pal_bits: Option<DeviceBuf>,
        _exp_to_nib0: &[u8; 256],
        _exp_to_nib1: &[u8; 256],
        _w_bf16: DeviceBuf,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported(
            "bf16_pico12_count_tile_outliers".into(),
        ))
    }

    /// Packs a BF16 `[n_rows, k_cols]` weight tensor (`n_rows % 16 == 0`, `k_cols % 32 == 0`)
    /// into the lossless 12-bit 2-plane `pico12 v2` format (`lo_bytes`, `hi_nibs`, fused CSR outliers).
    #[allow(clippy::too_many_arguments)]
    fn bf16_pico12_pack(
        &self,
        _lo_bytes: DeviceBuf,
        _hi_nibs: DeviceBuf,
        _row_pal_bits: Option<DeviceBuf>,
        _tile_off: Option<DeviceBuf>,
        _out_rc: Option<DeviceBuf>,
        _out_val: Option<DeviceBuf>,
        _exp_to_nib0: &[u8; 256],
        _exp_to_nib1: &[u8; 256],
        _w_bf16: DeviceBuf,
        _n_rows: usize,
        _k_cols: usize,
        _max_outliers: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("bf16_pico12_pack".into()))
    }

    /// Multi-segment lossless 12-bit BF16 (`pico12`) Tensor Core decode/verify GEMV (`1 <= rows <= 16`).
    fn gemv_multi_bf16_pico12_rows(
        &self,
        _segs: &[Bf16Pico12Segment],
        _rows: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported(
            "gemv_multi_bf16_pico12_rows".into(),
        ))
    }

    /// Builds a 0-ULP mathematically certified unsigned Q4 block-64 sidecar
    /// `(q4_w, q4_meta, q4_row_norms)` from an FP8 E4M3FN `[n_rows, k_cols]` weight matrix
    /// and `row_scales[n_rows]`.
    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_cert_pack(
        &self,
        _q4_w: DeviceBuf,
        _q4_meta: DeviceBuf,
        _q4_row_norms: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q4_cert_pack".into()))
    }

    /// Builds a 0-ULP mathematically certified unsigned Q4 block-64 sidecar
    /// `(q4_w, q4_meta, q4_row_norms)` from a native BF16 `[n_rows, k_cols]` weight matrix.
    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_cert_pack_bf16(
        &self,
        _q4_w: DeviceBuf,
        _q4_meta: DeviceBuf,
        _q4_row_norms: DeviceBuf,
        _w_bf16: DeviceBuf,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q4_cert_pack_bf16".into()))
    }

    /// Runs the Wave 10L-2 Q4 block-64 Cauchy-Schwarz certified `lm_head` + top-1 exact FP8 rescore
    /// + sparse FP8 rescore pipeline (`rows = 1..=16`). Writes exact FP8 logits for every token with
    /// `z_exact >= max_z_exact - margin` and `-INFINITY` for all rejected tokens.
    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_cert_rows(
        &self,
        _logits_out: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _q4_w: DeviceBuf,
        _q4_meta: DeviceBuf,
        _q4_row_norms: DeviceBuf,
        _cand_ids: DeviceBuf,
        _cand_count: DeviceBuf,
        _best_lb_bits: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _max_cand: usize,
        _margin: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q4_cert_rows".into()))
    }

    /// Wave 12.2: Exact BF16 variant of `lmhead_q4_cert_rows` (`rows = 1..=16`).
    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_cert_rows_bf16(
        &self,
        _logits_out: DeviceBuf,
        _x: DeviceBuf,
        _w_bf16: DeviceBuf,
        _q4_w: DeviceBuf,
        _q4_meta: DeviceBuf,
        _q4_row_norms: DeviceBuf,
        _cand_ids: DeviceBuf,
        _cand_count: DeviceBuf,
        _best_lb_bits: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _max_cand: usize,
        _margin: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q4_cert_rows_bf16".into()))
    }

    /// Reuses the first `n_rows` (`draft_vocab`, e.g. `32,768`) rows of `LmHeadQ4Cert`'s block-64
    /// Q4 sidecar to compute greedy MTP draft argmax (`rows = 1..=8`) with zero `ub` write and
    /// zero FP8 rescore.
    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_draft_argmax(
        &self,
        _out_ids: DeviceBuf,
        _x: DeviceBuf,
        _q4_w: DeviceBuf,
        _q4_meta: DeviceBuf,
        _best_lb_bits: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q4_draft_argmax".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn lmhead_q2_draft_pack_bf16(
        &self,
        _q2_w: DeviceBuf,
        _q2_meta: DeviceBuf,
        _w_bf16: DeviceBuf,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q2_draft_pack_bf16".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn lmhead_q2_draft_pack_fp8(
        &self,
        _q2_w: DeviceBuf,
        _q2_meta: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q2_draft_pack_fp8".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn lmhead_q2_draft_argmax_bf16(
        &self,
        _out_ids: DeviceBuf,
        _x: DeviceBuf,
        _w_bf16: DeviceBuf,
        _q2_w: DeviceBuf,
        _q2_meta: DeviceBuf,
        _best_lb_bits: DeviceBuf,
        _q2_buckets: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q2_draft_argmax_bf16".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn lmhead_q2_draft_argmax_fp8(
        &self,
        _out_ids: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _q2_w: DeviceBuf,
        _q2_meta: DeviceBuf,
        _best_lb_bits: DeviceBuf,
        _q2_buckets: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q2_draft_argmax_fp8".into()))
    }

    /// Wave 3.1: Reuses `LmHeadQ4Cert`'s block-64 Q4 sidecar (+0 B extra VRAM) to score
    /// `[0, draft_vocab) U [spec_start, spec_end)` and produce exact FP8-rescored Top-16
    /// sorted descending in `out_val` / `out_idx` (`rows = 1..=7`).
    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_draft_topk16(
        &self,
        _out_val: DeviceBuf,
        _out_idx: DeviceBuf,
        _scratch: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _q4_w: DeviceBuf,
        _q4_meta: DeviceBuf,
        _best_lb_bits: DeviceBuf,
        _rows: usize,
        _draft_vocab: usize,
        _spec_start: usize,
        _spec_end: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q4_draft_topk16".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_draft_topk16_bf16(
        &self,
        _out_val: DeviceBuf,
        _out_idx: DeviceBuf,
        _scratch: DeviceBuf,
        _x: DeviceBuf,
        _w_bf16: DeviceBuf,
        _q4_w: DeviceBuf,
        _q4_meta: DeviceBuf,
        _best_lb_bits: DeviceBuf,
        _rows: usize,
        _draft_vocab: usize,
        _spec_start: usize,
        _spec_end: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("lmhead_q4_draft_topk16_bf16".into()))
    }

    /// Wave 10.3: GPU DFlash2 pairwise Markov codebook chain selector (1 warp/lane, zero SMEM).
    fn supports_dflash2_gpu_select_chain(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn dflash2_select_chain_gpu(
        &self,
        _out_ids: DeviceBuf,
        _out_confs: DeviceBuf,
        _anchors: DeviceBuf,
        _topk_val: DeviceBuf,
        _topk_idx: DeviceBuf,
        _h_proj: DeviceBuf,
        _pred_cb: DeviceBuf,
        _succ_cb: DeviceBuf,
        _bs: usize,
        _n_draft: usize,
        _rank: usize,
        _top_k: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dflash2_select_chain_gpu".into()))
    }

    /// Wave 11C.2: GPU sampled DFlash2 pairwise Markov codebook chain selector.
    #[allow(clippy::too_many_arguments)]
    fn dflash2_select_chain_sampled_gpu(
        &self,
        _out_ids: DeviceBuf,
        _out_confs: DeviceBuf,
        _out_q_ids: DeviceBuf,
        _out_q_probs: DeviceBuf,
        _cfg_dev: DeviceBuf,
        _topk_val: DeviceBuf,
        _topk_idx: DeviceBuf,
        _h_proj: DeviceBuf,
        _pred_cb: DeviceBuf,
        _succ_cb: DeviceBuf,
        _n_draft: usize,
        _rank: usize,
        _top_k: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("dflash2_select_chain_sampled_gpu".into()))
    }

    fn supports_nemochonk_fused_rms_quant(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_rmsnorm_quant_bf16s(
        &self,
        _out_f32: Option<DeviceBuf>,
        _out_fp8: Option<(DeviceBuf, DeviceBuf)>,
        _out_bf16: Option<DeviceBuf>,
        _streams_bf16: DeviceBuf,
        _update: DeviceBuf,
        _add_update2: Option<DeviceBuf>,
        _gamma: [f32; 3],
        _w: [f32; 3],
        _alpha: [f32; 3],
        _norm_w: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_write_read_rmsnorm_quant_bf16s".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s(
        &self,
        _out_a_f32: Option<DeviceBuf>,
        _out_a_fp8: Option<(DeviceBuf, DeviceBuf)>,
        _out_a_bf16: Option<DeviceBuf>,
        _out_b_f32: Option<DeviceBuf>,
        _out_b_fp8: Option<(DeviceBuf, DeviceBuf)>,
        _out_b_bf16: Option<DeviceBuf>,
        _streams_bf16: DeviceBuf,
        _update: DeviceBuf,
        _add_update2: Option<DeviceBuf>,
        _gamma: [f32; 3],
        _w: [f32; 3],
        _alpha_a: [f32; 3],
        _norm_w_a: DeviceBuf,
        _alpha_b: [f32; 3],
        _norm_w_b: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s".into()))
    }

    /// Wave 10K-2: whether the backend supports BF16 `sub_out` (`update` / `add_update2`) inputs in
    /// `nemochonk_wide_write_read(_dual)_rmsnorm_quant_bf16s_ubf16` and BF16 `gemm_fp8_e4m3_3s` outputs.
    fn supports_nemochonk_subout_bf16(&self) -> bool {
        false
    }

    /// Wave 10K-2: whether the backend supports fused `gemm_fp8_e4m3_3s_clamped_relu2_bf16` +
    /// vectorized `bf16_to_fp8_rows`.
    fn supports_nemochonk_fused_w1_relu2_bf16(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
        &self,
        _out_f32: Option<DeviceBuf>,
        _out_fp8: Option<(DeviceBuf, DeviceBuf)>,
        _out_bf16: Option<DeviceBuf>,
        _streams_bf16: DeviceBuf,
        _update_bf16: DeviceBuf,
        _add_update2_bf16: Option<DeviceBuf>,
        _gamma: [f32; 3],
        _w: [f32; 3],
        _alpha: [f32; 3],
        _norm_w: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s_ubf16(
        &self,
        _out_a_f32: Option<DeviceBuf>,
        _out_a_fp8: Option<(DeviceBuf, DeviceBuf)>,
        _out_a_bf16: Option<DeviceBuf>,
        _out_b_f32: Option<DeviceBuf>,
        _out_b_fp8: Option<(DeviceBuf, DeviceBuf)>,
        _out_b_bf16: Option<DeviceBuf>,
        _streams_bf16: DeviceBuf,
        _update_bf16: DeviceBuf,
        _add_update2_bf16: Option<DeviceBuf>,
        _gamma: [f32; 3],
        _w: [f32; 3],
        _alpha_a: [f32; 3],
        _norm_w_a: DeviceBuf,
        _alpha_b: [f32; 3],
        _norm_w_b: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s_ubf16".into()))
    }

    /// Wave 10K-2 Part A: fused `clamped_relu2(x, clamp_scale) -> FP8` + dense FP8 prefill GEMM writing BF16.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_rows_from_relu2_bf16(
        &self,
        _y_bf16: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _clamp_scale: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 10K-2 Part B: pre-quantized FP8 `gemm_fp8_e4m3_3s` with fused `clamped_relu2(clamp_scale) -> BF16` epilogue.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_prequant_rows_clamped_relu2_bf16(
        &self,
        _y_bf16: DeviceBuf,
        _x8: DeviceBuf,
        _x_scales: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _clamp_scale: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 5C: returns true when `gemm_bf16w_fp8x_dual_f32` is available (eliminates redundant BF16 act writes).
    fn supports_gemm_bf16w_fp8x(&self) -> bool {
        false
    }

    /// Wave 5C: Fused BF16-weight x FP8-activation GEMM (single or dual output) writing FP32 outputs.
    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16w_fp8x_dual_f32(
        &self,
        _y0: DeviceBuf,
        _y1: Option<DeviceBuf>,
        _x8: DeviceBuf,
        _x_scales: DeviceBuf,
        _w0_bf16: DeviceBuf,
        _w1_bf16: Option<DeviceBuf>,
        _rows: usize,
        _n0: usize,
        _n1: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 4B: pre-quantized FP8 TMA GEMM with fused `clamped_relu2(clamp_scale) -> FP8 E4M3FN` (constant scale).
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_prequant_rows_clamped_relu2_fp8(
        &self,
        _y_fp8: DeviceBuf,
        _y_scales: DeviceBuf,
        _x8: DeviceBuf,
        _x_scales: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _clamp_scale: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 10K-2 Part B: vectorized `bf16_to_fp8_rows` + pre-quantized FP8 GEMM (`out_bf16` selects BF16 or F32 output).
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_rows_from_bf16_out_fmt(
        &self,
        _y: DeviceBuf,
        _x_bf16: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _out_bf16: bool,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Pre-quantized FP8 multi-projection GEMM (`x8 [rows, k_cols]` E4M3FN + `x_scales [rows]` F32).
    /// Skips calling `f32_to_fp8_rows`. Returns `Ok(false)` when unsupported.
    fn gemm_fp8_prequant_multi_rows_out_fmt(
        &self,
        _x8: DeviceBuf,
        _x_scales: DeviceBuf,
        _outs: &[(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)],
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Pre-quantized BF16 GEMM (`xb [rows, k_cols]` BF16). Skips calling `f32_to_bf16`.
    /// Returns `Ok(false)` when unsupported.
    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_prequant_rows(
        &self,
        _y: DeviceBuf,
        _xb: DeviceBuf,
        _w_bf16: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Shared-input multi-projection BF16 GEMM for `rows > 64`: converts `x -> xb` ONCE and runs
    /// staged BF16 GEMM for every `(y, w_bf16, n_rows)`. Returns `Ok(false)` when unsupported.
    fn gemm_bf16_multi_rows(
        &self,
        _x: DeviceBuf,
        _outs: &[(DeviceBuf, DeviceBuf, usize)],
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 12.3: Returns `true` when BF16-only fused `wide_write_read_rmsnorm_quant` is available.
    fn supports_nemochonk_fused_rms_quant_bf16(&self) -> bool {
        false
    }

    /// Wave 12.3: Returns `true` when BF16 3-stage `gemm_bf16_3s_clamped_relu2_bf16` is available.
    fn supports_nemochonk_fused_w1_relu2_bf16_dense(&self) -> bool {
        false
    }

    /// Wave 12.3: Pre-quantized BF16 GEMM (`xb` BF16 -> `y` FP32 or BF16).
    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_prequant_rows_out_fmt(
        &self,
        _y: DeviceBuf,
        _xb: DeviceBuf,
        _w_bf16: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _out_bf16: bool,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 12.3: Pre-quantized BF16 GEMM with fused `clamped_relu2` epilogue writing BF16.
    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_prequant_rows_clamped_relu2_bf16(
        &self,
        _y_bf16: DeviceBuf,
        _xb: DeviceBuf,
        _w_bf16: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _clamp_scale: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 12.3: BF16 GEMM reading FP32 `x` and writing BF16 `y`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_bf16_rows_bf16_out(
        &self,
        _y_bf16: DeviceBuf,
        _x: DeviceBuf,
        _w_bf16: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_clamped_relu2(
        &self,
        _out: DeviceBuf,
        _x: DeviceBuf,
        _n: usize,
        _clamp_scale: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_clamped_relu2".into()))
    }

    /// Fused FP8 decode GEMM (`2 <= rows <= 8`) + `clamped_relu2(clamp_scale)` epilogue.
    /// Default fallback runs `gemm_fp8_rows_decode` + `nemochonk_clamped_relu2`.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_rows_decode_relu2(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        self.gemm_fp8_rows_decode(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream)?;
        self.nemochonk_clamped_relu2(y, y, rows * n_rows, clamp_scale, stream)
    }

    /// True if this backend supports neuron-major sparse FP8 W2 (`W_T[k_cols, n_rows]`) decode + prefill.
    fn supports_fp8_sparse_w2(&self) -> bool {
        false
    }

    /// Fused FP8 decode W1 (`1 <= rows <= 8`) + `clamped_relu2` + pre-built active-neuron index
    /// (`nz_meta[0] = nnz`, `nz_meta[1..1+nnz] = active_k`) for downstream `gemm_fp8_w2_sparse`.
    /// Also resets `next_nz_meta[0] = 0` (ping-pong) and zeroes `zero_y[0..rows * zero_n]` in parallel.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_rows_decode_relu2_idx(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        _nz_meta: DeviceBuf,
        _next_nz_meta: Option<DeviceBuf>,
        _zero_y: Option<DeviceBuf>,
        _zero_n: usize,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        self.gemm_fp8_rows_decode_relu2(y, x, w_fp8, row_scales, rows, n_rows, k_cols, clamp_scale, stream)
    }

    /// Neuron-major sparse FP8 W2 decode (`W_T[k_cols, n_rows]`, `1 <= rows <= 8`): skips zero neurons
    /// using `nz_meta` BEFORE touching `x` or `W_T` in VRAM.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_w2_sparse(
        &self,
        _y: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8_nm: DeviceBuf,
        _row_scales: DeviceBuf,
        _nz_meta: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("gemm_fp8_w2_sparse".into()))
    }

    /// Neuron-major dense FP8 prefill GEMM (`Y[rows, n_rows] = X[rows, k_cols] @ W_T[k_cols, n_rows]`).
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_nt_rows(
        &self,
        _y: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8_nm: DeviceBuf,
        _row_scales: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("gemm_fp8_nt_rows".into()))
    }

    /// Fused `clamped_relu2(x, clamp_scale) -> FP8 E4M3` + dense FP8 prefill GEMM (`rows > 64`).
    /// Returns `Ok(true)` if the fused path executed (caller skips standalone `clamped_relu2` + `gemm_fp8_rows`),
    /// or `Ok(false)` to fall back to separate kernels.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_rows_from_relu2(
        &self,
        _y: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _clamp_scale: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Fused `clamped_relu2(x, clamp_scale) -> FP8 E4M3` + neuron-major FP8 prefill GEMM (`rows > 64`).
    /// Returns `Ok(true)` if executed, `Ok(false)` to fall back to separate kernels.
    #[allow(clippy::too_many_arguments)]
    fn gemm_fp8_nt_rows_from_relu2(
        &self,
        _y: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8_nm: DeviceBuf,
        _row_scales: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _clamp_scale: f32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent(
        &self,
        _out: DeviceBuf,
        _state_out: DeviceBuf,
        _state_in: DeviceBuf,
        _qkv_conv: DeviceBuf,
        _a_raw: DeviceBuf,
        _b_raw: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _num_heads: usize,
        _num_householder: usize,
        _decay_lower_bound: f32,
        _rows: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_gdp_recurrent".into()))
    }

    /// Batched single-row GDP recurrence across `states.len()` lanes (in-place state update per lane).
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent_batch(
        &self,
        out: DeviceBuf,
        states: &[DeviceBuf],
        qkv_conv: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        stream: Stream,
    ) -> Result<()> {
        let qkv_dim = num_heads * 128 + num_heads * num_householder * (128 + 64);
        let out_dim = num_heads * 64;
        let b_dim = num_heads * num_householder;
        for (b, &st) in states.iter().enumerate() {
            self.nemochonk_gdp_recurrent(
                out.slice(b * out_dim * 4, out_dim * 4),
                st,
                st,
                qkv_conv.slice(b * qkv_dim * 4, qkv_dim * 4),
                a_raw.slice(b * num_heads * 4, num_heads * 4),
                b_raw.slice(b * b_dim * 4, b_dim * 4),
                a_log,
                dt_bias,
                num_heads,
                num_householder,
                decay_lower_bound,
                1,
                stream,
            )?;
        }
        Ok(())
    }

    /// True when the backend supports fusing causal k=4 conv1d + SiLU directly inside the
    /// BF16 chunkwise-WY + recurrent GDP kernel (`smalltide_nemochonk_gdp_conv_fused_bf16_v32`).
    fn supports_nemochonk_gdp_conv_fused(&self) -> bool {
        false
    }

    /// Fused causal k=4 conv1d + SiLU + chunkwise WY + recurrent GDP reading raw BF16
    /// `qkv_bf16` (`[rows, 16896] BF16`). Returns `Ok(false)` when unsupported or ineligible.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_conv_prefill_bf16(
        &self,
        _out: DeviceBuf,
        _state_out: DeviceBuf,
        _state_in: DeviceBuf,
        _conv_state_out: DeviceBuf,
        _conv_state_in: DeviceBuf,
        _qkv_bf16: DeviceBuf,
        _conv_weight: DeviceBuf,
        _a_raw: DeviceBuf,
        _b_raw: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _num_heads: usize,
        _num_householder: usize,
        _conv_kernel: usize,
        _decay_lower_bound: f32,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// True when the backend has all kernels and flags required for the BF16 `gdp_qkv` prefill pipeline.
    fn supports_gdp_qkv_bf16(&self) -> bool {
        false
    }

    /// Chunkwise WY Tensor Core GDP prefill reading BF16 `qkv_conv_bf16` (`[rows, 16896] BF16`).
    /// Returns `Ok(false)` when unsupported or ineligible.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_prefill_wy_bf16(
        &self,
        _out: DeviceBuf,
        _state_out: DeviceBuf,
        _state_in: DeviceBuf,
        _qkv_conv_bf16: DeviceBuf,
        _a_raw: DeviceBuf,
        _b_raw: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _wy_scratch: DeviceBuf,
        _num_heads: usize,
        _num_householder: usize,
        _decay_lower_bound: f32,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Chunkwise WY Tensor Core GDP prefill (`rows >= 64`, `H=24`, `P=3`), reusing caller-provided
    /// scratch (`>= rows * 61_536` bytes, zero extra VRAM!). Default fallback calls `nemochonk_gdp_recurrent`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_prefill_wy(
        &self,
        out: DeviceBuf,
        state_out: DeviceBuf,
        state_in: DeviceBuf,
        qkv_conv: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        _wy_scratch: DeviceBuf,
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        self.nemochonk_gdp_recurrent(
            out,
            state_out,
            state_in,
            qkv_conv,
            a_raw,
            b_raw,
            a_log,
            dt_bias,
            num_heads,
            num_householder,
            decay_lower_bound,
            rows,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent_rollback_batch(
        &self,
        _layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)],
        _num_heads: usize,
        _num_householder: usize,
        _decay_lower_bound: f32,
        _rows: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_gdp_recurrent_rollback_batch".into()))
    }

    /// Fused multi-lane GDP recurrent rollback across up to 8 rejected lanes and 32 layers in a
    /// single kernel launch. `shared_weights` holds `(a_log, dt_bias)` per layer; each entry of
    /// `lanes` holds `(per_layer_state_qkv_a_b, keep_rows)`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent_rollback_multi(
        &self,
        shared_weights: &[(DeviceBuf, DeviceBuf)],
        lanes: &[(&[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)], usize)],
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        stream: Stream,
    ) -> Result<()> {
        let mut combined = Vec::with_capacity(shared_weights.len());
        for &(per_layer, rows) in lanes {
            combined.clear();
            for (&(st, qkv, ar, br), &(al, db)) in per_layer.iter().zip(shared_weights.iter()) {
                combined.push((st, qkv, ar, br, al, db));
            }
            self.nemochonk_gdp_recurrent_rollback_batch(
                &combined,
                num_heads,
                num_householder,
                decay_lower_bound,
                rows,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_rmsnorm_gated(
        &self,
        _out: DeviceBuf,
        _o_in: DeviceBuf,
        _z_gate: DeviceBuf,
        _weight: DeviceBuf,
        _num_heads: usize,
        _head_dim: usize,
        _rows: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_gdp_rmsnorm_gated".into()))
    }

    fn supports_nemochonk_norm_fp8(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_rmsnorm_gated_fp8(
        &self,
        _out_fp8: DeviceBuf,
        _out_fp8_scale: DeviceBuf,
        _o_in: DeviceBuf,
        _z_gate: DeviceBuf,
        _weight: DeviceBuf,
        _num_heads: usize,
        _head_dim: usize,
        _rows: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_gdp_rmsnorm_gated_fp8".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_layernorm(
        &self,
        _out: DeviceBuf,
        _x: DeviceBuf,
        _weight: DeviceBuf,
        _bias: DeviceBuf,
        _rows: usize,
        _dim: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_layernorm".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_layernorm_fp8(
        &self,
        _out_fp8: DeviceBuf,
        _out_fp8_scale: DeviceBuf,
        _x: DeviceBuf,
        _weight: DeviceBuf,
        _bias: DeviceBuf,
        _rows: usize,
        _dim: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_layernorm_fp8".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_kv_store(
        &self,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _ik_cache: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _ik_raw: DeviceBuf,
        _k_ln_w: DeviceBuf,
        _k_ln_b: DeviceBuf,
        _page_table: DeviceBuf,
        _pos0: usize,
        _rows: usize,
        _ln_eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_kv_store".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_indexer_topk(
        &self,
        _scores_scratch: DeviceBuf,
        _topk_indices_out: DeviceBuf,
        _q_idx: DeviceBuf,
        _w_idx_raw: DeviceBuf,
        _ik_cache: DeviceBuf,
        _page_table: DeviceBuf,
        _pos0: usize,
        _rows: usize,
        _score_stride: usize,
        _topk: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_indexer_topk".into()))
    }

    fn supports_nemochonk_fp8_ik(&self) -> bool {
        false
    }

    /// True when the backend accelerates multi-lane `verify_batch` GDP & DSA ops with single-launch
    /// batched kernels (`B <= 8`).
    fn supports_nemochonk_verify_batch_kernels(&self) -> bool {
        false
    }

    /// Batched multi-row GDN causal depthwise conv1d (`k=4, d=1`) + SiLU across `lanes.len() <= 8` lanes.
    /// Each lane entry is `(out, state, hist, row_start, w_rows)`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdn_conv1d_silu_verify_batch(
        &self,
        lanes: &[(DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize, usize)],
        x: DeviceBuf,
        weight: DeviceBuf,
        dim: usize,
        stream: Stream,
    ) -> Result<()> {
        for &(out, state, hist, row_start, w_rows) in lanes {
            self.qwen4_gdn_conv1d_silu(
                out,
                state,
                x.slice(row_start * dim * 4, w_rows * dim * 4),
                weight,
                hist,
                dim,
                w_rows,
                stream,
            )?;
        }
        Ok(())
    }

    /// Batched multi-row GDP recurrence across `lanes.len() <= 8` lanes.
    /// Each lane entry is `(state_out, state_in, qkv_conv, a_raw, b_raw, row_start, w_rows)`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent_verify_batch(
        &self,
        out: DeviceBuf,
        lanes: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, usize, usize)],
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        stream: Stream,
    ) -> Result<()> {
        let out_dim = num_heads * 64;
        for &(st_out, st_in, qkv, ar, br, row_start, w_rows) in lanes {
            self.nemochonk_gdp_recurrent(
                out.slice(row_start * out_dim * 4, w_rows * out_dim * 4),
                st_out,
                st_in,
                qkv,
                ar,
                br,
                a_log,
                dt_bias,
                num_heads,
                num_householder,
                decay_lower_bound,
                w_rows,
                stream,
            )?;
        }
        Ok(())
    }

    /// Batched FP8 DSA KV + FP8 Indexer Key store across `lanes.len() <= 8` lanes.
    /// Each lane entry is `(page_table, pos_start, row_start, w_rows)`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_kv_store_fp8_verify_batch(
        &self,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        ik_cache: DeviceBuf,
        ik_scales: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        ik_raw: DeviceBuf,
        k_ln_w: DeviceBuf,
        k_ln_b: DeviceBuf,
        lanes: &[(DeviceBuf, usize, usize, usize)],
        ln_eps: f32,
        stream: Stream,
    ) -> Result<()> {
        for &(pt, pos_start, row_start, w_rows) in lanes {
            self.nemochonk_dsa_kv_store_fp8(
                k_cache,
                k_scales,
                v_cache,
                v_scales,
                ik_cache,
                ik_scales,
                k_in.slice(row_start * 256 * 4, w_rows * 256 * 4),
                v_in.slice(row_start * 256 * 4, w_rows * 256 * 4),
                ik_raw.slice(row_start * 128 * 4, w_rows * 128 * 4),
                k_ln_w,
                k_ln_b,
                pt,
                pos_start,
                w_rows,
                ln_eps,
                stream,
            )?;
        }
        Ok(())
    }

    /// Batched Sparse/Dense NoPE MQA Attention across `lanes.len() <= 8` lanes.
    /// Each lane entry is `(page_table, topk_indices, pos_start, row_start, w_rows, num_splits)`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_mqa_attn_verify_batch(
        &self,
        out: DeviceBuf,
        part_o: DeviceBuf,
        part_m: DeviceBuf,
        part_l: DeviceBuf,
        q: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        lanes: &[(DeviceBuf, Option<DeviceBuf>, usize, usize, usize, usize)],
        n_q_heads: usize,
        topk: usize,
        stream: Stream,
    ) -> Result<()> {
        let q_stride = n_q_heads * 256 * 4;
        for &(pt, tk, pos_start, row_start, w_rows, num_splits) in lanes {
            self.nemochonk_dsa_mqa_attn(
                out.slice(row_start * q_stride, w_rows * q_stride),
                part_o,
                part_m,
                part_l,
                q.slice(row_start * q_stride, w_rows * q_stride),
                k_cache,
                k_scales,
                v_cache,
                v_scales,
                pt,
                tk,
                n_q_heads,
                pos_start,
                w_rows,
                topk,
                num_splits,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_kv_store_fp8(
        &self,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _ik_cache: DeviceBuf,
        _ik_scales: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _ik_raw: DeviceBuf,
        _k_ln_w: DeviceBuf,
        _k_ln_b: DeviceBuf,
        _page_table: DeviceBuf,
        _pos0: usize,
        _rows: usize,
        _ln_eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_kv_store_fp8".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_indexer_topk_fp8(
        &self,
        _scores_scratch: DeviceBuf,
        _topk_indices_out: DeviceBuf,
        _q_idx: DeviceBuf,
        _w_idx_raw: DeviceBuf,
        _ik_cache: DeviceBuf,
        _ik_scales: DeviceBuf,
        _page_table: DeviceBuf,
        _pos0: usize,
        _rows: usize,
        _score_stride: usize,
        _topk: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_indexer_topk_fp8".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_mqa_attn(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_indices: Option<DeviceBuf>,
        _n_q_heads: usize,
        _pos0: usize,
        _rows: usize,
        _topk: usize,
        _num_splits: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_mqa_attn".into()))
    }

    /// Wave 12.1: Returns `true` when native BF16 DSA KV store & MQA attention kernels are loaded.
    fn supports_nemochonk_kv_bf16(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_kv_store_bf16(
        &self,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _ik_cache: DeviceBuf,
        _k_in: DeviceBuf,
        _v_in: DeviceBuf,
        _ik_raw: DeviceBuf,
        _k_ln_w: DeviceBuf,
        _k_ln_b: DeviceBuf,
        _page_table: DeviceBuf,
        _pos0: usize,
        _rows: usize,
        _ln_eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_kv_store_bf16".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_kv_store_bf16_verify_batch(
        &self,
        k_cache: DeviceBuf,
        v_cache: DeviceBuf,
        ik_cache: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        ik_raw: DeviceBuf,
        k_ln_w: DeviceBuf,
        k_ln_b: DeviceBuf,
        lanes: &[(DeviceBuf, usize, usize, usize)],
        ln_eps: f32,
        stream: Stream,
    ) -> Result<()> {
        for &(pt, pos_start, row_start, w_rows) in lanes {
            self.nemochonk_dsa_kv_store_bf16(
                k_cache,
                v_cache,
                ik_cache,
                k_in.slice(row_start * 256 * 4, w_rows * 256 * 4),
                v_in.slice(row_start * 256 * 4, w_rows * 256 * 4),
                ik_raw.slice(row_start * 128 * 4, w_rows * 128 * 4),
                k_ln_w,
                k_ln_b,
                pt,
                pos_start,
                w_rows,
                ln_eps,
                stream,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_mqa_attn_bf16(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_indices: Option<DeviceBuf>,
        _n_q_heads: usize,
        _pos0: usize,
        _rows: usize,
        _topk: usize,
        _num_splits: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_mqa_attn_bf16".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_mqa_attn_bf16_verify_batch(
        &self,
        out: DeviceBuf,
        part_o: DeviceBuf,
        part_m: DeviceBuf,
        part_l: DeviceBuf,
        q: DeviceBuf,
        k_cache: DeviceBuf,
        v_cache: DeviceBuf,
        lanes: &[(DeviceBuf, Option<DeviceBuf>, usize, usize, usize, usize)],
        n_q_heads: usize,
        topk: usize,
        stream: Stream,
    ) -> Result<()> {
        let q_stride = n_q_heads * 256 * 4;
        for &(pt, tk, pos_start, row_start, w_rows, num_splits) in lanes {
            self.nemochonk_dsa_mqa_attn_bf16(
                out.slice(row_start * q_stride, w_rows * q_stride),
                part_o,
                part_m,
                part_l,
                q.slice(row_start * q_stride, w_rows * q_stride),
                k_cache,
                v_cache,
                pt,
                tk,
                n_q_heads,
                pos_start,
                w_rows,
                topk,
                num_splits,
                stream,
            )?;
        }
        Ok(())
    }

    /// Returns true if the backend supports Wave 15B 2-branch beam tree-MTP kernels.
    fn supports_nemochonk_tree_mtp(&self) -> bool {
        false
    }

    /// 2-branch beam tree causal depthwise conv1d (`k=4, d=1`) + SiLU.
    /// `qkv_inout`: `[m_rows, conv_dim]` updated in place.
    /// `conv_state_in`: `[3, conv_dim]`.
    /// `conv_state_out_a`: optional `[3, conv_dim]` final Branch A state.
    /// `conv_hist_out`: optional `[3 + m_rows, conv_dim]` raw history for rollback of either branch.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdn_conv1d_silu_tree(
        &self,
        _qkv_inout: DeviceBuf,
        _conv_state_in: DeviceBuf,
        _conv_state_out_a: Option<DeviceBuf>,
        _conv_hist_out: Option<DeviceBuf>,
        _conv_w: DeviceBuf,
        _conv_dim: usize,
        _m_rows: usize,
        _branch_split: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_gdn_conv1d_silu_tree".into()))
    }

    /// Reconstructs post-commit 3-row conv state `[3, conv_dim]` from `conv_hist`.
    /// `win_branch`: `0` (Branch A) or `1` (Branch B). `acc_drafts`: accepted drafts after anchor `a0`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdn_conv1d_commit_tree(
        &self,
        _conv_state_out: DeviceBuf,
        _conv_hist: DeviceBuf,
        _conv_dim: usize,
        _win_branch: usize,
        _acc_drafts: usize,
        _branch_split: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_gdn_conv1d_commit_tree".into()))
    }

    /// 2-branch beam tree GDP recurrence (`m_rows <= 8`).
    /// Row `0` advances `state_in -> state_anchor_out`; Branch A (`1..branch_split`) writes `state_out_a`;
    /// Branch B (`branch_split..m_rows`) reloads `state_anchor_out`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent_tree(
        &self,
        _out: DeviceBuf,
        _state_in: DeviceBuf,
        _state_anchor_out: DeviceBuf,
        _state_out_a: Option<DeviceBuf>,
        _qkv: DeviceBuf,
        _a_in: DeviceBuf,
        _b_in: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _verify_qkv: Option<DeviceBuf>,
        _verify_a: Option<DeviceBuf>,
        _verify_b: Option<DeviceBuf>,
        _num_heads: usize,
        _num_householder: usize,
        _decay_lower_bound: f32,
        _m_rows: usize,
        _branch_split: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_gdp_recurrent_tree".into()))
    }

    /// Batched GDP tree commit across up to 32 layers per launch.
    /// Each entry: `(state_anchor, state_dst, verify_qkv, verify_a, verify_b, a_log, dt_bias)`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent_tree_commit_batch(
        &self,
        _layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)],
        _num_heads: usize,
        _num_householder: usize,
        _decay_lower_bound: f32,
        _start_row: usize,
        _n_steps: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_gdp_recurrent_tree_commit_batch".into()))
    }

    /// 2-branch beam tree FP8-KV DSA MQA attention (`rows <= 8`).
    /// `(tree_mask_packed >> (q_row * 8)) & 0xFF` gives the 8-bit visibility mask over `[pos0 .. pos0 + rows)`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_mqa_attn_tree(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_indices: Option<DeviceBuf>,
        _n_q_heads: usize,
        _pos0: usize,
        _rows: usize,
        _topk: usize,
        _num_splits: usize,
        _tree_mask_packed: u64,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_mqa_attn_tree".into()))
    }

    /// 2-branch beam tree native BF16-KV DSA MQA attention (`rows <= 8`).
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_mqa_attn_bf16_tree(
        &self,
        _out: DeviceBuf,
        _part_o: DeviceBuf,
        _part_m: DeviceBuf,
        _part_l: DeviceBuf,
        _q: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_indices: Option<DeviceBuf>,
        _n_q_heads: usize,
        _pos0: usize,
        _rows: usize,
        _topk: usize,
        _num_splits: usize,
        _tree_mask_packed: u64,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_mqa_attn_bf16_tree".into()))
    }

    /// Compacts accepted Branch B FP8 KV (+ optional FP8 indexer K) down to `[pos0 + 1 .. +n_copy)`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_kv_compact_fp8(
        &self,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _ik_cache: Option<DeviceBuf>,
        _ik_scales: Option<DeviceBuf>,
        _page_table: DeviceBuf,
        _pos0: usize,
        _branch_split: usize,
        _n_copy: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_kv_compact_fp8".into()))
    }

    /// Compacts accepted Branch B BF16 KV (+ optional FP16 indexer K) down to `[pos0 + 1 .. +n_copy)`.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_kv_compact_bf16(
        &self,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _ik_cache: Option<DeviceBuf>,
        _page_table: DeviceBuf,
        _pos0: usize,
        _branch_split: usize,
        _n_copy: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_dsa_kv_compact_bf16".into()))
    }

    /// Single-row GPU Top-2 argmax writing `[top1_id: u32, top2_id: u32]` (8 bytes) to `out_ids`.
    fn top2_row_f32(
        &self,
        _out_ids: DeviceBuf,
        _logits: DeviceBuf,
        _vocab: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("top2_row_f32".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_router_topk10(
        &self,
        _route: DeviceBuf,
        _logits: DeviceBuf,
        _router_biases: DeviceBuf,
        _routed_scale: f32,
        _bias_in_logit_space: bool,
        _num_experts: usize,
        _rows: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_router_topk10".into()))
    }

    /// Device address for GPU reads of a pinned allocation. Valid until free_pinned.
    fn pinned_device_address(&self, _buf: PinnedBuf) -> Option<u64> {
        None
    }

    fn nemochonk_plan_rescue(&self, _p: NemoChonkRescue, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_plan_rescue".into()))
    }

    fn nemochonk_stage_rescue(&self, _p: NemoChonkRescue, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_stage_rescue".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_doorbell_publish(
        &self,
        _mapped_ring: DeviceBuf,
        _d_mc_vram: Option<DeviceBuf>,
        _route: DeviceBuf,
        _slot_table: DeviceBuf,
        _z_in: DeviceBuf,
        _layer: usize,
        _rows: usize,
        _hidden: usize,
        _step_seq: u64,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_doorbell_publish".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_doorbell_wait_scatter(
        &self,
        _moe_tmp: DeviceBuf,
        _mapped_ring: DeviceBuf,
        _d_mc_vram: Option<DeviceBuf>,
        _layer: usize,
        _hidden: usize,
        _step_seq: u64,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_doorbell_wait_scatter".into()))
    }

    fn supports_nemochonk_direct_pcie_decode(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_moe_mxfp4_grouped(
        &self,
        _mid: DeviceBuf,
        _tmp: DeviceBuf,
        _z_in: DeviceBuf,
        _xscratch: DeviceBuf,
        _route: DeviceBuf,
        _slot_table: DeviceBuf,
        _pool: DeviceBuf,
        _desc: DeviceBuf,
        _rows: usize,
        _params: MoeDispatchParams,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_moe_mxfp4_grouped".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_moe_mxfp4_grouped_direct(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        z_in: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        host_slabs: Option<DeviceBuf>,
        hit_counts: Option<DeviceBuf>,
        rows: usize,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        let _ = hit_counts;
        if host_slabs.is_some() {
            return Err(crate::SmallTideError::Unsupported(
                "nemochonk_moe_mxfp4_grouped_direct".into(),
            ));
        }
        self.nemochonk_moe_mxfp4_grouped(
            mid, tmp, z_in, xscratch, route, slot_table, pool, desc, rows, params, stream,
        )
    }

    /// Fused `nemochonk_router_topk10` + `nemochonk_moe_mxfp4_grouped` (for all-resident `rows <= 16`).
    /// Default fallback runs router then grouped MoE sequentially.
    #[allow(clippy::too_many_arguments)]
    fn nemochonk_router_moe_mxfp4_grouped(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        z_in: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        router_logits: DeviceBuf,
        router_biases: DeviceBuf,
        routed_scale: f32,
        bias_in_logit_space: bool,
        num_experts: usize,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        self.nemochonk_router_topk10(
            route,
            router_logits,
            router_biases,
            routed_scale,
            bias_in_logit_space,
            num_experts,
            rows,
            stream,
        )?;
        self.nemochonk_moe_mxfp4_grouped(
            mid, tmp, z_in, xscratch, route, slot_table, pool, desc, rows, params, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_router_moe_mxfp4_grouped_direct(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        z_in: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        router_logits: DeviceBuf,
        router_biases: DeviceBuf,
        routed_scale: f32,
        bias_in_logit_space: bool,
        num_experts: usize,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        host_slabs: Option<DeviceBuf>,
        hit_counts: Option<DeviceBuf>,
        rows: usize,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        let _ = hit_counts;
        if host_slabs.is_some() {
            return Err(crate::SmallTideError::Unsupported(
                "nemochonk_router_moe_mxfp4_grouped_direct".into(),
            ));
        }
        self.nemochonk_router_moe_mxfp4_grouped(
            mid, tmp, z_in, xscratch, route, router_logits, router_biases,
            routed_scale, bias_in_logit_space, num_experts, slot_table, pool, desc, rows, params, stream,
        )
    }

    fn nemochonk_moe_tmp_bf16_active(&self, _rows: usize) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_moe_reduce_norm(
        &self,
        _out: DeviceBuf,
        _tmp: DeviceBuf,
        _route: DeviceBuf,
        _renorm_slot_table: Option<DeviceBuf>,
        _norm_w: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _top_k: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_moe_reduce_norm".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_moe_reduce_norm_fp8(
        &self,
        _out_fp8: DeviceBuf,
        _out_fp8_scale: DeviceBuf,
        _tmp: DeviceBuf,
        _route: DeviceBuf,
        _renorm_slot_table: Option<DeviceBuf>,
        _norm_w: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _top_k: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_moe_reduce_norm_fp8".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_mtp_input_norm_cat(
        &self,
        _out_cat: DeviceBuf,
        _emb_in: DeviceBuf,
        _h_in: DeviceBuf,
        _norm_e_w: DeviceBuf,
        _norm_h_w: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_mtp_input_norm_cat".into()))
    }

    fn supports_nemochonk_zero_sync_draft(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_embed_from_dev_id_bf16(
        &self,
        _out: DeviceBuf,
        _emb_bf16: DeviceBuf,
        _token_ids: DeviceBuf,
        _count: usize,
        _hidden: usize,
        _vocab_cap: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_embed_from_dev_id_bf16".into()))
    }

    // --- Wave 4A Qwen4 Prefill Methods (default no-op / Unsupported for HIP/CPU) ---
    fn qwen4_moe_nvf4_prefill_atomic_enabled(&self) -> bool { false }
    fn qwen4_w4a_bf16_hc_enabled(&self) -> bool { false }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_moe_grouped_nvf4_atomic(
        &self,
        _mid_bf16: DeviceBuf,
        _block_out: DeviceBuf,
        _x_bf16: DeviceBuf,
        _route: DeviceBuf,
        _pool: DeviceBuf,
        _desc: DeviceBuf,
        _gp: GroupedMoeParams,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_repeat_hc_bf16(
        &self,
        _out_bf16: DeviceBuf,
        _emb: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_repeat_hc_bf16".into()))
    }

    fn qwen4_bf16_to_f32(&self, _out: DeviceBuf, _inp: DeviceBuf, _n: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_bf16_to_f32".into()))
    }

    fn qwen4_f32_to_bf16(&self, _out: DeviceBuf, _inp: DeviceBuf, _n: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_f32_to_bf16".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_bf16_norm_fp8(
        &self,
        _hyper_bf16: DeviceBuf,
        _y: DeviceBuf,
        _y_bf16: bool,
        _inj_raw: DeviceBuf,
        _h_norm_bf16: Option<(DeviceBuf, DeviceBuf, f32)>,
        _rows: usize,
        _want_fp8: bool,
        _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_up_mix_reduce_fp8_prefill(
        &self,
        _out: DeviceBuf,
        _out_bf16: bool,
        _hc_down: DeviceBuf,
        _w_up: DeviceBuf,
        _row_scales: DeviceBuf,
        _h_norm_bf16: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn qwen4_w4a_invrms_hc_enabled(&self) -> bool { false }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_bf16_invrms_fp8(
        &self,
        _hyper_bf16: DeviceBuf,
        _y: DeviceBuf,
        _y_bf16: bool,
        _inj_raw: DeviceBuf,
        _invrms_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        _rows: usize,
        _want_fp8: bool,
        _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Ok(None)
    }

    /// Wave 11B.1: `hc_inject_bf16_invrms_fp8` with fused `next_hc.inject [4, 8192]` dot product.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_bf16_invrms_fp8_ninj(
        &self,
        hyper_bf16: DeviceBuf,
        y: DeviceBuf,
        y_bf16: bool,
        inj_raw: DeviceBuf,
        invrms_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        _next_inj: Option<(DeviceBuf, DeviceBuf, DeviceBuf)>,
        rows: usize,
        want_fp8: bool,
        stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        self.qwen4_hc_inject_bf16_invrms_fp8(hyper_bf16, y, y_bf16, inj_raw, invrms_norm, rows, want_fp8, stream)
    }

    /// Wave 11B.1: Quantize BF16 rows into caller-provided FP8 buffer & per-row scales (for in-strip L2 quant).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    fn qwen4_bf16_to_fp8_and_nvfp4_rows_into(
        &self,
        _x8: DeviceBuf,
        _x8_scales: DeviceBuf,
        _x_bf16: DeviceBuf,
        _nr: usize,
        _total_rows: usize,
        _row_off: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_moe_grouped_nvf4_atomic_skip_qx(
        &self,
        mid_bf16: DeviceBuf,
        block_out: DeviceBuf,
        x_bf16: DeviceBuf,
        route: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        gp: GroupedMoeParams,
        _skip_x_quant: bool,
        stream: Stream,
    ) -> Result<bool> {
        self.qwen4_moe_grouped_nvf4_atomic(mid_bf16, block_out, x_bf16, route, pool, desc, gp, stream)
    }

    /// Returns `true` on wide discrete high-SM GPUs (`sm_count > 64`, e.g. RTX PRO 6000 188 SMs,
    /// RTX 5090 170 SMs), and `false` on narrow / unified-memory GPUs (`sm_count <= 64`, e.g.
    /// DGX Spark GB10 `sm_121` 48 SMs).
    fn is_wide_discrete_gpu(&self) -> bool { false }

    /// Track B (Wave 15-Stage 3): Blackwell `sm_120+` zero-duplication NVFP4 dense kernels.
    fn supports_nvfp4_dense(&self) -> bool { false }

    #[allow(clippy::too_many_arguments)]
    fn nvfp4_dense_quant_rows(
        &self,
        _q: DeviceBuf,
        _s: DeviceBuf,
        _o: DeviceBuf,
        _x: DeviceBuf,
        _rows: usize,
        _cols: usize,
        _x_bf16: bool,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn nvfp4_dense_multi_rows(
        &self,
        _segs: &[Nvfp4GemvSegment],
        _rows: usize,
        _x_bf16: bool,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn nvfp4_dense_multi_rows_prequant(
        &self,
        _segs: &[Nvfp4GemvSegment],
        _xq: DeviceBuf,
        _xs: DeviceBuf,
        _xo: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn nvfp4_dense_swiglu_bf16_rows(
        &self,
        _seg: Nvfp4GemvSegment,
        _g_bf16: DeviceBuf,
        _u_bf16: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_rmsnorm_gated_nvfp4(
        &self,
        _seg: Nvfp4GemvSegment,
        _x: DeviceBuf,
        _x_bf16: bool,
        _z: DeviceBuf,
        _z_bf16: bool,
        _weight: DeviceBuf,
        _rows: usize,
        _eps: f32,
        _use_silu: bool,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn qwen4_bf16_to_fp8_rows_into(
        &self,
        _x8: DeviceBuf,
        _x_scales: DeviceBuf,
        _x_bf16: DeviceBuf,
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_up_mix_reduce_fp8_prefill_invrms(
        &self,
        _out: DeviceBuf,
        _out_bf16: bool,
        _hc_down: DeviceBuf,
        _w_up: DeviceBuf,
        _row_scales: DeviceBuf,
        _hyper_bf16: DeviceBuf,
        _inv_rms: DeviceBuf,
        _norm_w: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 10.4: `hc_up_mix_reduce_fp8_prefill_invrms` reading pre-quantized `(h_norm_fp8, h_norm_scales)`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_up_mix_reduce_fp8_prefill_invrms_fp8norm(
        &self,
        _out: DeviceBuf,
        _out_bf16: bool,
        _hc_down: DeviceBuf,
        _w_up: DeviceBuf,
        _row_scales: DeviceBuf,
        _h_norm_fp8: DeviceBuf,
        _h_norm_scales: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn qwen4_bf16_to_fp8_rows(
        &self,
        _x_bf16: DeviceBuf,
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_rmsnorm_gated_fp8(
        &self,
        _x: DeviceBuf,
        _x_bf16: bool,
        _z: DeviceBuf,
        _z_bf16: bool,
        _weight: DeviceBuf,
        _rows: usize,
        _eps: f32,
        _use_silu: bool,
        _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv_fused_bf16_v32(
        &self,
        _out_bf16: DeviceBuf,
        _ssm_state_out: DeviceBuf,
        _ssm_state_in: DeviceBuf,
        _conv_state_in: DeviceBuf,
        _qkv_raw: DeviceBuf,
        _conv_w: DeviceBuf,
        _a_raw: DeviceBuf,
        _b_raw: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn qwen4_gdn_ssm_fp16(&self) -> bool { false }

    /// Wave 12B-P2.1: Chunked Tensor Core GDN conv+recurrence for short-batch prefill (`rows >= 32`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv_fused_bf16_v64_short(
        &self,
        _out_bf16: DeviceBuf,
        _ssm_state_out: DeviceBuf,
        _ssm_state_in: DeviceBuf,
        _conv_state_in: DeviceBuf,
        _qkv_raw: DeviceBuf,
        _conv_w: DeviceBuf,
        _a_raw: DeviceBuf,
        _b_raw: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn qwen4_shared_gate_fp8_rows(
        &self,
        _out: DeviceBuf,
        _x8: DeviceBuf,
        _x_scales: DeviceBuf,
        _w_fp8: DeviceBuf,
        _w_scale: DeviceBuf,
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> { Ok(false) }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv_fused_bf16_hk16_ab_packed(
        &self,
        _out_bf16: DeviceBuf,
        _ssm_state_out: DeviceBuf,
        _ssm_state_in: DeviceBuf,
        _conv_state_out: DeviceBuf,
        _conv_state_in: DeviceBuf,
        _qkv_bf16: DeviceBuf,
        _conv_w: DeviceBuf,
        _ab_raw: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> { Ok(false) }

    fn qwen4_gdn_conv_fused_bf16_v32_bf16qkv_enabled(&self) -> bool { false }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_conv_fused_bf16_v32_bf16qkv(
        &self,
        _out_bf16: DeviceBuf,
        _ssm_state_out: DeviceBuf,
        _ssm_state_in: DeviceBuf,
        _conv_state_in: DeviceBuf,
        _qkv_bf16: DeviceBuf,
        _conv_w: DeviceBuf,
        _a_raw: DeviceBuf,
        _b_raw: DeviceBuf,
        _a_log: DeviceBuf,
        _dt_bias: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn qwen4_swiglu_bf16_to_fp8_rows(
        &self,
        _g_bf16: DeviceBuf,
        _u_bf16: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Ok(None)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_shared_gate_scale_bf16_to_f32(
        &self,
        _block_out: DeviceBuf,
        _shared_bf16: DeviceBuf,
        _shared_gate: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_shared_gate_scale_bf16_to_f32".into()))
    }

    fn qwen4_moe_w2_bf16_atomic_enabled(&self) -> bool { false }

    fn qwen4_moe_w2_s32_atomic_enabled(&self) -> bool { false }
    fn qwen4_moe_w2_s32_l2hot_enabled(&self) -> bool { false }
    #[allow(clippy::too_many_arguments)]
    fn qwen4_moe_grouped_nvf4_atomic_l2hot(
        &self,
        mid_bf16: DeviceBuf,
        block_out: DeviceBuf,
        x_bf16: DeviceBuf,
        route: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        shared_bf16: DeviceBuf,
        shared_gate: DeviceBuf,
        gp: GroupedMoeParams,
        skip_x_quant: bool,
        stream: Stream,
    ) -> Result<bool> {
        let _ = (shared_bf16, shared_gate);
        self.qwen4_moe_grouped_nvf4_atomic_skip_qx(mid_bf16, block_out, x_bf16, route, pool, desc, gp, skip_x_quant, stream)
    }

    fn qwen4_shared_gate_scale_bf16_to_s32(
        &self, _block_out_s32: DeviceBuf, _shared_bf16: DeviceBuf, _shared_gate: DeviceBuf,
        _rows: usize, _hidden: usize, _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_shared_gate_scale_bf16_to_s32".into()))
    }

    fn qwen4_s32_to_f32(&self, _out: DeviceBuf, _inp: DeviceBuf, _n: usize, _stream: Stream) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_s32_to_f32".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_bf16_norm_fp8_s32(
        &self, _hyper_bf16: DeviceBuf, _y_s32: DeviceBuf, _inj_raw: DeviceBuf,
        _h_norm_bf16: Option<(DeviceBuf, DeviceBuf, f32)>, _rows: usize, _want_fp8: bool, _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Err(crate::SmallTideError::Unsupported("qwen4_hc_inject_bf16_norm_fp8_s32".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_bf16_invrms_fp8_s32(
        &self, _hyper_bf16: DeviceBuf, _y_s32: DeviceBuf, _inj_raw: DeviceBuf,
        _invrms_norm: Option<(DeviceBuf, DeviceBuf, f32)>, _rows: usize, _want_fp8: bool, _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Err(crate::SmallTideError::Unsupported("qwen4_hc_inject_bf16_invrms_fp8_s32".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_bf16_invrms_fp8_ninj_s32(
        &self, _hyper_bf16: DeviceBuf, _y_s32: DeviceBuf, _inj_raw: DeviceBuf,
        _invrms_norm: Option<(DeviceBuf, DeviceBuf, f32)>, _next_inj: Option<(DeviceBuf, DeviceBuf, DeviceBuf)>,
        _rows: usize, _want_fp8: bool, _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Err(crate::SmallTideError::Unsupported("qwen4_hc_inject_bf16_invrms_fp8_ninj_s32".into()))
    }

    fn qwen4_shared_gate_scale_bf16(
        &self,
        _block_out_bf16: DeviceBuf,
        _shared_bf16: DeviceBuf,
        _shared_gate: DeviceBuf,
        _rows: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_shared_gate_scale_bf16".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_prep_iobf16(
        &self,
        _q_out: DeviceBuf,
        _gate_out: DeviceBuf,
        _k_cache: DeviceBuf,
        _k_scales: DeviceBuf,
        _v_cache: DeviceBuf,
        _v_scales: DeviceBuf,
        _qg_bf16: DeviceBuf,
        _k_bf16: DeviceBuf,
        _v_bf16: DeviceBuf,
        _q_norm_w: DeviceBuf,
        _k_norm_w: DeviceBuf,
        _page_table: DeviceBuf,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _rope_theta: f32,
        _eps: f32,
        _pos_thw: Option<DeviceBuf>,
        _rope_delta: i32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_qsa_prep_iobf16".into()))
    }

    fn qwen4_moe_item_pairs_atomic(&self) -> usize { 128 }

    /// Wave 11A.2.3: Greedy Q4-Cert direct argmax (skips -INFINITY mask fill & argmax_rows_fast).
    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_cert_greedy_argmax(
        &self,
        _argmax_ids: DeviceBuf,
        _best_packed_scratch: DeviceBuf,
        _logits_ub: DeviceBuf,
        _x: DeviceBuf,
        _w_fp8: DeviceBuf,
        _row_scales: DeviceBuf,
        _q4_w: DeviceBuf,
        _q4_meta: DeviceBuf,
        _q4_row_norms: DeviceBuf,
        _cand_ids: DeviceBuf,
        _cand_count: DeviceBuf,
        _best_lb_bits: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _max_cand: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn lmhead_q4_cert_greedy_argmax_bf16(
        &self,
        _argmax_ids: DeviceBuf,
        _best_packed_scratch: DeviceBuf,
        _logits_ub: DeviceBuf,
        _x: DeviceBuf,
        _w_bf16: DeviceBuf,
        _q4_w: DeviceBuf,
        _q4_meta: DeviceBuf,
        _q4_row_norms: DeviceBuf,
        _cand_ids: DeviceBuf,
        _cand_count: DeviceBuf,
        _best_lb_bits: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _max_cand: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn device_addr(&self, _buf: DeviceBuf) -> Result<u64> {
        Err(crate::SmallTideError::Unsupported("device_addr".into()))
    }

    fn supports_qwen4_rollback_dev(&self) -> bool { false }

    /// Wave 11A.3: Static 1-graph device-indexed rollback (conv/PLE + QSA indexer + GDN SSM).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_rollback_batch_dev(
        &self,
        _rb_table: DeviceBuf,
        _rb_params: DeviceBuf,
        _bs: usize,
        _gdn_conv_f4: usize,
        _gdn_row_f4: usize,
        _ple_conv_f4: usize,
        _ple_row_f4: usize,
        _num_k_heads: usize,
        _num_v_heads: usize,
        _rope_theta: f32,
        _eps: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("qwen4_rollback_batch_dev".into()))
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_rollback_batch_dev_no_gdn(
        &self,
        rb_table: DeviceBuf,
        rb_params: DeviceBuf,
        bs: usize,
        gdn_conv_f4: usize,
        gdn_row_f4: usize,
        ple_conv_f4: usize,
        ple_row_f4: usize,
        num_k_heads: usize,
        num_v_heads: usize,
        rope_theta: f32,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        self.qwen4_rollback_batch_dev(
            rb_table, rb_params, bs, gdn_conv_f4, gdn_row_f4, ple_conv_f4, ple_row_f4,
            num_k_heads, num_v_heads, rope_theta, eps, stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_commit_pending_dev(
        &self,
        _rb_table: DeviceBuf,
        _rb_params: DeviceBuf,
        _bs: usize,
        _buf_idx: usize,
        _num_k_heads: usize,
        _num_v_heads: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_recurrent_commit_and_verify_batch(
        &self,
        _out: DeviceBuf,
        _qkv_cur: DeviceBuf,
        _beta_cur: DeviceBuf,
        _g_cur: DeviceBuf,
        _rb_table: DeviceBuf,
        _prev_prm: DeviceBuf,
        _prev_buf_idx: usize,
        _gi: usize,
        _num_k_heads: usize,
        _num_v_heads: usize,
        _m_width: usize,
        _bs: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    fn supports_qwen4_gdn_lazy_commit(&self) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_sample_filtered_topp_minp(
        &self,
        _out_token: DeviceBuf,
        _out_q_slot: DeviceBuf,
        _in_cnt: DeviceBuf,
        _in_ids: DeviceBuf,
        _in_vals: DeviceBuf,
        _logits_fallback: DeviceBuf,
        _vocab: usize,
        _cap: usize,
        _inv_t: f32,
        _top_p: f32,
        _top_k: usize,
        _min_p: f32,
        _uniform_u: f32,
        _stream: Stream,
    ) -> Result<()> {
        Err(crate::SmallTideError::Unsupported("nemochonk_sample_filtered_topp_minp".into()))
    }
    /// Wave 12B-P1: Persistent .nc multi-token NVFP4 MoE writing compact BF16 `moe_tmp16`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_router_moe_rows_grouped_pers_bf16(
        &self,
        _mid: DeviceBuf,
        _tmp16: DeviceBuf,
        _x: DeviceBuf,
        _xscratch: DeviceBuf,
        _route: DeviceBuf,
        _router_logits: DeviceBuf,
        _slot_table: DeviceBuf,
        _pool: DeviceBuf,
        _desc: DeviceBuf,
        _num_experts: usize,
        _rows: usize,
        _norm_topk_prob: bool,
        _skip_x16: bool,
        _mp: MoeDispatchParams,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 13B.2: Returns true when cuBLASLt MXFP8 (VEC32_UE8M0) is loaded and enabled on sm_120+.
    fn supports_cublaslt_mxfp8(&self) -> bool { false }

    /// Wave 13B.2: Converts row-major BF16 [rows, k_cols] -> MXFP8 E4M3 + swizzled 128x4 UE8M0 scales.
    fn bf16_to_mxfp8_into(
        &self,
        _out_e4m3: DeviceBuf,
        _out_sf: DeviceBuf,
        _x_bf16: DeviceBuf,
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 13B.2: Quantizes row-major BF16 [rows, k_cols] into backend MXFP8 scratch.
    fn bf16_to_mxfp8_rows(
        &self,
        _x_bf16: DeviceBuf,
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Ok(None)
    }

    /// Wave 13B.2: Fused GDN RMSNorm-gated -> MXFP8 E4M3 + swizzled 128x4 UE8M0 scales in backend scratch.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_rmsnorm_gated_mxfp8(
        &self,
        _x: DeviceBuf,
        _x_bf16: bool,
        _z: DeviceBuf,
        _z_bf16: bool,
        _weight: DeviceBuf,
        _rows: usize,
        _eps: f32,
        _use_silu: bool,
        _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Ok(None)
    }

    /// Wave 13B.2: Fused SwiGLU(BF16 g, BF16 u) -> MXFP8 E4M3 + swizzled 128x4 UE8M0 scales (inter=512).
    fn qwen4_swiglu_bf16_to_mxfp8_rows(
        &self,
        _g_bf16: DeviceBuf,
        _u_bf16: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<Option<(DeviceBuf, DeviceBuf)>> {
        Ok(None)
    }

    /// Wave 13B.2: Runs cuBLASLt MXFP8 (E4M3 x E4M3 -> BF16) with VEC32_UE8M0 swizzled scales.
    #[allow(clippy::too_many_arguments)]
    fn gemm_mxfp8_bf16_out(
        &self,
        _y_bf16: DeviceBuf,
        _x_e4m3: DeviceBuf,
        _x_sf: DeviceBuf,
        _w_e4m3: DeviceBuf,
        _w_sf: DeviceBuf,
        _rows: usize,
        _n_rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 12B-P1: 1-CTA/row fused MoE BF16 reduction + 4s hc_inject + optional next_norm + optional next_hc.inject.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_moe_bf16_4s(
        &self,
        _hyper: DeviceBuf,
        _moe_tmp16: DeviceBuf,
        _inj_raw: DeviceBuf,
        _next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        _shared_add: Option<(DeviceBuf, DeviceBuf)>,
        _next_inj: Option<(DeviceBuf, DeviceBuf)>,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave 25E: Zero-CPU-gather GPU BF16 `embed_tokens` + FP8-LUT / BF16 `PLE` gather.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gpu_embed_and_ple(
        &self,
        _emb_out: DeviceBuf,
        _ple_out: Option<DeviceBuf>,
        _tok_and_ple_ids: DeviceBuf,
        _ple_ids_byte_off: usize,
        _embed_tokens_bf16: DeviceBuf,
        _ple_table: Option<DeviceBuf>,
        _ple_lut: Option<DeviceBuf>,
        _total_rows: usize,
        _hidden: usize,
        _ple_num_heads: usize,
        _ple_head_dim: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave S2B.1: Strict BF16 activation highway enabled (`DensePrecision::Bf16`, `SMALLTIDE_STRICT_BF16_HC != 0`).
    fn qwen4_strict_bf16_hc_enabled(&self) -> bool { false }

    /// Wave S2B.2: Fast Official Block-128 FP8 MoE prefill enabled (`SMALLTIDE_STRICT_FP8_MOE != 0`).
    fn qwen4_strict_fp8_moe_enabled(&self) -> bool { false }

    /// Wave S2B.1+: Zero-h_norm BF16 HC inject + inv_rms + fused BF16 next_inj.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_inject_invrms_ninj_bf16(
        &self,
        _hyper_bf16: DeviceBuf,
        _y: DeviceBuf,
        _y_is_fp16: bool,
        _inj_raw: DeviceBuf,
        _inv_rms_out: DeviceBuf,
        _norm_w: DeviceBuf,
        _next_inj_out: Option<(DeviceBuf, DeviceBuf)>,
        _rows: usize,
        _eps: f32,
        _stream: Stream,
    ) -> Result<bool> { Ok(false) }

    /// Wave S2B.1+: Zero-h_norm BF16 HC down GEMM reading L2-hot hyper_bf16 + inv_rms + norm_w.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_down_invrms_bf16(
        &self,
        _out_f32: DeviceBuf,
        _hyper_bf16: DeviceBuf,
        _inv_rms: DeviceBuf,
        _norm_w: DeviceBuf,
        _w_down_bf16: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> { Ok(false) }

    /// Wave S2B.1+: Zero-h_norm BF16 HC up-mix-reduce reading L2-hot hyper_bf16 + inv_rms + norm_w.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_up_invrms_bf16(
        &self,
        _out: DeviceBuf,
        _out_bf16: bool,
        _hc_down_f32: DeviceBuf,
        _w_up_bf16: DeviceBuf,
        _hyper_bf16: DeviceBuf,
        _inv_rms: DeviceBuf,
        _norm_w: DeviceBuf,
        _rows: usize,
        _stream: Stream,
    ) -> Result<bool> { Ok(false) }

    /// Wave S2B.1a: GDN RMSNorm + SiLU gate -> BF16 (safe in-place when `out_bf16 == x`).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_gdn_rmsnorm_gated_bf16(
        &self,
        _out_bf16: DeviceBuf,
        _x: DeviceBuf,
        _x_bf16: bool,
        _z: DeviceBuf,
        _z_bf16: bool,
        _weight: DeviceBuf,
        _rows: usize,
        _eps: f32,
        _use_silu: bool,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave S2B.1b: Fused `scale_silu(hc_down * 0.25)` + BF16 `hc.up` + `sigmoid * h_norm_bf16` -> `x_mixed_{bf16,f32}`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_hc_up_mix_reduce_bf16_prefill(
        &self,
        _out: DeviceBuf,
        _out_bf16: bool,
        _hc_down_f32: DeviceBuf,
        _w_up_bf16: DeviceBuf,
        _h_norm_bf16: DeviceBuf,
        _rows: usize,
        _hc_count: usize,
        _hidden: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave S2B.1c: SwiGLU(BF16 g, BF16 u) -> BF16 out (safe in-place when `out == g`).
    fn qwen4_swiglu_bf16_to_bf16_rows(
        &self,
        _out_bf16: DeviceBuf,
        _g_bf16: DeviceBuf,
        _u_bf16: DeviceBuf,
        _n_elems: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave S2B.1d: Shared expert gate BF16 dot product (`[rows, k]` BF16 @ `[1, k]` BF16 -> `out[r * 16]`).
    fn qwen4_shared_gate_bf16_rows(
        &self,
        _out_f32: DeviceBuf,
        _x_bf16: DeviceBuf,
        _w_bf16: DeviceBuf,
        _rows: usize,
        _k_cols: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave S2B.1e: QSA Prep reading BF16 `qg/k/v` -> FP32 `q_out/gate_out` + BF16 `k_cache/v_cache`.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_prep_bf16_in_bf16(
        &self,
        _q_out: DeviceBuf,
        _gate_out: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _qg_bf16: DeviceBuf,
        _k_bf16: DeviceBuf,
        _v_bf16: DeviceBuf,
        _q_norm_w: DeviceBuf,
        _k_norm_w: DeviceBuf,
        _page_table: DeviceBuf,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _rope_theta: f32,
        _eps: f32,
        _pos_thw: Option<DeviceBuf>,
        _rope_delta: i32,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave S2B.3: Tiled GQA-8 BQ=4 Warp-Row Native BF16 KV QSA Prefill -> BF16 out.
    #[allow(clippy::too_many_arguments)]
    fn qwen4_qsa_attn_prefill_bq4_bf16_out(
        &self,
        _out_bf16: DeviceBuf,
        _q: DeviceBuf,
        _gate: DeviceBuf,
        _k_cache: DeviceBuf,
        _v_cache: DeviceBuf,
        _page_table: DeviceBuf,
        _topk_groups: Option<DeviceBuf>,
        _n_q_heads: usize,
        _n_kv_heads: usize,
        _pos0: usize,
        _rows: usize,
        _budget_groups: usize,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }

    /// Wave S2B.2: Official Block-128 FP8 MoE prefill (native `mma.m16n8k32.e4m3` W13 + L2-hot `s32` strip W2 + shared add).
    #[allow(clippy::too_many_arguments)]
    fn qwen4_moe_grouped_fp8_b128_atomic_l2hot(
        &self,
        _moe_mid_scratch: DeviceBuf,
        _block_out: DeviceBuf,
        _x_bf16: DeviceBuf,
        _route: DeviceBuf,
        _pool: DeviceBuf,
        _desc: DeviceBuf,
        _shared_out_bf16: DeviceBuf,
        _shared_gate: DeviceBuf,
        _gp: GroupedMoeParams,
        _stream: Stream,
    ) -> Result<bool> {
        Ok(false)
    }
}

