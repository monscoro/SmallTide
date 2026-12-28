//! Unified GPU backend enum dispatching between AMD HIP (`HipBackend`) and NVIDIA CUDA
//! (`CudaBackend`) with zero dynamic-dispatch overhead on hot paths.
//!
//! Selection (`SMALLTIDE_BACKEND`):
//! - `auto` (default): tries AMD HIP first if `SMALLTIDE_HIP_DEVICE` is set, NVIDIA CUDA first if
//!   `SMALLTIDE_CUDA_DEVICE` is set, otherwise prefers whichever discrete GPU backend initializes
//!   cleanly (HIP when compiled `.hsaco` is present and AMD card exists; CUDA for NVIDIA RTX 50xx).
//! - `hip`  : force AMD HIP backend
//! - `cuda` : force NVIDIA CUDA backend (RTX 5070 Ti / Blackwell `sm_120`)

use smalltide_backend_cuda::CudaBackend;
use smalltide_backend_hip::HipBackend;
use smalltide_core::backend::{
    AttnPrepParams, ComputeBackend, DeviceBuf, DeviceInfo, Event, FlashDecodeParams, FusedMixParams,
    GemvSegment, Graph, GroupedMoeParams, MixRowsParams, MoeDispatchParams, PinnedBuf,
    PrefillAttnParams, QueueKind, Stream,
};
use smalltide_core::{DType, Result, SmallTideError};

pub enum GpuBackend {
    Hip(HipBackend),
    Cuda(CudaBackend),
}

impl GpuBackend {
    pub fn new_auto() -> Result<Self> {
        let pref = std::env::var("SMALLTIDE_BACKEND")
            .unwrap_or_else(|_| "auto".into())
            .trim()
            .to_ascii_lowercase();
        match pref.as_str() {
            "hip" | "amd" | "rocm" => Ok(Self::Hip(HipBackend::new_auto()?)),
            "cuda" | "nvidia" => Ok(Self::Cuda(CudaBackend::new_auto()?)),
            "auto" | "" => {
                if std::env::var_os("SMALLTIDE_CUDA_DEVICE").is_some() {
                    return Ok(Self::Cuda(CudaBackend::new_auto()?));
                }
                if std::env::var_os("SMALLTIDE_HIP_DEVICE").is_some() {
                    return Ok(Self::Hip(HipBackend::new_auto()?));
                }
                match HipBackend::new_auto() {
                    Ok(h) => Ok(Self::Hip(h)),
                    Err(hip_err) => match CudaBackend::new_auto() {
                        Ok(c) => Ok(Self::Cuda(c)),
                        Err(cuda_err) => Err(SmallTideError::Backend {
                            backend: "gpu",
                            message: format!(
                                "no supported GPU initialized (HIP: {hip_err}; CUDA: {cuda_err})"
                            ),
                        }),
                    },
                }
            }
            other => Err(SmallTideError::Backend {
                backend: "gpu",
                message: format!("invalid SMALLTIDE_BACKEND={other:?} (expected auto, hip, or cuda)"),
            }),
        }
    }

    /// True on AMD HIP backends where Windows Adrenalin 26.5.1+ puts an idle headless card to sleep.
    pub fn needs_idle_heartbeat(&self) -> bool {
        matches!(self, Self::Hip(_))
    }

    /// Largest `SMALLTIDE_PREFILL_CHUNK` the backend's prefill kernels take.
    pub fn max_prefill_chunk(&self) -> usize {
        match self {
            Self::Hip(_) => 1024,
            Self::Cuda(_) => 8192,
        }
    }

    /// Auto-graph counters: (graph replays, kernels replayed, argument updates, kernels
    /// launched eagerly, graphs built). HIP reports them when `SMALLTIDE_HIP_GRAPH=1`.
    pub fn auto_graph_stats(&self) -> Option<(u64, u64, u64, u64, u64)> {
        match self {
            Self::Hip(b) => b.auto_graph_enabled().then(|| b.auto_graph_stats()),
            Self::Cuda(b) => Some(b.auto_graph_stats()),
        }
    }

    pub fn launch_epoch(&self) -> u64 {
        match self {
            Self::Hip(b) => b.launch_epoch(),
            Self::Cuda(b) => b.launch_epoch(),
        }
    }

    pub fn resident_vram_info(&self) -> Option<(u64, u64)> {
        match self {
            Self::Hip(b) => b.resident_vram_info(),
            Self::Cuda(b) => b.resident_vram_info(),
        }
    }

    pub fn set_touch_on_alloc(&self, v: bool) {
        match self {
            Self::Hip(b) => b.set_touch_on_alloc(v),
            Self::Cuda(b) => b.set_touch_on_alloc(v),
        }
    }

    pub fn set_segment_timing(&self, on: bool) -> Result<()> {
        match self {
            Self::Hip(b) => b.set_segment_timing(on),
            Self::Cuda(b) => b.set_segment_timing(on),
        }
    }

    pub fn take_segment_times(&self) -> Vec<(&'static str, u64, f64)> {
        match self {
            Self::Hip(b) => b.take_segment_times(),
            Self::Cuda(b) => b.take_segment_times(),
        }
    }

    pub fn set_kernel_timing(&self, on: bool) -> Result<()> {
        match self {
            Self::Hip(b) => b.set_kernel_timing(on),
            Self::Cuda(b) => b.set_kernel_timing(on),
        }
    }

    pub fn take_kernel_times(&self) -> Vec<(&'static str, u64, f64)> {
        match self {
            Self::Hip(b) => b.take_kernel_times(),
            Self::Cuda(b) => b.take_kernel_times(),
        }
    }

    pub fn take_host_stats(&self) -> smalltide_backend_hip::backend::HostStats {
        match self {
            Self::Hip(b) => b.take_host_stats(),
            Self::Cuda(b) => {
                let (launches, launch_ms, syncs, sync_wait_ms) = b.take_host_stats();
                smalltide_backend_hip::backend::HostStats {
                    launches,
                    launch_ms,
                    syncs,
                    sync_wait_ms,
                }
            }
        }
    }
}

macro_rules! fwd {
    ($self:expr, $method:ident ( $($arg:expr),* $(,)? )) => {
        match $self {
            GpuBackend::Hip(b) => b.$method($($arg),*),
            GpuBackend::Cuda(b) => b.$method($($arg),*),
        }
    };
}

impl ComputeBackend for GpuBackend {
    fn take_host_stats(&self) -> (u64, f64, u64, f64) {
        match self {
            GpuBackend::Hip(b) => ComputeBackend::take_host_stats(b),
            GpuBackend::Cuda(b) => ComputeBackend::take_host_stats(b),
        }
    }
    fn set_kernel_timing(&self, on: bool) -> Result<()> {
        match self {
            GpuBackend::Hip(b) => ComputeBackend::set_kernel_timing(b, on),
            GpuBackend::Cuda(b) => ComputeBackend::set_kernel_timing(b, on),
        }
    }
    fn take_kernel_times(&self) -> Vec<(&'static str, u64, f64)> {
        match self {
            GpuBackend::Hip(b) => ComputeBackend::take_kernel_times(b),
            GpuBackend::Cuda(b) => ComputeBackend::take_kernel_times(b),
        }
    }
    fn set_segment_timing(&self, on: bool) -> Result<()> {
        match self {
            GpuBackend::Hip(b) => ComputeBackend::set_segment_timing(b, on),
            GpuBackend::Cuda(b) => ComputeBackend::set_segment_timing(b, on),
        }
    }
    fn take_segment_times(&self) -> Vec<(&'static str, u64, f64)> {
        match self {
            GpuBackend::Hip(b) => ComputeBackend::take_segment_times(b),
            GpuBackend::Cuda(b) => ComputeBackend::take_segment_times(b),
        }
    }
    #[allow(clippy::too_many_arguments)]
    fn qwen4_lmhead_argmax(&self, out_token: DeviceBuf, out_val: DeviceBuf, part_val: DeviceBuf, part_idx: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, vocab: usize, k_cols: usize, chunk_cols: usize, stream: Stream) -> Result<()> {
        fwd!(self, qwen4_lmhead_argmax(out_token, out_val, part_val, part_idx, x, w_fp8, row_scales, rows, vocab, k_cols, chunk_cols, stream))
    }
    fn qwen4_publish_route_mapped(&self, route: DeviceBuf, mapped_step: DeviceBuf, layer: usize, rows: usize, seq: u64, stream: Stream) -> Result<()> {
        fwd!(self, qwen4_publish_route_mapped(route, mapped_step, layer, rows, seq, stream))
    }
    #[allow(clippy::too_many_arguments)]
    fn qwen4_doorbell_publish(&self, mapped_ring: DeviceBuf, route: DeviceBuf, slot_table: DeviceBuf, x_mixed: DeviceBuf, d_mc_vram: Option<DeviceBuf>, layer: usize, rows: usize, hidden: usize, step_seq: u64, stream: Stream) -> Result<()> {
        fwd!(self, qwen4_doorbell_publish(mapped_ring, route, slot_table, x_mixed, d_mc_vram, layer, rows, hidden, step_seq, stream))
    }
    #[allow(clippy::too_many_arguments)]
    fn qwen4_doorbell_wait_scatter(&self, moe_tmp: DeviceBuf, mapped_ring: DeviceBuf, d_mc_vram: Option<DeviceBuf>, layer: usize, hidden: usize, step_seq: u64, stream: Stream) -> Result<()> {
        fwd!(self, qwen4_doorbell_wait_scatter(moe_tmp, mapped_ring, d_mc_vram, layer, hidden, step_seq, stream))
    }
    #[allow(clippy::too_many_arguments)]
    fn qwen4_router_doorbell_group_256(&self, desc: DeviceBuf, route: DeviceBuf, router_logits: DeviceBuf, slot_table: DeviceBuf, xscratch: DeviceBuf, x: DeviceBuf, mapped_ring: DeviceBuf, num_experts: usize, rows: usize, hidden: usize, norm_topk_prob: bool, skip_x16: bool, layer: usize, step_seq: u64, stream: Stream) -> Result<()> {
        fwd!(self, qwen4_router_doorbell_group_256(desc, route, router_logits, slot_table, xscratch, x, mapped_ring, num_experts, rows, hidden, norm_topk_prob, skip_x16, layer, step_seq, stream))
    }
    #[allow(clippy::too_many_arguments)]
    fn qwen4_moe_dispatch_grouped_256(&self, mid: DeviceBuf, tmp: DeviceBuf, xscratch: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()> {
        fwd!(self, qwen4_moe_dispatch_grouped_256(mid, tmp, xscratch, pool, desc, rows, params, stream))
    }
    fn qwen4_publish_tokens_mapped(&self, argmax_ids: DeviceBuf, argmax_vals: DeviceBuf, mapped_final: DeviceBuf, rows: usize, seq: u64, stream: Stream) -> Result<()> {
        fwd!(self, qwen4_publish_tokens_mapped(argmax_ids, argmax_vals, mapped_final, rows, seq, stream))
    }
    fn device_info(&self) -> Result<DeviceInfo> { fwd!(self, device_info()) }
    fn resident_vram_info(&self) -> Option<(u64, u64)> { fwd!(self, resident_vram_info()) }
    fn alloc_device(&self, size_bytes: usize) -> Result<DeviceBuf> { fwd!(self, alloc_device(size_bytes)) }
    fn free_device(&self, buf: DeviceBuf) -> Result<()> { fwd!(self, free_device(buf)) }
    fn alloc_pinned(&self, size_bytes: usize) -> Result<PinnedBuf> { fwd!(self, alloc_pinned(size_bytes)) }
    fn vmm_granularity(&self) -> Option<usize> { fwd!(self, vmm_granularity()) }
    fn vmm_reserve(&self, size: usize) -> Result<DeviceBuf> { fwd!(self, vmm_reserve(size)) }
    fn vmm_create(&self, size: usize) -> Result<u64> { fwd!(self, vmm_create(size)) }
    fn vmm_map(&self, va: DeviceBuf, offset: usize, handle: u64) -> Result<()> { fwd!(self, vmm_map(va, offset, handle)) }
    fn vmm_unmap(&self, va: DeviceBuf, offset: usize, size: usize) -> Result<()> { fwd!(self, vmm_unmap(va, offset, size)) }
    fn vmm_release(&self, handle: u64) -> Result<()> { fwd!(self, vmm_release(handle)) }
    fn stream_wait_value_ge(&self, stream: Stream, flag: DeviceBuf, value: u32) -> Result<()> { fwd!(self, stream_wait_value_ge(stream, flag, value)) }
    fn alloc_host_signal(&self, size_bytes: usize) -> Result<(DeviceBuf, PinnedBuf)> { fwd!(self, alloc_host_signal(size_bytes)) }
    fn rescue_write_route(&self, dst: DeviceBuf, src: DeviceBuf, n_words: usize, sentinel_idx: usize, ticket: u32, stream: Stream) -> Result<()> { fwd!(self, rescue_write_route(dst, src, n_words, sentinel_idx, ticket, stream)) }
    fn rescue_apply_patch(&self, slot_table: DeviceBuf, patch_hdr: DeviceBuf, full_table: DeviceBuf, total_entries: usize, probe: Option<DeviceBuf>, layer_id: usize, ticket: u32, stream: Stream) -> Result<()> { fwd!(self, rescue_apply_patch(slot_table, patch_hdr, full_table, total_entries, probe, layer_id, ticket, stream)) }
    fn rescue_wait_and_patch(&self, slot_table: DeviceBuf, flag: DeviceBuf, ticket: u32, patch_hdr: DeviceBuf, full_table: DeviceBuf, total_entries: usize, probe: Option<DeviceBuf>, layer_id: usize, stream: Stream) -> Result<()> { fwd!(self, rescue_wait_and_patch(slot_table, flag, ticket, patch_hdr, full_table, total_entries, probe, layer_id, stream)) }
    fn alloc_host_mapped(&self, size_bytes: usize) -> Result<(DeviceBuf, PinnedBuf)> { fwd!(self, alloc_host_mapped(size_bytes)) }
    fn free_pinned(&self, buf: PinnedBuf) -> Result<()> { fwd!(self, free_pinned(buf)) }
    unsafe fn pinned_as_mut_slice(&self, buf: PinnedBuf) -> Result<&mut [u8]> { fwd!(self, pinned_as_mut_slice(buf)) }
    fn create_stream(&self, kind: QueueKind) -> Result<Stream> { fwd!(self, create_stream(kind)) }
    fn destroy_stream(&self, stream: Stream) -> Result<()> { fwd!(self, destroy_stream(stream)) }
    fn create_event(&self) -> Result<Event> { fwd!(self, create_event()) }
    fn destroy_event(&self, event: Event) -> Result<()> { fwd!(self, destroy_event(event)) }
    fn record_event(&self, event: Event, stream: Stream) -> Result<()> { fwd!(self, record_event(event, stream)) }
    fn stream_wait_event(&self, stream: Stream, event: Event) -> Result<()> { fwd!(self, stream_wait_event(stream, event)) }
    fn sync_event(&self, event: Event) -> Result<()> { fwd!(self, sync_event(event)) }
    fn query_event(&self, event: Event) -> Result<bool> { fwd!(self, query_event(event)) }
    fn sync_stream(&self, stream: Stream) -> Result<()> { fwd!(self, sync_stream(stream)) }
    fn seg_mark(&self, label: &'static str, stream: Stream) { fwd!(self, seg_mark(label, stream)) }
    fn memcpy_d2h_async(&self, dst: PinnedBuf, dst_offset: usize, src: DeviceBuf, src_offset: usize, len: usize, stream: Stream) -> Result<()> { fwd!(self, memcpy_d2h_async(dst, dst_offset, src, src_offset, len, stream)) }
    fn memcpy_d2d_async(&self, dst: DeviceBuf, dst_offset: usize, src: DeviceBuf, src_offset: usize, len: usize, stream: Stream) -> Result<()> { fwd!(self, memcpy_d2d_async(dst, dst_offset, src, src_offset, len, stream)) }
    fn memcpy_h2d_async(&self, dst: DeviceBuf, dst_offset: usize, src: PinnedBuf, src_offset: usize, len: usize, stream: Stream) -> Result<()> { fwd!(self, memcpy_h2d_async(dst, dst_offset, src, src_offset, len, stream)) }
    fn memcpy_d2h_sync(&self, dst: &mut [u8], src: DeviceBuf, src_offset: usize, stream: Stream) -> Result<()> { fwd!(self, memcpy_d2h_sync(dst, src, src_offset, stream)) }
    fn begin_graph_capture(&self, stream: Stream) -> Result<()> { fwd!(self, begin_graph_capture(stream)) }
    fn end_graph_capture(&self, stream: Stream) -> Result<Graph> { fwd!(self, end_graph_capture(stream)) }
    fn launch_graph(&self, graph: Graph, stream: Stream) -> Result<()> { fwd!(self, launch_graph(graph, stream)) }
    fn destroy_graph(&self, graph: Graph) -> Result<()> { fwd!(self, destroy_graph(graph)) }
    fn rms_norm(&self, out: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, rms_norm(out, x, weight, rows, hidden, eps, stream)) }
    fn matmul(&self, out: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, weight_dtype: DType, m: usize, n: usize, k: usize, stream: Stream) -> Result<()> { fwd!(self, matmul(out, x, weight, weight_dtype, m, n, k, stream)) }
    fn gemv_fp8(&self, out: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemv_fp8(out, x, w_fp8, row_scales, n_rows, k_cols, stream)) }
    fn gemv_f32(&self, out: DeviceBuf, x: DeviceBuf, w_f32: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemv_f32(out, x, w_f32, n_rows, k_cols, stream)) }
    fn moe_swiglu_indirect(&self, out: DeviceBuf, x: DeviceBuf, expert_pool: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf, topk_weights: DeviceBuf, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, moe_swiglu_indirect(out, x, expert_pool, slot_table, topk_ids, topk_weights, params, stream)) }
    fn moe_swiglu_indirect_with_scratch(&self, out: DeviceBuf, mid_scratch: DeviceBuf, x: DeviceBuf, expert_pool: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf, topk_weights: DeviceBuf, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, moe_swiglu_indirect_with_scratch(out, mid_scratch, x, expert_pool, slot_table, topk_ids, topk_weights, params, stream)) }
    fn router_topk8(&self, topk_ids: DeviceBuf, topk_weights: DeviceBuf, x: DeviceBuf, gate_w: DeviceBuf, gate_b: Option<DeviceBuf>, hidden_size: usize, route_scale: f32, stream: Stream) -> Result<()> { fwd!(self, router_topk8(topk_ids, topk_weights, x, gate_w, gate_b, hidden_size, route_scale, stream)) }
    fn sconv_k4_decode(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, stream: Stream) -> Result<()> { fwd!(self, sconv_k4_decode(out, state, x, weight, dyn_taps, dim, head_dim, stream)) }
    fn head_l2_clip(&self, x: DeviceBuf, scale: Option<DeviceBuf>, n_heads: usize, head_dim: usize, threshold: f32, stream: Stream) -> Result<()> { fwd!(self, head_l2_clip(x, scale, n_heads, head_dim, threshold, stream)) }
    fn value_norm_no_gamma(&self, v: DeviceBuf, n_kv_heads: usize, head_dim: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, value_norm_no_gamma(v, n_kv_heads, head_dim, eps, stream)) }
    fn rel_table(&self, table: DeviceBuf, r: DeviceBuf, rel_proj: DeviceBuf, n_heads: usize, rel_extent: usize, stream: Stream) -> Result<()> { fwd!(self, rel_table(table, r, rel_proj, n_heads, rel_extent, stream)) }
    fn kv_store_fp8_decode(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, n_kv_heads: usize, max_seq: usize, head_dim: usize, slot_pos: usize, stream: Stream) -> Result<()> { fwd!(self, kv_store_fp8_decode(k_cache, k_scales, v_cache, v_scales, k_in, v_in, n_kv_heads, max_seq, head_dim, slot_pos, stream)) }
    fn flash_decode_fp8(&self, out: DeviceBuf, partial_out: DeviceBuf, partial_m: DeviceBuf, partial_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sink_logit: Option<DeviceBuf>, params: FlashDecodeParams, stream: Stream) -> Result<()> { fwd!(self, flash_decode_fp8(out, partial_out, partial_m, partial_l, q, k_cache, k_scales, v_cache, v_scales, rel_table, sink_logit, params, stream)) }
    fn gate_attn_sigmoid_mul(&self, out: DeviceBuf, attn: DeviceBuf, gate: DeviceBuf, n: usize, stream: Stream) -> Result<()> { fwd!(self, gate_attn_sigmoid_mul(out, attn, gate, n, stream)) }
    fn attn_res_mix(&self, out: DeviceBuf, blocks: Option<DeviceBuf>, cur: DeviceBuf, queries: DeviceBuf, num_blocks: usize, num_queries: usize, hidden: usize, eps: f32, normalize_values: bool, stream: Stream) -> Result<()> { fwd!(self, attn_res_mix(out, blocks, cur, queries, num_blocks, num_queries, hidden, eps, normalize_values, stream)) }
    fn loop_control_prep(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, loop_control_prep(out, cur, msg, hidden, eps, stream)) }
    fn loop_control_apply(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, gain_raw: DeviceBuf, forget_raw: DeviceBuf, n: usize, stream: Stream) -> Result<()> { fwd!(self, loop_control_apply(out, cur, msg, gain_raw, forget_raw, n, stream)) }
    fn vec_add(&self, out: DeviceBuf, a: DeviceBuf, b: DeviceBuf, n: usize, stream: Stream) -> Result<()> { fwd!(self, vec_add(out, a, b, n, stream)) }
    fn vec_scale(&self, x: DeviceBuf, alpha: f32, n: usize, stream: Stream) -> Result<()> { fwd!(self, vec_scale(x, alpha, n, stream)) }
    fn vec_copy(&self, dst: DeviceBuf, src: DeviceBuf, n: usize, stream: Stream) -> Result<()> { fwd!(self, vec_copy(dst, src, n, stream)) }
    fn zero_f32(&self, dst: DeviceBuf, n: usize, stream: Stream) -> Result<()> { fwd!(self, zero_f32(dst, n, stream)) }
    fn final_logit_softcap(&self, logits: DeviceBuf, vocab_size: usize, cap: f32, stream: Stream) -> Result<()> { fwd!(self, final_logit_softcap(logits, vocab_size, cap, stream)) }
    fn argmax_partial_f32(&self, out_vals: DeviceBuf, out_idx: DeviceBuf, x: DeviceBuf, n: usize, stream: Stream) -> Result<()> { fwd!(self, argmax_partial_f32(out_vals, out_idx, x, n, stream)) }
    fn gemm_fp8_rows_decode(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemm_fp8_rows_decode(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream)) }
    fn gemm_fp8_rows(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemm_fp8_rows(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream)) }
    fn gemv_bf16(&self, out: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemv_bf16(out, x, w_bf16, n_rows, k_cols, stream)) }
    fn gemm_bf16_rows(&self, y: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemm_bf16_rows(y, x, w_bf16, rows, n_rows, k_cols, stream)) }
    fn gemm_f32_rows(&self, y: DeviceBuf, x: DeviceBuf, w: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemm_f32_rows(y, x, w, rows, n_rows, k_cols, stream)) }
    fn attn_res_mix_rows(&self, out: DeviceBuf, blocks: Option<DeviceBuf>, cur: DeviceBuf, queries: DeviceBuf, num_blocks: usize, num_queries: usize, hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> { fwd!(self, attn_res_mix_rows(out, blocks, cur, queries, num_blocks, num_queries, hidden, eps, rows, stream)) }
    fn head_l2_clip_rows(&self, x: DeviceBuf, scale: Option<DeviceBuf>, total_heads: usize, head_dim: usize, heads_per_row: usize, threshold: f32, tau: Option<(usize, f32, f32)>, stream: Stream) -> Result<()> { fwd!(self, head_l2_clip_rows(x, scale, total_heads, head_dim, heads_per_row, threshold, tau, stream)) }
    fn sconv_k4_rows_hist(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize, hist: Option<DeviceBuf>, stream: Stream) -> Result<()> { fwd!(self, sconv_k4_rows_hist(out, state, x, weight, dyn_taps, dim, head_dim, rows, dyn_stride, hist, stream)) }
    fn sconv_rewind(&self, entries: DeviceBuf, n: usize, max_dim: usize, keep: usize, stream: Stream) -> Result<()> { fwd!(self, sconv_rewind(entries, n, max_dim, keep, stream)) }
    fn moe_rows_grouped(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, moe_rows_grouped(mid, tmp, x, xscratch, route, slot_table, pool, desc, rows, params, stream)) }
    fn router_topk8_and_moe_rows_grouped(&self, route: DeviceBuf, logits: DeviceBuf, bias: Option<DeviceBuf>, route_scale: f32, row_stride_words: usize, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, xscratch: DeviceBuf, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, router_topk8_and_moe_rows_grouped(route, logits, bias, route_scale, row_stride_words, mid, tmp, x, xscratch, slot_table, pool, desc, rows, params, stream)) }
    fn inkling2_router_doorbell_and_moe_pass1(&self, route: DeviceBuf, logits: DeviceBuf, bias: Option<DeviceBuf>, route_scale: f32, row_stride_words: usize, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, xscratch: DeviceBuf, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, params: MoeDispatchParams, doorbell: DeviceBuf, d_mc_vram: DeviceBuf, d_seq_vram: DeviceBuf, logical_layer: usize, phys_layer: usize, stream: Stream) -> Result<()> { fwd!(self, inkling2_router_doorbell_and_moe_pass1(route, logits, bias, route_scale, row_stride_words, mid, tmp, x, xscratch, slot_table, pool, desc, rows, params, doorbell, d_mc_vram, d_seq_vram, logical_layer, phys_layer, stream)) }
    fn inkling2_doorbell_wait_and_moe_pass2(&self, route: DeviceBuf, mid: DeviceBuf, tmp: DeviceBuf, xscratch: DeviceBuf, full_slot_table: DeviceBuf, merged_st: DeviceBuf, pool: DeviceBuf, desc2: DeviceBuf, rows: usize, params: MoeDispatchParams, doorbell: DeviceBuf, d_mc_vram: DeviceBuf, d_seq_vram: DeviceBuf, logical_layer: usize, phys_layer: usize, stream: Stream) -> Result<()> { fwd!(self, inkling2_doorbell_wait_and_moe_pass2(route, mid, tmp, xscratch, full_slot_table, merged_st, pool, desc2, rows, params, doorbell, d_mc_vram, d_seq_vram, logical_layer, phys_layer, stream)) }
    fn moe_post_rows(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, rows: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, moe_post_rows(out, tmp, slot_table, route, rows, hidden, stream)) }
    fn moe_post_sconv_rows(&self, cur: DeviceBuf, ffn_inp: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, state: DeviceBuf, weight: DeviceBuf, hist: Option<DeviceBuf>, hidden: usize, rows: usize, stream: Stream) -> Result<()> { fwd!(self, moe_post_sconv_rows(cur, ffn_inp, tmp, slot_table, route, state, weight, hist, hidden, rows, stream)) }
    fn mix_rows(&self, p: MixRowsParams, stream: Stream) -> Result<()> { fwd!(self, mix_rows(p, stream)) }
    fn ctrl_prep_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf)], hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> { fwd!(self, ctrl_prep_multi(items, hidden, eps, rows, stream)) }
    fn ctrl_apply_norm_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<(DeviceBuf, DeviceBuf)>)], hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> { fwd!(self, ctrl_apply_norm_multi(items, hidden, eps, rows, stream)) }
    fn f32_to_f16(&self, out: DeviceBuf, x: DeviceBuf, n: usize, stream: Stream) -> Result<()> { fwd!(self, f32_to_f16(out, x, n, stream)) }
    fn vit_gemm_bf16(&self, y: DeviceBuf, x: DeviceBuf, w: DeviceBuf, m: usize, n: usize, k: usize, stream: Stream) -> Result<()> { fwd!(self, vit_gemm_bf16(y, x, w, m, n, k, stream)) }
    fn vit_epilogue_mode(&self, out: DeviceBuf, y: DeviceBuf, bias: Option<DeviceBuf>, gamma: Option<DeviceBuf>, residual: Option<DeviceBuf>, m: usize, n: usize, gelu_mode: u32, stream: Stream) -> Result<()> { fwd!(self, vit_epilogue_mode(out, y, bias, gamma, residual, m, n, gelu_mode, stream)) }
    fn vit_ln(&self, out: DeviceBuf, x: DeviceBuf, w: DeviceBuf, b: DeviceBuf, rows: usize, n: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, vit_ln(out, x, w, b, rows, n, eps, stream)) }
    fn vit_rope(&self, qkv: DeviceBuf, rows: usize, heads: usize, cs: DeviceBuf, sn: DeviceBuf, stream: Stream) -> Result<()> { fwd!(self, vit_rope(qkv, rows, heads, cs, sn, stream)) }
    fn vit_rope_neox(&self, qkv: DeviceBuf, rows: usize, heads: usize, head_dim: usize, cs: DeviceBuf, sn: DeviceBuf, stream: Stream) -> Result<()> { fwd!(self, vit_rope_neox(qkv, rows, heads, head_dim, cs, sn, stream)) }
    fn vit_attn(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> { fwd!(self, vit_attn(out, qkv, rows, heads, stream)) }
    fn vit_attn_hd72(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> { fwd!(self, vit_attn_hd72(out, qkv, rows, heads, stream)) }
    fn vit_rms(&self, out: DeviceBuf, x: DeviceBuf, w: DeviceBuf, rows: usize, n: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, vit_rms(out, x, w, rows, n, eps, stream)) }
    fn vit_rope_il(&self, qkv: DeviceBuf, rows: usize, heads: usize, head_dim: usize, cs: DeviceBuf, sn: DeviceBuf, stream: Stream) -> Result<()> { fwd!(self, vit_rope_il(qkv, rows, heads, head_dim, cs, sn, stream)) }
    fn vit_attn_hd128(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> { fwd!(self, vit_attn_hd128(out, qkv, rows, heads, stream)) }
    fn dspark_mix_rms(&self, out: DeviceBuf, taps: DeviceBuf, tap_stride: usize, alpha: [f32; 4], w: DeviceBuf, rows: usize, d: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, dspark_mix_rms(out, taps, tap_stride, alpha, w, rows, d, eps, stream)) }
    fn dspark_head_norm_rope(&self, x: DeviceBuf, w: DeviceBuf, nh: usize, rows: usize, pos0: usize, theta: f32, eps: f32, stream: Stream) -> Result<()> { fwd!(self, dspark_head_norm_rope(x, w, nh, rows, pos0, theta, eps, stream)) }
    fn dspark_ctx_store(&self, kc: DeviceBuf, vc: DeviceBuf, k: DeviceBuf, v: DeviceBuf, pos0: usize, rows: usize, ring: usize, dim: usize, stream: Stream) -> Result<()> { fwd!(self, dspark_ctx_store(kc, vc, k, v, pos0, rows, ring, dim, stream)) }
    fn dspark_attn(&self, out: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, vc: DeviceBuf, rows: usize, p: usize, lo: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32, stream: Stream) -> Result<()> { fwd!(self, dspark_attn(out, q, kb, vb, kc, vc, rows, p, lo, ring, nh, nkv, nblk, scale, stream)) }
    fn silu_mul(&self, out: DeviceBuf, g: DeviceBuf, u: DeviceBuf, n: usize, stream: Stream) -> Result<()> { fwd!(self, silu_mul(out, g, u, n, stream)) }
    fn dspark_markov_step(&self, z: DeviceBuf, raw: DeviceBuf, state: DeviceBuf, latent: DeviceBuf, w1: DeviceBuf, drafts: DeviceBuf, step: usize, anchor: u32, h: DeviceBuf, frnn: DeviceBuf, rnn_w: DeviceBuf, rnn_b: DeviceBuf, base: DeviceBuf, fold_b: DeviceBuf, fold16: DeviceBuf, pmax: DeviceBuf, pidx: DeviceBuf, r: usize, d: usize, v: usize, cap: f32, stream: Stream) -> Result<()> { fwd!(self, dspark_markov_step(z, raw, state, latent, w1, drafts, step, anchor, h, frnn, rnn_w, rnn_b, base, fold_b, fold16, pmax, pidx, r, d, v, cap, stream)) }
    fn dspark_quant_fold_fp8(&self, dst: DeviceBuf, scales: DeviceBuf, src: DeviceBuf, r: usize, v: usize, v_pad: usize, stream: Stream) -> Result<()> { fwd!(self, dspark_quant_fold_fp8(dst, scales, src, r, v, v_pad, stream)) }
    fn dspark_markov_step_fast(&self, state: DeviceBuf, latent: DeviceBuf, w1: DeviceBuf, drafts: DeviceBuf, margins: DeviceBuf, step: usize, anchor: u32, w_dyn: DeviceBuf, frnn_proj: DeviceBuf, hb_proj: DeviceBuf, rnn_b: DeviceBuf, base: DeviceBuf, fold_b: DeviceBuf, fold_fp8: DeviceBuf, fold_scales: DeviceBuf, pmax: DeviceBuf, pidx: DeviceBuf, pmax2: DeviceBuf, r: usize, v: usize, v_pad: usize, stream: Stream) -> Result<()> { fwd!(self, dspark_markov_step_fast(state, latent, w1, drafts, margins, step, anchor, w_dyn, frnn_proj, hb_proj, rnn_b, base, fold_b, fold_fp8, fold_scales, pmax, pidx, pmax2, r, v, v_pad, stream)) }
    fn argmax_rows_fast(&self, out: DeviceBuf, scratch: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> { fwd!(self, argmax_rows_fast(out, scratch, x, rows, n, stream)) }
    fn attn_prefill_fp8_split(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>, params: PrefillAttnParams, stream: Stream) -> Result<()> { fwd!(self, attn_prefill_fp8_split(out, part_o, part_m, part_l, q, k_cache, k_scales, v_cache, v_scales, rel_table, sinks, params, stream)) }
    fn dspark_ctx_store_fp8(&self, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf, k: DeviceBuf, v: DeviceBuf, pos0: usize, rows: usize, ring: usize, nkv: usize, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> { fwd!(self, dspark_ctx_store_fp8(kc, ks, vc, vs, k, v, pos0, rows, ring, nkv, v_q4, page_table, stream)) }
    fn dspark_attn_fp8(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf, rows: usize, p: usize, lo: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> { fwd!(self, dspark_attn_fp8(out, part_o, part_m, part_l, q, kb, vb, kc, ks, vc, vs, rows, p, lo, ring, nh, nkv, nblk, scale, v_q4, page_table, stream)) }
    fn dspark_embed_prep(&self, res: DeviceBuf, xn: DeviceBuf, anchor_in: DeviceBuf, embed_norm: DeviceBuf, mask_embed: DeviceBuf, in_ln: DeviceBuf, d: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, dspark_embed_prep(res, xn, anchor_in, embed_norm, mask_embed, in_ln, d, eps, stream)) }
    fn add_rmsnorm_rows(&self, res: DeviceBuf, xn: DeviceBuf, tmp: DeviceBuf, w: DeviceBuf, rows: usize, d: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, add_rmsnorm_rows(res, xn, tmp, w, rows, d, eps, stream)) }
    fn dspark_qk_norm_rope(&self, q: DeviceBuf, k: DeviceBuf, qw: DeviceBuf, kw: DeviceBuf, hq: usize, hk: usize, rows: usize, pos0: usize, theta: f32, eps: f32, stream: Stream) -> Result<()> { fwd!(self, dspark_qk_norm_rope(q, k, qw, kw, hq, hk, rows, pos0, theta, eps, stream)) }
    fn dflash2_attn_fp8(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf, rows: usize, p: usize, window: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> { fwd!(self, dflash2_attn_fp8(out, part_o, part_m, part_l, q, kb, vb, kc, ks, vc, vs, rows, p, window, ring, nh, nkv, nblk, scale, v_q4, page_table, stream)) }
    fn dflash2_conv_prepare(&self, out: DeviceBuf, x: DeviceBuf, coeff: DeviceBuf, base: DeviceBuf, rows: usize, d: usize, group_size: usize, stream: Stream) -> Result<()> { fwd!(self, dflash2_conv_prepare(out, x, coeff, base, rows, d, group_size, stream)) }
    fn dflash2_conv_finish_add_rmsnorm(&self, res: DeviceBuf, xn: DeviceBuf, tmp: DeviceBuf, coeff: DeviceBuf, base: DeviceBuf, w: DeviceBuf, rows: usize, d: usize, group_size: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, dflash2_conv_finish_add_rmsnorm(res, xn, tmp, coeff, base, w, rows, d, group_size, eps, stream)) }
    fn topk16_rows(&self, out_val: DeviceBuf, out_idx: DeviceBuf, part_val: DeviceBuf, part_idx: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> { fwd!(self, topk16_rows(out_val, out_idx, part_val, part_idx, x, rows, n, stream)) }
    fn device_address(&self, buf: DeviceBuf) -> Result<u64> { fwd!(self, device_address(buf)) }
    fn argmax_rows(&self, out: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> { fwd!(self, argmax_rows(out, x, rows, n, stream)) }
    fn sconv_k4_rows(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize, stream: Stream) -> Result<()> { fwd!(self, sconv_k4_rows(out, state, x, weight, dyn_taps, dim, head_dim, rows, dyn_stride, stream)) }
    fn kv_store_fp8_rows(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, n_kv_heads: usize, max_seq: usize, head_dim: usize, pos0: usize, rows: usize, is_local: bool, page_table: Option<DeviceBuf>, v_q4: bool, stream: Stream) -> Result<()> { fwd!(self, kv_store_fp8_rows(k_cache, k_scales, v_cache, v_scales, k_in, v_in, n_kv_heads, max_seq, head_dim, pos0, rows, is_local, page_table, v_q4, stream)) }
    fn attn_prefill_fp8(&self, out: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>, params: PrefillAttnParams, stream: Stream) -> Result<()> { fwd!(self, attn_prefill_fp8(out, q, k_cache, k_scales, v_cache, v_scales, rel_table, sinks, params, stream)) }
    fn router_topk8_rows(&self, route: DeviceBuf, logits: DeviceBuf, bias: Option<DeviceBuf>, route_scale: f32, rows: usize, row_stride_words: usize, stream: Stream) -> Result<()> { fwd!(self, router_topk8_rows(route, logits, bias, route_scale, rows, row_stride_words, stream)) }
    fn loop_control_prep_rows(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> { fwd!(self, loop_control_prep_rows(out, cur, msg, hidden, eps, rows, stream)) }
    fn moe_grouped(&self, out: DeviceBuf, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, route: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, params: GroupedMoeParams, reduce: bool, stream: Stream) -> Result<()> { fwd!(self, moe_grouped(out, mid, tmp, x, route, pool, desc, params, reduce, stream)) }
    fn moe_grouped_item_pairs(&self, weight_dtype: DType) -> Option<usize> { fwd!(self, moe_grouped_item_pairs(weight_dtype)) }
    fn attn_tile_bytes_per_key(&self) -> usize { fwd!(self, attn_tile_bytes_per_key()) }
    fn prefetch_weights(&self, bufs: &[DeviceBuf], stream: Stream) -> Result<()> { fwd!(self, prefetch_weights(bufs, stream)) }
    fn prefill_attn_inline_rel(&self, rows: usize, decode_rows: bool, d_rel: usize) -> bool { fwd!(self, prefill_attn_inline_rel(rows, decode_rows, d_rel)) }
    fn moe_decode_experts(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, moe_decode_experts(mid, tmp, x, pool, slot_table, topk_ids, params, stream)) }
    fn moe_decode_rows(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, moe_decode_rows(mid, tmp, x, pool, slot_table, route, rows, params, stream)) }
    fn moe_decode_post(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf, topk_weights: DeviceBuf, top_k: usize, sconv: Option<(DeviceBuf, DeviceBuf, DeviceBuf)>, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, moe_decode_post(out, tmp, slot_table, topk_ids, topk_weights, top_k, sconv, hidden, stream)) }
    fn attn_prep_decode(&self, p: AttnPrepParams, stream: Stream) -> Result<()> { fwd!(self, attn_prep_decode(p, stream)) }
    fn attn_prep_rows(&self, p: AttnPrepParams, hist: Option<(DeviceBuf, DeviceBuf)>, pos0: usize, is_local: bool, rows: usize, tau: Option<(f32, f32)>, stream: Stream) -> Result<()> { fwd!(self, attn_prep_rows(p, hist, pos0, is_local, rows, tau, stream)) }
    fn attn_prep_rows_multi(&self, items: &[(AttnPrepParams, Option<(DeviceBuf, DeviceBuf)>, usize, usize)], is_local: bool, tau: Option<(f32, f32)>, stream: Stream) -> Result<()> { fwd!(self, attn_prep_rows_multi(items, is_local, tau, stream)) }
    fn attn_prefill_fp8_split_multi(&self, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, Option<DeviceBuf>, PrefillAttnParams, usize)], stream: Stream) -> Result<()> { fwd!(self, attn_prefill_fp8_split_multi(part_o, part_m, part_l, items, stream)) }
    fn sconv_k4_rows_multi(&self, weight: DeviceBuf, dim: usize, items: &[(DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize)], stream: Stream) -> Result<()> { fwd!(self, sconv_k4_rows_multi(weight, dim, items, stream)) }
    fn moe_post_sconv_rows_multi(&self, slot_table: DeviceBuf, weight: DeviceBuf, hidden: usize, items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize)], stream: Stream) -> Result<()> { fwd!(self, moe_post_sconv_rows_multi(slot_table, weight, hidden, items, stream)) }
    fn fused_mix_decode(&self, p: FusedMixParams, stream: Stream) -> Result<()> { fwd!(self, fused_mix_decode(p, stream)) }
    fn gemv_multi_rows(&self, segs: &[GemvSegment], rows: usize, stream: Stream) -> Result<()> { fwd!(self, gemv_multi_rows(segs, rows, stream)) }
    fn gemv_multi(&self, segs: &[GemvSegment], stream: Stream) -> Result<()> { fwd!(self, gemv_multi(segs, stream)) }
    fn moe_reduce_rows(&self, out: DeviceBuf, tmp: DeviceBuf, hidden: usize, rows: usize, stream: Stream) -> Result<()> { fwd!(self, moe_reduce_rows(out, tmp, hidden, rows, stream)) }
    fn logits_filter_rows(&self, out_idx: DeviceBuf, out_val: DeviceBuf, counts: DeviceBuf, row_max: DeviceBuf, scratch: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, margin: f32, cap: usize, stream: Stream) -> Result<()> { fwd!(self, logits_filter_rows(out_idx, out_val, counts, row_max, scratch, x, rows, n, margin, cap, stream)) }
    fn qwen4_rmsnorm_1plus(&self, out: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, rows: usize, groups: usize, group_size: usize, weight_per_group: bool, eps: f32, stream: Stream) -> Result<()> { fwd!(self, qwen4_rmsnorm_1plus(out, x, weight, rows, groups, group_size, weight_per_group, eps, stream)) }
    fn qwen4_repeat_hc(&self, out: DeviceBuf, emb: DeviceBuf, rows: usize, hc_count: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_repeat_hc(out, emb, rows, hc_count, hidden, stream)) }
    fn qwen4_scale_silu(&self, x: DeviceBuf, scale: f32, n: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_scale_silu(x, scale, n, stream)) }
    fn qwen4_hc_mix_reduce(&self, out: DeviceBuf, w_up: DeviceBuf, h_norm: DeviceBuf, rows: usize, hc_count: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_hc_mix_reduce(out, w_up, h_norm, rows, hc_count, hidden, stream)) }
    fn qwen4_hc_inject(&self, hyper: DeviceBuf, y: DeviceBuf, inj_raw: DeviceBuf, next_norm: Option<(DeviceBuf, DeviceBuf, f32)>, shared_add: Option<(DeviceBuf, DeviceBuf)>, rows: usize, hc_count: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_hc_inject(hyper, y, inj_raw, next_norm, shared_add, rows, hc_count, hidden, stream)) }
    fn qwen4_ple_gate(&self, gv_out: DeviceBuf, key_normed: DeviceBuf, query_normed: DeviceBuf, value: DeviceBuf, rows: usize, hc_count: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_ple_gate(gv_out, key_normed, query_normed, value, rows, hc_count, hidden, stream)) }
    fn qwen4_ple_conv_add(&self, hyper: DeviceBuf, state: DeviceBuf, gv: DeviceBuf, gv_norm: DeviceBuf, weight: DeviceBuf, hist: Option<DeviceBuf>, dim: usize, rows: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_ple_conv_add(hyper, state, gv, gv_norm, weight, hist, dim, rows, stream)) }
    fn qwen4_gdn_conv1d_silu(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, hist: Option<DeviceBuf>, dim: usize, rows: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_gdn_conv1d_silu(out, state, x, weight, hist, dim, rows, stream)) }
    fn qwen4_gdn_gate(&self, beta_out: DeviceBuf, g_out: DeviceBuf, a_raw: DeviceBuf, b_raw: DeviceBuf, a_log: DeviceBuf, dt_bias: DeviceBuf, num_v_heads: usize, rows: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_gdn_gate(beta_out, g_out, a_raw, b_raw, a_log, dt_bias, num_v_heads, rows, stream)) }
    fn qwen4_gdn_recurrent(&self, out: DeviceBuf, state_out: DeviceBuf, state_in: DeviceBuf, qkv_conv: DeviceBuf, beta: DeviceBuf, g: DeviceBuf, num_k_heads: usize, num_v_heads: usize, rows: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_gdn_recurrent(out, state_out, state_in, qkv_conv, beta, g, num_k_heads, num_v_heads, rows, stream)) }
    fn qwen4_rmsnorm_gated(&self, out: DeviceBuf, x: DeviceBuf, z: DeviceBuf, weight: DeviceBuf, num_v_heads: usize, rows: usize, eps: f32, use_silu: bool, stream: Stream) -> Result<()> { fwd!(self, qwen4_rmsnorm_gated(out, x, z, weight, num_v_heads, rows, eps, use_silu, stream)) }
    fn qwen4_qsa_prep(&self, q_out: DeviceBuf, gate_out: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, qg_in: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, q_norm_w: DeviceBuf, k_norm_w: DeviceBuf, page_table: DeviceBuf, n_q_heads: usize, n_kv_heads: usize, pos0: usize, rows: usize, rope_theta: f32, eps: f32, pos_thw: Option<DeviceBuf>, rope_delta: i32, stream: Stream) -> Result<()> { fwd!(self, qwen4_qsa_prep(q_out, gate_out, k_cache, k_scales, v_cache, v_scales, qg_in, k_in, v_in, q_norm_w, k_norm_w, page_table, n_q_heads, n_kv_heads, pos0, rows, rope_theta, eps, pos_thw, rope_delta, stream)) }
    fn qwen4_qsa_indexer(&self, iq_scratch: DeviceBuf, scores_scratch: DeviceBuf, topk_groups_out: DeviceBuf, ik_comp: DeviceBuf, ik_tail: DeviceBuf, index_qk: DeviceBuf, q_ln_w: DeviceBuf, k_ln_w: DeviceBuf, pos0: usize, rows: usize, score_stride: usize, budget_groups: usize, rope_theta: f32, eps: f32, pos_thw: Option<DeviceBuf>, rope_delta: i32, stream: Stream) -> Result<()> { fwd!(self, qwen4_qsa_indexer(iq_scratch, scores_scratch, topk_groups_out, ik_comp, ik_tail, index_qk, q_ln_w, k_ln_w, pos0, rows, score_stride, budget_groups, rope_theta, eps, pos_thw, rope_delta, stream)) }
    fn qwen4_qsa_attn(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, gate: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, page_table: DeviceBuf, topk_groups: Option<DeviceBuf>, n_q_heads: usize, n_kv_heads: usize, pos0: usize, rows: usize, budget_groups: usize, num_splits: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_qsa_attn(out, part_o, part_m, part_l, q, gate, k_cache, k_scales, v_cache, v_scales, page_table, topk_groups, n_q_heads, n_kv_heads, pos0, rows, budget_groups, num_splits, stream)) }
    fn qwen4_router_softmax_topk8(&self, route: DeviceBuf, logits: DeviceBuf, num_experts: usize, rows: usize, row_stride_words: usize, norm_topk_prob: bool, stream: Stream) -> Result<()> { fwd!(self, qwen4_router_softmax_topk8(route, logits, num_experts, rows, row_stride_words, norm_topk_prob, stream)) }
    fn qwen4_moe_rows_grouped_256(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, qwen4_moe_rows_grouped_256(mid, tmp, x, xscratch, route, slot_table, pool, desc, rows, params, stream)) }
    fn qwen4_shared_gate_add(&self, out: DeviceBuf, routed: DeviceBuf, shared: DeviceBuf, gate_scalar: DeviceBuf, rows: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_shared_gate_add(out, routed, shared, gate_scalar, rows, hidden, stream)) }
    fn set_small_rows_split_warps(&self, warps: u32) { fwd!(self, set_small_rows_split_warps(warps)) }
    fn tag_auto_graph(&self, stream: Stream, tag: u64) { fwd!(self, tag_auto_graph(stream, tag)) }
    fn auto_graph_fork(&self, stream: Stream) { fwd!(self, auto_graph_fork(stream)) }
    fn auto_graph_branch(&self, stream: Stream) { fwd!(self, auto_graph_branch(stream)) }
    fn auto_graph_join(&self, stream: Stream) { fwd!(self, auto_graph_join(stream)) }
    fn auto_graph_stats(&self) -> Option<(u64, u64, u64, u64, u64)> {
        match self {
            GpuBackend::Hip(b) => ComputeBackend::auto_graph_stats(b),
            GpuBackend::Cuda(b) => ComputeBackend::auto_graph_stats(b),
        }
    }
    fn qwen4_moe_group_prefill_256(&self, desc: DeviceBuf, route: DeviceBuf, slot_table: DeviceBuf, rows: usize, item_pairs: usize, pairs_off_bytes: usize, max_work: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_moe_group_prefill_256(desc, route, slot_table, rows, item_pairs, pairs_off_bytes, max_work, stream)) }
    fn qwen4_hc_up_mix_reduce_fp8(&self, x_mixed: DeviceBuf, x16_out: Option<DeviceBuf>, hc_down: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, h_norm: DeviceBuf, rows: usize, hc_count: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_hc_up_mix_reduce_fp8(x_mixed, x16_out, hc_down, w_fp8, row_scales, h_norm, rows, hc_count, hidden, stream)) }
    fn qwen4_hc_down_inj_fp8(&self, y_down: DeviceBuf, y_inj: DeviceBuf, x: DeviceBuf, w_down: DeviceBuf, sc_down: DeviceBuf, w_inj: DeviceBuf, sc_inj: DeviceBuf, rows: usize, n_down: usize, n_inj: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_hc_down_inj_fp8(y_down, y_inj, x, w_down, sc_down, w_inj, sc_inj, rows, n_down, n_inj, k_cols, stream)) }
    fn gemm_fp8_multi_rows(&self, x: DeviceBuf, outs: &[(DeviceBuf, DeviceBuf, DeviceBuf, usize)], rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemm_fp8_multi_rows(x, outs, rows, k_cols, stream)) }
    fn qwen4_router_moe_rows_grouped_256(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf, router_logits: DeviceBuf, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, num_experts: usize, rows: usize, norm_topk_prob: bool, skip_x16: bool, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, qwen4_router_moe_rows_grouped_256(mid, tmp, x, xscratch, route, router_logits, slot_table, pool, desc, num_experts, rows, norm_topk_prob, skip_x16, params, stream)) }
    fn qwen4_hc_inject_moe(&self, hyper: DeviceBuf, moe_tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, inj_raw: DeviceBuf, next_norm: Option<(DeviceBuf, DeviceBuf, f32)>, shared_add: Option<(DeviceBuf, DeviceBuf)>, scratch_block_out: DeviceBuf, rows: usize, hc_count: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_hc_inject_moe(hyper, moe_tmp, slot_table, route, inj_raw, next_norm, shared_add, scratch_block_out, rows, hc_count, hidden, stream)) }
    fn vec_copy_batch(&self, items: &[(DeviceBuf, DeviceBuf, usize)], stream: Stream) -> Result<()> { fwd!(self, vec_copy_batch(items, stream)) }
    fn qwen4_gdn_recurrent_rollback_batch(&self, scratch_out: DeviceBuf, layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)], num_k_heads: usize, num_v_heads: usize, rows: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_gdn_recurrent_rollback_batch(scratch_out, layers, num_k_heads, num_v_heads, rows, stream)) }
    fn gemm_fp8_swiglu_rows(&self, y: DeviceBuf, g: DeviceBuf, u: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemm_fp8_swiglu_rows(y, g, u, w_fp8, row_scales, rows, n_rows, k_cols, stream)) }
    fn qwen4_gdn_conv1d_silu_gate(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, hist: Option<DeviceBuf>, beta_out: DeviceBuf, g_out: DeviceBuf, a_raw: DeviceBuf, b_raw: DeviceBuf, a_log: DeviceBuf, dt_bias: DeviceBuf, dim: usize, num_v_heads: usize, rows: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_gdn_conv1d_silu_gate(out, state, x, weight, hist, beta_out, g_out, a_raw, b_raw, a_log, dt_bias, dim, num_v_heads, rows, stream)) }
    fn nemochonk_wide_read_rmsnorm(&self, out: DeviceBuf, streams: DeviceBuf, alpha: [f32; 3], norm_w: Option<DeviceBuf>, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_read_rmsnorm(out, streams, alpha, norm_w, rows, hidden, eps, stream)) }
    fn nemochonk_wide_read_dual_rmsnorm(&self, out_a: DeviceBuf, out_b: DeviceBuf, streams: DeviceBuf, alpha_a: [f32; 3], norm_w_a: DeviceBuf, alpha_b: [f32; 3], norm_w_b: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_read_dual_rmsnorm(out_a, out_b, streams, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream)) }
    fn nemochonk_wide_write(&self, streams: DeviceBuf, update: DeviceBuf, add_update2: Option<DeviceBuf>, gamma: [f32; 3], w: [f32; 3], rows: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_write(streams, update, add_update2, gamma, w, rows, hidden, stream)) }
    fn nemochonk_wide_write_read_rmsnorm(&self, out: DeviceBuf, streams: DeviceBuf, update: DeviceBuf, add_update2: Option<DeviceBuf>, gamma: [f32; 3], w: [f32; 3], alpha: [f32; 3], norm_w: Option<DeviceBuf>, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_write_read_rmsnorm(out, streams, update, add_update2, gamma, w, alpha, norm_w, rows, hidden, eps, stream)) }
    fn nemochonk_wide_write_read_dual_rmsnorm(&self, out_a: DeviceBuf, out_b: DeviceBuf, streams: DeviceBuf, update: DeviceBuf, add_update2: Option<DeviceBuf>, gamma: [f32; 3], w: [f32; 3], alpha_a: [f32; 3], norm_w_a: DeviceBuf, alpha_b: [f32; 3], norm_w_b: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_write_read_dual_rmsnorm(out_a, out_b, streams, update, add_update2, gamma, w, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream)) }
    fn nemochonk_clamped_relu2(&self, out: DeviceBuf, x: DeviceBuf, n: usize, clamp_scale: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_clamped_relu2(out, x, n, clamp_scale, stream)) }
    fn gemm_fp8_rows_decode_relu2(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, clamp_scale: f32, stream: Stream) -> Result<()> { fwd!(self, gemm_fp8_rows_decode_relu2(y, x, w_fp8, row_scales, rows, n_rows, k_cols, clamp_scale, stream)) }
    fn supports_fp8_sparse_w2(&self) -> bool { fwd!(self, supports_fp8_sparse_w2()) }
    fn gemm_fp8_rows_decode_relu2_idx(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, nz_meta: DeviceBuf, next_nz_meta: Option<DeviceBuf>, zero_y: Option<DeviceBuf>, zero_n: usize, rows: usize, n_rows: usize, k_cols: usize, clamp_scale: f32, stream: Stream) -> Result<()> { fwd!(self, gemm_fp8_rows_decode_relu2_idx(y, x, w_fp8, row_scales, nz_meta, next_nz_meta, zero_y, zero_n, rows, n_rows, k_cols, clamp_scale, stream)) }
    fn gemm_fp8_w2_sparse(&self, y: DeviceBuf, x: DeviceBuf, w_fp8_nm: DeviceBuf, row_scales: DeviceBuf, nz_meta: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemm_fp8_w2_sparse(y, x, w_fp8_nm, row_scales, nz_meta, rows, n_rows, k_cols, stream)) }
    fn gemm_fp8_nt_rows(&self, y: DeviceBuf, x: DeviceBuf, w_fp8_nm: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, gemm_fp8_nt_rows(y, x, w_fp8_nm, row_scales, rows, n_rows, k_cols, stream)) }
    fn gemm_fp8_rows_from_relu2(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, clamp_scale: f32, stream: Stream) -> Result<bool> { fwd!(self, gemm_fp8_rows_from_relu2(y, x, w_fp8, row_scales, rows, n_rows, k_cols, clamp_scale, stream)) }
    fn gemm_fp8_nt_rows_from_relu2(&self, y: DeviceBuf, x: DeviceBuf, w_fp8_nm: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, clamp_scale: f32, stream: Stream) -> Result<bool> { fwd!(self, gemm_fp8_nt_rows_from_relu2(y, x, w_fp8_nm, row_scales, rows, n_rows, k_cols, clamp_scale, stream)) }
    fn nemochonk_gdp_recurrent(&self, out: DeviceBuf, state_out: DeviceBuf, state_in: DeviceBuf, qkv_conv: DeviceBuf, a_raw: DeviceBuf, b_raw: DeviceBuf, a_log: DeviceBuf, dt_bias: DeviceBuf, num_heads: usize, num_householder: usize, decay_lower_bound: f32, rows: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_recurrent(out, state_out, state_in, qkv_conv, a_raw, b_raw, a_log, dt_bias, num_heads, num_householder, decay_lower_bound, rows, stream)) }
    fn nemochonk_gdp_prefill_wy(&self, out: DeviceBuf, state_out: DeviceBuf, state_in: DeviceBuf, qkv_conv: DeviceBuf, a_raw: DeviceBuf, b_raw: DeviceBuf, a_log: DeviceBuf, dt_bias: DeviceBuf, wy_scratch: DeviceBuf, num_heads: usize, num_householder: usize, decay_lower_bound: f32, rows: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_prefill_wy(out, state_out, state_in, qkv_conv, a_raw, b_raw, a_log, dt_bias, wy_scratch, num_heads, num_householder, decay_lower_bound, rows, stream)) }
    fn nemochonk_gdp_recurrent_rollback_batch(&self, layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)], num_heads: usize, num_householder: usize, decay_lower_bound: f32, rows: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_recurrent_rollback_batch(layers, num_heads, num_householder, decay_lower_bound, rows, stream)) }
    fn nemochonk_gdp_recurrent_rollback_multi(&self, shared_weights: &[(DeviceBuf, DeviceBuf)], lanes: &[(&[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)], usize)], num_heads: usize, num_householder: usize, decay_lower_bound: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_recurrent_rollback_multi(shared_weights, lanes, num_heads, num_householder, decay_lower_bound, stream)) }
    fn nemochonk_gdp_rmsnorm_gated(&self, out: DeviceBuf, o_in: DeviceBuf, z_gate: DeviceBuf, weight: DeviceBuf, num_heads: usize, head_dim: usize, rows: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_rmsnorm_gated(out, o_in, z_gate, weight, num_heads, head_dim, rows, eps, stream)) }
    fn supports_nemochonk_norm_fp8(&self) -> bool { fwd!(self, supports_nemochonk_norm_fp8()) }
    fn nemochonk_gdp_rmsnorm_gated_fp8(&self, out_fp8: DeviceBuf, out_fp8_scale: DeviceBuf, o_in: DeviceBuf, z_gate: DeviceBuf, weight: DeviceBuf, num_heads: usize, head_dim: usize, rows: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_rmsnorm_gated_fp8(out_fp8, out_fp8_scale, o_in, z_gate, weight, num_heads, head_dim, rows, eps, stream)) }
    fn nemochonk_layernorm(&self, out: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, bias: DeviceBuf, rows: usize, dim: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_layernorm(out, x, weight, bias, rows, dim, eps, stream)) }
    fn nemochonk_layernorm_fp8(&self, out_fp8: DeviceBuf, out_fp8_scale: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, bias: DeviceBuf, rows: usize, dim: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_layernorm_fp8(out_fp8, out_fp8_scale, x, weight, bias, rows, dim, eps, stream)) }
    fn nemochonk_dsa_kv_store(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, ik_cache: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, ik_raw: DeviceBuf, k_ln_w: DeviceBuf, k_ln_b: DeviceBuf, page_table: DeviceBuf, pos0: usize, rows: usize, ln_eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_kv_store(k_cache, k_scales, v_cache, v_scales, ik_cache, k_in, v_in, ik_raw, k_ln_w, k_ln_b, page_table, pos0, rows, ln_eps, stream)) }
    fn nemochonk_dsa_indexer_topk(&self, scores_scratch: DeviceBuf, topk_indices_out: DeviceBuf, q_idx: DeviceBuf, w_idx_raw: DeviceBuf, ik_cache: DeviceBuf, page_table: DeviceBuf, pos0: usize, rows: usize, score_stride: usize, topk: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_indexer_topk(scores_scratch, topk_indices_out, q_idx, w_idx_raw, ik_cache, page_table, pos0, rows, score_stride, topk, stream)) }
    fn supports_nemochonk_fp8_ik(&self) -> bool { fwd!(self, supports_nemochonk_fp8_ik()) }
    fn supports_nemochonk_verify_batch_kernels(&self) -> bool { fwd!(self, supports_nemochonk_verify_batch_kernels()) }
    fn nemochonk_gdn_conv1d_silu_verify_batch(&self, lanes: &[(DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize, usize)], x: DeviceBuf, weight: DeviceBuf, dim: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdn_conv1d_silu_verify_batch(lanes, x, weight, dim, stream)) }
    fn nemochonk_gdp_recurrent_verify_batch(&self, out: DeviceBuf, lanes: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, usize, usize)], a_log: DeviceBuf, dt_bias: DeviceBuf, num_heads: usize, num_householder: usize, decay_lower_bound: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_recurrent_verify_batch(out, lanes, a_log, dt_bias, num_heads, num_householder, decay_lower_bound, stream)) }
    fn nemochonk_dsa_kv_store_fp8_verify_batch(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, ik_cache: DeviceBuf, ik_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, ik_raw: DeviceBuf, k_ln_w: DeviceBuf, k_ln_b: DeviceBuf, lanes: &[(DeviceBuf, usize, usize, usize)], ln_eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_kv_store_fp8_verify_batch(k_cache, k_scales, v_cache, v_scales, ik_cache, ik_scales, k_in, v_in, ik_raw, k_ln_w, k_ln_b, lanes, ln_eps, stream)) }
    fn nemochonk_dsa_mqa_attn_verify_batch(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, lanes: &[(DeviceBuf, Option<DeviceBuf>, usize, usize, usize, usize)], n_q_heads: usize, topk: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_mqa_attn_verify_batch(out, part_o, part_m, part_l, q, k_cache, k_scales, v_cache, v_scales, lanes, n_q_heads, topk, stream)) }
    fn nemochonk_dsa_kv_store_fp8(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, ik_cache: DeviceBuf, ik_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, ik_raw: DeviceBuf, k_ln_w: DeviceBuf, k_ln_b: DeviceBuf, page_table: DeviceBuf, pos0: usize, rows: usize, ln_eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_kv_store_fp8(k_cache, k_scales, v_cache, v_scales, ik_cache, ik_scales, k_in, v_in, ik_raw, k_ln_w, k_ln_b, page_table, pos0, rows, ln_eps, stream)) }
    fn nemochonk_dsa_indexer_topk_fp8(&self, scores_scratch: DeviceBuf, topk_indices_out: DeviceBuf, q_idx: DeviceBuf, w_idx_raw: DeviceBuf, ik_cache: DeviceBuf, ik_scales: DeviceBuf, page_table: DeviceBuf, pos0: usize, rows: usize, score_stride: usize, topk: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_indexer_topk_fp8(scores_scratch, topk_indices_out, q_idx, w_idx_raw, ik_cache, ik_scales, page_table, pos0, rows, score_stride, topk, stream)) }
    fn nemochonk_dsa_mqa_attn(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, page_table: DeviceBuf, topk_indices: Option<DeviceBuf>, n_q_heads: usize, pos0: usize, rows: usize, topk: usize, num_splits: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_mqa_attn(out, part_o, part_m, part_l, q, k_cache, k_scales, v_cache, v_scales, page_table, topk_indices, n_q_heads, pos0, rows, topk, num_splits, stream)) }
    fn nemochonk_router_topk10(&self, route: DeviceBuf, logits: DeviceBuf, router_biases: DeviceBuf, routed_scale: f32, bias_in_logit_space: bool, num_experts: usize, rows: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_router_topk10(route, logits, router_biases, routed_scale, bias_in_logit_space, num_experts, rows, stream)) }
    fn pinned_device_address(&self, buf: PinnedBuf) -> Option<u64> { fwd!(self, pinned_device_address(buf)) }
    fn nemochonk_plan_rescue(&self, p: smalltide_core::backend::NemoChonkRescue, stream: Stream) -> Result<()> { fwd!(self, nemochonk_plan_rescue(p, stream)) }
    fn nemochonk_stage_rescue(&self, p: smalltide_core::backend::NemoChonkRescue, stream: Stream) -> Result<()> { fwd!(self, nemochonk_stage_rescue(p, stream)) }
    fn nemochonk_doorbell_publish(&self, mapped_ring: DeviceBuf, d_mc_vram: Option<DeviceBuf>, route: DeviceBuf, slot_table: DeviceBuf, z_in: DeviceBuf, layer: usize, rows: usize, hidden: usize, step_seq: u64, stream: Stream) -> Result<()> { fwd!(self, nemochonk_doorbell_publish(mapped_ring, d_mc_vram, route, slot_table, z_in, layer, rows, hidden, step_seq, stream)) }
    fn nemochonk_doorbell_wait_scatter(&self, moe_tmp: DeviceBuf, mapped_ring: DeviceBuf, d_mc_vram: Option<DeviceBuf>, layer: usize, hidden: usize, step_seq: u64, stream: Stream) -> Result<()> { fwd!(self, nemochonk_doorbell_wait_scatter(moe_tmp, mapped_ring, d_mc_vram, layer, hidden, step_seq, stream)) }
    fn supports_nemochonk_direct_pcie_decode(&self) -> bool { fwd!(self, supports_nemochonk_direct_pcie_decode()) }
    fn nemochonk_moe_mxfp4_grouped(&self, mid: DeviceBuf, tmp: DeviceBuf, z_in: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, nemochonk_moe_mxfp4_grouped(mid, tmp, z_in, xscratch, route, slot_table, pool, desc, rows, params, stream)) }
    fn nemochonk_moe_mxfp4_grouped_direct(&self, mid: DeviceBuf, tmp: DeviceBuf, z_in: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, host_slabs: Option<DeviceBuf>, hit_counts: Option<DeviceBuf>, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, nemochonk_moe_mxfp4_grouped_direct(mid, tmp, z_in, xscratch, route, slot_table, pool, desc, host_slabs, hit_counts, rows, params, stream)) }
    fn nemochonk_router_moe_mxfp4_grouped(&self, mid: DeviceBuf, tmp: DeviceBuf, z_in: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf, router_logits: DeviceBuf, router_biases: DeviceBuf, routed_scale: f32, bias_in_logit_space: bool, num_experts: usize, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, nemochonk_router_moe_mxfp4_grouped(mid, tmp, z_in, xscratch, route, router_logits, router_biases, routed_scale, bias_in_logit_space, num_experts, slot_table, pool, desc, rows, params, stream)) }
    fn nemochonk_router_moe_mxfp4_grouped_direct(&self, mid: DeviceBuf, tmp: DeviceBuf, z_in: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf, router_logits: DeviceBuf, router_biases: DeviceBuf, routed_scale: f32, bias_in_logit_space: bool, num_experts: usize, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, host_slabs: Option<DeviceBuf>, hit_counts: Option<DeviceBuf>, rows: usize, params: MoeDispatchParams, stream: Stream) -> Result<()> { fwd!(self, nemochonk_router_moe_mxfp4_grouped_direct(mid, tmp, z_in, xscratch, route, router_logits, router_biases, routed_scale, bias_in_logit_space, num_experts, slot_table, pool, desc, host_slabs, hit_counts, rows, params, stream)) }
    fn nemochonk_moe_tmp_bf16_active(&self, rows: usize) -> bool { fwd!(self, nemochonk_moe_tmp_bf16_active(rows)) }
    fn nemochonk_moe_reduce_norm(&self, out: DeviceBuf, tmp: DeviceBuf, route: DeviceBuf, renorm_slot_table: Option<DeviceBuf>, norm_w: DeviceBuf, rows: usize, hidden: usize, top_k: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_moe_reduce_norm(out, tmp, route, renorm_slot_table, norm_w, rows, hidden, top_k, eps, stream)) }
    fn nemochonk_moe_reduce_norm_fp8(&self, out_fp8: DeviceBuf, out_fp8_scale: DeviceBuf, tmp: DeviceBuf, route: DeviceBuf, renorm_slot_table: Option<DeviceBuf>, norm_w: DeviceBuf, rows: usize, hidden: usize, top_k: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_moe_reduce_norm_fp8(out_fp8, out_fp8_scale, tmp, route, renorm_slot_table, norm_w, rows, hidden, top_k, eps, stream)) }
    fn nemochonk_mtp_input_norm_cat(&self, out_cat: DeviceBuf, emb_in: DeviceBuf, h_in: DeviceBuf, norm_e_w: DeviceBuf, norm_h_w: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_mtp_input_norm_cat(out_cat, emb_in, h_in, norm_e_w, norm_h_w, rows, hidden, eps, stream)) }
    fn supports_nemochonk_zero_sync_draft(&self) -> bool { fwd!(self, supports_nemochonk_zero_sync_draft()) }
    fn nemochonk_embed_from_dev_id_bf16(&self, out: DeviceBuf, emb_bf16: DeviceBuf, token_ids: DeviceBuf, count: usize, hidden: usize, vocab_cap: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_embed_from_dev_id_bf16(out, emb_bf16, token_ids, count, hidden, vocab_cap, stream)) }
    fn nemochonk_sample_filtered_topp_minp(&self, out_token: DeviceBuf, out_q_slot: DeviceBuf, in_cnt: DeviceBuf, in_ids: DeviceBuf, in_vals: DeviceBuf, logits_fallback: DeviceBuf, vocab: usize, cap: usize, inv_t: f32, top_p: f32, top_k: usize, min_p: f32, uniform_u: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_sample_filtered_topp_minp(out_token, out_q_slot, in_cnt, in_ids, in_vals, logits_fallback, vocab, cap, inv_t, top_p, top_k, min_p, uniform_u, stream)) }
    fn gemm_fp8_rows_bf16_out(&self, y_bf16: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<bool> { fwd!(self, gemm_fp8_rows_bf16_out(y_bf16, x, w_fp8, row_scales, rows, n_rows, k_cols, stream)) }
    fn gemm_fp8_multi_rows_out_fmt(&self, x: DeviceBuf, outs: &[(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)], rows: usize, k_cols: usize, stream: Stream) -> Result<bool> { fwd!(self, gemm_fp8_multi_rows_out_fmt(x, outs, rows, k_cols, stream)) }
    fn qwen4_gdn_conv1d_silu_prefill_bf16(&self, out_bf16: DeviceBuf, state: DeviceBuf, x_bf16: DeviceBuf, weight: DeviceBuf, dim: usize, rows: usize, stream: Stream) -> Result<bool> { fwd!(self, qwen4_gdn_conv1d_silu_prefill_bf16(out_bf16, state, x_bf16, weight, dim, rows, stream)) }
    fn qwen4_gdn_conv1d_silu_batch(&self, out: DeviceBuf, states: &[DeviceBuf], x: DeviceBuf, weight: DeviceBuf, dim: usize, stream: Stream) -> Result<()> { fwd!(self, qwen4_gdn_conv1d_silu_batch(out, states, x, weight, dim, stream)) }
    fn nemochonk_gdp_recurrent_batch(&self, out: DeviceBuf, states: &[DeviceBuf], qkv_conv: DeviceBuf, a_raw: DeviceBuf, b_raw: DeviceBuf, a_log: DeviceBuf, dt_bias: DeviceBuf, num_heads: usize, num_householder: usize, decay_lower_bound: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_recurrent_batch(out, states, qkv_conv, a_raw, b_raw, a_log, dt_bias, num_heads, num_householder, decay_lower_bound, stream)) }
    fn supports_nemochonk_gdp_conv_fused(&self) -> bool { fwd!(self, supports_nemochonk_gdp_conv_fused()) }
    fn nemochonk_gdp_conv_prefill_bf16(&self, out: DeviceBuf, state_out: DeviceBuf, state_in: DeviceBuf, conv_state_out: DeviceBuf, conv_state_in: DeviceBuf, qkv_bf16: DeviceBuf, conv_weight: DeviceBuf, a_raw: DeviceBuf, b_raw: DeviceBuf, a_log: DeviceBuf, dt_bias: DeviceBuf, num_heads: usize, num_householder: usize, conv_kernel: usize, decay_lower_bound: f32, rows: usize, stream: Stream) -> Result<bool> { fwd!(self, nemochonk_gdp_conv_prefill_bf16(out, state_out, state_in, conv_state_out, conv_state_in, qkv_bf16, conv_weight, a_raw, b_raw, a_log, dt_bias, num_heads, num_householder, conv_kernel, decay_lower_bound, rows, stream)) }
    fn supports_gdp_qkv_bf16(&self) -> bool { fwd!(self, supports_gdp_qkv_bf16()) }
    fn nemochonk_gdp_prefill_wy_bf16(&self, out: DeviceBuf, state_out: DeviceBuf, state_in: DeviceBuf, qkv_conv_bf16: DeviceBuf, a_raw: DeviceBuf, b_raw: DeviceBuf, a_log: DeviceBuf, dt_bias: DeviceBuf, wy_scratch: DeviceBuf, num_heads: usize, num_householder: usize, decay_lower_bound: f32, rows: usize, stream: Stream) -> Result<bool> { fwd!(self, nemochonk_gdp_prefill_wy_bf16(out, state_out, state_in, qkv_conv_bf16, a_raw, b_raw, a_log, dt_bias, wy_scratch, num_heads, num_householder, decay_lower_bound, rows, stream)) }
    fn supports_nemochonk_bf16_streams(&self) -> bool { fwd!(self, supports_nemochonk_bf16_streams()) }
    fn nemochonk_repeat_hc_bf16(&self, out_bf16: DeviceBuf, emb: DeviceBuf, rows: usize, hc_count: usize, hidden: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_repeat_hc_bf16(out_bf16, emb, rows, hc_count, hidden, stream)) }
    fn nemochonk_wide_read_rmsnorm_bf16s(&self, out: DeviceBuf, streams_bf16: DeviceBuf, alpha: [f32; 3], norm_w: Option<DeviceBuf>, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_read_rmsnorm_bf16s(out, streams_bf16, alpha, norm_w, rows, hidden, eps, stream)) }
    fn nemochonk_wide_read_dual_rmsnorm_bf16s(&self, out_a: DeviceBuf, out_b: DeviceBuf, streams_bf16: DeviceBuf, alpha_a: [f32; 3], norm_w_a: DeviceBuf, alpha_b: [f32; 3], norm_w_b: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_read_dual_rmsnorm_bf16s(out_a, out_b, streams_bf16, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream)) }
    fn nemochonk_wide_write_read_rmsnorm_bf16s(&self, out: DeviceBuf, streams_bf16: DeviceBuf, update: DeviceBuf, add_update2: Option<DeviceBuf>, gamma: [f32; 3], w: [f32; 3], alpha: [f32; 3], norm_w: Option<DeviceBuf>, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_write_read_rmsnorm_bf16s(out, streams_bf16, update, add_update2, gamma, w, alpha, norm_w, rows, hidden, eps, stream)) }
    fn nemochonk_wide_write_read_dual_rmsnorm_bf16s(&self, out_a: DeviceBuf, out_b: DeviceBuf, streams_bf16: DeviceBuf, update: DeviceBuf, add_update2: Option<DeviceBuf>, gamma: [f32; 3], w: [f32; 3], alpha_a: [f32; 3], norm_w_a: DeviceBuf, alpha_b: [f32; 3], norm_w_b: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_write_read_dual_rmsnorm_bf16s(out_a, out_b, streams_bf16, update, add_update2, gamma, w, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream)) }
    fn supports_lmhead_q4_cert(&self) -> bool { fwd!(self, supports_lmhead_q4_cert()) }
    fn lmhead_q4_cert_pack(&self, q4_w: DeviceBuf, q4_meta: DeviceBuf, q4_row_norms: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, lmhead_q4_cert_pack(q4_w, q4_meta, q4_row_norms, w_fp8, row_scales, n_rows, k_cols, stream)) }
    fn lmhead_q4_cert_rows(&self, logits_out: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, q4_w: DeviceBuf, q4_meta: DeviceBuf, q4_row_norms: DeviceBuf, cand_ids: DeviceBuf, cand_count: DeviceBuf, best_lb_bits: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, max_cand: usize, margin: f32, stream: Stream) -> Result<()> { fwd!(self, lmhead_q4_cert_rows(logits_out, x, w_fp8, row_scales, q4_w, q4_meta, q4_row_norms, cand_ids, cand_count, best_lb_bits, rows, n_rows, k_cols, max_cand, margin, stream)) }
    fn lmhead_q4_draft_argmax(&self, out_ids: DeviceBuf, x: DeviceBuf, q4_w: DeviceBuf, q4_meta: DeviceBuf, best_lb_bits: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, lmhead_q4_draft_argmax(out_ids, x, q4_w, q4_meta, best_lb_bits, rows, n_rows, k_cols, stream)) }
    fn supports_nemochonk_fused_rms_quant(&self) -> bool { fwd!(self, supports_nemochonk_fused_rms_quant()) }
    fn nemochonk_wide_write_read_rmsnorm_quant_bf16s(&self, out_f32: Option<DeviceBuf>, out_fp8: Option<(DeviceBuf, DeviceBuf)>, out_bf16: Option<DeviceBuf>, streams_bf16: DeviceBuf, update: DeviceBuf, add_update2: Option<DeviceBuf>, gamma: [f32; 3], w: [f32; 3], alpha: [f32; 3], norm_w: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_write_read_rmsnorm_quant_bf16s(out_f32, out_fp8, out_bf16, streams_bf16, update, add_update2, gamma, w, alpha, norm_w, rows, hidden, eps, stream)) }
    fn nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s(&self, out_a_f32: Option<DeviceBuf>, out_a_fp8: Option<(DeviceBuf, DeviceBuf)>, out_a_bf16: Option<DeviceBuf>, out_b_f32: Option<DeviceBuf>, out_b_fp8: Option<(DeviceBuf, DeviceBuf)>, out_b_bf16: Option<DeviceBuf>, streams_bf16: DeviceBuf, update: DeviceBuf, add_update2: Option<DeviceBuf>, gamma: [f32; 3], w: [f32; 3], alpha_a: [f32; 3], norm_w_a: DeviceBuf, alpha_b: [f32; 3], norm_w_b: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s(out_a_f32, out_a_fp8, out_a_bf16, out_b_f32, out_b_fp8, out_b_bf16, streams_bf16, update, add_update2, gamma, w, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream)) }
    fn gemm_fp8_prequant_multi_rows_out_fmt(&self, x8: DeviceBuf, x_scales: DeviceBuf, outs: &[(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)], rows: usize, k_cols: usize, stream: Stream) -> Result<bool> { fwd!(self, gemm_fp8_prequant_multi_rows_out_fmt(x8, x_scales, outs, rows, k_cols, stream)) }
    fn gemm_bf16_prequant_rows(&self, y: DeviceBuf, xb: DeviceBuf, w_bf16: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<bool> { fwd!(self, gemm_bf16_prequant_rows(y, xb, w_bf16, rows, n_rows, k_cols, stream)) }
    fn gemm_bf16_multi_rows(&self, x: DeviceBuf, outs: &[(DeviceBuf, DeviceBuf, usize)], rows: usize, k_cols: usize, stream: Stream) -> Result<bool> { fwd!(self, gemm_bf16_multi_rows(x, outs, rows, k_cols, stream)) }
    fn supports_nemochonk_subout_bf16(&self) -> bool { fwd!(self, supports_nemochonk_subout_bf16()) }
    fn supports_nemochonk_fused_w1_relu2_bf16(&self) -> bool { fwd!(self, supports_nemochonk_fused_w1_relu2_bf16()) }
    fn nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(&self, out_f32: Option<DeviceBuf>, out_fp8: Option<(DeviceBuf, DeviceBuf)>, out_bf16: Option<DeviceBuf>, streams_bf16: DeviceBuf, update_bf16: DeviceBuf, add_update2_bf16: Option<DeviceBuf>, gamma: [f32; 3], w: [f32; 3], alpha: [f32; 3], norm_w: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(out_f32, out_fp8, out_bf16, streams_bf16, update_bf16, add_update2_bf16, gamma, w, alpha, norm_w, rows, hidden, eps, stream)) }
    fn nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s_ubf16(&self, out_a_f32: Option<DeviceBuf>, out_a_fp8: Option<(DeviceBuf, DeviceBuf)>, out_a_bf16: Option<DeviceBuf>, out_b_f32: Option<DeviceBuf>, out_b_fp8: Option<(DeviceBuf, DeviceBuf)>, out_b_bf16: Option<DeviceBuf>, streams_bf16: DeviceBuf, update_bf16: DeviceBuf, add_update2_bf16: Option<DeviceBuf>, gamma: [f32; 3], w: [f32; 3], alpha_a: [f32; 3], norm_w_a: DeviceBuf, alpha_b: [f32; 3], norm_w_b: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s_ubf16(out_a_f32, out_a_fp8, out_a_bf16, out_b_f32, out_b_fp8, out_b_bf16, streams_bf16, update_bf16, add_update2_bf16, gamma, w, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream)) }
    fn gemm_fp8_rows_from_relu2_bf16(&self, y_bf16: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, clamp_scale: f32, stream: Stream) -> Result<bool> { fwd!(self, gemm_fp8_rows_from_relu2_bf16(y_bf16, x, w_fp8, row_scales, rows, n_rows, k_cols, clamp_scale, stream)) }
    fn gemm_fp8_prequant_rows_clamped_relu2_bf16(&self, y_bf16: DeviceBuf, x8: DeviceBuf, x_scales: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, clamp_scale: f32, stream: Stream) -> Result<bool> { fwd!(self, gemm_fp8_prequant_rows_clamped_relu2_bf16(y_bf16, x8, x_scales, w_fp8, row_scales, rows, n_rows, k_cols, clamp_scale, stream)) }
    fn gemm_fp8_rows_from_bf16_out_fmt(&self, y: DeviceBuf, x_bf16: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, out_bf16: bool, stream: Stream) -> Result<bool> { fwd!(self, gemm_fp8_rows_from_bf16_out_fmt(y, x_bf16, w_fp8, row_scales, rows, n_rows, k_cols, out_bf16, stream)) }
    fn supports_nemochonk_kv_bf16(&self) -> bool { fwd!(self, supports_nemochonk_kv_bf16()) }
    fn nemochonk_dsa_kv_store_bf16(&self, k_cache: DeviceBuf, v_cache: DeviceBuf, ik_cache: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, ik_raw: DeviceBuf, k_ln_w: DeviceBuf, k_ln_b: DeviceBuf, page_table: DeviceBuf, pos0: usize, rows: usize, ln_eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_kv_store_bf16(k_cache, v_cache, ik_cache, k_in, v_in, ik_raw, k_ln_w, k_ln_b, page_table, pos0, rows, ln_eps, stream)) }
    fn nemochonk_dsa_kv_store_bf16_verify_batch(&self, k_cache: DeviceBuf, v_cache: DeviceBuf, ik_cache: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, ik_raw: DeviceBuf, k_ln_w: DeviceBuf, k_ln_b: DeviceBuf, lanes: &[(DeviceBuf, usize, usize, usize)], ln_eps: f32, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_kv_store_bf16_verify_batch(k_cache, v_cache, ik_cache, k_in, v_in, ik_raw, k_ln_w, k_ln_b, lanes, ln_eps, stream)) }
    fn nemochonk_dsa_mqa_attn_bf16(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, v_cache: DeviceBuf, page_table: DeviceBuf, topk_indices: Option<DeviceBuf>, n_q_heads: usize, pos0: usize, rows: usize, topk: usize, num_splits: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_mqa_attn_bf16(out, part_o, part_m, part_l, q, k_cache, v_cache, page_table, topk_indices, n_q_heads, pos0, rows, topk, num_splits, stream)) }
    fn nemochonk_dsa_mqa_attn_bf16_verify_batch(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, v_cache: DeviceBuf, lanes: &[(DeviceBuf, Option<DeviceBuf>, usize, usize, usize, usize)], n_q_heads: usize, topk: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_mqa_attn_bf16_verify_batch(out, part_o, part_m, part_l, q, k_cache, v_cache, lanes, n_q_heads, topk, stream)) }
    fn supports_lmhead_q4_cert_bf16(&self) -> bool { fwd!(self, supports_lmhead_q4_cert_bf16()) }
    fn supports_bf16_pico12(&self) -> bool { fwd!(self, supports_bf16_pico12()) }
    fn bf16_pico12_hist(&self, hist256: DeviceBuf, w_bf16: DeviceBuf, n_elems: usize, stream: Stream) -> Result<()> { fwd!(self, bf16_pico12_hist(hist256, w_bf16, n_elems, stream)) }
    fn bf16_pico12_row_classify_hist(&self, hist512: DeviceBuf, row_pal_bits: DeviceBuf, w_bf16: DeviceBuf, n_rows: usize, k_cols: usize, exp_thresh: u32, stream: Stream) -> Result<()> { fwd!(self, bf16_pico12_row_classify_hist(hist512, row_pal_bits, w_bf16, n_rows, k_cols, exp_thresh, stream)) }
    fn bf16_pico12_count_tile_outliers(&self, tile_cnt: DeviceBuf, row_pal_bits: Option<DeviceBuf>, exp_to_nib0: &[u8; 256], exp_to_nib1: &[u8; 256], w_bf16: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, bf16_pico12_count_tile_outliers(tile_cnt, row_pal_bits, exp_to_nib0, exp_to_nib1, w_bf16, n_rows, k_cols, stream)) }
    fn bf16_pico12_pack(&self, lo_bytes: DeviceBuf, hi_nibs: DeviceBuf, row_pal_bits: Option<DeviceBuf>, tile_off: Option<DeviceBuf>, out_rc: Option<DeviceBuf>, out_val: Option<DeviceBuf>, exp_to_nib0: &[u8; 256], exp_to_nib1: &[u8; 256], w_bf16: DeviceBuf, n_rows: usize, k_cols: usize, max_outliers: usize, stream: Stream) -> Result<()> { fwd!(self, bf16_pico12_pack(lo_bytes, hi_nibs, row_pal_bits, tile_off, out_rc, out_val, exp_to_nib0, exp_to_nib1, w_bf16, n_rows, k_cols, max_outliers, stream)) }
    fn gemv_multi_bf16_pico12_rows(&self, segs: &[smalltide_core::backend::Bf16Pico12Segment], rows: usize, stream: Stream) -> Result<()> { fwd!(self, gemv_multi_bf16_pico12_rows(segs, rows, stream)) }
    fn lmhead_q4_cert_pack_bf16(&self, q4_w: DeviceBuf, q4_meta: DeviceBuf, q4_row_norms: DeviceBuf, w_bf16: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> { fwd!(self, lmhead_q4_cert_pack_bf16(q4_w, q4_meta, q4_row_norms, w_bf16, n_rows, k_cols, stream)) }
    fn lmhead_q4_cert_rows_bf16(&self, logits_out: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf, q4_w: DeviceBuf, q4_meta: DeviceBuf, q4_row_norms: DeviceBuf, cand_ids: DeviceBuf, cand_count: DeviceBuf, best_lb_bits: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, max_cand: usize, margin: f32, stream: Stream) -> Result<()> { fwd!(self, lmhead_q4_cert_rows_bf16(logits_out, x, w_bf16, q4_w, q4_meta, q4_row_norms, cand_ids, cand_count, best_lb_bits, rows, n_rows, k_cols, max_cand, margin, stream)) }
    fn supports_nemochonk_fused_rms_quant_bf16(&self) -> bool { fwd!(self, supports_nemochonk_fused_rms_quant_bf16()) }
    fn supports_nemochonk_fused_w1_relu2_bf16_dense(&self) -> bool { fwd!(self, supports_nemochonk_fused_w1_relu2_bf16_dense()) }
    fn gemm_bf16_prequant_rows_out_fmt(&self, y: DeviceBuf, xb: DeviceBuf, w_bf16: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, out_bf16: bool, stream: Stream) -> Result<bool> { fwd!(self, gemm_bf16_prequant_rows_out_fmt(y, xb, w_bf16, rows, n_rows, k_cols, out_bf16, stream)) }
    fn gemm_bf16_prequant_rows_clamped_relu2_bf16(&self, y_bf16: DeviceBuf, xb: DeviceBuf, w_bf16: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, clamp_scale: f32, stream: Stream) -> Result<bool> { fwd!(self, gemm_bf16_prequant_rows_clamped_relu2_bf16(y_bf16, xb, w_bf16, rows, n_rows, k_cols, clamp_scale, stream)) }
    fn gemm_bf16_rows_bf16_out(&self, y_bf16: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<bool> { fwd!(self, gemm_bf16_rows_bf16_out(y_bf16, x, w_bf16, rows, n_rows, k_cols, stream)) }
    fn supports_nemochonk_tree_mtp(&self) -> bool { fwd!(self, supports_nemochonk_tree_mtp()) }
    fn nemochonk_gdn_conv1d_silu_tree(&self, qkv_inout: DeviceBuf, conv_state_in: DeviceBuf, conv_state_out_a: Option<DeviceBuf>, conv_hist_out: Option<DeviceBuf>, conv_w: DeviceBuf, conv_dim: usize, m_rows: usize, branch_split: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdn_conv1d_silu_tree(qkv_inout, conv_state_in, conv_state_out_a, conv_hist_out, conv_w, conv_dim, m_rows, branch_split, stream)) }
    fn nemochonk_gdn_conv1d_commit_tree(&self, conv_state_out: DeviceBuf, conv_hist: DeviceBuf, conv_dim: usize, win_branch: usize, acc_drafts: usize, branch_split: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdn_conv1d_commit_tree(conv_state_out, conv_hist, conv_dim, win_branch, acc_drafts, branch_split, stream)) }
    fn nemochonk_gdp_recurrent_tree(&self, out: DeviceBuf, state_in: DeviceBuf, state_anchor_out: DeviceBuf, state_out_a: Option<DeviceBuf>, qkv: DeviceBuf, a_in: DeviceBuf, b_in: DeviceBuf, a_log: DeviceBuf, dt_bias: DeviceBuf, verify_qkv: Option<DeviceBuf>, verify_a: Option<DeviceBuf>, verify_b: Option<DeviceBuf>, num_heads: usize, num_householder: usize, decay_lower_bound: f32, m_rows: usize, branch_split: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_recurrent_tree(out, state_in, state_anchor_out, state_out_a, qkv, a_in, b_in, a_log, dt_bias, verify_qkv, verify_a, verify_b, num_heads, num_householder, decay_lower_bound, m_rows, branch_split, stream)) }
    fn nemochonk_gdp_recurrent_tree_commit_batch(&self, layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)], num_heads: usize, num_householder: usize, decay_lower_bound: f32, start_row: usize, n_steps: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_gdp_recurrent_tree_commit_batch(layers, num_heads, num_householder, decay_lower_bound, start_row, n_steps, stream)) }
    fn nemochonk_dsa_mqa_attn_tree(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, page_table: DeviceBuf, topk_indices: Option<DeviceBuf>, n_q_heads: usize, pos0: usize, rows: usize, topk: usize, num_splits: usize, tree_mask_packed: u64, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_mqa_attn_tree(out, part_o, part_m, part_l, q, k_cache, k_scales, v_cache, v_scales, page_table, topk_indices, n_q_heads, pos0, rows, topk, num_splits, tree_mask_packed, stream)) }
    fn nemochonk_dsa_mqa_attn_bf16_tree(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, v_cache: DeviceBuf, page_table: DeviceBuf, topk_indices: Option<DeviceBuf>, n_q_heads: usize, pos0: usize, rows: usize, topk: usize, num_splits: usize, tree_mask_packed: u64, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_mqa_attn_bf16_tree(out, part_o, part_m, part_l, q, k_cache, v_cache, page_table, topk_indices, n_q_heads, pos0, rows, topk, num_splits, tree_mask_packed, stream)) }
    fn nemochonk_dsa_kv_compact_fp8(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, ik_cache: Option<DeviceBuf>, ik_scales: Option<DeviceBuf>, page_table: DeviceBuf, pos0: usize, branch_split: usize, n_copy: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_kv_compact_fp8(k_cache, k_scales, v_cache, v_scales, ik_cache, ik_scales, page_table, pos0, branch_split, n_copy, stream)) }
    fn nemochonk_dsa_kv_compact_bf16(&self, k_cache: DeviceBuf, v_cache: DeviceBuf, ik_cache: Option<DeviceBuf>, page_table: DeviceBuf, pos0: usize, branch_split: usize, n_copy: usize, stream: Stream) -> Result<()> { fwd!(self, nemochonk_dsa_kv_compact_bf16(k_cache, v_cache, ik_cache, page_table, pos0, branch_split, n_copy, stream)) }
    fn top2_row_f32(&self, out_ids: DeviceBuf, logits: DeviceBuf, vocab: usize, stream: Stream) -> Result<()> { fwd!(self, top2_row_f32(out_ids, logits, vocab, stream)) }
}
