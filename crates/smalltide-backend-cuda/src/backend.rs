//! NVIDIA CUDA Driver API `ComputeBackend` implementation (RTX 5070 Ti / Blackwell `sm_120`).

use crate::ffi::{
    check_cu, select_cubin_for_arch, CuContext, CuDevice, CuDevicePtr, CuEvent, CuFunction, CuGraph,
    CuGraphEdgeData, CuGraphNode, CuKernelNodeParams, CuGraphExec, CuMemAccessDesc, CuMemAllocFlags,
    CuMemAllocationProp, CuMemGenericAllocationHandle, CuMemLocation, CuModule, CuStream,
    CudaDeviceSummary, CudaRuntime, CUDA_ERROR_NOT_READY, CU_EVENT_DISABLE_TIMING,
    CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC, CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER,
    CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC, CU_MEMHOSTALLOC_DEVICEMAP, CU_MEMHOSTALLOC_PORTABLE,
    CU_STREAM_CAPTURE_MODE_GLOBAL, CU_STREAM_NON_BLOCKING,
};
use smalltide_core::backend::{
    AttnPrepParams, ComputeBackend, DeviceBuf, DeviceInfo, Event, FlashDecodeParams, FusedMixParams,
    GemvSegment, Graph, GroupedMoeParams, MixRowsParams, MoeDispatchParams, PinnedBuf,
    PrefillAttnParams, QueueKind, Stream,
};
use smalltide_core::{DType, Result, SmallTideError};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

fn sparse_w2_eps() -> f32 {
    match env_cached("SMALLTIDE_SPARSE_W2_EPS").map(|v| v.trim()) {
        None | Some("") | Some("0") | Some("exact") => 0.0f32,
        Some("near") | Some("1") => 0.05f32,
        Some(s) => s.parse::<f32>().ok().filter(|v| v.is_finite() && *v >= 0.0).unwrap_or(0.0f32),
    }
}

/// Environment switches read on launch paths, looked up once per name: a lookup is a system call
/// plus a UTF-16 round trip on Windows, and a decode step makes over a thousand of them.
fn env_cached(name: &'static str) -> Option<&'static str> {
    static CACHE: std::sync::OnceLock<Mutex<HashMap<&'static str, Option<&'static str>>>> = std::sync::OnceLock::new();
    let mut g = CACHE.get_or_init(|| Mutex::new(HashMap::new())).lock().unwrap();
    *g.entry(name)
        .or_insert_with(|| std::env::var(name).ok().map(|v| &*Box::leak(v.into_boxed_str())))
}

/// One active sequence slice passed to multi-lane KDA CUDA kernels (`glm5_kda_*_multi_f32`).
#[derive(Clone, Copy)]
pub struct Glm5KdaMultiSlice {
    pub row_off: usize,
    pub width: usize,
    pub q_conv: DeviceBuf,
    pub k_conv: DeviceBuf,
    pub v_conv: DeviceBuf,
    pub recurrent: DeviceBuf,
    pub q_conv_out: Option<DeviceBuf>,
    pub k_conv_out: Option<DeviceBuf>,
    pub v_conv_out: Option<DeviceBuf>,
    pub recurrent_out: Option<DeviceBuf>,
}

/// One active sequence slice passed to unified paged multi-lane DSA/MLA CUDA kernels.
#[derive(Clone, Copy)]
pub struct Glm5DsaPagedSlice {
    pub row_off: usize,
    pub width: usize,
    pub pos_start: usize,
    pub page_table: DeviceBuf,
    pub tail_k: DeviceBuf,
    pub tail_g: DeviceBuf,
    pub tail_k_out: Option<DeviceBuf>,
    pub tail_g_out: Option<DeviceBuf>,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Glm5KdaConvSliceC {
    row_off: u32,
    width: u32,
    q_st: u64,
    k_st: u64,
    v_st: u64,
    q_dst: u64,
    k_dst: u64,
    v_dst: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Glm5KdaConvMultiArgsC {
    s: [Glm5KdaConvSliceC; 8],
    num_lanes: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Glm5KdaRecSliceC {
    row_off: u32,
    width: u32,
    rec_st: u64,
    rec_dst: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Glm5KdaRecMultiArgsC {
    s: [Glm5KdaRecSliceC; 8],
    num_lanes: u32,
    _pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Glm5DsaSliceC {
    row_off: u32,
    width: u32,
    pos_start: u32,
    _pad: u32,
    page_table: u64,
    tail_k: u64,
    tail_g: u64,
    tail_k_out: u64,
    tail_g_out: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct Glm5DsaMultiArgsC {
    s: [Glm5DsaSliceC; 8],
    num_lanes: u32,
    total_rows: u32,
}

struct DevEntry {
    ptr: CuDevicePtr,
    size: usize,
    vmm_reserved: bool,
    host_mapped_view: bool,
}

struct PinnedEntry {
    ptr: *mut u8,
    size: usize,
}
unsafe impl Send for PinnedEntry {}
unsafe impl Sync for PinnedEntry {}

struct D2hBounce {
    ptr: *mut u8,
    cap: usize,
}
unsafe impl Send for D2hBounce {}

struct StreamEntry(CuStream);
unsafe impl Send for StreamEntry {}
unsafe impl Sync for StreamEntry {}

struct EventEntry(CuEvent);
unsafe impl Send for EventEntry {}
unsafe impl Sync for EventEntry {}

struct GraphEntry(CuGraphExec);
unsafe impl Send for GraphEntry {}
unsafe impl Sync for GraphEntry {}

struct KernelTable {
    noop: Option<CuFunction>,
    rmsnorm_f32: Option<CuFunction>,
    gemv_fp8_e4m3_f32: Option<CuFunction>,
    gemv_bf16_f32: Option<CuFunction>,
    #[allow(dead_code)]
    gemv_nvfp4_f32: Option<CuFunction>,
    #[allow(dead_code)]
    gemv_mxfp8_f32: Option<CuFunction>,
    moe_w13_swiglu_indirect: Option<CuFunction>,
    moe_w2_accum_indirect: Option<CuFunction>,
    router_topk8_f32: Option<CuFunction>,
    sconv_k4_decode_f32: Option<CuFunction>,
    kv_store_fp8_decode: Option<CuFunction>,
    flash_decode_fp8_split: Option<CuFunction>,
    flash_decode_fp8_reduce: Option<CuFunction>,
    head_l2_clip_f32: Option<CuFunction>,
    value_norm_no_gamma_f32: Option<CuFunction>,
    gate_attn_sigmoid_mul_f32: Option<CuFunction>,
    attn_res_mix_f32: Option<CuFunction>,
    gemv_f32: Option<CuFunction>,
    rel_table_f32: Option<CuFunction>,
    loop_control_prep_f32: Option<CuFunction>,
    loop_control_apply_f32: Option<CuFunction>,
    vec_add_f32: Option<CuFunction>,
    vec_scale_f32: Option<CuFunction>,
    vec_copy_f32: Option<CuFunction>,
    zero_f32: Option<CuFunction>,
    rescue_write_route: Option<CuFunction>,
    rescue_apply_patch: Option<CuFunction>,
    rescue_wait_and_patch: Option<CuFunction>,
    final_logit_softcap_f32: Option<CuFunction>,
    argmax_partial_f32: Option<CuFunction>,
    gemm_fp8_e4m3_batched_f32: Option<CuFunction>,
    gemm_f32_rows: Option<CuFunction>,
    attn_res_mix_rows_f32: Option<CuFunction>,
    head_l2_clip_rows_f32: Option<CuFunction>,
    sconv_k4_rows_f32: Option<CuFunction>,
    kv_store_fp8_rows: Option<CuFunction>,
    attn_prefill_fp8: Option<CuFunction>,
    router_topk8_rows: Option<CuFunction>,
    loop_control_prep_rows_f32: Option<CuFunction>,
    moe_w13_grouped: Option<CuFunction>,
    moe_w2_grouped: Option<CuFunction>,
    moe_reduce_rows: Option<CuFunction>,
    moe_w13_decode: Option<CuFunction>,
    moe_w2_decode: Option<CuFunction>,
    moe_post_decode: Option<CuFunction>,
    moe_w13_decode3: Option<CuFunction>,
    moe_w2_decode3: Option<CuFunction>,
    moe_w13_rows: Option<CuFunction>,
    moe_w2_rows: Option<CuFunction>,
    moe_w13_grouped_wmma: Option<CuFunction>,
    moe_w2_grouped_wmma: Option<CuFunction>,
    moe_w13_grouped_wmma2: Option<CuFunction>,
    moe_w2_grouped_wmma2: Option<CuFunction>,
    moe_w13_grouped_wmma_m64: Option<CuFunction>,
    moe_w2_grouped_wmma_m64: Option<CuFunction>,
    nvfp4_quant_rows: Option<CuFunction>,
    gemv_multi_bf16_stream: Option<CuFunction>,
    gemv_multi_bf16_mstream: Option<CuFunction>,
    gemv_multi_bf16_xstream: Option<CuFunction>,
    gemv_multi_bf16_xstream_f32: Option<CuFunction>,
    gemv_multi_bf16_xstream_sk: Option<CuFunction>,
    splitk_reduce_f32: Option<CuFunction>,
    gemv_multi_bf16_hstream: Option<CuFunction>,
    gemv_multi_bf16_hstream_sk: Option<CuFunction>,
    gemm_bf16_staged: Option<CuFunction>,
    gemm_fp8_staged: Option<CuFunction>,
    f32_to_fp8_rows: Option<CuFunction>,
    gemm_fp8_e4m3_staged: Option<CuFunction>,
    gemm_fp8_e4m3_nt_staged: Option<CuFunction>,
    gemm_f32_tf32_staged: Option<CuFunction>,
    gemm_f32_tf32_smalln: Option<CuFunction>,
    f32_to_bf16_multi: Option<CuFunction>,
    gemm_f32_rows_few: Option<CuFunction>,
    gemm_f32_rows_few_ldg: Option<CuFunction>,
    gemm_f32_rows_wide: Option<CuFunction>,
    gemv_multi_f32_few: Option<CuFunction>,
    gemv_multi_f32_few_kw: Option<CuFunction>,
    f32_to_bf16: Option<CuFunction>,
    attn_prefill_staged: Option<CuFunction>,
    attn_prefill_staged_nv: Option<CuFunction>,
    moe_w13_nvf4: Option<CuFunction>,
    moe_w2_nvf4: Option<CuFunction>,
    f32_to_f16: Option<CuFunction>,
    attn_prefill_wmma: Option<CuFunction>,
    attn_prefill_wmma_vt: Option<CuFunction>,
    kv_v_tiles_f16: Option<CuFunction>,
    kv_tiles_frag: Option<CuFunction>,
    prefetch: Option<CuFunction>,
    attn_prefill_wmma_split: Option<CuFunction>,
    attn_prefill_wmma_reduce: Option<CuFunction>,
    gemm_fp8_rows_wmma: Option<CuFunction>,
    gemm_fp8_rows_wmma_x16: Option<CuFunction>,
    gemm_fp8_rows_wmma_x16_m32: Option<CuFunction>,
    gemm_fp8_rows_wmma_x16_m64: Option<CuFunction>,
    gemm_fp8_rows_wmma_small: Option<CuFunction>,
    gemm_fp8_rows_wmma_n8: Option<CuFunction>,
    gemv_fp8_rows: Option<CuFunction>,
    gemv_bf16_rows: Option<CuFunction>,
    gemm_bf16_rows_wmma_small: Option<CuFunction>,
    gemm_bf16_rows_wmma_m32: Option<CuFunction>,
    gemm_bf16_rows_wmma_m64: Option<CuFunction>,
    sconv_rewind: Option<CuFunction>,
    argmax_rows: Option<CuFunction>,
    argmax_rows_part: Option<CuFunction>,
    argmax_rows_reduce: Option<CuFunction>,
    argmax_rows_reduce_max: Option<CuFunction>,
    logits_filter_rows: Option<CuFunction>,
    moe_group_rows3: Option<CuFunction>,
    router_topk8_group_rows: Option<CuFunction>,
    inkling2_router_doorbell_group_128: Option<CuFunction>,
    inkling2_doorbell_wait_group_128: Option<CuFunction>,
    sconv_k4_rows_multi: Option<CuFunction>,
    moe_post_sconv_rows_multi: Option<CuFunction>,
    attn_prep_rows_multi: Option<CuFunction>,
    attn_prefill_wmma_split_multi: Option<CuFunction>,
    attn_prefill_wmma_reduce_multi: Option<CuFunction>,
    moe_post_rows: Option<CuFunction>,
    moe_post_sconv_rows: Option<CuFunction>,
    gemv_multi: Option<CuFunction>,
    gemv_multi_rows: Option<CuFunction>,
    gemv_multi_wmma: Option<CuFunction>,
    gemv_multi_wmma_n8: Option<CuFunction>,
    gemv_multi_wmma_m32: Option<CuFunction>,
    gemv_multi_wmma_m64: Option<CuFunction>,
    gemv_multi_wmma_bf16: Option<CuFunction>,
    gemv_multi_wmma_bf16_m32: Option<CuFunction>,
    gemv_multi_wmma_bf16_m64: Option<CuFunction>,
    attn_prep_decode: Option<CuFunction>,
    attn_prep_rows: Option<CuFunction>,
    fused_mix_decode: Option<CuFunction>,
    mix_rows: Option<CuFunction>,
    ctrl_prep_multi: Option<CuFunction>,
    ctrl_apply_norm_multi: Option<CuFunction>,
    dspark_mix_rms: Option<CuFunction>,
    dspark_head_norm_rope: Option<CuFunction>,
    dspark_ctx_store: Option<CuFunction>,
    dspark_attn: Option<CuFunction>,
    silu_mul: Option<CuFunction>,
    dspark_z: Option<CuFunction>,
    dspark_cell: Option<CuFunction>,
    dspark_logits_argmax: Option<CuFunction>,
    dspark_argmax_final: Option<CuFunction>,
    dspark_argmax_final_margin: Option<CuFunction>,
    dspark_quant_fold_fp8: Option<CuFunction>,
    dspark_logits_argmax_fp8: Option<CuFunction>,
    dspark_rnn_step: Option<CuFunction>,
    dspark_ctx_store_fp8: Option<CuFunction>,
    dspark_attn_fp8_split: Option<CuFunction>,
    dspark_attn_reduce: Option<CuFunction>,
    dspark_embed_prep: Option<CuFunction>,
    add_rmsnorm_rows: Option<CuFunction>,
    dspark_qk_norm_rope: Option<CuFunction>,
    dflash2_attn_fp8_split: Option<CuFunction>,
    dflash2_conv_prepare: Option<CuFunction>,
    dflash2_conv_finish_add_rmsnorm: Option<CuFunction>,
    topk16_rows_part: Option<CuFunction>,
    topk16_rows_reduce: Option<CuFunction>,
    vit_gemm_bf16: Option<CuFunction>,
    vit_epilogue: Option<CuFunction>,
    vit_ln: Option<CuFunction>,
    vit_rope: Option<CuFunction>,
    vit_rope_neox: Option<CuFunction>,
    vit_attn: Option<CuFunction>,
    vit_attn_hd72: Option<CuFunction>,
    vit_rms: Option<CuFunction>,
    vit_rope_il: Option<CuFunction>,
    vit_attn_hd128: Option<CuFunction>,
    had_r_128_f32: Option<CuFunction>,
    exl3_4bpw_gemv_f32: Option<CuFunction>,
    exl3_4bpw_reconstruct_f16: Option<CuFunction>,
    exl3_bpw_gemv_f32: Option<CuFunction>,
    exl3_bpw_reconstruct_f16: Option<CuFunction>,
    exl3_moe_prep_x_indirect: Option<CuFunction>,
    exl3_moe_gate_up_indirect: Option<CuFunction>,
    exl3_moe_swiglu_prep_down_indirect: Option<CuFunction>,
    exl3_moe_down_indirect: Option<CuFunction>,
    exl3_moe_reduce_indirect: Option<CuFunction>,
    exl3_slab_pre_had_rows: Option<CuFunction>,
    exl3_slab_gemv_rows: Option<CuFunction>,
    exl3_slab_swiglu_prep_down_rows: Option<CuFunction>,
    exl3_slab_post_scatter_add_rows: Option<CuFunction>,
    exl3_plan_verify_gpu: Option<CuFunction>,
    exl3_verify_prep_x: Option<CuFunction>,
    exl3_verify_gate_up: Option<CuFunction>,
    exl3_verify_swiglu_prep_down: Option<CuFunction>,
    exl3_verify_down: Option<CuFunction>,
    exl3_verify_prep_x_f16: Option<CuFunction>,
    exl3_verify_gate_up_wmma: Option<CuFunction>,
    exl3_verify_swiglu_prep_down_f16: Option<CuFunction>,
    exl3_verify_down_wmma: Option<CuFunction>,
    exl3_verify_reduce: Option<CuFunction>,
    exl3_prefill_prep_x_f16: Option<CuFunction>,
    exl3_prefill_gate_up_wmma: Option<CuFunction>,
    exl3_prefill_swiglu_prep_down_f16: Option<CuFunction>,
    exl3_prefill_down_wmma: Option<CuFunction>,
    gather_rows_f32: Option<CuFunction>,
    glm5_mhc_expand_init_f32: Option<CuFunction>,
    glm5_mhc_head_mean_f32: Option<CuFunction>,
    glm5_mhc_weights_f32: Option<CuFunction>,
    glm5_mhc_weights_sk_f32: Option<CuFunction>,
    glm5_mhc_mix_weights_sk_f32: Option<CuFunction>,
    glm5_mhc_mix_weights_sk4_f32: Option<CuFunction>,
    glm5_mhc_weights_finish_f32: Option<CuFunction>,
    glm5_mhc_finish_collapse_rmsnorm_f32: Option<CuFunction>,
    glm5_mhc_collapse_f32: Option<CuFunction>,
    glm5_mhc_mix_f32: Option<CuFunction>,
    glm5_add_scaled_rows_f32: Option<CuFunction>,
    glm5_kda_conv1d_silu_f32: Option<CuFunction>,
    glm5_kda_conv1d_qkv_silu_f32: Option<CuFunction>,
    glm5_kda_capture_f32: Option<CuFunction>,
    glm5_dsa_capture_f32: Option<CuFunction>,
    glm5_kda_forget_gate_f32: Option<CuFunction>,
    glm5_kda_recurrent_f32: Option<CuFunction>,
    glm5_kda_recurrent_prefill_f32: Option<CuFunction>,
    glm5_kda_recurrent_chunk_f32: Option<CuFunction>,
    glm5_kda_gated_rmsnorm_f32: Option<CuFunction>,
    glm5_layernorm_128_f32: Option<CuFunction>,
    glm5_dsa_kpool_append_f32: Option<CuFunction>,
    glm5_dsa_kv_append_f32: Option<CuFunction>,
    glm5_dsa_index_scores_f32: Option<CuFunction>,
    glm5_dsa_select_topk_tokens_i32: Option<CuFunction>,
    glm5_mla_absorb_q_f32: Option<CuFunction>,
    glm5_mla_sparse_attn_f32: Option<CuFunction>,
    glm5_mla_sparse_attn_wmma_f32: Option<CuFunction>,
    glm5_mla_sparse_attn_wmma_splitk_f32: Option<CuFunction>,
    glm5_mla_splitk_reduce_f32: Option<CuFunction>,
    glm5_mla_expand_o_f32: Option<CuFunction>,
    glm5_swiglu_clamp_f32: Option<CuFunction>,
    glm5_router_noaux_tc_f32: Option<CuFunction>,
    glm5_kda_conv1d_qkv_silu_multi_f32: Option<CuFunction>,
    glm5_kda_recurrent_multi_f32: Option<CuFunction>,
    glm5_dsa_kv_append_paged_f32: Option<CuFunction>,
    glm5_dsa_kpool_append_paged_f32: Option<CuFunction>,
    glm5_dsa_index_scores_paged_f32: Option<CuFunction>,
    glm5_dsa_select_topk_tokens_paged_i32: Option<CuFunction>,
    // Qwen4-35B-A3B (`qwen4_ops.cuh`)
    qwen4_rmsnorm_1plus_f32: Option<CuFunction>,
    qwen4_repeat_hc_f32: Option<CuFunction>,
    qwen4_scale_silu_f32: Option<CuFunction>,
    qwen4_hc_mix_reduce_f32: Option<CuFunction>,
    qwen4_hc_inject_f32: Option<CuFunction>,
    qwen4_ple_gate_f32: Option<CuFunction>,
    qwen4_ple_conv_add_f32: Option<CuFunction>,
    qwen4_gdn_conv1d_silu_f32: Option<CuFunction>,
    qwen4_gdn_gate_f32: Option<CuFunction>,
    qwen4_gdn_recurrent_f32: Option<CuFunction>,
    qwen4_rmsnorm_gated_f32: Option<CuFunction>,
    qwen4_qsa_prep_f32: Option<CuFunction>,
    qwen4_qsa_indexer_q_f32: Option<CuFunction>,
    qwen4_qsa_indexer_k_f32: Option<CuFunction>,
    qwen4_qsa_indexer_score_f32: Option<CuFunction>,
    qwen4_qsa_topk_groups_f32: Option<CuFunction>,
    qwen4_qsa_attn_split_f32: Option<CuFunction>,
    qwen4_qsa_attn_reduce_f32: Option<CuFunction>,
    qwen4_qsa_attn_probs_f32: Option<CuFunction>,
    qwen4_qsa_query_vjp_f32: Option<CuFunction>,
    qwen4_router_softmax_topk8_f32: Option<CuFunction>,
    qwen4_moe_group_rows_256: Option<CuFunction>,
    qwen4_shared_gate_add_f32: Option<CuFunction>,
    qwen4_moe_group_prefill_256: Option<CuFunction>,
    qwen4_hc_up_mix_reduce_fp8_f32: Option<CuFunction>,
    qwen4_qsa_attn_prefill_wmma: Option<CuFunction>,
    qwen4_gdn_chunk_wy_f32: Option<CuFunction>,
    qwen4_gdn_chunk_recur_f32: Option<CuFunction>,
    qwen4_gdn_conv1d_silu_prefill_f32: Option<CuFunction>,
    qwen4_hc_down_inj_fp8_f32: Option<CuFunction>,
    qwen4_hc_inject_moe_f32: Option<CuFunction>,
    qwen4_router_topk8_group_256: Option<CuFunction>,
    vec_copy_batch_f32: Option<CuFunction>,
    qwen4_gdn_recurrent_rollback_batch_f32: Option<CuFunction>,
    gemv_multi_wmma_n8_nw4: Option<CuFunction>,
    gemv_multi_wmma_n8_relu2: Option<CuFunction>,
    gemv_multi_wmma_n8_nw4_relu2: Option<CuFunction>,
    gemv_multi_wmma_n16_nw4: Option<CuFunction>,
    gemv_multi_wmma_n16_nw4_relu2: Option<CuFunction>,
    gemv_multi_wmma_n16_nw2: Option<CuFunction>,
    gemv_multi_wmma_n16_nw2_relu2: Option<CuFunction>,
    gemv_multi_wmma_n16_sk: Option<CuFunction>,
    gemv_multi_wmma_n16_sk_relu2: Option<CuFunction>,
    gemv_multi_wmma_n16_sk_relu2_idx: Option<CuFunction>,
    gemv_fp8_w2_sparse_r1: Option<CuFunction>,
    gemv_fp8_w2_sparse_r4: Option<CuFunction>,
    gemv_fp8_w2_sparse_r8: Option<CuFunction>,
    gemv_multi_wmma_n32_nw2: Option<CuFunction>,
    gemv_multi_wmma_n32_nw2_relu2: Option<CuFunction>,
    gemv_multi_wmma_n32_nw1: Option<CuFunction>,
    gemv_multi_wmma_n32_nw1_relu2: Option<CuFunction>,
    gemv_fp8_swiglu_xstream_kw: Option<CuFunction>,
    qwen4_gdn_conv1d_silu_gate_f32: Option<CuFunction>,
    qwen4_lmhead_argmax_f32: Option<CuFunction>,
    qwen4_argmax_reduce_f32: Option<CuFunction>,
    qwen4_route_publish_f32: Option<CuFunction>,
    qwen4_token_publish_f32: Option<CuFunction>,
    qwen4_doorbell_publish_f32: Option<CuFunction>,
    qwen4_router_doorbell_group_256: Option<CuFunction>,
    qwen4_doorbell_wait_scatter_f32: Option<CuFunction>,
    tsuki_logits_logp_ent_top64_f32: Option<CuFunction>,
    tsuki_gemm_ab_f32: Option<CuFunction>,
    tsuki_gemm_atb_add_f32: Option<CuFunction>,
    tsuki_gemm_abt_scale_add_f32: Option<CuFunction>,
    tsuki_bf16_to_f32: Option<CuFunction>,
    tsuki_fp8_to_f32: Option<CuFunction>,
    tsuki_elem_prep_f32: Option<CuFunction>,
    tsuki_moe_router_dy_f32: Option<CuFunction>,
    tsuki_router_fixed8_rows: Option<CuFunction>,
    tsuki_moe_vjp_w13_fwd: Option<CuFunction>,
    tsuki_moe_vjp_w2t: Option<CuFunction>,
    tsuki_moe_vjp_w13t: Option<CuFunction>,
    tsuki_moe_vjp_finish: Option<CuFunction>,
    tsuki_rmsnorm_vjp_f32: Option<CuFunction>,
    inkling2_query_vjp_f32: Option<CuFunction>,
    tsuki_mix_ptrs_fwd_f32: Option<CuFunction>,
    tsuki_mix_ptrs_vjp_f32: Option<CuFunction>,
    tsuki_axpy_f32: Option<CuFunction>,
    // NemoChonk (Mistral 5 Nano / Flash)
    nemochonk_wide_read_rmsnorm_f32: Option<CuFunction>,
    nemochonk_wide_read_dual_rmsnorm_f32: Option<CuFunction>,
    nemochonk_wide_write_f32: Option<CuFunction>,
    nemochonk_wide_write_read_rmsnorm_f32: Option<CuFunction>,
    nemochonk_wide_write_read_dual_rmsnorm_f32: Option<CuFunction>,
    nemochonk_clamped_relu2_f32: Option<CuFunction>,
    nemochonk_gdp_recurrent_f32: Option<CuFunction>,
    nemochonk_gdp_prefill_f32: Option<CuFunction>,
    nemochonk_gdp_chunk_wy_f32: Option<CuFunction>,
    nemochonk_gdp_chunk_recur_f32: Option<CuFunction>,
    nemochonk_gdp_recurrent_rollback_batch_f32: Option<CuFunction>,
    nemochonk_gdp_rmsnorm_gated_f32: Option<CuFunction>,
    nemochonk_layernorm_warp_f32: Option<CuFunction>,
    nemochonk_layernorm_f32: Option<CuFunction>,
    nemochonk_dsa_kv_store_f32: Option<CuFunction>,
    nemochonk_dsa_indexer_score_f32: Option<CuFunction>,
    nemochonk_dsa_indexer_score_mma_f32: Option<CuFunction>,
    nemochonk_dsa_indexer_topk_f32: Option<CuFunction>,
    nemochonk_dsa_indexer_topk_1024_f32: Option<CuFunction>,
    nemochonk_dsa_mqa_attn_wmma_f32: Option<CuFunction>,
    nemochonk_dsa_mqa_attn_reduce_f32: Option<CuFunction>,
    nemochonk_router_topk10_f32: Option<CuFunction>,
    nemochonk_plan_rescue: Option<CuFunction>,
    nemochonk_stage_rescue: Option<CuFunction>,
    nemochonk_doorbell_publish_f32: Option<CuFunction>,
    nemochonk_doorbell_wait_scatter_f32: Option<CuFunction>,
    nemochonk_moe_group_512: Option<CuFunction>,
    nemochonk_moe_group_512_p32: Option<CuFunction>,
    nemochonk_moe_group_512_p64: Option<CuFunction>,
    nemochonk_moe_group_512_p64_mxf8: Option<CuFunction>,
    nemochonk_router_topk10_group_512_f32: Option<CuFunction>,
    nemochonk_moe_w1_mxfp4_grouped: Option<CuFunction>,
    nemochonk_moe_w1_mxfp4_grouped_bm: Option<CuFunction>,
    nemochonk_moe_w1_mxfp4_p32: Option<CuFunction>,
    nemochonk_moe_w1_mxfp4_p64: Option<CuFunction>,
    nemochonk_moe_w1_mxfp4_p64_mxf8: Option<CuFunction>,
    nemochonk_moe_w2_mxfp4_grouped: Option<CuFunction>,
    nemochonk_moe_w2_mxfp4_grouped_bm: Option<CuFunction>,
    nemochonk_moe_w2_mxfp4_prefill: Option<CuFunction>,
    nemochonk_moe_w2_mxfp4_p32: Option<CuFunction>,
    nemochonk_moe_w2_mxfp4_p64: Option<CuFunction>,
    nemochonk_moe_w2_mxfp4_p64_mxf8: Option<CuFunction>,
    nemochonk_moe_reduce_norm_f32: Option<CuFunction>,
    nemochonk_mtp_input_norm_cat_f32: Option<CuFunction>,
    nemochonk_embed_from_dev_id_bf16: Option<CuFunction>,
    nemochonk_sample_filtered_topp_minp: Option<CuFunction>,
}
unsafe impl Send for KernelTable {}
unsafe impl Sync for KernelTable {}

/// All expected kernel symbol names exported by `smalltide_cuda.cu`.
pub const EXPECTED_KERNEL_NAMES: &[&str] = &[
    "smalltide_noop",
    "smalltide_rmsnorm_f32",
    "smalltide_gemv_fp8_e4m3_f32",
    "smalltide_gemv_bf16_f32",
    "smalltide_gemv_nvfp4_f32",
    "smalltide_gemv_mxfp8_f32",
    "smalltide_moe_w13_swiglu_indirect",
    "smalltide_moe_w2_accum_indirect",
    "smalltide_router_topk8_f32",
    "smalltide_sconv_k4_decode_f32",
    "smalltide_kv_store_fp8_decode",
    "smalltide_flash_decode_fp8_split",
    "smalltide_flash_decode_fp8_reduce",
    "smalltide_head_l2_clip_f32",
    "smalltide_value_norm_no_gamma_f32",
    "smalltide_gate_attn_sigmoid_mul_f32",
    "smalltide_attn_res_mix_f32",
    "smalltide_gemv_f32",
    "smalltide_rel_table_f32",
    "smalltide_loop_control_prep_f32",
    "smalltide_loop_control_apply_f32",
    "smalltide_vec_add_f32",
    "smalltide_vec_scale_f32",
    "smalltide_vec_copy_f32",
    "smalltide_zero_f32",
    "smalltide_rescue_write_route",
    "smalltide_rescue_apply_patch",
    "smalltide_rescue_wait_and_patch",
    "smalltide_final_logit_softcap_f32",
    "smalltide_argmax_partial_f32",
    "smalltide_gemm_fp8_e4m3_batched_f32",
    "smalltide_gemm_f32_rows",
    "smalltide_attn_res_mix_rows_f32",
    "smalltide_head_l2_clip_rows_f32",
    "smalltide_sconv_k4_rows_f32",
    "smalltide_kv_store_fp8_rows",
    "smalltide_attn_prefill_fp8",
    "smalltide_router_topk8_rows",
    "smalltide_loop_control_prep_rows_f32",
    "smalltide_moe_w13_grouped",
    "smalltide_moe_w2_grouped",
    "smalltide_moe_reduce_rows",
    "smalltide_moe_w13_decode",
    "smalltide_moe_w2_decode",
    "smalltide_moe_post_decode",
    "smalltide_moe_w13_decode3",
    "smalltide_moe_w2_decode3",
    "smalltide_moe_w13_rows",
    "smalltide_moe_w2_rows",
    "smalltide_moe_w13_grouped_wmma",
    "smalltide_moe_w2_grouped_wmma",
    "smalltide_moe_w13_grouped_wmma2",
    "smalltide_moe_w2_grouped_wmma2",
    "smalltide_moe_w13_grouped_wmma_m64",
    "smalltide_moe_w2_grouped_wmma_m64",
    "smalltide_nvfp4_quant_rows",
    "smalltide_gemv_multi_bf16_stream",
    "smalltide_gemv_multi_bf16_mstream",
    "smalltide_gemv_multi_bf16_xstream",
    "smalltide_gemv_multi_bf16_xstream_f32",
    "smalltide_gemv_multi_bf16_xstream_sk",
    "smalltide_splitk_reduce_f32",
    "smalltide_gemv_multi_bf16_hstream",
    "smalltide_gemv_multi_bf16_hstream_sk",
    "smalltide_gemm_bf16_staged",
    "smalltide_gemm_fp8_staged",
    "smalltide_f32_to_fp8_rows",
    "smalltide_gemm_fp8_e4m3_staged",
    "smalltide_gemm_fp8_e4m3_nt_staged",
    "smalltide_gemm_f32_tf32_staged",
    "smalltide_gemm_f32_tf32_smalln",
    "smalltide_f32_to_bf16_multi",
    "smalltide_gemm_f32_rows_few",
    "smalltide_gemm_f32_rows_few_ldg",
    "smalltide_gemm_f32_rows_wide",
    "smalltide_gemv_multi_f32_few",
    "smalltide_gemv_multi_f32_few_kw",
    "smalltide_f32_to_bf16",
    "smalltide_attn_prefill_staged",
    "smalltide_attn_prefill_staged_nv",
    "smalltide_moe_w13_nvf4",
    "smalltide_moe_w2_nvf4",
    "smalltide_f32_to_f16",
    "smalltide_attn_prefill_wmma",
    "smalltide_attn_prefill_wmma_vt",
    "smalltide_kv_v_tiles_f16",
    "smalltide_kv_tiles_frag",
    "smalltide_prefetch",
    "smalltide_attn_prefill_wmma_split",
    "smalltide_attn_prefill_wmma_reduce",
    "smalltide_gemm_fp8_rows_wmma",
    "smalltide_gemm_fp8_rows_wmma_x16",
    "smalltide_gemm_fp8_rows_wmma_x16_m32",
    "smalltide_gemm_fp8_rows_wmma_x16_m64",
    "smalltide_gemm_fp8_rows_wmma_small",
    "smalltide_gemm_fp8_rows_wmma_n8",
    "smalltide_gemv_fp8_rows",
    "smalltide_gemv_bf16_rows",
    "smalltide_gemm_bf16_rows_wmma_small",
    "smalltide_gemm_bf16_rows_wmma_m32",
    "smalltide_gemm_bf16_rows_wmma_m64",
    "smalltide_sconv_rewind",
    "smalltide_argmax_rows",
    "smalltide_argmax_rows_part",
    "smalltide_argmax_rows_reduce",
    "smalltide_argmax_rows_reduce_max",
    "smalltide_logits_filter_rows",
    "smalltide_moe_group_rows3",
    "smalltide_router_topk8_group_rows",
    "smalltide_inkling2_router_doorbell_group_128",
    "smalltide_inkling2_doorbell_wait_group_128",
    "smalltide_sconv_k4_rows_multi",
    "smalltide_moe_post_sconv_rows_multi",
    "smalltide_attn_prep_rows_multi",
    "smalltide_attn_prefill_wmma_split_multi",
    "smalltide_attn_prefill_wmma_reduce_multi",
    "smalltide_moe_post_rows",
    "smalltide_moe_post_sconv_rows",
    "smalltide_gemv_multi",
    "smalltide_gemv_multi_rows",
    "smalltide_gemv_multi_wmma",
    "smalltide_gemv_multi_wmma_n8",
    "smalltide_gemv_multi_wmma_m32",
    "smalltide_gemv_multi_wmma_m64",
    "smalltide_gemv_multi_wmma_bf16",
    "smalltide_gemv_multi_wmma_bf16_m32",
    "smalltide_gemv_multi_wmma_bf16_m64",
    "smalltide_attn_prep_decode",
    "smalltide_attn_prep_rows",
    "smalltide_fused_mix_decode",
    "smalltide_mix_rows",
    "smalltide_ctrl_prep_multi",
    "smalltide_ctrl_apply_norm_multi",
    "smalltide_dspark_mix_rms",
    "smalltide_dspark_head_norm_rope",
    "smalltide_dspark_ctx_store",
    "smalltide_dspark_attn",
    "smalltide_silu_mul",
    "smalltide_dspark_z",
    "smalltide_dspark_cell",
    "smalltide_dspark_logits_argmax",
    "smalltide_dspark_argmax_final",
    "smalltide_dspark_argmax_final_margin",
    "smalltide_dspark_quant_fold_fp8",
    "smalltide_dspark_logits_argmax_fp8",
    "smalltide_dspark_rnn_step",
    "smalltide_dspark_ctx_store_fp8",
    "smalltide_dspark_attn_fp8_split",
    "smalltide_dspark_attn_reduce",
    "smalltide_dspark_embed_prep",
    "smalltide_add_rmsnorm_rows",
    "smalltide_dspark_qk_norm_rope",
    "smalltide_dflash2_attn_fp8_split",
    "smalltide_dflash2_conv_prepare",
    "smalltide_dflash2_conv_finish_add_rmsnorm",
    "smalltide_topk16_rows_part",
    "smalltide_topk16_rows_reduce",
    "smalltide_vit_gemm_bf16",
    "smalltide_vit_epilogue",
    "smalltide_vit_ln",
    "smalltide_vit_rope",
    "smalltide_vit_rope_neox",
    "smalltide_vit_attn",
    "smalltide_vit_attn_hd72",
    "smalltide_vit_rms",
    "smalltide_vit_rope_il",
    "smalltide_vit_attn_hd128",
    "smalltide_had_r_128_f32",
    "smalltide_exl3_4bpw_gemv_f32",
    "smalltide_exl3_4bpw_reconstruct_f16",
    "smalltide_exl3_bpw_gemv_f32",
    "smalltide_exl3_bpw_reconstruct_f16",
    "smalltide_exl3_moe_prep_x_indirect",
    "smalltide_exl3_moe_gate_up_indirect",
    "smalltide_exl3_moe_swiglu_prep_down_indirect",
    "smalltide_exl3_moe_down_indirect",
    "smalltide_exl3_moe_reduce_indirect",
    "smalltide_exl3_slab_pre_had_rows",
    "smalltide_exl3_slab_gemv_rows",
    "smalltide_exl3_slab_swiglu_prep_down_rows",
    "smalltide_exl3_slab_post_scatter_add_rows",
    "smalltide_exl3_plan_verify_gpu",
    "smalltide_exl3_verify_prep_x",
    "smalltide_exl3_verify_gate_up",
    "smalltide_exl3_verify_swiglu_prep_down",
    "smalltide_exl3_verify_down",
    "smalltide_exl3_verify_prep_x_f16",
    "smalltide_exl3_verify_gate_up_wmma",
    "smalltide_exl3_verify_swiglu_prep_down_f16",
    "smalltide_exl3_verify_down_wmma",
    "smalltide_exl3_verify_reduce",
    "smalltide_exl3_prefill_prep_x_f16",
    "smalltide_exl3_prefill_gate_up_wmma",
    "smalltide_exl3_prefill_swiglu_prep_down_f16",
    "smalltide_exl3_prefill_down_wmma",
    "smalltide_gather_rows_f32",
    "smalltide_glm5_mhc_expand_init_f32",
    "smalltide_glm5_mhc_head_mean_f32",
    "smalltide_glm5_mhc_weights_f32",
    "smalltide_glm5_mhc_weights_sk_f32",
    "smalltide_glm5_mhc_mix_weights_sk_f32",
    "smalltide_glm5_mhc_mix_weights_sk4_f32",
    "smalltide_glm5_mhc_weights_finish_f32",
    "smalltide_glm5_mhc_finish_collapse_rmsnorm_f32",
    "smalltide_glm5_mhc_collapse_f32",
    "smalltide_glm5_mhc_mix_f32",
    "smalltide_glm5_add_scaled_rows_f32",
    "smalltide_glm5_kda_conv1d_silu_f32",
    "smalltide_glm5_kda_conv1d_qkv_silu_f32",
    "smalltide_glm5_kda_capture_f32",
    "smalltide_glm5_dsa_capture_f32",
    "smalltide_glm5_kda_forget_gate_f32",
    "smalltide_glm5_kda_recurrent_f32",
    "smalltide_glm5_kda_recurrent_prefill_f32",
    "smalltide_glm5_kda_recurrent_chunk_f32",
    "smalltide_glm5_kda_gated_rmsnorm_f32",
    "smalltide_glm5_layernorm_128_f32",
    "smalltide_glm5_dsa_kpool_append_f32",
    "smalltide_glm5_dsa_kv_append_f32",
    "smalltide_glm5_dsa_index_scores_f32",
    "smalltide_glm5_dsa_select_topk_tokens_i32",
    "smalltide_glm5_mla_absorb_q_f32",
    "smalltide_glm5_mla_sparse_attn_f32",
    "smalltide_glm5_mla_sparse_attn_wmma_f32",
    "smalltide_glm5_mla_sparse_attn_wmma_splitk_f32",
    "smalltide_glm5_mla_splitk_reduce_f32",
    "smalltide_glm5_mla_expand_o_f32",
    "smalltide_glm5_swiglu_clamp_f32",
    "smalltide_glm5_router_noaux_tc_f32",
    "smalltide_glm5_kda_conv1d_qkv_silu_multi_f32",
    "smalltide_glm5_kda_recurrent_multi_f32",
    "smalltide_glm5_dsa_kv_append_paged_f32",
    "smalltide_glm5_dsa_kpool_append_paged_f32",
    "smalltide_glm5_dsa_index_scores_paged_f32",
    "smalltide_glm5_dsa_select_topk_tokens_paged_i32",
    "smalltide_qwen4_rmsnorm_1plus_f32",
    "smalltide_qwen4_repeat_hc_f32",
    "smalltide_qwen4_scale_silu_f32",
    "smalltide_qwen4_hc_mix_reduce_f32",
    "smalltide_qwen4_hc_inject_f32",
    "smalltide_qwen4_ple_gate_f32",
    "smalltide_qwen4_ple_conv_add_f32",
    "smalltide_qwen4_gdn_conv1d_silu_f32",
    "smalltide_qwen4_gdn_gate_f32",
    "smalltide_qwen4_gdn_recurrent_f32",
    "smalltide_qwen4_rmsnorm_gated_f32",
    "smalltide_qwen4_qsa_prep_f32",
    "smalltide_qwen4_qsa_indexer_q_f32",
    "smalltide_qwen4_qsa_indexer_k_f32",
    "smalltide_qwen4_qsa_indexer_score_f32",
    "smalltide_qwen4_qsa_topk_groups_f32",
    "smalltide_qwen4_qsa_attn_split_f32",
    "smalltide_qwen4_qsa_attn_reduce_f32",
    "smalltide_qwen4_qsa_attn_probs_f32",
    "smalltide_qwen4_qsa_query_vjp_f32",
    "smalltide_qwen4_router_softmax_topk8_f32",
    "smalltide_qwen4_moe_group_rows_256",
    "smalltide_qwen4_shared_gate_add_f32",
    "smalltide_qwen4_moe_group_prefill_256",
    "smalltide_qwen4_hc_up_mix_reduce_fp8_f32",
    "smalltide_qwen4_qsa_attn_prefill_wmma",
    "smalltide_qwen4_gdn_chunk_wy_f32",
    "smalltide_qwen4_gdn_chunk_recur_f32",
    "smalltide_qwen4_gdn_conv1d_silu_prefill_f32",
    "smalltide_qwen4_hc_down_inj_fp8_f32",
    "smalltide_qwen4_hc_inject_moe_f32",
    "smalltide_qwen4_router_topk8_group_256",
    "smalltide_vec_copy_batch_f32",
    "smalltide_qwen4_gdn_recurrent_rollback_batch_f32",
    "smalltide_gemv_multi_wmma_n8_nw4",
    "smalltide_gemv_multi_wmma_n8_relu2",
    "smalltide_gemv_multi_wmma_n8_nw4_relu2",
    "smalltide_gemv_multi_wmma_n16_nw4",
    "smalltide_gemv_multi_wmma_n16_nw4_relu2",
    "smalltide_gemv_multi_wmma_n16_nw2",
    "smalltide_gemv_multi_wmma_n16_nw2_relu2",
    "smalltide_gemv_multi_wmma_n16_sk",
    "smalltide_gemv_multi_wmma_n16_sk_relu2",
    "smalltide_gemv_multi_wmma_n16_sk_relu2_idx",
    "smalltide_gemv_fp8_w2_sparse_r1",
    "smalltide_gemv_fp8_w2_sparse_r4",
    "smalltide_gemv_fp8_w2_sparse_r8",
    "smalltide_gemv_multi_wmma_n32_nw2",
    "smalltide_gemv_multi_wmma_n32_nw2_relu2",
    "smalltide_gemv_multi_wmma_n32_nw1",
    "smalltide_gemv_multi_wmma_n32_nw1_relu2",
    "smalltide_gemv_fp8_swiglu_xstream_kw",
    "smalltide_qwen4_gdn_conv1d_silu_gate_f32",
    "smalltide_qwen4_lmhead_argmax_f32",
    "smalltide_qwen4_argmax_reduce_f32",
    "smalltide_qwen4_route_publish_f32",
    "smalltide_qwen4_token_publish_f32",
    "smalltide_qwen4_doorbell_publish_f32",
    "smalltide_qwen4_router_doorbell_group_256",
    "smalltide_qwen4_doorbell_wait_scatter_f32",
    "smalltide_tsuki_logits_logp_ent_top64_f32",
    "smalltide_tsuki_gemm_ab_f32",
    "smalltide_tsuki_gemm_atb_add_f32",
    "smalltide_tsuki_gemm_abt_scale_add_f32",
    "smalltide_tsuki_bf16_to_f32",
    "smalltide_tsuki_fp8_to_f32",
    "smalltide_tsuki_elem_prep_f32",
    "smalltide_tsuki_moe_router_dy_f32",
    "smalltide_tsuki_router_fixed8_rows",
    "smalltide_tsuki_moe_vjp_w13_fwd",
    "smalltide_tsuki_moe_vjp_w2t",
    "smalltide_tsuki_moe_vjp_w13t",
    "smalltide_tsuki_moe_vjp_finish",
    "smalltide_tsuki_rmsnorm_vjp_f32",
    "smalltide_inkling2_query_vjp_f32",
    "smalltide_tsuki_mix_ptrs_fwd_f32",
    "smalltide_tsuki_mix_ptrs_vjp_f32",
    "smalltide_tsuki_axpy_f32",
    "smalltide_nemochonk_wide_read_rmsnorm_f32",
    "smalltide_nemochonk_wide_read_dual_rmsnorm_f32",
    "smalltide_nemochonk_wide_write_f32",
    "smalltide_nemochonk_wide_write_read_rmsnorm_f32",
    "smalltide_nemochonk_wide_write_read_dual_rmsnorm_f32",
    "smalltide_nemochonk_clamped_relu2_f32",
    "smalltide_nemochonk_gdp_recurrent_f32",
    "smalltide_nemochonk_gdp_prefill_f32",
    "smalltide_nemochonk_gdp_chunk_wy_f32",
    "smalltide_nemochonk_gdp_chunk_recur_f32",
    "smalltide_nemochonk_gdp_recurrent_rollback_batch_f32",
    "smalltide_nemochonk_gdp_rmsnorm_gated_f32",
    "smalltide_nemochonk_layernorm_warp_f32",
    "smalltide_nemochonk_layernorm_f32",
    "smalltide_nemochonk_dsa_kv_store_f32",
    "smalltide_nemochonk_dsa_indexer_score_f32",
    "smalltide_nemochonk_dsa_indexer_score_mma_f32",
    "smalltide_nemochonk_dsa_indexer_topk_1024_f32",
    "smalltide_nemochonk_dsa_mqa_attn_wmma_f32",
    "smalltide_nemochonk_dsa_mqa_attn_reduce_f32",
    "smalltide_nemochonk_router_topk10_f32",
    "smalltide_nemochonk_plan_rescue",
    "smalltide_nemochonk_stage_rescue",
    "smalltide_nemochonk_doorbell_publish_f32",
    "smalltide_nemochonk_doorbell_wait_scatter_f32",
    "smalltide_nemochonk_moe_group_512",
    "smalltide_nemochonk_moe_group_512_p32",
    "smalltide_nemochonk_moe_group_512_p64",
    "smalltide_nemochonk_moe_group_512_p64_mxf8",
    "smalltide_nemochonk_router_topk10_group_512_f32",
    "smalltide_nemochonk_moe_w1_mxfp4_grouped",
    "smalltide_nemochonk_moe_w1_mxfp4_grouped_bm",
    "smalltide_nemochonk_moe_w1_mxfp4_p32",
    "smalltide_nemochonk_moe_w1_mxfp4_p64",
    "smalltide_nemochonk_moe_w1_mxfp4_p64_mxf8",
    "smalltide_nemochonk_moe_w2_mxfp4_grouped",
    "smalltide_nemochonk_moe_w2_mxfp4_grouped_bm",
    "smalltide_nemochonk_moe_w2_mxfp4_prefill",
    "smalltide_nemochonk_moe_w2_mxfp4_p32",
    "smalltide_nemochonk_moe_w2_mxfp4_p64",
    "smalltide_nemochonk_moe_w2_mxfp4_p64_mxf8",
    "smalltide_nemochonk_moe_reduce_norm_f32",
    "smalltide_nemochonk_mtp_input_norm_cat_f32",
    "smalltide_nemochonk_embed_from_dev_id_bf16",
    "smalltide_nemochonk_sample_filtered_topp_minp",
];

struct SegTimer {
    events: Vec<CuEvent>,
    marks: Vec<&'static str>,
    totals: HashMap<&'static str, (u64, f64)>,
}
unsafe impl Send for SegTimer {}

struct KernelTimer {
    events: Vec<CuEvent>,
    cursor: usize,
    pending: Vec<(&'static str, usize)>,
    totals: HashMap<&'static str, (u64, f64)>,
}
unsafe impl Send for KernelTimer {}

pub struct CudaBackend {
    rt: Arc<CudaRuntime>,
    device: CuDevice,
    ctx: CuContext,
    summary: CudaDeviceSummary,
    module: Option<CuModule>,
    kernels: KernelTable,
    next_id: AtomicU64,
    launch_epoch: AtomicU64,
    stat_launches: AtomicU64,
    stat_launch_total: AtomicU64,
    stat_launch_ns: AtomicU64,
    /// Split-K warps per block of the FP8 projection kernels at up to 8 rows (0 = by matrix size).
    small_rows_split_warps: AtomicU64,
    stat_syncs: AtomicU64,
    stat_sync_ns: AtomicU64,
    seg_kernels: bool,
    has_seg_timer: std::sync::atomic::AtomicBool,
    has_kernel_timer: std::sync::atomic::AtomicBool,
    seg_timer: Mutex<Option<SegTimer>>,
    kernel_timer: Mutex<Option<KernelTimer>>,
    dev_bufs: Mutex<HashMap<u64, DevEntry>>,
    pinned_bufs: Mutex<HashMap<u64, PinnedEntry>>,
    streams: Mutex<HashMap<u64, StreamEntry>>,
    events: Mutex<HashMap<u64, EventEntry>>,
    graphs: Mutex<HashMap<u64, GraphEntry>>,
    vmm_handles: Mutex<HashMap<u64, (CuMemGenericAllocationHandle, usize)>>,
    gemm_x16: Mutex<Option<DeviceBuf>>,
    gdn_wy_scratch: Mutex<Option<DeviceBuf>>,
    /// Persistent scratch buffers `(o_part, lse_part)` for Split-K WMMA MLA sparse attention (`seq_len <= 8`).
    mla_splitk: Mutex<Option<(DeviceBuf, DeviceBuf)>>,
    /// `rel_proj` tables as f16, by the f32 table's device address (staged attention reads the
    /// relative bias factors on the tensor cores).
    rel16: Mutex<HashMap<u64, DeviceBuf>>,
    /// `prefetch_weights` (kernels/stream_ops.cuh smalltide_prefetch), opt-in with
    /// `SMALLTIDE_PREFETCH=1`: measured no gain on a draft-verify step (13.3 / 15.3 ms with it,
    /// 12.8 / 13.6 without). The gap before the next projection (15 to 35 us) is shorter than the
    /// read of its weights (28 us), and the projection's blocks then queue behind the prefetch's.
    prefetch_on: bool,
    prefetch_sink: Mutex<Option<DeviceBuf>>,
    /// Native NVFP4 tensor-core MoE for chunked prefill (kernels/native_moe_ops.cuh): on when the
    /// cubin has the kernels (sm_120a) unless `SMALLTIDE_MOE_NATIVE=0`.
    moe_native_on: std::sync::atomic::AtomicBool,
    moe_native: Mutex<Option<NativeMoeScratch>>,
    /// Launches between two `cuStreamQuery` calls (0 = never). Under WDDM the driver queues
    /// launches and submits them in batches; without a nudge the card idles while a decode
    /// step's ~1,000 launches are queued and only then starts on them (`SMALLTIDE_CUDA_FLUSH`).
    flush_every: u64,
    /// Deferred launches replayed as cached graphs (`SMALLTIDE_CUDA_GRAPH=0` launches eagerly).
    auto_graph_on: bool,
    auto_graph: Mutex<AutoGraph>,
    d2h_bounce: Mutex<Option<D2hBounce>>,
    #[cfg(windows)]
    wddm: Option<crate::wddm::Adapter>,
}

unsafe impl Send for CudaBackend {}
unsafe impl Sync for CudaBackend {}

/// Tile shape of `smalltide_moe_w13_nvf4` / `smalltide_moe_w2_nvf4` (kernels/native_moe_ops.cuh:
/// ST_NVF4_ROWS, ST_NVF4_OUTS, ST_NVF4_THREADS).
const NVF4_ITEM_PAIRS: usize = 256;
const NVF4_BLOCK_OUTS: usize = 128;
const NVF4_BLOCK_THREADS: u32 = 512;
/// `sizeof(StNvf4Smem)` in `kernels/native_moe_ops.cuh` (2*256*64 + 2*128*64 + 2*256*8 + 2*128*64 + 256*4 = 70,656 B).
/// Passed as dynamic shared memory so CUDA 12.8 `ptxas` (48 KiB static limit) compiles cleanly on `sm_120a`.
const NVF4_SMEM_BYTES: u32 = 0x11400;

/// NVFP4-quantized expert inputs of one chunk: the rows' MoE inputs (`x*`) and the pairs' mid
/// activations (`m*`): packed E2M1 nibbles, one E4M3 scale per 16 values, one f32 scale per row.
#[derive(Clone, Copy)]
struct NativeMoeScratch {
    rows: usize,
    hidden: usize,
    inter: usize,
    xq: DeviceBuf,
    xs: DeviceBuf,
    xo: DeviceBuf,
    mq: DeviceBuf,
    ms: DeviceBuf,
    mo: DeviceBuf,
}

// ---------------------------------------------------------------------------
// Auto graphs. A decode / verify step is ~1,000 small kernels on one stream. Launched one by one
// each costs 4-6 us (the launch call, plus per-submission overhead on the card), replayed from a
// CUDA graph 0.9 us (measured on an RTX PRO 6000 under WDDM), and setting a node's arguments
// before a replay 0.2 us. So launches are not issued when the engine makes them: they are
// collected per stream, and the run is issued when anything else touches the stream (a copy, an
// event, a sync). A run whose shape (kernels, grids, argument sizes) was seen before replays its
// cached graph after updating the nodes whose arguments changed; the first sighting is launched
// eagerly. Order on the stream is exactly what the engine asked for.
// ---------------------------------------------------------------------------
thread_local! {
    /// (address, size) of the values recently passed to `arg(..)` on this thread: a launch looks
    /// its argument pointers up here (latest entry first) to keep a copy of each argument.
    static ARG_SIZES: std::cell::RefCell<Vec<(usize, u32)>> = const { std::cell::RefCell::new(Vec::new()) };
}

thread_local! {
    /// Set by `prefetch_weights` around its launch: the launch becomes a detached graph node.
    static DETACH_NEXT: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

const DAG_FORK: u8 = 1;
const DAG_BRANCH: u8 = 2;
const DAG_JOIN: u8 = 4;

struct DeferredLaunch {
    func: CuFunction,
    grid: (u32, u32, u32),
    block: u32,
    shared: u32,
    name: &'static str,
    /// First argument in `PendingRun::arg_meta` and their count.
    arg0: u32,
    n_args: u32,
    /// A node nothing waits for (a prefetch): the next kernel depends on the one before it.
    /// It exists only in a replayed graph; an eager run skips it.
    detached: bool,
    /// Fork-join DAG edge hints applied before adding this node to an AutoGraph.
    dag_pre: u8,
}

#[derive(Default)]
struct PendingRun {
    items: Vec<DeferredLaunch>,
    /// (offset in `blob` in 8-byte words, size in bytes) per argument.
    arg_meta: Vec<(u32, u32)>,
    blob: Vec<u64>,
    hash: u64,
    next_dag_pre: u8,
}

impl PendingRun {
    fn clear(&mut self) {
        self.items.clear();
        self.arg_meta.clear();
        self.blob.clear();
        self.hash = 0xcbf2_9ce4_8422_2325;
        self.next_dag_pre = 0;
    }
}

struct AutoGraphEntry {
    graph: CuGraph,
    exec: CuGraphExec,
    nodes: Vec<CuGraphNode>,
    /// The arguments the nodes currently hold, in the run's layout, and their launch dimensions
    /// (grid x, y, z, block, shared bytes).
    arg_meta: Vec<(u32, u32)>,
    blob: Vec<u64>,
    dims: Vec<[u32; 5]>,
    last_used: u64,
    /// `SMALLTIDE_GRAPH_KTIMING`: an event before the first kernel and one after each.
    events: Vec<CuEvent>,
}

#[derive(Default)]
struct AutoGraph {
    pending: HashMap<u64, PendingRun>,
    cache: HashMap<u64, AutoGraphEntry>,
    /// Sightings of a run shape that has no graph (u32::MAX: building one failed).
    seen: HashMap<u64, u32>,
    tick: u64,
    stat_graph_runs: u64,
    stat_graph_nodes: u64,
    stat_updates: u64,
    stat_eager: u64,
    stat_builds: u64,
    /// `SMALLTIDE_GRAPH_KTIMING`: launches and milliseconds on the device per kernel name.
    ktimes: HashMap<&'static str, (u64, f64)>,
}

/// Shared memory the staged GEMM asks for at most (two stages of 128 bytes per row and output).
const GEMM_STAGED_SHARED_MAX: usize = 2 * (160 + 256) * 128;
/// Dynamic shared memory for `smalltide_attn_prefill_staged{,_nv}`: `AS_DEPTH * sizeof(AttnStage)`
/// (`4 * 520 * 16 = 33,280` bytes; paired with 34,816 bytes static shared -> 66.5 KB total).
const ATTN_STAGED_DYN_SHARED: usize = 4 * 520 * 16;

/// Rows and outputs per block of `smalltide_gemm_bf16_staged` for `m` rows and `n` outputs.
///
/// An SM holds one block, so the blocks run in waves of `sms`; the kernel's time is close to
/// `waves * (fixed + mma of a tile)` per span of inputs, the fixed part (copies into shared memory,
/// the barrier) about what 290 mma cost. So: the output tile widths that split `n` evenly, for each
/// the fewest waves whose blocks hold all the rows, and of those the cheapest. `rn_max` is the
/// largest rows + outputs the shared memory holds. Outputs come in multiples of 32 (a warp's).
fn gemm_staged_tile(m: usize, n: usize, sms: usize, rn_max: usize) -> (u32, u32) {
    const R_MAX: usize = 160;
    const N_MAX: usize = 256;
    let mut best = (f64::INFINITY, 128.min(rn_max.saturating_sub(N_MAX)).max(4), N_MAX);
    let cb_min = n.div_ceil(N_MAX).max(1);
    for cb in cb_min..=sms.max(cb_min).min(n.div_ceil(32).max(cb_min)) {
        let nb = n.div_ceil(cb).div_ceil(32) * 32;
        if nb > N_MAX {
            continue;
        }
        for waves in 1..=64usize {
            let rb = sms * waves / cb;
            if rb == 0 {
                continue;
            }
            let r = m.div_ceil(rb).div_ceil(4) * 4;
            if r > R_MAX || r + nb > rn_max {
                continue;
            }
            let cost = waves as f64 * (0.58 + 0.002 * (r * nb) as f64 / 64.0);
            if cost < best.0 {
                best = (cost, r, nb);
            }
            break;
        }
    }
    (best.1 as u32, best.2 as u32)
}

const AUTO_GRAPH_MIN_RUN: usize = 5;
const AUTO_GRAPH_CACHE: usize = 1024;

#[inline]
fn arg<T>(v: &mut T) -> *mut c_void {
    ARG_SIZES.with(|s| s.borrow_mut().push((v as *mut T as usize, std::mem::size_of::<T>() as u32)));
    v as *mut T as *mut c_void
}

#[repr(C)]
struct CtrlMultiC {
    out: [CuDevicePtr; 4],
    cur: [CuDevicePtr; 4],
    msg: [CuDevicePtr; 4],
    gain: [CuDevicePtr; 4],
    forget: [CuDevicePtr; 4],
    norm_w: [CuDevicePtr; 4],
    norm_out: [CuDevicePtr; 4],
    hidden: u32,
    eps: f32,
}

#[repr(C)]
struct AttnPrepArgsC {
    q: CuDevicePtr,
    r: CuDevicePtr,
    k_raw: CuDevicePtr,
    v_raw: CuDevicePtr,
    k_dyn: CuDevicePtr,
    v_dyn: CuDevicePtr,
    sconv_k: CuDevicePtr,
    sconv_v: CuDevicePtr,
    k_w: CuDevicePtr,
    v_w: CuDevicePtr,
    q_scale: CuDevicePtr,
    r_scale: CuDevicePtr,
    rel_proj: CuDevicePtr,
    rel_table: CuDevicePtr,
    k_cache: CuDevicePtr,
    k_scales: CuDevicePtr,
    v_cache: CuDevicePtr,
    v_scales: CuDevicePtr,
    n_q: u32,
    n_kv: u32,
    max_seq: u32,
    slot: u32,
    rel_extent: u32,
    qk_thr: f32,
    rel_thr: f32,
    tau: f32,
    eps: f32,
    page_table: CuDevicePtr,
    v_q4: u32,
}

impl CudaBackend {
    /// Picks the NVIDIA GPU with the largest VRAM (or `SMALLTIDE_CUDA_DEVICE` if set).
    pub fn new_auto() -> Result<Self> {
        let rt = Arc::new(CudaRuntime::load()?);
        let devs = rt.probe_devices()?;
        if devs.is_empty() {
            return Err(SmallTideError::Backend {
                backend: "cuda",
                message: "no NVIDIA CUDA devices found".into(),
            });
        }
        let chosen = if let Some(s) = env_cached("SMALLTIDE_CUDA_DEVICE") {
            let idx: i32 = s.trim().parse().map_err(|_| SmallTideError::Backend {
                backend: "cuda",
                message: format!("invalid SMALLTIDE_CUDA_DEVICE={s:?}"),
            })?;
            devs.into_iter()
                .find(|d| d.index == idx)
                .ok_or_else(|| SmallTideError::Backend {
                    backend: "cuda",
                    message: format!("CUDA device {idx} not found"),
                })?
        } else {
            devs.into_iter()
                .max_by_key(|d| d.total_vram_bytes)
                .unwrap()
        };
        Self::new_with_runtime(rt, chosen)
    }

    pub fn new(device_index: i32) -> Result<Self> {
        let rt = Arc::new(CudaRuntime::load()?);
        let chosen = rt
            .probe_devices()?
            .into_iter()
            .find(|d| d.index == device_index)
            .ok_or_else(|| SmallTideError::Backend {
                backend: "cuda",
                message: format!("CUDA device {device_index} not found"),
            })?;
        Self::new_with_runtime(rt, chosen)
    }

    fn new_with_runtime(rt: Arc<CudaRuntime>, summary: CudaDeviceSummary) -> Result<Self> {
        let mut device: CuDevice = 0;
        check_cu(unsafe { (rt.cu_device_get)(&mut device, summary.index) }, "cuDeviceGet")?;
        let mut ctx: CuContext = std::ptr::null_mut();
        check_cu(unsafe { (rt.cu_ctx_create)(&mut ctx, 0, device) }, "cuCtxCreate")?;

        let (_cubin_arch, embedded) = select_cubin_for_arch(&summary.arch_name);
        // Dev/test hook: load the kernel image from a file instead (a cubin, or PTX that the driver
        // JIT-compiles). E.g. `nvcc -ptx -arch=compute_86` PTX runs the RTX 3090 (`__CUDA_ARCH__ = 860`)
        // fallback paths on a newer card.
        let override_image = std::env::var("SMALLTIDE_CUDA_MODULE_FILE").ok().map(|p| {
            let mut b = std::fs::read(&p).unwrap_or_else(|e| panic!("SMALLTIDE_CUDA_MODULE_FILE {p}: {e}"));
            b.push(0); // PTX must be NUL-terminated (harmless for a cubin)
            eprintln!("[cuda] kernels from SMALLTIDE_CUDA_MODULE_FILE={p} ({} bytes)", b.len() - 1);
            b
        });
        let cubin_bytes: &[u8] = override_image.as_deref().unwrap_or(embedded);
        let module = if !cubin_bytes.is_empty() {
            let mut m: CuModule = std::ptr::null_mut();
            check_cu(
                unsafe { (rt.cu_module_load_data)(&mut m, cubin_bytes.as_ptr() as *const c_void) },
                "cuModuleLoadData",
            )?;
            Some(m)
        } else {
            None
        };

        let load_fn = |name: &str| -> Option<CuFunction> {
            module.and_then(|m| rt.get_function(m, name).ok())
        };
        let mut kernels = KernelTable {
            noop: load_fn("smalltide_noop"),
            rmsnorm_f32: load_fn("smalltide_rmsnorm_f32"),
            gemv_fp8_e4m3_f32: load_fn("smalltide_gemv_fp8_e4m3_f32"),
            gemv_bf16_f32: load_fn("smalltide_gemv_bf16_f32"),
            gemv_nvfp4_f32: load_fn("smalltide_gemv_nvfp4_f32"),
            gemv_mxfp8_f32: load_fn("smalltide_gemv_mxfp8_f32"),
            moe_w13_swiglu_indirect: load_fn("smalltide_moe_w13_swiglu_indirect"),
            moe_w2_accum_indirect: load_fn("smalltide_moe_w2_accum_indirect"),
            router_topk8_f32: load_fn("smalltide_router_topk8_f32"),
            sconv_k4_decode_f32: load_fn("smalltide_sconv_k4_decode_f32"),
            kv_store_fp8_decode: load_fn("smalltide_kv_store_fp8_decode"),
            flash_decode_fp8_split: load_fn("smalltide_flash_decode_fp8_split"),
            flash_decode_fp8_reduce: load_fn("smalltide_flash_decode_fp8_reduce"),
            head_l2_clip_f32: load_fn("smalltide_head_l2_clip_f32"),
            value_norm_no_gamma_f32: load_fn("smalltide_value_norm_no_gamma_f32"),
            gate_attn_sigmoid_mul_f32: load_fn("smalltide_gate_attn_sigmoid_mul_f32"),
            attn_res_mix_f32: load_fn("smalltide_attn_res_mix_f32"),
            gemv_f32: load_fn("smalltide_gemv_f32"),
            rel_table_f32: load_fn("smalltide_rel_table_f32"),
            loop_control_prep_f32: load_fn("smalltide_loop_control_prep_f32"),
            loop_control_apply_f32: load_fn("smalltide_loop_control_apply_f32"),
            vec_add_f32: load_fn("smalltide_vec_add_f32"),
            vec_scale_f32: load_fn("smalltide_vec_scale_f32"),
            vec_copy_f32: load_fn("smalltide_vec_copy_f32"),
            zero_f32: load_fn("smalltide_zero_f32"),
            rescue_write_route: load_fn("smalltide_rescue_write_route"),
            rescue_apply_patch: load_fn("smalltide_rescue_apply_patch"),
            rescue_wait_and_patch: load_fn("smalltide_rescue_wait_and_patch"),
            final_logit_softcap_f32: load_fn("smalltide_final_logit_softcap_f32"),
            argmax_partial_f32: load_fn("smalltide_argmax_partial_f32"),
            gemm_fp8_e4m3_batched_f32: load_fn("smalltide_gemm_fp8_e4m3_batched_f32"),
            gemm_f32_rows: load_fn("smalltide_gemm_f32_rows"),
            attn_res_mix_rows_f32: load_fn("smalltide_attn_res_mix_rows_f32"),
            head_l2_clip_rows_f32: load_fn("smalltide_head_l2_clip_rows_f32"),
            sconv_k4_rows_f32: load_fn("smalltide_sconv_k4_rows_f32"),
            kv_store_fp8_rows: load_fn("smalltide_kv_store_fp8_rows"),
            attn_prefill_fp8: load_fn("smalltide_attn_prefill_fp8"),
            router_topk8_rows: load_fn("smalltide_router_topk8_rows"),
            loop_control_prep_rows_f32: load_fn("smalltide_loop_control_prep_rows_f32"),
            moe_w13_grouped: load_fn("smalltide_moe_w13_grouped"),
            moe_w2_grouped: load_fn("smalltide_moe_w2_grouped"),
            moe_reduce_rows: load_fn("smalltide_moe_reduce_rows"),
            moe_w13_decode: load_fn("smalltide_moe_w13_decode"),
            moe_w2_decode: load_fn("smalltide_moe_w2_decode"),
            moe_post_decode: load_fn("smalltide_moe_post_decode"),
            moe_w13_decode3: load_fn("smalltide_moe_w13_decode3"),
            moe_w2_decode3: load_fn("smalltide_moe_w2_decode3"),
            moe_w13_rows: load_fn("smalltide_moe_w13_rows"),
            moe_w2_rows: load_fn("smalltide_moe_w2_rows"),
            moe_w13_grouped_wmma: load_fn("smalltide_moe_w13_grouped_wmma"),
            moe_w2_grouped_wmma: load_fn("smalltide_moe_w2_grouped_wmma"),
            moe_w13_grouped_wmma2: load_fn("smalltide_moe_w13_grouped_wmma2"),
            moe_w2_grouped_wmma2: load_fn("smalltide_moe_w2_grouped_wmma2"),
            moe_w13_grouped_wmma_m64: load_fn("smalltide_moe_w13_grouped_wmma_m64"),
            moe_w2_grouped_wmma_m64: load_fn("smalltide_moe_w2_grouped_wmma_m64"),
            nvfp4_quant_rows: load_fn("smalltide_nvfp4_quant_rows"),
            gemv_multi_bf16_stream: load_fn("smalltide_gemv_multi_bf16_stream"),
            gemv_multi_bf16_mstream: load_fn("smalltide_gemv_multi_bf16_mstream"),
            gemv_multi_bf16_xstream: load_fn("smalltide_gemv_multi_bf16_xstream"),
            gemv_multi_bf16_xstream_f32: load_fn("smalltide_gemv_multi_bf16_xstream_f32"),
            gemv_multi_bf16_xstream_sk: load_fn("smalltide_gemv_multi_bf16_xstream_sk"),
            splitk_reduce_f32: load_fn("smalltide_splitk_reduce_f32"),
            gemv_multi_bf16_hstream: load_fn("smalltide_gemv_multi_bf16_hstream"),
            gemv_multi_bf16_hstream_sk: load_fn("smalltide_gemv_multi_bf16_hstream_sk"),
            gemm_bf16_staged: load_fn("smalltide_gemm_bf16_staged"),
            gemm_fp8_staged: load_fn("smalltide_gemm_fp8_staged"),
            f32_to_fp8_rows: load_fn("smalltide_f32_to_fp8_rows"),
            gemm_fp8_e4m3_staged: load_fn("smalltide_gemm_fp8_e4m3_staged"),
            gemm_fp8_e4m3_nt_staged: load_fn("smalltide_gemm_fp8_e4m3_nt_staged"),
            gemm_f32_tf32_staged: load_fn("smalltide_gemm_f32_tf32_staged"),
            gemm_f32_tf32_smalln: load_fn("smalltide_gemm_f32_tf32_smalln"),
            f32_to_bf16_multi: load_fn("smalltide_f32_to_bf16_multi"),
            gemm_f32_rows_few: load_fn("smalltide_gemm_f32_rows_few"),
            gemm_f32_rows_few_ldg: load_fn("smalltide_gemm_f32_rows_few_ldg"),
            gemm_f32_rows_wide: load_fn("smalltide_gemm_f32_rows_wide"),
            gemv_multi_f32_few: load_fn("smalltide_gemv_multi_f32_few"),
            gemv_multi_f32_few_kw: load_fn("smalltide_gemv_multi_f32_few_kw"),
            f32_to_bf16: load_fn("smalltide_f32_to_bf16"),
            attn_prefill_staged: load_fn("smalltide_attn_prefill_staged"),
            attn_prefill_staged_nv: load_fn("smalltide_attn_prefill_staged_nv"),
            moe_w13_nvf4: load_fn("smalltide_moe_w13_nvf4"),
            moe_w2_nvf4: load_fn("smalltide_moe_w2_nvf4"),
            f32_to_f16: load_fn("smalltide_f32_to_f16"),
            attn_prefill_wmma: load_fn("smalltide_attn_prefill_wmma"),
            attn_prefill_wmma_vt: load_fn("smalltide_attn_prefill_wmma_vt"),
            kv_v_tiles_f16: load_fn("smalltide_kv_v_tiles_f16"),
            kv_tiles_frag: load_fn("smalltide_kv_tiles_frag"),
            prefetch: load_fn("smalltide_prefetch"),
            attn_prefill_wmma_split: load_fn("smalltide_attn_prefill_wmma_split"),
            attn_prefill_wmma_reduce: load_fn("smalltide_attn_prefill_wmma_reduce"),
            gemm_fp8_rows_wmma: load_fn("smalltide_gemm_fp8_rows_wmma"),
            gemm_fp8_rows_wmma_x16: load_fn("smalltide_gemm_fp8_rows_wmma_x16"),
            gemm_fp8_rows_wmma_x16_m32: load_fn("smalltide_gemm_fp8_rows_wmma_x16_m32"),
            gemm_fp8_rows_wmma_x16_m64: load_fn("smalltide_gemm_fp8_rows_wmma_x16_m64"),
            gemm_fp8_rows_wmma_small: load_fn("smalltide_gemm_fp8_rows_wmma_small"),
            gemm_fp8_rows_wmma_n8: load_fn("smalltide_gemm_fp8_rows_wmma_n8"),
            gemv_fp8_rows: load_fn("smalltide_gemv_fp8_rows"),
            gemv_bf16_rows: load_fn("smalltide_gemv_bf16_rows"),
            gemm_bf16_rows_wmma_small: load_fn("smalltide_gemm_bf16_rows_wmma_small"),
            gemm_bf16_rows_wmma_m32: load_fn("smalltide_gemm_bf16_rows_wmma_m32"),
            gemm_bf16_rows_wmma_m64: load_fn("smalltide_gemm_bf16_rows_wmma_m64"),
            sconv_rewind: load_fn("smalltide_sconv_rewind"),
            argmax_rows: load_fn("smalltide_argmax_rows"),
            argmax_rows_part: load_fn("smalltide_argmax_rows_part"),
            argmax_rows_reduce: load_fn("smalltide_argmax_rows_reduce"),
            argmax_rows_reduce_max: load_fn("smalltide_argmax_rows_reduce_max"),
            logits_filter_rows: load_fn("smalltide_logits_filter_rows"),
            moe_group_rows3: load_fn("smalltide_moe_group_rows3"),
            router_topk8_group_rows: load_fn("smalltide_router_topk8_group_rows"),
            inkling2_router_doorbell_group_128: load_fn("smalltide_inkling2_router_doorbell_group_128"),
            inkling2_doorbell_wait_group_128: load_fn("smalltide_inkling2_doorbell_wait_group_128"),
            sconv_k4_rows_multi: load_fn("smalltide_sconv_k4_rows_multi"),
            moe_post_sconv_rows_multi: load_fn("smalltide_moe_post_sconv_rows_multi"),
            attn_prep_rows_multi: load_fn("smalltide_attn_prep_rows_multi"),
            attn_prefill_wmma_split_multi: load_fn("smalltide_attn_prefill_wmma_split_multi"),
            attn_prefill_wmma_reduce_multi: load_fn("smalltide_attn_prefill_wmma_reduce_multi"),
            moe_post_rows: load_fn("smalltide_moe_post_rows"),
            moe_post_sconv_rows: load_fn("smalltide_moe_post_sconv_rows"),
            gemv_multi: load_fn("smalltide_gemv_multi"),
            gemv_multi_rows: load_fn("smalltide_gemv_multi_rows"),
            gemv_multi_wmma: load_fn("smalltide_gemv_multi_wmma"),
            gemv_multi_wmma_n8: load_fn("smalltide_gemv_multi_wmma_n8"),
            gemv_multi_wmma_m32: load_fn("smalltide_gemv_multi_wmma_m32"),
            gemv_multi_wmma_m64: load_fn("smalltide_gemv_multi_wmma_m64"),
            gemv_multi_wmma_bf16: load_fn("smalltide_gemv_multi_wmma_bf16"),
            gemv_multi_wmma_bf16_m32: load_fn("smalltide_gemv_multi_wmma_bf16_m32"),
            gemv_multi_wmma_bf16_m64: load_fn("smalltide_gemv_multi_wmma_bf16_m64"),
            attn_prep_decode: load_fn("smalltide_attn_prep_decode"),
            attn_prep_rows: load_fn("smalltide_attn_prep_rows"),
            fused_mix_decode: load_fn("smalltide_fused_mix_decode"),
            mix_rows: load_fn("smalltide_mix_rows"),
            ctrl_prep_multi: load_fn("smalltide_ctrl_prep_multi"),
            ctrl_apply_norm_multi: load_fn("smalltide_ctrl_apply_norm_multi"),
            dspark_mix_rms: load_fn("smalltide_dspark_mix_rms"),
            dspark_head_norm_rope: load_fn("smalltide_dspark_head_norm_rope"),
            dspark_ctx_store: load_fn("smalltide_dspark_ctx_store"),
            dspark_attn: load_fn("smalltide_dspark_attn"),
            silu_mul: load_fn("smalltide_silu_mul"),
            dspark_z: load_fn("smalltide_dspark_z"),
            dspark_cell: load_fn("smalltide_dspark_cell"),
            dspark_logits_argmax: load_fn("smalltide_dspark_logits_argmax"),
            dspark_argmax_final: load_fn("smalltide_dspark_argmax_final"),
            dspark_argmax_final_margin: load_fn("smalltide_dspark_argmax_final_margin"),
            dspark_quant_fold_fp8: load_fn("smalltide_dspark_quant_fold_fp8"),
            dspark_logits_argmax_fp8: load_fn("smalltide_dspark_logits_argmax_fp8"),
            dspark_rnn_step: load_fn("smalltide_dspark_rnn_step"),
            dspark_ctx_store_fp8: load_fn("smalltide_dspark_ctx_store_fp8"),
            dspark_attn_fp8_split: load_fn("smalltide_dspark_attn_fp8_split"),
            dspark_attn_reduce: load_fn("smalltide_dspark_attn_reduce"),
            dspark_embed_prep: load_fn("smalltide_dspark_embed_prep"),
            add_rmsnorm_rows: load_fn("smalltide_add_rmsnorm_rows"),
            dspark_qk_norm_rope: load_fn("smalltide_dspark_qk_norm_rope"),
            dflash2_attn_fp8_split: load_fn("smalltide_dflash2_attn_fp8_split"),
            dflash2_conv_prepare: load_fn("smalltide_dflash2_conv_prepare"),
            dflash2_conv_finish_add_rmsnorm: load_fn("smalltide_dflash2_conv_finish_add_rmsnorm"),
            topk16_rows_part: load_fn("smalltide_topk16_rows_part"),
            topk16_rows_reduce: load_fn("smalltide_topk16_rows_reduce"),
            vit_gemm_bf16: load_fn("smalltide_vit_gemm_bf16"),
            vit_epilogue: load_fn("smalltide_vit_epilogue"),
            vit_ln: load_fn("smalltide_vit_ln"),
            vit_rope: load_fn("smalltide_vit_rope"),
            vit_rope_neox: load_fn("smalltide_vit_rope_neox"),
            vit_attn: load_fn("smalltide_vit_attn"),
            vit_attn_hd72: load_fn("smalltide_vit_attn_hd72"),
            vit_rms: load_fn("smalltide_vit_rms"),
            vit_rope_il: load_fn("smalltide_vit_rope_il"),
            vit_attn_hd128: load_fn("smalltide_vit_attn_hd128"),
            had_r_128_f32: load_fn("smalltide_had_r_128_f32"),
            exl3_4bpw_gemv_f32: load_fn("smalltide_exl3_4bpw_gemv_f32"),
            exl3_4bpw_reconstruct_f16: load_fn("smalltide_exl3_4bpw_reconstruct_f16"),
            exl3_bpw_gemv_f32: load_fn("smalltide_exl3_bpw_gemv_f32"),
            exl3_bpw_reconstruct_f16: load_fn("smalltide_exl3_bpw_reconstruct_f16"),
            exl3_moe_prep_x_indirect: load_fn("smalltide_exl3_moe_prep_x_indirect"),
            exl3_moe_gate_up_indirect: load_fn("smalltide_exl3_moe_gate_up_indirect"),
            exl3_moe_swiglu_prep_down_indirect: load_fn("smalltide_exl3_moe_swiglu_prep_down_indirect"),
            exl3_moe_down_indirect: load_fn("smalltide_exl3_moe_down_indirect"),
            exl3_moe_reduce_indirect: load_fn("smalltide_exl3_moe_reduce_indirect"),
            exl3_slab_pre_had_rows: load_fn("smalltide_exl3_slab_pre_had_rows"),
            exl3_slab_gemv_rows: load_fn("smalltide_exl3_slab_gemv_rows"),
            exl3_slab_swiglu_prep_down_rows: load_fn("smalltide_exl3_slab_swiglu_prep_down_rows"),
            exl3_slab_post_scatter_add_rows: load_fn("smalltide_exl3_slab_post_scatter_add_rows"),
            exl3_plan_verify_gpu: load_fn("smalltide_exl3_plan_verify_gpu"),
            exl3_verify_prep_x: load_fn("smalltide_exl3_verify_prep_x"),
            exl3_verify_gate_up: load_fn("smalltide_exl3_verify_gate_up"),
            exl3_verify_swiglu_prep_down: load_fn("smalltide_exl3_verify_swiglu_prep_down"),
            exl3_verify_down: load_fn("smalltide_exl3_verify_down"),
            exl3_verify_prep_x_f16: load_fn("smalltide_exl3_verify_prep_x_f16"),
            exl3_verify_gate_up_wmma: load_fn("smalltide_exl3_verify_gate_up_wmma"),
            exl3_verify_swiglu_prep_down_f16: load_fn("smalltide_exl3_verify_swiglu_prep_down_f16"),
            exl3_verify_down_wmma: load_fn("smalltide_exl3_verify_down_wmma"),
            exl3_verify_reduce: load_fn("smalltide_exl3_verify_reduce"),
            exl3_prefill_prep_x_f16: load_fn("smalltide_exl3_prefill_prep_x_f16"),
            exl3_prefill_gate_up_wmma: load_fn("smalltide_exl3_prefill_gate_up_wmma"),
            exl3_prefill_swiglu_prep_down_f16: load_fn("smalltide_exl3_prefill_swiglu_prep_down_f16"),
            exl3_prefill_down_wmma: load_fn("smalltide_exl3_prefill_down_wmma"),
            gather_rows_f32: load_fn("smalltide_gather_rows_f32"),
            glm5_mhc_expand_init_f32: load_fn("smalltide_glm5_mhc_expand_init_f32"),
            glm5_mhc_head_mean_f32: load_fn("smalltide_glm5_mhc_head_mean_f32"),
            glm5_mhc_weights_f32: load_fn("smalltide_glm5_mhc_weights_f32"),
            glm5_mhc_weights_sk_f32: load_fn("smalltide_glm5_mhc_weights_sk_f32"),
            glm5_mhc_mix_weights_sk_f32: load_fn("smalltide_glm5_mhc_mix_weights_sk_f32"),
            glm5_mhc_mix_weights_sk4_f32: load_fn("smalltide_glm5_mhc_mix_weights_sk4_f32"),
            glm5_mhc_weights_finish_f32: load_fn("smalltide_glm5_mhc_weights_finish_f32"),
            glm5_mhc_finish_collapse_rmsnorm_f32: load_fn("smalltide_glm5_mhc_finish_collapse_rmsnorm_f32"),
            glm5_mhc_collapse_f32: load_fn("smalltide_glm5_mhc_collapse_f32"),
            glm5_mhc_mix_f32: load_fn("smalltide_glm5_mhc_mix_f32"),
            glm5_add_scaled_rows_f32: load_fn("smalltide_glm5_add_scaled_rows_f32"),
            glm5_kda_conv1d_silu_f32: load_fn("smalltide_glm5_kda_conv1d_silu_f32"),
            glm5_kda_conv1d_qkv_silu_f32: load_fn("smalltide_glm5_kda_conv1d_qkv_silu_f32"),
            glm5_kda_capture_f32: load_fn("smalltide_glm5_kda_capture_f32"),
            glm5_dsa_capture_f32: load_fn("smalltide_glm5_dsa_capture_f32"),
            glm5_kda_forget_gate_f32: load_fn("smalltide_glm5_kda_forget_gate_f32"),
            glm5_kda_recurrent_f32: load_fn("smalltide_glm5_kda_recurrent_f32"),
            glm5_kda_recurrent_prefill_f32: load_fn("smalltide_glm5_kda_recurrent_prefill_f32"),
            glm5_kda_recurrent_chunk_f32: load_fn("smalltide_glm5_kda_recurrent_chunk_f32"),
            glm5_kda_gated_rmsnorm_f32: load_fn("smalltide_glm5_kda_gated_rmsnorm_f32"),
            glm5_layernorm_128_f32: load_fn("smalltide_glm5_layernorm_128_f32"),
            glm5_dsa_kpool_append_f32: load_fn("smalltide_glm5_dsa_kpool_append_f32"),
            glm5_dsa_kv_append_f32: load_fn("smalltide_glm5_dsa_kv_append_f32"),
            glm5_dsa_index_scores_f32: load_fn("smalltide_glm5_dsa_index_scores_f32"),
            glm5_dsa_select_topk_tokens_i32: load_fn("smalltide_glm5_dsa_select_topk_tokens_i32"),
            glm5_mla_absorb_q_f32: load_fn("smalltide_glm5_mla_absorb_q_f32"),
            glm5_mla_sparse_attn_f32: load_fn("smalltide_glm5_mla_sparse_attn_f32"),
            glm5_mla_sparse_attn_wmma_f32: load_fn("smalltide_glm5_mla_sparse_attn_wmma_f32"),
            glm5_mla_sparse_attn_wmma_splitk_f32: load_fn("smalltide_glm5_mla_sparse_attn_wmma_splitk_f32"),
            glm5_mla_splitk_reduce_f32: load_fn("smalltide_glm5_mla_splitk_reduce_f32"),
            glm5_mla_expand_o_f32: load_fn("smalltide_glm5_mla_expand_o_f32"),
            glm5_swiglu_clamp_f32: load_fn("smalltide_glm5_swiglu_clamp_f32"),
            glm5_router_noaux_tc_f32: load_fn("smalltide_glm5_router_noaux_tc_f32"),
            glm5_kda_conv1d_qkv_silu_multi_f32: load_fn("smalltide_glm5_kda_conv1d_qkv_silu_multi_f32"),
            glm5_kda_recurrent_multi_f32: load_fn("smalltide_glm5_kda_recurrent_multi_f32"),
            glm5_dsa_kv_append_paged_f32: load_fn("smalltide_glm5_dsa_kv_append_paged_f32"),
            glm5_dsa_kpool_append_paged_f32: load_fn("smalltide_glm5_dsa_kpool_append_paged_f32"),
            glm5_dsa_index_scores_paged_f32: load_fn("smalltide_glm5_dsa_index_scores_paged_f32"),
            glm5_dsa_select_topk_tokens_paged_i32: load_fn("smalltide_glm5_dsa_select_topk_tokens_paged_i32"),
            qwen4_rmsnorm_1plus_f32: load_fn("smalltide_qwen4_rmsnorm_1plus_f32"),
            qwen4_repeat_hc_f32: load_fn("smalltide_qwen4_repeat_hc_f32"),
            qwen4_scale_silu_f32: load_fn("smalltide_qwen4_scale_silu_f32"),
            qwen4_hc_mix_reduce_f32: load_fn("smalltide_qwen4_hc_mix_reduce_f32"),
            qwen4_hc_inject_f32: load_fn("smalltide_qwen4_hc_inject_f32"),
            qwen4_ple_gate_f32: load_fn("smalltide_qwen4_ple_gate_f32"),
            qwen4_ple_conv_add_f32: load_fn("smalltide_qwen4_ple_conv_add_f32"),
            qwen4_gdn_conv1d_silu_f32: load_fn("smalltide_qwen4_gdn_conv1d_silu_f32"),
            qwen4_gdn_gate_f32: load_fn("smalltide_qwen4_gdn_gate_f32"),
            qwen4_gdn_recurrent_f32: load_fn("smalltide_qwen4_gdn_recurrent_f32"),
            qwen4_rmsnorm_gated_f32: load_fn("smalltide_qwen4_rmsnorm_gated_f32"),
            qwen4_qsa_prep_f32: load_fn("smalltide_qwen4_qsa_prep_f32"),
            qwen4_qsa_indexer_q_f32: load_fn("smalltide_qwen4_qsa_indexer_q_f32"),
            qwen4_qsa_indexer_k_f32: load_fn("smalltide_qwen4_qsa_indexer_k_f32"),
            qwen4_qsa_indexer_score_f32: load_fn("smalltide_qwen4_qsa_indexer_score_f32"),
            qwen4_qsa_topk_groups_f32: load_fn("smalltide_qwen4_qsa_topk_groups_f32"),
            qwen4_qsa_attn_split_f32: load_fn("smalltide_qwen4_qsa_attn_split_f32"),
            qwen4_qsa_attn_reduce_f32: load_fn("smalltide_qwen4_qsa_attn_reduce_f32"),
            qwen4_qsa_attn_probs_f32: load_fn("smalltide_qwen4_qsa_attn_probs_f32"),
            qwen4_qsa_query_vjp_f32: load_fn("smalltide_qwen4_qsa_query_vjp_f32"),
            qwen4_router_softmax_topk8_f32: load_fn("smalltide_qwen4_router_softmax_topk8_f32"),
            qwen4_moe_group_rows_256: load_fn("smalltide_qwen4_moe_group_rows_256"),
            qwen4_shared_gate_add_f32: load_fn("smalltide_qwen4_shared_gate_add_f32"),
            qwen4_moe_group_prefill_256: load_fn("smalltide_qwen4_moe_group_prefill_256"),
            qwen4_hc_up_mix_reduce_fp8_f32: load_fn("smalltide_qwen4_hc_up_mix_reduce_fp8_f32"),
            qwen4_qsa_attn_prefill_wmma: load_fn("smalltide_qwen4_qsa_attn_prefill_wmma"),
            qwen4_gdn_chunk_wy_f32: load_fn("smalltide_qwen4_gdn_chunk_wy_f32"),
            qwen4_gdn_chunk_recur_f32: load_fn("smalltide_qwen4_gdn_chunk_recur_f32"),
            qwen4_gdn_conv1d_silu_prefill_f32: load_fn("smalltide_qwen4_gdn_conv1d_silu_prefill_f32"),
            qwen4_hc_down_inj_fp8_f32: load_fn("smalltide_qwen4_hc_down_inj_fp8_f32"),
            qwen4_hc_inject_moe_f32: load_fn("smalltide_qwen4_hc_inject_moe_f32"),
            qwen4_router_topk8_group_256: load_fn("smalltide_qwen4_router_topk8_group_256"),
            vec_copy_batch_f32: load_fn("smalltide_vec_copy_batch_f32"),
            qwen4_gdn_recurrent_rollback_batch_f32: load_fn("smalltide_qwen4_gdn_recurrent_rollback_batch_f32"),
            gemv_multi_wmma_n8_nw4: load_fn("smalltide_gemv_multi_wmma_n8_nw4"),
            gemv_multi_wmma_n8_relu2: load_fn("smalltide_gemv_multi_wmma_n8_relu2"),
            gemv_multi_wmma_n8_nw4_relu2: load_fn("smalltide_gemv_multi_wmma_n8_nw4_relu2"),
            gemv_multi_wmma_n16_nw4: load_fn("smalltide_gemv_multi_wmma_n16_nw4"),
            gemv_multi_wmma_n16_nw4_relu2: load_fn("smalltide_gemv_multi_wmma_n16_nw4_relu2"),
            gemv_multi_wmma_n16_nw2: load_fn("smalltide_gemv_multi_wmma_n16_nw2"),
            gemv_multi_wmma_n16_nw2_relu2: load_fn("smalltide_gemv_multi_wmma_n16_nw2_relu2"),
            gemv_multi_wmma_n16_sk: load_fn("smalltide_gemv_multi_wmma_n16_sk"),
            gemv_multi_wmma_n16_sk_relu2: load_fn("smalltide_gemv_multi_wmma_n16_sk_relu2"),
            gemv_multi_wmma_n16_sk_relu2_idx: load_fn("smalltide_gemv_multi_wmma_n16_sk_relu2_idx"),
            gemv_fp8_w2_sparse_r1: load_fn("smalltide_gemv_fp8_w2_sparse_r1"),
            gemv_fp8_w2_sparse_r4: load_fn("smalltide_gemv_fp8_w2_sparse_r4"),
            gemv_fp8_w2_sparse_r8: load_fn("smalltide_gemv_fp8_w2_sparse_r8"),
            gemv_multi_wmma_n32_nw2: load_fn("smalltide_gemv_multi_wmma_n32_nw2"),
            gemv_multi_wmma_n32_nw2_relu2: load_fn("smalltide_gemv_multi_wmma_n32_nw2_relu2"),
            gemv_multi_wmma_n32_nw1: load_fn("smalltide_gemv_multi_wmma_n32_nw1"),
            gemv_multi_wmma_n32_nw1_relu2: load_fn("smalltide_gemv_multi_wmma_n32_nw1_relu2"),
            gemv_fp8_swiglu_xstream_kw: load_fn("smalltide_gemv_fp8_swiglu_xstream_kw"),
            qwen4_gdn_conv1d_silu_gate_f32: load_fn("smalltide_qwen4_gdn_conv1d_silu_gate_f32"),
            qwen4_lmhead_argmax_f32: load_fn("smalltide_qwen4_lmhead_argmax_f32"),
            qwen4_argmax_reduce_f32: load_fn("smalltide_qwen4_argmax_reduce_f32"),
            qwen4_route_publish_f32: load_fn("smalltide_qwen4_route_publish_f32"),
            qwen4_token_publish_f32: load_fn("smalltide_qwen4_token_publish_f32"),
            qwen4_doorbell_publish_f32: load_fn("smalltide_qwen4_doorbell_publish_f32"),
            qwen4_router_doorbell_group_256: load_fn("smalltide_qwen4_router_doorbell_group_256"),
            qwen4_doorbell_wait_scatter_f32: load_fn("smalltide_qwen4_doorbell_wait_scatter_f32"),
            tsuki_logits_logp_ent_top64_f32: load_fn("smalltide_tsuki_logits_logp_ent_top64_f32"),
            tsuki_gemm_ab_f32: load_fn("smalltide_tsuki_gemm_ab_f32"),
            tsuki_gemm_atb_add_f32: load_fn("smalltide_tsuki_gemm_atb_add_f32"),
            tsuki_gemm_abt_scale_add_f32: load_fn("smalltide_tsuki_gemm_abt_scale_add_f32"),
            tsuki_bf16_to_f32: load_fn("smalltide_tsuki_bf16_to_f32"),
            tsuki_fp8_to_f32: load_fn("smalltide_tsuki_fp8_to_f32"),
            tsuki_elem_prep_f32: load_fn("smalltide_tsuki_elem_prep_f32"),
            tsuki_moe_router_dy_f32: load_fn("smalltide_tsuki_moe_router_dy_f32"),
            tsuki_router_fixed8_rows: load_fn("smalltide_tsuki_router_fixed8_rows"),
            tsuki_moe_vjp_w13_fwd: load_fn("smalltide_tsuki_moe_vjp_w13_fwd"),
            tsuki_moe_vjp_w2t: load_fn("smalltide_tsuki_moe_vjp_w2t"),
            tsuki_moe_vjp_w13t: load_fn("smalltide_tsuki_moe_vjp_w13t"),
            tsuki_moe_vjp_finish: load_fn("smalltide_tsuki_moe_vjp_finish"),
            tsuki_rmsnorm_vjp_f32: load_fn("smalltide_tsuki_rmsnorm_vjp_f32"),
            inkling2_query_vjp_f32: load_fn("smalltide_inkling2_query_vjp_f32"),
            tsuki_mix_ptrs_fwd_f32: load_fn("smalltide_tsuki_mix_ptrs_fwd_f32"),
            tsuki_mix_ptrs_vjp_f32: load_fn("smalltide_tsuki_mix_ptrs_vjp_f32"),
            tsuki_axpy_f32: load_fn("smalltide_tsuki_axpy_f32"),
            nemochonk_wide_read_rmsnorm_f32: load_fn("smalltide_nemochonk_wide_read_rmsnorm_f32"),
            nemochonk_wide_read_dual_rmsnorm_f32: load_fn("smalltide_nemochonk_wide_read_dual_rmsnorm_f32"),
            nemochonk_wide_write_f32: load_fn("smalltide_nemochonk_wide_write_f32"),
            nemochonk_wide_write_read_rmsnorm_f32: load_fn("smalltide_nemochonk_wide_write_read_rmsnorm_f32"),
            nemochonk_wide_write_read_dual_rmsnorm_f32: load_fn("smalltide_nemochonk_wide_write_read_dual_rmsnorm_f32"),
            nemochonk_clamped_relu2_f32: load_fn("smalltide_nemochonk_clamped_relu2_f32"),
            nemochonk_gdp_recurrent_f32: load_fn("smalltide_nemochonk_gdp_recurrent_f32"),
            nemochonk_gdp_prefill_f32: load_fn("smalltide_nemochonk_gdp_prefill_f32"),
            nemochonk_gdp_chunk_wy_f32: load_fn("smalltide_nemochonk_gdp_chunk_wy_f32"),
            nemochonk_gdp_chunk_recur_f32: load_fn("smalltide_nemochonk_gdp_chunk_recur_f32"),
            nemochonk_gdp_recurrent_rollback_batch_f32: load_fn("smalltide_nemochonk_gdp_recurrent_rollback_batch_f32"),
            nemochonk_gdp_rmsnorm_gated_f32: load_fn("smalltide_nemochonk_gdp_rmsnorm_gated_f32"),
            nemochonk_layernorm_warp_f32: load_fn("smalltide_nemochonk_layernorm_warp_f32"),
            nemochonk_layernorm_f32: load_fn("smalltide_nemochonk_layernorm_f32"),
            nemochonk_dsa_kv_store_f32: load_fn("smalltide_nemochonk_dsa_kv_store_f32"),
            nemochonk_dsa_indexer_score_f32: load_fn("smalltide_nemochonk_dsa_indexer_score_f32"),
            nemochonk_dsa_indexer_score_mma_f32: load_fn("smalltide_nemochonk_dsa_indexer_score_mma_f32"),
            nemochonk_dsa_indexer_topk_f32: load_fn("smalltide_nemochonk_dsa_indexer_topk_f32"),
            nemochonk_dsa_indexer_topk_1024_f32: load_fn("smalltide_nemochonk_dsa_indexer_topk_1024_f32"),
            nemochonk_dsa_mqa_attn_wmma_f32: load_fn("smalltide_nemochonk_dsa_mqa_attn_wmma_f32"),
            nemochonk_dsa_mqa_attn_reduce_f32: load_fn("smalltide_nemochonk_dsa_mqa_attn_reduce_f32"),
            nemochonk_router_topk10_f32: load_fn("smalltide_nemochonk_router_topk10_f32"),
            nemochonk_plan_rescue: load_fn("smalltide_nemochonk_plan_rescue"),
            nemochonk_stage_rescue: load_fn("smalltide_nemochonk_stage_rescue"),
            nemochonk_doorbell_publish_f32: load_fn("smalltide_nemochonk_doorbell_publish_f32"),
            nemochonk_doorbell_wait_scatter_f32: load_fn("smalltide_nemochonk_doorbell_wait_scatter_f32"),
            nemochonk_moe_group_512: load_fn("smalltide_nemochonk_moe_group_512"),
            nemochonk_moe_group_512_p32: load_fn("smalltide_nemochonk_moe_group_512_p32"),
            nemochonk_moe_group_512_p64: load_fn("smalltide_nemochonk_moe_group_512_p64"),
            nemochonk_moe_group_512_p64_mxf8: load_fn("smalltide_nemochonk_moe_group_512_p64_mxf8"),
            nemochonk_router_topk10_group_512_f32: load_fn("smalltide_nemochonk_router_topk10_group_512_f32"),
            nemochonk_moe_w1_mxfp4_grouped: load_fn("smalltide_nemochonk_moe_w1_mxfp4_grouped"),
            nemochonk_moe_w1_mxfp4_grouped_bm: load_fn("smalltide_nemochonk_moe_w1_mxfp4_grouped_bm"),
            nemochonk_moe_w1_mxfp4_p32: load_fn("smalltide_nemochonk_moe_w1_mxfp4_p32"),
            nemochonk_moe_w1_mxfp4_p64: load_fn("smalltide_nemochonk_moe_w1_mxfp4_p64"),
            nemochonk_moe_w1_mxfp4_p64_mxf8: load_fn("smalltide_nemochonk_moe_w1_mxfp4_p64_mxf8"),
            nemochonk_moe_w2_mxfp4_grouped: load_fn("smalltide_nemochonk_moe_w2_mxfp4_grouped"),
            nemochonk_moe_w2_mxfp4_grouped_bm: load_fn("smalltide_nemochonk_moe_w2_mxfp4_grouped_bm"),
            nemochonk_moe_w2_mxfp4_prefill: load_fn("smalltide_nemochonk_moe_w2_mxfp4_prefill"),
            nemochonk_moe_w2_mxfp4_p32: load_fn("smalltide_nemochonk_moe_w2_mxfp4_p32"),
            nemochonk_moe_w2_mxfp4_p64: load_fn("smalltide_nemochonk_moe_w2_mxfp4_p64"),
            nemochonk_moe_w2_mxfp4_p64_mxf8: load_fn("smalltide_nemochonk_moe_w2_mxfp4_p64_mxf8"),
            nemochonk_moe_reduce_norm_f32: load_fn("smalltide_nemochonk_moe_reduce_norm_f32"),
            nemochonk_mtp_input_norm_cat_f32: load_fn("smalltide_nemochonk_mtp_input_norm_cat_f32"),
            nemochonk_embed_from_dev_id_bf16: load_fn("smalltide_nemochonk_embed_from_dev_id_bf16"),
            nemochonk_sample_filtered_topp_minp: load_fn("smalltide_nemochonk_sample_filtered_topp_minp"),
        };

        // The streaming GEMV sizes its shared memory to the rows it serves (up to 96 KB; the
        // default limit for dynamic shared memory is 48 KB).
        let mut xstream_ok = false;
        if let (Some(f), Some(set)) = (kernels.gemv_multi_bf16_xstream, rt.cu_func_set_attribute) {
            const CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
            xstream_ok = unsafe { set(f, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, 96 * 1024) } == 0;
        }
        if !xstream_ok {
            kernels.gemv_multi_bf16_xstream = None;
        }
        // The staged GEMMs take all the shared memory a block can have (tiles are sized to it).
        let staged_shared = (summary.max_shared_optin.max(0) as usize).min(GEMM_STAGED_SHARED_MAX);
        for k in [&mut kernels.gemm_bf16_staged, &mut kernels.gemm_fp8_staged, &mut kernels.gemm_fp8_e4m3_staged, &mut kernels.gemm_fp8_e4m3_nt_staged] {
            let ok = match (*k, rt.cu_func_set_attribute) {
                (Some(f), Some(set)) if staged_shared >= 64 * 1024 => (unsafe { set(f, 8, staged_shared as i32) }) == 0,
                _ => false,
            };
            if !ok {
                *k = None;
            }
        }
        // Avoid setting `MAX_DYNAMIC_SHARED_SIZE_BYTES = 96 KB` on kernels that only use <= 48 KB
        // (`gemv_multi_bf16_xstream_f32` <= 8 KB, `gemm_f32_rows_few` <= 48 KB, `gemv_multi_f32_few` <= 48 KB),
        // because on Blackwell (sm_120) opting a kernel into >48 KB dynamic shared memory triggers a ~45-55 us
        // SM L1/SMEM carveout flush on the subsequent non-optin kernel!
        for k in [&mut kernels.gemv_multi_bf16_hstream, &mut kernels.gemv_multi_bf16_hstream_sk] {
            let ok = match (*k, rt.cu_func_set_attribute) {
                (Some(f), Some(set)) => (unsafe { set(f, 8, 96 * 1024) }) == 0,
                _ => false,
            };
            if !ok {
                *k = None;
            }
        }
        // Staged prefill attention uses 34,816 B static + 33,280 B dynamic shared memory (66.5 KB total),
        // which fits inside the 99+ KB opt-in limit on Ampere (sm_80/86), Ada (sm_89), Hopper (sm_90),
        // and Blackwell (sm_120).
        for k in [&mut kernels.attn_prefill_staged, &mut kernels.attn_prefill_staged_nv] {
            let ok = match (*k, rt.cu_func_set_attribute) {
                (Some(f), Some(set)) => (unsafe { set(f, 8, ATTN_STAGED_DYN_SHARED as i32) }) == 0,
                _ => false,
            };
            if !ok {
                *k = None;
            }
        }
        // Native Blackwell NVFP4 MoE kernels use 70,656 B (`NVF4_SMEM_BYTES`) of dynamic shared memory.
        for k in [&mut kernels.moe_w13_nvf4, &mut kernels.moe_w2_nvf4] {
            let ok = match (*k, rt.cu_func_set_attribute) {
                (Some(f), Some(set)) => (unsafe { set(f, 8, NVF4_SMEM_BYTES as i32) }) == 0,
                _ => false,
            };
            if !ok {
                *k = None;
            }
        }
        #[cfg_attr(not(windows), allow(unused_variables))]
        let total_vram_bytes = summary.total_vram_bytes;
        // Opt-in (`SMALLTIDE_MOE_NATIVE=1`): native sm_120a FP4xFP4 MoE quantizes prefill
        // activations to 4-bit E2M1, whereas the official Inkling-2 reference and ROCm/HIP keep
        // FP16/FP32 activations (default off for reference parity and long-context stability).
        let moe_native_on = kernels.nvfp4_quant_rows.is_some()
            && kernels.moe_w13_nvf4.is_some()
            && kernels.moe_w2_nvf4.is_some()
            && env_cached("SMALLTIDE_MOE_NATIVE").map_or(false, |v| v.trim() == "1");
        Ok(Self {
            rt,
            device,
            ctx,
            summary,
            module,
            kernels,
            next_id: AtomicU64::new(1),
            launch_epoch: AtomicU64::new(0),
            stat_launches: AtomicU64::new(0),
            stat_launch_total: AtomicU64::new(0),
            stat_launch_ns: AtomicU64::new(0),
            small_rows_split_warps: AtomicU64::new(0),
            stat_syncs: AtomicU64::new(0),
            stat_sync_ns: AtomicU64::new(0),
            seg_kernels: env_cached("SMALLTIDE_SEGTIME_KERNELS").is_some(),
            has_seg_timer: std::sync::atomic::AtomicBool::new(false),
            has_kernel_timer: std::sync::atomic::AtomicBool::new(false),
            seg_timer: Mutex::new(None),
            kernel_timer: Mutex::new(None),
            dev_bufs: Mutex::new(HashMap::new()),
            pinned_bufs: Mutex::new(HashMap::new()),
            streams: Mutex::new(HashMap::new()),
            events: Mutex::new(HashMap::new()),
            graphs: Mutex::new(HashMap::new()),
            vmm_handles: Mutex::new(HashMap::new()),
            gemm_x16: Mutex::new(None),
            gdn_wy_scratch: Mutex::new(None),
            mla_splitk: Mutex::new(None),
            rel16: Mutex::new(HashMap::new()),
            prefetch_on: env_cached("SMALLTIDE_CUDA_GRAPH").map_or(true, |v| v.trim() != "0") && env_cached("SMALLTIDE_PREFETCH").map_or(false, |v| v.trim() == "1"),
            prefetch_sink: Mutex::new(None),
            moe_native_on: std::sync::atomic::AtomicBool::new(moe_native_on),
            moe_native: Mutex::new(None),
            auto_graph_on: env_cached("SMALLTIDE_CUDA_GRAPH").map_or(true, |v| v.trim() != "0"),
            auto_graph: Mutex::new(AutoGraph::default()),
            flush_every: env_cached("SMALLTIDE_CUDA_FLUSH").and_then(|v| v.trim().parse().ok()).unwrap_or(if cfg!(windows) { 16 } else { 0 }),
            d2h_bounce: Mutex::new(None),
            #[cfg(windows)]
            wddm: {
                let a = crate::wddm::Adapter::open_nvidia(total_vram_bytes);
                if let Some(a) = &a {
                    if let Some(i) = a.local_info() {
                        let _ = a.reserve_local(i.available_for_reservation);
                    }
                }
                a
            },
        })
    }

    #[inline]
    pub fn bind(&self) {
        thread_local! {
            static CUR_CTX: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
        }
        let target = self.ctx as usize;
        if CUR_CTX.with(|c| c.get()) != target {
            unsafe {
                if (self.rt.cu_ctx_set_current)(self.ctx) == 0 {
                    CUR_CTX.with(|c| c.set(target));
                }
            }
        }
    }

    pub fn launch_epoch(&self) -> u64 {
        self.launch_epoch.load(Ordering::Relaxed)
    }

    /// True when this CUDA device shares unified system memory with the host CPU (e.g. NVIDIA GB10 / DGX Spark).
    #[allow(dead_code)]
    fn is_unified_memory(&self) -> bool {
        self.summary.is_integrated
            || self.summary.arch_name == "sm_121"
            || self.summary.name.to_ascii_lowercase().contains("gb10")
    }

    /// On Linux unified-memory GPUs (e.g. GB10 / DGX Spark), `cuMemGetInfo` only counts `MemFree`
    /// and excludes reclaimable Linux page cache (`buff/cache`), which can drop below 17 GiB right
    /// after reading checkpoint files even with 80+ GiB reclaimable — causing `EXPERT_VRAM_MB=0`
    /// with multi-lane KV allocations (`LANES=8`) to fall out of 100%-resident mode.
    /// Incorporate `/proc/meminfo`'s `MemAvailable` so auto-sizing reflects actual reclaimable memory.
    fn effective_free_vram(&self, cu_free: usize, total: usize) -> usize {
        #[cfg(target_os = "linux")]
        {
            if self.is_unified_memory() {
                if let Ok(txt) = std::fs::read_to_string("/proc/meminfo") {
                    return adjust_unified_free_vram(cu_free, total, parse_proc_meminfo_available(&txt), true);
                }
            }
        }
        let _ = total;
        cu_free
    }

    pub fn resident_vram_info(&self) -> Option<(u64, u64)> {
        #[cfg(windows)]
        if let Some(a) = self.wddm.as_ref() {
            if let Some(i) = a.local_info() {
                let reservation = i.current_reservation.max(i.available_for_reservation);
                if env_cached("SMALLTIDE_RESIDENT_CAP").as_deref() == Some("reservation") {
                    return Some((i.current_usage, reservation));
                }
                let resident = match a.adapter_resident_bytes() {
                    Some(all) => {
                        let others = all.saturating_sub(i.current_usage);
                        (a.dedicated_bytes as u64).saturating_sub(others).min(i.budget)
                    }
                    None => i.budget.min(a.dedicated_bytes as u64),
                };
                return Some((i.current_usage, resident));
            }
        }
        self.bind();
        let (mut free, mut total) = (0usize, 0usize);
        if unsafe { (self.rt.cu_mem_get_info)(&mut free, &mut total) } == 0 {
            let eff_free = self.effective_free_vram(free, total);
            Some((total.saturating_sub(eff_free) as u64, total as u64))
        } else {
            None
        }
    }

    pub fn set_touch_on_alloc(&self, _v: bool) {}

    /// Fixes the split-K warps per block of the FP8 projection kernels at up to 8 rows
    /// (`gemv_multi_wmma`, `gemm_fp8_rows_wmma_small`); 0 restores the choice by matrix size.
    /// The GLM-5 engine sets 8: measured cold on an RTX PRO 6000 at 4 rows, its 100 MB Q/K/V
    /// projection took 73 us (4 warps: 89, 2: 94) and its 634 MB lm_head 435 us (567, 631).
    pub fn set_small_rows_split_warps(&self, warps: u32) {
        self.small_rows_split_warps.store(warps as u64, Ordering::Relaxed);
    }

    pub fn take_host_stats(&self) -> (u64, f64, u64, f64) {
        (
            self.stat_launches.swap(0, Ordering::Relaxed),
            self.stat_launch_ns.swap(0, Ordering::Relaxed) as f64 * 1e-6,
            self.stat_syncs.swap(0, Ordering::Relaxed),
            self.stat_sync_ns.swap(0, Ordering::Relaxed) as f64 * 1e-6,
        )
    }

    pub fn set_segment_timing(&self, on: bool) -> Result<()> {
        self.flush_all_streams()?;
        self.bind();
        let mut g = self.seg_timer.lock().unwrap();
        if on && g.is_none() {
            let mut events = Vec::with_capacity(4096);
            for _ in 0..4096 {
                let mut e: CuEvent = std::ptr::null_mut();
                check_cu(unsafe { (self.rt.cu_event_create)(&mut e, 0) }, "cuEventCreate(seg)")?;
                events.push(e);
            }
            *g = Some(SegTimer { events, marks: Vec::new(), totals: HashMap::new() });
            self.has_seg_timer.store(true, Ordering::Release);
        } else if !on {
            self.has_seg_timer.store(false, Ordering::Release);
            if let Some(t) = g.take() {
                for e in t.events {
                    unsafe { let _ = (self.rt.cu_event_destroy)(e); }
                }
            }
        }
        Ok(())
    }

    fn flush_segments(&self, t: &mut SegTimer) {
        let n = t.marks.len();
        if n >= 2 {
            unsafe { let _ = (self.rt.cu_event_synchronize)(t.events[n - 1]); }
            for i in 0..n - 1 {
                let mut ms = 0.0f32;
                unsafe { let _ = (self.rt.cu_event_elapsed_time)(&mut ms, t.events[i], t.events[i + 1]); }
                let e = t.totals.entry(t.marks[i]).or_insert((0, 0.0));
                e.0 += 1;
                e.1 += ms as f64;
            }
        }
        if n > 0 {
            let last = t.marks[n - 1];
            t.events.swap(0, n - 1);
            t.marks.clear();
            t.marks.push(last);
        }
    }

    pub fn take_segment_times(&self) -> Vec<(&'static str, u64, f64)> {
        self.bind();
        let mut g = self.seg_timer.lock().unwrap();
        let Some(t) = g.as_mut() else { return Vec::new() };
        self.flush_segments(t);
        t.marks.clear();
        let mut v: Vec<_> = t.totals.drain().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    pub fn set_kernel_timing(&self, on: bool) -> Result<()> {
        self.flush_all_streams()?;
        self.bind();
        let mut g = self.kernel_timer.lock().unwrap();
        if on && g.is_none() {
            let mut events = Vec::with_capacity(8192);
            for _ in 0..8192 {
                let mut e: CuEvent = std::ptr::null_mut();
                check_cu(unsafe { (self.rt.cu_event_create)(&mut e, 0) }, "cuEventCreate(kt)")?;
                events.push(e);
            }
            *g = Some(KernelTimer { events, cursor: 0, pending: Vec::new(), totals: HashMap::new() });
            self.has_kernel_timer.store(true, Ordering::Release);
        } else if !on {
            self.has_kernel_timer.store(false, Ordering::Release);
            if let Some(t) = g.take() {
                for e in t.events {
                    unsafe { let _ = (self.rt.cu_event_destroy)(e); }
                }
            }
        }
        Ok(())
    }

    fn flush_kernel_timer(&self, t: &mut KernelTimer) {
        if let Some(&(_, last)) = t.pending.last() {
            unsafe { let _ = (self.rt.cu_event_synchronize)(t.events[last + 1]); }
        }
        for (name, i) in t.pending.drain(..) {
            let mut ms = 0.0f32;
            unsafe { let _ = (self.rt.cu_event_elapsed_time)(&mut ms, t.events[i], t.events[i + 1]); }
            let e = t.totals.entry(name).or_insert((0, 0.0));
            e.0 += 1;
            e.1 += ms as f64;
        }
        t.cursor = 0;
    }

    pub fn take_kernel_times(&self) -> Vec<(&'static str, u64, f64)> {
        self.bind();
        let mut g = self.kernel_timer.lock().unwrap();
        let Some(t) = g.as_mut() else { return Vec::new() };
        self.flush_kernel_timer(t);
        let mut v: Vec<_> = t.totals.drain().map(|(k, (n, ms))| (k, n, ms)).collect();
        v.sort_by(|a, b| b.2.total_cmp(&a.2));
        v
    }

    pub fn has_compiled_kernels(&self) -> bool {
        self.module.is_some()
    }

    pub fn probe_noop(&self) -> Result<()> {
        let s = self.create_stream(QueueKind::Compute)?;
        let mut null_ptr: CuDevicePtr = 0;
        let mut args = [arg(&mut null_ptr)];
        let r = self
            .launch(self.kernels.noop, (1, 1, 1), 32, &mut args, s, "smalltide_noop")
            .and_then(|_| self.sync_stream(s));
        let _ = self.destroy_stream(s);
        r
    }

    fn alloc_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    /// Live device buffers allocated at or after `mark` (see `ComputeBackend::alloc_mark`), used to
    /// sweep what a hosted job left behind. Host-mapped views are not included.
    pub fn device_bufs_since(&self, mark: u64) -> Vec<DeviceBuf> {
        // The backend's own lazily grown scratch is never the caller's to free. Any new internal
        // device-buffer cache must be listed here too.
        let mut own: std::collections::HashSet<u64> = std::collections::HashSet::new();
        for b in [
            *self.gemm_x16.lock().unwrap(),
            *self.gdn_wy_scratch.lock().unwrap(),
            *self.prefetch_sink.lock().unwrap(),
        ]
        .into_iter()
        .flatten()
        {
            own.insert(b.id);
        }
        if let Some((a, b)) = *self.mla_splitk.lock().unwrap() {
            own.insert(a.id);
            own.insert(b.id);
        }
        for b in self.rel16.lock().unwrap().values() {
            own.insert(b.id);
        }
        if let Some(n) = self.moe_native.lock().unwrap().as_ref() {
            for b in [n.xq, n.xs, n.xo, n.mq, n.ms, n.mo] {
                own.insert(b.id);
            }
        }
        let g = self.dev_bufs.lock().unwrap();
        let mut v: Vec<DeviceBuf> = g
            .iter()
            .filter(|(id, e)| **id >= mark && !e.host_mapped_view && !own.contains(*id))
            .map(|(id, e)| DeviceBuf { id: *id, offset_bytes: 0, size_bytes: e.size })
            .collect();
        v.sort_by_key(|b| b.id);
        v
    }

    fn dev_ptr(&self, buf: DeviceBuf) -> Result<CuDevicePtr> {
        let g = self.dev_bufs.lock().unwrap();
        let e = g.get(&buf.id).ok_or_else(|| SmallTideError::Backend {
            backend: "cuda",
            message: format!("invalid DeviceBuf id {}", buf.id),
        })?;
        Ok(e.ptr + buf.offset_bytes as u64)
    }

    fn opt_dev_ptr(&self, buf: Option<DeviceBuf>) -> Result<CuDevicePtr> {
        match buf {
            Some(b) => self.dev_ptr(b),
            None => Ok(0),
        }
    }

    fn pinned_ptr(&self, buf: PinnedBuf) -> Result<(*mut u8, usize)> {
        let g = self.pinned_bufs.lock().unwrap();
        let e = g.get(&buf.id).ok_or_else(|| SmallTideError::Backend {
            backend: "cuda",
            message: format!("invalid PinnedBuf id {}", buf.id),
        })?;
        Ok((e.ptr, e.size))
    }

    /// The stream's handle for anything but a kernel launch: the launches collected for it are
    /// issued first, so the caller's operation lands after them.
    fn raw_stream(&self, s: Stream) -> Result<CuStream> {
        self.flush_stream_id(s.0)?;
        self.raw_stream_nf(s)
    }

    fn raw_stream_nf(&self, s: Stream) -> Result<CuStream> {
        if s.0 == 0 {
            return Ok(std::ptr::null_mut());
        }
        let g = self.streams.lock().unwrap();
        g.get(&s.0).map(|e| e.0).ok_or_else(|| SmallTideError::Backend {
            backend: "cuda",
            message: format!("invalid Stream id {}", s.0),
        })
    }

    fn raw_event(&self, ev: Event) -> Result<CuEvent> {
        let g = self.events.lock().unwrap();
        g.get(&ev.0).map(|e| e.0).ok_or_else(|| SmallTideError::Backend {
            backend: "cuda",
            message: format!("invalid Event id {}", ev.0),
        })
    }

    fn launch(
        &self,
        func: Option<CuFunction>,
        grid: (u32, u32, u32),
        block_x: u32,
        args: &mut [*mut c_void],
        stream: Stream,
        name: &'static str,
    ) -> Result<()> {
        self.launch_shared(func, grid, block_x, 0, args, stream, name)
    }

    /// `launch` with `shared_bytes` of dynamic shared memory per block.
    #[allow(clippy::too_many_arguments)]
    fn launch_shared(
        &self,
        func: Option<CuFunction>,
        grid: (u32, u32, u32),
        block_x: u32,
        shared_bytes: u32,
        args: &mut [*mut c_void],
        stream: Stream,
        name: &'static str,
    ) -> Result<()> {
        let f = func.ok_or_else(|| {
            SmallTideError::Unsupported(format!(
                "CUDA kernel {name} is not compiled (install CUDA Toolkit 12.8+ and rebuild with nvcc for sm_120)"
            ))
        })?;
        // Dev: `SMALLTIDE_SKIP=name,name` drops those kernels (wrong results; the step's time without
        // them is their cost).
        {
            static SKIP: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
            let skip = SKIP.get_or_init(|| env_cached("SMALLTIDE_SKIP").map(|v| v.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()).unwrap_or_default());
            if !skip.is_empty() && skip.iter().any(|x| x == name) {
                return Ok(());
            }
        }
        let detached = DETACH_NEXT.with(|d| d.replace(false));
        // Collect the launch for a graph replay unless a timer wants each kernel on its own.
        let timers = self.has_kernel_timer.load(Ordering::Relaxed) || self.has_seg_timer.load(Ordering::Relaxed);
        let deferred = ARG_SIZES.with(|sz| {
            let mut sz = sz.borrow_mut();
            let mut sizes = [0u32; 32];
            let mut ok = self.auto_graph_on && !timers && stream.0 != 0 && args.len() <= sizes.len();
            if ok {
                for (i, &p) in args.iter().enumerate() {
                    match sz.iter().rev().find(|(a, _)| *a == p as usize) {
                        Some(&(_, n)) => sizes[i] = n,
                        None => {
                            ok = false;
                            break;
                        }
                    }
                }
            }
            if sz.len() > 512 {
                sz.drain(..256);
            }
            if ok {
                let mut g = self.auto_graph.lock().unwrap();
                let run = g.pending.entry(stream.0).or_default();
                if run.items.is_empty() && run.hash == 0 {
                    run.hash = 0xcbf2_9ce4_8422_2325;
                }
                let mut h = run.hash;
                let mut mix = |v: u64| {
                    h ^= v;
                    h = h.wrapping_mul(0x0000_0100_0000_01b3);
                };
                // The shape of a run: which kernels, with arguments of which sizes. Grids, block
                // sizes and shared memory are parameters of a node like its arguments, so a
                // verify step of another width (or other per-stream widths) replays the same graph.
                mix(f as usize as u64);
                mix(args.len() as u64);
                let arg0 = run.arg_meta.len() as u32;
                for (i, &p) in args.iter().enumerate() {
                    let bytes = sizes[i] as usize;
                    let off = run.blob.len().next_multiple_of(2); // 16-byte aligned
                    run.blob.resize(off + bytes.div_ceil(8).max(1), 0);
                    unsafe { std::ptr::copy_nonoverlapping(p as *const u8, run.blob.as_mut_ptr().add(off) as *mut u8, bytes) };
                    run.arg_meta.push((off as u32, bytes as u32));
                    mix(bytes as u64);
                }
                let dag_pre = std::mem::take(&mut run.next_dag_pre);
                if dag_pre != 0 {
                    mix(0xda60_0000u64 | dag_pre as u64);
                }
                run.hash = h;
                run.items.push(DeferredLaunch { func: f, grid, block: block_x, shared: shared_bytes, name, arg0, n_args: args.len() as u32, detached, dag_pre });
                // Dev: `SMALLTIDE_DUP=name,name` launches those kernels twice (for kernels whose
                // outputs do not feed their own inputs the results are the same and the step's
                // extra time is the kernel's cost).
                static DUP: std::sync::OnceLock<Vec<String>> = std::sync::OnceLock::new();
                let dup = DUP.get_or_init(|| env_cached("SMALLTIDE_DUP").map(|v| v.split(',').map(|x| x.trim().to_string()).filter(|x| !x.is_empty()).collect()).unwrap_or_default());
                if !dup.is_empty() && dup.iter().any(|x| x == name) {
                    run.hash = run.hash.wrapping_mul(31).wrapping_add(7);
                    run.items.push(DeferredLaunch { func: f, grid, block: block_x, shared: shared_bytes, name, arg0, n_args: args.len() as u32, detached, dag_pre: 0 });
                }
            }
            ok
        });
        if !deferred && self.auto_graph_on && !timers && env_cached("SMALLTIDE_CUDA_GRAPH_DEBUG").is_some() {
            static SEEN: Mutex<Option<HashMap<&'static str, u64>>> = Mutex::new(None);
            let mut g = SEEN.lock().unwrap();
            let m = g.get_or_insert_with(HashMap::new);
            let c = m.entry(name).or_insert(0);
            *c += 1;
            if *c == 1 || *c == 1000 {
                eprintln!("[graph-debug] eager launch #{c} of {name} ({} args)", args.len());
            }
        }
        if detached && !deferred {
            return Ok(());
        }
        if deferred {
            self.launch_epoch.fetch_add(1, Ordering::Relaxed);
            self.stat_launches.fetch_add(1, Ordering::Relaxed);
            self.stat_launch_total.fetch_add(1, Ordering::Relaxed);
            return Ok(());
        }
        self.bind();
        let s = self.raw_stream(stream)?;
        if self.seg_kernels && self.has_seg_timer.load(Ordering::Relaxed) {
            let mut g = self.seg_timer.lock().unwrap();
            if let Some(t) = g.as_mut() {
                if t.marks.len() + 1 >= t.events.len() {
                    self.flush_segments(t);
                }
                let i = t.marks.len();
                unsafe { let _ = (self.rt.cu_event_record)(t.events[i], s); }
                t.marks.push(name);
            }
        }
        let t0 = std::time::Instant::now();
        let kt_on = self.has_kernel_timer.load(Ordering::Relaxed);
        let mut timer_guard = kt_on.then(|| self.kernel_timer.lock().unwrap());
        let slot = timer_guard.as_mut().and_then(|g| g.as_mut()).map(|t| {
            if t.cursor + 2 > t.events.len() {
                self.flush_kernel_timer(t);
            }
            let i = t.cursor;
            t.cursor += 2;
            unsafe { let _ = (self.rt.cu_event_record)(t.events[i], s); }
            i
        });
        self.launch_epoch.fetch_add(1, Ordering::Relaxed);
        let res = check_cu(
            unsafe {
                (self.rt.cu_launch_kernel)(
                    f,
                    grid.0,
                    grid.1,
                    grid.2,
                    block_x,
                    1,
                    1,
                    shared_bytes,
                    s,
                    args.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            },
            name,
        );
        if let (Some(g), Some(i)) = (timer_guard.as_mut(), slot) {
            if let Some(t) = g.as_mut() {
                unsafe { let _ = (self.rt.cu_event_record)(t.events[i + 1], s); }
                t.pending.push((name, i));
            }
        }
        drop(timer_guard);
        let n = self.stat_launch_total.fetch_add(1, Ordering::Relaxed) + 1;
        if self.flush_every != 0 && n % self.flush_every == 0 {
            if let Some(q) = self.rt.cu_stream_query {
                unsafe { let _ = q(s); }
            }
        }
        self.stat_launch_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.stat_launches.fetch_add(1, Ordering::Relaxed);
        res
    }

    fn vmm_prop(&self) -> CuMemAllocationProp {
        CuMemAllocationProp {
            alloc_type: 1, // CU_MEM_ALLOCATION_TYPE_PINNED
            requested_handle_types: 0,
            location: CuMemLocation { loc_type: 1, id: self.device },
            win32_handle_meta_data: std::ptr::null_mut(),
            alloc_flags: CuMemAllocFlags::default(),
        }
    }

    fn ctrl_args(&self, hidden: usize, eps: f32) -> CtrlMultiC {
        let z = [0u64; 4];
        CtrlMultiC {
            out: z,
            cur: z,
            msg: z,
            gain: z,
            forget: z,
            norm_w: z,
            norm_out: z,
            hidden: hidden as u32,
            eps,
        }
    }

    fn attn_prep_args(&self, pp: AttnPrepParams) -> Result<AttnPrepArgsC> {
        Ok(AttnPrepArgsC {
            q: self.dev_ptr(pp.q)?,
            r: self.dev_ptr(pp.r)?,
            k_raw: self.dev_ptr(pp.k_raw)?,
            v_raw: self.dev_ptr(pp.v_raw)?,
            k_dyn: self.opt_dev_ptr(pp.k_dyn)?,
            v_dyn: self.opt_dev_ptr(pp.v_dyn)?,
            sconv_k: self.dev_ptr(pp.sconv_k)?,
            sconv_v: self.dev_ptr(pp.sconv_v)?,
            k_w: self.dev_ptr(pp.k_w)?,
            v_w: self.dev_ptr(pp.v_w)?,
            q_scale: self.dev_ptr(pp.q_scale)?,
            r_scale: self.dev_ptr(pp.r_scale)?,
            rel_proj: self.dev_ptr(pp.rel_proj)?,
            rel_table: self.dev_ptr(pp.rel_table)?,
            k_cache: self.dev_ptr(pp.k_cache)?,
            k_scales: self.dev_ptr(pp.k_scales)?,
            v_cache: self.dev_ptr(pp.v_cache)?,
            v_scales: self.dev_ptr(pp.v_scales)?,
            n_q: pp.n_q_heads as u32,
            n_kv: pp.n_kv_heads as u32,
            max_seq: pp.max_seq as u32,
            slot: pp.slot as u32,
            rel_extent: pp.rel_extent as u32,
            qk_thr: pp.qk_threshold,
            rel_thr: pp.rel_threshold,
            tau: pp.tau,
            eps: pp.eps,
            page_table: self.opt_dev_ptr(pp.page_table)?,
            v_q4: pp.v_q4 as u32,
        })
    }

    fn gemv_multi_impl(&self, segs: &[GemvSegment], rows: Option<u32>, stream: Stream) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SegC {
            w: CuDevicePtr,
            scale: CuDevicePtr,
            x: CuDevicePtr,
            y: CuDevicePtr,
            n_rows: u32,
            k_cols: u32,
            is_f32: u32,
            row_start: u32,
        }
        #[repr(C)]
        struct ArgsC {
            seg: [SegC; 8],
            n_seg: u32,
            total_rows: u32,
        }
        let empty = SegC {
            w: 0,
            scale: 0,
            x: 0,
            y: 0,
            n_rows: 0,
            k_cols: 0,
            is_f32: 0,
            row_start: u32::MAX,
        };
        for chunk in segs.chunks(8) {
            let mut a = ArgsC { seg: [empty; 8], n_seg: chunk.len() as u32, total_rows: 0 };
            for (i, sg) in chunk.iter().enumerate() {
                if sg.k_cols % 16 != 0 {
                    return Err(SmallTideError::Backend {
                        backend: "cuda",
                        message: format!("gemv_multi: k_cols {} not a multiple of 16", sg.k_cols),
                    });
                }
                a.seg[i] = SegC {
                    w: self.dev_ptr(sg.w)?,
                    scale: self.opt_dev_ptr(sg.row_scales)?,
                    x: self.dev_ptr(sg.x)?,
                    y: self.dev_ptr(sg.y)?,
                    n_rows: sg.n_rows as u32,
                    k_cols: sg.k_cols as u32,
                    is_f32: if sg.is_bf16 { 2 } else { sg.row_scales.is_none() as u32 },
                    row_start: a.total_rows,
                };
                a.total_rows += sg.n_rows as u32;
            }
            match rows {
                None => {
                    let mut args = [arg(&mut a)];
                    self.launch(
                        self.kernels.gemv_multi,
                        (a.total_rows.div_ceil(4), 1, 1),
                        128,
                        &mut args,
                        stream,
                        "gemv_multi",
                    )?;
                }
                Some(r) => {
                    let mut rr = r;
                    let mut args = [arg(&mut a), arg(&mut rr)];
                    let no_wmma = env_cached("SMALLTIDE_NO_WMMA_MULTI").is_some();
                    let wmma_min_r: u32 = env_cached("SMALLTIDE_VERIFY_WMMA_MIN_ROWS")
                        .and_then(|v| v.trim().parse().ok())
                        .unwrap_or_else(|| if self.small_rows_split_warps.load(Ordering::Relaxed) > 0 { 2 } else { 4 });
                    let can_wmma_fp8 = r >= wmma_min_r
                        && !no_wmma
                        && chunk.iter().all(|sg| {
                            !sg.is_bf16 && sg.row_scales.is_some() && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0
                        });
                    let can_fp8_n8 = r >= 2
                        && r <= 8
                        && !no_wmma
                        && self.kernels.gemv_multi_wmma_n8.is_some()
                        && env_cached("SMALLTIDE_WMMA_N8").map_or(true, |v| v.trim() != "0")
                        && chunk.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_some() && sg.k_cols % 64 == 0)
                        && chunk[..chunk.len() - 1].iter().all(|sg| sg.n_rows % 8 == 0);
                    let can_wmma_bf16 = r >= 4
                        && !no_wmma
                        && chunk
                            .iter()
                            .all(|sg| sg.is_bf16 && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0);
                    // BF16 weights, at most 8 rows: whole weight rows streamed with contiguous
                    // warp loads (kernels/stream_ops.cuh, GS_WARPS * GS_RPW = 16 output rows per block).
                    let can_stream = r <= 8
                        && self.kernels.gemv_multi_bf16_stream.is_some()
                        && chunk.iter().all(|sg| sg.is_bf16 && sg.k_cols % 8 == 0)
                        && env_cached("SMALLTIDE_GEMV_STREAM").map_or(true, |v| v.trim() != "0");
                    // The tensor-core form of it (8 output rows per warp, up to 16 rows).
                    let stream_on = env_cached("SMALLTIDE_GEMV_STREAM").map_or(true, |v| v.trim() != "0" && v.trim() != "scalar");
                    let can_mstream = r <= 16
                        && stream_on
                        && self.kernels.gemv_multi_bf16_mstream.is_some()
                        && chunk.iter().all(|sg| sg.is_bf16 && sg.k_cols % 32 == 0)
                        && chunk[..chunk.len() - 1].iter().all(|sg| sg.n_rows % 8 == 0);
                    // Up to 8 rows: activations staged in shared memory. Warps per block (8 output
                    // rows each) are chosen so the grid has about two blocks per SM: an SM streams
                    // weights at a limited rate, so every one of them should have a block.
                    let max_k = chunk.iter().map(|sg| sg.k_cols).max().unwrap_or(0);
                    let can_xstream = r <= 8
                        && stream_on
                        && self.kernels.gemv_multi_bf16_xstream.is_some()
                        && env_cached("SMALLTIDE_GEMV_NO_XSTREAM").is_none()
                        && chunk.iter().all(|sg| sg.is_bf16 && sg.k_cols % 32 == 0)
                        && (r as usize) * max_k * 2 <= 96 * 1024;
                    // Zero-SMEM double-buffered __ldg multi-segment F32 GEMV (`rows <= 8`, any `k_cols % 4 == 0`).
                    let can_f32_few = r <= 8
                        && stream_on
                        && self.kernels.gemv_multi_f32_few.is_some()
                        && chunk.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_none() && sg.k_cols % 4 == 0);
                    // 9..64 rows over BF16 weights: weights streamed per warp, the rows' activations
                    // (rounded to BF16 into a scratch here, once per distinct input) staged span by
                    // span (kernels/stream_ops.cuh, hstream).
                    let can_hstream = r > 8
                        && r <= 64
                        && stream_on
                        && self.kernels.gemv_multi_bf16_hstream.is_some()
                        && self.kernels.f32_to_bf16.is_some()
                        && chunk.iter().all(|sg| sg.is_bf16 && sg.k_cols % 32 == 0);
                    if can_hstream {
                        let mut distinct: Vec<(u64, usize, usize)> = Vec::new(); // (x id + offset, k_cols, scratch offset)
                        let mut need = 0usize;
                        for sg in chunk {
                            let key = self.dev_ptr(sg.x)?;
                            if !distinct.iter().any(|d| d.0 == key && d.1 == sg.k_cols) {
                                distinct.push((key, sg.k_cols, need));
                                need += (r as usize * sg.k_cols * 2).next_multiple_of(256);
                            }
                        }
                        let target = 2 * self.summary.sm_count.max(1) as u32;
                        let mut warps = 8u32;
                        while warps > 1 && a.total_rows.div_ceil(8 * warps) < target {
                            warps /= 2;
                        }
                        let blocks: u32 = chunk.iter().map(|sg| (sg.n_rows as u32).div_ceil(8 * warps)).sum();
                        let min_k = chunk.iter().map(|sg| sg.k_cols).min().unwrap_or(0);
                        let hsk_on = self.kernels.gemv_multi_bf16_hstream_sk.is_some()
                            && self.kernels.splitk_reduce_f32.is_some()
                            && env_cached("SMALLTIDE_HSTREAM_SPLITK").map_or(true, |v| v.trim() != "0");
                        let hsk: u32 = env_cached("SMALLTIDE_HSTREAM_SK").and_then(|v| v.trim().parse().ok()).unwrap_or(8);
                        let use_hsk = hsk_on && warps == 1 && blocks <= 64 && a.total_rows <= 512 && min_k >= 2048;
                        let sk = hsk.clamp(2, 16);
                        let partials_off = need.next_multiple_of(256);
                        let total_need = if use_hsk {
                            partials_off + (sk as usize) * (r as usize) * (a.total_rows as usize) * 4
                        } else {
                            need
                        };
                        let xb = {
                            let mut g = self.gemm_x16.lock().unwrap();
                            if g.map_or(true, |buf| buf.size_bytes < total_need) {
                                if let Some(old) = g.take() {
                                    self.sync_stream(stream)?;
                                    self.free_device(old)?;
                                }
                                *g = Some(self.alloc_device(total_need.max(1 << 20))?);
                            }
                            g.unwrap()
                        };
                        let xb_base = self.dev_ptr(xb)?;
                        self.f32_to_bf16_inputs(&distinct, xb_base, r, stream)?;
                        let mut ah = ArgsC { seg: a.seg, n_seg: a.n_seg, total_rows: a.total_rows };
                        for (i, sg) in chunk.iter().enumerate() {
                            let key = self.dev_ptr(sg.x)?;
                            let d = distinct.iter().find(|d| d.0 == key && d.1 == sg.k_cols).unwrap();
                            ah.seg[i].x = xb_base + d.2 as u64;
                        }
                        if use_hsk {
                            let mut p_ptr = xb_base + partials_off as u64;
                            let mut sk_arg = sk;
                            let mut hargs = [arg(&mut ah), arg(&mut p_ptr), arg(&mut rr), arg(&mut sk_arg)];
                            self.launch_shared(self.kernels.gemv_multi_bf16_hstream_sk, (blocks, sk, 1), warps * 32, 2 * r * 512, &mut hargs, stream, "gemv_multi_bf16_hstream_sk")?;
                            let red_blocks = (r * a.total_rows).div_ceil(64);
                            let mut rargs = [arg(&mut ah), arg(&mut p_ptr), arg(&mut rr), arg(&mut sk_arg)];
                            self.launch(self.kernels.splitk_reduce_f32, (red_blocks, 1, 1), 64, &mut rargs, stream, "splitk_reduce_f32")?;
                        } else {
                            let mut hargs = [arg(&mut ah), arg(&mut rr)];
                            self.launch_shared(self.kernels.gemv_multi_bf16_hstream, (blocks, 1, 1), warps * 32, 2 * r * 512, &mut hargs, stream, "gemv_multi_bf16_hstream")?;
                        }
                    } else if can_f32_few {
                        let min_k = chunk.iter().map(|sg| sg.k_cols as u32).min().unwrap_or(0);
                        let kw_cfg = env_cached("SMALLTIDE_F32_FEW_KW")
                            .and_then(|v| v.trim().parse::<u32>().ok());
                        let use_kw = self.kernels.gemv_multi_f32_few_kw.is_some()
                            && kw_cfg != Some(0)
                            && a.total_rows <= 1024
                            && min_k >= 512;
                        if use_kw {
                            let want = kw_cfg.unwrap_or_else(|| if a.total_rows <= 128 { 8 } else { 4 });
                            let kw = want.clamp(2, 8).min((min_k / 128).max(1));
                            self.launch(
                                self.kernels.gemv_multi_f32_few_kw,
                                (a.total_rows, 1, 1),
                                kw * 32,
                                &mut args,
                                stream,
                                "gemv_multi_f32_few_kw",
                            )?;
                        } else {
                            let warps = 1u32;
                            let blocks: u32 = chunk.iter().map(|sg| (sg.n_rows as u32).div_ceil(warps)).sum();
                            self.launch(self.kernels.gemv_multi_f32_few, (blocks, 1, 1), warps * 32, &mut args, stream, "gemv_multi_f32_few")?;
                        }
                    } else if can_xstream {
                        let target = 2 * self.summary.sm_count.max(1) as u32;
                        let mut warps = 16u32;
                        while warps > 1 && a.total_rows.div_ceil(8 * warps) < target {
                            warps /= 2;
                        }
                        let blocks: u32 = chunk.iter().map(|sg| (sg.n_rows as u32).div_ceil(8 * warps)).sum();
                        let shared = (r * max_k as u32 * 2).next_multiple_of(16);
                        let use_f32_direct = self.kernels.gemv_multi_bf16_xstream_f32.is_some()
                            && shared <= 48 * 1024
                            && env_cached("SMALLTIDE_XSTREAM_F32").map_or(false, |v| v.trim() == "1");
                        if use_f32_direct {
                            self.launch_shared(self.kernels.gemv_multi_bf16_xstream_f32, (blocks, 1, 1), warps * 32, shared, &mut args, stream, "gemv_multi_bf16_xstream_f32")?;
                        } else {
                            // The rows' activations, rounded to BF16 once per distinct input (the
                            // kernel copies them into each block's shared memory).
                            let mut distinct: Vec<(u64, usize, usize)> = Vec::new(); // (x address, k_cols, scratch offset)
                            let mut need = 0usize;
                            for sg in chunk {
                                let key = self.dev_ptr(sg.x)?;
                                if !distinct.iter().any(|d| d.0 == key && d.1 == sg.k_cols) {
                                    distinct.push((key, sg.k_cols, need));
                                    need += (r as usize * sg.k_cols * 2).next_multiple_of(256);
                                }
                            }
                            let min_k = chunk.iter().map(|sg| sg.k_cols).min().unwrap_or(0);
                            let sk_on = self.kernels.gemv_multi_bf16_xstream_sk.is_some()
                                && self.kernels.splitk_reduce_f32.is_some()
                                && env_cached("SMALLTIDE_XSTREAM_SPLITK").map_or(true, |v| v.trim() != "0");
                            let oproj_sk: u32 = env_cached("SMALLTIDE_OPROJ_SK").and_then(|v| v.trim().parse().ok()).unwrap_or(1);
                            let tiny_sk: u32 = env_cached("SMALLTIDE_XSTREAM_SK").and_then(|v| v.trim().parse().ok()).unwrap_or(8);
                            let sk = if sk_on && warps == 1 && blocks <= 64 && a.total_rows <= 512 && min_k >= 2048 {
                                tiny_sk.clamp(2, 16)
                            } else if sk_on && oproj_sk >= 2 && warps == 1 && blocks <= 320 && a.total_rows <= 2560 && min_k >= 2048 {
                                oproj_sk.clamp(2, 4)
                            } else {
                                1u32
                            };
                            let use_splitk = sk >= 2;
                            let partials_off = need.next_multiple_of(256);
                            let total_need = if use_splitk {
                                partials_off + (sk as usize) * (r as usize) * (a.total_rows as usize) * 4
                            } else {
                                need
                            };
                            let xb = {
                                let mut g = self.gemm_x16.lock().unwrap();
                                if g.map_or(true, |buf| buf.size_bytes < total_need) {
                                    if let Some(old) = g.take() {
                                        self.sync_stream(stream)?;
                                        self.free_device(old)?;
                                    }
                                    *g = Some(self.alloc_device(total_need.max(1 << 20))?);
                                }
                                g.unwrap()
                            };
                            let xb_base = self.dev_ptr(xb)?;
                            self.f32_to_bf16_inputs(&distinct, xb_base, r, stream)?;
                            let mut ax = ArgsC { seg: a.seg, n_seg: a.n_seg, total_rows: a.total_rows };
                            for (i, sg) in chunk.iter().enumerate() {
                                let key = self.dev_ptr(sg.x)?;
                                let d = distinct.iter().find(|d| d.0 == key && d.1 == sg.k_cols).unwrap();
                                ax.seg[i].x = xb_base + d.2 as u64;
                            }
                            if use_splitk {
                                let mut p_ptr = xb_base + partials_off as u64;
                                let mut sk_arg = sk;
                                let max_sp_per = ((max_k as u32) / 32).div_ceil(sk);
                                let sk_shared = (r * max_sp_per * 64).next_multiple_of(16);
                                let mut skargs = [arg(&mut ax), arg(&mut p_ptr), arg(&mut rr), arg(&mut sk_arg)];
                                self.launch_shared(self.kernels.gemv_multi_bf16_xstream_sk, (blocks, sk, 1), warps * 32, sk_shared, &mut skargs, stream, "gemv_multi_bf16_xstream_sk")?;
                                let red_blocks = (r * a.total_rows).div_ceil(64);
                                let mut rargs = [arg(&mut ax), arg(&mut p_ptr), arg(&mut rr), arg(&mut sk_arg)];
                                self.launch(self.kernels.splitk_reduce_f32, (red_blocks, 1, 1), 64, &mut rargs, stream, "splitk_reduce_f32")?;
                            } else {
                                let mut xargs = [arg(&mut ax), arg(&mut rr)];
                                self.launch_shared(self.kernels.gemv_multi_bf16_xstream, (blocks, 1, 1), warps * 32, shared, &mut xargs, stream, "gemv_multi_bf16_xstream")?;
                            }
                        }
                    } else if can_mstream {
                        self.launch(self.kernels.gemv_multi_bf16_mstream, (a.total_rows.div_ceil(32), 1, 1), 128, &mut args, stream, "gemv_multi_bf16_mstream")?;
                    } else if can_stream {
                        self.launch(self.kernels.gemv_multi_bf16_stream, (a.total_rows.div_ceil(16), 1, 1), 128, &mut args, stream, "gemv_multi_bf16_stream")?;
                    } else if can_fp8_n8 {
                        let n_tiles8 = a.total_rows.div_ceil(8);
                        let n_tiles16 = a.total_rows.div_ceil(16);
                        let min_k = chunk.iter().map(|sg| sg.k_cols as u32).min().unwrap_or(64);
                        let sm = self.summary.sm_count.max(1) as u32;
                        let target = 2 * sm;
                        let all_n16 = chunk.iter().all(|sg| sg.n_rows % 16 == 0);
                        let all_n32 = chunk.iter().all(|sg| sg.n_rows % 32 == 0);
                        // Cold-GDDR7 microbench across all Nemochonk shapes (3072x3072 .. 131072x3072)
                        // proved `n16_sk` with `kw=8` (512B contiguous DRAM bursts/row, 256 threads/CTA,
                        // 2x fewer `x` loads & MMAs than `n8`) saturates 1.36–1.56 TB/s everywhere!
                        // `n32` stays opt-in (`SMALLTIDE_WMMA_N32=1`) for future architectures.
                        let use_n32 = all_n32 && env_cached("SMALLTIDE_WMMA_N32").map_or(false, |v| v.trim() == "1");
                        let use_n16_sk = all_n16 && env_cached("SMALLTIDE_WMMA_N16_SK").map_or(true, |v| v.trim() != "0");
                        let use_n16 = all_n16 && env_cached("SMALLTIDE_WMMA_N16").map_or(true, |v| v.trim() != "0");
                        let nw4_mult: u32 = env_cached("SMALLTIDE_WMMA_N8_NW4_MULT")
                            .and_then(|v| v.trim().parse().ok())
                            .unwrap_or(1);
                        if use_n32
                            && a.total_rows >= 128 * sm
                            && self.kernels.gemv_multi_wmma_n32_nw2.is_some()
                        {
                            self.launch(
                                self.kernels.gemv_multi_wmma_n32_nw2,
                                (a.total_rows.div_ceil(64), 1, 1),
                                64,
                                &mut args,
                                stream,
                                "gemv_multi_wmma_n32_nw2",
                            )?;
                        } else if use_n32
                            && a.total_rows >= 64 * sm
                            && self.kernels.gemv_multi_wmma_n32_nw1.is_some()
                        {
                            self.launch(
                                self.kernels.gemv_multi_wmma_n32_nw1,
                                (a.total_rows.div_ceil(32), 1, 1),
                                32,
                                &mut args,
                                stream,
                                "gemv_multi_wmma_n32_nw1",
                            )?;
                        } else if use_n16_sk
                            && n_tiles16 * 2 >= sm
                            && self.kernels.gemv_multi_wmma_n16_sk.is_some()
                        {
                            let k_blks = (min_k / 64).max(1);
                            let kw = match env_cached("SMALLTIDE_WMMA_N16_SK_KW").and_then(|v| v.trim().parse::<u32>().ok()) {
                                Some(v) => v.clamp(1, 8).min(k_blks),
                                None => {
                                    // Pick largest `kw <= 8` that evenly divides `min_k / 64` so warps never suffer
                                    // tail imbalance (e.g. `K=768` = 12 blks -> `kw=6` = 2 iters/warp vs `kw=8` 2 vs 1!).
                                    let mut best = k_blks.min(8);
                                    for cand in [8u32, 6, 4, 3, 2, 1] {
                                        if cand <= k_blks && k_blks % cand == 0 {
                                            best = cand;
                                            break;
                                        }
                                    }
                                    best
                                }
                            };
                            self.launch(
                                self.kernels.gemv_multi_wmma_n16_sk,
                                (n_tiles16, 1, 1),
                                kw * 32,
                                &mut args,
                                stream,
                                "gemv_multi_wmma_n16_sk",
                            )?;
                        } else if use_n16
                            && a.total_rows >= 128 * sm
                            && self.kernels.gemv_multi_wmma_n16_nw4.is_some()
                        {
                            self.launch(
                                self.kernels.gemv_multi_wmma_n16_nw4,
                                (a.total_rows.div_ceil(64), 1, 1),
                                128,
                                &mut args,
                                stream,
                                "gemv_multi_wmma_n16_nw4",
                            )?;
                        } else if use_n16
                            && a.total_rows >= 64 * sm
                            && self.kernels.gemv_multi_wmma_n16_nw2.is_some()
                        {
                            self.launch(
                                self.kernels.gemv_multi_wmma_n16_nw2,
                                (a.total_rows.div_ceil(32), 1, 1),
                                64,
                                &mut args,
                                stream,
                                "gemv_multi_wmma_n16_nw2",
                            )?;
                        } else if n_tiles8 >= nw4_mult.saturating_mul(target)
                            && self.kernels.gemv_multi_wmma_n8_nw4.is_some()
                            && env_cached("SMALLTIDE_WMMA_N8_NW4").map_or(true, |v| v.trim() != "0")
                        {
                            // Wide matrices (e.g. lm_head [248320, 2048], Gdn QKV+Z [12288, 2048]):
                            // 4 independent warps/block = 32 rows/block, ZERO SMEM, ZERO __syncthreads(), 3-ahead __ldg!
                            self.launch(
                                self.kernels.gemv_multi_wmma_n8_nw4,
                                (a.total_rows.div_ceil(32), 1, 1),
                                128,
                                &mut args,
                                stream,
                                "gemv_multi_wmma_n8_nw4",
                            )?;
                        } else {
                            let want = match env_cached("SMALLTIDE_WMMA_KW").and_then(|v| v.trim().parse::<u32>().ok()) {
                                Some(v) => v.clamp(1, 8),
                                None => if n_tiles8 <= 128 { 8u32 } else if n_tiles8 <= 512 { 4u32 } else { 2u32 },
                            };
                            let kw = want.min((min_k / 64).max(1));
                            self.launch(
                                self.kernels.gemv_multi_wmma_n8,
                                (n_tiles8, 1, 1),
                                kw * 32,
                                &mut args,
                                stream,
                                "gemv_multi_wmma_n8",
                            )?;
                        }
                    } else if can_wmma_fp8 {
                        let kfn = if r <= 16 {
                            self.kernels.gemv_multi_wmma
                        } else if r <= 32 {
                            self.kernels.gemv_multi_wmma_m32
                        } else {
                            self.kernels.gemv_multi_wmma_m64
                        };
                        if r <= 16 {
                            let all_k64 = chunk.iter().all(|sg| sg.k_cols % 64 == 0);
                            let all_n8 = chunk.iter().all(|sg| sg.n_rows % 8 == 0);
                            let min_k = chunk.iter().map(|sg| sg.k_cols as u32).min().unwrap_or(0);
                            let use_n8 = r <= 8
                                && all_k64
                                && all_n8
                                && self.kernels.gemv_multi_wmma_n8.is_some()
                                && self.small_rows_split_warps.load(Ordering::Relaxed) > 0
                                && env_cached("SMALLTIDE_WMMA_N8").map(|v| v.trim() != "0").unwrap_or(true);
                            if use_n8 {
                                let n_tiles8 = a.total_rows.div_ceil(8);
                                let want = match env_cached("SMALLTIDE_WMMA_KW").and_then(|v| v.trim().parse::<u32>().ok()) {
                                    Some(v) => v.clamp(1, 8),
                                    None => match self.small_rows_split_warps.load(Ordering::Relaxed) {
                                        8 => 4u32,
                                        0 => if n_tiles8 <= 512 { 4u32 } else { 4u32 },
                                        v => (v as u32).clamp(1, 8),
                                    },
                                };
                                let kw = want.min((min_k / 64).max(1));
                                self.launch(self.kernels.gemv_multi_wmma_n8, (n_tiles8, 1, 1), kw * 32, &mut args, stream, "gemv_multi_wmma_n8")?;
                            } else {
                                let n_tiles = a.total_rows.div_ceil(16);
                                let kw = if r <= 16 && all_k64 {
                                    let want = match env_cached("SMALLTIDE_WMMA_KW").and_then(|v| v.trim().parse::<u32>().ok()) {
                                        Some(v) => v.clamp(1, 8),
                                        None => match self.small_rows_split_warps.load(Ordering::Relaxed) {
                                            0 => if n_tiles <= 256 { 8u32 } else if n_tiles <= 2048 { 4u32 } else { 2u32 },
                                            v => (v as u32).clamp(1, 8),
                                        },
                                    };
                                    want.min((min_k / 64).max(1))
                                } else {
                                    1u32
                                };
                                self.launch(kfn, (n_tiles, 1, 1), kw * 32, &mut args, stream, "gemv_multi_wmma")?;
                            }
                        } else {
                            self.launch(kfn, (a.total_rows.div_ceil(32), 1, 1), 64, &mut args, stream, "gemv_multi_wmma")?;
                        }
                    } else if can_wmma_bf16 {
                        let kfn = if r <= 16 {
                            self.kernels.gemv_multi_wmma_bf16
                        } else if r <= 32 {
                            self.kernels.gemv_multi_wmma_bf16_m32
                        } else {
                            self.kernels.gemv_multi_wmma_bf16_m64
                        };
                        let (cols_per_blk, bx) = if r <= 16 { (16u32, 32u32) } else { (32u32, 64u32) };
                        self.launch(kfn, (a.total_rows.div_ceil(cols_per_blk), 1, 1), bx, &mut args, stream, "gemv_multi_wmma_bf16")?;
                    } else {
                        self.launch(
                            self.kernels.gemv_multi_rows,
                            (a.total_rows.div_ceil(4), 1, 1),
                            128,
                            &mut args,
                            stream,
                            "gemv_multi_rows",
                        )?;
                    }
                }
            }
        }
        Ok(())
    }
}

impl CudaBackend {
    /// Rounds the distinct inputs of a projection launch (`(address, k_cols, scratch offset)`, `r`
    /// rows each) to BF16 into the scratch at `xb_base`, in one launch when the cubin has the
    /// multi-buffer kernel.
    fn f32_to_bf16_inputs(&self, distinct: &[(u64, usize, usize)], xb_base: CuDevicePtr, r: u32, stream: Stream) -> Result<()> {
        if self.kernels.f32_to_bf16_multi.is_some() && distinct.len() <= 8 {
            #[repr(C)]
            struct F2bArgs {
                src: [CuDevicePtr; 8],
                dst: [CuDevicePtr; 8],
                n: [u32; 8],
                cnt: u32,
            }
            let mut a = F2bArgs { src: [0; 8], dst: [0; 8], n: [0; 8], cnt: distinct.len() as u32 };
            let mut blocks = 0u32;
            for (i, d) in distinct.iter().enumerate() {
                a.src[i] = d.0;
                a.dst[i] = xb_base + d.2 as u64;
                a.n[i] = r * d.1 as u32;
                blocks += a.n[i].div_ceil(1024);
            }
            let mut args = [arg(&mut a)];
            return self.launch(self.kernels.f32_to_bf16_multi, (blocks, 1, 1), 256, &mut args, stream, "f32_to_bf16_multi");
        }
        for d in distinct {
            let (mut xo, mut xi, mut nn) = (xb_base + d.2 as u64, d.0, r * d.1 as u32);
            let mut cargs = [arg(&mut xo), arg(&mut xi), arg(&mut nn)];
            self.launch(self.kernels.f32_to_bf16, (nn.div_ceil(1024), 1, 1), 256, &mut cargs, stream, "f32_to_bf16")?;
        }
        Ok(())
    }

    /// Staged prefill attention (kernels/attn_staged_ops.cuh) is in the cubin and not switched off
    /// with `SMALLTIDE_ATTN_STAGED=0`.
    fn attn_staged_on(&self) -> bool {
        self.kernels.attn_prefill_staged.is_some()
            && self.kernels.attn_prefill_staged_nv.is_some()
            && self.kernels.kv_tiles_frag.is_some()
            && self.kernels.f32_to_f16.is_some()
            && env_cached("SMALLTIDE_ATTN_STAGED").map_or(true, |v| v.trim() != "0")
    }

    /// The f16 copy of a layer's `rel_proj` (`rel_extent` x 16), converted on first use.
    fn rel16_table(&self, rel_proj: DeviceBuf, rel_extent: usize, stream: Stream) -> Result<CuDevicePtr> {
        let key = self.dev_ptr(rel_proj)?;
        let mut map = self.rel16.lock().unwrap();
        if let Some(buf) = map.get(&key) {
            return self.dev_ptr(*buf);
        }
        let n = rel_extent * 16;
        let buf = self.alloc_device(n * 2)?;
        let (mut o, mut x, mut nn) = (self.dev_ptr(buf)?, key, n as u32);
        let mut args = [arg(&mut o), arg(&mut x), arg(&mut nn)];
        self.launch(self.kernels.f32_to_f16, (nn.div_ceil(1024), 1, 1), 256, &mut args, stream, "f32_to_f16")?;
        map.insert(key, buf);
        Ok(o)
    }

    /// Expert-grouped MoE of an NVFP4 layer on the block-scaled FP4 tensor cores: the rows' inputs
    /// and the pairs' mid activations are quantized to NVFP4 (the checkpoint's
    /// `required_activation_quantization`), and both projections multiply packed FP4 by packed FP4.
    /// Work items hold up to `NVF4_ITEM_PAIRS` pairs (`moe_grouped_item_pairs`).
    #[allow(clippy::too_many_arguments)]
    /// The quantized-activation scratch for `rows` rows (grown when a larger chunk comes).
    fn native_moe_scratch(&self, rows: usize, h: usize, i: usize, stream: Stream) -> Result<NativeMoeScratch> {
        let mut g = self.moe_native.lock().unwrap();
        if g.map_or(true, |sc| sc.rows < rows || sc.hidden != h || sc.inter != i) {
            if let Some(old) = g.take() {
                self.sync_stream(stream)?;
                for b in [old.xq, old.xs, old.xo, old.mq, old.ms, old.mo] {
                    self.free_device(b)?;
                }
            }
            let rows = rows.max(64); // decode / verify rows and small chunks share one allocation
            let pairs = rows * 8;
            *g = Some(NativeMoeScratch {
                rows,
                hidden: h,
                inter: i,
                xq: self.alloc_device(rows * h / 2)?,
                xs: self.alloc_device(rows * h / 16)?,
                xo: self.alloc_device(rows * 4)?,
                mq: self.alloc_device(pairs * i / 2)?,
                ms: self.alloc_device(pairs * i / 16)?,
                mo: self.alloc_device(pairs * 4)?,
            });
        }
        Ok(g.unwrap())
    }

    fn moe_grouped_nvf4(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, route: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, gp: GroupedMoeParams, stream: Stream) -> Result<()> {
        let (h, i, rows) = (gp.hidden_size, gp.intermediate_size, gp.rows);
        if h % NVF4_BLOCK_OUTS != 0 || (2 * i) % NVF4_BLOCK_OUTS != 0 || h % 128 != 0 || i % 128 != 0 || h > 4096 {
            return Err(SmallTideError::Unsupported(format!(
                "native NVFP4 MoE needs hidden / intermediate sizes in whole pairs of 64-input steps and 128-output blocks (got {h} / {i}); set SMALLTIDE_MOE_NATIVE=0"
            )));
        }
        let sc = self.native_moe_scratch(rows, h, i, stream)?;
        let work = desc.slice(0, gp.n_work * 16);
        let pairs = desc.slice(gp.pairs_offset_bytes, desc.size_bytes - gp.pairs_offset_bytes);
        let (mut xq, mut xs, mut xo, mut mq, mut ms, mut mo) = (
            self.dev_ptr(sc.xq)?, self.dev_ptr(sc.xs)?, self.dev_ptr(sc.xo)?, self.dev_ptr(sc.mq)?, self.dev_ptr(sc.ms)?, self.dev_ptr(sc.mo)?,
        );
        let (mut pm, mut pt, mut px, mut pr, mut pp, mut pw, mut ppr) = (
            self.dev_ptr(mid)?, self.dev_ptr(tmp)?, self.dev_ptr(x)?, self.dev_ptr(route)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?,
        );
        let (mut st, mut hh, mut ii, mut gc, mut uc) = (gp.expert_stride_bytes as u64, h as u32, i as u32, 4.0f32, 25.0f32);
        let quant_block = |cols: usize| ((cols / 16).div_ceil(32) * 32) as u32;
        // 1. rows' inputs -> NVFP4
        let mut args = [arg(&mut xq), arg(&mut xs), arg(&mut xo), arg(&mut px), arg(&mut hh), arg(&mut hh)];
        self.launch(self.kernels.nvfp4_quant_rows, (rows as u32, 1, 1), quant_block(h), &mut args, stream, "nvfp4_quant_rows")?;
        // 2. gate / up projection + SiTU -> mid [pairs][I]
        let mut args = [arg(&mut pm), arg(&mut xq), arg(&mut xs), arg(&mut xo), arg(&mut pp), arg(&mut pw), arg(&mut ppr), arg(&mut st), arg(&mut hh), arg(&mut ii), arg(&mut gc), arg(&mut uc)];
        self.launch_shared(self.kernels.moe_w13_nvf4, (gp.n_work as u32, (2 * i / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, NVF4_SMEM_BYTES, &mut args, stream, "moe_w13_nvf4")?;
        // 3. mid -> NVFP4
        let mut args = [arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pm), arg(&mut ii), arg(&mut ii)];
        self.launch(self.kernels.nvfp4_quant_rows, ((rows * 8) as u32, 1, 1), quant_block(i), &mut args, stream, "nvfp4_quant_rows")?;
        // 4. down projection times the routing weight -> tmp [pairs][H]
        let mut args = [arg(&mut pt), arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pp), arg(&mut pw), arg(&mut ppr), arg(&mut pr), arg(&mut st), arg(&mut hh), arg(&mut ii)];
        self.launch_shared(self.kernels.moe_w2_nvf4, (gp.n_work as u32, (h / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, NVF4_SMEM_BYTES, &mut args, stream, "moe_w2_nvf4")
    }
}

impl CudaBackend {
    /// Issues the launches collected for `stream_id` (see "Auto graphs").
    fn flush_stream_id(&self, stream_id: u64) -> Result<()> {
        if !self.auto_graph_on {
            return Ok(());
        }
        let mut guard = self.auto_graph.lock().unwrap();
        let ag = &mut *guard;
        let Some(run) = ag.pending.get_mut(&stream_id) else { return Ok(()) };
        if run.items.is_empty() {
            return Ok(());
        }
        let mut run = std::mem::take(run);
        let res = self.issue_run(ag, &run, stream_id);
        let ktime_wait = match &res {
            Ok(Some((s, events))) => {
                let names: Vec<&'static str> = run.items.iter().map(|it| it.name).collect();
                Some((*s, events.clone(), names))
            }
            _ => None,
        };
        run.clear();
        ag.pending.insert(stream_id, run); // keep the buffers
        drop(guard);
        let _ = res?;
        if let Some((s, events, names)) = ktime_wait {
            // Sync OUTSIDE `auto_graph` lock so background DMA threads (e.g. mapped doorbell) can
            // safely call `memcpy_h2d_async` / `sync_stream` on `copy_stream` while this stream runs.
            check_cu(unsafe { (self.rt.cu_stream_synchronize)(s) }, "cuStreamSynchronize")?;
            let mut guard = self.auto_graph.lock().unwrap();
            for (i, name) in names.into_iter().enumerate() {
                let mut ms = 0f32;
                if unsafe { (self.rt.cu_event_elapsed_time)(&mut ms, events[i], events[i + 1]) } == 0 {
                    let t = guard.ktimes.entry(name).or_insert((0, 0.0));
                    t.0 += 1;
                    t.1 += ms as f64;
                }
            }
        }
        Ok(())
    }

    fn flush_all_streams(&self) -> Result<()> {
        if !self.auto_graph_on {
            return Ok(());
        }
        let ids: Vec<u64> = {
            let g = self.auto_graph.lock().unwrap();
            g.pending.iter().filter(|(_, r)| !r.items.is_empty()).map(|(k, _)| *k).collect()
        };
        for id in ids {
            self.flush_stream_id(id)?;
        }
        Ok(())
    }

    fn issue_run(&self, ag: &mut AutoGraph, run: &PendingRun, stream_id: u64) -> Result<Option<(CuStream, Vec<CuEvent>)>> {
        self.bind();
        let s = self.raw_stream_nf(Stream(stream_id))?;
        ag.tick += 1;
        let mut ptrs: Vec<*mut c_void> = Vec::with_capacity(32);
        let fill = |ptrs: &mut Vec<*mut c_void>, it: &DeferredLaunch, blob: &[u64], meta: &[(u32, u32)]| {
            ptrs.clear();
            for k in 0..it.n_args as usize {
                let (off, _) = meta[it.arg0 as usize + k];
                ptrs.push(unsafe { blob.as_ptr().add(off as usize) } as *mut c_void);
            }
        };
        let graphs_ok = run.items.len() >= AUTO_GRAPH_MIN_RUN
            && self.rt.cu_graph_create.is_some()
            && self.rt.cu_graph_add_kernel_node.is_some()
            && self.rt.cu_graph_exec_kernel_node_set_params.is_some()
            && self.rt.cu_graph_instantiate.is_some()
            && self.rt.cu_graph_launch.is_some();
        if graphs_ok {
            let launch = self.rt.cu_graph_launch.unwrap();
            // Replay: same kernels, grids and argument sizes; update the arguments that changed.
            if let Some(e) = ag.cache.get_mut(&run.hash).filter(|e| e.nodes.len() == run.items.len() && e.arg_meta == run.arg_meta) {
                let set = self.rt.cu_graph_exec_kernel_node_set_params.unwrap();
                let mut updates = 0u64;
                for (i, it) in run.items.iter().enumerate() {
                    let (a0, n) = (it.arg0 as usize, it.n_args as usize);
                    let (w0, w1) = if n == 0 {
                        (0usize, 0usize)
                    } else {
                        let (last_off, last_sz) = run.arg_meta[a0 + n - 1];
                        (run.arg_meta[a0].0 as usize, last_off as usize + (last_sz as usize).div_ceil(8))
                    };
                    let dims = [it.grid.0, it.grid.1, it.grid.2, it.block, it.shared];
                    if run.blob[w0..w1] != e.blob[w0..w1] || e.dims[i] != dims {
                        e.dims[i] = dims;
                        fill(&mut ptrs, it, &run.blob, &run.arg_meta);
                        let p = CuKernelNodeParams {
                            func: it.func, grid_x: it.grid.0, grid_y: it.grid.1, grid_z: it.grid.2,
                            block_x: it.block, block_y: 1, block_z: 1, shared_mem_bytes: it.shared,
                            kernel_params: ptrs.as_mut_ptr(), extra: std::ptr::null_mut(), kern: std::ptr::null_mut(), ctx: std::ptr::null_mut(),
                        };
                        check_cu(unsafe { set(e.exec, e.nodes[i], &p) }, it.name)?;
                        e.blob[w0..w1].copy_from_slice(&run.blob[w0..w1]);
                        updates += 1;
                    }
                }
                e.last_used = ag.tick;
                ag.stat_graph_runs += 1;
                ag.stat_graph_nodes += run.items.len() as u64;
                ag.stat_updates += updates;
                check_cu(unsafe { launch(e.exec, s) }, "cuGraphLaunch")?;
                if !e.events.is_empty() {
                    return Ok(Some((s, e.events.clone())));
                }
                return Ok(None);
            }
            // Second sighting of a shape: build its graph.
            let seen = ag.seen.entry(run.hash).or_insert(0);
            if *seen != u32::MAX {
                *seen += 1;
                if *seen >= 2 {
                    match self.build_graph(run, &mut ptrs) {
                        Some(mut e) => {
                            if ag.cache.len() >= AUTO_GRAPH_CACHE {
                                if let Some((&old, _)) = ag.cache.iter().min_by_key(|(_, e)| e.last_used) {
                                    if let Some(o) = ag.cache.remove(&old) {
                                        unsafe {
                                            if let Some(d) = self.rt.cu_graph_exec_destroy { let _ = d(o.exec); }
                                            if let Some(d) = self.rt.cu_graph_destroy { let _ = d(o.graph); }
                                        }
                                    }
                                }
                            }
                            e.last_used = ag.tick;
                            let exec = e.exec;
                            ag.cache.insert(run.hash, e);
                            ag.seen.remove(&run.hash);
                            ag.stat_builds += 1;
                            ag.stat_graph_runs += 1;
                            ag.stat_graph_nodes += run.items.len() as u64;
                            check_cu(unsafe { launch(exec, s) }, "cuGraphLaunch")?;
                            return Ok(None);
                        }
                        None => {
                            ag.seen.insert(run.hash, u32::MAX);
                        }
                    }
                }
            }
        }
        ag.stat_eager += run.items.len() as u64;
        for it in &run.items {
            if it.detached {
                continue;
            }
            fill(&mut ptrs, it, &run.blob, &run.arg_meta);
            check_cu(
                unsafe { (self.rt.cu_launch_kernel)(it.func, it.grid.0, it.grid.1, it.grid.2, it.block, 1, 1, it.shared, s, ptrs.as_mut_ptr(), std::ptr::null_mut()) },
                it.name,
            )?;
        }
        Ok(None)
    }

    /// A linear graph of the run's kernels (each node depends on the one before it).
    fn build_graph(&self, run: &PendingRun, ptrs: &mut Vec<*mut c_void>) -> Option<AutoGraphEntry> {
        let (create, add, inst) = (self.rt.cu_graph_create?, self.rt.cu_graph_add_kernel_node?, self.rt.cu_graph_instantiate?);
        let mut graph: CuGraph = std::ptr::null_mut();
        if unsafe { create(&mut graph, 0) } != 0 {
            return None;
        }
        let destroy = |g: CuGraph| unsafe {
            if let Some(d) = self.rt.cu_graph_destroy { let _ = d(g); }
        };
        let mut nodes: Vec<CuGraphNode> = Vec::with_capacity(run.items.len());
        // Dev: `SMALLTIDE_GRAPH_KTIMING=1` puts an event record node between the kernels, so a
        // replay yields each kernel's time on the device as it runs in the real sequence
        // (timing with a sync per launch measures the host's launch gap for small kernels).
        let timing = env_cached("SMALLTIDE_GRAPH_KTIMING").is_some() && self.rt.cu_graph_add_event_record_node.is_some();
        let pdl_port: u8 = if timing || self.summary.cc_major < 9 || self.rt.cu_graph_add_dependencies_v2.is_none() {
            0
        } else {
            match env_cached("SMALLTIDE_GRAPH_PDL").map(|v| v.trim()) {
                Some("0") => 0,
                Some("2") => CU_GRAPH_KERNEL_NODE_PORT_PROGRAMMATIC,
                _ => CU_GRAPH_KERNEL_NODE_PORT_LAUNCH_ORDER,
            }
        };
        let is_pdl_safe = |name: &str| -> bool {
            matches!(
                name,
                "gemv_multi_wmma_n8"
                    | "gemv_multi_wmma_n8_relu2"
                    | "gemv_multi_wmma_n8_nw4"
                    | "gemv_multi_wmma_n8_nw4_relu2"
                    | "gemv_multi_wmma_n16_nw4"
                    | "gemv_multi_wmma_n16_nw4_relu2"
                    | "gemv_multi_wmma_n16_nw2"
                    | "gemv_multi_wmma_n16_nw2_relu2"
                    | "gemv_multi_wmma_n16_sk"
                    | "gemv_multi_wmma_n16_sk_relu2"
                    | "gemv_multi_wmma_n16_sk_relu2_idx"
                    | "gemv_fp8_w2_sparse_r1"
                    | "gemv_fp8_w2_sparse_r4"
                    | "gemv_fp8_w2_sparse_r8"
                    | "gemv_multi_wmma_n32_nw2"
                    | "gemv_multi_wmma_n32_nw2_relu2"
                    | "gemv_multi_wmma_n32_nw1"
                    | "gemv_multi_wmma_n32_nw1_relu2"
                    | "gemv_multi_f32_few_kw"
                    | "qwen4_gdn_conv1d_silu_f32"
                    | "nemochonk_wide_read_rmsnorm_f32"
                    | "nemochonk_wide_write_read_rmsnorm_f32"
                    | "nemochonk_wide_write_read_dual_rmsnorm_f32"
                    | "nemochonk_gdp_recurrent_f32"
                    | "nemochonk_gdp_rmsnorm_gated_f32"
                    | "nemochonk_dsa_kv_store_f32"
                    | "nemochonk_dsa_mqa_attn_wmma_f32"
                    | "nemochonk_router_topk10_group_512_f32"
                    | "nemochonk_moe_w1_mxfp4_grouped"
                    | "nemochonk_moe_w1_mxfp4_grouped_bm"
                    | "nemochonk_moe_w2_mxfp4_grouped"
                    | "nemochonk_moe_w2_mxfp4_grouped_bm"
                    | "nemochonk_moe_reduce_norm_f32"
                    | "nemochonk_mtp_input_norm_cat_f32"
                    | "nemochonk_embed_from_dev_id_bf16"
                    | "nemochonk_sample_filtered_topp_minp"
                    | "nemochonk_clamped_relu2_f32"
                    | "nemochonk_dsa_mqa_attn_reduce_f32"
                    | "rmsnorm_f32"
                    | "gemv_fp8_e4m3_f32"
                    | "vec_add_f32"
                    | "vec_copy_f32"
                    | "qwen4_lmhead_argmax_f32"
                    | "qwen4_argmax_reduce_f32"
                    | "argmax_rows_part"
                    | "argmax_rows_reduce"
            )
        };
        let mut events: Vec<CuEvent> = Vec::new();
        let mut cur_deps: Vec<CuGraphNode> = Vec::with_capacity(4);
        let mut fork_anchor: Vec<CuGraphNode> = Vec::with_capacity(4);
        let mut branch_tips: Vec<CuGraphNode> = Vec::with_capacity(4);
        let add_event = |cur_deps: &mut Vec<CuGraphNode>, events: &mut Vec<CuEvent>| -> bool {
            let mut ev: CuEvent = std::ptr::null_mut();
            if unsafe { (self.rt.cu_event_create)(&mut ev, 0) } != 0 {
                return false;
            }
            let mut node: CuGraphNode = std::ptr::null_mut();
            let (dep, n_dep) = if cur_deps.is_empty() {
                (std::ptr::null(), 0usize)
            } else {
                (cur_deps.as_ptr(), cur_deps.len())
            };
            if unsafe { (self.rt.cu_graph_add_event_record_node.unwrap())(&mut node, graph, dep, n_dep, ev) } != 0 {
                return false;
            }
            events.push(ev);
            cur_deps.clear();
            cur_deps.push(node);
            true
        };
        if timing && !add_event(&mut cur_deps, &mut events) {
            destroy(graph);
            return None;
        }
        for it in &run.items {
            if !timing && it.dag_pre != 0 {
                if (it.dag_pre & DAG_JOIN) != 0 {
                    cur_deps.extend(branch_tips.drain(..));
                    fork_anchor.clear();
                    cur_deps.sort_unstable();
                    cur_deps.dedup();
                }
                if (it.dag_pre & DAG_FORK) != 0 {
                    fork_anchor = cur_deps.clone();
                }
                if (it.dag_pre & DAG_BRANCH) != 0 {
                    branch_tips.extend(cur_deps.drain(..));
                    cur_deps = fork_anchor.clone();
                }
            }
            ptrs.clear();
            for k in 0..it.n_args as usize {
                let (off, _) = run.arg_meta[it.arg0 as usize + k];
                ptrs.push(unsafe { run.blob.as_ptr().add(off as usize) } as *mut c_void);
            }
            let p = CuKernelNodeParams {
                func: it.func, grid_x: it.grid.0, grid_y: it.grid.1, grid_z: it.grid.2,
                block_x: it.block, block_y: 1, block_z: 1, shared_mem_bytes: it.shared,
                kernel_params: ptrs.as_mut_ptr(), extra: std::ptr::null_mut(), kern: std::ptr::null_mut(), ctx: std::ptr::null_mut(),
            };
            let mut node: CuGraphNode = std::ptr::null_mut();
            let use_pdl = pdl_port != 0 && !cur_deps.is_empty() && is_pdl_safe(it.name);
            if use_pdl {
                if unsafe { add(&mut node, graph, std::ptr::null(), 0, &p) } != 0 {
                    destroy(graph);
                    return None;
                }
                let add_deps = self.rt.cu_graph_add_dependencies_v2.unwrap();
                let to_nodes: Vec<CuGraphNode> = vec![node; cur_deps.len()];
                let edge_data: Vec<CuGraphEdgeData> = vec![
                    CuGraphEdgeData {
                        from_port: pdl_port,
                        to_port: 0,
                        dep_type: CU_GRAPH_DEPENDENCY_TYPE_PROGRAMMATIC,
                        reserved: [0; 5],
                    };
                    cur_deps.len()
                ];
                if unsafe { add_deps(graph, cur_deps.as_ptr(), to_nodes.as_ptr(), edge_data.as_ptr(), cur_deps.len()) } != 0 {
                    let def_data: Vec<CuGraphEdgeData> = vec![CuGraphEdgeData::default(); cur_deps.len()];
                    if unsafe { add_deps(graph, cur_deps.as_ptr(), to_nodes.as_ptr(), def_data.as_ptr(), cur_deps.len()) } != 0 {
                        destroy(graph);
                        return None;
                    }
                }
            } else {
                let (dep, n_dep) = if cur_deps.is_empty() {
                    (std::ptr::null(), 0usize)
                } else {
                    (cur_deps.as_ptr(), cur_deps.len())
                };
                if unsafe { add(&mut node, graph, dep, n_dep, &p) } != 0 {
                    destroy(graph);
                    return None;
                }
            }
            nodes.push(node);
            if !it.detached || timing {
                cur_deps.clear();
                cur_deps.push(node);
            }
            if timing && !add_event(&mut cur_deps, &mut events) {
                destroy(graph);
                return None;
            }
        }
        let mut exec: CuGraphExec = std::ptr::null_mut();
        if unsafe { inst(&mut exec, graph, 0) } != 0 {
            destroy(graph);
            return None;
        }
        let dims = run.items.iter().map(|it| [it.grid.0, it.grid.1, it.grid.2, it.block, it.shared]).collect();
        Some(AutoGraphEntry { graph, exec, nodes, arg_meta: run.arg_meta.clone(), blob: run.blob.clone(), dims, last_used: 0, events })
    }

    /// Test/benchmark helper to launch a specific FP8 decode WMMA kernel variant directly.
    #[doc(hidden)]
    pub fn launch_fp8_decode_wmma_variant(
        &self,
        variant: &str,
        kw: u32,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        clamp_scale: Option<f32>,
        stream: Stream,
    ) -> Result<()> {
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct SegC { w: u64, scale: u64, x: u64, y: u64, n_rows: u32, k_cols: u32, row_start: u32, is_bf16: u32 }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ArgsC { seg: [SegC; 8], n_seg: u32, total_rows: u32 }
        let mut a = ArgsC { seg: [SegC::default(); 8], n_seg: 1, total_rows: n_rows as u32 };
        a.seg[0] = SegC {
            w: self.dev_ptr(w_fp8)?,
            scale: self.dev_ptr(row_scales)?,
            x: self.dev_ptr(x)?,
            y: self.dev_ptr(y)?,
            n_rows: n_rows as u32,
            k_cols: k_cols as u32,
            row_start: 0,
            is_bf16: 0,
        };
        let mut rr = rows as u32;
        let mut cs = clamp_scale.unwrap_or(0.0);
        let is_relu = clamp_scale.is_some();
        let (kfn, grid, block, name): (Option<CuFunction>, (u32, u32, u32), u32, &'static str) = match (variant, is_relu) {
            ("n8", false) => (self.kernels.gemv_multi_wmma_n8, (a.total_rows.div_ceil(8), 1, 1), kw.clamp(1, 8) * 32, "gemv_multi_wmma_n8"),
            ("n8_nw4", false) => (self.kernels.gemv_multi_wmma_n8_nw4, (a.total_rows.div_ceil(32), 1, 1), 128, "gemv_multi_wmma_n8_nw4"),
            ("n16_nw4", false) => (self.kernels.gemv_multi_wmma_n16_nw4, (a.total_rows.div_ceil(64), 1, 1), 128, "gemv_multi_wmma_n16_nw4"),
            ("n16_nw2", false) => (self.kernels.gemv_multi_wmma_n16_nw2, (a.total_rows.div_ceil(32), 1, 1), 64, "gemv_multi_wmma_n16_nw2"),
            ("n16_sk", false) => (self.kernels.gemv_multi_wmma_n16_sk, (a.total_rows.div_ceil(16), 1, 1), kw.clamp(1, 8) * 32, "gemv_multi_wmma_n16_sk"),
            ("n16_sk", true) => (self.kernels.gemv_multi_wmma_n16_sk_relu2, (a.total_rows.div_ceil(16), 1, 1), kw.clamp(1, 8) * 32, "gemv_multi_wmma_n16_sk_relu2"),
            ("n32_nw2", false) => (self.kernels.gemv_multi_wmma_n32_nw2, (a.total_rows.div_ceil(64), 1, 1), 64, "gemv_multi_wmma_n32_nw2"),
            ("n32_nw2", true) => (self.kernels.gemv_multi_wmma_n32_nw2_relu2, (a.total_rows.div_ceil(64), 1, 1), 64, "gemv_multi_wmma_n32_nw2_relu2"),
            ("n32_nw1", false) => (self.kernels.gemv_multi_wmma_n32_nw1, (a.total_rows.div_ceil(32), 1, 1), 32, "gemv_multi_wmma_n32_nw1"),
            ("n32_nw1", true) => (self.kernels.gemv_multi_wmma_n32_nw1_relu2, (a.total_rows.div_ceil(32), 1, 1), 32, "gemv_multi_wmma_n32_nw1_relu2"),
            _ => return Err(SmallTideError::Backend { backend: "cuda", message: format!("unknown variant {variant}") }),
        };
        if is_relu {
            let mut args = [arg(&mut a), arg(&mut rr), arg(&mut cs)];
            self.launch(kfn, grid, block, &mut args, stream, name)
        } else {
            let mut args = [arg(&mut a), arg(&mut rr)];
            self.launch(kfn, grid, block, &mut args, stream, name)
        }
    }

    /// Mixes an explicit caller tag (e.g., `(layer_idx << 8) | rows`) into the current AutoGraph
    /// run hash so distinct layers keep independent `CuGraphExec` instances with baked weight
    /// pointers (eliminating ~1,000 `cuGraphExecKernelNodeSetParams` calls/step!).
    pub fn tag_auto_graph(&self, stream: Stream, tag: u64) {
        if !self.auto_graph_on || stream.0 == 0 {
            return;
        }
        let mut g = self.auto_graph.lock().unwrap();
        let run = g.pending.entry(stream.0).or_default();
        if run.items.is_empty() && run.hash == 0 {
            run.hash = 0xcbf2_9ce4_8422_2325;
        }
        run.hash ^= tag.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        run.hash = run.hash.wrapping_mul(0x0000_0100_0000_01b3);
    }

    fn set_dag_pre(&self, stream: Stream, bit: u8) {
        if !self.auto_graph_on
            || stream.0 == 0
            || env_cached("SMALLTIDE_GRAPH_FORK").map_or(false, |v| v.trim() == "0")
        {
            return;
        }
        let mut g = self.auto_graph.lock().unwrap();
        let run = g.pending.entry(stream.0).or_default();
        if run.items.is_empty() && run.hash == 0 {
            run.hash = 0xcbf2_9ce4_8422_2325;
        }
        run.next_dag_pre |= bit;
    }

    pub fn auto_graph_fork(&self, stream: Stream) {
        self.set_dag_pre(stream, DAG_FORK);
    }

    pub fn auto_graph_branch(&self, stream: Stream) {
        self.set_dag_pre(stream, DAG_BRANCH);
    }

    pub fn auto_graph_join(&self, stream: Stream) {
        self.set_dag_pre(stream, DAG_JOIN);
    }

    /// (graph replays, kernels replayed, argument updates, kernels launched eagerly, graphs built) since start.
    pub fn auto_graph_stats(&self) -> (u64, u64, u64, u64, u64) {
        let g = self.auto_graph.lock().unwrap();
        (g.stat_graph_runs, g.stat_graph_nodes, g.stat_updates, g.stat_eager, g.stat_builds)
    }
}

impl Drop for CudaBackend {
    fn drop(&mut self) {
        self.bind();
        if let Ok(g) = self.auto_graph.lock() {
            if !g.ktimes.is_empty() {
                let mut kt: Vec<_> = g.ktimes.iter().map(|(n, v)| (*n, v.0, v.1)).collect();
                kt.sort_by(|a, b| b.2.total_cmp(&a.2));
                let total: f64 = kt.iter().map(|k| k.2).sum();
                eprintln!("[graph kernel times] {total:.1} ms on the device in {} replays", g.stat_graph_runs);
                for (name, cnt, ms) in kt.iter().take(48) {
                    eprintln!("  {:<34} {:>7}x  {:>9.2} ms  ({:>7.2} us avg)", name, cnt, ms, ms * 1000.0 / *cnt as f64);
                }
            }
        }
        if let Some(b) = self.d2h_bounce.get_mut().unwrap().take() {
            unsafe {
                let _ = (self.rt.cu_mem_free_host)(b.ptr as *mut c_void);
            }
        }
        if let Some(m) = self.module.take() {
            unsafe {
                let _ = (self.rt.cu_module_unload)(m);
            }
        }
        unsafe {
            let _ = (self.rt.cu_ctx_destroy)(self.ctx);
        }
    }
}

impl ComputeBackend for CudaBackend {
    fn device_info(&self) -> Result<DeviceInfo> {
        self.bind();
        let (mut free, mut total) = (0usize, 0usize);
        check_cu(unsafe { (self.rt.cu_mem_get_info)(&mut free, &mut total) }, "cuMemGetInfo")?;
        let free = self.effective_free_vram(free, total);
        Ok(DeviceInfo {
            backend_name: "cuda",
            device_name: self.summary.name.clone(),
            arch_name: self.summary.arch_name.clone(),
            total_vram_bytes: total,
            free_vram_bytes: free,
            supports_fp8_wmma: self.summary.cc_major >= 9
                || (self.summary.cc_major == 8 && self.summary.cc_minor >= 9),
            supports_graphs: self.rt.cu_stream_begin_capture.is_some(),
        })
    }

    fn resident_vram_info(&self) -> Option<(u64, u64)> {
        CudaBackend::resident_vram_info(self)
    }

    fn alloc_device(&self, size_bytes: usize) -> Result<DeviceBuf> {
        self.bind();
        let sz = size_bytes.max(16);
        let mut ptr: CuDevicePtr = 0;
        check_cu(unsafe { (self.rt.cu_mem_alloc)(&mut ptr, sz) }, "cuMemAlloc")?;
        let id = self.alloc_id();
        self.dev_bufs.lock().unwrap().insert(
            id,
            DevEntry { ptr, size: sz, vmm_reserved: false, host_mapped_view: false },
        );
        Ok(DeviceBuf { id, offset_bytes: 0, size_bytes: sz })
    }

    fn free_device(&self, buf: DeviceBuf) -> Result<()> {
        self.flush_all_streams()?; // a collected launch may still use the buffer
        self.bind();
        if let Some(e) = self.dev_bufs.lock().unwrap().remove(&buf.id) {
            if e.host_mapped_view {
                return Ok(());
            }
            if e.vmm_reserved {
                if let Some(f) = self.rt.cu_mem_address_free {
                    check_cu(unsafe { f(e.ptr, e.size) }, "cuMemAddressFree")?;
                }
            } else {
                check_cu(unsafe { (self.rt.cu_mem_free)(e.ptr) }, "cuMemFree")?;
            }
        }
        Ok(())
    }

    fn alloc_pinned(&self, size_bytes: usize) -> Result<PinnedBuf> {
        self.bind();
        let sz = size_bytes.max(16);
        let mut ptr: *mut c_void = std::ptr::null_mut();
        check_cu(
            unsafe { (self.rt.cu_mem_host_alloc)(&mut ptr, sz, CU_MEMHOSTALLOC_PORTABLE) },
            "cuMemHostAlloc",
        )?;
        let id = self.alloc_id();
        self.pinned_bufs
            .lock()
            .unwrap()
            .insert(id, PinnedEntry { ptr: ptr as *mut u8, size: sz });
        Ok(PinnedBuf { id, size_bytes: sz })
    }

    fn alloc_host_mapped(&self, size_bytes: usize) -> Result<(DeviceBuf, PinnedBuf)> {
        self.bind();
        let sz = size_bytes.max(16);
        let mut hptr: *mut c_void = std::ptr::null_mut();
        check_cu(
            unsafe {
                (self.rt.cu_mem_host_alloc)(
                    &mut hptr,
                    sz,
                    CU_MEMHOSTALLOC_PORTABLE | CU_MEMHOSTALLOC_DEVICEMAP,
                )
            },
            "cuMemHostAlloc(DEVICEMAP)",
        )?;
        let mut dptr: CuDevicePtr = 0;
        check_cu(
            unsafe { (self.rt.cu_mem_host_get_device_pointer)(&mut dptr, hptr, 0) },
            "cuMemHostGetDevicePointer",
        )?;
        let pid = self.alloc_id();
        let did = self.alloc_id();
        self.pinned_bufs
            .lock()
            .unwrap()
            .insert(pid, PinnedEntry { ptr: hptr as *mut u8, size: sz });
        self.dev_bufs.lock().unwrap().insert(
            did,
            DevEntry { ptr: dptr, size: sz, vmm_reserved: false, host_mapped_view: true },
        );
        Ok((
            DeviceBuf { id: did, offset_bytes: 0, size_bytes: sz },
            PinnedBuf { id: pid, size_bytes: sz },
        ))
    }

    fn free_pinned(&self, buf: PinnedBuf) -> Result<()> {
        self.bind();
        if let Some(e) = self.pinned_bufs.lock().unwrap().remove(&buf.id) {
            check_cu(unsafe { (self.rt.cu_mem_free_host)(e.ptr as *mut c_void) }, "cuMemFreeHost")?;
        }
        Ok(())
    }

    unsafe fn pinned_as_mut_slice(&self, buf: PinnedBuf) -> Result<&mut [u8]> {
        let (ptr, size) = self.pinned_ptr(buf)?;
        Ok(std::slice::from_raw_parts_mut(ptr, size))
    }

    fn vmm_granularity(&self) -> Option<usize> {
        if !self.summary.supports_vmm {
            return None;
        }
        if env_cached("SMALLTIDE_KV_PAGED").map_or(false, |x| x.trim() == "0") {
            return None;
        }
        let f = self.rt.cu_mem_get_alloc_granularity?;
        self.bind();
        let prop = self.vmm_prop();
        let mut gran = 0usize;
        if unsafe { f(&mut gran, &prop, 0) } == 0 && gran > 0 {
            Some(gran)
        } else {
            None
        }
    }

    fn vmm_reserve(&self, size: usize) -> Result<DeviceBuf> {
        let f = self
            .rt
            .cu_mem_address_reserve
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm reserve".into()))?;
        self.bind();
        let mut ptr: CuDevicePtr = 0;
        check_cu(unsafe { f(&mut ptr, size, 0, 0, 0) }, "cuMemAddressReserve")?;
        let id = self.alloc_id();
        self.dev_bufs.lock().unwrap().insert(
            id,
            DevEntry { ptr, size, vmm_reserved: true, host_mapped_view: false },
        );
        Ok(DeviceBuf { id, offset_bytes: 0, size_bytes: size })
    }

    fn vmm_create(&self, size: usize) -> Result<u64> {
        let f = self
            .rt
            .cu_mem_create
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm create".into()))?;
        self.bind();
        let prop = self.vmm_prop();
        let mut handle: CuMemGenericAllocationHandle = 0;
        check_cu(unsafe { f(&mut handle, size, &prop, 0) }, "cuMemCreate")?;
        let id = self.alloc_id();
        self.vmm_handles.lock().unwrap().insert(id, (handle, size));
        Ok(id)
    }

    fn vmm_map(&self, va: DeviceBuf, offset: usize, handle: u64) -> Result<()> {
        let f_map = self
            .rt
            .cu_mem_map
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm map".into()))?;
        let f_acc = self
            .rt
            .cu_mem_set_access
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm set access".into()))?;
        self.bind();
        let base = self.dev_ptr(va)?;
        let (h, size) = *self
            .vmm_handles
            .lock()
            .unwrap()
            .get(&handle)
            .ok_or_else(|| SmallTideError::Backend {
                backend: "cuda",
                message: format!("invalid VMM handle {handle}"),
            })?;
        check_cu(unsafe { f_map(base + offset as u64, size, 0, h, 0) }, "cuMemMap")?;
        let desc = CuMemAccessDesc {
            location: CuMemLocation { loc_type: 1, id: self.device },
            flags: 3, // CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        };
        check_cu(unsafe { f_acc(base + offset as u64, size, &desc, 1) }, "cuMemSetAccess")
    }

    fn vmm_unmap(&self, va: DeviceBuf, offset: usize, size: usize) -> Result<()> {
        let f = self
            .rt
            .cu_mem_unmap
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm unmap".into()))?;
        self.bind();
        let base = self.dev_ptr(va)?;
        check_cu(unsafe { f(base + offset as u64, size) }, "cuMemUnmap")
    }

    fn vmm_release(&self, handle: u64) -> Result<()> {
        let f = self
            .rt
            .cu_mem_release
            .ok_or_else(|| SmallTideError::Unsupported("cuda vmm release".into()))?;
        self.bind();
        if let Some((h, _size)) = self.vmm_handles.lock().unwrap().remove(&handle) {
            check_cu(unsafe { f(h) }, "cuMemRelease")?;
        }
        Ok(())
    }

    fn stream_wait_value_ge(&self, stream: Stream, flag: DeviceBuf, value: u32) -> Result<()> {
        let f = self
            .rt
            .cu_stream_wait_value32
            .ok_or_else(|| SmallTideError::Unsupported("cuStreamWaitValue32".into()))?;
        self.bind();
        let s = self.raw_stream(stream)?;
        let ptr = self.dev_ptr(flag)?;
        // CU_STREAM_WAIT_VALUE_GEQ = 0x0 (0x1 is EQ, which deadlocks if the ticket advances).
        check_cu(unsafe { f(s, ptr, value, 0x0) }, "cuStreamWaitValue32")
    }

    fn rescue_write_route(
        &self,
        dst: DeviceBuf,
        src: DeviceBuf,
        n_words: usize,
        sentinel_idx: usize,
        ticket: u32,
        stream: Stream,
    ) -> Result<()> {
        let (mut d, mut s) = (self.dev_ptr(dst)?, self.dev_ptr(src)?);
        let (mut nw, mut si, mut tk) = (n_words as u32, sentinel_idx as u32, ticket);
        let mut args = [arg(&mut d), arg(&mut s), arg(&mut nw), arg(&mut si), arg(&mut tk)];
        self.launch(self.kernels.rescue_write_route, (1, 1, 1), 32, &mut args, stream, "rescue_write_route")
    }

    fn rescue_apply_patch(
        &self,
        slot_table: DeviceBuf,
        patch_hdr: DeviceBuf,
        full_table: DeviceBuf,
        total_entries: usize,
        probe: Option<DeviceBuf>,
        layer_id: usize,
        ticket: u32,
        stream: Stream,
    ) -> Result<()> {
        let (mut st, mut ph, mut ft, mut pr) = (
            self.dev_ptr(slot_table)?,
            self.dev_ptr(patch_hdr)?,
            self.dev_ptr(full_table)?,
            self.opt_dev_ptr(probe)?,
        );
        let (mut te, mut lid, mut tk) = (total_entries as u32, layer_id as u32, ticket);
        let mut args = [
            arg(&mut st),
            arg(&mut ph),
            arg(&mut ft),
            arg(&mut te),
            arg(&mut pr),
            arg(&mut lid),
            arg(&mut tk),
        ];
        self.launch(self.kernels.rescue_apply_patch, (1, 1, 1), 256, &mut args, stream, "rescue_apply_patch")
    }

    fn rescue_wait_and_patch(
        &self,
        slot_table: DeviceBuf,
        flag: DeviceBuf,
        ticket: u32,
        patch_hdr: DeviceBuf,
        full_table: DeviceBuf,
        total_entries: usize,
        probe: Option<DeviceBuf>,
        layer_id: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut st, mut fl, mut ph, mut ft, mut pr) = (
            self.dev_ptr(slot_table)?,
            self.dev_ptr(flag)?,
            self.dev_ptr(patch_hdr)?,
            self.dev_ptr(full_table)?,
            self.opt_dev_ptr(probe)?,
        );
        let (mut tk, mut te, mut lid) = (ticket, total_entries as u32, layer_id as u32);
        let mut args = [
            arg(&mut st),
            arg(&mut fl),
            arg(&mut tk),
            arg(&mut ph),
            arg(&mut ft),
            arg(&mut te),
            arg(&mut pr),
            arg(&mut lid),
        ];
        self.launch(self.kernels.rescue_wait_and_patch, (1, 1, 1), 256, &mut args, stream, "rescue_wait_and_patch")
    }

    fn create_stream(&self, _kind: QueueKind) -> Result<Stream> {
        self.bind();
        let mut s: CuStream = std::ptr::null_mut();
        check_cu(unsafe { (self.rt.cu_stream_create)(&mut s, CU_STREAM_NON_BLOCKING) }, "cuStreamCreate")?;
        let id = self.alloc_id();
        self.streams.lock().unwrap().insert(id, StreamEntry(s));
        Ok(Stream(id))
    }

    fn destroy_stream(&self, stream: Stream) -> Result<()> {
        self.bind();
        if let Some(e) = self.streams.lock().unwrap().remove(&stream.0) {
            check_cu(unsafe { (self.rt.cu_stream_destroy)(e.0) }, "cuStreamDestroy")?;
        }
        Ok(())
    }

    fn create_event(&self) -> Result<Event> {
        self.bind();
        let mut ev: CuEvent = std::ptr::null_mut();
        check_cu(unsafe { (self.rt.cu_event_create)(&mut ev, CU_EVENT_DISABLE_TIMING) }, "cuEventCreate")?;
        let id = self.alloc_id();
        self.events.lock().unwrap().insert(id, EventEntry(ev));
        Ok(Event(id))
    }

    fn destroy_event(&self, event: Event) -> Result<()> {
        self.bind();
        if let Some(e) = self.events.lock().unwrap().remove(&event.0) {
            check_cu(unsafe { (self.rt.cu_event_destroy)(e.0) }, "cuEventDestroy")?;
        }
        Ok(())
    }

    fn record_event(&self, event: Event, stream: Stream) -> Result<()> {
        self.bind();
        let (ev, s) = (self.raw_event(event)?, self.raw_stream(stream)?);
        check_cu(unsafe { (self.rt.cu_event_record)(ev, s) }, "cuEventRecord")
    }

    fn stream_wait_event(&self, stream: Stream, event: Event) -> Result<()> {
        self.bind();
        let (ev, s) = (self.raw_event(event)?, self.raw_stream(stream)?);
        check_cu(unsafe { (self.rt.cu_stream_wait_event)(s, ev, 0) }, "cuStreamWaitEvent")
    }

    fn sync_event(&self, event: Event) -> Result<()> {
        self.bind();
        let ev = self.raw_event(event)?;
        check_cu(unsafe { (self.rt.cu_event_synchronize)(ev) }, "cuEventSynchronize")
    }

    fn query_event(&self, event: Event) -> Result<bool> {
        self.bind();
        let ev = self.raw_event(event)?;
        let code = unsafe { (self.rt.cu_event_query)(ev) };
        match code {
            0 => Ok(true),
            CUDA_ERROR_NOT_READY => Ok(false),
            other => check_cu(other, "cuEventQuery").map(|_| false),
        }
    }

    fn sync_stream(&self, stream: Stream) -> Result<()> {
        self.bind();
        let s = self.raw_stream(stream)?;
        let t0 = std::time::Instant::now();
        let r = check_cu(unsafe { (self.rt.cu_stream_synchronize)(s) }, "cuStreamSynchronize");
        self.stat_sync_ns.fetch_add(t0.elapsed().as_nanos() as u64, Ordering::Relaxed);
        self.stat_syncs.fetch_add(1, Ordering::Relaxed);
        r
    }

    fn seg_mark(&self, label: &'static str, stream: Stream) {
        if !self.has_seg_timer.load(Ordering::Relaxed) {
            return;
        }
        let mut g = self.seg_timer.lock().unwrap();
        let Some(t) = g.as_mut() else { return };
        if t.marks.len() + 1 >= t.events.len() {
            self.flush_segments(t);
        }
        if let Ok(s) = self.raw_stream(stream) {
            let i = t.marks.len();
            unsafe { let _ = (self.rt.cu_event_record)(t.events[i], s); }
            t.marks.push(label);
        }
    }

    fn memcpy_d2h_async(
        &self,
        dst: PinnedBuf,
        dst_offset: usize,
        src: DeviceBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.bind();
        let (hptr, _) = self.pinned_ptr(dst)?;
        let dptr = self.dev_ptr(src)? + src_offset as u64;
        let s = self.raw_stream(stream)?;
        check_cu(
            unsafe { (self.rt.cu_memcpy_d2h_async)(hptr.add(dst_offset) as *mut c_void, dptr, len, s) },
            "cuMemcpyDtoHAsync",
        )
    }

    fn memcpy_d2d_async(
        &self,
        dst: DeviceBuf,
        dst_offset: usize,
        src: DeviceBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.bind();
        let dp = self.dev_ptr(dst)? + dst_offset as u64;
        let sp = self.dev_ptr(src)? + src_offset as u64;
        let s = self.raw_stream(stream)?;
        check_cu(unsafe { (self.rt.cu_memcpy_d2d_async)(dp, sp, len, s) }, "cuMemcpyDtoDAsync")
    }

    fn memcpy_h2d_async(
        &self,
        dst: DeviceBuf,
        dst_offset: usize,
        src: PinnedBuf,
        src_offset: usize,
        len: usize,
        stream: Stream,
    ) -> Result<()> {
        if len == 0 {
            return Ok(());
        }
        self.bind();
        let (hptr, _) = self.pinned_ptr(src)?;
        let dptr = self.dev_ptr(dst)? + dst_offset as u64;
        let s = self.raw_stream(stream)?;
        check_cu(
            unsafe { (self.rt.cu_memcpy_h2d_async)(dptr, hptr.add(src_offset) as *const c_void, len, s) },
            "cuMemcpyHtoDAsync",
        )
    }

    fn memcpy_d2h_sync(
        &self,
        dst: &mut [u8],
        src: DeviceBuf,
        src_offset: usize,
        stream: Stream,
    ) -> Result<()> {
        if dst.is_empty() {
            return self.sync_stream(stream);
        }
        // Single-sync stream-ordered bounce for small readbacks (<= 16 KiB: argmax, scalar status,
        // and multi-row `logits_filter_rows` payloads up to 8 KiB for `m = 4` verify).
        // Larger D2H copies (> 16 KiB, e.g. 131 KiB+ logits) sync `stream` FIRST so a queued
        // Copy-Engine D2H waiting on `compute_stream` can never block `copy_stream`'s concurrent
        // H2D DMAs during mapped-doorbell execution on WDDM.
        const MAX_INLINE_BOUNCE_BYTES: usize = 24576;
        if dst.len() <= MAX_INLINE_BOUNCE_BYTES {
            self.bind();
            {
                let mut guard = self.d2h_bounce.lock().unwrap();
                if guard.as_ref().map_or(true, |b| b.cap < dst.len()) {
                    let need = 64 * 1024;
                    let mut hptr: *mut c_void = std::ptr::null_mut();
                    let r = unsafe { (self.rt.cu_mem_host_alloc)(&mut hptr, need, CU_MEMHOSTALLOC_PORTABLE) };
                    if r == 0 && !hptr.is_null() {
                        if let Some(old) = guard.replace(D2hBounce { ptr: hptr as *mut u8, cap: need }) {
                            unsafe {
                                let _ = (self.rt.cu_mem_free_host)(old.ptr as *mut c_void);
                            }
                        }
                    }
                }
            }
            self.flush_all_streams()?;
            let dptr = self.dev_ptr(src)? + src_offset as u64;
            let s = self.raw_stream(stream)?;
            let guard = self.d2h_bounce.lock().unwrap();
            if let Some(b) = guard.as_ref().filter(|b| b.cap >= dst.len()) {
                check_cu(
                    unsafe { (self.rt.cu_memcpy_d2h_async)(b.ptr as *mut c_void, dptr, dst.len(), s) },
                    "cuMemcpyDtoHAsync(bounce)",
                )?;
                self.sync_stream(stream)?;
                unsafe {
                    std::ptr::copy_nonoverlapping(b.ptr, dst.as_mut_ptr(), dst.len());
                }
                return Ok(());
            }
        }
        self.flush_all_streams()?;
        self.bind();
        let dptr = self.dev_ptr(src)? + src_offset as u64;
        self.sync_stream(stream)?;
        check_cu(
            unsafe { (self.rt.cu_memcpy_d2h)(dst.as_mut_ptr() as *mut c_void, dptr, dst.len()) },
            "cuMemcpyDtoH",
        )
    }

    fn begin_graph_capture(&self, stream: Stream) -> Result<()> {
        let f = self
            .rt
            .cu_stream_begin_capture
            .ok_or_else(|| SmallTideError::Unsupported("cuda graph capture".into()))?;
        self.bind();
        let s = self.raw_stream(stream)?;
        check_cu(unsafe { f(s, CU_STREAM_CAPTURE_MODE_GLOBAL) }, "cuStreamBeginCapture")
    }

    fn end_graph_capture(&self, stream: Stream) -> Result<Graph> {
        let f_end = self
            .rt
            .cu_stream_end_capture
            .ok_or_else(|| SmallTideError::Unsupported("cuda graph end".into()))?;
        let f_inst = self
            .rt
            .cu_graph_instantiate
            .ok_or_else(|| SmallTideError::Unsupported("cuda graph instantiate".into()))?;
        self.bind();
        let s = self.raw_stream(stream)?;
        let mut graph = std::ptr::null_mut();
        check_cu(unsafe { f_end(s, &mut graph) }, "cuStreamEndCapture")?;
        let mut exec: CuGraphExec = std::ptr::null_mut();
        let res = check_cu(unsafe { f_inst(&mut exec, graph, 0) }, "cuGraphInstantiateWithFlags");
        if let Some(f_del) = self.rt.cu_graph_destroy {
            unsafe {
                let _ = f_del(graph);
            }
        }
        res?;
        let id = self.alloc_id();
        self.graphs.lock().unwrap().insert(id, GraphEntry(exec));
        Ok(Graph(id))
    }

    fn launch_graph(&self, graph: Graph, stream: Stream) -> Result<()> {
        let f = self
            .rt
            .cu_graph_launch
            .ok_or_else(|| SmallTideError::Unsupported("cuda graph launch".into()))?;
        self.bind();
        let s = self.raw_stream(stream)?;
        let exec = self
            .graphs
            .lock()
            .unwrap()
            .get(&graph.0)
            .map(|g| g.0)
            .ok_or_else(|| SmallTideError::Backend {
                backend: "cuda",
                message: format!("invalid Graph id {}", graph.0),
            })?;
        self.launch_epoch.fetch_add(1, Ordering::Relaxed);
        check_cu(unsafe { f(exec, s) }, "cuGraphLaunch")
    }

    fn destroy_graph(&self, graph: Graph) -> Result<()> {
        self.bind();
        if let Some(e) = self.graphs.lock().unwrap().remove(&graph.0) {
            if let Some(f) = self.rt.cu_graph_exec_destroy {
                check_cu(unsafe { f(e.0) }, "cuGraphExecDestroy")?;
            }
        }
        Ok(())
    }

    fn take_host_stats(&self) -> (u64, f64, u64, f64) {
        CudaBackend::take_host_stats(self)
    }

    fn set_kernel_timing(&self, on: bool) -> Result<()> {
        CudaBackend::set_kernel_timing(self, on)
    }

    fn take_kernel_times(&self) -> Vec<(&'static str, u64, f64)> {
        CudaBackend::take_kernel_times(self)
    }

    fn set_segment_timing(&self, on: bool) -> Result<()> {
        CudaBackend::set_segment_timing(self, on)
    }

    fn take_segment_times(&self) -> Vec<(&'static str, u64, f64)> {
        CudaBackend::take_segment_times(self)
    }

    #[allow(clippy::too_many_arguments)]
    fn qwen4_lmhead_argmax(
        &self,
        out_token: DeviceBuf,
        out_val: DeviceBuf,
        part_val: DeviceBuf,
        part_idx: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        vocab: usize,
        k_cols: usize,
        chunk_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0
            || rows > 8
            || vocab == 0
            || k_cols == 0
            || k_cols > 4096
            || k_cols % 16 != 0
            || chunk_cols < 4
            || chunk_cols % 4 != 0
            || self.kernels.qwen4_lmhead_argmax_f32.is_none()
            || self.kernels.qwen4_argmax_reduce_f32.is_none()
        {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_lmhead_argmax unavailable (rows={rows}, vocab={vocab}, k_cols={k_cols}, chunk_cols={chunk_cols})"
            )));
        }
        let mut n_chunks = vocab.div_ceil(chunk_cols) as u32;
        let (mut pot, mut pov, mut ppv, mut ppi, mut px, mut pw, mut psc) = (
            self.dev_ptr(out_token)?,
            self.dev_ptr(out_val)?,
            self.dev_ptr(part_val)?,
            self.dev_ptr(part_idx)?,
            self.dev_ptr(x)?,
            self.dev_ptr(w_fp8)?,
            self.dev_ptr(row_scales)?,
        );
        let (mut nr, mut nv, mut nk, mut nc) = (
            rows as u32,
            vocab as u32,
            k_cols as u32,
            chunk_cols as u32,
        );
        let mut args = [
            arg(&mut ppv), arg(&mut ppi), arg(&mut px), arg(&mut pw), arg(&mut psc),
            arg(&mut nr), arg(&mut nv), arg(&mut nk), arg(&mut nc),
        ];
        self.launch(
            self.kernels.qwen4_lmhead_argmax_f32,
            (n_chunks, 1, 1),
            128,
            &mut args,
            stream,
            "qwen4_lmhead_argmax_f32",
        )?;
        let mut rargs = [arg(&mut pot), arg(&mut pov), arg(&mut ppv), arg(&mut ppi), arg(&mut nr), arg(&mut n_chunks)];
        self.launch(
            self.kernels.qwen4_argmax_reduce_f32,
            (rows as u32, 1, 1),
            32,
            &mut rargs,
            stream,
            "qwen4_argmax_reduce_f32",
        )
    }

    fn qwen4_publish_route_mapped(
        &self,
        route: DeviceBuf,
        mapped_step: DeviceBuf,
        layer: usize,
        rows: usize,
        seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 || self.kernels.qwen4_route_publish_f32.is_none() {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_publish_route_mapped unavailable (rows={rows})"
            )));
        }
        let (mut pm, mut pr) = (self.dev_ptr(mapped_step)?, self.dev_ptr(route)?);
        let (mut lay, mut nr, mut sq) = (layer as u32, rows as u32, seq);
        let mut args = [arg(&mut pm), arg(&mut pr), arg(&mut lay), arg(&mut nr), arg(&mut sq)];
        self.launch(
            self.kernels.qwen4_route_publish_f32,
            (1, 1, 1),
            32,
            &mut args,
            stream,
            "qwen4_route_publish_f32",
        )
    }

    fn qwen4_publish_tokens_mapped(
        &self,
        argmax_ids: DeviceBuf,
        argmax_vals: DeviceBuf,
        mapped_final: DeviceBuf,
        rows: usize,
        seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 || self.kernels.qwen4_token_publish_f32.is_none() {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_publish_tokens_mapped unavailable (rows={rows})"
            )));
        }
        let (mut pm, mut pa, mut pv) = (
            self.dev_ptr(mapped_final)?,
            self.dev_ptr(argmax_ids)?,
            self.dev_ptr(argmax_vals)?,
        );
        let (mut nr, mut sq) = (rows as u32, seq);
        let mut args = [arg(&mut pm), arg(&mut pa), arg(&mut pv), arg(&mut nr), arg(&mut sq)];
        self.launch(
            self.kernels.qwen4_token_publish_f32,
            (1, 1, 1),
            32,
            &mut args,
            stream,
            "qwen4_token_publish_f32",
        )
    }

    fn qwen4_doorbell_publish(
        &self,
        mapped_ring: DeviceBuf,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        x_mixed: DeviceBuf,
        layer: usize,
        rows: usize,
        hidden: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 || hidden > 2048 || self.kernels.qwen4_doorbell_publish_f32.is_none() {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_doorbell_publish unavailable (rows={rows}, hidden={hidden})"
            )));
        }
        let (mut pm, mut pr, mut ps, mut px) = (
            self.dev_ptr(mapped_ring)?,
            self.dev_ptr(route)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(x_mixed)?,
        );
        let (mut lay, mut nr, mut h, mut sq) = (layer as u32, rows as u32, hidden as u32, step_seq);
        let mut args = [
            arg(&mut pm),
            arg(&mut pr),
            arg(&mut ps),
            arg(&mut px),
            arg(&mut lay),
            arg(&mut nr),
            arg(&mut h),
            arg(&mut sq),
        ];
        self.launch(
            self.kernels.qwen4_doorbell_publish_f32,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "qwen4_doorbell_publish_f32",
        )
    }

    fn qwen4_doorbell_wait_scatter(
        &self,
        moe_tmp: DeviceBuf,
        mapped_ring: DeviceBuf,
        d_mc_vram: Option<DeviceBuf>,
        layer: usize,
        hidden: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if hidden > 2048 || self.kernels.qwen4_doorbell_wait_scatter_f32.is_none() {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_doorbell_wait_scatter unavailable (hidden={hidden})"
            )));
        }
        let (mut pt, mut pm, mut pmc) = (
            self.dev_ptr(moe_tmp)?,
            self.dev_ptr(mapped_ring)?,
            self.opt_dev_ptr(d_mc_vram)?,
        );
        let (mut lay, mut h, mut sq) = (layer as u32, hidden as u32, step_seq);
        let mut args = [arg(&mut pt), arg(&mut pm), arg(&mut pmc), arg(&mut lay), arg(&mut h), arg(&mut sq)];
        self.launch(
            self.kernels.qwen4_doorbell_wait_scatter_f32,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "qwen4_doorbell_wait_scatter_f32",
        )
    }

    fn qwen4_router_doorbell_group_256(
        &self,
        desc: DeviceBuf,
        route: DeviceBuf,
        router_logits: DeviceBuf,
        slot_table: DeviceBuf,
        xscratch: DeviceBuf,
        x: DeviceBuf,
        mapped_ring: DeviceBuf,
        num_experts: usize,
        rows: usize,
        hidden: usize,
        norm_topk_prob: bool,
        skip_x16: bool,
        layer: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 || hidden > 2048 || num_experts > 256 || self.kernels.qwen4_router_doorbell_group_256.is_none() {
            return Err(SmallTideError::Unsupported(format!(
                "qwen4_router_doorbell_group_256 unavailable (rows={rows}, hidden={hidden}, ne={num_experts})"
            )));
        }
        let (mut w, mut pr, mut rt, mut rl, mut stb) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            self.dev_ptr(router_logits)?,
            self.dev_ptr(slot_table)?,
        );
        let (mut xo, mut xi, mut pm) = (
            self.dev_ptr(xscratch)?,
            self.dev_ptr(x)?,
            self.dev_ptr(mapped_ring)?,
        );
        let (mut ne, mut nr, mut h, mut norm_flag, mut lay, mut sq) = (
            num_experts as u32,
            rows as u32,
            hidden as u32,
            (norm_topk_prob as u32) | ((skip_x16 as u32) << 1),
            layer as u32,
            step_seq,
        );
        let mut args = [
            arg(&mut w), arg(&mut pr), arg(&mut rt), arg(&mut rl), arg(&mut stb),
            arg(&mut xo), arg(&mut xi), arg(&mut pm),
            arg(&mut ne), arg(&mut nr), arg(&mut h), arg(&mut norm_flag), arg(&mut lay), arg(&mut sq),
        ];
        self.launch(
            self.kernels.qwen4_router_doorbell_group_256,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "qwen4_router_doorbell_group_256",
        )
    }

    fn qwen4_moe_dispatch_grouped_256(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        xscratch: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        mp: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 16 {
            return Err(SmallTideError::Backend { backend: "cuda", message: format!("qwen4_moe_dispatch_grouped_256: {rows} rows") });
        }
        let w = self.dev_ptr(desc)?;
        let pr = self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?;
        let n_work = (rows * 8) as u32;
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 0.0f32, 0.0f32);
        let mut args = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(64), 1), 128, &mut args, stream, "moe_w13_grouped_wmma2")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
        let mut args2 = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(64), 1), 128, &mut args2, stream, "moe_w2_grouped_wmma2")
    }

    fn device_address(&self, buf: DeviceBuf) -> Result<u64> {
        self.dev_ptr(buf)
    }

    fn rms_norm(&self, out: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut o, mut xx, mut w) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(weight)?);
        let (mut h, mut e) = (hidden as u32, eps);
        let mut args = [arg(&mut o), arg(&mut xx), arg(&mut w), arg(&mut h), arg(&mut e)];
        let threads = if rows == 1 { 1024 } else { 256 };
        self.launch(self.kernels.rmsnorm_f32, (rows as u32, 1, 1), threads, &mut args, stream, "rmsnorm_f32")
    }

    fn matmul(&self, out: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, weight_dtype: DType, m: usize, n: usize, k: usize, stream: Stream) -> Result<()> {
        if m != 1 || weight_dtype != DType::FP8E4M3 {
            return Err(SmallTideError::Unsupported(format!(
                "CudaBackend::matmul currently implements m=1 FP8E4M3 (got m={m}, dtype={weight_dtype:?})"
            )));
        }
        let (mut y, mut xx, mut w, mut sc) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(weight)?, 0u64);
        let (mut nn, mut kk) = (n as u32, k as u32);
        let mut args = [arg(&mut y), arg(&mut xx), arg(&mut w), arg(&mut sc), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.gemv_fp8_e4m3_f32, (nn.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_fp8_e4m3_f32")
    }

    fn gemv_fp8(&self, out: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut y, mut xx, mut w, mut sc) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
        let (mut nn, mut kk) = (n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut y), arg(&mut xx), arg(&mut w), arg(&mut sc), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.gemv_fp8_e4m3_f32, (nn.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_fp8_e4m3_f32")
    }

    fn gemv_bf16(&self, out: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut y, mut xx, mut w) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w_bf16)?);
        let (mut nn, mut kk) = (n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut y), arg(&mut xx), arg(&mut w), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.gemv_bf16_f32, (nn.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_bf16_f32")
    }

    fn gemv_f32(&self, out: DeviceBuf, x: DeviceBuf, w_f32: DeviceBuf, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut y, mut xx, mut w) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w_f32)?);
        let (mut nn, mut kk) = (n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut y), arg(&mut xx), arg(&mut w), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.gemv_f32, (nn.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_f32")
    }

    fn moe_swiglu_indirect(
        &self, out: DeviceBuf, x: DeviceBuf, expert_pool: DeviceBuf, slot_table: DeviceBuf,
        topk_ids: DeviceBuf, topk_weights: DeviceBuf, params: MoeDispatchParams, stream: Stream,
    ) -> Result<()> {
        let mid_buf = self.alloc_device(params.top_k * params.intermediate_size * 4)?;
        let res = self.moe_swiglu_indirect_with_scratch(out, mid_buf, x, expert_pool, slot_table, topk_ids, topk_weights, params, stream);
        let _ = self.sync_stream(stream);
        let _ = self.free_device(mid_buf);
        res
    }

    fn moe_swiglu_indirect_with_scratch(
        &self, out: DeviceBuf, mid_scratch: DeviceBuf, x: DeviceBuf, expert_pool: DeviceBuf,
        slot_table: DeviceBuf, topk_ids: DeviceBuf, topk_weights: DeviceBuf, params: MoeDispatchParams, stream: Stream,
    ) -> Result<()> {
        if params.batch_size != 1 {
            return Err(SmallTideError::Unsupported("moe_swiglu_indirect: batch_size != 1".into()));
        }
        let (mut mid, mut o, mut xx, mut pool, mut slots, mut ids, mut w) = (
            self.dev_ptr(mid_scratch)?, self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(expert_pool)?,
            self.dev_ptr(slot_table)?, self.dev_ptr(topk_ids)?, self.dev_ptr(topk_weights)?,
        );
        let (mut st, mut h, mut ff, mut gcap, mut ucap, mut k) = (
            params.expert_stride_bytes as u64, params.hidden_size as u32, params.intermediate_size as u32,
            4.0f32, 25.0f32, params.top_k as u32,
        );
        let mut p1 = [arg(&mut mid), arg(&mut xx), arg(&mut pool), arg(&mut slots), arg(&mut ids), arg(&mut st), arg(&mut h), arg(&mut ff), arg(&mut gcap), arg(&mut ucap)];
        self.launch(self.kernels.moe_w13_swiglu_indirect, (ff.div_ceil(4), k, 1), 128, &mut p1, stream, "moe_w13_swiglu_indirect")?;
        let mut p2 = [arg(&mut o), arg(&mut mid), arg(&mut pool), arg(&mut slots), arg(&mut ids), arg(&mut w), arg(&mut st), arg(&mut h), arg(&mut ff), arg(&mut k)];
        self.launch(self.kernels.moe_w2_accum_indirect, (h.div_ceil(4), 1, 1), 128, &mut p2, stream, "moe_w2_accum_indirect")
    }

    fn router_topk8(&self, topk_ids: DeviceBuf, topk_weights: DeviceBuf, x: DeviceBuf, gate_w: DeviceBuf, gate_b: Option<DeviceBuf>, hidden_size: usize, route_scale: f32, stream: Stream) -> Result<()> {
        let (mut ids, mut w, mut xx, mut gw, mut gb) = (
            self.dev_ptr(topk_ids)?, self.dev_ptr(topk_weights)?, self.dev_ptr(x)?, self.dev_ptr(gate_w)?, self.opt_dev_ptr(gate_b)?,
        );
        let (mut h, mut rs) = (hidden_size as u32, route_scale);
        let mut args = [arg(&mut ids), arg(&mut w), arg(&mut xx), arg(&mut gw), arg(&mut gb), arg(&mut h), arg(&mut rs)];
        self.launch(self.kernels.router_topk8_f32, (1, 1, 1), 128, &mut args, stream, "router_topk8_f32")
    }

    fn sconv_k4_decode(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, stream: Stream) -> Result<()> {
        let (mut o, mut st, mut xx, mut w, mut dyn_) = (
            self.dev_ptr(out)?, self.dev_ptr(state)?, self.dev_ptr(x)?, self.dev_ptr(weight)?, self.opt_dev_ptr(dyn_taps)?,
        );
        let (mut d, mut hd) = (dim as u32, head_dim as u32);
        let mut args = [arg(&mut o), arg(&mut st), arg(&mut xx), arg(&mut w), arg(&mut dyn_), arg(&mut d), arg(&mut hd)];
        self.launch(self.kernels.sconv_k4_decode_f32, (d.div_ceil(256), 1, 1), 256, &mut args, stream, "sconv_k4_decode_f32")
    }

    fn head_l2_clip(&self, x: DeviceBuf, scale: Option<DeviceBuf>, n_heads: usize, head_dim: usize, threshold: f32, stream: Stream) -> Result<()> {
        let (mut xx, mut sc) = (self.dev_ptr(x)?, self.opt_dev_ptr(scale)?);
        let (mut nh, mut hd, mut thr) = (n_heads as u32, head_dim as u32, threshold);
        let mut args = [arg(&mut xx), arg(&mut sc), arg(&mut nh), arg(&mut hd), arg(&mut thr)];
        self.launch(self.kernels.head_l2_clip_f32, (nh, 1, 1), 128, &mut args, stream, "head_l2_clip_f32")
    }

    fn value_norm_no_gamma(&self, v: DeviceBuf, n_kv_heads: usize, head_dim: usize, eps: f32, stream: Stream) -> Result<()> {
        let mut vv = self.dev_ptr(v)?;
        let (mut nh, mut hd, mut e) = (n_kv_heads as u32, head_dim as u32, eps);
        let mut args = [arg(&mut vv), arg(&mut nh), arg(&mut hd), arg(&mut e)];
        self.launch(self.kernels.value_norm_no_gamma_f32, (nh, 1, 1), 128, &mut args, stream, "value_norm_no_gamma_f32")
    }

    fn rel_table(&self, table: DeviceBuf, r: DeviceBuf, rel_proj: DeviceBuf, n_heads: usize, rel_extent: usize, stream: Stream) -> Result<()> {
        let (mut t, mut rr, mut pr) = (self.dev_ptr(table)?, self.dev_ptr(r)?, self.dev_ptr(rel_proj)?);
        let (mut nh, mut ext) = (n_heads as u32, rel_extent as u32);
        let mut args = [arg(&mut t), arg(&mut rr), arg(&mut pr), arg(&mut nh), arg(&mut ext)];
        // kernels/inkling2_ops.cuh REL_ROWS = 256 row-heads per block
        self.launch(self.kernels.rel_table_f32, (ext.div_ceil(128), nh.div_ceil(256), 1), 128, &mut args, stream, "rel_table_f32")
    }

    fn kv_store_fp8_decode(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, n_kv_heads: usize, max_seq: usize, head_dim: usize, slot_pos: usize, stream: Stream) -> Result<()> {
        let (mut kc, mut ks, mut vc, mut vs, mut ki, mut vi) = (
            self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?, self.dev_ptr(k_in)?, self.dev_ptr(v_in)?,
        );
        let (mut nkv, mut ms, mut hd, mut sp) = (n_kv_heads as u32, max_seq as u32, head_dim as u32, slot_pos as u32);
        let mut args = [arg(&mut kc), arg(&mut ks), arg(&mut vc), arg(&mut vs), arg(&mut ki), arg(&mut vi), arg(&mut nkv), arg(&mut ms), arg(&mut hd), arg(&mut sp)];
        self.launch(self.kernels.kv_store_fp8_decode, (nkv, 1, 1), hd, &mut args, stream, "kv_store_fp8_decode")
    }

    fn flash_decode_fp8(&self, out: DeviceBuf, partial_out: DeviceBuf, partial_m: DeviceBuf, partial_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sink_logit: Option<DeviceBuf>, params: FlashDecodeParams, stream: Stream) -> Result<()> {
        let (mut o, mut po, mut pm, mut pl, mut qq) = (self.dev_ptr(out)?, self.dev_ptr(partial_out)?, self.dev_ptr(partial_m)?, self.dev_ptr(partial_l)?, self.dev_ptr(q)?);
        let (mut kc, mut ks, mut vc, mut vs, mut rel, mut sink, mut pt) = (
            self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?,
            self.opt_dev_ptr(rel_table)?, self.opt_dev_ptr(sink_logit)?, self.opt_dev_ptr(params.page_table)?,
        );
        let (mut nq, mut nkv, mut ms, mut qpos, mut rext, mut loc, mut splits, mut isd, mut win, mut vq4) = (
            params.n_q_heads as u32, params.n_kv_heads as u32, params.max_seq as u32, params.q_pos as u32,
            params.rel_extent as u32, params.is_local as u32, params.num_splits as u32, params.inv_sqrt_d,
            params.window as u32, params.v_q4 as u32,
        );
        let mut p1 = [
            arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut qq), arg(&mut kc), arg(&mut ks), arg(&mut vc), arg(&mut vs),
            arg(&mut rel), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut qpos), arg(&mut rext), arg(&mut loc),
            arg(&mut splits), arg(&mut isd), arg(&mut win), arg(&mut pt), arg(&mut vq4),
        ];
        self.launch(self.kernels.flash_decode_fp8_split, (nkv, splits, 1), 128, &mut p1, stream, "flash_decode_fp8_split")?;
        let mut p2 = [arg(&mut o), arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut sink), arg(&mut nq), arg(&mut splits)];
        self.launch(self.kernels.flash_decode_fp8_reduce, (nq, 1, 1), 32, &mut p2, stream, "flash_decode_fp8_reduce")
    }

    fn gate_attn_sigmoid_mul(&self, out: DeviceBuf, attn: DeviceBuf, gate: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut a, mut g, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(attn)?, self.dev_ptr(gate)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut a), arg(&mut g), arg(&mut nn)];
        let (gx, bx) = if nn % 4 == 0 { ((nn / 4).div_ceil(128), 128u32) } else { (nn.div_ceil(256), 256u32) };
        self.launch(self.kernels.gate_attn_sigmoid_mul_f32, (gx, 1, 1), bx, &mut args, stream, "gate_attn_sigmoid_mul_f32")
    }

    fn attn_res_mix(&self, out: DeviceBuf, blocks: Option<DeviceBuf>, cur: DeviceBuf, queries: DeviceBuf, num_blocks: usize, num_queries: usize, hidden: usize, eps: f32, normalize_values: bool, stream: Stream) -> Result<()> {
        let (mut o, mut b, mut c, mut q) = (self.dev_ptr(out)?, self.opt_dev_ptr(blocks)?, self.dev_ptr(cur)?, self.dev_ptr(queries)?);
        let (mut nb, mut nq, mut h, mut e, mut nv) = (num_blocks as u32, num_queries as u32, hidden as u32, eps, normalize_values as u32);
        let mut args = [arg(&mut o), arg(&mut b), arg(&mut c), arg(&mut q), arg(&mut nb), arg(&mut nq), arg(&mut h), arg(&mut e), arg(&mut nv)];
        self.launch(self.kernels.attn_res_mix_f32, (nq, 1, 1), 256, &mut args, stream, "attn_res_mix_f32")
    }

    fn loop_control_prep(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, hidden: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut o, mut c, mut m, mut h, mut e) = (self.dev_ptr(out)?, self.dev_ptr(cur)?, self.dev_ptr(msg)?, hidden as u32, eps);
        let mut args = [arg(&mut o), arg(&mut c), arg(&mut m), arg(&mut h), arg(&mut e)];
        self.launch(self.kernels.loop_control_prep_f32, (2, 1, 1), 256, &mut args, stream, "loop_control_prep_f32")
    }

    fn loop_control_apply(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, gain_raw: DeviceBuf, forget_raw: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut c, mut m, mut g, mut f, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(cur)?, self.dev_ptr(msg)?, self.dev_ptr(gain_raw)?, self.dev_ptr(forget_raw)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut c), arg(&mut m), arg(&mut g), arg(&mut f), arg(&mut nn)];
        self.launch(self.kernels.loop_control_apply_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "loop_control_apply_f32")
    }

    fn vec_add(&self, out: DeviceBuf, a: DeviceBuf, b: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut aa, mut bb, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(a)?, self.dev_ptr(b)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut aa), arg(&mut bb), arg(&mut nn)];
        self.launch(self.kernels.vec_add_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "vec_add_f32")
    }

    fn vec_scale(&self, x: DeviceBuf, alpha: f32, n: usize, stream: Stream) -> Result<()> {
        let (mut xx, mut a, mut nn) = (self.dev_ptr(x)?, alpha, n as u32);
        let mut args = [arg(&mut xx), arg(&mut a), arg(&mut nn)];
        self.launch(self.kernels.vec_scale_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "vec_scale_f32")
    }

    fn vec_copy(&self, dst: DeviceBuf, src: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut d, mut s, mut nn) = (self.dev_ptr(dst)?, self.dev_ptr(src)?, n as u32);
        let mut args = [arg(&mut d), arg(&mut s), arg(&mut nn)];
        let gx = if (nn & 3) == 0 && ((d | s) & 15) == 0 {
            (nn >> 2).div_ceil(256)
        } else {
            nn.div_ceil(256)
        };
        self.launch(self.kernels.vec_copy_f32, (gx.max(1), 1, 1), 256, &mut args, stream, "vec_copy_f32")
    }

    fn zero_f32(&self, dst: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut d, mut nn) = (self.dev_ptr(dst)?, n as u32);
        let mut args = [arg(&mut d), arg(&mut nn)];
        self.launch(self.kernels.zero_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "zero_f32")
    }

    fn final_logit_softcap(&self, logits: DeviceBuf, vocab_size: usize, cap: f32, stream: Stream) -> Result<()> {
        let (mut l, mut v, mut c) = (self.dev_ptr(logits)?, vocab_size as u32, cap);
        let mut args = [arg(&mut l), arg(&mut v), arg(&mut c)];
        self.launch(self.kernels.final_logit_softcap_f32, (v.div_ceil(256), 1, 1), 256, &mut args, stream, "final_logit_softcap_f32")
    }

    fn argmax_partial_f32(&self, out_vals: DeviceBuf, out_idx: DeviceBuf, x: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut v, mut i, mut xx, mut nn) = (self.dev_ptr(out_vals)?, self.dev_ptr(out_idx)?, self.dev_ptr(x)?, n as u32);
        let mut args = [arg(&mut v), arg(&mut i), arg(&mut xx), arg(&mut nn)];
        self.launch(self.kernels.argmax_partial_f32, (64, 1, 1), 256, &mut args, stream, "argmax_partial_f32")
    }

    fn f32_to_f16(&self, out: DeviceBuf, x: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut xx, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(x)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut xx), arg(&mut nn)];
        self.launch(self.kernels.f32_to_f16, (nn.div_ceil(1024), 1, 1), 256, &mut args, stream, "f32_to_f16")
    }

    fn silu_mul(&self, out: DeviceBuf, g: DeviceBuf, u: DeviceBuf, n: usize, stream: Stream) -> Result<()> {
        let (mut o, mut gg, mut uu, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(g)?, self.dev_ptr(u)?, n as u32);
        let mut args = [arg(&mut o), arg(&mut gg), arg(&mut uu), arg(&mut nn)];
        self.launch(self.kernels.silu_mul, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "silu_mul")
    }

    fn gemm_fp8_rows(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k)];
        if k_cols % 32 == 0 && env_cached("SMALLTIDE_GEMM_SCALAR").is_none() {
            if rows >= 2
                && rows <= 8
                && n_rows % 8 == 0
                && k_cols % 64 == 0
                && self.kernels.gemv_multi_wmma_n8.is_some()
                && env_cached("SMALLTIDE_WMMA_N8").map_or(true, |v| v.trim() != "0")
            {
                return self.gemv_multi_impl(
                    &[GemvSegment { w: w_fp8, row_scales: Some(row_scales), x, y, n_rows, k_cols, is_bf16: false }],
                    Some(rows as u32),
                    stream,
                );
            }
            if rows <= 16 {
                let use_n8 = rows <= 8
                    && k_cols % 64 == 0
                    && n_rows % 8 == 0
                    && self.kernels.gemm_fp8_rows_wmma_n8.is_some()
                    && self.small_rows_split_warps.load(Ordering::Relaxed) > 0
                    && env_cached("SMALLTIDE_WMMA_N8").map(|v| v.trim() != "0").unwrap_or(true);
                if use_n8 {
                    let n_tiles8 = n.div_ceil(8);
                    let want = match env_cached("SMALLTIDE_WMMA_KW").and_then(|v| v.trim().parse::<u32>().ok()) {
                        Some(v) => v.clamp(1, 8),
                        None => match self.small_rows_split_warps.load(Ordering::Relaxed) {
                            8 => 8u32,
                            0 => 4u32,
                            v => (v as u32).clamp(1, 8),
                        },
                    };
                    let kw = want.min((k / 64).max(1));
                    return self.launch(self.kernels.gemm_fp8_rows_wmma_n8, (n_tiles8, 1, 1), kw * 32, &mut args, stream, "gemm_fp8_rows_wmma_n8");
                }
                let n_tiles = n.div_ceil(16);
                let kw = if rows <= 16 && k_cols % 64 == 0 {
                    let want = match env_cached("SMALLTIDE_WMMA_KW").and_then(|v| v.trim().parse::<u32>().ok()) {
                        Some(v) => v.clamp(1, 8),
                        None => match self.small_rows_split_warps.load(Ordering::Relaxed) {
                                        0 => if n_tiles <= 256 { 8u32 } else if n_tiles <= 2048 { 4u32 } else { 2u32 },
                                        v => (v as u32).clamp(1, 8),
                                    },
                    };
                    want.min((k / 64).max(1))
                } else {
                    1u32
                };
                return self.launch(self.kernels.gemm_fp8_rows_wmma_small, (n_tiles, 1, 1), kw * 32, &mut args, stream, "gemm_fp8_rows_wmma_small");
            }
            if env_cached("SMALLTIDE_GEMM_NO_X16").is_none() {
                let fp8_e4m3_hw = self.summary.cc_major >= 9
                    || (self.summary.cc_major == 8 && self.summary.cc_minor >= 9);
                if rows > 64
                    && n_rows >= 16
                    && k_cols % 32 == 0
                    && fp8_e4m3_hw
                    && self.kernels.f32_to_fp8_rows.is_some()
                    && self.kernels.gemm_fp8_e4m3_staged.is_some()
                    && env_cached("SMALLTIDE_GEMM_STAGED").map_or(true, |v| v.trim() != "0")
                    && env_cached("SMALLTIDE_GEMM_FP8_E4M3").map_or(true, |v| v.trim() != "0")
                {
                    let x8_bytes = (rows * k_cols).next_multiple_of(256);
                    let need = x8_bytes + rows * 4;
                    let scratch = {
                        let mut g = self.gemm_x16.lock().unwrap();
                        if g.map_or(true, |buf| buf.size_bytes < need) {
                            if let Some(old) = g.take() {
                                self.sync_stream(stream)?;
                                self.free_device(old)?;
                            }
                            *g = Some(self.alloc_device(need)?);
                        }
                        g.unwrap()
                    };
                    let mut px8 = self.dev_ptr(scratch)?;
                    let mut pxsc = px8 + x8_bytes as u64;
                    let mut qargs = [arg(&mut px8), arg(&mut pxsc), arg(&mut b), arg(&mut m), arg(&mut k)];
                    self.launch(self.kernels.f32_to_fp8_rows, (m, 1, 1), 256, &mut qargs, stream, "f32_to_fp8_rows")?;
                    let shared_max = (self.summary.max_shared_optin.max(0) as usize).min(GEMM_STAGED_SHARED_MAX);
                    let (mut tr, mut tn) = gemm_staged_tile(rows, n_rows, self.summary.sm_count.max(1) as usize, shared_max / 256);
                    let shmem = (tr + tn) * 256;
                    let mut sargs = [arg(&mut a), arg(&mut px8), arg(&mut pxsc), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k), arg(&mut tr), arg(&mut tn)];
                    return self.launch_shared(
                        self.kernels.gemm_fp8_e4m3_staged,
                        (n.div_ceil(tn), m.div_ceil(tr), 1),
                        512,
                        shmem,
                        &mut sargs,
                        stream,
                        "gemm_fp8_e4m3_staged",
                    );
                }
                let need = rows * k_cols * 2;
                let x16 = {
                    let mut g = self.gemm_x16.lock().unwrap();
                    if g.map_or(true, |buf| buf.size_bytes < need) {
                        if let Some(old) = g.take() {
                            self.sync_stream(stream)?;
                            self.free_device(old)?;
                        }
                        *g = Some(self.alloc_device(need)?);
                    }
                    g.unwrap()
                };
                self.f32_to_f16(x16, x, rows * k_cols, stream)?;
                let mut xh = self.dev_ptr(x16)?;
                if rows > 64
                    && n_rows >= 16
                    && self.kernels.gemm_fp8_staged.is_some()
                    && env_cached("SMALLTIDE_GEMM_STAGED").map_or(true, |v| v.trim() != "0")
                {
                    let shared_max = (self.summary.max_shared_optin.max(0) as usize).min(GEMM_STAGED_SHARED_MAX);
                    let (mut tr, mut tn) = gemm_staged_tile(rows, n_rows, self.summary.sm_count.max(1) as usize, shared_max / 256);
                    let shmem = 2 * (tr * 128 + tn * 64);
                    let mut sargs = [arg(&mut a), arg(&mut xh), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k), arg(&mut tr), arg(&mut tn)];
                    return self.launch_shared(
                        self.kernels.gemm_fp8_staged,
                        (n.div_ceil(tn), m.div_ceil(tr), 1),
                        512,
                        shmem,
                        &mut sargs,
                        stream,
                        "gemm_fp8_staged",
                    );
                }
                let mut args16 = [arg(&mut a), arg(&mut xh), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k)];
                if rows <= 32 {
                    return self.launch(self.kernels.gemm_fp8_rows_wmma_x16_m32, (n.div_ceil(32), 1, 1), 64, &mut args16, stream, "gemm_fp8_rows_wmma_x16_m32");
                }
                if rows <= 64 || n_rows <= 512 {
                    return self.launch(self.kernels.gemm_fp8_rows_wmma_x16_m64, (n.div_ceil(32), m.div_ceil(64), 1), 64, &mut args16, stream, "gemm_fp8_rows_wmma_x16_m64");
                }
                return self.launch(self.kernels.gemm_fp8_rows_wmma_x16, (n.div_ceil(64), m.div_ceil(64), 1), 64, &mut args16, stream, "gemm_fp8_rows_wmma_x16");
            }
            return self.launch(self.kernels.gemm_fp8_rows_wmma, (n.div_ceil(64), m.div_ceil(128), 1), 256, &mut args, stream, "gemm_fp8_rows_wmma");
        }
        self.launch(self.kernels.gemm_fp8_e4m3_batched_f32, (n.div_ceil(4), m.div_ceil(8), 1), 128, &mut args, stream, "gemm_fp8_rows")
    }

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
        if rows >= 2
            && rows <= 8
            && k_cols % 64 == 0
            && n_rows % 8 == 0
            && self.kernels.gemv_multi_wmma_n8_relu2.is_some()
            && env_cached("SMALLTIDE_NO_WMMA_DECODE").is_none()
        {
            #[repr(C)]
            #[derive(Clone, Copy, Default)]
            struct SegC { w: u64, scale: u64, x: u64, y: u64, n_rows: u32, k_cols: u32, row_start: u32, is_bf16: u32 }
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct ArgsC { seg: [SegC; 8], n_seg: u32, total_rows: u32 }
            let mut a = ArgsC { seg: [SegC::default(); 8], n_seg: 1, total_rows: n_rows as u32 };
            a.seg[0] = SegC {
                w: self.dev_ptr(w_fp8)?,
                scale: self.dev_ptr(row_scales)?,
                x: self.dev_ptr(x)?,
                y: self.dev_ptr(y)?,
                n_rows: n_rows as u32,
                k_cols: k_cols as u32,
                row_start: 0,
                is_bf16: 0,
            };
            let mut rr = rows as u32;
            let mut cs = clamp_scale;
            let mut args = [arg(&mut a), arg(&mut rr), arg(&mut cs)];
            let n_tiles8 = (n_rows as u32).div_ceil(8);
            let n_tiles16 = (n_rows as u32).div_ceil(16);
            let sm = self.summary.sm_count.max(1) as u32;
            let target = 2 * sm;
            let use_n32 = n_rows % 32 == 0 && env_cached("SMALLTIDE_WMMA_N32").map_or(false, |v| v.trim() == "1");
            let use_n16_sk = n_rows % 16 == 0 && env_cached("SMALLTIDE_WMMA_N16_SK").map_or(true, |v| v.trim() != "0");
            let use_n16 = n_rows % 16 == 0 && env_cached("SMALLTIDE_WMMA_N16").map_or(true, |v| v.trim() != "0");
            let nw4_mult: u32 = env_cached("SMALLTIDE_WMMA_N8_NW4_MULT")
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(1);
            if use_n32
                && a.total_rows >= 128 * sm
                && self.kernels.gemv_multi_wmma_n32_nw2_relu2.is_some()
            {
                return self.launch(
                    self.kernels.gemv_multi_wmma_n32_nw2_relu2,
                    (a.total_rows.div_ceil(64), 1, 1),
                    64,
                    &mut args,
                    stream,
                    "gemv_multi_wmma_n32_nw2_relu2",
                );
            }
            if use_n32
                && a.total_rows >= 64 * sm
                && self.kernels.gemv_multi_wmma_n32_nw1_relu2.is_some()
            {
                return self.launch(
                    self.kernels.gemv_multi_wmma_n32_nw1_relu2,
                    (a.total_rows.div_ceil(32), 1, 1),
                    32,
                    &mut args,
                    stream,
                    "gemv_multi_wmma_n32_nw1_relu2",
                );
            }
            if use_n16_sk
                && n_tiles16 * 2 >= sm
                && self.kernels.gemv_multi_wmma_n16_sk_relu2.is_some()
            {
                let kw = match env_cached("SMALLTIDE_WMMA_N16_SK_KW").and_then(|v| v.trim().parse::<u32>().ok()) {
                    Some(v) => v.clamp(1, 8),
                    None => 8u32,
                };
                let kw = kw.min(((k_cols as u32) / 64).max(1));
                return self.launch(
                    self.kernels.gemv_multi_wmma_n16_sk_relu2,
                    (n_tiles16, 1, 1),
                    kw * 32,
                    &mut args,
                    stream,
                    "gemv_multi_wmma_n16_sk_relu2",
                );
            }
            if use_n16
                && a.total_rows >= 128 * sm
                && self.kernels.gemv_multi_wmma_n16_nw4_relu2.is_some()
            {
                return self.launch(
                    self.kernels.gemv_multi_wmma_n16_nw4_relu2,
                    (a.total_rows.div_ceil(64), 1, 1),
                    128,
                    &mut args,
                    stream,
                    "gemv_multi_wmma_n16_nw4_relu2",
                );
            }
            if use_n16
                && a.total_rows >= 64 * sm
                && self.kernels.gemv_multi_wmma_n16_nw2_relu2.is_some()
            {
                return self.launch(
                    self.kernels.gemv_multi_wmma_n16_nw2_relu2,
                    (a.total_rows.div_ceil(32), 1, 1),
                    64,
                    &mut args,
                    stream,
                    "gemv_multi_wmma_n16_nw2_relu2",
                );
            }
            if n_tiles8 >= nw4_mult.saturating_mul(target)
                && self.kernels.gemv_multi_wmma_n8_nw4_relu2.is_some()
                && env_cached("SMALLTIDE_WMMA_N8_NW4").map_or(true, |v| v.trim() != "0")
            {
                return self.launch(
                    self.kernels.gemv_multi_wmma_n8_nw4_relu2,
                    (a.total_rows.div_ceil(32), 1, 1),
                    128,
                    &mut args,
                    stream,
                    "gemv_multi_wmma_n8_nw4_relu2",
                );
            }
            let want = match env_cached("SMALLTIDE_WMMA_KW").and_then(|v| v.trim().parse::<u32>().ok()) {
                Some(v) => v.clamp(1, 8),
                None => if n_tiles8 <= 128 { 8u32 } else if n_tiles8 <= 512 { 4u32 } else { 2u32 },
            };
            let kw = want.min(((k_cols as u32) / 64).max(1));
            return self.launch(
                self.kernels.gemv_multi_wmma_n8_relu2,
                (n_tiles8, 1, 1),
                kw * 32,
                &mut args,
                stream,
                "gemv_multi_wmma_n8_relu2",
            );
        }
        self.gemm_fp8_rows_decode(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream)?;
        self.nemochonk_clamped_relu2(y, y, rows * n_rows, clamp_scale, stream)
    }

    fn supports_fp8_sparse_w2(&self) -> bool {
        let fp8_hw = self.summary.cc_major > 8 || (self.summary.cc_major == 8 && self.summary.cc_minor >= 9);
        fp8_hw
            && self.kernels.gemv_multi_wmma_n16_sk_relu2_idx.is_some()
            && self.kernels.gemv_fp8_w2_sparse_r1.is_some()
            && self.kernels.gemv_fp8_w2_sparse_r4.is_some()
            && self.kernels.gemv_fp8_w2_sparse_r8.is_some()
            && self.kernels.gemm_fp8_e4m3_nt_staged.is_some()
            && self.kernels.f32_to_fp8_rows.is_some()
            && env_cached("SMALLTIDE_SPARSE_W2").map_or(true, |v| v.trim() != "0")
    }

    fn gemm_fp8_rows_decode_relu2_idx(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        nz_meta: DeviceBuf,
        next_nz_meta: Option<DeviceBuf>,
        zero_y: Option<DeviceBuf>,
        zero_n: usize,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        if (1..=8).contains(&rows)
            && k_cols % 64 == 0
            && n_rows % 16 == 0
            && self.kernels.gemv_multi_wmma_n16_sk_relu2_idx.is_some()
        {
            #[repr(C)]
            #[derive(Clone, Copy, Default)]
            struct SegC { w: u64, scale: u64, x: u64, y: u64, n_rows: u32, k_cols: u32, is_f32: u32, row_start: u32 }
            #[repr(C)]
            #[derive(Clone, Copy)]
            struct ArgsC { seg: [SegC; 8], n_seg: u32, total_rows: u32 }
            let mut a = ArgsC { seg: [SegC::default(); 8], n_seg: 1, total_rows: n_rows as u32 };
            a.seg[0] = SegC {
                w: self.dev_ptr(w_fp8)?,
                scale: self.dev_ptr(row_scales)?,
                x: self.dev_ptr(x)?,
                y: self.dev_ptr(y)?,
                n_rows: n_rows as u32,
                k_cols: k_cols as u32,
                is_f32: 0,
                row_start: 0,
            };
            let mut rr = rows as u32;
            let mut cs = clamp_scale;
            let mut pnz = self.dev_ptr(nz_meta)?;
            let mut pnext = match next_nz_meta { Some(b) => self.dev_ptr(b)?, None => 0u64 };
            let mut pzy = match zero_y { Some(b) => self.dev_ptr(b)?, None => 0u64 };
            let mut zelems = (rows * zero_n) as u32;
            let mut eps = sparse_w2_eps();
            let mut args = [
                arg(&mut a), arg(&mut rr), arg(&mut cs),
                arg(&mut pnz), arg(&mut pnext), arg(&mut pzy), arg(&mut zelems), arg(&mut eps),
            ];
            let n_tiles16 = (n_rows as u32).div_ceil(16);
            let kw = 8u32.min(((k_cols as u32) / 64).max(1));
            return self.launch(
                self.kernels.gemv_multi_wmma_n16_sk_relu2_idx,
                (n_tiles16, 1, 1),
                kw * 32,
                &mut args,
                stream,
                "gemv_multi_wmma_n16_sk_relu2_idx",
            );
        }
        self.gemm_fp8_rows_decode_relu2(y, x, w_fp8, row_scales, rows, n_rows, k_cols, clamp_scale, stream)
    }

    fn gemm_fp8_w2_sparse(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8_nm: DeviceBuf,
        row_scales: DeviceBuf,
        nz_meta: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if rows > 8 || n_rows % 4 != 0 {
            return self.gemm_fp8_nt_rows(y, x, w_fp8_nm, row_scales, rows, n_rows, k_cols, stream);
        }
        let (mut py, mut px, mut pw, mut psc, mut pnz) = (
            self.dev_ptr(y)?,
            self.dev_ptr(x)?,
            self.dev_ptr(w_fp8_nm)?,
            self.dev_ptr(row_scales)?,
            self.dev_ptr(nz_meta)?,
        );
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [
            arg(&mut py), arg(&mut px), arg(&mut pw), arg(&mut psc), arg(&mut pnz),
            arg(&mut m), arg(&mut n), arg(&mut k),
        ];
        let wide8 = rows <= 4 && n_rows % 8 == 0;
        let tile_n = if wide8 { 256u32 } else { 128u32 };
        let n_tiles = n.div_ceil(tile_n);
        let sm = self.summary.sm_count.max(1) as u32;
        let split_k = sm.div_ceil(n_tiles.max(1)).clamp(1, 16);
        let (kfn, kname) = if rows == 1 && wide8 {
            (self.kernels.gemv_fp8_w2_sparse_r1, "gemv_fp8_w2_sparse_r1")
        } else if rows <= 4 && wide8 {
            (self.kernels.gemv_fp8_w2_sparse_r4, "gemv_fp8_w2_sparse_r4")
        } else {
            (self.kernels.gemv_fp8_w2_sparse_r8, "gemv_fp8_w2_sparse_r8")
        };
        self.launch(kfn, (n_tiles, split_k, 1), 256, &mut args, stream, kname)
    }

    fn gemm_fp8_nt_rows(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8_nm: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if k_cols % 32 != 0 || n_rows % 16 != 0 || self.kernels.gemm_fp8_e4m3_nt_staged.is_none() || self.kernels.f32_to_fp8_rows.is_none() {
            return Err(SmallTideError::Unsupported(format!(
                "gemm_fp8_nt_rows requires sm_89+ with k_cols%32==0, n_rows%16==0 (got {rows}x{n_rows}x{k_cols})"
            )));
        }
        let x8_bytes = (rows * k_cols).next_multiple_of(256);
        let need = x8_bytes + rows * 4;
        let scratch = {
            let mut g = self.gemm_x16.lock().unwrap();
            if g.map_or(true, |buf| buf.size_bytes < need) {
                if let Some(old) = g.take() {
                    self.sync_stream(stream)?;
                    self.free_device(old)?;
                }
                *g = Some(self.alloc_device(need.max(1 << 20))?);
            }
            g.unwrap()
        };
        let mut px8 = self.dev_ptr(scratch)?;
        let mut pxsc = px8 + x8_bytes as u64;
        let mut px = self.dev_ptr(x)?;
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut qargs = [arg(&mut px8), arg(&mut pxsc), arg(&mut px), arg(&mut m), arg(&mut k)];
        self.launch(self.kernels.f32_to_fp8_rows, (m, 1, 1), 256, &mut qargs, stream, "f32_to_fp8_rows")?;

        let shared_max = (self.summary.max_shared_optin.max(0) as usize).min(GEMM_STAGED_SHARED_MAX);
        let (mut tr, mut tn) = gemm_staged_tile(rows, n_rows, self.summary.sm_count.max(1) as usize, shared_max / 160);
        let mut shmem = tr * 160 + 128 * (tn + 16);
        while shmem as usize > shared_max && tr > 16 {
            tr = (tr - 16).max(16);
            shmem = tr * 160 + 128 * (tn + 16);
        }
        let (mut py, mut pw, mut psc) = (self.dev_ptr(y)?, self.dev_ptr(w_fp8_nm)?, self.dev_ptr(row_scales)?);
        let mut sargs = [
            arg(&mut py), arg(&mut px8), arg(&mut pxsc), arg(&mut pw), arg(&mut psc),
            arg(&mut m), arg(&mut n), arg(&mut k), arg(&mut tr), arg(&mut tn),
        ];
        self.launch_shared(
            self.kernels.gemm_fp8_e4m3_nt_staged,
            (n.div_ceil(tn), m.div_ceil(tr), 1),
            512,
            shmem,
            &mut sargs,
            stream,
            "gemm_fp8_e4m3_nt_staged",
        )
    }

    fn gemm_fp8_rows_decode(&self, y: DeviceBuf, x: DeviceBuf, w_fp8: DeviceBuf, row_scales: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        if rows > 8 || k_cols % 16 != 0 {
            return self.gemm_fp8_rows(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream);
        }
        if rows >= 2
            && k_cols % 64 == 0
            && self.kernels.gemv_multi_wmma_n8.is_some()
            && env_cached("SMALLTIDE_NO_WMMA_DECODE").is_none()
        {
            return self.gemv_multi_impl(
                &[GemvSegment {
                    w: w_fp8,
                    row_scales: Some(row_scales),
                    x,
                    y,
                    n_rows,
                    k_cols,
                    is_bf16: false,
                }],
                Some(rows as u32),
                stream,
            );
        }
        if rows >= 2
            && n_rows % 8 == 0
            && k_cols % 64 == 0
            && self.kernels.gemv_multi_wmma_n8.is_some()
            && env_cached("SMALLTIDE_NO_WMMA_DECODE").is_none()
            && env_cached("SMALLTIDE_WMMA_N8").map_or(true, |v| v.trim() != "0")
        {
            return self.gemv_multi_impl(
                &[GemvSegment { w: w_fp8, row_scales: Some(row_scales), x, y, n_rows, k_cols, is_bf16: false }],
                Some(rows as u32),
                stream,
            );
        }
        if rows >= 4 && k_cols % 32 == 0 && env_cached("SMALLTIDE_NO_WMMA_DECODE").is_none() {
            return self.gemm_fp8_rows(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream);
        }
        let (mut a, mut b, mut c, mut d) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k)];
        self.launch(self.kernels.gemv_fp8_rows, (n.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_fp8_rows")
    }

    fn gemm_bf16_rows(&self, y: DeviceBuf, x: DeviceBuf, w_bf16: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut a, mut b, mut c) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w_bf16)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut m), arg(&mut n), arg(&mut k)];
        if (rows <= 8 && k_cols % 8 == 0 && self.kernels.gemv_multi_bf16_stream.is_some())
            || (rows <= 64 && k_cols % 32 == 0 && self.kernels.gemv_multi_bf16_hstream.is_some() && self.kernels.f32_to_bf16.is_some())
        {
            return self.gemv_multi_impl(
                &[GemvSegment { w: w_bf16, row_scales: None, x, y, n_rows, k_cols, is_bf16: true }],
                Some(rows as u32),
                stream,
            );
        }
        // More than 64 rows: staged tiles (kernels/gemm_staged_ops.cuh, the tile fitted to the call),
        // the same sums per row as the streaming kernels above. `SMALLTIDE_GEMM_STAGED=0` keeps
        // the kernels below.
        if rows > 64
            && k_cols % 32 == 0
            && self.kernels.gemm_bf16_staged.is_some()
            && self.kernels.f32_to_bf16.is_some()
            && env_cached("SMALLTIDE_GEMM_STAGED").map_or(true, |v| v.trim() != "0")
        {
            let need = rows * k_cols * 2;
            let xb = {
                let mut g = self.gemm_x16.lock().unwrap();
                if g.map_or(true, |buf| buf.size_bytes < need) {
                    if let Some(old) = g.take() {
                        self.sync_stream(stream)?;
                        self.free_device(old)?;
                    }
                    *g = Some(self.alloc_device(need)?);
                }
                g.unwrap()
            };
            let (mut xo, mut xi, mut nn) = (self.dev_ptr(xb)?, self.dev_ptr(x)?, (rows * k_cols) as u32);
            let mut cargs = [arg(&mut xo), arg(&mut xi), arg(&mut nn)];
            self.launch(self.kernels.f32_to_bf16, (nn.div_ceil(1024), 1, 1), 256, &mut cargs, stream, "f32_to_bf16")?;
            let (mut yy, mut xx, mut ww) = (self.dev_ptr(y)?, self.dev_ptr(xb)?, self.dev_ptr(w_bf16)?);
            let (mut mm, mut nr, mut kc) = (rows as u32, n_rows as u32, k_cols as u32);
            let shared_max = (self.summary.max_shared_optin.max(0) as usize).min(GEMM_STAGED_SHARED_MAX);
            let (mut tr, mut tn) = gemm_staged_tile(rows, n_rows, self.summary.sm_count.max(1) as usize, shared_max / 256);
            let mut sargs = [arg(&mut yy), arg(&mut xx), arg(&mut ww), arg(&mut mm), arg(&mut nr), arg(&mut kc), arg(&mut tr), arg(&mut tn)];
            return self.launch_shared(
                self.kernels.gemm_bf16_staged,
                (nr.div_ceil(tn), mm.div_ceil(tr), 1),
                512,
                2 * (tr + tn) * 128,
                &mut sargs,
                stream,
                "gemm_bf16_staged",
            );
        }
        let wmma_ok = k_cols % 32 == 0 && env_cached("SMALLTIDE_GEMM_SCALAR").is_none();
        if wmma_ok && rows >= 4 {
            if rows <= 16 {
                return self.launch(self.kernels.gemm_bf16_rows_wmma_small, (n.div_ceil(256), 1, 1), 256, &mut args, stream, "gemm_bf16_rows_wmma_small");
            }
            if rows <= 32 {
                return self.launch(self.kernels.gemm_bf16_rows_wmma_m32, (n.div_ceil(32), 1, 1), 64, &mut args, stream, "gemm_bf16_rows_wmma_m32");
            }
            if rows <= 64 {
                return self.launch(self.kernels.gemm_bf16_rows_wmma_m64, (n.div_ceil(32), 1, 1), 64, &mut args, stream, "gemm_bf16_rows_wmma_m64");
            }
            return self.launch(self.kernels.vit_gemm_bf16, (n.div_ceil(64), m.div_ceil(128), 1), 256, &mut args, stream, "vit_gemm_bf16");
        }
        let mut off = 0usize;
        while off < rows {
            let take = (rows - off).min(8);
            let ys = y.slice(off * n_rows * 4, take * n_rows * 4);
            let xs = x.slice(off * k_cols * 4, take * k_cols * 4);
            let (mut a, mut b, mut c) = (self.dev_ptr(ys)?, self.dev_ptr(xs)?, self.dev_ptr(w_bf16)?);
            let (mut m, mut n, mut k) = (take as u32, n_rows as u32, k_cols as u32);
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut m), arg(&mut n), arg(&mut k)];
            self.launch(self.kernels.gemv_bf16_rows, (n.div_ceil(4), 1, 1), 128, &mut args, stream, "gemv_bf16_rows")?;
            off += take;
        }
        Ok(())
    }

    fn gemm_f32_rows(&self, y: DeviceBuf, x: DeviceBuf, w: DeviceBuf, rows: usize, n_rows: usize, k_cols: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w)?);
        let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut m), arg(&mut n), arg(&mut k)];
        if rows <= 8
            && k_cols % 4 == 0
            && n_rows <= 256
            && k_cols <= 2048
            && self.kernels.gemm_f32_rows_few_ldg.is_some()
        {
            // Zero-SMEM L2-cached path for small-N F32 routers/gates (in_proj_a/b, router_w):
            // 1 warp/block, zero dynamic SMEM, zero cp.async overhead!
            return self.launch(self.kernels.gemm_f32_rows_few_ldg, (n, 1, 1), 32, &mut args, stream, "gemm_f32_rows_few_ldg");
        }
        if rows <= 8 && k_cols % 4 == 0 && self.kernels.gemm_f32_rows_few.is_some() {
            // Tiled K_TILE=1024 SMEM kernel (`<= 32 KB` SMEM for ALL `rows <= 8`, ZERO 96 KB carveout!).
            let warps = if n_rows >= 256 { 2u32 } else { 1u32 };
            let sh = (rows * k_cols.min(1024) * 4) as u32;
            return self.launch_shared(self.kernels.gemm_f32_rows_few, (n.div_ceil(warps), 1, 1), warps * 32, sh, &mut args, stream, "gemm_f32_rows_few");
        }
        if rows <= 8 && k_cols % 4 == 0 && self.kernels.gemm_f32_rows_few_ldg.is_some() {
            // Zero-SMEM L2-cached fallback when `rows * k_cols * 4 > 96 KB` (e.g. rows=7, 8 on K=4096 routers).
            let warps = if n_rows <= 512 { 1u32 } else { 2u32 };
            return self.launch(self.kernels.gemm_f32_rows_few_ldg, (n.div_ceil(warps), 1, 1), warps * 32, &mut args, stream, "gemm_f32_rows_few_ldg");
        }
        if rows >= 64
            && k_cols % 32 == 0
            && self.summary.cc_major >= 8
            && env_cached("SMALLTIDE_GEMM_F32_TF32").map_or(true, |v| v.trim() != "0")
        {
            if n_rows >= 256 && self.kernels.gemm_f32_tf32_staged.is_some() {
                return self.launch(
                    self.kernels.gemm_f32_tf32_staged,
                    (n.div_ceil(32), m.div_ceil(64), 1),
                    128,
                    &mut args,
                    stream,
                    "gemm_f32_tf32_staged",
                );
            }
            if rows >= 128 && n_rows >= 16 && self.kernels.gemm_f32_tf32_smalln.is_some() {
                return self.launch(
                    self.kernels.gemm_f32_tf32_smalln,
                    (n.div_ceil(32), m.div_ceil(16), 1),
                    128,
                    &mut args,
                    stream,
                    "gemm_f32_tf32_smalln",
                );
            }
        }
        if rows > 8 && self.kernels.gemm_f32_rows_wide.is_some() && env_cached("SMALLTIDE_GEMM_F32_NARROW").is_none() {
            return self.launch(self.kernels.gemm_f32_rows_wide, (n.div_ceil(16), m.div_ceil(8), 1), 128, &mut args, stream, "gemm_f32_rows_wide");
        }
        self.launch(self.kernels.gemm_f32_rows, (n.div_ceil(4), m.div_ceil(8), 1), 128, &mut args, stream, "gemm_f32_rows")
    }

    fn attn_res_mix_rows(&self, out: DeviceBuf, blocks: Option<DeviceBuf>, cur: DeviceBuf, queries: DeviceBuf, num_blocks: usize, num_queries: usize, hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d) = (self.dev_ptr(out)?, self.opt_dev_ptr(blocks)?, self.dev_ptr(cur)?, self.dev_ptr(queries)?);
        let (mut nb, mut nq, mut h, mut e, mut nv, mut m) = (num_blocks as u32, num_queries as u32, hidden as u32, eps, 1u32, rows as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut nb), arg(&mut nq), arg(&mut h), arg(&mut e), arg(&mut nv), arg(&mut m)];
        let threads = if hidden % 4 == 0 && hidden <= 3072 && num_blocks < 9 {
            (((hidden / 4).div_ceil(3) as u32).div_ceil(32) * 32).clamp(32, 256)
        } else if m == 1 {
            1024
        } else {
            256
        };
        self.launch(self.kernels.attn_res_mix_rows_f32, (nq, m, 1), threads, &mut args, stream, "attn_res_mix_rows_f32")
    }

    fn head_l2_clip_rows(&self, x: DeviceBuf, scale: Option<DeviceBuf>, total_heads: usize, head_dim: usize, heads_per_row: usize, threshold: f32, tau: Option<(usize, f32, f32)>, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(x)?, self.opt_dev_ptr(scale)?);
        let (pos0, alpha, floor) = tau.unwrap_or((0, 0.0, 1.0));
        let (mut th, mut hd, mut hpr, mut thr, mut p0, mut al, mut fl) =
            (total_heads as u32, head_dim as u32, heads_per_row as u32, threshold, pos0 as u32, alpha, floor);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut th), arg(&mut hd), arg(&mut hpr), arg(&mut thr), arg(&mut p0), arg(&mut al), arg(&mut fl)];
        self.launch(self.kernels.head_l2_clip_rows_f32, (th, 1, 1), 128, &mut args, stream, "head_l2_clip_rows_f32")
    }

    fn sconv_k4_rows(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize, stream: Stream) -> Result<()> {
        self.sconv_k4_rows_hist(out, state, x, weight, dyn_taps, dim, head_dim, rows, dyn_stride, None, stream)
    }

    fn sconv_k4_rows_hist(&self, out: DeviceBuf, state: DeviceBuf, x: DeviceBuf, weight: DeviceBuf, dyn_taps: Option<DeviceBuf>, dim: usize, head_dim: usize, rows: usize, dyn_stride: usize, hist: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut hi) = (
            self.dev_ptr(out)?, self.dev_ptr(state)?, self.dev_ptr(x)?, self.dev_ptr(weight)?, self.opt_dev_ptr(dyn_taps)?, self.opt_dev_ptr(hist)?,
        );
        let (mut di, mut hd, mut m, mut ds) = (dim as u32, head_dim as u32, rows as u32, dyn_stride as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut di), arg(&mut hd), arg(&mut m), arg(&mut ds), arg(&mut hi)];
        let (gx, bx) = if di % 4 == 0 && hd % 4 == 0 {
            ((di / 4).div_ceil(64), 64u32)
        } else {
            (di.div_ceil(256), 256u32)
        };
        self.launch(self.kernels.sconv_k4_rows_f32, (gx, m.div_ceil(16), 1), bx, &mut args, stream, "sconv_k4_rows_f32")
    }

    fn sconv_rewind(&self, entries: DeviceBuf, n: usize, max_dim: usize, keep: usize, stream: Stream) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (mut a, mut k) = (self.dev_ptr(entries)?, keep as u32);
        let mut args = [arg(&mut a), arg(&mut k)];
        self.launch(self.kernels.sconv_rewind, (n as u32, (max_dim as u32).div_ceil(256), 1), 256, &mut args, stream, "sconv_rewind")
    }

    fn moe_rows_grouped(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, xscratch: DeviceBuf, route: DeviceBuf, slot_table: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, rows: usize, mp: MoeDispatchParams, stream: Stream) -> Result<()> {
        if rows == 0 || rows > 64 {
            return Err(SmallTideError::Backend { backend: "cuda", message: format!("moe_rows_grouped: {rows} rows") });
        }
        let (mut w, mut pr, mut rt, mut stb, mut nr) = (
            self.dev_ptr(desc)?, self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?, self.dev_ptr(slot_table)?, rows as u32,
        );
        let n = (rows * mp.hidden_size) as u32;
        let (mut xo, mut xi, mut nn) = (self.dev_ptr(xscratch)?, self.dev_ptr(x)?, n);
        let mut args = [arg(&mut w), arg(&mut pr), arg(&mut rt), arg(&mut stb), arg(&mut nr), arg(&mut xo), arg(&mut xi), arg(&mut nn)];
        self.launch(self.kernels.moe_group_rows3, (1, 1, 1), 256, &mut args, stream, "moe_group_rows3")?;
        let n_work = if rows <= 16 { (rows * 8) as u32 } else { 160u32 };
        // NVFP4 layers on the block-scaled FP4 tensor cores, like a prefill chunk's (the rows'
        // inputs and mid activations quantized to NVFP4): generated tokens and prompt tokens then
        // go through the same expert arithmetic, and an expert's weights are staged with
        // contiguous reads. `tmp` is unweighted (the epilogue weights and renormalizes the pairs).
        // Opt-in (`SMALLTIDE_MOE_NATIVE_ROWS=1`): for a handful of rows the tile kernel is slower than
        // the f16 kernels below (verify step 14.2 vs 13.5 ms at width 4).
        let (hs, is) = (mp.hidden_size, mp.intermediate_size);
        if self.moe_native_on.load(Ordering::Relaxed)
            && matches!(mp.weight_dtype, DType::NVFP4)
            && hs % 128 == 0
            && is % 128 == 0
            && hs <= 4096
            && env_cached("SMALLTIDE_MOE_NATIVE_ROWS").map_or(false, |v| v.trim() == "1")
        {
            let sc = self.native_moe_scratch(rows, hs, is, stream)?;
            let (mut xq, mut xs, mut xo, mut mq, mut ms, mut mo) = (
                self.dev_ptr(sc.xq)?, self.dev_ptr(sc.xs)?, self.dev_ptr(sc.xo)?, self.dev_ptr(sc.mq)?, self.dev_ptr(sc.ms)?, self.dev_ptr(sc.mo)?,
            );
            let (mut pm, mut pt, mut px, mut pp, mut no_route) = (self.dev_ptr(mid)?, self.dev_ptr(tmp)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, 0u64);
            let (mut st, mut hh, mut ii, mut gc, mut uc) = (mp.expert_stride_bytes as u64, hs as u32, is as u32, 4.0f32, 25.0f32);
            let quant_block = |cols: usize| ((cols / 16).div_ceil(32) * 32) as u32;
            let mut qa = [arg(&mut xq), arg(&mut xs), arg(&mut xo), arg(&mut px), arg(&mut hh), arg(&mut hh)];
            self.launch(self.kernels.nvfp4_quant_rows, (rows as u32, 1, 1), quant_block(hs), &mut qa, stream, "nvfp4_quant_rows")?;
            let mut a13 = [arg(&mut pm), arg(&mut xq), arg(&mut xs), arg(&mut xo), arg(&mut pp), arg(&mut w), arg(&mut pr), arg(&mut st), arg(&mut hh), arg(&mut ii), arg(&mut gc), arg(&mut uc)];
            self.launch_shared(self.kernels.moe_w13_nvf4, (n_work, (2 * is / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, NVF4_SMEM_BYTES, &mut a13, stream, "moe_w13_nvf4")?;
            let mut qm = [arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pm), arg(&mut ii), arg(&mut ii)];
            self.launch(self.kernels.nvfp4_quant_rows, ((rows * 8) as u32, 1, 1), quant_block(is), &mut qm, stream, "nvfp4_quant_rows")?;
            let mut a2 = [arg(&mut pt), arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pp), arg(&mut w), arg(&mut pr), arg(&mut no_route), arg(&mut st), arg(&mut hh), arg(&mut ii)];
            return self.launch_shared(self.kernels.moe_w2_nvf4, (n_work, (hs / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, NVF4_SMEM_BYTES, &mut a2, stream, "moe_w2_nvf4");
        }
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(64), 1), 128, &mut args, stream, "moe_w13_grouped_wmma2")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
        let mut args = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(64), 1), 128, &mut args, stream, "moe_w2_grouped_wmma2")
    }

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
        mp: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 64 || mp.hidden_size % 4 != 0 || self.kernels.router_topk8_group_rows.is_none()
            || env_cached("SMALLTIDE_FUSE_ROUTER_GROUP").map_or(false, |v| v.trim() == "0")
        {
            self.router_topk8_rows(route, logits, bias, route_scale, rows, row_stride_words, stream)?;
            return self.moe_rows_grouped(mid, tmp, x, xscratch, route, slot_table, pool, desc, rows, mp, stream);
        }
        let (mut w, mut pr, mut rt, mut lg, mut bi) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            self.dev_ptr(logits)?,
            self.opt_dev_ptr(bias)?,
        );
        let (mut rs, mut rsw, mut stb, mut nr) = (route_scale, row_stride_words as u32, self.dev_ptr(slot_table)?, rows as u32);
        let (mut xo, mut xi, mut hh) = (self.dev_ptr(xscratch)?, self.dev_ptr(x)?, mp.hidden_size as u32);
        let mut gargs = [
            arg(&mut w), arg(&mut pr), arg(&mut rt), arg(&mut lg), arg(&mut bi),
            arg(&mut rs), arg(&mut rsw), arg(&mut stb), arg(&mut nr),
            arg(&mut xo), arg(&mut xi), arg(&mut hh),
        ];
        let g_threads = if rows <= 8 { 256u32 } else { 512u32 };
        self.launch(self.kernels.router_topk8_group_rows, (nr + 1, 1, 1), g_threads, &mut gargs, stream, "router_topk8_group_rows")?;
        let n_work = if rows <= 16 { (rows * 8) as u32 } else { 160u32 };
        let (hs, is) = (mp.hidden_size, mp.intermediate_size);
        let native_min: usize = env_cached("SMALLTIDE_MOE_NATIVE_ROWS_MIN").and_then(|v| v.trim().parse().ok()).unwrap_or(usize::MAX);
        let use_native_rows = env_cached("SMALLTIDE_MOE_NATIVE_ROWS").map_or(false, |v| v.trim() == "1")
            || rows >= native_min;
        if self.moe_native_on.load(Ordering::Relaxed)
            && matches!(mp.weight_dtype, DType::NVFP4)
            && hs % 128 == 0
            && is % 128 == 0
            && hs <= 4096
            && use_native_rows
        {
            let sc = self.native_moe_scratch(rows, hs, is, stream)?;
            let (mut xq, mut xs, mut xo2, mut mq, mut ms, mut mo) = (
                self.dev_ptr(sc.xq)?, self.dev_ptr(sc.xs)?, self.dev_ptr(sc.xo)?, self.dev_ptr(sc.mq)?, self.dev_ptr(sc.ms)?, self.dev_ptr(sc.mo)?,
            );
            let (mut pm, mut pt, mut px, mut pp, mut no_route) = (self.dev_ptr(mid)?, self.dev_ptr(tmp)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, 0u64);
            let (mut st, mut h2, mut i2, mut gc, mut uc) = (mp.expert_stride_bytes as u64, hs as u32, is as u32, 4.0f32, 25.0f32);
            let quant_block = |cols: usize| ((cols / 16).div_ceil(32) * 32) as u32;
            let mut qa = [arg(&mut xq), arg(&mut xs), arg(&mut xo2), arg(&mut px), arg(&mut h2), arg(&mut h2)];
            self.launch(self.kernels.nvfp4_quant_rows, (rows as u32, 1, 1), quant_block(hs), &mut qa, stream, "nvfp4_quant_rows")?;
            let mut a13 = [arg(&mut pm), arg(&mut xq), arg(&mut xs), arg(&mut xo2), arg(&mut pp), arg(&mut w), arg(&mut pr), arg(&mut st), arg(&mut h2), arg(&mut i2), arg(&mut gc), arg(&mut uc)];
            self.launch_shared(self.kernels.moe_w13_nvf4, (n_work, (2 * is / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, NVF4_SMEM_BYTES, &mut a13, stream, "moe_w13_nvf4")?;
            let mut qm = [arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pm), arg(&mut i2), arg(&mut i2)];
            self.launch(self.kernels.nvfp4_quant_rows, ((rows * 8) as u32, 1, 1), quant_block(is), &mut qm, stream, "nvfp4_quant_rows")?;
            let mut a2 = [arg(&mut pt), arg(&mut mq), arg(&mut ms), arg(&mut mo), arg(&mut pp), arg(&mut w), arg(&mut pr), arg(&mut no_route), arg(&mut st), arg(&mut h2), arg(&mut i2)];
            return self.launch_shared(self.kernels.moe_w2_nvf4, (n_work, (hs / NVF4_BLOCK_OUTS) as u32, 1), NVF4_BLOCK_THREADS, NVF4_SMEM_BYTES, &mut a2, stream, "moe_w2_nvf4");
        }
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(64), 1), 128, &mut args, stream, "moe_w13_grouped_wmma2")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
        let mut args = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(64), 1), 128, &mut args, stream, "moe_w2_grouped_wmma2")
    }

    fn inkling2_router_doorbell_and_moe_pass1(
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
        mp: MoeDispatchParams,
        doorbell: DeviceBuf,
        d_mc_vram: DeviceBuf,
        d_seq_vram: DeviceBuf,
        logical_layer: usize,
        phys_layer: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut w, mut pr, mut rt, mut lg, mut bi) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            self.dev_ptr(logits)?,
            self.opt_dev_ptr(bias)?,
        );
        let (mut rs, mut rsw, mut stb, mut nr) = (route_scale, row_stride_words as u32, self.dev_ptr(slot_table)?, rows as u32);
        let (mut xo, mut xi, mut hh) = (self.dev_ptr(xscratch)?, self.dev_ptr(x)?, mp.hidden_size as u32);
        let (mut db, mut dmc, mut dsq, mut ll, mut pl) = (
            self.dev_ptr(doorbell)?,
            self.dev_ptr(d_mc_vram)?,
            self.dev_ptr(d_seq_vram)?,
            logical_layer as u32,
            phys_layer as u32,
        );
        let mut gargs = [
            arg(&mut w), arg(&mut pr), arg(&mut rt), arg(&mut lg), arg(&mut bi),
            arg(&mut rs), arg(&mut rsw), arg(&mut stb), arg(&mut nr),
            arg(&mut xo), arg(&mut xi), arg(&mut hh),
            arg(&mut db), arg(&mut dmc), arg(&mut dsq), arg(&mut ll), arg(&mut pl),
        ];
        self.launch(
            self.kernels.inkling2_router_doorbell_group_128,
            (nr + 1, 1, 1),
            256,
            &mut gargs,
            stream,
            "inkling2_router_doorbell_group_128",
        )?;
        let n_work = (rows * 8) as u32;
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, xo, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args13 = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(64), 1), 128, &mut args13, stream, "moe_w13_grouped_wmma2")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, a, c, w, pr, 0u64);
        let mut args2 = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(64), 1), 128, &mut args2, stream, "moe_w2_grouped_wmma2")
    }

    fn inkling2_doorbell_wait_and_moe_pass2(
        &self,
        route: DeviceBuf,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        xscratch: DeviceBuf,
        full_slot_table: DeviceBuf,
        merged_st: DeviceBuf,
        pool: DeviceBuf,
        desc2: DeviceBuf,
        rows: usize,
        mp: MoeDispatchParams,
        doorbell: DeviceBuf,
        d_mc_vram: DeviceBuf,
        d_seq_vram: DeviceBuf,
        logical_layer: usize,
        phys_layer: usize,
        stream: Stream,
    ) -> Result<()> {
        let mut max_work2 = (rows * 8).min(64) as u32;
        let (mut w2, mut pr2, mut rt, mut rsw) = (
            self.dev_ptr(desc2)?,
            self.dev_ptr(desc2.slice(4096, desc2.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            16u32,
        );
        let (mut fst, mut mst, mut nr) = (self.dev_ptr(full_slot_table)?, self.dev_ptr(merged_st)?, rows as u32);
        let (mut db, mut dmc, mut dsq, mut ll, mut pl) = (
            self.dev_ptr(doorbell)?,
            self.dev_ptr(d_mc_vram)?,
            self.dev_ptr(d_seq_vram)?,
            logical_layer as u32,
            phys_layer as u32,
        );
        let mut wargs = [
            arg(&mut w2), arg(&mut pr2), arg(&mut rt), arg(&mut rsw),
            arg(&mut fst), arg(&mut mst), arg(&mut nr),
            arg(&mut db), arg(&mut dmc), arg(&mut dsq), arg(&mut ll), arg(&mut pl), arg(&mut max_work2),
        ];
        self.launch(
            self.kernels.inkling2_doorbell_wait_group_128,
            (1, 1, 1),
            128,
            &mut wargs,
            stream,
            "inkling2_doorbell_wait_group_128",
        )?;
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w2, pr2);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args13 = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (max_work2, (2 * i).div_ceil(64), 1), 128, &mut args13, stream, "moe_w13_grouped_wmma2")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, a, c, w2, pr2, 0u64);
        let mut args2 = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (max_work2, h.div_ceil(64), 1), 128, &mut args2, stream, "moe_w2_grouped_wmma2")
    }

    fn moe_post_rows(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, rows: usize, hidden: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut h) = (self.dev_ptr(out)?, self.dev_ptr(tmp)?, self.dev_ptr(slot_table)?, self.dev_ptr(route)?, hidden as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut h)];
        self.launch(self.kernels.moe_post_rows, (h.div_ceil(256), rows as u32, 1), 256, &mut args, stream, "moe_post_rows")
    }

    fn moe_post_sconv_rows(&self, cur: DeviceBuf, ffn_inp: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, state: DeviceBuf, weight: DeviceBuf, hist: Option<DeviceBuf>, hidden: usize, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh) = (
            self.dev_ptr(cur)?, self.dev_ptr(ffn_inp)?, self.dev_ptr(tmp)?, self.dev_ptr(slot_table)?,
            self.dev_ptr(route)?, self.dev_ptr(state)?, self.dev_ptr(weight)?, self.opt_dev_ptr(hist)?,
        );
        let (mut hd, mut r) = (hidden as u32, rows as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut g), arg(&mut hh), arg(&mut hd), arg(&mut r)];
        if rows <= 8 && hidden % 4 == 0 {
            return self.launch(self.kernels.moe_post_sconv_rows, ((hd >> 2).div_ceil(32), 1, 1), 32, &mut args, stream, "moe_post_sconv_rows");
        }
        self.launch(self.kernels.moe_post_sconv_rows, (hd.div_ceil(256), 1, 1), 256, &mut args, stream, "moe_post_sconv_rows")
    }

    fn sconv_k4_rows_multi(
        &self,
        weight: DeviceBuf,
        dim: usize,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize)],
        stream: Stream,
    ) -> Result<()> {
        if items.len() <= 1 || dim % 4 != 0 || self.kernels.sconv_k4_rows_multi.is_none()
            || env_cached("SMALLTIDE_MULTI_LANE_FUSE").map_or(false, |v| v.trim() == "0")
        {
            for &(out, state, x, hist, rows) in items {
                self.sconv_k4_rows_hist(out, state, x, weight, None, dim, 0, rows, 0, hist, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        struct SconvMultiArgs {
            weight: CuDevicePtr,
            out: [CuDevicePtr; 8],
            state: [CuDevicePtr; 8],
            x: [CuDevicePtr; 8],
            hist: [CuDevicePtr; 8],
            rows: [u32; 8],
            dim: u32,
            n_slices: u32,
        }
        let w_ptr = self.dev_ptr(weight)?;
        for chunk in items.chunks(8) {
            let mut a = SconvMultiArgs {
                weight: w_ptr, out: [0; 8], state: [0; 8], x: [0; 8], hist: [0; 8],
                rows: [0; 8], dim: dim as u32, n_slices: chunk.len() as u32,
            };
            for (i, &(out, state, x, hist, rows)) in chunk.iter().enumerate() {
                a.out[i] = self.dev_ptr(out)?;
                a.state[i] = self.dev_ptr(state)?;
                a.x[i] = self.dev_ptr(x)?;
                a.hist[i] = self.opt_dev_ptr(hist)?;
                a.rows[i] = rows as u32;
            }
            let gx = ((dim as u32) / 4).div_ceil(64);
            let mut args = [arg(&mut a)];
            self.launch(self.kernels.sconv_k4_rows_multi, (gx, 1, chunk.len() as u32), 64, &mut args, stream, "sconv_k4_rows_multi")?;
        }
        Ok(())
    }

    fn moe_post_sconv_rows_multi(
        &self,
        slot_table: DeviceBuf,
        weight: DeviceBuf,
        hidden: usize,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, usize)],
        stream: Stream,
    ) -> Result<()> {
        if items.len() <= 1 || hidden % 4 != 0 || self.kernels.moe_post_sconv_rows_multi.is_none()
            || env_cached("SMALLTIDE_MULTI_LANE_FUSE").map_or(false, |v| v.trim() == "0")
        {
            for &(cur, ffn_inp, tmp, route, state, hist, rows) in items {
                self.moe_post_sconv_rows(cur, ffn_inp, tmp, slot_table, route, state, weight, hist, hidden, rows, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        struct MoePostMultiArgs {
            slot_table: CuDevicePtr,
            weight: CuDevicePtr,
            cur: [CuDevicePtr; 8],
            ffn_inp: [CuDevicePtr; 8],
            tmp: [CuDevicePtr; 8],
            route: [CuDevicePtr; 8],
            state: [CuDevicePtr; 8],
            hist: [CuDevicePtr; 8],
            rows: [u32; 8],
            hidden: u32,
            n_slices: u32,
        }
        let (st_ptr, w_ptr) = (self.dev_ptr(slot_table)?, self.dev_ptr(weight)?);
        for chunk in items.chunks(8) {
            let mut a = MoePostMultiArgs {
                slot_table: st_ptr, weight: w_ptr,
                cur: [0; 8], ffn_inp: [0; 8], tmp: [0; 8], route: [0; 8], state: [0; 8], hist: [0; 8],
                rows: [0; 8], hidden: hidden as u32, n_slices: chunk.len() as u32,
            };
            for (i, &(cur, ffn_inp, tmp, route, state, hist, rows)) in chunk.iter().enumerate() {
                a.cur[i] = self.dev_ptr(cur)?;
                a.ffn_inp[i] = self.dev_ptr(ffn_inp)?;
                a.tmp[i] = self.dev_ptr(tmp)?;
                a.route[i] = self.dev_ptr(route)?;
                a.state[i] = self.dev_ptr(state)?;
                a.hist[i] = self.opt_dev_ptr(hist)?;
                a.rows[i] = rows as u32;
            }
            let gx = ((hidden as u32) / 4).div_ceil(64);
            let mut args = [arg(&mut a)];
            self.launch(self.kernels.moe_post_sconv_rows_multi, (gx, 1, chunk.len() as u32), 64, &mut args, stream, "moe_post_sconv_rows_multi")?;
        }
        Ok(())
    }

    fn attn_prep_rows_multi(
        &self,
        items: &[(AttnPrepParams, Option<(DeviceBuf, DeviceBuf)>, usize, usize)],
        is_local: bool,
        tau: Option<(f32, f32)>,
        stream: Stream,
    ) -> Result<()> {
        if items.len() <= 1 || self.kernels.attn_prep_rows_multi.is_none()
            || env_cached("SMALLTIDE_MULTI_LANE_FUSE").map_or(false, |v| v.trim() == "0")
        {
            for &(p, hist, pos0, rows) in items {
                self.attn_prep_rows(p, hist, pos0, is_local, rows, tau, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct AttnPrepSlice {
            page_table: CuDevicePtr,
            q: CuDevicePtr,
            r: CuDevicePtr,
            k_raw: CuDevicePtr,
            v_raw: CuDevicePtr,
            k_dyn: CuDevicePtr,
            v_dyn: CuDevicePtr,
            sconv_k: CuDevicePtr,
            sconv_v: CuDevicePtr,
            rel_table: CuDevicePtr,
            k_cache: CuDevicePtr,
            k_scales: CuDevicePtr,
            v_cache: CuDevicePtr,
            v_scales: CuDevicePtr,
            hist_k: CuDevicePtr,
            hist_v: CuDevicePtr,
            max_seq: u32,
            pos0: u32,
            rows: u32,
            _pad: u32,
        }
        #[repr(C)]
        struct AttnPrepMultiArgs {
            k_w: CuDevicePtr,
            v_w: CuDevicePtr,
            q_scale: CuDevicePtr,
            r_scale: CuDevicePtr,
            rel_proj: CuDevicePtr,
            n_q: u32,
            n_kv: u32,
            rel_extent: u32,
            qk_thr: f32,
            rel_thr: f32,
            eps: f32,
            is_local: u32,
            v_q4: u32,
            tau_alpha: f32,
            tau_floor: f32,
            n_slices: u32,
            sl: [AttnPrepSlice; 8],
        }
        let (ta, tf) = tau.unwrap_or((0.0, 1.0));
        let p0 = items[0].0;
        for chunk in items.chunks(8) {
            let mut m = AttnPrepMultiArgs {
                k_w: self.dev_ptr(p0.k_w)?,
                v_w: self.dev_ptr(p0.v_w)?,
                q_scale: self.dev_ptr(p0.q_scale)?,
                r_scale: self.dev_ptr(p0.r_scale)?,
                rel_proj: self.dev_ptr(p0.rel_proj)?,
                n_q: p0.n_q_heads as u32,
                n_kv: p0.n_kv_heads as u32,
                rel_extent: p0.rel_extent as u32,
                qk_thr: p0.qk_threshold,
                rel_thr: p0.rel_threshold,
                eps: p0.eps,
                is_local: is_local as u32,
                v_q4: p0.v_q4 as u32,
                tau_alpha: ta,
                tau_floor: tf,
                n_slices: chunk.len() as u32,
                sl: [AttnPrepSlice::default(); 8],
            };
            let mut max_rows = 0usize;
            for (i, &(pp, hist, pos0, rows)) in chunk.iter().enumerate() {
                max_rows = max_rows.max(rows);
                m.sl[i] = AttnPrepSlice {
                    page_table: self.opt_dev_ptr(pp.page_table)?,
                    q: self.dev_ptr(pp.q)?,
                    r: self.dev_ptr(pp.r)?,
                    k_raw: self.dev_ptr(pp.k_raw)?,
                    v_raw: self.dev_ptr(pp.v_raw)?,
                    k_dyn: self.opt_dev_ptr(pp.k_dyn)?,
                    v_dyn: self.opt_dev_ptr(pp.v_dyn)?,
                    sconv_k: self.dev_ptr(pp.sconv_k)?,
                    sconv_v: self.dev_ptr(pp.sconv_v)?,
                    rel_table: self.dev_ptr(pp.rel_table)?,
                    k_cache: self.dev_ptr(pp.k_cache)?,
                    k_scales: self.dev_ptr(pp.k_scales)?,
                    v_cache: self.dev_ptr(pp.v_cache)?,
                    v_scales: self.dev_ptr(pp.v_scales)?,
                    hist_k: match hist { Some((k, _)) => self.dev_ptr(k)?, None => 0 },
                    hist_v: match hist { Some((_, v)) => self.dev_ptr(v)?, None => 0 },
                    max_seq: pp.max_seq as u32,
                    pos0: pos0 as u32,
                    rows: rows as u32,
                    _pad: 0,
                };
            }
            let blocks = (p0.n_kv_heads + 2 * p0.n_q_heads * max_rows) as u32;
            let mut args = [arg(&mut m)];
            self.launch(self.kernels.attn_prep_rows_multi, (blocks, chunk.len() as u32, 1), 128, &mut args, stream, "attn_prep_rows_multi")?;
        }
        Ok(())
    }

    fn attn_prefill_fp8_split_multi(
        &self,
        part_o: DeviceBuf,
        part_m: DeviceBuf,
        part_l: DeviceBuf,
        items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<DeviceBuf>, Option<DeviceBuf>, PrefillAttnParams, usize)],
        stream: Stream,
    ) -> Result<()> {
        if items.len() <= 1
            || self.kernels.attn_prefill_wmma_split_multi.is_none()
            || self.kernels.attn_prefill_wmma_reduce_multi.is_none()
            || env_cached("SMALLTIDE_ATTN_NOSPLIT").is_some()
            || env_cached("SMALLTIDE_MULTI_LANE_FUSE").map_or(false, |v| v.trim() == "0")
        {
            for &(out, q, kc, ks, vc, vs, rt, sk, pp, _) in items {
                self.attn_prefill_fp8_split(out, part_o, part_m, part_l, q, kc, ks, vc, vs, rt, sk, pp, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy, Default)]
        struct AttnSplitSlice {
            out: CuDevicePtr,
            q: CuDevicePtr,
            k_cache: CuDevicePtr,
            k_scales: CuDevicePtr,
            v_cache: CuDevicePtr,
            v_scales: CuDevicePtr,
            rel_table: CuDevicePtr,
            sinks: CuDevicePtr,
            page_table: CuDevicePtr,
            max_seq: u32,
            pos0: u32,
            rows: u32,
            row_off: u32,
        }
        #[repr(C)]
        struct AttnSplitMultiArgs {
            part_o: CuDevicePtr,
            part_m: CuDevicePtr,
            part_l: CuDevicePtr,
            n_q_heads: u32,
            n_kv_heads: u32,
            window: u32,
            rel_extent: u32,
            inv_sqrt_d: f32,
            num_splits: u32,
            v_q4: u32,
            n_slices: u32,
            _pad: u32,
            sl: [AttnSplitSlice; 8],
        }
        let per_split: usize = env_cached("SMALLTIDE_ATTN_SPLIT_TILES").and_then(|v| v.trim().parse().ok()).unwrap_or(2usize).max(1);
        let (po, pm, pl) = (self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let pp0 = items[0].8;
        let g = pp0.n_q_heads / pp0.n_kv_heads;
        for chunk in items.chunks(8) {
            let mut max_tiles = 1usize;
            let mut max_rows = 0usize;
            for &(_, _, _, _, _, _, _, _, pp, _) in chunk {
                let lo0 = if pp.window != 0 && pp.pos0 + 1 > pp.window { pp.pos0 + 1 - pp.window } else { 0 };
                let key_lo = lo0 & !15;
                let key_hi = pp.pos0 + pp.rows.saturating_sub(1);
                let n_tiles = (key_hi.saturating_sub(key_lo)) / 16 + 1;
                max_tiles = max_tiles.max(n_tiles);
                max_rows = max_rows.max(pp.rows);
            }
            // Cap splits when many lanes run together so the 188 SMs stay saturated without excessive reduce overhead.
            let num_splits = (max_tiles / per_split).clamp(1, 16) as u32;
            let mut a = AttnSplitMultiArgs {
                part_o: po, part_m: pm, part_l: pl,
                n_q_heads: pp0.n_q_heads as u32,
                n_kv_heads: pp0.n_kv_heads as u32,
                window: pp0.window as u32,
                rel_extent: pp0.rel_extent as u32,
                inv_sqrt_d: pp0.inv_sqrt_d,
                num_splits,
                v_q4: pp0.v_q4 as u32,
                n_slices: chunk.len() as u32,
                _pad: 0,
                sl: [AttnSplitSlice::default(); 8],
            };
            for (i, &(out, q, kc, ks, vc, vs, rt, sk, pp, row_off)) in chunk.iter().enumerate() {
                a.sl[i] = AttnSplitSlice {
                    out: self.dev_ptr(out)?,
                    q: self.dev_ptr(q)?,
                    k_cache: self.dev_ptr(kc)?,
                    k_scales: self.dev_ptr(ks)?,
                    v_cache: self.dev_ptr(vc)?,
                    v_scales: self.dev_ptr(vs)?,
                    rel_table: self.opt_dev_ptr(rt)?,
                    sinks: self.opt_dev_ptr(sk)?,
                    page_table: self.opt_dev_ptr(pp.page_table)?,
                    max_seq: pp.max_seq as u32,
                    pos0: pp.pos0 as u32,
                    rows: pp.rows as u32,
                    row_off: row_off as u32,
                };
            }
            let max_q_blks = (max_rows * g).div_ceil(16) as u32;
            let mut args1 = [arg(&mut a)];
            self.launch(
                self.kernels.attn_prefill_wmma_split_multi,
                (pp0.n_kv_heads as u32, max_q_blks, num_splits * chunk.len() as u32),
                128,
                &mut args1,
                stream,
                "attn_prefill_wmma_split_multi",
            )?;
            let mut args2 = [arg(&mut a)];
            self.launch(
                self.kernels.attn_prefill_wmma_reduce_multi,
                (pp0.n_q_heads as u32, max_rows as u32, chunk.len() as u32),
                32,
                &mut args2,
                stream,
                "attn_prefill_wmma_reduce_multi",
            )?;
        }
        Ok(())
    }

    fn mix_rows(&self, pp: MixRowsParams, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ArgsC {
            cur: CuDevicePtr, add_src: CuDevicePtr, residual: CuDevicePtr, blocks: CuDevicePtr,
            copy_out: CuDevicePtr, queries: CuDevicePtr, mix_out: CuDevicePtr,
            norm_w0: CuDevicePtr, norm_w1: CuDevicePtr, norm_w2: CuDevicePtr, norm_out: CuDevicePtr,
            nb: u32, boundary: u32, nq: u32, hidden: u32, rows: u32, eps: f32,
            sconv_x: CuDevicePtr, sconv_state: CuDevicePtr, sconv_w: CuDevicePtr, sconv_hist: CuDevicePtr,
        }
        if pp.hidden > 3072 || pp.hidden % 4 != 0 || pp.nq == 0 || pp.nq > 3 || pp.nb + (pp.boundary as usize) > 8 || pp.rows == 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "mix_rows: unsupported shape".into() });
        }
        let (sx, sst, sw, sh) = match pp.sconv {
            Some((x, st, w, h)) => (self.dev_ptr(x)?, self.dev_ptr(st)?, self.dev_ptr(w)?, self.dev_ptr(h)?),
            None => (0, 0, 0, 0),
        };
        let mut a = ArgsC {
            cur: self.dev_ptr(pp.cur)?, add_src: self.opt_dev_ptr(pp.add_src)?, residual: self.opt_dev_ptr(pp.residual)?,
            blocks: self.opt_dev_ptr(pp.blocks)?, copy_out: self.opt_dev_ptr(pp.copy_out)?, queries: self.opt_dev_ptr(pp.queries)?,
            mix_out: self.opt_dev_ptr(pp.mix_out)?, norm_w0: self.opt_dev_ptr(pp.norm_w[0])?, norm_w1: self.opt_dev_ptr(pp.norm_w[1])?,
            norm_w2: self.opt_dev_ptr(pp.norm_w[2])?, norm_out: self.opt_dev_ptr(pp.norm_out)?,
            nb: pp.nb as u32, boundary: pp.boundary as u32, nq: pp.nq as u32, hidden: pp.hidden as u32, rows: pp.rows as u32, eps: pp.eps,
            sconv_x: sx, sconv_state: sst, sconv_w: sw, sconv_hist: sh,
        };
        let mut args = [arg(&mut a)];
        let threads = ((pp.hidden / 4).div_ceil(3) as u32).div_ceil(32) * 32;
        self.launch(self.kernels.mix_rows, (pp.rows as u32, 1, 1), threads.clamp(32, 256), &mut args, stream, "mix_rows")
    }

    fn ctrl_prep_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf)], hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let mut a = self.ctrl_args(hidden, eps);
        if items.is_empty() || items.len() > 4 || hidden > 3072 || hidden % 4 != 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "ctrl_prep_multi: 1..=4 items".into() });
        }
        for (i, &(o, c, m)) in items.iter().enumerate() {
            a.out[i] = self.dev_ptr(o)?;
            a.cur[i] = self.dev_ptr(c)?;
            a.msg[i] = self.dev_ptr(m)?;
        }
        let mut args = [arg(&mut a)];
        let threads = ((hidden / 4).div_ceil(3) as u32).div_ceil(32) * 32;
        self.launch(self.kernels.ctrl_prep_multi, (2, rows as u32, items.len() as u32), threads.clamp(32, 256), &mut args, stream, "ctrl_prep_multi")
    }

    fn ctrl_apply_norm_multi(&self, items: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, Option<(DeviceBuf, DeviceBuf)>)], hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let mut a = self.ctrl_args(hidden, eps);
        if items.is_empty() || items.len() > 4 || hidden > 3072 || hidden % 4 != 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "ctrl_apply_norm_multi: bad shape".into() });
        }
        for (i, &(o, c, m, g, f, n)) in items.iter().enumerate() {
            a.out[i] = self.dev_ptr(o)?;
            a.cur[i] = self.dev_ptr(c)?;
            a.msg[i] = self.dev_ptr(m)?;
            a.gain[i] = self.dev_ptr(g)?;
            a.forget[i] = self.dev_ptr(f)?;
            if let Some((w, no)) = n {
                a.norm_w[i] = self.dev_ptr(w)?;
                a.norm_out[i] = self.dev_ptr(no)?;
            }
        }
        let mut args = [arg(&mut a)];
        let threads = ((hidden / 4).div_ceil(3) as u32).div_ceil(32) * 32;
        self.launch(self.kernels.ctrl_apply_norm_multi, (rows as u32, items.len() as u32, 1), threads.clamp(32, 256), &mut args, stream, "ctrl_apply_norm_multi")
    }

    fn vit_gemm_bf16(&self, y: DeviceBuf, x: DeviceBuf, w: DeviceBuf, m: usize, n: usize, k: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(y)?, self.dev_ptr(x)?, self.dev_ptr(w)?);
        let (mut mm, mut nn, mut kk) = (m as u32, n as u32, k as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut mm), arg(&mut nn), arg(&mut kk)];
        self.launch(self.kernels.vit_gemm_bf16, (nn.div_ceil(64), mm.div_ceil(128), 1), 256, &mut args, stream, "vit_gemm_bf16")
    }

    fn vit_epilogue_mode(&self, out: DeviceBuf, y: DeviceBuf, bias: Option<DeviceBuf>, gamma: Option<DeviceBuf>, residual: Option<DeviceBuf>, m: usize, n: usize, gelu_mode: u32, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e) = (self.dev_ptr(out)?, self.dev_ptr(y)?, self.opt_dev_ptr(bias)?, self.opt_dev_ptr(gamma)?, self.opt_dev_ptr(residual)?);
        let (mut mm, mut nn, mut g) = (m as u32, n as u32, gelu_mode);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut mm), arg(&mut nn), arg(&mut g)];
        self.launch(self.kernels.vit_epilogue, (nn.div_ceil(256), mm, 1), 256, &mut args, stream, "vit_epilogue")
    }

    fn vit_ln(&self, out: DeviceBuf, x: DeviceBuf, w: DeviceBuf, b: DeviceBuf, rows: usize, n: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut a, mut bb, mut c, mut d) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w)?, self.dev_ptr(b)?);
        let (mut r, mut nn, mut e) = (rows as u32, n as u32, eps);
        let mut args = [arg(&mut a), arg(&mut bb), arg(&mut c), arg(&mut d), arg(&mut r), arg(&mut nn), arg(&mut e)];
        self.launch(self.kernels.vit_ln, (r, 1, 1), 256, &mut args, stream, "vit_ln")
    }

    fn vit_rope(&self, qkv: DeviceBuf, rows: usize, heads: usize, cs: DeviceBuf, sn: DeviceBuf, stream: Stream) -> Result<()> {
        let (mut a, mut c, mut d) = (self.dev_ptr(qkv)?, self.dev_ptr(cs)?, self.dev_ptr(sn)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [arg(&mut a), arg(&mut r), arg(&mut h), arg(&mut c), arg(&mut d)];
        self.launch(self.kernels.vit_rope, (r, 1, 1), 256, &mut args, stream, "vit_rope")
    }

    fn vit_rope_neox(&self, qkv: DeviceBuf, rows: usize, heads: usize, head_dim: usize, cs: DeviceBuf, sn: DeviceBuf, stream: Stream) -> Result<()> {
        let (mut a, mut c, mut d) = (self.dev_ptr(qkv)?, self.dev_ptr(cs)?, self.dev_ptr(sn)?);
        let (mut r, mut h, mut hd) = (rows as u32, heads as u32, head_dim as u32);
        let mut args = [arg(&mut a), arg(&mut r), arg(&mut h), arg(&mut hd), arg(&mut c), arg(&mut d)];
        self.launch(self.kernels.vit_rope_neox, (r, 1, 1), 256, &mut args, stream, "vit_rope_neox")
    }

    fn vit_attn(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(out)?, self.dev_ptr(qkv)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut r), arg(&mut h)];
        self.launch(self.kernels.vit_attn, (r.div_ceil(64), h, 1), 64, &mut args, stream, "vit_attn")
    }

    fn vit_attn_hd72(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(out)?, self.dev_ptr(qkv)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut r), arg(&mut h)];
        self.launch(self.kernels.vit_attn_hd72, (r.div_ceil(64), h, 1), 64, &mut args, stream, "vit_attn_hd72")
    }

    fn vit_rms(&self, out: DeviceBuf, x: DeviceBuf, w: DeviceBuf, rows: usize, n: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut a, mut bb, mut c) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(w)?);
        let (mut r, mut nn, mut e) = (rows as u32, n as u32, eps);
        let mut args = [arg(&mut a), arg(&mut bb), arg(&mut c), arg(&mut r), arg(&mut nn), arg(&mut e)];
        self.launch(self.kernels.vit_rms, (r, 1, 1), 256, &mut args, stream, "vit_rms")
    }

    fn vit_rope_il(&self, qkv: DeviceBuf, rows: usize, heads: usize, head_dim: usize, cs: DeviceBuf, sn: DeviceBuf, stream: Stream) -> Result<()> {
        let (mut a, mut c, mut d) = (self.dev_ptr(qkv)?, self.dev_ptr(cs)?, self.dev_ptr(sn)?);
        let (mut r, mut h, mut hd) = (rows as u32, heads as u32, head_dim as u32);
        let mut args = [arg(&mut a), arg(&mut r), arg(&mut h), arg(&mut hd), arg(&mut c), arg(&mut d)];
        self.launch(self.kernels.vit_rope_il, (r, 1, 1), 256, &mut args, stream, "vit_rope_il")
    }

    fn vit_attn_hd128(&self, out: DeviceBuf, qkv: DeviceBuf, rows: usize, heads: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b) = (self.dev_ptr(out)?, self.dev_ptr(qkv)?);
        let (mut r, mut h) = (rows as u32, heads as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut r), arg(&mut h)];
        self.launch(self.kernels.vit_attn_hd128, (r.div_ceil(64), h, 1), 128, &mut args, stream, "vit_attn_hd128")
    }

    fn dspark_mix_rms(&self, out: DeviceBuf, taps: DeviceBuf, tap_stride: usize, alpha: [f32; 4], w: DeviceBuf, rows: usize, d: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut o, mut t, mut ts, mut a0, mut a1, mut a2, mut a3, mut ww, mut dd, mut e) = (
            self.dev_ptr(out)?, self.dev_ptr(taps)?, tap_stride as u32, alpha[0], alpha[1], alpha[2], alpha[3],
            self.dev_ptr(w)?, d as u32, eps,
        );
        let mut args = [arg(&mut o), arg(&mut t), arg(&mut ts), arg(&mut a0), arg(&mut a1), arg(&mut a2), arg(&mut a3), arg(&mut ww), arg(&mut dd), arg(&mut e)];
        self.launch(self.kernels.dspark_mix_rms, (rows as u32, 1, 1), 1024, &mut args, stream, "dspark_mix_rms")
    }

    fn dspark_head_norm_rope(&self, x: DeviceBuf, w: DeviceBuf, nh: usize, rows: usize, pos0: usize, theta: f32, eps: f32, stream: Stream) -> Result<()> {
        let (mut xx, mut ww, mut n, mut p0, mut lt, mut e) = (self.dev_ptr(x)?, self.dev_ptr(w)?, nh as u32, pos0 as u32, theta.log2(), eps);
        let mut args = [arg(&mut xx), arg(&mut ww), arg(&mut n), arg(&mut p0), arg(&mut lt), arg(&mut e)];
        self.launch(self.kernels.dspark_head_norm_rope, (nh as u32, rows as u32, 1), 64, &mut args, stream, "dspark_head_norm_rope")
    }

    fn dspark_ctx_store(&self, kc: DeviceBuf, vc: DeviceBuf, k: DeviceBuf, v: DeviceBuf, pos0: usize, rows: usize, ring: usize, dim: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut p0, mut rg, mut dm) = (self.dev_ptr(kc)?, self.dev_ptr(vc)?, self.dev_ptr(k)?, self.dev_ptr(v)?, pos0 as u32, ring as u32, dim as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut p0), arg(&mut rg), arg(&mut dm)];
        self.launch(self.kernels.dspark_ctx_store, (rows as u32, 1, 1), 256, &mut args, stream, "dspark_ctx_store")
    }

    fn dspark_attn(&self, out: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, vc: DeviceBuf, rows: usize, pp: usize, lo: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32, stream: Stream) -> Result<()> {
        let (mut o, mut qq, mut a, mut b, mut c, mut d) = (self.dev_ptr(out)?, self.dev_ptr(q)?, self.dev_ptr(kb)?, self.dev_ptr(vb)?, self.dev_ptr(kc)?, self.dev_ptr(vc)?);
        let (mut pv, mut lv, mut rg, mut n1, mut n2, mut nb, mut sc) = (pp as u32, lo as u32, ring as u32, nh as u32, nkv as u32, nblk as u32, scale);
        let mut args = [arg(&mut o), arg(&mut qq), arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut pv), arg(&mut lv), arg(&mut rg), arg(&mut n1), arg(&mut n2), arg(&mut nb), arg(&mut sc)];
        self.launch(self.kernels.dspark_attn, (nh as u32, rows as u32, 1), 256, &mut args, stream, "dspark_attn")
    }

    fn dspark_markov_step(&self, z: DeviceBuf, raw: DeviceBuf, state: DeviceBuf, latent: DeviceBuf, w1: DeviceBuf, drafts: DeviceBuf, step: usize, anchor: u32, h: DeviceBuf, frnn: DeviceBuf, rnn_w: DeviceBuf, rnn_b: DeviceBuf, base: DeviceBuf, fold_b: DeviceBuf, fold16: DeviceBuf, pmax: DeviceBuf, pidx: DeviceBuf, r: usize, d: usize, v: usize, cap: f32, stream: Stream) -> Result<()> {
        let (mut zz, mut st, mut w1p, mut dr, mut sp, mut an, mut hh, mut fr, mut rr, mut dd) = (
            self.dev_ptr(z)?, self.dev_ptr(state)?, self.dev_ptr(w1)?, self.dev_ptr(drafts)?, step as u32, anchor,
            self.dev_ptr(h)?, self.dev_ptr(frnn)?, r as u32, d as u32,
        );
        let nz = (2 * r + 2 * d) as u32;
        let mut args = [arg(&mut zz), arg(&mut st), arg(&mut w1p), arg(&mut dr), arg(&mut sp), arg(&mut an), arg(&mut hh), arg(&mut fr), arg(&mut rr), arg(&mut dd)];
        self.launch(self.kernels.dspark_z, (nz.div_ceil(256), 1, 1), 256, &mut args, stream, "dspark_z")?;
        self.gemv_f32(raw, z, rnn_w, 3 * r, 2 * r + 2 * d, stream)?;
        let (mut st2, mut la, mut rw, mut rb, mut r2) = (self.dev_ptr(state)?, self.dev_ptr(latent)?, self.dev_ptr(raw)?, self.dev_ptr(rnn_b)?, r as u32);
        let mut args = [arg(&mut st2), arg(&mut la), arg(&mut rw), arg(&mut rb), arg(&mut r2)];
        self.launch(self.kernels.dspark_cell, ((r as u32).div_ceil(256), 1, 1), 256, &mut args, stream, "dspark_cell")?;
        let nparts = (v as u32).div_ceil(256);
        let (mut pm, mut pi, mut bs, mut fb, mut f16p, mut la2, mut vv, mut r3, mut cp) = (
            self.dev_ptr(pmax)?, self.dev_ptr(pidx)?, self.dev_ptr(base)?, self.dev_ptr(fold_b)?,
            self.dev_ptr(fold16)?, self.dev_ptr(latent)?, v as u32, r as u32, cap,
        );
        let mut args = [arg(&mut pm), arg(&mut pi), arg(&mut bs), arg(&mut fb), arg(&mut f16p), arg(&mut la2), arg(&mut vv), arg(&mut r3), arg(&mut cp)];
        self.launch(self.kernels.dspark_logits_argmax, (nparts, 1, 1), 256, &mut args, stream, "dspark_logits_argmax")?;
        let (mut dr2, mut sp2, mut pm2, mut pi2, mut np) = (self.dev_ptr(drafts)?, step as u32, self.dev_ptr(pmax)?, self.dev_ptr(pidx)?, nparts);
        let mut args = [arg(&mut dr2), arg(&mut sp2), arg(&mut pm2), arg(&mut pi2), arg(&mut np)];
        self.launch(self.kernels.dspark_argmax_final, (1, 1, 1), 1024, &mut args, stream, "dspark_argmax_final")
    }

    fn dspark_quant_fold_fp8(&self, dst: DeviceBuf, scales: DeviceBuf, src: DeviceBuf, r: usize, v: usize, v_pad: usize, stream: Stream) -> Result<()> {
        let (mut d, mut sc, mut s, mut vv, mut vp) = (self.dev_ptr(dst)?, self.dev_ptr(scales)?, self.dev_ptr(src)?, v as u32, v_pad as u32);
        let mut args = [arg(&mut d), arg(&mut sc), arg(&mut s), arg(&mut vv), arg(&mut vp)];
        self.launch(self.kernels.dspark_quant_fold_fp8, (r as u32, 1, 1), 1024, &mut args, stream, "dspark_quant_fold_fp8")
    }

    fn dspark_markov_step_fast(&self, state: DeviceBuf, latent: DeviceBuf, w1: DeviceBuf, drafts: DeviceBuf, margins: DeviceBuf, step: usize, anchor: u32, w_dyn: DeviceBuf, frnn_proj: DeviceBuf, hb_proj: DeviceBuf, rnn_b: DeviceBuf, base: DeviceBuf, fold_b: DeviceBuf, fold_fp8: DeviceBuf, fold_scales: DeviceBuf, pmax: DeviceBuf, pidx: DeviceBuf, pmax2: DeviceBuf, r: usize, v: usize, v_pad: usize, stream: Stream) -> Result<()> {
        let (mut st, mut la, mut w1p, mut dr, mut sp, mut an) = (self.dev_ptr(state)?, self.dev_ptr(latent)?, self.dev_ptr(w1)?, self.dev_ptr(drafts)?, step as u32, anchor);
        let (mut wd, mut fp, mut hp, mut rb, mut rr) = (self.dev_ptr(w_dyn)?, self.dev_ptr(frnn_proj)?, self.dev_ptr(hb_proj)?, self.dev_ptr(rnn_b)?, r as u32);
        let mut args = [arg(&mut st), arg(&mut la), arg(&mut w1p), arg(&mut dr), arg(&mut sp), arg(&mut an), arg(&mut wd), arg(&mut fp), arg(&mut hp), arg(&mut rb), arg(&mut rr)];
        self.launch(self.kernels.dspark_rnn_step, (rr.div_ceil(8), 1, 1), 256, &mut args, stream, "dspark_rnn_step")?;

        let nparts = (v as u32).div_ceil(1024);
        let (mut pm, mut pi, mut pm2, mut bs, mut fb, mut ff, mut fs, mut la2, mut vv, mut vp, mut r2) = (
            self.dev_ptr(pmax)?, self.dev_ptr(pidx)?, self.dev_ptr(pmax2)?, self.dev_ptr(base)?,
            self.dev_ptr(fold_b)?, self.dev_ptr(fold_fp8)?, self.dev_ptr(fold_scales)?,
            self.dev_ptr(latent)?, v as u32, v_pad as u32, r as u32,
        );
        let mut args = [arg(&mut pm), arg(&mut pi), arg(&mut pm2), arg(&mut bs), arg(&mut fb), arg(&mut ff), arg(&mut fs), arg(&mut la2), arg(&mut vv), arg(&mut vp), arg(&mut r2)];
        self.launch(self.kernels.dspark_logits_argmax_fp8, (nparts, 1, 1), 256, &mut args, stream, "dspark_logits_argmax_fp8")?;

        let (mut dr2, mut mg, mut sp2, mut pm_b, mut pi_b, mut pm2_b, mut np) = (self.dev_ptr(drafts)?, self.dev_ptr(margins)?, step as u32, pm, pi, pm2, nparts);
        let mut args = [arg(&mut dr2), arg(&mut mg), arg(&mut sp2), arg(&mut pm_b), arg(&mut pi_b), arg(&mut pm2_b), arg(&mut np)];
        self.launch(self.kernels.dspark_argmax_final_margin, (1, 1, 1), 256, &mut args, stream, "dspark_argmax_final_margin")
    }

    fn argmax_rows(&self, out: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(x)?, n as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut nn)];
        self.launch(self.kernels.argmax_rows, (rows as u32, 1, 1), 1024, &mut args, stream, "argmax_rows")
    }

    fn argmax_rows_fast(&self, out: DeviceBuf, scratch: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> {
        const PARTS: u32 = 16;
        let pbytes = rows * (PARTS as usize) * 4;
        let (mut pv, mut pi, mut xx, mut nn) = (self.dev_ptr(scratch.slice(0, pbytes))?, self.dev_ptr(scratch.slice(pbytes, pbytes))?, self.dev_ptr(x)?, n as u32);
        let mut args1 = [arg(&mut pv), arg(&mut pi), arg(&mut xx), arg(&mut nn)];
        self.launch(self.kernels.argmax_rows_part, (PARTS, rows as u32, 1), 256, &mut args1, stream, "argmax_rows_part")?;
        let (mut oo, mut pv2, mut pi2, mut np) = (self.dev_ptr(out)?, pv, pi, PARTS);
        let mut args2 = [arg(&mut oo), arg(&mut pv2), arg(&mut pi2), arg(&mut np)];
        self.launch(self.kernels.argmax_rows_reduce, (rows as u32, 1, 1), 32, &mut args2, stream, "argmax_rows_reduce")
    }

    fn logits_filter_rows(&self, out_idx: DeviceBuf, out_val: DeviceBuf, counts: DeviceBuf, row_max: DeviceBuf, scratch: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, margin: f32, cap: usize, stream: Stream) -> Result<()> {
        const PARTS: u32 = 16;
        let pbytes = rows * (PARTS as usize) * 4;
        let (mut pv, mut pi, mut xx, mut nn) = (self.dev_ptr(scratch.slice(0, pbytes))?, self.dev_ptr(scratch.slice(pbytes, pbytes))?, self.dev_ptr(x)?, n as u32);
        let mut args1 = [arg(&mut pv), arg(&mut pi), arg(&mut xx), arg(&mut nn)];
        self.launch(self.kernels.argmax_rows_part, (PARTS, rows as u32, 1), 256, &mut args1, stream, "argmax_rows_part")?;
        let (mut rm, mut cnt, mut pv2, mut np) = (self.dev_ptr(row_max)?, self.dev_ptr(counts)?, pv, PARTS);
        let mut args2 = [arg(&mut rm), arg(&mut cnt), arg(&mut pv2), arg(&mut np)];
        self.launch(self.kernels.argmax_rows_reduce_max, (rows as u32, 1, 1), 32, &mut args2, stream, "argmax_rows_reduce_max")?;
        let (mut oi, mut ov, mut cnt2, mut rm2, mut xx2, mut nn2, mut mg, mut cp) = (self.dev_ptr(out_idx)?, self.dev_ptr(out_val)?, cnt, rm, xx, n as u32, margin, cap as u32);
        let mut args3 = [arg(&mut oi), arg(&mut ov), arg(&mut cnt2), arg(&mut rm2), arg(&mut xx2), arg(&mut nn2), arg(&mut mg), arg(&mut cp)];
        self.launch(self.kernels.logits_filter_rows, ((n as u32).div_ceil(1024), rows as u32, 1), 256, &mut args3, stream, "logits_filter_rows")
    }

    // ---- Qwen4-35B-A3B (`qwen4_moe`) ops ----

    fn qwen4_rmsnorm_1plus(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        rows: usize,
        groups: usize,
        group_size: usize,
        weight_per_group: bool,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || groups == 0 {
            return Ok(());
        }
        let (mut po, mut px, mut pw) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(weight)?);
        let (mut r, mut g, mut gs, mut wpg, mut ep) = (
            rows as u32,
            groups as u32,
            group_size as u32,
            if weight_per_group { 1u32 } else { 0u32 },
            eps,
        );
        let block = if group_size <= 256 { 64u32 } else { 256u32 };
        let mut args = [arg(&mut po), arg(&mut px), arg(&mut pw), arg(&mut r), arg(&mut g), arg(&mut gs), arg(&mut wpg), arg(&mut ep)];
        self.launch(self.kernels.qwen4_rmsnorm_1plus_f32, (g, r, 1), block, &mut args, stream, "qwen4_rmsnorm_1plus_f32")
    }

    fn qwen4_repeat_hc(
        &self,
        out: DeviceBuf,
        emb: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pe) = (self.dev_ptr(out)?, self.dev_ptr(emb)?);
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [arg(&mut po), arg(&mut pe), arg(&mut r), arg(&mut c), arg(&mut h)];
        self.launch(self.kernels.qwen4_repeat_hc_f32, ((h >> 2).div_ceil(256), r, 1), 256, &mut args, stream, "qwen4_repeat_hc_f32")
    }

    fn qwen4_scale_silu(&self, x: DeviceBuf, scale: f32, n: usize, stream: Stream) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (mut px, mut sc, mut nn) = (self.dev_ptr(x)?, scale, n as u32);
        let mut args = [arg(&mut px), arg(&mut sc), arg(&mut nn)];
        self.launch(self.kernels.qwen4_scale_silu_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "qwen4_scale_silu_f32")
    }

    fn qwen4_hc_mix_reduce(
        &self,
        out: DeviceBuf,
        w_up: DeviceBuf,
        h_norm: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pwu, mut phn) = (self.dev_ptr(out)?, self.dev_ptr(w_up)?, self.dev_ptr(h_norm)?);
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [arg(&mut po), arg(&mut pwu), arg(&mut phn), arg(&mut r), arg(&mut c), arg(&mut h)];
        self.launch(self.kernels.qwen4_hc_mix_reduce_f32, ((h >> 2).div_ceil(256), r, 1), 256, &mut args, stream, "qwen4_hc_mix_reduce_f32")
    }

    fn qwen4_hc_inject(
        &self,
        hyper: DeviceBuf,
        y: DeviceBuf,
        inj_raw: DeviceBuf,
        next_norm: Option<(DeviceBuf, DeviceBuf, f32)>,
        shared_add: Option<(DeviceBuf, DeviceBuf)>,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut ph, mut py, mut pi) = (self.dev_ptr(hyper)?, self.dev_ptr(y)?, self.dev_ptr(inj_raw)?);
        let (mut pno, mut pnw, mut ep) = match next_norm {
            Some((no, nw, eps)) => (self.dev_ptr(no)?, self.dev_ptr(nw)?, eps),
            None => (0u64, 0u64, 1e-6f32),
        };
        let (mut psho, mut pshg) = match shared_add {
            Some((so, sg)) => (self.dev_ptr(so)?, self.dev_ptr(sg)?),
            None => (0u64, 0u64),
        };
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [
            arg(&mut ph),
            arg(&mut py),
            arg(&mut pi),
            arg(&mut pno),
            arg(&mut pnw),
            arg(&mut psho),
            arg(&mut pshg),
            arg(&mut r),
            arg(&mut c),
            arg(&mut h),
            arg(&mut ep),
        ];
        self.launch(self.kernels.qwen4_hc_inject_f32, (c, r, 1), 256, &mut args, stream, "qwen4_hc_inject_f32")
    }

    fn qwen4_ple_gate(
        &self,
        gv_out: DeviceBuf,
        key_normed: DeviceBuf,
        query_normed: DeviceBuf,
        value: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pgv, mut pk, mut pq, mut pv) = (
            self.dev_ptr(gv_out)?,
            self.dev_ptr(key_normed)?,
            self.dev_ptr(query_normed)?,
            self.dev_ptr(value)?,
        );
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [arg(&mut pgv), arg(&mut pk), arg(&mut pq), arg(&mut pv), arg(&mut r), arg(&mut c), arg(&mut h)];
        self.launch(self.kernels.qwen4_ple_gate_f32, (c, r, 1), 256, &mut args, stream, "qwen4_ple_gate_f32")
    }

    fn qwen4_ple_conv_add(
        &self,
        hyper: DeviceBuf,
        state: DeviceBuf,
        gv: DeviceBuf,
        gv_norm: DeviceBuf,
        weight: DeviceBuf,
        hist: Option<DeviceBuf>,
        dim: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut ph, mut pst, mut pgv, mut pgvn, mut pw, mut phist) = (
            self.dev_ptr(hyper)?,
            self.dev_ptr(state)?,
            self.dev_ptr(gv)?,
            self.dev_ptr(gv_norm)?,
            self.dev_ptr(weight)?,
            self.opt_dev_ptr(hist)?,
        );
        let (mut d, mut r) = (dim as u32, rows as u32);
        let mut args = [arg(&mut ph), arg(&mut pst), arg(&mut pgv), arg(&mut pgvn), arg(&mut pw), arg(&mut phist), arg(&mut d), arg(&mut r)];
        self.launch(self.kernels.qwen4_ple_conv_add_f32, (d.div_ceil(256), 1, 1), 256, &mut args, stream, "qwen4_ple_conv_add_f32")
    }

    fn qwen4_gdn_conv1d_silu(
        &self,
        out: DeviceBuf,
        state: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        hist: Option<DeviceBuf>,
        dim: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pst, mut px, mut pw, mut phist) = (
            self.dev_ptr(out)?,
            self.dev_ptr(state)?,
            self.dev_ptr(x)?,
            self.dev_ptr(weight)?,
            self.opt_dev_ptr(hist)?,
        );
        let (mut d, mut r) = (dim as u32, rows as u32);
        if po != px
            && rows >= 128
            && hist.is_none()
            && self.kernels.qwen4_gdn_conv1d_silu_prefill_f32.is_some()
        {
            let mut pargs = [arg(&mut po), arg(&mut pst), arg(&mut px), arg(&mut pw), arg(&mut d), arg(&mut r)];
            self.launch(
                self.kernels.qwen4_gdn_conv1d_silu_prefill_f32,
                (d.div_ceil(256), r.div_ceil(64), 1),
                256,
                &mut pargs,
                stream,
                "qwen4_gdn_conv1d_silu_prefill_f32",
            )?;
            let tail_elems = 3 * dim;
            let tail_off = (rows - 3) * dim * 4;
            return self.vec_copy(state, x.slice(tail_off, tail_elems * 4), tail_elems, stream);
        }
        let mut args = [arg(&mut po), arg(&mut pst), arg(&mut px), arg(&mut pw), arg(&mut phist), arg(&mut d), arg(&mut r)];
        self.launch(self.kernels.qwen4_gdn_conv1d_silu_f32, (d.div_ceil(256), 1, 1), 256, &mut args, stream, "qwen4_gdn_conv1d_silu_f32")
    }

    fn qwen4_gdn_gate(
        &self,
        beta_out: DeviceBuf,
        g_out: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        num_v_heads: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pb, mut pg, mut pa, mut pbr, mut pal, mut pdt) = (
            self.dev_ptr(beta_out)?,
            self.dev_ptr(g_out)?,
            self.dev_ptr(a_raw)?,
            self.dev_ptr(b_raw)?,
            self.dev_ptr(a_log)?,
            self.dev_ptr(dt_bias)?,
        );
        let (mut nv, mut r) = (num_v_heads as u32, rows as u32);
        let mut args = [arg(&mut pb), arg(&mut pg), arg(&mut pa), arg(&mut pbr), arg(&mut pal), arg(&mut pdt), arg(&mut nv), arg(&mut r)];
        self.launch(self.kernels.qwen4_gdn_gate_f32, ((nv * r).div_ceil(256), 1, 1), 256, &mut args, stream, "qwen4_gdn_gate_f32")
    }

    fn qwen4_gdn_recurrent(
        &self,
        out: DeviceBuf,
        state_out: DeviceBuf,
        state_in: DeviceBuf,
        qkv_conv: DeviceBuf,
        beta: DeviceBuf,
        g: DeviceBuf,
        num_k_heads: usize,
        num_v_heads: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pso, mut psi, mut pqkv, mut pb, mut pg) = (
            self.dev_ptr(out)?,
            self.dev_ptr(state_out)?,
            self.dev_ptr(state_in)?,
            self.dev_ptr(qkv_conv)?,
            self.dev_ptr(beta)?,
            self.dev_ptr(g)?,
        );
        let (mut nk, mut nv, mut r) = (num_k_heads as u32, num_v_heads as u32, rows as u32);
        if rows >= 64
            && self.kernels.qwen4_gdn_chunk_wy_f32.is_some()
            && self.kernels.qwen4_gdn_chunk_recur_f32.is_some()
            && env_cached("SMALLTIDE_GDN_SCALAR").is_none()
        {
            // WY-chunked Tensor Core GDN (BT = 32): 32x fewer sequential steps!
            let w_bytes = rows * num_v_heads * 128 * 4;
            let u_bytes = rows * num_v_heads * 128 * 4;
            let qn_bytes = rows * num_k_heads * 128 * 4;
            let kn_bytes = rows * num_k_heads * 128 * 4;
            let gc_bytes = rows * num_v_heads * 4;
            let total_need = w_bytes + u_bytes + qn_bytes + kn_bytes + gc_bytes;
            let sc_buf = {
                let mut g_lock = self.gdn_wy_scratch.lock().unwrap();
                if g_lock.map_or(true, |buf| buf.size_bytes < total_need) {
                    if let Some(old) = g_lock.take() {
                        self.sync_stream(stream)?;
                        self.free_device(old)?;
                    }
                    *g_lock = Some(self.alloc_device(total_need)?);
                }
                g_lock.unwrap()
            };
            let base = self.dev_ptr(sc_buf)?;
            let mut pw = base;
            let mut pu = pw + w_bytes as u64;
            let mut pqn = pu + u_bytes as u64;
            let mut pkn = pqn + qn_bytes as u64;
            let mut pgc = pkn + kn_bytes as u64;
            let n_chunks = (rows as u32).div_ceil(32);
            let mut wy_args = [
                arg(&mut pw), arg(&mut pu), arg(&mut pqn), arg(&mut pkn), arg(&mut pgc),
                arg(&mut pqkv), arg(&mut pb), arg(&mut pg),
                arg(&mut nk), arg(&mut nv), arg(&mut r),
            ];
            self.launch(self.kernels.qwen4_gdn_chunk_wy_f32, (nv, n_chunks, 1), 128, &mut wy_args, stream, "qwen4_gdn_chunk_wy_f32")?;
            let mut rec_args = [
                arg(&mut po), arg(&mut pso), arg(&mut psi),
                arg(&mut pw), arg(&mut pu), arg(&mut pqn), arg(&mut pkn), arg(&mut pgc),
                arg(&mut nk), arg(&mut nv), arg(&mut r),
            ];
            return self.launch(self.kernels.qwen4_gdn_chunk_recur_f32, (nv, 16, 1), 128, &mut rec_args, stream, "qwen4_gdn_chunk_recur_f32");
        }
        let mut args = [arg(&mut po), arg(&mut pso), arg(&mut psi), arg(&mut pqkv), arg(&mut pb), arg(&mut pg), arg(&mut nk), arg(&mut nv), arg(&mut r)];
        self.launch(self.kernels.qwen4_gdn_recurrent_f32, (nv, 8, 1), 128, &mut args, stream, "qwen4_gdn_recurrent_f32")
    }

    fn qwen4_rmsnorm_gated(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        z: DeviceBuf,
        weight: DeviceBuf,
        num_v_heads: usize,
        rows: usize,
        eps: f32,
        use_silu: bool,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut px, mut pz, mut pw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(x)?,
            self.dev_ptr(z)?,
            self.dev_ptr(weight)?,
        );
        let (mut nv, mut r, mut ep, mut us) = (num_v_heads as u32, rows as u32, eps, if use_silu { 1u32 } else { 0u32 });
        let mut args = [arg(&mut po), arg(&mut px), arg(&mut pz), arg(&mut pw), arg(&mut nv), arg(&mut r), arg(&mut ep), arg(&mut us)];
        self.launch(self.kernels.qwen4_rmsnorm_gated_f32, (nv, r, 1), 32, &mut args, stream, "qwen4_rmsnorm_gated_f32")
    }

    fn qwen4_qsa_prep(
        &self,
        q_out: DeviceBuf,
        gate_out: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        qg_in: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        q_norm_w: DeviceBuf,
        k_norm_w: DeviceBuf,
        page_table: DeviceBuf,
        n_q_heads: usize,
        n_kv_heads: usize,
        pos0: usize,
        rows: usize,
        rope_theta: f32,
        eps: f32,
        pos_thw: Option<DeviceBuf>,
        rope_delta: i32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pq, mut pg, mut pkc, mut pks, mut pvc, mut pvs) = (
            self.dev_ptr(q_out)?,
            self.dev_ptr(gate_out)?,
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?,
            self.dev_ptr(v_scales)?,
        );
        let (mut pqg, mut pki, mut pvi, mut pqnw, mut pknw, mut ppt) = (
            self.dev_ptr(qg_in)?,
            self.dev_ptr(k_in)?,
            self.dev_ptr(v_in)?,
            self.dev_ptr(q_norm_w)?,
            self.dev_ptr(k_norm_w)?,
            self.dev_ptr(page_table)?,
        );
        let (mut nq, mut nkv, mut p0, mut r, mut l2t, mut ep) = (
            n_q_heads as u32,
            n_kv_heads as u32,
            pos0 as u32,
            rows as u32,
            rope_theta.log2(),
            eps,
        );
        let mut pthw = self.opt_dev_ptr(pos_thw)?;
        let mut rdelta = rope_delta;
        let mut args = [
            arg(&mut pq), arg(&mut pg), arg(&mut pkc), arg(&mut pks), arg(&mut pvc), arg(&mut pvs),
            arg(&mut pqg), arg(&mut pki), arg(&mut pvi), arg(&mut pqnw), arg(&mut pknw), arg(&mut ppt),
            arg(&mut nq), arg(&mut nkv), arg(&mut p0), arg(&mut r), arg(&mut l2t), arg(&mut ep),
            arg(&mut pthw), arg(&mut rdelta),
        ];
        self.launch(self.kernels.qwen4_qsa_prep_f32, (nq + nkv, r, 1), 64, &mut args, stream, "qwen4_qsa_prep_f32")
    }

    fn qwen4_qsa_indexer(
        &self,
        iq_scratch: DeviceBuf,
        scores_scratch: DeviceBuf,
        topk_groups_out: DeviceBuf,
        ik_comp: DeviceBuf,
        ik_tail: DeviceBuf,
        index_qk: DeviceBuf,
        q_ln_w: DeviceBuf,
        k_ln_w: DeviceBuf,
        pos0: usize,
        rows: usize,
        score_stride: usize,
        budget_groups: usize,
        rope_theta: f32,
        eps: f32,
        pos_thw: Option<DeviceBuf>,
        rope_delta: i32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut piq, mut psc, mut ptg, mut pikc, mut pikt, mut pqk, mut pqw, mut pkw) = (
            self.dev_ptr(iq_scratch)?,
            self.dev_ptr(scores_scratch)?,
            self.dev_ptr(topk_groups_out)?,
            self.dev_ptr(ik_comp)?,
            self.dev_ptr(ik_tail)?,
            self.dev_ptr(index_qk)?,
            self.dev_ptr(q_ln_w)?,
            self.dev_ptr(k_ln_w)?,
        );
        let (mut p0, mut r, mut ss, mut bg, mut l2t, mut ep) = (
            pos0 as u32,
            rows as u32,
            score_stride as u32,
            budget_groups as u32,
            rope_theta.log2(),
            eps,
        );
        let mut pthw = self.opt_dev_ptr(pos_thw)?;
        let mut rdelta = rope_delta;
        // 1. Always update compressed key pool (`ik_tail` -> `ik_comp`) so future long context has exact keys.
        let mut ak = [arg(&mut pikc), arg(&mut pikt), arg(&mut pqk), arg(&mut pkw), arg(&mut p0), arg(&mut r), arg(&mut l2t), arg(&mut ep), arg(&mut pthw), arg(&mut rdelta)];
        self.launch(self.kernels.qwen4_qsa_indexer_k_f32, (1, 1, 1), 32, &mut ak, stream, "qwen4_qsa_indexer_k_f32")?;

        // 2. Skip Q prep / scoring / top-k completely when max complete_groups <= budget_groups (dense attention!).
        let max_complete_groups = (pos0 + rows) / 4;
        if max_complete_groups <= budget_groups {
            return Ok(());
        }
        let mut aq = [arg(&mut piq), arg(&mut pqk), arg(&mut pqw), arg(&mut p0), arg(&mut r), arg(&mut l2t), arg(&mut ep), arg(&mut pthw), arg(&mut rdelta)];
        self.launch(self.kernels.qwen4_qsa_indexer_q_f32, (4, r, 1), 32, &mut aq, stream, "qwen4_qsa_indexer_q_f32")?;
        let mut asc = [arg(&mut psc), arg(&mut piq), arg(&mut pikc), arg(&mut p0), arg(&mut r), arg(&mut ss)];
        self.launch(self.kernels.qwen4_qsa_indexer_score_f32, ((max_complete_groups as u32).div_ceil(8), r, 1), 256, &mut asc, stream, "qwen4_qsa_indexer_score_f32")?;
        let mut atk = [arg(&mut ptg), arg(&mut psc), arg(&mut p0), arg(&mut r), arg(&mut ss), arg(&mut bg)];
        self.launch(self.kernels.qwen4_qsa_topk_groups_f32, (r, 1, 1), 256, &mut atk, stream, "qwen4_qsa_topk_groups_f32")
    }

    fn qwen4_qsa_attn(
        &self,
        out: DeviceBuf,
        part_o: DeviceBuf,
        part_m: DeviceBuf,
        part_l: DeviceBuf,
        q: DeviceBuf,
        gate: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        page_table: DeviceBuf,
        topk_groups: Option<DeviceBuf>,
        n_q_heads: usize,
        n_kv_heads: usize,
        pos0: usize,
        rows: usize,
        budget_groups: usize,
        num_splits: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let ns = num_splits.max(1) as u32;
        let (mut pout, mut ppo, mut ppm, mut ppl, mut pq, mut pg) = (
            self.dev_ptr(out)?,
            self.dev_ptr(part_o)?,
            self.dev_ptr(part_m)?,
            self.dev_ptr(part_l)?,
            self.dev_ptr(q)?,
            self.dev_ptr(gate)?,
        );
        let (mut pkc, mut pks, mut pvc, mut pvs, mut ppt, mut ptg) = (
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?,
            self.dev_ptr(v_scales)?,
            self.dev_ptr(page_table)?,
            self.opt_dev_ptr(topk_groups)?,
        );
        let (mut nq, mut nkv, mut p0, mut r, mut bg, mut nsp) = (
            n_q_heads as u32,
            n_kv_heads as u32,
            pos0 as u32,
            rows as u32,
            budget_groups as u32,
            ns,
        );
        if rows >= 16
            && ns == 1
            && n_q_heads == 16
            && n_kv_heads == 2
            && self.kernels.qwen4_qsa_attn_prefill_wmma.is_some()
            && env_cached("SMALLTIDE_QSA_SCALAR").is_none()
        {
            let mut wargs = [
                arg(&mut pout), arg(&mut pq), arg(&mut pg),
                arg(&mut pkc), arg(&mut pks), arg(&mut pvc), arg(&mut pvs),
                arg(&mut ppt), arg(&mut ptg),
                arg(&mut nq), arg(&mut nkv), arg(&mut p0), arg(&mut r), arg(&mut bg),
            ];
            return self.launch(
                self.kernels.qwen4_qsa_attn_prefill_wmma,
                (nkv, r, 1),
                128,
                &mut wargs,
                stream,
                "qwen4_qsa_attn_prefill_wmma",
            );
        }
        let mut args = [
            arg(&mut pout), arg(&mut ppo), arg(&mut ppm), arg(&mut ppl), arg(&mut pq), arg(&mut pg),
            arg(&mut pkc), arg(&mut pks), arg(&mut pvc), arg(&mut pvs), arg(&mut ppt), arg(&mut ptg),
            arg(&mut nq), arg(&mut nkv), arg(&mut p0), arg(&mut r), arg(&mut bg), arg(&mut nsp),
        ];
        self.launch(self.kernels.qwen4_qsa_attn_split_f32, (nq.div_ceil(4), r, nsp), 128, &mut args, stream, "qwen4_qsa_attn_split_f32")?;
        if nsp > 1 {
            let mut rargs = [arg(&mut pout), arg(&mut ppo), arg(&mut ppm), arg(&mut ppl), arg(&mut pg), arg(&mut nq), arg(&mut r), arg(&mut nsp)];
            self.launch(self.kernels.qwen4_qsa_attn_reduce_f32, (nq, r, 1), 64, &mut rargs, stream, "qwen4_qsa_attn_reduce_f32")?;
        }
        Ok(())
    }

    fn qwen4_qsa_attn_probs(
        &self,
        probs: DeviceBuf,
        q: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        page_table: DeviceBuf,
        topk_groups: Option<DeviceBuf>,
        n_q_heads: usize,
        n_kv_heads: usize,
        pos0: usize,
        rows: usize,
        budget_groups: usize,
        n_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || n_cols == 0 {
            return Ok(());
        }
        let (mut pp, mut pq, mut pkc, mut pks, mut ppt, mut ptg) = (
            self.dev_ptr(probs)?,
            self.dev_ptr(q)?,
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(page_table)?,
            self.opt_dev_ptr(topk_groups)?,
        );
        let (mut nq, mut nkv, mut p0, mut r, mut bg, mut nc) = (
            n_q_heads as u32,
            n_kv_heads as u32,
            pos0 as u32,
            rows as u32,
            budget_groups as u32,
            n_cols as u32,
        );
        let mut args = [
            arg(&mut pp), arg(&mut pq), arg(&mut pkc), arg(&mut pks), arg(&mut ppt), arg(&mut ptg),
            arg(&mut nq), arg(&mut nkv), arg(&mut p0), arg(&mut r), arg(&mut bg), arg(&mut nc),
        ];
        self.launch(self.kernels.qwen4_qsa_attn_probs_f32, (nq, r, 1), 32, &mut args, stream, "qwen4_qsa_attn_probs_f32")
    }

    fn qwen4_qsa_query_vjp(
        &self,
        dq: DeviceBuf,
        u: DeviceBuf,
        q: DeviceBuf,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        page_table: DeviceBuf,
        topk_groups: Option<DeviceBuf>,
        n_q_heads: usize,
        n_kv_heads: usize,
        pos0: usize,
        rows: usize,
        budget_groups: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pd, mut pu, mut pq, mut pkc, mut pks, mut pvc, mut pvs, mut ppt, mut ptg) = (
            self.dev_ptr(dq)?,
            self.dev_ptr(u)?,
            self.dev_ptr(q)?,
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?,
            self.dev_ptr(v_scales)?,
            self.dev_ptr(page_table)?,
            self.opt_dev_ptr(topk_groups)?,
        );
        let (mut nq, mut nkv, mut p0, mut r, mut bg) =
            (n_q_heads as u32, n_kv_heads as u32, pos0 as u32, rows as u32, budget_groups as u32);
        let mut args = [
            arg(&mut pd), arg(&mut pu), arg(&mut pq), arg(&mut pkc), arg(&mut pks), arg(&mut pvc), arg(&mut pvs),
            arg(&mut ppt), arg(&mut ptg), arg(&mut nq), arg(&mut nkv), arg(&mut p0), arg(&mut r), arg(&mut bg),
        ];
        self.launch(self.kernels.qwen4_qsa_query_vjp_f32, (nq, r, 1), 32, &mut args, stream, "qwen4_qsa_query_vjp_f32")
    }

    fn qwen4_router_softmax_topk8(
        &self,
        route: DeviceBuf,
        logits: DeviceBuf,
        num_experts: usize,
        rows: usize,
        row_stride_words: usize,
        norm_topk_prob: bool,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pr, mut pl) = (self.dev_ptr(route)?, self.dev_ptr(logits)?);
        let (mut ne, mut nr, mut rsw, mut ntp) = (
            num_experts as u32,
            rows as u32,
            row_stride_words as u32,
            if norm_topk_prob { 1u32 } else { 0u32 },
        );
        let mut args = [arg(&mut pr), arg(&mut pl), arg(&mut ne), arg(&mut nr), arg(&mut rsw), arg(&mut ntp)];
        self.launch(self.kernels.qwen4_router_softmax_topk8_f32, (nr, 1, 1), 256, &mut args, stream, "qwen4_router_softmax_topk8_f32")
    }

    fn qwen4_moe_rows_grouped_256(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        x: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        mp: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 64 {
            return Err(SmallTideError::Backend { backend: "cuda", message: format!("qwen4_moe_rows_grouped_256: {rows} rows") });
        }
        let (mut w, mut pr, mut rt, mut stb, mut nr) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            self.dev_ptr(slot_table)?,
            rows as u32,
        );
        let (mut xo, mut xi, mut nn) = (self.dev_ptr(xscratch)?, self.dev_ptr(x)?, (rows * mp.hidden_size) as u32);
        let mut gargs = [arg(&mut w), arg(&mut pr), arg(&mut rt), arg(&mut stb), arg(&mut nr), arg(&mut xo), arg(&mut xi), arg(&mut nn)];
        self.launch(self.kernels.qwen4_moe_group_rows_256, (1, 1, 1), 256, &mut gargs, stream, "qwen4_moe_group_rows_256")?;
        let n_work = if rows <= 16 { (rows * 8) as u32 } else { 256u32 };
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 0.0f32, 0.0f32);
        let mut args = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(64), 1), 128, &mut args, stream, "moe_w13_grouped_wmma2")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
        let mut args2 = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(64), 1), 128, &mut args2, stream, "moe_w2_grouped_wmma2")
    }

    fn qwen4_shared_gate_add(
        &self,
        out: DeviceBuf,
        routed: DeviceBuf,
        shared: DeviceBuf,
        gate_scalar: DeviceBuf,
        rows: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pr, mut ps, mut pg) = (
            self.dev_ptr(out)?,
            self.dev_ptr(routed)?,
            self.dev_ptr(shared)?,
            self.dev_ptr(gate_scalar)?,
        );
        let (mut r, mut h) = (rows as u32, hidden as u32);
        let mut args = [arg(&mut po), arg(&mut pr), arg(&mut ps), arg(&mut pg), arg(&mut r), arg(&mut h)];
        self.launch(self.kernels.qwen4_shared_gate_add_f32, ((h >> 2).div_ceil(256), r, 1), 256, &mut args, stream, "qwen4_shared_gate_add_f32")
    }

    fn set_small_rows_split_warps(&self, warps: u32) {
        CudaBackend::set_small_rows_split_warps(self, warps);
    }

    fn tag_auto_graph(&self, stream: Stream, tag: u64) {
        CudaBackend::tag_auto_graph(self, stream, tag);
    }

    fn auto_graph_fork(&self, stream: Stream) {
        CudaBackend::auto_graph_fork(self, stream);
    }

    fn auto_graph_branch(&self, stream: Stream) {
        CudaBackend::auto_graph_branch(self, stream);
    }

    fn auto_graph_join(&self, stream: Stream) {
        CudaBackend::auto_graph_join(self, stream);
    }

    fn qwen4_moe_group_prefill_256(
        &self,
        desc: DeviceBuf,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        rows: usize,
        item_pairs: usize,
        pairs_off_bytes: usize,
        max_work: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pd, mut pr, mut ps) = (self.dev_ptr(desc)?, self.dev_ptr(route)?, self.dev_ptr(slot_table)?);
        let (mut r, mut ip, mut po, mut mw) = (rows as u32, item_pairs as u32, (pairs_off_bytes / 4) as u32, max_work as u32);
        let mut args = [arg(&mut pd), arg(&mut pr), arg(&mut ps), arg(&mut r), arg(&mut ip), arg(&mut po), arg(&mut mw)];
        self.launch(self.kernels.qwen4_moe_group_prefill_256, (1, 1, 1), 256, &mut args, stream, "qwen4_moe_group_prefill_256")
    }

    fn qwen4_hc_up_mix_reduce_fp8(
        &self,
        x_mixed: DeviceBuf,
        x16_out: Option<DeviceBuf>,
        hc_down: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        h_norm: DeviceBuf,
        rows: usize,
        hc_count: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pxm, mut px16, mut phd, mut pw, mut psc, mut phn) = (
            self.dev_ptr(x_mixed)?,
            self.opt_dev_ptr(x16_out)?,
            self.dev_ptr(hc_down)?,
            self.dev_ptr(w_fp8)?,
            self.dev_ptr(row_scales)?,
            self.dev_ptr(h_norm)?,
        );
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [arg(&mut pxm), arg(&mut px16), arg(&mut phd), arg(&mut pw), arg(&mut psc), arg(&mut phn), arg(&mut r), arg(&mut c), arg(&mut h)];
        let (gx, blk) = if rows >= 2 && rows <= 8 && hc_count == 4 {
            (h.div_ceil(8), 128u32)
        } else {
            (h.div_ceil(4), 64u32)
        };
        self.launch(self.kernels.qwen4_hc_up_mix_reduce_fp8_f32, (gx, 1, 1), blk, &mut args, stream, "qwen4_hc_up_mix_reduce_fp8_f32")
    }

    fn qwen4_hc_down_inj_fp8(
        &self,
        y_down: DeviceBuf,
        y_inj: DeviceBuf,
        x: DeviceBuf,
        w_down: DeviceBuf,
        sc_down: DeviceBuf,
        w_inj: DeviceBuf,
        sc_inj: DeviceBuf,
        rows: usize,
        n_down: usize,
        n_inj: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pyd, mut pyi, mut px, mut pwd, mut psd, mut pwi, mut psi) = (
            self.dev_ptr(y_down)?,
            self.dev_ptr(y_inj)?,
            self.dev_ptr(x)?,
            self.dev_ptr(w_down)?,
            self.dev_ptr(sc_down)?,
            self.dev_ptr(w_inj)?,
            self.dev_ptr(sc_inj)?,
        );
        let (mut r, mut nd, mut ni, mut k) = (rows as u32, n_down as u32, n_inj as u32, k_cols as u32);
        let mut args = [
            arg(&mut pyd), arg(&mut pyi), arg(&mut px),
            arg(&mut pwd), arg(&mut psd), arg(&mut pwi), arg(&mut psi),
            arg(&mut r), arg(&mut nd), arg(&mut ni), arg(&mut k),
        ];
        let gy_cfg = env_cached("SMALLTIDE_HC_DOWN_GY")
            .and_then(|v| v.trim().parse::<u32>().ok());
        if gy_cfg != Some(0)
            && rows >= 4
            && rows <= 8
            && k_cols % 64 == 0
            && n_down % 8 == 0
            && n_inj % 8 == 0
        {
            let kw = (k / 64).clamp(1, 16);
            // Split rows across gridDim.y (default rows.div_ceil(2): 2..4x more SMs active, zero extra x L2 reads!)
            let gy = gy_cfg.unwrap_or_else(|| (r + 1) / 2).clamp(1, r);
            return self.launch(
                self.kernels.qwen4_hc_down_inj_fp8_f32,
                ((nd + ni) / 8, gy, 1),
                kw * 32,
                &mut args,
                stream,
                "qwen4_hc_down_inj_fp8_f32",
            );
        }
        // rows 1..3 (or fallback): 1 output row per block (272 blocks, 256 threads).
        self.launch(self.kernels.qwen4_hc_down_inj_fp8_f32, (nd + ni, 1, 1), 256, &mut args, stream, "qwen4_hc_down_inj_fp8_f32")
    }

    fn gemm_fp8_multi_rows(
        &self,
        x: DeviceBuf,
        outs: &[(DeviceBuf, DeviceBuf, DeviceBuf, usize)],
        rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || outs.is_empty() {
            return Ok(());
        }
        if rows > 16
            && k_cols % 32 == 0
            && env_cached("SMALLTIDE_GEMM_NO_X16").is_none()
            && env_cached("SMALLTIDE_GEMM_SCALAR").is_none()
        {
            let fp8_e4m3_hw = self.summary.cc_major >= 9
                || (self.summary.cc_major == 8 && self.summary.cc_minor >= 9);
            let e4m3_ok = rows > 64
                && k_cols % 32 == 0
                && fp8_e4m3_hw
                && self.kernels.f32_to_fp8_rows.is_some()
                && self.kernels.gemm_fp8_e4m3_staged.is_some()
                && env_cached("SMALLTIDE_GEMM_STAGED").map_or(true, |v| v.trim() != "0")
                && env_cached("SMALLTIDE_GEMM_FP8_E4M3").map_or(true, |v| v.trim() != "0")
                && outs.iter().all(|&(_, _, _, n_rows)| n_rows >= 16);
            if e4m3_ok {
                let x8_bytes = (rows * k_cols).next_multiple_of(256);
                let need = x8_bytes + rows * 4;
                let scratch = {
                    let mut g = self.gemm_x16.lock().unwrap();
                    if g.map_or(true, |buf| buf.size_bytes < need) {
                        if let Some(old) = g.take() {
                            self.sync_stream(stream)?;
                            self.free_device(old)?;
                        }
                        *g = Some(self.alloc_device(need)?);
                    }
                    g.unwrap()
                };
                let (mut m, mut k) = (rows as u32, k_cols as u32);
                let mut px8 = self.dev_ptr(scratch)?;
                let mut pxsc = px8 + x8_bytes as u64;
                let mut bx = self.dev_ptr(x)?;
                let mut qargs = [arg(&mut px8), arg(&mut pxsc), arg(&mut bx), arg(&mut m), arg(&mut k)];
                self.launch(self.kernels.f32_to_fp8_rows, (m, 1, 1), 256, &mut qargs, stream, "f32_to_fp8_rows")?;
                let shared_max = (self.summary.max_shared_optin.max(0) as usize).min(GEMM_STAGED_SHARED_MAX);
                let sms = self.summary.sm_count.max(1) as usize;
                for &(y, w_fp8, row_scales, n_rows) in outs {
                    let (mut a, mut c, mut d) = (self.dev_ptr(y)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
                    let mut n = n_rows as u32;
                    let (mut tr, mut tn) = gemm_staged_tile(rows, n_rows, sms, shared_max / 256);
                    let shmem = (tr + tn) * 256;
                    let mut sargs = [arg(&mut a), arg(&mut px8), arg(&mut pxsc), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k), arg(&mut tr), arg(&mut tn)];
                    self.launch_shared(
                        self.kernels.gemm_fp8_e4m3_staged,
                        (n.div_ceil(tn), m.div_ceil(tr), 1),
                        512,
                        shmem,
                        &mut sargs,
                        stream,
                        "gemm_fp8_e4m3_staged",
                    )?;
                }
                return Ok(());
            }
            let need = rows * k_cols * 2;
            let x16 = {
                let mut g = self.gemm_x16.lock().unwrap();
                if g.map_or(true, |buf| buf.size_bytes < need) {
                    if let Some(old) = g.take() {
                        self.sync_stream(stream)?;
                        self.free_device(old)?;
                    }
                    *g = Some(self.alloc_device(need)?);
                }
                g.unwrap()
            };
            // Convert shared `x` -> FP16 ONCE for all projections in `outs`!
            self.f32_to_f16(x16, x, rows * k_cols, stream)?;
            let mut xh = self.dev_ptr(x16)?;
            let shared_max = (self.summary.max_shared_optin.max(0) as usize).min(GEMM_STAGED_SHARED_MAX);
            let sms = self.summary.sm_count.max(1) as usize;
            let staged_ok = rows > 64
                && self.kernels.gemm_fp8_staged.is_some()
                && env_cached("SMALLTIDE_GEMM_STAGED").map_or(true, |v| v.trim() != "0");
            let (mut m, mut k) = (rows as u32, k_cols as u32);
            for &(y, w_fp8, row_scales, n_rows) in outs {
                let (mut a, mut c, mut d) = (self.dev_ptr(y)?, self.dev_ptr(w_fp8)?, self.dev_ptr(row_scales)?);
                let mut n = n_rows as u32;
                if staged_ok && n_rows >= 16 {
                    let (mut tr, mut tn) = gemm_staged_tile(rows, n_rows, sms, shared_max / 256);
                    let shmem = 2 * (tr * 128 + tn * 64);
                    let mut sargs = [arg(&mut a), arg(&mut xh), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k), arg(&mut tr), arg(&mut tn)];
                    self.launch_shared(
                        self.kernels.gemm_fp8_staged,
                        (n.div_ceil(tn), m.div_ceil(tr), 1),
                        512,
                        shmem,
                        &mut sargs,
                        stream,
                        "gemm_fp8_staged",
                    )?;
                } else {
                    let mut args16 = [arg(&mut a), arg(&mut xh), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k)];
                    if rows <= 32 {
                        self.launch(self.kernels.gemm_fp8_rows_wmma_x16_m32, (n.div_ceil(32), 1, 1), 64, &mut args16, stream, "gemm_fp8_rows_wmma_x16_m32")?;
                    } else if rows <= 64 || n_rows <= 512 {
                        self.launch(self.kernels.gemm_fp8_rows_wmma_x16_m64, (n.div_ceil(32), m.div_ceil(64), 1), 64, &mut args16, stream, "gemm_fp8_rows_wmma_x16_m64")?;
                    } else {
                        self.launch(self.kernels.gemm_fp8_rows_wmma_x16, (n.div_ceil(64), m.div_ceil(64), 1), 64, &mut args16, stream, "gemm_fp8_rows_wmma_x16")?;
                    }
                }
            }
            return Ok(());
        }
        for &(y, w, sc, n) in outs {
            self.gemm_fp8_rows(y, x, w, sc, rows, n, k_cols, stream)?;
        }
        Ok(())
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
        skip_x16: bool,
        mp: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 16 || self.kernels.qwen4_router_topk8_group_256.is_none() {
            self.qwen4_router_softmax_topk8(route, router_logits, num_experts, rows, 16, norm_topk_prob, stream)?;
            return self.qwen4_moe_rows_grouped_256(mid, tmp, x, xscratch, route, slot_table, pool, desc, rows, mp, stream);
        }
        let (mut w, mut pr, mut rt, mut rl, mut stb) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(desc.slice(4096, desc.size_bytes - 4096))?,
            self.dev_ptr(route)?,
            self.dev_ptr(router_logits)?,
            self.dev_ptr(slot_table)?,
        );
        let (mut ne, mut nr, mut norm_flag) = (num_experts as u32, rows as u32, norm_topk_prob as u32);
        let (mut xo, mut xi, mut nn) = (
            self.dev_ptr(xscratch)?,
            self.dev_ptr(x)?,
            if skip_x16 { 0u32 } else { (rows * mp.hidden_size) as u32 },
        );
        let mut gargs = [
            arg(&mut w), arg(&mut pr), arg(&mut rt), arg(&mut rl), arg(&mut stb),
            arg(&mut ne), arg(&mut nr), arg(&mut norm_flag), arg(&mut xo), arg(&mut xi), arg(&mut nn),
        ];
        self.launch(self.kernels.qwen4_router_topk8_group_256, (1, 1, 1), 256, &mut gargs, stream, "qwen4_router_topk8_group_256")?;
        let n_work = (rows * 8) as u32;
        let (mut a, mut x16, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(xscratch)?, self.dev_ptr(pool)?, w, pr);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 0.0f32, 0.0f32);
        let mut args = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_grouped_wmma2, (n_work, (2 * i).div_ceil(64), 1), 128, &mut args, stream, "moe_w13_grouped_wmma2")?;
        let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, w, pr, 0u64);
        let mut args2 = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_grouped_wmma2, (n_work, h.div_ceil(64), 1), 128, &mut args2, stream, "moe_w2_grouped_wmma2")
    }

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
        if rows == 0 {
            return Ok(());
        }
        if self.kernels.qwen4_hc_inject_moe_f32.is_none() {
            self.moe_post_rows(scratch_block_out, moe_tmp, slot_table, route, rows, hidden, stream)?;
            return self.qwen4_hc_inject(hyper, scratch_block_out, inj_raw, next_norm, shared_add, rows, hc_count, hidden, stream);
        }
        let (mut ph, mut pmt, mut pst, mut prt, mut pi) = (
            self.dev_ptr(hyper)?,
            self.dev_ptr(moe_tmp)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(route)?,
            self.dev_ptr(inj_raw)?,
        );
        let (mut pno, mut pnw, mut ep) = match next_norm {
            Some((no, nw, eps)) => (self.dev_ptr(no)?, self.dev_ptr(nw)?, eps),
            None => (0u64, 0u64, 1e-6f32),
        };
        let (mut psho, mut pshg) = match shared_add {
            Some((so, sg)) => (self.dev_ptr(so)?, self.dev_ptr(sg)?),
            None => (0u64, 0u64),
        };
        let (mut r, mut c, mut h) = (rows as u32, hc_count as u32, hidden as u32);
        let mut args = [
            arg(&mut ph), arg(&mut pmt), arg(&mut pst), arg(&mut prt), arg(&mut pi),
            arg(&mut pno), arg(&mut pnw), arg(&mut psho), arg(&mut pshg),
            arg(&mut r), arg(&mut c), arg(&mut h), arg(&mut ep),
        ];
        self.launch(self.kernels.qwen4_hc_inject_moe_f32, (c, r, 1), 256, &mut args, stream, "qwen4_hc_inject_moe_f32")
    }

    fn vec_copy_batch(&self, items: &[(DeviceBuf, DeviceBuf, usize)], stream: Stream) -> Result<()> {
        if items.is_empty() {
            return Ok(());
        }
        if self.kernels.vec_copy_batch_f32.is_none() || items.len() == 1 {
            for &(dst, src, n) in items {
                self.vec_copy(dst, src, n, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ItemC {
            dst: CuDevicePtr,
            src: CuDevicePtr,
            n: u32,
            _pad: u32,
        }
        #[repr(C)]
        struct ArgsC {
            items: [ItemC; 48],
            count: u32,
        }
        let empty = ItemC { dst: 0, src: 0, n: 0, _pad: 0 };
        for chunk in items.chunks(48) {
            let mut a = ArgsC { items: [empty; 48], count: chunk.len() as u32 };
            for (i, &(dst, src, n)) in chunk.iter().enumerate() {
                a.items[i] = ItemC { dst: self.dev_ptr(dst)?, src: self.dev_ptr(src)?, n: n as u32, _pad: 0 };
            }
            let mut args = [arg(&mut a)];
            self.launch(self.kernels.vec_copy_batch_f32, (a.count, 1, 1), 256, &mut args, stream, "vec_copy_batch_f32")?;
        }
        Ok(())
    }

    fn qwen4_gdn_recurrent_rollback_batch(
        &self,
        scratch_out: DeviceBuf,
        layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)],
        num_k_heads: usize,
        num_v_heads: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if layers.is_empty() || rows == 0 {
            return Ok(());
        }
        if self.kernels.qwen4_gdn_recurrent_rollback_batch_f32.is_none() {
            for &(ssm, qkv, beta, g) in layers {
                self.qwen4_gdn_recurrent(scratch_out, ssm, ssm, qkv, beta, g, num_k_heads, num_v_heads, rows, stream)?;
            }
            return Ok(());
        }
        #[repr(C)]
        struct GdnArgsC {
            ssm: [CuDevicePtr; 32],
            qkv: [CuDevicePtr; 32],
            beta: [CuDevicePtr; 32],
            g: [CuDevicePtr; 32],
            n_layers: u32,
        }
        for chunk in layers.chunks(32) {
            let mut a = GdnArgsC { ssm: [0; 32], qkv: [0; 32], beta: [0; 32], g: [0; 32], n_layers: chunk.len() as u32 };
            for (i, &(ssm, qkv, beta, g)) in chunk.iter().enumerate() {
                a.ssm[i] = self.dev_ptr(ssm)?;
                a.qkv[i] = self.dev_ptr(qkv)?;
                a.beta[i] = self.dev_ptr(beta)?;
                a.g[i] = self.dev_ptr(g)?;
            }
            let (mut nk, mut nv, mut nr) = (num_k_heads as u32, num_v_heads as u32, rows as u32);
            let mut args = [arg(&mut a), arg(&mut nk), arg(&mut nv), arg(&mut nr)];
            self.launch(
                self.kernels.qwen4_gdn_recurrent_rollback_batch_f32,
                (nv, 8, a.n_layers),
                128,
                &mut args,
                stream,
                "qwen4_gdn_recurrent_rollback_batch_f32",
            )?;
        }
        Ok(())
    }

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
        if rows == 0 {
            return Ok(());
        }
        if rows <= 8
            && k_cols % 64 == 0
            && self.kernels.gemv_fp8_swiglu_xstream_kw.is_some()
            && env_cached("SMALLTIDE_SWIGLU_FUSE").map_or(true, |v| v.trim() != "0")
        {
            let (mut py, mut pg, mut pu, mut pw, mut psc) = (
                self.dev_ptr(y)?,
                self.dev_ptr(g)?,
                self.dev_ptr(u)?,
                self.dev_ptr(w_fp8)?,
                self.dev_ptr(row_scales)?,
            );
            let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
            let n_tiles8 = n.div_ceil(8);
            let want = if n_tiles8 <= 64 { 8u32 } else { 4u32 };
            let kw = want.min((k / 64).max(1));
            let k_chunk = k.min(512);
            let shared = (m * (k_chunk + 8) * 2).next_multiple_of(16);
            let mut args = [arg(&mut py), arg(&mut pg), arg(&mut pu), arg(&mut pw), arg(&mut psc), arg(&mut m), arg(&mut n), arg(&mut k)];
            return self.launch_shared(
                self.kernels.gemv_fp8_swiglu_xstream_kw,
                (n_tiles8, 1, 1),
                kw * 32,
                shared,
                &mut args,
                stream,
                "gemv_fp8_swiglu_xstream_kw",
            );
        }
        self.silu_mul(g, g, u, rows * k_cols, stream)?;
        if rows == 1 {
            self.gemv_fp8(y, g, w_fp8, row_scales, n_rows, k_cols, stream)
        } else if rows <= 8 {
            self.gemm_fp8_rows_decode(y, g, w_fp8, row_scales, rows, n_rows, k_cols, stream)
        } else {
            self.gemm_fp8_rows(y, g, w_fp8, row_scales, rows, n_rows, k_cols, stream)
        }
    }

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
        if rows == 0 {
            return Ok(());
        }
        if rows > 16 || self.kernels.qwen4_gdn_conv1d_silu_gate_f32.is_none() {
            self.qwen4_gdn_conv1d_silu(out, state, x, weight, hist, dim, rows, stream)?;
            return self.qwen4_gdn_gate(beta_out, g_out, a_raw, b_raw, a_log, dt_bias, num_v_heads, rows, stream);
        }
        let (mut po, mut ps, mut px, mut pw, mut ph) = (
            self.dev_ptr(out)?,
            self.dev_ptr(state)?,
            self.dev_ptr(x)?,
            self.dev_ptr(weight)?,
            self.opt_dev_ptr(hist)?,
        );
        let (mut pb, mut pg, mut pa, mut pbr, mut pal, mut pdt) = (
            self.dev_ptr(beta_out)?,
            self.dev_ptr(g_out)?,
            self.dev_ptr(a_raw)?,
            self.dev_ptr(b_raw)?,
            self.dev_ptr(a_log)?,
            self.dev_ptr(dt_bias)?,
        );
        let (mut d, mut nv, mut r) = (dim as u32, num_v_heads as u32, rows as u32);
        let mut args = [
            arg(&mut po), arg(&mut ps), arg(&mut px), arg(&mut pw), arg(&mut ph),
            arg(&mut pb), arg(&mut pg), arg(&mut pa), arg(&mut pbr), arg(&mut pal), arg(&mut pdt),
            arg(&mut d), arg(&mut nv), arg(&mut r),
        ];
        self.launch(
            self.kernels.qwen4_gdn_conv1d_silu_gate_f32,
            (d.div_ceil(256) + 1, 1, 1),
            256,
            &mut args,
            stream,
            "qwen4_gdn_conv1d_silu_gate_f32",
        )
    }

    fn tsuki_logits_logp_ent_top64(
        &self,
        logits: DeviceBuf,
        targets: DeviceBuf,
        out_logp: DeviceBuf,
        out_ent: Option<DeviceBuf>,
        out_top_ids: Option<DeviceBuf>,
        out_top_probs: Option<DeviceBuf>,
        out_top_logits: Option<DeviceBuf>,
        rows: usize,
        vocab: usize,
        need_top64: bool,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pl, mut pt, mut po) = (self.dev_ptr(logits)?, self.dev_ptr(targets)?, self.dev_ptr(out_logp)?);
        let (mut pe, mut pi, mut pp, mut ptl) = (
            self.opt_dev_ptr(out_ent)?,
            self.opt_dev_ptr(out_top_ids)?,
            self.opt_dev_ptr(out_top_probs)?,
            self.opt_dev_ptr(out_top_logits)?,
        );
        let (mut r, mut v, mut nt) = (rows as u32, vocab as u32, need_top64 as u32);
        let mut args = [
            arg(&mut pl), arg(&mut pt), arg(&mut po), arg(&mut pe),
            arg(&mut pi), arg(&mut pp), arg(&mut ptl),
            arg(&mut r), arg(&mut v), arg(&mut nt),
        ];
        self.launch(
            self.kernels.tsuki_logits_logp_ent_top64_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "tsuki_logits_logp_ent_top64_f32",
        )
    }

    fn tsuki_gemm_ab(
        &self,
        c: DeviceBuf,
        a: DeviceBuf,
        b: DeviceBuf,
        m: usize,
        k: usize,
        n: usize,
        beta: f32,
        stream: Stream,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let (mut pc, mut pa, mut pb) = (self.dev_ptr(c)?, self.dev_ptr(a)?, self.dev_ptr(b)?);
        let (mut mu, mut ku, mut nu, mut bf) = (m as u32, k as u32, n as u32, beta);
        let mut args = [arg(&mut pc), arg(&mut pa), arg(&mut pb), arg(&mut mu), arg(&mut ku), arg(&mut nu), arg(&mut bf)];
        self.launch(
            self.kernels.tsuki_gemm_ab_f32,
            (nu.div_ceil(16), mu.div_ceil(16), 1),
            256,
            &mut args,
            stream,
            "tsuki_gemm_ab_f32",
        )
    }

    fn tsuki_gemm_atb_add(
        &self,
        c: DeviceBuf,
        a: DeviceBuf,
        b: DeviceBuf,
        m: usize,
        k: usize,
        n: usize,
        stream: Stream,
    ) -> Result<()> {
        if m == 0 || k == 0 || n == 0 {
            return Ok(());
        }
        let (mut pc, mut pa, mut pb) = (self.dev_ptr(c)?, self.dev_ptr(a)?, self.dev_ptr(b)?);
        let (mut mu, mut ku, mut nu) = (m as u32, k as u32, n as u32);
        let mut args = [arg(&mut pc), arg(&mut pa), arg(&mut pb), arg(&mut mu), arg(&mut ku), arg(&mut nu)];
        self.launch(
            self.kernels.tsuki_gemm_atb_add_f32,
            (nu.div_ceil(16), ku.div_ceil(16), 1),
            256,
            &mut args,
            stream,
            "tsuki_gemm_atb_add_f32",
        )
    }

    fn tsuki_gemm_abt_scale_add(
        &self,
        c: DeviceBuf,
        a: DeviceBuf,
        b: DeviceBuf,
        m: usize,
        k: usize,
        n: usize,
        alpha: f32,
        beta: f32,
        stream: Stream,
    ) -> Result<()> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let (mut pc, mut pa, mut pb) = (self.dev_ptr(c)?, self.dev_ptr(a)?, self.dev_ptr(b)?);
        let (mut mu, mut ku, mut nu, mut af, mut bf) = (m as u32, k as u32, n as u32, alpha, beta);
        let mut args = [arg(&mut pc), arg(&mut pa), arg(&mut pb), arg(&mut mu), arg(&mut ku), arg(&mut nu), arg(&mut af), arg(&mut bf)];
        self.launch(
            self.kernels.tsuki_gemm_abt_scale_add_f32,
            (nu.div_ceil(16), mu.div_ceil(16), 1),
            256,
            &mut args,
            stream,
            "tsuki_gemm_abt_scale_add_f32",
        )
    }

    fn tsuki_bf16_to_f32(
        &self,
        out: DeviceBuf,
        inp: DeviceBuf,
        n: usize,
        stream: Stream,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (mut po, mut pi) = (self.dev_ptr(out)?, self.dev_ptr(inp)?);
        let mut nu = n as u32;
        let mut args = [arg(&mut po), arg(&mut pi), arg(&mut nu)];
        self.launch(
            self.kernels.tsuki_bf16_to_f32,
            (nu.div_ceil(256), 1, 1),
            256,
            &mut args,
            stream,
            "tsuki_bf16_to_f32",
        )
    }

    fn tsuki_fp8_to_f32(
        &self,
        out: DeviceBuf,
        w: DeviceBuf,
        row_scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        if n_rows == 0 || k_cols == 0 {
            return Ok(());
        }
        let (mut po, mut pw, mut ps) = (self.dev_ptr(out)?, self.dev_ptr(w)?, self.dev_ptr(row_scales)?);
        let (mut nr, mut kc) = (n_rows as u32, k_cols as u32);
        let n = (n_rows * k_cols) as u32;
        let mut args = [arg(&mut po), arg(&mut pw), arg(&mut ps), arg(&mut nr), arg(&mut kc)];
        self.launch(
            self.kernels.tsuki_fp8_to_f32,
            (n.div_ceil(256), 1, 1),
            256,
            &mut args,
            stream,
            "tsuki_fp8_to_f32",
        )
    }

    fn alloc_mark(&self) -> u64 {
        self.next_id.load(Ordering::Relaxed)
    }

    fn set_moe_native(&self, on: bool) -> bool {
        // Only ever turns the opt-in path off and back on: the kernels were checked at init.
        self.moe_native_on.swap(on, Ordering::Relaxed)
    }

    fn tsuki_elem_prep(
        &self,
        out: DeviceBuf,
        a: DeviceBuf,
        b: Option<DeviceBuf>,
        c: Option<DeviceBuf>,
        row_scale: Option<DeviceBuf>,
        rows: usize,
        dim: usize,
        scalar: f32,
        mode: u32,
        stream: Stream,
    ) -> Result<()> {
        let total = rows * dim;
        if total == 0 {
            return Ok(());
        }
        let (mut po, mut pa) = (self.dev_ptr(out)?, self.dev_ptr(a)?);
        let (mut pb, mut pc, mut ps) = (self.opt_dev_ptr(b)?, self.opt_dev_ptr(c)?, self.opt_dev_ptr(row_scale)?);
        let (mut r, mut d, mut sc, mut md) = (rows as u32, dim as u32, scalar, mode);
        let mut args = [arg(&mut po), arg(&mut pa), arg(&mut pb), arg(&mut pc), arg(&mut ps), arg(&mut r), arg(&mut d), arg(&mut sc), arg(&mut md)];
        self.launch(
            self.kernels.tsuki_elem_prep_f32,
            ((total as u32).div_ceil(256), 1, 1),
            256,
            &mut args,
            stream,
            "tsuki_elem_prep_f32",
        )
    }

    fn tsuki_moe_router_dy(
        &self,
        dy_rt: DeviceBuf,
        moe_tmp: DeviceBuf,
        route: DeviceBuf,
        dh_coda: DeviceBuf,
        mlp_sconv: DeviceBuf,
        row_sw: Option<DeviceBuf>,
        rows: usize,
        h: usize,
        n_exp: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pd, mut pm, mut pr, mut pdh, mut psc, mut psw) = (
            self.dev_ptr(dy_rt)?,
            self.dev_ptr(moe_tmp)?,
            self.dev_ptr(route)?,
            self.dev_ptr(dh_coda)?,
            self.dev_ptr(mlp_sconv)?,
            self.opt_dev_ptr(row_sw)?,
        );
        let (mut ru, mut hu, mut eu) = (rows as u32, h as u32, n_exp as u32);
        let mut args = [arg(&mut pd), arg(&mut pm), arg(&mut pr), arg(&mut pdh), arg(&mut psc), arg(&mut psw), arg(&mut ru), arg(&mut hu), arg(&mut eu)];
        self.launch(
            self.kernels.tsuki_moe_router_dy_f32,
            (ru, 1, 1),
            256,
            &mut args,
            stream,
            "tsuki_moe_router_dy_f32",
        )
    }

    fn tsuki_router_fixed8_rows(
        &self,
        route: DeviceBuf,
        logits: DeviceBuf,
        fixed_ids: DeviceBuf,
        route_scale: f32,
        rows: usize,
        n_exp: usize,
        row_stride_words: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pr, mut pl, mut pi) = (self.dev_ptr(route)?, self.dev_ptr(logits)?, self.dev_ptr(fixed_ids)?);
        let mut rs = route_scale;
        let (mut ru, mut eu, mut su) = (rows as u32, n_exp as u32, row_stride_words as u32);
        let mut args = [arg(&mut pr), arg(&mut pl), arg(&mut pi), arg(&mut rs), arg(&mut ru), arg(&mut eu), arg(&mut su)];
        self.launch(
            self.kernels.tsuki_router_fixed8_rows,
            (ru.div_ceil(128), 1, 1),
            128,
            &mut args,
            stream,
            "tsuki_router_fixed8_rows",
        )
    }

    fn tsuki_moe_vjp_w13_fwd(&self, gu: DeviceBuf, x: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, gp: GroupedMoeParams, stream: Stream) -> Result<()> {
        if gp.n_work == 0 {
            return Ok(());
        }
        let work = desc.slice(0, gp.n_work * 16);
        let pairs = desc.slice(gp.pairs_offset_bytes, desc.size_bytes - gp.pairs_offset_bytes);
        let (mut a, mut b, mut c, mut d, mut e) = (self.dev_ptr(gu)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?);
        let (mut st, mut hh, mut ii) = (gp.expert_stride_bytes as u64, gp.hidden_size as u32, gp.intermediate_size as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut hh), arg(&mut ii)];
        self.launch(self.kernels.tsuki_moe_vjp_w13_fwd, (gp.n_work as u32, (2 * ii).div_ceil(128), 1), 256, &mut args, stream, "tsuki_moe_vjp_w13_fwd")
    }

    fn tsuki_moe_vjp_w2t(&self, gu: DeviceBuf, align: DeviceBuf, gy: DeviceBuf, route: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, gp: GroupedMoeParams, stream: Stream) -> Result<()> {
        if gp.n_work == 0 {
            return Ok(());
        }
        let work = desc.slice(0, gp.n_work * 16);
        let pairs = desc.slice(gp.pairs_offset_bytes, desc.size_bytes - gp.pairs_offset_bytes);
        let (mut a, mut al, mut b, mut c, mut d, mut e, mut r) = (
            self.dev_ptr(gu)?, self.dev_ptr(align)?, self.dev_ptr(gy)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?, self.dev_ptr(route)?,
        );
        let (mut st, mut hh, mut ii, mut gc, mut uc) = (gp.expert_stride_bytes as u64, gp.hidden_size as u32, gp.intermediate_size as u32, 4.0f32, 25.0f32);
        let mut args = [arg(&mut a), arg(&mut al), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut r), arg(&mut st), arg(&mut hh), arg(&mut ii), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.tsuki_moe_vjp_w2t, (gp.n_work as u32, ii.div_ceil(128), 1), 256, &mut args, stream, "tsuki_moe_vjp_w2t")
    }

    fn tsuki_moe_vjp_w13t(&self, gx_pair: DeviceBuf, gu: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, gp: GroupedMoeParams, stream: Stream) -> Result<()> {
        if gp.n_work == 0 {
            return Ok(());
        }
        let work = desc.slice(0, gp.n_work * 16);
        let pairs = desc.slice(gp.pairs_offset_bytes, desc.size_bytes - gp.pairs_offset_bytes);
        let (mut a, mut b, mut c, mut d, mut e) = (self.dev_ptr(gx_pair)?, self.dev_ptr(gu)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?);
        let (mut st, mut hh, mut ii) = (gp.expert_stride_bytes as u64, gp.hidden_size as u32, gp.intermediate_size as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut hh), arg(&mut ii)];
        self.launch(self.kernels.tsuki_moe_vjp_w13t, (gp.n_work as u32, hh.div_ceil(128), 1), 256, &mut args, stream, "tsuki_moe_vjp_w13t")
    }

    fn tsuki_moe_vjp_finish(
        &self,
        out: Option<DeviceBuf>,
        dy_rt: Option<DeviceBuf>,
        gx_pair: DeviceBuf,
        align: DeviceBuf,
        route: DeviceBuf,
        logits: DeviceBuf,
        router_w: DeviceBuf,
        row_sw: Option<DeviceBuf>,
        rows: usize,
        hidden: usize,
        n_exp: usize,
        n_strips: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pd, mut pg, mut pa, mut pr, mut pl, mut pw, mut ps) = (
            self.opt_dev_ptr(out)?, self.opt_dev_ptr(dy_rt)?, self.dev_ptr(gx_pair)?, self.dev_ptr(align)?,
            self.dev_ptr(route)?, self.dev_ptr(logits)?, self.dev_ptr(router_w)?, self.opt_dev_ptr(row_sw)?,
        );
        let (mut ru, mut hu, mut eu, mut nu) = (rows as u32, hidden as u32, n_exp as u32, n_strips as u32);
        let mut args = [arg(&mut po), arg(&mut pd), arg(&mut pg), arg(&mut pa), arg(&mut pr), arg(&mut pl), arg(&mut pw), arg(&mut ps), arg(&mut ru), arg(&mut hu), arg(&mut eu), arg(&mut nu)];
        self.launch(self.kernels.tsuki_moe_vjp_finish, (ru, 1, 1), 256, &mut args, stream, "tsuki_moe_vjp_finish")
    }

    fn tsuki_rmsnorm_vjp(&self, out: DeviceBuf, g: DeviceBuf, x: DeviceBuf, w: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut po, mut pg, mut px, mut pw) = (self.dev_ptr(out)?, self.dev_ptr(g)?, self.dev_ptr(x)?, self.dev_ptr(w)?);
        let (mut ru, mut hu, mut ep) = (rows as u32, hidden as u32, eps);
        let mut args = [arg(&mut po), arg(&mut pg), arg(&mut px), arg(&mut pw), arg(&mut ru), arg(&mut hu), arg(&mut ep)];
        self.launch(self.kernels.tsuki_rmsnorm_vjp_f32, (ru, 1, 1), 256, &mut args, stream, "tsuki_rmsnorm_vjp_f32")
    }

    fn inkling2_query_vjp(&self, dq: DeviceBuf, u: DeviceBuf, q_raw: DeviceBuf, q_scale: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>, pp: PrefillAttnParams, threshold: f32, tau: Option<(f32, f32)>, stream: Stream) -> Result<()> {
        if pp.rows == 0 {
            return Ok(());
        }
        let (mut a0, mut a1, mut a2, mut a3) = (self.dev_ptr(dq)?, self.dev_ptr(u)?, self.dev_ptr(q_raw)?, self.dev_ptr(q_scale)?);
        let (mut kc, mut ks, mut vc, mut vs) = (self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?);
        let (mut rt, mut sk, mut pt) = (self.opt_dev_ptr(rel_table)?, self.opt_dev_ptr(sinks)?, self.opt_dev_ptr(pp.page_table)?);
        let (mut nq, mut nkv, mut ms, mut win, mut p0, mut re, mut isd, mut vq4) = (
            pp.n_q_heads as u32, pp.n_kv_heads as u32, pp.max_seq as u32, pp.window as u32,
            pp.pos0 as u32, pp.rel_extent as u32, pp.inv_sqrt_d, pp.v_q4 as u32,
        );
        let (mut th, (mut ta, mut tf)) = (threshold, tau.unwrap_or((0.0, 1.0)));
        let mut args = [
            arg(&mut a0), arg(&mut a1), arg(&mut a2), arg(&mut a3), arg(&mut kc), arg(&mut ks), arg(&mut vc), arg(&mut vs),
            arg(&mut rt), arg(&mut sk), arg(&mut pt), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0),
            arg(&mut re), arg(&mut isd), arg(&mut vq4), arg(&mut th), arg(&mut ta), arg(&mut tf),
        ];
        self.launch(self.kernels.inkling2_query_vjp_f32, (nq, pp.rows as u32, 1), 128, &mut args, stream, "inkling2_query_vjp_f32")
    }

    fn tsuki_mix_ptrs_fwd(&self, out: DeviceBuf, states: &[DeviceBuf], query: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(!states.is_empty() && states.len() <= 5, "tsuki_mix_ptrs_fwd: 1..=5 states");
        let mut po = self.dev_ptr(out)?;
        let mut st = [self.opt_dev_ptr(None)?; 5];
        for (i, b) in states.iter().enumerate() {
            st[i] = self.dev_ptr(*b)?;
        }
        let [mut s0, mut s1, mut s2, mut s3, mut s4] = st;
        let mut pq = self.dev_ptr(query)?;
        let (mut ns, mut ru, mut hu, mut ep) = (states.len() as u32, rows as u32, hidden as u32, eps);
        let mut args = [arg(&mut po), arg(&mut s0), arg(&mut s1), arg(&mut s2), arg(&mut s3), arg(&mut s4), arg(&mut pq), arg(&mut ns), arg(&mut ru), arg(&mut hu), arg(&mut ep)];
        self.launch(self.kernels.tsuki_mix_ptrs_fwd_f32, (ru, 1, 1), 256, &mut args, stream, "tsuki_mix_ptrs_fwd_f32")
    }

    fn tsuki_mix_ptrs_vjp(&self, g: DeviceBuf, states: &[DeviceBuf], grads: &[Option<DeviceBuf>], query: DeviceBuf, rows: usize, hidden: usize, eps: f32, stream: Stream) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        assert!(!states.is_empty() && states.len() <= 5 && grads.len() == states.len(), "tsuki_mix_ptrs_vjp: 1..=5 states");
        let mut pg = self.dev_ptr(g)?;
        let mut st = [self.opt_dev_ptr(None)?; 5];
        let mut go = [self.opt_dev_ptr(None)?; 5];
        for (i, b) in states.iter().enumerate() {
            st[i] = self.dev_ptr(*b)?;
            go[i] = self.opt_dev_ptr(grads[i])?;
        }
        let [mut s0, mut s1, mut s2, mut s3, mut s4] = st;
        let [mut g0, mut g1, mut g2, mut g3, mut g4] = go;
        let mut pq = self.dev_ptr(query)?;
        let (mut ns, mut ru, mut hu, mut ep) = (states.len() as u32, rows as u32, hidden as u32, eps);
        let mut args = [
            arg(&mut pg), arg(&mut s0), arg(&mut s1), arg(&mut s2), arg(&mut s3), arg(&mut s4),
            arg(&mut g0), arg(&mut g1), arg(&mut g2), arg(&mut g3), arg(&mut g4),
            arg(&mut pq), arg(&mut ns), arg(&mut ru), arg(&mut hu), arg(&mut ep),
        ];
        self.launch(self.kernels.tsuki_mix_ptrs_vjp_f32, (ru, 1, 1), 256, &mut args, stream, "tsuki_mix_ptrs_vjp_f32")
    }

    fn tsuki_axpy(&self, y: DeviceBuf, x: DeviceBuf, a: f32, n: usize, stream: Stream) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (mut py, mut px, mut aa, mut nn) = (self.dev_ptr(y)?, self.dev_ptr(x)?, a, n as u32);
        let mut args = [arg(&mut py), arg(&mut px), arg(&mut aa), arg(&mut nn)];
        self.launch(self.kernels.tsuki_axpy_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "tsuki_axpy_f32")
    }

    fn kv_store_fp8_rows(&self, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, k_in: DeviceBuf, v_in: DeviceBuf, n_kv_heads: usize, max_seq: usize, head_dim: usize, pos0: usize, rows: usize, is_local: bool, page_table: Option<DeviceBuf>, v_q4: bool, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut pt) = (
            self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?,
            self.dev_ptr(k_in)?, self.dev_ptr(v_in)?, self.opt_dev_ptr(page_table)?,
        );
        let (mut nkv, mut ms, mut hd, mut p0, mut loc, mut vq4) = (n_kv_heads as u32, max_seq as u32, head_dim as u32, pos0 as u32, is_local as u32, v_q4 as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut nkv), arg(&mut ms), arg(&mut hd), arg(&mut p0), arg(&mut loc), arg(&mut pt), arg(&mut vq4)];
        self.launch(self.kernels.kv_store_fp8_rows, (nkv, rows as u32, 1), hd, &mut args, stream, "kv_store_fp8_rows")
    }

    fn attn_prefill_fp8(&self, out: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>, pp: PrefillAttnParams, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h, mut pt) = (
            self.dev_ptr(out)?, self.dev_ptr(q)?, self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?, self.opt_dev_ptr(rel_table)?, self.opt_dev_ptr(sinks)?, self.opt_dev_ptr(pp.page_table)?,
        );
        let (mut nq, mut nkv, mut ms, mut win, mut p0, mut re, mut isd, mut vq4) = (
            pp.n_q_heads as u32, pp.n_kv_heads as u32, pp.max_seq as u32, pp.window as u32,
            pp.pos0 as u32, pp.rel_extent as u32, pp.inv_sqrt_d, pp.v_q4 as u32,
        );
        // Every kernel here but the staged ones reads the relative bias from its table. A caller that
        // passed only the factors would get attention with no bias at all (a null table means "this
        // layer has none"), so that is an error, not a silent fallback.
        let need_table = |kernel: &'static str| -> Result<()> {
            if pp.rel_factors.is_some() && rel_table.is_none() {
                return Err(SmallTideError::Backend { backend: "cuda", message: format!("{kernel}: relative bias given as factors, but this kernel needs the table") });
            }
            Ok(())
        };
        if env_cached("SMALLTIDE_ATTN_SCALAR").is_none() && pp.n_q_heads % pp.n_kv_heads == 0 {
            let mut rows = pp.rows as u32;
            let nqv = rows * (nq / nkv);
            // The staged kernels (kernels/attn_staged_ops.cuh) compute the relative bias from its
            // factors; a pass that only has the table gets the older kernels.
            let rel = match (pp.rel_factors, rel_table) {
                (Some(f), _) if pp.d_rel == 16 => Some(Some(f)),
                (None, None) => Some(None),
                _ => None,
            };
            let staged = self.attn_staged_on() && rel.is_some();
            let (mut rel_r, mut rel16): (CuDevicePtr, CuDevicePtr) = match rel {
                Some(Some((r, proj))) if staged => (self.dev_ptr(r)?, self.rel16_table(proj, pp.rel_extent, stream)?),
                _ => (0, 0),
            };
            if let Some(vt) = pp.v_tiles {
                let lo0 = if pp.window != 0 && pp.pos0 + 1 > pp.window { pp.pos0 + 1 - pp.window } else { 0 };
                let (mut key_lo, mut key_hi) = ((lo0 & !15) as u32, (pp.pos0 + pp.rows - 1) as u32);
                let n_tiles = (key_hi - key_lo) / 16 + 1;
                let mut vtp = self.dev_ptr(vt)?;
                if staged {
                    // Staged tiles (kernels/attn_staged_ops.cuh, AS_WARPS = 8, two warps each): 128 query
                    // rows share each key tile, decoded once for the pass in fragment order.
                    // `SMALLTIDE_ATTN_STAGED=0` keeps the 16-row kernel.
                    let mut kargs = [arg(&mut vtp), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut key_lo), arg(&mut key_hi), arg(&mut pt), arg(&mut vq4)];
                    self.launch(self.kernels.kv_tiles_frag, (nkv, n_tiles, 1), 544, &mut kargs, stream, "kv_tiles_frag")?;
                    let mut sargs = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut rel_r), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rows), arg(&mut pt), arg(&mut vq4), arg(&mut vtp), arg(&mut rel16)];
                    return self.launch_shared(self.kernels.attn_prefill_staged, (nkv, nqv.div_ceil(128), 1), 512, ATTN_STAGED_DYN_SHARED as u32, &mut sargs, stream, "attn_prefill_staged");
                }
                need_table("attn_prefill_wmma_vt")?;
                let mut targs = [arg(&mut vtp), arg(&mut e), arg(&mut f), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut key_lo), arg(&mut key_hi), arg(&mut pt), arg(&mut vq4)];
                self.launch(self.kernels.kv_v_tiles_f16, (nkv, n_tiles, 1), 128, &mut targs, stream, "kv_v_tiles_f16")?;
                let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut g), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rows), arg(&mut pt), arg(&mut vq4), arg(&mut vtp)];
                return self.launch(self.kernels.attn_prefill_wmma_vt, (nkv, nqv.div_ceil(16), 1), 128, &mut args, stream, "attn_prefill_wmma_vt");
            }
            // No V tiles (small chunks): the staged kernel decodes each tile's values itself, with
            // the same per-row arithmetic as the tiled one, so chunking does not change a prompt.
            if staged && !(pp.decode_rows && pp.rows <= 8) {
                let mut no_vt: CuDevicePtr = 0;
                let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut rel_r), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rows), arg(&mut pt), arg(&mut vq4), arg(&mut no_vt), arg(&mut rel16)];
                return self.launch_shared(self.kernels.attn_prefill_staged_nv, (nkv, nqv.div_ceil(128), 1), 512, ATTN_STAGED_DYN_SHARED as u32, &mut args, stream, "attn_prefill_staged_nv");
            }
            need_table("attn_prefill_wmma")?;
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut g), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rows), arg(&mut pt), arg(&mut vq4)];
            return self.launch(self.kernels.attn_prefill_wmma, (nkv, nqv.div_ceil(16), 1), 128, &mut args, stream, "attn_prefill_wmma");
        }
        need_table("attn_prefill_fp8")?;
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut g), arg(&mut h), arg(&mut nq), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut pt), arg(&mut vq4)];
        self.launch(self.kernels.attn_prefill_fp8, (nkv, pp.rows as u32, 1), 128, &mut args, stream, "attn_prefill_fp8")
    }

    fn attn_prefill_fp8_split(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, k_cache: DeviceBuf, k_scales: DeviceBuf, v_cache: DeviceBuf, v_scales: DeviceBuf, rel_table: Option<DeviceBuf>, sinks: Option<DeviceBuf>, pp: PrefillAttnParams, stream: Stream) -> Result<()> {
        let g = pp.n_q_heads / pp.n_kv_heads;
        let lo0 = if pp.window != 0 && pp.pos0 + 1 > pp.window { pp.pos0 + 1 - pp.window } else { 0 };
        let key_lo = lo0 & !15;
        let key_hi = pp.pos0 + pp.rows.saturating_sub(1);
        let n_tiles = (key_hi.saturating_sub(key_lo)) / 16 + 1;
        let q_blks = (pp.rows * g).div_ceil(16);
        // Key tiles per split block. A block walks its tiles one after another (a memory round trip
        // and a chain of score mma each), so a few rows over a short context are bound by that
        // latency: measured on a draft-verify step of 5 rows, 8 / 4 / 2 / 1 tiles per split gave
        // 13.74 / 13.16 / 12.77 / 12.67 ms. The partial buffers hold 16 splits
        // (`SMALLTIDE_ATTN_SPLIT_TILES`).
        let per_split: usize = env_cached("SMALLTIDE_ATTN_SPLIT_TILES").and_then(|v| v.trim().parse().ok()).unwrap_or(2usize).max(1);
        let num_splits = (n_tiles / per_split).clamp(1, 16);
        // Prefill rows keep the staged kernel whatever their number, so a prompt reads the same
        // however it was cut into chunks (the split kernel folds a row's keys in another order).
        if pp.rows > 8 || num_splits <= 1 || env_cached("SMALLTIDE_ATTN_NOSPLIT").is_some() || (!pp.decode_rows && self.attn_staged_on()) {
            self.attn_prefill_fp8(out, q, k_cache, k_scales, v_cache, v_scales, rel_table, sinks, pp, stream)?;
            if let Some(g) = pp.gate_out {
                self.gate_attn_sigmoid_mul(out, out, g, pp.rows * pp.n_q_heads * 128, stream)?;
            }
            return Ok(());
        }
        let (mut po, mut pm, mut pl) = (self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let (mut qq, mut kc, mut ks, mut vc, mut vs) = (self.dev_ptr(q)?, self.dev_ptr(k_cache)?, self.dev_ptr(k_scales)?, self.dev_ptr(v_cache)?, self.dev_ptr(v_scales)?);
        let (mut rt, mut pt) = (self.opt_dev_ptr(rel_table)?, self.opt_dev_ptr(pp.page_table)?);
        let (mut nqh, mut nkv, mut ms, mut win, mut p0, mut re, mut isd, mut rr, mut ns, mut vq4) = (
            pp.n_q_heads as u32, pp.n_kv_heads as u32, pp.max_seq as u32, pp.window as u32,
            pp.pos0 as u32, pp.rel_extent as u32, pp.inv_sqrt_d, pp.rows as u32, num_splits as u32, pp.v_q4 as u32,
        );
        let mut args1 = [arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut qq), arg(&mut kc), arg(&mut ks), arg(&mut vc), arg(&mut vs), arg(&mut rt), arg(&mut nqh), arg(&mut nkv), arg(&mut ms), arg(&mut win), arg(&mut p0), arg(&mut re), arg(&mut isd), arg(&mut rr), arg(&mut ns), arg(&mut pt), arg(&mut vq4)];
        self.launch(self.kernels.attn_prefill_wmma_split, (nkv, q_blks as u32, ns), 128, &mut args1, stream, "attn_prefill_wmma_split")?;
        let (mut oo, mut po2, mut pm2, mut pl2, mut sk, mut gt, mut nqh2, mut ns2) = (
            self.dev_ptr(out)?, po, pm, pl, self.opt_dev_ptr(sinks)?, self.opt_dev_ptr(pp.gate_out)?,
            pp.n_q_heads as u32, num_splits as u32,
        );
        let mut args2 = [arg(&mut oo), arg(&mut po2), arg(&mut pm2), arg(&mut pl2), arg(&mut sk), arg(&mut gt), arg(&mut nqh2), arg(&mut ns2)];
        self.launch(self.kernels.attn_prefill_wmma_reduce, (nqh2, rr, 1), 32, &mut args2, stream, "attn_prefill_wmma_reduce")
    }

    fn dspark_ctx_store_fp8(&self, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf, k: DeviceBuf, v: DeviceBuf, pos0: usize, rows: usize, ring: usize, nkv: usize, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut d, mut kk, mut vv, mut pt) = (self.dev_ptr(kc)?, self.dev_ptr(ks)?, self.dev_ptr(vc)?, self.dev_ptr(vs)?, self.dev_ptr(k)?, self.dev_ptr(v)?, self.opt_dev_ptr(page_table)?);
        let (mut p0, mut rg, mut nk, mut vq4) = (pos0 as u32, ring as u32, nkv as u32, v_q4 as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut kk), arg(&mut vv), arg(&mut p0), arg(&mut rg), arg(&mut nk), arg(&mut vq4), arg(&mut pt)];
        self.launch(self.kernels.dspark_ctx_store_fp8, (rows as u32, nk, 1), 128, &mut args, stream, "dspark_ctx_store_fp8")
    }

    fn dspark_attn_fp8(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf, rows: usize, pp: usize, lo: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let nctx = pp.saturating_sub(lo);
        let mut pt = self.opt_dev_ptr(page_table)?;
        let num_splits = nctx.div_ceil(128).clamp(1, 16) as u32;
        let (mut o, mut po, mut pm, mut pl) = (self.dev_ptr(out)?, self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let (mut qq, mut a, mut b, mut c, mut cs, mut d, mut ds) = (self.dev_ptr(q)?, self.dev_ptr(kb)?, self.dev_ptr(vb)?, self.dev_ptr(kc)?, self.dev_ptr(ks)?, self.dev_ptr(vc)?, self.dev_ptr(vs)?);
        let (mut pv, mut lv, mut rg, mut n1, mut n2, mut nb, mut ns, mut sc, mut vq4) = (pp as u32, lo as u32, ring as u32, nh as u32, nkv as u32, nblk as u32, num_splits, scale, v_q4 as u32);
        let mut args = [arg(&mut o), arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut qq), arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut cs), arg(&mut d), arg(&mut ds), arg(&mut pv), arg(&mut lv), arg(&mut rg), arg(&mut n1), arg(&mut n2), arg(&mut nb), arg(&mut ns), arg(&mut sc), arg(&mut vq4), arg(&mut pt)];
        self.launch(self.kernels.dspark_attn_fp8_split, (n2, ns, 1), 256, &mut args, stream, "dspark_attn_fp8_split")?;
        if num_splits > 1 {
            let (mut o2, mut po2, mut pm2, mut pl2, mut n1b, mut ns2) = (o, po, pm, pl, nh as u32, num_splits);
            let mut rargs = [arg(&mut o2), arg(&mut po2), arg(&mut pm2), arg(&mut pl2), arg(&mut n1b), arg(&mut ns2)];
            self.launch(self.kernels.dspark_attn_reduce, (n1b, rows as u32, 1), 32, &mut rargs, stream, "dspark_attn_reduce")?;
        }
        Ok(())
    }

    fn dspark_embed_prep(&self, res: DeviceBuf, xn: DeviceBuf, anchor_in: DeviceBuf, embed_norm: DeviceBuf, mask_embed: DeviceBuf, in_ln: DeviceBuf, d: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut r, mut x, mut ai, mut en, mut me, mut ln) = (self.dev_ptr(res)?, self.dev_ptr(xn)?, self.dev_ptr(anchor_in)?, self.dev_ptr(embed_norm)?, self.dev_ptr(mask_embed)?, self.dev_ptr(in_ln)?);
        let (mut dd, mut e) = (d as u32, eps);
        let mut args = [arg(&mut r), arg(&mut x), arg(&mut ai), arg(&mut en), arg(&mut me), arg(&mut ln), arg(&mut dd), arg(&mut e)];
        self.launch(self.kernels.dspark_embed_prep, (8, 1, 1), 1024, &mut args, stream, "dspark_embed_prep")
    }

    fn add_rmsnorm_rows(&self, res: DeviceBuf, xn: DeviceBuf, tmp: DeviceBuf, w: DeviceBuf, rows: usize, d: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut r, mut x, mut t, mut ww, mut dd, mut e) = (self.dev_ptr(res)?, self.dev_ptr(xn)?, self.dev_ptr(tmp)?, self.dev_ptr(w)?, d as u32, eps);
        let mut args = [arg(&mut r), arg(&mut x), arg(&mut t), arg(&mut ww), arg(&mut dd), arg(&mut e)];
        self.launch(self.kernels.add_rmsnorm_rows, (rows as u32, 1, 1), 1024, &mut args, stream, "add_rmsnorm_rows")
    }

    fn dspark_qk_norm_rope(&self, q: DeviceBuf, k: DeviceBuf, qw: DeviceBuf, kw: DeviceBuf, hq: usize, hk: usize, rows: usize, pos0: usize, theta: f32, eps: f32, stream: Stream) -> Result<()> {
        let (mut qp, mut kp, mut qwp, mut kwp) = (self.dev_ptr(q)?, self.dev_ptr(k)?, self.dev_ptr(qw)?, self.dev_ptr(kw)?);
        let (mut nq, mut nk, mut p0, mut lt, mut e) = (hq as u32, hk as u32, pos0 as u32, theta.log2(), eps);
        let mut args = [arg(&mut qp), arg(&mut kp), arg(&mut qwp), arg(&mut kwp), arg(&mut nq), arg(&mut nk), arg(&mut p0), arg(&mut lt), arg(&mut e)];
        self.launch(self.kernels.dspark_qk_norm_rope, (nq + nk, rows as u32, 1), 64, &mut args, stream, "dspark_qk_norm_rope")
    }

    fn dflash2_attn_fp8(&self, out: DeviceBuf, part_o: DeviceBuf, part_m: DeviceBuf, part_l: DeviceBuf, q: DeviceBuf, kb: DeviceBuf, vb: DeviceBuf, kc: DeviceBuf, ks: DeviceBuf, vc: DeviceBuf, vs: DeviceBuf, rows: usize, pp: usize, window: usize, ring: usize, nh: usize, nkv: usize, nblk: usize, scale: f32, v_q4: bool, page_table: Option<DeviceBuf>, stream: Stream) -> Result<()> {
        let lo = pp.saturating_sub(window.saturating_sub(1));
        let nctx = pp.saturating_sub(lo);
        let num_splits = nctx.div_ceil(16).clamp(1, 16) as u32;
        let (mut o, mut po, mut pm, mut pl) = (self.dev_ptr(out)?, self.dev_ptr(part_o)?, self.dev_ptr(part_m)?, self.dev_ptr(part_l)?);
        let (mut qq, mut a, mut b, mut c, mut cs, mut d, mut ds, mut pt) = (
            self.dev_ptr(q)?, self.dev_ptr(kb)?, self.dev_ptr(vb)?, self.dev_ptr(kc)?,
            self.dev_ptr(ks)?, self.dev_ptr(vc)?, self.dev_ptr(vs)?, self.opt_dev_ptr(page_table)?,
        );
        let (mut pv, mut lv, mut wv, mut rg, mut n1, mut n2, mut nb, mut ns, mut sc, mut vq4) = (
            pp as u32, lo as u32, window as u32, ring as u32, nh as u32, nkv as u32, nblk as u32, num_splits, scale, v_q4 as u32,
        );
        let mut args = [arg(&mut o), arg(&mut po), arg(&mut pm), arg(&mut pl), arg(&mut qq), arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut cs), arg(&mut d), arg(&mut ds), arg(&mut pv), arg(&mut lv), arg(&mut wv), arg(&mut rg), arg(&mut n1), arg(&mut n2), arg(&mut nb), arg(&mut ns), arg(&mut sc), arg(&mut vq4), arg(&mut pt)];
        self.launch(self.kernels.dflash2_attn_fp8_split, ((n1 / 4).max(1), ns, 1), 256, &mut args, stream, "dflash2_attn_fp8_split")?;
        if num_splits > 1 {
            let (mut o2, mut po2, mut pm2, mut pl2, mut n1b, mut ns2) = (o, po, pm, pl, nh as u32, num_splits);
            let mut rargs = [arg(&mut o2), arg(&mut po2), arg(&mut pm2), arg(&mut pl2), arg(&mut n1b), arg(&mut ns2)];
            self.launch(self.kernels.dspark_attn_reduce, (n1b, rows as u32, 1), 32, &mut rargs, stream, "dspark_attn_reduce")?;
        }
        Ok(())
    }

    fn dflash2_conv_prepare(&self, out: DeviceBuf, x: DeviceBuf, coeff: DeviceBuf, base: DeviceBuf, rows: usize, d: usize, group_size: usize, stream: Stream) -> Result<()> {
        let (mut o, mut xx, mut cc, mut bb) = (self.dev_ptr(out)?, self.dev_ptr(x)?, self.dev_ptr(coeff)?, self.dev_ptr(base)?);
        let (mut dd, mut gs) = (d as u32, group_size as u32);
        let mut args = [arg(&mut o), arg(&mut xx), arg(&mut cc), arg(&mut bb), arg(&mut dd), arg(&mut gs)];
        self.launch(self.kernels.dflash2_conv_prepare, (rows as u32, 1, 1), 256, &mut args, stream, "dflash2_conv_prepare")
    }

    fn dflash2_conv_finish_add_rmsnorm(&self, res: DeviceBuf, xn: DeviceBuf, tmp: DeviceBuf, coeff: DeviceBuf, base: DeviceBuf, w: DeviceBuf, rows: usize, d: usize, group_size: usize, eps: f32, stream: Stream) -> Result<()> {
        let (mut r, mut x, mut t, mut cc, mut bb, mut ww) = (self.dev_ptr(res)?, self.dev_ptr(xn)?, self.dev_ptr(tmp)?, self.dev_ptr(coeff)?, self.dev_ptr(base)?, self.dev_ptr(w)?);
        let (mut dd, mut gs, mut e) = (d as u32, group_size as u32, eps);
        let mut args = [arg(&mut r), arg(&mut x), arg(&mut t), arg(&mut cc), arg(&mut bb), arg(&mut ww), arg(&mut dd), arg(&mut gs), arg(&mut e)];
        self.launch(self.kernels.dflash2_conv_finish_add_rmsnorm, (rows as u32, 1, 1), 1024, &mut args, stream, "dflash2_conv_finish_add_rmsnorm")
    }

    fn topk16_rows(&self, out_val: DeviceBuf, out_idx: DeviceBuf, part_val: DeviceBuf, part_idx: DeviceBuf, x: DeviceBuf, rows: usize, n: usize, stream: Stream) -> Result<()> {
        let num_blocks = n.div_ceil(4096).max(1) as u32;
        let (mut pv, mut pi, mut xx, mut nn, mut nb) = (self.dev_ptr(part_val)?, self.dev_ptr(part_idx)?, self.dev_ptr(x)?, n as u32, num_blocks);
        let mut args1 = [arg(&mut pv), arg(&mut pi), arg(&mut xx), arg(&mut nn), arg(&mut nb)];
        self.launch(self.kernels.topk16_rows_part, (num_blocks, rows as u32, 1), 256, &mut args1, stream, "topk16_rows_part")?;
        let (mut ov, mut oi, mut pv2, mut pi2, mut nb2) = (self.dev_ptr(out_val)?, self.dev_ptr(out_idx)?, pv, pi, num_blocks);
        let mut args2 = [arg(&mut ov), arg(&mut oi), arg(&mut pv2), arg(&mut pi2), arg(&mut nb2)];
        self.launch(self.kernels.topk16_rows_reduce, (rows as u32, 1, 1), 256, &mut args2, stream, "topk16_rows_reduce")
    }

    fn router_topk8_rows(&self, route: DeviceBuf, logits: DeviceBuf, bias: Option<DeviceBuf>, route_scale: f32, rows: usize, row_stride_words: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c) = (self.dev_ptr(route)?, self.dev_ptr(logits)?, self.opt_dev_ptr(bias)?);
        let (mut rs, mut st) = (route_scale, row_stride_words as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut rs), arg(&mut st)];
        self.launch(self.kernels.router_topk8_rows, (rows as u32, 1, 1), 128, &mut args, stream, "router_topk8_rows")
    }

    fn loop_control_prep_rows(&self, out: DeviceBuf, cur: DeviceBuf, msg: DeviceBuf, hidden: usize, eps: f32, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut c, mut h, mut e) = (self.dev_ptr(out)?, self.dev_ptr(cur)?, self.dev_ptr(msg)?, hidden as u32, eps);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut h), arg(&mut e)];
        let threads = if rows == 1 { 1024 } else { 256 };
        self.launch(self.kernels.loop_control_prep_rows_f32, (2, rows as u32, 1), threads, &mut args, stream, "loop_control_prep_rows_f32")
    }

    fn prefetch_weights(&self, bufs: &[DeviceBuf], stream: Stream) -> Result<()> {
        if !self.prefetch_on || self.kernels.prefetch.is_none() || bufs.is_empty() || bufs.len() > 8 {
            return Ok(());
        }
        #[repr(C)]
        struct PrefetchArgs {
            p: [CuDevicePtr; 8],
            units: [u32; 8],
            n: u32,
        }
        let mut a = PrefetchArgs { p: [0; 8], units: [0; 8], n: bufs.len() as u32 };
        let mut blocks = 0u32;
        for (i, bf) in bufs.iter().enumerate() {
            a.p[i] = self.dev_ptr(*bf)?;
            a.units[i] = (bf.size_bytes / 16) as u32;
            blocks += a.units[i].div_ceil(2048); // kernels/stream_ops.cuh PF_UNITS
        }
        if blocks == 0 {
            return Ok(());
        }
        let sink = {
            let mut g = self.prefetch_sink.lock().unwrap();
            if g.is_none() {
                *g = Some(self.alloc_device(256)?);
            }
            g.unwrap()
        };
        let mut sk = self.dev_ptr(sink)?;
        let mut args = [arg(&mut a), arg(&mut sk)];
        DETACH_NEXT.with(|d| d.set(true));
        let r = self.launch(self.kernels.prefetch, (blocks, 1, 1), 128, &mut args, stream, "prefetch");
        DETACH_NEXT.with(|d| d.set(false));
        r
    }

    fn attn_tile_bytes_per_key(&self) -> usize {
        // kernels/attn_staged_ops.cuh AS_TILE_UNITS * 16 bytes per 16 keys; the older kernel's V tiles are 256.
        if self.attn_staged_on() { 520 } else { 256 }
    }

    fn prefill_attn_inline_rel(&self, rows: usize, decode_rows: bool, d_rel: usize) -> bool {
        // Must name exactly the passes `attn_prefill_fp8` gives to a staged kernel: any other kernel
        // needs the table, so `SMALLTIDE_ATTN_SCALAR` (which bypasses them) turns this off too.
        self.attn_staged_on() && env_cached("SMALLTIDE_ATTN_SCALAR").is_none() && d_rel == 16 && !(decode_rows && rows <= 8)
    }

    fn moe_grouped_item_pairs(&self, weight_dtype: DType) -> Option<usize> {
        (self.moe_native_on.load(Ordering::Relaxed) && matches!(weight_dtype, DType::NVFP4)).then_some(NVF4_ITEM_PAIRS)
    }

    fn moe_grouped(&self, out: DeviceBuf, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, route: DeviceBuf, pool: DeviceBuf, desc: DeviceBuf, gp: GroupedMoeParams, reduce: bool, stream: Stream) -> Result<()> {
        if self.moe_native_on.load(Ordering::Relaxed) && matches!(gp.weight_dtype, DType::NVFP4) {
            if gp.n_work > 0 {
                self.moe_grouped_nvf4(mid, tmp, x, route, pool, desc, gp, stream)?;
            }
            if reduce {
                self.moe_reduce_rows(out, tmp, gp.hidden_size, gp.rows, stream)?;
            }
            return Ok(());
        }
        if gp.n_work > 0 {
            let work = desc.slice(0, gp.n_work * 16);
            let pairs = desc.slice(gp.pairs_offset_bytes, desc.size_bytes - gp.pairs_offset_bytes);
            let (mut a, mut b, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?);
            let (mut st, mut h, mut i, mut gc, mut uc) = (gp.expert_stride_bytes as u64, gp.hidden_size as u32, gp.intermediate_size as u32, 4.0f32, 25.0f32);
            let wmma = env_cached("SMALLTIDE_MOE_SCALAR").is_none();
            let v1 = env_cached("SMALLTIDE_MOE_WMMA1").is_some();
            if wmma && !v1 {
                let n = (gp.rows * gp.hidden_size) as u32;
                let (mut xo, mut xi, mut nn) = (self.dev_ptr(out)?, self.dev_ptr(x)?, n);
                let mut cargs = [arg(&mut xo), arg(&mut xi), arg(&mut nn)];
                self.launch(self.kernels.f32_to_f16, (n.div_ceil(1024), 1, 1), 256, &mut cargs, stream, "f32_to_f16")?;
                let mut x16 = self.dev_ptr(out)?;
                let mut args = [arg(&mut a), arg(&mut x16), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
                let use_m64 = env_cached("SMALLTIDE_MOE_M16").is_none();
                let (k_w13, n_w13, k_w2, n_w2) = if use_m64 {
                    (self.kernels.moe_w13_grouped_wmma_m64, "moe_w13_grouped_wmma_m64", self.kernels.moe_w2_grouped_wmma_m64, "moe_w2_grouped_wmma_m64")
                } else {
                    (self.kernels.moe_w13_grouped_wmma2, "moe_w13_grouped_wmma2", self.kernels.moe_w2_grouped_wmma2, "moe_w2_grouped_wmma2")
                };
                self.launch(k_w13, (gp.n_work as u32, (2 * i).div_ceil(128), 1), 256, &mut args, stream, n_w13)?;
                let (mut a2, mut bm, mut c2, mut d2, mut e2, mut f2) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?, self.dev_ptr(route)?);
                let mut args = [arg(&mut a2), arg(&mut bm), arg(&mut c2), arg(&mut d2), arg(&mut e2), arg(&mut f2), arg(&mut st), arg(&mut h), arg(&mut i)];
                self.launch(k_w2, (gp.n_work as u32, h.div_ceil(128), 1), 256, &mut args, stream, n_w2)?;
                if reduce {
                    self.moe_reduce_rows(out, tmp, gp.hidden_size, gp.rows, stream)?;
                }
                return Ok(());
            }
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
            if wmma {
                self.launch(self.kernels.moe_w13_grouped_wmma, (gp.n_work as u32, (2 * i).div_ceil(128), 1), 256, &mut args, stream, "moe_w13_grouped_wmma")?;
            } else {
                self.launch(self.kernels.moe_w13_grouped, (gp.n_work as u32, i.div_ceil(64), 1), 256, &mut args, stream, "moe_w13_grouped")?;
            }
            let (mut a, mut b, mut c, mut d, mut e, mut f) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?, self.dev_ptr(pool)?, self.dev_ptr(work)?, self.dev_ptr(pairs)?, self.dev_ptr(route)?);
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut f), arg(&mut st), arg(&mut h), arg(&mut i)];
            if wmma {
                self.launch(self.kernels.moe_w2_grouped_wmma, (gp.n_work as u32, h.div_ceil(128), 1), 256, &mut args, stream, "moe_w2_grouped_wmma")?;
            } else {
                self.launch(self.kernels.moe_w2_grouped, (gp.n_work as u32, h.div_ceil(64), 1), 256, &mut args, stream, "moe_w2_grouped")?;
            }
        }
        if reduce {
            self.moe_reduce_rows(out, tmp, gp.hidden_size, gp.rows, stream)?;
        }
        Ok(())
    }

    fn moe_decode_experts(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf, mp: MoeDispatchParams, stream: Stream) -> Result<()> {
        let (mut a, mut bx, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(slot_table)?, self.dev_ptr(topk_ids)?);
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let k = mp.top_k as u32;
        let mut args = [arg(&mut a), arg(&mut bx), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        let v2 = env_cached("SMALLTIDE_MOE_V3").is_none();
        if v2 {
            self.launch(self.kernels.moe_w13_decode, (i.div_ceil(8), k, 1), 256, &mut args, stream, "moe_w13_decode")?;
        } else {
            self.launch(self.kernels.moe_w13_decode3, (i.div_ceil(32), k, 1), 256, &mut args, stream, "moe_w13_decode3")?;
        }
        let (mut a, mut bm) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?);
        let mut args = [arg(&mut a), arg(&mut bm), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut st), arg(&mut h), arg(&mut i)];
        if v2 {
            self.launch(self.kernels.moe_w2_decode, (h.div_ceil(8), k, 1), 256, &mut args, stream, "moe_w2_decode")
        } else {
            self.launch(self.kernels.moe_w2_decode3, (h.div_ceil(32), k, 1), 256, &mut args, stream, "moe_w2_decode3")
        }
    }

    fn moe_decode_rows(&self, mid: DeviceBuf, tmp: DeviceBuf, x: DeviceBuf, pool: DeviceBuf, slot_table: DeviceBuf, route: DeviceBuf, rows: usize, mp: MoeDispatchParams, stream: Stream) -> Result<()> {
        if rows == 0 || rows > 8 {
            return Err(SmallTideError::Backend { backend: "cuda", message: format!("moe_decode_rows: {rows} rows (1..=8)") });
        }
        let (mut a, mut bx, mut c, mut d, mut e) = (self.dev_ptr(mid)?, self.dev_ptr(x)?, self.dev_ptr(pool)?, self.dev_ptr(slot_table)?, self.dev_ptr(route)?);
        let mut nr = rows as u32;
        let (mut st, mut h, mut i, mut gc, mut uc) = (mp.expert_stride_bytes as u64, mp.hidden_size as u32, mp.intermediate_size as u32, 4.0f32, 25.0f32);
        let pairs = nr * 8;
        let mut args = [arg(&mut a), arg(&mut bx), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut nr), arg(&mut st), arg(&mut h), arg(&mut i), arg(&mut gc), arg(&mut uc)];
        self.launch(self.kernels.moe_w13_rows, (i.div_ceil(8), pairs, 1), 256, &mut args, stream, "moe_w13_rows")?;
        let (mut a, mut bm) = (self.dev_ptr(tmp)?, self.dev_ptr(mid)?);
        let mut args = [arg(&mut a), arg(&mut bm), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut nr), arg(&mut st), arg(&mut h), arg(&mut i)];
        self.launch(self.kernels.moe_w2_rows, (h.div_ceil(8), pairs, 1), 256, &mut args, stream, "moe_w2_rows")
    }

    fn moe_decode_post(&self, out: DeviceBuf, tmp: DeviceBuf, slot_table: DeviceBuf, topk_ids: DeviceBuf, topk_weights: DeviceBuf, top_k: usize, sconv: Option<(DeviceBuf, DeviceBuf, DeviceBuf)>, hidden: usize, stream: Stream) -> Result<()> {
        let (mut a, mut bt, mut c, mut d, mut e) = (self.dev_ptr(out)?, self.dev_ptr(tmp)?, self.dev_ptr(slot_table)?, self.dev_ptr(topk_ids)?, self.dev_ptr(topk_weights)?);
        let (mut f, mut g, mut r) = match sconv {
            Some((state, w, residual)) => (self.dev_ptr(state)?, self.dev_ptr(w)?, self.dev_ptr(residual)?),
            None => (0u64, 0u64, 0u64),
        };
        let (mut k, mut h) = (top_k as u32, hidden as u32);
        let mut args = [arg(&mut a), arg(&mut bt), arg(&mut c), arg(&mut d), arg(&mut e), arg(&mut k), arg(&mut f), arg(&mut g), arg(&mut r), arg(&mut h)];
        self.launch(self.kernels.moe_post_decode, (h.div_ceil(256), 1, 1), 256, &mut args, stream, "moe_post_decode")
    }

    fn attn_prep_decode(&self, pp: AttnPrepParams, stream: Stream) -> Result<()> {
        if pp.n_q_heads == 0 || pp.n_kv_heads == 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "attn_prep_decode: bad head counts".into() });
        }
        let mut a = self.attn_prep_args(pp)?;
        let blocks = (pp.n_kv_heads + 2 * pp.n_q_heads) as u32;
        let mut args = [arg(&mut a)];
        self.launch(self.kernels.attn_prep_decode, (blocks, 1, 1), 128, &mut args, stream, "attn_prep_decode")
    }

    fn attn_prep_rows(&self, pp: AttnPrepParams, hist: Option<(DeviceBuf, DeviceBuf)>, pos0: usize, is_local: bool, rows: usize, tau: Option<(f32, f32)>, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ExtC {
            hist_k: CuDevicePtr, hist_v: CuDevicePtr,
            pos0: u32, is_local: u32, rows: u32, tau_alpha: f32, tau_floor: f32,
        }
        if pp.n_q_heads == 0 || pp.n_kv_heads == 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: "attn_prep_rows: bad head counts".into() });
        }
        let mut a = self.attn_prep_args(pp)?;
        let (ta, tf) = tau.unwrap_or((0.0, 1.0));
        let mut e = ExtC {
            hist_k: match hist { Some((k, _)) => self.dev_ptr(k)?, None => 0 },
            hist_v: match hist { Some((_, v)) => self.dev_ptr(v)?, None => 0 },
            pos0: pos0 as u32, is_local: is_local as u32, rows: rows as u32, tau_alpha: ta, tau_floor: tf,
        };
        let blocks = (pp.n_kv_heads + 2 * pp.n_q_heads * rows) as u32;
        let mut args = [arg(&mut a), arg(&mut e)];
        self.launch(self.kernels.attn_prep_rows, (blocks, 1, 1), 128, &mut args, stream, "attn_prep_rows")
    }

    fn fused_mix_decode(&self, pp: FusedMixParams, stream: Stream) -> Result<()> {
        #[repr(C)]
        struct ArgsC {
            cur: CuDevicePtr, o_raw: CuDevicePtr, sconv_state: CuDevicePtr, sconv_w: CuDevicePtr,
            residual: CuDevicePtr, blocks: CuDevicePtr, copy_out: CuDevicePtr, queries: CuDevicePtr,
            mix_out: CuDevicePtr, norm_w0: CuDevicePtr, norm_w1: CuDevicePtr, norm_w2: CuDevicePtr,
            norm_out: CuDevicePtr, nb: u32, boundary: u32, nq: u32, hidden: u32, eps: f32,
        }
        if pp.hidden > 3 * 1024 || pp.nq == 0 || pp.nq > 3 || pp.nb + 1 >= 16 {
            return Err(SmallTideError::Backend {
                backend: "cuda",
                message: format!("fused_mix_decode: unsupported hidden={} nq={} nb={}", pp.hidden, pp.nq, pp.nb),
            });
        }
        let (o_raw, st, w) = match pp.sconv {
            Some((x, st, w)) => (Some(x), Some(st), Some(w)),
            None => (None, None, None),
        };
        let nw = if pp.norm_w[0].is_some() { pp.norm_w } else { [None; 3] };
        let mut a = ArgsC {
            cur: self.dev_ptr(pp.cur)?, o_raw: self.opt_dev_ptr(o_raw)?, sconv_state: self.opt_dev_ptr(st)?,
            sconv_w: self.opt_dev_ptr(w)?, residual: self.dev_ptr(pp.residual)?, blocks: self.dev_ptr(pp.blocks)?,
            copy_out: self.opt_dev_ptr(pp.copy_out)?, queries: self.opt_dev_ptr(pp.queries)?, mix_out: self.opt_dev_ptr(pp.mix_out)?,
            norm_w0: self.opt_dev_ptr(nw[0])?, norm_w1: self.opt_dev_ptr(nw[1])?, norm_w2: self.opt_dev_ptr(nw[2])?,
            norm_out: self.dev_ptr(pp.norm_out)?, nb: pp.nb as u32, boundary: pp.boundary as u32,
            nq: pp.nq as u32, hidden: pp.hidden as u32, eps: pp.eps,
        };
        let mut args = [arg(&mut a)];
        self.launch(self.kernels.fused_mix_decode, (1, 1, 1), 1024, &mut args, stream, "fused_mix_decode")
    }

    fn gemv_multi_rows(&self, segs: &[GemvSegment], rows: usize, stream: Stream) -> Result<()> {
        if rows == 0 {
            return Err(SmallTideError::Backend { backend: "cuda", message: format!("gemv_multi_rows: {rows} rows") });
        }
        let no_wmma = env_cached("SMALLTIDE_NO_WMMA_MULTI").is_some();
        let wmma_min_r: usize = env_cached("SMALLTIDE_VERIFY_WMMA_MIN_ROWS")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| if self.small_rows_split_warps.load(Ordering::Relaxed) > 0 { 2 } else { 4 });
        let all_wmma = rows >= wmma_min_r
            && !no_wmma
            && (segs.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_some() && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0)
                || (rows >= 4 && segs.iter().all(|sg| sg.is_bf16 && sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0)));
        let tile = if all_wmma { 64 } else { 8 };
        if rows <= tile {
            return self.gemv_multi_impl(segs, Some(rows as u32), stream);
        }
        let mut off = 0usize;
        while off < rows {
            let take = (rows - off).min(tile);
            let sliced: Vec<GemvSegment> = segs
                .iter()
                .map(|sg| GemvSegment {
                    w: sg.w,
                    row_scales: sg.row_scales,
                    x: sg.x.slice(off * sg.k_cols * 4, take * sg.k_cols * 4),
                    y: sg.y.slice(off * sg.n_rows * 4, take * sg.n_rows * 4),
                    n_rows: sg.n_rows,
                    k_cols: sg.k_cols,
                    is_bf16: sg.is_bf16,
                })
                .collect();
            self.gemv_multi_impl(&sliced, Some(take as u32), stream)?;
            off += take;
        }
        Ok(())
    }

    fn gemv_multi(&self, segs: &[GemvSegment], stream: Stream) -> Result<()> {
        self.gemv_multi_impl(segs, None, stream)
    }

    fn moe_reduce_rows(&self, out: DeviceBuf, tmp: DeviceBuf, hidden: usize, rows: usize, stream: Stream) -> Result<()> {
        let (mut a, mut b, mut h) = (self.dev_ptr(out)?, self.dev_ptr(tmp)?, hidden as u32);
        let mut args = [arg(&mut a), arg(&mut b), arg(&mut h)];
        self.launch(self.kernels.moe_reduce_rows, (h.div_ceil(256), rows as u32, 1), 256, &mut args, stream, "moe_reduce_rows")
    }

    // --- NemoChonk (Mistral 5 Nano / Flash) kernels ---

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_rmsnorm(
        &self,
        out: DeviceBuf,
        streams: DeviceBuf,
        alpha: [f32; 3],
        norm_w: Option<DeviceBuf>,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut po, mut ps, mut pnw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(streams)?,
            self.opt_dev_ptr(norm_w)?,
        );
        let (mut a0, mut a1, mut a2, mut r, mut h, mut ep) = (
            alpha[0],
            alpha[1],
            alpha[2],
            rows as u32,
            hidden as u32,
            eps,
        );
        let mut args = [
            arg(&mut po), arg(&mut ps),
            arg(&mut a0), arg(&mut a1), arg(&mut a2),
            arg(&mut pnw), arg(&mut r), arg(&mut h), arg(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_wide_read_rmsnorm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_wide_read_rmsnorm_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_read_dual_rmsnorm(
        &self,
        out_a: DeviceBuf,
        out_b: DeviceBuf,
        streams: DeviceBuf,
        alpha_a: [f32; 3],
        norm_w_a: DeviceBuf,
        alpha_b: [f32; 3],
        norm_w_b: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut poa, mut pob, mut ps, mut pnwa, mut pnwb) = (
            self.dev_ptr(out_a)?,
            self.dev_ptr(out_b)?,
            self.dev_ptr(streams)?,
            self.dev_ptr(norm_w_a)?,
            self.dev_ptr(norm_w_b)?,
        );
        let (mut aa0, mut aa1, mut aa2, mut ab0, mut ab1, mut ab2, mut r, mut h, mut ep) = (
            alpha_a[0], alpha_a[1], alpha_a[2],
            alpha_b[0], alpha_b[1], alpha_b[2],
            rows as u32, hidden as u32, eps,
        );
        let mut args = [
            arg(&mut poa), arg(&mut pob), arg(&mut ps),
            arg(&mut aa0), arg(&mut aa1), arg(&mut aa2), arg(&mut pnwa),
            arg(&mut ab0), arg(&mut ab1), arg(&mut ab2), arg(&mut pnwb),
            arg(&mut r), arg(&mut h), arg(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_wide_read_dual_rmsnorm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_wide_read_dual_rmsnorm_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_wide_write(
        &self,
        streams: DeviceBuf,
        update: DeviceBuf,
        add_update2: Option<DeviceBuf>,
        gamma: [f32; 3],
        w: [f32; 3],
        rows: usize,
        hidden: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut ps, mut pu, mut pu2) = (
            self.dev_ptr(streams)?,
            self.dev_ptr(update)?,
            self.opt_dev_ptr(add_update2)?,
        );
        let (mut g0, mut g1, mut g2, mut w0, mut w1, mut w2, mut r, mut h) = (
            gamma[0], gamma[1], gamma[2], w[0], w[1], w[2], rows as u32, hidden as u32,
        );
        let units = if hidden % 4 == 0 { hidden / 4 } else { hidden };
        let gx = (units.div_ceil(256) as u32).max(1);
        let mut args = [
            arg(&mut ps), arg(&mut pu), arg(&mut pu2),
            arg(&mut g0), arg(&mut g1), arg(&mut g2),
            arg(&mut w0), arg(&mut w1), arg(&mut w2),
            arg(&mut r), arg(&mut h),
        ];
        self.launch(
            self.kernels.nemochonk_wide_write_f32,
            (gx, r, 1),
            256,
            &mut args,
            stream,
            "nemochonk_wide_write_f32",
        )
    }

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
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        if self.kernels.nemochonk_wide_write_read_rmsnorm_f32.is_none() {
            self.nemochonk_wide_write(streams, update, add_update2, gamma, w, rows, hidden, stream)?;
            return self.nemochonk_wide_read_rmsnorm(out, streams, alpha, norm_w, rows, hidden, eps, stream);
        }
        let (mut po, mut ps, mut pu, mut pu2, mut pnw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(streams)?,
            self.dev_ptr(update)?,
            self.opt_dev_ptr(add_update2)?,
            self.opt_dev_ptr(norm_w)?,
        );
        let (mut g0, mut g1, mut g2, mut w0, mut w1, mut w2) = (gamma[0], gamma[1], gamma[2], w[0], w[1], w[2]);
        let (mut a0, mut a1, mut a2) = (alpha[0], alpha[1], alpha[2]);
        let (mut r, mut h, mut e) = (rows as u32, hidden as u32, eps);
        let mut args = [
            arg(&mut po), arg(&mut ps), arg(&mut pu), arg(&mut pu2),
            arg(&mut g0), arg(&mut g1), arg(&mut g2),
            arg(&mut w0), arg(&mut w1), arg(&mut w2),
            arg(&mut a0), arg(&mut a1), arg(&mut a2),
            arg(&mut pnw), arg(&mut r), arg(&mut h), arg(&mut e),
        ];
        self.launch(
            self.kernels.nemochonk_wide_write_read_rmsnorm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_wide_write_read_rmsnorm_f32",
        )
    }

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
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        if self.kernels.nemochonk_wide_write_read_dual_rmsnorm_f32.is_none() {
            self.nemochonk_wide_write(streams, update, add_update2, gamma, w, rows, hidden, stream)?;
            return self.nemochonk_wide_read_dual_rmsnorm(
                out_a, out_b, streams, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream,
            );
        }
        let (mut poa, mut pob, mut ps, mut pu, mut pu2, mut pnwa, mut pnwb) = (
            self.dev_ptr(out_a)?,
            self.dev_ptr(out_b)?,
            self.dev_ptr(streams)?,
            self.dev_ptr(update)?,
            self.opt_dev_ptr(add_update2)?,
            self.dev_ptr(norm_w_a)?,
            self.dev_ptr(norm_w_b)?,
        );
        let (mut g0, mut g1, mut g2, mut w0, mut w1, mut w2) = (gamma[0], gamma[1], gamma[2], w[0], w[1], w[2]);
        let (mut aa0, mut aa1, mut aa2) = (alpha_a[0], alpha_a[1], alpha_a[2]);
        let (mut ab0, mut ab1, mut ab2) = (alpha_b[0], alpha_b[1], alpha_b[2]);
        let (mut r, mut h, mut e) = (rows as u32, hidden as u32, eps);
        let mut args = [
            arg(&mut poa), arg(&mut pob), arg(&mut ps), arg(&mut pu), arg(&mut pu2),
            arg(&mut g0), arg(&mut g1), arg(&mut g2),
            arg(&mut w0), arg(&mut w1), arg(&mut w2),
            arg(&mut aa0), arg(&mut aa1), arg(&mut aa2), arg(&mut pnwa),
            arg(&mut ab0), arg(&mut ab1), arg(&mut ab2), arg(&mut pnwb),
            arg(&mut r), arg(&mut h), arg(&mut e),
        ];
        self.launch(
            self.kernels.nemochonk_wide_write_read_dual_rmsnorm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_wide_write_read_dual_rmsnorm_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_clamped_relu2(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        n: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        if n == 0 {
            return Ok(());
        }
        let (mut po, mut px) = (self.dev_ptr(out)?, self.dev_ptr(x)?);
        let (mut nn, mut cs) = (n as u32, clamp_scale);
        let mut args = [arg(&mut po), arg(&mut px), arg(&mut nn), arg(&mut cs)];
        self.launch(
            self.kernels.nemochonk_clamped_relu2_f32,
            (n.div_ceil(1024) as u32, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_clamped_relu2_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent(
        &self,
        out: DeviceBuf,
        state_out: DeviceBuf,
        state_in: DeviceBuf,
        qkv_conv: DeviceBuf,
        a_raw: DeviceBuf,
        b_raw: DeviceBuf,
        a_log: DeviceBuf,
        dt_bias: DeviceBuf,
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || num_heads == 0 {
            return Ok(());
        }
        let (mut po, mut pso, mut psi, mut pqkv, mut par, mut pbr, mut pal, mut pdb) = (
            self.dev_ptr(out)?,
            self.dev_ptr(state_out)?,
            self.dev_ptr(state_in)?,
            self.dev_ptr(qkv_conv)?,
            self.dev_ptr(a_raw)?,
            self.dev_ptr(b_raw)?,
            self.dev_ptr(a_log)?,
            self.dev_ptr(dt_bias)?,
        );
        let (mut nh, mut np, mut dlb, mut r) = (
            num_heads as u32,
            num_householder as u32,
            decay_lower_bound,
            rows as u32,
        );
        let mut args = [
            arg(&mut po), arg(&mut pso), arg(&mut psi), arg(&mut pqkv),
            arg(&mut par), arg(&mut pbr), arg(&mut pal), arg(&mut pdb),
            arg(&mut nh), arg(&mut np), arg(&mut dlb), arg(&mut r),
        ];
        let (kernel, grid, block, name) = if rows > 16 && num_heads == 24 && num_householder == 3 {
            (self.kernels.nemochonk_gdp_prefill_f32, (nh, 4, 1), 128, "nemochonk_gdp_prefill_f32")
        } else {
            (self.kernels.nemochonk_gdp_recurrent_f32, (nh, 8, 1), 64, "nemochonk_gdp_recurrent_f32")
        };
        self.launch(kernel, grid, block, &mut args, stream, name)
    }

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
        wy_scratch: DeviceBuf,
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        // Tile into `<= 1024`-row sub-chunks so `wy_scratch` (~62.3 MB) stays 100% L2-resident on
        // 128 MB Blackwell L2 (avoids 8x V-slice L2 thrashing at `rows=2048` where `wy_scratch=125 MB`!).
        let sub_cap = env_cached("SMALLTIDE_NC_GDP_WY_SUB")
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(1024)
            .clamp(64, 2048);
        let first_take = rows.min(sub_cap);
        let calc_need = |n: usize| {
            let w_b = (n * 3 * 24 * 128 * 2).next_multiple_of(256);
            let k_b = (n * 3 * 24 * 128 * 2).next_multiple_of(256);
            let u_b = (n * 3 * 24 * 64 * 4).next_multiple_of(256);
            let q_b = (n * 24 * 128 * 2).next_multiple_of(256);
            let qk_b = (n * 24 * 48 * 2).next_multiple_of(256);
            let gc_b = (n * 24 * 4).next_multiple_of(256);
            (w_b, k_b, u_b, q_b, qk_b, w_b + k_b + u_b + q_b + qk_b + gc_b)
        };
        let (_, _, _, _, _, total_need) = calc_need(first_take);
        if rows < 64
            || num_heads != 24
            || num_householder != 3
            || wy_scratch.size_bytes < total_need
            || self.kernels.nemochonk_gdp_chunk_wy_f32.is_none()
            || self.kernels.nemochonk_gdp_chunk_recur_f32.is_none()
            || env_cached("SMALLTIDE_NC_GDP_SCALAR").is_some()
        {
            return self.nemochonk_gdp_recurrent(
                out, state_out, state_in, qkv_conv, a_raw, b_raw, a_log, dt_bias,
                num_heads, num_householder, decay_lower_bound, rows, stream,
            );
        }
        let base = self.dev_ptr(wy_scratch)?;
        let (po_base, mut pso, psi_init, pqkv_base, par_base, pbr_base, mut pal, mut pdb) = (
            self.dev_ptr(out)?,
            self.dev_ptr(state_out)?,
            self.dev_ptr(state_in)?,
            self.dev_ptr(qkv_conv)?,
            self.dev_ptr(a_raw)?,
            self.dev_ptr(b_raw)?,
            self.dev_ptr(a_log)?,
            self.dev_ptr(dt_bias)?,
        );
        let qkv_row_bytes = (24 * 128 * 4 + 24 * 3 * 64) * 4;
        let out_row_bytes = 24 * 64 * 4;
        let a_row_bytes = 24 * 4;
        let b_row_bytes = 24 * 3 * 4;
        let mut dlb = decay_lower_bound;
        let mut r0 = 0usize;
        while r0 < rows {
            let take = (rows - r0).min(sub_cap);
            let (w_bytes, k_bytes, u_bytes, q_bytes, qk_bytes, _) = calc_need(take);
            let mut pw16 = base;
            let mut pk16 = pw16 + w_bytes as u64;
            let mut pu32 = pk16 + k_bytes as u64;
            let mut pq16 = pu32 + u_bytes as u64;
            let mut pqk16 = pq16 + q_bytes as u64;
            let mut pgc = pqk16 + qk_bytes as u64;

            let mut po = po_base + (r0 * out_row_bytes) as u64;
            let mut psi = if r0 == 0 { psi_init } else { pso };
            let mut pqkv = pqkv_base + (r0 * qkv_row_bytes) as u64;
            let mut par = par_base + (r0 * a_row_bytes) as u64;
            let mut pbr = pbr_base + (r0 * b_row_bytes) as u64;
            let mut r = take as u32;
            let n_chunks = take.div_ceil(16) as u32;
            let mut wy_args = [
                arg(&mut pw16), arg(&mut pk16), arg(&mut pu32), arg(&mut pq16), arg(&mut pqk16), arg(&mut pgc),
                arg(&mut pqkv), arg(&mut par), arg(&mut pbr), arg(&mut pal), arg(&mut pdb),
                arg(&mut dlb), arg(&mut r),
            ];
            self.launch(
                self.kernels.nemochonk_gdp_chunk_wy_f32,
                (24, n_chunks, 1),
                128,
                &mut wy_args,
                stream,
                "nemochonk_gdp_chunk_wy_f32",
            )?;

            let mut rec_args = [
                arg(&mut po), arg(&mut pso), arg(&mut psi),
                arg(&mut pw16), arg(&mut pk16), arg(&mut pu32), arg(&mut pq16), arg(&mut pqk16), arg(&mut pgc),
                arg(&mut r),
            ];
            self.launch(
                self.kernels.nemochonk_gdp_chunk_recur_f32,
                (24, 8, 1),
                128,
                &mut rec_args,
                stream,
                "nemochonk_gdp_chunk_recur_f32",
            )?;
            r0 += take;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_recurrent_rollback_batch(
        &self,
        layers: &[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)],
        num_heads: usize,
        num_householder: usize,
        decay_lower_bound: f32,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || layers.is_empty() || num_heads == 0 {
            return Ok(());
        }
        #[repr(C)]
        struct GdpRollbackArgsC {
            state: [CuDevicePtr; 32],
            qkv: [CuDevicePtr; 32],
            a_raw: [CuDevicePtr; 32],
            b_raw: [CuDevicePtr; 32],
            a_log: [CuDevicePtr; 32],
            dt_bias: [CuDevicePtr; 32],
            n_layers: u32,
            _pad: u32,
        }
        for chunk in layers.chunks(32) {
            let mut a = GdpRollbackArgsC {
                state: [0; 32],
                qkv: [0; 32],
                a_raw: [0; 32],
                b_raw: [0; 32],
                a_log: [0; 32],
                dt_bias: [0; 32],
                n_layers: chunk.len() as u32,
                _pad: 0,
            };
            for (i, &(st, qkv, ar, br, al, db)) in chunk.iter().enumerate() {
                a.state[i] = self.dev_ptr(st)?;
                a.qkv[i] = self.dev_ptr(qkv)?;
                a.a_raw[i] = self.dev_ptr(ar)?;
                a.b_raw[i] = self.dev_ptr(br)?;
                a.a_log[i] = self.dev_ptr(al)?;
                a.dt_bias[i] = self.dev_ptr(db)?;
            }
            let (mut nh, mut np, mut dlb, mut r) = (
                num_heads as u32,
                num_householder as u32,
                decay_lower_bound,
                rows as u32,
            );
            let nl = a.n_layers;
            let mut args = [arg(&mut a), arg(&mut nh), arg(&mut np), arg(&mut dlb), arg(&mut r)];
            self.launch(
                self.kernels.nemochonk_gdp_recurrent_rollback_batch_f32,
                (nh, 4, nl),
                128,
                &mut args,
                stream,
                "nemochonk_gdp_recurrent_rollback_batch_f32",
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_gdp_rmsnorm_gated(
        &self,
        out: DeviceBuf,
        o_in: DeviceBuf,
        z_gate: DeviceBuf,
        weight: DeviceBuf,
        num_heads: usize,
        head_dim: usize,
        rows: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || num_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let (mut po, mut poi, mut pz, mut pw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(o_in)?,
            self.dev_ptr(z_gate)?,
            self.dev_ptr(weight)?,
        );
        let (mut nh, mut hd, mut r, mut ep) = (num_heads as u32, head_dim as u32, rows as u32, eps);
        let mut args = [arg(&mut po), arg(&mut poi), arg(&mut pz), arg(&mut pw), arg(&mut nh), arg(&mut hd), arg(&mut r), arg(&mut ep)];
        let gx = ((rows * num_heads).div_ceil(4) as u32).max(1);
        self.launch(
            self.kernels.nemochonk_gdp_rmsnorm_gated_f32,
            (gx, 1, 1),
            128,
            &mut args,
            stream,
            "nemochonk_gdp_rmsnorm_gated_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_layernorm(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        weight: DeviceBuf,
        bias: DeviceBuf,
        rows: usize,
        dim: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || dim == 0 {
            return Ok(());
        }
        let (mut po, mut px, mut pw, mut pb) = (
            self.dev_ptr(out)?,
            self.dev_ptr(x)?,
            self.dev_ptr(weight)?,
            self.dev_ptr(bias)?,
        );
        let (mut r, mut d, mut ep) = (rows as u32, dim as u32, eps);
        let mut args = [arg(&mut po), arg(&mut px), arg(&mut pw), arg(&mut pb), arg(&mut r), arg(&mut d), arg(&mut ep)];
        if dim <= 128 {
            self.launch(
                self.kernels.nemochonk_layernorm_warp_f32,
                (rows.div_ceil(4) as u32, 1, 1),
                128,
                &mut args,
                stream,
                "nemochonk_layernorm_warp_f32",
            )
        } else {
            self.launch(
                self.kernels.nemochonk_layernorm_f32,
                (r, 1, 1),
                256,
                &mut args,
                stream,
                "nemochonk_layernorm_f32",
            )
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_kv_store(
        &self,
        k_cache: DeviceBuf,
        k_scales: DeviceBuf,
        v_cache: DeviceBuf,
        v_scales: DeviceBuf,
        ik_cache: DeviceBuf,
        k_in: DeviceBuf,
        v_in: DeviceBuf,
        ik_raw: DeviceBuf,
        k_ln_w: DeviceBuf,
        k_ln_b: DeviceBuf,
        page_table: DeviceBuf,
        pos0: usize,
        rows: usize,
        ln_eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let (mut pkc, mut pks, mut pvc, mut pvs, mut pikc) = (
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?,
            self.dev_ptr(v_scales)?,
            self.dev_ptr(ik_cache)?,
        );
        let (mut pki, mut pvi, mut pikr, mut plw, mut plb, mut ppt) = (
            self.dev_ptr(k_in)?,
            self.dev_ptr(v_in)?,
            self.dev_ptr(ik_raw)?,
            self.dev_ptr(k_ln_w)?,
            self.dev_ptr(k_ln_b)?,
            self.dev_ptr(page_table)?,
        );
        let (mut p0, mut r, mut ep) = (pos0 as u32, rows as u32, ln_eps);
        let mut args = [
            arg(&mut pkc), arg(&mut pks), arg(&mut pvc), arg(&mut pvs), arg(&mut pikc),
            arg(&mut pki), arg(&mut pvi), arg(&mut pikr), arg(&mut plw), arg(&mut plb), arg(&mut ppt),
            arg(&mut p0), arg(&mut r), arg(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_dsa_kv_store_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_dsa_kv_store_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_indexer_topk(
        &self,
        scores_scratch: DeviceBuf,
        topk_indices_out: DeviceBuf,
        q_idx: DeviceBuf,
        w_idx_raw: DeviceBuf,
        ik_cache: DeviceBuf,
        page_table: DeviceBuf,
        pos0: usize,
        rows: usize,
        score_stride: usize,
        topk: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || topk == 0 || pos0 + rows <= topk {
            return Ok(());
        }
        let (mut psc, mut ptk, mut pq, mut pw, mut pik, mut ppt) = (
            self.dev_ptr(scores_scratch)?,
            self.dev_ptr(topk_indices_out)?,
            self.dev_ptr(q_idx)?,
            self.dev_ptr(w_idx_raw)?,
            self.dev_ptr(ik_cache)?,
            self.dev_ptr(page_table)?,
        );
        let (mut p0, mut r, mut ss, mut tk) = (pos0 as u32, rows as u32, score_stride as u32, topk as u32);
        let mut sargs = [
            arg(&mut psc), arg(&mut pq), arg(&mut pw), arg(&mut pik), arg(&mut ppt),
            arg(&mut p0), arg(&mut r), arg(&mut ss), arg(&mut tk),
        ];
        // All default CUDA targets support m16n8k16. Keep the scalar path for
        // decode, small speculative batches and modules without the tiled kernel.
        let (score, grid, name) = match self.kernels.nemochonk_dsa_indexer_score_mma_f32 {
            Some(f) if rows >= 8 => (
                Some(f),
                ((pos0 + rows).div_ceil(128) as u32, r.div_ceil(8), 1),
                "nemochonk_dsa_indexer_score_mma_f32",
            ),
            _ => (
                self.kernels.nemochonk_dsa_indexer_score_f32,
                ((pos0 + rows).div_ceil(32) as u32, r, 1),
                "nemochonk_dsa_indexer_score_f32",
            ),
        };
        self.launch(score, grid, 256, &mut sargs, stream, name)?;
        let mut targs = [arg(&mut ptk), arg(&mut psc), arg(&mut p0), arg(&mut r), arg(&mut ss), arg(&mut tk)];
        // Older external modules use a single histogram with a fixed 256-thread launch.
        let (select, threads) = match self.kernels.nemochonk_dsa_indexer_topk_1024_f32 {
            Some(f) => (Some(f), 1024),
            None => (self.kernels.nemochonk_dsa_indexer_topk_f32, 256),
        };
        self.launch(select, (r, 1, 1), threads, &mut targs, stream, "nemochonk_dsa_indexer_topk_f32")
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_dsa_mqa_attn(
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
        page_table: DeviceBuf,
        topk_indices: Option<DeviceBuf>,
        n_q_heads: usize,
        pos0: usize,
        rows: usize,
        topk: usize,
        num_splits: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || n_q_heads == 0 {
            return Ok(());
        }
        let mut ns = num_splits.clamp(1, 128) as u32;
        let (mut pout, mut ppo, mut ppm, mut ppl, mut pq) = (
            self.dev_ptr(out)?,
            self.dev_ptr(part_o)?,
            self.dev_ptr(part_m)?,
            self.dev_ptr(part_l)?,
            self.dev_ptr(q)?,
        );
        let (mut pkc, mut pks, mut pvc, mut pvs, mut ppt, mut ptk) = (
            self.dev_ptr(k_cache)?,
            self.dev_ptr(k_scales)?,
            self.dev_ptr(v_cache)?,
            self.dev_ptr(v_scales)?,
            self.dev_ptr(page_table)?,
            self.opt_dev_ptr(topk_indices)?,
        );
        let (mut nq, mut p0, mut r, mut tk) = (n_q_heads as u32, pos0 as u32, rows as u32, topk as u32);
        let mut args = [
            arg(&mut pout), arg(&mut ppo), arg(&mut ppm), arg(&mut ppl), arg(&mut pq),
            arg(&mut pkc), arg(&mut pks), arg(&mut pvc), arg(&mut pvs), arg(&mut ppt), arg(&mut ptk),
            arg(&mut nq), arg(&mut p0), arg(&mut r), arg(&mut tk), arg(&mut ns),
        ];
        let gy = (n_q_heads.div_ceil(16) as u32).max(1);
        self.launch(
            self.kernels.nemochonk_dsa_mqa_attn_wmma_f32,
            (r, gy, ns),
            128,
            &mut args,
            stream,
            "nemochonk_dsa_mqa_attn_wmma_f32",
        )?;
        if ns > 1 {
            let mut rargs = [
                arg(&mut pout), arg(&mut ppo), arg(&mut ppm), arg(&mut ppl),
                arg(&mut nq), arg(&mut r), arg(&mut ns),
            ];
            self.launch(
                self.kernels.nemochonk_dsa_mqa_attn_reduce_f32,
                (nq, r, 1),
                64,
                &mut rargs,
                stream,
                "nemochonk_dsa_mqa_attn_reduce_f32",
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_router_topk10(
        &self,
        route: DeviceBuf,
        logits: DeviceBuf,
        router_biases: DeviceBuf,
        routed_scale: f32,
        bias_in_logit_space: bool,
        num_experts: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        if num_experts < 10 || num_experts > 1024 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_router_topk10: unsupported num_experts={num_experts}"
            )));
        }
        let (mut pr, mut pl, mut pb) = (
            self.dev_ptr(route)?,
            self.dev_ptr(logits)?,
            self.dev_ptr(router_biases)?,
        );
        let (mut rs, mut bl, mut ne, mut r) = (
            routed_scale,
            u32::from(bias_in_logit_space),
            num_experts as u32,
            rows as u32,
        );
        let mut args = [arg(&mut pr), arg(&mut pl), arg(&mut pb), arg(&mut rs), arg(&mut bl), arg(&mut ne), arg(&mut r)];
        self.launch(
            self.kernels.nemochonk_router_topk10_f32,
            (rows.div_ceil(4) as u32, 1, 1),
            128,
            &mut args,
            stream,
            "nemochonk_router_topk10_f32",
        )
    }

    fn pinned_device_address(&self, buf: PinnedBuf) -> Option<u64> {
        self.bind();
        let (ptr, _) = self.pinned_ptr(buf).ok()?;
        let mut addr = 0;
        let code = unsafe {
            (self.rt.cu_mem_host_get_device_pointer)(&mut addr, ptr.cast(), 0)
        };
        (code == 0 && addr != 0).then_some(addr)
    }

    fn nemochonk_plan_rescue(&self, p: smalltide_core::backend::NemoChonkRescue, stream: Stream) -> Result<()> {
        if !(1..=8).contains(&p.rows) || p.percent > 100 || p.slab_bytes == 0
            || p.slab_bytes % 16 != 0 || p.host_slabs.size_bytes < 512 * 8
            || p.resident.size_bytes < 512 * 4 || p.merged.size_bytes < 512 * 4
            || p.plan.size_bytes < 81 * 8 || p.route.size_bytes < p.rows * 80
        {
            return Err(SmallTideError::Unsupported("invalid NemoChonk rescue geometry".into()));
        }
        let (mut merged, mut plan, mut route) = (
            self.dev_ptr(p.merged)?, self.dev_ptr(p.plan)?, self.dev_ptr(p.route)?,
        );
        let (mut resident, mut slabs) = (self.dev_ptr(p.resident)?, self.dev_ptr(p.host_slabs)?);
        let (mut rows, mut first, mut cap, mut pct) = (
            p.rows as u32, p.first_slot as u32, (p.ring.size_bytes / p.slab_bytes) as u32, p.percent,
        );
        let mut args = [
            arg(&mut merged), arg(&mut plan), arg(&mut route), arg(&mut resident), arg(&mut slabs),
            arg(&mut rows), arg(&mut first), arg(&mut cap), arg(&mut pct),
        ];
        self.launch(self.kernels.nemochonk_plan_rescue, (1, 1, 1), 512, &mut args, stream, "nemochonk_plan_rescue")
    }

    fn nemochonk_stage_rescue(&self, p: smalltide_core::backend::NemoChonkRescue, stream: Stream) -> Result<()> {
        let (mut dst, mut plan) = (self.dev_ptr(p.ring)?, self.dev_ptr(p.plan)?);
        let mut vecs = (p.slab_bytes / 16) as u32;
        let mut args = [arg(&mut dst), arg(&mut plan), arg(&mut vecs)];
        self.launch(self.kernels.nemochonk_stage_rescue, (64, 1, 1), 256, &mut args, stream, "nemochonk_stage_rescue")
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_doorbell_publish(
        &self,
        mapped_ring: DeviceBuf,
        d_mc_vram: Option<DeviceBuf>,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        z_in: DeviceBuf,
        layer: usize,
        rows: usize,
        hidden: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 || hidden > 2048 || hidden % 16 != 0 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_doorbell_publish unavailable (rows={rows}, hidden={hidden})"
            )));
        }
        let (mut pm, mut pmc, mut pr, mut ps, mut pz) = (
            self.dev_ptr(mapped_ring)?,
            self.opt_dev_ptr(d_mc_vram)?,
            self.dev_ptr(route)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(z_in)?,
        );
        let (mut lay, mut nr, mut h, mut sq) = (layer as u32, rows as u32, hidden as u32, step_seq);
        let mut args = [
            arg(&mut pm), arg(&mut pmc), arg(&mut pr), arg(&mut ps), arg(&mut pz),
            arg(&mut lay), arg(&mut nr), arg(&mut h), arg(&mut sq),
        ];
        self.launch(
            self.kernels.nemochonk_doorbell_publish_f32,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_doorbell_publish_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_doorbell_wait_scatter(
        &self,
        moe_tmp: DeviceBuf,
        mapped_ring: DeviceBuf,
        d_mc_vram: Option<DeviceBuf>,
        layer: usize,
        hidden: usize,
        step_seq: u64,
        stream: Stream,
    ) -> Result<()> {
        if hidden > 2048 || hidden % 4 != 0 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_doorbell_wait_scatter unavailable (hidden={hidden})"
            )));
        }
        let (mut pt, mut pm, mut pmc) = (
            self.dev_ptr(moe_tmp)?,
            self.dev_ptr(mapped_ring)?,
            self.opt_dev_ptr(d_mc_vram)?,
        );
        let (mut lay, mut h, mut sq) = (layer as u32, hidden as u32, step_seq);
        let mut args = [arg(&mut pt), arg(&mut pm), arg(&mut pmc), arg(&mut lay), arg(&mut h), arg(&mut sq)];
        self.launch(
            self.kernels.nemochonk_doorbell_wait_scatter_f32,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_doorbell_wait_scatter_f32",
        )
    }

    fn supports_nemochonk_direct_pcie_decode(&self) -> bool {
        true
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_moe_mxfp4_grouped(
        &self,
        mid: DeviceBuf,
        tmp: DeviceBuf,
        z_in: DeviceBuf,
        xscratch: DeviceBuf,
        route: DeviceBuf,
        slot_table: DeviceBuf,
        pool: DeviceBuf,
        desc: DeviceBuf,
        rows: usize,
        params: MoeDispatchParams,
        stream: Stream,
    ) -> Result<()> {
        self.nemochonk_moe_mxfp4_grouped_direct(
            mid, tmp, z_in, xscratch, route, slot_table, pool, desc, None, None, rows, params, stream,
        )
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
        if rows == 0 || params.top_k == 0 {
            return Ok(());
        }
        if params.hidden_size % 32 != 0 || params.intermediate_size % 32 != 0 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_moe_mxfp4_grouped requires H & I multiples of 32 (H={}, I={})",
                params.hidden_size, params.intermediate_size
            )));
        }
        let total_pairs = rows * params.top_k;
        let pairs_bytes = total_pairs * 4;
        if desc.size_bytes < pairs_bytes + 16 {
            return Err(SmallTideError::Backend {
                backend: "cuda",
                message: format!("nemochonk_moe_mxfp4_grouped: desc {}B too small for {total_pairs} pairs", desc.size_bytes),
            });
        }
        let use_direct = host_slabs.is_some();
        let use_p64 = !use_direct
            && rows >= 1024
            && self.kernels.nemochonk_moe_group_512_p64.is_some()
            && self.kernels.nemochonk_moe_w1_mxfp4_p64.is_some()
            && self.kernels.nemochonk_moe_w2_mxfp4_p64.is_some()
            && env_cached("SMALLTIDE_NC_MOE_P64").map_or(true, |v| v.trim() != "0");
        let use_p64_mxf8 = use_p64
            && self.kernels.nemochonk_moe_group_512_p64_mxf8.is_some()
            && self.kernels.nemochonk_moe_w1_mxfp4_p64_mxf8.is_some()
            && self.kernels.nemochonk_moe_w2_mxfp4_p64_mxf8.is_some()
            && env_cached("SMALLTIDE_NC_MOE_MXF8").map_or(true, |v| v.trim() != "0");
        let use_p32 = !use_direct
            && !use_p64
            && rows >= 128
            && self.kernels.nemochonk_moe_group_512_p32.is_some()
            && self.kernels.nemochonk_moe_w1_mxfp4_p32.is_some()
            && env_cached("SMALLTIDE_NC_MOE_P32").map_or(true, |v| v.trim() != "0");
        let avail_work = (desc.size_bytes - pairs_bytes) / 16;
        let worst_work = if use_p64 {
            total_pairs.min(total_pairs / 64 + 512).max(1)
        } else if use_p32 {
            total_pairs.min(total_pairs / 32 + 512).max(1)
        } else {
            total_pairs.min(total_pairs / 16 + 512).max(1)
        };
        let max_work = worst_work.min(avail_work).max(1);
        let n_launch_work = max_work as u32;
        let pairs_off_bytes = max_work * 16;
        let (mut pdesc, mut proute, mut pslot, mut px16, mut pzin) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(route)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(xscratch)?,
            self.dev_ptr(z_in)?,
        );
        let (mut r, mut h, mut tk, mut po_u32, mut mw, mut nlw) = (
            rows as u32,
            params.hidden_size as u32,
            params.top_k as u32,
            (pairs_off_bytes / 4) as u32,
            max_work as u32,
            n_launch_work,
        );
        let n_elems = rows * params.hidden_size;
        let extra_blocks = if use_p64_mxf8 {
            ((n_elems >> 5).div_ceil(16) as u32).min(1024).max(1)
        } else if n_elems > 12288 {
            n_elems.div_ceil(2048) as u32
        } else {
            0
        };
        let mut phost = self.opt_dev_ptr(host_slabs)?;
        let mut phits = self.opt_dev_ptr(hit_counts)?;
        if use_p64_mxf8 || use_p64 || use_p32 {
            let mut gargs = [
                arg(&mut pdesc), arg(&mut proute), arg(&mut pslot), arg(&mut px16), arg(&mut pzin),
                arg(&mut r), arg(&mut h), arg(&mut tk), arg(&mut po_u32), arg(&mut mw), arg(&mut nlw),
            ];
            let (grp_fn, grp_name) = if use_p64_mxf8 {
                (self.kernels.nemochonk_moe_group_512_p64_mxf8, "nemochonk_moe_group_512_p64_mxf8")
            } else if use_p64 {
                (self.kernels.nemochonk_moe_group_512_p64, "nemochonk_moe_group_512_p64")
            } else {
                (self.kernels.nemochonk_moe_group_512_p32, "nemochonk_moe_group_512_p32")
            };
            self.launch(
                grp_fn,
                (1 + extra_blocks, 1, 1),
                512,
                &mut gargs,
                stream,
                grp_name,
            )?;
        } else {
            let mut gargs = [
                arg(&mut pdesc), arg(&mut proute), arg(&mut pslot), arg(&mut px16), arg(&mut pzin),
                arg(&mut r), arg(&mut h), arg(&mut tk), arg(&mut po_u32), arg(&mut mw), arg(&mut nlw),
                arg(&mut phost), arg(&mut phits),
            ];
            self.launch(
                self.kernels.nemochonk_moe_group_512,
                (1 + extra_blocks, 1, 1),
                512,
                &mut gargs,
                stream,
                "nemochonk_moe_group_512",
            )?;
        }

        let (mut pmid, mut ptmp, mut ppool) = (
            self.dev_ptr(mid)?,
            self.dev_ptr(tmp)?,
            self.dev_ptr(pool)?,
        );
        let mut ppairs = pdesc + pairs_off_bytes as u64;
        let (mut stride, mut inter) = (params.expert_stride_bytes as u64, params.intermediate_size as u32);
        if use_p64_mxf8 {
            let mut x_sc_off = (rows * params.hidden_size) as u64;
            let mut mid_sc_off = (total_pairs * params.intermediate_size) as u64;
            let mut w1args = [
                arg(&mut pmid), arg(&mut px16), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
                arg(&mut stride), arg(&mut x_sc_off), arg(&mut mid_sc_off), arg(&mut h), arg(&mut inter), arg(&mut tk),
            ];
            self.launch(
                self.kernels.nemochonk_moe_w1_mxfp4_p64_mxf8,
                (n_launch_work, inter.div_ceil(128), 1),
                256,
                &mut w1args,
                stream,
                "nemochonk_moe_w1_mxfp4_p64_mxf8",
            )?;
            let mut w2args = [
                arg(&mut ptmp), arg(&mut pmid), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
                arg(&mut stride), arg(&mut mid_sc_off), arg(&mut h), arg(&mut inter), arg(&mut tk),
            ];
            return self.launch(
                self.kernels.nemochonk_moe_w2_mxfp4_p64_mxf8,
                (n_launch_work, h.div_ceil(256), 1),
                256,
                &mut w2args,
                stream,
                "nemochonk_moe_w2_mxfp4_p64_mxf8",
            );
        }
        if use_p64 || use_p32 {
            let mut w1args = [
                arg(&mut pmid), arg(&mut px16), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
                arg(&mut stride), arg(&mut h), arg(&mut inter), arg(&mut tk),
            ];
            let (w1_fn, w1_name) = if use_p64 {
                (self.kernels.nemochonk_moe_w1_mxfp4_p64, "nemochonk_moe_w1_mxfp4_p64")
            } else {
                (self.kernels.nemochonk_moe_w1_mxfp4_p32, "nemochonk_moe_w1_mxfp4_p32")
            };
            self.launch(
                w1_fn,
                (n_launch_work, inter.div_ceil(64), 1),
                128,
                &mut w1args,
                stream,
                w1_name,
            )?;
        } else {
            let mut w1args = [
                arg(&mut pmid), arg(&mut px16), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
                arg(&mut stride), arg(&mut h), arg(&mut inter), arg(&mut tk), arg(&mut phost),
            ];
            self.launch(
                self.kernels.nemochonk_moe_w1_mxfp4_grouped,
                (n_launch_work, inter.div_ceil(64), 1),
                128,
                &mut w1args,
                stream,
                "nemochonk_moe_w1_mxfp4_grouped",
            )?;
        }

        let mut w2args = [
            arg(&mut ptmp), arg(&mut pmid), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
            arg(&mut stride), arg(&mut h), arg(&mut inter), arg(&mut tk),
        ];
        if use_p64 {
            return self.launch(
                self.kernels.nemochonk_moe_w2_mxfp4_p64,
                (n_launch_work, h.div_ceil(256), 1),
                256,
                &mut w2args,
                stream,
                "nemochonk_moe_w2_mxfp4_p64",
            );
        }
        if use_p32 && self.kernels.nemochonk_moe_w2_mxfp4_p32.is_some() {
            return self.launch(
                self.kernels.nemochonk_moe_w2_mxfp4_p32,
                (n_launch_work, h.div_ceil(256), 1),
                256,
                &mut w2args,
                stream,
                "nemochonk_moe_w2_mxfp4_p32",
            );
        }
        if rows >= 128 && !use_direct {
            return self.launch(
                self.kernels.nemochonk_moe_w2_mxfp4_prefill,
                (n_launch_work * 4, h.div_ceil(64), 1),
                256,
                &mut w2args,
                stream,
                "nemochonk_moe_w2_mxfp4_prefill",
            );
        }
        let mut w2args_d = [
            arg(&mut ptmp), arg(&mut pmid), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
            arg(&mut stride), arg(&mut h), arg(&mut inter), arg(&mut tk), arg(&mut phost),
        ];
        self.launch(
            self.kernels.nemochonk_moe_w2_mxfp4_grouped,
            (n_launch_work, h.div_ceil(64), 1),
            256,
            &mut w2args_d,
            stream,
            "nemochonk_moe_w2_mxfp4_grouped",
        )
    }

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
        self.nemochonk_router_moe_mxfp4_grouped_direct(
            mid, tmp, z_in, xscratch, route, router_logits, router_biases,
            routed_scale, bias_in_logit_space, num_experts, slot_table, pool, desc,
            None, None, rows, params, stream,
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
        if rows == 0 || params.top_k == 0 {
            return Ok(());
        }
        if rows > 16
            || num_experts != 512
            || params.top_k != 10
            || self.kernels.nemochonk_router_topk10_group_512_f32.is_none()
        {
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
            return self.nemochonk_moe_mxfp4_grouped_direct(
                mid, tmp, z_in, xscratch, route, slot_table, pool, desc,
                host_slabs, hit_counts, rows, params, stream,
            );
        }
        if params.hidden_size % 32 != 0 || params.intermediate_size % 32 != 0 {
            return Err(SmallTideError::Unsupported(format!(
                "nemochonk_router_moe_mxfp4_grouped requires H & I multiples of 32 (H={}, I={})",
                params.hidden_size, params.intermediate_size
            )));
        }
        let total_pairs = rows * params.top_k;
        let pairs_bytes = total_pairs * 4;
        if desc.size_bytes < pairs_bytes + 16 {
            return Err(SmallTideError::Backend {
                backend: "cuda",
                message: format!("nemochonk_router_moe_mxfp4_grouped: desc {}B too small for {total_pairs} pairs", desc.size_bytes),
            });
        }
        let avail_work = (desc.size_bytes - pairs_bytes) / 16;
        let worst_work = total_pairs.min(total_pairs / 16 + 512).max(1);
        let max_work = worst_work.min(avail_work).max(1);
        let n_launch_work = max_work as u32;
        let pairs_off_bytes = max_work * 16;

        let (mut pdesc, mut proute, mut px16, mut plogits, mut pbiases, mut pslot, mut pzin) = (
            self.dev_ptr(desc)?,
            self.dev_ptr(route)?,
            self.dev_ptr(xscratch)?,
            self.dev_ptr(router_logits)?,
            self.dev_ptr(router_biases)?,
            self.dev_ptr(slot_table)?,
            self.dev_ptr(z_in)?,
        );
        let (mut sc_f, mut bls, mut r, mut h, mut po_u32, mut mw, mut nlw) = (
            routed_scale,
            u32::from(bias_in_logit_space),
            rows as u32,
            params.hidden_size as u32,
            (pairs_off_bytes / 4) as u32,
            max_work as u32,
            n_launch_work,
        );
        let mut phost = self.opt_dev_ptr(host_slabs)?;
        let mut phits = self.opt_dev_ptr(hit_counts)?;
        let mut gargs = [
            arg(&mut pdesc), arg(&mut proute), arg(&mut px16), arg(&mut plogits),
            arg(&mut pbiases), arg(&mut pslot), arg(&mut pzin),
            arg(&mut sc_f), arg(&mut bls), arg(&mut r), arg(&mut h),
            arg(&mut po_u32), arg(&mut mw), arg(&mut nlw),
            arg(&mut phost), arg(&mut phits),
        ];
        self.launch(
            self.kernels.nemochonk_router_topk10_group_512_f32,
            (1, 1, 1),
            512,
            &mut gargs,
            stream,
            "nemochonk_router_topk10_group_512_f32",
        )?;

        let (mut pmid, mut ptmp, mut ppool) = (
            self.dev_ptr(mid)?,
            self.dev_ptr(tmp)?,
            self.dev_ptr(pool)?,
        );
        let mut ppairs = pdesc + pairs_off_bytes as u64;
        let (mut stride, mut inter, mut tk) = (
            params.expert_stride_bytes as u64,
            params.intermediate_size as u32,
            params.top_k as u32,
        );
        let bm_off = (pairs_off_bytes + pairs_bytes).next_multiple_of(64);
        let use_bm = rows <= 8
            && params.intermediate_size == 4096
            && desc.size_bytes >= bm_off + max_work * 512
            && self.kernels.nemochonk_moe_w1_mxfp4_grouped_bm.is_some()
            && self.kernels.nemochonk_moe_w2_mxfp4_grouped_bm.is_some()
            && env_cached("SMALLTIDE_MOE_W2_BM").map_or(true, |v| v.trim() != "0");
        if use_bm {
            let mut pbm = pdesc + bm_off as u64;
            let mut eps = sparse_w2_eps();
            let mut w1args = [
                arg(&mut pmid), arg(&mut px16), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
                arg(&mut pbm), arg(&mut stride), arg(&mut h), arg(&mut inter), arg(&mut tk), arg(&mut eps),
                arg(&mut phost),
            ];
            self.launch(
                self.kernels.nemochonk_moe_w1_mxfp4_grouped_bm,
                (n_launch_work, inter.div_ceil(64), 1),
                128,
                &mut w1args,
                stream,
                "nemochonk_moe_w1_mxfp4_grouped_bm",
            )?;
            let mut w2args = [
                arg(&mut ptmp), arg(&mut pmid), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
                arg(&mut pbm), arg(&mut stride), arg(&mut h), arg(&mut inter), arg(&mut tk),
                arg(&mut phost),
            ];
            return self.launch(
                self.kernels.nemochonk_moe_w2_mxfp4_grouped_bm,
                (n_launch_work, h.div_ceil(64), 1),
                256,
                &mut w2args,
                stream,
                "nemochonk_moe_w2_mxfp4_grouped_bm",
            );
        }
        let mut w1args = [
            arg(&mut pmid), arg(&mut px16), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
            arg(&mut stride), arg(&mut h), arg(&mut inter), arg(&mut tk), arg(&mut phost),
        ];
        self.launch(
            self.kernels.nemochonk_moe_w1_mxfp4_grouped,
            (n_launch_work, inter.div_ceil(64), 1),
            128,
            &mut w1args,
            stream,
            "nemochonk_moe_w1_mxfp4_grouped",
        )?;

        let mut w2args = [
            arg(&mut ptmp), arg(&mut pmid), arg(&mut ppool), arg(&mut pdesc), arg(&mut ppairs),
            arg(&mut stride), arg(&mut h), arg(&mut inter), arg(&mut tk), arg(&mut phost),
        ];
        self.launch(
            self.kernels.nemochonk_moe_w2_mxfp4_grouped,
            (n_launch_work, h.div_ceil(64), 1),
            256,
            &mut w2args,
            stream,
            "nemochonk_moe_w2_mxfp4_grouped",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_moe_reduce_norm(
        &self,
        out: DeviceBuf,
        tmp: DeviceBuf,
        route: DeviceBuf,
        renorm_slot_table: Option<DeviceBuf>,
        norm_w: DeviceBuf,
        rows: usize,
        hidden: usize,
        top_k: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut po, mut pt, mut pr, mut prst, mut pnw) = (
            self.dev_ptr(out)?,
            self.dev_ptr(tmp)?,
            self.dev_ptr(route)?,
            self.opt_dev_ptr(renorm_slot_table)?,
            self.dev_ptr(norm_w)?,
        );
        let (mut r, mut h, mut tk, mut ep) = (rows as u32, hidden as u32, top_k as u32, eps);
        let mut args = [
            arg(&mut po), arg(&mut pt), arg(&mut pr), arg(&mut prst), arg(&mut pnw),
            arg(&mut r), arg(&mut h), arg(&mut tk), arg(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_moe_reduce_norm_f32,
            (r, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_moe_reduce_norm_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_mtp_input_norm_cat(
        &self,
        out_cat: DeviceBuf,
        emb_in: DeviceBuf,
        h_in: DeviceBuf,
        norm_e_w: DeviceBuf,
        norm_h_w: DeviceBuf,
        rows: usize,
        hidden: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut poc, mut pe, mut ph, mut pnew, mut pnhw) = (
            self.dev_ptr(out_cat)?,
            self.dev_ptr(emb_in)?,
            self.dev_ptr(h_in)?,
            self.dev_ptr(norm_e_w)?,
            self.dev_ptr(norm_h_w)?,
        );
        let (mut r, mut h, mut ep) = (rows as u32, hidden as u32, eps);
        let mut args = [
            arg(&mut poc), arg(&mut pe), arg(&mut ph), arg(&mut pnew), arg(&mut pnhw),
            arg(&mut r), arg(&mut h), arg(&mut ep),
        ];
        self.launch(
            self.kernels.nemochonk_mtp_input_norm_cat_f32,
            (2, r, 1),
            256,
            &mut args,
            stream,
            "nemochonk_mtp_input_norm_cat_f32",
        )
    }

    fn supports_nemochonk_zero_sync_draft(&self) -> bool {
        self.kernels.nemochonk_embed_from_dev_id_bf16.is_some()
            && self.kernels.nemochonk_sample_filtered_topp_minp.is_some()
            && env_cached("SMALLTIDE_ZERO_SYNC_DRAFT").map_or(true, |v| v.trim() != "0")
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_embed_from_dev_id_bf16(
        &self,
        out: DeviceBuf,
        emb_bf16: DeviceBuf,
        token_ids: DeviceBuf,
        count: usize,
        hidden: usize,
        vocab_cap: usize,
        stream: Stream,
    ) -> Result<()> {
        if count == 0 || hidden == 0 {
            return Ok(());
        }
        let (mut po, mut pe, mut pt) = (
            self.dev_ptr(out)?,
            self.dev_ptr(emb_bf16)?,
            self.dev_ptr(token_ids)?,
        );
        let (mut c, mut h, mut vc) = (count as u32, hidden as u32, vocab_cap as u32);
        let mut args = [arg(&mut po), arg(&mut pe), arg(&mut pt), arg(&mut c), arg(&mut h), arg(&mut vc)];
        self.launch(
            self.kernels.nemochonk_embed_from_dev_id_bf16,
            (c, hidden.div_ceil(1024) as u32, 1),
            256,
            &mut args,
            stream,
            "nemochonk_embed_from_dev_id_bf16",
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn nemochonk_sample_filtered_topp_minp(
        &self,
        out_token: DeviceBuf,
        out_q_slot: DeviceBuf,
        in_cnt: DeviceBuf,
        in_ids: DeviceBuf,
        in_vals: DeviceBuf,
        logits_fallback: DeviceBuf,
        vocab: usize,
        cap: usize,
        inv_t: f32,
        top_p: f32,
        top_k: usize,
        min_p: f32,
        uniform_u: f32,
        stream: Stream,
    ) -> Result<()> {
        let (mut pt, mut pq, mut pc, mut pi, mut pv, mut pl) = (
            self.dev_ptr(out_token)?,
            self.dev_ptr(out_q_slot)?,
            self.dev_ptr(in_cnt)?,
            self.dev_ptr(in_ids)?,
            self.dev_ptr(in_vals)?,
            self.dev_ptr(logits_fallback)?,
        );
        let (mut vv, mut cc, mut it, mut tp, mut tk, mut mp, mut uu) = (
            vocab as u32,
            cap as u32,
            inv_t,
            top_p,
            top_k as u32,
            min_p,
            uniform_u,
        );
        let mut args = [
            arg(&mut pt), arg(&mut pq), arg(&mut pc), arg(&mut pi), arg(&mut pv), arg(&mut pl),
            arg(&mut vv), arg(&mut cc), arg(&mut it), arg(&mut tp), arg(&mut tk), arg(&mut mp), arg(&mut uu),
        ];
        self.launch(
            self.kernels.nemochonk_sample_filtered_topp_minp,
            (1, 1, 1),
            256,
            &mut args,
            stream,
            "nemochonk_sample_filtered_topp_minp",
        )
    }
}

impl CudaBackend {
    /// 128-point normalized Sylvester Walsh-Hadamard transform on `[rows, dim]` `f32`,
    /// with optional FP16 pre-scale (`suh`) and/or post-scale (`svh`). Supports in-place (`out == input`).
    pub fn had_r_128_f32(
        &self,
        out: DeviceBuf,
        input: DeviceBuf,
        pre_scale_f16: Option<DeviceBuf>,
        post_scale_f16: Option<DeviceBuf>,
        dim: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        debug_assert_eq!(dim % 128, 0);
        let (mut o, mut inp) = (self.dev_ptr(out)?, self.dev_ptr(input)?);
        let mut pre = self.opt_dev_ptr(pre_scale_f16)?;
        let mut post = self.opt_dev_ptr(post_scale_f16)?;
        let (mut d, mut r) = (dim as u32, rows as u32);
        let mut args = [arg(&mut o), arg(&mut inp), arg(&mut pre), arg(&mut post), arg(&mut d), arg(&mut r)];
        self.launch(
            self.kernels.had_r_128_f32,
            ((dim / 128) as u32, r, 1),
            32,
            &mut args,
            stream,
            "had_r_128_f32",
        )
    }

    /// Zero-unpack EXL3 4bpw GEMV: `y_h[rows, n_dim] = x_h[rows, k_dim] @ W_trellis`.
    /// `cb`: `0` = 3INST, `1` = MCG (`0xCBAC1FED`), `2` = MUL1 (`0x83DCD12D`).
    pub fn exl3_4bpw_gemv_f32(
        &self,
        y_h: DeviceBuf,
        x_h: DeviceBuf,
        trellis: DeviceBuf,
        k_dim: usize,
        n_dim: usize,
        rows: usize,
        cb: u32,
        stream: Stream,
    ) -> Result<()> {
        debug_assert_eq!(k_dim % 16, 0);
        debug_assert_eq!(n_dim % 16, 0);
        let (mut y, mut x, mut tr) = (self.dev_ptr(y_h)?, self.dev_ptr(x_h)?, self.dev_ptr(trellis)?);
        let (mut k, mut n, mut r, mut c) = (k_dim as u32, n_dim as u32, rows as u32, cb);
        let mut args = [arg(&mut y), arg(&mut x), arg(&mut tr), arg(&mut k), arg(&mut n), arg(&mut r), arg(&mut c)];
        let n_tiles = (n_dim / 16) as u32;
        self.launch(
            self.kernels.exl3_4bpw_gemv_f32,
            (n_tiles, r, 1),
            32,
            &mut args,
            stream,
            "exl3_4bpw_gemv_f32",
        )
    }

    /// Zero-unpack EXL3 multi-bpw GEMV (`bpw in {2, 3, 4, 5, 6}`): `y_h = x_h @ W_trellis`.
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_bpw_gemv_f32(
        &self,
        y_h: DeviceBuf,
        x_h: DeviceBuf,
        trellis: DeviceBuf,
        k_dim: usize,
        n_dim: usize,
        rows: usize,
        cb: u32,
        bpw: u32,
        stream: Stream,
    ) -> Result<()> {
        debug_assert_eq!(k_dim % 16, 0);
        debug_assert_eq!(n_dim % 16, 0);
        let (mut y, mut x, mut tr) = (self.dev_ptr(y_h)?, self.dev_ptr(x_h)?, self.dev_ptr(trellis)?);
        let (mut k, mut n, mut r, mut c, mut b) = (k_dim as u32, n_dim as u32, rows as u32, cb, bpw);
        let mut args = [
            arg(&mut y),
            arg(&mut x),
            arg(&mut tr),
            arg(&mut k),
            arg(&mut n),
            arg(&mut r),
            arg(&mut c),
            arg(&mut b),
        ];
        let n_tiles = (n_dim / 16) as u32;
        self.launch(
            self.kernels.exl3_bpw_gemv_f32,
            (n_tiles, r, 1),
            32,
            &mut args,
            stream,
            "exl3_bpw_gemv_f32",
        )
    }

    /// Reconstructs `[K/16, N/16, bpw*16]` i16 EXL3 trellis tiles (`bpw in {2, 3, 4, 5, 6}`) to row-major `[K, N]` FP16.
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_bpw_reconstruct_f16(
        &self,
        w_out_f16: DeviceBuf,
        trellis: DeviceBuf,
        k_dim: usize,
        n_dim: usize,
        cb: u32,
        bpw: u32,
        stream: Stream,
    ) -> Result<()> {
        debug_assert_eq!(k_dim % 16, 0);
        debug_assert_eq!(n_dim % 16, 0);
        let (mut w, mut tr) = (self.dev_ptr(w_out_f16)?, self.dev_ptr(trellis)?);
        let (mut k, mut n, mut c, mut b) = (k_dim as u32, n_dim as u32, cb, bpw);
        let mut args = [arg(&mut w), arg(&mut tr), arg(&mut k), arg(&mut n), arg(&mut c), arg(&mut b)];
        self.launch(
            self.kernels.exl3_bpw_reconstruct_f16,
            ((n_dim / 16) as u32, (k_dim / 16) as u32, 1),
            32,
            &mut args,
            stream,
            "exl3_bpw_reconstruct_f16",
        )
    }

    /// Reconstructs `[K/16, N/16, 64]` i16 EXL3 4bpw trellis tiles to row-major `[K, N]` FP16 (`u16`).
    pub fn exl3_4bpw_reconstruct_f16(
        &self,
        w_out_f16: DeviceBuf,
        trellis: DeviceBuf,
        k_dim: usize,
        n_dim: usize,
        cb: u32,
        stream: Stream,
    ) -> Result<()> {
        debug_assert_eq!(k_dim % 16, 0);
        debug_assert_eq!(n_dim % 16, 0);
        let (mut w, mut tr) = (self.dev_ptr(w_out_f16)?, self.dev_ptr(trellis)?);
        let (mut k, mut n, mut c) = (k_dim as u32, n_dim as u32, cb);
        let mut args = [arg(&mut w), arg(&mut tr), arg(&mut k), arg(&mut n), arg(&mut c)];
        self.launch(
            self.kernels.exl3_4bpw_reconstruct_f16,
            ((n_dim / 16) as u32, (k_dim / 16) as u32, 1),
            32,
            &mut args,
            stream,
            "exl3_4bpw_reconstruct_f16",
        )
    }

    /// Fused indirect EXL3 4bpw MoE decode across `top_k` routed experts using TideLM `slot_table`.
    /// Any `slot_table[topk_ids[k]] == 0xFFFF_FFFF` is skipped cleanly (for overlapped CPU RAM-tier execution).
    ///
    /// Scratch sizes (`f32`):
    /// - `x_had`:     `2 * top_k * hidden_size * 4` bytes
    /// - `gate_up_h`: `2 * top_k * intermediate_size * 4` bytes
    /// - `mid_had`:   `top_k * intermediate_size * 4` bytes
    /// - `down_h`:    `top_k * hidden_size * 4` bytes
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_4bpw_moe_indirect_decode(
        &self,
        out: DeviceBuf,
        x: DeviceBuf,
        x_had: DeviceBuf,
        gate_up_h: DeviceBuf,
        mid_had: DeviceBuf,
        down_h: DeviceBuf,
        expert_pool: DeviceBuf,
        slot_table: DeviceBuf,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        slab_stride_bytes: u64,
        hidden_size: usize,
        intermediate_size: usize,
        top_k: usize,
        swiglu_limit: f32,
        accumulate: bool,
        stream: Stream,
    ) -> Result<()> {
        debug_assert_eq!(hidden_size % 128, 0);
        debug_assert_eq!(intermediate_size % 128, 0);
        let mut p_out = self.dev_ptr(out)?;
        let mut p_x = self.dev_ptr(x)?;
        let mut p_xh = self.dev_ptr(x_had)?;
        let mut p_gu = self.dev_ptr(gate_up_h)?;
        let mut p_mh = self.dev_ptr(mid_had)?;
        let mut p_dh = self.dev_ptr(down_h)?;
        let mut p_pool = self.dev_ptr(expert_pool)?;
        let mut p_slots = self.dev_ptr(slot_table)?;
        let mut p_ids = self.dev_ptr(topk_ids)?;
        let mut p_wts = self.dev_ptr(topk_weights)?;
        let mut stride = slab_stride_bytes;
        let mut h = hidden_size as u32;
        let mut inter = intermediate_size as u32;
        let mut tk = top_k as u32;
        let mut lim = swiglu_limit;
        let mut acc = if accumulate { 1u32 } else { 0u32 };

        // Stage 1: prep x_had for gate & up
        {
            let mut args = [
                arg(&mut p_xh),
                arg(&mut p_x),
                arg(&mut p_pool),
                arg(&mut p_slots),
                arg(&mut p_ids),
                arg(&mut stride),
                arg(&mut h),
                arg(&mut tk),
            ];
            self.launch(
                self.kernels.exl3_moe_prep_x_indirect,
                (h / 128, tk * 2, 1),
                32,
                &mut args,
                stream,
                "exl3_moe_prep_x_indirect",
            )?;
        }

        // Stage 2: gate & up EXL3 4bpw GEMV
        {
            let mut args = [
                arg(&mut p_gu),
                arg(&mut p_xh),
                arg(&mut p_pool),
                arg(&mut p_slots),
                arg(&mut p_ids),
                arg(&mut stride),
                arg(&mut h),
                arg(&mut inter),
                arg(&mut tk),
            ];
            self.launch(
                self.kernels.exl3_moe_gate_up_indirect,
                (inter / 16, tk * 2, 1),
                32,
                &mut args,
                stream,
                "exl3_moe_gate_up_indirect",
            )?;
        }

        // Stage 3: fused post-Had + svh + clamped SwiGLU + down.suh + pre-Had
        {
            let mut args = [
                arg(&mut p_mh),
                arg(&mut p_gu),
                arg(&mut p_pool),
                arg(&mut p_slots),
                arg(&mut p_ids),
                arg(&mut stride),
                arg(&mut inter),
                arg(&mut tk),
                arg(&mut lim),
            ];
            self.launch(
                self.kernels.exl3_moe_swiglu_prep_down_indirect,
                (inter / 128, tk, 1),
                32,
                &mut args,
                stream,
                "exl3_moe_swiglu_prep_down_indirect",
            )?;
        }

        // Stage 4: down EXL3 4bpw GEMV
        {
            let mut args = [
                arg(&mut p_dh),
                arg(&mut p_mh),
                arg(&mut p_pool),
                arg(&mut p_slots),
                arg(&mut p_ids),
                arg(&mut stride),
                arg(&mut h),
                arg(&mut inter),
                arg(&mut tk),
            ];
            self.launch(
                self.kernels.exl3_moe_down_indirect,
                (h / 16, tk, 1),
                32,
                &mut args,
                stream,
                "exl3_moe_down_indirect",
            )?;
        }

        // Stage 5: post-Had + down.svh + deterministic weighted sum
        {
            let mut args = [
                arg(&mut p_out),
                arg(&mut p_dh),
                arg(&mut p_pool),
                arg(&mut p_slots),
                arg(&mut p_ids),
                arg(&mut p_wts),
                arg(&mut stride),
                arg(&mut h),
                arg(&mut tk),
                arg(&mut acc),
            ];
            self.launch(
                self.kernels.exl3_moe_reduce_indirect,
                (h / 128, 1, 1),
                32,
                &mut args,
                stream,
                "exl3_moe_reduce_indirect",
            )?;
        }

        Ok(())
    }

    /// Exact FP32-activation FP8 GEMV for small speculative verify batches (`2 <= rows <= 8`),
    /// avoiding FP16 WMMA overflow/rounding on BF16-native models like GLM-5.3-Flash!
    /// Set `SMALLTIDE_VERIFY_WMMA=1` to use fast FP16 WMMA Tensor Cores on `rows >= 4`.
    #[allow(clippy::too_many_arguments)]
    pub fn gemv_fp8_rows_f32act(
        &self,
        y: DeviceBuf,
        x: DeviceBuf,
        w_fp8: DeviceBuf,
        row_scales: DeviceBuf,
        rows: usize,
        n_rows: usize,
        k_cols: usize,
        stream: Stream,
    ) -> Result<()> {
        let wmma_min_r: usize = env_cached("SMALLTIDE_VERIFY_WMMA_MIN_ROWS")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| if self.small_rows_split_warps.load(Ordering::Relaxed) > 0 { 2 } else { 4 });
        if rows >= wmma_min_r && env_cached("SMALLTIDE_VERIFY_WMMA").map(|v| v.trim() != "0").unwrap_or(true) {
            return self.gemm_fp8_rows(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream);
        }
        if rows <= 8 && k_cols % 16 == 0 {
            let (mut a, mut b, mut c, mut d) = (
                self.dev_ptr(y)?,
                self.dev_ptr(x)?,
                self.dev_ptr(w_fp8)?,
                self.dev_ptr(row_scales)?,
            );
            let (mut m, mut n, mut k) = (rows as u32, n_rows as u32, k_cols as u32);
            let mut args = [arg(&mut a), arg(&mut b), arg(&mut c), arg(&mut d), arg(&mut m), arg(&mut n), arg(&mut k)];
            return self.launch(
                self.kernels.gemv_fp8_rows,
                (n.div_ceil(4), 1, 1),
                128,
                &mut args,
                stream,
                "gemv_fp8_rows",
            );
        }
        self.gemm_fp8_rows(y, x, w_fp8, row_scales, rows, n_rows, k_cols, stream)
    }

    /// Exact FP32-activation fused multi-segment GEMV for speculative verify (`2 <= rows <= 8`),
    /// bypassing FP16 WMMA while keeping BF16 xstream / exact FP32 `gemv_multi_rows` speed!
    pub fn gemv_multi_rows_f32act(
        &self,
        segs: &[GemvSegment],
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || rows > 8 {
            return self.gemv_multi_rows(segs, rows, stream);
        }
        let wmma_min_r: usize = env_cached("SMALLTIDE_VERIFY_WMMA_MIN_ROWS")
            .and_then(|v| v.trim().parse().ok())
            .unwrap_or_else(|| if self.small_rows_split_warps.load(Ordering::Relaxed) > 0 { 2 } else { 4 });
        if rows >= wmma_min_r && env_cached("SMALLTIDE_VERIFY_WMMA").map(|v| v.trim() != "0").unwrap_or(true) {
            return self.gemv_multi_rows(segs, rows, stream);
        }
        if segs.iter().all(|sg| sg.is_bf16) {
            return self.gemv_multi_rows(segs, rows, stream);
        }
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct SegC {
            w: CuDevicePtr,
            scale: CuDevicePtr,
            x: CuDevicePtr,
            y: CuDevicePtr,
            n_rows: u32,
            k_cols: u32,
            is_f32: u32,
            row_start: u32,
        }
        #[repr(C)]
        struct ArgsC {
            seg: [SegC; 8],
            n_seg: u32,
            total_rows: u32,
        }
        let empty = SegC {
            w: 0, scale: 0, x: 0, y: 0, n_rows: 0, k_cols: 0, is_f32: 0, row_start: u32::MAX,
        };
        for chunk in segs.chunks(8) {
            let mut a = ArgsC { seg: [empty; 8], n_seg: chunk.len() as u32, total_rows: 0 };
            for (i, sg) in chunk.iter().enumerate() {
                a.seg[i] = SegC {
                    w: self.dev_ptr(sg.w)?,
                    scale: self.opt_dev_ptr(sg.row_scales)?,
                    x: self.dev_ptr(sg.x)?,
                    y: self.dev_ptr(sg.y)?,
                    n_rows: sg.n_rows as u32,
                    k_cols: sg.k_cols as u32,
                    is_f32: if sg.is_bf16 { 2 } else { sg.row_scales.is_none() as u32 },
                    row_start: a.total_rows,
                };
                a.total_rows += sg.n_rows as u32;
            }
            let mut rr = rows as u32;
            let mut args = [arg(&mut a), arg(&mut rr)];
            self.launch(
                self.kernels.gemv_multi_rows,
                (a.total_rows.div_ceil(4), 1, 1),
                128,
                &mut args,
                stream,
                "gemv_multi_rows",
            )?;
        }
        Ok(())
    }

    /// Fused 5-launch unique-expert multi-token EXL3 4bpw speculative verify (`2 <= rows <= 8`)!
    /// Dequantizes each unique expert slab (VRAM, Rescue Ring, or Host-Mapped UVA) ONCE across
    /// all `m <= 8` tokens sharing it, saturating all SMs in 5 total launches per layer!
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_4bpw_moe_verify_batch(
        &self,
        out: DeviceBuf,
        x_in: DeviceBuf,
        x_had: DeviceBuf,
        gate_up_h: DeviceBuf,
        mid_had: DeviceBuf,
        down_h: DeviceBuf,
        unique_ptrs: DeviceBuf,
        unique_pair_off: DeviceBuf,
        unique_counts: DeviceBuf,
        pair_unique: DeviceBuf,
        pair_row: DeviceBuf,
        row_pair_ids: DeviceBuf,
        row_pair_wts: DeviceBuf,
        hidden_size: usize,
        intermediate_size: usize,
        rows: usize,
        top_k: usize,
        num_unique: usize,
        num_pairs: usize,
        swiglu_limit: f32,
        accumulate: bool,
        stream: Stream,
    ) -> Result<()> {
        if num_unique == 0 || num_pairs == 0 {
            return Ok(());
        }
        let mut p_out = self.dev_ptr(out)?;
        let mut p_x = self.dev_ptr(x_in)?;
        let mut p_xh = self.dev_ptr(x_had)?;
        let mut p_gu = self.dev_ptr(gate_up_h)?;
        let mut p_mh = self.dev_ptr(mid_had)?;
        let mut p_dh = self.dev_ptr(down_h)?;
        let mut p_uptrs = self.dev_ptr(unique_ptrs)?;
        let mut p_upoff = self.dev_ptr(unique_pair_off)?;
        let mut p_ucnt = self.dev_ptr(unique_counts)?;
        let mut p_pu = self.dev_ptr(pair_unique)?;
        let mut p_pr = self.dev_ptr(pair_row)?;
        let mut p_rpids = self.dev_ptr(row_pair_ids)?;
        let mut p_rpwts = self.dev_ptr(row_pair_wts)?;
        let mut h = hidden_size as u32;
        let mut inter = intermediate_size as u32;
        let mut r = rows as u32;
        let mut tk = top_k as u32;
        let mut nu = num_unique as u32;
        let mut np = num_pairs as u32;
        let mut lim = swiglu_limit;
        let mut acc_flag: u32 = if accumulate { 1 } else { 0 };
        let mut null_counts: CuDevicePtr = 0;

        let use_wmma = self.kernels.exl3_verify_prep_x_f16.is_some()
            && self.kernels.exl3_verify_gate_up_wmma.is_some()
            && self.kernels.exl3_verify_swiglu_prep_down_f16.is_some()
            && self.kernels.exl3_verify_down_wmma.is_some()
            && env_cached("SMALLTIDE_EXL3_VERIFY_WMMA").map(|v| v.trim() != "0").unwrap_or(true);
        let (k_prep, n_prep, k_gu, n_gu, k_sw, n_sw, k_dn, n_dn) = if use_wmma {
            (
                self.kernels.exl3_verify_prep_x_f16, "exl3_verify_prep_x_f16",
                self.kernels.exl3_verify_gate_up_wmma, "exl3_verify_gate_up_wmma",
                self.kernels.exl3_verify_swiglu_prep_down_f16, "exl3_verify_swiglu_prep_down_f16",
                self.kernels.exl3_verify_down_wmma, "exl3_verify_down_wmma",
            )
        } else {
            (
                self.kernels.exl3_verify_prep_x, "exl3_verify_prep_x",
                self.kernels.exl3_verify_gate_up, "exl3_verify_gate_up",
                self.kernels.exl3_verify_swiglu_prep_down, "exl3_verify_swiglu_prep_down",
                self.kernels.exl3_verify_down, "exl3_verify_down",
            )
        };

        // Stage 1: prep_x across all P pairs (gate & up)
        {
            let mut args = [
                arg(&mut p_xh),
                arg(&mut p_x),
                arg(&mut p_uptrs),
                arg(&mut p_pu),
                arg(&mut p_pr),
                arg(&mut h),
                arg(&mut np),
                arg(&mut null_counts),
            ];
            self.launch(
                k_prep,
                ((h / 128).div_ceil(4), np * 2, 1),
                128,
                &mut args,
                stream,
                n_prep,
            )?;
        }
        // Stage 2: unique-expert multi-token gate & up GEMM
        {
            let mut args = [
                arg(&mut p_gu),
                arg(&mut p_xh),
                arg(&mut p_uptrs),
                arg(&mut p_upoff),
                arg(&mut p_ucnt),
                arg(&mut h),
                arg(&mut inter),
                arg(&mut nu),
                arg(&mut null_counts),
            ];
            let wpb_gu: u32 = if nu <= 3 { 1 } else { 4 };
            self.launch(
                k_gu,
                ((inter / 16).div_ceil(wpb_gu), nu * 2, 1),
                wpb_gu * 32,
                &mut args,
                stream,
                n_gu,
            )?;
        }
        // Stage 3: SwiGLU + prep_down across all P pairs
        {
            let mut args = [
                arg(&mut p_mh),
                arg(&mut p_gu),
                arg(&mut p_uptrs),
                arg(&mut p_pu),
                arg(&mut inter),
                arg(&mut np),
                arg(&mut lim),
                arg(&mut null_counts),
            ];
            self.launch(
                k_sw,
                ((inter / 128).div_ceil(4), np, 1),
                128,
                &mut args,
                stream,
                n_sw,
            )?;
        }
        // Stage 4: unique-expert multi-token down GEMM
        {
            let mut args = [
                arg(&mut p_dh),
                arg(&mut p_mh),
                arg(&mut p_uptrs),
                arg(&mut p_upoff),
                arg(&mut p_ucnt),
                arg(&mut h),
                arg(&mut inter),
                arg(&mut nu),
                arg(&mut null_counts),
            ];
            let wpb_dn: u32 = if nu <= 2 { 1 } else { 4 };
            self.launch(
                k_dn,
                ((h / 16).div_ceil(wpb_dn), nu, 1),
                wpb_dn * 32,
                &mut args,
                stream,
                n_dn,
            )?;
        }
        // Stage 5: deterministic post-Had + down.svh + weighted reduce into `out[rows, H]`
        {
            let mut args = [
                arg(&mut p_out),
                arg(&mut p_dh),
                arg(&mut p_uptrs),
                arg(&mut p_pu),
                arg(&mut p_rpids),
                arg(&mut p_rpwts),
                arg(&mut h),
                arg(&mut r),
                arg(&mut tk),
                arg(&mut acc_flag),
            ];
            self.launch(
                self.kernels.exl3_verify_reduce,
                ((h / 128).div_ceil(4), r, 1),
                128,
                &mut args,
                stream,
                "exl3_verify_reduce",
            )?;
        }

        Ok(())
    }

    /// Zero-CPU-sync GPU-planned Pass-1 EXL3 4bpw MoE verify (`rows <= 8`):
    /// plans resident experts (`gpu_ptr_table[e] != 0`) directly on GPU in <1.5 us and immediately
    /// launches all 5 verify stages without waiting for CPU routing reads or H2D metadata copies!
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_4bpw_moe_verify_gpu_planned(
        &self,
        out: DeviceBuf,
        x_in: DeviceBuf,
        x_had: DeviceBuf,
        gate_up_h: DeviceBuf,
        mid_had: DeviceBuf,
        down_h: DeviceBuf,
        unique_ptrs: DeviceBuf,
        unique_pair_off: DeviceBuf,
        unique_counts: DeviceBuf,
        pair_unique: DeviceBuf,
        pair_row: DeviceBuf,
        row_pair_ids: DeviceBuf,
        row_pair_wts: DeviceBuf,
        plan_counts: DeviceBuf,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        gpu_ptr_table: DeviceBuf,
        hidden_size: usize,
        intermediate_size: usize,
        rows: usize,
        top_k: usize,
        swiglu_limit: f32,
        accumulate: bool,
        renorm_skipped: bool,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 || top_k == 0 {
            return Ok(());
        }
        let max_pairs = (rows * top_k).min(64) as u32;
        let mut p_out = self.dev_ptr(out)?;
        let mut p_x = self.dev_ptr(x_in)?;
        let mut p_xh = self.dev_ptr(x_had)?;
        let mut p_gu = self.dev_ptr(gate_up_h)?;
        let mut p_mh = self.dev_ptr(mid_had)?;
        let mut p_dh = self.dev_ptr(down_h)?;
        let mut p_uptrs = self.dev_ptr(unique_ptrs)?;
        let mut p_upoff = self.dev_ptr(unique_pair_off)?;
        let mut p_ucnt = self.dev_ptr(unique_counts)?;
        let mut p_pu = self.dev_ptr(pair_unique)?;
        let mut p_pr = self.dev_ptr(pair_row)?;
        let mut p_rpids = self.dev_ptr(row_pair_ids)?;
        let mut p_rpwts = self.dev_ptr(row_pair_wts)?;
        let mut p_counts = self.dev_ptr(plan_counts)?;
        let mut p_ids = self.dev_ptr(topk_ids)?;
        let mut p_wts = self.dev_ptr(topk_weights)?;
        let mut p_ptrtab = self.dev_ptr(gpu_ptr_table)?;
        let mut h = hidden_size as u32;
        let mut inter = intermediate_size as u32;
        let mut r = rows as u32;
        let mut tk = top_k as u32;
        let mut max_n = max_pairs;
        let mut lim = swiglu_limit;
        let mut acc_flag: u32 = if accumulate { 1 } else { 0 };
        let mut renorm_flag: u32 = if renorm_skipped { 1 } else { 0 };

        // Stage 0: GPU-side deduplication & table builder (1 warp, <1.5 us!)
        {
            let mut args = [
                arg(&mut p_uptrs),
                arg(&mut p_upoff),
                arg(&mut p_ucnt),
                arg(&mut p_pu),
                arg(&mut p_pr),
                arg(&mut p_rpids),
                arg(&mut p_rpwts),
                arg(&mut p_counts),
                arg(&mut p_ids),
                arg(&mut p_wts),
                arg(&mut p_ptrtab),
                arg(&mut r),
                arg(&mut tk),
                arg(&mut renorm_flag),
            ];
            self.launch(
                self.kernels.exl3_plan_verify_gpu,
                (1, 1, 1),
                32,
                &mut args,
                stream,
                "exl3_plan_verify_gpu",
            )?;
        }
        let use_wmma = self.kernels.exl3_verify_prep_x_f16.is_some()
            && self.kernels.exl3_verify_gate_up_wmma.is_some()
            && self.kernels.exl3_verify_swiglu_prep_down_f16.is_some()
            && self.kernels.exl3_verify_down_wmma.is_some()
            && env_cached("SMALLTIDE_EXL3_VERIFY_WMMA").map(|v| v.trim() != "0").unwrap_or(true);
        let (k_prep, n_prep, k_gu, n_gu, k_sw, n_sw, k_dn, n_dn) = if use_wmma {
            (
                self.kernels.exl3_verify_prep_x_f16, "exl3_verify_prep_x_f16",
                self.kernels.exl3_verify_gate_up_wmma, "exl3_verify_gate_up_wmma",
                self.kernels.exl3_verify_swiglu_prep_down_f16, "exl3_verify_swiglu_prep_down_f16",
                self.kernels.exl3_verify_down_wmma, "exl3_verify_down_wmma",
            )
        } else {
            (
                self.kernels.exl3_verify_prep_x, "exl3_verify_prep_x",
                self.kernels.exl3_verify_gate_up, "exl3_verify_gate_up",
                self.kernels.exl3_verify_swiglu_prep_down, "exl3_verify_swiglu_prep_down",
                self.kernels.exl3_verify_down, "exl3_verify_down",
            )
        };

        // Stage 1: prep_x
        {
            let mut args = [
                arg(&mut p_xh),
                arg(&mut p_x),
                arg(&mut p_uptrs),
                arg(&mut p_pu),
                arg(&mut p_pr),
                arg(&mut h),
                arg(&mut max_n),
                arg(&mut p_counts),
            ];
            self.launch(
                k_prep,
                ((h / 128).div_ceil(4), max_pairs * 2, 1),
                128,
                &mut args,
                stream,
                n_prep,
            )?;
        }
        // Stage 2: gate & up GEMM
        {
            let mut args = [
                arg(&mut p_gu),
                arg(&mut p_xh),
                arg(&mut p_uptrs),
                arg(&mut p_upoff),
                arg(&mut p_ucnt),
                arg(&mut h),
                arg(&mut inter),
                arg(&mut max_n),
                arg(&mut p_counts),
            ];
            self.launch(
                k_gu,
                ((inter / 16).div_ceil(4), max_pairs * 2, 1),
                128,
                &mut args,
                stream,
                n_gu,
            )?;
        }
        // Stage 3: SwiGLU + prep_down
        {
            let mut args = [
                arg(&mut p_mh),
                arg(&mut p_gu),
                arg(&mut p_uptrs),
                arg(&mut p_pu),
                arg(&mut inter),
                arg(&mut max_n),
                arg(&mut lim),
                arg(&mut p_counts),
            ];
            self.launch(
                k_sw,
                ((inter / 128).div_ceil(4), max_pairs, 1),
                128,
                &mut args,
                stream,
                n_sw,
            )?;
        }
        // Stage 4: down GEMM
        {
            let mut args = [
                arg(&mut p_dh),
                arg(&mut p_mh),
                arg(&mut p_uptrs),
                arg(&mut p_upoff),
                arg(&mut p_ucnt),
                arg(&mut h),
                arg(&mut inter),
                arg(&mut max_n),
                arg(&mut p_counts),
            ];
            self.launch(
                k_dn,
                ((h / 16).div_ceil(4), max_pairs, 1),
                128,
                &mut args,
                stream,
                n_dn,
            )?;
        }
        // Stage 5: deterministic reduce into `out[rows, H]`
        {
            let mut args = [
                arg(&mut p_out),
                arg(&mut p_dh),
                arg(&mut p_uptrs),
                arg(&mut p_pu),
                arg(&mut p_rpids),
                arg(&mut p_rpwts),
                arg(&mut h),
                arg(&mut r),
                arg(&mut tk),
                arg(&mut acc_flag),
            ];
            self.launch(
                self.kernels.exl3_verify_reduce,
                ((h / 128).div_ceil(4), r, 1),
                128,
                &mut args,
                stream,
                "exl3_verify_reduce",
            )?;
        }
        Ok(())
    }

    /// Fused 5-launch multi-expert EXL3 4bpw WMMA Tensor-Core prefill pass across up to `num_tiles`
    /// tiles (each owning up to 64 contiguous token-expert pairs) and `num_pairs` total pairs.
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_4bpw_moe_prefill_wmma(
        &self,
        out: DeviceBuf,
        x_in: DeviceBuf,
        x_had_f16: DeviceBuf,
        gate_up_h: DeviceBuf,
        mid_had_f16: DeviceBuf,
        down_h: DeviceBuf,
        unique_ptrs: DeviceBuf,
        tile_unique: DeviceBuf,
        tile_pair_off: DeviceBuf,
        tile_counts: DeviceBuf,
        pair_unique: DeviceBuf,
        pair_row: DeviceBuf,
        row_pair_ids: DeviceBuf,
        row_pair_wts: DeviceBuf,
        hidden_size: usize,
        intermediate_size: usize,
        rows: usize,
        top_k: usize,
        num_tiles: usize,
        num_pairs: usize,
        swiglu_limit: f32,
        accumulate: bool,
        stream: Stream,
    ) -> Result<()> {
        if num_tiles == 0 || num_pairs == 0 {
            return Ok(());
        }
        let mut p_out = self.dev_ptr(out)?;
        let mut p_x = self.dev_ptr(x_in)?;
        let mut p_xh = self.dev_ptr(x_had_f16)?;
        let mut p_gu = self.dev_ptr(gate_up_h)?;
        let mut p_mh = self.dev_ptr(mid_had_f16)?;
        let mut p_dh = self.dev_ptr(down_h)?;
        let mut p_uptrs = self.dev_ptr(unique_ptrs)?;
        let mut p_tu = self.dev_ptr(tile_unique)?;
        let mut p_tpoff = self.dev_ptr(tile_pair_off)?;
        let mut p_tcnt = self.dev_ptr(tile_counts)?;
        let mut p_pu = self.dev_ptr(pair_unique)?;
        let mut p_pr = self.dev_ptr(pair_row)?;
        let mut p_rpids = self.dev_ptr(row_pair_ids)?;
        let mut p_rpwts = self.dev_ptr(row_pair_wts)?;
        let mut h = hidden_size as u32;
        let mut inter = intermediate_size as u32;
        let mut r = rows as u32;
        let mut tk = top_k as u32;
        let mut nt = num_tiles as u32;
        let mut np = num_pairs as u32;
        let mut lim = swiglu_limit;
        let mut acc_flag: u32 = if accumulate { 1 } else { 0 };

        // Stage 1: FP16 prep_x across all P pairs (gate & up, 4 warps/block)
        {
            let mut args = [
                arg(&mut p_xh),
                arg(&mut p_x),
                arg(&mut p_uptrs),
                arg(&mut p_pu),
                arg(&mut p_pr),
                arg(&mut h),
                arg(&mut np),
            ];
            self.launch(
                self.kernels.exl3_prefill_prep_x_f16,
                ((h / 128).div_ceil(4), np * 2, 1),
                128,
                &mut args,
                stream,
                "exl3_prefill_prep_x_f16",
            )?;
        }
        // Stage 2: WMMA multi-expert gate & up GEMM (up to 64 rows per tile, 4 warps/block!)
        {
            let mut args = [
                arg(&mut p_gu),
                arg(&mut p_xh),
                arg(&mut p_uptrs),
                arg(&mut p_tu),
                arg(&mut p_tpoff),
                arg(&mut p_tcnt),
                arg(&mut h),
                arg(&mut inter),
                arg(&mut nt),
            ];
            self.launch(
                self.kernels.exl3_prefill_gate_up_wmma,
                ((inter / 16).div_ceil(4), nt * 2, 1),
                128,
                &mut args,
                stream,
                "exl3_prefill_gate_up_wmma",
            )?;
        }
        // Stage 3: SwiGLU + FP16 prep_down across all P pairs (4 warps/block)
        {
            let mut args = [
                arg(&mut p_mh),
                arg(&mut p_gu),
                arg(&mut p_uptrs),
                arg(&mut p_pu),
                arg(&mut inter),
                arg(&mut np),
                arg(&mut lim),
            ];
            self.launch(
                self.kernels.exl3_prefill_swiglu_prep_down_f16,
                ((inter / 128).div_ceil(4), np, 1),
                128,
                &mut args,
                stream,
                "exl3_prefill_swiglu_prep_down_f16",
            )?;
        }
        // Stage 4: WMMA multi-expert down GEMM (up to 64 rows per tile, 4 warps/block!)
        {
            let mut args = [
                arg(&mut p_dh),
                arg(&mut p_mh),
                arg(&mut p_uptrs),
                arg(&mut p_tu),
                arg(&mut p_tpoff),
                arg(&mut p_tcnt),
                arg(&mut h),
                arg(&mut inter),
                arg(&mut nt),
            ];
            self.launch(
                self.kernels.exl3_prefill_down_wmma,
                ((h / 16).div_ceil(4), nt, 1),
                128,
                &mut args,
                stream,
                "exl3_prefill_down_wmma",
            )?;
        }
        // Stage 5: deterministic post-Had + down.svh + weighted reduce into `out[rows, H]`
        {
            let mut args = [
                arg(&mut p_out),
                arg(&mut p_dh),
                arg(&mut p_uptrs),
                arg(&mut p_pu),
                arg(&mut p_rpids),
                arg(&mut p_rpwts),
                arg(&mut h),
                arg(&mut r),
                arg(&mut tk),
                arg(&mut acc_flag),
            ];
            self.launch(
                self.kernels.exl3_verify_reduce,
                ((h / 128).div_ceil(4), r, 1),
                128,
                &mut args,
                stream,
                "exl3_verify_reduce",
            )?;
        }

        Ok(())
    }

    /// Returns the raw 64-bit CUDA device virtual address of `buf` (including `offset_bytes`).
    /// Works seamlessly for both VRAM buffers and `alloc_host_mapped` zero-copy UVA buffers!
    pub fn device_ptr_addr(&self, buf: DeviceBuf) -> Result<u64> {
        self.dev_ptr(buf)
    }

    /// Executes a batch of `rows` tokens routed to ONE EXL3 4bpw expert slab (located at `slab_pool + slab_byte_offset`),
    /// gathering `x_in[row_indices[r]]` and scatter-adding `row_weights[r] * E(x)` into `out[row_indices[r]]`!
    #[allow(clippy::too_many_arguments)]
    pub fn exl3_4bpw_slab_batch_scatter_add(
        &self,
        out: DeviceBuf,
        x_in: DeviceBuf,
        x_gathered: DeviceBuf,
        x_had: DeviceBuf,
        gate_h: DeviceBuf,
        up_h: DeviceBuf,
        mid_had: DeviceBuf,
        down_h: DeviceBuf,
        slab_pool: DeviceBuf,
        slab_byte_offset: usize,
        row_indices: DeviceBuf,
        row_weights: DeviceBuf,
        hidden_size: usize,
        intermediate_size: usize,
        rows: usize,
        swiglu_limit: f32,
        stream: Stream,
    ) -> Result<()> {
        self.exl3_4bpw_slab_batch_scatter_add_at(
            out,
            x_in,
            x_gathered,
            x_had,
            gate_h,
            up_h,
            mid_had,
            down_h,
            slab_pool,
            slab_byte_offset,
            row_indices,
            row_weights,
            0,
            hidden_size,
            intermediate_size,
            rows,
            swiglu_limit,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn exl3_4bpw_slab_batch_scatter_add_at(
        &self,
        out: DeviceBuf,
        x_in: DeviceBuf,
        x_gathered: DeviceBuf,
        x_had: DeviceBuf,
        gate_h: DeviceBuf,
        up_h: DeviceBuf,
        mid_had: DeviceBuf,
        down_h: DeviceBuf,
        slab_pool: DeviceBuf,
        slab_byte_offset: usize,
        row_indices: DeviceBuf,
        row_weights: DeviceBuf,
        row_offset: usize,
        hidden_size: usize,
        intermediate_size: usize,
        rows: usize,
        swiglu_limit: f32,
        stream: Stream,
    ) -> Result<()> {
        if rows == 0 {
            return Ok(());
        }
        let mut p_out = self.dev_ptr(out)?;
        let mut p_xin = self.dev_ptr(x_in)?;
        let mut p_xg = self.dev_ptr(x_gathered)?;
        let mut p_xh = self.dev_ptr(x_had)?;
        let mut p_gh = self.dev_ptr(gate_h)?;
        let mut p_uh = self.dev_ptr(up_h)?;
        let mut p_mh = self.dev_ptr(mid_had)?;
        let mut p_dh = self.dev_ptr(down_h)?;
        let mut p_slab = self.dev_ptr(slab_pool)? + slab_byte_offset as u64;
        let mut p_ridx = self.dev_ptr(row_indices)? + (row_offset * 4) as u64;
        let mut p_rwts = self.dev_ptr(row_weights)? + (row_offset * 4) as u64;
        let mut h = hidden_size as u32;
        let mut inter = intermediate_size as u32;
        let mut r = rows as u32;
        let mut lim = swiglu_limit;

        // 1. Gather x_in[row_indices] -> x_gathered[rows, H]
        {
            let mut args = [arg(&mut p_xg), arg(&mut p_xin), arg(&mut p_ridx), arg(&mut h), arg(&mut r)];
            self.launch(self.kernels.gather_rows_f32, (h.div_ceil(256), r, 1), 256, &mut args, stream, "gather_rows_f32")?;
        }
        let r_tiles = r.div_ceil(8);
        // 2. Gate: pre-Had (gate.suh = _reserved[1]) -> 8-row tiled GEMM (proj=0)
        {
            let mut sidx = 1u32;
            let mut args = [arg(&mut p_xh), arg(&mut p_xg), arg(&mut p_slab), arg(&mut h), arg(&mut r), arg(&mut sidx)];
            self.launch(self.kernels.exl3_slab_pre_had_rows, (h / 128, r, 1), 32, &mut args, stream, "exl3_slab_pre_had_rows")?;
            let mut pidx = 0u32;
            let mut args2 = [arg(&mut p_gh), arg(&mut p_xh), arg(&mut p_slab), arg(&mut h), arg(&mut inter), arg(&mut r), arg(&mut pidx)];
            self.launch(self.kernels.exl3_slab_gemv_rows, (inter / 16, r_tiles, 1), 32, &mut args2, stream, "exl3_slab_gemv_rows")?;
        }
        // 3. Up: pre-Had (up.suh = _reserved[3]) -> 8-row tiled GEMM (proj=1)
        {
            let mut sidx = 3u32;
            let mut args = [arg(&mut p_xh), arg(&mut p_xg), arg(&mut p_slab), arg(&mut h), arg(&mut r), arg(&mut sidx)];
            self.launch(self.kernels.exl3_slab_pre_had_rows, (h / 128, r, 1), 32, &mut args, stream, "exl3_slab_pre_had_rows")?;
            let mut pidx = 1u32;
            let mut args2 = [arg(&mut p_uh), arg(&mut p_xh), arg(&mut p_slab), arg(&mut h), arg(&mut inter), arg(&mut r), arg(&mut pidx)];
            self.launch(self.kernels.exl3_slab_gemv_rows, (inter / 16, r_tiles, 1), 32, &mut args2, stream, "exl3_slab_gemv_rows")?;
        }
        // 4. Fused post-Had + svh + clamped SwiGLU + down.suh + pre-Had
        {
            let mut args = [arg(&mut p_mh), arg(&mut p_gh), arg(&mut p_uh), arg(&mut p_slab), arg(&mut inter), arg(&mut r), arg(&mut lim)];
            self.launch(self.kernels.exl3_slab_swiglu_prep_down_rows, (inter / 128, r, 1), 32, &mut args, stream, "exl3_slab_swiglu_prep_down_rows")?;
        }
        // 5. Down 8-row tiled GEMM (proj=2)
        {
            let mut pidx = 2u32;
            let mut args = [arg(&mut p_dh), arg(&mut p_mh), arg(&mut p_slab), arg(&mut inter), arg(&mut h), arg(&mut r), arg(&mut pidx)];
            self.launch(self.kernels.exl3_slab_gemv_rows, (h / 16, r_tiles, 1), 32, &mut args, stream, "exl3_slab_gemv_rows")?;
        }
        // 6. Post-Had + down.svh + weighted scatter-add into out[row_indices]
        {
            let mut args = [arg(&mut p_out), arg(&mut p_dh), arg(&mut p_slab), arg(&mut p_ridx), arg(&mut p_rwts), arg(&mut h), arg(&mut r)];
            self.launch(self.kernels.exl3_slab_post_scatter_add_rows, (h / 128, r, 1), 32, &mut args, stream, "exl3_slab_post_scatter_add_rows")?;
        }
        Ok(())
    }

    // ---------------------------------------------------------------------------------------------
    // GLM-5.3-Flash Native Kernels (mHC, KDA, DSA/MLA, Clamped SwiGLU, noaux_tc Router)
    // ---------------------------------------------------------------------------------------------

    pub fn glm5_mhc_expand_init_f32(
        &self,
        streams_out: DeviceBuf,
        embed_in: DeviceBuf,
        hidden_size: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut so, mut ei) = (self.dev_ptr(streams_out)?, self.dev_ptr(embed_in)?);
        let (mut h, mut r) = (hidden_size as u32, rows as u32);
        let mut args = [arg(&mut so), arg(&mut ei), arg(&mut h), arg(&mut r)];
        self.launch(self.kernels.glm5_mhc_expand_init_f32, (h.div_ceil(256), r, 1), 256, &mut args, stream, "glm5_mhc_expand_init_f32")
    }

    pub fn glm5_mhc_head_mean_f32(
        &self,
        out: DeviceBuf,
        streams_in: DeviceBuf,
        hidden_size: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut o, mut si) = (self.dev_ptr(out)?, self.dev_ptr(streams_in)?);
        let (mut h, mut r) = (hidden_size as u32, rows as u32);
        let mut args = [arg(&mut o), arg(&mut si), arg(&mut h), arg(&mut r)];
        self.launch(self.kernels.glm5_mhc_head_mean_f32, (h.div_ceil(256), r, 1), 256, &mut args, stream, "glm5_mhc_head_mean_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_mhc_pre_f32(
        &self,
        collapsed_out: DeviceBuf,
        coeffs_out: DeviceBuf,
        streams_in: DeviceBuf,
        hc_fn_bf16: DeviceBuf,
        hc_base: DeviceBuf,
        hc_scale: DeviceBuf,
        hidden_size: usize,
        rows: usize,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: u32,
        stream: Stream,
    ) -> Result<()> {
        let (mut co, mut si, mut fn_, mut base, mut sc) = (
            self.dev_ptr(coeffs_out)?,
            self.dev_ptr(streams_in)?,
            self.dev_ptr(hc_fn_bf16)?,
            self.dev_ptr(hc_base)?,
            self.dev_ptr(hc_scale)?,
        );
        let (mut h, mut r, mut reps, mut heps, mut sit) = (hidden_size as u32, rows as u32, rms_eps, hc_eps, sinkhorn_iters);
        if (1..=8).contains(&rows)
            && coeffs_out.size_bytes >= (rows * 24 + rows * 200) * 4
            && self.kernels.glm5_mhc_weights_sk_f32.is_some()
            && self.kernels.glm5_mhc_weights_finish_f32.is_some()
        {
            {
                let mut args = [arg(&mut co), arg(&mut si), arg(&mut fn_), arg(&mut h), arg(&mut r)];
                self.launch(
                    self.kernels.glm5_mhc_weights_sk_f32,
                    (8, 25, 1),
                    256,
                    &mut args,
                    stream,
                    "glm5_mhc_weights_sk_f32",
                )?;
            }
            {
                let mut args = [
                    arg(&mut co), arg(&mut base), arg(&mut sc), arg(&mut h), arg(&mut r),
                    arg(&mut reps), arg(&mut heps), arg(&mut sit),
                ];
                self.launch(
                    self.kernels.glm5_mhc_weights_finish_f32,
                    (r, 1, 1),
                    32,
                    &mut args,
                    stream,
                    "glm5_mhc_weights_finish_f32",
                )?;
            }
        } else {
            let mut args = [
                arg(&mut co), arg(&mut si), arg(&mut fn_), arg(&mut base), arg(&mut sc),
                arg(&mut h), arg(&mut r), arg(&mut reps), arg(&mut heps), arg(&mut sit),
            ];
            self.launch(self.kernels.glm5_mhc_weights_f32, (r, 1, 1), 256, &mut args, stream, "glm5_mhc_weights_f32")?;
        }
        let mut col = self.dev_ptr(collapsed_out)?;
        let mut args = [arg(&mut col), arg(&mut si), arg(&mut co), arg(&mut h), arg(&mut r)];
        self.launch(self.kernels.glm5_mhc_collapse_f32, (h.div_ceil(256), r, 1), 256, &mut args, stream, "glm5_mhc_collapse_f32")
    }

    /// Fused mHC pre + RMSNorm: for decode/verify (`1 <= rows <= 8`), runs `mhc_weights_sk` followed
    /// by `mhc_finish_collapse_rmsnorm` (2 launches instead of 4, cutting ~180 launches/step!).
    /// Falls back to `glm5_mhc_pre_f32` + `rms_norm` for prefill (`rows > 8`).
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_mhc_pre_rmsnorm_f32(
        &self,
        x_norm_out: DeviceBuf,
        collapsed_scratch: DeviceBuf,
        coeffs_out: DeviceBuf,
        streams_in: DeviceBuf,
        hc_fn_bf16: DeviceBuf,
        hc_base: DeviceBuf,
        hc_scale: DeviceBuf,
        ln_weight: DeviceBuf,
        hidden_size: usize,
        rows: usize,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: u32,
        stream: Stream,
    ) -> Result<()> {
        if (1..=64).contains(&rows)
            && hidden_size % 4 == 0
            && coeffs_out.size_bytes >= (rows * 24 + rows * 200) * 4
            && self.kernels.glm5_mhc_weights_sk_f32.is_some()
            && self.kernels.glm5_mhc_finish_collapse_rmsnorm_f32.is_some()
        {
            let (mut xn, mut co, mut si, mut fn_, mut base, mut sc, mut lw) = (
                self.dev_ptr(x_norm_out)?,
                self.dev_ptr(coeffs_out)?,
                self.dev_ptr(streams_in)?,
                self.dev_ptr(hc_fn_bf16)?,
                self.dev_ptr(hc_base)?,
                self.dev_ptr(hc_scale)?,
                self.dev_ptr(ln_weight)?,
            );
            let (mut h, mut r, mut reps, mut heps, mut sit) = (
                hidden_size as u32,
                rows as u32,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
            );
            {
                let mut args = [arg(&mut co), arg(&mut si), arg(&mut fn_), arg(&mut h), arg(&mut r)];
                self.launch(
                    self.kernels.glm5_mhc_weights_sk_f32,
                    (8, 25, r.div_ceil(8)),
                    256,
                    &mut args,
                    stream,
                    "glm5_mhc_weights_sk_f32",
                )?;
            }
            let mut args = [
                arg(&mut xn), arg(&mut co), arg(&mut si), arg(&mut base), arg(&mut sc), arg(&mut lw),
                arg(&mut h), arg(&mut r), arg(&mut reps), arg(&mut heps), arg(&mut sit),
            ];
            return self.launch(
                self.kernels.glm5_mhc_finish_collapse_rmsnorm_f32,
                (r, 1, 1),
                512,
                &mut args,
                stream,
                "glm5_mhc_finish_collapse_rmsnorm_f32",
            );
        }
        self.glm5_mhc_pre_f32(
            collapsed_scratch,
            coeffs_out,
            streams_in,
            hc_fn_bf16,
            hc_base,
            hc_scale,
            hidden_size,
            rows,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            stream,
        )?;
        self.rms_norm(x_norm_out, collapsed_scratch, ln_weight, rows, hidden_size, rms_eps, stream)
    }

    /// Fused mHC residual mix (`residual_in + block_out` via `prev_coeffs` -> `streams_out`)
    /// + next-block mHC weights + 4-stream collapse + RMSNorm (`streams_out` -> `x_norm_out`, `coeffs_out`).
    /// Eliminates `smalltide_glm5_mhc_mix_f32` on all 89 attn<->ffn transitions per step!
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_mhc_mix_pre_rmsnorm_f32(
        &self,
        x_norm_out: DeviceBuf,
        collapsed_scratch: DeviceBuf,
        coeffs_out: DeviceBuf,
        streams_out: DeviceBuf,
        residual_in: DeviceBuf,
        block_out: DeviceBuf,
        prev_coeffs: DeviceBuf,
        hc_fn_bf16: DeviceBuf,
        hc_base: DeviceBuf,
        hc_scale: DeviceBuf,
        ln_weight: DeviceBuf,
        hidden_size: usize,
        rows: usize,
        rms_eps: f32,
        hc_eps: f32,
        sinkhorn_iters: u32,
        stream: Stream,
    ) -> Result<()> {
        if (1..=64).contains(&rows)
            && hidden_size % 8 == 0
            && streams_out.id != residual_in.id
            && coeffs_out.id != prev_coeffs.id
            && coeffs_out.size_bytes >= (rows * 24 + rows * 200) * 4
            && self.kernels.glm5_mhc_mix_weights_sk_f32.is_some()
            && self.kernels.glm5_mhc_finish_collapse_rmsnorm_f32.is_some()
        {
            let (mut xn, mut co, mut so, mut ri, mut bo, mut pc, mut fn_, mut base, mut sc, mut lw) = (
                self.dev_ptr(x_norm_out)?,
                self.dev_ptr(coeffs_out)?,
                self.dev_ptr(streams_out)?,
                self.dev_ptr(residual_in)?,
                self.dev_ptr(block_out)?,
                self.dev_ptr(prev_coeffs)?,
                self.dev_ptr(hc_fn_bf16)?,
                self.dev_ptr(hc_base)?,
                self.dev_ptr(hc_scale)?,
                self.dev_ptr(ln_weight)?,
            );
            let (mut h, mut r, mut reps, mut heps, mut sit) = (
                hidden_size as u32,
                rows as u32,
                rms_eps,
                hc_eps,
                sinkhorn_iters,
            );
            {
                let mut args = [
                    arg(&mut so), arg(&mut co), arg(&mut ri), arg(&mut bo),
                    arg(&mut pc), arg(&mut fn_), arg(&mut h), arg(&mut r),
                ];
                if rows >= 2 && self.kernels.glm5_mhc_mix_weights_sk4_f32.is_some() {
                    self.launch(
                        self.kernels.glm5_mhc_mix_weights_sk4_f32,
                        (8, 6, r.div_ceil(2)),
                        256,
                        &mut args,
                        stream,
                        "glm5_mhc_mix_weights_sk4_f32",
                    )?;
                } else {
                    self.launch(
                        self.kernels.glm5_mhc_mix_weights_sk_f32,
                        (8, 25, r.div_ceil(8)),
                        256,
                        &mut args,
                        stream,
                        "glm5_mhc_mix_weights_sk_f32",
                    )?;
                }
            }
            let mut args = [
                arg(&mut xn), arg(&mut co), arg(&mut so), arg(&mut base), arg(&mut sc), arg(&mut lw),
                arg(&mut h), arg(&mut r), arg(&mut reps), arg(&mut heps), arg(&mut sit),
            ];
            return self.launch(
                self.kernels.glm5_mhc_finish_collapse_rmsnorm_f32,
                (r, 1, 1),
                512,
                &mut args,
                stream,
                "glm5_mhc_finish_collapse_rmsnorm_f32",
            );
        }
        self.glm5_mhc_mix_f32(streams_out, residual_in, block_out, prev_coeffs, hidden_size, rows, stream)?;
        self.glm5_mhc_pre_rmsnorm_f32(
            x_norm_out,
            collapsed_scratch,
            coeffs_out,
            streams_out,
            hc_fn_bf16,
            hc_base,
            hc_scale,
            ln_weight,
            hidden_size,
            rows,
            rms_eps,
            hc_eps,
            sinkhorn_iters,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_mhc_mix_f32(
        &self,
        streams_out: DeviceBuf,
        residual_in: DeviceBuf,
        block_out: DeviceBuf,
        coeffs: DeviceBuf,
        hidden_size: usize,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut so, mut ri, mut bo, mut co) = (
            self.dev_ptr(streams_out)?,
            self.dev_ptr(residual_in)?,
            self.dev_ptr(block_out)?,
            self.dev_ptr(coeffs)?,
        );
        let (mut h, mut r) = (hidden_size as u32, rows as u32);
        let mut args = [arg(&mut so), arg(&mut ri), arg(&mut bo), arg(&mut co), arg(&mut h), arg(&mut r)];
        self.launch(self.kernels.glm5_mhc_mix_f32, ((h / 4).div_ceil(128), r, 1), 128, &mut args, stream, "glm5_mhc_mix_f32")
    }

    pub fn glm5_add_scaled_rows_f32(
        &self,
        dst: DeviceBuf,
        src: DeviceBuf,
        hidden_size: usize,
        rows: usize,
        scales: [f32; 8],
        stream: Stream,
    ) -> Result<()> {
        let (mut d, mut s) = (self.dev_ptr(dst)?, self.dev_ptr(src)?);
        let (mut h, mut r) = (hidden_size as u32, rows as u32);
        let (mut s0, mut s1, mut s2, mut s3) = (scales[0], scales[1], scales[2], scales[3]);
        let (mut s4, mut s5, mut s6, mut s7) = (scales[4], scales[5], scales[6], scales[7]);
        let mut args = [
            arg(&mut d), arg(&mut s), arg(&mut h), arg(&mut r),
            arg(&mut s0), arg(&mut s1), arg(&mut s2), arg(&mut s3),
            arg(&mut s4), arg(&mut s5), arg(&mut s6), arg(&mut s7),
        ];
        self.launch(
            self.kernels.glm5_add_scaled_rows_f32,
            ((h / 4).div_ceil(256), r, 1),
            256,
            &mut args,
            stream,
            "glm5_add_scaled_rows_f32",
        )
    }

    pub fn glm5_kda_conv1d_silu_f32(
        &self,
        out: DeviceBuf,
        conv_state: DeviceBuf,
        input: DeviceBuf,
        weight: DeviceBuf,
        channels: usize,
        seq_len: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut o, mut st, mut inp, mut w) = (
            self.dev_ptr(out)?,
            self.dev_ptr(conv_state)?,
            self.dev_ptr(input)?,
            self.dev_ptr(weight)?,
        );
        let (mut c, mut s) = (channels as u32, seq_len as u32);
        let mut args = [arg(&mut o), arg(&mut st), arg(&mut inp), arg(&mut w), arg(&mut c), arg(&mut s)];
        self.launch(self.kernels.glm5_kda_conv1d_silu_f32, (c.div_ceil(256), 1, 1), 256, &mut args, stream, "glm5_kda_conv1d_silu_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_kda_conv1d_qkv_silu_f32(
        &self,
        q_out: DeviceBuf, q_state: DeviceBuf, q_in: DeviceBuf, q_w: DeviceBuf,
        k_out: DeviceBuf, k_state: DeviceBuf, k_in: DeviceBuf, k_w: DeviceBuf,
        v_out: DeviceBuf, v_state: DeviceBuf, v_in: DeviceBuf, v_w: DeviceBuf,
        channels: usize,
        seq_len: usize,
        stream: Stream,
    ) -> Result<()> {
        self.glm5_kda_conv1d_qkv_silu_to_f32(
            q_out, q_state, q_in, q_w, k_out, k_state, k_in, k_w, v_out, v_state, v_in, v_w, channels, seq_len, None, stream,
        )
    }

    /// `glm5_kda_conv1d_qkv_silu_f32` writing the updated `[q, k, v]` conv states to `state_out`
    /// (`None`: in place).
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_kda_conv1d_qkv_silu_to_f32(
        &self,
        q_out: DeviceBuf, q_state: DeviceBuf, q_in: DeviceBuf, q_w: DeviceBuf,
        k_out: DeviceBuf, k_state: DeviceBuf, k_in: DeviceBuf, k_w: DeviceBuf,
        v_out: DeviceBuf, v_state: DeviceBuf, v_in: DeviceBuf, v_w: DeviceBuf,
        channels: usize,
        seq_len: usize,
        state_out: Option<[DeviceBuf; 3]>,
        stream: Stream,
    ) -> Result<()> {
        let (mut qo, mut qs, mut qi, mut qw) = (self.dev_ptr(q_out)?, self.dev_ptr(q_state)?, self.dev_ptr(q_in)?, self.dev_ptr(q_w)?);
        let (mut ko, mut ks, mut ki, mut kw) = (self.dev_ptr(k_out)?, self.dev_ptr(k_state)?, self.dev_ptr(k_in)?, self.dev_ptr(k_w)?);
        let (mut vo, mut vs, mut vi, mut vw) = (self.dev_ptr(v_out)?, self.dev_ptr(v_state)?, self.dev_ptr(v_in)?, self.dev_ptr(v_w)?);
        let (mut c, mut s) = (channels as u32, seq_len as u32);
        let (mut qso, mut kso, mut vso): (CuDevicePtr, CuDevicePtr, CuDevicePtr) = match state_out {
            Some([a, b2, c2]) => (self.dev_ptr(a)?, self.dev_ptr(b2)?, self.dev_ptr(c2)?),
            None => (0, 0, 0),
        };
        let mut args = [
            arg(&mut qo), arg(&mut qs), arg(&mut qi), arg(&mut qw),
            arg(&mut ko), arg(&mut ks), arg(&mut ki), arg(&mut kw),
            arg(&mut vo), arg(&mut vs), arg(&mut vi), arg(&mut vw),
            arg(&mut c), arg(&mut s),
            arg(&mut qso), arg(&mut kso), arg(&mut vso),
        ];
        self.launch(
            self.kernels.glm5_kda_conv1d_qkv_silu_f32,
            ((c / 4).div_ceil(64), 3, 1),
            64,
            &mut args,
            stream,
            "glm5_kda_conv1d_qkv_silu_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_kda_capture_f32(
        &self,
        dst_q: DeviceBuf, src_q: DeviceBuf,
        dst_k: DeviceBuf, src_k: DeviceBuf,
        dst_v: DeviceBuf, src_v: DeviceBuf,
        dst_g: DeviceBuf, src_g: DeviceBuf,
        dst_beta: DeviceBuf, src_beta: DeviceBuf,
        qkv_elems: usize,
        beta_elems: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut dq, mut sq, mut dk, mut sk) = (self.dev_ptr(dst_q)?, self.dev_ptr(src_q)?, self.dev_ptr(dst_k)?, self.dev_ptr(src_k)?);
        let (mut dv, mut sv, mut dg, mut sg) = (self.dev_ptr(dst_v)?, self.dev_ptr(src_v)?, self.dev_ptr(dst_g)?, self.dev_ptr(src_g)?);
        let (mut db, mut sb) = (self.dev_ptr(dst_beta)?, self.dev_ptr(src_beta)?);
        let (mut qv4, mut bt) = ((qkv_elems / 4) as u32, beta_elems as u32);
        let mut args = [
            arg(&mut dq), arg(&mut sq), arg(&mut dk), arg(&mut sk),
            arg(&mut dv), arg(&mut sv), arg(&mut dg), arg(&mut sg),
            arg(&mut db), arg(&mut sb), arg(&mut qv4), arg(&mut bt),
        ];
        let n_thr = qv4.max(bt);
        self.launch(
            self.kernels.glm5_kda_capture_f32,
            (n_thr.div_ceil(256), 1, 1),
            256,
            &mut args,
            stream,
            "glm5_kda_capture_f32",
        )
    }

    pub fn glm5_dsa_capture_f32(
        &self,
        dst_k: DeviceBuf, src_k: DeviceBuf,
        dst_g: DeviceBuf, src_g: DeviceBuf,
        elems: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut dk, mut sk, mut dg, mut sg) = (self.dev_ptr(dst_k)?, self.dev_ptr(src_k)?, self.dev_ptr(dst_g)?, self.dev_ptr(src_g)?);
        let mut v4 = (elems / 4) as u32;
        let mut args = [arg(&mut dk), arg(&mut sk), arg(&mut dg), arg(&mut sg), arg(&mut v4)];
        self.launch(
            self.kernels.glm5_dsa_capture_f32,
            (v4.div_ceil(128), 1, 1),
            128,
            &mut args,
            stream,
            "glm5_dsa_capture_f32",
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_kda_forget_gate_f32(
        &self,
        g_out: DeviceBuf,
        beta_inout: Option<DeviceBuf>,
        fb_out: DeviceBuf,
        dt_bias: DeviceBuf,
        a_log: DeviceBuf,
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        gate_lower_bound: f32,
        stream: Stream,
    ) -> Result<()> {
        let (mut go, mut fb, mut dt, mut al) = (
            self.dev_ptr(g_out)?,
            self.dev_ptr(fb_out)?,
            self.dev_ptr(dt_bias)?,
            self.dev_ptr(a_log)?,
        );
        let mut beta = self.opt_dev_ptr(beta_inout)?;
        let (mut nh, mut hd, mut sl, mut lb) = (num_heads as u32, head_dim as u32, seq_len as u32, gate_lower_bound);
        let mut args = [arg(&mut go), arg(&mut beta), arg(&mut fb), arg(&mut dt), arg(&mut al), arg(&mut nh), arg(&mut hd), arg(&mut sl), arg(&mut lb)];
        self.launch(self.kernels.glm5_kda_forget_gate_f32, (((nh * hd) / 4).div_ceil(128), sl, 1), 128, &mut args, stream, "glm5_kda_forget_gate_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_kda_recurrent_f32(
        &self,
        out: DeviceBuf,
        state: DeviceBuf,
        q: DeviceBuf,
        k: DeviceBuf,
        v: DeviceBuf,
        g: DeviceBuf,
        beta: DeviceBuf,
        num_heads: usize,
        seq_len: usize,
        stream: Stream,
    ) -> Result<()> {
        self.glm5_kda_recurrent_to_f32(out, state, q, k, v, g, beta, num_heads, seq_len, None, stream)
    }

    /// `glm5_kda_recurrent_f32` writing the updated state to `state_out` (`None`: in place).
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_kda_recurrent_to_f32(
        &self,
        out: DeviceBuf,
        state: DeviceBuf,
        q: DeviceBuf,
        k: DeviceBuf,
        v: DeviceBuf,
        g: DeviceBuf,
        beta: DeviceBuf,
        num_heads: usize,
        seq_len: usize,
        state_out: Option<DeviceBuf>,
        stream: Stream,
    ) -> Result<()> {
        let (mut o, mut st, mut pq, mut pk, mut pv, mut pg, mut pb) = (
            self.dev_ptr(out)?,
            self.dev_ptr(state)?,
            self.dev_ptr(q)?,
            self.dev_ptr(k)?,
            self.dev_ptr(v)?,
            self.dev_ptr(g)?,
            self.dev_ptr(beta)?,
        );
        let (mut nh, mut sl) = (num_heads as u32, seq_len as u32);
        let mut so = self.opt_dev_ptr(state_out)?;
        if seq_len > 16 && self.kernels.glm5_kda_recurrent_chunk_f32.is_some() {
            let mut args = [arg(&mut o), arg(&mut st), arg(&mut pq), arg(&mut pk), arg(&mut pv), arg(&mut pg), arg(&mut pb), arg(&mut nh), arg(&mut sl), arg(&mut so)];
            self.launch(self.kernels.glm5_kda_recurrent_chunk_f32, (8, nh, 1), 128, &mut args, stream, "glm5_kda_recurrent_chunk_f32")
        } else if self.kernels.glm5_kda_recurrent_prefill_f32.is_some() {
            let mut args = [arg(&mut o), arg(&mut st), arg(&mut pq), arg(&mut pk), arg(&mut pv), arg(&mut pg), arg(&mut pb), arg(&mut nh), arg(&mut sl), arg(&mut so)];
            self.launch(self.kernels.glm5_kda_recurrent_prefill_f32, (16, nh, 1), 128, &mut args, stream, "glm5_kda_recurrent_prefill_f32")
        } else if state_out.is_some() {
            Err(SmallTideError::Unsupported("glm5_kda_recurrent with a separate output state needs the multi-row kernel".into()))
        } else {
            let mut args = [arg(&mut o), arg(&mut st), arg(&mut pq), arg(&mut pk), arg(&mut pv), arg(&mut pg), arg(&mut pb), arg(&mut nh), arg(&mut sl)];
            self.launch(self.kernels.glm5_kda_recurrent_f32, (4, nh, 1), 128, &mut args, stream, "glm5_kda_recurrent_f32")
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_kda_gated_rmsnorm_f32(
        &self,
        out: DeviceBuf,
        input: DeviceBuf,
        gate: DeviceBuf,
        weight: DeviceBuf,
        num_heads: usize,
        seq_len: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        let (mut o, mut inp, mut g, mut w) = (
            self.dev_ptr(out)?,
            self.dev_ptr(input)?,
            self.dev_ptr(gate)?,
            self.dev_ptr(weight)?,
        );
        let (mut nh, mut sl, mut e) = (num_heads as u32, seq_len as u32, eps);
        let mut args = [arg(&mut o), arg(&mut inp), arg(&mut g), arg(&mut w), arg(&mut nh), arg(&mut sl), arg(&mut e)];
        self.launch(self.kernels.glm5_kda_gated_rmsnorm_f32, (nh, sl, 1), 32, &mut args, stream, "glm5_kda_gated_rmsnorm_f32")
    }

    pub fn glm5_layernorm_128_f32(
        &self,
        out: DeviceBuf,
        input: DeviceBuf,
        weight: DeviceBuf,
        bias: DeviceBuf,
        rows: usize,
        eps: f32,
        stream: Stream,
    ) -> Result<()> {
        let (mut o, mut inp, mut w, mut b) = (
            self.dev_ptr(out)?,
            self.dev_ptr(input)?,
            self.dev_ptr(weight)?,
            self.dev_ptr(bias)?,
        );
        let (mut r, mut e) = (rows as u32, eps);
        let mut args = [arg(&mut o), arg(&mut inp), arg(&mut w), arg(&mut b), arg(&mut r), arg(&mut e)];
        self.launch(self.kernels.glm5_layernorm_128_f32, (r, 1, 1), 32, &mut args, stream, "glm5_layernorm_128_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_dsa_kpool_append_f32(
        &self,
        pool_keys_f16: DeviceBuf,
        tail_k: DeviceBuf,
        tail_g: DeviceBuf,
        k_in: DeviceBuf,
        g_in: DeviceBuf,
        ape: DeviceBuf,
        pos_start: usize,
        seq_len: usize,
        stream: Stream,
    ) -> Result<()> {
        self.glm5_dsa_kpool_append_to_f32(pool_keys_f16, tail_k, tail_g, k_in, g_in, ape, pos_start, seq_len, None, stream)
    }

    /// `glm5_dsa_kpool_append_f32` writing the updated `[tail_k, tail_g]` to `tail_out` (`None`: in place).
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_dsa_kpool_append_to_f32(
        &self,
        pool_keys_f16: DeviceBuf,
        tail_k: DeviceBuf,
        tail_g: DeviceBuf,
        k_in: DeviceBuf,
        g_in: DeviceBuf,
        ape: DeviceBuf,
        pos_start: usize,
        seq_len: usize,
        tail_out: Option<[DeviceBuf; 2]>,
        stream: Stream,
    ) -> Result<()> {
        let (mut pk, mut tk, mut tg, mut ki, mut gi, mut ap) = (
            self.dev_ptr(pool_keys_f16)?,
            self.dev_ptr(tail_k)?,
            self.dev_ptr(tail_g)?,
            self.dev_ptr(k_in)?,
            self.dev_ptr(g_in)?,
            self.dev_ptr(ape)?,
        );
        let (mut ps, mut sl) = (pos_start as u32, seq_len as u32);
        let (mut tko, mut tgo): (CuDevicePtr, CuDevicePtr) = match tail_out {
            Some([a, b2]) => (self.dev_ptr(a)?, self.dev_ptr(b2)?),
            None => (0, 0),
        };
        let mut args = [arg(&mut pk), arg(&mut tk), arg(&mut tg), arg(&mut ki), arg(&mut gi), arg(&mut ap), arg(&mut ps), arg(&mut sl), arg(&mut tko), arg(&mut tgo)];
        self.launch(self.kernels.glm5_dsa_kpool_append_f32, (1, 1, 1), 128, &mut args, stream, "glm5_dsa_kpool_append_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_dsa_kv_append_f32(
        &self,
        kv_cache: DeviceBuf,
        kv_scales: Option<DeviceBuf>,
        k_pass: DeviceBuf,
        pos_start: usize,
        seq_len: usize,
        is_fp8: bool,
        stream: Stream,
    ) -> Result<()> {
        let (mut kv, mut kp) = (self.dev_ptr(kv_cache)?, self.dev_ptr(k_pass)?);
        let mut sc = self.opt_dev_ptr(kv_scales)?;
        let (mut ps, mut sl, mut fp8) = (pos_start as u32, seq_len as u32, if is_fp8 { 1u32 } else { 0u32 });
        let mut args = [arg(&mut kv), arg(&mut sc), arg(&mut kp), arg(&mut ps), arg(&mut sl), arg(&mut fp8)];
        self.launch(self.kernels.glm5_dsa_kv_append_f32, (sl, 1, 1), 256, &mut args, stream, "glm5_dsa_kv_append_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_dsa_index_and_select(
        &self,
        topk_tokens: DeviceBuf,
        topk_counts: DeviceBuf,
        pool_scores: DeviceBuf,
        q_idx: DeviceBuf,
        w_idx: DeviceBuf,
        pool_keys_f16: DeviceBuf,
        pos_start: usize,
        seq_len: usize,
        max_pools: usize,
        index_topk: usize,
        out_stride: usize,
        stream: Stream,
    ) -> Result<()> {
        let (mut tt, mut tc, mut ps_buf, mut qi, mut wi, mut pk) = (
            self.dev_ptr(topk_tokens)?,
            self.dev_ptr(topk_counts)?,
            self.dev_ptr(pool_scores)?,
            self.dev_ptr(q_idx)?,
            self.dev_ptr(w_idx)?,
            self.dev_ptr(pool_keys_f16)?,
        );
        let (mut ps, mut sl, mut mp, mut tk, mut os) = (
            pos_start as u32,
            seq_len as u32,
            max_pools as u32,
            index_topk as u32,
            out_stride as u32,
        );
        let max_vis_pools = (pos_start + seq_len) / 4;
        if max_vis_pools > index_topk / 4 {
            let mut args = [arg(&mut ps_buf), arg(&mut qi), arg(&mut wi), arg(&mut pk), arg(&mut ps), arg(&mut sl), arg(&mut mp)];
            self.launch(self.kernels.glm5_dsa_index_scores_f32, ((max_vis_pools as u32).div_ceil(4), sl, 1), 128, &mut args, stream, "glm5_dsa_index_scores_f32")?;
        }
        let mut args = [arg(&mut tt), arg(&mut tc), arg(&mut ps_buf), arg(&mut ps), arg(&mut sl), arg(&mut mp), arg(&mut tk), arg(&mut os)];
        self.launch(self.kernels.glm5_dsa_select_topk_tokens_i32, (sl, 1, 1), 256, &mut args, stream, "glm5_dsa_select_topk_tokens_i32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_mla_absorb_q_f32(
        &self,
        q_abs: DeviceBuf,
        q_nope: DeviceBuf,
        kv_b_weight: DeviceBuf,
        kv_b_scales: Option<DeviceBuf>,
        num_heads: usize,
        seq_len: usize,
        is_fp8: bool,
        stream: Stream,
    ) -> Result<()> {
        let (mut qa, mut qn, mut w) = (self.dev_ptr(q_abs)?, self.dev_ptr(q_nope)?, self.dev_ptr(kv_b_weight)?);
        let mut sc = self.opt_dev_ptr(kv_b_scales)?;
        let (mut nh, mut sl, mut fp8) = (num_heads as u32, seq_len as u32, if is_fp8 { 1u32 } else { 0u32 });
        let mut args = [arg(&mut qa), arg(&mut qn), arg(&mut w), arg(&mut sc), arg(&mut nh), arg(&mut sl), arg(&mut fp8)];
        self.launch(self.kernels.glm5_mla_absorb_q_f32, (4, nh, sl), 128, &mut args, stream, "glm5_mla_absorb_q_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_mla_sparse_attn_f32(
        &self,
        o_latent: DeviceBuf,
        q_abs: DeviceBuf,
        kv_cache: DeviceBuf,
        kv_scales: Option<DeviceBuf>,
        topk_tokens: DeviceBuf,
        topk_counts: DeviceBuf,
        num_heads: usize,
        seq_len: usize,
        out_stride: usize,
        is_fp8: bool,
        attn_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        let (mut ol, mut qa, mut kv, mut tt, mut tc) = (
            self.dev_ptr(o_latent)?,
            self.dev_ptr(q_abs)?,
            self.dev_ptr(kv_cache)?,
            self.dev_ptr(topk_tokens)?,
            self.dev_ptr(topk_counts)?,
        );
        let mut sc = self.opt_dev_ptr(kv_scales)?;
        let (mut nh, mut sl, mut os, mut fp8, mut asc) = (
            num_heads as u32,
            seq_len as u32,
            out_stride as u32,
            if is_fp8 { 1u32 } else { 0u32 },
            attn_scale,
        );
        let mut args = [
            arg(&mut ol), arg(&mut qa), arg(&mut kv), arg(&mut sc), arg(&mut tt), arg(&mut tc),
            arg(&mut nh), arg(&mut sl), arg(&mut os), arg(&mut fp8), arg(&mut asc),
        ];
        static MLA_WMMA_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let mla_wmma = *MLA_WMMA_ON.get_or_init(|| {
            env_cached("SMALLTIDE_MLA_WMMA").map(|v| v.trim() != "0").unwrap_or(true)
        });
        if mla_wmma && num_heads % 16 == 0 {
            if seq_len > 16 && self.kernels.glm5_mla_sparse_attn_wmma_f32.is_some() {
                return self.launch(
                    self.kernels.glm5_mla_sparse_attn_wmma_f32,
                    (nh / 16, sl, 1),
                    128,
                    &mut args,
                    stream,
                    "glm5_mla_sparse_attn_wmma_f32",
                );
            }
            if (1..=16).contains(&seq_len)
                && self.kernels.glm5_mla_sparse_attn_wmma_splitk_f32.is_some()
                && self.kernels.glm5_mla_splitk_reduce_f32.is_some()
            {
                let mut num_splits: u32 = if seq_len == 1 {
                    32
                } else if seq_len <= 4 {
                    16
                } else if seq_len <= 8 {
                    8
                } else {
                    4
                };
                let need_o = seq_len * (num_splits as usize) * num_heads * 512 * 4;
                let need_lse = seq_len * (num_splits as usize) * num_heads * 2 * 4;
                let (o_part_buf, lse_part_buf) = {
                    let mut g = self.mla_splitk.lock().unwrap();
                    if g.map_or(true, |(ob, lb)| ob.size_bytes < need_o || lb.size_bytes < need_lse) {
                        if let Some((old_o, old_l)) = g.take() {
                            self.sync_stream(stream)?;
                            self.free_device(old_o)?;
                            self.free_device(old_l)?;
                        }
                        let alloc_o = need_o.max(8 * 1024 * 1024);
                        let alloc_l = need_lse.max(64 * 1024);
                        *g = Some((self.alloc_device(alloc_o)?, self.alloc_device(alloc_l)?));
                    }
                    g.unwrap()
                };
                let (mut op, mut lp) = (self.dev_ptr(o_part_buf)?, self.dev_ptr(lse_part_buf)?);
                {
                    let mut sk_args = [
                        arg(&mut op), arg(&mut lp), arg(&mut qa), arg(&mut kv), arg(&mut sc),
                        arg(&mut tt), arg(&mut tc), arg(&mut nh), arg(&mut sl), arg(&mut num_splits),
                        arg(&mut os), arg(&mut fp8), arg(&mut asc),
                    ];
                    self.launch(
                        self.kernels.glm5_mla_sparse_attn_wmma_splitk_f32,
                        (nh / 16, sl, num_splits),
                        128,
                        &mut sk_args,
                        stream,
                        "glm5_mla_sparse_attn_wmma_splitk_f32",
                    )?;
                }
                let mut rd_args = [
                    arg(&mut ol), arg(&mut op), arg(&mut lp), arg(&mut nh), arg(&mut sl), arg(&mut num_splits),
                ];
                return self.launch(
                    self.kernels.glm5_mla_splitk_reduce_f32,
                    (nh, sl, 1),
                    256,
                    &mut rd_args,
                    stream,
                    "glm5_mla_splitk_reduce_f32",
                );
            }
        }
        self.launch(self.kernels.glm5_mla_sparse_attn_f32, (nh, sl, 1), 256, &mut args, stream, "glm5_mla_sparse_attn_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_mla_expand_o_f32(
        &self,
        o_out: DeviceBuf,
        o_latent: DeviceBuf,
        kv_b_weight: DeviceBuf,
        kv_b_scales: Option<DeviceBuf>,
        num_heads: usize,
        seq_len: usize,
        is_fp8: bool,
        stream: Stream,
    ) -> Result<()> {
        let (mut oo, mut ol, mut w) = (self.dev_ptr(o_out)?, self.dev_ptr(o_latent)?, self.dev_ptr(kv_b_weight)?);
        let mut sc = self.opt_dev_ptr(kv_b_scales)?;
        let (mut nh, mut sl, mut fp8) = (num_heads as u32, seq_len as u32, if is_fp8 { 1u32 } else { 0u32 });
        let mut args = [arg(&mut oo), arg(&mut ol), arg(&mut w), arg(&mut sc), arg(&mut nh), arg(&mut sl), arg(&mut fp8)];
        self.launch(self.kernels.glm5_mla_expand_o_f32, (4, nh, sl), 256, &mut args, stream, "glm5_mla_expand_o_f32")
    }

    pub fn glm5_swiglu_clamp_f32(
        &self,
        out: DeviceBuf,
        gate: DeviceBuf,
        up: DeviceBuf,
        n: usize,
        swiglu_limit: f32,
        stream: Stream,
    ) -> Result<()> {
        let (mut o, mut g, mut u) = (self.dev_ptr(out)?, self.dev_ptr(gate)?, self.dev_ptr(up)?);
        let (mut nn, mut lim) = (n as u32, swiglu_limit);
        let mut args = [arg(&mut o), arg(&mut g), arg(&mut u), arg(&mut nn), arg(&mut lim)];
        self.launch(self.kernels.glm5_swiglu_clamp_f32, (nn.div_ceil(256), 1, 1), 256, &mut args, stream, "glm5_swiglu_clamp_f32")
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_router_noaux_tc_f32(
        &self,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        logits: DeviceBuf,
        bias: DeviceBuf,
        num_experts: usize,
        top_k: usize,
        rows: usize,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
        stream: Stream,
    ) -> Result<()> {
        self.glm5_router_noaux_tc_mailbox_f32(
            topk_ids,
            topk_weights,
            logits,
            bias,
            num_experts,
            top_k,
            rows,
            routed_scaling_factor,
            norm_topk_prob,
            None,
            0,
            stream,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn glm5_router_noaux_tc_mailbox_f32(
        &self,
        topk_ids: DeviceBuf,
        topk_weights: DeviceBuf,
        logits: DeviceBuf,
        bias: DeviceBuf,
        num_experts: usize,
        top_k: usize,
        rows: usize,
        routed_scaling_factor: f32,
        norm_topk_prob: bool,
        route_mailbox: Option<DeviceBuf>,
        route_ticket: u32,
        stream: Stream,
    ) -> Result<()> {
        let (mut ids, mut wts, mut lg, mut bi) = (
            self.dev_ptr(topk_ids)?,
            self.dev_ptr(topk_weights)?,
            self.dev_ptr(logits)?,
            self.dev_ptr(bias)?,
        );
        let mut mb = self.opt_dev_ptr(route_mailbox)?;
        let (mut ne, mut tk, mut r, mut rsf, mut norm, mut tick) = (
            num_experts as u32,
            top_k as u32,
            rows as u32,
            routed_scaling_factor,
            if norm_topk_prob { 1u32 } else { 0u32 },
            route_ticket,
        );
        let mut args = [
            arg(&mut ids), arg(&mut wts), arg(&mut lg), arg(&mut bi),
            arg(&mut ne), arg(&mut tk), arg(&mut r), arg(&mut rsf), arg(&mut norm),
            arg(&mut mb), arg(&mut tick),
        ];
        let (grid, block) = if route_mailbox.is_some() && (1..=64).contains(&rows) {
            ((1u32, 1u32, 1u32), r.min(32) * 32)
        } else {
            ((r, 1u32, 1u32), 32u32)
        };
        self.launch(self.kernels.glm5_router_noaux_tc_f32, grid, block, &mut args, stream, "glm5_router_noaux_tc_f32")
    }

    /// Multi-lane fused KDA Q/K/V depthwise Conv1d + SiLU in ONE launch per chunk of up to 8 lanes.
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_kda_conv1d_qkv_silu_multi_f32(
        &self,
        q_out: DeviceBuf,
        q_in: DeviceBuf,
        q_w: DeviceBuf,
        k_out: DeviceBuf,
        k_in: DeviceBuf,
        k_w: DeviceBuf,
        v_out: DeviceBuf,
        v_in: DeviceBuf,
        v_w: DeviceBuf,
        channels: usize,
        slices: &[Glm5KdaMultiSlice],
        stream: Stream,
    ) -> Result<()> {
        if slices.is_empty() {
            return Ok(());
        }
        let (mut qo, mut qi, mut qw) = (self.dev_ptr(q_out)?, self.dev_ptr(q_in)?, self.dev_ptr(q_w)?);
        let (mut ko, mut ki, mut kw) = (self.dev_ptr(k_out)?, self.dev_ptr(k_in)?, self.dev_ptr(k_w)?);
        let (mut vo, mut vi, mut vw) = (self.dev_ptr(v_out)?, self.dev_ptr(v_in)?, self.dev_ptr(v_w)?);
        let mut ch = channels as u32;
        let gx = (ch / 4).div_ceil(64).max(1);
        for chunk in slices.chunks(8) {
            let mut multi = Glm5KdaConvMultiArgsC::default();
            multi.num_lanes = chunk.len() as u32;
            for (i, s) in chunk.iter().enumerate() {
                multi.s[i] = Glm5KdaConvSliceC {
                    row_off: s.row_off as u32,
                    width: s.width as u32,
                    q_st: self.dev_ptr(s.q_conv)?,
                    k_st: self.dev_ptr(s.k_conv)?,
                    v_st: self.dev_ptr(s.v_conv)?,
                    q_dst: self.opt_dev_ptr(s.q_conv_out)?,
                    k_dst: self.opt_dev_ptr(s.k_conv_out)?,
                    v_dst: self.opt_dev_ptr(s.v_conv_out)?,
                };
            }
            let mut args = [
                arg(&mut qo), arg(&mut qi), arg(&mut qw),
                arg(&mut ko), arg(&mut ki), arg(&mut kw),
                arg(&mut vo), arg(&mut vi), arg(&mut vw),
                arg(&mut ch), arg(&mut multi),
            ];
            self.launch(
                self.kernels.glm5_kda_conv1d_qkv_silu_multi_f32,
                (gx, 3, chunk.len() as u32),
                64,
                &mut args,
                stream,
                "glm5_kda_conv1d_qkv_silu_multi_f32",
            )?;
        }
        Ok(())
    }

    /// Multi-lane register-resident V_TILE=8 KDA delta recurrence in ONE launch per chunk of up to 8 lanes.
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_kda_recurrent_multi_f32(
        &self,
        out: DeviceBuf,
        q: DeviceBuf,
        k: DeviceBuf,
        v: DeviceBuf,
        g: DeviceBuf,
        beta: DeviceBuf,
        num_heads: usize,
        slices: &[Glm5KdaMultiSlice],
        stream: Stream,
    ) -> Result<()> {
        if slices.is_empty() {
            return Ok(());
        }
        let (mut o, mut qb, mut kb, mut vb, mut gb, mut bt) = (
            self.dev_ptr(out)?,
            self.dev_ptr(q)?,
            self.dev_ptr(k)?,
            self.dev_ptr(v)?,
            self.dev_ptr(g)?,
            self.dev_ptr(beta)?,
        );
        let mut nh = num_heads as u32;
        for chunk in slices.chunks(8) {
            let mut multi = Glm5KdaRecMultiArgsC::default();
            multi.num_lanes = chunk.len() as u32;
            for (i, s) in chunk.iter().enumerate() {
                multi.s[i] = Glm5KdaRecSliceC {
                    row_off: s.row_off as u32,
                    width: s.width as u32,
                    rec_st: self.dev_ptr(s.recurrent)?,
                    rec_dst: self.opt_dev_ptr(s.recurrent_out)?,
                };
            }
            let mut args = [
                arg(&mut o), arg(&mut qb), arg(&mut kb), arg(&mut vb), arg(&mut gb), arg(&mut bt),
                arg(&mut nh), arg(&mut multi),
            ];
            self.launch(
                self.kernels.glm5_kda_recurrent_multi_f32,
                (16, nh, chunk.len() as u32),
                128,
                &mut args,
                stream,
                "glm5_kda_recurrent_multi_f32",
            )?;
        }
        Ok(())
    }

    fn build_dsa_multi_args(&self, slices: &[Glm5DsaPagedSlice], total_rows: usize) -> Result<Glm5DsaMultiArgsC> {
        let mut multi = Glm5DsaMultiArgsC::default();
        multi.num_lanes = slices.len() as u32;
        multi.total_rows = total_rows as u32;
        for (i, s) in slices.iter().enumerate() {
            multi.s[i] = Glm5DsaSliceC {
                row_off: s.row_off as u32,
                width: s.width as u32,
                pos_start: s.pos_start as u32,
                _pad: 0,
                page_table: self.dev_ptr(s.page_table)?,
                tail_k: self.dev_ptr(s.tail_k)?,
                tail_g: self.dev_ptr(s.tail_g)?,
                tail_k_out: self.opt_dev_ptr(s.tail_k_out)?,
                tail_g_out: self.opt_dev_ptr(s.tail_g_out)?,
            };
        }
        Ok(multi)
    }

    /// Unified paged multi-lane KV append (`PAGE_POS = 256`), up to 8 lanes per launch.
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_dsa_kv_append_paged_multi_f32(
        &self,
        kv_cache: DeviceBuf,
        kv_scales: Option<DeviceBuf>,
        k_pass: DeviceBuf,
        is_fp8: bool,
        slices: &[Glm5DsaPagedSlice],
        total_rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if slices.is_empty() || total_rows == 0 {
            return Ok(());
        }
        assert!(slices.len() <= 8, "glm5_dsa_kv_append_paged_multi_f32 supports <= 8 lanes");
        let (mut kv, mut kp) = (self.dev_ptr(kv_cache)?, self.dev_ptr(k_pass)?);
        let mut sc = self.opt_dev_ptr(kv_scales)?;
        let mut fp8 = if is_fp8 { 1u32 } else { 0u32 };
        let mut multi = self.build_dsa_multi_args(slices, total_rows)?;
        let mut args = [arg(&mut kv), arg(&mut sc), arg(&mut kp), arg(&mut fp8), arg(&mut multi)];
        self.launch(
            self.kernels.glm5_dsa_kv_append_paged_f32,
            (total_rows as u32, 1, 1),
            256,
            &mut args,
            stream,
            "glm5_dsa_kv_append_paged_f32",
        )
    }

    /// Unified paged multi-lane KPool-4 append (`POOLS_PER_PAGE = 64`), up to 8 lanes per launch.
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_dsa_kpool_append_paged_multi_f32(
        &self,
        pool_keys_f16: DeviceBuf,
        k_in: DeviceBuf,
        g_in: DeviceBuf,
        ape: DeviceBuf,
        slices: &[Glm5DsaPagedSlice],
        total_rows: usize,
        stream: Stream,
    ) -> Result<()> {
        if slices.is_empty() || total_rows == 0 {
            return Ok(());
        }
        assert!(slices.len() <= 8, "glm5_dsa_kpool_append_paged_multi_f32 supports <= 8 lanes");
        let (mut pk, mut ki, mut gi, mut ap) = (
            self.dev_ptr(pool_keys_f16)?,
            self.dev_ptr(k_in)?,
            self.dev_ptr(g_in)?,
            self.dev_ptr(ape)?,
        );
        let mut multi = self.build_dsa_multi_args(slices, total_rows)?;
        let mut args = [arg(&mut pk), arg(&mut ki), arg(&mut gi), arg(&mut ap), arg(&mut multi)];
        self.launch(
            self.kernels.glm5_dsa_kpool_append_paged_f32,
            (slices.len() as u32, 1, 1),
            128,
            &mut args,
            stream,
            "glm5_dsa_kpool_append_paged_f32",
        )
    }

    /// Unified paged multi-lane KPool-4 indexer scoring + physical-token top-K selection.
    #[allow(clippy::too_many_arguments)]
    pub fn glm5_dsa_index_and_select_paged_multi(
        &self,
        topk_tokens: DeviceBuf,
        topk_counts: DeviceBuf,
        pool_scores: DeviceBuf,
        q_idx: DeviceBuf,
        w_idx: DeviceBuf,
        pool_keys_f16: DeviceBuf,
        slices: &[Glm5DsaPagedSlice],
        total_rows: usize,
        max_pools: usize,
        index_topk: usize,
        out_stride: usize,
        stream: Stream,
    ) -> Result<()> {
        if slices.is_empty() || total_rows == 0 {
            return Ok(());
        }
        assert!(slices.len() <= 8, "glm5_dsa_index_and_select_paged_multi supports <= 8 lanes");
        let (mut tt, mut tc, mut ps_buf, mut qi, mut wi, mut pk) = (
            self.dev_ptr(topk_tokens)?,
            self.dev_ptr(topk_counts)?,
            self.dev_ptr(pool_scores)?,
            self.dev_ptr(q_idx)?,
            self.dev_ptr(w_idx)?,
            self.dev_ptr(pool_keys_f16)?,
        );
        let (mut mp, mut tk, mut os) = (max_pools as u32, index_topk as u32, out_stride as u32);
        let mut multi = self.build_dsa_multi_args(slices, total_rows)?;
        let max_vis_pools = slices
            .iter()
            .map(|s| (s.pos_start + s.width) / 4)
            .max()
            .unwrap_or(0);
        if max_vis_pools > index_topk / 4 {
            let mut args = [
                arg(&mut ps_buf), arg(&mut qi), arg(&mut wi), arg(&mut pk),
                arg(&mut mp), arg(&mut multi),
            ];
            self.launch(
                self.kernels.glm5_dsa_index_scores_paged_f32,
                ((max_vis_pools as u32).div_ceil(4), total_rows as u32, 1),
                128,
                &mut args,
                stream,
                "glm5_dsa_index_scores_paged_f32",
            )?;
        }
        let mut args = [
            arg(&mut tt), arg(&mut tc), arg(&mut ps_buf),
            arg(&mut mp), arg(&mut tk), arg(&mut os), arg(&mut multi),
        ];
        self.launch(
            self.kernels.glm5_dsa_select_topk_tokens_paged_i32,
            (total_rows as u32, 1, 1),
            256,
            &mut args,
            stream,
            "glm5_dsa_select_topk_tokens_paged_i32",
        )
    }

    /// Flushes deferred AutoGraph launches on `stream` and nudges the WDDM driver via `cuStreamQuery`
    /// so the GPU starts executing immediately before a CPU user-space spin-wait!
    pub fn flush_and_nudge_stream(&self, stream: Stream) -> Result<()> {
        self.flush_stream_id(stream.0)?;
        self.bind();
        let s = self.raw_stream(stream)?;
        if let Some(q) = self.rt.cu_stream_query {
            unsafe {
                let _ = q(s);
            }
        }
        Ok(())
    }
}

/// Parses Linux `/proc/meminfo`'s `MemAvailable:` entry in bytes.
#[allow(dead_code)]
fn parse_proc_meminfo_available(txt: &str) -> Option<usize> {
    for line in txt.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = rest.split_whitespace().next().and_then(|s| s.parse::<u64>().ok()) {
                return usize::try_from(kb.saturating_mul(1024)).ok();
            }
        }
    }
    None
}

/// Adjusts `cuMemGetInfo` free bytes with Linux `MemAvailable` on unified-memory GPUs.
#[allow(dead_code)]
fn adjust_unified_free_vram(
    cu_free: usize,
    total_vram: usize,
    mem_available: Option<usize>,
    is_unified: bool,
) -> usize {
    if !is_unified {
        return cu_free;
    }
    match mem_available {
        Some(avail) => cu_free.max(avail).min(total_vram),
        None => cu_free,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        adjust_unified_free_vram, parse_proc_meminfo_available, CudaBackend, EXPECTED_KERNEL_NAMES,
    };

    #[test]
    fn unified_memory_free_vram_includes_linux_page_cache() {
        let meminfo = "MemTotal:       127612340 kB\nMemFree:         8192000 kB\nMemAvailable:   92160000 kB\nBuffers:         1024000 kB\n";
        let avail = parse_proc_meminfo_available(meminfo);
        assert_eq!(avail, Some(92_160_000usize * 1024));
        let total = 121usize * 1024 * 1024 * 1024;
        let cu_free = 8usize * 1024 * 1024 * 1024;
        // Unified GPU (GB10): incorporates MemAvailable clamped to total_vram
        let eff = adjust_unified_free_vram(cu_free, total, avail, true);
        assert_eq!(eff, 92_160_000usize * 1024);
        // Clamped when MemAvailable exceeds device total_vram
        assert_eq!(adjust_unified_free_vram(cu_free, 64usize << 30, avail, true), 64usize << 30);
        // Discrete GPU: untouched
        assert_eq!(adjust_unified_free_vram(cu_free, total, avail, false), cu_free);
    }
    use crate::ffi::EMBEDDED_CUBINS;
    use smalltide_backend_cpu::exl3::{exl3_4bpw_linear_cpu, f32_to_f16_rne, Exl3Codebook};
    use smalltide_core::{ComputeBackend, QueueKind};

    #[test]
    fn embedded_sm120_cubin_contains_all_expected_kernel_symbols() {
        let (_, cubin) = EMBEDDED_CUBINS
            .iter()
            .find(|(arch, _)| *arch == "sm_120")
            .expect("sm_120 cubin table entry missing");
        if cubin.is_empty() {
            // Built in an environment without nvcc; nothing further to inspect.
            return;
        }
        assert!(
            cubin.starts_with(b"\x7fELF"),
            "sm_120 cubin does not start with ELF magic"
        );
        let mut missing = Vec::new();
        for &name in EXPECTED_KERNEL_NAMES {
            let mut needle = Vec::with_capacity(name.len() + 2);
            needle.push(0u8);
            needle.extend_from_slice(name.as_bytes());
            needle.push(0u8);
            if !cubin.windows(needle.len()).any(|w| w == needle.as_slice()) {
                missing.push(name);
            }
        }
        assert!(
            missing.is_empty(),
            "sm_120 cubin ({} bytes) is missing {} kernel symbols: {:?}",
            cubin.len(),
            missing.len(),
            missing
        );
    }

    #[test]
    fn exl3_4bpw_cuda_matches_cpu_reference() {
        let Ok(b) = CudaBackend::new(0) else {
            return; // No CUDA GPU in CI/sandbox
        };
        if b.kernels.exl3_4bpw_gemv_f32.is_none() {
            return; // Built without nvcc
        }
        let k = 4096usize;
        let n = 2048usize;
        let trellis_bytes = (k / 16) * (n / 16) * 128;
        // Deterministic pseudo-random trellis, suh, svh, and input (exact GLM-5.3-Flash expert shape!)
        let mut state: u64 = 0x1234_5678_9ABC_DEF0;
        let mut next_u32 = || {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (state >> 32) as u32
        };
        let mut trellis = vec![0u8; trellis_bytes];
        for chunk in trellis.chunks_exact_mut(4) {
            chunk.copy_from_slice(&next_u32().to_le_bytes());
        }
        let suh: Vec<u16> = (0..k).map(|i| f32_to_f16_rne(0.018 * if (i & 1) == 0 { 1.0 } else { -1.0 })).collect();
        let svh: Vec<u16> = (0..n).map(|i| f32_to_f16_rne(1.0 + 0.05 * ((i % 7) as f32 - 3.0))).collect();
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.037).sin()).collect();

        let t_cpu = std::time::Instant::now();
        let y_cpu = exl3_4bpw_linear_cpu(&x, &trellis, &suh, &svh, k, n, Exl3Codebook::Mcg);
        let cpu_ms = t_cpu.elapsed().as_secs_f64() * 1000.0;

        let stream = b.create_stream(QueueKind::Compute).unwrap();
        let d_x = b.alloc_device(k * 4).unwrap();
        let d_xh = b.alloc_device(k * 4).unwrap();
        let d_y = b.alloc_device(n * 4).unwrap();
        let d_tr = b.alloc_device(trellis_bytes).unwrap();
        let d_suh = b.alloc_device(k * 2).unwrap();
        let d_svh = b.alloc_device(n * 2).unwrap();

        let upload = |dst, bytes: &[u8]| {
            let p = b.alloc_pinned(bytes.len()).unwrap();
            unsafe { b.pinned_as_mut_slice(p).unwrap().copy_from_slice(bytes); }
            b.memcpy_h2d_async(dst, 0, p, 0, bytes.len(), stream).unwrap();
            b.sync_stream(stream).unwrap();
            b.free_pinned(p).unwrap();
        };
        upload(d_x, unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, k * 4) });
        upload(d_tr, &trellis);
        upload(d_suh, unsafe { std::slice::from_raw_parts(suh.as_ptr() as *const u8, k * 2) });
        upload(d_svh, unsafe { std::slice::from_raw_parts(svh.as_ptr() as *const u8, n * 2) });

        // Warmup + parity run
        b.had_r_128_f32(d_xh, d_x, Some(d_suh), None, k, 1, stream).unwrap();
        b.exl3_4bpw_gemv_f32(d_y, d_xh, d_tr, k, n, 1, 1, stream).unwrap();
        b.had_r_128_f32(d_y, d_y, None, Some(d_svh), n, 1, stream).unwrap();
        b.sync_stream(stream).unwrap();

        let mut y_gpu_bytes = vec![0u8; n * 4];
        b.memcpy_d2h_sync(&mut y_gpu_bytes, d_y, 0, stream).unwrap();
        let y_gpu: Vec<f32> = y_gpu_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        // Microbenchmark 200 iterations on GPU
        let iters = 200;
        let t_gpu = std::time::Instant::now();
        for _ in 0..iters {
            b.had_r_128_f32(d_xh, d_x, Some(d_suh), None, k, 1, stream).unwrap();
            b.exl3_4bpw_gemv_f32(d_y, d_xh, d_tr, k, n, 1, 1, stream).unwrap();
            b.had_r_128_f32(d_y, d_y, None, Some(d_svh), n, 1, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let gpu_us = t_gpu.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bw_gbs = (trellis_bytes as f64) / (gpu_us * 1e-6) / 1e9;

        let max_abs = y_cpu.iter().zip(y_gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let l2_err: f64 = y_cpu.iter().zip(y_gpu.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
        let l2_ref: f64 = y_cpu.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let rel_err = l2_err / l2_ref.max(1e-12);
        eprintln!("[exl3_4bpw 4096x2048] rel_err={rel_err:.2e} max_abs={max_abs:.2e} | gpu={gpu_us:.1} us ({bw_gbs:.0} GB/s) | cpu={cpu_ms:.2} ms");
        assert!(rel_err < 1e-4, "EXL3 CUDA vs CPU mismatch: rel_err={rel_err} max_abs={max_abs}");
    }

    #[test]
    fn exl3_4bpw_indirect_moe_8exp_real_weights_and_bench() {
        use smalltide_backend_cpu::exl3::{exl3_4bpw_moe_expert_slab_cpu, f16_to_f32};
        use smalltide_io::stide_pack::{pack_single_exl3_expert_from_shard, ExpertSlabLayout};

        let Ok(b) = CudaBackend::new(0) else {
            return;
        };
        if b.kernels.exl3_moe_gate_up_indirect.is_none() {
            return;
        }

        let h = 4096usize;
        let inter = 2048usize;
        let top_k = 8usize;
        let swiglu_limit = 10.0f32;

        // Pack 8 real GLM-5.3-Flash experts (layers.3.mlp.experts.0..8) from shard 00003 if present,
        // otherwise synthesize 8 deterministic slabs so test works everywhere.
        let shard = std::path::Path::new(
            r"D:\models\GLM-5.3-Flash-EXL3-4bpw\model-00003-of-00083.safetensors",
        );
        let layout = ExpertSlabLayout::for_exl3_4bpw(h, inter);
        let stride = layout.aligned_slab_bytes;
        let mut slabs: Vec<Vec<u8>> = Vec::with_capacity(top_k);
        let mut used_real = false;
        if shard.exists() {
            for e in 0..top_k {
                let pref = format!("model.language_model.layers.3.mlp.experts.{e}");
                if let Ok((_, slab)) = pack_single_exl3_expert_from_shard(shard, &pref, h, inter) {
                    slabs.push(slab);
                } else {
                    break;
                }
            }
            if slabs.len() == top_k {
                used_real = true;
            } else {
                slabs.clear();
            }
        }
        if !used_real {
            // Synthetic fallback
            let mut st: u64 = 0xCAFE_BABE_1234_5678;
            let mut next_u32 = || {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                (st >> 32) as u32
            };
            for _ in 0..top_k {
                let mut slab = vec![0u8; stride];
                smalltide_io::stide_pack::pack_exl3_expert_slab_with_reader(
                    &layout,
                    h,
                    inter,
                    1,
                    |suffix, out| {
                        if suffix.ends_with(".trellis") {
                            for c in out.chunks_exact_mut(4) {
                                c.copy_from_slice(&next_u32().to_le_bytes());
                            }
                        } else {
                            let val = f32_to_f16_rne(0.02);
                            for c in out.chunks_exact_mut(2) {
                                c.copy_from_slice(&val.to_le_bytes());
                            }
                        }
                        Ok(())
                    },
                    &mut slab,
                )
                .unwrap();
                slabs.push(slab);
            }
        }

        // Input activation vector + routing weights (simulate 7 resident + 1 miss first, then all 8 resident for bench)
        let x: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.019).sin() * 1.5).collect();
        let topk_ids: [u32; 8] = [0, 1, 2, 3, 4, 5, 6, 7];
        let topk_weights: [f32; 8] = [0.45, 0.38, 0.35, 0.32, 0.29, 0.27, 0.24, 0.20];
        // Map expert 3 as a miss (0xFFFFFFFF) during parity test to verify clean miss skipping!
        let mut slot_table_miss = [0xFFFF_FFFFu32; 16];
        for e in 0..top_k {
            if e != 3 {
                slot_table_miss[e] = e as u32;
            }
        }
        let mut slot_table_all = [0xFFFF_FFFFu32; 16];
        for e in 0..top_k {
            slot_table_all[e] = e as u32;
        }

        // CPU reference over the 7 resident experts + initial accumulator bias
        let init_bias: Vec<f32> = (0..h).map(|i| ((i as f32) * 0.011).cos() * 0.25).collect();
        let mut y_cpu = init_bias.clone();
        for k in 0..top_k {
            if slot_table_miss[topk_ids[k] as usize] == 0xFFFF_FFFF {
                continue;
            }
            let ye = exl3_4bpw_moe_expert_slab_cpu(&x, &slabs[k], h, inter, swiglu_limit);
            for i in 0..h {
                y_cpu[i] += ye[i] * topk_weights[k];
            }
        }

        let stream = b.create_stream(QueueKind::Compute).unwrap();
        let d_pool = b.alloc_device(top_k * stride).unwrap();
        let d_slots = b.alloc_device(slot_table_miss.len() * 4).unwrap();
        let d_ids = b.alloc_device(top_k * 4).unwrap();
        let d_wts = b.alloc_device(top_k * 4).unwrap();
        let d_x = b.alloc_device(h * 4).unwrap();
        let d_out = b.alloc_device(h * 4).unwrap();
        let d_xh = b.alloc_device(2 * top_k * h * 4).unwrap();
        let d_gu = b.alloc_device(2 * top_k * inter * 4).unwrap();
        let d_mh = b.alloc_device(top_k * inter * 4).unwrap();
        let d_dh = b.alloc_device(top_k * h * 4).unwrap();

        let upload = |dst, off: usize, bytes: &[u8]| {
            let p = b.alloc_pinned(bytes.len()).unwrap();
            unsafe {
                b.pinned_as_mut_slice(p).unwrap().copy_from_slice(bytes);
            }
            b.memcpy_h2d_async(dst, off, p, 0, bytes.len(), stream).unwrap();
            b.sync_stream(stream).unwrap();
            b.free_pinned(p).unwrap();
        };
        for (e, slab) in slabs.iter().enumerate() {
            upload(d_pool, e * stride, slab);
        }
        upload(d_slots, 0, unsafe { std::slice::from_raw_parts(slot_table_miss.as_ptr() as *const u8, slot_table_miss.len() * 4) });
        upload(d_ids, 0, unsafe { std::slice::from_raw_parts(topk_ids.as_ptr() as *const u8, top_k * 4) });
        upload(d_wts, 0, unsafe { std::slice::from_raw_parts(topk_weights.as_ptr() as *const u8, top_k * 4) });
        upload(d_x, 0, unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, h * 4) });
        upload(d_out, 0, unsafe { std::slice::from_raw_parts(init_bias.as_ptr() as *const u8, h * 4) });

        b.exl3_4bpw_moe_indirect_decode(
            d_out,
            d_x,
            d_xh,
            d_gu,
            d_mh,
            d_dh,
            d_pool,
            d_slots,
            d_ids,
            d_wts,
            stride as u64,
            h,
            inter,
            top_k,
            swiglu_limit,
            true,
            stream,
        )
        .unwrap();
        b.sync_stream(stream).unwrap();

        let mut y_gpu_bytes = vec![0u8; h * 4];
        b.memcpy_d2h_sync(&mut y_gpu_bytes, d_out, 0, stream).unwrap();
        let y_gpu: Vec<f32> = y_gpu_bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let max_abs = y_cpu.iter().zip(y_gpu.iter()).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        let l2_err: f64 = y_cpu.iter().zip(y_gpu.iter()).map(|(&a, &b)| ((a - b) as f64).powi(2)).sum::<f64>().sqrt();
        let l2_ref: f64 = y_cpu.iter().map(|&a| (a as f64).powi(2)).sum::<f64>().sqrt();
        let rel_err = l2_err / l2_ref.max(1e-12);

        // Also verify exl3_4bpw_reconstruct_f16 on expert 0 gate.trellis
        let d_w16 = b.alloc_device(h * inter * 2).unwrap();
        let proj_bytes = (h * inter) / 2;
        let d_tr0 = b.alloc_device(proj_bytes).unwrap();
        upload(d_tr0, 0, &slabs[0][layout.w13_weight_offset..layout.w13_weight_offset + proj_bytes]);
        b.exl3_4bpw_reconstruct_f16(d_w16, d_tr0, h, inter, 1, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let mut w16_bytes = vec![0u8; h * inter * 2];
        b.memcpy_d2h_sync(&mut w16_bytes, d_w16, 0, stream).unwrap();
        // Verify reconstructed [H, I] FP16 dot x matches CPU raw gemv on first 64 cols
        let mut y_raw_cpu = vec![0.0f32; inter];
        smalltide_backend_cpu::exl3::exl3_4bpw_gemv_raw_cpu(
            &x,
            &slabs[0][layout.w13_weight_offset..layout.w13_weight_offset + proj_bytes],
            h,
            inter,
            Exl3Codebook::Mcg,
            &mut y_raw_cpu,
        );
        let mut recon_err_sq = 0.0f64;
        let mut recon_ref_sq = 0.0f64;
        for col in 0..64usize {
            let mut acc = 0.0f32;
            for row in 0..h {
                let idx = (row * inter + col) * 2;
                let w = f16_to_f32(u16::from_le_bytes([w16_bytes[idx], w16_bytes[idx + 1]]));
                acc += x[row] * w;
            }
            let diff = (acc - y_raw_cpu[col]) as f64;
            recon_err_sq += diff * diff;
            recon_ref_sq += (y_raw_cpu[col] as f64).powi(2);
        }
        let recon_rel = recon_err_sq.sqrt() / recon_ref_sq.sqrt().max(1e-12);

        // Benchmark all 8 experts resident (96 MiB trellis weights per layer!)
        upload(d_slots, 0, unsafe { std::slice::from_raw_parts(slot_table_all.as_ptr() as *const u8, slot_table_all.len() * 4) });
        for _ in 0..10 {
            b.exl3_4bpw_moe_indirect_decode(
                d_out, d_x, d_xh, d_gu, d_mh, d_dh, d_pool, d_slots, d_ids, d_wts,
                stride as u64, h, inter, top_k, swiglu_limit, false, stream,
            ).unwrap();
        }
        b.sync_stream(stream).unwrap();

        let iters = 100;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            b.exl3_4bpw_moe_indirect_decode(
                d_out, d_x, d_xh, d_gu, d_mh, d_dh, d_pool, d_slots, d_ids, d_wts,
                stride as u64, h, inter, top_k, swiglu_limit, false, stream,
            ).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes_per_layer = (top_k * 3 * proj_bytes) as f64; // 96 MiB
        let bw_gbs = bytes_per_layer / (us * 1e-6) / 1e9;
        let est_42_layers_ms = (us * 42.0) / 1000.0;

        eprintln!(
            "[exl3_moe_8exp real={used_real}] rel_err={rel_err:.2e} max_abs={max_abs:.2e} recon_f16_rel={recon_rel:.2e} | 8exp_layer={us:.1} us ({bw_gbs:.0} GB/s) | 42-layer_moe={est_42_layers_ms:.2} ms"
        );
        assert!(rel_err < 1e-4, "EXL3 MoE GPU vs CPU mismatch: rel_err={rel_err} max_abs={max_abs}");
        assert!(recon_rel < 1e-4, "EXL3 reconstruct_f16 mismatch: recon_rel={recon_rel}");
    }

    #[test]
    fn exl3_multi_bpw_cuda_matches_cpu_and_mixed_moe() {
        use smalltide_backend_cpu::exl3::{
            exl3_bpw_gemv_raw_cpu, exl3_4bpw_moe_expert_slab_cpu, f16_to_f32, f32_to_f16_rne, Exl3Codebook,
        };
        use smalltide_core::DeviceBuf;
        use smalltide_io::stide_pack::{pack_exl3_expert_slab_with_reader_bpw, ExpertSlabLayout};

        let b = CudaBackend::new(0).expect("CUDA device required");
        if b.kernels.exl3_bpw_gemv_f32.is_none() || b.kernels.exl3_bpw_reconstruct_f16.is_none() {
            return;
        }
        let stream = b.create_stream(QueueKind::Compute).unwrap();
        let h = 256usize;
        let inter = 128usize;

        let mut rng = 0xCAFE_BABE_1234_5678u64;
        let mut next_u32 = || -> u32 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (rng >> 32) as u32
        };

        let x: Vec<f32> = (0..h).map(|_| (next_u32() as f32 / u32::MAX as f32) * 2.0 - 1.0).collect();
        let d_x = b.alloc_device(h * 4).unwrap();
        let d_y = b.alloc_device(inter * 4).unwrap();
        let d_w16 = b.alloc_device(h * inter * 2).unwrap();
        let x_bytes: &[u8] = unsafe { std::slice::from_raw_parts(x.as_ptr() as *const u8, h * 4) };
        let stg_x = b.alloc_pinned(h * 4).unwrap();
        unsafe { std::ptr::copy_nonoverlapping(x_bytes.as_ptr(), b.pinned_as_mut_slice(stg_x).unwrap().as_mut_ptr(), h * 4); }
        b.memcpy_h2d_async(d_x, 0, stg_x, 0, h * 4, stream).unwrap();
        b.sync_stream(stream).unwrap();

        // 1) Verify GEMV + reconstruct_f16 for ALL 5 bitwidths {2, 3, 4, 5, 6} against CPU reference
        for &bpw in &[2u32, 3u32, 4u32, 5u32, 6u32] {
            let tr_bytes = (h * inter * bpw as usize) / 8;
            let mut trellis = vec![0u8; tr_bytes];
            for chunk in trellis.chunks_exact_mut(4) {
                chunk.copy_from_slice(&next_u32().to_le_bytes());
            }
            let d_tr = b.alloc_device(tr_bytes).unwrap();
            let stg_tr = b.alloc_pinned(tr_bytes).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(trellis.as_ptr(), b.pinned_as_mut_slice(stg_tr).unwrap().as_mut_ptr(), tr_bytes); }
            b.memcpy_h2d_async(d_tr, 0, stg_tr, 0, tr_bytes, stream).unwrap();

            for &(cb_id, cb_enum) in &[(1u32, Exl3Codebook::Mcg), (2u32, Exl3Codebook::Mul1)] {
                let mut y_cpu = vec![0.0f32; inter];
                exl3_bpw_gemv_raw_cpu(&x, &trellis, h, inter, bpw as usize, cb_enum, &mut y_cpu);

                b.exl3_bpw_gemv_f32(d_y, d_x, d_tr, h, inter, 1, cb_id, bpw, stream).unwrap();
                b.exl3_bpw_reconstruct_f16(d_w16, d_tr, h, inter, cb_id, bpw, stream).unwrap();
                b.sync_stream(stream).unwrap();

                let stg_y = b.alloc_pinned(inter * 4).unwrap();
                b.memcpy_d2h_async(stg_y, 0, d_y, 0, inter * 4, stream).unwrap();
                let stg_w = b.alloc_pinned(h * inter * 2).unwrap();
                b.memcpy_d2h_async(stg_w, 0, d_w16, 0, h * inter * 2, stream).unwrap();
                b.sync_stream(stream).unwrap();

                let y_gpu: Vec<f32> = unsafe { b.pinned_as_mut_slice(stg_y).unwrap() }
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let w16_bytes = unsafe { b.pinned_as_mut_slice(stg_w).unwrap() };

                let mut err_sq = 0.0f64;
                let mut ref_sq = 0.0f64;
                let mut recon_err_sq = 0.0f64;
                for col in 0..inter {
                    let d = (y_gpu[col] - y_cpu[col]) as f64;
                    err_sq += d * d;
                    ref_sq += (y_cpu[col] as f64).powi(2);
                    let mut acc = 0.0f32;
                    for row in 0..h {
                        let idx = (row * inter + col) * 2;
                        acc += x[row] * f16_to_f32(u16::from_le_bytes([w16_bytes[idx], w16_bytes[idx + 1]]));
                    }
                    let dr = (acc - y_cpu[col]) as f64;
                    recon_err_sq += dr * dr;
                }
                let rel = err_sq.sqrt() / ref_sq.sqrt().max(1e-12);
                let recon_rel = recon_err_sq.sqrt() / ref_sq.sqrt().max(1e-12);
                assert!(rel < 1e-4, "EXL3 {bpw}bpw cb={cb_id} GEMV mismatch: rel={rel:.2e}");
                assert!(recon_rel < 1e-4, "EXL3 {bpw}bpw cb={cb_id} recon mismatch: rel={recon_rel:.2e}");
            }
        }

        // 2) Verify MIXED-BPW indirect MoE decode (experts at 2, 3, 4, 5, 6 bpw in the SAME launch via UVA pointer table!)
        let mix_bpws = [2u32, 3u32, 4u32, 5u32, 6u32, 3u32, 4u32, 5u32];
        let top_k = mix_bpws.len();
        let mut slabs = Vec::with_capacity(top_k);
        let mut dev_ptrs = vec![0u64; top_k];
        let mut weights = vec![0.0f32; top_k];
        let mut cpu_sum = vec![0.0f32; h];
        let swiglu_limit = 7.0f32;

        for (k, &bpw) in mix_bpws.iter().enumerate() {
            let layout = ExpertSlabLayout::for_exl3_bpw(h, inter, bpw);
            let mut slab = vec![0u8; layout.aligned_slab_bytes];
            let cb_id = if k % 2 == 0 { 1u32 } else { 2u32 };
            pack_exl3_expert_slab_with_reader_bpw(
                &layout, h, inter, cb_id, bpw,
                |suffix, out| {
                    if suffix.ends_with(".trellis") {
                        for c in out.chunks_exact_mut(4) {
                            c.copy_from_slice(&next_u32().to_le_bytes());
                        }
                    } else {
                        for c in out.chunks_exact_mut(2) {
                            let s = 0.05f32 + 0.1f32 * (next_u32() as f32 / u32::MAX as f32);
                            c.copy_from_slice(&f32_to_f16_rne(s).to_le_bytes());
                        }
                    }
                    Ok(())
                },
                &mut slab,
            ).unwrap();
            let w = 0.05f32 + 0.03f32 * k as f32;
            weights[k] = w;
            let ye = exl3_4bpw_moe_expert_slab_cpu(&x, &slab, h, inter, swiglu_limit);
            for i in 0..h {
                cpu_sum[i] += w * ye[i];
            }
            let d_slab = b.alloc_device(slab.len()).unwrap();
            let stg = b.alloc_pinned(slab.len()).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(slab.as_ptr(), b.pinned_as_mut_slice(stg).unwrap().as_mut_ptr(), slab.len()); }
            b.memcpy_h2d_async(d_slab, 0, stg, 0, slab.len(), stream).unwrap();
            dev_ptrs[k] = b.dev_ptr(d_slab).unwrap();
            slabs.push((d_slab, slab));
        }

        let d_out = b.alloc_device(h * 4).unwrap();
        let d_xh = b.alloc_device(top_k * 2 * h * 4).unwrap();
        let d_gu = b.alloc_device(top_k * 2 * inter * 4).unwrap();
        let d_mh = b.alloc_device(top_k * inter * 4).unwrap();
        let d_dh = b.alloc_device(top_k * h * 4).unwrap();
        let d_ptrs = b.alloc_device(top_k * 8).unwrap();
        let d_ids = b.alloc_device(top_k * 4).unwrap();
        let d_wts = b.alloc_device(top_k * 4).unwrap();
        let ids: Vec<u32> = (0..top_k as u32).collect();

        let upload_u8 = |dst: DeviceBuf, src: &[u8]| {
            let stg = b.alloc_pinned(src.len()).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), b.pinned_as_mut_slice(stg).unwrap().as_mut_ptr(), src.len()); }
            b.memcpy_h2d_async(dst, 0, stg, 0, src.len(), stream).unwrap();
        };
        upload_u8(d_ptrs, unsafe { std::slice::from_raw_parts(dev_ptrs.as_ptr() as *const u8, top_k * 8) });
        upload_u8(d_ids, unsafe { std::slice::from_raw_parts(ids.as_ptr() as *const u8, top_k * 4) });
        upload_u8(d_wts, unsafe { std::slice::from_raw_parts(weights.as_ptr() as *const u8, top_k * 4) });
        b.sync_stream(stream).unwrap();

        // Direct UVA pointer table mode (slab_stride_bytes == 0) with mixed 2/3/4/5/6 bpw experts!
        b.exl3_4bpw_moe_indirect_decode(
            d_out, d_x, d_xh, d_gu, d_mh, d_dh, d_out, d_ptrs, d_ids, d_wts,
            0, h, inter, top_k, swiglu_limit, false, stream,
        ).unwrap();
        b.sync_stream(stream).unwrap();

        let stg_out = b.alloc_pinned(h * 4).unwrap();
        b.memcpy_d2h_async(stg_out, 0, d_out, 0, h * 4, stream).unwrap();
        b.sync_stream(stream).unwrap();
        let gpu_sum: Vec<f32> = unsafe { b.pinned_as_mut_slice(stg_out).unwrap() }
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let mut err_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for i in 0..h {
            let d = (gpu_sum[i] - cpu_sum[i]) as f64;
            err_sq += d * d;
            ref_sq += (cpu_sum[i] as f64).powi(2);
        }
        let rel_mix = err_sq.sqrt() / ref_sq.sqrt().max(1e-12);
        eprintln!("[exl3_multi_bpw_mixed_moe 2/3/4/5/6bpw] rel_err={rel_mix:.2e}");
        assert!(rel_mix < 1e-4, "mixed-bpw MoE GPU vs CPU mismatch: rel={rel_mix:.2e}");

        // 2b) Verify Tensor-Core WMMA verify batch (`exl3_verify_*_wmma`) matches CPU on mixed 2/3/4/5/6 bpw!
        {
            let v_upoff = b.alloc_device(top_k * 4).unwrap();
            let v_ucnt = b.alloc_device(top_k * 4).unwrap();
            let v_pr = b.alloc_device(top_k * 4).unwrap();
            let v_rpids = b.alloc_device(top_k * 4).unwrap();
            let upoff_v: Vec<u32> = (0..top_k as u32).collect();
            let ucnt_v = vec![1u32; top_k];
            let pr_v = vec![0u32; top_k];
            let rpids_v: Vec<i32> = (0..top_k as i32).collect();
            upload_u8(v_upoff, unsafe { std::slice::from_raw_parts(upoff_v.as_ptr() as *const u8, top_k * 4) });
            upload_u8(v_ucnt, unsafe { std::slice::from_raw_parts(ucnt_v.as_ptr() as *const u8, top_k * 4) });
            upload_u8(v_pr, unsafe { std::slice::from_raw_parts(pr_v.as_ptr() as *const u8, top_k * 4) });
            upload_u8(v_rpids, unsafe { std::slice::from_raw_parts(rpids_v.as_ptr() as *const u8, top_k * 4) });
            b.sync_stream(stream).unwrap();
            b.exl3_4bpw_moe_verify_batch(
                d_out, d_x, d_xh, d_gu, d_mh, d_dh,
                d_ptrs, v_upoff, v_ucnt, v_upoff, v_pr, v_rpids, d_wts,
                h, inter, 1, top_k, top_k, top_k, swiglu_limit, false, stream,
            ).unwrap();
            b.memcpy_d2h_async(stg_out, 0, d_out, 0, h * 4, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let gpu_wmma: Vec<f32> = unsafe { b.pinned_as_mut_slice(stg_out).unwrap() }
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut w_err = 0.0f64;
            for i in 0..h {
                let d = (gpu_wmma[i] - cpu_sum[i]) as f64;
                w_err += d * d;
            }
            let rel_wmma = w_err.sqrt() / ref_sq.sqrt().max(1e-12);
            eprintln!("[exl3_verify_wmma mixed 2/3/4/5/6bpw] rel_err={rel_wmma:.2e}");
            assert!(rel_wmma < 2e-3, "EXL3 verify WMMA vs CPU mismatch: rel={rel_wmma:.2e}");

            // Also verify `exl3_4bpw_moe_prefill_wmma` across multi-row tiles (rows=36 -> m=36 > 32, RG=1/2 loop!)
            let pf_rows = 36usize;
            let pf_pairs = pf_rows * top_k;
            let pf_x_h: Vec<f32> = (0..pf_rows * h).map(|i| x[i % h]).collect();
            let d_pf_x = b.alloc_device(pf_rows * h * 4).unwrap();
            let d_pf_out = b.alloc_device(pf_rows * h * 4).unwrap();
            let d_pf_xh = b.alloc_device(pf_pairs * 2 * h * 2).unwrap();
            let d_pf_gu = b.alloc_device(pf_pairs * 2 * inter * 4).unwrap();
            let d_pf_mh = b.alloc_device(pf_pairs * inter * 2).unwrap();
            let d_pf_dh = b.alloc_device(pf_pairs * h * 4).unwrap();
            upload_u8(d_pf_x, unsafe { std::slice::from_raw_parts(pf_x_h.as_ptr() as *const u8, pf_x_h.len() * 4) });
            let mut pf_tu = Vec::new();
            let mut pf_tpoff = Vec::new();
            let mut pf_tcnt = Vec::new();
            let mut pf_pu = Vec::new();
            let mut pf_pr = Vec::new();
            let mut pf_rpids = vec![-1i32; pf_rows * top_k];
            let mut pf_rpwts = vec![0.0f32; pf_rows * top_k];
            for u in 0..top_k {
                let p0 = pf_pu.len();
                pf_tu.push(u as u32);
                pf_tpoff.push(p0 as u32);
                pf_tcnt.push(pf_rows as u32);
                for r in 0..pf_rows {
                    let p = pf_pu.len();
                    pf_pu.push(u as u32);
                    pf_pr.push(r as u32);
                    pf_rpids[r * top_k + u] = p as i32;
                    pf_rpwts[r * top_k + u] = weights[u];
                }
            }
            let d_pf_tu = b.alloc_device(pf_tu.len() * 4).unwrap();
            let d_pf_tpoff = b.alloc_device(pf_tpoff.len() * 4).unwrap();
            let d_pf_tcnt = b.alloc_device(pf_tcnt.len() * 4).unwrap();
            let d_pf_pu = b.alloc_device(pf_pu.len() * 4).unwrap();
            let d_pf_pr = b.alloc_device(pf_pr.len() * 4).unwrap();
            let d_pf_rpids = b.alloc_device(pf_rpids.len() * 4).unwrap();
            let d_pf_rpwts = b.alloc_device(pf_rpwts.len() * 4).unwrap();
            upload_u8(d_pf_tu, unsafe { std::slice::from_raw_parts(pf_tu.as_ptr() as *const u8, pf_tu.len() * 4) });
            upload_u8(d_pf_tpoff, unsafe { std::slice::from_raw_parts(pf_tpoff.as_ptr() as *const u8, pf_tpoff.len() * 4) });
            upload_u8(d_pf_tcnt, unsafe { std::slice::from_raw_parts(pf_tcnt.as_ptr() as *const u8, pf_tcnt.len() * 4) });
            upload_u8(d_pf_pu, unsafe { std::slice::from_raw_parts(pf_pu.as_ptr() as *const u8, pf_pu.len() * 4) });
            upload_u8(d_pf_pr, unsafe { std::slice::from_raw_parts(pf_pr.as_ptr() as *const u8, pf_pr.len() * 4) });
            upload_u8(d_pf_rpids, unsafe { std::slice::from_raw_parts(pf_rpids.as_ptr() as *const u8, pf_rpids.len() * 4) });
            upload_u8(d_pf_rpwts, unsafe { std::slice::from_raw_parts(pf_rpwts.as_ptr() as *const u8, pf_rpwts.len() * 4) });
            b.exl3_4bpw_moe_prefill_wmma(
                d_pf_out, d_pf_x, d_pf_xh, d_pf_gu, d_pf_mh, d_pf_dh,
                d_ptrs, d_pf_tu, d_pf_tpoff, d_pf_tcnt, d_pf_pu, d_pf_pr, d_pf_rpids, d_pf_rpwts,
                h, inter, pf_rows, top_k, pf_tu.len(), pf_pairs, swiglu_limit, false, stream,
            ).unwrap();
            let stg_pf = b.alloc_pinned(pf_rows * h * 4).unwrap();
            b.memcpy_d2h_async(stg_pf, 0, d_pf_out, 0, pf_rows * h * 4, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let gpu_pf: Vec<f32> = unsafe { b.pinned_as_mut_slice(stg_pf).unwrap() }
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let mut max_pf_rel = 0.0f64;
            for r in 0..pf_rows {
                let mut e2 = 0.0f64;
                for i in 0..h {
                    let d = (gpu_pf[r * h + i] - cpu_sum[i]) as f64;
                    e2 += d * d;
                }
                max_pf_rel = max_pf_rel.max(e2.sqrt() / ref_sq.sqrt().max(1e-12));
            }
            eprintln!("[exl3_prefill_wmma mixed 2/3/4/5/6bpw rows={pf_rows}] max_rel_err={max_pf_rel:.2e}");
            assert!(max_pf_rel < 2e-3, "EXL3 prefill WMMA vs CPU mismatch: rel={max_pf_rel:.2e}");
            let _ = b.free_pinned(stg_pf);
            for buf in [d_pf_x, d_pf_out, d_pf_xh, d_pf_gu, d_pf_mh, d_pf_dh, d_pf_tu, d_pf_tpoff, d_pf_tcnt, d_pf_pu, d_pf_pr, d_pf_rpids, d_pf_rpwts] {
                let _ = b.free_device(buf);
            }
        }

        // 3) Full GLM-5.3-Flash size (H=4096, I=2048, top_k=8) GDDR7 bandwidth benchmark for 2/3/4/5/6 bpw!
        let bh = 4096usize;
        let bi = 2048usize;
        let bx = b.alloc_device(bh * 4).unwrap();
        let bout = b.alloc_device(bh * 4).unwrap();
        let bxh = b.alloc_device(top_k * 2 * bh * 4).unwrap();
        let bgu = b.alloc_device(top_k * 2 * bi * 4).unwrap();
        let bmh = b.alloc_device(top_k * bi * 4).unwrap();
        let bdh = b.alloc_device(top_k * bh * 4).unwrap();
        let b_uptr = b.alloc_device(top_k * 8).unwrap();
        let b_upoff = b.alloc_device(top_k * 4).unwrap();
        let b_ucnt = b.alloc_device(top_k * 4).unwrap();
        let b_pu = b.alloc_device(top_k * 4).unwrap();
        let b_pr = b.alloc_device(top_k * 4).unwrap();
        let b_rpids = b.alloc_device(top_k * 4).unwrap();
        let b_rpwts = b.alloc_device(top_k * 4).unwrap();
        let upoff: Vec<u32> = (0..top_k as u32).collect();
        let ucnt = vec![1u32; top_k];
        let pr = vec![0u32; top_k];
        let rpids: Vec<i32> = (0..top_k as i32).collect();
        upload_u8(b_upoff, unsafe { std::slice::from_raw_parts(upoff.as_ptr() as *const u8, top_k * 4) });
        upload_u8(b_ucnt, unsafe { std::slice::from_raw_parts(ucnt.as_ptr() as *const u8, top_k * 4) });
        upload_u8(b_pu, unsafe { std::slice::from_raw_parts(upoff.as_ptr() as *const u8, top_k * 4) });
        upload_u8(b_pr, unsafe { std::slice::from_raw_parts(pr.as_ptr() as *const u8, top_k * 4) });
        upload_u8(b_rpids, unsafe { std::slice::from_raw_parts(rpids.as_ptr() as *const u8, top_k * 4) });
        upload_u8(b_rpwts, unsafe { std::slice::from_raw_parts(weights.as_ptr() as *const u8, top_k * 4) });
        b.sync_stream(stream).unwrap();

        for &bpw in &[2u32, 3u32, 4u32, 5u32, 6u32] {
            let lay = ExpertSlabLayout::for_exl3_bpw(bh, bi, bpw);
            let mut hdr_slab = vec![0u8; 64];
            let scale_offs = lay.exl3_scale_offsets(bh, bi);
            let mut res = [0u32; 9];
            res[0] = 2u32; // MUL1
            for i in 0..6 { res[1 + i] = scale_offs[i] as u32; }
            res[7] = bpw;
            let hdr = smalltide_io::stide_pack::ExpertSlabHeader {
                w13_outer_scale: 1.0,
                w2_outer_scale: 1.0,
                w13_weight_offset: lay.w13_weight_offset as u32,
                w13_scale_offset: lay.w13_scale_offset as u32,
                w2_weight_offset: lay.w2_weight_offset as u32,
                w2_scale_offset: lay.w2_scale_offset as u32,
                dtype_tag: 2,
                _reserved: res,
            };
            unsafe {
                std::ptr::copy_nonoverlapping((&hdr as *const _) as *const u8, hdr_slab.as_mut_ptr(), 64);
            }
            // Allocate 32 distinct slabs (384..576 MiB > L2 cache) to measure true COLD GDDR7 throughput!
            let n_cold = 32usize;
            let pool = b.alloc_device(n_cold * lay.aligned_slab_bytes).unwrap();
            let base_addr = b.dev_ptr(pool).unwrap();
            let stg_h = b.alloc_pinned(64).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(hdr_slab.as_ptr(), b.pinned_as_mut_slice(stg_h).unwrap().as_mut_ptr(), 64); }
            for s in 0..n_cold {
                b.memcpy_h2d_async(pool, s * lay.aligned_slab_bytes, stg_h, 0, 64, stream).unwrap();
            }
            let ptrs_sets: Vec<DeviceBuf> = (0..4)
                .map(|g| {
                    let pt: Vec<u64> = (0..top_k)
                        .map(|k| base_addr + ((g * top_k + k) * lay.aligned_slab_bytes) as u64)
                        .collect();
                    let db = b.alloc_device(top_k * 8).unwrap();
                    upload_u8(db, unsafe { std::slice::from_raw_parts(pt.as_ptr() as *const u8, top_k * 8) });
                    db
                })
                .collect();
            b.sync_stream(stream).unwrap();

            for it in 0..8 {
                b.exl3_4bpw_moe_verify_batch(
                    bout, bx, bxh, bgu, bmh, bdh,
                    ptrs_sets[it & 3], b_upoff, b_ucnt, b_pu, b_pr, b_rpids, b_rpwts,
                    bh, bi, 1, top_k, top_k, top_k, swiglu_limit, false, stream,
                ).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let iters = 40;
            let t0 = std::time::Instant::now();
            for it in 0..iters {
                b.exl3_4bpw_moe_verify_batch(
                    bout, bx, bxh, bgu, bmh, bdh,
                    ptrs_sets[it & 3], b_upoff, b_ucnt, b_pu, b_pr, b_rpids, b_rpwts,
                    bh, bi, 1, top_k, top_k, top_k, swiglu_limit, false, stream,
                ).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
            let bytes = (top_k * 3 * lay.w13_weight_bytes) as f64;
            let gbs = bytes / (us * 1e-6) / 1e9;
            eprintln!(
                "[exl3_verify COLD 8exp {bpw}bpw ({:.1} MiB/layer)] {:.1} us/layer ({:.0} GB/s) | 42L={:.2} ms",
                bytes / 1048576.0, us, gbs, us * 42.0 / 1000.0
            );
            for db in ptrs_sets { let _ = b.free_device(db); }
            let _ = b.free_device(pool);
            let _ = b.free_pinned(stg_h);
        }
        let _ = b_uptr;
    }

    #[test]
    fn glm5_mhc_mix_pre_rmsnorm_parity_and_bench() {
        let b = CudaBackend::new(0).expect("CUDA device 0");
        let stream = b.create_stream(smalltide_core::QueueKind::Compute).unwrap();
        let h = 4096usize;
        let max_rows = 16usize;

        let upload = |dst: smalltide_core::DeviceBuf, data: &[u8]| {
            let stg = b.alloc_pinned(data.len()).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    b.pinned_as_mut_slice(stg).unwrap().as_mut_ptr(),
                    data.len(),
                );
            }
            b.memcpy_h2d_async(dst, 0, stg, 0, data.len(), stream).unwrap();
            b.sync_stream(stream).unwrap();
            let _ = b.free_pinned(stg);
        };
        let download_f32 = |src: smalltide_core::DeviceBuf, n: usize| -> Vec<f32> {
            let stg = b.alloc_pinned(n * 4).unwrap();
            b.memcpy_d2h_async(stg, 0, src, 0, n * 4, stream).unwrap();
            b.sync_stream(stream).unwrap();
            let out: Vec<f32> = unsafe { b.pinned_as_mut_slice(stg).unwrap() }
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            let _ = b.free_pinned(stg);
            out
        };

        let d_rin = b.alloc_device(max_rows * 4 * h * 4).unwrap();
        let d_bout = b.alloc_device(max_rows * h * 4).unwrap();
        let d_pcoeff = b.alloc_device((max_rows * 24 + 64 * 25 * 8) * 4).unwrap();
        let d_hc_fn = b.alloc_device(24 * 4 * h * 2).unwrap();
        let d_hc_base = b.alloc_device(24 * 4).unwrap();
        let d_hc_scale = b.alloc_device(3 * 4).unwrap();
        let d_ln_w = b.alloc_device(h * 4).unwrap();

        let d_sout_ref = b.alloc_device(max_rows * 4 * h * 4).unwrap();
        let d_sout_fus = b.alloc_device(max_rows * 4 * h * 4).unwrap();
        let d_coeff_ref = b.alloc_device((max_rows * 24 + 64 * 25 * 8) * 4).unwrap();
        let d_coeff_fus = b.alloc_device((max_rows * 24 + 64 * 25 * 8) * 4).unwrap();
        let d_xn_ref = b.alloc_device(max_rows * h * 4).unwrap();
        let d_xn_fus = b.alloc_device(max_rows * h * 4).unwrap();
        let d_coll = b.alloc_device(max_rows * h * 4).unwrap();

        let rin_h: Vec<f32> = (0..max_rows * 4 * h).map(|i| ((i * 131 + 7) % 199) as f32 * 0.01 - 0.99).collect();
        let bout_h: Vec<f32> = (0..max_rows * h).map(|i| ((i * 73 + 11) % 173) as f32 * 0.01 - 0.86).collect();
        let pcoeff_h: Vec<f32> = (0..max_rows * 24).map(|i| 0.25 + ((i * 17) % 29) as f32 * 0.01).collect();
        let hc_fn_h: Vec<u16> = (0..24 * 4 * h).map(|i| {
            let v = (((i * 29 + 3) % 97) as f32 * 0.002 - 0.096).to_bits();
            (v >> 16) as u16
        }).collect();
        let hc_base_h: Vec<f32> = (0..24).map(|i| (i as f32 - 12.0) * 0.05).collect();
        let hc_scale_h: Vec<f32> = vec![0.3, 0.4, 0.5];
        let ln_w_h: Vec<f32> = (0..h).map(|i| 0.8 + (i % 41) as f32 * 0.01).collect();

        upload(d_rin, unsafe { std::slice::from_raw_parts(rin_h.as_ptr() as *const u8, rin_h.len() * 4) });
        upload(d_bout, unsafe { std::slice::from_raw_parts(bout_h.as_ptr() as *const u8, bout_h.len() * 4) });
        upload(d_pcoeff, unsafe { std::slice::from_raw_parts(pcoeff_h.as_ptr() as *const u8, pcoeff_h.len() * 4) });
        upload(d_hc_fn, unsafe { std::slice::from_raw_parts(hc_fn_h.as_ptr() as *const u8, hc_fn_h.len() * 2) });
        upload(d_hc_base, unsafe { std::slice::from_raw_parts(hc_base_h.as_ptr() as *const u8, hc_base_h.len() * 4) });
        upload(d_hc_scale, unsafe { std::slice::from_raw_parts(hc_scale_h.as_ptr() as *const u8, hc_scale_h.len() * 4) });
        upload(d_ln_w, unsafe { std::slice::from_raw_parts(ln_w_h.as_ptr() as *const u8, ln_w_h.len() * 4) });

        // Warm up GPU boost clocks first so rows=1 isn't measured at idle P-state!
        for _ in 0..200 {
            b.glm5_mhc_mix_pre_rmsnorm_f32(d_xn_fus, d_coll, d_coeff_fus, d_sout_fus, d_rin, d_bout, d_pcoeff, d_hc_fn, d_hc_base, d_hc_scale, d_ln_w, h, 8, 1e-5, 1e-6, 20, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();

        for &rows in &[1usize, 2usize, 5usize, 8usize, 16usize] {
            b.glm5_mhc_mix_f32(d_sout_ref, d_rin, d_bout, d_pcoeff, h, rows, stream).unwrap();
            b.glm5_mhc_pre_rmsnorm_f32(
                d_xn_ref, d_coll, d_coeff_ref, d_sout_ref,
                d_hc_fn, d_hc_base, d_hc_scale, d_ln_w,
                h, rows, 1e-5, 1e-6, 20, stream,
            ).unwrap();

            b.glm5_mhc_mix_pre_rmsnorm_f32(
                d_xn_fus, d_coll, d_coeff_fus, d_sout_fus,
                d_rin, d_bout, d_pcoeff,
                d_hc_fn, d_hc_base, d_hc_scale, d_ln_w,
                h, rows, 1e-5, 1e-6, 20, stream,
            ).unwrap();
            b.sync_stream(stream).unwrap();

            let s_ref = download_f32(d_sout_ref, rows * 4 * h);
            let s_fus = download_f32(d_sout_fus, rows * 4 * h);
            let c_ref = download_f32(d_coeff_ref, rows * 24);
            let c_fus = download_f32(d_coeff_fus, rows * 24);
            let x_ref = download_f32(d_xn_ref, rows * h);
            let x_fus = download_f32(d_xn_fus, rows * h);

            let max_diff = |a: &[f32], b: &[f32]| -> f32 {
                a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max)
            };
            let ds = max_diff(&s_ref, &s_fus);
            let dc = max_diff(&c_ref, &c_fus);
            let dx = max_diff(&x_ref, &x_fus);
            eprintln!("[mhc_mix_pre_rmsnorm rows={rows}] max_abs_diff: streams={ds:.2e} coeffs={dc:.2e} x_norm={dx:.2e}");
            assert!(ds < 1e-6, "streams mismatch rows={rows}: {ds}");
            assert!(dc < 1e-5, "coeffs mismatch rows={rows}: {dc}");
            assert!(dx < 1e-5, "x_norm mismatch rows={rows}: {dx}");

            // Benchmark 89 transitions (full GLM-5.3-Flash step!)
            let iters = 20;
            for _ in 0..4 {
                b.glm5_mhc_mix_f32(d_sout_ref, d_rin, d_bout, d_pcoeff, h, rows, stream).unwrap();
                b.glm5_mhc_pre_rmsnorm_f32(d_xn_ref, d_coll, d_coeff_ref, d_sout_ref, d_hc_fn, d_hc_base, d_hc_scale, d_ln_w, h, rows, 1e-5, 1e-6, 20, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters * 89 {
                b.glm5_mhc_mix_f32(d_sout_ref, d_rin, d_bout, d_pcoeff, h, rows, stream).unwrap();
                b.glm5_mhc_pre_rmsnorm_f32(d_xn_ref, d_coll, d_coeff_ref, d_sout_ref, d_hc_fn, d_hc_base, d_hc_scale, d_ln_w, h, rows, 1e-5, 1e-6, 20, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let unfused_ms = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;

            for _ in 0..4 {
                b.glm5_mhc_mix_pre_rmsnorm_f32(d_xn_fus, d_coll, d_coeff_fus, d_sout_fus, d_rin, d_bout, d_pcoeff, d_hc_fn, d_hc_base, d_hc_scale, d_ln_w, h, rows, 1e-5, 1e-6, 20, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let t1 = std::time::Instant::now();
            for _ in 0..iters * 89 {
                b.glm5_mhc_mix_pre_rmsnorm_f32(d_xn_fus, d_coll, d_coeff_fus, d_sout_fus, d_rin, d_bout, d_pcoeff, d_hc_fn, d_hc_base, d_hc_scale, d_ln_w, h, rows, 1e-5, 1e-6, 20, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let fused_ms = t1.elapsed().as_secs_f64() * 1e3 / iters as f64;
            eprintln!(
                "[mhc 89x/step rows={rows}] unfused={unfused_ms:.3} ms  fused={fused_ms:.3} ms  delta={:+.3} ms ({:.2}x)",
                fused_ms - unfused_ms, unfused_ms / fused_ms
            );
        }
    }

    #[test]
    fn glm5_dense_and_kda_microbench() {
        let b = CudaBackend::new(0).expect("CUDA device 0");
        let stream = b.create_stream(smalltide_core::QueueKind::Compute).unwrap();
        // Warm up GPU clocks
        let dummy = b.alloc_device(64 * 1024 * 1024).unwrap();
        let d_a = b.alloc_device(16 * 1024 * 1024).unwrap();
        let d_b = b.alloc_device(16 * 1024 * 1024).unwrap();
        for _ in 0..40 {
            b.vec_add(d_a, d_a, d_b, 4 * 1024 * 1024, stream).unwrap();
        }
        b.sync_stream(stream).unwrap();
        let _ = b.free_device(dummy);
        let _ = b.free_device(d_a);
        let _ = b.free_device(d_b);

        // 1. KDA forget gate microbench (64 heads x 128 dim, rows=4)
        {
            let nh = 64usize;
            let hd = 128usize;
            let rows = 4usize;
            let qkv = nh * hd;
            let d_g = b.alloc_device(rows * qkv * 4).unwrap();
            let d_beta = b.alloc_device(rows * nh * 4).unwrap();
            let d_fb = b.alloc_device(rows * qkv * 4).unwrap();
            let d_dt = b.alloc_device(qkv * 4).unwrap();
            let d_al = b.alloc_device(nh * 4).unwrap();
            for &lb in &[0.0f32, -16.0f32] {
                for _ in 0..20 {
                    b.glm5_kda_forget_gate_f32(d_g, Some(d_beta), d_fb, d_dt, d_al, nh, hd, rows, lb, stream).unwrap();
                }
                b.sync_stream(stream).unwrap();
                let iters = 400;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    b.glm5_kda_forget_gate_f32(d_g, Some(d_beta), d_fb, d_dt, d_al, nh, hd, rows, lb, stream).unwrap();
                }
                b.sync_stream(stream).unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                eprintln!("[kda_forget_gate rows={rows} lb={lb}] {us:.2} us/call | 34L={:.3} ms", us * 34.0 / 1000.0);
            }
            for buf in [d_g, d_beta, d_fb, d_dt, d_al] { let _ = b.free_device(buf); }
        }

        // 1b. Exact parity check: N8 vs N16 for single-segment and multi-segment FP8 WMMA
        {
            let rows = 5usize;
            let n_rows = 256usize;
            let k_cols = 512usize;
            let upload = |dst: smalltide_core::DeviceBuf, data: &[u8]| {
                let stg = b.alloc_pinned(data.len()).unwrap();
                unsafe { std::ptr::copy_nonoverlapping(data.as_ptr(), b.pinned_as_mut_slice(stg).unwrap().as_mut_ptr(), data.len()); }
                b.memcpy_h2d_async(dst, 0, stg, 0, data.len(), stream).unwrap();
                b.sync_stream(stream).unwrap();
                let _ = b.free_pinned(stg);
            };
            let download_f32 = |src: smalltide_core::DeviceBuf, n: usize| -> Vec<f32> {
                let stg = b.alloc_pinned(n * 4).unwrap();
                b.memcpy_d2h_async(stg, 0, src, 0, n * 4, stream).unwrap();
                b.sync_stream(stream).unwrap();
                let out: Vec<f32> = unsafe { b.pinned_as_mut_slice(stg).unwrap() }
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let _ = b.free_pinned(stg);
                out
            };
            let w0_h: Vec<u8> = (0..n_rows * k_cols).map(|i| ((i * 37 + 11) % 60) as u8).collect();
            let w1_h: Vec<u8> = (0..n_rows * k_cols).map(|i| ((i * 53 + 7) % 60) as u8).collect();
            let s0_h: Vec<f32> = (0..n_rows).map(|i| 0.01 + (i % 13) as f32 * 0.003).collect();
            let s1_h: Vec<f32> = (0..n_rows).map(|i| 0.02 + (i % 17) as f32 * 0.002).collect();
            let x_h: Vec<f32> = (0..rows * k_cols).map(|i| ((i * 19 + 3) % 41) as f32 * 0.05 - 1.0).collect();

            let d_w0 = b.alloc_device(w0_h.len()).unwrap();
            let d_w1 = b.alloc_device(w1_h.len()).unwrap();
            let d_s0 = b.alloc_device(s0_h.len() * 4).unwrap();
            let d_s1 = b.alloc_device(s1_h.len() * 4).unwrap();
            let d_x = b.alloc_device(x_h.len() * 4).unwrap();
            let d_y0_ref = b.alloc_device(rows * n_rows * 4).unwrap();
            let d_y1_ref = b.alloc_device(rows * n_rows * 4).unwrap();
            let d_y0_n8 = b.alloc_device(rows * n_rows * 4).unwrap();
            let d_y1_n8 = b.alloc_device(rows * n_rows * 4).unwrap();
            upload(d_w0, &w0_h);
            upload(d_w1, &w1_h);
            upload(d_s0, unsafe { std::slice::from_raw_parts(s0_h.as_ptr() as *const u8, s0_h.len() * 4) });
            upload(d_s1, unsafe { std::slice::from_raw_parts(s1_h.as_ptr() as *const u8, s1_h.len() * 4) });
            upload(d_x, unsafe { std::slice::from_raw_parts(x_h.as_ptr() as *const u8, x_h.len() * 4) });

            // Single-seg parity: small_rows_split_warps=0 uses N16, =4 uses N8
            b.set_small_rows_split_warps(0);
            b.gemm_fp8_rows(d_y0_ref, d_x, d_w0, d_s0, rows, n_rows, k_cols, stream).unwrap();
            b.set_small_rows_split_warps(4);
            b.gemm_fp8_rows(d_y0_n8, d_x, d_w0, d_s0, rows, n_rows, k_cols, stream).unwrap();
            let r0 = download_f32(d_y0_ref, rows * n_rows);
            let n0 = download_f32(d_y0_n8, rows * n_rows);
            let max_d0 = r0.iter().zip(&n0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("[wmma_n8 single parity] max_abs_diff = {max_d0:.2e}");
            assert!(max_d0 < 1e-4, "wmma_n8 single parity failed: {max_d0}");

            // Multi-seg parity
            let segs_ref = [
                super::GemvSegment { w: d_w0, row_scales: Some(d_s0), x: d_x, y: d_y0_ref, n_rows, k_cols, is_bf16: false },
                super::GemvSegment { w: d_w1, row_scales: Some(d_s1), x: d_x, y: d_y1_ref, n_rows, k_cols, is_bf16: false },
            ];
            let segs_n8 = [
                super::GemvSegment { w: d_w0, row_scales: Some(d_s0), x: d_x, y: d_y0_n8, n_rows, k_cols, is_bf16: false },
                super::GemvSegment { w: d_w1, row_scales: Some(d_s1), x: d_x, y: d_y1_n8, n_rows, k_cols, is_bf16: false },
            ];
            b.set_small_rows_split_warps(0);
            b.gemv_multi_rows(&segs_ref, rows, stream).unwrap();
            b.set_small_rows_split_warps(4);
            b.gemv_multi_rows(&segs_n8, rows, stream).unwrap();
            let mr0 = download_f32(d_y0_ref, rows * n_rows);
            let mn0 = download_f32(d_y0_n8, rows * n_rows);
            let mr1 = download_f32(d_y1_ref, rows * n_rows);
            let mn1 = download_f32(d_y1_n8, rows * n_rows);
            let md0 = mr0.iter().zip(&mn0).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            let md1 = mr1.iter().zip(&mn1).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            eprintln!("[wmma_n8 multi parity] max_abs_diff = ({md0:.2e}, {md1:.2e})");
            assert!(md0 < 1e-4 && md1 < 1e-4, "wmma_n8 multi parity failed: {md0}, {md1}");

            for buf in [d_w0, d_w1, d_s0, d_s1, d_x, d_y0_ref, d_y1_ref, d_y0_n8, d_y1_n8] { let _ = b.free_device(buf); }
        }

        // 1c. Router FP32 GEMM (`[288, 4096]`, rows=4 & rows=8): parity & COLD speed
        {
            let n_rows = 288usize;
            let k_cols = 4096usize;
            let n_cold = 42usize;
            let ws: Vec<smalltide_core::DeviceBuf> = (0..n_cold).map(|_| b.alloc_device(n_rows * k_cols * 4).unwrap()).collect();
            let d_x = b.alloc_device(8 * k_cols * 4).unwrap();
            let d_y0 = b.alloc_device(8 * n_rows * 4).unwrap();
            let d_y1 = b.alloc_device(8 * n_rows * 4).unwrap();
            for &r in &[4usize, 8usize] {
                for &mode in &[0u32, 8u32] {
                    b.set_small_rows_split_warps(mode);
                    for i in 0..n_cold { b.gemm_f32_rows(d_y0, d_x, ws[i], r, n_rows, k_cols, stream).unwrap(); }
                    b.sync_stream(stream).unwrap();
                    let t0 = std::time::Instant::now();
                    for rep in 0..4 {
                        for i in 0..n_cold { b.gemm_f32_rows(d_y0, d_x, ws[i], r, n_rows, k_cols, stream).unwrap(); }
                        let _ = rep;
                    }
                    b.sync_stream(stream).unwrap();
                    let us = t0.elapsed().as_secs_f64() * 1e6 / (4 * n_cold) as f64;
                    let gbs = (n_rows * k_cols * 4) as f64 / (us * 1e-6) / 1e9;
                    eprintln!("[router_f32 rows={r} mode={mode}] {us:5.2} us ({gbs:5.0} GB/s) | 42L={:.3} ms", us * 42.0 / 1000.0);
                }
            }
            for buf in ws { let _ = b.free_device(buf); }
            for buf in [d_x, d_y0, d_y1] { let _ = b.free_device(buf); }
        }

        // 2. Cold FP8 WMMA microbench across GLM-5.3 dense shapes (rows=4) with kw in {1, 2, 4, 8}
        let rows = 4usize;
        let shapes: &[(&str, usize, usize, usize, usize)] = &[
            ("KDA_QKV_3x[8192,4096]", 3, 8192, 4096, 34),
            ("KDA_O_[4096,8192]", 1, 4096, 8192, 34),
            ("SHARED_GU_2x[1536,4096]", 2, 1536, 4096, 42),
            ("SHARED_DOWN_[4096,1536]", 1, 4096, 1536, 42),
            ("DSA_QB_[20480,2048]", 1, 20480, 2048, 11),
            ("LM_HEAD_[154880,4096]", 1, 154880, 4096, 1),
        ];
        for &(name, n_seg, n_rows, k_cols, count) in shapes {
            let bytes_per_call = n_seg * n_rows * k_cols;
            let n_cold = ((512 * 1024 * 1024) / bytes_per_call.max(1)).clamp(2, 16);
            let ws: Vec<smalltide_core::DeviceBuf> = (0..n_cold * n_seg).map(|_| b.alloc_device(n_rows * k_cols).unwrap()).collect();
            let scs: Vec<smalltide_core::DeviceBuf> = (0..n_cold * n_seg).map(|_| b.alloc_device(n_rows * 4).unwrap()).collect();
            let x = b.alloc_device(rows * k_cols * 4).unwrap();
            let ys: Vec<smalltide_core::DeviceBuf> = (0..n_seg).map(|_| b.alloc_device(rows * n_rows * 4).unwrap()).collect();

            for &kw in &[1u32, 2u32, 4u32, 8u32] {
                b.set_small_rows_split_warps(kw);
                let run_one = |idx: usize| {
                    let base = (idx % n_cold) * n_seg;
                    if n_seg == 1 {
                        b.gemm_fp8_rows(ys[0], x, ws[base], scs[base], rows, n_rows, k_cols, stream).unwrap();
                    } else {
                        let segs: Vec<super::GemvSegment> = (0..n_seg)
                            .map(|s| super::GemvSegment {
                                w: ws[base + s],
                                row_scales: Some(scs[base + s]),
                                x,
                                y: ys[s],
                                n_rows,
                                k_cols,
                                is_bf16: false,
                            })
                            .collect();
                        b.gemv_multi_rows(&segs, rows, stream).unwrap();
                    }
                };
                for i in 0..n_cold { run_one(i); }
                b.sync_stream(stream).unwrap();
                let iters = if bytes_per_call > 200_000_000 { 20 } else { 80 };
                let t0 = std::time::Instant::now();
                for i in 0..iters { run_one(i); }
                b.sync_stream(stream).unwrap();
                let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
                let gbs = (bytes_per_call as f64) / (us * 1e-6) / 1e9;
                eprintln!(
                    "[{name} kw={kw}] {us:6.1} us ({gbs:6.0} GB/s) | {count}x = {:.2} ms/step",
                    us * count as f64 / 1000.0
                );
            }
            for buf in ws { let _ = b.free_device(buf); }
            for buf in scs { let _ = b.free_device(buf); }
            for buf in ys { let _ = b.free_device(buf); }
            let _ = b.free_device(x);
        }
    }

    #[test]
    fn glm5_prefill_microbench() {
        use smalltide_io::stide_pack::ExpertSlabLayout;
        let b = CudaBackend::new(0).expect("CUDA device 0");
        let stream = b.create_stream(smalltide_core::QueueKind::Compute).unwrap();
        let rows = 1024usize;
        let h = 4096usize;
        let inter = 2048usize;

        let upload = |dst: smalltide_core::DeviceBuf, data: &[u8]| {
            let stg = b.alloc_pinned(data.len()).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr(),
                    b.pinned_as_mut_slice(stg).unwrap().as_mut_ptr(),
                    data.len(),
                );
            }
            b.memcpy_h2d_async(dst, 0, stg, 0, data.len(), stream).unwrap();
            b.sync_stream(stream).unwrap();
            let _ = b.free_pinned(stg);
        };

        // 1. KDA recurrent prefill parity + bench (nh=64, D=128, seq_len=1024) x 34 layers
        let kda_34l_ms = {
            let download_f32 = |src: smalltide_core::DeviceBuf, n: usize| -> Vec<f32> {
                let stg = b.alloc_pinned(n * 4).unwrap();
                b.memcpy_d2h_async(stg, 0, src, 0, n * 4, stream).unwrap();
                b.sync_stream(stream).unwrap();
                let out: Vec<f32> = unsafe { b.pinned_as_mut_slice(stg).unwrap() }
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let _ = b.free_pinned(stg);
                out
            };
            // Exact FP32 parity: new chunk kernel (seq_len=64) vs reference prefill kernel (1-by-1 x 64)
            {
                let p_nh = 4usize;
                let p_sl = 64usize;
                let p_qkv = p_nh * 128;
                let st0: Vec<f32> = (0..p_nh * 128 * 128).map(|i| ((i * 29 + 7) % 101) as f32 * 0.002 - 0.1).collect();
                let qh: Vec<f32> = (0..p_sl * p_qkv).map(|i| ((i * 17 + 3) % 89) as f32 * 0.02 - 0.88).collect();
                let kh: Vec<f32> = (0..p_sl * p_qkv).map(|i| ((i * 31 + 5) % 83) as f32 * 0.02 - 0.82).collect();
                let vh: Vec<f32> = (0..p_sl * p_qkv).map(|i| ((i * 43 + 11) % 97) as f32 * 0.02 - 0.96).collect();
                let gh: Vec<f32> = (0..p_sl * p_qkv).map(|i| -0.05 - ((i * 13 + 1) % 37) as f32 * 0.02).collect();
                let bh: Vec<f32> = (0..p_sl * p_nh).map(|i| 0.1 + ((i * 7 + 2) % 19) as f32 * 0.04).collect();
                let d_o_ref = b.alloc_device(p_sl * p_qkv * 4).unwrap();
                let d_o_new = b.alloc_device(p_sl * p_qkv * 4).unwrap();
                let d_st_ref = b.alloc_device(st0.len() * 4).unwrap();
                let d_st_new = b.alloc_device(st0.len() * 4).unwrap();
                let d_q = b.alloc_device(qh.len() * 4).unwrap();
                let d_k = b.alloc_device(kh.len() * 4).unwrap();
                let d_v = b.alloc_device(vh.len() * 4).unwrap();
                let d_g = b.alloc_device(gh.len() * 4).unwrap();
                let d_b = b.alloc_device(bh.len() * 4).unwrap();
                upload(d_st_ref, unsafe { std::slice::from_raw_parts(st0.as_ptr() as *const u8, st0.len() * 4) });
                upload(d_st_new, unsafe { std::slice::from_raw_parts(st0.as_ptr() as *const u8, st0.len() * 4) });
                upload(d_q, unsafe { std::slice::from_raw_parts(qh.as_ptr() as *const u8, qh.len() * 4) });
                upload(d_k, unsafe { std::slice::from_raw_parts(kh.as_ptr() as *const u8, kh.len() * 4) });
                upload(d_v, unsafe { std::slice::from_raw_parts(vh.as_ptr() as *const u8, vh.len() * 4) });
                upload(d_g, unsafe { std::slice::from_raw_parts(gh.as_ptr() as *const u8, gh.len() * 4) });
                upload(d_b, unsafe { std::slice::from_raw_parts(bh.as_ptr() as *const u8, bh.len() * 4) });
                // Reference: 4 chunks of 16 (uses `glm5_kda_recurrent_prefill_f32`)
                for c in 0..4 {
                    let qoff = c * 16 * p_qkv * 4;
                    let boff = c * 16 * p_nh * 4;
                    b.glm5_kda_recurrent_to_f32(
                        d_o_ref.slice(qoff, 16 * p_qkv * 4),
                        d_st_ref,
                        d_q.slice(qoff, 16 * p_qkv * 4),
                        d_k.slice(qoff, 16 * p_qkv * 4),
                        d_v.slice(qoff, 16 * p_qkv * 4),
                        d_g.slice(qoff, 16 * p_qkv * 4),
                        d_b.slice(boff, 16 * p_nh * 4),
                        p_nh,
                        16,
                        None,
                        stream,
                    ).unwrap();
                }
                // New zero-barrier chunk kernel: single call with seq_len=64
                b.glm5_kda_recurrent_to_f32(d_o_new, d_st_new, d_q, d_k, d_v, d_g, d_b, p_nh, p_sl, None, stream).unwrap();
                b.sync_stream(stream).unwrap();
                let o_ref = download_f32(d_o_ref, p_sl * p_qkv);
                let o_new = download_f32(d_o_new, p_sl * p_qkv);
                let s_ref = download_f32(d_st_ref, st0.len());
                let s_new = download_f32(d_st_new, st0.len());
                let max_do = o_ref.iter().zip(&o_new).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                let max_ds = s_ref.iter().zip(&s_new).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
                eprintln!("[KDA chunk parity seq={p_sl}] max_abs_diff: out={max_do:.2e} state={max_ds:.2e}");
                assert!(max_do < 1e-4 && max_ds < 1e-4, "KDA chunk parity failed: out={max_do} state={max_ds}");
                for buf in [d_o_ref, d_o_new, d_st_ref, d_st_new, d_q, d_k, d_v, d_g, d_b] { let _ = b.free_device(buf); }
            }
            let nh = 64usize;
            let qkv = nh * 128;
            let d_out = b.alloc_device(rows * qkv * 4).unwrap();
            let d_st = b.alloc_device(nh * 128 * 128 * 4).unwrap();
            let d_q = b.alloc_device(rows * qkv * 4).unwrap();
            let d_k = b.alloc_device(rows * qkv * 4).unwrap();
            let d_v = b.alloc_device(rows * qkv * 4).unwrap();
            let d_g = b.alloc_device(rows * qkv * 4).unwrap();
            let d_beta = b.alloc_device(rows * nh * 4).unwrap();
            for _ in 0..3 {
                b.glm5_kda_recurrent_to_f32(d_out, d_st, d_q, d_k, d_v, d_g, d_beta, nh, rows, None, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let iters = 10;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                b.glm5_kda_recurrent_to_f32(d_out, d_st, d_q, d_k, d_v, d_g, d_beta, nh, rows, None, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let ms_1 = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let ms_34 = ms_1 * 34.0;
            eprintln!("[PF 1. KDA recurrent rows={rows}] {ms_1:.3} ms/L | 34L = {ms_34:.1} ms");
            for buf in [d_out, d_st, d_q, d_k, d_v, d_g, d_beta] { let _ = b.free_device(buf); }
            ms_34
        };

        // 2. EXL3 MoE Prefill WMMA (simulate 1 layer = ~160 unique experts, ~6000 pairs -> 3 batches of 2000 pairs!)
        let moe_42l_ms = {
            let n_slabs = 16usize; // 192 MiB total VRAM, safe alongside live server
            let lay = ExpertSlabLayout::for_exl3_bpw(h, inter, 4);
            let pool = b.alloc_device(n_slabs * lay.aligned_slab_bytes).unwrap();
            let base_addr = b.dev_ptr(pool).unwrap();
            let scale_offs = lay.exl3_scale_offsets(h, inter);
            let mut res = [0u32; 9];
            res[0] = 2u32;
            for i in 0..6 { res[1 + i] = scale_offs[i] as u32; }
            res[7] = 4u32;
            let hdr = smalltide_io::stide_pack::ExpertSlabHeader {
                w13_outer_scale: 1.0,
                w2_outer_scale: 1.0,
                w13_weight_offset: lay.w13_weight_offset as u32,
                w13_scale_offset: lay.w13_scale_offset as u32,
                w2_weight_offset: lay.w2_weight_offset as u32,
                w2_scale_offset: lay.w2_scale_offset as u32,
                dtype_tag: 2,
                _reserved: res,
            };
            let mut hdr_bytes = [0u8; 64];
            unsafe { std::ptr::copy_nonoverlapping((&hdr as *const _) as *const u8, hdr_bytes.as_mut_ptr(), 64); }
            let stg_h = b.alloc_pinned(64).unwrap();
            unsafe { std::ptr::copy_nonoverlapping(hdr_bytes.as_ptr(), b.pinned_as_mut_slice(stg_h).unwrap().as_mut_ptr(), 64); }
            for s in 0..n_slabs {
                b.memcpy_h2d_async(pool, s * lay.aligned_slab_bytes, stg_h, 0, 64, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let _ = b.free_pinned(stg_h);

            let pair_cap = 2048usize;
            let d_out = b.alloc_device(rows * h * 4).unwrap();
            let d_x = b.alloc_device(rows * h * 4).unwrap();
            let d_xh = b.alloc_device(pair_cap * 2 * h * 2).unwrap();
            let d_gu = b.alloc_device(pair_cap * 2 * inter * 4).unwrap();
            let d_mh = b.alloc_device(pair_cap * inter * 2).unwrap();
            let d_dh = b.alloc_device(pair_cap * h * 4).unwrap();

            // Realistic distribution for 1 batch (~56 tiles totaling 2016 pairs -> 3 batches = ~6048 pairs, ~168 tiles/layer!)
            // Mix of m=16, m=32, m=48, m=64 tiles (avg m=36)
            let mut uptrs = Vec::new();
            let mut tu = Vec::new();
            let mut tpoff = Vec::new();
            let mut tcnt = Vec::new();
            let mut pu = Vec::new();
            let mut pr = Vec::new();
            let mut rpids = vec![-1i32; rows * 8];
            let rpwts = vec![0.125f32; rows * 8];
            let tile_sizes = [16usize, 24, 32, 32, 32];
            let mut p_cur = 0usize;
            let mut ti = 0usize;
            while p_cur + 32 <= pair_cap {
                let m = tile_sizes[ti % tile_sizes.len()];
                let u = ti;
                uptrs.push(base_addr + ((ti % n_slabs) * lay.aligned_slab_bytes) as u64);
                tu.push(u as u32);
                tpoff.push(p_cur as u32);
                tcnt.push(m as u32);
                for j in 0..m {
                    let row = (p_cur + j) % rows;
                    let slot = (p_cur + j) / rows;
                    pu.push(u as u32);
                    pr.push(row as u32);
                    if slot < 8 {
                        rpids[row * 8 + slot] = (p_cur + j) as i32;
                    }
                }
                p_cur += m;
                ti += 1;
            }
            let num_tiles = tu.len();
            let num_pairs = pu.len();

            let d_uptrs = b.alloc_device(uptrs.len() * 8).unwrap();
            let d_tu = b.alloc_device(tu.len() * 4).unwrap();
            let d_tpoff = b.alloc_device(tpoff.len() * 4).unwrap();
            let d_tcnt = b.alloc_device(tcnt.len() * 4).unwrap();
            let d_pu = b.alloc_device(pu.len() * 4).unwrap();
            let d_pr = b.alloc_device(pr.len() * 4).unwrap();
            let d_rpids = b.alloc_device(rpids.len() * 4).unwrap();
            let d_rpwts = b.alloc_device(rpwts.len() * 4).unwrap();
            upload(d_uptrs, unsafe { std::slice::from_raw_parts(uptrs.as_ptr() as *const u8, uptrs.len() * 8) });
            upload(d_tu, unsafe { std::slice::from_raw_parts(tu.as_ptr() as *const u8, tu.len() * 4) });
            upload(d_tpoff, unsafe { std::slice::from_raw_parts(tpoff.as_ptr() as *const u8, tpoff.len() * 4) });
            upload(d_tcnt, unsafe { std::slice::from_raw_parts(tcnt.as_ptr() as *const u8, tcnt.len() * 4) });
            upload(d_pu, unsafe { std::slice::from_raw_parts(pu.as_ptr() as *const u8, pu.len() * 4) });
            upload(d_pr, unsafe { std::slice::from_raw_parts(pr.as_ptr() as *const u8, pr.len() * 4) });
            upload(d_rpids, unsafe { std::slice::from_raw_parts(rpids.as_ptr() as *const u8, rpids.len() * 4) });
            upload(d_rpwts, unsafe { std::slice::from_raw_parts(rpwts.as_ptr() as *const u8, rpwts.len() * 4) });

            for _ in 0..3 {
                b.exl3_4bpw_moe_prefill_wmma(d_out, d_x, d_xh, d_gu, d_mh, d_dh, d_uptrs, d_tu, d_tpoff, d_tcnt, d_pu, d_pr, d_rpids, d_rpwts, h, inter, rows, 8, num_tiles, num_pairs, 7.0, true, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let _ = b.set_kernel_timing(true);
            let _ = b.take_kernel_times();
            let iters = 15; // 5 layers worth of 3 batches
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                b.exl3_4bpw_moe_prefill_wmma(d_out, d_x, d_xh, d_gu, d_mh, d_dh, d_uptrs, d_tu, d_tpoff, d_tcnt, d_pu, d_pr, d_rpids, d_rpwts, h, inter, rows, 8, num_tiles, num_pairs, 7.0, true, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let wall_batch = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let ktimes = b.take_kernel_times();
            let _ = b.set_kernel_timing(false);
            let ms_layer = wall_batch * 3.0; // 3 batches of ~2000 pairs = ~6000 GPU pairs/layer
            let ms_42 = ms_layer * 42.0;
            eprintln!("[PF 2. EXL3 MoE WMMA 4bpw tiles={num_tiles} pairs={num_pairs}/batch x3] {wall_batch:.3} ms/batch | {ms_layer:.3} ms/L | 42L = {ms_42:.1} ms");
            for (name, cnt, ms) in &ktimes {
                eprintln!("    {name:40} {:6.3} ms/batch ({:5.1} ms / 42L)", ms / (*cnt as f64), (ms / (*cnt as f64)) * 3.0 * 42.0);
            }
            for buf in [pool, d_out, d_x, d_xh, d_gu, d_mh, d_dh, d_uptrs, d_tu, d_tpoff, d_tcnt, d_pu, d_pr, d_rpids, d_rpwts] { let _ = b.free_device(buf); }
            ms_42
        };

        // 3. Dense FP8 GEMMs at rows=1024
        let mut dense_total_ms = 0.0f64;
        let shapes: &[(&str, usize, usize, usize)] = &[
            ("KDA_QKV_[8192,4096]", 8192, 4096, 102),
            ("KDA_O_[4096,8192]", 4096, 8192, 34),
            ("KDA_FBGB_[8192,128]", 8192, 128, 68),
            ("SHARED_GU_[1536,4096]", 1536, 4096, 84),
            ("SHARED_DOWN_[4096,1536]", 4096, 1536, 42),
            ("DENSE_MLP_GU_[15360,4096]", 15360, 4096, 6),
            ("DENSE_MLP_DN_[4096,15360]", 4096, 15360, 3),
            ("DSA_QB_[20480,2048]", 20480, 2048, 11),
            ("DSA_O_[4096,8192]", 4096, 8192, 11),
        ];
        for &(name, n_rows, k_cols, count) in shapes {
            let d_w = b.alloc_device(n_rows * k_cols).unwrap();
            let d_sc = b.alloc_device(n_rows * 4).unwrap();
            let d_x = b.alloc_device(rows * k_cols * 4).unwrap();
            let d_y = b.alloc_device(rows * n_rows * 4).unwrap();
            for _ in 0..3 {
                b.gemm_fp8_rows(d_y, d_x, d_w, d_sc, rows, n_rows, k_cols, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let iters = 15;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                b.gemm_fp8_rows(d_y, d_x, d_w, d_sc, rows, n_rows, k_cols, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let ms_1 = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let tflops = (2.0 * rows as f64 * n_rows as f64 * k_cols as f64) / (ms_1 * 1e-3) / 1e12;
            let ms_tot = ms_1 * count as f64;
            dense_total_ms += ms_tot;
            eprintln!("[PF 3. FP8 {name:26}] {ms_1:.3} ms ({tflops:5.1} TFLOPS) | {count:3}x = {ms_tot:5.1} ms");
            for buf in [d_w, d_sc, d_x, d_y] { let _ = b.free_device(buf); }
        }

        // 4. mHC mix + pre_rmsnorm (89x, rows=1024)
        let mhc_89_ms = {
            let d_rin = b.alloc_device(rows * 4 * h * 4).unwrap();
            let d_bout = b.alloc_device(rows * h * 4).unwrap();
            let d_pcoeff = b.alloc_device((rows * 24 + 64 * 25 * 8) * 4).unwrap();
            let d_hc_fn = b.alloc_device(24 * 4 * h * 2).unwrap();
            let d_hc_base = b.alloc_device(24 * 4).unwrap();
            let d_hc_scale = b.alloc_device(3 * 4).unwrap();
            let d_ln_w = b.alloc_device(h * 4).unwrap();
            let d_sout = b.alloc_device(rows * 4 * h * 4).unwrap();
            let d_coeff = b.alloc_device((rows * 24 + 64 * 25 * 8) * 4).unwrap();
            let d_xn = b.alloc_device(rows * h * 4).unwrap();
            let d_coll = b.alloc_device(rows * h * 4).unwrap();
            for _ in 0..5 {
                b.glm5_mhc_mix_pre_rmsnorm_f32(d_xn, d_coll, d_coeff, d_sout, d_rin, d_bout, d_pcoeff, d_hc_fn, d_hc_base, d_hc_scale, d_ln_w, h, rows, 1e-5, 1e-6, 20, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let iters = 20;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                b.glm5_mhc_mix_pre_rmsnorm_f32(d_xn, d_coll, d_coeff, d_sout, d_rin, d_bout, d_pcoeff, d_hc_fn, d_hc_base, d_hc_scale, d_ln_w, h, rows, 1e-5, 1e-6, 20, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let ms_1 = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
            let ms_89 = ms_1 * 89.0;
            eprintln!("[PF 4. mHC mix+pre_rmsnorm rows={rows}] {ms_1:.3} ms/call | 89x = {ms_89:.1} ms");
            for buf in [d_rin, d_bout, d_pcoeff, d_hc_fn, d_hc_base, d_hc_scale, d_ln_w, d_sout, d_coeff, d_xn, d_coll] { let _ = b.free_device(buf); }
            ms_89
        };

        // 5. DSA MLA sparse attention WMMA (11x, nh=64, rows=1024, avg_ctx=512 and 2048)
        let dsa_11_ms = {
            let nh = 64usize;
            let topk_stride = 2048usize;
            let kv_toks = 4096usize;
            let d_olat = b.alloc_device(rows * nh * 512 * 4).unwrap();
            let d_qabs = b.alloc_device(rows * nh * 512 * 4).unwrap();
            let d_kv = b.alloc_device(kv_toks * 512).unwrap();
            let d_kvsc = b.alloc_device(kv_toks * 4).unwrap();
            let d_tt = b.alloc_device(rows * topk_stride * 4).unwrap();
            let d_tc = b.alloc_device(rows * 4).unwrap();
            let mut tt_h = vec![0i32; rows * topk_stride];
            for r in 0..rows {
                for j in 0..topk_stride { tt_h[r * topk_stride + j] = (j % kv_toks) as i32; }
            }
            upload(d_tt, unsafe { std::slice::from_raw_parts(tt_h.as_ptr() as *const u8, tt_h.len() * 4) });
            let mut last_ms = 0.0;
            for &cnt in &[512u32, 2048u32] {
                let tc_h = vec![cnt; rows];
                upload(d_tc, unsafe { std::slice::from_raw_parts(tc_h.as_ptr() as *const u8, tc_h.len() * 4) });
                for _ in 0..3 {
                    b.glm5_mla_sparse_attn_f32(d_olat, d_qabs, d_kv, Some(d_kvsc), d_tt, d_tc, nh, rows, topk_stride, true, 0.088, stream).unwrap();
                }
                b.sync_stream(stream).unwrap();
                let iters = 10;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    b.glm5_mla_sparse_attn_f32(d_olat, d_qabs, d_kv, Some(d_kvsc), d_tt, d_tc, nh, rows, topk_stride, true, 0.088, stream).unwrap();
                }
                b.sync_stream(stream).unwrap();
                let ms_1 = t0.elapsed().as_secs_f64() * 1e3 / iters as f64;
                last_ms = ms_1 * 11.0;
                eprintln!("[PF 5. DSA MLA WMMA rows={rows} topk={cnt}] {ms_1:.3} ms/L | 11L = {last_ms:.1} ms");
            }
            for buf in [d_olat, d_qabs, d_kv, d_kvsc, d_tt, d_tc] { let _ = b.free_device(buf); }
            last_ms
        };

        let est_sum = kda_34l_ms + moe_42l_ms + dense_total_ms + mhc_89_ms + dsa_11_ms;
        eprintln!(
            "=== PF SUMMARY (rows={rows}) === KDA={kda_34l_ms:.1}ms + MoE={moe_42l_ms:.1}ms + DenseFP8={dense_total_ms:.1}ms + mHC={mhc_89_ms:.1}ms + DSA_MLA={dsa_11_ms:.1}ms => {est_sum:.1} ms ({:.0} tok/s)",
            rows as f64 / (est_sum * 1e-3)
        );
    }

    #[test]
    fn qwen4_gdn_conv1d_silu_prefill_exact_and_inplace_safe() {
        let Ok(b) = CudaBackend::new(0) else { return; };
        let stream = b.create_stream(smalltide_core::QueueKind::Compute).unwrap();
        let dim = 8192usize;

        let mut w_h = vec![0.0f32; dim * 4];
        for i in 0..w_h.len() {
            w_h[i] = (((i.wrapping_mul(2654435761) >> 16) & 0xFFFF) as f32 / 65536.0) - 0.5;
        }
        let d_w = b.alloc_device(w_h.len() * 4).unwrap();
        let upload_f32 = |dst: smalltide_core::DeviceBuf, src: &[f32]| {
            let p = b.alloc_pinned(src.len() * 4).unwrap();
            unsafe {
                let sl = b.pinned_as_mut_slice(p).unwrap();
                sl.copy_from_slice(std::slice::from_raw_parts(src.as_ptr() as *const u8, src.len() * 4));
            }
            b.memcpy_h2d_async(dst, 0, p, 0, src.len() * 4, stream).unwrap();
            b.sync_stream(stream).unwrap();
            b.free_pinned(p).unwrap();
        };
        upload_f32(d_w, &w_h);

        // Verify 2 consecutive chunks (2048 then 1913) for BOTH out != x (2D prefill) and out == x (in-place).
        for &in_place in &[false, true] {
            let mut st_ref = vec![0.0f32; 3 * dim];
            for i in 0..st_ref.len() {
                st_ref[i] = (((i * 131 + 7) % 97) as f32 - 48.0) * 0.02;
            }
            let d_st = b.alloc_device(st_ref.len() * 4).unwrap();
            upload_f32(d_st, &st_ref);

            for (ci, &rows) in [2048usize, 1913usize].iter().enumerate() {
                let mut x_h = vec![0.0f32; rows * dim];
                for r in 0..rows {
                    for c in 0..dim {
                        let seed = (ci * 1_000_003 + r * 8191 + c * 31) % 251;
                        x_h[r * dim + c] = (seed as f32 - 125.0) * 0.015;
                    }
                }
                let mut out_ref = vec![0.0f32; rows * dim];
                for c in 0..dim {
                    let mut s0 = st_ref[c];
                    let mut s1 = st_ref[dim + c];
                    let mut s2 = st_ref[2 * dim + c];
                    let (w0, w1, w2, w3) = (w_h[c * 4], w_h[c * 4 + 1], w_h[c * 4 + 2], w_h[c * 4 + 3]);
                    for r in 0..rows {
                        let xv = x_h[r * dim + c];
                        let y = s0 * w0 + s1 * w1 + s2 * w2 + xv * w3;
                        out_ref[r * dim + c] = y / (1.0 + (-y).exp());
                        s0 = s1;
                        s1 = s2;
                        s2 = xv;
                    }
                    st_ref[c] = s0;
                    st_ref[dim + c] = s1;
                    st_ref[2 * dim + c] = s2;
                }

                let d_x = b.alloc_device(x_h.len() * 4).unwrap();
                let d_out = if in_place { d_x } else { b.alloc_device(x_h.len() * 4).unwrap() };
                upload_f32(d_x, &x_h);

                b.qwen4_gdn_conv1d_silu(d_out, d_st, d_x, d_w, None, dim, rows, stream).unwrap();

                let mut out_gpu = vec![0.0f32; rows * dim];
                let mut st_gpu = vec![0.0f32; 3 * dim];
                b.memcpy_d2h_sync(
                    unsafe { std::slice::from_raw_parts_mut(out_gpu.as_mut_ptr() as *mut u8, out_gpu.len() * 4) },
                    d_out,
                    0,
                    stream,
                )
                .unwrap();
                b.memcpy_d2h_sync(
                    unsafe { std::slice::from_raw_parts_mut(st_gpu.as_mut_ptr() as *mut u8, st_gpu.len() * 4) },
                    d_st,
                    0,
                    stream,
                )
                .unwrap();

                let max_out_err = out_gpu
                    .iter()
                    .zip(out_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                let max_st_err = st_gpu
                    .iter()
                    .zip(st_ref.iter())
                    .map(|(a, b)| (a - b).abs())
                    .fold(0.0f32, f32::max);
                eprintln!(
                    "[gdn-conv1d-test] in_place={in_place} chunk={ci} rows={rows}: max_out_err={max_out_err:.3e} max_st_err={max_st_err:.3e}"
                );
                assert!(
                    max_out_err < 1e-5,
                    "in_place={in_place} chunk={ci} rows={rows}: max_out_err={max_out_err}"
                );
                assert!(
                    max_st_err < 1e-6,
                    "in_place={in_place} chunk={ci} rows={rows}: max_st_err={max_st_err}"
                );

                b.free_device(d_x).unwrap();
                if !in_place {
                    b.free_device(d_out).unwrap();
                }
            }
            b.free_device(d_st).unwrap();
        }

        b.free_device(d_w).unwrap();
        b.destroy_stream(stream).unwrap();
    }

    #[test]
    fn qwen4_pinned_upload_event_prevents_multichunk_overwrite() {
        let Ok(b) = CudaBackend::new(0) else { return; };
        let stream = b.create_stream(smalltide_core::QueueKind::Compute).unwrap();
        let ev = b.create_event().unwrap();
        let elems = 2048 * 2048usize; // 16 MiB (matches Qwen4 2048-row emb_in)
        let bytes = elems * 4;
        let pinned = b.alloc_pinned(bytes).unwrap();
        let dev_in = b.alloc_device(bytes).unwrap();
        let dev_acc = b.alloc_device(bytes).unwrap();
        b.zero_f32(dev_acc, elems, stream).unwrap();

        let chunks = 14usize;
        let mut pending = false;
        for ch in 1..=chunks {
            if pending {
                b.sync_event(ev).unwrap();
            }
            let val = ch as f32;
            unsafe {
                let sl = b.pinned_as_mut_slice(pinned).unwrap();
                let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, elems);
                f32_sl.fill(val);
            }
            b.memcpy_h2d_async(dev_in, 0, pinned, 0, bytes, stream).unwrap();
            b.record_event(ev, stream).unwrap();
            pending = true;
            // Accumulate into dev_acc on GPU so each chunk has real stream work behind the H2D DMA.
            b.vec_add(dev_acc, dev_acc, dev_in, elems, stream).unwrap();
        }
        let mut got = vec![0.0f32; elems];
        b.memcpy_d2h_sync(
            unsafe { std::slice::from_raw_parts_mut(got.as_mut_ptr() as *mut u8, bytes) },
            dev_acc,
            0,
            stream,
        )
        .unwrap();
        let expected = (chunks * (chunks + 1) / 2) as f32; // 1 + 2 + ... + 14 = 105.0
        let max_err = got.iter().map(|&v| (v - expected).abs()).fold(0.0f32, f32::max);
        assert!(max_err < 1e-4, "pinned overwrite detected: expected {expected}, max_err={max_err}");

        b.free_device(dev_acc).unwrap();
        b.free_device(dev_in).unwrap();
        b.free_pinned(pinned).unwrap();
        b.destroy_event(ev).unwrap();
        b.destroy_stream(stream).unwrap();
    }

    #[test]
    fn qwen4_lmhead_argmax_and_mapped_ring_parity_and_bench() {
        let Ok(b) = CudaBackend::new(0) else { return; };
        let stream = b.create_stream(smalltide_core::QueueKind::Compute).unwrap();
        let copy_stream = b.create_stream(smalltide_core::QueueKind::AsyncCopyH2D).unwrap();
        let ev = b.create_event().unwrap();

        let vocab = 248_320usize;
        let k_cols = 2048usize;
        let max_rows = 8usize;
        let n_chunks = vocab.div_ceil(128);

        // Deterministic non-trivial FP8 weights + scales + activations (distinct winners per row).
        let mut h_w = vec![0x38u8; vocab * k_cols]; // +1.0 in FP8 E4M3
        let mut h_sc = vec![0.01f32; vocab];
        let winners = [17usize, 4099, 123_456, 200_001, 248_319, 65_535, 131_072, 999];
        for (r, &win) in winners.iter().enumerate() {
            // Make row `win` strongly aligned with activation row `r` by putting +2.0 (0x40) on unique segment.
            let seg = r * 64;
            for k in 0..k_cols {
                h_w[win * k_cols + k] = if k >= seg && k < seg + 64 { 0x48 } else { 0x00 }; // +4.0 on segment
            }
            h_sc[win] = 1.0;
        }
        let mut h_x = vec![0.01f32; max_rows * k_cols];
        for r in 0..max_rows {
            let seg = r * 64;
            for k in seg..seg + 64 {
                h_x[r * k_cols + k] = 2.0 + (r as f32) * 0.1;
            }
        }

        let d_w = b.alloc_device(h_w.len()).unwrap();
        let d_sc = b.alloc_device(h_sc.len() * 4).unwrap();
        let d_x = b.alloc_device(h_x.len() * 4).unwrap();
        let d_logits = b.alloc_device(max_rows * vocab * 4).unwrap();
        let d_argmax = b.alloc_device(max_rows * 4).unwrap();
        let d_arg_sc = b.alloc_device(max_rows * 64 * 4).unwrap();
        let p_up = b.alloc_pinned(h_w.len()).unwrap();

        let upload = |dst: smalltide_core::DeviceBuf, src: &[u8]| {
            unsafe {
                let sl = b.pinned_as_mut_slice(p_up).unwrap();
                sl[..src.len()].copy_from_slice(src);
            }
            b.memcpy_h2d_async(dst, 0, p_up, 0, src.len(), stream).unwrap();
            b.sync_stream(stream).unwrap();
        };
        upload(d_w, &h_w);
        upload(d_sc, unsafe { std::slice::from_raw_parts(h_sc.as_ptr() as *const u8, h_sc.len() * 4) });
        upload(d_x, unsafe { std::slice::from_raw_parts(h_x.as_ptr() as *const u8, h_x.len() * 4) });

        for &rows in &[1usize, 4, 8] {
            // Unfused baseline
            if rows == 1 {
                b.gemv_fp8(d_logits, d_x, d_w, d_sc, vocab, k_cols, stream).unwrap();
            } else {
                b.gemm_fp8_rows_decode(d_logits, d_x, d_w, d_sc, rows, vocab, k_cols, stream).unwrap();
            }
            b.argmax_rows_fast(d_argmax, d_arg_sc, d_logits, rows, vocab, stream).unwrap();
            let mut ref_ids = vec![0u32; rows];
            b.memcpy_d2h_sync(
                unsafe { std::slice::from_raw_parts_mut(ref_ids.as_mut_ptr() as *mut u8, rows * 4) },
                d_argmax,
                0,
                stream,
            )
            .unwrap();

            // Fused chunked argmax
            let part_bytes = rows * n_chunks * 4;
            let pv = d_logits.slice(0, part_bytes);
            let pi = d_logits.slice(part_bytes, part_bytes);
            let ov = d_logits.slice(part_bytes * 2, rows * 4);
            b.qwen4_lmhead_argmax(d_argmax, ov, pv, pi, d_x, d_w, d_sc, rows, vocab, k_cols, 128, stream)
                .unwrap();
            let mut got_ids = vec![0u32; rows];
            b.memcpy_d2h_sync(
                unsafe { std::slice::from_raw_parts_mut(got_ids.as_mut_ptr() as *mut u8, rows * 4) },
                d_argmax,
                0,
                stream,
            )
            .unwrap();
            assert_eq!(got_ids, ref_ids, "fused lmhead argmax mismatch at rows={rows}");
            for r in 0..rows {
                assert_eq!(got_ids[r] as usize, winners[r], "wrong winner at row={r}");
            }

            // Benchmark fused vs unfused (20 iters after warmup)
            let iters = 20usize;
            for _ in 0..5 {
                if rows == 1 {
                    b.gemv_fp8(d_logits, d_x, d_w, d_sc, vocab, k_cols, stream).unwrap();
                } else {
                    b.gemm_fp8_rows_decode(d_logits, d_x, d_w, d_sc, rows, vocab, k_cols, stream).unwrap();
                }
                b.argmax_rows_fast(d_argmax, d_arg_sc, d_logits, rows, vocab, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                if rows == 1 {
                    b.gemv_fp8(d_logits, d_x, d_w, d_sc, vocab, k_cols, stream).unwrap();
                } else {
                    b.gemm_fp8_rows_decode(d_logits, d_x, d_w, d_sc, rows, vocab, k_cols, stream).unwrap();
                }
                b.argmax_rows_fast(d_argmax, d_arg_sc, d_logits, rows, vocab, stream).unwrap();
            }
            b.sync_stream(stream).unwrap();
            let unfused_us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;

            for _ in 0..5 {
                b.qwen4_lmhead_argmax(d_argmax, ov, pv, pi, d_x, d_w, d_sc, rows, vocab, k_cols, 128, stream)
                    .unwrap();
            }
            b.sync_stream(stream).unwrap();
            let t1 = std::time::Instant::now();
            for _ in 0..iters {
                b.qwen4_lmhead_argmax(d_argmax, ov, pv, pi, d_x, d_w, d_sc, rows, vocab, k_cols, 128, stream)
                    .unwrap();
            }
            b.sync_stream(stream).unwrap();
            let fused_us = t1.elapsed().as_secs_f64() * 1e6 / iters as f64;
            eprintln!(
                "[cuda-lmhead-bench] rows={rows}: unfused={unfused_us:.1} us | fused={fused_us:.1} us ({:.2}x)",
                unfused_us / fused_us.max(1e-6)
            );
        }

        // Mapped coherent ring parity + round-trip latency vs memcpy_d2h_sync
        let (ring_dev, ring_pin) = b.alloc_host_signal(8 * (40 * 512 + 128)).unwrap();
        unsafe { b.pinned_as_mut_slice(ring_pin).unwrap().fill(0); }
        let d_route = b.alloc_device(8 * 64).unwrap();
        let mut h_route = [0u32; 8 * 16];
        for r in 0..8 {
            for k in 0..8 {
                h_route[r * 16 + k] = (r * 31 + k * 7) as u32;
                h_route[r * 16 + 8 + k] = (0.125f32 * (k as f32 + 1.0)).to_bits();
            }
        }
        upload(d_route, unsafe { std::slice::from_raw_parts(h_route.as_ptr() as *const u8, h_route.len() * 4) });

        let iters = 200usize;
        let t_ring = std::time::Instant::now();
        for seq in 1..=(iters as u64) {
            let slot = (seq as usize) % 8;
            let step_stride = 40 * 512 + 128;
            let step_dev = ring_dev.slice(slot * step_stride, step_stride);
            let layer = (seq as usize) % 40;
            b.qwen4_publish_route_mapped(d_route, step_dev, layer, 8, seq, stream).unwrap();
            b.record_event(ev, stream).unwrap();
            while !b.query_event(ev).unwrap() {
                std::hint::spin_loop();
            }
            let base = slot * step_stride + layer * 512;
            let sl = unsafe { b.pinned_as_mut_slice(ring_pin).unwrap() };
            let flag = u64::from_le_bytes(sl[base + 448..base + 456].try_into().unwrap());
            assert_eq!(flag, seq, "mapped ring seq mismatch at seq={seq}");
            for r in 0..8 {
                for k in 0..8 {
                    let id = u16::from_le_bytes([sl[base + (r * 8 + k) * 2], sl[base + (r * 8 + k) * 2 + 1]]) as u32;
                    assert_eq!(id, h_route[r * 16 + k]);
                }
            }
        }
        let ring_us = t_ring.elapsed().as_secs_f64() * 1e6 / iters as f64;

        let mut d2h_buf = [0u8; 8 * 64];
        let t_d2h = std::time::Instant::now();
        for _ in 0..iters {
            b.record_event(ev, stream).unwrap();
            b.stream_wait_event(copy_stream, ev).unwrap();
            b.memcpy_d2h_sync(&mut d2h_buf, d_route, 0, copy_stream).unwrap();
        }
        let d2h_us = t_d2h.elapsed().as_secs_f64() * 1e6 / iters as f64;
        eprintln!(
            "[cuda-ring-bench] 8-row route roundtrip: mapped_ring={ring_us:.1} us | copy_stream_d2h_sync={d2h_us:.1} us ({:.2}x)",
            d2h_us / ring_us.max(1e-6)
        );

        b.free_device(ring_dev).unwrap();
        b.free_pinned(ring_pin).unwrap();
        b.free_device(d_route).unwrap();
        b.free_device(d_w).unwrap();
        b.free_device(d_sc).unwrap();
        b.free_device(d_x).unwrap();
        b.free_device(d_logits).unwrap();
        b.free_device(d_argmax).unwrap();
        b.free_device(d_arg_sc).unwrap();
        b.free_pinned(p_up).unwrap();
        b.destroy_event(ev).unwrap();
        b.destroy_stream(copy_stream).unwrap();
        b.destroy_stream(stream).unwrap();
    }
}
