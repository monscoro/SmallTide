//! Full forward pass for Qwen4-35B-A3B (`rows = 1` decode, `rows <= 8` DFlash2 verify, and
//! `rows <= max_rows` chunked prefill), 100% generic over `B: ComputeBackend` (CUDA & ROCm HIP!).

use crate::config::Qwen4Config;
use crate::dream_tap::{
    apply_lora_branch, download_f32, download_u32, stream_target_sketch, upload_u32,
    pre_target_apply, pre_target_stash, value_target_forward_hook, Qwen4PreQsaBufs, Qwen4DreamHooks, Qwen4StreamOp, QWEN4_ROLE_ATTN_OUT, QWEN4_ROLE_SHARED_DOWN,
};
use crate::kv_pager::Qwen4KvPool;
use crate::pager::Qwen4TidePager;
use crate::ple::PleNgramStore;
use crate::state::{Qwen4Scratch, Qwen4SeqState};
use crate::vision::{build_mrope_chunk, QWEN4_IMAGE_PAD};
use crate::weights::{matmul_multi_rows, Qwen4AttnWeights, Qwen4DenseWeights, Qwen4HcWeights};
use smalltide_core::backend::{GroupedMoeParams, MoeDispatchParams};
use smalltide_core::{ComputeBackend, Result, Stream};

/// How to extract a `[H=2048]` DFlash2 auxiliary hidden tap from a Qwen4 layer (`[19, 23, 27, 31, 35]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DFlashTapMode {
    /// `mixed_input` from `mlp_hyper_connection` of the tapped layer.
    MlpMix,
    /// `mixed_input` from `attn_hyper_connection` of layer `L + 1` (post-layer L mixed residual!).
    NextAttnMix,
    /// Apply `weights.final_hc_mixer` to the 4 streams after layer `L` completes.
    FinalMixer,
    /// Mean across the 4 hyper-connection streams after layer `L` completes.
    MeanStreams,
    /// Sum across the 4 hyper-connection streams after layer `L` completes.
    SumStreams,
    /// `mixed_input` from `attn_hyper_connection` of layer `L`.
    AttnMix,
    /// Post-MoE+shared `block_out` of layer `L`.
    MlpOut,
    /// Stream 0 slice `[0..H]` after layer `L` completes.
    Stream0,
}

impl DFlashTapMode {
    pub fn from_env() -> Self {
        match std::env::var("SMALLTIDE_QWEN4_DFLASH_TAP")
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str()
        {
            "attn_mix" => Self::AttnMix,
            "mlp_mix" => Self::MlpMix,
            "next_attn_mix" => Self::NextAttnMix,
            "final_mixer" => Self::FinalMixer,
            "mean" => Self::MeanStreams,
            "sum" => Self::SumStreams,
            "mlp_out" => Self::MlpOut,
            "stream0" => Self::Stream0,
            _ => Self::NextAttnMix,
        }
    }
}

/// Runs `Qwen4MoeTextGatedResidual` (`hc_norm` -> `down` -> `/4` + `silu` -> `up` -> `mean(sigmoid(up)*h_norm)`),
/// plus `inj_raw = block_inject_weight(h_norm)` when `hc.inject.is_some()`.
/// When `h_norm_ready == true`, `sc.h_norm` was already computed by the preceding fused `qwen4_hc_inject`!
pub(crate) fn run_hc_pre<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    rows: usize,
    h_norm_ready: bool,
    x16_out: Option<smalltide_core::DeviceBuf>,
    stream: Stream,
) -> Result<bool> {
    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    if !h_norm_ready {
        backend.qwen4_rmsnorm_1plus(
            sc.h_norm,
            sc.hyper,
            hc.hc_norm,
            rows,
            c,
            h,
            true,
            cfg.rms_norm_eps,
            stream,
        )?;
    }
    if let Some(ref inj) = hc.inject {
        if rows <= 8 {
            if let (
                crate::weights::Qwen4LinearWeight::Fp8 { w: wd, scales: sd, n_rows: nd, k_cols: kd },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wi, scales: si, n_rows: ni, .. },
            ) = (&hc.down, inj)
            {
                // High-occupancy 272-block fused `hc.down + hc.inject` (16x higher SM saturation on 188 SMs!).
                backend.qwen4_hc_down_inj_fp8(
                    sc.hc_down, sc.hc_inj, sc.h_norm,
                    *wd, *sd, *wi, *si,
                    rows, *nd, *ni, *kd, stream,
                )?;
            } else {
                matmul_multi_rows(
                    backend,
                    &[(&hc.down, sc.h_norm, sc.hc_down), (inj, sc.h_norm, sc.hc_inj)],
                    rows,
                    stream,
                )?;
            }
        } else {
            matmul_multi_rows(
                backend,
                &[(&hc.down, sc.h_norm, sc.hc_down), (inj, sc.h_norm, sc.hc_inj)],
                rows,
                stream,
            )?;
        }
    } else {
        hc.down.matmul_rows(backend, sc.hc_down, sc.h_norm, rows, stream)?;
    }
    if rows <= 8 {
        if let crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. } = hc.up {
            // Fused `scale_silu(hc_down / 4)` + FP8 `hc.up [8192, 256]` + `hc_mix_reduce -> x_mixed`
            // (+ optional free piggyback `x16_out` across 256 blocks so router kernels skip x->x16!).
            backend.qwen4_hc_up_mix_reduce_fp8(
                sc.x_mixed,
                x16_out,
                sc.hc_down,
                w,
                scales,
                sc.h_norm,
                rows,
                c,
                h,
                stream,
            )?;
            return Ok(x16_out.is_some());
        }
    }
    backend.qwen4_scale_silu(
        sc.hc_down,
        1.0 / (c as f32),
        rows * cfg.hc_lowrank,
        stream,
    )?;
    hc.up.matmul_rows(backend, sc.hc_up, sc.hc_down, rows, stream)?;
    backend.qwen4_hc_mix_reduce(sc.x_mixed, sc.hc_up, sc.h_norm, rows, c, h, stream)?;
    Ok(false)
}

/// Executes Qwen4 forward pass over `tokens` (`1 <= tokens.len() <= sc.max_rows`) starting at `state.pos`.
///
/// - Writes final mixed hidden states `[rows, H]` into `sc.x_mixed`.
/// - If `compute_logits_rows > 0`, computes `lm_head` for the last `compute_logits_rows` rows into `sc.logits`.
/// - If `tap_layers` is `Some(&[19, 23, 27, 31, 35])`, records those 5 layers' `[rows, H]` into `sc.dflash_taps[0..5]`.
/// - Advances `state.pos += rows`.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_rows<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    weights: &Qwen4DenseWeights<B>,
    ple_store: Option<&PleNgramStore>,
    pager: &mut Qwen4TidePager<B>,
    kv_pool: &mut Qwen4KvPool<B>,
    state: &mut Qwen4SeqState<B>,
    sc: &Qwen4Scratch<B>,
    tokens: &[u32],
    compute_logits_rows: usize,
    tap_layers: Option<&[usize; 5]>,
    tap_mode: DFlashTapMode,
    record_conv_hist: bool,
    stream: Stream,
) -> Result<()> {
    qwen4_forward_rows_inner(
        backend,
        cfg,
        weights,
        ple_store,
        pager,
        kv_pool,
        state,
        sc,
        tokens,
        compute_logits_rows,
        tap_layers,
        tap_mode,
        record_conv_hist,
        None,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn qwen4_forward_rows_inner<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    weights: &Qwen4DenseWeights<B>,
    ple_store: Option<&PleNgramStore>,
    pager: &mut Qwen4TidePager<B>,
    kv_pool: &mut Qwen4KvPool<B>,
    state: &mut Qwen4SeqState<B>,
    sc: &Qwen4Scratch<B>,
    tokens: &[u32],
    compute_logits_rows: usize,
    tap_layers: Option<&[usize; 5]>,
    tap_mode: DFlashTapMode,
    record_conv_hist: bool,
    mut dream_hooks: Option<&mut Qwen4DreamHooks<'_>>,
    stream: Stream,
) -> Result<()> {
    let rows = tokens.len();
    if rows == 0 {
        return Ok(());
    }
    let pos0 = state.pos;
    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    let hc_h = cfg.hc_hidden_size();

    // Ensure KV pages cover [0, pos0 + rows).
    state.ensure_pages(pos0 + rows, kv_pool, stream)?;

    // 1. CPU embed_tokens + PLE n-gram lookups FIRST, then issue H2D DMAs back-to-back BEFORE
    //    launching any GPU kernels so all 40 layers capture into ONE uninterrupted CUDA Graph!
    //    Map any synthetic prefix-cache image IDs (bit 31 set) back to QWEN4_IMAGE_PAD so both
    //    embed_tokens fallback and PLE n-gram hashes match HuggingFace bit-for-bit.
    let real_tokens: std::borrow::Cow<'_, [u32]> = if tokens.iter().any(|&t| (t & 0x8000_0000) != 0) {
        std::borrow::Cow::Owned(
            tokens
                .iter()
                .map(|&t| if (t & 0x8000_0000) != 0 { QWEN4_IMAGE_PAD } else { t })
                .collect(),
        )
    } else {
        std::borrow::Cow::Borrowed(tokens)
    };
    // Wait for any previous chunk/step's async H2D reads from `pinned_in`/`pinned_ple`/`pinned_mrope`
    // before overwriting them on the CPU!
    sc.wait_pinned_uploads()?;
    let emb_bytes = rows * h * 4;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
        let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows * h);
        weights.lookup_embeddings(&real_tokens, f32_sl);
        if !state.image_rows.is_empty() {
            for (img_start, img_data) in &state.image_rows {
                let img_toks = img_data.len() / h;
                let img_end = img_start + img_toks;
                let ov_start = pos0.max(*img_start);
                let ov_end = (pos0 + rows).min(img_end);
                if ov_start < ov_end {
                    let dst_r0 = ov_start - pos0;
                    let src_r0 = ov_start - img_start;
                    let cnt = ov_end - ov_start;
                    f32_sl[dst_r0 * h..(dst_r0 + cnt) * h]
                        .copy_from_slice(&img_data[src_r0 * h..(src_r0 + cnt) * h]);
                }
            }
        }
    }
    if record_conv_hist {
        state.ple.prev_tokens_snap = state.ple.prev_tokens;
    }
    let mut ple_ready = false;
    let mut ple_bytes = 0usize;
    if let Some(store) = ple_store {
        if !cfg.ple_layer_indices.is_empty() {
            let n_ple = rows * cfg.ple_embed_dim;
            unsafe {
                let sl = backend.pinned_as_mut_slice(sc.pinned_ple)?;
                let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, n_ple);
                store.lookup_tokens(&mut state.ple.prev_tokens, &real_tokens, f32_sl)?;
            }
            ple_bytes = n_ple * 4;
            ple_ready = true;
        }
    }
    // Optional 3D interleaved M-RoPE positions for chunks overlapping any image span.
    let chunk_has_image = state
        .image_spans
        .iter()
        .any(|sp| sp.start < pos0 + rows && sp.end() > pos0);
    let (mrope_pos_opt, rope_delta_eff, next_rope_delta) = if chunk_has_image {
        let (thw, end_delta) = build_mrope_chunk(&state.image_spans, pos0, rows);
        let mbytes = rows * 3 * 4;
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_mrope)?;
            std::ptr::copy_nonoverlapping(thw.as_ptr() as *const u8, sl.as_mut_ptr(), mbytes);
        }
        backend.memcpy_h2d_async(sc.mrope_pos, 0, sc.pinned_mrope, 0, mbytes, stream)?;
        (Some(sc.mrope_pos), 0i32, end_delta)
    } else {
        (None, state.rope_delta, state.rope_delta)
    };
    let watch_this = pager.watch_routes && rows <= 8;
    pager.begin_step_rescues(rows);
    pager.wait_pending_adapt(stream)?;
    let doorbell_step = if rows <= 8 && !watch_this && dream_hooks.is_none() && pager.doorbell_enabled() {
        pager.doorbell_begin_step()
    } else {
        None
    };
    if doorbell_step.is_none() {
        pager.ring_begin_step();
    }
    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
    if ple_ready {
        backend.memcpy_h2d_async(sc.ple_emb, 0, sc.pinned_ple, 0, ple_bytes, stream)?;
    }
    sc.mark_pinned_uploads(stream)?;
    // Tag AutoGraph with `(rows, record_conv_hist)` so Adaptive-K MTP (`m = 2..8`) keeps an
    // independent cached CuGraphExec per verify width instead of thrashing 400+ node params/step.
    backend.tag_auto_graph(
        stream,
        0x5157_4E34_0000_0000u64 | (rows as u64) | ((record_conv_hist as u64) << 16),
    );
    if record_conv_hist {
        if let Some(ref v) = sc.verify {
            // Batch all QSA ik_tail snapshots into 1 single kernel launch inside the CUDA Graph!
            let mut snaps = Vec::with_capacity(state.qsa.len());
            for (q, &snap) in state.qsa.iter().zip(v.qsa_ik_tail_snap.iter()) {
                snaps.push((snap, q.ik_tail, q.ik_tail.size_bytes / 4));
            }
            backend.vec_copy_batch(&snaps, stream)?;
        }
    }
    backend.qwen4_repeat_hc(sc.hyper, sc.emb_in, rows, c, h, stream)?;

    let mut qsa_idx = 0usize;
    let mut gdn_idx = 0usize;
    let mut h_norm_ready = false;

    static PROF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let prof = *PROF.get_or_init(|| {
        std::env::var("SMALLTIDE_QWEN4_PROFILE").map_or(false, |v| v.trim() == "1")
    }) && rows >= 64;
    let mut t_hc = 0.0f64;
    let mut t_gdn_proj = 0.0f64;
    let mut t_gdn_core = 0.0f64;
    let mut t_qsa_proj = 0.0f64;
    let mut t_qsa_idx = 0.0f64;
    let mut t_qsa_attn = 0.0f64;
    let mut t_shared_router = 0.0f64;
    let mut t_moe = 0.0f64;
    let mut t_inject = 0.0f64;
    let sync_mark = |enabled: bool| -> std::time::Instant {
        if enabled {
            let _ = backend.sync_stream(stream);
        }
        std::time::Instant::now()
    };

    if watch_this {
        pager.begin_watched_route();
    }

    for layer_idx in 0..cfg.num_hidden_layers {
        let lw = &weights.layers[layer_idx];

        // ---- Optional Layer-1 PLE injection (runs BEFORE attn_hyper_connection!) ----
        if let Some(ref ple_w) = lw.ple {
            if ple_ready {
                matmul_multi_rows(
                    backend,
                    &[(&ple_w.key_proj, sc.ple_emb, sc.ple_key), (&ple_w.value_proj, sc.ple_emb, sc.ple_val)],
                    rows,
                    stream,
                )?;
                backend.qwen4_rmsnorm_1plus(sc.ple_key, sc.ple_key, ple_w.norm_key, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                backend.qwen4_rmsnorm_1plus(sc.h_norm, sc.hyper, ple_w.norm_query, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                backend.qwen4_ple_gate(sc.ple_gv, sc.ple_key, sc.h_norm, sc.ple_val, rows, c, h, stream)?;
                backend.qwen4_rmsnorm_1plus(sc.ple_gv_norm, sc.ple_gv, ple_w.norm_conv, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                let ple_hist = if record_conv_hist {
                    sc.verify.as_ref().map(|v| v.ple_conv_hist)
                } else {
                    None
                };
                backend.qwen4_ple_conv_add(
                    sc.hyper,
                    state.ple.conv,
                    sc.ple_gv,
                    sc.ple_gv_norm,
                    ple_w.conv1d_w,
                    ple_hist,
                    hc_h,
                    rows,
                    stream,
                )?;
                h_norm_ready = false; // hyper was updated by PLE
            }
        }

        // ---- Sub-block 1: Attention Hyper-Connection + GDN / QSA ----
        backend.seg_mark("hc_pre_attn", stream);
        let tp0 = sync_mark(prof);
        let _ = run_hc_pre(backend, cfg, &lw.attn_hc, sc, rows, h_norm_ready, None, stream)?;
        if prof { let _ = backend.sync_stream(stream); t_hc += tp0.elapsed().as_secs_f64() * 1000.0; }

        if let Some(taps) = tap_layers {
            if tap_mode == DFlashTapMode::AttnMix {
                if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                }
            } else if tap_mode == DFlashTapMode::NextAttnMix && layer_idx > 0 {
                if let Some(slot) = taps.iter().position(|&id| id + 1 == layer_idx) {
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                }
            }
        }

        backend.seg_mark("attn_block", stream);
        match &lw.attn {
            Qwen4AttnWeights::Gdn(g) => {
                let tp_g0 = sync_mark(prof);
                let gi = gdn_idx;
                let gs = &state.gdn[gi];
                gdn_idx += 1;
                matmul_multi_rows(
                    backend,
                    &[
                        (&g.in_proj_qkv, sc.x_mixed, sc.gdn_qkv),
                        (&g.in_proj_z, sc.x_mixed, sc.gdn_z),
                        (&g.in_proj_a, sc.x_mixed, sc.gdn_a),
                        (&g.in_proj_b, sc.x_mixed, sc.gdn_b),
                    ],
                    rows,
                    stream,
                )?;
                // Optional Dream hook: experimental gate target (`in_proj_z`)
                if let Some(ref dh) = dream_hooks {
                    pre_target_apply(backend, dh, layer_idx, sc.x_mixed, sc.gdn_z, g.in_proj_z.dims().0, rows, stream)?;
                }
                backend.seg_mark("attn_core", stream);
                let tp_g1 = sync_mark(prof);
                if prof { t_gdn_proj += tp_g0.elapsed().as_secs_f64() * 1000.0; }

                let v_ref = if record_conv_hist { sc.verify.as_ref() } else { None };
                let hist = v_ref.map(|v| v.gdn_conv_hist[gi]);
                // For 2D-parallel prefill (`rows >= 128`, no hist), write conv1d output into the
                // unused `sc.qsa_qg` scratch buffer (`out != x`) so tile boundaries never race!
                let qkv_out = if let Some(v) = v_ref {
                    v.gdn_verify_qkv[gi]
                } else if rows >= 128 && sc.qsa_qg.size_bytes >= rows * cfg.gdn_conv_dim() * 4 {
                    sc.qsa_qg
                } else {
                    sc.gdn_qkv
                };
                let beta_out = v_ref.map_or(sc.gdn_beta, |v| v.gdn_verify_beta[gi]);
                let g_out = v_ref.map_or(sc.gdn_g, |v| v.gdn_verify_g[gi]);
                let ssm_out = v_ref.map_or(gs.ssm, |v| v.gdn_ssm_snap[gi]);
                if rows <= 16 {
                    backend.qwen4_gdn_conv1d_silu_gate(
                        qkv_out,
                        gs.conv,
                        sc.gdn_qkv,
                        g.conv1d_w,
                        hist,
                        beta_out,
                        g_out,
                        sc.gdn_a,
                        sc.gdn_b,
                        g.a_log,
                        g.dt_bias,
                        cfg.gdn_conv_dim(),
                        cfg.linear_num_value_heads,
                        rows,
                        stream,
                    )?;
                } else {
                    backend.qwen4_gdn_conv1d_silu(
                        qkv_out,
                        gs.conv,
                        sc.gdn_qkv,
                        g.conv1d_w,
                        hist,
                        cfg.gdn_conv_dim(),
                        rows,
                        stream,
                    )?;
                    backend.qwen4_gdn_gate(
                        beta_out,
                        g_out,
                        sc.gdn_a,
                        sc.gdn_b,
                        g.a_log,
                        g.dt_bias,
                        cfg.linear_num_value_heads,
                        rows,
                        stream,
                    )?;
                }
                backend.qwen4_gdn_recurrent(
                    sc.gdn_out,
                    ssm_out,
                    gs.ssm,
                    qkv_out,
                    beta_out,
                    g_out,
                    cfg.linear_num_key_heads,
                    cfg.linear_num_value_heads,
                    rows,
                    stream,
                )?;
                backend.qwen4_rmsnorm_gated(
                    sc.gdn_out,
                    sc.gdn_out,
                    sc.gdn_z,
                    g.norm_w,
                    cfg.linear_num_value_heads,
                    rows,
                    cfg.rms_norm_eps,
                    cfg.gdn_use_silu_gate,
                    stream,
                )?;
                let tp_g2 = sync_mark(prof);
                if prof { t_gdn_core += tp_g1.elapsed().as_secs_f64() * 1000.0; }
                if let Some(ref mut dh) = dream_hooks {
                    let cur_slice = dh.cur_slice;
                    if let Some(ref mut ctx) = dh.stream_ctx {
                        pre_target_stash(
                            backend, ctx, layer_idx, sc.x_mixed, sc.gdn_z, h, g.out_proj.k_cols(), None, pos0, cur_slice, stream,
                        )?;
                    }
                }
                g.out_proj.matmul_rows(backend, sc.block_out, sc.gdn_out, rows, stream)?;
                if prof { let _ = backend.sync_stream(stream); t_gdn_proj += tp_g2.elapsed().as_secs_f64() * 1000.0; }
            }
            Qwen4AttnWeights::Qsa(q) => {
                let tp_q0 = sync_mark(prof);
                let qi = qsa_idx;
                let qs = &state.qsa[qi];
                let kc = kv_pool.k_cache[qi];
                let ks = kv_pool.k_scales[qi];
                let vc = kv_pool.v_cache[qi];
                let vs = kv_pool.v_scales[qi];
                qsa_idx += 1;

                let idx_qk_buf = if record_conv_hist {
                    sc.verify.as_ref().map_or(sc.qsa_idx_qk, |v| v.qsa_verify_idx_qk[qi])
                } else {
                    sc.qsa_idx_qk
                };
                matmul_multi_rows(
                    backend,
                    &[
                        (&q.q_proj, sc.x_mixed, sc.qsa_qg),
                        (&q.k_proj, sc.x_mixed, sc.qsa_k),
                        (&q.v_proj, sc.x_mixed, sc.qsa_v),
                        (&q.index_qk_proj, sc.x_mixed, idx_qk_buf),
                    ],
                    rows,
                    stream,
                )?;

                // Optional Dream hook: experimental gate / query target (`q_proj`)
                if let Some(ref dh) = dream_hooks {
                    pre_target_apply(backend, dh, layer_idx, sc.x_mixed, sc.qsa_qg, q.q_proj.dims().0, rows, stream)?;
                }

                // Optional Dream hook 0: `v_proj` F32 LoRA side-branch (before the value is quantized into the KV cache)
                if let Some(ref mut dh) = dream_hooks {
                    if let Some(lora) = dh.lora {
                        if let Some(Some(mat)) = lora.attn_value.get(layer_idx) {
                            let vs = lora.value_scales.get(layer_idx).copied().unwrap_or(0.0);
                            apply_lora_branch(backend, lora, mat, vs, sc.x_mixed, sc.qsa_v, rows, stream)?;
                        }
                    }
                }

                backend.qwen4_qsa_prep(
                    sc.qsa_q,
                    sc.qsa_gate,
                    kc,
                    ks,
                    vc,
                    vs,
                    sc.qsa_qg,
                    sc.qsa_k,
                    sc.qsa_v,
                    q.q_norm,
                    q.k_norm,
                    state.page_table_gpu,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    pos0,
                    rows,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    mrope_pos_opt,
                    rope_delta_eff,
                    stream,
                )?;

                backend.seg_mark("qsa_idx", stream);
                let tp_q1 = sync_mark(prof);
                if prof { t_qsa_proj += tp_q0.elapsed().as_secs_f64() * 1000.0; }
                let budget_groups = cfg.budget_groups();
                backend.qwen4_qsa_indexer(
                    sc.qsa_iq,
                    sc.qsa_scores,
                    sc.qsa_topk,
                    qs.ik_comp,
                    qs.ik_tail,
                    idx_qk_buf,
                    q.index_q_ln,
                    q.index_k_ln,
                    pos0,
                    rows,
                    sc.max_groups,
                    budget_groups,
                    cfg.rope_theta,
                    cfg.rms_norm_eps,
                    mrope_pos_opt,
                    rope_delta_eff,
                    stream,
                )?;
                backend.seg_mark("attn_core", stream);
                let tp_q2 = sync_mark(prof);
                if prof { t_qsa_idx += tp_q1.elapsed().as_secs_f64() * 1000.0; }

                let max_complete_groups = (pos0 + rows) / cfg.indexer_compress_ratio;
                let topk_opt = if max_complete_groups > budget_groups {
                    Some(sc.qsa_topk)
                } else {
                    None
                };
                // Choose Split-K splits for low-row decode/verify when KV length is large.
                let n_eff_keys = if topk_opt.is_some() {
                    cfg.indexer_budget + 3
                } else {
                    pos0 + rows
                };
                let num_splits = if rows <= 16 && n_eff_keys >= 64 {
                    (n_eff_keys / 32).clamp(2, sc.max_splits)
                } else {
                    1
                };

                backend.qwen4_qsa_attn(
                    sc.qsa_out,
                    sc.qsa_part_o,
                    sc.qsa_part_m,
                    sc.qsa_part_l,
                    sc.qsa_q,
                    sc.qsa_gate,
                    kc,
                    ks,
                    vc,
                    vs,
                    state.page_table_gpu,
                    topk_opt,
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    pos0,
                    rows,
                    budget_groups,
                    num_splits,
                    stream,
                )?;
                let tp_q3 = sync_mark(prof);
                if prof { t_qsa_attn += tp_q2.elapsed().as_secs_f64() * 1000.0; }
                q.o_proj.matmul_rows(backend, sc.block_out, sc.qsa_out, rows, stream)?;
                if prof { let _ = backend.sync_stream(stream); t_qsa_proj += tp_q3.elapsed().as_secs_f64() * 1000.0; }
                if let Some(ref mut dh) = dream_hooks {
                    let cur_slice = dh.cur_slice;
                    if let Some(ref mut ctx) = dh.stream_ctx {
                        let bufs = Qwen4PreQsaBufs { qg: sc.qsa_qg, q_rot: sc.qsa_q, topk: topk_opt, budget_groups };
                        pre_target_stash(
                            backend, ctx, layer_idx, sc.x_mixed, sc.qsa_gate, h, q.o_proj.k_cols(), Some(bufs), pos0, cur_slice, stream,
                        )?;
                    }
                }
                // Optional Dream hook: experimental `v_proj` targets (attention pattern held fixed)
                if let Some(ref mut dh) = dream_hooks {
                    let cur_slice = dh.cur_slice;
                    if let Some(ref mut ctx) = dh.stream_ctx {
                        if ctx.value.is_some() {
                            value_target_forward_hook(
                                backend,
                                ctx,
                                layer_idx,
                                sc.x_mixed,
                                sc.qsa_q,
                                sc.qsa_gate,
                                kc,
                                ks,
                                state.page_table_gpu,
                                topk_opt,
                                cfg.num_attention_heads,
                                cfg.num_key_value_heads,
                                cfg.head_dim,
                                budget_groups,
                                pos0,
                                rows,
                                cur_slice,
                                stream,
                            )?;
                        }
                    }
                }
            }
        }

        // Optional Dream hook 1: AttnOut F32 LoRA side-branch / Sketch / Stage 2B stash
        if let Some(ref mut dh) = dream_hooks {
            let (x_attn_buf, attn_in_f) = match &lw.attn {
                Qwen4AttnWeights::Gdn(g) => (sc.gdn_out, g.out_proj.k_cols()),
                Qwen4AttnWeights::Qsa(q) => (sc.qsa_out, q.o_proj.k_cols()),
            };
            if let Some(lora) = dh.lora {
                if let Some(ref mat) = lora.attn_out[layer_idx] {
                    apply_lora_branch(backend, lora, mat, lora.scales[layer_idx], x_attn_buf, sc.block_out, rows, stream)?;
                }
            }
            let (local_r0, resp_r0, nr) = dh.cur_slice;
            if let Some(inj) = dh.inject {
                if nr > 0 && inj.layer_idx == layer_idx && inj.role == QWEN4_ROLE_ATTN_OUT {
                    backend.tsuki_axpy(
                        sc.block_out.slice(local_r0 * h * 4, nr * h * 4),
                        inj.d_delta.slice(resp_r0 * h * 4, nr * h * 4),
                        inj.eps,
                        nr * h,
                        stream,
                    )?;
                }
            }
            if nr > 0 {
                if let Some(ref mut ctx) = dh.stream_ctx {
                    match ctx.op {
                        Qwen4StreamOp::Phase0U0Sketch | Qwen4StreamOp::Stage1QSketchFused => {
                            for slot in &ctx.layer_targets[layer_idx] {
                                if slot.role == QWEN4_ROLE_ATTN_OUT {
                                    stream_target_sketch(backend, ctx, slot, x_attn_buf, local_r0, resp_r0, nr, stream)?;
                                }
                            }
                        }
                        Qwen4StreamOp::Stage2BWoodbury => {
                            let st = &mut ctx.stashes[layer_idx];
                            st.x_attn = download_f32(
                                backend,
                                x_attn_buf.slice(local_r0 * attn_in_f * 4, nr * attn_in_f * 4),
                                nr * attn_in_f,
                                stream,
                            )?;
                            let inj_pad = download_f32(
                                backend,
                                sc.hc_inj.slice(local_r0 * 16 * 4, nr * 16 * 4),
                                nr * 16,
                                stream,
                            )?;
                            st.inj_a.clear();
                            st.inj_a.reserve(nr * c);
                            for r in 0..nr {
                                st.inj_a.extend_from_slice(&inj_pad[r * 16..r * 16 + c]);
                            }
                        }
                        Qwen4StreamOp::Stage2CValueResid => {
                            let has_vt = ctx
                                .value
                                .as_ref()
                                .is_some_and(|v| v.targets.get(layer_idx).is_some_and(|t| t.is_some()));
                            if has_vt {
                                ctx.stashes[layer_idx].x_attn = download_f32(
                                    backend,
                                    x_attn_buf.slice(local_r0 * attn_in_f * 4, nr * attn_in_f * 4),
                                    nr * attn_in_f,
                                    stream,
                                )?;
                            }
                        }
                        Qwen4StreamOp::None => {}
                    }
                    if let Some(p) = ctx.pre.as_mut() {
                        if p.capture_block_out == Some(layer_idx) {
                            let cap = download_f32(backend, sc.block_out.slice(local_r0 * h * 4, nr * h * 4), nr * h, stream)?;
                            p.cap_block_out.extend_from_slice(&cap);
                        }
                    }
                    if let Some(v) = ctx.value.as_mut() {
                        if v.capture_block_out == Some(layer_idx) {
                            let cap = download_f32(backend, sc.block_out.slice(local_r0 * h * 4, nr * h * 4), nr * h, stream)?;
                            v.cap_block_out.extend_from_slice(&cap);
                        }
                    }
                }
            }
        }

        // Fused inject attention output into 4 hyper-streams + compute `mlp_hc.hc_norm` in 1 pass!
        backend.seg_mark("hc_inject_attn", stream);
        let tp_i0 = sync_mark(prof);
        backend.qwen4_hc_inject(
            sc.hyper,
            sc.block_out,
            sc.hc_inj,
            Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)),
            None,
            rows,
            c,
            h,
            stream,
        )?;
        let tp_i1 = sync_mark(prof);
        if prof { t_inject += tp_i0.elapsed().as_secs_f64() * 1000.0; }

        // ---- Sub-block 2: MLP Hyper-Connection + Sparse MoE + Shared Expert ----
        backend.seg_mark("hc_pre_mlp", stream);
        let moe_x16_opt = if rows >= 2 && rows <= 8 { Some(sc.moe_x16) } else { None };
        let moe_x16_ready = run_hc_pre(backend, cfg, &lw.mlp_hc, sc, rows, true, moe_x16_opt, stream)?;
        if prof { let _ = backend.sync_stream(stream); t_hc += tp_i1.elapsed().as_secs_f64() * 1000.0; }

        // Optional Dream hook 2: Stage 2B MLP hyper-connection stash (`hyper_mid`, `mlp_hc_up`, `x_mixed_m`, `inj_m`)
        if let Some(ref mut dh) = dream_hooks {
            let (local_r0, _resp_r0, nr) = dh.cur_slice;
            if nr > 0 {
                if let Some(ref mut ctx) = dh.stream_ctx {
                    if ctx.op == Qwen4StreamOp::Stage2BWoodbury {
                        let st = &mut ctx.stashes[layer_idx];
                        st.hyper_mid = download_f32(
                            backend,
                            sc.hyper.slice(local_r0 * hc_h * 4, nr * hc_h * 4),
                            nr * hc_h,
                            stream,
                        )?;
                        st.mlp_hc_up = download_f32(
                            backend,
                            sc.hc_up.slice(local_r0 * hc_h * 4, nr * hc_h * 4),
                            nr * hc_h,
                            stream,
                        )?;
                        st.x_mixed_m = download_f32(
                            backend,
                            sc.x_mixed.slice(local_r0 * h * 4, nr * h * 4),
                            nr * h,
                            stream,
                        )?;
                        let inj_pad = download_f32(
                            backend,
                            sc.hc_inj.slice(local_r0 * 16 * 4, nr * 16 * 4),
                            nr * 16,
                            stream,
                        )?;
                        st.inj_m.clear();
                        st.inj_m.reserve(nr * c);
                        for r in 0..nr {
                            st.inj_m.extend_from_slice(&inj_pad[r * 16..r * 16 + c]);
                        }
                    }
                }
            }
        }

        if let Some(taps) = tap_layers {
            if tap_mode == DFlashTapMode::MlpMix {
                if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                }
            }
        }

        // Fuse Shared Expert (gate, up, gate_scalar) + Router logits into 1 multi-GEMV launch!
        backend.seg_mark("shared_router", stream);
        let tp_sr0 = sync_mark(prof);
        matmul_multi_rows(
            backend,
            &[
                (&lw.shared_gate_proj, sc.x_mixed, sc.shared_g),
                (&lw.shared_up_proj, sc.x_mixed, sc.shared_u),
                (&lw.shared_expert_gate, sc.x_mixed, sc.shared_gate),
                (&lw.router_w, sc.x_mixed, sc.router_logits),
            ],
            rows,
            stream,
        )?;
        let expert_dtype = pager.expert_dtype;
        let moe_params = MoeDispatchParams {
            batch_size: rows,
            hidden_size: h,
            intermediate_size: cfg.moe_intermediate_size,
            top_k: cfg.num_experts_per_tok,
            weight_dtype: expert_dtype,
            expert_stride_bytes: pager.slab_bytes,
        };
        static USE_SCALAR_ROWS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_scalar_rows = rows >= 2
            && rows <= 8
            && *USE_SCALAR_ROWS.get_or_init(|| {
                std::env::var("SMALLTIDE_QWEN4_MOE_VERIFY")
                    .map(|v| v.trim().eq_ignore_ascii_case("rows"))
                    .unwrap_or(false)
            });
        let use_doorbell = doorbell_step.is_some();
        let fuse_router_doorbell = use_doorbell
            && rows >= 2
            && rows <= 8
            && !use_scalar_rows
            && cfg.num_experts <= 256
            && !watch_this
            && dream_hooks.is_none();
        let fuse_router_moe = pager.all_resident && rows >= 2 && rows <= 16 && !use_scalar_rows && !watch_this && dream_hooks.is_none();
        if !fuse_router_moe && !fuse_router_doorbell {
            let mut replayed_route = false;
            if let Some(ref dh) = dream_hooks {
                if let Some(tr) = dh.route_replay {
                    let s0 = pos0 * 16;
                    let s1 = (pos0 + rows) * 16;
                    if s1 <= tr.routes[layer_idx].len() {
                        upload_u32(backend, sc.route, &tr.routes[layer_idx][s0..s1], stream)?;
                        replayed_route = true;
                    }
                }
            }
            if !replayed_route {
                backend.qwen4_router_softmax_topk8(
                    sc.route,
                    sc.router_logits,
                    cfg.num_experts,
                    rows,
                    16,
                    cfg.norm_topk_prob,
                    stream,
                )?;
            }
            if let Some(ref mut dh) = dream_hooks {
                if let Some(ref mut tr) = dh.route_record {
                    let r_all = download_u32(backend, sc.route, rows * 16, stream)?;
                    tr.routes[layer_idx].extend_from_slice(&r_all);
                }
                let (local_r0, _resp_r0, nr) = dh.cur_slice;
                if nr > 0 {
                    if let Some(ref mut ctx) = dh.stream_ctx {
                        if ctx.op == Qwen4StreamOp::Stage2BWoodbury {
                            ctx.stashes[layer_idx].route = download_u32(
                                backend,
                                sc.route.slice(local_r0 * 16 * 4, nr * 16 * 4),
                                nr * 16,
                                stream,
                            )?;
                        }
                    }
                }
            }
        }
        // Helper closure-style block for SharedDown + Dream hook 4 (executed in whichever path below runs shared_down).
        let run_shared_down_dream = |dh_opt: &mut Option<&mut Qwen4DreamHooks<'_>>| -> Result<()> {
            if let Some(ref mut dh) = dh_opt {
                let inter = cfg.moe_intermediate_size;
                let (local_r0, resp_r0, nr) = dh.cur_slice;
                if nr > 0 {
                    if let Some(ref mut ctx) = dh.stream_ctx {
                        if ctx.op == Qwen4StreamOp::Stage2BWoodbury {
                            let st = &mut ctx.stashes[layer_idx];
                            st.sh_g = download_f32(backend, sc.shared_g.slice(local_r0 * inter * 4, nr * inter * 4), nr * inter, stream)?;
                            st.sh_u = download_f32(backend, sc.shared_u.slice(local_r0 * inter * 4, nr * inter * 4), nr * inter, stream)?;
                            let sg_pad = download_f32(backend, sc.shared_gate.slice(local_r0 * 16 * 4, nr * 16 * 4), nr * 16, stream)?;
                            st.sh_gate.clear();
                            st.sh_gate.reserve(nr);
                            for r in 0..nr {
                                st.sh_gate.push(sg_pad[r * 16]);
                            }
                        }
                    }
                }
                backend.silu_mul(sc.shared_g, sc.shared_g, sc.shared_u, rows * inter, stream)?;
                lw.shared_down_proj.matmul_rows(backend, sc.shared_out, sc.shared_g, rows, stream)?;
                if let Some(lora) = dh.lora {
                    if let Some(ref mat) = lora.shared_down[layer_idx] {
                        apply_lora_branch(backend, lora, mat, lora.scales[layer_idx], sc.shared_g, sc.shared_out, rows, stream)?;
                    }
                }
                if let Some(inj) = dh.inject {
                    if nr > 0 && inj.layer_idx == layer_idx && inj.role == QWEN4_ROLE_SHARED_DOWN {
                        backend.tsuki_axpy(
                            sc.shared_out.slice(local_r0 * h * 4, nr * h * 4),
                            inj.d_delta.slice(resp_r0 * h * 4, nr * h * 4),
                            inj.eps,
                            nr * h,
                            stream,
                        )?;
                    }
                }
                if nr > 0 {
                    if let Some(ref mut ctx) = dh.stream_ctx {
                        match ctx.op {
                            Qwen4StreamOp::Phase0U0Sketch | Qwen4StreamOp::Stage1QSketchFused => {
                                for slot in &ctx.layer_targets[layer_idx] {
                                    if slot.role == QWEN4_ROLE_SHARED_DOWN {
                                        stream_target_sketch(backend, ctx, slot, sc.shared_g, local_r0, resp_r0, nr, stream)?;
                                    }
                                }
                            }
                            Qwen4StreamOp::Stage2BWoodbury => {
                                ctx.stashes[layer_idx].x_sh_act = download_f32(
                                    backend,
                                    sc.shared_g.slice(local_r0 * inter * 4, nr * inter * 4),
                                    nr * inter,
                                    stream,
                                )?;
                            }
                            Qwen4StreamOp::Stage2CValueResid | Qwen4StreamOp::None => {}
                        }
                    }
                }
                Ok(())
            } else {
                lw.shared_down_proj.matmul_swiglu_rows(backend, sc.shared_out, sc.shared_g, sc.shared_u, rows, stream)
            }
        };
        // 2-Pass Hit/Rescue Compute-DMA overlap on paged GPUs (`!all_resident && rows <= 16`):
        // 1. Record `route_ready_event` after router.
        // 2. Immediately queue `shared_mlp` AND (for `rows = 2..=16` grouped WMMA2) Pass-1 VRAM-Hit MoE
        //    on `compute_stream` using the immutable `slot_tables_gpu[layer]` — ZERO wait on `copy_stream`!
        // 3. Concurrently on `copy_stream`, download `sc.route` + DMA rescued experts into the Rescue Ring
        //    + upload `rescue_only_st_gpu` & `merged_st_gpu`.
        // 4. Sync `rescue_done_event` and run Pass-2 Rescue-Only MoE (if any misses were staged), then
        //    combine all slots in one `moe_post_rows(..., merged_st_gpu)` with ZERO `clear_rescues`!
        let use_cpu_miss = !use_doorbell && pager.cpu_miss_enabled() && rows <= 16;
        let use_split_overlap =
            !pager.all_resident && !use_doorbell && !use_cpu_miss && rows >= 2 && rows <= 16 && !use_scalar_rows;
        let mut overlapped_rescued: Option<crate::pager::StagedRescues> = None;
        let mut overlapped_overflow: Option<Vec<u32>> = None;
        let mut cpu_miss_pairs: usize = 0;
        backend.seg_mark("moe_doorbell", stream);
        if let Some((_db_seq, db_ring)) = doorbell_step {
            // GPU-side mapped DoorbellRing path (adapted from Basalt):
            // ZERO host syncs, ZERO events, ZERO copy_stream waits, ZERO changing kernel args
            // (step_seq=0 reads active_step_seq from the 64 B mapped ring header!) ->
            // AutoGraph captures ALL 40 layers + final_hc_mixer + lm_head into ONE CUDA/HIP Graph!
            let st_gpu = pager.layer_slot_table(layer_idx);
            if fuse_router_doorbell {
                // Fused 1-launch router + doorbell publish + 256-expert grouper + x->x16!
                // Rings CPU doorbell BEFORE `work`/`pairs`/`x16` stores and mirrors `mc` to VRAM
                // `sc.moe_desc + 4092` so `wait_scatter` exits with 0 PCIe reads on zero-miss layers!
                backend.qwen4_router_doorbell_group_256(
                    sc.moe_desc,
                    sc.route,
                    sc.router_logits,
                    st_gpu,
                    sc.moe_x16,
                    sc.x_mixed,
                    db_ring,
                    cfg.num_experts,
                    rows,
                    h,
                    cfg.norm_topk_prob,
                    moe_x16_ready,
                    layer_idx,
                    0,
                    stream,
                )?;
                backend.seg_mark("moe_overlap", stream);
                run_shared_down_dream(&mut dream_hooks)?;
                backend.qwen4_moe_dispatch_grouped_256(
                    sc.moe_mid,
                    sc.moe_tmp,
                    sc.moe_x16,
                    pager.expert_pool,
                    sc.moe_desc,
                    rows,
                    moe_params,
                    stream,
                )?;
                backend.seg_mark("moe_wait", stream);
                backend.qwen4_doorbell_wait_scatter(
                    sc.moe_tmp,
                    db_ring,
                    Some(sc.moe_desc.slice(4092, 4)),
                    layer_idx,
                    h,
                    0,
                    stream,
                )?;
            } else {
                // RDNA4 opt (SMALLTIDE_DOORBELL_VRAM_MC=1, default on): mirror miss_count
                // into VRAM at `desc+4092` (same word the fused path uses) so the
                // wait_scatter below exits on zero-miss layers with 0 PCIe reads instead
                // of a volatile host-ring read per layer. Publish writes it every layer.
                static VRAM_MC: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let vram_mc = *VRAM_MC.get_or_init(|| {
                    std::env::var("SMALLTIDE_DOORBELL_VRAM_MC")
                        .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no" | ""))
                        .unwrap_or(true)
                });
                let mc_vram = vram_mc.then(|| sc.moe_desc.slice(4092, 4));
                backend.qwen4_doorbell_publish(
                    db_ring,
                    sc.route,
                    st_gpu,
                    sc.x_mixed,
                    mc_vram,
                    layer_idx,
                    rows,
                    h,
                    0,
                    stream,
                )?;
                backend.seg_mark("moe_overlap", stream);
                run_shared_down_dream(&mut dream_hooks)?;
                if rows == 1 {
                    backend.moe_decode_experts(
                        sc.moe_mid,
                        sc.moe_tmp,
                        sc.x_mixed,
                        pager.expert_pool,
                        st_gpu,
                        sc.route.slice(0, 32),
                        moe_params,
                        stream,
                    )?;
                } else if use_scalar_rows {
                    backend.moe_decode_rows(
                        sc.moe_mid,
                        sc.moe_tmp,
                        sc.x_mixed,
                        pager.expert_pool,
                        st_gpu,
                        sc.route,
                        rows,
                        moe_params,
                        stream,
                    )?;
                } else {
                    backend.qwen4_moe_rows_grouped_256(
                        sc.moe_mid,
                        sc.moe_tmp,
                        sc.x_mixed,
                        sc.moe_x16,
                        sc.route,
                        st_gpu,
                        pager.expert_pool,
                        sc.moe_desc,
                        rows,
                        moe_params,
                        stream,
                    )?;
                }
                backend.seg_mark("moe_wait", stream);
                backend.qwen4_doorbell_wait_scatter(sc.moe_tmp, db_ring, mc_vram, layer_idx, h, 0, stream)?;
            }
        } else if use_cpu_miss {
            // CPU AVX2 NVFP4 miss path (adapted from Basalt):
            // 1. Record `route_ready_event` after router (`sc.route` & `sc.x_mixed` are ready).
            // 2. Launch `shared_mlp` + Pass-1 VRAM-Hit MoE on `compute_stream` (ZERO wait on `copy_stream`!).
            // 3. Concurrently on host + `copy_stream`: read `sc.route`, and if any experts missed VRAM,
            //    download `sc.x_mixed` (8..64 KB), compute missed `(r, k)` on the CPU AVX2 pool directly
            //    from Tier-1 RAM slabs, and upload ONLY those 8 KB slices straight into `sc.moe_tmp`.
            // 4. Skip Pass-2 GPU MoE & slot-table uploads completely!
            let mut ring_published = false;
            if rows <= 8 {
                if let Some((seq, step_dev)) = pager.ring_current() {
                    ring_published = backend
                        .qwen4_publish_route_mapped(sc.route, step_dev, layer_idx, rows, seq, stream)
                        .is_ok();
                }
            }
            backend.record_event(pager.route_ready_event, stream)?;
            run_shared_down_dream(&mut dream_hooks)?;
            let st_gpu = pager.layer_slot_table(layer_idx);
            if rows == 1 {
                backend.moe_decode_experts(
                    sc.moe_mid,
                    sc.moe_tmp,
                    sc.x_mixed,
                    pager.expert_pool,
                    st_gpu,
                    sc.route.slice(0, 32),
                    moe_params,
                    stream,
                )?;
            } else if use_scalar_rows {
                backend.moe_decode_rows(
                    sc.moe_mid,
                    sc.moe_tmp,
                    sc.x_mixed,
                    pager.expert_pool,
                    st_gpu,
                    sc.route,
                    rows,
                    moe_params,
                    stream,
                )?;
            } else {
                backend.qwen4_moe_rows_grouped_256(
                    sc.moe_mid,
                    sc.moe_tmp,
                    sc.x_mixed,
                    sc.moe_x16,
                    sc.route,
                    st_gpu,
                    pager.expert_pool,
                    sc.moe_desc,
                    rows,
                    moe_params,
                    stream,
                )?;
            }

            let mut r_host = vec![0u32; rows * 16];
            let mut got_route = false;
            if ring_published {
                if let Some((seq, _)) = pager.ring_current() {
                    if let Some(v) = pager.ring_poll_route(layer_idx, rows, seq) {
                        r_host = v;
                        got_route = true;
                    }
                }
            }
            if !got_route {
                backend.stream_wait_event(pager.copy_stream, pager.route_ready_event)?;
                backend.memcpy_d2h_sync(
                    unsafe { std::slice::from_raw_parts_mut(r_host.as_mut_ptr() as *mut u8, rows * 64) },
                    sc.route,
                    0,
                    pager.copy_stream,
                )?;
            }
            if watch_this {
                let mut r0 = [0u32; 16];
                r0.copy_from_slice(&r_host[..16]);
                pager.record_layer_route(layer_idx, &r0);
            }
            cpu_miss_pairs =
                pager.run_cpu_misses_layer(layer_idx, &r_host, rows, sc.x_mixed, sc.moe_tmp)?;
            if cpu_miss_pairs > 0 {
                backend.stream_wait_event(stream, pager.rescue_done_event)?;
            }
        } else if !pager.all_resident && rows <= 16 {
            let mut ring_published = false;
            if rows <= 8 {
                if let Some((seq, step_dev)) = pager.ring_current() {
                    ring_published = backend
                        .qwen4_publish_route_mapped(sc.route, step_dev, layer_idx, rows, seq, stream)
                        .is_ok();
                }
            }
            backend.record_event(pager.route_ready_event, stream)?;
            run_shared_down_dream(&mut dream_hooks)?;
            if use_split_overlap {
                // Pass 1 (VRAM-Hit MoE): runs on `compute_stream` in parallel with `copy_stream` rescue DMAs!
                let st_gpu = pager.layer_slot_table(layer_idx);
                backend.qwen4_moe_rows_grouped_256(
                    sc.moe_mid,
                    sc.moe_tmp,
                    sc.x_mixed,
                    sc.moe_x16,
                    sc.route,
                    st_gpu,
                    pager.expert_pool,
                    sc.moe_desc,
                    rows,
                    moe_params,
                    stream,
                )?;
            }

            let mut r_host = vec![0u32; rows * 16];
            let mut got_route = false;
            if ring_published {
                if let Some((seq, _)) = pager.ring_current() {
                    if let Some(v) = pager.ring_poll_route(layer_idx, rows, seq) {
                        r_host = v;
                        got_route = true;
                    }
                }
            }
            if !got_route {
                backend.stream_wait_event(pager.copy_stream, pager.route_ready_event)?;
                backend.memcpy_d2h_sync(
                    unsafe { std::slice::from_raw_parts_mut(r_host.as_mut_ptr() as *mut u8, rows * 64) },
                    sc.route,
                    0,
                    pager.copy_stream,
                )?;
            }
            if watch_this {
                let mut r0 = [0u32; 16];
                r0.copy_from_slice(&r_host[..16]);
                pager.record_layer_route(layer_idx, &r0);
            }
            match pager.try_stage_rescues_split(layer_idx, &r_host, rows, pager.copy_stream)? {
                Some(staged) => {
                    if staged.n_mapped > 0 {
                        backend.record_event(pager.rescue_done_event, pager.copy_stream)?;
                        backend.stream_wait_event(stream, pager.rescue_done_event)?;
                    }
                    overlapped_rescued = Some(staged);
                }
                None => {
                    overlapped_overflow = Some(r_host);
                }
            }
        } else {
            run_shared_down_dream(&mut dream_hooks)?;
            if watch_this {
                let mut r0 = [0u32; 16];
                backend.memcpy_d2h_sync(
                    unsafe { std::slice::from_raw_parts_mut(r0.as_mut_ptr() as *mut u8, 64) },
                    sc.route,
                    0,
                    stream,
                )?;
                pager.record_layer_route(layer_idx, &r0);
            }
        }
        let tp_m0 = sync_mark(prof);
        if prof { t_shared_router += tp_sr0.elapsed().as_secs_f64() * 1000.0; }

        let need_mlp_out_buf = tap_layers.is_some() && tap_mode == DFlashTapMode::MlpOut;
        let mut fused_moe_st: Option<smalltide_core::DeviceBuf> = None;

        if use_doorbell || use_cpu_miss {
            // Pass-1 GPU hits + CPU AVX2 misses are already in `sc.moe_tmp`!
            let st_post = if use_doorbell || cpu_miss_pairs > 0 {
                pager.all_present_st_gpu
            } else {
                pager.layer_slot_table(layer_idx)
            };
            if need_mlp_out_buf {
                if rows == 1 {
                    let ids_buf = sc.route.slice(0, 32);
                    let wts_buf = sc.route.slice(32, 32);
                    backend.moe_decode_post(
                        sc.block_out,
                        sc.moe_tmp,
                        st_post,
                        ids_buf,
                        wts_buf,
                        cfg.num_experts_per_tok,
                        None,
                        h,
                        stream,
                    )?;
                } else {
                    backend.moe_post_rows(sc.block_out, sc.moe_tmp, st_post, sc.route, rows, h, stream)?;
                }
            } else {
                fused_moe_st = Some(st_post);
            }
        } else if rows == 1 {
            // Single-token decode path: zero-overhead when 100% resident; zero `clear_rescues` on paged GPUs!
            let staged = if pager.all_resident {
                pager.stats.vram_hits += 8;
                crate::pager::StagedRescues::default()
            } else {
                overlapped_rescued.unwrap_or_default()
            };
            let st_gpu = if staged.n_mapped > 0 {
                pager.merged_st_gpu
            } else {
                pager.layer_slot_table(layer_idx)
            };
            let ids_buf = sc.route.slice(0, 32);
            let wts_buf = sc.route.slice(32, 32);
            backend.moe_decode_experts(
                sc.moe_mid,
                sc.moe_tmp,
                sc.x_mixed,
                pager.expert_pool,
                st_gpu,
                ids_buf,
                moe_params,
                stream,
            )?;
            if need_mlp_out_buf {
                backend.moe_decode_post(
                    sc.block_out,
                    sc.moe_tmp,
                    st_gpu,
                    ids_buf,
                    wts_buf,
                    cfg.num_experts_per_tok,
                    None,
                    h,
                    stream,
                )?;
            } else {
                fused_moe_st = Some(st_gpu);
            }
            pager.commit_in_place_lru(layer_idx, staged, stream)?;
        } else if rows <= 16 {
            // Fast low-row verify path (DFlash2/MTP verify rows=2..16!) using 256-expert GPU grouper + WMMA2!
            let (fast_rescued, overflow_r_host) = if pager.all_resident {
                pager.stats.vram_hits += (rows * 8) as u64;
                (Some(crate::pager::StagedRescues::default()), None)
            } else {
                (overlapped_rescued, overlapped_overflow)
            };
            if let Some(staged) = fast_rescued {
                if use_split_overlap {
                    // Pass 1 (VRAM-Hit MoE) already ran concurrently with `copy_stream`!
                    // Now run Pass 2 (Rescue-Only MoE) ONLY for the rescued misses, then post-reduce.
                    let st_post = if staged.n_mapped > 0 {
                        backend.qwen4_moe_rows_grouped_256(
                            sc.moe_mid,
                            sc.moe_tmp,
                            sc.x_mixed,
                            sc.moe_x16,
                            sc.route,
                            pager.rescue_only_st_gpu,
                            pager.expert_pool,
                            sc.moe_desc,
                            rows,
                            moe_params,
                            stream,
                        )?;
                        pager.merged_st_gpu
                    } else {
                        pager.layer_slot_table(layer_idx)
                    };
                    if need_mlp_out_buf {
                        backend.moe_post_rows(sc.block_out, sc.moe_tmp, st_post, sc.route, rows, h, stream)?;
                    } else {
                        fused_moe_st = Some(st_post);
                    }
                    pager.commit_in_place_lru(layer_idx, staged, stream)?;
                } else {
                    let st_gpu = if staged.n_mapped > 0 {
                        pager.merged_st_gpu
                    } else {
                        pager.layer_slot_table(layer_idx)
                    };
                    if use_scalar_rows {
                        backend.moe_decode_rows(
                            sc.moe_mid,
                            sc.moe_tmp,
                            sc.x_mixed,
                            pager.expert_pool,
                            st_gpu,
                            sc.route,
                            rows,
                            moe_params,
                            stream,
                        )?;
                    } else if fuse_router_moe {
                        backend.qwen4_router_moe_rows_grouped_256(
                            sc.moe_mid,
                            sc.moe_tmp,
                            sc.x_mixed,
                            sc.moe_x16,
                            sc.route,
                            sc.router_logits,
                            st_gpu,
                            pager.expert_pool,
                            sc.moe_desc,
                            cfg.num_experts,
                            rows,
                            cfg.norm_topk_prob,
                            moe_x16_ready,
                            moe_params,
                            stream,
                        )?;
                    } else {
                        backend.qwen4_moe_rows_grouped_256(
                            sc.moe_mid,
                            sc.moe_tmp,
                            sc.x_mixed,
                            sc.moe_x16,
                            sc.route,
                            st_gpu,
                            pager.expert_pool,
                            sc.moe_desc,
                            rows,
                            moe_params,
                            stream,
                        )?;
                    }
                    if need_mlp_out_buf {
                        backend.moe_post_rows(sc.block_out, sc.moe_tmp, st_gpu, sc.route, rows, h, stream)?;
                    } else {
                        fused_moe_st = Some(st_gpu);
                    }
                    pager.commit_in_place_lru(layer_idx, staged, stream)?;
                }
            } else {
                let r_host = overflow_r_host.unwrap();
                backend.zero_f32(sc.moe_tmp, rows * 8 * h, stream)?;
                let pool = pager.expert_pool;
                let stride = pager.slab_bytes;
                let inter = cfg.moe_intermediate_size;
                pager.run_prefill_moe_grouped(
                    layer_idx,
                    &r_host,
                    sc.route,
                    rows,
                    sc.moe_desc,
                    sc.pinned_desc,
                    stream,
                    |n_work, pairs_off| {
                        let gp = GroupedMoeParams {
                            rows,
                            n_work,
                            hidden_size: h,
                            intermediate_size: inter,
                            expert_stride_bytes: stride,
                            pairs_offset_bytes: pairs_off,
                            weight_dtype: expert_dtype,
                        };
                        backend.moe_grouped(
                            sc.block_out,
                            sc.moe_mid,
                            sc.moe_tmp,
                            sc.x_mixed,
                            sc.route,
                            pool,
                            sc.moe_desc,
                            gp,
                            false,
                            stream,
                        )
                    },
                )?;
                backend.moe_reduce_rows(sc.block_out, sc.moe_tmp, h, rows, stream)?;
            }
        } else if pager.all_resident {
            // 100%-resident chunked prefill fast path: GPU-side 256-expert grouper + grouped MoE
            // with ZERO synchronous D2H route syncs, ZERO host HashMap allocs, ZERO H2D desc copies!
            pager.stats.vram_hits += (rows * 8) as u64;
            let st_gpu = pager.layer_slot_table(layer_idx);
            let item_pairs = backend
                .moe_grouped_item_pairs(expert_dtype)
                .unwrap_or(64);
            let pairs_off = 16384usize;
            let max_work = (cfg.num_experts + (rows * 8) / item_pairs).min(pairs_off / 16);
            backend.qwen4_moe_group_prefill_256(
                sc.moe_desc,
                sc.route,
                st_gpu,
                rows,
                item_pairs,
                pairs_off,
                max_work,
                stream,
            )?;
            let gp = GroupedMoeParams {
                rows,
                n_work: max_work,
                hidden_size: h,
                intermediate_size: cfg.moe_intermediate_size,
                expert_stride_bytes: pager.slab_bytes,
                pairs_offset_bytes: pairs_off,
                weight_dtype: expert_dtype,
            };
            backend.moe_grouped(
                sc.block_out,
                sc.moe_mid,
                sc.moe_tmp,
                sc.x_mixed,
                sc.route,
                pager.expert_pool,
                sc.moe_desc,
                gp,
                true,
                stream,
            )?;
        } else {
            // 16 GB TideLM chunked prefill (or multi-row rescue overflow): host-grouped TideLM batches!
            let mut r_host = vec![0u32; rows * 16];
            backend.memcpy_d2h_sync(
                unsafe { std::slice::from_raw_parts_mut(r_host.as_mut_ptr() as *mut u8, rows * 64) },
                sc.route,
                0,
                stream,
            )?;
            let do_fused_reduce = pager.all_resident;
            if !do_fused_reduce {
                backend.zero_f32(sc.moe_tmp, rows * 8 * h, stream)?;
            }
            let pool = pager.expert_pool;
            let stride = pager.slab_bytes;
            let inter = cfg.moe_intermediate_size;
            pager.run_prefill_moe_grouped_overlapped(
                layer_idx,
                &r_host,
                sc.route,
                rows,
                sc.moe_desc,
                sc.pinned_desc,
                sc.moe_desc_stride,
                sc.x_mixed,
                sc.moe_tmp,
                stream,
                |desc_slot, n_work, pairs_off| {
                    let gp = GroupedMoeParams {
                        rows,
                        n_work,
                        hidden_size: h,
                        intermediate_size: inter,
                        expert_stride_bytes: stride,
                        pairs_offset_bytes: pairs_off,
                        weight_dtype: expert_dtype,
                    };
                    backend.moe_grouped(
                        sc.block_out,
                        sc.moe_mid,
                        sc.moe_tmp,
                        sc.x_mixed,
                        sc.route,
                        pool,
                        desc_slot,
                        gp,
                        do_fused_reduce,
                        stream,
                    )
                },
            )?;
            if !do_fused_reduce {
                backend.moe_reduce_rows(sc.block_out, sc.moe_tmp, h, rows, stream)?;
            }
        }

        backend.seg_mark("moe_post_inject", stream);
        let tp_m1 = sync_mark(prof);
        if prof { t_moe += tp_m0.elapsed().as_secs_f64() * 1000.0; }
        // Fuse moe_post_rows + gated shared expert add directly into `qwen4_hc_inject_moe` (+ precompute NEXT hc_norm)!
        // (Only materialize standalone `sc.block_out` if diagnostic `MlpOut` tap mode is active.)
        let shared_add = if need_mlp_out_buf {
            backend.qwen4_shared_gate_add(sc.block_out, sc.block_out, sc.shared_out, sc.shared_gate, rows, h, stream)?;
            None
        } else {
            Some((sc.shared_out, sc.shared_gate))
        };
        let next_norm = if layer_idx + 1 < cfg.num_hidden_layers {
            let next_lw = &weights.layers[layer_idx + 1];
            if next_lw.ple.is_some() && ple_ready {
                None
            } else {
                Some((sc.h_norm, next_lw.attn_hc.hc_norm, cfg.rms_norm_eps))
            }
        } else {
            Some((sc.h_norm, weights.final_hc_mixer.hc_norm, cfg.rms_norm_eps))
        };
        if let Some(st_moe) = fused_moe_st {
            backend.qwen4_hc_inject_moe(sc.hyper, sc.moe_tmp, st_moe, sc.route, sc.hc_inj, next_norm, shared_add, sc.block_out, rows, c, h, stream)?;
        } else {
            backend.qwen4_hc_inject(sc.hyper, sc.block_out, sc.hc_inj, next_norm, shared_add, rows, c, h, stream)?;
        }
        if prof { let _ = backend.sync_stream(stream); t_inject += tp_m1.elapsed().as_secs_f64() * 1000.0; }
        h_norm_ready = next_norm.is_some();

        // Optional post-layer DFlash2 tap capture (`[19, 23, 27, 31, 35]`)
        if let Some(taps) = tap_layers {
            if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                match tap_mode {
                    DFlashTapMode::FinalMixer => {
                        let _ = run_hc_pre(backend, cfg, &weights.final_hc_mixer, sc, rows, false, None, stream)?;
                        backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                        h_norm_ready = false;
                    }
                    DFlashTapMode::MlpOut => {
                        backend.vec_copy(sc.dflash_taps[slot], sc.block_out, rows * h, stream)?;
                    }
                    DFlashTapMode::MeanStreams | DFlashTapMode::SumStreams => {
                        let dst = sc.dflash_taps[slot];
                        for r in 0..rows {
                            let base = r * hc_h * 4;
                            let d_row = dst.slice(r * h * 4, h * 4);
                            let s0 = sc.hyper.slice(base, h * 4);
                            let s1 = sc.hyper.slice(base + h * 4, h * 4);
                            let s2 = sc.hyper.slice(base + 2 * h * 4, h * 4);
                            let s3 = sc.hyper.slice(base + 3 * h * 4, h * 4);
                            backend.vec_add(d_row, s0, s1, h, stream)?;
                            backend.vec_add(d_row, d_row, s2, h, stream)?;
                            backend.vec_add(d_row, d_row, s3, h, stream)?;
                        }
                        if tap_mode == DFlashTapMode::MeanStreams {
                            backend.vec_scale(dst, 0.25, rows * h, stream)?;
                        }
                    }
                    DFlashTapMode::Stream0 => {
                        let dst = sc.dflash_taps[slot];
                        for r in 0..rows {
                            let s0 = sc.hyper.slice(r * hc_h * 4, h * 4);
                            let d_row = dst.slice(r * h * 4, h * 4);
                            backend.vec_copy(d_row, s0, h, stream)?;
                        }
                    }
                    DFlashTapMode::AttnMix | DFlashTapMode::NextAttnMix | DFlashTapMode::MlpMix => {}
                }
            }
        }
    }

    // Queue background global cross-layer adaptive swaps on `copy_stream` right after Layer 39
    // so H2D transfers overlap with `final_hc_mixer`, `lm_head`, sampling, and DFlash2 drafting!
    if doorbell_step.is_none() && rows <= 16 && pager.cpu_miss_enabled() {
        pager.maybe_adapt_after_decode_window(rows, stream)?;
    }

    // ---- Final Hyper-Connection Mixer (`use_combine = false`, `h_norm` already fused!) ----
    if let Some(ref mut dh) = dream_hooks {
        let (local_r0, _resp_r0, nr) = dh.cur_slice;
        if nr > 0 && dh.want_final_vjp {
            let hyp = download_f32(
                backend,
                sc.hyper.slice(local_r0 * hc_h * 4, nr * hc_h * 4),
                nr * hc_h,
                stream,
            )?;
            dh.cap_final_hyper.extend_from_slice(&hyp);
        }
    }
    backend.seg_mark("final_hc_lmhead", stream);
    let _ = run_hc_pre(backend, cfg, &weights.final_hc_mixer, sc, rows, h_norm_ready, None, stream)?;
    if let Some(ref mut dh) = dream_hooks {
        let (local_r0, _resp_r0, nr) = dh.cur_slice;
        if nr > 0 {
            let xm = download_f32(
                backend,
                sc.x_mixed.slice(local_r0 * h * 4, nr * h * 4),
                nr * h,
                stream,
            )?;
            dh.cap_final_mixed.extend_from_slice(&xm);
            if dh.want_final_vjp {
                let hn = download_f32(
                    backend,
                    sc.h_norm.slice(local_r0 * hc_h * 4, nr * hc_h * 4),
                    nr * hc_h,
                    stream,
                )?;
                let up = download_f32(
                    backend,
                    sc.hc_up.slice(local_r0 * hc_h * 4, nr * hc_h * 4),
                    nr * hc_h,
                    stream,
                )?;
                dh.cap_final_h_norm.extend_from_slice(&hn);
                dh.cap_final_hc_up.extend_from_slice(&up);
            }
        }
    }

    // ---- Optional LM Head for the last `compute_logits_rows` tokens ----
    if compute_logits_rows > 0 {
        let lr = compute_logits_rows.min(rows);
        let start_row = rows - lr;
        let x_tail = sc.x_mixed.slice(start_row * h * 4, lr * h * 4);
        weights.lm_head.matmul_rows(backend, sc.logits, x_tail, lr, stream)?;
    }

    backend.seg_mark("tail_end", stream);
    // Flush AutoGraph's captured 40-layer + lm_head graph immediately (or defer so speculative
    // verify can append `logits_filter_rows` / `argmax` into the exact same CUDA/HIP Graph!).
    if let Some((db_seq, _)) = doorbell_step {
        if pager.defer_doorbell_finish {
            pager.set_pending_doorbell(db_seq, rows);
        } else {
            pager.doorbell_finish_step(db_seq, rows, stream)?;
        }
    }

    if prof {
        let tot = t_hc + t_gdn_proj + t_gdn_core + t_qsa_proj + t_qsa_idx + t_qsa_attn + t_shared_router + t_moe + t_inject;
        eprintln!(
            "[qwen4-prof] pos0={pos0} rows={rows} total={tot:.1}ms | hc={t_hc:.1} gdn_proj={t_gdn_proj:.1} gdn_core={t_gdn_core:.1} qsa_proj={t_qsa_proj:.1} qsa_idx={t_qsa_idx:.1} qsa_attn={t_qsa_attn:.1} sh_rtr={t_shared_router:.1} moe={t_moe:.1} inj={t_inject:.1}"
        );
    }
    state.pos = pos0 + rows;
    state.rope_delta = next_rope_delta;
    Ok(())
}

/// True hardware-batched multi-lane decode forward pass across `batch: &[(lane_idx, token_id)]`
/// (`1 <= batch.len() <= 8`).
///
/// Shares 100% of dense GEMM, router, MoE, and `lm_head` weight reads across all `C` active lanes
/// in a single GPU pass, looping only over per-lane stateful ops (`ple_conv_add`, `gdn_conv1d_silu`,
/// `gdn_recurrent`, `qsa_prep`, `qsa_indexer`, `qsa_attn`). Writes `[C, vocab_size]` logits into
/// `sc.logits`, optionally captures `sc.dflash_taps[0..5]` (`[C, H]`) so DFlash2 stays in sync
/// across concurrency changes, and advances `lanes[lane].pos += 1` for every lane in `batch`.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_decode_batch<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    weights: &Qwen4DenseWeights<B>,
    ple_store: Option<&PleNgramStore>,
    pager: &mut Qwen4TidePager<B>,
    kv_pool: &mut Qwen4KvPool<B>,
    lanes: &mut [Qwen4SeqState<B>],
    sc: &Qwen4Scratch<B>,
    batch: &[(usize, u32)],
    tap_layers: Option<&[usize; 5]>,
    tap_mode: DFlashTapMode,
    stream: Stream,
) -> Result<()> {
    let rows = batch.len();
    if rows == 0 {
        return Ok(());
    }
    debug_assert!(rows <= 8 && rows <= sc.max_rows);
    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    let hc_h = cfg.hc_hidden_size();
    let gdn_conv_dim = cfg.gdn_conv_dim();
    let gdn_val_dim = cfg.gdn_val_dim();
    let nv = cfg.linear_num_value_heads;
    let nk = cfg.linear_num_key_heads;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    let iq_dim = cfg.indexer_n_heads * cfg.indexer_head_dim;
    let budget_groups = cfg.budget_groups();

    // Ensure KV pages cover `pos + 1` for every lane in this batch.
    let mut pos_list = [0usize; 8];
    let mut real_tokens = [0u32; 8];
    for (b, &(lane_idx, tok)) in batch.iter().enumerate() {
        let pos_b = lanes[lane_idx].pos;
        pos_list[b] = pos_b;
        real_tokens[b] = if (tok & 0x8000_0000) != 0 {
            QWEN4_IMAGE_PAD
        } else {
            tok
        };
        lanes[lane_idx].ensure_pages(pos_b + 1, kv_pool, stream)?;
    }

    // 1. CPU embed_tokens + per-lane PLE n-gram lookups -> 1 batched H2D upload.
    // Wait for any previous chunk/step's async H2D reads from `pinned_in`/`pinned_ple`/`pinned_mrope`
    // before overwriting them on the CPU!
    sc.wait_pinned_uploads()?;
    let emb_bytes = rows * h * 4;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
        let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows * h);
        weights.lookup_embeddings(&real_tokens[..rows], f32_sl);
    }
    let mut ple_ready = false;
    let mut ple_bytes = 0usize;
    if let Some(store) = ple_store {
        if !cfg.ple_layer_indices.is_empty() {
            let ple_dim = cfg.ple_embed_dim;
            let n_ple = rows * ple_dim;
            unsafe {
                let sl = backend.pinned_as_mut_slice(sc.pinned_ple)?;
                let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, n_ple);
                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    store.lookup_tokens(
                        &mut lanes[lane_idx].ple.prev_tokens,
                        &[real_tokens[b]],
                        &mut f32_sl[b * ple_dim..(b + 1) * ple_dim],
                    )?;
                }
            }
            ple_bytes = n_ple * 4;
            ple_ready = true;
        }
    }
    pager.begin_step_rescues(rows);
    pager.wait_pending_adapt(stream)?;
    pager.ring_begin_step();
    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
    if ple_ready {
        backend.memcpy_h2d_async(sc.ple_emb, 0, sc.pinned_ple, 0, ple_bytes, stream)?;
    }
    sc.mark_pinned_uploads(stream)?;
    backend.qwen4_repeat_hc(sc.hyper, sc.emb_in, rows, c, h, stream)?;

    let mut qsa_idx = 0usize;
    let mut gdn_idx = 0usize;
    let mut h_norm_ready = false;
    let watch_this = pager.watch_routes;
    if watch_this {
        pager.begin_watched_route();
    }

    for layer_idx in 0..cfg.num_hidden_layers {
        let lw = &weights.layers[layer_idx];

        // ---- Optional Layer-1 PLE injection ----
        if let Some(ref ple_w) = lw.ple {
            if ple_ready {
                matmul_multi_rows(
                    backend,
                    &[
                        (&ple_w.key_proj, sc.ple_emb, sc.ple_key),
                        (&ple_w.value_proj, sc.ple_emb, sc.ple_val),
                    ],
                    rows,
                    stream,
                )?;
                backend.qwen4_rmsnorm_1plus(sc.ple_key, sc.ple_key, ple_w.norm_key, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                backend.qwen4_rmsnorm_1plus(sc.h_norm, sc.hyper, ple_w.norm_query, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                backend.qwen4_ple_gate(sc.ple_gv, sc.ple_key, sc.h_norm, sc.ple_val, rows, c, h, stream)?;
                backend.qwen4_rmsnorm_1plus(sc.ple_gv_norm, sc.ple_gv, ple_w.norm_conv, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                let row_bytes = hc_h * 4;
                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    backend.qwen4_ple_conv_add(
                        sc.hyper.slice(b * row_bytes, row_bytes),
                        lanes[lane_idx].ple.conv,
                        sc.ple_gv.slice(b * row_bytes, row_bytes),
                        sc.ple_gv_norm.slice(b * row_bytes, row_bytes),
                        ple_w.conv1d_w,
                        None,
                        hc_h,
                        1,
                        stream,
                    )?;
                }
                h_norm_ready = false;
            }
        }

        // ---- Sub-block 1: Attention HC + Batched GDN / QSA ----
        let _ = run_hc_pre(backend, cfg, &lw.attn_hc, sc, rows, h_norm_ready, None, stream)?;

        if let Some(taps) = tap_layers {
            if tap_mode == DFlashTapMode::AttnMix {
                if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                }
            } else if tap_mode == DFlashTapMode::NextAttnMix && layer_idx > 0 {
                if let Some(slot) = taps.iter().position(|&id| id + 1 == layer_idx) {
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                }
            }
        }

        match &lw.attn {
            Qwen4AttnWeights::Gdn(g) => {
                let gi = gdn_idx;
                gdn_idx += 1;
                matmul_multi_rows(
                    backend,
                    &[
                        (&g.in_proj_qkv, sc.x_mixed, sc.gdn_qkv),
                        (&g.in_proj_z, sc.x_mixed, sc.gdn_z),
                        (&g.in_proj_a, sc.x_mixed, sc.gdn_a),
                        (&g.in_proj_b, sc.x_mixed, sc.gdn_b),
                    ],
                    rows,
                    stream,
                )?;
                // rows==1: fused conv+gate (1 launch instead of gate+conv), matching `qwen4_forward_rows_inner`.
                if rows > 1 {
                    backend.qwen4_gdn_gate(
                        sc.gdn_beta,
                        sc.gdn_g,
                        sc.gdn_a,
                        sc.gdn_b,
                        g.a_log,
                        g.dt_bias,
                        nv,
                        rows,
                        stream,
                    )?;
                }
                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    let gs = &lanes[lane_idx].gdn[gi];
                    let qkv_b = sc.gdn_qkv.slice(b * gdn_conv_dim * 4, gdn_conv_dim * 4);
                    let beta_b = sc.gdn_beta.slice(b * nv * 4, nv * 4);
                    let g_b = sc.gdn_g.slice(b * nv * 4, nv * 4);
                    let out_b = sc.gdn_out.slice(b * gdn_val_dim * 4, gdn_val_dim * 4);
                    if rows == 1 {
                        backend.qwen4_gdn_conv1d_silu_gate(
                            qkv_b,
                            gs.conv,
                            qkv_b,
                            g.conv1d_w,
                            None,
                            beta_b,
                            g_b,
                            sc.gdn_a,
                            sc.gdn_b,
                            g.a_log,
                            g.dt_bias,
                            gdn_conv_dim,
                            nv,
                            1,
                            stream,
                        )?;
                    } else {
                        backend.qwen4_gdn_conv1d_silu(
                            qkv_b,
                            gs.conv,
                            qkv_b,
                            g.conv1d_w,
                            None,
                            gdn_conv_dim,
                            1,
                            stream,
                        )?;
                    }
                    backend.qwen4_gdn_recurrent(
                        out_b,
                        gs.ssm,
                        gs.ssm,
                        qkv_b,
                        beta_b,
                        g_b,
                        nk,
                        nv,
                        1,
                        stream,
                    )?;
                }
                backend.qwen4_rmsnorm_gated(
                    sc.gdn_out,
                    sc.gdn_out,
                    sc.gdn_z,
                    g.norm_w,
                    nv,
                    rows,
                    cfg.rms_norm_eps,
                    cfg.gdn_use_silu_gate,
                    stream,
                )?;
                g.out_proj.matmul_rows(backend, sc.block_out, sc.gdn_out, rows, stream)?;
            }
            Qwen4AttnWeights::Qsa(q) => {
                let qi = qsa_idx;
                let kc = kv_pool.k_cache[qi];
                let ks = kv_pool.k_scales[qi];
                let vc = kv_pool.v_cache[qi];
                let vs = kv_pool.v_scales[qi];
                qsa_idx += 1;

                matmul_multi_rows(
                    backend,
                    &[
                        (&q.q_proj, sc.x_mixed, sc.qsa_qg),
                        (&q.k_proj, sc.x_mixed, sc.qsa_k),
                        (&q.v_proj, sc.x_mixed, sc.qsa_v),
                        (&q.index_qk_proj, sc.x_mixed, sc.qsa_idx_qk),
                    ],
                    rows,
                    stream,
                )?;

                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    let st = &lanes[lane_idx];
                    let qs = &st.qsa[qi];
                    let pos_b = pos_list[b];
                    let q_b = sc.qsa_q.slice(b * q_dim * 4, q_dim * 4);
                    let gate_b = sc.qsa_gate.slice(b * q_dim * 4, q_dim * 4);
                    let qg_b = sc.qsa_qg.slice(b * q_dim * 2 * 4, q_dim * 2 * 4);
                    let k_b = sc.qsa_k.slice(b * kv_dim * 4, kv_dim * 4);
                    let v_b = sc.qsa_v.slice(b * kv_dim * 4, kv_dim * 4);
                    let idx_qk_b = sc.qsa_idx_qk.slice(b * idx_qk_dim * 4, idx_qk_dim * 4);
                    let iq_b = sc.qsa_iq.slice(b * iq_dim * 4, iq_dim * 4);
                    let scores_b = sc.qsa_scores.slice(b * sc.max_groups * 4, sc.max_groups * 4);
                    let topk_b = sc.qsa_topk.slice(b * budget_groups * 4, budget_groups * 4);
                    let out_b = sc.qsa_out.slice(b * q_dim * 4, q_dim * 4);

                    backend.qwen4_qsa_prep(
                        q_b,
                        gate_b,
                        kc,
                        ks,
                        vc,
                        vs,
                        qg_b,
                        k_b,
                        v_b,
                        q.q_norm,
                        q.k_norm,
                        st.page_table_gpu,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        pos_b,
                        1,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        None,
                        st.rope_delta,
                        stream,
                    )?;
                    backend.qwen4_qsa_indexer(
                        iq_b,
                        scores_b,
                        topk_b,
                        qs.ik_comp,
                        qs.ik_tail,
                        idx_qk_b,
                        q.index_q_ln,
                        q.index_k_ln,
                        pos_b,
                        1,
                        sc.max_groups,
                        budget_groups,
                        cfg.rope_theta,
                        cfg.rms_norm_eps,
                        None,
                        st.rope_delta,
                        stream,
                    )?;
                    let max_complete_groups = (pos_b + 1) / cfg.indexer_compress_ratio;
                    let topk_opt = if max_complete_groups > budget_groups {
                        Some(topk_b)
                    } else {
                        None
                    };
                    let n_eff_keys = if topk_opt.is_some() {
                        cfg.indexer_budget + 3
                    } else {
                        pos_b + 1
                    };
                    let num_splits = if n_eff_keys >= 64 {
                        (n_eff_keys / 32).clamp(2, sc.max_splits)
                    } else {
                        1
                    };
                    backend.qwen4_qsa_attn(
                        out_b,
                        sc.qsa_part_o,
                        sc.qsa_part_m,
                        sc.qsa_part_l,
                        q_b,
                        gate_b,
                        kc,
                        ks,
                        vc,
                        vs,
                        st.page_table_gpu,
                        topk_opt,
                        cfg.num_attention_heads,
                        cfg.num_key_value_heads,
                        pos_b,
                        1,
                        budget_groups,
                        num_splits,
                        stream,
                    )?;
                }
                q.o_proj.matmul_rows(backend, sc.block_out, sc.qsa_out, rows, stream)?;
            }
        }

        // Inject attention output + precompute `mlp_hc.hc_norm`.
        backend.qwen4_hc_inject(
            sc.hyper,
            sc.block_out,
            sc.hc_inj,
            Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)),
            None,
            rows,
            c,
            h,
            stream,
        )?;

        // ---- Sub-block 2: Batched MLP HC + Shared Expert + Sparse MoE ----
        let moe_x16_opt = if rows >= 2 && rows <= 8 { Some(sc.moe_x16) } else { None };
        let moe_x16_ready = run_hc_pre(backend, cfg, &lw.mlp_hc, sc, rows, true, moe_x16_opt, stream)?;
        if let Some(taps) = tap_layers {
            if tap_mode == DFlashTapMode::MlpMix {
                if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                }
            }
        }

        matmul_multi_rows(
            backend,
            &[
                (&lw.shared_gate_proj, sc.x_mixed, sc.shared_g),
                (&lw.shared_up_proj, sc.x_mixed, sc.shared_u),
                (&lw.shared_expert_gate, sc.x_mixed, sc.shared_gate),
                (&lw.router_w, sc.x_mixed, sc.router_logits),
            ],
            rows,
            stream,
        )?;
        let fuse_router_moe = pager.all_resident && rows >= 2 && rows <= 16 && !watch_this;
        if !fuse_router_moe {
            backend.qwen4_router_softmax_topk8(
                sc.route,
                sc.router_logits,
                cfg.num_experts,
                rows,
                16,
                cfg.norm_topk_prob,
                stream,
            )?;
        }
        let (fast_mapped, overflow_r_host) = if pager.all_resident {
            lw.shared_down_proj.matmul_swiglu_rows(backend, sc.shared_out, sc.shared_g, sc.shared_u, rows, stream)?;
            if watch_this {
                let mut r0 = [0u32; 16];
                backend.memcpy_d2h_sync(
                    unsafe { std::slice::from_raw_parts_mut(r0.as_mut_ptr() as *mut u8, 64) },
                    sc.route,
                    0,
                    stream,
                )?;
                pager.record_layer_route(layer_idx, &r0);
            }
            pager.stats.vram_hits += (rows * 8) as u64;
            (Some(crate::pager::StagedRescues::default()), None)
        } else {
            let mut ring_published = false;
            if rows <= 8 {
                if let Some((seq, step_dev)) = pager.ring_current() {
                    ring_published = backend
                        .qwen4_publish_route_mapped(sc.route, step_dev, layer_idx, rows, seq, stream)
                        .is_ok();
                }
            }
            backend.record_event(pager.route_ready_event, stream)?;
            lw.shared_down_proj.matmul_swiglu_rows(backend, sc.shared_out, sc.shared_g, sc.shared_u, rows, stream)?;
            // Pass 1 (VRAM-Hit MoE): runs on `compute_stream` in parallel with `copy_stream` rescue DMAs!
            let batch_moe_params = MoeDispatchParams {
                batch_size: rows,
                hidden_size: h,
                intermediate_size: cfg.moe_intermediate_size,
                top_k: cfg.num_experts_per_tok,
                weight_dtype: pager.expert_dtype,
                expert_stride_bytes: pager.slab_bytes,
            };
            backend.qwen4_moe_rows_grouped_256(
                sc.moe_mid,
                sc.moe_tmp,
                sc.x_mixed,
                sc.moe_x16,
                sc.route,
                pager.layer_slot_table(layer_idx),
                pager.expert_pool,
                sc.moe_desc,
                rows,
                batch_moe_params,
                stream,
            )?;

            let mut r_host = vec![0u32; rows * 16];
            let mut got_route = false;
            if ring_published {
                if let Some((seq, _)) = pager.ring_current() {
                    if let Some(v) = pager.ring_poll_route(layer_idx, rows, seq) {
                        r_host = v;
                        got_route = true;
                    }
                }
            }
            if !got_route {
                backend.stream_wait_event(pager.copy_stream, pager.route_ready_event)?;
                backend.memcpy_d2h_sync(
                    unsafe {
                        std::slice::from_raw_parts_mut(r_host.as_mut_ptr() as *mut u8, rows * 64)
                    },
                    sc.route,
                    0,
                    pager.copy_stream,
                )?;
            }
            if watch_this {
                let mut r0 = [0u32; 16];
                r0.copy_from_slice(&r_host[..16]);
                pager.record_layer_route(layer_idx, &r0);
            }
            match pager.try_stage_rescues_split(layer_idx, &r_host, rows, pager.copy_stream)? {
                Some(staged) => {
                    if staged.n_mapped > 0 {
                        backend.record_event(pager.rescue_done_event, pager.copy_stream)?;
                        backend.stream_wait_event(stream, pager.rescue_done_event)?;
                    }
                    (Some(staged), None)
                }
                None => (None, Some(r_host)),
            }
        };

        let expert_dtype = pager.expert_dtype;
        let moe_params = MoeDispatchParams {
            batch_size: rows,
            hidden_size: h,
            intermediate_size: cfg.moe_intermediate_size,
            top_k: cfg.num_experts_per_tok,
            weight_dtype: expert_dtype,
            expert_stride_bytes: pager.slab_bytes,
        };
        let mut fused_moe_st: Option<smalltide_core::DeviceBuf> = None;
        if let Some(staged) = fast_mapped {
            if pager.all_resident {
                let st_gpu = pager.layer_slot_table(layer_idx);
                if fuse_router_moe {
                    backend.qwen4_router_moe_rows_grouped_256(
                        sc.moe_mid,
                        sc.moe_tmp,
                        sc.x_mixed,
                        sc.moe_x16,
                        sc.route,
                        sc.router_logits,
                        st_gpu,
                        pager.expert_pool,
                        sc.moe_desc,
                        cfg.num_experts,
                        rows,
                        cfg.norm_topk_prob,
                        moe_x16_ready,
                        moe_params,
                        stream,
                    )?;
                } else {
                    backend.qwen4_moe_rows_grouped_256(
                        sc.moe_mid,
                        sc.moe_tmp,
                        sc.x_mixed,
                        sc.moe_x16,
                        sc.route,
                        st_gpu,
                        pager.expert_pool,
                        sc.moe_desc,
                        rows,
                        moe_params,
                        stream,
                    )?;
                }
                fused_moe_st = Some(st_gpu);
            } else {
                // Pass 1 (VRAM-Hit MoE) already ran concurrently with `copy_stream`!
                let st_post = if staged.n_mapped > 0 {
                    backend.qwen4_moe_rows_grouped_256(
                        sc.moe_mid,
                        sc.moe_tmp,
                        sc.x_mixed,
                        sc.moe_x16,
                        sc.route,
                        pager.rescue_only_st_gpu,
                        pager.expert_pool,
                        sc.moe_desc,
                        rows,
                        moe_params,
                        stream,
                    )?;
                    pager.merged_st_gpu
                } else {
                    pager.layer_slot_table(layer_idx)
                };
                fused_moe_st = Some(st_post);
                pager.commit_in_place_lru(layer_idx, staged, stream)?;
            }
        } else {
            let r_host = overflow_r_host.unwrap();
            backend.zero_f32(sc.moe_tmp, rows * 8 * h, stream)?;
            let pool = pager.expert_pool;
            let stride = pager.slab_bytes;
            let inter = cfg.moe_intermediate_size;
            pager.run_prefill_moe_grouped(
                layer_idx,
                &r_host,
                sc.route,
                rows,
                sc.moe_desc,
                sc.pinned_desc,
                stream,
                |n_work, pairs_off| {
                    let gp = GroupedMoeParams {
                        rows,
                        n_work,
                        hidden_size: h,
                        intermediate_size: inter,
                        expert_stride_bytes: stride,
                        pairs_offset_bytes: pairs_off,
                        weight_dtype: expert_dtype,
                    };
                    backend.moe_grouped(
                        sc.block_out,
                        sc.moe_mid,
                        sc.moe_tmp,
                        sc.x_mixed,
                        sc.route,
                        pool,
                        sc.moe_desc,
                        gp,
                        false,
                        stream,
                    )
                },
            )?;
            backend.moe_reduce_rows(sc.block_out, sc.moe_tmp, h, rows, stream)?;
        }

        let next_norm = if layer_idx + 1 < cfg.num_hidden_layers {
            let next_lw = &weights.layers[layer_idx + 1];
            if next_lw.ple.is_some() && ple_ready {
                None
            } else {
                Some((sc.h_norm, next_lw.attn_hc.hc_norm, cfg.rms_norm_eps))
            }
        } else {
            Some((sc.h_norm, weights.final_hc_mixer.hc_norm, cfg.rms_norm_eps))
        };
        if let Some(st_moe) = fused_moe_st {
            backend.qwen4_hc_inject_moe(
                sc.hyper,
                sc.moe_tmp,
                st_moe,
                sc.route,
                sc.hc_inj,
                next_norm,
                Some((sc.shared_out, sc.shared_gate)),
                sc.block_out,
                rows,
                c,
                h,
                stream,
            )?;
        } else {
            backend.qwen4_hc_inject(
                sc.hyper,
                sc.block_out,
                sc.hc_inj,
                next_norm,
                Some((sc.shared_out, sc.shared_gate)),
                rows,
                c,
                h,
                stream,
            )?;
        }
        h_norm_ready = next_norm.is_some();
    }

    // ---- Final HC Mixer + Batched LM Head (`[rows, vocab_size]`) ----
    let _ = run_hc_pre(backend, cfg, &weights.final_hc_mixer, sc, rows, h_norm_ready, None, stream)?;
    weights
        .lm_head
        .matmul_rows(backend, sc.logits, sc.x_mixed, rows, stream)?;

    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
        lanes[lane_idx].pos = pos_list[b] + 1;
    }
    if watch_this {
        pager.commit_watched_route(batch[0].0, pos_list[0], batch[0].1);
    }
    Ok(())
}
