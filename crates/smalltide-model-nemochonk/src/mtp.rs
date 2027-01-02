//! Built-in 1-Layer Multi-Token Prediction (`mtp_layers.0`, `depth = 1..3`) drafter &
//! teacher-forced KV synchronizer for Mistral 5 Nano (`NemoChonk`).
//!
//! Shares:
//! - `TideExpertPager` at `moe_layer_idx = 28` (`512` MXFP4 routed experts, `top_k = 10`),
//! - `Fp8KvPool` + `NemoChonkIkPool` at `dsa_layer_idx = 8` (64-token paged KV + FP16 DSA keys!),
//! - Host-RAM `tok_embeddings` (`0` VRAM) and GPU `output.weight` (`lm_head`, with fused
//!   `qwen4_lmhead_argmax` for greedy or `logits_filter_rows` for stochastic `q_dists`!).

use crate::config::{NemoChonkConfig, NemoChonkDsaSharing};
use crate::forward::{
    dsa_indexer_topk_dispatch, dsa_kv_store_dispatch, dsa_mqa_attn_dispatch, finish_routed_moe_experts,
    run_dsa_mqa_single_inner,
};
use crate::state::{
    NemoChonkIkPool, NemoChonkScratch, NemoChonkSeqState, NC_BATCH_MAX_LANES,
    NC_BATCH_SPEC_MAX_ROWS, NC_BATCH_VERIFY_LANE_ROWS, NC_VERIFY_MAX_ROWS,
};
use crate::weights::{
    matmul_multi_rows, sparse_w2_max_rows, DensePrecision, NemoChonkDenseWeights,
    NemoChonkLinearWeight, NemoChonkMtpWeights,
};
use smalltide_core::{ComputeBackend, DeviceBuf, Result, Stream};
use smalltide_tide::fp8_kv_pool::Fp8KvPool;
use smalltide_tide::moe_pager::TideExpertPager;
use smalltide_tide::sampling::{finalize_scaled_probs_min_p, next_uniform_f32, sample_from_probs};
use std::sync::OnceLock;

fn parse_confidence(value: &str) -> f32 {
    value
        .trim()
        .parse::<f32>()
        .ok()
        .filter(|v| (0.0..=1.0).contains(v))
        .unwrap_or(0.0)
}

pub(crate) fn mtp_confidence() -> f32 {
    static CUTOFF: OnceLock<f32> = OnceLock::new();
    *CUTOFF.get_or_init(|| {
        std::env::var("SMALLTIDE_MTP_CONFIDENCE")
            .map(|v| parse_confidence(&v))
            .unwrap_or(0.0)
    })
}

// Product of peak probabilities is a confidence heuristic, not an acceptance
// probability. Both sampling paths return normalized candidates in descending order.
fn continue_drafting(confidence: &mut f32, q: &[(u32, f32)], cutoff: f32) -> bool {
    if cutoff == 0.0 {
        return true;
    }
    *confidence *= q.first().map_or(0.0, |&(_, p)| p);
    *confidence >= cutoff
}

/// Number of leading `lm_head` rows the MTP drafter scores (`SMALLTIDE_MTP_DRAFT_VOCAB`, default
/// `65536`, clamped to `1024..=full_vocab`; `0` means the full vocab).
///
/// Tekken orders ids by BPE frequency after the special tokens, so the head of the vocab covers
/// most drafts; `65536` substantially lifts code/prose/multilingual acceptance over `32768` with
/// minimal Q4-draft overhead. Lossless: the trunk always verifies against the full `lm_head`, so a
/// restricted draft can only lower acceptance, never change the output distribution.
pub(crate) fn resolve_mtp_draft_vocab(full_vocab: usize) -> usize {
    static DRAFT_VOCAB: OnceLock<usize> = OnceLock::new();
    let requested = *DRAFT_VOCAB.get_or_init(|| {
        std::env::var("SMALLTIDE_MTP_DRAFT_VOCAB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(65536)
    });
    if requested == 0 || requested >= full_vocab {
        full_vocab
    } else {
        requested.clamp(1024.min(full_vocab), full_vocab)
    }
}

/// Runs `mtp_layers.0` for `rows` (`1 <= rows <= sc.max_rows`) paired `(tokens, h_in_gpu [rows, 3072])`
/// starting at `mtp_pos0`, writing post-`mtp_norm` hidden states `[rows, 3072]` into `h_out_gpu`.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_forward_rows<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    tokens: &[u32],
    h_in_gpu: DeviceBuf,
    h_out_gpu: DeviceBuf,
    mtp_pos0: usize,
    stream: Stream,
) -> Result<()> {
    nemochonk_mtp_forward_rows_impl(
        backend,
        cfg,
        weights,
        mtp,
        pager,
        kv_pool,
        ik_pool,
        state,
        sc,
        Some(tokens),
        tokens.len(),
        h_in_gpu,
        h_out_gpu,
        mtp_pos0,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn nemochonk_mtp_forward_rows_impl<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    tokens: Option<&[u32]>,
    rows: usize,
    h_in_gpu: DeviceBuf,
    h_out_gpu: DeviceBuf,
    mtp_pos0: usize,
    stream: Stream,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    let h = cfg.hidden_size;
    state.ensure_pages((mtp_pos0 + rows).max(state.pos), kv_pool, stream)?;

    // 1. Lookup shifted token embeddings in Host RAM -> async H2D into `sc.emb_in`
    //    (skipped when `tokens.is_none()`, where `sc.emb_in` was already populated on GPU!).
    let emb_bytes = rows * h * 4;
    if let Some(toks) = tokens {
        sc.wait_pinned_uploads()?;
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
            let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows * h);
            weights.embed_tokens_into_f32(toks, dst);
            // MTP row `i` pairs trunk h at `mtp_pos0 + i` with the token at `mtp_pos0 + 1 + i`.
            state.overlay_image_rows(mtp_pos0 + 1, toks, h, dst);
        }
    }

    pager.wait_pending_adapt(stream)?;
    let direct_pcie_step = !pager.all_resident && rows <= 16 && pager.direct_pcie_mtp_draft_enabled();
    let gpu_self_contained = pager.all_resident || direct_pcie_step;
    let doorbell_step = if !gpu_self_contained && rows <= 8 {
        pager.doorbell_begin_step_range(mtp.moe_layer_idx, mtp.moe_layer_idx + 1)
    } else {
        None
    };

    if tokens.is_some() {
        backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
        sc.mark_pinned_uploads(stream)?;
    }

    // 2. `cat_eh = [RMSNorm(emb_in, norm_e) ; RMSNorm(h_in, norm_h)]` -> `mtp_linear` -> `res0 (sc.mtp_res)`
    backend.nemochonk_mtp_input_norm_cat(
        sc.mtp_cat,
        sc.emb_in,
        h_in_gpu,
        mtp.norm_e_w,
        mtp.norm_h_w,
        rows,
        h,
        cfg.norm_eps,
        stream,
    )?;
    mtp.linear
        .matmul_rows(backend, sc.mtp_res, sc.mtp_cat, rows, stream)?;

    // 3. Pre-attention norms: BOTH `x_attn` (`sc.x_mix`) AND `x_sc` (`sc.x_sc`) read `res0` (`sc.mtp_res`)!
    backend.rms_norm(sc.x_mix, sc.mtp_res, mtp.attn_norm_w, rows, h, cfg.norm_eps, stream)?;
    backend.rms_norm(
        sc.x_sc,
        sc.mtp_res,
        mtp.shortcut_pre_norm_w,
        rows,
        h,
        cfg.norm_eps,
        stream,
    )?;

    let mut early_route_recorded = false;
    if !gpu_self_contained && rows <= 16 {
        matmul_multi_rows(
            backend,
            &[
                (&mtp.gate, sc.x_sc, sc.router_logits),
                (&mtp.down_proj, sc.x_sc, sc.moe_z_in),
            ],
            rows,
            stream,
        )?;
        backend.nemochonk_router_topk10(
            sc.route,
            sc.router_logits,
            mtp.router_biases,
            cfg.routed_scale,
            cfg.bias_in_logit_space,
            cfg.num_experts,
            rows,
            stream,
        )?;
        if let Some((_db_seq, db_ring)) = doorbell_step {
            backend.nemochonk_doorbell_publish(
                db_ring,
                Some(sc.d_mc_vram),
                sc.route,
                pager.plan_decode_rescue(mtp.moe_layer_idx, sc.route, rows, stream)?,
                sc.moe_z_in,
                mtp.moe_layer_idx,
                rows,
                cfg.moe_latent_dim,
                0,
                stream,
            )?;
        } else {
            backend.record_event(pager.route_ready_event, stream)?;
            early_route_recorded = true;
        }
    }

    let fused_sc_projs = [
        (&mtp.gate, sc.x_sc, sc.router_logits),
        (&mtp.down_proj, sc.x_sc, sc.moe_z_in),
    ];
    let extra_slice: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)] =
        if gpu_self_contained || rows > 16 {
            &fused_sc_projs
        } else {
            &[]
        };

    // 4. Sparse MQA + DSA Indexer (`dsa_layer_idx = 8`) -> `sc.u_mix`, then `res1 = res0 + u_mix`
    let parallel_routed = gpu_self_contained && rows <= 16;
    let mtp_sharing = if mtp.dsa.indexer.is_some() {
        NemoChonkDsaSharing::Full
    } else {
        NemoChonkDsaSharing::Off
    };
    run_dsa_mqa_single_inner(
        backend,
        cfg,
        &mtp.dsa,
        mtp_sharing,
        mtp.dsa_layer_idx,
        cfg.mtp_dsa_topk,
        cfg.mtp_dsa_norm_eps,
        kv_pool,
        ik_pool,
        state.page_table_gpu,
        sc,
        sc.x_mix,
        sc.u_mix,
        extra_slice,
        mtp_pos0,
        rows,
        parallel_routed,
        stream,
    )?;
    backend.vec_add(sc.mtp_res, sc.mtp_res, sc.u_mix, rows * h, stream)?;

    // 5. Shared Expert (`rms_norm(res1) -> w1 -> clamped_relu2 -> w2`) + Routed MXFP4 MoE (`moe_layer_idx = 28`)
    backend.rms_norm(sc.x_ffn, sc.mtp_res, mtp.ffn_norm_w, rows, h, cfg.norm_eps, stream)?;
    if rows <= sparse_w2_max_rows() && mtp.shared_w2.is_neuron_major() {
        backend.zero_f32(sc.mtp_nz_meta, 1, stream)?;
        mtp.shared_w1.matmul_rows_clamped_relu2_idx(
            backend,
            sc.ffn_inter,
            sc.x_ffn,
            sc.mtp_nz_meta,
            None,
            Some(sc.u_ffn),
            h,
            rows,
            cfg.clamp_scale,
            stream,
        )?;
        mtp.shared_w2
            .matmul_rows_sparse(backend, sc.u_ffn, sc.ffn_inter, sc.mtp_nz_meta, rows, stream)?;
        if parallel_routed {
            backend.auto_graph_branch(stream);
        }
        finish_routed_moe_experts(
            backend,
            cfg,
            pager,
            sc,
            mtp.moe_layer_idx,
            mtp.routed_norm_w,
            if gpu_self_contained || rows > 16 { Some(mtp.router_biases) } else { None },
            rows,
            doorbell_step,
            early_route_recorded,
            false,
            stream,
        )?;
        mtp.up_proj
            .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
        if parallel_routed {
            backend.auto_graph_join(stream);
        }
    } else {
        mtp.shared_w1.matmul_rows_clamped_relu2(
            backend,
            sc.ffn_inter,
            sc.x_ffn,
            rows,
            cfg.clamp_scale,
            stream,
        )?;
        if gpu_self_contained {
            mtp.shared_w2
                .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
            if parallel_routed {
                backend.auto_graph_branch(stream);
            }
            finish_routed_moe_experts(
                backend,
                cfg,
                pager,
                sc,
                mtp.moe_layer_idx,
                mtp.routed_norm_w,
                Some(mtp.router_biases),
                rows,
                doorbell_step,
                early_route_recorded,
                false,
                stream,
            )?;
            mtp.up_proj
                .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
            if parallel_routed {
                backend.auto_graph_join(stream);
            }
        } else {
            mtp.shared_w2
                .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
            finish_routed_moe_experts(
                backend,
                cfg,
                pager,
                sc,
                mtp.moe_layer_idx,
                mtp.routed_norm_w,
                if rows > 16 { Some(mtp.router_biases) } else { None },
                rows,
                doorbell_step,
                early_route_recorded,
                false,
                stream,
            )?;
            mtp.up_proj
                .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
        }
    }

    // `res2 = res1 + u_shared + u_routed` -> `h_out = rms_norm(res2, mtp_norm.weight)`
    backend.vec_add(sc.mtp_res, sc.mtp_res, sc.u_ffn, rows * h, stream)?;
    backend.vec_add(sc.mtp_res, sc.mtp_res, sc.u_routed, rows * h, stream)?;
    backend.rms_norm(h_out_gpu, sc.mtp_res, mtp.final_norm_w, rows, h, cfg.norm_eps, stream)?;

    if let Some((db_seq, _)) = doorbell_step {
        pager.doorbell_finish_step(db_seq, rows, stream)?;
    }
    state.mtp_pos = mtp_pos0 + rows;
    Ok(())
}

/// Lossless KV/IK-only MTP cache synchronization for prefill and non-speculative steps where the
/// post-MTP hidden output is unused: computes ONLY `mtp_input_norm_cat -> mtp.linear -> attn_norm ->
/// [dsa.wk, dsa.wv, indexer.wk] -> nemochonk_dsa_kv_store` and advances `state.mtp_pos`, skipping
/// dead `wq` / attention / `wo` / shared FFN / routed MoE (layer 28) work completely!
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_kv_sync_rows<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    tokens: &[u32],
    h_in_gpu: DeviceBuf,
    mtp_pos0: usize,
    stream: Stream,
) -> Result<()> {
    let rows = tokens.len();
    if rows == 0 {
        return Ok(());
    }
    let h = cfg.hidden_size;
    state.ensure_pages((mtp_pos0 + rows).max(state.pos), kv_pool, stream)?;

    // 1. Lookup shifted token embeddings in Host RAM -> async H2D into `sc.emb_in`.
    let emb_bytes = rows * h * 4;
    sc.wait_pinned_uploads()?;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
        let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows * h);
        weights.embed_tokens_into_f32(tokens, dst);
        state.overlay_image_rows(mtp_pos0 + 1, tokens, h, dst);
    }
    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
    sc.mark_pinned_uploads(stream)?;

    // 2. `cat_eh -> mtp.linear -> rms_norm(attn_norm_w)` -> `sc.x_mix`.
    backend.nemochonk_mtp_input_norm_cat(
        sc.mtp_cat,
        sc.emb_in,
        h_in_gpu,
        mtp.norm_e_w,
        mtp.norm_h_w,
        rows,
        h,
        cfg.norm_eps,
        stream,
    )?;
    mtp.linear
        .matmul_rows(backend, sc.mtp_res, sc.mtp_cat, rows, stream)?;
    backend.rms_norm(
        sc.x_mix,
        sc.mtp_res,
        mtp.attn_norm_w,
        rows,
        h,
        cfg.norm_eps,
        stream,
    )?;

    // 3. Project ONLY `wk`, `wv`, and (if present) `indexer.wk`, then store into MTP KV + IK cache!
    let mut projs: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::with_capacity(3);
    projs.push((&mtp.dsa.wk, sc.x_mix, sc.dsa_k));
    projs.push((&mtp.dsa.wv, sc.x_mix, sc.dsa_v));
    if let Some(ref idx) = mtp.dsa.indexer {
        projs.push((&idx.wk, sc.x_mix, sc.dsa_k_idx));
    }
    matmul_multi_rows(backend, &projs, rows, stream)?;

    if let Some(ref idx) = mtp.dsa.indexer {
        dsa_kv_store_dispatch(
            backend,
            kv_pool,
            ik_pool,
            mtp.dsa_layer_idx,
            sc.dsa_k,
            sc.dsa_v,
            sc.dsa_k_idx,
            idx.k_ln_w,
            idx.k_ln_b,
            state.page_table_gpu,
            mtp_pos0,
            rows,
            cfg.mtp_dsa_norm_eps,
            stream,
        )?;
    } else {
        backend.zero_f32(sc.dsa_k_idx, (rows * cfg.dsa_head_dim).max(cfg.dsa_head_dim), stream)?;
        let dummy_ln = sc.dsa_k_idx.slice(0, cfg.dsa_head_dim * 4);
        dsa_kv_store_dispatch(
            backend,
            kv_pool,
            ik_pool,
            mtp.dsa_layer_idx,
            sc.dsa_k,
            sc.dsa_v,
            sc.dsa_k_idx,
            dummy_ln,
            dummy_ln,
            state.page_table_gpu,
            mtp_pos0,
            rows,
            cfg.mtp_dsa_norm_eps,
            stream,
        )?;
    }

    state.mtp_pos = mtp_pos0 + rows;
    Ok(())
}

/// Drafts `depth` (`1..=3`) speculative tokens greedily using `mtp_layers.0` + trunk `lm_head`.
///
/// Preconditions: `state.has_last_trunk_h` is true and `state.mtp_pos + 1 == state.pos` (`pos >= 1`).
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_draft_greedy<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    anchor: u32,
    depth: usize,
    use_fused_lmhead: bool,
    stream: Stream,
) -> Result<Vec<u32>> {
    let depth = depth.clamp(1, NC_VERIFY_MAX_ROWS - 1);
    let base_mtp_pos = state.mtp_pos;
    let pending = state.pending_mtp_tokens.len();
    let rows0 = pending + 1;
    let vocab = resolve_mtp_draft_vocab(cfg.vocab_size);
    let draft_lm_head = weights.lm_head.slice_first_rows(vocab);
    let h = cfg.hidden_size;
    let n_chunks = vocab.div_ceil(128);
    let part_bytes = n_chunks * 4;

    let mut drafts = Vec::with_capacity(depth);
    let mut cur_tok = anchor;
    let mut cur_slot = pending;

    for d in 0..depth {
        let h_out = if d == 0 {
            let mut toks0 = [0u32; NC_VERIFY_MAX_ROWS];
            toks0[..pending].copy_from_slice(&state.pending_mtp_tokens);
            toks0[pending] = anchor;
            let h_in = if pending > 0 {
                state.pending_mtp_h.slice(0, rows0 * h * 4)
            } else {
                state.last_trunk_h
            };
            let h_out_all = sc.mtp_h_in.slice(0, rows0 * h * 4);
            nemochonk_mtp_forward_rows(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                state,
                sc,
                &toks0[..rows0],
                h_in,
                h_out_all,
                base_mtp_pos,
                stream,
            )?;
            state.pending_mtp_tokens.clear();
            cur_slot = pending;
            sc.mtp_h_in.slice(pending * h * 4, h * 4)
        } else {
            let h_in = sc.mtp_h_in.slice(cur_slot * h * 4, h * 4);
            let next_slot = if cur_slot == 0 { 1 } else { 0 };
            let h_out_d = sc.mtp_h_in.slice(next_slot * h * 4, h * 4);
            nemochonk_mtp_forward_rows(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                state,
                sc,
                &[cur_tok],
                h_in,
                h_out_d,
                base_mtp_pos + rows0 + (d - 1),
                stream,
            )?;
            cur_slot = next_slot;
            h_out_d
        };

        let next_id = if use_fused_lmhead && weights.precision == DensePrecision::Fp8 {
            if let NemoChonkLinearWeight::Fp8 {
                w,
                scales,
                k_cols,
                ..
            } = draft_lm_head
            {
                let pv = sc.logits.slice(0, part_bytes);
                let pi = sc.logits.slice(part_bytes, part_bytes);
                let ov = sc.logits.slice(part_bytes * 2, 4);
                backend.qwen4_lmhead_argmax(
                    sc.argmax_ids,
                    ov,
                    pv,
                    pi,
                    h_out,
                    w,
                    scales,
                    1,
                    vocab,
                    k_cols,
                    128,
                    stream,
                )?;
            } else {
                draft_lm_head.matmul_rows(backend, sc.logits, h_out, 1, stream)?;
                backend.argmax_rows_fast(
                    sc.argmax_ids,
                    sc.argmax_scratch,
                    sc.logits,
                    1,
                    vocab,
                    stream,
                )?;
            }
            let mut raw = [0u8; 4];
            backend.memcpy_d2h_sync(&mut raw, sc.argmax_ids.slice(0, 4), 0, stream)?;
            u32::from_le_bytes(raw)
        } else {
            draft_lm_head.matmul_rows(backend, sc.logits, h_out, 1, stream)?;
            backend.argmax_rows_fast(
                sc.argmax_ids,
                sc.argmax_scratch,
                sc.logits,
                1,
                vocab,
                stream,
            )?;
            let mut raw = [0u8; 4];
            backend.memcpy_d2h_sync(&mut raw, sc.argmax_ids.slice(0, 4), 0, stream)?;
            u32::from_le_bytes(raw)
        };

        drafts.push(next_id);
        cur_tok = next_id;
    }

    // Rewind `state.mtp_pos` to `base_mtp_pos + rows0`: positions `[base_mtp_pos .. base_mtp_pos + rows0)`
    // ALREADY hold exact trunk-teacher-forced KV! Positions `base_mtp_pos + rows0 ..` will be refreshed
    // with `verify_trunk_h[0..accepted]` on the next step's fused `d = 0` pass!
    state.mtp_pos = base_mtp_pos + rows0;
    Ok(drafts)
}

/// Drafts `depth` (`1..=3`) speculative tokens stochastically (`temperature, top_p, top_k, min_p`)
/// using `mtp_layers.0` + `logits_filter_rows` (`~2 KiB` D2H per draft), returning `(draft_ids, q_dists)`.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_draft_sampled<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    anchor: u32,
    depth: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    use_fused_lmhead: bool,
    rng_state: &mut u64,
    stream: Stream,
) -> Result<(Vec<u32>, Vec<Vec<(u32, f32)>>)> {
    if temperature <= 1e-4 {
        let drafts = nemochonk_mtp_draft_greedy(
            backend,
            cfg,
            weights,
            mtp,
            pager,
            kv_pool,
            ik_pool,
            state,
            sc,
            anchor,
            depth,
            use_fused_lmhead,
            stream,
        )?;
        let q_dists = drafts.iter().map(|&t| vec![(t, 1.0f32)]).collect();
        return Ok((drafts, q_dists));
    }

    const FILTER_CAP: usize = 256;
    let depth = depth.clamp(1, NC_VERIFY_MAX_ROWS - 1);
    let base_mtp_pos = state.mtp_pos;
    let pending = state.pending_mtp_tokens.len();
    let rows0 = pending + 1;
    let vocab = resolve_mtp_draft_vocab(cfg.vocab_size);
    let draft_lm_head = weights.lm_head.slice_first_rows(vocab);
    let h = cfg.hidden_size;

    let mut drafts = Vec::with_capacity(depth);
    let mut q_dists = Vec::with_capacity(depth);
    let cutoff = mtp_confidence();
    let mut confidence = 1.0;
    let mut cur_tok = anchor;
    let mut cur_slot = pending;
    let mut raw_filter = [0u8; (1 + 2 * FILTER_CAP) * 4];
    let inv_t = 1.0 / temperature;
    let margin = (20.0 * temperature.max(0.05)).max(1.0);

    for d in 0..depth {
        let h_out = if d == 0 {
            let mut toks0 = [0u32; NC_VERIFY_MAX_ROWS];
            toks0[..pending].copy_from_slice(&state.pending_mtp_tokens);
            toks0[pending] = anchor;
            let h_in = if pending > 0 {
                state.pending_mtp_h.slice(0, rows0 * h * 4)
            } else {
                state.last_trunk_h
            };
            let h_out_all = sc.mtp_h_in.slice(0, rows0 * h * 4);
            nemochonk_mtp_forward_rows(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                state,
                sc,
                &toks0[..rows0],
                h_in,
                h_out_all,
                base_mtp_pos,
                stream,
            )?;
            state.pending_mtp_tokens.clear();
            cur_slot = pending;
            sc.mtp_h_in.slice(pending * h * 4, h * 4)
        } else {
            let h_in = sc.mtp_h_in.slice(cur_slot * h * 4, h * 4);
            let next_slot = if cur_slot == 0 { 1 } else { 0 };
            let h_out_d = sc.mtp_h_in.slice(next_slot * h * 4, h * 4);
            nemochonk_mtp_forward_rows(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                state,
                sc,
                &[cur_tok],
                h_in,
                h_out_d,
                base_mtp_pos + rows0 + (d - 1),
                stream,
            )?;
            cur_slot = next_slot;
            h_out_d
        };

        draft_lm_head.matmul_rows(backend, sc.logits, h_out, 1, stream)?;

        let fbuf = sc.logits_filter_buf;
        let row_max = fbuf.slice(0, 4);
        let scratch = fbuf.slice(4, 32 * 4);
        let d2h_base = 33 * 4;
        let counts = fbuf.slice(d2h_base, 4);
        let out_idx = fbuf.slice(d2h_base + 4, FILTER_CAP * 4);
        let out_val = fbuf.slice(d2h_base + 4 + FILTER_CAP * 4, FILTER_CAP * 4);
        backend.logits_filter_rows(
            out_idx,
            out_val,
            counts,
            row_max,
            scratch,
            sc.logits,
            1,
            vocab,
            margin,
            FILTER_CAP,
            stream,
        )?;
        let d2h_len = raw_filter.len();
        backend.memcpy_d2h_sync(
            &mut raw_filter,
            fbuf.slice(d2h_base, d2h_len),
            0,
            stream,
        )?;

        let word = |w: usize| u32::from_le_bytes(raw_filter[w * 4..(w + 1) * 4].try_into().unwrap());
        let cnt = word(0) as usize;
        let q = if cnt > 0 && cnt <= FILTER_CAP {
            let mut cands = Vec::with_capacity(cnt);
            for j in 0..cnt {
                let id = word(1 + j);
                let v = f32::from_bits(word(1 + FILTER_CAP + j));
                cands.push((id, v * inv_t));
            }
            finalize_scaled_probs_min_p(cands, top_p, top_k, min_p)
        } else {
            let mut full = vec![0.0f32; vocab];
            let dst_u8 =
                unsafe { std::slice::from_raw_parts_mut(full.as_mut_ptr() as *mut u8, vocab * 4) };
            backend.memcpy_d2h_sync(dst_u8, sc.logits.slice(0, vocab * 4), 0, stream)?;
            smalltide_tide::sampling::truncated_target_probs_min_p(
                &full,
                temperature,
                top_p,
                top_k,
                min_p,
            )
        };
        let next_id = sample_from_probs(&q, rng_state);
        // Always keep the current proposal and its unmodified distribution for
        // rejection sampling. Only skip future proposals and their KV writes.
        let extend = d + 1 < depth && continue_drafting(&mut confidence, &q, cutoff);
        drafts.push(next_id);
        q_dists.push(q);
        if !extend {
            break;
        }
        cur_tok = next_id;
    }

    state.mtp_pos = base_mtp_pos + rows0;
    Ok((drafts, q_dists))
}

/// Zero-sync GPU greedy MTP drafter: enqueues all `depth` draft steps AND populates `sc.emb_in[0..1+depth]`
/// for the immediately following trunk verify pass with **ZERO CPU-GPU syncs**!
/// Writes `draft_ids[0..depth]` into `sc.spec_d2h_buf[0..depth*4]`.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_draft_greedy_zero_sync<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    anchor: u32,
    depth: usize,
    use_fused_lmhead: bool,
    q4_cert: Option<&crate::weights::LmHeadQ4Cert<B>>,
    stream: Stream,
) -> Result<()> {
    let depth = depth.clamp(1, NC_VERIFY_MAX_ROWS - 1);
    let (draft_emb_dev, _) = weights.draft_emb_dev.expect("zero-sync requires draft_emb_dev");
    let draft_emb_vocab = weights.draft_emb_vocab;
    let base_mtp_pos = state.mtp_pos;
    let pending = state.pending_mtp_tokens.len();
    let rows0 = pending + 1;
    let vocab = resolve_mtp_draft_vocab(cfg.vocab_size).min(draft_emb_vocab);
    let draft_lm_head = weights.lm_head.slice_first_rows(vocab);
    let h = cfg.hidden_size;
    let n_chunks = vocab.div_ceil(128);
    let part_bytes = n_chunks * 4;

    let mut toks0 = [0u32; NC_VERIFY_MAX_ROWS];
    toks0[..pending].copy_from_slice(&state.pending_mtp_tokens);
    toks0[pending] = anchor;
    state.pending_mtp_tokens.clear();

    // Single H2D upload for `[pending_mtp_tokens..., anchor]`; save `anchor`'s row for verify row 0.
    sc.wait_pinned_uploads()?;
    let emb0_bytes = rows0 * h * 4;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
        let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows0 * h);
        weights.embed_tokens_into_f32(&toks0[..rows0], dst);
    }
    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb0_bytes, stream)?;
    sc.mark_pinned_uploads(stream)?;
    backend.vec_copy(
        sc.verify_emb0,
        sc.emb_in.slice(pending * h * 4, h * 4),
        h,
        stream,
    )?;

    let mut cur_slot = pending;
    for d in 0..depth {
        let h_out = if d == 0 {
            let h_in = if pending > 0 {
                state.pending_mtp_h.slice(0, rows0 * h * 4)
            } else {
                state.last_trunk_h
            };
            let h_out_all = sc.mtp_h_in.slice(0, rows0 * h * 4);
            nemochonk_mtp_forward_rows_impl(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                state,
                sc,
                None,
                rows0,
                h_in,
                h_out_all,
                base_mtp_pos,
                stream,
            )?;
            cur_slot = pending;
            sc.mtp_h_in.slice(pending * h * 4, h * 4)
        } else {
            backend.nemochonk_embed_from_dev_id_bf16(
                sc.emb_in,
                draft_emb_dev,
                sc.spec_d2h_buf.slice((d - 1) * 4, 4),
                1,
                h,
                draft_emb_vocab,
                stream,
            )?;
            let h_in = sc.mtp_h_in.slice(cur_slot * h * 4, h * 4);
            let next_slot = if cur_slot == 0 { 1 } else { 0 };
            let h_out_d = sc.mtp_h_in.slice(next_slot * h * 4, h * 4);
            nemochonk_mtp_forward_rows_impl(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                state,
                sc,
                None,
                1,
                h_in,
                h_out_d,
                base_mtp_pos + rows0 + (d - 1),
                stream,
            )?;
            cur_slot = next_slot;
            h_out_d
        };

        let out_id = sc.spec_d2h_buf.slice(d * 4, 4);
        draft_argmax_row(
            backend,
            weights,
            &draft_lm_head,
            sc,
            h_out,
            out_id,
            vocab,
            part_bytes,
            use_fused_lmhead,
            q4_cert,
            stream,
        )?;
    }

    // Populate `sc.emb_in[0..1+depth]` directly on GPU for the chained trunk verify pass!
    backend.vec_copy(sc.emb_in.slice(0, h * 4), sc.verify_emb0, h, stream)?;
    backend.nemochonk_embed_from_dev_id_bf16(
        sc.emb_in.slice(h * 4, depth * h * 4),
        draft_emb_dev,
        sc.spec_d2h_buf.slice(0, depth * 4),
        depth,
        h,
        draft_emb_vocab,
        stream,
    )?;

    state.mtp_pos = base_mtp_pos + rows0;
    Ok(())
}

/// Pure env resolver for `SMALLTIDE_MTP_DRAFT_Q4_SKIP_RESCORE`.
/// Skips exact BF16/FP8 `lmhead_*_rescore` on **MTP draft only** (routing straight through
/// `lmhead_q4_draft_argmax`, 2 kernels instead of 6, zero extra VRAM). Output tokens and NLL
/// remain 100% 0-ULP lossless because target trunk verify always runs exact `lmhead_q4_cert_rows`.
fn resolve_mtp_draft_q4_skip_rescore(
    skip_env: Option<&str>,
    draft_q4_env: Option<&str>,
    cert_draft_q4: bool,
    cert_draft_q4_cert: bool,
) -> bool {
    if let Some(v) = skip_env {
        return !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no");
    }
    if cert_draft_q4 {
        return true;
    }
    let _ = (draft_q4_env, cert_draft_q4_cert);
    false
}

/// Returns whether **MTP draft only** should skip `lmhead_*_rescore` and use `lmhead_q4_draft_argmax`
/// directly (`SMALLTIDE_MTP_DRAFT_Q4_SKIP_RESCORE`, default ON whenever `LmHeadQ4Cert` draft Q4_CERT
/// is active and `SMALLTIDE_MTP_DRAFT_Q4` was not explicitly set to `0`).
pub(crate) fn mtp_draft_q4_skip_rescore(cert_draft_q4: bool, cert_draft_q4_cert: bool) -> bool {
    static SKIP_ENV: OnceLock<Option<String>> = OnceLock::new();
    static DRAFT_Q4_ENV: OnceLock<Option<String>> = OnceLock::new();
    let skip = SKIP_ENV.get_or_init(|| std::env::var("SMALLTIDE_MTP_DRAFT_Q4_SKIP_RESCORE").ok());
    let dq4 = DRAFT_Q4_ENV.get_or_init(|| std::env::var("SMALLTIDE_MTP_DRAFT_Q4").ok());
    resolve_mtp_draft_q4_skip_rescore(
        skip.as_deref(),
        dq4.as_deref(),
        cert_draft_q4,
        cert_draft_q4_cert,
    )
}

#[allow(clippy::too_many_arguments)]
fn draft_argmax_row<B: ComputeBackend>(
    backend: &B,
    weights: &NemoChonkDenseWeights<B>,
    draft_lm_head: &NemoChonkLinearWeight,
    sc: &NemoChonkScratch<B>,
    h_out: DeviceBuf,
    out_id: DeviceBuf,
    vocab: usize,
    part_bytes: usize,
    use_fused_lmhead: bool,
    q4_cert: Option<&crate::weights::LmHeadQ4Cert<B>>,
    stream: Stream,
) -> Result<()> {
    if let Some(cert) = q4_cert.filter(|c| {
        mtp_draft_q4_skip_rescore(c.draft_q4_enabled, c.draft_q4_cert_enabled)
            && vocab <= c.n_rows
            && vocab % 16 == 0
    }) {
        backend.lmhead_q4_draft_argmax(
            out_id,
            h_out,
            cert.q4_w,
            cert.q4_meta,
            cert.best_lb_bits,
            1,
            vocab,
            cert.k_cols,
            stream,
        )?;
    } else if let Some((cert, q2_w, q2_meta, q2_buckets)) = q4_cert.and_then(|c| {
        if c.draft_q2_enabled && vocab <= c.q2_n_rows && vocab % 8 == 0 && c.k_cols % 512 == 0 {
            Some((c, c.q2_w?, c.q2_meta?, c.q2_buckets?))
        } else {
            None
        }
    }) {
        match *draft_lm_head {
            NemoChonkLinearWeight::Bf16 { w, k_cols, .. } => {
                backend.lmhead_q2_draft_argmax_bf16(
                    out_id, h_out, w, q2_w, q2_meta, cert.best_lb_bits, q2_buckets,
                    1, vocab, k_cols, stream,
                )?;
            }
            NemoChonkLinearWeight::Fp8 { w, scales, k_cols, .. } => {
                backend.lmhead_q2_draft_argmax_fp8(
                    out_id, h_out, w, scales, q2_w, q2_meta, cert.best_lb_bits, q2_buckets,
                    1, vocab, k_cols, stream,
                )?;
            }
            _ => {
                draft_lm_head.matmul_rows(backend, sc.logits, h_out, 1, stream)?;
                backend.argmax_rows_fast(out_id, sc.argmax_scratch, sc.logits, 1, vocab, stream)?;
            }
        }
    } else if let Some(cert) =
        q4_cert.filter(|c| c.draft_q4_cert_enabled && vocab <= c.n_rows && vocab % 16 == 0)
    {
        match *draft_lm_head {
            NemoChonkLinearWeight::Fp8 { w, scales, k_cols, .. } => {
                // Wave 11D-2: 0-ULP exact FP8 argmax on `draft_lm_head` via existing `LmHeadQ4Cert` (+0 B VRAM).
                backend.lmhead_q4_cert_rows(
                    sc.logits, h_out, w, scales, cert.q4_w, cert.q4_meta, cert.q4_row_norms,
                    cert.cand_ids, cert.cand_count, cert.best_lb_bits, 1, vocab, k_cols,
                    cert.max_cand, 0.0, stream,
                )?;
                cert.record_stats(1, stream);
                backend.argmax_rows_fast(out_id, sc.argmax_scratch, sc.logits, 1, vocab, stream)?;
            }
            NemoChonkLinearWeight::Bf16 { w, k_cols, .. } => {
                // Wave 12.2: 0-ULP exact BF16 argmax on `draft_lm_head` via existing `LmHeadQ4Cert` (+0 B VRAM).
                backend.lmhead_q4_cert_rows_bf16(
                    sc.logits, h_out, w, cert.q4_w, cert.q4_meta, cert.q4_row_norms,
                    cert.cand_ids, cert.cand_count, cert.best_lb_bits, 1, vocab, k_cols,
                    cert.max_cand, 0.0, stream,
                )?;
                cert.record_stats(1, stream);
                backend.argmax_rows_fast(out_id, sc.argmax_scratch, sc.logits, 1, vocab, stream)?;
            }
            _ => {
                draft_lm_head.matmul_rows(backend, sc.logits, h_out, 1, stream)?;
                backend.argmax_rows_fast(out_id, sc.argmax_scratch, sc.logits, 1, vocab, stream)?;
            }
        }
    } else if use_fused_lmhead && weights.precision == DensePrecision::Fp8 {
        if let NemoChonkLinearWeight::Fp8 {
            w,
            scales,
            k_cols,
            ..
        } = *draft_lm_head
        {
            let pv = sc.logits.slice(0, part_bytes);
            let pi = sc.logits.slice(part_bytes, part_bytes);
            let ov = sc.logits.slice(part_bytes * 2, 4);
            backend.qwen4_lmhead_argmax(
                out_id, ov, pv, pi, h_out, w, scales, 1, vocab, k_cols, 128, stream,
            )?;
        } else {
            draft_lm_head.matmul_rows(backend, sc.logits, h_out, 1, stream)?;
            backend.argmax_rows_fast(out_id, sc.argmax_scratch, sc.logits, 1, vocab, stream)?;
        }
    } else {
        draft_lm_head.matmul_rows(backend, sc.logits, h_out, 1, stream)?;
        backend.argmax_rows_fast(out_id, sc.argmax_scratch, sc.logits, 1, vocab, stream)?;
    }
    Ok(())
}

/// Zero-sync GPU 2-branch beam tree greedy MTP drafter (Wave 15B-2):
/// drafts Branch A `[A1..A_kA]` and Branch B `[B1..B_kB]` (`1 + k_a + k_b <= 8`) with **ZERO host syncs**,
/// populates `sc.emb_in[0..1 + k_a + k_b]` directly on GPU (`[anchor, A1..A_kA, B1..B_kB]`),
/// and writes `[A1..A_kA, B1..B_kB]` into `sc.spec_d2h_buf[0..(k_a + k_b) * 4]`.
///
/// - On `d = 0`, uses exact `draft_lm_head.matmul_rows` + `top2_row_f32` (never `Q4_CERT` with
///   `margin = 0.0`, which could prune the 2nd-best logit!).
/// - Branch A (`d = 1..k_a`) and Branch B (`d = 1..k_b`) reuse the exact existing single-row
///   `mtp_layers.0` path, with Branch B starting from saved `h_out_0` (slot `2`) and overwriting
///   scratch `mtp_kv[base_mtp_pos + rows0 ..]` (rewound cleanly after drafting!).
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_draft_tree_greedy_zero_sync<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    anchor: u32,
    k_a: usize,
    k_b: usize,
    use_fused_lmhead: bool,
    q4_cert: Option<&crate::weights::LmHeadQ4Cert<B>>,
    stream: Stream,
) -> Result<()> {
    assert!(
        k_a >= 2 && k_b >= 1 && 1 + k_a + k_b <= 8,
        "invalid tree shape k_a={k_a}, k_b={k_b} (need k_a>=2, k_b>=1, 1+k_a+k_b<=8)"
    );
    let (draft_emb_dev, _) = weights.draft_emb_dev.expect("zero-sync requires draft_emb_dev");
    let draft_emb_vocab = weights.draft_emb_vocab;
    let base_mtp_pos = state.mtp_pos;
    let pending = state.pending_mtp_tokens.len();
    let rows0 = pending + 1;
    let vocab = resolve_mtp_draft_vocab(cfg.vocab_size).min(draft_emb_vocab);
    let draft_lm_head = weights.lm_head.slice_first_rows(vocab);
    let h = cfg.hidden_size;
    let n_chunks = vocab.div_ceil(128);
    let part_bytes = n_chunks * 4;

    let mut toks0 = [0u32; NC_VERIFY_MAX_ROWS];
    toks0[..pending].copy_from_slice(&state.pending_mtp_tokens);
    toks0[pending] = anchor;
    state.pending_mtp_tokens.clear();

    // Single H2D upload for `[pending_mtp_tokens..., anchor]`; save `anchor`'s row for verify row 0.
    sc.wait_pinned_uploads()?;
    let emb0_bytes = rows0 * h * 4;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
        let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows0 * h);
        weights.embed_tokens_into_f32(&toks0[..rows0], dst);
    }
    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb0_bytes, stream)?;
    sc.mark_pinned_uploads(stream)?;
    backend.vec_copy(
        sc.verify_emb0,
        sc.emb_in.slice(pending * h * 4, h * 4),
        h,
        stream,
    )?;

    // d = 0: flush pending teacher-forced MTP KV + run anchor -> save `h_out_0` in slot 2.
    let h_in_0 = if pending > 0 {
        state.pending_mtp_h.slice(0, rows0 * h * 4)
    } else {
        state.last_trunk_h
    };
    let h_out_all = sc.mtp_h_in.slice(0, rows0 * h * 4);
    nemochonk_mtp_forward_rows_impl(
        backend,
        cfg,
        weights,
        mtp,
        pager,
        kv_pool,
        ik_pool,
        state,
        sc,
        None,
        rows0,
        h_in_0,
        h_out_all,
        base_mtp_pos,
        stream,
    )?;

    let h_out_0 = sc.mtp_h_in.slice(2 * h * 4, h * 4);
    if pending != 2 {
        backend.vec_copy(h_out_0, sc.mtp_h_in.slice(pending * h * 4, h * 4), h, stream)?;
    }

    // CRITICAL EXACT TOP-2 on d = 0: full exact matmul on `draft_lm_head` (NEVER margin=0.0 Q4_CERT!).
    draft_lm_head.matmul_rows(backend, sc.logits, h_out_0, 1, stream)?;
    backend.top2_row_f32(sc.argmax_ids.slice(0, 8), sc.logits, vocab, stream)?;
    // Scatter A1 -> spec_d2h_buf[0] and B1 -> spec_d2h_buf[k_a].
    backend.vec_copy_batch(
        &[
            (sc.spec_d2h_buf.slice(0, 4), sc.argmax_ids.slice(0, 4), 1),
            (sc.spec_d2h_buf.slice(k_a * 4, 4), sc.argmax_ids.slice(4, 4), 1),
        ],
        stream,
    )?;

    // Branch A: d = 1..k_a (ping-pong slots 0 <-> 1; slot 2 keeps `h_out_0` untouched!).
    let mut cur_slot = 2usize;
    for d in 1..k_a {
        backend.nemochonk_embed_from_dev_id_bf16(
            sc.emb_in,
            draft_emb_dev,
            sc.spec_d2h_buf.slice((d - 1) * 4, 4),
            1,
            h,
            draft_emb_vocab,
            stream,
        )?;
        let h_in = sc.mtp_h_in.slice(cur_slot * h * 4, h * 4);
        let next_slot = if cur_slot == 0 { 1 } else { 0 };
        let h_out_d = sc.mtp_h_in.slice(next_slot * h * 4, h * 4);
        nemochonk_mtp_forward_rows_impl(
            backend,
            cfg,
            weights,
            mtp,
            pager,
            kv_pool,
            ik_pool,
            state,
            sc,
            None,
            1,
            h_in,
            h_out_d,
            base_mtp_pos + rows0 + (d - 1),
            stream,
        )?;
        cur_slot = next_slot;
        draft_argmax_row(
            backend,
            weights,
            &draft_lm_head,
            sc,
            h_out_d,
            sc.spec_d2h_buf.slice(d * 4, 4),
            vocab,
            part_bytes,
            use_fused_lmhead,
            q4_cert,
            stream,
        )?;
    }

    // Branch B: d = 1..k_b (restarts from saved `h_out_0` in slot 2, reusing scratch mtp_kv[base+rows0..]).
    cur_slot = 2usize;
    for d in 1..k_b {
        backend.nemochonk_embed_from_dev_id_bf16(
            sc.emb_in,
            draft_emb_dev,
            sc.spec_d2h_buf.slice((k_a + d - 1) * 4, 4),
            1,
            h,
            draft_emb_vocab,
            stream,
        )?;
        let h_in = sc.mtp_h_in.slice(cur_slot * h * 4, h * 4);
        let next_slot = if cur_slot == 0 { 1 } else { 0 };
        let h_out_d = sc.mtp_h_in.slice(next_slot * h * 4, h * 4);
        nemochonk_mtp_forward_rows_impl(
            backend,
            cfg,
            weights,
            mtp,
            pager,
            kv_pool,
            ik_pool,
            state,
            sc,
            None,
            1,
            h_in,
            h_out_d,
            base_mtp_pos + rows0 + (d - 1),
            stream,
        )?;
        cur_slot = next_slot;
        draft_argmax_row(
            backend,
            weights,
            &draft_lm_head,
            sc,
            h_out_d,
            sc.spec_d2h_buf.slice((k_a + d) * 4, 4),
            vocab,
            part_bytes,
            use_fused_lmhead,
            q4_cert,
            stream,
        )?;
    }

    // Populate `sc.emb_in[0..1 + k_a + k_b]` directly on GPU: `[anchor, A1..A_kA, B1..B_kB]`.
    let n_draft = k_a + k_b;
    backend.vec_copy(sc.emb_in.slice(0, h * 4), sc.verify_emb0, h, stream)?;
    backend.nemochonk_embed_from_dev_id_bf16(
        sc.emb_in.slice(h * 4, n_draft * h * 4),
        draft_emb_dev,
        sc.spec_d2h_buf.slice(0, n_draft * 4),
        n_draft,
        h,
        draft_emb_vocab,
        stream,
    )?;

    state.mtp_pos = base_mtp_pos + rows0;
    Ok(())
}

/// Zero-sync GPU stochastic MTP drafter: enqueues all `depth` draft steps (with exact GPU
/// `finalize_scaled_probs_min_p` + `sample_from_probs`) AND populates `sc.emb_in[0..1+depth]`
/// for the immediately following trunk verify pass with **ZERO CPU-GPU syncs**!
/// Writes `draft_ids[0..depth]` at `sc.spec_d2h_buf[0..depth*4]` and `draft_q[0..depth]` at
/// `sc.spec_d2h_buf[32 + d * (1 + 2 * FILTER_CAP) * 4 ..]`.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_draft_sampled_zero_sync<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    anchor: u32,
    depth: usize,
    temperature: f32,
    top_p: f32,
    top_k: usize,
    min_p: f32,
    rng_state: &mut u64,
    stream: Stream,
) -> Result<()> {
    const FILTER_CAP: usize = 256;
    const Q_SLOT_BYTES: usize = (1 + 2 * FILTER_CAP) * 4;
    let depth = depth.clamp(1, NC_VERIFY_MAX_ROWS - 1);
    let (draft_emb_dev, _) = weights.draft_emb_dev.expect("zero-sync requires draft_emb_dev");
    let draft_emb_vocab = weights.draft_emb_vocab;
    let base_mtp_pos = state.mtp_pos;
    let pending = state.pending_mtp_tokens.len();
    let rows0 = pending + 1;
    let vocab = resolve_mtp_draft_vocab(cfg.vocab_size).min(draft_emb_vocab);
    let draft_lm_head = weights.lm_head.slice_first_rows(vocab);
    let h = cfg.hidden_size;
    let inv_t = 1.0 / temperature;
    let margin = (20.0 * temperature.max(0.05)).max(1.0);

    let mut toks0 = [0u32; NC_VERIFY_MAX_ROWS];
    toks0[..pending].copy_from_slice(&state.pending_mtp_tokens);
    toks0[pending] = anchor;
    state.pending_mtp_tokens.clear();

    sc.wait_pinned_uploads()?;
    let emb0_bytes = rows0 * h * 4;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
        let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows0 * h);
        weights.embed_tokens_into_f32(&toks0[..rows0], dst);
    }
    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb0_bytes, stream)?;
    sc.mark_pinned_uploads(stream)?;
    backend.vec_copy(
        sc.verify_emb0,
        sc.emb_in.slice(pending * h * 4, h * 4),
        h,
        stream,
    )?;

    let fbuf = sc.logits_filter_buf;
    let row_max = fbuf.slice(0, 4);
    let scratch = fbuf.slice(4, 32 * 4);
    let d2h_base = 33 * 4;
    let counts = fbuf.slice(d2h_base, 4);
    let out_idx = fbuf.slice(d2h_base + 4, FILTER_CAP * 4);
    let out_val = fbuf.slice(d2h_base + 4 + FILTER_CAP * 4, FILTER_CAP * 4);

    let mut cur_slot = pending;
    for d in 0..depth {
        let h_out = if d == 0 {
            let h_in = if pending > 0 {
                state.pending_mtp_h.slice(0, rows0 * h * 4)
            } else {
                state.last_trunk_h
            };
            let h_out_all = sc.mtp_h_in.slice(0, rows0 * h * 4);
            nemochonk_mtp_forward_rows_impl(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                state,
                sc,
                None,
                rows0,
                h_in,
                h_out_all,
                base_mtp_pos,
                stream,
            )?;
            cur_slot = pending;
            sc.mtp_h_in.slice(pending * h * 4, h * 4)
        } else {
            backend.nemochonk_embed_from_dev_id_bf16(
                sc.emb_in,
                draft_emb_dev,
                sc.spec_d2h_buf.slice((d - 1) * 4, 4),
                1,
                h,
                draft_emb_vocab,
                stream,
            )?;
            let h_in = sc.mtp_h_in.slice(cur_slot * h * 4, h * 4);
            let next_slot = if cur_slot == 0 { 1 } else { 0 };
            let h_out_d = sc.mtp_h_in.slice(next_slot * h * 4, h * 4);
            nemochonk_mtp_forward_rows_impl(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                state,
                sc,
                None,
                1,
                h_in,
                h_out_d,
                base_mtp_pos + rows0 + (d - 1),
                stream,
            )?;
            cur_slot = next_slot;
            h_out_d
        };

        draft_lm_head.matmul_rows(backend, sc.logits, h_out, 1, stream)?;
        backend.logits_filter_rows(
            out_idx,
            out_val,
            counts,
            row_max,
            scratch,
            sc.logits,
            1,
            vocab,
            margin,
            FILTER_CAP,
            stream,
        )?;
        let u_d = next_uniform_f32(rng_state);
        backend.nemochonk_sample_filtered_topp_minp(
            sc.spec_d2h_buf.slice(d * 4, 4),
            sc.spec_d2h_buf.slice(32 + d * Q_SLOT_BYTES, Q_SLOT_BYTES),
            counts,
            out_idx,
            out_val,
            sc.logits,
            vocab,
            FILTER_CAP,
            inv_t,
            top_p,
            top_k,
            min_p,
            u_d,
            stream,
        )?;
    }

    // Populate `sc.emb_in[0..1+depth]` directly on GPU for the chained trunk verify pass!
    backend.vec_copy(sc.emb_in.slice(0, h * 4), sc.verify_emb0, h, stream)?;
    backend.nemochonk_embed_from_dev_id_bf16(
        sc.emb_in.slice(h * 4, depth * h * 4),
        draft_emb_dev,
        sc.spec_d2h_buf.slice(0, depth * 4),
        depth,
        h,
        draft_emb_vocab,
        stream,
    )?;

    state.mtp_pos = base_mtp_pos + rows0;
    Ok(())
}

/// Maximum number of batched draft token IDs reserved at the start of `sc.spec_d2h_buf`
/// (`32 * 4 = 128` bytes; verify argmax predictions start immediately after at byte offset 128).
pub const NC_BATCH_DRAFT_IDS_WORDS: usize = 32;

/// Word index of `(draft step d, batch lane b)` inside `sc.spec_d2h_buf[0..NC_BATCH_DRAFT_IDS_WORDS*4]`.
#[inline]
pub const fn batch_draft_id_slot(d: usize, b_len: usize, b: usize) -> usize {
    d * b_len + b
}

/// Runs ONE shared batched forward pass of `mtp_layers.0` across multiple lanes with variable
/// per-lane row counts (`total_rows = sum(lane_rows) <= NC_BATCH_SPEC_MAX_ROWS`).
///
/// Precondition: `h_in_gpu` holds the concatenated `[total_rows, hidden]` input hidden states
/// matching `entries` in order, and `h_out_gpu` (`[total_rows, hidden]`) does NOT alias `sc.mtp_cat`.
/// Writes post-`mtp_norm` hidden states into `h_out_gpu[0..total_rows]` and updates each lane's
/// `mtp_pos` to `base_mtp_pos + lane_rows`.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_forward_batch<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    sc: &NemoChonkScratch<B>,
    entries: &[(usize, &[u32], usize)], // (lane_idx, tokens, base_mtp_pos)
    h_in_gpu: DeviceBuf,
    h_out_gpu: DeviceBuf,
    stream: Stream,
) -> Result<()> {
    nemochonk_mtp_forward_batch_impl(
        backend,
        cfg,
        weights,
        mtp,
        pager,
        kv_pool,
        ik_pool,
        lanes,
        sc,
        entries,
        h_in_gpu,
        h_out_gpu,
        false,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn nemochonk_mtp_forward_batch_impl<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    sc: &NemoChonkScratch<B>,
    entries: &[(usize, &[u32], usize)], // (lane_idx, tokens, base_mtp_pos)
    h_in_gpu: DeviceBuf,
    h_out_gpu: DeviceBuf,
    preloaded_emb: bool,
    stream: Stream,
) -> Result<()> {
    let total_rows: usize = entries.iter().map(|(_, toks, _)| toks.len()).sum();
    if total_rows == 0 {
        return Ok(());
    }
    assert!(
        total_rows <= NC_BATCH_SPEC_MAX_ROWS && total_rows <= sc.max_rows,
        "mtp_forward_batch total_rows ({total_rows}) > max ({NC_BATCH_SPEC_MAX_ROWS})"
    );
    let h = cfg.hidden_size;
    let kv_dsa = cfg.n_kv_heads * cfg.head_dim;
    let q_dsa = cfg.n_q_heads * cfg.head_dim;
    let iq_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
    let topk = cfg.mtp_dsa_topk;
    let ln_eps = cfg.mtp_dsa_norm_eps;
    let di = mtp.dsa_layer_idx;

    for &(lane_idx, toks, base_mtp_pos) in entries {
        let lr = toks.len();
        if lr > 0 {
            let need = (base_mtp_pos + lr).max(lanes[lane_idx].pos);
            lanes[lane_idx].ensure_pages(need, kv_pool, stream)?;
        }
    }

    // 1. Gather shifted token embeddings in Host RAM -> single async H2D into `sc.emb_in`
    //    (skipped when `preloaded_emb == true`, where `sc.emb_in` was already populated on GPU!).
    if !preloaded_emb {
        sc.wait_pinned_uploads()?;
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
            let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, total_rows * h);
            let mut row_off = 0usize;
            for &(lane_idx, toks, base_mtp_pos) in entries {
                let lr = toks.len();
                if lr == 0 {
                    continue;
                }
                let row_dst = &mut dst[row_off * h..(row_off + lr) * h];
                weights.embed_tokens_into_f32(toks, row_dst);
                lanes[lane_idx].overlay_image_rows(base_mtp_pos + 1, toks, h, row_dst);
                row_off += lr;
            }
        }
    }

    pager.wait_pending_adapt(stream)?;
    if !preloaded_emb {
        let emb_bytes = total_rows * h * 4;
        backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
        sc.mark_pinned_uploads(stream)?;
    }

    // 2. Shared batched `mtp_input_norm_cat -> mtp.linear -> pre-attention norms`.
    backend.nemochonk_mtp_input_norm_cat(
        sc.mtp_cat,
        sc.emb_in,
        h_in_gpu,
        mtp.norm_e_w,
        mtp.norm_h_w,
        total_rows,
        h,
        cfg.norm_eps,
        stream,
    )?;
    mtp.linear
        .matmul_rows(backend, sc.mtp_res, sc.mtp_cat, total_rows, stream)?;
    backend.rms_norm(
        sc.x_mix,
        sc.mtp_res,
        mtp.attn_norm_w,
        total_rows,
        h,
        cfg.norm_eps,
        stream,
    )?;
    backend.rms_norm(
        sc.x_sc,
        sc.mtp_res,
        mtp.shortcut_pre_norm_w,
        total_rows,
        h,
        cfg.norm_eps,
        stream,
    )?;

    // 3. Shared batched DSA projections + shortcut router projections (`gate`, `down_proj`).
    let mut projs: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::with_capacity(7);
    projs.push((&mtp.gate, sc.x_sc, sc.router_logits));
    projs.push((&mtp.down_proj, sc.x_sc, sc.moe_z_in));
    projs.push((&mtp.dsa.wq, sc.x_mix, sc.dsa_q));
    projs.push((&mtp.dsa.wk, sc.x_mix, sc.dsa_k));
    projs.push((&mtp.dsa.wv, sc.x_mix, sc.dsa_v));
    if let Some(ref idx) = mtp.dsa.indexer {
        projs.push((&idx.wk, sc.x_mix, sc.dsa_k_idx));
        projs.push((&idx.weights_proj, sc.x_mix, sc.dsa_w_idx));
    }
    matmul_multi_rows(backend, &projs, total_rows, stream)?;

    // 4. Per-lane DSA KV store / Lightning Indexer / Sparse MQA attention on disjoint row slices.
    if let Some(ref idx) = mtp.dsa.indexer {
        let any_long = entries
            .iter()
            .any(|&(_, toks, base_mtp_pos)| base_mtp_pos + toks.len() > topk);
        if any_long {
            backend.nemochonk_layernorm(
                sc.dsa_q_ln,
                sc.x_mix,
                idx.q_ln_w,
                idx.q_ln_b,
                total_rows,
                h,
                ln_eps,
                stream,
            )?;
            idx.wq_b
                .matmul_rows(backend, sc.dsa_q_idx, sc.dsa_q_ln, total_rows, stream)?;
        }
        let mut row_off = 0usize;
        for &(lane_idx, toks, base_mtp_pos) in entries {
            let lr = toks.len();
            if lr == 0 {
                continue;
            }
            let pt = lanes[lane_idx].page_table_gpu;
            dsa_kv_store_dispatch(
                backend,
                kv_pool,
                ik_pool,
                di,
                sc.dsa_k.slice(row_off * kv_dsa * 4, lr * kv_dsa * 4),
                sc.dsa_v.slice(row_off * kv_dsa * 4, lr * kv_dsa * 4),
                sc.dsa_k_idx
                    .slice(row_off * cfg.dsa_head_dim * 4, lr * cfg.dsa_head_dim * 4),
                idx.k_ln_w,
                idx.k_ln_b,
                pt,
                base_mtp_pos,
                lr,
                ln_eps,
                stream,
            )?;
            if base_mtp_pos + lr > topk {
                dsa_indexer_topk_dispatch(
                    backend,
                    ik_pool,
                    di,
                    sc.dsa_scores,
                    sc.dsa_topk.slice(row_off * topk * 4, lr * topk * 4),
                    sc.dsa_q_idx.slice(row_off * iq_dim * 4, lr * iq_dim * 4),
                    sc.dsa_w_idx
                        .slice(row_off * cfg.dsa_n_heads * 4, lr * cfg.dsa_n_heads * 4),
                    pt,
                    base_mtp_pos,
                    lr,
                    sc.score_stride,
                    topk,
                    stream,
                )?;
            }
            row_off += lr;
        }
    } else {
        backend.zero_f32(
            sc.dsa_k_idx,
            (total_rows * cfg.dsa_head_dim).max(cfg.dsa_head_dim),
            stream,
        )?;
        let dummy_ln = sc.dsa_k_idx.slice(0, cfg.dsa_head_dim * 4);
        let mut row_off = 0usize;
        for &(lane_idx, toks, base_mtp_pos) in entries {
            let lr = toks.len();
            if lr == 0 {
                continue;
            }
            dsa_kv_store_dispatch(
                backend,
                kv_pool,
                ik_pool,
                di,
                sc.dsa_k.slice(row_off * kv_dsa * 4, lr * kv_dsa * 4),
                sc.dsa_v.slice(row_off * kv_dsa * 4, lr * kv_dsa * 4),
                sc.dsa_k_idx
                    .slice(row_off * cfg.dsa_head_dim * 4, lr * cfg.dsa_head_dim * 4),
                dummy_ln,
                dummy_ln,
                lanes[lane_idx].page_table_gpu,
                base_mtp_pos,
                lr,
                ln_eps,
                stream,
            )?;
            row_off += lr;
        }
    }

    let use_idx = mtp.dsa.indexer.is_some();
    let mut row_off = 0usize;
    for &(lane_idx, toks, base_mtp_pos) in entries {
        let lr = toks.len();
        if lr == 0 {
            continue;
        }
        let use_sparse = use_idx && (base_mtp_pos + lr > topk);
        let n_keys = if use_sparse { topk } else { base_mtp_pos + lr };
        let num_splits = crate::forward::choose_dsa_splits(lr, n_keys, sc.max_splits);
        dsa_mqa_attn_dispatch(
            backend,
            kv_pool,
            di,
            sc.dsa_out.slice(row_off * q_dsa * 4, lr * q_dsa * 4),
            sc.dsa_part_o,
            sc.dsa_part_m,
            sc.dsa_part_l,
            sc.dsa_q.slice(row_off * q_dsa * 4, lr * q_dsa * 4),
            lanes[lane_idx].page_table_gpu,
            if use_sparse {
                Some(sc.dsa_topk.slice(row_off * topk * 4, lr * topk * 4))
            } else {
                None
            },
            cfg.n_q_heads,
            base_mtp_pos,
            lr,
            topk,
            num_splits,
            stream,
        )?;
        row_off += lr;
    }

    // 5. Shared batched `wo`, residual add, shared expert, routed MoE (layer 28), `up_proj`, `final_norm`.
    mtp.dsa
        .wo
        .matmul_rows(backend, sc.u_mix, sc.dsa_out, total_rows, stream)?;
    backend.vec_add(sc.mtp_res, sc.mtp_res, sc.u_mix, total_rows * h, stream)?;
    backend.rms_norm(
        sc.x_ffn,
        sc.mtp_res,
        mtp.ffn_norm_w,
        total_rows,
        h,
        cfg.norm_eps,
        stream,
    )?;
    if total_rows <= sparse_w2_max_rows() && mtp.shared_w2.is_neuron_major() {
        backend.zero_f32(sc.mtp_nz_meta, 1, stream)?;
        mtp.shared_w1.matmul_rows_clamped_relu2_idx(
            backend,
            sc.ffn_inter,
            sc.x_ffn,
            sc.mtp_nz_meta,
            None,
            Some(sc.u_ffn),
            h,
            total_rows,
            cfg.clamp_scale,
            stream,
        )?;
        mtp.shared_w2.matmul_rows_sparse(
            backend,
            sc.u_ffn,
            sc.ffn_inter,
            sc.mtp_nz_meta,
            total_rows,
            stream,
        )?;
    } else {
        mtp.shared_w1.matmul_rows_clamped_relu2(
            backend,
            sc.ffn_inter,
            sc.x_ffn,
            total_rows,
            cfg.clamp_scale,
            stream,
        )?;
        mtp.shared_w2
            .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, total_rows, stream)?;
    }
    finish_routed_moe_experts(
        backend,
        cfg,
        pager,
        sc,
        mtp.moe_layer_idx,
        mtp.routed_norm_w,
        Some(mtp.router_biases),
        total_rows,
        None,
        false,
        false,
        stream,
    )?;
    mtp.up_proj
        .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, total_rows, stream)?;

    backend.vec_add(sc.mtp_res, sc.mtp_res, sc.u_ffn, total_rows * h, stream)?;
    backend.vec_add(sc.mtp_res, sc.mtp_res, sc.u_routed, total_rows * h, stream)?;
    backend.rms_norm(
        h_out_gpu,
        sc.mtp_res,
        mtp.final_norm_w,
        total_rows,
        h,
        cfg.norm_eps,
        stream,
    )?;

    for &(lane_idx, toks, base_mtp_pos) in entries {
        lanes[lane_idx].mtp_pos = base_mtp_pos + toks.len();
    }
    Ok(())
}

/// Batched MTP drafter for `B = 2..=8` lanes with uniform draft depth `depth` (`1..=2`):
/// - Runs `d = 0..depth` shared batched passes of `mtp_layers.0` across all `B` lanes!
/// - Scores `draft_lm_head` ONLY on the `B` last-row hidden states (1 per lane).
/// - Uses fast `B * 4`-byte D2H argmax when every lane is greedy (`temp <= 1e-4`), or
///   `logits_filter_rows` (`<= 16 KiB` D2H) when any lane is stochastic.
/// - Rewinds each lane's `mtp_pos` to `base_mtp_pos[b] + rows0[b]` at the end of drafting.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_draft_batch<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    sc: &NemoChonkScratch<B>,
    batch: &[(usize, u32)], // (lane_idx, anchor_tok)
    depth: usize,
    temps: &[f32],
    top_ps: &[f32],
    top_ks: &[usize],
    min_ps: &[f32],
    rng_states: &mut [u64],
    q4_cert: Option<&crate::weights::LmHeadQ4Cert<B>>,
    stream: Stream,
) -> Result<(Vec<Vec<u32>>, Vec<Vec<Vec<(u32, f32)>>>)> {
    let b_len = batch.len();
    assert!(b_len >= 1 && b_len <= NC_BATCH_MAX_LANES);
    let depth = depth.clamp(1, NC_BATCH_VERIFY_LANE_ROWS - 1);
    let h = cfg.hidden_size;
    let vocab = resolve_mtp_draft_vocab(cfg.vocab_size);
    let draft_lm_head = weights.lm_head.slice_first_rows(vocab);

    let mut base_mtp_pos = [0usize; NC_BATCH_MAX_LANES];
    let mut rows0 = [0usize; NC_BATCH_MAX_LANES];
    let mut toks0 = [[0u32; NC_BATCH_VERIFY_LANE_ROWS]; NC_BATCH_MAX_LANES];
    let mut total_rows0 = 0usize;

    for (b, &(lane_idx, anchor)) in batch.iter().enumerate() {
        let st = &lanes[lane_idx];
        let pending = st.pending_mtp_tokens.len();
        assert!(
            pending < NC_BATCH_VERIFY_LANE_ROWS,
            "lane {lane_idx} pending_mtp_tokens ({pending}) must be flushed before batched MTP"
        );
        base_mtp_pos[b] = st.mtp_pos;
        rows0[b] = pending + 1;
        toks0[b][..pending].copy_from_slice(&st.pending_mtp_tokens);
        toks0[b][pending] = anchor;
        total_rows0 += rows0[b];
    }
    assert!(
        total_rows0 <= NC_BATCH_SPEC_MAX_ROWS,
        "batched MTP d=0 rows ({total_rows0}) exceed NC_BATCH_SPEC_MAX_ROWS ({NC_BATCH_SPEC_MAX_ROWS})"
    );

    let all_greedy = temps.iter().all(|&t| t <= 1e-4);
    let max_temp = temps.iter().copied().fold(0.0f32, f32::max);
    const FILTER_CAP: usize = 256;

    let mut drafts: Vec<Vec<u32>> = (0..b_len).map(|_| Vec::with_capacity(depth)).collect();
    let mut q_dists: Vec<Vec<Vec<(u32, f32)>>> =
        (0..b_len).map(|_| Vec::with_capacity(depth)).collect();
    let mut cur_toks = [0u32; NC_BATCH_MAX_LANES];
    let mut last_row_offs = [0usize; NC_BATCH_MAX_LANES];
    let mut raw_ids = [0u8; NC_BATCH_MAX_LANES * 4];
    let mut raw_filter = if all_greedy {
        Vec::new()
    } else {
        vec![0u8; (b_len + 2 * b_len * FILTER_CAP) * 4]
    };

    for d in 0..depth {
        let h_out_last = if d == 0 {
            // Stage all lanes' `h_in` rows into `sc.mtp_res[0..total_rows0]` (disjoint from `sc.mtp_cat` and `sc.mtp_h_in`).
            let mut h_copies = Vec::with_capacity(b_len);
            let mut off = 0usize;
            for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                let r = rows0[b];
                let src = if r > 1 {
                    lanes[lane_idx].pending_mtp_h.slice(0, r * h * 4)
                } else {
                    lanes[lane_idx].last_trunk_h
                };
                h_copies.push((sc.mtp_res.slice(off * h * 4, r * h * 4), src, r * h));
                last_row_offs[b] = off + r - 1;
                off += r;
            }
            backend.vec_copy_batch(&h_copies, stream)?;

            let mut entries: Vec<(usize, &[u32], usize)> = Vec::with_capacity(b_len);
            for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                entries.push((lane_idx, &toks0[b][..rows0[b]], base_mtp_pos[b]));
            }
            nemochonk_mtp_forward_batch(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                lanes,
                sc,
                &entries,
                sc.mtp_res.slice(0, total_rows0 * h * 4),
                sc.mtp_h_in.slice(0, total_rows0 * h * 4),
                stream,
            )?;
            for &(lane_idx, _) in batch {
                lanes[lane_idx].pending_mtp_tokens.clear();
            }

            if total_rows0 == b_len {
                sc.mtp_h_in.slice(0, b_len * h * 4)
            } else {
                let last_copies: Vec<(DeviceBuf, DeviceBuf, usize)> = (0..b_len)
                    .map(|b| {
                        (
                            sc.mtp_res.slice(b * h * 4, h * 4),
                            sc.mtp_h_in.slice(last_row_offs[b] * h * 4, h * 4),
                            h,
                        )
                    })
                    .collect();
                backend.vec_copy_batch(&last_copies, stream)?;
                sc.mtp_res.slice(0, b_len * h * 4)
            }
        } else {
            // Stage the previous step's `B` last-row hidden states into `sc.mtp_res[0..B]`.
            let h_copies: Vec<(DeviceBuf, DeviceBuf, usize)> = (0..b_len)
                .map(|b| {
                    (
                        sc.mtp_res.slice(b * h * 4, h * 4),
                        sc.mtp_h_in.slice(last_row_offs[b] * h * 4, h * 4),
                        h,
                    )
                })
                .collect();
            backend.vec_copy_batch(&h_copies, stream)?;

            let mut entries: Vec<(usize, &[u32], usize)> = Vec::with_capacity(b_len);
            for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                entries.push((
                    lane_idx,
                    std::slice::from_ref(&cur_toks[b]),
                    base_mtp_pos[b] + rows0[b] + (d - 1),
                ));
                last_row_offs[b] = b;
            }
            nemochonk_mtp_forward_batch(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                lanes,
                sc,
                &entries,
                sc.mtp_res.slice(0, b_len * h * 4),
                sc.mtp_h_in.slice(0, b_len * h * 4),
                stream,
            )?;
            sc.mtp_h_in.slice(0, b_len * h * 4)
        };

        if all_greedy {
            if let Some(cert) = q4_cert.filter(|c| {
                mtp_draft_q4_skip_rescore(c.draft_q4_enabled, c.draft_q4_cert_enabled)
                    && b_len <= 8
                    && vocab <= c.n_rows
                    && vocab % 16 == 0
            }) {
                backend.lmhead_q4_draft_argmax(
                    sc.argmax_ids,
                    h_out_last,
                    cert.q4_w,
                    cert.q4_meta,
                    cert.best_lb_bits,
                    b_len,
                    vocab,
                    cert.k_cols,
                    stream,
                )?;
            } else if let Some((cert, q2_w, q2_meta, q2_buckets)) = q4_cert.and_then(|c| {
                if c.draft_q2_enabled && b_len <= 8 && vocab <= c.q2_n_rows && vocab % 8 == 0 && c.k_cols % 512 == 0 {
                    Some((c, c.q2_w?, c.q2_meta?, c.q2_buckets?))
                } else {
                    None
                }
            }) {
                match draft_lm_head {
                    NemoChonkLinearWeight::Bf16 { w, k_cols, .. } => {
                        backend.lmhead_q2_draft_argmax_bf16(
                            sc.argmax_ids, h_out_last, w, q2_w, q2_meta, cert.best_lb_bits, q2_buckets,
                            b_len, vocab, k_cols, stream,
                        )?;
                    }
                    NemoChonkLinearWeight::Fp8 { w, scales, k_cols, .. } => {
                        backend.lmhead_q2_draft_argmax_fp8(
                            sc.argmax_ids, h_out_last, w, scales, q2_w, q2_meta, cert.best_lb_bits, q2_buckets,
                            b_len, vocab, k_cols, stream,
                        )?;
                    }
                    _ => {
                        draft_lm_head.matmul_rows(backend, sc.logits, h_out_last, b_len, stream)?;
                        backend.argmax_rows_fast(sc.argmax_ids, sc.argmax_scratch, sc.logits, b_len, vocab, stream)?;
                    }
                }
            } else if let Some(cert) = q4_cert
                .filter(|c| c.draft_q4_cert_enabled && b_len <= 8 && vocab <= c.n_rows && vocab % 16 == 0)
            {
                match draft_lm_head {
                    NemoChonkLinearWeight::Fp8 { w, scales, k_cols, .. } => {
                        // Wave 11D-2: 0-ULP exact FP8 argmax on batched greedy `draft_lm_head` (+0 B VRAM).
                        backend.lmhead_q4_cert_rows(
                            sc.logits, h_out_last, w, scales, cert.q4_w, cert.q4_meta,
                            cert.q4_row_norms, cert.cand_ids, cert.cand_count, cert.best_lb_bits,
                            b_len, vocab, k_cols, cert.max_cand, 0.0, stream,
                        )?;
                        cert.record_stats(b_len, stream);
                    }
                    NemoChonkLinearWeight::Bf16 { w, k_cols, .. } => {
                        // Wave 12.2: 0-ULP exact BF16 argmax on batched greedy `draft_lm_head` (+0 B VRAM).
                        backend.lmhead_q4_cert_rows_bf16(
                            sc.logits, h_out_last, w, cert.q4_w, cert.q4_meta,
                            cert.q4_row_norms, cert.cand_ids, cert.cand_count, cert.best_lb_bits,
                            b_len, vocab, k_cols, cert.max_cand, 0.0, stream,
                        )?;
                        cert.record_stats(b_len, stream);
                    }
                    _ => {
                        draft_lm_head.matmul_rows(backend, sc.logits, h_out_last, b_len, stream)?;
                    }
                }
                backend.argmax_rows_fast(
                    sc.argmax_ids,
                    sc.argmax_scratch,
                    sc.logits,
                    b_len,
                    vocab,
                    stream,
                )?;
            } else {
                draft_lm_head.matmul_rows(backend, sc.logits, h_out_last, b_len, stream)?;
                backend.argmax_rows_fast(
                    sc.argmax_ids,
                    sc.argmax_scratch,
                    sc.logits,
                    b_len,
                    vocab,
                    stream,
                )?;
            }
            backend.memcpy_d2h_sync(
                &mut raw_ids[..b_len * 4],
                sc.argmax_ids.slice(0, b_len * 4),
                0,
                stream,
            )?;
            for b in 0..b_len {
                let next_id =
                    u32::from_le_bytes(raw_ids[b * 4..(b + 1) * 4].try_into().unwrap());
                drafts[b].push(next_id);
                q_dists[b].push(vec![(next_id, 1.0f32)]);
                cur_toks[b] = next_id;
            }
        } else {
            draft_lm_head.matmul_rows(backend, sc.logits, h_out_last, b_len, stream)?;
            let fbuf = sc.logits_filter_buf;
            let row_max = fbuf.slice(0, b_len * 4);
            let scratch = fbuf.slice(b_len * 4, b_len * 32 * 4);
            let d2h_base = (b_len + b_len * 32) * 4;
            let counts = fbuf.slice(d2h_base, b_len * 4);
            let out_idx = fbuf.slice(d2h_base + b_len * 4, b_len * FILTER_CAP * 4);
            let out_val = fbuf.slice(
                d2h_base + b_len * 4 + b_len * FILTER_CAP * 4,
                b_len * FILTER_CAP * 4,
            );
            let margin = (20.0 * max_temp.max(0.05)).max(1.0);
            backend.logits_filter_rows(
                out_idx,
                out_val,
                counts,
                row_max,
                scratch,
                sc.logits,
                b_len,
                vocab,
                margin,
                FILTER_CAP,
                stream,
            )?;
            let d2h_len = raw_filter.len();
            backend.memcpy_d2h_sync(
                &mut raw_filter,
                fbuf.slice(d2h_base, d2h_len),
                0,
                stream,
            )?;
            let word =
                |w: usize| u32::from_le_bytes(raw_filter[w * 4..(w + 1) * 4].try_into().unwrap());
            let idx_base = b_len;
            let val_base = b_len + b_len * FILTER_CAP;
            for b in 0..b_len {
                let t = temps[b];
                let cnt = word(b) as usize;
                let q = if cnt > 0 && cnt <= FILTER_CAP {
                    if t <= 1e-4 {
                        let mut best_id = word(idx_base + b * FILTER_CAP);
                        let mut best_v = f32::from_bits(word(val_base + b * FILTER_CAP));
                        for j in 1..cnt {
                            let v = f32::from_bits(word(val_base + b * FILTER_CAP + j));
                            if v > best_v {
                                best_v = v;
                                best_id = word(idx_base + b * FILTER_CAP + j);
                            }
                        }
                        vec![(best_id, 1.0f32)]
                    } else {
                        let inv_t = 1.0 / t;
                        let mut cands = Vec::with_capacity(cnt);
                        for j in 0..cnt {
                            let id = word(idx_base + b * FILTER_CAP + j);
                            let v = f32::from_bits(word(val_base + b * FILTER_CAP + j));
                            cands.push((id, v * inv_t));
                        }
                        finalize_scaled_probs_min_p(cands, top_ps[b], top_ks[b], min_ps[b])
                    }
                } else {
                    let mut full = vec![0.0f32; vocab];
                    let dst_u8 = unsafe {
                        std::slice::from_raw_parts_mut(full.as_mut_ptr() as *mut u8, vocab * 4)
                    };
                    backend.memcpy_d2h_sync(
                        dst_u8,
                        sc.logits.slice(b * vocab * 4, vocab * 4),
                        0,
                        stream,
                    )?;
                    if t <= 1e-4 {
                        vec![(smalltide_tide::sampling::argmax_logits(&full), 1.0f32)]
                    } else {
                        smalltide_tide::sampling::truncated_target_probs_min_p(
                            &full, t, top_ps[b], top_ks[b], min_ps[b],
                        )
                    }
                };
                let next_id = if t <= 1e-4 {
                    q[0].0
                } else {
                    sample_from_probs(&q, &mut rng_states[b])
                };
                drafts[b].push(next_id);
                q_dists[b].push(q);
                cur_toks[b] = next_id;
            }
        }
    }

    // Rewind every lane's `mtp_pos` to `base_mtp_pos[b] + rows0[b]`, matching single-lane drafting.
    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
        lanes[lane_idx].mtp_pos = base_mtp_pos[b] + rows0[b];
    }
    Ok((drafts, q_dists))
}

/// Zero-sync GPU batched greedy MTP drafter (`B = 1..=8`, `depth = 1..=2`):
/// - Performs ONE single H2D upload of `[pending_mtp_tokens..., anchor]` across all `B` lanes.
/// - Runs ALL `depth` draft steps with ZERO `memcpy_d2h_sync`, ZERO per-depth H2D uploads, and
///   ZERO `cuStreamSynchronize` between depths (token IDs stay on GPU in `sc.spec_d2h_buf`!).
/// - Writes `draft_ids[d * b_len + b]` into `sc.spec_d2h_buf[0 .. depth * b_len * 4]`.
/// - Populates `sc.emb_in[0 .. b_len * (1 + depth)]` directly on GPU (using `sc.streams`, which is
///   untouched by `mtp_layers.0` and `lm_head`, to stage `[anchor, draft_0, ..., draft_{depth-1}]`
///   embeddings before transposing into verify row order in one `vec_copy_batch`), ready to chain
///   directly into `nemochonk_forward_verify_batch_preloaded_emb`!
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_mtp_draft_batch_greedy_zero_sync<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    mtp: &NemoChonkMtpWeights,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    sc: &NemoChonkScratch<B>,
    batch: &[(usize, u32)], // (lane_idx, anchor_tok)
    depth: usize,
    use_fused_lmhead: bool,
    q4_cert: Option<&crate::weights::LmHeadQ4Cert<B>>,
    stream: Stream,
) -> Result<()> {
    let b_len = batch.len();
    assert!(b_len >= 1 && b_len <= NC_BATCH_MAX_LANES);
    let depth = depth.clamp(1, NC_BATCH_VERIFY_LANE_ROWS - 1);
    let w_rows = 1 + depth;
    let total_verify_rows = b_len * w_rows;
    assert!(
        total_verify_rows <= NC_BATCH_SPEC_MAX_ROWS && total_verify_rows <= sc.max_rows,
        "batched zero-sync MTP verify rows ({total_verify_rows}) exceed max ({NC_BATCH_SPEC_MAX_ROWS})"
    );
    assert!(
        b_len * depth <= NC_BATCH_DRAFT_IDS_WORDS,
        "batched zero-sync MTP draft ids ({}) exceed NC_BATCH_DRAFT_IDS_WORDS ({NC_BATCH_DRAFT_IDS_WORDS})",
        b_len * depth
    );
    let (draft_emb_dev, _) = weights.draft_emb_dev.expect("zero-sync requires draft_emb_dev");
    let draft_emb_vocab = weights.draft_emb_vocab;
    let h = cfg.hidden_size;
    let vocab = resolve_mtp_draft_vocab(cfg.vocab_size);
    assert!(
        vocab <= draft_emb_vocab,
        "batched zero-sync MTP draft vocab ({vocab}) > draft_emb_vocab ({draft_emb_vocab})"
    );
    let draft_lm_head = weights.lm_head.slice_first_rows(vocab);
    let n_chunks = vocab.div_ceil(128);
    let part_bytes = b_len * n_chunks * 4;

    let mut base_mtp_pos = [0usize; NC_BATCH_MAX_LANES];
    let mut rows0 = [0usize; NC_BATCH_MAX_LANES];
    let mut toks0 = [[0u32; NC_BATCH_VERIFY_LANE_ROWS]; NC_BATCH_MAX_LANES];
    let mut anchor_offs = [0usize; NC_BATCH_MAX_LANES];
    let mut total_rows0 = 0usize;

    for (b, &(lane_idx, anchor)) in batch.iter().enumerate() {
        let st = &lanes[lane_idx];
        let pending = st.pending_mtp_tokens.len();
        assert!(
            pending < NC_BATCH_VERIFY_LANE_ROWS,
            "lane {lane_idx} pending_mtp_tokens ({pending}) must be flushed before batched MTP"
        );
        base_mtp_pos[b] = st.mtp_pos;
        rows0[b] = pending + 1;
        toks0[b][..pending].copy_from_slice(&st.pending_mtp_tokens);
        toks0[b][pending] = anchor;
        anchor_offs[b] = total_rows0 + pending;
        total_rows0 += rows0[b];
    }
    assert!(
        total_rows0 <= NC_BATCH_SPEC_MAX_ROWS,
        "batched zero-sync MTP d=0 rows ({total_rows0}) exceed NC_BATCH_SPEC_MAX_ROWS ({NC_BATCH_SPEC_MAX_ROWS})"
    );

    // 1. Single H2D upload for ALL lanes' `[pending_mtp_tokens..., anchor]`.
    sc.wait_pinned_uploads()?;
    let emb0_bytes = total_rows0 * h * 4;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
        let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, total_rows0 * h);
        let mut row_off = 0usize;
        for b in 0..b_len {
            let r = rows0[b];
            weights.embed_tokens_into_f32(&toks0[b][..r], &mut dst[row_off * h..(row_off + r) * h]);
            row_off += r;
        }
    }
    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb0_bytes, stream)?;
    sc.mark_pinned_uploads(stream)?;

    // Save all `b_len` anchor embeddings into `sc.streams[0..b_len]` (untouched by MTP/lm_head).
    let anchor_copies: Vec<(DeviceBuf, DeviceBuf, usize)> = (0..b_len)
        .map(|b| {
            (
                sc.streams.slice(b * h * 4, h * 4),
                sc.emb_in.slice(anchor_offs[b] * h * 4, h * 4),
                h,
            )
        })
        .collect();
    backend.vec_copy_batch(&anchor_copies, stream)?;

    let mut last_row_offs = anchor_offs;
    let dummy_tok = [0u32; 1];

    for d in 0..depth {
        let h_out_last = if d == 0 {
            let mut h_copies = Vec::with_capacity(b_len);
            let mut off = 0usize;
            for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                let r = rows0[b];
                let src = if r > 1 {
                    lanes[lane_idx].pending_mtp_h.slice(0, r * h * 4)
                } else {
                    lanes[lane_idx].last_trunk_h
                };
                h_copies.push((sc.mtp_res.slice(off * h * 4, r * h * 4), src, r * h));
                off += r;
            }
            backend.vec_copy_batch(&h_copies, stream)?;

            let mut entries: Vec<(usize, &[u32], usize)> = Vec::with_capacity(b_len);
            for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                entries.push((lane_idx, &toks0[b][..rows0[b]], base_mtp_pos[b]));
            }
            nemochonk_mtp_forward_batch_impl(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                lanes,
                sc,
                &entries,
                sc.mtp_res.slice(0, total_rows0 * h * 4),
                sc.mtp_h_in.slice(0, total_rows0 * h * 4),
                true,
                stream,
            )?;
            for &(lane_idx, _) in batch {
                lanes[lane_idx].pending_mtp_tokens.clear();
            }

            if total_rows0 == b_len {
                sc.mtp_h_in.slice(0, b_len * h * 4)
            } else {
                let last_copies: Vec<(DeviceBuf, DeviceBuf, usize)> = (0..b_len)
                    .map(|b| {
                        (
                            sc.mtp_res.slice(b * h * 4, h * 4),
                            sc.mtp_h_in.slice(last_row_offs[b] * h * 4, h * 4),
                            h,
                        )
                    })
                    .collect();
                backend.vec_copy_batch(&last_copies, stream)?;
                sc.mtp_res.slice(0, b_len * h * 4)
            }
        } else {
            // Embed previous step's `b_len` draft token IDs on GPU directly into `sc.emb_in[0..b_len]`.
            let prev_ids = sc.spec_d2h_buf.slice((d - 1) * b_len * 4, b_len * 4);
            backend.nemochonk_embed_from_dev_id_bf16(
                sc.emb_in.slice(0, b_len * h * 4),
                draft_emb_dev,
                prev_ids,
                b_len,
                h,
                draft_emb_vocab,
                stream,
            )?;
            // Save those `b_len` embeddings into `sc.streams[d*b_len..(d+1)*b_len]` for verify pass.
            backend.vec_copy(
                sc.streams.slice(d * b_len * h * 4, b_len * h * 4),
                sc.emb_in.slice(0, b_len * h * 4),
                b_len * h,
                stream,
            )?;

            // Stage previous step's `b_len` last-row hidden states into `sc.mtp_res[0..b_len]`.
            let h_copies: Vec<(DeviceBuf, DeviceBuf, usize)> = (0..b_len)
                .map(|b| {
                    (
                        sc.mtp_res.slice(b * h * 4, h * 4),
                        sc.mtp_h_in.slice(last_row_offs[b] * h * 4, h * 4),
                        h,
                    )
                })
                .collect();
            backend.vec_copy_batch(&h_copies, stream)?;

            let mut entries: Vec<(usize, &[u32], usize)> = Vec::with_capacity(b_len);
            for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                entries.push((
                    lane_idx,
                    &dummy_tok[..],
                    base_mtp_pos[b] + rows0[b] + (d - 1),
                ));
                last_row_offs[b] = b;
            }
            nemochonk_mtp_forward_batch_impl(
                backend,
                cfg,
                weights,
                mtp,
                pager,
                kv_pool,
                ik_pool,
                lanes,
                sc,
                &entries,
                sc.mtp_res.slice(0, b_len * h * 4),
                sc.mtp_h_in.slice(0, b_len * h * 4),
                true,
                stream,
            )?;
            sc.mtp_h_in.slice(0, b_len * h * 4)
        };

        let out_id = sc.spec_d2h_buf.slice(d * b_len * 4, b_len * 4);
        if let Some(cert) = q4_cert.filter(|c| {
            mtp_draft_q4_skip_rescore(c.draft_q4_enabled, c.draft_q4_cert_enabled)
                && b_len <= 8
                && vocab <= c.n_rows
                && vocab % 16 == 0
        }) {
            backend.lmhead_q4_draft_argmax(
                out_id,
                h_out_last,
                cert.q4_w,
                cert.q4_meta,
                cert.best_lb_bits,
                b_len,
                vocab,
                cert.k_cols,
                stream,
            )?;
        } else if let Some((cert, q2_w, q2_meta, q2_buckets)) = q4_cert.and_then(|c| {
            if c.draft_q2_enabled && b_len <= 8 && vocab <= c.q2_n_rows && vocab % 8 == 0 && c.k_cols % 512 == 0 {
                Some((c, c.q2_w?, c.q2_meta?, c.q2_buckets?))
            } else {
                None
            }
        }) {
            match draft_lm_head {
                NemoChonkLinearWeight::Bf16 { w, k_cols, .. } => {
                    backend.lmhead_q2_draft_argmax_bf16(
                        out_id, h_out_last, w, q2_w, q2_meta, cert.best_lb_bits, q2_buckets,
                        b_len, vocab, k_cols, stream,
                    )?;
                }
                NemoChonkLinearWeight::Fp8 { w, scales, k_cols, .. } => {
                    backend.lmhead_q2_draft_argmax_fp8(
                        out_id, h_out_last, w, scales, q2_w, q2_meta, cert.best_lb_bits, q2_buckets,
                        b_len, vocab, k_cols, stream,
                    )?;
                }
                _ => {
                    draft_lm_head.matmul_rows(backend, sc.logits, h_out_last, b_len, stream)?;
                    backend.argmax_rows_fast(out_id, sc.argmax_scratch, sc.logits, b_len, vocab, stream)?;
                }
            }
        } else if let Some(cert) =
            q4_cert.filter(|c| c.draft_q4_cert_enabled && b_len <= 8 && vocab <= c.n_rows && vocab % 16 == 0)
        {
            match draft_lm_head {
                NemoChonkLinearWeight::Fp8 { w, scales, k_cols, .. } => {
                    backend.lmhead_q4_cert_rows(
                        sc.logits, h_out_last, w, scales, cert.q4_w, cert.q4_meta,
                        cert.q4_row_norms, cert.cand_ids, cert.cand_count, cert.best_lb_bits,
                        b_len, vocab, k_cols, cert.max_cand, 0.0, stream,
                    )?;
                    cert.record_stats(b_len, stream);
                }
                NemoChonkLinearWeight::Bf16 { w, k_cols, .. } => {
                    backend.lmhead_q4_cert_rows_bf16(
                        sc.logits, h_out_last, w, cert.q4_w, cert.q4_meta,
                        cert.q4_row_norms, cert.cand_ids, cert.cand_count, cert.best_lb_bits,
                        b_len, vocab, k_cols, cert.max_cand, 0.0, stream,
                    )?;
                    cert.record_stats(b_len, stream);
                }
                _ => {
                    draft_lm_head.matmul_rows(backend, sc.logits, h_out_last, b_len, stream)?;
                }
            }
            backend.argmax_rows_fast(
                out_id,
                sc.argmax_scratch,
                sc.logits,
                b_len,
                vocab,
                stream,
            )?;
        } else if use_fused_lmhead && weights.precision == DensePrecision::Fp8 {
            if let NemoChonkLinearWeight::Fp8 {
                w,
                scales,
                k_cols,
                ..
            } = draft_lm_head
            {
                let pv = sc.logits.slice(0, part_bytes);
                let pi = sc.logits.slice(part_bytes, part_bytes);
                let ov = sc.logits.slice(part_bytes * 2, b_len * 4);
                backend.qwen4_lmhead_argmax(
                    out_id, ov, pv, pi, h_out_last, w, scales, b_len, vocab, k_cols, 128, stream,
                )?;
            } else {
                draft_lm_head.matmul_rows(backend, sc.logits, h_out_last, b_len, stream)?;
                backend.argmax_rows_fast(
                    out_id,
                    sc.argmax_scratch,
                    sc.logits,
                    b_len,
                    vocab,
                    stream,
                )?;
            }
        } else {
            draft_lm_head.matmul_rows(backend, sc.logits, h_out_last, b_len, stream)?;
            backend.argmax_rows_fast(
                out_id,
                sc.argmax_scratch,
                sc.logits,
                b_len,
                vocab,
                stream,
            )?;
        }
    }

    // Embed the final draft step's `b_len` token IDs into `sc.streams[depth*b_len..]`.
    backend.nemochonk_embed_from_dev_id_bf16(
        sc.streams.slice(depth * b_len * h * 4, b_len * h * 4),
        draft_emb_dev,
        sc.spec_d2h_buf.slice((depth - 1) * b_len * 4, b_len * 4),
        b_len,
        h,
        draft_emb_vocab,
        stream,
    )?;

    // Transpose `[r, b]` (`sc.streams`) -> `[b, r]` (`sc.emb_in[0..b_len*w_rows]`) in ONE launch
    // so `nemochonk_forward_verify_batch_preloaded_emb` can run immediately with zero H2D / sync!
    let mut emb_copies: Vec<(DeviceBuf, DeviceBuf, usize)> =
        Vec::with_capacity(total_verify_rows);
    for b in 0..b_len {
        for r in 0..w_rows {
            let src_row = r * b_len + b;
            let dst_row = b * w_rows + r;
            emb_copies.push((
                sc.emb_in.slice(dst_row * h * 4, h * 4),
                sc.streams.slice(src_row * h * 4, h * 4),
                h,
            ));
        }
    }
    backend.vec_copy_batch(&emb_copies, stream)?;

    // Rewind every lane's `mtp_pos` to `base_mtp_pos[b] + rows0[b]`, matching single-lane drafting.
    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
        lanes[lane_idx].mtp_pos = base_mtp_pos[b] + rows0[b];
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn invalid_cutoffs_keep_fixed_depth() {
        for value in ["", "off", "-0.1", "1.01", "NaN", "inf", "0"] {
            assert_eq!(parse_confidence(value), 0.0);
        }
        assert_eq!(parse_confidence(" 0.5 "), 0.5);
        assert_eq!(parse_confidence("1"), 1.0);
    }

    #[test]
    fn cutoff_only_limits_future_drafts() {
        let mut score = 1.0;
        let uncertain = [(2, 0.5), (1, 0.5)];
        assert!(continue_drafting(&mut score, &uncertain, 0.0));
        assert!(!continue_drafting(&mut score, &uncertain, 0.7));
        let mut score = 1.0;
        assert!(continue_drafting(&mut score, &uncertain, 0.5));
        assert!(!continue_drafting(&mut score, &uncertain, 0.5));
        let mut score = 1.0;
        assert!(continue_drafting(&mut score, &[(7, 1.0)], 1.0));
        assert!(continue_drafting(&mut score, &[(8, 1.0)], 1.0));
    }

    #[test]
    fn batch_draft_id_slots_stay_within_reserved_header() {
        for (b_len, depth) in [(1, 3), (2, 2), (4, 2), (8, 1)] {
            assert!(b_len * (1 + depth) <= NC_BATCH_SPEC_MAX_ROWS);
            let mut seen = vec![false; NC_BATCH_DRAFT_IDS_WORDS];
            for d in 0..depth {
                for b in 0..b_len {
                    let s = batch_draft_id_slot(d, b_len, b);
                    assert!(s < NC_BATCH_DRAFT_IDS_WORDS);
                    assert!(!seen[s]);
                    seen[s] = true;
                }
            }
        }
    }

    #[test]
    fn mtp_draft_q4_skip_rescore_env_semantics() {
        // Default OFF for exact Q4_CERT rescore unless cert_draft_q4=true or explicit opt-in.
        assert!(!resolve_mtp_draft_q4_skip_rescore(None, None, false, true));
        assert!(resolve_mtp_draft_q4_skip_rescore(None, None, true, false));
        // Respects Q4_CERT=0 when skip_env is unset.
        assert!(!resolve_mtp_draft_q4_skip_rescore(None, None, false, false));
        // Respects explicit SMALLTIDE_MTP_DRAFT_Q4=0 for A/B testing when skip_env is unset.
        assert!(!resolve_mtp_draft_q4_skip_rescore(None, Some("0"), false, true));
        assert!(!resolve_mtp_draft_q4_skip_rescore(None, Some("false"), false, true));
        // Explicit SMALLTIDE_MTP_DRAFT_Q4_SKIP_RESCORE wins over defaults / draft_q4_env.
        assert!(!resolve_mtp_draft_q4_skip_rescore(Some("0"), None, true, true));
        assert!(!resolve_mtp_draft_q4_skip_rescore(Some("off"), None, false, true));
        assert!(resolve_mtp_draft_q4_skip_rescore(Some("1"), Some("0"), false, false));
        assert!(resolve_mtp_draft_q4_skip_rescore(Some("true"), None, false, true));
    }


    #[test]
    fn wave5e_lmhead_q2_draft_argmax_exact_bf16_and_fp8() {
        use smalltide_backend_cuda::CudaBackend;
        use smalltide_core::{ComputeBackend, QueueKind};
        use std::sync::Arc;

        let backend = match CudaBackend::new(0) {
            Ok(b) => Arc::new(b),
            Err(e) => {
                eprintln!("skipping wave5e_lmhead_q2_draft_argmax_exact_bf16_and_fp8: {e}");
                return;
            }
        };
        let stream = backend.create_stream(QueueKind::Compute).unwrap();
        let n_rows = 65_536usize;
        let k_cols = 3072usize;
        let m_rows = 8usize;

        let mut rng = 0x5EED_CAFE_1234_5678u64;
        let mut next_s = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let f32_to_bf16 = |x: f32| -> u16 {
            let b = x.to_bits();
            (b.wrapping_add(0x7FFF + ((b >> 16) & 1)) >> 16) as u16
        };
        let bf16_to_f32 = |u: u16| -> f32 { f32::from_bits((u as u32) << 16) };

        let mut w_bf16 = vec![0u16; n_rows * k_cols];
        for v in &mut w_bf16 {
            *v = f32_to_bf16(next_s() * 0.08);
        }
        let mut x = vec![0.0f32; m_rows * k_cols];
        let mut expected = vec![0u32; m_rows];
        for r in 0..m_rows {
            let win = (r * 7919 + 137) % n_rows;
            expected[r] = win as u32;
            for k in 0..k_cols {
                let wk = bf16_to_f32(w_bf16[win * k_cols + k]);
                x[r * k_cols + k] = wk * 1.8 + next_s() * 0.06;
            }
        }
        let w_bytes: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

        let d_w = backend.alloc_device(w_bytes.len()).unwrap();
        let d_x = backend.alloc_device(x_bytes.len()).unwrap();
        let d_q2_w = backend.alloc_device(n_rows * (k_cols / 4)).unwrap();
        let d_q2_meta = backend.alloc_device(n_rows * (k_cols / 64) * 4).unwrap();
        let d_best_lb = backend.alloc_device(256 + m_rows * 64 * 16 + m_rows * 8192 * 2).unwrap();
        let d_buckets = backend.alloc_device(528 * 8).unwrap();
        let d_out = backend.alloc_device(m_rows * 4).unwrap();

        let p_w = backend.alloc_pinned(w_bytes.len()).unwrap();
        let p_x = backend.alloc_pinned(x_bytes.len()).unwrap();
        unsafe {
            backend.pinned_as_mut_slice(p_w).unwrap().copy_from_slice(&w_bytes);
            backend.pinned_as_mut_slice(p_x).unwrap().copy_from_slice(&x_bytes);
        }
        backend.memcpy_h2d_async(d_w, 0, p_w, 0, w_bytes.len(), stream).unwrap();
        backend.memcpy_h2d_async(d_x, 0, p_x, 0, x_bytes.len(), stream).unwrap();
        backend.lmhead_q2_draft_pack_bf16(d_q2_w, d_q2_meta, d_w, n_rows, k_cols, stream).unwrap();

        // Run 16 back-to-back calls to catch ANY L1 stale-read race on best_pair / done_cnt!
        let mut out_raw = vec![0u8; m_rows * 4];
        for iter in 0..16 {
            backend.lmhead_q2_draft_argmax_bf16(
                d_out, d_x, d_w, d_q2_w, d_q2_meta, d_best_lb, d_buckets,
                m_rows, n_rows, k_cols, stream,
            ).unwrap();
            backend.memcpy_d2h_sync(&mut out_raw, d_out, 0, stream).unwrap();
            for r in 0..m_rows {
                let got = u32::from_le_bytes(out_raw[r * 4..(r + 1) * 4].try_into().unwrap());
                assert_eq!(got, expected[r], "BF16 Q2 draft mismatch at iter={iter} row={r}");
            }
        }
        // Also test rows=1 back-to-back
        for iter in 0..16 {
            let r = iter % m_rows;
            backend.lmhead_q2_draft_argmax_bf16(
                d_out, d_x.slice(r * k_cols * 4, k_cols * 4), d_w, d_q2_w, d_q2_meta, d_best_lb, d_buckets,
                1, n_rows, k_cols, stream,
            ).unwrap();
            backend.memcpy_d2h_sync(&mut out_raw[..4], d_out.slice(0, 4), 0, stream).unwrap();
            let got = u32::from_le_bytes(out_raw[..4].try_into().unwrap());
            assert_eq!(got, expected[r], "BF16 Q2 draft r=1 mismatch at iter={iter} row={r}");
        }

        // Now test FP8 path (quantize w_bf16 -> FP8 E4M3 + row_scales on GPU via f32/bf16 or simple exact FP8!)
        let d_w_fp8 = backend.alloc_device(n_rows * k_cols).unwrap();
        let d_w_sc = backend.alloc_device(n_rows * 4).unwrap();
        // Pack exact E4M3 values (0x38 = +1.0, 0xB8 = -1.0, 0x30 = +0.5, 0xB0 = -0.5)
        let mut w_fp8 = vec![0u8; n_rows * k_cols];
        let mut w_sc = vec![0.0f32; n_rows];
        for row in 0..n_rows {
            w_sc[row] = 0.04 + (row % 7) as f32 * 0.01;
            for k in 0..k_cols {
                let s = next_s();
                w_fp8[row * k_cols + k] = if s > 0.5 { 0x38 } else if s > 0.0 { 0x30 } else if s > -0.5 { 0xB0 } else { 0xB8 };
            }
        }
        let dec_fp8 = |b: u8| -> f32 {
            match b { 0x38 => 1.0, 0x30 => 0.5, 0xB0 => -0.5, 0xB8 => -1.0, _ => 0.0 }
        };
        for r in 0..m_rows {
            let win = (r * 6551 + 29) % n_rows;
            expected[r] = win as u32;
            for k in 0..k_cols {
                let wk = dec_fp8(w_fp8[win * k_cols + k]) * w_sc[win];
                x[r * k_cols + k] = wk * 2.0 + next_s() * 0.04;
            }
        }
        let x2_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();
        let sc_bytes: Vec<u8> = w_sc.iter().flat_map(|v| v.to_le_bytes()).collect();
        let p_w8 = backend.alloc_pinned(w_fp8.len()).unwrap();
        let p_sc = backend.alloc_pinned(sc_bytes.len()).unwrap();
        unsafe {
            backend.pinned_as_mut_slice(p_w8).unwrap().copy_from_slice(&w_fp8);
            backend.pinned_as_mut_slice(p_sc).unwrap().copy_from_slice(&sc_bytes);
            backend.pinned_as_mut_slice(p_x).unwrap().copy_from_slice(&x2_bytes);
        }
        backend.memcpy_h2d_async(d_w_fp8, 0, p_w8, 0, w_fp8.len(), stream).unwrap();
        backend.memcpy_h2d_async(d_w_sc, 0, p_sc, 0, sc_bytes.len(), stream).unwrap();
        backend.memcpy_h2d_async(d_x, 0, p_x, 0, x2_bytes.len(), stream).unwrap();
        backend.lmhead_q2_draft_pack_fp8(d_q2_w, d_q2_meta, d_w_fp8, d_w_sc, n_rows, k_cols, stream).unwrap();
        for iter in 0..16 {
            backend.lmhead_q2_draft_argmax_fp8(
                d_out, d_x, d_w_fp8, d_w_sc, d_q2_w, d_q2_meta, d_best_lb, d_buckets,
                m_rows, n_rows, k_cols, stream,
            ).unwrap();
            backend.memcpy_d2h_sync(&mut out_raw, d_out, 0, stream).unwrap();
            for r in 0..m_rows {
                let got = u32::from_le_bytes(out_raw[r * 4..(r + 1) * 4].try_into().unwrap());
                assert_eq!(got, expected[r], "FP8 Q2 draft mismatch at iter={iter} row={r}");
            }
        }
        for b in [d_w, d_x, d_q2_w, d_q2_meta, d_best_lb, d_buckets, d_out, d_w_fp8, d_w_sc] {
            let _ = backend.free_device(b);
        }
        for p in [p_w, p_x, p_w8, p_sc] { let _ = backend.free_pinned(p); }
        let _ = backend.destroy_stream(stream);
    }

    #[test]
    fn wave16c_lmhead_q4_draft_argmax_vs_bf16_exact() {
        use smalltide_backend_cuda::CudaBackend;
        use smalltide_core::{ComputeBackend, QueueKind};
        use std::sync::Arc;

        let backend = match CudaBackend::new(0) {
            Ok(b) => Arc::new(b),
            Err(e) => {
                eprintln!("skipping wave16c_lmhead_q4_draft_argmax_vs_bf16_exact: {e}");
                return;
            }
        };
        if !backend.supports_lmhead_q4_cert_bf16() {
            eprintln!("skipping wave16c_lmhead_q4_draft_argmax_vs_bf16_exact: no bf16 q4_cert");
            return;
        }
        let stream = backend.create_stream(QueueKind::Compute).unwrap();
        let n_rows = 65_536usize;
        let draft_vocab = 32_768usize;
        let k_cols = 256usize;
        let m_rows = 16usize;
        let max_cand = 2048usize;

        let f32_to_bf16_bits = |v: f32| -> u16 { (v.to_bits() >> 16) as u16 };
        let bf16_to_f32 = |b: u16| -> f32 { f32::from_bits((b as u32) << 16) };

        // Deterministic pseudo-random BF16 weight matrix + peaked hidden vectors (mimicking real LM head).
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_s = || -> f32 {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            ((rng >> 40) as f32 / ((1u32 << 24) as f32)) * 2.0 - 1.0
        };
        let mut w_bf16 = vec![0u16; n_rows * k_cols];
        for v in &mut w_bf16 {
            *v = f32_to_bf16_bits(next_s() * 0.08);
        }
        // Give each test row a distinct true winner token inside `0..draft_vocab` with realistic margin.
        let mut x = vec![0.0f32; m_rows * k_cols];
        for r in 0..m_rows {
            let win_tok = (r * 1973 + 41) % draft_vocab;
            for k in 0..k_cols {
                let wk = bf16_to_f32(w_bf16[win_tok * k_cols + k]);
                x[r * k_cols + k] = wk * 2.5 + next_s() * 0.05;
            }
        }

        let w_bytes: Vec<u8> = w_bf16.iter().flat_map(|v| v.to_le_bytes()).collect();
        let x_bytes: Vec<u8> = x.iter().flat_map(|v| v.to_le_bytes()).collect();

        let d_w = backend.alloc_device(w_bytes.len()).unwrap();
        let d_x = backend.alloc_device(x_bytes.len()).unwrap();
        let d_q4_w = backend.alloc_device(n_rows * (k_cols / 2)).unwrap();
        let d_q4_meta = backend.alloc_device(n_rows * (k_cols / 64) * 4).unwrap();
        let d_q4_norms = backend.alloc_device(n_rows * 8).unwrap();
        let d_cand_ids = backend.alloc_device(m_rows * max_cand * 4).unwrap();
        let d_cand_cnt = backend.alloc_device(m_rows * 4).unwrap();
        let d_best_lb = backend
            .alloc_device(256 + m_rows * 64 * 16 + m_rows * 8192 * 2)
            .unwrap();
        let d_logits = backend.alloc_device(m_rows * n_rows * 4).unwrap();
        let d_out_ids = backend.alloc_device(m_rows * 4).unwrap();

        let p_w = backend.alloc_pinned(w_bytes.len()).unwrap();
        let p_x = backend.alloc_pinned(x_bytes.len()).unwrap();
        unsafe {
            backend.pinned_as_mut_slice(p_w).unwrap().copy_from_slice(&w_bytes);
            backend.pinned_as_mut_slice(p_x).unwrap().copy_from_slice(&x_bytes);
        }
        backend.memcpy_h2d_async(d_w, 0, p_w, 0, w_bytes.len(), stream).unwrap();
        backend.memcpy_h2d_async(d_x, 0, p_x, 0, x_bytes.len(), stream).unwrap();
        backend
            .lmhead_q4_cert_pack_bf16(d_q4_w, d_q4_meta, d_q4_norms, d_w, n_rows, k_cols, stream)
            .unwrap();

        // 1. Verify Q4_CERT BF16 target verify is 100% 0-ULP exact on full vocab.
        backend
            .lmhead_q4_cert_rows_bf16(
                d_logits,
                d_x,
                d_w,
                d_q4_w,
                d_q4_meta,
                d_q4_norms,
                d_cand_ids,
                d_cand_cnt,
                d_best_lb,
                m_rows,
                n_rows,
                k_cols,
                max_cand,
                0.0,
                stream,
            )
            .unwrap();
        let mut logits_raw = vec![0u8; m_rows * n_rows * 4];
        backend.memcpy_d2h_sync(&mut logits_raw, d_logits, 0, stream).unwrap();

        let mut exact_draft_ids = vec![0u32; m_rows];
        for r in 0..m_rows {
            let mut best_v = 0usize;
            let mut best_z = f32::NEG_INFINITY;
            for v in 0..draft_vocab {
                let z = f32::from_le_bytes(
                    logits_raw[(r * n_rows + v) * 4..(r * n_rows + v + 1) * 4]
                        .try_into()
                        .unwrap(),
                );
                if z > best_z {
                    best_z = z;
                    best_v = v;
                }
            }
            // CPU exact BF16 dot-product check for the winning token.
            let mut cpu_ref = 0.0f32;
            for k in 0..k_cols {
                cpu_ref += bf16_to_f32(w_bf16[best_v * k_cols + k]) * x[r * k_cols + k];
            }
            assert!(
                (best_z - cpu_ref).abs() < 1e-4,
                "BF16 q4_cert mismatch on row {r} v={best_v}: gpu={best_z} cpu={cpu_ref}"
            );
            exact_draft_ids[r] = best_v as u32;
        }

        // 2. Verify `lmhead_q4_draft_argmax` top-1 agreement vs exact BF16 across `rows=1` calls.
        let mut agree = 0usize;
        for r in 0..m_rows {
            backend
                .lmhead_q4_draft_argmax(
                    d_out_ids.slice(r * 4, 4),
                    d_x.slice(r * k_cols * 4, k_cols * 4),
                    d_q4_w,
                    d_q4_meta,
                    d_best_lb,
                    1,
                    draft_vocab,
                    k_cols,
                    stream,
                )
                .unwrap();
        }
        let mut q4_raw = vec![0u8; m_rows * 4];
        backend.memcpy_d2h_sync(&mut q4_raw, d_out_ids, 0, stream).unwrap();
        for r in 0..m_rows {
            let q4_id = u32::from_le_bytes(q4_raw[r * 4..(r + 1) * 4].try_into().unwrap());
            if q4_id == exact_draft_ids[r] {
                agree += 1;
            }
        }
        let pct = 100.0 * agree as f64 / m_rows as f64;
        eprintln!(
            "[wave16c-q4-draft] agree={agree}/{m_rows} ({pct:.1}%) | target q4_cert BF16 verify=16/16 exact"
        );
        assert_eq!(agree, m_rows, "expected Q4 draft top-1 agreement on synthetic peaked rows");

        // 3. Also verify batched `lmhead_q4_draft_argmax` (`rows=8`) matches exact BF16 top-1.
        backend
            .lmhead_q4_draft_argmax(
                d_out_ids,
                d_x,
                d_q4_w,
                d_q4_meta,
                d_best_lb,
                8,
                draft_vocab,
                k_cols,
                stream,
            )
            .unwrap();
        let mut q4_b8_raw = [0u8; 8 * 4];
        backend
            .memcpy_d2h_sync(&mut q4_b8_raw, d_out_ids.slice(0, 8 * 4), 0, stream)
            .unwrap();
        let mut b8_agree = 0usize;
        for r in 0..8 {
            let q4_id = u32::from_le_bytes(q4_b8_raw[r * 4..(r + 1) * 4].try_into().unwrap());
            if q4_id == exact_draft_ids[r] {
                b8_agree += 1;
            }
        }
        assert_eq!(b8_agree, 8, "expected batched rows=8 Q4 draft top-1 agreement");

        let _ = backend.free_device(d_w);
        let _ = backend.free_device(d_x);
        let _ = backend.free_device(d_q4_w);
        let _ = backend.free_device(d_q4_meta);
        let _ = backend.free_device(d_q4_norms);
        let _ = backend.free_device(d_cand_ids);
        let _ = backend.free_device(d_cand_cnt);
        let _ = backend.free_device(d_best_lb);
        let _ = backend.free_device(d_logits);
        let _ = backend.free_device(d_out_ids);
        let _ = backend.free_pinned(p_w);
        let _ = backend.free_pinned(p_x);
    }
}
