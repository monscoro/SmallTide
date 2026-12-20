//! Built-in 1-Layer Multi-Token Prediction (`mtp_layers.0`, `depth = 1..3`) drafter &
//! teacher-forced KV synchronizer for Mistral 5 Nano (`NemoChonk`).
//!
//! Shares:
//! - `TideExpertPager` at `moe_layer_idx = 28` (`512` MXFP4 routed experts, `top_k = 10`),
//! - `Fp8KvPool` + `NemoChonkIkPool` at `dsa_layer_idx = 8` (64-token paged KV + FP16 DSA keys!),
//! - Host-RAM `tok_embeddings` (`0` VRAM) and GPU `output.weight` (`lm_head`, with fused
//!   `qwen4_lmhead_argmax` for greedy or `logits_filter_rows` for stochastic `q_dists`!).

use crate::config::{NemoChonkConfig, NemoChonkDsaSharing};
use crate::forward::{finish_routed_moe_experts, run_dsa_mqa_single_inner};
use crate::state::{NemoChonkIkPool, NemoChonkScratch, NemoChonkSeqState, NC_VERIFY_MAX_ROWS};
use crate::weights::{matmul_multi_rows, DensePrecision, NemoChonkDenseWeights, NemoChonkLinearWeight, NemoChonkMtpWeights};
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
/// `32768`, clamped to `1024..=full_vocab`; `0` means the full vocab).
///
/// Tekken orders ids by BPE frequency after the special tokens, so the head of the vocab covers
/// nearly every draft. Lossless: the trunk always verifies against the full `lm_head`, so a
/// restricted draft can only lower acceptance, never change the output distribution.
pub(crate) fn resolve_mtp_draft_vocab(full_vocab: usize) -> usize {
    static DRAFT_VOCAB: OnceLock<usize> = OnceLock::new();
    let requested = *DRAFT_VOCAB.get_or_init(|| {
        std::env::var("SMALLTIDE_MTP_DRAFT_VOCAB")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(32768)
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
    if rows <= 8 && mtp.shared_w2.is_neuron_major() {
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
        backend.nemochonk_dsa_kv_store(
            kv_pool.k_cache[mtp.dsa_layer_idx],
            kv_pool.k_scales[mtp.dsa_layer_idx],
            kv_pool.v_cache[mtp.dsa_layer_idx],
            kv_pool.v_scales[mtp.dsa_layer_idx],
            ik_pool.ik_cache[mtp.dsa_layer_idx],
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
        backend.nemochonk_dsa_kv_store(
            kv_pool.k_cache[mtp.dsa_layer_idx],
            kv_pool.k_scales[mtp.dsa_layer_idx],
            kv_pool.v_cache[mtp.dsa_layer_idx],
            kv_pool.v_scales[mtp.dsa_layer_idx],
            ik_pool.ik_cache[mtp.dsa_layer_idx],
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
        if use_fused_lmhead && weights.precision == DensePrecision::Fp8 {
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
}
