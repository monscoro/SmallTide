//! Trunk forward pass (single-token decode, MTP speculative verify + 0.04 ms rollback, chunked
//! prefill, and true `c=2..8` multi-lane batched decode) for Mistral 5 Nano (`NemoChonk`).
//!
//! Exploits `shortcut_moe_pos1 = true` + 768-dim Latent MoE:
//! - On every Shortcut MoE block, `shortcut_moe_reader + pre_norm` is fused with `attention_norm` in
//!   ONE `nemochonk_wide_read_dual_rmsnorm` launch, and `gate + down_proj -> router_topk10` runs
//!   **before** the GDP / DSA-MQA mixer!
//! - Mapped Doorbell (`rows <= 8`, `nvme_cold == 0`): publishes `3 KiB` (`768`-dim) cache-miss latent
//!   vectors to the AVX-512/AVX2 CPU thread pool before the mixer so CPU rescues execute in parallel
//!   with the entire GDP/DSA mixer + `shared_experts` + VRAM-hit MXFP4 MoE (`0` host syncs!).
//! - 3-Tier Streaming (`nvme_cold > 0`, 32 GB GPU + limited DRAM): records `route_ready_event` before
//!   the mixer, queues the entire mixer + `shared_experts` + Pass-1 VRAM-hit MoE on `compute_stream`,
//!   and concurrently runs Tier-1 RAM / Tier-2 NVMe Direct-IO rescues on `copy_stream`!

use crate::config::{NemoChonkConfig, NemoChonkDsaSharing};
use crate::state::{
    NemoChonkIkPool, NemoChonkScratch, NemoChonkSeqState, NC_VERIFY_MAX_ROWS,
};
use crate::weights::{
    matmul_multi_rows, NemoChonkDenseWeights, NemoChonkDsaWeights, NemoChonkFfnWeights,
    NemoChonkGdpWeights, NemoChonkLinearWeight, NemoChonkMixerWeights,
};
use smalltide_core::backend::MoeDispatchParams;
use smalltide_core::{ComputeBackend, DeviceBuf, Result, Stream};
use smalltide_tide::fp8_kv_pool::Fp8KvPool;
use smalltide_tide::moe_pager::{StagedRescues, TideExpertPager};

#[inline]
pub fn choose_dsa_splits(rows: usize, n_keys: usize, max_splits: usize) -> usize {
    if rows > 8 {
        return 1;
    }
    let n_tiles = n_keys.div_ceil(32).max(1);
    if rows <= 2 {
        (n_tiles / 2).clamp(1, max_splits)
    } else {
        (n_tiles / 4).clamp(1, (max_splits / 2).max(1))
    }
}

pub fn download_u32<B: ComputeBackend>(
    backend: &B,
    src: DeviceBuf,
    pinned: smalltide_core::PinnedBuf,
    n_u32: usize,
    stream: Stream,
) -> Result<Vec<u32>> {
    let nbytes = n_u32 * 4;
    backend.memcpy_d2h_async(pinned, 0, src, 0, nbytes, stream)?;
    backend.sync_stream(stream)?;
    let mut out = vec![0u32; n_u32];
    unsafe {
        let sl = backend.pinned_as_mut_slice(pinned)?;
        std::ptr::copy_nonoverlapping(sl.as_ptr(), out.as_mut_ptr() as *mut u8, nbytes);
    }
    Ok(out)
}

/// Runs the DSA Lightning Indexer (`pos0 + rows > topk`) in sub-batches of `sc.indexer_max_rows`
/// so `sc.dsa_scores` never exceeds `8..32 MiB` even at `131,072` context!
#[allow(clippy::too_many_arguments)]
pub fn run_dsa_indexer_subbatched<B: ComputeBackend>(
    backend: &B,
    sc: &NemoChonkScratch<B>,
    ik_cache: DeviceBuf,
    page_table: DeviceBuf,
    pos0: usize,
    rows: usize,
    iq_dim: usize,
    n_idx_heads: usize,
    topk: usize,
    stream: Stream,
) -> Result<()> {
    if rows == 0 || topk == 0 || pos0 + rows <= topk {
        return Ok(());
    }
    // Dynamically pack `active_stride = ceil64(pos0 + rows)` into the already-allocated `sc.dsa_scores`
    // buffer (+0 B VRAM), turning 32 tiny 64-row launches into 1 full-GPU launch during 8K..32K prefill!
    let active_stride = (pos0 + rows)
        .next_multiple_of(64)
        .min(sc.score_stride)
        .max(64);
    let step = ((sc.dsa_scores.size_bytes / 4) / active_stride)
        .max(1)
        .min(rows);
    let mut r0 = 0usize;
    while r0 < rows {
        let take = (rows - r0).min(step);
        let sub_pos0 = pos0 + r0;
        if sub_pos0 + take > topk {
            backend.nemochonk_dsa_indexer_topk(
                sc.dsa_scores,
                sc.dsa_topk.slice(r0 * topk * 4, take * topk * 4),
                sc.dsa_q_idx.slice(r0 * iq_dim * 4, take * iq_dim * 4),
                sc.dsa_w_idx.slice(r0 * n_idx_heads * 4, take * n_idx_heads * 4),
                ik_cache,
                page_table,
                sub_pos0,
                take,
                active_stride,
                topk,
                stream,
            )?;
        }
        r0 += take;
    }
    Ok(())
}

/// Runs one DSA + NoPE Sparse MQA mixer (`*` block or `mtp_layers.0.attention`) for a single sequence.
#[allow(clippy::too_many_arguments)]
pub fn run_dsa_mqa_single<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    dsa: &NemoChonkDsaWeights,
    sharing: NemoChonkDsaSharing,
    dsa_layer_idx: usize,
    topk: usize,
    ln_eps: f32,
    kv_pool: &Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    page_table: DeviceBuf,
    sc: &NemoChonkScratch<B>,
    x_in: DeviceBuf,
    u_out: DeviceBuf,
    extra_projs: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)],
    pos0: usize,
    rows: usize,
    stream: Stream,
) -> Result<()> {
    run_dsa_mqa_single_inner(
        backend,
        cfg,
        dsa,
        sharing,
        dsa_layer_idx,
        topk,
        ln_eps,
        kv_pool,
        ik_pool,
        page_table,
        sc,
        x_in,
        u_out,
        extra_projs,
        pos0,
        rows,
        false,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_dsa_mqa_single_inner<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    dsa: &NemoChonkDsaWeights,
    sharing: NemoChonkDsaSharing,
    dsa_layer_idx: usize,
    topk: usize,
    ln_eps: f32,
    kv_pool: &Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    page_table: DeviceBuf,
    sc: &NemoChonkScratch<B>,
    x_in: DeviceBuf,
    u_out: DeviceBuf,
    extra_projs: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)],
    pos0: usize,
    rows: usize,
    fork_after_proj: bool,
    stream: Stream,
) -> Result<()> {
    let mut projs: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> =
        Vec::with_capacity(6 + extra_projs.len());
    projs.extend_from_slice(extra_projs);
    projs.push((&dsa.wq, x_in, sc.dsa_q));
    projs.push((&dsa.wk, x_in, sc.dsa_k));
    projs.push((&dsa.wv, x_in, sc.dsa_v));
    if let Some(ref idx) = dsa.indexer {
        projs.push((&idx.wk, x_in, sc.dsa_k_idx));
        projs.push((&idx.weights_proj, x_in, sc.dsa_w_idx));
    }
    matmul_multi_rows(backend, &projs, rows, stream)?;
    if fork_after_proj {
        backend.auto_graph_fork(stream);
    }

    if let Some(ref idx) = dsa.indexer {
        backend.nemochonk_dsa_kv_store(
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.k_scales[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            kv_pool.v_scales[dsa_layer_idx],
            ik_pool.ik_cache[dsa_layer_idx],
            sc.dsa_k,
            sc.dsa_v,
            sc.dsa_k_idx,
            idx.k_ln_w,
            idx.k_ln_b,
            page_table,
            pos0,
            rows,
            ln_eps,
            stream,
        )?;
        if pos0 + rows > topk {
            backend.nemochonk_layernorm(
                sc.dsa_q_ln,
                x_in,
                idx.q_ln_w,
                idx.q_ln_b,
                rows,
                cfg.hidden_size,
                ln_eps,
                stream,
            )?;
            idx.wq_b
                .matmul_rows(backend, sc.dsa_q_idx, sc.dsa_q_ln, rows, stream)?;
            run_dsa_indexer_subbatched(
                backend,
                sc,
                ik_pool.ik_cache[dsa_layer_idx],
                page_table,
                pos0,
                rows,
                cfg.dsa_n_heads * cfg.dsa_head_dim,
                cfg.dsa_n_heads,
                topk,
                stream,
            )?;
        }
    } else {
        // `dsa_sharing == Shared`: still stores K/V into this layer's paged FP8 KV cache,
        // using dummy zero-len ik_raw? No: `dsa_kv_store` always writes `ik_cache[dsa_layer_idx]`
        // using `k_ln_w`/`k_ln_b`. For `Shared` layers (`indexer == None`), `ik_cache[dsa_layer_idx]`
        // is unused, so we pass `attn_norm_w` + zeroed `dsa_k_idx` safely!
        backend.zero_f32(sc.dsa_k_idx, (rows * cfg.dsa_head_dim).max(cfg.dsa_head_dim), stream)?;
        let dummy_ln = sc.dsa_k_idx.slice(0, cfg.dsa_head_dim * 4);
        backend.nemochonk_dsa_kv_store(
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.k_scales[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            kv_pool.v_scales[dsa_layer_idx],
            ik_pool.ik_cache[dsa_layer_idx],
            sc.dsa_k,
            sc.dsa_v,
            sc.dsa_k_idx,
            dummy_ln,
            dummy_ln,
            page_table,
            pos0,
            rows,
            ln_eps,
            stream,
        )?;
    }

    let use_sparse = sharing != NemoChonkDsaSharing::Off && (pos0 + rows > topk);
    let n_keys = if use_sparse {
        topk
    } else {
        pos0 + rows
    };
    let num_splits = choose_dsa_splits(rows, n_keys, sc.max_splits);
    backend.nemochonk_dsa_mqa_attn(
        sc.dsa_out,
        sc.dsa_part_o,
        sc.dsa_part_m,
        sc.dsa_part_l,
        sc.dsa_q,
        kv_pool.k_cache[dsa_layer_idx],
        kv_pool.k_scales[dsa_layer_idx],
        kv_pool.v_cache[dsa_layer_idx],
        kv_pool.v_scales[dsa_layer_idx],
        page_table,
        if use_sparse { Some(sc.dsa_topk) } else { None },
        cfg.n_q_heads,
        pos0,
        rows,
        topk,
        num_splits,
        stream,
    )?;

    dsa.wo.matmul_rows(backend, u_out, sc.dsa_out, rows, stream)
}

/// Runs one GDP linear-attention mixer (`M` block) for a single sequence.
#[allow(clippy::too_many_arguments)]
fn run_gdp_single<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    gdp: &NemoChonkGdpWeights,
    gdp_idx: usize,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    extra_projs: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)],
    rows: usize,
    is_verify: bool,
    fork_after_proj: bool,
    stream: Stream,
) -> Result<()> {
    let conv_dim = cfg.gdp_conv_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);

    // `wqkv = [wq ; wk ; wv]` (`[16896, 3072]`) writes the row-interleaved `[rows, 16896]` layout
    // directly into `sc.gdp_qkv` for any `rows` (no per-row reassembly copies).
    let (a_dst, b_dst) = if is_verify {
        let v = sc.verify.as_ref().expect("verify scratch");
        (v.gdp_verify_a[gdp_idx], v.gdp_verify_b[gdp_idx])
    } else {
        (sc.gdp_a, sc.gdp_b)
    };

    let mut projs: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> =
        Vec::with_capacity(4 + extra_projs.len());
    projs.extend_from_slice(extra_projs);
    projs.push((&gdp.wqkv, sc.x_mix, sc.gdp_qkv));
    projs.push((&gdp.wo_gate, sc.x_mix, sc.gdp_z));
    projs.push((&gdp.w_decay, sc.x_mix, a_dst));
    projs.push((&gdp.w_beta, sc.x_mix, b_dst));
    matmul_multi_rows(backend, &projs, rows, stream)?;
    if fork_after_proj {
        backend.auto_graph_fork(stream);
    }

    if is_verify {
        let v = sc.verify.as_ref().expect("verify scratch");
        backend.qwen4_gdn_conv1d_silu(
            v.gdp_verify_qkv[gdp_idx],
            state.gdp[gdp_idx].conv,
            sc.gdp_qkv,
            gdp.conv1d_w,
            Some(v.gdp_conv_hist[gdp_idx]),
            conv_dim,
            rows,
            stream,
        )?;
        backend.nemochonk_gdp_recurrent(
            sc.gdp_out,
            v.gdp_recur_snap[gdp_idx],
            state.gdp[gdp_idx].recur,
            v.gdp_verify_qkv[gdp_idx],
            a_dst,
            b_dst,
            gdp.a_log,
            gdp.dt_bias,
            cfg.gdp_heads,
            cfg.gdp_householder,
            decay_lb,
            rows,
            stream,
        )?;
    } else {
        // The MoE intermediate is dead until W1, later on this stream. Borrow it
        // for out-of-place convolution so large chunks can use the parallel
        // prefill kernel without growing the scratch allocation.
        let bytes = rows * conv_dim * 4;
        let conv_out = if rows >= 128 && sc.moe_mid.size_bytes >= bytes {
            sc.moe_mid.slice(0, bytes)
        } else {
            sc.gdp_qkv
        };
        backend.qwen4_gdn_conv1d_silu(
            conv_out,
            state.gdp[gdp_idx].conv,
            sc.gdp_qkv,
            gdp.conv1d_w,
            None,
            conv_dim,
            rows,
            stream,
        )?;
        if rows >= 64 && cfg.gdp_heads == 24 && cfg.gdp_householder == 3 {
            let wy_scratch = if conv_out.id == sc.moe_mid.id {
                sc.gdp_qkv
            } else {
                sc.moe_mid
            };
            backend.nemochonk_gdp_prefill_wy(
                sc.gdp_out,
                state.gdp[gdp_idx].recur,
                state.gdp[gdp_idx].recur,
                conv_out,
                a_dst,
                b_dst,
                gdp.a_log,
                gdp.dt_bias,
                wy_scratch,
                cfg.gdp_heads,
                cfg.gdp_householder,
                decay_lb,
                rows,
                stream,
            )?;
        } else {
            backend.nemochonk_gdp_recurrent(
                sc.gdp_out,
                state.gdp[gdp_idx].recur,
                state.gdp[gdp_idx].recur,
                conv_out,
                a_dst,
                b_dst,
                gdp.a_log,
                gdp.dt_bias,
                cfg.gdp_heads,
                cfg.gdp_householder,
                decay_lb,
                rows,
                stream,
            )?;
        }
    }

    backend.nemochonk_gdp_rmsnorm_gated(
        sc.gdp_out,
        sc.gdp_out,
        sc.gdp_z,
        gdp.o_norm_w,
        cfg.gdp_heads,
        cfg.gdp_v_dim,
        rows,
        cfg.norm_eps,
        stream,
    )?;
    gdp.wo
        .matmul_rows(backend, sc.u_mix, sc.gdp_out, rows, stream)
}

/// Dispatches routed MXFP4 experts for `moe_layer_idx` (`0..28` trunk or `28` MTP) after
/// `sc.moe_z_in` (`[rows, 768]`) and `sc.route` (`[rows, 20]`) have already been computed
/// (and optionally after `doorbell_publish` or `route_ready_event` was already issued pre-mixer!).
///
/// Produces `sc.moe_z_norm [rows, 768]` (post-`routed_expert_norm`).
#[allow(clippy::too_many_arguments)]
pub fn finish_routed_moe_experts<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    pager: &mut TideExpertPager<B>,
    sc: &NemoChonkScratch<B>,
    moe_layer_idx: usize,
    routed_norm_w: DeviceBuf,
    fused_router_biases: Option<DeviceBuf>,
    rows: usize,
    // `(step_seq, ring)` of this step's doorbell: the kernels get the step number explicitly, never
    // the ring header, which the host already rewrites when it arms the next step.
    doorbell: Option<(u64, DeviceBuf)>,
    pre_recorded_route_event: bool,
    watch_this: bool,
    stream: Stream,
) -> Result<()> {
    let latent = cfg.moe_latent_dim;
    let top_k = cfg.num_experts_per_tok;
    let stride_words = top_k * 2;
    let moe_params = MoeDispatchParams {
        batch_size: rows,
        hidden_size: latent,
        intermediate_size: cfg.moe_intermediate_size,
        top_k,
        weight_dtype: pager.expert_dtype,
        expert_stride_bytes: pager.slab_bytes,
    };

    let direct_pcie = !pager.all_resident
        && rows <= 16
        && doorbell.is_none()
        && (pager.direct_pcie_decode_enabled()
            || (moe_layer_idx >= cfg.num_trunk_moe_blocks && pager.direct_pcie_mtp_draft_enabled()));
    if pager.all_resident || direct_pcie {
        let host_slabs = if direct_pcie {
            pager.direct_pcie_layer_host_slabs(moe_layer_idx)
        } else {
            None
        };
        let hit_counts = if direct_pcie {
            pager.direct_pcie_layer_hit_counts(moe_layer_idx)
        } else {
            None
        };
        let can_fuse_router = fused_router_biases.is_some()
            && rows <= 16
            && !(watch_this && rows == 1)
            && (direct_pcie || !pager.priors_update);
        if can_fuse_router {
            backend.nemochonk_router_moe_mxfp4_grouped_direct(
                sc.moe_mid,
                sc.moe_tmp,
                sc.moe_z_in,
                sc.moe_x16,
                sc.route,
                sc.router_logits,
                fused_router_biases.unwrap(),
                cfg.routed_scale,
                cfg.bias_in_logit_space,
                cfg.num_experts,
                pager.layer_slot_table(moe_layer_idx),
                pager.expert_pool,
                sc.moe_desc,
                host_slabs,
                hit_counts,
                rows,
                moe_params,
                stream,
            )?;
        } else {
            if let Some(router_biases) = fused_router_biases {
                backend.nemochonk_router_topk10(
                    sc.route,
                    sc.router_logits,
                    router_biases,
                    cfg.routed_scale,
                    cfg.bias_in_logit_space,
                    cfg.num_experts,
                    rows,
                    stream,
                )?;
            }
            if watch_this && rows == 1 {
                let r_host = download_u32(backend, sc.route, sc.pinned_route, stride_words, stream)?;
                pager.record_layer_route(moe_layer_idx, &r_host);
            }
            if pager.priors_update && !direct_pcie {
                let r_host =
                    download_u32(backend, sc.route, sc.pinned_route, rows * stride_words, stream)?;
                let copy_s = pager.copy_stream;
                let _ = pager.try_stage_rescues_split(moe_layer_idx, &r_host, rows, copy_s)?;
            }
            backend.nemochonk_moe_mxfp4_grouped_direct(
                sc.moe_mid,
                sc.moe_tmp,
                sc.moe_z_in,
                sc.moe_x16,
                sc.route,
                pager.layer_slot_table(moe_layer_idx),
                pager.expert_pool,
                sc.moe_desc,
                host_slabs,
                hit_counts,
                rows,
                moe_params,
                stream,
            )?;
        }
        backend.nemochonk_moe_reduce_norm(
            sc.moe_z_norm,
            sc.moe_tmp,
            sc.route,
            None,
            routed_norm_w,
            rows,
            latent,
            top_k,
            cfg.norm_eps,
            stream,
        )?;
        return Ok(());
    }

    if let Some(router_biases) = fused_router_biases {
        backend.nemochonk_router_topk10(
            sc.route,
            sc.router_logits,
            router_biases,
            cfg.routed_scale,
            cfg.bias_in_logit_space,
            cfg.num_experts,
            rows,
            stream,
        )?;
    }

    if let Some((_db_seq, db_ring)) = doorbell {
        // Mapped Doorbell path (`rows <= 8`, `nvme_cold == 0`):
        // `nemochonk_doorbell_publish` ALREADY ran BEFORE the mixer!
        // The optional copy stream has been staging selected misses during the mixer.
        // Join it before grouped execution, then scatter the remaining CPU results.
        backend.nemochonk_moe_mxfp4_grouped(
            sc.moe_mid,
            sc.moe_tmp,
            sc.moe_z_in,
            sc.moe_x16,
            sc.route,
            pager.wait_decode_rescue(moe_layer_idx, stream)?,
            pager.expert_pool,
            sc.moe_desc,
            rows,
            moe_params,
            stream,
        )?;
        backend.nemochonk_doorbell_wait_scatter(
            sc.moe_tmp,
            db_ring,
            Some(sc.d_mc_vram),
            moe_layer_idx,
            latent,
            0,
            stream,
        )?;
        backend.nemochonk_moe_reduce_norm(
            sc.moe_z_norm,
            sc.moe_tmp,
            sc.route,
            None,
            routed_norm_w,
            rows,
            latent,
            top_k,
            cfg.norm_eps,
            stream,
        )?;
        if watch_this && rows == 1 {
            let r_host = download_u32(backend, sc.route, sc.pinned_route, stride_words, stream)?;
            pager.record_layer_route(moe_layer_idx, &r_host);
        }
        return Ok(());
    }

    // 3-Tier Paged Streaming (`VRAM -> RAM -> NVMe`, including 32 GB GPU + limited DRAM!):
    // For `rows <= 16`: overlap `copy_stream` route D2H + RAM/NVMe rescue DMAs with Pass-1 VRAM-hit MoE
    // (AND with the entire preceding mixer + shared expert when `pre_recorded_route_event == true`!).
    if rows <= 16 {
        if !pre_recorded_route_event {
            backend.record_event(pager.route_ready_event, stream)?;
        }
        // Queue Pass-1 VRAM-Hit MoE on `compute_stream` immediately (`0` wait on `copy_stream`!).
        backend.nemochonk_moe_mxfp4_grouped(
            sc.moe_mid,
            sc.moe_tmp,
            sc.moe_z_in,
            sc.moe_x16,
            sc.route,
            pager.layer_slot_table(moe_layer_idx),
            pager.expert_pool,
            sc.moe_desc,
            rows,
            moe_params,
            stream,
        )?;

        // Concurrently on `copy_stream`, read back `sc.route` and stage RAM/NVMe rescues!
        backend.stream_wait_event(pager.copy_stream, pager.route_ready_event)?;
        let r_host = download_u32(
            backend,
            sc.route,
            sc.pinned_route,
            rows * stride_words,
            pager.copy_stream,
        )?;
        if watch_this && rows == 1 {
            pager.record_layer_route(moe_layer_idx, &r_host);
        }
        let copy_s = pager.copy_stream;
        let staged: StagedRescues = pager
            .try_stage_rescues_split(moe_layer_idx, &r_host, rows, copy_s)?
            .unwrap_or_default();
        if staged.n_mapped > 0 {
            backend.record_event(pager.rescue_done_event, pager.copy_stream)?;
            backend.stream_wait_event(stream, pager.rescue_done_event)?;
            backend.nemochonk_moe_mxfp4_grouped(
                sc.moe_mid,
                sc.moe_tmp,
                sc.moe_z_in,
                sc.moe_x16,
                sc.route,
                pager.rescue_only_st_gpu,
                pager.expert_pool,
                sc.moe_desc,
                rows,
                moe_params,
                stream,
            )?;
            backend.nemochonk_moe_reduce_norm(
                sc.moe_z_norm,
                sc.moe_tmp,
                sc.route,
                Some(pager.merged_st_gpu),
                routed_norm_w,
                rows,
                latent,
                top_k,
                cfg.norm_eps,
                stream,
            )?;
            pager.commit_in_place_lru(moe_layer_idx, staged, stream)?;
        } else {
            backend.nemochonk_moe_reduce_norm(
                sc.moe_z_norm,
                sc.moe_tmp,
                sc.route,
                Some(pager.layer_slot_table(moe_layer_idx)),
                routed_norm_w,
                rows,
                latent,
                top_k,
                cfg.norm_eps,
                stream,
            )?;
        }
        return Ok(());
    }

    // Chunked prefill (`rows > 16`) on non-resident GPUs:
    // Wave 9B: process the ENTIRE chunk (`rows` = 512..2048) in ONE Pass-1 (all VRAM-resident experts
    // via `p32`/`p64`/`p64_mxf8`) + double-buffered Pass-2 streaming each unique missing expert ONCE
    // per chunk on `copy_stream` overlapped with `compute_stream` grouped MoE into disjoint `moe_tmp` rows!
    let r_all = download_u32(
        backend,
        sc.route,
        sc.pinned_route,
        rows * stride_words,
        stream,
    )?;
    let misses = pager.collect_prefill_misses(moe_layer_idx, &r_all, rows);
    let use_double_buf = pager.ring_cap >= 4;
    let batch_cap = if use_double_buf {
        pager.ring_cap / 2
    } else {
        pager.ring_cap.max(1)
    };
    let n_batches = misses.len().div_ceil(batch_cap);
    let mut dma_used = 0usize;

    // Pre-stage batch 0 on `copy_stream` BEFORE launching Pass-1 so batch 0 DMA overlaps with Pass-1 compute!
    let mut next_st_gpu = if n_batches > 0 {
        let end0 = batch_cap.min(misses.len());
        Some(pager.stage_prefill_miss_batch(moe_layer_idx, &misses[0..end0], 0, &mut dma_used)?)
    } else {
        None
    };

    // Pass 1: ALL VRAM-resident experts across the entire `rows` chunk in one Tensor-Core dispatch.
    backend.nemochonk_moe_mxfp4_grouped(
        sc.moe_mid,
        sc.moe_tmp,
        sc.moe_z_in,
        sc.moe_x16,
        sc.route,
        pager.layer_slot_table(moe_layer_idx),
        pager.expert_pool,
        sc.moe_desc,
        rows,
        moe_params,
        stream,
    )?;

    // Pass 2: Double-buffered unique missing experts (each missing expert DMA'd ONCE per chunk!).
    for bi in 0..n_batches {
        let cur_st_gpu = if let Some(st) = next_st_gpu.take() {
            st
        } else {
            let s0 = bi * batch_cap;
            let e0 = (s0 + batch_cap).min(misses.len());
            pager.stage_prefill_miss_batch(moe_layer_idx, &misses[s0..e0], bi, &mut dma_used)?
        };
        // Overlap batch `bi + 1` H2D on `copy_stream` with batch `bi` compute on `stream`!
        if use_double_buf && bi + 1 < n_batches {
            let s1 = (bi + 1) * batch_cap;
            let e1 = (s1 + batch_cap).min(misses.len());
            next_st_gpu = Some(pager.stage_prefill_miss_batch(
                moe_layer_idx,
                &misses[s1..e1],
                bi + 1,
                &mut dma_used,
            )?);
        }
        backend.stream_wait_event(stream, pager.prefill_dma_event(bi))?;
        backend.nemochonk_moe_mxfp4_grouped(
            sc.moe_mid,
            sc.moe_tmp,
            sc.moe_z_in,
            sc.moe_x16,
            sc.route,
            cur_st_gpu,
            pager.expert_pool,
            sc.moe_desc,
            rows,
            moe_params,
            stream,
        )?;
        if use_double_buf {
            backend.record_event(pager.prefill_batch_event(bi), stream)?;
        } else if bi + 1 < n_batches {
            backend.sync_stream(stream)?;
        }
    }

    // All hits AND all misses are now populated in `sc.moe_tmp` -> ONE reduce_norm across all `rows`!
    backend.nemochonk_moe_reduce_norm(
        sc.moe_z_norm,
        sc.moe_tmp,
        sc.route,
        None,
        routed_norm_w,
        rows,
        latent,
        top_k,
        cfg.norm_eps,
        stream,
    )?;
    Ok(())
}

/// Runs `tokens` (`1 <= tokens.len() <= sc.max_rows`) through all 40 fused trunk blocks + `final_norm`,
/// optionally computing `lm_head` for the last `compute_logits_rows` tokens into `sc.logits`.
///
/// Updates `state.last_trunk_h` (when `is_verify == false`) or `sc.verify.verify_trunk_h` (when `is_verify == true`).
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_forward_rows<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    tokens: &[u32],
    compute_logits_rows: usize,
    is_verify: bool,
    stream: Stream,
) -> Result<()> {
    nemochonk_forward_rows_impl(
        backend,
        cfg,
        weights,
        pager,
        kv_pool,
        ik_pool,
        state,
        sc,
        Some(tokens),
        tokens.len(),
        compute_logits_rows,
        is_verify,
        stream,
    )
}

/// Same as [`nemochonk_forward_rows`], skipping CPU embedding lookup + H2D upload because
/// `sc.emb_in[0..rows]` has already been populated directly on GPU (zero-sync MTP verify path).
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_forward_rows_preloaded_emb<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    rows: usize,
    compute_logits_rows: usize,
    is_verify: bool,
    stream: Stream,
) -> Result<()> {
    nemochonk_forward_rows_impl(
        backend,
        cfg,
        weights,
        pager,
        kv_pool,
        ik_pool,
        state,
        sc,
        None,
        rows,
        compute_logits_rows,
        is_verify,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn nemochonk_forward_rows_impl<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    tokens: Option<&[u32]>,
    rows: usize,
    compute_logits_rows: usize,
    is_verify: bool,
    stream: Stream,
) -> Result<()> {
    if rows == 0 {
        return Ok(());
    }
    assert!(rows <= sc.max_rows, "rows ({rows}) > sc.max_rows ({})", sc.max_rows);
    if is_verify {
        assert!(rows <= NC_VERIFY_MAX_ROWS && sc.verify.is_some());
    }

    let h = cfg.hidden_size;
    let pos0 = state.pos;
    state.ensure_pages(pos0 + rows, kv_pool, stream)?;

    // 1. Host-RAM BF16 embedding lookup (`0` VRAM!) -> async H2D -> 3-stream Wide Residual init
    //    (skipped when `tokens.is_none()`, where `sc.emb_in[0..rows]` is already populated on GPU!).
    let emb_bytes = rows * h * 4;
    if let Some(toks) = tokens {
        sc.wait_pinned_uploads()?;
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
            let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows * h);
            weights.embed_tokens_into_f32(toks, dst);
            state.overlay_image_rows(pos0, toks, h, dst);
        }
    }

    pager.begin_step_rescues(rows);
    pager.wait_pending_adapt(stream)?;
    let watch_this = pager.watch_routes && rows == 1;
    if watch_this {
        pager.begin_watched_route();
    }
    let direct_pcie_step = !pager.all_resident && rows <= 16 && pager.direct_pcie_decode_enabled();
    let gpu_self_contained = pager.all_resident || direct_pcie_step;
    let doorbell_step = if !gpu_self_contained
        && rows <= NC_VERIFY_MAX_ROWS
        && !watch_this
        && cfg.num_trunk_moe_blocks > 0
    {
        pager.doorbell_begin_step_range(0, cfg.num_trunk_moe_blocks)
    } else {
        None
    };

    if tokens.is_some() {
        backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
        sc.mark_pinned_uploads(stream)?;
    }
    if is_verify {
        // Key AutoGraph by GDP ping-pong buffer ID so full-accept pointer swaps hit a second
        // cached graph instead of patching all 32 `nemochonk_gdp_recurrent_f32` nodes per step!
        if let Some(g0) = state.gdp.first() {
            backend.tag_auto_graph(stream, g0.recur.id);
        }
    }
    backend.qwen4_repeat_hc(sc.streams, sc.emb_in, rows, cfg.num_residuals, h, stream)?;

    // Prime block 0's pre-mixer read (all subsequent reads fuse directly with the preceding wide_write!).
    if let Some(bw0) = weights.blocks.first() {
        if let NemoChonkFfnWeights::ShortcutMoe(ref moe0) = bw0.ffn {
            backend.nemochonk_wide_read_dual_rmsnorm(
                sc.x_mix,
                sc.x_sc,
                sc.streams,
                bw0.attn_conn.read_alpha,
                bw0.attn_norm_w,
                moe0.shortcut_alpha,
                moe0.shortcut_pre_norm_w,
                rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        } else {
            backend.nemochonk_wide_read_rmsnorm(
                sc.x_mix,
                sc.streams,
                bw0.attn_conn.read_alpha,
                Some(bw0.attn_norm_w),
                rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        }
    }

    let mut ffn_sparse_idx = 0usize;
    for (bi, bw) in weights.blocks.iter().enumerate() {
        // ---- Step 1: Early Router/Doorbell for non-resident Shortcut MoE (`x_mix`/`x_sc` already computed) ----
        let mut early_route_recorded = false;
        if let NemoChonkFfnWeights::ShortcutMoe(ref moe) = bw.ffn {
            if !gpu_self_contained && rows <= 16 {
                // Non-resident streaming / Doorbell mode: launch `gate + down_proj -> router`
                // BEFORE the mixer so CPU/PCIe/NVMe rescues overlap with the ENTIRE mixer + shared expert!
                matmul_multi_rows(
                    backend,
                    &[
                        (&moe.gate, sc.x_sc, sc.router_logits),
                        (&moe.down_proj, sc.x_sc, sc.moe_z_in),
                    ],
                    rows,
                    stream,
                )?;
                backend.nemochonk_router_topk10(
                    sc.route,
                    sc.router_logits,
                    moe.router_biases,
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
                        pager.plan_decode_rescue(moe.moe_layer_idx, sc.route, rows, stream)?,
                        sc.moe_z_in,
                        moe.moe_layer_idx,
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
        }

        // When `pager.all_resident` (or `rows > 16`), fuse `moe.gate + moe.down_proj` directly into
        // the mixer's multi-projection launch to save a kernel launch!
        let fused_sc_projs: [(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf); 2];
        let extra_slice: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)] =
            if let NemoChonkFfnWeights::ShortcutMoe(ref moe) = bw.ffn {
                if gpu_self_contained || rows > 16 {
                    fused_sc_projs = [
                        (&moe.gate, sc.x_sc, sc.router_logits),
                        (&moe.down_proj, sc.x_sc, sc.moe_z_in),
                    ];
                    &fused_sc_projs
                } else {
                    &[]
                }
            } else {
                &[]
            };

        // On resident, direct-PCIe, or pure-CPU-doorbell decode/verify (`rows <= 16`), ShortcutMoE's
        // routed experts (`router_logits`/`route`, `moe_z_in`) are ready immediately after the mixer's
        // initial `matmul_multi_rows` (or earlier in Doorbell mode!) and touch completely disjoint
        // buffers from both the mixer and the shared expert (`shared_w1`, `shared_w2`).
        // Forking in AutoGraph runs the entire routed MoE branch concurrently with the mixer + shared!
        let parallel_routed = matches!(bw.ffn, NemoChonkFfnWeights::ShortcutMoe(_))
            && rows <= 16
            && !(watch_this && rows == 1)
            && ((gpu_self_contained && (direct_pcie_step || !pager.priors_update))
                || (doorbell_step.is_some() && !pager.decode_rescue_active()));

        // ---- Step 2: GDP or DSA-MQA Mixer ----
        match bw.mixer {
            NemoChonkMixerWeights::Gdp(ref gdp) => {
                run_gdp_single(
                    backend,
                    cfg,
                    gdp,
                    bw.spec.mixer_type_idx,
                    state,
                    sc,
                    extra_slice,
                    rows,
                    is_verify,
                    parallel_routed,
                    stream,
                )?;
            }
            NemoChonkMixerWeights::Dsa(ref dsa) => {
                run_dsa_mqa_single_inner(
                    backend,
                    cfg,
                    dsa,
                    bw.spec.dsa_sharing,
                    bw.spec.mixer_type_idx,
                    cfg.dsa_topk,
                    cfg.dsa_norm_eps,
                    kv_pool,
                    ik_pool,
                    state.page_table_gpu,
                    sc,
                    sc.x_mix,
                    sc.u_mix,
                    extra_slice,
                    pos0,
                    rows,
                    parallel_routed,
                    stream,
                )?;
            }
        }

        // ---- Step 3: Optional Dense FFN or Shortcut MoE + Shared Expert ----
        // Fuse mixer's `wide_write` directly with FFN's `wide_read_rmsnorm` (when FFN exists),
        // and carry the final pending wide_write of this block to fuse with block `bi + 1` (or final readout)!
        let (pend_u1, pend_u2, pend_gamma, pend_w) = match bw.ffn {
            NemoChonkFfnWeights::None => (
                sc.u_mix,
                None,
                bw.attn_conn.write_gamma,
                bw.attn_conn.write_w,
            ),
            NemoChonkFfnWeights::Dense(ref ffn) => {
                backend.nemochonk_wide_write_read_rmsnorm(
                    sc.x_ffn,
                    sc.streams,
                    sc.u_mix,
                    None,
                    bw.attn_conn.write_gamma,
                    bw.attn_conn.write_w,
                    ffn.conn.read_alpha,
                    Some(ffn.ffn_norm_w),
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
                if rows <= 8 && ffn.w2.is_neuron_major() {
                    let cur_nz = sc.ffn_nz_meta[ffn_sparse_idx & 1];
                    let nxt_nz = sc.ffn_nz_meta[(ffn_sparse_idx + 1) & 1];
                    ffn_sparse_idx += 1;
                    ffn.w1.matmul_rows_clamped_relu2_idx(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        cur_nz,
                        Some(nxt_nz),
                        Some(sc.u_ffn),
                        h,
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    ffn.w2
                        .matmul_rows_sparse(backend, sc.u_ffn, sc.ffn_inter, cur_nz, rows, stream)?;
                } else {
                    ffn.w1.matmul_rows_clamped_relu2(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    ffn.w2
                        .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
                }
                (sc.u_ffn, None, ffn.conn.write_gamma, ffn.conn.write_w)
            }
            NemoChonkFfnWeights::ShortcutMoe(ref moe) => {
                backend.nemochonk_wide_write_read_rmsnorm(
                    sc.x_ffn,
                    sc.streams,
                    sc.u_mix,
                    None,
                    bw.attn_conn.write_gamma,
                    bw.attn_conn.write_w,
                    moe.ffn_conn.read_alpha,
                    Some(moe.ffn_norm_w),
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
                let sparse_w2 = rows <= 8 && moe.shared_w2.is_neuron_major();
                if sparse_w2 {
                    let cur_nz = sc.ffn_nz_meta[ffn_sparse_idx & 1];
                    let nxt_nz = sc.ffn_nz_meta[(ffn_sparse_idx + 1) & 1];
                    ffn_sparse_idx += 1;
                    moe.shared_w1.matmul_rows_clamped_relu2_idx(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        cur_nz,
                        Some(nxt_nz),
                        Some(sc.u_ffn),
                        h,
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    if parallel_routed {
                        // Run sparse `shared_w2` INSIDE the Mixer+Shared branch BEFORE switching to
                        // the parallel Routed MoE + `up_proj` branch -> BOTH run concurrently!
                        moe.shared_w2.matmul_rows_sparse(
                            backend,
                            sc.u_ffn,
                            sc.ffn_inter,
                            cur_nz,
                            rows,
                            stream,
                        )?;
                        backend.auto_graph_branch(stream);
                        finish_routed_moe_experts(
                            backend,
                            cfg,
                            pager,
                            sc,
                            moe.moe_layer_idx,
                            moe.routed_norm_w,
                            if gpu_self_contained || rows > 16 { Some(moe.router_biases) } else { None },
                            rows,
                            doorbell_step,
                            early_route_recorded,
                            watch_this,
                            stream,
                        )?;
                        moe.up_proj
                            .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
                        backend.auto_graph_join(stream);
                    } else {
                        moe.shared_w2.matmul_rows_sparse(
                            backend,
                            sc.u_ffn,
                            sc.ffn_inter,
                            cur_nz,
                            rows,
                            stream,
                        )?;
                        finish_routed_moe_experts(
                            backend,
                            cfg,
                            pager,
                            sc,
                            moe.moe_layer_idx,
                            moe.routed_norm_w,
                            if gpu_self_contained || rows > 16 { Some(moe.router_biases) } else { None },
                            rows,
                            doorbell_step,
                            early_route_recorded,
                            watch_this,
                            stream,
                        )?;
                        moe.up_proj
                            .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
                    }
                } else {
                    moe.shared_w1.matmul_rows_clamped_relu2(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    if parallel_routed {
                        // Run dense `shared_w2` INSIDE Branch 1 (Mixer+Shared) BEFORE switching to
                        // Branch 2 (Routed MoE + `up_proj`) so BOTH overlap 100% inside AutoGraph!
                        moe.shared_w2
                            .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
                        backend.auto_graph_branch(stream);
                        finish_routed_moe_experts(
                            backend,
                            cfg,
                            pager,
                            sc,
                            moe.moe_layer_idx,
                            moe.routed_norm_w,
                            if gpu_self_contained || rows > 16 { Some(moe.router_biases) } else { None },
                            rows,
                            doorbell_step,
                            early_route_recorded,
                            watch_this,
                            stream,
                        )?;
                        moe.up_proj
                            .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
                        backend.auto_graph_join(stream);
                    } else {
                        moe.shared_w2
                            .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
                        finish_routed_moe_experts(
                            backend,
                            cfg,
                            pager,
                            sc,
                            moe.moe_layer_idx,
                            moe.routed_norm_w,
                            if gpu_self_contained || rows > 16 { Some(moe.router_biases) } else { None },
                            rows,
                            doorbell_step,
                            early_route_recorded,
                            watch_this,
                            stream,
                        )?;
                        moe.up_proj
                            .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
                    }
                }
                (
                    sc.u_ffn,
                    Some(sc.u_routed),
                    moe.ffn_conn.write_gamma,
                    moe.ffn_conn.write_w,
                )
            }
        };

        // ---- Step 4: Flush this block's wide_write FUSED with next block's read (or final readout!) ----
        if let Some(next_bw) = weights.blocks.get(bi + 1) {
            if let NemoChonkFfnWeights::ShortcutMoe(ref next_moe) = next_bw.ffn {
                backend.nemochonk_wide_write_read_dual_rmsnorm(
                    sc.x_mix,
                    sc.x_sc,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    next_bw.attn_norm_w,
                    next_moe.shortcut_alpha,
                    next_moe.shortcut_pre_norm_w,
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
            } else {
                backend.nemochonk_wide_write_read_rmsnorm(
                    sc.x_mix,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    Some(next_bw.attn_norm_w),
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
            }
        } else {
            backend.nemochonk_wide_write_read_rmsnorm(
                sc.final_h,
                sc.streams,
                pend_u1,
                pend_u2,
                pend_gamma,
                pend_w,
                weights.readout_alpha,
                Some(weights.final_norm_w),
                rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        }
    }
    if (ffn_sparse_idx & 1) == 1 {
        backend.zero_f32(sc.ffn_nz_meta[0], 1, stream)?;
    }

    if doorbell_step.is_none() && rows <= 16 && !gpu_self_contained {
        pager.maybe_adapt_after_decode_window(rows, stream)?;
    }

    if weights.blocks.is_empty() {
        backend.nemochonk_wide_read_rmsnorm(
            sc.final_h,
            sc.streams,
            weights.readout_alpha,
            Some(weights.final_norm_w),
            rows,
            h,
            cfg.norm_eps,
            stream,
        )?;
    }

    if is_verify {
        let v = sc.verify.as_ref().expect("verify scratch");
        backend.vec_copy(v.verify_trunk_h, sc.final_h, rows * h, stream)?;
    } else {
        backend.vec_copy(
            state.last_trunk_h,
            sc.final_h.slice((rows - 1) * h * 4, h * 4),
            h,
            stream,
        )?;
        state.has_last_trunk_h = true;
    }

    if compute_logits_rows > 0 {
        let lr = compute_logits_rows.min(rows).min(NC_VERIFY_MAX_ROWS);
        let start_row = rows - lr;
        let h_tail = sc.final_h.slice(start_row * h * 4, lr * h * 4);
        weights
            .lm_head
            .matmul_rows(backend, sc.logits, h_tail, lr, stream)?;
    }

    if let Some((db_seq, _)) = doorbell_step {
        if pager.defer_doorbell_finish {
            pager.set_pending_doorbell(db_seq, rows);
        } else {
            pager.doorbell_finish_step(db_seq, rows, stream)?;
        }
    }

    state.pos = pos0 + rows;
    Ok(())
}

/// Transient GPU workspace for Wave 9B-v2 1-Pass Layer-Wise Super-Chunk Streaming Prefill.
/// Allocated for the duration of a long non-resident prompt (`> sc.max_rows` tokens) and freed
/// unconditionally on drop (0 persistent VRAM overhead during decode!).
pub struct SuperPrefillWorkspace<B: ComputeBackend> {
    backend: std::sync::Arc<B>,
    pub max_rows: usize,
    pub streams: DeviceBuf,  // [max_rows, num_residuals, h] f32
    pub moe_z_in: DeviceBuf, // [max_rows, latent] f32
    pub route: DeviceBuf,    // [max_rows, 2 * top_k] u32
    pub moe_tmp: DeviceBuf,  // [max_rows * top_k, latent] f32
}

impl<B: ComputeBackend> SuperPrefillWorkspace<B> {
    pub fn allocate(
        backend: std::sync::Arc<B>,
        cfg: &NemoChonkConfig,
        max_rows: usize,
    ) -> Result<Self> {
        let h = cfg.hidden_size;
        let latent = cfg.moe_latent_dim;
        let top_k = cfg.num_experts_per_tok;
        let streams = backend.alloc_device(max_rows * cfg.num_residuals * h * 4)?;
        let moe_z_in = match backend.alloc_device(max_rows * latent * 4) {
            Ok(b) => b,
            Err(e) => {
                let _ = backend.free_device(streams);
                return Err(e);
            }
        };
        let route = match backend.alloc_device(max_rows * (2 * top_k) * 4) {
            Ok(b) => b,
            Err(e) => {
                let _ = backend.free_device(moe_z_in);
                let _ = backend.free_device(streams);
                return Err(e);
            }
        };
        let moe_tmp = match backend.alloc_device(max_rows * top_k * latent * 4) {
            Ok(b) => b,
            Err(e) => {
                let _ = backend.free_device(route);
                let _ = backend.free_device(moe_z_in);
                let _ = backend.free_device(streams);
                return Err(e);
            }
        };
        Ok(Self {
            backend,
            max_rows,
            streams,
            moe_z_in,
            route,
            moe_tmp,
        })
    }
}

impl<B: ComputeBackend> Drop for SuperPrefillWorkspace<B> {
    fn drop(&mut self) {
        let _ = self.backend.free_device(self.moe_tmp);
        let _ = self.backend.free_device(self.route);
        let _ = self.backend.free_device(self.moe_z_in);
        let _ = self.backend.free_device(self.streams);
    }
}

/// Wave 9B-v2: 1-Pass Layer-Wise Super-Chunk Streaming Prefill for non-resident GPUs (`rows > sc.max_rows`).
///
/// Flips the outer chunk loop and the 40-block layer loop so each MoE layer streams every unique
/// missing expert over PCIe **ONCE across all `S` tokens** (e.g., `S = 8192..16384` on 32 GB, `4096` on 16 GB)
/// instead of once per `1024`-token chunk — cutting cold 8K prefill PCIe DMA ~4.5x (`103 GB -> ~23 GB`)
/// while reusing `sc.moe_mid`/`sc.moe_x16`/`sc.moe_desc` and producing bit-identical GDP/KV states!
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_forward_super_chunk<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    ws: &SuperPrefillWorkspace<B>,
    tokens: &[u32],
    compute_logits_rows: usize,
    sync_mtp: bool,
    stream: Stream,
) -> Result<()> {
    let total_rows = tokens.len();
    if total_rows == 0 {
        return Ok(());
    }
    assert!(total_rows <= ws.max_rows);
    let c = sc.max_rows;
    let n_subs = total_rows.div_ceil(c);
    let h = cfg.hidden_size;
    let latent = cfg.moe_latent_dim;
    let top_k = cfg.num_experts_per_tok;
    let stride_words = top_k * 2;
    let res_row_bytes = cfg.num_residuals * h * 4;
    let z_row_bytes = latent * 4;
    let route_row_bytes = stride_words * 4;
    let tmp_row_bytes = top_k * latent * 4;
    let pos0 = state.pos;

    state.ensure_pages(pos0 + total_rows, kv_pool, stream)?;
    pager.begin_step_rescues(total_rows);
    pager.wait_pending_adapt(stream)?;

    // Save `prev_last_trunk_h` into `sc.mtp_h_in[0]` BEFORE trunk overwrites `state.last_trunk_h`!
    if sync_mtp && pos0 > 0 {
        backend.vec_copy(
            sc.mtp_h_in.slice(0, h * 4),
            state.last_trunk_h,
            h,
            stream,
        )?;
    }

    // Step 0: Embed all `total_rows` tokens into `ws.streams [total_rows, 3, h]`.
    for sub in 0..n_subs {
        let r0 = sub * c;
        let rows = (total_rows - r0).min(c);
        let emb_bytes = rows * h * 4;
        sc.wait_pinned_uploads()?;
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
            let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows * h);
            weights.embed_tokens_into_f32(&tokens[r0..r0 + rows], dst);
            state.overlay_image_rows(pos0 + r0, &tokens[r0..r0 + rows], h, dst);
        }
        backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
        sc.mark_pinned_uploads(stream)?;
        backend.qwen4_repeat_hc(
            ws.streams.slice(r0 * res_row_bytes, rows * res_row_bytes),
            sc.emb_in,
            rows,
            cfg.num_residuals,
            h,
            stream,
        )?;
    }

    let mut r_all: Vec<u32> = vec![0u32; total_rows * stride_words];
    let use_double_buf = pager.ring_cap >= 4;
    let batch_cap = if use_double_buf {
        pager.ring_cap / 2
    } else {
        pager.ring_cap.max(1)
    };

    // Step 1: Process each of the 40 trunk blocks across all `total_rows` tokens!
    for bw in &weights.blocks {
        match bw.ffn {
            NemoChonkFfnWeights::None => {
                for sub in 0..n_subs {
                    let r0 = sub * c;
                    let rows = (total_rows - r0).min(c);
                    let s_slice = ws.streams.slice(r0 * res_row_bytes, rows * res_row_bytes);
                    backend.nemochonk_wide_read_rmsnorm(
                        sc.x_mix,
                        s_slice,
                        bw.attn_conn.read_alpha,
                        Some(bw.attn_norm_w),
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    match bw.mixer {
                        NemoChonkMixerWeights::Gdp(ref gdp) => {
                            run_gdp_single(
                                backend, cfg, gdp, bw.spec.mixer_type_idx, state, sc, &[], rows,
                                false, false, stream,
                            )?;
                        }
                        NemoChonkMixerWeights::Dsa(ref dsa) => {
                            run_dsa_mqa_single_inner(
                                backend, cfg, dsa, bw.spec.dsa_sharing, bw.spec.mixer_type_idx,
                                cfg.dsa_topk, cfg.dsa_norm_eps, kv_pool, ik_pool,
                                state.page_table_gpu, sc, sc.x_mix, sc.u_mix, &[], pos0 + r0, rows,
                                false, stream,
                            )?;
                        }
                    }
                    backend.nemochonk_wide_write(
                        s_slice,
                        sc.u_mix,
                        None,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        rows,
                        h,
                        stream,
                    )?;
                }
            }
            NemoChonkFfnWeights::Dense(ref ffn) => {
                for sub in 0..n_subs {
                    let r0 = sub * c;
                    let rows = (total_rows - r0).min(c);
                    let s_slice = ws.streams.slice(r0 * res_row_bytes, rows * res_row_bytes);
                    backend.nemochonk_wide_read_rmsnorm(
                        sc.x_mix,
                        s_slice,
                        bw.attn_conn.read_alpha,
                        Some(bw.attn_norm_w),
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    match bw.mixer {
                        NemoChonkMixerWeights::Gdp(ref gdp) => {
                            run_gdp_single(
                                backend, cfg, gdp, bw.spec.mixer_type_idx, state, sc, &[], rows,
                                false, false, stream,
                            )?;
                        }
                        NemoChonkMixerWeights::Dsa(ref dsa) => {
                            run_dsa_mqa_single_inner(
                                backend, cfg, dsa, bw.spec.dsa_sharing, bw.spec.mixer_type_idx,
                                cfg.dsa_topk, cfg.dsa_norm_eps, kv_pool, ik_pool,
                                state.page_table_gpu, sc, sc.x_mix, sc.u_mix, &[], pos0 + r0, rows,
                                false, stream,
                            )?;
                        }
                    }
                    backend.nemochonk_wide_write_read_rmsnorm(
                        sc.x_ffn,
                        s_slice,
                        sc.u_mix,
                        None,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        ffn.conn.read_alpha,
                        Some(ffn.ffn_norm_w),
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    ffn.w1.matmul_rows_clamped_relu2(
                        backend, sc.ffn_inter, sc.x_ffn, rows, cfg.clamp_scale, stream,
                    )?;
                    ffn.w2.matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
                    backend.nemochonk_wide_write(
                        s_slice,
                        sc.u_ffn,
                        None,
                        ffn.conn.write_gamma,
                        ffn.conn.write_w,
                        rows,
                        h,
                        stream,
                    )?;
                }
            }
            NemoChonkFfnWeights::ShortcutMoe(ref moe) => {
                // Sub-pass 1: Causal Mixer + fused `[gate, down_proj]` + `router_topk10` across all `n_subs`.
                for sub in 0..n_subs {
                    let r0 = sub * c;
                    let rows = (total_rows - r0).min(c);
                    let s_slice = ws.streams.slice(r0 * res_row_bytes, rows * res_row_bytes);
                    let z_in_slice = ws.moe_z_in.slice(r0 * z_row_bytes, rows * z_row_bytes);
                    let route_slice = ws.route.slice(r0 * route_row_bytes, rows * route_row_bytes);
                    backend.nemochonk_wide_read_dual_rmsnorm(
                        sc.x_mix,
                        sc.x_sc,
                        s_slice,
                        bw.attn_conn.read_alpha,
                        bw.attn_norm_w,
                        moe.shortcut_alpha,
                        moe.shortcut_pre_norm_w,
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    let fused_sc_projs = [
                        (&moe.gate, sc.x_sc, sc.router_logits),
                        (&moe.down_proj, sc.x_sc, z_in_slice),
                    ];
                    match bw.mixer {
                        NemoChonkMixerWeights::Gdp(ref gdp) => {
                            run_gdp_single(
                                backend, cfg, gdp, bw.spec.mixer_type_idx, state, sc,
                                &fused_sc_projs, rows, false, false, stream,
                            )?;
                        }
                        NemoChonkMixerWeights::Dsa(ref dsa) => {
                            run_dsa_mqa_single_inner(
                                backend, cfg, dsa, bw.spec.dsa_sharing, bw.spec.mixer_type_idx,
                                cfg.dsa_topk, cfg.dsa_norm_eps, kv_pool, ik_pool,
                                state.page_table_gpu, sc, sc.x_mix, sc.u_mix, &fused_sc_projs,
                                pos0 + r0, rows, false, stream,
                            )?;
                        }
                    }
                    backend.nemochonk_router_topk10(
                        route_slice,
                        sc.router_logits,
                        moe.router_biases,
                        cfg.routed_scale,
                        cfg.bias_in_logit_space,
                        cfg.num_experts,
                        rows,
                        stream,
                    )?;
                    backend.nemochonk_wide_write(
                        s_slice,
                        sc.u_mix,
                        None,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        rows,
                        h,
                        stream,
                    )?;
                }

                // Sub-pass 2: 1-Pass Double-Buffered Routed MoE across ALL `total_rows` tokens!
                let r_bytes = unsafe {
                    std::slice::from_raw_parts_mut(
                        r_all.as_mut_ptr() as *mut u8,
                        total_rows * route_row_bytes,
                    )
                };
                backend.memcpy_d2h_sync(
                    r_bytes,
                    ws.route.slice(0, total_rows * route_row_bytes),
                    0,
                    stream,
                )?;
                let misses = pager.collect_prefill_misses(moe.moe_layer_idx, &r_all, total_rows);
                let n_batches = misses.len().div_ceil(batch_cap);
                let mut dma_used = 0usize;

                // Pre-stage Miss Batch 0 on `copy_stream` overlapped with Pass-1 VRAM-resident compute!
                let mut next_st_gpu = if n_batches > 0 {
                    let end0 = batch_cap.min(misses.len());
                    Some(pager.stage_prefill_miss_batch(
                        moe.moe_layer_idx,
                        &misses[0..end0],
                        0,
                        &mut dma_used,
                    )?)
                } else {
                    None
                };

                // Pass 1: ALL VRAM-resident experts across all `n_subs`.
                let res_st_gpu = pager.layer_slot_table(moe.moe_layer_idx);
                for sub in 0..n_subs {
                    let r0 = sub * c;
                    let rows = (total_rows - r0).min(c);
                    let moe_params = MoeDispatchParams {
                        batch_size: rows,
                        hidden_size: latent,
                        intermediate_size: cfg.moe_intermediate_size,
                        top_k,
                        weight_dtype: pager.expert_dtype,
                        expert_stride_bytes: pager.slab_bytes,
                    };
                    backend.nemochonk_moe_mxfp4_grouped(
                        sc.moe_mid,
                        ws.moe_tmp.slice(r0 * tmp_row_bytes, rows * tmp_row_bytes),
                        ws.moe_z_in.slice(r0 * z_row_bytes, rows * z_row_bytes),
                        sc.moe_x16,
                        ws.route.slice(r0 * route_row_bytes, rows * route_row_bytes),
                        res_st_gpu,
                        pager.expert_pool,
                        sc.moe_desc,
                        rows,
                        moe_params,
                        stream,
                    )?;
                }

                // Pass 2: Double-buffered unique missing experts (each missing expert DMA'd ONCE!).
                for bi in 0..n_batches {
                    let cur_st_gpu = if let Some(st) = next_st_gpu.take() {
                        st
                    } else {
                        let s0 = bi * batch_cap;
                        let e0 = (s0 + batch_cap).min(misses.len());
                        pager.stage_prefill_miss_batch(
                            moe.moe_layer_idx,
                            &misses[s0..e0],
                            bi,
                            &mut dma_used,
                        )?
                    };
                    if use_double_buf && bi + 1 < n_batches {
                        let s1 = (bi + 1) * batch_cap;
                        let e1 = (s1 + batch_cap).min(misses.len());
                        next_st_gpu = Some(pager.stage_prefill_miss_batch(
                            moe.moe_layer_idx,
                            &misses[s1..e1],
                            bi + 1,
                            &mut dma_used,
                        )?);
                    }
                    backend.stream_wait_event(stream, pager.prefill_dma_event(bi))?;
                    for sub in 0..n_subs {
                        let r0 = sub * c;
                        let rows = (total_rows - r0).min(c);
                        let moe_params = MoeDispatchParams {
                            batch_size: rows,
                            hidden_size: latent,
                            intermediate_size: cfg.moe_intermediate_size,
                            top_k,
                            weight_dtype: pager.expert_dtype,
                            expert_stride_bytes: pager.slab_bytes,
                        };
                        backend.nemochonk_moe_mxfp4_grouped(
                            sc.moe_mid,
                            ws.moe_tmp.slice(r0 * tmp_row_bytes, rows * tmp_row_bytes),
                            ws.moe_z_in.slice(r0 * z_row_bytes, rows * z_row_bytes),
                            sc.moe_x16,
                            ws.route.slice(r0 * route_row_bytes, rows * route_row_bytes),
                            cur_st_gpu,
                            pager.expert_pool,
                            sc.moe_desc,
                            rows,
                            moe_params,
                            stream,
                        )?;
                    }
                    if use_double_buf {
                        backend.record_event(pager.prefill_batch_event(bi), stream)?;
                    } else if bi + 1 < n_batches {
                        backend.sync_stream(stream)?;
                    }
                }

                // Sub-pass 3: `reduce_norm -> up_proj` + Shared Expert (`w1 -> w2`) + `wide_write` across `n_subs`.
                for sub in 0..n_subs {
                    let r0 = sub * c;
                    let rows = (total_rows - r0).min(c);
                    let s_slice = ws.streams.slice(r0 * res_row_bytes, rows * res_row_bytes);
                    backend.nemochonk_moe_reduce_norm(
                        sc.moe_z_norm,
                        ws.moe_tmp.slice(r0 * tmp_row_bytes, rows * tmp_row_bytes),
                        ws.route.slice(r0 * route_row_bytes, rows * route_row_bytes),
                        None,
                        moe.routed_norm_w,
                        rows,
                        latent,
                        top_k,
                        cfg.norm_eps,
                        stream,
                    )?;
                    moe.up_proj
                        .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
                    backend.nemochonk_wide_read_rmsnorm(
                        sc.x_ffn,
                        s_slice,
                        moe.ffn_conn.read_alpha,
                        Some(moe.ffn_norm_w),
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    moe.shared_w1.matmul_rows_clamped_relu2(
                        backend, sc.ffn_inter, sc.x_ffn, rows, cfg.clamp_scale, stream,
                    )?;
                    moe.shared_w2
                        .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
                    backend.nemochonk_wide_write(
                        s_slice,
                        sc.u_ffn,
                        Some(sc.u_routed),
                        moe.ffn_conn.write_gamma,
                        moe.ffn_conn.write_w,
                        rows,
                        h,
                        stream,
                    )?;
                }
            }
        }
    }

    // Step 2: Final readout, `state.last_trunk_h`, optional `lm_head`, and optional KV-only MTP sync!
    if sync_mtp {
        if let Some(ref mtp_w) = weights.mtp {
            for sub in 0..n_subs {
                let r0 = sub * c;
                let rows = (total_rows - r0).min(c);
                let s_slice = ws.streams.slice(r0 * res_row_bytes, rows * res_row_bytes);
                backend.nemochonk_wide_read_rmsnorm(
                    sc.final_h,
                    s_slice,
                    weights.readout_alpha,
                    Some(weights.final_norm_w),
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
                if pos0 + r0 == 0 {
                    if rows > 1 {
                        let n_mtp = rows - 1;
                        backend.vec_copy(
                            sc.mtp_h_in.slice(0, n_mtp * h * 4),
                            sc.final_h.slice(0, n_mtp * h * 4),
                            n_mtp * h,
                            stream,
                        )?;
                        crate::mtp::nemochonk_mtp_kv_sync_rows(
                            backend,
                            cfg,
                            weights,
                            mtp_w,
                            kv_pool,
                            ik_pool,
                            state,
                            sc,
                            &tokens[1..rows],
                            sc.mtp_h_in,
                            0,
                            stream,
                        )?;
                    }
                } else {
                    if rows > 1 {
                        backend.vec_copy(
                            sc.mtp_h_in.slice(h * 4, (rows - 1) * h * 4),
                            sc.final_h.slice(0, (rows - 1) * h * 4),
                            (rows - 1) * h,
                            stream,
                        )?;
                    }
                    let mtp_pos0 = state.mtp_pos;
                    crate::mtp::nemochonk_mtp_kv_sync_rows(
                        backend,
                        cfg,
                        weights,
                        mtp_w,
                        kv_pool,
                        ik_pool,
                        state,
                        sc,
                        &tokens[r0..r0 + rows],
                        sc.mtp_h_in,
                        mtp_pos0,
                        stream,
                    )?;
                }
                // Carry this sub-chunk's last trunk hidden state into `sc.mtp_h_in[0]` for the next sub!
                if sub + 1 < n_subs {
                    backend.vec_copy(
                        sc.mtp_h_in.slice(0, h * 4),
                        sc.final_h.slice((rows - 1) * h * 4, h * 4),
                        h,
                        stream,
                    )?;
                } else {
                    backend.vec_copy(
                        state.last_trunk_h,
                        sc.final_h.slice((rows - 1) * h * 4, h * 4),
                        h,
                        stream,
                    )?;
                    state.has_last_trunk_h = true;
                    if compute_logits_rows > 0 {
                        let lr = compute_logits_rows.min(rows).min(NC_VERIFY_MAX_ROWS);
                        let start_row = rows - lr;
                        let h_tail = sc.final_h.slice(start_row * h * 4, lr * h * 4);
                        weights
                            .lm_head
                            .matmul_rows(backend, sc.logits, h_tail, lr, stream)?;
                    }
                }
            }
        }
    } else {
        let lr = compute_logits_rows.min(total_rows).min(NC_VERIFY_MAX_ROWS);
        let tail_rows = lr.max(1);
        let r0 = total_rows - tail_rows;
        backend.nemochonk_wide_read_rmsnorm(
            sc.final_h,
            ws.streams.slice(r0 * res_row_bytes, tail_rows * res_row_bytes),
            weights.readout_alpha,
            Some(weights.final_norm_w),
            tail_rows,
            h,
            cfg.norm_eps,
            stream,
        )?;
        backend.vec_copy(
            state.last_trunk_h,
            sc.final_h.slice((tail_rows - 1) * h * 4, h * 4),
            h,
            stream,
        )?;
        state.has_last_trunk_h = true;
        if lr > 0 {
            weights
                .lm_head
                .matmul_rows(backend, sc.logits, sc.final_h, lr, stream)?;
        }
    }

    state.pos = pos0 + total_rows;
    Ok(())
}

/// Commits `keep_rows` (`1 <= keep_rows <= verify_rows`) accepted tokens after speculative verify:
/// - `keep_rows == verify_rows` (full accept): 0.000 ms pointer swap on all 32 GDP recurrent states!
/// - `keep_rows < verify_rows` (partial accept): rewinds `conv` from `gdp_conv_hist` + replays `keep_rows`
///   across all 32 GDP layers in ONE `nemochonk_gdp_recurrent_rollback_batch` launch (`< 0.04 ms`),
///   truncates excess KV pages, and updates `state.last_trunk_h` to row `keep_rows - 1`!
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_commit_or_rollback_verify<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    kv_pool: &mut Fp8KvPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &mut NemoChonkScratch<B>,
    pos0: usize,
    verify_rows: usize,
    keep_rows: usize,
    stream: Stream,
) -> Result<()> {
    assert!(keep_rows >= 1 && keep_rows <= verify_rows);
    let h = cfg.hidden_size;
    let conv_dim = cfg.gdp_conv_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);
    let v = sc.verify.as_mut().expect("verify scratch");

    if keep_rows == verify_rows {
        for (g, snap) in state.gdp.iter_mut().zip(v.gdp_recur_snap.iter_mut()) {
            std::mem::swap(&mut g.recur, snap);
        }
    } else {
        let conv_copies: Vec<(DeviceBuf, DeviceBuf, usize)> = state
            .gdp
            .iter()
            .enumerate()
            .map(|(i, g)| {
                (
                    g.conv,
                    v.gdp_conv_hist[i].slice(keep_rows * conv_dim * 4, 3 * conv_dim * 4),
                    3 * conv_dim,
                )
            })
            .collect();
        backend.vec_copy_batch(&conv_copies, stream)?;
        let mut rb_layers = Vec::with_capacity(cfg.num_gdp_blocks);
        for bw in &weights.blocks {
            if let NemoChonkMixerWeights::Gdp(ref gdp) = bw.mixer {
                let gi = bw.spec.mixer_type_idx;
                rb_layers.push((
                    state.gdp[gi].recur,
                    v.gdp_verify_qkv[gi],
                    v.gdp_verify_a[gi],
                    v.gdp_verify_b[gi],
                    gdp.a_log,
                    gdp.dt_bias,
                ));
            }
        }
        backend.nemochonk_gdp_recurrent_rollback_batch(
            &rb_layers,
            cfg.gdp_heads,
            cfg.gdp_householder,
            decay_lb,
            keep_rows,
            stream,
        )?;
    }

    backend.vec_copy(
        state.last_trunk_h,
        v.verify_trunk_h.slice((keep_rows - 1) * h * 4, h * 4),
        h,
        stream,
    )?;
    state.has_last_trunk_h = true;
    state.pos = pos0 + keep_rows;
    state.truncate_pages_to(state.pos.max(state.mtp_pos), kv_pool, stream)?;
    Ok(())
}

/// True hardware-batched multi-lane decode forward pass (`1 <= batch.len() <= 8`).
///
/// Shares 100% of dense GEMM, router, grouped MXFP4 MoE, shared expert, and `lm_head` weight reads
/// across all `C` active lanes simultaneously, looping only over per-lane stateful GDP recurrence /
/// DSA KV+attention slices, and keeps every lane's `last_trunk_h` synced for instant `c=1` MTP resume!
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_forward_decode_batch<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    sc: &NemoChonkScratch<B>,
    batch: &[(usize, u32)],
    stream: Stream,
) -> Result<()> {
    let rows = batch.len();
    if rows == 0 {
        return Ok(());
    }
    assert!(rows <= NC_VERIFY_MAX_ROWS && rows <= sc.max_rows);

    let h = cfg.hidden_size;
    let conv_dim = cfg.gdp_conv_dim();
    let gdp_v_tot = cfg.gdp_out_dim();
    let gdp_b_dim = cfg.gdp_beta_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);

    let q_dsa = cfg.n_q_heads * cfg.head_dim;
    let kv_dsa = cfg.n_kv_heads * cfg.head_dim;
    let iq_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;

    let mut pos_list = [0usize; NC_VERIFY_MAX_ROWS];
    let mut tok_list = [0u32; NC_VERIFY_MAX_ROWS];
    for (b, &(lane_idx, tok)) in batch.iter().enumerate() {
        pos_list[b] = lanes[lane_idx].pos;
        tok_list[b] = tok;
        lanes[lane_idx].ensure_pages(pos_list[b] + 1, kv_pool, stream)?;
    }

    sc.wait_pinned_uploads()?;
    let emb_bytes = rows * h * 4;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
        let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows * h);
        weights.embed_tokens_into_f32(&tok_list[..rows], dst);
    }

    pager.begin_step_rescues(rows);
    pager.wait_pending_adapt(stream)?;
    let batch_gpu_self_contained = pager.all_resident || (rows <= 16 && pager.direct_pcie_decode_enabled());
    let doorbell_step = if !batch_gpu_self_contained && cfg.num_trunk_moe_blocks > 0 {
        pager.doorbell_begin_step_range(0, cfg.num_trunk_moe_blocks)
    } else {
        None
    };

    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
    sc.mark_pinned_uploads(stream)?;
    backend.qwen4_repeat_hc(sc.streams, sc.emb_in, rows, cfg.num_residuals, h, stream)?;

    if let Some(bw0) = weights.blocks.first() {
        if let NemoChonkFfnWeights::ShortcutMoe(ref moe0) = bw0.ffn {
            backend.nemochonk_wide_read_dual_rmsnorm(
                sc.x_mix,
                sc.x_sc,
                sc.streams,
                bw0.attn_conn.read_alpha,
                bw0.attn_norm_w,
                moe0.shortcut_alpha,
                moe0.shortcut_pre_norm_w,
                rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        } else {
            backend.nemochonk_wide_read_rmsnorm(
                sc.x_mix,
                sc.streams,
                bw0.attn_conn.read_alpha,
                Some(bw0.attn_norm_w),
                rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        }
    }

    // Track per-lane `dsa_topk` validity for `Shared` DSA blocks (`[max_rows, topk]`: row `b` owns lane `b`!).
    let mut ffn_sparse_idx = 0usize;
    for (bi, bw) in weights.blocks.iter().enumerate() {
        let mut early_route_recorded = false;
        if let NemoChonkFfnWeights::ShortcutMoe(ref moe) = bw.ffn {
            if !batch_gpu_self_contained {
                matmul_multi_rows(
                    backend,
                    &[
                        (&moe.gate, sc.x_sc, sc.router_logits),
                        (&moe.down_proj, sc.x_sc, sc.moe_z_in),
                    ],
                    rows,
                    stream,
                )?;
                backend.nemochonk_router_topk10(
                    sc.route,
                    sc.router_logits,
                    moe.router_biases,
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
                        pager.plan_decode_rescue(moe.moe_layer_idx, sc.route, rows, stream)?,
                        sc.moe_z_in,
                        moe.moe_layer_idx,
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
        }

        let fused_sc_projs: [(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf); 2];
        let extra_slice: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)] =
            if let NemoChonkFfnWeights::ShortcutMoe(ref moe) = bw.ffn {
                if batch_gpu_self_contained {
                    fused_sc_projs = [
                        (&moe.gate, sc.x_sc, sc.router_logits),
                        (&moe.down_proj, sc.x_sc, sc.moe_z_in),
                    ];
                    &fused_sc_projs
                } else {
                    &[]
                }
            } else {
                &[]
            };

        match bw.mixer {
            NemoChonkMixerWeights::Gdp(ref gdp) => {
                let gi = bw.spec.mixer_type_idx;
                let mut projs: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> =
                    Vec::with_capacity(4 + extra_slice.len());
                projs.extend_from_slice(extra_slice);
                // `[lanes, 16896]` row-interleaved straight into `gdp_qkv`.
                projs.push((&gdp.wqkv, sc.x_mix, sc.gdp_qkv));
                projs.push((&gdp.wo_gate, sc.x_mix, sc.gdp_z));
                projs.push((&gdp.w_decay, sc.x_mix, sc.gdp_a));
                projs.push((&gdp.w_beta, sc.x_mix, sc.gdp_b));
                matmul_multi_rows(backend, &projs, rows, stream)?;

                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    let row_qkv = sc.gdp_qkv.slice(b * conv_dim * 4, conv_dim * 4);
                    backend.qwen4_gdn_conv1d_silu(
                        row_qkv,
                        lanes[lane_idx].gdp[gi].conv,
                        row_qkv,
                        gdp.conv1d_w,
                        None,
                        conv_dim,
                        1,
                        stream,
                    )?;
                    backend.nemochonk_gdp_recurrent(
                        sc.gdp_out.slice(b * gdp_v_tot * 4, gdp_v_tot * 4),
                        lanes[lane_idx].gdp[gi].recur,
                        lanes[lane_idx].gdp[gi].recur,
                        row_qkv,
                        sc.gdp_a.slice(b * cfg.gdp_heads * 4, cfg.gdp_heads * 4),
                        sc.gdp_b.slice(b * gdp_b_dim * 4, gdp_b_dim * 4),
                        gdp.a_log,
                        gdp.dt_bias,
                        cfg.gdp_heads,
                        cfg.gdp_householder,
                        decay_lb,
                        1,
                        stream,
                    )?;
                }

                backend.nemochonk_gdp_rmsnorm_gated(
                    sc.gdp_out,
                    sc.gdp_out,
                    sc.gdp_z,
                    gdp.o_norm_w,
                    cfg.gdp_heads,
                    cfg.gdp_v_dim,
                    rows,
                    cfg.norm_eps,
                    stream,
                )?;
                gdp.wo
                    .matmul_rows(backend, sc.u_mix, sc.gdp_out, rows, stream)?;
            }
            NemoChonkMixerWeights::Dsa(ref dsa) => {
                let di = bw.spec.mixer_type_idx;
                let topk = cfg.dsa_topk;
                let mut projs: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> =
                    Vec::with_capacity(5 + extra_slice.len());
                projs.extend_from_slice(extra_slice);
                projs.push((&dsa.wq, sc.x_mix, sc.dsa_q));
                projs.push((&dsa.wk, sc.x_mix, sc.dsa_k));
                projs.push((&dsa.wv, sc.x_mix, sc.dsa_v));
                if let Some(ref idx) = dsa.indexer {
                    projs.push((&idx.wk, sc.x_mix, sc.dsa_k_idx));
                    projs.push((&idx.weights_proj, sc.x_mix, sc.dsa_w_idx));
                }
                matmul_multi_rows(backend, &projs, rows, stream)?;

                if let Some(ref idx) = dsa.indexer {
                    let any_long = (0..rows).any(|b| pos_list[b] + 1 > topk);
                    if any_long {
                        backend.nemochonk_layernorm(
                            sc.dsa_q_ln,
                            sc.x_mix,
                            idx.q_ln_w,
                            idx.q_ln_b,
                            rows,
                            h,
                            cfg.dsa_norm_eps,
                            stream,
                        )?;
                        idx.wq_b
                            .matmul_rows(backend, sc.dsa_q_idx, sc.dsa_q_ln, rows, stream)?;
                    }
                    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                        let pb = pos_list[b];
                        let pt = lanes[lane_idx].page_table_gpu;
                        backend.nemochonk_dsa_kv_store(
                            kv_pool.k_cache[di],
                            kv_pool.k_scales[di],
                            kv_pool.v_cache[di],
                            kv_pool.v_scales[di],
                            ik_pool.ik_cache[di],
                            sc.dsa_k.slice(b * kv_dsa * 4, kv_dsa * 4),
                            sc.dsa_v.slice(b * kv_dsa * 4, kv_dsa * 4),
                            sc.dsa_k_idx
                                .slice(b * cfg.dsa_head_dim * 4, cfg.dsa_head_dim * 4),
                            idx.k_ln_w,
                            idx.k_ln_b,
                            pt,
                            pb,
                            1,
                            cfg.dsa_norm_eps,
                            stream,
                        )?;
                        if pb + 1 > topk {
                            backend.nemochonk_dsa_indexer_topk(
                                sc.dsa_scores,
                                sc.dsa_topk.slice(b * topk * 4, topk * 4),
                                sc.dsa_q_idx.slice(b * iq_dim * 4, iq_dim * 4),
                                sc.dsa_w_idx
                                    .slice(b * cfg.dsa_n_heads * 4, cfg.dsa_n_heads * 4),
                                ik_pool.ik_cache[di],
                                pt,
                                pb,
                                1,
                                sc.score_stride,
                                topk,
                                stream,
                            )?;
                        }
                    }
                } else {
                    backend.zero_f32(
                        sc.dsa_k_idx,
                        (rows * cfg.dsa_head_dim).max(cfg.dsa_head_dim),
                        stream,
                    )?;
                    let dummy_ln = sc.dsa_k_idx.slice(0, cfg.dsa_head_dim * 4);
                    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                        backend.nemochonk_dsa_kv_store(
                            kv_pool.k_cache[di],
                            kv_pool.k_scales[di],
                            kv_pool.v_cache[di],
                            kv_pool.v_scales[di],
                            ik_pool.ik_cache[di],
                            sc.dsa_k.slice(b * kv_dsa * 4, kv_dsa * 4),
                            sc.dsa_v.slice(b * kv_dsa * 4, kv_dsa * 4),
                            sc.dsa_k_idx
                                .slice(b * cfg.dsa_head_dim * 4, cfg.dsa_head_dim * 4),
                            dummy_ln,
                            dummy_ln,
                            lanes[lane_idx].page_table_gpu,
                            pos_list[b],
                            1,
                            cfg.dsa_norm_eps,
                            stream,
                        )?;
                    }
                }

                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    let pb = pos_list[b];
                    let use_sparse =
                        bw.spec.dsa_sharing != NemoChonkDsaSharing::Off && (pb + 1 > topk);
                    let n_keys = if use_sparse { topk } else { pb + 1 };
                    let num_splits = choose_dsa_splits(1, n_keys, sc.max_splits);
                    backend.nemochonk_dsa_mqa_attn(
                        sc.dsa_out.slice(b * q_dsa * 4, q_dsa * 4),
                        sc.dsa_part_o,
                        sc.dsa_part_m,
                        sc.dsa_part_l,
                        sc.dsa_q.slice(b * q_dsa * 4, q_dsa * 4),
                        kv_pool.k_cache[di],
                        kv_pool.k_scales[di],
                        kv_pool.v_cache[di],
                        kv_pool.v_scales[di],
                        lanes[lane_idx].page_table_gpu,
                        if use_sparse {
                            Some(sc.dsa_topk.slice(b * topk * 4, topk * 4))
                        } else {
                            None
                        },
                        cfg.n_q_heads,
                        pb,
                        1,
                        topk,
                        num_splits,
                        stream,
                    )?;
                }
                dsa.wo
                    .matmul_rows(backend, sc.u_mix, sc.dsa_out, rows, stream)?;
            }
        }

        let (pend_u1, pend_u2, pend_gamma, pend_w) = match bw.ffn {
            NemoChonkFfnWeights::None => (
                sc.u_mix,
                None,
                bw.attn_conn.write_gamma,
                bw.attn_conn.write_w,
            ),
            NemoChonkFfnWeights::Dense(ref ffn) => {
                backend.nemochonk_wide_write_read_rmsnorm(
                    sc.x_ffn,
                    sc.streams,
                    sc.u_mix,
                    None,
                    bw.attn_conn.write_gamma,
                    bw.attn_conn.write_w,
                    ffn.conn.read_alpha,
                    Some(ffn.ffn_norm_w),
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
                if rows <= 8 && ffn.w2.is_neuron_major() {
                    let cur_nz = sc.ffn_nz_meta[ffn_sparse_idx & 1];
                    let nxt_nz = sc.ffn_nz_meta[(ffn_sparse_idx + 1) & 1];
                    ffn_sparse_idx += 1;
                    ffn.w1.matmul_rows_clamped_relu2_idx(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        cur_nz,
                        Some(nxt_nz),
                        Some(sc.u_ffn),
                        h,
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    ffn.w2
                        .matmul_rows_sparse(backend, sc.u_ffn, sc.ffn_inter, cur_nz, rows, stream)?;
                } else {
                    ffn.w1.matmul_rows_clamped_relu2(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    ffn.w2
                        .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
                }
                (sc.u_ffn, None, ffn.conn.write_gamma, ffn.conn.write_w)
            }
            NemoChonkFfnWeights::ShortcutMoe(ref moe) => {
                backend.nemochonk_wide_write_read_rmsnorm(
                    sc.x_ffn,
                    sc.streams,
                    sc.u_mix,
                    None,
                    bw.attn_conn.write_gamma,
                    bw.attn_conn.write_w,
                    moe.ffn_conn.read_alpha,
                    Some(moe.ffn_norm_w),
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
                let sparse_w2 = rows <= 8 && moe.shared_w2.is_neuron_major();
                if sparse_w2 {
                    let cur_nz = sc.ffn_nz_meta[ffn_sparse_idx & 1];
                    let nxt_nz = sc.ffn_nz_meta[(ffn_sparse_idx + 1) & 1];
                    ffn_sparse_idx += 1;
                    moe.shared_w1.matmul_rows_clamped_relu2_idx(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        cur_nz,
                        Some(nxt_nz),
                        Some(sc.u_ffn),
                        h,
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    moe.shared_w2
                        .matmul_rows_sparse(backend, sc.u_ffn, sc.ffn_inter, cur_nz, rows, stream)?;
                    finish_routed_moe_experts(
                        backend,
                        cfg,
                        pager,
                        sc,
                        moe.moe_layer_idx,
                        moe.routed_norm_w,
                        if batch_gpu_self_contained { Some(moe.router_biases) } else { None },
                        rows,
                        doorbell_step,
                        early_route_recorded,
                        false,
                        stream,
                    )?;
                    moe.up_proj
                        .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
                } else {
                    moe.shared_w1.matmul_rows_clamped_relu2(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    if batch_gpu_self_contained {
                        finish_routed_moe_experts(
                            backend,
                            cfg,
                            pager,
                            sc,
                            moe.moe_layer_idx,
                            moe.routed_norm_w,
                            Some(moe.router_biases),
                            rows,
                            doorbell_step,
                            early_route_recorded,
                            false,
                            stream,
                        )?;
                        if moe.shared_w2.is_neuron_major() {
                            moe.shared_w2
                                .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
                            moe.up_proj
                                .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
                        } else {
                            matmul_multi_rows(
                                backend,
                                &[
                                    (&moe.shared_w2, sc.ffn_inter, sc.u_ffn),
                                    (&moe.up_proj, sc.moe_z_norm, sc.u_routed),
                                ],
                                rows,
                                stream,
                            )?;
                        }
                    } else {
                        moe.shared_w2
                            .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, rows, stream)?;
                        finish_routed_moe_experts(
                            backend,
                            cfg,
                            pager,
                            sc,
                            moe.moe_layer_idx,
                            moe.routed_norm_w,
                            None,
                            rows,
                            doorbell_step,
                            early_route_recorded,
                            false,
                            stream,
                        )?;
                        moe.up_proj
                            .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)?;
                    }
                }
                (
                    sc.u_ffn,
                    Some(sc.u_routed),
                    moe.ffn_conn.write_gamma,
                    moe.ffn_conn.write_w,
                )
            }
        };

        if let Some(next_bw) = weights.blocks.get(bi + 1) {
            if let NemoChonkFfnWeights::ShortcutMoe(ref next_moe) = next_bw.ffn {
                backend.nemochonk_wide_write_read_dual_rmsnorm(
                    sc.x_mix,
                    sc.x_sc,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    next_bw.attn_norm_w,
                    next_moe.shortcut_alpha,
                    next_moe.shortcut_pre_norm_w,
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
            } else {
                backend.nemochonk_wide_write_read_rmsnorm(
                    sc.x_mix,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    Some(next_bw.attn_norm_w),
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
            }
        } else {
            backend.nemochonk_wide_write_read_rmsnorm(
                sc.final_h,
                sc.streams,
                pend_u1,
                pend_u2,
                pend_gamma,
                pend_w,
                weights.readout_alpha,
                Some(weights.final_norm_w),
                rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        }
    }
    if (ffn_sparse_idx & 1) == 1 {
        backend.zero_f32(sc.ffn_nz_meta[0], 1, stream)?;
    }

    if doorbell_step.is_none() && !batch_gpu_self_contained {
        pager.maybe_adapt_after_decode_window(rows, stream)?;
    }

    if weights.blocks.is_empty() {
        backend.nemochonk_wide_read_rmsnorm(
            sc.final_h,
            sc.streams,
            weights.readout_alpha,
            Some(weights.final_norm_w),
            rows,
            h,
            cfg.norm_eps,
            stream,
        )?;
    }
    weights
        .lm_head
        .matmul_rows(backend, sc.logits, sc.final_h, rows, stream)?;

    if let Some((db_seq, _)) = doorbell_step {
        pager.doorbell_finish_step(db_seq, rows, stream)?;
    }

    let last_h_copies: Vec<(DeviceBuf, DeviceBuf, usize)> = batch
        .iter()
        .enumerate()
        .map(|(b, &(lane_idx, _))| {
            (
                lanes[lane_idx].last_trunk_h,
                sc.final_h.slice(b * h * 4, h * 4),
                h,
            )
        })
        .collect();
    backend.vec_copy_batch(&last_h_copies, stream)?;
    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
        lanes[lane_idx].has_last_trunk_h = true;
        lanes[lane_idx].pos = pos_list[b] + 1;
    }
    Ok(())
}
