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
    NemoChonkIkPool, NemoChonkScratch, NemoChonkSeqState, NemoChonkVerifyScratch,
    NC_BATCH_MAX_LANES, NC_BATCH_SPEC_MAX_ROWS, NC_BATCH_VERIFY_LANE_ROWS, NC_VERIFY_MAX_ROWS,
};
use crate::weights::{
    matmul_multi_rows, sparse_w2_max_rows, DensePrecision, NemoChonkDenseWeights,
    NemoChonkDsaWeights, NemoChonkFfnWeights, NemoChonkGdpWeights, NemoChonkLinearWeight,
    NemoChonkMixerWeights,
};
use smalltide_core::backend::MoeDispatchParams;
use smalltide_core::{ComputeBackend, DeviceBuf, Result, Stream};
use smalltide_tide::fp8_kv_pool::Fp8KvPool;
use smalltide_tide::moe_pager::{StagedRescues, TideExpertPager};

#[inline]
fn nc_bf16_streams_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_BF16_STREAMS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

#[inline]
fn nc_fused_rms_quant_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_FUSED_RMS_QUANT")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

#[inline]
fn nc_subout_bf16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_SUBOUT_BF16")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

#[inline]
fn nc_fused_w1_relu2_bf16_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_FUSED_W1_RELU2_BF16")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

#[inline]
fn nc_batch_verify_kernels_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_BATCH_VERIFY_KERNELS")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    })
}

/// Env gate for keying single-lane linear verify AutoGraph runs by GDP ping-pong buffer ID
/// (`SMALLTIDE_NC_GRAPH_TAG_PINGPONG`, default OFF = `0`). Keeping it off halves linear verify
/// graph count (avoiding extra eager steps + `cuGraphInstantiateWithFlags` on short `C=1` decodes)
/// while updating only ~33 GDP nodes on full-accept ping-pong swap steps.
#[inline]
fn nc_graph_tag_pingpong_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_GRAPH_TAG_PINGPONG")
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"))
            .unwrap_or(false)
    })
}

/// Env gate for Wave 15A Batched Short-Prompt Prefill (`SMALLTIDE_NC_BATCH_SHORT_PREFILL`,
/// default ON = `1`; set `0|false|off|no` to disable).
#[inline]
pub fn nc_batch_short_prefill_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_BATCH_SHORT_PREFILL")
            .map(|v| !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "no"))
            .unwrap_or(true)
    })
}

/// Maximum prompt tokens per lane eligible for batched short-prompt prefill.
pub const NC_SHORT_PREFILL_MAX_LANE_ROWS: usize = 512;
/// Maximum combined rows (`sum(len_b)`) across one batched short-prompt prefill pass.
pub const NC_SHORT_PREFILL_MAX_TOTAL_ROWS: usize = 2048;

#[derive(Clone, Copy, Default)]
struct NcPreQuant {
    fp8: Option<(DeviceBuf, DeviceBuf)>, // (x8, x_scales)
    bf16: Option<DeviceBuf>,             // x_bf16
}

#[inline]
fn nc_quant_subbufs(
    base: DeviceBuf,
    rows: usize,
    hidden: usize,
) -> Option<(DeviceBuf, DeviceBuf, DeviceBuf)> {
    let fp8_bytes = (rows * hidden).next_multiple_of(256);
    let sc_bytes = (rows * 4).next_multiple_of(256);
    let bf16_bytes = (rows * hidden * 2).next_multiple_of(256);
    if base.size_bytes < fp8_bytes + sc_bytes + bf16_bytes {
        return None;
    }
    Some((
        base.slice(0, fp8_bytes),
        base.slice(fp8_bytes, sc_bytes),
        base.slice(fp8_bytes + sc_bytes, bf16_bytes),
    ))
}

#[inline]
fn nc_fp8_only_subbufs(base: DeviceBuf, rows: usize, hidden: usize) -> Option<(DeviceBuf, DeviceBuf)> {
    let fp8_bytes = (rows * hidden).next_multiple_of(256);
    let sc_bytes = (rows * 4).next_multiple_of(256);
    if base.size_bytes < fp8_bytes + sc_bytes {
        return None;
    }
    Some((base.slice(0, fp8_bytes), base.slice(fp8_bytes, sc_bytes)))
}

#[inline]
fn nc_bf16_only_subbufs(base: DeviceBuf, rows: usize, hidden: usize) -> Option<DeviceBuf> {
    let bf16_bytes = (rows * hidden * 2).next_multiple_of(256);
    if base.size_bytes < bf16_bytes {
        return None;
    }
    Some(base.slice(0, bf16_bytes))
}

#[inline]
fn nc_run_extra_projs<B: ComputeBackend>(
    backend: &B,
    extra_projs: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)],
    sc_pq: NcPreQuant,
    rows: usize,
    stream: Stream,
) -> Result<()> {
    if extra_projs.is_empty() {
        return Ok(());
    }
    if rows > 64 && (sc_pq.fp8.is_some() || sc_pq.bf16.is_some()) {
        let mut fp8_outs: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)> = Vec::new();
        let mut fp8_k = 0usize;
        let mut bf16_items: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        let mut rest: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        for &(w, x, y) in extra_projs {
            match *w {
                NemoChonkLinearWeight::Fp8 {
                    w: wbuf,
                    scales,
                    n_rows,
                    k_cols,
                } if sc_pq.fp8.is_some()
                    && n_rows >= 16
                    && k_cols % 32 == 0
                    && (fp8_outs.is_empty() || fp8_k == k_cols) =>
                {
                    fp8_k = k_cols;
                    fp8_outs.push((y, wbuf, scales, n_rows, false));
                }
                NemoChonkLinearWeight::Bf16 { k_cols, .. }
                    if (sc_pq.bf16.is_some() || (rows >= 256 && sc_pq.fp8.is_some() && backend.supports_gemm_bf16w_fp8x()))
                        && k_cols % 32 == 0 =>
                {
                    bf16_items.push((w, x, y));
                }
                _ => rest.push((w, x, y)),
            }
        }
        if !fp8_outs.is_empty() {
            let (x8, xsc) = sc_pq.fp8.unwrap();
            if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                x8, xsc, &fp8_outs, rows, fp8_k, stream,
            )? {
                return Err(smalltide_core::SmallTideError::Unsupported(
                    "gemm_fp8_prequant_multi_rows_out_fmt(extra_projs)".into(),
                ));
            }
        }
        if !bf16_items.is_empty() {
            nc_run_bf16_shared_projs(backend, &bf16_items, sc_pq, rows, stream)?;
        }
        for (w, x, y) in rest {
            w.matmul_rows(backend, y, x, rows, stream)?;
        }
        return Ok(());
    }
    matmul_multi_rows(backend, extra_projs, rows, stream)
}

#[inline]
fn nc_run_bf16_shared_projs<B: ComputeBackend>(
    backend: &B,
    items: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)],
    pq: NcPreQuant,
    rows: usize,
    stream: Stream,
) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    if rows > 64 {
        let mut bf16_groups: Vec<(DeviceBuf, usize, Vec<(DeviceBuf, DeviceBuf, usize)>)> =
            Vec::new();
        let mut fp8x_groups: Vec<(usize, Vec<(DeviceBuf, DeviceBuf, usize)>)> = Vec::new();
        let mut rest: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        let use_fp8x = pq.bf16.is_none()
            && pq.fp8.is_some()
            && rows >= 256
            && backend.supports_gemm_bf16w_fp8x();
        for &(w, x, y) in items {
            if let NemoChonkLinearWeight::Bf16 {
                w: wbuf,
                n_rows,
                k_cols,
                ..
            } = *w
            {
                if k_cols % 32 == 0 {
                    if let Some(xb) = pq.bf16 {
                        if !backend.gemm_bf16_prequant_rows(
                            y, xb, wbuf, rows, n_rows, k_cols, stream,
                        )? {
                            return Err(smalltide_core::SmallTideError::Unsupported(
                                "gemm_bf16_prequant_rows".into(),
                            ));
                        }
                        continue;
                    }
                    if use_fp8x {
                        if let Some(grp) = fp8x_groups.iter_mut().find(|g| g.0 == k_cols) {
                            grp.1.push((y, wbuf, n_rows));
                        } else {
                            fp8x_groups.push((k_cols, vec![(y, wbuf, n_rows)]));
                        }
                        continue;
                    }
                    if let Some(grp) = bf16_groups.iter_mut().find(|g| g.0 == x && g.1 == k_cols) {
                        grp.2.push((y, wbuf, n_rows));
                    } else {
                        bf16_groups.push((x, k_cols, vec![(y, wbuf, n_rows)]));
                    }
                    continue;
                }
            }
            rest.push((w, x, y));
        }
        if let Some((x8, xsc)) = pq.fp8 {
            for (k_cols, outs) in fp8x_groups {
                let mut i = 0usize;
                while i < outs.len() {
                    if i + 1 < outs.len() && outs[i].2 + outs[i + 1].2 <= 128 {
                        let (y0, w0, n0) = outs[i];
                        let (y1, w1, n1) = outs[i + 1];
                        if !backend.gemm_bf16w_fp8x_dual_f32(
                            y0, Some(y1), x8, xsc, w0, Some(w1), rows, n0, n1, k_cols, stream,
                        )? {
                            return Err(smalltide_core::SmallTideError::Unsupported(
                                "gemm_bf16w_fp8x_dual_f32(dual)".into(),
                            ));
                        }
                        i += 2;
                    } else {
                        let (y0, w0, n0) = outs[i];
                        if !backend.gemm_bf16w_fp8x_dual_f32(
                            y0, None, x8, xsc, w0, None, rows, n0, 0, k_cols, stream,
                        )? {
                            return Err(smalltide_core::SmallTideError::Unsupported(
                                "gemm_bf16w_fp8x_dual_f32(single)".into(),
                            ));
                        }
                        i += 1;
                    }
                }
            }
        }
        for (x, k_cols, outs) in bf16_groups {
            if outs.len() > 1 && backend.gemm_bf16_multi_rows(x, &outs, rows, k_cols, stream)? {
                continue;
            }
            for (y, wbuf, n_rows) in outs {
                backend.gemm_bf16_rows(y, x, wbuf, rows, n_rows, k_cols, stream)?;
            }
        }
        for (w, x, y) in rest {
            w.matmul_rows(backend, y, x, rows, stream)?;
        }
        return Ok(());
    }
    for &(w, x, y) in items {
        w.matmul_rows(backend, y, x, rows, stream)?;
    }
    Ok(())
}

#[inline]
fn nc_repeat_hc<B: ComputeBackend>(
    backend: &B,
    bf16_streams: bool,
    streams: DeviceBuf,
    emb_in: DeviceBuf,
    rows: usize,
    hc_count: usize,
    hidden: usize,
    stream: Stream,
) -> Result<()> {
    if bf16_streams {
        backend.nemochonk_repeat_hc_bf16(streams, emb_in, rows, hc_count, hidden, stream)
    } else {
        backend.qwen4_repeat_hc(streams, emb_in, rows, hc_count, hidden, stream)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_wide_read_rmsnorm<B: ComputeBackend>(
    backend: &B,
    bf16_streams: bool,
    out: DeviceBuf,
    streams: DeviceBuf,
    alpha: [f32; 3],
    norm_w: Option<DeviceBuf>,
    rows: usize,
    hidden: usize,
    eps: f32,
    stream: Stream,
) -> Result<()> {
    if bf16_streams {
        backend.nemochonk_wide_read_rmsnorm_bf16s(out, streams, alpha, norm_w, rows, hidden, eps, stream)
    } else {
        backend.nemochonk_wide_read_rmsnorm(out, streams, alpha, norm_w, rows, hidden, eps, stream)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_wide_read_dual_rmsnorm<B: ComputeBackend>(
    backend: &B,
    bf16_streams: bool,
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
    if bf16_streams {
        backend.nemochonk_wide_read_dual_rmsnorm_bf16s(
            out_a, out_b, streams, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream,
        )
    } else {
        backend.nemochonk_wide_read_dual_rmsnorm(
            out_a, out_b, streams, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_w2_from_relu2<B: ComputeBackend>(
    backend: &B,
    w2: &crate::weights::NemoChonkLinearWeight,
    u_ffn: DeviceBuf,
    ffn_inter: DeviceBuf,
    w1_out_cols: usize,
    rows: usize,
    clamp_scale: f32,
    stream: Stream,
) -> Result<()> {
    if !w2.matmul_rows_from_relu2(backend, u_ffn, ffn_inter, rows, clamp_scale, stream)? {
        backend.nemochonk_clamped_relu2(
            ffn_inter,
            ffn_inter,
            rows * w1_out_cols,
            clamp_scale,
            stream,
        )?;
        w2.matmul_rows(backend, u_ffn, ffn_inter, rows, stream)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_ffn_relu2_w2<B: ComputeBackend>(
    backend: &B,
    w1: &crate::weights::NemoChonkLinearWeight,
    w2: &crate::weights::NemoChonkLinearWeight,
    u_ffn: DeviceBuf,
    ffn_inter: DeviceBuf,
    x_ffn: DeviceBuf,
    rows: usize,
    clamp_scale: f32,
    stream: Stream,
) -> Result<()> {
    if rows > 64 {
        w1.matmul_rows(backend, ffn_inter, x_ffn, rows, stream)?;
        nc_w2_from_relu2(
            backend,
            w2,
            u_ffn,
            ffn_inter,
            w1.n_rows(),
            rows,
            clamp_scale,
            stream,
        )
    } else {
        w1.matmul_rows_clamped_relu2(backend, ffn_inter, x_ffn, rows, clamp_scale, stream)?;
        w2.matmul_rows(backend, u_ffn, ffn_inter, rows, stream)
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_wide_write_read_rmsnorm_quant_bf16s_u<B: ComputeBackend>(
    backend: &B,
    out_f32: Option<DeviceBuf>,
    out_fp8: Option<(DeviceBuf, DeviceBuf)>,
    out_bf16: Option<DeviceBuf>,
    streams: DeviceBuf,
    update: DeviceBuf,
    add_update2: Option<DeviceBuf>,
    update_bf16: bool,
    gamma: [f32; 3],
    w: [f32; 3],
    alpha: [f32; 3],
    norm_w: DeviceBuf,
    rows: usize,
    hidden: usize,
    eps: f32,
    stream: Stream,
) -> Result<()> {
    if update_bf16 {
        backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
            out_f32, out_fp8, out_bf16, streams, update, add_update2, gamma, w, alpha, norm_w,
            rows, hidden, eps, stream,
        )
    } else {
        backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s(
            out_f32, out_fp8, out_bf16, streams, update, add_update2, gamma, w, alpha, norm_w,
            rows, hidden, eps, stream,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_wide_write_read_dual_rmsnorm_quant_bf16s_u<B: ComputeBackend>(
    backend: &B,
    out_a_f32: Option<DeviceBuf>,
    out_a_fp8: Option<(DeviceBuf, DeviceBuf)>,
    out_a_bf16: Option<DeviceBuf>,
    out_b_f32: Option<DeviceBuf>,
    out_b_fp8: Option<(DeviceBuf, DeviceBuf)>,
    out_b_bf16: Option<DeviceBuf>,
    streams: DeviceBuf,
    update: DeviceBuf,
    add_update2: Option<DeviceBuf>,
    update_bf16: bool,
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
    if update_bf16 {
        backend.nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s_ubf16(
            out_a_f32, out_a_fp8, out_a_bf16, out_b_f32, out_b_fp8, out_b_bf16, streams, update,
            add_update2, gamma, w, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream,
        )
    } else {
        backend.nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s(
            out_a_f32, out_a_fp8, out_a_bf16, out_b_f32, out_b_fp8, out_b_bf16, streams, update,
            add_update2, gamma, w, alpha_a, norm_w_a, alpha_b, norm_w_b, rows, hidden, eps, stream,
        )
    }
}

/// Runs pre-quantized FP8 `w1 -> clamped_relu2 -> w2` for prefill (`rows > 64`).
/// Returns `Ok(true)` if `u_ffn` was written in BF16, `Ok(false)` if FP32.
#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_run_fp8_pq_ffn<B: ComputeBackend>(
    backend: &B,
    ffn_inter: DeviceBuf,
    u_ffn: DeviceBuf,
    x8: DeviceBuf,
    xsc: DeviceBuf,
    w1_w: DeviceBuf,
    w1_sc: DeviceBuf,
    w1_n: usize,
    w1_k: usize,
    w2: &NemoChonkLinearWeight,
    rows: usize,
    clamp_scale: f32,
    fused_w1_relu2_bf16: bool,
    want_out_bf16: bool,
    label: &str,
    stream: Stream,
) -> Result<bool> {
    if let NemoChonkLinearWeight::Fp8 {
        w: w2_w,
        scales: w2_sc,
        n_rows: w2_n,
        k_cols: w2_k,
    } = *w2
    {
        let w2_bf16_ok = want_out_bf16 && w2_n >= 16 && w2_k % 32 == 0;
        if fused_w1_relu2_bf16 && w2_n >= 16 && w2_k % 32 == 0 && w2_k % 8 == 0 {
            let x8_mid_bytes = (rows * w1_n).next_multiple_of(256);
            if ffn_inter.size_bytes >= x8_mid_bytes + rows * 4 {
                let mid_x8 = ffn_inter.slice(0, x8_mid_bytes);
                let mid_xsc = ffn_inter.slice(x8_mid_bytes, rows * 4);
                if backend.gemm_fp8_prequant_rows_clamped_relu2_fp8(
                    mid_x8,
                    mid_xsc,
                    x8,
                    xsc,
                    w1_w,
                    w1_sc,
                    rows,
                    w1_n,
                    w1_k,
                    clamp_scale,
                    stream,
                )? {
                    if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        mid_x8,
                        mid_xsc,
                        &[(u_ffn, w2_w, w2_sc, w2_n, w2_bf16_ok)],
                        rows,
                        w2_k,
                        stream,
                    )? {
                        return Err(smalltide_core::SmallTideError::Unsupported(format!(
                            "gemm_fp8_prequant_multi_rows_out_fmt({label}_w2_fp8)"
                        )));
                    }
                    return Ok(w2_bf16_ok);
                }
            }
            if backend.gemm_fp8_prequant_rows_clamped_relu2_bf16(
                ffn_inter,
                x8,
                xsc,
                w1_w,
                w1_sc,
                rows,
                w1_n,
                w1_k,
                clamp_scale,
                stream,
            )? {
                if !backend.gemm_fp8_rows_from_bf16_out_fmt(
                    u_ffn,
                    ffn_inter,
                    w2_w,
                    w2_sc,
                    rows,
                    w2_n,
                    w2_k,
                    w2_bf16_ok,
                    stream,
                )? {
                    return Err(smalltide_core::SmallTideError::Unsupported(format!(
                        "gemm_fp8_rows_from_bf16_out_fmt({label}_w2)"
                    )));
                }
                return Ok(w2_bf16_ok);
            }
        }
        if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
            x8,
            xsc,
            &[(ffn_inter, w1_w, w1_sc, w1_n, false)],
            rows,
            w1_k,
            stream,
        )? {
            return Err(smalltide_core::SmallTideError::Unsupported(format!(
                "gemm_fp8_prequant_multi_rows_out_fmt({label}_w1)"
            )));
        }
        if w2_bf16_ok
            && backend.gemm_fp8_rows_from_relu2_bf16(
                u_ffn,
                ffn_inter,
                w2_w,
                w2_sc,
                rows,
                w2_n,
                w2_k,
                clamp_scale,
                stream,
            )?
        {
            return Ok(true);
        }
    } else if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
        x8,
        xsc,
        &[(ffn_inter, w1_w, w1_sc, w1_n, false)],
        rows,
        w1_k,
        stream,
    )? {
        return Err(smalltide_core::SmallTideError::Unsupported(format!(
            "gemm_fp8_prequant_multi_rows_out_fmt({label}_w1)"
        )));
    }
    nc_w2_from_relu2(backend, w2, u_ffn, ffn_inter, w1_n, rows, clamp_scale, stream)?;
    Ok(false)
}

/// Wave 12.3: Runs pre-quantized BF16 `w1 -> clamped_relu2 -> w2` for prefill (`rows > 64`).
/// Returns `Ok(true)` if `u_ffn` was written in BF16, `Ok(false)` if FP32.
#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_run_bf16_pq_ffn<B: ComputeBackend>(
    backend: &B,
    ffn_inter: DeviceBuf,
    u_ffn: DeviceBuf,
    xb: DeviceBuf,
    w1_w: DeviceBuf,
    w1_n: usize,
    w1_k: usize,
    w2: &NemoChonkLinearWeight,
    rows: usize,
    clamp_scale: f32,
    fused_w1_relu2_bf16: bool,
    want_out_bf16: bool,
    label: &str,
    stream: Stream,
) -> Result<bool> {
    if let NemoChonkLinearWeight::Bf16 {
        w: w2_w,
        n_rows: w2_n,
        k_cols: w2_k,
        ..
    } = *w2
    {
        let w2_bf16_ok = want_out_bf16 && w2_n % 128 == 0 && w2_k % 32 == 0;
        if fused_w1_relu2_bf16 && w1_n % 128 == 0 && w1_k % 32 == 0 && w2_k % 32 == 0 {
            if backend.gemm_bf16_prequant_rows_clamped_relu2_bf16(
                ffn_inter,
                xb,
                w1_w,
                rows,
                w1_n,
                w1_k,
                clamp_scale,
                stream,
            )? {
                if !backend.gemm_bf16_prequant_rows_out_fmt(
                    u_ffn,
                    ffn_inter,
                    w2_w,
                    rows,
                    w2_n,
                    w2_k,
                    w2_bf16_ok,
                    stream,
                )? {
                    return Err(smalltide_core::SmallTideError::Unsupported(format!(
                        "gemm_bf16_prequant_rows_out_fmt({label}_w2)"
                    )));
                }
                return Ok(w2_bf16_ok);
            }
        }
    }
    if !backend.gemm_bf16_prequant_rows(ffn_inter, xb, w1_w, rows, w1_n, w1_k, stream)? {
        return Err(smalltide_core::SmallTideError::Unsupported(format!(
            "gemm_bf16_prequant_rows({label}_w1)"
        )));
    }
    nc_w2_from_relu2(backend, w2, u_ffn, ffn_inter, w1_n, rows, clamp_scale, stream)?;
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_wide_write_read_rmsnorm<B: ComputeBackend>(
    backend: &B,
    bf16_streams: bool,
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
    if bf16_streams {
        backend.nemochonk_wide_write_read_rmsnorm_bf16s(
            out, streams, update, add_update2, gamma, w, alpha, norm_w, rows, hidden, eps, stream,
        )
    } else {
        backend.nemochonk_wide_write_read_rmsnorm(
            out, streams, update, add_update2, gamma, w, alpha, norm_w, rows, hidden, eps, stream,
        )
    }
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn nc_wide_write_read_dual_rmsnorm<B: ComputeBackend>(
    backend: &B,
    bf16_streams: bool,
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
    if bf16_streams {
        backend.nemochonk_wide_write_read_dual_rmsnorm_bf16s(
            out_a, out_b, streams, update, add_update2, gamma, w, alpha_a, norm_w_a, alpha_b,
            norm_w_b, rows, hidden, eps, stream,
        )
    } else {
        backend.nemochonk_wide_write_read_dual_rmsnorm(
            out_a, out_b, streams, update, add_update2, gamma, w, alpha_a, norm_w_a, alpha_b,
            norm_w_b, rows, hidden, eps, stream,
        )
    }
}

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

/// Dispatches `nemochonk_dsa_kv_store_bf16` (native BF16 KV + FP16 IK),
/// `nemochonk_dsa_kv_store_fp8` (FP8 KV + FP8 IK), or `nemochonk_dsa_kv_store` (FP8 KV + FP16 IK).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dsa_kv_store_dispatch<B: ComputeBackend>(
    backend: &B,
    kv_pool: &Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    dsa_layer_idx: usize,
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
    if kv_pool.bf16_mode {
        backend.nemochonk_dsa_kv_store_bf16(
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            ik_pool.ik_cache[dsa_layer_idx],
            k_in,
            v_in,
            ik_raw,
            k_ln_w,
            k_ln_b,
            page_table,
            pos0,
            rows,
            ln_eps,
            stream,
        )
    } else if ik_pool.fp8_mode {
        backend.nemochonk_dsa_kv_store_fp8(
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.k_scales[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            kv_pool.v_scales[dsa_layer_idx],
            ik_pool.ik_cache[dsa_layer_idx],
            ik_pool.ik_scales[dsa_layer_idx],
            k_in,
            v_in,
            ik_raw,
            k_ln_w,
            k_ln_b,
            page_table,
            pos0,
            rows,
            ln_eps,
            stream,
        )
    } else {
        backend.nemochonk_dsa_kv_store(
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.k_scales[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            kv_pool.v_scales[dsa_layer_idx],
            ik_pool.ik_cache[dsa_layer_idx],
            k_in,
            v_in,
            ik_raw,
            k_ln_w,
            k_ln_b,
            page_table,
            pos0,
            rows,
            ln_eps,
            stream,
        )
    }
}

/// Dispatches `nemochonk_dsa_mqa_attn_bf16` (native BF16 KV) or `nemochonk_dsa_mqa_attn` (FP8 KV).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dsa_mqa_attn_dispatch<B: ComputeBackend>(
    backend: &B,
    kv_pool: &Fp8KvPool<B>,
    dsa_layer_idx: usize,
    out: DeviceBuf,
    part_o: DeviceBuf,
    part_m: DeviceBuf,
    part_l: DeviceBuf,
    q: DeviceBuf,
    page_table: DeviceBuf,
    topk_indices: Option<DeviceBuf>,
    n_q_heads: usize,
    pos0: usize,
    rows: usize,
    topk: usize,
    num_splits: usize,
    stream: Stream,
) -> Result<()> {
    if kv_pool.bf16_mode {
        backend.nemochonk_dsa_mqa_attn_bf16(
            out,
            part_o,
            part_m,
            part_l,
            q,
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            page_table,
            topk_indices,
            n_q_heads,
            pos0,
            rows,
            topk,
            num_splits,
            stream,
        )
    } else {
        backend.nemochonk_dsa_mqa_attn(
            out,
            part_o,
            part_m,
            part_l,
            q,
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.k_scales[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            kv_pool.v_scales[dsa_layer_idx],
            page_table,
            topk_indices,
            n_q_heads,
            pos0,
            rows,
            topk,
            num_splits,
            stream,
        )
    }
}

/// Dispatches `nemochonk_dsa_mqa_attn_bf16_tree` (native BF16 KV) or `nemochonk_dsa_mqa_attn_tree` (FP8 KV).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dsa_mqa_attn_tree_dispatch<B: ComputeBackend>(
    backend: &B,
    kv_pool: &Fp8KvPool<B>,
    dsa_layer_idx: usize,
    out: DeviceBuf,
    part_o: DeviceBuf,
    part_m: DeviceBuf,
    part_l: DeviceBuf,
    q: DeviceBuf,
    page_table: DeviceBuf,
    topk_indices: Option<DeviceBuf>,
    n_q_heads: usize,
    pos0: usize,
    rows: usize,
    topk: usize,
    num_splits: usize,
    tree_mask_packed: u64,
    stream: Stream,
) -> Result<()> {
    if kv_pool.bf16_mode {
        backend.nemochonk_dsa_mqa_attn_bf16_tree(
            out,
            part_o,
            part_m,
            part_l,
            q,
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            page_table,
            topk_indices,
            n_q_heads,
            pos0,
            rows,
            topk,
            num_splits,
            tree_mask_packed,
            stream,
        )
    } else {
        backend.nemochonk_dsa_mqa_attn_tree(
            out,
            part_o,
            part_m,
            part_l,
            q,
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.k_scales[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            kv_pool.v_scales[dsa_layer_idx],
            page_table,
            topk_indices,
            n_q_heads,
            pos0,
            rows,
            topk,
            num_splits,
            tree_mask_packed,
            stream,
        )
    }
}

/// Dispatches `nemochonk_dsa_indexer_topk` (FP16 `ik_cache` + FP32 scores) or
/// `nemochonk_dsa_indexer_topk_fp8` (FP8 `ik_cache` + 16-bit ordered BF16 scores).
#[allow(clippy::too_many_arguments)]
#[inline]
pub(crate) fn dsa_indexer_topk_dispatch<B: ComputeBackend>(
    backend: &B,
    ik_pool: &NemoChonkIkPool<B>,
    dsa_layer_idx: usize,
    scores_scratch: DeviceBuf,
    topk_indices_out: DeviceBuf,
    q_idx: DeviceBuf,
    w_idx_raw: DeviceBuf,
    page_table: DeviceBuf,
    pos0: usize,
    rows: usize,
    score_stride: usize,
    topk: usize,
    stream: Stream,
) -> Result<()> {
    if ik_pool.fp8_mode {
        backend.nemochonk_dsa_indexer_topk_fp8(
            scores_scratch,
            topk_indices_out,
            q_idx,
            w_idx_raw,
            ik_pool.ik_cache[dsa_layer_idx],
            ik_pool.ik_scales[dsa_layer_idx],
            page_table,
            pos0,
            rows,
            score_stride,
            topk,
            stream,
        )
    } else {
        backend.nemochonk_dsa_indexer_topk(
            scores_scratch,
            topk_indices_out,
            q_idx,
            w_idx_raw,
            ik_pool.ik_cache[dsa_layer_idx],
            page_table,
            pos0,
            rows,
            score_stride,
            topk,
            stream,
        )
    }
}

/// Runs the DSA Lightning Indexer (`pos0 + rows > topk`) in sub-batches of `sc.indexer_max_rows`
/// so `sc.dsa_scores` never exceeds `8..64 MiB` even at `131,072..262,144` context!
#[allow(clippy::too_many_arguments)]
pub fn run_dsa_indexer_subbatched<B: ComputeBackend>(
    backend: &B,
    sc: &NemoChonkScratch<B>,
    ik_pool: &NemoChonkIkPool<B>,
    dsa_layer_idx: usize,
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
    let score_elem_bytes = if ik_pool.fp8_mode { 2 } else { 4 };
    let mut step = ((sc.dsa_scores.size_bytes / score_elem_bytes) / active_stride)
        .max(1)
        .min(rows);
    if ik_pool.fp8_mode && step >= 64 {
        step = (step / 64) * 64;
    }
    let mut r0 = 0usize;
    while r0 < rows {
        let take = (rows - r0).min(step);
        let sub_pos0 = pos0 + r0;
        if sub_pos0 + take > topk {
            dsa_indexer_topk_dispatch(
                backend,
                ik_pool,
                dsa_layer_idx,
                sc.dsa_scores,
                sc.dsa_topk.slice(r0 * topk * 4, take * topk * 4),
                sc.dsa_q_idx.slice(r0 * iq_dim * 4, take * iq_dim * 4),
                sc.dsa_w_idx.slice(r0 * n_idx_heads * 4, take * n_idx_heads * 4),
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
    run_dsa_mqa_single_pq(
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
        NcPreQuant::default(),
        NcPreQuant::default(),
        false,
        pos0,
        rows,
        fork_after_proj,
        None,
        stream,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_dsa_mqa_single_pq<B: ComputeBackend>(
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
    mix_pq: NcPreQuant,
    sc_pq: NcPreQuant,
    subout_bf16: bool,
    pos0: usize,
    rows: usize,
    fork_after_proj: bool,
    tree: Option<(usize, u64)>,
    stream: Stream,
) -> Result<bool> {
    if rows > 64
        && (mix_pq.fp8.is_some()
            || mix_pq.bf16.is_some()
            || sc_pq.fp8.is_some()
            || sc_pq.bf16.is_some())
    {
        nc_run_extra_projs(backend, extra_projs, sc_pq, rows, stream)?;
        let mut fp8_outs: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)> =
            Vec::with_capacity(3);
        let mut fp8_k = 0usize;
        let mut mix_other: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        for (w, y) in [
            (&dsa.wq, sc.dsa_q),
            (&dsa.wk, sc.dsa_k),
            (&dsa.wv, sc.dsa_v),
        ] {
            if let NemoChonkLinearWeight::Fp8 {
                w: wbuf,
                scales,
                n_rows,
                k_cols,
            } = *w
            {
                if mix_pq.fp8.is_some()
                    && n_rows >= 16
                    && k_cols % 32 == 0
                    && (fp8_outs.is_empty() || fp8_k == k_cols)
                {
                    fp8_k = k_cols;
                    fp8_outs.push((y, wbuf, scales, n_rows, false));
                    continue;
                }
            }
            mix_other.push((w, x_in, y));
        }
        if !fp8_outs.is_empty() {
            let (x8, xsc) = mix_pq.fp8.unwrap();
            if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                x8, xsc, &fp8_outs, rows, fp8_k, stream,
            )? {
                return Err(smalltide_core::SmallTideError::Unsupported(
                    "gemm_fp8_prequant_multi_rows_out_fmt(dsa)".into(),
                ));
            }
        }
        if let Some(ref idx) = dsa.indexer {
            mix_other.push((&idx.wk, x_in, sc.dsa_k_idx));
            mix_other.push((&idx.weights_proj, x_in, sc.dsa_w_idx));
        }
        nc_run_bf16_shared_projs(backend, &mix_other, mix_pq, rows, stream)?;
    } else {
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
    }
    if fork_after_proj {
        backend.auto_graph_fork(stream);
    }

    if let Some(ref idx) = dsa.indexer {
        dsa_kv_store_dispatch(
            backend,
            kv_pool,
            ik_pool,
            dsa_layer_idx,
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
            let mut fused_ln_done = false;
            if rows > 64 && nc_fused_rms_quant_enabled() && backend.supports_nemochonk_norm_fp8() {
                if let NemoChonkLinearWeight::Fp8 {
                    w,
                    scales,
                    n_rows,
                    k_cols,
                } = idx.wq_b
                {
                    if n_rows >= 16 && k_cols % 32 == 0 && k_cols == cfg.hidden_size {
                        if let Some((x8, xsc)) =
                            nc_fp8_only_subbufs(sc.dsa_q_ln, rows, cfg.hidden_size)
                        {
                            backend.nemochonk_layernorm_fp8(
                                x8,
                                xsc,
                                x_in,
                                idx.q_ln_w,
                                idx.q_ln_b,
                                rows,
                                cfg.hidden_size,
                                ln_eps,
                                stream,
                            )?;
                            if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                                x8,
                                xsc,
                                &[(sc.dsa_q_idx, w, scales, n_rows, false)],
                                rows,
                                k_cols,
                                stream,
                            )? {
                                return Err(smalltide_core::SmallTideError::Unsupported(
                                    "gemm_fp8_prequant_multi_rows_out_fmt(dsa_wq_b)".into(),
                                ));
                            }
                            fused_ln_done = true;
                        }
                    }
                }
            }
            if !fused_ln_done {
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
            }
            run_dsa_indexer_subbatched(
                backend,
                sc,
                ik_pool,
                dsa_layer_idx,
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
        dsa_kv_store_dispatch(
            backend,
            kv_pool,
            ik_pool,
            dsa_layer_idx,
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
    if let Some((_, tree_mask_packed)) = tree {
        dsa_mqa_attn_tree_dispatch(
            backend,
            kv_pool,
            dsa_layer_idx,
            sc.dsa_out,
            sc.dsa_part_o,
            sc.dsa_part_m,
            sc.dsa_part_l,
            sc.dsa_q,
            page_table,
            if use_sparse { Some(sc.dsa_topk) } else { None },
            cfg.n_q_heads,
            pos0,
            rows,
            topk,
            num_splits,
            tree_mask_packed,
            stream,
        )?;
    } else {
        dsa_mqa_attn_dispatch(
            backend,
            kv_pool,
            dsa_layer_idx,
            sc.dsa_out,
            sc.dsa_part_o,
            sc.dsa_part_m,
            sc.dsa_part_l,
            sc.dsa_q,
            page_table,
            if use_sparse { Some(sc.dsa_topk) } else { None },
            cfg.n_q_heads,
            pos0,
            rows,
            topk,
            num_splits,
            stream,
        )?;
    }

    if rows > 64 && subout_bf16 {
        match dsa.wo {
            NemoChonkLinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                if n_rows >= 16
                    && k_cols % 32 == 0
                    && backend.gemm_fp8_rows_bf16_out(
                        u_out, sc.dsa_out, w, scales, rows, n_rows, k_cols, stream,
                    )?
                {
                    return Ok(true);
                }
            }
            NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. } => {
                if n_rows % 128 == 0
                    && k_cols % 32 == 0
                    && backend.gemm_bf16_rows_bf16_out(
                        u_out, sc.dsa_out, w, rows, n_rows, k_cols, stream,
                    )?
                {
                    return Ok(true);
                }
            }
            _ => {}
        }
    }
    dsa.wo.matmul_rows(backend, u_out, sc.dsa_out, rows, stream)?;
    Ok(false)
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
    run_gdp_single_pq(
        backend,
        cfg,
        gdp,
        gdp_idx,
        state,
        sc,
        extra_projs,
        NcPreQuant::default(),
        NcPreQuant::default(),
        false,
        rows,
        is_verify,
        fork_after_proj,
        None,
        stream,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_gdp_single_pq<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    gdp: &NemoChonkGdpWeights,
    gdp_idx: usize,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    extra_projs: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)],
    mix_pq: NcPreQuant,
    sc_pq: NcPreQuant,
    subout_bf16: bool,
    rows: usize,
    is_verify: bool,
    fork_after_proj: bool,
    tree: Option<(usize, u64)>,
    stream: Stream,
) -> Result<bool> {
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

    static GDP_QKV_BF16_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let gdp_qkv_bf16_enabled = *GDP_QKV_BF16_ENV.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_GDP_QKV_BF16")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    });
    let bf16_bytes = rows * conv_dim * 2;
    let wqkv_fp8_k = match gdp.wqkv {
        NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 => Some(k_cols),
        _ => None,
    };
    let wqkv_bf16 = match gdp.wqkv {
        NemoChonkLinearWeight::Bf16 {
            w, n_rows, k_cols, ..
        } if n_rows % 128 == 0 && k_cols % 32 == 0 => Some((w, n_rows, k_cols)),
        _ => None,
    };
    let use_qkv_bf16 = gdp_qkv_bf16_enabled
        && !is_verify
        && rows >= 128
        && cfg.gdp_heads == 24
        && cfg.gdp_householder == 3
        && sc.moe_mid.size_bytes >= bf16_bytes
        && sc.gdp_qkv.size_bytes >= bf16_bytes
        && (wqkv_fp8_k.is_some() || wqkv_bf16.is_some())
        && backend.supports_gdp_qkv_bf16();

    if use_qkv_bf16 {
        let qkv_bf16 = sc.gdp_qkv.slice(0, bf16_bytes);
        let conv_out_bf16 = sc.moe_mid.slice(0, bf16_bytes);
        if let Some(k_cols) = wqkv_fp8_k {
            let mut mix_fp8: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)> =
                Vec::with_capacity(4);
            let mut mix_other: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
            for (w, y, out_bf16) in [
                (&gdp.wqkv, qkv_bf16, true),
                (&gdp.wo_gate, sc.gdp_z, false),
                (&gdp.w_decay, a_dst, false),
                (&gdp.w_beta, b_dst, false),
            ] {
                if let NemoChonkLinearWeight::Fp8 {
                    w: wbuf,
                    scales,
                    n_rows,
                    k_cols: wk,
                } = *w
                {
                    if wk == k_cols && n_rows >= 16 {
                        mix_fp8.push((y, wbuf, scales, n_rows, out_bf16));
                        continue;
                    }
                }
                mix_other.push((w, sc.x_mix, y));
            }
            nc_run_extra_projs(backend, extra_projs, sc_pq, rows, stream)?;
            let fp8_ok = if let Some((x8, xsc)) = mix_pq.fp8 {
                backend.gemm_fp8_prequant_multi_rows_out_fmt(
                    x8, xsc, &mix_fp8, rows, k_cols, stream,
                )?
            } else {
                backend.gemm_fp8_multi_rows_out_fmt(sc.x_mix, &mix_fp8, rows, k_cols, stream)?
            };
            if !fp8_ok {
                return Err(smalltide_core::SmallTideError::Unsupported(
                    "gemm_fp8_multi_rows_out_fmt".into(),
                ));
            }
            nc_run_bf16_shared_projs(backend, &mix_other, mix_pq, rows, stream)?;
        } else {
            let (wqkv_w, wqkv_n, wqkv_k) = wqkv_bf16.unwrap();
            nc_run_extra_projs(backend, extra_projs, sc_pq, rows, stream)?;
            let bf16_out_ok = if let Some(xb) = mix_pq.bf16 {
                backend.gemm_bf16_prequant_rows_out_fmt(
                    qkv_bf16, xb, wqkv_w, rows, wqkv_n, wqkv_k, true, stream,
                )?
            } else {
                backend.gemm_bf16_rows_bf16_out(
                    qkv_bf16, sc.x_mix, wqkv_w, rows, wqkv_n, wqkv_k, stream,
                )?
            };
            if !bf16_out_ok {
                return Err(smalltide_core::SmallTideError::Unsupported(
                    "gemm_bf16_rows_bf16_out(gdp_wqkv)".into(),
                ));
            }
            let mix_rest = [
                (&gdp.wo_gate, sc.x_mix, sc.gdp_z),
                (&gdp.w_decay, sc.x_mix, a_dst),
                (&gdp.w_beta, sc.x_mix, b_dst),
            ];
            nc_run_bf16_shared_projs(backend, &mix_rest, mix_pq, rows, stream)?;
        }
        if fork_after_proj {
            backend.auto_graph_fork(stream);
        }
        let conv_fused_ok = cfg.gdp_conv_kernel == 4
            && rows > 16
            && backend.supports_nemochonk_gdp_conv_fused()
            && backend.nemochonk_gdp_conv_prefill_bf16(
                sc.gdp_out,
                state.gdp[gdp_idx].recur,
                state.gdp[gdp_idx].recur,
                state.gdp[gdp_idx].conv,
                state.gdp[gdp_idx].conv,
                qkv_bf16,
                gdp.conv1d_w,
                a_dst,
                b_dst,
                gdp.a_log,
                gdp.dt_bias,
                cfg.gdp_heads,
                cfg.gdp_householder,
                cfg.gdp_conv_kernel,
                decay_lb,
                rows,
                stream,
            )?;
        if !conv_fused_ok {
            if !backend.qwen4_gdn_conv1d_silu_prefill_bf16(
                conv_out_bf16,
                state.gdp[gdp_idx].conv,
                qkv_bf16,
                gdp.conv1d_w,
                conv_dim,
                rows,
                stream,
            )? {
                return Err(smalltide_core::SmallTideError::Unsupported(
                    "qwen4_gdn_conv1d_silu_prefill_bf16".into(),
                ));
            }
            if !backend.nemochonk_gdp_prefill_wy_bf16(
                sc.gdp_out,
                state.gdp[gdp_idx].recur,
                state.gdp[gdp_idx].recur,
                conv_out_bf16,
                a_dst,
                b_dst,
                gdp.a_log,
                gdp.dt_bias,
                sc.gdp_qkv,
                cfg.gdp_heads,
                cfg.gdp_householder,
                decay_lb,
                rows,
                stream,
            )? {
                return Err(smalltide_core::SmallTideError::Unsupported(
                    "nemochonk_gdp_prefill_wy_bf16".into(),
                ));
            }
        }
    } else {
        if rows > 64
            && (mix_pq.fp8.is_some()
                || mix_pq.bf16.is_some()
                || sc_pq.fp8.is_some()
                || sc_pq.bf16.is_some())
        {
            nc_run_extra_projs(backend, extra_projs, sc_pq, rows, stream)?;
            let mut mix_fp8: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)> =
                Vec::with_capacity(2);
            let mut fp8_k = 0usize;
            let mut mix_other: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
            for (w, y) in [
                (&gdp.wqkv, sc.gdp_qkv),
                (&gdp.wo_gate, sc.gdp_z),
                (&gdp.w_decay, a_dst),
                (&gdp.w_beta, b_dst),
            ] {
                if let NemoChonkLinearWeight::Fp8 {
                    w: wbuf,
                    scales,
                    n_rows,
                    k_cols,
                } = *w
                {
                    if mix_pq.fp8.is_some()
                        && n_rows >= 16
                        && k_cols % 32 == 0
                        && (mix_fp8.is_empty() || fp8_k == k_cols)
                    {
                        fp8_k = k_cols;
                        mix_fp8.push((y, wbuf, scales, n_rows, false));
                        continue;
                    }
                }
                mix_other.push((w, sc.x_mix, y));
            }
            if !mix_fp8.is_empty() {
                let (x8, xsc) = mix_pq.fp8.unwrap();
                if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                    x8, xsc, &mix_fp8, rows, fp8_k, stream,
                )? {
                    return Err(smalltide_core::SmallTideError::Unsupported(
                        "gemm_fp8_prequant_multi_rows_out_fmt(gdp)".into(),
                    ));
                }
            }
            nc_run_bf16_shared_projs(backend, &mix_other, mix_pq, rows, stream)?;
        } else {
            let mut projs: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> =
                Vec::with_capacity(4 + extra_projs.len());
            projs.extend_from_slice(extra_projs);
            projs.push((&gdp.wqkv, sc.x_mix, sc.gdp_qkv));
            projs.push((&gdp.wo_gate, sc.x_mix, sc.gdp_z));
            projs.push((&gdp.w_decay, sc.x_mix, a_dst));
            projs.push((&gdp.w_beta, sc.x_mix, b_dst));
            matmul_multi_rows(backend, &projs, rows, stream)?;
        }
        if fork_after_proj {
            backend.auto_graph_fork(stream);
        }

        if is_verify {
            let v = sc.verify.as_ref().expect("verify scratch");
            if let Some((branch_split, _)) = tree {
                backend.nemochonk_gdn_conv1d_silu_tree(
                    sc.gdp_qkv,
                    state.gdp[gdp_idx].conv,
                    Some(state.gdp[gdp_idx].conv),
                    Some(v.gdp_conv_hist[gdp_idx]),
                    gdp.conv1d_w,
                    conv_dim,
                    rows,
                    branch_split,
                    stream,
                )?;
                backend.nemochonk_gdp_recurrent_tree(
                    sc.gdp_out,
                    state.gdp[gdp_idx].recur,
                    v.gdp_state_anchor[gdp_idx],
                    Some(v.gdp_recur_snap[gdp_idx]),
                    sc.gdp_qkv,
                    a_dst,
                    b_dst,
                    gdp.a_log,
                    gdp.dt_bias,
                    Some(v.gdp_verify_qkv[gdp_idx]),
                    None,
                    None,
                    cfg.gdp_heads,
                    cfg.gdp_householder,
                    decay_lb,
                    rows,
                    branch_split,
                    stream,
                )?;
            } else {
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
            }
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
    }

    if rows > 64 && nc_fused_rms_quant_enabled() && backend.supports_nemochonk_norm_fp8() {
        if let NemoChonkLinearWeight::Fp8 {
            w,
            scales,
            n_rows,
            k_cols,
        } = gdp.wo
        {
            let out_dim = cfg.gdp_out_dim();
            if n_rows >= 16 && k_cols % 32 == 0 && k_cols == out_dim {
                // `sc.gdp_qkv` is completely dead after `conv1d`/`prefill_wy` and 44x larger than FP8+scales.
                if let Some((x8, xsc)) = nc_fp8_only_subbufs(sc.gdp_qkv, rows, out_dim) {
                    backend.nemochonk_gdp_rmsnorm_gated_fp8(
                        x8,
                        xsc,
                        sc.gdp_out,
                        sc.gdp_z,
                        gdp.o_norm_w,
                        cfg.gdp_heads,
                        cfg.gdp_v_dim,
                        rows,
                        cfg.norm_eps,
                        stream,
                    )?;
                    if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        x8,
                        xsc,
                        &[(sc.u_mix, w, scales, n_rows, subout_bf16)],
                        rows,
                        k_cols,
                        stream,
                    )? {
                        return Err(smalltide_core::SmallTideError::Unsupported(
                            "gemm_fp8_prequant_multi_rows_out_fmt(gdp_wo)".into(),
                        ));
                    }
                    return Ok(subout_bf16);
                }
            }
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
    if rows > 64 && subout_bf16 {
        if let NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. } = gdp.wo {
            if n_rows % 128 == 0
                && k_cols % 32 == 0
                && backend.gemm_bf16_rows_bf16_out(
                    sc.u_mix, sc.gdp_out, w, rows, n_rows, k_cols, stream,
                )?
            {
                return Ok(true);
            }
        }
    }
    gdp.wo
        .matmul_rows(backend, sc.u_mix, sc.gdp_out, rows, stream)?;
    Ok(false)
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
    doorbell: Option<(u64, DeviceBuf)>,
    pre_recorded_route_event: bool,
    watch_this: bool,
    stream: Stream,
) -> Result<()> {
    finish_routed_moe_experts_impl(
        backend,
        cfg,
        pager,
        sc,
        moe_layer_idx,
        routed_norm_w,
        fused_router_biases,
        rows,
        doorbell,
        pre_recorded_route_event,
        watch_this,
        None,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn finish_routed_moe_and_up_proj<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    pager: &mut TideExpertPager<B>,
    sc: &NemoChonkScratch<B>,
    moe_layer_idx: usize,
    routed_norm_w: DeviceBuf,
    up_proj: &NemoChonkLinearWeight,
    fused_router_biases: Option<DeviceBuf>,
    rows: usize,
    doorbell: Option<(u64, DeviceBuf)>,
    pre_recorded_route_event: bool,
    watch_this: bool,
    out_bf16: bool,
    stream: Stream,
) -> Result<()> {
    let latent = cfg.moe_latent_dim;
    let fp8_pq = if rows > 64 && nc_fused_rms_quant_enabled() && backend.supports_nemochonk_norm_fp8()
    {
        if let NemoChonkLinearWeight::Fp8 {
            w,
            scales,
            n_rows,
            k_cols,
        } = *up_proj
        {
            if n_rows >= 16 && k_cols % 32 == 0 && k_cols == latent {
                nc_fp8_only_subbufs(sc.moe_z_norm, rows, latent)
                    .map(|(x8, xsc)| (x8, xsc, w, scales, n_rows, k_cols))
            } else {
                None
            }
        } else {
            None
        }
    } else {
        None
    };
    finish_routed_moe_experts_impl(
        backend,
        cfg,
        pager,
        sc,
        moe_layer_idx,
        routed_norm_w,
        fused_router_biases,
        rows,
        doorbell,
        pre_recorded_route_event,
        watch_this,
        fp8_pq.map(|(x8, xsc, ..)| (x8, xsc)),
        stream,
    )?;
    if let Some((x8, xsc, w, scales, n_rows, k_cols)) = fp8_pq {
        if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
            x8,
            xsc,
            &[(sc.u_routed, w, scales, n_rows, out_bf16)],
            rows,
            k_cols,
            stream,
        )? {
            return Err(smalltide_core::SmallTideError::Unsupported(
                "gemm_fp8_prequant_multi_rows_out_fmt(moe_up_proj)".into(),
            ));
        }
        Ok(())
    } else if out_bf16 {
        if let NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. } = *up_proj {
            if backend.gemm_bf16_rows_bf16_out(
                sc.u_routed, sc.moe_z_norm, w, rows, n_rows, k_cols, stream,
            )? {
                return Ok(());
            }
        }
        Err(smalltide_core::SmallTideError::Unsupported(
            "gemm_bf16_rows_bf16_out(moe_up_proj)".into(),
        ))
    } else {
        up_proj.matmul_rows(backend, sc.u_routed, sc.moe_z_norm, rows, stream)
    }
}

#[allow(clippy::too_many_arguments)]
fn finish_routed_moe_experts_impl<B: ComputeBackend>(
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
    fp8_out: Option<(DeviceBuf, DeviceBuf)>,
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
        if let Some((x8, xsc)) = fp8_out {
            backend.nemochonk_moe_reduce_norm_fp8(
                x8,
                xsc,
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
        } else {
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
        }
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
    if let Some((x8, xsc)) = fp8_out {
        backend.nemochonk_moe_reduce_norm_fp8(
            x8,
            xsc,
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
    } else {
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
    }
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
        None,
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
        None,
        stream,
    )
}

/// Wave 15B-2 2-branch beam tree speculative verification forward pass (`m_rows <= 8`).
/// Expects `sc.emb_in[0..m_rows]` to already be populated on GPU (`[anchor, A1..A_kA, B1..B_kB]`).
/// Saves `S_anchor` into `sc.verify.gdp_state_anchor`, Branch A final recurrent state into
/// `sc.verify.gdp_recur_snap`, Branch A final conv state into `state.gdp[i].conv`, and
/// `[0..m_rows]` post-`final_norm` hidden states into `sc.verify.verify_trunk_h`.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_forward_tree_verify<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &NemoChonkScratch<B>,
    m_rows: usize,
    branch_split: usize,
    tree_mask_packed: u64,
    stream: Stream,
) -> Result<()> {
    assert!(
        m_rows <= 8 && branch_split >= 2 && branch_split <= m_rows,
        "invalid tree verify shape m_rows={m_rows}, branch_split={branch_split}"
    );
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
        m_rows,
        0,
        true,
        Some((branch_split, tree_mask_packed)),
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
    tree: Option<(usize, u64)>,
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
        && rows <= 8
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
        // Keep tree and linear verify graphs strictly separated. Ping-pong buffer ID keying
        // (`SMALLTIDE_NC_GRAPH_TAG_PINGPONG=1`) doubles linear verify graph count (hurting short
        // C=1 decodes with extra eager steps + `cuGraphInstantiateWithFlags`), while off updates
        // only ~33 GDP nodes on full-accept ping-pong swap steps.
        if let Some(g0) = state.gdp.first() {
            let tag = if tree.is_some() {
                g0.recur.id ^ 0x5452_4545_0000_0000
            } else if nc_graph_tag_pingpong_enabled() {
                g0.recur.id
            } else {
                0x4c49_4e45_0000_0000
            };
            backend.tag_auto_graph(stream, tag);
        }
    }
    let bf16_streams =
        nc_bf16_streams_enabled() && (h & 3) == 0 && backend.supports_nemochonk_bf16_streams();
    let fused_rms_quant_fp8 = bf16_streams
        && nc_fused_rms_quant_enabled()
        && rows > 64
        && (h & 31) == 0
        && h <= 3072
        && weights.precision != DensePrecision::Bf16
        && backend.supports_nemochonk_fused_rms_quant();
    let fused_rms_quant_bf16 = bf16_streams
        && nc_fused_rms_quant_enabled()
        && rows > 64
        && (h & 31) == 0
        && h <= 3072
        && weights.precision == DensePrecision::Bf16
        && backend.supports_nemochonk_fused_rms_quant_bf16();
    let subout_bf16 = (fused_rms_quant_fp8
        && nc_subout_bf16_enabled()
        && backend.supports_nemochonk_subout_bf16())
        || (fused_rms_quant_bf16
            && nc_subout_bf16_enabled()
            && backend.supports_nemochonk_fused_w1_relu2_bf16_dense());
    let fused_w1_relu2_bf16 = (fused_rms_quant_fp8
        && nc_fused_w1_relu2_bf16_enabled()
        && backend.supports_nemochonk_fused_w1_relu2_bf16())
        || (fused_rms_quant_bf16
            && nc_fused_w1_relu2_bf16_enabled()
            && backend.supports_nemochonk_fused_w1_relu2_bf16_dense());
    nc_repeat_hc(backend, bf16_streams, sc.streams, sc.emb_in, rows, cfg.num_residuals, h, stream)?;

    let mut mix_pq = NcPreQuant::default();
    let mut sc_pq = NcPreQuant::default();

    // Prime block 0's pre-mixer read (all subsequent reads fuse directly with the preceding wide_write!).
    if let Some(bw0) = weights.blocks.first() {
        if let NemoChonkFfnWeights::ShortcutMoe(ref moe0) = bw0.ffn {
            nc_wide_read_dual_rmsnorm(
                backend,
                bf16_streams,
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
            nc_wide_read_rmsnorm(
                backend,
                bf16_streams,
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
        let u_mix_bf16 = match bw.mixer {
            NemoChonkMixerWeights::Gdp(ref gdp) => run_gdp_single_pq(
                backend,
                cfg,
                gdp,
                bw.spec.mixer_type_idx,
                state,
                sc,
                extra_slice,
                mix_pq,
                sc_pq,
                subout_bf16,
                rows,
                is_verify,
                parallel_routed,
                tree,
                stream,
            )?,
            NemoChonkMixerWeights::Dsa(ref dsa) => run_dsa_mqa_single_pq(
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
                mix_pq,
                sc_pq,
                subout_bf16,
                pos0,
                rows,
                parallel_routed,
                tree,
                stream,
            )?,
        };
        mix_pq = NcPreQuant::default();
        sc_pq = NcPreQuant::default();

        // ---- Step 3: Optional Dense FFN or Shortcut MoE + Shared Expert ----
        // Fuse mixer's `wide_write` directly with FFN's `wide_read_rmsnorm` (when FFN exists),
        // and carry the final pending wide_write of this block to fuse with block `bi + 1` (or final readout)!
        let (pend_u1, pend_u2, pend_gamma, pend_w, pend_u_bf16) = match bw.ffn {
            NemoChonkFfnWeights::None => (
                sc.u_mix,
                None,
                bw.attn_conn.write_gamma,
                bw.attn_conn.write_w,
                u_mix_bf16,
            ),
            NemoChonkFfnWeights::Dense(ref ffn) => {
                let w1_fp8_pq = if fused_rms_quant_fp8 {
                    match ffn.w1 {
                        NemoChonkLinearWeight::Fp8 {
                            w,
                            scales,
                            n_rows,
                            k_cols,
                        } if n_rows >= 16 && k_cols == h => {
                            nc_fp8_only_subbufs(sc.x_ffn, rows, h)
                                .map(|(x8, xsc)| (x8, xsc, w, scales, n_rows, k_cols))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let w1_bf16_pq = if fused_rms_quant_bf16 {
                    match ffn.w1 {
                        NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. }
                            if n_rows >= 16 && k_cols == h && k_cols % 32 == 0 =>
                        {
                            nc_bf16_only_subbufs(sc.x_ffn, rows, h)
                                .map(|xb| (xb, w, n_rows, k_cols))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let ffn_out_bf16 = if let Some((x8, xsc, w, scales, n_rows, k_cols)) = w1_fp8_pq {
                    nc_wide_write_read_rmsnorm_quant_bf16s_u(
                        backend,
                        None,
                        Some((x8, xsc)),
                        None,
                        sc.streams,
                        sc.u_mix,
                        None,
                        u_mix_bf16,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        ffn.conn.read_alpha,
                        ffn.ffn_norm_w,
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    nc_run_fp8_pq_ffn(
                        backend,
                        sc.ffn_inter,
                        sc.u_ffn,
                        x8,
                        xsc,
                        w,
                        scales,
                        n_rows,
                        k_cols,
                        &ffn.w2,
                        rows,
                        cfg.clamp_scale,
                        fused_w1_relu2_bf16,
                        subout_bf16,
                        "dense",
                        stream,
                    )?
                } else if let Some((xb, w, n_rows, k_cols)) = w1_bf16_pq {
                    nc_wide_write_read_rmsnorm_quant_bf16s_u(
                        backend,
                        None,
                        None,
                        Some(xb),
                        sc.streams,
                        sc.u_mix,
                        None,
                        u_mix_bf16,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        ffn.conn.read_alpha,
                        ffn.ffn_norm_w,
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    nc_run_bf16_pq_ffn(
                        backend,
                        sc.ffn_inter,
                        sc.u_ffn,
                        xb,
                        w,
                        n_rows,
                        k_cols,
                        &ffn.w2,
                        rows,
                        cfg.clamp_scale,
                        fused_w1_relu2_bf16,
                        subout_bf16,
                        "dense_bf16",
                        stream,
                    )?
                } else {
                    if u_mix_bf16 {
                        backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
                            Some(sc.x_ffn),
                            None,
                            None,
                            sc.streams,
                            sc.u_mix,
                            None,
                            bw.attn_conn.write_gamma,
                            bw.attn_conn.write_w,
                            ffn.conn.read_alpha,
                            ffn.ffn_norm_w,
                            rows,
                            h,
                            cfg.norm_eps,
                            stream,
                        )?;
                    } else {
                        nc_wide_write_read_rmsnorm(
                            backend,
                            bf16_streams,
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
                    }
                    if rows <= sparse_w2_max_rows() && ffn.w2.is_neuron_major() {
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
                        nc_ffn_relu2_w2(
                            backend,
                            &ffn.w1,
                            &ffn.w2,
                            sc.u_ffn,
                            sc.ffn_inter,
                            sc.x_ffn,
                            rows,
                            cfg.clamp_scale,
                            stream,
                        )?;
                    }
                    false
                };
                (
                    sc.u_ffn,
                    None,
                    ffn.conn.write_gamma,
                    ffn.conn.write_w,
                    ffn_out_bf16,
                )
            }
            NemoChonkFfnWeights::ShortcutMoe(ref moe) => {
                let sw1_fp8_pq = if fused_rms_quant_fp8 {
                    match moe.shared_w1 {
                        NemoChonkLinearWeight::Fp8 {
                            w,
                            scales,
                            n_rows,
                            k_cols,
                        } if n_rows >= 16 && k_cols == h => {
                            nc_fp8_only_subbufs(sc.x_ffn, rows, h)
                                .map(|(x8, xsc)| (x8, xsc, w, scales, n_rows, k_cols))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let sw1_bf16_pq = if fused_rms_quant_bf16 {
                    match moe.shared_w1 {
                        NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. }
                            if n_rows >= 16 && k_cols == h && k_cols % 32 == 0 =>
                        {
                            nc_bf16_only_subbufs(sc.x_ffn, rows, h)
                                .map(|xb| (xb, w, n_rows, k_cols))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let mut moe_out_bf16 = false;
                if let Some((x8, xsc, ..)) = sw1_fp8_pq {
                    nc_wide_write_read_rmsnorm_quant_bf16s_u(
                        backend,
                        None,
                        Some((x8, xsc)),
                        None,
                        sc.streams,
                        sc.u_mix,
                        None,
                        u_mix_bf16,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        moe.ffn_conn.read_alpha,
                        moe.ffn_norm_w,
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                } else if let Some((xb, ..)) = sw1_bf16_pq {
                    nc_wide_write_read_rmsnorm_quant_bf16s_u(
                        backend,
                        None,
                        None,
                        Some(xb),
                        sc.streams,
                        sc.u_mix,
                        None,
                        u_mix_bf16,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        moe.ffn_conn.read_alpha,
                        moe.ffn_norm_w,
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                } else if u_mix_bf16 {
                    backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
                        Some(sc.x_ffn),
                        None,
                        None,
                        sc.streams,
                        sc.u_mix,
                        None,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        moe.ffn_conn.read_alpha,
                        moe.ffn_norm_w,
                        rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                } else {
                    nc_wide_write_read_rmsnorm(
                        backend,
                        bf16_streams,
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
                }
                let sparse_w2 = rows <= sparse_w2_max_rows() && moe.shared_w2.is_neuron_major();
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
                    if rows > 64 {
                        if let Some((x8, xsc, w, scales, n_rows, k_cols)) = sw1_fp8_pq {
                            let up_fp8_pq_ok = nc_fused_rms_quant_enabled()
                                && backend.supports_nemochonk_norm_fp8()
                                && matches!(moe.up_proj, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols % 32 == 0 && k_cols == cfg.moe_latent_dim)
                                && nc_fp8_only_subbufs(sc.moe_z_norm, rows, cfg.moe_latent_dim).is_some();
                            let want_moe_bf16 = subout_bf16 && up_fp8_pq_ok;
                            moe_out_bf16 = nc_run_fp8_pq_ffn(
                                backend,
                                sc.ffn_inter,
                                sc.u_ffn,
                                x8,
                                xsc,
                                w,
                                scales,
                                n_rows,
                                k_cols,
                                &moe.shared_w2,
                                rows,
                                cfg.clamp_scale,
                                fused_w1_relu2_bf16,
                                want_moe_bf16,
                                "shared",
                                stream,
                            )?;
                        } else if let Some((xb, w, n_rows, k_cols)) = sw1_bf16_pq {
                            let up_bf16_out_ok = matches!(moe.up_proj, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows % 128 == 0 && k_cols % 32 == 0);
                            let want_moe_bf16 = subout_bf16 && up_bf16_out_ok;
                            moe_out_bf16 = nc_run_bf16_pq_ffn(
                                backend,
                                sc.ffn_inter,
                                sc.u_ffn,
                                xb,
                                w,
                                n_rows,
                                k_cols,
                                &moe.shared_w2,
                                rows,
                                cfg.clamp_scale,
                                fused_w1_relu2_bf16,
                                want_moe_bf16,
                                "shared_bf16",
                                stream,
                            )?;
                        } else {
                            moe.shared_w1
                                .matmul_rows(backend, sc.ffn_inter, sc.x_ffn, rows, stream)?;
                            nc_w2_from_relu2(
                                backend,
                                &moe.shared_w2,
                                sc.u_ffn,
                                sc.ffn_inter,
                                moe.shared_w1.n_rows(),
                                rows,
                                cfg.clamp_scale,
                                stream,
                            )?;
                        }
                        if parallel_routed {
                            backend.auto_graph_branch(stream);
                            finish_routed_moe_and_up_proj(
                                backend,
                                cfg,
                                pager,
                                sc,
                                moe.moe_layer_idx,
                                moe.routed_norm_w,
                                &moe.up_proj,
                                if gpu_self_contained || rows > 16 { Some(moe.router_biases) } else { None },
                                rows,
                                doorbell_step,
                                early_route_recorded,
                                watch_this,
                                moe_out_bf16,
                                stream,
                            )?;
                            backend.auto_graph_join(stream);
                        } else {
                            finish_routed_moe_and_up_proj(
                                backend,
                                cfg,
                                pager,
                                sc,
                                moe.moe_layer_idx,
                                moe.routed_norm_w,
                                &moe.up_proj,
                                if gpu_self_contained || rows > 16 { Some(moe.router_biases) } else { None },
                                rows,
                                doorbell_step,
                                early_route_recorded,
                                watch_this,
                                moe_out_bf16,
                                stream,
                            )?;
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
                }
                (
                    sc.u_ffn,
                    Some(sc.u_routed),
                    moe.ffn_conn.write_gamma,
                    moe.ffn_conn.write_w,
                    moe_out_bf16,
                )
            }
        };

        // ---- Step 4: Flush this block's wide_write FUSED with next block's read (or final readout!) ----
        if let Some(next_bw) = weights.blocks.get(bi + 1) {
            let mut next_a_f32 = Some(sc.x_mix);
            let mut next_a_fp8 = None;
            let mut next_a_bf16 = None;
            if fused_rms_quant_fp8 {
                match next_bw.mixer {
                    NemoChonkMixerWeights::Gdp(ref gdp) => {
                        let fp8_ok = matches!(gdp.wqkv, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h)
                            && matches!(gdp.wo_gate, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h);
                        let bf16_ok = matches!(gdp.w_decay, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h)
                            && matches!(gdp.w_beta, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h);
                        if fp8_ok {
                            if bf16_ok && rows >= 256 && h % 32 == 0 && backend.supports_gemm_bf16w_fp8x() {
                                if let Some((x8, xsc)) = nc_fp8_only_subbufs(sc.x_mix, rows, h) {
                                    next_a_f32 = None;
                                    next_a_fp8 = Some((x8, xsc));
                                    next_a_bf16 = None;
                                }
                            } else if bf16_ok {
                                if let Some((x8, xsc, xb)) = nc_quant_subbufs(sc.x_mix, rows, h) {
                                    next_a_f32 = None;
                                    next_a_fp8 = Some((x8, xsc));
                                    next_a_bf16 = Some(xb);
                                }
                            } else if let Some((x8, xsc, _)) = nc_quant_subbufs(sc.x_ffn, rows, h) {
                                // Keep `sc.x_mix` FP32 intact for F32 `w_decay`/`w_beta`; stash FP8 in dead `sc.x_ffn`.
                                next_a_f32 = Some(sc.x_mix);
                                next_a_fp8 = Some((x8, xsc));
                                next_a_bf16 = None;
                            }
                        }
                    }
                    NemoChonkMixerWeights::Dsa(ref dsa) => {
                        let fp8_ok = matches!(dsa.wq, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h)
                            && matches!(dsa.wk, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h)
                            && matches!(dsa.wv, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h);
                        let idx_bf16 = dsa.indexer.as_ref().map_or(false, |idx| {
                            matches!(idx.wk, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h)
                        });
                        if fp8_ok {
                            // Keep `sc.x_mix` FP32 intact for DSA `q_ln` & `weights_proj`; stash FP8/BF16 in dead `sc.x_ffn`!
                            if let Some((x8, xsc, xb)) = nc_quant_subbufs(sc.x_ffn, rows, h) {
                                next_a_f32 = Some(sc.x_mix);
                                next_a_fp8 = Some((x8, xsc));
                                next_a_bf16 = idx_bf16.then_some(xb);
                            }
                        }
                    }
                }
            } else if fused_rms_quant_bf16 {
                match next_bw.mixer {
                    NemoChonkMixerWeights::Gdp(ref gdp) => {
                        let bf16_ok = matches!(gdp.wqkv, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                            && matches!(gdp.wo_gate, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                            && matches!(gdp.w_decay, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h && k_cols % 32 == 0)
                            && matches!(gdp.w_beta, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h && k_cols % 32 == 0);
                        if bf16_ok {
                            if let Some(xb) = nc_bf16_only_subbufs(sc.x_mix, rows, h) {
                                next_a_f32 = None;
                                next_a_bf16 = Some(xb);
                            }
                        }
                    }
                    NemoChonkMixerWeights::Dsa(ref dsa) => {
                        let bf16_ok = matches!(dsa.wq, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                            && matches!(dsa.wk, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                            && matches!(dsa.wv, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0);
                        if bf16_ok {
                            // Keep `sc.x_mix` FP32 intact for DSA `q_ln` & `weights_proj`; stash BF16 in dead `sc.x_ffn`!
                            if let Some(xb) = nc_bf16_only_subbufs(sc.x_ffn, rows, h) {
                                next_a_f32 = Some(sc.x_mix);
                                next_a_bf16 = Some(xb);
                            }
                        }
                    }
                }
            }
            if let NemoChonkFfnWeights::ShortcutMoe(ref next_moe) = next_bw.ffn {
                let mut next_b_f32 = Some(sc.x_sc);
                let mut next_b_fp8 = None;
                let mut next_b_bf16 = None;
                if fused_rms_quant_fp8 {
                    let fp8_ok = matches!(next_moe.down_proj, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h);
                    let bf16_ok = matches!(next_moe.gate, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h);
                    if fp8_ok && bf16_ok {
                        if rows >= 256 && h % 32 == 0 && backend.supports_gemm_bf16w_fp8x() {
                            if let Some((sc8, scs)) = nc_fp8_only_subbufs(sc.x_sc, rows, h) {
                                next_b_f32 = None;
                                next_b_fp8 = Some((sc8, scs));
                                next_b_bf16 = None;
                            }
                        } else if let Some((sc8, scs, scb)) = nc_quant_subbufs(sc.x_sc, rows, h) {
                            next_b_f32 = None;
                            next_b_fp8 = Some((sc8, scs));
                            next_b_bf16 = Some(scb);
                        }
                    }
                } else if fused_rms_quant_bf16 {
                    let bf16_ok = matches!(next_moe.down_proj, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                        && matches!(next_moe.gate, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h && k_cols % 32 == 0);
                    if bf16_ok {
                        if let Some(scb) = nc_bf16_only_subbufs(sc.x_sc, rows, h) {
                            next_b_f32 = None;
                            next_b_bf16 = Some(scb);
                        }
                    }
                }
                if next_a_fp8.is_some() || next_b_fp8.is_some() || next_a_bf16.is_some() || next_b_bf16.is_some() {
                    nc_wide_write_read_dual_rmsnorm_quant_bf16s_u(
                        backend,
                        next_a_f32,
                        next_a_fp8,
                        next_a_bf16,
                        next_b_f32,
                        next_b_fp8,
                        next_b_bf16,
                        sc.streams,
                        pend_u1,
                        pend_u2,
                        pend_u_bf16,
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
                    mix_pq = NcPreQuant {
                        fp8: next_a_fp8,
                        bf16: next_a_bf16,
                    };
                    sc_pq = NcPreQuant {
                        fp8: next_b_fp8,
                        bf16: next_b_bf16,
                    };
                } else if pend_u_bf16 {
                    backend.nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s_ubf16(
                        Some(sc.x_mix),
                        None,
                        None,
                        Some(sc.x_sc),
                        None,
                        None,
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
                    nc_wide_write_read_dual_rmsnorm(
                        backend,
                        bf16_streams,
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
                }
            } else if next_a_fp8.is_some() || next_a_bf16.is_some() {
                nc_wide_write_read_rmsnorm_quant_bf16s_u(
                    backend,
                    next_a_f32,
                    next_a_fp8,
                    next_a_bf16,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_u_bf16,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    next_bw.attn_norm_w,
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
                mix_pq = NcPreQuant {
                    fp8: next_a_fp8,
                    bf16: next_a_bf16,
                };
            } else if pend_u_bf16 {
                backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
                    Some(sc.x_mix),
                    None,
                    None,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    next_bw.attn_norm_w,
                    rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
            } else {
                nc_wide_write_read_rmsnorm(
                    backend,
                    bf16_streams,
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
        } else if pend_u_bf16 {
            backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
                Some(sc.final_h),
                None,
                None,
                sc.streams,
                pend_u1,
                pend_u2,
                pend_gamma,
                pend_w,
                weights.readout_alpha,
                weights.final_norm_w,
                rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        } else {
            nc_wide_write_read_rmsnorm(
                backend,
                bf16_streams,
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
        nc_wide_read_rmsnorm(
            backend,
            bf16_streams,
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
        let lr = compute_logits_rows.min(rows).min(NC_BATCH_SPEC_MAX_ROWS);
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
                    nc_ffn_relu2_w2(
                        backend, &ffn.w1, &ffn.w2, sc.u_ffn, sc.ffn_inter, sc.x_ffn, rows, cfg.clamp_scale, stream,
                    )?;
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
                    let mut fused_rn_done = false;
                    if rows > 64
                        && nc_fused_rms_quant_enabled()
                        && backend.supports_nemochonk_norm_fp8()
                    {
                        if let NemoChonkLinearWeight::Fp8 {
                            w,
                            scales,
                            n_rows,
                            k_cols,
                        } = moe.up_proj
                        {
                            if n_rows >= 16 && k_cols % 32 == 0 && k_cols == latent {
                                if let Some((x8, xsc)) =
                                    nc_fp8_only_subbufs(sc.moe_z_norm, rows, latent)
                                {
                                    backend.nemochonk_moe_reduce_norm_fp8(
                                        x8,
                                        xsc,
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
                                    if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                                        x8,
                                        xsc,
                                        &[(sc.u_routed, w, scales, n_rows, false)],
                                        rows,
                                        k_cols,
                                        stream,
                                    )? {
                                        return Err(smalltide_core::SmallTideError::Unsupported(
                                            "gemm_fp8_prequant_multi_rows_out_fmt(moe_up_proj_lm)"
                                                .into(),
                                        ));
                                    }
                                    fused_rn_done = true;
                                }
                            }
                        }
                    }
                    if !fused_rn_done {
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
                    }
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
                    nc_ffn_relu2_w2(
                        backend, &moe.shared_w1, &moe.shared_w2, sc.u_ffn, sc.ffn_inter, sc.x_ffn, rows, cfg.clamp_scale, stream,
                    )?;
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
                        let lr = compute_logits_rows.min(rows).min(NC_BATCH_SPEC_MAX_ROWS);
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
        let lr = compute_logits_rows.min(total_rows).min(NC_BATCH_SPEC_MAX_ROWS);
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
    let v = sc.verify.as_mut().expect("verify scratch");
    nemochonk_commit_or_rollback_verify_with(
        backend, cfg, weights, kv_pool, state, v, pos0, verify_rows, keep_rows, stream,
    )
}

/// Same as [`nemochonk_commit_or_rollback_verify_with`], also folding an optional
/// `pending_mtp_h` copy (`keep_rows * hidden`) into the same `vec_copy_batch` launch as
/// `last_trunk_h` (and the 32 GDP conv copies on partial accept). Eliminating the separate
/// conditional `vec_copy(pending_mtp_h)` keeps `C=1` AutoGraph shapes identical across
/// `accepted_drafts == 0` and `accepted_drafts > 0` partial-accept steps.
#[allow(clippy::too_many_arguments)]
pub(crate) fn nemochonk_commit_or_rollback_verify_with_mtp_copy<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    kv_pool: &mut Fp8KvPool<B>,
    state: &mut NemoChonkSeqState<B>,
    v: &mut NemoChonkVerifyScratch<B>,
    pos0: usize,
    verify_rows: usize,
    keep_rows: usize,
    copy_pending_mtp_h: bool,
    stream: Stream,
) -> Result<()> {
    assert!(keep_rows >= 1 && keep_rows <= verify_rows);
    let h = cfg.hidden_size;
    let conv_dim = cfg.gdp_conv_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);

    let mut copies: Vec<(DeviceBuf, DeviceBuf, usize)> =
        Vec::with_capacity(if keep_rows < verify_rows { state.gdp.len() + 2 } else { 2 });
    copies.push((
        state.last_trunk_h,
        v.verify_trunk_h.slice((keep_rows - 1) * h * 4, h * 4),
        h,
    ));
    if copy_pending_mtp_h {
        copies.push((state.pending_mtp_h, v.verify_trunk_h, keep_rows * h));
    }

    if keep_rows == verify_rows {
        for (g, snap) in state.gdp.iter_mut().zip(v.gdp_recur_snap.iter_mut()) {
            std::mem::swap(&mut g.recur, snap);
        }
        backend.vec_copy_batch(&copies, stream)?;
    } else {
        for (i, g) in state.gdp.iter().enumerate() {
            copies.push((
                g.conv,
                v.gdp_conv_hist[i].slice(keep_rows * conv_dim * 4, 3 * conv_dim * 4),
                3 * conv_dim,
            ));
        }
        backend.vec_copy_batch(&copies, stream)?;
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

    state.has_last_trunk_h = true;
    state.pos = pos0 + keep_rows;
    state.truncate_pages_to(state.pos.max(state.mtp_pos), kv_pool, stream)?;
    Ok(())
}

/// Batched multi-lane commit/rollback after speculative batch verify:
/// - Full-accept lanes (`keep_rows == verify_rows`) swap GDP recurrent pointers (`0.000 ms`,
///   zero rollback kernel launch).
/// - All `last_trunk_h`, `pending_mtp_h`, and rejected-lane GDP `conv` copies across the entire
///   batch are coalesced into shared `vec_copy_batch` launches (48 items/launch instead of ~16
///   separate launches at `C=8`).
/// - Rejected lanes (`keep_rows < verify_rows`) launch one `nemochonk_gdp_recurrent_rollback_batch`
///   per rejected lane (the kernel's `GdpRollbackArgs` holds max 32 layers = 1 lane's 32 GDP layers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn nemochonk_commit_or_rollback_verify_batch<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    kv_pool: &mut Fp8KvPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    batch_verify: &mut [NemoChonkVerifyScratch<B>],
    items: &[(usize, usize, usize, usize)], // (lane_idx, pos0, verify_rows, keep_rows)
    copy_pending_mtp_h: bool,
    stream: Stream,
) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    let h = cfg.hidden_size;
    let conv_dim = cfg.gdp_conv_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);

    let mut copies: Vec<(DeviceBuf, DeviceBuf, usize)> =
        Vec::with_capacity(items.len() * (cfg.num_gdp_blocks + 2));
    let mut rejected: Vec<(usize, usize)> = Vec::new(); // (lane_idx, keep_rows)

    for &(lane_idx, _pos0, verify_rows, keep_rows) in items {
        assert!(keep_rows >= 1 && keep_rows <= verify_rows);
        let state = &mut lanes[lane_idx];
        let v = &mut batch_verify[lane_idx];
        copies.push((
            state.last_trunk_h,
            v.verify_trunk_h.slice((keep_rows - 1) * h * 4, h * 4),
            h,
        ));
        if copy_pending_mtp_h && keep_rows > 1 {
            copies.push((state.pending_mtp_h, v.verify_trunk_h, keep_rows * h));
        }
        if keep_rows == verify_rows {
            for (g, snap) in state.gdp.iter_mut().zip(v.gdp_recur_snap.iter_mut()) {
                std::mem::swap(&mut g.recur, snap);
            }
        } else {
            for (i, g) in state.gdp.iter().enumerate() {
                copies.push((
                    g.conv,
                    v.gdp_conv_hist[i].slice(keep_rows * conv_dim * 4, 3 * conv_dim * 4),
                    3 * conv_dim,
                ));
            }
            rejected.push((lane_idx, keep_rows));
        }
    }

    backend.vec_copy_batch(&copies, stream)?;

    if !rejected.is_empty() {
        let mut shared_weights = Vec::with_capacity(cfg.num_gdp_blocks);
        let mut gdp_indices = Vec::with_capacity(cfg.num_gdp_blocks);
        for bw in &weights.blocks {
            if let NemoChonkMixerWeights::Gdp(ref gdp) = bw.mixer {
                gdp_indices.push(bw.spec.mixer_type_idx);
                shared_weights.push((gdp.a_log, gdp.dt_bias));
            }
        }
        let n_gdp = gdp_indices.len();
        let mut lane_bufs: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)> =
            Vec::with_capacity(rejected.len() * n_gdp);
        for &(lane_idx, _keep_rows) in &rejected {
            let state = &lanes[lane_idx];
            let v = &batch_verify[lane_idx];
            for &gi in &gdp_indices {
                lane_bufs.push((
                    state.gdp[gi].recur,
                    v.gdp_verify_qkv[gi],
                    v.gdp_verify_a[gi],
                    v.gdp_verify_b[gi],
                ));
            }
        }
        let mut multi_lanes: Vec<(&[(DeviceBuf, DeviceBuf, DeviceBuf, DeviceBuf)], usize)> =
            Vec::with_capacity(rejected.len());
        for (i, &(_lane_idx, keep_rows)) in rejected.iter().enumerate() {
            multi_lanes.push((&lane_bufs[i * n_gdp..(i + 1) * n_gdp], keep_rows));
        }
        backend.nemochonk_gdp_recurrent_rollback_multi(
            &shared_weights,
            &multi_lanes,
            cfg.gdp_heads,
            cfg.gdp_householder,
            decay_lb,
            stream,
        )?;
    }

    for &(lane_idx, pos0, _verify_rows, keep_rows) in items {
        let state = &mut lanes[lane_idx];
        state.has_last_trunk_h = true;
        state.pos = pos0 + keep_rows;
        state.truncate_pages_to(state.pos.max(state.mtp_pos), kv_pool, stream)?;
    }
    Ok(())
}

/// Same as [`nemochonk_commit_or_rollback_verify`], operating on an explicit per-lane
/// [`NemoChonkVerifyScratch`] (used by batched MTP speculative verification).
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_commit_or_rollback_verify_with<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    kv_pool: &mut Fp8KvPool<B>,
    state: &mut NemoChonkSeqState<B>,
    v: &mut NemoChonkVerifyScratch<B>,
    pos0: usize,
    verify_rows: usize,
    keep_rows: usize,
    stream: Stream,
) -> Result<()> {
    assert!(keep_rows >= 1 && keep_rows <= verify_rows);
    let h = cfg.hidden_size;
    let conv_dim = cfg.gdp_conv_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);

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

/// Wave 15B-2 commit/rollback for a 2-branch beam tree verify step (`win_branch`: `0`=A, `1`=B).
/// - Branch A full accept (`win_branch == 0 && acc_drafts == k_a`): zero-copy ping-pong swap on
///   all 32 GDP recurrent states (`state.gdp[i].conv` already holds Branch A's final conv state!).
/// - Otherwise: reconstructs all 32 GDP conv states via `nemochonk_gdn_conv1d_commit_tree` and
///   replays `acc_drafts` winning steps from `gdp_state_anchor` in ONE batched launch.
/// - If `win_branch == 1 && acc_drafts > 0`: compacts Branch B KV/IK entries on all 8 DSA layers
///   from `[pos0 + branch_split .. +acc_drafts)` down to `[pos0 + 1 .. +acc_drafts)`.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_commit_tree_verify<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    state: &mut NemoChonkSeqState<B>,
    sc: &mut NemoChonkScratch<B>,
    pos0: usize,
    k_a: usize,
    branch_split: usize,
    win_branch: usize,
    acc_drafts: usize,
    stream: Stream,
) -> Result<()> {
    let v = sc.verify.as_mut().expect("verify scratch");
    assert!(win_branch <= 1 && branch_split == 1 + k_a);
    let h = cfg.hidden_size;
    let conv_dim = cfg.gdp_conv_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);
    let keep_rows = 1 + acc_drafts;

    if win_branch == 0 && acc_drafts == k_a {
        for (g, snap) in state.gdp.iter_mut().zip(v.gdp_recur_snap.iter_mut()) {
            std::mem::swap(&mut g.recur, snap);
        }
    } else {
        for (gi, g) in state.gdp.iter().enumerate() {
            backend.nemochonk_gdn_conv1d_commit_tree(
                g.conv,
                v.gdp_conv_hist[gi],
                conv_dim,
                win_branch,
                acc_drafts,
                branch_split,
                stream,
            )?;
        }
        let start_row = if win_branch == 0 { 1 } else { branch_split };
        let mut cb_layers = Vec::with_capacity(cfg.num_gdp_blocks);
        for bw in &weights.blocks {
            if let NemoChonkMixerWeights::Gdp(ref gdp) = bw.mixer {
                let gi = bw.spec.mixer_type_idx;
                cb_layers.push((
                    v.gdp_state_anchor[gi],
                    state.gdp[gi].recur,
                    v.gdp_verify_qkv[gi],
                    v.gdp_verify_a[gi],
                    v.gdp_verify_b[gi],
                    gdp.a_log,
                    gdp.dt_bias,
                ));
            }
        }
        backend.nemochonk_gdp_recurrent_tree_commit_batch(
            &cb_layers,
            cfg.gdp_heads,
            cfg.gdp_householder,
            decay_lb,
            start_row,
            acc_drafts,
            stream,
        )?;
    }

    if win_branch == 1 && acc_drafts > 0 {
        for di in 0..cfg.num_dsa_blocks {
            if kv_pool.bf16_mode {
                backend.nemochonk_dsa_kv_compact_bf16(
                    kv_pool.k_cache[di],
                    kv_pool.v_cache[di],
                    Some(ik_pool.ik_cache[di]),
                    state.page_table_gpu,
                    pos0,
                    branch_split,
                    acc_drafts,
                    stream,
                )?;
            } else {
                let (ik_c, ik_s) = if ik_pool.fp8_mode {
                    (Some(ik_pool.ik_cache[di]), Some(ik_pool.ik_scales[di]))
                } else {
                    (None, None)
                };
                backend.nemochonk_dsa_kv_compact_fp8(
                    kv_pool.k_cache[di],
                    kv_pool.k_scales[di],
                    kv_pool.v_cache[di],
                    kv_pool.v_scales[di],
                    ik_c,
                    ik_s,
                    state.page_table_gpu,
                    pos0,
                    branch_split,
                    acc_drafts,
                    stream,
                )?;
            }
        }
    }

    let win_last_row = if win_branch == 0 {
        acc_drafts
    } else {
        branch_split + acc_drafts - 1
    };
    backend.vec_copy(
        state.last_trunk_h,
        v.verify_trunk_h.slice(win_last_row * h * 4, h * 4),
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
    compute_logits: bool,
    stream: Stream,
) -> Result<()> {
    let rows = batch.len();
    if rows == 0 {
        return Ok(());
    }
    assert!(rows <= NC_BATCH_MAX_LANES && rows <= sc.max_rows);

    let h = cfg.hidden_size;
    let conv_dim = cfg.gdp_conv_dim();
    let gdp_v_tot = cfg.gdp_out_dim();
    let gdp_b_dim = cfg.gdp_beta_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);

    let q_dsa = cfg.n_q_heads * cfg.head_dim;
    let kv_dsa = cfg.n_kv_heads * cfg.head_dim;
    let iq_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;

    let mut pos_list = [0usize; NC_BATCH_MAX_LANES];
    let mut tok_list = [0u32; NC_BATCH_MAX_LANES];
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
    let bf16_streams =
        nc_bf16_streams_enabled() && (h & 3) == 0 && backend.supports_nemochonk_bf16_streams();
    nc_repeat_hc(backend, bf16_streams, sc.streams, sc.emb_in, rows, cfg.num_residuals, h, stream)?;

    if let Some(bw0) = weights.blocks.first() {
        if let NemoChonkFfnWeights::ShortcutMoe(ref moe0) = bw0.ffn {
            nc_wide_read_dual_rmsnorm(
                backend,
                bf16_streams,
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
            nc_wide_read_rmsnorm(
                backend,
                bf16_streams,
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

                if (2..=8).contains(&rows) {
                    let mut conv_states = [lanes[batch[0].0].gdp[gi].conv; 8];
                    let mut recur_states = [lanes[batch[0].0].gdp[gi].recur; 8];
                    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                        conv_states[b] = lanes[lane_idx].gdp[gi].conv;
                        recur_states[b] = lanes[lane_idx].gdp[gi].recur;
                    }
                    backend.qwen4_gdn_conv1d_silu_batch(
                        sc.gdp_qkv,
                        &conv_states[..rows],
                        sc.gdp_qkv,
                        gdp.conv1d_w,
                        conv_dim,
                        stream,
                    )?;
                    backend.nemochonk_gdp_recurrent_batch(
                        sc.gdp_out,
                        &recur_states[..rows],
                        sc.gdp_qkv,
                        sc.gdp_a,
                        sc.gdp_b,
                        gdp.a_log,
                        gdp.dt_bias,
                        cfg.gdp_heads,
                        cfg.gdp_householder,
                        decay_lb,
                        stream,
                    )?;
                } else {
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
                        dsa_kv_store_dispatch(
                            backend,
                            kv_pool,
                            ik_pool,
                            di,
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
                            dsa_indexer_topk_dispatch(
                                backend,
                                ik_pool,
                                di,
                                sc.dsa_scores,
                                sc.dsa_topk.slice(b * topk * 4, topk * 4),
                                sc.dsa_q_idx.slice(b * iq_dim * 4, iq_dim * 4),
                                sc.dsa_w_idx
                                    .slice(b * cfg.dsa_n_heads * 4, cfg.dsa_n_heads * 4),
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
                        dsa_kv_store_dispatch(
                            backend,
                            kv_pool,
                            ik_pool,
                            di,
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
                    dsa_mqa_attn_dispatch(
                        backend,
                        kv_pool,
                        di,
                        sc.dsa_out.slice(b * q_dsa * 4, q_dsa * 4),
                        sc.dsa_part_o,
                        sc.dsa_part_m,
                        sc.dsa_part_l,
                        sc.dsa_q.slice(b * q_dsa * 4, q_dsa * 4),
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
                nc_wide_write_read_rmsnorm(
                    backend,
                    bf16_streams,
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
                if rows <= sparse_w2_max_rows() && ffn.w2.is_neuron_major() {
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
                    nc_ffn_relu2_w2(
                        backend,
                        &ffn.w1,
                        &ffn.w2,
                        sc.u_ffn,
                        sc.ffn_inter,
                        sc.x_ffn,
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                }
                (sc.u_ffn, None, ffn.conn.write_gamma, ffn.conn.write_w)
            }
            NemoChonkFfnWeights::ShortcutMoe(ref moe) => {
                nc_wide_write_read_rmsnorm(
                    backend,
                    bf16_streams,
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
                let sparse_w2 = rows <= sparse_w2_max_rows() && moe.shared_w2.is_neuron_major();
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
                } else if rows > 64 {
                    moe.shared_w1
                        .matmul_rows(backend, sc.ffn_inter, sc.x_ffn, rows, stream)?;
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
                    }
                    nc_w2_from_relu2(
                        backend,
                        &moe.shared_w2,
                        sc.u_ffn,
                        sc.ffn_inter,
                        moe.shared_w1.n_rows(),
                        rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    if !batch_gpu_self_contained {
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
                    }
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
                nc_wide_write_read_dual_rmsnorm(
                    backend,
                    bf16_streams,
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
                nc_wide_write_read_rmsnorm(
                    backend,
                    bf16_streams,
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
            nc_wide_write_read_rmsnorm(
                backend,
                bf16_streams,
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
        nc_wide_read_rmsnorm(
            backend,
            bf16_streams,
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
    if compute_logits {
        weights
            .lm_head
            .matmul_rows(backend, sc.logits, sc.final_h, rows, stream)?;
    }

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

/// Batched trunk speculative verify forward pass across `B` lanes (`1 <= B <= 8`) with uniform
/// window width `w_rows` (`2 <= w_rows <= NC_BATCH_VERIFY_LANE_ROWS`, `B * w_rows <= NC_BATCH_SPEC_MAX_ROWS`).
///
/// Shares 100% of Wide-Residual ops, dense GEMMs, router, grouped MXFP4 MoE, shared expert,
/// `final_norm`, and `lm_head` across all `B * w_rows` rows simultaneously. Loops per lane ONLY for
/// GDP conv1d/recurrent verify snapshots (`batch_verify[lane_idx]`) and DSA KV store / indexer / MQA.
///
/// Writes `sc.logits[0..B*w_rows]`, copies each lane's `w_rows` post-`final_norm` rows into
/// `batch_verify[lane_idx].verify_trunk_h[0..w_rows]`, and advances `lanes[lane_idx].pos += w_rows`
/// (to be committed or rolled back per lane by [`nemochonk_commit_or_rollback_verify_with`]).
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_forward_verify_batch<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    batch_verify: &mut [NemoChonkVerifyScratch<B>],
    sc: &NemoChonkScratch<B>,
    batch: &[(usize, &[u32])], // (lane_idx, [anchor, draft_0, ..., draft_{d-1}])
    compute_logits: bool,
    stream: Stream,
) -> Result<()> {
    let b_len = batch.len();
    if b_len == 0 {
        return Ok(());
    }
    let w_rows = batch[0].1.len();
    assert!(
        w_rows >= 2 && w_rows <= NC_BATCH_VERIFY_LANE_ROWS,
        "verify batch w_rows ({w_rows}) out of range 2..={NC_BATCH_VERIFY_LANE_ROWS}"
    );
    let mut lane_indices = [0usize; NC_BATCH_MAX_LANES];
    let mut tok_slices: Vec<&[u32]> = Vec::with_capacity(b_len);
    for (b, &(lane_idx, toks)) in batch.iter().enumerate() {
        assert_eq!(toks.len(), w_rows, "verify batch requires uniform window width");
        assert!(lane_idx < lanes.len() && lane_idx < batch_verify.len());
        lane_indices[b] = lane_idx;
        tok_slices.push(toks);
    }
    nemochonk_forward_verify_batch_impl(
        backend,
        cfg,
        weights,
        pager,
        kv_pool,
        ik_pool,
        lanes,
        batch_verify,
        sc,
        &lane_indices[..b_len],
        w_rows,
        Some(&tok_slices),
        compute_logits,
        stream,
    )
}

/// Zero-sync variant of [`nemochonk_forward_verify_batch`] where `sc.emb_in[0..B*w_rows]` was
/// already populated directly on GPU (e.g. by `nemochonk_mtp_draft_batch_greedy_zero_sync`).
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_forward_verify_batch_preloaded_emb<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    batch_verify: &mut [NemoChonkVerifyScratch<B>],
    sc: &NemoChonkScratch<B>,
    lane_indices: &[usize],
    w_rows: usize,
    compute_logits: bool,
    stream: Stream,
) -> Result<()> {
    nemochonk_forward_verify_batch_impl(
        backend,
        cfg,
        weights,
        pager,
        kv_pool,
        ik_pool,
        lanes,
        batch_verify,
        sc,
        lane_indices,
        w_rows,
        None,
        compute_logits,
        stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn nemochonk_forward_verify_batch_impl<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    batch_verify: &mut [NemoChonkVerifyScratch<B>],
    sc: &NemoChonkScratch<B>,
    lane_indices: &[usize],
    w_rows: usize,
    tokens: Option<&[&[u32]]>,
    compute_logits: bool,
    stream: Stream,
) -> Result<()> {
    let b_len = lane_indices.len();
    if b_len == 0 {
        return Ok(());
    }
    assert!(
        w_rows >= 2 && w_rows <= NC_BATCH_VERIFY_LANE_ROWS,
        "verify batch w_rows ({w_rows}) out of range 2..={NC_BATCH_VERIFY_LANE_ROWS}"
    );
    for &lane_idx in lane_indices {
        assert!(lane_idx < lanes.len() && lane_idx < batch_verify.len());
    }
    #[cfg(debug_assertions)]
    for i in 0..b_len {
        for j in (i + 1)..b_len {
            debug_assert_ne!(lane_indices[i], lane_indices[j], "verify batch lane indices must be distinct");
        }
    }

    let total_rows = b_len * w_rows;
    assert!(
        total_rows <= NC_BATCH_SPEC_MAX_ROWS && total_rows <= sc.max_rows,
        "verify batch total_rows ({total_rows}) > max ({NC_BATCH_SPEC_MAX_ROWS})"
    );

    let h = cfg.hidden_size;
    let conv_dim = cfg.gdp_conv_dim();
    let gdp_v_tot = cfg.gdp_out_dim();
    let gdp_b_dim = cfg.gdp_beta_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);
    let q_dsa = cfg.n_q_heads * cfg.head_dim;
    let kv_dsa = cfg.n_kv_heads * cfg.head_dim;
    let iq_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;

    let mut pos_list = [0usize; NC_BATCH_MAX_LANES];
    for (b, &lane_idx) in lane_indices.iter().enumerate() {
        pos_list[b] = lanes[lane_idx].pos;
        lanes[lane_idx].ensure_pages(pos_list[b] + w_rows, kv_pool, stream)?;
    }

    // 1. Gather all `B * w_rows` token embeddings in Host RAM -> single async H2D into `sc.emb_in`
    //    (skipped when `tokens.is_none()`, where `sc.emb_in` was already populated on GPU!).
    if let Some(tok_slices) = tokens {
        sc.wait_pinned_uploads()?;
        let emb_bytes = total_rows * h * 4;
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
            let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, total_rows * h);
            for (b, &lane_idx) in lane_indices.iter().enumerate() {
                let toks = tok_slices[b];
                let row_dst = &mut dst[b * w_rows * h..(b + 1) * w_rows * h];
                weights.embed_tokens_into_f32(toks, row_dst);
                lanes[lane_idx].overlay_image_rows(pos_list[b], toks, h, row_dst);
            }
        }
        pager.begin_step_rescues(total_rows);
        pager.wait_pending_adapt(stream)?;
        backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
        sc.mark_pinned_uploads(stream)?;
    } else {
        pager.begin_step_rescues(total_rows);
        pager.wait_pending_adapt(stream)?;
    }
    let batch_gpu_self_contained =
        pager.all_resident || (total_rows <= 16 && pager.direct_pcie_decode_enabled());

    // Key AutoGraph by GDP ping-pong buffer IDs for `B <= 2` (<= 4 graphs, 0 pointer-churn
    // updates on full-accept swaps). For `B >= 3`, key by `(b_len, w_rows)` to avoid 2^B
    // graph explosion while keeping verify-batch graphs cleanly separated by shape.
    if b_len <= 2 {
        let mut ping_tag = 0xcbf2_9ce4_8422_2325u64;
        for &lane_idx in lane_indices {
            let rid = lanes[lane_idx].gdp.first().map_or(0, |g| g.recur.id);
            ping_tag ^= rid.wrapping_mul(0x9e37_79b9_7f4a_7c15);
            ping_tag = ping_tag.wrapping_mul(0x0000_0100_0000_01b3);
        }
        backend.tag_auto_graph(stream, ping_tag);
    } else {
        backend.tag_auto_graph(stream, ((b_len as u64) << 8) | (w_rows as u64));
    }

    let bf16_streams =
        nc_bf16_streams_enabled() && (h & 3) == 0 && backend.supports_nemochonk_bf16_streams();
    nc_repeat_hc(
        backend,
        bf16_streams,
        sc.streams,
        sc.emb_in,
        total_rows,
        cfg.num_residuals,
        h,
        stream,
    )?;

    if let Some(bw0) = weights.blocks.first() {
        if let NemoChonkFfnWeights::ShortcutMoe(ref moe0) = bw0.ffn {
            nc_wide_read_dual_rmsnorm(
                backend,
                bf16_streams,
                sc.x_mix,
                sc.x_sc,
                sc.streams,
                bw0.attn_conn.read_alpha,
                bw0.attn_norm_w,
                moe0.shortcut_alpha,
                moe0.shortcut_pre_norm_w,
                total_rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        } else {
            nc_wide_read_rmsnorm(
                backend,
                bf16_streams,
                sc.x_mix,
                sc.streams,
                bw0.attn_conn.read_alpha,
                Some(bw0.attn_norm_w),
                total_rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        }
    }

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
                    total_rows,
                    stream,
                )?;
                backend.nemochonk_router_topk10(
                    sc.route,
                    sc.router_logits,
                    moe.router_biases,
                    cfg.routed_scale,
                    cfg.bias_in_logit_space,
                    cfg.num_experts,
                    total_rows,
                    stream,
                )?;
                backend.record_event(pager.route_ready_event, stream)?;
                early_route_recorded = true;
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
                projs.push((&gdp.wqkv, sc.x_mix, sc.gdp_qkv));
                projs.push((&gdp.wo_gate, sc.x_mix, sc.gdp_z));
                projs.push((&gdp.w_decay, sc.x_mix, sc.gdp_a));
                projs.push((&gdp.w_beta, sc.x_mix, sc.gdp_b));
                matmul_multi_rows(backend, &projs, total_rows, stream)?;

                // Snapshot `a_raw` and `b_raw` per lane into `batch_verify[lane_idx]` in ONE batched copy!
                let mut ab_copies: Vec<(DeviceBuf, DeviceBuf, usize)> =
                    Vec::with_capacity(b_len * 2);
                for (b, &lane_idx) in lane_indices.iter().enumerate() {
                    let row_off = b * w_rows;
                    let v = &batch_verify[lane_idx];
                    ab_copies.push((
                        v.gdp_verify_a[gi],
                        sc.gdp_a.slice(row_off * cfg.gdp_heads * 4, w_rows * cfg.gdp_heads * 4),
                        w_rows * cfg.gdp_heads,
                    ));
                    ab_copies.push((
                        v.gdp_verify_b[gi],
                        sc.gdp_b.slice(row_off * gdp_b_dim * 4, w_rows * gdp_b_dim * 4),
                        w_rows * gdp_b_dim,
                    ));
                }
                backend.vec_copy_batch(&ab_copies, stream)?;

                let use_batch_verify = b_len >= 2
                    && b_len <= 8
                    && nc_batch_verify_kernels_enabled()
                    && backend.supports_nemochonk_verify_batch_kernels();
                if use_batch_verify {
                    let mut conv_lanes =
                        Vec::with_capacity(b_len);
                    let mut recur_lanes =
                        Vec::with_capacity(b_len);
                    for (b, &lane_idx) in lane_indices.iter().enumerate() {
                        let row_off = b * w_rows;
                        let v = &batch_verify[lane_idx];
                        conv_lanes.push((
                            v.gdp_verify_qkv[gi],
                            lanes[lane_idx].gdp[gi].conv,
                            Some(v.gdp_conv_hist[gi]),
                            row_off,
                            w_rows,
                        ));
                        recur_lanes.push((
                            v.gdp_recur_snap[gi],
                            lanes[lane_idx].gdp[gi].recur,
                            v.gdp_verify_qkv[gi],
                            v.gdp_verify_a[gi],
                            v.gdp_verify_b[gi],
                            row_off,
                            w_rows,
                        ));
                    }
                    backend.nemochonk_gdn_conv1d_silu_verify_batch(
                        &conv_lanes,
                        sc.gdp_qkv,
                        gdp.conv1d_w,
                        conv_dim,
                        stream,
                    )?;
                    backend.nemochonk_gdp_recurrent_verify_batch(
                        sc.gdp_out,
                        &recur_lanes,
                        gdp.a_log,
                        gdp.dt_bias,
                        cfg.gdp_heads,
                        cfg.gdp_householder,
                        decay_lb,
                        stream,
                    )?;
                } else {
                    for (b, &lane_idx) in lane_indices.iter().enumerate() {
                        let row_off = b * w_rows;
                        let v = &batch_verify[lane_idx];
                        let qkv_in =
                            sc.gdp_qkv.slice(row_off * conv_dim * 4, w_rows * conv_dim * 4);
                        let out_slice =
                            sc.gdp_out.slice(row_off * gdp_v_tot * 4, w_rows * gdp_v_tot * 4);
                        backend.qwen4_gdn_conv1d_silu(
                            v.gdp_verify_qkv[gi],
                            lanes[lane_idx].gdp[gi].conv,
                            qkv_in,
                            gdp.conv1d_w,
                            Some(v.gdp_conv_hist[gi]),
                            conv_dim,
                            w_rows,
                            stream,
                        )?;
                        backend.nemochonk_gdp_recurrent(
                            out_slice,
                            v.gdp_recur_snap[gi],
                            lanes[lane_idx].gdp[gi].recur,
                            v.gdp_verify_qkv[gi],
                            v.gdp_verify_a[gi],
                            v.gdp_verify_b[gi],
                            gdp.a_log,
                            gdp.dt_bias,
                            cfg.gdp_heads,
                            cfg.gdp_householder,
                            decay_lb,
                            w_rows,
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
                    total_rows,
                    cfg.norm_eps,
                    stream,
                )?;
                gdp.wo
                    .matmul_rows(backend, sc.u_mix, sc.gdp_out, total_rows, stream)?;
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
                matmul_multi_rows(backend, &projs, total_rows, stream)?;

                let use_batch_verify = b_len >= 2
                    && b_len <= 8
                    && nc_batch_verify_kernels_enabled()
                    && backend.supports_nemochonk_verify_batch_kernels();
                if let Some(ref idx) = dsa.indexer {
                    let any_long = (0..b_len).any(|b| pos_list[b] + w_rows > topk);
                    if any_long {
                        backend.nemochonk_layernorm(
                            sc.dsa_q_ln,
                            sc.x_mix,
                            idx.q_ln_w,
                            idx.q_ln_b,
                            total_rows,
                            h,
                            cfg.dsa_norm_eps,
                            stream,
                        )?;
                        idx.wq_b
                            .matmul_rows(backend, sc.dsa_q_idx, sc.dsa_q_ln, total_rows, stream)?;
                    }
                    if use_batch_verify && kv_pool.bf16_mode && !ik_pool.fp8_mode {
                        let mut kv_lanes = Vec::with_capacity(b_len);
                        for (b, &lane_idx) in lane_indices.iter().enumerate() {
                            kv_lanes.push((
                                lanes[lane_idx].page_table_gpu,
                                pos_list[b],
                                b * w_rows,
                                w_rows,
                            ));
                        }
                        backend.nemochonk_dsa_kv_store_bf16_verify_batch(
                            kv_pool.k_cache[di],
                            kv_pool.v_cache[di],
                            ik_pool.ik_cache[di],
                            sc.dsa_k,
                            sc.dsa_v,
                            sc.dsa_k_idx,
                            idx.k_ln_w,
                            idx.k_ln_b,
                            &kv_lanes,
                            cfg.dsa_norm_eps,
                            stream,
                        )?;
                        for (b, &lane_idx) in lane_indices.iter().enumerate() {
                            let pb = pos_list[b];
                            let row_off = b * w_rows;
                            if pb + w_rows > topk {
                                dsa_indexer_topk_dispatch(
                                    backend,
                                    ik_pool,
                                    di,
                                    sc.dsa_scores,
                                    sc.dsa_topk.slice(row_off * topk * 4, w_rows * topk * 4),
                                    sc.dsa_q_idx.slice(row_off * iq_dim * 4, w_rows * iq_dim * 4),
                                    sc.dsa_w_idx.slice(
                                        row_off * cfg.dsa_n_heads * 4,
                                        w_rows * cfg.dsa_n_heads * 4,
                                    ),
                                    lanes[lane_idx].page_table_gpu,
                                    pb,
                                    w_rows,
                                    sc.score_stride,
                                    topk,
                                    stream,
                                )?;
                            }
                        }
                    } else if use_batch_verify && !kv_pool.bf16_mode && ik_pool.fp8_mode {
                        let mut kv_lanes = Vec::with_capacity(b_len);
                        for (b, &lane_idx) in lane_indices.iter().enumerate() {
                            kv_lanes.push((
                                lanes[lane_idx].page_table_gpu,
                                pos_list[b],
                                b * w_rows,
                                w_rows,
                            ));
                        }
                        backend.nemochonk_dsa_kv_store_fp8_verify_batch(
                            kv_pool.k_cache[di],
                            kv_pool.k_scales[di],
                            kv_pool.v_cache[di],
                            kv_pool.v_scales[di],
                            ik_pool.ik_cache[di],
                            ik_pool.ik_scales[di],
                            sc.dsa_k,
                            sc.dsa_v,
                            sc.dsa_k_idx,
                            idx.k_ln_w,
                            idx.k_ln_b,
                            &kv_lanes,
                            cfg.dsa_norm_eps,
                            stream,
                        )?;
                        for (b, &lane_idx) in lane_indices.iter().enumerate() {
                            let pb = pos_list[b];
                            let row_off = b * w_rows;
                            if pb + w_rows > topk {
                                dsa_indexer_topk_dispatch(
                                    backend,
                                    ik_pool,
                                    di,
                                    sc.dsa_scores,
                                    sc.dsa_topk.slice(row_off * topk * 4, w_rows * topk * 4),
                                    sc.dsa_q_idx.slice(row_off * iq_dim * 4, w_rows * iq_dim * 4),
                                    sc.dsa_w_idx.slice(
                                        row_off * cfg.dsa_n_heads * 4,
                                        w_rows * cfg.dsa_n_heads * 4,
                                    ),
                                    lanes[lane_idx].page_table_gpu,
                                    pb,
                                    w_rows,
                                    sc.score_stride,
                                    topk,
                                    stream,
                                )?;
                            }
                        }
                    } else {
                        for (b, &lane_idx) in lane_indices.iter().enumerate() {
                            let pb = pos_list[b];
                            let row_off = b * w_rows;
                            let pt = lanes[lane_idx].page_table_gpu;
                            dsa_kv_store_dispatch(
                                backend,
                                kv_pool,
                                ik_pool,
                                di,
                                sc.dsa_k.slice(row_off * kv_dsa * 4, w_rows * kv_dsa * 4),
                                sc.dsa_v.slice(row_off * kv_dsa * 4, w_rows * kv_dsa * 4),
                                sc.dsa_k_idx.slice(
                                    row_off * cfg.dsa_head_dim * 4,
                                    w_rows * cfg.dsa_head_dim * 4,
                                ),
                                idx.k_ln_w,
                                idx.k_ln_b,
                                pt,
                                pb,
                                w_rows,
                                cfg.dsa_norm_eps,
                                stream,
                            )?;
                            if pb + w_rows > topk {
                                dsa_indexer_topk_dispatch(
                                    backend,
                                    ik_pool,
                                    di,
                                    sc.dsa_scores,
                                    sc.dsa_topk.slice(row_off * topk * 4, w_rows * topk * 4),
                                    sc.dsa_q_idx.slice(row_off * iq_dim * 4, w_rows * iq_dim * 4),
                                    sc.dsa_w_idx.slice(
                                        row_off * cfg.dsa_n_heads * 4,
                                        w_rows * cfg.dsa_n_heads * 4,
                                    ),
                                    pt,
                                    pb,
                                    w_rows,
                                    sc.score_stride,
                                    topk,
                                    stream,
                                )?;
                            }
                        }
                    }
                } else {
                    backend.zero_f32(
                        sc.dsa_k_idx,
                        (total_rows * cfg.dsa_head_dim).max(cfg.dsa_head_dim),
                        stream,
                    )?;
                    let dummy_ln = sc.dsa_k_idx.slice(0, cfg.dsa_head_dim * 4);
                    if use_batch_verify && kv_pool.bf16_mode && !ik_pool.fp8_mode {
                        let mut kv_lanes = Vec::with_capacity(b_len);
                        for (b, &lane_idx) in lane_indices.iter().enumerate() {
                            kv_lanes.push((
                                lanes[lane_idx].page_table_gpu,
                                pos_list[b],
                                b * w_rows,
                                w_rows,
                            ));
                        }
                        backend.nemochonk_dsa_kv_store_bf16_verify_batch(
                            kv_pool.k_cache[di],
                            kv_pool.v_cache[di],
                            ik_pool.ik_cache[di],
                            sc.dsa_k,
                            sc.dsa_v,
                            sc.dsa_k_idx,
                            dummy_ln,
                            dummy_ln,
                            &kv_lanes,
                            cfg.dsa_norm_eps,
                            stream,
                        )?;
                    } else if use_batch_verify && !kv_pool.bf16_mode && ik_pool.fp8_mode {
                        let mut kv_lanes = Vec::with_capacity(b_len);
                        for (b, &lane_idx) in lane_indices.iter().enumerate() {
                            kv_lanes.push((
                                lanes[lane_idx].page_table_gpu,
                                pos_list[b],
                                b * w_rows,
                                w_rows,
                            ));
                        }
                        backend.nemochonk_dsa_kv_store_fp8_verify_batch(
                            kv_pool.k_cache[di],
                            kv_pool.k_scales[di],
                            kv_pool.v_cache[di],
                            kv_pool.v_scales[di],
                            ik_pool.ik_cache[di],
                            ik_pool.ik_scales[di],
                            sc.dsa_k,
                            sc.dsa_v,
                            sc.dsa_k_idx,
                            dummy_ln,
                            dummy_ln,
                            &kv_lanes,
                            cfg.dsa_norm_eps,
                            stream,
                        )?;
                    } else {
                        for (b, &lane_idx) in lane_indices.iter().enumerate() {
                            let row_off = b * w_rows;
                            dsa_kv_store_dispatch(
                                backend,
                                kv_pool,
                                ik_pool,
                                di,
                                sc.dsa_k.slice(row_off * kv_dsa * 4, w_rows * kv_dsa * 4),
                                sc.dsa_v.slice(row_off * kv_dsa * 4, w_rows * kv_dsa * 4),
                                sc.dsa_k_idx.slice(
                                    row_off * cfg.dsa_head_dim * 4,
                                    w_rows * cfg.dsa_head_dim * 4,
                                ),
                                dummy_ln,
                                dummy_ln,
                                lanes[lane_idx].page_table_gpu,
                                pos_list[b],
                                w_rows,
                                cfg.dsa_norm_eps,
                                stream,
                            )?;
                        }
                    }
                }

                if use_batch_verify {
                    let mut attn_lanes = Vec::with_capacity(b_len);
                    for (b, &lane_idx) in lane_indices.iter().enumerate() {
                        let pb = pos_list[b];
                        let row_off = b * w_rows;
                        let use_sparse =
                            bw.spec.dsa_sharing != NemoChonkDsaSharing::Off && (pb + w_rows > topk);
                        let n_keys = if use_sparse { topk } else { pb + w_rows };
                        let num_splits = choose_dsa_splits(w_rows, n_keys, sc.max_splits);
                        attn_lanes.push((
                            lanes[lane_idx].page_table_gpu,
                            if use_sparse {
                                Some(sc.dsa_topk.slice(row_off * topk * 4, w_rows * topk * 4))
                            } else {
                                None
                            },
                            pb,
                            row_off,
                            w_rows,
                            num_splits,
                        ));
                    }
                    if kv_pool.bf16_mode {
                        backend.nemochonk_dsa_mqa_attn_bf16_verify_batch(
                            sc.dsa_out,
                            sc.dsa_part_o,
                            sc.dsa_part_m,
                            sc.dsa_part_l,
                            sc.dsa_q,
                            kv_pool.k_cache[di],
                            kv_pool.v_cache[di],
                            &attn_lanes,
                            cfg.n_q_heads,
                            topk,
                            stream,
                        )?;
                    } else {
                        backend.nemochonk_dsa_mqa_attn_verify_batch(
                            sc.dsa_out,
                            sc.dsa_part_o,
                            sc.dsa_part_m,
                            sc.dsa_part_l,
                            sc.dsa_q,
                            kv_pool.k_cache[di],
                            kv_pool.k_scales[di],
                            kv_pool.v_cache[di],
                            kv_pool.v_scales[di],
                            &attn_lanes,
                            cfg.n_q_heads,
                            topk,
                            stream,
                        )?;
                    }
                } else {
                    for (b, &lane_idx) in lane_indices.iter().enumerate() {
                        let pb = pos_list[b];
                        let row_off = b * w_rows;
                        let use_sparse =
                            bw.spec.dsa_sharing != NemoChonkDsaSharing::Off && (pb + w_rows > topk);
                        let n_keys = if use_sparse { topk } else { pb + w_rows };
                        let num_splits = choose_dsa_splits(w_rows, n_keys, sc.max_splits);
                        dsa_mqa_attn_dispatch(
                            backend,
                            kv_pool,
                            di,
                            sc.dsa_out.slice(row_off * q_dsa * 4, w_rows * q_dsa * 4),
                            sc.dsa_part_o,
                            sc.dsa_part_m,
                            sc.dsa_part_l,
                            sc.dsa_q.slice(row_off * q_dsa * 4, w_rows * q_dsa * 4),
                            lanes[lane_idx].page_table_gpu,
                            if use_sparse {
                                Some(sc.dsa_topk.slice(row_off * topk * 4, w_rows * topk * 4))
                            } else {
                                None
                            },
                            cfg.n_q_heads,
                            pb,
                            w_rows,
                            topk,
                            num_splits,
                            stream,
                        )?;
                    }
                }
                dsa.wo
                    .matmul_rows(backend, sc.u_mix, sc.dsa_out, total_rows, stream)?;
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
                nc_wide_write_read_rmsnorm(
                    backend,
                    bf16_streams,
                    sc.x_ffn,
                    sc.streams,
                    sc.u_mix,
                    None,
                    bw.attn_conn.write_gamma,
                    bw.attn_conn.write_w,
                    ffn.conn.read_alpha,
                    Some(ffn.ffn_norm_w),
                    total_rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
                if total_rows <= sparse_w2_max_rows() && ffn.w2.is_neuron_major() {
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
                        total_rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    ffn.w2.matmul_rows_sparse(
                        backend,
                        sc.u_ffn,
                        sc.ffn_inter,
                        cur_nz,
                        total_rows,
                        stream,
                    )?;
                } else {
                    nc_ffn_relu2_w2(
                        backend,
                        &ffn.w1,
                        &ffn.w2,
                        sc.u_ffn,
                        sc.ffn_inter,
                        sc.x_ffn,
                        total_rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                }
                (sc.u_ffn, None, ffn.conn.write_gamma, ffn.conn.write_w)
            }
            NemoChonkFfnWeights::ShortcutMoe(ref moe) => {
                nc_wide_write_read_rmsnorm(
                    backend,
                    bf16_streams,
                    sc.x_ffn,
                    sc.streams,
                    sc.u_mix,
                    None,
                    bw.attn_conn.write_gamma,
                    bw.attn_conn.write_w,
                    moe.ffn_conn.read_alpha,
                    Some(moe.ffn_norm_w),
                    total_rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
                let sparse_w2 = total_rows <= sparse_w2_max_rows() && moe.shared_w2.is_neuron_major();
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
                        total_rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    moe.shared_w2.matmul_rows_sparse(
                        backend,
                        sc.u_ffn,
                        sc.ffn_inter,
                        cur_nz,
                        total_rows,
                        stream,
                    )?;
                    finish_routed_moe_experts(
                        backend,
                        cfg,
                        pager,
                        sc,
                        moe.moe_layer_idx,
                        moe.routed_norm_w,
                        if batch_gpu_self_contained {
                            Some(moe.router_biases)
                        } else {
                            None
                        },
                        total_rows,
                        None,
                        early_route_recorded,
                        false,
                        stream,
                    )?;
                    moe.up_proj
                        .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, total_rows, stream)?;
                } else {
                    moe.shared_w1.matmul_rows_clamped_relu2(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        total_rows,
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
                            total_rows,
                            None,
                            early_route_recorded,
                            false,
                            stream,
                        )?;
                        if moe.shared_w2.is_neuron_major() {
                            moe.shared_w2.matmul_rows(
                                backend,
                                sc.u_ffn,
                                sc.ffn_inter,
                                total_rows,
                                stream,
                            )?;
                            moe.up_proj.matmul_rows(
                                backend,
                                sc.u_routed,
                                sc.moe_z_norm,
                                total_rows,
                                stream,
                            )?;
                        } else {
                            matmul_multi_rows(
                                backend,
                                &[
                                    (&moe.shared_w2, sc.ffn_inter, sc.u_ffn),
                                    (&moe.up_proj, sc.moe_z_norm, sc.u_routed),
                                ],
                                total_rows,
                                stream,
                            )?;
                        }
                    } else {
                        moe.shared_w2.matmul_rows(
                            backend,
                            sc.u_ffn,
                            sc.ffn_inter,
                            total_rows,
                            stream,
                        )?;
                        finish_routed_moe_experts(
                            backend,
                            cfg,
                            pager,
                            sc,
                            moe.moe_layer_idx,
                            moe.routed_norm_w,
                            None,
                            total_rows,
                            None,
                            early_route_recorded,
                            false,
                            stream,
                        )?;
                        moe.up_proj.matmul_rows(
                            backend,
                            sc.u_routed,
                            sc.moe_z_norm,
                            total_rows,
                            stream,
                        )?;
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
                nc_wide_write_read_dual_rmsnorm(
                    backend,
                    bf16_streams,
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
                    total_rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
            } else {
                nc_wide_write_read_rmsnorm(
                    backend,
                    bf16_streams,
                    sc.x_mix,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    Some(next_bw.attn_norm_w),
                    total_rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
            }
        } else {
            nc_wide_write_read_rmsnorm(
                backend,
                bf16_streams,
                sc.final_h,
                sc.streams,
                pend_u1,
                pend_u2,
                pend_gamma,
                pend_w,
                weights.readout_alpha,
                Some(weights.final_norm_w),
                total_rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        }
    }
    if (ffn_sparse_idx & 1) == 1 {
        backend.zero_f32(sc.ffn_nz_meta[0], 1, stream)?;
    }

    if !batch_gpu_self_contained {
        pager.maybe_adapt_after_decode_window(total_rows, stream)?;
    }

    if weights.blocks.is_empty() {
        nc_wide_read_rmsnorm(
            backend,
            bf16_streams,
            sc.final_h,
            sc.streams,
            weights.readout_alpha,
            Some(weights.final_norm_w),
            total_rows,
            h,
            cfg.norm_eps,
            stream,
        )?;
    }
    if compute_logits {
        weights
            .lm_head
            .matmul_rows(backend, sc.logits, sc.final_h, total_rows, stream)?;
    }

    let th_copies: Vec<(DeviceBuf, DeviceBuf, usize)> = lane_indices
        .iter()
        .enumerate()
        .map(|(b, &lane_idx)| {
            (
                batch_verify[lane_idx].verify_trunk_h,
                sc.final_h.slice(b * w_rows * h * 4, w_rows * h * 4),
                w_rows * h,
            )
        })
        .collect();
    backend.vec_copy_batch(&th_copies, stream)?;
    for (b, &lane_idx) in lane_indices.iter().enumerate() {
        lanes[lane_idx].pos = pos_list[b] + w_rows;
    }
    Ok(())
}

/// Runs one GDP mixer across `B = 2..=8` short-prefill lanes (`total_rows = sum(w_rows)`):
/// - Heavy dense projections (`wqkv`, `wo_gate`, `w_decay`, `w_beta`, `wo`, plus Shortcut MoE
///   `gate` + `down_proj`) run **once batched** over all `total_rows` using the exact same
///   FP8/BF16 pre-quantized Tensor Core GEMMs and `subout_bf16` epilogues as single-lane prefill.
/// - Per-lane conv1d + GDP recurrence runs strictly in-order per lane using the existing
///   `nemochonk_gdp_conv_prefill_bf16` / `qwen4_gdn_conv1d_silu_prefill_bf16` + `prefill_wy` /
///   `nemochonk_gdp_recurrent` kernels (zero `verify` scratch buffers touched, exact match to
///   serial prefill for arbitrary `w_rows` `1..=512`).
#[allow(clippy::too_many_arguments)]
fn run_gdp_short_batch_pq<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    gdp: &NemoChonkGdpWeights,
    gdp_idx: usize,
    lanes: &mut [NemoChonkSeqState<B>],
    lane_indices: &[usize],
    row_offsets: &[usize],
    w_rows_list: &[usize],
    total_rows: usize,
    sc: &NemoChonkScratch<B>,
    extra_projs: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)],
    mix_pq: NcPreQuant,
    sc_pq: NcPreQuant,
    subout_bf16: bool,
    stream: Stream,
) -> Result<bool> {
    let b_len = lane_indices.len();
    let conv_dim = cfg.gdp_conv_dim();
    let gdp_v_tot = cfg.gdp_out_dim();
    let gdp_b_dim = cfg.gdp_beta_dim();
    let decay_lb = cfg.gdp_decay_lower_bound.unwrap_or(-1.0e30);
    let min_w_rows = w_rows_list.iter().copied().min().unwrap_or(0);
    let max_w_rows = w_rows_list.iter().copied().max().unwrap_or(0);

    static GDP_QKV_BF16_ENV: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let gdp_qkv_bf16_enabled = *GDP_QKV_BF16_ENV.get_or_init(|| {
        std::env::var("SMALLTIDE_NC_GDP_QKV_BF16")
            .map(|v| v.trim() != "0")
            .unwrap_or(true)
    });
    let bf16_bytes = total_rows * conv_dim * 2;
    let lane_bf16_bytes = max_w_rows * conv_dim * 2;
    let wqkv_fp8_k = match gdp.wqkv {
        NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 => Some(k_cols),
        _ => None,
    };
    let wqkv_bf16 = match gdp.wqkv {
        NemoChonkLinearWeight::Bf16 {
            w, n_rows, k_cols, ..
        } if n_rows % 128 == 0 && k_cols % 32 == 0 => Some((w, n_rows, k_cols)),
        _ => None,
    };
    // Ensure every lane in the batch can run the BF16 conv+WY path safely (fused conv+WY handles
    // `len_b > 16`; unfused `qwen4_gdn_conv1d_silu_prefill_bf16` requires `len_b >= 128`).
    let can_run_all_bf16_conv = min_w_rows >= 128
        || (min_w_rows > 16 && backend.supports_nemochonk_gdp_conv_fused());
    let use_qkv_bf16 = gdp_qkv_bf16_enabled
        && total_rows >= 128
        && can_run_all_bf16_conv
        && cfg.gdp_heads == 24
        && cfg.gdp_householder == 3
        && cfg.gdp_conv_kernel == 4
        && sc.moe_mid.size_bytes >= lane_bf16_bytes
        && sc.gdp_qkv.size_bytes >= bf16_bytes
        && (wqkv_fp8_k.is_some() || wqkv_bf16.is_some())
        && backend.supports_gdp_qkv_bf16();

    if use_qkv_bf16 {
        let qkv_bf16 = sc.gdp_qkv.slice(0, bf16_bytes);
        if let Some(k_cols) = wqkv_fp8_k {
            let mut mix_fp8: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)> =
                Vec::with_capacity(4);
            let mut mix_other: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
            for (w, y, out_bf16) in [
                (&gdp.wqkv, qkv_bf16, true),
                (&gdp.wo_gate, sc.gdp_z, false),
                (&gdp.w_decay, sc.gdp_a, false),
                (&gdp.w_beta, sc.gdp_b, false),
            ] {
                if let NemoChonkLinearWeight::Fp8 {
                    w: wbuf,
                    scales,
                    n_rows,
                    k_cols: wk,
                } = *w
                {
                    if wk == k_cols && n_rows >= 16 {
                        mix_fp8.push((y, wbuf, scales, n_rows, out_bf16));
                        continue;
                    }
                }
                mix_other.push((w, sc.x_mix, y));
            }
            nc_run_extra_projs(backend, extra_projs, sc_pq, total_rows, stream)?;
            let fp8_ok = if let Some((x8, xsc)) = mix_pq.fp8 {
                backend.gemm_fp8_prequant_multi_rows_out_fmt(
                    x8, xsc, &mix_fp8, total_rows, k_cols, stream,
                )?
            } else {
                backend.gemm_fp8_multi_rows_out_fmt(
                    sc.x_mix, &mix_fp8, total_rows, k_cols, stream,
                )?
            };
            if !fp8_ok {
                return Err(smalltide_core::SmallTideError::Unsupported(
                    "gemm_fp8_multi_rows_out_fmt(short_batch_gdp)".into(),
                ));
            }
            nc_run_bf16_shared_projs(backend, &mix_other, mix_pq, total_rows, stream)?;
        } else {
            let (wqkv_w, wqkv_n, wqkv_k) = wqkv_bf16.unwrap();
            nc_run_extra_projs(backend, extra_projs, sc_pq, total_rows, stream)?;
            let bf16_out_ok = if let Some(xb) = mix_pq.bf16 {
                backend.gemm_bf16_prequant_rows_out_fmt(
                    qkv_bf16, xb, wqkv_w, total_rows, wqkv_n, wqkv_k, true, stream,
                )?
            } else {
                backend.gemm_bf16_rows_bf16_out(
                    qkv_bf16, sc.x_mix, wqkv_w, total_rows, wqkv_n, wqkv_k, stream,
                )?
            };
            if !bf16_out_ok {
                return Err(smalltide_core::SmallTideError::Unsupported(
                    "gemm_bf16_rows_bf16_out(short_batch_gdp_wqkv)".into(),
                ));
            }
            let mix_rest = [
                (&gdp.wo_gate, sc.x_mix, sc.gdp_z),
                (&gdp.w_decay, sc.x_mix, sc.gdp_a),
                (&gdp.w_beta, sc.x_mix, sc.gdp_b),
            ];
            nc_run_bf16_shared_projs(backend, &mix_rest, mix_pq, total_rows, stream)?;
        }

        let fused_ok_flag = backend.supports_nemochonk_gdp_conv_fused();
        for b in 0..b_len {
            let lane_idx = lane_indices[b];
            let r0 = row_offsets[b];
            let w_rows = w_rows_list[b];
            let qkv_b = qkv_bf16.slice(r0 * conv_dim * 2, w_rows * conv_dim * 2);
            let out_b = sc.gdp_out.slice(r0 * gdp_v_tot * 4, w_rows * gdp_v_tot * 4);
            let a_b = sc.gdp_a.slice(r0 * cfg.gdp_heads * 4, w_rows * cfg.gdp_heads * 4);
            let b_b = sc.gdp_b.slice(r0 * gdp_b_dim * 4, w_rows * gdp_b_dim * 4);
            let recur = lanes[lane_idx].gdp[gdp_idx].recur;
            let conv = lanes[lane_idx].gdp[gdp_idx].conv;
            let conv_fused_ok = fused_ok_flag
                && w_rows > 16
                && backend.nemochonk_gdp_conv_prefill_bf16(
                    out_b,
                    recur,
                    recur,
                    conv,
                    conv,
                    qkv_b,
                    gdp.conv1d_w,
                    a_b,
                    b_b,
                    gdp.a_log,
                    gdp.dt_bias,
                    cfg.gdp_heads,
                    cfg.gdp_householder,
                    cfg.gdp_conv_kernel,
                    decay_lb,
                    w_rows,
                    stream,
                )?;
            if !conv_fused_ok {
                let conv_out_b = sc.moe_mid.slice(0, w_rows * conv_dim * 2);
                if !backend.qwen4_gdn_conv1d_silu_prefill_bf16(
                    conv_out_b,
                    conv,
                    qkv_b,
                    gdp.conv1d_w,
                    conv_dim,
                    w_rows,
                    stream,
                )? {
                    return Err(smalltide_core::SmallTideError::Unsupported(
                        "qwen4_gdn_conv1d_silu_prefill_bf16(short_batch)".into(),
                    ));
                }
                if !backend.nemochonk_gdp_prefill_wy_bf16(
                    out_b,
                    recur,
                    recur,
                    conv_out_b,
                    a_b,
                    b_b,
                    gdp.a_log,
                    gdp.dt_bias,
                    sc.ffn_inter,
                    cfg.gdp_heads,
                    cfg.gdp_householder,
                    decay_lb,
                    w_rows,
                    stream,
                )? {
                    return Err(smalltide_core::SmallTideError::Unsupported(
                        "nemochonk_gdp_prefill_wy_bf16(short_batch)".into(),
                    ));
                }
            }
        }
    } else {
        if total_rows > 64
            && (mix_pq.fp8.is_some()
                || mix_pq.bf16.is_some()
                || sc_pq.fp8.is_some()
                || sc_pq.bf16.is_some())
        {
            nc_run_extra_projs(backend, extra_projs, sc_pq, total_rows, stream)?;
            let mut mix_fp8: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)> =
                Vec::with_capacity(2);
            let mut fp8_k = 0usize;
            let mut mix_other: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
            for (w, y) in [
                (&gdp.wqkv, sc.gdp_qkv),
                (&gdp.wo_gate, sc.gdp_z),
                (&gdp.w_decay, sc.gdp_a),
                (&gdp.w_beta, sc.gdp_b),
            ] {
                if let NemoChonkLinearWeight::Fp8 {
                    w: wbuf,
                    scales,
                    n_rows,
                    k_cols,
                } = *w
                {
                    if mix_pq.fp8.is_some()
                        && n_rows >= 16
                        && k_cols % 32 == 0
                        && (mix_fp8.is_empty() || fp8_k == k_cols)
                    {
                        fp8_k = k_cols;
                        mix_fp8.push((y, wbuf, scales, n_rows, false));
                        continue;
                    }
                }
                mix_other.push((w, sc.x_mix, y));
            }
            if !mix_fp8.is_empty() {
                let (x8, xsc) = mix_pq.fp8.unwrap();
                if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                    x8, xsc, &mix_fp8, total_rows, fp8_k, stream,
                )? {
                    return Err(smalltide_core::SmallTideError::Unsupported(
                        "gemm_fp8_prequant_multi_rows_out_fmt(short_batch_gdp)".into(),
                    ));
                }
            }
            nc_run_bf16_shared_projs(backend, &mix_other, mix_pq, total_rows, stream)?;
        } else {
            let mut projs: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> =
                Vec::with_capacity(4 + extra_projs.len());
            projs.extend_from_slice(extra_projs);
            projs.push((&gdp.wqkv, sc.x_mix, sc.gdp_qkv));
            projs.push((&gdp.wo_gate, sc.x_mix, sc.gdp_z));
            projs.push((&gdp.w_decay, sc.x_mix, sc.gdp_a));
            projs.push((&gdp.w_beta, sc.x_mix, sc.gdp_b));
            matmul_multi_rows(backend, &projs, total_rows, stream)?;
        }

        for b in 0..b_len {
            let lane_idx = lane_indices[b];
            let r0 = row_offsets[b];
            let w_rows = w_rows_list[b];
            let qkv_b = sc.gdp_qkv.slice(r0 * conv_dim * 4, w_rows * conv_dim * 4);
            let out_b = sc.gdp_out.slice(r0 * gdp_v_tot * 4, w_rows * gdp_v_tot * 4);
            let a_b = sc.gdp_a.slice(r0 * cfg.gdp_heads * 4, w_rows * cfg.gdp_heads * 4);
            let b_b = sc.gdp_b.slice(r0 * gdp_b_dim * 4, w_rows * gdp_b_dim * 4);
            let recur = lanes[lane_idx].gdp[gdp_idx].recur;
            let conv = lanes[lane_idx].gdp[gdp_idx].conv;
            let bytes = w_rows * conv_dim * 4;
            let conv_out_b = if w_rows >= 128 && sc.moe_mid.size_bytes >= bytes {
                sc.moe_mid.slice(0, bytes)
            } else {
                qkv_b
            };
            backend.qwen4_gdn_conv1d_silu(
                conv_out_b,
                conv,
                qkv_b,
                gdp.conv1d_w,
                None,
                conv_dim,
                w_rows,
                stream,
            )?;
            if w_rows >= 64 && cfg.gdp_heads == 24 && cfg.gdp_householder == 3 {
                backend.nemochonk_gdp_prefill_wy(
                    out_b,
                    recur,
                    recur,
                    conv_out_b,
                    a_b,
                    b_b,
                    gdp.a_log,
                    gdp.dt_bias,
                    sc.ffn_inter,
                    cfg.gdp_heads,
                    cfg.gdp_householder,
                    decay_lb,
                    w_rows,
                    stream,
                )?;
            } else {
                backend.nemochonk_gdp_recurrent(
                    out_b,
                    recur,
                    recur,
                    conv_out_b,
                    a_b,
                    b_b,
                    gdp.a_log,
                    gdp.dt_bias,
                    cfg.gdp_heads,
                    cfg.gdp_householder,
                    decay_lb,
                    w_rows,
                    stream,
                )?;
            }
        }
    }

    if total_rows > 64 && nc_fused_rms_quant_enabled() && backend.supports_nemochonk_norm_fp8() {
        if let NemoChonkLinearWeight::Fp8 {
            w,
            scales,
            n_rows,
            k_cols,
        } = gdp.wo
        {
            let out_dim = cfg.gdp_out_dim();
            if n_rows >= 16 && k_cols % 32 == 0 && k_cols == out_dim {
                if let Some((x8, xsc)) = nc_fp8_only_subbufs(sc.gdp_qkv, total_rows, out_dim) {
                    backend.nemochonk_gdp_rmsnorm_gated_fp8(
                        x8,
                        xsc,
                        sc.gdp_out,
                        sc.gdp_z,
                        gdp.o_norm_w,
                        cfg.gdp_heads,
                        cfg.gdp_v_dim,
                        total_rows,
                        cfg.norm_eps,
                        stream,
                    )?;
                    if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        x8,
                        xsc,
                        &[(sc.u_mix, w, scales, n_rows, subout_bf16)],
                        total_rows,
                        k_cols,
                        stream,
                    )? {
                        return Err(smalltide_core::SmallTideError::Unsupported(
                            "gemm_fp8_prequant_multi_rows_out_fmt(short_batch_gdp_wo)".into(),
                        ));
                    }
                    return Ok(subout_bf16);
                }
            }
        }
    }
    backend.nemochonk_gdp_rmsnorm_gated(
        sc.gdp_out,
        sc.gdp_out,
        sc.gdp_z,
        gdp.o_norm_w,
        cfg.gdp_heads,
        cfg.gdp_v_dim,
        total_rows,
        cfg.norm_eps,
        stream,
    )?;
    if total_rows > 64 && subout_bf16 {
        if let NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. } = gdp.wo {
            if n_rows % 128 == 0
                && k_cols % 32 == 0
                && backend.gemm_bf16_rows_bf16_out(
                    sc.u_mix, sc.gdp_out, w, total_rows, n_rows, k_cols, stream,
                )?
            {
                return Ok(true);
            }
        }
    }
    gdp.wo
        .matmul_rows(backend, sc.u_mix, sc.gdp_out, total_rows, stream)?;
    Ok(false)
}

/// Runs one dense-causal DSA-MQA mixer across `B = 2..=8` short-prefill lanes where every lane
/// satisfies `pos_b + w_rows_b <= topk` (so NO sparse indexer is needed and `num_splits = 1`).
/// Uses the existing Wave 11D-1 / Wave 12.1 batched `dsa_kv_store_*_verify_batch` and
/// `dsa_mqa_attn_*_verify_batch` kernels (both FP8 KV + FP8 IK and BF16 KV + FP16 IK).
#[allow(clippy::too_many_arguments)]
fn run_dsa_mqa_short_batch_pq<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    dsa: &NemoChonkDsaWeights,
    dsa_layer_idx: usize,
    topk: usize,
    ln_eps: f32,
    kv_pool: &Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &[NemoChonkSeqState<B>],
    lane_indices: &[usize],
    pos_list: &[usize],
    row_offsets: &[usize],
    w_rows_list: &[usize],
    total_rows: usize,
    sc: &NemoChonkScratch<B>,
    extra_projs: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)],
    mix_pq: NcPreQuant,
    sc_pq: NcPreQuant,
    subout_bf16: bool,
    stream: Stream,
) -> Result<bool> {
    let b_len = lane_indices.len();
    let q_dsa = cfg.n_q_heads * cfg.head_dim;
    let kv_dsa = cfg.n_kv_heads * cfg.head_dim;

    if total_rows > 64
        && (mix_pq.fp8.is_some()
            || mix_pq.bf16.is_some()
            || sc_pq.fp8.is_some()
            || sc_pq.bf16.is_some())
    {
        nc_run_extra_projs(backend, extra_projs, sc_pq, total_rows, stream)?;
        let mut fp8_outs: Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize, bool)> =
            Vec::with_capacity(3);
        let mut fp8_k = 0usize;
        let mut mix_other: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        for (w, y) in [
            (&dsa.wq, sc.dsa_q),
            (&dsa.wk, sc.dsa_k),
            (&dsa.wv, sc.dsa_v),
        ] {
            if let NemoChonkLinearWeight::Fp8 {
                w: wbuf,
                scales,
                n_rows,
                k_cols,
            } = *w
            {
                if mix_pq.fp8.is_some()
                    && n_rows >= 16
                    && k_cols % 32 == 0
                    && (fp8_outs.is_empty() || fp8_k == k_cols)
                {
                    fp8_k = k_cols;
                    fp8_outs.push((y, wbuf, scales, n_rows, false));
                    continue;
                }
            }
            mix_other.push((w, sc.x_mix, y));
        }
        if !fp8_outs.is_empty() {
            let (x8, xsc) = mix_pq.fp8.unwrap();
            if !backend.gemm_fp8_prequant_multi_rows_out_fmt(
                x8, xsc, &fp8_outs, total_rows, fp8_k, stream,
            )? {
                return Err(smalltide_core::SmallTideError::Unsupported(
                    "gemm_fp8_prequant_multi_rows_out_fmt(short_batch_dsa)".into(),
                ));
            }
        }
        if let Some(ref idx) = dsa.indexer {
            // `pos_b + w_rows_b <= topk` guarantees dense causal attention; only `idx.wk` is
            // needed to populate `ik_cache` for future decode steps.
            mix_other.push((&idx.wk, sc.x_mix, sc.dsa_k_idx));
        }
        nc_run_bf16_shared_projs(backend, &mix_other, mix_pq, total_rows, stream)?;
    } else {
        let mut projs: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> =
            Vec::with_capacity(4 + extra_projs.len());
        projs.extend_from_slice(extra_projs);
        projs.push((&dsa.wq, sc.x_mix, sc.dsa_q));
        projs.push((&dsa.wk, sc.x_mix, sc.dsa_k));
        projs.push((&dsa.wv, sc.x_mix, sc.dsa_v));
        if let Some(ref idx) = dsa.indexer {
            projs.push((&idx.wk, sc.x_mix, sc.dsa_k_idx));
        }
        matmul_multi_rows(backend, &projs, total_rows, stream)?;
    }

    let use_batch_verify = b_len >= 2
        && b_len <= NC_BATCH_MAX_LANES
        && nc_batch_verify_kernels_enabled()
        && backend.supports_nemochonk_verify_batch_kernels();

    let (k_ln_w, k_ln_b) = if let Some(ref idx) = dsa.indexer {
        (idx.k_ln_w, idx.k_ln_b)
    } else {
        backend.zero_f32(
            sc.dsa_k_idx,
            (total_rows * cfg.dsa_head_dim).max(cfg.dsa_head_dim),
            stream,
        )?;
        let dummy_ln = sc.dsa_k_idx.slice(0, cfg.dsa_head_dim * 4);
        (dummy_ln, dummy_ln)
    };

    if use_batch_verify && kv_pool.bf16_mode && !ik_pool.fp8_mode {
        let kv_lanes: Vec<(DeviceBuf, usize, usize, usize)> = (0..b_len)
            .map(|b| {
                (
                    lanes[lane_indices[b]].page_table_gpu,
                    pos_list[b],
                    row_offsets[b],
                    w_rows_list[b],
                )
            })
            .collect();
        backend.nemochonk_dsa_kv_store_bf16_verify_batch(
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            ik_pool.ik_cache[dsa_layer_idx],
            sc.dsa_k,
            sc.dsa_v,
            sc.dsa_k_idx,
            k_ln_w,
            k_ln_b,
            &kv_lanes,
            ln_eps,
            stream,
        )?;
    } else if use_batch_verify && !kv_pool.bf16_mode && ik_pool.fp8_mode {
        let kv_lanes: Vec<(DeviceBuf, usize, usize, usize)> = (0..b_len)
            .map(|b| {
                (
                    lanes[lane_indices[b]].page_table_gpu,
                    pos_list[b],
                    row_offsets[b],
                    w_rows_list[b],
                )
            })
            .collect();
        backend.nemochonk_dsa_kv_store_fp8_verify_batch(
            kv_pool.k_cache[dsa_layer_idx],
            kv_pool.k_scales[dsa_layer_idx],
            kv_pool.v_cache[dsa_layer_idx],
            kv_pool.v_scales[dsa_layer_idx],
            ik_pool.ik_cache[dsa_layer_idx],
            ik_pool.ik_scales[dsa_layer_idx],
            sc.dsa_k,
            sc.dsa_v,
            sc.dsa_k_idx,
            k_ln_w,
            k_ln_b,
            &kv_lanes,
            ln_eps,
            stream,
        )?;
    } else {
        for b in 0..b_len {
            let r0 = row_offsets[b];
            let wr = w_rows_list[b];
            dsa_kv_store_dispatch(
                backend,
                kv_pool,
                ik_pool,
                dsa_layer_idx,
                sc.dsa_k.slice(r0 * kv_dsa * 4, wr * kv_dsa * 4),
                sc.dsa_v.slice(r0 * kv_dsa * 4, wr * kv_dsa * 4),
                sc.dsa_k_idx
                    .slice(r0 * cfg.dsa_head_dim * 4, wr * cfg.dsa_head_dim * 4),
                k_ln_w,
                k_ln_b,
                lanes[lane_indices[b]].page_table_gpu,
                pos_list[b],
                wr,
                ln_eps,
                stream,
            )?;
        }
    }

    // All lanes satisfy `pos_b + w_rows_b <= topk` -> dense causal attention, `num_splits = 1`
    // (never touches `sc.dsa_part_o/m/l`!).
    if use_batch_verify {
        let attn_lanes: Vec<(DeviceBuf, Option<DeviceBuf>, usize, usize, usize, usize)> = (0..b_len)
            .map(|b| {
                (
                    lanes[lane_indices[b]].page_table_gpu,
                    None,
                    pos_list[b],
                    row_offsets[b],
                    w_rows_list[b],
                    1,
                )
            })
            .collect();
        if kv_pool.bf16_mode {
            backend.nemochonk_dsa_mqa_attn_bf16_verify_batch(
                sc.dsa_out,
                sc.dsa_part_o,
                sc.dsa_part_m,
                sc.dsa_part_l,
                sc.dsa_q,
                kv_pool.k_cache[dsa_layer_idx],
                kv_pool.v_cache[dsa_layer_idx],
                &attn_lanes,
                cfg.n_q_heads,
                topk,
                stream,
            )?;
        } else {
            backend.nemochonk_dsa_mqa_attn_verify_batch(
                sc.dsa_out,
                sc.dsa_part_o,
                sc.dsa_part_m,
                sc.dsa_part_l,
                sc.dsa_q,
                kv_pool.k_cache[dsa_layer_idx],
                kv_pool.k_scales[dsa_layer_idx],
                kv_pool.v_cache[dsa_layer_idx],
                kv_pool.v_scales[dsa_layer_idx],
                &attn_lanes,
                cfg.n_q_heads,
                topk,
                stream,
            )?;
        }
    } else {
        for b in 0..b_len {
            let r0 = row_offsets[b];
            let wr = w_rows_list[b];
            dsa_mqa_attn_dispatch(
                backend,
                kv_pool,
                dsa_layer_idx,
                sc.dsa_out.slice(r0 * q_dsa * 4, wr * q_dsa * 4),
                sc.dsa_part_o,
                sc.dsa_part_m,
                sc.dsa_part_l,
                sc.dsa_q.slice(r0 * q_dsa * 4, wr * q_dsa * 4),
                lanes[lane_indices[b]].page_table_gpu,
                None,
                cfg.n_q_heads,
                pos_list[b],
                wr,
                topk,
                1,
                stream,
            )?;
        }
    }

    if total_rows > 64 && subout_bf16 {
        match dsa.wo {
            NemoChonkLinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                if n_rows >= 16
                    && k_cols % 32 == 0
                    && backend.gemm_fp8_rows_bf16_out(
                        sc.u_mix, sc.dsa_out, w, scales, total_rows, n_rows, k_cols, stream,
                    )?
                {
                    return Ok(true);
                }
            }
            NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. } => {
                if n_rows % 128 == 0
                    && k_cols % 32 == 0
                    && backend.gemm_bf16_rows_bf16_out(
                        sc.u_mix, sc.dsa_out, w, total_rows, n_rows, k_cols, stream,
                    )?
                {
                    return Ok(true);
                }
            }
            _ => {}
        }
    }
    dsa.wo
        .matmul_rows(backend, sc.u_mix, sc.dsa_out, total_rows, stream)?;
    Ok(false)
}

/// Wave 15A: Batched short-prompt trunk prefill across `B = 2..=8` simultaneous prompts where
/// each lane has `1 <= len <= 512`, `pos + len <= cfg.dsa_topk` (dense causal DSA, no indexer),
/// no image spans, and `sum(len) <= sc.max_rows.min(NC_SHORT_PREFILL_MAX_TOTAL_ROWS)`.
///
/// Batches ALL dense projections (`gemm_bf16_tma` / `gemm_fp8_3s`), Wide Residual norms,
/// Shortcut MoE (`down_proj`, `gate`, `router_topk10`, `moe_w1`, `moe_w2`, `up_proj`, shared FFN),
/// DSA KV store + MQA attention, and a single `B`-row `lm_head` across all `B` lanes!
///
/// Leaves every lane's post-`final_norm` hidden states in `sc.final_h[row_off[b]..row_off[b]+len_b]`
/// (for immediate `nemochonk_mtp_kv_sync_rows`), updates `lanes[lane_idx].last_trunk_h`,
/// `has_last_trunk_h = true`, and `pos += len_b`.
#[allow(clippy::too_many_arguments)]
pub fn nemochonk_forward_prefill_short_batch<B: ComputeBackend>(
    backend: &B,
    cfg: &NemoChonkConfig,
    weights: &NemoChonkDenseWeights<B>,
    pager: &mut TideExpertPager<B>,
    kv_pool: &mut Fp8KvPool<B>,
    ik_pool: &NemoChonkIkPool<B>,
    lanes: &mut [NemoChonkSeqState<B>],
    sc: &NemoChonkScratch<B>,
    lane_indices: &[usize],
    tokens: &[&[u32]],
    compute_logits: bool,
    stream: Stream,
) -> Result<()> {
    let b_len = lane_indices.len();
    assert!(
        (2..=NC_BATCH_MAX_LANES).contains(&b_len),
        "short prefill batch_len ({b_len}) must be in 2..={NC_BATCH_MAX_LANES}"
    );
    assert_eq!(tokens.len(), b_len);

    let mut pos_list = [0usize; NC_BATCH_MAX_LANES];
    let mut row_offsets = [0usize; NC_BATCH_MAX_LANES];
    let mut w_rows_list = [0usize; NC_BATCH_MAX_LANES];
    let mut total_rows = 0usize;
    for (b, &lane_idx) in lane_indices.iter().enumerate() {
        assert!(lane_idx < lanes.len(), "lane_idx {lane_idx} out of bounds");
        let len_b = tokens[b].len();
        assert!(
            (1..=NC_SHORT_PREFILL_MAX_LANE_ROWS).contains(&len_b),
            "short prefill lane len ({len_b}) must be in 1..={NC_SHORT_PREFILL_MAX_LANE_ROWS}"
        );
        let pos_b = lanes[lane_idx].pos;
        assert!(
            pos_b + len_b <= cfg.dsa_topk,
            "short prefill lane pos+len ({}) exceeds dsa_topk ({})",
            pos_b + len_b,
            cfg.dsa_topk
        );
        assert!(
            lanes[lane_idx].images.is_empty(),
            "short prefill batch does not support image spans"
        );
        #[cfg(debug_assertions)]
        for prev in 0..b {
            debug_assert_ne!(lane_indices[prev], lane_idx, "duplicate lane index in short prefill batch");
        }
        pos_list[b] = pos_b;
        row_offsets[b] = total_rows;
        w_rows_list[b] = len_b;
        total_rows += len_b;
    }
    let max_total = sc.max_rows.min(NC_SHORT_PREFILL_MAX_TOTAL_ROWS);
    assert!(
        total_rows <= max_total,
        "short prefill total_rows ({total_rows}) > max ({max_total})"
    );

    let h = cfg.hidden_size;
    for (b, &lane_idx) in lane_indices.iter().enumerate() {
        lanes[lane_idx].ensure_pages(pos_list[b] + w_rows_list[b], kv_pool, stream)?;
    }

    // 1. Gather all `total_rows` token embeddings in Host RAM -> single async H2D into `sc.emb_in`.
    sc.wait_pinned_uploads()?;
    let emb_bytes = total_rows * h * 4;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
        let dst = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, total_rows * h);
        for b in 0..b_len {
            let r0 = row_offsets[b];
            let len_b = w_rows_list[b];
            weights.embed_tokens_into_f32(tokens[b], &mut dst[r0 * h..(r0 + len_b) * h]);
        }
    }
    pager.begin_step_rescues(total_rows);
    pager.wait_pending_adapt(stream)?;
    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
    sc.mark_pinned_uploads(stream)?;

    let bf16_streams =
        nc_bf16_streams_enabled() && (h & 3) == 0 && backend.supports_nemochonk_bf16_streams();
    let fused_rms_quant_fp8 = bf16_streams
        && nc_fused_rms_quant_enabled()
        && total_rows > 64
        && (h & 31) == 0
        && h <= 3072
        && weights.precision != DensePrecision::Bf16
        && backend.supports_nemochonk_fused_rms_quant();
    let fused_rms_quant_bf16 = bf16_streams
        && nc_fused_rms_quant_enabled()
        && total_rows > 64
        && (h & 31) == 0
        && h <= 3072
        && weights.precision == DensePrecision::Bf16
        && backend.supports_nemochonk_fused_rms_quant_bf16();
    let subout_bf16 = (fused_rms_quant_fp8
        && nc_subout_bf16_enabled()
        && backend.supports_nemochonk_subout_bf16())
        || (fused_rms_quant_bf16
            && nc_subout_bf16_enabled()
            && backend.supports_nemochonk_fused_w1_relu2_bf16_dense());
    let fused_w1_relu2_bf16 = (fused_rms_quant_fp8
        && nc_fused_w1_relu2_bf16_enabled()
        && backend.supports_nemochonk_fused_w1_relu2_bf16())
        || (fused_rms_quant_bf16
            && nc_fused_w1_relu2_bf16_enabled()
            && backend.supports_nemochonk_fused_w1_relu2_bf16_dense());
    nc_repeat_hc(
        backend,
        bf16_streams,
        sc.streams,
        sc.emb_in,
        total_rows,
        cfg.num_residuals,
        h,
        stream,
    )?;

    let mut mix_pq = NcPreQuant::default();
    let mut sc_pq = NcPreQuant::default();

    if let Some(bw0) = weights.blocks.first() {
        if let NemoChonkFfnWeights::ShortcutMoe(ref moe0) = bw0.ffn {
            nc_wide_read_dual_rmsnorm(
                backend,
                bf16_streams,
                sc.x_mix,
                sc.x_sc,
                sc.streams,
                bw0.attn_conn.read_alpha,
                bw0.attn_norm_w,
                moe0.shortcut_alpha,
                moe0.shortcut_pre_norm_w,
                total_rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        } else {
            nc_wide_read_rmsnorm(
                backend,
                bf16_streams,
                sc.x_mix,
                sc.streams,
                bw0.attn_conn.read_alpha,
                Some(bw0.attn_norm_w),
                total_rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        }
    }

    let mut ffn_sparse_idx = 0usize;
    for (bi, bw) in weights.blocks.iter().enumerate() {
        let fused_sc_projs: [(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf); 2];
        let extra_slice: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)] =
            if let NemoChonkFfnWeights::ShortcutMoe(ref moe) = bw.ffn {
                fused_sc_projs = [
                    (&moe.gate, sc.x_sc, sc.router_logits),
                    (&moe.down_proj, sc.x_sc, sc.moe_z_in),
                ];
                &fused_sc_projs
            } else {
                &[]
            };

        let u_mix_bf16 = match bw.mixer {
            NemoChonkMixerWeights::Gdp(ref gdp) => run_gdp_short_batch_pq(
                backend,
                cfg,
                gdp,
                bw.spec.mixer_type_idx,
                lanes,
                lane_indices,
                &row_offsets[..b_len],
                &w_rows_list[..b_len],
                total_rows,
                sc,
                extra_slice,
                mix_pq,
                sc_pq,
                subout_bf16,
                stream,
            )?,
            NemoChonkMixerWeights::Dsa(ref dsa) => run_dsa_mqa_short_batch_pq(
                backend,
                cfg,
                dsa,
                bw.spec.mixer_type_idx,
                cfg.dsa_topk,
                cfg.dsa_norm_eps,
                kv_pool,
                ik_pool,
                lanes,
                lane_indices,
                &pos_list[..b_len],
                &row_offsets[..b_len],
                &w_rows_list[..b_len],
                total_rows,
                sc,
                extra_slice,
                mix_pq,
                sc_pq,
                subout_bf16,
                stream,
            )?,
        };
        mix_pq = NcPreQuant::default();
        sc_pq = NcPreQuant::default();

        let (pend_u1, pend_u2, pend_gamma, pend_w, pend_u_bf16) = match bw.ffn {
            NemoChonkFfnWeights::None => (
                sc.u_mix,
                None,
                bw.attn_conn.write_gamma,
                bw.attn_conn.write_w,
                u_mix_bf16,
            ),
            NemoChonkFfnWeights::Dense(ref ffn) => {
                let w1_fp8_pq = if fused_rms_quant_fp8 {
                    match ffn.w1 {
                        NemoChonkLinearWeight::Fp8 {
                            w,
                            scales,
                            n_rows,
                            k_cols,
                        } if n_rows >= 16 && k_cols == h => {
                            nc_fp8_only_subbufs(sc.x_ffn, total_rows, h)
                                .map(|(x8, xsc)| (x8, xsc, w, scales, n_rows, k_cols))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let w1_bf16_pq = if fused_rms_quant_bf16 {
                    match ffn.w1 {
                        NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. }
                            if n_rows >= 16 && k_cols == h && k_cols % 32 == 0 =>
                        {
                            nc_bf16_only_subbufs(sc.x_ffn, total_rows, h)
                                .map(|xb| (xb, w, n_rows, k_cols))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let ffn_out_bf16 = if let Some((x8, xsc, w, scales, n_rows, k_cols)) = w1_fp8_pq {
                    nc_wide_write_read_rmsnorm_quant_bf16s_u(
                        backend,
                        None,
                        Some((x8, xsc)),
                        None,
                        sc.streams,
                        sc.u_mix,
                        None,
                        u_mix_bf16,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        ffn.conn.read_alpha,
                        ffn.ffn_norm_w,
                        total_rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    nc_run_fp8_pq_ffn(
                        backend,
                        sc.ffn_inter,
                        sc.u_ffn,
                        x8,
                        xsc,
                        w,
                        scales,
                        n_rows,
                        k_cols,
                        &ffn.w2,
                        total_rows,
                        cfg.clamp_scale,
                        fused_w1_relu2_bf16,
                        subout_bf16,
                        "short_batch_dense",
                        stream,
                    )?
                } else if let Some((xb, w, n_rows, k_cols)) = w1_bf16_pq {
                    nc_wide_write_read_rmsnorm_quant_bf16s_u(
                        backend,
                        None,
                        None,
                        Some(xb),
                        sc.streams,
                        sc.u_mix,
                        None,
                        u_mix_bf16,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        ffn.conn.read_alpha,
                        ffn.ffn_norm_w,
                        total_rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    nc_run_bf16_pq_ffn(
                        backend,
                        sc.ffn_inter,
                        sc.u_ffn,
                        xb,
                        w,
                        n_rows,
                        k_cols,
                        &ffn.w2,
                        total_rows,
                        cfg.clamp_scale,
                        fused_w1_relu2_bf16,
                        subout_bf16,
                        "short_batch_dense_bf16",
                        stream,
                    )?
                } else {
                    if u_mix_bf16 {
                        backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
                            Some(sc.x_ffn),
                            None,
                            None,
                            sc.streams,
                            sc.u_mix,
                            None,
                            bw.attn_conn.write_gamma,
                            bw.attn_conn.write_w,
                            ffn.conn.read_alpha,
                            ffn.ffn_norm_w,
                            total_rows,
                            h,
                            cfg.norm_eps,
                            stream,
                        )?;
                    } else {
                        nc_wide_write_read_rmsnorm(
                            backend,
                            bf16_streams,
                            sc.x_ffn,
                            sc.streams,
                            sc.u_mix,
                            None,
                            bw.attn_conn.write_gamma,
                            bw.attn_conn.write_w,
                            ffn.conn.read_alpha,
                            Some(ffn.ffn_norm_w),
                            total_rows,
                            h,
                            cfg.norm_eps,
                            stream,
                        )?;
                    }
                    if total_rows <= sparse_w2_max_rows() && ffn.w2.is_neuron_major() {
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
                            total_rows,
                            cfg.clamp_scale,
                            stream,
                        )?;
                        ffn.w2.matmul_rows_sparse(
                            backend,
                            sc.u_ffn,
                            sc.ffn_inter,
                            cur_nz,
                            total_rows,
                            stream,
                        )?;
                    } else {
                        nc_ffn_relu2_w2(
                            backend,
                            &ffn.w1,
                            &ffn.w2,
                            sc.u_ffn,
                            sc.ffn_inter,
                            sc.x_ffn,
                            total_rows,
                            cfg.clamp_scale,
                            stream,
                        )?;
                    }
                    false
                };
                (
                    sc.u_ffn,
                    None,
                    ffn.conn.write_gamma,
                    ffn.conn.write_w,
                    ffn_out_bf16,
                )
            }
            NemoChonkFfnWeights::ShortcutMoe(ref moe) => {
                let sw1_fp8_pq = if fused_rms_quant_fp8 {
                    match moe.shared_w1 {
                        NemoChonkLinearWeight::Fp8 {
                            w,
                            scales,
                            n_rows,
                            k_cols,
                        } if n_rows >= 16 && k_cols == h => {
                            nc_fp8_only_subbufs(sc.x_ffn, total_rows, h)
                                .map(|(x8, xsc)| (x8, xsc, w, scales, n_rows, k_cols))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let sw1_bf16_pq = if fused_rms_quant_bf16 {
                    match moe.shared_w1 {
                        NemoChonkLinearWeight::Bf16 { w, n_rows, k_cols, .. }
                            if n_rows >= 16 && k_cols == h && k_cols % 32 == 0 =>
                        {
                            nc_bf16_only_subbufs(sc.x_ffn, total_rows, h)
                                .map(|xb| (xb, w, n_rows, k_cols))
                        }
                        _ => None,
                    }
                } else {
                    None
                };
                let mut moe_out_bf16 = false;
                if let Some((x8, xsc, ..)) = sw1_fp8_pq {
                    nc_wide_write_read_rmsnorm_quant_bf16s_u(
                        backend,
                        None,
                        Some((x8, xsc)),
                        None,
                        sc.streams,
                        sc.u_mix,
                        None,
                        u_mix_bf16,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        moe.ffn_conn.read_alpha,
                        moe.ffn_norm_w,
                        total_rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                } else if let Some((xb, ..)) = sw1_bf16_pq {
                    nc_wide_write_read_rmsnorm_quant_bf16s_u(
                        backend,
                        None,
                        None,
                        Some(xb),
                        sc.streams,
                        sc.u_mix,
                        None,
                        u_mix_bf16,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        moe.ffn_conn.read_alpha,
                        moe.ffn_norm_w,
                        total_rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                } else if u_mix_bf16 {
                    backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
                        Some(sc.x_ffn),
                        None,
                        None,
                        sc.streams,
                        sc.u_mix,
                        None,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        moe.ffn_conn.read_alpha,
                        moe.ffn_norm_w,
                        total_rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                } else {
                    nc_wide_write_read_rmsnorm(
                        backend,
                        bf16_streams,
                        sc.x_ffn,
                        sc.streams,
                        sc.u_mix,
                        None,
                        bw.attn_conn.write_gamma,
                        bw.attn_conn.write_w,
                        moe.ffn_conn.read_alpha,
                        Some(moe.ffn_norm_w),
                        total_rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                }
                let sparse_w2 =
                    total_rows <= sparse_w2_max_rows() && moe.shared_w2.is_neuron_major();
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
                        total_rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    moe.shared_w2.matmul_rows_sparse(
                        backend,
                        sc.u_ffn,
                        sc.ffn_inter,
                        cur_nz,
                        total_rows,
                        stream,
                    )?;
                    finish_routed_moe_experts(
                        backend,
                        cfg,
                        pager,
                        sc,
                        moe.moe_layer_idx,
                        moe.routed_norm_w,
                        Some(moe.router_biases),
                        total_rows,
                        None,
                        false,
                        false,
                        stream,
                    )?;
                    moe.up_proj
                        .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, total_rows, stream)?;
                } else if total_rows > 64 {
                    if let Some((x8, xsc, w, scales, n_rows, k_cols)) = sw1_fp8_pq {
                        let up_fp8_pq_ok = nc_fused_rms_quant_enabled()
                            && backend.supports_nemochonk_norm_fp8()
                            && matches!(moe.up_proj, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols % 32 == 0 && k_cols == cfg.moe_latent_dim)
                            && nc_fp8_only_subbufs(sc.moe_z_norm, total_rows, cfg.moe_latent_dim)
                                .is_some();
                        let want_moe_bf16 = subout_bf16 && up_fp8_pq_ok;
                        moe_out_bf16 = nc_run_fp8_pq_ffn(
                            backend,
                            sc.ffn_inter,
                            sc.u_ffn,
                            x8,
                            xsc,
                            w,
                            scales,
                            n_rows,
                            k_cols,
                            &moe.shared_w2,
                            total_rows,
                            cfg.clamp_scale,
                            fused_w1_relu2_bf16,
                            want_moe_bf16,
                            "short_batch_shared",
                            stream,
                        )?;
                    } else if let Some((xb, w, n_rows, k_cols)) = sw1_bf16_pq {
                        let up_bf16_out_ok = matches!(moe.up_proj, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows % 128 == 0 && k_cols % 32 == 0);
                        let want_moe_bf16 = subout_bf16 && up_bf16_out_ok;
                        moe_out_bf16 = nc_run_bf16_pq_ffn(
                            backend,
                            sc.ffn_inter,
                            sc.u_ffn,
                            xb,
                            w,
                            n_rows,
                            k_cols,
                            &moe.shared_w2,
                            total_rows,
                            cfg.clamp_scale,
                            fused_w1_relu2_bf16,
                            want_moe_bf16,
                            "short_batch_shared_bf16",
                            stream,
                        )?;
                    } else {
                        moe.shared_w1
                            .matmul_rows(backend, sc.ffn_inter, sc.x_ffn, total_rows, stream)?;
                        nc_w2_from_relu2(
                            backend,
                            &moe.shared_w2,
                            sc.u_ffn,
                            sc.ffn_inter,
                            moe.shared_w1.n_rows(),
                            total_rows,
                            cfg.clamp_scale,
                            stream,
                        )?;
                    }
                    finish_routed_moe_and_up_proj(
                        backend,
                        cfg,
                        pager,
                        sc,
                        moe.moe_layer_idx,
                        moe.routed_norm_w,
                        &moe.up_proj,
                        Some(moe.router_biases),
                        total_rows,
                        None,
                        false,
                        false,
                        moe_out_bf16,
                        stream,
                    )?;
                } else {
                    moe.shared_w1.matmul_rows_clamped_relu2(
                        backend,
                        sc.ffn_inter,
                        sc.x_ffn,
                        total_rows,
                        cfg.clamp_scale,
                        stream,
                    )?;
                    moe.shared_w2
                        .matmul_rows(backend, sc.u_ffn, sc.ffn_inter, total_rows, stream)?;
                    finish_routed_moe_experts(
                        backend,
                        cfg,
                        pager,
                        sc,
                        moe.moe_layer_idx,
                        moe.routed_norm_w,
                        Some(moe.router_biases),
                        total_rows,
                        None,
                        false,
                        false,
                        stream,
                    )?;
                    moe.up_proj
                        .matmul_rows(backend, sc.u_routed, sc.moe_z_norm, total_rows, stream)?;
                }
                (
                    sc.u_ffn,
                    Some(sc.u_routed),
                    moe.ffn_conn.write_gamma,
                    moe.ffn_conn.write_w,
                    moe_out_bf16,
                )
            }
        };

        if let Some(next_bw) = weights.blocks.get(bi + 1) {
            let mut next_a_f32 = Some(sc.x_mix);
            let mut next_a_fp8 = None;
            let mut next_a_bf16 = None;
            if fused_rms_quant_fp8 {
                match next_bw.mixer {
                    NemoChonkMixerWeights::Gdp(ref gdp) => {
                        let fp8_ok = matches!(gdp.wqkv, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h)
                            && matches!(gdp.wo_gate, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h);
                        let bf16_ok = matches!(gdp.w_decay, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h)
                            && matches!(gdp.w_beta, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h);
                        if fp8_ok {
                            if bf16_ok {
                                if let Some((x8, xsc, xb)) = nc_quant_subbufs(sc.x_mix, total_rows, h) {
                                    next_a_f32 = None;
                                    next_a_fp8 = Some((x8, xsc));
                                    next_a_bf16 = Some(xb);
                                }
                            } else if let Some((x8, xsc, _)) = nc_quant_subbufs(sc.x_ffn, total_rows, h) {
                                next_a_f32 = Some(sc.x_mix);
                                next_a_fp8 = Some((x8, xsc));
                                next_a_bf16 = None;
                            }
                        }
                    }
                    NemoChonkMixerWeights::Dsa(ref dsa) => {
                        let fp8_ok = matches!(dsa.wq, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h)
                            && matches!(dsa.wk, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h)
                            && matches!(dsa.wv, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h);
                        let idx_bf16 = dsa.indexer.as_ref().map_or(false, |idx| {
                            matches!(idx.wk, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h)
                        });
                        if fp8_ok {
                            if let Some((x8, xsc, xb)) = nc_quant_subbufs(sc.x_ffn, total_rows, h) {
                                next_a_f32 = Some(sc.x_mix);
                                next_a_fp8 = Some((x8, xsc));
                                next_a_bf16 = idx_bf16.then_some(xb);
                            }
                        }
                    }
                }
            } else if fused_rms_quant_bf16 {
                match next_bw.mixer {
                    NemoChonkMixerWeights::Gdp(ref gdp) => {
                        let bf16_ok = matches!(gdp.wqkv, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                            && matches!(gdp.wo_gate, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                            && matches!(gdp.w_decay, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h && k_cols % 32 == 0)
                            && matches!(gdp.w_beta, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h && k_cols % 32 == 0);
                        if bf16_ok {
                            if let Some(xb) = nc_bf16_only_subbufs(sc.x_mix, total_rows, h) {
                                next_a_f32 = None;
                                next_a_bf16 = Some(xb);
                            }
                        }
                    }
                    NemoChonkMixerWeights::Dsa(ref dsa) => {
                        let bf16_ok = matches!(dsa.wq, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                            && matches!(dsa.wk, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                            && matches!(dsa.wv, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0);
                        if bf16_ok {
                            if let Some(xb) = nc_bf16_only_subbufs(sc.x_ffn, total_rows, h) {
                                next_a_f32 = Some(sc.x_mix);
                                next_a_bf16 = Some(xb);
                            }
                        }
                    }
                }
            }
            if let NemoChonkFfnWeights::ShortcutMoe(ref next_moe) = next_bw.ffn {
                let mut next_b_f32 = Some(sc.x_sc);
                let mut next_b_fp8 = None;
                let mut next_b_bf16 = None;
                if fused_rms_quant_fp8 {
                    let fp8_ok = matches!(next_moe.down_proj, NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h);
                    let bf16_ok = matches!(next_moe.gate, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h);
                    if fp8_ok && bf16_ok {
                        if total_rows >= 256 && h % 32 == 0 && backend.supports_gemm_bf16w_fp8x() {
                            if let Some((sc8, scs)) =
                                nc_fp8_only_subbufs(sc.x_sc, total_rows, h)
                            {
                                next_b_f32 = None;
                                next_b_fp8 = Some((sc8, scs));
                                next_b_bf16 = None;
                            }
                        } else if let Some((sc8, scs, scb)) =
                            nc_quant_subbufs(sc.x_sc, total_rows, h)
                        {
                            next_b_f32 = None;
                            next_b_fp8 = Some((sc8, scs));
                            next_b_bf16 = Some(scb);
                        }
                    }
                } else if fused_rms_quant_bf16 {
                    let bf16_ok = matches!(next_moe.down_proj, NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } if n_rows >= 16 && k_cols == h && k_cols % 32 == 0)
                        && matches!(next_moe.gate, NemoChonkLinearWeight::Bf16 { k_cols, .. } if k_cols == h && k_cols % 32 == 0);
                    if bf16_ok {
                        if let Some(scb) = nc_bf16_only_subbufs(sc.x_sc, total_rows, h) {
                            next_b_f32 = None;
                            next_b_bf16 = Some(scb);
                        }
                    }
                }
                if next_a_fp8.is_some()
                    || next_b_fp8.is_some()
                    || next_a_bf16.is_some()
                    || next_b_bf16.is_some()
                {
                    nc_wide_write_read_dual_rmsnorm_quant_bf16s_u(
                        backend,
                        next_a_f32,
                        next_a_fp8,
                        next_a_bf16,
                        next_b_f32,
                        next_b_fp8,
                        next_b_bf16,
                        sc.streams,
                        pend_u1,
                        pend_u2,
                        pend_u_bf16,
                        pend_gamma,
                        pend_w,
                        next_bw.attn_conn.read_alpha,
                        next_bw.attn_norm_w,
                        next_moe.shortcut_alpha,
                        next_moe.shortcut_pre_norm_w,
                        total_rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                    mix_pq = NcPreQuant {
                        fp8: next_a_fp8,
                        bf16: next_a_bf16,
                    };
                    sc_pq = NcPreQuant {
                        fp8: next_b_fp8,
                        bf16: next_b_bf16,
                    };
                } else if pend_u_bf16 {
                    backend.nemochonk_wide_write_read_dual_rmsnorm_quant_bf16s_ubf16(
                        Some(sc.x_mix),
                        None,
                        None,
                        Some(sc.x_sc),
                        None,
                        None,
                        sc.streams,
                        pend_u1,
                        pend_u2,
                        pend_gamma,
                        pend_w,
                        next_bw.attn_conn.read_alpha,
                        next_bw.attn_norm_w,
                        next_moe.shortcut_alpha,
                        next_moe.shortcut_pre_norm_w,
                        total_rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                } else {
                    nc_wide_write_read_dual_rmsnorm(
                        backend,
                        bf16_streams,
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
                        total_rows,
                        h,
                        cfg.norm_eps,
                        stream,
                    )?;
                }
            } else if next_a_fp8.is_some() || next_a_bf16.is_some() {
                nc_wide_write_read_rmsnorm_quant_bf16s_u(
                    backend,
                    next_a_f32,
                    next_a_fp8,
                    next_a_bf16,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_u_bf16,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    next_bw.attn_norm_w,
                    total_rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
                mix_pq = NcPreQuant {
                    fp8: next_a_fp8,
                    bf16: next_a_bf16,
                };
            } else if pend_u_bf16 {
                backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
                    Some(sc.x_mix),
                    None,
                    None,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    next_bw.attn_norm_w,
                    total_rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
            } else {
                nc_wide_write_read_rmsnorm(
                    backend,
                    bf16_streams,
                    sc.x_mix,
                    sc.streams,
                    pend_u1,
                    pend_u2,
                    pend_gamma,
                    pend_w,
                    next_bw.attn_conn.read_alpha,
                    Some(next_bw.attn_norm_w),
                    total_rows,
                    h,
                    cfg.norm_eps,
                    stream,
                )?;
            }
        } else if pend_u_bf16 {
            backend.nemochonk_wide_write_read_rmsnorm_quant_bf16s_ubf16(
                Some(sc.final_h),
                None,
                None,
                sc.streams,
                pend_u1,
                pend_u2,
                pend_gamma,
                pend_w,
                weights.readout_alpha,
                weights.final_norm_w,
                total_rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        } else {
            nc_wide_write_read_rmsnorm(
                backend,
                bf16_streams,
                sc.final_h,
                sc.streams,
                pend_u1,
                pend_u2,
                pend_gamma,
                pend_w,
                weights.readout_alpha,
                Some(weights.final_norm_w),
                total_rows,
                h,
                cfg.norm_eps,
                stream,
            )?;
        }
    }
    if (ffn_sparse_idx & 1) == 1 {
        backend.zero_f32(sc.ffn_nz_meta[0], 1, stream)?;
    }

    if weights.blocks.is_empty() {
        nc_wide_read_rmsnorm(
            backend,
            bf16_streams,
            sc.final_h,
            sc.streams,
            weights.readout_alpha,
            Some(weights.final_norm_w),
            total_rows,
            h,
            cfg.norm_eps,
            stream,
        )?;
    }

    // Gather each lane's last-token hidden state into `last_trunk_h` (for MTP) and tightly packed
    // `sc.mtp_res[0..B*h]` (for ONE batched `B`-row `lm_head` matmul!).
    let mut copies: Vec<(DeviceBuf, DeviceBuf, usize)> = Vec::with_capacity(b_len * 2);
    for (b, &lane_idx) in lane_indices.iter().enumerate() {
        let last_row = row_offsets[b] + w_rows_list[b] - 1;
        let src = sc.final_h.slice(last_row * h * 4, h * 4);
        copies.push((lanes[lane_idx].last_trunk_h, src, h));
        if compute_logits {
            copies.push((sc.mtp_res.slice(b * h * 4, h * 4), src, h));
        }
        lanes[lane_idx].has_last_trunk_h = true;
    }
    backend.vec_copy_batch(&copies, stream)?;

    if compute_logits {
        weights
            .lm_head
            .matmul_rows(backend, sc.logits, sc.mtp_res, b_len, stream)?;
    }

    for (b, &lane_idx) in lane_indices.iter().enumerate() {
        lanes[lane_idx].pos = pos_list[b] + w_rows_list[b];
    }
    Ok(())
}
