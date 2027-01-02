//! Full forward pass for Qwen4-35B-A3B (`rows = 1` decode, `rows <= 8` DFlash2 verify, and
//! `rows <= max_rows` chunked prefill), 100% generic over `B: ComputeBackend` (CUDA & ROCm HIP!).

static MXFP8_MIN_ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
static MXFP8_MLP_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();

#[inline]
fn mxfp8_min_rows() -> usize {
    *MXFP8_MIN_ROWS.get_or_init(|| {
        std::env::var("SMALLTIDE_PREFILL_MXFP8_MIN_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(512)
    })
}

#[inline]
fn mxfp8_mlp_on() -> bool {
    *MXFP8_MLP_ON.get_or_init(|| {
        std::env::var("SMALLTIDE_PREFILL_MXFP8_MLP").map_or(true, |v| v.trim() != "0")
    })
}


use crate::config::Qwen4Config;
use crate::dream_tap::{
    apply_lora_branch, download_f32, download_u32, stream_target_sketch, upload_u32,
    pre_target_apply, pre_target_stash, value_target_forward_hook, Qwen4PreQsaBufs, Qwen4DreamHooks, Qwen4StreamOp, QWEN4_ROLE_ATTN_OUT, QWEN4_ROLE_SHARED_DOWN,
};
use crate::kv_pager::Qwen4KvPool;
use crate::pager::Qwen4TidePager;
use crate::ple::PleNgramStore;
use crate::state::{Qwen4Scratch, Qwen4SeqState};
use crate::vision::{build_mrope_chunk, QWEN4_IMAGE_PAD, QWEN4_VIDEO_PAD};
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

fn matmul_multi_rows_prequant<B: ComputeBackend>(
    backend: &B,
    items: &[(&crate::weights::Qwen4LinearWeight, smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)],
    rows: usize,
    x_buf: smalltide_core::DeviceBuf,
    x_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>,
    stream: Stream,
) -> Result<()> {
    if rows > 64 {
        if let Some((x8, xsc)) = x_fp8 {
            let mut fp8_outs = Vec::new();
            let mut k_cols = 0usize;
            let mut others = Vec::new();
            for &(w, x, y) in items {
                if x == x_buf {
                    if let crate::weights::Qwen4LinearWeight::Fp8 { w: wbuf, scales, n_rows, k_cols: kc } = *w {
                        k_cols = kc;
                        fp8_outs.push((y, wbuf, scales, n_rows));
                        continue;
                    }
                }
                others.push((w, x, y));
            }
            if !fp8_outs.is_empty() && backend.gemm_fp8_prequant_multi_rows(x8, xsc, &fp8_outs, rows, k_cols, stream)? {
                for (w, x, y) in others {
                    w.matmul_rows(backend, y, x, rows, stream)?;
                }
                return Ok(());
            }
        }
    }
    matmul_multi_rows(backend, items, rows, stream)
}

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
    let (r, _) = run_hc_pre_fp8_inj(backend, cfg, hc, sc, rows, h_norm_ready, false, None, false, x16_out, stream)?;
    Ok(r)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hc_pre_inj<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    rows: usize,
    h_norm_ready: bool,
    inj_ready: bool,
    x16_out: Option<smalltide_core::DeviceBuf>,
    stream: Stream,
) -> Result<bool> {
    let (r, _) = run_hc_pre_fp8_inj(backend, cfg, hc, sc, rows, h_norm_ready, inj_ready, None, false, x16_out, stream)?;
    Ok(r)
}


#[inline]
fn hc_l2_strip_m_sub() -> usize {
    static MSUB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MSUB.get_or_init(|| {
        match std::env::var("SMALLTIDE_HC_L2_STRIP").ok().as_deref().map(str::trim) {
            Some("0") | Some("false") | Some("off") | Some("no") | None | Some("") => 0,
            Some("1") | Some("true") | Some("on") | Some("yes") => 512,
            Some(s) => s.parse::<usize>().ok().filter(|&v| v == 0 || v >= 128).unwrap_or(0),
        }
    })
}

#[inline]
fn hc_l2_strip_enabled() -> bool {
    hc_l2_strip_m_sub() > 0
}

#[inline]
fn hc_fuse_next_inj_enabled() -> bool {
    static EN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *EN.get_or_init(|| {
        std::env::var("SMALLTIDE_HC_FUSE_NEXT_INJ")
            .map(|v| v.trim() == "1")
            .unwrap_or(false)
    })
}

/// Wave 11B.1: L2-resident strip loop (`SMALLTIDE_HC_L2_STRIP`, default `M_SUB = 256`) fusing:
///   `hc_inject_bf16_invrms_fp8(_ninj)` -> `hc.down` (64 full CTAs!) -> `hc_down_silu_fp8`
///   -> `hc_up_mix_reduce_fp8_prefill_invrms` -> in-strip `bf16_to_fp8_rows` (into `sc.hc_up`!)
/// Fixes Wave 8 bug: `sc.hc_inj` stride is `16 * 4 = 64` bytes/row (padded16), NOT `c * 4 = 16`!
#[allow(clippy::too_many_arguments)]
fn run_hc_inject_and_pre_strip_bf16<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    rows: usize,
    y_bf16: bool,
    y_s32: bool,
    want_x_fp8: bool,
    stream: Stream,
) -> Result<(bool, Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>)> {
    let (ok, xf8, _) = run_hc_inject_and_pre_strip_bf16_ex(backend, cfg, hc, sc, rows, y_bf16, y_s32, want_x_fp8, false, stream)?;
    Ok((ok, xf8))
}

#[allow(clippy::too_many_arguments)]
fn run_hc_inject_and_pre_strip_bf16_ex<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    rows: usize,
    y_bf16: bool,
    y_s32: bool,
    want_x_fp8: bool,
    want_x_nvfp4: bool,
    stream: Stream,
) -> Result<(bool, Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>, bool)> {
    run_hc_inject_and_pre_strip_bf16_sliced(
        backend, cfg, hc, sc, sc.hyper, sc.block_out, sc.x_mixed, sc.hc_inj,
        rows, y_bf16, y_s32, want_x_fp8, want_x_nvfp4, stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_hc_inject_and_pre_strip_bf16_sliced<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    hyper_buf: smalltide_core::DeviceBuf,
    block_out_buf: smalltide_core::DeviceBuf,
    x_mixed_buf: smalltide_core::DeviceBuf,
    hc_inj_buf: smalltide_core::DeviceBuf,
    rows: usize,
    y_bf16: bool,
    y_s32: bool,
    want_x_fp8: bool,
    want_x_nvfp4: bool,
    stream: Stream,
) -> Result<(bool, Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>, bool)> {
    let m_sub = hc_l2_strip_m_sub();
    if m_sub == 0 || rows <= 64 {
        return Ok((false, None, false));
    }
    // Never leave a tail strip with nr <= 64 (which would fail e4m3_ok AFTER mutating hyper_buf in-place!).
    let rem = rows % m_sub;
    if rem > 0 && rem <= 64 {
        return Ok((false, None, false));
    }
    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    let (wd, sd, nd, kd) = match &hc.down {
        crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => (*w, *scales, *n_rows, *k_cols),
        _ => return Ok((false, None, false)),
    };
    let (wu, su) = match &hc.up {
        crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. } => (*w, *scales),
        _ => return Ok((false, None, false)),
    };
    let inj_w_opt = match &hc.inject {
        Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, .. }) => Some((*w, *scales, *n_rows)),
        Some(_) => return Ok((false, None, false)),
        None => None,
    };
    let y_eb = if (y_bf16 && !y_s32) || (y_s32 && backend.qwen4_moe_w2_s32_l2hot_enabled()) { 2usize } else { 4usize };
    let use_invrms = backend.qwen4_w4a_invrms_hc_enabled();
    let fuse_ninj = use_invrms && inj_w_opt.is_some() && hc_fuse_next_inj_enabled();
    let x8_bytes = (rows * h).next_multiple_of(256);
    let can_in_strip_q = want_x_fp8 && (x8_bytes + rows * 4 <= sc.hc_up.size_bytes);
    let x8_full = if can_in_strip_q { Some(sc.hc_up.slice(0, x8_bytes)) } else { None };
    let xsc_full = if can_in_strip_q { Some(sc.hc_up.slice(x8_bytes, rows * 4)) } else { None };
    let mut in_strip_q_ok = can_in_strip_q;
    let mut in_strip_nvfp4_ok = can_in_strip_q && want_x_nvfp4;
    let mut r0 = 0usize;
    while r0 < rows {
        let nr = (rows - r0).min(m_sub);
        let hyp_s = hyper_buf.slice(r0 * c * h * 2, nr * c * h * 2);
        let y_s = block_out_buf.slice(r0 * h * y_eb, nr * h * y_eb);
        // Padded-16 stride: 16 floats = 64 bytes per row!
        let inj_s = hc_inj_buf.slice(r0 * 16 * 4, nr * 16 * 4);
        let (h_norm_fp8, ninj_fused) = if fuse_ninj {
            let (wi, si, _) = inj_w_opt.unwrap();
            let p = if y_s32 {
                backend.qwen4_hc_inject_bf16_invrms_fp8_ninj_s32(hyp_s, y_s, inj_s, Some((sc.h_norm, hc.hc_norm, cfg.rms_norm_eps)), Some((inj_s, wi, si)), nr, true, stream)?
            } else {
                backend.qwen4_hc_inject_bf16_invrms_fp8_ninj(hyp_s, y_s, y_bf16, inj_s, Some((sc.h_norm, hc.hc_norm, cfg.rms_norm_eps)), Some((inj_s, wi, si)), nr, true, stream)?
            };
            (p, p.is_some())
        } else if use_invrms {
            let p = if y_s32 {
                backend.qwen4_hc_inject_bf16_invrms_fp8_s32(hyp_s, y_s, inj_s, Some((sc.h_norm, hc.hc_norm, cfg.rms_norm_eps)), nr, true, stream)?
            } else {
                backend.qwen4_hc_inject_bf16_invrms_fp8(hyp_s, y_s, y_bf16, inj_s, Some((sc.h_norm, hc.hc_norm, cfg.rms_norm_eps)), nr, true, stream)?
            };
            (p, false)
        } else {
            let p = if y_s32 {
                backend.qwen4_hc_inject_bf16_norm_fp8_s32(hyp_s, y_s, inj_s, Some((sc.h_norm, hc.hc_norm, cfg.rms_norm_eps)), nr, true, stream)?
            } else {
                backend.qwen4_hc_inject_bf16_norm_fp8(hyp_s, y_s, y_bf16, inj_s, Some((sc.h_norm, hc.hc_norm, cfg.rms_norm_eps)), nr, true, stream)?
            };
            (p, false)
        };
        let (x8, xsc) = match h_norm_fp8 {
            Some(p) => p,
            None => return Ok((false, None, false)),
        };
        let ran_multi = if !ninj_fused {
            if let Some((wi, si, ni)) = inj_w_opt {
                backend.gemm_fp8_prequant_multi_rows_out_fmt(
                    x8, xsc,
                    &[(sc.hc_down, wd, sd, nd, false), (inj_s, wi, si, ni, false)],
                    nr, kd, stream,
                )?
            } else {
                backend.gemm_fp8_prequant_multi_rows_out_fmt(
                    x8, xsc,
                    &[(sc.hc_down, wd, sd, nd, false)],
                    nr, kd, stream,
                )?
            }
        } else {
            backend.gemm_fp8_prequant_multi_rows_out_fmt(
                x8, xsc,
                &[(sc.hc_down, wd, sd, nd, false)],
                nr, kd, stream,
            )?
        };
        if !ran_multi { return Ok((false, None, false)); }
        let x_out_s = x_mixed_buf.slice(r0 * h * 2, nr * h * 2);
        static HC_UP_FP8_NORM: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_fp8_norm = *HC_UP_FP8_NORM.get_or_init(|| {
            std::env::var("SMALLTIDE_HC_UP_FP8_NORM").map_or(true, |v| v.trim() != "0")
        });
        let ok_up = if use_invrms && use_fp8_norm {
            if backend.qwen4_hc_up_mix_reduce_fp8_prefill_invrms_fp8norm(
                x_out_s, true, sc.hc_down, wu, su, x8, xsc, nr, c, h, stream,
            )? {
                true
            } else {
                backend.qwen4_hc_up_mix_reduce_fp8_prefill_invrms(
                    x_out_s, true, sc.hc_down, wu, su, hyp_s, sc.h_norm, hc.hc_norm, nr, c, h, stream,
                )?
            }
        } else if use_invrms {
            backend.qwen4_hc_up_mix_reduce_fp8_prefill_invrms(
                x_out_s, true, sc.hc_down, wu, su, hyp_s, sc.h_norm, hc.hc_norm, nr, c, h, stream,
            )?
        } else {
            backend.qwen4_hc_up_mix_reduce_fp8_prefill(
                x_out_s, true, sc.hc_down, wu, su, sc.h_norm, nr, c, h, stream,
            )?
        };
        if !ok_up {
            return Ok((false, None, false));
        }
        if in_strip_q_ok {
            let x8_s = x8_full.unwrap().slice(r0 * h, nr * h);
            let xsc_s = xsc_full.unwrap().slice(r0 * 4, nr * 4);
            if in_strip_nvfp4_ok {
                if backend.qwen4_bf16_to_fp8_and_nvfp4_rows_into(x8_s, xsc_s, x_out_s, nr, rows, r0, h, stream)? {
                    in_strip_q_ok = true;
                } else {
                    in_strip_nvfp4_ok = false;
                    in_strip_q_ok = backend.qwen4_bf16_to_fp8_rows_into(x8_s, xsc_s, x_out_s, nr, h, stream)?;
                }
            } else {
                in_strip_q_ok = backend.qwen4_bf16_to_fp8_rows_into(x8_s, xsc_s, x_out_s, nr, h, stream)?;
            }
        }
        r0 += nr;
    }
    let x_fp8 = if want_x_fp8 {
        if in_strip_q_ok {
            Some((x8_full.unwrap(), xsc_full.unwrap()))
        } else {
            backend.qwen4_bf16_to_fp8_rows(x_mixed_buf, rows, h, stream)?
        }
    } else {
        None
    };
    Ok((true, x_fp8, in_strip_q_ok && in_strip_nvfp4_ok))
}

#[allow(clippy::too_many_arguments)]
fn run_hc_pre_w4a_bf16<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    rows: usize,
    h_norm_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>,
    h_norm_is_invrms: bool,
    inj_ready: bool,
    want_x_bf16: bool,
    want_x_fp8: bool,
    stream: Stream,
) -> Result<(bool, Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>)> {
    run_hc_pre_w4a_bf16_sliced(
        backend, cfg, hc, sc, sc.hyper, sc.x_mixed, sc.hc_inj,
        rows, h_norm_fp8, h_norm_is_invrms, inj_ready, want_x_bf16, want_x_fp8, stream,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_hc_pre_w4a_bf16_sliced<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    hyper_buf: smalltide_core::DeviceBuf,
    x_mixed_buf: smalltide_core::DeviceBuf,
    hc_inj_buf: smalltide_core::DeviceBuf,
    rows: usize,
    h_norm_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>,
    h_norm_is_invrms: bool,
    inj_ready: bool,
    want_x_bf16: bool,
    want_x_fp8: bool,
    stream: Stream,
) -> Result<(bool, Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>)> {
    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    // Fused hc.down (+ optional hc.inject if not already fused into preceding hc_inject!)
    if hc.down.is_nvfp4() || hc.up.is_nvfp4() {
        return Ok((false, None));
    }
    let mut ran_multi = false;
    if let (
        Some((x8, xsc)),
        crate::weights::Qwen4LinearWeight::Fp8 { w: wd, scales: sd, n_rows: nd, k_cols: kd },
    ) = (h_norm_fp8, &hc.down)
    {
        if !inj_ready {
            if let Some(ref inj) = hc.inject {
                if let crate::weights::Qwen4LinearWeight::Fp8 { w: wi, scales: si, n_rows: ni, .. } = *inj {
                    ran_multi = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        x8,
                        xsc,
                        &[(sc.hc_down, *wd, *sd, *nd, false), (hc_inj_buf, wi, si, ni, false)],
                        rows,
                        *kd,
                        stream,
                    )?;
                }
            } else {
                ran_multi = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                    x8,
                    xsc,
                    &[(sc.hc_down, *wd, *sd, *nd, false)],
                    rows,
                    *kd,
                    stream,
                )?;
            }
        } else {
            ran_multi = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                x8,
                xsc,
                &[(sc.hc_down, *wd, *sd, *nd, false)],
                rows,
                *kd,
                stream,
            )?;
        }
    }
    if !ran_multi {
        return Ok((false, None));
    }
    if let crate::weights::Qwen4LinearWeight::Fp8 { w: wu, scales: su, .. } = hc.up {
        static HC_UP_FP8_NORM_NS: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let use_fp8_norm = *HC_UP_FP8_NORM_NS.get_or_init(|| {
            std::env::var("SMALLTIDE_HC_UP_FP8_NORM").map_or(true, |v| v.trim() != "0")
        });
        let ok_up = if h_norm_is_invrms && use_fp8_norm {
            if let Some((x8, xsc)) = h_norm_fp8 {
                if backend.qwen4_hc_up_mix_reduce_fp8_prefill_invrms_fp8norm(
                    x_mixed_buf, want_x_bf16, sc.hc_down, wu, su, x8, xsc, rows, c, h, stream,
                )? {
                    true
                } else {
                    backend.qwen4_hc_up_mix_reduce_fp8_prefill_invrms(
                        x_mixed_buf, want_x_bf16, sc.hc_down, wu, su, hyper_buf, sc.h_norm, hc.hc_norm, rows, c, h, stream,
                    )?
                }
            } else {
                backend.qwen4_hc_up_mix_reduce_fp8_prefill_invrms(
                    x_mixed_buf, want_x_bf16, sc.hc_down, wu, su, hyper_buf, sc.h_norm, hc.hc_norm, rows, c, h, stream,
                )?
            }
        } else if h_norm_is_invrms {
            backend.qwen4_hc_up_mix_reduce_fp8_prefill_invrms(
                x_mixed_buf,
                want_x_bf16,
                sc.hc_down,
                wu,
                su,
                hyper_buf,
                sc.h_norm,
                hc.hc_norm,
                rows,
                c,
                h,
                stream,
            )?
        } else {
            backend.qwen4_hc_up_mix_reduce_fp8_prefill(
                x_mixed_buf,
                want_x_bf16,
                sc.hc_down,
                wu,
                su,
                sc.h_norm,
                rows,
                c,
                h,
                stream,
            )?
        };
        if ok_up {
            let x_fp8 = if want_x_fp8 && want_x_bf16 {
                backend.qwen4_bf16_to_fp8_rows(x_mixed_buf, rows, h, stream)?
            } else {
                None
            };
            return Ok((true, x_fp8));
        }
    }
    Ok((false, None))
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hc_pre_fp8<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    rows: usize,
    h_norm_ready: bool,
    h_norm_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>,
    want_x_fp8: bool,
    x16_out: Option<smalltide_core::DeviceBuf>,
    stream: Stream,
) -> Result<(bool, Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>)> {
    run_hc_pre_fp8_inj(backend, cfg, hc, sc, rows, h_norm_ready, false, h_norm_fp8, want_x_fp8, x16_out, stream)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_hc_pre_fp8_inj<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    rows: usize,
    h_norm_ready: bool,
    inj_ready: bool,
    h_norm_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>,
    want_x_fp8: bool,
    x16_out: Option<smalltide_core::DeviceBuf>,
    stream: Stream,
) -> Result<(bool, Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>)> {
    run_hc_pre_fp8_inj_sliced(
        backend, cfg, hc, sc, sc.hyper, sc.x_mixed, sc.hc_inj,
        rows, h_norm_ready, inj_ready, h_norm_fp8, want_x_fp8, x16_out, stream,
    )
}

/// Wave S2B.1: Strict BF16 HC pre-block (`hc.down` + `hc.inject` + fused `hc_up_mix_reduce_bf16_prefill`).
/// Uses 100% unmodified official BF16 dense weights; reads BF16 `h_norm` directly (0 `f32_to_bf16` when `h_norm_is_bf16`).
#[allow(clippy::too_many_arguments)]
fn run_hc_pre_strict_bf16_sliced<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    h_norm_buf: smalltide_core::DeviceBuf,
    h_norm_is_bf16: bool,
    x_mixed_buf: smalltide_core::DeviceBuf,
    hc_inj_buf: smalltide_core::DeviceBuf,
    rows: usize,
    want_x_bf16: bool,
    stream: Stream,
) -> Result<bool> {
    if rows <= 64 {
        return Ok(false);
    }
    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    let (wd, nd, kd) = match &hc.down {
        crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } => (*w, *n_rows, *k_cols),
        _ => return Ok(false),
    };
    let wu = match &hc.up {
        crate::weights::Qwen4LinearWeight::Bf16 { w, .. } => *w,
        _ => return Ok(false),
    };
    let inj_w_opt = match &hc.inject {
        Some(crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, .. }) => Some((*w, *n_rows)),
        Some(_) => return Ok(false),
        None => None,
    };
    let hn_bf16 = if h_norm_is_bf16 {
        h_norm_buf
    } else {
        backend.qwen4_f32_to_bf16(sc.hc_up, h_norm_buf, rows * c * h, stream)?;
        sc.hc_up
    };
    if !backend.gemm_bf16_prequant_rows(sc.hc_down, hn_bf16, wd, rows, nd, kd, stream)? {
        return Ok(false);
    }
    if let Some((wi, ni)) = inj_w_opt {
        if !backend.gemm_bf16_prequant_rows(hc_inj_buf, hn_bf16, wi, rows, ni, kd, stream)? {
            return Ok(false);
        }
    }
    backend.qwen4_hc_up_mix_reduce_bf16_prefill(
        x_mixed_buf,
        want_x_bf16,
        sc.hc_down,
        wu,
        hn_bf16,
        rows,
        c,
        h,
        stream,
    )
}

#[inline]
fn strict_hc_invrms_m_sub() -> usize {
    static MSUB: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MSUB.get_or_init(|| {
        match std::env::var("SMALLTIDE_STRICT_HC_INVRMS").ok().as_deref().map(str::trim) {
            Some("0") | Some("false") | Some("off") | Some("no") => 0,
            Some("1") | Some("true") | Some("on") | Some("yes") | None | Some("") => 1024,
            Some(s) => s.parse::<usize>().ok().filter(|&v| v == 0 || v >= 128).unwrap_or(1024),
        }
    })
}

/// Wave S2B.1+: Zero-h_norm 1024-row L2-resident Strict BF16 HC strip:
/// `hc_inject_invrms_ninj_bf16` (0 h_norm write, fused BF16 next_inj!) + `hc_down_invrms_bf16` + `hc_up_invrms_bf16`.
#[allow(clippy::too_many_arguments)]
fn run_hc_inject_and_pre_invrms_strict_bf16<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    hyper_buf: smalltide_core::DeviceBuf,
    block_out_buf: smalltide_core::DeviceBuf,
    x_mixed_buf: smalltide_core::DeviceBuf,
    hc_inj_buf: smalltide_core::DeviceBuf,
    rows: usize,
    y_bf16: bool,
    y_s32: bool,
    stream: Stream,
) -> Result<bool> {
    let m_sub = strict_hc_invrms_m_sub();
    if m_sub == 0 || rows == 0 || cfg.hc_count != 4 || cfg.hidden_size != 2048 || cfg.hc_lowrank != 256 {
        return Ok(false);
    }
    let y_is_fp16 = y_s32 && backend.qwen4_moe_w2_s32_l2hot_enabled();
    if !y_is_fp16 && !y_bf16 {
        return Ok(false);
    }
    let wd = match &hc.down {
        crate::weights::Qwen4LinearWeight::Bf16 { w, .. } => *w,
        _ => return Ok(false),
    };
    let wu = match &hc.up {
        crate::weights::Qwen4LinearWeight::Bf16 { w, .. } => *w,
        _ => return Ok(false),
    };
    let inj_w = match &hc.inject {
        Some(crate::weights::Qwen4LinearWeight::Bf16 { w, .. }) => Some(*w),
        Some(_) => return Ok(false),
        None => None,
    };
    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    let mut r0 = 0usize;
    while r0 < rows {
        let nr = (rows - r0).min(m_sub);
        let hyp_s = hyper_buf.slice(r0 * c * h * 2, nr * c * h * 2);
        let y_s = block_out_buf.slice(r0 * h * 2, nr * h * 2);
        let inj_s = hc_inj_buf.slice(r0 * 16 * 4, nr * 16 * 4);
        let xm_s = x_mixed_buf.slice(r0 * h * 2, nr * h * 2);
        let inv_s = sc.h_norm.slice(0, nr * 4 * 4);
        if !backend.qwen4_hc_inject_invrms_ninj_bf16(
            hyp_s, y_s, y_is_fp16, inj_s, inv_s, hc.hc_norm, inj_w.map(|w| (inj_s, w)), nr, cfg.rms_norm_eps, stream,
        )? {
            return Ok(false);
        }
        if !backend.qwen4_hc_down_invrms_bf16(sc.hc_down, hyp_s, inv_s, hc.hc_norm, wd, nr, stream)? {
            return Ok(false);
        }
        if !backend.qwen4_hc_up_invrms_bf16(xm_s, true, sc.hc_down, wu, hyp_s, inv_s, hc.hc_norm, nr, stream)? {
            return Ok(false);
        }
        r0 += nr;
    }
    Ok(true)
}

/// Wave S2B.1: L2-strip-sliced Strict BF16 HC inject + norm + down + inject + fused up-mix-reduce!
/// Keeps `hyper_bf16` (8 MiB) and `h_norm_bf16` (8 MiB) 100% L2-resident inside 512-row strips on GB10!
#[allow(clippy::too_many_arguments)]
fn run_hc_inject_and_pre_strip_strict_bf16_sliced<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    hyper_buf: smalltide_core::DeviceBuf,
    block_out_buf: smalltide_core::DeviceBuf,
    x_mixed_buf: smalltide_core::DeviceBuf,
    hc_inj_buf: smalltide_core::DeviceBuf,
    rows: usize,
    y_bf16: bool,
    y_s32: bool,
    stream: Stream,
) -> Result<bool> {
    let m_sub = hc_l2_strip_m_sub();
    if m_sub == 0 || rows <= 64 {
        return Ok(false);
    }
    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    let (wd, nd, kd) = match &hc.down {
        crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } => (*w, *n_rows, *k_cols),
        _ => return Ok(false),
    };
    let wu = match &hc.up {
        crate::weights::Qwen4LinearWeight::Bf16 { w, .. } => *w,
        _ => return Ok(false),
    };
    let inj_w_opt = match &hc.inject {
        Some(crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, .. }) => Some((*w, *n_rows)),
        Some(_) => return Ok(false),
        None => None,
    };
    let y_eb = if (y_bf16 && !y_s32) || (y_s32 && backend.qwen4_moe_w2_s32_l2hot_enabled()) { 2usize } else { 4usize };
    let mut r0 = 0usize;
    while r0 < rows {
        let mut nr = (rows - r0).min(m_sub);
        // Never leave a tail strip with <= 64 rows (gemm_bf16_prequant_rows requires > 64 rows!)
        let after = rows - (r0 + nr);
        if after > 0 && after <= 64 {
            nr = rows - r0;
        }
        let hyp_s = hyper_buf.slice(r0 * c * h * 2, nr * c * h * 2);
        let y_s = block_out_buf.slice(r0 * h * y_eb, nr * h * y_eb);
        let inj_s = hc_inj_buf.slice(r0 * 16 * 4, nr * 16 * 4);
        let xm_s = x_mixed_buf.slice(r0 * h * 2, nr * h * 2);
        if y_s32 {
            let _ = backend.qwen4_hc_inject_bf16_norm_fp8_s32(
                hyp_s, y_s, inj_s, Some((sc.h_norm, hc.hc_norm, cfg.rms_norm_eps)), nr, false, stream,
            )?;
        } else {
            let _ = backend.qwen4_hc_inject_bf16_norm_fp8(
                hyp_s, y_s, y_bf16, inj_s, Some((sc.h_norm, hc.hc_norm, cfg.rms_norm_eps)), nr, false, stream,
            )?;
        }
        if !backend.gemm_bf16_prequant_rows(sc.hc_down, sc.h_norm, wd, nr, nd, kd, stream)? {
            return Ok(false);
        }
        if let Some((wi, ni)) = inj_w_opt {
            if !backend.gemm_bf16_prequant_rows(inj_s, sc.h_norm, wi, nr, ni, kd, stream)? {
                return Ok(false);
            }
        }
        if !backend.qwen4_hc_up_mix_reduce_bf16_prefill(xm_s, true, sc.hc_down, wu, sc.h_norm, nr, c, h, stream)? {
            return Ok(false);
        }
        r0 += nr;
    }
    Ok(true)
}

#[allow(clippy::too_many_arguments)]
fn run_hc_pre_fp8_inj_sliced<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    hc: &Qwen4HcWeights,
    sc: &Qwen4Scratch<B>,
    hyper_buf: smalltide_core::DeviceBuf,
    x_mixed_buf: smalltide_core::DeviceBuf,
    hc_inj_buf: smalltide_core::DeviceBuf,
    rows: usize,
    h_norm_ready: bool,
    inj_ready: bool,
    h_norm_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>,
    want_x_fp8: bool,
    x16_out: Option<smalltide_core::DeviceBuf>,
    stream: Stream,
) -> Result<(bool, Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)>)> {
    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    if !h_norm_ready {
        backend.qwen4_rmsnorm_1plus(
            sc.h_norm,
            hyper_buf,
            hc.hc_norm,
            rows,
            c,
            h,
            true,
            cfg.rms_norm_eps,
            stream,
        )?;
    }
    let run_down_with_fp8 = |down_w: &crate::weights::Qwen4LinearWeight| -> Result<bool> {
        if let (
            Some((x8, xsc)),
            crate::weights::Qwen4LinearWeight::Fp8 { w: wd, scales: sd, n_rows: nd, k_cols: kd },
        ) = (h_norm_fp8, down_w)
        {
            return backend.gemm_fp8_prequant_multi_rows(x8, xsc, &[(sc.hc_down, *wd, *sd, *nd)], rows, *kd, stream);
        }
        Ok(false)
    };
    if let Some(ref inj) = hc.inject {
        if rows <= 48 {
            if let (
                crate::weights::Qwen4LinearWeight::Fp8 { w: wd, scales: sd, n_rows: nd, k_cols: kd },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wi, scales: si, n_rows: ni, .. },
            ) = (&hc.down, inj)
            {
                let mut did_sk = false;
                if !inj_ready && rows <= 16 {
                    if let Some((x8, xsc)) = h_norm_fp8 {
                        did_sk = backend.qwen4_hc_down_inj_fp8_prequant_sk(
                            sc.hc_down, hc_inj_buf, x8, xsc,
                            *wd, *sd, *wi, *si,
                            rows, *nd, *ni, *kd, stream,
                        )?;
                    }
                }
                if !did_sk {
                    if inj_ready {
                        // Wave 11C.1: `next_hc.inject` already computed in preceding `hc_inject_4s_f32` -> 32 aligned tiles!
                        backend.qwen4_hc_down_inj_fp8(
                            sc.hc_down, hc_inj_buf, sc.h_norm,
                            *wd, *sd, *wd, *sd,
                            rows, *nd, 0, *kd, stream,
                        )?;
                    } else {
                        // High-occupancy 272-block fused `hc.down + hc.inject` (16x higher SM saturation on 188 SMs!).
                        backend.qwen4_hc_down_inj_fp8(
                            sc.hc_down, hc_inj_buf, sc.h_norm,
                            *wd, *sd, *wi, *si,
                            rows, *nd, *ni, *kd, stream,
                        )?;
                    }
                }
            } else {
                matmul_multi_rows(
                    backend,
                    &[(&hc.down, sc.h_norm, sc.hc_down), (inj, sc.h_norm, hc_inj_buf)],
                    rows,
                    stream,
                )?;
            }
        } else if run_down_with_fp8(&hc.down)? {
            inj.matmul_rows(backend, hc_inj_buf, sc.h_norm, rows, stream)?;
        } else {
            matmul_multi_rows(
                backend,
                &[(&hc.down, sc.h_norm, sc.hc_down), (inj, sc.h_norm, hc_inj_buf)],
                rows,
                stream,
            )?;
        }
    } else if rows <= 16 && h_norm_fp8.is_some() && hc.down.is_fp8() {
        let (x8, xsc) = h_norm_fp8.unwrap();
        let (wd, sd, nd, kd) = match hc.down {
            crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => (w, scales, n_rows, k_cols),
            _ => unreachable!(),
        };
        if !backend.qwen4_hc_down_inj_fp8_prequant_sk(
            sc.hc_down, hc_inj_buf, x8, xsc,
            wd, sd, wd, sd,
            rows, nd, 0, kd, stream,
        )? && !run_down_with_fp8(&hc.down)? {
            hc.down.matmul_rows(backend, sc.hc_down, sc.h_norm, rows, stream)?;
        }
    } else if !run_down_with_fp8(&hc.down)? {
        hc.down.matmul_rows(backend, sc.hc_down, sc.h_norm, rows, stream)?;
    }
    if rows <= 48 {
        if let crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. } = hc.up {
            // Fused `scale_silu(hc_down / 4)` + FP8 `hc.up [8192, 256]` + `hc_mix_reduce -> x_mixed`
            // (+ optional free piggyback `x16_out` across 256 blocks so router kernels skip x->x16!).
            backend.qwen4_hc_up_mix_reduce_fp8(
                x_mixed_buf,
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
            return Ok((x16_out.is_some(), None));
        }
    }
    backend.qwen4_scale_silu(
        sc.hc_down,
        1.0 / (c as f32),
        rows * cfg.hc_lowrank,
        stream,
    )?;
    hc.up.matmul_rows(backend, sc.hc_up, sc.hc_down, rows, stream)?;
    let x_fp8 = backend.qwen4_hc_mix_reduce_fp8(x_mixed_buf, sc.hc_up, sc.h_norm, rows, c, h, want_x_fp8, stream)?;
    Ok((false, x_fp8))
}

/// Executes Qwen4 forward pass over `tokens` (`1 <= tokens.len() <= sc.max_rows`) starting at `state.pos`.
///
/// - Writes final mixed hidden states `[rows, H]` into `x_mixed_buf`.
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
        backend, cfg, weights, ple_store, pager, kv_pool, state, sc, tokens,
        compute_logits_rows, tap_layers, tap_mode, record_conv_hist, None, false, stream,
    )
}

/// Same as `qwen4_forward_rows`, except skips `final_hc_mixer` when `compute_logits_rows == 0`
/// (safe for cold prefill chunks whose callers do NOT read `sc.x_mixed`).
#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_rows_prefill<B: ComputeBackend>(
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
        backend, cfg, weights, ple_store, pager, kv_pool, state, sc, tokens,
        compute_logits_rows, tap_layers, tap_mode, record_conv_hist, None, true, stream,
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
    skip_final_if_no_logits: bool,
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
    //    Map any synthetic prefix-cache media IDs (bit 31 set) back to QWEN4_VIDEO_PAD (bits 31:30 = 11)
    //    or QWEN4_IMAGE_PAD (bits 31:30 = 10) so embed_tokens fallback and PLE n-gram hashes match HF.
    let real_tokens: std::borrow::Cow<'_, [u32]> = if tokens.iter().any(|&t| (t & 0x8000_0000) != 0) {
        std::borrow::Cow::Owned(
            tokens
                .iter()
                .map(|&t| {
                    if (t & 0xC000_0000) == 0xC000_0000 {
                        QWEN4_VIDEO_PAD
                    } else if (t & 0x8000_0000) != 0 {
                        QWEN4_IMAGE_PAD
                    } else {
                        t
                    }
                })
                .collect(),
        )
    } else {
        std::borrow::Cow::Borrowed(tokens)
    };
    let chunk_has_image = state
        .image_spans
        .iter()
        .any(|sp| sp.start < pos0 + rows && sp.end() > pos0);
    let want_ple = ple_store.is_some() && !cfg.ple_layer_indices.is_empty();
    let ple_nh = ple_store.map_or(0, |s| s.meta.num_heads);
    let ple_hd = ple_store.map_or(0, |s| s.meta.head_dim);
    let ple_rel_off = (rows * 4).next_multiple_of(16);
    let gpu_slot_stride = (ple_rel_off + rows * ple_nh.max(1) * 4).next_multiple_of(256);
    let can_gpu_emb_ple = state.image_rows.is_empty()
        && !chunk_has_image
        && weights.embed_tokens_gpu.is_some()
        && (!want_ple || (weights.ple_gpu_table.is_some() && ple_hd == 128 && ple_nh <= 64))
        && gpu_slot_stride * 8 <= sc.pinned_ple.size_bytes
        && gpu_slot_stride <= sc.d_tok_ple_ids.size_bytes;

    if record_conv_hist {
        state.ple.prev_tokens_snap = state.ple.prev_tokens;
    }
    let mut ple_ready = false;
    let mut ple_bytes = 0usize;
    let emb_bytes = rows * h * 4;
    let mut ring_slot = 0usize;
    let mut gpu_upload_bytes = 0usize;

    if can_gpu_emb_ple {
        ring_slot = sc.tok_ple_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 7;
        let base_off = ring_slot * gpu_slot_stride;
        unsafe {
            let sl = &mut backend.pinned_as_mut_slice(sc.pinned_ple)?[base_off..base_off + gpu_slot_stride];
            std::ptr::copy_nonoverlapping(real_tokens.as_ptr() as *const u8, sl.as_mut_ptr(), rows * 4);
            if want_ple {
                let store = ple_store.unwrap();
                let ple_u32 = std::slice::from_raw_parts_mut(sl.as_mut_ptr().add(ple_rel_off) as *mut u32, rows * ple_nh);
                store.meta.compute_ngram_ids_u32_into(&mut state.ple.prev_tokens, &real_tokens, ple_u32);
                ple_ready = true;
                gpu_upload_bytes = ple_rel_off + rows * ple_nh * 4;
            } else {
                gpu_upload_bytes = rows * 4;
            }
        }
    } else {
        sc.wait_pinned_uploads()?;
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
    }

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
    if can_gpu_emb_ple {
        backend.memcpy_h2d_async(sc.d_tok_ple_ids, 0, sc.pinned_ple, ring_slot * gpu_slot_stride, gpu_upload_bytes, stream)?;
    } else {
        backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
        if ple_ready {
            backend.memcpy_h2d_async(sc.ple_emb, 0, sc.pinned_ple, 0, ple_bytes, stream)?;
        }
    }
    let use_pos0_dev = rows <= 8
        && !kv_pool.bf16_mode
        && mrope_pos_opt.is_none()
        && pager.all_resident
        && dream_hooks.is_none()
        && std::env::var("SMALLTIDE_POS0_DEV").map_or(true, |v| v.trim() != "0");
    struct Pos0DevGuard<'a, B: ComputeBackend>(&'a B, bool);
    impl<'a, B: ComputeBackend> Drop for Pos0DevGuard<'a, B> {
        fn drop(&mut self) {
            if self.1 {
                self.0.qwen4_set_pos0_dev(None);
            }
        }
    }
    if use_pos0_dev {
        let pos_off = ring_slot * 128;
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_batch_pos)?;
            sl[pos_off..pos_off + 4].copy_from_slice(&(pos0 as u32).to_le_bytes());
        }
        backend.memcpy_h2d_async(sc.d_batch_pos, 0, sc.pinned_batch_pos, pos_off, 4, stream)?;
        backend.qwen4_set_pos0_dev(Some(sc.d_batch_pos));
    }
    let _pos0_guard = Pos0DevGuard(backend, use_pos0_dev);
    if !can_gpu_emb_ple {
        sc.mark_pinned_uploads(stream)?;
    }
    static SINGLE_PDL_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let single_pdl_on = *SINGLE_PDL_ON.get_or_init(|| {
        std::env::var("SMALLTIDE_SINGLE_SPEC_PDL").map_or(false, |v| v.trim() == "1")
    });
    if rows <= 48 && !single_pdl_on {
        backend.auto_graph_no_pdl(stream, true);
    }
    let gdn_ssm_tag = state.gdn.first().map_or(0u64, |g| g.ssm.id);
    backend.tag_auto_graph(
        stream,
        0x5157_4E34_0000_0000u64
            | (rows as u64)
            | ((record_conv_hist as u64) << 16)
            | (gdn_ssm_tag.wrapping_mul(0x9e37_79b9_7f4a_7c15) & 0xFFFF_0000_0000_0000u64),
    );
    if can_gpu_emb_ple {
        let ok = backend.qwen4_gpu_embed_and_ple(
            sc.emb_in,
            ple_ready.then_some(sc.ple_emb),
            sc.d_tok_ple_ids,
            ple_rel_off,
            weights.embed_tokens_gpu.unwrap(),
            weights.ple_gpu_table,
            weights.ple_gpu_lut,
            rows,
            h,
            ple_nh,
            ple_hd,
            stream,
        )?;
        if !ok {
            return Err(smalltide_core::SmallTideError::Unsupported("qwen4_gpu_embed_and_ple".into()));
        }
    }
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
    let use_w4a_moe_atomic = rows >= 64
        && pager.all_resident
        && pager.expert_dtype == smalltide_core::DType::NVFP4
        && c == 4
        && h == 2048
        && cfg.moe_intermediate_size == 512
        && dream_hooks.is_none()
        && !watch_this
        && backend.qwen4_moe_nvf4_prefill_atomic_enabled();
    let use_bf16_hc = use_w4a_moe_atomic
        && backend.qwen4_w4a_bf16_hc_enabled()
        && weights.layers.iter().all(|l| l.attn_hc.down.is_fp8() && l.attn_hc.up.is_fp8() && l.mlp_hc.down.is_fp8() && l.mlp_hc.up.is_fp8())
        && tap_layers.map_or(true, |_| !matches!(tap_mode, DFlashTapMode::MeanStreams | DFlashTapMode::SumStreams | DFlashTapMode::Stream0 | DFlashTapMode::FinalMixer));
    let use_strict_bf16_hc = !use_bf16_hc
        && rows >= 128
        && pager.all_resident
        && c == 4
        && h == 2048
        && cfg.hc_lowrank == 256
        && dream_hooks.is_none()
        && !watch_this
        && backend.qwen4_strict_bf16_hc_enabled()
        && weights.layers.iter().all(|l| l.attn_hc.down.is_bf16() && l.attn_hc.up.is_bf16() && l.mlp_hc.down.is_bf16() && l.mlp_hc.up.is_bf16())
        && tap_layers.map_or(true, |_| !matches!(tap_mode, DFlashTapMode::MeanStreams | DFlashTapMode::SumStreams | DFlashTapMode::Stream0 | DFlashTapMode::FinalMixer));
    let use_strict_fp8_moe = use_strict_bf16_hc
        && pager.expert_dtype == smalltide_core::DType::FP8B128
        && cfg.moe_intermediate_size == 512
        && backend.qwen4_strict_fp8_moe_enabled();
    let any_bf16_hc = use_bf16_hc || use_strict_bf16_hc;

    // Wave 15.2 + S2B.1: For cold prefill chunks > 4096 on BF16 HC (e.g. 8K/16K), run PLE + attn_hc + GDN/QSA +
    // o_proj + attn_hc_inject in strict 4096-row causal sub-slices, then run shared+MoE across full rows!
    const ATTN_SUB_CHUNK: usize = 4096;
    let use_subchunk = rows > ATTN_SUB_CHUNK
        && (use_bf16_hc || use_strict_fp8_moe)
        && !record_conv_hist
        && dream_hooks.is_none()
        && (backend.qwen4_moe_w2_s32_atomic_enabled() || backend.qwen4_moe_w2_bf16_atomic_enabled() || use_strict_fp8_moe);
    let sub_step = if use_subchunk { ATTN_SUB_CHUNK } else { rows };
    if sub_step > sc.sub_rows {
        return Err(smalltide_core::SmallTideError::InvalidModel(format!(
            "qwen4_forward_rows: sub_step ({sub_step}) exceeds scratch sub_rows ({}) [rows={rows}, use_subchunk={use_subchunk}]",
            sc.sub_rows
        )));
    }
    let total_rows = rows;
    let base_pos0 = pos0;
    let base_mrope_pos_opt = mrope_pos_opt;
    if any_bf16_hc && !use_subchunk {
        backend.qwen4_repeat_hc_bf16(sc.hyper, sc.emb_in, rows, c, h, stream)?;
        // Layer 0 attn_hc reads FP32 h_norm once before post-attn switches cleanly to BF16 hyper/h_norm!
        backend.qwen4_repeat_hc(sc.hc_up, sc.emb_in, rows, c, h, stream)?;
        backend.qwen4_rmsnorm_1plus(sc.h_norm, sc.hc_up, weights.layers[0].attn_hc.hc_norm, rows, c, h, true, cfg.rms_norm_eps, stream)?;
    } else if !any_bf16_hc {
        backend.qwen4_repeat_hc(sc.hyper, sc.emb_in, rows, c, h, stream)?;
    }

    let mut qsa_idx = 0usize;
    let mut gdn_idx = 0usize;
    let mut h_norm_ready = any_bf16_hc;
    let mut h_norm_is_bf16 = false;
    let mut h_norm_is_invrms = false;
    let mut deferred_mlp_inj = false;
    let mut next_inj_ready = false;
    let mut h_norm_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)> = None;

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

    static PIPE_GRAPH_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let pipe_graph_on = *PIPE_GRAPH_ON.get_or_init(|| {
        std::env::var("SMALLTIDE_PIPE_GRAPH_SINGLE").map_or(false, |v| v.trim() == "1")
    });

    for layer_idx in 0..cfg.num_hidden_layers {
        if layer_idx == 6 && pipe_graph_on && !use_subchunk && total_rows <= 64 {
            backend.flush_auto_graph(stream)?;
            backend.tag_auto_graph(
                stream,
                0x5157_4E34_7A11_0000u64
                    | (total_rows as u64)
                    | ((record_conv_hist as u64) << 16)
                    | (gdn_ssm_tag.wrapping_mul(0x9e37_79b9_7f4a_7c15) & 0xFFFF_0000_0000_0000u64),
            );
        }
        let lw = &weights.layers[layer_idx];
        let gdn_idx_layer = gdn_idx;
        let qsa_idx_layer = qsa_idx;
        let mut _x_mlp_bf16 = false;
        let mut moe_x16_ready = false;
        let mut mlp_nvfp4_ready = false;
        let mut x_mlp_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)> = None;
        for r0 in (0..total_rows).step_by(sub_step) {
        let rows = (total_rows - r0).min(sub_step);
        let pos0 = base_pos0 + r0;
        let mrope_pos_opt = base_mrope_pos_opt.map(|m| if use_subchunk { m.slice(r0 * 3 * 4, rows * 3 * 4) } else { m });
        let hyper_s = if use_subchunk { sc.hyper.slice(r0 * hc_h * 2, rows * hc_h * 2) } else { sc.hyper };
        let block_out_s = if use_subchunk { sc.block_out.slice(r0 * h * 2, rows * h * 2) } else { sc.block_out };
        let mlp_y_eb_s = if backend.qwen4_moe_w2_s32_atomic_enabled() || !backend.qwen4_moe_w2_bf16_atomic_enabled() { 4usize } else { 2usize };
        let mlp_bo_s = if use_subchunk { sc.block_out.slice(r0 * h * mlp_y_eb_s, rows * h * mlp_y_eb_s) } else { sc.block_out };
        let x_mixed_s = if use_subchunk { sc.x_mixed.slice(r0 * h * 2, rows * h * 2) } else { sc.x_mixed };
        let x_mixed_f32_s = if use_subchunk { sc.x_mixed.slice(sc.max_rows * h * 2, rows * h * 4) } else { sc.x_mixed };
        let hc_inj_s = if use_subchunk { sc.hc_inj.slice(r0 * 16 * 4, rows * 16 * 4) } else { sc.hc_inj };
        let emb_s = if use_subchunk { sc.emb_in.slice(r0 * h * 4, rows * h * 4) } else { sc.emb_in };
        let ple_emb_s = if use_subchunk { sc.ple_emb.slice(r0 * cfg.ple_embed_dim * 4, rows * cfg.ple_embed_dim * 4) } else { sc.ple_emb };
        let gdn_idx = gdn_idx_layer;
        let qsa_idx = qsa_idx_layer;
        let mut deferred_mlp_inj_s = deferred_mlp_inj;
        let mut h_norm_ready_s = h_norm_ready;
        let mut h_norm_is_bf16_s = if use_subchunk { false } else { h_norm_is_bf16 };
        let mut h_norm_is_invrms_s = h_norm_is_invrms;
        let mut h_norm_fp8_s = if use_subchunk { None } else { h_norm_fp8 };
        let mut next_inj_ready_s = if use_subchunk { false } else { next_inj_ready };
        if use_subchunk && layer_idx == 0 {
            backend.qwen4_repeat_hc_bf16(hyper_s, emb_s, rows, c, h, stream)?;
            backend.qwen4_repeat_hc(sc.hc_up, emb_s, rows, c, h, stream)?;
            backend.qwen4_rmsnorm_1plus(sc.h_norm, sc.hc_up, lw.attn_hc.hc_norm, rows, c, h, true, cfg.rms_norm_eps, stream)?;
            h_norm_ready_s = true;
            h_norm_is_bf16_s = false;
            h_norm_is_invrms_s = false;
            h_norm_fp8_s = None;
        }
        let mut x_attn_buf_s = x_mixed_s;

        // ---- Optional Layer-2 PLE injection (runs BEFORE attn_hyper_connection!) ----
        let mut ple_attn_f32_once = false;
        if let Some(ref ple_w) = lw.ple {
            if ple_ready {
                let ple_hyper = if any_bf16_hc {
                    backend.qwen4_bf16_to_f32(sc.hc_up, hyper_s, rows * hc_h, stream)?;
                    sc.hc_up
                } else {
                    hyper_s
                };
                matmul_multi_rows(
                    backend,
                    &[(&ple_w.key_proj, ple_emb_s, sc.ple_key), (&ple_w.value_proj, ple_emb_s, sc.ple_val)],
                    rows,
                    stream,
                )?;
                if !backend.qwen4_ple_norm_gate_norm(
                    sc.ple_gv, sc.ple_gv_norm, sc.ple_key, ple_hyper, sc.ple_val,
                    ple_w.norm_key, ple_w.norm_query, ple_w.norm_conv,
                    rows, c, h, cfg.rms_norm_eps, stream,
                )? {
                    backend.qwen4_rmsnorm_1plus(sc.ple_key, sc.ple_key, ple_w.norm_key, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    backend.qwen4_rmsnorm_1plus(sc.h_norm, ple_hyper, ple_w.norm_query, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    backend.qwen4_ple_gate(sc.ple_gv, sc.ple_key, sc.h_norm, sc.ple_val, rows, c, h, stream)?;
                    backend.qwen4_rmsnorm_1plus(sc.ple_gv_norm, sc.ple_gv, ple_w.norm_conv, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                }
                let ple_hist = if record_conv_hist {
                    sc.verify.as_ref().map(|v| v.ple_conv_hist)
                } else {
                    None
                };
                let fused_conv_norm = backend.qwen4_ple_conv_add_batch_norm(
                    &[(ple_hyper, state.ple.conv, sc.ple_gv, sc.ple_gv_norm, ple_hist, Some(sc.h_norm), rows)],
                    ple_w.conv1d_w,
                    Some(lw.attn_hc.hc_norm),
                    hc_h,
                    c,
                    cfg.rms_norm_eps,
                    stream,
                )?;
                if !fused_conv_norm {
                    backend.qwen4_ple_conv_add(
                        ple_hyper,
                        state.ple.conv,
                        sc.ple_gv,
                        sc.ple_gv_norm,
                        ple_w.conv1d_w,
                        ple_hist,
                        hc_h,
                        rows,
                        stream,
                    )?;
                }
                if any_bf16_hc {
                    if !fused_conv_norm {
                        backend.qwen4_rmsnorm_1plus(sc.h_norm, ple_hyper, lw.attn_hc.hc_norm, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    }
                    backend.qwen4_f32_to_bf16(hyper_s, ple_hyper, rows * hc_h, stream)?;
                    h_norm_ready_s = true;
                    h_norm_is_bf16_s = false;
                    h_norm_fp8_s = None;
                    ple_attn_f32_once = true;
                } else {
                    h_norm_ready_s = fused_conv_norm;
                    h_norm_fp8_s = None;
                }
            }
        }

        // ---- Sub-block 1: Attention Hyper-Connection + GDN / QSA ----
        backend.seg_mark("hc_pre_attn", stream);
        let tp0 = sync_mark(prof);
        let want_attn_fp8 = rows > 64 && dream_hooks.is_none();
        let mut x_attn_bf16 = false;
        let x_attn_fp8 = if deferred_mlp_inj_s && use_strict_bf16_hc {
            deferred_mlp_inj_s = false;
            let mlp_y_s32 = backend.qwen4_moe_w2_s32_atomic_enabled() || backend.qwen4_moe_w2_s32_l2hot_enabled();
            let mlp_y_bf16 = !mlp_y_s32 && backend.qwen4_moe_w2_bf16_atomic_enabled();
            if run_hc_inject_and_pre_invrms_strict_bf16(
                backend, cfg, &lw.attn_hc, sc, hyper_s, mlp_bo_s, x_mixed_s, hc_inj_s, rows, mlp_y_bf16, mlp_y_s32, stream,
            )? || run_hc_inject_and_pre_strip_strict_bf16_sliced(
                backend, cfg, &lw.attn_hc, sc, hyper_s, mlp_bo_s, x_mixed_s, hc_inj_s, rows, mlp_y_bf16, mlp_y_s32, stream,
            )? {
                x_attn_bf16 = true;
                h_norm_is_bf16_s = true;
                None
            } else {
                let _ = backend.qwen4_hc_inject_bf16_norm_fp8_s32(
                    hyper_s, mlp_bo_s, hc_inj_s, Some((sc.h_norm, lw.attn_hc.hc_norm, cfg.rms_norm_eps)), rows, false, stream,
                )?;
                h_norm_is_bf16_s = true;
                if run_hc_pre_strict_bf16_sliced(backend, cfg, &lw.attn_hc, sc, sc.h_norm, true, x_mixed_s, hc_inj_s, rows, true, stream)? {
                    x_attn_bf16 = true;
                }
                None
            }
        } else if use_strict_bf16_hc && h_norm_ready_s {
            if run_hc_pre_strict_bf16_sliced(backend, cfg, &lw.attn_hc, sc, sc.h_norm, h_norm_is_bf16_s, x_mixed_s, hc_inj_s, rows, true, stream)? {
                x_attn_bf16 = true;
            }
            None
        } else if deferred_mlp_inj_s {
            deferred_mlp_inj_s = false;
            let mlp_y_s32 = backend.qwen4_moe_w2_s32_atomic_enabled() || backend.qwen4_moe_w2_s32_l2hot_enabled();
            let mlp_y_bf16 = !mlp_y_s32 && backend.qwen4_moe_w2_bf16_atomic_enabled();
            let (ok, xf8, _) = run_hc_inject_and_pre_strip_bf16_sliced(
                backend, cfg, &lw.attn_hc, sc, hyper_s, mlp_bo_s, x_mixed_s, hc_inj_s, rows, mlp_y_bf16, mlp_y_s32, want_attn_fp8, false, stream,
            )?;
            if ok {
                h_norm_is_invrms_s = backend.qwen4_w4a_invrms_hc_enabled();
                x_attn_bf16 = true;
                xf8
            } else {
                let use_ir = backend.qwen4_w4a_invrms_hc_enabled();
                let hnf = if use_ir {
                    if mlp_y_s32 { backend.qwen4_hc_inject_bf16_invrms_fp8_s32(hyper_s, mlp_bo_s, hc_inj_s, Some((sc.h_norm, lw.attn_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream)? }
                    else { backend.qwen4_hc_inject_bf16_invrms_fp8(hyper_s, mlp_bo_s, mlp_y_bf16, hc_inj_s, Some((sc.h_norm, lw.attn_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream)? }
                } else if mlp_y_s32 { backend.qwen4_hc_inject_bf16_norm_fp8_s32(hyper_s, mlp_bo_s, hc_inj_s, Some((sc.h_norm, lw.attn_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream)? }
                else { backend.qwen4_hc_inject_bf16_norm_fp8(hyper_s, mlp_bo_s, mlp_y_bf16, hc_inj_s, Some((sc.h_norm, lw.attn_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream)? };
                h_norm_is_invrms_s = use_ir && hnf.is_some();
                let (ok2, xf8_2) = run_hc_pre_w4a_bf16_sliced(backend, cfg, &lw.attn_hc, sc, hyper_s, x_mixed_s, hc_inj_s, rows, hnf, h_norm_is_invrms_s, false, true, want_attn_fp8, stream)?;
                if ok2 { x_attn_bf16 = true; xf8_2 } else { run_hc_pre_fp8_inj_sliced(backend, cfg, &lw.attn_hc, sc, hyper_s, x_mixed_s, hc_inj_s, rows, !h_norm_is_invrms_s, false, hnf, want_attn_fp8, None, stream)?.1 }
            }
        } else if use_bf16_hc && !ple_attn_f32_once && h_norm_fp8_s.is_some() {
            let ir_attn = next_inj_ready_s;
            let (ok, xf8) = run_hc_pre_w4a_bf16_sliced(backend, cfg, &lw.attn_hc, sc, hyper_s, x_mixed_s, hc_inj_s, rows, h_norm_fp8_s, h_norm_is_invrms_s, ir_attn, true, want_attn_fp8, stream)?;
            if ok { x_attn_bf16 = true; xf8 } else { run_hc_pre_fp8_inj_sliced(backend, cfg, &lw.attn_hc, sc, hyper_s, x_mixed_s, hc_inj_s, rows, h_norm_ready_s && !h_norm_is_invrms_s, false, h_norm_fp8_s, want_attn_fp8, None, stream)?.1 }
        } else {
            let hyp_for_f32 = if use_subchunk && !h_norm_ready_s {
                backend.qwen4_bf16_to_f32(sc.hc_up, hyper_s, rows * hc_h, stream)?;
                sc.hc_up
            } else {
                hyper_s
            };
            let xm_dst = if use_subchunk { x_mixed_f32_s } else { x_mixed_s };
            x_attn_buf_s = xm_dst;
            run_hc_pre_fp8_inj_sliced(backend, cfg, &lw.attn_hc, sc, hyp_for_f32, xm_dst, hc_inj_s, rows, h_norm_ready_s && !h_norm_is_invrms_s, next_inj_ready_s, h_norm_fp8_s, want_attn_fp8, None, stream)?.1
        };
        let _ = deferred_mlp_inj_s;
        next_inj_ready_s = false;
        if prof { let _ = backend.sync_stream(stream); t_hc += tp0.elapsed().as_secs_f64() * 1000.0; }

        if let Some(taps) = tap_layers {
            if tap_mode == DFlashTapMode::AttnMix {
                if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                    if x_attn_bf16 {
                        backend.qwen4_bf16_to_f32(if use_subchunk { sc.dflash_taps[slot].slice(r0 * h * 4, rows * h * 4) } else { sc.dflash_taps[slot] }, x_attn_buf_s, rows * h, stream)?;
                    } else {
                        backend.vec_copy(if use_subchunk { sc.dflash_taps[slot].slice(r0 * h * 4, rows * h * 4) } else { sc.dflash_taps[slot] }, x_attn_buf_s, rows * h, stream)?;
                    }
                }
            } else if tap_mode == DFlashTapMode::NextAttnMix && layer_idx > 0 {
                if let Some(slot) = taps.iter().position(|&id| id + 1 == layer_idx) {
                    if x_attn_bf16 {
                        backend.qwen4_bf16_to_f32(if use_subchunk { sc.dflash_taps[slot].slice(r0 * h * 4, rows * h * 4) } else { sc.dflash_taps[slot] }, x_attn_buf_s, rows * h, stream)?;
                    } else {
                        backend.vec_copy(if use_subchunk { sc.dflash_taps[slot].slice(r0 * h * 4, rows * h * 4) } else { sc.dflash_taps[slot] }, x_attn_buf_s, rows * h, stream)?;
                    }
                }
            }
        }

        backend.seg_mark("attn_block", stream);
        let mut attn_block_out_bf16 = false;
        match &lw.attn {
            Qwen4AttnWeights::Gdn(g) => {
                let tp_g0 = sync_mark(prof);
                let gi = gdn_idx;
                let gs = &state.gdn[gi];
                let _ = gdn_idx;
                let v_ref_chk = if record_conv_hist { sc.verify.as_ref() } else { None };
                let want_gdn_qkv_bf16 = any_bf16_hc
                    && v_ref_chk.is_none()
                    && dream_hooks.is_none()
                    && rows >= 1024
                    && cfg.linear_num_key_heads == 16
                    && cfg.linear_num_value_heads == 32
                    && cfg.gdn_conv_dim() == 8192
                    && backend.qwen4_gdn_conv_fused_bf16_v32_bf16qkv_enabled();
                let mut gdn_qkv_bf16 = false;
                let mut gdn_z_bf16 = false;
                let mut gdn_out_bf16 = false;
                let mut gdn_ab_packed = false;
                static GDN_AB_PACK_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                let ab_pack_en = *GDN_AB_PACK_ON.get_or_init(|| {
                    std::env::var("SMALLTIDE_GDN_AB_PACK").map_or(true, |v| v.trim() != "0")
                });
                if use_bf16_hc && (g.in_proj_qkv.is_nvfp4() || g.in_proj_z.is_nvfp4()) {
                    let qkv_y_bf16 = want_gdn_qkv_bf16 && g.in_proj_qkv.is_nvfp4();
                    let z_y_bf16 = g.in_proj_z.is_nvfp4();
                    let mut nv_segs = Vec::with_capacity(2);
                    if g.in_proj_qkv.is_nvfp4() {
                        nv_segs.push(g.in_proj_qkv.nvfp4_seg(x_attn_buf_s, sc.gdn_qkv, qkv_y_bf16));
                    }
                    if g.in_proj_z.is_nvfp4() {
                        nv_segs.push(g.in_proj_z.nvfp4_seg(x_attn_buf_s, sc.gdn_z, z_y_bf16));
                    }
                    let nv_ok = if nv_segs.len() == 2 && nv_segs[0].y_bf16 != nv_segs[1].y_bf16 {
                        backend.nvfp4_dense_multi_rows(&nv_segs[0..1], rows, x_attn_bf16, stream)?
                            && backend.nvfp4_dense_multi_rows(&nv_segs[1..2], rows, x_attn_bf16, stream)?
                    } else if !nv_segs.is_empty() {
                        backend.nvfp4_dense_multi_rows(&nv_segs, rows, x_attn_bf16, stream)?
                    } else {
                        true
                    };
                    debug_assert!(nv_ok, "nvfp4_dense_multi_rows failed for GDN qkv/z rows={rows}");
                    let mut fp8_outs = Vec::with_capacity(3);
                    let mut k_fp8 = h;
                    if !g.in_proj_qkv.is_nvfp4() {
                        if let crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } = g.in_proj_qkv {
                            k_fp8 = k_cols;
                            fp8_outs.push((sc.gdn_qkv, w, scales, n_rows, want_gdn_qkv_bf16));
                        }
                    }
                    if !g.in_proj_z.is_nvfp4() {
                        if let crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } = g.in_proj_z {
                            k_fp8 = k_cols;
                            fp8_outs.push((sc.gdn_z, w, scales, n_rows, true));
                        }
                    }
                    let mut ab_done = false;
                    let will_qkv_bf16 = if g.in_proj_qkv.is_nvfp4() { qkv_y_bf16 } else { want_gdn_qkv_bf16 };
                    if let Some((x8, xsc)) = x_attn_fp8 {
                        if ab_pack_en && will_qkv_bf16 {
                            if let Some(crate::weights::Qwen4LinearWeight::Fp8 { w: wab, scales: sab, n_rows: nab, k_cols: kab }) = g.in_proj_ab {
                                k_fp8 = kab;
                                fp8_outs.push((sc.gdn_a, wab, sab, nab, false));
                                ab_done = true;
                                gdn_ab_packed = true;
                            }
                        }
                        if !ab_done {
                            if let (
                                crate::weights::Qwen4LinearWeight::Fp8 { w: wa, scales: sa, n_rows: na, k_cols: ka },
                                crate::weights::Qwen4LinearWeight::Fp8 { w: wb, scales: sb, n_rows: nb, .. },
                            ) = (&g.in_proj_a, &g.in_proj_b) {
                                k_fp8 = *ka;
                                fp8_outs.push((sc.gdn_a, *wa, *sa, *na, false));
                                fp8_outs.push((sc.gdn_b, *wb, *sb, *nb, false));
                                ab_done = true;
                            }
                        }
                        if !fp8_outs.is_empty() {
                            let _ = backend.gemm_fp8_prequant_multi_rows_out_fmt(x8, xsc, &fp8_outs, rows, k_fp8, stream)?;
                        }
                    }
                    if !ab_done {
                        matmul_multi_rows_prequant(backend, &[(&g.in_proj_a, x_attn_buf_s, sc.gdn_a), (&g.in_proj_b, x_attn_buf_s, sc.gdn_b)], rows, x_attn_buf_s, x_attn_fp8, stream)?;
                    }
                    gdn_qkv_bf16 = if g.in_proj_qkv.is_nvfp4() { qkv_y_bf16 } else { want_gdn_qkv_bf16 };
                    gdn_z_bf16 = if g.in_proj_z.is_nvfp4() { z_y_bf16 } else { true };
                } else if use_bf16_hc {
                    if x_attn_bf16 && want_gdn_qkv_bf16 && rows >= mxfp8_min_rows() && v_ref_chk.is_none() && dream_hooks.is_none() {
                        if let (Some(qkv_mx), Some(z_mx)) = (g.in_proj_qkv_mx, g.in_proj_z_mx) {
                            if let Some((mx8, mxsf)) = backend.bf16_to_mxfp8_rows(x_attn_buf_s, rows, h, stream)? {
                                let ok_qkv = backend.gemm_mxfp8_bf16_out(sc.gdn_qkv, mx8, mxsf, qkv_mx.w, qkv_mx.sf, rows, qkv_mx.n_rows, qkv_mx.k_cols, stream)?;
                                let ok_z = ok_qkv && backend.gemm_mxfp8_bf16_out(sc.gdn_z, mx8, mxsf, z_mx.w, z_mx.sf, rows, z_mx.n_rows, z_mx.k_cols, stream)?;
                                if ok_z {
                                    let mut ab_ok = false;
                                    if ab_pack_en {
                                        if let (Some((x8, xsc)), Some(crate::weights::Qwen4LinearWeight::Fp8 { w: wab, scales: sab, n_rows: nab, k_cols: kab })) = (x_attn_fp8, &g.in_proj_ab) {
                                            ab_ok = backend.gemm_fp8_prequant_multi_rows_out_fmt(x8, xsc, &[(sc.gdn_a, *wab, *sab, *nab, false)], rows, *kab, stream)?;
                                            gdn_ab_packed = ab_ok;
                                        }
                                    }
                                    if !ab_ok {
                                        matmul_multi_rows_prequant(backend, &[(&g.in_proj_a, x_attn_buf_s, sc.gdn_a), (&g.in_proj_b, x_attn_buf_s, sc.gdn_b)], rows, x_attn_buf_s, x_attn_fp8, stream)?;
                                    }
                                    gdn_qkv_bf16 = true;
                                    gdn_z_bf16 = true;
                                }
                            }
                        }
                    }
                    if !gdn_z_bf16 && ab_pack_en && want_gdn_qkv_bf16 {
                        if let (
                            Some((x8, xsc)),
                            crate::weights::Qwen4LinearWeight::Fp8 { w: wqkv, scales: sqkv, n_rows: nqkv, k_cols: kqkv },
                            crate::weights::Qwen4LinearWeight::Fp8 { w: wz, scales: sz, n_rows: nz, .. },
                            Some(crate::weights::Qwen4LinearWeight::Fp8 { w: wab, scales: sab, n_rows: nab, .. }),
                        ) = (x_attn_fp8, &g.in_proj_qkv, &g.in_proj_z, &g.in_proj_ab) {
                            gdn_z_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                                x8,
                                xsc,
                                &[
                                    (sc.gdn_qkv, *wqkv, *sqkv, *nqkv, true),
                                    (sc.gdn_z, *wz, *sz, *nz, true),
                                    (sc.gdn_a, *wab, *sab, *nab, false),
                                ],
                                rows,
                                *kqkv,
                                stream,
                            )?;
                            gdn_qkv_bf16 = gdn_z_bf16;
                            gdn_ab_packed = gdn_z_bf16;
                        }
                    }
                    if !gdn_z_bf16 {
                        if let (
                            Some((x8, xsc)),
                            crate::weights::Qwen4LinearWeight::Fp8 { w: wqkv, scales: sqkv, n_rows: nqkv, k_cols: kqkv },
                            crate::weights::Qwen4LinearWeight::Fp8 { w: wz, scales: sz, n_rows: nz, .. },
                            crate::weights::Qwen4LinearWeight::Fp8 { w: wa, scales: sa, n_rows: na, .. },
                            crate::weights::Qwen4LinearWeight::Fp8 { w: wb, scales: sb, n_rows: nb, .. },
                        ) = (x_attn_fp8, &g.in_proj_qkv, &g.in_proj_z, &g.in_proj_a, &g.in_proj_b) {
                            gdn_z_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                                x8,
                                xsc,
                                &[
                                    (sc.gdn_qkv, *wqkv, *sqkv, *nqkv, want_gdn_qkv_bf16),
                                    (sc.gdn_z, *wz, *sz, *nz, true),
                                    (sc.gdn_a, *wa, *sa, *na, false),
                                    (sc.gdn_b, *wb, *sb, *nb, false),
                                ],
                                rows,
                                *kqkv,
                                stream,
                            )?;
                            gdn_qkv_bf16 = gdn_z_bf16 && want_gdn_qkv_bf16;
                        }
                    }
                }
                if !gdn_z_bf16 && use_strict_bf16_hc && x_attn_bf16 {
                    if let (
                        crate::weights::Qwen4LinearWeight::Bf16 { w: wqkv, n_rows: nqkv, k_cols: kqkv },
                        crate::weights::Qwen4LinearWeight::Bf16 { w: wz, n_rows: nz, .. },
                        crate::weights::Qwen4LinearWeight::Bf16 { w: wa, n_rows: na, .. },
                        crate::weights::Qwen4LinearWeight::Bf16 { w: wb, n_rows: nb, .. },
                    ) = (&g.in_proj_qkv, &g.in_proj_z, &g.in_proj_a, &g.in_proj_b) {
                        let ok_qkv = backend.gemm_bf16_prequant_rows_out_fmt(sc.gdn_qkv, x_attn_buf_s, *wqkv, rows, *nqkv, *kqkv, want_gdn_qkv_bf16, stream)?;
                        let ok_z = ok_qkv && backend.gemm_bf16_prequant_rows_out_fmt(sc.gdn_z, x_attn_buf_s, *wz, rows, *nz, *kqkv, true, stream)?;
                        let ok_a = ok_z && backend.gemm_bf16_prequant_rows(sc.gdn_a, x_attn_buf_s, *wa, rows, *na, *kqkv, stream)?;
                        let ok_b = ok_a && backend.gemm_bf16_prequant_rows(sc.gdn_b, x_attn_buf_s, *wb, rows, *nb, *kqkv, stream)?;
                        if ok_b {
                            gdn_z_bf16 = true;
                            gdn_qkv_bf16 = want_gdn_qkv_bf16;
                        }
                    }
                }
                if !gdn_z_bf16 && !(use_bf16_hc && (g.in_proj_qkv.is_nvfp4() || g.in_proj_z.is_nvfp4())) {
                    if x_attn_bf16 {
                        backend.qwen4_bf16_to_f32(sc.hc_up, x_attn_buf_s, rows * h, stream)?;
                        matmul_multi_rows_prequant(
                            backend,
                            &[
                                (&g.in_proj_qkv, sc.hc_up, sc.gdn_qkv),
                                (&g.in_proj_z, sc.hc_up, sc.gdn_z),
                                (&g.in_proj_a, sc.hc_up, sc.gdn_a),
                                (&g.in_proj_b, sc.hc_up, sc.gdn_b),
                            ],
                            rows,
                            sc.hc_up,
                            x_attn_fp8,
                            stream,
                        )?;
                    } else {
                        matmul_multi_rows_prequant(
                            backend,
                            &[
                                (&g.in_proj_qkv, x_attn_buf_s, sc.gdn_qkv),
                                (&g.in_proj_z, x_attn_buf_s, sc.gdn_z),
                                (&g.in_proj_a, x_attn_buf_s, sc.gdn_a),
                                (&g.in_proj_b, x_attn_buf_s, sc.gdn_b),
                            ],
                            rows,
                            x_attn_buf_s,
                            x_attn_fp8,
                            stream,
                        )?;
                    }
                }

                // Optional Dream hook: experimental gate target (`in_proj_z`)
                if let Some(ref dh) = dream_hooks {
                    pre_target_apply(backend, dh, layer_idx, x_attn_buf_s, sc.gdn_z, g.in_proj_z.dims().0, rows, stream)?;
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
                if rows <= 32 {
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
                } else {
                    let conv_dim = cfg.gdn_conv_dim();
                    let nv = cfg.linear_num_value_heads;
                    let nk = cfg.linear_num_key_heads;
                    if gdn_qkv_bf16 && v_ref.is_none() && dream_hooks.is_none() && nk == 16 && nv == 32 && conv_dim == 8192 {
                        let mut fused_conv_done = false;
                        if gdn_ab_packed {
                            gdn_out_bf16 = backend.qwen4_gdn_conv_fused_bf16_hk16_ab_packed(
                                sc.gdn_out,
                                ssm_out,
                                gs.ssm,
                                gs.conv,
                                gs.conv,
                                sc.gdn_qkv,
                                g.conv1d_w,
                                sc.gdn_a,
                                g.a_log,
                                g.dt_bias,
                                rows,
                                stream,
                            )?;
                            fused_conv_done = false; // conv_state_out aliases gs.conv; copy after kernel on stream (race-free!)
                        }
                        if !gdn_out_bf16 {
                            gdn_out_bf16 = backend.qwen4_gdn_conv_fused_bf16_v32_bf16qkv(
                                sc.gdn_out,
                                ssm_out,
                                gs.ssm,
                                gs.conv,
                                sc.gdn_qkv,
                                g.conv1d_w,
                                sc.gdn_a,
                                sc.gdn_b,
                                g.a_log,
                                g.dt_bias,
                                rows,
                                stream,
                            )?;
                        }
                        if gdn_out_bf16 && !fused_conv_done {
                            // Update conv state [3, 8192] FP32 from last 3 BF16 rows (48 KB -> 96 KB!).
                            backend.qwen4_bf16_to_f32(
                                gs.conv,
                                sc.gdn_qkv.slice((rows - 3) * conv_dim * 2, 3 * conv_dim * 2),
                                3 * conv_dim,
                                stream,
                            )?;
                        }
                    } else if rows >= 32
                        && v_ref.is_none()
                        && dream_hooks.is_none()
                        && nk == 16
                        && nv == 32
                        && conv_dim == 8192
                        && (g.out_proj.is_fp8() || g.out_proj.is_nvfp4() || g.out_proj.is_bf16())
                    {
                        gdn_out_bf16 = backend.qwen4_gdn_conv_fused_bf16_v32(
                            sc.gdn_out,
                            ssm_out,
                            gs.ssm,
                            gs.conv,
                            sc.gdn_qkv,
                            g.conv1d_w,
                            sc.gdn_a,
                            sc.gdn_b,
                            g.a_log,
                            g.dt_bias,
                            rows,
                            stream,
                        )?;
                        if gdn_out_bf16 {
                            // Update conv state [3, 8192] FP32 from last 3 raw rows (100% race-free!).
                            backend.vec_copy(
                                gs.conv,
                                sc.gdn_qkv.slice((rows - 3) * conv_dim * 4, 3 * conv_dim * 4),
                                3 * conv_dim,
                                stream,
                            )?;
                        }
                    }
                    if !gdn_out_bf16 {
                        backend.qwen4_gdn_gate(
                            beta_out,
                            g_out,
                            sc.gdn_a,
                            sc.gdn_b,
                            g.a_log,
                            g.dt_bias,
                            nv,
                            rows,
                            stream,
                        )?;
                        let sub_cap = std::env::var("SMALLTIDE_GDN_SUB")
                            .ok()
                            .and_then(|v| v.trim().parse::<usize>().ok())
                            .filter(|&v| v >= 32)
                            .map(|v| (v / 32) * 32)
                            .unwrap_or(256);
                        if rows > sub_cap && v_ref.is_none() && sc.qsa_qg.size_bytes >= sub_cap * conv_dim * 4 {
                            let mut t0 = 0usize;
                            while t0 < rows {
                                let take = (rows - t0).min(sub_cap);
                                let x_sub = sc.gdn_qkv.slice(t0 * conv_dim * 4, take * conv_dim * 4);
                                let qkv_sub = sc.qsa_qg.slice(0, take * conv_dim * 4);
                                let b_sub = beta_out.slice(t0 * nv * 4, take * nv * 4);
                                let g_sub = g_out.slice(t0 * nv * 4, take * nv * 4);
                                let o_sub = sc.gdn_out.slice(t0 * nv * 128 * 4, take * nv * 128 * 4);
                                // `qwen4_gdn_conv1d_silu` reads `gs.conv` then updates it to the last 3 rows of `x_sub`!
                                backend.qwen4_gdn_conv1d_silu(
                                    qkv_sub,
                                    gs.conv,
                                    x_sub,
                                    g.conv1d_w,
                                    None,
                                    conv_dim,
                                    take,
                                    stream,
                                )?;
                                backend.qwen4_gdn_recurrent(
                                    o_sub,
                                    ssm_out,
                                    gs.ssm,
                                    qkv_sub,
                                    b_sub,
                                    g_sub,
                                    nk,
                                    nv,
                                    take,
                                    stream,
                                )?;
                                t0 += take;
                            }
                        } else {
                            backend.qwen4_gdn_conv1d_silu(
                                qkv_out,
                                gs.conv,
                                sc.gdn_qkv,
                                g.conv1d_w,
                                hist,
                                conv_dim,
                                rows,
                                stream,
                            )?;
                            backend.qwen4_gdn_recurrent(
                                sc.gdn_out,
                                ssm_out,
                                gs.ssm,
                                qkv_out,
                                beta_out,
                                g_out,
                                nk,
                                nv,
                                rows,
                                stream,
                            )?;
                        }
                    }
                }
                let mut gdn_out_nv_done = false;
                if g.out_proj.is_nvfp4() && (use_bf16_hc || gdn_out_bf16 || gdn_z_bf16) && cfg.linear_num_value_heads == 32 {
                    let seg = g.out_proj.nvfp4_seg(sc.gdn_out, block_out_s, use_bf16_hc);
                    if backend.qwen4_gdn_rmsnorm_gated_nvfp4(
                        seg, sc.gdn_out, gdn_out_bf16, sc.gdn_z, gdn_z_bf16,
                        g.norm_w, rows, cfg.rms_norm_eps, cfg.gdn_use_silu_gate, stream,
                    )? {
                        attn_block_out_bf16 = use_bf16_hc;
                        gdn_out_nv_done = true;
                    }
                }
                let mut gdn_out_mx: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)> = None;
                if !gdn_out_nv_done && !g.out_proj.is_nvfp4() && use_bf16_hc && rows >= mxfp8_min_rows() && cfg.linear_num_value_heads == 32 && g.out_proj_mx.is_some() {
                    gdn_out_mx = backend.qwen4_gdn_rmsnorm_gated_mxfp8(
                        sc.gdn_out, gdn_out_bf16, sc.gdn_z, gdn_z_bf16,
                        g.norm_w, rows, cfg.rms_norm_eps, cfg.gdn_use_silu_gate, stream,
                    )?;
                }
                let mut gdn_out_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)> = None;
                if g.out_proj.is_fp8() && gdn_out_mx.is_none() && (use_bf16_hc || gdn_out_bf16) && cfg.linear_num_value_heads == 32 {
                    gdn_out_fp8 = backend.qwen4_gdn_rmsnorm_gated_fp8(
                        sc.gdn_out,
                        gdn_out_bf16,
                        sc.gdn_z,
                        gdn_z_bf16,
                        g.norm_w,
                        rows,
                        cfg.rms_norm_eps,
                        cfg.gdn_use_silu_gate,
                        stream,
                    )?;
                }
                let mut gdn_out_bf16_normed = false;
                // NOTE: When `gdn_out_bf16 == false`, `sc.gdn_out` holds FP32 (4B/elem); writing 2B/elem BF16
                // in-place across CTAs would race CTA 2*r against CTA r! Stage into dead `sc.gdn_qkv` instead.
                let gdn_normed_bf16_buf = if gdn_out_bf16 { sc.gdn_out } else { sc.gdn_qkv };
                if !gdn_out_nv_done && gdn_out_mx.is_none() && gdn_out_fp8.is_none()
                    && g.out_proj.is_bf16()
                    && (use_strict_bf16_hc || gdn_out_bf16 || gdn_z_bf16)
                    && cfg.linear_num_value_heads == 32
                {
                    gdn_out_bf16_normed = backend.qwen4_gdn_rmsnorm_gated_bf16(
                        gdn_normed_bf16_buf,
                        sc.gdn_out,
                        gdn_out_bf16,
                        sc.gdn_z,
                        gdn_z_bf16,
                        g.norm_w,
                        rows,
                        cfg.rms_norm_eps,
                        cfg.gdn_use_silu_gate,
                        stream,
                    )?;
                }
                if !gdn_out_nv_done && gdn_out_mx.is_none() && gdn_out_fp8.is_none() && !gdn_out_bf16_normed {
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
                }
                let tp_g2 = sync_mark(prof);
                if prof { t_gdn_core += tp_g1.elapsed().as_secs_f64() * 1000.0; }
                if let Some(ref mut dh) = dream_hooks {
                    let cur_slice = dh.cur_slice;
                    if let Some(ref mut ctx) = dh.stream_ctx {
                        pre_target_stash(
                            backend, ctx, layer_idx, x_attn_buf_s, sc.gdn_z, h, g.out_proj.k_cols(), None, pos0, cur_slice, stream,
                        )?;
                    }
                }
                let mut out_proj_ok = gdn_out_nv_done;
                if !out_proj_ok { if let (Some((mx8, mxsf)), Some(out_mx)) = (gdn_out_mx, g.out_proj_mx) {
                    out_proj_ok = backend.gemm_mxfp8_bf16_out(
                        block_out_s, mx8, mxsf, out_mx.w, out_mx.sf, rows, out_mx.n_rows, out_mx.k_cols, stream,
                    )?;
                    if out_proj_ok { attn_block_out_bf16 = true; }
                } }
                if !out_proj_ok {
                if let (
                    Some((x8, xsc)),
                    crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols },
                ) = (gdn_out_fp8, &g.out_proj) {
                    out_proj_ok = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        x8, xsc, &[(block_out_s, *w, *scales, *n_rows, use_bf16_hc)], rows, *k_cols, stream,
                    )?;
                    if out_proj_ok { attn_block_out_bf16 = use_bf16_hc; }
                }
                }
                if !out_proj_ok && gdn_out_bf16_normed {
                    if let crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } = g.out_proj {
                        out_proj_ok = backend.gemm_bf16_prequant_rows_out_fmt(
                            block_out_s, gdn_normed_bf16_buf, w, rows, n_rows, k_cols, use_strict_bf16_hc, stream,
                        )?;
                        if out_proj_ok {
                            attn_block_out_bf16 = use_strict_bf16_hc;
                        }
                    }
                    if !out_proj_ok {
                        backend.qwen4_bf16_to_f32(sc.gdn_z, gdn_normed_bf16_buf, rows * g.out_proj.k_cols(), stream)?;
                        g.out_proj.matmul_rows(backend, block_out_s, sc.gdn_z, rows, stream)?;
                        out_proj_ok = true;
                    }
                }
                if !out_proj_ok {
                    g.out_proj.matmul_rows(backend, block_out_s, sc.gdn_out, rows, stream)?;
                }
                if prof { let _ = backend.sync_stream(stream); t_gdn_proj += tp_g2.elapsed().as_secs_f64() * 1000.0; }
            }
            Qwen4AttnWeights::Qsa(q) => {
                let tp_q0 = sync_mark(prof);
                let qi = qsa_idx;
                let qs = &state.qsa[qi];
                let kc = kv_pool.k_cache[qi];
                let vc = kv_pool.v_cache[qi];
                let _ = qsa_idx;

                let idx_qk_buf = if record_conv_hist {
                    sc.verify.as_ref().map_or(sc.qsa_idx_qk, |v| v.qsa_verify_idx_qk[qi])
                } else {
                    sc.qsa_idx_qk
                };
                let mut qkv_bf16 = false;
                if x_attn_bf16 && use_bf16_hc && !kv_pool.bf16_mode && rows >= mxfp8_min_rows() {
                    if let (
                        Some(q_mx),
                        Some((x8, xsc)),
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wk, scales: sk, n_rows: nk, k_cols: kq },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wv, scales: sv, n_rows: nv, .. },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wi, scales: si, n_rows: ni, .. },
                    ) = (q.q_proj_mx, x_attn_fp8, &q.k_proj, &q.v_proj, &q.index_qk_proj) {
                        if let Some((mx8, mxsf)) = backend.bf16_to_mxfp8_rows(x_attn_buf_s, rows, h, stream)? {
                            if backend.gemm_mxfp8_bf16_out(sc.qsa_qg, mx8, mxsf, q_mx.w, q_mx.sf, rows, q_mx.n_rows, q_mx.k_cols, stream)? {
                                qkv_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                                    x8, xsc,
                                    &[(sc.qsa_k, *wk, *sk, *nk, true), (sc.qsa_v, *wv, *sv, *nv, true), (idx_qk_buf, *wi, *si, *ni, false)],
                                    rows, *kq, stream,
                                )?;
                            }
                        }
                    }
                }
                if !qkv_bf16 && use_bf16_hc && !kv_pool.bf16_mode {
                    if let (
                        Some((x8, xsc)),
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wq, scales: sq, n_rows: nq, k_cols: kq },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wk, scales: sk, n_rows: nk, .. },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wv, scales: sv, n_rows: nv, .. },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wi, scales: si, n_rows: ni, .. },
                    ) = (x_attn_fp8, &q.q_proj, &q.k_proj, &q.v_proj, &q.index_qk_proj) {
                        qkv_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                            x8,
                            xsc,
                            &[
                                (sc.qsa_qg, *wq, *sq, *nq, true),
                                (sc.qsa_k, *wk, *sk, *nk, true),
                                (sc.qsa_v, *wv, *sv, *nv, true),
                                (idx_qk_buf, *wi, *si, *ni, false),
                            ],
                            rows,
                            *kq,
                            stream,
                        )?;
                    }
                }
                if !qkv_bf16 && use_strict_bf16_hc && x_attn_bf16 && kv_pool.bf16_mode {
                    if let (
                        crate::weights::Qwen4LinearWeight::Bf16 { w: wq, n_rows: nq, k_cols: kq },
                        crate::weights::Qwen4LinearWeight::Bf16 { w: wk, n_rows: nk, .. },
                        crate::weights::Qwen4LinearWeight::Bf16 { w: wv, n_rows: nv, .. },
                        crate::weights::Qwen4LinearWeight::Bf16 { w: wi, n_rows: ni, .. },
                    ) = (&q.q_proj, &q.k_proj, &q.v_proj, &q.index_qk_proj) {
                        let ok_q = backend.gemm_bf16_prequant_rows_out_fmt(sc.qsa_qg, x_attn_buf_s, *wq, rows, *nq, *kq, true, stream)?;
                        let ok_k = ok_q && backend.gemm_bf16_prequant_rows_out_fmt(sc.qsa_k, x_attn_buf_s, *wk, rows, *nk, *kq, true, stream)?;
                        let ok_v = ok_k && backend.gemm_bf16_prequant_rows_out_fmt(sc.qsa_v, x_attn_buf_s, *wv, rows, *nv, *kq, true, stream)?;
                        let ok_i = ok_v && backend.gemm_bf16_prequant_rows(idx_qk_buf, x_attn_buf_s, *wi, rows, *ni, *kq, stream)?;
                        qkv_bf16 = ok_i;
                    }
                }
                if !qkv_bf16 {
                    if x_attn_bf16 {
                        backend.qwen4_bf16_to_f32(sc.hc_up, x_attn_buf_s, rows * h, stream)?;
                        matmul_multi_rows_prequant(
                            backend,
                            &[
                                (&q.q_proj, sc.hc_up, sc.qsa_qg),
                                (&q.k_proj, sc.hc_up, sc.qsa_k),
                                (&q.v_proj, sc.hc_up, sc.qsa_v),
                                (&q.index_qk_proj, sc.hc_up, idx_qk_buf),
                            ],
                            rows,
                            sc.hc_up,
                            x_attn_fp8,
                            stream,
                        )?;
                    } else {
                        matmul_multi_rows_prequant(
                            backend,
                            &[
                                (&q.q_proj, x_attn_buf_s, sc.qsa_qg),
                                (&q.k_proj, x_attn_buf_s, sc.qsa_k),
                                (&q.v_proj, x_attn_buf_s, sc.qsa_v),
                                (&q.index_qk_proj, x_attn_buf_s, idx_qk_buf),
                            ],
                            rows,
                            x_attn_buf_s,
                            x_attn_fp8,
                            stream,
                        )?;
                    }
                }

                // Optional Dream hook: experimental gate / query target (`q_proj`)
                if let Some(ref dh) = dream_hooks {
                    pre_target_apply(backend, dh, layer_idx, x_attn_buf_s, sc.qsa_qg, q.q_proj.dims().0, rows, stream)?;
                }

                // Optional Dream hook 0: `v_proj` F32 LoRA side-branch (before the value is quantized into the KV cache)
                if let Some(ref mut dh) = dream_hooks {
                    if let Some(lora) = dh.lora {
                        if let Some(Some(mat)) = lora.attn_value.get(layer_idx) {
                            let vs = lora.value_scales.get(layer_idx).copied().unwrap_or(0.0);
                            apply_lora_branch(backend, lora, mat, vs, x_attn_buf_s, sc.qsa_v, rows, stream)?;
                        }
                    }
                }

                if kv_pool.bf16_mode {
                    let mut prep_bf16_done = false;
                    if qkv_bf16 {
                        prep_bf16_done = backend.qwen4_qsa_prep_bf16_in_bf16(
                            sc.qsa_q,
                            sc.qsa_gate,
                            kc,
                            vc,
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
                    }
                    if !prep_bf16_done {
                        backend.qwen4_qsa_prep_bf16(
                            sc.qsa_q,
                            sc.qsa_gate,
                            kc,
                            vc,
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
                    }
                } else if qkv_bf16 {
                    let ks = kv_pool.k_scales[qi];
                    let vs = kv_pool.v_scales[qi];
                    let use_qg_bf16 = use_bf16_hc
                        && dream_hooks.is_none()
                        && rows >= 32
                        && ((pos0 + rows + 3) / 4 > cfg.budget_groups())
                        && std::env::var("SMALLTIDE_QSA_QGBF16").map_or(true, |v| v.trim() != "0")
                        && std::env::var("SMALLTIDE_QSA_FP8_PV").map_or(true, |v| v.trim() != "0")
                        && std::env::var("SMALLTIDE_QSA_FP8_PV_BQ").map_or(true, |v| v.trim() != "2");
                    if use_qg_bf16 {
                        backend.qwen4_set_qsa_qg_bf16(true);
                    }
                    backend.qwen4_qsa_prep_iobf16(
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
                } else {
                    let ks = kv_pool.k_scales[qi];
                    let vs = kv_pool.v_scales[qi];
                    let can_dag_qsa = rows <= 32 && pager.all_resident && dream_hooks.is_none() && !prof;
                    if can_dag_qsa {
                        backend.auto_graph_fork(stream);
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
                    if can_dag_qsa {
                        backend.auto_graph_branch(stream);
                    }
                }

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
                if !kv_pool.bf16_mode && !qkv_bf16 && rows <= 32 && pager.all_resident && dream_hooks.is_none() && !prof {
                    backend.auto_graph_join(stream);
                }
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
                let num_splits = if rows <= 8 && n_eff_keys >= 64 && cfg.num_attention_heads == 16 && cfg.num_key_value_heads == 2 {
                    16.min(sc.max_splits)
                } else if rows <= 32 && n_eff_keys >= 64 {
                    (n_eff_keys / 32).clamp(2, sc.max_splits)
                } else {
                    1
                };

                let qsa_out_is_bf16;
                if kv_pool.bf16_mode {
                    let mut used_bq4_bf16_out = false;
                    if use_strict_bf16_hc && dream_hooks.is_none() && num_splits == 1 && rows >= 32 {
                        used_bq4_bf16_out = backend.qwen4_qsa_attn_prefill_bq4_bf16_out(
                            sc.qsa_out,
                            sc.qsa_q,
                            sc.qsa_gate,
                            kc,
                            vc,
                            state.page_table_gpu,
                            topk_opt,
                            cfg.num_attention_heads,
                            cfg.num_key_value_heads,
                            pos0,
                            rows,
                            budget_groups,
                            stream,
                        )?;
                    }
                    if !used_bq4_bf16_out {
                        backend.qwen4_qsa_attn_bf16(
                            sc.qsa_out,
                            sc.qsa_part_o,
                            sc.qsa_part_m,
                            sc.qsa_part_l,
                            sc.qsa_q,
                            sc.qsa_gate,
                            kc,
                            vc,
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
                    }
                    qsa_out_is_bf16 = used_bq4_bf16_out;
                } else {
                    let ks = kv_pool.k_scales[qi];
                    let vs = kv_pool.v_scales[qi];
                    let mut used_bf16_qsa = false;
                    if use_bf16_hc && dream_hooks.is_none() && num_splits == 1 && rows >= 32 {
                        let use_qg_bf16 = qkv_bf16
                            && topk_opt.is_some()
                            && ((pos0 + rows + 3) / 4 > budget_groups)
                            && std::env::var("SMALLTIDE_QSA_QGBF16").map_or(true, |v| v.trim() != "0")
                            && std::env::var("SMALLTIDE_QSA_FP8_PV").map_or(true, |v| v.trim() != "0")
                            && std::env::var("SMALLTIDE_QSA_FP8_PV_BQ").map_or(true, |v| v.trim() != "2");
                        used_bf16_qsa = backend.qwen4_qsa_attn_prefill_gqa8_bf16(
                            sc.qsa_out,
                            sc.qsa_q,
                            if use_qg_bf16 { sc.qsa_qg } else { sc.qsa_gate },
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
                            stream,
                        )?;
                    }
                    backend.qwen4_set_qsa_qg_bf16(false);
                    if !used_bf16_qsa {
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
                    }
                    qsa_out_is_bf16 = used_bf16_qsa;
                }
                let tp_q3 = sync_mark(prof);
                if prof { t_qsa_attn += tp_q2.elapsed().as_secs_f64() * 1000.0; }
                let mut o_bf16_ok = false;
                if std::env::var("SMALLTIDE_PREFILL_MXFP8_QSA_O").map_or(false, |v| v.trim() == "1") && qsa_out_is_bf16 && rows >= mxfp8_min_rows() {
                    if let Some(o_mx) = q.o_proj_mx {
                        if let Some((mx8, mxsf)) = backend.bf16_to_mxfp8_rows(sc.qsa_out, rows, o_mx.k_cols, stream)? {
                            o_bf16_ok = backend.gemm_mxfp8_bf16_out(block_out_s, mx8, mxsf, o_mx.w, o_mx.sf, rows, o_mx.n_rows, o_mx.k_cols, stream)?;
                            if o_bf16_ok { attn_block_out_bf16 = true; }
                        }
                    }
                }

                if !o_bf16_ok && qsa_out_is_bf16 && q.o_proj.is_bf16() {
                    if let crate::weights::Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } = q.o_proj {
                        o_bf16_ok = backend.gemm_bf16_prequant_rows_out_fmt(
                            block_out_s, sc.qsa_out, w, rows, n_rows, k_cols, use_strict_bf16_hc, stream,
                        )?;
                        if o_bf16_ok {
                            attn_block_out_bf16 = use_strict_bf16_hc;
                        }
                    }
                }
                if !o_bf16_ok && qsa_out_is_bf16 {
                    if let crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } = q.o_proj {
                        o_bf16_ok = backend.gemm_fp8_rows_from_bf16_out_fmt(
                            block_out_s,
                            sc.qsa_out,
                            w,
                            scales,
                            rows,
                            n_rows,
                            k_cols,
                            true,
                            stream,
                        )?;
                        if o_bf16_ok { attn_block_out_bf16 = true; }
                    }
                } else if use_bf16_hc {
                    if let crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } = q.o_proj {
                        o_bf16_ok = backend.gemm_fp8_multi_rows_out_fmt(
                            sc.qsa_out,
                            &[(block_out_s, w, scales, n_rows, true)],
                            rows,
                            k_cols,
                            stream,
                        )?;
                        if o_bf16_ok { attn_block_out_bf16 = true; }
                    }
                }
                if !o_bf16_ok {
                    if qsa_out_is_bf16 {
                        backend.qwen4_bf16_to_f32(sc.qsa_part_o, sc.qsa_out, rows * q.o_proj.k_cols(), stream)?;
                        q.o_proj.matmul_rows(backend, block_out_s, sc.qsa_part_o, rows, stream)?;
                    } else {
                        q.o_proj.matmul_rows(backend, block_out_s, sc.qsa_out, rows, stream)?;
                    }
                }
                if prof { let _ = backend.sync_stream(stream); t_qsa_proj += tp_q3.elapsed().as_secs_f64() * 1000.0; }
                if let Some(ref mut dh) = dream_hooks {
                    let cur_slice = dh.cur_slice;
                    if let Some(ref mut ctx) = dh.stream_ctx {
                        let bufs = Qwen4PreQsaBufs { qg: sc.qsa_qg, q_rot: sc.qsa_q, topk: topk_opt, budget_groups };
                        pre_target_stash(
                            backend, ctx, layer_idx, x_attn_buf_s, sc.qsa_gate, h, q.o_proj.k_cols(), Some(bufs), pos0, cur_slice, stream,
                        )?;
                    }
                }
                // Optional Dream hook: experimental `v_proj` targets (attention pattern held fixed)
                if let Some(ref mut dh) = dream_hooks {
                    let cur_slice = dh.cur_slice;
                    if let Some(ref mut ctx) = dh.stream_ctx {
                        if ctx.value.is_some() {
                            if kv_pool.bf16_mode {
                                return Err(smalltide_core::SmallTideError::Unsupported(
                                    "dream value_target_forward_hook is not yet supported with strict BF16 KV cache".into(),
                                ));
                            }
                            let ks = kv_pool.k_scales[qi];
                            value_target_forward_hook(
                                backend,
                                ctx,
                                layer_idx,
                                x_attn_buf_s,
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
                    apply_lora_branch(backend, lora, mat, lora.scales[layer_idx], x_attn_buf, block_out_s, rows, stream)?;
                }
            }
            let (local_r0, resp_r0, nr) = dh.cur_slice;
            if let Some(inj) = dh.inject {
                if nr > 0 && inj.layer_idx == layer_idx && inj.role == QWEN4_ROLE_ATTN_OUT {
                    backend.tsuki_axpy(
                        block_out_s.slice(local_r0 * h * 4, nr * h * 4),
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
                                hc_inj_s.slice(local_r0 * 16 * 4, nr * 16 * 4),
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
                            let cap = download_f32(backend, block_out_s.slice(local_r0 * h * 4, nr * h * 4), nr * h, stream)?;
                            p.cap_block_out.extend_from_slice(&cap);
                        }
                    }
                    if let Some(v) = ctx.value.as_mut() {
                        if v.capture_block_out == Some(layer_idx) {
                            let cap = download_f32(backend, block_out_s.slice(local_r0 * h * 4, nr * h * 4), nr * h, stream)?;
                            v.cap_block_out.extend_from_slice(&cap);
                        }
                    }
                }
            }
        }

        // Fused inject attention output into 4 hyper-streams + compute `mlp_hc.hc_norm` + HC prefill strip!
        backend.seg_mark("hc_inject_attn", stream);
        let tp_i0 = sync_mark(prof);
        let want_mlp_fp8 = rows > 64 && dream_hooks.is_none() && !use_subchunk;
        let moe_x16_opt = if rows >= 2 && rows <= 32 { Some(sc.moe_x16) } else { None };
        let mut did_attn_strip = false;
        let mut x_mlp_strip_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)> = None;
        let mut mlp_nvfp4_ready_s = false;
        if use_strict_bf16_hc && dream_hooks.is_none() {
            did_attn_strip = run_hc_inject_and_pre_invrms_strict_bf16(
                backend, cfg, &lw.mlp_hc, sc, hyper_s, block_out_s, x_mixed_s, hc_inj_s, rows, attn_block_out_bf16, false, stream,
            )?;
            if !did_attn_strip && rows > 512 && hc_l2_strip_enabled() {
                did_attn_strip = run_hc_inject_and_pre_strip_strict_bf16_sliced(
                    backend, cfg, &lw.mlp_hc, sc, hyper_s, block_out_s, x_mixed_s, hc_inj_s, rows, attn_block_out_bf16, false, stream,
                )?;
            }
            if !did_attn_strip {
                let _ = backend.qwen4_hc_inject_bf16_norm_fp8(
                    hyper_s, block_out_s, attn_block_out_bf16, hc_inj_s,
                    Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)), rows, false, stream,
                )?;
                did_attn_strip = run_hc_pre_strict_bf16_sliced(
                    backend, cfg, &lw.mlp_hc, sc, sc.h_norm, true, x_mixed_s, hc_inj_s, rows, true, stream,
                )?;
            }
            if did_attn_strip {
                h_norm_is_bf16_s = true;
            }
        }
        if !did_attn_strip && use_bf16_hc && rows > 512 && dream_hooks.is_none() && hc_l2_strip_enabled() {
            let want_nvf4 = !use_subchunk && pager.all_resident && matches!(pager.expert_dtype, smalltide_core::DType::NVFP4) && h == 2048;
            let (ok, xf8, nvf4_ok) = run_hc_inject_and_pre_strip_bf16_sliced(
                backend, cfg, &lw.mlp_hc, sc, hyper_s, block_out_s, x_mixed_s, hc_inj_s, rows, attn_block_out_bf16, false, want_mlp_fp8, want_nvf4, stream,
            )?;
            if ok {
                did_attn_strip = true;
                x_mlp_strip_fp8 = xf8;
                mlp_nvfp4_ready_s = nvf4_ok;
                h_norm_is_invrms_s = backend.qwen4_w4a_invrms_hc_enabled();
            }
        }
        let mut x_mlp_bf16_s = false;
        let (moe_x16_ready_s, x_mlp_fp8_s) = if did_attn_strip {
            x_mlp_bf16_s = true;
            if prof { let _ = backend.sync_stream(stream); t_hc += tp_i0.elapsed().as_secs_f64() * 1000.0; }
            (false, x_mlp_strip_fp8)
        } else {
            let use_ir = use_bf16_hc && backend.qwen4_w4a_invrms_hc_enabled();
            let mut mlp_inj_ready = false;
            h_norm_fp8_s = if use_ir {
                let mlp_ni = if hc_fuse_next_inj_enabled() {
                    match &lw.mlp_hc.inject {
                        Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. }) => Some((hc_inj_s, *w, *scales)),
                        _ => None,
                    }
                } else {
                    None
                };
                if mlp_ni.is_some() {
                    let p = backend.qwen4_hc_inject_bf16_invrms_fp8_ninj(
                        hyper_s,
                        block_out_s,
                        attn_block_out_bf16,
                        hc_inj_s,
                        Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)),
                        mlp_ni,
                        rows,
                        true,
                        stream,
                    )?;
                    mlp_inj_ready = p.is_some();
                    p
                } else {
                    backend.qwen4_hc_inject_bf16_invrms_fp8(
                        hyper_s,
                        block_out_s,
                        attn_block_out_bf16,
                        hc_inj_s,
                        Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)),
                        rows,
                        true,
                        stream,
                    )?
                }
            } else if use_bf16_hc {
                backend.qwen4_hc_inject_bf16_norm_fp8(
                    hyper_s,
                    block_out_s,
                    attn_block_out_bf16,
                    hc_inj_s,
                    Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)),
                    rows,
                    true,
                    stream,
                )?
            } else if rows >= 2 && rows <= 16 && dream_hooks.is_none() && lw.mlp_hc.down.is_fp8() && lw.mlp_hc.inject.as_ref().map_or(true, |w| w.is_fp8()) {
                // Wave 4B universal parallel 4-stream HC inject + per-stream FP8 + Split-K K-perm HC down!
                backend.qwen4_hc_inject_fp8_norm_z(
                    hyper_s,
                    block_out_s,
                    hc_inj_s,
                    Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)),
                    None,
                    Some(sc.hc_down),
                    rows,
                    c,
                    h,
                    stream,
                )?
            } else {
                let mlp_ni_fp8 = if rows <= 48 && dream_hooks.is_none() {
                    match &lw.mlp_hc.inject {
                        Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. }) => Some((*w, *scales)),
                        _ => None,
                    }
                } else {
                    None
                };
                let (fp8_p, did_ni) = backend.qwen4_hc_inject_fp8_norm_ni(
                    hyper_s,
                    block_out_s,
                    hc_inj_s,
                    Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)),
                    None,
                    mlp_ni_fp8,
                    rows,
                    c,
                    h,
                    want_mlp_fp8,
                    stream,
                )?;
                mlp_inj_ready = did_ni;
                fp8_p
            };
            h_norm_is_invrms_s = use_ir && h_norm_fp8_s.is_some();
            let tp_i1 = sync_mark(prof);
            if prof { t_inject += tp_i0.elapsed().as_secs_f64() * 1000.0; }

            // ---- Sub-block 2: MLP Hyper-Connection + Sparse MoE + Shared Expert ----
            backend.seg_mark("hc_pre_mlp", stream);
            let res = if use_bf16_hc && h_norm_fp8_s.is_some() {
                let (ok, xf8) = run_hc_pre_w4a_bf16_sliced(backend, cfg, &lw.mlp_hc, sc, hyper_s, x_mixed_s, hc_inj_s, rows, h_norm_fp8_s, h_norm_is_invrms_s, mlp_inj_ready, true, want_mlp_fp8, stream)?;
                if ok { x_mlp_bf16_s = true; (false, xf8) } else { run_hc_pre_fp8_inj_sliced(backend, cfg, &lw.mlp_hc, sc, hyper_s, x_mixed_s, hc_inj_s, rows, !h_norm_is_invrms_s, mlp_inj_ready, h_norm_fp8_s, want_mlp_fp8, moe_x16_opt, stream)? }
            } else {
                run_hc_pre_fp8_inj_sliced(backend, cfg, &lw.mlp_hc, sc, hyper_s, x_mixed_s, hc_inj_s, rows, !h_norm_is_invrms_s, mlp_inj_ready, h_norm_fp8_s, want_mlp_fp8, moe_x16_opt, stream)?
            };
            if prof { let _ = backend.sync_stream(stream); t_hc += tp_i1.elapsed().as_secs_f64() * 1000.0; }
            res
        };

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
                    if x_mlp_bf16_s {
                        backend.qwen4_bf16_to_f32(if use_subchunk { sc.dflash_taps[slot].slice(r0 * h * 4, rows * h * 4) } else { sc.dflash_taps[slot] }, x_mixed_s, rows * h, stream)?;
                    } else {
                        backend.vec_copy(if use_subchunk { sc.dflash_taps[slot].slice(r0 * h * 4, rows * h * 4) } else { sc.dflash_taps[slot] }, x_mixed_s, rows * h, stream)?;
                    }
                }
            }
        }

        if !use_subchunk {
            _x_mlp_bf16 = x_mlp_bf16_s;
            moe_x16_ready = moe_x16_ready_s;
            mlp_nvfp4_ready = mlp_nvfp4_ready_s;
            x_mlp_fp8 = x_mlp_fp8_s;
            h_norm_ready = h_norm_ready_s;
            h_norm_is_bf16 = h_norm_is_bf16_s;
            h_norm_is_invrms = h_norm_is_invrms_s;
            h_norm_fp8 = h_norm_fp8_s;
            next_inj_ready = next_inj_ready_s;
        } else {
            _x_mlp_bf16 = x_mlp_bf16_s;
            // Tax #2 fix: quantize BF16 x_mixed_s -> FP8 in-slice directly into sc.shared_out
            // (free until shared_down!) while x_mixed_s is still hot in L2!
            if x_mlp_bf16_s && !use_strict_bf16_hc {
                let x8_bytes = (total_rows * h).next_multiple_of(256);
                if x8_bytes + total_rows * 4 <= sc.shared_out.size_bytes {
                    let x8_s = sc.shared_out.slice(r0 * h, rows * h);
                    let xsc_s = sc.shared_out.slice(x8_bytes + r0 * 4, rows * 4);
                    let ok_q = backend.qwen4_bf16_to_fp8_rows_into(x8_s, xsc_s, x_mixed_s, rows, h, stream)?;
                    if ok_q && r0 == 0 {
                        x_mlp_fp8 = Some((sc.shared_out.slice(0, x8_bytes), sc.shared_out.slice(x8_bytes, total_rows * 4)));
                    } else if !ok_q {
                        x_mlp_fp8 = None;
                    }
                }
            }
        }
        } // end for r0 in (0..total_rows).step_by(sub_step)
        let _ = (moe_x16_ready, next_inj_ready, _x_mlp_bf16);
        match &lw.attn {
            Qwen4AttnWeights::Gdn(_) => { gdn_idx = gdn_idx_layer + 1; }
            Qwen4AttnWeights::Qsa(_) => { qsa_idx = qsa_idx_layer + 1; }
        }
        deferred_mlp_inj = false;
        if use_subchunk && !use_strict_bf16_hc && x_mlp_fp8.is_none() {
            x_mlp_fp8 = backend.qwen4_bf16_to_fp8_rows(sc.x_mixed, total_rows, h, stream)?;
            mlp_nvfp4_ready = false;
        }
        let rows = total_rows;
        let pos0 = base_pos0;
        let _ = (rows, pos0);
        // Fuse Shared Expert (gate, up, gate_scalar) + Router logits into 1 multi-GEMV launch!
        backend.seg_mark("shared_router", stream);
        let tp_sr0 = sync_mark(prof);
        let mut shared_gu_bf16 = false;
        if use_bf16_hc && mxfp8_mlp_on() && rows >= mxfp8_min_rows() {
            if let (
                Some(g_mx), Some(u_mx), Some((x8, xsc)),
                crate::weights::Qwen4LinearWeight::Fp8 { w: wsg, scales: ssg, n_rows: _, k_cols: kg },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wr, scales: sr, n_rows: nr, .. },
            ) = (lw.shared_gate_mx, lw.shared_up_mx, x_mlp_fp8, &lw.shared_expert_gate, &lw.router_w) {
                if let Some((mx8, mxsf)) = backend.bf16_to_mxfp8_rows(sc.x_mixed, rows, h, stream)? {
                    let ok_g = backend.gemm_mxfp8_bf16_out(sc.shared_g, mx8, mxsf, g_mx.w, g_mx.sf, rows, g_mx.n_rows, g_mx.k_cols, stream)?;
                    let ok_u = ok_g && backend.gemm_mxfp8_bf16_out(sc.shared_u, mx8, mxsf, u_mx.w, u_mx.sf, rows, u_mx.n_rows, u_mx.k_cols, stream)?;
                    if ok_u {
                        let _ = backend.qwen4_shared_gate_fp8_rows(sc.shared_gate, x8, xsc, *wsg, *ssg, rows, *kg, stream)?;
                        shared_gu_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(x8, xsc, &[(sc.router_logits, *wr, *sr, *nr, false)], rows, *kg, stream)?;
                    }
                }
            }
        }
        let mut shared_nvfp4_done = false;
        if !shared_gu_bf16 && use_bf16_hc && _x_mlp_bf16 && lw.shared_gate_proj.is_nvfp4() && lw.shared_up_proj.is_nvfp4() {
            let sh_y_bf16 = true;
            let segs = [
                lw.shared_gate_proj.nvfp4_seg(sc.x_mixed, sc.shared_g, sh_y_bf16),
                lw.shared_up_proj.nvfp4_seg(sc.x_mixed, sc.shared_u, sh_y_bf16),
            ];
            let nv_sh_ok = backend.nvfp4_dense_multi_rows(&segs, rows, _x_mlp_bf16, stream)?;
            debug_assert!(nv_sh_ok, "nvfp4_dense_multi_rows failed for shared rows={rows}");
            if let (
                Some((x8, xsc)),
                crate::weights::Qwen4LinearWeight::Fp8 { w: wsg, scales: ssg, n_rows: nsg, k_cols: ksg },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wr, scales: sr, n_rows: nr, .. },
            ) = (x_mlp_fp8, &lw.shared_expert_gate, &lw.router_w) {
                if rows >= 256 && backend.qwen4_shared_gate_fp8_rows(sc.shared_gate, x8, xsc, *wsg, *ssg, rows, *ksg, stream)? {
                    let _ = backend.gemm_fp8_prequant_multi_rows_out_fmt(x8, xsc, &[(sc.router_logits, *wr, *sr, *nr, false)], rows, *ksg, stream)?;
                } else {
                    let _ = backend.gemm_fp8_prequant_multi_rows_out_fmt(x8, xsc, &[(sc.shared_gate, *wsg, *ssg, *nsg, false), (sc.router_logits, *wr, *sr, *nr, false)], rows, *ksg, stream)?;
                }
            } else {
                matmul_multi_rows_prequant(backend, &[(&lw.shared_expert_gate, sc.x_mixed, sc.shared_gate), (&lw.router_w, sc.x_mixed, sc.router_logits)], rows, sc.x_mixed, x_mlp_fp8, stream)?;
            }
            shared_gu_bf16 = sh_y_bf16;
            shared_nvfp4_done = true;
        }
        if !shared_gu_bf16 && use_bf16_hc && _x_mlp_bf16 {
            if let (
                Some((x8, xsc)),
                crate::weights::Qwen4LinearWeight::Fp8 { w: wg, scales: sg, n_rows: ng, k_cols: kg },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wu, scales: su, n_rows: nu, .. },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wsg, scales: ssg, n_rows: nsg, .. },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wr, scales: sr, n_rows: nr, .. },
            ) = (x_mlp_fp8, &lw.shared_gate_proj, &lw.shared_up_proj, &lw.shared_expert_gate, &lw.router_w) {
                if rows >= 256 && backend.qwen4_shared_gate_fp8_rows(sc.shared_gate, x8, xsc, *wsg, *ssg, rows, *kg, stream)? {
                    shared_gu_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        x8,
                        xsc,
                        &[
                            (sc.shared_g, *wg, *sg, *ng, true),
                            (sc.shared_u, *wu, *su, *nu, true),
                            (sc.router_logits, *wr, *sr, *nr, false),
                        ],
                        rows,
                        *kg,
                        stream,
                    )?;
                } else {
                    shared_gu_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        x8,
                        xsc,
                        &[
                            (sc.shared_g, *wg, *sg, *ng, true),
                            (sc.shared_u, *wu, *su, *nu, true),
                            (sc.shared_gate, *wsg, *ssg, *nsg, false),
                            (sc.router_logits, *wr, *sr, *nr, false),
                        ],
                        rows,
                        *kg,
                        stream,
                    )?;
                }
            }
        }
        if !shared_gu_bf16 && !shared_nvfp4_done && use_strict_bf16_hc && _x_mlp_bf16 {
            if let (
                crate::weights::Qwen4LinearWeight::Bf16 { w: wg, n_rows: ng, k_cols: kg },
                crate::weights::Qwen4LinearWeight::Bf16 { w: wu, n_rows: nu, .. },
                crate::weights::Qwen4LinearWeight::Bf16 { w: wsg, .. },
                crate::weights::Qwen4LinearWeight::Bf16 { w: wr, n_rows: nr, .. },
            ) = (&lw.shared_gate_proj, &lw.shared_up_proj, &lw.shared_expert_gate, &lw.router_w) {
                let ok_g = backend.gemm_bf16_prequant_rows_out_fmt(sc.shared_g, sc.x_mixed, *wg, rows, *ng, *kg, true, stream)?;
                let ok_u = ok_g && backend.gemm_bf16_prequant_rows_out_fmt(sc.shared_u, sc.x_mixed, *wu, rows, *nu, *kg, true, stream)?;
                let ok_sg = ok_u && backend.qwen4_shared_gate_bf16_rows(sc.shared_gate, sc.x_mixed, *wsg, rows, *kg, stream)?;
                let ok_r = ok_sg && backend.gemm_bf16_prequant_rows(sc.router_logits, sc.x_mixed, *wr, rows, *nr, *kg, stream)?;
                shared_gu_bf16 = ok_r;
            }
        }
        static DAG_SH_FULL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dag_sh_full_on = *DAG_SH_FULL.get_or_init(|| {
            std::env::var("SMALLTIDE_DAG_SH_MOE").map_or(true, |v| v.trim() != "0")
                && std::env::var("SMALLTIDE_DAG_SH_FULL").map_or(true, |v| v.trim() != "0")
                && std::env::var("SMALLTIDE_QWEN4_MOE_VERIFY").map_or(true, |v| !v.trim().eq_ignore_ascii_case("rows"))
        });
        let can_dag_sh_full = dag_sh_full_on
            && !shared_gu_bf16
            && !shared_nvfp4_done
            && pager.all_resident
            && rows >= 2
            && rows <= 32
            && !watch_this
            && dream_hooks.is_none()
            && doorbell_step.is_none()
            && !(tap_layers.is_some() && tap_mode == DFlashTapMode::MlpOut);
        if !shared_gu_bf16 && !shared_nvfp4_done {
            if can_dag_sh_full {
                // Wave 6A full Shared-Expert || (Router + MoE) DAG fork:
                // Branch 1 computes SH_g + SH_u + SH_gate -> SH_down completely overlapped behind Router + MoE!
                backend.auto_graph_fork(stream);
                matmul_multi_rows_prequant(
                    backend,
                    &[
                        (&lw.shared_gate_proj, sc.x_mixed, sc.shared_g),
                        (&lw.shared_up_proj, sc.x_mixed, sc.shared_u),
                        (&lw.shared_expert_gate, sc.x_mixed, sc.shared_gate),
                    ],
                    rows,
                    sc.x_mixed,
                    x_mlp_fp8,
                    stream,
                )?;
            } else {
                matmul_multi_rows_prequant(
                    backend,
                    &[
                        (&lw.shared_gate_proj, sc.x_mixed, sc.shared_g),
                        (&lw.shared_up_proj, sc.x_mixed, sc.shared_u),
                        (&lw.shared_expert_gate, sc.x_mixed, sc.shared_gate),
                        (&lw.router_w, sc.x_mixed, sc.router_logits),
                    ],
                    rows,
                    sc.x_mixed,
                    x_mlp_fp8,
                    stream,
                )?;
            }
        }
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
        let fuse_router_moe = pager.all_resident && rows >= 2 && rows <= 32 && !use_scalar_rows && !watch_this && dream_hooks.is_none();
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
            static DAG_SH_MOE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
            let dag_sh_moe_on = *DAG_SH_MOE.get_or_init(|| {
                std::env::var("SMALLTIDE_DAG_SH_MOE").map_or(true, |v| v.trim() != "0")
            });
            let can_dag_sh_moe = dag_sh_moe_on
                && !can_dag_sh_full
                && pager.all_resident
                && rows <= 32
                && !watch_this
                && dream_hooks.is_none()
                && !use_doorbell
                && !use_cpu_miss
                && !use_split_overlap
                && !(any_bf16_hc && shared_gu_bf16)
                && !(tap_layers.is_some() && tap_mode == DFlashTapMode::MlpOut);
            if can_dag_sh_moe {
                backend.auto_graph_fork(stream);
            }
            if !(any_bf16_hc && shared_gu_bf16 && pager.all_resident) {
                run_shared_down_dream(&mut dream_hooks)?;
            }
            if can_dag_sh_full {
                backend.auto_graph_branch(stream);
                matmul_multi_rows_prequant(
                    backend,
                    &[(&lw.router_w, sc.x_mixed, sc.router_logits)],
                    rows,
                    sc.x_mixed,
                    x_mlp_fp8,
                    stream,
                )?;
            } else if can_dag_sh_moe {
                backend.auto_graph_branch(stream);
            }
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
        static DAG_SH_MOE_J: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let dag_sh_moe_active = *DAG_SH_MOE_J.get_or_init(|| {
                std::env::var("SMALLTIDE_DAG_SH_MOE").map_or(true, |v| v.trim() != "0")
            })
            && !use_doorbell
            && !use_cpu_miss
            && !use_split_overlap
            && pager.all_resident
            && rows <= 32
            && !watch_this
            && dream_hooks.is_none()
            && !(any_bf16_hc && shared_gu_bf16)
            && !(tap_layers.is_some() && tap_mode == DFlashTapMode::MlpOut);
        let tp_m0 = sync_mark(prof);
        if prof { t_shared_router += tp_sr0.elapsed().as_secs_f64() * 1000.0; }

        let need_mlp_out_buf = tap_layers.is_some() && tap_mode == DFlashTapMode::MlpOut;
        let mut fused_moe_st: Option<smalltide_core::DeviceBuf> = None;
        let mut fused_moe_prescaled = false;
        let mut fused_moe_pers_bf16 = false;
        let mut fused_moe_atomic = false;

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
            if dag_sh_moe_active {
                backend.auto_graph_join(stream);
            }
        } else if rows <= 32 {
            // Fast low-row verify path (DFlash2/MTP/Suffix verify rows=2..32!) using 256-expert GPU grouper + WMMA2!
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
                        static PERS_BF16_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
                        let pers_bf16_on = *PERS_BF16_ON.get_or_init(|| {
                            std::env::var("SMALLTIDE_MOE_PERS_BF16").map_or(true, |v| v.trim() != "0")
                        });
                        let did_pb = if pers_bf16_on && !need_mlp_out_buf && pager.all_resident && rows >= 8 {
                            backend.qwen4_router_moe_rows_grouped_pers_bf16(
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
                            )?
                        } else {
                            false
                        };
                        if did_pb {
                            fused_moe_pers_bf16 = true;
                        } else {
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
                        }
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
                    if fused_moe_pers_bf16 {
                        // Handled below via qwen4_hc_inject_moe_bf16_4s!
                    } else if need_mlp_out_buf {
                        backend.moe_post_rows(sc.block_out, sc.moe_tmp, st_gpu, sc.route, rows, h, stream)?;
                    } else {
                        fused_moe_st = Some(st_gpu);
                    }
                    pager.commit_in_place_lru(layer_idx, staged, stream)?;
                    if dag_sh_moe_active {
                        backend.auto_graph_join(stream);
                    }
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
            let mut ran_atomic = false;
            let mut strict_moe_f32_fallback = false;
            if use_strict_bf16_hc && _x_mlp_bf16 && shared_gu_bf16 {
                let mut sh_bf16_ok = false;
                if let crate::weights::Qwen4LinearWeight::Bf16 { w: wsd, n_rows: nsd, k_cols: ksd } = lw.shared_down_proj {
                    if backend.qwen4_swiglu_bf16_to_bf16_rows(sc.shared_g, sc.shared_g, sc.shared_u, rows * cfg.shared_expert_intermediate_size, stream)? {
                        sh_bf16_ok = backend.gemm_bf16_prequant_rows_out_fmt(sc.shared_out, sc.shared_g, wsd, rows, nsd, ksd, true, stream)?;
                    }
                }
                if sh_bf16_ok && use_strict_fp8_moe {
                    let item_pairs = 128usize;
                    let pairs_off = 65536usize;
                    let max_work = (cfg.num_experts + (rows * 8) / item_pairs).min(pairs_off / 16);
                    backend.qwen4_moe_group_prefill_256(
                        sc.moe_desc, sc.route, st_gpu, rows, item_pairs, pairs_off, max_work, stream,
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
                    ran_atomic = backend.qwen4_moe_grouped_fp8_b128_atomic_l2hot(
                        sc.moe_mid, sc.block_out, sc.x_mixed, sc.route, pager.expert_pool, sc.moe_desc,
                        sc.shared_out, sc.shared_gate, gp, stream,
                    )?;
                }
                if !ran_atomic {
                    // Clean fallback (e.g. SMALLTIDE_STRICT_FP8_MOE=0 A/B test): convert BF16 x_mixed -> FP32 sc.hc_up!
                    backend.qwen4_bf16_to_f32(sc.hc_up, sc.x_mixed, rows * h, stream)?;
                    let item_pairs = backend.moe_grouped_item_pairs(expert_dtype).unwrap_or(64);
                    let pairs_off = 65536usize;
                    let max_work = (cfg.num_experts + (rows * 8) / item_pairs).min(pairs_off / 16);
                    backend.qwen4_moe_group_prefill_256(
                        sc.moe_desc, sc.route, st_gpu, rows, item_pairs, pairs_off, max_work, stream,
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
                        sc.block_out, sc.moe_mid, sc.moe_tmp, sc.hc_up, sc.route, pager.expert_pool, sc.moe_desc, gp, true, stream,
                    )?;
                    if sh_bf16_ok {
                        backend.qwen4_shared_gate_scale_bf16_to_f32(sc.hc_up, sc.shared_out, sc.shared_gate, rows, h, stream)?;
                        backend.vec_add(sc.block_out, sc.block_out, sc.hc_up, rows * h, stream)?;
                    }
                    strict_moe_f32_fallback = true;
                }
            }
            if !ran_atomic && !strict_moe_f32_fallback && use_bf16_hc && _x_mlp_bf16 && shared_gu_bf16 {
                // Fused shared expert: swiglu_bf16_to_fp8 -> shared_down (BF16) -> init FP32 block_out!
                let mut sh_init_ok = false;
                let use_l2hot_sh = backend.qwen4_moe_w2_s32_l2hot_enabled()
                    && matches!(expert_dtype, smalltide_core::DType::NVFP4)
                    && h == 2048
                    && cfg.moe_intermediate_size == 512;
                let init_bo = |b: &B| -> Result<()> {
                    if use_l2hot_sh {
                        Ok(())
                    } else if b.qwen4_moe_w2_s32_atomic_enabled() {
                        b.qwen4_shared_gate_scale_bf16_to_s32(sc.block_out, sc.shared_out, sc.shared_gate, rows, h, stream)
                    } else if b.qwen4_moe_w2_bf16_atomic_enabled() {
                        b.qwen4_shared_gate_scale_bf16(sc.block_out, sc.shared_out, sc.shared_gate, rows, h, stream)
                    } else {
                        b.qwen4_shared_gate_scale_bf16_to_f32(sc.block_out, sc.shared_out, sc.shared_gate, rows, h, stream)
                    }
                };
                if mxfp8_mlp_on() && rows >= mxfp8_min_rows() {
                    if let (Some(d_mx), Some((mx8, mxsf))) = (lw.shared_down_mx, backend.qwen4_swiglu_bf16_to_mxfp8_rows(sc.shared_g, sc.shared_u, rows, stream)?) {
                        if backend.gemm_mxfp8_bf16_out(sc.shared_out, mx8, mxsf, d_mx.w, d_mx.sf, rows, d_mx.n_rows, d_mx.k_cols, stream)? {
                            init_bo(backend)?;
                            sh_init_ok = true;
                        }
                    }
                }
                if !sh_init_ok {
                if let (
                    Some((sg8, sgsc)),
                    crate::weights::Qwen4LinearWeight::Fp8 { w: wsd, scales: ssd, n_rows: nsd, k_cols: ksd },
                ) = (backend.qwen4_swiglu_bf16_to_fp8_rows(sc.shared_g, sc.shared_u, rows, stream)?, &lw.shared_down_proj) {
                    if backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        sg8, sgsc, &[(sc.shared_out, *wsd, *ssd, *nsd, true)], rows, *ksd, stream,
                    )? {
                        init_bo(backend)?;
                        sh_init_ok = true;
                    }
                }
                }
                if !sh_init_ok && lw.shared_down_proj.is_nvfp4() {
                    let seg = lw.shared_down_proj.nvfp4_seg(sc.shared_g, sc.shared_out, true);
                    if backend.nvfp4_dense_swiglu_bf16_rows(seg, sc.shared_g, sc.shared_u, rows, stream)? {
                        init_bo(backend)?;
                        sh_init_ok = true;
                    }
                }
                if sh_init_ok {
                    let item_pairs = backend.qwen4_moe_item_pairs_atomic();
                    let pairs_off = 65536usize;
                    let max_work = (cfg.num_experts + (rows * 8) / item_pairs).min(pairs_off / 16);
                    backend.qwen4_moe_group_prefill_256(
                        sc.moe_desc, sc.route, st_gpu, rows, item_pairs, pairs_off, max_work, stream,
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
                    ran_atomic = if use_l2hot_sh {
                        backend.qwen4_moe_grouped_nvf4_atomic_l2hot(
                            sc.moe_mid, sc.block_out, sc.x_mixed, sc.route, pager.expert_pool, sc.moe_desc,
                            sc.shared_out, sc.shared_gate, gp, mlp_nvfp4_ready, stream,
                        )?
                    } else {
                        backend.qwen4_moe_grouped_nvf4_atomic_skip_qx(
                            sc.moe_mid, sc.block_out, sc.x_mixed, sc.route, pager.expert_pool, sc.moe_desc, gp, mlp_nvfp4_ready, stream,
                        )?
                    };
                }
            }
            if ran_atomic || strict_moe_f32_fallback {
                fused_moe_atomic = ran_atomic;
            } else {
                let item_pairs = backend
                    .moe_grouped_item_pairs(expert_dtype)
                    .unwrap_or(64);
                let pairs_off = 65536usize;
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
                let defer_reduce = !need_mlp_out_buf
                    && c == 4
                    && h == 2048
                    && expert_dtype == smalltide_core::DType::NVFP4
                    && std::env::var("SMALLTIDE_HC_NO_4S").is_err();
                backend.moe_grouped(
                    sc.block_out,
                    sc.moe_mid,
                    sc.moe_tmp,
                    sc.x_mixed,
                    sc.route,
                    pager.expert_pool,
                    sc.moe_desc,
                    gp,
                    !defer_reduce,
                    stream,
                )?;
                fused_moe_prescaled = defer_reduce;
            }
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
        let shared_add = if fused_moe_atomic {
            None
        } else if need_mlp_out_buf {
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
        let want_next_fp8 = rows > 64 && next_norm.is_some() && dream_hooks.is_none();
        h_norm_fp8 = None;
        if !fused_moe_atomic && use_strict_bf16_hc {
            // Strict BF16 HC with FP32 block_out fallback (e.g. SMALLTIDE_STRICT_FP8_MOE=0): inject FP32 block_out into BF16 hyper!
            let _ = backend.qwen4_hc_inject_bf16_norm_fp8(
                sc.hyper, sc.block_out, false, sc.hc_inj, next_norm, rows, false, stream,
            )?;
            h_norm_is_bf16 = next_norm.is_some();
            h_norm_is_invrms = false;
            deferred_mlp_inj = false;
        } else if fused_moe_atomic {
            let is_tap_layer = tap_layers.map_or(false, |t| t.contains(&layer_idx))
                && !(use_subchunk && tap_mode == DFlashTapMode::NextAttnMix);
            let can_defer = any_bf16_hc
                && rows > 512
                && next_norm.is_some()
                && layer_idx + 1 < cfg.num_hidden_layers
                && !is_tap_layer
                && dream_hooks.is_none()
                && (hc_l2_strip_enabled() || use_subchunk || (use_strict_bf16_hc && strict_hc_invrms_m_sub() > 0));
            if can_defer {
                deferred_mlp_inj = true;
                h_norm_fp8 = None;
                h_norm_is_invrms = false;
            } else if use_subchunk {
                let mlp_y_s32 = backend.qwen4_moe_w2_s32_atomic_enabled() || backend.qwen4_moe_w2_s32_l2hot_enabled();
                let mlp_y_bf16 = !mlp_y_s32 && backend.qwen4_moe_w2_bf16_atomic_enabled();
                let y_eb = if mlp_y_bf16 || backend.qwen4_moe_w2_s32_l2hot_enabled() { 2usize } else { 4usize };
                for r0 in (0..rows).step_by(sub_step) {
                    let nr = (rows - r0).min(sub_step);
                    let hyp_s = sc.hyper.slice(r0 * hc_h * 2, nr * hc_h * 2);
                    let bo_s = sc.block_out.slice(r0 * h * y_eb, nr * h * y_eb);
                    let inj_s = sc.hc_inj.slice(r0 * 16 * 4, nr * 16 * 4);
                    let _ = if mlp_y_s32 { backend.qwen4_hc_inject_bf16_norm_fp8_s32(hyp_s, bo_s, inj_s, None, nr, false, stream)? }
                    else { backend.qwen4_hc_inject_bf16_norm_fp8(hyp_s, bo_s, mlp_y_bf16, inj_s, None, nr, false, stream)? };
                }
                deferred_mlp_inj = false;
                h_norm_fp8 = None;
                h_norm_is_invrms = false;
            } else if use_strict_bf16_hc {
                let _ = backend.qwen4_hc_inject_bf16_norm_fp8_s32(
                    sc.hyper, sc.block_out, sc.hc_inj, next_norm, rows, false, stream,
                )?;
                h_norm_is_bf16 = next_norm.is_some();
                h_norm_is_invrms = false;
                let want_next_fp8_eff = want_next_fp8 && !use_strict_bf16_hc;
                let _ = want_next_fp8_eff;
            } else {
                let use_ir = next_norm.is_some() && backend.qwen4_w4a_invrms_hc_enabled();
                let mlp_y_s32 = backend.qwen4_moe_w2_s32_atomic_enabled() || backend.qwen4_moe_w2_s32_l2hot_enabled();
                let mlp_y_bf16 = !mlp_y_s32 && backend.qwen4_moe_w2_bf16_atomic_enabled();
                h_norm_fp8 = if use_ir {
                    let ni_opt = if want_next_fp8 && layer_idx + 1 < cfg.num_hidden_layers && hc_fuse_next_inj_enabled() {
                        match &weights.layers[layer_idx + 1].attn_hc.inject {
                            Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. }) => Some((sc.hc_inj, *w, *scales)),
                            _ => None,
                        }
                    } else { None };
                    if ni_opt.is_some() {
                        let p = if mlp_y_s32 { backend.qwen4_hc_inject_bf16_invrms_fp8_ninj_s32(sc.hyper, sc.block_out, sc.hc_inj, next_norm, ni_opt, rows, want_next_fp8, stream)? }
                        else { backend.qwen4_hc_inject_bf16_invrms_fp8_ninj(sc.hyper, sc.block_out, mlp_y_bf16, sc.hc_inj, next_norm, ni_opt, rows, want_next_fp8, stream)? };
                        next_inj_ready = p.is_some();
                        p
                    } else if mlp_y_s32 { backend.qwen4_hc_inject_bf16_invrms_fp8_s32(sc.hyper, sc.block_out, sc.hc_inj, next_norm, rows, want_next_fp8, stream)? }
                    else { backend.qwen4_hc_inject_bf16_invrms_fp8(sc.hyper, sc.block_out, mlp_y_bf16, sc.hc_inj, next_norm, rows, want_next_fp8, stream)? }
                } else if mlp_y_s32 { backend.qwen4_hc_inject_bf16_norm_fp8_s32(sc.hyper, sc.block_out, sc.hc_inj, next_norm, rows, want_next_fp8, stream)? }
                else { backend.qwen4_hc_inject_bf16_norm_fp8(sc.hyper, sc.block_out, mlp_y_bf16, sc.hc_inj, next_norm, rows, want_next_fp8, stream)? };
                h_norm_is_invrms = use_ir && next_norm.is_some();
            }
        } else if fused_moe_pers_bf16 {
            let next_ni_fp8 = if rows <= 48 && next_norm.is_some() && layer_idx + 1 < cfg.num_hidden_layers && dream_hooks.is_none() {
                match &weights.layers[layer_idx + 1].attn_hc.inject {
                    Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. }) => Some((*w, *scales)),
                    _ => None,
                }
            } else {
                None
            };
            let ok = backend.qwen4_hc_inject_moe_bf16_4s(
                sc.hyper, sc.moe_tmp, sc.hc_inj, next_norm, shared_add, next_ni_fp8, rows, c, h, stream,
            )?;
            if !ok {
                return Err(smalltide_core::SmallTideError::Unsupported("qwen4_hc_inject_moe_bf16_4s".into()));
            }
            next_inj_ready = next_ni_fp8.is_some() && rows >= 8;
        } else if let Some(st_moe) = fused_moe_st {
            let next_hc_fp8 = if layer_idx + 1 < cfg.num_hidden_layers {
                let nh = &weights.layers[layer_idx + 1].attn_hc;
                nh.down.is_fp8() && nh.inject.as_ref().map_or(true, |w| w.is_fp8())
            } else {
                weights.final_hc_mixer.down.is_fp8()
            };
            if rows >= 2 && rows <= 16 && next_norm.is_some() && dream_hooks.is_none() && next_hc_fp8 {
                h_norm_fp8 = backend.qwen4_hc_inject_moe_4s_fp8_z(
                    sc.hyper, sc.moe_tmp, st_moe, sc.route, sc.hc_inj, next_norm, shared_add, sc.block_out,
                    Some(sc.hc_down), rows, c, h, stream,
                )?;
            } else {
                backend.qwen4_hc_inject_moe(sc.hyper, sc.moe_tmp, st_moe, sc.route, sc.hc_inj, next_norm, shared_add, sc.block_out, rows, c, h, stream)?;
            }
        } else if fused_moe_prescaled {
            let next_ni_fp8 = if rows <= 48 && next_norm.is_some() && layer_idx + 1 < cfg.num_hidden_layers && dream_hooks.is_none() {
                match &weights.layers[layer_idx + 1].attn_hc.inject {
                    Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. }) => Some((*w, *scales)),
                    _ => None,
                }
            } else {
                None
            };
            match backend.qwen4_hc_inject_moe_prescaled_fp8_ni(
                sc.hyper, sc.moe_tmp, sc.hc_inj, next_norm, shared_add, next_ni_fp8, rows, c, h, want_next_fp8, stream,
            )? {
                Some((fp8_pair, did_ni)) => {
                    h_norm_fp8 = fp8_pair;
                    next_inj_ready = did_ni;
                }
                None => {
                    backend.moe_reduce_rows(sc.block_out, sc.moe_tmp, h, rows, stream)?;
                    let (fp8_pair, did_ni) = backend.qwen4_hc_inject_fp8_norm_ni(
                        sc.hyper, sc.block_out, sc.hc_inj, next_norm, shared_add, next_ni_fp8, rows, c, h, want_next_fp8, stream,
                    )?;
                    h_norm_fp8 = fp8_pair;
                    next_inj_ready = did_ni;
                }
            }
        } else {
            let next_ni_fp8 = if rows <= 48 && next_norm.is_some() && layer_idx + 1 < cfg.num_hidden_layers && dream_hooks.is_none() {
                match &weights.layers[layer_idx + 1].attn_hc.inject {
                    Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. }) => Some((*w, *scales)),
                    _ => None,
                }
            } else {
                None
            };
            let (fp8_pair, did_ni) = backend.qwen4_hc_inject_fp8_norm_ni(
                sc.hyper, sc.block_out, sc.hc_inj, next_norm, shared_add, next_ni_fp8, rows, c, h, want_next_fp8, stream,
            )?;
            h_norm_fp8 = fp8_pair;
            next_inj_ready = did_ni;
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
                        h_norm_fp8 = None;
                    }
                    DFlashTapMode::MlpOut => {
                        if fused_moe_atomic && backend.qwen4_moe_w2_s32_atomic_enabled() {
                            backend.qwen4_s32_to_f32(sc.dflash_taps[slot], sc.block_out, rows * h, stream)?;
                        } else if fused_moe_atomic && backend.qwen4_moe_w2_bf16_atomic_enabled() {
                            backend.qwen4_bf16_to_f32(sc.dflash_taps[slot], sc.block_out, rows * h, stream)?;
                        } else {
                            backend.vec_copy(sc.dflash_taps[slot], sc.block_out, rows * h, stream)?;
                        }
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
    let mut final_subchunk_lm_done = false;
    if skip_final_if_no_logits && compute_logits_rows == 0 && dream_hooks.is_none() {
        final_subchunk_lm_done = true;
    } else if use_subchunk && dream_hooks.is_none() {
        if compute_logits_rows > 0 {
            let lr = compute_logits_rows.min(rows);
            let s0 = rows - lr;
            let hyp_tail = sc.hyper.slice(s0 * hc_h * 2, lr * hc_h * 2);
            backend.qwen4_bf16_to_f32(sc.hc_up, hyp_tail, lr * hc_h, stream)?;
            let xm_tail = sc.x_mixed.slice(0, lr * h * 4);
            let _ = run_hc_pre_fp8_inj_sliced(
                backend, cfg, &weights.final_hc_mixer, sc,
                sc.hc_up, xm_tail, sc.hc_inj,
                lr, false, false, None, false, None, stream,
            )?;
            weights.lm_head.matmul_rows(backend, sc.logits, xm_tail, lr, stream)?;
        } else {
            // `prefill_prompt_logprobs_lane` passes `compute_logits_rows = 0` and reads `sc.x_mixed[0..rows]` FP32!
            for r0 in (0..rows).step_by(sub_step) {
                let nr = (rows - r0).min(sub_step);
                let hyp_s = sc.hyper.slice(r0 * hc_h * 2, nr * hc_h * 2);
                backend.qwen4_bf16_to_f32(sc.gdn_qkv, hyp_s, nr * hc_h, stream)?;
                let xm_s = sc.x_mixed.slice(r0 * h * 4, nr * h * 4);
                let _ = run_hc_pre_fp8_inj_sliced(
                    backend, cfg, &weights.final_hc_mixer, sc,
                    sc.gdn_qkv, xm_s, sc.hc_inj,
                    nr, false, false, None, false, None, stream,
                )?;
            }
        }
        final_subchunk_lm_done = true;
    } else {
        let mut final_done = false;
        if use_bf16_hc && h_norm_fp8.is_some() {
            final_done = run_hc_pre_w4a_bf16(backend, cfg, &weights.final_hc_mixer, sc, rows, h_norm_fp8, h_norm_is_invrms, false, false, false, stream)?.0;
        }
        if !final_done && use_strict_bf16_hc {
            if !h_norm_ready {
                backend.qwen4_bf16_to_f32(sc.hc_up, sc.hyper, rows * hc_h, stream)?;
                backend.qwen4_rmsnorm_1plus(sc.h_norm, sc.hc_up, weights.final_hc_mixer.hc_norm, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                h_norm_is_bf16 = false;
            }
            final_done = run_hc_pre_strict_bf16_sliced(
                backend, cfg, &weights.final_hc_mixer, sc, sc.h_norm, h_norm_is_bf16, sc.x_mixed, sc.hc_inj, rows, false, stream,
            )?;
        }
        if !final_done {
            let _ = run_hc_pre_fp8(backend, cfg, &weights.final_hc_mixer, sc, rows, h_norm_ready, h_norm_fp8, false, None, stream)?;
        }
    }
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
    if compute_logits_rows > 0 && !final_subchunk_lm_done {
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
    compute_logits: bool,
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
        real_tokens[b] = if (tok & 0xC000_0000) == 0xC000_0000 {
            QWEN4_VIDEO_PAD
        } else if (tok & 0x8000_0000) != 0 {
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
                let mut all_ids = Vec::with_capacity(rows * store.meta.num_heads);
                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    all_ids.extend_from_slice(
                        &store.meta.compute_ngram_ids(&mut lanes[lane_idx].ple.prev_tokens, &[real_tokens[b]])
                    );
                }
                store.lookup_tokens_flat(&all_ids, f32_sl)?;
            }
            ple_bytes = n_ple * 4;
            ple_ready = true;
        }
    }
    pager.begin_step_rescues(rows);
    pager.wait_pending_adapt(stream)?;
    pager.ring_begin_step();
    let use_batch_kernels = rows > 1 && rows <= 8;
    if use_batch_kernels {
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_batch_pos)?;
            let u32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut u32, rows);
            for b in 0..rows {
                u32_sl[b] = pos_list[b] as u32;
            }
        }
    }
    backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
    if ple_ready {
        backend.memcpy_h2d_async(sc.ple_emb, 0, sc.pinned_ple, 0, ple_bytes, stream)?;
    }
    if use_batch_kernels {
        backend.memcpy_h2d_async(sc.d_batch_pos, 0, sc.pinned_batch_pos, 0, rows * 4, stream)?;
    }
    sc.mark_pinned_uploads(stream)?;
    static BATCH_GRAPH_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let batch_graph_on = *BATCH_GRAPH_ON.get_or_init(|| {
        std::env::var("SMALLTIDE_BATCH_GRAPH").map_or(true, |v| v.trim() != "0")
    });
    if pager.all_resident && use_batch_kernels && batch_graph_on && !pager.watch_routes {
        let mut lane_sig = 0u64;
        for (b, &(lane_idx, _)) in batch.iter().enumerate() {
            lane_sig |= ((lane_idx as u64) & 0xFu64) << (b * 4);
        }
        backend.tag_auto_graph(
            stream,
            0x5157_4E34_BA7C_0000u64
                ^ ((rows as u64) << 40)
                ^ ((compute_logits as u64) << 39)
                ^ ((kv_pool.bf16_mode as u64) << 38)
                ^ lane_sig,
        );
        backend.auto_graph_no_pdl(stream, true);
    }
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
                if !backend.qwen4_ple_norm_gate_norm(
                    sc.ple_gv, sc.ple_gv_norm, sc.ple_key, sc.hyper, sc.ple_val,
                    ple_w.norm_key, ple_w.norm_query, ple_w.norm_conv,
                    rows, c, h, cfg.rms_norm_eps, stream,
                )? {
                    backend.qwen4_rmsnorm_1plus(sc.ple_key, sc.ple_key, ple_w.norm_key, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    backend.qwen4_rmsnorm_1plus(sc.h_norm, sc.hyper, ple_w.norm_query, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    backend.qwen4_ple_gate(sc.ple_gv, sc.ple_key, sc.h_norm, sc.ple_val, rows, c, h, stream)?;
                    backend.qwen4_rmsnorm_1plus(sc.ple_gv_norm, sc.ple_gv, ple_w.norm_conv, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                }
                let row_bytes = hc_h * 4;
                let ple_items: Vec<_> = batch.iter().enumerate().map(|(b, &(lane_idx, _))| {
                    (
                        sc.hyper.slice(b * row_bytes, row_bytes),
                        lanes[lane_idx].ple.conv,
                        sc.ple_gv.slice(b * row_bytes, row_bytes),
                        sc.ple_gv_norm.slice(b * row_bytes, row_bytes),
                        None,
                        Some(sc.h_norm.slice(b * row_bytes, row_bytes)),
                        1usize,
                    )
                }).collect();
                let fused_cn = backend.qwen4_ple_conv_add_batch_norm(
                    &ple_items, ple_w.conv1d_w, Some(lw.attn_hc.hc_norm), hc_h, c, cfg.rms_norm_eps, stream,
                )?;
                if !fused_cn {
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
                }
                h_norm_ready = fused_cn;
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
                if use_batch_kernels {
                    let mut conv_states = [sc.gdn_qkv; 8];
                    let mut ssm_states = [sc.gdn_out; 8];
                    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                        conv_states[b] = lanes[lane_idx].gdn[gi].conv;
                        ssm_states[b] = lanes[lane_idx].gdn[gi].ssm;
                    }
                    backend.qwen4_gdn_conv1d_silu_gate_batch(
                        sc.gdn_qkv,
                        &conv_states[..rows],
                        sc.gdn_qkv,
                        g.conv1d_w,
                        sc.gdn_beta,
                        sc.gdn_g,
                        sc.gdn_a,
                        sc.gdn_b,
                        g.a_log,
                        g.dt_bias,
                        gdn_conv_dim,
                        nv,
                        stream,
                    )?;
                    backend.qwen4_gdn_recurrent_batch(
                        sc.gdn_out,
                        &ssm_states[..rows],
                        sc.gdn_qkv,
                        sc.gdn_beta,
                        sc.gdn_g,
                        nk,
                        nv,
                        stream,
                    )?;
                } else {
                    let (lane_idx, _) = batch[0];
                    let gs = &lanes[lane_idx].gdn[gi];
                    backend.qwen4_gdn_conv1d_silu_gate(
                        sc.gdn_qkv,
                        gs.conv,
                        sc.gdn_qkv,
                        g.conv1d_w,
                        None,
                        sc.gdn_beta,
                        sc.gdn_g,
                        sc.gdn_a,
                        sc.gdn_b,
                        g.a_log,
                        g.dt_bias,
                        gdn_conv_dim,
                        nv,
                        1,
                        stream,
                    )?;
                    backend.qwen4_gdn_recurrent(
                        sc.gdn_out,
                        gs.ssm,
                        gs.ssm,
                        sc.gdn_qkv,
                        sc.gdn_beta,
                        sc.gdn_g,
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
                let vc = kv_pool.v_cache[qi];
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

                let mut qsa_batched = false;
                if use_batch_kernels {
                    let mut pts = [sc.qsa_topk; 8];
                    let mut ikcs = [sc.qsa_iq; 8];
                    let mut ikts = [sc.qsa_iq; 8];
                    let mut rds = [0i32; 8];
                    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                        let st = &lanes[lane_idx];
                        pts[b] = st.page_table_gpu;
                        ikcs[b] = st.qsa[qi].ik_comp;
                        ikts[b] = st.qsa[qi].ik_tail;
                        rds[b] = st.rope_delta;
                    }
                    let b_prep = if kv_pool.bf16_mode {
                        backend.qwen4_qsa_prep_batch_bf16(
                            sc.qsa_q, sc.qsa_gate, kc, vc,
                            sc.qsa_qg, sc.qsa_k, sc.qsa_v,
                            q.q_norm, q.k_norm,
                            &pts[..rows], sc.d_batch_pos, &rds[..rows],
                            cfg.num_attention_heads, cfg.num_key_value_heads,
                            cfg.rope_theta, cfg.rms_norm_eps, stream,
                        )?
                    } else {
                        let ks = kv_pool.k_scales[qi];
                        let vs = kv_pool.v_scales[qi];
                        backend.qwen4_qsa_prep_batch(
                            sc.qsa_q, sc.qsa_gate, kc, ks, vc, vs,
                            sc.qsa_qg, sc.qsa_k, sc.qsa_v,
                            q.q_norm, q.k_norm,
                            &pts[..rows], sc.d_batch_pos, &rds[..rows],
                            cfg.num_attention_heads, cfg.num_key_value_heads,
                            cfg.rope_theta, cfg.rms_norm_eps, stream,
                        )?
                    };
                    let b_idx = if b_prep {
                        backend.qwen4_qsa_indexer_batch(
                            sc.qsa_iq, sc.qsa_scores, sc.qsa_topk,
                            &ikcs[..rows], &ikts[..rows], sc.qsa_idx_qk,
                            q.index_q_ln, q.index_k_ln,
                            sc.d_batch_pos, &rds[..rows],
                            sc.max_groups, budget_groups,
                            cfg.rope_theta, cfg.rms_norm_eps, stream,
                        )?
                    } else {
                        false
                    };
                    if b_idx {
                        let fixed_splits = 16usize.min(sc.max_splits);
                        qsa_batched = if kv_pool.bf16_mode {
                            backend.qwen4_qsa_attn_batch_bf16(
                                sc.qsa_out, sc.qsa_part_o, sc.qsa_part_m, sc.qsa_part_l,
                                sc.qsa_q, sc.qsa_gate, kc, vc,
                                &pts[..rows], sc.qsa_topk, sc.d_batch_pos,
                                cfg.num_attention_heads, cfg.num_key_value_heads,
                                budget_groups, fixed_splits, stream,
                            )?
                        } else {
                            let ks = kv_pool.k_scales[qi];
                            let vs = kv_pool.v_scales[qi];
                            backend.qwen4_qsa_attn_batch(
                                sc.qsa_out, sc.qsa_part_o, sc.qsa_part_m, sc.qsa_part_l,
                                sc.qsa_q, sc.qsa_gate, kc, ks, vc, vs,
                                &pts[..rows], sc.qsa_topk, sc.d_batch_pos,
                                cfg.num_attention_heads, cfg.num_key_value_heads,
                                budget_groups, fixed_splits, stream,
                            )?
                        };
                    }
                }
                if !qsa_batched {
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

                    if kv_pool.bf16_mode {
                        backend.qwen4_qsa_prep_bf16(
                            q_b,
                            gate_b,
                            kc,
                            vc,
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
                    } else {
                        let ks = kv_pool.k_scales[qi];
                        let vs = kv_pool.v_scales[qi];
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
                    }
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
                    if kv_pool.bf16_mode {
                        backend.qwen4_qsa_attn_bf16(
                            out_b,
                            sc.qsa_part_o,
                            sc.qsa_part_m,
                            sc.qsa_part_l,
                            q_b,
                            gate_b,
                            kc,
                            vc,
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
                    } else {
                        let ks = kv_pool.k_scales[qi];
                        let vs = kv_pool.v_scales[qi];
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
                }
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
        let moe_x16_opt = if rows >= 2 && rows <= 32 { Some(sc.moe_x16) } else { None };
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
        let fuse_router_moe = pager.all_resident && rows >= 2 && rows <= 32 && !watch_this;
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

    // ---- Final HC Mixer + Optional Batched LM Head (`[rows, vocab_size]`) ----
    let _ = run_hc_pre(backend, cfg, &weights.final_hc_mixer, sc, rows, h_norm_ready, None, stream)?;
    if compute_logits {
        weights
            .lm_head
            .matmul_rows(backend, sc.logits, sc.x_mixed, rows, stream)?;
    }

    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
        lanes[lane_idx].pos = pos_list[b] + 1;
    }
    if watch_this {
        pager.commit_watched_route(batch[0].0, pos_list[0], batch[0].1);
    }
    Ok(())
}

/// Wave 5B: Multi-lane batched speculative verify forward pass (`B <= 8`, `m_width <= 8`, `B * m_width <= 32`).
/// Shares 100% of dense weights, HyperConnections, grouped NVFP4 MoE, and router across all `B * m` rows,
/// snapshots per-lane PLE/GDN/QSA-tail state for exact rollback, captures `sc.dflash_taps[0..5]`,
/// and leaves `lanes[lane_b].pos = pos0_b + m_width` (rewound to `pos0_b + keep_b` on rollback).
/// Wave 13A.1: Optional lazy-commit state carried from step k into step k+1's GDN verify kernel.
#[derive(Clone, Copy)]
pub struct Qwen4GdnLazyPrev {
    pub rb_table: smalltide_core::DeviceBuf,
    pub prev_prm: smalltide_core::DeviceBuf,
    pub prev_buf_idx: usize,
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_verify_batch<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    weights: &Qwen4DenseWeights<B>,
    ple_store: Option<&PleNgramStore>,
    pager: &mut Qwen4TidePager<B>,
    kv_pool: &mut Qwen4KvPool<B>,
    lanes: &mut [Qwen4SeqState<B>],
    sc: &Qwen4Scratch<B>,
    batch: &[(usize, &[u32])],
    m_width: usize,
    tap_layers: Option<&[usize; 5]>,
    tap_mode: DFlashTapMode,
    compute_logits: bool,
    stream: Stream,
) -> Result<()> {
    qwen4_forward_verify_batch_ex(
        backend, cfg, weights, ple_store, pager, kv_pool, lanes, sc, batch,
        m_width, tap_layers, tap_mode, compute_logits, 0, None, stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_verify_batch_ex<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    weights: &Qwen4DenseWeights<B>,
    ple_store: Option<&PleNgramStore>,
    pager: &mut Qwen4TidePager<B>,
    kv_pool: &mut Qwen4KvPool<B>,
    lanes: &mut [Qwen4SeqState<B>],
    sc: &Qwen4Scratch<B>,
    batch: &[(usize, &[u32])],
    m_width: usize,
    tap_layers: Option<&[usize; 5]>,
    tap_mode: DFlashTapMode,
    compute_logits: bool,
    gdn_buf_idx: usize,
    gdn_lazy_prev: Option<Qwen4GdnLazyPrev>,
    stream: Stream,
) -> Result<()> {
    let bs = batch.len();
    if bs == 0 || m_width == 0 {
        return Ok(());
    }
    let total_rows = if batch.iter().any(|&(_, toks)| toks.len() != m_width) {
        let sum_r: usize = batch.iter().map(|&(_, toks)| toks.len()).sum();
        // Keep passed-in bucketed total_rows if caller sized via m_width? No: use exact bucket!
        match sum_r {
            0..=8 => 8,
            9..=12 => 12,
            13..=16 => 16,
            17..=20 => 20,
            21..=24 => 24,
            25..=32 => 32,
            33..=40 => 40,
            _ => 48,
        }
    } else {
        bs * m_width
    };
    let v_ref = sc
        .verify
        .as_ref()
        .expect("qwen4_forward_verify_batch requires Qwen4VerifyScratch");
    let ragged = batch.iter().any(|&(_, toks)| toks.len() != m_width);
    let actual_rows: usize = batch.iter().map(|&(_, toks)| toks.len()).sum();
    let total_rows = if ragged { total_rows.max(actual_rows) } else { total_rows };
    let mut roffs = [0u32; 8];
    let mut mws = [0u32; 8];
    let mut cur_off = 0u32;
    for (b, &(_, toks)) in batch.iter().enumerate() {
        roffs[b] = cur_off;
        mws[b] = toks.len() as u32;
        cur_off += toks.len() as u32;
    }
    debug_assert!(bs <= 8 && bs <= v_ref.max_verify_lanes && m_width <= 8 && total_rows <= v_ref.max_verify_rows && total_rows <= sc.max_rows);
    // Wave 7B: PDL=0 beat PDL=1 by -2.13ms on B=4 and -1.65ms on B=8 on GB10!
    static BATCH_PDL_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let batch_pdl_on = *BATCH_PDL_ON.get_or_init(|| {
        std::env::var("SMALLTIDE_BATCH_SPEC_PDL").map_or(false, |v| v.trim() == "1")
    });
    if !batch_pdl_on {
        backend.auto_graph_no_pdl(stream, true);
    }
    // Wave S2A.1: Supports both FP8 KV and Strict BF16 KV pools!

    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    let hc_h = cfg.hc_hidden_size();
    let gdn_conv_dim = cfg.gdn_conv_dim();
    let nv = cfg.linear_num_value_heads;
    let nk = cfg.linear_num_key_heads;
    let idx_qk_dim = (cfg.indexer_n_heads + cfg.indexer_kv_heads) * cfg.indexer_head_dim;
    let budget_groups = cfg.budget_groups();

    let mut pos_list = [0usize; 8];
    let mut real_tokens = [0u32; 64];
    for (b, &(lane_idx, toks)) in batch.iter().enumerate() {
        debug_assert!(toks.len() <= m_width);
        let pos_b = lanes[lane_idx].pos;
        pos_list[b] = pos_b;
        let rb = roffs[b] as usize;
        let mb = mws[b] as usize;
        for r in 0..mb {
            let tok = toks[r];
            real_tokens[rb + r] = if (tok & 0xC000_0000) == 0xC000_0000 {
                QWEN4_VIDEO_PAD
            } else if (tok & 0x8000_0000) != 0 {
                QWEN4_IMAGE_PAD
            } else {
                tok
            };
        }
        lanes[lane_idx].ensure_pages(pos_b + mb, kv_pool, stream)?;
        lanes[lane_idx].ple.prev_tokens_snap = lanes[lane_idx].ple.prev_tokens;
    }

    // 1. Wave 25E: Lock-free ringed GPU embed_tokens + PLE gather (zero CPU table reads!).
    let want_ple = ple_store.is_some() && !cfg.ple_layer_indices.is_empty();
    let ple_nh = ple_store.map_or(0, |s| s.meta.num_heads);
    let ple_hd = ple_store.map_or(0, |s| s.meta.head_dim);
    let ple_rel_off = (total_rows * 4).next_multiple_of(16);
    let gpu_slot_stride = (ple_rel_off + total_rows * ple_nh.max(1) * 4).next_multiple_of(256);
    let can_gpu_emb_ple = weights.embed_tokens_gpu.is_some()
        && (!want_ple || (weights.ple_gpu_table.is_some() && ple_hd == 128 && ple_nh <= 64))
        && gpu_slot_stride * 8 <= sc.pinned_ple.size_bytes
        && gpu_slot_stride <= sc.d_tok_ple_ids.size_bytes;

    let emb_bytes = total_rows * h * 4;
    let mut ple_ready = false;
    let mut ple_bytes = 0usize;
    let mut ring_slot = 0usize;
    let mut gpu_upload_bytes = 0usize;

    if can_gpu_emb_ple {
        ring_slot = sc.tok_ple_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 7;
        let base_off = ring_slot * gpu_slot_stride;
        unsafe {
            let sl = &mut backend.pinned_as_mut_slice(sc.pinned_ple)?[base_off..base_off + gpu_slot_stride];
            std::ptr::copy_nonoverlapping(real_tokens.as_ptr() as *const u8, sl.as_mut_ptr(), total_rows * 4);
            if want_ple {
                let store = ple_store.unwrap();
                let ple_u32 = std::slice::from_raw_parts_mut(sl.as_mut_ptr().add(ple_rel_off) as *mut u32, total_rows * ple_nh);
                let mut cur_h = 0usize;
                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    let rb = roffs[b] as usize;
                    let mb = mws[b] as usize;
                    store.meta.compute_ngram_ids_u32_into(
                        &mut lanes[lane_idx].ple.prev_tokens,
                        &real_tokens[rb..rb + mb],
                        &mut ple_u32[cur_h..cur_h + mb * ple_nh],
                    );
                    cur_h += mb * ple_nh;
                }
                if cur_h < total_rows * ple_nh {
                    ple_u32[cur_h..total_rows * ple_nh].fill(u32::MAX);
                }
                ple_ready = true;
                gpu_upload_bytes = ple_rel_off + total_rows * ple_nh * 4;
            } else {
                gpu_upload_bytes = total_rows * 4;
            }
        }
    } else {
        sc.wait_pinned_uploads()?;
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
            let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, total_rows * h);
            weights.lookup_embeddings(&real_tokens[..total_rows], f32_sl);
        }
        if let Some(store) = ple_store {
            if !cfg.ple_layer_indices.is_empty() {
                let ple_dim = cfg.ple_embed_dim;
                let n_ple = total_rows * ple_dim;
                unsafe {
                    let sl = backend.pinned_as_mut_slice(sc.pinned_ple)?;
                    let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, n_ple);
                    let mut all_ids = Vec::with_capacity(total_rows * store.meta.num_heads);
                    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                        let rb = roffs[b] as usize;
                        let mb = mws[b] as usize;
                        all_ids.extend_from_slice(
                            &store.meta.compute_ngram_ids(
                                &mut lanes[lane_idx].ple.prev_tokens,
                                &real_tokens[rb..rb + mb],
                            )
                        );
                    }
                    let n_real_ple = actual_rows * ple_dim;
                    store.lookup_tokens_flat(&all_ids, &mut f32_sl[..n_real_ple])?;
                    if n_real_ple < n_ple {
                        f32_sl[n_real_ple..n_ple].fill(0.0);
                    }
                }
                ple_bytes = n_ple * 4;
                ple_ready = true;
            }
        }
    }
    pager.begin_step_rescues(total_rows);
    pager.wait_pending_adapt(stream)?;
    pager.ring_begin_step();
    let pos_off = ring_slot * 128;
    unsafe {
        let sl = backend.pinned_as_mut_slice(sc.pinned_batch_pos)?;
        let u32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr().add(pos_off) as *mut u32, 24);
        for b in 0..bs {
            u32_sl[b] = pos_list[b] as u32;
            u32_sl[8 + b] = roffs[b];
            u32_sl[16 + b] = mws[b];
        }
    }
    if can_gpu_emb_ple {
        backend.memcpy_h2d_async(sc.d_tok_ple_ids, 0, sc.pinned_ple, ring_slot * gpu_slot_stride, gpu_upload_bytes, stream)?;
    } else {
        backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
        if ple_ready {
            backend.memcpy_h2d_async(sc.ple_emb, 0, sc.pinned_ple, 0, ple_bytes, stream)?;
        }
    }
    backend.memcpy_h2d_async(sc.d_batch_pos, 0, sc.pinned_batch_pos, pos_off, if ragged { 24 * 4 } else { bs * 4 }, stream)?;
    backend.qwen4_set_verify_layout(if ragged { Some(sc.d_batch_pos) } else { None });
    if !can_gpu_emb_ple {
        sc.mark_pinned_uploads(stream)?;
    }

    static BATCH_GRAPH_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let batch_graph_on = *BATCH_GRAPH_ON.get_or_init(|| {
        std::env::var("SMALLTIDE_BATCH_GRAPH").map_or(true, |v| v.trim() != "0")
    });
    if pager.all_resident && batch_graph_on && !pager.watch_routes {
        backend.tag_auto_graph(
            stream,
            0x5157_4E34_B5EC_0000u64
                ^ ((total_rows as u64) << 44)
                ^ ((ragged as u64) << 43)
                ^ ((bs as u64) << 40)
                ^ ((m_width as u64) << 32)
                ^ ((compute_logits as u64) << 39)
                ^ ((gdn_buf_idx as u64 & 1u64) << 62)
                ^ ((gdn_lazy_prev.is_some() as u64) << 61),
        );
    }
    if can_gpu_emb_ple {
        let ok = backend.qwen4_gpu_embed_and_ple(
            sc.emb_in,
            ple_ready.then_some(sc.ple_emb),
            sc.d_tok_ple_ids,
            ple_rel_off,
            weights.embed_tokens_gpu.unwrap(),
            weights.ple_gpu_table,
            weights.ple_gpu_lut,
            total_rows,
            h,
            ple_nh,
            ple_hd,
            stream,
        )?;
        if !ok {
            return Err(smalltide_core::SmallTideError::Unsupported("qwen4_gpu_embed_and_ple batch".into()));
        }
    }

    // Batch-snapshot all QSA ik_tail buffers across all B lanes in ONE launch!
    let mut ik_snaps = Vec::with_capacity(bs * cfg.num_full_layers());
    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
        for (qi, qs) in lanes[lane_idx].qsa.iter().enumerate() {
            ik_snaps.push((v_ref.ik_tail_snap(b, qi), qs.ik_tail, qs.ik_tail.size_bytes / 4));
        }
    }
    backend.vec_copy_batch(&ik_snaps, stream)?;
    backend.qwen4_repeat_hc(sc.hyper, sc.emb_in, total_rows, c, h, stream)?;

    let mut qsa_idx = 0usize;
    let mut gdn_idx = 0usize;
    let mut h_norm_ready = false;
    let mut next_inj_ready = false;

    static PIPE_BATCH_GRAPH_ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    let pipe_batch_graph_on = *PIPE_BATCH_GRAPH_ON.get_or_init(|| {
        std::env::var("SMALLTIDE_PIPE_GRAPH").map_or(false, |v| v.trim() == "1")
    });

    for layer_idx in 0..cfg.num_hidden_layers {
        if layer_idx == 3 && pipe_batch_graph_on && pager.all_resident && batch_graph_on && !pager.watch_routes {
            backend.flush_auto_graph(stream)?;
            backend.tag_auto_graph(
                stream,
                0x5157_4E34_B5ED_7A11u64
                    ^ ((total_rows as u64) << 44)
                    ^ ((ragged as u64) << 43)
                    ^ ((bs as u64) << 40)
                    ^ ((m_width as u64) << 32)
                    ^ ((compute_logits as u64) << 39)
                    ^ ((gdn_buf_idx as u64 & 1u64) << 62)
                    ^ ((gdn_lazy_prev.is_some() as u64) << 61),
            );
        }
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
                    total_rows,
                    stream,
                )?;
                if !backend.qwen4_ple_norm_gate_norm(
                    sc.ple_gv, sc.ple_gv_norm, sc.ple_key, sc.hyper, sc.ple_val,
                    ple_w.norm_key, ple_w.norm_query, ple_w.norm_conv,
                    total_rows, c, h, cfg.rms_norm_eps, stream,
                )? {
                    backend.qwen4_rmsnorm_1plus(sc.ple_key, sc.ple_key, ple_w.norm_key, total_rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    backend.qwen4_rmsnorm_1plus(sc.h_norm, sc.hyper, ple_w.norm_query, total_rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    backend.qwen4_ple_gate(sc.ple_gv, sc.ple_key, sc.h_norm, sc.ple_val, total_rows, c, h, stream)?;
                    backend.qwen4_rmsnorm_1plus(sc.ple_gv_norm, sc.ple_gv, ple_w.norm_conv, total_rows, c, h, true, cfg.rms_norm_eps, stream)?;
                }
                let ple_items: Vec<_> = batch.iter().enumerate().map(|(b, &(lane_idx, _))| {
                    let rb_bytes = (roffs[b] as usize) * hc_h * 4;
                    let mb = mws[b] as usize;
                    let mb_bytes = mb * hc_h * 4;
                    (
                        sc.hyper.slice(rb_bytes, mb_bytes),
                        lanes[lane_idx].ple.conv,
                        sc.ple_gv.slice(rb_bytes, mb_bytes),
                        sc.ple_gv_norm.slice(rb_bytes, mb_bytes),
                        Some(v_ref.ple_hist(b)),
                        Some(sc.h_norm.slice(rb_bytes, mb_bytes)),
                        mb,
                    )
                }).collect();
                let fused_cn = backend.qwen4_ple_conv_add_batch_norm(
                    &ple_items, ple_w.conv1d_w, Some(lw.attn_hc.hc_norm), hc_h, c, cfg.rms_norm_eps, stream,
                )?;
                if !fused_cn {
                    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                        let rb_bytes = (roffs[b] as usize) * hc_h * 4;
                        let mb = mws[b] as usize;
                        let mb_bytes = mb * hc_h * 4;
                        backend.qwen4_ple_conv_add(
                            sc.hyper.slice(rb_bytes, mb_bytes),
                            lanes[lane_idx].ple.conv,
                            sc.ple_gv.slice(rb_bytes, mb_bytes),
                            sc.ple_gv_norm.slice(rb_bytes, mb_bytes),
                            ple_w.conv1d_w,
                            Some(v_ref.ple_hist(b)),
                            hc_h,
                            mb,
                            stream,
                        )?;
                    }
                }
                h_norm_ready = fused_cn;
            }
        }

        // ---- Sub-block 1: Attention HC + Batched Multi-Row Verify GDN / QSA ----
        let _ = run_hc_pre_inj(backend, cfg, &lw.attn_hc, sc, total_rows, h_norm_ready, next_inj_ready, None, stream)?;
        next_inj_ready = false;

        if let Some(taps) = tap_layers {
            if tap_mode == DFlashTapMode::AttnMix {
                if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, total_rows * h, stream)?;
                }
            } else if tap_mode == DFlashTapMode::NextAttnMix && layer_idx > 0 {
                if let Some(slot) = taps.iter().position(|&id| id + 1 == layer_idx) {
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, total_rows * h, stream)?;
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
                    total_rows,
                    stream,
                )?;
                let mut conv_states = [sc.gdn_qkv; 8];
                let mut conv_hists = [sc.gdn_qkv; 8];
                let mut ssm_in = [sc.gdn_out; 8];
                let mut ssm_out = [sc.gdn_out; 8];
                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    conv_states[b] = lanes[lane_idx].gdn[gi].conv;
                    conv_hists[b] = v_ref.conv_hist(b, gi);
                    ssm_in[b] = lanes[lane_idx].gdn[gi].ssm;
                    ssm_out[b] = v_ref.ssm_snap(b, gi);
                }
                let use_alt = gdn_buf_idx != 0 && gi < v_ref.gdn_verify_qkv_prev.len();
                let qkv_out = if use_alt { v_ref.gdn_verify_qkv_prev[gi] } else { v_ref.gdn_verify_qkv[gi] };
                let beta_out = if use_alt { v_ref.gdn_verify_beta_prev[gi] } else { v_ref.gdn_verify_beta[gi] };
                let g_out = if use_alt { v_ref.gdn_verify_g_prev[gi] } else { v_ref.gdn_verify_g[gi] };
                let ok_c = backend.qwen4_gdn_conv1d_silu_gate_verify_batch(
                    qkv_out,
                    &conv_states[..bs],
                    &conv_hists[..bs],
                    sc.gdn_qkv,
                    g.conv1d_w,
                    beta_out,
                    g_out,
                    sc.gdn_a,
                    sc.gdn_b,
                    g.a_log,
                    g.dt_bias,
                    gdn_conv_dim,
                    nv,
                    m_width,
                    stream,
                )?;
                let ok_r = ok_c && if let Some(lp) = gdn_lazy_prev {
                    backend.qwen4_gdn_recurrent_commit_and_verify_batch(
                        sc.gdn_out,
                        qkv_out,
                        beta_out,
                        g_out,
                        lp.rb_table,
                        lp.prev_prm,
                        lp.prev_buf_idx,
                        gi,
                        nk,
                        nv,
                        m_width,
                        bs,
                        stream,
                    )?
                } else {
                    backend.qwen4_gdn_recurrent_verify_batch(
                        sc.gdn_out,
                        &ssm_out[..bs],
                        &ssm_in[..bs],
                        qkv_out,
                        beta_out,
                        g_out,
                        nk,
                        nv,
                        m_width,
                        stream,
                    )?
                };
                if !ok_r {
                    return Err(smalltide_core::SmallTideError::Unsupported("qwen4_gdn_verify_batch".into()));
                }
                let mut vb_gdn_out_ok = false;
                if g.out_proj.is_nvfp4() && nv == 32 {
                    let seg = g.out_proj.nvfp4_seg(sc.gdn_out, sc.block_out, false);
                    vb_gdn_out_ok = backend.qwen4_gdn_rmsnorm_gated_nvfp4(
                        seg, sc.gdn_out, false, sc.gdn_z, false,
                        g.norm_w, total_rows, cfg.rms_norm_eps, cfg.gdn_use_silu_gate, stream,
                    )?;
                } else if g.out_proj.is_fp8() && nv == 32 {
                    if let (
                        Some((x8, xsc)),
                        crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols },
                    ) = (
                        backend.qwen4_gdn_rmsnorm_gated_fp8(
                            sc.gdn_out, false, sc.gdn_z, false,
                            g.norm_w, total_rows, cfg.rms_norm_eps, cfg.gdn_use_silu_gate, stream,
                        )?,
                        &g.out_proj,
                    ) {
                        vb_gdn_out_ok = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                            x8, xsc, &[(sc.block_out, *w, *scales, *n_rows, false)], total_rows, *k_cols, stream,
                        )?;
                        if !vb_gdn_out_ok {
                            // `qwen4_gdn_rmsnorm_gated_fp8` does not overwrite `sc.gdn_out`; fall through to unfused norm+matmul.
                        }
                    }
                }
                if !vb_gdn_out_ok {
                    backend.qwen4_rmsnorm_gated(
                        sc.gdn_out,
                        sc.gdn_out,
                        sc.gdn_z,
                        g.norm_w,
                        nv,
                        total_rows,
                        cfg.rms_norm_eps,
                        cfg.gdn_use_silu_gate,
                        stream,
                    )?;
                    g.out_proj.matmul_rows(backend, sc.block_out, sc.gdn_out, total_rows, stream)?;
                }
            }
            Qwen4AttnWeights::Qsa(q) => {
                let qi = qsa_idx;
                let kc = kv_pool.k_cache[qi];
                let vc = kv_pool.v_cache[qi];
                let idx_qk_dst = v_ref.qsa_verify_idx_qk[qi];
                qsa_idx += 1;

                matmul_multi_rows(
                    backend,
                    &[
                        (&q.q_proj, sc.x_mixed, sc.qsa_qg),
                        (&q.k_proj, sc.x_mixed, sc.qsa_k),
                        (&q.v_proj, sc.x_mixed, sc.qsa_v),
                        (&q.index_qk_proj, sc.x_mixed, idx_qk_dst),
                    ],
                    total_rows,
                    stream,
                )?;
                let _ = idx_qk_dim;

                let mut pts = [sc.qsa_topk; 8];
                let mut ikcs = [sc.qsa_iq; 8];
                let mut ikts = [sc.qsa_iq; 8];
                let mut rds = [0i32; 8];
                for (b, &(lane_idx, _)) in batch.iter().enumerate() {
                    let st = &lanes[lane_idx];
                    pts[b] = st.page_table_gpu;
                    ikcs[b] = st.qsa[qi].ik_comp;
                    ikts[b] = st.qsa[qi].ik_tail;
                    rds[b] = st.rope_delta;
                }
                let ok_p = if kv_pool.bf16_mode {
                    backend.qwen4_qsa_prep_verify_batch_bf16(
                        sc.qsa_q, sc.qsa_gate, kc, vc,
                        sc.qsa_qg, sc.qsa_k, sc.qsa_v,
                        q.q_norm, q.k_norm,
                        &pts[..bs], sc.d_batch_pos, &rds[..bs],
                        cfg.num_attention_heads, cfg.num_key_value_heads,
                        m_width, cfg.rope_theta, cfg.rms_norm_eps, stream,
                    )?
                } else {
                    let ks = kv_pool.k_scales[qi];
                    let vs = kv_pool.v_scales[qi];
                    backend.qwen4_qsa_prep_verify_batch(
                        sc.qsa_q, sc.qsa_gate, kc, ks, vc, vs,
                        sc.qsa_qg, sc.qsa_k, sc.qsa_v,
                        q.q_norm, q.k_norm,
                        &pts[..bs], sc.d_batch_pos, &rds[..bs],
                        cfg.num_attention_heads, cfg.num_key_value_heads,
                        m_width, cfg.rope_theta, cfg.rms_norm_eps, stream,
                    )?
                };
                let max_pos_b = pos_list[..bs].iter().copied().max().unwrap_or(0);
                let max_cg = ((max_pos_b + m_width + 1) >> 2).max(budget_groups + 1);
                let eff_score_stride = if max_cg <= 4096 {
                    4096
                } else if max_cg <= 8192 {
                    8192
                } else if max_cg <= 16384 {
                    16384
                } else {
                    max_cg.next_multiple_of(1024)
                }.min(sc.max_groups);
                let ok_i = ok_p && backend.qwen4_qsa_indexer_verify_batch(
                    sc.qsa_iq, sc.qsa_scores, sc.qsa_topk,
                    &ikcs[..bs], &ikts[..bs], idx_qk_dst,
                    q.index_q_ln, q.index_k_ln,
                    sc.d_batch_pos, &rds[..bs],
                    m_width, eff_score_stride, budget_groups,
                    cfg.rope_theta, cfg.rms_norm_eps, stream,
                )?;
                static QSA_VERIFY_SPLITS_ENV: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
                let fixed_splits = match *QSA_VERIFY_SPLITS_ENV.get_or_init(|| {
                    std::env::var("SMALLTIDE_QSA_VERIFY_SPLITS")
                        .ok()
                        .and_then(|v| v.trim().parse::<usize>().ok())
                        .filter(|&v| v >= 2 && v <= 16)
                }) {
                    Some(v) => v.min(sc.max_splits),
                    None => {
                        let max_kv = (max_pos_b + m_width).min((budget_groups * 4 + 4).max(16));
                        if max_kv <= 256 { 2 } else if max_kv <= 512 { 4 } else { 8 }.min(sc.max_splits)
                    }
                };
                let ok_a = ok_i && if kv_pool.bf16_mode {
                    backend.qwen4_qsa_attn_verify_batch_bf16(
                        sc.qsa_out, sc.qsa_part_o, sc.qsa_part_m, sc.qsa_part_l,
                        sc.qsa_q, sc.qsa_gate, kc, vc,
                        &pts[..bs], sc.qsa_topk, sc.d_batch_pos,
                        cfg.num_attention_heads, cfg.num_key_value_heads,
                        m_width, budget_groups, fixed_splits, stream,
                    )?
                } else {
                    let ks = kv_pool.k_scales[qi];
                    let vs = kv_pool.v_scales[qi];
                    backend.qwen4_qsa_attn_verify_batch(
                        sc.qsa_out, sc.qsa_part_o, sc.qsa_part_m, sc.qsa_part_l,
                        sc.qsa_q, sc.qsa_gate, kc, ks, vc, vs,
                        &pts[..bs], sc.qsa_topk, sc.d_batch_pos,
                        cfg.num_attention_heads, cfg.num_key_value_heads,
                        m_width, budget_groups, fixed_splits, stream,
                    )?
                };
                if !ok_a {
                    return Err(smalltide_core::SmallTideError::Unsupported("qwen4_qsa_verify_batch".into()));
                }
                q.o_proj.matmul_rows(backend, sc.block_out, sc.qsa_out, total_rows, stream)?;
            }
        }

        // Inject attention output + precompute `mlp_hc.hc_norm` (+ fused `mlp_hc.inject` in registers!).
        let mlp_ni_fp8 = if total_rows <= 48 {
            match &lw.mlp_hc.inject {
                Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. }) => Some((*w, *scales)),
                _ => None,
            }
        } else {
            None
        };
        let (_, mlp_inj_ready) = backend.qwen4_hc_inject_fp8_norm_ni(
            sc.hyper,
            sc.block_out,
            sc.hc_inj,
            Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)),
            None,
            mlp_ni_fp8,
            total_rows,
            c,
            h,
            false,
            stream,
        )?;

        // ---- Sub-block 2: Batched MLP HC + Shared Expert + Sparse MoE ----
        let moe_x16_opt = if total_rows >= 2 && total_rows <= 48 { Some(sc.moe_x16) } else { None };
        let moe_x16_ready = run_hc_pre_inj(backend, cfg, &lw.mlp_hc, sc, total_rows, true, mlp_inj_ready, moe_x16_opt, stream)?;
        if let Some(taps) = tap_layers {
            if tap_mode == DFlashTapMode::MlpMix {
                if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, total_rows * h, stream)?;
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
            total_rows,
            stream,
        )?;
        let fuse_router_moe = pager.all_resident && total_rows >= 2 && total_rows <= 48;
        let st_gpu = pager.layer_slot_table(layer_idx);
        let moe_params = MoeDispatchParams {
            batch_size: total_rows,
            hidden_size: h,
            intermediate_size: cfg.moe_intermediate_size,
            top_k: cfg.num_experts_per_tok,
            weight_dtype: pager.expert_dtype,
            expert_stride_bytes: pager.slab_bytes,
        };
        lw.shared_down_proj.matmul_swiglu_rows(backend, sc.shared_out, sc.shared_g, sc.shared_u, total_rows, stream)?;
        let did_m32 = if fuse_router_moe {
            if backend.qwen4_router_moe_grouped_hybrid_m32(
                sc.block_out, sc.moe_mid, sc.x_mixed, sc.moe_x16, sc.route, sc.router_logits,
                st_gpu, pager.expert_pool, sc.moe_desc, cfg.num_experts, total_rows,
                cfg.norm_topk_prob, moe_x16_ready, moe_params, stream,
            )? {
                true
            } else {
                backend.qwen4_router_moe_grouped_m32(
                    sc.block_out, sc.x_mixed, sc.route, sc.router_logits,
                    st_gpu, pager.expert_pool, sc.moe_desc, cfg.num_experts, total_rows,
                    cfg.norm_topk_prob, moe_params, stream,
                )?
            }
        } else {
            false
        };
        let mut did_pers_bf16 = false;
        if !did_m32 {
            if !fuse_router_moe {
                backend.qwen4_router_softmax_topk8(
                    sc.route,
                    sc.router_logits,
                    cfg.num_experts,
                    total_rows,
                    16,
                    cfg.norm_topk_prob,
                    stream,
                )?;
            }
            if fuse_router_moe {
                did_pers_bf16 = backend.qwen4_router_moe_rows_grouped_pers_bf16(
                    sc.moe_mid, sc.moe_tmp, sc.x_mixed, sc.moe_x16, sc.route, sc.router_logits,
                    st_gpu, pager.expert_pool, sc.moe_desc, cfg.num_experts, total_rows,
                    cfg.norm_topk_prob, moe_x16_ready, moe_params, stream,
                )?;
                if !did_pers_bf16 {
                    backend.qwen4_router_moe_rows_grouped_256(
                        sc.moe_mid, sc.moe_tmp, sc.x_mixed, sc.moe_x16, sc.route, sc.router_logits,
                        st_gpu, pager.expert_pool, sc.moe_desc, cfg.num_experts, total_rows,
                        cfg.norm_topk_prob, moe_x16_ready, moe_params, stream,
                    )?;
                }
            } else {
                backend.qwen4_moe_rows_grouped_256(
                    sc.moe_mid, sc.moe_tmp, sc.x_mixed, sc.moe_x16, sc.route,
                    st_gpu, pager.expert_pool, sc.moe_desc, total_rows, moe_params, stream,
                )?;
            }
        }
        pager.stats.vram_hits += (total_rows * 8) as u64;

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
        if did_pers_bf16 {
            let next_ni_fp8 = if total_rows <= 48 && next_norm.is_some() && layer_idx + 1 < cfg.num_hidden_layers {
                match &weights.layers[layer_idx + 1].attn_hc.inject {
                    Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. }) => Some((*w, *scales)),
                    _ => None,
                }
            } else {
                None
            };
            let ok = backend.qwen4_hc_inject_moe_bf16_4s(
                sc.hyper, sc.moe_tmp, sc.hc_inj, next_norm,
                Some((sc.shared_out, sc.shared_gate)), next_ni_fp8,
                total_rows, c, h, stream,
            )?;
            next_inj_ready = ok && next_ni_fp8.is_some() && total_rows >= 8;
        } else if did_m32 {
            let next_ni_fp8 = if total_rows <= 48 && next_norm.is_some() && layer_idx + 1 < cfg.num_hidden_layers {
                match &weights.layers[layer_idx + 1].attn_hc.inject {
                    Some(crate::weights::Qwen4LinearWeight::Fp8 { w, scales, .. }) => Some((*w, *scales)),
                    _ => None,
                }
            } else {
                None
            };
            let (_, did_ni) = backend.qwen4_hc_inject_fp8_norm_ni(
                sc.hyper,
                sc.block_out,
                sc.hc_inj,
                next_norm,
                Some((sc.shared_out, sc.shared_gate)),
                next_ni_fp8,
                total_rows,
                c,
                h,
                false,
                stream,
            )?;
            next_inj_ready = did_ni;
        } else {
            backend.qwen4_hc_inject_moe(
                sc.hyper,
                sc.moe_tmp,
                st_gpu,
                sc.route,
                sc.hc_inj,
                next_norm,
                Some((sc.shared_out, sc.shared_gate)),
                sc.block_out,
                total_rows,
                c,
                h,
                stream,
            )?;
        }
        h_norm_ready = next_norm.is_some();
    }

    // ---- Final HC Mixer + Optional LM Head ----
    let _ = run_hc_pre(backend, cfg, &weights.final_hc_mixer, sc, total_rows, h_norm_ready, None, stream)?;
    backend.qwen4_set_verify_layout(None);
    if compute_logits {
        weights
            .lm_head
            .matmul_rows(backend, sc.logits, sc.x_mixed, total_rows, stream)?;
    }

    for (b, &(lane_idx, _)) in batch.iter().enumerate() {
        lanes[lane_idx].pos = pos_list[b] + (mws[b] as usize);
    }
    Ok(())
}


/// Wave 11A.4: Batched short-prompt prefill sharing ONE 40-layer trunk pass across `B` lanes
/// (`2 <= B <= 8`, `sum_rows <= sc.max_rows`, text-only, no dream hooks).
/// Shares 100% of Embed/PLE norm/gate, HC pre/inject, GDN/QSA dense projections, Router,
/// Shared Expert, and NVFP4 MoE (`3s_multi4` + `w4a_moe_atomic`), looping only over per-lane
/// sequence-local ops (`ple_conv_add`, GDN `conv1d_silu + recurrent`, QSA `prep + indexer + attn`).
/// Gathers the `B` final-token hidden rows and runs ONE `B`-row `lm_head` -> `sc.logits[0..B*V]`.
#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_prefill_short_batch<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    weights: &Qwen4DenseWeights<B>,
    ple_store: Option<&PleNgramStore>,
    pager: &mut Qwen4TidePager<B>,
    kv_pool: &mut Qwen4KvPool<B>,
    lanes: &mut [Qwen4SeqState<B>],
    sc: &Qwen4Scratch<B>,
    batch: &[(usize, &[u32])],
    tap_layers: Option<&[usize; 5]>,
    tap_mode: DFlashTapMode,
    stream: Stream,
) -> Result<Vec<(usize, usize, usize, usize)>> {
    qwen4_forward_prefill_short_batch_ext(
        backend, cfg, weights, ple_store, pager, kv_pool, lanes, sc, batch, tap_layers, tap_mode, true, stream,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn qwen4_forward_prefill_short_batch_ext<B: ComputeBackend>(
    backend: &B,
    cfg: &Qwen4Config,
    weights: &Qwen4DenseWeights<B>,
    ple_store: Option<&PleNgramStore>,
    pager: &mut Qwen4TidePager<B>,
    kv_pool: &mut Qwen4KvPool<B>,
    lanes: &mut [Qwen4SeqState<B>],
    sc: &Qwen4Scratch<B>,
    batch: &[(usize, &[u32])],
    tap_layers: Option<&[usize; 5]>,
    tap_mode: DFlashTapMode,
    compute_logits: bool,
    stream: Stream,
) -> Result<Vec<(usize, usize, usize, usize)>> {
    let bs = batch.len();
    if bs == 0 {
        return Ok(Vec::new());
    }
    let mut slices: Vec<(usize, usize, usize, usize)> = Vec::with_capacity(bs); // (lane, pos0, ro, len)
    let mut total_rows = 0usize;
    for &(lane_idx, toks) in batch {
        let len_b = toks.len();
        let pos0_b = lanes[lane_idx].pos;
        slices.push((lane_idx, pos0_b, total_rows, len_b));
        total_rows += len_b;
    }
    if total_rows == 0 || total_rows > sc.max_rows {
        return Err(smalltide_core::SmallTideError::InvalidModel(format!(
            "prefill_short_batch invalid total_rows={total_rows} (max_rows={})",
            sc.max_rows
        )));
    }
    for &(lane_idx, pos0_b, _, len_b) in &slices {
        lanes[lane_idx].ensure_pages(pos0_b + len_b, kv_pool, stream)?;
    }

    let h = cfg.hidden_size;
    let c = cfg.hc_count;
    let hc_h = cfg.hc_hidden_size();
    let rows = total_rows;

    // 1. Wave 25E: Lock-free ringed GPU embed_tokens + PLE gather for batched prefill (C4 / Concurrency).
    let want_ple_b = ple_store.is_some() && !cfg.ple_layer_indices.is_empty();
    let ple_nh_b = ple_store.map_or(0, |s| s.meta.num_heads);
    let ple_hd_b = ple_store.map_or(0, |s| s.meta.head_dim);
    let ple_rel_off_b = (rows * 4).next_multiple_of(16);
    let gpu_slot_stride_b = (ple_rel_off_b + rows * ple_nh_b.max(1) * 4).next_multiple_of(256);
    let can_gpu_emb_ple_b = weights.embed_tokens_gpu.is_some()
        && (!want_ple_b || (weights.ple_gpu_table.is_some() && ple_hd_b == 128 && ple_nh_b <= 64))
        && gpu_slot_stride_b * 8 <= sc.pinned_ple.size_bytes
        && gpu_slot_stride_b <= sc.d_tok_ple_ids.size_bytes;

    let emb_bytes = rows * h * 4;
    let mut ple_ready = false;
    let mut ple_bytes = 0usize;
    let mut ring_slot_b = 0usize;
    let mut gpu_upload_bytes_b = 0usize;

    if can_gpu_emb_ple_b {
        ring_slot_b = sc.tok_ple_ring.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & 7;
        let base_off = ring_slot_b * gpu_slot_stride_b;
        unsafe {
            let sl = &mut backend.pinned_as_mut_slice(sc.pinned_ple)?[base_off..base_off + gpu_slot_stride_b];
            let tok_u32 = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut u32, rows);
            for (&(_, toks), &(_, _, ro, len_b)) in batch.iter().zip(slices.iter()) {
                tok_u32[ro..ro + len_b].copy_from_slice(toks);
            }
            if want_ple_b {
                let store = ple_store.unwrap();
                let ple_u32 = std::slice::from_raw_parts_mut(sl.as_mut_ptr().add(ple_rel_off_b) as *mut u32, rows * ple_nh_b);
                for (&(lane_idx, toks), &(_, _, ro, len_b)) in batch.iter().zip(slices.iter()) {
                    store.meta.compute_ngram_ids_u32_into(
                        &mut lanes[lane_idx].ple.prev_tokens,
                        toks,
                        &mut ple_u32[ro * ple_nh_b..(ro + len_b) * ple_nh_b],
                    );
                }
                ple_ready = true;
                gpu_upload_bytes_b = ple_rel_off_b + rows * ple_nh_b * 4;
            } else {
                gpu_upload_bytes_b = rows * 4;
            }
        }
    } else {
        sc.wait_pinned_uploads()?;
        unsafe {
            let sl = backend.pinned_as_mut_slice(sc.pinned_in)?;
            let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, rows * h);
            for (&(_, toks), &(_, _, ro, len_b)) in batch.iter().zip(slices.iter()) {
                weights.lookup_embeddings(toks, &mut f32_sl[ro * h..(ro + len_b) * h]);
            }
        }
        if let Some(store) = ple_store {
            if !cfg.ple_layer_indices.is_empty() {
                let n_ple = rows * cfg.ple_embed_dim;
                unsafe {
                    let sl = backend.pinned_as_mut_slice(sc.pinned_ple)?;
                    let f32_sl = std::slice::from_raw_parts_mut(sl.as_mut_ptr() as *mut f32, n_ple);
                    let mut all_ids = Vec::with_capacity(rows * store.meta.num_heads);
                    for (&(lane_idx, toks), _) in batch.iter().zip(slices.iter()) {
                        all_ids.extend_from_slice(
                            &store.meta.compute_ngram_ids(&mut lanes[lane_idx].ple.prev_tokens, toks)
                        );
                    }
                    store.lookup_tokens_flat(&all_ids, f32_sl)?;
                }
                ple_bytes = n_ple * 4;
                ple_ready = true;
            }
        }
    }
    pager.begin_step_rescues(rows);
    pager.wait_pending_adapt(stream)?;
    pager.ring_begin_step();
    if can_gpu_emb_ple_b {
        backend.memcpy_h2d_async(sc.d_tok_ple_ids, 0, sc.pinned_ple, ring_slot_b * gpu_slot_stride_b, gpu_upload_bytes_b, stream)?;
        let ok = backend.qwen4_gpu_embed_and_ple(
            sc.emb_in,
            ple_ready.then_some(sc.ple_emb),
            sc.d_tok_ple_ids,
            ple_rel_off_b,
            weights.embed_tokens_gpu.unwrap(),
            weights.ple_gpu_table,
            weights.ple_gpu_lut,
            rows,
            h,
            ple_nh_b,
            ple_hd_b,
            stream,
        )?;
        if !ok {
            return Err(smalltide_core::SmallTideError::Unsupported("qwen4_gpu_embed_and_ple prefill_batch".into()));
        }
    } else {
        backend.memcpy_h2d_async(sc.emb_in, 0, sc.pinned_in, 0, emb_bytes, stream)?;
        if ple_ready {
            backend.memcpy_h2d_async(sc.ple_emb, 0, sc.pinned_ple, 0, ple_bytes, stream)?;
        }
        sc.mark_pinned_uploads(stream)?;
    }

    let use_w4a_moe_atomic = rows >= 64
        && pager.all_resident
        && pager.expert_dtype == smalltide_core::DType::NVFP4
        && c == 4
        && h == 2048
        && cfg.moe_intermediate_size == 512
        && backend.qwen4_moe_nvf4_prefill_atomic_enabled();
    let use_bf16_hc = use_w4a_moe_atomic
        && backend.qwen4_w4a_bf16_hc_enabled()
        && weights.layers.iter().all(|l| l.attn_hc.down.is_fp8() && l.attn_hc.up.is_fp8() && l.mlp_hc.down.is_fp8() && l.mlp_hc.up.is_fp8())
        && tap_layers.map_or(true, |_| !matches!(tap_mode, DFlashTapMode::MeanStreams | DFlashTapMode::SumStreams | DFlashTapMode::Stream0 | DFlashTapMode::FinalMixer));

    if use_bf16_hc {
        backend.qwen4_repeat_hc_bf16(sc.hyper, sc.emb_in, rows, c, h, stream)?;
        backend.qwen4_repeat_hc(sc.hc_up, sc.emb_in, rows, c, h, stream)?;
        backend.qwen4_rmsnorm_1plus(sc.h_norm, sc.hc_up, weights.layers[0].attn_hc.hc_norm, rows, c, h, true, cfg.rms_norm_eps, stream)?;
    } else {
        backend.qwen4_repeat_hc(sc.hyper, sc.emb_in, rows, c, h, stream)?;
    }

    let mut qsa_idx = 0usize;
    let mut gdn_idx = 0usize;
    let mut h_norm_ready = use_bf16_hc;
    let mut h_norm_is_invrms = false;
    let mut deferred_mlp_inj = false;
    let mut h_norm_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)> = None;

    for layer_idx in 0..cfg.num_hidden_layers {
        let lw = &weights.layers[layer_idx];

        // ---- Optional Layer-2 PLE injection (shared norm/gate, per-lane conv_add!) ----
        let mut ple_attn_f32_once = false;
        if let Some(ref ple_w) = lw.ple {
            if ple_ready {
                let ple_hyper = if use_bf16_hc {
                    backend.qwen4_bf16_to_f32(sc.hc_up, sc.hyper, rows * hc_h, stream)?;
                    sc.hc_up
                } else {
                    sc.hyper
                };
                matmul_multi_rows(
                    backend,
                    &[(&ple_w.key_proj, sc.ple_emb, sc.ple_key), (&ple_w.value_proj, sc.ple_emb, sc.ple_val)],
                    rows,
                    stream,
                )?;
                if !backend.qwen4_ple_norm_gate_norm(
                    sc.ple_gv, sc.ple_gv_norm, sc.ple_key, ple_hyper, sc.ple_val,
                    ple_w.norm_key, ple_w.norm_query, ple_w.norm_conv,
                    rows, c, h, cfg.rms_norm_eps, stream,
                )? {
                    backend.qwen4_rmsnorm_1plus(sc.ple_key, sc.ple_key, ple_w.norm_key, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    backend.qwen4_rmsnorm_1plus(sc.h_norm, ple_hyper, ple_w.norm_query, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    backend.qwen4_ple_gate(sc.ple_gv, sc.ple_key, sc.h_norm, sc.ple_val, rows, c, h, stream)?;
                    backend.qwen4_rmsnorm_1plus(sc.ple_gv_norm, sc.ple_gv, ple_w.norm_conv, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                }
                for &(lane_idx, _, ro, len_b) in &slices {
                    backend.qwen4_ple_conv_add(
                        ple_hyper.slice(ro * hc_h * 4, len_b * hc_h * 4),
                        lanes[lane_idx].ple.conv,
                        sc.ple_gv.slice(ro * hc_h * 4, len_b * hc_h * 4),
                        sc.ple_gv_norm.slice(ro * hc_h * 4, len_b * hc_h * 4),
                        ple_w.conv1d_w,
                        None,
                        hc_h,
                        len_b,
                        stream,
                    )?;
                }
                if use_bf16_hc {
                    backend.qwen4_rmsnorm_1plus(sc.h_norm, ple_hyper, lw.attn_hc.hc_norm, rows, c, h, true, cfg.rms_norm_eps, stream)?;
                    backend.qwen4_f32_to_bf16(sc.hyper, ple_hyper, rows * hc_h, stream)?;
                    h_norm_ready = true;
                    h_norm_fp8 = None;
                    ple_attn_f32_once = true;
                } else {
                    h_norm_ready = false;
                    h_norm_fp8 = None;
                }
            }
        }

        // ---- Sub-block 1: Attention HC + GDN / QSA ----
        let want_attn_fp8 = rows > 64;
        let mut x_attn_bf16 = false;
        let x_attn_fp8 = if deferred_mlp_inj {
            deferred_mlp_inj = false;
            let mlp_y_s32 = backend.qwen4_moe_w2_s32_atomic_enabled() || backend.qwen4_moe_w2_s32_l2hot_enabled();
            let mlp_y_bf16 = !mlp_y_s32 && backend.qwen4_moe_w2_bf16_atomic_enabled();
            let (ok, xf8) = run_hc_inject_and_pre_strip_bf16(
                backend, cfg, &lw.attn_hc, sc, rows, mlp_y_bf16, mlp_y_s32, want_attn_fp8, stream,
            )?;
            if ok {
                h_norm_is_invrms = backend.qwen4_w4a_invrms_hc_enabled();
                x_attn_bf16 = true;
                xf8
            } else {
                let use_ir = backend.qwen4_w4a_invrms_hc_enabled();
                let hnf = if use_ir {
                    if mlp_y_s32 { backend.qwen4_hc_inject_bf16_invrms_fp8_s32(sc.hyper, sc.block_out, sc.hc_inj, Some((sc.h_norm, lw.attn_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream)? }
                    else { backend.qwen4_hc_inject_bf16_invrms_fp8(sc.hyper, sc.block_out, mlp_y_bf16, sc.hc_inj, Some((sc.h_norm, lw.attn_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream)? }
                } else if mlp_y_s32 { backend.qwen4_hc_inject_bf16_norm_fp8_s32(sc.hyper, sc.block_out, sc.hc_inj, Some((sc.h_norm, lw.attn_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream)? }
                else { backend.qwen4_hc_inject_bf16_norm_fp8(sc.hyper, sc.block_out, mlp_y_bf16, sc.hc_inj, Some((sc.h_norm, lw.attn_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream)? };
                h_norm_is_invrms = use_ir && hnf.is_some();
                let (ok2, xf8_2) = run_hc_pre_w4a_bf16(backend, cfg, &lw.attn_hc, sc, rows, hnf, h_norm_is_invrms, false, true, want_attn_fp8, stream)?;
                if ok2 { x_attn_bf16 = true; xf8_2 } else { run_hc_pre_fp8(backend, cfg, &lw.attn_hc, sc, rows, !h_norm_is_invrms, hnf, want_attn_fp8, None, stream)?.1 }
            }
        } else if use_bf16_hc && !ple_attn_f32_once && h_norm_fp8.is_some() {
            let (ok, xf8) = run_hc_pre_w4a_bf16(backend, cfg, &lw.attn_hc, sc, rows, h_norm_fp8, h_norm_is_invrms, false, true, want_attn_fp8, stream)?;
            if ok { x_attn_bf16 = true; xf8 } else { run_hc_pre_fp8(backend, cfg, &lw.attn_hc, sc, rows, h_norm_ready && !h_norm_is_invrms, h_norm_fp8, want_attn_fp8, None, stream)?.1 }
        } else {
            run_hc_pre_fp8(backend, cfg, &lw.attn_hc, sc, rows, h_norm_ready && !h_norm_is_invrms, h_norm_fp8, want_attn_fp8, None, stream)?.1
        };

        if let Some(taps) = tap_layers {
            if tap_mode == DFlashTapMode::AttnMix {
                if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                    if x_attn_bf16 {
                        backend.qwen4_bf16_to_f32(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                    } else {
                        backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                    }
                }
            } else if tap_mode == DFlashTapMode::NextAttnMix && layer_idx > 0 {
                if let Some(slot) = taps.iter().position(|&id| id + 1 == layer_idx) {
                    if x_attn_bf16 {
                        backend.qwen4_bf16_to_f32(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                    } else {
                        backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                    }
                }
            }
        }

        let mut attn_block_out_bf16 = false;
        match &lw.attn {
            Qwen4AttnWeights::Gdn(g) => {
                let gi = gdn_idx;
                gdn_idx += 1;
                let conv_dim = cfg.gdn_conv_dim();
                let nk = cfg.linear_num_key_heads;
                let nv = cfg.linear_num_value_heads;
                let val_dim = nv * 128;
                let mut gdn_z_bf16 = false;
                let mut gdn_nv_done = false;
                if use_bf16_hc && (g.in_proj_qkv.is_nvfp4() || g.in_proj_z.is_nvfp4()) {
                    let mut nv_segs = Vec::with_capacity(2);
                    if g.in_proj_qkv.is_nvfp4() { nv_segs.push(g.in_proj_qkv.nvfp4_seg(sc.x_mixed, sc.gdn_qkv, false)); }
                    if g.in_proj_z.is_nvfp4() { nv_segs.push(g.in_proj_z.nvfp4_seg(sc.x_mixed, sc.gdn_z, false)); }
                    let nv_ok_ps = backend.nvfp4_dense_multi_rows(&nv_segs, rows, x_attn_bf16, stream)?;
                    debug_assert!(nv_ok_ps, "nvfp4_dense_multi_rows failed in packed_steps GDN rows={rows}");
                    let mut fp8_outs = Vec::with_capacity(3);
                    let mut k_fp8 = h;
                    if !g.in_proj_qkv.is_nvfp4() {
                        if let crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } = g.in_proj_qkv {
                            k_fp8 = k_cols; fp8_outs.push((sc.gdn_qkv, w, scales, n_rows, false));
                        }
                    }
                    if !g.in_proj_z.is_nvfp4() {
                        if let crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } = g.in_proj_z {
                            k_fp8 = k_cols; fp8_outs.push((sc.gdn_z, w, scales, n_rows, true));
                            gdn_z_bf16 = true;
                        }
                    }
                    if let Some((x8, xsc)) = x_attn_fp8 {
                        if let (
                            crate::weights::Qwen4LinearWeight::Fp8 { w: wa, scales: sa, n_rows: na, k_cols: ka },
                            crate::weights::Qwen4LinearWeight::Fp8 { w: wb, scales: sb, n_rows: nb, .. },
                        ) = (&g.in_proj_a, &g.in_proj_b) {
                            k_fp8 = *ka;
                            fp8_outs.push((sc.gdn_a, *wa, *sa, *na, false));
                            fp8_outs.push((sc.gdn_b, *wb, *sb, *nb, false));
                        }
                        if !fp8_outs.is_empty() {
                            let _ = backend.gemm_fp8_prequant_multi_rows_out_fmt(x8, xsc, &fp8_outs, rows, k_fp8, stream)?;
                        }
                    } else {
                        matmul_multi_rows_prequant(backend, &[(&g.in_proj_a, sc.x_mixed, sc.gdn_a), (&g.in_proj_b, sc.x_mixed, sc.gdn_b)], rows, sc.x_mixed, x_attn_fp8, stream)?;
                    }
                    gdn_nv_done = true;
                } else if use_bf16_hc {
                    if let (
                        Some((x8, xsc)),
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wqkv, scales: sqkv, n_rows: nqkv, k_cols: kqkv },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wz, scales: sz, n_rows: nz, .. },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wa, scales: sa, n_rows: na, .. },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wb, scales: sb, n_rows: nb, .. },
                    ) = (x_attn_fp8, &g.in_proj_qkv, &g.in_proj_z, &g.in_proj_a, &g.in_proj_b) {
                        gdn_z_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                            x8,
                            xsc,
                            &[
                                (sc.gdn_qkv, *wqkv, *sqkv, *nqkv, false),
                                (sc.gdn_z, *wz, *sz, *nz, true),
                                (sc.gdn_a, *wa, *sa, *na, false),
                                (sc.gdn_b, *wb, *sb, *nb, false),
                            ],
                            rows,
                            *kqkv,
                            stream,
                        )?;
                    }
                }
                if !gdn_z_bf16 && !gdn_nv_done {
                    matmul_multi_rows_prequant(
                        backend,
                        &[
                            (&g.in_proj_qkv, sc.x_mixed, sc.gdn_qkv),
                            (&g.in_proj_z, sc.x_mixed, sc.gdn_z),
                            (&g.in_proj_a, sc.x_mixed, sc.gdn_a),
                            (&g.in_proj_b, sc.x_mixed, sc.gdn_b),
                        ],
                        rows,
                        sc.x_mixed,
                        x_attn_fp8,
                        stream,
                    )?;
                }
                let all_ge32 = nk == 16 && nv == 32 && conv_dim == 8192 && slices.iter().all(|&(_, _, _, l)| l >= 32);
                let mut gdn_out_bf16 = false;
                if all_ge32 && use_bf16_hc {
                    gdn_out_bf16 = true;
                    for &(lane_idx, _, ro, len_b) in &slices {
                        let gs = &lanes[lane_idx].gdn[gi];
                        let x_sub = sc.gdn_qkv.slice(ro * conv_dim * 4, len_b * conv_dim * 4);
                        let a_sub = sc.gdn_a.slice(ro * nv * 4, len_b * nv * 4);
                        let b_sub = sc.gdn_b.slice(ro * nv * 4, len_b * nv * 4);
                        let o_sub = sc.gdn_out.slice(ro * val_dim * 2, len_b * val_dim * 2);
                        let ok = backend.qwen4_gdn_conv_fused_bf16_v64_short(
                            o_sub, gs.ssm, gs.ssm, gs.conv, x_sub, g.conv1d_w, a_sub, b_sub, g.a_log, g.dt_bias, len_b, stream,
                        )?;
                        if !ok {
                            gdn_out_bf16 = false;
                            break;
                        }
                        // Update conv state [3, 8192] FP32 from last 3 raw rows (100% race-free!).
                        backend.vec_copy(
                            gs.conv,
                            x_sub.slice((len_b - 3) * conv_dim * 4, 3 * conv_dim * 4),
                            3 * conv_dim,
                            stream,
                        )?;
                    }
                }
                if !gdn_out_bf16 {
                    backend.qwen4_gdn_gate(
                        sc.gdn_beta, sc.gdn_g, sc.gdn_a, sc.gdn_b, g.a_log, g.dt_bias, nv, rows, stream,
                    )?;
                    let use_qkv_out = sc.qsa_qg.size_bytes >= rows * conv_dim * 4;
                    let qkv_out_base = if use_qkv_out { sc.qsa_qg } else { sc.gdn_qkv };
                    for &(lane_idx, _, ro, len_b) in &slices {
                        let gs = &lanes[lane_idx].gdn[gi];
                        let x_sub = sc.gdn_qkv.slice(ro * conv_dim * 4, len_b * conv_dim * 4);
                        let qkv_sub = qkv_out_base.slice(ro * conv_dim * 4, len_b * conv_dim * 4);
                        let b_sub = sc.gdn_beta.slice(ro * nv * 4, len_b * nv * 4);
                        let g_sub = sc.gdn_g.slice(ro * nv * 4, len_b * nv * 4);
                        let o_sub = sc.gdn_out.slice(ro * val_dim * 4, len_b * val_dim * 4);
                        backend.qwen4_gdn_conv1d_silu(qkv_sub, gs.conv, x_sub, g.conv1d_w, None, conv_dim, len_b, stream)?;
                        backend.qwen4_gdn_recurrent(o_sub, gs.ssm, gs.ssm, qkv_sub, b_sub, g_sub, nk, nv, len_b, stream)?;
                    }
                }
                let mut gdn_out_nv_done_ps = false;
                if g.out_proj.is_nvfp4() && (use_bf16_hc || gdn_out_bf16 || gdn_z_bf16) && nv == 32 {
                    let seg = g.out_proj.nvfp4_seg(sc.gdn_out, sc.block_out, use_bf16_hc);
                    if backend.qwen4_gdn_rmsnorm_gated_nvfp4(
                        seg, sc.gdn_out, gdn_out_bf16, sc.gdn_z, gdn_z_bf16,
                        g.norm_w, rows, cfg.rms_norm_eps, cfg.gdn_use_silu_gate, stream,
                    )? {
                        attn_block_out_bf16 = use_bf16_hc;
                        gdn_out_nv_done_ps = true;
                    }
                }
                let mut gdn_out_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)> = None;
                if g.out_proj.is_fp8() && use_bf16_hc && nv == 32 {
                    gdn_out_fp8 = backend.qwen4_gdn_rmsnorm_gated_fp8(
                        sc.gdn_out, gdn_out_bf16, sc.gdn_z, gdn_z_bf16, g.norm_w, rows, cfg.rms_norm_eps, cfg.gdn_use_silu_gate, stream,
                    )?;
                }
                if !gdn_out_nv_done_ps && gdn_out_fp8.is_none() {
                    backend.qwen4_rmsnorm_gated(
                        sc.gdn_out, sc.gdn_out, sc.gdn_z, g.norm_w, nv, rows, cfg.rms_norm_eps, cfg.gdn_use_silu_gate, stream,
                    )?;
                }
                let mut out_proj_ok = gdn_out_nv_done_ps;
                if !out_proj_ok {
                    if let (
                        Some((x8, xsc)),
                        crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols },
                    ) = (gdn_out_fp8, &g.out_proj) {
                        out_proj_ok = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                            x8, xsc, &[(sc.block_out, *w, *scales, *n_rows, use_bf16_hc)], rows, *k_cols, stream,
                        )?;
                        if out_proj_ok { attn_block_out_bf16 = use_bf16_hc; }
                    }
                }
                if !out_proj_ok {
                    g.out_proj.matmul_rows(backend, sc.block_out, sc.gdn_out, rows, stream)?;
                }
            }
            Qwen4AttnWeights::Qsa(q) => {
                let qi = qsa_idx;
                qsa_idx += 1;
                let kc = kv_pool.k_cache[qi];
                let vc = kv_pool.v_cache[qi];
                let mut qkv_bf16 = false;
                if use_bf16_hc && !kv_pool.bf16_mode {
                    if let (
                        Some((x8, xsc)),
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wq, scales: sq, n_rows: nq, k_cols: kq },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wk, scales: sk, n_rows: nk, .. },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wv, scales: sv, n_rows: nv, .. },
                        crate::weights::Qwen4LinearWeight::Fp8 { w: wi, scales: si, n_rows: ni, .. },
                    ) = (x_attn_fp8, &q.q_proj, &q.k_proj, &q.v_proj, &q.index_qk_proj) {
                        qkv_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                            x8, xsc,
                            &[
                                (sc.qsa_qg, *wq, *sq, *nq, true),
                                (sc.qsa_k, *wk, *sk, *nk, true),
                                (sc.qsa_v, *wv, *sv, *nv, true),
                                (sc.qsa_idx_qk, *wi, *si, *ni, false),
                            ],
                            rows, *kq, stream,
                        )?;
                    }
                }
                if !qkv_bf16 {
                    matmul_multi_rows_prequant(
                        backend,
                        &[
                            (&q.q_proj, sc.x_mixed, sc.qsa_qg),
                            (&q.k_proj, sc.x_mixed, sc.qsa_k),
                            (&q.v_proj, sc.x_mixed, sc.qsa_v),
                            (&q.index_qk_proj, sc.x_mixed, sc.qsa_idx_qk),
                        ],
                        rows, sc.x_mixed, x_attn_fp8, stream,
                    )?;
                }
                let q_dim = q.o_proj.k_cols();
                let qg_eb = if qkv_bf16 { 2 } else { 4 };
                let qg_stride = q.q_proj.dims().0 * qg_eb;
                let k_stride = q.k_proj.dims().0 * qg_eb;
                let v_stride = q.v_proj.dims().0 * qg_eb;
                let idx_stride = q.index_qk_proj.dims().0 * 4;
                let budget_groups = cfg.budget_groups();

                for &(lane_idx, pos0_b, ro, len_b) in &slices {
                    let qs = &lanes[lane_idx].qsa[qi];
                    let pt = lanes[lane_idx].page_table_gpu;
                    let rd = lanes[lane_idx].rope_delta;
                    let q_sub = sc.qsa_q.slice(ro * q_dim * 4, len_b * q_dim * 4);
                    let g_sub = sc.qsa_gate.slice(ro * q_dim * 4, len_b * q_dim * 4);
                    let qg_sub = sc.qsa_qg.slice(ro * qg_stride, len_b * qg_stride);
                    let k_sub = sc.qsa_k.slice(ro * k_stride, len_b * k_stride);
                    let v_sub = sc.qsa_v.slice(ro * v_stride, len_b * v_stride);
                    let idx_sub = sc.qsa_idx_qk.slice(ro * idx_stride, len_b * idx_stride);
                    let o_sub = sc.qsa_out.slice(ro * q_dim * 4, len_b * q_dim * 4);
                    if kv_pool.bf16_mode {
                        backend.qwen4_qsa_prep_bf16(
                            q_sub, g_sub, kc, vc, qg_sub, k_sub, v_sub,
                            q.q_norm, q.k_norm, pt, cfg.num_attention_heads, cfg.num_key_value_heads,
                            pos0_b, len_b, cfg.rope_theta, cfg.rms_norm_eps, None, rd, stream,
                        )?;
                    } else if qkv_bf16 {
                        backend.qwen4_qsa_prep_iobf16(
                            q_sub, g_sub, kc, kv_pool.k_scales[qi], vc, kv_pool.v_scales[qi],
                            qg_sub, k_sub, v_sub, q.q_norm, q.k_norm, pt,
                            cfg.num_attention_heads, cfg.num_key_value_heads,
                            pos0_b, len_b, cfg.rope_theta, cfg.rms_norm_eps, None, rd, stream,
                        )?;
                    } else {
                        backend.qwen4_qsa_prep(
                            q_sub, g_sub, kc, kv_pool.k_scales[qi], vc, kv_pool.v_scales[qi],
                            qg_sub, k_sub, v_sub, q.q_norm, q.k_norm, pt,
                            cfg.num_attention_heads, cfg.num_key_value_heads,
                            pos0_b, len_b, cfg.rope_theta, cfg.rms_norm_eps, None, rd, stream,
                        )?;
                    }
                    backend.qwen4_qsa_indexer(
                        sc.qsa_iq, sc.qsa_scores, sc.qsa_topk, qs.ik_comp, qs.ik_tail,
                        idx_sub, q.index_q_ln, q.index_k_ln,
                        pos0_b, len_b, sc.max_groups, budget_groups,
                        cfg.rope_theta, cfg.rms_norm_eps, None, rd, stream,
                    )?;
                    let max_complete_groups = (pos0_b + len_b) / cfg.indexer_compress_ratio;
                    let topk_opt = if max_complete_groups > budget_groups { Some(sc.qsa_topk) } else { None };
                    let num_splits = if len_b <= 32 && pos0_b + len_b >= 64 { ((pos0_b + len_b) / 32).clamp(2, sc.max_splits) } else { 1 };
                    if kv_pool.bf16_mode {
                        backend.qwen4_qsa_attn_bf16(
                            o_sub, sc.qsa_part_o, sc.qsa_part_m, sc.qsa_part_l,
                            q_sub, g_sub, kc, vc, pt, topk_opt,
                            cfg.num_attention_heads, cfg.num_key_value_heads,
                            pos0_b, len_b, budget_groups, num_splits, stream,
                        )?;
                    } else {
                        backend.qwen4_qsa_attn(
                            o_sub, sc.qsa_part_o, sc.qsa_part_m, sc.qsa_part_l,
                            q_sub, g_sub, kc, kv_pool.k_scales[qi], vc, kv_pool.v_scales[qi],
                            pt, topk_opt, cfg.num_attention_heads, cfg.num_key_value_heads,
                            pos0_b, len_b, budget_groups, num_splits, stream,
                        )?;
                    }
                }
                let mut o_bf16_ok = false;
                if use_bf16_hc {
                    if let crate::weights::Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } = q.o_proj {
                        o_bf16_ok = backend.gemm_fp8_multi_rows_out_fmt(
                            sc.qsa_out, &[(sc.block_out, w, scales, n_rows, true)], rows, k_cols, stream,
                        )?;
                        if o_bf16_ok { attn_block_out_bf16 = true; }
                    }
                }
                if !o_bf16_ok {
                    q.o_proj.matmul_rows(backend, sc.block_out, sc.qsa_out, rows, stream)?;
                }
            }
        }

        // ---- Attention inject + MLP HC pre ----
        let want_mlp_fp8 = rows > 64;
        let mut did_attn_strip = false;
        let mut x_mlp_strip_fp8: Option<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf)> = None;
        if use_bf16_hc && rows > 512 && hc_l2_strip_enabled() {
            let (ok, xf8) = run_hc_inject_and_pre_strip_bf16(
                backend, cfg, &lw.mlp_hc, sc, rows, attn_block_out_bf16, false, want_mlp_fp8, stream,
            )?;
            if ok {
                did_attn_strip = true;
                x_mlp_strip_fp8 = xf8;
                h_norm_is_invrms = backend.qwen4_w4a_invrms_hc_enabled();
            }
        }
        let mut x_mlp_bf16 = false;
        let x_mlp_fp8 = if did_attn_strip {
            x_mlp_bf16 = true;
            x_mlp_strip_fp8
        } else {
            let use_ir = use_bf16_hc && backend.qwen4_w4a_invrms_hc_enabled();
            h_norm_fp8 = if use_ir {
                backend.qwen4_hc_inject_bf16_invrms_fp8(
                    sc.hyper, sc.block_out, attn_block_out_bf16, sc.hc_inj,
                    Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream,
                )?
            } else if use_bf16_hc {
                backend.qwen4_hc_inject_bf16_norm_fp8(
                    sc.hyper, sc.block_out, attn_block_out_bf16, sc.hc_inj,
                    Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)), rows, true, stream,
                )?
            } else {
                backend.qwen4_hc_inject_fp8_norm(
                    sc.hyper, sc.block_out, sc.hc_inj,
                    Some((sc.h_norm, lw.mlp_hc.hc_norm, cfg.rms_norm_eps)), None,
                    rows, c, h, rows > 64, stream,
                )?
            };
            h_norm_is_invrms = use_ir && h_norm_fp8.is_some();
            if use_bf16_hc && h_norm_fp8.is_some() {
                let (ok, xf8) = run_hc_pre_w4a_bf16(backend, cfg, &lw.mlp_hc, sc, rows, h_norm_fp8, h_norm_is_invrms, false, true, want_mlp_fp8, stream)?;
                if ok { x_mlp_bf16 = true; xf8 } else { run_hc_pre_fp8(backend, cfg, &lw.mlp_hc, sc, rows, !h_norm_is_invrms, h_norm_fp8, want_mlp_fp8, None, stream)?.1 }
            } else {
                run_hc_pre_fp8(backend, cfg, &lw.mlp_hc, sc, rows, !h_norm_is_invrms, h_norm_fp8, want_mlp_fp8, None, stream)?.1
            }
        };

        if let Some(taps) = tap_layers {
            if tap_mode == DFlashTapMode::MlpMix {
                if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                    if x_mlp_bf16 {
                        backend.qwen4_bf16_to_f32(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                    } else {
                        backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                    }
                }
            }
        }

        // ---- Shared Expert + Router + Sparse MoE (100% shared across total_rows!) ----
        let mut shared_gu_bf16 = false;
        let mut sh_nv_done_ps = false;
        if use_bf16_hc && x_mlp_bf16 && lw.shared_gate_proj.is_nvfp4() && lw.shared_up_proj.is_nvfp4() {
            let sh_y_bf16 = true;
            let segs = [
                lw.shared_gate_proj.nvfp4_seg(sc.x_mixed, sc.shared_g, sh_y_bf16),
                lw.shared_up_proj.nvfp4_seg(sc.x_mixed, sc.shared_u, sh_y_bf16),
            ];
            let nv_sh_ok_ps = backend.nvfp4_dense_multi_rows(&segs, rows, x_mlp_bf16, stream)?;
            debug_assert!(nv_sh_ok_ps, "nvfp4_dense_multi_rows failed in packed_steps shared rows={rows}");
            if let (
                Some((x8, xsc)),
                crate::weights::Qwen4LinearWeight::Fp8 { w: wsg, scales: ssg, n_rows: nsg, k_cols: ksg },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wr, scales: sr, n_rows: nr, .. },
            ) = (x_mlp_fp8, &lw.shared_expert_gate, &lw.router_w) {
                let _ = backend.gemm_fp8_prequant_multi_rows_out_fmt(x8, xsc, &[(sc.shared_gate, *wsg, *ssg, *nsg, false), (sc.router_logits, *wr, *sr, *nr, false)], rows, *ksg, stream)?;
            } else {
                matmul_multi_rows_prequant(backend, &[(&lw.shared_expert_gate, sc.x_mixed, sc.shared_gate), (&lw.router_w, sc.x_mixed, sc.router_logits)], rows, sc.x_mixed, x_mlp_fp8, stream)?;
            }
            shared_gu_bf16 = sh_y_bf16;
            sh_nv_done_ps = true;
        }
        if !shared_gu_bf16 && use_bf16_hc && x_mlp_bf16 {
            if let (
                Some((x8, xsc)),
                crate::weights::Qwen4LinearWeight::Fp8 { w: wg, scales: sg, n_rows: ng, k_cols: kg },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wu, scales: su, n_rows: nu, .. },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wsg, scales: ssg, n_rows: nsg, .. },
                crate::weights::Qwen4LinearWeight::Fp8 { w: wr, scales: sr, n_rows: nr, .. },
            ) = (x_mlp_fp8, &lw.shared_gate_proj, &lw.shared_up_proj, &lw.shared_expert_gate, &lw.router_w) {
                if rows >= 256 && backend.qwen4_shared_gate_fp8_rows(sc.shared_gate, x8, xsc, *wsg, *ssg, rows, *kg, stream)? {
                    shared_gu_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        x8, xsc,
                        &[
                            (sc.shared_g, *wg, *sg, *ng, true),
                            (sc.shared_u, *wu, *su, *nu, true),
                            (sc.router_logits, *wr, *sr, *nr, false),
                        ],
                        rows, *kg, stream,
                    )?;
                } else {
                    shared_gu_bf16 = backend.gemm_fp8_prequant_multi_rows_out_fmt(
                        x8, xsc,
                        &[
                            (sc.shared_g, *wg, *sg, *ng, true),
                            (sc.shared_u, *wu, *su, *nu, true),
                            (sc.shared_gate, *wsg, *ssg, *nsg, false),
                            (sc.router_logits, *wr, *sr, *nr, false),
                        ],
                        rows, *kg, stream,
                    )?;
                }
            }
        }
        if !shared_gu_bf16 && !sh_nv_done_ps {
            matmul_multi_rows_prequant(
                backend,
                &[
                    (&lw.shared_gate_proj, sc.x_mixed, sc.shared_g),
                    (&lw.shared_up_proj, sc.x_mixed, sc.shared_u),
                    (&lw.shared_expert_gate, sc.x_mixed, sc.shared_gate),
                    (&lw.router_w, sc.x_mixed, sc.router_logits),
                ],
                rows, sc.x_mixed, x_mlp_fp8, stream,
            )?;
        }
        backend.qwen4_router_softmax_topk8(
            sc.route, sc.router_logits, cfg.num_experts, rows, 16, cfg.norm_topk_prob, stream,
        )?;
        let st_gpu = pager.layer_slot_table(layer_idx);
        let expert_dtype = pager.expert_dtype;
        let mut fused_moe_atomic = false;
        if use_bf16_hc && x_mlp_bf16 && shared_gu_bf16 && pager.all_resident {
            let mut sh_init_ok = false;
            let use_l2hot_sh = backend.qwen4_moe_w2_s32_l2hot_enabled()
                && matches!(expert_dtype, smalltide_core::DType::NVFP4)
                && h == 2048
                && cfg.moe_intermediate_size == 512;
            let init_bo = |b: &B| -> Result<()> {
                if use_l2hot_sh {
                    Ok(())
                } else if b.qwen4_moe_w2_s32_atomic_enabled() {
                    b.qwen4_shared_gate_scale_bf16_to_s32(sc.block_out, sc.shared_out, sc.shared_gate, rows, h, stream)
                } else if b.qwen4_moe_w2_bf16_atomic_enabled() {
                    b.qwen4_shared_gate_scale_bf16(sc.block_out, sc.shared_out, sc.shared_gate, rows, h, stream)
                } else {
                    b.qwen4_shared_gate_scale_bf16_to_f32(sc.block_out, sc.shared_out, sc.shared_gate, rows, h, stream)
                }
            };
            if let (
                Some((sg8, sgsc)),
                crate::weights::Qwen4LinearWeight::Fp8 { w: wsd, scales: ssd, n_rows: nsd, k_cols: ksd },
            ) = (backend.qwen4_swiglu_bf16_to_fp8_rows(sc.shared_g, sc.shared_u, rows, stream)?, &lw.shared_down_proj) {
                if backend.gemm_fp8_prequant_multi_rows_out_fmt(
                    sg8, sgsc, &[(sc.shared_out, *wsd, *ssd, *nsd, true)], rows, *ksd, stream,
                )? {
                    init_bo(backend)?;
                    sh_init_ok = true;
                }
            }
            if !sh_init_ok && lw.shared_down_proj.is_nvfp4() {
                let seg = lw.shared_down_proj.nvfp4_seg(sc.shared_g, sc.shared_out, true);
                if backend.nvfp4_dense_swiglu_bf16_rows(seg, sc.shared_g, sc.shared_u, rows, stream)? {
                    init_bo(backend)?;
                    sh_init_ok = true;
                }
            }
            if sh_init_ok {
                let item_pairs = backend.qwen4_moe_item_pairs_atomic();
                let pairs_off = 65536usize;
                let max_work = (cfg.num_experts + (rows * 8) / item_pairs).min(pairs_off / 16);
                backend.qwen4_moe_group_prefill_256(
                    sc.moe_desc, sc.route, st_gpu, rows, item_pairs, pairs_off, max_work, stream,
                )?;
                let gp = GroupedMoeParams {
                    rows, n_work: max_work, hidden_size: h,
                    intermediate_size: cfg.moe_intermediate_size,
                    expert_stride_bytes: pager.slab_bytes,
                    pairs_offset_bytes: pairs_off,
                    weight_dtype: expert_dtype,
                };
                fused_moe_atomic = if use_l2hot_sh {
                    backend.qwen4_moe_grouped_nvf4_atomic_l2hot(
                        sc.moe_mid, sc.block_out, sc.x_mixed, sc.route, pager.expert_pool, sc.moe_desc,
                        sc.shared_out, sc.shared_gate, gp, false, stream,
                    )?
                } else {
                    backend.qwen4_moe_grouped_nvf4_atomic(
                        sc.moe_mid, sc.block_out, sc.x_mixed, sc.route, pager.expert_pool, sc.moe_desc, gp, stream,
                    )?
                };
            }
        }
        if !fused_moe_atomic {
            lw.shared_down_proj.matmul_swiglu_rows(backend, sc.shared_out, sc.shared_g, sc.shared_u, rows, stream)?;
            if pager.all_resident {
                let item_pairs = backend.moe_grouped_item_pairs(expert_dtype).unwrap_or(64);
                let pairs_off = 65536usize;
                let max_work = (cfg.num_experts + (rows * 8) / item_pairs).min(pairs_off / 16);
                backend.qwen4_moe_group_prefill_256(
                    sc.moe_desc, sc.route, st_gpu, rows, item_pairs, pairs_off, max_work, stream,
                )?;
                let gp = GroupedMoeParams {
                    rows, n_work: max_work, hidden_size: h,
                    intermediate_size: cfg.moe_intermediate_size,
                    expert_stride_bytes: pager.slab_bytes,
                    pairs_offset_bytes: pairs_off,
                    weight_dtype: expert_dtype,
                };
                backend.moe_grouped(
                    sc.block_out, sc.moe_mid, sc.moe_tmp, sc.x_mixed, sc.route,
                    pager.expert_pool, sc.moe_desc, gp, true, stream,
                )?;
            } else {
                let mut r_host = vec![0u32; rows * 16];
                backend.memcpy_d2h_sync(
                    unsafe { std::slice::from_raw_parts_mut(r_host.as_mut_ptr() as *mut u8, rows * 64) },
                    sc.route, 0, stream,
                )?;
                let slab_bytes = pager.slab_bytes;
                let expert_pool = pager.expert_pool;
                pager.run_prefill_moe_grouped(
                    layer_idx, &r_host, sc.route, rows, sc.moe_desc, sc.pinned_desc, stream,
                    |n_work, pairs_off| {
                        let gp = GroupedMoeParams {
                            rows, n_work, hidden_size: h,
                            intermediate_size: cfg.moe_intermediate_size,
                            expert_stride_bytes: slab_bytes,
                            pairs_offset_bytes: pairs_off,
                            weight_dtype: expert_dtype,
                        };
                        backend.moe_grouped(
                            sc.block_out, sc.moe_mid, sc.moe_tmp, sc.x_mixed, sc.route,
                            expert_pool, sc.moe_desc, gp, false, stream,
                        )
                    },
                )?;
                backend.moe_reduce_rows(sc.block_out, sc.moe_tmp, h, rows, stream)?;
            }
        }
        pager.stats.vram_hits += (rows * 8) as u64;

        let shared_add = if fused_moe_atomic { None } else { Some((sc.shared_out, sc.shared_gate)) };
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
        let want_next_fp8 = rows > 64 && next_norm.is_some();
        h_norm_fp8 = None;
        if fused_moe_atomic {
            let is_tap_layer = tap_layers.map_or(false, |t| t.contains(&layer_idx));
            let can_defer = use_bf16_hc && rows > 512 && next_norm.is_some()
                && layer_idx + 1 < cfg.num_hidden_layers && !is_tap_layer && hc_l2_strip_enabled();
            if can_defer {
                deferred_mlp_inj = true;
                h_norm_is_invrms = false;
            } else {
                let use_ir = next_norm.is_some() && backend.qwen4_w4a_invrms_hc_enabled();
                let mlp_y_s32 = backend.qwen4_moe_w2_s32_atomic_enabled() || backend.qwen4_moe_w2_s32_l2hot_enabled();
                let mlp_y_bf16 = !mlp_y_s32 && backend.qwen4_moe_w2_bf16_atomic_enabled();
                h_norm_fp8 = if use_ir {
                    if mlp_y_s32 { backend.qwen4_hc_inject_bf16_invrms_fp8_s32(sc.hyper, sc.block_out, sc.hc_inj, next_norm, rows, want_next_fp8, stream)? }
                    else { backend.qwen4_hc_inject_bf16_invrms_fp8(sc.hyper, sc.block_out, mlp_y_bf16, sc.hc_inj, next_norm, rows, want_next_fp8, stream)? }
                } else if mlp_y_s32 { backend.qwen4_hc_inject_bf16_norm_fp8_s32(sc.hyper, sc.block_out, sc.hc_inj, next_norm, rows, want_next_fp8, stream)? }
                else { backend.qwen4_hc_inject_bf16_norm_fp8(sc.hyper, sc.block_out, mlp_y_bf16, sc.hc_inj, next_norm, rows, want_next_fp8, stream)? };
                h_norm_is_invrms = use_ir && next_norm.is_some();
            }
        } else {
            h_norm_fp8 = backend.qwen4_hc_inject_fp8_norm(
                sc.hyper, sc.block_out, sc.hc_inj, next_norm, shared_add, rows, c, h, want_next_fp8, stream,
            )?;
        }
        h_norm_ready = next_norm.is_some();

        if let Some(taps) = tap_layers {
            if let Some(slot) = taps.iter().position(|&id| id == layer_idx) {
                if tap_mode == DFlashTapMode::FinalMixer {
                    let _ = run_hc_pre(backend, cfg, &weights.final_hc_mixer, sc, rows, false, None, stream)?;
                    backend.vec_copy(sc.dflash_taps[slot], sc.x_mixed, rows * h, stream)?;
                    h_norm_ready = false;
                    h_norm_fp8 = None;
                } else if tap_mode == DFlashTapMode::MlpOut {
                    if fused_moe_atomic && backend.qwen4_moe_w2_s32_atomic_enabled() {
                        backend.qwen4_s32_to_f32(sc.dflash_taps[slot], sc.block_out, rows * h, stream)?;
                    } else if fused_moe_atomic && backend.qwen4_moe_w2_bf16_atomic_enabled() {
                        backend.qwen4_bf16_to_f32(sc.dflash_taps[slot], sc.block_out, rows * h, stream)?;
                    } else {
                        backend.vec_copy(sc.dflash_taps[slot], sc.block_out, rows * h, stream)?;
                    }
                }
            }
        }
    }

    // ---- Final HC mixer across total_rows -> gather B final-token rows -> 1 B-row lm_head ----
    let mut final_done = false;
    if use_bf16_hc && h_norm_fp8.is_some() {
        final_done = run_hc_pre_w4a_bf16(backend, cfg, &weights.final_hc_mixer, sc, rows, h_norm_fp8, h_norm_is_invrms, false, false, false, stream)?.0;
    }
    if !final_done {
        let _ = run_hc_pre_fp8(backend, cfg, &weights.final_hc_mixer, sc, rows, h_norm_ready, h_norm_fp8, false, None, stream)?;
    }
    let mut gather_copies: Vec<(smalltide_core::DeviceBuf, smalltide_core::DeviceBuf, usize)> = Vec::with_capacity(bs);
    for (b, &(_, _, ro, len_b)) in slices.iter().enumerate() {
        let src_row = ro + len_b - 1;
        gather_copies.push((
            sc.hc_up.slice(b * h * 4, h * 4),
            sc.x_mixed.slice(src_row * h * 4, h * 4),
            h,
        ));
    }
    backend.vec_copy_batch(&gather_copies, stream)?;
    if compute_logits {
        weights.lm_head.matmul_rows(backend, sc.logits, sc.hc_up, bs, stream)?;
    }

    for &(lane_idx, pos0_b, _, len_b) in &slices {
        lanes[lane_idx].pos = pos0_b + len_b;
    }
    Ok(slices)
}
