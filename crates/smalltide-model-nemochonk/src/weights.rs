//! Dense weight loader for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`).
//!
//! Optimized for 32 GB GPUs as well as 96–128 GB workstations:
//! - `tok_embeddings.weight [262144, 3072]` (`BF16`, `1.50 GiB`) stays in **Host RAM (`0` VRAM!)**.
//! - Pixtral Vision (`vision_encoder.*`, `3.11 GiB`) stays on disk until vision is invoked (`0` idle VRAM!).
//! - Large 2D projections (`wq, wk, wv, wo, wo_gate, wq_b, ffn.{w1,w2}, shared_experts.{w1,w2},
//!   routed_expert_{down,up}_proj, mtp_linear, output.weight`) load as either:
//!   - [`DensePrecision::Fp8`] (`~4.02 GiB` VRAM total — leaves `~26 GiB` VRAM for experts on 32 GB cards
//!     and enables fused `qwen4_lmhead_argmax`!), or
//!   - [`DensePrecision::Bf16`] (`~7.96 GiB` VRAM total — exact native BF16 reference precision).
//! - Small high-sensitivity control projections (`w_decay`, `w_beta`, `gate`, `router_biases`,
//!   `indexer.wk`, `indexer.weights_proj`), conv1d kernels, and 1D norms stay in exact **FP32**.

use crate::config::{
    NemoChonkBlockSpec, NemoChonkConfig, NemoChonkDsaSharing, NemoChonkFfnKind, NemoChonkMixerKind,
};
use crate::packer::ShardedSafetensors;
use smalltide_core::backend::GemvSegment;
use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream};
use smalltide_io::quant::{bf16_to_f32, f32_to_fp8_e4m3fn, FP8_E4M3FN_MAX};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensePrecision {
    /// Per-row FP8 E4M3FN (~4.02 GiB VRAM total — recommended for 32 GB cards & max throughput).
    Fp8,
    /// Native BF16 (~7.96 GiB VRAM total — exact reference precision).
    Bf16,
}

/// Linear weight stored in GPU VRAM (FP8 E4M3FN + f32 row scales, native BF16, or exact F32).
pub enum NemoChonkLinearWeight {
    Fp8 {
        w: DeviceBuf,
        scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    /// Neuron-major (transposed `[k_cols, n_rows]`) FP8 E4M3FN with per-output-row `scales[n_rows]`.
    /// Zero extra VRAM vs `Fp8`; enables active-neuron zero-skipping on decode (`rows <= 8`) and
    /// coalesced `W_T` Tensor Core GEMM on prefill (`rows > 8`).
    Fp8Nm {
        w: DeviceBuf,
        scales: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    Bf16 {
        w: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
    F32 {
        w: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
}

impl NemoChonkLinearWeight {
    #[inline]
    pub fn is_neuron_major(&self) -> bool {
        matches!(*self, Self::Fp8Nm { .. })
    }

    #[inline]
    pub fn dims(&self) -> (usize, usize) {
        match *self {
            Self::Fp8 { n_rows, k_cols, .. }
            | Self::Fp8Nm { n_rows, k_cols, .. }
            | Self::Bf16 { n_rows, k_cols, .. }
            | Self::F32 { n_rows, k_cols, .. } => (n_rows, k_cols),
        }
    }

    #[inline]
    pub fn n_rows(&self) -> usize {
        self.dims().0
    }

    #[inline]
    pub fn k_cols(&self) -> usize {
        self.dims().1
    }

    #[inline]
    pub fn vram_bytes(&self) -> usize {
        match *self {
            Self::Fp8 { n_rows, k_cols, .. } | Self::Fp8Nm { n_rows, k_cols, .. } => {
                n_rows * k_cols + n_rows * 4
            }
            Self::Bf16 { n_rows, k_cols, .. } => n_rows * k_cols * 2,
            Self::F32 { n_rows, k_cols, .. } => n_rows * k_cols * 4,
        }
    }

    #[inline]
    pub fn seg(&self, x: DeviceBuf, y: DeviceBuf) -> GemvSegment {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => GemvSegment {
                w,
                row_scales: Some(scales),
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            },
            Self::Fp8Nm { .. } => {
                panic!("Fp8Nm (neuron-major) cannot be packed into row-major GemvSegment; use matmul_rows_sparse / matmul_rows")
            }
            Self::Bf16 { w, n_rows, k_cols } => GemvSegment {
                w,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: true,
            },
            Self::F32 { w, n_rows, k_cols } => GemvSegment {
                w,
                row_scales: None,
                x,
                y,
                n_rows,
                k_cols,
                is_bf16: false,
            },
        }
    }

    /// Zero-copy view of the first `n_sub` output rows (clamped to `n_rows`). The view aliases this
    /// weight's VRAM and must never be freed on its own.
    pub fn slice_first_rows(&self, n_sub: usize) -> Self {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => {
                let n = n_sub.min(n_rows);
                Self::Fp8 {
                    w: w.slice(0, n * k_cols),
                    scales: scales.slice(0, n * 4),
                    n_rows: n,
                    k_cols,
                }
            }
            Self::Fp8Nm { .. } => {
                panic!("slice_first_rows is not supported on Fp8Nm")
            }
            Self::Bf16 { w, n_rows, k_cols } => {
                let n = n_sub.min(n_rows);
                Self::Bf16 {
                    w: w.slice(0, n * k_cols * 2),
                    n_rows: n,
                    k_cols,
                }
            }
            Self::F32 { w, n_rows, k_cols } => {
                let n = n_sub.min(n_rows);
                Self::F32 {
                    w: w.slice(0, n * k_cols * 4),
                    n_rows: n,
                    k_cols,
                }
            }
        }
    }

    pub fn matmul_rows<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => {
                if rows == 1 {
                    backend.gemv_fp8(y, x, w, scales, n_rows, k_cols, stream)
                } else if rows <= 8 {
                    backend.gemm_fp8_rows_decode(y, x, w, scales, rows, n_rows, k_cols, stream)
                } else {
                    backend.gemm_fp8_rows(y, x, w, scales, rows, n_rows, k_cols, stream)
                }
            }
            Self::Fp8Nm { w, scales, n_rows, k_cols } => {
                backend.gemm_fp8_nt_rows(y, x, w, scales, rows, n_rows, k_cols, stream)
            }
            Self::Bf16 { w, n_rows, k_cols } => {
                if rows == 1 {
                    backend.gemv_bf16(y, x, w, n_rows, k_cols, stream)
                } else {
                    backend.gemm_bf16_rows(y, x, w, rows, n_rows, k_cols, stream)
                }
            }
            Self::F32 { w, n_rows, k_cols } => {
                if rows == 1 {
                    backend.gemv_f32(y, x, w, n_rows, k_cols, stream)
                } else {
                    backend.gemm_f32_rows(y, x, w, rows, n_rows, k_cols, stream)
                }
            }
        }
    }

    /// Fused `matmul_rows` + `nemochonk_clamped_relu2(clamp_scale)` (uses fused FP8 decode epilogue for `2 <= rows <= 8`).
    pub fn matmul_rows_clamped_relu2<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } if (2..=8).contains(&rows) => {
                backend.gemm_fp8_rows_decode_relu2(
                    y, x, w, scales, rows, n_rows, k_cols, clamp_scale, stream,
                )
            }
            _ => {
                self.matmul_rows(backend, y, x, rows, stream)?;
                backend.nemochonk_clamped_relu2(y, y, rows * self.n_rows(), clamp_scale, stream)
            }
        }
    }

    /// Fused `matmul_rows` + `clamped_relu2` + pre-built active-neuron index for downstream `Fp8Nm` W2.
    #[allow(clippy::too_many_arguments)]
    pub fn matmul_rows_clamped_relu2_idx<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        nz_meta: DeviceBuf,
        next_nz_meta: Option<DeviceBuf>,
        zero_y: Option<DeviceBuf>,
        zero_n: usize,
        rows: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } if (1..=8).contains(&rows) => {
                backend.gemm_fp8_rows_decode_relu2_idx(
                    y, x, w, scales, nz_meta, next_nz_meta, zero_y, zero_n, rows, n_rows, k_cols, clamp_scale, stream,
                )
            }
            _ => self.matmul_rows_clamped_relu2(backend, y, x, rows, clamp_scale, stream),
        }
    }

    /// Sparse neuron-major W2 decode (`1 <= rows <= 8`, skipping zero neurons via `nz_meta`);
    /// falls back cleanly to dense `matmul_rows` for prefill (`rows > 8`) or non-`Fp8Nm` weights.
    pub fn matmul_rows_sparse<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        nz_meta: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8Nm { w, scales, n_rows, k_cols } if (1..=8).contains(&rows) => {
                backend.gemm_fp8_w2_sparse(y, x, w, scales, nz_meta, rows, n_rows, k_cols, stream)
            }
            _ => self.matmul_rows(backend, y, x, rows, stream),
        }
    }

    fn free<B: ComputeBackend>(&self, backend: &B) {
        match *self {
            Self::Fp8 { w, scales, .. } | Self::Fp8Nm { w, scales, .. } => {
                let _ = backend.free_device(w);
                let _ = backend.free_device(scales);
            }
            Self::Bf16 { w, .. } | Self::F32 { w, .. } => {
                let _ = backend.free_device(w);
            }
        }
    }
}

/// Fused multi-projection launcher across `rows = 1`, `2..=64` (WMMA/multi-row), and `> 64` (chunked prefill).
pub fn matmul_multi_rows<B: ComputeBackend>(
    backend: &B,
    items: &[(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)],
    rows: usize,
    stream: Stream,
) -> Result<()> {
    if items.is_empty() {
        return Ok(());
    }
    if rows == 1 {
        let mut segs = Vec::with_capacity(items.len());
        for &(w, x, y) in items {
            segs.push(w.seg(x, y));
        }
        return backend.gemv_multi(&segs, stream);
    }

    if rows > 64 {
        let mut fp8_groups: Vec<(DeviceBuf, usize, Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize)>)> =
            Vec::new();
        let mut others: Vec<(&NemoChonkLinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        for &(w, x, y) in items {
            if let NemoChonkLinearWeight::Fp8 {
                w: wbuf,
                scales,
                n_rows,
                k_cols,
            } = *w
            {
                if let Some(grp) = fp8_groups.iter_mut().find(|g| g.0 == x && g.1 == k_cols) {
                    grp.2.push((y, wbuf, scales, n_rows));
                } else {
                    fp8_groups.push((x, k_cols, vec![(y, wbuf, scales, n_rows)]));
                }
            } else {
                others.push((w, x, y));
            }
        }
        for (x, k_cols, outs) in fp8_groups {
            backend.gemm_fp8_multi_rows(x, &outs, rows, k_cols, stream)?;
        }
        for (w, x, y) in others {
            w.matmul_rows(backend, y, x, rows, stream)?;
        }
        return Ok(());
    }

    let mut fp8_wmma = Vec::new();
    let mut bf16_wmma = Vec::new();
    let mut rest_segs = Vec::new();
    let mut rest_items = Vec::new();

    for &(w, x, y) in items {
        let sg = w.seg(x, y);
        let aligned = sg.n_rows % 16 == 0 && sg.k_cols % 32 == 0;
        if aligned && !sg.is_bf16 && sg.row_scales.is_some() {
            fp8_wmma.push(sg);
        } else if aligned && sg.is_bf16 {
            bf16_wmma.push(sg);
        } else {
            rest_segs.push(sg);
            rest_items.push((w, x, y));
        }
    }

    let fork_f32 = rows <= 16
        && (!fp8_wmma.is_empty() || !bf16_wmma.is_empty())
        && !rest_items.is_empty()
        && rest_segs
            .iter()
            .all(|sg| !sg.is_bf16 && sg.row_scales.is_none());
    if fork_f32 {
        backend.auto_graph_fork(stream);
    }
    if !fp8_wmma.is_empty() {
        backend.gemv_multi_rows(&fp8_wmma, rows, stream)?;
    }
    if !bf16_wmma.is_empty() {
        backend.gemv_multi_rows(&bf16_wmma, rows, stream)?;
    }
    if !rest_items.is_empty() {
        if fork_f32 {
            backend.auto_graph_branch(stream);
        }
        if rest_segs.len() > 1
            && rows <= 8
            && rest_segs
                .iter()
                .all(|sg| !sg.is_bf16 && sg.row_scales.is_none() && sg.k_cols % 4 == 0)
        {
            backend.gemv_multi_rows(&rest_segs, rows, stream)?;
        } else {
            for (w, x, y) in rest_items {
                w.matmul_rows(backend, y, x, rows, stream)?;
            }
        }
        if fork_f32 {
            backend.auto_graph_join(stream);
        }
    }
    Ok(())
}

/// Precomputed 3-stream Wide Residual connection coefficients (`0` GPU weight buffer traffic!).
#[derive(Debug, Clone, Copy)]
pub struct WideConnCoeffs {
    /// `alpha[s] = sigmoid(read_logit[s])`
    pub read_alpha: [f32; 3],
    /// `gamma[s] = 1.0 - max_forget * sigmoid(-retention_logit[s])`
    pub write_gamma: [f32; 3],
    /// `w[s] = 2.0 * sigmoid(write_logit[s])`
    pub write_w: [f32; 3],
}

/// Gated DeltaProduct (`M` mixer) dense weights.
pub struct NemoChonkGdpWeights {
    /// Row-concatenated `[wq (3072) ; wk (9216) ; wv (4608)]` = `[16896, 3072]`, so one projection
    /// writes the row-interleaved `[rows, 16896]` layout `gdp_qkv` expects.
    pub wqkv: NemoChonkLinearWeight,
    pub wo_gate: NemoChonkLinearWeight, // [1536, 3072]
    pub w_decay: NemoChonkLinearWeight, // [24, 3072] f32
    pub w_beta: NemoChonkLinearWeight,  // [72, 3072] f32
    pub conv1d_w: DeviceBuf,            // [16896, 4] f32 (concatenated q_conv1d; k_conv1d; v_conv1d)
    pub a_log: DeviceBuf,               // [24] f32
    pub dt_bias: DeviceBuf,             // [24] f32
    pub o_norm_w: DeviceBuf,            // [1536] f32
    pub wo: NemoChonkLinearWeight,      // [3072, 1536]
}

/// Optional DSA Lightning Indexer weights (present when `dsa_sharing == Full`).
pub struct NemoChonkIndexerWeights {
    pub q_ln_w: DeviceBuf,                     // [3072] f32
    pub q_ln_b: DeviceBuf,                     // [3072] f32
    pub wq_b: NemoChonkLinearWeight,           // [512, 3072]
    pub wk: NemoChonkLinearWeight,             // [128, 3072] f32
    pub k_ln_w: DeviceBuf,                     // [128] f32
    pub k_ln_b: DeviceBuf,                     // [128] f32
    pub weights_proj: NemoChonkLinearWeight,   // [4, 3072] f32
}

/// NoPE Sparse MQA (`*` mixer) dense weights.
pub struct NemoChonkDsaWeights {
    pub wq: NemoChonkLinearWeight, // [4096, 3072]
    pub wk: NemoChonkLinearWeight, // [256, 3072]
    pub wv: NemoChonkLinearWeight, // [256, 3072]
    pub wo: NemoChonkLinearWeight, // [3072, 4096]
    pub indexer: Option<NemoChonkIndexerWeights>,
}

pub enum NemoChonkMixerWeights {
    Gdp(NemoChonkGdpWeights),
    Dsa(NemoChonkDsaWeights),
}

pub struct NemoChonkDenseFfnWeights {
    pub conn: WideConnCoeffs,
    pub ffn_norm_w: DeviceBuf,     // [3072] f32
    pub w1: NemoChonkLinearWeight, // [12288, 3072]
    pub w2: NemoChonkLinearWeight, // [3072, 12288]
}

pub struct NemoChonkShortcutMoeWeights {
    pub moe_layer_idx: usize,
    pub shortcut_alpha: [f32; 3],
    pub shortcut_pre_norm_w: DeviceBuf,        // [3072] f32
    pub gate: NemoChonkLinearWeight,           // [512, 3072] f32
    pub router_biases: DeviceBuf,              // [512] f32
    pub down_proj: NemoChonkLinearWeight,      // [768, 3072]
    pub routed_norm_w: DeviceBuf,              // [768] f32
    pub up_proj: NemoChonkLinearWeight,        // [3072, 768]
    pub ffn_conn: WideConnCoeffs,
    pub ffn_norm_w: DeviceBuf,                 // [3072] f32
    pub shared_w1: NemoChonkLinearWeight,      // [4096, 3072]
    pub shared_w2: NemoChonkLinearWeight,      // [3072, 4096]
}

pub enum NemoChonkFfnWeights {
    None,
    Dense(NemoChonkDenseFfnWeights),
    ShortcutMoe(NemoChonkShortcutMoeWeights),
}

pub struct NemoChonkBlockWeights {
    pub spec: NemoChonkBlockSpec,
    pub attn_conn: WideConnCoeffs,
    pub attn_norm_w: DeviceBuf, // [3072] f32
    pub mixer: NemoChonkMixerWeights,
    pub ffn: NemoChonkFfnWeights,
}

/// 1-Layer Multi-Token Prediction (`mtp_layers.0`) dense weights.
/// (`mtp_layers.0.experts.*` live in `TideExpertPager` at `moe_layer_idx = 28`, and `output` is shared!)
pub struct NemoChonkMtpWeights {
    pub moe_layer_idx: usize,
    pub dsa_layer_idx: usize,
    pub norm_e_w: DeviceBuf,                   // [3072] f32 (`mtp_norm_e.weight`)
    pub norm_h_w: DeviceBuf,                   // [3072] f32 (`mtp_norm_h.weight`)
    pub linear: NemoChonkLinearWeight,         // [3072, 6144] (`mtp_linear.weight`)
    pub attn_norm_w: DeviceBuf,                // [3072] f32 (`mtp_layers.0.attention_norm.weight`)
    pub dsa: NemoChonkDsaWeights,              // `mtp_layers.0.attention.*`
    pub shortcut_pre_norm_w: DeviceBuf,        // [3072] f32
    pub gate: NemoChonkLinearWeight,           // [512, 3072] f32
    pub router_biases: DeviceBuf,              // [512] f32
    pub down_proj: NemoChonkLinearWeight,      // [768, 3072]
    pub routed_norm_w: DeviceBuf,              // [768] f32
    pub up_proj: NemoChonkLinearWeight,        // [3072, 768]
    pub ffn_norm_w: DeviceBuf,                 // [3072] f32
    pub shared_w1: NemoChonkLinearWeight,      // [4096, 3072]
    pub shared_w2: NemoChonkLinearWeight,      // [3072, 4096]
    pub final_norm_w: DeviceBuf,               // [3072] f32 (`mtp_norm.weight`)
}

pub struct NemoChonkDenseWeights<B: ComputeBackend> {
    backend: Arc<B>,
    /// Host-RAM BF16 `tok_embeddings.weight [262144, 3072]` (`1.50 GiB` RAM, **0 VRAM**!).
    pub embed_tokens_bf16: Vec<u16>,
    /// Zero-copy Host-Pinned leading rows of `tok_embeddings.weight [draft_emb_vocab, 3072]` BF16
    /// (`0` VRAM via `alloc_host_mapped`) for zero-sync GPU MTP drafting & verify embedding gather!
    pub draft_emb_dev: Option<(DeviceBuf, PinnedBuf)>,
    pub draft_emb_vocab: usize,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub precision: DensePrecision,
    pub blocks: Vec<NemoChonkBlockWeights>,
    pub readout_alpha: [f32; 3],
    pub final_norm_w: DeviceBuf,      // [3072] f32 (`norm.weight`)
    pub lm_head: NemoChonkLinearWeight, // [262144, 3072] (`output.weight`)
    pub mtp: Option<NemoChonkMtpWeights>,
    pub vram_bytes: usize,
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn parse_read_alpha(v: &[f32]) -> Result<[f32; 3]> {
    if v.len() != 3 {
        return Err(SmallTideError::InvalidModel(format!(
            "expected 3 wide_residual read_logit values, got {}",
            v.len()
        )));
    }
    Ok([sigmoid_f32(v[0]), sigmoid_f32(v[1]), sigmoid_f32(v[2])])
}

fn load_wide_conn(
    st: &mut ShardedSafetensors,
    prefix: &str,
    max_forget: f32,
) -> Result<WideConnCoeffs> {
    let (_, r) = st.read_f32_vec(&format!("{prefix}.reader.read_logit"))?;
    let (_, w) = st.read_f32_vec(&format!("{prefix}.writer.write_logit"))?;
    let (_, ret) = st.read_f32_vec(&format!("{prefix}.writer.discount.retention_logit"))?;
    let read_alpha = parse_read_alpha(&r)?;
    if w.len() != 3 || ret.len() != 3 {
        return Err(SmallTideError::InvalidModel(format!(
            "bad wide_residual writer logits under '{prefix}'"
        )));
    }
    let write_w = [
        2.0 * sigmoid_f32(w[0]),
        2.0 * sigmoid_f32(w[1]),
        2.0 * sigmoid_f32(w[2]),
    ];
    let write_gamma = [
        1.0 - max_forget * sigmoid_f32(-ret[0]),
        1.0 - max_forget * sigmoid_f32(-ret[1]),
        1.0 - max_forget * sigmoid_f32(-ret[2]),
    ];
    Ok(WideConnCoeffs {
        read_alpha,
        write_gamma,
        write_w,
    })
}

/// Parallel multi-core `BF16 [n_rows, k_cols]` -> per-row `FP8 E4M3FN [n_rows, k_cols]` + `f32 [n_rows]` scales.
fn quantize_bf16_bytes_to_fp8_rows_par(
    bf16_bytes: &[u8],
    n_rows: usize,
    k_cols: usize,
    fp8_out: &mut [u8],
    scales_out: &mut [f32],
) {
    let row_bf16_bytes = k_cols * 2;
    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(1, 16))
        .unwrap_or(4);
    if n_rows < 64 || n_threads <= 1 {
        for r in 0..n_rows {
            let src = &bf16_bytes[r * row_bf16_bytes..(r + 1) * row_bf16_bytes];
            let dst = &mut fp8_out[r * k_cols..(r + 1) * k_cols];
            let mut amax = 0.0f32;
            for c in src.chunks_exact(2) {
                let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).abs();
                if v > amax {
                    amax = v;
                }
            }
            let sc = (amax / FP8_E4M3FN_MAX).max(1e-12);
            let inv = 1.0 / sc;
            scales_out[r] = sc;
            for (j, c) in src.chunks_exact(2).enumerate() {
                let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                dst[j] = f32_to_fp8_e4m3fn(v * inv);
            }
        }
        return;
    }

    let rows_per_t = n_rows.div_ceil(n_threads).max(1);
    std::thread::scope(|s| {
        for ((src_chunk, dst_chunk), sc_chunk) in bf16_bytes
            .chunks(rows_per_t * row_bf16_bytes)
            .zip(fp8_out.chunks_mut(rows_per_t * k_cols))
            .zip(scales_out.chunks_mut(rows_per_t))
        {
            s.spawn(move || {
                for (r, sc_slot) in sc_chunk.iter_mut().enumerate() {
                    let src = &src_chunk[r * row_bf16_bytes..(r + 1) * row_bf16_bytes];
                    let dst = &mut dst_chunk[r * k_cols..(r + 1) * k_cols];
                    let mut amax = 0.0f32;
                    for c in src.chunks_exact(2) {
                        let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]])).abs();
                        if v > amax {
                            amax = v;
                        }
                    }
                    let sc = (amax / FP8_E4M3FN_MAX).max(1e-12);
                    let inv = 1.0 / sc;
                    *sc_slot = sc;
                    for (j, c) in src.chunks_exact(2).enumerate() {
                        let v = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                        dst[j] = f32_to_fp8_e4m3fn(v * inv);
                    }
                }
            });
        }
    });
}

struct WeightUploader<'a, B: ComputeBackend> {
    backend: &'a B,
    stream: Stream,
    staging: PinnedBuf,
    staging_cap: usize,
    raw_scratch: Vec<u8>,
    fp8_scratch: Vec<u8>,
    scales_scratch: Vec<f32>,
    pub vram_bytes: usize,
}

impl<'a, B: ComputeBackend> WeightUploader<'a, B> {
    fn new(backend: &'a B, stream: Stream, staging_mb: usize) -> Result<Self> {
        let cap = staging_mb * 1024 * 1024;
        let staging = backend.alloc_pinned(cap)?;
        Ok(Self {
            backend,
            stream,
            staging,
            staging_cap: cap,
            raw_scratch: Vec::new(),
            fp8_scratch: Vec::new(),
            scales_scratch: Vec::new(),
            vram_bytes: 0,
        })
    }

    fn upload_bytes(&mut self, bytes: &[u8]) -> Result<DeviceBuf> {
        let dev = self.backend.alloc_device(bytes.len())?;
        self.vram_bytes += bytes.len();
        let mut off = 0usize;
        while off < bytes.len() {
            let take = (bytes.len() - off).min(self.staging_cap);
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.staging)?;
                dst[..take].copy_from_slice(&bytes[off..off + take]);
            }
            self.backend
                .memcpy_h2d_async(dev, off, self.staging, 0, take, self.stream)?;
            self.backend.sync_stream(self.stream)?;
            off += take;
        }
        Ok(dev)
    }

    fn upload_f32_slice(&mut self, vals: &[f32]) -> Result<DeviceBuf> {
        let bytes =
            unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.upload_bytes(bytes)
    }

    fn load_1d_f32(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        expected_len: usize,
    ) -> Result<DeviceBuf> {
        let (_, vals) = st.read_f32_vec(name)?;
        if vals.len() != expected_len {
            return Err(SmallTideError::InvalidModel(format!(
                "tensor '{name}' length mismatch: expected {expected_len}, got {}",
                vals.len()
            )));
        }
        self.upload_f32_slice(&vals)
    }

    fn load_linear_f32(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        exp_n: usize,
        exp_k: usize,
    ) -> Result<NemoChonkLinearWeight> {
        let (shape, vals) = st.read_f32_vec(name)?;
        if shape.as_slice() != [exp_n, exp_k] {
            return Err(SmallTideError::InvalidModel(format!(
                "tensor '{name}' shape mismatch: expected [{exp_n}, {exp_k}], got {shape:?}"
            )));
        }
        let w = self.upload_f32_slice(&vals)?;
        Ok(NemoChonkLinearWeight::F32 {
            w,
            n_rows: exp_n,
            k_cols: exp_k,
        })
    }

    fn load_linear_dense_nm(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        exp_n: usize,
        exp_k: usize,
        prec: DensePrecision,
    ) -> Result<NemoChonkLinearWeight> {
        let sparse_w2_optin = std::env::var("SMALLTIDE_SPARSE_W2")
            .is_ok_and(|v| v.trim() == "1");
        if !sparse_w2_optin
            || prec != DensePrecision::Fp8
            || !self.backend.supports_fp8_sparse_w2()
            || exp_n % 16 != 0
            || exp_k % 32 != 0
        {
            return self.load_linear_dense(st, name, exp_n, exp_k, prec);
        }
        let (_, _, byte_len, dtype, shape) = st.tensor_meta(name)?;
        if shape.as_slice() != [exp_n, exp_k] {
            return Err(SmallTideError::InvalidModel(format!(
                "tensor '{name}' shape mismatch: expected [{exp_n}, {exp_k}], got {shape:?}"
            )));
        }
        if dtype != "BF16" {
            return Err(SmallTideError::InvalidModel(format!(
                "expected BF16 for '{name}', got {dtype}"
            )));
        }
        if self.raw_scratch.len() < byte_len {
            self.raw_scratch.resize(byte_len, 0);
        }
        st.read_tensor_into(name, &mut self.raw_scratch[..byte_len])?;
        let n_elem = exp_n * exp_k;
        if self.fp8_scratch.len() < n_elem {
            self.fp8_scratch.resize(n_elem, 0);
        }
        if self.scales_scratch.len() < exp_n {
            self.scales_scratch.resize(exp_n, 0.0);
        }
        quantize_bf16_bytes_to_fp8_rows_par(
            &self.raw_scratch[..byte_len],
            exp_n,
            exp_k,
            &mut self.fp8_scratch[..n_elem],
            &mut self.scales_scratch[..exp_n],
        );
        // Transpose `[exp_n, exp_k]` -> neuron-major `[exp_k, exp_n]` at load time (zero extra VRAM!).
        let mut nm_buf = vec![0u8; n_elem];
        let src_ref = &self.fp8_scratch[..n_elem];
        let n_threads = std::thread::available_parallelism()
            .map(|p| p.get().clamp(1, 16))
            .unwrap_or(4);
        let k_per_t = exp_k.div_ceil(n_threads).max(1);
        std::thread::scope(|s| {
            for (ti, dst_chunk) in nm_buf.chunks_mut(k_per_t * exp_n).enumerate() {
                let k0 = ti * k_per_t;
                let k_cnt = dst_chunk.len() / exp_n;
                s.spawn(move || {
                    for dk in 0..k_cnt {
                        let k = k0 + dk;
                        let dst_row = &mut dst_chunk[dk * exp_n..(dk + 1) * exp_n];
                        for n in 0..exp_n {
                            dst_row[n] = src_ref[n * exp_k + k];
                        }
                    }
                });
            }
        });
        let w = self.upload_bytes(&nm_buf)?;
        let sc = std::mem::take(&mut self.scales_scratch);
        let scales = self.upload_f32_slice(&sc[..exp_n]);
        self.scales_scratch = sc;
        Ok(NemoChonkLinearWeight::Fp8Nm {
            w,
            scales: scales?,
            n_rows: exp_n,
            k_cols: exp_k,
        })
    }

    fn load_linear_dense(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        exp_n: usize,
        exp_k: usize,
        prec: DensePrecision,
    ) -> Result<NemoChonkLinearWeight> {
        let (_, _, byte_len, dtype, shape) = st.tensor_meta(name)?;
        if shape.as_slice() != [exp_n, exp_k] {
            return Err(SmallTideError::InvalidModel(format!(
                "tensor '{name}' shape mismatch: expected [{exp_n}, {exp_k}], got {shape:?}"
            )));
        }
        if dtype != "BF16" {
            return Err(SmallTideError::InvalidModel(format!(
                "expected BF16 for '{name}', got {dtype}"
            )));
        }
        if self.raw_scratch.len() < byte_len {
            self.raw_scratch.resize(byte_len, 0);
        }
        st.read_tensor_into(name, &mut self.raw_scratch[..byte_len])?;
        self.upload_raw_scratch_dense(exp_n, exp_k, prec)
    }

    /// Loads three BF16 `[n_i, k]` tensors stacked row-wise into one `[n_0 + n_1 + n_2, k]` weight.
    /// FP8 row scales are per row, so this is bit-identical to quantizing each tensor separately.
    fn load_linear_dense_concat3(
        &mut self,
        st: &mut ShardedSafetensors,
        parts: [(&str, usize); 3],
        exp_k: usize,
        prec: DensePrecision,
    ) -> Result<NemoChonkLinearWeight> {
        let total_n: usize = parts.iter().map(|p| p.1).sum();
        let total_bytes = total_n * exp_k * 2;
        if self.raw_scratch.len() < total_bytes {
            self.raw_scratch.resize(total_bytes, 0);
        }
        let mut off = 0usize;
        for (name, exp_n) in parts {
            let (_, _, byte_len, dtype, shape) = st.tensor_meta(name)?;
            if shape.as_slice() != [exp_n, exp_k] {
                return Err(SmallTideError::InvalidModel(format!(
                    "tensor '{name}' shape mismatch: expected [{exp_n}, {exp_k}], got {shape:?}"
                )));
            }
            if dtype != "BF16" {
                return Err(SmallTideError::InvalidModel(format!(
                    "expected BF16 for '{name}', got {dtype}"
                )));
            }
            st.read_tensor_into(name, &mut self.raw_scratch[off..off + byte_len])?;
            off += byte_len;
        }
        self.upload_raw_scratch_dense(total_n, exp_k, prec)
    }

    /// Uploads `raw_scratch[..exp_n * exp_k * 2]` (BF16) as BF16 or per-row FP8.
    fn upload_raw_scratch_dense(
        &mut self,
        exp_n: usize,
        exp_k: usize,
        prec: DensePrecision,
    ) -> Result<NemoChonkLinearWeight> {
        let byte_len = exp_n * exp_k * 2;
        match prec {
            DensePrecision::Bf16 => {
                let raw = std::mem::take(&mut self.raw_scratch);
                let w = self.upload_bytes(&raw[..byte_len]);
                self.raw_scratch = raw;
                Ok(NemoChonkLinearWeight::Bf16 {
                    w: w?,
                    n_rows: exp_n,
                    k_cols: exp_k,
                })
            }
            DensePrecision::Fp8 => {
                let n_elem = exp_n * exp_k;
                if self.fp8_scratch.len() < n_elem {
                    self.fp8_scratch.resize(n_elem, 0);
                }
                if self.scales_scratch.len() < exp_n {
                    self.scales_scratch.resize(exp_n, 0.0);
                }
                quantize_bf16_bytes_to_fp8_rows_par(
                    &self.raw_scratch[..byte_len],
                    exp_n,
                    exp_k,
                    &mut self.fp8_scratch[..n_elem],
                    &mut self.scales_scratch[..exp_n],
                );
                let fp8_buf = std::mem::take(&mut self.fp8_scratch);
                let sc_buf = std::mem::take(&mut self.scales_scratch);
                let w_res = self.upload_bytes(&fp8_buf[..n_elem]);
                let s_res = self.upload_f32_slice(&sc_buf[..exp_n]);
                self.fp8_scratch = fp8_buf;
                self.scales_scratch = sc_buf;
                Ok(NemoChonkLinearWeight::Fp8 {
                    w: w_res?,
                    scales: s_res?,
                    n_rows: exp_n,
                    k_cols: exp_k,
                })
            }
        }
    }

    fn load_dsa_weights(
        &mut self,
        st: &mut ShardedSafetensors,
        cfg: &NemoChonkConfig,
        attn_pfx: &str,
        has_indexer: bool,
        prec: DensePrecision,
    ) -> Result<NemoChonkDsaWeights> {
        let h = cfg.hidden_size;
        let q_dim = cfg.n_q_heads * cfg.head_dim;
        let kv_dim = cfg.n_kv_heads * cfg.head_dim;
        let wq = self.load_linear_dense(st, &format!("{attn_pfx}.wq.weight"), q_dim, h, prec)?;
        let wk = self.load_linear_dense(st, &format!("{attn_pfx}.wk.weight"), kv_dim, h, prec)?;
        let wv = self.load_linear_dense(st, &format!("{attn_pfx}.wv.weight"), kv_dim, h, prec)?;
        let wo = self.load_linear_dense(st, &format!("{attn_pfx}.wo.weight"), h, q_dim, prec)?;

        let indexer = if has_indexer {
            let ipfx = format!("{attn_pfx}.indexer");
            let idx_q_dim = cfg.dsa_n_heads * cfg.dsa_head_dim;
            let q_ln_w = self.load_1d_f32(st, &format!("{ipfx}.q_input_norm.weight"), h)?;
            let q_ln_b = self.load_1d_f32(st, &format!("{ipfx}.q_input_norm.bias"), h)?;
            let wq_b =
                self.load_linear_dense(st, &format!("{ipfx}.wq_b.weight"), idx_q_dim, h, prec)?;
            let wk_idx =
                self.load_linear_f32(st, &format!("{ipfx}.wk.weight"), cfg.dsa_head_dim, h)?;
            let k_ln_w =
                self.load_1d_f32(st, &format!("{ipfx}.k_norm.weight"), cfg.dsa_head_dim)?;
            let k_ln_b = self.load_1d_f32(st, &format!("{ipfx}.k_norm.bias"), cfg.dsa_head_dim)?;
            let weights_proj = self.load_linear_f32(
                st,
                &format!("{ipfx}.weights_proj.weight"),
                cfg.dsa_n_heads,
                h,
            )?;
            Some(NemoChonkIndexerWeights {
                q_ln_w,
                q_ln_b,
                wq_b,
                wk: wk_idx,
                k_ln_w,
                k_ln_b,
                weights_proj,
            })
        } else {
            None
        };

        Ok(NemoChonkDsaWeights {
            wq,
            wk,
            wv,
            wo,
            indexer,
        })
    }
}

impl<'a, B: ComputeBackend> Drop for WeightUploader<'a, B> {
    fn drop(&mut self) {
        let _ = self.backend.free_pinned(self.staging);
    }
}

impl<B: ComputeBackend> NemoChonkDenseWeights<B> {
    pub fn load(
        backend: Arc<B>,
        cfg: &NemoChonkConfig,
        model_dir: &Path,
        precision: DensePrecision,
        load_mtp: bool,
        stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let mut st = ShardedSafetensors::open(model_dir)?;
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;

        // 1. Load `tok_embeddings.weight [262144, 3072]` straight into Host RAM (`1.50 GiB`, 0 VRAM!).
        let emb_bytes = v * h * 2;
        let mut embed_tokens_bf16 = vec![0u16; v * h];
        {
            let dst_u8 = unsafe {
                std::slice::from_raw_parts_mut(
                    embed_tokens_bf16.as_mut_ptr() as *mut u8,
                    emb_bytes,
                )
            };
            let (dtype, shape) = st.read_tensor_into("tok_embeddings.weight", dst_u8)?;
            if dtype != "BF16" || shape.as_slice() != [v, h] {
                return Err(SmallTideError::InvalidModel(format!(
                    "unexpected tok_embeddings.weight: dtype={dtype}, shape={shape:?}"
                )));
            }
        }

        let mut up = WeightUploader::new(&*backend, stream, 64)?;
        let mut blocks = Vec::with_capacity(cfg.blocks.len());

        // 2. Load all 40 fused decoder blocks (`72` sublayers).
        for spec in &cfg.blocks {
            let m_pfx = format!("layers.{}", spec.mixer_sublayer);
            let attn_conn = load_wide_conn(
                &mut st,
                &format!("{m_pfx}.attention_connection"),
                cfg.retention_max_forget,
            )?;
            let attn_norm_w = up.load_1d_f32(&mut st, &format!("{m_pfx}.attention_norm.weight"), h)?;

            let mixer = match spec.mixer {
                NemoChonkMixerKind::Gdp => {
                    let apfx = format!("{m_pfx}.attention");
                    let d_q = cfg.gdp_q_dim();
                    let d_k = cfg.gdp_k_dim();
                    let d_v = cfg.gdp_v_dim_total();
                    let d_o = cfg.gdp_out_dim();
                    let wqkv = up.load_linear_dense_concat3(
                        &mut st,
                        [
                            (&format!("{apfx}.wq.weight"), d_q),
                            (&format!("{apfx}.wk.weight"), d_k),
                            (&format!("{apfx}.wv.weight"), d_v),
                        ],
                        h,
                        precision,
                    )?;
                    let wo_gate = up.load_linear_dense(&mut st, &format!("{apfx}.wo_gate.weight"), d_o, h, precision)?;
                    let w_decay = up.load_linear_f32(&mut st, &format!("{apfx}.w_decay.weight"), cfg.gdp_heads, h)?;
                    let w_beta = up.load_linear_f32(
                        &mut st,
                        &format!("{apfx}.w_beta.weight"),
                        cfg.gdp_heads * cfg.gdp_householder,
                        h,
                    )?;

                    // Concatenate `[q_conv1d; k_conv1d; v_conv1d]` into ONE `[16896, 4]` f32 buffer!
                    let (_, qc) = st.read_f32_vec(&format!("{apfx}.q_conv1d.weight"))?;
                    let (_, kc) = st.read_f32_vec(&format!("{apfx}.k_conv1d.weight"))?;
                    let (_, vc) = st.read_f32_vec(&format!("{apfx}.v_conv1d.weight"))?;
                    let cw = cfg.gdp_conv_kernel;
                    if qc.len() != d_q * cw || kc.len() != d_k * cw || vc.len() != d_v * cw {
                        return Err(SmallTideError::InvalidModel(format!(
                            "unexpected GDP conv1d lengths at {apfx}"
                        )));
                    }
                    let mut conv_cat = Vec::with_capacity((d_q + d_k + d_v) * cw);
                    conv_cat.extend_from_slice(&qc);
                    conv_cat.extend_from_slice(&kc);
                    conv_cat.extend_from_slice(&vc);
                    let conv1d_w = up.upload_f32_slice(&conv_cat)?;

                    let a_log = up.load_1d_f32(&mut st, &format!("{apfx}.decay.A_log"), cfg.gdp_heads)?;
                    let dt_bias = up.load_1d_f32(&mut st, &format!("{apfx}.decay.dt_bias"), cfg.gdp_heads)?;
                    let o_norm_w = up.load_1d_f32(&mut st, &format!("{apfx}.o_norm.weight"), d_o)?;
                    let wo = up.load_linear_dense(&mut st, &format!("{apfx}.wo.weight"), h, d_o, precision)?;

                    NemoChonkMixerWeights::Gdp(NemoChonkGdpWeights {
                        wqkv,
                        wo_gate,
                        w_decay,
                        w_beta,
                        conv1d_w,
                        a_log,
                        dt_bias,
                        o_norm_w,
                        wo,
                    })
                }
                NemoChonkMixerKind::DsaMqa => {
                    let has_idx = spec.dsa_sharing == NemoChonkDsaSharing::Full;
                    let dsa = up.load_dsa_weights(
                        &mut st,
                        cfg,
                        &format!("{m_pfx}.attention"),
                        has_idx,
                        precision,
                    )?;
                    NemoChonkMixerWeights::Dsa(dsa)
                }
            };

            let ffn = match spec.ffn {
                NemoChonkFfnKind::None => NemoChonkFfnWeights::None,
                NemoChonkFfnKind::Dense { ffn_sublayer } => {
                    let f_pfx = format!("layers.{ffn_sublayer}");
                    let conn = load_wide_conn(
                        &mut st,
                        &format!("{f_pfx}.ffn_connection"),
                        cfg.retention_max_forget,
                    )?;
                    let ffn_norm_w =
                        up.load_1d_f32(&mut st, &format!("{f_pfx}.ffn_norm.weight"), h)?;
                    let w1 = up.load_linear_dense(
                        &mut st,
                        &format!("{f_pfx}.ffn.ffn.w1.weight"),
                        cfg.dense_inter_size,
                        h,
                        precision,
                    )?;
                    let w2 = up.load_linear_dense_nm(
                        &mut st,
                        &format!("{f_pfx}.ffn.ffn.w2.weight"),
                        h,
                        cfg.dense_inter_size,
                        precision,
                    )?;
                    NemoChonkFfnWeights::Dense(NemoChonkDenseFfnWeights {
                        conn,
                        ffn_norm_w,
                        w1,
                        w2,
                    })
                }
                NemoChonkFfnKind::ShortcutMoe { moe_layer_idx } => {
                    // CRITICAL: In Mistral 5 checkpoints, all MoE & shared FFN tensors live under `layers.{mixer_sub}`!
                    let (_, sc_r) =
                        st.read_f32_vec(&format!("{m_pfx}.shortcut_moe_reader.read_logit"))?;
                    let shortcut_alpha = parse_read_alpha(&sc_r)?;
                    let shortcut_pre_norm_w = up.load_1d_f32(
                        &mut st,
                        &format!("{m_pfx}.shortcut_moe_pre_norm.weight"),
                        h,
                    )?;
                    let gate = up.load_linear_f32(
                        &mut st,
                        &format!("{m_pfx}.gate.weight"),
                        cfg.num_experts,
                        h,
                    )?;
                    let router_biases =
                        up.load_1d_f32(&mut st, &format!("{m_pfx}.router_biases"), cfg.num_experts)?;
                    let down_proj = up.load_linear_dense(
                        &mut st,
                        &format!("{m_pfx}.routed_expert_down_proj.weight"),
                        cfg.moe_latent_dim,
                        h,
                        precision,
                    )?;
                    let routed_norm_w = up.load_1d_f32(
                        &mut st,
                        &format!("{m_pfx}.routed_expert_norm.weight"),
                        cfg.moe_latent_dim,
                    )?;
                    let up_proj = up.load_linear_dense(
                        &mut st,
                        &format!("{m_pfx}.routed_expert_up_proj.weight"),
                        h,
                        cfg.moe_latent_dim,
                        precision,
                    )?;
                    let ffn_conn = load_wide_conn(
                        &mut st,
                        &format!("{m_pfx}.ffn_connection"),
                        cfg.retention_max_forget,
                    )?;
                    let ffn_norm_w =
                        up.load_1d_f32(&mut st, &format!("{m_pfx}.ffn_norm.weight"), h)?;
                    let shared_w1 = up.load_linear_dense(
                        &mut st,
                        &format!("{m_pfx}.shared_experts.w1.weight"),
                        cfg.moe_intermediate_size,
                        h,
                        precision,
                    )?;
                    let shared_w2 = up.load_linear_dense_nm(
                        &mut st,
                        &format!("{m_pfx}.shared_experts.w2.weight"),
                        h,
                        cfg.moe_intermediate_size,
                        precision,
                    )?;
                    NemoChonkFfnWeights::ShortcutMoe(NemoChonkShortcutMoeWeights {
                        moe_layer_idx,
                        shortcut_alpha,
                        shortcut_pre_norm_w,
                        gate,
                        router_biases,
                        down_proj,
                        routed_norm_w,
                        up_proj,
                        ffn_conn,
                        ffn_norm_w,
                        shared_w1,
                        shared_w2,
                    })
                }
            };

            blocks.push(NemoChonkBlockWeights {
                spec: spec.clone(),
                attn_conn,
                attn_norm_w,
                mixer,
                ffn,
            });
        }

        // 3. Final trunk Wide Residual readout, RMSNorm, and untied `output.weight` (`lm_head`).
        let (_, ro_vec) = st.read_f32_vec("wide_residual_readout.read_logit")?;
        let readout_alpha = parse_read_alpha(&ro_vec)?;
        let final_norm_w = up.load_1d_f32(&mut st, "norm.weight", h)?;
        let lm_head = up.load_linear_dense(&mut st, "output.weight", v, h, precision)?;

        // 4. Optional 1-layer Multi-Token Prediction (`mtp_layers.0`) dense weights.
        let mtp = if load_mtp && cfg.has_mtp && st.has_tensor("mtp_linear.weight") {
            let moe_layer_idx = cfg.mtp_moe_layer_idx().unwrap();
            let dsa_layer_idx = cfg.num_dsa_blocks;
            let norm_e_w = up.load_1d_f32(&mut st, "mtp_norm_e.weight", h)?;
            let norm_h_w = up.load_1d_f32(&mut st, "mtp_norm_h.weight", h)?;
            let linear = up.load_linear_dense(&mut st, "mtp_linear.weight", h, 2 * h, precision)?;
            let mpfx = "mtp_layers.0";
            let attn_norm_w = up.load_1d_f32(&mut st, &format!("{mpfx}.attention_norm.weight"), h)?;
            let dsa = up.load_dsa_weights(
                &mut st,
                cfg,
                &format!("{mpfx}.attention"),
                true,
                precision,
            )?;
            let shortcut_pre_norm_w =
                up.load_1d_f32(&mut st, &format!("{mpfx}.shortcut_moe_pre_norm.weight"), h)?;
            let gate =
                up.load_linear_f32(&mut st, &format!("{mpfx}.gate.weight"), cfg.num_experts, h)?;
            let router_biases =
                up.load_1d_f32(&mut st, &format!("{mpfx}.router_biases"), cfg.num_experts)?;
            let down_proj = up.load_linear_dense(
                &mut st,
                &format!("{mpfx}.routed_expert_down_proj.weight"),
                cfg.moe_latent_dim,
                h,
                precision,
            )?;
            let routed_norm_w = up.load_1d_f32(
                &mut st,
                &format!("{mpfx}.routed_expert_norm.weight"),
                cfg.moe_latent_dim,
            )?;
            let up_proj = up.load_linear_dense(
                &mut st,
                &format!("{mpfx}.routed_expert_up_proj.weight"),
                h,
                cfg.moe_latent_dim,
                precision,
            )?;
            let ffn_norm_w = up.load_1d_f32(&mut st, &format!("{mpfx}.ffn_norm.weight"), h)?;
            let shared_w1 = up.load_linear_dense(
                &mut st,
                &format!("{mpfx}.shared_experts.w1.weight"),
                cfg.moe_intermediate_size,
                h,
                precision,
            )?;
            let shared_w2 = up.load_linear_dense_nm(
                &mut st,
                &format!("{mpfx}.shared_experts.w2.weight"),
                h,
                cfg.moe_intermediate_size,
                precision,
            )?;
            let mtp_final_norm_w = up.load_1d_f32(&mut st, "mtp_norm.weight", h)?;

            Some(NemoChonkMtpWeights {
                moe_layer_idx,
                dsa_layer_idx,
                norm_e_w,
                norm_h_w,
                linear,
                attn_norm_w,
                dsa,
                shortcut_pre_norm_w,
                gate,
                router_biases,
                down_proj,
                routed_norm_w,
                up_proj,
                ffn_norm_w,
                shared_w1,
                shared_w2,
                final_norm_w: mtp_final_norm_w,
            })
        } else {
            None
        };

        let vram_bytes = up.vram_bytes;
        drop(up);

        let (draft_emb_dev, draft_emb_vocab) = if load_mtp && backend.supports_nemochonk_zero_sync_draft() {
            let dv = crate::mtp::resolve_mtp_draft_vocab(v);
            if dv <= 65_536 {
                let dv_bytes = dv * h * 2;
                match backend.alloc_host_mapped(dv_bytes) {
                    Ok((dev, pin)) => {
                        let copy_ok = unsafe {
                            backend.pinned_as_mut_slice(pin).map(|dst| {
                                let src = std::slice::from_raw_parts(
                                    embed_tokens_bf16.as_ptr() as *const u8,
                                    dv_bytes,
                                );
                                dst[..dv_bytes].copy_from_slice(src);
                            })
                        };
                        if copy_ok.is_ok() {
                            (Some((dev, pin)), dv)
                        } else {
                            let _ = backend.free_device(dev);
                            let _ = backend.free_pinned(pin);
                            (None, 0)
                        }
                    }
                    Err(_) => (None, 0),
                }
            } else {
                (None, 0)
            }
        } else {
            (None, 0)
        };

        eprintln!(
            "[nemochonk-weights] Loaded 40 blocks{} ({:?}): dense VRAM = {:.2} GiB | Host-RAM tok_embeddings = {:.2} GiB{} in {:.2}s",
            if mtp.is_some() { " + 1 MTP layer" } else { "" },
            precision,
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            emb_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            if draft_emb_dev.is_some() {
                format!(" (+{}K pinned zero-copy)", draft_emb_vocab / 1024)
            } else {
                String::new()
            },
            t0.elapsed().as_secs_f64()
        );

        Ok(Self {
            backend,
            embed_tokens_bf16,
            draft_emb_dev,
            draft_emb_vocab,
            hidden_size: h,
            vocab_size: v,
            precision,
            blocks,
            readout_alpha,
            final_norm_w,
            lm_head,
            mtp,
            vram_bytes,
        })
    }

    /// Converts `token_ids` into contiguous `[token_ids.len(), hidden_size]` FP32 embeddings in host memory.
    #[inline]
    pub fn embed_tokens_into_f32(&self, token_ids: &[u32], out_f32: &mut [f32]) {
        let h = self.hidden_size;
        let v = self.vocab_size;
        for (r, &tid) in token_ids.iter().enumerate() {
            let id = (tid as usize).min(v - 1);
            let src = &self.embed_tokens_bf16[id * h..(id + 1) * h];
            let dst = &mut out_f32[r * h..(r + 1) * h];
            for (d, &b) in dst.iter_mut().zip(src.iter()) {
                *d = bf16_to_f32(b);
            }
        }
    }
}

impl<B: ComputeBackend> Drop for NemoChonkDenseWeights<B> {
    fn drop(&mut self) {
        let b = &*self.backend;
        for blk in &self.blocks {
            let _ = b.free_device(blk.attn_norm_w);
            match &blk.mixer {
                NemoChonkMixerWeights::Gdp(g) => {
                    g.wqkv.free(b);
                    g.wo_gate.free(b);
                    g.w_decay.free(b);
                    g.w_beta.free(b);
                    let _ = b.free_device(g.conv1d_w);
                    let _ = b.free_device(g.a_log);
                    let _ = b.free_device(g.dt_bias);
                    let _ = b.free_device(g.o_norm_w);
                    g.wo.free(b);
                }
                NemoChonkMixerWeights::Dsa(d) => {
                    d.wq.free(b);
                    d.wk.free(b);
                    d.wv.free(b);
                    d.wo.free(b);
                    if let Some(ref idx) = d.indexer {
                        let _ = b.free_device(idx.q_ln_w);
                        let _ = b.free_device(idx.q_ln_b);
                        idx.wq_b.free(b);
                        idx.wk.free(b);
                        let _ = b.free_device(idx.k_ln_w);
                        let _ = b.free_device(idx.k_ln_b);
                        idx.weights_proj.free(b);
                    }
                }
            }
            match &blk.ffn {
                NemoChonkFfnWeights::None => {}
                NemoChonkFfnWeights::Dense(df) => {
                    let _ = b.free_device(df.ffn_norm_w);
                    df.w1.free(b);
                    df.w2.free(b);
                }
                NemoChonkFfnWeights::ShortcutMoe(m) => {
                    let _ = b.free_device(m.shortcut_pre_norm_w);
                    m.gate.free(b);
                    let _ = b.free_device(m.router_biases);
                    m.down_proj.free(b);
                    let _ = b.free_device(m.routed_norm_w);
                    m.up_proj.free(b);
                    let _ = b.free_device(m.ffn_norm_w);
                    m.shared_w1.free(b);
                    m.shared_w2.free(b);
                }
            }
        }
        let _ = b.free_device(self.final_norm_w);
        self.lm_head.free(b);
        if let Some((dev, pin)) = self.draft_emb_dev {
            let _ = b.free_device(dev);
            let _ = b.free_pinned(pin);
        }
        if let Some(ref m) = self.mtp {
            let _ = b.free_device(m.norm_e_w);
            let _ = b.free_device(m.norm_h_w);
            m.linear.free(b);
            let _ = b.free_device(m.attn_norm_w);
            m.dsa.wq.free(b);
            m.dsa.wk.free(b);
            m.dsa.wv.free(b);
            m.dsa.wo.free(b);
            if let Some(ref idx) = m.dsa.indexer {
                let _ = b.free_device(idx.q_ln_w);
                let _ = b.free_device(idx.q_ln_b);
                idx.wq_b.free(b);
                idx.wk.free(b);
                let _ = b.free_device(idx.k_ln_w);
                let _ = b.free_device(idx.k_ln_b);
                idx.weights_proj.free(b);
            }
            let _ = b.free_device(m.shortcut_pre_norm_w);
            m.gate.free(b);
            let _ = b.free_device(m.router_biases);
            m.down_proj.free(b);
            let _ = b.free_device(m.routed_norm_w);
            m.up_proj.free(b);
            let _ = b.free_device(m.ffn_norm_w);
            m.shared_w1.free(b);
            m.shared_w2.free(b);
            let _ = b.free_device(m.final_norm_w);
        }
    }
}
