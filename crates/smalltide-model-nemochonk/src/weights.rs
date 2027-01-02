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
use smalltide_core::backend::{Bf16Pico12Segment, GemvSegment};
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

/// Maximum rows eligible for sparse neuron-major W2 decode (`SMALLTIDE_SPARSE_W2_MAX_ROWS`,
/// default `16`, clamped to `0..=16`).
#[inline]
pub fn sparse_w2_max_rows() -> usize {
    static MAX_ROWS: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
    *MAX_ROWS.get_or_init(|| {
        std::env::var("SMALLTIDE_SPARSE_W2_MAX_ROWS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(16)
            .min(16)
    })
}

/// Lossless 12-bit BF16 (`pico12 v2`) decode-only sidecar for a BF16 `[n_rows, k_cols]` matrix.
/// Preserves exact BF16 weights (`0.000000` NLL delta):
/// - `lo_bytes`: `[n_rows, k_cols]` (`1 B/elem`, `(sign << 7) | mant7` or `0` for `nib == 0 || 15`)
/// - `hi_nibs`: `[n_rows, k_cols / 2]` (`0.5 B/elem`, packed 4-bit exponent palette indices)
/// - `row_pal_bits`: optional `u32[ceil(n_rows / 32)]` selecting palette 1 for dead-neuron rows (`max_exp < 107`)
/// - Fused 16-row-tile CSR outliers (`nib == 15`, 6 B/outlier): `tile_off[n_rows/16 + 1]`, `out_rc`, `out_val`.
#[derive(Debug, Clone, Copy)]
pub struct Bf16Pico12Buf {
    pub lo_bytes: DeviceBuf,
    pub hi_nibs: DeviceBuf,
    pub row_pal_bits: Option<DeviceBuf>,
    pub tile_off: Option<DeviceBuf>,
    pub out_rc: Option<DeviceBuf>,
    pub out_val: Option<DeviceBuf>,
    pub n_outliers: usize,
    pub exp_lut0: [u8; 16],
    pub exp_lut1: [u8; 16],
}

impl Bf16Pico12Buf {
    #[inline]
    pub fn vram_bytes(&self) -> usize {
        self.lo_bytes.size_bytes
            + self.hi_nibs.size_bytes
            + self.row_pal_bits.map_or(0, |b| b.size_bytes)
            + self.tile_off.map_or(0, |b| b.size_bytes)
            + self.out_rc.map_or(0, |b| b.size_bytes)
            + self.out_val.map_or(0, |b| b.size_bytes)
    }

    #[inline]
    pub fn saved_bytes_per_step(&self) -> usize {
        let n_elems = self.lo_bytes.size_bytes;
        let orig = n_elems.saturating_mul(2);
        let pico = n_elems
            + (n_elems / 2)
            + self.row_pal_bits.map_or(0, |b| b.size_bytes)
            + self.tile_off.map_or(0, |b| b.size_bytes)
            + self.n_outliers.saturating_mul(6);
        orig.saturating_sub(pico)
    }

    #[inline]
    pub fn seg(&self, x: DeviceBuf, y: DeviceBuf, n_rows: usize, k_cols: usize) -> Bf16Pico12Segment {
        Bf16Pico12Segment {
            lo_bytes: self.lo_bytes,
            hi_nibs: self.hi_nibs,
            row_pal_bits: self.row_pal_bits,
            tile_off: self.tile_off,
            out_rc: self.out_rc,
            out_val: self.out_val,
            n_outliers: self.n_outliers,
            exp_lut0: self.exp_lut0,
            exp_lut1: self.exp_lut1,
            x,
            y,
            n_rows,
            k_cols,
        }
    }

    pub fn free<B: ComputeBackend>(&self, backend: &B) {
        let _ = backend.free_device(self.lo_bytes);
        let _ = backend.free_device(self.hi_nibs);
        if let Some(b) = self.row_pal_bits {
            let _ = backend.free_device(b);
        }
        if let Some(b) = self.tile_off {
            let _ = backend.free_device(b);
        }
        if let Some(b) = self.out_rc {
            let _ = backend.free_device(b);
        }
        if let Some(b) = self.out_val {
            let _ = backend.free_device(b);
        }
    }
}

/// Checks `SMALLTIDE_NC_BF16_PICO12` (`0` disables with 0 VRAM; `1` forces on; default = `all_resident`).
pub fn should_enable_bf16_pico12(all_resident: bool) -> bool {
    match std::env::var("SMALLTIDE_NC_BF16_PICO12") {
        Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
            "0" | "false" | "off" | "no" => false,
            "1" | "true" | "on" | "yes" => true,
            _ => all_resident,
        },
        Err(_) => all_resident,
    }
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
        /// Optional Wave 12.4 lossless 12-bit decode-only sidecar (`rows = 1..=16`).
        pico12: Option<Bf16Pico12Buf>,
        /// Optional lossless 0-ULP F32 decode-only copy (`rows = 1..=16`) for tiny control
        /// projections (`w_decay`, `w_beta`, `indexer.wk`): uses single-launch PDL-safe
        /// `gemv_multi_f32_few_kw` on decode/concurrency while keeping native BF16 `gemm_bf16_staged`
        /// on prefill (`rows > 16`)!
        f32_decode: Option<DeviceBuf>,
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
            Self::Bf16 { n_rows, k_cols, pico12, f32_decode, .. } => {
                n_rows * k_cols * 2
                    + pico12.map_or(0, |p| p.vram_bytes())
                    + f32_decode.map_or(0, |b| b.size_bytes)
            }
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
            Self::Bf16 { w, n_rows, k_cols, .. } => GemvSegment {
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
            Self::Bf16 { w, n_rows, k_cols, .. } => {
                let n = n_sub.min(n_rows);
                Self::Bf16 {
                    w: w.slice(0, n * k_cols * 2),
                    n_rows: n,
                    k_cols,
                    pico12: None,
                    f32_decode: None,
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
                } else if rows <= 16 {
                    backend.gemm_fp8_rows_decode(y, x, w, scales, rows, n_rows, k_cols, stream)
                } else {
                    backend.gemm_fp8_rows(y, x, w, scales, rows, n_rows, k_cols, stream)
                }
            }
            Self::Fp8Nm { w, scales, n_rows, k_cols } => {
                backend.gemm_fp8_nt_rows(y, x, w, scales, rows, n_rows, k_cols, stream)
            }
            Self::Bf16 { w, n_rows, k_cols, pico12, f32_decode } => {
                if (1..=16).contains(&rows) {
                    if let Some(wf32) = f32_decode {
                        return if rows == 1 {
                            backend.gemv_f32(y, x, wf32, n_rows, k_cols, stream)
                        } else {
                            backend.gemm_f32_rows(y, x, wf32, rows, n_rows, k_cols, stream)
                        };
                    }
                }
                if (1..=16).contains(&rows) && n_rows % 16 == 0 && k_cols % 32 == 0 {
                    if let Some(p) = pico12 {
                        let seg = p.seg(x, y, n_rows, k_cols);
                        return backend.gemv_multi_bf16_pico12_rows(&[seg], rows, stream);
                    }
                }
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

    /// Fused `matmul_rows` + `nemochonk_clamped_relu2(clamp_scale)` (uses fused FP8 decode epilogue for `2 <= rows <= 16`).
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
            Self::Fp8 { w, scales, n_rows, k_cols } if (2..=16).contains(&rows) => {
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
            Self::Fp8 { w, scales, n_rows, k_cols }
                if (1..=16).contains(&rows) && rows <= sparse_w2_max_rows() =>
            {
                backend.gemm_fp8_rows_decode_relu2_idx(
                    y, x, w, scales, nz_meta, next_nz_meta, zero_y, zero_n, rows, n_rows, k_cols, clamp_scale, stream,
                )
            }
            _ => self.matmul_rows_clamped_relu2(backend, y, x, rows, clamp_scale, stream),
        }
    }

    /// Fused `clamped_relu2(x, clamp_scale) -> FP8 E4M3` + prefill GEMM (`rows > 64`).
    /// Returns `Ok(true)` if executed (caller skips standalone `clamped_relu2` + `matmul_rows`).
    pub fn matmul_rows_from_relu2<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        clamp_scale: f32,
        stream: Stream,
    ) -> Result<bool> {
        if rows <= 64 {
            return Ok(false);
        }
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => {
                backend.gemm_fp8_rows_from_relu2(y, x, w, scales, rows, n_rows, k_cols, clamp_scale, stream)
            }
            Self::Fp8Nm { w, scales, n_rows, k_cols } => {
                backend.gemm_fp8_nt_rows_from_relu2(y, x, w, scales, rows, n_rows, k_cols, clamp_scale, stream)
            }
            _ => Ok(false),
        }
    }

    /// Sparse neuron-major W2 decode (`1 <= rows <= 16` gated by `sparse_w2_max_rows()`,
    /// skipping zero neurons via `nz_meta`); falls back cleanly to dense `matmul_rows` above
    /// the threshold or for non-`Fp8Nm` weights.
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
            Self::Fp8Nm { w, scales, n_rows, k_cols }
                if (1..=16).contains(&rows) && rows <= sparse_w2_max_rows() =>
            {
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
            Self::Bf16 { w, pico12, f32_decode, .. } => {
                let _ = backend.free_device(w);
                if let Some(p) = pico12 {
                    p.free(backend);
                }
                if let Some(wf32) = f32_decode {
                    let _ = backend.free_device(wf32);
                }
            }
            Self::F32 { w, .. } => {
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
        let mut p12 = Vec::new();
        let mut segs = Vec::new();
        for &(w, x, y) in items {
            if let NemoChonkLinearWeight::Bf16 {
                n_rows,
                k_cols,
                f32_decode: Some(wf32),
                ..
            } = *w
            {
                segs.push(GemvSegment {
                    w: wf32,
                    row_scales: None,
                    x,
                    y,
                    n_rows,
                    k_cols,
                    is_bf16: false,
                });
                continue;
            }
            if let NemoChonkLinearWeight::Bf16 {
                n_rows,
                k_cols,
                pico12: Some(p),
                ..
            } = *w
            {
                if n_rows % 16 == 0 && k_cols % 32 == 0 {
                    p12.push(p.seg(x, y, n_rows, k_cols));
                    continue;
                }
            }
            segs.push(w.seg(x, y));
        }
        if !p12.is_empty() {
            backend.gemv_multi_bf16_pico12_rows(&p12, 1, stream)?;
        }
        if !segs.is_empty() {
            backend.gemv_multi(&segs, stream)?;
        }
        return Ok(());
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
    let mut bf16_p12 = Vec::new();
    let mut rest_segs = Vec::new();
    let mut rest_items = Vec::new();

    for &(w, x, y) in items {
        if rows <= 16 {
            if let NemoChonkLinearWeight::Bf16 {
                n_rows,
                k_cols,
                f32_decode: Some(wf32),
                ..
            } = *w
            {
                rest_segs.push(GemvSegment {
                    w: wf32,
                    row_scales: None,
                    x,
                    y,
                    n_rows,
                    k_cols,
                    is_bf16: false,
                });
                rest_items.push((w, x, y));
                continue;
            }
            if let NemoChonkLinearWeight::Bf16 {
                n_rows,
                k_cols,
                pico12: Some(p),
                ..
            } = *w
            {
                if n_rows % 16 == 0 && k_cols % 32 == 0 {
                    bf16_p12.push(p.seg(x, y, n_rows, k_cols));
                    continue;
                }
            }
        }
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
        && (!fp8_wmma.is_empty() || !bf16_wmma.is_empty() || !bf16_p12.is_empty())
        && !rest_items.is_empty()
        && rest_segs
            .iter()
            .all(|sg| !sg.is_bf16 && sg.row_scales.is_none());
    if fork_f32 {
        backend.auto_graph_fork(stream);
    }
    if !bf16_p12.is_empty() {
        backend.gemv_multi_bf16_pico12_rows(&bf16_p12, rows, stream)?;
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
            && rows <= 16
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

/// Default per-row candidate buffer cap for Wave 10L-2 Q4 block-64 certified `lm_head` screening.
/// Wave 20F-1: Raised from `8192` -> `65536` (`4.0 MiB` total for 16 rows) to eliminate both FP8
/// (`max 27,634` observed) and BF16 (`max 46,984` observed) sparse overflow storms; any extreme row
/// exceeding `65536` falls through to single-pass batched `*_rescore_overflow_batch`.
pub const NC_LM_HEAD_Q4_CERT_MAX_CAND: usize = 65536;
/// Maximum batch/verify rows supported by Wave 10L-2 Q4 block-64 certified `lm_head` screening.
pub const NC_LM_HEAD_Q4_CERT_MAX_ROWS: usize = 48;

/// Wave 10L-2 0-ULP mathematically certified unsigned Q4 block-64 sidecar for FP8 `lm_head`,
/// plus exact per-row Cauchy-Schwarz residual L2 norms (`q4_row_norms`) and zero-extra-VRAM reuse
/// for greedy MTP draft Q4-32K argmax.
/// Freed unconditionally on drop (`~434.5 MiB` for NemoChonk `V = 262,144, K = 3,072`).
pub struct LmHeadQ4Cert<B: ComputeBackend> {
    backend: Arc<B>,
    pub q4_w: DeviceBuf,
    pub q4_meta: DeviceBuf,
    pub q4_row_norms: DeviceBuf,
    pub cand_ids: DeviceBuf,
    pub cand_count: DeviceBuf,
    pub best_lb_bits: DeviceBuf,
    pub n_rows: usize,
    pub k_cols: usize,
    pub max_cand: usize,
    pub vram_bytes: usize,
    pub draft_q4_enabled: bool,
    /// Uses 0-ULP `lmhead_q4_cert_rows(margin = 0.0)` on greedy `draft_vocab` FP8 `draft_lm_head`
    /// (`SMALLTIDE_MTP_DRAFT_Q4_CERT`, default ON in Dense FP8 mode when `draft_q4` is off).
    pub draft_q4_cert_enabled: bool,
    /// Wave 5D.1: Q2 block-64 Tensor-Core MTP draft screener + deterministic 64-bucket exact rescore.
    pub q2_w: Option<DeviceBuf>,
    pub q2_meta: Option<DeviceBuf>,
    pub q2_buckets: Option<DeviceBuf>,
    pub q2_n_rows: usize,
    pub draft_q2_enabled: bool,
    pub stats_enabled: bool,
    stats_calls: std::sync::atomic::AtomicU64,
    stats_rows: std::sync::atomic::AtomicU64,
    stats_sum_cands: std::sync::atomic::AtomicU64,
    stats_max_cands: std::sync::atomic::AtomicU64,
    stats_overflows: std::sync::atomic::AtomicU64,
}

impl<B: ComputeBackend> LmHeadQ4Cert<B> {
    /// Checks `SMALLTIDE_LM_HEAD_Q4_CERT` (`0` disables with 0 VRAM; `1` forces on; default = `all_resident`).
    pub fn should_enable(all_resident: bool) -> bool {
        match std::env::var("SMALLTIDE_LM_HEAD_Q4_CERT") {
            Ok(v) => match v.trim().to_ascii_lowercase().as_str() {
                "0" | "false" | "off" | "no" => false,
                "1" | "true" | "on" | "yes" => true,
                _ => all_resident,
            },
            Err(_) => all_resident,
        }
    }

    /// Checks `SMALLTIDE_MTP_DRAFT_Q4` (`1` enables 32K Q4 draft reuse; default = `false` to preserve MTP accept length).
    pub fn should_enable_draft_q4() -> bool {
        match std::env::var("SMALLTIDE_MTP_DRAFT_Q4") {
            Ok(v) => matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            ),
            Err(_) => false,
        }
    }

    /// Checks `SMALLTIDE_MTP_DRAFT_Q4_CERT` (`0` disables 0-ULP Q4_CERT on greedy 32K FP8 draft head;
    /// default = `true` when `LmHeadQ4Cert` is built in Dense FP8 mode and `draft_q4` is off).
    pub fn should_enable_draft_q4_cert() -> bool {
        match std::env::var("SMALLTIDE_MTP_DRAFT_Q4_CERT") {
            Ok(v) => !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            ),
            Err(_) => true,
        }
    }

    /// Checks `SMALLTIDE_MTP_DRAFT_Q2` (`0` disables Q2 block-64 TC draft screener + top-64 exact rescore;
    /// default = `true` whenever `draft_q4_cert_enabled` is on).
    pub fn should_enable_draft_q2() -> bool {
        match std::env::var("SMALLTIDE_MTP_DRAFT_Q2") {
            Ok(v) => !matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "0" | "false" | "off" | "no"
            ),
            Err(_) => true,
        }
    }

    /// Checks `SMALLTIDE_LM_HEAD_Q4_STATS` (`1` prints candidate stats every 64 calls; default = `false`).
    pub fn should_enable_stats() -> bool {
        match std::env::var("SMALLTIDE_LM_HEAD_Q4_STATS") {
            Ok(v) => matches!(
                v.trim().to_ascii_lowercase().as_str(),
                "1" | "true" | "on" | "yes"
            ),
            Err(_) => false,
        }
    }

    /// Records candidate counts when `SMALLTIDE_LM_HEAD_Q4_STATS=1` (zero overhead when disabled).
    #[inline]
    pub fn record_stats(&self, rows: usize, stream: Stream) {
        if !self.stats_enabled || rows == 0 {
            return;
        }
        let mut raw = [0u8; NC_LM_HEAD_Q4_CERT_MAX_ROWS * 4];
        let n_bytes = rows.min(NC_LM_HEAD_Q4_CERT_MAX_ROWS) * 4;
        if self
            .backend
            .memcpy_d2h_sync(&mut raw[..n_bytes], self.cand_count.slice(0, n_bytes), 0, stream)
            .is_err()
        {
            return;
        }
        use std::sync::atomic::Ordering;
        let mut sum = 0u64;
        let mut mx = 0u64;
        let mut ov = 0u64;
        let n_rows_read = n_bytes / 4;
        for i in 0..n_rows_read {
            let c = u32::from_le_bytes(raw[i * 4..(i + 1) * 4].try_into().unwrap()) as u64;
            sum += c;
            if c > mx {
                mx = c;
            }
            if c > self.max_cand as u64 {
                ov += 1;
            }
        }
        let calls = self.stats_calls.fetch_add(1, Ordering::Relaxed) + 1;
        let total_rows = self.stats_rows.fetch_add(n_rows_read as u64, Ordering::Relaxed) + n_rows_read as u64;
        let total_sum = self.stats_sum_cands.fetch_add(sum, Ordering::Relaxed) + sum;
        let prev_max = self.stats_max_cands.fetch_max(mx, Ordering::Relaxed);
        let max_seen = prev_max.max(mx);
        let total_ov = self.stats_overflows.fetch_add(ov, Ordering::Relaxed) + ov;
        if calls % 64 == 0 {
            let avg = total_sum as f64 / total_rows.max(1) as f64;
            eprintln!(
                "[lmhead-q4-stats] calls={calls} rows={total_rows} avg_cands={avg:.1} max_cands={max_seen} overflows={total_ov}/{total_rows}"
            );
        }
    }

    pub fn try_build(
        backend: Arc<B>,
        lm_head: &NemoChonkLinearWeight,
        all_resident: bool,
        stream: Stream,
    ) -> Option<Self> {
        if !Self::should_enable(all_resident) {
            return None;
        }
        let (n_rows, k_cols, is_bf16) = match *lm_head {
            NemoChonkLinearWeight::Fp8 { n_rows, k_cols, .. } => {
                if !backend.supports_lmhead_q4_cert() {
                    return None;
                }
                (n_rows, k_cols, false)
            }
            NemoChonkLinearWeight::Bf16 { n_rows, k_cols, .. } => {
                if !backend.supports_lmhead_q4_cert_bf16() {
                    return None;
                }
                (n_rows, k_cols, true)
            }
            _ => return None,
        };
        if n_rows < 65_536 || k_cols < 128 || k_cols % 128 != 0 || k_cols > 8192 {
            return None;
        }
        let q4_w_bytes = n_rows * (k_cols / 2);
        let q4_meta_bytes = n_rows * (k_cols / 64) * 4;
        let q4_row_norms_bytes = n_rows * 8;
        let max_cand = NC_LM_HEAD_Q4_CERT_MAX_CAND;
        let cand_ids_bytes = NC_LM_HEAD_Q4_CERT_MAX_ROWS * max_cand * 4;
        let cand_count_bytes = NC_LM_HEAD_Q4_CERT_MAX_ROWS * 4;
        let best_lb_bytes = (256 + NC_LM_HEAD_Q4_CERT_MAX_ROWS * 64 * 16 + NC_LM_HEAD_Q4_CERT_MAX_ROWS * 8192 * 2).max((6656 + NC_LM_HEAD_Q4_CERT_MAX_ROWS * (k_cols / 2)) * 4);

        let t0 = Instant::now();
        let q4_w = match backend.alloc_device(q4_w_bytes) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[lmhead-q4-cert] skipped (q4_w alloc failed: {e})");
                return None;
            }
        };
        let q4_meta = match backend.alloc_device(q4_meta_bytes) {
            Ok(b) => b,
            Err(e) => {
                let _ = backend.free_device(q4_w);
                eprintln!("[lmhead-q4-cert] skipped (q4_meta alloc failed: {e})");
                return None;
            }
        };
        let q4_row_norms = match backend.alloc_device(q4_row_norms_bytes) {
            Ok(b) => b,
            Err(e) => {
                let _ = backend.free_device(q4_w);
                let _ = backend.free_device(q4_meta);
                eprintln!("[lmhead-q4-cert] skipped (q4_row_norms alloc failed: {e})");
                return None;
            }
        };
        let cand_ids = match backend.alloc_device(cand_ids_bytes) {
            Ok(b) => b,
            Err(e) => {
                let _ = backend.free_device(q4_w);
                let _ = backend.free_device(q4_meta);
                let _ = backend.free_device(q4_row_norms);
                eprintln!("[lmhead-q4-cert] skipped (cand_ids alloc failed: {e})");
                return None;
            }
        };
        let cand_count = match backend.alloc_device(cand_count_bytes) {
            Ok(b) => b,
            Err(e) => {
                let _ = backend.free_device(q4_w);
                let _ = backend.free_device(q4_meta);
                let _ = backend.free_device(q4_row_norms);
                let _ = backend.free_device(cand_ids);
                eprintln!("[lmhead-q4-cert] skipped (cand_count alloc failed: {e})");
                return None;
            }
        };
        let best_lb_bits = match backend.alloc_device(best_lb_bytes) {
            Ok(b) => b,
            Err(e) => {
                let _ = backend.free_device(q4_w);
                let _ = backend.free_device(q4_meta);
                let _ = backend.free_device(q4_row_norms);
                let _ = backend.free_device(cand_ids);
                let _ = backend.free_device(cand_count);
                eprintln!("[lmhead-q4-cert] skipped (best_lb_bits alloc failed: {e})");
                return None;
            }
        };

        let pack_res = match *lm_head {
            NemoChonkLinearWeight::Fp8 { w, scales, .. } => {
                backend.lmhead_q4_cert_pack(q4_w, q4_meta, q4_row_norms, w, scales, n_rows, k_cols, stream)
            }
            NemoChonkLinearWeight::Bf16 { w, .. } => {
                backend.lmhead_q4_cert_pack_bf16(q4_w, q4_meta, q4_row_norms, w, n_rows, k_cols, stream)
            }
            _ => unreachable!(),
        };
        if let Err(e) = pack_res.and_then(|()| backend.sync_stream(stream)) {
            let _ = backend.free_device(q4_w);
            let _ = backend.free_device(q4_meta);
            let _ = backend.free_device(q4_row_norms);
            let _ = backend.free_device(cand_ids);
            let _ = backend.free_device(cand_count);
            let _ = backend.free_device(best_lb_bits);
            eprintln!("[lmhead-q4-cert] skipped (pack failed: {e})");
            return None;
        }

        let mut vram_bytes = q4_w_bytes
            + q4_meta_bytes
            + q4_row_norms_bytes
            + cand_ids_bytes
            + cand_count_bytes
            + best_lb_bytes;
        let draft_q4_enabled = Self::should_enable_draft_q4();
        let draft_q4_cert_enabled = !draft_q4_enabled && Self::should_enable_draft_q4_cert();
        let want_q2 = draft_q4_cert_enabled && Self::should_enable_draft_q2() && k_cols >= 512 && k_cols % 512 == 0;
        let q2_target_rows = crate::mtp::resolve_mtp_draft_vocab(n_rows).min(n_rows) & !7usize;
        let (q2_w, q2_meta, q2_buckets, q2_n_rows, draft_q2_enabled) = if want_q2 && q2_target_rows >= 8 {
            let q2_w_bytes = q2_target_rows * (k_cols / 4);
            let q2_meta_bytes = q2_target_rows * (k_cols / 64) * 4;
            let q2_buckets_bytes = 528 * 8;
            match (
                backend.alloc_device(q2_w_bytes),
                backend.alloc_device(q2_meta_bytes),
                backend.alloc_device(q2_buckets_bytes),
            ) {
                (Ok(bw), Ok(bm), Ok(bb)) => {
                    let pres = match *lm_head {
                        NemoChonkLinearWeight::Bf16 { w, .. } => {
                            backend.lmhead_q2_draft_pack_bf16(bw, bm, w, q2_target_rows, k_cols, stream)
                        }
                        NemoChonkLinearWeight::Fp8 { w, scales, .. } => {
                            backend.lmhead_q2_draft_pack_fp8(bw, bm, w, scales, q2_target_rows, k_cols, stream)
                        }
                        _ => unreachable!(),
                    };
                    if pres.and_then(|()| backend.sync_stream(stream)).is_ok() {
                        vram_bytes += q2_w_bytes + q2_meta_bytes + q2_buckets_bytes;
                        (Some(bw), Some(bm), Some(bb), q2_target_rows, true)
                    } else {
                        let _ = backend.free_device(bw);
                        let _ = backend.free_device(bm);
                        let _ = backend.free_device(bb);
                        (None, None, None, 0, false)
                    }
                }
                (r1, r2, r3) => {
                    if let Ok(b) = r1 { let _ = backend.free_device(b); }
                    if let Ok(b) = r2 { let _ = backend.free_device(b); }
                    if let Ok(b) = r3 { let _ = backend.free_device(b); }
                    (None, None, None, 0, false)
                }
            }
        } else {
            (None, None, None, 0, false)
        };
        let stats_enabled = Self::should_enable_stats();
        let dtype_str = if is_bf16 { "bf16" } else { "fp8" };
        eprintln!(
            "[lmhead-q4-cert] Built v2 block-64 Cauchy-Schwarz sidecar [{n_rows}, {k_cols}] ({dtype_str}) in {:.3}s | VRAM = {:.1} MiB | draft_q4={} | draft_q4_cert={} | draft_q2={}({}) | stats={}",
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0),
            draft_q4_enabled,
            draft_q4_cert_enabled,
            draft_q2_enabled,
            q2_n_rows,
            stats_enabled,
        );
        Some(Self {
            backend,
            q4_w,
            q4_meta,
            q4_row_norms,
            cand_ids,
            cand_count,
            best_lb_bits,
            n_rows,
            k_cols,
            max_cand,
            vram_bytes,
            draft_q4_enabled,
            draft_q4_cert_enabled,
            q2_w,
            q2_meta,
            q2_buckets,
            q2_n_rows,
            draft_q2_enabled,
            stats_enabled,
            stats_calls: std::sync::atomic::AtomicU64::new(0),
            stats_rows: std::sync::atomic::AtomicU64::new(0),
            stats_sum_cands: std::sync::atomic::AtomicU64::new(0),
            stats_max_cands: std::sync::atomic::AtomicU64::new(0),
            stats_overflows: std::sync::atomic::AtomicU64::new(0),
        })
    }
}

impl<B: ComputeBackend> Drop for LmHeadQ4Cert<B> {
    fn drop(&mut self) {
        let _ = self.backend.free_device(self.q4_w);
        let _ = self.backend.free_device(self.q4_meta);
        let _ = self.backend.free_device(self.q4_row_norms);
        let _ = self.backend.free_device(self.cand_ids);
        let _ = self.backend.free_device(self.cand_count);
        let _ = self.backend.free_device(self.best_lb_bits);
        if let Some(b) = self.q2_w { let _ = self.backend.free_device(b); }
        if let Some(b) = self.q2_meta { let _ = self.backend.free_device(b); }
        if let Some(b) = self.q2_buckets { let _ = self.backend.free_device(b); }
    }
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

    /// Loads control/router projections (`gate`, `indexer.wk`, `w_beta`, `w_decay`) in exact FP32
    /// by default (lossless 0-ULP upcast from BF16, single-launch PDL-safe `gemv_multi_f32_few_kw`,
    /// zero `f32_to_bf16_multi` / `xstream_sk` / `splitk_reduce_f32` overhead) unless
    /// `SMALLTIDE_NC_CONTROL_BF16=1` is set or `keep_bf16_default` is true (e.g. `moe.gate` in
    /// `DensePrecision::Bf16`, which uses a `pico12 v2` decode sidecar).
    fn load_linear_control(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        exp_n: usize,
        exp_k: usize,
        keep_bf16_default: bool,
    ) -> Result<NemoChonkLinearWeight> {
        let use_bf16 = match std::env::var("SMALLTIDE_NC_CONTROL_BF16") {
            Ok(v) => v.trim() != "0",
            Err(_) => keep_bf16_default,
        };
        if use_bf16 {
            let (_, _, byte_len, dtype, shape) = st.tensor_meta(name)?;
            if dtype == "BF16" && shape.as_slice() == [exp_n, exp_k] {
                if self.raw_scratch.len() < byte_len {
                    self.raw_scratch.resize(byte_len, 0);
                }
                st.read_tensor_into(name, &mut self.raw_scratch[..byte_len])?;
                let mut w_out = self.upload_raw_scratch_dense(exp_n, exp_k, DensePrecision::Bf16)?;
                // For tiny control projections (`w_decay`, `w_beta`, `indexer.wk`: <= 524K elems,
                // ~24 MiB total across the model), attach a lossless 0-ULP F32 decode-only copy so
                // decode/concurrency (`rows <= 16`) uses single-launch PDL-safe `gemv_multi_f32_few_kw`
                // while prefill (`rows > 16`) keeps native BF16 `gemm_bf16_staged`!
                let n_elem = exp_n * exp_k;
                let want_dual = n_elem <= 524_288
                    && std::env::var("SMALLTIDE_NC_CONTROL_F32_DECODE")
                        .map_or(true, |v| v.trim() != "0");
                if want_dual {
                    let mut f32_buf = vec![0.0f32; n_elem];
                    for (i, ch) in self.raw_scratch[..byte_len].chunks_exact(2).enumerate() {
                        let bits = u16::from_le_bytes([ch[0], ch[1]]);
                        f32_buf[i] = f32::from_bits((bits as u32) << 16);
                    }
                    let bytes = unsafe {
                        std::slice::from_raw_parts(f32_buf.as_ptr() as *const u8, n_elem * 4)
                    };
                    let wf32 = self.upload_bytes(bytes)?;
                    if let NemoChonkLinearWeight::Bf16 { f32_decode, .. } = &mut w_out {
                        *f32_decode = Some(wf32);
                    }
                }
                return Ok(w_out);
            }
        }
        self.load_linear_f32(st, name, exp_n, exp_k)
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
                    pico12: None,
                    f32_decode: None,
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
        keep_control_bf16: bool,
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
            let wk_idx = self.load_linear_control(
                st,
                &format!("{ipfx}.wk.weight"),
                cfg.dsa_head_dim,
                h,
                keep_control_bf16,
            )?;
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
        // On bandwidth-bound unified-memory GPUs (GB10 / DGX Spark, 241 GB/s), keeping
        // the 28+1 `moe.gate` router matrices (`[512, 3072]`) in BF16 saves `88 MiB/step`
        // (`~0.37 ms/step`), whereas discrete high-bandwidth GPUs (RTX PRO 6000, 1.8 TB/s)
        // win by keeping `moe.gate` in F32 (single-launch PDL-safe `gemv_multi_f32_few_kw`,
        // zero `f32_to_bf16_multi` / `splitk_reduce_f32` overhead).
        let is_bw_bound_unified = backend
            .device_info()
            .map(|d| {
                let n = d.device_name.to_ascii_lowercase();
                let a = d.arch_name.to_ascii_lowercase();
                n.contains("gb10") || n.contains("dgx spark") || a.contains("sm_121")
            })
            .unwrap_or(false);
        let keep_gate_bf16 = precision == DensePrecision::Bf16 || is_bw_bound_unified;
        // Wave 20B (B3): On GB10 / DGX Spark (`sm_121`, 241 GB/s UMA), keeping small control
        // projections (`w_decay`, `w_beta`, `indexer.wk`) in native BF16 matches checkpoint
        // precision (0-ULP, zero NVFP4), eliminates `gemm_f32_tf32_smalln` (`~39 ms -> ~5 ms`),
        // skips writing unused `next_a_f32` in `wide_write_read_*` on all 32 GDP blocks (`~-13 ms`),
        // and cuts decode control-weight bytes in half (PDL-safe `splitk_reduce_f32`).
        let keep_control_bf16 = precision == DensePrecision::Bf16 || is_bw_bound_unified;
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
                    let w_decay = up.load_linear_control(
                        &mut st,
                        &format!("{apfx}.w_decay.weight"),
                        cfg.gdp_heads,
                        h,
                        keep_control_bf16,
                    )?;
                    let w_beta = up.load_linear_control(
                        &mut st,
                        &format!("{apfx}.w_beta.weight"),
                        cfg.gdp_heads * cfg.gdp_householder,
                        h,
                        keep_control_bf16,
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
                        keep_control_bf16,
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
                    let gate = up.load_linear_control(
                        &mut st,
                        &format!("{m_pfx}.gate.weight"),
                        cfg.num_experts,
                        h,
                        keep_gate_bf16,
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
                keep_control_bf16,
            )?;
            let shortcut_pre_norm_w =
                up.load_1d_f32(&mut st, &format!("{mpfx}.shortcut_moe_pre_norm.weight"), h)?;
            let gate = up.load_linear_control(
                &mut st,
                &format!("{mpfx}.gate.weight"),
                cfg.num_experts,
                h,
                keep_gate_bf16,
            )?;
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
            let try_pin = |cand_dv: usize| -> Option<((DeviceBuf, PinnedBuf), usize)> {
                let dv_bytes = cand_dv.checked_mul(h)?.checked_mul(2)?;
                if dv_bytes > emb_bytes {
                    return None;
                }
                let (dev, pin) = backend.alloc_host_mapped(dv_bytes).ok()?;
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
                    Some(((dev, pin), cand_dv))
                } else {
                    let _ = backend.free_device(dev);
                    let _ = backend.free_pinned(pin);
                    None
                }
            };
            let dv = crate::mtp::resolve_mtp_draft_vocab(v);
            if let Some((bufs, pinned_dv)) = try_pin(dv) {
                (Some(bufs), pinned_dv)
            } else if dv > 65_536 {
                let fb = dv.min(65_536);
                eprintln!(
                    "[nemochonk-weights] alloc_host_mapped failed for draft_emb_vocab={dv} ({:.2} GiB); falling back to {fb}",
                    (dv * h * 2) as f64 / (1024.0 * 1024.0 * 1024.0),
                );
                match try_pin(fb) {
                    Some((bufs, pinned_dv)) => (Some(bufs), pinned_dv),
                    None => (None, 0),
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

    /// Allocates exact-shape synthetic dense weights directly in GPU VRAM (`~4.02 GiB` FP8)
    /// using a compact 32 MiB pinned staging buffer and a 24 MiB synthetic embedding table
    /// (`< 64 MiB` total host RAM!) so full-architecture benchmarks run on 16 GB-DRAM machines
    /// without needing the 60 GB checkpoint on disk.
    pub fn load_synthetic(
        backend: Arc<B>,
        cfg: &NemoChonkConfig,
        precision: DensePrecision,
        load_mtp: bool,
        stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let h = cfg.hidden_size;
        let v = cfg.vocab_size;

        let mut up = WeightUploader::new(&*backend, stream, 32)?;
        let synth_conn = WideConnCoeffs {
            read_alpha: [0.5, 0.3, 0.2],
            write_gamma: [0.95, 0.95, 0.95],
            write_w: [0.35, 0.35, 0.35],
        };

        let sparse_w2_optin = std::env::var("SMALLTIDE_SPARSE_W2").is_ok_and(|v| v.trim() == "1")
            && precision == DensePrecision::Fp8
            && backend.supports_fp8_sparse_w2();

        // Pre-fill a 32 MiB alternating FP8 pattern once so synthetic uploads run at full PCIe speed (< 1s)!
        let fp8_b0 = f32_to_fp8_e4m3fn(0.125);
        let fp8_b1 = f32_to_fp8_e4m3fn(-0.125);
        let mut alt_pat = vec![0u8; up.staging_cap];
        for (i, b) in alt_pat.iter_mut().enumerate() {
            *b = if (i & 1) == 0 { fp8_b0 } else { fp8_b1 };
        }
        let mut alt_loaded = false;

        let upload_1d_const = |up: &mut WeightUploader<'_, B>, len: usize, val: f32| -> Result<DeviceBuf> {
            let v_f32 = vec![val; len];
            up.upload_f32_slice(&v_f32)
        };
        let upload_linear_f32_synth =
            |up: &mut WeightUploader<'_, B>, n_rows: usize, k_cols: usize, seed: usize| -> Result<NemoChonkLinearWeight> {
                let mut vals = vec![0.0f32; n_rows * k_cols];
                for (i, x) in vals.iter_mut().enumerate() {
                    *x = ((((i * 17 + seed * 31) % 41) as f32) - 20.0) * 0.001;
                }
                let w = up.upload_f32_slice(&vals)?;
                Ok(NemoChonkLinearWeight::F32 { w, n_rows, k_cols })
            };
        let mut upload_linear_quant_synth = |up: &mut WeightUploader<'_, B>,
                                             n_rows: usize,
                                             k_cols: usize,
                                             seed: usize,
                                             neg_bias_for_relu2: bool,
                                             neuron_major: bool|
         -> Result<NemoChonkLinearWeight> {
            match precision {
                DensePrecision::Fp8 => {
                    let total = n_rows * k_cols;
                    let w_dev = up.backend.alloc_device(total)?;
                    up.vram_bytes += total;
                    if !neg_bias_for_relu2 {
                        if !alt_loaded {
                            unsafe {
                                let dst = up.backend.pinned_as_mut_slice(up.staging)?;
                                dst[..up.staging_cap].copy_from_slice(&alt_pat);
                            }
                            alt_loaded = true;
                        }
                        let mut off = 0usize;
                        while off < total {
                            let take = (total - off).min(up.staging_cap);
                            up.backend
                                .memcpy_h2d_async(w_dev, off, up.staging, 0, take, up.stream)?;
                            off += take;
                        }
                        up.backend.sync_stream(up.stream)?;
                    } else {
                        alt_loaded = false;
                        let mut off = 0usize;
                        while off < total {
                            let take = (total - off).min(up.staging_cap);
                            unsafe {
                                let dst = up.backend.pinned_as_mut_slice(up.staging)?;
                                let mut p = 0usize;
                                while p < take {
                                    let r = (off + p) / k_cols;
                                    let row_rem = k_cols - ((off + p) % k_cols);
                                    let span = row_rem.min(take - p);
                                    let active = (r + seed) % 7 == 0;
                                    let byte = if active {
                                        f32_to_fp8_e4m3fn(0.25)
                                    } else {
                                        f32_to_fp8_e4m3fn(-0.25)
                                    };
                                    dst[p..p + span].fill(byte);
                                    p += span;
                                }
                            }
                            up.backend
                                .memcpy_h2d_async(w_dev, off, up.staging, 0, take, up.stream)?;
                            up.backend.sync_stream(up.stream)?;
                            off += take;
                        }
                    }
                    alt_loaded = false;
                    let scales = vec![0.02f32; n_rows];
                    let s_dev = up.upload_f32_slice(&scales)?;
                    if neuron_major && n_rows % 16 == 0 && k_cols % 32 == 0 {
                        Ok(NemoChonkLinearWeight::Fp8Nm {
                            w: w_dev,
                            scales: s_dev,
                            n_rows,
                            k_cols,
                        })
                    } else {
                        Ok(NemoChonkLinearWeight::Fp8 {
                            w: w_dev,
                            scales: s_dev,
                            n_rows,
                            k_cols,
                        })
                    }
                }
                DensePrecision::Bf16 => {
                    alt_loaded = false;
                    let total_bytes = n_rows * k_cols * 2;
                    let w_dev = up.backend.alloc_device(total_bytes)?;
                    up.vram_bytes += total_bytes;
                    let mut off = 0usize;
                    while off < total_bytes {
                        let take = (total_bytes - off).min(up.staging_cap);
                        unsafe {
                            let dst = up.backend.pinned_as_mut_slice(up.staging)?;
                            let pat = ((0.005f32).to_bits() >> 16) as u16;
                            let lo = (pat & 0xFF) as u8;
                            let hi = (pat >> 8) as u8;
                            for c in dst[..take].chunks_exact_mut(2) {
                                c[0] = lo;
                                c[1] = hi;
                            }
                        }
                        up.backend
                            .memcpy_h2d_async(w_dev, off, up.staging, 0, take, up.stream)?;
                        up.backend.sync_stream(up.stream)?;
                        off += take;
                    }
                    Ok(NemoChonkLinearWeight::Bf16 { w: w_dev, n_rows, k_cols, pico12: None, f32_decode: None })
                }
            }
        };

        let mut blocks = Vec::with_capacity(cfg.blocks.len());
        for (bi, spec) in cfg.blocks.iter().enumerate() {
            let attn_norm_w = upload_1d_const(&mut up, h, 1.0)?;
            let mixer = match spec.mixer {
                NemoChonkMixerKind::Gdp => {
                    let conv_dim = cfg.gdp_conv_dim();
                    let wqkv = upload_linear_quant_synth(&mut up, conv_dim, h, bi * 13 + 1, false, false)?;
                    let wo_gate = upload_linear_quant_synth(&mut up, cfg.gdp_out_dim(), h, bi * 13 + 2, false, false)?;
                    let w_decay = upload_linear_f32_synth(&mut up, cfg.gdp_heads, h, bi * 13 + 3)?;
                    let w_beta = upload_linear_f32_synth(&mut up, cfg.gdp_beta_dim(), h, bi * 13 + 4)?;
                    let conv1d_w = upload_1d_const(&mut up, conv_dim * cfg.gdp_conv_kernel, 0.25)?;
                    let a_log = upload_1d_const(&mut up, cfg.gdp_heads, -2.0)?;
                    let dt_bias = upload_1d_const(&mut up, cfg.gdp_heads, -0.5)?;
                    let o_norm_w = upload_1d_const(&mut up, cfg.gdp_out_dim(), 1.0)?;
                    let wo = upload_linear_quant_synth(&mut up, h, cfg.gdp_out_dim(), bi * 13 + 5, false, false)?;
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
                    let q_dim = cfg.n_q_heads * cfg.head_dim;
                    let kv_dim = cfg.n_kv_heads * cfg.head_dim;
                    let wq = upload_linear_quant_synth(&mut up, q_dim, h, bi * 17 + 1, false, false)?;
                    let wk = upload_linear_quant_synth(&mut up, kv_dim, h, bi * 17 + 2, false, false)?;
                    let wv = upload_linear_quant_synth(&mut up, kv_dim, h, bi * 17 + 3, false, false)?;
                    let wo = upload_linear_quant_synth(&mut up, h, q_dim, bi * 17 + 4, false, false)?;
                    let indexer = if spec.dsa_sharing == NemoChonkDsaSharing::Full {
                        let q_ln_w = upload_1d_const(&mut up, h, 1.0)?;
                        let q_ln_b = upload_1d_const(&mut up, h, 0.0)?;
                        let wq_b = upload_linear_quant_synth(
                            &mut up,
                            cfg.dsa_n_heads * cfg.dsa_head_dim,
                            h,
                            bi * 17 + 5,
                            false,
                            false,
                        )?;
                        let wk_idx = upload_linear_f32_synth(&mut up, cfg.dsa_head_dim, h, bi * 17 + 6)?;
                        let k_ln_w = upload_1d_const(&mut up, cfg.dsa_head_dim, 1.0)?;
                        let k_ln_b = upload_1d_const(&mut up, cfg.dsa_head_dim, 0.0)?;
                        let weights_proj = upload_linear_f32_synth(&mut up, cfg.dsa_n_heads, h, bi * 17 + 7)?;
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
                    NemoChonkMixerWeights::Dsa(NemoChonkDsaWeights { wq, wk, wv, wo, indexer })
                }
            };
            let ffn = match spec.ffn {
                NemoChonkFfnKind::None => NemoChonkFfnWeights::None,
                NemoChonkFfnKind::Dense { .. } => {
                    let ffn_norm_w = upload_1d_const(&mut up, h, 1.0)?;
                    let w1 = upload_linear_quant_synth(&mut up, cfg.dense_inter_size, h, bi * 19 + 1, true, false)?;
                    let w2 = upload_linear_quant_synth(&mut up, h, cfg.dense_inter_size, bi * 19 + 2, false, sparse_w2_optin)?;
                    NemoChonkFfnWeights::Dense(NemoChonkDenseFfnWeights {
                        conn: synth_conn,
                        ffn_norm_w,
                        w1,
                        w2,
                    })
                }
                NemoChonkFfnKind::ShortcutMoe { moe_layer_idx } => {
                    let shortcut_pre_norm_w = upload_1d_const(&mut up, h, 1.0)?;
                    let gate = upload_linear_f32_synth(&mut up, cfg.num_experts, h, bi * 23 + 1)?;
                    let router_biases = upload_1d_const(&mut up, cfg.num_experts, 0.0)?;
                    let down_proj = upload_linear_quant_synth(&mut up, cfg.moe_latent_dim, h, bi * 23 + 2, false, false)?;
                    let routed_norm_w = upload_1d_const(&mut up, cfg.moe_latent_dim, 1.0)?;
                    let up_proj = upload_linear_quant_synth(&mut up, h, cfg.moe_latent_dim, bi * 23 + 3, false, false)?;
                    let ffn_norm_w = upload_1d_const(&mut up, h, 1.0)?;
                    let shared_w1 = upload_linear_quant_synth(&mut up, cfg.moe_intermediate_size, h, bi * 23 + 4, true, false)?;
                    let shared_w2 = upload_linear_quant_synth(&mut up, h, cfg.moe_intermediate_size, bi * 23 + 5, false, sparse_w2_optin)?;
                    NemoChonkFfnWeights::ShortcutMoe(NemoChonkShortcutMoeWeights {
                        moe_layer_idx,
                        shortcut_alpha: [0.5, 0.3, 0.2],
                        shortcut_pre_norm_w,
                        gate,
                        router_biases,
                        down_proj,
                        routed_norm_w,
                        up_proj,
                        ffn_conn: synth_conn,
                        ffn_norm_w,
                        shared_w1,
                        shared_w2,
                    })
                }
            };
            blocks.push(NemoChonkBlockWeights {
                spec: spec.clone(),
                attn_conn: synth_conn,
                attn_norm_w,
                mixer,
                ffn,
            });
        }

        let final_norm_w = upload_1d_const(&mut up, h, 1.0)?;
        let lm_head = upload_linear_quant_synth(&mut up, v, h, 997, false, false)?;

        let mtp = if load_mtp && cfg.has_mtp {
            let q_dim = cfg.n_q_heads * cfg.head_dim;
            let kv_dim = cfg.n_kv_heads * cfg.head_dim;
            let norm_e_w = upload_1d_const(&mut up, h, 1.0)?;
            let norm_h_w = upload_1d_const(&mut up, h, 1.0)?;
            let linear = upload_linear_quant_synth(&mut up, h, 2 * h, 1001, false, false)?;
            let attn_norm_w = upload_1d_const(&mut up, h, 1.0)?;
            let dsa = NemoChonkDsaWeights {
                wq: upload_linear_quant_synth(&mut up, q_dim, h, 1002, false, false)?,
                wk: upload_linear_quant_synth(&mut up, kv_dim, h, 1003, false, false)?,
                wv: upload_linear_quant_synth(&mut up, kv_dim, h, 1004, false, false)?,
                wo: upload_linear_quant_synth(&mut up, h, q_dim, 1005, false, false)?,
                indexer: Some(NemoChonkIndexerWeights {
                    q_ln_w: upload_1d_const(&mut up, h, 1.0)?,
                    q_ln_b: upload_1d_const(&mut up, h, 0.0)?,
                    wq_b: upload_linear_quant_synth(&mut up, cfg.dsa_n_heads * cfg.dsa_head_dim, h, 1006, false, false)?,
                    wk: upload_linear_f32_synth(&mut up, cfg.dsa_head_dim, h, 1007)?,
                    k_ln_w: upload_1d_const(&mut up, cfg.dsa_head_dim, 1.0)?,
                    k_ln_b: upload_1d_const(&mut up, cfg.dsa_head_dim, 0.0)?,
                    weights_proj: upload_linear_f32_synth(&mut up, cfg.dsa_n_heads, h, 1008)?,
                }),
            };
            let shortcut_pre_norm_w = upload_1d_const(&mut up, h, 1.0)?;
            let gate = upload_linear_f32_synth(&mut up, cfg.num_experts, h, 1009)?;
            let router_biases = upload_1d_const(&mut up, cfg.num_experts, 0.0)?;
            let down_proj = upload_linear_quant_synth(&mut up, cfg.moe_latent_dim, h, 1010, false, false)?;
            let routed_norm_w = upload_1d_const(&mut up, cfg.moe_latent_dim, 1.0)?;
            let up_proj = upload_linear_quant_synth(&mut up, h, cfg.moe_latent_dim, 1011, false, false)?;
            let ffn_norm_w = upload_1d_const(&mut up, h, 1.0)?;
            let shared_w1 = upload_linear_quant_synth(&mut up, cfg.moe_intermediate_size, h, 1012, true, false)?;
            let shared_w2 = upload_linear_quant_synth(&mut up, h, cfg.moe_intermediate_size, 1013, false, sparse_w2_optin)?;
            let mtp_final_norm_w = upload_1d_const(&mut up, h, 1.0)?;
            Some(NemoChonkMtpWeights {
                moe_layer_idx: cfg.mtp_moe_layer_idx().unwrap_or(cfg.num_trunk_moe_blocks),
                dsa_layer_idx: cfg.num_dsa_blocks,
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

        // Compact 4096-row synthetic BF16 embedding table (24 MiB RAM instead of 1.50 GiB!).
        let synth_vocab = 4096usize.min(v);
        let mut embed_tokens_bf16 = vec![0u16; synth_vocab * h];
        for r in 0..synth_vocab {
            for d in 0..h {
                let f = ((((r * 131 + d * 17) % 1009) as f32) - 504.0) * 0.002;
                embed_tokens_bf16[r * h + d] = (f.to_bits() >> 16) as u16;
            }
        }
        let (draft_emb_dev, draft_emb_vocab) = if mtp.is_some() && backend.supports_nemochonk_zero_sync_draft() {
            let dv_bytes = synth_vocab * h * 2;
            match backend.alloc_host_mapped(dv_bytes) {
                Ok((dev, pin)) => {
                    let ok = unsafe {
                        backend.pinned_as_mut_slice(pin).map(|dst| {
                            let src = std::slice::from_raw_parts(embed_tokens_bf16.as_ptr() as *const u8, dv_bytes);
                            dst[..dv_bytes].copy_from_slice(src);
                        })
                    };
                    if ok.is_ok() {
                        (Some((dev, pin)), synth_vocab)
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
        };

        eprintln!(
            "[nemochonk-weights] Synthetic 40 blocks{} ({:?}): dense VRAM = {:.2} GiB | compact Host-RAM emb = {:.0} MiB in {:.2}s",
            if mtp.is_some() { " + 1 MTP layer" } else { "" },
            precision,
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            (embed_tokens_bf16.len() * 2) as f64 / (1024.0 * 1024.0),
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
            readout_alpha: [0.5, 0.3, 0.2],
            final_norm_w,
            lm_head,
            mtp,
            vram_bytes,
        })
    }

    /// Wave 14A: Builds lossless 12-bit BF16 (`pico12 v2`) decode-only sidecars for trunk & MTP
    /// dense BF16 projections (incl. `moe.gate`, `dsa.wk/wv`, and 2-palette rescue for dead-neuron
    /// `ReLU²` matrices; excluding `lm_head`, which uses `LmHeadQ4Cert`, and tiny control layers).
    /// Only runs when `precision == DensePrecision::Bf16` and `SMALLTIDE_NC_BF16_PICO12` is enabled
    /// (default ON when `all_resident`).
    pub fn maybe_build_bf16_pico12(&mut self, all_resident: bool, stream: Stream) {
        if self.precision != DensePrecision::Bf16
            || !should_enable_bf16_pico12(all_resident)
            || !self.backend.supports_bf16_pico12()
        {
            return;
        }
        let t0 = Instant::now();
        let backend = Arc::clone(&self.backend);
        let hist_buf = match backend.alloc_device(512 * 4) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("[bf16-pico12] skipped (hist alloc failed: {e})");
                return;
            }
        };
        let mut hist_raw = [0u8; 512 * 4];
        let mut hist = [0u32; 512];

        let mut packed = 0usize;
        let mut rescued_2pal = 0usize;
        let mut eligible = 0usize;
        let mut total_vram = 0usize;
        let mut total_saved = 0usize;
        let mut total_elems = 0u64;
        let mut total_outliers = 0u64;
        let mut max_tile_out = 0u32;
        let mut skipped_tile = 0usize;
        let mut rejected_cap = 0usize;

        let build_lut = |hist_slice: &[u32]| -> ([u8; 16], [u8; 256], usize) {
            // Pick top-14 most frequent nonzero 8-bit exponents (1..=255).
            // `lut[0] = 0` is reserved for exact +-0.0; `lut[15] = 0` is reserved for outlier escape.
            let mut order: Vec<(u32, u8)> = (1u8..=255u8)
                .filter_map(|e| {
                    let c = hist_slice[e as usize];
                    (c > 0).then_some((c, e))
                })
                .collect();
            order.sort_unstable_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

            let mut exp_lut = [0u8; 16];
            let mut exp_to_nib = [15u8; 256];
            for (slot, &(_cnt, exp)) in order.iter().take(14).enumerate() {
                let nib = (slot + 1) as u8;
                exp_lut[nib as usize] = exp;
                exp_to_nib[exp as usize] = nib;
            }

            let mut n_outliers = 0usize;
            for exp in 0..256 {
                if exp_to_nib[exp] == 15 {
                    n_outliers += hist_slice[exp] as usize;
                }
            }
            (exp_lut, exp_to_nib, n_outliers)
        };

        // Packs Palette 0's top-14 exponents into a 32-bit `(mask24 << 8) | base8` argument for
        // `smalltide_bf16_pico12_row_classify_hist` (mode `exp_thresh > 255`).
        // Picks the 24-wide window `[base, base + 23]` covering the maximum Palette-0 weight count.
        let pack_pal0_mask = |hist_slice: &[u32], exp_lut0: &[u8; 16]| -> u32 {
            let mut in_pal = [false; 256];
            let mut any = false;
            for &e in &exp_lut0[1..=14] {
                if e > 0 {
                    in_pal[e as usize] = true;
                    any = true;
                }
            }
            if !any {
                return 107;
            }
            let mut best_base = 1u32;
            let mut best_sum = 0u64;
            for base in 1usize..=232usize {
                let mut sum = 0u64;
                for d in 0..24 {
                    if in_pal[base + d] {
                        sum += hist_slice[base + d] as u64;
                    }
                }
                if sum > best_sum {
                    best_sum = sum;
                    best_base = base as u32;
                }
            }
            let mut mask = 0u32;
            for d in 0..24u32 {
                if in_pal[(best_base + d) as usize] {
                    mask |= 1u32 << d;
                }
            }
            if mask == 0 { 107 } else { (mask << 8) | best_base }
        };

        let packed_size_bytes = |n_elems: usize, has_pal: bool, n_tiles: usize, n_out: usize| -> usize {
            let pal_b = if has_pal {
                (n_tiles * 16).div_ceil(32) * 4
            } else {
                0
            };
            let toff_b = if n_out > 0 { (n_tiles + 1) * 4 } else { 0 };
            n_elems + (n_elems / 2) + pal_b + toff_b + n_out.saturating_mul(6)
        };

        let count_tiles = |w_buf: DeviceBuf,
                               pal_buf: Option<DeviceBuf>,
                               emap0: &[u8; 256],
                               emap1: &[u8; 256],
                               n_rows: usize,
                               k_cols: usize,
                               n_tiles: usize|
         -> Option<(u32, Vec<u32>)> {
            let tcnt = backend.alloc_device(n_tiles * 4).ok()?;
            let mut tc_raw = vec![0u8; n_tiles * 4];
            let ok = backend
                .bf16_pico12_count_tile_outliers(
                    tcnt, pal_buf, emap0, emap1, w_buf, n_rows, k_cols, stream,
                )
                .is_ok()
                && backend.memcpy_d2h_sync(&mut tc_raw, tcnt, 0, stream).is_ok();
            let _ = backend.free_device(tcnt);
            if !ok {
                return None;
            }
            let mut toff_h = vec![0u32; n_tiles + 1];
            let mut mat_max = 0u32;
            for t in 0..n_tiles {
                let c = u32::from_le_bytes(tc_raw[t * 4..(t + 1) * 4].try_into().unwrap());
                mat_max = mat_max.max(c);
                toff_h[t + 1] = toff_h[t] + c;
            }
            Some((mat_max, toff_h))
        };

        let mut pack_one = |weight: &mut NemoChonkLinearWeight| {
            let (w_buf, n_rows, k_cols) = match *weight {
                NemoChonkLinearWeight::Bf16 {
                    w,
                    n_rows,
                    k_cols,
                    pico12: None,
                    ..
                } => (w, n_rows, k_cols),
                _ => return,
            };
            if n_rows < 256 || k_cols < 512 || n_rows * k_cols < 524_288 {
                return;
            }
            if n_rows % 16 != 0 || k_cols % 32 != 0 {
                return;
            }
            eligible += 1;
            let n_elems = n_rows * k_cols;
            let n_tiles = n_rows / 16;
            let raw_bytes = n_elems * 2;
            let max_packed_bytes = (raw_bytes * 9) / 10; // Require >= 10% net DRAM savings.
            const MAX_TILE_1PAL_FAST: u32 = 2048;
            const MAX_TILE_HARD: u32 = 4096;

            if backend.zero_f32(hist_buf, 256, stream).is_err()
                || backend.bf16_pico12_hist(hist_buf, w_buf, n_elems, stream).is_err()
                || backend.memcpy_d2h_sync(&mut hist_raw[..256 * 4], hist_buf, 0, stream).is_err()
            {
                return;
            }
            for i in 0..256 {
                hist[i] = u32::from_le_bytes(hist_raw[i * 4..(i + 1) * 4].try_into().unwrap());
            }

            let (lut1_0, map1_0, out1) = build_lut(&hist[..256]);
            let empty_lut = [0u8; 16];
            let empty_map = [15u8; 256];
            let bytes1 = packed_size_bytes(n_elems, false, n_tiles, out1);
            let mut tile1_info: Option<(u32, Vec<u32>)> = None;

            // Fast path: keep fast 1-pal (`REG:64`) whenever `out1 <= 0.5%`, `max_tile <= 2048`,
            // and net savings >= 10%.
            let mut chosen_2pal = false;
            let mut exp_lut0 = lut1_0;
            let mut exp_to_nib0 = map1_0;
            let mut exp_lut1 = empty_lut;
            let mut exp_to_nib1 = empty_map;
            let mut row_pal_bits: Option<DeviceBuf> = None;
            let mut n_outliers = out1;
            let mut mat_max_tile_out = 0u32;
            let mut toff_h_chosen: Option<Vec<u32>> = None;
            let mut accepted = false;

            if out1 <= n_elems / 200 && bytes1 <= max_packed_bytes {
                if out1 == 0 {
                    accepted = true;
                } else if let Some((mt1, th1)) =
                    count_tiles(w_buf, None, &map1_0, &empty_map, n_rows, k_cols, n_tiles)
                {
                    if mt1 <= MAX_TILE_1PAL_FAST {
                        mat_max_tile_out = mt1;
                        toff_h_chosen = Some(th1);
                        accepted = true;
                    } else {
                        tile1_info = Some((mt1, th1));
                    }
                }
            }

            // Wave 16A: If 1-pal exceeded 0.5% outliers, exceeded `max_tile=2048`, or exceeded 90% bytes,
            // try 2-palette rescue using Palette-0 outlier-mask row classification!
            if !accepted {
                let n_pal_u32 = n_rows.div_ceil(32);
                let pal_mask_arg = pack_pal0_mask(&hist[..256], &lut1_0);
                let mut p2_buf: Option<DeviceBuf> = None;
                let mut p2_ok = false;
                let mut p2_tile_skip = false;
                let mut p2_data: Option<([u8; 16], [u8; 256], [u8; 16], [u8; 256], usize, u32, Vec<u32>)> = None;

                if let Ok(pal_buf) = backend.alloc_device(n_pal_u32 * 4) {
                    let ok_cls = backend.zero_f32(hist_buf, 512, stream).is_ok()
                        && backend.zero_f32(pal_buf, n_pal_u32, stream).is_ok()
                        && backend
                            .bf16_pico12_row_classify_hist(
                                hist_buf, pal_buf, w_buf, n_rows, k_cols, pal_mask_arg, stream,
                            )
                            .is_ok()
                        && backend.memcpy_d2h_sync(&mut hist_raw, hist_buf, 0, stream).is_ok();
                    if ok_cls {
                        for i in 0..512 {
                            hist[i] = u32::from_le_bytes(hist_raw[i * 4..(i + 1) * 4].try_into().unwrap());
                        }
                        let (l0, m0, o0) = build_lut(&hist[..256]);
                        let (l1, m1, o1) = build_lut(&hist[256..]);
                        let out2 = o0 + o1;
                        let bytes2 = packed_size_bytes(n_elems, true, n_tiles, out2);
                        if bytes2 <= max_packed_bytes {
                            if out2 == 0 {
                                p2_ok = true;
                                p2_data = Some((l0, m0, l1, m1, 0, 0, Vec::new()));
                            } else if let Some((mt2, th2)) =
                                count_tiles(w_buf, Some(pal_buf), &m0, &m1, n_rows, k_cols, n_tiles)
                            {
                                if mt2 <= MAX_TILE_HARD {
                                    p2_ok = true;
                                    p2_data = Some((l0, m0, l1, m1, out2, mt2, th2));
                                } else {
                                    p2_tile_skip = true;
                                }
                            }
                        }
                    }
                    if p2_ok {
                        p2_buf = Some(pal_buf);
                    } else {
                        let _ = backend.free_device(pal_buf);
                    }
                }

                // Evaluate 1-pal relaxed fallback if needed.
                let mut p1_ok = false;
                let mut p1_tile_skip = false;
                if bytes1 <= max_packed_bytes {
                    if out1 == 0 {
                        p1_ok = true;
                    } else {
                        if tile1_info.is_none() {
                            tile1_info = count_tiles(w_buf, None, &map1_0, &empty_map, n_rows, k_cols, n_tiles);
                        }
                        if let Some((mt1, _)) = tile1_info.as_ref() {
                            if *mt1 <= MAX_TILE_HARD {
                                p1_ok = true;
                            } else {
                                p1_tile_skip = true;
                            }
                        }
                    }
                }

                let prefer_p2 = if let Some(&(_, _, _, _, out2, mt2, _)) = p2_data.as_ref() {
                    if !p1_ok {
                        true
                    } else {
                        let mt1 = tile1_info.as_ref().map_or(0, |(m, _)| *m);
                        // Pick 2-pal when it cuts outliers by >= 25% or halves worst-tile spike.
                        (out2.saturating_mul(4) < out1.saturating_mul(3))
                            || (mt2.saturating_mul(2) < mt1)
                    }
                } else {
                    false
                };

                if prefer_p2 {
                    if let Some((l0, m0, l1, m1, out2, mt2, th2)) = p2_data {
                        exp_lut0 = l0;
                        exp_to_nib0 = m0;
                        exp_lut1 = l1;
                        exp_to_nib1 = m1;
                        n_outliers = out2;
                        mat_max_tile_out = mt2;
                        toff_h_chosen = (out2 > 0).then_some(th2);
                        row_pal_bits = p2_buf;
                        chosen_2pal = true;
                    }
                } else {
                    if let Some(b) = p2_buf {
                        let _ = backend.free_device(b);
                    }
                    if p1_ok {
                        if let Some((mt1, th1)) = tile1_info {
                            mat_max_tile_out = mt1;
                            toff_h_chosen = Some(th1);
                        }
                    } else {
                        if p1_tile_skip || p2_tile_skip {
                            skipped_tile += 1;
                        } else {
                            rejected_cap += 1;
                        }
                        return;
                    }
                }
            }

            let lo_bytes = match backend.alloc_device(n_elems) {
                Ok(b) => b,
                Err(_) => {
                    if let Some(p) = row_pal_bits { let _ = backend.free_device(p); }
                    return;
                }
            };
            let hi_nibs = match backend.alloc_device(n_elems / 2) {
                Ok(b) => b,
                Err(_) => {
                    let _ = backend.free_device(lo_bytes);
                    if let Some(p) = row_pal_bits { let _ = backend.free_device(p); }
                    return;
                }
            };
            let (tile_off, out_rc, out_val) = if n_outliers > 0 {
                let toff_h = match toff_h_chosen {
                    Some(v) => v,
                    None => {
                        let _ = backend.free_device(lo_bytes);
                        let _ = backend.free_device(hi_nibs);
                        if let Some(p) = row_pal_bits { let _ = backend.free_device(p); }
                        return;
                    }
                };
                let toff_bytes: &[u8] = unsafe {
                    std::slice::from_raw_parts(toff_h.as_ptr() as *const u8, toff_h.len() * 4)
                };
                let toff = match backend.alloc_device(toff_bytes.len()) {
                    Ok(b) => b,
                    Err(_) => {
                        let _ = backend.free_device(lo_bytes);
                        let _ = backend.free_device(hi_nibs);
                        if let Some(p) = row_pal_bits { let _ = backend.free_device(p); }
                        return;
                    }
                };
                let toff_pin = match backend.alloc_pinned(toff_bytes.len().max(4096)) {
                    Ok(p) => p,
                    Err(_) => {
                        let _ = backend.free_device(toff);
                        let _ = backend.free_device(lo_bytes);
                        let _ = backend.free_device(hi_nibs);
                        if let Some(p) = row_pal_bits { let _ = backend.free_device(p); }
                        return;
                    }
                };
                let up_ok = unsafe {
                    backend
                        .pinned_as_mut_slice(toff_pin)
                        .map(|dst| dst[..toff_bytes.len()].copy_from_slice(toff_bytes))
                        .is_ok()
                } && backend
                    .memcpy_h2d_async(toff, 0, toff_pin, 0, toff_bytes.len(), stream)
                    .is_ok()
                    && backend.sync_stream(stream).is_ok();
                let _ = backend.free_pinned(toff_pin);
                if !up_ok {
                    let _ = backend.free_device(toff);
                    let _ = backend.free_device(lo_bytes);
                    let _ = backend.free_device(hi_nibs);
                    if let Some(p) = row_pal_bits { let _ = backend.free_device(p); }
                    return;
                }
                let rc = match backend.alloc_device(n_outliers * 4) {
                    Ok(b) => b,
                    Err(_) => {
                        let _ = backend.free_device(toff);
                        let _ = backend.free_device(lo_bytes);
                        let _ = backend.free_device(hi_nibs);
                        if let Some(p) = row_pal_bits { let _ = backend.free_device(p); }
                        return;
                    }
                };
                let v = match backend.alloc_device(n_outliers * 2) {
                    Ok(b) => b,
                    Err(_) => {
                        let _ = backend.free_device(rc);
                        let _ = backend.free_device(toff);
                        let _ = backend.free_device(lo_bytes);
                        let _ = backend.free_device(hi_nibs);
                        if let Some(p) = row_pal_bits { let _ = backend.free_device(p); }
                        return;
                    }
                };
                (Some(toff), Some(rc), Some(v))
            } else {
                (None, None, None)
            };

            let pack_ok = backend
                .bf16_pico12_pack(
                    lo_bytes,
                    hi_nibs,
                    row_pal_bits,
                    tile_off,
                    out_rc,
                    out_val,
                    &exp_to_nib0,
                    &exp_to_nib1,
                    w_buf,
                    n_rows,
                    k_cols,
                    n_outliers,
                    stream,
                )
                .is_ok();

            if !pack_ok {
                let _ = backend.free_device(lo_bytes);
                let _ = backend.free_device(hi_nibs);
                if let Some(b) = row_pal_bits { let _ = backend.free_device(b); }
                if let Some(b) = tile_off { let _ = backend.free_device(b); }
                if let Some(b) = out_rc { let _ = backend.free_device(b); }
                if let Some(b) = out_val { let _ = backend.free_device(b); }
                return;
            }

            let buf = Bf16Pico12Buf {
                lo_bytes,
                hi_nibs,
                row_pal_bits,
                tile_off,
                out_rc,
                out_val,
                n_outliers,
                exp_lut0,
                exp_lut1,
            };
            total_vram += buf.vram_bytes();
            total_saved += buf.saved_bytes_per_step();
            total_elems += n_elems as u64;
            total_outliers += n_outliers as u64;
            max_tile_out = max_tile_out.max(mat_max_tile_out);
            packed += 1;
            if chosen_2pal {
                rescued_2pal += 1;
            }
            if let NemoChonkLinearWeight::Bf16 { pico12, .. } = weight {
                *pico12 = Some(buf);
            }
        };

        for blk in &mut self.blocks {
            match &mut blk.mixer {
                NemoChonkMixerWeights::Gdp(g) => {
                    pack_one(&mut g.wqkv);
                    pack_one(&mut g.wo_gate);
                    pack_one(&mut g.wo);
                }
                NemoChonkMixerWeights::Dsa(d) => {
                    pack_one(&mut d.wq);
                    pack_one(&mut d.wk);
                    pack_one(&mut d.wv);
                    pack_one(&mut d.wo);
                    if let Some(ref mut idx) = d.indexer {
                        pack_one(&mut idx.wq_b);
                    }
                }
            }
            match &mut blk.ffn {
                NemoChonkFfnWeights::None => {}
                NemoChonkFfnWeights::Dense(df) => {
                    pack_one(&mut df.w1);
                    pack_one(&mut df.w2);
                }
                NemoChonkFfnWeights::ShortcutMoe(m) => {
                    pack_one(&mut m.gate);
                    pack_one(&mut m.down_proj);
                    pack_one(&mut m.up_proj);
                    pack_one(&mut m.shared_w1);
                    pack_one(&mut m.shared_w2);
                }
            }
        }
        if let Some(ref mut m) = self.mtp {
            pack_one(&mut m.linear);
            pack_one(&mut m.dsa.wq);
            pack_one(&mut m.dsa.wk);
            pack_one(&mut m.dsa.wv);
            pack_one(&mut m.dsa.wo);
            if let Some(ref mut idx) = m.dsa.indexer {
                pack_one(&mut idx.wq_b);
            }
            pack_one(&mut m.gate);
            pack_one(&mut m.down_proj);
            pack_one(&mut m.up_proj);
            pack_one(&mut m.shared_w1);
            pack_one(&mut m.shared_w2);
        }

        let _ = backend.sync_stream(stream);
        let _ = backend.free_device(hist_buf);
        self.vram_bytes += total_vram;
        if eligible > 0 {
            let avg_out_pct = if total_elems > 0 {
                (total_outliers as f64 / total_elems as f64) * 100.0
            } else {
                0.0
            };
            eprintln!(
                "[bf16-pico12-v2] Packed {packed}/{eligible} projections ({rescued_2pal} via 2-pal, {skipped_tile} skipped_tile, {rejected_cap} rejected_cap) in {:.2}s | VRAM = {:.0} MiB (saved ~{:.0} MiB/step, avg outliers = {:.4}%, max_tile_out = {max_tile_out})",
                t0.elapsed().as_secs_f64(),
                total_vram as f64 / (1024.0 * 1024.0),
                total_saved as f64 / (1024.0 * 1024.0),
                avg_out_pct,
            );
        }
    }

    /// Converts `token_ids` into contiguous `[token_ids.len(), hidden_size]` FP32 embeddings in host memory.
    #[inline]
    pub fn embed_tokens_into_f32(&self, token_ids: &[u32], out_f32: &mut [f32]) {
        let h = self.hidden_size;
        let v = self.vocab_size;
        let avail = (self.embed_tokens_bf16.len() / h).max(1);
        for (r, &tid) in token_ids.iter().enumerate() {
            let id = if avail < v {
                (tid as usize) % avail
            } else {
                (tid as usize).min(v - 1)
            };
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
