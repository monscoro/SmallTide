//! Dense weight loader for Qwen4-35B-A3B (`RadixArk/Qwen4-35B-A3B-NVFP4` or BF16 checkpoints).
//!
//! Memory layout optimized for BOTH 16 GB cards (RX 9070 XT / RTX 5060 Ti / 5070 Ti) and 96 GB cards:
//! - `embed_tokens [248320, 2048]` stays in **Host RAM (BF16 = 970 MiB, 0 GiB VRAM)** — single row
//!   lookup is 4 KB (< 1 us) and saves nearly 1 GiB of precious VRAM on 16 GB cards!
//! - All 40 layers' dense weights (`hyper_connections`, `linear_attn`, `self_attn`, `shared_expert`,
//!   `ple.key_proj/value_proj`, `lm_head`) can be loaded as **FP8 E4M3FN row-scaled** (`2.21 GiB` VRAM)
//!   or **native BF16** (`4.49 GiB` VRAM), selectable via `DensePrecision`!
//! - All 40 MoE routers (`mlp.gate.weight [256, 2048]`) + `shared_expert_gate [1, 2048]` + norms +
//!   `A_log` + `dt_bias` + conv1d weights stay in exact **FP32** (~85 MiB total)!

use crate::config::{Qwen4Config, Qwen4LayerKind};
use crate::packer::ShardedSafetensors;
use smalltide_core::backend::{GemvSegment, Nvfp4GemvSegment};
use smalltide_core::{ComputeBackend, DeviceBuf, PinnedBuf, Result, SmallTideError, Stream};
use smalltide_io::quant::{bf16_to_f32, f32_to_bf16, f32_to_fp8_e4m3fn};
use smalltide_io::safetensors::inspect_safetensors_header;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DensePrecision {
    /// Per-row FP8 E4M3FN (~2.21 GiB VRAM total — ideal for 16 GB cards & fast bandwidth!).
    Fp8,
    /// Native BF16 (~4.49 GiB VRAM total — zero quantization error on dense projections).
    Bf16,
}

/// Linear weight stored in GPU VRAM (either FP8 E4M3FN + f32 row scales, or BF16, or F32).

/// Wave 13B.2: MXFP8 prefill weight copy (E4M3 data + 128x4 swizzled UE8M0 block-32 scales).
#[derive(Clone, Copy)]
pub struct Qwen4Mxfp8Weight {
    pub w: DeviceBuf,
    pub sf: DeviceBuf,
    pub n_rows: usize,
    pub k_cols: usize,
}

impl Qwen4Mxfp8Weight {
    pub fn free<B: ComputeBackend>(&self, backend: &B) {
        let _ = backend.free_device(self.w);
        let _ = backend.free_device(self.sf);
    }
}


/// Track B (Wave 15-Stage 3): selective zero-duplication NVFP4 dense projection config.
/// Controlled by `SMALLTIDE_NVFP4_DENSE` (comma-separated: `off`, `dflash2`, `shared`, `hc`,
/// `gdn_out`, `gdn_z`, `gdn_qkv`, `all`) and optional layer bounds:
/// `SMALLTIDE_NVFP4_HC_RANGE=1..=38`, `SMALLTIDE_NVFP4_GDN_RANGE=0..=39`.
#[derive(Debug, Clone, Copy)]
pub struct Nvfp4DenseConfig {
    pub dflash2: bool,
    pub shared: bool,
    pub hc: bool,
    pub gdn_out: bool,
    pub gdn_z: bool,
    pub gdn_qkv: bool,
    pub hc_min: usize,
    pub hc_max: usize,
    pub gdn_min: usize,
    pub gdn_max: usize,
    pub gout_min: usize,
    pub gout_max: usize,
    pub gz_min: usize,
    pub gz_max: usize,
    pub gqkv_min: usize,
    pub gqkv_max: usize,
    pub sh_min: usize,
    pub sh_max: usize,
}

impl Nvfp4DenseConfig {
    pub fn off() -> Self {
        Self {
            dflash2: false, shared: false, hc: false,
            gdn_out: false, gdn_z: false, gdn_qkv: false,
            hc_min: 1, hc_max: 38, gdn_min: 0, gdn_max: 39,
            gout_min: 0, gout_max: 39, gz_min: 0, gz_max: 39,
            gqkv_min: 0, gqkv_max: 39, sh_min: 0, sh_max: 39,
        }
    }

    pub fn from_env() -> Self {
        Self::from_env_with_default_dflash2(true)
    }

    pub fn from_env_for_backend<B: ComputeBackend + ?Sized>(backend: &B) -> Self {
        Self::from_env_with_default_dflash2(!backend.is_wide_discrete_gpu())
    }

    pub fn from_env_with_default_dflash2(default_dflash2: bool) -> Self {
        let mut cfg = Self::off();
        let raw = std::env::var("SMALLTIDE_NVFP4_DENSE").unwrap_or_else(|_| {
            if default_dflash2 {
                "dflash2".to_string()
            } else {
                "off".to_string()
            }
        });
        for tok in raw.split(',').map(|s| s.trim().to_ascii_lowercase()) {
            match tok.as_str() {
                "" | "off" | "none" | "0" => {}
                "all" => {
                    cfg.dflash2 = true; cfg.shared = true; cfg.hc = true;
                    cfg.gdn_out = true; cfg.gdn_z = true; cfg.gdn_qkv = true;
                }
                "dflash2" | "df2" => cfg.dflash2 = true,
                "shared" | "sh" => cfg.shared = true,
                "hc" => cfg.hc = true,
                "gdn_out" => cfg.gdn_out = true,
                "gdn_z" => cfg.gdn_z = true,
                "gdn_qkv" => cfg.gdn_qkv = true,
                "gdn" => { cfg.gdn_out = true; cfg.gdn_z = true; cfg.gdn_qkv = true; }
                _ => {}
            }
        }
        let parse_range = |var: &str, def_lo: usize, def_hi: usize| -> (usize, usize) {
            if let Ok(s) = std::env::var(var) {
                let t = s.trim();
                if let Some((a, b)) = t.split_once("..=").or_else(|| t.split_once('-')).or_else(|| t.split_once("..")) {
                    if let (Ok(lo), Ok(hi)) = (a.trim().parse::<usize>(), b.trim().parse::<usize>()) {
                        return (lo, hi);
                    }
                }
            }
            (def_lo, def_hi)
        };
        let (hlo, hhi) = parse_range("SMALLTIDE_NVFP4_HC_RANGE", 1, 38);
        let (glo, ghi) = parse_range("SMALLTIDE_NVFP4_GDN_RANGE", 0, 39);
        let (olo, ohi) = parse_range("SMALLTIDE_NVFP4_GOUT_RANGE", glo, ghi);
        let (zlo, zhi) = if std::env::var("SMALLTIDE_NVFP4_GDN_RANGE").is_ok() {
            parse_range("SMALLTIDE_NVFP4_GZ_RANGE", glo, ghi)
        } else {
            parse_range("SMALLTIDE_NVFP4_GZ_RANGE", 8, 32)
        };
        let (qlo, qhi) = if std::env::var("SMALLTIDE_NVFP4_GDN_RANGE").is_ok() {
            parse_range("SMALLTIDE_NVFP4_GQKV_RANGE", glo, ghi)
        } else {
            parse_range("SMALLTIDE_NVFP4_GQKV_RANGE", 8, 32)
        };
        let (slo, shi) = parse_range("SMALLTIDE_NVFP4_SH_RANGE", 0, 39);
        cfg.hc_min = hlo; cfg.hc_max = hhi;
        cfg.gdn_min = glo; cfg.gdn_max = ghi;
        cfg.gout_min = olo; cfg.gout_max = ohi;
        cfg.gz_min = zlo; cfg.gz_max = zhi;
        cfg.gqkv_min = qlo; cfg.gqkv_max = qhi;
        cfg.sh_min = slo; cfg.sh_max = shi;
        cfg
    }

    #[inline]
    pub fn any(&self) -> bool {
        self.dflash2 || self.shared || self.hc || self.gdn_out || self.gdn_z || self.gdn_qkv
    }

    #[inline]
    pub fn hc_layer(&self, l: usize) -> bool {
        self.hc && l >= self.hc_min && l <= self.hc_max
    }

    #[inline]
    pub fn gdn_layer(&self, l: usize) -> bool {
        l >= self.gdn_min && l <= self.gdn_max
    }

    #[inline]
    pub fn gout_layer(&self, l: usize) -> bool {
        self.gdn_out && l >= self.gout_min && l <= self.gout_max
    }

    #[inline]
    pub fn gz_layer(&self, l: usize) -> bool {
        self.gdn_z && l >= self.gz_min && l <= self.gz_max
    }

    #[inline]
    pub fn gqkv_layer(&self, l: usize) -> bool {
        self.gdn_qkv && l >= self.gqkv_min && l <= self.gqkv_max
    }

    #[inline]
    pub fn sh_layer(&self, l: usize) -> bool {
        self.shared && l >= self.sh_min && l <= self.sh_max
    }
}

#[inline]
fn nvfp4_e4m3_encode_pos(f: f32) -> u8 {
    if !(f > 0.0) { return 0; }
    if f >= 448.0 { return 0x7E; }
    if f < 0.015625 {
        return (f * 512.0).round_ties_even() as u8;
    }
    let e = ((f.to_bits() >> 23) & 0xFF) as i32 - 127;
    let inv = f32::from_bits(((127 - e) as u32) << 23);
    let mant = f * inv;
    let m = ((mant - 1.0) * 8.0).round_ties_even() as u32;
    let code = (((e + 7) as u32) << 3) + m;
    code.min(0x7E) as u8
}

#[inline]
fn nvfp4_e4m3_decode_pos(c: u8) -> f32 {
    let cu = c as u32;
    let e = cu >> 3;
    let m = cu & 7;
    if e == 0 {
        (m as f32) * 0.001953125
    } else {
        f32::from_bits(((e + 120) << 23) | (m << 20))
    }
}

#[inline]
fn nvfp4_e2m1_code(a: f32) -> u8 {
    ((a > 0.25) as u8) + ((a >= 0.75) as u8) + ((a > 1.25) as u8)
        + ((a >= 1.75) as u8) + ((a > 2.5) as u8) + ((a >= 3.5) as u8)
        + ((a > 5.0) as u8)
}

#[inline]
fn nvfp4_e2m1_val(code: u8) -> f32 {
    ((0xC864_3210u32 >> ((code as u32) << 2)) & 0xF) as f32 * 0.5
}

/// 16-thread parallel CPU NVFP4 quantizer (linear row-major `[n_rows, k_cols/2]` nibbles,
/// `[n_rows, k_cols/16]` E4M3FN scales, per-row `row_outer[n_rows]` f32, dual-candidate c6/c4 L1-optimal).
pub fn quantize_raw_to_nvfp4_rowmajor(
    raw: &[u8],
    is_bf16: bool,
    n_rows: usize,
    k_cols: usize,
) -> (Vec<u8>, Vec<u8>, Vec<f32>) {
    assert_eq!(k_cols % 64, 0, "NVFP4 dense k_cols must be a multiple of 64");
    let w_stride = k_cols / 2;
    let s_stride = k_cols / 16;
    static QMODE: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    let elem_bytes = if is_bf16 { 2 } else { 4 };
    let mut w_q = vec![0u8; n_rows * w_stride];
    let mut w_s = vec![0u8; n_rows * s_stride];
    let mut row_outer = vec![0.0f32; n_rows];

    let n_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(8)
        .min(16)
        .min(n_rows.max(1));
    let chunk = n_rows.div_ceil(n_threads);
    std::thread::scope(|scope| {
        let mut q_rest = w_q.as_mut_slice();
        let mut s_rest = w_s.as_mut_slice();
        let mut o_rest = row_outer.as_mut_slice();
        let mut r0 = 0usize;
        while r0 < n_rows {
            let take = chunk.min(n_rows - r0);
            let (q_blk, q_nxt) = q_rest.split_at_mut(take * w_stride);
            let (s_blk, s_nxt) = s_rest.split_at_mut(take * s_stride);
            let (o_blk, o_nxt) = o_rest.split_at_mut(take);
            q_rest = q_nxt; s_rest = s_nxt; o_rest = o_nxt;
            let src_blk = &raw[r0 * k_cols * elem_bytes..(r0 + take) * k_cols * elem_bytes];
            scope.spawn(move || {
                for lr in 0..take {
                    let src_row = &src_blk[lr * k_cols * elem_bytes..(lr + 1) * k_cols * elem_bytes];
                    let dst_q = &mut q_blk[lr * w_stride..(lr + 1) * w_stride];
                    let dst_s = &mut s_blk[lr * s_stride..(lr + 1) * s_stride];
                    let mut amax = 0.0f32;
                    if is_bf16 {
                        for c in 0..k_cols {
                            let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                            amax = amax.max(v.abs());
                        }
                    } else {
                        for c in 0..k_cols {
                            let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                            amax = amax.max(v.abs());
                        }
                    }
                    let outer = (amax * (1.0 / 2688.0)).max(1e-12);
                    let inv_outer = 1.0 / outer;
                    o_blk[lr] = outer;
                    for b in 0..s_stride {
                        let mut a = [0.0f32; 16];
                        let mut sgn = [0u8; 16];
                        let mut bmax = 0.0f32;
                        for i in 0..16 {
                            let c = b * 16 + i;
                            let v = if is_bf16 {
                                bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]))
                            } else {
                                f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap())
                            };
                            let av = v.abs();
                            a[i] = av;
                            sgn[i] = ((v.to_bits() >> 31) as u8) << 3;
                            bmax = bmax.max(av);
                        }
                        let qmode = *QMODE.get_or_init(|| {
                            match std::env::var("SMALLTIDE_NVFP4_QMODE").ok().as_deref().map(|v| v.trim().to_ascii_lowercase()).as_deref() {
                                Some("l1") => 0u8,
                                Some("mse") => 1u8,
                                _ => 2u8,
                            }
                        });
                        if qmode == 0 {
                            let c6 = nvfp4_e4m3_encode_pos(bmax * (1.0 / 6.0) * inv_outer);
                            let c4 = nvfp4_e4m3_encode_pos(bmax * 0.25 * inv_outer);
                            let s6 = nvfp4_e4m3_decode_pos(c6) * outer;
                            let s4 = nvfp4_e4m3_decode_pos(c4) * outer;
                            let r6 = if s6 > 0.0 { 1.0 / s6 } else { 0.0 };
                            let r4 = if s4 > 0.0 { 1.0 / s4 } else { 0.0 };
                            let (mut e6, mut e4) = (0.0f32, 0.0f32);
                            let (mut pk6, mut pk4) = ([0u8; 8], [0u8; 8]);
                            for i in 0..16 {
                                let k6 = nvfp4_e2m1_code(a[i] * r6);
                                let k4 = nvfp4_e2m1_code(a[i] * r4);
                                e6 += (a[i] - nvfp4_e2m1_val(k6) * s6).abs();
                                e4 += (a[i] - nvfp4_e2m1_val(k4) * s4).abs();
                                let b6 = k6 | sgn[i];
                                let b4 = k4 | sgn[i];
                                if i & 1 == 0 { pk6[i >> 1] |= b6; pk4[i >> 1] |= b4; }
                                else { pk6[i >> 1] |= b6 << 4; pk4[i >> 1] |= b4 << 4; }
                            }
                            let use4 = e4 < e6;
                            dst_q[b * 8..b * 8 + 8].copy_from_slice(if use4 { &pk4 } else { &pk6 });
                            dst_s[b] = if use4 { c4 } else { c6 };
                        } else {
                            let c_ref = nvfp4_e4m3_encode_pos(bmax * (1.0 / 6.0) * inv_outer);
                            let (lo_d, hi_d) = if qmode == 2 { (-6i32, 10i32) } else { (-2i32, 7i32) };
                            let c_lo = (c_ref as i32 + lo_d).max(0) as u8;
                            let c_hi = (c_ref as i32 + hi_d).min(0x7E) as u8;
                            let mut best_err = f32::INFINITY;
                            let mut best_c = c_ref;
                            let mut best_pk = [0u8; 8];
                            for cc in c_lo..=c_hi {
                                let sc = nvfp4_e4m3_decode_pos(cc) * outer;
                                let rc = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                                let mut err = 0.0f32;
                                let mut pk = [0u8; 8];
                                for i in 0..16 {
                                    let k = nvfp4_e2m1_code(a[i] * rc);
                                    let d = a[i] - nvfp4_e2m1_val(k) * sc;
                                    err += d * d;
                                    let byte = k | sgn[i];
                                    if i & 1 == 0 { pk[i >> 1] |= byte; }
                                    else { pk[i >> 1] |= byte << 4; }
                                }
                                if err < best_err {
                                    best_err = err;
                                    best_c = cc;
                                    best_pk = pk;
                                }
                            }
                            dst_q[b * 8..b * 8 + 8].copy_from_slice(&best_pk);
                            dst_s[b] = best_c;
                        }
                    }
                }
            });
            r0 += take;
        }
    });
    (w_q, w_s, row_outer)
}

pub enum Qwen4LinearWeight {
    Fp8 {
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
    Nvfp4 {
        w: DeviceBuf,
        scales: DeviceBuf,
        row_outer: DeviceBuf,
        n_rows: usize,
        k_cols: usize,
    },
}

impl Qwen4LinearWeight {
    #[inline]
    pub fn dims(&self) -> (usize, usize) {
        match *self {
            Self::Fp8 { n_rows, k_cols, .. }
            | Self::Bf16 { n_rows, k_cols, .. }
            | Self::F32 { n_rows, k_cols, .. }
            | Self::Nvfp4 { n_rows, k_cols, .. } => (n_rows, k_cols),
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
            Self::Nvfp4 { .. } => panic!("Qwen4LinearWeight::seg() called on Nvfp4 weight; use nvfp4_seg()/matmul_multi_rows()"),
        }
    }

    #[inline]
    pub fn is_nvfp4(&self) -> bool {
        matches!(self, Self::Nvfp4 { .. })
    }

    #[inline]
    pub fn is_fp8(&self) -> bool {
        matches!(self, Self::Fp8 { .. })
    }

    #[inline]
    pub fn is_bf16(&self) -> bool {
        matches!(self, Self::Bf16 { .. })
    }

    #[inline]
    pub fn nvfp4_seg(&self, x: DeviceBuf, y: DeviceBuf, y_bf16: bool) -> Nvfp4GemvSegment {
        match *self {
            Self::Nvfp4 { w, scales, row_outer, n_rows, k_cols } => Nvfp4GemvSegment {
                w, scales, row_outer, x, y, n_rows, k_cols, y_stride: n_rows, y_bf16,
            },
            _ => panic!("nvfp4_seg() called on non-Nvfp4 weight"),
        }
    }

    pub fn n_rows(&self) -> usize {
        match *self {
            Self::Fp8 { n_rows, .. } | Self::Bf16 { n_rows, .. } | Self::F32 { n_rows, .. } | Self::Nvfp4 { n_rows, .. } => n_rows,
        }
    }

    pub fn k_cols(&self) -> usize {
        match *self {
            Self::Fp8 { k_cols, .. } | Self::Bf16 { k_cols, .. } | Self::F32 { k_cols, .. } | Self::Nvfp4 { k_cols, .. } => k_cols,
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
        self.matmul_rows_prefix(backend, y, x, rows, self.n_rows(), stream)
    }

    /// Computes `y = W[0..nv, :] @ x^T` for a contiguous row prefix `nv <= n_rows` (zero copy!).
    /// Used by DFlash2's lossless `draft_vocab` optimization to score only the leading BPE rows
    /// while target verification still scores the full vocabulary!
    pub fn matmul_rows_prefix<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        x: DeviceBuf,
        rows: usize,
        prefix_n_rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => {
                let nv = prefix_n_rows.min(n_rows);
                let w_sub = w.slice(0, nv * k_cols);
                let s_sub = scales.slice(0, nv * 4);
                if rows == 1 {
                    backend.gemv_fp8(y, x, w_sub, s_sub, nv, k_cols, stream)
                } else if rows <= 48 {
                    backend.gemm_fp8_rows_decode(y, x, w_sub, s_sub, rows, nv, k_cols, stream)
                } else {
                    backend.gemm_fp8_rows(y, x, w_sub, s_sub, rows, nv, k_cols, stream)
                }
            }
            Self::Bf16 { w, n_rows, k_cols } => {
                let nv = prefix_n_rows.min(n_rows);
                let w_sub = w.slice(0, nv * k_cols * 2);
                if rows == 1 {
                    backend.gemv_bf16(y, x, w_sub, nv, k_cols, stream)
                } else {
                    backend.gemm_bf16_rows(y, x, w_sub, rows, nv, k_cols, stream)
                }
            }
            Self::F32 { w, n_rows, k_cols } => {
                let nv = prefix_n_rows.min(n_rows);
                let w_sub = w.slice(0, nv * k_cols * 4);
                if rows == 1 {
                    backend.gemv_f32(y, x, w_sub, nv, k_cols, stream)
                } else {
                    backend.gemm_f32_rows(y, x, w_sub, rows, nv, k_cols, stream)
                }
            }
            Self::Nvfp4 { w, scales, row_outer, n_rows, k_cols } => {
                let nv = prefix_n_rows.min(n_rows);
                let sg = Nvfp4GemvSegment {
                    w: w.slice(0, nv * (k_cols / 2)),
                    scales: scales.slice(0, nv * (k_cols / 16)),
                    row_outer: row_outer.slice(0, nv * 4),
                    x, y, n_rows: nv, k_cols, y_stride: nv, y_bf16: false,
                };
                let ok = backend.nvfp4_dense_multi_rows(&[sg], rows, false, stream)?;
                if !ok {
                    return Err(SmallTideError::InvalidModel(format!("NVFP4 dense kernel unavailable for rows={rows} n={nv} k={k_cols}")));
                }
                Ok(())
            }
        }
    }

    /// Fused `y = W @ (silu(g) * u)`: uses fused `gemm_fp8_swiglu_rows` on FP8 weights (`rows <= 8`)
    /// to eliminate standalone `silu_mul` launches + DRAM round-trips!
    pub fn matmul_swiglu_rows<B: ComputeBackend>(
        &self,
        backend: &B,
        y: DeviceBuf,
        g: DeviceBuf,
        u: DeviceBuf,
        rows: usize,
        stream: Stream,
    ) -> Result<()> {
        match *self {
            Self::Fp8 { w, scales, n_rows, k_cols } => {
                backend.gemm_fp8_swiglu_rows(y, g, u, w, scales, rows, n_rows, k_cols, stream)
            }
            Self::Bf16 { k_cols, .. } | Self::F32 { k_cols, .. } | Self::Nvfp4 { k_cols, .. } => {
                backend.silu_mul(g, g, u, rows * k_cols, stream)?;
                self.matmul_rows(backend, y, g, rows, stream)
            }
        }
    }

    fn free<B: ComputeBackend>(&self, backend: &B) {
        match *self {
            Self::Fp8 { w, scales, .. } => {
                let _ = backend.free_device(w);
                let _ = backend.free_device(scales);
            }
            Self::Bf16 { w, .. } | Self::F32 { w, .. } => {
                let _ = backend.free_device(w);
            }
            Self::Nvfp4 { w, scales, row_outer, .. } => {
                let _ = backend.free_device(w);
                let _ = backend.free_device(scales);
                let _ = backend.free_device(row_outer);
            }
        }
    }
}

/// Batched multi-projection helper:
/// - For `rows == 1`: fuses ALL segments (FP8/BF16 + F32) into 1 `gemv_multi` launch.
/// - For `rows >= 2`: groups tensor-core-eligible FP8/BF16 segments (`n_rows % 16 == 0 && k_cols % 32 == 0`)
///   into a dedicated `gemv_multi_rows` call so DFlash2 verify (`rows = 8`) & prefill hit full WMMA
///   Tensor Cores on both Blackwell and RDNA 4, while tiny F32 segments (`in_proj_a/b`, `hc.inject`,
///   `router_w`, `shared_expert_gate`) run together without disabling WMMA for the big matrices!
pub fn matmul_multi_rows<B: ComputeBackend>(
    backend: &B,
    items: &[(&Qwen4LinearWeight, DeviceBuf, DeviceBuf)], // (weight, x, y)
    rows: usize,
    stream: Stream,
) -> Result<()> {
    let has_nvfp4 = items.iter().any(|(w, _, _)| w.is_nvfp4());
    if has_nvfp4 {
        let mut nv_groups: Vec<(DeviceBuf, usize, Vec<Nvfp4GemvSegment>)> = Vec::new();
        let mut non_nv: Vec<(&Qwen4LinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        for &(w, x, y) in items {
            if w.is_nvfp4() {
                let sg = w.nvfp4_seg(x, y, false);
                if let Some(grp) = nv_groups.iter_mut().find(|g| g.0 == x && g.1 == sg.k_cols && g.2.len() < 4) {
                    grp.2.push(sg);
                } else {
                    nv_groups.push((x, sg.k_cols, vec![sg]));
                }
            } else {
                non_nv.push((w, x, y));
            }
        }
        for (_, _, segs) in nv_groups {
            let ok = backend.nvfp4_dense_multi_rows(&segs, rows, false, stream)?;
            if !ok {
                return Err(SmallTideError::InvalidModel(format!("NVFP4 dense multi failed for rows={rows}")));
            }
        }
        if non_nv.is_empty() {
            return Ok(());
        }
        return matmul_multi_rows(backend, &non_nv, rows, stream);
    }
    if rows == 1 {
        let mut segs = Vec::with_capacity(items.len());
        for &(w, x, y) in items {
            segs.push(w.seg(x, y));
        }
        return backend.gemv_multi(&segs, stream);
    }

    if rows > 64 {
        // Group FP8 projections sharing the exact same `x` input into ONE `gemm_fp8_multi_rows` call
        // so `x -> FP16` conversion runs ONCE instead of 2-4x per subblock!
        let mut fp8_groups: Vec<(DeviceBuf, usize, Vec<(DeviceBuf, DeviceBuf, DeviceBuf, usize)>)> = Vec::new();
        let mut others: Vec<(&Qwen4LinearWeight, DeviceBuf, DeviceBuf)> = Vec::new();
        for &(w, x, y) in items {
            if let Qwen4LinearWeight::Fp8 { w: wbuf, scales, n_rows, k_cols } = *w {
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

    if !fp8_wmma.is_empty() {
        backend.gemv_multi_rows(&fp8_wmma, rows, stream)?;
    }
    if !bf16_wmma.is_empty() {
        backend.gemv_multi_rows(&bf16_wmma, rows, stream)?;
    }
    if !rest_items.is_empty() {
        if rest_segs.len() > 1 && rows <= 48 && rest_segs.iter().all(|sg| !sg.is_bf16 && sg.row_scales.is_none() && sg.k_cols % 4 == 0) {
            // Fuses F32 pairs (`in_proj_a + in_proj_b`, `shared_expert_gate + router_w`) into 1 zero-SMEM launch!
            backend.gemv_multi_rows(&rest_segs, rows, stream)?;
        } else {
            for (w, x, y) in rest_items {
                w.matmul_rows(backend, y, x, rows, stream)?;
            }
        }
    }
    Ok(())
}

/// Hyper-Connection GatedResidual weights (`attn_hyper_connection`, `mlp_hyper_connection`, final mixer).
pub struct Qwen4HcWeights {
    pub hc_norm: DeviceBuf,              // [hc_hidden=8192] f32 (1+w)
    pub down: Qwen4LinearWeight,         // [256, 8192]
    pub up: Qwen4LinearWeight,           // [8192, 256]
    pub inject: Option<Qwen4LinearWeight>, // [4, 8192] f32 (None for final hyper_connection_mixer)
}

/// Layer-1 PLE dense projection & dilated conv weights (the 19.1 GiB n-gram table stays on NVMe!).
pub struct Qwen4PleWeights {
    pub key_proj: Qwen4LinearWeight,   // [8192, 2048]
    pub value_proj: Qwen4LinearWeight, // [2048, 2048]
    pub norm_key: DeviceBuf,           // [8192] f32 (1+w)
    pub norm_query: DeviceBuf,         // [8192] f32 (1+w)
    pub norm_conv: DeviceBuf,          // [8192] f32 (1+w)
    pub conv1d_w: DeviceBuf,           // [8192, 4] f32
}

/// Gated DeltaNet (`linear_attention`) layer dense weights.
pub struct Qwen4GdnWeights {
    pub in_proj_qkv: Qwen4LinearWeight, // [8192, 2048]
    pub in_proj_z: Qwen4LinearWeight,   // [4096, 2048]
    pub in_proj_a: Qwen4LinearWeight,   // [32, 2048]
    pub in_proj_b: Qwen4LinearWeight,   // [32, 2048]
    pub in_proj_ab: Option<Qwen4LinearWeight>, // packed [64, 2048] FP8 owning backing buffer (a/b are views!)
    pub conv1d_w: DeviceBuf,            // [8192, 4] f32
    pub a_log: DeviceBuf,               // [32] f32
    pub dt_bias: DeviceBuf,             // [32] f32
    pub norm_w: DeviceBuf,              // [128] f32 (1-centered!)
    pub out_proj: Qwen4LinearWeight,    // [2048, 4096]
    pub in_proj_qkv_mx: Option<Qwen4Mxfp8Weight>,
    pub in_proj_z_mx: Option<Qwen4Mxfp8Weight>,
    pub out_proj_mx: Option<Qwen4Mxfp8Weight>,
}

/// Qwen Sparse Attention (`full_attention`) layer dense weights.
pub struct Qwen4QsaWeights {
    pub q_proj: Qwen4LinearWeight,        // [8192, 2048] (16 heads x 512 = q+gate)
    pub k_proj: Qwen4LinearWeight,        // [512, 2048]
    pub v_proj: Qwen4LinearWeight,        // [512, 2048]
    pub o_proj: Qwen4LinearWeight,        // [2048, 4096]
    pub q_norm: DeviceBuf,                // [256] f32 (1+w)
    pub k_norm: DeviceBuf,                // [256] f32 (1+w)
    pub index_qk_proj: Qwen4LinearWeight, // [640, 2048]
    pub index_q_ln: DeviceBuf,            // [128] f32 (1+w)
    pub index_k_ln: DeviceBuf,            // [128] f32 (1+w)
    pub q_proj_mx: Option<Qwen4Mxfp8Weight>,
    pub o_proj_mx: Option<Qwen4Mxfp8Weight>,
}

pub enum Qwen4AttnWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

pub struct Qwen4LayerWeights {
    pub ple: Option<Qwen4PleWeights>,
    pub attn_hc: Qwen4HcWeights,
    pub attn: Qwen4AttnWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub router_w: Qwen4LinearWeight,      // [256, 2048] f32
    pub shared_gate_proj: Qwen4LinearWeight, // [512, 2048]
    pub shared_up_proj: Qwen4LinearWeight,   // [512, 2048]
    pub shared_down_proj: Qwen4LinearWeight, // [2048, 512]
    pub shared_expert_gate: Qwen4LinearWeight, // [1, 2048] f32
    pub shared_gate_mx: Option<Qwen4Mxfp8Weight>,
    pub shared_up_mx: Option<Qwen4Mxfp8Weight>,
    pub shared_down_mx: Option<Qwen4Mxfp8Weight>,
}

/// Complete dense weights of Qwen4-35B-A3B (`embed_tokens` in Host RAM, everything else in VRAM).
pub struct Qwen4DenseWeights<B: ComputeBackend> {
    backend: Arc<B>,
    /// Host RAM BF16 `embed_tokens [vocab_size, hidden_size]` (`970 MiB` RAM, **0 VRAM**!).
    pub embed_tokens_bf16: Vec<u16>,
    pub hidden_size: usize,
    pub vocab_size: usize,
    pub layers: Vec<Qwen4LayerWeights>,
    pub final_hc_mixer: Qwen4HcWeights,
    pub lm_head: Qwen4LinearWeight,
    pub lm_head_q4_cert: Option<Qwen4LmHeadQ4Cert<B>>,
    pub embed_tokens_gpu: Option<DeviceBuf>,
    pub ple_gpu_table: Option<DeviceBuf>,
    pub ple_gpu_lut: Option<DeviceBuf>,
    pub vram_bytes: usize,
    /// Resolved path of the Tsuki overlay currently merged into the dense weights (`None` = clean base).
    pub overlay_path: Option<String>,
    /// The merged overlay carries experimental Tsuki gate / query deltas (`in_proj_z`, `q_proj`), so the
    /// next hot reload must restore those matrices too.
    pub overlay_has_pre: bool,
}

/// Report returned by [`Qwen4DenseWeights::reload_overlay`] for hot-reloading Tsuki overlays
/// into a live SmallTide server with zero downtime and zero MoE expert cache eviction.
#[derive(Debug, Clone)]
pub struct Qwen4OverlayReloadReport {
    pub overlay_path: Option<String>,
    pub applied: usize,
    pub total_keys: usize,
    pub reloaded_targets: usize,
    pub elapsed_ms: f64,
}

/// Optional LoRA overlay loaded from `SMALLTIDE_OVERLAY` (`{key}.lora_A` + `{key}.lora_B`).
/// Merged directly into host weights BEFORE BF16 upload or FP8 row quantization -> 0% runtime overhead!
struct Qwen4OverlayDeltas {
    path: PathBuf,
    deltas: HashMap<String, (usize, usize, usize, Vec<f32>, Vec<f32>)>, // key -> (rank, n_rows, k_cols, A, B)
    applied: usize,
}

impl Qwen4OverlayDeltas {
    /// Any experimental Tsuki gate / query delta (`--attn-gate-targets` / `--attn-query-targets`)?
    fn has_pre(&self) -> bool {
        self.deltas
            .keys()
            .any(|k| k.ends_with(".linear_attn.in_proj_z.weight") || k.ends_with(".self_attn.q_proj.weight"))
    }

    fn from_env() -> Result<Option<Self>> {
        let raw_env = std::env::var("SMALLTIDE_OVERLAY").ok();
        Self::from_spec(raw_env.as_deref())
    }

    fn from_spec(spec: Option<&str>) -> Result<Option<Self>> {
        let raw_env = match spec {
            Some(v) if !v.trim().is_empty() => v.trim().to_string(),
            _ => return Ok(None),
        };
        let lc = raw_env.to_ascii_lowercase();
        if matches!(lc.as_str(), "0" | "false" | "off" | "none") {
            return Ok(None);
        }
        let mut path = if matches!(lc.as_str(), "auto" | "tsuki") {
            let mut candidates: Vec<PathBuf> = Vec::new();
            if let Ok(home) = std::env::var("USERPROFILE").or_else(|_| std::env::var("HOME")) {
                let h = PathBuf::from(home);
                candidates.push(h.join(".tsuki").join("overlays").join("current").join("overlay.safetensors"));
                candidates.push(h.join("git").join("tsuki").join("overlays").join("current").join("overlay.safetensors"));
            }
            candidates.push(PathBuf::from("tsuki/overlays/current/overlay.safetensors"));
            candidates.push(PathBuf::from("../tsuki/overlays/current/overlay.safetensors"));
            match candidates.into_iter().find(|p| p.exists()) {
                Some(found) => found,
                None => {
                    eprintln!("[qwen4-overlay] SMALLTIDE_OVERLAY=auto: no active Tsuki overlay found yet; running base weights.");
                    return Ok(None);
                }
            }
        } else {
            PathBuf::from(&raw_env)
        };
        if path.is_dir() {
            path = path.join("overlay.safetensors");
        }
        if !path.exists() {
            eprintln!(
                "[qwen4-overlay] SMALLTIDE_OVERLAY file not found yet ({}); running base weights until first dream completes.",
                path.display()
            );
            return Ok(None);
        }
        let hdr = inspect_safetensors_header(&path)?;
        let data_base = 8u64 + hdr.header_len;
        let mut f = File::open(&path)
            .map_err(|e| SmallTideError::InvalidModel(format!("open overlay {}: {e}", path.display())))?;
        let read_f32 = |f: &mut File, offsets: [usize; 2], dtype: &str| -> Result<Vec<f32>> {
            let len = offsets[1].saturating_sub(offsets[0]);
            f.seek(SeekFrom::Start(data_base + offsets[0] as u64))
                .map_err(|e| SmallTideError::InvalidModel(format!("seek overlay: {e}")))?;
            let mut buf = vec![0u8; len];
            f.read_exact(&mut buf)
                .map_err(|e| SmallTideError::InvalidModel(format!("read overlay: {e}")))?;
            if dtype == "F32" {
                Ok(buf
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect())
            } else {
                Ok(buf
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect())
            }
        };
        let mut deltas = HashMap::new();
        for (k, ea) in &hdr.tensors {
            let Some(base_k) = k.strip_suffix(".lora_A") else { continue };
            let b_k = format!("{base_k}.lora_B");
            let Some(eb) = hdr.tensors.get(&b_k) else { continue };
            if ea.shape.len() != 2 || eb.shape.len() != 2 {
                continue;
            }
            let rank = ea.shape[0];
            let k_cols = ea.shape[1];
            let n_rows = eb.shape[0];
            if eb.shape[1] != rank {
                continue;
            }
            let a = read_f32(&mut f, ea.data_offsets, &ea.dtype)?;
            let b = read_f32(&mut f, eb.data_offsets, &eb.dtype)?;
            deltas.insert(base_k.to_string(), (rank, n_rows, k_cols, a, b));
        }
        Ok(Some(Self {
            path,
            deltas,
            applied: 0,
        }))
    }

    fn apply_in_place(&mut self, name: &str, dtype: &str, orig_rows: usize, k_cols: usize, raw: &mut [u8]) {
        let Some((rank, nr, kc, a, b)) = self.deltas.get(name) else { return };
        if *nr != orig_rows || *kc != k_cols || *rank == 0 {
            return;
        }
        let rk = *rank;
        let is_bf16 = dtype == "BF16";
        let is_f32 = dtype == "F32";
        if !is_bf16 && !is_f32 {
            return;
        }
        let elem_bytes = if is_bf16 { 2 } else { 4 };
        let row_bytes = k_cols * elem_bytes;
        let n_threads = std::thread::available_parallelism().map_or(4, |n| n.get()).min(16);
        let rows_per = orig_rows.div_ceil(n_threads).max(1);
        let a_sl = a.as_slice();
        let b_sl = b.as_slice();
        std::thread::scope(|s| {
            let mut rem = &mut raw[..orig_rows * row_bytes];
            let mut r0 = 0usize;
            while r0 < orig_rows {
                let take = (orig_rows - r0).min(rows_per);
                let (blk, rest) = rem.split_at_mut(take * row_bytes);
                rem = rest;
                let start_r = r0;
                s.spawn(move || {
                    let mut delta = vec![0.0f32; k_cols];
                    for lr in 0..take {
                        let r = start_r + lr;
                        delta.fill(0.0);
                        let b_row = &b_sl[r * rk..(r + 1) * rk];
                        for j in 0..rk {
                            let bv = b_row[j];
                            if bv == 0.0 {
                                continue;
                            }
                            let a_row = &a_sl[j * k_cols..(j + 1) * k_cols];
                            for c in 0..k_cols {
                                delta[c] += bv * a_row[c];
                            }
                        }
                        let dst = &mut blk[lr * row_bytes..(lr + 1) * row_bytes];
                        if is_bf16 {
                            for c in 0..k_cols {
                                let w = bf16_to_f32(u16::from_le_bytes([dst[2 * c], dst[2 * c + 1]])) + delta[c];
                                let bits = f32_to_bf16(w).to_le_bytes();
                                dst[2 * c] = bits[0];
                                dst[2 * c + 1] = bits[1];
                            }
                        } else {
                            for c in 0..k_cols {
                                let w = f32::from_le_bytes(dst[4 * c..4 * c + 4].try_into().unwrap()) + delta[c];
                                dst[4 * c..4 * c + 4].copy_from_slice(&w.to_le_bytes());
                            }
                        }
                    }
                });
                r0 += take;
            }
        });
        self.applied += 1;
    }
}

pub(crate) struct Uploader<'a, B: ComputeBackend> {
    backend: &'a B,
    pinned: PinnedBuf,
    stream: Stream,
    pub(crate) vram_bytes: usize,
    mxfp8_bytes: usize,
    use_mxfp8: bool,
    overlay: Option<Qwen4OverlayDeltas>,
}

impl<'a, B: ComputeBackend> Uploader<'a, B> {
    pub(crate) fn new(backend: &'a B, stream: Stream) -> Result<Self> {
        let pinned = backend.alloc_pinned(64 * 1024 * 1024)?;
        let overlay = Qwen4OverlayDeltas::from_env()?;
        Ok(Self {
            backend,
            pinned,
            stream,
            vram_bytes: 0,
            mxfp8_bytes: 0,
            use_mxfp8: false,
            overlay,
        })
    }

    pub(crate) fn upload_bytes(&mut self, data: &[u8]) -> Result<DeviceBuf> {
        let dev = self.backend.alloc_device(data.len().max(16))?;
        self.vram_bytes += data.len().max(16);
        self.overwrite_bytes(dev, data)?;
        Ok(dev)
    }

    pub(crate) fn overwrite_bytes(&mut self, dev: DeviceBuf, data: &[u8]) -> Result<()> {
        let chunk_max = self.pinned.size_bytes;
        let mut off = 0usize;
        while off < data.len() {
            let take = (data.len() - off).min(chunk_max);
            unsafe {
                let dst = self.backend.pinned_as_mut_slice(self.pinned)?;
                dst[..take].copy_from_slice(&data[off..off + take]);
            }
            self.backend
                .memcpy_h2d_async(dev, off, self.pinned, 0, take, self.stream)?;
            self.backend.sync_stream(self.stream)?;
            off += take;
        }
        Ok(())
    }

    fn overwrite_f32(&mut self, dev: DeviceBuf, vals: &[f32]) -> Result<()> {
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.overwrite_bytes(dev, bytes)
    }

    fn overwrite_linear_in_place(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        dst: &Qwen4LinearWeight,
    ) -> Result<()> {
        let (dtype, shape, mut raw) = st.read_tensor_bytes(name)?;
        if shape.len() != 2 {
            return Err(SmallTideError::InvalidModel(format!(
                "expected 2D matrix for '{name}', got {shape:?}"
            )));
        }
        let n_rows = shape[0];
        let k_cols = shape[1];
        if (n_rows, k_cols) != dst.dims() {
            return Err(SmallTideError::InvalidModel(format!(
                "reload_overlay dim mismatch for '{name}': {:?} != {:?}",
                (n_rows, k_cols),
                dst.dims()
            )));
        }
        if let Some(ref mut ov) = self.overlay {
            ov.apply_in_place(name, &dtype, n_rows, k_cols, &mut raw);
        }
        match *dst {
            Qwen4LinearWeight::Nvfp4 { .. } => { return Ok(()); }
            Qwen4LinearWeight::F32 { w, .. } => {
                let vals: Vec<f32> = match dtype.as_str() {
                    "F32" => raw
                        .chunks_exact(4)
                        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                        .collect(),
                    "BF16" => raw
                        .chunks_exact(2)
                        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                        .collect(),
                    other => {
                        return Err(SmallTideError::InvalidModel(format!(
                            "unsupported matrix dtype '{other}' for '{name}'"
                        )));
                    }
                };
                self.overwrite_f32(w, &vals)?;
            }
            Qwen4LinearWeight::Bf16 { w, .. } => {
                let bf16_bytes: Vec<u8> = match dtype.as_str() {
                    "BF16" => raw,
                    "F32" => {
                        let mut out = Vec::with_capacity(n_rows * k_cols * 2);
                        for c in raw.chunks_exact(4) {
                            let f = f32::from_le_bytes(c.try_into().unwrap());
                            let b = ((f.to_bits() + 0x7FFF + ((f.to_bits() >> 16) & 1)) >> 16) as u16;
                            out.extend_from_slice(&b.to_le_bytes());
                        }
                        out
                    }
                    other => {
                        return Err(SmallTideError::InvalidModel(format!(
                            "unsupported matrix dtype '{other}' for '{name}'"
                        )));
                    }
                };
                self.overwrite_bytes(w, &bf16_bytes)?;
            }
            Qwen4LinearWeight::Fp8 { w, scales: sc_dev, .. } => {
                let is_bf16 = dtype == "BF16";
                if !is_bf16 && dtype != "F32" {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported matrix dtype '{dtype}' for '{name}'"
                    )));
                }
                let mut fp8 = vec![0u8; n_rows * k_cols];
                let mut scales = vec![0.0f32; n_rows];
                let row_in_bytes = k_cols * if is_bf16 { 2 } else { 4 };
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(16);
                let rows_per = n_rows.div_ceil(n_threads).max(1);
                let raw_slice = raw.as_slice();
                std::thread::scope(|s| {
                    let mut fp8_rem = fp8.as_mut_slice();
                    let mut sc_rem = scales.as_mut_slice();
                    let mut r0 = 0usize;
                    while r0 < n_rows {
                        let take = (n_rows - r0).min(rows_per);
                        let (fp8_blk, fp8_rest) = fp8_rem.split_at_mut(take * k_cols);
                        let (sc_blk, sc_rest) = sc_rem.split_at_mut(take);
                        fp8_rem = fp8_rest;
                        sc_rem = sc_rest;
                        let start_r = r0;
                        s.spawn(move || {
                            for local_r in 0..take {
                                let r = start_r + local_r;
                                let src_row = &raw_slice[r * row_in_bytes..(r + 1) * row_in_bytes];
                                let dst_row = &mut fp8_blk[local_r * k_cols..(local_r + 1) * k_cols];
                                let mut amax = 0.0f32;
                                if is_bf16 {
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                } else {
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                }
                            }
                        });
                        r0 += take;
                    }
                });
                self.overwrite_bytes(w, &fp8)?;
                self.overwrite_f32(sc_dev, &scales)?;
            }
        }
        Ok(())
    }

    fn upload_f32(&mut self, vals: &[f32]) -> Result<DeviceBuf> {
        let bytes = unsafe { std::slice::from_raw_parts(vals.as_ptr() as *const u8, vals.len() * 4) };
        self.upload_bytes(bytes)
    }

    fn load_f32_vec(st: &mut ShardedSafetensors, name: &str) -> Result<(Vec<usize>, Vec<f32>)> {
        let (dtype, shape, raw) = st.read_tensor_bytes(name)?;
        let vals = match dtype.as_str() {
            "F32" => raw
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                .collect(),
            "BF16" => raw
                .chunks_exact(2)
                .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                .collect(),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported dense dtype '{other}' for '{name}'"
                )));
            }
        };
        Ok((shape, vals))
    }

    pub(crate) fn upload_tensor_f32(&mut self, st: &mut ShardedSafetensors, name: &str) -> Result<DeviceBuf> {
        let (_shape, vals) = Self::load_f32_vec(st, name)?;
        self.upload_f32(&vals)
    }

    pub(crate) fn upload_linear(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
        force_f32: bool,
    ) -> Result<Qwen4LinearWeight> {
        self.upload_linear_opts(st, name, prec, force_f32, false)
    }

    pub(crate) fn upload_linear_padded16(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
    ) -> Result<Qwen4LinearWeight> {
        self.upload_linear_opts(st, name, prec, false, true)
    }

    fn upload_mxfp8_from_bf16_raw(
        &mut self,
        dtype: &str,
        raw: &[u8],
        n_rows: usize,
        k_cols: usize,
    ) -> Result<Option<Qwen4Mxfp8Weight>> {
        if !self.use_mxfp8 || dtype != "BF16" || k_cols % 128 != 0 || n_rows % 16 != 0 {
            return Ok(None);
        }
        let bf16_bytes = n_rows * k_cols * 2;
        if raw.len() != bf16_bytes {
            return Ok(None);
        }
        let tmp_bf16 = self.backend.alloc_device(bf16_bytes)?;
        self.overwrite_bytes(tmp_bf16, raw)?;
        let e4m3_bytes = n_rows * k_cols;
        let sf_bytes = n_rows.div_ceil(128) * 128 * (k_cols / 32).div_ceil(4) * 4;
        let w = self.backend.alloc_device(e4m3_bytes)?;
        let sf = self.backend.alloc_device(sf_bytes)?;
        let ok = self.backend.bf16_to_mxfp8_into(w, sf, tmp_bf16, n_rows, k_cols, self.stream)?;
        self.backend.sync_stream(self.stream)?;
        let _ = self.backend.free_device(tmp_bf16);
        if !ok {
            let _ = self.backend.free_device(w);
            let _ = self.backend.free_device(sf);
            return Ok(None);
        }
        self.mxfp8_bytes += e4m3_bytes + sf_bytes;
        self.vram_bytes += e4m3_bytes + sf_bytes;
        Ok(Some(Qwen4Mxfp8Weight { w, sf, n_rows, k_cols }))
    }

    fn upload_linear_nvfp4(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
        want_nvfp4: bool,
    ) -> Result<Qwen4LinearWeight> {
        if !want_nvfp4 || !self.backend.supports_nvfp4_dense() {
            return self.upload_linear(st, name, prec, false);
        }
        let (dtype, shape, mut raw) = st.read_tensor_bytes(name)?;
        if shape.len() != 2 || shape[1] % 64 != 0 || shape[0] % 32 != 0 || (dtype != "BF16" && dtype != "F32") {
            return self.upload_linear(st, name, prec, false);
        }
        if let Some(ref mut ov) = self.overlay {
            ov.apply_in_place(name, &dtype, shape[0], shape[1], &mut raw);
        }
        let (n_rows, k_cols) = (shape[0], shape[1]);
        let (w_q, w_s, row_outer) = quantize_raw_to_nvfp4_rowmajor(&raw, dtype == "BF16", n_rows, k_cols);
        let w_dev = self.upload_bytes(&w_q)?;
        let s_dev = self.upload_bytes(&w_s)?;
        let o_dev = self.upload_f32(&row_outer)?;
        Ok(Qwen4LinearWeight::Nvfp4 { w: w_dev, scales: s_dev, row_outer: o_dev, n_rows, k_cols })
    }

    fn upload_linear_nvfp4_with_mx(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
        want_nvfp4: bool,
    ) -> Result<(Qwen4LinearWeight, Option<Qwen4Mxfp8Weight>)> {
        if want_nvfp4 && self.backend.supports_nvfp4_dense() {
            let lin = self.upload_linear_nvfp4(st, name, prec, true)?;
            return Ok((lin, None));
        }
        self.upload_linear_with_mx(st, name, prec)
    }

    fn upload_linear_with_mx(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
    ) -> Result<(Qwen4LinearWeight, Option<Qwen4Mxfp8Weight>)> {
        let lin = self.upload_linear(st, name, prec, false)?;
        let mx = if self.use_mxfp8 {
            let (dtype, shape, mut raw) = st.read_tensor_bytes(name)?;
            if shape.len() == 2 {
                if let Some(ref mut ov) = self.overlay {
                    ov.apply_in_place(name, &dtype, shape[0], shape[1], &mut raw);
                }
                self.upload_mxfp8_from_bf16_raw(&dtype, &raw, shape[0], shape[1])?
            } else {
                None
            }
        } else {
            None
        };
        Ok((lin, mx))
    }

    fn overwrite_mxfp8_in_place(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        target: Option<&Qwen4Mxfp8Weight>,
    ) -> Result<()> {
        let Some(mx) = target else { return Ok(()); };
        let (dtype, shape, mut raw) = st.read_tensor_bytes(name)?;
        if dtype != "BF16" || shape.len() != 2 || shape[0] != mx.n_rows || shape[1] != mx.k_cols {
            return Ok(());
        }
        if let Some(ref mut ov) = self.overlay {
            ov.apply_in_place(name, &dtype, mx.n_rows, mx.k_cols, &mut raw);
        }
        let tmp = self.backend.alloc_device(raw.len())?;
        self.overwrite_bytes(tmp, &raw)?;
        let _ = self.backend.bf16_to_mxfp8_into(mx.w, mx.sf, tmp, mx.n_rows, mx.k_cols, self.stream)?;
        self.backend.sync_stream(self.stream)?;
        let _ = self.backend.free_device(tmp);
        Ok(())
    }

    fn upload_linear_opts(
        &mut self,
        st: &mut ShardedSafetensors,
        name: &str,
        prec: DensePrecision,
        force_f32: bool,
        pad_rows_to_16: bool,
    ) -> Result<Qwen4LinearWeight> {
        let (dtype, shape, mut raw) = st.read_tensor_bytes(name)?;
        if shape.len() != 2 {
            return Err(SmallTideError::InvalidModel(format!(
                "expected 2D matrix for '{name}', got {shape:?}"
            )));
        }
        let orig_rows = shape[0];
        let k_cols = shape[1];
        if let Some(ref mut ov) = self.overlay {
            ov.apply_in_place(name, &dtype, orig_rows, k_cols, &mut raw);
        }
        let n_rows = if pad_rows_to_16 && orig_rows % 16 != 0 {
            let padded = orig_rows.div_ceil(16) * 16;
            let elem_bytes = if dtype == "F32" { 4 } else { 2 };
            raw.resize(padded * k_cols * elem_bytes, 0);
            padded
        } else {
            orig_rows
        };

        if force_f32 || (k_cols % 16 != 0) {
            let vals: Vec<f32> = match dtype.as_str() {
                "F32" => raw
                    .chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect(),
                "BF16" => raw
                    .chunks_exact(2)
                    .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
                    .collect(),
                other => {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported matrix dtype '{other}' for '{name}'"
                    )));
                }
            };
            let w = self.upload_f32(&vals)?;
            return Ok(Qwen4LinearWeight::F32 { w, n_rows, k_cols });
        }

        match prec {
            DensePrecision::Bf16 => {
                let bf16_bytes: Vec<u8> = match dtype.as_str() {
                    "BF16" => raw,
                    "F32" => {
                        let mut out = Vec::with_capacity(n_rows * k_cols * 2);
                        for c in raw.chunks_exact(4) {
                            let f = f32::from_le_bytes(c.try_into().unwrap());
                            let b = ((f.to_bits() + 0x7FFF + ((f.to_bits() >> 16) & 1)) >> 16) as u16;
                            out.extend_from_slice(&b.to_le_bytes());
                        }
                        out
                    }
                    other => {
                        return Err(SmallTideError::InvalidModel(format!(
                            "unsupported matrix dtype '{other}' for '{name}'"
                        )));
                    }
                };
                let w = self.upload_bytes(&bf16_bytes)?;
                Ok(Qwen4LinearWeight::Bf16 { w, n_rows, k_cols })
            }
            DensePrecision::Fp8 => {
                // Per-row FP8 E4M3FN quantization (parallelized via std::thread::scope for fast load!).
                let is_bf16 = dtype == "BF16";
                if !is_bf16 && dtype != "F32" {
                    return Err(SmallTideError::InvalidModel(format!(
                        "unsupported matrix dtype '{dtype}' for '{name}'"
                    )));
                }
                let mut fp8 = vec![0u8; n_rows * k_cols];
                let mut scales = vec![0.0f32; n_rows];
                let row_in_bytes = k_cols * if is_bf16 { 2 } else { 4 };
                let n_threads = std::thread::available_parallelism()
                    .map(|n| n.get())
                    .unwrap_or(4)
                    .min(16);
                let rows_per = n_rows.div_ceil(n_threads).max(1);
                let raw_slice = raw.as_slice();
                std::thread::scope(|s| {
                    let mut fp8_rem = fp8.as_mut_slice();
                    let mut sc_rem = scales.as_mut_slice();
                    let mut r0 = 0usize;
                    while r0 < n_rows {
                        let take = (n_rows - r0).min(rows_per);
                        let (fp8_blk, fp8_rest) = fp8_rem.split_at_mut(take * k_cols);
                        let (sc_blk, sc_rest) = sc_rem.split_at_mut(take);
                        fp8_rem = fp8_rest;
                        sc_rem = sc_rest;
                        let start_r = r0;
                        s.spawn(move || {
                            for local_r in 0..take {
                                let r = start_r + local_r;
                                let src_row = &raw_slice[r * row_in_bytes..(r + 1) * row_in_bytes];
                                let dst_row = &mut fp8_blk[local_r * k_cols..(local_r + 1) * k_cols];
                                let mut amax = 0.0f32;
                                if is_bf16 {
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = bf16_to_f32(u16::from_le_bytes([src_row[2 * c], src_row[2 * c + 1]]));
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                } else {
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        amax = amax.max(v.abs());
                                    }
                                    let sc = (amax / 448.0).max(1e-12);
                                    let inv = 1.0 / sc;
                                    sc_blk[local_r] = sc;
                                    for c in 0..k_cols {
                                        let v = f32::from_le_bytes(src_row[4 * c..4 * c + 4].try_into().unwrap());
                                        dst_row[c] = f32_to_fp8_e4m3fn(v * inv);
                                    }
                                }
                            }
                        });
                        r0 += take;
                    }
                });
                let w = self.upload_bytes(&fp8)?;
                let sc_dev = self.upload_f32(&scales)?;
                Ok(Qwen4LinearWeight::Fp8 {
                    w,
                    scales: sc_dev,
                    n_rows,
                    k_cols,
                })
            }
        }
    }
}

impl<'a, B: ComputeBackend> Drop for Uploader<'a, B> {
    fn drop(&mut self) {
        let _ = self.backend.free_pinned(self.pinned);
    }
}

impl<B: ComputeBackend> Qwen4DenseWeights<B> {
    pub fn load(
        backend: Arc<B>,
        cfg: &Qwen4Config,
        model_dir: &Path,
        dense_prec: DensePrecision,
        lm_head_prec: DensePrecision,
        stream: Stream,
    ) -> Result<Self> {
        let t0 = Instant::now();
        let mut st = ShardedSafetensors::open(model_dir)?;
        let mut up = Uploader::new(&*backend, stream)?;
        up.use_mxfp8 = dense_prec == DensePrecision::Fp8 && backend.supports_cublaslt_mxfp8();
        let nv_cfg = Nvfp4DenseConfig::from_env_for_backend(&*backend);
        let nv_ok = nv_cfg.any() && backend.supports_nvfp4_dense();
        if nv_ok {
            eprintln!(
                "[qwen4-nvfp4-dense] enabled: dflash2={} shared={}({}..={}) hc={}({}..={}) gdn_out={}({}..={}) gdn_z={}({}..={}) gdn_qkv={}({}..={})",
                nv_cfg.dflash2, nv_cfg.shared, nv_cfg.sh_min, nv_cfg.sh_max,
                nv_cfg.hc, nv_cfg.hc_min, nv_cfg.hc_max,
                nv_cfg.gdn_out, nv_cfg.gout_min, nv_cfg.gout_max,
                nv_cfg.gdn_z, nv_cfg.gz_min, nv_cfg.gz_max,
                nv_cfg.gdn_qkv, nv_cfg.gqkv_min, nv_cfg.gqkv_max
            );
        }

        // 1. Host RAM embed_tokens [vocab_size, hidden_size] BF16 (0 VRAM!).
        let (et_dtype, et_shape, et_raw) = st.read_tensor_bytes("model.language_model.embed_tokens.weight")?;
        if et_shape != [cfg.vocab_size, cfg.hidden_size] {
            return Err(SmallTideError::InvalidModel(format!(
                "embed_tokens shape mismatch: {:?} != [{}, {}]",
                et_shape, cfg.vocab_size, cfg.hidden_size
            )));
        }
        let embed_tokens_bf16: Vec<u16> = match et_dtype.as_str() {
            "BF16" => et_raw
                .chunks_exact(2)
                .map(|c| u16::from_le_bytes([c[0], c[1]]))
                .collect(),
            "F32" => et_raw
                .chunks_exact(4)
                .map(|c| {
                    let f = f32::from_le_bytes(c.try_into().unwrap());
                    ((f.to_bits() + 0x7FFF + ((f.to_bits() >> 16) & 1)) >> 16) as u16
                })
                .collect(),
            other => {
                return Err(SmallTideError::InvalidModel(format!(
                    "unsupported embed_tokens dtype '{other}'"
                )));
            }
        };

        let load_hc = |up: &mut Uploader<'_, B>, st: &mut ShardedSafetensors, pfx: &str, has_inj: bool, want_nv: bool| -> Result<Qwen4HcWeights> {
            let hc_norm = up.upload_tensor_f32(st, &format!("{pfx}.hc_norm.weight"))?;
            let down = up.upload_linear_nvfp4(st, &format!("{pfx}.input_mix_weight_down.weight"), dense_prec, want_nv)?;
            let up_w = up.upload_linear_nvfp4(st, &format!("{pfx}.input_mix_weight_up.weight"), dense_prec, want_nv)?;
            let inject = if has_inj {
                // Pad [4, 8192] -> [16, 8192] FP8/BF16 so it fuses into `hc.down` WMMA launch (0 extra launch!)
                Some(up.upload_linear_padded16(st, &format!("{pfx}.block_inject_weight.weight"), dense_prec)?)
            } else {
                None
            };
            Ok(Qwen4HcWeights {
                hc_norm,
                down,
                up: up_w,
                inject,
            })
        };

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        for l in 0..cfg.num_hidden_layers {
            let lp = format!("model.language_model.layers.{l}");
            let ple = if cfg.has_ple(l) {
                let pp = format!("{lp}.ple");
                let key_proj = up.upload_linear(&mut st, &format!("{pp}.key_proj.weight"), dense_prec, false)?;
                let value_proj = up.upload_linear(&mut st, &format!("{pp}.value_proj.weight"), dense_prec, false)?;
                let norm_key = up.upload_tensor_f32(&mut st, &format!("{pp}.norm_key.weight"))?;
                let norm_query = up.upload_tensor_f32(&mut st, &format!("{pp}.norm_query.weight"))?;
                let norm_conv = up.upload_tensor_f32(&mut st, &format!("{pp}.norm_conv.weight"))?;
                let conv1d_w = up.upload_tensor_f32(&mut st, &format!("{pp}.conv1d.weight"))?;
                Some(Qwen4PleWeights {
                    key_proj,
                    value_proj,
                    norm_key,
                    norm_query,
                    norm_conv,
                    conv1d_w,
                })
            } else {
                None
            };

            let attn_hc = load_hc(&mut up, &mut st, &format!("{lp}.attn_hyper_connection"), true, nv_ok && nv_cfg.hc_layer(l))?;
            let attn = match cfg.layer_kinds[l] {
                Qwen4LayerKind::LinearAttention => {
                    let ap = format!("{lp}.linear_attn");
                    let (in_proj_qkv, in_proj_qkv_mx) = up.upload_linear_nvfp4_with_mx(&mut st, &format!("{ap}.in_proj_qkv.weight"), dense_prec, nv_ok && nv_cfg.gqkv_layer(l))?;
                    let (in_proj_z, in_proj_z_mx) = up.upload_linear_nvfp4_with_mx(&mut st, &format!("{ap}.in_proj_z.weight"), dense_prec, nv_ok && nv_cfg.gz_layer(l))?;
                    let (out_proj, out_proj_mx) = up.upload_linear_nvfp4_with_mx(&mut st, &format!("{ap}.out_proj.weight"), dense_prec, nv_ok && nv_cfg.gout_layer(l))?;
                    let (mut in_proj_a, mut in_proj_b) = (
                        up.upload_linear(&mut st, &format!("{ap}.in_proj_a.weight"), dense_prec, false)?,
                        up.upload_linear(&mut st, &format!("{ap}.in_proj_b.weight"), dense_prec, false)?,
                    );
                    let pack_info = match (&in_proj_a, &in_proj_b) {
                        (
                            Qwen4LinearWeight::Fp8 { w: wa, scales: sa, n_rows: na, k_cols: ka },
                            Qwen4LinearWeight::Fp8 { w: wb, scales: sb, n_rows: nb, k_cols: kb },
                        ) if ka == kb && *na == 32 && *nb == 32 => Some((*wa, *sa, *wb, *sb, *na, *nb, *ka)),
                        _ => None,
                    };
                    let in_proj_ab = if let Some((wa, sa, wb, sb, na, nb, ka)) = pack_info {
                        let w_bytes = na * ka;
                        let s_bytes = na * 4;
                        let w_ab = up.backend.alloc_device(w_bytes * 2)?;
                        let s_ab = up.backend.alloc_device(s_bytes * 2)?;
                        up.backend.vec_copy(w_ab.slice(0, w_bytes), wa, w_bytes / 4, up.stream)?;
                        up.backend.vec_copy(w_ab.slice(w_bytes, w_bytes), wb, w_bytes / 4, up.stream)?;
                        up.backend.vec_copy(s_ab.slice(0, s_bytes), sa, na, up.stream)?;
                        up.backend.vec_copy(s_ab.slice(s_bytes, s_bytes), sb, nb, up.stream)?;
                        up.backend.sync_stream(up.stream)?;
                        let _ = up.backend.free_device(wa);
                        let _ = up.backend.free_device(sa);
                        let _ = up.backend.free_device(wb);
                        let _ = up.backend.free_device(sb);
                        in_proj_a = Qwen4LinearWeight::Fp8 { w: w_ab.slice(0, w_bytes), scales: s_ab.slice(0, s_bytes), n_rows: na, k_cols: ka };
                        in_proj_b = Qwen4LinearWeight::Fp8 { w: w_ab.slice(w_bytes, w_bytes), scales: s_ab.slice(s_bytes, s_bytes), n_rows: nb, k_cols: ka };
                        Some(Qwen4LinearWeight::Fp8 { w: w_ab, scales: s_ab, n_rows: na + nb, k_cols: ka })
                    } else { None };
                    Qwen4AttnWeights::Gdn(Qwen4GdnWeights {
                        in_proj_qkv,
                        in_proj_z,
                        in_proj_a,
                        in_proj_b,
                        in_proj_ab,
                        conv1d_w: up.upload_tensor_f32(&mut st, &format!("{ap}.conv1d.weight"))?,
                        a_log: up.upload_tensor_f32(&mut st, &format!("{ap}.A_log"))?,
                        dt_bias: up.upload_tensor_f32(&mut st, &format!("{ap}.dt_bias"))?,
                        norm_w: up.upload_tensor_f32(&mut st, &format!("{ap}.norm.weight"))?,
                        out_proj,
                        in_proj_qkv_mx,
                        in_proj_z_mx,
                        out_proj_mx,
                    })
                }
                Qwen4LayerKind::FullAttention => {
                    let ap = format!("{lp}.self_attn");
                    let (q_proj, q_proj_mx) = up.upload_linear_with_mx(&mut st, &format!("{ap}.q_proj.weight"), dense_prec)?;
                    let (o_proj, o_proj_mx) = up.upload_linear_with_mx(&mut st, &format!("{ap}.o_proj.weight"), dense_prec)?;
                    Qwen4AttnWeights::Qsa(Qwen4QsaWeights {
                        q_proj,
                        k_proj: up.upload_linear(&mut st, &format!("{ap}.k_proj.weight"), dense_prec, false)?,
                        v_proj: up.upload_linear(&mut st, &format!("{ap}.v_proj.weight"), dense_prec, false)?,
                        o_proj,
                        q_proj_mx,
                        o_proj_mx,
                        q_norm: up.upload_tensor_f32(&mut st, &format!("{ap}.q_norm.weight"))?,
                        k_norm: up.upload_tensor_f32(&mut st, &format!("{ap}.k_norm.weight"))?,
                        index_qk_proj: up.upload_linear(&mut st, &format!("{ap}.indexer.index_qk_proj.weight"), dense_prec, false)?,
                        index_q_ln: up.upload_tensor_f32(&mut st, &format!("{ap}.indexer.q_layernorm.weight"))?,
                        index_k_ln: up.upload_tensor_f32(&mut st, &format!("{ap}.indexer.k_layernorm.weight"))?,
                    })
                }
            };
            let mlp_hc = load_hc(&mut up, &mut st, &format!("{lp}.mlp_hyper_connection"), true, nv_ok && nv_cfg.hc_layer(l))?;
            let mp = format!("{lp}.mlp");
            let router_f32 = std::env::var("SMALLTIDE_QWEN4_ROUTER_F32")
                .map_or(false, |v| v.trim() == "1");
            let router_w = up.upload_linear(&mut st, &format!("{mp}.gate.weight"), dense_prec, router_f32)?;
            let (shared_gate_proj, shared_gate_mx) = up.upload_linear_nvfp4_with_mx(&mut st, &format!("{mp}.shared_expert.gate_proj.weight"), dense_prec, nv_ok && nv_cfg.sh_layer(l))?;
            let (shared_up_proj, shared_up_mx) = up.upload_linear_nvfp4_with_mx(&mut st, &format!("{mp}.shared_expert.up_proj.weight"), dense_prec, nv_ok && nv_cfg.sh_layer(l))?;
            let (shared_down_proj, shared_down_mx) = up.upload_linear_nvfp4_with_mx(&mut st, &format!("{mp}.shared_expert.down_proj.weight"), dense_prec, nv_ok && nv_cfg.sh_layer(l))?;
            // Pad [1, 2048] -> [16, 2048] FP8/BF16 so it fuses with shared_gate + shared_up in 1 WMMA launch!
            let shared_expert_gate = up.upload_linear_padded16(&mut st, &format!("{mp}.shared_expert_gate.weight"), dense_prec)?;

            layers.push(Qwen4LayerWeights {
                ple,
                attn_hc,
                attn,
                mlp_hc,
                router_w,
                shared_gate_proj,
                shared_up_proj,
                shared_down_proj,
                shared_expert_gate,
                shared_gate_mx,
                shared_up_mx,
                shared_down_mx,
            });
        }

        let final_hc_mixer = load_hc(&mut up, &mut st, "model.language_model.hyper_connection_mixer", false, false)?;
        let lm_head = up.upload_linear(&mut st, "lm_head.weight", lm_head_prec, false)?;
        let vram_bytes = up.vram_bytes;
        if up.mxfp8_bytes > 0 {
            eprintln!("[qwen4-mxfp8] Loaded cuBLASLt VEC32_UE8M0 prefill copies: {:.2} GiB VRAM", up.mxfp8_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
        }
        if let Some(ref ov) = up.overlay {
            eprintln!(
                "[qwen4-overlay] Applied {}/{} LoRA deltas from {} in {:.0} ms",
                ov.applied,
                ov.deltas.len(),
                ov.path.display(),
                t0.elapsed().as_secs_f64() * 1000.0
            );
        }
        let overlay_path = up.overlay.as_ref().map(|ov| ov.path.display().to_string());
        let overlay_has_pre = up.overlay.as_ref().is_some_and(|ov| ov.has_pre());
        drop(up);

        eprintln!(
            "[qwen4-weights] Loaded 40 dense layers ({:?}) + lm_head ({:?}) in {:.2}s: {:.2} GiB VRAM (+ {:.0} MiB RAM embed_tokens)",
            dense_prec,
            lm_head_prec,
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
            (embed_tokens_bf16.len() * 2) as f64 / (1024.0 * 1024.0),
        );

        Ok(Self {
            backend,
            embed_tokens_bf16,
            hidden_size: cfg.hidden_size,
            vocab_size: cfg.vocab_size,
            layers,
            final_hc_mixer,
            lm_head,
            lm_head_q4_cert: None,
            embed_tokens_gpu: None,
            ple_gpu_table: None,
            ple_gpu_lut: None,
            vram_bytes,
            overlay_path,
            overlay_has_pre,
        })
    }

    /// Hot-reloads all Tsuki target projections (`AttnOut` + `SharedDown` across all 40 layers)
    /// directly in-place on GPU from the base checkpoint + optional overlay (`None` / `"none"` = base).
    /// Zero VRAM reallocation, zero MoE expert cache eviction, ~4–5s total!
    pub fn reload_overlay(
        &mut self,
        cfg: &Qwen4Config,
        model_dir: &Path,
        stream: Stream,
        overlay_spec: Option<&str>,
    ) -> Result<Qwen4OverlayReloadReport> {
        let t0 = Instant::now();
        let mut st = ShardedSafetensors::open(model_dir)?;
        let pinned = self.backend.alloc_pinned(32 * 1024 * 1024)?;
        let overlay = Qwen4OverlayDeltas::from_spec(overlay_spec)?;
        let mut up = Uploader {
            backend: &*self.backend,
            pinned,
            stream,
            vram_bytes: 0,
            mxfp8_bytes: 0,
            use_mxfp8: false,
            overlay,
        };
        // Gate / query matrices are only re-read when the old or the new overlay touches them.
        let new_has_pre = up.overlay.as_ref().is_some_and(|ov| ov.has_pre());
        let reload_pre = new_has_pre || self.overlay_has_pre;
        let mut reloaded_targets = 0usize;
        for l in 0..self.layers.len().min(cfg.num_hidden_layers) {
            let lp = format!("model.language_model.layers.{l}");
            match &self.layers[l].attn {
                Qwen4AttnWeights::Gdn(g) => {
                    let key = format!("{lp}.linear_attn.out_proj.weight");
                    up.overwrite_linear_in_place(&mut st, &key, &g.out_proj)?;
                    up.overwrite_mxfp8_in_place(&mut st, &key, g.out_proj_mx.as_ref())?;
                    if reload_pre {
                        let z_key = format!("{lp}.linear_attn.in_proj_z.weight");
                        up.overwrite_linear_in_place(&mut st, &z_key, &g.in_proj_z)?;
                        up.overwrite_mxfp8_in_place(&mut st, &z_key, g.in_proj_z_mx.as_ref())?;
                    }
                }
                Qwen4AttnWeights::Qsa(q) => {
                    let key = format!("{lp}.self_attn.o_proj.weight");
                    up.overwrite_linear_in_place(&mut st, &key, &q.o_proj)?;
                    up.overwrite_mxfp8_in_place(&mut st, &key, q.o_proj_mx.as_ref())?;
                    // Experimental Tsuki `v_proj` targets: always restore/apply so a reload to base clears them.
                    let v_key = format!("{lp}.self_attn.v_proj.weight");
                    up.overwrite_linear_in_place(&mut st, &v_key, &q.v_proj)?;
                    if reload_pre {
                        let q_key = format!("{lp}.self_attn.q_proj.weight");
                        up.overwrite_linear_in_place(&mut st, &q_key, &q.q_proj)?;
                        up.overwrite_mxfp8_in_place(&mut st, &q_key, q.q_proj_mx.as_ref())?;
                    }
                }
            }
            reloaded_targets += 1;
            let sh_key = format!("{lp}.mlp.shared_expert.down_proj.weight");
            up.overwrite_linear_in_place(&mut st, &sh_key, &self.layers[l].shared_down_proj)?;
            up.overwrite_mxfp8_in_place(&mut st, &sh_key, self.layers[l].shared_down_mx.as_ref())?;
            reloaded_targets += 1;
        }
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (overlay_path, applied, total_keys) = match &up.overlay {
            Some(ov) => (
                Some(ov.path.display().to_string()),
                ov.applied,
                ov.deltas.len(),
            ),
            None => (None, 0, 0),
        };
        drop(up);
        self.overlay_path = overlay_path.clone();
        self.overlay_has_pre = new_has_pre;
        if let Some(ref p) = overlay_path {
            eprintln!(
                "[qwen4-overlay] Hot-reloaded {applied}/{total_keys} LoRA deltas ({reloaded_targets} dense targets) from {p} in {elapsed_ms:.0} ms"
            );
        } else {
            eprintln!(
                "[qwen4-overlay] Hot-reloaded clean base weights ({reloaded_targets} dense targets, overlay cleared) in {elapsed_ms:.0} ms"
            );
        }
        Ok(Qwen4OverlayReloadReport {
            overlay_path,
            applied,
            total_keys,
            reloaded_targets,
            elapsed_ms,
        })
    }

    pub fn build_lm_head_q4_cert(&mut self, all_resident: bool, stream: Stream) {
        if let Some(cert) = Qwen4LmHeadQ4Cert::try_build(Arc::clone(&self.backend), &self.lm_head, all_resident, stream) {
            self.vram_bytes += cert.vram_bytes;
            self.lm_head_q4_cert = Some(cert);
        }
    }

    /// Wave 25E: On high-memory GPUs (>= 36 GiB free VRAM after experts + KV pool are resident),
    /// uploads BF16 `embed_tokens` (970 MiB) + flat `PLE` table (19.07 GiB FP8 + 1 KiB exact LUT)
    /// into device memory so both prefill and decode skip 100% of CPU table gathers & 335 MB/chunk H2D copies.
    pub fn try_build_gpu_embed_and_ple(
        &mut self,
        all_resident: bool,
        ple: Option<&crate::ple::PleNgramStore>,
        stream: Stream,
    ) {
        if !all_resident {
            return;
        }
        let is_discrete = self.backend.is_wide_discrete_gpu();
        let enabled = match std::env::var("SMALLTIDE_GPU_PLE") {
            Ok(v) => matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "on" | "yes"),
            Err(_) => is_discrete,
        };
        if !enabled {
            return;
        }
        let free_b = self.backend.device_info().map_or(0, |i| i.free_vram_bytes);
        let emb_bytes = self.embed_tokens_bf16.len() * 2;
        let ple_bytes = ple.map_or(0, |p| (p.meta.num_rows as usize).saturating_mul(p.meta.row_bytes()));
        let need_total = emb_bytes.saturating_add(ple_bytes);
        // Require at least 16 GiB headroom above embed_tokens + PLE table (so 128 GiB GB10 keeps ~50 GiB free).
        if need_total == 0 || free_b < need_total.saturating_add(16 * 1024 * 1024 * 1024) {
            return;
        }
        let t0 = Instant::now();
        // 1. Upload embed_tokens_bf16 in 64 MiB pinned chunks
        let Ok(d_emb) = self.backend.alloc_device(emb_bytes) else { return };
        let chunk_b = 64 * 1024 * 1024;
        let Ok(pinned) = self.backend.alloc_pinned(chunk_b) else {
            let _ = self.backend.free_device(d_emb);
            return;
        };
        let raw_emb = unsafe {
            std::slice::from_raw_parts(self.embed_tokens_bf16.as_ptr() as *const u8, emb_bytes)
        };
        let mut off = 0usize;
        let mut ok = true;
        while off < emb_bytes {
            let take = (emb_bytes - off).min(chunk_b);
            unsafe {
                if let Ok(sl) = self.backend.pinned_as_mut_slice(pinned) {
                    sl[..take].copy_from_slice(&raw_emb[off..off + take]);
                } else {
                    ok = false;
                    break;
                }
            }
            if self.backend.memcpy_h2d_async(d_emb, off, pinned, 0, take, stream).is_err()
                || self.backend.sync_stream(stream).is_err()
            {
                ok = false;
                break;
            }
            off += take;
        }
        let _ = self.backend.free_pinned(pinned);
        if !ok {
            let _ = self.backend.free_device(d_emb);
            return;
        }
        self.vram_bytes += emb_bytes;
        self.embed_tokens_gpu = Some(d_emb);

        // 2. Upload PLE table + exact fp8_lut
        if let Some(store) = ple {
            if store.meta.head_dim == 128 && store.meta.num_rows <= (u32::MAX as u64) {
                match store.upload_to_device(&*self.backend, stream) {
                    Ok((d_tbl, d_lut)) => {
                        self.vram_bytes += d_tbl.size_bytes + d_lut.map_or(0, |b| b.size_bytes);
                        self.ple_gpu_table = Some(d_tbl);
                        self.ple_gpu_lut = d_lut;
                        eprintln!(
                            "[qwen4-gpu-ple] Uploaded embed_tokens ({:.0} MiB BF16) + PLE ({:.2} GiB {:?}) to GPU in {:.2}s (page cache released)",
                            emb_bytes as f64 / (1024.0 * 1024.0),
                            d_tbl.size_bytes as f64 / (1024.0 * 1024.0 * 1024.0),
                            store.meta.row_format,
                            t0.elapsed().as_secs_f64()
                        );
                    }
                    Err(e) => {
                        eprintln!("[qwen4-gpu-ple] PLE upload skipped ({e}); keeping GPU embed_tokens only");
                    }
                }
            }
        }
    }

    pub fn repack_lm_head_q4_cert(&self, stream: Stream) -> Result<()> {
        if let Some(ref cert) = self.lm_head_q4_cert {
            cert.repack(&self.lm_head, stream)?;
        }
        Ok(())
    }

    /// Fills `out [tokens.len() * hidden_size]` f32 from Host RAM BF16 `embed_tokens`.
    /// Wave 14A.1: Parallelizes large prefill chunks across CPU cores.
    pub fn lookup_embeddings(&self, tokens: &[u32], out: &mut [f32]) {
        let h = self.hidden_size;
        let n = tokens.len();
        if n == 0 {
            return;
        }
        let vocab_max = self.vocab_size.saturating_sub(1);
        let embed = &self.embed_tokens_bf16;
        #[inline(always)]
        fn decode_emb_row(src: &[u16], dst: &mut [f32], h: usize) {
            if h == 2048 {
                let mut tmp = [0.0f32; 2048];
                for i in 0..2048 {
                    tmp[i] = f32::from_bits((src[i] as u32) << 16);
                }
                dst[..2048].copy_from_slice(&tmp);
            } else {
                for (d, &b) in dst.iter_mut().zip(src.iter()) {
                    *d = f32::from_bits((b as u32) << 16);
                }
            }
        }
        if n >= 256 {
            let n_threads = 8usize.min(n / 64).max(1);
            let chunk_rows = n.div_ceil(n_threads);
            std::thread::scope(|sc| {
                for (ti, out_chunk) in out[..n * h].chunks_mut(chunk_rows * h).enumerate() {
                    let r0 = ti * chunk_rows;
                    let r1 = (r0 + chunk_rows).min(n);
                    let tok_chunk = &tokens[r0..r1];
                    sc.spawn(move || {
                        for (r, &tok) in tok_chunk.iter().enumerate() {
                            let tid = (tok as usize).min(vocab_max);
                            decode_emb_row(&embed[tid * h..(tid + 1) * h], &mut out_chunk[r * h..(r + 1) * h], h);
                        }
                    });
                }
            });
            return;
        }
        for (r, &tok) in tokens.iter().enumerate() {
            let tid = (tok as usize).min(vocab_max);
            decode_emb_row(&embed[tid * h..(tid + 1) * h], &mut out[r * h..(r + 1) * h], h);
        }
    }
}


/// Wave 3.1: Lossless (0-ULP) block-64 Cauchy-Schwarz Q4 sidecar for Qwen4 `lm_head`
/// (`[248320, 2048]` FP8 or BF16 -> `~275 MiB` VRAM). Reused with +0 B extra VRAM by
/// DFlash2's `draft_lm_head` Top-16 kernel (`[0..draft_vocab) U [248040..248104)`).
pub struct Qwen4LmHeadQ4Cert<B: ComputeBackend> {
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
}

impl<B: ComputeBackend> Qwen4LmHeadQ4Cert<B> {
    pub const MAX_ROWS: usize = 48;
    pub const DEFAULT_MAX_CAND: usize = 16384;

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

    pub fn try_build(
        backend: Arc<B>,
        lm_head: &Qwen4LinearWeight,
        all_resident: bool,
        stream: Stream,
    ) -> Option<Self> {
        if !Self::should_enable(all_resident && !backend.is_wide_discrete_gpu()) {
            return None;
        }
        let (n_rows, k_cols, is_bf16) = match *lm_head {
            Qwen4LinearWeight::Fp8 { n_rows, k_cols, .. } => {
                if !backend.supports_lmhead_q4_cert() {
                    return None;
                }
                (n_rows, k_cols, false)
            }
            Qwen4LinearWeight::Bf16 { n_rows, k_cols, .. } => {
                if !backend.supports_lmhead_q4_cert_bf16() {
                    return None;
                }
                (n_rows, k_cols, true)
            }
            _ => return None,
        };
        if n_rows == 0 || k_cols < 128 || k_cols % 128 != 0 || k_cols > 8192 {
            return None;
        }
        let t0 = Instant::now();
        let max_cand = std::env::var("SMALLTIDE_LMHEAD_MAX_CAND").ok().and_then(|v| v.trim().parse::<usize>().ok()).filter(|&v| v >= 256 && v <= 65536).unwrap_or(Self::DEFAULT_MAX_CAND);
        let q4_w_bytes = n_rows * (k_cols / 2);
        let q4_meta_bytes = n_rows * (k_cols / 64) * 4;
        let q4_row_norms_bytes = n_rows * 8;
        let cand_ids_bytes = Self::MAX_ROWS * max_cand * 4;
        let cand_count_bytes = Self::MAX_ROWS * 4;
        let best_lb_bytes = (6656 + Self::MAX_ROWS * (k_cols / 2)) * 4;

        let q4_w = backend.alloc_device(q4_w_bytes).ok()?;
        let q4_meta = backend.alloc_device(q4_meta_bytes).map_err(|_| { let _ = backend.free_device(q4_w); }).ok()?;
        let q4_row_norms = backend.alloc_device(q4_row_norms_bytes).map_err(|_| {
            let _ = backend.free_device(q4_w);
            let _ = backend.free_device(q4_meta);
        }).ok()?;
        let cand_ids = backend.alloc_device(cand_ids_bytes).map_err(|_| {
            let _ = backend.free_device(q4_w);
            let _ = backend.free_device(q4_meta);
            let _ = backend.free_device(q4_row_norms);
        }).ok()?;
        let cand_count = backend.alloc_device(cand_count_bytes).map_err(|_| {
            let _ = backend.free_device(q4_w);
            let _ = backend.free_device(q4_meta);
            let _ = backend.free_device(q4_row_norms);
            let _ = backend.free_device(cand_ids);
        }).ok()?;
        let best_lb_bits = backend.alloc_device(best_lb_bytes).map_err(|_| {
            let _ = backend.free_device(q4_w);
            let _ = backend.free_device(q4_meta);
            let _ = backend.free_device(q4_row_norms);
            let _ = backend.free_device(cand_ids);
            let _ = backend.free_device(cand_count);
        }).ok()?;

        let vram_bytes = q4_w_bytes + q4_meta_bytes + q4_row_norms_bytes + cand_ids_bytes + cand_count_bytes + best_lb_bytes;
        let cert = Self {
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
        };
        if let Err(e) = cert.repack(lm_head, stream) {
            eprintln!("[qwen4-lmhead-q4-cert] skipped (pack failed: {e})");
            return None;
        }
        eprintln!(
            "[qwen4-lmhead-q4-cert] Built v2 block-64 sidecar [{n_rows}, {k_cols}] ({}) in {:.3}s | VRAM = {:.1} MiB",
            if is_bf16 { "bf16" } else { "fp8" },
            t0.elapsed().as_secs_f64(),
            vram_bytes as f64 / (1024.0 * 1024.0),
        );
        Some(cert)
    }

    pub fn repack(&self, lm_head: &Qwen4LinearWeight, stream: Stream) -> Result<()> {
        match *lm_head {
            Qwen4LinearWeight::Fp8 { w, scales, n_rows, k_cols } => {
                self.backend.lmhead_q4_cert_pack(self.q4_w, self.q4_meta, self.q4_row_norms, w, scales, n_rows, k_cols, stream)?;
            }
            Qwen4LinearWeight::Bf16 { w, n_rows, k_cols } => {
                self.backend.lmhead_q4_cert_pack_bf16(self.q4_w, self.q4_meta, self.q4_row_norms, w, n_rows, k_cols, stream)?;
            }
            _ => return Ok(()),
        }
        self.backend.sync_stream(stream)
    }
}

impl<B: ComputeBackend> Drop for Qwen4LmHeadQ4Cert<B> {
    fn drop(&mut self) {
        let _ = self.backend.free_device(self.q4_w);
        let _ = self.backend.free_device(self.q4_meta);
        let _ = self.backend.free_device(self.q4_row_norms);
        let _ = self.backend.free_device(self.cand_ids);
        let _ = self.backend.free_device(self.cand_count);
        let _ = self.backend.free_device(self.best_lb_bits);
    }
}

impl<B: ComputeBackend> Drop for Qwen4DenseWeights<B> {
    fn drop(&mut self) {
        let b = &*self.backend;
        let free_hc = |hc: &Qwen4HcWeights| {
            let _ = b.free_device(hc.hc_norm);
            hc.down.free(b);
            hc.up.free(b);
            if let Some(ref inj) = hc.inject {
                inj.free(b);
            }
        };
        for l in &self.layers {
            if let Some(ref ple) = l.ple {
                ple.key_proj.free(b);
                ple.value_proj.free(b);
                let _ = b.free_device(ple.norm_key);
                let _ = b.free_device(ple.norm_query);
                let _ = b.free_device(ple.norm_conv);
                let _ = b.free_device(ple.conv1d_w);
            }
            free_hc(&l.attn_hc);
            match &l.attn {
                Qwen4AttnWeights::Gdn(g) => {
                    g.in_proj_qkv.free(b);
                    g.in_proj_z.free(b);
                    if let Some(ref ab) = g.in_proj_ab {
                        ab.free(b);
                    } else {
                        g.in_proj_a.free(b);
                        g.in_proj_b.free(b);
                    }
                    let _ = b.free_device(g.conv1d_w);
                    let _ = b.free_device(g.a_log);
                    let _ = b.free_device(g.dt_bias);
                    let _ = b.free_device(g.norm_w);
                    g.out_proj.free(b);
                    if let Some(mx) = g.in_proj_qkv_mx { mx.free(b); }
                    if let Some(mx) = g.in_proj_z_mx { mx.free(b); }
                    if let Some(mx) = g.out_proj_mx { mx.free(b); }
                }
                Qwen4AttnWeights::Qsa(q) => {
                    q.q_proj.free(b);
                    q.k_proj.free(b);
                    q.v_proj.free(b);
                    q.o_proj.free(b);
                    if let Some(mx) = q.q_proj_mx { mx.free(b); }
                    if let Some(mx) = q.o_proj_mx { mx.free(b); }
                    let _ = b.free_device(q.q_norm);
                    let _ = b.free_device(q.k_norm);
                    q.index_qk_proj.free(b);
                    let _ = b.free_device(q.index_q_ln);
                    let _ = b.free_device(q.index_k_ln);
                }
            }
            free_hc(&l.mlp_hc);
            l.router_w.free(b);
            l.shared_gate_proj.free(b);
            l.shared_up_proj.free(b);
            l.shared_down_proj.free(b);
            if let Some(mx) = l.shared_gate_mx { mx.free(b); }
            if let Some(mx) = l.shared_up_mx { mx.free(b); }
            if let Some(mx) = l.shared_down_mx { mx.free(b); }
            l.shared_expert_gate.free(b);
        }
        free_hc(&self.final_hc_mixer);
        self.lm_head_q4_cert.take();
        if let Some(d) = self.embed_tokens_gpu.take() { let _ = b.free_device(d); }
        if let Some(d) = self.ple_gpu_table.take() { let _ = b.free_device(d); }
        if let Some(d) = self.ple_gpu_lut.take() { let _ = b.free_device(d); }
        self.lm_head.free(b);
    }
}
